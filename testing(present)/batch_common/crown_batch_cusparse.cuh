#pragma once

#include <cuda_runtime.h>
#include <cusparse.h>
#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

enum class SparseWeight { full, positive, negative, transpose };

class CrownSparseSpMM {
  static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
  static void check(cusparseStatus_t status, const char *operation) {
    if (status != CUSPARSE_STATUS_SUCCESS)
      throw std::runtime_error(std::string(operation) + ": " + cusparseGetErrorString(status));
  }

  struct Csr {
    int rows = 0, cols = 0, nnz = 0;
    int *offsets = nullptr, *indices = nullptr;
    float *values = nullptr;

    ~Csr() {
      if (offsets) cudaFree(offsets);
      if (indices) cudaFree(indices);
      if (values) cudaFree(values);
    }

    template<class T>
    static void upload(T*& device, const std::vector<T>& host) {
      if (host.empty()) return;
      CrownSparseSpMM::check(cudaMalloc(&device, host.size() * sizeof(T)));
      CrownSparseSpMM::check(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
  };

  struct Operation {
    const Csr *weight;
    int columns, batches;
    int64_t input_ld, output_ld, input_stride, output_stride;
    const float *input;
    float *output;
    cusparseOrder_t order;
    float beta;
    cusparseSpMatDescr_t a = nullptr;
    cusparseDnMatDescr_t b = nullptr, c = nullptr;
    void *workspace = nullptr;
    size_t workspace_bytes = 0;

    ~Operation() {
      if (a) cusparseDestroySpMat(a);
      if (b) cusparseDestroyDnMat(b);
      if (c) cusparseDestroyDnMat(c);
      if (workspace) cudaFree(workspace);
    }

    static constexpr auto no_transpose = CUSPARSE_OPERATION_NON_TRANSPOSE;
    static constexpr float alpha = 1.0f;
    cusparseSpMMAlg_t algorithm() const {
      return order == CUSPARSE_ORDER_ROW ? CUSPARSE_SPMM_CSR_ALG2 : CUSPARSE_SPMM_CSR_ALG1;
    }

    void prepare(cusparseHandle_t handle) {
      check(cusparseCreateCsr(&a, weight->rows, weight->cols, weight->nnz,
                              weight->offsets, weight->indices, weight->values,
                              CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F),
            "cusparseCreateCsr");
      check(cusparseCreateDnMat(&b, weight->cols, columns, input_ld, const_cast<float*>(input),
                                CUDA_R_32F, order), "cusparseCreateDnMat(input)");
      check(cusparseCreateDnMat(&c, weight->rows, columns, output_ld, output,
                                CUDA_R_32F, order), "cusparseCreateDnMat(output)");
      if (batches > 1) {
        // Match the dense batch count while every sample reads the same CSR arrays.
        check(cusparseCsrSetStridedBatch(a, batches, 0, 0), "cusparseCsrSetStridedBatch");
        check(cusparseDnMatSetStridedBatch(b, batches, input_stride), "cusparseDnMatSetStridedBatch(input)");
        check(cusparseDnMatSetStridedBatch(c, batches, output_stride), "cusparseDnMatSetStridedBatch(output)");
      }
      check(cusparseSpMM_bufferSize(handle, no_transpose, no_transpose, &alpha, a, b, &beta, c,
                                    CUDA_R_32F, algorithm(), &workspace_bytes), "cusparseSpMM_bufferSize");
      if (workspace_bytes) check(cudaMalloc(&workspace, workspace_bytes));
      check(cusparseSpMM_preprocess(handle, no_transpose, no_transpose, &alpha, a, b, &beta, c,
                                    CUDA_R_32F, algorithm(), workspace), "cusparseSpMM_preprocess");
    }

    void record(cusparseHandle_t handle) const {
      check(cusparseSpMM(handle, no_transpose, no_transpose, &alpha, a, b, &beta, c,
                         CUDA_R_32F, algorithm(), workspace), "cusparseSpMM");
    }
  };

  using Plan = std::vector<std::unique_ptr<Operation>>;
  cusparseHandle_t handle_ = nullptr;
  cudaStream_t stream_ = nullptr;
  std::vector<std::array<std::unique_ptr<Csr>, 4>> weights_;
  Plan full_plan_, tail_plan_;
  Plan *current_plan_ = nullptr;
  bool collecting_ = false;
  size_t operation_index_ = 0;
  size_t weight_bytes_ = 0;

  template<class Record>
  void capture_stream(cudaGraph_t& graph, const Record& record) {
    check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
    try {
      record();
      check(cudaGetLastError());
    } catch (...) {
      cudaGraph_t abandoned = nullptr;
      cudaStreamEndCapture(stream_, &abandoned);
      if (abandoned) cudaGraphDestroy(abandoned);
      throw;
    }
    check(cudaStreamEndCapture(stream_, &graph));
  }

public:
  CrownSparseSpMM() = default;
  CrownSparseSpMM(const CrownSparseSpMM&) = delete;
  CrownSparseSpMM& operator=(const CrownSparseSpMM&) = delete;
  ~CrownSparseSpMM() { clear(); }

  void init(cudaStream_t stream, int layers) {
    stream_ = stream;
    check(cusparseCreate(&handle_), "cusparseCreate");
    check(cusparseSetStream(handle_, stream), "cusparseSetStream");
    weights_.resize(layers);
  }

  void upload(int layer, SparseWeight kind, int rows, int cols, const std::vector<float>& weight) {
    const bool transpose = kind == SparseWeight::transpose;
    auto matrix = std::make_unique<Csr>();
    matrix->rows = transpose ? cols : rows;
    matrix->cols = transpose ? rows : cols;
    std::vector<int> offsets{0}, indices;
    std::vector<float> values;
    for (int row = 0; row < matrix->rows; ++row) {
      for (int col = 0; col < matrix->cols; ++col) {
        const float value = transpose ? weight[static_cast<size_t>(col) * cols + row]
                                      : weight[static_cast<size_t>(row) * cols + col];
        if (value == 0.0f || (kind == SparseWeight::positive && value < 0.0f) ||
            (kind == SparseWeight::negative && value > 0.0f)) continue;
        indices.push_back(col);
        values.push_back(value);
      }
      offsets.push_back(static_cast<int>(indices.size()));
    }
    matrix->nnz = static_cast<int>(indices.size());
    if (matrix->nnz > 0) {
      Csr::upload(matrix->offsets, offsets);
      Csr::upload(matrix->indices, indices);
      Csr::upload(matrix->values, values);
      weight_bytes_ += (offsets.size() + indices.size()) * sizeof(int) + values.size() * sizeof(float);
    }
    weights_[layer][static_cast<size_t>(kind)] = std::move(matrix);
  }

  template<class Record>
  void capture(bool full, cudaGraph_t& graph, cudaGraphExec_t& execution, const Record& record) {
    Plan next;
    current_plan_ = &next;
    collecting_ = true;
    operation_index_ = 0;
    cudaGraph_t discovery = nullptr;
    try {
      // Discover SpMM shapes in the same order as the GPU kernels without executing them.
      capture_stream(discovery, record);
      cudaGraphDestroy(discovery);
      for (const auto& op : next) op->prepare(handle_);
      check(cudaStreamSynchronize(stream_));
      collecting_ = false;
      capture_stream(graph, record);
      if (operation_index_ != next.size()) throw std::logic_error("Incomplete cuSPARSE Graph plan.");
      check(cudaGraphInstantiate(&execution, graph, nullptr, nullptr, 0));
    } catch (...) {
      cudaStreamSynchronize(stream_);
      current_plan_ = nullptr;
      collecting_ = false;
      throw;
    }
    current_plan_ = nullptr;
    (full ? full_plan_ : tail_plan_) = std::move(next);
  }

  void multiply(int layer, SparseWeight kind, int columns,
                const float *input, int64_t input_ld, int64_t input_stride,
                float *output, int64_t output_ld, int64_t output_stride,
                int count, cusparseOrder_t order, float beta) {
    const auto& matrix = *weights_[layer][static_cast<size_t>(kind)];
    if (matrix.nnz == 0) {
      if (!collecting_ && beta == 0.0f) {
        const size_t width = (order == CUSPARSE_ORDER_ROW ? columns : matrix.rows) * sizeof(float);
        const size_t height = static_cast<size_t>(order == CUSPARSE_ORDER_ROW ? matrix.rows : columns) * count;
        check(cudaMemset2DAsync(output, output_ld * sizeof(float), 0, width, height, stream_));
      }
      return;
    }
    // cuSPARSE limits one strided-batched SpMM to 65,535 matrices.
    for (int first = 0; first < count;) {
      const int batches = std::min(count - first, 65535);
      if (collecting_) {
        // Each operation has its own descriptor so its preprocessed workspace stays active.
        auto operation = std::unique_ptr<Operation>(new Operation{&matrix, columns, batches,
            input_ld, output_ld, input_stride, output_stride, input + first * input_stride,
            output + first * output_stride, order, beta});
        current_plan_->push_back(std::move(operation));
      } else {
        current_plan_->at(operation_index_++)->record(handle_);
      }
      first += batches;
    }
  }

  size_t allocated_bytes() const {
    size_t bytes = weight_bytes_;
    for (const auto& op : full_plan_) bytes += op->workspace_bytes;
    for (const auto& op : tail_plan_) bytes += op->workspace_bytes;
    return bytes;
  }

  void clear() noexcept {
    full_plan_.clear();
    tail_plan_.clear();
    weights_.clear();
    if (handle_) cusparseDestroy(handle_);
    handle_ = nullptr;
    stream_ = nullptr;
    weight_bytes_ = 0;
  }
};

}  // namespace
