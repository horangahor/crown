#pragma once

#include "../my_lirpa_optimizing.cu"
#include <limits>
#include <vector>
#include "../batch_common/crown_batch_phase_timing.cuh"
#if CROWN_BATCH3D_BACKEND == 2
#include <mma.h>
#elif CROWN_BATCH3D_BACKEND == 3
#include <cublas_v2.h>
#elif CROWN_BATCH3D_BACKEND == 4
#include "../batch_common/crown_batch_cusparse.cuh"
#endif

namespace {

struct Batch3DParams {
  int count;
  float eps;
};

struct Batch3DLayer {
  int rows = 0, cols = 0;
  ActivationType activation = ActivationType::Linear;
  float *weight = nullptr, *positive = nullptr, *negative = nullptr, *bias = nullptr;
  float *alpha_lower = nullptr, *beta_lower = nullptr;
  float *alpha_upper = nullptr, *beta_upper = nullptr;
};

// Every sample owns a contiguous row-major matrix or vector.
__global__ void batch3d_input_box(const float *input, float *xl, float *xu,
                                  int input_dim, const Batch3DParams *params) {
  const size_t elements = static_cast<size_t>(params->count) * input_dim;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    xl[i] = input[i] - params->eps;
    xu[i] = input[i] + params->eps;
  }
}

__global__ void batch3d_activation(float *data, const float *bias, int rows, int count,
                                    ActivationType activation) {
  const size_t elements = static_cast<size_t>(count) * rows;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    float value = data[i];
    if (bias) value += bias[i % rows];
    data[i] = activation == ActivationType::Relu ? relu(value) : value;
  }
}

__global__ void batch3d_eval(const float *lower, const float *lower_c,
                             const float *upper, const float *upper_c,
                             const float *xl, const float *xu, float *out_lower,
                             float *out_upper, int rows, int input_dim, int count,
                             bool shared_weight) {
  const size_t elements = static_cast<size_t>(count) * rows;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t source_row = shared_weight ? i % rows : i;
    const size_t x_base = (i / rows) * input_dim;
    float lo = lower_c[source_row], hi = upper_c[source_row];
    for (int j = 0; j < input_dim; ++j) {
      const size_t ai = source_row * input_dim + j;
      const float lv = lower[ai], uv = upper[ai];
      lo += pos(lv) * xl[x_base + j] + neg(lv) * xu[x_base + j];
      hi += pos(uv) * xu[x_base + j] + neg(uv) * xl[x_base + j];
    }
    out_lower[i] = lo;
    out_upper[i] = hi;
  }
}

__global__ void batch3d_relax(const float *lower, const float *upper, Batch3DLayer layer, int count) {
  const size_t elements = static_cast<size_t>(layer.rows) * count;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float l = lower[i], u = upper[i];
    float al, bl, au, bu;
    if (layer.activation == ActivationType::Linear || l >= 0.0f) {
      al = au = 1.0f; bl = bu = 0.0f;
    } else if (u <= 0.0f) {
      al = au = bl = bu = 0.0f;
    } else {
      al = fabsf(l) < fabsf(u) ? 1.0f : 0.0f;
      bl = 0.0f; au = u / (u - l); bu = -u * l / (u - l);
    }
    layer.alpha_lower[i] = al; layer.beta_lower[i] = bl;
    layer.alpha_upper[i] = au; layer.beta_upper[i] = bu;
  }
}

__global__ void batch3d_forward_update(const float *lower, const float *lower_c,
                                       const float *upper, const float *upper_c,
                                       float *out_lower, float *out_lower_c,
                                       float *out_upper, float *out_upper_c,
                                       Batch3DLayer layer, int input_dim, int count,
                                       bool shared_weight) {
  const size_t vectors = static_cast<size_t>(layer.rows) * count;
  const size_t matrix_elements = static_cast<size_t>(layer.rows) * input_dim;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < vectors * input_dim; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t vi = i / input_dim;
    const size_t ai = shared_weight ? i % matrix_elements : i;
    out_lower[i] = lower[ai] * layer.alpha_lower[vi];
    out_upper[i] = upper[ai] * layer.alpha_upper[vi];
  }
  for (size_t vi = blockIdx.x * blockDim.x + threadIdx.x;
       vi < vectors; vi += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t ci = shared_weight ? vi % layer.rows : vi;
    out_lower_c[vi] = layer.alpha_lower[vi] * lower_c[ci] + layer.beta_lower[vi];
    out_upper_c[vi] = layer.alpha_upper[vi] * upper_c[ci] + layer.beta_upper[vi];
  }
}

__global__ void batch3d_coeff(const float *lower, const float *upper,
                              float *out_lower, float *out_upper, Batch3DLayer layer,
                              int rows, int count, bool shared_weight) {
  const size_t sample_elements = static_cast<size_t>(rows) * layer.rows;
  const size_t elements = static_cast<size_t>(count) * sample_elements;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t sample = i / sample_elements;
    const size_t vi = sample * layer.rows + i % layer.rows;
    const size_t ai = shared_weight ? i % sample_elements : i;
    const float lv = lower[ai], uv = upper[ai];
    out_lower[i] = lv > 0.0f ? lv * layer.alpha_lower[vi] : lv * layer.alpha_upper[vi];
    out_upper[i] = uv > 0.0f ? uv * layer.alpha_upper[vi] : uv * layer.alpha_lower[vi];
  }
}

__global__ void batch3d_terms(Batch3DLayer layer, float *positive, float *negative, int count) {
  const size_t elements = static_cast<size_t>(layer.rows) * count;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float bias = layer.bias[i % layer.rows];
    positive[i] = layer.alpha_lower[i] * bias + layer.beta_lower[i];
    negative[i] = layer.alpha_upper[i] * bias + layer.beta_upper[i];
  }
}

__global__ void batch3d_backward_bias(const float *lower, const float *lower_p,
                                      const float *upper, const float *upper_p,
                                      const float *positive, const float *negative,
                                      float *out_lower, float *out_upper,
                                      int rows, int columns, int count, bool shared_weight) {
  const size_t elements = static_cast<size_t>(count) * rows;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t source_row = shared_weight ? i % rows : i;
    const size_t term_base = (i / rows) * columns;
    float lo = lower_p[source_row], hi = upper_p[source_row];
    for (int j = 0; j < columns; ++j) {
      const size_t ai = source_row * columns + j;
      const float lv = lower[ai], uv = upper[ai];
      lo += lv > 0.0f ? lv * positive[term_base + j] : lv * negative[term_base + j];
      hi += uv > 0.0f ? uv * negative[term_base + j] : uv * positive[term_base + j];
    }
    out_lower[i] = lo;
    out_upper[i] = hi;
  }
}

__global__ void batch3d_identity(float *lower, float *upper, float *lower_p, float *upper_p,
                                 int rows, int count) {
  const size_t vectors = static_cast<size_t>(count) * rows;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < vectors * rows; i += static_cast<size_t>(gridDim.x) * blockDim.x)
    lower[i] = upper[i] = (i / rows % rows == i % rows) ? 1.0f : 0.0f;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < vectors; i += static_cast<size_t>(gridDim.x) * blockDim.x)
    lower_p[i] = upper_p[i] = 0.0f;
}

#if CROWN_BATCH3D_BACKEND == 1

__global__ void batch3d_infer_fp32(Batch3DLayer layer, const float *input, float *output, int count) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= layer.rows) return;
  for (size_t sample = blockIdx.z; sample < count; sample += gridDim.z) {
    float sum = layer.bias[row];
    for (int k = 0; k < layer.cols; ++k)
      sum += layer.weight[static_cast<size_t>(row) * layer.cols + k] * input[sample * layer.cols + k];
    output[sample * layer.rows + row] = sum;
  }
}

__global__ void batch3d_forward_fp32(Batch3DLayer layer, const float *lower, const float *upper,
                                     float *out_lower, float *out_upper,
                                     int columns, int count, bool add_bias) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= layer.rows || column >= columns) return;
  for (size_t sample = blockIdx.z; sample < count; sample += gridDim.z) {
    float lo = add_bias ? layer.bias[row] : 0.0f, hi = lo;
    for (int k = 0; k < layer.cols; ++k) {
      const size_t wi = static_cast<size_t>(row) * layer.cols + k;
      const size_t ai = (sample * layer.cols + k) * columns + column;
      const float wp = layer.positive[wi], wn = layer.negative[wi];
      lo += wp * lower[ai] + wn * upper[ai];
      hi += wp * upper[ai] + wn * lower[ai];
    }
    const size_t oi = (sample * layer.rows + row) * columns + column;
    out_lower[oi] = lo;
    out_upper[oi] = hi;
  }
}

__global__ void batch3d_backward_fp32(Batch3DLayer layer, const float *lower, const float *upper,
                                      float *out_lower, float *out_upper, int rows, int count) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= rows || column >= layer.cols) return;
  for (size_t sample = blockIdx.z; sample < count; sample += gridDim.z) {
    const size_t matrix_row = sample * rows + row;
    float lo = 0.0f, hi = 0.0f;
    for (int k = 0; k < layer.rows; ++k) {
      const float lv = lower[matrix_row * layer.rows + k], uv = upper[matrix_row * layer.rows + k];
      const float w = layer.weight[static_cast<size_t>(k) * layer.cols + column];
      if (lv != 0.0f) lo += lv * w;
      if (uv != 0.0f) hi += uv * w;
    }
    out_lower[matrix_row * layer.cols + column] = lo;
    out_upper[matrix_row * layer.cols + column] = hi;
  }
}

#elif CROWN_BATCH3D_BACKEND == 2

__global__ void batch3d_wmma(const float *left, const float *right, float *output,
                             int rows, int columns, int inner, size_t stride_left, size_t stride_right,
                             int count, bool accumulate) {
  using namespace nvcuda::wmma;
  __shared__ __align__(32) float left_tile[16 * 8], right_tile[8 * 16], result[16 * 16];
  const int first_row = blockIdx.y * 16, first_column = blockIdx.x * 16, lane = threadIdx.x;
  for (size_t sample = blockIdx.z; sample < count; sample += gridDim.z) {
    const float *a = left + sample * stride_left;
    const float *b = right + sample * stride_right;
    float *c = output + sample * rows * columns;
    fragment<accumulator, 16, 16, 8, float> sum;
    fill_fragment(sum, 0.0f);
    for (int offset = 0; offset < inner; offset += 8) {
      for (int i = lane; i < 16 * 8; i += 32) {
        const int r = first_row + i / 8, k = offset + i % 8;
        left_tile[i] = __float_to_tf32(r < rows && k < inner ? a[r * inner + k] : 0.0f);
      }
      for (int i = lane; i < 8 * 16; i += 32) {
        const int k = offset + i / 16, col = first_column + i % 16;
        right_tile[i] = __float_to_tf32(k < inner && col < columns ? b[k * columns + col] : 0.0f);
      }
      __syncwarp();
      fragment<matrix_a, 16, 16, 8, precision::tf32, row_major> ma;
      fragment<matrix_b, 16, 16, 8, precision::tf32, row_major> mb;
      load_matrix_sync(ma, left_tile, 8);
      load_matrix_sync(mb, right_tile, 16);
      mma_sync(sum, ma, mb, sum);
      __syncwarp();
    }
    store_matrix_sync(result, sum, 16, mem_row_major);
    __syncwarp();
    for (int i = lane; i < 16 * 16; i += 32) {
      const int r = first_row + i / 16, col = first_column + i % 16;
      if (r < rows && col < columns) {
        const int j = r * columns + col;
        c[j] = accumulate ? c[j] + result[i] : result[i];
      }
    }
    __syncwarp();
  }
}

#elif CROWN_BATCH3D_BACKEND == 3

__global__ void batch3d_gemm_addresses(const float *left, const float *right, float *output,
                                       size_t stride_left, size_t stride_right, size_t stride_output,
                                       const void **left_array, const void **right_array,
                                       void **output_array, int count) {
  for (size_t s = blockIdx.x * blockDim.x + threadIdx.x;
       s < count; s += static_cast<size_t>(gridDim.x) * blockDim.x) {
    left_array[s] = left + s * stride_left;
    right_array[s] = right + s * stride_right;
    output_array[s] = output + s * stride_output;
  }
}

#endif

class CrownBatch3D {
public:
  CrownBatch3D() = default;
  CrownBatch3D(const CrownBatch3D&) = delete;
  CrownBatch3D& operator=(const CrownBatch3D&) = delete;
  ~CrownBatch3D() { cleanup(); }

  void init(const FullyConnectedNetwork& network, int batch_capacity, int method, bool measure_phases = false) {
    require(batch_capacity > 0, "Batch capacity must be positive.");
    require(method >= 0 && method <= 2, "Method must be 0, 1, or 2.");
    require(network.num_layers > 0 && network.num_layers <= MAX_LAYERS, "Invalid layer count.");
    for (int l = 0; l < network.num_layers; ++l) {
      require(network.W[l].rows > 0 && network.W[l].rows <= MAX_DIM &&
              network.W[l].cols > 0 && network.W[l].cols <= MAX_DIM, "Invalid weight shape.");
      require(network.W[l].rows == network.layer_out_dim[l] &&
              network.W[l].cols == network.layer_in_dim[l] &&
              network.b[l].n == network.W[l].rows, "Layer shape mismatch.");
      require(l == 0 || network.W[l].cols == network.W[l-1].rows, "Layer connection mismatch.");
      require(network.act[l] == ActivationType::Relu || network.act[l] == ActivationType::Linear,
              "The batch Graph supports ReLU and Linear activations.");
    }
    cleanup();
    net_ = &network;
    capacity_ = batch_capacity;
    method_ = method;
    input_dim_ = network_input_dim(network);
    output_dim_ = network_output_dim(network);
    try {
      check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
      phase_timer_.init(measure_phases);
#if CROWN_BATCH3D_BACKEND == 2
      int device = 0;
      cudaDeviceProp properties{};
      check(cudaGetDevice(&device));
      check(cudaGetDeviceProperties(&properties, device));
      require(properties.major >= 8, "TF32 WMMA requires compute capability 8.0 or higher.");
#elif CROWN_BATCH3D_BACKEND == 3
      check_blas(cublasCreate(&blas_), "cublasCreate");
      check_blas(cublasSetStream(blas_, stream_), "cublasSetStream");
      constexpr size_t workspace_bytes = 4 * 1024 * 1024;
      auto *workspace = allocate(workspace_bytes / sizeof(float));
      check_blas(cublasSetWorkspace(blas_, workspace, workspace_bytes), "cublasSetWorkspace");
      const size_t address_bytes = static_cast<size_t>(capacity_) * sizeof(void*);
      check(cudaMalloc(&left_array_, address_bytes));
      check(cudaMalloc(&right_array_, address_bytes));
      check(cudaMalloc(&output_array_, address_bytes));
      allocated_bytes_ += 3 * address_bytes;
#elif CROWN_BATCH3D_BACKEND == 4
      sparse_.init(stream_, network.num_layers);
#endif
      check(cudaMalloc(reinterpret_cast<void**>(&params_), sizeof(Batch3DParams)));
      allocated_bytes_ += sizeof(Batch3DParams);
      for (int l = 0; l < network.num_layers; ++l) {
        auto& layer = layers_[l];
        layer.rows = network.W[l].rows;
        layer.cols = network.W[l].cols;
        layer.activation = network.act[l];
        max_dim_ = std::max(max_dim_, std::max(layer.rows, layer.cols));
        max_rows_ = std::max(max_rows_, layer.rows);
        const size_t elements = static_cast<size_t>(layer.rows) * layer.cols;
        layer.weight = allocate(elements);
#if CROWN_BATCH3D_BACKEND != 4
        layer.positive = allocate(elements);
        layer.negative = allocate(elements);
#endif
        layer.bias = allocate(layer.rows);
        std::vector<float> weight(elements);
#if CROWN_BATCH3D_BACKEND != 4
        std::vector<float> positive(elements), negative(elements);
#endif
        for (int r = 0; r < layer.rows; ++r) {
          for (int c = 0; c < layer.cols; ++c) {
            const size_t i = static_cast<size_t>(r) * layer.cols + c;
            weight[i] = network.W[l].a[r][c];
#if CROWN_BATCH3D_BACKEND != 4
            positive[i] = pos(weight[i]);
            negative[i] = neg(weight[i]);
#endif
          }
        }
        check(cudaMemcpy(layer.weight, weight.data(), elements * sizeof(float), cudaMemcpyHostToDevice));
#if CROWN_BATCH3D_BACKEND == 4
        sparse_.upload(l, SparseWeight::full, layer.rows, layer.cols, weight);
        if (l > 0 && method_ != 2) {
          sparse_.upload(l, SparseWeight::positive, layer.rows, layer.cols, weight);
          sparse_.upload(l, SparseWeight::negative, layer.rows, layer.cols, weight);
        }
        if (method_ != 0) sparse_.upload(l, SparseWeight::transpose, layer.rows, layer.cols, weight);
#else
        check(cudaMemcpy(layer.positive, positive.data(), elements * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(layer.negative, negative.data(), elements * sizeof(float), cudaMemcpyHostToDevice));
#endif
        check(cudaMemcpy(layer.bias, network.b[l].v, layer.rows * sizeof(float), cudaMemcpyHostToDevice));
        const size_t vectors = static_cast<size_t>(capacity_) * layer.rows;
        layer.alpha_lower = allocate(vectors); layer.beta_lower = allocate(vectors);
        layer.alpha_upper = allocate(vectors); layer.beta_upper = allocate(vectors);
      }
      const size_t inputs = static_cast<size_t>(capacity_) * input_dim_;
      const size_t outputs = static_cast<size_t>(capacity_) * output_dim_;
      input_ = allocate(inputs); xl_ = allocate(inputs); xu_ = allocate(inputs);
      inference_[0] = allocate(static_cast<size_t>(capacity_) * max_dim_);
      inference_[1] = allocate(static_cast<size_t>(capacity_) * max_dim_);
      output_ = allocate(3 * outputs);
      pre_lower_ = allocate(static_cast<size_t>(capacity_) * max_rows_);
      pre_upper_ = allocate(static_cast<size_t>(capacity_) * max_rows_);
      if (method_ != 2) {
        for (int slot = 0; slot < 2; ++slot) {
          const size_t vectors = static_cast<size_t>(capacity_) * max_rows_;
          forward_lower_[slot] = allocate(vectors * input_dim_);
          forward_upper_[slot] = allocate(vectors * input_dim_);
          forward_lower_c_[slot] = allocate(vectors);
          forward_upper_c_[slot] = allocate(vectors);
        }
      }
      if (method_ != 0) allocate_backward();
      check(cudaHostAlloc(reinterpret_cast<void**>(&host_input_), inputs * sizeof(float), cudaHostAllocDefault));
      check(cudaHostAlloc(reinterpret_cast<void**>(&host_output_), 3 * outputs * sizeof(float), cudaHostAllocDefault));
      capture_graph(capacity_, graph_, instance_);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  // The network must stay alive and immutable between init() and cleanup().
  // Calls are synchronous. A count above capacity grows buffers and recaptures.
  void run(const Vector *input, int count, float eps, Vector *y, Vector *lower, Vector *upper) {
    require(net_ != nullptr && instance_ != nullptr, "Batch Graph has not been initialized.");
    require(count >= 0 && std::isfinite(eps) && eps >= 0.0f, "Invalid count or epsilon.");
    if (count == 0) return;
    require(input && y && lower && upper, "Null batch input/output.");
    for (int s = 0; s < count; ++s)
      require(input[s].n == input_dim_, "Batch input dimension mismatch.");
    if (count > capacity_) init(*net_, count, method_, phase_timer_.enabled());
    const cudaGraphExec_t execution = graph_for_count(count);
    const size_t input_row_bytes = static_cast<size_t>(input_dim_) * sizeof(float);
    for (int sample = 0; sample < count; ++sample)
      std::memcpy(host_input_ + static_cast<size_t>(sample) * input_dim_, input[sample].v, input_row_bytes);
    const Batch3DParams params{count, eps};
    check(cudaMemcpyAsync(params_, &params, sizeof(params), cudaMemcpyHostToDevice, stream_));
    check(cudaMemcpyAsync(input_, host_input_, count * input_row_bytes, cudaMemcpyHostToDevice, stream_));
    check(cudaGraphLaunch(execution, stream_));
    const size_t output_elements = static_cast<size_t>(capacity_) * output_dim_;
    const size_t output_pitch = output_elements * sizeof(float);
    const size_t output_row_bytes = static_cast<size_t>(output_dim_) * sizeof(float);
    check(cudaMemcpy2DAsync(host_output_, output_pitch, output_, output_pitch, count * output_row_bytes,
                            3, cudaMemcpyDeviceToHost, stream_));
    check(cudaStreamSynchronize(stream_));
    for (int sample = 0; sample < count; ++sample) {
      y[sample].n = lower[sample].n = upper[sample].n = output_dim_;
      const size_t offset = static_cast<size_t>(sample) * output_dim_;
      std::memcpy(y[sample].v, host_output_ + offset, output_row_bytes);
      std::memcpy(lower[sample].v, host_output_ + output_elements + offset, output_row_bytes);
      std::memcpy(upper[sample].v, host_output_ + 2 * output_elements + offset, output_row_bytes);
    }
  }

  int capacity() const { return capacity_; }
  CrownBatchGpuTimes gpu_times() const { return phase_timer_.elapsed(); }
  size_t allocated_bytes() const {
#if CROWN_BATCH3D_BACKEND == 4
    return allocated_bytes_ + sparse_.allocated_bytes();
#else
    return allocated_bytes_;
#endif
  }
  size_t graph_nodes() const {
    size_t nodes = 0;
    check(cudaGraphGetNodes(graph_, nullptr, &nodes));
    return nodes;
  }

  void cleanup() noexcept {
    if (stream_) cudaStreamSynchronize(stream_);
    if (instance_) cudaGraphExecDestroy(instance_);
    if (tail_instance_) cudaGraphExecDestroy(tail_instance_);
    if (graph_) cudaGraphDestroy(graph_);
    phase_timer_.reset();
#if CROWN_BATCH3D_BACKEND == 3
    if (blas_) cublasDestroy(blas_);
    if (left_array_) cudaFree(left_array_);
    if (right_array_) cudaFree(right_array_);
    if (output_array_) cudaFree(output_array_);
    blas_ = nullptr;
    left_array_ = right_array_ = nullptr;
    output_array_ = nullptr;
#elif CROWN_BATCH3D_BACKEND == 4
    sparse_.clear();
#endif
    for (float *ptr : allocations_) cudaFree(ptr);
    if (params_) cudaFree(params_);
    if (host_input_) cudaFreeHost(host_input_);
    if (host_output_) cudaFreeHost(host_output_);
    if (stream_) cudaStreamDestroy(stream_);
    allocations_.clear();
    layers_ = {};
    net_ = nullptr; stream_ = nullptr; graph_ = nullptr; instance_ = nullptr;
    tail_instance_ = nullptr; tail_count_ = 0;
    params_ = nullptr; host_input_ = host_output_ = nullptr;
    capacity_ = input_dim_ = output_dim_ = max_dim_ = max_rows_ = 0;
    allocated_bytes_ = 0;
  }

private:
  static void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
  }
#if CROWN_BATCH3D_BACKEND == 3
  static void check_blas(cublasStatus_t status, const char *operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
  }

#endif

  void capture_graph(int count, cudaGraph_t& graph, cudaGraphExec_t& execution) {
#if CROWN_BATCH3D_BACKEND == 4
    sparse_.capture(count == capacity_, graph, execution, [&] {
      phase_timer_.capture(stream_, [&] { record_inference(count); }, [&] { record_bounds(count); });
    });
#else
    check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
    try {
      phase_timer_.capture(stream_, [&] { record_inference(count); }, [&] { record_bounds(count); });
      check(cudaGetLastError());
    } catch (...) {
      cudaGraph_t abandoned = nullptr;
      cudaStreamEndCapture(stream_, &abandoned);
      if (abandoned) cudaGraphDestroy(abandoned);
      throw;
    }
    const cudaError_t capture_status = cudaStreamEndCapture(stream_, &graph);
    check(capture_status);
    check(cudaGraphInstantiate(&execution, graph, nullptr, nullptr, 0));
#endif
  }

  cudaGraphExec_t graph_for_count(int count) {
    if (count == capacity_) return instance_;
    if (count != tail_count_) {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t execution = nullptr;
      try {
        capture_graph(count, graph, execution);
      } catch (...) {
        if (execution) cudaGraphExecDestroy(execution);
        if (graph) cudaGraphDestroy(graph);
        throw;
      }
      cudaGraphDestroy(graph);
      if (tail_instance_) cudaGraphExecDestroy(tail_instance_);
      tail_instance_ = execution;
      tail_count_ = count;
    }
    return tail_instance_;
  }

  static unsigned sample_grid(int count) {
    return static_cast<unsigned>(std::min(count, 65535));
  }

#if CROWN_BATCH3D_BACKEND == 2 || CROWN_BATCH3D_BACKEND == 3
  void gemm(int rows, int columns, int inner, const float *left, const float *right,
            size_t stride_left, size_t stride_right, float *output, int count, bool accumulate) {
#if CROWN_BATCH3D_BACKEND == 2
    const dim3 grid((columns + 15) / 16, (rows + 15) / 16, sample_grid(count));
    batch3d_wmma<<<grid, 32, 0, stream_>>>(
        left, right, output, rows, columns, inner, stride_left, stride_right, count, accumulate);
#else
    // Row-major C = A * B is column-major C^T = B^T * A^T in the same buffers.
    // Pointer arrays share read-only weights while keeping output matrices distinct.
    batch3d_gemm_addresses<<<blocks(count), 256, 0, stream_>>>(
        left, right, output, stride_left, stride_right, static_cast<size_t>(rows) * columns,
        left_array_, right_array_, output_array_, count);
    const float alpha = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    check_blas(cublasGemmBatchedEx(blas_, CUBLAS_OP_N, CUBLAS_OP_N,
        columns, rows, inner, &alpha,
        right_array_, CUDA_R_32F, columns, left_array_, CUDA_R_32F, inner,
        &beta, output_array_, CUDA_R_32F, columns, count,
        CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT), "cublasGemmBatchedEx");
#endif
  }
#endif

#if CROWN_BATCH3D_BACKEND != 1
  void forward_gemm_pair(int layer_index, const float *lower, const float *upper,
                         float *out_lower, float *out_upper, int columns, int count) {
    const auto& layer = layers_[layer_index];
    const size_t stride = static_cast<size_t>(layer.cols) * columns;
#if CROWN_BATCH3D_BACKEND == 4
    const size_t output_stride = static_cast<size_t>(layer.rows) * columns;
    const auto multiply = [&](SparseWeight weight, const float *input, float *output, float beta) {
      sparse_.multiply(layer_index, weight, columns, input, columns, stride,
                       output, columns, output_stride, count, CUSPARSE_ORDER_ROW, beta);
    };
    multiply(SparseWeight::positive, lower, out_lower, 0.0f);
    multiply(SparseWeight::negative, upper, out_lower, 1.0f);
    multiply(SparseWeight::positive, upper, out_upper, 0.0f);
    multiply(SparseWeight::negative, lower, out_upper, 1.0f);
#else
    gemm(layer.rows, columns, layer.cols, layer.positive, lower, 0, stride, out_lower, count, false);
    gemm(layer.rows, columns, layer.cols, layer.negative, upper, 0, stride, out_lower, count, true);
    gemm(layer.rows, columns, layer.cols, layer.positive, upper, 0, stride, out_upper, count, false);
    gemm(layer.rows, columns, layer.cols, layer.negative, lower, 0, stride, out_upper, count, true);
#endif
  }
#endif

  float *allocate(size_t elements) {
    require(elements <= std::numeric_limits<size_t>::max() / sizeof(float), "Allocation size overflow.");
    float *ptr = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&ptr), elements * sizeof(float)));
    try { allocations_.push_back(ptr); }
    catch (...) { cudaFree(ptr); throw; }
    allocated_bytes_ += elements * sizeof(float);
    return ptr;
  }
  static int blocks(size_t elements) {
    return static_cast<int>(std::min<size_t>((elements + 255) / 256, 65535));
  }
  void allocate_backward() {
    size_t slot_elements[2] = {static_cast<size_t>(output_dim_) * output_dim_, 0};
    size_t coeff_elements = 0;
    if (method_ == 2) {
      for (int k = 0; k < net_->num_layers; ++k) {
        int slot = 0;
        for (int r = k - 1; r >= 0; --r) {
          const size_t rows = layers_[k].rows;
          coeff_elements = std::max(coeff_elements, rows * layers_[r].rows);
          slot_elements[slot] = std::max(slot_elements[slot], rows * layers_[r].cols);
          slot = 1 - slot;
        }
      }
    }
    int slot = 1;
    for (int l = net_->num_layers - 1; l >= 0; --l) {
      coeff_elements = std::max(coeff_elements, static_cast<size_t>(output_dim_) * layers_[l].rows);
      slot_elements[slot] = std::max(slot_elements[slot], static_cast<size_t>(output_dim_) * layers_[l].cols);
      slot = 1 - slot;
    }
    for (int i = 0; i < 2; ++i) {
      backward_lower_[i] = allocate(slot_elements[i] * capacity_);
      backward_upper_[i] = allocate(slot_elements[i] * capacity_);
      backward_lower_p_[i] = allocate(static_cast<size_t>(capacity_) * max_rows_);
      backward_upper_p_[i] = allocate(static_cast<size_t>(capacity_) * max_rows_);
    }
    coeff_lower_ = allocate(coeff_elements * capacity_);
    coeff_upper_ = allocate(coeff_elements * capacity_);
    term_positive_ = allocate(static_cast<size_t>(capacity_) * max_rows_);
    term_negative_ = allocate(static_cast<size_t>(capacity_) * max_rows_);
  }

  void record_inference(int count) {
    const float *current = input_;
    for (int l = 0; l < net_->num_layers; ++l) {
      const auto& layer = layers_[l];
      float *destination = l == net_->num_layers - 1 ? output_ : inference_[l % 2];
      const float *bias = layer.bias;
#if CROWN_BATCH3D_BACKEND == 1
      const dim3 grid((layer.rows + 255) / 256, 1, sample_grid(count));
      batch3d_infer_fp32<<<grid, 256, 0, stream_>>>(layer, current, destination, count);
      bias = nullptr;
#elif CROWN_BATCH3D_BACKEND == 4
      sparse_.multiply(l, SparseWeight::full, 1, current, 1, layer.cols,
                       destination, 1, layer.rows, count, CUSPARSE_ORDER_ROW, 0.0f);
#else
      gemm(layer.rows, 1, layer.cols, layer.weight, current, 0, layer.cols, destination, count, false);
#endif
      batch3d_activation<<<blocks(static_cast<size_t>(layer.rows) * count), 256, 0, stream_>>>(
          destination, bias, layer.rows, count, layer.activation);
      current = destination;
    }
  }

  void record_forward(int count) {
    for (int l = 0; l < net_->num_layers; ++l) {
      const auto& layer = layers_[l];
      const bool first = l == 0;
      const float *pre_lower = first ? layer.weight : forward_lower_[1];
      const float *pre_upper = first ? layer.weight : forward_upper_[1];
      const float *pre_lower_c = first ? layer.bias : forward_lower_c_[1];
      const float *pre_upper_c = first ? layer.bias : forward_upper_c_[1];
      const size_t vectors = static_cast<size_t>(layer.rows) * count;
      if (!first) {
#if CROWN_BATCH3D_BACKEND == 1
        const dim3 matrix_grid((input_dim_ + 31) / 32, (layer.rows + 7) / 8, sample_grid(count));
        const dim3 vector_grid(1, (layer.rows + 255) / 256, sample_grid(count));
        batch3d_forward_fp32<<<matrix_grid, dim3(32, 8), 0, stream_>>>(
            layer, forward_lower_[0], forward_upper_[0], forward_lower_[1], forward_upper_[1],
            input_dim_, count, false);
        batch3d_forward_fp32<<<vector_grid, dim3(1, 256), 0, stream_>>>(
            layer, forward_lower_c_[0], forward_upper_c_[0], forward_lower_c_[1], forward_upper_c_[1],
            1, count, true);
#else
        forward_gemm_pair(l, forward_lower_[0], forward_upper_[0],
                          forward_lower_[1], forward_upper_[1], input_dim_, count);
        forward_gemm_pair(l, forward_lower_c_[0], forward_upper_c_[0],
                          forward_lower_c_[1], forward_upper_c_[1], 1, count);
        batch3d_activation<<<blocks(vectors), 256, 0, stream_>>>(
            forward_lower_c_[1], layer.bias, layer.rows, count, ActivationType::Linear);
        batch3d_activation<<<blocks(vectors), 256, 0, stream_>>>(
            forward_upper_c_[1], layer.bias, layer.rows, count, ActivationType::Linear);
#endif
      }
      batch3d_eval<<<blocks(vectors), 256, 0, stream_>>>(
          pre_lower, pre_lower_c, pre_upper, pre_upper_c, xl_, xu_, pre_lower_, pre_upper_,
          layer.rows, input_dim_, count, first);
      batch3d_relax<<<blocks(vectors), 256, 0, stream_>>>(pre_lower_, pre_upper_, layer, count);
      batch3d_forward_update<<<blocks(vectors * input_dim_), 256, 0, stream_>>>(
          pre_lower, pre_lower_c, pre_upper, pre_upper_c,
          forward_lower_[0], forward_lower_c_[0], forward_upper_[0], forward_upper_c_[0],
          layer, input_dim_, count, first);
    }
    if (method_ == 0) {
      batch3d_eval<<<blocks(static_cast<size_t>(count) * output_dim_), 256, 0, stream_>>>(
          forward_lower_[0], forward_lower_c_[0], forward_upper_[0], forward_upper_c_[0],
          xl_, xu_, final_lower(), final_upper(), output_dim_, input_dim_, count, false);
    }
  }

  void record_backward_step(const float *lower, const float *lower_p,
                            const float *upper, const float *upper_p,
                            int rows, int layer_index, int destination, bool shared_weight, int count) {
    const auto& layer = layers_[layer_index];
    const size_t vectors = static_cast<size_t>(count) * rows;
    batch3d_coeff<<<blocks(vectors * layer.rows), 256, 0, stream_>>>(
        lower, upper, coeff_lower_, coeff_upper_, layer, rows, count, shared_weight);
#if CROWN_BATCH3D_BACKEND == 1
    const dim3 grid((layer.cols + 31) / 32, (rows + 7) / 8, sample_grid(count));
    batch3d_backward_fp32<<<grid, dim3(32, 8), 0, stream_>>>(
        layer, coeff_lower_, coeff_upper_, backward_lower_[destination], backward_upper_[destination], rows, count);
#elif CROWN_BATCH3D_BACKEND == 4
    // Each sample's C = coeff * W shares the CSR of W^T via C^T = W^T * coeff^T.
    const size_t stride = static_cast<size_t>(rows) * layer.rows;
    const size_t output_stride = static_cast<size_t>(rows) * layer.cols;
    sparse_.multiply(layer_index, SparseWeight::transpose, rows, coeff_lower_, layer.rows, stride,
                     backward_lower_[destination], layer.cols, output_stride, count, CUSPARSE_ORDER_COL, 0.0f);
    sparse_.multiply(layer_index, SparseWeight::transpose, rows, coeff_upper_, layer.rows, stride,
                     backward_upper_[destination], layer.cols, output_stride, count, CUSPARSE_ORDER_COL, 0.0f);
#else
    const size_t stride = static_cast<size_t>(rows) * layer.rows;
    gemm(rows, layer.cols, layer.rows, coeff_lower_, layer.weight, stride, 0,
         backward_lower_[destination], count, false);
    gemm(rows, layer.cols, layer.rows, coeff_upper_, layer.weight, stride, 0,
         backward_upper_[destination], count, false);
#endif
    batch3d_terms<<<blocks(static_cast<size_t>(count) * layer.rows), 256, 0, stream_>>>(
        layer, term_positive_, term_negative_, count);
    batch3d_backward_bias<<<blocks(vectors), 256, 0, stream_>>>(
        lower, lower_p, upper, upper_p, term_positive_, term_negative_,
        backward_lower_p_[destination], backward_upper_p_[destination],
        rows, layer.rows, count, shared_weight);
  }

  void record_backward_only_relaxations(int count) {
    for (int k = 0; k < net_->num_layers; ++k) {
      const auto& layer = layers_[k];
      const float *lower = layer.weight, *upper = layer.weight;
      const float *lower_p = layer.bias, *upper_p = layer.bias;
      int destination = 0;
      for (int r = k - 1; r >= 0; --r) {
        record_backward_step(lower, lower_p, upper, upper_p, layer.rows, r, destination, r == k - 1, count);
        lower = backward_lower_[destination]; upper = backward_upper_[destination];
        lower_p = backward_lower_p_[destination]; upper_p = backward_upper_p_[destination];
        destination = 1 - destination;
      }
      const int grid = blocks(static_cast<size_t>(count) * layer.rows);
      batch3d_eval<<<grid, 256, 0, stream_>>>(
          lower, lower_p, upper, upper_p, xl_, xu_, pre_lower_, pre_upper_,
          layer.rows, input_dim_, count, k == 0);
      batch3d_relax<<<grid, 256, 0, stream_>>>(pre_lower_, pre_upper_, layer, count);
    }
  }

  void record_bounds(int count) {
    batch3d_input_box<<<blocks(static_cast<size_t>(count) * input_dim_), 256, 0, stream_>>>(
        input_, xl_, xu_, input_dim_, params_);
    if (method_ == 2) record_backward_only_relaxations(count);
    else record_forward(count);
    if (method_ == 0) return;
    // Preserve final identity initialization and all backward layers.
    batch3d_identity<<<blocks(static_cast<size_t>(count) * output_dim_ * output_dim_), 256, 0, stream_>>>(
        backward_lower_[0], backward_upper_[0], backward_lower_p_[0], backward_upper_p_[0], output_dim_, count);
    int current = 0;
    for (int l = net_->num_layers - 1; l >= 0; --l) {
      const int destination = 1 - current;
      record_backward_step(backward_lower_[current], backward_lower_p_[current],
                           backward_upper_[current], backward_upper_p_[current], output_dim_, l, destination, false, count);
      current = destination;
    }
    batch3d_eval<<<blocks(static_cast<size_t>(count) * output_dim_), 256, 0, stream_>>>(
        backward_lower_[current], backward_lower_p_[current], backward_upper_[current], backward_upper_p_[current],
        xl_, xu_, final_lower(), final_upper(), output_dim_, input_dim_, count, false);
  }

  float *final_lower() const { return output_ + static_cast<size_t>(capacity_) * output_dim_; }
  float *final_upper() const { return output_ + static_cast<size_t>(capacity_) * output_dim_ * 2; }

  const FullyConnectedNetwork *net_ = nullptr;
  int capacity_ = 0, method_ = 0, input_dim_ = 0, output_dim_ = 0, max_dim_ = 0, max_rows_ = 0;
  size_t allocated_bytes_ = 0;
  cudaStream_t stream_ = nullptr;
  CrownBatchPhaseTimer phase_timer_;
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t instance_ = nullptr;
  cudaGraphExec_t tail_instance_ = nullptr;
  int tail_count_ = 0;
#if CROWN_BATCH3D_BACKEND == 3
  cublasHandle_t blas_ = nullptr;
  const void **left_array_ = nullptr, **right_array_ = nullptr;
  void **output_array_ = nullptr;
#elif CROWN_BATCH3D_BACKEND == 4
  CrownSparseSpMM sparse_;
#endif
  Batch3DParams *params_ = nullptr;
  std::array<Batch3DLayer, MAX_LAYERS> layers_{};
  std::vector<float*> allocations_;
  float *host_input_ = nullptr, *host_output_ = nullptr;
  float *input_ = nullptr, *xl_ = nullptr, *xu_ = nullptr, *output_ = nullptr;
  float *inference_[2]{}, *pre_lower_ = nullptr, *pre_upper_ = nullptr;
  float *forward_lower_[2]{}, *forward_upper_[2]{}, *forward_lower_c_[2]{}, *forward_upper_c_[2]{};
  float *backward_lower_[2]{}, *backward_upper_[2]{}, *backward_lower_p_[2]{}, *backward_upper_p_[2]{};
  float *coeff_lower_ = nullptr, *coeff_upper_ = nullptr, *term_positive_ = nullptr, *term_negative_ = nullptr;
};

} // namespace
