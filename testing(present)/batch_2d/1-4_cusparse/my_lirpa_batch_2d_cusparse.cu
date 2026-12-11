// 실험 1-4 | 배치 데이터를 큰 2D 행렬로 평탄화하고 CSR 가중치와 cuSPARSE FP32 SpMM으로 곱한다.
// 메모리 풀 크기:
//   - Matrix 슬롯 3개 (mat_add, matmul, rowwise_scale 등에서 최대 3개 동시 사용)
//   - Vector 슬롯 6개 (relu_relax에서 최대 6개 동시 사용)
// 컴파일: nvcc -Xcompiler "/utf-8" -Xlinker "/STACK:134217728"
//         -arch=sm_89 crown_test_mempool.cu -o crown_test_mempool.exe
// ============================================================

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cuda_runtime.h>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <nvtx3/nvToolsExt.h>


// Relaxation : 선형 근사를 통한 사잇값 계산

namespace {

constexpr int MAX_LAYERS = 16;
constexpr int MAX_DIM = 512;

enum class ActivationType {
  Relu,
  Sigmoid,
  Linear,
};

// float 전환 후 약 1MB 크기 (512 * 512 * 4byte)
struct Matrix {
  int rows = 0;                // 4 byte
  int cols = 0;                // 4 byte
  float a[MAX_DIM][MAX_DIM]{}; // 4 * 512 * 512 ==> 1MB (double 대비 절반)
};

struct Vector {
  int n = 0;          // 4byte
  float v[MAX_DIM]{}; // 4byte * 512 ==> 2KB (double 대비 절반)
};

struct AffineBound {
  Matrix lower_A;
  Vector lower_c;
  Matrix upper_A;
  Vector upper_c;
};

struct LayerBound {
  int dim = 0;
  Vector alpha_lower;
  Vector beta_lower;
  Vector alpha_upper;
  Vector beta_upper;
};

struct BoundResult {
  AffineBound final_affine;
  Vector final_lower;
  Vector final_upper;
  int num_layer_bounds = 0;
  LayerBound layer_bounds[MAX_LAYERS]{}; // 순전파 과정에서 얻은 중간 upper, lower bound
};

using ForwardBoundResult = BoundResult;
using BackwardBoundResult = BoundResult;
using BackwardOnlyResult = BoundResult;

struct FullyConnectedNetwork {
  int num_layers = 0;
  int layer_in_dim[MAX_LAYERS]{};
  int layer_out_dim[MAX_LAYERS]{};
  Matrix W[MAX_LAYERS]{};
  Vector b[MAX_LAYERS]{};
  ActivationType act[MAX_LAYERS]{};
};

// ============================================================
// 메모리 풀 (Memory Pool) 
// ============================================================
// 함수들이 사용하는 최대 동시 GPU 버퍼 수:
//   Matrix: 3개 (mat_add: A,B,C / matmul: A,B,C / rowwise_scale: A,out + vec1)
//   Vector: 6개 (relu_relax: lower,upper,alpha_l,beta_l,alpha_u,beta_u)
// affine_min/max는 1 Matrix + 5 Vector이므로 위 범위 안에 들어감

constexpr int NUM_POOL_MAT = 3;
constexpr int NUM_POOL_VEC = 6;
constexpr int NUM_FWD_MAT = 6;
constexpr int NUM_FWD_VEC = 16;
constexpr int NUM_BWD_MAT = 10;
constexpr int NUM_BWD_VEC = 14;

struct GpuPool {
  Matrix* d_mat[NUM_POOL_MAT];        // 2MB * 3 ==> 6MB
  Vector* d_vec[NUM_POOL_VEC];        // 4KB * 6 ==> 24KB
  // 
  Matrix* d_fwd_mat[NUM_FWD_MAT]{};
  Vector* d_fwd_vec[NUM_FWD_VEC]{};
  Vector* d_fwd_alpha_lower[MAX_LAYERS]{};
  Vector* d_fwd_beta_lower[MAX_LAYERS]{};
  Vector* d_fwd_alpha_upper[MAX_LAYERS]{};
  Vector* d_fwd_beta_upper[MAX_LAYERS]{};
  Matrix* d_bwd_mat[NUM_BWD_MAT]{};
  Vector* d_bwd_vec[NUM_BWD_VEC]{};
  // 불변 가중치 메모리 풀에 올려놓기
  Matrix* d_weight[MAX_LAYERS]{};     // 2MB * 16 ==> 32
  Matrix* d_weight_pos[MAX_LAYERS]{}; // 2MB * 16 ==> 32
  Matrix* d_weight_neg[MAX_LAYERS]{}; // 2MB * 16 ==> 32
  Vector* d_bias[MAX_LAYERS]{};
  const FullyConnectedNetwork* cached_network = nullptr;
  bool initialized = false;

  // 1번만 실행되도록
  void init() {
    if (initialized) return;
    for (int i = 0; i < NUM_POOL_MAT; i++) // NUM_POOL_MAT : 3
      cudaMalloc(&d_mat[i], sizeof(Matrix)); // 6MB
    for (int i = 0; i < NUM_POOL_VEC; i++) // NUM_POOL_VEC : 6
      cudaMalloc(&d_vec[i], sizeof(Vector)); // 24kb
    for (int i = 0; i < NUM_FWD_MAT; ++i) // NUM_FWD_MAT : 6
      cudaMalloc(&d_fwd_mat[i], sizeof(Matrix)); // 12MB
    for (int i = 0; i < NUM_FWD_VEC; ++i)   // NUM_FWD_VEC : 14
      cudaMalloc(&d_fwd_vec[i], sizeof(Vector)); // 56kb
    for (int i = 0; i < MAX_LAYERS; ++i) {  // Max_Layers : 16
      cudaMalloc(&d_fwd_alpha_lower[i], sizeof(Vector)); // 4KB * 16 = 64KB
      cudaMalloc(&d_fwd_beta_lower[i], sizeof(Vector)); // 4KB * 16 = 64KB
      cudaMalloc(&d_fwd_alpha_upper[i], sizeof(Vector)); // 4KB * 16 = 64KB
      cudaMalloc(&d_fwd_beta_upper[i], sizeof(Vector)); // 4KB * 16 = 64kb
      cudaMalloc(&d_bias[i], sizeof(Vector)); // 4KB * 16 = 64kb
    }
    for (int i = 0; i < NUM_BWD_MAT; ++i) // NUM_BWD_MAT : 10
      cudaMalloc(&d_bwd_mat[i], sizeof(Matrix)); // 20MB
    for (int i = 0; i < NUM_BWD_VEC; ++i) // NUM_BWD_VEC : 14
      cudaMalloc(&d_bwd_vec[i], sizeof(Vector)); // 56kb
    initialized = true;
  }
  // 6MB + 12MB + 20MB + 24KB + 56KB + 64KB*5 + 56kb ==> 약 38MB + 456kb

  void destroy() {
    if (!initialized) return;
    for (int i = 0; i < NUM_POOL_MAT; i++)
      cudaFree(d_mat[i]);
    for (int i = 0; i < NUM_POOL_VEC; i++)
      cudaFree(d_vec[i]);
    for (int i = 0; i < NUM_FWD_MAT; ++i)
      cudaFree(d_fwd_mat[i]);
    for (int i = 0; i < NUM_FWD_VEC; ++i)
      cudaFree(d_fwd_vec[i]);
    for (int i = 0; i < MAX_LAYERS; ++i) {
      cudaFree(d_fwd_alpha_lower[i]);
      cudaFree(d_fwd_beta_lower[i]);
      cudaFree(d_fwd_alpha_upper[i]);
      cudaFree(d_fwd_beta_upper[i]);
      d_fwd_alpha_lower[i] = nullptr;
      d_fwd_beta_lower[i] = nullptr;
      d_fwd_alpha_upper[i] = nullptr;
      d_fwd_beta_upper[i] = nullptr;
      cudaFree(d_bias[i]);
      d_bias[i] = nullptr;
    }
    for (int i = 0; i < NUM_BWD_MAT; ++i)
      cudaFree(d_bwd_mat[i]);
    for (int i = 0; i < NUM_BWD_VEC; ++i)
      cudaFree(d_bwd_vec[i]);
    // 메모리 해제
    for (int i = 0; i < MAX_LAYERS; ++i) {
      cudaFree(d_weight[i]);
      cudaFree(d_weight_pos[i]);
      cudaFree(d_weight_neg[i]);
      d_weight[i] = nullptr;
      d_weight_pos[i] = nullptr;
      d_weight_neg[i] = nullptr;
    }
    cached_network = nullptr;
    initialized = false;
  }
};

static GpuPool g_pool;

void ensure_pool() {
  if (!g_pool.initialized) g_pool.init();
}

void gpu_pool_cleanup() {
  g_pool.destroy();
}


// 기본 util
__host__ __device__ inline float pos(float x) { return x > 0.0f ? x : 0.0f; }
__host__ __device__ inline float neg(float x) { return x < 0.0f ? x : 0.0f; }
__host__ __device__ inline float relu(float x) { return x > 0.0f ? x : 0.0f; }

// GPU 커널용 float sigmoid
__host__ __device__ inline float sigmoid(float x) {
  if (x >= 0.0f) {
    return 1.0f / (1.0f + expf(-x));
  }
  const float ex = expf(x);
  return ex / (1.0f + ex);
}

// GPU 커널용 float sigmoid_prime
__host__ __device__ inline float sigmoid_prime(float x) {
  const float s = sigmoid(x);
  return s * (1.0f - s);
}

// CPU 전용 double sigmoid (bisect_root / sigmoid_relax 에서만 사용)
static double sigmoid_double(double x) {
  if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
  const double ex = std::exp(x);
  return ex / (1.0 + ex);
}
static double sigmoid_prime_double(double x) {
  const double s = sigmoid_double(x);
  return s * (1.0 - s);
}

void require(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::invalid_argument(msg);
  }
}


// make 함수들 - cpu +  GPU pool 사용으로 변경
Matrix make_zero_matrix(int rows, int cols) {
  require(rows >= 0 && rows <= MAX_DIM && cols >= 0 && cols <= MAX_DIM,
          "Matrix shape out of bounds.");

  Matrix out{};       // CPU에서 0 초기화
  out.rows = rows;
  out.cols = cols;
  return out;
}

Vector make_zero_vector(int n) {
  require(n >= 0 && n <= MAX_DIM, "Vector length out of bounds.");

  Vector out{};       // CPU에서 0 초기화
  out.n = n;
  return out;
}

// --- CPU 원본 함수 (성능 비교 및 백업용) ---
Matrix make_eye_cpu(int n) {
  Matrix out = make_zero_matrix(n, n);
  for (int i = 0; i < n; ++i) {
    out.a[i][i] = 1.0f;
  }
  return out;
}

__global__ void make_eye_gpu(Matrix *out, int n) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    out->rows = n;
    out->cols = n;
  }
  if (tid < n) {
    out->a[tid][tid] = 1.0f;
  }
}

__global__ void set_vector_size_gpu(Vector *out, int n) {
  if (blockIdx.x == 0 && threadIdx.x == 0) out->n = n;
}

// 단위행렬 만들기
Matrix make_eye(int n) {
  ensure_pool();
  Matrix out = make_zero_matrix(n, n);

  cudaMemcpy(g_pool.d_mat[0], &out, sizeof(Matrix), cudaMemcpyHostToDevice);

  int threadsPerBlock = 256;
  int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
  if (blocksPerGrid == 0) blocksPerGrid = 1;

  make_eye_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_mat[0], n);

  cudaMemcpy(&out, g_pool.d_mat[0], sizeof(Matrix), cudaMemcpyDeviceToHost);
  return out;
}

// GPU 커널 함수들 (my_lirpa.cu와 동일)

// 행렬 합
__global__ void mat_add_gpu(const Matrix *A, const Matrix *B, Matrix *C) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  int total_elements = A->rows * A->cols;
  if (tid < total_elements) {
    int r = tid / A->cols;
    int c = tid % A->cols;
    C->a[r][c] = A->a[r][c] + B->a[r][c];
  }
}

// 풀 사용 버전: cudaMalloc/cudaFree 제거
Matrix mat_add(const Matrix &A, const Matrix &B) {
  require(A.rows == B.rows && A.cols == B.cols, "mat_add shape mismatch.");
  ensure_pool();
  Matrix C = make_zero_matrix(A.rows, A.cols);

  cudaMemcpy(g_pool.d_mat[0], &A, sizeof(Matrix), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_mat[1], &B, sizeof(Matrix), cudaMemcpyHostToDevice);
  // Output is fully overwritten by mat_add_gpu; no H2D initialization needed.
  // cudaMemcpy(g_pool.d_mat[2], &C, sizeof(Matrix), cudaMemcpyHostToDevice);

  int total_elements = A.rows * A.cols;
  int threadsPerBlock = 256;
  int blocksPerGrid = (total_elements + threadsPerBlock - 1) / threadsPerBlock;

  mat_add_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_mat[0], g_pool.d_mat[1], g_pool.d_mat[2]);

  cudaMemcpy(&C, g_pool.d_mat[2], sizeof(Matrix), cudaMemcpyDeviceToHost);
  C.rows = A.rows;
  C.cols = A.cols;
  return C;
}

// 벡터 합
__global__ void vec_add_gpu(const Vector *A, const Vector *B, Vector *C) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid < A->n) {
    C->v[tid] = A->v[tid] + B->v[tid];
  }
}

Vector vec_add(const Vector &a, const Vector &b) {
  require(a.n == b.n, "vec_add shape mismatch.");
  ensure_pool();
  Vector c = make_zero_vector(a.n);

  cudaMemcpy(g_pool.d_vec[0], &a, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[1], &b, sizeof(Vector), cudaMemcpyHostToDevice);
  // 굳이 c를 GPU에서 복사하지 말고 (어짜피 의미가 없는 0벡터니까)
  // cudaMemcpy(g_pool.d_vec[2], &c, sizeof(Vector), cudaMemcpyHostToDevice);

  int threadsPerBlock = 256;
  int blocksPerGrid = (a.n + threadsPerBlock - 1) / threadsPerBlock;

  vec_add_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_vec[0], g_pool.d_vec[1], g_pool.d_vec[2]);

  cudaMemcpy(&c, g_pool.d_vec[2], sizeof(Vector), cudaMemcpyDeviceToHost);
  c.n = a.n;
  return c;
}

// 벡터 빼기
__global__ void vec_sub_gpu(const Vector *A, const Vector *B, Vector *C) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid < A->n) {
    C->v[tid] = A->v[tid] - B->v[tid];
  }
}

Vector vec_sub(const Vector &a, const Vector &b) {
  require(a.n == b.n, "vec_sub shape mismatch.");
  ensure_pool();
  Vector c = make_zero_vector(a.n);

  cudaMemcpy(g_pool.d_vec[0], &a, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[1], &b, sizeof(Vector), cudaMemcpyHostToDevice);
  // cudaMemcpy(g_pool.d_vec[2], &c, sizeof(Vector), cudaMemcpyHostToDevice);

  int threadsPerBlock = 256;
  int blocksPerGrid = (a.n + threadsPerBlock - 1) / threadsPerBlock;

  vec_sub_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_vec[0], g_pool.d_vec[1], g_pool.d_vec[2]);

  cudaMemcpy(&c, g_pool.d_vec[2], sizeof(Vector), cudaMemcpyDeviceToHost);
  c.n = a.n; // 벡터 열의 개수 업데이트 (shape)
  return c;
}

// 행렬 곱셈
__global__ void matmul_gpu(const Matrix *A, const Matrix *B, Matrix *C) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  int total_elements = A->rows * B->cols;
  if (tid < total_elements) {
    int r = tid / B->cols;
    int c = tid % B->cols;
    float sum = 0.0f;
    for (int k = 0; k < A->cols; ++k) {
      if (A->a[r][k] == 0.0f) {
        continue;
      }
      sum += A->a[r][k] * B->a[k][c];
    }
    C->a[r][c] = sum;
  }
}

Matrix matmul(const Matrix &A, const Matrix &B) {
  require(A.cols == B.rows, "matmul shape mismatch.");
  ensure_pool();
  Matrix C = make_zero_matrix(A.rows, B.cols);

  cudaMemcpy(g_pool.d_mat[0], &A, sizeof(Matrix), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_mat[1], &B, sizeof(Matrix), cudaMemcpyHostToDevice);
  // 어짜피 Matrix C의 행렬은 A * B의 행렬로 덮어씌워질 예정이므로 복사가 필요 없음
  // cudaMemcpy(g_pool.d_mat[2], &C, sizeof(Matrix), cudaMemcpyHostToDevice);

  int total_elements = A.rows * B.cols;
  int threadsPerBlock = 256;
  int blocksPerGrid = (total_elements + threadsPerBlock - 1) / threadsPerBlock;

  matmul_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_mat[0], g_pool.d_mat[1], g_pool.d_mat[2]);

  cudaMemcpy(&C, g_pool.d_mat[2], sizeof(Matrix), cudaMemcpyDeviceToHost);
  C.rows = A.rows;
  C.cols = B.cols;
  return C;
}

// 가중치가 GPU에 미리 올라와 있는 상태의 행렬 곱셈 함수 정의
Matrix matmul_device_rhs(const Matrix &A, const Matrix *d_B, int b_rows,
                         int b_cols) {
  require(A.cols == b_rows, "matmul_device_rhs shape mismatch.");
  ensure_pool();
  Matrix C = make_zero_matrix(A.rows, b_cols);

  cudaMemcpy(g_pool.d_mat[0], &A, sizeof(Matrix), cudaMemcpyHostToDevice);

  const int total_elements = A.rows * b_cols;
  const int threadsPerBlock = 256;
  const int blocksPerGrid = (total_elements + threadsPerBlock - 1) / threadsPerBlock;
  matmul_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_mat[0], d_B,
                                                   g_pool.d_mat[2]);

  cudaMemcpy(&C, g_pool.d_mat[2], sizeof(Matrix), cudaMemcpyDeviceToHost);
  C.rows = A.rows;
  C.cols = b_cols;
  return C;
}

Matrix matmul_device_lhs(const Matrix *d_A, int a_rows, int a_cols,
                         const Matrix &B) {
  require(a_cols == B.rows, "matmul_device_lhs shape mismatch.");
  ensure_pool();
  Matrix C = make_zero_matrix(a_rows, B.cols);

  cudaMemcpy(g_pool.d_mat[1], &B, sizeof(Matrix), cudaMemcpyHostToDevice);

  const int total_elements = a_rows * B.cols;
  const int threadsPerBlock = 256;
  const int blocksPerGrid = (total_elements + threadsPerBlock - 1) / threadsPerBlock;
  matmul_gpu<<<blocksPerGrid, threadsPerBlock>>>(d_A, g_pool.d_mat[1],
                                                   g_pool.d_mat[2]);

  cudaMemcpy(&C, g_pool.d_mat[2], sizeof(Matrix), cudaMemcpyDeviceToHost);
  C.rows = a_rows;
  C.cols = B.cols;
  return C;
}

// 행렬-벡터 곱 (Matrix 1개 + Vector 2개 = 풀 안에 들어감)
__global__ void matvec_gpu(const Matrix *A, const Vector *x, Vector *y) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid < A->rows) {
    float sum = 0.0f;
    for (int j = 0; j < A->cols; ++j) {
      sum += A->a[tid][j] * x->v[j];
    }
    y->v[tid] = sum;
  }
}

__global__ void matvec_bias_gpu(const Matrix *A, const Vector *x,
                                const Vector *bias, Vector *y) {
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid == 0) y->n = A->rows;
  if (tid < A->rows) {
    float sum = bias->v[tid];
    for (int j = 0; j < A->cols; ++j) {
      sum += A->a[tid][j] * x->v[j];
    }
    y->v[tid] = sum;
  }
}

Vector matvec_bias_device_matrix(const Matrix *d_A, int rows, int cols,
                                 const Vector *d_bias, const Vector &x) {
  require(cols == x.n, "matvec_bias_device_matrix shape mismatch.");
  ensure_pool();
  Vector y = make_zero_vector(rows);

  cudaMemcpy(g_pool.d_vec[0], &x, sizeof(Vector), cudaMemcpyHostToDevice);

  const int blocksPerGrid = (rows + 255) / 256;
  matvec_bias_gpu<<<blocksPerGrid, 256>>>(d_A, g_pool.d_vec[0], d_bias,
                                          g_pool.d_vec[1]);

  cudaMemcpy(&y, g_pool.d_vec[1], sizeof(Vector), cudaMemcpyDeviceToHost);
  y.n = rows;
  return y;
}

Vector matvec(const Matrix &A, const Vector &x) {
  require(A.cols == x.n, "matvec shape mismatch.");
  ensure_pool();
  Vector y = make_zero_vector(A.rows);

  cudaMemcpy(g_pool.d_mat[0], &A, sizeof(Matrix), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[0], &x, sizeof(Vector), cudaMemcpyHostToDevice);
  // cudaMemcpy(g_pool.d_vec[1], &y, sizeof(Vector), cudaMemcpyHostToDevice);

  int threadsPerBlock = 256;
  int blocksPerGrid = (A.rows + threadsPerBlock - 1) / threadsPerBlock;

  matvec_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_mat[0], g_pool.d_vec[0], g_pool.d_vec[1]);

  cudaMemcpy(&y, g_pool.d_vec[1], sizeof(Vector), cudaMemcpyDeviceToHost);
  y.n = A.rows;
  return y;
}

// 동일하게 가중치가 미리 올라와 있는 행렬 * 벡터 곱
Vector matvec_device_matrix(const Matrix *d_A, int rows, int cols,
                            const Vector &x) {
  require(cols == x.n, "matvec_device_matrix shape mismatch.");
  ensure_pool();
  Vector y = make_zero_vector(rows);

  cudaMemcpy(g_pool.d_vec[0], &x, sizeof(Vector), cudaMemcpyHostToDevice);

  const int threadsPerBlock = 256;
  const int blocksPerGrid = (rows + threadsPerBlock - 1) / threadsPerBlock;
  matvec_gpu<<<blocksPerGrid, threadsPerBlock>>>(d_A, g_pool.d_vec[0],
                                                   g_pool.d_vec[1]);

  cudaMemcpy(&y, g_pool.d_vec[1], sizeof(Vector), cudaMemcpyDeviceToHost);
  y.n = rows;
  return y;
}

// positive_part (Matrix 2개 사용)
__global__ void positive_part_gpu(const Matrix *A, Matrix *out) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  int total_elements = A->rows * A->cols;
  if (tid < total_elements) {
    int r = tid / A->cols;
    int c = tid % A->cols;
    out->a[r][c] = pos(A->a[r][c]);
  }
}

// 행렬 양수부분만 남기기
Matrix positive_part(const Matrix &A) {
  ensure_pool();
  Matrix out = make_zero_matrix(A.rows, A.cols);

  cudaMemcpy(g_pool.d_mat[0], &A, sizeof(Matrix), cudaMemcpyHostToDevice);
  // cudaMemcpy(g_pool.d_mat[1], &out, sizeof(Matrix), cudaMemcpyHostToDevice);

  int total_elements = A.rows * A.cols;
  int threadsPerBlock = 256;
  int blocksPerGrid = (total_elements + threadsPerBlock - 1) / threadsPerBlock;

  positive_part_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_mat[0], g_pool.d_mat[1]);

  cudaMemcpy(&out, g_pool.d_mat[1], sizeof(Matrix), cudaMemcpyDeviceToHost);
  out.rows = A.rows;
  out.cols = A.cols;
  return out;
}

// Vector 양수부분만 남기기 (코드 상 분석으로는 총 4번 호출하는데 cpu로 해도 될지도? (O(n)이니까))
// 혹시 모르니까 주석 기록은 남겨놓음(필요시 바꿀 수 있게) <== 이것도 Gpool에 올려놓기?
Vector positive_part(const Vector& x) {
    Vector out = make_zero_vector(x.n);
    for (int i = 0; i < x.n; ++i) {
        out.v[i] = pos(x.v[i]);
    }
    return out;
}

// negative_part (Matrix 2개 사용)
__global__ void negative_part_gpu(const Matrix *A, Matrix *out) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  int total_elements = A->rows * A->cols;
  if (tid < total_elements) {
    int r = tid / A->cols;
    int c = tid % A->cols;
    out->a[r][c] = neg(A->a[r][c]);
  }
}

// 행렬 음수부분만 남기기
Matrix negative_part(const Matrix &A) {
  ensure_pool();
  Matrix out = make_zero_matrix(A.rows, A.cols);

  cudaMemcpy(g_pool.d_mat[0], &A, sizeof(Matrix), cudaMemcpyHostToDevice);
  // cudaMemcpy(g_pool.d_mat[1], &out, sizeof(Matrix), cudaMemcpyHostToDevice);

  int total_elements = A.rows * A.cols;
  int threadsPerBlock = 256;
  int blocksPerGrid = (total_elements + threadsPerBlock - 1) / threadsPerBlock;

  negative_part_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_mat[0], g_pool.d_mat[1]);

  cudaMemcpy(&out, g_pool.d_mat[1], sizeof(Matrix), cudaMemcpyDeviceToHost);
  out.rows = A.rows;
  out.cols = A.cols;
  return out;
}

// Vector 음수부분만 남기기 (총 4번 호출) (코드 상 분석으로는 총 4번 호출하는데 cpu로 해도 될지도? (O(n)이니까))
// 혹시 모르니까 주석 기록은 남겨놓음(필요시 바꿀 수 있게) <== 이것도 Gpool에 올려놓기? , 고정값인지는 아직 모름
Vector negative_part(const Vector& x) {
    Vector out = make_zero_vector(x.n);
    for (int i = 0; i < x.n; ++i) {
        out.v[i] = neg(x.v[i]);
    }
    return out;
}

void prepare_network_on_gpu(const FullyConnectedNetwork &net) {
  ensure_pool();

  // 한번만 실행되도록
  if (g_pool.cached_network == &net) return;

  // GPU 메모리 할당 및 주소 저장
  for (int l = 0; l < net.num_layers; ++l) { // 가중치 레이어 3개
    if (g_pool.d_weight[l] == nullptr) {        
      cudaMalloc(&g_pool.d_weight[l], sizeof(Matrix)); // 2MB * 3  
      cudaMalloc(&g_pool.d_weight_pos[l], sizeof(Matrix)); // 2MB * 3
      cudaMalloc(&g_pool.d_weight_neg[l], sizeof(Matrix)); // 2MB * 3
    }
    // 6MB + 6MB + 6MB => 18MB

    // 가중치 GPU 메모리에 복사
    //nvtxRangePushA("memcpy W,B");
    cudaMemcpy(g_pool.d_weight[l], &net.W[l], sizeof(Matrix), cudaMemcpyHostToDevice);
    cudaMemcpy(g_pool.d_weight_pos[l], &net.W[l], sizeof(Matrix), cudaMemcpyHostToDevice);
    cudaMemcpy(g_pool.d_weight_neg[l], &net.W[l], sizeof(Matrix), cudaMemcpyHostToDevice);
    cudaMemcpy(g_pool.d_bias[l], &net.b[l], sizeof(Vector), cudaMemcpyHostToDevice);
    //nvtxRangePop();

    //미리 가중치 양수/음수 부분만 남겨서 메모리 풀에 저장
    //나중에 forward 같은 데에서 계속 이걸 계산할 필요가 사라짐
    const int total_elements = net.W[l].rows * net.W[l].cols;
    const int threadsPerBlock = 256;
    const int blocksPerGrid = (total_elements + threadsPerBlock - 1) / threadsPerBlock;
    positive_part_gpu<<<blocksPerGrid, threadsPerBlock>>>(
        g_pool.d_weight[l], g_pool.d_weight_pos[l]);
    negative_part_gpu<<<blocksPerGrid, threadsPerBlock>>>(
        g_pool.d_weight[l], g_pool.d_weight_neg[l]);
  }
  g_pool.cached_network = &net;
}

// rowwise_scale (Matrix 2개 + Vector 1개 사용)
__global__ void rowwise_scale_gpu(const Matrix *A, const Vector *s, Matrix *out) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  int total_elements = A->rows * A->cols;
  if (tid < total_elements) {
    int r = tid / A->cols;
    int c = tid % A->cols;
    out->a[r][c] = A->a[r][c] * s->v[r];
  }
}

// 행렬의 i번 째 행(원소들과) 벡터의 i번째 원소를 곱하기
Matrix rowwise_scale(const Matrix &A, const Vector &s) {
  require(A.rows == s.n, "rowwise_scale shape mismatch.");
  ensure_pool();
  Matrix out = make_zero_matrix(A.rows, A.cols);

  cudaMemcpy(g_pool.d_mat[0], &A, sizeof(Matrix), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[0], &s, sizeof(Vector), cudaMemcpyHostToDevice);
  // cudaMemcpy(g_pool.d_mat[1], &out, sizeof(Matrix), cudaMemcpyHostToDevice);

  int total_elements = A.rows * A.cols;
  int threadsPerBlock = 256;
  int blocksPerGrid = (total_elements + threadsPerBlock - 1) / threadsPerBlock;

  rowwise_scale_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_mat[0], g_pool.d_vec[0], g_pool.d_mat[1]);

  cudaMemcpy(&out, g_pool.d_mat[1], sizeof(Matrix), cudaMemcpyDeviceToHost);
  out.rows = A.rows;
  out.cols = A.cols;
  return out;
}

// backward_only_iteration에 필요한 함수 
Matrix colwise_scale(const Matrix& A, const Vector& s) {
    require(A.cols == s.n, "colwise_scale shape mismatch.");
    Matrix out = make_zero_matrix(A.rows, A.cols);
    for (int i = 0; i < A.rows; ++i) {
        for (int j = 0; j < A.cols; ++j) {
            out.a[i][j] = A.a[i][j] * s.v[j];
        }
    }
    return out;
}

// elemwise_mul (Vector 3개 사용) 원소 개수가 같은 벡터의 같은 인덱스의 원소끼리 곱하기
__global__ void elemwise_mul_gpu(const Vector *A, const Vector *B, Vector *C) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid < A->n) {
    C->v[tid] = A->v[tid] * B->v[tid];
  }
}

Vector elemwise_mul(const Vector &a, const Vector &b) {
  require(a.n == b.n, "elemwise_mul shape mismatch.");
  ensure_pool();
  Vector c = make_zero_vector(a.n);

  cudaMemcpy(g_pool.d_vec[0], &a, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[1], &b, sizeof(Vector), cudaMemcpyHostToDevice);
  // cudaMemcpy(g_pool.d_vec[2], &c, sizeof(Vector), cudaMemcpyHostToDevice);

  int threadsPerBlock = 256;
  int blocksPerGrid = (a.n + threadsPerBlock - 1) / threadsPerBlock;

  elemwise_mul_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_vec[0], g_pool.d_vec[1], g_pool.d_vec[2]);

  cudaMemcpy(&c, g_pool.d_vec[2], sizeof(Vector), cudaMemcpyDeviceToHost);
  c.n = a.n;
  return c;
}

// CPU 원본 (비교용)
Vector make_eps_vec_cpu(int n, float eps) {
  Vector out = make_zero_vector(n);
  for (int i = 0; i < n; ++i) {
    out.v[i] = eps;
  }
  return out;
}

// 엡실론 벡터 만들기 (Vector 1개 사용)
__global__ void make_eps_vec_gpu(Vector *out, int n, float eps) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < n) {
    out->v[tid] = eps;
  }
}

Vector make_eps_vec(int n, float eps) {
  ensure_pool();
  Vector out = make_zero_vector(n);

  // cudaMemcpy(g_pool.d_vec[0], &out, sizeof(Vector), cudaMemcpyHostToDevice);

  int threadsPerBlock = 256;
  int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
  if (blocksPerGrid == 0) blocksPerGrid = 1;

  make_eps_vec_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_vec[0], n, eps);

  cudaMemcpy(&out, g_pool.d_vec[0], sizeof(Vector), cudaMemcpyDeviceToHost);
  out.n = n;
  return out;
}

// affine_min (Matrix 1개 + Vector 5개 사용)
__global__ void affine_min_gpu(const Matrix *A, const Vector *c,
                               const Vector *xl, const Vector *xu,
                               Vector *out) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid < A->rows) {
    float sum = c->v[tid];
    for (int j = 0; j < A->cols; ++j) {
      float aij = A->a[tid][j];
      sum += pos(aij) * xl->v[j] + neg(aij) * xu->v[j];
    }
    out->v[tid] = sum;
  }
}

Vector affine_min(const Matrix &A, const Vector &c, const Vector &x0,
                  float eps) {
  require(A.rows == c.n && A.cols == x0.n, "affine_min shape mismatch.");
  ensure_pool();

  const Vector e = make_eps_vec(x0.n, eps);
  const Vector xl = vec_sub(x0, e);
  const Vector xu = vec_add(x0, e);
  Vector out = make_zero_vector(A.rows);

  // Matrix 1개 + Vector 5개 사용 (풀 범위 내)
  cudaMemcpy(g_pool.d_mat[0], &A, sizeof(Matrix), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[0], &c, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[1], &xl, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[2], &xu, sizeof(Vector), cudaMemcpyHostToDevice);
  // cudaMemcpy(g_pool.d_vec[3], &out, sizeof(Vector), cudaMemcpyHostToDevice);

  int threadsPerBlock = 256;
  int blocksPerGrid = (A.rows + threadsPerBlock - 1) / threadsPerBlock;

  affine_min_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_mat[0], g_pool.d_vec[0],
                                                     g_pool.d_vec[1], g_pool.d_vec[2],
                                                     g_pool.d_vec[3]);

  cudaMemcpy(&out, g_pool.d_vec[3], sizeof(Vector), cudaMemcpyDeviceToHost);
  out.n = A.rows;
  return out;
}

// affine_max (Matrix 1개 + Vector 5개 사용)
__global__ void affine_max_gpu(const Matrix *A, const Vector *c,
                               const Vector *xl, const Vector *xu,
                               Vector *out) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid < A->rows) {
    float sum = c->v[tid];
    for (int j = 0; j < A->cols; ++j) {
      float aij = A->a[tid][j];
      sum += pos(aij) * xu->v[j] + neg(aij) * xl->v[j];
    }
    out->v[tid] = sum;
  }
}

Vector affine_max(const Matrix &A, const Vector &c, const Vector &x0,
                  float eps) {
  require(A.rows == c.n && A.cols == x0.n, "affine_max shape mismatch.");
  ensure_pool();

  const Vector e = make_eps_vec(x0.n, eps);
  const Vector xl = vec_sub(x0, e);
  const Vector xu = vec_add(x0, e);
  Vector out = make_zero_vector(A.rows);

  cudaMemcpy(g_pool.d_mat[0], &A, sizeof(Matrix), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[0], &c, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[1], &xl, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[2], &xu, sizeof(Vector), cudaMemcpyHostToDevice);
  // cudaMemcpy(g_pool.d_vec[3], &out, sizeof(Vector), cudaMemcpyHostToDevice);

  int threadsPerBlock = 256;
  int blocksPerGrid = (A.rows + threadsPerBlock - 1) / threadsPerBlock;

  affine_max_gpu<<<blocksPerGrid, threadsPerBlock>>>(g_pool.d_mat[0], g_pool.d_vec[0],
                                                     g_pool.d_vec[1], g_pool.d_vec[2],
                                                     g_pool.d_vec[3]);

  cudaMemcpy(&out, g_pool.d_vec[3], sizeof(Vector), cudaMemcpyDeviceToHost);
  out.n = A.rows;
  return out;
}

// relu_relax (Vector 6개 사용 - 풀 최대)
__global__ void relu_relax_gpu(const Vector *lower, const Vector *upper,
                               Vector *alpha_l, Vector *beta_l, Vector *alpha_u,
                               Vector *beta_u) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid < lower->n) {
    float l = lower->v[tid];
    float u = upper->v[tid];
    assert(l <= u);

    if (l >= 0.0f) {
      alpha_l->v[tid] = 1.0f;
      alpha_u->v[tid] = 1.0f;
    } else if (u <= 0.0f) {
      // keep zeros
    } else {
      float denom = u - l;
      alpha_u->v[tid] = u / denom;
      beta_u->v[tid] = -u * l / denom;

      bool use_identity_lower = fabsf(l) < fabsf(u);
      alpha_l->v[tid] = use_identity_lower ? 1.0f : 0.0f;
      beta_l->v[tid] = 0.0f;
    }
  }
}

inline void set_matrix_shape(Matrix *d_matrix, int rows, int cols) {
  const int shape[2] = {rows, cols};
  cudaMemcpy(d_matrix, shape, sizeof(shape), cudaMemcpyHostToDevice);
}

inline void set_vector_size(Vector *d_vector, int n) {
  cudaMemcpy(d_vector, &n, sizeof(n), cudaMemcpyHostToDevice);
}

__global__ void matmul_pair_add_gpu(const Matrix *A1, const Matrix *B1,
                                    const Matrix *A2, const Matrix *B2,
                                    Matrix *out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = A1->rows * B1->cols;
  if (tid == 0) {
    out->rows = A1->rows;
    out->cols = B1->cols;
  }
  if (tid < total) {
    const int r = tid / B1->cols;
    const int c = tid % B1->cols;
    float sum = 0.0f;
    for (int k = 0; k < A1->cols; ++k) {
      sum += A1->a[r][k] * B1->a[k][c]
           + A2->a[r][k] * B2->a[k][c];
    }
    out->a[r][c] = sum;
  }
}

__global__ void matvec_pair_bias_gpu(const Matrix *A1, const Vector *x1,
                                     const Matrix *A2, const Vector *x2,
                                     const Vector *bias, Vector *out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) out->n = A1->rows;
  if (tid < A1->rows) {
    float sum = bias->v[tid];
    for (int j = 0; j < A1->cols; ++j) {
      sum += A1->a[tid][j] * x1->v[j]
           + A2->a[tid][j] * x2->v[j];
    }
    out->v[tid] = sum;
  }
}

// Forward lower/upper matmul 통합
__global__ void matmul_bound_pair_gpu(
    const Matrix *weight_pos, const Matrix *lower_in,
    const Matrix *weight_neg, const Matrix *upper_in,
    Matrix *lower_out, Matrix *upper_out) {
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  const int total = weight_pos->rows * lower_in->cols;
  if (tid == 0) {
    lower_out->rows = weight_pos->rows;
    lower_out->cols = lower_in->cols;
    upper_out->rows = weight_pos->rows;
    upper_out->cols = lower_in->cols;
  }
  if (tid < total) {
    const int r = tid / lower_in->cols;
    const int c = tid % lower_in->cols;
    float lower_sum = 0.0f;
    float upper_sum = 0.0f;
    for (int k = 0; k < weight_pos->cols; ++k) {
      const float wp = weight_pos->a[r][k];
      const float wn = weight_neg->a[r][k];
      const float lower_value = lower_in->a[k][c];
      const float upper_value = upper_in->a[k][c];
      lower_sum += wp * lower_value + wn * upper_value;
      upper_sum += wp * upper_value + wn * lower_value;
    }
    lower_out->a[r][c] = lower_sum;
    upper_out->a[r][c] = upper_sum;
  }
}

// Forward CROWN: calculate lower and upper pre-activation constants together.
__global__ void matvec_bound_pair_bias_gpu(
    const Matrix *weight_pos, const Vector *lower_in,
    const Matrix *weight_neg, const Vector *upper_in,
    const Vector *bias, Vector *lower_out, Vector *upper_out) {
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid == 0) {
    lower_out->n = weight_pos->rows;
    upper_out->n = weight_pos->rows;
  }
  if (tid < weight_pos->rows) {
    float lower_sum = bias->v[tid];
    float upper_sum = bias->v[tid];
    for (int j = 0; j < weight_pos->cols; ++j) {
      const float wp = weight_pos->a[tid][j];
      const float wn = weight_neg->a[tid][j];
      const float lower_value = lower_in->v[j];
      const float upper_value = upper_in->v[j];
      lower_sum += wp * lower_value + wn * upper_value;
      upper_sum += wp * upper_value + wn * lower_value;
    }
    lower_out->v[tid] = lower_sum;
    upper_out->v[tid] = upper_sum;
  }
}

__global__ void elemwise_affine_fused_gpu(const Vector *alpha,
                                           const Vector *value,
                                           const Vector *beta, Vector *out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < alpha->n) {
    out->v[tid] = alpha->v[tid] * value->v[tid] + beta->v[tid];
  }
}

__global__ void elemwise_affine_pair_gpu(
    const Vector *lower_alpha, const Vector *lower_value,
    const Vector *lower_beta, const Vector *upper_alpha,
    const Vector *upper_value, const Vector *upper_beta,
    Vector *lower_out, Vector *upper_out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    lower_out->n = lower_alpha->n;
    upper_out->n = lower_alpha->n;
  }
  if (tid < lower_alpha->n) {
    lower_out->v[tid] = lower_alpha->v[tid] * lower_value->v[tid]
                      + lower_beta->v[tid];
    upper_out->v[tid] = upper_alpha->v[tid] * upper_value->v[tid]
                      + upper_beta->v[tid];
  }
}

__global__ void rowwise_scale_pair_gpu(
    const Matrix *lower_in, const Vector *lower_scale,
    const Matrix *upper_in, const Vector *upper_scale,
    Matrix *lower_out, Matrix *upper_out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = lower_in->rows * lower_in->cols;
  if (tid == 0) {
    lower_out->rows = lower_in->rows;
    lower_out->cols = lower_in->cols;
    upper_out->rows = upper_in->rows;
    upper_out->cols = upper_in->cols;
  }
  if (tid < total) {
    const int r = tid / lower_in->cols;
    const int c = tid % lower_in->cols;
    lower_out->a[r][c] = lower_in->a[r][c] * lower_scale->v[r];
    upper_out->a[r][c] = upper_in->a[r][c] * upper_scale->v[r];
  }
}

// row scaling과 affine update 통합
__global__ void rowwise_scale_and_affine_pair_gpu(
    const Matrix *lower_in, const Vector *lower_scale,
    const Vector *lower_value, const Vector *lower_beta,
    const Matrix *upper_in, const Vector *upper_scale,
    const Vector *upper_value, const Vector *upper_beta,
    Matrix *lower_out, Matrix *upper_out,
    Vector *lower_out_value, Vector *upper_out_value) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int matrix_total = lower_in->rows * lower_in->cols;

  if (tid == 0) {
    lower_out->rows = lower_in->rows;
    lower_out->cols = lower_in->cols;
    upper_out->rows = upper_in->rows;
    upper_out->cols = upper_in->cols;
    lower_out_value->n = lower_scale->n;
    upper_out_value->n = upper_scale->n;
  }

  if (tid < matrix_total) {
    const int r = tid / lower_in->cols;
    const int c = tid % lower_in->cols;
    lower_out->a[r][c] = lower_in->a[r][c] * lower_scale->v[r];
    upper_out->a[r][c] = upper_in->a[r][c] * upper_scale->v[r];
  }

  if (tid < lower_scale->n) {
    lower_out_value->v[tid] = lower_scale->v[tid] * lower_value->v[tid]
                             + lower_beta->v[tid];
    upper_out_value->v[tid] = upper_scale->v[tid] * upper_value->v[tid]
                             + upper_beta->v[tid];
  }
}

__global__ void affine_minmax_pair_gpu(
    const Matrix *lower_A, const Vector *lower_c,
    const Matrix *upper_A, const Vector *upper_c,
    const Vector *xl, const Vector *xu,
    Vector *lower_out, Vector *upper_out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    lower_out->n = lower_A->rows;
    upper_out->n = upper_A->rows;
  }
  if (tid < lower_A->rows) {
    float lower_sum = lower_c->v[tid];
    float upper_sum = upper_c->v[tid];
    for (int j = 0; j < lower_A->cols; ++j) {
      const float lower_value = lower_A->a[tid][j];
      const float upper_value = upper_A->a[tid][j];
      lower_sum += pos(lower_value) * xl->v[j]
                 + neg(lower_value) * xu->v[j];
      upper_sum += pos(upper_value) * xu->v[j]
                 + neg(upper_value) * xl->v[j];
    }
    lower_out->v[tid] = lower_sum;
    upper_out->v[tid] = upper_sum;
  }
}

__global__ void cache_relaxation_layer_gpu(
    const Vector *alpha_l, const Vector *beta_l,
    const Vector *alpha_u, const Vector *beta_u,
    Vector *cached_alpha_l, Vector *cached_beta_l,
    Vector *cached_alpha_u, Vector *cached_beta_u) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    cached_alpha_l->n = alpha_l->n;
    cached_beta_l->n = beta_l->n;
    cached_alpha_u->n = alpha_u->n;
    cached_beta_u->n = beta_u->n;
  }
  if (tid < alpha_l->n) {
    cached_alpha_l->v[tid] = alpha_l->v[tid];
    cached_beta_l->v[tid] = beta_l->v[tid];
    cached_alpha_u->v[tid] = alpha_u->v[tid];
    cached_beta_u->v[tid] = beta_u->v[tid];
  }
}

// Relaxation 계산과 cache 저장 통합
__global__ void relu_relax_and_cache_gpu(
    const Vector *lower, const Vector *upper,
    Vector *alpha_l, Vector *beta_l,
    Vector *alpha_u, Vector *beta_u,
    Vector *cached_alpha_l, Vector *cached_beta_l,
    Vector *cached_alpha_u, Vector *cached_beta_u) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    alpha_l->n = lower->n;
    beta_l->n = lower->n;
    alpha_u->n = lower->n;
    beta_u->n = lower->n;
    cached_alpha_l->n = lower->n;
    cached_beta_l->n = lower->n;
    cached_alpha_u->n = lower->n;
    cached_beta_u->n = lower->n;
  }
  if (tid >= lower->n) return;

  const float l = lower->v[tid];
  const float u = upper->v[tid];
  float al, bl, au, bu;
  if (l >= 0.0f) {
    al = 1.0f; bl = 0.0f;
    au = 1.0f; bu = 0.0f;
  } else if (u <= 0.0f) {
    al = 0.0f; bl = 0.0f;
    au = 0.0f; bu = 0.0f;
  } else {
    const float slope = u / (u - l);
    al = fabsf(l) < fabsf(u) ? 1.0f : 0.0f;
    bl = 0.0f;
    au = slope;
    bu = -u * l / (u - l);
  }

  alpha_l->v[tid] = al;
  beta_l->v[tid] = bl;
  alpha_u->v[tid] = au;
  beta_u->v[tid] = bu;
  cached_alpha_l->v[tid] = al;
  cached_beta_l->v[tid] = bl;
  cached_alpha_u->v[tid] = au;
  cached_beta_u->v[tid] = bu;
}

__global__ void linear_relax_and_cache_gpu(
    Vector *alpha_l, Vector *beta_l,
    Vector *alpha_u, Vector *beta_u, int n,
    Vector *cached_alpha_l, Vector *cached_beta_l,
    Vector *cached_alpha_u, Vector *cached_beta_u) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    alpha_l->n = n;
    beta_l->n = n;
    alpha_u->n = n;
    beta_u->n = n;
    cached_alpha_l->n = n;
    cached_beta_l->n = n;
    cached_alpha_u->n = n;
    cached_beta_u->n = n;
  }
  if (tid < n) {
    alpha_l->v[tid] = 1.0f;
    beta_l->v[tid] = 0.0f;
    alpha_u->v[tid] = 1.0f;
    beta_u->v[tid] = 0.0f;
    cached_alpha_l->v[tid] = 1.0f;
    cached_beta_l->v[tid] = 0.0f;
    cached_alpha_u->v[tid] = 1.0f;
    cached_beta_u->v[tid] = 0.0f;
  }
}

__global__ void relu_relax_full_gpu(const Vector *lower, const Vector *upper,
                                    Vector *alpha_l, Vector *beta_l,
                                    Vector *alpha_u, Vector *beta_u) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    alpha_l->n = lower->n;
    beta_l->n = lower->n;
    alpha_u->n = lower->n;
    beta_u->n = lower->n;
  }
  if (tid >= lower->n) return;
  const float l = lower->v[tid];
  const float u = upper->v[tid];
  if (l >= 0.0f) {
    alpha_l->v[tid] = 1.0f; beta_l->v[tid] = 0.0f;
    alpha_u->v[tid] = 1.0f; beta_u->v[tid] = 0.0f;
  } else if (u <= 0.0f) {
    alpha_l->v[tid] = 0.0f; beta_l->v[tid] = 0.0f;
    alpha_u->v[tid] = 0.0f; beta_u->v[tid] = 0.0f;
  } else {
    const float slope = u / (u - l);
    alpha_u->v[tid] = slope; beta_u->v[tid] = -u * l / (u - l);
    alpha_l->v[tid] = fabsf(l) < fabsf(u) ? 1.0f : 0.0f;
    beta_l->v[tid] = 0.0f;
  }
}

__global__ void linear_relax_full_gpu(Vector *alpha_l, Vector *beta_l,
                                      Vector *alpha_u, Vector *beta_u, int n) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    alpha_l->n = n;
    beta_l->n = n;
    alpha_u->n = n;
    beta_u->n = n;
  }
  if (tid < n) {
    alpha_l->v[tid] = 1.0f; beta_l->v[tid] = 0.0f;
    alpha_u->v[tid] = 1.0f; beta_u->v[tid] = 0.0f;
  }
}

void relu_relax(const Vector &lower, const Vector &upper, Vector &alpha_l,
                Vector &beta_l, Vector &alpha_u, Vector &beta_u) {
  require(lower.n == upper.n, "relu_relax shape mismatch.");
  ensure_pool();

  alpha_l = make_zero_vector(lower.n);
  beta_l = make_zero_vector(lower.n);
  alpha_u = make_zero_vector(lower.n);
  beta_u = make_zero_vector(lower.n);

  // Vector 슬롯 6개 전부 사용
  cudaMemcpy(g_pool.d_vec[0], &lower, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[1], &upper, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[2], &alpha_l, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[3], &beta_l, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[4], &alpha_u, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(g_pool.d_vec[5], &beta_u, sizeof(Vector), cudaMemcpyHostToDevice);

  int threadsPerBlock = 256;
  int blocksPerGrid = (lower.n + threadsPerBlock - 1) / threadsPerBlock;

  relu_relax_gpu<<<blocksPerGrid, threadsPerBlock>>>(
      g_pool.d_vec[0], g_pool.d_vec[1], g_pool.d_vec[2], g_pool.d_vec[3],
      g_pool.d_vec[4], g_pool.d_vec[5]);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::cerr << "CUDA error in relu_relax_gpu launch: "
              << cudaGetErrorString(err) << "\n";
  }

  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::cerr << "CUDA error during relu_relax_gpu execution: "
              << cudaGetErrorString(err) << "\n";
    throw std::runtime_error("relu_relax_gpu 실행 중 에러 발생");
  }

  cudaMemcpy(&alpha_l, g_pool.d_vec[2], sizeof(Vector), cudaMemcpyDeviceToHost);
  cudaMemcpy(&beta_l, g_pool.d_vec[3], sizeof(Vector), cudaMemcpyDeviceToHost);
  cudaMemcpy(&alpha_u, g_pool.d_vec[4], sizeof(Vector), cudaMemcpyDeviceToHost);
  cudaMemcpy(&beta_u, g_pool.d_vec[5], sizeof(Vector), cudaMemcpyDeviceToHost);
}

// sigmoid_relax (CPU - my_lirpa.cu와 동일, GPU 포팅 불필요)
// bisect_root 와 sigmoid_relax는 수학적 정밀도가 필요하므로 double 유지
double bisect_root(double lo, double hi,
                   const std::function<double(double)> &fn, int max_iter = 80,
                   double tol = 1e-12) {
  double flo = fn(lo);
  double fhi = fn(hi);

  if (std::abs(flo) < tol) return lo;
  if (std::abs(fhi) < tol) return hi;

  if (flo * fhi > 0.0) {
    constexpr int GRID = 257;
    std::array<double, GRID> xs{};
    std::array<double, GRID> vals{};
    for (int i = 0; i < GRID; ++i) {
      xs[i] = lo + (hi - lo) * static_cast<double>(i) /
                       static_cast<double>(GRID - 1);
      vals[i] = fn(xs[i]);
    }
    int best = 0;
    double best_abs = std::abs(vals[0]);
    for (int i = 1; i < GRID; ++i) {
      const double cur = std::abs(vals[i]);
      if (cur < best_abs) { best_abs = cur; best = i; }
    }
    bool found = false;
    for (int i = 0; i < GRID - 1; ++i) {
      if (vals[i] == 0.0 || vals[i] * vals[i + 1] <= 0.0) {
        lo = xs[i]; hi = xs[i + 1]; flo = vals[i]; found = true; break;
      }
    }
    if (!found) return xs[best];
  }

  for (int it = 0; it < max_iter; ++it) {
    const double mid = 0.5 * (lo + hi);
    const double fmid = fn(mid);
    if (std::abs(fmid) < tol || std::abs(hi - lo) < tol) return mid;
    if (flo * fmid <= 0.0) { hi = mid; }
    else { lo = mid; flo = fmid; }
  }
  return 0.5 * (lo + hi);
}

void sigmoid_relax(const Vector &lower, const Vector &upper, Vector &alpha_l,
                   Vector &beta_l, Vector &alpha_u, Vector &beta_u) {
  require(lower.n == upper.n, "sigmoid_relax shape mismatch.");
  alpha_l = make_zero_vector(lower.n);
  beta_l = make_zero_vector(lower.n);
  alpha_u = make_zero_vector(lower.n);
  beta_u = make_zero_vector(lower.n);

  // sigmoid_relax는 수학적 정확도를 위해 내부 계산은 double로 수행하고
  // 최종 결과만 float Vector에 저장한다.
  for (int i = 0; i < lower.n; ++i) {
    const double l = static_cast<double>(lower.v[i]);
    const double u = static_cast<double>(upper.v[i]);
    require(l <= u, "Invalid interval in sigmoid_relax.");

    if (std::abs(u - l) < 1e-14) {
      const double slope = sigmoid_prime_double(l);
      const double intercept = sigmoid_double(l) - slope * l;
      alpha_l.v[i] = static_cast<float>(slope);
      beta_l.v[i]  = static_cast<float>(intercept);
      alpha_u.v[i] = static_cast<float>(slope);
      beta_u.v[i]  = static_cast<float>(intercept);
      continue;
    }

    if (l >= 0.0) {
      const double slope_sec = (sigmoid_double(u) - sigmoid_double(l)) / (u - l);
      alpha_l.v[i] = static_cast<float>(slope_sec);
      beta_l.v[i]  = static_cast<float>(sigmoid_double(u) - slope_sec * u);
      const double x0 = 0.5 * (l + u);
      const double slope_tan = sigmoid_prime_double(x0);
      alpha_u.v[i] = static_cast<float>(slope_tan);
      beta_u.v[i]  = static_cast<float>(sigmoid_double(x0) - slope_tan * x0);
    } else if (u <= 0.0) {
      const double x0 = 0.5 * (l + u);
      const double slope_tan = sigmoid_prime_double(x0);
      alpha_l.v[i] = static_cast<float>(slope_tan);
      beta_l.v[i]  = static_cast<float>(sigmoid_double(x0) - slope_tan * x0);
      const double slope_sec = (sigmoid_double(u) - sigmoid_double(l)) / (u - l);
      alpha_u.v[i] = static_cast<float>(slope_sec);
      beta_u.v[i]  = static_cast<float>(sigmoid_double(u) - slope_sec * u);
    } else {
      const double su = sigmoid_double(u);
      const auto fn_lower = [su, u](double d) {
        return (su - sigmoid_double(d)) / (u - d) - sigmoid_prime_double(d);
      };
      const double du = bisect_root(l, 0.0, fn_lower);

      const double sl = sigmoid_double(l);
      const auto fn_upper = [sl, l](double d) {
        return (sigmoid_double(d) - sl) / (d - l) - sigmoid_prime_double(d);
      };
      const double dl = bisect_root(0.0, u, fn_upper);

      const double slope_lower = sigmoid_prime_double(du);
      alpha_l.v[i] = static_cast<float>(slope_lower);
      beta_l.v[i]  = static_cast<float>(sigmoid_double(du) - slope_lower * du);

      const double slope_upper = sigmoid_prime_double(dl);
      alpha_u.v[i] = static_cast<float>(slope_upper);
      beta_u.v[i]  = static_cast<float>(sigmoid_double(dl) - slope_upper * dl);
    }

    double lower_violation = 0.0;
    double upper_violation = 0.0;
    constexpr int SAMPLES = 1001;
    for (int k = 0; k < SAMPLES; ++k) {
      const double x = l + (u - l) * static_cast<double>(k) /
                               static_cast<double>(SAMPLES - 1);
      const double y = sigmoid_double(x);
      lower_violation = std::max(lower_violation,
          static_cast<double>(alpha_l.v[i]) * x + static_cast<double>(beta_l.v[i]) - y);
      upper_violation = std::max(upper_violation,
          y - (static_cast<double>(alpha_u.v[i]) * x + static_cast<double>(beta_u.v[i])));
    }
    if (lower_violation > 1e-10) { beta_l.v[i] -= static_cast<float>(lower_violation + 1e-10); }
    if (upper_violation > 1e-10) { beta_u.v[i] += static_cast<float>(upper_violation + 1e-10); }
  }
}

// 신경망 관련 함수 (my_lirpa.cu와 동일)
ActivationType parse_activation(const std::string &name) {
  std::string lower = name;
  for (char &ch : lower) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  if (lower == "relu") return ActivationType::Relu;
  if (lower == "sigmoid") return ActivationType::Sigmoid;
  if (lower == "linear") return ActivationType::Linear;
  throw std::invalid_argument("Unsupported activation: " + name);
}

// make_network: 외부 파일 로딩과의 호환을 위해 double 인터페이스 유지
// 내부에서 float으로 변환하여 저장
FullyConnectedNetwork make_network(int num_layers, const int *layer_in_dim, const int *layer_out_dim,
             const double W_data[MAX_LAYERS][MAX_DIM][MAX_DIM],
             const double b_data[MAX_LAYERS][MAX_DIM],
             const std::string *activations) {
  require(num_layers >= 1 && num_layers <= MAX_LAYERS, "num_layers out of bounds.");
  FullyConnectedNetwork net;
  net.num_layers = num_layers;

  for (int l = 0; l < num_layers; ++l) {
    const int in_d = layer_in_dim[l];
    const int out_d = layer_out_dim[l];
    require(in_d >= 1 && in_d <= MAX_DIM, "layer_in_dim out of bounds.");
    require(out_d >= 1 && out_d <= MAX_DIM, "layer_out_dim out of bounds.");

    net.layer_in_dim[l] = in_d;
    net.layer_out_dim[l] = out_d;
    net.W[l] = make_zero_matrix(out_d, in_d);
    net.b[l] = make_zero_vector(out_d);
    net.act[l] = parse_activation(activations[l]);

    for (int i = 0; i < out_d; ++i) {
      net.b[l].v[i] = static_cast<float>(b_data[l][i]);
      for (int j = 0; j < in_d; ++j) {
        net.W[l].a[i][j] = static_cast<float>(W_data[l][i][j]);
      }
    }

    if (l > 0) {
      require(net.layer_out_dim[l - 1] == in_d, "Layer dimension mismatch.");
    }
  }
  return net;
}

int network_input_dim(const FullyConnectedNetwork &net) {
  return net.layer_in_dim[0];
}

int network_output_dim(const FullyConnectedNetwork &net) {
  return net.layer_out_dim[net.num_layers - 1];
}

__global__ void apply_activation_gpu(ActivationType act, Vector *A){
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < A->n){
    if(act == ActivationType::Relu){
      A->v[tid] = relu(A->v[tid]);
    }
    else if(act == ActivationType::Sigmoid){
      A->v[tid] = sigmoid(A->v[tid]);
    }
    else if(act == ActivationType::Linear){
      //unchanged
    }
  }
}

Vector apply_activation(const Vector &s, const ActivationType act){
  ensure_pool();
  Vector out = s;

  cudaMemcpy(g_pool.d_vec[0], &out, sizeof(Vector), cudaMemcpyHostToDevice);

  int threadsPerBlock = 256;
  int blocksPerGrid = (out.n + threadsPerBlock - 1) / threadsPerBlock;

  apply_activation_gpu<<<blocksPerGrid, threadsPerBlock>>>(act, g_pool.d_vec[0]);

  cudaMemcpy(&out, g_pool.d_vec[0], sizeof(Vector), cudaMemcpyDeviceToHost);
  return out;
}

// 신경망 순전파 (추론)
// 인자로 신경망 , 입력값(256개)
Vector network_forward(const FullyConnectedNetwork &net, const Vector &x) {
  require(x.n == network_input_dim(net),
          "network_forward input dimension mismatch.");
  prepare_network_on_gpu(net);
  
  // 1. 입력 데이터를 처음에 단 한 번만 GPU로 복사 (H2D)
  cudaMemcpy(g_pool.d_vec[0], &x, sizeof(Vector), cudaMemcpyHostToDevice);
  
  // 사용할 입력, 출력 벡터 포인터 선언
  Vector *d_in = g_pool.d_vec[0];
  Vector *d_out = g_pool.d_vec[1];

  for (int l = 0; l < net.num_layers; ++l) {
    const int rows = net.W[l].rows;
    const int blocksPerGrid = (rows + 255) / 256;
    
    // 2. GPU 내부에서 행렬곱 + Bias 덧셈 실행
    matvec_bias_gpu<<<blocksPerGrid, 256>>>(g_pool.d_weight[l], d_in, g_pool.d_bias[l], d_out);
    
    // 3. GPU 내부에서 활성화 함수 적용
    // 여기서 CPU 메모리에 있는 net.act[l]를 사용했는데, CUDA 커널 인자 방식을 이해해야함
    apply_activation_gpu<<<blocksPerGrid, 256>>>(net.act[l], d_out);
    
    // 4. 다음 레이어의 입력을 현재 출력으로 스왑
    std::swap(d_in, d_out);
  }
  
  // 5. 모든 레이어를 통과한 최종 결과만 단 한 번 CPU로 복사 (D2H)
  // (마지막 루프에서 스왑되었으므로 최종 결과는 d_in에 있음)
  Vector f = make_zero_vector(network_output_dim(net));
  cudaMemcpy(&f, d_in, sizeof(Vector), cudaMemcpyDeviceToHost);
  
  return f;
}

// CROWN 알고리즘 

// 입력의 차원에 맞는 단위행렬, 영벡터 복사 안하고 GPU에서 직접 만들기 (공용 커널 퓨전 함수)
__global__ void initialize_bound_state_gpu(
    Matrix *lower_M, Matrix *upper_M, Vector *lower_p, Vector *upper_p, // 초기화 대상
    int matrix_rows, int matrix_cols, int vector_n,  // 256 256 (행렬크기) 256 (입력차원)
    bool default_lower_M, bool default_upper_M,
    bool default_lower_p, bool default_upper_p) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x; // i * 256  + 스레드 idx
  const int matrix_elements = matrix_rows * matrix_cols;

  // tid 0번이 lower/upper M의 shape 설정
  if (tid == 0) {
    if (default_lower_M) {
      lower_M->rows = matrix_rows;
      lower_M->cols = matrix_cols;
    }
    if (default_upper_M) {
      upper_M->rows = matrix_rows;
      upper_M->cols = matrix_cols;
    }
    if (default_lower_p) lower_p->n = vector_n;
    if (default_upper_p) upper_p->n = vector_n;
  }

  // tid 하나하나가 256 * 256의 자리 하나를 차지하고 청소함 블록 하나가 한 행을 차지한다고 보면 될듯?
  if (tid < matrix_elements) {
    const int r = tid / matrix_cols;
    const int c = tid % matrix_cols;
    if (default_lower_M) lower_M->a[r][c] = (r == c) ? 1.0f : 0.0f;
    if (default_upper_M) upper_M->a[r][c] = (r == c) ? 1.0f : 0.0f;
  }

  if (tid < vector_n) {
    if (default_lower_p) lower_p->v[tid] = 0.0f;
    if (default_upper_p) upper_p->v[tid] = 0.0f;
  }
}

// materialze_host_result : 호스트(cpu)로 전달(memcpy)해줄지 결정 , true면 전달 false면 전달x
ForwardBoundResult lirpa_forward_bound_impl(const FullyConnectedNetwork &net,
                                            const Vector &x0, double eps,
                                            bool materialize_layer_bounds=false, bool materialize_final_affine=false, bool materialize_final_bounds=true) {
  require(x0.n == network_input_dim(net),
          "lirpa_forward_bound input dimension mismatch.");
  prepare_network_on_gpu(net);
  ForwardBoundResult out;
  out.num_layer_bounds = net.num_layers;

  Matrix *const lower_A = g_pool.d_fwd_mat[0];     // 원본: current.lower_A (동시에 post 역할도 겸함)
  Matrix *const upper_A = g_pool.d_fwd_mat[1];     // 원본: current.upper_A 
  Matrix *const pre_lower_A = g_pool.d_fwd_mat[2]; // 원본: pre.lower_A
  Matrix *const pre_upper_A = g_pool.d_fwd_mat[3]; // 원본: pre.upper_A
  Vector *const lower_c = g_pool.d_fwd_vec[0];     // 원본: current.lower_c
  Vector *const upper_c = g_pool.d_fwd_vec[1];     // 원본: current.upper_c
  Vector *const pre_lower_c = g_pool.d_fwd_vec[2]; // 원본: pre.lower_c
  Vector *const pre_upper_c = g_pool.d_fwd_vec[3]; // 원본: pre.upper_c
  Vector *const pre_lower = g_pool.d_fwd_vec[4];   // 원본: pre_lower (입력 최솟값)
  Vector *const pre_upper = g_pool.d_fwd_vec[5];   // 원본: pre_upper (입력 최댓값)
  Vector *const alpha_l = g_pool.d_fwd_vec[6];     // 원본: alpha_l
  Vector *const beta_l = g_pool.d_fwd_vec[7];      // 원본: beta_l
  Vector *const alpha_u = g_pool.d_fwd_vec[8];     // 원본: alpha_u
  Vector *const beta_u = g_pool.d_fwd_vec[9];      // 원본: beta_u
  Vector *const d_xl = g_pool.d_fwd_vec[12];       // 입력 박스 최솟값 (x0 - eps)
  Vector *const d_xu = g_pool.d_fwd_vec[13];       // 입력 박스 최댓값 (x0 + eps)


  const int in_dim = network_input_dim(net);
  const int eye_blocks = (in_dim * in_dim + 255) / 256;
  initialize_bound_state_gpu<<<eye_blocks, 256>>>(
      lower_A, upper_A, lower_c, upper_c,
      in_dim, in_dim, in_dim,
      true, true, true, true);

  // x0 + eps , x0 - eps 만들기
  Vector xl = x0, xu = x0;
  for (int i = 0; i < in_dim; ++i) { xl.v[i] -= eps; xu.v[i] += eps; }
  cudaMemcpy(d_xl, &xl, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(d_xu, &xu, sizeof(Vector), cudaMemcpyHostToDevice);

  for (int l = 0; l < net.num_layers; ++l) {
    const Matrix *d_W_pos = g_pool.d_weight_pos[l];
    const Matrix *d_W_neg = g_pool.d_weight_neg[l];
    const int weight_rows = net.W[l].rows;
    const int matrix_elements = weight_rows * in_dim;
    const int matrix_blocks = (matrix_elements + 255) / 256;

    // 기존 : matmul_pair_add_gpu<<<matrix_blocks, 256>>>를 2번 호출해서 upper_A, lower_A를 각각 계산
    matmul_bound_pair_gpu<<<matrix_blocks, 256>>>(
        d_W_pos, lower_A, d_W_neg, upper_A, pre_lower_A, pre_upper_A);


    // 편향(Bias) 계산 원본: pre.lower_c = W_pos*lower_c + W_neg*upper_c + b
    const int vector_blocks = (weight_rows + 255) / 256;
    const Vector *d_bias = g_pool.d_bias[l];
    // 기존 : matvec_pair_add_gpu<<<vector_blocks, 256>>>를 2번 호출해서 upper_c, lower_c를 각각 계산
    matvec_bound_pair_bias_gpu<<<vector_blocks, 256>>>(
        d_W_pos, lower_c, d_W_neg, upper_c, d_bias, pre_lower_c, pre_upper_c);

    // 구체적 수치로 변환, 원본: pre_lower = affine_min(pre.lower_A, ...)
    affine_minmax_pair_gpu<<<vector_blocks, 256>>>(
        pre_lower_A, pre_lower_c, pre_upper_A, pre_upper_c,
        d_xl, d_xu, pre_lower, pre_upper);
    
    // Relaxation, 원본: relu_relax(pre_lower, ...)
    if (net.act[l] == ActivationType::Relu) {
      relu_relax_and_cache_gpu<<<vector_blocks, 256>>>(
          pre_lower, pre_upper, alpha_l, beta_l, alpha_u, beta_u,
          g_pool.d_fwd_alpha_lower[l], g_pool.d_fwd_beta_lower[l],
          g_pool.d_fwd_alpha_upper[l], g_pool.d_fwd_beta_upper[l]);
    } else if (net.act[l] == ActivationType::Linear) {
      linear_relax_and_cache_gpu<<<vector_blocks, 256>>>(
          alpha_l, beta_l, alpha_u, beta_u, weight_rows,
          g_pool.d_fwd_alpha_lower[l], g_pool.d_fwd_beta_lower[l],
          g_pool.d_fwd_alpha_upper[l], g_pool.d_fwd_beta_upper[l]);
    } else {
      // Sigmoid는 수학이 너무 복잡해서 어쩔 수 없이 CPU로 내려서 풀고 다시 올림 (예외 상황)
      Vector h_lower, h_upper, h_alpha_l, h_beta_l, h_alpha_u, h_beta_u;
      cudaMemcpy(&h_lower, pre_lower, sizeof(Vector), cudaMemcpyDeviceToHost);
      cudaMemcpy(&h_upper, pre_upper, sizeof(Vector), cudaMemcpyDeviceToHost);
      h_lower.n = h_upper.n = weight_rows;
      sigmoid_relax(h_lower, h_upper, h_alpha_l, h_beta_l, h_alpha_u, h_beta_u);
      cudaMemcpy(alpha_l, &h_alpha_l, sizeof(Vector), cudaMemcpyHostToDevice);
      cudaMemcpy(beta_l, &h_beta_l, sizeof(Vector), cudaMemcpyHostToDevice);
      cudaMemcpy(alpha_u, &h_alpha_u, sizeof(Vector), cudaMemcpyHostToDevice);
      cudaMemcpy(beta_u, &h_beta_u, sizeof(Vector), cudaMemcpyHostToDevice);

      // 원래 여기서 분기문이 끝나면 마지막에 cache를 호출했는데 이걸 linear_relax_and_cache_gpu 에 통합해서 else에서만 호출하게
      cache_relaxation_layer_gpu<<<vector_blocks, 256>>>(
          alpha_l, beta_l, alpha_u, beta_u,
          g_pool.d_fwd_alpha_lower[l], g_pool.d_fwd_beta_lower[l],
          g_pool.d_fwd_alpha_upper[l], g_pool.d_fwd_beta_upper[l]);
    }

    // Post-activation 갱신 원본: post.lower_A = pre.lower_A * alpha_l
    // 여기서 생성된 post.lower_A를 다음 루프를 위해 current.lower_A(lower_A) 자리에 덮어쓰기
    const int affine_elements = max(matrix_elements, weight_rows);
    const int affine_blocks = (affine_elements + 255) / 256;

    // 커널을 하나로 통합 rowwise_scale_pair_gpu<<<matrix_blocks, 256>>>랑 elemwise_affine_pair_gpu<<<vector_blocks, 256>>>
    rowwise_scale_and_affine_pair_gpu<<<affine_blocks, 256>>>(
        pre_lower_A, alpha_l, pre_lower_c, beta_l,
        pre_upper_A, alpha_u, pre_upper_c, beta_u,
        lower_A, upper_A, lower_c, upper_c);
    // 여기까지가 다음 루프를 위한 업데이트 
    //==========================================================================

    // forward 중간 결과 저장 안함 (D to H 안함) , 대신 GPU 메모리에 남아있음(backward 계산에 활용)
    if (materialize_layer_bounds) {
      out.layer_bounds[l].dim = weight_rows;
      cudaMemcpy(&out.layer_bounds[l].alpha_lower, alpha_l, sizeof(Vector), cudaMemcpyDeviceToHost);
      cudaMemcpy(&out.layer_bounds[l].beta_lower, beta_l, sizeof(Vector), cudaMemcpyDeviceToHost);
      cudaMemcpy(&out.layer_bounds[l].alpha_upper, alpha_u, sizeof(Vector), cudaMemcpyDeviceToHost);
      cudaMemcpy(&out.layer_bounds[l].beta_upper, beta_u, sizeof(Vector), cudaMemcpyDeviceToHost);
      out.layer_bounds[l].alpha_lower.n = out.layer_bounds[l].beta_lower.n = weight_rows;
      out.layer_bounds[l].alpha_upper.n = out.layer_bounds[l].beta_upper.n = weight_rows;
    }
  }

  // final_affine (계수 행렬/벡터 원본) 이 필요할 때만 D2H 복사
  // crown_test_optimizing 같은 단일 샘플 디버깅 용도
  if (materialize_final_affine) {
    const int out_dim = network_output_dim(net);
    cudaMemcpy(&out.final_affine.lower_A, lower_A, sizeof(Matrix), cudaMemcpyDeviceToHost);
    cudaMemcpy(&out.final_affine.upper_A, upper_A, sizeof(Matrix), cudaMemcpyDeviceToHost);
    cudaMemcpy(&out.final_affine.lower_c, lower_c, sizeof(Vector), cudaMemcpyDeviceToHost);
    cudaMemcpy(&out.final_affine.upper_c, upper_c, sizeof(Vector), cudaMemcpyDeviceToHost);
    out.final_affine.lower_A.rows = out.final_affine.upper_A.rows = out_dim;
    out.final_affine.lower_A.cols = out.final_affine.upper_A.cols = in_dim;
    out.final_affine.lower_c.n    = out.final_affine.upper_c.n    = out_dim;
  }

  // backward 과정에서 최종 결과 필요없으므로 D to H memcpy 안함
  if (materialize_final_bounds) {
    const int out_dim = network_output_dim(net);
    // out_dim이 작아도 (ex: 16) 범용적으로 처리
    const int blocksPerGrid = (out_dim + 255) / 256;

    // d_xl = x0 - eps, d_xu = x0 + eps
    // forward 루프에서 이미 g_pool 에 올려둔 것 재사용 (H2D 불필요)
    Vector *d_xl          = g_pool.d_fwd_vec[12];
    Vector *d_xu          = g_pool.d_fwd_vec[13];
    // d_fwd_vec[14], [15] : forward 풀 안의 미사용 슬롯 → 출력 버퍼로 사용
    Vector *d_final_lower = g_pool.d_fwd_vec[14];
    Vector *d_final_upper = g_pool.d_fwd_vec[15];

    // GPU 안에서 affine_min/max 직접 계산
    // 기존: 행렬 2개(~32KB) D2H → CPU에서 연산
    // 현재: GPU 커널 → 16개 float(64B)만 D2H
    affine_minmax_pair_gpu<<<blocksPerGrid, 256>>>(
        lower_A, lower_c, upper_A, upper_c,
        d_xl, d_xu, d_final_lower, d_final_upper);

    out.final_lower = make_zero_vector(out_dim);
    out.final_upper = make_zero_vector(out_dim);
    cudaMemcpy(&out.final_lower, d_final_lower, sizeof(Vector), cudaMemcpyDeviceToHost);
    cudaMemcpy(&out.final_upper, d_final_upper, sizeof(Vector), cudaMemcpyDeviceToHost);
    out.final_lower.n = out.final_upper.n = out_dim;
  }

  return out;
}

ForwardBoundResult lirpa_forward_bound(const FullyConnectedNetwork &net,
                                       const Vector &x0, double eps) {
  return lirpa_forward_bound_impl(net, x0, eps, true, true);
}

__global__ void colwise_scale_gpu(const Matrix *A, const Vector *s,
                                  Matrix *out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = A->rows * A->cols;
  if (tid < total) {
    const int r = tid / A->cols;
    const int c = tid % A->cols;
    out->a[r][c] = A->a[r][c] * s->v[c];
  }
}

__global__ void split_pos_neg_gpu(const Matrix *in, Matrix *positive,
                                  Matrix *negative) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = in->rows * in->cols;
  if (tid < total) {
    const int r = tid / in->cols;
    const int c = tid % in->cols;
    const float v = in->a[r][c];
    positive->a[r][c] = v > 0.0f ? v : 0.0f;
    negative->a[r][c] = v < 0.0f ? v : 0.0f;
  }
}

__global__ void split_pos_neg_pair_gpu(
    const Matrix *lower_in, const Matrix *upper_in,
    Matrix *lower_pos, Matrix *lower_neg,
    Matrix *upper_pos, Matrix *upper_neg) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = lower_in->rows * lower_in->cols;
  if (tid == 0) {
    lower_pos->rows = lower_in->rows;
    lower_pos->cols = lower_in->cols;
    lower_neg->rows = lower_in->rows;
    lower_neg->cols = lower_in->cols;
    upper_pos->rows = upper_in->rows;
    upper_pos->cols = upper_in->cols;
    upper_neg->rows = upper_in->rows;
    upper_neg->cols = upper_in->cols;
  }
  if (tid < total) {
    const int r = tid / lower_in->cols;
    const int c = tid % lower_in->cols;
    const float lower_value = lower_in->a[r][c];
    const float upper_value = upper_in->a[r][c];
    lower_pos->a[r][c] = lower_value > 0.0f ? lower_value : 0.0f;
    lower_neg->a[r][c] = lower_value < 0.0f ? lower_value : 0.0f;
    upper_pos->a[r][c] = upper_value > 0.0f ? upper_value : 0.0f;
    upper_neg->a[r][c] = upper_value < 0.0f ? upper_value : 0.0f;
  }
}

__global__ void build_coeff_fused_gpu(const Matrix *in, const Vector *positive_scale,
                                      const Vector *negative_scale, Matrix *out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = in->rows * in->cols;
  if (tid < total) {
    const int r = tid / in->cols;
    const int c = tid % in->cols;
    const float v = in->a[r][c];
    out->a[r][c] = v > 0.0f ? v * positive_scale->v[c]
                            : v * negative_scale->v[c];
  }
}

__global__ void build_coeff_pair_fused_gpu(
    const Matrix *lower_in, const Matrix *upper_in,
    const Vector *alpha_l, const Vector *alpha_u,
    Matrix *lower_out, Matrix *upper_out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = lower_in->rows * lower_in->cols;
  if (tid == 0) {
    lower_out->rows = lower_in->rows;
    lower_out->cols = lower_in->cols;
    upper_out->rows = upper_in->rows;
    upper_out->cols = upper_in->cols;
  }
  if (tid < total) {
    const int r = tid / lower_in->cols;
    const int c = tid % lower_in->cols;
    const float lower_value = lower_in->a[r][c];
    const float upper_value = upper_in->a[r][c];
    lower_out->a[r][c] = lower_value > 0.0f
        ? lower_value * alpha_l->v[c]
        : lower_value * alpha_u->v[c];
    upper_out->a[r][c] = upper_value > 0.0f
        ? upper_value * alpha_u->v[c]
        : upper_value * alpha_l->v[c];
  }
}

__global__ void affine_term_fused_gpu(const Vector *alpha, const Vector *beta,
                                      const Vector *bias, Vector *out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < alpha->n) {
    out->v[tid] = alpha->v[tid] * bias->v[tid] + beta->v[tid];
  }
}

__global__ void affine_term_pair_fused_gpu(
    const Vector *alpha_l, const Vector *beta_l,
    const Vector *alpha_u, const Vector *beta_u,
    const Vector *bias, Vector *lower_out, Vector *upper_out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    lower_out->n = alpha_l->n;
    upper_out->n = alpha_l->n;
  }
  if (tid < alpha_l->n) {
    lower_out->v[tid] = alpha_l->v[tid] * bias->v[tid] + beta_l->v[tid];
    upper_out->v[tid] = alpha_u->v[tid] * bias->v[tid] + beta_u->v[tid];
  }
}

__global__ void backward_bias_fused_gpu(const Matrix *positive,
                                        const Matrix *negative,
                                        const Vector *positive_term,
                                        const Vector *negative_term,
                                        const Vector *old_p, Vector *out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < positive->rows) {
    float sum = old_p->v[tid];
    for (int j = 0; j < positive->cols; ++j) {
      sum += positive->a[tid][j] * positive_term->v[j]
           + negative->a[tid][j] * negative_term->v[j];
    }
    out->v[tid] = sum;
  }
}

__global__ void backward_bias_pair_fused_gpu(
    const Matrix *lower_pos, const Matrix *lower_neg,
    const Matrix *upper_pos, const Matrix *upper_neg,
    const Vector *lower_positive_term, const Vector *lower_negative_term,
    const Vector *upper_positive_term, const Vector *upper_negative_term,
    const Vector *lower_old_p, const Vector *upper_old_p,
    Vector *lower_out, Vector *upper_out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    lower_out->n = lower_pos->rows;
    upper_out->n = upper_pos->rows;
  }
  if (tid < lower_pos->rows) {
    float lower_sum = lower_old_p->v[tid];
    float upper_sum = upper_old_p->v[tid];
    for (int j = 0; j < lower_pos->cols; ++j) {
      lower_sum += lower_pos->a[tid][j] * lower_positive_term->v[j]
                 + lower_neg->a[tid][j] * lower_negative_term->v[j];
      upper_sum += upper_pos->a[tid][j] * upper_positive_term->v[j]
                 + upper_neg->a[tid][j] * upper_negative_term->v[j];
    }
    lower_out->v[tid] = lower_sum;
    upper_out->v[tid] = upper_sum;
  }
}

// 행렬 부호 분리 (split_pos_neg)와 편향 내적 누적 (backward_bias)을 하나로 합친 커널
__global__ void backward_bias_pair_direct_gpu(
    const Matrix *lower, const Matrix *upper,
    const Vector *lower_positive_term, const Vector *lower_negative_term,
    const Vector *upper_positive_term, const Vector *upper_negative_term,
    const Vector *lower_old_p, const Vector *upper_old_p,
    Vector *lower_out, Vector *upper_out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    lower_out->n = lower->rows;
    upper_out->n = upper->rows;
  }
  if (tid < lower->rows) {
    float lower_sum = lower_old_p->v[tid];
    float upper_sum = upper_old_p->v[tid];
    for (int j = 0; j < lower->cols; ++j) {
      const float lower_value = lower->a[tid][j];
      const float upper_value = upper->a[tid][j];
      lower_sum += (lower_value > 0.0f)
          ? lower_value * lower_positive_term->v[j]
          : lower_value * lower_negative_term->v[j];
      upper_sum += (upper_value > 0.0f)
          ? upper_value * upper_positive_term->v[j]
          : upper_value * upper_negative_term->v[j];
    }
    lower_out->v[tid] = lower_sum;
    upper_out->v[tid] = upper_sum;
  }
}

__global__ void backward_matmul_pair_gpu(
    const Matrix *lower_in, const Matrix *upper_in, const Matrix *weight,
    Matrix *lower_out, Matrix *upper_out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = lower_in->rows * weight->cols;
  if (tid == 0) {
    lower_out->rows = lower_in->rows;
    lower_out->cols = weight->cols;
    upper_out->rows = upper_in->rows;
    upper_out->cols = weight->cols;
  }
  if (tid < total) {
    const int r = tid / weight->cols;
    const int c = tid % weight->cols;
    float lower_sum = 0.0f;
    float upper_sum = 0.0f;
    for (int k = 0; k < lower_in->cols; ++k) {
      const float lower_value = lower_in->a[r][k];
      const float upper_value = upper_in->a[r][k];
      const float weight_value = weight->a[k][c];
      if (lower_value != 0.0f) lower_sum += lower_value * weight_value;
      if (upper_value != 0.0f) upper_sum += upper_value * weight_value;
    }
    lower_out->a[r][c] = lower_sum;
    upper_out->a[r][c] = upper_sum;
  }
}

// 단지 전체 레이어를 루프로 돌면서 커널 퓨전(Kernel Fusion)과 포인터 스왑을 통해 
// 메모리 할당/복사를 완전히 없앤 극자적 최적화(Zero-Memcpy) 버전
void backward_bound_gpu(const FullyConnectedNetwork &net,
                        const ForwardBoundResult &fwd,
                        const Matrix &initial_lower_M,
                        const Vector &initial_lower_p,
                        const Matrix &initial_upper_M,
                        const Vector &initial_upper_p,
                        Vector &final_lower, Vector &final_upper,
                        Matrix &final_lower_M, Vector &final_lower_p,
                        Matrix &final_upper_M, Vector &final_upper_p,
                        bool output_matrices, // 아웃풋 
                        bool default_lower_M, bool default_lower_p,
                        bool default_upper_M, bool default_upper_p) {
  Matrix *lower_M = g_pool.d_bwd_mat[0];
  Matrix *upper_M = g_pool.d_bwd_mat[1];
  Matrix *lower_coeff = g_pool.d_bwd_mat[6];
  Matrix *upper_coeff = g_pool.d_bwd_mat[7];
  Matrix *new_lower_M = g_pool.d_bwd_mat[8];
  Matrix *new_upper_M = g_pool.d_bwd_mat[9];
  Vector *lower_p = g_pool.d_bwd_vec[0];
  Vector *upper_p = g_pool.d_bwd_vec[1];
  Vector *term_lp = g_pool.d_bwd_vec[6];
  Vector *term_ln = g_pool.d_bwd_vec[7];
  Vector *new_lower_p = g_pool.d_bwd_vec[10];
  Vector *new_upper_p = g_pool.d_bwd_vec[11];

  // 기본 identity/zero 출력 사양은 GPU에서 직접 생성한다. 사용자 지정
  // 사양만 필요한 경우에 한해 기존 Host-to-Device 복사를 수행한다.
  // 기본 초기화(단위행렬 등)를 memcpy를 쓰지 않고 GPU에서 직접 한다. (initialize_bound_state_gpu 커널)
  const int matrix_rows = initial_lower_M.rows;
  const int matrix_cols = initial_lower_M.cols;
  const int vector_n = initial_lower_p.n;
  const int init_elements = max(matrix_rows * matrix_cols, vector_n);
  initialize_bound_state_gpu<<<(init_elements + 255) / 256, 256>>>(
      lower_M, upper_M, lower_p, upper_p,
      matrix_rows, matrix_cols, vector_n,
      default_lower_M, default_upper_M, default_lower_p, default_upper_p);

  if (!default_lower_M) // 사용자가 기본 행렬에 대해 초기화를 진행하지 않고 직접 넘겨준 경우 복사를 한다.
    cudaMemcpy(lower_M, &initial_lower_M, sizeof(Matrix), cudaMemcpyHostToDevice);
  if (!default_upper_M)
    cudaMemcpy(upper_M, &initial_upper_M, sizeof(Matrix), cudaMemcpyHostToDevice);
  if (!default_lower_p)
    cudaMemcpy(lower_p, &initial_lower_p, sizeof(Vector), cudaMemcpyHostToDevice);
  if (!default_upper_p)
    cudaMemcpy(upper_p, &initial_upper_p, sizeof(Vector), cudaMemcpyHostToDevice);

  // Backward는 출력층(마지막 레이어)부터 입력층(0번 레이어)까지 역순으로 
  // 원래 lirpa_backward_bound 에서 루프 하던 걸 여기서 역전파 하도록 바꿈
  // 왜 이렇게 하냐면..
  for (int l = net.num_layers - 1; l >= 0; --l) {
    // The number of specification rows stays constant while propagating
    // backward; only the matrix column dimension changes per layer.
    const int m_rows = initial_lower_M.rows;
    const int m_cols = net.layer_out_dim[l];
    const int w_rows = net.layer_out_dim[l];
    const int w_cols = net.layer_in_dim[l];
    const int matrix_elems = m_rows * m_cols;
    const int matrix_blocks = (matrix_elems + 255) / 256;
    const int vector_blocks = (m_rows + 255) / 256;

    // forward에서 계산된 alpha_l, beta_l, alpha_u, beta_u의 마지막 결과가 여기 이미 저장되어있음 (GPU 메모리에 보관하고 있던걸 가져옴)
    // 즉 backward_one_layer에서 인자로 받았던 부분을, 이미 GPU에 올려둔 부분을 사용해 해결함
    const Vector *alpha_l = g_pool.d_fwd_alpha_lower[l];
    const Vector *beta_l = g_pool.d_fwd_beta_lower[l];
    const Vector *alpha_u = g_pool.d_fwd_alpha_upper[l];
    const Vector *beta_u = g_pool.d_fwd_beta_upper[l];

    // 기존 : split_pos_neg_pair_gpu<<<matrix_blocks, 256>>> 가 있었는데 사라짐
    // 1. 원본 행렬과 Forward에서 구한 alpha, beta를 곱해 CROWN 계수 생성
    // (CPU의 lower_s_coeff + upper_s_coeff 연산)
    build_coeff_pair_fused_gpu<<<matrix_blocks, 256>>>(
        lower_M, upper_M, alpha_l, alpha_u, lower_coeff, upper_coeff);

    // 2. 계수 행렬과 가중치(Weight)를 행렬곱 연산하여 이전 레이어로 넘길 새로운 M 생성
    // (CPU의 matmul(lower_s_coeff, W)와 동일. 현재 연산 시간의 90%를 차지하는 병목 구간)
    backward_matmul_pair_gpu<<<(m_rows * w_cols + 255) / 256, 256>>>(
        lower_coeff, upper_coeff, g_pool.d_weight[l], new_lower_M,
        new_upper_M);

    // 3. 편향(bias)과 이완(relaxation) 오차(beta)를 반영하기 위한 상수항(term) 계산
    // (CPU의 vec_add(elemwise_mul(alpha, b), beta) 와 동일)
    const Vector *bias = g_pool.d_bias[l];
    affine_term_pair_fused_gpu<<<(w_rows + 255) / 256, 256>>>(
        alpha_l, beta_l, alpha_u, beta_u, bias, term_lp, term_ln);

    // 대신 여기서 split_pos_neg_pair_gpu<<<matrix_blocks, 256>>>를 한번에 처리
    // 4. 부호 분리와 행렬-벡터 누적을 한 커널에서 처리
    backward_bias_pair_direct_gpu<<<vector_blocks, 256>>>(
        lower_M, upper_M,
        term_lp, term_ln, term_ln, term_lp,
        lower_p, upper_p, new_lower_p, new_upper_p);

    // 6. 새로 계산된 M과 p를 다음 레이어 연산의 입력으로 사용하기 위해 포인터만 교체
    // (CPU처럼 cudaMemcpy나 새로 할당할 필요가 없는 Zero-Memcpy 아키텍처의 핵심)
    // 스왑해줘야 new_lower_M을 다음 역전파의 lower_M으로 사용할 수 있음
    std::swap(lower_M, new_lower_M);
    std::swap(upper_M, new_upper_M);
    std::swap(lower_p, new_lower_p);
    std::swap(upper_p, new_upper_p);
  }

  // =================================================================
  // [Kernel Fusion] 거대한 계수 행렬을 CPU로 가져오지 않고 GPU에서 affine_min/max 바로 계산
  // =================================================================
  
  // forward 단계가 이미 GPU에 올려둔 입력 구간 벡터를 재사용한다.
  // 따라서 backward에서 동일한 x_l/x_u를 다시 H2D 복사하지 않는다.
  Vector *d_xl = g_pool.d_fwd_vec[12];      // xl 이 아마 입력 - eps (인자로 x0, eps 받을 필요 사라짐)
  Vector *d_xu = g_pool.d_fwd_vec[13];      // xu 이 입력 + eps
  Vector *d_final_lower = g_pool.d_bwd_vec[4];
  Vector *d_final_upper = g_pool.d_bwd_vec[5];
  
  int out_dim = initial_lower_M.rows;
  int blocksPerGrid = (out_dim + 255) / 256;
  
  // 3. GPU 안에서 최종 정답 계산
  // 커널 퓨전 완료 (affine_min과 affine_max를 하나의 커널로 병합)
  affine_minmax_pair_gpu<<<blocksPerGrid, 256>>>(
      lower_M, lower_p, upper_M, upper_p, d_xl, d_xu, d_final_lower, d_final_upper);
  
  // 4. 길이 16짜리 최종 결과 벡터만 CPU로 D2H 복사 (통신 비용 극소화)
  final_lower = make_zero_vector(out_dim);
  final_upper = make_zero_vector(out_dim);
  cudaMemcpy(&final_lower, d_final_lower, sizeof(Vector), cudaMemcpyDeviceToHost);
  cudaMemcpy(&final_upper, d_final_upper, sizeof(Vector), cudaMemcpyDeviceToHost);
  final_lower.n = out_dim;
  final_upper.n = out_dim;

  // 만약 사용자가 행렬 원본(final_affine)을 원할 경우에만(materialize_host_results=true) 복사해줌
  if (output_matrices) {
    cudaMemcpy(&final_lower_M, lower_M, sizeof(Matrix), cudaMemcpyDeviceToHost);
    cudaMemcpy(&final_upper_M, upper_M, sizeof(Matrix), cudaMemcpyDeviceToHost);
    cudaMemcpy(&final_lower_p, lower_p, sizeof(Vector), cudaMemcpyDeviceToHost);
    cudaMemcpy(&final_upper_p, upper_p, sizeof(Vector), cudaMemcpyDeviceToHost);
  }
}

// 이거 대신 backward_bound_gpu를 사용함 (로직은 동일, 다만 GPU, CPU구현에서 차이)
/*
void backward_one_layer(Matrix &lower_M, Vector &lower_p, Matrix &upper_M,
                        Vector &upper_p, const Matrix &W, const Vector &b,
                        const Vector &alpha_l, const Vector &beta_l,
                        const Vector &alpha_u, const Vector &beta_u) {
  require(lower_M.cols == W.rows && upper_M.cols == W.rows,
          "backward_one_layer shape mismatch.");
  require(alpha_l.n == W.rows && beta_l.n == W.rows && alpha_u.n == W.rows &&
              beta_u.n == W.rows,
          "backward_one_layer relaxation shape mismatch.");


  // 이 부분이 1번 과정 (split_pos_neg ...)
  const Matrix lower_M_pos = positive_part(lower_M);
  const Matrix lower_M_neg = negative_part(lower_M);
  const Matrix upper_M_pos = positive_part(upper_M);
  const Matrix upper_M_neg = negative_part(upper_M);

  Matrix lower_s_coeff = make_zero_matrix(lower_M.rows, lower_M.cols);
  Matrix upper_s_coeff = make_zero_matrix(upper_M.rows, upper_M.cols);

  // lower, upper 의 조정된 계수? (아마 2번 과정..)
  for (int i = 0; i < lower_M.rows; ++i) {
    for (int j = 0; j < lower_M.cols; ++j) {
      lower_s_coeff.a[i][j] = lower_M_pos.a[i][j] * alpha_l.v[j] +
                              lower_M_neg.a[i][j] * alpha_u.v[j];
      upper_s_coeff.a[i][j] = upper_M_pos.a[i][j] * alpha_u.v[j] +
                              upper_M_neg.a[i][j] * alpha_l.v[j];
    }
  }

  // 랑 가중치를 곱하면 (3번 과정)
  const Matrix new_lower_M = matmul(lower_s_coeff, W);
  const Matrix new_upper_M = matmul(upper_s_coeff, W);

  // 4번 과정
  const Vector term_lp = vec_add(elemwise_mul(alpha_l, b), beta_l);
  const Vector term_ln = vec_add(elemwise_mul(alpha_u, b), beta_u);
  // 5번 과정
  const Vector new_lower_p = vec_add(
      vec_add(matvec(lower_M_pos, term_lp), matvec(lower_M_neg, term_ln)),
      lower_p);

  // 4번 과정
  const Vector term_up = vec_add(elemwise_mul(alpha_u, b), beta_u);
  const Vector term_un = vec_add(elemwise_mul(alpha_l, b), beta_l);
  // 5번 과정
  const Vector new_upper_p = vec_add(
      vec_add(matvec(upper_M_pos, term_up), matvec(upper_M_neg, term_un)),
      upper_p);
  // 이부분이 각각 커널 퓨전으로 통합됨

  lower_M = new_lower_M;
  lower_p = new_lower_p;
  upper_M = new_upper_M;
  upper_p = new_upper_p;
}
*/

// materialize_forward_results : forward의 결과를 
BackwardBoundResult lirpa_backward_bound(const FullyConnectedNetwork &net, const Vector &x0,
                     float eps, 
                     bool materialize_layer_bounds = false, bool materialize_final_affine = false,
                     const Matrix *output_lower_M = nullptr,
                     const Vector *output_lower_p = nullptr,
                     const Matrix *output_upper_M = nullptr,
                     const Vector *output_upper_p = nullptr
                     ) {

  //std::cout << "clear lirpa_forward!\n" << std::endl;
  const ForwardBoundResult fwd =
      lirpa_forward_bound_impl(net, x0, eps, false, false, false);

  const int output_dim = network_output_dim(net);
  Matrix lower_M; // lower bound 선형 방정식 계수
  Matrix upper_M; // upper bound 선형 방정식 계수
  Vector lower_p; // lower bound 선형 방정식 y절편
  Vector upper_p; // upper bound 선형 방정식 y절편

  // 여기서 initialize_backward_state_gpu가 직접 해당 형태를 만드는데, 왜 형태를 잡아줬냐면 크기 정보를 줘야 하기 때문임
  if (output_lower_M) { lower_M = *output_lower_M; }
  else { lower_M = make_eye_cpu(output_dim); }  // 단위행렬 만들기를 cpu로 바꿈
  if (output_upper_M) { upper_M = *output_upper_M; }
  else { upper_M = make_eye_cpu(output_dim); }  // 단위행렬 만들기를 cpu로 바꿈
  if (output_lower_p) { lower_p = *output_lower_p; }
  else { lower_p = make_zero_vector(lower_M.rows); }
  if (output_upper_p) { upper_p = *output_upper_p; }
  else { upper_p = make_zero_vector(upper_M.rows); }

  require(lower_M.cols == output_dim && upper_M.cols == output_dim,
          "Output spec matrix column mismatch.");
  require(lower_M.rows == upper_M.rows,
          "Output spec lower/upper row mismatch.");
  require(lower_p.n == lower_M.rows && upper_p.n == upper_M.rows,
          "Output spec vector row mismatch.");

  BackwardBoundResult out;

  // 형태가 잡아졌다면(우리가 초기화를 했다면) 이부분에서 default... 는 true가 됨
  const bool default_lower_M = (output_lower_M == nullptr);
  const bool default_lower_p = (output_lower_p == nullptr);
  const bool default_upper_M = (output_upper_M == nullptr);
  const bool default_upper_p = (output_upper_p == nullptr);
  
  // 과거에는 바로 이 위치에서 for (int l = net.num_layers - 1; l >= 0; --l) 
  // 루프를 돌면서 backward_one_layer(...) 를 층(layer) 개수만큼 반복 호출
  // 내부적으로 커널 퓨전(Kernel Fusion)과 Zero-Memcpy 루프가 적용된
  // 단일 함수 backward_bound_gpu()를 딱 한 번만 호출하여 병목 제거

  // 초기 lower_M,p / upper_M,p를 준다.
  // 나중에 lower_M,p / upper_M,p ==> out.final에 값 덮어쓰기
  // 커널 퓨전 덕분에 out.final_lower, upper 까지 여기서 한번에 계산됨
  backward_bound_gpu(net, fwd, lower_M, lower_p, upper_M, upper_p,
                     out.final_lower, out.final_upper,   // 입력, eps은 forward 때 올려놨던 거 사용
                     out.final_affine.lower_A, out.final_affine.lower_c,
                     out.final_affine.upper_A, out.final_affine.upper_c,
                     materialize_final_affine,
                     default_lower_M, default_lower_p,   // 여기부분이 true
                     default_upper_M, default_upper_p);  // 여기부분이 true

  out.num_layer_bounds = fwd.num_layer_bounds;

  // forward에서 얻은 중간 계산 결과 스킵
  if (materialize_layer_bounds) {
    for (int i = 0; i < fwd.num_layer_bounds; ++i) {
      out.layer_bounds[i] = fwd.layer_bounds[i];
    }
  }
  return out;
}

// 여기서부터 backwardOnly 작성 + 대응되는 커널 함수 없을시 마찬가지로 여기에 추가로 작성

// ==================================================================================================
// LiRPA Backward-Only Iteration (GPU / CUDA 버전)
// ==================================================================================================

// GPU 상에서 레이어별 가중치/편향 초기 복사 커널
__global__ void copy_matrix_pair_gpu(const Matrix *src, Matrix *dst1, Matrix *dst2) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = src->rows * src->cols;
  if (tid == 0) {
    dst1->rows = src->rows;
    dst1->cols = src->cols;
    dst2->rows = src->rows;
    dst2->cols = src->cols;
  }
  if (tid < total) {
    const int r = tid / src->cols;
    const int c = tid % src->cols;
    const float val = src->a[r][c];
    dst1->a[r][c] = val;
    dst2->a[r][c] = val;
  }
}

__global__ void copy_vector_pair_gpu(const Vector *src, Vector *dst1, Vector *dst2) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    dst1->n = src->n;
    dst2->n = src->n;
  }
  if (tid < src->n) {
    const float val = src->v[tid];
    dst1->v[tid] = val;
    dst2->v[tid] = val;
  }
}

// Backward-Only에서 이전 레이어 r을 거치며 역전파하는 단일 스텝 (GPU 커널들 호출)
inline void backward_one_layer_step_gpu(
    int m_rows, int m_cols, int w_rows, int w_cols,
    const Vector *alpha_l, const Vector *beta_l,
    const Vector *alpha_u, const Vector *beta_u,
    const Matrix *weight, const Vector *bias,
    Matrix *lower_M, Matrix *upper_M,
    Matrix *lower_pos, Matrix *lower_neg,
    Matrix *upper_pos, Matrix *upper_neg,
    Matrix *lower_coeff, Matrix *upper_coeff,
    Matrix *new_lower_M, Matrix *new_upper_M,
    Vector *lower_p, Vector *upper_p,
    Vector *term_lp, Vector *term_ln,
    Vector *new_lower_p, Vector *new_upper_p) {

  const int matrix_elems = m_rows * m_cols;
  const int matrix_blocks = (matrix_elems + 255) / 256;
  const int vector_blocks = (m_rows + 255) / 256;

  // 1. 이완 계수 결합 (CROWN 계수 생성)
  build_coeff_pair_fused_gpu<<<matrix_blocks, 256>>>(
      lower_M, upper_M, alpha_l, alpha_u, lower_coeff, upper_coeff);

  // 2. 가중치 행렬곱
  backward_matmul_pair_gpu<<<(m_rows * w_cols + 255) / 256, 256>>>(
      lower_coeff, upper_coeff, weight, new_lower_M, new_upper_M);

  // 3. 이완 오차 및 편향 항 계산
  affine_term_pair_fused_gpu<<<(w_rows + 255) / 256, 256>>>(
      alpha_l, beta_l, alpha_u, beta_u, bias, term_lp, term_ln);

  // 4. 부호 분리와 편향 누적합을 한 커널에서 처리
  // 여기도 부호 분리까지 한번에 처리
  backward_bias_pair_direct_gpu<<<vector_blocks, 256>>>(
      lower_M, upper_M,
      term_lp, term_ln, term_ln, term_lp,
      lower_p, upper_p, new_lower_p, new_upper_p);
}

// Iterative Backward-Only 방식으로 모든 레이어의 이완 계수(alpha, beta)를 GPU 상에서 누적 계산
void build_layer_relaxations_iterative_gpu(
    const FullyConnectedNetwork &net,
    const Vector *d_xl, const Vector *d_xu) {

  prepare_network_on_gpu(net);

  Matrix *lower_pos   = g_pool.d_bwd_mat[2];
  Matrix *lower_neg   = g_pool.d_bwd_mat[3];
  Matrix *upper_pos   = g_pool.d_bwd_mat[4];
  Matrix *upper_neg   = g_pool.d_bwd_mat[5];
  Matrix *lower_coeff = g_pool.d_bwd_mat[6];
  Matrix *upper_coeff = g_pool.d_bwd_mat[7];

  Vector *term_lp     = g_pool.d_bwd_vec[6];
  Vector *term_ln     = g_pool.d_bwd_vec[7];

  Vector *d_pre_lower = g_pool.d_fwd_vec[4];
  Vector *d_pre_upper = g_pool.d_fwd_vec[5];

  for (int k = 0; k < net.num_layers; ++k) {
    Matrix *lower_M     = g_pool.d_bwd_mat[0];
    Matrix *upper_M     = g_pool.d_bwd_mat[1];
    Matrix *new_lower_M = g_pool.d_bwd_mat[8];
    Matrix *new_upper_M = g_pool.d_bwd_mat[9];

    Vector *lower_p     = g_pool.d_bwd_vec[0];
    Vector *upper_p     = g_pool.d_bwd_vec[1];
    Vector *new_lower_p = g_pool.d_bwd_vec[10];
    Vector *new_upper_p = g_pool.d_bwd_vec[11];

    const int w_k_elems = net.W[k].rows * net.W[k].cols;
    copy_matrix_pair_gpu<<<(w_k_elems + 255) / 256, 256>>>(
        g_pool.d_weight[k], lower_M, upper_M);
    copy_vector_pair_gpu<<<(net.b[k].n + 255) / 256, 256>>>(
        g_pool.d_bias[k], lower_p, upper_p);

    // r = k - 1 down to 0
    for (int r = k - 1; r >= 0; --r) {
      const int m_rows = net.W[k].rows;
      const int m_cols = net.layer_out_dim[r];
      const int w_rows = net.layer_out_dim[r];
      const int w_cols = net.layer_in_dim[r];

      const Vector *alpha_l = g_pool.d_fwd_alpha_lower[r];
      const Vector *beta_l  = g_pool.d_fwd_beta_lower[r];
      const Vector *alpha_u = g_pool.d_fwd_alpha_upper[r];
      const Vector *beta_u  = g_pool.d_fwd_beta_upper[r];

      backward_one_layer_step_gpu(
          m_rows, m_cols, w_rows, w_cols,
          alpha_l, beta_l, alpha_u, beta_u,
          g_pool.d_weight[r], g_pool.d_bias[r],
          lower_M, upper_M,
          lower_pos, lower_neg, upper_pos, upper_neg,
          lower_coeff, upper_coeff,
          new_lower_M, new_upper_M,
          lower_p, upper_p,
          term_lp, term_ln,
          new_lower_p, new_upper_p);

      std::swap(lower_M, new_lower_M);
      std::swap(upper_M, new_upper_M);
      std::swap(lower_p, new_lower_p);
      std::swap(upper_p, new_upper_p);
    }

    // 입력 박스 [xl, xu]에 대해 레이어 k의 pre-activation bound 계산
    const int pre_dim = net.layer_out_dim[k];
    const int pre_blocks = (pre_dim + 255) / 256;
    affine_minmax_pair_gpu<<<pre_blocks, 256>>>(
        lower_M, lower_p, upper_M, upper_p, d_xl, d_xu, d_pre_lower, d_pre_upper);

    // 레이어 k의 활성화 함수 Relaxation 계산
    Vector *d_cur_alpha_l = g_pool.d_fwd_alpha_lower[k];
    Vector *d_cur_beta_l  = g_pool.d_fwd_beta_lower[k];
    Vector *d_cur_alpha_u = g_pool.d_fwd_alpha_upper[k];
    Vector *d_cur_beta_u  = g_pool.d_fwd_beta_upper[k];

    if (net.act[k] == ActivationType::Linear) {
      linear_relax_full_gpu<<<pre_blocks, 256>>>(
          d_cur_alpha_l, d_cur_beta_l, d_cur_alpha_u, d_cur_beta_u, pre_dim);
    } else if (net.act[k] == ActivationType::Relu) {
      relu_relax_full_gpu<<<pre_blocks, 256>>>(
          d_pre_lower, d_pre_upper,
          d_cur_alpha_l, d_cur_beta_l, d_cur_alpha_u, d_cur_beta_u);
    } else if (net.act[k] == ActivationType::Sigmoid) {
      Vector h_lower, h_upper, h_alpha_l, h_beta_l, h_alpha_u, h_beta_u;
      cudaMemcpy(&h_lower, d_pre_lower, sizeof(Vector), cudaMemcpyDeviceToHost);
      cudaMemcpy(&h_upper, d_pre_upper, sizeof(Vector), cudaMemcpyDeviceToHost);
      sigmoid_relax(h_lower, h_upper, h_alpha_l, h_beta_l, h_alpha_u, h_beta_u);
      cudaMemcpy(d_cur_alpha_l, &h_alpha_l, sizeof(Vector), cudaMemcpyHostToDevice);
      cudaMemcpy(d_cur_beta_l,  &h_beta_l,  sizeof(Vector), cudaMemcpyHostToDevice);
      cudaMemcpy(d_cur_alpha_u, &h_alpha_u, sizeof(Vector), cudaMemcpyHostToDevice);
      cudaMemcpy(d_cur_beta_u,  &h_beta_u,  sizeof(Vector), cudaMemcpyHostToDevice);
    }
  }
}

// Backward-Only 전체 바운드 계산 함수 (GPU)
BackwardOnlyResult lirpa_backward_only_bound(
    const FullyConnectedNetwork &net,
    const Vector &x0,
    const Vector &eps,
    bool materialize_layer_bounds = false,
    bool materialize_final_affine = false,
    const Matrix *output_lower_M = nullptr,
    const Vector *output_lower_p = nullptr,
    const Matrix *output_upper_M = nullptr,
    const Vector *output_upper_p = nullptr) {

  require(net.num_layers > 0, "Network must have at least one layer.");
  require(x0.n == network_input_dim(net), "x0 dimension mismatch.");
  require(eps.n == x0.n, "eps must match x0 dimension.");
  for (int i = 0; i < eps.n; ++i) {
    require(eps.v[i] >= 0.0f, "eps must be nonnegative.");
  }

  ensure_pool();
  prepare_network_on_gpu(net);

  Vector *const d_xl = g_pool.d_fwd_vec[12];
  Vector *const d_xu = g_pool.d_fwd_vec[13];

  Vector xl = x0;
  Vector xu = x0;
  for (int i = 0; i < x0.n; ++i) {
    xl.v[i] -= eps.v[i];
    xu.v[i] += eps.v[i];
  }
  cudaMemcpy(d_xl, &xl, sizeof(Vector), cudaMemcpyHostToDevice);
  cudaMemcpy(d_xu, &xu, sizeof(Vector), cudaMemcpyHostToDevice);

  // 1. 모든 레이어에 대한 이완 계수를 Iterative Backward-Only로 GPU에서 계산
  build_layer_relaxations_iterative_gpu(net, d_xl, d_xu);

  // 2. 최종 출력에 대해 backward_bound_gpu 호출
  const int output_dim = network_output_dim(net);
  Matrix lower_M;
  Matrix upper_M;
  Vector lower_p;
  Vector upper_p;

  if (output_lower_M) { lower_M = *output_lower_M; }
  else { lower_M = make_eye_cpu(output_dim); }
  if (output_upper_M) { upper_M = *output_upper_M; }
  else { upper_M = make_eye_cpu(output_dim); }
  if (output_lower_p) { lower_p = *output_lower_p; }
  else { lower_p = make_zero_vector(lower_M.rows); }
  if (output_upper_p) { upper_p = *output_upper_p; }
  else { upper_p = make_zero_vector(upper_M.rows); }

  require(lower_M.cols == output_dim && upper_M.cols == output_dim,
          "Output spec matrix column mismatch.");
  require(lower_M.rows == upper_M.rows,
          "Output spec lower/upper row mismatch.");
  require(lower_p.n == lower_M.rows && upper_p.n == upper_M.rows,
          "Output spec vector row mismatch.");

  BackwardOnlyResult out;

  const bool default_lower_M = (output_lower_M == nullptr);
  const bool default_lower_p = (output_lower_p == nullptr);
  const bool default_upper_M = (output_upper_M == nullptr);
  const bool default_upper_p = (output_upper_p == nullptr);

  ForwardBoundResult dummy_fwd;
  dummy_fwd.num_layer_bounds = net.num_layers;

  backward_bound_gpu(net, dummy_fwd, lower_M, lower_p, upper_M, upper_p,
                     out.final_lower, out.final_upper,
                     out.final_affine.lower_A, out.final_affine.lower_c,
                     out.final_affine.upper_A, out.final_affine.upper_c,
                     materialize_final_affine,
                     default_lower_M, default_lower_p,
                     default_upper_M, default_upper_p);

  out.num_layer_bounds = net.num_layers;
  if (materialize_layer_bounds) {
    for (int l = 0; l < net.num_layers; ++l) {
      out.layer_bounds[l].dim = net.layer_out_dim[l];
      cudaMemcpy(&out.layer_bounds[l].alpha_lower, g_pool.d_fwd_alpha_lower[l], sizeof(Vector), cudaMemcpyDeviceToHost);
      cudaMemcpy(&out.layer_bounds[l].beta_lower,  g_pool.d_fwd_beta_lower[l],  sizeof(Vector), cudaMemcpyDeviceToHost);
      cudaMemcpy(&out.layer_bounds[l].alpha_upper, g_pool.d_fwd_alpha_upper[l], sizeof(Vector), cudaMemcpyDeviceToHost);
      cudaMemcpy(&out.layer_bounds[l].beta_upper,  g_pool.d_fwd_beta_upper[l],  sizeof(Vector), cudaMemcpyDeviceToHost);
    }
  }

  return out;
}

// 스칼라 eps 지원 오버로딩
// 재귀 아님 (받는 인자 다름)
BackwardOnlyResult lirpa_backward_only_bound(
    const FullyConnectedNetwork &net,
    const Vector &x0,
    float eps,
    bool materialize_layer_bounds = false,
    bool materialize_final_affine = false,
    const Matrix *output_lower_M = nullptr,
    const Vector *output_lower_p = nullptr,
    const Matrix *output_upper_M = nullptr,
    const Vector *output_upper_p = nullptr) {
  Vector eps_vec = make_eps_vec_cpu(x0.n, eps);
  return lirpa_backward_only_bound(net, x0, eps_vec,
                                  materialize_layer_bounds, materialize_final_affine,
                                  output_lower_M, output_lower_p,
                                  output_upper_M, output_upper_p);
}

inline Vector make_eps_vector(int n, float eps) {
  return make_eps_vec_cpu(n, eps);
}

//===============================================================================

//    gpu 계산 (xl , xu)
__global__ void compute_input_box_stream_gpu(const Vector* x0, const float* d_eps,
                                             Vector* xl, Vector* xu, int in_dim) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    xl->n = in_dim;
    xu->n = in_dim;
  }
  if (tid < in_dim) {
    const float eps = *d_eps; // GPU 메모리에 적힌 오차(eps) 읽어오기
    xl->v[tid] = x0->v[tid] - eps; // 최솟값(하한) = x0 - eps
    xu->v[tid] = x0->v[tid] + eps; // 최댓값(상한) = x0 + eps
  }
}

// graph 관리 클래스
class CrownCUDAGraphManager {
public:
  cudaStream_t stream = nullptr; // 작업 명령을 진행할 단일 stream 
  // 순수 커널 시간 측정을 위한 Event
  cudaEvent_t ev_start = nullptr; // GPU 커널 순수 하드웨어 시작 시각 기록
  cudaEvent_t ev_stop = nullptr;  // GPU 커널 순수 하드웨어 종료 시각 기록
  float last_gpu_time_ms = 0.0f;  // 마지막 GPU 실행 시간 (ms)

  int in_dim = 0;   // 신경망 입력 차원 (예: 256)
  int out_dim = 0;  // 신경망 출력 차원 (예: 16)

  // 입력과 출력을 위한 GPU 메모리 (I/O Device Buffers)
  Vector* d_x0 = nullptr;          // 입력 데이터(x0)
  float*  d_eps = nullptr;         // 오차 범위(eps)
  Vector* d_y0 = nullptr;          // 추론 결과(신경망 출력 y0)
  Vector* d_final_lower = nullptr; // CROWN 계산 결과인 최솟값(하한선)
  Vector* d_final_upper = nullptr; // CROWN 계산 결과인 최댓값(상한선)

  // 출력 pinned 버퍼와 명시적으로 요청할 때만 할당하는 선택적 입력 버퍼.
  Vector* h_x0 = nullptr;
  Vector* h_y0 = nullptr;
  Vector* h_final_lower = nullptr;
  Vector* h_final_upper = nullptr;

  // forward 계산할 때 쓸 GPU 공간
  Matrix* d_lower_A = nullptr;
  Matrix* d_upper_A = nullptr;
  Matrix* d_pre_lower_A = nullptr;
  Matrix* d_pre_upper_A = nullptr;
  Vector* d_lower_c = nullptr;
  Vector* d_upper_c = nullptr;
  Vector* d_pre_lower_c = nullptr;
  Vector* d_pre_upper_c = nullptr;
  Vector* d_pre_lower = nullptr;
  Vector* d_pre_upper = nullptr;
  Vector* d_alpha_l = nullptr;
  Vector* d_beta_l = nullptr;
  Vector* d_alpha_u = nullptr;
  Vector* d_beta_u = nullptr;
  Vector* d_xl = nullptr;
  Vector* d_xu = nullptr;

  // backward 계산 때 재사용 하기 위해 Forward 결과를 보관해두는 공간
  Vector* d_cached_alpha_l[MAX_LAYERS]{};
  Vector* d_cached_beta_l[MAX_LAYERS]{};
  Vector* d_cached_alpha_u[MAX_LAYERS]{};
  Vector* d_cached_beta_u[MAX_LAYERS]{};

  // backward 계산 때 쓸 GPU 공간
  Matrix* d_bwd_lower_M = nullptr;
  Matrix* d_bwd_upper_M = nullptr;
  Matrix* d_bwd_lower_pos = nullptr;
  Matrix* d_bwd_lower_neg = nullptr;
  Matrix* d_bwd_upper_pos = nullptr;
  Matrix* d_bwd_upper_neg = nullptr;
  Matrix* d_bwd_lower_coeff = nullptr;
  Matrix* d_bwd_upper_coeff = nullptr;
  Matrix* d_bwd_new_lower_M = nullptr;
  Matrix* d_bwd_new_upper_M = nullptr;

  Vector* d_bwd_lower_p = nullptr;
  Vector* d_bwd_upper_p = nullptr;
  Vector* d_bwd_term_lp = nullptr;
  Vector* d_bwd_term_ln = nullptr;
  Vector* d_bwd_new_lower_p = nullptr;
  Vector* d_bwd_new_upper_p = nullptr;

  // 추론할 때 핑퐁처럼 번갈아 쓰는 버퍼
  Vector* d_infer_vec[2]{};

  // Graph, Instance 관리
  // 1. 추론
  cudaGraph_t graph_infer = nullptr;
  cudaGraphExec_t instance_infer = nullptr;

  // 2. 바운드(CROWN)
  cudaGraph_t graph_bound = nullptr;
  cudaGraphExec_t instance_bound = nullptr;

  // 3. 추론 + 바운드 한 번에 통합
  cudaGraph_t graph_combined = nullptr;
  cudaGraphExec_t instance_combined = nullptr;

  bool initialized = false;
  float current_eps = -1.0f;
  int current_method = 1; // 0: forward, 1: backward
  const void* last_uploaded_x_addr = nullptr;

  // constructor
  // 여기서 gpuPool 말고 추가로 malloc을 했는데, 이유는
  // 1. 캡처된 graph는 고정 주소 바인딩 방식(읽고 쓰는 메모리 주소 자체가 하드코딩 됨)
  // 그래프 외부에서 다른 함수가 g_pool을 사용하거나 덮어쓸 때 이미 녹화된 그래프가 오염된 데이터를 읽을 수 있음
  // 2. 기존 graph로 캡처하지 않은 bound 계산을 위해 분리
  void init(const FullyConnectedNetwork& net, int method, int mode = 1) {
    if (initialized) cleanup();
    current_method = method;
    last_uploaded_x_addr = nullptr;
    in_dim = network_input_dim(net); // 256
    out_dim = network_output_dim(net); // 16 고정

    ensure_pool();
    prepare_network_on_gpu(net);

    // Stream 생성
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    // H2D, D2H memcpy 용 메모리
    cudaMalloc(&d_x0, sizeof(Vector));
    cudaMalloc(&d_eps, sizeof(float));
    cudaMalloc(&d_y0, sizeof(Vector));
    cudaMalloc(&d_final_lower, sizeof(Vector));
    cudaMalloc(&d_final_upper, sizeof(Vector));

    // 출력 전송용 pinned 버퍼. 입력 h_x0는 접근 함수에서 필요할 때 할당한다.
    cudaHostAlloc(&h_y0, sizeof(Vector), cudaHostAllocDefault);
    cudaHostAlloc(&h_final_lower, sizeof(Vector), cudaHostAllocDefault);
    cudaHostAlloc(&h_final_upper, sizeof(Vector), cudaHostAllocDefault);

    // forward 용 
    cudaMalloc(&d_lower_A, sizeof(Matrix));
    cudaMalloc(&d_upper_A, sizeof(Matrix));
    cudaMalloc(&d_pre_lower_A, sizeof(Matrix));
    cudaMalloc(&d_pre_upper_A, sizeof(Matrix));
    cudaMalloc(&d_lower_c, sizeof(Vector));
    cudaMalloc(&d_upper_c, sizeof(Vector));
    cudaMalloc(&d_pre_lower_c, sizeof(Vector));
    cudaMalloc(&d_pre_upper_c, sizeof(Vector));
    cudaMalloc(&d_pre_lower, sizeof(Vector));
    cudaMalloc(&d_pre_upper, sizeof(Vector));
    cudaMalloc(&d_alpha_l, sizeof(Vector));
    cudaMalloc(&d_beta_l, sizeof(Vector));
    cudaMalloc(&d_alpha_u, sizeof(Vector));
    cudaMalloc(&d_beta_u, sizeof(Vector));
    cudaMalloc(&d_xl, sizeof(Vector));
    cudaMalloc(&d_xu, sizeof(Vector));

    for (int l = 0; l < MAX_LAYERS; ++l) {
      cudaMalloc(&d_cached_alpha_l[l], sizeof(Vector));
      cudaMalloc(&d_cached_beta_l[l], sizeof(Vector));
      cudaMalloc(&d_cached_alpha_u[l], sizeof(Vector));
      cudaMalloc(&d_cached_beta_u[l], sizeof(Vector));
    }

    // forward + backward용
    cudaMalloc(&d_bwd_lower_M, sizeof(Matrix));
    cudaMalloc(&d_bwd_upper_M, sizeof(Matrix));
    cudaMalloc(&d_bwd_lower_pos, sizeof(Matrix));
    cudaMalloc(&d_bwd_lower_neg, sizeof(Matrix));
    cudaMalloc(&d_bwd_upper_pos, sizeof(Matrix));
    cudaMalloc(&d_bwd_upper_neg, sizeof(Matrix));
    cudaMalloc(&d_bwd_lower_coeff, sizeof(Matrix));
    cudaMalloc(&d_bwd_upper_coeff, sizeof(Matrix));
    cudaMalloc(&d_bwd_new_lower_M, sizeof(Matrix));
    cudaMalloc(&d_bwd_new_upper_M, sizeof(Matrix));

    cudaMalloc(&d_bwd_lower_p, sizeof(Vector));
    cudaMalloc(&d_bwd_upper_p, sizeof(Vector));
    cudaMalloc(&d_bwd_term_lp, sizeof(Vector));
    cudaMalloc(&d_bwd_term_ln, sizeof(Vector));
    cudaMalloc(&d_bwd_new_lower_p, sizeof(Vector));
    cudaMalloc(&d_bwd_new_upper_p, sizeof(Vector));

    // 추론을 할 때 레이어 두개만 있으면 가중치랑 곱해줄 수 있으니까
    // 즉 인풋 layer -> 아웃풋 layer에 순전파 이후  아웃풋 layer와 인풋 layer swap (이 시점에서 input 레이어는 쓰레기 값)
    cudaMalloc(&d_infer_vec[0], sizeof(Vector));
    cudaMalloc(&d_infer_vec[1], sizeof(Vector));

    // cudaMalloc 직후 gpu 메모리에 들어있는 쓰레기 값 초기화
    // graph 캡처할 때 사전검증 하는 과정에서 쓰레기 값이 유입되는 걸 방지하기 위함
    float dummy_eps = 1e-4f;
    current_eps = dummy_eps;
    cudaMemcpy(d_eps, &dummy_eps, sizeof(float), cudaMemcpyHostToDevice);
    Vector dummy_x = make_zero_vector(in_dim);
    cudaMemcpy(d_x0, &dummy_x, sizeof(Vector), cudaMemcpyHostToDevice);

    // 캡처
    build_infer_graph(net);
    build_bound_graph(net, method);
    build_combined_graph(net, method);

    initialized = true;
  }

  // destroy
  void cleanup() {
    if (!initialized) return;
    if (instance_infer) { cudaGraphExecDestroy(instance_infer); instance_infer = nullptr; }
    if (graph_infer) { cudaGraphDestroy(graph_infer); graph_infer = nullptr; }
    if (instance_bound) { cudaGraphExecDestroy(instance_bound); instance_bound = nullptr; }
    if (graph_bound) { cudaGraphDestroy(graph_bound); graph_bound = nullptr; }
    if (instance_combined) { cudaGraphExecDestroy(instance_combined); instance_combined = nullptr; }
    if (graph_combined) { cudaGraphDestroy(graph_combined); graph_combined = nullptr; }

    if (ev_start) { cudaEventDestroy(ev_start); ev_start = nullptr; }
    if (ev_stop)  { cudaEventDestroy(ev_stop);  ev_stop = nullptr; }

    cudaFree(d_x0); d_x0 = nullptr;
    cudaFree(d_eps); d_eps = nullptr;
    cudaFree(d_y0); d_y0 = nullptr;
    cudaFree(d_final_lower); d_final_lower = nullptr;
    cudaFree(d_final_upper); d_final_upper = nullptr;

    if (h_x0) { cudaFreeHost(h_x0); h_x0 = nullptr; }
    if (h_y0) { cudaFreeHost(h_y0); h_y0 = nullptr; }
    if (h_final_lower) { cudaFreeHost(h_final_lower); h_final_lower = nullptr; }
    if (h_final_upper) { cudaFreeHost(h_final_upper); h_final_upper = nullptr; }

    cudaFree(d_lower_A); d_lower_A = nullptr;
    cudaFree(d_upper_A); d_upper_A = nullptr;
    cudaFree(d_pre_lower_A); d_pre_lower_A = nullptr;
    cudaFree(d_pre_upper_A); d_pre_upper_A = nullptr;
    cudaFree(d_lower_c); d_lower_c = nullptr;
    cudaFree(d_upper_c); d_upper_c = nullptr;
    cudaFree(d_pre_lower_c); d_pre_lower_c = nullptr;
    cudaFree(d_pre_upper_c); d_pre_upper_c = nullptr;
    cudaFree(d_pre_lower); d_pre_lower = nullptr;
    cudaFree(d_pre_upper); d_pre_upper = nullptr;
    cudaFree(d_alpha_l); d_alpha_l = nullptr;
    cudaFree(d_beta_l); d_beta_l = nullptr;
    cudaFree(d_alpha_u); d_alpha_u = nullptr;
    cudaFree(d_beta_u); d_beta_u = nullptr;
    cudaFree(d_xl); d_xl = nullptr;
    cudaFree(d_xu); d_xu = nullptr;

    for (int l = 0; l < MAX_LAYERS; ++l) {
      cudaFree(d_cached_alpha_l[l]); d_cached_alpha_l[l] = nullptr;
      cudaFree(d_cached_beta_l[l]); d_cached_beta_l[l] = nullptr;
      cudaFree(d_cached_alpha_u[l]); d_cached_alpha_u[l] = nullptr;
      cudaFree(d_cached_beta_u[l]); d_cached_beta_u[l] = nullptr;
    }

    cudaFree(d_bwd_lower_M); d_bwd_lower_M = nullptr;
    cudaFree(d_bwd_upper_M); d_bwd_upper_M = nullptr;
    cudaFree(d_bwd_lower_pos); d_bwd_lower_pos = nullptr;
    cudaFree(d_bwd_lower_neg); d_bwd_lower_neg = nullptr;
    cudaFree(d_bwd_upper_pos); d_bwd_upper_pos = nullptr;
    cudaFree(d_bwd_upper_neg); d_bwd_upper_neg = nullptr;
    cudaFree(d_bwd_lower_coeff); d_bwd_lower_coeff = nullptr;
    cudaFree(d_bwd_upper_coeff); d_bwd_upper_coeff = nullptr;
    cudaFree(d_bwd_new_lower_M); d_bwd_new_lower_M = nullptr;
    cudaFree(d_bwd_new_upper_M); d_bwd_new_upper_M = nullptr;

    cudaFree(d_bwd_lower_p); d_bwd_lower_p = nullptr;
    cudaFree(d_bwd_upper_p); d_bwd_upper_p = nullptr;
    cudaFree(d_bwd_term_lp); d_bwd_term_lp = nullptr;
    cudaFree(d_bwd_term_ln); d_bwd_term_ln = nullptr;
    cudaFree(d_bwd_new_lower_p); d_bwd_new_lower_p = nullptr;
    cudaFree(d_bwd_new_upper_p); d_bwd_new_upper_p = nullptr;

    cudaFree(d_infer_vec[0]); d_infer_vec[0] = nullptr;
    cudaFree(d_infer_vec[1]); d_infer_vec[1] = nullptr;

    if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    initialized = false;
    last_uploaded_x_addr = nullptr;
  }

  // eps 업데이트
  void set_eps(float eps) {
    if (std::abs(eps - current_eps) < 1e-12f) return; // 같은 숫자면 아무것도 안 함
    current_eps = eps;
    cudaMemcpyAsync(d_eps, &eps, sizeof(float), cudaMemcpyHostToDevice, stream);
  }

  
  // 추론 graph 실행
  // measure: 시스템 인자/호출자의 요청이 있을 때만 cudaEvent를 기록하여 불필요한 드라이버 오버헤드 방지
  void run_infer(const Vector& x0, Vector& y0, bool measure = false) {
    const size_t in_bytes = sizeof(int) + (size_t)in_dim * sizeof(float); // 딱 입력 차원 개수만큼만 계산해서 보내주기 위한 계산용..
    cudaMemcpyAsync(d_x0, &x0, in_bytes, cudaMemcpyHostToDevice, stream); // 기존에는 Vector 크기만큼 바로 복사했는데 ==> in_bytes
    // 원래 Vector 명세   float v[MAX_DIM]{}; // 4byte * 512 ==> 2KB (double 대비 절반) , 이걸 4byte * 256(입력 개수) 로 바꿈
    last_uploaded_x_addr = &x0;

    if (measure && ev_start && ev_stop) cudaEventRecord(ev_start, stream); // 커널 시간 측정 시작 (요청 시에만)
    cudaGraphLaunch(instance_infer, stream);
    if (measure && ev_start && ev_stop) cudaEventRecord(ev_stop, stream); // 끝

    const size_t out_bytes = sizeof(int) + (size_t)out_dim * sizeof(float); // 이것도 데이터 복사양 최소화 (계산)
    cudaMemcpyAsync(h_y0, d_y0, out_bytes, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    if (measure && ev_start && ev_stop) {
      cudaEventElapsedTime(&last_gpu_time_ms, ev_start, ev_stop);
    }
    y0.n = out_dim;
    memcpy(y0.v, h_y0->v, (size_t)out_dim * sizeof(float)); // 딱 출력 노드 개수인 16 * 4byte만 가져오기 위함 ..
  }

  // CROWN Bound 계산 실행
  // 최솟값(lb)과 최댓값(ub) 꺼내오기
  void run_bound(const Vector& x0, float eps, Vector& lb, Vector& ub, int method, bool allow_cached_x = true, bool measure = false) {
    set_eps(eps); // 필요하면 새로운 오차값만 전달
    if (!allow_cached_x || last_uploaded_x_addr != &x0) {
      const size_t in_bytes = sizeof(int) + (size_t)in_dim * sizeof(float);
      cudaMemcpyAsync(d_x0, &x0, in_bytes, cudaMemcpyHostToDevice, stream);
      last_uploaded_x_addr = &x0;
    }

    if (measure && ev_start && ev_stop) cudaEventRecord(ev_start, stream);
    cudaGraphLaunch(instance_bound, stream); 
    if (measure && ev_start && ev_stop) cudaEventRecord(ev_stop, stream);

    // 이것도 16개 노드 * 두개의 바운드 해서 총 32 (* 4byte)만 딱 가져오려고
    const size_t out_bytes = sizeof(int) + (size_t)out_dim * sizeof(float);
    cudaMemcpyAsync(h_final_lower, d_final_lower, out_bytes, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_final_upper, d_final_upper, out_bytes, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    if (measure && ev_start && ev_stop) {
      cudaEventElapsedTime(&last_gpu_time_ms, ev_start, ev_stop);
    }
    lb.n = out_dim;
    ub.n = out_dim;
    memcpy(lb.v, h_final_lower->v, (size_t)out_dim * sizeof(float));
    memcpy(ub.v, h_final_upper->v, (size_t)out_dim * sizeof(float));
  }


  // 추론 + bound 통합 graph
  void run_combined(const Vector& x0, float eps, Vector& y0, Vector& lb, Vector& ub, int method, bool measure = false) {
    set_eps(eps);
    const size_t in_bytes = sizeof(int) + (size_t)in_dim * sizeof(float);
    cudaMemcpyAsync(d_x0, &x0, in_bytes, cudaMemcpyHostToDevice, stream);
    last_uploaded_x_addr = &x0;

    if (measure && ev_start && ev_stop) cudaEventRecord(ev_start, stream);
    cudaGraphLaunch(instance_combined, stream); 
    if (measure && ev_start && ev_stop) cudaEventRecord(ev_stop, stream);

    const size_t out_bytes = sizeof(int) + (size_t)out_dim * sizeof(float);
    cudaMemcpyAsync(h_y0, d_y0, out_bytes, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_final_lower, d_final_lower, out_bytes, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_final_upper, d_final_upper, out_bytes, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    if (measure && ev_start && ev_stop) {
      cudaEventElapsedTime(&last_gpu_time_ms, ev_start, ev_stop);
    }
    y0.n = out_dim;
    lb.n = out_dim;
    ub.n = out_dim;
    memcpy(y0.v, h_y0->v, (size_t)out_dim * sizeof(float));
    memcpy(lb.v, h_final_lower->v, (size_t)out_dim * sizeof(float));
    memcpy(ub.v, h_final_upper->v, (size_t)out_dim * sizeof(float));
  }

private:
  // 추론 커널
  void record_infer_kernels(const FullyConnectedNetwork &net) {
    if (net.num_layers == 1) { // 가중치 레이어가 한 개인 경우 바로 추론 시작
      const int rows = net.W[0].rows;
      const int blocks = (rows + 255) / 256;
      matvec_bias_gpu<<<blocks, 256, 0, stream>>>(g_pool.d_weight[0], d_x0, g_pool.d_bias[0], d_y0);
      apply_activation_gpu<<<blocks, 256, 0, stream>>>(net.act[0], d_y0);
      return;
    }

    // 맨 처음 입력값 d_x0를 첫 번째 연습장(d_in)에 배달하는 대신 0번 레이어에 직결 (copy_vector_gpu 생략)
    Vector *cur_in = d_x0;
    Vector *cur_out = d_infer_vec[0];

    // 1층, 2층, 3층... 마지막 층까지 차례대로 가중치 곱하고 활성화 함수(ReLU 등) 통과
    for (int l = 0; l < net.num_layers; ++l) {
      const int rows = net.W[l].rows;
      const int blocks = (rows + 255) / 256;
      Vector *dest = (l == net.num_layers - 1) ? d_y0 : cur_out; // 최종 결과를 d_y0 방에 직접 저장 (copy_vector_gpu 생략)

      matvec_bias_gpu<<<blocks, 256, 0, stream>>>(g_pool.d_weight[l], cur_in, g_pool.d_bias[l], dest);
      apply_activation_gpu<<<blocks, 256, 0, stream>>>(net.act[l], dest);

      // swap 대신 수동으로 코드 적은 것
      cur_in = dest;
      cur_out = (dest == d_infer_vec[0]) ? d_infer_vec[1] : d_infer_vec[0]; // 다음 층(layer)을 위해 입출력 swap 
    }
  }

  // forward 커널 
  void record_forward_bound_kernels(const FullyConnectedNetwork &net, bool is_pure_forward) {
    const int in_dim = network_input_dim(net);

    // x+- eps ==> xu, xl
    compute_input_box_stream_gpu<<<(in_dim + 255) / 256, 256, 0, stream>>>(
        d_x0, d_eps, d_xl, d_xu, in_dim);

    //  CROWN Forward 
    // 첫 층의 항등행렬을 굳이 곱할 필요가 없다.
    for (int l = 0; l < net.num_layers; ++l) {
      const Matrix *d_W_pos = g_pool.d_weight_pos[l];
      const Matrix *d_W_neg = g_pool.d_weight_neg[l];
      const int weight_rows = net.W[l].rows;
      const int matrix_elements = weight_rows * in_dim;
      const int matrix_blocks = (matrix_elements + 255) / 256;
      const int vector_blocks = (weight_rows + 255) / 256;
      const Vector *d_bias = g_pool.d_bias[l];
      // 임시 포인터를 만든다 , l : 0번일 때는 pre_lower/upper가 가중치를 가리키고, 아닐때는 affine bound 값을 가리켜야 하므로
      const Matrix *pre_lower_A = d_pre_lower_A;
      const Matrix *pre_upper_A = d_pre_upper_A;
      const Vector *pre_lower_c = d_pre_lower_c;
      const Vector *pre_upper_c = d_pre_upper_c;

      if (l == 0) {
        // 입력의 affine 계수는 A = I, c = 0이므로 첫 층의 계수는 W와 b다.
        pre_lower_A = pre_upper_A = g_pool.d_weight[l];
        pre_lower_c = pre_upper_c = d_bias;
      } else {
        matmul_bound_pair_gpu<<<matrix_blocks, 256, 0, stream>>>(
            d_W_pos, d_lower_A, d_W_neg, d_upper_A,
            d_pre_lower_A, d_pre_upper_A);
        matvec_bound_pair_bias_gpu<<<vector_blocks, 256, 0, stream>>>(
            d_W_pos, d_lower_c, d_W_neg, d_upper_c, d_bias,
            d_pre_lower_c, d_pre_upper_c);
      }

      // 이번 층의 활성화 전 최소/최대 범위 구하기
      affine_minmax_pair_gpu<<<vector_blocks, 256, 0, stream>>>(
          pre_lower_A, pre_lower_c, pre_upper_A, pre_upper_c,
          d_xl, d_xu, d_pre_lower, d_pre_upper);

      // 꺾인 ReLU 함수를 (선형 완화: Relaxation)으로 감싸기
      // 캐시처리도 통합 (다만 pure_forward일때만 통합된 커널 쓰고 아니면 기존 커널 그대로 쓰기)
      if (net.act[l] == ActivationType::Relu) {
        if (!is_pure_forward) {
          relu_relax_and_cache_gpu<<<vector_blocks, 256, 0, stream>>>(
              d_pre_lower, d_pre_upper, d_alpha_l, d_beta_l, d_alpha_u, d_beta_u,
              d_cached_alpha_l[l], d_cached_beta_l[l],
              d_cached_alpha_u[l], d_cached_beta_u[l]);
        } else {
          relu_relax_full_gpu<<<vector_blocks, 256, 0, stream>>>(
              d_pre_lower, d_pre_upper, d_alpha_l, d_beta_l, d_alpha_u, d_beta_u);
        }
      } else if (net.act[l] == ActivationType::Linear) {
        if (!is_pure_forward) {
          linear_relax_and_cache_gpu<<<vector_blocks, 256, 0, stream>>>(
              d_alpha_l, d_beta_l, d_alpha_u, d_beta_u, weight_rows,
              d_cached_alpha_l[l], d_cached_beta_l[l],
              d_cached_alpha_u[l], d_cached_beta_u[l]);
        } else {
          linear_relax_full_gpu<<<vector_blocks, 256, 0, stream>>>(
              d_alpha_l, d_beta_l, d_alpha_u, d_beta_u, weight_rows);
        }
      }

      // 다음 층을 위한 행렬/상수항 갱신을 한 커널에서 처리
      const int affine_elements = max(matrix_elements, weight_rows);
      const int affine_blocks = (affine_elements + 255) / 256;
      rowwise_scale_and_affine_pair_gpu<<<affine_blocks, 256, 0, stream>>>(
          pre_lower_A, d_alpha_l, pre_lower_c, d_beta_l,
          pre_upper_A, d_alpha_u, pre_upper_c, d_beta_u,
          d_lower_A, d_upper_A, d_lower_c, d_upper_c);
    }

    // 순수 forward 모드일 때는 여기서 바로 최종 하한선/상한선을 계산
    if (is_pure_forward) {
      const int out_dim = network_output_dim(net);
      const int blocks = (out_dim + 255) / 256;
      affine_minmax_pair_gpu<<<blocks, 256, 0, stream>>>(
          d_lower_A, d_lower_c, d_upper_A, d_upper_c,
          d_xl, d_xu, d_final_lower, d_final_upper);
    }
  }

  // backward 바운드 계산 커널 
  void record_backward_bound_kernels(const FullyConnectedNetwork &net) {
    record_forward_bound_kernels(net, false);

    const int out_dim = network_output_dim(net);
    const int matrix_rows = out_dim;
    const int matrix_cols = out_dim;
    const int vector_n = out_dim;
    const int init_elements = max(matrix_rows * matrix_cols, vector_n);

    initialize_bound_state_gpu<<<(init_elements + 255) / 256, 256, 0, stream>>>(
        d_bwd_lower_M, d_bwd_upper_M, d_bwd_lower_p, d_bwd_upper_p,
        matrix_rows, matrix_cols, vector_n,
        true, true, true, true);

    Matrix *lower_M = d_bwd_lower_M;
    Matrix *upper_M = d_bwd_upper_M;
    Matrix *new_lower_M = d_bwd_new_lower_M;
    Matrix *new_upper_M = d_bwd_new_upper_M;
    Vector *lower_p = d_bwd_lower_p;
    Vector *upper_p = d_bwd_upper_p;
    Vector *new_lower_p = d_bwd_new_lower_p;
    Vector *new_upper_p = d_bwd_new_upper_p;

    // 역전파
    for (int l = net.num_layers - 1; l >= 0; --l) {
      const int m_rows = matrix_rows;
      const int m_cols = net.layer_out_dim[l];
      const int w_cols = net.layer_in_dim[l];
      const int matrix_elems = m_rows * m_cols;
      const int matrix_blocks = (matrix_elems + 255) / 256;
      const int vector_blocks = (m_rows + 255) / 256;

      // 해당 layer 완화 기울기
      const Vector *alpha_l = d_cached_alpha_l[l];
      const Vector *beta_l = d_cached_beta_l[l];
      const Vector *alpha_u = d_cached_alpha_u[l];
      const Vector *beta_u = d_cached_beta_u[l];

      // 계수 행렬 만들기
      build_coeff_pair_fused_gpu<<<matrix_blocks, 256, 0, stream>>>(
          lower_M, upper_M, alpha_l, alpha_u, d_bwd_lower_coeff, d_bwd_upper_coeff);

      // 신경망 가중치(W)와 뒤에서 온 행렬 곱하기
      backward_matmul_pair_gpu<<<(m_rows * w_cols + 255) / 256, 256, 0, stream>>>(
          d_bwd_lower_coeff, d_bwd_upper_coeff, g_pool.d_weight[l], new_lower_M, new_upper_M);

      // 부호 분리와 편향(bias) 누적을 한 커널에서 처리
      const Vector *bias = g_pool.d_bias[l];
      affine_term_pair_fused_gpu<<<(net.layer_out_dim[l] + 255) / 256, 256, 0, stream>>>(
          alpha_l, beta_l, alpha_u, beta_u, bias, d_bwd_term_lp, d_bwd_term_ln);

      // 부호 분리 + 편향 누적이 이거
      backward_bias_pair_direct_gpu<<<vector_blocks, 256, 0, stream>>>(
          lower_M, upper_M,
          d_bwd_term_lp, d_bwd_term_ln, d_bwd_term_ln, d_bwd_term_lp,
          lower_p, upper_p, new_lower_p, new_upper_p);

      // 다음 층 역전파을 위해 포인터 교체 (스왑)
      std::swap(lower_M, new_lower_M);
      std::swap(upper_M, new_upper_M);
      std::swap(lower_p, new_lower_p);
      std::swap(upper_p, new_upper_p);
    }
    // 맨 앞 입력층까지 밀고 온 행렬과 초기 입력 상자(xl, xu)를 곱해서 최종 하한, 상한 결정
    const int blocks = (out_dim + 255) / 256;
    affine_minmax_pair_gpu<<<blocks, 256, 0, stream>>>(
        lower_M, lower_p, upper_M, upper_p, d_xl, d_xu, d_final_lower, d_final_upper);
  }


  // backward_only 바운드 계산 커널 기록 (CUDA Graph 캡처용)
  void record_backward_only_bound_kernels(const FullyConnectedNetwork &net) {
    const int in_dim = network_input_dim(net);

    // [1] 입력 박스 계산 (d_x0, d_eps -> d_xl, d_xu)
    compute_input_box_stream_gpu<<<(in_dim + 255) / 256, 256, 0, stream>>>(
        d_x0, d_eps, d_xl, d_xu, in_dim);

    // [2] 모든 레이어의 이완 계수(alpha, beta)를 Backward-Only Iteration으로 계산
    for (int k = 0; k < net.num_layers; ++k) {
      // 카피 커널 쓸 필요 없이 이미 VRAM에 올라간 가중치를 그대로 사용
      Matrix *lower_M     = g_pool.d_weight[k];
      Matrix *upper_M     = g_pool.d_weight[k];
      Matrix *new_lower_M = d_bwd_lower_M;
      Matrix *new_upper_M = d_bwd_upper_M;

      // 얘도 동일하게 bias 올라간거 사용
      Vector *lower_p     = g_pool.d_bias[k];
      Vector *upper_p     = g_pool.d_bias[k];
      Vector *new_lower_p = d_bwd_lower_p;
      Vector *new_upper_p = d_bwd_upper_p;
      bool first_step = true;

      // r = k - 1 down to 0 (입력층까지 역전파)
      for (int r = k - 1; r >= 0; --r) {
        const int m_rows = net.W[k].rows;
        const int m_cols = net.layer_out_dim[r];
        const int w_cols = net.layer_in_dim[r];
        const int matrix_elems = m_rows * m_cols;
        const int matrix_blocks = (matrix_elems + 255) / 256;
        const int vector_blocks = (m_rows + 255) / 256;

        const Vector *alpha_l = d_cached_alpha_l[r];
        const Vector *beta_l  = d_cached_beta_l[r];
        const Vector *alpha_u = d_cached_alpha_u[r];
        const Vector *beta_u  = d_cached_beta_u[r];

        build_coeff_pair_fused_gpu<<<matrix_blocks, 256, 0, stream>>>(
            lower_M, upper_M, alpha_l, alpha_u, d_bwd_lower_coeff, d_bwd_upper_coeff);

        backward_matmul_pair_gpu<<<(m_rows * w_cols + 255) / 256, 256, 0, stream>>>(
            d_bwd_lower_coeff, d_bwd_upper_coeff, g_pool.d_weight[r], new_lower_M, new_upper_M);

        const Vector *bias = g_pool.d_bias[r];
        affine_term_pair_fused_gpu<<<(net.layer_out_dim[r] + 255) / 256, 256, 0, stream>>>(
            alpha_l, beta_l, alpha_u, beta_u, bias, d_bwd_term_lp, d_bwd_term_ln);

        // 부호 분리 + 편향 누적 커널 통합
        backward_bias_pair_direct_gpu<<<vector_blocks, 256, 0, stream>>>(
            lower_M, upper_M,
            d_bwd_term_lp, d_bwd_term_ln, d_bwd_term_ln, d_bwd_term_lp,
            lower_p, upper_p, new_lower_p, new_upper_p);

        if (first_step) {
          // 처음에만 넣어주고 그 이후부터는 ping pong
          lower_M = new_lower_M;
          upper_M = new_upper_M;
          lower_p = new_lower_p;
          upper_p = new_upper_p;
          new_lower_M = d_bwd_new_lower_M;
          new_upper_M = d_bwd_new_upper_M;
          new_lower_p = d_bwd_new_lower_p;
          new_upper_p = d_bwd_new_upper_p;
          first_step = false;
        } else {
          std::swap(lower_M, new_lower_M);
          std::swap(upper_M, new_upper_M);
          std::swap(lower_p, new_lower_p);
          std::swap(upper_p, new_upper_p);
        }
      }

      // 레이어 k의 pre-activation bound 계산
      const int pre_dim = net.layer_out_dim[k];
      const int pre_blocks = (pre_dim + 255) / 256;
      affine_minmax_pair_gpu<<<pre_blocks, 256, 0, stream>>>(
          lower_M, lower_p, upper_M, upper_p, d_xl, d_xu, d_pre_lower, d_pre_upper);

      // 레이어 k의 활성화 함수 Relaxation 계산 -> d_cached_...[k]에 저장
      if (net.act[k] == ActivationType::Relu) {
        relu_relax_full_gpu<<<pre_blocks, 256, 0, stream>>>(
            d_pre_lower, d_pre_upper,
            d_cached_alpha_l[k], d_cached_beta_l[k],
            d_cached_alpha_u[k], d_cached_beta_u[k]);
      } else if (net.act[k] == ActivationType::Linear) {
        linear_relax_full_gpu<<<pre_blocks, 256, 0, stream>>>(
            d_cached_alpha_l[k], d_cached_beta_l[k],
            d_cached_alpha_u[k], d_cached_beta_u[k], pre_dim);
      }
    }

    // [3] 최종 출력층에 대해 역전파 1회 수행 (record_backward_bound_kernels와 동일)
    const int out_dim = network_output_dim(net);
    const int matrix_rows = out_dim;
    const int matrix_cols = out_dim;
    const int vector_n = out_dim;
    const int init_elements = max(matrix_rows * matrix_cols, vector_n);

    initialize_bound_state_gpu<<<(init_elements + 255) / 256, 256, 0, stream>>>(
        d_bwd_lower_M, d_bwd_upper_M, d_bwd_lower_p, d_bwd_upper_p,
        matrix_rows, matrix_cols, vector_n,
        true, true, true, true);

    Matrix *lower_M     = d_bwd_lower_M;
    Matrix *upper_M     = d_bwd_upper_M;
    Matrix *new_lower_M = d_bwd_new_lower_M;
    Matrix *new_upper_M = d_bwd_new_upper_M;
    Vector *lower_p     = d_bwd_lower_p;
    Vector *upper_p     = d_bwd_upper_p;
    Vector *new_lower_p = d_bwd_new_lower_p;
    Vector *new_upper_p = d_bwd_new_upper_p;

    for (int l = net.num_layers - 1; l >= 0; --l) {
      const int m_rows = matrix_rows;
      const int m_cols = net.layer_out_dim[l];
      const int w_cols = net.layer_in_dim[l];
      const int matrix_elems = m_rows * m_cols;
      const int matrix_blocks = (matrix_elems + 255) / 256;
      const int vector_blocks = (m_rows + 255) / 256;

      const Vector *alpha_l = d_cached_alpha_l[l];
      const Vector *beta_l  = d_cached_beta_l[l];
      const Vector *alpha_u = d_cached_alpha_u[l];
      const Vector *beta_u  = d_cached_beta_u[l];

      build_coeff_pair_fused_gpu<<<matrix_blocks, 256, 0, stream>>>(
          lower_M, upper_M, alpha_l, alpha_u, d_bwd_lower_coeff, d_bwd_upper_coeff);

      backward_matmul_pair_gpu<<<(m_rows * w_cols + 255) / 256, 256, 0, stream>>>(
          d_bwd_lower_coeff, d_bwd_upper_coeff, g_pool.d_weight[l], new_lower_M, new_upper_M);

      const Vector *bias = g_pool.d_bias[l];
      affine_term_pair_fused_gpu<<<(net.layer_out_dim[l] + 255) / 256, 256, 0, stream>>>(
          alpha_l, beta_l, alpha_u, beta_u, bias, d_bwd_term_lp, d_bwd_term_ln);

      // 부호 분리 + 편향 누적 커널 통합
      backward_bias_pair_direct_gpu<<<vector_blocks, 256, 0, stream>>>(
          lower_M, upper_M,
          d_bwd_term_lp, d_bwd_term_ln, d_bwd_term_ln, d_bwd_term_lp,
          lower_p, upper_p, new_lower_p, new_upper_p);

      std::swap(lower_M, new_lower_M);
      std::swap(upper_M, new_upper_M);
      std::swap(lower_p, new_lower_p);
      std::swap(upper_p, new_upper_p);
    }

    // 최종 정답(final_lower, final_upper) 도출
    const int blocks = (out_dim + 255) / 256;
    affine_minmax_pair_gpu<<<blocks, 256, 0, stream>>>(
        lower_M, lower_p, upper_M, upper_p, d_xl, d_xu, d_final_lower, d_final_upper);
  }

  //  추론 캡쳐
  void build_infer_graph(const FullyConnectedNetwork &net) {
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) {
      std::cerr << "cudaStreamBeginCapture (infer) failed: " << cudaGetErrorString(err) << std::endl;
      return;
    }
    record_infer_kernels(net);
    err = cudaStreamEndCapture(stream, &graph_infer); 
    if (err != cudaSuccess) {
      std::cerr << "cudaStreamEndCapture (infer) failed: " << cudaGetErrorString(err) << std::endl;
      return;
    }
    // 실행 파일로 인스턴스화
    err = cudaGraphInstantiate(&instance_infer, graph_infer, nullptr, nullptr, 0);
    if (err != cudaSuccess) {
      std::cerr << "cudaGraphInstantiate (infer) failed: " << cudaGetErrorString(err) << std::endl;
      return;
    }
  }

  // bound 캡쳐
  void build_bound_graph(const FullyConnectedNetwork &net, int method) {
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal); 
    if (err != cudaSuccess) {
      std::cerr << "cudaStreamBeginCapture (bound) failed: " << cudaGetErrorString(err) << std::endl;
      return;
    }
    if (method == 0) {
      record_forward_bound_kernels(net, true);  // Forward
    } else if(method == 1) {
      record_backward_bound_kernels(net);       // Backward
    } else {
      record_backward_only_bound_kernels(net); // backward_only 
    }
    err = cudaStreamEndCapture(stream, &graph_bound); 
    if (err != cudaSuccess) {
      std::cerr << "cudaStreamEndCapture (bound) failed: " << cudaGetErrorString(err) << std::endl;
      return;
    }
    err = cudaGraphInstantiate(&instance_bound, graph_bound, nullptr, nullptr, 0);
    if (err != cudaSuccess) {
      std::cerr << "cudaGraphInstantiate (bound) failed: " << cudaGetErrorString(err) << std::endl;
      return;
    }
  }

  // 추론 + 바운드 통합 캡처
  void build_combined_graph(const FullyConnectedNetwork &net, int method) {
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) {
      std::cerr << "cudaStreamBeginCapture (combined) failed: " << cudaGetErrorString(err) << std::endl;
      return;
    }
    record_infer_kernels(net); // 추론
    if (method == 0) {
      record_forward_bound_kernels(net, true);  // Forward
    } else if(method == 1) {
      record_backward_bound_kernels(net);       // Backward
    } else {
      record_backward_only_bound_kernels(net); // backward_only
    }
    err = cudaStreamEndCapture(stream, &graph_combined);
    if (err != cudaSuccess) {
      std::cerr << "cudaStreamEndCapture (combined) failed: " << cudaGetErrorString(err) << std::endl;
      return;
    }
    err = cudaGraphInstantiate(&instance_combined, graph_combined, nullptr, nullptr, 0);
    if (err != cudaSuccess) {
      std::cerr << "cudaGraphInstantiate (combined) failed: " << cudaGetErrorString(err) << std::endl;
      return;
    }
  }
};

// 전역 매니저 객체
static CrownCUDAGraphManager g_crown_graph;

// initiate
void init_crown_cuda_graph(const FullyConnectedNetwork& net, int method, int mode = 1) {
  g_crown_graph.init(net, method, mode);
}

// 오차 범위(eps) 변경
void set_crown_cuda_graph_eps(float eps) {
  g_crown_graph.set_eps(eps);
}

// 추론 실행
void run_crown_cuda_graph_infer(const Vector& x0, Vector& y0, bool measure = false) {
  g_crown_graph.run_infer(x0, y0, measure);
}

// 바운드 계산 (lb, ub 계산)
void run_crown_cuda_graph_bound(const Vector& x0, float eps, Vector& lb, Vector& ub, int method, bool allow_cached_x = true, bool measure = false) {
  g_crown_graph.run_bound(x0, eps, lb, ub, method, allow_cached_x, measure);
}

// 추론 + 바운드 실행 (y0, lb, ub 동시 계산)
void run_crown_cuda_graph_combined(const Vector& x0, float eps, Vector& y0, Vector& lb, Vector& ub, int method, bool measure = false) {
  g_crown_graph.run_combined(x0, eps, y0, lb, ub, method, measure);
}

// destoryer (메모리 해제)
void cleanup_crown_cuda_graph() {
  g_crown_graph.cleanup();
}

// 실시간 GPU 순수 실행 시간(ms) 확인
float get_crown_cuda_graph_last_gpu_time_ms() {
  return g_crown_graph.last_gpu_time_ms;
}

// Pinned 입력을 명시적으로 요청한 호출자만 입력 버퍼를 할당한다.
Vector* get_crown_cuda_graph_pinned_input() {
  if (!g_crown_graph.initialized) return nullptr;
  if (!g_crown_graph.h_x0) {
    const cudaError_t err = cudaHostAlloc(&g_crown_graph.h_x0, sizeof(Vector), cudaHostAllocDefault);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("Pinned input allocation failed: ") + cudaGetErrorString(err));
    }
  }
  return g_crown_graph.h_x0;
}

// 데이터셋 뭉치를 하나의 단일 샘플인 것처럼 나누기 위한 용도
// (실제 환경에서는 입력이 하나씩 도착함)
// 오프라인 환경에서는 데이터셋이니까 VRAM으로 올릴 데이터를 데이터셋에서 뗀 다음 dst->v에 복사하고 올리는 방식을 사용했다
// 그때 사용한 함수
void stage_crown_cuda_graph_input(const Vector& src) {
  Vector* dst = get_crown_cuda_graph_pinned_input();
  if (!dst) return;

  const int active_dim = g_crown_graph.in_dim;
  dst->n = active_dim;
  std::memcpy(dst->v, src.v, static_cast<size_t>(active_dim) * sizeof(float));
}


// 얘는 재귀버전이라 CUDA로 재작성하기 쉽지 않을 것임.. ==> 이터레이션 버전 추가
/*
class LiRPABackwardOnly {
public:
  BackwardBoundResult bound(const FullyConnectedNetwork &net, const Vector &x0,
                            float eps, const Matrix *output_lower_M = nullptr,
                            const Vector *output_lower_p = nullptr,
                            const Matrix *output_upper_M = nullptr,
                            const Vector *output_upper_p = nullptr) const {
    require(x0.n == network_input_dim(net),
            "LiRPABackwardOnly input dimension mismatch.");

    LayerBound layer_bounds[MAX_LAYERS]{};
    for (int l = 0; l < net.num_layers; ++l) {
      layer_bounds[l] =
          build_one_layer_relaxation(net, l, x0, eps, layer_bounds);
    }

    const int output_dim = network_output_dim(net);
    Matrix lower_M = output_lower_M ? *output_lower_M : make_eye(output_dim);
    Matrix upper_M = output_upper_M ? *output_upper_M : make_eye(output_dim);
    Vector lower_p =
        output_lower_p ? *output_lower_p : make_zero_vector(lower_M.rows);
    Vector upper_p =
        output_upper_p ? *output_upper_p : make_zero_vector(upper_M.rows);

    require(lower_M.cols == output_dim && upper_M.cols == output_dim,
            "Output spec matrix column mismatch.");
    require(lower_M.rows == upper_M.rows,
            "Output spec lower/upper row mismatch.");
    require(lower_p.n == lower_M.rows && upper_p.n == upper_M.rows,
            "Output spec vector row mismatch.");

    for (int l = net.num_layers - 1; l >= 0; --l) {
      const LayerBound &lb = layer_bounds[l];
      backward_one_layer(lower_M, lower_p, upper_M, upper_p, net.W[l], net.b[l],
                         lb.alpha_lower, lb.beta_lower, lb.alpha_upper,
                         lb.beta_upper);
    }

    BackwardBoundResult out;
    out.final_affine.lower_A = lower_M;
    out.final_affine.lower_c = lower_p;
    out.final_affine.upper_A = upper_M;
    out.final_affine.upper_c = upper_p;
    out.final_lower = affine_min(lower_M, lower_p, x0, eps);
    out.final_upper = affine_max(upper_M, upper_p, x0, eps);
    out.num_layer_bounds = net.num_layers;
    for (int l = 0; l < net.num_layers; ++l) {
      out.layer_bounds[l] = layer_bounds[l];
    }
    return out;
  }

private:
  static void relax_activation(ActivationType act, const Vector &pre_lower,
                               const Vector &pre_upper, Vector &alpha_l,
                               Vector &beta_l, Vector &alpha_u,
                               Vector &beta_u) {
    if (act == ActivationType::Linear) {
      alpha_l = make_zero_vector(pre_lower.n);
      alpha_u = make_zero_vector(pre_lower.n);
      beta_l = make_zero_vector(pre_lower.n);
      beta_u = make_zero_vector(pre_lower.n);
      for (int i = 0; i < pre_lower.n; ++i) {
        alpha_l.v[i] = 1.0;
        alpha_u.v[i] = 1.0;
      }
    } else if (act == ActivationType::Relu) {
      relu_relax(pre_lower, pre_upper, alpha_l, beta_l, alpha_u, beta_u);
    } else if (act == ActivationType::Sigmoid) {
      sigmoid_relax(pre_lower, pre_upper, alpha_l, beta_l, alpha_u, beta_u);
    } else {
      throw std::invalid_argument("No relaxation for activation.");
    }
  }

  static LayerBound build_one_layer_relaxation(const FullyConnectedNetwork &net, int layer,
                             const Vector &x0, float eps,
                             const LayerBound *previous_layer_bounds) {
    Matrix lower_M = net.W[layer];
    Matrix upper_M = net.W[layer];
    Vector lower_p = net.b[layer];
    Vector upper_p = net.b[layer];

    for (int prev = layer - 1; prev >= 0; --prev) {
      const LayerBound &lb = previous_layer_bounds[prev];
      backward_one_layer(lower_M, lower_p, upper_M, upper_p, net.W[prev],
                         net.b[prev], lb.alpha_lower, lb.beta_lower,
                         lb.alpha_upper, lb.beta_upper);
    }

    const Vector pre_lower = affine_min(lower_M, lower_p, x0, eps);
    const Vector pre_upper = affine_max(upper_M, upper_p, x0, eps);

    Vector alpha_l, beta_l, alpha_u, beta_u;
    relax_activation(net.act[layer], pre_lower, pre_upper, alpha_l, beta_l,
                     alpha_u, beta_u);

    LayerBound out;
    out.dim = alpha_l.n;
    out.alpha_lower = alpha_l;
    out.beta_lower = beta_l;
    out.alpha_upper = alpha_u;
    out.beta_upper = beta_u;
    return out;
  }
};
*/
} // namespace

// ============================================================
// Experiment 1-4: flattened 2D batch with FP32 CSR SpMM.
// The copied single-sample implementation above is the reference path.
// ============================================================

// CSR 가중치, cuSPARSE 행렬곱 및 CUDA Graph 준비
#include <cuda_runtime.h>
#include <cusparse.h>
#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Separate CUDA Graphs and event timing for this batch implementation.
struct CrownBatchGpuTimes {
  double inference_us = 0;
  double crown_us = 0;
};

enum class CrownBatchPhase { inference, bounds };

inline void check_batch_cuda(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

class CrownBatchPhaseTimer {
public:
  CrownBatchPhaseTimer() = default;
  CrownBatchPhaseTimer(const CrownBatchPhaseTimer&) = delete;
  CrownBatchPhaseTimer& operator=(const CrownBatchPhaseTimer&) = delete;
  ~CrownBatchPhaseTimer() { reset(); }

  void init(bool enabled) {
    if (enabled) {
      for (auto& event : events_) check_batch_cuda(cudaEventCreate(&event));
    }
  }

  bool enabled() const { return events_[0] != nullptr; }

  template<class Record>
  void record(cudaStream_t stream, CrownBatchPhase phase, const Record& kernels) const {
    const int start = 2 * static_cast<int>(phase);
    if (enabled()) check_batch_cuda(cudaEventRecordWithFlags(events_[start], stream, cudaEventRecordExternal));
    kernels();
    if (enabled()) check_batch_cuda(cudaEventRecordWithFlags(events_[start + 1], stream, cudaEventRecordExternal));
  }

  CrownBatchGpuTimes elapsed() const {
    if (!enabled()) return {};
    float inference_ms = 0, crown_ms = 0;
    check_batch_cuda(cudaEventElapsedTime(&inference_ms, events_[0], events_[1]));
    check_batch_cuda(cudaEventElapsedTime(&crown_ms, events_[2], events_[3]));
    return {inference_ms * 1000.0, crown_ms * 1000.0};
  }

  void reset() noexcept {
    for (auto& event : events_) {
      if (event) cudaEventDestroy(event);
      event = nullptr;
    }
  }

private:
  cudaEvent_t events_[4]{};
};

class CrownBatchGraphs {
public:
  CrownBatchGraphs() = default;
  CrownBatchGraphs(const CrownBatchGraphs&) = delete;
  CrownBatchGraphs& operator=(const CrownBatchGraphs&) = delete;
  ~CrownBatchGraphs() { reset(); }

  template<class Inference, class Bounds>
  void capture(cudaStream_t stream, const CrownBatchPhaseTimer& timer,
               const Inference& inference, const Bounds& bounds) {
    capture(stream, timer, inference, bounds,
            [stream](CrownBatchPhase, cudaGraph_t& graph, cudaGraphExec_t& executable, const auto& record) {
      check_batch_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      try {
        record();
        check_batch_cuda(cudaGetLastError());
      } catch (...) {
        cudaStreamEndCapture(stream, &graph);
        throw;
      }
      check_batch_cuda(cudaStreamEndCapture(stream, &graph));
      check_batch_cuda(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    });
  }

  template<class Inference, class Bounds, class Capture>
  void capture(cudaStream_t stream, const CrownBatchPhaseTimer& timer,
               const Inference& inference, const Bounds& bounds, const Capture& capture_phase) {
    reset();
    try {
      capture_one(CrownBatchPhase::inference, capture_phase, [&] {
        timer.record(stream, CrownBatchPhase::inference, inference);
      });
      capture_one(CrownBatchPhase::bounds, capture_phase, [&] {
        timer.record(stream, CrownBatchPhase::bounds, bounds);
      });
    } catch (...) {
      reset();
      throw;
    }
  }

  bool ready() const { return executables_[0] && executables_[1]; }
  size_t nodes() const { return nodes_; }

  void launch(CrownBatchPhase phase, cudaStream_t stream) const {
    check_batch_cuda(cudaGraphLaunch(executables_[static_cast<int>(phase)], stream));
  }

  void reset() noexcept {
    for (auto& executable : executables_) {
      if (executable) cudaGraphExecDestroy(executable);
      executable = nullptr;
    }
    nodes_ = 0;
  }

private:
  template<class Capture, class Record>
  void capture_one(CrownBatchPhase phase, const Capture& capture_phase, const Record& record) {
    cudaGraph_t graph = nullptr;
    try {
      capture_phase(phase, graph, executables_[static_cast<int>(phase)], record);
      size_t count = 0;
      check_batch_cuda(cudaGraphGetNodes(graph, nullptr, &count));
      nodes_ += count;
    } catch (...) {
      if (graph) cudaGraphDestroy(graph);
      throw;
    }
    cudaGraphDestroy(graph);
  }

  cudaGraphExec_t executables_[2]{};
  size_t nodes_ = 0;
};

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
  Plan plans_[2][2];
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
  void capture(bool full, CrownBatchPhase phase, cudaGraph_t& graph,
               cudaGraphExec_t& execution, const Record& record) {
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
    // Each phase keeps its descriptors and workspace alive until its graph is destroyed.
    plans_[full ? 0 : 1][static_cast<int>(phase)] = std::move(next);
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
    for (const auto& batch_plans : plans_)
      for (const auto& plan : batch_plans)
        for (const auto& op : plan) bytes += op->workspace_bytes;
    return bytes;
  }

  void clear() noexcept {
    for (auto& batch_plans : plans_)
      for (auto& plan : batch_plans) plan.clear();
    weights_.clear();
    if (handle_) cusparseDestroy(handle_);
    handle_ = nullptr;
    stream_ = nullptr;
    weight_bytes_ = 0;
  }
};

}  // namespace

#include <limits>
#include <vector>

// CUDA 이벤트를 이용한 GPU 추론·CROWN 구간 계측
#include <cuda_runtime.h>
#include <stdexcept>


namespace {

struct Batch2DParams {
  int count;
  float eps;
};

struct Batch2DLayer {
  int rows = 0;
  int cols = 0;
  ActivationType activation = ActivationType::Linear;
  float *weight = nullptr, *positive = nullptr, *negative = nullptr, *bias = nullptr;
  float *alpha_lower = nullptr, *beta_lower = nullptr;
  float *alpha_upper = nullptr, *beta_upper = nullptr;
};

// Feature-major vectors [features, capacity] turn inference into W * X.
__global__ void batch2d_input_box(const float *input, float *xl, float *xu,
                                size_t elements, int capacity, const Batch2DParams *params) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    if (i % capacity >= params->count) continue;
    xl[i] = input[i] - params->eps;
    xu[i] = input[i] + params->eps;
  }
}

// Forward affine matrices are [output features, capacity * input_dim].
// All samples form one large column dimension in this matrix product.
__global__ void batch2d_add_bias(float *lower, float *upper, const float *bias,
                                  size_t elements, int capacity, int count, ActivationType activation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    if (i % capacity >= count) continue;
    const float offset = bias[i / capacity];
    const float value = lower[i] + offset;
    lower[i] = activation == ActivationType::Relu ? relu(value) : value;
    if (upper) upper[i] += offset;
  }
}

__global__ void batch2d_forward_eval(const float *lower, const float *lower_c,
                                   const float *upper, const float *upper_c,
                                   const float *xl, const float *xu, float *out_lower,
                                   float *out_upper, int rows, int input_dim, int capacity,
                                   bool shared_weight, const Batch2DParams *params) {
  const int sample = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (sample >= params->count || row >= rows) return;
  const size_t vi = static_cast<size_t>(row) * capacity + sample;
  float lo = lower_c[shared_weight ? row : vi];
  float hi = upper_c[shared_weight ? row : vi];
  for (int j = 0; j < input_dim; ++j) {
    const size_t ai = shared_weight ? static_cast<size_t>(row) * input_dim + j
        : (static_cast<size_t>(row) * capacity + sample) * input_dim + j;
    const size_t xi = static_cast<size_t>(j) * capacity + sample;
    const float lv = lower[ai], uv = upper[ai];
    lo += pos(lv) * xl[xi] + neg(lv) * xu[xi];
    hi += pos(uv) * xu[xi] + neg(uv) * xl[xi];
  }
  out_lower[vi] = lo;
  out_upper[vi] = hi;
}

constexpr int batch2d_eval_tile = 32;

template<bool SampleMajor>
__global__ void batch2d_eval_tiled_ordered(const float *lower, const float *lower_c,
                                          const float *upper, const float *upper_c,
                                          const float *xl, const float *xu, float *out_lower,
                                          float *out_upper, int rows, int input_dim, int capacity,
                                          const Batch2DParams *params) {
  constexpr int tile = batch2d_eval_tile;
  // Pad the transposed coefficient tiles so neighboring lanes write to separate banks.
  __shared__ float tile_lower[tile][tile + 1], tile_upper[tile][tile + 1];
  const int thread = threadIdx.x;
  const int first_sample = blockIdx.x * tile;
  const int row = blockIdx.y;
  const int count = params->count;
  const int sample = first_sample + thread;
  const bool evaluates = thread < tile && sample < count;
  const size_t output_row = static_cast<size_t>(row) * capacity + sample;
  const size_t source_row = SampleMajor ? static_cast<size_t>(sample) * rows + row : output_row;
  float lo = evaluates ? lower_c[source_row] : 0.0f;
  float hi = evaluates ? upper_c[source_row] : 0.0f;
  for (int start = 0; start < input_dim; start += tile) {
    const int features = min(tile, input_dim - start);
    for (int index = thread; index < tile * tile; index += blockDim.x) {
      const int tile_sample = index / tile;
      const int feature = index % tile;
      const int load_sample = first_sample + tile_sample;
      if (load_sample < count && feature < features) {
        const size_t load_row = SampleMajor ? static_cast<size_t>(load_sample) * rows + row
                                           : static_cast<size_t>(row) * capacity + load_sample;
        const size_t i = load_row * input_dim + start + feature;
        tile_lower[feature][tile_sample] = lower[i];
        tile_upper[feature][tile_sample] = upper[i];
      }
    }
    __syncthreads();
    if (evaluates) {
      // A warp reads adjacent samples from the 2D input box and preserves each sample's sum order.
      for (int feature = 0; feature < features; ++feature) {
        const size_t xi = static_cast<size_t>(start + feature) * capacity + sample;
        const float lv = tile_lower[feature][thread], uv = tile_upper[feature][thread];
        lo += pos(lv) * xl[xi] + neg(lv) * xu[xi];
        hi += pos(uv) * xu[xi] + neg(uv) * xl[xi];
      }
    }
    __syncthreads();
  }
  if (evaluates) {
    out_lower[output_row] = lo;
    out_upper[output_row] = hi;
  }
}

__global__ void batch2d_relax(const float *lower, const float *upper, Batch2DLayer layer,
                            int capacity, const Batch2DParams *params) {
  const size_t elements = static_cast<size_t>(layer.rows) * capacity;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    if (i % capacity >= params->count) continue;
    const float l = lower[i], u = upper[i];
    float al, bl, au, bu;
    if (layer.activation == ActivationType::Linear || l >= 0.0f) {
      al = au = 1.0f; bl = bu = 0.0f;
    } else if (u <= 0.0f) {
      al = au = bl = bu = 0.0f;
    } else {
      const float slope = u / (u - l);
      al = fabsf(l) < fabsf(u) ? 1.0f : 0.0f;
      bl = 0.0f; au = slope; bu = -u * l / (u - l);
    }
    layer.alpha_lower[i] = al; layer.beta_lower[i] = bl;
    layer.alpha_upper[i] = au; layer.beta_upper[i] = bu;
  }
}

__global__ void batch2d_forward_update(const float *lower, const float *lower_c,
                                     const float *upper, const float *upper_c,
                                     float *out_lower, float *out_lower_c,
                                     float *out_upper, float *out_upper_c,
                                     Batch2DLayer layer, int input_dim, int capacity,
                                     bool shared_weight, const Batch2DParams *params) {
  const size_t vectors = static_cast<size_t>(layer.rows) * capacity;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < vectors * input_dim; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t vi = i / input_dim;
    const int sample = vi % capacity;
    if (sample >= params->count) continue;
    const int row = vi / capacity;
    const size_t ai = shared_weight ? static_cast<size_t>(row) * input_dim + i % input_dim : i;
    out_lower[i] = lower[ai] * layer.alpha_lower[vi];
    out_upper[i] = upper[ai] * layer.alpha_upper[vi];
  }
  for (size_t vi = blockIdx.x * blockDim.x + threadIdx.x;
       vi < vectors; vi += static_cast<size_t>(gridDim.x) * blockDim.x) {
    if (vi % capacity >= params->count) continue;
    const size_t ci = shared_weight ? vi / capacity : vi;
    out_lower_c[vi] = layer.alpha_lower[vi] * lower_c[ci] + layer.beta_lower[vi];
    out_upper_c[vi] = layer.alpha_upper[vi] * upper_c[ci] + layer.beta_upper[vi];
  }
}

// Backward matrices are [capacity * specification_rows, features].
// Stacking sample rows gives a large 2D product with the common weight matrix.
__global__ void batch2d_coeff(const float *lower, const float *upper,
                             float *out_lower, float *out_upper, Batch2DLayer layer,
                             int rows, int capacity, bool shared_weight,
                             const Batch2DParams *params) {
  const size_t elements = static_cast<size_t>(capacity) * rows * layer.rows;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t matrix_row = i / layer.rows;
    const int sample = matrix_row / rows, feature = i % layer.rows;
    if (sample >= params->count) continue;
    const size_t ai = shared_weight ? (matrix_row % rows) * layer.rows + feature : i;
    const size_t vi = static_cast<size_t>(feature) * capacity + sample;
    const float lv = lower[ai], uv = upper[ai];
    out_lower[i] = lv > 0.0f ? lv * layer.alpha_lower[vi] : lv * layer.alpha_upper[vi];
    out_upper[i] = uv > 0.0f ? uv * layer.alpha_upper[vi] : uv * layer.alpha_lower[vi];
  }
}

__global__ void batch2d_terms(Batch2DLayer layer, float *positive, float *negative,
                            int capacity, const Batch2DParams *params) {
  const size_t elements = static_cast<size_t>(layer.rows) * capacity;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    if (i % capacity >= params->count) continue;
    const float bias = layer.bias[i / capacity];
    positive[i] = layer.alpha_lower[i] * bias + layer.beta_lower[i];
    negative[i] = layer.alpha_upper[i] * bias + layer.beta_upper[i];
  }
}

__global__ void batch2d_backward_bias(const float *lower, const float *lower_p,
                                    const float *upper, const float *upper_p,
                                    const float *positive, const float *negative,
                                    float *out_lower, float *out_upper,
                                    int rows, int columns, int capacity, bool shared_weight,
                                    const Batch2DParams *params) {
  const size_t elements = static_cast<size_t>(capacity) * rows;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int sample = i / rows;
    if (sample >= params->count) continue;
    const size_t source_row = shared_weight ? i % rows : i;
    float lo = lower_p[source_row], hi = upper_p[source_row];
    for (int j = 0; j < columns; ++j) {
      const size_t ai = source_row * columns + j;
      const size_t ti = static_cast<size_t>(j) * capacity + sample;
      const float lv = lower[ai], uv = upper[ai];
      lo += lv > 0.0f ? lv * positive[ti] : lv * negative[ti];
      hi += uv > 0.0f ? uv * negative[ti] : uv * positive[ti];
    }
    out_lower[i] = lo;
    out_upper[i] = hi;
  }
}

__global__ void batch2d_backward_eval(const float *lower, const float *lower_p,
                                    const float *upper, const float *upper_p,
                                    const float *xl, const float *xu, float *out_lower,
                                    float *out_upper, int rows, int columns, int capacity,
                                    bool shared_weight, const Batch2DParams *params) {
  const size_t elements = static_cast<size_t>(capacity) * rows;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int sample = i / rows;
    if (sample >= params->count) continue;
    const size_t source_row = shared_weight ? i % rows : i;
    float lo = lower_p[source_row], hi = upper_p[source_row];
    for (int j = 0; j < columns; ++j) {
      const size_t ai = source_row * columns + j;
      const size_t xi = static_cast<size_t>(j) * capacity + sample;
      const float lv = lower[ai], uv = upper[ai];
      lo += pos(lv) * xl[xi] + neg(lv) * xu[xi];
      hi += pos(uv) * xu[xi] + neg(uv) * xl[xi];
    }
    const size_t oi = (i % rows) * capacity + sample;
    out_lower[oi] = lo;
    out_upper[oi] = hi;
  }
}

__global__ void batch2d_identity(float *lower, float *upper, float *lower_p, float *upper_p,
                               int rows, int capacity, const Batch2DParams *params) {
  const size_t vectors = static_cast<size_t>(capacity) * rows;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < vectors * rows; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    if (i / (static_cast<size_t>(rows) * rows) >= params->count) continue;
    lower[i] = upper[i] = (i / rows % rows == i % rows) ? 1.0f : 0.0f;
  }
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < vectors; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    if (i / rows >= params->count) continue;
    lower_p[i] = upper_p[i] = 0.0f;
  }
}

class CrownBatch2DLibrary {
public:
  CrownBatch2DLibrary() = default;
  CrownBatch2DLibrary(const CrownBatch2DLibrary&) = delete;
  CrownBatch2DLibrary& operator=(const CrownBatch2DLibrary&) = delete;
  ~CrownBatch2DLibrary() { cleanup(); }

  void init(const FullyConnectedNetwork& network, int batch_capacity, int method, bool measure_phases = false,
            bool tiled_eval = false) {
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
    int max_batch_dimension = network_input_dim(network);
    if (method == 1) max_batch_dimension = std::max(max_batch_dimension, network_output_dim(network));
    if (method == 2) {
      for (int l = 0; l < network.num_layers; ++l)
        max_batch_dimension = std::max(max_batch_dimension, network.layer_out_dim[l]);
    }
    require(batch_capacity <= std::numeric_limits<int>::max() / max_batch_dimension,
            "Batch capacity exceeds the 2D matrix dimension range.");
    cleanup();
    net_ = &network;
    capacity_ = batch_capacity;
    method_ = method;
    tiled_eval_ = tiled_eval;
    input_dim_ = network_input_dim(network);
    output_dim_ = network_output_dim(network);
    try {
      check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
      phase_timer_.init(measure_phases);
      sparse_.init(stream_, network.num_layers);
      check(cudaMalloc(reinterpret_cast<void**>(&params_), sizeof(Batch2DParams)));
      allocated_bytes_ += sizeof(Batch2DParams);
      for (int l = 0; l < network.num_layers; ++l) {
        auto& layer = layers_[l];
        layer.rows = network.W[l].rows;
        layer.cols = network.W[l].cols;
        layer.activation = network.act[l];
        max_dim_ = std::max(max_dim_, std::max(layer.rows, layer.cols));
        max_rows_ = std::max(max_rows_, layer.rows);
        const size_t elements = static_cast<size_t>(layer.rows) * layer.cols;
        layer.weight = allocate(elements);
        layer.bias = allocate(layer.rows);
        std::vector<float> weight(elements);
        for (int r = 0; r < layer.rows; ++r) {
          for (int c = 0; c < layer.cols; ++c) {
            const size_t i = static_cast<size_t>(r) * layer.cols + c;
            weight[i] = network.W[l].a[r][c];
          }
        }
        check(cudaMemcpy(layer.weight, weight.data(), elements * sizeof(float), cudaMemcpyHostToDevice));
        sparse_.upload(l, SparseWeight::full, layer.rows, layer.cols, weight);
        if (l > 0 && method_ != 2) {
          sparse_.upload(l, SparseWeight::positive, layer.rows, layer.cols, weight);
          sparse_.upload(l, SparseWeight::negative, layer.rows, layer.cols, weight);
        }
        if (method_ != 0) sparse_.upload(l, SparseWeight::transpose, layer.rows, layer.cols, weight);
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
      std::fill(host_input_, host_input_ + inputs, 0.0f);
      capture_graphs(capacity_, graphs_);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  // The network must stay alive and immutable between init() and cleanup().
  // Calls are synchronous. A count above capacity grows buffers and recaptures.
  void run_infer(const Vector *input, int count, Vector *y) {
    require(net_ != nullptr && graphs_.ready(), "Batch Graph has not been initialized.");
    inference_count_ = 0;
    require(count >= 0, "Invalid batch input count.");
    if (count == 0) return;
    require(input && y, "Null batch input or inference output.");
    for (int s = 0; s < count; ++s)
      require(input[s].n == input_dim_, "Batch input dimension mismatch.");
    if (count > capacity_) init(*net_, count, method_, phase_timer_.enabled(), tiled_eval_);
    const auto& execution = graphs_for_count(count);
    for (int j = 0; j < input_dim_; ++j)
      for (int s = 0; s < count; ++s)
        host_input_[static_cast<size_t>(j) * capacity_ + s] = input[s].v[j];
    check(cudaMemcpyAsync(&params_->count, &count, sizeof(count), cudaMemcpyHostToDevice, stream_));
    check(cudaMemcpyAsync(input_, host_input_, static_cast<size_t>(capacity_) * input_dim_ * sizeof(float),
                          cudaMemcpyHostToDevice, stream_));
    const size_t output_elements = static_cast<size_t>(capacity_) * output_dim_;
    const size_t output_bytes = output_elements * sizeof(float);
    execution.launch(CrownBatchPhase::inference, stream_);
    check(cudaMemcpyAsync(host_output_, output_, output_bytes, cudaMemcpyDeviceToHost, stream_));
    check(cudaStreamSynchronize(stream_));
    for (int s = 0; s < count; ++s) {
      y[s].n = output_dim_;
      for (int j = 0; j < output_dim_; ++j)
        y[s].v[j] = host_output_[static_cast<size_t>(j) * capacity_ + s];
    }
    inference_count_ = count;
  }

  // Reuse the last batch uploaded by run_infer.
  void run_bound(float eps, Vector *lower, Vector *upper) {
    require(inference_count_ > 0, "Run inference before bounds.");
    require(std::isfinite(eps) && eps >= 0.0f, "Invalid epsilon.");
    require(lower && upper, "Null batch bound output.");
    const int count = inference_count_;
    const auto& execution = graphs_for_count(count);

    // The same input can be evaluated at a new epsilon without uploading it again.
    if (eps != uploaded_eps_) {
      uploaded_eps_ = -1.0f;
      check(cudaMemcpyAsync(&params_->eps, &eps, sizeof(eps), cudaMemcpyHostToDevice, stream_));
    }
    const size_t output_elements = static_cast<size_t>(capacity_) * output_dim_;
    const size_t output_bytes = output_elements * sizeof(float);
    execution.launch(CrownBatchPhase::bounds, stream_);
    check(cudaMemcpyAsync(host_output_ + output_elements, output_ + output_elements,
                          2 * output_bytes, cudaMemcpyDeviceToHost, stream_));
    check(cudaStreamSynchronize(stream_));
    uploaded_eps_ = eps;
    for (int s = 0; s < count; ++s) {
      lower[s].n = upper[s].n = output_dim_;
      for (int j = 0; j < output_dim_; ++j) {
        const size_t i = static_cast<size_t>(j) * capacity_ + s;
        lower[s].v[j] = host_output_[output_elements + i];
        upper[s].v[j] = host_output_[2 * output_elements + i];
      }
    }
  }
  void run(const Vector *input, int count, float eps, Vector *y, Vector *lower, Vector *upper) {
    require(std::isfinite(eps) && eps >= 0.0f, "Invalid epsilon.");
    require(count <= 0 || (lower && upper), "Null batch bound output.");
    run_infer(input, count, y);
    if (count > 0) run_bound(eps, lower, upper);
  }


  int capacity() const { return capacity_; }
  CrownBatchGpuTimes gpu_times() const { return phase_timer_.elapsed(); }
  size_t allocated_bytes() const {
    return allocated_bytes_ + sparse_.allocated_bytes();
  }
  size_t graph_nodes() const { return graphs_.nodes(); }

  void cleanup() noexcept {
    if (stream_) cudaStreamSynchronize(stream_);
    graphs_.reset();
    tail_graphs_.reset();
    phase_timer_.reset();
    inference_count_ = 0;
    uploaded_eps_ = -1.0f;
    sparse_.clear();
    for (float *ptr : allocations_) cudaFree(ptr);
    if (params_) cudaFree(params_);
    if (host_input_) cudaFreeHost(host_input_);
    if (host_output_) cudaFreeHost(host_output_);
    if (stream_) cudaStreamDestroy(stream_);
    allocations_.clear();
    layers_ = {};
    net_ = nullptr; stream_ = nullptr;
    tail_count_ = 0;
    params_ = nullptr; host_input_ = host_output_ = nullptr;
    capacity_ = input_dim_ = output_dim_ = max_dim_ = max_rows_ = 0;
    allocated_bytes_ = 0;
  }

private:
  static void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
  }

  void capture_graphs(int count, CrownBatchGraphs& graphs) {
    graphs.capture(stream_, phase_timer_, [&] { record_inference(count); }, [&] { record_bounds(count); },
                    [&](CrownBatchPhase phase, cudaGraph_t& graph, cudaGraphExec_t& executable,
                        const auto& record) {
      sparse_.capture(count == capacity_, phase, graph, executable, record);
    });
  }

  const CrownBatchGraphs& graphs_for_count(int count) {
    if (count == capacity_) return graphs_;
    if (count != tail_count_) {
      tail_count_ = 0;
      capture_graphs(count, tail_graphs_);
      tail_count_ = count;
    }
    return tail_graphs_;
  }


  void forward_gemm_pair(int layer_index, const float *lower, const float *upper,
                         float *out_lower, float *out_upper, int columns, int stride) {
    const auto multiply = [&](SparseWeight weight, const float *input, float *output, float beta) {
      sparse_.multiply(layer_index, weight, columns, input, stride, 0,
                       output, stride, 0, 1, CUSPARSE_ORDER_ROW, beta);
    };
    multiply(SparseWeight::positive, lower, out_lower, 0.0f);
    multiply(SparseWeight::negative, upper, out_lower, 1.0f);
    multiply(SparseWeight::positive, upper, out_upper, 0.0f);
    multiply(SparseWeight::negative, lower, out_upper, 1.0f);
  }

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
  static dim3 matrix_grid(int columns, size_t rows) {
    return dim3(static_cast<unsigned>((static_cast<size_t>(columns) + 31) / 32),
                static_cast<unsigned>(std::min<size_t>((rows + 7) / 8, 65535)));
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
      const auto layer = layers_[l];
      float *destination = l == net_->num_layers - 1 ? output_ : inference_[l % 2];
      sparse_.multiply(l, SparseWeight::full, count, current, capacity_, 0,
                       destination, capacity_, 0, 1, CUSPARSE_ORDER_ROW, 0.0f);
      const size_t elements = static_cast<size_t>(layer.rows) * capacity_;
      batch2d_add_bias<<<blocks(elements), 256, 0, stream_>>>(
          destination, nullptr, layer.bias, elements, capacity_, count, layer.activation);
      current = destination;
    }
  }

  template<bool SampleMajor>
  void record_eval(const float *lower, const float *lower_c, const float *upper, const float *upper_c,
                   float *out_lower, float *out_upper, int rows, bool shared_weight) {
    if (tiled_eval_ && !shared_weight) {
      const dim3 grid((capacity_ - 1) / batch2d_eval_tile + 1, rows);
      batch2d_eval_tiled_ordered<SampleMajor><<<grid, 256, 0, stream_>>>(lower, lower_c, upper, upper_c, xl_, xu_,
          out_lower, out_upper, rows, input_dim_, capacity_, params_);
    } else if constexpr (SampleMajor) {
      const int grid = blocks(static_cast<size_t>(capacity_) * rows);
      batch2d_backward_eval<<<grid, 256, 0, stream_>>>(lower, lower_c, upper, upper_c, xl_, xu_,
          out_lower, out_upper, rows, input_dim_, capacity_, shared_weight, params_);
    } else {
      batch2d_forward_eval<<<matrix_grid(capacity_, rows), dim3(32, 8), 0, stream_>>>(
          lower, lower_c, upper, upper_c, xl_, xu_, out_lower, out_upper,
          rows, input_dim_, capacity_, shared_weight, params_);
    }
  }

  void record_forward(int count) {
    for (int l = 0; l < net_->num_layers; ++l) {
      const auto layer = layers_[l];
      const int columns = capacity_ * input_dim_;
      const bool first = l == 0;
      const float *pre_lower = first ? layer.weight : forward_lower_[1];
      const float *pre_upper = first ? layer.weight : forward_upper_[1];
      const float *pre_lower_c = first ? layer.bias : forward_lower_c_[1];
      const float *pre_upper_c = first ? layer.bias : forward_upper_c_[1];
      if (!first) {
        forward_gemm_pair(l, forward_lower_[0], forward_upper_[0],
                          forward_lower_[1], forward_upper_[1], count * input_dim_, columns);
        forward_gemm_pair(l, forward_lower_c_[0], forward_upper_c_[0],
                          forward_lower_c_[1], forward_upper_c_[1], count, capacity_);
        const size_t elements = static_cast<size_t>(layer.rows) * capacity_;
        batch2d_add_bias<<<blocks(elements), 256, 0, stream_>>>(
            forward_lower_c_[1], forward_upper_c_[1], layer.bias, elements, capacity_,
            count, ActivationType::Linear);
      }
      record_eval<false>(pre_lower, pre_lower_c, pre_upper, pre_upper_c,
                  pre_lower_, pre_upper_, layer.rows, first);
      batch2d_relax<<<blocks(static_cast<size_t>(capacity_) * layer.rows), 256, 0, stream_>>>(
          pre_lower_, pre_upper_, layer, capacity_, params_);
      batch2d_forward_update<<<blocks(static_cast<size_t>(capacity_) * layer.rows * input_dim_), 256, 0, stream_>>>(
          pre_lower, pre_lower_c, pre_upper, pre_upper_c,
          forward_lower_[0], forward_lower_c_[0], forward_upper_[0], forward_upper_c_[0],
          layer, input_dim_, capacity_, first, params_);
    }
    if (method_ == 0) {
      record_eval<false>(forward_lower_[0], forward_lower_c_[0], forward_upper_[0], forward_upper_c_[0],
                  final_lower(), final_upper(), output_dim_, false);
    }
  }

  void record_backward_step(const float *lower, const float *lower_p,
                            const float *upper, const float *upper_p,
                            int rows, int layer_index, int destination, bool shared_weight, int count) {
    const auto layer = layers_[layer_index];
    batch2d_coeff<<<blocks(static_cast<size_t>(capacity_) * rows * layer.rows), 256, 0, stream_>>>(
        lower, upper, coeff_lower_, coeff_upper_, layer, rows, capacity_, shared_weight, params_);
    // Reinterpret the row-major product C = coeff * W as column-major C^T = W^T * coeff^T.
    sparse_.multiply(layer_index, SparseWeight::transpose, count * rows, coeff_lower_, layer.rows, 0,
                     backward_lower_[destination], layer.cols, 0, 1, CUSPARSE_ORDER_COL, 0.0f);
    sparse_.multiply(layer_index, SparseWeight::transpose, count * rows, coeff_upper_, layer.rows, 0,
                     backward_upper_[destination], layer.cols, 0, 1, CUSPARSE_ORDER_COL, 0.0f);
    batch2d_terms<<<blocks(static_cast<size_t>(capacity_) * layer.rows), 256, 0, stream_>>>(
        layer, term_positive_, term_negative_, capacity_, params_);
    batch2d_backward_bias<<<blocks(static_cast<size_t>(capacity_) * rows), 256, 0, stream_>>>(
        lower, lower_p, upper, upper_p, term_positive_, term_negative_,
        backward_lower_p_[destination], backward_upper_p_[destination],
        rows, layer.rows, capacity_, shared_weight, params_);
  }

  void record_backward_only_relaxations(int count) {
    for (int k = 0; k < net_->num_layers; ++k) {
      const auto layer = layers_[k];
      const float *lower = layer.weight, *upper = layer.weight;
      const float *lower_p = layer.bias, *upper_p = layer.bias;
      int destination = 0;
      for (int r = k - 1; r >= 0; --r) {
        record_backward_step(lower, lower_p, upper, upper_p, layer.rows, r, destination, r == k - 1, count);
        lower = backward_lower_[destination]; upper = backward_upper_[destination];
        lower_p = backward_lower_p_[destination]; upper_p = backward_upper_p_[destination];
        destination = 1 - destination;
      }
      record_eval<true>(lower, lower_p, upper, upper_p,
                  pre_lower_, pre_upper_, layer.rows, k == 0);
      batch2d_relax<<<blocks(static_cast<size_t>(capacity_) * layer.rows), 256, 0, stream_>>>(
          pre_lower_, pre_upper_, layer, capacity_, params_);
    }
  }

  void record_bounds(int count) {
    batch2d_input_box<<<blocks(static_cast<size_t>(capacity_) * input_dim_), 256, 0, stream_>>>(
        input_, xl_, xu_, static_cast<size_t>(capacity_) * input_dim_, capacity_, params_);
    if (method_ == 2) record_backward_only_relaxations(count);
    else record_forward(count);
    if (method_ == 0) return;
    // Preserve the original final identity initialization and all backward layers.
    batch2d_identity<<<blocks(static_cast<size_t>(capacity_) * output_dim_ * output_dim_), 256, 0, stream_>>>(
        backward_lower_[0], backward_upper_[0], backward_lower_p_[0], backward_upper_p_[0],
        output_dim_, capacity_, params_);
    int current = 0;
    for (int l = net_->num_layers - 1; l >= 0; --l) {
      const int destination = 1 - current;
      record_backward_step(backward_lower_[current], backward_lower_p_[current],
                           backward_upper_[current], backward_upper_p_[current], output_dim_, l, destination, false, count);
      current = destination;
    }
    record_eval<true>(backward_lower_[current], backward_lower_p_[current], backward_upper_[current], backward_upper_p_[current],
                final_lower(), final_upper(), output_dim_, false);
  }

  float *final_lower() const { return output_ + static_cast<size_t>(capacity_) * output_dim_; }
  float *final_upper() const { return output_ + static_cast<size_t>(capacity_) * output_dim_ * 2; }

  const FullyConnectedNetwork *net_ = nullptr;
  int capacity_ = 0, method_ = 0, input_dim_ = 0, output_dim_ = 0, max_dim_ = 0, max_rows_ = 0;
  bool tiled_eval_ = false;
  size_t allocated_bytes_ = 0;
  cudaStream_t stream_ = nullptr;
  CrownBatchPhaseTimer phase_timer_;
  int inference_count_ = 0;
  float uploaded_eps_ = -1.0f;
  CrownBatchGraphs graphs_;
  CrownBatchGraphs tail_graphs_;
  int tail_count_ = 0;
  CrownSparseSpMM sparse_;
  Batch2DParams *params_ = nullptr;
  std::array<Batch2DLayer, MAX_LAYERS> layers_{};
  std::vector<float*> allocations_;
  float *host_input_ = nullptr, *host_output_ = nullptr;
  float *input_ = nullptr, *xl_ = nullptr, *xu_ = nullptr, *output_ = nullptr;
  float *inference_[2]{}, *pre_lower_ = nullptr, *pre_upper_ = nullptr;
  float *forward_lower_[2]{}, *forward_upper_[2]{}, *forward_lower_c_[2]{}, *forward_upper_c_[2]{};
  float *backward_lower_[2]{}, *backward_upper_[2]{}, *backward_lower_p_[2]{}, *backward_upper_p_[2]{};
  float *coeff_lower_ = nullptr, *coeff_upper_ = nullptr, *term_positive_ = nullptr, *term_negative_ = nullptr;
};

} // namespace
