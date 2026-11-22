// 실험 1-2의 2D 평탄화 + Tensor Core 구현이 정확하게 계산하는지 확인하는 검증용 테스트다.
// 검사 대상은 my_lirpa_batch_2d_tensorcore.cu의 행렬곱과 배치 실행 코드다.
//
// 1. 추론과 CROWN Forward/Backward에 쓰는 Tensor Core 행렬곱을 작은 예제로 검증한다.
//    CPU에서 입력에 같은 TF32 반올림을 적용해 기준값을 구하고, GPU 결과가 허용 오차 안에 드는지 확인한다.
// 2. 작은 테스트 신경망으로 CUDA Graph를 반복 실행하며 배치에 넣는 샘플 수를 바꾼다.
//    처음부터 17개 자리를 확보한 경우와 3개에서 17개로 버퍼를 늘린 경우를 비교해,
//    같은 입력의 추론값과 CROWN 하한·상한이 일치하는지 확인한다.
//
// 실제 모델과 데이터의 성능 측정 및 CSV 기록은 crown_test_batch_2d_tensorcore.cu가 담당한다.
#define main tensor_cli_main
#include "1-2_tensorcore/crown_test_batch_2d_tensorcore.cu"
#undef main
#include <cfloat>
#include <cstdint>

struct TestBuffers {
  std::vector<float*> allocations;
  ~TestBuffers() { for (float *p : allocations) cudaFree(p); }
  float *copy(const std::vector<float>& values) {
    float *p = nullptr;
    require(cudaMalloc(&p, values.size()*sizeof(float)) == cudaSuccess, "Test allocation failed");
    allocations.push_back(p);
    require(cudaMemcpy(p, values.data(), values.size()*sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "Test copy failed");
    return p;
  }
};

float tf32_reference(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  bits = (bits + 0x1000u) & 0xffffe000u;
  std::memcpy(&value, &bits, sizeof(bits));
  return value;
}

void check_value(float actual, double expected, double absolute_sum, int terms) {
  const double tolerance = 2e-6 + 2.0*terms*FLT_EPSILON*absolute_sum;
  require(std::isfinite(actual) && std::abs(actual-expected) <= tolerance, "WMMA product/reference mismatch");
}

void kernel_checks(int reduction_size) {
  TestBuffers buffers;
  const int rows = 19, capacity = 17, count = 5, stride = 3;
  const float sentinel = -777.0f;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> random(-0.3f, 0.3f);
  auto values = [&](size_t size) {
    std::vector<float> v(size);
    for (float& x : v) x = random(rng);
    return v;
  };
  auto weight = values(rows*reduction_size), bias = values(rows);
  std::vector<float> positive(weight.size()), negative(weight.size());
  for (size_t i=0; i<weight.size(); ++i) { positive[i]=pos(weight[i]); negative[i]=neg(weight[i]); }
  Batch2DLayer layer;
  layer.rows=rows; layer.cols=reduction_size;
  layer.weight=buffers.copy(weight); layer.bias=buffers.copy(bias);
  layer.positive=buffers.copy(positive); layer.negative=buffers.copy(negative);
  Batch2DParams *params=nullptr;
  require(cudaMalloc(&params,sizeof(Batch2DParams))==cudaSuccess,"Parameter allocation failed");
  const Batch2DParams host_params{count,0.0f};
  cudaMemcpy(params,&host_params,sizeof(host_params),cudaMemcpyHostToDevice);

  auto input=values(reduction_size*capacity);
  std::vector<float> output(rows*capacity,sentinel);
  float *d_input=buffers.copy(input), *d_output=buffers.copy(output);
  batch2d_tc_infer<<<dim3(2,1),32>>>(layer,d_input,d_output,capacity,params);
  require(cudaDeviceSynchronize()==cudaSuccess,"Inference kernel failed");
  cudaMemcpy(output.data(),d_output,output.size()*sizeof(float),cudaMemcpyDeviceToHost);
  for (int r=0; r<rows; ++r) for (int s=0; s<capacity; ++s) {
    if (s>=count) { require(output[r*capacity+s]==sentinel,"Inactive inference output changed"); continue; }
    double sum=bias[r], magnitude=std::abs(bias[r]);
    for (int k=0; k<reduction_size; ++k) {
      const double product=static_cast<double>(tf32_reference(weight[r*reduction_size+k]))*tf32_reference(input[k*capacity+s]);
      sum+=product; magnitude+=std::abs(product);
    }
    check_value(output[r*capacity+s],sum,magnitude,reduction_size+1);
  }
  for (bool constants : {false,true}) {
    const int columns=capacity*(constants ? 1 : stride);
    auto lower=values(reduction_size*columns), upper=values(reduction_size*columns);
    std::vector<float> lo(rows*columns,sentinel), hi(lo);
    float *dl=buffers.copy(lower), *du=buffers.copy(upper);
    float *dlo=buffers.copy(lo), *dhi=buffers.copy(hi);
    batch2d_tc_forward_pair<<<dim3((columns+15)/16,1),32>>>(layer,dl,du,dlo,dhi,columns,constants ? 1 : stride,constants,params);
    require(cudaDeviceSynchronize()==cudaSuccess,"Forward kernel failed");
    cudaMemcpy(lo.data(),dlo,lo.size()*sizeof(float),cudaMemcpyDeviceToHost);
    cudaMemcpy(hi.data(),dhi,hi.size()*sizeof(float),cudaMemcpyDeviceToHost);
    for (int r=0; r<rows; ++r) for (int c=0; c<columns; ++c) {
      if (c/(constants ? 1 : stride)>=count) {
        require(lo[r*columns+c]==sentinel && hi[r*columns+c]==sentinel,"Inactive forward output changed"); continue;
      }
      double sl=constants ? bias[r] : 0, su=sl, magnitude=std::abs(sl);
      for (int k=0; k<reduction_size; ++k) {
        const double wp=tf32_reference(positive[r*reduction_size+k]), wn=tf32_reference(negative[r*reduction_size+k]);
        const double l=tf32_reference(lower[k*columns+c]), u=tf32_reference(upper[k*columns+c]);
        sl+=wp*l+wn*u; su+=wp*u+wn*l;
        magnitude+=std::abs(wp*l)+std::abs(wn*u)+std::abs(wp*u)+std::abs(wn*l);
      }
      check_value(lo[r*columns+c],sl,magnitude,2*reduction_size+1);
      check_value(hi[r*columns+c],su,magnitude,2*reduction_size+1);
    }
  }
  const int columns=21;
  layer.rows=reduction_size; layer.cols=columns;
  auto rhs=values(reduction_size*columns);
  layer.weight=buffers.copy(rhs);
  auto lower=values(capacity*rows*reduction_size), upper=values(capacity*rows*reduction_size);
  std::vector<float> lo(capacity*rows*columns,sentinel), hi(lo);
  float *dl=buffers.copy(lower), *du=buffers.copy(upper), *dlo=buffers.copy(lo), *dhi=buffers.copy(hi);
  batch2d_tc_backward_pair<<<dim3(2,1),32>>>(dl,du,dlo,dhi,layer,rows,params);
  require(cudaDeviceSynchronize()==cudaSuccess,"Backward kernel failed");
  cudaMemcpy(lo.data(),dlo,lo.size()*sizeof(float),cudaMemcpyDeviceToHost);
  cudaMemcpy(hi.data(),dhi,hi.size()*sizeof(float),cudaMemcpyDeviceToHost);
  for (int r=0; r<capacity*rows; ++r) for (int c=0; c<columns; ++c) {
    if (r>=count*rows) { require(lo[r*columns+c]==sentinel && hi[r*columns+c]==sentinel,"Inactive backward output changed"); continue; }
    double sl=0,su=0,magnitude=0;
    for (int k=0; k<reduction_size; ++k) {
      const double w=tf32_reference(rhs[k*columns+c]);
      const double l=tf32_reference(lower[r*reduction_size+k]), u=tf32_reference(upper[r*reduction_size+k]);
      sl+=l*w; su+=u*w; magnitude+=std::abs(l*w)+std::abs(u*w);
    }
    check_value(lo[r*columns+c],sl,magnitude,reduction_size);
    check_value(hi[r*columns+c],su,magnitude,reduction_size);
  }
  cudaFree(params);
  std::cout << "Independent TF32 product checks passed, K=" << reduction_size << std::endl;
}

void graph_checks() {
  for (int depth : {1,4}) for (ActivationType last : {ActivationType::Linear,ActivationType::Relu}) {
    auto net=std::make_unique<FullyConnectedNetwork>();
    net->num_layers=depth;
    const int dimensions[]={7,11,5,9,16};
    for (int l=0;l<depth;++l) {
      const int cols=l==0 ? 7 : net->layer_out_dim[l-1];
      const int rows=l==depth-1 ? 16 : dimensions[l+1];
      net->layer_in_dim[l]=net->W[l].cols=cols;
      net->layer_out_dim[l]=net->W[l].rows=net->b[l].n=rows;
      net->act[l]=l==depth-1 ? last : (l==1 ? ActivationType::Linear : ActivationType::Relu);
      for (int r=0;r<rows;++r) {
        net->b[l].v[r]=(r%5-2)*0.03f;
        for(int c=0;c<cols;++c) net->W[l].a[r][c]=((r*7+c*3+l)%13-6)*0.04f;
      }
    }
    std::vector<Vector> input(17),y(17),lo(17),hi(17),ry(17),rl(17),ru(17);
    for(int s=0;s<17;++s) { input[s].n=7; for(int j=0;j<7;++j) input[s].v[j]=((s*3+j)%17-8)*0.05f; }
    for(int method=0;method<3;++method) {
      CrownBatch2DTensorCore fixed,growing;
      fixed.init(*net,17,method); growing.init(*net,3,method);
      for(int count : {3,1,0,17,2,17}) for(float eps : {0.0f,1e-4f,1.0f}) {
        fixed.run(input.data(),count,eps,ry.data(),rl.data(),ru.data());
        growing.run(input.data(),count,eps,y.data(),lo.data(),hi.data());
        for(int s=0;s<count;++s) {
          require(!std::memcmp(y[s].v,ry[s].v,16*sizeof(float)) &&
                  !std::memcmp(lo[s].v,rl[s].v,16*sizeof(float)) &&
                  !std::memcmp(hi[s].v,ru[s].v,16*sizeof(float)),"Capacity/replay output mismatch");
          for(const Vector *v : {&y[s],&lo[s],&hi[s]})
            for(int j=0;j<16;++j) require(std::isfinite(v->v[j]),"Non-finite edge output");
        }
      }
      require(growing.capacity()==17,"Capacity growth failed");
      growing.cleanup(); growing.cleanup();
      growing.init(*net,1,method);
      growing.run(input.data(),1,1e-4f,y.data(),lo.data(),hi.data());
    }
    std::cout << "Graph replay/growth passed: depth=" << depth << ", last=" << (last==ActivationType::Linear ? "Linear" : "ReLU") << std::endl;
  }
}

int main() {
  try {
    kernel_checks(13); kernel_checks(491); graph_checks();
    return 0;
  } catch(const std::exception& e) { std::cerr << e.what() << std::endl; return 1; }
}
