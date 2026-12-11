#include "my_lirpa_batch_3d_cublas.cu"

#include<iostream>
#include<cuda_runtime.h>
#include<vector>
#include<algorithm>
#include<numeric>
#include<chrono>
#include<ctime>
#include<cstdlib>

// 벤치마크 시간 및 판정 결과 CSV 기록
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <io.h>
#include <share.h>
#include <sys/locking.h>
#else
#include <sys/file.h>
#include <unistd.h>
#endif

// A standalone copy writes beside its executable. A binary in the shared
// testing directory writes to its experiment subdirectory.
static std::filesystem::path experiment_output_dir(const char *program) {
  namespace fs = std::filesystem;
  fs::path executable = program;
#ifdef _WIN32
  std::wstring module(32768, L'\0');
  const auto length = GetModuleFileNameW(nullptr, module.data(), static_cast<DWORD>(module.size()));
  if (length > 0 && length < module.size()) {
    module.resize(length);
    executable = module;
  }
#elif defined(__linux__)
  std::error_code error;
  const auto module = fs::read_symlink("/proc/self/exe", error);
  if (!error) executable = module;
#endif
  const auto executable_dir = fs::absolute(executable).parent_path();
  const fs::path source_file = __FILE__;
  if (fs::is_regular_file(executable_dir / source_file.filename())) return executable_dir;
  const auto experiment_dir = executable_dir / "batch_3d" / "2-3_cublas";
  if (fs::is_directory(experiment_dir)) return experiment_dir;
  if (source_file.is_absolute() && fs::is_regular_file(source_file)) return source_file.parent_path();
  return executable_dir;
}

struct CrownBatchPhaseTotals {
  double infer_gpu_us = 0;
  double crown_gpu_us = 0;
  double certify_cpu_us = 0;
};

struct CrownBatchTiming {
  int samples;
  size_t epsilon_count;
  size_t cases;
  size_t batches;
  double elapsed_us;
  double p50_us;
  double p95_us;
  double p99_us;
  CrownBatchPhaseTotals phases;
};

class CrownBatchCsv {
public:
  CrownBatchCsv(const std::filesystem::path& output_dir, const char *variant, int method,
                int batch_size, bool experimental = false)
      : output_dir_(output_dir), variant_(variant), method_(method), batch_size_(batch_size),
        experimental_(experimental) {
    std::filesystem::create_directories(output_dir_ / "timing");
    std::filesystem::create_directories(output_dir_ / "results");
    rows_.imbue(std::locale::classic());
    rows_ << "method,eps,T,F,ratio";
    if (experimental_) rows_ << ",FP32_T";
    rows_ << '\n';
  }

  void add_result(float epsilon, int passed, int samples, int fp32_passed = -1) {
    rows_ << variant_ << ',' << std::scientific << std::setprecision(9) << epsilon << ','
          << passed << ',' << samples - passed << ',' << std::fixed << std::setprecision(9)
          << static_cast<double>(passed) / samples;
    if (experimental_) {
      rows_ << ',';
      if (fp32_passed >= 0) rows_ << fp32_passed;
    }
    rows_ << '\n';
  }

  void save(const CrownBatchTiming& timing) const {
    const auto now = std::chrono::system_clock::now();
    auto run_id = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    const char *methods[] = {"forward", "backward", "backward_only"};
    const std::string prefix = variant_ + "_" + methods[method_] + "_b" + std::to_string(batch_size_) + "_";
    const auto timing_path = output_dir_ / "timing" / ("timing_log_" + variant_ + ".csv");
    TimingLog timing_log(timing_path);
    auto result_relative = std::filesystem::path("results") / (prefix + std::to_string(run_id) + ".csv");
    while (std::filesystem::exists(output_dir_ / result_relative)) {
      result_relative = std::filesystem::path("results") / (prefix + std::to_string(++run_id) + ".csv");
    }
    const auto results_path = output_dir_ / result_relative;

    std::ostringstream summary;
    summary.imbue(std::locale::classic());
    const auto& phases = timing.phases;
    const double other_us = timing.elapsed_us - phases.infer_gpu_us - phases.crown_gpu_us - phases.certify_cpu_us;
    const double percent_per_us = 100.0 / timing.elapsed_us;
    summary << run_id << ',' << variant_ << ',' << methods[method_] << ',' << batch_size_ << ','
            << timing.samples << ',' << timing.epsilon_count << ',' << timing.cases << ',' << timing.batches
            << ',' << std::fixed << std::setprecision(6) << timing.elapsed_us / 1e6
            << ',' << timing.cases * 1e6 / timing.elapsed_us << ',' << timing.elapsed_us / timing.cases
            << ',' << timing.elapsed_us / timing.batches << ',' << timing.p50_us
            << ',' << timing.p95_us << ',' << timing.p99_us
            << ',' << result_relative.generic_string()
            << ',' << phases.infer_gpu_us / 1e6 << ',' << phases.crown_gpu_us / 1e6
            << ',' << phases.certify_cpu_us / 1e6 << ',' << other_us / 1e6
            << ',' << phases.infer_gpu_us * percent_per_us << ',' << phases.crown_gpu_us * percent_per_us
            << ',' << phases.certify_cpu_us * percent_per_us << ',' << other_us * percent_per_us
            << ',' << timing.elapsed_us / timing.samples << '\n';
    write(results_path, rows_.str());
    std::cout << "Results saved to " << results_path.string() << '\n';
    timing_log.append(summary.str());
    std::cout << "Timing appended to " << timing_path.string() << '\n';
  }

private:
  class TimingLog {
  public:
    explicit TimingLog(const std::filesystem::path& path) : path_(path), lock_(nullptr, &std::fclose) {
      // Keep the lock on a separate file so it also guards atomic CSV replacement.
      const auto lock_dir = path_.parent_path() / ".locks";
      std::filesystem::create_directories(lock_dir);
      auto lock_path = lock_dir / path_.stem();
      lock_path += ".lock";
      lock_.reset(open(lock_path));
      if (!lock_) fail("open lock for");
#ifdef _WIN32
      if (seek(lock_.get(), 0, SEEK_SET) != 0 ||
          _locking(_fileno(lock_.get()), _LK_LOCK, 1) != 0) fail("lock");
#else
      if (flock(fileno(lock_.get()), LOCK_EX) != 0) fail("lock");
#endif
    }

    ~TimingLog() {
#ifdef _WIN32
      if (seek(lock_.get(), 0, SEEK_SET) == 0) _locking(_fileno(lock_.get()), _LK_UNLCK, 1);
#endif
    }

    void append(const std::string& row) {
      File file(open(path_), &std::fclose);
      if (!file || std::setvbuf(file.get(), nullptr, _IONBF, 0) != 0) fail("open");
      if (seek(file.get(), 0, SEEK_END) != 0) fail("seek");
#ifdef _WIN32
      const auto size = _ftelli64(file.get());
#else
      const auto size = ftello(file.get());
#endif
      if (size < 0) fail("read size");
      const std::string header = std::string(legacy_header_) + ',' + added_columns_;
      std::string contents;
      if (size == 0) {
        contents = header + '\n' + row;
      } else {
        if (seek(file.get(), 0, SEEK_SET) != 0) fail("seek");
        char first_line[sizeof(legacy_header_) + sizeof(added_columns_) + 8]{};
        if (!std::fgets(first_line, sizeof(first_line), file.get())) fail("read header of");
        std::string existing_header(first_line);
        if (existing_header.compare(0, 3, "\xef\xbb\xbf") == 0) existing_header.erase(0, 3);
        const auto newline = existing_header.find_first_of("\r\n");
        if (newline != std::string::npos) existing_header.erase(newline);
        if (existing_header == legacy_header_) {
          file.reset();
          upgrade_and_append(header, row);
          return;
        }
        if (existing_header != header) fail("append to unrecognized timing CSV");
        if (seek(file.get(), -1, SEEK_END) != 0) fail("seek");
        const int last = std::fgetc(file.get());
        if (last == EOF || seek(file.get(), 0, SEEK_END) != 0) fail("seek");
        if (last != '\n') contents = "\n";
        contents += row;
      }
      if (std::fwrite(contents.data(), 1, contents.size(), file.get()) == contents.size()) return;

      // A failed write may have left part of a CSV row at the end.
#ifdef _WIN32
      if (_chsize_s(_fileno(file.get()), size) != 0) fail("restore after an incomplete append to");
#else
      if (ftruncate(fileno(file.get()), size) != 0) fail("restore after an incomplete append to");
#endif
      fail("append to");
    }

  private:
    using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;

    void upgrade_and_append(const std::string& header, const std::string& row) const {
      auto temporary = path_;
      temporary += ".schema.tmp";
      const std::string_view added(added_columns_);
      const std::string empty_fields(std::count(added.begin(), added.end(), ',') + 1, ',');
      try {
        std::ifstream old(path_, std::ios::binary);
        std::ofstream updated(temporary, std::ios::binary | std::ios::trunc);
        std::string line;
        if (!std::getline(old, line)) fail("read header of");
        updated << header << '\n';
        while (std::getline(old, line)) {
          if (!line.empty() && line.back() == '\r') line.pop_back();
          if (!line.empty()) updated << line << empty_fields << '\n';
        }
        updated << row;
        updated.close();
        if (!old.eof() || !updated) fail("upgrade");
        old.close();
        std::filesystem::rename(temporary, path_);
      } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
      }
    }

    static int seek(std::FILE *file, int64_t offset, int origin) {
#ifdef _WIN32
      return _fseeki64(file, offset, origin);
#else
      return fseeko(file, offset, origin);
#endif
    }

    static std::FILE *open(const std::filesystem::path& path) {
#ifdef _WIN32
      return _wfsopen(path.c_str(), L"a+b", _SH_DENYNO);
#else
      return std::fopen(path.c_str(), "a+b");
#endif
    }

    [[noreturn]] void fail(const char *action) const {
      throw std::runtime_error(std::string("Could not ") + action + " " + path_.string());
    }

    static constexpr char legacy_header_[] =
        "run_id,variant,method,batch_size,samples,eps_count,cases,batches,total_s,"
        "throughput_eval_s,amortized_us_per_case,mean_batch_us,p50_batch_us,p95_batch_us,p99_batch_us,result_csv";
    static constexpr char added_columns_[] =
        "infer_gpu_s,crown_gpu_s,certify_cpu_s,other_s,infer_pct,crown_pct,certify_pct,other_pct,mean_sample_us";
    std::filesystem::path path_;
    File lock_;
  };

  static void write(const std::filesystem::path& path, const std::string& contents) {
    std::ofstream out(path);
    out << contents;
    out.close();
    if (!out) throw std::runtime_error("Could not write " + path.string());
  }

  std::filesystem::path output_dir_;
  std::string variant_;
  int method_;
  int batch_size_;
  bool experimental_;
  std::ostringstream rows_;
};

#include<fstream>
#include <nvtx3/nvToolsExt.h>

const char* MODEL_PATH = "C:/Users/user/Desktop/cuda/crown_sparse/Custom/Baseline mMIMO FC H hard short 80 HTHNN_LAY2_491 RELU 20241018 PRUNED 0.93_NO_SIGMOID_custom.bin";

// jnunnv_v1_0/CustomToLirpa.py 참조
// 모델.bin 의 구조
// 매직(4바이트)버전(4)가중치 레이어 개수(4) 레이어별 노드 수(4 * (m+1))
// 각 가중치 레이어의 가중치값 (n_out * n_in * 8바이트) / 편향값(n_out * 8바이트)
FullyConnectedNetwork* load_custom_network(const char* filepath){
    // 스택(Stack) 메모리 한계(1MB) 초과를 막기 위해 힙(Heap) 영역에 동적 할당
    FullyConnectedNetwork* net = new FullyConnectedNetwork();

    // 파일 오픈
    std::ifstream file(filepath, std::ios::in | std::ios::binary);
    if(!file.is_open()){
        std::cerr << "Error opening file: " << filepath << std::endl;
        return net;
    }
    
    // NNCB Magic Number 읽기
    char magic[4];
    file.read(magic, 4);
    if (std::string(magic, 4) != "NNCB") {
        std::cerr << "유효한 커스텀 바이너리가 아닙니다. (magic 불일치)" << std::endl;
        return net;
    }

    // 버전 읽기
    int version;
    file.read((char*)&version, sizeof(int));

    // 레이어 개수 읽기
    int m;
    file.read((char*)&m, sizeof(int));
    std::cout << "Magic: " << std::string(magic, 4) << ", Version: " << version << std::endl;
    std::cout << "Number of Weight Layers (m): " << m << std::endl;
    // 가중치 레이어 수가 m 개 이므로 총 레이어 수는 m+1 개
    
    net->num_layers = m; // 신경망 구조체에 총 레이어 수 저장

    // 레이어별 노드 수 읽기 (sizes)
    // sizes는 (m + 1) 개의 정수(int) 배열
    // 예: 입력층 노드 수, 은닉층1 노드 수, ..., 출력층 노드 수
    std::vector<int> sizes(m + 1);
    // sizes.data() : 벡터가 가진 첫번째 데이터 주소 반환 , 배열처럼 쓰이므로
    // 벡터에는 4(바이트) / 4 / 4 / 4 /.... 이런식으로 각각 들어감 (4자리씩 m+1 개 읽으니까)
    file.read((char*)sizes.data(), sizeof(int) * (m + 1));

    std::cout << "Number of each Layer Nodes (sizes): ";
    for(int i = 0; i < m + 1; ++i) {
        std::cout << sizes[i] << (i == m ? "" : ", ");
    }
    std::cout << std::endl;

    // 가중치(W)와 편향(b) 읽기
    for (int i = 0; i < m; ++i) {
        // 특정 레이어의 입력 노드 수
        int n_in = sizes[i];
        // 특정 레이어의 출력 노드 수
        int n_out = sizes[i + 1];

        // 신경망 구조체에 in, out 차원 저장
        net->layer_in_dim[i] = n_in;
        net->layer_out_dim[i] = n_out;

        // 가중치의 개수는 (n_in x n_out) = (n_out x n_in)
        int w_elements = n_out * n_in;

        // 편향의 개수는 n_out
        int b_elements = n_out;

        // .bin 파일은 float64(double) 형식으로 저장됨 -> double로 읽고 float으로 변환
        std::vector<double> temp_W(w_elements);
        std::vector<double> temp_b(b_elements);

        file.read((char*)temp_W.data(), sizeof(double) * w_elements);
        file.read((char*)temp_b.data(), sizeof(double) * b_elements);

        std::cout << "- Layer " << i << " Weight read: " << n_out << " x " << n_in << std::endl;
        std::cout << "- Layer " << i << " Bias read: " << n_out << std::endl;
        
        // 가중치는 행렬
        net->W[i].rows = n_out;
        net->W[i].cols = n_in;
        // double -> float 변환하여 저장 (FP32 전환의 핵심)
        for (int r = 0; r < n_out; ++r) {
            for (int c = 0; c < n_in; ++c) {
                net->W[i].a[r][c] = static_cast<float>(temp_W[r * n_in + c]);
            }
        }

        // 편향은 벡터
        net->b[i].n = n_out;
        for (int r = 0; r < n_out; ++r) {
            net->b[i].v[r] = static_cast<float>(temp_b[r]);
        }

        // 2. 활성화 함수 설정 (CustomToLirpa.py 규칙 적용)
        if (i < m - 1) {
            net->act[i] = ActivationType::Relu;
            std::cout << "  -> Activation: ReLU" << std::endl;
        } else {
            net->act[i] = ActivationType::Linear;
            std::cout << "  -> Activation: Linear" << std::endl;
        }
    }

    return net;
}

// 전체 데이터셋 로더: (N x input_dim) float64 이진 파일을 한번에 로드
// 변환 방법 (convert_to_bin.py): X.astype("<f8").tofile("test_data_all.bin")
std::vector<Vector> load_all_data(const char* filepath, int input_dim, int& N_out) {
    std::ifstream file(filepath, std::ios::in | std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error opening data file: " << filepath << std::endl;
        N_out = 0; return {};
    }
    // 파일 크기로 총 샘플 수 자동 계산
    file.seekg(0, std::ios::end);
    long long file_size = file.tellg();
    file.seekg(0, std::ios::beg);
    int N = static_cast<int>(file_size / (sizeof(double) * input_dim));
    N_out = N;
    std::cout << "Data file size: " << file_size << " bytes" << std::endl;
    std::cout << "Detected N = " << N << " samples (dim=" << input_dim << ")" << std::endl;
    std::vector<Vector> dataset(N);
    std::vector<double> temp(input_dim);
    for (int i = 0; i < N; ++i) {
        file.read((char*)temp.data(), sizeof(double) * input_dim);
        dataset[i].n = input_dim;
        for (int d = 0; d < input_dim; ++d)
            dataset[i].v[d] = static_cast<float>(temp[d]);
    }
    file.close();
    return dataset;
}

// Top-k 강건성 인증 판정
// sparse.py certify_topk_selection 함수 기반 구현 (max_diff CROWN과 매치되는 신경망 선택 안테나의 개수가 k-max_diff개 이상이면 봐줌(true))
// 신경망 추론 값 : 신경망이 추론하고 선택한 상위 8개의 안테나
// CROWN : 입력값에 대해 eps 만큼의 노이즈를 주었을 때 해당 신경망에서 나올 수 있는 출력값의 범위가 수학적으로 증명되어 있음 
// (즉 lower bound 정렬로 8개 선택 가능시 해당 입력값 +- eps 내에서 수학적으로 상위 8개의 안테나가 항상 유지 된다는 소리)
// CROWN 에서 노드 8개를 선택 가능한 경우(4번 과정), 신경망이 추론해 정렬한 결과와 CROWN lower bound의 인덱스가 매치하면 신경망이 같은 안테나를 선택했으므로
// 실제 환경에서 해당 신경망의 입력에 noise가 추가되었을 때, 정답 8개 (== CROWN이 내놓은 상위 8개와 동일하다, 실험 때 lower bound 정렬이 noise 추가 안된 추론값의 정렬과 같으므로) 
bool certify_topk(const Vector& y0, const Vector& lb, const Vector& ub, int k = 8, int max_diff = 0) {
    // out_dim은 신경망의 출력 노드 수 , 출력 노드 수 유효성 검사
    const int out_dim = y0.n;
    if (out_dim <= 0 || out_dim > MAX_DIM) return false;

    // 1. clean_topk: y0 오름차순 정렬, 뒤 k개 = top-k
    // 기존 y_order는 vector를 기반으로 하여 heap 할당을 했음 (즉 동적 할당에서 생기는 jitter 문제가 있었다.)
    // 스택으로 16개의 출력을 보관하는 배열을 만들어서 topk 검증 시간에서 jitter 문제 해결
    int y_order[MAX_DIM];
    std::iota(y_order, y_order + out_dim, 0); // 0 ~ 15 까지 연속된 숫자를 채워줌 (index 반환용)
    std::sort(y_order, y_order + out_dim,
              [&](int a, int b){ return y0.v[a] < y0.v[b]; }); // 0~ 15번 노드의 추론 값, 인덱스가 매치 된 상황에서 오름차순 정렬

    // 2. order_lb: lb 내림차순 정렬
    int order_lb[MAX_DIM];
    std::iota(order_lb, order_lb + out_dim, 0); // 0 ~ 15 까지 연속된 숫자를 채워줌 (index 반환용)
    std::sort(order_lb, order_lb + out_dim,
              [&](int a, int b){ return lb.v[a] > lb.v[b]; }); // 0~ 15번 노드의 CROWN 하한값, 인덱스가 매치 된 상황에서 내림차순 정렬

    // 3. sorted_ub: ub 내림차순 정렬
    float sorted_ub[MAX_DIM];
    for (int i = 0; i < out_dim; ++i) sorted_ub[i] = ub.v[i];
    std::sort(sorted_ub, sorted_ub + out_dim, std::greater<float>()); // 0~ 15번 노드의 CROWN 상한값, 인덱스가 매치 된 상황에서 내림차순 정렬

    // 4. gap_ok: lb[order_lb[k-1]] > sorted_ub[k]
    if (lb.v[order_lb[k - 1]] <= sorted_ub[k]) return false;

    // 5. guaranteed_topk (order_lb 앞 k개) 와 clean_topk 교집합 == k
    int match = 0;
    for (int i = 0; i < k; ++i)    // 0 ~ 7
        for (int j = out_dim - k; j < out_dim; ++j)   // 16 - 8 = 8 , 8 ~ 15
            if (order_lb[i] == y_order[j]) { ++match; break; } // 가장 높은 lower bound 인덱스 8개랑 , 상위 8개의 추론값인 y0 인덱스가 몇개 포함되는지 구함

    return (match >= k - max_diff); // 8개 다 일치하면 해당 입력에 대해서는 강건성이 보장되었단 소리(epsilon으로 인한 CROWN 결과와 출력 값의 상위 8개 선택이 일치) true
}
// 즉 eps 를 바꿔가며 T/F 비율을 구해서 해당 신경망이 어디 eps까지 버틸 수 있는지 비율을 구하는 것임 (비율을 보고 관리자가 판단)


#include <memory>

#define CROWN_BATCH3D_PROGRAM "crown_test_batch_3d_cublas"
constexpr const char* batch_variant = "batch_3d_cublas_fp32";
constexpr const char* batch_description = "Experiment 2-3, 3D cuBLAS batched GEMM FP32 (pedantic)";

int main(int argc, char **argv) {
  try {
    int method = 0, batch_size = 1024, sample_limit = 4096;
    bool verify = false, one_epsilon = false;
    float epsilon = 1e-4f;
    Batch3DEvalKernel eval_kernel = Batch3DEvalKernel::Baseline;
    const char *variant = batch_variant;
    std::string model_path = MODEL_PATH;
    std::string data_path = "test_data_all.bin";
    for (int a = 1; a < argc; ++a) {
      const std::string option = argv[a];
      if (option == "--help") {
        std::cout << "Usage: " CROWN_BATCH3D_PROGRAM " [--method 0|1|2] [--batch-size N]\n"
                     "  [--samples N (0=all)] [--model PATH] [--data PATH]\n"
                     "  [--epsilon E (default: all 23 epsilons)] [--verify]\n"
                     "  [--eval-kernel baseline|warp|warp-shared|tiled-ordered (default: baseline)]\n"
                     "--verify reports numerical differences and top-k changes against the B=1 FP32 Graph.\n";
        return 0;
      }
      if (option == "--verify") { verify = true; continue; }
      require(a + 1 < argc, "Missing option value: " + option);
      const std::string value = argv[++a];
      size_t parsed = 0;
      if (option == "--method") method = std::stoi(value, &parsed);
      else if (option == "--batch-size") batch_size = std::stoi(value, &parsed);
      else if (option == "--samples") sample_limit = std::stoi(value, &parsed);
      else if (option == "--epsilon") { epsilon = std::stof(value, &parsed); one_epsilon = true; }
      else if (option == "--model") { model_path = value; parsed = value.size(); }
      else if (option == "--data") { data_path = value; parsed = value.size(); }
      else if (option == "--eval-kernel") {
        if (value == "baseline") {
          eval_kernel = Batch3DEvalKernel::Baseline;
          variant = batch_variant;
        } else if (value == "warp") {
          eval_kernel = Batch3DEvalKernel::Warp;
          variant = "batch_3d_cublas_fp32_eval_warp";
        } else if (value == "warp-shared") {
          eval_kernel = Batch3DEvalKernel::WarpShared;
          variant = "batch_3d_cublas_fp32_eval_warp_shared";
        } else if (value == "tiled-ordered") {
          eval_kernel = Batch3DEvalKernel::TiledOrdered;
          variant = "batch_3d_cublas_fp32_eval_tiled_ordered";
        } else {
          throw std::invalid_argument("Invalid eval kernel: " + value);
        }
        parsed = value.size();
      }
      else throw std::invalid_argument("Unknown option: " + option);
      require(parsed == value.size(), "Invalid option value: " + value);
    }
    require(method >= 0 && method <= 2 && batch_size > 0 && sample_limit >= 0,
            "Invalid method, batch size, or sample count.");
    require(std::isfinite(epsilon) && epsilon >= 0.0f, "Invalid epsilon.");
    CrownBatchCsv csv(experiment_output_dir(argv[0]), variant, method, batch_size, true);
    std::unique_ptr<FullyConnectedNetwork> net(load_custom_network(model_path.c_str()));
    require(net && net->num_layers > 0, "Model loading failed.");
    const int output_dim = network_output_dim(*net);
    require(output_dim > 8 && output_dim <= MAX_DIM, "Top-k=8 requires at least 9 output nodes.");
    int available = 0;
    std::vector<Vector> dataset = load_all_data(data_path.c_str(), network_input_dim(*net), available);
    const int samples = sample_limit == 0 ? available : std::min(available, sample_limit);
    require(samples > 0, "Dataset contains no inputs.");
    dataset.resize(samples);
    CrownBatch3D batch;
    batch.init(*net, batch_size, method, true, eval_kernel);
    std::vector<Vector> y(batch_size), lower(batch_size), upper(batch_size);
    const std::vector<float> epsilons = one_epsilon ? std::vector<float>{epsilon} : std::vector<float>{
      1e-6f, 1e-5f, 1e-4f, 2e-4f, 3e-4f, 4e-4f, 5e-4f, 6e-4f, 7e-4f, 8e-4f, 9e-4f,
      1e-3f, 2e-3f, 3e-3f, 4e-3f, 5e-3f, 6e-3f, 7e-3f, 8e-3f, 9e-3f, 1e-2f, 1e-1f, 1.0f};
    batch.run_infer(dataset.data(), std::min(batch_size, samples), y.data());
    batch.run_bound(epsilons.front(), lower.data(), upper.data());
    // Capture and warm up the partial-batch Graph before starting the timing loop.
    const int tail = samples % batch_size;
    if (samples > batch_size && tail > 0) {
      batch.run_infer(dataset.data() + samples - tail, tail, y.data());
      batch.run_bound(epsilons.front(), lower.data(), upper.data());
    }
    if (verify) init_crown_cuda_graph(*net, method, 2);
    std::cout << batch_description << ", variant=" << variant << ", method=" << method
              << ", batch_capacity=" << batch.capacity() << ", graph_nodes=" << batch.graph_nodes()
              << ", allocated_device_MiB=" << batch.allocated_bytes() / 1048576.0 << '\n';
    std::vector<double> batch_times;
    double max_absolute_error[3]{};
    double max_relative_error[3]{};
    size_t different_values[3]{};
    size_t changed_topk_cases = 0;
    size_t reference_false_to_batch_true = 0, reference_true_to_batch_false = 0;
    size_t lower_above_reference = 0, upper_below_reference = 0;
    double max_lower_increase = 0, max_upper_decrease = 0;
    std::vector<int> certification(batch_size);
    size_t cases = 0;
    double elapsed_us = 0;
    CrownBatchPhaseTotals phases;
    for (float eps : epsilons) {
      int certified_count = 0, reference_certified_count = 0;
      for (int offset = 0; offset < samples;) {
        const int count = std::min(batch_size, samples - offset);
        const auto started = std::chrono::steady_clock::now();
        batch.run_infer(dataset.data() + offset, count, y.data());
        batch.run_bound(eps, lower.data(), upper.data());
        const auto certification_started = std::chrono::steady_clock::now();
        for (int s = 0; s < count; ++s) {
          certification[s] = certify_topk(y[s], lower[s], upper[s], 8);
          certified_count += certification[s];
        }
        const auto finished = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(finished - started).count();
        const auto gpu_times = batch.gpu_times();
        phases.infer_gpu_us += gpu_times.inference_us;
        phases.crown_gpu_us += gpu_times.crown_us;
        phases.certify_cpu_us += std::chrono::duration<double, std::micro>(finished - certification_started).count();
        batch_times.push_back(us);
        elapsed_us += us;
        cases += count;
        for (int s = 0; s < count; ++s) {
          for (const Vector *v : {&y[s], &lower[s], &upper[s]})
            for (int j = 0; j < output_dim; ++j)
              require(std::isfinite(v->v[j]), "Batch output is not finite.");
          if (verify) {
            Vector reference_y, reference_lower, reference_upper;
            run_crown_cuda_graph_combined(dataset[offset+s], eps, reference_y, reference_lower, reference_upper, method, false);
            const Vector *reference[] = {&reference_y, &reference_lower, &reference_upper};
            const Vector *actual[] = {&y[s], &lower[s], &upper[s]};
            for (int type = 0; type < 3; ++type) {
              for (int j = 0; j < output_dim; ++j) {
                const float ref = reference[type]->v[j], value = actual[type]->v[j];
                require(std::isfinite(ref), "FP32 reference output is not finite.");
                const double difference = std::abs(static_cast<double>(value) - ref);
                max_absolute_error[type] = std::max(max_absolute_error[type], difference);
                max_relative_error[type] = std::max(max_relative_error[type], difference / std::max(1e-12, std::abs(static_cast<double>(ref))));
                different_values[type] += std::memcmp(&ref, &value, sizeof(float)) != 0;
              }
            }
            const bool reference_certified = certify_topk(reference_y, reference_lower, reference_upper, 8);
            reference_certified_count += reference_certified;
            changed_topk_cases += static_cast<bool>(certification[s]) != reference_certified;
            reference_false_to_batch_true += certification[s] && !reference_certified;
            reference_true_to_batch_false += !certification[s] && reference_certified;
            for (int j = 0; j < output_dim; ++j) {
              const double lower_increase = static_cast<double>(lower[s].v[j]) - reference_lower.v[j];
              const double upper_decrease = static_cast<double>(reference_upper.v[j]) - upper[s].v[j];
              lower_above_reference += lower_increase > 0;
              upper_below_reference += upper_decrease > 0;
              max_lower_increase = std::max(max_lower_increase, lower_increase);
              max_upper_decrease = std::max(max_upper_decrease, upper_decrease);
            }
          }
        }
        offset += count;
      }
      std::cout << "eps=" << std::scientific << eps;
      std::cout << ", T=" << certified_count << ", F=" << samples - certified_count;
      if (verify) std::cout << ", FP32_T=" << reference_certified_count;
      std::cout << '\n';
      csv.add_result(eps, certified_count, samples, verify ? reference_certified_count : -1);
    }
    std::sort(batch_times.begin(), batch_times.end());
    const auto percentile = [&](double p) {
      return batch_times[static_cast<size_t>(std::ceil(batch_times.size() * p)) - 1];
    };
    std::cout << std::fixed << std::setprecision(3)
              << "Cases=" << cases << ", batches=" << batch_times.size()
              << ", throughput_eval_s=" << cases * 1e6 / elapsed_us
              << ", amortized_us_per_case=" << elapsed_us / cases << '\n'
              << "Batch latency us (packing + transfer + Graph + output + CPU certification): mean="
              << elapsed_us / batch_times.size() << ", P50=" << percentile(0.50)
              << ", P95=" << percentile(0.95) << ", P99=" << percentile(0.99) << '\n';
    if (verify) {
      std::cout << "Compared cases=" << cases << ", changed_topk_cases=" << changed_topk_cases << '\n';
      std::cout << "Reference false -> batch true=" << reference_false_to_batch_true
                << ", Reference true -> batch false=" << reference_true_to_batch_false << '\n';
      const char *names[] = {"y0", "lb", "ub"};
      for (int type = 0; type < 3; ++type)
        std::cout << std::scientific << names[type] << ": max_abs=" << max_absolute_error[type]
                  << ", max_rel_floor_1e-12=" << max_relative_error[type]
                  << ", different_values=" << different_values[type] << '\n';
      std::cout << "Lower above FP32 reference: values=" << lower_above_reference << ", max_shift=" << max_lower_increase << '\n'
                << "Upper below FP32 reference: values=" << upper_below_reference << ", max_shift=" << max_upper_decrease << '\n';
    }
    csv.save({samples, epsilons.size(), cases, batch_times.size(), elapsed_us,
              percentile(0.50), percentile(0.95), percentile(0.99), phases});
    cleanup_crown_cuda_graph();
    gpu_pool_cleanup();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    cleanup_crown_cuda_graph();
    gpu_pool_cleanup();
    return 1;
  }
}
