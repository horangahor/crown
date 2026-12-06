#include<iostream>
#include<cuda_runtime.h>
#include<vector>
#include<algorithm>
#include<numeric>
#include<chrono>
#include<ctime>
#include<cstdlib>
#include<filesystem>
#include "my_lirpa_optimizing.cu"
#include<fstream>
#include <nvtx3/nvToolsExt.h>

const char* MODEL_PATH = "C:/Users/user/Desktop/cuda/crown_sparse/Custom/Baseline mMIMO FC H hard short 80 HTHNN_LAY2_491 RELU 20241018 PRUNED 0.93_NO_SIGMOID_custom.bin";

// 컴파일 : nvcc -std=c++17 -Xcompiler "/utf-8" -Xlinker "/STACK:134217728" -arch=sm_89 crown_test_all_data.cu -o crown_test_all_data.exe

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

// GPU 클록 자동 잠금 & 자동 해제 구조체 (RAII)
struct ScopedGpuClockLock {
    bool locked = false;

    ScopedGpuClockLock(int clock_mhz = 2800) {
        // cli에서 set CROWN_SKIP_CLOCK_LOCK = 1 을 하면 해당 세션에서 환경변수가 유지됨
        const char* skip_lock = std::getenv("CROWN_SKIP_CLOCK_LOCK");
        if (skip_lock && skip_lock[0] == '1') {
            std::cout << "[GPU Clock] Clock lock skipped by CROWN_SKIP_CLOCK_LOCK=1." << std::endl;
            return;
        }
        char cmd[128];
        snprintf(cmd, sizeof(cmd), "nvidia-smi -lgc %d,%d > nul 2>&1", clock_mhz, clock_mhz);
        if (std::system(cmd) == 0) {
            locked = true;
            std::cout << "[GPU Clock] Successfully locked to " << clock_mhz << " MHz (Admin enabled)." << std::endl;
        } else {
            std::cerr << "\n[GPU Clock ERROR] Failed to lock clock to " << clock_mhz << " MHz!" << std::endl;
            std::cerr << "[GPU Clock ERROR] Administrator privileges are required to change GPU clocks." << std::endl;
            std::cerr << "[GPU Clock ERROR] Terminating program as requested.\n" << std::endl;
            exit(1);
        }
    }

    ~ScopedGpuClockLock() {
        if (locked) {
            std::system("nvidia-smi -rgc > nul 2>&1");
            std::cout << "[GPU Clock] Reset to default dynamic boost." << std::endl;
        }
    }
};

int main(int argc, char** argv) try {
    try {
        std::filesystem::create_directories("timing");
        std::filesystem::create_directories("results");
    } catch (const std::filesystem::filesystem_error& error) {
        std::cerr << "Error: could not create CSV directories: " << error.what() << '\n';
        return 1;
    }

    // 0. GPU 클록 고정 (프로그램 시작 시 고정, 종료 시 자동 해제)
    ScopedGpuClockLock clock_guard(2800);

    int         method       = (argc > 1 && strlen(argv[1]) > 0) ? std::atoi(argv[1]) : 0; // 0: forward, 1: backward, // 추가 ? ==> 2: backward_only
    const char* network_path = (argc > 2 && strlen(argv[2]) > 0) ? argv[2] : MODEL_PATH;
    const char* data_path    = (argc > 3 && strlen(argv[3]) > 0) ? argv[3] : "test_data_all.bin";
    int         k            = (argc > 4 && strlen(argv[4]) > 0) ? std::atoi(argv[4]) : 8;
    const char* output_csv   = (argc > 5 && strlen(argv[5]) > 0) ? argv[5] : "results_cuda.csv";
    int         graph_mode   = (argc > 6 && strlen(argv[6]) > 0) ? std::atoi(argv[6]) : 1;
    // graph_mode: 0 = Baseline (No Graph), 1 = CUDA Graph (Separate Infer + Bound), 2 = CUDA Graph (Combined Fused)
    int         max_samples  = (argc > 7 && strlen(argv[7]) > 0) ? std::atoi(argv[7]) : 0; // 0 = all samples // sparse.py의 max_sample 따라한 것
    // Mode 1 defaults to timing every bound call. 0 disables timing, 1 measures the final call.
    const int measure_gpu = (argc > 8 && strlen(argv[8]) > 0)
        ? std::atoi(argv[8]) : (graph_mode == 1 ? 2 : 1);
    const bool collect_gpu_bound = graph_mode == 1 && measure_gpu == 2;

    // 1. 모델 로드
    std::cout << "\n=== crown_test_all_data ===" << std::endl;
    std::cout << "network read start" << std::endl;
    FullyConnectedNetwork* net = load_custom_network(network_path);
    if (net->num_layers == 0) {   //net 모델 로드 실패 guardrail
        std::cerr << "Error: failed to load network from " << network_path << std::endl;
        delete net;
        return 1;
    }
    std::cout << "network read success" << std::endl;

    // 2. GPU 메모리 풀 초기화 + 불변 가중치 GPU 업로드
    ensure_pool();
    prepare_network_on_gpu(*net);
    std::cout << "GPU pool and weights ready" << std::endl;

    // CUDA Graph 초기화 (mode > 0 일 때)
    if (graph_mode > 0) {
        std::cout << "Initializing CUDA Graph engine (mode=" << graph_mode << ")..." << std::endl;
        init_crown_cuda_graph(*net, method, graph_mode, collect_gpu_bound);
        std::cout << "CUDA Graph engine ready." << std::endl;
    }

    // 3. 전체 데이터셋 로드
    int N = 0;
    std::cout << "\ndata read start: " << data_path << std::endl;
    std::vector<Vector> dataset = load_all_data(data_path, net->layer_in_dim[0], N);
    if (N == 0) {
        std::cerr << "데이터를 읽지 못했습니다." << std::endl;
        delete net; return 1;
    }

    // 이것도 max_sample 입력에 맞게 resize 
    if (max_samples > 0 && max_samples < N) {
        std::cout << "Applying max_samples limit: " << max_samples << " (out of " << N << ")" << std::endl;
        N = max_samples;
        dataset.resize(N);
    }
    std::cout << "loaded " << N << " points (dim=" << net->layer_in_dim[0] << ")" << std::endl;

    // 입력은 일반 호스트 메모리에서 직접 전달한다. 출력 pinned 버퍼는 유지한다.
    std::cout << "Input memory: pageable (dataset pinning disabled)." << std::endl;

    // 4. eps 리스트 (sparse.py와 동일)
    const std::vector<double> eps_list = {
        1e-6, 1e-5,
        1e-4, 2e-4, 3e-4, 4e-4, 5e-4, 6e-4, 7e-4, 8e-4, 9e-4,
        1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 7e-3, 8e-3, 9e-3,
        1e-2, 1e-1, 1.0
    };

    struct EpsResult { int T, F; double ratio; };
    std::vector<EpsResult> all_results;

    const char* method_str;
    if(method == 0){
        method_str = "forward";
    }else if(method == 1){
        method_str = "backward";
    }else if(method == 2){
        method_str = "backward_only";
    }

    std::string mode_desc;
    if (graph_mode == 0) mode_desc = "Baseline (No Graph)";
    else if (graph_mode == 1) mode_desc = "CUDA Graph (Separate Infer + Bound)";
    else if (graph_mode == 2) mode_desc = "CUDA Graph (Combined Fused)";

    std::cout << "\n========================================" << std::endl;
    std::cout << "Starting " << method_str <<" CROWN Sweep" << std::endl;
    std::cout << "  Execution Mode: " << mode_desc          << std::endl;
    std::cout << "  data points   : " << N                  << std::endl;
    std::cout << "  k (top-k)     : " << k                  << std::endl;
    std::cout << "  eps values    : " << eps_list.size()    << std::endl;
    std::cout << "  cudaEvent Profiling: " << (measure_gpu == 0 ? "Disabled (0)" : (measure_gpu == 1 ? "Last Sample Only (1)" : "All Samples (2)")) << std::endl;
    std::cout << "========================================\n" << std::endl;

    // 5. Warmup (타이머 외부 — GPU JIT + 클럭 안정화)
    {
        std::cout << "Warming up GPU..." << std::endl;
        float eps_warmup = static_cast<float>(eps_list[0]);
        if (graph_mode == 1) {
            Vector y_warm, lb_warm, ub_warm;
            run_crown_cuda_graph_infer(dataset[0], y_warm);
            run_crown_cuda_graph_bound(dataset[0], eps_warmup, lb_warm, ub_warm, method, true);
        } else if (graph_mode == 2) {
            Vector y_warm, lb_warm, ub_warm;
            run_crown_cuda_graph_combined(dataset[0], eps_warmup, y_warm, lb_warm, ub_warm, method);
        } else {
            network_forward(*net, dataset[0]);
            if (method == 0) {
                lirpa_forward_bound_impl(*net, dataset[0], eps_warmup, false, false, true);
            } else {
                lirpa_backward_bound(*net, dataset[0], eps_warmup, false, false);
            }
        }
        cudaDeviceSynchronize();
        std::cout << "Warmup done." << std::endl;
    }
    // ===========================================================

    // 6. 전체 시간 측정 시작
    // latencies_us 는 매 샘플마다 수행한 연산에 대한 시간들을 자세하게 기록하기 위해 추가함
    std::vector<double> latencies_us;
    latencies_us.reserve(std::min((size_t)100000, (size_t)N * eps_list.size())); // 최소 10만개 만큼의 double 방을 예약 (92만개가 아닌 이유는 표본 측정으로 하려고)
    // reserve는 동적할당된 vector의 pushback 할 때 메모리를 다시 잡고 카피하는(이 과정에서 CPU가 stall) 오버헤드를 줄여줌 
    // min(100000, N * eps_list.size()) => 100000 아니면 N * eps_list.size() 만큼 공간을 미리 잡는다는 뜻임 (N*eps가 100000보다 작을 경우에 한해서 )
    // 만약 N*eps가 100000보다 크면 100000개 까지만 미리 잡고 그 이후부터는 공간을 재확보하지 않음 -> 100000개 초과시 오버헤드 발생 
    // 아예 크기가 정해져있는 vector를 쓸거면 vector<double> latencies_us(std::min((size_t)100000, (size_t)N * eps_list.size()));

    auto total_start = std::chrono::high_resolution_clock::now();
    nvtxRangePushA("CROWN_SWEEP");

    // 단계별 누적 시간 (전체 eps × 데이터 합산)
    double time_infer_total   = 0.0;
    double time_bound_total   = 0.0;
    double time_certify_total = 0.0;
    double bound_gpu_total_ms = 0.0;

    // 6. eps x 데이터 이중 루프 (sparse.py sweep() 와 완전히 동일)
    for (double eps : eps_list) {
        int t_count = 0, f_count = 0;
        float eps_f = static_cast<float>(eps);
        if (graph_mode > 0) {
            set_crown_cuda_graph_eps(eps_f);
        }

        for (int i = 0; i < N; ++i) {
            Vector y0, lb, ub;
            auto sample_t0 = std::chrono::high_resolution_clock::now(); // graph_mode와 상관없이 샘플 1 사이클 측정을 위한 시간

            // 시스템 인자(measure_gpu)에 따라 cudaEvent 측정 여부 제어:
            // 0: 측정 완전 비활성화 (오버헤드 0, 최고 속도)
            // 1: 마지막 샘플만 1회 측정
            // 2: 매 샘플마다 측정 (전수 정밀 프로파일링용, 드라이버 오버헤드 발생)
            bool is_last_sample = (eps == eps_list.back() && i == N - 1);
            bool do_measure = (measure_gpu == 2) || (measure_gpu == 1 && is_last_sample);

            if (graph_mode == 1) {
                // ── [1] 추론 (CUDA Graph) ─────────────────────────
                auto t0 = std::chrono::high_resolution_clock::now();
                run_crown_cuda_graph_infer(dataset[i], y0, do_measure && !collect_gpu_bound);
                auto t1 = std::chrono::high_resolution_clock::now();
                time_infer_total += std::chrono::duration<double>(t1 - t0).count();

                // ── [2] Bound 계산 (CUDA Graph) ───────────────────
                run_crown_cuda_graph_bound(dataset[i], eps_f, lb, ub, method, true, do_measure);
                auto t2 = std::chrono::high_resolution_clock::now();
                time_bound_total += std::chrono::duration<double>(t2 - t1).count();

                // ── [3] 검증 ─────────────────────────────────────
                if (certify_topk(y0, lb, ub, k))
                    ++t_count;
                else
                    ++f_count;
                auto t3 = std::chrono::high_resolution_clock::now();
                time_certify_total += std::chrono::duration<double>(t3 - t2).count();
                if (collect_gpu_bound) {
                    bound_gpu_total_ms += get_crown_cuda_graph_last_gpu_time_ms();
                }

            } else if (graph_mode == 2) {
                // ── [1+2] 추론 + Bound 통합 런치 (CUDA Graph) ────
                auto t0 = std::chrono::high_resolution_clock::now();
                run_crown_cuda_graph_combined(dataset[i], eps_f, y0, lb, ub, method, do_measure);
                auto t2 = std::chrono::high_resolution_clock::now();
                time_bound_total += std::chrono::duration<double>(t2 - t0).count();

                // ── [3] 검증 ─────────────────────────────────────
                if (certify_topk(y0, lb, ub, k))
                    ++t_count;
                else
                    ++f_count;
                auto t3 = std::chrono::high_resolution_clock::now();
                time_certify_total += std::chrono::duration<double>(t3 - t2).count();

            } else {
                // ── [1] 추론 (기존) ──────────────────────────────
                auto t0 = std::chrono::high_resolution_clock::now();
                y0 = network_forward(*net, dataset[i]);
                auto t1 = std::chrono::high_resolution_clock::now();
                time_infer_total += std::chrono::duration<double>(t1 - t0).count();

                // ── [2] Bound 계산 (기존) ────────────────────────
                switch(method){
                    case 0: {
                        ForwardBoundResult fwd = lirpa_forward_bound_impl(*net, dataset[i], eps_f, false, false, true);
                        lb = fwd.final_lower;
                        ub = fwd.final_upper;
                        break;
                    }
                    case 1: {
                        BackwardBoundResult bwd = lirpa_backward_bound(*net, dataset[i], eps_f, false, false);
                        lb = bwd.final_lower;
                        ub = bwd.final_upper;
                        break;
                    }
                    case 2: {
                        BackwardOnlyResult bwd = lirpa_backward_only_bound(*net, dataset[i], eps_f, false, false);
                        lb = bwd.final_lower;
                        ub = bwd.final_upper;
                        break;
                    }
                    default:
                        break;
                }
                auto t2 = std::chrono::high_resolution_clock::now();
                time_bound_total += std::chrono::duration<double>(t2 - t1).count();

                // ── [3] 검증 ─────────────────────────────────────
                if (certify_topk(y0, lb, ub, k))
                    ++t_count;
                else
                    ++f_count;
                auto t3 = std::chrono::high_resolution_clock::now();
                time_certify_total += std::chrono::duration<double>(t3 - t2).count();
            }

            // 이것도 샘플 하나의 시간을 측정하기 위해 넣음
            auto sample_t1 = std::chrono::high_resolution_clock::now();
            double sample_lat_us = std::chrono::duration<double, std::micro>(sample_t1 - sample_t0).count();
            if (latencies_us.size() < 100000) {
                latencies_us.push_back(sample_lat_us);
            }

            // 1000개마다 진행상황 출력 (sparse.py 와 동일 포맷)
            if ((i + 1) % 1000 == 0) {
                std::cout << "  eps=" << std::setw(10)
                          << std::scientific << std::setprecision(1) << eps
                          << ": " << (i + 1) << "/" << N
                          << " points done (T=" << t_count
                          << " F=" << f_count << ")" << std::endl;
                std::cout.flush();
            }
        }
        int total = t_count + f_count;
        double ratio = (total > 0) ? static_cast<double>(t_count) / total : 0.0;
        all_results.push_back({t_count, f_count, ratio});
    }
    nvtxRangePop();

    auto total_end = std::chrono::high_resolution_clock::now();
    double total_elapsed = std::chrono::duration<double>(total_end - total_start).count();
    const long long total_calls = static_cast<long long>(N) * eps_list.size();
    const double avg_bound_gpu_us = collect_gpu_bound ? bound_gpu_total_ms * 1e3 / total_calls : 0.0;
    const double bound_gpu_us_per_sample_all_eps = collect_gpu_bound ? bound_gpu_total_ms * 1e3 / N : 0.0;

    // 7. 최종 결과 출력 (sparse.py 마지막 출력과 동일 포맷)
    std::cout << std::endl;
    for (int i = 0; i < (int)eps_list.size(); ++i) {
        std::cout << "eps=" << std::setw(10)
                  << std::scientific << std::setprecision(1) << eps_list[i]
                  << std::fixed
                  << ": T=" << std::setw(5) << all_results[i].T
                  << " F=" << std::setw(5) << all_results[i].F
                  << " ratio=" << std::setprecision(3) << all_results[i].ratio << std::endl;
    }
    std::cout << "\ntotal elapsed: "
              << std::fixed << std::setprecision(2) << total_elapsed << "s" << std::endl;

    // 단계별 시간 분석 출력
    std::cout << "\n--- Phase Timing Breakdown (all eps x all data) ---" << std::endl;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  infer   : " << std::setw(8) << time_infer_total
              << "s  (" << std::setprecision(1) << 100.0 * time_infer_total   / total_elapsed << "%)" << std::endl;
    std::cout << "  bound   : " << std::setw(8) << std::setprecision(3) << time_bound_total
              << "s  (" << std::setprecision(1) << 100.0 * time_bound_total   / total_elapsed << "%)" << std::endl;
    std::cout << "  certify : " << std::setw(8) << std::setprecision(3) << time_certify_total
              << "s  (" << std::setprecision(1) << 100.0 * time_certify_total / total_elapsed << "%)" << std::endl;

    // 8. 실시간 단일 샘플 (B=1) 지연시간 정밀 분석
    if (!latencies_us.empty()) { // 단일 샘플당 시간을 분석 (추론 + bound + 검증)
        std::vector<double> sorted_lat = latencies_us;
        std::sort(sorted_lat.begin(), sorted_lat.end());
        double sum_lat = std::accumulate(sorted_lat.begin(), sorted_lat.end(), 0.0);
        double mean_lat = sum_lat / sorted_lat.size();
        double p50_lat = sorted_lat[sorted_lat.size() * 50 / 100];
        double p95_lat = sorted_lat[sorted_lat.size() * 95 / 100];
        double p99_lat = sorted_lat[sorted_lat.size() * 99 / 100];
        double min_lat = sorted_lat.front();
        double max_lat = sorted_lat.back();

        double sq_sum = 0.0;
        for (double val : sorted_lat) sq_sum += (val - mean_lat) * (val - mean_lat);
        double std_lat = std::sqrt(sq_sum / sorted_lat.size());

        std::cout << "\n=== Real-Time Single-Sample (B=1) Latency Analysis ===" << std::endl;
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  Evaluated Samples : " << sorted_lat.size() << std::endl;
        std::cout << "  Min Latency       : " << std::setw(8) << min_lat  << " us" << std::endl;
        std::cout << "  Mean Latency      : " << std::setw(8) << mean_lat << " us (" << mean_lat / 1000.0 << " ms)" << std::endl;
        std::cout << "  Median (P50)      : " << std::setw(8) << p50_lat  << " us" << std::endl;
        std::cout << "  P95 Tail Latency  : " << std::setw(8) << p95_lat  << " us" << std::endl;
        std::cout << "  P99 Tail Latency  : " << std::setw(8) << p99_lat  << " us" << std::endl;
        std::cout << "  Max Latency       : " << std::setw(8) << max_lat  << " us" << std::endl;
        std::cout << "  Jitter (StdDev)   : " << std::setw(8) << std_lat  << " us" << std::endl;
        std::cout << "  Throughput        : " << std::setw(8) << (1e6 / mean_lat) << " samples/sec" << std::endl;
        // 커널 순수 시간만 측정한 결과는 여기서 확인
        // 여기서 마지막 샘플의 커널 시간만 측정하는데 , 그 이유는 cudaGraph로 캡처한 커널은 시간이 거의 비슷하기 때문(고정된 하드웨어 파이프라인)
        // 자세하게 말하면 커널의 개수, 블록 수, 스레드, 메모리 주소까지 모두 하드코딩된 형태라서 항상 커널 시간의 jitter가 상대적으로 적다
        // 그니까 입력 데이터의 연산량, gpu 온도 , 클럭 등을 제외하면 시간을 바꿀만한 변수가 많이 사라진다 보면 됨
        if (graph_mode > 0) { 
            if (collect_gpu_bound) {
                std::cout << "  Mean GPU bound    : " << avg_bound_gpu_us << " us/sample at one epsilon\n";
                std::cout << "  GPU bound sweep   : " << bound_gpu_us_per_sample_all_eps << " us/sample across all epsilons\n";
            } else if (measure_gpu > 0) {
                std::cout << "  Pure GPU Execution: " << std::setw(8) << get_crown_cuda_graph_last_gpu_time_ms() * 1000.0 << " us (last sample)" << std::endl;
            } else {
                std::cout << "  Pure GPU Execution:   Disabled (measure_gpu=0)" << std::endl;
            }
        } 
        std::cout << "======================================================\n" << std::endl;
    }

    // 8. CSV 저장 (sparse.py와 동일 컬럼: method, eps, T, F, ratio)
    const auto result_csv = std::filesystem::path("results") /
        (std::string(method_str) + "_" + std::filesystem::path(output_csv).filename().string());
    std::ofstream csv_file(result_csv);
    if (csv_file.is_open()) {
        csv_file << "method,eps,T,F,ratio" << std::endl;
        for (int i = 0; i < (int)eps_list.size(); ++i) {
            csv_file << "cuda_gpu,"
                     << std::scientific << std::setprecision(6) << eps_list[i] << ","
                     << all_results[i].T << ","
                     << all_results[i].F << ","
                     << std::fixed << std::setprecision(6) << all_results[i].ratio << std::endl;
        }
        csv_file.close();
    }
    bool csv_saved = static_cast<bool>(csv_file);
    if (csv_saved) std::cout << "results saved to " << result_csv.string() << std::endl;
    else std::cerr << "Error: could not write to " << result_csv.string() << std::endl;

    // 9. 타이밍 로그 CSV에 누적 기록 (실행할 때마다 append)
    {
        const auto timing_csv = std::filesystem::path("timing") /
            (collect_gpu_bound ? "timing_log_crown_cuda_events.csv" : "timing_log_crown.csv");
        // 파일이 없으면 헤더 먼저 작성
        bool write_header = false;
        {
            std::ifstream check(timing_csv);
            write_header = check.peek() == std::ifstream::traits_type::eof();
        }

        std::ofstream log(timing_csv, std::ios::app);
        if (log.is_open()) {
            // 현재 시각
            std::time_t now = std::time(nullptr);
            char time_buf[64];
            std::strftime(time_buf, sizeof(time_buf), "%Y-%m-%d %H:%M:%S", std::localtime(&now));

            // 샘플 1개 × eps 1개당 평균 시간 (ms)
            double avg_infer_ms   = (total_calls > 0) ? time_infer_total   / total_calls * 1e3 : 0.0;
            double avg_bound_ms   = (total_calls > 0) ? time_bound_total   / total_calls * 1e3 : 0.0;
            double avg_certify_ms = (total_calls > 0) ? time_certify_total / total_calls * 1e3 : 0.0;

            if (write_header) {
                log << "timestamp,method,N,eps_count,"
                    << "total_s,infer_s,bound_s,certify_s,"
                    << "avg_infer_ms,avg_bound_ms,avg_certify_ms";
                if (collect_gpu_bound) {
                    log << ",bound_gpu_s,avg_bound_gpu_us,bound_gpu_us_per_sample_all_eps";
                }
                log << '\n';
            }

            log << std::fixed;
            std::string method_tag = method_str;
            if (graph_mode == 1) method_tag += "_cuda_graph";
            else if (graph_mode == 2) method_tag += "_cuda_graph_fused";

            log << time_buf         << ","
                << method_tag       << ","
                << N                << ","
                << eps_list.size()  << ","
                << std::setprecision(4) << total_elapsed      << ","
                << std::setprecision(4) << time_infer_total   << ","
                << std::setprecision(4) << time_bound_total   << ","
                << std::setprecision(4) << time_certify_total << ","
                << std::setprecision(4) << avg_infer_ms       << ","
                << std::setprecision(4) << avg_bound_ms       << ","
                << std::setprecision(4) << avg_certify_ms;
            if (collect_gpu_bound) {
                log << std::setprecision(6) << ',' << bound_gpu_total_ms / 1e3
                    << ',' << avg_bound_gpu_us << ',' << bound_gpu_us_per_sample_all_eps;
            }
            log << '\n';

            log.close();
        }
        if (log) std::cout << "timing log appended to " << timing_csv.string() << std::endl;
        else std::cerr << "Error: could not write to " << timing_csv.string() << std::endl;
        csv_saved = csv_saved && static_cast<bool>(log);
    }

    // 10. 메모리 해제
    if (graph_mode > 0) {
        cleanup_crown_cuda_graph();
    }
    delete net;
    return csv_saved ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
}
