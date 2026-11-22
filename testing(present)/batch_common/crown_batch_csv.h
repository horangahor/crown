#pragma once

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
#include <io.h>
#include <share.h>
#include <sys/locking.h>
#else
#include <sys/file.h>
#include <unistd.h>
#endif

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
  CrownBatchCsv(const char *variant, int method, int batch_size, bool experimental = false)
      : variant_(variant), method_(method), batch_size_(batch_size), experimental_(experimental) {
    std::filesystem::create_directories("timing");
    std::filesystem::create_directories("results");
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
    const auto timing_path = std::filesystem::path("timing") / ("timing_log_" + variant_ + ".csv");
    TimingLog timing_log(timing_path);
    auto results_path = std::filesystem::path("results") / (prefix + std::to_string(run_id) + ".csv");
    while (std::filesystem::exists(results_path)) {
      results_path = std::filesystem::path("results") / (prefix + std::to_string(++run_id) + ".csv");
    }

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
            << ',' << results_path.generic_string()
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

  std::string variant_;
  int method_;
  int batch_size_;
  bool experimental_;
  std::ostringstream rows_;
};
