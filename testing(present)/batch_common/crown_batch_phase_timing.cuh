#pragma once

#include <cuda_runtime.h>
#include <stdexcept>

struct CrownBatchGpuTimes {
  double inference_us = 0;
  double crown_us = 0;
};

class CrownBatchPhaseTimer {
public:
  CrownBatchPhaseTimer() = default;
  CrownBatchPhaseTimer(const CrownBatchPhaseTimer&) = delete;
  CrownBatchPhaseTimer& operator=(const CrownBatchPhaseTimer&) = delete;
  ~CrownBatchPhaseTimer() { reset(); }

  void init(bool enabled) {
    if (enabled) {
      for (auto& event : events_) check(cudaEventCreate(&event));
    }
  }

  bool enabled() const { return events_[0] != nullptr; }

  template<class Inference, class Bounds>
  void capture(cudaStream_t stream, const Inference& inference, const Bounds& bounds) const {
    mark(events_[0], stream);
    inference();
    mark(events_[1], stream);
    bounds();
    mark(events_[2], stream);
  }

  // The batch runner waits for its stream before the benchmark reads these events.
  CrownBatchGpuTimes elapsed() const {
    if (!enabled()) return {};
    float inference_ms = 0, crown_ms = 0;
    check(cudaEventElapsedTime(&inference_ms, events_[0], events_[1]));
    check(cudaEventElapsedTime(&crown_ms, events_[1], events_[2]));
    return {inference_ms * 1000.0, crown_ms * 1000.0};
  }

  void reset() noexcept {
    for (auto& event : events_) {
      if (event) cudaEventDestroy(event);
      event = nullptr;
    }
  }

private:
  static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

  static void mark(cudaEvent_t event, cudaStream_t stream) {
    if (event) check(cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal));
  }

  cudaEvent_t events_[3]{};
};
