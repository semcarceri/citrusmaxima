#pragma once
// CitrusMaxima GPU-side hybrid MoE/CPU doorbell glue (sm_86).
// GPU writes mapped-pinned host tasks/x, __threadfence_system(), rings
// ring_seq; CPU workers process cold experts; GPU waits in-kernel with
// system-scope acquire (no cudaStreamSynchronize on the data path).

#include "common/doorbell.h"
#include "kernels/cuda/moe_exl3.h"

#include <cstdint>
#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace q4 {

struct HybridColdPlan {
    int n_tasks = 0;
    int n_entries = 0;
    int T = 0;
    int mode = 0;
    int d_task_offset_cap = 0;
    int d_entry_cap = 0;
    int32_t* d_task_offset = nullptr;  // [kColdMaxTasks + 1]
    int32_t* d_entry_expert = nullptr;
    int32_t* d_entry_token = nullptr;
    int32_t* d_entry_orig = nullptr;
    uint32_t* d_entry_weight_bits = nullptr;
};

bool hybrid_plan_init(HybridColdPlan& plan, int T, int mode,
                      const std::vector<int>& task_offset,
                      const std::vector<int>& entry_expert,
                      const std::vector<int>& entry_token,
                      const std::vector<int>& entry_orig,
                      const std::vector<float>& entry_weight,
                      cudaStream_t stream, std::string& err);
// Reusable max-capacity variant for the 40-layer engine (per-layer schedule
// changes but descriptor buffer addresses stay fixed).
bool hybrid_plan_alloc(HybridColdPlan& plan, int max_tasks, int max_entries,
                       cudaStream_t stream, std::string& err);
bool hybrid_plan_upload(HybridColdPlan& plan, int T, int mode,
                        const std::vector<int>& task_offset,
                        const std::vector<int>& entry_expert,
                        const std::vector<int>& entry_token,
                        const std::vector<int>& entry_orig,
                        const std::vector<float>& entry_weight,
                        cudaStream_t stream, std::string& err);
void hybrid_plan_free(HybridColdPlan& plan);

// GPU signal kernel: copies x_dev and cold task descriptors into the mapped
// ColdDoorbell, issues __threadfence_system(), atomically rings ring_seq.
bool hybrid_signal_launch(const ColdDoorbell* doorbell_dev, const HybridColdPlan& plan,
                          const float* x_dev, cudaStream_t stream, std::string& err);

// P2c device-bucketized cold jobs: signal kernel reads n_cold from device and
// returns immediately (no doorbell ring, no mapped writes) when n_cold == 0.
struct HybridDevDesc {
    const int32_t* n_cold = nullptr;
    const int32_t* job_expert = nullptr;
    const int32_t* job_token = nullptr;
    const int32_t* job_orig = nullptr;
    const uint32_t* job_weight_bits = nullptr;
    int T = 0;
    int mode = kColdModeInt8VnniSplit;
};
bool hybrid_signal_dev_launch(const ColdDoorbell* doorbell_dev, const HybridDevDesc& desc,
                              const float* x_dev, cudaStream_t stream, std::string& err);

// GPU wait kernel (1 thread): spins with ld.acquire.sys on done_tasks.
bool hybrid_wait_launch(const ColdDoorbell* doorbell_dev, int n_tasks,
                        cudaStream_t stream, std::string& err);

// Conditional wait: reads n_cold from device and returns immediately if 0.
bool hybrid_wait_dev_launch(const ColdDoorbell* doorbell_dev, const int32_t* n_cold_dev,
                            int mode, cudaStream_t stream, std::string& err);

// Standalone GPU->CPU->GPU ping-pong kernel; host responder echoes req to ack.
bool hybrid_ping_launch(const ColdPing* ping_dev, uint32_t base_seq, int iters,
                        cudaStream_t stream, std::string& err);

}  // namespace q4
