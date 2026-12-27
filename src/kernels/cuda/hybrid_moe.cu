#include "kernels/cuda/hybrid_moe.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace q4 {

namespace {

#define CITRUS_CUDA_TRY(expr)                                                              \
    do {                                                                                   \
        cudaError_t citrus_err__ = (expr);                                                 \
        if (citrus_err__ != cudaSuccess) {                                                 \
            throw std::runtime_error(std::string(#expr " failed: ") + cudaGetErrorString(citrus_err__)); \
        }                                                                                  \
    } while (0)

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__global__ void hybrid_signal_kernel(ColdDoorbell* __restrict__ d,
                                     const int32_t* __restrict__ p_task_offset,
                                     const int32_t* __restrict__ p_entry_expert,
                                     const int32_t* __restrict__ p_entry_token,
                                     const int32_t* __restrict__ p_entry_orig,
                                     const uint32_t* __restrict__ p_entry_weight_bits,
                                     const float* __restrict__ x_dev,
                                     int T, int mode, int n_tasks, int n_entries) {
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    __shared__ uint32_t s_gen;
    if (tid == 0) s_gen = ld_acquire_sys_u32(&d->ring_seq) + 1u;
    __syncthreads();
    ColdSlot* slot = &d->slots[s_gen & kColdRingMask];
    const int nx = T * kColdHidden;
    for (int i = tid; i < nx; i += stride) d->x_host[i] = x_dev[i];
    for (int i = tid; i < n_entries; i += stride) {
        slot->entry_expert[i] = p_entry_expert[i];
        slot->entry_token[i] = p_entry_token[i];
        slot->entry_orig[i] = p_entry_orig[i];
        slot->entry_weight_bits[i] = p_entry_weight_bits[i];
    }
    for (int i = tid; i <= n_tasks; i += stride) slot->task_offset[i] = p_task_offset[i];
    if (tid == 0) {
        slot->n_tasks = n_tasks;
        slot->mode = mode;
        slot->n_entries = n_entries;
        slot->next_task = 0;
        slot->done_tasks = 0;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        atomicAdd_system(reinterpret_cast<unsigned int*>(&d->ring_seq), 1u);
    }
}

__global__ void hybrid_wait_kernel(ColdDoorbell* __restrict__ d, int n_tasks) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const uint32_t seq = ld_acquire_sys_u32(&d->ring_seq);
    const ColdSlot* slot = &d->slots[seq & kColdRingMask];
    while (true) {
        const uint32_t done = ld_acquire_sys_u32(&slot->done_tasks);
        if (done >= uint32_t(n_tasks)) break;
        __nanosleep(128);
    }
    __threadfence_system();
}

// P2c conditional doorbell: device reads n_cold; if zero, exits without
// touching mapped host memory or ringing ring_seq.
__global__ void hybrid_signal_dev_kernel(ColdDoorbell* __restrict__ d, HybridDevDesc desc,
                                         const float* __restrict__ x_dev) {
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const int n_cold = *(desc.n_cold);
    if (n_cold <= 0) return;
    __shared__ unsigned tok_mask;
    __shared__ uint32_t s_gen;
    if (tid == 0) {
        tok_mask = 0u;
        s_gen = ld_acquire_sys_u32(&d->ring_seq) + 1u;
    }
    __syncthreads();
    ColdSlot* slot = &d->slots[s_gen & kColdRingMask];
    for (int i = tid; i < n_cold; i += stride) {
        slot->job_expert[i] = desc.job_expert[i];
        slot->job_token[i] = desc.job_token[i];
        slot->job_orig[i] = desc.job_orig[i];
        slot->job_weight_bits[i] = desc.job_weight_bits[i];
        slot->job_phase1_done[i] = 0;
        slot->job_phase2_ready[i] = 0;
    }
    for (int i = tid; i < n_cold; i += stride) {
        const int tok = desc.job_token[i];
        atomicOr(&tok_mask, 1u << (tok & 31));
    }
    __syncthreads();
    for (int tt = 0; tt < desc.T; ++tt) {
        if ((tok_mask >> (tt & 31)) & 1u) {
            const float* src = x_dev + size_t(tt) * kColdHidden;
            float* dst = d->x_host + size_t(tt) * kColdHidden;
            for (int i = tid; i < kColdHidden; i += stride) dst[i] = src[i];
        }
    }
    if (tid == 0) {
        slot->n_tasks = (desc.mode == kColdModeInt8VnniSplit)
                            ? n_cold * kColdSplitSubTasks
                            : n_cold;
        slot->mode = desc.mode;
        slot->n_entries = n_cold;
        slot->next_task = 0;
        slot->done_tasks = 0;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        atomicAdd_system(reinterpret_cast<unsigned int*>(&d->ring_seq), 1u);
    }
}

__global__ void hybrid_wait_dev_kernel(ColdDoorbell* __restrict__ d, const int32_t* n_cold_dev,
                                       int mode) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int n_cold = *n_cold_dev;
    if (n_cold <= 0) return;
    const uint32_t n_tasks = (mode == kColdModeInt8VnniSplit)
                                 ? uint32_t(n_cold * kColdSplitSubTasks)
                                 : uint32_t(n_cold);
    const uint32_t seq = ld_acquire_sys_u32(&d->ring_seq);
    const ColdSlot* slot = &d->slots[seq & kColdRingMask];
    while (true) {
        const uint32_t done = ld_acquire_sys_u32(&slot->done_tasks);
        if (done >= n_tasks) break;
        __nanosleep(128);
    }
    __threadfence_system();
}

__global__ void hybrid_ping_kernel(ColdPing* p, uint32_t base, int iters) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int i = 1; i <= iters; ++i) {
        const uint32_t target = base + uint32_t(i);
        p->payload = target;
        __threadfence_system();
        st_release_sys_u32(&p->req, target);
        while (ld_acquire_sys_u32(&p->ack) < target) __nanosleep(32);
    }
    __threadfence_system();
}

}  // namespace

bool hybrid_plan_alloc(HybridColdPlan& plan, int max_tasks, int max_entries,
                       cudaStream_t stream, std::string& err) {
    (void)stream;
    try {
        if (max_tasks < 0 || max_tasks > kColdMaxTasks)
            throw std::runtime_error("hybrid_plan_alloc: max_tasks out of range");
        if (max_entries < 0 || max_entries > kColdMaxEntries)
            throw std::runtime_error("hybrid_plan_alloc: max_entries out of range");
        plan = HybridColdPlan{};
        const size_t ne = std::max(1, max_entries);
        CITRUS_CUDA_TRY(cudaMalloc(&plan.d_task_offset, size_t(max_tasks + 1) * sizeof(int32_t)));
        CITRUS_CUDA_TRY(cudaMalloc(&plan.d_entry_expert, ne * sizeof(int32_t)));
        CITRUS_CUDA_TRY(cudaMalloc(&plan.d_entry_token, ne * sizeof(int32_t)));
        CITRUS_CUDA_TRY(cudaMalloc(&plan.d_entry_orig, ne * sizeof(int32_t)));
        CITRUS_CUDA_TRY(cudaMalloc(&plan.d_entry_weight_bits, ne * sizeof(uint32_t)));
        plan.d_task_offset_cap = max_tasks + 1;
        plan.d_entry_cap = int(ne);
        return true;
    } catch (const std::exception& ex) {
        plan.n_tasks = 0;
        plan.n_entries = 0;
        err = ex.what();
        return false;
    }
}

bool hybrid_plan_upload(HybridColdPlan& plan, int T, int mode,
                        const std::vector<int>& task_offset,
                        const std::vector<int>& entry_expert,
                        const std::vector<int>& entry_token,
                        const std::vector<int>& entry_orig,
                        const std::vector<float>& entry_weight,
                        cudaStream_t stream, std::string& err) {
    try {
        if (task_offset.size() < 2 || int(task_offset.size()) > plan.d_task_offset_cap)
            throw std::runtime_error("hybrid_plan_upload: task_offset size out of range");
        const int n_tasks = int(task_offset.size()) - 1;
        const int n_entries = int(entry_expert.size());
        if (n_entries > plan.d_entry_cap || n_entries < 0)
            throw std::runtime_error("hybrid_plan_upload: entry count out of range");
        if (int(entry_token.size()) != n_entries || int(entry_orig.size()) != n_entries ||
            int(entry_weight.size()) != n_entries)
            throw std::runtime_error("hybrid_plan_upload: entry array size mismatch");
        if (task_offset[0] != 0 || task_offset.back() != n_entries)
            throw std::runtime_error("hybrid_plan_upload: task_offset endpoints invalid");
        plan.n_tasks = n_tasks;
        plan.n_entries = n_entries;
        plan.T = T;
        plan.mode = mode;
        std::vector<int32_t> off32(task_offset.begin(), task_offset.end());
        std::vector<int32_t> ex32(entry_expert.begin(), entry_expert.end());
        std::vector<int32_t> tok32(entry_token.begin(), entry_token.end());
        std::vector<int32_t> orig32(entry_orig.begin(), entry_orig.end());
        std::vector<uint32_t> w32(static_cast<size_t>(n_entries), 0u);
        for (int i = 0; i < n_entries; ++i) std::memcpy(&w32[i], &entry_weight[i], 4);
        CITRUS_CUDA_TRY(cudaMemcpyAsync(plan.d_task_offset, off32.data(),
                                        off32.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (n_entries > 0) {
            CITRUS_CUDA_TRY(cudaMemcpyAsync(plan.d_entry_expert, ex32.data(),
                                            w32.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CITRUS_CUDA_TRY(cudaMemcpyAsync(plan.d_entry_token, tok32.data(),
                                            w32.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CITRUS_CUDA_TRY(cudaMemcpyAsync(plan.d_entry_orig, orig32.data(),
                                            w32.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CITRUS_CUDA_TRY(cudaMemcpyAsync(plan.d_entry_weight_bits, w32.data(),
                                            w32.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        }
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

bool hybrid_plan_init(HybridColdPlan& plan, int T, int mode,
                      const std::vector<int>& task_offset,
                      const std::vector<int>& entry_expert,
                      const std::vector<int>& entry_token,
                      const std::vector<int>& entry_orig,
                      const std::vector<float>& entry_weight,
                      cudaStream_t stream, std::string& err) {
    const int n_tasks = task_offset.size() >= 2 ? int(task_offset.size()) - 1 : 0;
    const int n_entries = int(entry_expert.size());
    if (task_offset.size() < 2 || task_offset.size() > size_t(kColdMaxTasks + 1) ||
        n_entries > kColdMaxEntries || n_entries < 0 ||
        int(entry_token.size()) != n_entries || int(entry_orig.size()) != n_entries ||
        int(entry_weight.size()) != n_entries) {
        err = "hybrid_plan_init: schedule out of range";
        return false;
    }
    if (!hybrid_plan_alloc(plan, std::max(n_tasks, 0), std::max(n_entries, 1), stream, err))
        return false;
    return hybrid_plan_upload(plan, T, mode, task_offset, entry_expert, entry_token,
                              entry_orig, entry_weight, stream, err);
}

void hybrid_plan_free(HybridColdPlan& plan) {
    auto cf = [](auto*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    cf(plan.d_task_offset);
    cf(plan.d_entry_expert);
    cf(plan.d_entry_token);
    cf(plan.d_entry_orig);
    cf(plan.d_entry_weight_bits);
    plan.n_tasks = 0;
    plan.n_entries = 0;
    plan.d_task_offset_cap = 0;
    plan.d_entry_cap = 0;
}

bool hybrid_signal_launch(const ColdDoorbell* doorbell_dev, const HybridColdPlan& plan,
                          const float* x_dev, cudaStream_t stream, std::string& err) {
    try {
        if (doorbell_dev == nullptr) throw std::runtime_error("null doorbell_dev");
        hybrid_signal_kernel<<<1, 256, 0, stream>>>(
            const_cast<ColdDoorbell*>(doorbell_dev), plan.d_task_offset, plan.d_entry_expert,
            plan.d_entry_token, plan.d_entry_orig, plan.d_entry_weight_bits, x_dev,
            plan.T, plan.mode, plan.n_tasks, plan.n_entries);
        CITRUS_CUDA_TRY(cudaGetLastError());
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

bool hybrid_wait_launch(const ColdDoorbell* doorbell_dev, int n_tasks,
                        cudaStream_t stream, std::string& err) {
    try {
        if (doorbell_dev == nullptr) throw std::runtime_error("null doorbell_dev");
        hybrid_wait_kernel<<<1, 1, 0, stream>>>(const_cast<ColdDoorbell*>(doorbell_dev), n_tasks);
        CITRUS_CUDA_TRY(cudaGetLastError());
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

bool hybrid_signal_dev_launch(const ColdDoorbell* doorbell_dev, const HybridDevDesc& desc,
                              const float* x_dev, cudaStream_t stream, std::string& err) {
    try {
        if (doorbell_dev == nullptr) throw std::runtime_error("null doorbell_dev");
        if (desc.n_cold == nullptr) throw std::runtime_error("null n_cold");
        hybrid_signal_dev_kernel<<<1, 256, 0, stream>>>(
            const_cast<ColdDoorbell*>(doorbell_dev), desc, x_dev);
        CITRUS_CUDA_TRY(cudaGetLastError());
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

bool hybrid_wait_dev_launch(const ColdDoorbell* doorbell_dev, const int32_t* n_cold_dev,
                            int mode, cudaStream_t stream, std::string& err) {
    try {
        if (doorbell_dev == nullptr) throw std::runtime_error("null doorbell_dev");
        if (n_cold_dev == nullptr) throw std::runtime_error("null n_cold_dev");
        hybrid_wait_dev_kernel<<<1, 1, 0, stream>>>(
            const_cast<ColdDoorbell*>(doorbell_dev), n_cold_dev, mode);
        CITRUS_CUDA_TRY(cudaGetLastError());
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

bool hybrid_ping_launch(const ColdPing* ping_dev, uint32_t base_seq, int iters,
                        cudaStream_t stream, std::string& err) {
    try {
        if (ping_dev == nullptr) throw std::runtime_error("null ping_dev");
        hybrid_ping_kernel<<<1, 1, 0, stream>>>(const_cast<ColdPing*>(ping_dev), base_seq, iters);
        CITRUS_CUDA_TRY(cudaGetLastError());
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

}  // namespace q4
