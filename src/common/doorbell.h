#pragma once
// CitrusMaxima mapped-pinned lock-free GPU<->CPU doorbell layout.
// Compatible with both host C++20 (std::atomic_ref acquire/release) and CUDA
// device code (__threadfence_system + system-scope atomics).

#include <cstddef>
#include <cstdint>

namespace q4 {

// Prefill chunks up to M=2048 route up to T*8 = 16384 (token,expert)
// entries. Cold routes are grouped per expert on device (<= 16 entries/task)
// and at most 256 unique experts/layer exist, so task descriptors stay <=
// 256 + 16384/16 = 1280 (2048 with margin).
constexpr int kColdMaxTasks = 2048;
constexpr int kColdMaxEntries = 16384;
constexpr int kColdMaxTokens = 2048;
constexpr int kColdHidden = 2048;
// P2c split INT8-VNNI cold path: each M=1 cold entry expands into 8 independent
// gate/up 128-row H-blocks plus 7 down output chunks (16 128-row blocks split
// as 3,2,2,2,2,2,3) executed cooperatively by all 7 pinned workers.
constexpr int kColdSplitGateBlocks = 4;
constexpr int kColdSplitSubTasks = 15;  // 8 gate/up + 7 down
constexpr int kColdSplitDownChunks = 7;
constexpr int kColdMaxSplitTasks = kColdMaxEntries * kColdSplitSubTasks;
// 4-slot generation ring: consecutive layers always use different counters and
// job descriptors, so a preempted worker from layer L can never fetch_add a
// reset next_task / done_tasks belonging to layer L+1 (ABA impossible).
constexpr int kColdRingSlots = 4;
constexpr int kColdRingMask = kColdRingSlots - 1;

enum ColdMode : int32_t {
    kColdModeDirectExl3 = 0,
    kColdModeInt8Vnni = 1,
    kColdModeInt8VnniSplit = 2,  // split INT8 path (job arrays, 15 subtasks/entry)
    kColdModeDirectSingle = 3,   // direct EXL3 one entry per task (job arrays)
    kColdModeFp16 = 4,           // Phase 7B-2d2: row-major FP16 GGUF experts (task arrays)
    kColdModeFp16Split = 5,      // Wave 8B I2: 15-subtask cooperative FP16 GGUF experts
};
// Wave 7B: high-bit mode flag. When set on the INT8-VNNI cold modes, x_host
// carries IEEE binary16 values (kColdHidden halves per token, half the PCIe
// bytes) instead of FP32 floats. The low byte keeps the base mode.
constexpr int kColdModeXhostFp16 = 1 << 8;
// Wave 7B: when set on an EXL3 INT8 cold mode, the CPU workers write the
// weighted expert partial to partial_host as IEEE binary16 (kColdHidden
// halves per route, half the PCIe bytes read by the GPU combine).
constexpr int kColdModeOutFp16 = 1 << 9;
constexpr int kColdModeBaseMask = 0xFF;

// One generation's cold-job state. done_tasks/next_task are on their own
// cache lines to avoid false sharing between GPU signal and CPU workers.
struct alignas(64) ColdSlot {
    alignas(64) uint32_t done_tasks;
    alignas(64) uint32_t next_task;
    int32_t n_tasks;
    int32_t mode;
    int32_t n_entries;
    int32_t _pad;
    int32_t task_offset[kColdMaxTasks + 1];
    int32_t entry_expert[kColdMaxEntries];
    int32_t entry_token[kColdMaxEntries];
    int32_t entry_orig[kColdMaxEntries];
    uint32_t entry_weight_bits[kColdMaxEntries];
    // ---- P2c device-bucketized cold jobs (int8 split / direct single) ----
    // job_* arrays are indexed by job id (0..n_entries-1). For
    // kColdModeInt8VnniSplit, task idx t maps to job = t / 15, op = t % 15
    // (op 0..3: gate 128-row block; 4..7: up 128-row block; 8..14: down chunk).
    // For kColdModeDirectSingle, task idx is the job id.
    int32_t job_expert[kColdMaxEntries];  // global cold-pool slot
    int32_t job_token[kColdMaxEntries];
    int32_t job_orig[kColdMaxEntries];
    uint32_t job_weight_bits[kColdMaxEntries];
    int32_t job_phase1_done[kColdMaxEntries];
    int32_t job_phase2_ready[kColdMaxEntries];
};

struct alignas(64) ColdDoorbell {
    alignas(64) uint32_t ring_seq;
    ColdSlot slots[kColdRingSlots];
    alignas(16) float x_host[kColdMaxTokens * kColdHidden];
    alignas(16) float partial_host[kColdMaxEntries * kColdHidden];
    // Per-job split scratch (written by workers into mapped host memory).
    float split_g[kColdMaxEntries * 512];
    float split_u[kColdMaxEntries * 512];
    float split_xd[kColdMaxEntries * 512];
};
static_assert(offsetof(ColdDoorbell, partial_host) % 16 == 0,
              "ColdDoorbell::partial_host must be 16B aligned for float4 device loads");
static_assert(offsetof(ColdSlot, next_task) % 64 == 0,
              "ColdSlot::next_task must be cache-line aligned");
static_assert(sizeof(ColdDoorbell) < (1u << 28), "ColdDoorbell unexpectedly large");

// Exact mapped-pinned ABI contract shared between the host C++20 workers and
// CUDA device kernels. These compile in both the host and CUDA device passes
// of nvcc (and in the plain g++ host TU); any sizeof/offsetof divergence or
// accidental field reorder fails the build immediately.
static_assert(sizeof(ColdSlot) == 663680, "ColdSlot size ABI mismatch");
static_assert(alignof(ColdSlot) == 64, "ColdSlot alignment ABI mismatch");
static_assert(offsetof(ColdSlot, done_tasks) == 0, "ColdSlot::done_tasks offset mismatch");
static_assert(offsetof(ColdSlot, next_task) == 64, "ColdSlot::next_task offset mismatch");
static_assert(offsetof(ColdSlot, n_tasks) == 68, "ColdSlot::n_tasks offset mismatch");
static_assert(offsetof(ColdSlot, mode) == 72, "ColdSlot::mode offset mismatch");
static_assert(offsetof(ColdSlot, n_entries) == 76, "ColdSlot::n_entries offset mismatch");
static_assert(offsetof(ColdSlot, task_offset) == 84, "ColdSlot::task_offset offset mismatch");
static_assert(offsetof(ColdSlot, entry_expert) == 8280, "ColdSlot::entry_expert offset mismatch");
static_assert(offsetof(ColdSlot, entry_token) == 73816, "ColdSlot::entry_token offset mismatch");
static_assert(offsetof(ColdSlot, entry_orig) == 139352, "ColdSlot::entry_orig offset mismatch");
static_assert(offsetof(ColdSlot, entry_weight_bits) == 204888,
              "ColdSlot::entry_weight_bits offset mismatch");
static_assert(offsetof(ColdSlot, job_expert) == 270424, "ColdSlot::job_expert offset mismatch");
static_assert(offsetof(ColdSlot, job_token) == 335960, "ColdSlot::job_token offset mismatch");
static_assert(offsetof(ColdSlot, job_orig) == 401496, "ColdSlot::job_orig offset mismatch");
static_assert(offsetof(ColdSlot, job_weight_bits) == 467032,
              "ColdSlot::job_weight_bits offset mismatch");
static_assert(offsetof(ColdSlot, job_phase1_done) == 532568,
              "ColdSlot::job_phase1_done offset mismatch");
static_assert(offsetof(ColdSlot, job_phase2_ready) == 598104,
              "ColdSlot::job_phase2_ready offset mismatch");
static_assert(sizeof(ColdDoorbell) == 254313024, "ColdDoorbell size ABI mismatch");
static_assert(alignof(ColdDoorbell) == 64, "ColdDoorbell alignment ABI mismatch");
static_assert(offsetof(ColdDoorbell, ring_seq) == 0, "ColdDoorbell::ring_seq offset mismatch");
static_assert(offsetof(ColdDoorbell, slots) == 64, "ColdDoorbell::slots offset mismatch");
static_assert(offsetof(ColdDoorbell, x_host) == 2654784, "ColdDoorbell::x_host offset mismatch");
static_assert(offsetof(ColdDoorbell, partial_host) == 19432000,
              "ColdDoorbell::partial_host offset mismatch");
static_assert(offsetof(ColdDoorbell, split_g) == 153649728,
              "ColdDoorbell::split_g offset mismatch");
static_assert(offsetof(ColdDoorbell, split_u) == 187204160,
              "ColdDoorbell::split_u offset mismatch");
static_assert(offsetof(ColdDoorbell, split_xd) == 220758592,
              "ColdDoorbell::split_xd offset mismatch");

// Standalone mapped-pinned ping-pong block for doorbell round-trip latency.
struct alignas(64) ColdPing {
    alignas(64) uint32_t req;
    uint32_t payload;
    alignas(64) uint32_t ack;
};

}  // namespace q4
