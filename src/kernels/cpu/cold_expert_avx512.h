#pragma once
// CitrusMaxima CPU cold-expert engine (AVX-512) + lock-free atomic doorbell.
// 7 persistent worker threads pinned to physical cores 1..7; physical core 0
// is left exclusively for the GPU/CUDA runtime.

#include "common/doorbell.h"
#include "format/model.h"

#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

// Pre-decoded INT8-VNNI storage uses per-128-element blocks: symmetric fp16
// weight scales, int16 per-(output row, block) sums, packed signed int8 weights.
constexpr int kInt8BlockElements = 128;
constexpr size_t kInt8WeightBytesPerExpert = 3ull * 2048ull * 512ull;  // 3,145,728 B
constexpr size_t kInt8MetaEntriesPerExpert = 3ull * (2048ull * 512ull) / 128ull;  // 24,576
// weights + fp16 weight scales + int16 block row sums = 3,244,032 B/expert.
constexpr size_t kInt8ExpertBytes =
    kInt8WeightBytesPerExpert + kInt8MetaEntriesPerExpert * (sizeof(uint16_t) + sizeof(int16_t));
// Phase 7B-2d2: row-major FP16 GGUF cold expert (gate [512][2048], up
// [512][2048], down [2048][512]) = 3,145,728 elements = 6,291,456 B/expert.
constexpr int kFp16ExpertElems = 3 * 512 * 2048;
constexpr size_t kFp16ExpertBytes = size_t(kFp16ExpertElems) * sizeof(uint16_t);

struct ColdExpertEngine;

// Pins calling thread to the first logical CPU whose topology core_id == core.
bool cold_pin_thread_to_core(int core);

// Allocates the mapped-pinned doorbell (cudaHostAllocMapped), spawns and pins
// the 7 worker threads, and optionally pre-decodes all 256 Layer-0 experts
// into per-row signed INT8 (~3.15 MB/expert) with row sums.
bool cold_engine_init(ColdExpertEngine*& engine, const Layer0Model& model,
                      bool prepare_int8, std::string& err);

// Full-model pooled variant: `experts` is an externally owned array of
// `n_slots` ExpertHost views (used by the direct EXL3 CPU path), and the
// optional INT8-VNNI pool pointers are externally owned arrays with stride
// kInt8WeightBytesPerExpert / kInt8MetaEntriesPerExpert per slot (one slot per
// (layer, cold expert), already packed by the 40-layer loader). The engine
// never frees these pools. `entry_expert` in the doorbell is a pool slot.
bool cold_engine_init_pool(ColdExpertEngine*& engine, const ExpertHost* experts, int n_slots,
                           const int8_t* int8_weights, const uint16_t* int8_wscales,
                           const int16_t* int8_rowsums, bool int8_ready, std::string& err);

// ---- Phase 5E: optional MTP layer-40 experts (256, all cold) ----
// Trunk layers 0..39 occupy slots [0, trunk_slots) with trunk_slots =
// 40 * cold_per_layer. The MTP block's 256 routed experts (K=4, identical
// 3x2048x512 shapes) are appended at slots [trunk_slots, trunk_slots + 256)
// inside the same MADV_HUGEPAGE pinned INT8 arena, served by the exact same
// 7 AVX-512 VNNI workers and doorbell (zero extra threads, zero extra VRAM).
constexpr int kColdTrunkLayers = 40;
constexpr int kColdMtpLayer = 40;
constexpr int kColdMtpExperts = 256;
constexpr size_t kColdMtpInt8Bytes = size_t(kColdMtpExperts) * kInt8ExpertBytes;  // 792.0 MiB

// Extended pooled initializer. n_slots must equal trunk_slots + mtp_slots;
// mtp_slots is 0 (MTP disabled) or kColdMtpExperts (256). The Layer-40 slot
// for expert e is trunk_slots + e. cold_engine_init_pool() is the
// backward-compatible wrapper with mtp_slots = 0.
bool cold_engine_init_pool_ext(ColdExpertEngine*& engine, const ExpertHost* experts, int n_slots,
                               const int8_t* int8_weights, const uint16_t* int8_wscales,
                               const int16_t* int8_rowsums, bool int8_ready, int trunk_slots,
                               int mtp_slots, std::string& err);

// Phase 7B-2d2: same pooled initializer with the optional row-major FP16
// expert pool (`fp16_weights` has n_slots * kFp16ExpertElems uint16 values:
// gate [512][2048], up [512][2048], down [2048][512] per slot, externally
// owned). EXL3 INT8/VNNI behaviour is unchanged; the FP16 pool is only used
// by kColdModeFp16 tasks.
bool cold_engine_init_pool_fp16_ext(ColdExpertEngine*& engine, const ExpertHost* experts,
                                    int n_slots, const int8_t* int8_weights,
                                    const uint16_t* int8_wscales, const int16_t* int8_rowsums,
                                    bool int8_ready, const uint16_t* fp16_weights,
                                    int trunk_slots, int mtp_slots, std::string& err);

// Packs n_experts MTP layer-40 experts (K=4) into the external INT8 pool at
// slots [mtp_slot_base, mtp_slot_base + n_experts); pool_* point at the arena
// base shared with the trunk cold experts.
void cold_pack_mtp_experts_int8(const ExpertHost* mtp_experts, int n_experts, int mtp_slot_base,
                                int8_t* pool_weights, uint16_t* pool_scales,
                                int16_t* pool_rowsums);

int cold_engine_total_slots(const ColdExpertEngine* engine);
bool cold_engine_has_mtp_layer(const ColdExpertEngine* engine);
int cold_engine_mtp_slot_base(const ColdExpertEngine* engine);  // -1 when disabled
// Returns the externally owned pooled INT8 weight/metadata pointers backing
// the engine (trunk + optional layer-40 MTP slots share one arena).
void cold_engine_int8_pool(const ColdExpertEngine* engine, int8_t** weights,
                           uint16_t** scales, int16_t** rowsums);
// Maps (layer, cold_slot) to a pool slot: layers 0..39 -> layer*cold_per_layer +
// cold_slot; layer 40 -> mtp_slot_base + cold_slot. Returns -1 when invalid.
int cold_engine_layer_slot(const ColdExpertEngine* engine, int layer, int cold_slot,
                           int cold_per_layer);
void cold_engine_free(ColdExpertEngine*& engine);

ColdDoorbell* cold_engine_doorbell_host(ColdExpertEngine* engine);
ColdDoorbell* cold_engine_doorbell_dev(ColdExpertEngine* engine);
float* cold_engine_x_host(ColdExpertEngine* engine);
float* cold_engine_partial_host(ColdExpertEngine* engine);
float* cold_engine_x_dev(ColdExpertEngine* engine);
float* cold_engine_partial_dev(ColdExpertEngine* engine);

// Arms workers (all spin on mapped-pinned ring_seq with C++ std::atomic acquire)
// and waits until all 7 acknowledge before returning; disarm parks them on a
// condvar so they do not steal CPU outside benchmark phases.
void cold_engine_arm(ColdExpertEngine* engine);
void cold_engine_disarm(ColdExpertEngine* engine);
void cold_engine_set_x_host(ColdExpertEngine* engine, const float* x, int T);

// No-sync host submit: writes descriptors, resets counters, increments ring_seq
// with std::memory_order_release. Caller later polls completion (or uses the
// blocking helper). Zero cudaStreamSynchronize anywhere.
void cold_engine_submit_host(ColdExpertEngine* engine,
                             const std::vector<int>& task_offset,
                             const std::vector<int>& entry_expert,
                             const std::vector<int>& entry_token,
                             const std::vector<int>& entry_orig,
                             const std::vector<float>& entry_weight,
                             int mode);
void cold_engine_wait_done(ColdExpertEngine* engine, int n_tasks);
void cold_engine_run_host(ColdExpertEngine* engine, const float* x, int T,
                          const std::vector<int>& task_offset,
                          const std::vector<int>& entry_expert,
                          const std::vector<int>& entry_token,
                          const std::vector<int>& entry_orig,
                          const std::vector<float>& entry_weight,
                          int mode);

// Parallel cold-pool repack support for dynamic hot-expert swaps. While the
// worker threads are armed, cold_engine_repack_async queues n_jobs EXL3 -> INT8
// repacks across all 7 pinned workers (each expert split into 24 independent
// output-tile chunks); cold_engine_repack_wait blocks until every chunk and
// worker has acknowledged. If workers are not armed, the repack runs inline on
// the calling thread and async returns false. `slot` is the global cold-pool
// slot (layer * cold_per_layer + cold_slot).
struct ColdRepackJob {
    const ExpertHost* expert = nullptr;
    int slot = -1;
};
bool cold_engine_repack_async(ColdExpertEngine* engine, const ColdRepackJob* jobs, int n_jobs);
void cold_engine_repack_wait(ColdExpertEngine* engine);

// Mapped-pinned ping block for GPU<->CPU round-trip latency measurement.
bool cold_ping_init(ColdPing** host_ptr, ColdPing** dev_ptr, std::string& err);
void cold_ping_free(ColdPing* host_ptr);

// Exhaustively compares the vectorized AVX-512 decode against the exact host
// mul1 codebook for all 65536 16-bit states; returns mismatch count.
int cold_validate_mul1_cpu();

// Full-model loader support: pre-decode one 4-bit routed expert into the
// per-128-block INT8-VNNI layout used by the cold engine. out_weights has
// kInt8WeightBytesPerExpert bytes, out_scales and out_rowsums each have
// kInt8MetaEntriesPerExpert entries (16-bit). Thread-safe (read-only LUTs).
void cold_pack_expert_int8(const ExpertHost& ex, int8_t* out_weights,
                           uint16_t* out_scales, int16_t* out_rowsums);

// Phase 7B GGUF loader support: pre-decode one raw GGUF routed expert
// (gate/up [512 x 2048], down [2048 x 512] block-quantized rows) into the exact
// per-128-block INT8-VNNI layout above. `gguf_dequant_row` is applied per row,
// then the normalized FWHT128 is applied on both the input 128-blocks and the
// output 128-row groups (H*W*H) so the existing suh=svh=ones cold engine
// forward evaluates the exact dequantized GGUF linear. out_* have the same
// pool strides as cold_pack_expert_int8 (kInt8WeightBytesPerExpert /
// kInt8MetaEntriesPerExpert). Thread-safe (no shared mutable state).
void cold_pack_expert_fp32_int8(uint32_t gate_type, uint32_t up_type, uint32_t down_type,
                                const uint8_t* gate_raw, const uint8_t* up_raw,
                                const uint8_t* down_raw, int8_t* out_weights,
                                uint16_t* out_scales, int16_t* out_rowsums);

// Phase 7B-2d2: dequantize one raw GGUF routed expert (gate/up [512 x 2048],
// down [2048 x 512] block-quantized rows) directly to row-major IEEE FP16
// (gate, up, down contiguous = kFp16ExpertElems uint16 values) for the
// AVX-512 FP16->FP32 cold path. Thread-safe (no shared mutable state).
void cold_pack_expert_fp16(uint32_t gate_type, uint32_t up_type, uint32_t down_type,
                           const uint8_t* gate_raw, const uint8_t* up_raw,
                           const uint8_t* down_raw, uint16_t* out_fp16);


}  // namespace q4
