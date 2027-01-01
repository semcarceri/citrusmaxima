#pragma once
// KV-only CUDA VMM arena for the Mistral 5 Nano (NemoChonk) target KV and
// target indexer caches.
//
// Phase M5-5: reserve a virtual address range for the full max_ctx (up to
// 204,800 tokens) and lazily create/map 2 MiB-aligned physical chunks only as
// the active context grows. Physical accounting is therefore proportional to
// nctx (not max_ctx), which recovers expert hot-cache VRAM at short/mid
// context and makes 200K context fit without precision compromises.
//
// This arena is KV-only: the entity-slot layout of the expert pool
// (slot_bytes = 2,703,360 B, not 2 MiB aligned) is intentionally NOT VMM.
//
// Plain mode (`use_vmm=false`) keeps the legacy single cudaMalloc slab per
// array so small-max-ctx runs (<=16K, verification parity) have identical
// allocation size/layout to the pre-M5-5 engine.
//
// This header is safe to include from nvcc translation units; only the C++
// implementation includes <cuda.h>.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace m5 {

class M5KvVmm {
public:
    M5KvVmm();
    ~M5KvVmm();
    M5KvVmm(const M5KvVmm&) = delete;
    M5KvVmm& operator=(const M5KvVmm&) = delete;

    // Initialise an arena for `n_layers` arrays of [max_ctx][row_bytes].
    // use_vmm=false: one legacy cudaMalloc slab of n_layers*max_ctx*row_bytes.
    // use_vmm=true : reserve aligned VA for all layers and map enough 2 MiB
    //                chunks to cover `initial_tokens` rows per layer (0 =
    //                reserve-only, no physical memory until ensure_tokens).
    bool init(int max_ctx, int n_layers, size_t row_bytes, bool use_vmm,
              int initial_tokens, std::string& err);

    // Create/map further chunks so at least `tokens` rows per layer are
    // physically backed. No-op in plain mode or when already covered.
    // On failure rolls back any chunks created by this call and returns false.
    bool ensure_tokens(int tokens, std::string& err);

    // Free all chunks/handles/VA (safe to call multiple times / in dtor).
    void reset();

    // Number of token rows per layer currently fully backed by physical chunks.
    int covered_tokens() const;
    // Additional physical bytes that ensure_tokens(tokens) would map.
    size_t bytes_to_map(int tokens) const;
    size_t mapped_bytes() const;
    size_t reserved_va_bytes() const;
    int max_ctx() const;
    int n_layers() const;
    size_t row_bytes() const;
    bool vmm_active() const;
    void* layer_ptr(int layer) const;

    // Zero all currently mapped bytes (or the legacy slab in plain mode).
    bool zero_mapped(std::string& err);

    // Copy the first `nctx` rows of every layer between device and a host
    // buffer with layer stride `host_layer_stride_bytes` (the server keeps the
    // legacy [layer][max_ctx][row] host pinned layout). Slicing to nctx avoids
    // transferring full max_ctx (1.5-2.4 GiB) on every module swap.
    bool copy_out_layers(void* host_dst, size_t host_layer_stride_bytes, int nctx,
                         std::string& err);
    bool copy_in_layers(const void* host_src, size_t host_layer_stride_bytes, int nctx,
                        std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace m5
