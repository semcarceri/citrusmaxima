#include "m5/m5_kv_vmm.h"

#include <cuda.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace m5 {
namespace {

bool cu_ok(CUresult r, const char* what, std::string& err) {
    if (r == CUDA_SUCCESS) return true;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    err = std::string("m5_kv_vmm: ") + what + ": " + (s ? s : "unknown") +
          " (CUresult=" + std::to_string(int(r)) + ")";
    return false;
}

uint64_t align_up_u64(uint64_t v, uint64_t a) {
    if (a == 0) return v;
    return ((v + a - 1) / a) * a;
}

constexpr uint64_t kMinChunkBytes = 2ull << 20;  // 2 MiB

}  // namespace

struct M5KvVmm::Impl {
    bool use_vmm = false;
    int max_ctx = 0;
    int n_layers = 0;
    size_t row_bytes = 0;
    uint64_t chunk = kMinChunkBytes;
    uint64_t layer_stride = 0;
    uint64_t total_va = 0;
    int chunks_per_layer = 0;
    int mapped_chunks = 0;
    CUdeviceptr va = 0;
    CUmemAllocationProp prop{};
    std::vector<CUmemGenericAllocationHandle> handles;  // [layer][chunk]
    void* plain_base = nullptr;
    uint64_t plain_bytes = 0;

    bool active() const { return use_vmm ? (va != 0) : (plain_base != nullptr); }

    void unmap_chunk_or_die(int layer, int chunk_idx) {
        if (!use_vmm || va == 0) return;
        CUmemGenericAllocationHandle& h =
            handles[size_t(layer) * size_t(chunks_per_layer) + size_t(chunk_idx)];
        if (!h) return;
        const CUdeviceptr addr =
            va + uint64_t(layer) * layer_stride + uint64_t(chunk_idx) * chunk;
        (void)cuMemUnmap(addr, size_t(chunk));
        (void)cuMemRelease(h);
        h = 0;
    }

    void reset_impl() {
        if (use_vmm) {
            if (va != 0) {
                for (int c = 0; c < mapped_chunks; ++c) {
                    for (int li = 0; li < n_layers; ++li) unmap_chunk_or_die(li, c);
                }
                // Defensive cleanup in case a partial chunk left handles set.
                for (auto& h : handles) {
                    if (h) {
                        (void)cuMemRelease(h);
                        h = 0;
                    }
                }
                (void)cuMemAddressFree(va, size_t(total_va));
                va = 0;
            }
            handles.clear();
            mapped_chunks = 0;
        }
        if (plain_base) {
            (void)cudaFree(plain_base);
            plain_base = nullptr;
        }
        plain_bytes = 0;
    }
};

M5KvVmm::M5KvVmm() : impl_(new Impl) {}
M5KvVmm::~M5KvVmm() { impl_->reset_impl(); }

void M5KvVmm::reset() { impl_->reset_impl(); }

bool M5KvVmm::init(int max_ctx, int n_layers, size_t row_bytes, bool use_vmm,
                   int initial_tokens, std::string& err) {
    impl_->reset_impl();
    if (max_ctx <= 0 || n_layers <= 0 || row_bytes == 0) {
        err = "m5_kv_vmm: invalid geometry";
        return false;
    }
    impl_->max_ctx = max_ctx;
    impl_->n_layers = n_layers;
    impl_->row_bytes = row_bytes;
    impl_->use_vmm = use_vmm;
    if (!use_vmm) {
        const uint64_t layer_bytes = uint64_t(max_ctx) * uint64_t(row_bytes);
        const uint64_t total = layer_bytes * uint64_t(n_layers);
        void* p = nullptr;
        const cudaError_t ce = cudaMalloc(&p, size_t(total));
        if (ce != cudaSuccess) {
            err = std::string("m5_kv_vmm: cudaMalloc failed: ") +
                  cudaGetErrorString(ce);
            return false;
        }
        impl_->plain_base = p;
        impl_->plain_bytes = total;
        impl_->layer_stride = layer_bytes;
        impl_->total_va = total;
        impl_->chunks_per_layer = 0;
        impl_->mapped_chunks = 0;
        return true;
    }
    CUresult r = cuInit(0);
    if (!cu_ok(r, "cuInit", err)) return false;
    CUcontext cur = nullptr;
    r = cuCtxGetCurrent(&cur);
    if (!cu_ok(r, "cuCtxGetCurrent", err)) return false;
    if (!cur) {
        const cudaError_t ce = cudaFree(0);
        if (ce != cudaSuccess) {
            err = std::string("m5_kv_vmm: cudaFree(0) context init failed: ") +
                  cudaGetErrorString(ce);
            return false;
        }
        r = cuCtxGetCurrent(&cur);
        if (!cu_ok(r, "cuCtxGetCurrent", err)) return false;
        if (!cur) {
            err = "m5_kv_vmm: no current CUDA context";
            return false;
        }
    }
    int dev = 0;
    const cudaError_t de = cudaGetDevice(&dev);
    if (de != cudaSuccess) {
        err = std::string("m5_kv_vmm: cudaGetDevice failed: ") +
              cudaGetErrorString(de);
        return false;
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
    uint64_t gran = 0;
    r = cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (!cu_ok(r, "cuMemGetAllocationGranularity", err)) return false;
    if (gran == 0) gran = kMinChunkBytes;
    const uint64_t chunk = align_up_u64(std::max<uint64_t>(kMinChunkBytes, gran), gran);
    if (chunk % gran != 0) {
        err = "m5_kv_vmm: driver granularity is not compatible with 2 MiB chunks";
        return false;
    }
    const uint64_t layer_bytes = uint64_t(max_ctx) * uint64_t(row_bytes);
    const uint64_t layer_stride = align_up_u64(layer_bytes, chunk);
    const uint64_t total_va = layer_stride * uint64_t(n_layers);
    if (layer_stride / chunk > uint64_t(1 << 30)) {
        err = "m5_kv_vmm: chunk count overflow";
        return false;
    }
    CUdeviceptr va = 0;
    r = cuMemAddressReserve(&va, size_t(total_va), size_t(chunk), 0, 0);
    if (!cu_ok(r, "cuMemAddressReserve", err)) return false;
    impl_->prop = prop;
    impl_->chunk = chunk;
    impl_->layer_stride = layer_stride;
    impl_->total_va = total_va;
    impl_->va = va;
    impl_->chunks_per_layer = int(layer_stride / chunk);
    impl_->mapped_chunks = 0;
    impl_->handles.assign(size_t(impl_->chunks_per_layer) * size_t(n_layers), 0);
    if (initial_tokens > 0) {
        if (!ensure_tokens(initial_tokens, err)) {
            impl_->reset_impl();
            return false;
        }
    }
    return true;
}

bool M5KvVmm::ensure_tokens(int tokens, std::string& err) {
    Impl& I = *impl_;
    if (!I.active()) {
        err = "m5_kv_vmm: arena not initialised";
        return false;
    }
    if (tokens <= 0) return true;
    if (tokens > I.max_ctx) tokens = I.max_ctx;
    if (!I.use_vmm) return true;  // plain slab is fully backed
    const uint64_t need_bytes = uint64_t(tokens) * uint64_t(I.row_bytes);
    int needed = int((need_bytes + I.chunk - 1) / I.chunk);
    if (needed > I.chunks_per_layer) needed = I.chunks_per_layer;
    if (needed <= I.mapped_chunks) return true;

    CUmemAccessDesc desc{};
    desc.location = I.prop.location;
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    for (int c = I.mapped_chunks; c < needed; ++c) {
        std::vector<CUmemGenericAllocationHandle> created;
        created.reserve(size_t(I.n_layers));
        bool ok = true;
        for (int li = 0; li < I.n_layers && ok; ++li) {
            CUmemGenericAllocationHandle h = 0;
            CUresult r = cuMemCreate(&h, size_t(I.chunk), &I.prop, 0);
            if (r != CUDA_SUCCESS) {
                cu_ok(r, "cuMemCreate", err);
                ok = false;
                break;
            }
            const CUdeviceptr addr =
                I.va + uint64_t(li) * I.layer_stride + uint64_t(c) * I.chunk;
            r = cuMemMap(addr, size_t(I.chunk), 0, h, 0);
            if (r != CUDA_SUCCESS) {
                cu_ok(r, "cuMemMap", err);
                (void)cuMemRelease(h);
                ok = false;
                break;
            }
            r = cuMemSetAccess(addr, size_t(I.chunk), &desc, 1);
            if (r != CUDA_SUCCESS) {
                cu_ok(r, "cuMemSetAccess", err);
                (void)cuMemUnmap(addr, size_t(I.chunk));
                (void)cuMemRelease(h);
                ok = false;
                break;
            }
            const cudaError_t ce =
                cudaMemset(reinterpret_cast<void*>(uintptr_t(addr)), 0, size_t(I.chunk));
            if (ce != cudaSuccess) {
                err = std::string("m5_kv_vmm: zero new chunk failed: ") +
                      cudaGetErrorString(ce);
                (void)cuMemUnmap(addr, size_t(I.chunk));
                (void)cuMemRelease(h);
                ok = false;
                break;
            }
            I.handles[size_t(li) * size_t(I.chunks_per_layer) + size_t(c)] = h;
            created.push_back(h);
        }
        if (!ok) {
            // Roll back any layers mapped for this chunk c.
            for (int li = 0; li < int(created.size()); ++li) {
                I.unmap_chunk_or_die(li, c);
            }
            return false;
        }
        I.mapped_chunks = c + 1;
    }
    return true;
}

int M5KvVmm::covered_tokens() const {
    const Impl& I = *impl_;
    if (!I.active()) return 0;
    if (!I.use_vmm) return I.max_ctx;
    if (I.mapped_chunks >= I.chunks_per_layer) return I.max_ctx;
    const uint64_t bytes = uint64_t(I.mapped_chunks) * I.chunk;
    const uint64_t rows = bytes / uint64_t(I.row_bytes);
    return int(std::min<uint64_t>(uint64_t(I.max_ctx), rows));
}

size_t M5KvVmm::bytes_to_map(int tokens) const {
    const Impl& I = *impl_;
    if (!I.active() || !I.use_vmm || tokens <= 0) return 0;
    if (tokens > I.max_ctx) tokens = I.max_ctx;
    const uint64_t need_bytes = uint64_t(tokens) * uint64_t(I.row_bytes);
    int needed = int((need_bytes + I.chunk - 1) / I.chunk);
    if (needed > I.chunks_per_layer) needed = I.chunks_per_layer;
    if (needed <= I.mapped_chunks) return 0;
    return size_t(needed - I.mapped_chunks) * size_t(I.chunk) * size_t(I.n_layers);
}

size_t M5KvVmm::mapped_bytes() const {
    const Impl& I = *impl_;
    if (!I.active()) return 0;
    if (!I.use_vmm) return size_t(I.plain_bytes);
    return size_t(I.mapped_chunks) * size_t(I.chunk) * size_t(I.n_layers);
}

size_t M5KvVmm::reserved_va_bytes() const { return size_t(impl_->total_va); }
int M5KvVmm::max_ctx() const { return impl_->max_ctx; }
int M5KvVmm::n_layers() const { return impl_->n_layers; }
size_t M5KvVmm::row_bytes() const { return impl_->row_bytes; }
bool M5KvVmm::vmm_active() const { return impl_->use_vmm && impl_->va != 0; }

void* M5KvVmm::layer_ptr(int layer) const {
    const Impl& I = *impl_;
    if (!I.active() || layer < 0 || layer >= I.n_layers) return nullptr;
    if (I.use_vmm)
        return reinterpret_cast<void*>(
            uintptr_t(I.va + uint64_t(layer) * I.layer_stride));
    return static_cast<uint8_t*>(I.plain_base) + size_t(layer) * size_t(I.layer_stride);
}

bool M5KvVmm::zero_mapped(std::string& err) {
    Impl& I = *impl_;
    if (!I.active()) return true;
    if (!I.use_vmm) {
        const cudaError_t ce = cudaMemset(I.plain_base, 0, size_t(I.plain_bytes));
        if (ce != cudaSuccess) {
            err = std::string("m5_kv_vmm: plain zero failed: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if (I.mapped_chunks <= 0) return true;
    const size_t bytes = size_t(I.mapped_chunks) * size_t(I.chunk);
    for (int li = 0; li < I.n_layers; ++li) {
        const cudaError_t ce = cudaMemset(layer_ptr(li), 0, bytes);
        if (ce != cudaSuccess) {
            err = std::string("m5_kv_vmm: mapped zero failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool M5KvVmm::copy_out_layers(void* host_dst, size_t host_layer_stride_bytes, int nctx,
                              std::string& err) {
    Impl& I = *impl_;
    if (!I.active()) {
        err = "m5_kv_vmm: copy_out_layers on inactive arena";
        return false;
    }
    if (!host_dst) return true;
    if (nctx < 0) nctx = 0;
    if (nctx > I.max_ctx) nctx = I.max_ctx;
    const size_t bytes = size_t(nctx) * I.row_bytes;
    if (bytes == 0) return true;
    if (I.use_vmm && !ensure_tokens(nctx, err)) return false;
    for (int li = 0; li < I.n_layers; ++li) {
        uint8_t* dst = static_cast<uint8_t*>(host_dst) +
                       size_t(li) * host_layer_stride_bytes;
        const cudaError_t ce =
            cudaMemcpyAsync(dst, layer_ptr(li), bytes, cudaMemcpyDeviceToHost, 0);
        if (ce != cudaSuccess) {
            err = std::string("m5_kv_vmm: copy_out failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    const cudaError_t se = cudaStreamSynchronize(0);
    if (se != cudaSuccess) {
        err = std::string("m5_kv_vmm: copy_out sync failed: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

bool M5KvVmm::copy_in_layers(const void* host_src, size_t host_layer_stride_bytes,
                             int nctx, std::string& err) {
    Impl& I = *impl_;
    if (!I.active()) {
        err = "m5_kv_vmm: copy_in_layers on inactive arena";
        return false;
    }
    if (!host_src) return true;
    if (nctx < 0) nctx = 0;
    if (nctx > I.max_ctx) nctx = I.max_ctx;
    const size_t bytes = size_t(nctx) * I.row_bytes;
    if (bytes == 0) return true;
    if (I.use_vmm && !ensure_tokens(nctx, err)) return false;
    for (int li = 0; li < I.n_layers; ++li) {
        const uint8_t* src = static_cast<const uint8_t*>(host_src) +
                             size_t(li) * host_layer_stride_bytes;
        const cudaError_t ce =
            cudaMemcpyAsync(layer_ptr(li), src, bytes, cudaMemcpyHostToDevice, 0);
        if (ce != cudaSuccess) {
            err = std::string("m5_kv_vmm: copy_in failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    const cudaError_t se = cudaStreamSynchronize(0);
    if (se != cudaSuccess) {
        err = std::string("m5_kv_vmm: copy_in sync failed: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

}  // namespace m5
