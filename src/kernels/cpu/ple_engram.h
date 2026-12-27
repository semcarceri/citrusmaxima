#pragma once
// Host (CPU, runtime AVX-512/AVX2/scalar dispatch) Layer-1 PLE Engram:
//  - exact bigram/trigram hash per config multipliers/offsets/vocab sizes
//  - exact exl3_ngram_trellis row decode (16 rows/token, K=8 + head bias)
//  - Layer-1 PLE key/value projections (F16 weights), gated RMSNorm/conv1d
//    with dilation N=3 and 9-row per-channel history state.
// P2c: prepare (hash + ngram + projections + khat) is independent of h_in and
// can run on an async thread while Layer 0 executes on GPU; finish consumes
// h_in and completes the gated conv/residual add.

#include "format/qwen4_model.h"
#include "kernels/cuda/tree_meta.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace q4 {

struct PleContext {
    int max_T = 16;
    int nthreads = 0;  // resolved by ple_context_init (nproc-aware)
    PleHost ple;
    NgramHost ngram;
    int64_t head_offsets[16] = {};
    int64_t head_vocab_sizes[16] = {};
    uint64_t multipliers[3] = {};
    std::vector<float> gamma_key;    // [8192] 1+w
    std::vector<float> gamma_query;  // [8192] 1+w
    std::vector<float> gamma_conv;   // [8192] 1+w
    std::vector<float> conv_w;       // [8192*4] f32
    std::vector<float> history;      // [8192*9] per-channel lags, oldest first
    std::vector<float> z_emb;        // [max_T][2048]
    std::vector<float> kappa;        // [max_T][8192]
    std::vector<float> val;          // [max_T][2048]
    std::vector<float> u;            // [max_T][8192]
    std::vector<float> nvec;         // [max_T][8192]
    std::vector<float> khat;         // [2048] scratch
    std::vector<float> qhat;         // [2048] scratch
    std::vector<float> khat_all;     // [max_T][4][2048] prepared kappa RMSNorm
    int pending_T = 0;
    int64_t pending_pos = -1;
    int last_tokens[2] = {-1, -1};   // token ids at seq_len-2, seq_len-1
    int64_t seq_len = 0;

    // Persistent projection worker pool.
    std::vector<std::thread> pool;
    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable cv_done;
    int gen = 0;
    bool quit = false;
    int done_workers = 0;
    int job_tt = 1;
    int job_step = 16;
    int total_rows = 0;
    std::atomic<int> next_row{0};
    // P7C-5A: parallel ngram-row gather + decoded-row cache. Workers handle
    // job_kind==1 by decoding gather_rows[gather_idx[j]] into gather_out with
    // the main-thread precomputed cache-hit/miss partition.
    int job_kind = 0;  // 0 = projection rows, 1 = ngram row gather
    const int64_t* gather_rows = nullptr;
    const int* gather_idx = nullptr;
    float* gather_out = nullptr;
    struct NgramCacheRow {
        int64_t key;
        float v[128];
    };
    std::vector<NgramCacheRow> ngram_cache;  // direct-mapped decoded rows

    ~PleContext();
};

bool ple_context_init(PleContext& c, const Qwen4Model& model, int max_T, int nthreads,
                      std::string& err);
void ple_context_free(PleContext& c);
void ple_context_reset(PleContext& c);

// Split P2c API: prepare depends only on token ids / position; finish consumes
// the Layer-0 residual h_in [T][8192] and produces h_out [T][8192].
bool ple_prepare(PleContext& c, const int* token_ids, int T, int pos0, std::string& err);
bool ple_finish(PleContext& c, int T, const float* h_in, float* h_out, std::string& err);

// Legacy combined entry point (prepare + finish).
bool ple_forward(PleContext& c, const int* token_ids, int T, const float* h_in, float* h_out,
                 int pos0, std::string& err);

// Hash + gather helper (exposed for unit parity tests): builds z_emb[t] in
// c.z_emb from token sequence predecessor context.
bool ple_build_embeddings(PleContext& c, const int* token_ids, int T, int pos0,
                          std::string& err);

// P2d: host hash + 16-row n-gram trellis gather into a caller-provided
// [T][2048] f32 buffer; updates the same token history / sequence length state
// as ple_build_embeddings (zero-pads rows [T, next_pow2] when pad_to > T).
bool ple_gather_z_host(PleContext& c, const int* token_ids, int T, int pos0,
                       float* z_out, int pad_to, std::string& err);

// P5B-2D tree variant: gathers n-gram embeddings for T tree nodes (ordered by
// node index) using each node's parent chain for bigram/trigram predecessor
// tokens (falling back to the committed last_tokens before the sequence
// start). Does NOT advance pc.seq_len / last_tokens; the caller sets the
// committed PLE token state after verifying the winning path.
bool ple_gather_z_tree_host(PleContext& c, const int* token_ids, const TreeMeta& meta,
                            int pos0, float* z_out, int pad_to, std::string& err);

}  // namespace q4
