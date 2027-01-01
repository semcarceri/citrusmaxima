#pragma once
// Mistral 5 Nano (NemoChonk) MTP sidecar drafter.
//
// Implements the draft-MTP semantics for the MXFP4 MTP sidecar
// (blk.40 attention+MoE + nextn.{eh_proj,enorm,hnorm,shared_head_norm},
// token_embd Q8_0, output Q8_0):
//   * own draft KV + DSA-indexer cache (block 40 only, NoPE MQA 16x256,
//     indexer 4x128 top_k 2048);
//   * observe_target_batch() pairs each target token with the target hidden
//     state of the previous token (first token with pending_h) and updates
//     draft KV/indexer state (process phase);
//   * draft() runs up to n_max greedy draft steps starting from id_last and
//     pending_h (draft phase);
//   * accept_drafts() selects the accepted target hidden row as the next
//     pending_h (accept phase);
//   * get_state()/set_state() checkpoint pending_h + verify metadata. Draft
//     KV/indexer entries are position-addressed, causal-masked and overwritten
//     before being attended, so stale entries past the active position need
//     no copy/rollback is needed.
//
// New files only: m5_mtp.h, m5_mtp.cu, m5_mtp_quant.h (+ m5_mtp_test.cpp).
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace m5 {
namespace mtp {

// Draft logits head. Q8_0 is the exact sidecar output.weight (default,
// exact sidecar output). Q4_0 is a 4-bit head derived from the Q8_0 weights
// at init (Q4_0 per-32-block quantization, ~432 MiB instead of ~816 MiB);
// it is ~2x faster but changes proposed draft tokens. Target verification
// keeps speculative decoding lossless.
enum M5MtpDraftHead : int {
    M5_MTP_DRAFT_HEAD_Q8_0 = 0,
    M5_MTP_DRAFT_HEAD_Q4_0 = 1,
};

inline const char* mtp_draft_head_name(int head) {
    return head == M5_MTP_DRAFT_HEAD_Q4_0 ? "q4" : "q8";
}
inline int mtp_draft_head_from_name(const std::string& name) {
    if (name == "q8" || name == "q8_0" || name == "Q8" || name == "Q8_0") return M5_MTP_DRAFT_HEAD_Q8_0;
    if (name == "q4" || name == "q4_0" || name == "Q4" || name == "Q4_0") return M5_MTP_DRAFT_HEAD_Q4_0;
    return -1;
}

struct M5MtpOptions {
    int max_ctx = 8192;      // draft KV/indexer cache capacity (tokens)
    bool verbose = false;
    // -1: use env M5_MTP_DRAFT_HEAD if set, else Q8_0; 0 = Q8_0, 1 = Q4_0.
    int draft_head = -1;
};

struct M5MtpDraftOptions {
    int n_max = 3;           // maximum greedy draft tokens to propose
    float p_min = 0.0f;      // stop+discard draft if top-1 softmax prob < p_min (0=off)
    float margin_min = 0.0f; // stop+discard draft if top1-top2 logit margin < margin_min (0=off)
};

struct M5MtpDraftStep {
    uint32_t token = 0;
    float prob = 0.0f;       // top-1 softmax probability over full vocab
    float margin = 0.0f;     // top-1 minus top-2 logit
    float top1_logit = 0.0f;
};

struct M5MtpInfo {
    int hidden = 3072;
    int vocab = 262144;
    int n_experts = 512;
    int top_k = 10;
    int latent = 768;
    int expert_hidden = 4096;
    int q_heads = 16;
    int head_dim = 256;
    int idx_heads = 4;
    int idx_dim = 128;
    int idx_topk = 2048;
    float rms_eps = 1e-5f;
    float norm_eps = 1e-6f;
    float routed_scale = 3.16f;
    int n_tensors = 0;
    uint64_t file_bytes = 0;
    uint64_t vram_experts_bytes = 0;
    uint64_t vram_other_bytes = 0;   // actual device bytes uploaded for non-expert weights
    int draft_head = 0;              // actual head used (M5MtpDraftHead)
    uint64_t vram_head_bytes = 0;    // bytes of the selected draft head
};

class M5MtpDrafter {
public:
    M5MtpDrafter();
    ~M5MtpDrafter();
    M5MtpDrafter(const M5MtpDrafter&) = delete;
    M5MtpDrafter& operator=(const M5MtpDrafter&) = delete;

    // Load + validate the MXFP4 MTP GGUF and upload weights to the GPU.
    bool init(const std::string& model_path, const M5MtpOptions& opts, std::string& err);
    const M5MtpInfo& info() const;

    // Clear pending_h (zeros), verify rows and logical draft position.
    void reset();

    // Begin a new position-addressed window at absolute position `start`:
    // subsequent observe_target_batch() calls may start at `start` (skipping
    // any earlier prompt prefix) and draft attention/indexer only read cache
    // rows in [start, pos].  This is valid because the M5 MTP block is a
    // single-layer transformer with its own attention KV/indexer cache and no
    // recurrent (GDN) state: observed rows at positions >= start are computed
    // from their own token embedding + target hidden row only.  Caller must
    // set pending_h to the target hidden of position start-1 before observing
    // the first token at `start`.
    void begin_window(int start);

    // Feed a batch of target-processed tokens at positions
    // pos_start .. pos_start + n_tokens - 1.
    // target_hidden[t * 3072] is the target hidden state (post output_norm,
    // the tensor passed to the target output head) of tokens[t].
    //     Draft state processing:
    // tokens[t] is paired with target_hidden[t-1], and tokens[0] with
    // pending_h; draft KV/indexer caches are updated at those positions;
    // pending_h becomes target_hidden[n_tokens-1] and the hidden rows are
    // saved for a following accept_drafts().
    void observe_target_batch(const uint32_t* tokens, const float* target_hidden,
                              int n_tokens, int pos_start);

    // Multimodal extension of observe_target_batch: at token positions where
    // emb_override[t] != 0, emb_rows[t * 3072 ..] (3072-dim F32, e.g. a
    // projected Pixtral vision row) is used as the input embedding instead of
    // the token_embd table lookup. Overridden positions may carry synthetic
    // out-of-vocab prefix-key token ids. Pass (nullptr, nullptr) for text.
    void observe_target_batch_mm(const uint32_t* tokens, const float* target_hidden,
                                 int n_tokens, int pos_start,
                                 const float* emb_rows, const uint8_t* emb_override);

    // Draft up to n_max greedy tokens after id_last placed at position pos0,
    // starting with pending_h. Appends tokens (argmax, tie lower id) to
    // out_tokens. If out_logits != nullptr, each step's full vocab logits
    // (float[vocab]) are appended to it (n_max * vocab floats).
    // Returns number of draft tokens produced.
    int draft(uint32_t id_last, int pos0, int n_max, std::vector<uint32_t>& out_tokens,
              std::vector<float>* out_logits = nullptr);

    // Extended draft with confidence reporting and early-stop gating.
    // p_min gating behaviour: a step whose top-1
    // probability < opts.p_min (or top1-top2 margin < opts.margin_min) is
    // discarded and drafting stops; earlier high-confidence drafts are kept.
    // out_steps (if non-null) receives one entry per kept draft token;
    // out_logits (if non-null) receives full-vocab logits for kept steps only.
    // Returns number of kept draft tokens (0..opts.n_max; 0 = no draft).
    int draft_ex(const M5MtpDraftOptions& opts, uint32_t id_last, int pos0,
                 std::vector<uint32_t>& out_tokens,
                 std::vector<M5MtpDraftStep>* out_steps = nullptr,
                 std::vector<float>* out_logits = nullptr);

    // One full MTP block-40 + shared_head_norm + output-head step for
    // (token_id, prev_hidden) at position pos, writing draft KV/indexer at pos.
    // prev_hidden is the target/draft hidden state for the previous token
    // (post output_norm for target, post shared_head_norm for draft).
    // Writes argmax (if non-null), optional full logits, optional h_out
    // (post shared_head_norm, used as prev_hidden for the next draft step).
    void forward_one(uint32_t token_id, const float* prev_hidden, int pos,
                     int32_t* argmax_out = nullptr, std::vector<float>* logits_out = nullptr,
                     float* hidden_out = nullptr);

    // Acceptance after observe_target_batch() of a verification batch:
    // n_accepted = number of draft tokens accepted. Selects target hidden row
    // min(n_accepted, verify_rows-1) as pending_h and sets the logical next
    // draft/free position to verify_pos_start + n_accepted + 1.
    void accept_drafts(int n_accepted);

    void set_pending_h(const float* h);
    const float* pending_h() const;
    int draft_pos() const;
    int last_draft_steps() const;  // steps executed by the last draft_ex (incl. discarded gating step)

    // Roll the logical draft position back to `pos` after an early exit
    // (EOS/stop/length/cancel) before observe/accept/commit. draft_ex() leaves
    // pending_h and the verify metadata unchanged, and draft KV/indexer rows
    // are position-addressed (overwritten before being attended), so restoring
    // draft_pos is an exact rollback to the committed checkpoint.
    void rollback_to(int pos);

    // Checkpoint / restore of drafter scalar+hidden state. Safe to use
    // whenever the caller will rewrite the prefix positions on the next
    // observe/draft step (see overwrite invariant above).
    struct State {
        std::vector<float> pending_h;
        std::vector<float> verify_h;
        int verify_rows = 0;
        int verify_pos_start = 0;
        int draft_pos = 0;
        int valid_end = 0;
        int window_start = 0;
    };
    void get_state(State& s) const;
    void set_state(const State& s);

    // Component self-tests (GPU MXFP4 dequant/GEMV vs CPU reference on real
    // sidecar rows, norm/argmax kernels). Returns failures; fills report.
    int selftest(std::string& report) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Standalone MXFP4 self-test helper: reads rows from the given MTP GGUF,
// checks GPU dequant bit-exact vs CPU/format formula and GPU MXFP4 dot vs CPU
// reference. Returns number of failed checks.
int m5_mtp_selftest(const std::string& model_path, std::string& report);

}  // namespace mtp
}  // namespace m5
