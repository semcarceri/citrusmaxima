# Models

CitrusMaxima supports two flagship model families with two first-class
checkpoints each (four served checkpoints total). All four support text and
vision input through the same OpenAI-compatible API. A third engine,
**Muse Glimmer 1.5 30B** (GSQ-RCO `IQ3_XXS`), graduated from preview in v1.1
(M7 final build; M8 live-session pack, server `0.1.0-m8`) — see Section 6.

## Supported checkpoints at a glance

| Family | Checkpoint | Served model id | Context | Vision | Drafter | Final PPL gate |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | GSQ-RCO `Q3_K` | `qwen4-35b-a3b` | 262,144 | BF16 `mmproj` GGUF | DFlash2 + suffix | 2.90975489 (≤ 2.9112) |
| Qwen4-35B-A3B | EXL3 `4.17bpw_h5_ng8` | `qwen4-35b-a3b-exl3` | 131,072 | Native 6-bit `model.visual.*` | DFlash2 + suffix; MTP | 2.91097674 (≤ 2.9196) |
| Mistral 5 Nano | GSQ-RCO `IQ3_S` | `nemochonk` | 204,800 | Pixtral Q8_0 `mmproj` (BF16 optional) | MXFP4 MTP-3 + suffix | 6.0463524317 (≤ 6.050) |
| Mistral 5 Nano | GSQ-RCO `IQ3_XXS` | `nemochonk` | 204,800 | Shared Pixtral `mmproj` | Shared MXFP4 MTP-3 + suffix | 6.0805354221 (≤ 6.0806) |
| Muse Glimmer 1.5 30B *(graduated v1.1)* | GSQ-RCO `IQ3_XXS` | `muse-glimmer-1.5-30b` | 65,536 default *(measured to 256K)* | Q8_0 `mmproj`, dynamic 0 MiB idle *(live)* | 5-layer DFlash-2 + suffix *(live)* | 6.9860 `fp16` / 6.9929 `k8v4rot` *(W8A8 G=64 default; ≤ 7.0091)* |

---

## 1. Qwen4-35B-A3B — GSQ-RCO Q3_K (recommended default for Qwen4)

- **Upstream base model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Quantized GGUF repository:** [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- **Quantization:** mixed-precision GSQ-RCO Q3_K; **3.700 bpw** main shard
  payload (see the repository's `tensor-allocation/` file for the full tensor
  layout and [BENCHMARKS_METHODOLOGY.md](BENCHMARKS_METHODOLOGY.md) for bpw
  accounting).

Required files from the repository:

| File | Size (bytes) | SHA-256 | Role |
|---|---:|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` | 16,614,736,160 | `9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5` | Main Q3_K model shard |
| `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` | Shared Q8_0 n-gram/PLE table; loaded as shard 2 (`per_layer_token_embd.weight`) |
| `mmproj-Qwen4-35B-A3B-BF16.gguf` | 902,822,048 | `93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a` | BF16 vision projector (required for image input) |

> **Shard 2 naming:** the engine expects the n-gram/PLE GGUF to be named
> `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf` beside shard 1.
> `scripts/download_models.sh` downloads the Q8_0 n-gram table and creates
> this symlink automatically.

Manual setup:

```bash
# Ubuntu 24.04 system pip is PEP 668-managed; install the CLI in a venv
python3 -m venv .venv && . .venv/bin/activate
pip install -U "huggingface_hub[cli]"   # or: pipx install "huggingface_hub[cli]"
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir models/gsq-rco-q3-k
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --local-dir models/gsq-rco-q3-k
ln -sfn ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf
```

Set `HF_TOKEN` for authenticated/rate-limited downloads and `HF_ENDPOINT`
for a mirror; alternatively use `curl -L` with the repository resolve URL
(`https://huggingface.co/<repo>/resolve/main/<file>`).

Why choose Q3_K:

- **Native 256K context on 16 GB** with Elastic KV; the final locked run
  completed 261,760 prompt + 128 generated tokens.
- Highest verified Qwen4 throughput with DFlash2+suffix: 2,779.3 / 2,772.8 /
  2,804.9 / 2,791.5 / 2,736.2 / 2,494.9 tok/s prefill at 4K/16K/32K/64K/128K/256K
  and 155.3 / 167.0 / 157.2 / 147.7 / 166.2 / 120.0 tok/s decode.
- Final quality gate: WikiText-2 matched-slice PPL **2.90975489** (≤ 2.9112),
  `det_2x=True`, 0 ptxas spills.
- Prompt/vision support via `mmproj-Qwen4-35B-A3B-BF16.gguf`.
- Full measurement context: [BENCHMARKS.md](BENCHMARKS.md) and
  [QUALITY.md](QUALITY.md).

Download & launch:

```bash
./scripts/download_models.sh qwen4-q3k   # alias: q3k (includes DFlash2)
./scripts/start_citrus_server.sh q3k
```

## 2. Qwen4-35B-A3B — EXL3 4.17bpw_h5_ng8

- **Repository / revision:** [turboderp/Qwen4-35B-A3B-exl3 @ `4.17bpw_h5_ng8`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/tree/4.17bpw_h5_ng8)
- **Format:** native EXL3 trellis weights; **4.17 bpw** nominal (`h5_ng8`); includes
  `model.visual.*` 6-bit vision tower, `mtp4.safetensors` MTP drafter block,
  and `ngram_embedding.safetensors` PLE table.

The full revision snapshot is required (~41 GB), including the model shards,
`ngram_embedding.safetensors`, `mtp4.safetensors` and the tokenizer files.

```bash
hf download turboderp/Qwen4-35B-A3B-exl3 \
  --revision 4.17bpw_h5_ng8 \
  --local-dir models/qwen4-exl3-4.17bpw
```

Notable files:

| File | Size (bytes) |
|---|---:|
| `model-00001-of-00003.safetensors` | 8,261,653,898 |
| `model-00002-of-00003.safetensors` | 8,296,307,522 |
| `model-00003-of-00003.safetensors` | 3,186,181,240 |
| `ngram_embedding.safetensors` | 20,800,491,544 |
| `mtp4.safetensors` | 471,453,567 |
| `tiktoken.model` | 4,827,458 |

Why choose EXL3:

- Native EXL3 trellis checkpoint with its own DFlash2+suffix and MTP paths;
  final locked gate: WikiText-2 matched-slice PPL **2.91097674** (≤ 2.9196),
  `det_2x=True` at essay128/32K/64K, 0 ptxas spills.
- Native 6-bit `model.visual.*` vision tower (no separate mmproj needed).
- Fits 128K context on 16 GB via Elastic KV; final locked throughput:
  2,203.1 / 2,208.1 / 2,154.7 / 2,085.4 / 1,956.0 tok/s prefill at
  4K/16K/32K/64K/128K and 138.3 / 137.7 / 120.1 / 104.0 / 120.7 tok/s decode
  (Wave 7B).
- Full measurement context: [BENCHMARKS.md](BENCHMARKS.md) and
  [QUALITY.md](QUALITY.md).

Download & launch:

```bash
./scripts/download_models.sh qwen4-exl3   # alias: exl3 (includes DFlash2 + shared BF16 mmproj)
./scripts/start_citrus_server.sh exl3
```

## 3. Mistral 5 Nano / NemoChonk-95B-A7B-Preview — GSQ-RCO IQ3_S

- **Upstream base model:** [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Nano)
- **Quantized GGUF repository:** [ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)
- **Quantization:** GSQ-RCO IQ3_S; **3.357 bpw** GGUF payload (3.359 bpw file
  including metadata; see the repository's `README.md`).

Files from the repository:

| File | Size (bytes) | SHA-256 | Role |
|---|---:|---|---|
| `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` | 39,965,122,144 | `39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409` | Main IQ3_S model GGUF |
| `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` | 3,530,486,464 | `4942af977da20f2b75220d138f9bbbf43196831cc9ce42111c9b803b9dc879fd` | MXFP4 MTP drafter (shared with IQ3_XXS) |
| `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | 1,827,190,720 | `fb2f2b7bd583683da7ed12e3db68cc5c8ce62071a074860758d26be878e9beac` | Pixtral vision projector, Q8_0 (default; shared) |
| `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` | 3,375,478,720 | `73afb1538d1e1d8a46d317aab9096f86b02ca5f00cb0146cf77f840000cd74cf` | Optional BF16 Pixtral projector (not downloaded by default) |

Locally generated (not hosted on Hugging Face):

| File | Role |
|---|---|
| `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.down_sidecar.bin` | Optional host-down sidecar (~24–26 GB / 22.6 GiB for IQ3_S, ~45 s to generate on the reference 8-core CPU), generated by `m5_host_down_sidecar` from the quantized GGUF; improves prefill/decode offload speed |

Why choose IQ3_S:

- **Full 204,800-token context support on 16 GB** with the 200K snapshot/anchor
  machinery; final locked run completed 200,015 prompt + 128 generated tokens.
- MXFP4 MTP-3 + suffix speculative decoding, Pixtral vision, prefix anchors and
  session snapshots.
- Best Mistral 5 Nano quality of the two quantizations: WikiText-2 PPL
  **6.0463524317** (≤ 6.050 gate), eval7 PPL **2.8325186403** exact, NIAH
  `k8v4rot` **9/9 PASS**, 0 ptxas spills.
- Final locked throughput: 2,368.0 tok/s prefill at 64K, 2,248.0 at 128K,
  2,046.5 at 200K; decode 76.8 at 4K, 72.2 at 64K, 70.4 at 128K, 67.8 at 200K.
- ~40 GB GGUF + ~24–26 GB generated host-down sidecar + 3.5 GB MTP + 1.8 GB mmproj ≈ 70 GB disk.

Download & launch:

```bash
./scripts/download_models.sh m5-iq3s m5-extras
./scripts/start_m5_server.sh          # served model id: nemochonk, 127.0.0.1:8080
```

Manual sidecar generation (if the downloader did not run it):

```bash
./build/m5_host_down_sidecar \
  models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.down_sidecar.bin \
  --threads 8 --verify
```

## 4. Mistral 5 Nano / NemoChonk-95B-A7B-Preview — GSQ-RCO IQ3_XXS

Files from the same repository:

| File | Size (bytes) | SHA-256 | Role |
|---|---:|---|---|
| `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf` | 37,009,231,456 | `2cf406d8e2e4d1ac09012c77a5e47a0933ff91d2a80b174dffa053b067285276` | Main IQ3_XXS model GGUF (**3.109 bpw** payload / 3.11 bpw incl. metadata) |
| `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.down_sidecar.bin` | generated locally | — | Optional host-down sidecar generated by `m5_host_down_sidecar` |

IQ3_XXS shares the MXFP4 MTP drafter and Pixtral Q8_0/BF16 mmproj with IQ3_S
(kept under `models/nemochonk-iq3s/`; the launcher auto-discovers them for
both quantizations).

Why choose IQ3_XXS:

- Smaller download than IQ3_S (shares the same MTP drafter and Pixtral mmproj) for tighter disk budgets; final locked WikiText-2 PPL **6.0805354221** (≤ 6.0806 gate), 0 ptxas spills.
- Same 204,800-token context, vision, MTP-3 + suffix, prefix anchors and
  session snapshots as IQ3_S; final locked prefill 2,372.4 tok/s at 64K,
  2,256.6 at 128K, 2,062.1 at 200K.
- Faster decode than IQ3_S at 1K/4K/8K/32K/64K, but slower at 16K (70.3 vs 82.6),
  128K (67.1 vs 70.4) and 200K (63.2 vs 67.8) due to lower MXFP4-MTP draft
  acceptance at long context. Choose IQ3_S for the highest long-context decode
  and best verified quality.
- Full measurement context: [BENCHMARKS.md](BENCHMARKS.md) and
  [QUALITY.md](QUALITY.md).

Download & launch:

```bash
./scripts/download_models.sh m5-iq3xxs m5-extras
M5_QUANT=iq3xxs ./scripts/start_m5_server.sh   # served model id: nemochonk, 127.0.0.1:8080
```

## 5. Shared drafters, projectors and auxiliary files

### DFlash2 drafter (Qwen4, optional, recommended)

- **Repository:** [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **Files:** `config.json` (2,072 B), `model.safetensors` (790,326,352 B, SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`)
- **Usage:** `--drafter dflash2+suffix --dflash2-dir models/dflash2` (the Qwen4
  launcher wires this automatically when `models/dflash2` is present)
- **Result:** exact stochastic speculative decoding (lossless); the launcher
  falls back to `--drafter none` if the directory is missing.

```bash
./scripts/download_models.sh dflash2
```

### Qwen4 tokenizer & expert profile

- **Tokenizer:** `bench/tiktoken.model` (4,827,458 B) is bundled with the
  repository and matches the Qwen4 `tiktoken.model` asset from the base model.
  It is located automatically when running from the repository root; override
  with `--tokenizer <path>` or `Q4_TIKTOKEN_MODEL`. Mistral 5 does **not** use
  this file (its Tekken tokenizer is read from the GGUF metadata).
- **Expert placement profile:** `configs/expert_freq_balanced.bin` (81,920 B)
  stores per-layer expert frequency counts used to choose hot experts
  deterministically. Pass it with `--expert-profile configs/expert_freq_balanced.bin`
  (the Qwen4 launcher does this automatically). It is optional; omitting it
  lets the VRAM planner pick a placement. Treat this calibrated file as read-only.

### Mistral 5 extras

- **MTP drafter:** `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (shared by
  IQ3_S and IQ3_XXS). The launcher wires `--mtp-model ... --drafter mtp
  --draft-tokens 3 --draft-p-min 0.5`; if missing it falls back to
  `--drafter none`.
- **Pixtral vision projector:** `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`
  (default) or the optional BF16 variant. If missing, the launcher starts
  text-only and image requests return HTTP 400 `unsupported_content`.
- **Host-down sidecar:** generated locally (`*.down_sidecar.bin`); if missing,
  the launcher falls back to `--no-sidecar` (slower host offload). Build first
  (`./scripts/build.sh`) so `build/m5_host_down_sidecar` exists before
  downloading.

## 6. Muse Glimmer 1.5 30B — GSQ-RCO `IQ3_XXS` (third engine — graduated v1.1 / M7; M8 live-session pack)

- **Status:** **Graduated (v1.1 / M7 final build), with the M8 live-session
  pack (server `0.1.0-m8`).** The clean-room engine lives in `src/mg/` and is
  isolated from Qwen4 and Mistral 5. The prefill/decode/quality numbers below
  are **measured** under the locked profile with the **final M8 clean build**
  (1,542 records, 0 spills): W8A8 coarse-group G=64 prefill (default), kvv2
  token-shared `k8v4rot` verify attention, fsr verify GEMM (the only shipped
  verify GEMM; the dead M5 Way-2 and M6 fv16 shuffle headers were removed in
  M7), DFlash-2 fast path + shared FP64 RoPE tables, M8 exact stochastic
  top-16 `p/q` rejection + bit-identical greedy path, confidence-gated adaptive
  verify-T (buckets {4,6,8,10,12,16}), live DFlash-2 + suffix speculative
  decode, M8 single prompt-end host-RAM incremental prefix reuse (`warm`/
  `partial_swa`/`cold`, 118 MiB host / 0 MiB VRAM), persistent order-16 suffix
  ring, dynamic zero-idle-VRAM vision, measured 4K–256K context, published
  Track 3 charts and a measured `llama.cpp b13735` baseline. M8 Rank 2 A/B
  (T=1.0): 4K prose 20.77→29.95 tok/s, 4K code 99.08 tok/s, ~19K chat
  26.79→31.42 tok/s; 5-turn 18.3–18.9K T=1.0 TTFT 16.68 s → 0.455–0.538 s
  (34,957–40,705 effective tok/s). Known limits: single-slot host anchor only
  (no multi-anchor/disk/session snapshot ring), warm final-logit caveat,
  general prose/chat T=1.0 remains below 60 tok/s, the 128K near-tie note,
  and `k8v4rot` teacher-forced 62/63 (see [QUALITY.md](QUALITY.md)).
- **Upstream base model:** [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
- **Quantized GGUF repository:** [ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
- **Served model id:** `muse-glimmer-1.5-30b` (default endpoint `127.0.0.1:8090`)
- **Architecture:** 52 dense layers (no MoE); hybrid **39 SWA-2048** + **13
  Global-NoPE** attention (0-indexed layers 3, 7, …, 51 = 1-indexed 4, 8, …, 52); GQA **32:2**
  (32 query / 2 KV heads, head dim 128); hidden `H = 6656`; FFN `F = 19968`;
  vocab 202,048 (GPT-2/Llama4 byte-level BPE read from GGUF); **13 mixed GGUF
  quant types** (`Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`,
  `IQ1_S`, `IQ3_S`, `IQ2_S`, `IQ4_XS`, `IQ1_M`, `Q2_0`); centered RMSNorm
  (`eps_pre=1e-5`, `eps_post=1e-8`); RoPE `theta=500000` (adjacent-pair ggml
  NORM layout on SWA layers only); sigmoid attention gate; logit scale
  `0.19611613513818404`; softcap `20*tanh(z*0.19611613513818404/20)`.
- **Weight footprint:** **9.925 GB** GPU-resident main weights
  (`9,924,987,904 B`, 730 tensors, including the 714 MB `output.weight` head) +
  **2.690 GB** BF16 `token_embd` kept in host `mmap` (`0 MiB` VRAM lookup).
- **DFlash-2 drafter:** 5-layer bidirectional DFlash-2 GGUF, **1.88 GB**
  (`1,883,988,992 B`; 36 `Q4_K` + 13 `BF16` + 32 `F32` tensors; 81 tensors /
  44 KV keys; target hidden taps at 1-indexed layers `[2,14,26,38,50]`;
  16-column block; 2048-token sliding-window ring). Live DFlash-2 + suffix
  draft/verify loop with KV rollback, exact greedy / rejection-sampling
  acceptance and `/stats` telemetry (M3/M4); the measured 4K/32K/64K/128K/256K
  speeds are in [BENCHMARKS.md](BENCHMARKS.md).
- **Vision projector:** Q8_0 `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, **2.06 GB**
  (`2,055,298,080 B`; 50-layer ViT, 24 KV keys / 810 tensors); host-mmap
  **dynamic 0 MiB-idle** layer streaming with an **82.23 MiB transient peak**
  at 896×896 (1,024 merged tokens; 27.92 MiB at 448×336), freed per image;
  `--no-vision` loads nothing. Live in `citrus_mg_server` (M4): RAM 16-entry /
  256 MiB SHA-256 embedding cache, `<|patch|>`→`200092` span expansion, live
  vision/cache telemetry, multimodal spans through both plain and speculative
  prefill.

Files from the repository:

| File | Size (bytes) | SHA-256 | Role |
|---|---:|---|---|
| `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` | 12,627,774,976 | — *(HF LFS verified)* | Main model GGUF (`IQ3_XXS`, 731 tensors) |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` | 1,883,988,992 | — *(HF LFS verified)* | 5-layer DFlash-2 drafter |
| `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` | 2,055,298,080 | `8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107` | Q8_0 vision projector (dynamic, optional) |

Download & launch:

```bash
./scripts/download_models.sh mg           # main IQ3_XXS GGUF + DFlash-2 drafter
./scripts/download_models.sh mg-vision    # optional Q8_0 vision mmproj
./scripts/start_mg_server.sh --no-vision  # 127.0.0.1:8090, kv k8v4rot
# text-only reference: --no-vision; disable drafting: --no-dflash
```

### Minimum VRAM + Host RAM by context window (`64K / 128K / 256K`)

KV layout: 39 SWA-2048 layers use a fixed **78 MiB** fp16 ring; the 13 global
layers use **`k8v4rot`** (416 B/row/layer = **5,408 B/token**, 2.46× smaller
than the 1,024 B/row fp16 global cache). Host RAM holds the `2.690 GB`
host-mmap `token_embd`, `0.207 GB` pinned DFlash-2 selector codebooks, and
(when vision is enabled) the `2.055 GB` host-mmap Q8_0 `mmproj`; `--no-vision`
and dynamic mode both use **0 MiB idle vision VRAM**.

| Context | `k8v4rot` global KV footprint | Minimum VRAM (`--no-vision`, text-only) | Host RAM (measured mapped/pinned; min / rec) | Status |
|---|---:|---|---|---|
| **64K** | 338 MiB (0.33 GiB) | **16 GB** *(11,423 MiB / 11.16 GiB prefill peak; 14,255 MiB / 13.92 GiB DFlash-2+Suffix decode peak; 78 MiB SWA ring)* | 2.90 GB mapped/pinned · **8 GB min / 16 GB rec** | **Measured** (locked profile) |
| **128K** | 676 MiB (0.66 GiB) | **16 GB** *(11,845 MiB / 11.57 GiB prefill peak; 14,677 MiB / 14.33 GiB DFlash-2+Suffix decode peak)* | 2.90 GB mapped/pinned · **8 GB min / 16 GB rec** | **Measured** (locked profile) |
| **256K** | 1,352 MiB (1.32 GiB) | **16 GB** *(12,713 MiB / 12.41 GiB prefill peak; 15,545 MiB / 15.18 GiB DFlash-2+Suffix peak)* | 2.90 GB mapped/pinned · **8 GB min / 16 GB rec** | **Measured** (locked profile) |

Host RAM min/rec are planning guidance; the measured mapped/pinned working set
is `2.90 GB` text-only (`2.690 GB` host-mmap `token_embd` + `0.207 GB` pinned
DFlash selector codebooks), plus `2.055 GB` host `mmap` when vision is enabled.

Measured summary on the locked profile (`--clk 1335 --cpu-pct 64`, RTX A5000
Laptop 16 GB, greedy `temperature=0`, `k8v4rot`, W8A8 G=64 prefill default,
`max_chunk` 2048):

- **Prefill:** **1185.6 / 1125.7 / 1059.3 / 953.0 / 797.5 / 602.4 tok/s** at
  4K / 16K / 32K / 64K / 128K / 256K (W8A8 G=64 exact default; `--prefill-fp16`
  fallback 827.6 / 806.8 / 778.6 / 726.1 / 639.6 tok/s at 4K–128K).
- **Plain `M=1` decode (gen 256):** M6 re-measure **27.18 tok/s** (4K prose),
  **27.06** (4K code), **26.42** (32K); M5 locked rows 28.04 / 27.68 / 26.66 /
  25.87 / 24.82 / 23.05 at 4K prose / 4K code / 32K / 64K / 128K / 256K (decode
  path unchanged in M6/M7; 1–3% delta is run variance); Track 3 locked
  `llama.cpp b13735` baseline: plain fp16 KV 25.34 → 22.37 tok/s across
  identical wt2 slices 4K–128K.
- **DFlash-2 + Suffix speculative decode (gen 256, M6/M7 default):** **82.75
  tok/s** (4K prose), **111.10** (4K code), **111.69** (32K), **101.78** (64K),
  **35.94** (128K, **+30.9%** vs M5), **27.73** (256K, **+13.3%** vs M5);
  exact-lossless against the target verify kernel, byte-identical to M5 spec
  at 4K–64K and 256K (see QUALITY.md for the 128K near-tie note and the
  controlled same-tail 32K–256K scaling table in BENCHMARKS.md §8.4). Track 3
  charts published; same-prompt `llama.cpp b13735` DFlash-2: 29.93 → 29.23
  tok/s (wt2 4K–128K), 59.80 (4K prose), 151.81 (4K code) — prompt-dependent.
- **M=16 verify step:** **84.6 / 88.1 / 103.3 / 124.0 ms** at 4K (wt2_4096) /
  32K / 128K / 256K (`k8v4rot`, fsr body verify GEMM + kvv2 verify attention;
  fsr is the only shipped verify GEMM — the slower M5 Way-2 and M6 fv16
  kernels were removed in M7; M8 revalidated greedy parity; kvv2 is the default after the M6 A/B, 16/16
  parity).
- **Quality:** WikiText-2 matched-slice PPL **6.986003** (`fp16`) / **6.992948**
  (`k8v4rot`) vs `llama.cpp b13735` oracle 6.9891 (gate ≤ 7.0091; FP16 fallback
  6.988018 / 6.993212); teacher-forced **63/63** top-1 (`fp16` protocol);
  `det_2x = True`; NIAH **9/9** (4K/64K/128K × 10/50/90% depths); **0 ptxas
  spills** (1,542 records, 7 targets, final M8 clean build; down from 1,758
  after removing dead verify headers); live `:8090` UX E2E 54/54 checks PASS;
  `llama.cpp b13735` baseline 35/35 cells, 4K–128K fits 16 GB (max 14,329 MiB).
- Full measurement context: [BENCHMARKS.md](BENCHMARKS.md) (Track 3) and
  [QUALITY.md](QUALITY.md).

## 7. Downloader modes

`./scripts/download_models.sh` supports multiple modes in one invocation:

| Mode | Downloads |
|---|---|
| `qwen4-q3k` / `q3k` (default) | Q3_K shard 1 + shared Q8_0 n-gram shard (with symlink) + BF16 mmproj + DFlash2 |
| `qwen4-exl3` / `exl3` | Full EXL3 `4.17bpw_h5_ng8` snapshot + DFlash2 + shared BF16 mmproj |
| `dflash2` | Qwen4 DFlash2 drafter only |
| `m5-iq3s` | IQ3_S GGUF + Pixtral Q8_0 mmproj (+ sidecar if generator exists) |
| `m5-iq3xxs` | IQ3_XXS GGUF + Pixtral Q8_0 mmproj (+ sidecar if generator exists) |
| `m5-extras` | MXFP4 MTP drafter + Pixtral Q8_0 mmproj (+ sidecars for any downloaded M5 GGUFs) |
| `mg` | Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS GGUF + DFlash-2 Q4_K drafter |
| `mg-vision` | Muse Glimmer 1.5 30B Q8_0 vision mmproj (dynamic 0 MiB idle) |
| `all` | Everything above, once |

Options: `--models-dir DIR` (default `$CITRUS_MODELS_DIR` or `<repo>/models`),
`--list` (print repositories, filenames, byte sizes, SHA-256; no network),
`--help`. Env: `CITRUS_MODELS_DIR`, `CITRUS_BUILD_DIR` (default `<repo>/build`),
`CITRUS_FORCE_DOWNLOAD=1`, `CITRUS_SKIP_SIDECAR=1`, `CITRUS_SIDECAR_THREADS`
(default 8).

## 8. Model requirements at a glance

| | Qwen4 Q3_K | Qwen4 EXL3 | Mistral 5 IQ3_S | Mistral 5 IQ3_XXS |
|---|---|---|---|---|
| Disk footprint | ~40 GB | ~42 GB | ~70 GB | ~67 GB (shares MTP/mmproj) |
| Required GPU VRAM | 16 GB (primary target) | 16 GB (primary target) | 16 GB (primary target) | 16 GB (primary target) |
| Host RAM | 32 GB+ | 64 GB+ recommended (PLE table + host-mapped weights) | 64 GB+ recommended; **128 GB recommended at 200K** | 64 GB+ recommended; **128 GB recommended at 200K** |
| Context capacity (16 GB) | 262,144 | 131,072 | 204,800 | 204,800 |
| Vision | BF16 `mmproj` GGUF | Native 6-bit `model.visual.*` | Pixtral Q8_0 (BF16 opt.) | Shared Pixtral mmproj |
| Speculative drafters | DFlash2 + suffix; MTP | DFlash2 + suffix; MTP | MXFP4 MTP-3 + suffix | Shared MTP-3 + suffix |
| KV default | `k6v4rot` | `k6v4rot` | `k8v4rot` | `k8v4rot` |
| Launcher | `start_citrus_server.sh q3k` | `start_citrus_server.sh exl3` | `start_m5_server.sh` | `M5_QUANT=iq3xxs start_m5_server.sh` |

*Muse Glimmer 1.5 30B (graduated v1.1): ~17 GB disk (12.63 GB main + 1.88 GB
DFlash-2 + 2.06 GB mmproj), 16 GB VRAM / 8 GB host RAM minimum (64K–256K
measured), default `max_ctx` 65,536, `k8v4rot` KV, launcher
`scripts/start_mg_server.sh` — see Section 6.*

### Minimum VRAM + Host RAM by context window (`64K / 128K / 200K / 256K`)

| Checkpoint | 64K (VRAM / RAM) | 128K (VRAM / RAM) | 200K (VRAM / RAM) | 256K (VRAM / RAM) | Primary Host RAM consumers |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B `Q3_K`** | **16 GB** *(15.35 GiB)* / **32 GB** min *(48 GB rec)* | **16 GB** *(15.78 GiB)* / **32 GB** min *(48 GB rec)* | **16 GB** / **32 GB** min *(48–64 GB rec)* | **16 GB** *(15.95 GiB)* / **48 GB** min *(32 GB mmap · 64 GB rec)* | `20.3 GiB` Q8_0 n-gram/PLE + `8.9 GiB` cold pool/runtime (`~33–36 GiB` HWM) |
| **Qwen4-35B-A3B `EXL3 4.17bpw`** | **16 GB** *(15.95 GiB)* / **48 GB** min *(32 GB `Q4_PLE_MLOCK=0` · 64 GB rec)* | **16 GB** *(15.95 GiB)* / **48 GB** min *(32 GB `Q4_PLE_MLOCK=0` · 64 GB rec)* | **24 GB+** *(16 GB caps @ 128K; untested)* | **24 GB+** *(16 GB caps @ 128K; untested)* | `19.4 GiB` mlocked PLE table + `6.3 GiB` INT8 cold experts + runtime |
| **Mistral 5 Nano `IQ3_S`** | **16 GB** *(15.27 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96 GB rec)* | **16 GB** *(15.48 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96–128 GB rec)* | **16 GB** *(15.80 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 128 GB rec)* | — *(204.8K max configured)* | `37.2 GiB` GGUF mmap + `22.6 GiB` prewarmed sidecar + snapshots (`0.8 / 1.3 / ≤10 GiB`) |
| **Mistral 5 Nano `IQ3_XXS`** | **16 GB** *(15.26 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96 GB rec)* | **16 GB** *(15.48 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96–128 GB rec)* | **16 GB** *(15.79 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 128 GB rec)* | — *(204.8K max configured)* | `34.5 GiB` GGUF mmap + `22.6 GiB` prewarmed sidecar + snapshots (`0.8 / 1.3 / ≤10 GiB`) |

### Upstream quality retention vs original (as reported by each publisher)

*Verbatim numbers published by each upstream quantizer (fetched 2027-01-01), kept strictly separate from CitrusMaxima's own measured quality gates in [QUALITY.md](QUALITY.md).*

| Checkpoint (`bpw`) | Publisher | Published metric vs original | Verbatim published value |
|---|---|---|---|
| **Qwen4 `GSQ-RCO Q3_K`** (`3.700` payload / `3.50` upstream bpw) | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 4-bench task-avg recovery vs BF16 (`xhigh`: AIME25, GPQA-D, LCB v6, DeepSWE 1.1) | **99.8%** (`79.26` vs `79.44`) |
| **Qwen4 `EXL3 4.17bpw_h5_ng8`** (`4.17` nominal bpw) | [turboderp](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) | In-domain trace mean KLD & PPL (`HF BF16: 1.43985`, noise floor `0.02378`) | **KLD 0.0471** · **PPL 1.4637** *(% retention not published)* |
| **Mistral 5 `GSQ-RCO IQ3_S`** (`3.357` payload / `3.25` upstream bpw) | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | 5-bench task-avg recovery vs official MXFP4 (`high`: AIME25, GPQA-D, LCB v6, TB 2.1, DeepSWE 1.1) | **99.9%** (`85.76` vs `85.88`) |
| **Mistral 5 `GSQ-RCO IQ3_XXS`** (`3.109` payload / `3.00` upstream bpw) | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | 5-bench task-avg recovery vs official MXFP4 (`high`) | **99.8%** (`85.69` vs `85.88`) |
| Served model id | `qwen4-35b-a3b` | `qwen4-35b-a3b-exl3` | `nemochonk` | `nemochonk` |
| Final PPL gate | 2.90975489 (≤ 2.9112) | 2.91097674 (≤ 2.9196) | 6.0463524317 (≤ 6.050) | 6.0805354221 (≤ 6.0806) |

Hardware scope: the reference build and verification target is Ampere
`sm_86` 16 GB (RTX A5000 Laptop 16 GB). 24 GB+ Ampere cards (RTX 3090,
RTX A5000 Desktop) provide more KV headroom; they are not separately
benchmarked in this repository, while Qwen4 Q3_K with speculative decoding
and `k6v4rot` already keeps 256/256 hot experts resident on 16 GB. Smaller
8–12 GB cards are not primary targets; Blackwell and Hopper are untested.

## 9. Licensing

- Qwen4-35B-A3B base weights, Qwen4 EXL3 and the Qwen4 tokenizer are published
  under the upstream model licenses (see each Hugging Face repository).
- GSQ-RCO quantized weights and mmproj are distributed by ISTA-DASLab under
  their repository's license terms.
- DFlash2 drafter is distributed by RadixArk under its repository license.
- Mistral 5 Nano / NemoChonk base model and its GSQ-RCO quantizations,
  MXFP4 MTP drafter and Pixtral mmprojs are distributed under the Mistral 5
  Ecosystem Open Weight License (see the Hugging Face repositories).
- Muse Glimmer 1.5 30B base model, GSQ-RCO `IQ3_XXS` GGUF, DFlash-2 drafter and
  Q8_0 `mmproj` are distributed under their Hugging Face repository license
  terms (see `meta-models/Muse-Glimmer-1.5-30B` and
  `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`).
- The Mistral 5 host-down sidecar is generated locally from the model weights
  and is derivative data under the same license; it is not included in this
  repository.
- CitrusMaxima engine source code is licensed under Apache-2.0 (see
  [LICENSE](../LICENSE), [NOTICE](../NOTICE) and
  [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)). Model weights are not
  bundled in this source repository.
