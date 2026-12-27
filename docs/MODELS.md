# Models

CitrusMaxima supports Qwen4-35B-A3B from two first-class checkpoint families. Both reproduce the same model architecture and tokenizer; choose based on VRAM/quality/speed trade-offs.

## Supported checkpoints

### 1. Qwen4-35B-A3B — GSQ-RCO Q3_K (recommended default)

- **Upstream base model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Quantized GGUF repository:** [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- **Quantization:** mixed-precision GSQ-RCO Q3_K (~3.25–3.5 bpw class across the tensor allocation; see the repo's `tensor-allocation/` file).

Required files from the repository:

| File | Size | Role |
|---|---:|---|
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` | 16,614,736,160 B | Main Q3_K model shard |
| `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` | 21,760,487,616 B | Shared Q8_0 n-gram/PLE table; loaded as shard 2 (`per_layer_token_embd.weight`) |
| `mmproj-Qwen4-35B-A3B-BF16.gguf` | 902,822,048 B | BF16 vision projector (optional; required for image input) |

> **Shard 2 naming:** the engine expects the n-gram/PLE GGUF to be named `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf` beside shard 1. `scripts/download_models.sh` downloads the Q8_0 n-gram table and creates this symlink automatically.

Manual setup:

```bash
pip install -U "huggingface_hub[cli]"
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir models/gsq-rco-q3-k
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --local-dir models/gsq-rco-q3-k
ln -sf ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf
```

Why Q3_K is the default:

- Highest verified throughput: 24.56 s / **2,600.5 tok/s** on a 63,874-token prompt (RTX A5000 Laptop 16 GB).
- Full 256/256 hot experts in VRAM up to 197K+ tokens; native 256K context support on 16 GB with Elastic KV.
- HumanEval 152/164 (92.68%) @ 386.86 tok/s with speculative decoding.
- Prompt/vision support via `mmproj-Qwen4-35B-A3B-BF16.gguf`.

### 2. Qwen4-35B-A3B — EXL3 4.17bpw_h5_ng8

- **Repository / revision:** [turboderp/Qwen4-35B-A3B-exl3 @ `4.17bpw_h5_ng8`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/tree/4.17bpw_h5_ng8)
- **Format:** native EXL3 trellis weights; 4.17 bpw class; includes `model.visual.*` 6-bit vision tower, `mtp4.safetensors` MTP drafter block, and `ngram_embedding.safetensors` PLE table.

The full revision snapshot is required (~41 GB), including the three model shards, `ngram_embedding.safetensors`, `mtp4.safetensors` and the tokenizer files.

```bash
hf download turboderp/Qwen4-35B-A3B-exl3 \
  --revision 4.17bpw_h5_ng8 \
  --local-dir models/qwen4-exl3-4.17bpw
```

Notable files:

| File | Size |
|---|---:|
| `model-00001-of-00003.safetensors` | 8,261,653,898 B |
| `model-00002-of-00003.safetensors` | 8,296,307,522 B |
| `model-00003-of-00003.safetensors` | 3,186,181,240 B |
| `ngram_embedding.safetensors` | 20,800,491,544 B |
| `mtp4.safetensors` | 471,453,567 B |
| `tiktoken.model` | 4,827,458 B |

Why choose EXL3:

- Slightly better WikiText-2 PPL (6.50523 vs. 6.55007 on the 32-chunk slice).
- Native 6-bit `model.visual.*` vision tower and EXL3 MTP block.
- Fits 128K context on 16 GB via Elastic KV (224–228/256 hot experts).
- Decode: 90.5 tok/s plain `tg128@8K`, up to ~140 tok/s in 16-token agent decode with DFlash2+suffix (see [BENCHMARKS.md](BENCHMARKS.md)).

### 3. DFlash2 drafter (optional, recommended)

- **Repository:** [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **Files:** `config.json` (2,072 B), `model.safetensors` (790,326,352 B)
- **Usage:** `--drafter dflash2+suffix --dflash2-dir models/dflash2`
- **Result:** exact stochastic speculative decoding; Q3_K `tg512@8K` rises from 101.0 to **129.7 tok/s**, `tg512@128K` from 76.7 to **131.4 tok/s**.

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/dflash2
```

### 4. Shared tokenizer & expert profile

- **Tokenizer:** `bench/tiktoken.model` (4,827,458 B) is bundled with the repository and matches the Qwen4 `tiktoken.model` asset from the base model. It is located automatically when running from the repository root; override with `--tokenizer <path>` or `Q4_TIKTOKEN_MODEL`.
- **Expert placement profile:** `configs/expert_freq_balanced.bin` (81,920 B) stores per-layer expert frequency counts used to choose hot experts deterministically. Pass it with `--expert-profile configs/expert_freq_balanced.bin`. It is optional; omitting it allows the VRAM planner to pick a placement.

## Model requirements at a glance

| | Q3_K | EXL3 4.17bpw_h5_ng8 |
|---|---|---|
| Disk footprint | ~38.4 GB + ~0.9 GB mmproj | ~41.1 GB |
| Required GPU VRAM | 16 GB (recommended minimum) | 16 GB (recommended minimum) |
| Context capacity | up to 262,144 tokens on 16 GB | up to 131,072 tokens on 16 GB |
| Vision | BF16 `mmproj` GGUF | Native 6-bit `model.visual.*` |
| Speculative drafters | DFlash2 + suffix | DFlash2 + suffix; MTP |
| Best for | Maximum speed, long context, lowest load time | Slightly lower PPL, EXL3/MTP ecosystem |

## Roadmap models (not yet supported)

CitrusMaxima is designed around Qwen4-35B-A3B today. Future model work includes Mistral 5 Nano (NemoChonk 95B-A7B) on GSQ-RCO IQ3_S. Reference artifacts:

- [ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)
- [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

The current release does not load these checkpoints. Watch the roadmap section in [ARCHITECTURE.md](ARCHITECTURE.md) for updates.

## Licensing

- Qwen4-35B-A3B base weights, Qwen4 EXL3 and the Qwen4 tokenizer are published under the upstream model licenses (see each Hugging Face repository).
- GSQ-RCO quantized weights and mmproj are distributed by ISTA-DASLab under their repository's license terms.
- DFlash2 drafter is distributed by RadixArk under its repository license.
- CitrusMaxima engine code is licensed under Apache-2.0 (see [LICENSE](../LICENSE)).
