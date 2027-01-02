# Third-Party Notices

CitrusMaxima engine source code is licensed under the Apache License 2.0 (see `LICENSE`). Model weights, tokenizer assets and evaluation datasets are distributed by their respective upstream projects under their own licenses and are not included in this source repository.

## Clean-room statement

Except for the generated Unicode range tables identified below (MIT-licensed data derived from `llama.cpp`) and the public-domain/MIT image decoder `stb_image.h`, the CitrusMaxima inference engine, CUDA kernels, server and tools in this repository are an original implementation. No source code from third-party inference engines (including llama.cpp/ggml, ExLlamaV3, Seppia, Strata or NInfer) is copied, vendored, or linked into the engine binaries.

## Runtime code and generated data

- **stb_image v2.30** (`src/vision/stb_image.h`) — public domain or MIT license, at the user's choice. See the license header in the file. Used for PNG/JPEG/BMP/PNM image decoding.
- **CUDA Toolkit / NVIDIA CUDA runtime and driver** — linked at build/run time under the NVIDIA CUDA Toolkit license.
- **Unicode category and whitespace tables** (`src/m5/m5_tokenizer_unicode.inc`) — generated from `src/unicode-data.cpp` in [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License). The generated file header credits `Copyright (c) 2023-2026 The ggml authors / llama.cpp contributors`; the upstream `llama.cpp` license reads as follows:

  ```text
  MIT License

  Copyright (c) 2023-2026 The ggml authors

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.
  ```

  Only these generated Unicode range tables are derived from `llama.cpp`; they are included as data for the from-scratch Mistral 5 (Tekken) tokenizer pre-tokenizer. No `llama.cpp` or `ggml` runtime code is linked into the engine.

## Models, tokenizer assets and vision projectors

### Qwen4-35B-A3B

- **Qwen4-35B-A3B base model and tokenizer** — [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Apache License 2.0. The bundled `bench/tiktoken.model` is the Qwen4 tokenizer asset from the base model distribution; it is used by the Qwen4 CLI/server and not by Mistral 5.
- **Qwen4-35B-A3B GSQ-RCO GGUF** — [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF). Files referenced by the downloader and server: `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf`, the shared Q8_0 n-gram/PLE table `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (wired as shard 2 via a local symlink), and the BF16 vision projector `mmproj-Qwen4-35B-A3B-BF16.gguf`. See the repository and its `README.md` for quantization and license details.
- **Qwen4-35B-A3B EXL3 4.17bpw** — [turboderp/Qwen4-35B-A3B-exl3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) (revision `4.17bpw_h5_ng8`), Apache License 2.0. Includes the native 6-bit `model.visual.*` vision weights, `mtp4.safetensors` and `ngram_embedding.safetensors`.
- **Qwen4-35B-A3B DFlash2 drafter** — [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), Apache License 2.0.

### Mistral 5 Nano / NemoChonk-95B-A7B-Preview

- **Base model** — [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Nano). Distributed under the Mistral 5 Ecosystem Open Weight License; weights are not bundled in this repository.
- **GSQ-RCO GGUF quantizations** — [ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF), quantized by ISTA-DASLab using GSQ/RCO. Distributed under the license in that repository (`LICENSE.md`, Mistral 5 Ecosystem Open Weight License). Checkpoint files referenced: `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` and `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf`.
- **MTP draft model** — `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, distributed in the same GSQ-RCO GGUF repository under the same license. The M5 engine consumes its MXFP4 draft-head weights.
- **Pixtral vision projector** — `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (default) and `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (optional), distributed in the same GSQ-RCO GGUF repository under the same license. Used for image input (Pixtral vision encoder).
- **Tokenizer** — Mistral 5's Tekken tokenizer is read from the model's GGUF metadata (`tokenizer.ggml.*`) at load time; it is not bundled in this repository. (`bench/tiktoken.model` is the Qwen4 tokenizer asset and is not used for Mistral 5.)
- **Optional host-down sidecar** (`*.down_sidecar.bin`) — generated locally from the quantized GGUF weights by the included `m5_host_down_sidecar` host tool. Sidecars are not distributed in this repository and are derivative data of the model weights under the same license.

### Muse Glimmer 1.5 30B

- **Base model** — [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), Apache License 2.0. Weights are not bundled in this repository.
- **GSQ-RCO GGUF quantization, DFlash-2 drafter and vision projector** — [ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF). Files referenced by the downloader and server: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`, `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` and the optional Q8_0 vision projector `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`. See the repository for quantization and license details.
- **Tokenizer** — read from the model's GGUF metadata at load time; it is not bundled in this repository.

## Benchmarks and evaluation data

- **WikiText-2**, **HumanEval** and other public evaluation datasets are referenced by name only; dataset files are not bundled. Follow the respective upstream licenses when downloading or redistributing evaluation corpora.
- Public benchmark comparisons reference unmodified third-party inference engines by name and version only for comparison; their code, weights and licenses remain with their respective authors.
