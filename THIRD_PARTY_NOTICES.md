# Third-Party Notices

CitrusMaxima engine source code is licensed under the Apache License 2.0 (see `LICENSE`). Model weights and tokenizer files are distributed by their respective upstream projects under their own licenses and are not included in this source repository.

## Runtime code

- **stb_image v2.30** (`src/vision/stb_image.h`) — public domain or MIT license, at the user's choice. See the license header in the file. Used for PNG/JPEG/BMP/PNM image decoding.
- **CUDA Toolkit / NVIDIA CUDA runtime and driver** — linked at build/run time under the NVIDIA CUDA Toolkit license.

## Models and tokenizer

- **Qwen4-35B-A3B base model and tokenizer** — [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Apache License 2.0. The bundled `bench/tiktoken.model` is the Qwen4 tokenizer asset from the base model distribution.
- **Qwen4-35B-A3B GSQ-RCO GGUF** — [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF). See the repository and its `README.md` for quantization and license details.
- **Qwen4-35B-A3B EXL3 4.17bpw** — [turboderp/Qwen4-35B-A3B-exl3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) (revision `4.17bpw_h5_ng8`), Apache License 2.0.
- **Qwen4-35B-A3B DFlash2 drafter** — [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). See the repository license.

## Benchmarks and evaluation data

- **WikiText-2**, **HumanEval** and other public evaluation datasets are referenced by name only; dataset files are not bundled. Follow the respective upstream licenses when downloading or redistributing evaluation corpora.
- Competitive benchmark comparisons reference unmodified third-party inference engines by name and version; their code and licenses remain with their respective authors.
