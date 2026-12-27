# Configurations

- `expert_freq_balanced.bin` — 81,920-byte calibrated expert-usage profile for Qwen4-35B-A3B. Format: `40 layers × 256 experts` little-endian `uint64_t` frequency counts (trimmed/balanced calibration workload). Pass to the CLI/server with `--expert-profile configs/expert_freq_balanced.bin`.

The profile is optional. When omitted, the VRAM planner falls back to its automatic expert placement.
