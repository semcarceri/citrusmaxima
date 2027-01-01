## Summary

<!-- What problem does this PR solve, and why is this the right approach? -->

## Changes

<!-- Bullet list of the concrete changes and affected subsystems. -->

## Validation

<!--
List exact commands run and measured results. State what was not run
(for example, GPU-only checks on a host-only machine). Do not mix measured
numbers with projections.
-->

- [ ] `./scripts/smoke_fresh_clone.sh --with-host-tests` passes (or equivalent CI commands)
- [ ] Additional GPU / model-dependent checks (if applicable):
  - Command / result:

## Checklist

- [ ] Code is clean-room original work; no code was copied from another inference engine.
- [ ] New third-party assets or dependencies have a reviewed license and an entry in `THIRD_PARTY_NOTICES.md` / `NOTICE` when applicable.
- [ ] No model weights or large binaries are committed.
- [ ] No private markers, secrets, absolute home paths, LAN IPs or scratch paths were added.
- [ ] CUDA kernels (if touched) show 0 bytes stack frame and 0 bytes spill stores/loads in `ptxas -v`.
- [ ] Correctness/quality gates were not weakened, skipped or disabled; deterministic/speculative/prefix/vision parity results are reported where relevant.
- [ ] Docs/flags/defaults were updated to match behavior; new relative links resolve.
- [ ] Benchmark numbers (if any) include binary commit/SHA and protocol; capped and uncapped results are not mixed in one table.
- [ ] `configs/expert_freq_balanced.bin` and other calibrated/read-only assets were not modified without evidence.

## Notes for reviewers

<!-- Trade-offs, follow-ups, or decisions needed. -->
