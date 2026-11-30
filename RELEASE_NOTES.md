# OA v0.19.9 — Experimental Rust and Python preview

## Highlights

- Managed Rust and Python training includes weighted evaluation, metric
  history, and best-checkpoint selection. Rust also adds microbatch accumulation.
- BatchNorm preserves running statistics across replay. Captured AMP resume
  was verified after an overflow against an uninterrupted run on Iris Xe
  and llvmpipe.
- Python-authored vector environments can use the shared eager PPO driver.
- The standalone SDK companion contains the runnable qualification workloads.

## Compatibility

Training uses `Training`, `TrainingConfig`, `RolloutTraining`, and
`RolloutTrainingConfig`. Ordinary native checkpoints write OAM v3. AdamW
checkpoints with distinct logical and applied step counts write v4 and
require an updated reader. Existing v1–v3 checkpoints remain readable.

## Scope

OA remains Experimental. Exact stochastic resume, compiled Python
environments, broader Python parity, and distributed training remain open.
