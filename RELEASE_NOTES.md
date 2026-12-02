# OA v0.20.0 — Experimental Rust and Python preview

## Highlights

- **License change to Apache-2.0:** OA (`oarust` and `oapython`) is now
  licensed under the Apache License, Version 2.0.
- **Exact training and RL resume:** `.runstate` v2 persists per-module
  Dropout RNG streams, callback/early-stop criteria, scheduler state, and
  `GradScaler` state; off-policy DQN and SAC exact resume are qualified in
  both Rust and Python.
- **Runtime- and fit-scoped precision & capture visibility:**
  `PrecisionPolicy::enter(runtime)` returns a nestable `PrecisionScope` guard;
  managed fits accept `precision` and `scaler` options in Rust and Python,
  fail closed when FP16 storage lacks a `GradScaler`, and publish
  `EffectivePrecision` and `CaptureEligibility`.
- **Complete single-device Python ML facade parity:** adds
  `PrefetchDataLoader`, `TrainingSession` attachment, `Module` / `ScopedEval`,
  optimizer parameter groups, composable loss options, `GradScaler`,
  `PrecisionScope`, and `CaptureEligibility`.
- **Metrics, sinks, and compiled PPO diagnostics:** adds device top-k,
  streaming ROC-AUC / PR-AUC, update clocks, bus-fed CSV/summary sinks, and
  in-graph compiled PPO `approx_kl` / `clip_fraction`.
- **Core and documentation updates:** fixes quaternion sign extraction in
  `quat_from_rotation_rows` with unit tests, and updates Realm website and
  developer documentation links.

## Compatibility

- Ordinary native checkpoints write OAM v3; AdamW checkpoints with distinct
  logical and applied step counts write v4; existing v1–v3 checkpoints remain
  readable.
- `.runstate` v2 adds per-module Dropout RNG stream persistence and callback
  criteria while preserving structured resume validation.

## Scope

OA remains Experimental. Multi-device / distributed execution, hardware-gated
BF16 lowering, and broader cross-vendor hardware qualification remain open.
