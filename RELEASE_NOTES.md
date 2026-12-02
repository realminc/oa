# OA v0.20.1 — Experimental Rust and Python preview

## Summary

OA v0.20.1 optimizes OA's canonical Vulkan post-quantum (ML-DSA / ML-KEM) and
Keccak (SHA-3 / SHAKE / Merkle) compute kernels, delivering up to 14.9× faster
ML-DSA-65 batch signature verification on Intel Iris Xe while shrinking shared
memory below 16 KiB so all ML-DSA parameter sets execute cleanly on 32 KiB
Vulkan devices such as `llvmpipe`.

## Highlights

- **Scalarized Keccak-f[1600] (`keccak.slang`):** replaces per-thread stack
  arrays in `keccak_f1600_u32` with 25 SSA `uint2` registers, branchless
  constant-shift rotations, and switch-indexed round constants, improving
  ML-DSA, ML-KEM, SHA3, SHAKE, and Keccak Merkle kernels across the board.
- **Sub-16 KiB ML-DSA batch verifier (`mldsa_mu.slang`, `mldsa_verify_mu.slang`):**
  splits FIPS 204 Stage-1 `mu` hashing into a zero-SLM `[64, 1, 1]` kernel and
  packs Stage-2 verification into `15,720 B` (`15.35 KiB <= 16 KiB`) workgroup
  shared memory, running all `16 / 30 / 56` `ExpandA` SHAKE-128 streams in a
  single register-local wave fused with column-major `A * z_mont`, shift/mask
  batched NTT/INTT, and parallel `UseHint` / `w1` packing.
- **Register-local `wg_keccak` for device-secret PQC:** updates ML-DSA
  keygen/sign/prehash and ML-KEM kernels to run Keccak permutations in
  registers rather than shared memory.
- **Software Vulkan 32 KiB admission:** ML-DSA-44, ML-DSA-65, and ML-DSA-87
  batch verification now admit and pass on 32 KiB shared-memory Vulkan devices
  (`llvmpipe`), where `v0.20.0`'s `34,944 B` workgroup memory failed admission.

## Performance

Exploratory characterization on Intel Iris Xe Graphics (ADL GT2, Surface
Laptop 5, Mesa 26.3.1 ANV, Vulkan 1.4.363):

- **ML-DSA-65 `batch=1024`:** `427.90 ms` (`2,393 sig/s`) in `v0.20.0` →
  `30.67 ms` (`33,393 sig/s`, **13.95×**) end-to-end and `28.70 ms`
  (`35,684 sig/s`, **14.91×**) captured.
- **ML-DSA-44 / 65 / 87 `batch=4096` (`gpu_captured`):** `44,524` / `41,548` /
  `33,888 sig/s` (5.2×–10.0× over single-threaded CPU and 1.6×–2.8× over
  12-thread CPU).
- **Small-batch crossover:** CPU remains faster at `batch=1` and 12-thread CPU
  remains faster at `batch=16`; GPU overtakes all 12 CPU threads at `batch>=64`
  (ML-DSA-65/87) and `batch>=256` (ML-DSA-44).

## Compatibility and migration

- Fully backwards-compatible drop-in patch release over `0.20.0`. No public
  Rust or Python API signatures, checkpoint formats, or operation schemas break.

## Verification

- Intel Iris Xe full `crypto` integration suite (`OA_TEST_SLOW=1`): 84/84 pass.
- Software Vulkan `llvmpipe` (32 KiB shared memory limit): ML-DSA suite 9/9
  pass plus independent RustCrypto `ml-dsa` oracle pass across ML-DSA-44/65/87.
- Khronos Core + Synchronization validation (`VK_LAYER_VALIDATE_SYNC=1`):
  ML-DSA suite 9/9 pass with zero validation errors.
- Full Rust test suite (`cargo test --all-features`), `cargo clippy --all-targets
  --all-features -- -D warnings`, `cargo fmt --check`, Python suite (928 tests),
  schema generation (`tool/oa gen fn --check`), and determinism drift checks pass.

## Known limitations

- OA remains Experimental. Single-item device-secret `mldsa_sign` for
  ML-DSA-65/87 remains unbatched on a single workgroup; multi-device execution,
  BF16 lowering, and cross-vendor PQC performance qualification remain open.

## Upgrade

Update `oarust` to `0.20.1` (`Cargo.toml`) or `oapython` to `0.20.1` (`pip` /
`uv`).
