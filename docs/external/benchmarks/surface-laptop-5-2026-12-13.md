# Surface Laptop 5 VLM benchmark · December 13, 2026

**Status:** Development evidence, not canonical qualification. The host reported
a `powersave` CPU governor and package temperatures of 56–77 C during the run,
above the 65 C admission gate used by the canonical runner, so clock and
thermal provenance is recorded rather than certified.

This report compares three implementations across the matched 50-workload
VLM suite in `F32` and `F64`: upstream **GLM 1.1.0** (scalar reference),
the same GLM build with **`GLM_FORCE_INTRINSICS`** (its SIMD backend), OA's
C++ `oa::vlm`, and the Rust `vlm` crate. Each cell is the median of 7
fresh-process medians; every process ran 3 warmups and 15 interleaved
samples of 65,536 deterministic items pinned to logical CPU 2. All 100
per-precision checksum oracles passed in every run.

## Provenance

| Field | Value |
|---|---|
| Host | Surface Laptop 5, Intel Core i7-1265U, 12 logical CPUs |
| Kernel | Linux 7.3.5-arch1-1-surface |
| C++ | Clang 23.1.5, C++20, `-O3 -DNDEBUG -march=native` |
| Rust | rustc 1.98.1, release `opt-level 3` (oasdk `bench_core_vlm`) |
| GLM | 1.1.0 source archive (`VulkanReference/glm-master`) |
| OA C++ source | `oacpp` `test/cpp/core/vlm/benchVlm.cpp` + `source/cpp/lib/oa/core/assert.cpp`, header-only `oa::vlm` |
| Rust source | `oasdk` `src/rs/benchmarks/core/bench_vlm.rs` against `vlm` crate at `abca48ae` |
| Governor/thermal | `powersave`; package 56–77 C during measurement |
| Stability | `mat4_mul` F32: Rust median 22.051 ns/item, 4.53% relative MAD, 13.5% spread |

The ratio column is implementation time divided by scalar-GLM time; lower is
better. **Arithmetic** cases are equivalent valid-input work.
**Hardened** cases compare each OA checked/fail-closed contract against a raw
GLM operation — they expose validation cost, not like-for-like speed.

## Headline

| Suite | oa::vlm C++ / GLM | vlm Rust (baseline `abca48ae`) / GLM | vlm Rust (Pass-2) / GLM | GLM SIMD / GLM |
|---|---:|---:|---:|---:|
| F32 arithmetic (27 cases) | **0.813** | **0.978** | **0.829** | 0.969 |
| F32 hardened (23 cases) | 1.984 | 3.119 | 1.338 | 0.975 |
| F64 arithmetic (27 cases) | **0.868** | **0.786** | **0.850** | 1.051 |
| F64 hardened (23 cases) | 1.784 | 2.760 | 1.139 | 1.019 |

*The `vlm Rust (Pass-2) / GLM` column comes from the same-day 7-round
interleaved run in [Second optimization pass](#second-optimization-pass-same-host-same-day)
below (`rustc 1.98.1`, `-C target-cpu=native`, matched against the same
Clang 23.1.5 GLM 1.1.0 scalar and SIMD builds); the original baseline and
`oa::vlm` C++ columns are preserved verbatim for provenance.*

Findings:

- `GLM_FORCE_INTRINSICS` is a wash on this host: 0.969x F32 / 1.051x F64
  geometric mean versus scalar GLM. The auto-vectorized scalar build already
  captures most of the available width; the explicit SIMD backend does not
  change the comparison's conclusion.
- Rust `vlm` leads GLM on F64 arithmetic (0.786x) and sits at parity on F32
  arithmetic (0.978x), but with several specific regressions:
  `mat4_determinant` (6.7x), `mat4_mul` (1.5x), `quat_mul` (1.6x),
  `mat3_mul` (1.2x), and the `vec2`/`vec3`/`vec4` small-vector family
  (1.0–1.4x). These are the optimization backlog.
- Hardened checked operations cost ~3x in Rust (2.8–3.1x geomean) — the
  `try_`/validation price of the fail-closed contract, consistent with the
  C++ side's ~2x.

## Per-case results
### F32 arithmetic

| Case | GLM ns | GLM SIMD ns | oa::vlm C++ ns | vlm Rust ns | C++/GLM | Rust/GLM |
|---|---:|---:|---:|---:|---:|---:|
| `compose_trs` | 26.080 | 25.315 | 7.431 | 15.206 | **0.285x** | **0.583x** |
| `mat3_add` | 3.829 | 3.964 | 3.410 | 2.835 | **0.890x** | **0.740x** |
| `mat3_determinant` | 1.330 | 1.428 | 1.335 | 1.651 | 1.004x | 1.241x |
| `mat3_mul` | 6.015 | 6.316 | 4.485 | 7.415 | **0.746x** | 1.233x |
| `mat3_transpose` | 1.470 | 1.532 | 1.459 | 1.482 | **0.993x** | 1.009x |
| `mat3_vec3` | 2.205 | 2.172 | 1.877 | 2.135 | **0.851x** | **0.968x** |
| `mat4_add` | 7.189 | 7.170 | 6.818 | 6.378 | **0.948x** | **0.887x** |
| `mat4_determinant` | 5.519 | 4.839 | 5.615 | 36.756 | 1.017x | 6.660x |
| `mat4_mul` | 14.496 | 14.401 | 8.021 | 22.051 | **0.553x** | 1.521x |
| `mat4_transpose` | 3.408 | 3.507 | 3.331 | 2.557 | **0.977x** | **0.750x** |
| `mat4_vec4` | 4.530 | 3.513 | 3.932 | 2.228 | **0.868x** | **0.492x** |
| `quat_mul` | 2.736 | 2.815 | 2.726 | 4.365 | **0.996x** | 1.595x |
| `scale_matrix` | 2.074 | 2.065 | 0.759 | 0.717 | **0.366x** | **0.346x** |
| `transform_direction` | 4.235 | 4.352 | 3.355 | 2.312 | **0.792x** | **0.546x** |
| `transform_point` | 3.355 | 4.243 | 2.850 | 2.253 | **0.849x** | **0.672x** |
| `translation_matrix` | 2.215 | 2.212 | 0.758 | 0.717 | **0.342x** | **0.323x** |
| `vec2_add` | 0.546 | 0.607 | 0.546 | 0.608 | 1.001x | 1.114x |
| `vec2_dot` | 0.549 | 0.602 | 0.548 | 0.608 | **0.999x** | 1.107x |
| `vec3_add` | 0.693 | 0.755 | 0.715 | 0.892 | 1.033x | 1.288x |
| `vec3_component_mul` | 0.685 | 0.742 | 0.691 | 0.773 | 1.008x | 1.127x |
| `vec3_cross` | 1.091 | 1.184 | 1.088 | 1.488 | **0.997x** | 1.364x |
| `vec3_dot` | 0.615 | 0.669 | 0.628 | 0.758 | 1.022x | 1.233x |
| `vec3_lerp` | 1.327 | 1.406 | 1.117 | 1.144 | **0.842x** | **0.861x** |
| `vec3_reflect` | 1.892 | 2.004 | 1.418 | 1.891 | **0.750x** | **0.999x** |
| `vec3_refract` | 2.671 | 2.827 | 2.701 | 3.225 | 1.012x | 1.208x |
| `vec4_add` | 1.072 | 1.103 | 0.968 | 1.154 | **0.904x** | 1.077x |
| `vec4_dot` | 0.865 | 0.911 | 0.868 | 1.009 | 1.004x | 1.167x |

### F32 hardened

| Case | GLM ns | GLM SIMD ns | oa::vlm C++ ns | vlm Rust ns | C++/GLM | Rust/GLM |
|---|---:|---:|---:|---:|---:|---:|
| `affine_inverse_checked` | 9.475 | 9.439 | 41.063 | 78.483 | 4.334x | 8.283x |
| `decompose_trs_checked` | 74.177 | 73.220 | 88.373 | 76.662 | 1.191x | 1.034x |
| `look_at_checked` | 13.031 | 12.680 | 27.267 | 60.315 | 2.093x | 4.629x |
| `mat3_inverse_checked` | 5.477 | 5.367 | 22.990 | 45.005 | 4.197x | 8.216x |
| `mat4_inverse_checked` | 24.173 | 24.132 | 30.987 | 78.431 | 1.282x | 3.245x |
| `normal_matrix_checked` | 6.485 | 6.430 | 30.216 | 63.933 | 4.659x | 9.858x |
| `perspective_checked` | 11.501 | 11.202 | 22.771 | 35.842 | 1.980x | 3.116x |
| `project_point_checked` | 3.197 | 3.113 | 4.583 | 4.791 | 1.434x | 1.498x |
| `quat_inverse_checked` | 2.558 | 2.713 | 7.819 | 12.467 | 3.056x | 4.873x |
| `quat_nlerp` | 3.104 | 3.193 | 7.021 | 12.948 | 2.262x | 4.172x |
| `quat_normalize` | 2.448 | 2.599 | 3.150 | 3.402 | 1.287x | 1.390x |
| `quat_rotate` | 2.946 | 3.113 | 4.100 | 4.765 | 1.392x | 1.617x |
| `quat_slerp` | 18.494 | 19.230 | 29.646 | 43.754 | 1.603x | 2.366x |
| `quat_to_mat4` | 3.729 | 3.839 | 5.224 | 9.890 | 1.401x | 2.652x |
| `vec2_normalize` | 1.734 | 1.885 | 2.012 | 2.254 | 1.161x | 1.300x |
| `vec3_angle_checked` | 13.499 | 14.297 | 15.025 | 36.917 | 1.113x | 2.735x |
| `vec3_distance` | 1.001 | 1.091 | 0.960 | 2.250 | **0.959x** | 2.248x |
| `vec3_length` | 0.911 | 0.976 | 1.499 | 1.781 | 1.645x | 1.955x |
| `vec3_normalize` | 1.918 | 2.027 | 2.774 | 3.313 | 1.446x | 1.727x |
| `vec3_project_checked` | 1.821 | 1.929 | 3.176 | 16.855 | 1.745x | 9.257x |
| `vec4_normalize` | 2.380 | 2.458 | 3.297 | 3.494 | 1.385x | 1.468x |
| `viewport_project_checked` | 6.203 | 6.201 | 11.969 | 16.040 | 1.929x | 2.586x |
| `viewport_unproject_checked` | 4.107 | 4.063 | 97.627 | 71.768 | 23.772x | 17.475x |

### F64 arithmetic

| Case | GLM ns | GLM SIMD ns | oa::vlm C++ ns | vlm Rust ns | C++/GLM | Rust/GLM |
|---|---:|---:|---:|---:|---:|---:|
| `compose_trs` | 32.557 | 31.946 | 9.028 | 15.833 | **0.277x** | **0.486x** |
| `mat3_add` | 7.412 | 6.686 | 7.297 | 4.882 | **0.984x** | **0.659x** |
| `mat3_determinant` | 2.945 | 2.858 | 2.777 | 1.800 | **0.943x** | **0.611x** |
| `mat3_mul` | 8.677 | 8.920 | 7.975 | 7.602 | **0.919x** | **0.876x** |
| `mat3_transpose` | 3.046 | 2.871 | 3.143 | 1.550 | 1.032x | **0.509x** |
| `mat3_vec3` | 4.641 | 4.328 | 4.502 | 2.398 | **0.970x** | **0.517x** |
| `mat4_add` | 12.741 | 12.260 | 12.728 | 12.424 | **0.999x** | **0.975x** |
| `mat4_determinant` | 8.814 | 7.412 | 9.088 | 39.637 | 1.031x | 4.497x |
| `mat4_mul` | 14.210 | 13.162 | 13.837 | 22.885 | **0.974x** | 1.610x |
| `mat4_transpose` | 6.884 | 7.390 | 6.789 | 4.170 | **0.986x** | **0.606x** |
| `mat4_vec4` | 8.295 | 8.757 | 8.024 | 5.505 | **0.967x** | **0.664x** |
| `quat_mul` | 3.171 | 3.063 | 3.157 | 3.865 | **0.996x** | 1.219x |
| `scale_matrix` | 2.128 | 2.074 | 0.763 | 0.722 | **0.358x** | **0.339x** |
| `transform_direction` | 8.830 | 8.507 | 8.186 | 6.346 | **0.927x** | **0.719x** |
| `transform_point` | 8.226 | 8.362 | 7.729 | 5.610 | **0.940x** | **0.682x** |
| `translation_matrix` | 2.280 | 2.222 | 0.766 | 0.718 | **0.336x** | **0.315x** |
| `vec2_add` | 0.626 | 0.611 | 0.623 | 0.613 | **0.995x** | **0.980x** |
| `vec2_dot` | 0.598 | 0.608 | 0.631 | 0.604 | 1.054x | 1.009x |
| `vec3_add` | 0.996 | 0.960 | 0.980 | 0.913 | **0.984x** | **0.917x** |
| `vec3_component_mul` | 0.984 | 0.988 | 0.979 | 0.881 | **0.995x** | **0.896x** |
| `vec3_cross` | 1.321 | 1.280 | 1.333 | 1.496 | 1.009x | 1.132x |
| `vec3_dot` | 0.913 | 0.899 | 0.958 | 0.876 | 1.049x | **0.960x** |
| `vec3_lerp` | 1.533 | 1.360 | 1.369 | 1.143 | **0.893x** | **0.745x** |
| `vec3_reflect` | 2.042 | 1.895 | 1.817 | 1.854 | **0.890x** | **0.908x** |
| `vec3_refract` | 3.025 | 3.022 | 2.965 | 3.316 | **0.980x** | 1.096x |
| `vec4_add` | 2.296 | 1.785 | 2.346 | 1.180 | 1.022x | **0.514x** |
| `vec4_dot` | 2.047 | 1.528 | 2.195 | 1.116 | 1.073x | **0.545x** |

### F64 hardened

| Case | GLM ns | GLM SIMD ns | oa::vlm C++ ns | vlm Rust ns | C++/GLM | Rust/GLM |
|---|---:|---:|---:|---:|---:|---:|
| `affine_inverse_checked` | 11.358 | 11.303 | 42.295 | 85.769 | 3.724x | 7.552x |
| `decompose_trs_checked` | 82.959 | 82.934 | 100.607 | 86.357 | 1.213x | 1.041x |
| `look_at_checked` | 14.717 | 14.716 | 30.434 | 59.468 | 2.068x | 4.041x |
| `mat3_inverse_checked` | 6.941 | 6.542 | 27.307 | 67.541 | 3.934x | 9.731x |
| `mat4_inverse_checked` | 22.304 | 21.945 | 36.128 | 89.855 | 1.620x | 4.029x |
| `normal_matrix_checked` | 7.823 | 7.770 | 35.149 | 70.217 | 4.493x | 8.975x |
| `perspective_checked` | 8.869 | 8.887 | 21.369 | 28.714 | 2.409x | 3.237x |
| `project_point_checked` | 2.633 | 2.565 | 4.261 | 6.184 | 1.618x | 2.348x |
| `quat_inverse_checked` | 3.611 | 3.638 | 11.139 | 14.184 | 3.085x | 3.928x |
| `quat_nlerp` | 4.329 | 3.930 | 8.853 | 17.108 | 2.045x | 3.952x |
| `quat_normalize` | 2.841 | 2.822 | 3.469 | 4.165 | 1.221x | 1.466x |
| `quat_rotate` | 3.349 | 3.195 | 4.621 | 4.702 | 1.380x | 1.404x |
| `quat_slerp` | 32.265 | 31.096 | 46.568 | 60.255 | 1.443x | 1.868x |
| `quat_to_mat4` | 3.982 | 3.800 | 7.356 | 10.565 | 1.847x | 2.653x |
| `vec2_normalize` | 3.136 | 3.117 | 3.148 | 3.000 | 1.004x | **0.957x** |
| `vec3_angle_checked` | 10.715 | 10.631 | 14.622 | 36.863 | 1.365x | 3.440x |
| `vec3_distance` | 1.829 | 1.795 | 1.835 | 2.336 | 1.003x | 1.277x |
| `vec3_length` | 1.770 | 1.720 | 1.866 | 1.859 | 1.054x | 1.050x |
| `vec3_normalize` | 3.208 | 3.120 | 3.231 | 4.201 | 1.007x | 1.310x |
| `vec3_project_checked` | 2.099 | 2.163 | 3.544 | 18.317 | 1.688x | 8.724x |
| `vec4_normalize` | 3.305 | 3.271 | 3.601 | 4.105 | 1.090x | 1.242x |
| `viewport_project_checked` | 5.334 | 5.161 | 12.478 | 32.447 | 2.339x | 6.083x |
| `viewport_unproject_checked` | 32.828 | 32.727 | 107.207 | 88.792 | 3.266x | 2.705x |


## Post-optimization pass (same host, same day)

A follow-up pass closed the specific Rust regressions listed in the headline
above. Root causes found by disassembly and isolated micro-benchmarks:

1. **By-value `self` receivers on 12-byte `Vec3`.** Indexed call sites such as
   `a[i].length()` forced the vector through a 3-piece stack materialization
   with an overlapping reload — a partial store-forwarding stall worth
   ~5-7x on affected loops (`vec3_distance`, `vec3_refract`, single-array
   `vec3_length`). All non-trait methods across the crate (~160) now take
   `&self`; source-compatible for callers.
2. **Outlined hardened fallbacks.** Slow paths in `length`, `distance`,
   `normalize`, `refract`, and siblings made each function large enough that
   LLVM emitted per-item `call`s inside the reduction loops. Slow paths were
   split into `#[cold] #[inline(never)]` helpers and `#[inline]` applied
   across the public surface.
3. **`Mat4::determinant`** used partial-pivot Gaussian elimination; replaced
   with GLM's closed-form cofactor expansion, which is transpose-invariant
   (`det M = det M^T`) so the column-major formula applies verbatim to
   row-major storage.
4. **`Mat3`/`Mat4` matrix multiply** compiled to pure scalar `mulss` via an
   accumulate-in-place triple loop. Replaced with hand-unrolled per-element
   expressions preserving the exact left-associative `0 + a[r][k]*b[k][c]`
   accumulation the bit-exact contract pins — including the `+0.0` seed,
   which is load-bearing for signed-zero (`-0 + -0 = -0` vs `+0 + -0 = +0`).
5. **`is_finite`** early-exit loops rewritten as branchless folds.

Validation: `matrix_product_contract` bit-exactness tests pass (Mat3/Mat4,
F32/F64, including the signed-zero and special-value sweep), 47/47 `test_vlm`
cases pass, `cargo clippy -p vlm --all-targets -- -D warnings` clean, and the
full `oarust` workspace plus consumers compile unchanged.

### Measured delta (F32, interleaved head-vs-optimized A/B)

Same micro-bench shape as the matched suite (65,536 items, per-item scalar
checksum, 15 samples, pinned CPU 2), 7 interleaved fresh-process rounds of
each binary, median-of-medians. Ratios are robust to the load/thermal drift
that makes cross-run absolute times unreliable on this host.

| Case | Before ns/item | After ns/item | After/Before |
|---|---:|---:|---:|
| `mat4_determinant` | 76.34 | 12.12 | **0.16x** |
| `vec3_distance` | 24.02 | 4.26 | **0.18x** |
| `vec3_refract` | 22.77 | 7.07 | **0.31x** |
| `vec3_lerp` | 4.21 | 2.44 | **0.58x** |
| `vec3_cross` | 4.42 | 2.96 | **0.67x** |
| `vec4_add` | 4.11 | 2.81 | **0.68x** |
| `mat3_mul` | 16.75 | 12.09 | **0.72x** |
| `mat4_add` | 17.72 | 14.40 | 0.81x |
| `mat3_vec3` | 5.07 | 4.31 | 0.85x |
| `vec2_dot` | 1.53 | 1.31 | 0.85x |
| `vec4_normalize` | 7.90 | 6.70 | 0.85x |
| `vec3_reflect` | 4.21 | 3.63 | 0.86x |
| `vec2_add` | 1.51 | 1.38 | 0.91x |
| `mat4_mul` | 41.56 | 37.67 | 0.91x |
| `mat4_transpose` | 12.04 | 10.92 | 0.91x |
| `mat3_add` | 7.84 | 7.71 | 0.98x |
| `mat3_determinant` | 4.51 | 4.40 | 0.98x |
| `vec3_add` | 2.06 | 1.98 | 0.96x |
| `vec3_dot` | 4.37 | 4.23 | 0.97x |
| `mat4_vec4` | 8.56 | 8.20 | 0.96x |
| `vec3_length` | 4.48 | 4.48 | 1.00x |
| `vec4_dot` | 4.08 | 4.09 | 1.00x |
| `vec3_normalize` | 6.24 | 6.29 | 1.01x |
| `quat_mul` | 7.92 | 8.33 | 1.05x |
| `mat3_transpose` | 6.23 | 6.60 | 1.06x |

Geometric mean over the 25 tracked cases: **0.739x** (26% faster), with no
consistent regression — the `quat_mul` 1.05x and `mat3_transpose` 1.06x
medians are within observed run-to-run drift on this host.

Remaining gap versus GLM is concentrated in the **hardened `_checked`
family** (checked inverses, normal matrix, viewport unproject, slerp), where
the Rust `try_` contract carries finite checks, magnitude scaling, and
condition estimates that raw GLM omits; `oa::vlm` C++ pays a comparable
2-24x on the same cases. That is disclosed contract price, not codegen.

The `mat4_mul` row is bandwidth-bound at this item count (two 4 MiB
operands); compute-side deltas are masked on this loaded host.

## Second optimization pass (same host, same day)

A second pass targeted the remaining arithmetic hotspots (`quat_mul`,
`mat4_determinant`, `compose_trs`) and cut the hardened `try_*` overhead roughly
in half across both precisions while keeping all fail-closed contracts,
`#[repr(C)]` layouts, and bit-exact matrix product accumulation intact:

1. **Private SIMD kernels (`simd.rs`).** Added a private `FloatKernel`
   supertrait on `scalar::sealed::Sealed` with SSE2/AVX/AVX2/FMA
   specializations (and portable fallbacks) for `Quat::mul`, `Mat3`/`Mat4`
   `is_finite` (eliminating an out-of-line `FlattenCompat::fold` call),
   `Mat4::{add, sub, mul_scalar, transpose, mul}`, `Mat4<f64>::determinant`,
   and block 2×2 Laplace `mat4_cofactor_inverse`.
2. **Branchless finite checks and scalar reciprocals.** Replaced `radians` /
   `degrees` with constant multiplies and added branchless IEEE-exact
   `all_finite{2,3,4}` (`((a - a) + ...) == 0.0`), single-division
   `try_normalized`, and `sret`-free unit fast paths for `Quat::try_inverse`
   (12 divisions → 1), `try_rotate`, `try_nlerp`, `try_slerp`,
   `Mat4::try_from_quaternion`, and fused `Mat4::try_compose_trs`.
3. **Closed-form hardened inverses and LICM-hoistable unproject.** Added
   single-division `Mat3::try_inverse_fast` and closed-form cofactor +
   inline-residual `Mat4::try_inverse_fast`/`try_inverse` with cold
   scaled/Gaussian fallbacks, plus call-free `Viewport::try_unproject` so LLVM
   hoists invariant matrix inverses out of loops.
4. **Vector and affine fast paths.** Split `try_project_onto`,
   `try_angle_between`, and `Mat4::try_look_at` into fast paths + cold
   scaled helpers, removed redundant rotation re-checks in
   `try_decompose_affine`, and hoisted reciprocals in `try_perspective`.

### Provenance (Pass-2 run)

| Field | Value |
|---|---|
| Host / Kernel | Surface Laptop 5, Intel Core i7-1265U; Linux `7.3.5-arch1-1-surface` |
| C++ (GLM) | Clang 23.1.5, C++20, `-O3 -DNDEBUG -march=native` (GLM 1.1.0 scalar & `GLM_FORCE_INTRINSICS`) |
| Rust | `rustc 1.98.1`, release `opt-level 3`, `-C target-cpu=native` (Pass-1 at `8d3207f8`/`ec5ad428` vs Pass-2) |
| Methodology | 7 interleaved fresh-process medians pinned to logical CPU 2; 3 warmups + 15 samples of 65,536 deterministic items; 0/100 checksum mismatches |
| Governor / thermal | `powersave`; package 66–70 C during measurement |
| Stability | `mat4_mul` F32: Pass-2 median 7.430 ns/item, 2.91% relative MAD, 11.7% spread |

Validation: `cargo fmt -p vlm -- --check`, `cargo clippy -p vlm --all-targets -- -D warnings`
(both portable and `-C target-cpu=native`), 48/48 portable port tests
(including `vlm_source_has_no_oa_dependencies` and new
`fast_path_boundaries_preserve_fail_closed_contracts`), and 47/47 native
AVX2/FMA release tests pass.

### Headline (Pass-2 interleaved 4-way)

| Suite | Pass-2 / Pass-1 | Pass-2 / GLM | Pass-2 / GLM SIMD | GLM SIMD / GLM |
|---|---:|---:|---:|---:|
| F32 arithmetic (27 cases) | **0.924** | **0.829** | **0.828** | 1.002 |
| F32 hardened (23 cases) | **0.500** | 1.338 | 1.340 | 0.999 |
| F64 arithmetic (27 cases) | **0.966** | **0.850** | **0.845** | 1.005 |
| F64 hardened (23 cases) | **0.488** | 1.139 | 1.139 | 1.000 |

### Per-case results (Pass-2 interleaved 7-round medians)

#### F32 arithmetic

| Case | GLM ns | GLM SIMD ns | Pass-1 Rust ns | Pass-2 Rust ns | Pass-2/Pass-1 | Pass-2/GLM |
|---|---:|---:|---:|---:|---:|---:|
| `compose_trs` | 22.958 | 22.426 | 12.205 | 8.322 | **0.682x** | **0.363x** |
| `mat3_add` | 3.166 | 3.171 | 2.688 | 2.694 | 1.002x | **0.851x** |
| `mat3_determinant` | 1.248 | 1.261 | 1.323 | 1.329 | 1.005x | 1.065x |
| `mat3_mul` | 5.548 | 5.508 | 5.033 | 4.995 | **0.992x** | **0.900x** |
| `mat3_transpose` | 1.398 | 1.387 | 1.398 | 1.394 | **0.997x** | **0.997x** |
| `mat3_vec3` | 1.927 | 1.929 | 2.013 | 2.027 | 1.007x | 1.052x |
| `mat4_add` | 5.911 | 5.921 | 5.598 | 5.473 | **0.978x** | **0.926x** |
| `mat4_determinant` | 3.879 | 3.945 | 6.568 | 4.008 | **0.610x** | 1.033x |
| `mat4_mul` | 13.363 | 13.463 | 6.967 | 7.430 | 1.066x | **0.556x** |
| `mat4_transpose` | 2.561 | 2.633 | 2.359 | 2.385 | 1.011x | **0.931x** |
| `mat4_vec4` | 2.386 | 2.377 | 1.821 | 1.756 | **0.964x** | **0.736x** |
| `quat_mul` | 2.583 | 2.593 | 3.446 | 1.849 | **0.537x** | **0.716x** |
| `scale_matrix` | 2.017 | 2.019 | 0.671 | 0.703 | 1.047x | **0.348x** |
| `transform_direction` | 2.702 | 2.669 | 2.158 | 1.664 | **0.771x** | **0.616x** |
| `transform_point` | 2.396 | 2.384 | 1.878 | 1.785 | **0.950x** | **0.745x** |
| `translation_matrix` | 2.089 | 2.075 | 0.664 | 0.700 | 1.054x | **0.335x** |
| `vec2_add` | 0.561 | 0.561 | 0.590 | 0.567 | **0.960x** | 1.010x |
| `vec2_dot` | 0.582 | 0.563 | 0.602 | 0.563 | **0.935x** | **0.966x** |
| `vec3_add` | 0.723 | 0.736 | 0.855 | 0.843 | **0.986x** | 1.165x |
| `vec3_component_mul` | 0.722 | 0.748 | 0.758 | 0.734 | **0.968x** | 1.017x |
| `vec3_cross` | 1.105 | 1.113 | 1.506 | 1.510 | 1.003x | 1.367x |
| `vec3_dot` | 0.641 | 0.672 | 0.735 | 0.606 | **0.824x** | **0.945x** |
| `vec3_lerp` | 1.316 | 1.300 | 1.115 | 1.114 | **0.999x** | **0.846x** |
| `vec3_reflect` | 1.893 | 1.860 | 1.764 | 1.633 | **0.926x** | **0.863x** |
| `vec3_refract` | 2.732 | 2.699 | 2.982 | 2.987 | 1.002x | 1.093x |
| `vec4_add` | 1.022 | 1.032 | 1.117 | 1.118 | 1.001x | 1.094x |
| `vec4_dot` | 0.837 | 0.839 | 0.980 | 0.950 | **0.970x** | 1.136x |

#### F32 hardened

| Case | GLM ns | GLM SIMD ns | Pass-1 Rust ns | Pass-2 Rust ns | Pass-2/Pass-1 | Pass-2/GLM |
|---|---:|---:|---:|---:|---:|---:|
| `affine_inverse_checked` | 9.187 | 8.984 | 88.434 | 15.107 | **0.171x** | 1.644x |
| `decompose_trs_checked` | 68.728 | 68.384 | 60.879 | 42.549 | **0.699x** | **0.619x** |
| `look_at_checked` | 12.085 | 12.085 | 21.044 | 13.257 | **0.630x** | 1.097x |
| `mat3_inverse_checked` | 4.818 | 4.825 | 41.434 | 9.764 | **0.236x** | 2.027x |
| `mat4_inverse_checked` | 22.101 | 21.961 | 92.702 | 15.913 | **0.172x** | **0.720x** |
| `normal_matrix_checked` | 5.849 | 5.889 | 72.124 | 11.198 | **0.155x** | 1.914x |
| `perspective_checked` | 10.599 | 10.639 | 20.288 | 16.209 | **0.799x** | 1.529x |
| `project_point_checked` | 2.922 | 2.920 | 4.532 | 4.036 | **0.891x** | 1.381x |
| `quat_inverse_checked` | 2.500 | 2.501 | 11.183 | 2.595 | **0.232x** | 1.038x |
| `quat_nlerp` | 2.908 | 2.904 | 12.407 | 5.600 | **0.451x** | 1.925x |
| `quat_normalize` | 2.456 | 2.444 | 3.273 | 3.136 | **0.958x** | 1.277x |
| `quat_rotate` | 2.865 | 2.865 | 4.553 | 4.395 | **0.965x** | 1.534x |
| `quat_slerp` | 17.866 | 17.474 | 40.345 | 19.025 | **0.472x** | 1.065x |
| `quat_to_mat4` | 3.550 | 3.615 | 9.088 | 5.617 | **0.618x** | 1.582x |
| `vec2_normalize` | 1.743 | 1.782 | 2.027 | 2.083 | 1.028x | 1.195x |
| `vec3_angle_checked` | 13.096 | 13.097 | 36.087 | 12.030 | **0.333x** | **0.919x** |
| `vec3_distance` | 1.011 | 1.021 | 1.899 | 1.620 | **0.853x** | 1.603x |
| `vec3_length` | 0.921 | 0.913 | 1.709 | 1.343 | **0.786x** | 1.459x |
| `vec3_normalize` | 2.002 | 2.007 | 2.743 | 2.577 | **0.939x** | 1.287x |
| `vec3_project_checked` | 1.773 | 1.775 | 4.712 | 3.179 | **0.675x** | 1.794x |
| `vec4_normalize` | 2.324 | 2.286 | 3.282 | 3.121 | **0.951x** | 1.343x |
| `viewport_project_checked` | 5.480 | 5.479 | 6.464 | 6.345 | **0.982x** | 1.158x |
| `viewport_unproject_checked` | 3.666 | 3.654 | 81.947 | 7.437 | **0.091x** | 2.029x |

#### F64 arithmetic

| Case | GLM ns | GLM SIMD ns | Pass-1 Rust ns | Pass-2 Rust ns | Pass-2/Pass-1 | Pass-2/GLM |
|---|---:|---:|---:|---:|---:|---:|
| `compose_trs` | 30.087 | 29.502 | 14.648 | 8.679 | **0.593x** | **0.288x** |
| `mat3_add` | 5.516 | 5.399 | 5.075 | 4.694 | **0.925x** | **0.851x** |
| `mat3_determinant` | 1.351 | 1.430 | 1.428 | 1.431 | 1.002x | 1.059x |
| `mat3_mul` | 7.008 | 7.284 | 7.460 | 7.198 | **0.965x** | 1.027x |
| `mat3_transpose` | 1.464 | 1.484 | 1.427 | 1.467 | 1.028x | 1.002x |
| `mat3_vec3` | 2.214 | 2.112 | 2.392 | 2.340 | **0.978x** | 1.057x |
| `mat4_add` | 11.790 | 11.427 | 11.795 | 11.004 | **0.933x** | **0.933x** |
| `mat4_determinant` | 6.023 | 5.862 | 8.451 | 5.270 | **0.624x** | **0.875x** |
| `mat4_mul` | 16.749 | 17.237 | 12.518 | 14.526 | 1.160x | **0.867x** |
| `mat4_transpose` | 4.116 | 4.424 | 4.034 | 3.737 | **0.926x** | **0.908x** |
| `mat4_vec4` | 5.944 | 5.946 | 4.935 | 4.882 | **0.989x** | **0.821x** |
| `quat_mul` | 2.620 | 2.597 | 2.827 | 1.929 | **0.682x** | **0.736x** |
| `scale_matrix` | 2.032 | 2.047 | 0.689 | 0.708 | 1.027x | **0.348x** |
| `transform_direction` | 5.626 | 5.662 | 4.943 | 4.916 | **0.995x** | **0.874x** |
| `transform_point` | 5.859 | 6.493 | 4.469 | 5.168 | 1.156x | **0.882x** |
| `translation_matrix` | 2.094 | 2.091 | 0.684 | 0.700 | 1.024x | **0.334x** |
| `vec2_add` | 0.560 | 0.558 | 0.555 | 0.576 | 1.039x | 1.028x |
| `vec2_dot` | 0.549 | 0.544 | 0.538 | 0.560 | 1.040x | 1.019x |
| `vec3_add` | 0.806 | 0.808 | 0.809 | 0.852 | 1.054x | 1.057x |
| `vec3_component_mul` | 0.811 | 0.824 | 0.761 | 0.791 | 1.041x | **0.976x** |
| `vec3_cross` | 1.118 | 1.101 | 1.350 | 1.388 | 1.028x | 1.241x |
| `vec3_dot` | 0.747 | 0.729 | 0.727 | 0.751 | 1.034x | 1.005x |
| `vec3_lerp` | 1.187 | 1.179 | 1.032 | 1.087 | 1.054x | **0.916x** |
| `vec3_reflect` | 1.648 | 1.648 | 1.677 | 1.635 | **0.975x** | **0.992x** |
| `vec3_refract` | 2.794 | 2.814 | 3.026 | 3.095 | 1.023x | 1.108x |
| `vec4_add` | 1.130 | 1.130 | 1.081 | 1.135 | 1.050x | 1.004x |
| `vec4_dot` | 1.101 | 1.113 | 0.965 | 1.018 | 1.054x | **0.925x** |

#### F64 hardened

| Case | GLM ns | GLM SIMD ns | Pass-1 Rust ns | Pass-2 Rust ns | Pass-2/Pass-1 | Pass-2/GLM |
|---|---:|---:|---:|---:|---:|---:|
| `affine_inverse_checked` | 10.717 | 10.901 | 89.197 | 15.783 | **0.177x** | 1.473x |
| `decompose_trs_checked` | 76.524 | 77.474 | 71.738 | 48.946 | **0.682x** | **0.640x** |
| `look_at_checked` | 13.967 | 13.964 | 24.514 | 13.578 | **0.554x** | **0.972x** |
| `mat3_inverse_checked` | 5.214 | 5.006 | 42.397 | 9.587 | **0.226x** | 1.839x |
| `mat4_inverse_checked` | 21.147 | 20.812 | 92.752 | 16.412 | **0.177x** | **0.776x** |
| `normal_matrix_checked` | 8.072 | 8.451 | 76.154 | 12.977 | **0.170x** | 1.608x |
| `perspective_checked` | 9.054 | 9.057 | 20.645 | 12.954 | **0.627x** | 1.431x |
| `project_point_checked` | 2.466 | 2.450 | 4.413 | 4.110 | **0.931x** | 1.667x |
| `quat_inverse_checked` | 3.295 | 3.274 | 12.203 | 2.606 | **0.214x** | **0.791x** |
| `quat_nlerp` | 3.351 | 3.346 | 15.937 | 6.325 | **0.397x** | 1.887x |
| `quat_normalize` | 2.597 | 2.583 | 4.169 | 3.255 | **0.781x** | 1.253x |
| `quat_rotate` | 2.836 | 2.811 | 4.023 | 4.075 | 1.013x | 1.437x |
| `quat_slerp` | 28.456 | 28.535 | 59.233 | 31.218 | **0.527x** | 1.097x |
| `quat_to_mat4` | 3.528 | 3.527 | 10.221 | 6.340 | **0.620x** | 1.797x |
| `vec2_normalize` | 2.851 | 2.844 | 2.786 | 2.964 | 1.064x | 1.040x |
| `vec3_angle_checked` | 9.834 | 9.797 | 36.295 | 8.516 | **0.235x** | **0.866x** |
| `vec3_distance` | 1.628 | 1.633 | 1.929 | 1.734 | **0.899x** | 1.065x |
| `vec3_length` | 1.636 | 1.629 | 1.670 | 1.710 | 1.024x | 1.045x |
| `vec3_normalize` | 2.948 | 2.967 | 3.794 | 3.065 | **0.808x** | 1.040x |
| `vec3_project_checked` | 1.788 | 1.788 | 4.840 | 3.335 | **0.689x** | 1.865x |
| `vec4_normalize` | 2.987 | 3.002 | 3.789 | 3.332 | **0.879x** | 1.116x |
| `viewport_project_checked` | 4.824 | 4.837 | 6.862 | 6.113 | **0.891x** | 1.267x |
| `viewport_unproject_checked` | 30.021 | 30.077 | 71.302 | 8.210 | **0.115x** | **0.273x** |
