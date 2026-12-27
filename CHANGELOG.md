# Changelog

## 0.26.0

- Add a Maya-style Material Node Editor (`I`/`IO`/`O | C`/`A`/`R | S`
  toolbar, expandable `[+]`/`[−]` RGB channel breakout with tree guides,
  per-channel `[T]` texture slots, MaterialX 1.39 interchange, and full
  glTF/USD/Quixel PBR texture binding across base color, roughness,
  metalness, ambient occlusion, normal, emission, transmission,
  thickness, coat, and opacity).
- Compose `OA_MATERIAL_GRAPH` Slang JIT specialization with
  `OA_SPECIALIZED_SURFACE_FLAGS` so both standard and graph-edited
  opaque materials dead-code eliminate inactive PBR lobes and strip all
  `OpKill` discards to preserve hardware Early-Z/Hi-Z rejection.
- Advance OA DNA GPU rendering: single-dispatch `scene_post.comp`
  compute resolve with live async-compute render-graph fork/join,
  `f16` (`half4`) `16×16` LDS halo SS micro-fusion, live VMA aliasing on
  `PostComputeTargets`, 512-light `16×9×24` clustered froxel lighting,
  internal Reverse-Z with sample-shaded MSAA depth peeling, Halton
  8-sample TAA with YCoCg variance clipping, per-object rigid and
  skinned motion vectors, and temporal screen-space denoising.
- Add topology-aware hybrid P/E-core multithreading (`HostTopology` with
  P/E-core, L3/CCD, NUMA, and `VK_EXT_pci_bus_info` discovery, Chase-Lev
  work-stealing with Dekker `SeqCst` wakeup, task retraction,
  Frame-Deadline QoS, and standby oversubscription).
- Add multi-worker E-core Slang DNA JIT (`clone_session`), exclusive
  per-worker `VkCommandPool` parallel primary command recording,
  lock-free SPSC `AsyncDispatchQueue` coalescing GPU submit lane,
  zero-unsafe parallel top-down SAH BVH construction, parallel glTF/USD
  import and ML dataset prefetch, unified CPU↔GPU `TimelineSemaphore`
  `HeterogeneousDag`, and `.vkcache` CPU-vs-GPU grain autotuning.


## 0.25.0

- Advance the GPU raster pipeline: compute culling, two-phase Hi-Z
  occlusion, indirect draw, GPU skeletal skinning, and O(1) transform
  preparation.
- Add bindless surface materials, GPU split-sum IBL, and histogram-based
  auto-exposure with scene-content reset tracking.
- Add a compute post chain (bloom, SSAO/SSGI, Hi-Z SSR, DoF, sun-flare
  occlusion) and a merged ground-grid pass.
- Add GPU World-GI probe baking on a cached BVH, an R32 node-ID pick
  buffer, and instanced 3D skeleton overlays.
- Add direct KTX2/BC7/BC5 upload, budgeted progressive mip streaming,
  halved texture VRAM, in-process EXR/HDR decode, copy-on-write undo
  snapshots, and incremental USD edits.
- Add an image-subresource render graph with VMA attachment aliasing and
  exact timeline waits.
- Add zero-hitch OA DNA background uber-to-JIT graphics specialization
  for `scene_post`, gated by `OA_JIT_GRAPHICS`.
- Add halo-tiled fused SSAO/SSGI + bilateral blur compute with
  closed-loop per-GPU route autotuning.
- Add a viewport Backface Culling shading override and an editable Two
  Sided material flag on `SurfaceMaterial`, mirrored through
  `oa:doubleSided` USD export.
- Reorganize the shader tree under `src/slang/graphics/` with `common`,
  `material`, and `scene` subtrees.


## 0.24.0

- Add the OA Editor: a native ImGui workspace with docked Viewport,
  Outliner, Properties, and Timeline panes, a title-bar menu,
  empty-scene creation, and OpenUSD (`usda`/`usdc`/`usdz`) import and
  export.
- Add a viewport toolbar with active-camera and grid toggles,
  wireframe/shaded/textured/rendered display modes, lighting, GI, and
  shadow toggles, MSAA/AO/DoF/SSR/post/tone-mapping toggles, isolate
  selection, exposure and screen-percentage fields, a navigation cube,
  and a Shading dropdown with an X-Ray Joints checkbox.
- Add select/translate/rotate/scale tools (Q/W/E/R) with gizmo drags,
  direct move on joints and meshes, joint-priority picking, marquee
  selection, and Maya camera navigation defaults.
- Add skeletal animation support: joint overlays drawn over geometry,
  joint axes, per-skeleton animation clips, and Timeline playback
  controls.
- Add Maya namespaces with a Namespace Editor for organizing imported
  rigs and scenes.
- Add camera optics properties — field of view, focal length, filmback
  and sensor size — with user-pinned near/far clip planes that override
  the automatic orbit-derived range.
- Add `oa anilm`: a compiled-replay motion workload pairing a VQ motion
  tokenizer with a CLIP-conditioned transformer prior for text-to-motion
  generation; staged training presets, resumable improvement-gated
  checkpoints with JSONL metrics, a bundle assembly op, and USDZ
  skeletal previews. The editor's AniLM pane generates motion into the
  viewport from a prompt.
- Port Dear ImGui v1.93.1-docking into the runtime: docking workspace,
  anchored menus and popups, the core widget set, and the Lucide icon
  font.
- Extract the linear-math library into `src/rs/port/vlm` as a
  self-contained internal module.

## 0.23.0

- Add `.gltf` document loading with `data:` URI and relative-file resource
  resolution beside the existing GLB path, and admit
  `KHR_materials_unlit`, `KHR_materials_emissive_strength`, and
  `KHR_texture_transform` plus additional vertex streams (`TEXCOORD_1`,
  vertex colors, skinning attributes, custom attributes) so real-world
  exports load in the model viewer.
- Add a linear half-float HDR post chain for the rendered model view —
  exposure, Khronos PBR Neutral tone mapping, chromatic aberration,
  corner vignette, and spatial dither resolved in a dedicated pass and
  toggled with `7`; exposure, vignette and chroma are tunable from the
  persp camera panel.
- Add Vulkan MSAA (4x/2x with single-sample fallback), depth-only SSAO
  with strength and radius controls, and filtered key-light shadows for
  opaque and cutout geometry with a toggleable ground receiver.
- Add EXR studio lighting: a 2:1 OpenEXR panorama decodes through
  `oiiotool` and drives the rendered dome, with a procedural dome
  fallback.
- Generate Vulkan mip chains for glTF samplers, fit texture previews to
  the residency budget, reuse packed geometry across display modes, and
  keep large scenes responsive while loading.
- Remove the scene-relative camera dolly cap in model mode; near/far
  planes rescale with the live orbit distance so arbitrarily large
  scenes stay navigable.

## 0.22.0

- Add per-module Cargo feature flags (`ml`, `audio`, `audio-io`, `crypto`,
  `image`, `data`, `net`, `anim`, `window`, `render`, `video`, `media`,
  `vision`, `ui`, `plot`, `viewer`, plus `full`) while preserving the existing
  default feature set (`full`, `bundled-sdl`, `pipewire`). Consumers can now
  build minimal headless runtimes (for example `ml`, `audio`, `image`, with or
  without `crypto`) without pulling in SDL3, PipeWire, CPAL, video, or
  windowing dependencies, and `build.rs` skips compiling Slang shaders for
  disabled domains.
- Add schema-owned tiled GPU linear convolution (`oa::audio::convolve`) supporting mono-broadcast and channel-matched impulse responses.
- Gate `RuntimeRequirements::video_decode` / `video_encode` behind the `video`
  feature through the operation schema generator (`tool/gen/fn/oafn/wire.py`).
- Update crates.io, PyPI, rustdoc, and README package metadata, website links,
  and clickable README images to `https://realm.ws/` and
  `https://dev.realm.ws/oa/`.

## 0.21.1

- Add exact reverse-mode Slang backward kernels and `GradientTape` autograd for
  `audio::stft_complex` and `audio::istft` (supporting center-padded and
  unpadded Hann/Hamming/Blackman/Rectangular windows and captured-replay
  training).
- Fix automatic captured training when resuming from `initial_step > 0` so
  `Training::step_scalars` preserves the local eager warm-up step before
  capturing inside a stable resource frame.
- Add per-step named scalars to the training lifecycle and partial weight
  loading for cross-stage checkpoint warm-starts.
- Decode Opus in Ogg through `symphonia-opus` with gapless trim handling, and
  add the audio denoise substrate.

## 0.21.0

- Compose deterministic preprocessing and training-only random transforms in ordered pipelines.
- Apply image resize, rescale and batched spatial transforms, with paired boxes and masks where needed.
- Apply audio normalization, gain, clipping and SNR noise through the same pipeline design.
- Keep image and audio samples on the GPU between operations. Random transform parameters are sampled on the host. Bounding-box geometry is also computed on the host.

## 0.20.1

- Optimize canonical Vulkan ML-DSA batch verification (`mldsa_mu.slang`,
  `mldsa_verify_mu.slang`) with a `15,720 B` (`<= 16 KiB`) workgroup layout at
  `[64, 1, 1]`, single-wave register-local `ExpandA` fused with column-major
  `A * z_mont`, shift/mask batched forward/inverse NTTs, and parallel `UseHint`
  / `w1` packing (up to 14.9× faster ML-DSA-65 batch verification on Intel Iris
  Xe; restores admission on 32 KiB Vulkan devices such as `llvmpipe`).
- Scalarize `keccak_f1600_u32` in `keccak.slang` into 25 SSA `uint2` registers
  with branchless rotations and switch-indexed round constants, and move
  `wg_keccak` in ML-DSA keygen/sign/prehash and ML-KEM kernels to registers.

## 0.20.0

- Relicense OA (`oarust` and `oapython`) from Business Source License 1.1 to
  Apache-2.0.
- Add runtime- and fit-scoped precision control via `PrecisionScope`
  (`PrecisionPolicy::enter(runtime)`), fail-closed FP16 `GradScaler`
  management in Rust and Python fits, and `CaptureEligibility` reporting.
- Persist per-module Dropout RNG streams, callback/early-stop criteria,
  scheduler state, and `GradScaler` state in `.runstate` v2; qualify grouped,
  tied-weight, AMP, and off-policy DQN/SAC exact resume in Rust and Python.
- Complete single-device Python ML facade parity (`PrefetchDataLoader`,
  `TrainingSession` attachment, `Module`/`ScopedEval`, optimizer parameter
  groups, composable loss options, `GradScaler`, `PrecisionScope`, and
  `CaptureEligibility`).
- Add device top-k metrics, streaming ROC-AUC / PR-AUC, update clocks,
  bus-fed CSV/summary sinks, and in-graph compiled PPO `approx_kl` and
  `clip_fraction` diagnostics.
- Fix quaternion sign extraction in `quat_from_rotation_rows` with transform
  unit tests and update Realm landing and developer documentation links.

## 0.19.0

- Add managed Rust and Python training with weighted evaluation, metric
  history, and best-checkpoint selection. Rust also adds microbatch accumulation.
- Preserve BatchNorm statistics during replay and qualify exact managed-fit
  and captured AMP resume.
- Add shared eager PPO driving for Python-authored environments and extend
  gradient and model-import coverage.
- Refresh the README with the ML cover and Realm animation.

## 0.18.0

- Add CV-4 geometric estimation to `oa.vision`: `find_homography`,
  `solve_pnp`/`solve_pnp_ransac`, `find_fundamental`, `find_essential`,
  `recover_pose`, `triangulate_points`, `rodrigues`, `project_points`,
  `undistort_rectify_map`, `undistort_points`, `calibrate_camera` —
  host-side f64 estimators with seeded RANSAC.
- Add `optical_flow_pyr_lk` (sparse pyramidal LK) and
  `optical_flow_farneback` (dense polynomial-expansion flow) to `oa.image`.
- Add `stereo_bm` disparity estimation and `reproject_image_to_3d`.
- Add `fast_nl_means_denoising` and `pyr_mean_shift_filtering`.
- Add `oa.vision.KalmanFilter` host predict/correct tracking filter.
- Group image slang kernels into per-family subdirectories; image
  schema contracts now 93.

## 0.17.0

- Rename `oa::Engine` to `oa::Runtime` across the public API (Python
  `oa.Engine` -> `oa.Runtime`).
- Rename the `mat_mul` operation family to `matmul`; the NT-layout GEMM
  is now `matrix::matmul` / `Matrix::matmul` / `oa.matrix.matmul`.
- Remove the `oa.ml.nlp`/`oa.ml.audio` bindings and the `sdk/` source
  tree; SDK workloads move to the standalone oasdk repository.
- Move the satellite NLP recipe out of the shipped library into the SDK.
- Publish the v0.16.1 vision milestones (never released publicly):
  Canny/CCL/distance-transform/Hough/contours (CV-1), ORB + Hamming kNN
  (CV-3), `pyr_down`/`pyr_up`/auto-threshold/`integral` (CV-6), and
  CLAHE/`calc_back_project`/HSV-Lab color/statistics breadth (CV-7).

## 0.16.1

- OpenCV-parity vision milestones CV-1, CV-3, CV-6, CV-7 (private tag;
  first published as part of 0.17.0).

## 0.16.0

- Complete the `nn` module surface: 3-D and transposed convolutions, the
  full pooling/unpooling family, padding modes, dropout variants, and the
  remaining misc modules; `oa::ml::nn` now exports 95 modules.
- Add `oa::ml::loss::ctc` with forward-backward DP kernels and generated
  autograd, plus nine composed losses and `nn::AdaptiveLogSoftmaxWithLoss`.
- Add `matrix::cast_f32_i32`/`cast_i32_f32`, the first dtype-cast ops.
- Add fused LSTM kernels, KV-cache Transformer decode, encoder-decoder
  cross-attention, GQA/MQA attention, gradient clipping, device-resident
  AMP scaling, ONNX graph import, QuantizedLinear, async-prefetch data
  loading, and image histogram statistics.
- Rename transposed-convolution functions to `conv_<dim>_transpose*`.
- Gate PipeWire audio capture behind an optional feature.

## 0.15.3

- Add TIFF to the image codec family: enable the `image` crate's `tiff`
  feature and route it through detection, extension inference, decode,
  and encode on the Rust and Python surfaces. Unlocks TIFF dataset packs
  (for example UC Merced land use).

## 0.15.2

- Fix shared-memory bank conflicts in the wide tiled F32 and F16 GEMM kernels and vectorize shared-memory tile loads across the tiled matrix family; drop a dead left-tile padding allocation. Measured `mat_mul_nt` throughput on Iris Xe improves on NLP/ALM representative shapes at the compiled-replay boundary.
- Update the `vkrust` dependency to 0.13.4 and serialize precision mode across kernel-census tests.
- Add a compiled-replay (`replay_submit_timed`) boundary to the matmul tutorial alongside `eager_submit_readback`.
- Record the VTune characterization (EU stall-bound) and rejected schedule experiments in the benchmark ledger.

## 0.14.1

- Fix a throughput regression: `Engine::current()` clones ran `.vkcache`
  persistence on every drop, rewriting the cache file per defaulted
  operation. Persistence now runs once when the last `Engine` clone
  drops. `tu_nlp_bpe_transformer` wall time on Iris Xe recovers from
  32.24 ms/step to 7.7 ms/step.
- Fix engine clones restoring the previous logger on drop; only the
  engine that installed the log selection restores it.

## 0.14.0

- Add `Engine::set_default`, `Engine::current`, and defaulted constructor twins for every engine-first value constructor across matrix, nn layers, ml models and checkpoints, audio, image, video frames, render textures, and the SDK library. Explicit `..._on(&engine, ...)` forms remain for engine selection; sessions, capture, presentation, and device queries keep an explicit `&Engine`. Breaking: engine-first value constructors move to the `_on` spelling.
- Consolidate the internal Device command surface under `runtime/device/logical`; `runtime/device.rs` is the single composed device API.
- Add occupancy-gated 128x64 wide-tile and FP16-storage wide GEMM variants with the admission gate derived from the device contract.
- Raise the trading observation element budget to 128M and allow packed market histories.
- Simplify SDK tutorials, examples, benchmarks, and tests to defaulted constructors; simple programs no longer thread an engine.

## 0.13.0

- Add Iris Xe replay qualification for the Vulkan Video and multimodal pipelines, including repeated decode, inference, overlay and encode.
- Preserve intervening buffer reads in fusion legality, allow valid fusion across later overwrites, and reject invalid region ranges before allocating slot metadata.
- Record the remaining device qualification and provider enablement decisions for the Experimental compute compiler.

## 0.12.1

- Harden Vulkan Video packet and image bounds, reduce host readback work, and tighten encode submission and playback synchronization. Split the Vulkan encode and decode implementations by codec.
- Refine plot backgrounds and axis labels, and open figures on the viewer’s GPU image canvas.
- Extend the Experimental compute compiler with opt-in tile providers, tuned BLAS routes, stricter fusion admission, and per-plan recording, memory, and queue-dependency evidence.
- Add Experimental compiled CartPole and LunarLander collection and expose per-plan diagnostics for PPO.

## 0.12.0

- Add `oa record` and portal/PipeWire `oa capture`, sharing the image/video GPU canvas, navigation camera, recording controls, elapsed timing and safe save-copy flow.
- Repair native video colors, hardware YCbCr routing, reverse scrubbing and AV1 backward-seek robustness; complete the schema-owned Python video encode/recorder surface.
- Document every Rust/Python NLP tutorial with its local loss curve and recorded terminal output.
- Fix SDL camera byte order, aligned-U8 staging and unnecessary texture-upload waits; preserve exact GPU producer completion.
- Repair release workspace version translation, native build/runtime dependencies and SDK application packaging; select the admitted software-Vulkan cryptography pack explicitly.

## 0.11.3

- Rename Strict to Core and select one Vulkan execution profile per build with `OA_BUILD_PROFILE=core|compatibility`; Core is the default and requires Vulkan 1.3 plus the admitted bindless features. Older hardware needs an explicit Compatibility build.
- Compile and embed one shader catalog and binding backend, removing the duplicate bounded artifact table and deriving Compatibility binding capacities directly from schema metadata. Preserve profile separation in JIT and `.vkcache` admission.
- Fix raster feature negotiation by querying/enabling `shaderDrawParameters` and declaring read-only storage buffers correctly, with shared read-only FP32 load helpers.
- Add profile-selection, artifact-inventory and hardware-admission proofs; qualify Compatibility replay/JIT/cache and raster pixel cases under core and synchronization validation.

## 0.11.2

- Replace the UI compute compositor with a Vulkan raster pipeline: `record_render` records one dynamic-rendering pass per frame, elements draw in recorded order with fixed-function alpha blending, Vulkan scissor provides clipping, and RGBA media samples through per-command image samplers; the 14 UI compute shaders are retired.
- Grow the retained `plot` model: log/symlog scales, error-band fill, grouped and stacked bars, box summaries, explicit tick control, bounded streaming series, and qualified figure file sinks (PNG/JPEG/WebP) with byte-identical cross-process headless gallery output on the Compatibility path.
- Add `plot::FigureView` interactivity: pointer-anchored wheel zoom, drag pan, shift-drag box zoom, reset, legend toggles, crosshair tooltip, serializable `FigureViewState`, and view-transition animation.
- Complete the `Ui` interaction surface: data table, filterable combo, color picker, multi-line text input, menus over the popup route, generic drag-drop payloads, keyboard and gamepad navigation, IME candidate-rect routing, and generated `UiStyle` token presets (`realm_dark` base; `realm_light` and `viewer_dark` derived).
- Add `ViewerMode::Workspace`: a serializable dock tree over `split_pane`/`tab_bar` with tab transfer, edge-drop split zones, empty-leaf collapse, the `oa workspace` subcommand, and `FigureView` as a rect-aware `WorkspaceItem`.
- Extend Python parity: the full recorded `Axes` surface, `FigureView` and `Workspace` bindings, and the gallery tutorial covering the artist batch.

## 0.11.1

- Add device-planar YUV video storage, host-planar upload, tier-1 native operations (resize, letterbox, plane stack, normalize), overlay/composite, range convert, and threshold/luma analysis behind schema-owned contracts, with exactly one fused `video::to_matrix` YUV→RGB/Matrix conversion boundary (VNV-01/02/03/04/06).
- Re-compose `nn::Empyrealm` from a Mamba-3 alias into a Nemotron-style hybrid: `EmpyrealmConfig` schedules interleaved Mamba-3/causal-attention mixers with dense or routed-expert feed-forward tails, and inference-only single-token decode advances caller-owned `EmpyrealmState` with per-block `Mamba3State`/`AttentionCache` KV state.
- Add `MultiHeadAttention::new_cache`/`step` plus `AttentionCache`; update `ByteEmpyrealm`, parity pins, Python bindings, and generated stubs for the hybrid contract.
- Fix DNN partition operation-consumption coverage exposed by SwiGLU-tail training captures.

## 0.11.0

- Add an engine-level fusion-decline census (OA-JIT-03a) and record real-workload census plus PPO phase-split evidence (OA-JIT-03b/c); reorder NLP kernel work by measured census data.
- Compile JIT specializations on a bounded background worker instead of blocking execution (OA-JIT-04); record clean regression checks on pinned Haswell clocks.
- Fuse activation adjoints into linear data-backward chains, decide L1 ownership for backward-anchored fusion, generalize the linear-backward producer prologue, and fuse the norm adjoint (OA-JIT-05/08); cover gated silu_mul adjoints and record char-transformer coverage.
- Admit DNN provider kernels before inserting lowered nodes, force the elementwise JIT route per run, and name the measured workload set.

## 0.10.3

- Add Experimental opt-in elementwise Slang specialization through a shared constrained fusion IR, with retained-output correctness and bounded artifact admission. Existing tape/source routes remain the fallback.
- Consolidate driver data, GEMM routes, JIT artifacts, and route observations in scoped `.vkcache` files with legacy import, bounded parsing, checksums, atomic writes, and OS advisory locking.
- Fix JIT device/query lifetimes, probe-versus-winner selection, cache restoration without a compiler, and artifact admission during long-chain partitioning.
- Add paired Haswell evidence and PPO benchmark coverage; correct historical NLP workload and JIT attribution. JIT remains disabled by default because no end-to-end training improvement is established.
- Archive the original port/JIT plans, preserve their links, and record the proposed next compiler work.

## 0.10.2

- Update to vkrust 0.12 and use `vk::mem` constructors and fluent setters for allocation records throughout the Vulkan backend and its consumer proof.

## 0.10.1

- Add Experimental lowering-only RL fusion for unbiased router probabilities with deterministic biased selection, bounded packed causal attention (seven-node split/score/softmax/context/merge chains and the three-node single-head region), dense/grouped gate-up SiLU epilogues, and two/three-input Concat-to-Linear projection. Preserve all source buffers needed by observers and backward passes.
- Extend the bounded elementwise tape with broadcast indexing, typed row-gather leaves and nine activation adjoints. Unsupported geometry and cross-invocation dependencies retain source execution.
- Evaluate PPO successor values once per rollout in compiled trading collection: pre-reset `next_observation` rows are retained by the `next_observation_append` kernel and evaluated in one batched GAE-plan pass, replacing a second per-step model evaluation; measured -6.7% mean collection GPU submission intervals over three rollouts on the MoE trader recipe on Intel HSW GT2 with identical loss trajectories.
- Complete compiled PPO update batching with one final untimed completion wait; retain bounded cursor-ring reuse waits and independent timed results.
- Fix cross-plan captured-buffer reuse: bound input buffers track their last bound consumer at the `Buffer` level, so host uploads wait for in-flight submissions that still read a shared original buffer.
- Build both CLI and SDK example targets before default release staging.
- Repair rustdoc references that resolved in the private tree but failed the public-crate `cargo doc -D warnings` gate.

## 0.10.0

- Add submit-time graph fusion over the joined executable graph, with no
  public recording API change:
  - An elementwise tape pass fuses adjacent legal F32 chains into one
    `MatrixFusedChainF32` dispatch, gated at 32768 elements on measured
    routing evidence; multi-STORE tapes materialize intermediates that
    autograd or external readers observe.
  - An epilogue pass fuses structural pairs into lowering-only kernels:
    `linear → add` residual, `linear →` one of nine unary activations,
    `add → layer_norm`, a z=3 shared-input `linear` triple for QKV
    projections, `embedding + embedding + add` (mixed U8/U32), and
    `sum_axis → scale`.
  - Record-site collapses remove purely internal dispatches: the
    `sum → scale` loss tail (`sum_scale`) across cross-entropy, masked
    cross-entropy, pointwise losses, and PPO, and the dual `sum_axis`
    pair (`sum_axis_pair`) in layer/RMS/channel norm backward.
  - Every fused kernel materializes all buffers its unfused sequence
    wrote; `fused_op_count`/`fused_node_count` diagnostics report the
    rewritten graph.
- Qualify Flash causal attention on Intel HSW GT2: roughly 4.8× slower
  forward at the tutorial shape, so `AttentionBackend::Auto` remains on
  the standard provider for this device class.
- Measured on the 16-model NLP tutorial suite: transformer graphs drop
  67 → 56 nodes and MoE graphs 82 → 73 with unchanged convergence.

## 0.9.1

- Consolidate kernel identity, artifact reflection, and BLAS routing under
  `runtime/dna`: `kernel.rs` plus the generated `kernel.gen.rs` manifest, and
  `provider/{blas,dnn}` with content IDs baked into build artifacts.
- Add the measured `mat_mul_nt_gemv` candidate (`GemmSmallM`, stable kernel ID
  636): a 256-lane workgroup reduction routed for `m == 1` decode shapes with
  n,k ≥ 512, measured 1.7–2.1× over the tiled route in oracle-gated tuner
  sweeps and roughly 3.5–4.9× faster end-to-end on Intel HSW GT2 in the
  exploratory baseline.
- Unify provider dtype vocabulary on canonical `DType` spelling (F32/F16)
  without changing serialized discriminants or external literal names.
- Update shared rule/template paths for the DNA layout and add the Haswell
  exploratory performance baseline.

## 0.9.0

- Migrate the Vulkan backend from Ash and vk-mem to native `vkrust` bindings,
  preserving device ownership, allocator synchronization, capability admission,
  and the public `oa` namespace.
- Persist the Vulkan pipeline cache under `var/vk` and preload admitted shader
  pipelines in parallel (`OA_SHADER_PRELOAD`, `OA_SHADER_LOAD_THREADS`) across
  compute, graphics, and UI pipeline creation.
- Generate methods, Python bindings, and constructor vocabulary from signature
  records, covering handwritten, template-embedded, session, codec, and export
  surfaces.
- Restore native `ItTraining` capture/replay for Python NLP tutorials with
  progress, GPU timing, metrics logging, and checkpoint roundtrips matching the
  Rust tutorials.
- Add a parameterized GPU trading research environment with PPO collection and
  minibatch replay, bounded linear attention, and execution and observation
  corrections.
- Gate heavyweight cryptography and device tests behind `OA_TEST_SLOW=1`.
- Extend cryptography and columnar dataset support; repair consumer builds,
  first-use pipelines, and viewer composition.
- Strip private changelog sections from public snapshots and normalize
  workspace formatting.

See [release notes](RELEASE_NOTES.md) for compatibility and remaining limitations.

## 0.8.6

- Publish the real `oarust` crate with an audited archive and unchanged `oa` namespace.
- Bundle SDL3 and gate registry publication on native and portable-wheel validation.
- Pin and checksum Slang 2026.14 for native and Python CI builds; repair the
  compiler mismatch that prevented v0.8.4 package publication.
- Consolidate the public Rust implementation into its first release checkpoint.
- Provide schema-owned Matrix, ML, autograd, Image, Audio and Vision APIs.
- Include runtime compatibility profiles, explicit device selection and
  software-Vulkan validation paths, media and cryptography/PQC integration.
- Correct Python NLP smoke controls and fresh-model checkpoint restoration.
- Exclude internal documents and private engineering tooling from publication;
  enforce public-source inventory checks in CI.
- Remove obsolete generator previews and the local crates.io reservation scaffold.

See [release notes](RELEASE_NOTES.md) for compatibility and remaining limitations.
