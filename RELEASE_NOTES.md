# OA v0.26.0 — Experimental Rust and Python preview

OA adds a Maya-style Material Node Editor with full glTF/USD PBR map binding, completes the GPU-driven temporal and clustered-lighting rendering pipeline, and introduces a topology-aware hybrid P/E-core multithreading and CPU↔GPU co-scheduling runtime.

- Add the Material Node Editor with Maya-style graph controls (`I`/`IO`/`O | C`/`A`/`R | S`), expandable `[+]`/`[−]` RGB channel pins, per-channel `[T]` texture slots, MaterialX 1.39 interchange, and automatic binding of glTF/USD PBR maps (base color, ORM/roughness/metalness, ambient occlusion, normal, emission, transmission, thickness, coat, and opacity).
- Compose `OA_MATERIAL_GRAPH` Slang JIT shaders with `OA_SPECIALIZED_SURFACE_FLAGS` to prune inactive lobes and eliminate opaque `OpKill` discards (−86.9% `surface.frag` SPIR-V, preserving hardware Early-Z/Hi-Z).
- Upgrade the GPU rendering pipeline with single-dispatch `scene_post.comp` compute resolve (−82.7% specialized SPIR-V), `f16` `half4` LDS halo micro-fusion (−43.9% LDS), live VMA aliasing on post-compute targets, 512-light `16×9×24` clustered froxels, internal Reverse-Z with sample-shaded MSAA depth peeling, Halton 8-sample TAA, per-object rigid/skinned motion vectors, and temporal SS denoising.
- Add topology-aware hybrid P/E-core multithreading (`HostTopology`, lock-free Chase-Lev work-stealing with Dekker `SeqCst` wakeups, task retraction, Frame-Deadline QoS, standby oversubscription), 4-worker E-core Slang JIT (`clone_session`), per-worker `VkCommandPool` parallel Vulkan recording, lock-free SPSC coalescing GPU submit lane, parallel SAH BVH picking, parallel glTF/USD import and ML dataset prefetch, unified CPU↔GPU `TimelineSemaphore` DAG, and `.vkcache` CPU-vs-GPU grain autotuning.

# OA v0.25.0 — Experimental Rust and Python preview

OA moves the model-viewer scene renderer fully onto the GPU: compute culling with two-phase Hi-Z occlusion and indirect draw, bindless surface materials, split-sum IBL, histogram-based auto-exposure, streamed BC7/BC5/KTX2 textures, and zero-hitch OA DNA background specialization of the post chain.

- Advance the GPU raster pipeline: compute culling, two-phase Hi-Z occlusion, indirect draw, GPU skeletal skinning, and O(1) transform preparation.
- Add bindless surface materials, GPU split-sum IBL with GGX prefiltering and cosine-convolved irradiance, and histogram-based auto-exposure with scene-content reset tracking.
- Add a compute post chain (bloom, SSAO/SSGI, Hi-Z SSR, DoF, sun-flare occlusion) and a merged ground-grid pass.
- Add GPU World-GI probe baking on a cached BVH, an R32 node-ID pick buffer, and instanced 3D skeleton overlays.
- Add direct KTX2/BC7/BC5 upload, budgeted progressive mip streaming, halved texture VRAM, in-process EXR/HDR decode, copy-on-write undo snapshots, and incremental USD edits.
- Add an image-subresource render graph with VMA attachment aliasing and exact timeline waits.
- Add zero-hitch OA DNA graphics specialization: a detached compile thread specializes `scene_post.frag.slang` per push-flag mask and swaps the dead-code-eliminated pipeline in at a frame boundary; `OA_JIT_GRAPHICS=0` disables it.
- Add halo-tiled fused SSAO/SSGI + bilateral blur compute with closed-loop per-GPU route autotuning.
- Add a viewport Backface Culling shading override and an editable Two Sided material flag (`double_sided`) that round-trips through `oa:doubleSided` USD export.
- Reorganize the shader tree under `src/slang/graphics/{common,material,scene}`.

# OA v0.24.0 — Experimental Rust and Python preview

OA adds a native editor workspace and a text-to-motion workload: a docked ImGui scene editor with DCC-style viewport tooling, skeletal animation and Maya-namespace support, OpenUSD interchange, and the `oa anilm` compiled-replay motion generator.

- Add the OA Editor: a native ImGui workspace with docked Viewport, Outliner, Properties, and Timeline panes, a title-bar menu, empty-scene creation, and OpenUSD (`usda`/`usdc`/`usdz`) import and export.
- Add a viewport toolbar: active-camera and grid toggles, wireframe/shaded/textured/rendered display modes, lighting, GI, and shadow toggles, MSAA/AO/DoF/SSR/post/tone-mapping toggles, isolate selection, exposure and screen-percentage fields, a navigation cube, and a Shading dropdown with an X-Ray Joints checkbox.
- Add select/translate/rotate/scale tools (Q/W/E/R) with gizmo drags, direct move on joints and meshes, joint-priority picking, marquee selection, and Maya camera navigation defaults.
- Add skeletal animation support: joint overlays drawn over geometry, joint axes, per-skeleton animation clips, and Timeline playback controls.
- Add Maya namespaces with a Namespace Editor for organizing imported rigs and scenes.
- Add camera optics properties — field of view, focal length, filmback and sensor size — with user-pinned near/far clip planes that override the automatic orbit-derived range.
- Add `oa anilm`: a compiled-replay motion workload pairing a VQ motion tokenizer with a CLIP-conditioned transformer prior for text-to-motion generation; staged training presets, resumable improvement-gated checkpoints with JSONL metrics, a bundle assembly op, and USDZ skeletal previews. The editor's AniLM pane generates motion into the viewport from a prompt.
- Port Dear ImGui v1.93.1-docking into the runtime: docking workspace, anchored menus and popups, the core widget set, and the Lucide icon font.
- Extract the linear-math library into `src/rs/port/vlm` as a self-contained internal module.
