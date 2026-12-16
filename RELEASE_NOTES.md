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
