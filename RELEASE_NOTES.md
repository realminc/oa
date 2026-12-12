# OA v0.23.0 — Experimental Rust and Python preview

OA expands the 3-D model viewer into a rendered inspection pipeline: broader glTF asset support, a linear HDR post-processing chain, Vulkan MSAA, screen-space ambient occlusion, studio shadows, and EXR environment lighting.

- Add `.gltf` document loading with bounded `data:` URI and relative-file resolution beside the existing GLB path; admit `KHR_materials_unlit`, `KHR_materials_emissive_strength`, and `KHR_texture_transform`, and accept additional vertex streams (`TEXCOORD_1`, vertex colors, skinning attributes, custom attributes) for static viewing.
- Add a linear half-float HDR render path resolved through a dedicated post pass with exposure, Khronos PBR Neutral tone mapping, chromatic aberration, corner vignette, and spatial dither — toggled per view with `7` and tunable from the persp camera panel.
- Add Vulkan MSAA with single-sample fallback and depth-only SSAO with strength and radius controls.
- Add filtered key-light shadows for opaque and cutout geometry with a toggleable ground receiver.
- Add EXR studio lighting: a 2:1 OpenEXR panorama decodes through `oiiotool` and drives the rendered dome, with a procedural dome fallback.
- Generate Vulkan mip chains for glTF samplers, fit texture previews to the residency budget, reuse packed geometry across display modes, and keep large scenes responsive while loading.
- Remove the scene-relative camera dolly cap in model mode; near/far planes rescale with the live orbit distance so arbitrarily large scenes stay navigable.
