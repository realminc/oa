# OA v0.21.0 — Experimental Rust and Python preview

OA adds composable image and audio augmentation in Rust and Python.

- Compose deterministic preprocessing and training-only random transforms in ordered pipelines.
- Apply image resize, rescale and batched spatial transforms, with paired boxes and masks where needed.
- Apply audio normalization, gain, clipping and SNR noise through the same pipeline design.
- Keep image and audio samples on the GPU between operations. Random transform parameters are sampled on the host. Bounding-box geometry is also computed on the host.
