# OA v0.22.0 — Experimental Rust and Python preview

OA adds per-module Cargo feature gating for lightweight headless and cross-platform builds and updates package metadata and documentation links to `realm.ws`.

- Add per-module Cargo features (`ml`, `audio`, `audio-io`, `crypto`, `image`, `data`, `net`, `anim`, `window`, `render`, `video`, `media`, `vision`, `ui`, `plot`, `viewer`, plus `full`) while keeping the default feature set (`full`, `bundled-sdl`, `pipewire`) unchanged.
- Skip Slang shader compilation in `build.rs` for disabled feature domains and drop optional host dependencies (SDL3, CPAL, PipeWire, Symphonia, image/WebP codecs, ML-DSA, socket2, rustybuzz) when their domains are not enabled.
- Add schema-owned tiled GPU linear convolution (`oa::audio::convolve`) supporting mono-broadcast and channel-matched impulse responses.
- Update crates.io, PyPI, rustdoc, and README links and clickable images to `https://realm.ws/` and `https://dev.realm.ws/oa/`.
