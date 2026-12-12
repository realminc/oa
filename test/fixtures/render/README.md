# Static GLB inspection fixture

[`static-inspection.glb`](static-inspection.glb) was authored for OA with Python
`struct` and `zlib`, with the solid JPEG encoded by libjpeg-turbo 3.2.1
(`cjpeg -quality 100 -sample 1x1`). The geometry and texture colors are original
to this fixture and licensed under the repository's [Apache-2.0 license](../../../LICENSE).

SHA-256 `f9ff345e5db291c6e4f8d517a21f5c94ac054d3e53fa3862e5ac17a0f94c8b94`.

The selected scene contains two instances of one mesh under a translated parent.
One instance rotates 90° through TRS and the other mirrors X through a glTF
matrix. Each instance draws a front quad at Z = 0.25 using interleaved attributes,
U16 indices and an asymmetric 2×2 PNG. A farther quad at Z = 0 uses U32 indices
and a solid blue JPEG. It has reversed winding and a double-sided material.
The nearer quad is submitted first. The fixture also includes an alternate scene.

[The Rust oracle](../../rs/render/test_glb.rs) checks the imported node, mesh and
material identities and compares the compiled vertices and indices to
hand-calculated geometry. It checks every interior pixel of a 96×64 orthographic
render against the known quad coverage, depth order, UV mapping, linear filtering
and sRGB transfer. The RGB tolerance is four 8-bit codes per channel and alpha
must equal 255. Pixel centers within 0.002 world units of a rectangle edge are
excluded from the color test. Malformed derivatives run as independent host
checks. Khronos glTF-Validator 2.0.0-dev.3.10 reports zero issues for the original.
