// GPU Node-ID pick fragment shader.
//
// Writes `pc.face_pass` (`node_index + 1u`; `0` = empty background) into an
// `R32_UINT` pick target with hardware `D32_SFLOAT` depth testing. Reuses
// `surface.vert.slang` and the live scene vertex/deformed-skinned/instance
// buffers so GPU-skinned animated meshes pick identically to what is drawn.

#include "../material/material_common.slang"
#include "../material/surface_push.slang"

[shader("fragment")]
uint main(SurfaceVertexOutput input) : SV_Target0 {
	return pc.face_pass;
}
