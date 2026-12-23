// Selection & hover silhouette mask fragment shader.
//
// Writes a two-channel mask into R8G8_UNORM using MAX blending so overlapping
// selected and hovered draws preserve the highest priority per channel:
//   R = selection tier (0.0 = none, 0.5 = secondary selected, 1.0 = primary selected)
//   G = hover/pre-highlight flag (0.0 = none, 1.0 = hovered)
// Encoded in SurfacePush.face_pass:
//   bit 0 (1): hovered
//   bit 1 (2): secondary selected
//   bit 2 (4): primary selected

#include "../material/material_common.slang"
#include "../material/surface_push.slang"

[shader("fragment")]
float2 main(SurfaceVertexOutput input) : SV_Target0 {
	float sel = ((pc.face_pass & 4u) != 0u) ? 1.0 : (((pc.face_pass & 2u) != 0u) ? 0.5 : 0.0);
	float hov = ((pc.face_pass & 1u) != 0u) ? 1.0 : 0.0;
	return float2(sel, hov);
}
