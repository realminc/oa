// Surface vertex shader — Tier 3 PBR material.
//
// Scene compilation bakes positions and normals into world space.
// The second push matrix is used by the fragment stage for volume travel.

#include "material_common.slang"
#include "surface_push.slang"

[shader("vertex")]
SurfaceVertexOutput main(SurfaceVertexInput input) {
	SurfaceVertexOutput output;
	output.sv_position = mul(float4(input.position, 1.0), pc.world_to_clip);
	output.world_position = input.position;
	output.world_normal = input.normal;
	output.uv = input.uv;
	output.color = input.color;
	output.uv1 = input.uv1;
	return output;
}
