// Surface vertex shader — Tier 3 PBR material.
//
// The affine columns follow the object-to-world transform in
// VulkanReference/vk_gltf_renderer-main/shaders/gltf_raster.slang.
// OA supplies the inverse transpose in the instance stream for normals.

#include "material_common.slang"
#include "surface_push.slang"

[shader("vertex")]
SurfaceVertexOutput main(SurfaceVertexInput input) {
	SurfaceVertexOutput output;
	float4 p = float4(input.position, 1.0);
	output.world_position = float3(dot(p, input.world_x), dot(p, input.world_y), dot(p, input.world_z));
	output.sv_position = mul(float4(output.world_position, 1.0), pc.world_to_clip);
	output.world_normal = float3(
		dot(input.normal, input.normal_x.xyz),
		dot(input.normal, input.normal_y.xyz),
		dot(input.normal, input.normal_z.xyz));
	output.uv = input.uv;
	output.color = input.color;
	// Zero denotes native vertex color; +/-1 denotes GLB tangent handedness.
	if (input.normal_x.w != 0.0) {
		float3 t = input.color.xyz;
		output.color = float4(
			dot(t, input.world_x.xyz),
			dot(t, input.world_y.xyz),
			dot(t, input.world_z.xyz),
			input.color.w * input.normal_x.w);
	}
	output.uv1 = input.uv1;
	return output;
}
