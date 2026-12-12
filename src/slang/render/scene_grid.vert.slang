// SceneGrid vertex — world-space ground-quad grid for 3-D inspection.
//
// Two hardware-rasterized triangles generated from SV_VertexID. They use
// the scene's view projection and depth attachment without mesh buffers.
// Adapted from the indexed scene-grid vertex stage in OA commit 72d2e393.
//
// Push layout (112 bytes):
//   offset  0 : row_major float4x4  model_view_projection  (64 bytes)
//   offset 64 : float4  grid   — spacing, major_every, fade_inner, fade_outer
//   offset 80 : float4  origin — center_x, center_z, plane_y, unused
//   offset 96 : uint4   colors — minor_rgba, major_rgba, axis_x_rgba, axis_z_rgba

struct SceneGridPush {
	row_major float4x4 model_view_projection;
	float4 grid;
	float4 origin;
	uint4 colors;
};

[[vk::push_constant]] SceneGridPush pc;

struct SceneGridVertexOutput {
	float4 sv_position    : SV_Position;
	float3 world_position : TEXCOORD0;
};

[shader("vertex")]
SceneGridVertexOutput main(uint vertex_id : SV_VertexID) {
	const float2 corners[6] = {
		float2(-1.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0),
		float2(-1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0),
	};
	float2 xz = pc.origin.xy + corners[vertex_id] * pc.grid.w;
	float3 position = float3(xz.x, pc.origin.z, xz.y);
	SceneGridVertexOutput output;
	output.sv_position    = mul(float4(position, 1.0), pc.model_view_projection);
	output.world_position = position;
	return output;
}
