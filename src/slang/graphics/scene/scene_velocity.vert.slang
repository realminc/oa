// Per-Object Rigid & GPU-Skinned Motion Vector Vertex Shader (Wave 4D).
//
// Reads current & previous-frame vertex positions (56-byte SurfaceVertex stride)
// and current & previous-frame per-instance affine world rows (96-byte stride).
// Projects current world position with `cur_vp` (identical to `surface.vert.slang`
// for exact `CompareOp::EQUAL` Early-Z depth testing) and previous world position
// with `prev_unjit_vp` so fragment computes exact per-pixel screen-space velocity.

struct VelocityPush {
	row_major float4x4 cur_vp;        // 0..64: current (jittered when TAA active) VP
	row_major float4x4 prev_unjit_vp; // 64..128: previous unjittered VP
};

[[vk::push_constant]] VelocityPush pc;

struct VelocityVertIn {
	[[vk::location(0)]] float3 cur_pos;
	[[vk::location(1)]] float3 prev_pos;
	[[vk::location(2)]] float4 cur_world_x;
	[[vk::location(3)]] float4 cur_world_y;
	[[vk::location(4)]] float4 cur_world_z;
	[[vk::location(5)]] float4 prev_world_x;
	[[vk::location(6)]] float4 prev_world_y;
	[[vk::location(7)]] float4 prev_world_z;
};

struct VelocityVertOut {
	float4 sv_position : SV_Position;
	float4 cur_clip    : TEXCOORD0;
	float4 prev_clip   : TEXCOORD1;
};

[shader("vertex")]
VelocityVertOut main(VelocityVertIn input) {
	float4 cp = float4(input.cur_pos, 1.0);
	float3 cw = float3(
		dot(cp, input.cur_world_x),
		dot(cp, input.cur_world_y),
		dot(cp, input.cur_world_z));
	float4 pp = float4(input.prev_pos, 1.0);
	float3 pw = float3(
		dot(pp, input.prev_world_x),
		dot(pp, input.prev_world_y),
		dot(pp, input.prev_world_z));

	float4 cur_clip = mul(float4(cw, 1.0), pc.cur_vp);
	float4 prev_clip = mul(float4(pw, 1.0), pc.prev_unjit_vp);

	VelocityVertOut output;
	output.sv_position = cur_clip;
	output.cur_clip = cur_clip;
	output.prev_clip = prev_clip;
	return output;
}
