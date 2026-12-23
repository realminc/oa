// Instanced 3D viewport overlay vertex shader (skeletal joint spheres, tapered
// octahedral bone pyramids, and Local Rotation Axes line triads).
//
// Renders hardware depth-tested X-ray overlays directly into the resolved
// display target in at most 3 draws, replacing per-frame CPU triangle
// projection and painter's-algorithm facet sorting.

struct OverlayPush {
	row_major float4x4 view_proj;
	// xyz = normalized camera-relative key light direction, w = ridge edge width in pixels.
	float4 key_dir_pad;
	// xyz = normalized camera-relative fill light direction, w > 0.5 => unlit line mode.
	float4 fill_dir_pad;
};

[[vk::push_constant]] OverlayPush pc;

struct OverlayVertexInput {
	[[vk::location(0)]] float3 position : POSITION;
	[[vk::location(1)]] float3 normal : NORMAL;
	[[vk::location(2)]] float3 bary : TEXCOORD0;
	[[vk::location(3)]] float4 world_x : TEXCOORD1;
	[[vk::location(4)]] float4 world_y : TEXCOORD2;
	[[vk::location(5)]] float4 world_z : TEXCOORD3;
	[[vk::location(6)]] float4 base_rgba : TEXCOORD4;
	[[vk::location(7)]] float4 edge_rgba : TEXCOORD5;
};

struct OverlayVertexOutput {
	float4 sv_position : SV_Position;
	float3 world_normal : NORMAL;
	float3 bary : TEXCOORD0;
	nointerpolation float4 base_rgba : TEXCOORD1;
	nointerpolation float4 edge_rgba : TEXCOORD2;
};

[shader("vertex")]
OverlayVertexOutput main(OverlayVertexInput input) {
	OverlayVertexOutput output;
	if (pc.fill_dir_pad.w > 0.5) {
		output.sv_position = mul(float4(input.position, 1.0), pc.view_proj);
		output.world_normal = float3(0.0, 1.0, 0.0);
		output.bary = float3(1.0, 1.0, 1.0);
		// Unlit line mode carries sRGB line color in `input.bary` and alpha in `input.normal.x`.
		output.base_rgba = float4(input.bary, input.normal.x);
		output.edge_rgba = float4(0.0);
		return output;
	}
	float4 p = float4(input.position, 1.0);
	float3 wp = float3(
		dot(p, input.world_x),
		dot(p, input.world_y),
		dot(p, input.world_z));
	output.sv_position = mul(float4(wp, 1.0), pc.view_proj);

	// Exact normal transform via the 3x3 cofactor matrix so tapered bone
	// pyramids keep accurate outward face normals at any bone aspect ratio.
	float3 r0 = input.world_x.xyz;
	float3 r1 = input.world_y.xyz;
	float3 r2 = input.world_z.xyz;
	float3 c0 = cross(r1, r2);
	float3 c1 = cross(r2, r0);
	float3 c2 = cross(r0, r1);
	float det_sign = dot(r0, c0) < 0.0 ? -1.0 : 1.0;
	float3 wn = float3(
		dot(input.normal, c0),
		dot(input.normal, c1),
		dot(input.normal, c2)) * det_sign;
	float len_sq = dot(wn, wn);
	output.world_normal = len_sq > 1e-12 ? wn * rsqrt(len_sq) : float3(0.0, 1.0, 0.0);
	output.bary = input.bary;
	output.base_rgba = input.base_rgba;
	output.edge_rgba = input.edge_rgba;
	return output;
}
