// Instanced 3D viewport overlay fragment shader (Unreal Persona skeletal bones,
// Maya-style 3-ring wireframe-on-shaded joint spheres, and Local Rotation Axes
// line triads).
//
// Outputs premultiplied display-encoded RGBA matching the resolved viewport
// target (`scene_post.frag.slang` + `ui.premultiplied_image_at`).

struct OverlayPush {
	row_major float4x4 view_proj;
	float4 key_dir_pad;
	float4 fill_dir_pad;
};

[[vk::push_constant]] OverlayPush pc;

struct OverlayFragmentInput {
	float3 world_normal : NORMAL;
	// Bone shaft facets carry triangle barycentrics in [0, 1]^3 (base cap = (1, 1, 1)).
	// Joint spheres carry local unit-sphere (x, y, z) in [-1, 1]^3 so abs(bary) == 0
	// draws only the 3 orthogonal great-circle rings (horizontal y = 0 and front/side
	// vertical x = 0, z = 0) without any latitude/longitude tessellation slices.
	float3 bary : TEXCOORD0;
	nointerpolation float4 base_rgba : TEXCOORD1;
	nointerpolation float4 edge_rgba : TEXCOORD2;
};

[shader("fragment")]
float4 main(OverlayFragmentInput input) : SV_Target0 {
	float alpha = input.base_rgba.a;
	if (pc.fill_dir_pad.w > 0.5) {
		return float4(saturate(input.base_rgba.rgb) * alpha, alpha);
	}
	float3 n = normalize(input.world_normal);
	float key_dot = max(dot(n, pc.key_dir_pad.xyz), 0.0);
	float fill_dot = max(dot(n, pc.fill_dir_pad.xyz), 0.0);
	float up = n.y * 0.5 + 0.5;
	float ambient = 0.32 + 0.12 * up;
	float light = clamp(ambient + key_dot * 0.58 + fill_dot * 0.16, 0.0, 1.08);
	float3 rgb = saturate(input.base_rgba.rgb * light);
	if (input.edge_rgba.a > 0.0) {
		// Isotropic screen-space derivatives on signed `input.bary` keep uniform
		// pixel thickness and zero seam across the x = 0, y = 0, z = 0 joint rings
		// as well as bone pyramid ridge edges.
		float3 dx = ddx(input.bary);
		float3 dy = ddy(input.bary);
		float3 grad = max(sqrt(dx * dx + dy * dy), float3(1e-5));
		float3 dist_px = abs(input.bary) / grad;
		float half_w = max(pc.key_dir_pad.w, 1.0) * 0.55;
		float3 a = smoothstep(float3(max(half_w - 0.5, 0.0)), float3(half_w + 0.5), dist_px);
		float edge = 1.0 - min(a.x, min(a.y, a.z));
		rgb = lerp(rgb, input.edge_rgba.rgb, edge * input.edge_rgba.a);
	}
	return float4(rgb * alpha, alpha);
}
