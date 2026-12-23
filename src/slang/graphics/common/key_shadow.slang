// Directional shadow filtering shared by the surfaces and the canvas receiver.
// Uses hardware comparison sampling (Sampler2DShadow, LESS_OR_EQUAL, linear
// PCF when supported) clamped inside each cascade's atlas tile so 2x2 taps
// never bleed across adjacent cascades.
// Depth 1 is the clear value. A receiver beyond the map's caster depth
// range can still see every blocker without shadowing empty texels.
float sample_key_tile(
	Sampler2DShadow depth_map,
	SceneLights lights,
	int cascade,
	float3 position,
	float facing,
	bool ground_receiver,
	float softness
) {
	float3 projected = mul(float4(position, 1.0), lights.key_view_projection[cascade].world_to_clip).xyz;
	float2 uv = projected.xy * 0.5 + 0.5;
	if (any(uv < 0) || any(uv >= 1) || projected.z <= 0) {
		return 1.0;
	}
	uint width, height;
	depth_map.GetDimensions(width, height);
	float2 atlas = float2(width, height);
	float2 inv_atlas = rcp(atlas);
	float2 tile_size = atlas / (lights.key_cascade_count == 1 ? 1.0 : 2.0);
	float2 tile_origin = float2(cascade % 2, cascade / 2) * tile_size;
	float2 min_uv = (tile_origin + 0.5) * inv_atlas;
	float2 max_uv = (tile_origin + tile_size - 0.5) * inv_atlas;
	float2 texel = uv * tile_size;
	float bias = (0.75 + 2.0 * (1.0 - facing)) * lights.key_depth_per_texel[cascade];
	float receiver = min(projected.z - bias, 1.0);
	if (!ground_receiver) {
		// 4 hardware 2x2 bilinear PCF taps at (+-0.5, +-0.5) texels form a
		// smooth separable 3x3 tent filter in 4 instructions instead of 9 loads.
		float2 base = tile_origin + texel;
		float visible = 0.0;
		visible += depth_map.SampleCmpLevelZero(clamp((base + float2(-0.5, -0.5)) * inv_atlas, min_uv, max_uv), receiver);
		visible += depth_map.SampleCmpLevelZero(clamp((base + float2( 0.5, -0.5)) * inv_atlas, min_uv, max_uv), receiver);
		visible += depth_map.SampleCmpLevelZero(clamp((base + float2(-0.5,  0.5)) * inv_atlas, min_uv, max_uv), receiver);
		visible += depth_map.SampleCmpLevelZero(clamp((base + float2( 0.5,  0.5)) * inv_atlas, min_uv, max_uv), receiver);
		return visible * 0.25;
	}
	float2 base = tile_origin + texel;
	if (softness <= 0.0) {
		return depth_map.SampleCmpLevelZero(clamp(base * inv_atlas, min_uv, max_uv), receiver);
	}
	// Separable tent weights keep the center of the penumbra defined; each tap
	// evaluates hardware 2x2 bilinear comparison in 1 fetch instead of 4 loads.
	float visible = 0.0;
	[unroll] for (int y = -1; y <= 1; ++y) {
		[unroll] for (int x = -1; x <= 1; ++x) {
			float2 tap_uv = clamp((base + float2(x, y) * softness) * inv_atlas, min_uv, max_uv);
			float weight = float((2 - abs(x)) * (2 - abs(y)));
			visible += weight * depth_map.SampleCmpLevelZero(tap_uv, receiver);
		}
	}
	return visible / 16.0;
}

float sample_key_visibility(
	Sampler2DShadow depth_map,
	SceneLights lights,
	float3 position,
	float facing,
	bool ground_receiver = false,
	float softness = 0.0
) {
	int count = lights.key_cascade_count;
	if (count == 0) {
		return 1.0;
	}
	if (count == 1) {
		return sample_key_tile(depth_map, lights, 0, position, facing, ground_receiver, softness);
	}
	float depth = dot(position - lights.camera_position, lights.key_view_forward.xyz);
	if (depth >= lights.key_fade_ends.w) {
		return 1.0;
	}
	int cascade = int(depth >= lights.key_fade_ends.x)
		+ int(depth >= lights.key_fade_ends.y)
		+ int(depth >= lights.key_fade_ends.z);
	float visible = sample_key_tile(depth_map, lights, cascade, position, facing, ground_receiver, softness);
	float start = lights.key_fade_starts[cascade];
	if (depth <= start) {
		return visible;
	}
	float end = lights.key_fade_ends[cascade];
	float next = 1.0;
	if (cascade < 3) {
		next = sample_key_tile(depth_map, lights, cascade + 1, position, facing, ground_receiver, softness);
	}
	return lerp(visible, next, smoothstep(start, end, depth));
}
