// Interpolate the four depth comparisons to avoid texel-locked steps as the
// shadow or filter taps move. The depth image only needs ordinary sampled access.
float key_bilinear_visibility(Texture2D<float> depth_map, float2 texel, int2 size, float receiver) {
	int2 base = int2(floor(texel));
	float2 weight = frac(texel);
	int2 lo = clamp(base, int2(0), size - 1);
	int2 hi = clamp(base + 1, int2(0), size - 1);
	float a = receiver <= depth_map.Load(int3(lo, 0)) ? 1.0 : 0.0;
	float b = receiver <= depth_map.Load(int3(hi.x, lo.y, 0)) ? 1.0 : 0.0;
	float c = receiver <= depth_map.Load(int3(lo.x, hi.y, 0)) ? 1.0 : 0.0;
	float d = receiver <= depth_map.Load(int3(hi, 0)) ? 1.0 : 0.0;
	return lerp(lerp(a, b, weight.x), lerp(c, d, weight.x), weight.y);
}

// Directional shadow filtering shared by the surfaces and the canvas receiver.
// Depth 1 is the clear value. A receiver beyond the map's caster depth
// range can still see every blocker without shadowing empty texels.
float sample_key_visibility(
	Texture2D<float> depth_map, float3 projected, float facing, bool ground_receiver = false, float softness = 0.0
) {
	float2 uv = projected.xy * 0.5 + 0.5;
	if (any(uv < 0) || any(uv >= 1) || projected.z <= 0) {
		return 1.0;
	}
	uint width, height;
	depth_map.GetDimensions(width, height);
	int2 size = int2(width, height);
	float2 texel = uv * float2(size);
	float bias = (0.75 + 2.0 * (1.0 - facing)) / float(width);
	float receiver = min(projected.z - bias, 1.0);
	if (!ground_receiver) {
		int2 center = int2(texel);
		float visible = 0;
		[unroll] for (int y = -1; y <= 1; ++y) {
			[unroll] for (int x = -1; x <= 1; ++x) {
				int2 tap = clamp(center + int2(x, y), int2(0), size - 1);
				visible += receiver <= depth_map.Load(int3(tap, 0)) ? 1.0 : 0.0;
			}
		}
		return visible / 9.0;
	}
	float2 center = texel - 0.5;
	if (softness <= 0.0) {
		return key_bilinear_visibility(depth_map, center, size, receiver);
	}
	// Separable tent weights keep the center of the penumbra defined.
	float visible = 0;
	[unroll] for (int y = -1; y <= 1; ++y) {
		[unroll] for (int x = -1; x <= 1; ++x) {
			float2 tap = center + float2(x, y) * softness;
			float weight = float((2 - abs(x)) * (2 - abs(y)));
			visible += weight * key_bilinear_visibility(depth_map, tap, size, receiver);
		}
	}
	return visible / 16.0;
}
