// Directional shadow filtering shared by the surfaces and the canvas receiver.
// Depth 1 is the clear value. A receiver beyond the map's caster depth
// range can still see every blocker without shadowing empty texels.
float sample_key_visibility(Texture2D<float> depth_map, float3 projected, float facing) {
	float2 uv = projected.xy * 0.5 + 0.5;
	if (any(uv < 0) || any(uv >= 1) || projected.z <= 0) {
		return 1.0;
	}
	uint width, height;
	depth_map.GetDimensions(width, height);
	int2 size = int2(width, height);
	int2 center = int2(uv * float2(size));
	float bias = (0.75 + 2.0 * (1.0 - facing)) / float(width);
	float visible = 0;
	[unroll] for (int y = -1; y <= 1; ++y) {
		[unroll] for (int x = -1; x <= 1; ++x) {
			int2 tap = clamp(center + int2(x, y), int2(0), size - 1);
			visible += min(projected.z - bias, 1.0) <= depth_map.Load(int3(tap, 0)) ? 1.0 : 0.0;
		}
	}
	return visible / 9.0;
}
