// Conservative min/max depth Hi-Z pyramid downsample kernel.
//
// OA uses standard Vulkan depth [0 = near, 1 = far] with LESS_OR_EQUAL testing.
// Each R32G32_SFLOAT mip stores float2(min_depth, max_depth) over its source
// footprint (including the extra border texel on odd source dimensions):
//   - .y (max_depth) drives strictly conservative Hi-Z occlusion culling.
//   - .x (min_depth) drives conservative empty-space skipping in Hi-Z SSR.

struct SceneHizPush {
	uint src_width;
	uint src_height;
	uint dst_width;
	uint dst_height;
	uint is_mip0;
};

[[vk::push_constant]] SceneHizPush pc;
[[vk::binding(0, 0)]] Texture2D<float4> src_depth;
[[vk::binding(1, 0)]] RWTexture2D<float2> dst_hiz;

float2 load_minmax(int2 coord) {
	float4 v = src_depth.Load(int3(coord, 0));
	return pc.is_mip0 != 0u ? float2(v.x, v.x) : v.xy;
}

float2 combine_minmax(float2 a, float2 b) {
	return float2(min(a.x, b.x), max(a.y, b.y));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
	int2 dst = int2(tid.xy);
	if (dst.x >= int(pc.dst_width) || dst.y >= int(pc.dst_height)) {
		return;
	}
	int2 base = dst * 2;
	int2 max_src = int2(int(pc.src_width) - 1, int(pc.src_height) - 1);
	float2 d = combine_minmax(
		combine_minmax(
			load_minmax(min(base + int2(0, 0), max_src)),
			load_minmax(min(base + int2(1, 0), max_src))
		),
		combine_minmax(
			load_minmax(min(base + int2(0, 1), max_src)),
			load_minmax(min(base + int2(1, 1), max_src))
		)
	);

	bool odd_x = (pc.src_width & 1u) != 0u && pc.src_width > 1u && dst.x == int(pc.dst_width) - 1;
	bool odd_y = (pc.src_height & 1u) != 0u && pc.src_height > 1u && dst.y == int(pc.dst_height) - 1;
	if (odd_x) {
		d = combine_minmax(d, load_minmax(min(base + int2(2, 0), max_src)));
		d = combine_minmax(d, load_minmax(min(base + int2(2, 1), max_src)));
	}
	if (odd_y) {
		d = combine_minmax(d, load_minmax(min(base + int2(0, 2), max_src)));
		d = combine_minmax(d, load_minmax(min(base + int2(1, 2), max_src)));
	}
	if (odd_x && odd_y) {
		d = combine_minmax(d, load_minmax(max_src));
	}
	dst_hiz[dst] = d;
}
