// 4-Mip LDS Single-Pass Downsample (SPD) conservative min/max depth Hi-Z pyramid.
//
// OA uses Reverse-Z depth [1 = near, 0 = far] with GREATER_OR_EQUAL testing.
// Each R32G32_SFLOAT mip stores float2(min_depth, max_depth) over its source
// footprint (including the extra border texel on odd source dimensions):
//   - .x (min_depth = farthest) drives strictly conservative Hi-Z occlusion culling.
//   - .y (max_depth = closest) drives conservative empty-space skipping in Hi-Z SSR.
//
// Each 16x16 workgroup produces up to 4 consecutive mip levels in a single
// compute dispatch via groupshared reductions (16x16 -> 8x8 -> 4x4 -> 2x2),
// cutting a 10-mip pyramid from 10 dispatches/barriers down to 3-4.

struct SceneHizPush {
	uint src_width;
	uint src_height;
	uint dst_width;
	uint dst_height;
	uint is_mip0;
	uint mip_count; // 1..=4 consecutive output mips
};

[[vk::push_constant]] SceneHizPush pc;
[[vk::binding(0, 0)]] Texture2D<float4> src_depth;
[[vk::binding(1, 0)]] RWTexture2D<float2> dst_hiz0;
[[vk::binding(2, 0)]] RWTexture2D<float2> dst_hiz1;
[[vk::binding(3, 0)]] RWTexture2D<float2> dst_hiz2;
[[vk::binding(4, 0)]] RWTexture2D<float2> dst_hiz3;

groupshared float2 s_hiz_a[16][16];
groupshared float2 s_hiz_b[8][8];

float2 load_minmax(int2 coord) {
	float4 v = src_depth.Load(int3(coord, 0));
	return pc.is_mip0 != 0u ? float2(v.x, v.x) : v.xy;
}

float2 combine_minmax(float2 a, float2 b) {
	return float2(min(a.x, b.x), max(a.y, b.y));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
	uint lx = gtid.x;
	uint ly = gtid.y;

	// Mip 0 in batch (16x16 per workgroup).
	int2 dst0 = int2(tid.xy);
	float2 d0 = float2(1.0, 0.0);
	if (dst0.x < int(pc.dst_width) && dst0.y < int(pc.dst_height)) {
		int2 base = dst0 * 2;
		int2 max_src = int2(int(pc.src_width) - 1, int(pc.src_height) - 1);
		d0 = combine_minmax(
			combine_minmax(
				load_minmax(min(base + int2(0, 0), max_src)),
				load_minmax(min(base + int2(1, 0), max_src))
			),
			combine_minmax(
				load_minmax(min(base + int2(0, 1), max_src)),
				load_minmax(min(base + int2(1, 1), max_src))
			)
		);

		bool odd_x = (pc.src_width & 1u) != 0u && pc.src_width > 1u && dst0.x == int(pc.dst_width) - 1;
		bool odd_y = (pc.src_height & 1u) != 0u && pc.src_height > 1u && dst0.y == int(pc.dst_height) - 1;
		if (odd_x) {
			d0 = combine_minmax(d0, load_minmax(min(base + int2(2, 0), max_src)));
			d0 = combine_minmax(d0, load_minmax(min(base + int2(2, 1), max_src)));
		}
		if (odd_y) {
			d0 = combine_minmax(d0, load_minmax(min(base + int2(0, 2), max_src)));
			d0 = combine_minmax(d0, load_minmax(min(base + int2(1, 2), max_src)));
		}
		if (odd_x && odd_y) {
			d0 = combine_minmax(d0, load_minmax(max_src));
		}
		dst_hiz0[dst0] = d0;
	}
	if (pc.mip_count <= 1u) {
		return;
	}
	s_hiz_a[ly][lx] = d0;
	GroupMemoryBarrierWithGroupSync();

	// Mip 1 in batch (8x8 per workgroup, reading 16x16 s_hiz_a -> s_hiz_b).
	uint w1 = max(pc.dst_width >> 1u, 1u);
	uint h1 = max(pc.dst_height >> 1u, 1u);
	if (lx < 8u && ly < 8u) {
		uint2 dst1 = gid.xy * 8u + uint2(lx, ly);
		float2 d1 = float2(1.0, 0.0);
		if (dst1.x < w1 && dst1.y < h1) {
			uint bx = lx * 2u;
			uint by = ly * 2u;
			d1 = combine_minmax(
				combine_minmax(s_hiz_a[by][bx], s_hiz_a[by][bx + 1u]),
				combine_minmax(s_hiz_a[by + 1u][bx], s_hiz_a[by + 1u][bx + 1u])
			);
			bool odd_x = (pc.dst_width & 1u) != 0u && pc.dst_width > 1u && dst1.x == w1 - 1u;
			bool odd_y = (pc.dst_height & 1u) != 0u && pc.dst_height > 1u && dst1.y == h1 - 1u;
			if (odd_x) {
				d1 = combine_minmax(d1, s_hiz_a[by][bx + 2u]);
				d1 = combine_minmax(d1, s_hiz_a[by + 1u][bx + 2u]);
			}
			if (odd_y) {
				d1 = combine_minmax(d1, s_hiz_a[by + 2u][bx]);
				d1 = combine_minmax(d1, s_hiz_a[by + 2u][bx + 1u]);
			}
			if (odd_x && odd_y) {
				d1 = combine_minmax(d1, s_hiz_a[by + 2u][bx + 2u]);
			}
			dst_hiz1[int2(dst1)] = d1;
		}
		s_hiz_b[ly][lx] = d1;
	}
	if (pc.mip_count <= 2u) {
		return;
	}
	GroupMemoryBarrierWithGroupSync();

	// Mip 2 in batch (4x4 per workgroup, reading 8x8 s_hiz_b -> s_hiz_a[0..4][0..4]).
	uint w2 = max(w1 >> 1u, 1u);
	uint h2 = max(h1 >> 1u, 1u);
	if (lx < 4u && ly < 4u) {
		uint2 dst2 = gid.xy * 4u + uint2(lx, ly);
		float2 d2 = float2(1.0, 0.0);
		if (dst2.x < w2 && dst2.y < h2) {
			uint bx = lx * 2u;
			uint by = ly * 2u;
			d2 = combine_minmax(
				combine_minmax(s_hiz_b[by][bx], s_hiz_b[by][bx + 1u]),
				combine_minmax(s_hiz_b[by + 1u][bx], s_hiz_b[by + 1u][bx + 1u])
			);
			bool odd_x = (w1 & 1u) != 0u && w1 > 1u && dst2.x == w2 - 1u;
			bool odd_y = (h1 & 1u) != 0u && h1 > 1u && dst2.y == h2 - 1u;
			if (odd_x) {
				d2 = combine_minmax(d2, s_hiz_b[by][bx + 2u]);
				d2 = combine_minmax(d2, s_hiz_b[by + 1u][bx + 2u]);
			}
			if (odd_y) {
				d2 = combine_minmax(d2, s_hiz_b[by + 2u][bx]);
				d2 = combine_minmax(d2, s_hiz_b[by + 2u][bx + 1u]);
			}
			if (odd_x && odd_y) {
				d2 = combine_minmax(d2, s_hiz_b[by + 2u][bx + 2u]);
			}
			dst_hiz2[int2(dst2)] = d2;
		}
		s_hiz_a[ly][lx] = d2;
	}
	if (pc.mip_count <= 3u) {
		return;
	}
	GroupMemoryBarrierWithGroupSync();

	// Mip 3 in batch (2x2 per workgroup, reading 4x4 s_hiz_a).
	uint w3 = max(w2 >> 1u, 1u);
	uint h3 = max(h2 >> 1u, 1u);
	if (lx < 2u && ly < 2u) {
		uint2 dst3 = gid.xy * 2u + uint2(lx, ly);
		if (dst3.x < w3 && dst3.y < h3) {
			uint bx = lx * 2u;
			uint by = ly * 2u;
			float2 d3 = combine_minmax(
				combine_minmax(s_hiz_a[by][bx], s_hiz_a[by][bx + 1u]),
				combine_minmax(s_hiz_a[by + 1u][bx], s_hiz_a[by + 1u][bx + 1u])
			);
			bool odd_x = (w2 & 1u) != 0u && w2 > 1u && dst3.x == w3 - 1u;
			bool odd_y = (h2 & 1u) != 0u && h2 > 1u && dst3.y == h3 - 1u;
			if (odd_x) {
				d3 = combine_minmax(d3, s_hiz_a[by][bx + 2u]);
				d3 = combine_minmax(d3, s_hiz_a[by + 1u][bx + 2u]);
			}
			if (odd_y) {
				d3 = combine_minmax(d3, s_hiz_a[by + 2u][bx]);
				d3 = combine_minmax(d3, s_hiz_a[by + 2u][bx + 1u]);
			}
			if (odd_x && odd_y) {
				d3 = combine_minmax(d3, s_hiz_a[by + 2u][bx + 2u]);
			}
			dst_hiz3[int2(dst3)] = d3;
		}
	}
}
