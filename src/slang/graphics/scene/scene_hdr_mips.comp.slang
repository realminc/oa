// 4-Mip LDS Single-Pass Downsample (SPD) for the linear HDR scene mip chain.
//
// Replaces 4 serial `vkCmdBlitImage` calls and 4 inter-mip transfer barriers
// with 1 compute dispatch + 1 barrier. Mip 1 uses a hardware bilinear sample
// of mip 0 (`src_hdr`); mips 2..=4 reduce progressively in `groupshared` LDS
// (16x16 -> 8x8 -> 4x4 -> 2x2) with edge clamping for odd dimensions.

struct SceneHdrMipsPush {
	uint dst1_width;
	uint dst1_height;
	uint mip_count; // 1..=4 output mips (levels 1..=mip_count)
	uint _pad;
};

[[vk::push_constant]] SceneHdrMipsPush pc;
[[vk::binding(0, 0)]] Sampler2D src_hdr;
[[vk::binding(1, 0)]] RWTexture2D<float4> dst_mip1;
[[vk::binding(2, 0)]] RWTexture2D<float4> dst_mip2;
[[vk::binding(3, 0)]] RWTexture2D<float4> dst_mip3;
[[vk::binding(4, 0)]] RWTexture2D<float4> dst_mip4;

groupshared float4 s_a[16][16];
groupshared float4 s_b[8][8];

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
	uint lx = gtid.x;
	uint ly = gtid.y;

	// Mip 1 (16x16 per workgroup): bilinear box filter over mip 0.
	uint2 dst1 = tid.xy;
	uint2 clamped1 = min(dst1, uint2(pc.dst1_width - 1u, pc.dst1_height - 1u));
	float2 uv1 = (float2(clamped1) + 0.5) / float2(float(pc.dst1_width), float(pc.dst1_height));
	float4 c1 = src_hdr.SampleLevel(uv1, 0.0);
	if (dst1.x < pc.dst1_width && dst1.y < pc.dst1_height) {
		dst_mip1[int2(dst1)] = c1;
	}
	if (pc.mip_count <= 1u) {
		return;
	}
	s_a[ly][lx] = c1;
	GroupMemoryBarrierWithGroupSync();

	// Mip 2 (8x8 per workgroup): 2x2 average from s_a -> s_b.
	uint w2 = max(pc.dst1_width >> 1u, 1u);
	uint h2 = max(pc.dst1_height >> 1u, 1u);
	if (lx < 8u && ly < 8u) {
		uint bx = lx * 2u;
		uint by = ly * 2u;
		float4 c2 = 0.25 * (s_a[by][bx] + s_a[by][bx + 1u] + s_a[by + 1u][bx] + s_a[by + 1u][bx + 1u]);
		uint2 dst2 = gid.xy * 8u + uint2(lx, ly);
		if (dst2.x < w2 && dst2.y < h2) {
			dst_mip2[int2(dst2)] = c2;
		}
		s_b[ly][lx] = c2;
	}
	if (pc.mip_count <= 2u) {
		return;
	}
	GroupMemoryBarrierWithGroupSync();

	// Mip 3 (4x4 per workgroup): 2x2 average from s_b -> s_a[0..4][0..4].
	uint w3 = max(w2 >> 1u, 1u);
	uint h3 = max(h2 >> 1u, 1u);
	if (lx < 4u && ly < 4u) {
		uint bx = lx * 2u;
		uint by = ly * 2u;
		float4 c3 = 0.25 * (s_b[by][bx] + s_b[by][bx + 1u] + s_b[by + 1u][bx] + s_b[by + 1u][bx + 1u]);
		uint2 dst3 = gid.xy * 4u + uint2(lx, ly);
		if (dst3.x < w3 && dst3.y < h3) {
			dst_mip3[int2(dst3)] = c3;
		}
		s_a[ly][lx] = c3;
	}
	if (pc.mip_count <= 3u) {
		return;
	}
	GroupMemoryBarrierWithGroupSync();

	// Mip 4 (2x2 per workgroup): 2x2 average from s_a[0..4][0..4].
	uint w4 = max(w3 >> 1u, 1u);
	uint h4 = max(h3 >> 1u, 1u);
	if (lx < 2u && ly < 2u) {
		uint bx = lx * 2u;
		uint by = ly * 2u;
		float4 c4 = 0.25 * (s_a[by][bx] + s_a[by][bx + 1u] + s_a[by + 1u][bx] + s_a[by + 1u][bx + 1u]);
		uint2 dst4 = gid.xy * 2u + uint2(lx, ly);
		if (dst4.x < w4 && dst4.y < h4) {
			dst_mip4[int2(dst4)] = c4;
		}
	}
}
