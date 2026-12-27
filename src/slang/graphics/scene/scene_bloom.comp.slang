// Compute bloom pyramid: Karis-weighted 13-tap prefilter/downsample,
// 3-mip LDS single-pass downsample (SPD), and 9-tap tent upsample-accumulate.
//
// Mode 0: Prefilter + 13-tap Karis downsample from linear HDR mip 0 -> bloom mip 0.
// Mode 1: Progressive 13-tap downsample bloom[k] -> bloom[k + 1].
// Mode 2: Progressive 9-tap tent upsample bloom[k + 1] + bloom[k] -> bloom[k].
// Mode 3: Single-pass 3-mip LDS downsample bloom[0] -> bloom[1..=mip_count]
//         (8x8 -> 4x4 -> 2x2 in groupshared memory, cutting 3 dispatches/barriers to 1).

struct SceneBloomPush {
	uint mode;
	uint dst_width;
	uint dst_height;
	float threshold;
	float pc_exposure;
	uint use_gpu_exposure;
	float upsample_weight;
	uint mip_count; // Mode 3: 1..=3 output mips (levels 1..=mip_count)
};

[[vk::push_constant]] SceneBloomPush pc;
[[vk::binding(0, 0)]] Sampler2D src_tex;
[[vk::binding(1, 0)]] RWTexture2D<float4> dst_img;
[[vk::binding(2, 0)]] StructuredBuffer<float4> exposure_state;
[[vk::binding(3, 0)]] RWTexture2D<float4> dst_mip1;
[[vk::binding(4, 0)]] RWTexture2D<float4> dst_mip2;

groupshared float3 s_b0[8][8];
groupshared float3 s_b1[4][4];

float active_exp_gain() {
	if (pc.use_gpu_exposure != 0u) {
		float gpu_exp = exposure_state[0].x;
		if (isfinite(gpu_exp) && gpu_exp > 0.0) {
			return clamp(gpu_exp, 1e-7, 1e7);
		}
	}
	return max(pc.pc_exposure, 1e-7);
}

float3 bloom_extract(float3 rgb, float threshold, float exp_gain) {
	rgb = clamp(max(rgb, 0.0), float3(0.0), float3(64.0 / max(exp_gain, 1e-7)));
	float brightness = max(rgb.r, max(rgb.g, rgb.b));
	float knee = max(threshold * 0.5, 0.05);
	float soft = clamp(brightness - threshold + knee, 0.0, 2.0 * knee);
	soft = (soft * soft) / max(4.0 * knee, 1e-5);
	float contrib = max(soft, brightness - threshold) / max(brightness, 1e-5);
	return rgb * max(contrib, 0.0);
}

float karis_weight(float3 rgb, float exp_gain) {
	float luma = dot(rgb * exp_gain, float3(0.2126, 0.7152, 0.0722));
	return rcp(1.0 + max(luma, 0.0));
}

float3 sample_13tap_downsample(float2 uv, float2 dst_size) {
	float2 t = 0.5 / dst_size;
	float3 a = max(src_tex.SampleLevel(uv + float2(-2.0 * t.x,  2.0 * t.y), 0.0).rgb, 0.0);
	float3 b = max(src_tex.SampleLevel(uv + float2( 0.0,        2.0 * t.y), 0.0).rgb, 0.0);
	float3 c = max(src_tex.SampleLevel(uv + float2( 2.0 * t.x,  2.0 * t.y), 0.0).rgb, 0.0);
	float3 d = max(src_tex.SampleLevel(uv + float2(-2.0 * t.x,  0.0),       0.0).rgb, 0.0);
	float3 e = max(src_tex.SampleLevel(uv,                                   0.0).rgb, 0.0);
	float3 f = max(src_tex.SampleLevel(uv + float2( 2.0 * t.x,  0.0),       0.0).rgb, 0.0);
	float3 g = max(src_tex.SampleLevel(uv + float2(-2.0 * t.x, -2.0 * t.y), 0.0).rgb, 0.0);
	float3 h = max(src_tex.SampleLevel(uv + float2( 0.0,       -2.0 * t.y), 0.0).rgb, 0.0);
	float3 i = max(src_tex.SampleLevel(uv + float2( 2.0 * t.x, -2.0 * t.y), 0.0).rgb, 0.0);
	float3 j = max(src_tex.SampleLevel(uv + float2(-t.x,  t.y), 0.0).rgb, 0.0);
	float3 k = max(src_tex.SampleLevel(uv + float2( t.x,  t.y), 0.0).rgb, 0.0);
	float3 l = max(src_tex.SampleLevel(uv + float2(-t.x, -t.y), 0.0).rgb, 0.0);
	float3 m = max(src_tex.SampleLevel(uv + float2( t.x, -t.y), 0.0).rgb, 0.0);
	float3 g0 = (j + k + l + m) * 0.25;
	float3 g1 = (a + b + d + e) * 0.25;
	float3 g2 = (b + c + e + f) * 0.25;
	float3 g3 = (d + e + g + h) * 0.25;
	float3 g4 = (e + f + h + i) * 0.25;
	return g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
	if (pc.mode == 3u) {
		// Single-pass 3-mip LDS downsample: bloom[0] -> bloom[1..=mip_count].
		uint lx = gtid.x;
		uint ly = gtid.y;
		uint2 dst1 = tid.xy;
		uint2 clamped1 = min(dst1, uint2(pc.dst_width - 1u, pc.dst_height - 1u));
		float2 dst1_size = float2(float(pc.dst_width), float(pc.dst_height));
		float2 uv1 = (float2(clamped1) + 0.5) / dst1_size;
		float3 c1 = sample_13tap_downsample(uv1, dst1_size);
		if (dst1.x < pc.dst_width && dst1.y < pc.dst_height) {
			dst_img[int2(dst1)] = float4(c1, 1.0);
		}
		if (pc.mip_count <= 1u) {
			return;
		}
		s_b0[ly][lx] = c1;
		GroupMemoryBarrierWithGroupSync();

		uint w2 = max(pc.dst_width >> 1u, 1u);
		uint h2 = max(pc.dst_height >> 1u, 1u);
		if (lx < 4u && ly < 4u) {
			uint bx = lx * 2u;
			uint by = ly * 2u;
			float3 c2 = 0.25 * (s_b0[by][bx] + s_b0[by][bx + 1u] + s_b0[by + 1u][bx] + s_b0[by + 1u][bx + 1u]);
			uint2 dst2 = gid.xy * 4u + uint2(lx, ly);
			if (dst2.x < w2 && dst2.y < h2) {
				dst_mip1[int2(dst2)] = float4(c2, 1.0);
			}
			s_b1[ly][lx] = c2;
		}
		if (pc.mip_count <= 2u) {
			return;
		}
		GroupMemoryBarrierWithGroupSync();

		uint w3 = max(w2 >> 1u, 1u);
		uint h3 = max(h2 >> 1u, 1u);
		if (lx < 2u && ly < 2u) {
			uint bx = lx * 2u;
			uint by = ly * 2u;
			float3 c3 = 0.25 * (s_b1[by][bx] + s_b1[by][bx + 1u] + s_b1[by + 1u][bx] + s_b1[by + 1u][bx + 1u]);
			uint2 dst3 = gid.xy * 2u + uint2(lx, ly);
			if (dst3.x < w3 && dst3.y < h3) {
				dst_mip2[int2(dst3)] = float4(c3, 1.0);
			}
		}
		return;
	}

	int2 dst = int2(tid.xy);
	if (dst.x >= int(pc.dst_width) || dst.y >= int(pc.dst_height)) {
		return;
	}
	float2 dst_size = float2(float(pc.dst_width), float(pc.dst_height));
	float2 uv = (float2(dst) + 0.5) / dst_size;

	if (pc.mode == 2u) {
		// 9-tap tent upsample from coarser mip into dst_img.
		float2 texel = 1.25 / dst_size;
		float3 s = src_tex.SampleLevel(uv, 0.0).rgb * 4.0;
		s += (src_tex.SampleLevel(uv + float2(-texel.x, 0.0), 0.0).rgb
			+ src_tex.SampleLevel(uv + float2( texel.x, 0.0), 0.0).rgb
			+ src_tex.SampleLevel(uv + float2(0.0, -texel.y), 0.0).rgb
			+ src_tex.SampleLevel(uv + float2(0.0,  texel.y), 0.0).rgb) * 2.0;
		s += src_tex.SampleLevel(uv + float2(-texel.x, -texel.y), 0.0).rgb
			+ src_tex.SampleLevel(uv + float2( texel.x, -texel.y), 0.0).rgb
			+ src_tex.SampleLevel(uv + float2(-texel.x,  texel.y), 0.0).rgb
			+ src_tex.SampleLevel(uv + float2( texel.x,  texel.y), 0.0).rgb;
		float3 up = s * (1.0 / 16.0);
		float3 cur = dst_img[dst].rgb;
		dst_img[dst] = float4(cur + up * pc.upsample_weight, 1.0);
		return;
	}

	// 13-tap box/tent downsample (Jimenez / COD:AW pattern).
	float2 t = 0.5 / dst_size;
	float3 a = max(src_tex.SampleLevel(uv + float2(-2.0 * t.x,  2.0 * t.y), 0.0).rgb, 0.0);
	float3 b = max(src_tex.SampleLevel(uv + float2( 0.0,        2.0 * t.y), 0.0).rgb, 0.0);
	float3 c = max(src_tex.SampleLevel(uv + float2( 2.0 * t.x,  2.0 * t.y), 0.0).rgb, 0.0);
	float3 d = max(src_tex.SampleLevel(uv + float2(-2.0 * t.x,  0.0),       0.0).rgb, 0.0);
	float3 e = max(src_tex.SampleLevel(uv,                                   0.0).rgb, 0.0);
	float3 f = max(src_tex.SampleLevel(uv + float2( 2.0 * t.x,  0.0),       0.0).rgb, 0.0);
	float3 g = max(src_tex.SampleLevel(uv + float2(-2.0 * t.x, -2.0 * t.y), 0.0).rgb, 0.0);
	float3 h = max(src_tex.SampleLevel(uv + float2( 0.0,       -2.0 * t.y), 0.0).rgb, 0.0);
	float3 i = max(src_tex.SampleLevel(uv + float2( 2.0 * t.x, -2.0 * t.y), 0.0).rgb, 0.0);
	float3 j = max(src_tex.SampleLevel(uv + float2(-t.x,  t.y), 0.0).rgb, 0.0);
	float3 k = max(src_tex.SampleLevel(uv + float2( t.x,  t.y), 0.0).rgb, 0.0);
	float3 l = max(src_tex.SampleLevel(uv + float2(-t.x, -t.y), 0.0).rgb, 0.0);
	float3 m = max(src_tex.SampleLevel(uv + float2( t.x, -t.y), 0.0).rgb, 0.0);

	float3 g0 = (j + k + l + m) * 0.25;
	float3 g1 = (a + b + d + e) * 0.25;
	float3 g2 = (b + c + e + f) * 0.25;
	float3 g3 = (d + e + g + h) * 0.25;
	float3 g4 = (e + f + h + i) * 0.25;

	float3 out_rgb;
	if (pc.mode == 0u) {
		float exp_gain = active_exp_gain();
		float threshold = max(pc.threshold * (pc.pc_exposure / exp_gain), 0.0);
		g0 = bloom_extract(g0, threshold, exp_gain);
		g1 = bloom_extract(g1, threshold, exp_gain);
		g2 = bloom_extract(g2, threshold, exp_gain);
		g3 = bloom_extract(g3, threshold, exp_gain);
		g4 = bloom_extract(g4, threshold, exp_gain);
		float w0 = 0.500 * karis_weight(g0, exp_gain);
		float w1 = 0.125 * karis_weight(g1, exp_gain);
		float w2 = 0.125 * karis_weight(g2, exp_gain);
		float w3 = 0.125 * karis_weight(g3, exp_gain);
		float w4 = 0.125 * karis_weight(g4, exp_gain);
		out_rgb = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4)
			/ max(w0 + w1 + w2 + w3 + w4, 1e-5);
	} else {
		out_rgb = g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
	}
	dst_img[dst] = float4(out_rgb, 1.0);
}
