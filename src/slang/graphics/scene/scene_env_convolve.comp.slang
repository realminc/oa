// Environment dome convolution for split-sum IBL:
//   mode 0 — per-lane SH9 radiance projection partials over the source dome
//   mode 1 — GGX prefilter of one output mip level (importance-sampled)
//   mode 2 — SH partial reduction + cosine-lobe weighting (9 lanes)
// The equirectangular map uses the dome_sample_at convention:
//   u = atan2(z, x) / (2 pi) + 0.5,  v = acos(y) / pi.
//
// sh_buffer layout: [partial_count * 9] radiance partials, then [9]
// cosine-convolved irradiance coefficients at index partial_count * 9.

#include "../common/brdf.slang"

struct EnvConvolvePush {
	uint mode;
	uint dst_mip;
	uint mip_count;
	uint src_width;
	uint src_height;
	uint partial_count;
	uint samples;
	uint _pad;
};
[[vk::push_constant]] EnvConvolvePush pc;

[[vk::binding(0, 0)]] Sampler2D dome;
[[vk::binding(1, 0)]] RWTexture2D<float4> dst;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> sh_buffer;

static const float TWO_PI = 6.28318530718;

float3 equirect_dir(float u, float v) {
	float phi = (u - 0.5) * TWO_PI;
	float theta = v * PI;
	float sin_theta = sin(theta);
	return float3(sin_theta * cos(phi), cos(theta), sin_theta * sin(phi));
}

float2 equirect_uv(float3 d) {
	return float2(
		atan2(d.z, d.x) * (0.5 * INV_PI) + 0.5,
		acos(clamp(d.y, -1.0, 1.0)) * INV_PI
	);
}

// One workgroup geometry for every mode; the mode branch is uniform because
// the push block is identical across the dispatch.
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
	if (pc.mode == 0) {
		// Radiance SH partial for this lane's strided texel subset.
		uint lane = tid.x;
		if (lane >= pc.partial_count) {
			return;
		}
		float3 acc[9];
		[unroll] for (uint k = 0; k < 9; ++k) {
			acc[k] = float3(0.0);
		}
		uint total = pc.src_width * pc.src_height;
		float dphi = TWO_PI / float(pc.src_width);
		float dtheta = PI / float(pc.src_height);
		for (uint idx = lane; idx < total; idx += pc.partial_count) {
			uint x = idx % pc.src_width;
			uint y = idx / pc.src_width;
			float u = (float(x) + 0.5) / float(pc.src_width);
			float v = (float(y) + 0.5) / float(pc.src_height);
			float3 d = equirect_dir(u, v);
			float solid_angle = sin(v * PI) * dphi * dtheta;
			float3 radiance = dome.SampleLevel(float2(u, v), 0.0).rgb;
			[unroll] for (uint k = 0; k < 9; ++k) {
				acc[k] += radiance * sh_basis(k, d) * solid_angle;
			}
		}
		[unroll] for (uint k = 0; k < 9; ++k) {
			sh_buffer[lane * 9 + k] = float4(acc[k], 0.0);
		}
		return;
	}
	if (pc.mode == 2) {
		// Reduce partials + apply the cosine-lobe weights -> irradiance SH.
		// The renderer's dome convention is radiance-scaled (irradiance/PI,
		// matching the direct-light `1/PI` terms), so the stored coefficients
		// are divided by PI: a uniform unit dome then evaluates to 1.0.
		uint k = tid.x;
		if (k >= 9) {
			return;
		}
		float3 sum = float3(0.0);
		for (uint i = 0; i < pc.partial_count; ++i) {
			sum += sh_buffer[i * 9 + k].xyz;
		}
		sh_buffer[pc.partial_count * 9 + k] =
			float4(sum * sh_cosine_lobe(k) * INV_PI, 0.0);
		return;
	}
	// mode 1 — GGX prefilter for one dst mip. The dispatch is
	// (ceil(dst_w / 64), dst_h, 1): tid.x is the column, tid.y the row.
	uint dst_w = max(pc.src_width >> pc.dst_mip, 1u);
	uint dst_h = max(pc.src_height >> pc.dst_mip, 1u);
	if (tid.x >= dst_w || tid.y >= dst_h) {
		return;
	}
	float3 r = equirect_dir(
		(float(tid.x) + 0.5) / float(dst_w),
		(float(tid.y) + 0.5) / float(dst_h)
	);
	float roughness = float(pc.dst_mip) / float(max(pc.mip_count - 1u, 1u));
	float3 acc = float3(0.0);
	float weight = 0.0;
	[loop] for (uint i = 0; i < pc.samples; ++i) {
		float2 xi = hammersley(i, pc.samples);
		float3 h = importance_sample_ggx(xi, r, roughness);
		float3 l = normalize(2.0 * dot(r, h) * h - r);
		float n_dot_l = saturate(dot(r, l));
		if (n_dot_l > 0.0) {
			float2 uv = equirect_uv(l);
			uv.y = clamp(uv.y, 0.001, 0.999);
			acc += dome.SampleLevel(uv, 0.0).rgb * n_dot_l;
			weight += n_dot_l;
		}
	}
	dst[tid.xy] = float4(acc / max(weight, 1e-5), 1.0);
}
