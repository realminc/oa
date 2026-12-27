// Half-resolution compute Screen-Space Ambient Occlusion (SSAO) + 1-bounce
// Screen-Space Global Illumination (SSGI).
//
// Outputs float4(bounce_rgb, raw_obscurance) to half-res `ss_a`, followed by
// separable depth-aware bilateral blur (`scene_ss_blur.comp.slang`) and a
// depth-weighted upsample in `scene_post.frag.slang`.

#include "../common/brdf.slang"
#include "../common/lights.slang"

struct SsLightingPush {
	uint full_width;
	uint full_height;
	uint half_width;
	uint half_height;
	uint flags; // bit 0: do_ao, bit 1: do_gi, bit 2: premultiplied, bit 3: gpu_exposure
	float occlusion_radius;
	float pc_exposure;
	float projection_x;
	float projection_y;
	float projection_zz;
	float projection_tz;
	float projection_zw;
	float projection_tw;
};

[[vk::push_constant]] SsLightingPush pc;
[[vk::binding(0, 0)]] Sampler2D hdr_texture;
[[vk::binding(1, 0)]] Texture2D<float> scene_depth;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> exposure_state;
[[vk::binding(7, 0)]] RWTexture2D<float4> ss_a;
[[vk::binding(0, 1)]] ConstantBuffer<SceneLights> scene_lights;

float active_exp_gain() {
	if ((pc.flags & 8u) != 0u) {
		float gpu_exp = exposure_state[0].x;
		if (isfinite(gpu_exp) && gpu_exp > 0.0) {
			return clamp(gpu_exp, 1e-7, 1e7);
		}
	}
	return max(pc.pc_exposure, 1e-7);
}

float depth_at(int2 pixel, int2 size) {
	if (any(pixel < 0) || any(pixel >= size)) {
		return 0.0;
	}
	return scene_depth.Load(int3(pixel, 0));
}

float3 view_position(int2 pixel, int2 size, float depth) {
	float2 ndc = 2.0 * ((float2(pixel) + 0.5) / float2(size)) - 1.0;
	float z = fma(-depth, pc.projection_tw, pc.projection_tz)
		/ fma(depth, pc.projection_zw, -pc.projection_zz);
	float w = fma(z, pc.projection_zw, pc.projection_tw);
	return float3(ndc * w / float2(pc.projection_x, pc.projection_y), z);
}

float3 depth_tangent(int2 pixel, int2 axis, int2 size, float3 center) {
	float near_depth = depth_at(pixel - axis, size);
	float far_depth = depth_at(pixel + axis, size);
	if (near_depth <= 0.0 && far_depth <= 0.0) {
		return float3(0.0);
	}
	float3 left = near_depth > 0.0 ? center - view_position(pixel - axis, size, near_depth) : float3(0.0);
	float3 right = far_depth > 0.0 ? view_position(pixel + axis, size, far_depth) - center : float3(0.0);
	return far_depth <= 0.0 || (near_depth > 0.0 && abs(left.z) < abs(right.z)) ? left : right;
}

float3 sample_hdr_radiance(int2 tap, int2 size, bool premultiplied, float mip_level, float peak_limit) {
	float2 tap_uv = (float2(tap) + 0.5) / float2(size);
	float4 sample_val = hdr_texture.SampleLevel(tap_uv, mip_level);
	float3 rgb = max(sample_val.rgb, 0.0);
	if (premultiplied && sample_val.a > 1e-3) {
		rgb /= sample_val.a;
	}
	float peak = max(rgb.r, max(rgb.g, rgb.b));
	if (peak > peak_limit) {
		rgb *= peak_limit / peak;
	}
	return rgb * sample_val.a;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
	int2 half_px = int2(tid.xy);
	if (half_px.x >= int(pc.half_width) || half_px.y >= int(pc.half_height)) {
		return;
	}
	int2 size = int2(int(pc.full_width), int(pc.full_height));
	int2 pixel = min(half_px * 2, size - 1);
	float depth = depth_at(pixel, size);
	if (depth <= 0.0) {
		ss_a[half_px] = float4(0.0, 0.0, 0.0, 0.0);
		return;
	}

	bool do_ao = (pc.flags & 1u) != 0u;
	bool do_gi = (pc.flags & 2u) != 0u;
	bool premultiplied = (pc.flags & 4u) != 0u;

	uint hw, hh, mip_levels;
	hdr_texture.GetDimensions(0, hw, hh, mip_levels);
	float max_mip = float(max(mip_levels, 1u) - 1u);
	float peak_limit = 8.0 / active_exp_gain();

	float3 center = view_position(pixel, size, depth);
	float base_radius = do_ao ? pc.occlusion_radius : 1.0;
	float radius_px = clamp(float(size.y) / 45.0, 5.0, 40.0) * base_radius;
	float clip_w = abs(fma(center.z, pc.projection_zw, pc.projection_tw));
	float pixel_height = 2.0 * clip_w / (abs(pc.projection_y) * float(size.y));
	float radius = radius_px * pixel_height;

	float3 dx = depth_tangent(pixel, int2(1, 0), size, center);
	float3 dy = depth_tangent(pixel, int2(0, 1), size, center);
	float3 normal = cross(dy, dx);
	float normal_len = length(normal);
	if (!(normal_len > 0.0) || max(abs(dx.z), abs(dy.z)) > radius) {
		ss_a[half_px] = float4(0.0, 0.0, 0.0, 0.0);
		return;
	}
	normal *= (normal.z < 0.0 ? -1.0 : 1.0) / normal_len;

	const float2 directions[12] = {
		float2(1.0, 0.0), float2(0.8660254, 0.5), float2(0.5, 0.8660254),
		float2(0.0, 1.0), float2(-0.5, 0.8660254), float2(-0.8660254, 0.5),
		float2(-1.0, 0.0), float2(-0.8660254, -0.5), float2(-0.5, -0.8660254),
		float2(0.0, -1.0), float2(0.5, -0.8660254), float2(0.8660254, -0.5),
	};
	// Wave 4A: On temporally denoised interactive frames (bit 4 set), rotate a
	// half-tap 6+4 pattern with golden-ratio Interleaved Gradient Noise so each
	// frame costs 2x less while 7-frame temporal integration yields >70 effective taps.
	bool temporal_half = (pc.flags & 16u) != 0u;
	uint frame_idx = (pc.flags >> 8u) & 63u;
	int phase = ((half_px.x & 1) + (half_px.y & 1) * 2) * 3;
	float cos_r = 1.0;
	float sin_r = 0.0;
	float ring_jitter = 0.0;
	if (temporal_half) {
		float2 fp = float2(half_px) + 5.588238 * float(frame_idx);
		float ign = fract(52.9829189 * fract(dot(fp, float2(0.06711056, 0.00583715))));
		float angle = ign * 6.2831853;
		cos_r = cos(angle);
		sin_r = sin(angle);
		ring_jitter = fract(ign * 1.61803399) * 0.25 - 0.125;
	}
	int inner_count = temporal_half ? 6 : 12;
	int inner_stride = temporal_half ? 2 : 1;
	float obscurance = 0.0;
	float3 bounce = float3(0.0);
	float gi_mip = min(1.0, max_mip);
	for (int i = 0; i < inner_count; ++i) {
		float ring = ((i & 1) == 0 ? 0.45 : 0.90) + ring_jitter;
		float2 base_dir = directions[(i * inner_stride + phase) % 12];
		float2 dir = temporal_half
			? float2(base_dir.x * cos_r - base_dir.y * sin_r, base_dir.x * sin_r + base_dir.y * cos_r)
			: base_dir;
		int2 tap = pixel + int2(round(radius_px * ring * dir));
		float tap_depth = depth_at(tap, size);
		if (tap_depth > 0.0) {
			float3 delta = view_position(tap, size, tap_depth) - center;
			float dist = length(delta);
			float horizon = dot(normal, delta) / max(dist, radius * 0.001);
			float falloff = 1.0 - smoothstep(0.25, 1.0, dist / radius);
			obscurance += saturate((horizon - 0.10) * 2.0) * falloff;
			if (do_gi && horizon > 0.05) {
				float gi_weight = saturate(horizon - 0.05) * falloff;
				if (gi_weight > 0.0) {
					bounce += sample_hdr_radiance(tap, size, premultiplied, gi_mip, peak_limit) * gi_weight;
				}
			}
		}
	}
	float inv_samples = 1.0 / float(inner_count);
	if (do_gi) {
		float wide_px = clamp(float(size.y) / 14.0, 12.0, 96.0) * max(scene_lights.indirect_radius, 0.25);
		float wide_radius = wide_px * pixel_height * 2.5;
		float wide_mip = min(2.5, max_mip);
		int wide_count = temporal_half ? 4 : 8;
		float3 wide_bounce = float3(0.0);
		for (int i = 0; i < wide_count; ++i) {
			float ring = ((i & 1) == 0 ? 0.55 : 1.0) + ring_jitter;
			float2 base_dir = directions[(i * 3 + 1 + phase) % 12];
			float2 dir = temporal_half
				? float2(base_dir.x * cos_r - base_dir.y * sin_r, base_dir.x * sin_r + base_dir.y * cos_r)
				: base_dir;
			int2 tap = pixel + int2(round(wide_px * ring * dir));
			float tap_depth = depth_at(tap, size);
			if (tap_depth < 1.0) {
				float3 delta = view_position(tap, size, tap_depth) - center;
				float dist = length(delta);
				float horizon = dot(normal, delta) / max(dist, wide_radius * 0.001);
				if (horizon > 0.04) {
					float falloff = 1.0 - smoothstep(0.15, 1.0, dist / wide_radius);
					wide_bounce += sample_hdr_radiance(tap, size, premultiplied, wide_mip, peak_limit)
						* (saturate(horizon - 0.04) * falloff);
				}
			}
		}
		bounce = bounce * (1.25 * inv_samples) + wide_bounce * (1.35 / float(wide_count));
	}
	ss_a[half_px] = float4(do_gi ? bounce : float3(0.0), do_ao ? (obscurance * (2.0 * inv_samples)) : 0.0);
}
