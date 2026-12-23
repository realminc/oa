// Half-resolution compute Hi-Z Screen-Space Specular Reflections (SSR).
//
// Uses the dual min/max Hi-Z pyramid's `.x` (min_depth) channel to quickly
// reject empty coarse tiles before testing full-res scene depth and 4-step
// binary refinement. Outputs half-res `ssr_add` and `ssr_replace`.

#include "../common/brdf.slang"
#include "../common/lights.slang"

struct SceneSsrPush {
	uint full_width;
	uint full_height;
	uint half_width;
	uint half_height;
	uint hiz_width;
	uint hiz_height;
	uint hiz_mips;
	uint flags; // bit 0: premultiplied
	float projection_zz;
	float projection_tz;
	float projection_zw;
	float projection_tw;
	row_major float4x4 inverse_view_projection;
};

[[vk::push_constant]] SceneSsrPush pc;
[[vk::binding(0, 0)]] Sampler2D hdr_texture;
[[vk::binding(1, 0)]] Texture2D<float> scene_depth;
[[vk::binding(2, 0)]] Texture2D<float2> hiz_depth;
[[vk::binding(3, 0)]] Texture2D<float4> gbuffer_normal_roughness;
[[vk::binding(4, 0)]] Texture2D<float4> gbuffer_f0;
[[vk::binding(9, 0)]] RWTexture2D<float4> ssr_add_img;
[[vk::binding(10, 0)]] RWTexture2D<float4> ssr_replace_img;
[[vk::binding(0, 1)]] ConstantBuffer<SceneLights> scene_lights;
[[vk::binding(1, 1)]] Sampler2D dome_texture;

float ssr_view_depth(float depth) {
	float z = fma(-depth, pc.projection_tw, pc.projection_tz)
		/ fma(depth, pc.projection_zw, -pc.projection_zz);
	return abs(z);
}

float3 dome_radiance(float3 direction) {
	const float inv_pi = 0.31830988618;
	const float inv_2pi = 0.15915494309;
	float u = atan2(direction.z, direction.x) * (0.5 * inv_pi) + 0.5;
	u = fract(u + scene_lights.env_params.x * inv_2pi);
	float v = acos(clamp(direction.y, -1.0, 1.0)) * inv_pi;
	uint dw, dh, dm;
	dome_texture.GetDimensions(0, dw, dh, dm);
	float half_texel = 0.5 / float(max(dh, 1u));
	float lod = scene_lights.env_params.y * float(max(dm, 1u) - 1u);
	float3 dome = dome_texture.SampleLevel(float2(u, clamp(v, half_texel, 1.0 - half_texel)), lod).rgb;
	return dome + studio_lobes_radiance(scene_lights, direction);
}

float3 ssr_dome_radiance(float3 direction, float roughness) {
	if (scene_lights.ambient_scale <= 0.0) {
		return float3(0.0);
	}
	if (scene_lights.use_ibl != 0) {
		return dome_radiance(direction) * scene_lights.ambient_scale;
	}
	float sky_weight = lerp(smoothstep(-0.2, 0.35, direction.y), 0.5, roughness);
	return lerp(0.24, 0.85, sky_weight) * scene_lights.ambient_scale;
}

float3 sample_ssr_hdr(float2 sample_uv, bool premultiplied, float mip_level) {
	float4 val = hdr_texture.SampleLevel(sample_uv, mip_level);
	float3 rgb = max(val.rgb, 0.0);
	if (premultiplied && val.a > 1e-3) {
		rgb /= val.a;
	}
	float peak = max(rgb.r, max(rgb.g, rgb.b));
	if (peak > 16.0) {
		rgb *= 16.0 / peak;
	}
	return rgb;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
	int2 half_px = int2(tid.xy);
	if (half_px.x >= int(pc.half_width) || half_px.y >= int(pc.half_height)) {
		return;
	}
	ssr_add_img[half_px] = float4(0.0);
	ssr_replace_img[half_px] = float4(0.0);

	int2 size = int2(int(pc.full_width), int(pc.full_height));
	int2 pixel = min(half_px * 2, size - 1);
	float depth = scene_depth.Load(int3(pixel, 0));
	if (depth >= 1.0) {
		return;
	}
	float4 nr = gbuffer_normal_roughness.Load(int3(pixel, 0));
	float4 f0_mask = gbuffer_f0.Load(int3(pixel, 0));
	float mask = f0_mask.a;
	float roughness = nr.w;
	float max_roughness = max(scene_lights.ssr_params.x, 0.05);
	if (mask <= 0.001 || roughness >= max_roughness) {
		return;
	}
	float n_len_sq = dot(nr.xyz, nr.xyz);
	if (!(n_len_sq > 1e-6)) {
		return;
	}
	float3 N = nr.xyz * rsqrt(n_len_sq);
	float2 uv = (float2(pixel) + 0.5) / float2(size);
	float4 world_h = mul(float4(uv * 2.0 - 1.0, depth, 1.0), pc.inverse_view_projection);
	if (abs(world_h.w) < 1e-6) {
		return;
	}
	float3 world_pos = world_h.xyz / world_h.w;
	float3 V = scene_lights.orthographic_view.w > 0.5
		? normalize(scene_lights.orthographic_view.xyz)
		: normalize(scene_lights.camera_position - world_pos);
	float n_dot_v = saturate(dot(N, V));
	if (n_dot_v < 1e-3) {
		return;
	}
	float3 R = normalize(reflect(-V, N));

	float ign = frac(52.9829189 * frac(dot(float2(half_px), float2(0.06711056, 0.00583715))));
	float jitter = 0.35 + 0.65 * ign;

	float cam_dist = length(scene_lights.camera_position - world_pos);
	float max_dist = max(scene_lights.ssr_params.y, 0.5);
	float thickness_scale = max(scene_lights.ssr_params.z, 0.25);
	float start_bias = max(max_dist * 0.004, cam_dist * 0.004);
	float3 ray_origin = world_pos + N * start_bias;

	bool has_hiz = pc.hiz_width > 0u && pc.hiz_height > 0u && pc.hiz_mips > 1u;
	int coarse_mip = has_hiz ? min(1, int(pc.hiz_mips) - 1) : 0;
	int2 coarse_dims = int2(max(int(pc.hiz_width) >> coarse_mip, 1), max(int(pc.hiz_height) >> coarse_mip, 1));

	const int STEPS = 28;
	float prev_t = 0.0;
	bool hit = false;
	float hit_t = 0.0;
	float2 hit_uv = uv;
	float prev_step_size = max_dist / float(STEPS);

	for (int i = 1; i <= STEPS; ++i) {
		float frac_t = (float(i) - 1.0 + jitter) / float(STEPS);
		float t = max_dist * (frac_t * frac_t);
		float step_size = max(t - prev_t, 1e-4);
		float3 sample_pos = ray_origin + R * t;
		float4 clip = mul(float4(sample_pos, 1.0), scene_lights.view_projection);
		if (clip.w <= 1e-4) {
			break;
		}
		float3 ndc = clip.xyz / clip.w;
		float2 sample_uv = ndc.xy * 0.5 + 0.5;
		if (any(sample_uv < 0.0) || any(sample_uv > 1.0) || ndc.z <= 0.0 || ndc.z >= 1.0) {
			break;
		}
		// Hi-Z conservative empty-space skip: if ray is strictly in front of the
		// tile's minimum depth, no surface in this block can intersect here.
		if (has_hiz) {
			int2 hiz_coord = clamp(int2(sample_uv * float2(coarse_dims)), int2(0, 0), coarse_dims - 1);
			float min_z = hiz_depth.Load(int3(hiz_coord, coarse_mip)).x;
			if (ndc.z < min_z) {
				prev_t = t;
				prev_step_size = step_size;
				continue;
			}
		}
		int2 tap = clamp(int2(sample_uv * float2(size)), int2(0, 0), size - 1);
		float scene_z = scene_depth.Load(int3(tap, 0));
		if (scene_z < 0.9999) {
			float ray_d = ssr_view_depth(ndc.z);
			float scene_d = ssr_view_depth(scene_z);
			float diff = ray_d - scene_d;
			float thickness = max(step_size * 1.65, max_dist * 0.025) * thickness_scale;
			if (diff > 0.0 && diff < thickness) {
				float lo = prev_t;
				float hi = t;
				float2 best_uv = sample_uv;
				float best_t = t;
				[unroll] for (int b = 0; b < 4; ++b) {
					float mid = 0.5 * (lo + hi);
					float3 mid_pos = ray_origin + R * mid;
					float4 mid_clip = mul(float4(mid_pos, 1.0), scene_lights.view_projection);
					if (mid_clip.w <= 1e-4) {
						hi = mid;
						continue;
					}
					float3 mid_ndc = mid_clip.xyz / mid_clip.w;
					float2 mid_uv = mid_ndc.xy * 0.5 + 0.5;
					int2 mid_tap = clamp(int2(mid_uv * float2(size)), int2(0, 0), size - 1);
					float mid_sz = scene_depth.Load(int3(mid_tap, 0));
					float mid_diff = ssr_view_depth(mid_ndc.z) - ssr_view_depth(mid_sz);
					if (mid_sz < 0.9999 && mid_diff > 0.0 && mid_diff < thickness) {
						hi = mid;
						best_uv = mid_uv;
						best_t = mid;
					} else {
						lo = mid;
					}
				}
				hit = true;
				hit_t = best_t;
				hit_uv = best_uv;
				break;
			}
		}
		prev_t = t;
		prev_step_size = step_size;
	}

	if (!hit) {
		return;
	}
	if (length((hit_uv - uv) * float2(size)) < 1.25 && hit_t < prev_step_size * 0.5) {
		return;
	}

	float2 edge_dist = min(hit_uv, 1.0 - hit_uv);
	float edge_fade = smoothstep(0.0, 0.08, min(edge_dist.x, edge_dist.y));
	float rough_fade = 1.0 - smoothstep(max_roughness * 0.55, max_roughness, roughness);
	float dist_fade = 1.0 - smoothstep(0.75, 1.0, saturate(hit_t / max_dist));
	float camera_fade = 1.0 - smoothstep(0.65, 0.95, saturate(dot(R, V)));
	float confidence = saturate(edge_fade * rough_fade * dist_fade * camera_fade * mask * scene_lights.ssr_strength);
	if (confidence <= 1e-4) {
		return;
	}

	uint hw, hh, mip_levels;
	hdr_texture.GetDimensions(0, hw, hh, mip_levels);
	float max_mip = float(max(mip_levels, 1u) - 1u);
	float mip_lod = clamp(roughness * roughness * max_mip * 1.15, 0.0, max_mip);
	bool premultiplied = (pc.flags & 1u) != 0u;
	float3 hit_radiance = sample_ssr_hdr(hit_uv, premultiplied, mip_lod);
	float3 f0 = saturate(f0_mask.rgb);
	float3 F = fresnel_schlick_roughness(f0, n_dot_v, roughness);
	float3 dome_spec = ssr_dome_radiance(R, roughness);
	ssr_add_img[half_px] = float4(hit_radiance * F * confidence, confidence);
	ssr_replace_img[half_px] = float4(dome_spec * F * confidence, 0.0);
}
