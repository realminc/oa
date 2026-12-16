// ScenePost fragment — HDR scene resolve into the display attachment.
//
// Samples the linear R16G16B16A16_SFLOAT scene image and applies the
// post chain: exposure, chromatic aberration, PBR-neutral tone mapping,
// vignette, and the sRGB display encode. The resolve pass always runs —
// scene pipelines render only into the HDR attachment — while the push
// flags gate the artistic stages so inspection modes resolve untouched.
//
// Set 0, binding 0: combined image sampler (linear, clamp-to-edge).
// Set 0, binding 1: scene depth, read with integer texel coordinates.
// Set 1: scene lighting uniform and directional shadow depth from the Surface pass.
// Push layout (128 bytes):
//   offset  0 : uint   flags — bit0 tonemap, bit1 vignette, bit2 chromatic, bit3 vignette background
//   offset  4 : float  exposure — pre-tonemap HDR multiplier
//   offset  8 : float  vignette — corner darkening strength (0..1)
//   offset 12 : float  chroma — radial channel offset in UV units
//   offsets 16–40: SSAO strength and nonzero projection coefficients
//   offset 44 : float  occlusion_radius — multiplier for the viewport-scaled base radius
//   offset 48 : row_major float4x4 inverse_view_projection — receiver ray reconstruction
//   offset 112: float4 ground — plane y, center x, center z, fade radius

#include "spatial_dither.slang"
#include "brdf.slang"
#include "lights.slang"
#include "key_shadow.slang"

struct ScenePostPush {
	uint  flags;
	float exposure;
	float vignette;
	float chroma;
	float occlusion;
	float projection_x;
	float projection_y;
	float projection_zz;
	float projection_tz;
	float projection_zw;
	float projection_tw;
	float occlusion_radius;
	row_major float4x4 inverse_view_projection;
	float4 ground;
};

[[vk::push_constant]] ScenePostPush pc;

[[vk::binding(0, 0)]] Sampler2D hdr_texture;
[[vk::binding(1, 0)]] Texture2D<float> scene_depth;
[[vk::binding(2, 0)]] Texture2D<float2> selection_mask;
[[vk::binding(3, 0)]] Texture2D<float4> gbuffer_normal_roughness;
[[vk::binding(4, 0)]] Texture2D<float4> gbuffer_f0;
[[vk::binding(5, 0)]] Texture2D<float> translucent_depth;
[[vk::binding(0, 1)]] ConstantBuffer<SceneLights> scene_lights;
[[vk::binding(1, 1)]] Sampler2D dome_texture;
[[vk::binding(2, 1)]] Texture2D<float> key_shadow_depth;

static const uint POST_TONEMAP  = 1;
static const uint POST_VIGNETTE = 1 << 1;
static const uint POST_CHROMA   = 1 << 2;
static const uint POST_VIGNETTE_BACKGROUND = 1 << 3;
static const uint POST_AMBIENT_OCCLUSION = 1 << 5;
static const uint POST_PREMULTIPLIED_SCENE = 1 << 6;
static const uint POST_CHROMA_COVERAGE = 1 << 7;
static const uint POST_GROUND_SHADOW = 1 << 8;
static const uint POST_BLOOM = 1 << 9;
static const uint POST_INDIRECT = 1 << 10;
static const uint POST_SELECTION_OUTLINE = 1 << 11;
static const uint POST_SSR = 1 << 12;
static const uint POST_DOF = 1 << 13;

float linear_to_srgb(float value) {
	return value <= 0.0031308 ? value * 12.92 : 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}

// Khronos PBR Neutral tone mapping, adapted from GLSL to Slang.
// SPDX-FileCopyrightText: 2024 The Khronos Group Inc.
// SPDX-License-Identifier: Apache-2.0
// https://github.com/KhronosGroup/ToneMapping/blob/main/PBR_Neutral/pbrNeutral.glsl
float3 pbr_neutral(float3 color) {
	const float compression_start = 0.76;
	const float desaturation = 0.15;
	float channel_min = min(color.r, min(color.g, color.b));
	float offset = channel_min < 0.08 ? channel_min * (1.0 - 6.25 * channel_min) : 0.04;
	color -= offset;
	float peak = max(color.r, max(color.g, color.b));
	if (peak < compression_start) {
		return color;
	}
	const float shoulder = 1.0 - compression_start;
	float mapped_peak = 1.0 - shoulder * shoulder / (peak + shoulder - compression_start);
	float gray_weight = 1.0 - rcp(1.0 + desaturation * (peak - mapped_peak));
	return lerp(color * (mapped_peak / peak), float3(mapped_peak), gray_weight);
}

float depth_at(int2 pixel, int2 size) {
	if (any(pixel < 0) || any(pixel >= size)) {
		return 1.0;
	}
	return scene_depth.Load(int3(pixel, 0));
}

// Visible-surface depth for Depth of Field: includes translucent/transmissive
// surfaces (e.g. clear plastic, glass, visors) so they focus at their own
// surface distance instead of inheriting the background depth behind them.
float dof_depth_at(int2 pixel, int2 size) {
	if (any(pixel < 0) || any(pixel >= size)) {
		return 1.0;
	}
	return min(scene_depth.Load(int3(pixel, 0)), translucent_depth.Load(int3(pixel, 0)));
}

float3 view_position(int2 pixel, int2 size, float depth) {
	float2 ndc = 2.0 * ((float2(pixel) + 0.5) / float2(size)) - 1.0;
	float z = fma(-depth, pc.projection_tw, pc.projection_tz)
		/ fma(depth, pc.projection_zw, -pc.projection_zz);
	float w = fma(z, pc.projection_zw, pc.projection_tw);
	return float3(ndc * w / float2(pc.projection_x, pc.projection_y), z);
}

// Choose the derivative on the same side of a depth edge as the center.
float3 depth_tangent(int2 pixel, int2 axis, int2 size, float3 center) {
	float near_depth = depth_at(pixel - axis, size);
	float far_depth = depth_at(pixel + axis, size);
	if (near_depth >= 1.0 && far_depth >= 1.0) {
		return float3(0.0);
	}
	float3 left = near_depth < 1.0 ? center - view_position(pixel - axis, size, near_depth) : float3(0.0);
	float3 right = far_depth < 1.0 ? view_position(pixel + axis, size, far_depth) - center : float3(0.0);
	return far_depth >= 1.0 || (near_depth < 1.0 && abs(left.z) < abs(right.z)) ? left : right;
}

float3 sample_hdr_radiance(int2 tap, int2 size, bool premultiplied, float mip_level) {
	float2 tap_uv = (float2(tap) + 0.5) / float2(size);
	float4 sample_val = hdr_texture.SampleLevel(tap_uv, mip_level);
	float3 rgb = max(sample_val.rgb, 0.0);
	if (premultiplied && sample_val.a > 1e-3) {
		rgb /= sample_val.a;
	}
	// Clamp extreme specular fireflies while keeping bright emissives vivid.
	float peak = max(rgb.r, max(rgb.g, rgb.b));
	if (peak > 8.0) {
		rgb *= 8.0 / peak;
	}
	return rgb * sample_val.a;
}

// Depth-only screen-space obscurance + optional 1-bounce screen-space indirect
// radiance (SSGI). Returns float4(bounce_rgb, obscurance).
float4 surface_lighting(
	int2 pixel, int2 size, float3 center, float3 normal, float radius_px, float radius,
	float pixel_height, int sample_count, int phase, bool premultiplied, bool do_gi, float max_mip
) {
	const float2 directions[12] = {
		float2(1.0, 0.0), float2(0.8660254, 0.5), float2(0.5, 0.8660254),
		float2(0.0, 1.0), float2(-0.5, 0.8660254), float2(-0.8660254, 0.5),
		float2(-1.0, 0.0), float2(-0.8660254, -0.5), float2(-0.5, -0.8660254),
		float2(0.0, -1.0), float2(0.5, -0.8660254), float2(0.8660254, -0.5),
	};
	float obscurance = 0.0;
	float3 bounce = float3(0.0);
	int stride = 12 / sample_count;
	float gi_mip = min(1.0, max_mip);
	for (int i = 0; i < sample_count; ++i) {
		// Two staggered rings. Neighbor estimates each use half the directions.
		float ring = (i & 1) == 0 ? 0.45 : 0.90;
		float2 dir = directions[(i * stride + phase) % 12];
		int2 tap = pixel + int2(round(radius_px * ring * dir));
		float tap_depth = depth_at(tap, size);
		if (tap_depth < 1.0) {
			float3 delta = view_position(tap, size, tap_depth) - center;
			float distance = length(delta);
			float horizon = dot(normal, delta) / max(distance, radius * 0.001);
			float falloff = 1.0 - smoothstep(0.25, 1.0, distance / radius);
			obscurance += saturate((horizon - 0.10) * 2.0) * falloff;
			if (do_gi && horizon > 0.05) {
				float gi_weight = saturate(horizon - 0.05) * falloff;
				if (gi_weight > 0.0) {
					bounce += sample_hdr_radiance(tap, size, premultiplied, gi_mip) * gi_weight;
				}
			}
		}
	}
	float inv_samples = 1.0 / float(sample_count);
	if (do_gi && sample_count == 12) {
		// Wide outer GI ring reaches beyond tight crevice AO to capture
		// cross-object emissive and diffuse color bleeding.
		float wide_px = clamp(float(size.y) / 14.0, 12.0, 96.0) * max(scene_lights.indirect_radius, 0.25);
		float wide_radius = wide_px * pixel_height * 2.5;
		float wide_mip = min(2.5, max_mip);
		float3 wide_bounce = float3(0.0);
		for (int i = 0; i < 8; ++i) {
			float ring = (i & 1) == 0 ? 0.55 : 1.0;
			float2 dir = directions[(i * 3 + 1) % 12];
			int2 tap = pixel + int2(round(wide_px * ring * dir));
			float tap_depth = depth_at(tap, size);
			if (tap_depth < 1.0) {
				float3 delta = view_position(tap, size, tap_depth) - center;
				float distance = length(delta);
				float horizon = dot(normal, delta) / max(distance, wide_radius * 0.001);
				if (horizon > 0.04) {
					float falloff = 1.0 - smoothstep(0.15, 1.0, distance / wide_radius);
					wide_bounce += sample_hdr_radiance(tap, size, premultiplied, wide_mip)
						* (saturate(horizon - 0.04) * falloff);
				}
			}
		}
		bounce = bounce * (1.25 * inv_samples) + wide_bounce * (1.35 / 8.0);
	} else {
		bounce *= 1.65 * inv_samples;
	}
	return float4(bounce, obscurance * (2.0 * inv_samples));
}

// Compute screen-space indirect bounce (rgb) and ambient visibility (a).
float4 screen_space_lighting(
	int2 pixel, int2 size, bool premultiplied, bool do_ao, bool do_gi, float max_mip
) {
	float depth = depth_at(pixel, size);
	if (depth >= 1.0) {
		return float4(0.0, 0.0, 0.0, 1.0);
	}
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
	// A derivative across layers outside the sampling radius cannot give
	// the local surface normal at a silhouette or subpixel feature.
	if (!(normal_len > 0.0) || max(abs(dx.z), abs(dy.z)) > radius) {
		return float4(0.0, 0.0, 0.0, 1.0);
	}
	normal *= (normal.z < 0.0 ? -1.0 : 1.0) / normal_len;
	float4 accum = surface_lighting(
		pixel, size, center, normal, radius_px, radius, pixel_height, 12, 0, premultiplied, do_gi, max_mip);
	float softness = scene_lights.ambient_occlusion_softness;
	if (softness > 0.0) {
		const int2 offsets[4] = {int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1)};
		int step = max(1, int(round(softness)));
		float weight_sum = 1.0;
		[unroll] for (int i = 0; i < 4; ++i) {
			int2 tap = pixel + offsets[i] * step;
			float tap_depth = depth_at(tap, size);
			if (tap_depth < 1.0) {
				float3 neighbor = view_position(tap, size, tap_depth);
				// Reject surfaces separated along the center normal, including
				// foreground silhouettes against another visible object.
				float separation = abs(dot(neighbor - center, normal));
				float weight = 0.5 * saturate(softness) * (1.0 - smoothstep(
					0.2 * pixel_height, pixel_height, separation));
				if (weight > 0.0 && abs(neighbor.z - center.z) <= radius) {
					float neighbor_radius = radius * abs(fma(neighbor.z, pc.projection_zw, pc.projection_tw)) / clip_w;
					accum += weight * surface_lighting(
						tap, size, neighbor, normal, radius_px, neighbor_radius, pixel_height,
						6, 3 * i, premultiplied, do_gi, max_mip);
					weight_sum += weight;
				}
			}
		}
		accum /= weight_sum;
	}
	float visibility = do_ao ? (1.0 - saturate(pc.occlusion * accum.a)) : 1.0;
	return float4(do_gi ? accum.rgb : float3(0.0), visibility);
}

float3 bloom_extract(float3 rgb, float threshold) {
	rgb = clamp(rgb, float3(0.0), float3(64.0));
	float brightness = max(rgb.r, max(rgb.g, rgb.b));
	float knee = max(threshold * 0.5, 0.05);
	float soft = clamp(brightness - threshold + knee, 0.0, 2.0 * knee);
	soft = (soft * soft) / max(4.0 * knee, 1e-5);
	float contrib = max(soft, brightness - threshold) / max(brightness, 1e-5);
	return rgb * max(contrib, 0.0);
}

// Multi-mip tent-filtered HDR bloom gather from mips 1..4 of the HDR chain.
float3 sample_bloom(float2 uv, int2 size, float max_mip) {
	float threshold = max(scene_lights.bloom_threshold, 0.0);
	const float mip_weights[4] = {0.35, 0.30, 0.22, 0.13};
	float3 total = float3(0.0);
	float weight_sum = 0.0;
	[unroll] for (int level = 1; level <= 4; ++level) {
		float mip = min(float(level), max_mip);
		float2 texel = (exp2(mip) * 1.25) / float2(size);
		float3 c = bloom_extract(hdr_texture.SampleLevel(uv, mip).rgb, threshold);
		float3 s0 = bloom_extract(hdr_texture.SampleLevel(uv + float2(-texel.x, -texel.y), mip).rgb, threshold);
		float3 s1 = bloom_extract(hdr_texture.SampleLevel(uv + float2( texel.x, -texel.y), mip).rgb, threshold);
		float3 s2 = bloom_extract(hdr_texture.SampleLevel(uv + float2(-texel.x,  texel.y), mip).rgb, threshold);
		float3 s3 = bloom_extract(hdr_texture.SampleLevel(uv + float2( texel.x,  texel.y), mip).rgb, threshold);
		float3 tap = c * 0.40 + (s0 + s1 + s2 + s3) * 0.15;
		float w = mip_weights[level - 1];
		total += tap * w;
		weight_sum += w;
	}
	return total / max(weight_sum, 1e-5);
}

float ssr_view_depth(float depth) {
	float z = fma(-depth, pc.projection_tw, pc.projection_tz)
		/ fma(depth, pc.projection_zw, -pc.projection_zz);
	return abs(z);
}

float3 ssr_dome_radiance(float3 direction, float roughness) {
	if (scene_lights.ambient_scale <= 0.0) {
		return float3(0.0);
	}
	if (scene_lights.use_ibl != 0) {
		const float inv_pi = 0.31830988618;
		float u = atan2(direction.z, direction.x) * (0.5 * inv_pi) + 0.5;
		float v = acos(clamp(direction.y, -1.0, 1.0)) * inv_pi;
		uint dw, dh;
		dome_texture.GetDimensions(dw, dh);
		float half_texel = 0.5 / float(max(dh, 1u));
		return dome_texture.SampleLevel(float2(u, clamp(v, half_texel, 1.0 - half_texel)), 0.0).rgb
			* scene_lights.ambient_scale;
	}
	float3 ground = float3(0.30, 0.23, 0.18);
	float3 sky = float3(0.76, 0.87, 1.0);
	float sky_weight = lerp(smoothstep(-0.2, 0.35, direction.y), 0.5, roughness);
	return lerp(ground, sky, sky_weight) * scene_lights.ambient_scale;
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

// Screen-Space Specular Reflections (SSR): marches reflected rays against the
// single-sample depth buffer using shaded G-buffer normals, roughness, and F0.
// Outputs additive reflection radiance and estimated replaced IBL specular.
void evaluate_ssr(
	int2 pixel,
	int2 size,
	float2 uv,
	bool premultiplied,
	float max_mip,
	out float3 ssr_add,
	out float3 ssr_replace
) {
	ssr_add = float3(0.0);
	ssr_replace = float3(0.0);
	float depth = depth_at(pixel, size);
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

	// Per-pixel interleaved gradient noise jitter removes ray-march banding.
	float ign = frac(52.9829189 * frac(dot(float2(pixel), float2(0.06711056, 0.00583715))));
	float jitter = 0.35 + 0.65 * ign;

	float cam_dist = length(scene_lights.camera_position - world_pos);
	float max_dist = max(scene_lights.ssr_params.y, 0.5);
	float thickness_scale = max(scene_lights.ssr_params.z, 0.25);
	float start_bias = max(max_dist * 0.004, cam_dist * 0.004);
	float3 ray_origin = world_pos + N * start_bias;

	const int STEPS = 28;
	float prev_t = 0.0;
	bool hit = false;
	float hit_t = 0.0;
	float2 hit_uv = uv;
	float prev_step_size = max_dist / float(STEPS);

	for (int i = 1; i <= STEPS; ++i) {
		float frac_t = (float(i) - 1.0 + jitter) / float(STEPS);
		// Quadratic spacing concentrates precision near contact points.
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
		int2 tap = clamp(int2(sample_uv * float2(size)), int2(0, 0), size - 1);
		float scene_z = scene_depth.Load(int3(tap, 0));
		if (scene_z < 0.9999) {
			float ray_d = ssr_view_depth(ndc.z);
			float scene_d = ssr_view_depth(scene_z);
			float diff = ray_d - scene_d;
			float thickness = max(step_size * 1.65, max_dist * 0.025) * thickness_scale;
			if (diff > 0.0 && diff < thickness) {
				// 4-step binary refinement between prev_t and t.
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
	// Reject self-hits on the starting pixel.
	if (length((hit_uv - uv) * float2(size)) < 1.25 && hit_t < prev_step_size * 0.5) {
		return;
	}

	// Smooth confidence fade at screen borders, max roughness, distance, and
	// rays pointing directly back toward the camera.
	float2 edge_dist = min(hit_uv, 1.0 - hit_uv);
	float edge_fade = smoothstep(0.0, 0.08, min(edge_dist.x, edge_dist.y));
	float rough_fade = 1.0 - smoothstep(max_roughness * 0.55, max_roughness, roughness);
	float dist_fade = 1.0 - smoothstep(0.75, 1.0, saturate(hit_t / max_dist));
	float camera_fade = 1.0 - smoothstep(0.65, 0.95, saturate(dot(R, V)));
	float confidence = saturate(edge_fade * rough_fade * dist_fade * camera_fade * mask * scene_lights.ssr_strength);
	if (confidence <= 1e-4) {
		return;
	}

	float mip_lod = clamp(roughness * roughness * max_mip * 1.15, 0.0, max_mip);
	float3 hit_radiance = sample_ssr_hdr(hit_uv, premultiplied, mip_lod);
	float3 f0 = saturate(f0_mask.rgb);
	float3 F = f0 + (max(float3(1.0 - roughness), f0) - f0) * pow(1.0 - n_dot_v, 5.0);
	float3 dome_spec = ssr_dome_radiance(R, roughness);
	ssr_add = hit_radiance * F * confidence;
	ssr_replace = dome_spec * F * confidence;
}

float ground_shadow(float2 uv) {
	float2 ndc = uv * 2.0 - 1.0;
	float4 near_point = mul(float4(ndc, 0.0, 1.0), pc.inverse_view_projection);
	float4 mid_point = mul(float4(ndc, 0.5, 1.0), pc.inverse_view_projection);
	float3 start = near_point.xyz / near_point.w;
	float3 ray = mid_point.xyz / mid_point.w - start;
	if (ray.y >= 0.0 || start.y <= pc.ground.x) {
		return 0.0;
	}
	float3 hit = start + ray * ((pc.ground.x - start.y) / ray.y);
	float distance = length(hit.xz - pc.ground.yz) / pc.ground.w;
	if (!(distance < 1.0)) {
		return 0.0;
	}
	float facing = saturate(normalize(scene_lights.directional[0].direction).y);
	float3 projected = mul(float4(hit, 1.0), scene_lights.key_view_projection).xyz;
	float blocked = 1.0 - sample_key_visibility(
		key_shadow_depth, projected, facing, true, scene_lights.ground_shadow_softness);
	float strength = 0.65 * saturate(scene_lights.directional[0].intensity / 2.8);
	return blocked * strength * smoothstep(0.05, 0.2, facing) * (1.0 - smoothstep(0.7, 1.0, distance));
}

float dof_signed_coc(float depth) {
	float coc_scale = scene_lights.dof_params.y;
	float max_blur = scene_lights.dof_params.z;
	if (depth >= 1.0) {
		return clamp(coc_scale, 0.0, max_blur);
	}
	float z = fma(-depth, pc.projection_tw, pc.projection_tz)
		/ fma(depth, pc.projection_zw, -pc.projection_zz);
	float dist = max(-z, 1e-4);
	float focus = scene_lights.dof_params.x;
	return clamp(coc_scale * (1.0 - focus / dist), -max_blur, max_blur);
}

// Regular N-gon inscribed aperture warp (blades < 3 => smooth circle).
float dof_aperture_shape(float angle, float blades) {
	if (blades < 3.0) {
		return 1.0;
	}
	float sector = 6.2831853 / blades;
	float half_sector = 0.5 * sector;
	float wrapped = angle - floor(angle / sector) * sector - half_sector;
	return cos(half_sector) / max(cos(wrapped), 0.25);
}

// Single-pass Vogel-disk bokeh gather in linear HDR at an arbitrary UV/pixel.
// Returns float4(unpremultiplied_linear_rgb, coverage_alpha).
float4 evaluate_dof_at(
	float2 sample_uv, int2 size, bool premultiplied, out float out_blur_radius
) {
	float2 clamped_uv = clamp(sample_uv, float2(0.0), float2(1.0));
	int2 pixel = clamp(int2(floor(clamped_uv * float2(size))), int2(0, 0), size - 1);
	float4 center_sample = hdr_texture.SampleLevel(clamped_uv, 0.0);
	float3 center_premult = premultiplied
		? max(center_sample.rgb, 0.0)
		: max(center_sample.rgb, 0.0) * center_sample.a;
	float3 center_linear = (premultiplied && center_sample.a > 1e-4)
		? (center_premult / center_sample.a)
		: max(center_sample.rgb, 0.0);
	float center_depth = dof_depth_at(pixel, size);
	float center_coc = dof_signed_coc(center_depth);
	float max_blur = scene_lights.dof_params.z;

	// Probe neighborhood for blurred near-field foreground edges that may
	// bleed over an in-focus midground or background pixel.
	float min_near_coc = center_coc;
	if (max_blur >= 1.0) {
		const float2 probe_dirs[8] = {
			float2(1.0, 0.0), float2(-1.0, 0.0), float2(0.0, 1.0), float2(0.0, -1.0),
			float2(0.7071, 0.7071), float2(-0.7071, 0.7071),
			float2(0.7071, -0.7071), float2(-0.7071, -0.7071),
		};
		float probe_r = max_blur * 0.65;
		[unroll] for (int p = 0; p < 8; ++p) {
			int2 tap_px = clamp(pixel + int2(round(probe_dirs[p] * probe_r)), int2(0, 0), size - 1);
			min_near_coc = min(min_near_coc, dof_signed_coc(dof_depth_at(tap_px, size)));
		}
	}

	float abs_center = abs(center_coc);
	float max_near_r = max(-min_near_coc, 0.0);
	float search_r = max(abs_center, max_near_r);
	out_blur_radius = search_r;
	if (search_r < 0.5) {
		return float4(center_linear, center_sample.a);
	}

	float blades = scene_lights.dof_params.w;
	float base_angle = (spatial_dither(uint2(pixel)) + 0.5) * 6.2831853;
	float4 bg_accum = float4(center_premult, center_sample.a);
	float bg_w = 1.0;
	float4 fg_accum = float4(0.0);
	float fg_w = 0.0;
	if (center_coc < -0.5) {
		fg_accum = float4(center_premult, center_sample.a);
		fg_w = 1.0;
	}

	const int DOF_TAPS = 32;
	float2 inv_size = 1.0 / float2(size);
	for (int i = 0; i < DOF_TAPS; ++i) {
		float frac = sqrt((float(i) + 0.5) / float(DOF_TAPS));
		float angle = base_angle + float(i) * 2.39996323;
		float poly = dof_aperture_shape(angle, blades);
		float2 offset_px = float2(cos(angle), sin(angle)) * (frac * search_r * poly);
		float r_px = length(offset_px);
		int2 tap_px = clamp(pixel + int2(round(offset_px)), int2(0, 0), size - 1);
		float2 tap_uv = (float2(tap_px) + 0.5) * inv_size;
		float tap_depth = dof_depth_at(tap_px, size);
		float tap_coc = dof_signed_coc(tap_depth);
		float abs_tap = abs(tap_coc);
		float4 tap_hdr = hdr_texture.SampleLevel(tap_uv, 0.0);
		float3 tap_premult = premultiplied
			? max(tap_hdr.rgb, 0.0)
			: max(tap_hdr.rgb, 0.0) * tap_hdr.a;

		// Near-field foreground scatter over center.
		if (tap_coc < -0.25 && tap_depth <= center_depth + 1e-4) {
			float nw = smoothstep(r_px - 0.75, r_px + 0.75, abs_tap);
			fg_accum += float4(tap_premult, tap_hdr.a) * nw;
			fg_w += nw;
		}
		// Far / same-plane background gather (sharp foreground taps have abs_tap ~ 0 so bw == 0).
		if (center_depth >= 1.0 || tap_coc >= center_coc - 0.5) {
			float eff_r = center_depth >= 1.0 ? abs_tap : min(abs_tap, abs_center);
			float bw = smoothstep(r_px - 0.75, r_px + 0.75, eff_r);
			bg_accum += float4(tap_premult, tap_hdr.a) * bw;
			bg_w += bw;
		}
	}

	float4 bg_pm = bg_accum / max(bg_w, 1e-5);
	float4 fg_pm = fg_w > 1e-4 ? (fg_accum / fg_w) : float4(0.0);
	float fg_blend = center_coc < -0.5 ? 1.0 : saturate(fg_w / 10.0);
	float4 result_pm = lerp(bg_pm, fg_pm, fg_blend);
	float out_a = saturate(result_pm.a);
	float3 out_rgb = out_a > 1e-4 ? (result_pm.rgb / out_a) : float3(0.0);
	return float4(out_rgb, out_a);
}

[shader("fragment")]
float4 main(float4 sv_position : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
	// Alpha carries scene coverage (0 = background). Always sample mip 0
	// explicitly so trilinear LOD derivatives never blur the base image.
	float4 center = hdr_texture.SampleLevel(uv, 0.0);
	uint width, height, mip_levels;
	hdr_texture.GetDimensions(0, width, height, mip_levels);
	int2 size = int2(width, height);
	float max_mip = float(max(mip_levels, 1u) - 1u);
	bool premultiplied = (pc.flags & POST_PREMULTIPLIED_SCENE) != 0;
	bool shift_coverage = (pc.flags & POST_CHROMA_COVERAGE) != 0;
	float2 from_center = uv - 0.5;
	float distance = length(from_center) * 1.4142136;
	bool do_chroma = (pc.flags & POST_CHROMA) != 0 && pc.chroma > 0.0;
	float edge_weight = do_chroma ? smoothstep(0.20, 0.90, distance) : 0.0;
	float2 radial = from_center * (pc.chroma * edge_weight);
	float3 linear = center.rgb;
	float center_alpha = center.a;
	float3 coverage = float3(premultiplied || shift_coverage ? center.a : 1.0);
	float dof_blur_px = 0.0;
	if ((pc.flags & POST_DOF) != 0 && scene_lights.dof_params.z > 0.0) {
		float4 dof_g = evaluate_dof_at(uv, size, premultiplied, dof_blur_px);
		linear = dof_g.rgb;
		center_alpha = dof_g.a;
		coverage = float3(premultiplied || shift_coverage || dof_blur_px >= 0.5 ? center_alpha : 1.0);
		if (do_chroma && edge_weight > 0.0) {
			float blur_r = 0.0;
			float blur_b = 0.0;
			float4 dof_r = evaluate_dof_at(uv + radial, size, premultiplied, blur_r);
			float4 dof_b = evaluate_dof_at(uv - radial, size, premultiplied, blur_b);
			linear.r = dof_r.r;
			linear.b = dof_b.b;
			if (shift_coverage) {
				coverage.rb = float2(dof_r.a, dof_b.a);
			}
		}
	} else {
		if (premultiplied && center.a > 0.0) {
			linear /= center.a;
		}
		if (do_chroma && edge_weight > 0.0) {
			float4 red = hdr_texture.SampleLevel(uv + radial, 0.0);
			float4 blue = hdr_texture.SampleLevel(uv - radial, 0.0);
			if (shift_coverage) {
				// A transparent HDR clear lets each shifted channel carry its own
				// antialiased coverage, including outside the center silhouette.
				coverage.rb = float2(red.a, blue.a);
				linear.r = red.a > 0.0 ? red.r / red.a : 0.0;
				linear.b = blue.a > 0.0 ? blue.b / blue.a : 0.0;
			} else if (!premultiplied || center.a > 0.0) {
				linear.r = premultiplied ? red.r / max(red.a, center.a) : red.r;
				linear.b = premultiplied ? blue.b / max(blue.a, center.a) : blue.b;
			}
		}
	}
	float sharp_weight = 1.0 - saturate((dof_blur_px - 0.5) / 4.0);
	bool do_ao = (pc.flags & POST_AMBIENT_OCCLUSION) != 0;
	bool do_gi = (pc.flags & POST_INDIRECT) != 0 && scene_lights.indirect_strength > 0.0;
	if ((do_ao || do_gi) && center.a > 0.0 && sharp_weight > 0.0) {
		float4 ss = screen_space_lighting(
			int2(sv_position.xy), size, premultiplied, do_ao, do_gi, max_mip);
		if (do_ao) {
			linear *= lerp(1.0, ss.a, sharp_weight);
		}
		if (do_gi) {
			float peak = max(linear.r, max(linear.g, linear.b));
			float3 receiver = clamp(linear / max(peak, 0.15), float3(0.35), float3(1.0));
			linear += ss.rgb * receiver * (scene_lights.indirect_strength * 0.65 * sharp_weight);
		}
	}
	if ((pc.flags & POST_SSR) != 0 && scene_lights.ssr_strength > 0.0 && center.a > 0.0 && sharp_weight > 0.0) {
		float3 ssr_add;
		float3 ssr_replace;
		evaluate_ssr(int2(sv_position.xy), size, uv, premultiplied, max_mip, ssr_add, ssr_replace);
		linear = max(linear - min(linear, ssr_replace * sharp_weight), 0.0) + ssr_add * sharp_weight;
	}
	float3 bloom_halo = float3(0.0);
	if ((pc.flags & POST_BLOOM) != 0 && scene_lights.bloom_strength > 0.0) {
		float3 bloom_hdr = sample_bloom(uv, size, max_mip) * scene_lights.bloom_strength;
		linear += bloom_hdr;
		bloom_halo = bloom_hdr;
	}
	linear = max(linear * pc.exposure, 0.0);
	float3 rgb = saturate(linear);
	if ((pc.flags & POST_TONEMAP) != 0) {
		rgb = lerp(rgb, saturate(pbr_neutral(linear)), scene_lights.tone_mapping_strength);
	}
	float shade = 0.0;
	if ((pc.flags & POST_VIGNETTE) != 0 && pc.vignette > 0.0) {
		shade = saturate(pc.vignette) * smoothstep(0.30, 0.95, distance);
	}
	rgb = float3(linear_to_srgb(rgb.r), linear_to_srgb(rgb.g), linear_to_srgb(rgb.b));
	// Add black coverage over the Viewer canvas underneath the resolved frame.
	// The ground grid is composited over this result in the next pass.
	float alpha = shift_coverage ? max(coverage.r, max(coverage.g, coverage.b)) : center_alpha;
	rgb *= (1.0 - shade) * coverage;
	if (any(bloom_halo > 0.0)) {
		float3 halo_linear = max(bloom_halo * pc.exposure, 0.0);
		float3 halo_rgb = saturate(halo_linear);
		if ((pc.flags & POST_TONEMAP) != 0) {
			halo_rgb = lerp(halo_rgb, saturate(pbr_neutral(halo_linear)), scene_lights.tone_mapping_strength);
		}
		halo_rgb = float3(linear_to_srgb(halo_rgb.r), linear_to_srgb(halo_rgb.g), linear_to_srgb(halo_rgb.b));
		halo_rgb *= (1.0 - shade);
		float halo_peak = max(halo_rgb.r, max(halo_rgb.g, halo_rgb.b));
		float3 uncovered = max(1.0 - coverage, 0.0);
		rgb = saturate(rgb + halo_rgb * uncovered);
		alpha = max(alpha, saturate(halo_peak * (1.0 - center_alpha)));
	}
	if (shade > 0.0) {
		// Dither at the display quantizer, leaving the unshaded center exact.
		uint2 pixel = uint2(sv_position.xy);
		float noise = spatial_dither(pixel);
		rgb = saturate(rgb + noise * min(shade, 1.0 / 255.0) * center_alpha);
		if ((pc.flags & POST_VIGNETTE_BACKGROUND) != 0) {
			// The dark canvas is composited later. A wider alpha dither yields
			// a sub-code-value change in its displayed RGB. Offset the hash
			// coordinates to decorrelate it from the canvas gradient dither.
			float coverage_noise = spatial_dither(pixel + uint2(37, 17));
			float coverage = saturate(shade + coverage_noise * min(shade, 10.0 / 255.0));
			alpha += (1.0 - alpha) * coverage;
		}
	}
	if ((pc.flags & POST_GROUND_SHADOW) != 0 && alpha < 1.0) {
		// Composite a black receiver behind the resolved mesh and over the
		// canvas. Existing mesh RGB and coverage occlude the shadow.
		alpha += (1.0 - alpha) * ground_shadow(uv);
	}
	if ((pc.flags & POST_SELECTION_OUTLINE) != 0) {
		int2 pixel = int2(sv_position.xy);
		float2 c = selection_mask.Load(int3(pixel, 0));
		const int2 inner[8] = {
			int2(-1,  0), int2( 1,  0), int2( 0, -1), int2( 0,  1),
			int2(-1, -1), int2( 1, -1), int2(-1,  1), int2( 1,  1),
		};
		const int2 outer[4] = {
			int2(-2,  0), int2( 2,  0), int2( 0, -2), int2( 0,  2),
		};
		float max_sel_in = 0.0;
		float max_hov_in = 0.0;
		[unroll] for (int i = 0; i < 8; ++i) {
			int2 tap = clamp(pixel + inner[i], int2(0, 0), size - 1);
			float2 s = selection_mask.Load(int3(tap, 0));
			max_sel_in = max(max_sel_in, s.r);
			max_hov_in = max(max_hov_in, s.g);
		}
		float max_sel_out = 0.0;
		float max_hov_out = 0.0;
		[unroll] for (int i = 0; i < 4; ++i) {
			int2 tap = clamp(pixel + outer[i], int2(0, 0), size - 1);
			float2 s = selection_mask.Load(int3(tap, 0));
			max_sel_out = max(max_sel_out, s.r);
			max_hov_out = max(max_hov_out, s.g);
		}
		// Subtle cool pre-highlight sheen on hovered surface interior.
		if (c.g > 0.5) {
			float3 hov_tint = float3(0.32, 0.68, 1.0);
			rgb = lerp(rgb, hov_tint * max(alpha, 0.85), 0.14);
		}
		// Exterior hover outline (sky blue #52A8FF).
		if (c.g < 0.5) {
			float hov_w = max_hov_in > 0.5 ? 0.90 : (max_hov_out > 0.5 ? 0.48 : 0.0);
			if (hov_w > 0.0) {
				float3 hov_col = float3(0.322, 0.659, 1.0);
				rgb = rgb * (1.0 - hov_w) + hov_col * hov_w;
				alpha = alpha + (1.0 - alpha) * hov_w;
			}
		}
		// Exterior selection outline (primary warm amber #FFB444, secondary #E87D20),
		// plus clean primary border where primary overlaps a secondary selected mesh.
		bool is_outer_sel = (c.r < 0.25) && (max_sel_in > 0.25 || max_sel_out > 0.25);
		bool is_primary_over_secondary = (c.r > 0.25 && c.r < 0.75) && (max_sel_in > 0.75 || max_sel_out > 0.75);
		if (is_outer_sel || is_primary_over_secondary) {
			float peak_sel = max(max_sel_in, max_sel_out);
			float sel_w = is_outer_sel
				? (max_sel_in > 0.25 ? 1.0 : 0.58)
				: (max_sel_in > 0.75 ? 0.95 : 0.52);
			float3 sel_col = peak_sel > 0.75
				? float3(1.0, 0.706, 0.267)
				: float3(0.910, 0.490, 0.125);
			rgb = rgb * (1.0 - sel_w) + sel_col * sel_w;
			alpha = alpha + (1.0 - alpha) * sel_w;
		}
	}
	return float4(rgb, alpha);
}
