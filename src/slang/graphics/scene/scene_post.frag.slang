// ScenePost fragment — slim HDR scene resolve into the display attachment.
//
// Heavy screen-space post stages (Karis bloom pyramid, half-res SSAO/SSGI +
// separable bilateral blur, half-res Hi-Z SSR, half-res tile-culled DoF, and
// 1-thread sun-flare occlusion) run as dedicated compute passes before this
// resolve. This fragment shader composites those precomputed buffers with
// exposure, chromatic aberration, dome sky, tone mapping, vignette, ground
// shadow, selection outline, and the depth-tested ground grid in one pass.

#include "../common/spatial_dither.slang"
#include "../common/brdf.slang"
#include "../common/lights.slang"
#include "../common/key_shadow.slang"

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
[[vk::binding(6, 0)]] StructuredBuffer<float4> exposure_state;
[[vk::binding(7, 0)]] Sampler2D bloom_texture;
[[vk::binding(8, 0)]] Sampler2D ss_lighting_texture;
[[vk::binding(9, 0)]] Sampler2D ssr_add_texture;
[[vk::binding(10, 0)]] Sampler2D ssr_replace_texture;
[[vk::binding(11, 0)]] Sampler2D dof_result_texture;
[[vk::binding(12, 0)]] Sampler2D dof_coc_texture;
[[vk::binding(0, 1)]] ConstantBuffer<SceneLights> scene_lights;
[[vk::binding(1, 1)]] Sampler2D dome_texture;
[[vk::binding(2, 1)]] Sampler2DShadow key_shadow_depth;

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
static const uint POST_DOME_BACKGROUND = 1 << 14;
static const uint POST_GPU_EXPOSURE = 1 << 15;
static const uint POST_TONEMAP_MODE_SHIFT = 16;
static const uint POST_TONEMAP_MODE_MASK = 3;
static const uint POST_SUN_OCC_BUFFER = 1 << 18;
static const uint POST_MERGED_GRID = 1 << 19;

uint post_flags() {
#ifdef OA_SPECIALIZED_POST_FLAGS
	return OA_SPECIALIZED_POST_FLAGS;
#else
	return pc.flags;
#endif
}

float active_exposure() {
	if ((post_flags() & POST_GPU_EXPOSURE) != 0) {
		float gpu_exp = exposure_state[0].x;
		if (isfinite(gpu_exp) && gpu_exp > 0.0) {
			return clamp(gpu_exp, 1e-7, 1e7);
		}
	}
	return pc.exposure;
}

// Vectorized branchless linear-to-sRGB OETF (matching UE GammaCorrectionCommon.ush).
float3 linear_to_srgb3(float3 v) {
	float3 hi = exp2(log2(max(v, float3(0.0031308))) * (1.0 / 2.4)) * 1.055 - 0.055;
	return min(v * 12.92, hi);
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

// ACES filmic approximation — Stephen Hill's RRT+ODT fit on linear sRGB in/out.
// https://github.com/TheRealMJP/BakingLab/blob/master/BakingLab/ACES.hlsl
static const float3x3 ACES_INPUT = {
	0.59719, 0.35458, 0.04823,
	0.07600, 0.90834, 0.01566,
	0.02840, 0.13383, 0.83777,
};
static const float3x3 ACES_OUTPUT = {
	1.60475, -0.53108, -0.07367,
	-0.10208, 1.10813, -0.00605,
	-0.00327, -0.07276, 1.07602,
};
float3 rrt_odt_fit(float3 v) {
	float3 a = v * (v + 0.0245786) - 0.000090537;
	float3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
	return a / b;
}
float3 aces_filmic(float3 color) {
	color = mul(ACES_INPUT, color);
	color = rrt_odt_fit(color);
	return mul(ACES_OUTPUT, color);
}

float3 tone_map_operator(float3 linear) {
	uint mode = (post_flags() >> POST_TONEMAP_MODE_SHIFT) & POST_TONEMAP_MODE_MASK;
	if (mode == 1) {
		return saturate(aces_filmic(linear));
	}
	if (mode == 2) {
		return saturate(pbr_neutral(linear));
	}
	return saturate(linear);
}

float linear_view_z(float depth) {
	return abs(fma(-depth, pc.projection_tw, pc.projection_tz)
		/ fma(depth, pc.projection_zw, -pc.projection_zz));
}

float dof_depth_at(int2 pixel, int2 size) {
	int2 p = clamp(pixel, int2(0, 0), size - 1);
	return max(scene_depth.Load(int3(p, 0)), translucent_depth.Load(int3(p, 0)));
}

float dof_signed_coc(float depth) {
	float coc_scale = scene_lights.dof_params.y;
	float max_blur = scene_lights.dof_params.z;
	if (depth <= 0.0) {
		return clamp(coc_scale, 0.0, max_blur);
	}
	float z = fma(-depth, pc.projection_tw, pc.projection_tz)
		/ fma(depth, pc.projection_zw, -pc.projection_zz);
	float dist = max(-z, 1e-4);
	float focus = scene_lights.dof_params.x;
	return clamp(coc_scale * (1.0 - focus / dist), -max_blur, max_blur);
}

// Shared 2x2 half-res depth-aware bilateral quad computed ONCE per pixel and
// reused by both `upsample_ss_lighting` and `resolve_ssr` (eliminating 4
// duplicate full-res `scene_depth` loads, linearizations, and `exp()` calls
// when AO/GI and SSR are active together).
struct BilateralQuad {
	float center_d;
	float w_depth[4];
	int2 full_coord[4];
	float2 half_uv[4];
	bool valid[4];
};

BilateralQuad build_bilateral_quad(int2 pixel, int2 size) {
	BilateralQuad q;
	q.center_d = scene_depth.Load(int3(pixel, 0));
	[unroll] for (int i = 0; i < 4; ++i) {
		q.w_depth[i] = 0.0;
		q.full_coord[i] = int2(0, 0);
		q.half_uv[i] = float2(0.0, 0.0);
		q.valid[i] = false;
	}
	if (q.center_d <= 0.0) {
		return q;
	}
	float center_z = linear_view_z(q.center_d);
	float depth_sigma = max(center_z * 0.04, 0.02);
	float inv_2sigma2_log2e = -0.72134752 / (depth_sigma * depth_sigma);
	int2 half_size = max((size + 1) / 2, int2(1, 1));
	float2 inv_half = rcp(float2(half_size));
	float2 half_coord = (float2(pixel) + 0.5) * 0.5 - 0.5;
	int2 base = int2(floor(half_coord));
	float2 frac_uv = saturate(half_coord - float2(base));

	const int2 offs[4] = { int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1) };
	const float bw[4] = {
		(1.0 - frac_uv.x) * (1.0 - frac_uv.y),
		frac_uv.x * (1.0 - frac_uv.y),
		(1.0 - frac_uv.x) * frac_uv.y,
		frac_uv.x * frac_uv.y,
	};

	[unroll] for (int i = 0; i < 4; ++i) {
		int2 h = clamp(base + offs[i], int2(0, 0), half_size - 1);
		int2 f = min(h * 2, size - 1);
		float d = scene_depth.Load(int3(f, 0));
		q.full_coord[i] = f;
		q.half_uv[i] = (float2(h) + 0.5) * inv_half;
		if (d > 0.0) {
			float dz = linear_view_z(d) - center_z;
			q.w_depth[i] = bw[i] * exp2(dz * dz * inv_2sigma2_log2e);
			q.valid[i] = true;
		}
	}
	return q;
}

// 4-tap depth-aware bilateral upsample from half-res SSAO/SSGI buffer.
float4 upsample_ss_lighting(BilateralQuad q, float2 uv) {
	if (q.center_d <= 0.0) {
		return float4(0.0, 0.0, 0.0, 1.0);
	}
	float4 sum = float4(0.0);
	float w_sum = 0.0;
	[unroll] for (int i = 0; i < 4; ++i) {
		if (q.valid[i]) {
			sum += ss_lighting_texture.SampleLevel(q.half_uv[i], 0.0) * q.w_depth[i];
			w_sum += q.w_depth[i];
		}
	}
	float4 accum = w_sum > 1e-5 ? (sum / w_sum) : ss_lighting_texture.SampleLevel(uv, 0.0);
	float visibility = 1.0 - saturate(pc.occlusion * accum.a);
	return float4(accum.rgb, visibility);
}

// 4-tap depth- and normal-aware bilateral upsample from the half-res SSR buffer.
void resolve_ssr(
	BilateralQuad q,
	int2 pixel,
	float2 uv,
	float exp_gain,
	out float3 out_add,
	out float3 out_replace
) {
	out_add = float3(0.0);
	out_replace = float3(0.0);
	if (q.center_d <= 0.0) {
		return;
	}
	float4 center_nr = gbuffer_normal_roughness.Load(int3(pixel, 0));
	float n_len_sq = dot(center_nr.xyz, center_nr.xyz);
	if (!(n_len_sq > 1e-6)) {
		return;
	}
	float3 center_n = center_nr.xyz * rsqrt(n_len_sq);

	float3 sum_add = float3(0.0);
	float3 sum_replace = float3(0.0);
	float sum_w = 0.0;

	[unroll] for (int i = 0; i < 4; ++i) {
		if (!q.valid[i]) {
			continue;
		}
		float4 tap_nr = gbuffer_normal_roughness.Load(int3(q.full_coord[i], 0));
		float tn_len_sq = dot(tap_nr.xyz, tap_nr.xyz);
		if (!(tn_len_sq > 1e-6)) {
			continue;
		}
		float3 tap_n = tap_nr.xyz * rsqrt(tn_len_sq);
		float ndot = saturate(dot(center_n, tap_n));
		float n2 = ndot * ndot;
		float n4 = n2 * n2;
		float n8 = n4 * n4;
		float w_normal = n8 * n8; // exact pow(ndot, 16) without transcendental log/exp
		float3 tap_add = ssr_add_texture.SampleLevel(q.half_uv[i], 0.0).rgb;
		float3 tap_rep = ssr_replace_texture.SampleLevel(q.half_uv[i], 0.0).rgb;
		float luma = dot(max(tap_add, 0.0) * exp_gain, float3(0.2126, 0.7152, 0.0722));
		float w_karis = rcp(1.0 + max(luma, 0.0) * 0.25);
		float w = q.w_depth[i] * w_normal * w_karis;
		sum_add += tap_add * w;
		sum_replace += tap_rep * w;
		sum_w += w;
	}
	if (sum_w > 1e-5) {
		out_add = sum_add / sum_w;
		out_replace = sum_replace / sum_w;
	} else {
		out_add = ssr_add_texture.SampleLevel(uv, 0.0).rgb;
		out_replace = ssr_replace_texture.SampleLevel(uv, 0.0).rgb;
	}
}

// Shared equirect lookup honoring the dome's yaw rotation and blur prefilter.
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

float flare_ghost(float2 offset, float radius) {
	return 1.0 - smoothstep(radius * 0.45, radius, length(offset));
}

float3 physical_sun_flare(float2 uv, int2 size) {
	float4 sun = scene_lights.sun_flare;
	float2 edge = min(sun.xy, 1.0 - sun.xy);
	float fade = smoothstep(0.0, 0.075, min(edge.x, edge.y));
	float2 aspect = float2(float(size.x) / float(size.y), 1.0);
	float vis;
	if ((post_flags() & POST_SUN_OCC_BUFFER) != 0) {
		vis = saturate(exposure_state[1].x);
	} else {
		float2 tap = max(sun.z * 0.75, 1.0 / float(size.y)) / aspect;
		float covered = hdr_texture.SampleLevel(sun.xy, 0.0).a;
		covered += hdr_texture.SampleLevel(sun.xy + float2(tap.x, 0.0), 0.0).a;
		covered += hdr_texture.SampleLevel(sun.xy - float2(tap.x, 0.0), 0.0).a;
		covered += hdr_texture.SampleLevel(sun.xy + float2(0.0, tap.y), 0.0).a;
		covered += hdr_texture.SampleLevel(sun.xy - float2(0.0, tap.y), 0.0).a;
		vis = saturate(1.0 - covered * 0.2);
	}
	float strength = sun.w * fade * vis;
	if (strength <= 0.0) {
		return float3(0.0);
	}
	float2 from_sun = (uv - sun.xy) * aspect;
	float distance_sq = dot(from_sun, from_sun);
	float core_radius = max(0.018, sun.z * 2.5);
	float halo = 0.38 * exp2(-distance_sq / (core_radius * core_radius))
		+ 0.13 * exp2(-distance_sq / (0.10 * 0.10));
	float streak = 0.11 * exp2(-abs(from_sun.x) * 8.0 - abs(from_sun.y) * 360.0);
	float3 flare = halo * float3(1.0, 0.78, 0.47) + streak * float3(1.0, 0.69, 0.42);
	float2 axis = (sun.xy - 0.5) * aspect;
	float2 centered = (uv - 0.5) * aspect;
	flare += float3(0.025, 0.075, 0.095) * flare_ghost(centered + axis * 0.38, 0.026);
	flare += float3(0.085, 0.045, 0.023) * flare_ghost(centered + axis * 0.85, 0.018);
	float ring = abs(length(centered + axis * 1.45) - 0.048);
	flare += float3(0.064, 0.032, 0.070) * (1.0 - smoothstep(0.002, 0.013, ring));
	return strength * flare;
}

// Rebuilds the pixel's view ray from the inverse view-projection's camera
// basis rows and the stored camera forward. Unprojecting two clip points and
// subtracting their world positions loses fp32 precision once the camera sits
// far from the world origin: both points are dominated by the camera
// translation, and the direction error is amplified by the travel distance.
void view_ray(float2 ndc, out float3 origin, out float3 dir) {
	float3 dx = pc.inverse_view_projection[0].xyz;
	float3 dy = pc.inverse_view_projection[1].xyz;
	if (scene_lights.orthographic_view.w != 0.0) {
		// Ortho: the same rows carry the parallel-ray origin offsets.
		origin = scene_lights.camera_position + ndc.x * dx + ndc.y * dy;
		dir = scene_lights.camera_forward.xyz;
	} else {
		origin = scene_lights.camera_position;
		dir = normalize(scene_lights.camera_forward.xyz + ndc.x * dx + ndc.y * dy);
	}
}

float ground_shadow(float2 uv) {
	float2 ndc = uv * 2.0 - 1.0;
	float3 start, ray;
	view_ray(ndc, start, ray);
	if (ray.y >= 0.0 || start.y <= pc.ground.x) {
		return 0.0;
	}
	float3 hit = start + ray * ((pc.ground.x - start.y) / ray.y);
	float distance = length(hit.xz - pc.ground.yz) / pc.ground.w;
	if (!(distance < 1.0)) {
		return 0.0;
	}
	float facing = saturate(normalize(scene_lights.directional[0].direction).y);
	float blocked = 1.0 - sample_key_visibility(
		key_shadow_depth, scene_lights, hit, facing, true, scene_lights.ground_shadow_softness);
	float strength = 0.65 * saturate(scene_lights.directional[0].intensity / 2.8);
	return blocked * strength * smoothstep(0.05, 0.2, facing) * (1.0 - smoothstep(0.7, 1.0, distance));
}

// ── Merged depth-tested XZ ground grid (eliminates separate grid render pass) ─
float4 unpack_grid_rgba(uint rgba) {
	return float4(
		float((rgba >> 24) & 0xff) / 255.0,
		float((rgba >> 16) & 0xff) / 255.0,
		float((rgba >> 8) & 0xff) / 255.0,
		float(rgba & 0xff) / 255.0);
}

float2 grid_line_coverage(float2 distance_to_line) {
	const float thickness = 2.0;
	return 1.0 - smoothstep(
		max(0.0, thickness * 0.5 - 0.75),
		thickness * 0.5 + 0.75,
		distance_to_line);
}

float grid_tier_coverage(float2 pt, float2 footprint, float spacing) {
	float2 distance_to_line = abs(frac(pt / spacing + 0.5) - 0.5) * spacing;
	float2 coverage = grid_line_coverage(distance_to_line / footprint);
	coverage *= smoothstep(1.0, 3.0, spacing / footprint);
	return max(coverage.x, coverage.y);
}

float4 grid_over(float4 dst, float4 rgba, float coverage) {
	float a = rgba.a * coverage;
	float4 src = float4(rgba.rgb * a, a);
	return src + dst * (1.0 - src.a);
}

float2 grid_plane_pt(float2 uv, float plane_y) {
	float2 ndc = uv * 2.0 - 1.0;
	float3 start, ray;
	view_ray(ndc, start, ray);
	float safe_ry = abs(ray.y) > 1e-6 ? ray.y : (ray.y >= 0.0 ? 1e-6 : -1e-6);
	float t = (plane_y - start.y) / safe_ry;
	return (start + ray * clamp(t, 0.0, 1e9)).xz;
}

float4 evaluate_merged_grid(float2 uv, int2 pixel, int2 size) {
	float2 ndc = uv * 2.0 - 1.0;
	float3 start, ray;
	view_ray(ndc, start, ray);
	float plane_y = scene_lights.grid_origin.z;
	float safe_ry = abs(ray.y) > 1e-6 ? ray.y : (ray.y >= 0.0 ? 1e-6 : -1e-6);
	float t = (plane_y - start.y) / safe_ry;
	float3 hit = start + ray * clamp(t, 0.0, 1e9);
	float2 pt = hit.xz;
	if (abs(ray.y) <= 1e-6 || t <= 0.0) {
		return float4(0.0);
	}
	float2 inv_size = rcp(float2(size));
	float2 pt_dx = grid_plane_pt(uv + float2(inv_size.x, 0.0), plane_y);
	float2 pt_dy = grid_plane_pt(uv + float2(0.0, inv_size.y), plane_y);
	float2 footprint = max(abs(pt_dx - pt) + abs(pt_dy - pt), float2(1e-6, 1e-6));
	float4 clip = mul(float4(hit, 1.0), scene_lights.view_projection);
	if (clip.w <= 1e-5) {
		return float4(0.0);
	}
	float hit_z = clip.z / clip.w;
	float scene_z = scene_depth.Load(int3(pixel, 0));
	if (hit_z < 0.0 || hit_z > 1.0 || hit_z < scene_z) {
		return float4(0.0);
	}
	float spacing = scene_lights.grid_params.x;
	float major = scene_lights.grid_params.y;
	float2 axes = grid_line_coverage(abs(pt) / footprint);
	float fade = 1.0 - smoothstep(
		scene_lights.grid_params.z,
		scene_lights.grid_params.w,
		distance(pt, scene_lights.grid_origin.xy));
	if (fade <= 0.0) {
		return float4(0.0);
	}
	float4 color = float4(0.0);
	color = grid_over(color, unpack_grid_rgba(scene_lights.grid_colors.x), grid_tier_coverage(pt, footprint, spacing) * fade);
	if (major > 1.0) {
		color = grid_over(color, unpack_grid_rgba(scene_lights.grid_colors.y), grid_tier_coverage(pt, footprint, spacing * major) * fade);
	}
	color = grid_over(color, unpack_grid_rgba(scene_lights.grid_colors.z), axes.y * fade);
	color = grid_over(color, unpack_grid_rgba(scene_lights.grid_colors.w), axes.x * fade);
	return color;
}

float4 evaluate_scene_post(int2 pixel, int2 size, float2 uv, uint mip_levels) {
	float4 center = hdr_texture.SampleLevel(uv, 0.0);
	float max_mip = float(max(mip_levels, 1u) - 1u);
	bool premultiplied = (post_flags() & POST_PREMULTIPLIED_SCENE) != 0;
	bool shift_coverage = (post_flags() & POST_CHROMA_COVERAGE) != 0;
	float2 from_center = uv - 0.5;
	float distance = length(from_center) * 1.4142136;
	bool do_chroma = (post_flags() & POST_CHROMA) != 0 && pc.chroma > 0.0;
	float edge_weight = do_chroma ? smoothstep(0.20, 0.90, distance) : 0.0;
	float2 radial = from_center * (pc.chroma * edge_weight);
	float3 linear = center.rgb;
	float center_alpha = center.a;
	float3 coverage = float3(premultiplied || shift_coverage ? center.a : 1.0);
	float dof_blur_px = 0.0;

	if ((post_flags() & POST_DOF) != 0 && scene_lights.dof_params.z > 0.0) {
		float3 sharp_rgb = (premultiplied && center.a > 1e-4) ? (center.rgb / center.a) : center.rgb;
		float center_coc = dof_signed_coc(dof_depth_at(pixel, size));
		float2 half_coc = dof_coc_texture.SampleLevel(uv, 0.0).rg;
		dof_blur_px = max(abs(center_coc), half_coc.y);
		float blend = smoothstep(0.5, 1.5, dof_blur_px);
		if (blend > 0.0) {
			float4 dof_g = dof_result_texture.SampleLevel(uv, 0.0);
			linear = lerp(sharp_rgb, dof_g.rgb, blend);
			center_alpha = lerp(center.a, dof_g.a, blend);
		} else {
			linear = sharp_rgb;
			center_alpha = center.a;
		}
		coverage = float3(premultiplied || shift_coverage || dof_blur_px >= 0.5 ? center_alpha : 1.0);
		if (do_chroma && edge_weight > 0.0) {
			float chroma_lod = min(log2(max(dof_blur_px, 1.0)), max_mip);
			float4 red = hdr_texture.SampleLevel(uv + radial, chroma_lod);
			float4 blue = hdr_texture.SampleLevel(uv - radial, chroma_lod);
			if (shift_coverage) {
				coverage.rb = float2(red.a, blue.a);
				linear.r = red.a > 0.0 ? red.r / red.a : 0.0;
				linear.b = blue.a > 0.0 ? blue.b / blue.a : 0.0;
			} else if (!premultiplied || center_alpha > 0.0) {
				linear.r = premultiplied ? red.r / max(red.a, center_alpha) : red.r;
				linear.b = premultiplied ? blue.b / max(blue.a, center_alpha) : blue.b;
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
				coverage.rb = float2(red.a, blue.a);
				linear.r = red.a > 0.0 ? red.r / red.a : 0.0;
				linear.b = blue.a > 0.0 ? blue.b / blue.a : 0.0;
			} else if (!premultiplied || center.a > 0.0) {
				linear.r = premultiplied ? red.r / max(red.a, center.a) : red.r;
				linear.b = premultiplied ? blue.b / max(blue.a, center.a) : blue.b;
			}
		}
	}

	float exp_gain = active_exposure();
	float sharp_weight = 1.0 - saturate((dof_blur_px - 0.5) / 4.0);
	bool do_ao = (post_flags() & POST_AMBIENT_OCCLUSION) != 0;
	bool do_gi = (post_flags() & POST_INDIRECT) != 0 && scene_lights.indirect_strength > 0.0;
	bool do_ssr = (post_flags() & POST_SSR) != 0 && scene_lights.ssr_strength > 0.0;
	if ((do_ao || do_gi || do_ssr) && center.a > 0.0 && sharp_weight > 0.0) {
		BilateralQuad bq = build_bilateral_quad(pixel, size);
		if (do_ao || do_gi) {
			float4 ss = upsample_ss_lighting(bq, uv);
			if (do_ao) {
				linear *= lerp(1.0, ss.a, sharp_weight);
			}
			if (do_gi) {
				float peak = max(linear.r, max(linear.g, linear.b));
				float min_peak = 0.15 / max(exp_gain, 1e-7);
				float3 receiver = clamp(linear / max(peak, min_peak), float3(0.35), float3(1.0));
				linear += ss.rgb * receiver * (scene_lights.indirect_strength * 0.65 * sharp_weight);
			}
		}
		if (do_ssr) {
			float3 ssr_add;
			float3 ssr_replace;
			resolve_ssr(bq, pixel, uv, exp_gain, ssr_add, ssr_replace);
			linear = max(linear - min(linear, ssr_replace * sharp_weight), 0.0) + ssr_add * sharp_weight;
		}
	}
	float3 bloom_halo = float3(0.0);
	if ((post_flags() & POST_BLOOM) != 0 && scene_lights.bloom_strength > 0.0) {
		float3 bloom_hdr = bloom_texture.SampleLevel(uv, 0.0).rgb * scene_lights.bloom_strength;
		linear += bloom_hdr;
		bloom_halo = bloom_hdr;
	}
	if ((post_flags() & POST_DOME_BACKGROUND) != 0 && center_alpha < 1.0) {
		float2 ndc = uv * 2.0 - 1.0;
		float3 ray_origin, ray_dir;
		view_ray(ndc, ray_origin, ray_dir);
		float3 dome_lin = dome_radiance(ray_dir) * scene_lights.env_params.z;
		if (scene_lights.sun_disk.w > 0.0) {
			float disk_angle = acos(clamp(dot(ray_dir, scene_lights.sun_disk.xyz), -1.0, 1.0));
			float disk = 1.0 - smoothstep(scene_lights.sun_disk.w * 0.92, scene_lights.sun_disk.w, disk_angle);
			dome_lin += disk * scene_lights.sun_disk_rgb.rgb;
		}
		linear = lerp(dome_lin, linear, center_alpha);
		coverage = lerp(float3(1.0), coverage, center_alpha);
		center_alpha = 1.0;
	}
	linear = max(linear * exp_gain, 0.0);
	if (scene_lights.sun_flare.w > 0.0) {
		linear += physical_sun_flare(uv, size);
	}
	float3 rgb = saturate(linear);
	if ((post_flags() & POST_TONEMAP) != 0) {
		rgb = lerp(rgb, tone_map_operator(linear), scene_lights.tone_mapping_strength);
	}
	float shade = 0.0;
	if ((post_flags() & POST_VIGNETTE) != 0 && pc.vignette > 0.0) {
		shade = saturate(pc.vignette) * smoothstep(0.30, 0.95, distance);
	}
	rgb = linear_to_srgb3(rgb);
	float alpha = shift_coverage ? max(coverage.r, max(coverage.g, coverage.b)) : center_alpha;
	rgb *= (1.0 - shade) * coverage;
	if (any(bloom_halo > 0.0)) {
		float3 halo_linear = max(bloom_halo * exp_gain, 0.0);
		float3 halo_rgb = saturate(halo_linear);
		if ((post_flags() & POST_TONEMAP) != 0) {
			halo_rgb = lerp(halo_rgb, tone_map_operator(halo_linear), scene_lights.tone_mapping_strength);
		}
		halo_rgb = linear_to_srgb3(halo_rgb);
		halo_rgb *= (1.0 - shade);
		float halo_peak = max(halo_rgb.r, max(halo_rgb.g, halo_rgb.b));
		float3 uncovered = max(1.0 - coverage, 0.0);
		rgb = saturate(rgb + halo_rgb * uncovered);
		alpha = max(alpha, saturate(halo_peak * (1.0 - center_alpha)));
	}
	if (shade > 0.0) {
		float noise = spatial_dither(uint2(pixel));
		rgb = saturate(rgb + noise * min(shade, 1.0 / 255.0) * center_alpha);
		if ((post_flags() & POST_VIGNETTE_BACKGROUND) != 0) {
			float coverage_noise = spatial_dither(uint2(pixel) + uint2(37, 17));
			float bg_cov = saturate(shade + coverage_noise * min(shade, 10.0 / 255.0));
			alpha += (1.0 - alpha) * bg_cov;
		}
	}
	if ((post_flags() & POST_GROUND_SHADOW) != 0 && alpha < 1.0) {
		alpha += (1.0 - alpha) * ground_shadow(uv);
	}
	if ((post_flags() & POST_SELECTION_OUTLINE) != 0) {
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
		if (c.g > 0.5) {
			float3 hov_tint = float3(0.32, 0.68, 1.0);
			rgb = lerp(rgb, hov_tint * max(alpha, 0.85), 0.14);
		}
		if (c.g < 0.5) {
			float hov_w = max_hov_in > 0.5 ? 0.90 : (max_hov_out > 0.5 ? 0.48 : 0.0);
			if (hov_w > 0.0) {
				float3 hov_col = float3(0.322, 0.659, 1.0);
				rgb = rgb * (1.0 - hov_w) + hov_col * hov_w;
				alpha = alpha + (1.0 - alpha) * hov_w;
			}
		}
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
	if ((post_flags() & POST_MERGED_GRID) != 0 && scene_lights.grid_origin.w > 0.5) {
		float4 grid_col = evaluate_merged_grid(uv, pixel, size);
		if (grid_col.a >= 0.5 / 255.0) {
			rgb = grid_col.rgb + rgb * (1.0 - grid_col.a);
			alpha = grid_col.a + alpha * (1.0 - grid_col.a);
		}
	}
	return float4(rgb, alpha);
}

#ifdef OA_SCENE_POST_COMPUTE
[[vk::binding(13, 0)]] RWTexture2D<float4> out_color;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
	uint width, height, mip_levels;
	hdr_texture.GetDimensions(0, width, height, mip_levels);
	if (tid.x >= width || tid.y >= height) {
		return;
	}
	int2 size = int2(width, height);
	int2 pixel = int2(tid.xy);
	float2 uv = (float2(pixel) + 0.5) / float2(size);
	out_color[pixel] = evaluate_scene_post(pixel, size, uv, mip_levels);
}
#elif !defined(OA_SCENE_POST_NO_FRAG_MAIN)
[shader("fragment")]
float4 main(float4 sv_position : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
	uint width, height, mip_levels;
	hdr_texture.GetDimensions(0, width, height, mip_levels);
	int2 size = int2(width, height);
	int2 pixel = clamp(int2(sv_position.xy), int2(0, 0), size - 1);
	return evaluate_scene_post(pixel, size, uv, mip_levels);
}
#endif
