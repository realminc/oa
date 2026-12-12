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
[[vk::binding(0, 1)]] ConstantBuffer<SceneLights> scene_lights;
[[vk::binding(2, 1)]] Texture2D<float> key_shadow_depth;

static const uint POST_TONEMAP  = 1;
static const uint POST_VIGNETTE = 1 << 1;
static const uint POST_CHROMA   = 1 << 2;
static const uint POST_VIGNETTE_BACKGROUND = 1 << 3;
static const uint POST_AMBIENT_OCCLUSION = 1 << 5;
static const uint POST_PREMULTIPLIED_SCENE = 1 << 6;
static const uint POST_CHROMA_COVERAGE = 1 << 7;
static const uint POST_GROUND_SHADOW = 1 << 8;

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

// Depth-only screen-space obscurance. Background texels and occluders
// beyond the local view-space radius contribute zero.
float ambient_visibility(int2 pixel, int2 size) {
	float depth = depth_at(pixel, size);
	if (depth >= 1.0) {
		return 1.0;
	}
	float3 center = view_position(pixel, size, depth);
	float3 dx = depth_tangent(pixel, int2(1, 0), size, center);
	float3 dy = depth_tangent(pixel, int2(0, 1), size, center);
	float3 normal = cross(dy, dx);
	float normal_len = length(normal);
	if (!(normal_len > 0.0)) {
		return 1.0;
	}
	normal *= (normal.z < 0.0 ? -1.0 : 1.0) / normal_len;
	float radius_px = clamp(float(size.y) / 45.0, 5.0, 40.0) * pc.occlusion_radius;
	float clip_w = abs(fma(center.z, pc.projection_zw, pc.projection_tw));
	float radius = 2.0 * radius_px * clip_w / (abs(pc.projection_y) * float(size.y));
	float obscurance = 0.0;
	[unroll] for (int i = 0; i < 12; ++i) {
		// Two concentric six-sample rings with staggered angles.
		float angle = float(i) * 0.5235987756;
		float ring = (i & 1) == 0 ? 0.45 : 0.90;
		int2 tap = pixel + int2(round(radius_px * ring * float2(cos(angle), sin(angle))));
		float tap_depth = depth_at(tap, size);
		if (tap_depth < 1.0) {
			float3 delta = view_position(tap, size, tap_depth) - center;
			float distance = length(delta);
			float horizon = dot(normal, delta) / max(distance, radius * 0.001);
			float falloff = 1.0 - smoothstep(0.25, 1.0, distance / radius);
			obscurance += saturate((horizon - 0.10) * 2.0) * falloff;
		}
	}
	return 1.0 - saturate(pc.occlusion * obscurance / 6.0);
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
	float blocked = 1.0 - sample_key_visibility(key_shadow_depth, projected, facing);
	float strength = 0.65 * saturate(scene_lights.directional[0].intensity / 2.8);
	return blocked * strength * smoothstep(0.05, 0.2, facing) * (1.0 - smoothstep(0.7, 1.0, distance));
}

[shader("fragment")]
float4 main(float4 sv_position : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
	// Alpha carries scene coverage (0 = background).
	float4 center = hdr_texture.Sample(uv);
	uint width, height;
	hdr_texture.GetDimensions(width, height);
	int2 size = int2(width, height);
	bool premultiplied = (pc.flags & POST_PREMULTIPLIED_SCENE) != 0;
	bool shift_coverage = (pc.flags & POST_CHROMA_COVERAGE) != 0;
	float3 linear = center.rgb;
	float3 coverage = float3(premultiplied || shift_coverage ? center.a : 1.0);
	if (premultiplied && center.a > 0.0) {
		linear /= center.a;
	}
	float2 from_center = uv - 0.5;
	float distance = length(from_center) * 1.4142136;
	if ((pc.flags & POST_CHROMA) != 0 && pc.chroma > 0.0) {
		float edge_weight = smoothstep(0.20, 0.90, distance);
		float2 radial = from_center * (pc.chroma * edge_weight);
		float4 red = hdr_texture.Sample(uv + radial);
		float4 blue = hdr_texture.Sample(uv - radial);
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
	if ((pc.flags & POST_AMBIENT_OCCLUSION) != 0 && center.a > 0.0) {
		linear *= ambient_visibility(int2(sv_position.xy), size);
	}
	linear = max(linear * pc.exposure, 0.0);
	if ((pc.flags & POST_TONEMAP) != 0) {
		linear = pbr_neutral(linear);
	}
	float shade = 0.0;
	if ((pc.flags & POST_VIGNETTE) != 0 && pc.vignette > 0.0) {
		shade = saturate(pc.vignette) * smoothstep(0.30, 0.95, distance);
	}
	float3 rgb = saturate(linear);
	rgb = float3(linear_to_srgb(rgb.r), linear_to_srgb(rgb.g), linear_to_srgb(rgb.b));
	// Add black coverage over the Viewer canvas underneath the resolved frame.
	// The ground grid is composited over this result in the next pass.
	float alpha = shift_coverage ? max(coverage.r, max(coverage.g, coverage.b)) : center.a;
	rgb *= (1.0 - shade) * coverage;
	if (shade > 0.0) {
		// Dither at the display quantizer, leaving the unshaded center exact.
		uint2 pixel = uint2(sv_position.xy);
		float noise = spatial_dither(pixel);
		rgb = saturate(rgb + noise * min(shade, 1.0 / 255.0) * center.a);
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
	return float4(rgb, alpha);
}
