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
	uint flags; // bit 0: premultiplied, bit 1: gpu_exposure
	float projection_zz;
	float projection_tz;
	float projection_zw;
	float projection_tw;
	row_major float4x4 inverse_view_projection;
	float pc_exposure;
	float clip_offset_x; // projection clip-space x translation (shifted ortho)
	float clip_offset_y;
	uint mode; // 0 = 8x8 tile classify + clear inactive, 1 = indirect Hi-Z raymarch
};

[[vk::push_constant]] SceneSsrPush pc;
[[vk::binding(0, 0)]] Sampler2D hdr_texture;
[[vk::binding(1, 0)]] Texture2D<float> scene_depth;
[[vk::binding(2, 0)]] Texture2D<float2> hiz_depth;
[[vk::binding(3, 0)]] Texture2D<float4> gbuffer_normal_roughness;
[[vk::binding(4, 0)]] Texture2D<float4> gbuffer_f0;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> exposure_state;
[[vk::binding(9, 0)]] RWTexture2D<float4> ssr_add_img;
[[vk::binding(10, 0)]] RWTexture2D<float4> ssr_replace_img;
[[vk::binding(15, 0)]] RWStructuredBuffer<uint> tile_indirect;
[[vk::binding(16, 0)]] RWStructuredBuffer<uint> active_tiles;
[[vk::binding(0, 1)]] ConstantBuffer<SceneLights> scene_lights;
[[vk::binding(1, 1)]] Sampler2D dome_texture;
[[vk::binding(6, 1)]] Sampler2D<float4> env_prefiltered;
[[vk::binding(7, 1)]] Sampler2D<float4> env_brdf_lut;

float active_exp_gain() {
	if ((pc.flags & 2u) != 0u) {
		float gpu_exp = exposure_state[0].x;
		if (isfinite(gpu_exp) && gpu_exp > 0.0) {
			return clamp(gpu_exp, 1e-7, 1e7);
		}
	}
	return max(pc.pc_exposure, 1e-7);
}

float ssr_view_depth(float depth) {
	float z = fma(-depth, pc.projection_tw, pc.projection_tz)
		/ fma(depth, pc.projection_zw, -pc.projection_zz);
	return abs(z);
}

// Rebuilds the pixel's view-space position from precomputed inverse
// view-projection row lengths (`scale = float2(|row0|, -|row1|)`).
float3 ssr_view_position(float2 ndc, float depth, float2 scale) {
	float z_lin = ssr_view_depth(depth);
	if (scene_lights.orthographic_view.w != 0.0) {
		return float3((ndc - float2(pc.clip_offset_x, pc.clip_offset_y)) * scale, -z_lin);
	}
	return float3(ndc * z_lin * scale, -z_lin);
}

// Projects a view-space point through the exact projection coefficients —
// no world-space view-matrix translation cancellation.
float4 ssr_view_to_clip(float3 v, float2 inv_scale) {
	return float4(
		v.x * inv_scale.x + pc.clip_offset_x,
		v.y * inv_scale.y + pc.clip_offset_y,
		fma(v.z, pc.projection_zz, pc.projection_tz),
		fma(v.z, pc.projection_zw, pc.projection_tw));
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

// Match the specular IBL contribution that `surface.frag.slang` wrote into the
// HDR buffer so SSR replaces only the exact occluded environment reflection
// without over-subtracting diffuse or direct lighting.
float3 ssr_specular_ibl(float3 direction, float roughness, float3 f0, float n_dot_v, float3 F) {
	if (scene_lights.ambient_scale <= 0.0) {
		return float3(0.0);
	}
	if (scene_lights.use_ibl != 0) {
		if (scene_lights.env_ibl.x > 0.5) {
			float spec_r = saturate(roughness + saturate(scene_lights.env_params.y));
			float3 split_sum = ibl_specular(
				direction, spec_r, f0, n_dot_v, env_prefiltered, env_brdf_lut, scene_lights.env_params.x);
			float3 studio = studio_lobes_radiance(scene_lights, direction) * F;
			return (split_sum + studio) * scene_lights.ambient_scale;
		}
		return dome_radiance(direction) * F * scene_lights.ambient_scale;
	}
	float sky_weight = lerp(smoothstep(-0.2, 0.35, direction.y), 0.5, roughness);
	return lerp(0.24, 0.85, sky_weight) * F * scene_lights.ambient_scale;
}

float3 sample_ssr_hdr(
	float2 sample_uv,
	bool premultiplied,
	float mip_level,
	float knee,
	float hard_cap
) {
	float4 val = hdr_texture.SampleLevel(sample_uv, mip_level);
	float3 rgb = max(val.rgb, 0.0);
	if (premultiplied && val.a > 1e-3) {
		rgb /= val.a;
	}
	float peak = max(rgb.r, max(rgb.g, rgb.b));
	if (peak > knee && hard_cap > knee) {
		// Smooth Reinhard shoulder above the knee tames single-pixel specular
		// fireflies on mirror-glossy surfaces without clipping normal reflections.
		float range = hard_cap - knee;
		float excess = peak - knee;
		float soft_peak = knee + range * (excess / (excess + range));
		rgb *= soft_peak / peak;
	}
	return rgb;
}

groupshared uint s_ssr_tile_active;

void write_ssr_miss(int2 half_px) {
	ssr_add_img[half_px] = float4(0.0);
	ssr_replace_img[half_px] = float4(0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) {
	uint dof_tile_w = (pc.half_width + 15u) >> 4u;
	uint dof_tile_h = (pc.half_height + 15u) >> 4u;
	uint ssr_tile_offset = dof_tile_w * dof_tile_h;
	int2 size = int2(int(pc.full_width), int(pc.full_height));
	float max_roughness = max(scene_lights.ssr_params.x, 0.05);

	// Mode 0: lightweight 8x8 tile classification. Clears all-sky/all-rough
	// tiles immediately and compacts glossy tiles into the DispatchIndirect list.
	if (pc.mode == 0u) {
		if (gidx == 0u) {
			s_ssr_tile_active = 0u;
		}
		GroupMemoryBarrierWithGroupSync();
		int2 half_px = int2(tid.xy);
		bool in_bounds = half_px.x < int(pc.half_width) && half_px.y < int(pc.half_height);
		bool needs_ssr = false;
		if (in_bounds) {
			int2 pixel = min(half_px * 2, size - 1);
			float depth = scene_depth.Load(int3(pixel, 0));
			if (depth > 0.0) {
				float4 nr = gbuffer_normal_roughness.Load(int3(pixel, 0));
				float mask = gbuffer_f0.Load(int3(pixel, 0)).a;
				needs_ssr = (mask > 0.001) && (nr.w < max_roughness) && (dot(nr.xyz, nr.xyz) > 1e-6);
			}
		}
		bool wave_any = WaveActiveAnyTrue(needs_ssr);
		if (WaveIsFirstLane() && wave_any) {
			InterlockedOr(s_ssr_tile_active, 1u);
		}
		GroupMemoryBarrierWithGroupSync();
		if (s_ssr_tile_active == 0u) {
			if (in_bounds) {
				write_ssr_miss(half_px);
			}
		} else if (gidx == 0u) {
			uint slot;
			InterlockedAdd(tile_indirect[4], 1u, slot);
			active_tiles[ssr_tile_offset + slot] = gid.x | (gid.y << 16u);
		}
		return;
	}

	// Mode 1: DispatchIndirect hierarchical Hi-Z raymarch over glossy tiles only.
	uint packed_tile = active_tiles[ssr_tile_offset + gid.x];
	int2 tile_xy = int2(int(packed_tile & 0xffffu), int(packed_tile >> 16u));
	int2 half_px = tile_xy * 8 + int2(gtid.xy);
	bool in_bounds = half_px.x < int(pc.half_width) && half_px.y < int(pc.half_height);

	int2 pixel = min(half_px * 2, size - 1);
	float depth = in_bounds ? scene_depth.Load(int3(pixel, 0)) : 0.0;
	bool active = in_bounds && (depth > 0.0);
	float4 nr = float4(0.0);
	float4 f0_mask = float4(0.0);
	float roughness = 1.0;
	float mask = 0.0;
	float n_len_sq = 0.0;
	if (active) {
		nr = gbuffer_normal_roughness.Load(int3(pixel, 0));
		f0_mask = gbuffer_f0.Load(int3(pixel, 0));
		mask = f0_mask.a;
		roughness = nr.w;
		n_len_sq = dot(nr.xyz, nr.xyz);
		active = (mask > 0.001) && (roughness < max_roughness) && (n_len_sq > 1e-6);
	}
	if (!active) {
		if (in_bounds) {
			write_ssr_miss(half_px);
		}
	}
	// Fast wave-level early-out: skip entire sky/rough/unmasked 8x8 tiles cleanly.
	if (!WaveActiveAnyTrue(active)) {
		return;
	}
	if (!active) {
		return;
	}

	float3 N = nr.xyz * rsqrt(n_len_sq);
	float2 size_f = float2(size);
	float2 inv_size = rcp(size_f);
	float2 uv = (float2(pixel) + 0.5) * inv_size;

	float row0_len = length(pc.inverse_view_projection[0].xyz);
	float row1_len = length(pc.inverse_view_projection[1].xyz);
	float2 proj_scale = float2(row0_len, -row1_len);
	float2 inv_proj_scale = float2(rcp(max(row0_len, 1e-8)), -rcp(max(row1_len, 1e-8)));
	float3 view_pos = ssr_view_position(uv * 2.0 - 1.0, depth, proj_scale);

	// Camera basis from the inverse view-projection rows: row0 is right/m00,
	// row1 is -up/m11, and `camera_forward` completes the orthonormal triad.
	float3 cam_right = pc.inverse_view_projection[0].xyz * rcp(max(row0_len, 1e-8));
	float3 cam_up = -pc.inverse_view_projection[1].xyz * rcp(max(row1_len, 1e-8));
	float3 cam_fwd = scene_lights.camera_forward.xyz;
	float3 N_view = float3(dot(N, cam_right), dot(N, cam_up), -dot(N, cam_fwd));
	float3 V_view = scene_lights.orthographic_view.w > 0.5
		? float3(0.0, 0.0, 1.0)
		: -normalize(view_pos);
	float n_dot_v = saturate(dot(N_view, V_view));
	if (n_dot_v < 1e-3) {
		write_ssr_miss(half_px);
		return;
	}
	float3 R_view = normalize(reflect(-V_view, N_view));
	float3 R = cam_right * R_view.x + cam_up * R_view.y - cam_fwd * R_view.z;

	float cam_dist = length(view_pos);
	float max_dist = max(scene_lights.ssr_params.y, 0.5);
	float thickness_scale = max(scene_lights.ssr_params.z, 0.25);
	float start_bias = max(cam_dist * 0.0025, 0.004);
	float3 ray_origin = view_pos + N_view * start_bias;
	float3 ray_end = ray_origin + R_view * max_dist;

	// Project ray endpoints into clip space and clip cleanly against the near
	// plane and viewport frustum so 100% of screen-space steps stay visible.
	float4 clip0 = ssr_view_to_clip(ray_origin, inv_proj_scale);
	if (clip0.w <= 1e-4) {
		write_ssr_miss(half_px);
		return;
	}
	float4 clip1 = ssr_view_to_clip(ray_end, inv_proj_scale);
	const float NEAR_W = 1e-3;
	if (clip1.w < NEAR_W) {
		float frac_near = saturate((clip0.w - NEAR_W) / max(clip0.w - clip1.w, 1e-5));
		clip1 = lerp(clip0, clip1, frac_near);
	}
	float3 ndc0 = clip0.xyz / clip0.w;
	float3 ndc1 = clip1.xyz / clip1.w;
	float2 uv0 = ndc0.xy * 0.5 + 0.5;
	float2 uv1 = ndc1.xy * 0.5 + 0.5;
	float2 duv = uv1 - uv0;
	float dz_ndc = ndc1.z - ndc0.z;
	float s_max = 1.0;
	if (duv.x > 1e-6) { s_max = min(s_max, (1.0 - uv0.x) / duv.x); }
	if (duv.x < -1e-6) { s_max = min(s_max, (0.0 - uv0.x) / duv.x); }
	if (duv.y > 1e-6) { s_max = min(s_max, (1.0 - uv0.y) / duv.y); }
	if (duv.y < -1e-6) { s_max = min(s_max, (0.0 - uv0.y) / duv.y); }
	if (dz_ndc > 1e-6) { s_max = min(s_max, (1.0 - ndc0.z) / dz_ndc); }
	if (dz_ndc < -1e-6) { s_max = min(s_max, (0.0 - ndc0.z) / dz_ndc); }
	if (s_max <= 1e-5) {
		write_ssr_miss(half_px);
		return;
	}
	uv1 = uv0 + duv * s_max;
	float z0 = ndc0.z;
	float z1 = ndc0.z + dz_ndc * s_max;

	float2 px0 = uv0 * size_f;
	float2 px1 = uv1 * size_f;
	float2 dpx = px1 - px0;
	float pix_len = length(dpx);
	if (pix_len < 1.5) {
		write_ssr_miss(half_px);
		return;
	}

	bool has_hiz = pc.hiz_width > 0u && pc.hiz_height > 0u && pc.hiz_mips > 0u;
	int max_level = has_hiz ? min(int(pc.hiz_mips) - 1, 4) : -1;
	float start_s = min(1.5 / pix_len, 0.25);
	float fine_step_s = max(2.0 / pix_len, (1.0 - start_s) / 96.0);
	if ((pc.flags & 4u) != 0u) {
		uint frame_idx = (pc.flags >> 8u) & 63u;
		float2 fp = float2(half_px) + 5.588238 * float(frame_idx);
		float ign = fract(52.9829189 * fract(dot(fp, float2(0.06711056, 0.00583715))));
		start_s = min(start_s + fine_step_s * ign * 0.5, 0.35);
	}
	float prev_s = start_s;
	float s = start_s;
	float prev_view_z = ssr_view_depth(lerp(z0, z1, start_s));
	bool hit = false;
	float2 hit_uv = uv;
	float hit_sz = 1.0;

	// Hierarchical Hi-Z mip stack traversal (accelerates across empty coarse
	// cells up to 32x32 px, refines down to full-res depth + 5-step binary search).
	int level = has_hiz ? 0 : -1;
	const int MAX_HIZ_ITERS = 72;
	for (int iter = 0; iter < MAX_HIZ_ITERS && s < 1.0; ++iter) {
		float2 pos_px = px0 + dpx * s;
		float2 sample_uv = pos_px * inv_size;
		float ray_ndc_z = lerp(z0, z1, s);
		if (any(sample_uv < 0.0) || any(sample_uv > 1.0) || ray_ndc_z <= 0.0 || ray_ndc_z >= 1.0) {
			break;
		}

		if (level >= 0) {
			int2 dims = int2(max(int(pc.hiz_width) >> level, 1), max(int(pc.hiz_height) >> level, 1));
			int shift = level + 1;
			int2 cell = clamp(int2(floor(pos_px)) >> shift, int2(0, 0), dims - 1);
			// Exact conservative cell footprint in full-res pixels (accounts for odd tail).
			float2 cell_min = float2(cell << shift);
			float2 cell_max = float2(
				cell.x == dims.x - 1 ? size_f.x : float((cell.x + 1) << shift),
				cell.y == dims.y - 1 ? size_f.y : float((cell.y + 1) << shift)
			);
			float tx = 1.0;
			if (dpx.x > 1e-5) {
				tx = (cell_max.x - px0.x) / dpx.x;
			} else if (dpx.x < -1e-5) {
				tx = (cell_min.x - px0.x) / dpx.x;
			}
			float ty = 1.0;
			if (dpx.y > 1e-5) {
				ty = (cell_max.y - px0.y) / dpx.y;
			} else if (dpx.y < -1e-5) {
				ty = (cell_min.y - px0.y) / dpx.y;
			}
			float s_exit = min(min(tx, ty) + 1e-4 / pix_len, 1.0);
			s_exit = max(s_exit, min(s + fine_step_s, 1.0));
			float end_ray_z = lerp(z0, z1, s_exit);
			float min_seg_z = min(ray_ndc_z, end_ray_z);
			float max_cell_z = hiz_depth.Load(int3(cell, level)).y;
			if (min_seg_z > max_cell_z) {
				// Entire segment inside this coarse cell is strictly in front of scene geometry (Reverse-Z).
				prev_s = s;
				prev_view_z = ssr_view_depth(ray_ndc_z);
				s = s_exit;
				level = min(level + 1, max_level);
				continue;
			}
			// Potential crossing: step down one mip level without advancing s.
			level -= 1;
			continue;
		}

		// Fine full-resolution depth check (level == -1).
		float s_next = min(s + fine_step_s, 1.0);
		float2 fine_uv = lerp(uv0, uv1, s_next);
		float fine_ndc_z = lerp(z0, z1, s_next);
		if (any(fine_uv < 0.0) || any(fine_uv > 1.0) || fine_ndc_z <= 0.0 || fine_ndc_z >= 1.0) {
			break;
		}
		float ray_d = ssr_view_depth(fine_ndc_z);
		int2 tap = clamp(int2(fine_uv * size_f), int2(0, 0), size - 1);
		float scene_z = scene_depth.Load(int3(tap, 0));
		if (scene_z > 1e-6 && fine_ndc_z <= scene_z) {
			// Refine the exact screen-space crossing with 5 binary steps BEFORE
			// testing surface thickness so curved/steep surfaces never drop dots.
			float lo = s;
			float hi = s_next;
			float2 best_uv = fine_uv;
			float best_ndc_z = fine_ndc_z;
			float best_sz = scene_z;
			[unroll] for (int b = 0; b < 5; ++b) {
				float mid = 0.5 * (lo + hi);
				float2 mid_uv = lerp(uv0, uv1, mid);
				float mid_ndc_z = lerp(z0, z1, mid);
				int2 mid_tap = clamp(int2(mid_uv * size_f), int2(0, 0), size - 1);
				float mid_sz = scene_depth.Load(int3(mid_tap, 0));
				if (mid_sz > 1e-6 && mid_ndc_z <= mid_sz) {
					hi = mid;
					best_uv = mid_uv;
					best_ndc_z = mid_ndc_z;
					best_sz = mid_sz;
				} else {
					lo = mid;
				}
			}
			float best_ray_d = ssr_view_depth(best_ndc_z);
			float best_scene_d = ssr_view_depth(best_sz);
			float diff = best_ray_d - best_scene_d;
			float step_dz = abs(ray_d - prev_view_z);
			float thickness = max(step_dz * 1.75, max(best_ray_d * 0.045, 0.06)) * thickness_scale;
			if (diff >= -0.005 && diff < thickness) {
				hit = true;
				hit_uv = best_uv;
				hit_sz = best_sz;
				break;
			}
		}
		prev_s = s;
		prev_view_z = ray_d;
		s = s_next;
		level = has_hiz ? 0 : -1;
	}

	if (!hit) {
		write_ssr_miss(half_px);
		return;
	}
	if (length((hit_uv - uv) * size_f) < 1.5) {
		write_ssr_miss(half_px);
		return;
	}

	float3 hit_view = ssr_view_position(hit_uv * 2.0 - 1.0, hit_sz, proj_scale);
	float hit_dist = length(hit_view - view_pos);

	float2 edge_dist = min(hit_uv, 1.0 - hit_uv);
	float edge_fade = smoothstep(0.0, 0.08, min(edge_dist.x, edge_dist.y));
	float rough_fade = 1.0 - smoothstep(max_roughness * 0.55, max_roughness, roughness);
	float dist_fade = 1.0 - smoothstep(0.75, 1.0, saturate(hit_dist / max_dist));
	float camera_fade = 1.0 - smoothstep(0.65, 0.95, saturate(dot(R_view, V_view)));
	float confidence = saturate(edge_fade * rough_fade * dist_fade * camera_fade * mask * scene_lights.ssr_strength);
	if (confidence <= 1e-4) {
		write_ssr_miss(half_px);
		return;
	}

	uint hw, hh, mip_levels;
	hdr_texture.GetDimensions(0, hw, hh, mip_levels);
	float max_mip = float(max(mip_levels, 1u) - 1u);
	float ssr_blur = max(scene_lights.ssr_params.w, 0.0);
	// Cone-traced glossy blur via the pre-filtered HDR mip chain: smooth at any
	// roughness/blur setting with zero spatial stamp grid and zero fireflies.
	float mip_lod = clamp(
		max(roughness * roughness * max_mip * 1.35, 0.35) + ssr_blur * max_mip * 0.45,
		0.0,
		max_mip
	);
	bool premultiplied = (pc.flags & 1u) != 0u;
	float exp_gain = active_exp_gain();
	float knee = min(3.0 / exp_gain, 25000.0);
	float hard_cap = min(6.0 / exp_gain, 60000.0);
	float3 hit_radiance = sample_ssr_hdr(hit_uv, premultiplied, mip_lod, knee, hard_cap);
	float3 f0 = saturate(f0_mask.rgb);
	float3 F = fresnel_schlick_roughness(f0, n_dot_v, roughness);
	float3 replace_spec = ssr_specular_ibl(R, roughness, f0, n_dot_v, F);
	float3 ssr_add_rgb = clamp(hit_radiance * F * confidence, float3(0.0), float3(60000.0));
	float3 ssr_replace_rgb = clamp(replace_spec * confidence, float3(0.0), float3(60000.0));
	ssr_add_img[half_px] = float4(ssr_add_rgb, confidence);
	ssr_replace_img[half_px] = float4(ssr_replace_rgb, 0.0);
}
