// Half-resolution compute Depth of Field (CoC prepass + 16x16 tile max-CoC +
// 3x3 tile dilation + tile-culled 32-tap Vogel-disk bokeh gather).
//
// Mode 0: Compute per-half-res-pixel signed CoC (`dof_coc.x`) and reduce
//         16x16 tile `(min_near_coc, max_abs_coc)` into `dof_tile_a`.
// Mode 1: 3x3 neighborhood tile dilation `dof_tile_a -> dof_tile_b` so blurred
//         near-field silhouettes bleed cleanly across tile borders without
//         per-pixel 8-tap probe loops.
// Mode 2: Half-res 32-tap aperture-shaped bokeh gather into `dof_result` and
//         search radius into `dof_coc.y` (early-outs on in-focus tiles).

#include "../common/spatial_dither.slang"
#include "../common/brdf.slang"
#include "../common/lights.slang"

struct SceneDofPush {
	uint mode;
	uint full_width;
	uint full_height;
	uint half_width;
	uint half_height;
	uint tile_width;
	uint tile_height;
	uint flags; // bit 0: premultiplied
	float projection_zz;
	float projection_tz;
	float projection_zw;
	float projection_tw;
};

[[vk::push_constant]] SceneDofPush pc;
[[vk::binding(0, 0)]] Sampler2D hdr_texture;
[[vk::binding(1, 0)]] Texture2D<float> scene_depth;
[[vk::binding(5, 0)]] Texture2D<float> translucent_depth;
[[vk::binding(11, 0)]] RWTexture2D<float4> dof_result;
[[vk::binding(12, 0)]] RWTexture2D<float2> dof_coc;
[[vk::binding(13, 0)]] RWTexture2D<float2> dof_tile_a;
[[vk::binding(14, 0)]] RWTexture2D<float2> dof_tile_b;
[[vk::binding(15, 0)]] RWStructuredBuffer<uint> tile_indirect;
[[vk::binding(16, 0)]] RWStructuredBuffer<uint> active_tiles;
[[vk::binding(0, 1)]] ConstantBuffer<SceneLights> scene_lights;

// Subgroup-reduced tile scratch (up to 64 waves for subgroup size >= 4).
groupshared float tile_min_near[64];
groupshared float tile_max_abs[64];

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

float dof_aperture_shape(float angle, float blades) {
	if (blades < 3.0) {
		return 1.0;
	}
	float sector = 6.2831853 / blades;
	float half_sector = 0.5 * sector;
	float wrapped = angle - floor(angle / sector) * sector - half_sector;
	return cos(half_sector) / max(cos(wrapped), 0.25);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) {
	int2 full_size = int2(int(pc.full_width), int(pc.full_height));
	int2 half_size = int2(int(pc.half_width), int(pc.half_height));

	if (pc.mode == 0u) {
		int2 half_px = int2(tid.xy);
		float min_c = 1e6;
		float max_a = 0.0;
		if (half_px.x < half_size.x && half_px.y < half_size.y) {
			int2 base = half_px * 2;
			float c00 = dof_signed_coc(dof_depth_at(base + int2(0, 0), full_size));
			float c10 = dof_signed_coc(dof_depth_at(base + int2(1, 0), full_size));
			float c01 = dof_signed_coc(dof_depth_at(base + int2(0, 1), full_size));
			float c11 = dof_signed_coc(dof_depth_at(base + int2(1, 1), full_size));
			// Representative CoC favors the nearest foreground surface in the 2x2 block.
			float c = c00;
			if (c10 < c) c = c10;
			if (c01 < c) c = c01;
			if (c11 < c) c = c11;
			dof_coc[half_px] = float2(c, abs(c));
			min_c = c;
			max_a = max(max(abs(c00), abs(c10)), max(abs(c01), abs(c11)));
		}
		float w_min = WaveActiveMin(min_c);
		float w_max = WaveActiveMax(max_a);
		uint lane_count = max(WaveGetLaneCount(), 4u);
		uint wave_id = gidx / lane_count;
		uint num_waves = (256u + lane_count - 1u) / lane_count;
		if (WaveIsFirstLane() && wave_id < 64u) {
			tile_min_near[wave_id] = w_min;
			tile_max_abs[wave_id] = w_max;
		}
		GroupMemoryBarrierWithGroupSync();
		if (gidx == 0u && gid.x < pc.tile_width && gid.y < pc.tile_height) {
			float final_min = tile_min_near[0];
			float final_max = tile_max_abs[0];
			for (uint w = 1u; w < num_waves; ++w) {
				final_min = min(final_min, tile_min_near[w]);
				final_max = max(final_max, tile_max_abs[w]);
			}
			dof_tile_a[int2(gid.xy)] = float2(final_min, final_max);
		}
		return;
	}

	if (pc.mode == 1u) {
		int2 tile = int2(tid.xy);
		int2 tile_size = int2(int(pc.tile_width), int(pc.tile_height));
		bool in_tile = tile.x < tile_size.x && tile.y < tile_size.y;
		float min_near = 1e6;
		float max_abs = 0.0;
		bool is_active = false;
		if (in_tile) {
			[unroll] for (int dy = -1; dy <= 1; ++dy) {
				[unroll] for (int dx = -1; dx <= 1; ++dx) {
					int2 n = clamp(tile + int2(dx, dy), int2(0, 0), tile_size - 1);
					float2 v = dof_tile_a[n];
					min_near = min(min_near, v.x);
					max_abs = max(max_abs, v.y);
				}
			}
			dof_tile_b[tile] = float2(min_near, max_abs);
			is_active = (max_abs >= 0.5) || (max(-min_near, 0.0) >= 0.5);
		}
		// Wave-ballot compaction of out-of-focus tiles into indirect worklist.
		uint wave_count = WaveActiveCountBits(is_active);
		if (wave_count > 0u) {
			uint prefix = WavePrefixCountBits(is_active);
			uint base = 0u;
			if (WaveIsFirstLane()) {
				InterlockedAdd(tile_indirect[0], wave_count, base);
			}
			base = WaveReadLaneFirst(base);
			if (is_active) {
				active_tiles[base + prefix] = uint(tile.x) | (uint(tile.y) << 16u);
			}
		}
		return;
	}

	// Mode 2: Half-res 32-tap Vogel-disk gather via DispatchIndirect over active tiles.
	uint packed_tile = active_tiles[gid.x];
	int2 tile_xy = int2(int(packed_tile & 0xffffu), int(packed_tile >> 16u));
	int2 half_px = tile_xy * 16 + int2(gtid.xy);
	if (half_px.x >= half_size.x || half_px.y >= half_size.y) {
		return;
	}
	bool premultiplied = (pc.flags & 1u) != 0u;
	int2 pixel = min(half_px * 2, full_size - 1);
	float2 uv = (float2(pixel) + 0.5) / float2(full_size);
	float4 center_sample = hdr_texture.SampleLevel(uv, 0.0);
	float3 center_premult = premultiplied
		? max(center_sample.rgb, 0.0)
		: max(center_sample.rgb, 0.0) * center_sample.a;
	float3 center_linear = (premultiplied && center_sample.a > 1e-4)
		? (center_premult / center_sample.a)
		: max(center_sample.rgb, 0.0);

	float2 tile_bounds = dof_tile_b[tile_xy];
	float max_near_r = max(-tile_bounds.x, 0.0);
	// In-focus tile fast path: Mode 0 already wrote `dof_coc[half_px]` with
	// `abs(coc) < 0.5`, so skip full-res depth loads and CoC math entirely.
	if (tile_bounds.y < 0.5 && max_near_r < 0.5) {
		dof_result[half_px] = float4(center_linear, center_sample.a);
		return;
	}

	float center_depth = dof_depth_at(pixel, full_size);
	float center_coc = dof_signed_coc(center_depth);
	float search_r = max(abs(center_coc), max_near_r);
	dof_coc[half_px] = float2(center_coc, search_r);
	if (search_r < 0.5) {
		dof_result[half_px] = float4(center_linear, center_sample.a);
		return;
	}

	float blades = scene_lights.dof_params.w;
	bool has_blades = blades >= 3.0;
	float sector = has_blades ? (6.2831853 / blades) : 1.0;
	float inv_sector = has_blades ? (blades * 0.15915494309) : 0.0;
	float half_sector = 0.5 * sector;
	float cos_half_sector = has_blades ? cos(half_sector) : 1.0;
	float base_angle = (spatial_dither(uint2(half_px)) + 0.5) * 6.2831853;
	float4 bg_accum = float4(center_premult, center_sample.a);
	float bg_w = 1.0;
	float4 fg_accum = float4(0.0);
	float fg_w = 0.0;
	if (center_coc < -0.5) {
		fg_accum = float4(center_premult, center_sample.a);
		fg_w = 1.0;
	}

	const int DOF_TAPS = 32;
	float2 inv_size = 1.0 / float2(full_size);
	for (int i = 0; i < DOF_TAPS; ++i) {
		float frac_r = sqrt((float(i) + 0.5) / float(DOF_TAPS));
		float angle = base_angle + float(i) * 2.39996323;
		float poly = 1.0;
		if (has_blades) {
			float wrapped = angle - floor(angle * inv_sector) * sector - half_sector;
			poly = cos_half_sector / max(cos(wrapped), 0.25);
		}
		float2 offset_px = float2(cos(angle), sin(angle)) * (frac_r * search_r * poly);
		float r_px = length(offset_px);
		int2 tap_px = clamp(pixel + int2(round(offset_px)), int2(0, 0), full_size - 1);
		float2 tap_uv = (float2(tap_px) + 0.5) * inv_size;
		float tap_depth = dof_depth_at(tap_px, full_size);
		float tap_coc = dof_signed_coc(tap_depth);
		float abs_tap = abs(tap_coc);
		float4 tap_hdr = hdr_texture.SampleLevel(tap_uv, 0.0);
		float3 tap_premult = premultiplied
			? max(tap_hdr.rgb, 0.0)
			: max(tap_hdr.rgb, 0.0) * tap_hdr.a;

		if (tap_coc < -0.25 && tap_depth >= center_depth - 1e-4) {
			float nw = smoothstep(r_px - 0.75, r_px + 0.75, abs_tap);
			fg_accum += float4(tap_premult, tap_hdr.a) * nw;
			fg_w += nw;
		}
		if (center_depth <= 0.0 || tap_coc >= center_coc - 0.5) {
			float eff_r = center_depth <= 0.0 ? abs_tap : min(abs_tap, abs(center_coc));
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
	dof_result[half_px] = float4(out_rgb, out_a);
}
