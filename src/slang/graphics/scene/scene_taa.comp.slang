// Full-Resolution Halton-Jittered Temporal Anti-Aliasing (TAA) Compute Shader (Wave 4B).
//
// UE5-grade single-dispatch TAA with:
//   1. Cooperative 10x10 groupshared color + depth staging (<= 2 loads/thread, 2 KiB LDS)
//   2. 3x3 closest-depth foreground velocity dilation (clean moving silhouettes)
//   3. Unjittered clip-space reprojection (`inv_cur_unjit_vp * prev_unjit_vp`)
//   4. 5-tap Catmull-Rom bicubic history sampling (sharp sub-pixel detail)
//   5. YCoCg variance-clipped ray-to-AABB history clamping (Karis / Salvi: zero ghosting)
//   6. Motion-adaptive blend + non-feedback contrast-adaptive sharpening (CAS) directly
//      into the display attachment while storing unsharpened RGBA16F history.

struct TaaPush {
	row_major float4x4 reproject_vp; // 0..64: inv_cur_unjit_vp * prev_unjit_vp
	uint  width;                     // 64..68
	uint  height;                    // 68..72
	uint  flags;                     // 72..76: bit 0=reset_history, bit 1=sharpen, bit 2=has_motion_vectors
	float min_alpha;                 // 76..80: static convergence weight (e.g. 0.08)
	float max_alpha;                 // 80..84: motion responsive weight (e.g. 0.22)
	float sharp_strength;            // 84..88: CAS display sharpening (e.g. 0.15)
	float jitter_u;                  // 88..92
	float jitter_v;                  // 92..96
};

[[vk::push_constant]] TaaPush pc;

[[vk::binding(0, 0)]] Texture2D<float4>   cur_color;
[[vk::binding(1, 0)]] Texture2D<float>    scene_depth;
[[vk::binding(2, 0)]] Sampler2D           prev_history;
[[vk::binding(3, 0)]] RWTexture2D<float4> out_history;
[[vk::binding(4, 0)]] RWTexture2D<float4> out_color;
[[vk::binding(5, 0)]] Texture2D<float2>   motion_vectors;

groupshared float4 s_cur[10][10];
groupshared float  s_depth[10][10];

float3 rgb_to_ycocg(float3 c) {
	float co = c.r - c.b;
	float t  = c.b + co * 0.5;
	float cg = c.g - t;
	float y  = t + cg * 0.5;
	return float3(y, co, cg);
}

float3 ycocg_to_rgb(float3 c) {
	float t = c.x - c.z * 0.5;
	float g = c.z + t;
	float b = t - c.y * 0.5;
	float r = b + c.y;
	return float3(r, g, b);
}

// Exact ray-to-AABB intersection (Playdead INSIDE / Karis): avoids corner
// clamping artifacts and cuts high-contrast specular shimmer.
float3 clip_aabb(float3 aabb_min, float3 aabb_max, float3 q) {
	float3 p_clip = 0.5 * (aabb_max + aabb_min);
	float3 e_clip = 0.5 * (aabb_max - aabb_min) + 1e-5;
	float3 v_clip = q - p_clip;
	float3 v_unit = v_clip / e_clip;
	float3 a_unit = abs(v_unit);
	float ma_unit = max(a_unit.x, max(a_unit.y, a_unit.z));
	if (ma_unit > 1.0) {
		return p_clip + v_clip / ma_unit;
	}
	return q;
}

// 5-tap Catmull-Rom bicubic history lookup (Jimenez / UE5 BicubicTexture2DSample).
float4 sample_catmull_rom_5(float2 uv, float2 tex_size, float2 inv_size) {
	float2 pos = uv * tex_size;
	float2 center = floor(pos - 0.5) + 0.5;
	float2 f = pos - center;
	float2 f2 = f * f;
	float2 f3 = f2 * f;

	float2 w0 = f2 - 0.5 * (f3 + f);
	float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
	float2 w3 = 0.5 * (f3 - f2);
	float2 w2 = 1.0 - w0 - w1 - w3;

	float2 w12 = w1 + w2;
	float2 tc0  = (center - 1.0) * inv_size;
	float2 tc3  = (center + 2.0) * inv_size;
	float2 tc12 = (center + w2 / max(w12, float2(1e-5))) * inv_size;

	float2 lo = 0.5 * inv_size;
	float2 hi = 1.0 - lo;
	tc0  = clamp(tc0, lo, hi);
	tc3  = clamp(tc3, lo, hi);
	tc12 = clamp(tc12, lo, hi);

	float w_top = w12.x * w0.y;
	float w_lft = w0.x  * w12.y;
	float w_mid = w12.x * w12.y;
	float w_rgt = w3.x  * w12.y;
	float w_bot = w12.x * w3.y;

	float4 s = prev_history.SampleLevel(float2(tc12.x, tc0.y),  0.0) * w_top
	         + prev_history.SampleLevel(float2(tc0.x,  tc12.y), 0.0) * w_lft
	         + prev_history.SampleLevel(float2(tc12.x, tc12.y), 0.0) * w_mid
	         + prev_history.SampleLevel(float2(tc3.x,  tc12.y), 0.0) * w_rgt
	         + prev_history.SampleLevel(float2(tc12.x, tc3.y),  0.0) * w_bot;
	float w_sum = w_top + w_lft + w_mid + w_rgt + w_bot;
	return max(s / max(w_sum, 1e-5), float4(0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
	int2 size = int2(int(pc.width), int(pc.height));
	int2 p = int2(tid.xy);
	int2 tile_origin = int2(gid.xy) * 8 - int2(1, 1);
	uint flat_l = gtid.y * 8u + gtid.x;

	// Cooperatively stage 10x10 color + depth tile into LDS (<= 2 loads/thread).
	for (uint idx = flat_l; idx < 100u; idx += 64u) {
		uint ty = idx / 10u;
		uint tx = idx - ty * 10u;
		int2 sp = clamp(tile_origin + int2(int(tx), int(ty)), int2(0, 0), size - 1);
		s_cur[ty][tx]   = cur_color.Load(int3(sp, 0));
		s_depth[ty][tx] = scene_depth.Load(int3(sp, 0));
	}
	GroupMemoryBarrierWithGroupSync();

	if (p.x >= size.x || p.y >= size.y) {
		return;
	}

	uint lx = gtid.x + 1u;
	uint ly = gtid.y + 1u;
	float4 cur = s_cur[ly][lx];
	bool reset_history = (pc.flags & 1u) != 0u;
	bool sharpen       = (pc.flags & 2u) != 0u;
	bool has_mv        = (pc.flags & 4u) != 0u;

	// Gather 3x3 neighborhood stats in YCoCg + closest depth for velocity dilation.
	float3 m1 = float3(0.0);
	float3 m2 = float3(0.0);
	float3 y_min = float3(1e9);
	float3 y_max = float3(-1e9);
	float3 rgb_min = float3(1e9);
	float3 rgb_max = float3(-1e9);
	float best_d = s_depth[ly][lx];
	int2 best_off = int2(0, 0);

	[unroll] for (int oy = -1; oy <= 1; ++oy) {
		[unroll] for (int ox = -1; ox <= 1; ++ox) {
			float3 sc = s_cur[int(ly) + oy][int(lx) + ox].rgb;
			rgb_min = min(rgb_min, sc);
			rgb_max = max(rgb_max, sc);
			float3 ycc = rgb_to_ycocg(sc);
			m1 += ycc;
			m2 += ycc * ycc;
			y_min = min(y_min, ycc);
			y_max = max(y_max, ycc);
			float sd = s_depth[int(ly) + oy][int(lx) + ox];
			if (sd > best_d) {
				best_d = sd;
				best_off = int2(ox, oy);
			}
		}
	}

	float4 resolved = cur;
	if (!reset_history) {
		float2 tex_size = float2(size);
		float2 inv_size = rcp(tex_size);
		float2 cur_uv = (float2(p) + 0.5) * inv_size;
		int2 vel_px = clamp(p + best_off, int2(0, 0), size - 1);
		bool got_vel = false;
		float2 velocity = float2(0.0);
		if (has_mv) {
			float2 mv_raw = motion_vectors.Load(int3(vel_px, 0));
			if (mv_raw.x > -2.0 && isfinite(mv_raw.x) && isfinite(mv_raw.y)) {
				velocity = mv_raw + float2(pc.jitter_u, pc.jitter_v);
				got_vel = true;
			}
		}
		if (!got_vel) {
			float2 vel_uv = (float2(vel_px) + 0.5) * inv_size;
			float2 vel_ndc = vel_uv * 2.0 - 1.0;
			float4 prev_clip = mul(float4(vel_ndc.x, vel_ndc.y, best_d, 1.0), pc.reproject_vp);
			if (abs(prev_clip.w) > 1e-6) {
				float2 prev_vel_uv = (prev_clip.xy / prev_clip.w) * 0.5 + 0.5;
				velocity = prev_vel_uv - vel_uv;
				got_vel = true;
			}
		}
		if (got_vel) {
			float2 prev_uv = cur_uv + velocity;
			if (all(prev_uv >= 0.0) && all(prev_uv <= 1.0)) {
				float vel_px = length(velocity * tex_size);
				float4 hist = sample_catmull_rom_5(prev_uv, tex_size, inv_size);

				m1 *= (1.0 / 9.0);
				m2 *= (1.0 / 9.0);
				float3 sigma = sqrt(max(m2 - m1 * m1, float3(0.0)));
				// Tighten variance box under motion to suppress ghosting while
				// keeping static convergence rock-solid.
				float gamma = lerp(1.25, 0.90, saturate(vel_px * 0.25));
				float3 box_min = max(y_min, m1 - sigma * gamma);
				float3 box_max = min(y_max, m1 + sigma * gamma);

				float3 hist_ycc = clip_aabb(box_min, box_max, rgb_to_ycocg(hist.rgb));
				float3 hist_rgb = max(ycocg_to_rgb(hist_ycc), float3(0.0));

				float alpha = lerp(pc.min_alpha, pc.max_alpha, saturate(vel_px * 0.25));
				// Extra stability for sub-pixel luma flicker when camera is nearly still.
				float luma_diff = abs(hist_ycc.x - rgb_to_ycocg(cur.rgb).x);
				float luma_max = max(max(hist_ycc.x, rgb_to_ycocg(cur.rgb).x), 0.2);
				float contrast_factor = saturate(luma_diff / luma_max);
				alpha = lerp(alpha, max(alpha, 0.16), contrast_factor * saturate(vel_px * 0.5));

				resolved = float4(lerp(hist_rgb, cur.rgb, alpha), lerp(hist.a, cur.a, alpha));
			}
		}
	}

	// Store UNSHARPENED TAA result to persistent RGBA16F history (never feed
	// sharpening back into temporal accumulation).
	out_history[p] = resolved;

	// Optional non-feedback FidelityFX-style Contrast-Adaptive Sharpening (CAS)
	// directly on the display output, clamped to local 3x3 min/max (zero ringing).
	float3 display_rgb = resolved.rgb;
	if (sharpen && pc.sharp_strength > 0.0) {
		float3 n = s_cur[ly - 1u][lx].rgb;
		float3 s = s_cur[ly + 1u][lx].rgb;
		float3 w = s_cur[ly][lx - 1u].rgb;
		float3 e = s_cur[ly][lx + 1u].rgb;
		float3 mn4 = min(cur.rgb, min(min(n, s), min(w, e)));
		float3 mx4 = max(cur.rgb, max(max(n, s), max(w, e)));
		float3 amp = sqrt(saturate(min(mn4, 1.0 - mx4) * rcp(max(mx4, float3(1e-4)))));
		float3 detail = cur.rgb - 0.25 * (n + s + w + e);
		display_rgb = clamp(display_rgb + detail * (amp * pc.sharp_strength), rgb_min, rgb_max);
	}

	out_color[p] = float4(saturate(display_rgb), saturate(resolved.a));
}
