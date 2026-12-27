// Unified Half-Resolution Temporal Reprojection & Denoising Compute Shader (Wave 4A).
//
// Single-dispatch temporal filter for BOTH SSAO/SSGI (`ss_a`) and Hi-Z SSR
// (`ssr_add`, `ssr_replace`) using:
//   1. Single-matrix clip-space reprojection (`inv_cur_vp * prev_vp`)
//   2. Linear view-depth disocclusion rejection against previous half-res depth
//   3. Cooperative 10x10 groupshared tile 3x3 neighborhood variance clamping
//      (Salvi / UE5 Lumen temporal clamping: zero ghosting on moving objects/camera)
//
// Outputs directly into the current persistent ping-pong history bank, which
// `scene_post.frag.slang` samples directly with zero extra copy pass.

struct TemporalDenoisePush {
	row_major float4x4 reproject_vp; // 0..64: inv_cur_vp * prev_vp
	uint  full_width;                // 64..68
	uint  full_height;               // 68..72
	uint  half_width;                // 72..76
	uint  half_height;               // 76..80
	uint  flags;                     // 80..84: bit 0=do_ss, bit 1=do_ssr, bit 2=reset_ss, bit 3=reset_ssr, bit 4=has_mv
	float projection_zz;             // 84..88
	float projection_tz;             // 88..92
	float projection_zw;             // 92..96
	float projection_tw;             // 96..100
	float ss_alpha;                  // 100..104
	float ssr_alpha;                 // 104..108
	float jitter_u;                  // 108..112
	float jitter_v;                  // 112..116
};

[[vk::push_constant]] TemporalDenoisePush pc;

[[vk::binding(0, 0)]]  Texture2D<float>    scene_depth;
[[vk::binding(1, 0)]]  Texture2D<float4>   cur_ss;
[[vk::binding(2, 0)]]  Texture2D<float4>   cur_ssr_add;
[[vk::binding(3, 0)]]  Texture2D<float4>   cur_ssr_rep;
[[vk::binding(4, 0)]]  Sampler2D           prev_depth;
[[vk::binding(5, 0)]]  Sampler2D           prev_ss;
[[vk::binding(6, 0)]]  Sampler2D           prev_ssr_add;
[[vk::binding(7, 0)]]  Sampler2D           prev_ssr_rep;
[[vk::binding(8, 0)]]  RWTexture2D<float>  out_depth;
[[vk::binding(9, 0)]]  RWTexture2D<float4> out_ss;
[[vk::binding(10, 0)]] RWTexture2D<float4> out_ssr_add;
[[vk::binding(11, 0)]] RWTexture2D<float4> out_ssr_rep;
[[vk::binding(12, 0)]] Texture2D<float2>   motion_vectors;

groupshared float4 s_tile_a[10][10];
groupshared float4 s_tile_b[10][10];

float linear_view_z(float depth) {
	float z = fma(-depth, pc.projection_tw, pc.projection_tz)
		/ fma(depth, pc.projection_zw, -pc.projection_zz);
	return abs(z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
	int2 half_size = int2(int(pc.half_width), int(pc.half_height));
	int2 full_size = int2(int(pc.full_width), int(pc.full_height));
	int2 p = int2(tid.xy);
	bool in_bounds = p.x < half_size.x && p.y < half_size.y;

	bool do_ss     = (pc.flags & 1u) != 0u;
	bool do_ssr    = (pc.flags & 2u) != 0u;
	bool reset_ss  = (pc.flags & 4u) != 0u;
	bool reset_ssr = (pc.flags & 8u) != 0u;
	bool has_mv    = (pc.flags & 16u) != 0u;

	// Compute current linear depth & previous-frame reprojection ONCE for both SS and SSR.
	float2 prev_uv = float2(-1.0, -1.0);
	bool history_valid = false;
	if (in_bounds) {
		int2 full_px = min(p * 2, full_size - 1);
		float d = scene_depth.Load(int3(full_px, 0));
		if (d <= 0.0) {
			out_depth[p] = 0.0;
		} else {
			float cur_z = linear_view_z(d);
			out_depth[p] = cur_z;
			if (!reset_ss || !reset_ssr) {
				float2 uv = (float2(full_px) + 0.5) / float2(full_size);
				bool used_mv = false;
				float expected_z = cur_z;
				bool have_prev = false;
				if (has_mv) {
					float2 mv_raw = motion_vectors.Load(int3(full_px, 0));
					if (mv_raw.x > -2.0 && isfinite(mv_raw.x) && isfinite(mv_raw.y)) {
						prev_uv = uv + mv_raw + float2(pc.jitter_u, pc.jitter_v);
						have_prev = all(prev_uv >= 0.0) && all(prev_uv <= 1.0);
						used_mv = true;
					}
				}
				if (!used_mv) {
					float2 ndc = uv * 2.0 - 1.0;
					float4 prev_clip = mul(float4(ndc.x, ndc.y, d, 1.0), pc.reproject_vp);
					if (abs(prev_clip.w) > 1e-6) {
						float3 prev_ndc = prev_clip.xyz / prev_clip.w;
						prev_uv = prev_ndc.xy * 0.5 + 0.5;
						if (all(prev_uv >= 0.0) && all(prev_uv <= 1.0) && prev_ndc.z > 0.0 && prev_ndc.z <= 1.0) {
							expected_z = linear_view_z(prev_ndc.z);
							have_prev = true;
						}
					}
				}
				if (have_prev) {
					// Check nearest 2x2 previous depths to avoid false disocclusion at edges.
					float2 prev_texel = prev_uv * float2(half_size) - 0.5;
					int2 pbase = int2(floor(prev_texel));
					float2 inv_half = rcp(float2(half_size));
					float min_rel = 1e9;
					[unroll] for (int dy = 0; dy <= 1; ++dy) {
						[unroll] for (int dx = 0; dx <= 1; ++dx) {
							int2 sp = clamp(pbase + int2(dx, dy), int2(0, 0), half_size - 1);
							float pz = prev_depth.SampleLevel((float2(sp) + 0.5) * inv_half, 0.0).r;
							if (pz > 0.0) {
								float rel = abs(pz - expected_z) / max(expected_z, 0.05);
								min_rel = min(min_rel, rel);
							}
						}
					}
					history_valid = min_rel < (used_mv ? 0.12 : 0.06);
				}
			}
		}
	}

	int2 tile_origin = int2(gid.xy) * 8 - int2(1, 1);
	uint flat_l = gtid.y * 8u + gtid.x;

	// ── Pass 1: Temporal SSAO + SSGI denoising ─────────────────────────────────
	if (do_ss) {
		// Cooperatively load 10x10 tile (100 texels across 64 threads -> <= 2 loads/thread).
		for (uint idx = flat_l; idx < 100u; idx += 64u) {
			uint ty = idx / 10u;
			uint tx = idx - ty * 10u;
			int2 sp = clamp(tile_origin + int2(int(tx), int(ty)), int2(0, 0), half_size - 1);
			s_tile_a[ty][tx] = cur_ss.Load(int3(sp, 0));
		}
		GroupMemoryBarrierWithGroupSync();

		if (in_bounds) {
			uint lx = gtid.x + 1u;
			uint ly = gtid.y + 1u;
			float4 cur = s_tile_a[ly][lx];
			if (!reset_ss && history_valid) {
				float4 m1 = float4(0.0);
				float4 m2 = float4(0.0);
				[unroll] for (int oy = -1; oy <= 1; ++oy) {
					[unroll] for (int ox = -1; ox <= 1; ++ox) {
						float4 s = s_tile_a[int(ly) + oy][int(lx) + ox];
						m1 += s;
						m2 += s * s;
					}
				}
				m1 *= (1.0 / 9.0);
				m2 *= (1.0 / 9.0);
				float4 sigma = sqrt(max(m2 - m1 * m1, float4(0.0)));
				float4 cmin = max(m1 - sigma * 1.25, float4(0.0));
				float4 cmax = m1 + sigma * 1.25;
				float4 hist = clamp(prev_ss.SampleLevel(prev_uv, 0.0), cmin, cmax);
				out_ss[p] = lerp(hist, cur, pc.ss_alpha);
			} else {
				out_ss[p] = cur;
			}
		}
		GroupMemoryBarrierWithGroupSync();
	}

	// ── Pass 2: Temporal Hi-Z SSR denoising ────────────────────────────────────
	if (do_ssr) {
		for (uint idx = flat_l; idx < 100u; idx += 64u) {
			uint ty = idx / 10u;
			uint tx = idx - ty * 10u;
			int2 sp = clamp(tile_origin + int2(int(tx), int(ty)), int2(0, 0), half_size - 1);
			s_tile_a[ty][tx] = cur_ssr_add.Load(int3(sp, 0));
			s_tile_b[ty][tx] = cur_ssr_rep.Load(int3(sp, 0));
		}
		GroupMemoryBarrierWithGroupSync();

		if (in_bounds) {
			uint lx = gtid.x + 1u;
			uint ly = gtid.y + 1u;
			float4 cur_add = s_tile_a[ly][lx];
			float4 cur_rep = s_tile_b[ly][lx];
			if (!reset_ssr && history_valid) {
				float4 a1 = float4(0.0), a2 = float4(0.0);
				float4 r1 = float4(0.0), r2 = float4(0.0);
				[unroll] for (int oy = -1; oy <= 1; ++oy) {
					[unroll] for (int ox = -1; ox <= 1; ++ox) {
						float4 sa = s_tile_a[int(ly) + oy][int(lx) + ox];
						float4 sr = s_tile_b[int(ly) + oy][int(lx) + ox];
						a1 += sa; a2 += sa * sa;
						r1 += sr; r2 += sr * sr;
					}
				}
				a1 *= (1.0 / 9.0); a2 *= (1.0 / 9.0);
				r1 *= (1.0 / 9.0); r2 *= (1.0 / 9.0);
				float4 sig_a = sqrt(max(a2 - a1 * a1, float4(0.0)));
				float4 sig_r = sqrt(max(r2 - r1 * r1, float4(0.0)));
				float4 hist_a = clamp(prev_ssr_add.SampleLevel(prev_uv, 0.0), a1 - sig_a * 1.5, a1 + sig_a * 1.5);
				float4 hist_r = clamp(prev_ssr_rep.SampleLevel(prev_uv, 0.0), max(r1 - sig_r * 1.5, float4(0.0)), r1 + sig_r * 1.5);
				out_ssr_add[p] = lerp(hist_a, cur_add, pc.ssr_alpha);
				out_ssr_rep[p] = max(lerp(hist_r, cur_rep, pc.ssr_alpha), float4(0.0));
			} else {
				out_ssr_add[p] = cur_add;
				out_ssr_rep[p] = max(cur_rep, float4(0.0));
			}
		}
	}
}
