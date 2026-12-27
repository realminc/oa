// GPU Compute Tier 3 World-Space GI Probe Baker (DDGI-style 6-face Ambient Cube
// with Chebyshev depth visibility, flat BVH traversal, and iterative multi-bounce).
//
// 1 workgroup of 64 threads per probe:
//   mode == 0 : Pass 1 — Fibonacci-sphere BVH ray trace, direct dir/point/spot
//               shadow rays + emissive + sky visibility + depth moments,
//               groupshared reduction, optional temporal hysteresis blend.
//   mode == 1 : Pass 2..=bounces — Zero-BVH-trace multi-bounce + occluded sky
//               bounce (sampling GPU SH9 `env_sh` or hemisphere fallback) from
//               previous bounce atlas, groupshared reduction, accumulate into
//               `atlas_out` and write delta into `atlas_next`.
//   mode == 2 : Final sky-occlusion strength modulation on `atlas_out`.

struct GiBvhNode {
	float3 bmin;
	uint left_or_first;
	float3 bmax;
	uint count;
};

struct GiGpuTri {
	float4 v0_ds;        // xyz = v0, w > 0.5 => double_sided
	float4 e1_pad;       // xyz = e1
	float4 e2_pad;       // xyz = e2
	float4 normal_pad;   // xyz = unit face normal
	float4 albedo_pad;   // xyz = diffuse albedo
	float4 emission_pad; // xyz = linear emission
};

struct GiRayHit {
	float4 dir_t;    // xyz = ray dir, w = hit t
	uint tri_index;  // 0xffffffff = sky miss
	uint flags;      // bit 0: shadeable, bit 1: front_face
	uint _pad0;
	uint _pad1;
};

struct GiFaceWeights {
	float4 w0; // faces 0..3
	float4 w1; // faces 4..5, pad, pad
};

struct GiDirLight {
	float3 direction;
	float intensity;
	float3 color;
	float _pad;
};

struct GiPointLight {
	float3 position;
	float intensity;
	float3 color;
	float radius;
};

struct GiSpotLight {
	float3 position;
	float intensity;
	float3 color;
	float radius;
	float3 direction;
	float cone_inner_cos;
	float cone_outer_cos;
	float _pad0;
	float2 _pad1;
};

struct GiBakeParams {
	float4 grid_min;      // xyz = grid min, w = shadow_eps
	float4 cell_size;     // xyz = cell size, w = max_moment_dist
	float4 inv_cell_size; // xyz = 1/cell_size, w = diffuse_boost
	uint4 dims_rays;      // xyz = dims (nx, ny, nz), w = rays_per_probe
	uint4 counts;         // x = dir_count, y = point_count, z = spot_count, w = env_mode (0 none, 1 hemi, 2 sh9)
	float4 env_sky;       // rgb = sky color, w = ambient_scale
	float4 env_ground;    // rgb = ground color, w = sky_occlusion
	float4 env_temporal;  // x = dome_rotation_rad, y = temporal_alpha (1.0 = full replace), z = stride, w = phase
	GiDirLight directional[8];
	GiPointLight point[16];
	GiSpotLight spot[8];
};

struct GiProbePush {
	uint mode;
	uint pass_index;
	uint total_bounces;
	uint _pad;
};

[[vk::push_constant]] GiProbePush pc;
[[vk::binding(0, 0)]] ConstantBuffer<GiBakeParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<GiBvhNode> bvh_nodes;
[[vk::binding(2, 0)]] StructuredBuffer<uint> bvh_indices;
[[vk::binding(3, 0)]] StructuredBuffer<GiGpuTri> bvh_tris;
[[vk::binding(4, 0)]] StructuredBuffer<float4> env_sh;
[[vk::binding(5, 0)]] RWStructuredBuffer<GiRayHit> ray_hits;
[[vk::binding(6, 0)]] RWStructuredBuffer<GiFaceWeights> face_weights;
[[vk::binding(7, 0)]] RWTexture2D<float4> atlas_out;
[[vk::binding(8, 0)]] RWTexture2D<float4> atlas_prev;
[[vk::binding(9, 0)]] RWTexture2D<float4> atlas_next;

static const float PI = 3.14159265359;
static const float INV_PI = 0.31830988618;
static const float GOLDEN_ANGLE = 2.399963229728653;
static const uint PROBE_TEXELS = 7u;
static const float SECONDARY_BOUNCE_GAIN = 0.85;

// Subgroup-reduced scratch (up to 16 waves for 64 threads with subgroup >= 4).
groupshared float4 s_face[6][16];
groupshared float s_face_w[6][16];
groupshared float s_dist[16];
groupshared float s_dist_sq[16];
groupshared uint s_back_hits[16];

float probe_hash(uint ix, uint iy, uint iz) {
	uint h = ix * 374761393u + iy * 668265263u + iz * 2147483647u;
	h = (h ^ (h >> 13u)) * 1274126177u;
	h = h ^ (h >> 16u);
	return float(h & 0x00ffffffu) / float(0x01000000u);
}

float3 fibonacci_dir(uint i, uint n, float sin_y, float cos_y) {
	float y = 1.0 - (2.0 * (float(i) + 0.5)) / float(n);
	float r = sqrt(max(0.0, 1.0 - y * y));
	float theta = GOLDEN_ANGLE * float(i);
	float bx = cos(theta) * r;
	float bz = sin(theta) * r;
	return float3(bx * cos_y - bz * sin_y, y, bx * sin_y + bz * cos_y);
}

float3 safe_inv_dir(float3 d) {
	return float3(
		abs(d.x) > 1e-12 ? rcp(d.x) : (d.x >= 0.0 ? 1e12 : -1e12),
		abs(d.y) > 1e-12 ? rcp(d.y) : (d.y >= 0.0 ? 1e12 : -1e12),
		abs(d.z) > 1e-12 ? rcp(d.z) : (d.z >= 0.0 ? 1e12 : -1e12)
	);
}

bool aabb_hit(float3 bmin, float3 bmax, float3 origin, float3 inv_dir, float t_min, float t_max, out float out_t) {
	float3 t0 = (bmin - origin) * inv_dir;
	float3 t1 = (bmax - origin) * inv_dir;
	float3 tmin_v = min(t0, t1);
	float3 tmax_v = max(t0, t1);
	float tmin = max(t_min, max(tmin_v.x, max(tmin_v.y, tmin_v.z)));
	float tmax = min(t_max, min(tmax_v.x, min(tmax_v.y, tmax_v.z)));
	out_t = tmin;
	return tmax >= tmin;
}

bool intersect_tri(float3 origin, float3 dir, GiGpuTri tri, float t_min, float t_max, out float out_t, out bool front_face) {
	float3 pvec = cross(dir, tri.e2_pad.xyz);
	float det = dot(tri.e1_pad.xyz, pvec);
	if (abs(det) <= 1e-9) {
		out_t = t_max;
		front_face = true;
		return false;
	}
	float inv_det = rcp(det);
	float3 tvec = origin - tri.v0_ds.xyz;
	float u = dot(tvec, pvec) * inv_det;
	if (u < -1e-6 || u > 1.0 + 1e-6) {
		out_t = t_max;
		front_face = true;
		return false;
	}
	float3 qvec = cross(tvec, tri.e1_pad.xyz);
	float v = dot(dir, qvec) * inv_det;
	if (v < -1e-6 || u + v > 1.0 + 1e-6) {
		out_t = t_max;
		front_face = true;
		return false;
	}
	float t = dot(tri.e2_pad.xyz, qvec) * inv_det;
	if (t < t_min || t > t_max) {
		out_t = t_max;
		front_face = true;
		return false;
	}
	out_t = t;
	front_face = det > 0.0;
	return true;
}

bool bvh_intersect(float3 origin, float3 dir, float t_min, float t_max, out uint hit_tri, out float hit_t, out bool hit_front) {
	hit_tri = 0xffffffffu;
	hit_t = t_max;
	hit_front = true;
	float3 inv_dir = safe_inv_dir(dir);
	float root_t;
	if (!aabb_hit(bvh_nodes[0].bmin, bvh_nodes[0].bmax, origin, inv_dir, t_min, hit_t, root_t)) {
		return false;
	}
	uint stack[32];
	uint sp = 1u;
	stack[0] = 0u;
	while (sp > 0u) {
		sp -= 1u;
		GiBvhNode node = bvh_nodes[stack[sp]];
		if (node.count > 0u) {
			uint first = node.left_or_first;
			uint end = first + node.count;
			for (uint k = first; k < end; ++k) {
				uint ti = bvh_indices[k];
				float t;
				bool ff;
				if (intersect_tri(origin, dir, bvh_tris[ti], t_min, hit_t, t, ff)) {
					hit_t = t;
					hit_tri = ti;
					hit_front = ff;
				}
			}
		} else {
			uint left_idx = node.left_or_first;
			uint right_idx = left_idx + 1u;
			float tl, tr;
			bool hl = aabb_hit(bvh_nodes[left_idx].bmin, bvh_nodes[left_idx].bmax, origin, inv_dir, t_min, hit_t, tl);
			bool hr = aabb_hit(bvh_nodes[right_idx].bmin, bvh_nodes[right_idx].bmax, origin, inv_dir, t_min, hit_t, tr);
			if (hl && hr) {
				uint near_c = tl <= tr ? left_idx : right_idx;
				uint far_c = tl <= tr ? right_idx : left_idx;
				if (sp + 2u <= 32u) {
					stack[sp] = far_c;
					stack[sp + 1u] = near_c;
					sp += 2u;
				}
			} else if (hl && sp < 32u) {
				stack[sp] = left_idx;
				sp += 1u;
			} else if (hr && sp < 32u) {
				stack[sp] = right_idx;
				sp += 1u;
			}
		}
	}
	return hit_tri != 0xffffffffu;
}

bool bvh_occluded(float3 origin, float3 dir, float t_min, float t_max) {
	float3 inv_dir = safe_inv_dir(dir);
	float root_t;
	if (!aabb_hit(bvh_nodes[0].bmin, bvh_nodes[0].bmax, origin, inv_dir, t_min, t_max, root_t)) {
		return false;
	}
	uint stack[32];
	uint sp = 1u;
	stack[0] = 0u;
	while (sp > 0u) {
		sp -= 1u;
		GiBvhNode node = bvh_nodes[stack[sp]];
		if (node.count > 0u) {
			uint first = node.left_or_first;
			uint end = first + node.count;
			for (uint k = first; k < end; ++k) {
				float t;
				bool ff;
				if (intersect_tri(origin, dir, bvh_tris[bvh_indices[k]], t_min, t_max, t, ff)) {
					return true;
				}
			}
		} else {
			uint left_idx = node.left_or_first;
			uint right_idx = left_idx + 1u;
			float tl, tr;
			if (aabb_hit(bvh_nodes[left_idx].bmin, bvh_nodes[left_idx].bmax, origin, inv_dir, t_min, t_max, tl) && sp < 32u) {
				stack[sp] = left_idx;
				sp += 1u;
			}
			if (aabb_hit(bvh_nodes[right_idx].bmin, bvh_nodes[right_idx].bmax, origin, inv_dir, t_min, t_max, tr) && sp < 32u) {
				stack[sp] = right_idx;
				sp += 1u;
			}
		}
	}
	return false;
}

float point_attenuation(float dist_sq, float radius) {
	if (radius <= 0.0) {
		return rcp(dist_sq + 1.0);
	}
	float r2 = radius * radius;
	float ratio = dist_sq / max(r2, 1e-8);
	float w = saturate(1.0 - ratio * ratio);
	float soft_sq = max(r2 * 0.015, 1e-6);
	return (w * w) / (dist_sq + soft_sq);
}

float3 boosted_albedo(float3 albedo, float boost) {
	float max_albedo = boost > 1.0 ? 0.95 : 1.0;
	return clamp(albedo * boost, float3(0.0), float3(max_albedo));
}

float3 eval_sky_irradiance(float3 n) {
	float scale = params.env_sky.w;
	if (scale <= 0.0 || params.counts.w == 0u) {
		return float3(0.0);
	}
	if (params.counts.w == 1u) {
		float t = saturate(0.5 + (1.0 / 3.0) * n.y);
		return lerp(params.env_ground.rgb, params.env_sky.rgb, t) * scale;
	}
	// Rotate normal by dome yaw around +Y to match dome_sample / ibl_diffuse.
	float rot = params.env_temporal.x;
	float c = cos(rot);
	float s = sin(rot);
	float3 rn = float3(n.x * c - n.z * s, n.y, n.x * s + n.z * c);
	float3 irrad =
		env_sh[0].rgb * 0.28209479
		+ env_sh[1].rgb * (0.48860251 * rn.y)
		+ env_sh[2].rgb * (0.48860251 * rn.z)
		+ env_sh[3].rgb * (0.48860251 * rn.x)
		+ env_sh[4].rgb * (1.09254843 * rn.x * rn.y)
		+ env_sh[5].rgb * (1.09254843 * rn.y * rn.z)
		+ env_sh[6].rgb * (0.31539157 * (3.0 * rn.z * rn.z - 1.0))
		+ env_sh[7].rgb * (1.09254843 * rn.x * rn.z)
		+ env_sh[8].rgb * (0.54627422 * (rn.x * rn.x - rn.y * rn.y));
	return max(irrad, 0.0) * (scale * INV_PI);
}

int2 probe_texel_coord(uint ix, uint iy, uint iz, uint texel_offset) {
	return int2(int(ix * PROBE_TEXELS + texel_offset), int(iz * params.dims_rays.y + iy));
}

float4 sample_prev_probe_volume(float3 world_pos, float3 normal) {
	uint3 dims = params.dims_rays.xyz;
	float3 cell = params.cell_size.xyz;
	float mean_cell = (cell.x + cell.y + cell.z) * (1.0 / 3.0);
	float3 biased = world_pos + normal * (mean_cell * 0.2);
	float3 grid_f = (biased - params.grid_min.xyz) * params.inv_cell_size.xyz;
	float3 max_coord = float3(float(dims.x - 1u), float(dims.y - 1u), float(dims.z - 1u));
	float3 clamped = clamp(grid_f, float3(0.0), max_coord);
	uint3 base = uint3(
		min(uint(floor(clamped.x)), dims.x - 2u),
		min(uint(floor(clamped.y)), dims.y - 2u),
		min(uint(floor(clamped.z)), dims.z - 2u)
	);
	float3 alpha = saturate(clamped - float3(base));
	float3 n2 = normal * normal;
	uint fx = normal.x >= 0.0 ? 0u : 1u;
	uint fy = normal.y >= 0.0 ? 2u : 3u;
	uint fz = normal.z >= 0.0 ? 4u : 5u;

	float3 sum_rgb = float3(0.0);
	float sum_sky = 0.0;
	float w_sum = 0.0;
	[unroll] for (uint c = 0u; c < 8u; ++c) {
		uint dx = c & 1u;
		uint dy = (c >> 1u) & 1u;
		uint dz = (c >> 2u) & 1u;
		uint px = base.x + dx;
		uint py = base.y + dy;
		uint pz = base.z + dz;
		float trilinear = (dx != 0u ? alpha.x : (1.0 - alpha.x))
			* (dy != 0u ? alpha.y : (1.0 - alpha.y))
			* (dz != 0u ? alpha.z : (1.0 - alpha.z));
		if (trilinear <= 1e-6) {
			continue;
		}
		float4 vis = atlas_prev[probe_texel_coord(px, py, pz, 6u)];
		float validity = vis.z;
		if (validity <= 1e-4) {
			continue;
		}
		float3 probe_pos = params.grid_min.xyz + float3(float(px), float(py), float(pz)) * cell;
		float3 to_probe = probe_pos - world_pos;
		float to_len = length(to_probe);
		float3 dir_to_probe = to_len > 1e-5 ? (to_probe / to_len) : normal;
		float wrap_dot = (dot(dir_to_probe, normal) + 1.0) * 0.5;
		float wrap_w = wrap_dot * wrap_dot + 0.2;

		float dist = length(probe_pos - biased);
		float mean_d = vis.x;
		float mean_d2 = vis.y;
		float cheb = 1.0;
		if (dist > mean_d) {
			float variance = abs(mean_d2 - mean_d * mean_d);
			float diff = dist - mean_d;
			float ratio = variance / max(variance + diff * diff, 1e-6);
			cheb = saturate(ratio * ratio * ratio);
		}
		float w = trilinear * wrap_w * max(cheb, 0.05) * validity;
		if (w <= 1e-6) {
			continue;
		}
		float4 sx = atlas_prev[probe_texel_coord(px, py, pz, fx)];
		float4 sy = atlas_prev[probe_texel_coord(px, py, pz, fy)];
		float4 sz = atlas_prev[probe_texel_coord(px, py, pz, fz)];
		float4 sample_val = sx * n2.x + sy * n2.y + sz * n2.z;
		sum_rgb += sample_val.rgb * w;
		sum_sky += saturate(sample_val.a) * w;
		w_sum += w;
	}
	if (w_sum > 1e-5) {
		float inv_w = rcp(w_sum);
		return float4(sum_rgb * inv_w, saturate(sum_sky * inv_w));
	}
	return float4(0.0, 0.0, 0.0, 1.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
	uint3 dims = params.dims_rays.xyz;
	uint probe_count = dims.x * dims.y * dims.z;
	uint probe_idx = gid.x;
	if (probe_idx >= probe_count) {
		return;
	}
	uint ix = probe_idx % dims.x;
	uint iy = (probe_idx / dims.x) % dims.y;
	uint iz = probe_idx / (dims.x * dims.y);

	// Amortized temporal probe striding (stride == 1 updates every probe).
	uint stride = max(uint(params.env_temporal.z), 1u);
	uint phase = uint(params.env_temporal.w);
	if (pc.mode != 2u && stride > 1u && ((probe_idx % stride) != phase)) {
		return;
	}

	if (pc.mode == 2u) {
		// Final sky-occlusion modulation across the 6 Ambient Cube faces.
		if (gidx < 6u) {
			int2 coord = probe_texel_coord(ix, iy, iz, gidx);
			float4 v = atlas_out[coord];
			float sky_occ = saturate(params.env_ground.w);
			v.a = saturate(lerp(1.0, v.a, sky_occ));
			atlas_out[coord] = v;
		}
		return;
	}

	float3 origin = params.grid_min.xyz + float3(float(ix), float(iy), float(iz)) * params.cell_size.xyz;
	uint rays_per_probe = params.dims_rays.w;
	float diffuse_boost = params.inv_cell_size.w;

	const float3 CUBE_AXES[6] = {
		float3( 1.0,  0.0,  0.0),
		float3(-1.0,  0.0,  0.0),
		float3( 0.0,  1.0,  0.0),
		float3( 0.0, -1.0,  0.0),
		float3( 0.0,  0.0,  1.0),
		float3( 0.0,  0.0, -1.0),
	};

	if (pc.mode == 0u) {
		float yaw = probe_hash(ix, iy, iz) * (2.0 * PI);
		float sin_y = sin(yaw);
		float cos_y = cos(yaw);
		float shadow_eps = params.grid_min.w;
		float max_moment_dist = params.cell_size.w;

		float4 local_face[6];
		float local_w[6];
		[unroll] for (uint f = 0u; f < 6u; ++f) {
			local_face[f] = float4(0.0);
			local_w[f] = 0.0;
		}
		float local_dist = 0.0;
		float local_dist_sq = 0.0;
		uint local_back = 0u;

		for (uint r = gidx; r < rays_per_probe; r += 64u) {
			float3 dir = fibonacci_dir(r, rays_per_probe, sin_y, cos_y);
			uint hit_tri;
			float hit_t;
			bool front_face;
			bool did_hit = bvh_intersect(origin, dir, 1e-4, 1e6, hit_tri, hit_t, front_face);

			float3 rad = float3(0.0);
			float sky_vis = 1.0;
			float moment_d = max_moment_dist;
			GiRayHit rec;
			rec.dir_t = float4(dir, max_moment_dist);
			rec.tri_index = 0xffffffffu;
			rec.flags = 2u;
			rec._pad0 = 0u;
			rec._pad1 = 0u;

			if (did_hit) {
				GiGpuTri tri = bvh_tris[hit_tri];
				bool double_sided = tri.v0_ds.w > 0.5;
				if (!front_face && !double_sided) {
					local_back += 1u;
					sky_vis = 0.0;
					moment_d = 0.0;
					rec.dir_t = float4(dir, hit_t);
					rec.tri_index = hit_tri;
					rec.flags = 0u;
				} else {
					float3 shading_n = front_face ? tri.normal_pad.xyz : -tri.normal_pad.xyz;
					float3 hit_pos = origin + dir * hit_t;
					float3 albedo = boosted_albedo(tri.albedo_pad.xyz, diffuse_boost);
					rad = tri.emission_pad.xyz;
					float3 shadow_origin = hit_pos + shading_n * shadow_eps;

					for (uint di = 0u; di < params.counts.x; ++di) {
						GiDirLight dl = params.directional[di];
						float ndotl = dot(shading_n, dl.direction);
						if (ndotl > 1e-4 && dl.intensity > 0.0 && !bvh_occluded(shadow_origin, dl.direction, shadow_eps, 1e6)) {
							rad += albedo * dl.color * (dl.intensity * ndotl * INV_PI);
						}
					}
					for (uint pi = 0u; pi < params.counts.y; ++pi) {
						GiPointLight pl = params.point[pi];
						if (pl.intensity <= 0.0) continue;
						float3 delta = pl.position - hit_pos;
						float dist_sq = dot(delta, delta);
						if (dist_sq <= 1e-10) continue;
						float dist = sqrt(dist_sq);
						if (pl.radius > 0.0 && dist >= pl.radius) continue;
						float3 l = delta / dist;
						float ndotl = dot(shading_n, l);
						if (ndotl <= 1e-4) continue;
						float max_t = max(dist - shadow_eps, shadow_eps);
						if (!bvh_occluded(shadow_origin, l, shadow_eps, max_t)) {
							rad += albedo * pl.color * (pl.intensity * point_attenuation(dist_sq, pl.radius) * ndotl * INV_PI);
						}
					}
					for (uint si = 0u; si < params.counts.z; ++si) {
						GiSpotLight sl = params.spot[si];
						if (sl.intensity <= 0.0) continue;
						float3 delta = sl.position - hit_pos;
						float dist_sq = dot(delta, delta);
						if (dist_sq <= 1e-10) continue;
						float dist = sqrt(dist_sq);
						if (sl.radius > 0.0 && dist >= sl.radius) continue;
						float3 l = delta / dist;
						float ndotl = dot(shading_n, l);
						if (ndotl <= 1e-4) continue;
						float cos_off = -dot(sl.direction, l);
						float cone = smoothstep(sl.cone_outer_cos, sl.cone_inner_cos, cos_off);
						if (cone <= 0.0) continue;
						float max_t = max(dist - shadow_eps, shadow_eps);
						if (!bvh_occluded(shadow_origin, l, shadow_eps, max_t)) {
							rad += albedo * sl.color * (sl.intensity * point_attenuation(dist_sq, sl.radius) * cone * ndotl * INV_PI);
						}
					}
					sky_vis = 0.0;
					moment_d = min(hit_t, max_moment_dist);
					rec.dir_t = float4(dir, hit_t);
					rec.tri_index = hit_tri;
					rec.flags = 1u | (front_face ? 2u : 0u);
				}
			}

			ray_hits[probe_idx * rays_per_probe + r] = rec;
			local_dist += moment_d;
			local_dist_sq += moment_d * moment_d;
			[unroll] for (uint f = 0u; f < 6u; ++f) {
				float cos_w = dot(dir, CUBE_AXES[f]);
				if (cos_w > 0.0) {
					local_face[f] += float4(rad, sky_vis) * cos_w;
					local_w[f] += cos_w;
				}
			}
		}

		// Wave-accelerated reduction (1 barrier instead of 6, 4x smaller LDS).
		uint lane_count = max(WaveGetLaneCount(), 4u);
		uint wave_id = gidx / lane_count;
		uint num_waves = (64u + lane_count - 1u) / lane_count;
		float4 w_face[6];
		float w_face_w[6];
		[unroll] for (uint f = 0u; f < 6u; ++f) {
			w_face[f] = WaveActiveSum(local_face[f]);
			w_face_w[f] = WaveActiveSum(local_w[f]);
		}
		float w_dist = WaveActiveSum(local_dist);
		float w_dist_sq = WaveActiveSum(local_dist_sq);
		uint w_back = WaveActiveSum(local_back);
		if (WaveIsFirstLane() && wave_id < 16u) {
			[unroll] for (uint f = 0u; f < 6u; ++f) {
				s_face[f][wave_id] = w_face[f];
				s_face_w[f][wave_id] = w_face_w[f];
			}
			s_dist[wave_id] = w_dist;
			s_dist_sq[wave_id] = w_dist_sq;
			s_back_hits[wave_id] = w_back;
		}
		GroupMemoryBarrierWithGroupSync();

		if (gidx == 0u) {
			float4 total_face[6];
			float total_w[6];
			[unroll] for (uint f = 0u; f < 6u; ++f) {
				total_face[f] = s_face[f][0];
				total_w[f] = s_face_w[f][0];
			}
			float total_dist = s_dist[0];
			float total_dist_sq = s_dist_sq[0];
			uint total_back = s_back_hits[0];
			for (uint w = 1u; w < num_waves; ++w) {
				[unroll] for (uint f = 0u; f < 6u; ++f) {
					total_face[f] += s_face[f][w];
					total_w[f] += s_face_w[f][w];
				}
				total_dist += s_dist[w];
				total_dist_sq += s_dist_sq[w];
				total_back += s_back_hits[w];
			}

			float inv_rays = rcp(float(rays_per_probe));
			float back_ratio = float(total_back) * inv_rays;
			float validity = saturate(1.0 - saturate((back_ratio - 0.15) / 0.25));
			float t_alpha = saturate(params.env_temporal.y);

			GiFaceWeights fw;
			fw.w0 = float4(total_w[0], total_w[1], total_w[2], total_w[3]);
			fw.w1 = float4(total_w[4], total_w[5], 0.0, 0.0);
			face_weights[probe_idx] = fw;

			[unroll] for (uint f = 0u; f < 6u; ++f) {
				float inv_w = total_w[f] > 1e-6 ? rcp(total_w[f]) : 0.0;
				float4 val = float4(
					total_face[f].rgb * inv_w,
					saturate(total_face[f].a * inv_w)
				);
				int2 coord = probe_texel_coord(ix, iy, iz, f);
				if (t_alpha < 0.999) {
					val = lerp(atlas_out[coord], val, t_alpha);
				}
				atlas_out[coord] = val;
				atlas_prev[coord] = val;
			}
			float4 vis = float4(total_dist * inv_rays, total_dist_sq * inv_rays, validity, back_ratio);
			int2 vcoord = probe_texel_coord(ix, iy, iz, 6u);
			if (t_alpha < 0.999) {
				vis = lerp(atlas_out[vcoord], vis, t_alpha);
			}
			atlas_out[vcoord] = vis;
			atlas_prev[vcoord] = vis;
			atlas_next[vcoord] = vis;
		}
		return;
	}

	// Mode 1: Multi-bounce passes 2..=bounces (zero BVH traces).
	float3 local_bounce[6];
	[unroll] for (uint f = 0u; f < 6u; ++f) {
		local_bounce[f] = float3(0.0);
	}
	bool include_sky = (pc.pass_index == 2u);
	for (uint r = gidx; r < rays_per_probe; r += 64u) {
		GiRayHit rec = ray_hits[probe_idx * rays_per_probe + r];
		if (rec.tri_index == 0xffffffffu || (rec.flags & 1u) == 0u) {
			continue;
		}
		GiGpuTri tri = bvh_tris[rec.tri_index];
		float3 albedo = boosted_albedo(tri.albedo_pad.xyz, diffuse_boost);
		if (albedo.r + albedo.g + albedo.b <= 1e-4) {
			continue;
		}
		bool front_face = (rec.flags & 2u) != 0u;
		float3 shading_n = front_face ? tri.normal_pad.xyz : -tri.normal_pad.xyz;
		float3 hit_pos = origin + rec.dir_t.xyz * rec.dir_t.w;
		float4 prev_sample = sample_prev_probe_volume(hit_pos, shading_n);
		float3 incoming = prev_sample.rgb;
		if (include_sky) {
			incoming += prev_sample.a * eval_sky_irradiance(shading_n);
		}
		float3 bounced = albedo * incoming;
		[unroll] for (uint f = 0u; f < 6u; ++f) {
			float cos_w = dot(rec.dir_t.xyz, CUBE_AXES[f]);
			if (cos_w > 0.0) {
				local_bounce[f] += bounced * cos_w;
			}
		}
	}
	uint lane_count = max(WaveGetLaneCount(), 4u);
	uint wave_id = gidx / lane_count;
	uint num_waves = (64u + lane_count - 1u) / lane_count;
	float3 w_bounce[6];
	[unroll] for (uint f = 0u; f < 6u; ++f) {
		w_bounce[f] = WaveActiveSum(local_bounce[f]);
	}
	if (WaveIsFirstLane() && wave_id < 16u) {
		[unroll] for (uint f = 0u; f < 6u; ++f) {
			s_face[f][wave_id] = float4(w_bounce[f], 0.0);
		}
	}
	GroupMemoryBarrierWithGroupSync();
	if (gidx == 0u) {
		GiFaceWeights fw = face_weights[probe_idx];
		float w_arr[6] = { fw.w0.x, fw.w0.y, fw.w0.z, fw.w0.w, fw.w1.x, fw.w1.y };
		[unroll] for (uint f = 0u; f < 6u; ++f) {
			float3 sum_b = s_face[f][0].rgb;
			for (uint w = 1u; w < num_waves; ++w) {
				sum_b += s_face[f][w].rgb;
			}
			float inv_w = w_arr[f] > 1e-6 ? (rcp(w_arr[f]) * SECONDARY_BOUNCE_GAIN) : 0.0;
			float3 delta = sum_b * inv_w;
			int2 coord = probe_texel_coord(ix, iy, iz, f);
			float4 cur = atlas_out[coord];
			cur.rgb += delta;
			atlas_out[coord] = cur;
			atlas_next[coord] = float4(delta, cur.a);
		}
	}
}
