// Clustered 3D Froxel Light Grid Injection Compute Shader (Wave 3B).
//
// Partitions the camera frustum into a 16x9x24 (3,456) 3D froxel grid and
// builds a compact per-froxel list of overlapping local lights (up to 512
// unified point + spot + emissive proxy lights) using:
//   1. 64-light cooperative groupshared (LDS) batching per [4, 4, 4] workgroup
//   2. Exact view-space AABB-vs-bounding-sphere culling (tight minimal bounding
//      spheres for narrow spot cones; infinite-range lights pass all froxels)
//   3. Wave-coalesced InterlockedAdd (WaveActiveSum + WavePrefixSum +
//      WaveIsFirstLane) reducing global atomic traffic by 32x on Intel Xe.
//
// Donor: Unreal Engine 5.9 LightGridInjection.usf architecture adapted to OA
//        row-vector camera conventions and Vulkan 1.3 subgroup intrinsics.

#include "../common/brdf.slang"
#include "../common/lights.slang"

struct LightGridPush {
	row_major float4x4 inv_proj; // 0..64: inverse camera projection matrix
	float z_near;                // 64..68: positive near plane distance
	float z_far;                 // 68..72: positive far plane distance
	float slice_scale;           // 72..76: 24/log2(far/near) (persp) or 24/(far-near) (ortho)
	uint  light_count;           // 76..80: active local lights in `lights[]` (<= 512)
	uint  is_ortho;              // 80..84: 1 for orthographic, 0 for perspective
	uint  _pad0;                 // 84..88
	uint  _pad1;                 // 88..92
	uint  _pad2;                 // 92..96
};

[[vk::push_constant]] LightGridPush pc;

[[vk::binding(0, 0)]] StructuredBuffer<ClusteredLight> lights;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint2>        cluster_grid;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint>         cluster_indices;

groupshared float4 s_cull[64];

static const uint MAX_LIGHTS_PER_FROXEL = 64u;

float3 unproject_near_view(float ndc_x, float ndc_y) {
	float4 h = mul(float4(ndc_x, ndc_y, 0.0, 1.0), pc.inv_proj);
	float inv_w = abs(h.w) > 1e-8 ? rcp(h.w) : 1.0;
	return h.xyz * inv_w;
}

float3 corner_at_depth(float3 near_pt, float depth) {
	if (pc.is_ortho != 0u) {
		return float3(near_pt.x, near_pt.y, -depth);
	}
	float scale = depth / max(-near_pt.z, 1e-6);
	return float3(near_pt.x * scale, near_pt.y * scale, -depth);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
	uint flat_l = gtid.z * 16u + gtid.y * 4u + gtid.x;
	bool valid = tid.x < FROXEL_X && tid.y < FROXEL_Y && tid.z < FROXEL_Z;

	// Mark the cluster grid active for `surface.frag.slang` (`cluster_grid[0].x`
	// was zeroed via vkCmdFillBuffer before dispatch).
	if (tid.x == 0u && tid.y == 0u && tid.z == 0u) {
		cluster_grid[0].y = 1u;
	}

	float3 aabb_min = float3(0.0);
	float3 aabb_max = float3(0.0);
	if (valid) {
		float nx0 = (float(tid.x)      / float(FROXEL_X)) * 2.0 - 1.0;
		float nx1 = (float(tid.x + 1u) / float(FROXEL_X)) * 2.0 - 1.0;
		float ny0 = (float(tid.y)      / float(FROXEL_Y)) * 2.0 - 1.0;
		float ny1 = (float(tid.y + 1u) / float(FROXEL_Y)) * 2.0 - 1.0;

		float d0;
		float d1;
		if (pc.is_ortho != 0u) {
			float inv_scale = rcp(max(pc.slice_scale, 1e-6));
			d0 = pc.z_near + float(tid.z)      * inv_scale;
			d1 = pc.z_near + float(tid.z + 1u) * inv_scale;
		} else {
			float inv_scale = rcp(max(pc.slice_scale, 1e-6));
			d0 = pc.z_near * exp2(float(tid.z)      * inv_scale);
			d1 = pc.z_near * exp2(float(tid.z + 1u) * inv_scale);
		}

		float3 c00 = unproject_near_view(nx0, ny0);
		float3 c10 = unproject_near_view(nx1, ny0);
		float3 c01 = unproject_near_view(nx0, ny1);
		float3 c11 = unproject_near_view(nx1, ny1);

		float3 p0 = corner_at_depth(c00, d0);
		float3 p1 = corner_at_depth(c10, d0);
		float3 p2 = corner_at_depth(c01, d0);
		float3 p3 = corner_at_depth(c11, d0);
		float3 p4 = corner_at_depth(c00, d1);
		float3 p5 = corner_at_depth(c10, d1);
		float3 p6 = corner_at_depth(c01, d1);
		float3 p7 = corner_at_depth(c11, d1);

		aabb_min = min(min(min(p0, p1), min(p2, p3)), min(min(p4, p5), min(p6, p7)));
		aabb_max = max(max(max(p0, p1), max(p2, p3)), max(max(p4, p5), max(p6, p7)));
	}

	uint local_ids[MAX_LIGHTS_PER_FROXEL];
	uint local_count = 0u;
	uint total_lights = min(pc.light_count, MAX_CLUSTERED_LIGHTS);

	for (uint batch = 0u; batch < total_lights; batch += 64u) {
		uint lidx = batch + flat_l;
		if (lidx < total_lights) {
			ClusteredLight L = lights[lidx];
			float cull_r = L.radius;
			if (cull_r > 0.0 && L.cone_inner_cos <= 1.5) {
				// Tight minimal bounding sphere radius for a spot cone
				// (matches CPU-precomputed `cull_view_center`).
				float cos_o = L.cone_outer_cos;
				if (cos_o > 0.70710678) {
					cull_r = L.radius / (2.0 * cos_o);
				} else if (cos_o > 0.0) {
					cull_r = L.radius * sqrt(max(1.0 - cos_o * cos_o, 0.0));
				}
			}
			s_cull[flat_l] = float4(L.cull_view_center, cull_r);
		}
		GroupMemoryBarrierWithGroupSync();

		uint batch_n = min(64u, total_lights - batch);
		if (valid) {
			for (uint i = 0u; i < batch_n; ++i) {
				float4 sp = s_cull[i];
				bool hit = sp.w <= 0.0;
				if (!hit) {
					float3 closest = clamp(sp.xyz, aabb_min, aabb_max);
					float3 diff = sp.xyz - closest;
					hit = dot(diff, diff) <= sp.w * sp.w;
				}
				if (hit && local_count < MAX_LIGHTS_PER_FROXEL) {
					local_ids[local_count++] = batch + i;
				}
			}
		}
		GroupMemoryBarrierWithGroupSync();
	}

	// Wave-coalesced atomic allocation in the flat cluster index list.
	uint emit_count = valid ? local_count : 0u;
	uint wave_total = WaveActiveSum(emit_count);
	uint wave_prefix = WavePrefixSum(emit_count);
	uint wave_base = 0u;
	if (wave_total > 0u && WaveIsFirstLane()) {
		InterlockedAdd(cluster_grid[0].x, wave_total, wave_base);
	}
	wave_base = WaveReadLaneFirst(wave_base);

	if (valid) {
		uint my_offset = wave_base + wave_prefix;
		uint safe_count = my_offset < CLUSTER_INDEX_CAPACITY
			? min(emit_count, CLUSTER_INDEX_CAPACITY - my_offset)
			: 0u;
		uint cluster_idx = (tid.z * FROXEL_Y + tid.y) * FROXEL_X + tid.x;
		cluster_grid[1u + cluster_idx] = uint2(min(my_offset, CLUSTER_INDEX_CAPACITY - 1u), safe_count);
		for (uint k = 0u; k < safe_count; ++k) {
			cluster_indices[my_offset + k] = local_ids[k];
		}
	}
}
