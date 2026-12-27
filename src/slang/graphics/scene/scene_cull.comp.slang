// GPU frustum + two-phase Hi-Z occlusion culling and indirect draw compaction.
//
// Phase 0 (phase == 0): tests all candidate opaque draws against the 6 current
// camera frustum planes (using GPU-computed world transforms from instances[])
// and optionally against the previous-frame Hi-Z depth pyramid. Surviving draws
// compact into indirect_cmds[] with per-bucket atomic draw_counts[]. Frustum-
// visible draws rejected by previous-frame Hi-Z are appended to occluded[].
//
// Phase 1 (phase == 1): re-tests only occluded[1..=occluded[0]] against the
// current frame's freshly built Hi-Z pyramid, rescuing any disoccluded objects
// with zero popping.

struct SceneInstanceRecord {
	float4 world_x;
	float4 world_y;
	float4 world_z;
	float4 normal_x;
	float4 normal_y;
	float4 normal_z;
};

struct CullDrawInput {
	uint index_start;
	uint index_count;
	uint node_index;
	uint bucket_index;
	float3 local_center;
	float local_radius;
	uint bucket_base;
	uint flags; // bit 0: is_skinned (skip frustum & Hi-Z culling)
	uint _pad0;
	uint _pad1;
};

struct DrawIndexedIndirectCmd {
	uint index_count;
	uint instance_count;
	uint first_index;
	int  vertex_offset;
	uint first_instance;
};

struct CullParams {
	row_major float4x4 hiz_vp;
	float4 frustum[6];
	uint draw_count;
	uint hiz_width;
	uint hiz_height;
	uint hiz_mips;
	uint enable_hiz;
	uint phase;
	uint _pad0;
	uint _pad1;
};

[[vk::binding(0, 0)]] ConstantBuffer<CullParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<SceneInstanceRecord> instances;
[[vk::binding(2, 0)]] StructuredBuffer<CullDrawInput> inputs;
[[vk::binding(3, 0)]] Texture2D<float2> hiz_pyramid;
[[vk::binding(4, 0)]] RWStructuredBuffer<DrawIndexedIndirectCmd> indirect_cmds;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> draw_counts;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> occluded;

bool sphere_in_frustum(float3 center, float radius) {
	if (!isfinite(radius) || !all(isfinite(center))) {
		return true;
	}
	[unroll] for (int i = 0; i < 6; ++i) {
		float4 p = params.frustum[i];
		if (p.x == 0.0 && p.y == 0.0 && p.z == 0.0) {
			continue;
		}
		if (dot(p.xyz, center) + p.w < -radius) {
			return false;
		}
	}
	return true;
}

bool hiz_occluded(float3 center, float radius) {
	if (params.enable_hiz == 0u || params.hiz_width == 0u || params.hiz_height == 0u || params.hiz_mips == 0u) {
		return false;
	}
	if (!isfinite(radius) || !all(isfinite(center)) || radius <= 0.0) {
		return false;
	}
	float2 uv_min = float2(1.0, 1.0);
	float2 uv_max = float2(0.0, 0.0);
	float max_z = 0.0;
	[unroll] for (int c = 0; c < 8; ++c) {
		float3 offset = float3(
			(c & 1) != 0 ? radius : -radius,
			(c & 2) != 0 ? radius : -radius,
			(c & 4) != 0 ? radius : -radius
		);
		float4 clip = mul(float4(center + offset, 1.0), params.hiz_vp);
		if (clip.w <= 1e-5) {
			return false;
		}
		float inv_w = rcp(clip.w);
		float3 ndc = clip.xyz * inv_w;
		float2 uv = ndc.xy * 0.5 + 0.5;
		uv_min = min(uv_min, uv);
		uv_max = max(uv_max, uv);
		max_z = max(max_z, ndc.z);
	}
	if (max_z >= 1.0 || uv_min.x < 0.0 || uv_max.x > 1.0 || uv_min.y < 0.0 || uv_max.y > 1.0) {
		return false;
	}
	if (uv_max.x <= uv_min.x || uv_max.y <= uv_min.y) {
		return false;
	}
	float span_x = (uv_max.x - uv_min.x) * float(params.hiz_width);
	float span_y = (uv_max.y - uv_min.y) * float(params.hiz_height);
	int mip = clamp(int(ceil(log2(max(max(span_x, span_y), 1.0)))), 0, int(params.hiz_mips) - 1);
	int mip_w = max(int(params.hiz_width) >> mip, 1);
	int mip_h = max(int(params.hiz_height) >> mip, 1);
	int2 c_min = clamp(int2(floor(uv_min * float2(mip_w, mip_h))), int2(0, 0), int2(mip_w - 1, mip_h - 1));
	int2 c_max = clamp(int2(floor(uv_max * float2(mip_w, mip_h))), int2(0, 0), int2(mip_w - 1, mip_h - 1));
	float d00 = hiz_pyramid.Load(int3(c_min.x, c_min.y, mip)).x;
	float d10 = hiz_pyramid.Load(int3(c_max.x, c_min.y, mip)).x;
	float d01 = hiz_pyramid.Load(int3(c_min.x, c_max.y, mip)).x;
	float d11 = hiz_pyramid.Load(int3(c_max.x, c_max.y, mip)).x;
	float hiz_min = min(min(d00, d10), min(d01, d11));
	return max_z < hiz_min - 1e-4;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
	// Keep all lanes in uniform control flow through subgroup compaction so
	// WaveActive*/WavePrefix* execute cleanly across any Vulkan subgroup size.
	bool valid = false;
	uint draw_idx = 0u;
	if (params.phase == 0u) {
		if (tid.x < params.draw_count) {
			valid = true;
			draw_idx = tid.x;
		}
	} else {
		uint occ_count = min(occluded[0], params.draw_count);
		if (tid.x < occ_count) {
			valid = true;
			draw_idx = occluded[1u + tid.x];
		}
	}

	CullDrawInput d = (CullDrawInput)0;
	bool should_emit = false;
	bool should_occ = false;
	if (valid) {
		d = inputs[draw_idx];
		bool is_skinned = (d.flags & 1u) != 0u;
		if (is_skinned) {
			should_emit = (params.phase == 0u);
		} else {
			SceneInstanceRecord inst = instances[d.node_index];
			float4 lc = float4(d.local_center, 1.0);
			float3 world_center = float3(
				dot(lc, inst.world_x),
				dot(lc, inst.world_y),
				dot(lc, inst.world_z)
			);
			float3 r0 = float3(inst.world_x.x, inst.world_y.x, inst.world_z.x);
			float3 r1 = float3(inst.world_x.y, inst.world_y.y, inst.world_z.y);
			float3 r2 = float3(inst.world_x.z, inst.world_y.z, inst.world_z.z);
			float max_scale = sqrt(max(dot(r0, r0), max(dot(r1, r1), dot(r2, r2))));
			float world_radius = d.local_radius * max_scale * 1.01;

			if (params.phase == 0u) {
				if (sphere_in_frustum(world_center, world_radius)) {
					if (hiz_occluded(world_center, world_radius)) {
						should_occ = true;
					} else {
						should_emit = true;
					}
				}
			} else {
				if (!hiz_occluded(world_center, world_radius)) {
					should_emit = true;
				}
			}
		}
	}

	// Wave-coalesced compaction for phase-0 occluded list (1 atomic per subgroup).
	uint occ_wave_count = WaveActiveCountBits(should_occ);
	if (occ_wave_count > 0u) {
		uint occ_prefix = WavePrefixCountBits(should_occ);
		uint occ_base = 0u;
		if (WaveIsFirstLane()) {
			InterlockedAdd(occluded[0], occ_wave_count, occ_base);
		}
		occ_base = WaveReadLaneFirst(occ_base);
		if (should_occ) {
			uint occ_slot = occ_base + occ_prefix;
			if (occ_slot < params.draw_count) {
				occluded[1u + occ_slot] = draw_idx;
			}
		}
	}

	// Wave-coalesced per-bucket indirect draw compaction (1 atomic per distinct
	// active bucket per subgroup instead of 1 atomic per surviving thread).
	bool pending_emit = should_emit;
	while (true) {
		uint target_bucket = WaveActiveMin(pending_emit ? d.bucket_index : 0xffffffffu);
		if (target_bucket == 0xffffffffu) {
			break;
		}
		bool match = pending_emit && (d.bucket_index == target_bucket);
		uint count = WaveActiveCountBits(match);
		uint prefix = WavePrefixCountBits(match);
		uint base_slot = 0u;
		if (WaveIsFirstLane()) {
			InterlockedAdd(draw_counts[target_bucket], count, base_slot);
		}
		base_slot = WaveReadLaneFirst(base_slot);
		if (match) {
			DrawIndexedIndirectCmd cmd;
			cmd.index_count = d.index_count;
			cmd.instance_count = 1u;
			cmd.first_index = d.index_start;
			cmd.vertex_offset = 0;
			cmd.first_instance = d.node_index;
			indirect_cmds[d.bucket_base + base_slot + prefix] = cmd;
			pending_emit = false;
		}
	}
}
