import attributes;
import storage;

struct PushConstants {
	uint latent_index;
	uint indices_index;
	uint seed_index;
	uint embed_sum_index;
	uint cluster_size_index;
	uint codebook_index;
	uint rows;
	uint code_dim;
	uint num_codes;
	float decay;
	float epsilon;
	float dead_threshold;
	uint normalize;
};

[[vk::push_constant]] PushConstants push;
[[vk::binding(0, 0)]] RWByteAddressBuffer storage_buffers[];

groupshared int idx_tile[256];
groupshared uint partial_u32[256];
groupshared float partial_f32[256];
static const uint PORTABLE_DISPATCH_WIDTH = 65535u;

[kernel_name("vq_ema_update_inplace")]
[domain("ml")]
[variant("inplace_state")]
[dtype("f32")]
[status("experimental")]
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID) {
	uint code = group_id.x + group_id.y * PORTABLE_DISPATCH_WIDTH;
	if (code >= push.num_codes) {
		return;
	}
	uint lane = group_thread_id.x;

	uint local_count = 0u;
	for (uint row = lane; row < push.rows; row += 256u) {
		if (load_i32(storage_buffers[push.indices_index], row) == int(code)) {
			++local_count;
		}
	}
	partial_u32[lane] = local_count;
	GroupMemoryBarrierWithGroupSync();
	for (uint stride = 128u; stride > 0u; stride >>= 1u) {
		if (lane < stride) {
			partial_u32[lane] += partial_u32[lane + stride];
		}
		GroupMemoryBarrierWithGroupSync();
	}
	uint count = partial_u32[0];
	float cluster_size = push.decay
		* load_f32(storage_buffers[push.cluster_size_index], code)
		+ (1.0f - push.decay) * float(count);
	GroupMemoryBarrierWithGroupSync();

	uint code_base = code * push.code_dim;
	float local_sq = 0.0f;
	for (uint col_base = 0u; col_base < push.code_dim; col_base += 256u) {
		uint col = col_base + lane;
		bool valid_col = col < push.code_dim;
		float sum = 0.0f;
		if (count > 0u) {
			for (uint row_base = 0u; row_base < push.rows; row_base += 256u) {
				uint r = row_base + lane;
				idx_tile[lane] = (r < push.rows)
					? load_i32(storage_buffers[push.indices_index], r)
					: -1;
				GroupMemoryBarrierWithGroupSync();
				uint tile_len = min(256u, push.rows - row_base);
				if (valid_col) {
					for (uint t = 0u; t < tile_len; ++t) {
						if (idx_tile[t] == int(code)) {
							sum += load_f32(
								storage_buffers[push.latent_index],
								(row_base + t) * push.code_dim + col);
						}
					}
				}
				GroupMemoryBarrierWithGroupSync();
			}
		}
		if (valid_col) {
			uint idx = code_base + col;
			float embed_sum = push.decay
				* load_f32(storage_buffers[push.embed_sum_index], idx)
				+ (1.0f - push.decay) * sum;
			store_f32(storage_buffers[push.embed_sum_index], idx, embed_sum);
			float value = embed_sum / max(cluster_size, push.epsilon);
			store_f32(storage_buffers[push.codebook_index], idx, value);
			local_sq += value * value;
		}
	}

	if (lane == 0u) {
		store_f32(storage_buffers[push.cluster_size_index], code, cluster_size);
	}

	if (push.normalize != 0u) {
		partial_f32[lane] = local_sq;
		GroupMemoryBarrierWithGroupSync();
		for (uint stride = 128u; stride > 0u; stride >>= 1u) {
			if (lane < stride) {
				partial_f32[lane] += partial_f32[lane + stride];
			}
			GroupMemoryBarrierWithGroupSync();
		}
		float rms = sqrt(partial_f32[0] / float(push.code_dim));
		if (rms > push.epsilon) {
			for (uint col = lane; col < push.code_dim; col += 256u) {
				uint idx = code_base + col;
				store_f32(
					storage_buffers[push.codebook_index], idx,
					load_f32(storage_buffers[push.codebook_index], idx) / rms);
			}
		}
	}

	if (cluster_size < push.dead_threshold) {
		uint seed = load_u32(storage_buffers[push.seed_index], 0u);
		uint hash = ((code + 1u) * 2654435761u) ^ (seed * 2246822519u) ^ (seed >> 15u);
		hash ^= hash >> 13u;
		hash *= 3266489917u;
		hash ^= hash >> 16u;
		uint revival_row = hash % push.rows;
		for (uint col = lane; col < push.code_dim; col += 256u) {
			float value = load_f32(
				storage_buffers[push.latent_index], revival_row * push.code_dim + col);
			store_f32(storage_buffers[push.codebook_index], code_base + col, value);
			store_f32(storage_buffers[push.embed_sum_index], code_base + col, value);
		}
		if (lane == 0u) {
			store_f32(storage_buffers[push.cluster_size_index], code, 1.0f);
		}
	}
}
