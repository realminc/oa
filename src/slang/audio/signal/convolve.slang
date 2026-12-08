import storage;
import attributes;

struct PushConstants {
	uint input_index;
	uint impulse_index;
	uint output_index;
	uint channels;
	uint ir_channels;
	uint in_samples;
	uint ir_samples;
	uint out_samples;
};
[[vk::push_constant]] PushConstants push;
[[vk::binding(0, 0)]] RWByteAddressBuffer storage_buffers[];

static const uint CONV_TILE = 256;
static groupshared float s_ir[CONV_TILE];
static groupshared float s_x[CONV_TILE * 2];

[kernel_name("convolve")]
[domain("audio")]
[variant("generic")]
[dtype("f32")]
[status("experimental")]
[shader("compute")]
[numthreads(256, 1, 1)]
void main(
	uint3 group_id : SV_GroupID,
	uint3 local_id : SV_GroupThreadID
) {
	uint channel = group_id.z;
	if (channel >= push.channels) return;
	uint tid = local_id.x;
	uint base = group_id.x * CONV_TILE;
	uint out_n = base + tid;
	uint ir_channel = (push.ir_channels == 1u) ? 0u : channel;
	uint in_base = channel * push.in_samples;
	uint ir_base = ir_channel * push.ir_samples;
	uint out_base = channel * push.out_samples;
	int in_len = int(push.in_samples);

	float acc = 0.0f;
	for (uint k0 = 0u; k0 < push.ir_samples; k0 += CONV_TILE) {
		uint k_len = min(CONV_TILE, push.ir_samples - k0);
		// Workgroup-uniform range checks: if every n - k in this tile is
		// negative, all subsequent tiles are also negative; if every n - k
		// is past in_samples, skip this tile.
		if (int(base) + int(CONV_TILE - 1u) < int(k0)) {
			break;
		}
		if (int(base) - int(k0 + k_len - 1u) >= in_len) {
			continue;
		}

		s_ir[tid] = (tid < k_len)
			? load_f32(storage_buffers[push.impulse_index], ir_base + k0 + tid)
			: 0.0f;

		int x_origin = int(base) - int(k0) - int(CONV_TILE - 1u);
		int xi0 = x_origin + int(tid);
		int xi1 = x_origin + int(tid + CONV_TILE);
		s_x[tid] = (xi0 >= 0 && xi0 < in_len)
			? load_f32(storage_buffers[push.input_index], in_base + uint(xi0))
			: 0.0f;
		s_x[tid + CONV_TILE] = (xi1 >= 0 && xi1 < in_len)
			? load_f32(storage_buffers[push.input_index], in_base + uint(xi1))
			: 0.0f;

		GroupMemoryBarrierWithGroupSync();

		for (uint j = 0u; j < k_len; ++j) {
			acc += s_x[(CONV_TILE - 1u) + tid - j] * s_ir[j];
		}

		GroupMemoryBarrierWithGroupSync();
	}

	if (out_n < push.out_samples) {
		store_f32(storage_buffers[push.output_index], out_base + out_n, acc);
	}
}
