// Mechanical adaptation of OA's last-axis categorical-accuracy counter for inclusive top-k counting.

import storage;
import attributes;

struct PushConstants {
	uint logits_index;
	uint labels_index;
	uint correct_index;
	uint invalid_index;
	uint rows;
	uint classes;
	uint k;
	uint label_dtype;
};

[[vk::push_constant]] PushConstants push;
[[vk::binding(0, 0)]] RWByteAddressBuffer storage_buffers[];

groupshared uint shared_correct[256];
groupshared uint shared_invalid[256];

[kernel_name("topk_accuracy_count")]
[domain("ml")]
[variant("generic")]
[dtype("f32")]
[status("experimental")]
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group_thread_id : SV_GroupThreadID) {
	uint lane = group_thread_id.x;
	uint correct = 0;
	uint invalid = 0;
	for (uint row = lane; row < push.rows; row += 256) {
		uint label = push.label_dtype == 0
			? load_u8(storage_buffers[push.labels_index], row)
			: load_u32(storage_buffers[push.labels_index], row);
		if (label >= push.classes) {
			invalid += 1;
		} else {
			uint base = row * push.classes;
			float label_score = load_f32(storage_buffers[push.logits_index], base + label);
			uint strictly_above = 0;
			for (uint class_index = 0; class_index < push.classes; ++class_index) {
				float value = load_f32(
					storage_buffers[push.logits_index],
					base + class_index
				);
				if (value > label_score) {
					strictly_above += 1;
				}
			}
			if (strictly_above < push.k) {
				correct += 1;
			}
		}
	}
	shared_correct[lane] = correct;
	shared_invalid[lane] = invalid;
	GroupMemoryBarrierWithGroupSync();
	for (uint stride = 128; stride > 0; stride >>= 1) {
		if (lane < stride) {
			shared_correct[lane] += shared_correct[lane + stride];
			shared_invalid[lane] += shared_invalid[lane + stride];
		}
		GroupMemoryBarrierWithGroupSync();
	}
	if (lane == 0) {
		store_u32(storage_buffers[push.correct_index], 0, shared_correct[0]);
		store_u32(storage_buffers[push.invalid_index], 0, shared_invalid[0]);
	}
}
