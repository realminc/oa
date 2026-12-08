import storage;
import attributes;
import fft;

struct PushConstants {
	uint grad_output_index;
	uint grad_input_index;
	uint fft_size;
	uint hop_size;
	uint win_size;
	uint window;
	uint channels;
	uint frames;
	uint freq_bins;
	uint crop_offset;
	uint out_samples;
};
[[vk::push_constant]] PushConstants push;
[[vk::binding(0, 0)]] RWByteAddressBuffer storage_buffers[];

[kernel_name("istft_backward")]
[domain("audio")]
[variant("generic")]
[dtype("f32")]
[status("experimental")]
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint3 group_thread : SV_GroupThreadID) {
	uint frame = group_id.x, channel = group_id.z, thread = group_thread.x;
	if (frame >= push.frames || channel >= push.channels) return;
	for (uint index = thread; index < push.fft_size; index += 256) {
		uint padded_pos = frame * push.hop_size + index;
		float value = 0.0f;
		if (padded_pos >= push.crop_offset && padded_pos < push.crop_offset + push.out_samples) {
			float win = audio_window_value(index, push.win_size, push.window);
			if (win != 0.0f) {
				uint first_frame = padded_pos >= push.win_size
					? (padded_pos - push.win_size) / push.hop_size + 1u
					: 0u;
				uint last_frame = min(padded_pos / push.hop_size, push.frames - 1u);
				float norm = 0.0f;
				for (uint overlap = first_frame; overlap <= last_frame; ++overlap) {
					float w = audio_window_value(
						padded_pos - overlap * push.hop_size,
						push.win_size,
						push.window);
					norm += w * w;
				}
				if (norm > 1e-12f) {
					uint sample = padded_pos - push.crop_offset;
					float grad = load_f32(
						storage_buffers[push.grad_output_index],
						channel * push.out_samples + sample);
					value = (grad / norm) * win;
				}
			}
		}
		fft_set_shared(index, value, 0.0f);
	}
	GroupMemoryBarrierWithGroupSync();
	fft_in_place(thread, push.fft_size);
	uint output_base = (channel * push.frames + frame) * push.freq_bins * 2;
	uint nyquist = push.freq_bins - 1;
	float inv_fft = 1.0f / float(push.fft_size);
	float interior_scale = 2.0f * inv_fft;
	for (uint bin = thread; bin < push.freq_bins; bin += 256) {
		if (bin == 0 || bin == nyquist) {
			store_f32(
				storage_buffers[push.grad_input_index],
				output_base + bin * 2,
				fft_shared_re(bin) * inv_fft);
			store_f32(
				storage_buffers[push.grad_input_index],
				output_base + bin * 2 + 1,
				0.0f);
		} else {
			store_f32(
				storage_buffers[push.grad_input_index],
				output_base + bin * 2,
				fft_shared_re(bin) * interior_scale);
			store_f32(
				storage_buffers[push.grad_input_index],
				output_base + bin * 2 + 1,
				fft_shared_im(bin) * interior_scale);
		}
	}
}
