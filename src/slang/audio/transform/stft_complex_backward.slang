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
	uint samples;
	uint frames;
	uint freq_bins;
	uint center;
};
[[vk::push_constant]] PushConstants push;
[[vk::binding(0, 0)]] RWByteAddressBuffer storage_buffers[];

[kernel_name("stft_complex_backward")]
[domain("audio")]
[variant("generic")]
[dtype("f32")]
[status("experimental")]
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint3 group_thread : SV_GroupThreadID) {
	uint frame = group_id.x, channel = group_id.z, thread = group_thread.x;
	if (frame >= push.frames || channel >= push.channels) return;
	uint input_base = (channel * push.frames + frame) * push.freq_bins * 2;
	uint nyquist = push.freq_bins - 1;
	for (uint bin = thread; bin < push.fft_size; bin += 256) {
		if (bin == 0 || bin == nyquist) {
			fft_set_shared(
				bin,
				load_f32(storage_buffers[push.grad_output_index], input_base + bin * 2),
				0.0f);
		} else if (bin < push.freq_bins) {
			fft_set_shared(
				bin,
				0.5f * load_f32(storage_buffers[push.grad_output_index], input_base + bin * 2),
				0.5f * load_f32(storage_buffers[push.grad_output_index], input_base + bin * 2 + 1));
		} else {
			uint mirror = push.fft_size - bin;
			fft_set_shared(
				bin,
				0.5f * load_f32(storage_buffers[push.grad_output_index], input_base + mirror * 2),
				-0.5f * load_f32(storage_buffers[push.grad_output_index], input_base + mirror * 2 + 1));
		}
	}
	GroupMemoryBarrierWithGroupSync();
	ifft_unscaled_in_place(thread, push.fft_size);
	int center_offset = push.center != 0 ? int(push.fft_size / 2) : 0;
	int frame_start = int(frame * push.hop_size) - center_offset;
	for (uint index = thread; index < push.fft_size; index += 256) {
		int sample = frame_start + int(index);
		if (sample >= 0 && sample < int(push.samples)) {
			float window = audio_window_value(index, push.win_size, push.window);
			atomic_add_f32(
				storage_buffers[push.grad_input_index],
				channel * push.samples + uint(sample),
				fft_shared_re(index) * window);
		}
	}
}
