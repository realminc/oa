// GPU compute exposure adaptation — 1 workgroup of 256 threads reduces the
// 256-bin log2-luminance histogram, trims extreme outlier tails, clamps to
// ±4 EV around the analytic scene lighting estimate, adapts smoothly in
// log-space, writes resolved_exposure to exposure_state[0], and clears the
// histogram for the next frame.

struct ExposureAdaptPush {
	float analytic_luminance;
	float target_midtone;
	uint  reset_adaptation;
	float _pad;
};

[[vk::push_constant]] ExposureAdaptPush pc;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> histogram;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> exposure_state;

static const float MIN_LOG2_LUM = -16.0;
static const float MAX_LOG2_LUM = 24.0;
static const float LOG2_RANGE = MAX_LOG2_LUM - MIN_LOG2_LUM;

groupshared uint bin_counts[256];
groupshared uint prefix_counts[256];
groupshared float weighted_lum[256];
groupshared float weighted_cnt[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint gidx : SV_GroupIndex) {
	uint c = histogram[gidx];
	// Clear histogram in-place so the next frame needs zero host/fill overhead.
	histogram[gidx] = 0u;
	bin_counts[gidx] = c;
	prefix_counts[gidx] = c;
	GroupMemoryBarrierWithGroupSync();

	// Inclusive prefix sum over 256 bins to locate percentile trim bounds.
	for (uint offset = 1u; offset < 256u; offset <<= 1u) {
		uint add = gidx >= offset ? prefix_counts[gidx - offset] : 0u;
		GroupMemoryBarrierWithGroupSync();
		prefix_counts[gidx] += add;
		GroupMemoryBarrierWithGroupSync();
	}

	uint total = prefix_counts[255];
	uint low_cut = total / 20u;           // trim bottom 5% pitch-black outliers
	uint high_cut = total - total / 50u;  // trim top 2% specular fireflies
	uint end_pos = prefix_counts[gidx];
	uint start_pos = end_pos - c;
	uint keep_start = max(start_pos, low_cut);
	uint keep_end = min(end_pos, high_cut);
	uint kept = keep_end > keep_start ? (keep_end - keep_start) : 0u;

	float bin_log2 = MIN_LOG2_LUM + (float(gidx) / 255.0) * LOG2_RANGE;
	float bin_lum = exp2(bin_log2);
	weighted_lum[gidx] = float(kept) * bin_lum;
	weighted_cnt[gidx] = float(kept);
	GroupMemoryBarrierWithGroupSync();

	for (uint stride = 128u; stride > 0u; stride >>= 1u) {
		if (gidx < stride) {
			weighted_lum[gidx] += weighted_lum[gidx + stride];
			weighted_cnt[gidx] += weighted_cnt[gidx + stride];
		}
		GroupMemoryBarrierWithGroupSync();
	}

	if (gidx == 0u) {
		float analytic = max(pc.analytic_luminance, 0.0);
		float hist_mean = weighted_cnt[0] > 0.0 ? (weighted_lum[0] / weighted_cnt[0]) : analytic;
		float clamped_mean = analytic > 0.0
			? clamp(hist_mean, analytic * 0.0625, analytic * 16.0)
			: hist_mean;
		float prev_adapted = exposure_state[0].y;
		// On reset (scene/environment switch) adopt the analytic estimate —
		// the meter only refines it from the next frame on, matching the
		// retired CPU path's one-frame-latent semantics.
		float adapted = clamped_mean;
		if (pc.reset_adaptation != 0u && analytic > 0.0) {
			adapted = analytic;
		}
		if (pc.reset_adaptation == 0u && prev_adapted > 0.0 && isfinite(prev_adapted) && clamped_mean > 0.0) {
			adapted = abs(prev_adapted - clamped_mean) > prev_adapted * 1e-6
				? exp(0.5 * (log(prev_adapted) + log(clamped_mean)))
				: clamped_mean;
		}
		float resolved = (adapted > 0.0 && isfinite(adapted))
			? clamp(pc.target_midtone / adapted, 1e-7, 1e7)
			: 1.0;
		exposure_state[0] = float4(resolved, adapted, hist_mean, 1.0 / resolved);
	}
}
