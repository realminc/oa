// GPU compute 256-bin log2-luminance histogram over the linear HDR scene
// attachment. Accumulates per-workgroup in groupshared memory and flushes once
// per non-zero bin into the global histogram SSBO (eliminating host mip
// readback for auto-exposure).

struct ExposureHistPush {
	uint width;
	uint height;
	float dome_fill;
	uint premultiplied;
};

[[vk::push_constant]] ExposureHistPush pc;
[[vk::binding(0, 0)]] Texture2D<float4> hdr_image;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> histogram;

static const float MIN_LOG2_LUM = -16.0;
static const float MAX_LOG2_LUM = 24.0;
static const float INV_LOG2_RANGE = 1.0 / (MAX_LOG2_LUM - MIN_LOG2_LUM);

groupshared uint local_hist[256];

uint lum_to_bin(float lum) {
	float log_l = log2(max(lum, 1.5258789e-5));
	float t = saturate((log_l - MIN_LOG2_LUM) * INV_LOG2_RANGE);
	return min(uint(t * 255.0 + 0.5), 255u);
}

// Wave-coalesced shared histogram add: when a wave hits a uniform bin (e.g.
// sky or studio backdrop), collapse 32-64 shared atomics into 1 WaveActiveSum.
void wave_hist_add(bool active, uint bin, uint weight) {
	if (!WaveActiveAnyTrue(active)) {
		return;
	}
	uint first_bin = WaveReadLaneFirst(active ? bin : 0xffffffffu);
	// Check whether every active lane targets the same bin.
	uint sentinel_bin = active ? bin : first_bin;
	if (first_bin != 0xffffffffu && WaveActiveAllEqual(sentinel_bin)) {
		uint total_w = WaveActiveSum(active ? weight : 0u);
		if (WaveIsFirstLane() && total_w > 0u) {
			InterlockedAdd(local_hist[first_bin], total_w);
		}
	} else if (active) {
		InterlockedAdd(local_hist[bin], weight);
	}
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
	local_hist[gidx] = 0u;
	GroupMemoryBarrierWithGroupSync();

	uint dome_bin = pc.dome_fill > 0.0 ? lum_to_bin(pc.dome_fill) : 0u;
	uint2 base_px = tid.xy * 2u;
	uint dome_total = 0u;

	// Process a 2x2 pixel block per thread (4x fewer workgroups & global flushes).
	[unroll] for (uint dy = 0u; dy < 2u; ++dy) {
		[unroll] for (uint dx = 0u; dx < 2u; ++dx) {
			uint2 px_coord = base_px + uint2(dx, dy);
			bool has_fg = false;
			uint fg_bin = 0u;
			uint fg_w = 0u;
			if (px_coord.x < pc.width && px_coord.y < pc.height) {
				float4 px = hdr_image.Load(int3(int2(px_coord), 0));
				float alpha = saturate(px.a);
				// Quantize pixel weight into 16 sub-units so fractional alpha coverage
				// stays exact while avoiding u32 overflow up to 8K viewports.
				if (alpha > 1e-4) {
					float3 rgb = max(px.rgb, 0.0);
					if (pc.premultiplied != 0u) {
						rgb /= alpha;
					}
					float lum = dot(rgb, float3(0.2126, 0.7152, 0.0722));
					if (isfinite(lum) && lum > 0.0) {
						has_fg = true;
						fg_bin = lum_to_bin(lum);
						fg_w = max(uint(round(alpha * 16.0)), 1u);
					}
				}
				if (pc.dome_fill > 0.0 && alpha < 0.999) {
					dome_total += max(uint(round((1.0 - alpha) * 16.0)), 1u);
				}
			}
			wave_hist_add(has_fg, fg_bin, fg_w);
		}
	}

	// Accumulate dome fill across the whole wave with a single shared atomic.
	if (pc.dome_fill > 0.0) {
		uint wave_dome = WaveActiveSum(dome_total);
		if (WaveIsFirstLane() && wave_dome > 0u) {
			InterlockedAdd(local_hist[dome_bin], wave_dome);
		}
	}

	GroupMemoryBarrierWithGroupSync();
	uint count = local_hist[gidx];
	if (count > 0u) {
		InterlockedAdd(histogram[gidx], count);
	}
}
