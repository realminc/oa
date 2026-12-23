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

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
	local_hist[gidx] = 0u;
	GroupMemoryBarrierWithGroupSync();

	if (tid.x < pc.width && tid.y < pc.height) {
		float4 px = hdr_image.Load(int3(int2(tid.xy), 0));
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
				uint w = max(uint(round(alpha * 16.0)), 1u);
				InterlockedAdd(local_hist[lum_to_bin(lum)], w);
			}
		}
		if (pc.dome_fill > 0.0 && alpha < 0.999) {
			uint w = max(uint(round((1.0 - alpha) * 16.0)), 1u);
			InterlockedAdd(local_hist[lum_to_bin(pc.dome_fill)], w);
		}
	}

	GroupMemoryBarrierWithGroupSync();
	uint count = local_hist[gidx];
	if (count > 0u) {
		InterlockedAdd(histogram[gidx], count);
	}
}
