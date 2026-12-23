// Half-resolution separable depth-aware bilateral blur for SSAO + SSGI.
//
// Pass 0 (axis = (1, 0)): ss_a -> ss_b.
// Pass 1 (axis = (0, 1)): ss_b -> ss_a.

struct SsBlurPush {
	uint full_width;
	uint full_height;
	uint half_width;
	uint half_height;
	int axis_x;
	int axis_y;
	float softness;
	float projection_zz;
	float projection_tz;
	float projection_zw;
	float projection_tw;
};

[[vk::push_constant]] SsBlurPush pc;
[[vk::binding(1, 0)]] Texture2D<float> scene_depth;
[[vk::binding(7, 0)]] RWTexture2D<float4> ss_a;
[[vk::binding(8, 0)]] RWTexture2D<float4> ss_b;

float linear_z(float depth) {
	return abs(fma(-depth, pc.projection_tw, pc.projection_tz)
		/ fma(depth, pc.projection_zw, -pc.projection_zz));
}

float4 read_src(int2 p) {
	return pc.axis_x != 0 ? ss_a[p] : ss_b[p];
}

void write_dst(int2 p, float4 v) {
	if (pc.axis_x != 0) {
		ss_b[p] = v;
	} else {
		ss_a[p] = v;
	}
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
	int2 half_px = int2(tid.xy);
	int2 half_size = int2(int(pc.half_width), int(pc.half_height));
	if (half_px.x >= half_size.x || half_px.y >= half_size.y) {
		return;
	}
	int2 full_size = int2(int(pc.full_width), int(pc.full_height));
	int2 center_full = min(half_px * 2, full_size - 1);
	float center_d = scene_depth.Load(int3(center_full, 0));
	float4 center_val = read_src(half_px);
	if (center_d >= 1.0 || pc.softness <= 0.0) {
		write_dst(half_px, center_val);
		return;
	}

	float center_z = linear_z(center_d);
	float depth_sigma = max(center_z * 0.035, 0.02);
	int step_px = max(1, int(round(pc.softness)));
	int2 axis = int2(pc.axis_x, pc.axis_y);
	const float kernel_w[3] = { 1.0, 0.65, 0.25 };

	float4 sum = center_val;
	float w_sum = 1.0;
	[unroll] for (int k = 1; k <= 2; ++k) {
		[unroll] for (int s = -1; s <= 1; s += 2) {
			int2 tap_half = clamp(half_px + axis * (k * step_px * s), int2(0, 0), half_size - 1);
			int2 tap_full = min(tap_half * 2, full_size - 1);
			float tap_d = scene_depth.Load(int3(tap_full, 0));
			if (tap_d < 1.0) {
				float dz = abs(linear_z(tap_d) - center_z);
				float w = kernel_w[k] * saturate(pc.softness) * exp(-dz * dz / (2.0 * depth_sigma * depth_sigma));
				sum += read_src(tap_half) * w;
				w_sum += w;
			}
		}
	}
	write_dst(half_px, sum / max(w_sum, 1e-5));
}
