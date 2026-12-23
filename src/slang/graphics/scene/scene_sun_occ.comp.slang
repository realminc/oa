// 1-thread compute sun-flare disk occlusion test.
//
// Evaluates the 5 HDR coverage taps around the projected sun disk ONCE per
// frame and writes the resulting visibility factor into exposure_state[1].x,
// eliminating 5 redundant full-screen texture fetches per pixel in scene_post.

struct SunOccPush {
	float2 sun_xy;
	float2 tap_delta;
	uint active;
};

[[vk::push_constant]] SunOccPush pc;
[[vk::binding(0, 0)]] Sampler2D hdr_texture;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> exposure_state;

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
	if (pc.active == 0u) {
		exposure_state[1] = float4(0.0, 0.0, 0.0, 0.0);
		return;
	}
	float covered = hdr_texture.SampleLevel(pc.sun_xy, 0.0).a;
	covered += hdr_texture.SampleLevel(pc.sun_xy + float2(pc.tap_delta.x, 0.0), 0.0).a;
	covered += hdr_texture.SampleLevel(pc.sun_xy - float2(pc.tap_delta.x, 0.0), 0.0).a;
	covered += hdr_texture.SampleLevel(pc.sun_xy + float2(0.0, pc.tap_delta.y), 0.0).a;
	covered += hdr_texture.SampleLevel(pc.sun_xy - float2(0.0, pc.tap_delta.y), 0.0).a;
	float vis = saturate(1.0 - covered * 0.2);
	exposure_state[1] = float4(vis, 0.0, 0.0, 0.0);
}
