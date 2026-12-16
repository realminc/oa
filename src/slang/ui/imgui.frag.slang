// Dear ImGui v1.92.8-docking imgui_impl_vulkan.cpp, fragment shader.
// Combined sampler reuse and premultiplied alpha adapt the donor's
// sampled-color product to OA's compositor and native viewport frames.
struct PushConstants {
	float2 scale;
	float2 translate;
	uint premultiplied;
};

[[vk::push_constant]] PushConstants pc;
[[vk::binding(0, 0)]] Sampler2D source;

[shader("fragment")]
float4 main(
	[[vk::location(0)]] float2 uv : TEXCOORD0,
	[[vk::location(1)]] float4 color : COLOR0
) : SV_Target0 {
	float4 sample_color = source.Sample(uv);
	float4 result = sample_color * color;
	float alpha_scale = pc.premultiplied != 0 ? color.a : result.a;
	return float4(result.rgb * alpha_scale, result.a);
}
