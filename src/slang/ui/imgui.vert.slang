// Dear ImGui v1.92.8-docking imgui_impl_vulkan.cpp, vertex shader.
// Mechanical Slang translation using the existing OA compositor viewport.
struct PushConstants {
	float2 scale;
	float2 translate;
	uint premultiplied;
};

[[vk::push_constant]] PushConstants pc;

struct Vertex {
	[[vk::location(0)]] float2 position : POSITION;
	[[vk::location(1)]] float2 uv : TEXCOORD0;
	[[vk::location(2)]] float4 color : COLOR0;
};

struct Varyings {
	float4 position : SV_Position;
	[[vk::location(0)]] float2 uv : TEXCOORD0;
	[[vk::location(1)]] float4 color : COLOR0;
};

[shader("vertex")]
Varyings main(Vertex vertex) {
	Varyings output;
	output.position = float4(vertex.position * pc.scale + pc.translate, 0.0, 1.0);
	output.uv = vertex.uv;
	output.color = vertex.color;
	return output;
}
