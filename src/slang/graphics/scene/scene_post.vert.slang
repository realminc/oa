// ScenePost vertex — fullscreen triangle from SV_VertexID, no vertex buffer.
// The post resolve samples the HDR scene attachment and writes the display
// image; one triangle covers the viewport. Vulkan's viewport maps NDC y = -1
// to image row 0, so the UV follows the clip position without a flip.

struct ScenePostVertexOutput {
	float4 sv_position : SV_Position;
	float2 uv          : TEXCOORD0;
};

[shader("vertex")]
ScenePostVertexOutput main(uint vertex_id : SV_VertexID) {
	const float2 positions[3] = {
		float2(-1.0, -1.0),
		float2(3.0, -1.0),
		float2(-1.0, 3.0),
	};
	float2 position = positions[vertex_id % 3U];
	ScenePostVertexOutput output;
	output.sv_position = float4(position, 0.0, 1.0);
	output.uv = position * 0.5 + 0.5;
	return output;
}
