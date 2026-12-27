// ScenePost compute resolve — single-dispatch [8,8,1] HDR resolve writing
// directly into storage display/TAA-staging color (eliminating the fullscreen
// triangle dynamic render pass when storage writes are supported).
#define OA_SCENE_POST_NO_FRAG_MAIN
#include "scene_post.frag.slang"

[[vk::binding(13, 0)]] RWTexture2D<float4> out_color;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
	uint width, height, mip_levels;
	hdr_texture.GetDimensions(0, width, height, mip_levels);
	if (tid.x >= width || tid.y >= height) {
		return;
	}
	int2 size = int2(width, height);
	int2 pixel = int2(tid.xy);
	float2 uv = (float2(pixel) + 0.5) / float2(size);
	out_color[pixel] = evaluate_scene_post(pixel, size, uv, mip_levels);
}
