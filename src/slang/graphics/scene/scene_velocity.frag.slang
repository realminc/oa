// Per-Object Rigid & GPU-Skinned Motion Vector Fragment Shader (Wave 4D).
//
// Writes `(prev_unjit_ndc - cur_jit_ndc) * 0.5` into `R16G16_SFLOAT`.
// Consumers (`scene_taa.comp.slang`, `scene_temporal.comp.slang`) add `jitter_uv`
// to recover exact unjittered `prev_uv - cur_uv` motion vectors.

struct VelocityFragIn {
	float4 cur_clip  : TEXCOORD0;
	float4 prev_clip : TEXCOORD1;
};

[shader("fragment")]
float2 main(VelocityFragIn input) : SV_Target0 {
	float cw = abs(input.cur_clip.w) > 1e-6 ? input.cur_clip.w : (input.cur_clip.w < 0.0 ? -1e-6 : 1e-6);
	float pw = abs(input.prev_clip.w) > 1e-6 ? input.prev_clip.w : (input.prev_clip.w < 0.0 ? -1e-6 : 1e-6);
	float2 cur_ndc = input.cur_clip.xy / cw;
	float2 prev_ndc = input.prev_clip.xy / pw;
	return (prev_ndc - cur_ndc) * 0.5;
}
