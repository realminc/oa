// Split-sum BRDF integration LUT (Karis 2013): out.rg = (scale, bias) so
// specular IBL = prefiltered_env * (f0 * scale + bias). Baked once per device
// at 256x256 (x = NdotV, y = perceptual roughness); sampled by surface.frag.
//
// Donor approach: same 64-sample Hammersley + GGX importance-sampled
// integration used by Unreal's EnvBRDF and Filament's brdf_lut.

#include "../common/brdf.slang"

[[vk::binding(0, 0)]] RWTexture2D<float4> lut;

struct EnvBrdfPush {
	uint samples;
	uint _pad0;
	uint _pad1;
	uint _pad2;
};
[[vk::push_constant]] EnvBrdfPush pc;

static const uint LUT_SIZE = 256;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint2 tid : SV_DispatchThreadID) {
	if (tid.x >= LUT_SIZE || tid.y >= LUT_SIZE) {
		return;
	}
	float n_dot_v = (float(tid.x) + 0.5) / float(LUT_SIZE);
	float roughness = max((float(tid.y) + 0.5) / float(LUT_SIZE), 0.001);
	// Split-sum convention: N = +Z, V in the XZ plane.
	float3 n = float3(0.0, 0.0, 1.0);
	float3 v = float3(sqrt(1.0 - n_dot_v * n_dot_v), 0.0, n_dot_v);
	float alpha = roughness * roughness;
	float scale = 0.0;
	float bias = 0.0;
	[loop] for (uint i = 0; i < pc.samples; ++i) {
		float2 xi = hammersley(i, pc.samples);
		float3 h = importance_sample_ggx(xi, n, roughness);
		float3 l = normalize(2.0 * dot(v, h) * h - v);
		float n_dot_l = saturate(l.z);
		if (n_dot_l > 0.0) {
			float n_dot_h = saturate(h.z);
			float v_dot_h = saturate(dot(v, h));
			float g = ggx_geometry(n_dot_v, n_dot_l, alpha);
			float g_vis = g * v_dot_h / max(n_dot_h * n_dot_v, EPSILON);
			float fc = pow(1.0 - v_dot_h, 5.0);
			scale += (1.0 - fc) * g_vis;
			bias += fc * g_vis;
		}
	}
	lut[tid] = float4(scale / float(pc.samples), bias / float(pc.samples), 0.0, 0.0);
}
