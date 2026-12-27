// Select the nearest surviving transparent fragment before Surface shading.
#include "../material/material_common.slang"
#include "../material/surface_push.slang"
#include "../material/surface_material.slang"

[[vk::binding(9, 0)]] Sampler2D material_textures[BINDLESS_TEXTURE_CAPACITY];
[[vk::binding(10, 0)]] StructuredBuffer<MaterialParams> materials;

#ifdef PEEL_MULTISAMPLE
[[vk::binding(0, 1)]] Texture2DMS<float> solid_depth;
[[vk::binding(1, 1)]] Texture2DMS<float> previous_depth;
#else
[[vk::binding(0, 1)]] Texture2D<float> solid_depth;
[[vk::binding(1, 1)]] Texture2D<float> previous_depth;
#endif

[shader("fragment")]
void main(SurfaceVertexOutput input, bool front_face : SV_IsFrontFace
#ifdef PEEL_MULTISAMPLE
	, uint sample_index : SV_SampleIndex
#endif
) {
	MaterialParams material = materials[pc.material_index];
	uint mode = material.inspection_mode;
	bool masked = (mode & GLB_ALPHA_MASK) != 0;
	bool blended = (mode & GLB_ALPHA_BLEND) != 0;
	float alpha = 1.0;
	if (masked || (blended && material.transmission == 0.0)) {
		alpha = material.opacity * ((mode & 0xFF) == 0
			? input.color.a
			: material_textures[material.tex_idx0.x].Sample(surface_map_uv(input.uv, input.uv1, GLB_UV1_BASE_COLOR, material)).a);
	}
	if (surface_rejects_face(material, front_face)
		|| (masked && alpha < material.alpha_cutoff)
		|| (blended && material.transmission == 0.0 && alpha <= 0.0)) {
		discard;
	}

	int2 pixel = int2(input.sv_position.xy);
#ifdef PEEL_MULTISAMPLE
	float solid = solid_depth.Load(pixel, sample_index);
	float previous = previous_depth.Load(pixel, sample_index);
	// Evaluate depth at the exact MSAA sample location (Mesa ANV 26.3+ may
	// interpolate FragCoord.z at pixel center even with SV_SampleIndex).
	float3 sample_world = EvaluateAttributeAtSample(input.world_position, sample_index);
	float4 sample_clip = mul(float4(sample_world, 1.0), pc.world_to_clip);
	float depth = sample_clip.z / sample_clip.w;
	float tolerance = max(depth * 9.53674316e-7, 1e-6);
#else
	float solid = solid_depth.Load(int3(pixel, 0));
	float previous = previous_depth.Load(int3(pixel, 0));
	float depth = input.sv_position.z;
	// Reserve a few D32 ULPs for fixed-function depth interpolation rounding (Reverse-Z).
	float tolerance = max(depth * 2.38418579e-7, 1e-10);
#endif
	if (depth <= solid || (pc.peel_previous != 0 && depth >= previous - tolerance)) {
		discard;
	}
}
