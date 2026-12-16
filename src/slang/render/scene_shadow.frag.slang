// Directional shadow depth and DoF translucent surface depth.
// Reuses the Surface UV transform, face culling, and alpha/transmission ABI.
#include "material_common.slang"
#include "surface_material.slang"

[[vk::binding(0, 1)]] Sampler2D base_color_texture;
[[vk::binding(3, 1)]] ConstantBuffer<MaterialParams> material;

[shader("fragment")]
void main(SurfaceVertexOutput input, bool front_face : SV_IsFrontFace) {
	uint mode = material.inspection_mode;
	bool masked = (mode & GLB_ALPHA_MASK) != 0;
	bool blended = (mode & GLB_ALPHA_BLEND) != 0;
	if ((blended || material.transmission > 0.0) && surface_rejects_face(material, front_face)) {
		discard;
	}
	if (masked) {
		float2 uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_BASE_COLOR, material);
		float alpha = base_color_texture.Sample(uv).a * material.opacity;
		if (alpha < material.alpha_cutoff) {
			discard;
		}
	} else if (blended && material.transmission == 0.0) {
		float alpha = material.opacity * ((mode & 0xFF) == 0
			? input.color.a
			: base_color_texture.Sample(surface_map_uv(input.uv, input.uv1, GLB_UV1_BASE_COLOR, material)).a);
		if (alpha < 0.05) {
			discard;
		}
	}
}
