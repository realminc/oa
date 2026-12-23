// Directional shadow depth and DoF translucent surface depth.
// Reuses the Surface UV transform, face culling, and alpha/transmission ABI.
#include "../material/material_common.slang"
#include "../material/surface_push.slang"
#include "../material/surface_material.slang"

[[vk::binding(9, 0)]] Sampler2D material_textures[BINDLESS_TEXTURE_CAPACITY];
[[vk::binding(10, 0)]] StructuredBuffer<MaterialParams> materials;

[shader("fragment")]
void main(SurfaceVertexOutput input, bool front_face : SV_IsFrontFace) {
	MaterialParams material = materials[pc.material_index];
	uint mode = material.inspection_mode;
	bool masked = (mode & GLB_ALPHA_MASK) != 0;
	bool blended = (mode & GLB_ALPHA_BLEND) != 0;
	if ((blended || material.transmission > 0.0) && surface_rejects_face(material, front_face)) {
		discard;
	}
	if (masked) {
		float2 uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_BASE_COLOR, material);
		float alpha = material_textures[material.tex_idx0.x].Sample(uv).a * material.opacity;
		if (alpha < material.alpha_cutoff) {
			discard;
		}
	} else if (blended && material.transmission == 0.0) {
		float alpha = material.opacity * ((mode & 0xFF) == 0
			? input.color.a
			: material_textures[material.tex_idx0.x].Sample(surface_map_uv(input.uv, input.uv1, GLB_UV1_BASE_COLOR, material)).a);
		if (alpha < 0.05) {
			discard;
		}
	}
}
