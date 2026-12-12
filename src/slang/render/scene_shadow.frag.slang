// Directional shadow depth. Reuse the Surface UV transform and cutout ABI.
#include "material_common.slang"
#include "surface_material.slang"

[[vk::binding(0, 1)]] Sampler2D base_color_texture;
[[vk::binding(3, 1)]] ConstantBuffer<MaterialParams> material;

[shader("fragment")]
void main(SurfaceVertexOutput input) {
	if ((material.inspection_mode & GLB_ALPHA_MASK) != 0) {
		float alpha = base_color_texture.Sample(surface_uv(input.uv, material)).a * material.opacity;
		if (alpha < material.alpha_cutoff) {
			discard;
		}
	}
}
