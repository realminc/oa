// ── Material parameters uniform buffer ───────────────────────────────────────
// Descriptor set 1, binding 3.  Holds per-draw material scalars.
struct MaterialParams {
	float3 base_color;        float  metalness;
	float  roughness;         float  normal_scale;
	float  specular_ior;      float  emission_scale;
	float3 specular_tint;     float  opacity;
	float3 emission_color;    uint   inspection_mode;
	float2 uv_scale;          float2 uv_offset;
	float  occlusion_strength; float uv_rotation;
	uint   unlit;             float alpha_cutoff;
};

// Shader ABI for render::GlbDisplayMode and the per-material flags.
static const uint GLB_BASE_COLOR = 1;
static const uint GLB_WIREFRAME = 2;
static const uint GLB_SHADED = 3;
static const uint GLB_TEXTURED = 4;
static const uint GLB_SINGLE_SIDED = 1 << 8;
static const uint GLB_HAS_NORMAL = 1 << 9;
static const uint GLB_ALPHA_MASK = 1 << 10;
static const uint GLB_ALPHA_BLEND = 1 << 11;

float2 surface_uv(float2 uv, MaterialParams material) {
	// ── UV transform ─────────────────────────────────────────────────────────
	// KHR_texture_transform order: scale, rotate, translate.
	float2 scaled_uv = uv * material.uv_scale;
	float uv_cos = cos(material.uv_rotation);
	float uv_sin = sin(material.uv_rotation);
	return float2(
		scaled_uv.x * uv_cos - scaled_uv.y * uv_sin,
		scaled_uv.x * uv_sin + scaled_uv.y * uv_cos
	) + material.uv_offset;
}
