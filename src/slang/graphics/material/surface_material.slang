// ── Material parameters storage buffer ───────────────────────────────────────
// Descriptor set 0, binding 10 (`StructuredBuffer<MaterialParams> materials`).
// 288-byte stride: 208 bytes of material scalars followed by 20 bindless
// texture indices (slot 0 = white fallback) packed into 5× uint4 (10 stock
// PBR slots + 10 material-graph slots).
struct MaterialParams {
	float3 base_color;        float  metalness;
	float  roughness;         float  normal_scale;
	float  specular_ior;      float  emission_scale;
	float3 specular_color;     float  opacity;
	float3 emission_color;    uint   inspection_mode;
	float2 uv_scale;          float2 uv_offset;
	float  occlusion_strength; float uv_rotation;
	uint   unlit;             float alpha_cutoff;
	float transmission;
	float coat_weight;
	float coat_roughness;
	float coat_ior;
	float coat_normal_scale;
	float diffuse_roughness;
	float volume_thickness;
	float attenuation_distance;
	float3 attenuation_color; float specular_anisotropy;
	float3 coat_color; float specular_anisotropy_rotation;
	float3 sheen_color; float sheen_weight;
	float3 subsurface_color; float subsurface_weight;
	float3 subsurface_radius; float sheen_roughness;
	// Bindless texture table indices into `material_textures[]`:
	//   tex_idx0: (base_color, orm, normal, occlusion)
	//   tex_idx1: (emission, transmission, coat_weight, coat_roughness)
	//   tex_idx2: (coat_normal, thickness, graph0, graph1)
	//   tex_idx3: (graph2, graph3, graph4, graph5)
	//   tex_idx4: (graph6, graph7, graph8, graph9)
	uint4 tex_idx0;
	uint4 tex_idx1;
	uint4 tex_idx2;
	uint4 tex_idx3;
	uint4 tex_idx4;
};

static const uint BINDLESS_TEXTURE_CAPACITY = 1024;

// Per-lobe override bits set by `OA_MATERIAL_GRAPH` statements so graph-driven
// channels cleanly replace legacy imported ORM/coat/transmission/normal maps
// instead of double-multiplying them.
static const uint OA_GRAPH_ROUGHNESS      = 1 << 0;
static const uint OA_GRAPH_METALNESS      = 1 << 1;
static const uint OA_GRAPH_EMISSION       = 1 << 2;
static const uint OA_GRAPH_TRANSMISSION   = 1 << 3;
static const uint OA_GRAPH_THICKNESS      = 1 << 4;
static const uint OA_GRAPH_COAT_WEIGHT    = 1 << 5;
static const uint OA_GRAPH_COAT_ROUGHNESS = 1 << 6;
static const uint OA_GRAPH_NORMAL         = 1 << 7;
static const uint OA_GRAPH_OCCLUSION      = 1 << 8;

// Shader ABI for render::SceneDisplayMode and the per-material flags.
static const uint GLB_BASE_COLOR = 1;
static const uint GLB_WIREFRAME = 2;
static const uint GLB_SHADED = 3;
static const uint GLB_TEXTURED = 4;
static const uint GLB_RENDERED = 5;
static const uint GLB_SINGLE_SIDED = 1 << 8;
static const uint GLB_HAS_NORMAL = 1 << 9;
static const uint GLB_ALPHA_MASK = 1 << 10;
static const uint GLB_ALPHA_BLEND = 1 << 11;
static const uint GLB_HAS_COAT_NORMAL = 1 << 12;
static const uint GLB_AUTHORED_VOLUME = 1 << 13;
static const uint GLB_FLIP_NORMAL_Y = 1 << 14;
// Per-map secondary UV channel selectors (bits 16..=25 mirror material texture slots 0..=9).
static const uint GLB_UV1_BASE_COLOR = 1 << 16;
static const uint GLB_UV1_ORM = 1 << 17;
static const uint GLB_UV1_NORMAL = 1 << 18;
static const uint GLB_UV1_OCCLUSION = 1 << 19;
static const uint GLB_UV1_EMISSION = 1 << 20;
static const uint GLB_UV1_TRANSMISSION = 1 << 21;
static const uint GLB_UV1_COAT_WEIGHT = 1 << 22;
static const uint GLB_UV1_COAT_ROUGHNESS = 1 << 23;
static const uint GLB_UV1_COAT_NORMAL = 1 << 24;
static const uint GLB_UV1_THICKNESS = 1 << 25;

bool surface_rejects_face(MaterialParams material, bool front_face) {
	return !front_face && ((material.inspection_mode & GLB_SINGLE_SIDED) != 0
		|| material.volume_thickness > 0.0);
}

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

float2 surface_map_uv(float2 uv0, float2 uv1, uint uv1_flag, MaterialParams material) {
	return surface_uv((material.inspection_mode & uv1_flag) != 0 ? uv1 : uv0, material);
}


float3 surface_decode_imported_normal(float3 texel, MaterialParams material) {
	float3 normal = texel * 2.0 - 1.0;
	normal.xy *= material.normal_scale;
	if ((material.inspection_mode & GLB_FLIP_NORMAL_Y) != 0) {
		normal.y = -normal.y;
	}
	return normal;
}
