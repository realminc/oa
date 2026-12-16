// Punctual light types and evaluation loop — shared by Surface.
//
// Supports up to MAX_DIRECTIONAL_LIGHTS directional lights and
// MAX_POINT_LIGHTS point/spot lights stored in a uniform buffer bound at
// descriptor set 0, binding 0.
//
// Donor: oacpp/source/cpp/lib/oa/render/shader/graphics/lights.slang
// Adaptation: spot angle support stubbed (cone_angle = 0 → omnidirectional);
// the GLB studio key accepts filtered shadow visibility.

#ifndef OA_LIGHTS_SLANG
#define OA_LIGHTS_SLANG

static const int MAX_DIRECTIONAL_LIGHTS = 8;
static const int MAX_POINT_LIGHTS       = 16;

// ── Light structures (std140 layout) ─────────────────────────────────────────

struct DirectionalLight {
	float3 direction;     // world-space, unit vector pointing FROM surface TOWARD source
	float  intensity;     // linear, lux-equivalent
	float3 color;         // linear RGB
	float  _pad;
};

struct PointLight {
	float3 position;      // world-space
	float  intensity;     // linear, lumens
	float3 color;         // linear RGB
	float  radius;        // smooth falloff window; 0 = no falloff
};

struct SceneLights {
	DirectionalLight directional[MAX_DIRECTIONAL_LIGHTS];
	PointLight       point[MAX_POINT_LIGHTS];
	int              directional_count;
	int              point_count;
	float            exposure;       // linear exposure multiplier (1.0 = neutral)
	float            ambient_scale;  // flat ambient intensity when IBL is off
	float3           ambient_color;  // flat ambient color
	int              use_ibl;        // 1 = use IBL, 0 = use flat ambient
	float3           camera_position; // world-space GLB preview eye
	int              use_key_shadow;
	row_major float4x4 key_view_projection;
	float4 orthographic_view; // xyz toward camera, w set for orthographic projection
	float ground_shadow_softness; // floor filter spacing in shadow-map texels
	float tone_mapping_strength; // scene resolve blend, 0 to 1
	float ambient_occlusion_softness; // bilateral filter spacing in pixels
	float bloom_strength; // HDR bloom additive strength
	float bloom_threshold; // HDR bloom soft-knee luminance threshold
	float indirect_strength; // screen-space indirect bounce strength
	float indirect_radius; // screen-space indirect sampling radius multiplier
	float ssr_strength; // screen-space specular reflection strength
	row_major float4x4 view_projection; // camera world-to-clip matrix for SSR
	float4 gi_grid_min; // xyz = probe grid min, w = world GI strength
	float4 gi_grid_inv_cell; // xyz = 1 / cell_size, w = mean cell_size
	int4 gi_grid_dims; // xyz = probe counts (nx, ny, nz), w = world GI enabled (0/1)
	float4 ssr_params; // x = max_roughness, y = max_distance, z = thickness_scale, w = reserved
	float4 dof_params; // x = focus_distance, y = coc_scale_px, z = max_blur_px, w = aperture_blades
};

// ── Distance attenuation ──────────────────────────────────────────────────────

// Smooth window falloff matching Unreal / Filament:
//   atten = (1 - (d/r)^4)^2 / (d^2 + soft^2)
// Falls to 0 at d == r; soft radius scales with the light's influence range.
float point_attenuation(float dist_sq, float radius) {
	if (radius <= 0.0) { return 1.0 / (dist_sq + 1.0); }
	float r2 = radius * radius;
	float ratio = dist_sq / max(r2, 1e-8);
	float w = saturate(1.0 - ratio * ratio);
	float soft_sq = max(r2 * 0.015, 1e-6);
	return (w * w) / (dist_sq + soft_sq);
}

// ── Directional light contribution ───────────────────────────────────────────

float3 evaluate_directional(
	DirectionalLight light,
	float3           normal,           // world normal (unit)
	float3           view_dir,         // unit vector from surface toward camera
	float3           base_color,
	float3           f0,
	float            alpha,
	float            metalness,
	float            diffuse_roughness,
	float4           tangent,
	float4           scattering,
	float3           wrap,
	float4           fuzz
) {
	float3 l = normalize(light.direction);
	float3 brdf = brdf_direct(base_color, f0, normal, view_dir, l, alpha, metalness, diffuse_roughness, tangent, scattering, wrap, fuzz);
	return brdf * light.color * light.intensity;
}

// ── Point light contribution ──────────────────────────────────────────────────

float3 evaluate_point(
	PointLight light,
	float3     surface_pos,
	float3     normal,
	float3     view_dir,
	float3     base_color,
	float3     f0,
	float      alpha,
	float      metalness,
	float      diffuse_roughness,
	float4     tangent,
	float4     scattering,
	float3     wrap,
	float4     fuzz
) {
	float3 delta  = light.position - surface_pos;
	float  dist_sq = dot(delta, delta);
	float3 l       = delta / sqrt(max(dist_sq, 1e-8));
	float atten = point_attenuation(dist_sq, light.radius);
	float3 brdf = brdf_direct(base_color, f0, normal, view_dir, l, alpha, metalness, diffuse_roughness, tangent, scattering, wrap, fuzz);
	return brdf * light.color * light.intensity * atten;
}

// ── Full scene light accumulation loop ───────────────────────────────────────

float3 evaluate_all_lights(
	SceneLights lights,
	float3      surface_pos,
	float3      normal,
	float3      view_dir,
	float3      base_color,
	float3      f0,
	float       alpha,
	float       metalness,
	float       key_visibility = 1.0,
	float       diffuse_roughness = 0.0,
	float4      tangent = float4(0.0),
	float4      scattering = float4(0.0),
	float3      wrap = float3(0.0),
	float4      fuzz = float4(0.0, 0.0, 0.0, -1.0)
) {
	float3 radiance = float3(0.0, 0.0, 0.0);

	int num_dir = clamp(lights.directional_count, 0, MAX_DIRECTIONAL_LIGHTS);
	for (int i = 0; i < num_dir; ++i)	{
		radiance += evaluate_directional(
			lights.directional[i], normal, view_dir,
			base_color, f0, alpha, metalness, diffuse_roughness, tangent, scattering, wrap, fuzz
		) * (i == 0 ? key_visibility : 1.0);
	}

	int num_pt = clamp(lights.point_count, 0, MAX_POINT_LIGHTS);
	for (int j = 0; j < num_pt; ++j) {
		radiance += evaluate_point(
			lights.point[j], surface_pos, normal, view_dir,
			base_color, f0, alpha, metalness, diffuse_roughness, tangent, scattering, wrap, fuzz
		);
	}

	return radiance * lights.exposure;
}

#endif // OA_LIGHTS_SLANG
