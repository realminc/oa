// Punctual light types and evaluation loop — shared by Surface.
//
// Supports up to MAX_DIRECTIONAL_LIGHTS directional lights,
// MAX_POINT_LIGHTS point lights, and MAX_SPOT_LIGHTS cone spot lights
// stored in a uniform buffer bound at descriptor set 0, binding 0.
//
// Donor: oacpp/source/cpp/lib/oa/render/shader/graphics/lights.slang
// Adaptation: spot lights carry a smooth inner/outer cone window; the
// GLB studio key accepts filtered shadow visibility.

#ifndef OA_LIGHTS_SLANG
#define OA_LIGHTS_SLANG

static const int MAX_DIRECTIONAL_LIGHTS = 8;
static const int MAX_POINT_LIGHTS       = 16;
static const int MAX_SPOT_LIGHTS        = 8;
static const uint MAX_CLUSTERED_LIGHTS  = 512u;
static const uint FROXEL_X              = 16u;
static const uint FROXEL_Y              = 9u;
static const uint FROXEL_Z              = 24u;
static const uint CLUSTER_INDEX_CAPACITY = 65536u;

// Unified 64-byte local light record for Clustered 3D Froxel culling (Wave 3B).
// When `cone_inner_cos > 1.5` the record is an omnidirectional point light;
// otherwise it is a spot cone along `direction` with `cone_inner_cos`/`cone_outer_cos`.
struct ClusteredLight {
	float3 position;         // world-space position
	float  intensity;        // linear candela-equivalent
	float3 color;            // linear RGB
	float  radius;           // smooth falloff window; <= 0 = infinite range
	float3 direction;        // spot world-space unit axis
	float  cone_inner_cos;   // spot cos(inner), or 2.0 sentinel for point light
	float3 cull_view_center; // view-space tight bounding-sphere center
	float  cone_outer_cos;   // spot cos(outer)
};

// ── Light structures (std140 layout) ─────────────────────────────────────────

struct DirectionalLight {
	float3 direction;     // world-space, unit vector pointing FROM surface TOWARD source
	float  intensity;     // linear, lux-equivalent
	float3 color;         // linear RGB
	float  _pad;
};

struct PointLight {
	float3 position;      // world-space
	float  intensity;     // linear, candela-equivalent (drives 1/d² attenuation)
	float3 color;         // linear RGB
	float  radius;        // smooth falloff window; 0 = no falloff
};

struct SpotLight {
	float3 position;        // world-space
	float  intensity;       // linear, candela-equivalent
	float3 color;           // linear RGB
	float  radius;          // smooth falloff window; 0 = no falloff
	float3 direction;       // world-space unit axis the cone emits along
	float  cone_inner_cos;  // cos of the full-intensity inner half-angle
	float  cone_outer_cos;  // cos of the cutoff outer half-angle
	float  _pad0;
	float2 _pad1;
};

struct KeyShadowProjection {
	// Keep the layout qualifier on the matrix member, not the array.
	row_major float4x4 world_to_clip;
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
	int              key_cascade_count; // 0 = off, 1 = scene fit, 4 = perspective cascades
	float4 key_fade_starts; // positive camera depths
	float4 key_fade_ends;
	float4 key_depth_per_texel;
	float4 key_view_forward;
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
	float4 env_params; // x = dome rotation radians, y = dome blur 0..1, z = dome intensity, w = display-referred scale (1/exposure)
	float4 studio_lobes; // xyz = key/fill/rim lobe radiance in normalized dome units (cd/m² ÷ luminance_scale), w = reserved
	float4 sun_flare; // xy = projected sun UV, z = disk radius in viewport heights, w = flare strength
	float4 sun_disk; // xyz = unit direction toward sun, w = angular radius rad (0 = no disk)
	float4 sun_disk_rgb; // rgb = disk radiance in displayed units (already × env_params.z)
	SpotLight        spot[MAX_SPOT_LIGHTS];
	int              spot_count;
	KeyShadowProjection key_view_projection[4];
	float4           env_ibl; // x = split-sum dome IBL resources bound (0/1), yzw reserved
	float4           grid_params; // spacing, major_every, fade_inner, fade_outer
	float4           grid_origin; // center_x, center_z, plane_y, enabled (>0.5)
	uint4            grid_colors; // minor_rgba, major_rgba, axis_x_rgba, axis_z_rgba
	float4           camera_forward; // world-space view direction (away from the viewer)
	float4           light_grid_params; // x = z_near, y = slice_scale (0 = inactive), z = inv_w, w = inv_h
	float4           light_grid_view_z; // dot(float4(world_pos, 1), light_grid_view_z) = positive view depth
};

// Studio environment lobes — broad von-Mises energy centered on the punctual
// rig directions in directional slots 5–7. The backdrop can use these
// slots independently of the direct-light rig. A zero intensity in
// `studio_lobes` disables the lobe. `direction` must be a unit vector.
float3 studio_lobes_radiance(SceneLights lights, float3 direction) {
	float3 intensities = lights.studio_lobes.xyz;
	// Dome blur spreads the lobes: zero width gives a uniform contribution.
	float spread = 1.0 - saturate(lights.env_params.y);
	float3 lobe = float3(0.0);
	if (intensities.x > 0.0) {
		lobe += intensities.x
			* exp(12.0 * spread * (dot(direction, normalize(lights.directional[5].direction)) - 1.0))
			* lights.directional[5].color;
	}
	if (intensities.y > 0.0) {
		lobe += intensities.y
			* exp(5.0 * spread * (dot(direction, normalize(lights.directional[6].direction)) - 1.0))
			* lights.directional[6].color;
	}
	if (intensities.z > 0.0) {
		lobe += intensities.z
			* exp(8.0 * spread * (dot(direction, normalize(lights.directional[7].direction)) - 1.0))
			* lights.directional[7].color;
	}
	return lobe;
}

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

// ── Spot light contribution ──────────────────────────────────────────────────

float3 evaluate_spot(
	SpotLight light,
	float3    surface_pos,
	float3    normal,
	float3    view_dir,
	float3    base_color,
	float3    f0,
	float     alpha,
	float     metalness,
	float     diffuse_roughness,
	float4    tangent,
	float4    scattering,
	float3    wrap,
	float4    fuzz
) {
	float3 delta   = light.position - surface_pos;
	float  dist_sq = dot(delta, delta);
	float3 l       = delta / sqrt(max(dist_sq, 1e-8));
	// Off-axis cosine: the cone axis points from the light along
	// `direction`; -l is the light-to-surface direction.
	float cos_off_axis = dot(normalize(light.direction), -l);
	float cone = smoothstep(light.cone_outer_cos, light.cone_inner_cos, cos_off_axis);
	if (cone <= 0.0) { return float3(0.0); }
	float atten = point_attenuation(dist_sq, light.radius);
	float3 brdf = brdf_direct(base_color, f0, normal, view_dir, l, alpha, metalness, diffuse_roughness, tangent, scattering, wrap, fuzz);
	return brdf * light.color * light.intensity * atten * cone;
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

	int num_spot = clamp(lights.spot_count, 0, MAX_SPOT_LIGHTS);
	for (int s = 0; s < num_spot; ++s) {
		radiance += evaluate_spot(
			lights.spot[s], surface_pos, normal, view_dir,
			base_color, f0, alpha, metalness, diffuse_roughness, tangent, scattering, wrap, fuzz
		);
	}

	// The RGBA16F target tops out at 65504 — keep accumulated radiance finite
	// (sun specular at ~100k lux overflows otherwise) so inf/NaN cannot enter
	// the mip chain, bloom, or tonemap.
	return min(radiance, float3(60000.0, 60000.0, 60000.0)) * lights.exposure;
}

// ── Single-loop multi-lobe surface light evaluation ──────────────────────────
// Accumulates base diffuse, base specular (also reused by transmission),
// optional dielectric clearcoat, and optional Charlie sheen in one pass over
// the scene's directional, point, and spot lights.

struct SurfaceDirectResult {
	float3 diffuse;
	float3 specular;
	float3 coat;
	float3 fuzz;
};

void accumulate_surface_light(
	float3      l,
	float3      light_rad,
	float3      normal,
	float3      view_dir,
	float3      base_color,
	float3      f0,
	float       alpha,
	float       metalness,
	float       diffuse_roughness,
	float4      tangent,
	float4      scattering,
	float3      wrap,
	bool        coat_active,
	float3      coat_normal,
	float       coat_alpha,
	bool        fuzz_active,
	float3      fuzz_normal,
	float4      fuzz,
	inout SurfaceDirectResult accum
) {
	float3 diff;
	float3 spec;
	brdf_direct_split(
		base_color, f0, normal, view_dir, l, alpha, metalness, diffuse_roughness, tangent,
		scattering, wrap, diff, spec
	);
	accum.diffuse += diff * light_rad;
	accum.specular += spec * light_rad;

	if (coat_active) {
		float nl = saturate(dot(coat_normal, l));
		if (nl > 0.0) {
			float nv = saturate(dot(coat_normal, view_dir));
			float3 half_sum = view_dir + l;
			float3 H = half_sum * rsqrt(max(dot(half_sum, half_sum), 1e-8));
			float nh = saturate(dot(coat_normal, H));
			float spec_alpha = max(coat_alpha, MIN_SPEC_ALPHA);
			float D = ggx_ndf(nh, spec_alpha);
			float G = ggx_geometry(nv, nl, spec_alpha);
			float coat_brdf = (D * G / max(4.0 * nv * nl, EPSILON)) * nl;
			accum.coat += light_rad * coat_brdf;
		}
	}
	if (fuzz_active) {
		float nl = saturate(dot(fuzz_normal, l));
		float nv = saturate(dot(fuzz_normal, view_dir));
		float3 half_sum = view_dir + l;
		float3 H = half_sum * rsqrt(max(dot(half_sum, half_sum), 1e-8));
		float nh = saturate(dot(fuzz_normal, H));
		accum.fuzz += (fuzz.rgb * charlie_sheen(nv, nl, nh, fuzz.w)) * light_rad;
	}
}

SurfaceDirectResult evaluate_surface_lights(
	SceneLights lights,
	float3      surface_pos,
	float3      normal,
	float3      view_dir,
	float3      base_color,
	float3      f0,
	float       alpha,
	float       metalness,
	float       key_visibility,
	float       diffuse_roughness,
	float4      tangent,
	float4      scattering,
	float3      wrap,
	bool        coat_active,
	float3      coat_normal,
	float       coat_alpha,
	bool        fuzz_active,
	float3      fuzz_normal,
	float4      fuzz,
	bool        allow_local_lights = true
) {
	SurfaceDirectResult accum;
	accum.diffuse = float3(0.0);
	accum.specular = float3(0.0);
	accum.coat = float3(0.0);
	accum.fuzz = float3(0.0);

	int num_dir = clamp(lights.directional_count, 0, MAX_DIRECTIONAL_LIGHTS);
	for (int i = 0; i < num_dir; ++i) {
		float vis = i == 0 ? key_visibility : 1.0;
		float3 l = normalize(lights.directional[i].direction);
		float3 light_rad = lights.directional[i].color * (lights.directional[i].intensity * vis);
		accumulate_surface_light(
			l, light_rad, normal, view_dir, base_color, f0, alpha, metalness, diffuse_roughness,
			tangent, scattering, wrap, coat_active, coat_normal, coat_alpha,
			fuzz_active, fuzz_normal, fuzz, accum
		);
	}

	if (allow_local_lights) {
		int num_pt = clamp(lights.point_count, 0, MAX_POINT_LIGHTS);
		for (int j = 0; j < num_pt; ++j) {
			float3 delta = lights.point[j].position - surface_pos;
			float dist_sq = dot(delta, delta);
			float3 l = delta * rsqrt(max(dist_sq, 1e-8));
			float atten = point_attenuation(dist_sq, lights.point[j].radius);
			float3 light_rad = lights.point[j].color * (lights.point[j].intensity * atten);
			accumulate_surface_light(
				l, light_rad, normal, view_dir, base_color, f0, alpha, metalness, diffuse_roughness,
				tangent, scattering, wrap, coat_active, coat_normal, coat_alpha,
				fuzz_active, fuzz_normal, fuzz, accum
			);
		}

		int num_spot = clamp(lights.spot_count, 0, MAX_SPOT_LIGHTS);
		for (int s = 0; s < num_spot; ++s) {
			float3 delta = lights.spot[s].position - surface_pos;
			float dist_sq = dot(delta, delta);
			float3 l = delta * rsqrt(max(dist_sq, 1e-8));
			float cos_off_axis = dot(normalize(lights.spot[s].direction), -l);
			float cone = smoothstep(lights.spot[s].cone_outer_cos, lights.spot[s].cone_inner_cos, cos_off_axis);
			if (cone <= 0.0) { continue; }
			float atten = point_attenuation(dist_sq, lights.spot[s].radius);
			float3 light_rad = lights.spot[s].color * (lights.spot[s].intensity * atten * cone);
			accumulate_surface_light(
				l, light_rad, normal, view_dir, base_color, f0, alpha, metalness, diffuse_roughness,
				tangent, scattering, wrap, coat_active, coat_normal, coat_alpha,
				fuzz_active, fuzz_normal, fuzz, accum
			);
		}
	}

	// Preserve exact per-lobe fp16 ceilings before applying display exposure.
	float3 cap = float3(60000.0, 60000.0, 60000.0);
	float3 base_total = min(accum.diffuse + accum.specular, cap) * lights.exposure;
	accum.specular = min(accum.specular, cap) * lights.exposure;
	accum.diffuse = max(base_total - accum.specular, float3(0.0));
	accum.coat = min(accum.coat, cap) * lights.exposure;
	accum.fuzz = min(accum.fuzz, cap) * lights.exposure;
	return accum;
}

// Clustered 3D Froxel local-light evaluator (Wave 3B): replaces the O(N) UBO
// point/spot loops with an O(lights in froxel) lookup supporting up to 512
// local lights when `lights.light_grid_params.y > 0.0 && cluster_grid[0].y != 0`.
SurfaceDirectResult evaluate_surface_lights_clustered(
	SceneLights                      lights,
	float3                           surface_pos,
	float2                           sv_pos_xy,
	float3                           normal,
	float3                           view_dir,
	float3                           base_color,
	float3                           f0,
	float                            alpha,
	float                            metalness,
	float                            key_visibility,
	float                            diffuse_roughness,
	float4                           tangent,
	float4                           scattering,
	float3                           wrap,
	bool                             coat_active,
	float3                           coat_normal,
	float                            coat_alpha,
	bool                             fuzz_active,
	float3                           fuzz_normal,
	float4                           fuzz,
	bool                             allow_local_lights,
	StructuredBuffer<ClusteredLight> clustered_lights,
	StructuredBuffer<uint2>          cluster_grid,
	StructuredBuffer<uint>           cluster_indices
) {
	SurfaceDirectResult accum;
	accum.diffuse = float3(0.0);
	accum.specular = float3(0.0);
	accum.coat = float3(0.0);
	accum.fuzz = float3(0.0);

	int num_dir = clamp(lights.directional_count, 0, MAX_DIRECTIONAL_LIGHTS);
	for (int i = 0; i < num_dir; ++i) {
		float vis = i == 0 ? key_visibility : 1.0;
		float3 l = normalize(lights.directional[i].direction);
		float3 light_rad = lights.directional[i].color * (lights.directional[i].intensity * vis);
		accumulate_surface_light(
			l, light_rad, normal, view_dir, base_color, f0, alpha, metalness, diffuse_roughness,
			tangent, scattering, wrap, coat_active, coat_normal, coat_alpha,
			fuzz_active, fuzz_normal, fuzz, accum
		);
	}

	if (allow_local_lights) {
		if (lights.light_grid_params.y > 0.0 && cluster_grid[0].y != 0u) {
			uint cx = min(uint(max(sv_pos_xy.x * lights.light_grid_params.z * float(FROXEL_X), 0.0)), FROXEL_X - 1u);
			uint cy = min(uint(max(sv_pos_xy.y * lights.light_grid_params.w * float(FROXEL_Y), 0.0)), FROXEL_Y - 1u);
			float view_d = dot(float4(surface_pos, 1.0), lights.light_grid_view_z);
			float z_near = max(lights.light_grid_params.x, 1e-4);
			float slice_f;
			if (lights.orthographic_view.w > 0.5) {
				slice_f = (view_d - z_near) * lights.light_grid_params.y;
			} else {
				slice_f = log2(max(view_d, z_near) / z_near) * lights.light_grid_params.y;
			}
			uint cz = min(uint(max(slice_f, 0.0)), FROXEL_Z - 1u);
			uint cluster_idx = (cz * FROXEL_Y + cy) * FROXEL_X + cx;
			uint2 cell = cluster_grid[1u + cluster_idx];
			for (uint k = 0u; k < cell.y; ++k) {
				ClusteredLight cl = clustered_lights[cluster_indices[cell.x + k]];
				float3 delta = cl.position - surface_pos;
				float dist_sq = dot(delta, delta);
				float3 l = delta * rsqrt(max(dist_sq, 1e-8));
				float cone = 1.0;
				if (cl.cone_inner_cos <= 1.5) {
					float cos_off_axis = dot(normalize(cl.direction), -l);
					cone = smoothstep(cl.cone_outer_cos, cl.cone_inner_cos, cos_off_axis);
					if (cone <= 0.0) { continue; }
				}
				float atten = point_attenuation(dist_sq, cl.radius);
				float3 light_rad = cl.color * (cl.intensity * atten * cone);
				accumulate_surface_light(
					l, light_rad, normal, view_dir, base_color, f0, alpha, metalness, diffuse_roughness,
					tangent, scattering, wrap, coat_active, coat_normal, coat_alpha,
					fuzz_active, fuzz_normal, fuzz, accum
				);
			}
		} else {
			int num_pt = clamp(lights.point_count, 0, MAX_POINT_LIGHTS);
			for (int j = 0; j < num_pt; ++j) {
				float3 delta = lights.point[j].position - surface_pos;
				float dist_sq = dot(delta, delta);
				float3 l = delta * rsqrt(max(dist_sq, 1e-8));
				float atten = point_attenuation(dist_sq, lights.point[j].radius);
				float3 light_rad = lights.point[j].color * (lights.point[j].intensity * atten);
				accumulate_surface_light(
					l, light_rad, normal, view_dir, base_color, f0, alpha, metalness, diffuse_roughness,
					tangent, scattering, wrap, coat_active, coat_normal, coat_alpha,
					fuzz_active, fuzz_normal, fuzz, accum
				);
			}

			int num_spot = clamp(lights.spot_count, 0, MAX_SPOT_LIGHTS);
			for (int s = 0; s < num_spot; ++s) {
				float3 delta = lights.spot[s].position - surface_pos;
				float dist_sq = dot(delta, delta);
				float3 l = delta * rsqrt(max(dist_sq, 1e-8));
				float cos_off_axis = dot(normalize(lights.spot[s].direction), -l);
				float cone = smoothstep(lights.spot[s].cone_outer_cos, lights.spot[s].cone_inner_cos, cos_off_axis);
				if (cone <= 0.0) { continue; }
				float atten = point_attenuation(dist_sq, lights.spot[s].radius);
				float3 light_rad = lights.spot[s].color * (lights.spot[s].intensity * atten * cone);
				accumulate_surface_light(
					l, light_rad, normal, view_dir, base_color, f0, alpha, metalness, diffuse_roughness,
					tangent, scattering, wrap, coat_active, coat_normal, coat_alpha,
					fuzz_active, fuzz_normal, fuzz, accum
				);
			}
		}
	}

	float3 cap = float3(60000.0, 60000.0, 60000.0);
	float3 base_total = min(accum.diffuse + accum.specular, cap) * lights.exposure;
	accum.specular = min(accum.specular, cap) * lights.exposure;
	accum.diffuse = max(base_total - accum.specular, float3(0.0));
	accum.coat = min(accum.coat, cap) * lights.exposure;
	accum.fuzz = min(accum.fuzz, cap) * lights.exposure;
	return accum;
}

#endif // OA_LIGHTS_SLANG
