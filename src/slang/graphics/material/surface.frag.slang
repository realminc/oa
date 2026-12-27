// Surface fragment shader for generic scene materials and glTF preview.
// The base GGX lighting reuses OA's Rust baseline (fragment blob
// aa362a019f705c6467909426fff32e5010682b59). The dielectric coat is an
// OpenPBR 1.1.2 raster approximation using OA's existing GGX evaluator.

#include "material_common.slang"
#include "surface_push.slang"
#include "../common/brdf.slang"
#include "../common/lights.slang"
#include "../common/key_shadow.slang"

#include "surface_material.slang"

// ── Optional OA DNA JIT feature-bit specialization ────────────────────────────
// When `OA_SPECIALIZED_SURFACE_FLAGS` is defined, inactive display modes,
// shading lobes, and `discard` paths are constant-folded away by Slang,
// shrinking VGPR pressure and restoring Hardware Early-Z on opaque materials.
uint surface_spec_mode(MaterialParams material) {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return OA_SPECIALIZED_SURFACE_FLAGS & 0x7u;
#else
	return material.inspection_mode & 0xFFu;
#endif
}

bool surface_spec_unlit(MaterialParams material) {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return (OA_SPECIALIZED_SURFACE_FLAGS & (1u << 3)) != 0u;
#else
	return material.unlit != 0;
#endif
}

bool surface_spec_has_normal(MaterialParams material) {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return (OA_SPECIALIZED_SURFACE_FLAGS & (1u << 4)) != 0u;
#else
	return (material.inspection_mode & GLB_HAS_NORMAL) != 0;
#endif
}

bool surface_spec_allow_coat() {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return (OA_SPECIALIZED_SURFACE_FLAGS & (1u << 5)) != 0u;
#else
	return true;
#endif
}

bool surface_spec_allow_sheen() {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return (OA_SPECIALIZED_SURFACE_FLAGS & (1u << 6)) != 0u;
#else
	return true;
#endif
}

bool surface_spec_allow_aniso() {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return (OA_SPECIALIZED_SURFACE_FLAGS & (1u << 7)) != 0u;
#else
	return true;
#endif
}

bool surface_spec_allow_transmission() {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return (OA_SPECIALIZED_SURFACE_FLAGS & (1u << 8)) != 0u;
#else
	return true;
#endif
}

bool surface_spec_allow_sss() {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return (OA_SPECIALIZED_SURFACE_FLAGS & (1u << 9)) != 0u;
#else
	return true;
#endif
}

bool surface_spec_allow_world_gi() {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return (OA_SPECIALIZED_SURFACE_FLAGS & (1u << 10)) != 0u;
#else
	return true;
#endif
}

bool surface_spec_ibl_ready_const() {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return (OA_SPECIALIZED_SURFACE_FLAGS & (1u << 11)) != 0u;
#else
	return false;
#endif
}

bool surface_spec_alpha_mask(MaterialParams material) {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return (OA_SPECIALIZED_SURFACE_FLAGS & (1u << 12)) != 0u;
#else
	return (material.inspection_mode & GLB_ALPHA_MASK) != 0;
#endif
}

bool surface_spec_hardware_cull() {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return (OA_SPECIALIZED_SURFACE_FLAGS & (1u << 13)) != 0u;
#else
	return false;
#endif
}

bool surface_spec_allow_local_lights() {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return (OA_SPECIALIZED_SURFACE_FLAGS & (1u << 14)) != 0u;
#else
	return true;
#endif
}

bool surface_spec_allow_shadows() {
#ifdef OA_SPECIALIZED_SURFACE_FLAGS
	return (OA_SPECIALIZED_SURFACE_FLAGS & (1u << 15)) != 0u;
#else
	return true;
#endif
}

// ── Descriptor bindings ───────────────────────────────────────────────────────

[[vk::binding(0, 0)]] ConstantBuffer<SceneLights>  scene_lights;
[[vk::binding(1, 0)]] Sampler2D dome_texture;
[[vk::binding(2, 0)]] Sampler2DShadow key_shadow_depth;
[[vk::binding(3, 0)]] Sampler2D opaque_scene;
[[vk::binding(4, 0)]] Texture2D<float> opaque_depth;
[[vk::binding(5, 0)]] Texture2D<float4> gi_probes;
[[vk::binding(6, 0)]] Sampler2D<float4> env_prefiltered;
[[vk::binding(7, 0)]] Sampler2D<float4> env_brdf_lut;
[[vk::binding(8, 0)]] StructuredBuffer<float4> env_sh;
[[vk::binding(9, 0)]] Sampler2D material_textures[BINDLESS_TEXTURE_CAPACITY];
[[vk::binding(10, 0)]] StructuredBuffer<MaterialParams> materials;
[[vk::binding(11, 0)]] StructuredBuffer<ClusteredLight> clustered_lights;
[[vk::binding(12, 0)]] StructuredBuffer<uint2> cluster_grid;
[[vk::binding(13, 0)]] StructuredBuffer<uint> cluster_indices;

// Scene fragments write LINEAR HDR color into the R16G16B16A16_SFLOAT
// intermediate attachment. The ScenePost resolve pass owns the display
// transfer (exposure, tone mapping, sRGB encode) in
// scene_post.frag.slang, so nothing here encodes or clamps to display.
float srgb_to_linear(float value) {
	return value <= 0.04045 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4);
}

float key_visibility(float3 position, float3 normal) {
	if (!surface_spec_allow_shadows()) {
		return 1.0;
	}
	float facing = saturate(dot(normal, normalize(scene_lights.directional[0].direction)));
	return sample_key_visibility(key_shadow_depth, scene_lights, position, facing);
}

float3 unit_or(float3 value, float3 fallback) {
	float length_sq = dot(value, value);
	return length_sq > 1e-20 && isfinite(length_sq) ? value * rsqrt(length_sq) : fallback;
}

// Tier 3 World-Space GI: DDGI-style trilinear + smooth normal wrap +
// Chebyshev visibility 6-face Ambient Cube lookup (+X, -X, +Y, -Y, +Z, -Z).
// Returns float4(bounce_irradiance / PI, directional_sky_visibility) with
// zero ringing, zero flat-surface self-bleed, and independent opposing bounce.
float4 sample_world_gi(float3 world_pos, float3 normal, float3 view_dir) {
	int3 dims = scene_lights.gi_grid_dims.xyz;
	if (scene_lights.gi_grid_dims.w == 0 || dims.x < 2 || dims.y < 2 || dims.z < 2) {
		return float4(0.0, 0.0, 0.0, 1.0);
	}
	float mean_cell = max(scene_lights.gi_grid_inv_cell.w, 1e-4);
	float3 biased = world_pos + (normal * 0.22 + view_dir * 0.12) * mean_cell;
	float3 max_coord = float3(dims - 1);
	float3 coord = clamp((biased - scene_lights.gi_grid_min.xyz) * scene_lights.gi_grid_inv_cell.xyz, float3(0.0), max_coord);
	int3 base_idx = min(int3(floor(coord)), dims - 2);
	float3 frac = clamp(coord - float3(base_idx), float3(0.0), float3(1.0));
	float3 cell_size = rcp(max(scene_lights.gi_grid_inv_cell.xyz, float3(1e-6)));

	float3 n2 = normal * normal;
	int ix = normal.x >= 0.0 ? 0 : 1;
	int iy = normal.y >= 0.0 ? 2 : 3;
	int iz = normal.z >= 0.0 ? 4 : 5;

	float3 sum = float3(0.0);
	float sky_sum = 0.0;
	float weight_sum = 0.0;
	[unroll] for (int corner = 0; corner < 8; ++corner) {
		int3 offset = int3(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
		int3 p = base_idx + offset;
		float3 trilinear_axis = lerp(1.0 - frac, frac, float3(offset));
		float trilinear = trilinear_axis.x * trilinear_axis.y * trilinear_axis.z;

		int row = p.z * dims.y + p.y;
		int col = p.x * 7;
		float4 vis = gi_probes.Load(int3(col + 6, row, 0));
		float validity = vis.z;
		if (validity <= 1e-4) {
			continue;
		}

		float3 probe_pos = scene_lights.gi_grid_min.xyz + float3(p) * cell_size;
		float3 dir_to_probe = unit_or(probe_pos - world_pos, normal);
		float wrap_dot = (dot(dir_to_probe, normal) + 1.0) * 0.5;
		float wrap_w = wrap_dot * wrap_dot + 0.2;

		float dist = length(probe_pos - biased);
		float mean_dist = vis.x;
		float mean_dist_sq = vis.y;
		float cheb = 1.0;
		if (dist > mean_dist) {
			float variance = abs(mean_dist_sq - mean_dist * mean_dist);
			float diff = dist - mean_dist;
			float ratio = variance / max(variance + diff * diff, 1e-6);
			cheb = saturate(ratio * ratio * ratio);
		}

		float w = trilinear * wrap_w * max(cheb, 0.05) * validity;
		if (w <= 1e-6) {
			continue;
		}
		float4 fx = gi_probes.Load(int3(col + ix, row, 0));
		float4 fy = gi_probes.Load(int3(col + iy, row, 0));
		float4 fz = gi_probes.Load(int3(col + iz, row, 0));
		float4 cube = fx * n2.x + fy * n2.y + fz * n2.z;
		sum += max(cube.rgb, 0.0) * w;
		sky_sum += saturate(cube.a) * w;
		weight_sum += w;
	}
	return weight_sum > 1e-5
		? float4(sum / weight_sum, saturate(sky_sum / weight_sum))
		: float4(0.0, 0.0, 0.0, 1.0);
}

// The dome is a linear equirectangular image. Wrap longitude and clamp
// latitude to the polar texel centers even with the shared repeat sampler.
// env_params.x shifts longitude (dome yaw) and env_params.y selects the
// blur prefilter depth on the mip chain; both apply to every dome consumer.
float3 dome_sample_at(float3 direction, float half_texel, float lod) {
	const float inv_pi = 0.31830988618;
	const float inv_2pi = 0.15915494309;
	float u = atan2(direction.z, direction.x) * (0.5 * inv_pi) + 0.5;
	u = fract(u + scene_lights.env_params.x * inv_2pi);
	float v = acos(clamp(direction.y, -1.0, 1.0)) * inv_pi;
	return dome_texture.SampleLevel(float2(u, clamp(v, half_texel, 1.0 - half_texel)), lod).rgb;
}

// Analytic von-Mises-Fisher convolution of the 3 studio lobes against a cone
// of half-angle `radius`. Replaces up to 27 in-loop exp() evaluations with at
// most 3 closed-form exp() calls while preserving exact directional energy.
float3 studio_lobes_convolved(float3 axis, float radius) {
	float3 intensities = scene_lights.studio_lobes.xyz;
	if (!any(intensities > 0.0)) {
		return float3(0.0);
	}
	float spread = 1.0 - saturate(scene_lights.env_params.y);
	float r2 = radius * radius;
	float3 sum = float3(0.0);
	if (intensities.x > 0.0) {
		float k = 12.0 * spread;
		float scale = rcp(1.0 + k * r2 * 0.45);
		float3 d = normalize(scene_lights.directional[5].direction);
		sum += intensities.x * scale * exp(k * scale * (dot(axis, d) - 1.0)) * scene_lights.directional[5].color;
	}
	if (intensities.y > 0.0) {
		float k = 5.0 * spread;
		float scale = rcp(1.0 + k * r2 * 0.45);
		float3 d = normalize(scene_lights.directional[6].direction);
		sum += intensities.y * scale * exp(k * scale * (dot(axis, d) - 1.0)) * scene_lights.directional[6].color;
	}
	if (intensities.z > 0.0) {
		float k = 8.0 * spread;
		float scale = rcp(1.0 + k * r2 * 0.45);
		float3 d = normalize(scene_lights.directional[7].direction);
		sum += intensities.z * scale * exp(k * scale * (dot(axis, d) - 1.0)) * scene_lights.directional[7].color;
	}
	return sum;
}

// Adaptive prefiltered cone quadrature for diffuse and specular dome IBL:
// - Mirror/glossy (`radius <= 0.03`): 1 single lookup (9x fewer fetches).
// - Diffuse (`radius >= 0.5`): 4 L1-resident coarse-mip taps (2.25x fewer fetches).
// - Mid/rough specular: 5-tap cross at cone-matched mip (1.8x fewer fetches).
// Analytic studio lobes are convolved outside the texture loop.
float3 dome_lobe(float3 axis, float radius) {
	uint width, height, mip_levels;
	dome_texture.GetDimensions(0, width, height, mip_levels);
	float half_texel = 0.5 / float(max(height, 1u));
	float max_mip = float(max(mip_levels, 1u) - 1u);
	float base_lod = scene_lights.env_params.y * max_mip;
	float3 studio = studio_lobes_convolved(axis, radius);

	if (radius <= 0.03) {
		return dome_sample_at(axis, half_texel, clamp(base_lod, 0.0, max_mip)) + studio;
	}

	float3 up = abs(axis.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0);
	float3 tangent = normalize(cross(up, axis));
	float3 bitangent = cross(axis, tangent);

	if (radius >= 0.5) {
		// Diffuse hemisphere: sample the coarse 32x16 mip tier (fits in L1) at
		// center + 3 equilateral ring directions (120-degree spacing).
		float diffuse_lod = clamp(max(base_lod, max(max_mip - 5.0, 0.0)), 0.0, max_mip);
		float3 sum = dome_sample_at(axis, half_texel, diffuse_lod);
		sum += dome_sample_at(normalize(axis + radius * tangent), half_texel, diffuse_lod);
		sum += dome_sample_at(normalize(axis + radius * (-0.5 * tangent + 0.8660254 * bitangent)), half_texel, diffuse_lod);
		sum += dome_sample_at(normalize(axis + radius * (-0.5 * tangent - 0.8660254 * bitangent)), half_texel, diffuse_lod);
		return sum * 0.25 + studio;
	}

	float cone_lod = max(0.0, log2(radius * float(max(height, 1u)) * 0.22));
	float lod = clamp(
		min(max(base_lod, cone_lod), max(base_lod, max(max_mip - 4.0, 0.0))),
		0.0,
		max_mip
	);
	float3 sum = dome_sample_at(axis, half_texel, lod) * 0.28;
	sum += dome_sample_at(normalize(axis + radius * tangent), half_texel, lod) * 0.18;
	sum += dome_sample_at(normalize(axis - radius * tangent), half_texel, lod) * 0.18;
	sum += dome_sample_at(normalize(axis + radius * bitangent), half_texel, lod) * 0.18;
	sum += dome_sample_at(normalize(axis - radius * bitangent), half_texel, lod) * 0.18;
	return sum + studio;
}

// OpenPBR coat is a mixture of bare and coated substrate. Approximate
// the directional albedo of the rough coat by its view-angle Fresnel.
float3 combine_coat(
	MaterialParams material,
	float3 N,
	float3 V,
	float3 direct_coat,
	float3 ambient_specular,
	float weight,
	out float throughput
) {
	throughput = 1.0;
	if (weight <= 0.0 || material.coat_ior == 1.0) {
		return float3(0.0);
	}
	float3 f0 = f0_from_ior(material.coat_ior);
	float3 F = fresnel_schlick(f0, dot(N, V));
	throughput = 1.0 - weight * F.r;
	return weight * F * (direct_coat + ambient_specular);
}

// OpenPBR coat_color is the normal-incidence round-trip transmittance.
// The real-time preview uses the outgoing refracted angle for both paths.
float3 coat_absorption(MaterialParams material, float3 N, float3 V, float coverage) {
	if (coverage <= 0.0 || all(material.coat_color >= 1.0)) {
		return float3(1.0);
	}
	float cosine = saturate(dot(N, V));
	float eta = 1.0 / material.coat_ior;
	float inside_cosine = sqrt(max(1.0 - (1.0 - cosine * cosine) * eta * eta, 1e-4));
	return lerp(float3(1.0), pow(material.coat_color, 1.0 / inside_cosine), coverage);
}

float4 surface_scattering(MaterialParams material) {
	if (!surface_spec_allow_sss()) {
		return float4(0.0);
	}
	return float4(saturate(material.subsurface_color), material.subsurface_weight);
}

float3 subsurface_wrap(MaterialParams material) {
	if (!surface_spec_allow_sss()) {
		return float3(0.0);
	}
	return material.subsurface_radius / (1.0 + material.subsurface_radius);
}

float4 combine_fuzz(MaterialParams material, float3 N, float3 V, float3 direct_fuzz, float3 dome) {
	if (!surface_spec_allow_sheen() || material.sheen_weight <= 0.0) {
		return float4(0.0);
	}
	float roughness = material.sheen_roughness;
	float grazing = 1.0 - saturate(dot(N, V));
	// Approximate the gray directional albedo used for substrate attenuation.
	float albedo = material.sheen_weight * lerp(grazing * grazing, 0.5 * grazing + 0.15, roughness);
	float3 color = saturate(material.sheen_color);
	return float4(direct_fuzz + albedo * color * dome, albedo);
}

float3 surface_view(float3 position, float3 normal) {
	return scene_lights.orthographic_view.w != 0.0
		? scene_lights.orthographic_view.xyz
		: unit_or(scene_lights.camera_position - position, normal);
}


// glTF tangent.w carries handedness. A local UV derivative frame supplies
// a fallback for primitives without authored tangent data.
float3 glb_normal(SurfaceVertexOutput input, float2 uv, float3 normal, float3 map_normal) {
	float3 dp_x = ddx(input.world_position);
	float3 dp_y = ddy(input.world_position);
	float2 uv_x = ddx(uv);
	float2 uv_y = ddy(uv);

	float3 tangent = input.color.xyz;
	float handedness = input.color.w;
	if (abs(handedness) < 0.5) {
		float determinant = uv_x.x * uv_y.y - uv_x.y * uv_y.x;
		if (abs(determinant) < 1e-12) {
			return normal;
		}
		float mirror = determinant < 0.0 ? -1.0 : 1.0;
		tangent = (dp_x * uv_y.y - dp_y * uv_x.y) * mirror;
		float3 bitangent = (dp_y * uv_x.x - dp_x * uv_y.x) * mirror;
		handedness = dot(cross(normal, tangent), bitangent) < 0.0 ? -1.0 : 1.0;
	}
	float3 t = unit_or(tangent - normal * dot(normal, tangent), float3(0.0));
	if (!any(t != 0.0)) {
		return normal;
	}
	float3 b = cross(normal, t) * (handedness < 0.0 ? -1.0 : 1.0);
	return unit_or(t * map_normal.x + b * map_normal.y + normal * map_normal.z, normal);
}

float4 surface_anisotropy(MaterialParams material, SurfaceVertexOutput input, float2 uv, float3 N, bool authored_tangents) {
	if (!surface_spec_allow_aniso()) {
		return float4(0.0);
	}
	float strength = material.specular_anisotropy;
	if (strength <= 0.0) {
		return float4(0.0);
	}
	float angle = material.specular_anisotropy_rotation;
	if (!authored_tangents) {
		input.color = float4(0.0);
	}
	float3 tangent = glb_normal(input, uv, N, float3(cos(angle), sin(angle), 0.0));
	if (abs(dot(tangent, N)) < 0.5) {
		return float4(tangent, strength);
	}
	// A geometric tangent keeps anisotropy defined on UV-degenerate meshes.
	float3 axis = abs(N.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
	tangent = normalize(cross(axis, N));
	return float4(tangent * cos(angle) + cross(N, tangent) * sin(angle), strength);
}

float4 sample_transmitted_scene(
	MaterialParams material,
	SurfaceVertexOutput input,
	float3 ray,
	float thickness,
	float roughness,
	float perceptual_roughness,
	bool native_material
) {
	// Convert mesh-space thickness along the refracted direction to world units.
	float travel = thickness / max(length(mul(ray, (float3x3)pc.world_to_mesh)), 1e-8);
	float4 exit_clip = mul(float4(input.world_position + ray * travel, 1.0), pc.world_to_clip);
	float2 uv_exit = exit_clip.xy / max(exit_clip.w, 1e-8) * 0.5 + 0.5;
	float4 backdrop = float4(0.0);
	if (exit_clip.w > 0.0 && all(uv_exit >= 0.0) && all(uv_exit < 1.0)) {
		// Khronos glTF Sample Renderer: IOR-adjusted roughness selects the framebuffer mip.
		uint width, height, mip_levels;
		opaque_scene.GetDimensions(0, width, height, mip_levels);
		float lod = float(mip_levels - 1) * saturate((material.specular_ior - 1.0) * 2.0)
			* perceptual_roughness;
		float2 extent = float2(width, height);
		int2 pixel_exit = min(int2(uv_exit * extent), int2(width - 1, height - 1));
		if (travel > 0.0 && opaque_depth.Load(int3(pixel_exit, 0)) - 1e-5 > input.sv_position.z) {
			// Keep opaque foreground objects from bleeding into the refraction.
			backdrop = opaque_scene.SampleLevel(input.sv_position.xy / extent, 0.0);
		} else {
			backdrop = opaque_scene.SampleLevel(uv_exit, lod);
		}
	} else if (scene_lights.use_ibl != 0 && scene_lights.ambient_scale > 0.0) {
		float env_blur = saturate(scene_lights.env_params.y);
		float3 env_bg = scene_lights.env_ibl.x > 0.5
			? (ibl_prefiltered_sample(ray, saturate(roughness + env_blur), env_prefiltered, scene_lights.env_params.x)
				+ studio_lobes_convolved(ray, saturate(roughness + env_blur)))
			: dome_lobe(ray, 2.0 * roughness * roughness);
		backdrop = float4(scene_lights.ambient_scale * env_bg, 1.0);
	}
	if (travel > 0.0 && material.attenuation_distance > 0.0) {
		backdrop.rgb *= pow(material.attenuation_color, travel / material.attenuation_distance);
	} else if (native_material) {
		backdrop.rgb *= material.attenuation_color;
	}
	return backdrop;
}

float4 composite_transmission(
	float3 radiance,
	float3 reflected,
	float4 backdrop,
	float4 fuzz,
	float transmission,
	float coverage,
	float reflectance
) {
	// fp16 ceiling — the coat and emission terms folded into `reflected` can
	// exceed 65504 ahead of the resolve.
	float3 transmitted = min(reflected, float3(60000.0, 60000.0, 60000.0))
		+ (1.0 - reflectance) * backdrop.rgb;
	float alpha = reflectance + (1.0 - reflectance) * backdrop.a;
	return float4(lerp(radiance * coverage, transmitted, transmission) * (1.0 - fuzz.a) + fuzz.rgb,
		lerp(coverage, alpha, transmission) * (1.0 - fuzz.a) + fuzz.a);
}

float4 render_glb(
	MaterialParams material,
	SurfaceVertexOutput input,
	float2 uv,
	bool front_face,
	float3 base_texel,
	float coverage,
	uint oa_graph_mask,
	float3 oa_graph_normal,
	out float4 gb_normal_roughness,
	out float4 gb_f0_mask
) {
	gb_normal_roughness = float4(0.0, 1.0, 0.0, 1.0);
	gb_f0_mask = float4(0.0, 0.0, 0.0, 0.0);
	uint mode = surface_spec_mode(material);
	if (mode == GLB_WIREFRAME) {
		// Authored display tint, linearized for the HDR attachment.
		return float4(srgb_to_linear(0.16), srgb_to_linear(0.16), srgb_to_linear(0.16), 1.0);
	}

	// Middle gray is authored in display sRGB. Lighting runs in linear HDR.
	float3 base = mode == GLB_SHADED
		? float3(srgb_to_linear(0.5))
		: base_texel * material.base_color;
	if (mode == GLB_BASE_COLOR) {
		return float4(base, 1.0);
	}
	if (surface_spec_unlit(material) && mode != GLB_SHADED) {
		float3 emission = material.emission_color * material.emission_scale;
		if ((oa_graph_mask & OA_GRAPH_EMISSION) == 0) {
			float2 emit_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_EMISSION, material);
			emission *= material_textures[material.tex_idx1.x].Sample(emit_uv).rgb;
		}
		return float4((base + emission) * scene_lights.env_params.w, 1.0);
	}
	float3 face_normal = unit_or(cross(ddy(input.world_position), ddx(input.world_position)), float3(0.0, 0.0, 1.0));
	float3 vertex_normal = unit_or(input.world_normal, front_face ? face_normal : -face_normal);
	float3 N = vertex_normal;
	if ((oa_graph_mask & OA_GRAPH_NORMAL) != 0) {
		N = glb_normal(input, uv, N, oa_graph_normal);
	} else if (surface_spec_has_normal(material)) {
		float2 normal_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_NORMAL, material);
		float3 map_normal = surface_decode_imported_normal(material_textures[material.tex_idx0.z].Sample(normal_uv).xyz, material);
		N = glb_normal(input, normal_uv, N, map_normal);
	}
	if (!front_face) {
		N = -N;
	}
	bool ibl_ready = surface_spec_ibl_ready_const()
		|| (scene_lights.use_ibl != 0 && scene_lights.env_ibl.x > 0.5);
	if (mode == GLB_SHADED) {
		gb_normal_roughness = float4(N, 1.0);
		float shadow = key_visibility(input.world_position, face_normal);
		float3 diffuse;
		float3 highlight_L;
		if (scene_lights.directional_count > 0) {
			// Use All Lights (`L`): full studio rig (key + fill + rim) + dome/IBL
			// on neutral clay, with optional key shadow.
			float3 direct = float3(0.0);
			int num_dir = clamp(scene_lights.directional_count, 0, MAX_DIRECTIONAL_LIGHTS);
			for (int i = 0; i < num_dir; ++i) {
				float3 dir = normalize(scene_lights.directional[i].direction);
				float vis = i == 0 ? shadow : 1.0;
				direct += scene_lights.directional[i].color
					* (scene_lights.directional[i].intensity * (1.0 / 3.14159265) * saturate(dot(N, dir)) * vis);
			}
			int num_pt = clamp(scene_lights.point_count, 0, MAX_POINT_LIGHTS);
			for (int j = 0; j < num_pt; ++j) {
				float3 delta = scene_lights.point[j].position - input.world_position;
				float dist_sq = dot(delta, delta);
				float3 pdir = delta / sqrt(max(dist_sq, 1e-8));
				float atten = point_attenuation(dist_sq, scene_lights.point[j].radius);
				direct += scene_lights.point[j].color
					* (scene_lights.point[j].intensity * (1.0 / 3.14159265) * saturate(dot(N, pdir)) * atten);
			}
			float3 ground = float3(0.30, 0.23, 0.18);
			float3 sky = float3(0.76, 0.87, 1.0);
			float3 diffuse_dome = scene_lights.use_ibl != 0 && scene_lights.ambient_scale > 0.0
				? (ibl_ready
					? (ibl_diffuse(N, env_sh, scene_lights.env_params.x) + studio_lobes_convolved(N, 0.6))
					: dome_lobe(N, 1.35))
				: lerp(ground, sky, saturate(N.y * 0.5 + 0.5));
			diffuse = base * (direct + diffuse_dome * scene_lights.ambient_scale);
			highlight_L = normalize(scene_lights.directional[0].direction);
		} else {
			// Default camera headlight with optional key shadow visibility.
			float3 L = unit_or(scene_lights.point[0].position - input.world_position, N);
			diffuse = base * (0.20 + 0.80 * saturate(dot(N, L)) * shadow);
			highlight_L = L;
		}
		if (material.transmission == 0.0) {
			return float4(diffuse, 1.0);
		}
		// Sorted, premultiplied preview. Use the existing IOR/Fresnel helpers
		// so even a fully transmissive surface retains its glancing silhouette.
		float2 trans_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_TRANSMISSION, material);
		float trans_tex = (oa_graph_mask & OA_GRAPH_TRANSMISSION) != 0
			? 1.0
			: material_textures[material.tex_idx1.y].Sample(trans_uv).r;
		float transmission = material.transmission * trans_tex * (1.0 - material.metalness);
		float3 V = surface_view(input.world_position, N);
		float3 H = unit_or(highlight_L + V, N);
		float fresnel = fresnel_schlick(f0_from_ior(material.specular_ior), dot(N, V)).r;
		float highlight = pow(saturate(dot(N, H)), lerp(64.0, 4.0, material.roughness));
		float reflection = transmission * fresnel;
		float opacity = coverage * (1.0 - transmission);
		return float4(diffuse * opacity + reflection * (0.35 + 0.65 * highlight),
			opacity + reflection);
	}

	float2 orm_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_ORM, material);
	float2 occ_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_OCCLUSION, material);
	float2 emit_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_EMISSION, material);
	float3 mr = material_textures[material.tex_idx0.y].Sample(orm_uv).rgb;
	float raw_roughness = (oa_graph_mask & OA_GRAPH_ROUGHNESS) != 0
		? material.roughness
		: material.roughness * mr.g;
	float roughness = clamp(raw_roughness, 0.045, 1.0);
	float metalness = (oa_graph_mask & OA_GRAPH_METALNESS) != 0
		? saturate(material.metalness)
		: saturate(material.metalness * mr.b);
	float ao = (oa_graph_mask & OA_GRAPH_OCCLUSION) != 0
		? saturate(material.occlusion_strength)
		: lerp(1.0, material_textures[material.tex_idx0.w].Sample(occ_uv).r, material.occlusion_strength);
	float3 emit_tex = (oa_graph_mask & OA_GRAPH_EMISSION) != 0
		? float3(1.0)
		: material_textures[material.tex_idx1.x].Sample(emit_uv).rgb;
	float3 emission = emit_tex * material.emission_color * material.emission_scale;
	float3 V = surface_view(input.world_position, N);
	float4 tangent = surface_anisotropy(material, input, uv, N, true);
	float dielectric_f0 = (material.specular_ior - 1.0) / (material.specular_ior + 1.0);
	float3 f0_diel = float3(dielectric_f0 * dielectric_f0) * material.specular_color;
	float3 f0 = f0_blend(base, f0_diel, metalness);
	float coat_weight = surface_spec_allow_coat() ? material.coat_weight : 0.0;
	float coat_roughness = clamp(material.coat_roughness, 0.045, 1.0);
	float3 coat_normal = vertex_normal;
	if (surface_spec_allow_coat() && coat_weight > 0.0) {
		float2 cw_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_COAT_WEIGHT, material);
		float2 cr_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_COAT_ROUGHNESS, material);
		if ((oa_graph_mask & OA_GRAPH_COAT_WEIGHT) == 0) {
			coat_weight *= material_textures[material.tex_idx1.z].Sample(cw_uv).r;
		}
		float raw_coat_r = (oa_graph_mask & OA_GRAPH_COAT_ROUGHNESS) != 0
			? material.coat_roughness
			: material.coat_roughness * material_textures[material.tex_idx1.w].Sample(cr_uv).g;
		coat_roughness = clamp(raw_coat_r, 0.045, 1.0);
		if ((material.inspection_mode & GLB_HAS_COAT_NORMAL) != 0) {
			float2 cn_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_COAT_NORMAL, material);
			float3 map_normal = material_textures[material.tex_idx2.x].Sample(cn_uv).xyz * 2.0 - 1.0;
			map_normal.xy *= material.coat_normal_scale;
			coat_normal = glb_normal(input, cn_uv, coat_normal, map_normal);
		}
	}
	coat_normal = front_face ? coat_normal : -coat_normal;
	bool coat_active = surface_spec_allow_coat() && coat_weight > 0.0 && material.coat_ior != 1.0;
	{
		float3 ssr_n = N;
		float ssr_r = roughness;
		float3 ssr_f0 = f0;
		if (coat_active && coat_roughness < roughness) {
			float3 coat_f0 = f0_from_ior(material.coat_ior);
			ssr_n = unit_or(lerp(N, coat_normal, coat_weight), N);
			ssr_r = lerp(roughness, coat_roughness, coat_weight);
			ssr_f0 = max(f0, coat_f0 * coat_weight);
		}
		gb_normal_roughness = float4(ssr_n, ssr_r);
		gb_f0_mask = float4(ssr_f0, 1.0);
	}
	bool fuzz_active = surface_spec_allow_sheen() && material.sheen_weight > 0.0;
	float3 fuzz_normal = fuzz_active ? unit_or(lerp(N, coat_normal, coat_weight), N) : N;
	float4 fuzz_param = fuzz_active
		? float4(saturate(material.sheen_color) * material.sheen_weight, material.sheen_roughness)
		: float4(0.0, 0.0, 0.0, -1.0);

	float shadow = key_visibility(input.world_position, face_normal);
	SurfaceDirectResult direct_res = evaluate_surface_lights_clustered(
		scene_lights, input.world_position, input.sv_position.xy, N, V, base, f0, roughness * roughness, metalness,
		shadow, material.diffuse_roughness, tangent, surface_scattering(material), subsurface_wrap(material),
		coat_active, coat_normal, coat_roughness * coat_roughness,
		fuzz_active, fuzz_normal, fuzz_param,
		surface_spec_allow_local_lights(),
		clustered_lights, cluster_grid, cluster_indices
	);
	float3 direct = direct_res.diffuse + direct_res.specular;
	// Neutral ambient fill for the camera light and missing environments.
	float3 diffuse_dome = lerp(0.24, 0.85, saturate(N.y * 0.5 + 0.5));
	float3 reflection = reflect(-V, N);
	if (tangent.w > 0.0) {
		float3 bitangent = cross(N, tangent.xyz);
		float3 bent = unit_or(V - bitangent * dot(V, bitangent), N);
		float mix_weight = pow(1.0 - tangent.w * (1.0 - roughness), 4.0);
		reflection = reflect(-V, unit_or(lerp(bent, N, mix_weight), N));
	}
	float n_dot_v = saturate(dot(N, V));
	float3 indirect_fresnel = fresnel_schlick_roughness(f0, n_dot_v, roughness);
	float env_blur = saturate(scene_lights.env_params.y);
	float3 specular_ibl;
	if ((surface_spec_ibl_ready_const() || scene_lights.use_ibl != 0) && scene_lights.ambient_scale > 0.0) {
		if (ibl_ready) {
			float spec_r = saturate(roughness + env_blur);
			diffuse_dome = ibl_diffuse(N, env_sh, scene_lights.env_params.x) + studio_lobes_convolved(N, 0.6);
			specular_ibl = ibl_specular(
				reflection, spec_r, f0, n_dot_v, env_prefiltered, env_brdf_lut, scene_lights.env_params.x)
				+ studio_lobes_convolved(reflection, spec_r) * indirect_fresnel;
		} else {
			diffuse_dome = dome_lobe(N, 1.35);
			specular_ibl = dome_lobe(reflection, 2.0 * roughness * roughness) * indirect_fresnel;
		}
	} else {
		float sky_weight = lerp(smoothstep(-0.2, 0.35, reflection.y), 0.5, roughness);
		specular_ibl = lerp(0.24, 0.85, sky_weight) * indirect_fresnel;
	}
	float3 diffuse_indirect = scene_lights.ambient_scale * diffuse_dome;
	if (surface_spec_allow_world_gi() && scene_lights.gi_grid_dims.w != 0 && scene_lights.gi_grid_min.w > 0.0) {
		// Probes separate directional sky visibility (alpha) from bounced
		// surface/emissive radiance (rgb) — like Lumen's radiance cache.
		// Local outdoor crevices already have per-pixel baked AO + SSAO, so
		// coarse probe sky occlusion only darkens genuinely enclosed spaces
		// (`sky_vis < 0.45`), while `gi_strength` scales pure bounced light
		// without washing out or multiplying the unoccluded sky.
		float4 probe_gi = sample_world_gi(input.world_position, N, V);
		float gi_strength = scene_lights.gi_grid_min.w;
		float sky_occ = smoothstep(0.0, 0.45, probe_gi.a);
		float sky_vis = lerp(1.0, sky_occ, saturate(gi_strength));
		diffuse_indirect = diffuse_indirect * sky_vis + probe_gi.rgb * gi_strength;
	}
	float3 diffuse_albedo = surface_spec_allow_sss()
		? lerp(base, saturate(material.subsurface_color), material.subsurface_weight)
		: base;
	float3 ambient = diffuse_indirect * diffuse_albedo
		* (1.0 - metalness) * (1.0 - indirect_fresnel)
		+ scene_lights.ambient_scale * specular_ibl;
	float3 coat_dome = float3(0.0);
	if (coat_active && scene_lights.ambient_scale > 0.0) {
		float3 coat_reflection = reflect(-V, coat_normal);
		float coat_sky = lerp(smoothstep(-0.2, 0.35, coat_reflection.y), 0.5, coat_roughness);
		coat_dome = (surface_spec_ibl_ready_const() || scene_lights.use_ibl != 0)
			? (ibl_ready
				? (ibl_prefiltered_sample(coat_reflection, saturate(coat_roughness + env_blur), env_prefiltered, scene_lights.env_params.x)
					+ studio_lobes_convolved(coat_reflection, saturate(coat_roughness + env_blur)))
				: dome_lobe(coat_reflection, 2.0 * coat_roughness * coat_roughness))
			: lerp(0.24, 0.85, coat_sky);
	}
	float throughput = 1.0;
	float3 coat = float3(0.0);
	float3 absorption = float3(1.0);
	if (surface_spec_allow_coat()) {
		coat = combine_coat(
			material, coat_normal, V, direct_res.coat, scene_lights.ambient_scale * coat_dome * ao, coat_weight, throughput
		);
		absorption = coat_absorption(material, coat_normal, V, coat_weight);
	}
	float4 fuzz = combine_fuzz(material, fuzz_normal, V, direct_res.fuzz, diffuse_indirect * ao);
	float3 radiance = clamp(throughput * absorption * (direct + ambient * ao + emission) + coat, 0.0, 60000.0);
	if (surface_spec_allow_transmission() && material.transmission > 0.0) {
		float2 trans_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_TRANSMISSION, material);
		float2 thick_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_THICKNESS, material);
		float trans_tex = (oa_graph_mask & OA_GRAPH_TRANSMISSION) != 0
			? 1.0
			: material_textures[material.tex_idx1.y].Sample(trans_uv).r;
		float transmission = material.transmission * trans_tex * (1.0 - metalness);
		float3 reflected = max(direct_res.specular + scene_lights.ambient_scale * specular_ibl * ao, 0.0);
		float3 F = fresnel_schlick(f0, n_dot_v);
		float reflectance = 1.0 - throughput * (1.0 - max(F.r, max(F.g, F.b)));
		float3 reflected_surface = throughput * absorption * (reflected + emission * coverage) + coat;
		if (mode == GLB_TEXTURED) {
			return composite_transmission(radiance, reflected_surface, float4(0.0),
				fuzz, transmission, coverage, reflectance);
		}
		float thick_tex = (oa_graph_mask & OA_GRAPH_THICKNESS) != 0
			? 1.0
			: material_textures[material.tex_idx2.y].Sample(thick_uv).g;
		float thickness = material.volume_thickness > 0.0
			? material.volume_thickness * thick_tex
			: 0.0;
		float4 backdrop = float4(0.0);
		if (transmission > 0.0 && reflectance < 1.0) {
			bool authored_volume = (material.inspection_mode & GLB_AUTHORED_VOLUME) != 0
				&& material.volume_thickness > 0.0;
			// A thickness edit adds macroscopic travel to thin plastic. Its
			// normal map remains in the reflection and surface lighting.
			float3 refraction_normal = material.volume_thickness > 0.0 && !authored_volume ? vertex_normal : N;
			float3 ray = refract(-V, refraction_normal, 1.0 / material.specular_ior);
			backdrop = sample_transmitted_scene(material, input, ray, thickness, roughness,
				saturate(raw_roughness), false);
			// A thickness edit on imported thin plastic retains its coverage tint.
			float3 tint = authored_volume ? base : lerp(float3(1.0), base, coverage);
			backdrop.rgb *= tint * absorption;
		}
		return composite_transmission(radiance, reflected_surface, backdrop, fuzz, transmission, coverage, reflectance);
	}
	return float4(radiance * (1.0 - fuzz.a) + fuzz.rgb, 1.0);
}

// ── Fragment entry point ──────────────────────────────────────────────────────

#ifdef SURFACE_MRT_GBUFFER
struct SurfaceFragmentOutput {
	float4 color : SV_Target0;
	float4 normal_roughness : SV_Target1;
	float4 f0_mask : SV_Target2;
};

SurfaceFragmentOutput pack_surface_output(float4 color, float4 nr, float4 f0) {
	SurfaceFragmentOutput out_val;
	out_val.color = color;
	out_val.normal_roughness = nr;
	out_val.f0_mask = f0;
	return out_val;
}
#else
#define SurfaceFragmentOutput float4
float4 pack_surface_output(float4 color, float4 nr, float4 f0) {
	return color;
}
#endif

#ifdef SURFACE_PEEL_COMPOSITE
[earlydepthstencil]
#endif
[shader("fragment")]
SurfaceFragmentOutput main(SurfaceVertexOutput input, bool front_face : SV_IsFrontFace)
#ifndef SURFACE_MRT_GBUFFER
	: SV_Target0
#endif
{
	MaterialParams material = materials[pc.material_index];
	float4 gb_nr = float4(0.0, 1.0, 0.0, 1.0);
	float4 gb_f0 = float4(0.0, 0.0, 0.0, 0.0);
	uint mode = surface_spec_mode(material);
	if (!surface_spec_hardware_cull()) {
		bool reject_face = (pc.face_pass == 1 && front_face) || (pc.face_pass == 2 && !front_face)
			|| (mode != GLB_WIREFRAME && surface_rejects_face(material, front_face));
		// Face rejection is uniform across every triangle and 2x2 quad, so rejecting
		// before sampling skips all PBR texture fetches, shadows, and IBL safely.
		if (reject_face && (mode != 0 || (surface_spec_allow_transmission() && material.transmission > 0.0))) {
			discard;
		}
	}
	float2 uv = surface_uv(input.uv, material);
	uint oa_graph_mask = 0u;
	float3 oa_graph_normal = float3(0.0, 0.0, 1.0);
#ifdef OA_MATERIAL_GRAPH
	// Node-graph statements splice in at the marker line below (OA DNA JIT
	// specialization). May read/assign `material.*`, `oa_graph_mask`,
	// `oa_graph_normal`, `uv`, `input`, `material_textures`, `pc`, and `materials`.
@@OA_MATERIAL_GRAPH@@
#endif
	if (mode != 0) {
		float2 base_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_BASE_COLOR, material);
		bool masked = surface_spec_alpha_mask(material);
		bool blended = (material.inspection_mode & GLB_ALPHA_BLEND) != 0;
		bool needs_base = mode != GLB_WIREFRAME && (mode != GLB_SHADED || masked || blended);
		float4 texel = needs_base ? material_textures[material.tex_idx0.x].Sample(base_uv) : float4(1.0);
		float alpha = texel.a * material.opacity;
		float4 color = render_glb(
			material, input, base_uv, front_face, texel.rgb, blended ? alpha : 1.0,
			oa_graph_mask, oa_graph_normal, gb_nr, gb_f0
		);
		// Finish implicit samples and derivatives before alpha-mask rejection.
		if (masked && alpha < material.alpha_cutoff) {
			discard;
		}
		float4 final_color = blended && (!surface_spec_allow_transmission() || material.transmission == 0.0)
			? float4(color.rgb * alpha, alpha)
			: color;
		return pack_surface_output(final_color, gb_nr, gb_f0);
	}

	// ── Base color ────────────────────────────────────────────────────────────
	float3 base_color = material.base_color * input.color.rgb;
#ifdef FEAT_BASE_TEXTURE
	float4 base_texel = material_textures[material.tex_idx0.x].Sample(uv);
	base_color *= base_texel.rgb;
	float base_alpha  = base_texel.a;
#else
	float base_alpha  = 1.0;
#endif
	float alpha_out = base_alpha * material.opacity * input.color.a;
	bool blended = (material.inspection_mode & GLB_ALPHA_BLEND) != 0;
	float coverage = blended ? alpha_out : 1.0;

	if (material.unlit != 0) {
		return pack_surface_output(
			float4(
				(base_color + material.emission_color * material.emission_scale)
					* scene_lights.env_params.w,
				1.0
			),
			gb_nr,
			gb_f0
		);
	}

	// ── ORM (occlusion / roughness / metalness) ────────────────────────────
	float ao        = 1.0;
	float roughness = material.roughness;
	float metalness = material.metalness;
#ifdef FEAT_ORM_TEXTURE
	float3 orm = material_textures[material.tex_idx0.y].Sample(uv).rgb;
	ao         = orm.r;
	roughness  = orm.g;
	metalness  = orm.b;
#endif

	// ── Normal map ────────────────────────────────────────────────────────────
	float3 N = normalize(input.world_normal);
#ifdef FEAT_NORMAL_TEXTURE
	// BC5 SNORM: RG stores XY of tangent-space normal; reconstruct Z.
	float2 rg  = material_textures[material.tex_idx0.z].Sample(uv).rg * 2.0 - 1.0;
	float  nz  = sqrt(max(0.0, 1.0 - dot(rg, rg)));
	float3 tbn_normal = float3(rg * material.normal_scale, nz);
	// TODO: rotate into world space via TBN when tangent stream is added.
	// For now tbn_normal overrides N when tangents are unavailable.
	N = normalize(tbn_normal);
#endif
	if (material.transmission > 0.0 && !front_face) {
		N = -N;
	}

	// ── Derived BRDF inputs ───────────────────────────────────────────────────
	float  alpha    = roughness * roughness; // perceptual → linear roughness
	float3 f0_diel  = f0_from_ior(material.specular_ior) * material.specular_color;
	float3 f0       = f0_blend(base_color, f0_diel, metalness);
	float3 V        = surface_view(input.world_position, N);
	float  n_dot_v  = saturate(dot(N, V));
	float4 tangent = surface_anisotropy(material, input, uv, N, false);

	// ── Lighting ──────────────────────────────────────────────────────────────
	bool coat_active = material.coat_weight > 0.0 && material.coat_ior != 1.0;
	float coat_roughness = clamp(material.coat_roughness, 0.045, 1.0);
	{
		float ssr_r = clamp(roughness, 0.045, 1.0);
		float3 ssr_f0 = f0;
		if (coat_active && coat_roughness < ssr_r) {
			float3 coat_f0 = f0_from_ior(material.coat_ior);
			ssr_r = lerp(ssr_r, coat_roughness, material.coat_weight);
			ssr_f0 = max(ssr_f0, coat_f0 * material.coat_weight);
		}
		gb_nr = float4(N, ssr_r);
		gb_f0 = float4(ssr_f0, 1.0);
	}
	bool fuzz_active = material.sheen_weight > 0.0;
	float4 fuzz_param = fuzz_active
		? float4(saturate(material.sheen_color) * material.sheen_weight, material.sheen_roughness)
		: float4(0.0, 0.0, 0.0, -1.0);
	SurfaceDirectResult direct_res = evaluate_surface_lights_clustered(
		scene_lights,
		input.world_position, input.sv_position.xy, N, V,
		base_color, f0, alpha, metalness, 1.0, material.diffuse_roughness,
		tangent, surface_scattering(material), subsurface_wrap(material),
		coat_active, N, coat_roughness * coat_roughness,
		fuzz_active, N, fuzz_param,
		surface_spec_allow_local_lights(),
		clustered_lights, cluster_grid, cluster_indices
	);
	float3 radiance = direct_res.diffuse + direct_res.specular;

	// Ambient: split-sum dome IBL when the convolved resources are bound,
	// plus flat ambient color and optional Tier 3 world-space probe GI.
	bool ibl_ready = scene_lights.use_ibl != 0 && scene_lights.env_ibl.x > 0.5;
	float env_blur = saturate(scene_lights.env_params.y);
	float3 indirect_fresnel = fresnel_schlick_roughness(f0, n_dot_v, roughness);
	float3 ambient_diffuse = ibl_ready
		? (ibl_diffuse(N, env_sh, scene_lights.env_params.x) + studio_lobes_convolved(N, 0.6))
			* scene_lights.ambient_scale
		: float3(0.0);
	float3 ambient_specular = ibl_ready
		? (ibl_specular(
				reflect(-V, N), saturate(roughness + env_blur), f0, n_dot_v,
				env_prefiltered, env_brdf_lut, scene_lights.env_params.x)
			+ studio_lobes_convolved(reflect(-V, N), saturate(roughness + env_blur)) * indirect_fresnel)
			* scene_lights.ambient_scale
		: float3(0.0);
	float3 flat_diffuse = scene_lights.ambient_color * scene_lights.ambient_scale;
	if (scene_lights.gi_grid_dims.w != 0 && scene_lights.gi_grid_min.w > 0.0) {
		float4 probe_gi = sample_world_gi(input.world_position, N, V);
		float gi_strength = scene_lights.gi_grid_min.w;
		float sky_occ = smoothstep(0.0, 0.45, probe_gi.a);
		float sky_vis = lerp(1.0, sky_occ, saturate(gi_strength));
		flat_diffuse = flat_diffuse * sky_vis + probe_gi.rgb * gi_strength;
	}
	float3 diffuse_tint = lerp(base_color, saturate(material.subsurface_color), material.subsurface_weight * (1.0 - metalness));
	float3 ambient = (ambient_diffuse * base_color * (1.0 - metalness) * (1.0 - indirect_fresnel) + ambient_specular)
									+ flat_diffuse * diffuse_tint * (1.0 - metalness);
	radiance += ambient * ao;

	// Emission.
	radiance += material.emission_color * material.emission_scale * scene_lights.env_params.w;

	float throughput;
	float3 coat = combine_coat(material, N, V, direct_res.coat, float3(0.0), material.coat_weight, throughput);
	float3 absorption = coat_absorption(material, N, V, material.coat_weight);
	radiance = radiance * throughput * absorption + coat;
	// Same fp16 ceiling as evaluate_all_lights: ambient, emission, and coat
	// additions after the light loop can still push the total past 65504.
	radiance = min(radiance, float3(60000.0, 60000.0, 60000.0));
	float4 fuzz = combine_fuzz(material, N, V, direct_res.fuzz, scene_lights.ambient_color * scene_lights.ambient_scale * ao);

	if (surface_spec_allow_transmission() && material.transmission > 0.0) {
		float transmission = material.transmission * (1.0 - metalness);
		float3 F = fresnel_schlick(f0, n_dot_v);
		float reflectance = 1.0 - throughput * (1.0 - max(F.r, max(F.g, F.b)));
		float3 emission = material.emission_color * material.emission_scale * scene_lights.env_params.w;
		float3 reflected = throughput * absorption * (direct_res.specular + ambient_specular * ao + emission * coverage) + coat;
		float4 backdrop = float4(0.0);
		if (transmission > 0.0 && reflectance < 1.0) {
			float3 ray = refract(-V, N, 1.0 / material.specular_ior);
			backdrop = sample_transmitted_scene(material, input, ray, material.volume_thickness, roughness, roughness, true);
			backdrop.rgb *= absorption;
		}
		if ((material.inspection_mode & GLB_ALPHA_MASK) != 0 && alpha_out < material.alpha_cutoff) {
			discard;
		}
		return pack_surface_output(
			composite_transmission(radiance, reflected, backdrop, fuzz, transmission, coverage, reflectance),
			gb_nr,
			gb_f0
		);
	}
	return pack_surface_output(float4(radiance * (1.0 - fuzz.a) + fuzz.rgb, alpha_out), gb_nr, gb_f0);
}
