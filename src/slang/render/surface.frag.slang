// Surface fragment shader — Tier 3 PBR material.
//
// Evaluates OA's metallic/roughness PBR material with:
//   - GGX microfacet specular (NDF + Smith G + Schlick F)
//   - Energy-conserving Lambertian diffuse
//   - Per-material scalar parameters from a uniform buffer (set 1, binding 3)
//   - Optional base-color, ORM, and normal map textures (descriptor set 1)
//   - Scene punctual lights from a uniform buffer (descriptor set 0)
//   - IBL stubs (returns 0 until cube maps are bound)
//
// Texture branches require shader compile-time defines. The current build
// leaves them disabled and evaluates scalar defaults:
//   FEAT_BASE_TEXTURE    — sample base_color_texture and multiply
//   FEAT_ORM_TEXTURE     — sample orm_texture (R=AO, G=rough, B=metal)
//   FEAT_NORMAL_TEXTURE  — sample normal_texture (BC5 RG, reconstruct Z)
//
// Descriptor set 0, binding 0 : ConstantBuffer<SceneLights>     (scene UBO)
// Descriptor set 1, binding 0 : Sampler2D   base_color_texture
// Descriptor set 1, binding 1 : Sampler2D   orm_texture
// Descriptor set 1, binding 2 : Sampler2D   normal_texture
//
// Push layout (128 bytes, matches surface.vert.slang):
//   offset   0 : row_major float4x4  model_view_projection  (64 bytes)
//   offset  64 : row_major float4x4  model_matrix           (64 bytes)
//
// The fragment stage has no push block; material scalars use binding 3.
//
// Provenance: OA Rust baseline blob aa362a019f705c6467909426fff32e5010682b59.
// Adaptation: symbol naming and comments only; shader algorithm is preserved.
// The previously claimed C++ donor is unavailable; see oaShading.md provenance.

#include "material_common.slang"
#include "brdf.slang"
#include "lights.slang"
#include "key_shadow.slang"

#include "surface_material.slang"

// ── Descriptor bindings ───────────────────────────────────────────────────────

[[vk::binding(0, 0)]] ConstantBuffer<SceneLights>  scene_lights;
[[vk::binding(1, 0)]] Sampler2D dome_texture;
[[vk::binding(2, 0)]] Texture2D<float> key_shadow_depth;

[[vk::binding(0, 1)]] Sampler2D  base_color_texture;
[[vk::binding(1, 1)]] Sampler2D  orm_texture;
[[vk::binding(2, 1)]] Sampler2D  normal_texture;
[[vk::binding(3, 1)]] ConstantBuffer<MaterialParams> material;
[[vk::binding(4, 1)]] Sampler2D  occlusion_texture;
[[vk::binding(5, 1)]] Sampler2D  emission_texture;

// Scene fragments write LINEAR HDR color into the R16G16B16A16_SFLOAT
// intermediate attachment. The ScenePost resolve pass owns the display
// transfer (exposure, tone mapping, sRGB encode) in
// scene_post.frag.slang, so nothing here encodes or clamps to display.
float srgb_to_linear(float value) {
	return value <= 0.04045 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4);
}

float key_visibility(float3 position, float3 normal) {
	if (scene_lights.use_key_shadow == 0) {
		return 1.0;
	}
	float3 projected = mul(float4(position, 1), scene_lights.key_view_projection).xyz;
	float facing = saturate(dot(normal, normalize(scene_lights.directional[0].direction)));
	return sample_key_visibility(key_shadow_depth, projected, facing);
}

float3 unit_or(float3 value, float3 fallback) {
	float length_sq = dot(value, value);
	return length_sq > 1e-20 && isfinite(length_sq) ? value * rsqrt(length_sq) : fallback;
}

// The dome is a linear equirectangular image. Wrap longitude and clamp
// latitude to the polar texel centers even with the shared repeat sampler.
float3 dome_sample(float3 direction) {
	const float inv_pi = 0.31830988618;
	float u = atan2(direction.z, direction.x) * (0.5 * inv_pi) + 0.5;
	float v = acos(clamp(direction.y, -1.0, 1.0)) * inv_pi;
	uint width, height;
	dome_texture.GetDimensions(width, height);
	float half_texel = 0.5 / float(height);
	return dome_texture.SampleLevel(float2(u, clamp(v, half_texel, 1.0 - half_texel)), 0.0).rgb;
}

// Deterministic cone quadrature for the viewport's diffuse and rough specular
// dome lobes. The ring tightens toward the mirror direction at low roughness.
float3 dome_lobe(float3 axis, float radius) {
	float3 up = abs(axis.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0);
	float3 tangent = normalize(cross(up, axis));
	float3 bitangent = cross(axis, tangent);
	float3 sum = dome_sample(axis) * 2.0;
	[unroll] for (int i = 0; i < 8; ++i) {
		float angle = float(i) * 0.7853981634;
		float3 radial = tangent * cos(angle) + bitangent * sin(angle);
		sum += dome_sample(normalize(axis + radius * radial));
	}
	return sum * 0.1;
}

// glTF tangent.w carries handedness. A local UV derivative frame supplies
// a fallback for primitives without authored tangent data.
float3 glb_normal(SurfaceVertexOutput input, float2 uv, float3 normal) {
	float3 dp_x = ddx(input.world_position);
	float3 dp_y = ddy(input.world_position);
	float2 uv_x = ddx(uv);
	float2 uv_y = ddy(uv);
	float3 map_normal = normal_texture.Sample(uv).xyz * 2.0 - 1.0;
	map_normal.xy *= material.normal_scale;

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

float4 render_glb(SurfaceVertexOutput input, float2 uv, bool front_face, float3 base_texel) {
	uint mode = material.inspection_mode & 0xFF;
	if (mode == GLB_WIREFRAME) {
		// Authored display tint, linearized for the HDR attachment.
		return float4(srgb_to_linear(0.68), srgb_to_linear(0.81), srgb_to_linear(0.94), 1.0);
	}

	float3 base = mode == GLB_SHADED
		? float3(0.49, 0.51, 0.54)
		: base_texel * material.base_color;
	if (mode == GLB_BASE_COLOR) {
		return float4(base, 1.0);
	}
	if (material.unlit != 0) {
		float3 emission = emission_texture.Sample(uv).rgb * material.emission_color * material.emission_scale;
		return float4(base + emission, 1.0);
	}
	float3 face_normal = unit_or(cross(ddy(input.world_position), ddx(input.world_position)), float3(0.0, 0.0, 1.0));
	float3 N = unit_or(input.world_normal, front_face ? face_normal : -face_normal);
	if ((material.inspection_mode & GLB_HAS_NORMAL) != 0) {
		N = glb_normal(input, uv, N);
	}
	if (!front_face) {
		N = -N;
	}
	if (mode == GLB_SHADED || mode == GLB_TEXTURED) {
		float3 L = unit_or(scene_lights.point[0].position - input.world_position, N);
		return float4(base * (0.20 + 0.80 * saturate(dot(N, L))), 1.0);
	}

	float3 mr = orm_texture.Sample(uv).rgb;
	float roughness = clamp(material.roughness * mr.g, 0.045, 1.0);
	float metalness = saturate(material.metalness * mr.b);
	float ao = lerp(1.0, occlusion_texture.Sample(uv).r, material.occlusion_strength);
	float3 emission = emission_texture.Sample(uv).rgb * material.emission_color * material.emission_scale;
	float3 V = unit_or(scene_lights.camera_position - input.world_position, N);
	float3 f0 = f0_blend(base, float3(0.04), metalness);
	float3 direct = evaluate_all_lights(
		scene_lights, input.world_position, N, V, base, f0, roughness * roughness, metalness,
		key_visibility(input.world_position, face_normal)
	);
	// Procedural hemisphere in world space, with a cool sky and warm ground.
	float3 ground = float3(0.30, 0.23, 0.18);
	float3 sky = float3(0.76, 0.87, 1.0);
	float3 diffuse_dome = lerp(ground, sky, saturate(N.y * 0.5 + 0.5));
	float3 reflection = reflect(-V, N);
	float reflection_y = reflection.y;
	float sky_weight = lerp(smoothstep(-0.2, 0.35, reflection_y), 0.5, roughness);
	float3 specular_dome = lerp(ground, sky, sky_weight);
	if (scene_lights.use_ibl != 0 && scene_lights.ambient_scale > 0.0) {
		diffuse_dome = dome_lobe(N, 1.35);
		specular_dome = dome_lobe(reflection, 2.0 * roughness * roughness);
	}
	float3 F = f0 + (1.0 - f0) * pow(1.0 - saturate(dot(N, V)), 5.0);
	float3 ambient = scene_lights.ambient_scale * (diffuse_dome * base * (1.0 - metalness) + specular_dome * F);
	return float4(max(direct + ambient * ao + emission, 0.0), 1.0);
}

// ── Fragment entry point ──────────────────────────────────────────────────────

[shader("fragment")]
float4 main(SurfaceVertexOutput input, bool front_face : SV_IsFrontFace) : SV_Target0 {
	float2 uv = surface_uv(input.uv, material);
	if (material.inspection_mode != 0) {
		uint mode = material.inspection_mode & 0xFF;
		bool masked = (material.inspection_mode & GLB_ALPHA_MASK) != 0;
		bool blended = (material.inspection_mode & GLB_ALPHA_BLEND) != 0;
		bool needs_base = mode != GLB_WIREFRAME && (mode != GLB_SHADED || masked || blended);
		float4 texel = needs_base ? base_color_texture.Sample(uv) : float4(1.0);
		float4 color = render_glb(input, uv, front_face, texel.rgb);
		float alpha = texel.a * material.opacity;
		// Finish implicit samples and derivatives before coverage rejection.
		if ((mode != GLB_WIREFRAME && (material.inspection_mode & GLB_SINGLE_SIDED) != 0 && !front_face)
			|| (masked && alpha < material.alpha_cutoff)) {
			discard;
		}
		return blended ? float4(color.rgb * alpha, alpha) : color;
	}

	// ── Base color ────────────────────────────────────────────────────────────
	float3 base_color = material.base_color * input.color.rgb;
#ifdef FEAT_BASE_TEXTURE
	float4 base_texel = base_color_texture.Sample(uv);
	base_color *= base_texel.rgb;
	float base_alpha  = base_texel.a;
#else
	float base_alpha  = 1.0;
#endif

	if (material.unlit != 0) {
		return float4(base_color + material.emission_color * material.emission_scale, 1.0);
	}

	// ── ORM (occlusion / roughness / metalness) ────────────────────────────
	float ao        = 1.0;
	float roughness = material.roughness;
	float metalness = material.metalness;
#ifdef FEAT_ORM_TEXTURE
	float3 orm = orm_texture.Sample(uv).rgb;
	ao         = orm.r;
	roughness  = orm.g;
	metalness  = orm.b;
#endif

	// ── Normal map ────────────────────────────────────────────────────────────
	float3 N = normalize(input.world_normal);
#ifdef FEAT_NORMAL_TEXTURE
	// BC5 SNORM: RG stores XY of tangent-space normal; reconstruct Z.
	float2 rg  = normal_texture.Sample(uv).rg * 2.0 - 1.0;
	float  nz  = sqrt(max(0.0, 1.0 - dot(rg, rg)));
	float3 tbn_normal = float3(rg * material.normal_scale, nz);
	// TODO: rotate into world space via TBN when tangent stream is added.
	// For now tbn_normal overrides N when tangents are unavailable.
	N = normalize(tbn_normal);
#endif

	// ── Derived BRDF inputs ───────────────────────────────────────────────────
	float  alpha    = roughness * roughness; // perceptual → linear roughness
	float3 f0_diel  = f0_from_ior(material.specular_ior) * material.specular_tint;
	float3 f0       = f0_blend(base_color, f0_diel, metalness);
	float3 V        = normalize(-input.world_position); // approximate; exact with camera_pos uniform
	float  n_dot_v  = saturate(dot(N, V));

	// ── Lighting ──────────────────────────────────────────────────────────────
	float3 radiance = evaluate_all_lights(
		scene_lights,
		input.world_position, N, V,
		base_color, f0, alpha, metalness
	);

	// Ambient (flat IBL stub).
	float3 ambient_diffuse  = ibl_diffuse(N);
	float3 ambient_specular = ibl_specular(reflect(-V, N), roughness, f0, n_dot_v);
	float3 ambient = (ambient_diffuse * base_color + ambient_specular)
									+ scene_lights.ambient_color * scene_lights.ambient_scale * base_color;
	radiance += ambient * ao;

	// Emission.
	radiance += material.emission_color * material.emission_scale;

	// ── Output ────────────────────────────────────────────────────────────────
	float alpha_out = base_alpha * material.opacity * input.color.a;
	return float4(radiance, alpha_out);
}
