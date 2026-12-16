// Compact single-sample G-buffer fragment shader for Screen-Space Specular
// Reflections (SSR). Reuses the Surface vertex shader and pipeline layout so
// normal maps, coat normals, ORM roughness/metalness, and alpha-cutout masks
// match the HDR Surface pass exactly.
//
// Targets:
//   SV_Target0 (R16G16B16A16_SFLOAT): (world_normal.xyz, effective_roughness)
//   SV_Target1 (R16G16B16A16_SFLOAT): (f0.rgb, ssr_mask)

#include "material_common.slang"
#include "surface_push.slang"
#include "brdf.slang"
#include "surface_material.slang"

[[vk::binding(0, 1)]] Sampler2D base_color_texture;
[[vk::binding(1, 1)]] Sampler2D orm_texture;
[[vk::binding(2, 1)]] Sampler2D normal_texture;
[[vk::binding(3, 1)]] ConstantBuffer<MaterialParams> material;
[[vk::binding(7, 1)]] Sampler2D coat_weight_texture;
[[vk::binding(8, 1)]] Sampler2D coat_roughness_texture;
[[vk::binding(9, 1)]] Sampler2D coat_normal_texture;

struct GbufferOutput {
	float4 normal_roughness : SV_Target0;
	float4 f0_mask : SV_Target1;
};

float3 unit_or(float3 value, float3 fallback) {
	float length_sq = dot(value, value);
	return length_sq > 1e-20 && isfinite(length_sq) ? value * rsqrt(length_sq) : fallback;
}

float3 gbuffer_mapped_normal(SurfaceVertexOutput input, float2 uv, float3 vertex_normal, float3 map_normal) {
	float3 dp1 = ddx(input.world_position);
	float3 dp2 = ddy(input.world_position);
	float2 duv1 = ddx(uv);
	float2 duv2 = ddy(uv);
	float det = duv1.x * duv2.y - duv1.y * duv2.x;
	if (abs(det) <= 1e-12) {
		return vertex_normal;
	}
	float3 raw_t = (dp1 * duv2.y - dp2 * duv1.y) / det;
	float3 tangent = unit_or(raw_t - vertex_normal * dot(vertex_normal, raw_t), float3(0.0));
	if (dot(tangent, tangent) <= 0.5) {
		return vertex_normal;
	}
	float3 raw_b = (dp2 * duv1.x - dp1 * duv2.x) / det;
	float handedness = dot(cross(vertex_normal, tangent), raw_b) < 0.0 ? -1.0 : 1.0;
	float3 bitangent = cross(vertex_normal, tangent) * handedness;
	return unit_or(
		tangent * map_normal.x + bitangent * map_normal.y + vertex_normal * map_normal.z,
		vertex_normal
	);
}

[shader("fragment")]
GbufferOutput main(SurfaceVertexOutput input, bool front_face : SV_IsFrontFace) {
	float2 base_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_BASE_COLOR, material);
	float2 orm_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_ORM, material);
	float2 normal_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_NORMAL, material);
	uint mode = material.inspection_mode & 0xFF;
	bool reject_face = (mode != GLB_WIREFRAME && surface_rejects_face(material, front_face));
	bool masked = (material.inspection_mode & GLB_ALPHA_MASK) != 0;

	float4 base_texel = (mode == 0 || mode == GLB_RENDERED || mode == GLB_TEXTURED || masked)
		? base_color_texture.Sample(base_uv)
		: float4(1.0);
	float alpha = base_texel.a * material.opacity;
	if (reject_face || (masked && alpha < material.alpha_cutoff)) {
		discard;
	}

	GbufferOutput out_val;
	// Inspection modes (Wireframe, BaseColor) and unlit materials do not receive SSR.
	if (material.unlit != 0 || mode == GLB_WIREFRAME || mode == GLB_BASE_COLOR) {
		out_val.normal_roughness = float4(0.0, 1.0, 0.0, 1.0);
		out_val.f0_mask = float4(0.0, 0.0, 0.0, 0.0);
		return out_val;
	}

	float3 face_normal = unit_or(cross(ddy(input.world_position), ddx(input.world_position)), float3(0.0, 0.0, 1.0));
	float3 vertex_normal = unit_or(input.world_normal, front_face ? face_normal : -face_normal);
	float3 N = vertex_normal;
	if (mode != 0 && (material.inspection_mode & GLB_HAS_NORMAL) != 0) {
		float3 map_normal = normal_texture.Sample(normal_uv).xyz * 2.0 - 1.0;
		map_normal.xy *= material.normal_scale;
		N = gbuffer_mapped_normal(input, normal_uv, N, map_normal);
	}
	if (!front_face) {
		N = -N;
	}

	float3 base = (mode == GLB_SHADED)
		? float3(0.214)
		: (mode != 0 ? base_texel.rgb * material.base_color : material.base_color * input.color.rgb);
	float roughness = clamp(material.roughness, 0.045, 1.0);
	float metalness = saturate(material.metalness);
	if (mode == GLB_RENDERED) {
		float3 mr = orm_texture.Sample(orm_uv).rgb;
		roughness = clamp(material.roughness * mr.g, 0.045, 1.0);
		metalness = saturate(material.metalness * mr.b);
	} else if (mode == GLB_SHADED || mode == GLB_TEXTURED) {
		// Clay/textured preview modes are matte diffuse without specular reflections.
		out_val.normal_roughness = float4(N, 1.0);
		out_val.f0_mask = float4(0.0, 0.0, 0.0, 0.0);
		return out_val;
	}

	float dielectric_f0 = (material.specular_ior - 1.0) / (material.specular_ior + 1.0);
	float3 f0_diel = float3(dielectric_f0 * dielectric_f0) * (mode == 0 ? material.specular_tint : float3(1.0));
	float3 f0 = f0_blend(base, f0_diel, metalness);

	// Blend clearcoat layer into effective SSR normal, roughness, and Fresnel F0
	// so glossy clearcoat over rough paint still produces crisp reflections.
	float coat_weight = material.coat_weight;
	if (coat_weight > 0.0 && material.coat_ior != 1.0) {
		float coat_roughness = clamp(material.coat_roughness, 0.045, 1.0);
		float3 coat_normal = vertex_normal;
		if (mode == GLB_RENDERED) {
			float2 cw_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_COAT_WEIGHT, material);
			float2 cr_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_COAT_ROUGHNESS, material);
			float2 cn_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_COAT_NORMAL, material);
			coat_weight *= coat_weight_texture.Sample(cw_uv).r;
			coat_roughness = clamp(material.coat_roughness * coat_roughness_texture.Sample(cr_uv).g, 0.045, 1.0);
			if ((material.inspection_mode & GLB_HAS_COAT_NORMAL) != 0) {
				float3 map_normal = coat_normal_texture.Sample(cn_uv).xyz * 2.0 - 1.0;
				map_normal.xy *= material.coat_normal_scale;
				coat_normal = gbuffer_mapped_normal(input, cn_uv, coat_normal, map_normal);
			}
		}
		if (!front_face) {
			coat_normal = -coat_normal;
		}
		float3 coat_f0 = f0_from_ior(material.coat_ior);
		if (coat_roughness < roughness) {
			N = unit_or(lerp(N, coat_normal, coat_weight), N);
			roughness = lerp(roughness, coat_roughness, coat_weight);
			f0 = max(f0, coat_f0 * coat_weight);
		}
	}

	out_val.normal_roughness = float4(N, roughness);
	out_val.f0_mask = float4(f0, 1.0);
	return out_val;
}
