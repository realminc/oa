// Surface fragment shader for generic scene materials and glTF preview.
// The base GGX lighting reuses OA's Rust baseline (fragment blob
// aa362a019f705c6467909426fff32e5010682b59). The dielectric coat is an
// OpenPBR 1.1.2 raster approximation using OA's existing GGX evaluator.

#include "material_common.slang"
#include "surface_push.slang"
#include "brdf.slang"
#include "lights.slang"
#include "key_shadow.slang"

#include "surface_material.slang"

// ── Descriptor bindings ───────────────────────────────────────────────────────

[[vk::binding(0, 0)]] ConstantBuffer<SceneLights>  scene_lights;
[[vk::binding(1, 0)]] Sampler2D dome_texture;
[[vk::binding(2, 0)]] Texture2D<float> key_shadow_depth;
[[vk::binding(3, 0)]] Sampler2D opaque_scene;
[[vk::binding(4, 0)]] Texture2D<float> opaque_depth;
[[vk::binding(5, 0)]] Texture2D<float4> gi_probes;

[[vk::binding(0, 1)]] Sampler2D  base_color_texture;
[[vk::binding(1, 1)]] Sampler2D  orm_texture;
[[vk::binding(2, 1)]] Sampler2D  normal_texture;
[[vk::binding(3, 1)]] ConstantBuffer<MaterialParams> material;
[[vk::binding(4, 1)]] Sampler2D  occlusion_texture;
[[vk::binding(5, 1)]] Sampler2D  emission_texture;
[[vk::binding(6, 1)]] Sampler2D transmission_texture;
[[vk::binding(7, 1)]] Sampler2D coat_weight_texture;
[[vk::binding(8, 1)]] Sampler2D coat_roughness_texture;
[[vk::binding(9, 1)]] Sampler2D coat_normal_texture;
[[vk::binding(10, 1)]] Sampler2D thickness_texture;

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

// Geomerics non-linear L1 SH irradiance reconstruction (divided by PI).
float eval_sh_l1_geomerics(float4 sh, float3 normal) {
	float r0 = max(sh.x, 0.0);
	if (r0 <= 1e-6) {
		return 0.0;
	}
	float3 l1 = sh.yzw;
	float r1 = length(l1);
	if (r1 <= 1e-6) {
		return r0;
	}
	float r_ratio = min(r1 / r0, 1.0);
	float q = saturate(0.5 * (1.0 + dot(l1 / r1, normal)));
	float p = 1.0 + 2.0 * r_ratio;
	float a = (1.0 - r_ratio) / (1.0 + r_ratio);
	return max(r0 * (a + (1.0 - a) * (p + 1.0) * pow(q, p)), 0.0);
}

// Tier 3 World-Space GI: DDGI-style trilinear + smooth normal wrap +
// Chebyshev visibility probe grid lookup. Returns diffuse irradiance / PI.
float3 sample_world_gi(float3 world_pos, float3 normal, float3 view_dir) {
	int3 dims = scene_lights.gi_grid_dims.xyz;
	if (scene_lights.gi_grid_dims.w == 0 || dims.x < 2 || dims.y < 2 || dims.z < 2) {
		return float3(0.0);
	}
	float mean_cell = max(scene_lights.gi_grid_inv_cell.w, 1e-4);
	float3 biased = world_pos + (normal * 0.22 + view_dir * 0.12) * mean_cell;
	float3 max_coord = float3(dims - 1);
	float3 coord = clamp((biased - scene_lights.gi_grid_min.xyz) * scene_lights.gi_grid_inv_cell.xyz, float3(0.0), max_coord);
	int3 base_idx = min(int3(floor(coord)), dims - 2);
	float3 frac = clamp(coord - float3(base_idx), float3(0.0), float3(1.0));
	float3 cell_size = rcp(max(scene_lights.gi_grid_inv_cell.xyz, float3(1e-6)));

	float3 sum = float3(0.0);
	float weight_sum = 0.0;
	[unroll] for (int corner = 0; corner < 8; ++corner) {
		int3 offset = int3(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
		int3 p = base_idx + offset;
		float3 trilinear_axis = lerp(1.0 - frac, frac, float3(offset));
		float trilinear = trilinear_axis.x * trilinear_axis.y * trilinear_axis.z;

		int row = p.z * dims.y + p.y;
		int col = p.x * 4;
		float4 vis = gi_probes.Load(int3(col + 3, row, 0));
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
		float4 sh_r = gi_probes.Load(int3(col + 0, row, 0));
		float4 sh_g = gi_probes.Load(int3(col + 1, row, 0));
		float4 sh_b = gi_probes.Load(int3(col + 2, row, 0));
		float3 irrad = float3(
			eval_sh_l1_geomerics(sh_r, normal),
			eval_sh_l1_geomerics(sh_g, normal),
			eval_sh_l1_geomerics(sh_b, normal)
		);
		sum += irrad * w;
		weight_sum += w;
	}
	return weight_sum > 1e-5 ? (sum / weight_sum) : float3(0.0);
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

// OpenPBR coat is a mixture of bare and coated substrate. Approximate
// the directional albedo of the rough coat by its view-angle Fresnel.
float3 evaluate_coat(
	float3 position,
	float3 N,
	float3 V,
	float3 ambient_specular,
	float visibility,
	float weight,
	float roughness,
	out float throughput
) {
	throughput = 1.0;
	if (weight <= 0.0 || material.coat_ior == 1.0) {
		return float3(0.0);
	}
	float3 f0 = f0_from_ior(material.coat_ior);
	float3 F = fresnel_schlick(f0, dot(N, V));
	throughput = 1.0 - weight * F.r;
	float3 direct = evaluate_all_lights(
		scene_lights, position, N, V, float3(0.0), float3(1.0), roughness * roughness, 1.0, visibility
	);
	return weight * F * (direct + ambient_specular);
}

// OpenPBR coat_color is the normal-incidence round-trip transmittance.
// The real-time preview uses the outgoing refracted angle for both paths.
float3 coat_absorption(float3 N, float3 V, float coverage) {
	if (coverage <= 0.0 || all(material.coat_color >= 1.0)) {
		return float3(1.0);
	}
	float cosine = saturate(dot(N, V));
	float eta = 1.0 / material.coat_ior;
	float inside_cosine = sqrt(max(1.0 - (1.0 - cosine * cosine) * eta * eta, 1e-4));
	return lerp(float3(1.0), pow(material.coat_color, 1.0 / inside_cosine), coverage);
}

float4 surface_scattering() {
	return float4(saturate(material.subsurface_color), material.subsurface_weight);
}

float3 subsurface_wrap() {
	return material.subsurface_radius / (1.0 + material.subsurface_radius);
}

float4 surface_fuzz(float3 position, float3 N, float3 V, float3 dome, float visibility) {
	if (material.sheen_weight <= 0.0) {
		return float4(0.0);
	}
	float roughness = material.sheen_roughness;
	float grazing = 1.0 - saturate(dot(N, V));
	// Approximate the gray directional albedo used for substrate attenuation.
	float albedo = material.sheen_weight * lerp(grazing * grazing, 0.5 * grazing + 0.15, roughness);
	float3 color = saturate(material.sheen_color);
	float3 direct = evaluate_all_lights(
		scene_lights, position, N, V, float3(0.0), float3(0.0), 0.0, 0.0, visibility,
		0.0, float4(0.0), float4(0.0), float3(0.0), float4(color * material.sheen_weight, roughness)
	);
	return float4(direct + albedo * color * dome, albedo);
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

float4 surface_anisotropy(SurfaceVertexOutput input, float2 uv, float3 N, bool authored_tangents) {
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
		if (travel > 0.0 && opaque_depth.Load(int3(pixel_exit, 0)) + 1e-5 < input.sv_position.z) {
			// Keep opaque foreground objects from bleeding into the refraction.
			backdrop = opaque_scene.SampleLevel(input.sv_position.xy / extent, 0.0);
		} else {
			backdrop = opaque_scene.SampleLevel(uv_exit, lod);
		}
	} else if (scene_lights.use_ibl != 0 && scene_lights.ambient_scale > 0.0) {
		backdrop = float4(scene_lights.ambient_scale * dome_lobe(ray, 2.0 * roughness * roughness), 1.0);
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
	float3 transmitted = reflected + (1.0 - reflectance) * backdrop.rgb;
	float alpha = reflectance + (1.0 - reflectance) * backdrop.a;
	return float4(lerp(radiance * coverage, transmitted, transmission) * (1.0 - fuzz.a) + fuzz.rgb,
		lerp(coverage, alpha, transmission) * (1.0 - fuzz.a) + fuzz.a);
}

float4 render_glb(SurfaceVertexOutput input, float2 uv, bool front_face, float3 base_texel, float coverage) {
	uint mode = material.inspection_mode & 0xFF;
	if (mode == GLB_WIREFRAME) {
		// Authored display tint, linearized for the HDR attachment.
		return float4(srgb_to_linear(0.68), srgb_to_linear(0.81), srgb_to_linear(0.94), 1.0);
	}

	// Middle gray is authored in display sRGB. Lighting runs in linear HDR.
	float3 base = mode == GLB_SHADED
		? float3(srgb_to_linear(0.5))
		: base_texel * material.base_color;
	if (mode == GLB_BASE_COLOR) {
		return float4(base, 1.0);
	}
	if (material.unlit != 0 && mode != GLB_SHADED) {
		float2 emit_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_EMISSION, material);
		float3 emission = emission_texture.Sample(emit_uv).rgb * material.emission_color * material.emission_scale;
		return float4(base + emission, 1.0);
	}
	float3 face_normal = unit_or(cross(ddy(input.world_position), ddx(input.world_position)), float3(0.0, 0.0, 1.0));
	float3 vertex_normal = unit_or(input.world_normal, front_face ? face_normal : -face_normal);
	float3 N = vertex_normal;
	if ((material.inspection_mode & GLB_HAS_NORMAL) != 0) {
		float2 normal_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_NORMAL, material);
		float3 map_normal = normal_texture.Sample(normal_uv).xyz * 2.0 - 1.0;
		map_normal.xy *= material.normal_scale;
		N = glb_normal(input, normal_uv, N, map_normal);
	}
	if (!front_face) {
		N = -N;
	}
	if (mode == GLB_SHADED || mode == GLB_TEXTURED) {
		float shadow = key_visibility(input.world_position, face_normal);
		float3 diffuse;
		float3 highlight_L;
		if (scene_lights.directional_count > 0) {
			// Use All Lights (`L`): full studio rig (key + fill + rim) + dome/IBL
			// on clay (Shaded) or albedo (Textured), with optional key shadow.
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
				? dome_lobe(N, 1.35)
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
		float transmission = material.transmission * transmission_texture.Sample(trans_uv).r
			* (1.0 - material.metalness);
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
	float3 mr = orm_texture.Sample(orm_uv).rgb;
	float roughness = clamp(material.roughness * mr.g, 0.045, 1.0);
	float metalness = saturate(material.metalness * mr.b);
	float ao = lerp(1.0, occlusion_texture.Sample(occ_uv).r, material.occlusion_strength);
	float3 emission = emission_texture.Sample(emit_uv).rgb * material.emission_color * material.emission_scale;
	float3 V = surface_view(input.world_position, N);
	float4 tangent = surface_anisotropy(input, uv, N, true);
	float dielectric_f0 = (material.specular_ior - 1.0) / (material.specular_ior + 1.0);
	float3 f0 = f0_blend(base, float3(dielectric_f0 * dielectric_f0), metalness);
	float shadow = key_visibility(input.world_position, face_normal);
	float3 direct = evaluate_all_lights(
		scene_lights, input.world_position, N, V, base, f0, roughness * roughness, metalness,
		shadow, material.diffuse_roughness, tangent, surface_scattering(), subsurface_wrap()
	);
	// Procedural hemisphere in world space, with a cool sky and warm ground.
	float3 ground = float3(0.30, 0.23, 0.18);
	float3 sky = float3(0.76, 0.87, 1.0);
	float3 diffuse_dome = lerp(ground, sky, saturate(N.y * 0.5 + 0.5));
	float3 reflection = reflect(-V, N);
	if (tangent.w > 0.0) {
		float3 bitangent = cross(N, tangent.xyz);
		float3 bent = unit_or(V - bitangent * dot(V, bitangent), N);
		float mix_weight = pow(1.0 - tangent.w * (1.0 - roughness), 4.0);
		reflection = reflect(-V, unit_or(lerp(bent, N, mix_weight), N));
	}
	float reflection_y = reflection.y;
	float sky_weight = lerp(smoothstep(-0.2, 0.35, reflection_y), 0.5, roughness);
	float3 specular_dome = lerp(ground, sky, sky_weight);
	if (scene_lights.use_ibl != 0 && scene_lights.ambient_scale > 0.0) {
		diffuse_dome = dome_lobe(N, 1.35);
		specular_dome = dome_lobe(reflection, 2.0 * roughness * roughness);
	}
	float3 F = f0 + (1.0 - f0) * pow(1.0 - saturate(dot(N, V)), 5.0);
	float3 diffuse_indirect = scene_lights.ambient_scale * diffuse_dome;
	if (scene_lights.gi_grid_dims.w != 0 && scene_lights.gi_grid_min.w > 0.0) {
		float3 probe_gi = sample_world_gi(input.world_position, N, V);
		float gi_strength = scene_lights.gi_grid_min.w;
		if (scene_lights.use_ibl != 0) {
			diffuse_indirect += probe_gi * gi_strength;
		} else {
			float gi_blend = saturate(gi_strength);
			diffuse_indirect = lerp(diffuse_indirect, probe_gi, gi_blend)
				+ max(gi_strength - 1.0, 0.0) * probe_gi;
		}
	}
	float3 ambient = diffuse_indirect * lerp(base, saturate(material.subsurface_color), material.subsurface_weight) * (1.0 - metalness)
		+ scene_lights.ambient_scale * specular_dome * F;
	float coat_weight = material.coat_weight;
	float coat_roughness = clamp(material.coat_roughness, 0.045, 1.0);
	float3 coat_normal = vertex_normal;
	if (coat_weight > 0.0) {
		float2 cw_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_COAT_WEIGHT, material);
		float2 cr_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_COAT_ROUGHNESS, material);
		coat_weight *= coat_weight_texture.Sample(cw_uv).r;
		coat_roughness = clamp(material.coat_roughness * coat_roughness_texture.Sample(cr_uv).g, 0.045, 1.0);
		if ((material.inspection_mode & GLB_HAS_COAT_NORMAL) != 0) {
			float2 cn_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_COAT_NORMAL, material);
			float3 map_normal = coat_normal_texture.Sample(cn_uv).xyz * 2.0 - 1.0;
			map_normal.xy *= material.coat_normal_scale;
			coat_normal = glb_normal(input, cn_uv, coat_normal, map_normal);
		}
	}
	coat_normal = front_face ? coat_normal : -coat_normal;
	float3 coat_dome = float3(0.0);
	if (coat_weight > 0.0 && material.coat_ior != 1.0 && scene_lights.ambient_scale > 0.0) {
		float3 coat_reflection = reflect(-V, coat_normal);
		float coat_sky = lerp(smoothstep(-0.2, 0.35, coat_reflection.y), 0.5, coat_roughness);
		coat_dome = scene_lights.use_ibl != 0
			? dome_lobe(coat_reflection, 2.0 * coat_roughness * coat_roughness)
			: lerp(ground, sky, coat_sky);
	}
	float throughput;
	float3 coat = evaluate_coat(
		input.world_position, coat_normal, V, scene_lights.ambient_scale * coat_dome * ao, shadow, coat_weight, coat_roughness, throughput
	);
	float3 absorption = coat_absorption(coat_normal, V, coat_weight);
	float4 fuzz = surface_fuzz(input.world_position, unit_or(lerp(N, coat_normal, coat_weight), N), V,
		scene_lights.ambient_scale * diffuse_dome * ao, shadow);
	float3 radiance = max(throughput * absorption * (direct + ambient * ao + emission) + coat, 0.0);
	if (material.transmission > 0.0) {
		float2 trans_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_TRANSMISSION, material);
		float2 thick_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_THICKNESS, material);
		float transmission = material.transmission * transmission_texture.Sample(trans_uv).r * (1.0 - metalness);
		float3 reflection_direct = evaluate_all_lights(
			scene_lights, input.world_position, N, V, float3(0.0), f0,
			roughness * roughness, 1.0, shadow, 0.0, tangent
		);
		float3 reflected = max(reflection_direct + scene_lights.ambient_scale * specular_dome * F * ao, 0.0);
		float reflectance = 1.0 - throughput * (1.0 - max(F.r, max(F.g, F.b)));
		float3 reflected_surface = throughput * absorption * (reflected + emission * coverage) + coat;
		float thickness = material.volume_thickness > 0.0
			? material.volume_thickness * thickness_texture.Sample(thick_uv).g
			: 0.0;
		float4 backdrop = float4(0.0);
		if (transmission > 0.0 && reflectance < 1.0) {
			bool authored_volume = (material.inspection_mode & GLB_AUTHORED_VOLUME) != 0
				&& material.volume_thickness > 0.0;
			// A thickness edit adds macroscopic travel to thin plastic. Its
			// normal map remains in the reflection and surface lighting.
			float3 refraction_normal = material.volume_thickness > 0.0 && !authored_volume ? vertex_normal : N;
			float3 ray = refract(-V, refraction_normal, 1.0 / material.specular_ior);
			backdrop = sample_transmitted_scene(input, ray, thickness, roughness,
				saturate(material.roughness * mr.g), false);
			// A thickness edit on imported thin plastic retains its coverage tint.
			float3 tint = authored_volume ? base : lerp(float3(1.0), base, coverage);
			backdrop.rgb *= tint * absorption;
		}
		return composite_transmission(radiance, reflected_surface, backdrop, fuzz, transmission, coverage, reflectance);
	}
	return float4(radiance * (1.0 - fuzz.a) + fuzz.rgb, 1.0);
}

// ── Fragment entry point ──────────────────────────────────────────────────────

#ifdef SURFACE_PEEL_COMPOSITE
[earlydepthstencil]
#endif
[shader("fragment")]
float4 main(SurfaceVertexOutput input, bool front_face : SV_IsFrontFace) : SV_Target0 {
	float2 uv = surface_uv(input.uv, material);
	uint mode = material.inspection_mode & 0xFF;
	bool reject_face = (pc.face_pass == 1 && front_face) || (pc.face_pass == 2 && !front_face)
		|| (mode != GLB_WIREFRAME && surface_rejects_face(material, front_face));
	if (mode != 0) {
		float2 base_uv = surface_map_uv(input.uv, input.uv1, GLB_UV1_BASE_COLOR, material);
		bool masked = (material.inspection_mode & GLB_ALPHA_MASK) != 0;
		bool blended = (material.inspection_mode & GLB_ALPHA_BLEND) != 0;
		bool needs_base = mode != GLB_WIREFRAME && (mode != GLB_SHADED || masked || blended);
		float4 texel = needs_base ? base_color_texture.Sample(base_uv) : float4(1.0);
		float alpha = texel.a * material.opacity;
		float4 color = render_glb(input, base_uv, front_face, texel.rgb, blended ? alpha : 1.0);
		// Finish implicit samples and derivatives before coverage rejection.
		if (reject_face || (masked && alpha < material.alpha_cutoff)) {
			discard;
		}
		return blended && material.transmission == 0.0 ? float4(color.rgb * alpha, alpha) : color;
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
	float alpha_out = base_alpha * material.opacity * input.color.a;
	bool blended = (material.inspection_mode & GLB_ALPHA_BLEND) != 0;
	float coverage = blended ? alpha_out : 1.0;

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
	if (material.transmission > 0.0 && !front_face) {
		N = -N;
	}

	// ── Derived BRDF inputs ───────────────────────────────────────────────────
	float  alpha    = roughness * roughness; // perceptual → linear roughness
	float3 f0_diel  = f0_from_ior(material.specular_ior) * material.specular_tint;
	float3 f0       = f0_blend(base_color, f0_diel, metalness);
	float3 V        = surface_view(input.world_position, N);
	float  n_dot_v  = saturate(dot(N, V));
	float4 tangent = surface_anisotropy(input, uv, N, false);

	// ── Lighting ──────────────────────────────────────────────────────────────
	float3 radiance = evaluate_all_lights(
		scene_lights,
		input.world_position, N, V,
		base_color, f0, alpha, metalness, 1.0, material.diffuse_roughness,
		tangent, surface_scattering(), subsurface_wrap()
	);

	// Ambient (flat IBL stub + optional Tier 3 world-space probe GI).
	float3 ambient_diffuse  = ibl_diffuse(N);
	float3 ambient_specular = ibl_specular(reflect(-V, N), roughness, f0, n_dot_v);
	float3 flat_diffuse = scene_lights.ambient_color * scene_lights.ambient_scale;
	if (scene_lights.gi_grid_dims.w != 0 && scene_lights.gi_grid_min.w > 0.0) {
		float3 probe_gi = sample_world_gi(input.world_position, N, V);
		float gi_strength = scene_lights.gi_grid_min.w;
		float gi_blend = saturate(gi_strength);
		flat_diffuse = lerp(flat_diffuse, probe_gi, gi_blend)
			+ max(gi_strength - 1.0, 0.0) * probe_gi;
	}
	float3 diffuse_tint = lerp(base_color, saturate(material.subsurface_color), material.subsurface_weight * (1.0 - metalness));
	float3 ambient = (ambient_diffuse * base_color + ambient_specular)
									+ flat_diffuse * diffuse_tint * (1.0 - metalness);
	radiance += ambient * ao;

	// Emission.
	radiance += material.emission_color * material.emission_scale;

	float throughput;
	float3 coat = evaluate_coat(input.world_position, N, V, float3(0.0), 1.0, material.coat_weight,
		clamp(material.coat_roughness, 0.045, 1.0), throughput
	);
	float3 absorption = coat_absorption(N, V, material.coat_weight);
	radiance = radiance * throughput * absorption + coat;
	float4 fuzz = surface_fuzz(input.world_position, N, V, scene_lights.ambient_color * scene_lights.ambient_scale * ao, 1.0);

	if (material.transmission > 0.0) {
		float transmission = material.transmission * (1.0 - metalness);
		float3 F = fresnel_schlick(f0, n_dot_v);
		float reflectance = 1.0 - throughput * (1.0 - max(F.r, max(F.g, F.b)));
		float3 reflection = evaluate_all_lights(
			scene_lights, input.world_position, N, V, float3(0.0), f0, alpha, metalness,
			1.0, material.diffuse_roughness, tangent
		);
		float3 emission = material.emission_color * material.emission_scale;
		float3 reflected = throughput * absorption * (reflection + ambient_specular * ao + emission * coverage) + coat;
		float4 backdrop = float4(0.0);
		if (transmission > 0.0 && reflectance < 1.0) {
			float3 ray = refract(-V, N, 1.0 / material.specular_ior);
			backdrop = sample_transmitted_scene(input, ray, material.volume_thickness, roughness, roughness, true);
			backdrop.rgb *= absorption;
		}
		if (reject_face || ((material.inspection_mode & GLB_ALPHA_MASK) != 0 && alpha_out < material.alpha_cutoff)) {
			discard;
		}
		return composite_transmission(radiance, reflected, backdrop, fuzz, transmission, coverage, reflectance);
	}
	return float4(radiance * (1.0 - fuzz.a) + fuzz.rgb, alpha_out);
}
