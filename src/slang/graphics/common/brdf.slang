// GGX microfacet BRDF functions for OA surface shading.
//
// Cook-Torrance specular uses a Trowbridge-Reitz distribution, separable
// Smith masking, and Schlick Fresnel. Diffuse uses the Lambertian model.
// All functions operate in world space with normalised input vectors.
//
// Reference:
//   - Filament PBR white-paper (Google, 2018)
//   - "Real Shading in Unreal Runtime 4" (Epic Games, SIGGRAPH 2013)
//
// Donor: oacpp/source/cpp/lib/oa/render/shader/graphics/brdf.slang
// Adaptation: IBL split-sum uses a GGX-prefiltered dome + BRDF LUT baked on
// the device (scene_env_brdf / scene_env_convolve); analytic terms are exact
// donor ports.

#ifndef OA_BRDF_SLANG
#define OA_BRDF_SLANG

// ── Constants ─────────────────────────────────────────────────────────────────

static const float PI = 3.14159265358979323846;
static const float INV_PI = 0.31830988618379067154;
static const float EPSILON = 1e-5;
// Linear-roughness floor for the analytic-light specular (perceptual ~0.045,
// the same floor evaluate_coat applies). Below it the GGX lobe narrows past
// pixel size and 100k-lux sun hits render as single-pixel fireflies.
static const float MIN_SPEC_ALPHA = 0.002;

// ── IOR → F0 conversion ───────────────────────────────────────────────────────

// Schlick F0 from index of refraction.
float3 f0_from_ior(float ior) {
	float f = (ior - 1.0) / (ior + 1.0);
	return float3(f * f, f * f, f * f);
}

// Rough surfaces average the grazing response over a wider reflection lobe.
float3 fresnel_schlick_roughness(float3 f0, float n_dot_v, float roughness) {
	return f0 + (max(float3(1.0 - roughness), f0) - f0) * pow(1.0 - n_dot_v, 5.0);
}

// Per-channel metalness blend: dielectrics use IOR-derived F0; metals use
// base color as F0 directly.
float3 f0_blend(float3 base_color, float3 f0_dielectric, float metalness) {
	return lerp(f0_dielectric, base_color, metalness);
}

// ── Schlick Fresnel ───────────────────────────────────────────────────────────

// F(v,h) = F0 + (1 - F0) * (1 - v·h)^5
float3 fresnel_schlick(float3 f0, float v_dot_h) {
	float t = 1.0 - saturate(v_dot_h);
	float t2 = t * t;
	float t5 = t2 * t2 * t;
	return f0 + (1.0 - f0) * t5;
}

// ── GGX NDF (Trowbridge-Reitz) ────────────────────────────────────────────────

// α = roughness²  (perceptual → linear roughness)
// D(h) = α² / (π * ((n·h)² * (α² - 1) + 1)²)
float ggx_ndf(float n_dot_h, float alpha) {
	float a2 = alpha * alpha;
	float d  = (n_dot_h * n_dot_h) * (a2 - 1.0) + 1.0;
	return a2 / max(PI * d * d, EPSILON);
}

// ── Smith GGX Geometry (separable masking) ────────────────────────────────────

// G1(x) = 2(n·x) / ((n·x) + sqrt(α² + (1-α²)(n·x)²))
float ggx_g1(float n_dot_x, float alpha) {
	float a2 = alpha * alpha;
	float d  = n_dot_x + sqrt(a2 + (1.0 - a2) * n_dot_x * n_dot_x);
	return (2.0 * n_dot_x) / max(d, EPSILON);
}

// G(v,l) = G1(v) * G1(l)
float ggx_geometry(float n_dot_v, float n_dot_l, float alpha) {
	return ggx_g1(n_dot_v, alpha) * ggx_g1(n_dot_l, alpha);
}

// ── Cook-Torrance specular BRDF ───────────────────────────────────────────────

// f_spec = D * G * F / (4 * n·v * n·l)
// Returns the specular radiance contribution; multiply by n·l * L_i at the
// call site.
float3 ggx_specular(
	float3 f0,
	float  n_dot_v,
	float  n_dot_l,
	float  n_dot_h,
	float  v_dot_h,
	float  alpha
) {
	float  D = ggx_ndf(n_dot_h, alpha);
	float  G = ggx_geometry(n_dot_v, n_dot_l, alpha);
	float3 F = fresnel_schlick(f0, v_dot_h);
	float  denom = max(4.0 * n_dot_v * n_dot_l, EPSILON);
	return (D * G * F) / denom;
}

// ── Energy-conserving Lambertian diffuse ──────────────────────────────────────

// Weighted by (1 - F) * (1 - metalness) so the total reflected energy ≤ 1.
// diffuse = (1 - F) * (1 - metalness) * base_color / π
float3 lambertian_diffuse(float3 base_color, float3 f0, float v_dot_h, float metalness) {
	float3 F   = fresnel_schlick(f0, v_dot_h);
	float3 kd  = (1.0 - F) * (1.0 - metalness);
	return kd * base_color * INV_PI;
}

// EON, Portsmouth et al., JCGT 14(1), Eq. 16 and Listing 1.
// https://jcgt.org/published/0014/01/06/
// Adapted to world-space dot products with the reference polynomial fit.
// Compute missing directional albedo directly to avoid cancellation near zero roughness.
float eon_albedo_deficit(float cosine, float scaled_roughness) {
	float x = 1.0 - cosine;
	float fitted = x * (0.0571085289 + x * (0.491881867 + x * (-0.332181442 + x * 0.0714429953)));
	return scaled_roughness * max(0.0, (0.5 - 2.0 * INV_PI / 3.0) - fitted);
}

float3 eon_diffuse(float3 color, float roughness, float n_dot_l, float n_dot_v, float l_dot_v) {
	const float c1 = 0.5 - 2.0 * INV_PI / 3.0;
	const float c2 = 2.0 / 3.0 - 28.0 * INV_PI / 15.0;
	float3 albedo = saturate(color);
	float scale = 1.0 / (1.0 + c1 * roughness);
	float s = l_dot_v - n_dot_l * n_dot_v;
	float projected = s > 0.0 ? s / max(max(n_dot_l, n_dot_v), EPSILON) : s;
	float3 single = albedo * scale * (1.0 + roughness * projected);
	float scaled_roughness = scale * roughness;
	float average_deficit = (c1 - c2) * scaled_roughness;
	float3 multiple_albedo = albedo * albedo * (1.0 - average_deficit) / (1.0 - albedo * average_deficit);
	// Cancel scaled_roughness from one deficit and the average deficit.
	float deficit_l = eon_albedo_deficit(n_dot_l, 1.0);
	float deficit_v = eon_albedo_deficit(n_dot_v, scaled_roughness);
	return (single + multiple_albedo * (deficit_l * deficit_v / (c1 - c2))) * INV_PI;
}

// Burley anisotropic GGX distribution with height-correlated Smith visibility.
// Adapted from the Khronos glTF anisotropy implementation to world-space directions.
float3 anisotropic_specular(float3 f0, float3 N, float3 V, float3 L, float3 H, float alpha, float4 tangent) {
	float3 T = tangent.xyz;
	float3 B = cross(N, T);
	float at = lerp(alpha, 1.0, tangent.w * tangent.w);
	float ab = alpha;
	float nh = saturate(dot(N, H));
	float nl = saturate(dot(N, L));
	float nv = saturate(dot(N, V));
	float product = at * ab;
	float3 h = float3(ab * dot(T, H), at * dot(B, H), product * nh);
	float quotient = product / max(dot(h, h), 1e-16);
	float distribution = product * quotient * quotient * INV_PI;
	float masking = nl * length(float3(at * dot(T, V), ab * dot(B, V), nv))
		+ nv * length(float3(at * dot(T, L), ab * dot(B, L), nl));
	return fresnel_schlick(f0, dot(V, H)) * distribution * saturate(0.5 / max(masking, EPSILON));
}

// Charlie sheen with the inexpensive Ashikhmin–Premoze visibility approximation.
float charlie_sheen(float nv, float nl, float nh, float roughness) {
	float inverse_alpha = 1.0 / max(roughness * roughness, 0.01);
	float distribution = (2.0 + inverse_alpha) * pow(saturate(1.0 - nh * nh), 0.5 * inverse_alpha) * (0.5 * INV_PI);
	return distribution * nl / max(4.0 * (nl + nv - nl * nv), EPSILON);
}

// ── Combined direct-light BRDF evaluation ─────────────────────────────────────

// Evaluates direct diffuse (+ subsurface) and specular lobes separately for one
// light sample so transmissive materials reuse the specular lobe without a
// second light-loop pass.
void brdf_direct_split(
	float3 base_color,
	float3 f0,
	float3 N,
	float3 V,
	float3 L,
	float  alpha,
	float  metalness,
	float  diffuse_roughness,
	float4 tangent,
	float4 scattering,
	float3 wrap,
	out float3 out_diffuse,
	out float3 out_specular
) {
	out_diffuse = float3(0.0);
	out_specular = float3(0.0);
	float nl_raw = dot(N, L);
	float nl = saturate(nl_raw);
	float nv = saturate(dot(N, V));
	if (nl > 0.0) {
		float3 half_sum = V + L;
		float3 H = half_sum * rsqrt(max(dot(half_sum, half_sum), 1e-8));
		float nh = saturate(dot(N, H));
		float vh = saturate(dot(V, H));
		float spec_alpha = max(alpha, MIN_SPEC_ALPHA);
		float3 spec = tangent.w > 0.0
			? anisotropic_specular(f0, N, V, L, H, spec_alpha, tangent)
			: ggx_specular(f0, nv, nl, nh, vh, spec_alpha);
		float3 diff = lambertian_diffuse(base_color, f0, vh, metalness);
		if (diffuse_roughness > 0.0 && metalness < 1.0) {
			float3 diffuse_weight = (1.0 - fresnel_schlick(f0, vh)) * (1.0 - metalness);
			diff = diffuse_weight * eon_diffuse(base_color, diffuse_roughness, nl, nv, dot(L, V));
		}
		out_specular = spec * nl;
		out_diffuse = diff * ((1.0 - scattering.w) * nl);
	}
	if (scattering.w > 0.0) {
		// Integral-preserving wrapped diffuse, a local preview of subsurface transport.
		float3 normalization = 1.0 + wrap;
		float3 scattered = max(nl_raw + wrap, 0.0) / (normalization * normalization);
		float3 fresnel = 1.0 - fresnel_schlick(f0, nv);
		out_diffuse += fresnel * scattering.rgb * scattered * scattering.w * (1.0 - metalness) * INV_PI;
	}
}

// Returns direct reflected radiance for one light sample (caller provides
// n·l * L_i * light_color).  Adds specular and diffuse lobes.
float3 brdf_direct(
	float3 base_color,
	float3 f0,
	float3 N,
	float3 V,
	float3 L,
	float  alpha,
	float  metalness,
	float  diffuse_roughness,
	float4 tangent,
	float4 scattering,
	float3 wrap,
	float4 fuzz
) {
	if (fuzz.w >= 0.0) {
		float nl = saturate(dot(N, L));
		float nv = saturate(dot(N, V));
		float3 half_sum = V + L;
		float3 H = half_sum * rsqrt(max(dot(half_sum, half_sum), 1e-8));
		float nh = saturate(dot(N, H));
		return fuzz.rgb * charlie_sheen(nv, nl, nh, fuzz.w);
	}
	float3 diff;
	float3 spec;
	brdf_direct_split(
		base_color, f0, N, V, L, alpha, metalness, diffuse_roughness, tangent, scattering, wrap,
		diff, spec
	);
	return diff + spec;
}

// ── Split-sum IBL ─────────────────────────────────────────────────────────────
// Hammersley low-discrepancy points + GGX importance sampling shared by the
// BRDF LUT bake (scene_env_brdf.comp.slang), the dome prefilter/SH projection
// (scene_env_convolve.comp.slang), and the fragment-side evaluators below.

// Radical-inverse base-2 Hammersley point for sample `i` of `count`.
float2 hammersley(uint i, uint count) {
	uint bits = i;
	bits = (bits << 16) | (bits >> 16);
	bits = ((bits & 0x55555555u) << 1) | ((bits & 0xAAAAAAAAu) >> 1);
	bits = ((bits & 0x33333333u) << 2) | ((bits & 0xCCCCCCCCu) >> 2);
	bits = ((bits & 0x0F0F0F0Fu) << 4) | ((bits & 0xF0F0F0F0u) >> 4);
	bits = ((bits & 0x00FF00FFu) << 8) | ((bits & 0xFF00FF00u) >> 8);
	return float2(float(i) / float(count), float(bits) * 2.3283064365386963e-10);
}

// GGX half-vector importance sample around `n`. `roughness` is perceptual;
// the alpha-squared conversion happens inside.
float3 importance_sample_ggx(float2 xi, float3 n, float roughness) {
	float alpha = roughness * roughness;
	float a2 = alpha * alpha;
	float phi = 2.0 * PI * xi.x;
	float cos_theta = sqrt((1.0 - xi.y) / (1.0 + (a2 - 1.0) * xi.y));
	float sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
	float3 h = float3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
	float3 up = abs(n.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
	float3 tangent = normalize(cross(up, n));
	float3 bitangent = cross(n, tangent);
	return normalize(tangent * h.x + bitangent * h.y + n * h.z);
}

// Real spherical-harmonics basis Y_k (order 3, k = 0..8) on a unit direction.
// The dome convolve projection pass and the fragment irradiance evaluator must
// use this identical basis.
float sh_basis(uint k, float3 d) {
	switch (k) {
	case 0: return 0.282094791773878;
	case 1: return 0.488602511902920 * d.y;
	case 2: return 0.488602511902920 * d.z;
	case 3: return 0.488602511902920 * d.x;
	case 4: return 1.092548430592079 * d.x * d.y;
	case 5: return 1.092548430592079 * d.y * d.z;
	case 6: return 0.315391565253520 * (3.0 * d.z * d.z - 1.0);
	case 7: return 1.092548430592079 * d.x * d.z;
	case 8: return 0.546274215296040 * (d.x * d.x - d.y * d.y);
	default: return 0.0;
	}
}

// Cosine-lobe convolution factors (Ramamoorthi & Hanrahan): projecting an
// irradiance (not radiance) SH scales radiance coefficients by band.
float sh_cosine_lobe(uint k) {
	return k == 0 ? PI : (k < 4 ? (2.0 * PI / 3.0) : (PI / 4.0));
}

// Irradiance on `n` from the cosine-convolved dome SH stored in `env_sh`
// (float4 per coefficient, xyz = RGB, produced by scene_env_convolve).
// Rotates `n` around +Y by `dome_rotation` to match `dome_sample_at`.
float3 ibl_diffuse(float3 n, StructuredBuffer<float4> env_sh, float dome_rotation) {
	float c = cos(dome_rotation);
	float s = sin(dome_rotation);
	float3 rot_n = float3(n.x * c - n.z * s, n.y, n.x * s + n.z * c);
	float3 irradiance = float3(0.0);
	[unroll] for (uint k = 0; k < 9; ++k) {
		irradiance += env_sh[k].xyz * sh_basis(k, rot_n);
	}
	return max(irradiance, float3(0.0));
}

// GGX-prefiltered equirect dome lookup for reflection direction `r` at
// perceptual `roughness`, honoring `dome_rotation` (env_params.x).
float3 ibl_prefiltered_sample(
	float3 r,
	float roughness,
	Sampler2D<float4> env_prefiltered,
	float dome_rotation
) {
	uint env_w, env_h, env_mips;
	env_prefiltered.GetDimensions(0, env_w, env_h, env_mips);
	float max_lod = float(max(env_mips, 1u) - 1u);
	float u = atan2(r.z, r.x) * (0.5 * INV_PI) + 0.5;
	u = fract(u + dome_rotation * (0.5 * INV_PI));
	float v = acos(clamp(r.y, -1.0, 1.0)) * INV_PI;
	float half_texel = 0.5 / float(max(env_h, 1u));
	return env_prefiltered
		.SampleLevel(float2(u, clamp(v, half_texel, 1.0 - half_texel)), saturate(roughness) * max_lod)
		.rgb;
}

// Split-sum specular: GGX-prefiltered dome mip selected by perceptual
// roughness, modulated by the (scale, bias) BRDF LUT. The equirect lookup
// applies the same yaw rotation convention as dome_sample_at.
float3 ibl_specular(
	float3 r,
	float roughness,
	float3 f0,
	float n_dot_v,
	Sampler2D<float4> env_prefiltered,
	Sampler2D<float4> env_brdf_lut,
	float dome_rotation
) {
	float3 prefiltered = ibl_prefiltered_sample(r, roughness, env_prefiltered, dome_rotation);
	float2 env = env_brdf_lut
		.SampleLevel(float2(saturate(n_dot_v), saturate(roughness)), 0.0)
		.rg;
	return prefiltered * (f0 * env.x + env.y);
}

#endif // OA_BRDF_SLANG
