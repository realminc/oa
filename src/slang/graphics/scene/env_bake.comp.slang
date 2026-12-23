// Environment dome bake — one thread per lat-long texel of the RGBA16F
// equirectangular dome the Surface/ScenePost shaders sample as
// `dome_texture`.
//
// Mode 0 (Physical): Preetham analytic sky — Perez luminance/chromaticity
// distributions from sun position and atmospheric turbidity, plus a
// flat-albedo ground. The analytic sun disk is not baked: the post pass
// composites it from `sun_disk`/`sun_disk_rgb` so specular dome sampling
// cannot hit it as fireflies. The dome radiance is normalized so zenith
// luminance is O(1); the host `intensity` field scales it at sample time.
//
// Mode 1 (Studio): smooth upper/lower hemisphere gradient. The studio
// lobes are deliberately NOT baked — they are evaluated at sample time
// around the punctual rig's UBO directions so light and lobe positions
// always match, in both world-anchored and camera-follow rigs.
//
// Intensity/rotation/blur are deliberately NOT baked either: they are
// sampling parameters in the scene-lights UBO and apply identically to
// baked and loaded domes.
//
// Push layout (64 bytes):
//   float4 sun_direction : xyz unit direction toward sun, w = mode
//   float4 params        : x turbidity, y ground_albedo,
//                          z/w legacy sun-disk params (disk moved to post)
//   float4 studio_sky    : rgb upper hemisphere, w unused
//   float4 studio_ground : rgb lower hemisphere, w unused

struct EnvBakePush {
	float4 sun_direction;
	float4 params;
	float4 studio_sky;
	float4 studio_ground;
};

[[vk::push_constant]] EnvBakePush pc;

[[vk::binding(0, 0)]] RWTexture2D<float4> dome;

// ── Preetham sky (Preetham, Shirley, Smits 1999) ────────────────────────────
//
// Perez all-weather distribution F(theta, gamma) = (1 + A e^(B/cos theta))
// (1 + C e^(D gamma) + E cos^2 gamma) evaluated per channel against the
// zenith value to give relative luminance/chrominance over the dome.

struct PerezParams {
	float a, b, c, d, e;
};

PerezParams perez_params(float turbidity, int channel) {
	// channel 0 = luminance Y, 1 = x, 2 = y (Preetham table 1).
	static const float coeff[5][3][2] = {
		{{0.1787, -1.4630}, {-0.0193, -0.2592}, {-0.0167, -0.2608}},
		{{-0.3554, 0.4275}, {-0.0665, 0.0008}, {-0.0950, 0.0092}},
		{{-0.0227, 5.3251}, {-0.0004, 0.2125}, {-0.0079, 0.2102}},
		{{0.1206, -2.5771}, {-0.0641, -0.8989}, {-0.0441, -1.6537}},
		{{-0.0670, 0.3703}, {-0.0033, 0.0452}, {-0.0109, 0.0529}},
	};
	PerezParams p;
	float t = turbidity;
	p.a = coeff[0][channel][0] * t + coeff[0][channel][1];
	p.b = coeff[1][channel][0] * t + coeff[1][channel][1];
	p.c = coeff[2][channel][0] * t + coeff[2][channel][1];
	p.d = coeff[3][channel][0] * t + coeff[3][channel][1];
	p.e = coeff[4][channel][0] * t + coeff[4][channel][1];
	return p;
}

float perez(PerezParams p, float cos_theta, float gamma) {
	float a_term = 1.0 + p.a * exp(p.b / max(cos_theta, 1e-3));
	float g_term = 1.0 + p.c * exp(p.d * gamma) + p.e * cos(gamma) * cos(gamma);
	return a_term * g_term;
}

// Zenith xyY (Preetham eq. 3, 10, 11). theta_s is the sun zenith angle in
// radians; Y is in kcd/m^2.
float3 zenith_xyy(float turbidity, float theta_s) {
	float chi = (4.0 / 9.0 - turbidity / 120.0) * (3.14159265 - 2.0 * theta_s);
	float lum_z = (4.0453 * turbidity - 4.9710) * tan(chi) - 0.2155 * turbidity + 2.4192;
	// Zenith chromaticity matrix (Preetham 1999, App. A.2): each row is a
	// cubic in theta_s; rows scale by T^2, T, 1.
	float ts2 = theta_s * theta_s;
	float ts3 = ts2 * theta_s;
	float t2 = turbidity * turbidity;
	float x_z =
		(0.00166 * ts3 - 0.00375 * ts2 + 0.00209 * theta_s) * t2
		+ (-0.02903 * ts3 + 0.06377 * ts2 - 0.03202 * theta_s + 0.00394) * turbidity
		+ (0.11693 * ts3 - 0.21196 * ts2 + 0.06052 * theta_s + 0.25886);
	float chroma_z =
		(0.00275 * ts3 - 0.00610 * ts2 + 0.00317 * theta_s) * t2
		+ (-0.04214 * ts3 + 0.08970 * ts2 - 0.04153 * theta_s + 0.00516) * turbidity
		+ (0.15346 * ts3 - 0.26756 * ts2 + 0.06670 * theta_s + 0.26688);
	return float3(x_z, chroma_z, max(lum_z, 0.0));
}

float3 xyy_to_rgb(float3 xyy) {
	// xyY -> XYZ -> linear sRGB.
	float x = xyy.x;
	float y = xyy.y;
	float Y = xyy.z;
	float X = y > 1e-5 ? x * Y / y : 0.0;
	float Z = y > 1e-5 ? (1.0 - x - y) * Y / y : 0.0;
	float3 rgb;
	rgb.r =  3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z;
	rgb.g = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z;
	rgb.b =  0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z;
	return rgb;
}

float3 physical_sky(float3 dir, float3 sun_dir, float turbidity) {
	float cos_theta = dir.y;
	// The Perez/zenith fit is only defined for a sun above the horizon;
	// pin it at the limb for below-horizon inputs so the dome degrades
	// to a dim twilight instead of exploding luminance.
	float theta_s = acos(clamp(sun_dir.y, 0.0, 1.0));
	float gamma = acos(clamp(dot(dir, sun_dir), -1.0, 1.0));

	// Dome radiance is normalized by zenith luminance so the baked dome is
	// O(1) and `intensity` remains the user-facing energy control.
	float3 z = zenith_xyy(turbidity, theta_s);
	float y_scale = max(z.z, 1e-3);
	float3 rgb = float3(0.0);
	if (cos_theta > 0.0) {
		// Perez channels run (Y, x, y); the zenith triple packs (x, y, Y),
		// so the product assembles xyY for xyy_to_rgb.
		float3 ratio;
		[unroll] for (int c = 0; c < 3; ++c) {
			PerezParams p = perez_params(turbidity, c);
			ratio[c] = perez(p, cos_theta, gamma) / max(perez(p, 1.0, theta_s), 1e-6);
		}
		rgb = max(xyy_to_rgb(z * ratio.yzx), 0.0) / y_scale;
	} else {
		// Below the horizon fade the limb value into flat ground so the dome
		// wraps smoothly for grazing camera directions.
		float3 limb_ratio;
		[unroll] for (int c = 0; c < 3; ++c) {
			PerezParams p = perez_params(turbidity, c);
			limb_ratio[c] = perez(p, 0.001, gamma) / max(perez(p, 1.0, theta_s), 1e-6);
		}
		float3 limb = max(xyy_to_rgb(z * limb_ratio.yzx), 0.0) / y_scale;
		float3 ground = float3(pc.params.y, pc.params.y, pc.params.y) * max(limb.r, 0.02);
		rgb = lerp(limb, ground, saturate(-cos_theta * 8.0));
	}

	// The sun disk is deliberately NOT baked: it is a display feature the
	// post pass composites analytically (matching UE's SkyAtmosphere, whose
	// captured sky excludes the disk). Baked into the texture it would be a
	// few saturated texels that specular dome sampling hits as single-pixel
	// fireflies — material sun response comes from the directional light.
	return rgb;
}

float3 studio_dome(float3 dir, float3 sky, float3 ground) {
	float blend = smoothstep(-0.25, 0.25, dir.y);
	return lerp(ground, sky, blend);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
	uint width, height;
	dome.GetDimensions(width, height);
	if (tid.x >= width || tid.y >= height) {
		return;
	}
	// Texel-center inverse of the equirect map used by dome_sample:
	//   u = atan2(z, x) / (2 pi) + 0.5,  v = acos(y) / pi.
	float u = (float(tid.x) + 0.5) / float(width);
	float v = (float(tid.y) + 0.5) / float(height);
	float phi = (u - 0.5) * 6.28318530718;
	float theta = v * 3.14159265359;
	float sin_theta = sin(theta);
	float3 dir = float3(sin_theta * cos(phi), cos(theta), sin_theta * sin(phi));

	float3 radiance;
	if (pc.sun_direction.w < 0.5) {
		radiance = physical_sky(
			dir,
			normalize(pc.sun_direction.xyz),
			pc.params.x);
	} else {
		radiance = studio_dome(dir, pc.studio_sky.rgb, pc.studio_ground.rgb);
	}
	dome[tid.xy] = float4(radiance, 1.0);
}
