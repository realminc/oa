//! Environment light description.
//!
//! Follows the nvpro `vk_gltf_renderer` model: every source kind resolves to
//! one equirectangular dome image that the lighting shaders sample
//! (`dome_texture`). `Image` loads an EXR through the viewer environment
//! loader; `Physical` and `Studio` are baked on the GPU by
//! `env_bake.comp.slang` into the same RGBA16F lat-long surface.

/// Environment light source type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EnvironmentLightType {
	/// Preetham-class procedural sky with an analytic sun disk.
	Physical,
	/// Loaded equirectangular HDR image (EXR).
	Image,
	/// Studio hemisphere gradient with broad emissive lobes.
	#[default]
	Studio,
}

impl EnvironmentLightType {
	pub(crate) fn default_intensity(self) -> f32 {
		match self {
			Self::Image => 1000.0,
			Self::Physical => 1.0,
			Self::Studio => 0.35,
		}
	}
}

/// Physical-sky parameters for [`EnvironmentLightType::Physical`].
///
/// The model is the classic Preetham/Hosek-lineage analytic sky used by
/// path tracers: Perez luminance and chromaticity distributions driven by
/// atmospheric turbidity, an analytic sun disk, and a flat albedo ground.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalSkyLight {
	/// Sun elevation above the horizon in degrees (0 = horizon, 90 = zenith).
	pub sun_elevation_degrees: f32,
	/// Sun azimuth in degrees, counterclockwise from +X toward +Z.
	pub sun_azimuth_degrees: f32,
	/// Atmospheric turbidity (haze); physically meaningful range ~1.7–10.
	pub turbidity: f32,
	/// Flat ground reflectance baked below the horizon.
	pub ground_albedo: f32,
	/// Sun disk angular diameter in degrees (true sun ≈ 0.53°).
	pub sun_angular_diameter_degrees: f32,
	/// Direct sun illuminance in lux. Real-world midday sun at ground level
	/// is ~100000–127000 lx; a hazy afternoon ~30000, sunset a few thousand.
	/// Also drives the baked disk radiance.
	pub sun_intensity: f32,
}

impl Default for PhysicalSkyLight {
	fn default() -> Self {
		Self {
			sun_elevation_degrees: 50.0,
			sun_azimuth_degrees: 135.0,
			turbidity: 2.0,
			ground_albedo: 0.3,
			sun_angular_diameter_degrees: 0.5357,
			sun_intensity: 100000.0,
		}
	}
}

/// Studio rig parameters for [`EnvironmentLightType::Studio`].
///
/// The studio preset is fully procedural like [`PhysicalSkyLight`]: a smooth
/// upper/lower hemisphere gradient baked into the dome, plus a punctual
/// key/fill/rim rig with matching broad emissive lobes evaluated at sample
/// time around the same directions. Each direct light shares its direction
/// and color with its lobe; both are photometric — illuminance in lux,
/// lobe radiance in cd/m². `follow_camera` anchors the rig to the camera
/// (the dynamic viewport-shaded look) or to the world (static like the
/// Physical sun).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StudioSkyLight {
	/// Upper hemisphere color (linear RGB, in the dome's kcd/m² texel unit).
	pub sky_color: [f32; 3],
	/// Lower hemisphere color (linear RGB, in the dome's kcd/m² texel unit).
	pub ground_color: [f32; 3],
	/// Key light and lobe color (linear RGB components in `0..=1`).
	pub key_color: [f32; 3],
	/// Fill light and lobe color (linear RGB components in `0..=1`).
	pub fill_color: [f32; 3],
	/// Rim light and lobe color (linear RGB components in `0..=1`).
	pub rim_color: [f32; 3],
	/// Key lobe IBL radiance (cd/m²) around the punctual key direction —
	/// the softbox brightness the dome contributes toward that side.
	pub key_lobe_intensity: f32,
	/// Fill lobe IBL radiance (cd/m²) around the punctual fill direction.
	pub fill_lobe_intensity: f32,
	/// Rim lobe IBL radiance (cd/m²) around the punctual rim direction.
	pub rim_lobe_intensity: f32,
	/// Directional key illuminance in lux (upper-left of the rig).
	pub key: f32,
	/// Directional fill illuminance in lux (frontal).
	pub fill: f32,
	/// Directional rim illuminance in lux (back-right).
	pub rim: f32,
	/// Anchor the rig and its lobes to the camera frame (`true`, the
	/// dynamic viewport-shaded look) or to world space (`false`, static
	/// like the Physical sun).
	pub follow_camera: bool,
}

impl Default for StudioSkyLight {
	fn default() -> Self {
		Self {
			sky_color: [0.30, 0.34, 0.42],
			ground_color: [0.10, 0.10, 0.11],
			key_color: [1.0, 0.91, 0.80],
			fill_color: [0.76, 0.87, 1.0],
			rim_color: [0.90, 0.95, 1.0],
			key_lobe_intensity: 3000.0,
			fill_lobe_intensity: 1800.0,
			rim_lobe_intensity: 1200.0,
			key: 2800.0,
			fill: 1000.0,
			rim: 1500.0,
			follow_camera: true,
		}
	}
}

/// Composite dome light: which source produces the dome and how the
/// shading samples it.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvironmentLight {
	pub kind: EnvironmentLightType,
	/// Dome energy control (drives `ambient_scale` when the dome is bound).
	/// Physical and Studio multiply their dome radiance by it; `Image`
	/// instead targets a median luminance in cd/m² — the uploaded dome's
	/// measured median is divided out, so the field reads as absolute sky
	/// luminance regardless of the file's authoring scale.
	pub intensity: f32,
	/// Dome yaw rotation in degrees; applied as a longitude shift at sample
	/// time so it works identically for baked and loaded domes.
	pub rotation_degrees: f32,
	/// Prefilter blur, 0–1; selects deeper dome mip levels at sample time.
	pub blur: f32,
	/// Draw the Studio or Image dome as the viewport background.
	/// The Physical sky is always visible.
	pub show_dome: bool,
	/// Physical-sky parameters (used when `kind == Physical`).
	pub physical: PhysicalSkyLight,
	/// Studio dome parameters (used when `kind == Studio`).
	pub studio: StudioSkyLight,
}

impl Default for EnvironmentLight {
	fn default() -> Self {
		let kind = EnvironmentLightType::default();
		Self {
			kind,
			intensity: kind.default_intensity(),
			rotation_degrees: 0.0,
			blur: 0.0,
			show_dome: true,
			physical: PhysicalSkyLight::default(),
			studio: StudioSkyLight::default(),
		}
	}
}

impl PhysicalSkyLight {
	#[inline]
	#[must_use]
	pub fn new() -> Self {
		Self::default()
	}

	/// Unit direction from the dome center toward the sun.
	pub fn sun_direction(&self) -> [f32; 3] {
		let elevation = self.sun_elevation_degrees.to_radians();
		let azimuth = self.sun_azimuth_degrees.to_radians();
		[
			elevation.cos() * azimuth.cos(),
			elevation.sin(),
			elevation.cos() * azimuth.sin(),
		]
	}

	/// Zenith luminance in kcd/m² — the same Preetham 1999 fit the bake
	/// shader normalizes by (`zenith_xyy` in `env_bake.comp.slang`). The dome
	/// image stores normalized radiance, so this value times 1000 is the
	/// physical luminance scale (cd/m² per dome unit) the lighting UBO
	/// applies at sample time.
	pub fn zenith_luminance(&self) -> f32 {
		let turbidity = self.turbidity;
		let theta_s = (90.0 - self.sun_elevation_degrees.clamp(0.0, 90.0)).to_radians();
		let chi = (4.0 / 9.0 - turbidity / 120.0) * (std::f32::consts::PI - 2.0 * theta_s);
		((4.0453 * turbidity - 4.9710) * chi.tan() - 0.2155 * turbidity + 2.4192).max(0.0)
	}

	/// Normalized dome radiance for a world-space direction — the CPU port of
	/// `physical_sky` in `env_bake.comp.slang`, used to feed environment
	/// radiance into the probe GI bake (whose rays cannot sample the
	/// GPU-resident dome image). Returns dome texel units (zenith
	/// luminance normalized to O(1)); the caller multiplies by
	/// `intensity · luminance_scale` just like `dome_sample`.
	///
	/// The analytic sun disk is excluded exactly as the baked dome excludes
	/// it — the punctual directional carries the sun.
	#[allow(dead_code)]
	pub(crate) fn dome_radiance(&self, dir: [f32; 3]) -> [f32; 3] {
		let cos_theta = dir[1];
		let sun_dir = self.sun_direction();
		let theta_s = sun_dir[1].clamp(0.0, 1.0).acos();
		let gamma = (dir[0] * sun_dir[0] + dir[1] * sun_dir[1] + dir[2] * sun_dir[2])
			.clamp(-1.0, 1.0)
			.acos();

		let z = zenith_xyy(self.turbidity, theta_s);
		let y_scale = z[2].max(1e-3);
		if cos_theta > 0.0 {
			let mut ratio = [0.0f32; 3];
			for (c, slot) in ratio.iter_mut().enumerate() {
				let p = perez_params(self.turbidity, c);
				*slot = perez(p, cos_theta, gamma) / perez(p, 1.0, theta_s).max(1e-6);
			}
			// Perez channels run (Y, x, y); the zenith triple packs (x, y, Y).
			let xyy = [z[0] * ratio[1], z[1] * ratio[2], z[2] * ratio[0]];
			let rgb = xyy_to_rgb(xyy);
			[
				(rgb[0] / y_scale).max(0.0),
				(rgb[1] / y_scale).max(0.0),
				(rgb[2] / y_scale).max(0.0),
			]
		} else {
			let mut limb_ratio = [0.0f32; 3];
			for (c, slot) in limb_ratio.iter_mut().enumerate() {
				let p = perez_params(self.turbidity, c);
				*slot = perez(p, 0.001, gamma) / perez(p, 1.0, theta_s).max(1e-6);
			}
			let xyy = [
				z[0] * limb_ratio[1],
				z[1] * limb_ratio[2],
				z[2] * limb_ratio[0],
			];
			let limb_rgb = xyy_to_rgb(xyy);
			let limb = [
				(limb_rgb[0] / y_scale).max(0.0),
				(limb_rgb[1] / y_scale).max(0.0),
				(limb_rgb[2] / y_scale).max(0.0),
			];
			let g = self.ground_albedo * limb[0].max(0.02);
			let blend = (-cos_theta * 8.0).clamp(0.0, 1.0);
			[
				limb[0] + (g - limb[0]) * blend,
				limb[1] + (g - limb[1]) * blend,
				limb[2] + (g - limb[2]) * blend,
			]
		}
	}
}

// ── Preetham sky helpers (CPU port of `env_bake.comp.slang`) ────────────────

/// Perez all-weather distribution coefficients for one channel
/// (0 = luminance Y, 1 = x, 2 = y; Preetham table 1).
#[allow(dead_code)]
fn perez_params(turbidity: f32, channel: usize) -> [f32; 5] {
	const COEFF: [[[f32; 2]; 3]; 5] = [
		[[0.1787, -1.4630], [-0.0193, -0.2592], [-0.0167, -0.2608]],
		[[-0.3554, 0.4275], [-0.0665, 0.0008], [-0.0950, 0.0092]],
		[[-0.0227, 5.3251], [-0.0004, 0.2125], [-0.0079, 0.2102]],
		[[0.1206, -2.5771], [-0.0641, -0.8989], [-0.0441, -1.6537]],
		[[-0.0670, 0.3703], [-0.0033, 0.0452], [-0.0109, 0.0529]],
	];
	let mut p = [0.0f32; 5];
	for (i, slot) in p.iter_mut().enumerate() {
		*slot = COEFF[i][channel][0] * turbidity + COEFF[i][channel][1];
	}
	p
}

/// F(theta, gamma) = (1 + A e^(B/cosθ)) (1 + C e^(Dγ) + E cos²γ).
#[allow(dead_code)]
fn perez([a, b, c, d, e]: [f32; 5], cos_theta: f32, gamma: f32) -> f32 {
	(1.0 + a * (b / cos_theta.max(1e-3)).exp())
		* (1.0 + c * (d * gamma).exp() + e * gamma.cos() * gamma.cos())
}

/// Zenith xyY (Preetham eq. 3, 10, 11); `theta_s` is the sun zenith angle.
/// Returns `[x_z, y_z, Y_z]` with Y in kcd/m².
#[allow(dead_code)]
fn zenith_xyy(turbidity: f32, theta_s: f32) -> [f32; 3] {
	let chi = (4.0 / 9.0 - turbidity / 120.0) * (std::f32::consts::PI - 2.0 * theta_s);
	let lum_z = (4.0453 * turbidity - 4.9710) * chi.tan() - 0.2155 * turbidity + 2.4192;
	let ts2 = theta_s * theta_s;
	let ts3 = ts2 * theta_s;
	let t2 = turbidity * turbidity;
	let x_z = (0.00166 * ts3 - 0.00375 * ts2 + 0.00209 * theta_s) * t2
		+ (-0.02903 * ts3 + 0.06377 * ts2 - 0.03202 * theta_s + 0.00394) * turbidity
		+ (0.11693 * ts3 - 0.21196 * ts2 + 0.06052 * theta_s + 0.25886);
	let chroma_z = (0.00275 * ts3 - 0.00610 * ts2 + 0.00317 * theta_s) * t2
		+ (-0.04214 * ts3 + 0.08970 * ts2 - 0.04153 * theta_s + 0.00516) * turbidity
		+ (0.15346 * ts3 - 0.26756 * ts2 + 0.06670 * theta_s + 0.26688);
	[x_z, chroma_z, lum_z.max(0.0)]
}

/// xyY → XYZ → linear sRGB.
#[allow(dead_code)]
fn xyy_to_rgb([x, y, lum]: [f32; 3]) -> [f32; 3] {
	let big_x = if y > 1e-5 { x * lum / y } else { 0.0 };
	let big_z = if y > 1e-5 {
		(1.0 - x - y) * lum / y
	} else {
		0.0
	};
	[
		3.2404542 * big_x - 1.5371385 * lum - 0.4985314 * big_z,
		-0.969266 * big_x + 1.8760108 * lum + 0.0415560 * big_z,
		0.0556434 * big_x - 0.2040259 * lum + 1.0572252 * big_z,
	]
}

impl StudioSkyLight {
	#[inline]
	#[must_use]
	pub fn new() -> Self {
		Self::default()
	}

	/// Normalized dome radiance for a world-space direction — the CPU port of
	/// `studio_dome` + `studio_lobes_radiance`, used to feed environment
	/// radiance into the probe GI bake. `lobe_dirs` are the key/fill/rim rig
	/// directions in the same frame the lighting UBO writes (camera- or
	/// world-anchored); `blur` is `env.blur` (the lobe spread matches the
	/// shader's `1 - saturate(env_params.y)`). Returns dome texel units —
	/// authored kcd/m² — that `intensity · luminance_scale` scales at sample
	/// time exactly like `dome_sample`.
	#[allow(dead_code)]
	pub(crate) fn dome_radiance(
		&self,
		dir: [f32; 3],
		lobe_dirs: [[f32; 3]; 3],
		blur: f32,
	) -> [f32; 3] {
		let t = (-0.25_f32).smoothstep(0.25, dir[1]);
		let mut rgb = [
			self.ground_color[0] + (self.sky_color[0] - self.ground_color[0]) * t,
			self.ground_color[1] + (self.sky_color[1] - self.ground_color[1]) * t,
			self.ground_color[2] + (self.sky_color[2] - self.ground_color[2]) * t,
		];
		let spread = 1.0 - blur.clamp(0.0, 1.0);
		for (index, (intensity, color, sharpness)) in [
			(self.key_lobe_intensity, self.key_color, 12.0f32),
			(self.fill_lobe_intensity, self.fill_color, 5.0f32),
			(self.rim_lobe_intensity, self.rim_color, 8.0f32),
		]
		.into_iter()
		.enumerate()
		{
			// Lobe intensities enter the normalized dome divided by the
			// Studio luminance scale (1000), matching the UBO write.
			let normalized = intensity / 1000.0;
			if normalized <= 0.0 {
				continue;
			}
			let lobe_dir = lobe_dirs[index];
			let len =
				(lobe_dir[0] * lobe_dir[0] + lobe_dir[1] * lobe_dir[1] + lobe_dir[2] * lobe_dir[2]).sqrt();
			if len <= 1e-5 {
				continue;
			}
			let cos_angle = (dir[0] * lobe_dir[0] + dir[1] * lobe_dir[1] + dir[2] * lobe_dir[2]) / len;
			let falloff = (sharpness * spread * (cos_angle - 1.0)).exp() * normalized;
			rgb[0] += falloff * color[0];
			rgb[1] += falloff * color[1];
			rgb[2] += falloff * color[2];
		}
		rgb
	}
}

#[allow(dead_code)]
trait Smoothstep {
	fn smoothstep(self, edge1: f32, x: f32) -> f32;
}

impl Smoothstep for f32 {
	/// GLSL `smoothstep(edge0, edge1, x)` with self as edge0.
	fn smoothstep(self, edge1: f32, x: f32) -> f32 {
		let t = ((x - self) / (edge1 - self)).clamp(0.0, 1.0);
		t * t * (3.0 - 2.0 * t)
	}
}

impl EnvironmentLight {
	#[inline]
	#[must_use]
	pub fn new() -> Self {
		Self::default()
	}

	/// Dome-sample multiplier per unit of `intensity`.
	///
	/// Baked and loaded domes stay in author-friendly O(1) ranges; the
	/// lighting UBO multiplies dome samples by `intensity ·
	/// luminance_scale(image_median)` so the surface and post passes work
	/// in real scene luminance. `Physical` recovers its true sky luminance
	/// (the bake normalizes by the zenith luminance), `Studio` treats
	/// authored colors as kcd/m², and `Image` divides out the uploaded
	/// dome's measured median so `intensity` targets absolute luminance
	/// in cd/m².
	pub fn luminance_scale(&self, image_median: Option<f32>) -> f32 {
		match self.kind {
			EnvironmentLightType::Physical => self.physical.zenith_luminance().max(1.0e-3) * 1000.0,
			EnvironmentLightType::Studio => 1000.0,
			EnvironmentLightType::Image => 1.0 / image_median.unwrap_or(1.0).max(1.0e-3),
		}
	}

	/// Estimated mean luminance (cd/m²) of one normalized-dome-unit sample,
	/// before `intensity` is applied. Used only for auto-exposure metering.
	/// `Image` returns `1`: its median normalization makes `intensity`
	/// itself the displayed characteristic luminance.
	pub fn dome_mean_luminance(&self, _image_median: Option<f32>) -> f32 {
		match self.kind {
			EnvironmentLightType::Physical => self.luminance_scale(None),
			EnvironmentLightType::Studio => 1000.0 * 0.4,
			EnvironmentLightType::Image => 1.0,
		}
	}
}
