use std::rc::Rc;

use crate::{Color, Error, Result, runtime::NativeRgbaImage};

// ── Configuration ─────────────────────────────────────────────────────────────

/// Configuration for one headless [`super::Renderer`] target ring.
#[derive(Clone, Debug, PartialEq)]
pub struct RendererConfig {
	/// Target width in pixels. Must be non-zero.
	pub width: u32,
	/// Target height in pixels. Must be non-zero.
	pub height: u32,
	/// Number of simultaneously retained target slots (1–4).
	pub target_slot_count: u32,
	/// Maximum vertex count per mesh frame. Zero disables the graphics path.
	pub max_vertex_count: u32,
	/// Maximum index count per mesh frame. Zero disables the graphics path.
	pub max_index_count: u32,
	/// Background clear color (linear RGBA, each component 0.0–1.0).
	pub clear_color: Color,
	/// Normalized light direction (XYZ) pointing from the surface toward the
	/// light; used by the vertex-color-lit and surface paths.
	pub light_direction: [f32; 3],
	/// Ambient light intensity (0.0–1.0) for the vertex-color-lit path.
	pub ambient: f32,
	/// Maximum number of distinct materials per `begin_frame_scene` call.
	///
	/// Must be in `[1, 64]`. Each material slot allocates one UBO and one
	/// descriptor set per render target slot. Default is `8`.
	pub max_materials_per_scene: u32,
}

impl Default for RendererConfig {
	fn default() -> Self {
		Self {
			width: 256,
			height: 192,
			target_slot_count: 3,
			max_vertex_count: 4096,
			max_index_count: 12288,
			clear_color: Color::new(0.02, 0.03, 0.05, 1.0),
			light_direction: [0.35, 0.82, 0.45],
			ambient: 0.24,
			max_materials_per_scene: 8,
		}
	}
}

/// Parameters for one procedural canvas-grid frame.
///
/// Fields map 1:1 onto the 100-byte fragment push block consumed by
/// `src/slang/ui/canvas_grid.frag.slang`; colors are packed `0xRRGGBBAA`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanvasGridFrame {
	/// Destination rect inside the render target, in pixels.
	pub dst_x: i32,
	pub dst_y: i32,
	pub dst_w: u32,
	pub dst_h: u32,
	/// Grid-line origin in target pixels (lines pass through this point).
	pub origin: [f32; 2],
	/// Minor-tier spacing in pixels on each axis. Must be finite and `>= 1`.
	pub minor_spacing: [f32; 2],
	/// Lines every `major_every` minors promote to the major tier (>= 1).
	pub major_every: u32,
	/// Lines every `super_major_every` majors promote further (>= 1).
	pub super_major_every: u32,
	/// Coverage thickness in pixels: minor, major, super-major, axis.
	pub thickness: [f32; 4],
	pub background_top_rgba: u32,
	pub background_bottom_rgba: u32,
	pub minor_rgba: u32,
	pub major_rgba: u32,
	pub super_major_rgba: u32,
	pub axis_rgba: u32,
	/// Radial-fade center in target pixels.
	pub fade_center: [f32; 2],
	/// Inner (full opacity) and outer (zero opacity) fade radii.
	pub fade_radii: [f32; 2],
	/// Layer enable bits, matching the fragment shader: bit 0 gradient
	/// background, bit 1 axes, bit 2 grid tiers, bit 3 radial fade,
	/// bit 4 background dither.
	pub flags: u32,
}

impl CanvasGridFrame {
	/// Flag mask enabling every layer (background, axes, grid, fade, dither).
	pub const ALL_FLAGS: u32 = 1 | 2 | 4 | 8 | 16;

	pub(crate) fn validate(&self) -> Result<()> {
		if self.dst_w == 0 || self.dst_h == 0 {
			return Err(Error::invalid_argument(
				"canvas-grid destination size must be non-zero",
			));
		}
		if self
			.thickness
			.iter()
			.chain(self.minor_spacing.iter())
			.chain(self.origin.iter())
			.chain(self.fade_center.iter())
			.chain(self.fade_radii.iter())
			.any(|v| !v.is_finite())
		{
			return Err(Error::invalid_argument(
				"canvas-grid parameters must be finite",
			));
		}
		if self.minor_spacing.iter().any(|v| *v <= 0.0) {
			return Err(Error::invalid_argument(
				"canvas-grid minor spacing must be positive",
			));
		}
		if self.major_every == 0 || self.super_major_every == 0 {
			return Err(Error::invalid_argument(
				"canvas-grid tier multipliers must be non-zero",
			));
		}
		if self.flags & !Self::ALL_FLAGS != 0 {
			return Err(Error::invalid_argument(
				"canvas-grid flags contain an unknown layer bit",
			));
		}
		Ok(())
	}

	pub(crate) fn pack_push(&self) -> [u8; 100] {
		let mut data = [0u8; 100];
		let ints = [self.dst_x as u32, self.dst_y as u32, self.dst_w, self.dst_h];
		let floats = [
			self.origin[0],
			self.origin[1],
			self.minor_spacing[0],
			self.minor_spacing[1],
		];
		let tier = [self.major_every, self.super_major_every];
		let colors = [
			self.background_top_rgba,
			self.background_bottom_rgba,
			self.minor_rgba,
			self.major_rgba,
			self.super_major_rgba,
			self.axis_rgba,
		];
		let fade = [
			self.fade_center[0],
			self.fade_center[1],
			self.fade_radii[0],
			self.fade_radii[1],
		];
		let mut off = 0;
		let mut put_u32 = |v: u32| {
			data[off..off + 4].copy_from_slice(&v.to_le_bytes());
			off += 4;
		};
		for v in ints {
			put_u32(v);
		}
		for v in floats {
			put_u32(v.to_bits());
		}
		for v in tier {
			put_u32(v);
		}
		for v in self.thickness {
			put_u32(v.to_bits());
		}
		for v in colors {
			put_u32(v);
		}
		for v in fade {
			put_u32(v.to_bits());
		}
		put_u32(self.flags);
		debug_assert_eq!(off, 100);
		data
	}
}

/// Parameters for the world-space ground grid drawn inside a scene frame.
///
/// The grid is a finite quad on `plane_y` drawn as real geometry inside the
/// scene pass. It uses no scene vertex or index capacity. Its lines test and
/// write depth, so nearer geometry occludes the grid. Line tiers and
/// colors map onto the 112-byte push block consumed by
/// `src/slang/graphics/scene/scene_grid.frag.slang`; colors are packed `0xRRGGBBAA`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneGridConfig {
	/// World-space Y of the grid plane.
	pub plane_y: f32,
	/// Half-extent of the ground quad in world units. `<= 0` derives 8× the
	/// scene's XZ bounding half-extent (minimum extent 4.0).
	pub extent: f32,
	/// Minor-tier line spacing in world units. `<= 0` derives `extent / 24`.
	pub spacing: f32,
	/// Radial distance in world units where lines begin fading. `<= 0`
	/// derives `extent * 0.2`.
	pub fade_inner: f32,
	/// Radial distance in world units where lines are fully faded. `<= 0`
	/// derives `extent`.
	pub fade_outer: f32,
	/// Every `major_every`-th minor line renders in the major color.
	/// `0`/`1` disables the major tier.
	pub major_every: u32,
	pub minor_rgba: u32,
	pub major_rgba: u32,
	/// Color of the world X axis line (at z == 0).
	pub axis_x_rgba: u32,
	/// Color of the world Z axis line (at x == 0).
	pub axis_z_rgba: u32,
}

// Dark-canvas guide palette from the OA media Viewer.
pub(crate) const DARK_GRID_MINOR: Color = Color::new(1.0, 1.0, 1.0, 0.045);
pub(crate) const DARK_GRID_MAJOR: Color = Color::new(0.78, 0.80, 0.82, 0.16);
pub(crate) const DARK_GRID_AXIS: Color = Color::new(0.0, 0.0, 0.0, 0.82);

impl Default for SceneGridConfig {
	fn default() -> Self {
		Self {
			plane_y: 0.0,
			extent: 0.0,
			spacing: 0.0,
			fade_inner: 0.0,
			fade_outer: 0.0,
			major_every: 10,
			minor_rgba: DARK_GRID_MINOR.to_u32(),
			major_rgba: DARK_GRID_MAJOR.to_u32(),
			axis_x_rgba: DARK_GRID_AXIS.to_u32(),
			axis_z_rgba: DARK_GRID_AXIS.to_u32(),
		}
	}
}

impl SceneGridConfig {
	pub(crate) fn validate(&self) -> Result<()> {
		for (name, value) in [
			("plane_y", self.plane_y),
			("extent", self.extent),
			("spacing", self.spacing),
			("fade_inner", self.fade_inner),
			("fade_outer", self.fade_outer),
		] {
			if !value.is_finite() {
				return Err(Error::invalid_argument(format!(
					"scene-grid {name} must be finite"
				)));
			}
		}
		Ok(())
	}
}
/// Post-processing chain applied by the scene resolve pass.
///
/// Scene frames always render into a linear HDR intermediate and resolve
/// through `scene_post.frag.slang` into the display attachment. `enabled`
/// gates the artistic stages — exposure, tone mapping, vignette, and
/// chromatic aberration; with post disabled the resolve still runs as a
/// plain linear → sRGB encode, which is what inspection modes use.
/// Focus distance source for physically based Depth of Field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepthOfFieldFocusMode {
	/// Automatically track the camera's orbit/aim target distance.
	#[default]
	Aim,
	/// Use the explicit `dof_focus_distance` value in scene units.
	Manual,
}

/// Tone-map operator applied to the exposed HDR frame before the sRGB encode.
///
/// The discriminants are the packed push-constant value consumed by
/// `scene_post.frag.slang` (flags bits 16–17); do not reorder.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToneMappingMode {
	/// Clamp to the display range — a plain linear→sRGB view transform with
	/// no highlight compression (Maya's Raw/sRGB view).
	Srgb = 0,
	/// ACES filmic fit (Hill RRT/ODT approximation) — the operator family
	/// Unreal's viewport tone mapper implements.
	#[default]
	Aces = 1,
	/// Khronos PBR Neutral — keeps material colors closest to authored albedo.
	KhronosNeutral = 2,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScenePostConfig {
	/// Master switch for the artistic post effects.
	pub enabled: bool,
	/// Apply `tone_mapping_mode` tone mapping when post is enabled.
	pub tone_mapping: bool,
	/// Tone-map operator used while `tone_mapping` is enabled.
	pub tone_mapping_mode: ToneMappingMode,
	/// Blend from clipped linear color to tone-mapped color in `0..=1`.
	pub tone_mapping_strength: f32,
	/// Auto-exposure (metering) toggle. When `true` — the default — the resolve
	/// multiplies scene radiance by a host-computed factor mapping the
	/// estimated mean scene luminance (cd/m²) to the midtone target, like UE's
	/// eye adaptation. When `false`, `exposure` is the fixed multiplier.
	pub exposure_auto: bool,
	/// Fixed pre-tonemap exposure in EV stops, applied only when
	/// `exposure_auto` is `false` (UE "Fixed Exposure"): the resolve
	/// multiplies scene radiance by `2^-exposure`. `0` is the identity;
	/// `+1` halves output (one stop darker).
	pub exposure: f32,
	/// Corner darkening strength in `0..=1`.
	pub vignette: f32,
	/// Radial channel separation as a fraction of the distance from frame center.
	pub chromatic_aberration: f32,
	/// MSAA sample count for scene geometry; `1` disables multisampling.
	/// Valid values are powers of two up to the device's
	/// `framebufferColorSampleCounts`/`framebufferDepthSampleCounts` limits.
	pub msaa_samples: u32,
	/// Full-resolution Halton-jittered Temporal Anti-Aliasing (TAA) toggle.
	/// Anti-aliases geometry edges, specular highlights, and alpha masks at 1×
	/// raster cost with YCoCg variance clipping and Catmull-Rom history filtering.
	pub taa: bool,
	/// Screen-space ambient occlusion toggle.
	pub ambient_occlusion: bool,
	/// SSAO strength in `0..=2`.
	pub ambient_occlusion_strength: f32,
	/// Multiplier for the viewport-scaled SSAO sampling radius in `0.25..=4`.
	pub ambient_occlusion_radius: f32,
	/// Depth-aware SSAO filter spacing in pixels, in `0..=4`. Zero disables filtering.
	pub ambient_occlusion_softness: f32,
	/// Additive HDR bloom strength in `0..=2`. Zero disables bloom.
	pub bloom: f32,
	/// Soft-knee luminance threshold for HDR bloom extraction in `0..=16`.
	pub bloom_threshold: f32,
	/// Add a lens flare when the Physical sun is visible in a perspective view.
	pub sun_flare: bool,
	/// Screen-space 1-bounce indirect diffuse lighting (SSGI) toggle.
	pub indirect_lighting: bool,
	/// Screen-space indirect bounce intensity in `0..=5`.
	pub indirect_strength: f32,
	/// Screen-space indirect sampling radius multiplier in `0.25..=4`.
	pub indirect_radius: f32,
	/// Tier 3 world-space irradiance probe GI toggle (software BVH, no RTX required).
	pub world_gi: bool,
	/// World-space probe GI bounce intensity in `0..=5`.
	pub world_gi_strength: f32,
	/// Number of diffuse bounces in `1..=4` (`1` = direct + emissive; `2..=4` =
	/// sky bounce + iterative higher-order diffuse bounces).
	pub world_gi_bounces: u32,
	/// Bounce surface albedo multiplier in `0.5..=4.0` (UE Lumen Diffuse Color Boost).
	pub world_gi_diffuse_boost: f32,
	/// Interior sky-ambient occlusion strength in `0..=1` (`0` = full sky leaking).
	pub world_gi_sky_occlusion: f32,
	/// Probe density and ray-count quality multiplier in `0.5..=2.0`.
	pub world_gi_quality: f32,
	/// Screen-space specular reflections (SSR) toggle.
	pub ssr: bool,
	/// Screen-space specular reflection intensity in `0..=2`.
	pub ssr_strength: f32,
	/// Maximum perceptual surface roughness eligible for SSR in `0.05..=1`.
	pub ssr_max_roughness: f32,
	/// Bilateral spatial blur & mip softening for SSR in `0..=2` (`0` = sharp mirror, `0.25` default).
	pub ssr_blur: f32,
	/// Physically based thin-lens Depth of Field toggle.
	pub depth_of_field: bool,
	/// Focus distance mode (`Aim` tracks orbit target; `Manual` uses `dof_focus_distance`).
	pub dof_focus_mode: DepthOfFieldFocusMode,
	/// Manual focus distance in world units (`> 0`).
	pub dof_focus_distance: f32,
	/// Lens aperture f-number (`0.7..=64.0`, default `2.8`). Lower values give shallower focus.
	pub dof_f_stop: f32,
	/// Maximum blur circle radius in pixels (`0.0..=48.0`, default `14.0`).
	pub dof_max_blur_px: f32,
	/// Aperture blade count (`0` = circular, `3..=12` = polygonal bokeh).
	pub dof_aperture_blades: u32,
}

impl Default for ScenePostConfig {
	fn default() -> Self {
		Self {
			enabled: true,
			tone_mapping: true,
			tone_mapping_mode: ToneMappingMode::Aces,
			tone_mapping_strength: 1.0,
			exposure_auto: true,
			exposure: 0.0,
			vignette: 0.25,
			chromatic_aberration: 0.005,
			msaa_samples: 1,
			taa: false,
			ambient_occlusion: false,
			ambient_occlusion_strength: 1.0,
			ambient_occlusion_radius: 1.0,
			ambient_occlusion_softness: 1.0,
			bloom: 0.0,
			bloom_threshold: 1.0,
			sun_flare: false,
			indirect_lighting: false,
			indirect_strength: 0.65,
			indirect_radius: 1.5,
			world_gi: false,
			world_gi_strength: 1.0,
			world_gi_bounces: 2,
			world_gi_diffuse_boost: 1.0,
			world_gi_sky_occlusion: 1.0,
			world_gi_quality: 1.0,
			ssr: false,
			ssr_strength: 1.0,
			ssr_max_roughness: 0.55,
			ssr_blur: 0.25,
			depth_of_field: false,
			dof_focus_mode: DepthOfFieldFocusMode::Aim,
			dof_focus_distance: 5.0,
			dof_f_stop: 2.8,
			dof_max_blur_px: 14.0,
			dof_aperture_blades: 0,
		}
	}
}

/// Side length of one directional shadow map, not of the full cascade atlas.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ShadowMapResolution {
	/// 1024 texels per side.
	#[default]
	K1,
	/// 2048 texels per side.
	K2,
	/// 4096 texels per side.
	K4,
}

impl ShadowMapResolution {
	pub(crate) fn tile_size(self) -> u32 {
		match self {
			Self::K1 => 1024,
			Self::K2 => 2048,
			Self::K4 => 4096,
		}
	}
}

/// Live settings for the model viewer's lighting and environment dome.
///
/// The environment kind selects the punctual rig: `Studio` drives the
/// camera-relative key/fill/rim intensities in `env.studio`, `Physical`
/// attaches the analytic sun as a world-anchored directional light, and
/// `Image` is pure IBL (the camera headlight still feeds the ground-shadow
/// projection).
#[derive(Clone)]
pub struct StudioLighting {
	pub shadows: bool,
	/// Depth resolution of each cascade, or of the single orthographic map.
	pub shadow_map_resolution: ShadowMapResolution,
	/// Allow shadow mapping and ground shadows in Shaded/Textured preview modes.
	pub shadows_in_preview: bool,
	/// Explicit override for full scene lighting (the environment kind's
	/// punctual rig + dome/IBL) vs the default camera headlight; `None`
	/// follows the display mode default.
	pub use_all_lights: Option<bool>,
	/// Extract visible emissive surfaces into area-weighted proxy point lights
	/// when full scene lighting (`use_all_lights`) is active.
	pub emissive_lights: bool,
	pub ground_shadow_softness: f32,
	pub ground_shadows: bool,
	/// Environment dome: source kind (Physical/Studio/Image), intensity,
	/// rotation, blur, and background display.
	pub env: super::super::EnvironmentLight,
	/// Loaded EXR dome and its median luminance — the normalization anchor
	/// `EnvironmentLight::luminance_scale` divides out so `intensity` reads
	/// as absolute luminance in cd/m².
	pub(crate) image_dome: Option<(Rc<NativeRgbaImage>, f32, Rc<super::gi::GiDomeMap>)>,
	/// Bake inputs and the image they produced.
	pub(crate) baked_dome: Option<(super::super::EnvironmentLight, Rc<NativeRgbaImage>)>,
	/// Controls saved when switching away from each environment.
	pub(crate) saved_environment_controls: [Option<EnvironmentControls>; 3],
}

#[derive(Clone, Copy)]
pub(crate) struct EnvironmentControls {
	pub(crate) intensity: f32,
	pub(crate) rotation_degrees: f32,
	pub(crate) blur: f32,
	pub(crate) show_dome: bool,
	pub(crate) shadows: bool,
	pub(crate) ground_shadows: bool,
	pub(crate) ground_shadow_softness: f32,
	pub(crate) emissive_lights: bool,
}

impl StudioLighting {
	#[cfg(feature = "viewer")]
	pub(crate) fn for_model_viewport() -> Self {
		let mut lighting = Self {
			shadows_in_preview: true,
			emissive_lights: true,
			..Self::default()
		};
		let controls = lighting.environment_controls();
		lighting.saved_environment_controls = [
			super::super::EnvironmentLightType::Physical,
			super::super::EnvironmentLightType::Studio,
			super::super::EnvironmentLightType::Image,
		]
		.map(|kind| {
			Some(EnvironmentControls {
				intensity: kind.default_intensity(),
				..controls
			})
		});
		lighting
	}

	/// Select the source and restore its last dome and light controls.
	/// A source visited for the first time uses the control defaults.
	pub fn set_environment_kind(&mut self, kind: super::super::EnvironmentLightType) {
		if self.env.kind == kind {
			return;
		}
		let slot = |kind| match kind {
			super::super::EnvironmentLightType::Physical => 0,
			super::super::EnvironmentLightType::Studio => 1,
			super::super::EnvironmentLightType::Image => 2,
		};
		self.saved_environment_controls[slot(self.env.kind)] = Some(self.environment_controls());
		let controls =
			self.saved_environment_controls[slot(kind)].unwrap_or_else(|| EnvironmentControls {
				intensity: kind.default_intensity(),
				..Self::default().environment_controls()
			});
		self.env.kind = kind;
		self.env.intensity = controls.intensity;
		self.env.rotation_degrees = controls.rotation_degrees;
		self.env.blur = controls.blur;
		self.env.show_dome = controls.show_dome;
		self.shadows = controls.shadows;
		self.ground_shadows = controls.ground_shadows;
		self.ground_shadow_softness = controls.ground_shadow_softness;
		self.emissive_lights = controls.emissive_lights;
	}

	pub(crate) fn environment_controls(&self) -> EnvironmentControls {
		EnvironmentControls {
			intensity: self.env.intensity,
			rotation_degrees: self.env.rotation_degrees,
			blur: self.env.blur,
			show_dome: self.env.show_dome,
			shadows: self.shadows,
			ground_shadows: self.ground_shadows,
			ground_shadow_softness: self.ground_shadow_softness,
			emissive_lights: self.emissive_lights,
		}
	}

	pub(crate) fn environment_image(&self) -> Option<&Rc<NativeRgbaImage>> {
		match self.env.kind {
			super::super::EnvironmentLightType::Image => {
				self.image_dome.as_ref().map(|(image, _, _)| image)
			}
			kind => self
				.baked_dome
				.as_ref()
				.filter(|(source, _)| source.kind == kind)
				.map(|(_, image)| image),
		}
	}

	pub(crate) fn shows_dome(&self) -> bool {
		self.env.show_dome
	}
}

impl Default for StudioLighting {
	fn default() -> Self {
		Self {
			shadows: true,
			shadow_map_resolution: ShadowMapResolution::default(),
			shadows_in_preview: false,
			use_all_lights: None,
			emissive_lights: false,
			ground_shadow_softness: 2.5,
			ground_shadows: true,
			env: super::super::EnvironmentLight::new(),
			image_dome: None,
			baked_dome: None,
			saved_environment_controls: [None; 3],
		}
	}
}

impl ScenePostConfig {
	pub(crate) fn validate(&self) -> Result<()> {
		if !self.exposure.is_finite() {
			return Err(Error::invalid_argument(
				"scene-post exposure must be finite",
			));
		}
		for (name, value, min, max) in [
			(
				"tone_mapping_strength",
				self.tone_mapping_strength,
				0.0,
				1.0,
			),
			("vignette", self.vignette, 0.0, 1.0),
			("chromatic_aberration", self.chromatic_aberration, 0.0, 1.0),
			(
				"ambient_occlusion_strength",
				self.ambient_occlusion_strength,
				0.0,
				2.0,
			),
			(
				"ambient_occlusion_radius",
				self.ambient_occlusion_radius,
				0.25,
				4.0,
			),
			(
				"ambient_occlusion_softness",
				self.ambient_occlusion_softness,
				0.0,
				4.0,
			),
			("bloom", self.bloom, 0.0, 2.0),
			("bloom_threshold", self.bloom_threshold, 0.0, 16.0),
			("indirect_strength", self.indirect_strength, 0.0, 5.0),
			("indirect_radius", self.indirect_radius, 0.25, 4.0),
			("world_gi_strength", self.world_gi_strength, 0.0, 5.0),
			(
				"world_gi_diffuse_boost",
				self.world_gi_diffuse_boost,
				0.5,
				4.0,
			),
			(
				"world_gi_sky_occlusion",
				self.world_gi_sky_occlusion,
				0.0,
				1.0,
			),
			("world_gi_quality", self.world_gi_quality, 0.5, 2.0),
			("ssr_strength", self.ssr_strength, 0.0, 2.0),
			("ssr_max_roughness", self.ssr_max_roughness, 0.05, 1.0),
			("ssr_blur", self.ssr_blur, 0.0, 2.0),
			("dof_f_stop", self.dof_f_stop, 0.7, 64.0),
			("dof_max_blur_px", self.dof_max_blur_px, 0.0, 48.0),
		] {
			if !(min..=max).contains(&value) {
				return Err(Error::invalid_argument(format!(
					"scene-post {name} must be in {min}..={max}"
				)));
			}
		}
		if !(1..=4).contains(&self.world_gi_bounces) {
			return Err(Error::invalid_argument(
				"scene-post world_gi_bounces must be in 1..=4",
			));
		}
		if !self.dof_focus_distance.is_finite() || self.dof_focus_distance <= 0.0 {
			return Err(Error::invalid_argument(
				"scene-post dof_focus_distance must be finite and positive",
			));
		}
		if !(self.dof_aperture_blades == 0 || (3..=12).contains(&self.dof_aperture_blades)) {
			return Err(Error::invalid_argument(
				"scene-post dof_aperture_blades must be 0 or in 3..=12",
			));
		}
		if !(self.msaa_samples == 1 || (self.msaa_samples.is_power_of_two() && self.msaa_samples <= 64))
		{
			return Err(Error::invalid_argument(
				"scene-post msaa_samples must be 1 or a power of two up to 64",
			));
		}
		Ok(())
	}
}
