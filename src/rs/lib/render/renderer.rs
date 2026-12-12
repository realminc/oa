//! Headless render-to-texture session with an explicit bounded target ring.
//!
//! Frame sources include:
//! - `begin_frame(texture)` — deep-copies a packed Texture (always available).
//! - `begin_frame_mesh(mesh, camera)` — vertex-color lit draw call.
//! - `begin_frame_flat_color(mesh, camera, material)` — solid-color draw call.
//! - `begin_frame_unlit(mesh, camera, material)` — textured unlit draw call.
//! - `begin_frame_scene(scene, camera)` — material-dispatched scene draw
//!   (Surface PBR; requires graphics path and non-empty scene).
//! - `begin_frame_glb(scene, camera)` — static GLB base-color inspection.
//!
//! `submit_frame` returns a [`RenderFrame`] carrying the color `Texture` and
//! exact producer `Event` for every path.
//!
//! Donor: `oa::Renderer` (`oacpp/source/cpp/include/oa/render/renderer.h`).

use smallvec::SmallVec;
use std::{
	cell::{OnceCell, RefCell},
	collections::HashMap,
	rc::{Rc, Weak},
};

use crate::{
	Color, Error, Event, Result, Runtime,
	render::material::{FlatColorMaterial, SurfaceMaterial, TextureHandle, UnlitMaterial},
	runtime::{
		GraphicsPipeline, MaterialMipFilter, MeshBuffer, NativeRgbaImage, RenderTarget, SceneDrawCmd,
		SceneGridDraw, ScenePostDraw, SceneShadowDraw, SurfaceDescriptorArena,
		SurfaceDescriptorLayouts, UnlitDescriptorArena, UnlitDescriptorLayouts,
	},
};

use super::{
	Camera, GlbDisplayMode, GlbScene, MeshData, Scene, SceneDrawPacket, Texture, blit,
	compute_bounds,
	glb::GlbMeshShading,
	scene::compile_packets,
	texture::{RenderTargetLease, texture_from_render_target, texture_from_rgba8_on},
};

// ── Configuration ─────────────────────────────────────────────────────────────

/// Configuration for one headless [`Renderer`] target ring.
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

// ── Public types ──────────────────────────────────────────────────────────────

/// Runtime-borrowing headless render-to-texture session.
///
/// Admits multiple frame sources through the same slot-ring lifecycle.
/// `submit_frame` returns a [`RenderFrame`] carrying the color `Texture` and
/// exact producer `Event`.
pub struct Renderer<'runtime> {
	runtime: &'runtime Runtime,
	config: RendererConfig,
	state: Rc<RefCell<RendererState>>,
}

/// Generation-safe lease for one submitted headless target.
#[must_use]
pub struct RenderFrame {
	slot: usize,
	generation: u64,
	texture: Texture,
	producer: Event,
	/// True when the slot has a graphics render target (not a buffer blit).
	is_graphics: bool,
	state: Weak<RefCell<RendererState>>,
	released: bool,
}

// ── Internal state ────────────────────────────────────────────────────────────

pub(super) struct RendererState {
	/// Vertex-color lit pipeline (original mesh path).
	pipeline: Option<GraphicsPipeline>,
	/// Flat-color material pipeline.
	flat_color_pipeline: Option<GraphicsPipeline>,
	/// Unlit textured material pipeline.
	unlit_pipeline: Option<GraphicsPipeline>,
	/// One sampled-image descriptor set per target-ring slot.
	unlit_descriptors: Option<UnlitDescriptorArena>,
	/// Owned descriptor set layouts for the unlit pipeline (set 1).
	/// Must be declared after `unlit_pipeline` so it drops after the pipeline.
	_unlit_layouts: Option<UnlitDescriptorLayouts>,
	/// Surface PBR material pipeline (opaque pass).
	surface_wire_pipeline: Option<GraphicsPipeline>,
	scene_multisample: Option<SceneMultisample>,
	surface_pipeline: Option<GraphicsPipeline>,
	/// Surface alpha-blend pipeline (transparent pass).
	/// Must be declared before `_surface_layouts` so it drops before
	/// the layout — but after `surface_pipeline` so destroy order is
	/// opaque then blend then layouts.
	surface_blend_pipeline: Option<GraphicsPipeline>,
	scene_shadow_pipeline: Option<GraphicsPipeline>,
	/// Procedural canvas-grid pipeline (vertexless fullscreen triangle).
	canvas_grid_pipeline: Option<GraphicsPipeline>,
	/// World-space ground-grid pipeline for scene frames (vertexless quad).
	scene_grid_pipeline: Option<GraphicsPipeline>,
	/// HDR → display resolve pipeline for scene frames.
	scene_post_pipeline: Option<GraphicsPipeline>,
	/// One HDR-sample descriptor set per target-ring slot.
	post_descriptors: Option<UnlitDescriptorArena>,
	/// Owned single-sampler set layout for the post resolve pipeline.
	/// Must be declared after `scene_post_pipeline` so it drops after.
	_post_layouts: Option<UnlitDescriptorLayouts>,
	surface_descriptors: Option<SurfaceDescriptorArena>,
	/// Owned descriptor set layouts for the Surface pipeline (sets 0+1).
	/// Must be declared after `surface_pipeline` so it drops after.
	_surface_layouts: Option<SurfaceDescriptorLayouts>,
	textures: HashMap<TextureHandle, Texture>,
	white_texture: Option<Texture>,
	slots: Vec<Slot>,
	building: Option<Building>,
	closed: bool,
}

impl RendererState {
	fn free_slot_index(&self) -> Result<usize> {
		if self.closed {
			return Err(Error::failed_precondition("render::Renderer is closed"));
		}
		if self.building.is_some() {
			return Err(Error::failed_precondition(
				"render::Renderer already has a frame in progress",
			));
		}
		self
			.slots
			.iter()
			.position(|slot| matches!(slot.state, SlotState::Free))
			.ok_or_else(|| {
				Error::resource_exhausted(
					"render::Renderer target ring has no reusable slot; consume or collect a frame",
				)
			})
	}
}

struct SceneMultisample {
	samples: vk::SampleCountFlags,
	depth_resolve: vk::ResolveModeFlags,
	wire: GraphicsPipeline,
	blend: GraphicsPipeline,
	opaque: GraphicsPipeline,
}

struct Slot {
	generation: u64,
	state: SlotState,
	/// Present when the graphics path is enabled.
	graphics: Option<GraphicsSlot>,
	sampled_images: SmallVec<[Rc<NativeRgbaImage>; 1]>,
	texture_lease: Option<Weak<crate::render::texture::TextureSemantic>>,
}

struct GraphicsSlot {
	target: RenderTarget,
	vertex_buf: MeshBuffer,
	index_buf: MeshBuffer,
	scene_uniform: MeshBuffer,
	/// HDR-sample descriptor set for the scene-post resolve, written once at
	/// slot setup against `target.hdr_view`.
	post_set: vk::DescriptorSet,
	/// One UBO slot per material-descriptor index (`max_materials_per_scene`).
	material_uniforms: Vec<MeshBuffer>,
}

struct Building {
	slot: usize,
	generation: u64,
	source: BuildingSource,
}

/// Per-draw packet carried in `BuildingSource::Surface`.
struct PendingDraw {
	index_start: u32,
	index_count: u32,
	/// 128-byte push block (MVP + model matrix).
	push_data: [u8; 128],
	/// Index into `material_uniforms` / descriptor arena for this draw.
	mat_index: usize,
	/// Serialized material params to upload before submit.
	material_data: Box<[u8; MATERIAL_PARAMS_SIZE]>,
	/// Registered Surface textures for the legacy scene route.
	textures: [Option<TextureHandle>; 3],
	/// GLB-local base color, metallic-roughness, normal, occlusion and emission.
	images: [Option<Rc<NativeRgbaImage>>; 5],
	mip_filters: [MaterialMipFilter; 5],
	/// True when this draw belongs to the transparent/blend pass.
	is_blend: bool,
}

enum BuildingSource {
	Texture(Texture),
	/// Vertex-color lit (original mesh path) — 80-byte push.
	Mesh {
		index_count: u32,
		push_data: [u8; 80],
	},
	/// Flat-color material — 96-byte push; VERT+FRAG stages.
	FlatColor {
		index_count: u32,
		push_data: [u8; 96],
	},
	/// Unlit textured material — 96-byte push; VERT+FRAG stages.
	Unlit {
		index_count: u32,
		push_data: [u8; 96],
		texture: Rc<NativeRgbaImage>,
	},
	/// Surface PBR — per-draw packets sharing one scene UBO, plus the
	/// optional ground-grid push block for the pass between opaque and blend.
	/// `post` is the resolve push block; the resolve pass always runs.
	Surface {
		scene_data: Box<[u8; SCENE_LIGHTS_SIZE]>,
		draws: Vec<PendingDraw>,
		wireframe: bool,
		grid: Option<[u8; 112]>,
		post: [u8; 128],
		multisampled: bool,
		shadow_enabled: bool,
		environment: Option<Rc<NativeRgbaImage>>,
	},
	/// Procedural canvas grid — 100-byte push, vertexless 3-vertex draw.
	CanvasGrid {
		push_data: [u8; 100],
	},
}

enum SlotState {
	Free,
	Building,
	Submitted(Event),
}

impl RendererState {
	pub(super) fn mark_texture_consumed(
		&mut self,
		slot_index: usize,
		generation: u64,
		event: &Event,
	) -> Result<()> {
		let slot = self
			.slots
			.get_mut(slot_index)
			.ok_or_else(|| Error::failed_precondition("render target slot is no longer available"))?;
		if slot.generation != generation {
			return Err(Error::failed_precondition(
				"render target slot belongs to a later frame",
			));
		}
		let SlotState::Submitted(current) = &mut slot.state else {
			return Err(Error::failed_precondition(
				"render target has no submitted producer",
			));
		};
		if !event.follows_or_equals(current) {
			return Err(Error::invalid_argument(
				"render target consumer event precedes its producer or another consumer",
			));
		}
		*current = event.clone();
		Ok(())
	}
}

impl Drop for RendererState {
	fn drop(&mut self) {
		let has_unretired_submission = self.slots.iter().any(|slot| match &slot.state {
			SlotState::Submitted(event) => !matches!(event.is_complete(), Ok(true)),
			SlotState::Free | SlotState::Building => false,
		});
		if !has_unretired_submission {
			return;
		}

		// Renderer Drop is not a completion boundary. If the caller omits `close`,
		// retain every Vulkan object reachable by a pending graphics command rather
		// than destroying live targets, buffers, descriptors, layouts, or pipelines.
		std::mem::forget(std::mem::take(&mut self.slots));
		std::mem::forget(std::mem::take(&mut self.textures));
		std::mem::forget(self.white_texture.take());
		std::mem::forget(self.pipeline.take());
		std::mem::forget(self.flat_color_pipeline.take());
		std::mem::forget(self.unlit_pipeline.take());
		std::mem::forget(self.unlit_descriptors.take());
		std::mem::forget(self._unlit_layouts.take());
		std::mem::forget(self.surface_wire_pipeline.take());
		std::mem::forget(self.scene_multisample.take());
		std::mem::forget(self.surface_pipeline.take());
		std::mem::forget(self.surface_blend_pipeline.take());
		std::mem::forget(self.scene_shadow_pipeline.take());
		std::mem::forget(self.canvas_grid_pipeline.take());
		std::mem::forget(self.scene_grid_pipeline.take());
		std::mem::forget(self.scene_post_pipeline.take());
		std::mem::forget(self.post_descriptors.take());
		std::mem::forget(self._post_layouts.take());
		std::mem::forget(self.surface_descriptors.take());
		std::mem::forget(self._surface_layouts.take());
	}
}

// ── Return-type aliases ───────────────────────────────────────────────────────

/// Resolved draw parameters from [`Renderer::resolve_graphics_source`].
type DrawParams = (
	u32,
	Vec<u8>,
	vk::ShaderStageFlags,
	vk::Pipeline,
	vk::PipelineLayout,
	Vec<vk::DescriptorSet>,
);

// ── Push-constant helpers ─────────────────────────────────────────────────────

const VERTEX_STRIDE: usize = 48;
const SCENE_LIGHTS_SIZE: usize = 496;
const MATERIAL_PARAMS_SIZE: usize = 96;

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
/// `src/slang/render/scene_grid.frag.slang`; colors are packed `0xRRGGBBAA`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneGridConfig {
	/// World-space Y of the grid plane.
	pub plane_y: f32,
	/// Half-extent of the ground quad in world units. `<= 0` derives 8× the
	/// scene's XZ bounding half-extent (minimum extent 4.0).
	pub extent: f32,
	/// Minor-tier line spacing in world units. `<= 0` derives `extent / 24`.
	pub spacing: f32,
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
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScenePostConfig {
	/// Master switch for the artistic stages (tone map, vignette, chroma).
	pub enabled: bool,
	/// Apply Khronos PBR Neutral tone mapping when post is enabled.
	pub tone_mapping: bool,
	/// Pre-tone-map HDR multiplier. `1.0` is neutral.
	pub exposure: f32,
	/// Corner darkening strength in `0..=1`.
	pub vignette: f32,
	/// Radial channel separation as a fraction of the distance from frame center.
	pub chromatic_aberration: f32,
	/// Use hardware MSAA for scene geometry when supported by the device.
	pub anti_aliasing: bool,
	/// Screen-space ambient occlusion strength in `0..=2`.
	pub ambient_occlusion: f32,
	/// Multiplier for the viewport-scaled SSAO sampling radius in `0.25..=4`.
	pub ambient_occlusion_radius: f32,
}

impl Default for ScenePostConfig {
	fn default() -> Self {
		Self {
			enabled: true,
			tone_mapping: true,
			exposure: 1.0,
			vignette: 0.25,
			chromatic_aberration: 0.007,
			anti_aliasing: false,
			ambient_occlusion: 0.0,
			ambient_occlusion_radius: 1.0,
		}
	}
}

/// Live intensities for the model viewer's three-light rig and procedural dome.
#[derive(Clone)]
pub(crate) struct StudioLighting {
	pub(crate) key: f32,
	pub(crate) shadows: bool,
	pub(crate) ground_shadows: bool,
	pub(crate) fill: f32,
	pub(crate) rim: f32,
	pub(crate) dome: f32,
	pub(crate) environment: Option<Rc<NativeRgbaImage>>,
}

impl Default for StudioLighting {
	fn default() -> Self {
		Self {
			key: 2.8,
			shadows: true,
			ground_shadows: true,
			fill: 1.0,
			rim: 1.5,
			dome: 0.35,
			environment: None,
		}
	}
}

#[derive(Default)]
struct ScenePreview<'a> {
	post: Option<&'a ScenePostConfig>,
	studio: StudioLighting,
	composite_over_canvas: bool,
}

impl ScenePostConfig {
	pub(crate) fn validate(&self) -> Result<()> {
		if !self.exposure.is_finite() || self.exposure < 0.0 {
			return Err(Error::invalid_argument(
				"scene-post exposure must be finite and nonnegative",
			));
		}
		for (name, value, min, max) in [
			("vignette", self.vignette, 0.0, 1.0),
			("chromatic_aberration", self.chromatic_aberration, 0.0, 1.0),
			("ambient_occlusion", self.ambient_occlusion, 0.0, 2.0),
			(
				"ambient_occlusion_radius",
				self.ambient_occlusion_radius,
				0.25,
				4.0,
			),
		] {
			if !(min..=max).contains(&value) {
				return Err(Error::invalid_argument(format!(
					"scene-post {name} must be in {min}..={max}"
				)));
			}
		}
		Ok(())
	}
}

/// Build the 80-byte vertex-color-lit push block (MVP + light/ambient).
fn build_vcl_push(vp: &crate::vlm::Mat4, light: [f32; 3], ambient: f32) -> [u8; 80] {
	let mut data = [0u8; 80];
	for (i, row) in vp.m.iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	data[64..68].copy_from_slice(&light[0].to_le_bytes());
	data[68..72].copy_from_slice(&light[1].to_le_bytes());
	data[72..76].copy_from_slice(&light[2].to_le_bytes());
	data[76..80].copy_from_slice(&ambient.to_le_bytes());
	data
}

/// Build the 96-byte flat-color push block (MVP + material_color + opacity + pad).
fn build_flat_color_push(mvp: &crate::vlm::Mat4, mat: &FlatColorMaterial) -> [u8; 96] {
	let mut data = [0u8; 96];
	for (i, row) in mvp.m.iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	// offset 64: material_color (float4)
	for (k, c) in mat.color.to_array().iter().enumerate() {
		data[64 + k * 4..64 + k * 4 + 4].copy_from_slice(&c.to_le_bytes());
	}
	// offset 80: opacity (float) + 12 bytes padding
	data[80..84].copy_from_slice(&mat.opacity.to_le_bytes());
	data
}

/// Build the 96-byte unlit push block (MVP + tint + uv_scale + uv_offset).
fn build_unlit_push(mvp: &crate::vlm::Mat4, mat: &UnlitMaterial) -> [u8; 96] {
	let mut data = [0u8; 96];
	for (i, row) in mvp.m.iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	// offset 64: tint (float4)
	for (k, c) in mat.tint.to_array().iter().enumerate() {
		data[64 + k * 4..64 + k * 4 + 4].copy_from_slice(&c.to_le_bytes());
	}
	// offset 80: uv_scale (float2)
	data[80..84].copy_from_slice(&mat.uv_scale[0].to_le_bytes());
	data[84..88].copy_from_slice(&mat.uv_scale[1].to_le_bytes());
	// offset 88: uv_offset (float2)
	data[88..92].copy_from_slice(&mat.uv_offset[0].to_le_bytes());
	data[92..96].copy_from_slice(&mat.uv_offset[1].to_le_bytes());
	data
}

/// Serialize the scene-post settings and camera reconstruction coefficients.
fn build_post_push(
	preview: &ScenePreview<'_>,
	camera: &Camera,
	premultiplied: bool,
	transparent_clear: bool,
	ground: Option<super::Aabb>,
) -> Result<[u8; 128]> {
	const POST_TONEMAP: u32 = 1;
	const POST_VIGNETTE: u32 = 1 << 1;
	const POST_CHROMA: u32 = 1 << 2;
	let mut data = [0u8; 128];
	const POST_VIGNETTE_BACKGROUND: u32 = 1 << 3;
	const POST_AMBIENT_OCCLUSION: u32 = 1 << 5;
	const POST_PREMULTIPLIED_SCENE: u32 = 1 << 6;
	const POST_CHROMA_COVERAGE: u32 = 1 << 7;
	const POST_GROUND_SHADOW: u32 = 1 << 8;
	let (flags, exposure, vignette, chroma, occlusion, occlusion_radius) = match preview.post {
		Some(config) => {
			config.validate()?;
			let mut flags = 0;
			if config.enabled {
				if config.tone_mapping {
					flags |= POST_TONEMAP;
				}
				if config.vignette > 0.0 {
					flags |= POST_VIGNETTE;
					if preview.composite_over_canvas {
						flags |= POST_VIGNETTE_BACKGROUND;
					}
				}
				if config.chromatic_aberration > 0.0 {
					flags |= POST_CHROMA;
					if transparent_clear {
						flags |= POST_CHROMA_COVERAGE;
					}
				}
				if config.ambient_occlusion > 0.0 {
					flags |= POST_AMBIENT_OCCLUSION;
				}
			}
			(
				flags,
				if config.enabled { config.exposure } else { 1.0 },
				config.vignette,
				config.chromatic_aberration,
				config.ambient_occlusion,
				config.ambient_occlusion_radius,
			)
		}
		None => (0, 1.0, 0.0, 0.0, 0.0, 1.0),
	};
	let mut flags = flags
		| if premultiplied {
			POST_PREMULTIPLIED_SCENE
		} else {
			0
		};
	if let Some(bounds) = ground
		&& let Some(inverse) = camera.get_view_projection_matrix().try_inverse(0.0)
	{
		let center = bounds.center();
		let radius = (bounds.extent().length() * 2.0).max(0.001);
		if radius.is_finite() {
			flags |= POST_GROUND_SHADOW;
			for (out, value) in data[48..112]
				.as_chunks_mut::<4>()
				.0
				.iter_mut()
				.zip(inverse.m.iter().flatten())
			{
				*out = value.to_le_bytes();
			}
			for (out, value) in data[112..].as_chunks_mut::<4>().0.iter_mut().zip([
				bounds.min.y,
				center.x,
				center.z,
				radius,
			]) {
				*out = value.to_le_bytes();
			}
		}
	}
	data[0..4].copy_from_slice(&flags.to_le_bytes());
	data[4..8].copy_from_slice(&exposure.to_le_bytes());
	data[8..12].copy_from_slice(&vignette.to_le_bytes());
	data[12..16].copy_from_slice(&chroma.to_le_bytes());
	let m = camera.get_projection_matrix().m;
	for (out, value) in data[16..48].as_chunks_mut::<4>().0.iter_mut().zip([
		occlusion,
		m[0][0],
		m[1][1],
		m[2][2],
		m[3][2],
		m[2][3],
		m[3][3],
		occlusion_radius,
	]) {
		*out = value.to_le_bytes();
	}
	Ok(data)
}

/// Build the 128-byte surface push block (MVP + model matrix).
fn build_surface_push(mvp: &crate::vlm::Mat4, model: &crate::vlm::Mat4) -> [u8; 128] {
	let mut data = [0u8; 128];
	for (i, row) in mvp.m.iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	for (i, row) in model.m.iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = 64 + (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	data
}

/// Resolve the grid from visible world-space geometry and serialize its
/// 112-byte push block for `scene_grid.vert/frag.slang`.
pub(crate) fn build_scene_grid_push(
	mvp: &crate::vlm::Mat4,
	grid: &SceneGridConfig,
	bounds: super::Aabb,
) -> Result<[u8; 112]> {
	grid.validate()?;
	let (min_x, max_x, min_z, max_z) = (bounds.min.x, bounds.max.x, bounds.min.z, bounds.max.z);
	let center_x = min_x * 0.5 + max_x * 0.5;
	let center_z = min_z * 0.5 + max_z * 0.5;
	let half = (max_x * 0.5 - min_x * 0.5).max(max_z * 0.5 - min_z * 0.5);
	let extent = if grid.extent > 0.0 {
		grid.extent
	} else {
		half.max(0.5) * 8.0
	};
	let spacing = if grid.spacing > 0.0 {
		grid.spacing
	} else {
		extent / 24.0
	};
	if !(center_x.abs() + extent).is_finite()
		|| !(center_z.abs() + extent).is_finite()
		|| spacing <= 0.0
		|| !(spacing * grid.major_every.max(1) as f32).is_finite()
	{
		return Err(Error::invalid_argument(
			"scene-grid bounds or spacing exceed FP32 range",
		));
	}
	let mut data = [0u8; 112];
	for (i, row) in mvp.m.iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	// Lines stay fully opaque to 70% of the half-extent, then fade to the
	// quad edge so the lattice empties instead of clipping hard.
	for (i, value) in [
		spacing,
		grid.major_every.max(1) as f32,
		extent * 0.7,
		extent,
	]
	.iter()
	.enumerate()
	{
		let off = 64 + i * 4;
		data[off..off + 4].copy_from_slice(&value.to_le_bytes());
	}
	data[80..84].copy_from_slice(&center_x.to_le_bytes());
	data[84..88].copy_from_slice(&center_z.to_le_bytes());
	data[88..92].copy_from_slice(&grid.plane_y.to_le_bytes());
	for (i, color) in [
		grid.minor_rgba,
		grid.major_rgba,
		grid.axis_x_rgba,
		grid.axis_z_rgba,
	]
	.iter()
	.enumerate()
	{
		let off = 96 + i * 4;
		data[off..off + 4].copy_from_slice(&color.to_le_bytes());
	}
	Ok(data)
}

fn build_scene_lights(config: &RendererConfig) -> [u8; SCENE_LIGHTS_SIZE] {
	let mut data = [0_u8; SCENE_LIGHTS_SIZE];
	for (index, value) in config.light_direction.iter().enumerate() {
		data[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
	}
	data[12..16].copy_from_slice(&1.0_f32.to_le_bytes());
	for offset in [16, 20, 24] {
		data[offset..offset + 4].copy_from_slice(&1.0_f32.to_le_bytes());
	}
	data[384..388].copy_from_slice(&1_i32.to_le_bytes());
	data[388..392].copy_from_slice(&0_i32.to_le_bytes());
	data[392..396].copy_from_slice(&1.0_f32.to_le_bytes());
	data[396..400].copy_from_slice(&config.ambient.to_le_bytes());
	for offset in [400, 404, 408] {
		data[offset..offset + 4].copy_from_slice(&1.0_f32.to_le_bytes());
	}
	data[412..416].copy_from_slice(&0_i32.to_le_bytes());
	data
}

fn studio_key_direction(camera: &Camera) -> crate::vlm::Vec3 {
	let orientation = camera.transform();
	-orientation.forward() - orientation.right() * 0.65 + orientation.up() * 0.8
}

fn studio_shadow_projection(camera: &Camera, bounds: super::Aabb) -> Option<crate::vlm::Mat4> {
	let direction = studio_key_direction(camera).try_normalized()?;
	let center = bounds.center();
	// Enclose the bounds in a sphere so the projection scale stays constant
	// as the viewport-relative studio rig follows the orbit.
	let radius = (bounds.extent().length() * 0.55).max(0.0001);
	let eye = center + direction * (radius * 2.0);
	if !eye.is_finite() || !(radius * 3.5).is_finite() {
		return None;
	}
	let mut light = Camera::new_orthographic(radius * 2.0, radius * 2.0, radius * 0.5, radius * 3.5);
	light.set_position(eye);
	light
		.transform_mut()
		.look_at(center, camera.transform().up());
	let projection = light.get_view_projection_matrix();
	projection
		.m
		.iter()
		.flatten()
		.all(|value| value.is_finite())
		.then_some(projection)
}

fn build_glb_lights(
	config: &RendererConfig,
	camera: &Camera,
	bounds: super::Aabb,
	mode: GlbDisplayMode,
	lighting: &StudioLighting,
) -> Result<[u8; SCENE_LIGHTS_SIZE]> {
	let mut data = build_scene_lights(config);
	let eye = camera.position();
	let orientation = camera.transform();
	let right = orientation.right();
	let up = orientation.up();
	let front = -orientation.forward();
	let mut write = |offset: usize, values: &[f32]| {
		for (index, value) in values.iter().enumerate() {
			let offset = offset + index * 4;
			data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
		}
	};
	write(416, &[eye.x, eye.y, eye.z]);
	if mode == GlbDisplayMode::Rendered {
		let studio = [
			(
				studio_key_direction(camera),
				lighting.key,
				[1.0, 0.91, 0.80],
			),
			(
				front + right * 0.9 + up * 0.15,
				lighting.fill,
				[0.76, 0.87, 1.0],
			),
			(
				-front + right * 0.3 + up * 0.65,
				lighting.rim,
				[0.90, 0.95, 1.0],
			),
		];
		for (index, (direction, intensity, rgb)) in studio.into_iter().enumerate() {
			let offset = index * 32;
			write(offset, &[direction.x, direction.y, direction.z, intensity]);
			write(offset + 16, &rgb);
		}
		write(396, &[lighting.dome]);
		data[384..388].copy_from_slice(&3_i32.to_le_bytes());
		data[412..416].copy_from_slice(&i32::from(lighting.environment.is_some()).to_le_bytes());
	} else if matches!(mode, GlbDisplayMode::Shaded | GlbDisplayMode::Textured) {
		let distance = ((eye - bounds.center()).dot(front))
			.abs()
			.max(camera.near());
		let key = eye + (up - right) * (distance * 0.36);
		if !key.is_finite() {
			return Err(Error::invalid_argument(
				"GLB camera light position exceeds FP32 range",
			));
		}
		write(256, &[key.x, key.y, key.z, 1.0]);
		data[384..388].copy_from_slice(&0_i32.to_le_bytes());
		data[388..392].copy_from_slice(&1_i32.to_le_bytes());
	}
	Ok(data)
}

fn build_material_params(
	material: &SurfaceMaterial,
	inspection_mode: u32,
	occlusion_strength: f32,
) -> [u8; MATERIAL_PARAMS_SIZE] {
	let mut data = [0_u8; MATERIAL_PARAMS_SIZE];
	let mut write = |offset: usize, value: f32| {
		data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
	};
	for (index, value) in material.base_color.iter().enumerate() {
		write(index * 4, *value);
	}
	write(12, material.metalness);
	write(16, material.roughness);
	write(20, material.normal_scale);
	write(24, material.specular_ior);
	write(28, material.emission_scale);
	for (index, value) in material.specular_tint.iter().enumerate() {
		write(32 + index * 4, *value);
	}
	write(44, material.opacity);
	for (index, value) in material.emission_color.iter().enumerate() {
		write(48 + index * 4, *value);
	}
	write(64, material.uv_scale[0]);
	write(68, material.uv_scale[1]);
	write(72, material.uv_offset[0]);
	write(76, material.uv_offset[1]);
	write(80, occlusion_strength);
	write(84, material.uv_rotation);
	write(92, material.alpha_cutoff);
	data[60..64].copy_from_slice(&inspection_mode.to_le_bytes());
	data[88..92].copy_from_slice(&u32::from(material.unlit).to_le_bytes());
	data
}

fn mesh_vertex_bytes(mesh: &MeshData) -> Vec<u8> {
	let mut out = Vec::with_capacity(mesh.vertices.len() * VERTEX_STRIDE);
	for v in &mesh.vertices {
		out.extend_from_slice(&v.position.x.to_le_bytes());
		out.extend_from_slice(&v.position.y.to_le_bytes());
		out.extend_from_slice(&v.position.z.to_le_bytes());
		out.extend_from_slice(&v.normal.x.to_le_bytes());
		out.extend_from_slice(&v.normal.y.to_le_bytes());
		out.extend_from_slice(&v.normal.z.to_le_bytes());
		out.extend_from_slice(&v.uv.x.to_le_bytes());
		out.extend_from_slice(&v.uv.y.to_le_bytes());
		out.extend_from_slice(&v.color.x.to_le_bytes());
		out.extend_from_slice(&v.color.y.to_le_bytes());
		out.extend_from_slice(&v.color.z.to_le_bytes());
		out.extend_from_slice(&v.color.w.to_le_bytes());
	}
	out
}

/// Packed static scene geometry shared by GLB display modes. The shader uses
/// the vertex color lane for tangents only in the rendered preview.
pub(super) struct PreparedSceneGeometry {
	vertices: Vec<u8>,
	triangles: Vec<u8>,
	wire: OnceCell<Vec<u8>>,
	packets: Vec<SceneDrawPacket>,
	bounds: super::Aabb,
}

impl PreparedSceneGeometry {
	pub(super) fn compile(scene: &Scene, shading: Option<&[GlbMeshShading]>) -> Result<Self> {
		let (mut mesh, packets) =
			compile_packets(scene, shading.is_some(), shading.map(|rows| (rows, true)))?;
		compute_bounds(&mut mesh);
		Ok(Self {
			vertices: mesh_vertex_bytes(&mesh),
			triangles: mesh
				.indices
				.iter()
				.flat_map(|index| index.to_le_bytes())
				.collect(),
			wire: OnceCell::new(),
			packets,
			bounds: mesh.bounds,
		})
	}

	fn indices(&self, wireframe: bool) -> &[u8] {
		if !wireframe {
			return &self.triangles;
		}
		self.wire.get_or_init(|| {
			let mut wire = Vec::with_capacity(self.triangles.len() * 2);
			for triangle in self.triangles.as_chunks::<12>().0 {
				let (a, rest) = triangle.split_at(4);
				let (b, c) = rest.split_at(4);
				for index in [a, b, b, c, c, a] {
					wire.extend_from_slice(index);
				}
			}
			wire
		})
	}
}

// ── impl Renderer ─────────────────────────────────────────────────────────────

impl<'runtime> Renderer<'runtime> {
	pub(crate) fn owns_frame(&self, frame: &RenderFrame) -> bool {
		frame
			.state
			.upgrade()
			.is_some_and(|state| Rc::ptr_eq(&state, &self.state))
			&& frame.texture.runtime().same_as(&self.runtime.handle())
	}

	/// Create a bounded headless target ring borrowing `runtime`.
	///
	/// When `max_vertex_count` / `max_index_count` are non-zero and the Runtime
	/// has a graphics queue, all graphics pipelines are created and per-slot
	/// render targets and mesh buffers are allocated.
	///
	/// # Errors
	///
	/// Returns an error for zero extent, zero or >4 target slots, invalid
	/// light/color config, a missing graphics queue when mesh capacity is
	/// requested, or device allocation failure.
	pub fn new(runtime: &'runtime Runtime, config: RendererConfig) -> Result<Self> {
		validate_config(&config)?;
		let mesh_enabled =
			config.max_vertex_count > 0 && config.max_index_count > 0 && runtime.has_graphics();
		let handle = runtime.handle();

		let (
			pipeline,
			flat_color_pipeline,
			unlit_pipeline,
			unlit_descriptors,
			unlit_layouts,
			surface_pipeline,
			surface_wire_pipeline,
			surface_blend_pipeline,
			scene_shadow_pipeline,
			canvas_grid_pipeline,
			scene_grid_pipeline,
			scene_post_pipeline,
			post_descriptors,
			post_layouts,
			surface_descriptors,
			surface_layouts,
		) = if mesh_enabled {
			let vcl = handle.create_graphics_pipeline()?;
			let fc = handle.create_flat_color_pipeline()?;
			let unlit_layouts = handle.create_unlit_descriptor_layouts(false)?;
			let unlit_descriptors = handle.create_unlit_descriptor_arena(
				unlit_layouts.sampler_layout,
				config.target_slot_count,
				false,
			)?;
			let unlit = handle.create_unlit_pipeline(unlit_layouts.sampler_layout)?;
			let surface_layouts = handle.create_surface_descriptor_layouts()?;
			let surface_descriptors = handle.create_surface_descriptor_arena(
				surface_layouts.scene_layout,
				surface_layouts.material_layout,
				config.target_slot_count,
				config.max_materials_per_scene,
			)?;
			let surface = handle.create_surface_pipeline(
				surface_layouts.scene_layout,
				surface_layouts.material_layout,
			)?;
			// The blend pipeline reuses the opaque pipeline's layout.
			let surface_blend = handle.create_surface_blend_pipeline(surface.layout())?;
			let surface_wire = handle.create_surface_wire_pipeline(surface.layout())?;
			let scene_shadow = handle.create_scene_shadow_pipeline(surface.layout())?;
			let canvas_grid = handle.create_canvas_grid_pipeline()?;
			let scene_grid = handle.create_scene_grid_pipeline()?;
			// The resolve also binds depth for shader texel loads.
			let post_layouts = handle.create_unlit_descriptor_layouts(true)?;
			let post_descriptors = handle.create_unlit_descriptor_arena(
				post_layouts.sampler_layout,
				config.target_slot_count,
				true,
			)?;
			let scene_post = handle
				.create_scene_post_pipeline(post_layouts.sampler_layout, surface_layouts.scene_layout)?;
			(
				Some(vcl),
				Some(fc),
				Some(unlit),
				Some(unlit_descriptors),
				Some(unlit_layouts),
				Some(surface),
				Some(surface_wire),
				Some(surface_blend),
				Some(scene_shadow),
				Some(canvas_grid),
				Some(scene_grid),
				Some(scene_post),
				Some(post_descriptors),
				Some(post_layouts),
				Some(surface_descriptors),
				Some(surface_layouts),
			)
		} else {
			(
				None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
				None,
			)
		};
		let scene_multisample = (|| {
			let Some(layouts) = &surface_layouts else {
				return Ok::<_, Error>(None);
			};
			let Some((samples, depth_resolve)) = handle.scene_multisample(config.width, config.height)
			else {
				return Ok(None);
			};
			let [wire, blend, opaque] = handle.create_multisampled_surface_pipelines(
				layouts.scene_layout,
				layouts.material_layout,
				samples,
			)?;
			Ok(Some(SceneMultisample {
				samples,
				depth_resolve,
				wire,
				blend,
				opaque,
			}))
		})()?;
		let white_texture = mesh_enabled
			.then(|| texture_from_rgba8_on(runtime, &[255, 255, 255, 255], 1, 1))
			.transpose()?;

		let vertex_cap = config.max_vertex_count as usize * VERTEX_STRIDE;
		let index_cap = config.max_index_count as usize * size_of::<u32>();
		let mut slots = Vec::with_capacity(config.target_slot_count as usize);
		for slot_index in 0..config.target_slot_count {
			let graphics = if mesh_enabled {
				let target = handle.allocate_render_target(config.width, config.height)?;
				let vertex_buf =
					handle.allocate_mesh_buffer(vertex_cap, vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT)?;
				let index_buf =
					handle.allocate_mesh_buffer(index_cap, vk::BufferUsageFlagBits::INDEX_BUFFER_BIT)?;
				let scene_uniform = handle.allocate_mesh_buffer(
					SCENE_LIGHTS_SIZE,
					vk::BufferUsageFlagBits::UNIFORM_BUFFER_BIT,
				)?;
				let mut material_uniforms = Vec::with_capacity(config.max_materials_per_scene as usize);
				for _ in 0..config.max_materials_per_scene {
					material_uniforms.push(handle.allocate_mesh_buffer(
						MATERIAL_PARAMS_SIZE,
						vk::BufferUsageFlagBits::UNIFORM_BUFFER_BIT,
					)?);
				}
				let post_set = post_descriptors
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("post descriptor arena unavailable"))?
					.write_scene_post_images(slot_index as usize, target.hdr_view, target.depth_view)?;
				Some(GraphicsSlot {
					target,
					vertex_buf,
					index_buf,
					scene_uniform,
					post_set,
					material_uniforms,
				})
			} else {
				None
			};
			slots.push(Slot {
				generation: 0,
				state: SlotState::Free,
				graphics,
				sampled_images: SmallVec::new(),
				texture_lease: None,
			});
		}
		Ok(Self {
			runtime,
			config,
			state: Rc::new(RefCell::new(RendererState {
				pipeline,
				flat_color_pipeline,
				unlit_pipeline,
				unlit_descriptors,
				_unlit_layouts: unlit_layouts,
				surface_pipeline,
				surface_wire_pipeline,
				scene_multisample,
				surface_blend_pipeline,
				scene_shadow_pipeline,
				canvas_grid_pipeline,
				scene_grid_pipeline,
				scene_post_pipeline,
				post_descriptors,
				_post_layouts: post_layouts,
				surface_descriptors,
				_surface_layouts: surface_layouts,
				textures: HashMap::new(),
				white_texture,
				slots,
				building: None,
				closed: false,
			})),
		})
	}

	/// Return this session's fixed configuration.
	pub fn config(&self) -> &RendererConfig {
		&self.config
	}

	/// Return whether the graphics draw paths are available.
	pub fn has_mesh_path(&self) -> bool {
		self.state.borrow().pipeline.is_some()
	}

	/// Associate a semantic material texture handle with one native Texture.
	///
	/// Replacing an existing handle affects future frames only. Submitted frames
	/// retain the exact native image they referenced until their producer event
	/// completes.
	pub fn register_texture(&self, handle: TextureHandle, texture: &Texture) -> Result<()> {
		if handle.0 == 0 {
			return Err(Error::invalid_argument(
				"render::Renderer texture handles must be non-zero",
			));
		}
		if !texture.runtime().same_as(&self.runtime.handle()) {
			return Err(Error::invalid_argument(
				"render::Renderer registered Texture belongs to a different Runtime",
			));
		}
		if texture.native().is_none() {
			return Err(Error::failed_precondition(
				"render::Renderer sampled textures require native image backing",
			));
		}
		let mut state = self.state.borrow_mut();
		if state.closed {
			return Err(Error::failed_precondition("render::Renderer is closed"));
		}
		state.textures.insert(handle, texture.clone());
		Ok(())
	}

	// ── Frame sources ─────────────────────────────────────────────────────────

	/// Begin one frame from a completed packed source `Texture` (blit path).
	pub fn begin_frame(&self, source: &Texture) -> Result<()> {
		if !source.runtime().same_as(&self.runtime.handle()) {
			return Err(Error::invalid_argument(
				"render::Renderer source Texture belongs to a different Runtime",
			));
		}
		if source.width() != self.config.width as usize
			|| source.height() != self.config.height as usize
		{
			return Err(Error::invalid_argument(format!(
				"render::Renderer source extent {}x{} does not match configured {}x{}",
				source.width(),
				source.height(),
				self.config.width,
				self.config.height,
			)));
		}
		let (slot, generation) = self.acquire_free_slot()?;
		match blit(source) {
			Ok(texture) => {
				self.state.borrow_mut().building = Some(Building {
					slot,
					generation,
					source: BuildingSource::Texture(texture),
				});
				Ok(())
			}
			Err(error) => {
				self.release_slot(slot, generation);
				Err(error)
			}
		}
	}

	/// Begin one frame using the vertex-color-lit pipeline.
	///
	/// Requires `has_mesh_path()`.
	pub fn begin_frame_mesh(&self, mesh: &MeshData, camera: &Camera) -> Result<()> {
		self.require_graphics("mesh")?;
		camera.validate()?;
		self.validate_mesh_capacity(mesh)?;
		let (slot_idx, generation) = self.acquire_free_slot()?;
		let vp = camera.get_view_projection_matrix();
		let push_data = build_vcl_push(&vp, self.config.light_direction, self.config.ambient);
		let index_count = u32::try_from(mesh.indices.len())
			.map_err(|_| Error::out_of_range("mesh index count overflows u32"))?;
		if let Err(e) = self.write_mesh_to_slot(slot_idx, mesh) {
			self.release_slot(slot_idx, generation);
			return Err(e);
		}
		self.state.borrow_mut().building = Some(Building {
			slot: slot_idx,
			generation,
			source: BuildingSource::Mesh {
				index_count,
				push_data,
			},
		});
		Ok(())
	}

	/// Begin one frame using the flat-color material pipeline.
	///
	/// Requires `has_mesh_path()`. `material` parameters are baked into the
	/// push constant block at record time — no GPU buffer is retained.
	pub fn begin_frame_flat_color(
		&self,
		mesh: &MeshData,
		camera: &Camera,
		material: &FlatColorMaterial,
	) -> Result<()> {
		self.require_graphics("flat_color")?;
		material.validate()?;
		camera.validate()?;
		self.validate_mesh_capacity(mesh)?;
		let (slot_idx, generation) = self.acquire_free_slot()?;
		let mvp = camera.get_view_projection_matrix();
		let push_data = build_flat_color_push(&mvp, material);
		let index_count = u32::try_from(mesh.indices.len())
			.map_err(|_| Error::out_of_range("mesh index count overflows u32"))?;
		if let Err(e) = self.write_mesh_to_slot(slot_idx, mesh) {
			self.release_slot(slot_idx, generation);
			return Err(e);
		}
		self.state.borrow_mut().building = Some(Building {
			slot: slot_idx,
			generation,
			source: BuildingSource::FlatColor {
				index_count,
				push_data,
			},
		});
		Ok(())
	}

	/// Begin one frame drawing the procedural canvas grid.
	///
	/// Requires `has_mesh_path()`. The draw is a vertexless fullscreen
	/// triangle; `frame` is baked into the 100-byte fragment push block and
	/// the scissor limits coverage to `frame`'s destination rect.
	pub fn begin_frame_canvas_grid(&self, frame: &CanvasGridFrame) -> Result<()> {
		self.require_graphics("canvas_grid")?;
		frame.validate()?;
		if frame.dst_x < 0
			|| frame.dst_y < 0
			|| frame.dst_x as u64 + u64::from(frame.dst_w) > u64::from(self.config.width)
			|| frame.dst_y as u64 + u64::from(frame.dst_h) > u64::from(self.config.height)
		{
			return Err(Error::out_of_range(
				"canvas-grid destination rect must lie inside the render target",
			));
		}
		let (slot_idx, generation) = self.acquire_free_slot()?;
		self.state.borrow_mut().building = Some(Building {
			slot: slot_idx,
			generation,
			source: BuildingSource::CanvasGrid {
				push_data: frame.pack_push(),
			},
		});
		Ok(())
	}

	/// Begin one frame using the unlit textured material pipeline.
	///
	/// Requires `has_mesh_path()`. Material tint and UV transform are baked
	/// into the push block. `base_color_texture` resolves through
	/// [`Renderer::register_texture`]; `None` uses the renderer's retained white
	/// texture so tint-only unlit materials remain a valid draw path.
	pub fn begin_frame_unlit(
		&self,
		mesh: &MeshData,
		camera: &Camera,
		material: &UnlitMaterial,
	) -> Result<()> {
		self.require_graphics("unlit")?;
		material.validate()?;
		camera.validate()?;
		self.validate_mesh_capacity(mesh)?;
		let texture = {
			let state = self.state.borrow();
			let texture = if let Some(handle) = material.base_color_texture {
				state.textures.get(&handle).ok_or_else(|| {
					Error::invalid_argument(format!(
						"render::Renderer has no Texture registered for handle {}",
						handle.0
					))
				})?
			} else {
				state
					.white_texture
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("unlit default texture unavailable"))?
			};
			texture
				.native()
				.ok_or_else(|| Error::failed_precondition("unlit Texture is not image-backed"))?
		};
		let (slot_idx, generation) = self.acquire_free_slot()?;
		let mvp = camera.get_view_projection_matrix();
		let push_data = build_unlit_push(&mvp, material);
		let index_count = u32::try_from(mesh.indices.len())
			.map_err(|_| Error::out_of_range("mesh index count overflows u32"))?;
		if let Err(e) = self.write_mesh_to_slot(slot_idx, mesh) {
			self.release_slot(slot_idx, generation);
			return Err(e);
		}
		self.state.borrow_mut().building = Some(Building {
			slot: slot_idx,
			generation,
			source: BuildingSource::Unlit {
				index_count,
				push_data,
				texture,
			},
		});
		Ok(())
	}

	/// Begin one frame by compiling and drawing a semantic `Scene`.
	///
	/// Requires `has_mesh_path()`. The scene is validated and compiled into a
	/// merged world-space mesh. Each visible mesh node with geometry produces
	/// one draw call; nodes with different materials bind different material
	/// UBOs and descriptor sets within the same render pass.
	///
	/// Material dispatch:
	/// - `Material::Surface` → Surface PBR pipeline.
	/// - `None` (no assignment) → `SurfaceMaterial::default()`.
	/// - Non-Surface materials and scenes exceeding `max_materials_per_scene`
	///   are rejected.
	///
	/// # Errors
	///
	/// Returns an error when the graphics path is unavailable, the scene fails
	/// validation or produces an empty mesh, the compiled vertex/index count
	/// exceeds configured capacity, more than `max_materials_per_scene`
	/// distinct materials are referenced, any assigned material is not
	/// `Material::Surface`, or buffer write fails.
	pub fn begin_frame_scene(&self, scene: &Scene, camera: &Camera) -> Result<()> {
		self.begin_scene(scene, camera, None, None, ScenePreview::default())
	}

	/// Begin an indexed GLB frame in opaque base-color inspection mode.
	///
	/// Uses the camera and existing color/depth targets. Embedded sRGB texels
	/// are filtered in linear space before the base-color factor and display
	/// transfer. The frame retains the sampled images through exact completion.
	///
	/// # Errors
	///
	/// Returns an error for a different Runtime, unavailable graphics, an
	/// invalid camera, exceeded renderer capacity, or an unavailable target slot.
	pub fn begin_frame_glb(
		&self,
		asset: &GlbScene,
		camera: &Camera,
		grid: Option<&SceneGridConfig>,
	) -> Result<()> {
		self.begin_frame_glb_with_mode(asset, camera, GlbDisplayMode::BaseColor, grid, None)
	}

	/// Begin a static GLB frame using the selected viewport shading.
	///
	/// Wireframe needs two index entries per triangle edge, twice the triangle
	/// index count. The other modes use the mesh's triangle capacity directly.
	///
	/// # Errors
	/// Returns an error for a different Runtime, unavailable graphics, an
	/// invalid camera, exceeded capacity, or an unavailable target slot.
	pub fn begin_frame_glb_with_mode(
		&self,
		asset: &GlbScene,
		camera: &Camera,
		mode: GlbDisplayMode,
		grid: Option<&SceneGridConfig>,
		post: Option<&ScenePostConfig>,
	) -> Result<()> {
		self.begin_glb_scene(
			asset,
			camera,
			mode,
			grid,
			ScenePreview {
				post,
				..Default::default()
			},
		)
	}

	#[cfg(feature = "viewer")]
	pub(crate) fn begin_model_viewport(
		&self,
		asset: &GlbScene,
		camera: &Camera,
		mode: GlbDisplayMode,
		grid: Option<&SceneGridConfig>,
		post: &ScenePostConfig,
		studio: StudioLighting,
	) -> Result<()> {
		let post = ScenePostConfig {
			enabled: post.enabled && mode == GlbDisplayMode::Rendered,
			..*post
		};
		self.begin_glb_scene(
			asset,
			camera,
			mode,
			grid,
			ScenePreview {
				post: Some(&post),
				studio,
				composite_over_canvas: true,
			},
		)
	}

	fn begin_glb_scene(
		&self,
		asset: &GlbScene,
		camera: &Camera,
		mode: GlbDisplayMode,
		grid: Option<&SceneGridConfig>,
		preview: ScenePreview<'_>,
	) -> Result<()> {
		if !asset.runtime.same_as(&self.runtime.handle()) {
			return Err(Error::invalid_argument(
				"GLB scene belongs to a different Runtime",
			));
		}
		self.begin_scene(asset.scene(), camera, Some((asset, mode)), grid, preview)
	}

	fn begin_scene(
		&self,
		scene: &Scene,
		camera: &Camera,
		glb: Option<(&GlbScene, GlbDisplayMode)>,
		grid: Option<&SceneGridConfig>,
		preview: ScenePreview<'_>,
	) -> Result<()> {
		self.require_graphics("scene")?;
		camera.validate()?;
		self.state.borrow().free_slot_index()?;
		let standalone;
		let geometry = if let Some((asset, _)) = glb {
			asset.prepare_geometry()?
		} else {
			standalone = PreparedSceneGeometry::compile(scene, None)?;
			&standalone
		};
		let packets = &geometry.packets;
		let empty = geometry.vertices.is_empty() || geometry.triangles.is_empty();
		if empty && !preview.composite_over_canvas {
			return Err(Error::invalid_argument(
				"render::Renderer begin_frame_scene: compiled scene contains no visible geometry",
			));
		}
		let wireframe = glb.is_some_and(|(_, mode)| mode == GlbDisplayMode::Wireframe);
		let index_multiplier = if wireframe { 2 } else { 1 };
		if !empty {
			self.validate_mesh_counts(
				geometry.vertices.len() / VERTEX_STRIDE,
				geometry.triangles.len() / 4,
			)?;
			if wireframe && geometry.triangles.len() / 4 * 2 > self.config.max_index_count as usize {
				return Err(Error::resource_exhausted(
					"render::Renderer wireframe index count exceeds max_index_count",
				));
			}
		}
		// ── Build material UBO map ─────────────────────────────────────────
		// Map MaterialId (or None) → material UBO slot index (0-based).
		let max_mat = self.config.max_materials_per_scene as usize;
		let mut mat_slot_map: std::collections::HashMap<Option<crate::render::MaterialId>, usize> =
			std::collections::HashMap::new();
		for packet in packets {
			let key = packet.material_id;
			if !mat_slot_map.contains_key(&key) {
				let next = mat_slot_map.len();
				if next >= max_mat {
					return Err(Error::resource_exhausted(
						"render::Renderer scene exceeds max_materials_per_scene; increase \
						 RendererConfig::max_materials_per_scene",
					));
				}
				mat_slot_map.insert(key, next);
			}
		}

		// ── Validate all materials are Surface ────────────────────────────
		let mvp = camera.get_view_projection_matrix();
		let model = crate::vlm::Mat4::identity();
		let push_data = build_surface_push(&mvp, &model);
		let mut scene_data = Box::new(if let Some((_, mode)) = glb {
			build_glb_lights(&self.config, camera, geometry.bounds, mode, &preview.studio)?
		} else {
			build_scene_lights(&self.config)
		});
		let grid = grid
			.map(|config| build_scene_grid_push(&mvp, config, geometry.bounds))
			.transpose()?;

		let mut draws: Vec<PendingDraw> = Vec::with_capacity(packets.len());
		for packet in packets {
			let mat_index = mat_slot_map[&packet.material_id];
			let material = packet
				.material_id
				.and_then(|id| scene.materials.iter().find(|m| m.id == id))
				.map(|entry| &entry.data);
			let surface = match material {
				Some(super::Material::Surface(m)) => {
					m.validate()?;
					m.clone()
				}
				Some(_) => {
					return Err(Error::invalid_argument(
						"render::Renderer scene path requires Surface materials; \
						 FlatColor and Unlit are not supported in begin_frame_scene",
					));
				}
				None if glb.is_some() => SurfaceMaterial {
					base_color: [1.0; 3],
					..SurfaceMaterial::default()
				},
				None => SurfaceMaterial::default(),
			};
			let mut images = [None, None, None, None, None];
			let mut mip_filters = [MaterialMipFilter::Base; 5];
			let mut inspection_mode = 0;
			let mut occlusion_strength = 1.0;
			let textures = match glb {
				Some((asset, mode)) => {
					inspection_mode = mode as u32;
					let material = packet
						.material_id
						.map(|id| asset.materials[id.0 as usize - 1]);
					if let Some(material) = material {
						mip_filters = material.mip_filters;
					}
					if !material.is_some_and(|entry| entry.double_sided) {
						inspection_mode |= 1 << 8;
					}
					if !wireframe {
						inspection_mode |= match surface.alpha_mode {
							super::AlphaMode::Opaque => 0,
							super::AlphaMode::AlphaTest => 1 << 10,
							super::AlphaMode::Blend => 1 << 11,
						};
					}
					if matches!(
						mode,
						GlbDisplayMode::BaseColor | GlbDisplayMode::Textured | GlbDisplayMode::Rendered
					) || (!wireframe && surface.alpha_mode != super::AlphaMode::Opaque)
					{
						images[0] = surface
							.base_color_texture
							.and_then(|handle| asset.sampled_image(handle.0 as usize - 1, true));
					}
					if let Some(material) = material.filter(|_| mode == GlbDisplayMode::Rendered) {
						for (index, image) in material.maps.into_iter().enumerate() {
							images[index + 1] = image.and_then(|id| asset.sampled_image(id, index == 3));
						}
						occlusion_strength = material.occlusion_strength;
						if images[2].is_some() {
							inspection_mode |= 1 << 9;
						}
					}
					// Unlit materials keep their emission map in the lit modes.
					if images[4].is_none()
						&& surface.unlit
						&& matches!(mode, GlbDisplayMode::Shaded | GlbDisplayMode::Textured)
					{
						images[4] = material
							.and_then(|m| m.maps[3])
							.and_then(|id| asset.sampled_image(id, true));
					}
					[None; 3]
				}
				None => [
					surface.base_color_texture,
					surface.orm_texture,
					surface.normal_texture,
				],
			};
			draws.push(PendingDraw {
				index_start: packet.index_start * index_multiplier,
				index_count: packet.index_count * index_multiplier,
				push_data,
				mat_index,
				material_data: Box::new(build_material_params(
					&surface,
					inspection_mode,
					occlusion_strength,
				)),
				textures,
				images,
				mip_filters,
				is_blend: !wireframe && surface.alpha_mode == super::AlphaMode::Blend,
			});
		}

		let glb_blend = glb.is_some() && draws.iter().any(|draw| draw.is_blend);
		let multisampled = preview.post.is_some_and(|config| config.anti_aliasing)
			&& self.state.borrow().scene_multisample.is_some();
		let shadow_projection = if glb.is_some_and(|(_, mode)| mode == GlbDisplayMode::Rendered)
			&& preview.studio.shadows
			&& preview.studio.key > 0.0
			&& draws.iter().any(|draw| !draw.is_blend)
		{
			studio_shadow_projection(camera, geometry.bounds)
		} else {
			None
		};
		if let Some(view_projection) = shadow_projection {
			let push = build_surface_push(&view_projection, &model);
			scene_data[428..432].copy_from_slice(&1_i32.to_le_bytes());
			scene_data[432..496].copy_from_slice(&push[..64]);
		}
		let transparent_clear = self.config.clear_color.to_array() == [0.0; 4];
		let ground = (shadow_projection.is_some()
			&& preview.composite_over_canvas
			&& preview.studio.ground_shadows
			&& transparent_clear
			&& studio_key_direction(camera).y > 0.0
			&& camera.position().y > geometry.bounds.min.y)
			.then_some(geometry.bounds);
		let post = build_post_push(
			&preview,
			camera,
			glb_blend || multisampled,
			transparent_clear,
			ground,
		)?;
		let (slot_idx, generation) = self.acquire_free_slot()?;
		if !empty
			&& let Err(e) =
				self.write_packed_mesh(slot_idx, &geometry.vertices, geometry.indices(wireframe))
		{
			self.release_slot(slot_idx, generation);
			return Err(e);
		}
		self.state.borrow_mut().building = Some(Building {
			slot: slot_idx,
			generation,
			source: BuildingSource::Surface {
				scene_data,
				draws,
				wireframe,
				grid,
				post,
				multisampled,
				shadow_enabled: shadow_projection.is_some(),
				environment: preview
					.studio
					.environment
					.filter(|_| glb.is_some_and(|(_, mode)| mode == GlbDisplayMode::Rendered)),
			},
		});
		Ok(())
	}

	/// Submit the in-progress frame and return its target lease and producer.
	pub fn submit_frame(&self) -> Result<RenderFrame> {
		let building = self
			.state
			.borrow_mut()
			.building
			.take()
			.ok_or_else(|| Error::failed_precondition("render::Renderer has no frame in progress"))?;

		match building.source {
			BuildingSource::Texture(texture) => {
				let producer = match self.runtime.checkpoint() {
					Ok(event) => event,
					Err(error) => {
						self.release_slot(building.slot, building.generation);
						return Err(error);
					}
				};
				let mut state = self.state.borrow_mut();
				let slot = &mut state.slots[building.slot];
				if slot.generation != building.generation || !matches!(slot.state, SlotState::Building) {
					return Err(Error::failed_precondition(
						"render::Renderer frame lease was invalidated",
					));
				}
				slot.state = SlotState::Submitted(producer.clone());
				Ok(RenderFrame {
					slot: building.slot,
					generation: building.generation,
					texture,
					producer,
					is_graphics: false,
					state: Rc::downgrade(&self.state),
					released: false,
				})
			}

			// ── Surface — multi-draw scene path ─────────────────────
			BuildingSource::Surface {
				scene_data,
				draws,
				wireframe,
				grid,
				post,
				multisampled,
				shadow_enabled,
				environment,
			} => {
				let handle = self.runtime.handle();
				let mut sampled_images = SmallVec::new();
				let submitted = (|| {
					let mut state = self.state.borrow_mut();
					let msaa = state.scene_multisample.as_ref().filter(|_| multisampled);
					let surface = msaa
						.map(|pipelines| &pipelines.opaque)
						.or(state.surface_pipeline.as_ref())
						.ok_or_else(|| Error::failed_precondition("surface pipeline unavailable"))?;
					let pl = surface.layout();
					let p = if wireframe {
						msaa
							.map(|pipelines| &pipelines.wire)
							.or(state.surface_wire_pipeline.as_ref())
							.ok_or_else(|| Error::failed_precondition("wireframe pipeline unavailable"))?
							.raw()
					} else {
						surface.raw()
					};
					let blend_p = msaa
						.map(|pipelines| &pipelines.blend)
						.or(state.surface_blend_pipeline.as_ref())
						.ok_or_else(|| Error::failed_precondition("surface blend pipeline unavailable"))?
						.raw();
					let multisample = msaa.map(|msaa| (msaa.samples, msaa.depth_resolve));
					// Write scene UBO and build per-draw SceneDrawCmds.
					let slot_ref = &mut state.slots[building.slot];
					let gfx = slot_ref
						.graphics
						.as_mut()
						.ok_or_else(|| Error::failed_precondition("surface graphics slot missing"))?;
					gfx.scene_uniform.write_and_flush(scene_data.as_ref())?;
					let scene_raw = gfx.scene_uniform.raw();
					let shadow_view = shadow_enabled
						.then(|| gfx.target.ensure_shadow_map())
						.transpose()?;
					// Resolve the white-texture view for sampler fallback.
					let white_view = state
						.white_texture
						.as_ref()
						.and_then(|t| t.native())
						.map(|n| n.view())
						.ok_or_else(|| {
							Error::failed_precondition("surface white fallback texture unavailable")
						})?;
					// Write scene descriptor set.
					let scene_set = state
						.surface_descriptors
						.as_ref()
						.ok_or_else(|| Error::failed_precondition("surface descriptor arena unavailable"))?
						.write_scene_slot(
							building.slot,
							scene_raw,
							SCENE_LIGHTS_SIZE as u64,
							environment
								.as_ref()
								.map_or(white_view, |image| image.view()),
							shadow_view.unwrap_or(white_view),
						)?;
					sampled_images.extend(environment);
					// Per-draw: write material UBO + descriptor set.
					let mut draw_cmds: Vec<SceneDrawCmd> = Vec::with_capacity(draws.len());
					for draw in &draws {
						let mat_uniform = state.slots[building.slot]
							.graphics
							.as_mut()
							.ok_or_else(|| {
								Error::failed_precondition("surface graphics slot missing (material)")
							})?
							.material_uniforms
							.get(draw.mat_index)
							.ok_or_else(|| {
								Error::internal("surface material UBO index exceeds allocated count")
							})?;
						mat_uniform.write_and_flush(draw.material_data.as_ref())?;
						let mat_raw = mat_uniform.raw();
						let mut retain_view = |image: Option<Rc<NativeRgbaImage>>| {
							image.map(|image| {
								let view = image.view();
								sampled_images.push(image);
								view
							})
						};
						let registered = |handle: Option<TextureHandle>| {
							handle
								.and_then(|h| state.textures.get(&h))
								.and_then(Texture::native)
						};
						let views = std::array::from_fn(|index| {
							let view = retain_view(draw.images[index].clone().or_else(|| {
								draw
									.textures
									.get(index)
									.copied()
									.flatten()
									.and_then(|id| registered(Some(id)))
							}));
							(view, draw.mip_filters[index])
						});
						let mat_set = state
							.surface_descriptors
							.as_ref()
							.unwrap()
							.write_material_slot(
								building.slot,
								draw.mat_index,
								mat_raw,
								MATERIAL_PARAMS_SIZE as u64,
								views,
								white_view,
							)?;
						draw_cmds.push(SceneDrawCmd {
							index_start: draw.index_start,
							index_count: draw.index_count,
							push_data: draw.push_data.to_vec(),
							material_set: mat_set,
							is_blend: draw.is_blend,
						});
					}
					// Depth-sort blend draws back-to-front by index_start (proxy for
					// submission order; a full depth sort requires world-space centroids
					// which are not available here without transform data).
					// Opaque draws come first in the slice; blend draws follow in reverse
					// index order (back = higher index_start).
					draw_cmds.sort_by(|a, b| match (a.is_blend, b.is_blend) {
						(false, true) => std::cmp::Ordering::Less,
						(true, false) => std::cmp::Ordering::Greater,
						(true, true) => b.index_start.cmp(&a.index_start),
						(false, false) => std::cmp::Ordering::Equal,
					});
					let grid_draw = match grid {
						Some(push_data) => {
							let p = state
								.scene_grid_pipeline
								.as_ref()
								.ok_or_else(|| Error::failed_precondition("scene-grid pipeline unavailable"))?;
							Some(SceneGridDraw {
								pipeline: p.raw(),
								pipeline_layout: p.layout(),
								push_data,
							})
						}
						None => None,
					};
					// Record and submit.
					let post_pipeline = state
						.scene_post_pipeline
						.as_ref()
						.ok_or_else(|| Error::failed_precondition("scene-post pipeline unavailable"))?;
					let shadow = shadow_enabled
						.then(|| {
							// Packed scene draws share an identity model matrix.
							let mut push_data = draws[0].push_data;
							push_data[..64].copy_from_slice(&scene_data[432..496]);
							let pipeline = state
								.scene_shadow_pipeline
								.as_ref()
								.ok_or_else(|| Error::failed_precondition("scene shadow pipeline unavailable"))?;
							Ok::<_, Error>(SceneShadowDraw {
								pipeline: pipeline.raw(),
								push_data,
							})
						})
						.transpose()?;
					let post_draw = ScenePostDraw {
						shadow,
						multisample,
						pipeline: post_pipeline.raw(),
						pipeline_layout: post_pipeline.layout(),
						descriptor_set: state.slots[building.slot]
							.graphics
							.as_ref()
							.expect("graphics slot populated")
							.post_set,
						push_data: post.to_vec(),
					};
					let slot_mut = &mut state.slots[building.slot];
					let gfx_mut = slot_mut.graphics.as_mut().expect("graphics slot populated");
					handle.record_and_submit_scene_frame(
						&mut gfx_mut.target,
						&gfx_mut.vertex_buf,
						&gfx_mut.index_buf,
						self.config.clear_color.to_array(),
						vk::ShaderStageFlagBits::VERTEX_BIT,
						p,
						blend_p,
						pl,
						scene_set,
						&draw_cmds,
						grid_draw.as_ref(),
						&post_draw,
					)
				})();
				let producer = match submitted {
					Ok(event) => event,
					Err(error) => {
						self.release_slot(building.slot, building.generation);
						return Err(error);
					}
				};
				let texture = {
					let state = self.state.borrow();
					let gfx = state.slots[building.slot]
						.graphics
						.as_ref()
						.expect("graphics slot populated");
					texture_from_render_target(
						handle,
						self.state.clone(),
						RenderTargetLease {
							slot: building.slot,
							generation: building.generation,
						},
						gfx.target.color_image,
						gfx.target.color_view,
						gfx.target.width,
						gfx.target.height,
					)
				};
				{
					let mut state = self.state.borrow_mut();
					state.slots[building.slot].state = SlotState::Submitted(producer.clone());
					state.slots[building.slot].sampled_images = sampled_images;
					state.slots[building.slot].texture_lease = Some(texture.lease_weak());
				}
				Ok(RenderFrame {
					slot: building.slot,
					generation: building.generation,
					texture,
					producer,
					is_graphics: true,
					state: Rc::downgrade(&self.state),
					released: false,
				})
			}

			// ── Single-draw graphics sources ──────────────────────────────────
			source => {
				let (index_count, push_bytes, push_stages, pipeline_vk, pipeline_layout, descriptor_sets) =
					{
						let state = self.state.borrow();
						self.resolve_graphics_source(&state, building.slot, &source)
					}?;
				let vertexless = matches!(source, BuildingSource::CanvasGrid { .. });
				let sampled_image = match &source {
					BuildingSource::Unlit { texture, .. } => Some(texture.clone()),
					_ => None,
				};
				let handle = self.runtime.handle();
				let producer = {
					let mut state = self.state.borrow_mut();
					let slot = &mut state.slots[building.slot];
					let gfx = slot.graphics.as_mut().expect("graphics slot populated");
					let result = if vertexless {
						handle.record_and_submit_vertexless_frame(
							&mut gfx.target,
							index_count,
							self.config.clear_color.to_array(),
							&push_bytes,
							push_stages,
							pipeline_vk,
							pipeline_layout,
							&descriptor_sets,
						)
					} else {
						handle.record_and_submit_mesh_frame(
							&mut gfx.target,
							&gfx.vertex_buf,
							&gfx.index_buf,
							index_count,
							self.config.clear_color.to_array(),
							&push_bytes,
							push_stages,
							pipeline_vk,
							pipeline_layout,
							&descriptor_sets,
						)
					};
					match result {
						Ok(event) => event,
						Err(e) => {
							slot.state = SlotState::Free;
							slot.sampled_images.clear();
							return Err(e);
						}
					}
				};
				let texture = {
					let state = self.state.borrow();
					let gfx = state.slots[building.slot]
						.graphics
						.as_ref()
						.expect("graphics slot populated");
					texture_from_render_target(
						handle,
						self.state.clone(),
						RenderTargetLease {
							slot: building.slot,
							generation: building.generation,
						},
						gfx.target.color_image,
						gfx.target.color_view,
						gfx.target.width,
						gfx.target.height,
					)
				};
				{
					let mut state = self.state.borrow_mut();
					state.slots[building.slot].state = SlotState::Submitted(producer.clone());
					state.slots[building.slot]
						.sampled_images
						.extend(sampled_image);
					state.slots[building.slot].texture_lease = Some(texture.lease_weak());
				}
				Ok(RenderFrame {
					slot: building.slot,
					generation: building.generation,
					texture,
					producer,
					is_graphics: true,
					state: Rc::downgrade(&self.state),
					released: false,
				})
			}
		}
	}

	/// Cancel the in-progress frame without submitting or waiting.
	pub fn cancel_frame(&self) -> Result<()> {
		let building = self
			.state
			.borrow_mut()
			.building
			.take()
			.ok_or_else(|| Error::failed_precondition("render::Renderer has no frame in progress"))?;
		self.release_slot(building.slot, building.generation);
		Ok(())
	}

	/// Recycle submitted slots whose exact producer event has completed.
	pub fn collect(&self) -> Result<usize> {
		let mut state = self.state.borrow_mut();
		let mut released = 0;
		for slot in &mut state.slots {
			if let SlotState::Submitted(event) = &slot.state
				&& event.is_complete()?
				&& slot
					.texture_lease
					.as_ref()
					.is_none_or(|lease| lease.strong_count() == 0)
			{
				slot.state = SlotState::Free;
				slot.sampled_images.clear();
				slot.texture_lease = None;
				released += 1;
			}
		}
		Ok(released)
	}

	#[cfg(feature = "viewer")]
	pub(crate) fn has_free_target(&self) -> bool {
		self
			.state
			.borrow()
			.slots
			.iter()
			.any(|slot| matches!(slot.state, SlotState::Free))
	}

	/// Wait for outstanding submitted frames and permanently close the session.
	pub fn close(&self) -> Result<()> {
		let events = {
			let mut state = self.state.borrow_mut();
			if state.closed {
				return Ok(());
			}
			if state.building.is_some() {
				return Err(Error::failed_precondition(
					"render::Renderer cannot close with a frame in progress; submit or cancel it",
				));
			}
			state.closed = true;
			state
				.slots
				.iter()
				.filter_map(|slot| match &slot.state {
					SlotState::Submitted(event) => Some(event.clone()),
					_ => None,
				})
				.collect::<Vec<_>>()
		};
		for event in events {
			event.wait()?;
		}
		self.collect()?;
		Ok(())
	}

	// ── Private helpers ───────────────────────────────────────────────────────

	fn require_graphics(&self, path: &str) -> Result<()> {
		if self.state.borrow().pipeline.is_none() {
			Err(Error::failed_precondition(format!(
				"render::Renderer {path} path requires a graphics-capable Runtime and non-zero \
				 max_vertex_count/max_index_count in RendererConfig",
			)))
		} else {
			Ok(())
		}
	}

	fn validate_mesh_capacity(&self, mesh: &MeshData) -> Result<()> {
		if mesh.vertices.is_empty() || mesh.indices.is_empty() || !mesh.indices.len().is_multiple_of(3)
		{
			return Err(Error::invalid_argument(
				"render::Renderer requires a non-empty indexed triangle-list mesh",
			));
		}
		self.validate_mesh_counts(mesh.vertices.len(), mesh.indices.len())
	}

	fn validate_mesh_counts(&self, vertices: usize, indices: usize) -> Result<()> {
		if vertices > self.config.max_vertex_count as usize {
			return Err(Error::resource_exhausted(
				"render::Renderer mesh vertex count exceeds max_vertex_count",
			));
		}
		if indices > self.config.max_index_count as usize {
			return Err(Error::resource_exhausted(
				"render::Renderer mesh index count exceeds max_index_count",
			));
		}
		Ok(())
	}

	fn write_mesh_to_slot(&self, slot_idx: usize, mesh: &MeshData) -> Result<()> {
		let vbytes = mesh_vertex_bytes(mesh);
		let ibytes: Vec<u8> = mesh.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
		self.write_packed_mesh(slot_idx, &vbytes, &ibytes)
	}

	fn write_packed_mesh(&self, slot_idx: usize, vertices: &[u8], indices: &[u8]) -> Result<()> {
		let state = self.state.borrow();
		let gfx = state.slots[slot_idx]
			.graphics
			.as_ref()
			.expect("mesh slot has graphics");
		gfx
			.vertex_buf
			.write_and_flush(vertices)
			.and_then(|()| gfx.index_buf.write_and_flush(indices))
	}

	/// Resolve a graphics `BuildingSource` to the raw Vulkan handles and push
	/// bytes needed by `record_and_submit_mesh_frame`.
	///
	/// Returns owned push bytes so the `RendererState` borrow can be released
	/// before the bytes are passed to `record_and_submit_mesh_frame`.
	fn resolve_graphics_source(
		&self,
		state: &RendererState,
		slot: usize,
		source: &BuildingSource,
	) -> Result<DrawParams> {
		match source {
			BuildingSource::Mesh {
				index_count,
				push_data,
			} => {
				let p = state.pipeline.as_ref().expect("vcl pipeline live");
				Ok((
					*index_count,
					push_data.to_vec(),
					vk::ShaderStageFlagBits::VERTEX_BIT,
					p.raw(),
					p.layout(),
					Vec::new(),
				))
			}
			BuildingSource::FlatColor {
				index_count,
				push_data,
			} => {
				let p = state
					.flat_color_pipeline
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("flat-color pipeline unavailable"))?;
				Ok((
					*index_count,
					push_data.to_vec(),
					vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
					p.raw(),
					p.layout(),
					Vec::new(),
				))
			}
			BuildingSource::Unlit {
				index_count,
				push_data,
				texture,
			} => {
				let p = state
					.unlit_pipeline
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("unlit pipeline unavailable"))?;
				let descriptors = state
					.unlit_descriptors
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("unlit descriptor arena unavailable"))?;
				let set = descriptors.write_sampled_image(slot, texture.view())?;
				Ok((
					*index_count,
					push_data.to_vec(),
					vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
					p.raw(),
					p.layout(),
					vec![set],
				))
			}
			BuildingSource::CanvasGrid { push_data } => {
				let p = state
					.canvas_grid_pipeline
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("canvas-grid pipeline unavailable"))?;
				Ok((
					3,
					push_data.to_vec(),
					vk::ShaderStageFlagBits::FRAGMENT_BIT,
					p.raw(),
					p.layout(),
					Vec::new(),
				))
			}
			BuildingSource::Surface { .. } => {
				unreachable!("Surface source handled in the Surface match arm")
			}
			BuildingSource::Texture(_) => {
				unreachable!("Texture source handled before resolve_graphics_source")
			}
		}
	}

	fn acquire_free_slot(&self) -> Result<(usize, u64)> {
		let mut state = self.state.borrow_mut();
		let idx = state.free_slot_index()?;
		let entry = &mut state.slots[idx];
		entry.generation = entry.generation.checked_add(1).ok_or_else(|| {
			Error::resource_exhausted("render::Renderer target generation space is exhausted")
		})?;
		entry.sampled_images.clear();
		entry.texture_lease = None;
		entry.state = SlotState::Building;
		Ok((idx, entry.generation))
	}

	fn release_slot(&self, slot: usize, generation: u64) {
		let mut state = self.state.borrow_mut();
		if let Some(entry) = state.slots.get_mut(slot)
			&& entry.generation == generation
		{
			entry.state = SlotState::Free;
			entry.sampled_images.clear();
			entry.texture_lease = None;
		}
	}
}

// ── impl RenderFrame ──────────────────────────────────────────────────────────

impl RenderFrame {
	/// Borrow the color target texture for this frame.
	pub const fn color(&self) -> &Texture {
		&self.texture
	}

	/// Return the exact producer completion event for this target.
	pub const fn producer(&self) -> &Event {
		&self.producer
	}

	/// Return the target width in pixels.
	pub fn width(&self) -> usize {
		self.texture.width()
	}

	/// Return the target height in pixels.
	pub fn height(&self) -> usize {
		self.texture.height()
	}

	/// Explicitly wait and read back RGBA8 pixels, releasing the ring slot.
	pub fn consume_readback(mut self) -> Result<Vec<u8>> {
		let result = if self.is_graphics {
			self.producer.wait()?;
			if let Some(state) = self.state.upgrade() {
				let state = state.borrow();
				state.slots[self.slot]
					.graphics
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("render::RenderFrame graphics slot missing"))?
					.target
					.read_color_rgba8()
			} else {
				Err(Error::failed_precondition(
					"render::RenderFrame renderer has been dropped",
				))
			}
		} else {
			self.producer.wait()?;
			self.texture.read_rgba8()
		};
		if result.is_ok() {
			self.release_completed();
		} else {
			self.do_release();
		}
		self.released = true;
		result
	}

	/// Explicitly abandon this target without waiting.
	pub fn abandon(mut self) {
		self.do_release();
		self.released = true;
	}

	fn do_release(&self) {
		if let Some(state) = self.state.upgrade() {
			let mut state = state.borrow_mut();
			if let Some(slot) = state.slots.get_mut(self.slot)
				&& slot.generation == self.generation
				&& !matches!(&slot.state, SlotState::Submitted(event) if event.follows_or_equals(&self.producer))
			{
				slot.state = SlotState::Submitted(self.producer.clone());
			}
		}
	}

	fn release_completed(&self) {
		if let Some(state) = self.state.upgrade() {
			let mut state = state.borrow_mut();
			// The strong-count gate only applies to render-target frames: their
			// `texture` is a slot alias, so an extra clone means a live external
			// retainer must keep the slot. Texture-source frames carry the
			// caller's own buffer-backed texture — the caller's binding is not
			// a slot retainer and always keeps the count above one.
			if let Some(slot) = state.slots.get_mut(self.slot)
				&& slot.generation == self.generation
				&& (!self.is_graphics || self.texture.lease_strong_count() == 1)
				&& matches!(&slot.state, SlotState::Submitted(event) if matches!(event.is_complete(), Ok(true)))
			{
				slot.state = SlotState::Free;
				slot.sampled_images.clear();
				slot.texture_lease = None;
			}
		}
	}
}

impl Drop for RenderFrame {
	fn drop(&mut self) {
		if !self.released {
			self.do_release();
		}
	}
}

// ── Config validation ─────────────────────────────────────────────────────────

fn validate_config(config: &RendererConfig) -> Result<()> {
	if config.width == 0
		|| config.height == 0
		|| config.target_slot_count == 0
		|| config.target_slot_count > 4
	{
		return Err(Error::invalid_argument(
			"render::RendererConfig requires non-zero extent and 1–4 target slots",
		));
	}
	if !config
		.clear_color
		.to_array()
		.iter()
		.all(|v| v.is_finite() && (0.0..=1.0).contains(v))
	{
		return Err(Error::invalid_argument(
			"render::RendererConfig clear_color must be finite values in [0, 1]",
		));
	}
	if !config.light_direction.iter().all(|v| v.is_finite())
		|| !config.ambient.is_finite()
		|| !(0.0..=1.0).contains(&config.ambient)
	{
		return Err(Error::invalid_argument(
			"render::RendererConfig light_direction must be finite; ambient must be in [0, 1]",
		));
	}
	if config.max_materials_per_scene == 0 || config.max_materials_per_scene > 64 {
		return Err(Error::invalid_argument(
			"render::RendererConfig max_materials_per_scene must be in [1, 64]",
		));
	}
	Ok(())
}
