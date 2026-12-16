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
		SceneGridDraw, ScenePostDraw, SceneSelectionMaskDraw, SceneShadowDraw, SceneTransparency,
		SurfaceDescriptorArena, SurfaceDescriptorLayouts, UnlitDescriptorArena, UnlitDescriptorLayouts,
	},
};

use super::{
	Camera, GlbDisplayMode, GlbScene, MeshData, Scene, Texture, blit, compute_bounds,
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
	scene_transparency: Option<SceneTransparency>,
	scene_shadow_pipeline: Option<GraphicsPipeline>,
	selection_mask_pipeline: Option<GraphicsPipeline>,
	selection_mask_wire_pipeline: Option<GraphicsPipeline>,
	scene_gbuffer_pipeline: Option<GraphicsPipeline>,
	/// Cached Tier 3 world-space GI probe volume + uploaded FP32 atlas.
	gi_cache: Option<CachedWorldGi>,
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
	/// Sample-count bits the device supports for the scene formats.
	supported: vk::SampleCountFlags,
	depth_resolve: vk::ResolveModeFlags,
	scene_layout: vk::DescriptorSetLayout,
	material_layout: vk::DescriptorSetLayout,
	/// `[wire, blend, opaque]` pipelines per sample count, built on first use.
	pipelines: RefCell<HashMap<u32, Rc<[GraphicsPipeline; 3]>>>,
}

impl SceneMultisample {
	/// Supported counts in ascending order.
	fn counts(&self) -> impl DoubleEndedIterator<Item = vk::SampleCountFlags> + '_ {
		[
			vk::SampleCountFlagBits::_2_BIT,
			vk::SampleCountFlagBits::_4_BIT,
			vk::SampleCountFlagBits::_8_BIT,
			vk::SampleCountFlagBits::_16_BIT,
			vk::SampleCountFlagBits::_32_BIT,
			vk::SampleCountFlagBits::_64_BIT,
		]
		.into_iter()
		.filter(|&count| self.supported & count == count)
	}

	/// Resolve a requested count to a supported flag. `None` when MSAA is
	/// off (`count <= 1`); an unsupported count clamps down to the largest
	/// supported count at or below it, else the smallest supported.
	fn pick(&self, count: u32) -> Option<vk::SampleCountFlags> {
		if count <= 1 {
			return None;
		}
		self
			.counts()
			.rfind(|supported| supported.as_raw() <= count)
			.or_else(|| self.counts().next())
	}

	/// `[wire, blend, opaque]` pipelines for `samples`, built on first use.
	fn pipelines_for(
		&self,
		handle: &crate::runtime::RuntimeHandle,
		samples: vk::SampleCountFlags,
	) -> Result<Rc<[GraphicsPipeline; 3]>> {
		if let Some(pipelines) = self.pipelines.borrow().get(&samples.as_raw()) {
			return Ok(pipelines.clone());
		}
		let pipelines = Rc::new(handle.create_multisampled_surface_pipelines(
			self.scene_layout,
			self.material_layout,
			samples,
		)?);
		self
			.pipelines
			.borrow_mut()
			.insert(samples.as_raw(), pipelines.clone());
		Ok(pipelines)
	}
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
	/// slot setup against `target.hdr_sample_view`.
	post_set: vk::DescriptorSet,
	/// One UBO slot per material-descriptor index (`max_materials_per_scene`).
	material_uniforms: Vec<MeshBuffer>,
}

struct CachedWorldGi {
	fingerprint: u64,
	volume: super::gi::GiProbeVolume,
	atlas: Rc<NativeRgbaImage>,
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
	view_depth: f32,
	/// 128-byte push block (MVP + model matrix).
	push_data: [u8; 128],
	/// Index into `material_uniforms` / descriptor arena for this draw.
	mat_index: usize,
	/// Serialized material params to upload before submit.
	material_data: Box<[u8; MATERIAL_PARAMS_SIZE]>,
	/// Registered Surface textures for the legacy scene route.
	textures: [Option<TextureHandle>; 3],
	/// GLB-local base color, metallic-roughness, normal, occlusion and emission.
	images: [Option<Rc<NativeRgbaImage>>; 10],
	mip_filters: [MaterialMipFilter; 10],
	/// True when this draw belongs to the transparent/blend pass.
	is_blend: bool,
	refracts: bool,
	split_transmission_faces: bool,
	uses_volume_depth: bool,
	highlight_bits: u32,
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
		msaa_samples: Option<vk::SampleCountFlags>,
		peel_transparency: bool,
		shadow_enabled: bool,
		ssr_enabled: bool,
		dof_enabled: bool,
		environment: Option<Rc<NativeRgbaImage>>,
		gi_atlas: Option<Rc<NativeRgbaImage>>,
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
		std::mem::forget(self.scene_transparency.take());
		std::mem::forget(self.scene_shadow_pipeline.take());
		std::mem::forget(self.selection_mask_pipeline.take());
		std::mem::forget(self.selection_mask_wire_pipeline.take());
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

/// MeshVertex + secondary UV byte stride (56 bytes):
/// position(12) + normal(12) + uv(8) + color(16) + uv1(8).
const VERTEX_STRIDE: usize = 56;
/// Maximum punctual point lights packed in `SceneLights` (`lights.slang`).
const MAX_SCENE_POINT_LIGHTS: usize = 16;
const SCENE_LIGHTS_POINT_OFF: usize = 256;
const SCENE_LIGHTS_DIR_COUNT_OFF: usize = 768;
const SCENE_LIGHTS_PT_COUNT_OFF: usize = 772;
const SCENE_LIGHTS_EXPOSURE_OFF: usize = 776;
const SCENE_LIGHTS_AMBIENT_SCALE_OFF: usize = 780;
const SCENE_LIGHTS_AMBIENT_COLOR_OFF: usize = 784;
const SCENE_LIGHTS_USE_IBL_OFF: usize = 796;
const SCENE_LIGHTS_CAMERA_POS_OFF: usize = 800;
const SCENE_LIGHTS_USE_SHADOW_OFF: usize = 812;
const SCENE_LIGHTS_KEY_VP_OFF: usize = 816;
const SCENE_LIGHTS_ORTHO_VIEW_OFF: usize = 880;
const SCENE_LIGHTS_GROUND_SOFT_OFF: usize = 896;
const SCENE_LIGHTS_TONEMAP_STRENGTH_OFF: usize = 900;
const SCENE_LIGHTS_AO_SOFT_OFF: usize = 904;
const SCENE_LIGHTS_BLOOM_STRENGTH_OFF: usize = 908;
const SCENE_LIGHTS_BLOOM_THRESHOLD_OFF: usize = 912;
const SCENE_LIGHTS_INDIRECT_STRENGTH_OFF: usize = 916;
const SCENE_LIGHTS_INDIRECT_RADIUS_OFF: usize = 920;
const SCENE_LIGHTS_SSR_STRENGTH_OFF: usize = 924;
const SCENE_LIGHTS_VP_OFF: usize = 928;
const SCENE_LIGHTS_GI_GRID_MIN_OFF: usize = 992;
const SCENE_LIGHTS_GI_GRID_INV_CELL_OFF: usize = 1008;
const SCENE_LIGHTS_GI_GRID_DIMS_OFF: usize = 1024;
const SCENE_LIGHTS_SSR_PARAMS_OFF: usize = 1040;
const SCENE_LIGHTS_DOF_PARAMS_OFF: usize = 1056;
const SCENE_LIGHTS_SIZE: usize = 1072;
const MATERIAL_PARAMS_SIZE: usize = 208;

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
/// Focus distance source for physically based Depth of Field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepthOfFieldFocusMode {
	/// Automatically track the camera's orbit/aim target distance.
	#[default]
	Aim,
	/// Use the explicit `dof_focus_distance` value in scene units.
	Manual,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScenePostConfig {
	/// Master switch for the artistic stages (tone map, vignette, chroma).
	pub enabled: bool,
	/// Apply Khronos PBR Neutral tone mapping when post is enabled.
	pub tone_mapping: bool,
	/// Blend from clipped linear color to tone-mapped color in `0..=1`.
	pub tone_mapping_strength: f32,
	/// Pre-tone-map HDR multiplier. `1.0` is neutral.
	pub exposure: f32,
	/// Corner darkening strength in `0..=1`.
	pub vignette: f32,
	/// Radial channel separation as a fraction of the distance from frame center.
	pub chromatic_aberration: f32,
	/// MSAA sample count for scene geometry; `1` disables multisampling.
	/// Valid values are powers of two up to the device's
	/// `framebufferColorSampleCounts`/`framebufferDepthSampleCounts` limits.
	pub msaa_samples: u32,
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
	/// Screen-space 1-bounce indirect diffuse lighting (SSGI) toggle.
	pub indirect_lighting: bool,
	/// Screen-space indirect bounce intensity in `0..=3`.
	pub indirect_strength: f32,
	/// Screen-space indirect sampling radius multiplier in `0.25..=4`.
	pub indirect_radius: f32,
	/// Tier 3 world-space irradiance probe GI toggle (software BVH, no RTX required).
	pub world_gi: bool,
	/// World-space probe GI intensity in `0..=3`.
	pub world_gi_strength: f32,
	/// Screen-space specular reflections (SSR) toggle.
	pub ssr: bool,
	/// Screen-space specular reflection intensity in `0..=2`.
	pub ssr_strength: f32,
	/// Maximum perceptual surface roughness eligible for SSR in `0.05..=1`.
	pub ssr_max_roughness: f32,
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
			tone_mapping_strength: 1.0,
			exposure: 1.0,
			vignette: 0.25,
			chromatic_aberration: 0.007,
			msaa_samples: 1,
			ambient_occlusion: false,
			ambient_occlusion_strength: 1.0,
			ambient_occlusion_radius: 1.0,
			ambient_occlusion_softness: 1.0,
			bloom: 0.0,
			bloom_threshold: 1.0,
			indirect_lighting: false,
			indirect_strength: 0.65,
			indirect_radius: 1.5,
			world_gi: false,
			world_gi_strength: 1.0,
			ssr: false,
			ssr_strength: 1.0,
			ssr_max_roughness: 0.55,
			depth_of_field: false,
			dof_focus_mode: DepthOfFieldFocusMode::Aim,
			dof_focus_distance: 5.0,
			dof_f_stop: 2.8,
			dof_max_blur_px: 14.0,
			dof_aperture_blades: 0,
		}
	}
}

/// Live intensities for the model viewer's three-light rig and procedural dome.
#[derive(Clone)]
pub struct StudioLighting {
	pub key: f32,
	pub shadows: bool,
	/// Allow shadow mapping and ground shadows in Shaded/Textured preview modes.
	pub shadows_in_preview: bool,
	/// Explicit override for full scene lights (studio key/fill/rim + dome/IBL)
	/// vs the default camera headlight; `None` follows the display mode default.
	pub use_all_lights: Option<bool>,
	/// Extract visible emissive surfaces into area-weighted proxy point lights
	/// when full scene lighting (`use_all_lights`) is active.
	pub emissive_lights: bool,
	pub ground_shadow_softness: f32,
	pub ground_shadows: bool,
	pub fill: f32,
	pub rim: f32,
	pub dome: f32,
	pub(crate) environment: Option<Rc<NativeRgbaImage>>,
}

impl Default for StudioLighting {
	fn default() -> Self {
		Self {
			key: 2.8,
			shadows: true,
			shadows_in_preview: false,
			use_all_lights: None,
			emissive_lights: false,
			ground_shadow_softness: 2.5,
			ground_shadows: true,
			fill: 1.0,
			rim: 1.5,
			dome: 0.35,
			environment: None,
		}
	}
}

#[cfg(feature = "viewer")]
#[derive(Clone, Copy, Default)]
pub(crate) struct SceneSelectionHighlight<'a> {
	pub(crate) selected: &'a [usize],
	pub(crate) primary: &'a [usize],
	pub(crate) hovered: &'a [usize],
}

#[derive(Default)]
struct ScenePreview<'a> {
	post: Option<&'a ScenePostConfig>,
	studio: StudioLighting,
	composite_over_canvas: bool,
	#[cfg(feature = "viewer")]
	selection: SceneSelectionHighlight<'a>,
}

impl ScenePostConfig {
	pub(crate) fn validate(&self) -> Result<()> {
		if !self.exposure.is_finite() || self.exposure < 0.0 {
			return Err(Error::invalid_argument(
				"scene-post exposure must be finite and nonnegative",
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
			("indirect_strength", self.indirect_strength, 0.0, 3.0),
			("indirect_radius", self.indirect_radius, 0.25, 4.0),
			("world_gi_strength", self.world_gi_strength, 0.0, 3.0),
			("ssr_strength", self.ssr_strength, 0.0, 2.0),
			("ssr_max_roughness", self.ssr_max_roughness, 0.05, 1.0),
			("dof_f_stop", self.dof_f_stop, 0.7, 64.0),
			("dof_max_blur_px", self.dof_max_blur_px, 0.0, 48.0),
		] {
			if !(min..=max).contains(&value) {
				return Err(Error::invalid_argument(format!(
					"scene-post {name} must be in {min}..={max}"
				)));
			}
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

struct PostPushFlags {
	premultiplied: bool,
	transparent_clear: bool,
	selection_outline: bool,
	ssr_enabled: bool,
	dof_enabled: bool,
}

/// Serialize the scene-post settings and camera reconstruction coefficients.
fn build_post_push(
	preview: &ScenePreview<'_>,
	camera: &Camera,
	ground: Option<super::Aabb>,
	opts: PostPushFlags,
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
	const POST_BLOOM: u32 = 1 << 9;
	const POST_INDIRECT: u32 = 1 << 10;
	const POST_SELECTION_OUTLINE: u32 = 1 << 11;
	const POST_SSR: u32 = 1 << 12;
	const POST_DOF: u32 = 1 << 13;
	let (flags, exposure, vignette, chroma, occlusion, occlusion_radius) = match preview.post {
		Some(config) => {
			config.validate()?;
			let mut flags = 0;
			if config.enabled {
				if config.tone_mapping && config.tone_mapping_strength > 0.0 {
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
					if opts.transparent_clear {
						flags |= POST_CHROMA_COVERAGE;
					}
				}
				if config.bloom > 0.0 {
					flags |= POST_BLOOM;
				}
			}
			// SSAO and SSGI are lighting/shading effects, not artistic post
			// stages — they follow their own switches even while PF is off.
			if config.ambient_occlusion && config.ambient_occlusion_strength > 0.0 {
				flags |= POST_AMBIENT_OCCLUSION;
			}
			if config.indirect_lighting && config.indirect_strength > 0.0 {
				flags |= POST_INDIRECT;
			}
			(
				flags,
				if config.enabled { config.exposure } else { 1.0 },
				config.vignette,
				config.chromatic_aberration,
				config.ambient_occlusion_strength,
				config.ambient_occlusion_radius,
			)
		}
		None => (0, 1.0, 0.0, 0.0, 0.0, 1.0),
	};
	let mut flags = flags
		| if opts.premultiplied {
			POST_PREMULTIPLIED_SCENE
		} else {
			0
		} | if opts.selection_outline {
		POST_SELECTION_OUTLINE
	} else {
		0
	} | if opts.dof_enabled { POST_DOF } else { 0 };
	let inverse_vp = (ground.is_some() || opts.ssr_enabled)
		.then(|| camera.get_view_projection_matrix().try_inverse(0.0))
		.flatten();
	if let Some(inverse) = inverse_vp {
		for (out, value) in data[48..112]
			.as_chunks_mut::<4>()
			.0
			.iter_mut()
			.zip(inverse.m.iter().flatten())
		{
			*out = value.to_le_bytes();
		}
		if opts.ssr_enabled {
			flags |= POST_SSR;
		}
		if let Some(bounds) = ground {
			let center = bounds.center();
			let radius = (bounds.extent().length() * 2.0).max(0.001);
			if radius.is_finite() {
				flags |= POST_GROUND_SHADOW;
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

/// Pack the world-to-clip and world-to-mesh transforms for baked scene draws.
fn build_surface_push(mvp: &crate::vlm::Mat4, world_to_mesh: &crate::vlm::Mat4) -> [u8; 128] {
	let mut data = [0u8; 128];
	for (i, row) in mvp.m.iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	for (i, row) in world_to_mesh.m[..3].iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = 64 + (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	data
}

/// Resolve the world-origin grid and serialize its 112-byte push block for
/// `scene_grid.vert/frag.slang`.
///
/// The grid stays anchored at world zero `(0, plane_y, 0)` so hiding or
/// isolating scene geometry never shifts or rescales the reference plane.
pub(crate) fn build_scene_grid_push(
	mvp: &crate::vlm::Mat4,
	grid: &SceneGridConfig,
	bounds: super::Aabb,
) -> Result<[u8; 112]> {
	grid.validate()?;
	let center_x = 0.0_f32;
	let center_z = 0.0_f32;
	let reach = bounds
		.min
		.x
		.abs()
		.max(bounds.max.x.abs())
		.max(bounds.min.z.abs())
		.max(bounds.max.z.abs());
	let extent = if grid.extent > 0.0 {
		grid.extent
	} else {
		reach.max(0.5) * 8.0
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
	// Lines stay fully opaque across the inner 20% around the origin, then fade
	// smoothly across the remaining 80% to the quad edge so the gradient feels
	// gradual instead of cutting off abruptly.
	for (i, value) in [
		spacing,
		grid.major_every.max(1) as f32,
		extent * 0.2,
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
	data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
		.copy_from_slice(&1_i32.to_le_bytes());
	data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
		.copy_from_slice(&0_i32.to_le_bytes());
	data[SCENE_LIGHTS_EXPOSURE_OFF..SCENE_LIGHTS_EXPOSURE_OFF + 4]
		.copy_from_slice(&1.0_f32.to_le_bytes());
	data[SCENE_LIGHTS_AMBIENT_SCALE_OFF..SCENE_LIGHTS_AMBIENT_SCALE_OFF + 4]
		.copy_from_slice(&config.ambient.to_le_bytes());
	for index in 0..3 {
		let offset = SCENE_LIGHTS_AMBIENT_COLOR_OFF + index * 4;
		data[offset..offset + 4].copy_from_slice(&1.0_f32.to_le_bytes());
	}
	data[SCENE_LIGHTS_USE_IBL_OFF..SCENE_LIGHTS_USE_IBL_OFF + 4]
		.copy_from_slice(&0_i32.to_le_bytes());
	data[SCENE_LIGHTS_BLOOM_THRESHOLD_OFF..SCENE_LIGHTS_BLOOM_THRESHOLD_OFF + 4]
		.copy_from_slice(&1.0_f32.to_le_bytes());
	data[SCENE_LIGHTS_INDIRECT_RADIUS_OFF..SCENE_LIGHTS_INDIRECT_RADIUS_OFF + 4]
		.copy_from_slice(&1.5_f32.to_le_bytes());
	data
}

fn effective_use_all_lights(mode: GlbDisplayMode, lighting: &StudioLighting) -> bool {
	lighting
		.use_all_lights
		.unwrap_or(mode == GlbDisplayMode::Rendered)
}

fn studio_key_direction(camera: &Camera) -> crate::vlm::Vec3 {
	let orientation = camera.transform();
	-orientation.forward() - orientation.right() * 0.65 + orientation.up() * 0.8
}

fn headlight_direction(camera: &Camera) -> crate::vlm::Vec3 {
	let orientation = camera.transform();
	-orientation.forward() + (orientation.up() - orientation.right()) * 0.36
}

fn shadow_key_direction(camera: &Camera, use_all_lights: bool) -> crate::vlm::Vec3 {
	if use_all_lights {
		studio_key_direction(camera)
	} else {
		headlight_direction(camera)
	}
}

fn studio_shadow_projection(
	camera: &Camera,
	bounds: super::Aabb,
	use_all_lights: bool,
) -> Option<crate::vlm::Mat4> {
	let direction = shadow_key_direction(camera, use_all_lights).try_normalized()?;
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
	let use_all = mode.is_lit() && effective_use_all_lights(mode, lighting);
	if use_all {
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
		write(SCENE_LIGHTS_AMBIENT_SCALE_OFF, &[lighting.dome]);
		data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
			.copy_from_slice(&3_i32.to_le_bytes());
		data[SCENE_LIGHTS_USE_IBL_OFF..SCENE_LIGHTS_USE_IBL_OFF + 4]
			.copy_from_slice(&i32::from(lighting.environment.is_some()).to_le_bytes());
	} else if mode.uses_camera_light() {
		let distance = ((eye - bounds.center()).dot(front))
			.abs()
			.max(camera.near());
		let key = eye + (up - right) * (distance * 0.36);
		if !key.is_finite() {
			return Err(Error::invalid_argument(
				"GLB camera light position exceeds FP32 range",
			));
		}
		// Keep directional[0] populated with the headlight direction so ground
		// shadow attenuation matches when Shadows (`S`) are toggled on in
		// Shaded/Textured modes while `directional_count = 0` selects the
		// camera headlight branch in `surface.frag.slang`.
		let head_dir = headlight_direction(camera);
		write(0, &[head_dir.x, head_dir.y, head_dir.z, 2.6]);
		write(16, &[1.0, 1.0, 1.0]);
		write(SCENE_LIGHTS_POINT_OFF, &[key.x, key.y, key.z, 1.0]);
		data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
			.copy_from_slice(&0_i32.to_le_bytes());
		data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
			.copy_from_slice(&1_i32.to_le_bytes());
	} else if mode == GlbDisplayMode::Rendered {
		// Rendered PBR with `L` (Use All Lights) off: single neutral directional
		// camera headlight with mild ambient and no IBL/fill/rim.
		let head_dir = headlight_direction(camera);
		write(0, &[head_dir.x, head_dir.y, head_dir.z, 2.6]);
		write(16, &[1.0, 1.0, 1.0]);
		write(SCENE_LIGHTS_AMBIENT_SCALE_OFF, &[0.25]);
		data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
			.copy_from_slice(&1_i32.to_le_bytes());
		data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
			.copy_from_slice(&0_i32.to_le_bytes());
		data[SCENE_LIGHTS_USE_IBL_OFF..SCENE_LIGHTS_USE_IBL_OFF + 4]
			.copy_from_slice(&0_i32.to_le_bytes());
	}
	Ok(data)
}

fn build_material_params(
	material: &SurfaceMaterial,
	inspection_mode: u32,
	occlusion_strength: f32,
	transmission: f32,
	coat_normal_scale: f32,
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
	write(96, transmission);
	write(100, material.coat_weight);
	write(104, material.coat_roughness);
	write(108, material.coat_ior);
	write(112, coat_normal_scale);
	write(116, material.diffuse_roughness);
	write(
		120,
		if transmission > 0.0 {
			material.transmission_thickness
		} else {
			0.0
		},
	);
	write(124, material.transmission_depth);
	for (index, value) in material.transmission_color.into_iter().enumerate() {
		write(128 + index * 4, value);
	}
	write(140, material.specular_anisotropy);
	for (index, value) in material.coat_color.into_iter().enumerate() {
		write(144 + index * 4, value);
	}
	write(156, material.specular_anisotropy_rotation);
	for (index, value) in material.sheen_color.into_iter().enumerate() {
		write(160 + index * 4, value);
	}
	write(172, material.sheen_weight);
	for (index, value) in material.subsurface_color.into_iter().enumerate() {
		write(176 + index * 4, value);
	}
	write(188, material.subsurface_weight);
	for (index, value) in material.subsurface_radius.into_iter().enumerate() {
		write(192 + index * 4, value);
	}
	write(204, material.sheen_roughness);
	data[60..64].copy_from_slice(&inspection_mode.to_le_bytes());
	data[88..92].copy_from_slice(&u32::from(material.unlit).to_le_bytes());
	data
}

fn mesh_vertex_bytes(mesh: &MeshData) -> Vec<u8> {
	mesh_vertex_bytes_with_uv1(mesh, &[])
}

fn mesh_vertex_bytes_with_uv1(mesh: &MeshData, uv1: &[crate::vlm::Vec2]) -> Vec<u8> {
	let mut out = Vec::with_capacity(mesh.vertices.len() * VERTEX_STRIDE);
	for (index, v) in mesh.vertices.iter().enumerate() {
		let second_uv = uv1.get(index).copied().unwrap_or(v.uv);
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
		out.extend_from_slice(&second_uv.x.to_le_bytes());
		out.extend_from_slice(&second_uv.y.to_le_bytes());
	}
	out
}

/// Geometric summary of one compiled draw packet for depth sorting and
/// emissive proxy-light extraction.
#[derive(Clone, Copy, Debug)]
struct PacketSurfaceMeta {
	/// AABB midpoint for back-to-front transparent sorting.
	center: crate::vlm::Vec3,
	/// Triangle area-weighted surface centroid.
	centroid: crate::vlm::Vec3,
	/// Total surface area of triangles in this packet (world units²).
	area: f32,
	/// Half-diagonal of the packet's AABB.
	radius: f32,
	/// Area-weighted outward unit normal, or zero for closed symmetric meshes.
	mean_normal: crate::vlm::Vec3,
}

/// Packed static scene geometry shared by GLB display modes. The shader uses
/// the vertex color lane for tangents only in the rendered preview.
pub(super) struct PreparedSceneGeometry {
	vertices: Vec<u8>,
	triangles: Vec<u8>,
	wire: OnceCell<Vec<u8>>,
	packets: Vec<super::scene::CompiledSceneDraw>,
	packet_meta: Vec<PacketSurfaceMeta>,
	bounds: super::Aabb,
}

impl PreparedSceneGeometry {
	pub(super) fn compile(scene: &Scene, shading: Option<&[GlbMeshShading]>) -> Result<Self> {
		let (mut mesh, uv1, packets) =
			compile_packets(scene, shading.is_some(), shading.map(|rows| (rows, true)))?;
		compute_bounds(&mut mesh);
		let packet_meta = packets
			.iter()
			.map(|draw| {
				let packet = &draw.packet;
				let start = packet.index_start as usize;
				let end = start + packet.index_count as usize;
				let slice = &mesh.indices[start..end];
				let Some((&first, remaining)) = slice.split_first() else {
					return PacketSurfaceMeta {
						center: crate::vlm::Vec3::default(),
						centroid: crate::vlm::Vec3::default(),
						area: 0.0,
						radius: 0.0,
						mean_normal: crate::vlm::Vec3::default(),
					};
				};
				let first = mesh.vertices[first as usize].position;
				let mut low = first;
				let mut high = first;
				for &index in remaining {
					let p = mesh.vertices[index as usize].position;
					low.x = low.x.min(p.x);
					low.y = low.y.min(p.y);
					low.z = low.z.min(p.z);
					high.x = high.x.max(p.x);
					high.y = high.y.max(p.y);
					high.z = high.z.max(p.z);
				}
				let center = low * 0.5 + high * 0.5;
				let radius = ((high - low).length() * 0.5).max(1e-4);
				let mut area = 0.0_f32;
				let mut weighted_pos = crate::vlm::Vec3::default();
				let mut weighted_normal = crate::vlm::Vec3::default();
				for tri in slice.as_chunks::<3>().0 {
					let p0 = mesh.vertices[tri[0] as usize].position;
					let p1 = mesh.vertices[tri[1] as usize].position;
					let p2 = mesh.vertices[tri[2] as usize].position;
					let cross = (p1 - p0).cross(p2 - p0);
					let tri_area = 0.5 * cross.length();
					if tri_area.is_finite() && tri_area > 0.0 {
						area += tri_area;
						weighted_pos += (p0 + p1 + p2) * (tri_area / 3.0);
						weighted_normal += cross * 0.5;
					}
				}
				let centroid = if area > 1e-12 {
					weighted_pos * (1.0 / area)
				} else {
					center
				};
				let mean_normal = weighted_normal.try_normalized().unwrap_or_default();
				PacketSurfaceMeta {
					center,
					centroid,
					area,
					radius,
					mean_normal,
				}
			})
			.collect();
		Ok(Self {
			vertices: mesh_vertex_bytes_with_uv1(&mesh, &uv1),
			triangles: mesh
				.indices
				.iter()
				.flat_map(|index| index.to_le_bytes())
				.collect(),
			wire: OnceCell::new(),
			packets,
			packet_meta,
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
			selection_mask_pipeline,
			selection_mask_wire_pipeline,
			scene_gbuffer_pipeline,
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
			let selection_mask = handle.create_selection_mask_pipeline(surface.layout(), false)?;
			let selection_mask_wire = handle.create_selection_mask_pipeline(surface.layout(), true)?;
			let scene_gbuffer = handle.create_scene_gbuffer_pipeline(surface.layout())?;
			let canvas_grid = handle.create_canvas_grid_pipeline()?;
			let scene_grid = handle.create_scene_grid_pipeline()?;
			// The resolve also binds depth and selection mask for shader texel loads.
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
				Some(selection_mask),
				Some(selection_mask_wire),
				Some(scene_gbuffer),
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
				None, None, None, None,
			)
		};
		let scene_multisample = (|| {
			let Some(layouts) = &surface_layouts else {
				return Ok::<_, Error>(None);
			};
			let Some((supported, depth_resolve)) = handle.scene_multisample(config.width, config.height)
			else {
				return Ok(None);
			};
			Ok(Some(SceneMultisample {
				supported,
				depth_resolve,
				scene_layout: layouts.scene_layout,
				material_layout: layouts.material_layout,
				pipelines: RefCell::new(HashMap::new()),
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
					.write_scene_post_images(
						slot_index as usize,
						target.hdr_sample_view,
						target.depth_view,
						target.selection.view,
						[target.selection.view, target.selection.view],
						target.depth_view,
					)?;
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
				scene_transparency: None,
				scene_shadow_pipeline,
				selection_mask_pipeline,
				selection_mask_wire_pipeline,
				scene_gbuffer_pipeline,
				gi_cache: None,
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

	/// MSAA sample counts the surface path supports on this device, in
	/// ascending order. Empty when the device supports no multisampling.
	pub fn supported_msaa_samples(&self) -> Vec<u32> {
		self
			.state
			.borrow()
			.scene_multisample
			.as_ref()
			.map(|msaa| msaa.counts().map(|count| count.as_raw()).collect())
			.unwrap_or_default()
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

	/// Begin one frame by compiling and drawing a semantic `Scene` with optional
	/// post-processing, Tier 3 world-space GI, and SSR settings.
	pub fn begin_frame_scene_with_post(
		&self,
		scene: &Scene,
		camera: &Camera,
		post: Option<&ScenePostConfig>,
	) -> Result<()> {
		self.begin_scene(
			scene,
			camera,
			None,
			None,
			ScenePreview {
				post,
				..Default::default()
			},
		)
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
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn begin_model_viewport(
		&self,
		asset: &GlbScene,
		camera: &Camera,
		mode: GlbDisplayMode,
		grid: Option<&SceneGridConfig>,
		post: &ScenePostConfig,
		studio: StudioLighting,
		selection: SceneSelectionHighlight<'_>,
	) -> Result<()> {
		let lit = mode.is_lit();
		let post_fx = post.enabled && lit;
		let post = ScenePostConfig {
			// The viewport exposes tone mapping and exposure independently of PF.
			enabled: lit && (post_fx || post.tone_mapping || post.exposure != 1.0),
			vignette: if post_fx { post.vignette } else { 0.0 },
			chromatic_aberration: if post_fx {
				post.chromatic_aberration
			} else {
				0.0
			},
			bloom: if post_fx { post.bloom } else { 0.0 },
			ambient_occlusion: post.ambient_occlusion && lit,
			indirect_lighting: post.indirect_lighting && lit,
			world_gi: post.world_gi && mode == GlbDisplayMode::Rendered,
			ssr: post.ssr && mode == GlbDisplayMode::Rendered,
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
				selection,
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
			let key = packet.packet.material_id;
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
		let safe_bounds = if empty {
			super::Aabb {
				min: crate::vlm::Vec3::default(),
				max: crate::vlm::Vec3::default(),
			}
		} else {
			geometry.bounds
		};
		let mut scene_data = Box::new(if let Some((_, mode)) = glb {
			build_glb_lights(&self.config, camera, safe_bounds, mode, &preview.studio)?
		} else {
			build_scene_lights(&self.config)
		});
		let eye = camera.position();
		for (bytes, value) in scene_data[SCENE_LIGHTS_CAMERA_POS_OFF..SCENE_LIGHTS_CAMERA_POS_OFF + 12]
			.as_chunks_mut::<4>()
			.0
			.iter_mut()
			.zip([eye.x, eye.y, eye.z])
		{
			bytes.copy_from_slice(&value.to_le_bytes());
		}
		if camera.projection() == super::CameraProjection::Orthographic {
			let view = -camera.transform().forward();
			for (bytes, value) in scene_data
				[SCENE_LIGHTS_ORTHO_VIEW_OFF..SCENE_LIGHTS_ORTHO_VIEW_OFF + 16]
				.as_chunks_mut::<4>()
				.0
				.iter_mut()
				.zip([view.x, view.y, view.z, 1.0_f32])
			{
				bytes.copy_from_slice(&value.to_le_bytes());
			}
		}
		let grid = grid
			.map(|config| build_scene_grid_push(&mvp, config, safe_bounds))
			.transpose()?;

		struct EmissiveProxyLight {
			flux: f32,
			position: [f32; 3],
			intensity: f32,
			color: [f32; 3],
			radius: f32,
		}
		struct GiPacketSurface {
			index_start: u32,
			index_count: u32,
			albedo: [f32; 3],
			emission: [f32; 3],
		}
		let use_all_lights =
			glb.is_some_and(|(_, mode)| mode.is_lit() && effective_use_all_lights(mode, &preview.studio));
		let collect_emissive_lights = use_all_lights && preview.studio.emissive_lights;
		let world_gi_enabled = !wireframe
			&& !empty
			&& preview
				.post
				.is_some_and(|config| config.world_gi && config.world_gi_strength > 0.0)
			&& glb.is_none_or(|(_, mode)| mode == GlbDisplayMode::Rendered);
		let ssr_enabled = !wireframe
			&& !empty
			&& preview
				.post
				.is_some_and(|config| config.ssr && config.ssr_strength > 0.0)
			&& glb.is_none_or(|(_, mode)| mode == GlbDisplayMode::Rendered);
		let dof_enabled = !wireframe
			&& !empty
			&& camera.projection() == super::CameraProjection::Perspective
			&& preview
				.post
				.is_some_and(|config| config.depth_of_field && config.dof_max_blur_px > 0.0);
		let scene_radius = (safe_bounds.extent().length() * 0.5).max(0.05);
		let mut emissive_candidates: Vec<EmissiveProxyLight> = Vec::new();
		let mut gi_packets: Vec<GiPacketSurface> = if world_gi_enabled {
			Vec::with_capacity(packets.len())
		} else {
			Vec::new()
		};
		let mut draws: Vec<PendingDraw> = Vec::with_capacity(packets.len());
		let forward = camera.transform().forward();
		for (draw, meta) in packets.iter().zip(&geometry.packet_meta) {
			let center = &meta.center;
			let packet = &draw.packet;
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
			let fast_transmission = glb.is_some_and(|(_, mode)| mode.uses_camera_light());
			let full_transmission = glb.is_none_or(|(_, mode)| mode == GlbDisplayMode::Rendered);
			let transmission = if !surface.unlit && (fast_transmission || full_transmission) {
				surface.transmission_weight
			} else {
				0.0
			};
			let refracts = full_transmission && transmission > 0.0;
			let uses_volume_depth = refracts && surface.transmission_thickness > 0.0;
			let imported = glb.and_then(|(asset, _)| {
				packet
					.material_id
					.map(|id| asset.materials[id.0 as usize - 1])
			});
			if collect_emissive_lights && surface.emission_scale > 0.0 {
				let tex_mean = glb
					.and_then(|(asset, _)| {
						imported
							.and_then(|m| m.maps[3])
							.map(|id| asset.image_mean_linear(id))
					})
					.unwrap_or([1.0, 1.0, 1.0]);
				let emit = [
					(surface.emission_color[0] * surface.emission_scale * tex_mean[0]).max(0.0),
					(surface.emission_color[1] * surface.emission_scale * tex_mean[1]).max(0.0),
					(surface.emission_color[2] * surface.emission_scale * tex_mean[2]).max(0.0),
				];
				let peak = emit[0].max(emit[1]).max(emit[2]);
				if peak > 1e-5 && peak.is_finite() {
					let luma = 0.2126 * emit[0] + 0.7152 * emit[1] + 0.0722 * emit[2];
					let flux = luma * meta.area.max(1e-6);
					let light_pos = meta.centroid + meta.mean_normal * (meta.radius * 0.08);
					let light_radius = (meta.radius * 5.0 + scene_radius * 0.9).max(scene_radius * 0.25);
					let effective_area = meta.area.clamp(
						scene_radius * scene_radius * 0.005,
						scene_radius * scene_radius * 2.0,
					);
					let intensity = (peak * effective_area * 1.25).min(light_radius * light_radius * 8.0);
					if light_pos.is_finite() && intensity.is_finite() && light_radius.is_finite() {
						emissive_candidates.push(EmissiveProxyLight {
							flux,
							position: [light_pos.x, light_pos.y, light_pos.z],
							intensity,
							color: [emit[0] / peak, emit[1] / peak, emit[2] / peak],
							radius: light_radius,
						});
					}
				}
			}
			let split_transmission_faces = refracts
				&& !uses_volume_depth
				&& (glb.is_none() || imported.is_some_and(|material| material.double_sided));
			let mut coat_normal_scale = 1.0;
			let mut images = std::array::from_fn(|_| None);
			let mut mip_filters = [MaterialMipFilter::Base; 10];
			let mut inspection_mode = if wireframe {
				0
			} else {
				match surface.alpha_mode {
					super::AlphaMode::Opaque => 0,
					super::AlphaMode::AlphaTest => 1 << 10,
					super::AlphaMode::Blend => 1 << 11,
				}
			};
			let mut occlusion_strength = 1.0;
			let textures = match glb {
				Some((asset, mode)) => {
					inspection_mode |= mode as u32;
					let material = imported;
					if let Some(material) = material {
						mip_filters = material.mip_filters;
						inspection_mode |= material.uv1_mask;
					}
					if !material.is_some_and(|entry| entry.double_sided) {
						inspection_mode |= 1 << 8;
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
						if material.authored_volume {
							inspection_mode |= 1 << 13;
						}
						if images[8].is_some() {
							inspection_mode |= 1 << 12;
							coat_normal_scale = material.coat_normal_scale;
						}
						if images[2].is_some() {
							inspection_mode |= 1 << 9;
						}
					}
					if fast_transmission && transmission > 0.0 {
						// Only the transmission mask is needed for sorted alpha preview.
						images[5] = material
							.and_then(|m| m.maps[4])
							.and_then(|id| asset.sampled_image(id, false));
					}
					if surface.unlit && mode == GlbDisplayMode::Textured {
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
			#[cfg(feature = "viewer")]
			let highlight_bits = {
				let mut bits = 0u32;
				if preview.selection.hovered.contains(&draw.node_index) {
					bits |= 1;
				}
				if preview.selection.selected.contains(&draw.node_index) {
					bits |= 2;
				}
				if preview.selection.primary.contains(&draw.node_index) {
					bits |= 4;
				}
				bits
			};
			#[cfg(not(feature = "viewer"))]
			let highlight_bits = 0u32;
			let is_blend =
				!wireframe && (surface.alpha_mode == super::AlphaMode::Blend || transmission > 0.0);
			if world_gi_enabled && !is_blend {
				let base_tex_mean = glb
					.and_then(|(asset, _)| {
						surface
							.base_color_texture
							.map(|handle| asset.image_mean_linear(handle.0 as usize - 1))
					})
					.unwrap_or([1.0, 1.0, 1.0]);
				let emit_tex_mean = glb
					.and_then(|(asset, _)| {
						imported
							.and_then(|m| m.maps[3])
							.map(|id| asset.image_mean_linear(id))
					})
					.unwrap_or([1.0, 1.0, 1.0]);
				let diffuse_scale =
					(1.0 - surface.metalness).clamp(0.0, 1.0) * (1.0 - transmission).clamp(0.0, 1.0);
				let albedo = [
					(surface.base_color[0] * base_tex_mean[0] * diffuse_scale).clamp(0.0, 1.0),
					(surface.base_color[1] * base_tex_mean[1] * diffuse_scale).clamp(0.0, 1.0),
					(surface.base_color[2] * base_tex_mean[2] * diffuse_scale).clamp(0.0, 1.0),
				];
				let emission = [
					(surface.emission_color[0] * surface.emission_scale * emit_tex_mean[0]).max(0.0),
					(surface.emission_color[1] * surface.emission_scale * emit_tex_mean[1]).max(0.0),
					(surface.emission_color[2] * surface.emission_scale * emit_tex_mean[2]).max(0.0),
				];
				gi_packets.push(GiPacketSurface {
					index_start: packet.index_start,
					index_count: packet.index_count,
					albedo,
					emission,
				});
			}
			draws.push(PendingDraw {
				index_start: packet.index_start * index_multiplier,
				index_count: packet.index_count * index_multiplier,
				view_depth: (*center - camera.position()).dot(forward),
				push_data: build_surface_push(&mvp, &draw.world_to_mesh),
				mat_index,
				material_data: Box::new(build_material_params(
					&surface,
					inspection_mode,
					occlusion_strength,
					transmission,
					coat_normal_scale,
				)),
				textures,
				images,
				mip_filters,
				is_blend,
				refracts,
				uses_volume_depth,
				split_transmission_faces,
				highlight_bits,
			});
		}

		if !emissive_candidates.is_empty() {
			emissive_candidates.sort_by(|a, b| b.flux.total_cmp(&a.flux));
			let count = emissive_candidates.len().min(MAX_SCENE_POINT_LIGHTS);
			for (idx, light) in emissive_candidates.iter().take(count).enumerate() {
				let base = SCENE_LIGHTS_POINT_OFF + idx * 32;
				for (i, val) in [
					light.position[0],
					light.position[1],
					light.position[2],
					light.intensity,
					light.color[0],
					light.color[1],
					light.color[2],
					light.radius,
				]
				.into_iter()
				.enumerate()
				{
					let off = base + i * 4;
					scene_data[off..off + 4].copy_from_slice(&val.to_le_bytes());
				}
			}
			scene_data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
				.copy_from_slice(&(count as i32).to_le_bytes());
		}

		draws.sort_by(|a, b| {
			a.is_blend.cmp(&b.is_blend).then_with(|| {
				if a.is_blend {
					b.view_depth.total_cmp(&a.view_depth)
				} else {
					std::cmp::Ordering::Equal
				}
			})
		});

		let glb_blend = glb.is_some() && draws.iter().any(|draw| draw.is_blend);
		let refractive = draws.iter().any(|draw| draw.refracts);
		// Clamp the requested count to the device-supported mask; an
		// unsupported count falls back to the best supported.
		let msaa_samples = preview.post.and_then(|config| {
			self
				.state
				.borrow()
				.scene_multisample
				.as_ref()
				.and_then(|msaa| msaa.pick(config.msaa_samples))
		});
		let multisampled = msaa_samples.is_some();
		let shadows_allowed = glb.is_some_and(|(_, mode)| {
			mode == GlbDisplayMode::Rendered
				|| (mode.uses_camera_light() && preview.studio.shadows_in_preview)
		});
		let key_lit = if use_all_lights {
			preview.studio.key > 0.0
		} else {
			true
		};
		let shadow_projection = if shadows_allowed
			&& preview.studio.shadows
			&& key_lit
			&& draws.iter().any(|draw| !draw.is_blend)
		{
			studio_shadow_projection(camera, safe_bounds, use_all_lights)
		} else {
			None
		};
		if let Some(view_projection) = shadow_projection {
			let push = build_surface_push(&view_projection, &model);
			scene_data[SCENE_LIGHTS_USE_SHADOW_OFF..SCENE_LIGHTS_USE_SHADOW_OFF + 4]
				.copy_from_slice(&1_i32.to_le_bytes());
			scene_data[SCENE_LIGHTS_KEY_VP_OFF..SCENE_LIGHTS_KEY_VP_OFF + 64]
				.copy_from_slice(&push[..64]);
		}
		let transparent_clear = self.config.clear_color.to_array() == [0.0; 4];
		let ground = (shadow_projection.is_some()
			&& preview.composite_over_canvas
			&& preview.studio.ground_shadows
			&& transparent_clear
			&& shadow_key_direction(camera, use_all_lights).y > 0.0
			&& camera.position().y > safe_bounds.min.y)
			.then_some(safe_bounds);
		if ground.is_some() {
			scene_data[SCENE_LIGHTS_GROUND_SOFT_OFF..SCENE_LIGHTS_GROUND_SOFT_OFF + 4]
				.copy_from_slice(&preview.studio.ground_shadow_softness.to_le_bytes());
		}
		let selection_outline = draws.iter().any(|draw| draw.highlight_bits != 0);
		let post = build_post_push(
			&preview,
			camera,
			ground,
			PostPushFlags {
				premultiplied: glb_blend || refractive || multisampled,
				transparent_clear,
				selection_outline,
				ssr_enabled,
				dof_enabled,
			},
		)?;
		// Pack camera view-projection for SSR ray projection.
		for (out, value) in scene_data[SCENE_LIGHTS_VP_OFF..SCENE_LIGHTS_VP_OFF + 64]
			.as_chunks_mut::<4>()
			.0
			.iter_mut()
			.zip(mvp.m.iter().flatten())
		{
			*out = value.to_le_bytes();
		}
		if let Some(config) = preview.post {
			scene_data[SCENE_LIGHTS_TONEMAP_STRENGTH_OFF..SCENE_LIGHTS_TONEMAP_STRENGTH_OFF + 4]
				.copy_from_slice(&config.tone_mapping_strength.to_le_bytes());
			scene_data[SCENE_LIGHTS_AO_SOFT_OFF..SCENE_LIGHTS_AO_SOFT_OFF + 4]
				.copy_from_slice(&config.ambient_occlusion_softness.to_le_bytes());
			scene_data[SCENE_LIGHTS_BLOOM_STRENGTH_OFF..SCENE_LIGHTS_BLOOM_STRENGTH_OFF + 4]
				.copy_from_slice(&config.bloom.to_le_bytes());
			scene_data[SCENE_LIGHTS_BLOOM_THRESHOLD_OFF..SCENE_LIGHTS_BLOOM_THRESHOLD_OFF + 4]
				.copy_from_slice(&config.bloom_threshold.to_le_bytes());
			scene_data[SCENE_LIGHTS_INDIRECT_STRENGTH_OFF..SCENE_LIGHTS_INDIRECT_STRENGTH_OFF + 4]
				.copy_from_slice(&config.indirect_strength.to_le_bytes());
			scene_data[SCENE_LIGHTS_INDIRECT_RADIUS_OFF..SCENE_LIGHTS_INDIRECT_RADIUS_OFF + 4]
				.copy_from_slice(&config.indirect_radius.to_le_bytes());
			let ssr_strength = if ssr_enabled {
				config.ssr_strength
			} else {
				0.0
			};
			scene_data[SCENE_LIGHTS_SSR_STRENGTH_OFF..SCENE_LIGHTS_SSR_STRENGTH_OFF + 4]
				.copy_from_slice(&ssr_strength.to_le_bytes());
			let ssr_max_dist = (scene_radius * 3.5).max(2.0);
			for (index, value) in [config.ssr_max_roughness, ssr_max_dist, 1.0_f32, 0.0_f32]
				.into_iter()
				.enumerate()
			{
				let off = SCENE_LIGHTS_SSR_PARAMS_OFF + index * 4;
				scene_data[off..off + 4].copy_from_slice(&value.to_le_bytes());
			}
			let dof_focus = match config.dof_focus_mode {
				DepthOfFieldFocusMode::Aim => camera.aim_distance().max(camera.near().max(1.0e-3)),
				DepthOfFieldFocusMode::Manual => config.dof_focus_distance.max(1.0e-3),
			};
			let focal_m = camera.focal_length_mm() * 1.0e-3;
			let sensor_h_m = camera.sensor_height_mm() * 1.0e-3;
			let denom = config.dof_f_stop * (dof_focus - focal_m).max(focal_m * 0.5) * sensor_h_m;
			let coc_ndc_h = (focal_m * focal_m) / denom.max(1.0e-9);
			let coc_scale_px = if dof_enabled {
				0.5 * self.config.height as f32 * coc_ndc_h
			} else {
				0.0
			};
			for (index, value) in [
				dof_focus,
				coc_scale_px,
				config.dof_max_blur_px,
				config.dof_aperture_blades as f32,
			]
			.into_iter()
			.enumerate()
			{
				let off = SCENE_LIGHTS_DOF_PARAMS_OFF + index * 4;
				scene_data[off..off + 4].copy_from_slice(&value.to_le_bytes());
			}
		}

		// ── Tier 3 World-Space GI probe volume (cached by scene/lighting fingerprint) ──
		let gi_atlas = if world_gi_enabled && !gi_packets.is_empty() {
			let dir_count = i32::from_le_bytes(
				scene_data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
					.try_into()
					.unwrap(),
			)
			.clamp(0, 8) as usize;
			let mut dir_lights = Vec::with_capacity(dir_count);
			for i in 0..dir_count {
				let off = i * 32;
				let raw_dir = [
					f32::from_le_bytes(scene_data[off..off + 4].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 4..off + 8].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 8..off + 12].try_into().unwrap()),
				];
				let intensity = f32::from_le_bytes(scene_data[off + 12..off + 16].try_into().unwrap());
				let color = [
					f32::from_le_bytes(scene_data[off + 16..off + 20].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 20..off + 24].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 24..off + 28].try_into().unwrap()),
				];
				let len =
					(raw_dir[0] * raw_dir[0] + raw_dir[1] * raw_dir[1] + raw_dir[2] * raw_dir[2]).sqrt();
				if len > 1e-5 && intensity > 0.0 {
					dir_lights.push(super::gi::GiDirectionalLight {
						direction: [raw_dir[0] / len, raw_dir[1] / len, raw_dir[2] / len],
						color,
						intensity,
					});
				}
			}
			let use_ibl = i32::from_le_bytes(
				scene_data[SCENE_LIGHTS_USE_IBL_OFF..SCENE_LIGHTS_USE_IBL_OFF + 4]
					.try_into()
					.unwrap(),
			) != 0;
			let ambient_scale = f32::from_le_bytes(
				scene_data[SCENE_LIGHTS_AMBIENT_SCALE_OFF..SCENE_LIGHTS_AMBIENT_SCALE_OFF + 4]
					.try_into()
					.unwrap(),
			);
			let (sky_color, ground_color, gi_ambient) = if glb.is_some() {
				// Custom EXR IBL stays in the shader; procedural dome is baked into probes.
				(
					[0.76, 0.87, 1.0],
					[0.30, 0.23, 0.18],
					if use_ibl { 0.0 } else { ambient_scale.max(0.0) },
				)
			} else {
				let amb_c = [
					f32::from_le_bytes(
						scene_data[SCENE_LIGHTS_AMBIENT_COLOR_OFF..SCENE_LIGHTS_AMBIENT_COLOR_OFF + 4]
							.try_into()
							.unwrap(),
					),
					f32::from_le_bytes(
						scene_data[SCENE_LIGHTS_AMBIENT_COLOR_OFF + 4..SCENE_LIGHTS_AMBIENT_COLOR_OFF + 8]
							.try_into()
							.unwrap(),
					),
					f32::from_le_bytes(
						scene_data[SCENE_LIGHTS_AMBIENT_COLOR_OFF + 8..SCENE_LIGHTS_AMBIENT_COLOR_OFF + 12]
							.try_into()
							.unwrap(),
					),
				];
				(amb_c, amb_c, ambient_scale.max(0.0))
			};

			// Compute 64-bit FNV-1a fingerprint so static camera orbits skip re-baking.
			let mut fp: u64 = 0xcbf2_9ce4_8422_2325;
			let mut mix_u64 = |v: u64| {
				fp ^= v;
				fp = fp.wrapping_mul(0x0100_0000_01b3);
			};
			mix_u64(geometry.vertices.len() as u64);
			mix_u64(geometry.triangles.len() as u64);
			for v in [
				safe_bounds.min.x,
				safe_bounds.min.y,
				safe_bounds.min.z,
				safe_bounds.max.x,
				safe_bounds.max.y,
				safe_bounds.max.z,
			] {
				mix_u64(v.to_bits() as u64);
			}
			for pkt in &gi_packets {
				mix_u64(pkt.index_start as u64);
				mix_u64(pkt.index_count as u64);
				for v in pkt.albedo.into_iter().chain(pkt.emission) {
					mix_u64(v.to_bits() as u64);
				}
			}
			// Quantize directional light directions (~5 deg) so smooth studio orbit
			// avoids re-baking every pixel while material/light edits apply live.
			mix_u64(dir_lights.len() as u64);
			for dl in &dir_lights {
				for c in dl.direction {
					mix_u64(((c * 12.0).round() as i32) as u64);
				}
				for c in dl.color {
					mix_u64(c.to_bits() as u64);
				}
				mix_u64(dl.intensity.to_bits() as u64);
			}
			mix_u64(gi_ambient.to_bits() as u64);
			for c in sky_color.into_iter().chain(ground_color) {
				mix_u64(c.to_bits() as u64);
			}

			let cached = self
				.state
				.borrow()
				.gi_cache
				.as_ref()
				.filter(|entry| entry.fingerprint == fp)
				.map(|entry| (entry.volume.clone(), entry.atlas.clone()));

			let baked = match cached {
				Some(hit) => Some(hit),
				None => {
					let mut tris = Vec::new();
					let vbytes = &geometry.vertices;
					let ibytes = &geometry.triangles;
					let read_pos = |v_idx: usize| -> Option<[f32; 3]> {
						let base = v_idx.checked_mul(VERTEX_STRIDE)?;
						let slice = vbytes.get(base..base + 12)?;
						Some([
							f32::from_le_bytes(slice[0..4].try_into().unwrap()),
							f32::from_le_bytes(slice[4..8].try_into().unwrap()),
							f32::from_le_bytes(slice[8..12].try_into().unwrap()),
						])
					};
					for pkt in &gi_packets {
						let tri_count = (pkt.index_count / 3) as usize;
						for t in 0..tri_count {
							let base = (pkt.index_start as usize + t * 3) * 4;
							let Some(slice) = ibytes.get(base..base + 12) else {
								break;
							};
							let i0 = u32::from_le_bytes(slice[0..4].try_into().unwrap()) as usize;
							let i1 = u32::from_le_bytes(slice[4..8].try_into().unwrap()) as usize;
							let i2 = u32::from_le_bytes(slice[8..12].try_into().unwrap()) as usize;
							if let (Some(p0), Some(p1), Some(p2)) = (read_pos(i0), read_pos(i1), read_pos(i2))
								&& let Some(tri) = super::gi::GiTriangle::new(p0, p1, p2, pkt.albedo, pkt.emission)
							{
								tris.push(tri);
							}
						}
					}
					let settings = super::gi::GiBakeSettings {
						directional: dir_lights,
						sky_color,
						ground_color,
						ambient_scale: gi_ambient,
						bounces: 2,
					};
					if let Some(volume) = super::gi::bake_probe_volume(tris, safe_bounds, &settings) {
						let handle = self.runtime.handle();
						let bytes = volume.as_bytes();
						let storage = handle.create_storage(&bytes)?;
						let atlas = handle.upload_native_rgba32f_image(
							&storage,
							volume.atlas_width(),
							volume.atlas_height(),
						)?;
						self.state.borrow_mut().gi_cache = Some(CachedWorldGi {
							fingerprint: fp,
							volume: volume.clone(),
							atlas: atlas.clone(),
						});
						Some((volume, atlas))
					} else {
						None
					}
				}
			};
			if let Some((volume, atlas)) = baked {
				let gi_strength = preview.post.map_or(1.0, |c| c.world_gi_strength);
				for (i, val) in [
					volume.grid_min[0],
					volume.grid_min[1],
					volume.grid_min[2],
					gi_strength,
				]
				.into_iter()
				.enumerate()
				{
					let off = SCENE_LIGHTS_GI_GRID_MIN_OFF + i * 4;
					scene_data[off..off + 4].copy_from_slice(&val.to_le_bytes());
				}
				for (i, val) in [
					volume.inv_cell_size[0],
					volume.inv_cell_size[1],
					volume.inv_cell_size[2],
					volume.mean_cell_size(),
				]
				.into_iter()
				.enumerate()
				{
					let off = SCENE_LIGHTS_GI_GRID_INV_CELL_OFF + i * 4;
					scene_data[off..off + 4].copy_from_slice(&val.to_le_bytes());
				}
				for (i, val) in [
					volume.dims[0] as i32,
					volume.dims[1] as i32,
					volume.dims[2] as i32,
					1_i32,
				]
				.into_iter()
				.enumerate()
				{
					let off = SCENE_LIGHTS_GI_GRID_DIMS_OFF + i * 4;
					scene_data[off..off + 4].copy_from_slice(&val.to_le_bytes());
				}
				Some(atlas)
			} else {
				None
			}
		} else {
			None
		};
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
				msaa_samples,
				peel_transparency: refractive
					|| (glb_blend && glb.is_some_and(|(_, mode)| mode == GlbDisplayMode::Rendered)),
				shadow_enabled: shadow_projection.is_some(),
				ssr_enabled,
				dof_enabled,
				environment: preview
					.studio
					.environment
					.filter(|_| glb.is_some_and(|(_, mode)| mode == GlbDisplayMode::Rendered)),
				gi_atlas,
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
				msaa_samples,
				peel_transparency,
				shadow_enabled,
				ssr_enabled,
				dof_enabled,
				environment,
				gi_atlas,
			} => {
				let handle = self.runtime.handle();
				let mut sampled_images = SmallVec::new();
				let submitted = (|| {
					let mut state = self.state.borrow_mut();
					if peel_transparency && state.scene_transparency.is_none() {
						let layouts = state
							._surface_layouts
							.as_ref()
							.expect("surface descriptor layouts");
						state.scene_transparency =
							Some(handle.create_scene_transparency(layouts, self.config.target_slot_count)?);
					}
					let msaa = match (state.scene_multisample.as_ref(), msaa_samples) {
						(Some(multisample), Some(samples)) => Some((
							samples,
							multisample.depth_resolve,
							multisample.pipelines_for(&handle, samples)?,
						)),
						_ => None,
					};
					let surface = msaa
						.as_ref()
						.map(|(_, _, pipelines)| &pipelines[2])
						.or(state.surface_pipeline.as_ref())
						.ok_or_else(|| Error::failed_precondition("surface pipeline unavailable"))?;
					let pl = surface.layout();
					let p = if wireframe {
						msaa
							.as_ref()
							.map(|(_, _, pipelines)| &pipelines[0])
							.or(state.surface_wire_pipeline.as_ref())
							.ok_or_else(|| Error::failed_precondition("wireframe pipeline unavailable"))?
							.raw()
					} else {
						surface.raw()
					};
					let blend_p = msaa
						.as_ref()
						.map(|(_, _, pipelines)| &pipelines[1])
						.or(state.surface_blend_pipeline.as_ref())
						.ok_or_else(|| Error::failed_precondition("surface blend pipeline unavailable"))?
						.raw();
					let multisample = msaa
						.as_ref()
						.map(|(samples, depth_resolve, _)| (*samples, *depth_resolve));
					// Write scene UBO and build per-draw SceneDrawCmds.
					let slot_ref = &mut state.slots[building.slot];
					let gfx = slot_ref
						.graphics
						.as_mut()
						.ok_or_else(|| Error::failed_precondition("surface graphics slot missing"))?;
					gfx.scene_uniform.write_and_flush(scene_data.as_ref())?;
					let scene_raw = gfx.scene_uniform.raw();
					let refraction_view = draws
						.iter()
						.any(|draw| draw.refracts)
						.then(|| gfx.target.ensure_refraction_image())
						.transpose()?;
					let refraction_depth = draws
						.iter()
						.any(|draw| draw.uses_volume_depth)
						.then(|| gfx.target.ensure_refraction_depth())
						.transpose()?;
					let shadow_view = shadow_enabled
						.then(|| gfx.target.ensure_shadow_map())
						.transpose()?;
					let gbuffer_views = ssr_enabled
						.then(|| gfx.target.ensure_gbuffer())
						.transpose()?;
					let dof_depth_view = (dof_enabled && draws.iter().any(|draw| draw.is_blend))
						.then(|| gfx.target.ensure_dof_depth())
						.transpose()?;
					{
						let hdr_sample_view = gfx.target.hdr_sample_view;
						let depth_view = gfx.target.depth_view;
						let selection_view = gfx.target.selection.view;
						let gb_views = gbuffer_views.unwrap_or([selection_view, selection_view]);
						let trans_depth_view = dof_depth_view.unwrap_or(depth_view);
						let post_set = state
							.post_descriptors
							.as_ref()
							.ok_or_else(|| Error::failed_precondition("post descriptor arena unavailable"))?
							.write_scene_post_images(
								building.slot,
								hdr_sample_view,
								depth_view,
								selection_view,
								gb_views,
								trans_depth_view,
							)?;
						state.slots[building.slot]
							.graphics
							.as_mut()
							.expect("graphics slot populated")
							.post_set = post_set;
					}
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
							[
								refraction_view.unwrap_or(white_view),
								refraction_depth.unwrap_or(white_view),
							],
							gi_atlas.as_ref().map_or(white_view, |image| image.view()),
						)?;
					sampled_images.extend(environment);
					sampled_images.extend(gi_atlas);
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
							push_data: draw.push_data,
							material_set: mat_set,
							is_blend: draw.is_blend,
							refracts: draw.refracts,
							split_transmission_faces: draw.split_transmission_faces,
						});
					}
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
					let (post_pipeline, post_layout) = (post_pipeline.raw(), post_pipeline.layout());
					let shadow = shadow_enabled
						.then(|| {
							// The shadow vertex shader only uses the projection matrix.
							let mut push_data = draws[0].push_data;
							push_data[..64].copy_from_slice(
								&scene_data[SCENE_LIGHTS_KEY_VP_OFF..SCENE_LIGHTS_KEY_VP_OFF + 64],
							);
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
					let selection_mask_draws: Vec<SceneSelectionMaskDraw> = draws
						.iter()
						.filter(|draw| draw.highlight_bits != 0)
						.map(|draw| {
							let mut push_data = draw.push_data;
							push_data[112..116].copy_from_slice(&draw.highlight_bits.to_le_bytes());
							SceneSelectionMaskDraw {
								index_start: draw.index_start,
								index_count: draw.index_count,
								push_data,
							}
						})
						.collect();
					let selection_mask = (!selection_mask_draws.is_empty())
						.then(|| {
							let pipeline = if wireframe {
								state.selection_mask_wire_pipeline.as_ref()
							} else {
								state.selection_mask_pipeline.as_ref()
							}
							.ok_or_else(|| Error::failed_precondition("selection-mask pipeline unavailable"))?;
							Ok::<_, Error>((pipeline.raw(), selection_mask_draws.as_slice()))
						})
						.transpose()?;
					let gbuffer_pipeline = ssr_enabled
						.then(|| {
							state
								.scene_gbuffer_pipeline
								.as_ref()
								.map(GraphicsPipeline::raw)
								.ok_or_else(|| Error::failed_precondition("scene-gbuffer pipeline unavailable"))
						})
						.transpose()?;
					let dof_depth_pipeline = dof_depth_view
						.map(|_| {
							state
								.scene_shadow_pipeline
								.as_ref()
								.map(GraphicsPipeline::raw)
								.ok_or_else(|| Error::failed_precondition("scene shadow pipeline unavailable"))
						})
						.transpose()?;
					let RendererState {
						scene_transparency,
						slots,
						..
					} = &mut *state;
					let post_draw = ScenePostDraw {
						shadow,
						selection_mask,
						gbuffer_pipeline,
						dof_depth_pipeline,
						transparency: scene_transparency
							.as_ref()
							.filter(|_| peel_transparency)
							.map(|passes| (passes, building.slot)),
						refraction: refraction_view.is_some(),
						refraction_depth: refraction_depth.is_some(),
						multisample,
						pipeline: post_pipeline,
						pipeline_layout: post_layout,
						descriptor_set: slots[building.slot]
							.graphics
							.as_ref()
							.expect("graphics slot populated")
							.post_set,
						push_data: post.to_vec(),
					};
					let slot_mut = &mut slots[building.slot];
					let gfx_mut = slot_mut.graphics.as_mut().expect("graphics slot populated");
					handle.record_and_submit_scene_frame(
						&mut gfx_mut.target,
						&gfx_mut.vertex_buf,
						&gfx_mut.index_buf,
						self.config.clear_color.to_array(),
						vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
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
