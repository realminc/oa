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
	cell::{Cell, OnceCell, RefCell},
	collections::{HashMap, HashSet},
	hash::{DefaultHasher, Hasher},
	rc::{Rc, Weak},
	sync::Arc,
};

use crate::{
	Color, Error, Event, Result, Runtime,
	core::F16,
	render::material::{FlatColorMaterial, SurfaceMaterial, TextureHandle, UnlitMaterial},
	runtime::{
		BINDLESS_TEXTURE_CAPACITY, ComputePipeline, GraphicsPipeline, MaterialMipFilter, MeshBuffer,
		NativeRgbaImage, OVERLAY_INSTANCE_STRIDE, OVERLAY_VERTEX_STRIDE, ObservedRoute,
		RenderAttachment, RenderComputeAdmission, RenderTarget, RuntimeHandle,
		SCENE_CULL_PARAMS_STRIDE, SCENE_CULL_WORKGROUP, SCENE_SHADOW_CASCADES,
		SCENE_SKINNING_WORKGROUP, SCENE_TRANSFORM_WORKGROUP, SURFACE_INSTANCE_STRIDE, SceneBloomStep,
		SceneCullDescriptors, SceneCullPass, SceneDrawCmd, SceneExposureDescriptors, SceneExposurePass,
		SceneGridDraw, SceneHizDescriptors, SceneHizMipStep, SceneHizPass, SceneIndirectBucket,
		SceneOverlayDraw, ScenePostComputeDescriptors, ScenePostComputePass, ScenePostComputePipelines,
		ScenePostDraw, SceneSelectionMaskDraw, SceneShadowDraw, SceneShadowLayout,
		SceneSkinningDescriptors, SceneSkinningDispatch, SceneTransformDescriptors,
		SceneTransformDispatch, SceneTransparency, SurfaceDescriptorArena, SurfaceDescriptorLayouts,
		UnlitDescriptorArena, UnlitDescriptorLayouts,
	},
	vlm::{Mat4, Vec3, Vec4},
};

use super::{
	Aabb, Camera, GlbDisplayMode, GlbScene, MeshData, MeshVertex, Scene, SceneDrawPacket, SceneLight,
	SceneMeshId, SceneNodeId, Texture, blit,
	glb::GlbMeshShading,
	scene::{is_visible, validate_scene_graph},
	shadow_cascade,
	texture::{RenderTargetLease, texture_from_render_target, texture_from_rgba8_on},
};

#[cfg(feature = "viewer")]
#[cfg(test)]
#[path = "../../../../test/rs/lib/render/retained_scene_unit.rs"]
mod retained_scene_tests;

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
	max_shadow_extent: u32,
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
	/// True when the GPU instanced 3D overlay pass rendered into this frame.
	has_gpu_overlay: bool,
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
	/// Surface opaque variant with hardware back-face culling.
	surface_cull_pipeline: Option<GraphicsPipeline>,
	/// Single-sample MRT opaque + cull pipelines emitting HDR + SSR G-buffer in one pass.
	surface_mrt_pipelines: Option<[GraphicsPipeline; 2]>,
	scene_transparency: Option<SceneTransparency>,
	scene_shadow_pipeline: Option<GraphicsPipeline>,
	/// Vertex-only shadow pipeline for opaque (non-alpha-tested) casters.
	scene_shadow_opaque_pipeline: Option<GraphicsPipeline>,
	selection_mask_pipeline: Option<GraphicsPipeline>,
	selection_mask_wire_pipeline: Option<GraphicsPipeline>,
	scene_pick_pipeline: Option<GraphicsPipeline>,
	scene_pick_wire_pipeline: Option<GraphicsPipeline>,
	scene_overlay_mesh_pipeline: Option<GraphicsPipeline>,
	scene_overlay_line_pipeline: Option<GraphicsPipeline>,
	overlay_mesh_vb: Option<MeshBuffer>,
	overlay_mesh_ib: Option<MeshBuffer>,
	/// `(sphere_index_count, bone_index_first, bone_index_count, bone_vertex_offset)`
	overlay_mesh_layout: (u32, u32, u32, i32),
	scene_gbuffer_pipeline: Option<GraphicsPipeline>,
	/// Cached Tier 3 world-space GI probe volume + GPU-baked FP32 atlas.
	gi_cache: Option<CachedWorldGi>,
	/// Cached GPU BVH SSBOs (reused across lighting/sky/bounce edits).
	gi_bvh_cache: Option<CachedGiBvh>,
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
	/// One node/instances storage set per target-ring slot for the
	/// compute-produced instance stream.
	transform_descriptors: Option<SceneTransformDescriptors>,
	/// Compute pipeline composing node locals into the instance stream.
	transform_pipeline: Option<Arc<ComputePipeline>>,
	/// One bind/records/palette/out storage set per target-ring slot for GPU
	/// skeletal skinning.
	skinning_descriptors: Option<SceneSkinningDescriptors>,
	/// Compute pipeline running 4-influence GPU linear-blend skinning.
	skinning_pipeline: Option<Arc<ComputePipeline>>,
	/// Per-slot, per-mip descriptor arena and pipeline for conservative Hi-Z.
	hiz_descriptors: Option<SceneHizDescriptors>,
	hiz_pipeline: Option<ComputePipeline>,
	/// Per-slot descriptor arena and pipeline for GPU frustum + Hi-Z culling.
	cull_descriptors: Option<SceneCullDescriptors>,
	cull_pipeline: Option<ComputePipeline>,
	/// 2-pass GPU compute auto-exposure descriptors, pipelines, and buffers.
	exposure_descriptors: Option<SceneExposureDescriptors>,
	exposure_hist_pipeline: Option<ComputePipeline>,
	exposure_adapt_pipeline: Option<ComputePipeline>,
	exposure_adapt_set: vk::DescriptorSet,
	exposure_hist_buf: Option<MeshBuffer>,
	exposure_state_buf: Option<MeshBuffer>,
	exposure_hist_initialized: bool,
	exposure_gpu_active: Cell<bool>,
	/// Split compute post-processing descriptors and pipelines.
	post_compute_descriptors: Option<ScenePostComputeDescriptors>,
	post_compute_pipelines: Option<ScenePostComputePipelines>,
	supports_indirect_cull: bool,
	/// Owned descriptor set layouts for the Surface pipeline (sets 0+1).
	/// Must be declared after `surface_pipeline` so it drops after.
	_surface_layouts: Option<SurfaceDescriptorLayouts>,
	textures: HashMap<TextureHandle, Texture>,
	white_texture: Option<Texture>,
	/// 1×1 `D32_SFLOAT` depth image cleared to `1.0` in `SHADER_READ_ONLY_OPTIMAL`
	/// bound to `key_shadow_depth` (`Sampler2DShadow`) when shadows are off.
	dummy_depth: Option<RenderAttachment>,
	/// One-shot split-sum BRDF integration LUT (`scene_env_brdf.comp.slang`).
	env_brdf_lut: Option<Rc<NativeRgbaImage>>,
	/// GGX-prefiltered dome + SH9 buffer keyed by `Weak` handle of the source
	/// dome so environment rebakes trigger exactly one reconvolution without
	/// ABA pointer-reuse aliasing after a dome drops.
	prefiltered_dome: Option<(Weak<NativeRgbaImage>, Rc<crate::runtime::PrefilteredDome>)>,
	/// Small zeroed SSBO bound to `env_sh` when no dome is convolved — the
	/// `env_ibl` flag keeps it unread, but the descriptor must be valid.
	env_sh_zero: Option<MeshBuffer>,
	slots: Vec<Slot>,
	/// Old render targets swapped out by [`Renderer::resize`] while an external
	/// consumer (e.g. `Presenter`) still retains a `Texture` referencing their
	/// `color_view`. Dropped automatically once their lease count hits zero.
	retired_targets: Vec<(Weak<crate::render::texture::TextureSemantic>, RenderTarget)>,
	building: Option<Building>,
	/// Last host-side auto-exposure factor (midtone ÷ estimated mean scene
	/// luminance) written into the post resolve — read back by viewports to
	/// display the live metered exposure.
	resolved_exposure: Cell<f32>,
	/// Mean scene luminance (cd/m²) measured from the previous frame's
	/// deepest HDR mip — the real frame meter that refines the analytic
	/// estimate one frame later (UE-style adaptive exposure). `0` until the
	/// first metered frame completes.
	frame_mean_luminance: Cell<f32>,
	/// Estimated luminance (cd/m²) of the dome composited over uncovered
	/// pixels. Zero for a hidden dome or transparent canvas.
	frame_dome_fill: Cell<f32>,
	/// The `frame_dome_fill` that was current at the previous
	/// `acquire_free_slot` — i.e. under which the retiring mip was
	/// rendered. When it differs, the environment changed between frames
	/// and the metered mean no longer describes the new lighting.
	meter_dome_fill: Cell<f32>,
	/// Fingerprint of the exposure-relevant scene content (geometry,
	/// material parameters, bound images, light rig) as of the previous
	/// `acquire_free_slot`. Camera matrices, node transforms, and skin
	/// palettes are excluded so motion keeps smooth adaptation while a
	/// real scene switch resets the adapted luminance instead of
	/// blending the previous scene's meter into the new frame.
	exposure_scene_fp: Cell<u64>,
	/// True when the renderer allocates and copies full-resolution RGBA8 host
	/// readback buffers. Interactive GPU-presented viewports disable this.
	color_readback: bool,
	/// True when scene frames also record the GPU `R32_UINT` Node-ID pick pass.
	pick_buffer_enabled: Cell<bool>,
	/// True when single-sided opaque draws may hardware-cull backfaces.
	/// Viewport "Backface Culling" override; double-sided and blend draws
	/// never cull regardless.
	backface_culling: Cell<bool>,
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
	/// `[wire, blend, opaque, cull]` pipelines per sample count, built on
	/// first use.
	pipelines: RefCell<HashMap<u32, Rc<[GraphicsPipeline; 4]>>>,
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

	/// `[wire, blend, opaque, cull]` pipelines for `samples`, built on first
	/// use.
	fn pipelines_for(
		&self,
		handle: &crate::runtime::RuntimeHandle,
		samples: vk::SampleCountFlags,
	) -> Result<Rc<[GraphicsPipeline; 4]>> {
		if let Some(pipelines) = self.pipelines.borrow().get(&samples.as_raw()) {
			return Ok(pipelines.clone());
		}
		let pipelines =
			Rc::new(handle.create_multisampled_surface_pipelines(self.scene_layout, samples)?);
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
	/// True when the slot's last submitted frame copied the deepest HDR mip
	/// into the readback meter region for auto-exposure sampling.
	meter_valid: bool,
	/// Present when the graphics path is enabled.
	graphics: Option<GraphicsSlot>,
	sampled_images: SmallVec<[Rc<NativeRgbaImage>; 1]>,
	/// Split-sum dome resources bound into the slot's scene set — retained
	/// until the slot is reused so in-flight frames keep valid descriptors.
	env_prefiltered: Option<Rc<crate::runtime::PrefilteredDome>>,
	scene_mesh: Option<SceneMeshBuffers>,
	texture_lease: Option<Weak<crate::render::texture::TextureSemantic>>,
}

struct GraphicsSlot {
	target: RenderTarget,
	vertex_buf: Option<MeshBuffer>,
	index_buf: Option<MeshBuffer>,
	/// Per-node local transforms and parent links read by the transform kernel.
	node_buf: Option<MeshBuffer>,
	/// Compute-produced per-node instance records, bound as the instance-rate
	/// vertex buffer (STORAGE write + VERTEX fetch).
	instance_buf: Option<MeshBuffer>,
	/// Fingerprint of the node table + tangent flag currently materialized in
	/// `instance_buf`, allowing pure camera orbits to skip upload + compute.
	nodes_fingerprint: Option<u64>,
	/// Per-slot `DEVICE_LOCAL` vertex buffer holding GPU-skinned vertices
	/// (seeded once from bind pose + updated by `scene_skinning.comp`).
	deformed_vertex_buf: Option<MeshBuffer>,
	/// Per-slot host-visible bone matrix palette SSBO for GPU skinning.
	skin_palette_buf: Option<MeshBuffer>,
	/// `PackedSceneGeometry::fingerprint()` currently seeded in `deformed_vertex_buf`.
	deformed_base_fp: Option<u64>,
	/// Bone palette fingerprint currently materialized in `deformed_vertex_buf`.
	skin_palette_fp: Option<u64>,
	scene_uniform: MeshBuffer,
	/// HDR-sample descriptor set for the scene-post resolve, written once at
	/// slot setup against `target.hdr_sample_view`.
	post_set: vk::DescriptorSet,
	/// Flat `MaterialParams[]` SSBO (256-byte stride) bound at set 0, binding 10.
	material_ssbo: Option<MeshBuffer>,
	/// Per-slot GPU culling UBO (Phase 0 at offset 0, Phase 1 at offset 256).
	cull_params_buf: Option<MeshBuffer>,
	/// Per-slot `CullDrawInput[]` SSBO (48 bytes per opaque draw).
	cull_inputs_buf: Option<MeshBuffer>,
	/// Fingerprint of the opaque draw inputs currently uploaded in `cull_inputs_buf`.
	cull_inputs_fp: Option<u64>,
	/// Per-slot `DEVICE_LOCAL` `VkDrawIndexedIndirectCommand[]` buffer.
	indirect_cmds_buf: Option<MeshBuffer>,
	/// Per-slot `DEVICE_LOCAL` atomic indirect draw count buffer.
	indirect_counts_buf: Option<MeshBuffer>,
	/// Per-slot `DEVICE_LOCAL` occluded draw index list for Phase-2 rescue.
	occluded_buf: Option<MeshBuffer>,
	/// `HizPyramid::image` handle currently bound in `hiz_descriptors` for this slot.
	hiz_written_image: Option<vk::Image>,
	/// Per-slot dynamic instance buffer for GPU instanced 3D overlays.
	overlay_instance_buf: Option<MeshBuffer>,
	/// Per-slot dynamic vertex buffer for GPU 3D overlay LRA lines.
	overlay_line_buf: Option<MeshBuffer>,
}

struct CachedWorldGi {
	fingerprint: u64,
	layout: super::gi::GiGridLayout,
	atlas: Rc<NativeRgbaImage>,
}

struct CachedGiBvh {
	geom_fp: u64,
	nodes: Arc<MeshBuffer>,
	indices: Arc<MeshBuffer>,
	tris: Arc<MeshBuffer>,
}

struct Building {
	slot: usize,
	generation: u64,
	source: BuildingSource,
}

/// Deduplicated per-material payload carried in `BuildingSource::Surface`.
struct PendingMaterial {
	/// Serialized material params to upload once per unique material before submit.
	material_data: [u8; MATERIAL_PARAMS_SIZE],
	/// Registered Surface textures for the legacy scene route.
	textures: [Option<TextureHandle>; 3],
	/// GLB-local base color, metallic-roughness, normal, occlusion, emission, etc.
	images: [Option<Rc<NativeRgbaImage>>; 10],
	mip_filters: [MaterialMipFilter; 10],
}

/// Per-draw packet carried in `BuildingSource::Surface`.
struct PendingDraw {
	index_start: u32,
	index_count: u32,
	instance: u32,
	view_depth: f32,
	/// 128-byte push block (MVP + model matrix).
	push_data: [u8; 128],
	/// Index into `materials` / `material_uniforms` / descriptor arena for this draw.
	mat_index: usize,
	/// True when this draw belongs to the transparent/blend pass.
	is_blend: bool,
	refracts: bool,
	split_transmission_faces: bool,
	uses_volume_depth: bool,
	/// Single-sided opaque non-wireframe draw — safe for hardware back-face
	/// culling.
	cull_back: bool,
	/// Alpha-cutout draw — shadow rasterization needs the fragment test.
	is_alpha_masked: bool,
	camera_visible: bool,
	highlight_bits: u32,
	local_center: [f32; 3],
	local_radius: f32,
	is_skinned: bool,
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
		materials: Vec<PendingMaterial>,
		draws: Vec<PendingDraw>,
		wireframe: bool,
		grid: Option<Box<[u8; 112]>>,
		post: Box<[u8; 128]>,
		msaa_samples: Option<vk::SampleCountFlags>,
		peel_transparency: bool,
		shadow_layout: Option<SceneShadowLayout>,
		ssr_enabled: bool,
		dof_enabled: bool,
		hdr_mips: bool,
		meter_copy: bool,
		environment: Option<Rc<NativeRgbaImage>>,
		/// Split-sum IBL resources for the dome: (BRDF LUT, GGX prefilter + SH).
		env_ibl: Option<(Rc<NativeRgbaImage>, Rc<crate::runtime::PrefilteredDome>)>,
		gi_atlas: Option<Rc<NativeRgbaImage>>,
		/// Compute pass producing the slot's instance stream from the node
		/// table when the scene carries nodes whose transforms changed.
		transform: Option<SceneTransformParams>,
		/// Fingerprint to stamp on `GraphicsSlot::nodes_fingerprint` once submit succeeds.
		pending_nodes_fp: Option<u64>,
		/// Optional GPU skeletal-skinning compute pass ahead of raster.
		skinning: Option<SceneSkinningParams>,
		/// True when raster binds `gfx.deformed_vertex_buf` instead of the static bind VB.
		use_deformed_vertices: bool,
		/// Fingerprints to stamp on `GraphicsSlot` once submit succeeds.
		pending_deformed_base_fp: Option<u64>,
		pending_skin_palette_fp: Option<u64>,
		/// Scene-pass clear color, pre-scaled by `1/auto_exposure` so the
		/// display-authored background stays WYSIWYG through the post exposure.
		clear: [f32; 4],
		/// Camera view-projection matrix and frustum planes for GPU culling & Hi-Z.
		cull_camera: Box<(Mat4, [[f32; 4]; 6])>,
		/// Optional 2-pass GPU compute auto-exposure parameters.
		exposure_params: Option<SceneExposureParams>,
		/// Split compute post-processing stage parameters.
		post_compute_params: Box<ScenePostComputeParams>,
		/// Optional GPU instanced 3D viewport overlay payload (skeletons/joints).
		overlay: Option<Box<SceneOverlayPayload>>,
	},
	/// Procedural canvas grid — 100-byte push, vertexless 3-vertex draw.
	CanvasGrid {
		push_data: [u8; 100],
	},
}

/// Node-table extent for the compute instance pass in `BuildingSource::Surface`.
struct SceneTransformParams {
	node_count: u32,
	tangents: bool,
	max_depth: u32,
}

/// GPU auto-exposure compute parameters for `BuildingSource::Surface`.
struct SceneExposureParams {
	analytic_luminance: f32,
	dome_fill: f32,
	premultiplied: bool,
	reset_adaptation: bool,
}

/// Split compute post-processing stage parameters for `BuildingSource::Surface`.
struct ScenePostComputeParams {
	do_bloom: bool,
	bloom_threshold: f32,
	do_ao: bool,
	do_gi: bool,
	ao_radius: f32,
	ao_softness: f32,
	do_ssr: bool,
	do_dof: bool,
	sun_flare_xy: Option<[f32; 3]>,
	premultiplied: bool,
	gpu_exposure: bool,
	pc_exposure: f32,
	proj: [f32; 6],
	inv_vp: [u8; 64],
}

impl ScenePostComputeParams {
	fn any_active(&self) -> bool {
		self.do_bloom
			|| self.do_ao
			|| self.do_gi
			|| self.do_ssr
			|| self.do_dof
			|| self.sun_flare_xy.is_some()
	}
}

/// GPU skeletal-skinning extent for `BuildingSource::Surface`.
struct SceneSkinningParams {
	record_count: u32,
	vertex_bytes: u64,
	palette_bytes: u64,
	init_copy: bool,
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
		}) || self
			.retired_targets
			.iter()
			.any(|(lease, _)| lease.strong_count() > 0);
		if !has_unretired_submission {
			return;
		}

		// Renderer Drop is not a completion boundary. If the caller omits `close`,
		// retain every Vulkan object reachable by a pending graphics command rather
		// than destroying live targets, buffers, descriptors, layouts, or pipelines.
		std::mem::forget(std::mem::take(&mut self.slots));
		std::mem::forget(std::mem::take(&mut self.retired_targets));
		std::mem::forget(std::mem::take(&mut self.textures));
		std::mem::forget(self.white_texture.take());
		std::mem::forget(self.dummy_depth.take());
		std::mem::forget(self.pipeline.take());
		std::mem::forget(self.flat_color_pipeline.take());
		std::mem::forget(self.unlit_pipeline.take());
		std::mem::forget(self.unlit_descriptors.take());
		std::mem::forget(self._unlit_layouts.take());
		std::mem::forget(self.surface_wire_pipeline.take());
		std::mem::forget(self.scene_multisample.take());
		std::mem::forget(self.surface_pipeline.take());
		std::mem::forget(self.surface_blend_pipeline.take());
		std::mem::forget(self.surface_cull_pipeline.take());
		std::mem::forget(self.surface_mrt_pipelines.take());
		std::mem::forget(self.scene_transparency.take());
		std::mem::forget(self.scene_shadow_pipeline.take());
		std::mem::forget(self.scene_shadow_opaque_pipeline.take());
		std::mem::forget(self.selection_mask_pipeline.take());
		std::mem::forget(self.selection_mask_wire_pipeline.take());
		std::mem::forget(self.scene_pick_pipeline.take());
		std::mem::forget(self.scene_pick_wire_pipeline.take());
		std::mem::forget(self.scene_overlay_mesh_pipeline.take());
		std::mem::forget(self.scene_overlay_line_pipeline.take());
		std::mem::forget(self.overlay_mesh_vb.take());
		std::mem::forget(self.overlay_mesh_ib.take());
		std::mem::forget(self.gi_cache.take());
		std::mem::forget(self.gi_bvh_cache.take());
		std::mem::forget(self.canvas_grid_pipeline.take());
		std::mem::forget(self.scene_grid_pipeline.take());
		std::mem::forget(self.scene_post_pipeline.take());
		std::mem::forget(self.post_descriptors.take());
		std::mem::forget(self._post_layouts.take());
		std::mem::forget(self.surface_descriptors.take());
		std::mem::forget(self.transform_descriptors.take());
		std::mem::forget(self.transform_pipeline.take());
		std::mem::forget(self.skinning_descriptors.take());
		std::mem::forget(self.skinning_pipeline.take());
		std::mem::forget(self.hiz_descriptors.take());
		std::mem::forget(self.hiz_pipeline.take());
		std::mem::forget(self.cull_descriptors.take());
		std::mem::forget(self.cull_pipeline.take());
		std::mem::forget(self.exposure_descriptors.take());
		std::mem::forget(self.exposure_hist_pipeline.take());
		std::mem::forget(self.exposure_adapt_pipeline.take());
		std::mem::forget(self.exposure_hist_buf.take());
		std::mem::forget(self.exposure_state_buf.take());
		std::mem::forget(self.post_compute_descriptors.take());
		std::mem::forget(self.post_compute_pipelines.take());
		std::mem::forget(self.env_brdf_lut.take());
		std::mem::forget(self.prefiltered_dome.take());
		std::mem::forget(self.env_sh_zero.take());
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
const SCENE_LIGHTS_SHADOW_COUNT_OFF: usize = 812;
const SCENE_LIGHTS_SHADOW_FADES_OFF: usize = 816;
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
const SCENE_LIGHTS_ENV_PARAMS_OFF: usize = 1072;
const SCENE_LIGHTS_LOBES_OFF: usize = 1088;
const SCENE_LIGHTS_SUN_FLARE_OFF: usize = 1104;
const SCENE_LIGHTS_SUN_DISK_OFF: usize = 1120;
const SCENE_LIGHTS_SUN_DISK_RGB_OFF: usize = 1136;
/// Maximum punctual spot lights packed in `SceneLights` (`lights.slang`).
const MAX_SCENE_SPOT_LIGHTS: usize = 8;
const SCENE_LIGHTS_SPOT_OFF: usize = 1152;
const SCENE_LIGHTS_SPOT_COUNT_OFF: usize = 1152 + MAX_SCENE_SPOT_LIGHTS * 64;
const SCENE_LIGHTS_SHADOW_VP_OFF: usize = SCENE_LIGHTS_SPOT_COUNT_OFF + 16;
const SCENE_LIGHTS_ENV_IBL_OFF: usize = SCENE_LIGHTS_SHADOW_VP_OFF + SCENE_SHADOW_CASCADES * 64;
const SCENE_LIGHTS_GRID_PARAMS_OFF: usize = SCENE_LIGHTS_ENV_IBL_OFF + 16;
const SCENE_LIGHTS_GRID_ORIGIN_OFF: usize = SCENE_LIGHTS_GRID_PARAMS_OFF + 16;
const SCENE_LIGHTS_SIZE: usize = SCENE_LIGHTS_GRID_PARAMS_OFF + 48;
const MATERIAL_PARAMS_SIZE: usize = 256;
const MATERIAL_TEX_IDX_OFF: usize = 208;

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
	fn tile_size(self) -> u32 {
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
	pub env: super::EnvironmentLight,
	/// Loaded EXR dome and its median luminance — the normalization anchor
	/// `EnvironmentLight::luminance_scale` divides out so `intensity` reads
	/// as absolute luminance in cd/m².
	pub(crate) image_dome: Option<(Rc<NativeRgbaImage>, f32, Rc<super::gi::GiDomeMap>)>,
	/// Bake inputs and the image they produced.
	pub(crate) baked_dome: Option<(super::EnvironmentLight, Rc<NativeRgbaImage>)>,
	/// Controls saved when switching away from each environment.
	pub(crate) saved_environment_controls: [Option<EnvironmentControls>; 3],
}

#[derive(Clone, Copy)]
pub(crate) struct EnvironmentControls {
	intensity: f32,
	rotation_degrees: f32,
	blur: f32,
	show_dome: bool,
	shadows: bool,
	ground_shadows: bool,
	ground_shadow_softness: f32,
	emissive_lights: bool,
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
			super::EnvironmentLightType::Physical,
			super::EnvironmentLightType::Studio,
			super::EnvironmentLightType::Image,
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
	pub fn set_environment_kind(&mut self, kind: super::EnvironmentLightType) {
		if self.env.kind == kind {
			return;
		}
		let slot = |kind| match kind {
			super::EnvironmentLightType::Physical => 0,
			super::EnvironmentLightType::Studio => 1,
			super::EnvironmentLightType::Image => 2,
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

	fn environment_controls(&self) -> EnvironmentControls {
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
			super::EnvironmentLightType::Image => self.image_dome.as_ref().map(|(image, _, _)| image),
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
			env: super::EnvironmentLight::new(),
			image_dome: None,
			baked_dome: None,
			saved_environment_controls: [None; 3],
		}
	}
}

fn sun_flare_parameters(
	studio: &StudioLighting,
	camera: &Camera,
	view_projection: &Mat4,
) -> Option<[f32; 4]> {
	let dome = &studio.env;
	let mut sun = dome.physical;
	let energy = sun.sun_intensity.max(0.0) * dome.intensity.max(0.0);
	if dome.kind != super::EnvironmentLightType::Physical
		|| camera.projection() != super::CameraProjection::Perspective
		|| sun.sun_elevation_degrees <= 0.0
		|| !energy.is_finite()
		|| energy <= 0.0
	{
		return None;
	}
	// The resolve adds the dome yaw to its sample longitude. Project the
	// inverse shift to keep the flare on the disk visible in the backdrop.
	sun.sun_azimuth_degrees -= dome.rotation_degrees;
	let [x, y, z] = sun.sun_direction();
	let clip = view_projection.transform(Vec4 { x, y, z, w: 0.0 });
	if clip.w <= 0.0 || !clip.is_finite() {
		return None;
	}
	let uv = [0.5 + 0.5 * (clip.x / clip.w), 0.5 + 0.5 * (clip.y / clip.w)];
	if !uv.iter().all(|coordinate| (0.0..=1.0).contains(coordinate)) {
		return None;
	}
	let half_angle = 0.5
		* sun
			.sun_angular_diameter_degrees
			.clamp(0.1, 5.0)
			.to_radians();
	let vertical_scale = camera.get_projection_matrix().m[1][1].abs();
	let radius = 0.5 * half_angle.tan() * vertical_scale / clip.w;
	radius
		.is_finite()
		.then_some([uv[0], uv[1], radius.min(0.12), (energy * 2.0e-5).min(2.0)])
}

#[cfg(feature = "viewer")]
#[derive(Clone, Copy, Default)]
pub(crate) struct SceneSelectionHighlight<'a> {
	pub(crate) selected: &'a [usize],
	pub(crate) primary: &'a [usize],
	pub(crate) hovered: &'a [usize],
	/// Optional per-node visibility override (Isolate View) evaluated during
	/// packet emission so isolation never mutates `GlbScene` or drops cached geometry.
	pub(crate) visible_nodes: Option<&'a [bool]>,
}

/// GPU instanced 3D viewport overlay payload (joint spheres, tapered bone
/// pyramids, and LRA line triads) submitted as part of a scene frame.
pub(crate) struct SceneOverlayPayload {
	/// Per-instance 80-byte records (`world_x`, `world_y`, `world_z`, `base_rgba`, `edge_rgba`).
	pub(crate) sphere_instances: Vec<[f32; 20]>,
	pub(crate) bone_instances: Vec<[f32; 20]>,
	/// Unlit world-space line vertices (`position.xyz`, `[alpha, 0, 0]`, `srgb.rgb`).
	pub(crate) line_vertices: Vec<[f32; 9]>,
	pub(crate) key_dir: [f32; 3],
	pub(crate) fill_dir: [f32; 3],
	pub(crate) edge_width_px: f32,
}

impl SceneOverlayPayload {
	pub(crate) fn is_empty(&self) -> bool {
		self.sphere_instances.is_empty()
			&& self.bone_instances.is_empty()
			&& self.line_vertices.is_empty()
	}
}

#[derive(Default)]
struct ScenePreview<'a> {
	post: Option<&'a ScenePostConfig>,
	studio: StudioLighting,
	composite_over_canvas: bool,
	#[cfg(feature = "viewer")]
	selection: SceneSelectionHighlight<'a>,
	overlay: Option<SceneOverlayPayload>,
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
	dome_background: bool,
	gpu_exposure: bool,
	sun_occ_buffer: bool,
	merged_grid: bool,
}

/// Display-linear midtone the auto-exposure meter exposes the mean scene
/// luminance to (before tone mapping).
const AUTO_EXPOSURE_TARGET: f32 = 0.2;
/// Convert one unit of relative emission on an imported lit material to cd/m².
/// Like the light rig, surface emission and its bounce must not track exposure.
const IMPORTED_EMISSION_LUMINANCE: f32 = 1000.0;

/// Serialize the scene-post settings and camera reconstruction coefficients.
/// `exposure_scale` is the resolved pre-tonemap exposure — the metered
/// auto-exposure factor, or the fixed `ScenePostConfig::exposure` when
/// metering is off.
fn build_post_push(
	preview: &ScenePreview<'_>,
	camera: &Camera,
	ground: Option<super::Aabb>,
	opts: PostPushFlags,
	exposure_scale: f32,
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
	const POST_DOME_BACKGROUND: u32 = 1 << 14;
	const POST_GPU_EXPOSURE: u32 = 1 << 15;
	// Bits 16–17 carry the ToneMappingMode discriminant for the resolve.
	const POST_TONEMAP_MODE_SHIFT: u32 = 16;
	const POST_SUN_OCC_BUFFER: u32 = 1 << 18;
	const POST_MERGED_GRID: u32 = 1 << 19;
	let (flags, exposure, vignette, chroma, occlusion, occlusion_radius) = match preview.post {
		Some(config) => {
			config.validate()?;
			let mut flags = 0;
			if config.enabled {
				if config.tone_mapping && config.tone_mapping_strength > 0.0 {
					flags |= POST_TONEMAP | (config.tone_mapping_mode as u32) << POST_TONEMAP_MODE_SHIFT;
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
				exposure_scale,
				config.vignette,
				config.chromatic_aberration,
				config.ambient_occlusion_strength,
				config.ambient_occlusion_radius,
			)
		}
		None => (0, exposure_scale, 0.0, 0.0, 0.0, 1.0),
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
	} | if opts.dof_enabled { POST_DOF } else { 0 }
		| if opts.dome_background {
			POST_DOME_BACKGROUND
		} else {
			0
		} | if opts.gpu_exposure {
		POST_GPU_EXPOSURE
	} else {
		0
	} | if opts.sun_occ_buffer {
		POST_SUN_OCC_BUFFER
	} else {
		0
	} | if opts.merged_grid {
		POST_MERGED_GRID
	} else {
		0
	};
	let inverse_vp =
		(ground.is_some() || opts.ssr_enabled || opts.dome_background || opts.merged_grid)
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

/// Pack the world-to-clip projection and the inverse linear transform for volume travel.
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
	// Lines stay fully opaque inside `fade_inner` and fall to transparent at
	// `fade_outer`; non-positive values keep the legacy `extent * 0.2` /
	// `extent` derivation.
	let fade_inner = if grid.fade_inner > 0.0 {
		grid.fade_inner
	} else {
		extent * 0.2
	};
	let fade_outer = if grid.fade_outer > 0.0 {
		grid.fade_outer
	} else {
		extent
	};
	for (i, value) in [
		spacing,
		grid.major_every.max(1) as f32,
		fade_inner,
		fade_outer,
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
	data[SCENE_LIGHTS_ENV_PARAMS_OFF + 12..SCENE_LIGHTS_ENV_PARAMS_OFF + 16]
		.copy_from_slice(&1.0_f32.to_le_bytes());
	data
}

fn effective_use_all_lights(mode: GlbDisplayMode, lighting: &StudioLighting) -> bool {
	lighting
		.use_all_lights
		.unwrap_or(mode == GlbDisplayMode::Rendered)
}

/// Canonical studio rig directions in the camera frame (+x right, +y up,
/// +z toward the viewer): key upper-left, fill frontal, rim back-right.
/// `StudioSkyLight::follow_camera` anchors them to the camera or to the world;
/// the punctual slots and the sample-time IBL lobes share these vectors,
/// so light and lobe positions always match.
const STUDIO_KEY_DIR: [f32; 3] = [-0.4525, 0.5569, 0.6962];
const STUDIO_FILL_DIR: [f32; 3] = [0.6648, 0.1108, 0.7387];
const STUDIO_RIM_DIR: [f32; 3] = [0.2439, 0.5285, -0.8131];

fn studio_rig_directions(camera: &Camera, follow_camera: bool) -> [crate::vlm::Vec3; 3] {
	if !follow_camera {
		return [STUDIO_KEY_DIR, STUDIO_FILL_DIR, STUDIO_RIM_DIR].map(|d| crate::vlm::Vec3 {
			x: d[0],
			y: d[1],
			z: d[2],
		});
	}
	let orientation = camera.transform();
	[STUDIO_KEY_DIR, STUDIO_FILL_DIR, STUDIO_RIM_DIR]
		.map(|d| orientation.right() * d[0] + orientation.up() * d[1] - orientation.forward() * d[2])
}

fn headlight_direction(camera: &Camera) -> crate::vlm::Vec3 {
	let orientation = camera.transform();
	-orientation.forward() + (orientation.up() - orientation.right()) * 0.36
}

/// Direction toward the light that owns the shadow map and the ground-shadow
/// projection: the camera headlight unless full scene lighting is active,
/// where the environment kind picks the world-anchored sun (Physical) or the
/// camera-relative studio key.
fn shadow_key_direction(
	camera: &Camera,
	lighting: &StudioLighting,
	use_all_lights: bool,
) -> crate::vlm::Vec3 {
	if !use_all_lights {
		return headlight_direction(camera);
	}
	match lighting.env.kind {
		super::EnvironmentLightType::Physical => {
			let sun = lighting.env.physical.sun_direction();
			crate::vlm::Vec3 {
				x: sun[0],
				y: sun[1],
				z: sun[2],
			}
		}
		super::EnvironmentLightType::Studio => {
			studio_rig_directions(camera, lighting.env.studio.follow_camera)[0]
		}
		// Pure IBL: the ground shadow follows the headlight branch the shader
		// takes when `directional_count == 0`.
		super::EnvironmentLightType::Image => headlight_direction(camera),
	}
}

/// Mean luminance (cd/m²) from the deepest HDR mip. Filtered RGB already
/// includes coverage. Fill uncovered pixels with a visible dome's luminance,
/// or normalize by subject coverage when only the transparent canvas shows.
fn meter_mean_luminance(texels: &[u8], dome_fill: f32) -> Option<f32> {
	let mut sum = 0.0_f64;
	let mut coverage = 0.0_f64;
	let mut count = 0_usize;
	for px in texels.as_chunks::<8>().0 {
		let r = F16::from_bits(u16::from_le_bytes([px[0], px[1]])).to_f32();
		let g = F16::from_bits(u16::from_le_bytes([px[2], px[3]])).to_f32();
		let b = F16::from_bits(u16::from_le_bytes([px[4], px[5]])).to_f32();
		let a = F16::from_bits(u16::from_le_bytes([px[6], px[7]])).to_f32();
		if r.is_finite() && g.is_finite() && b.is_finite() && a.is_finite() {
			count += 1;
			if a > 0.0 {
				coverage += f64::from(a.min(1.0));
				sum += f64::from(0.2126 * r + 0.7152 * g + 0.0722 * b);
			}
		}
	}
	let weight = if dome_fill.is_finite() && dome_fill > 0.0 {
		let count = count as f64;
		sum += (count - coverage) * f64::from(dome_fill);
		count
	} else {
		coverage
	};
	(weight > 0.0 && sum > 0.0).then(|| (sum / weight) as f32)
}

/// Reference reflectance for the auto-exposure meter — the mid-albedo the
/// exposure solver exposes to `AUTO_EXPOSURE_TARGET`.
const METER_ALBEDO: f32 = 0.35;
/// Rough mean of `N·L/π` over a lit model hemisphere (sun-key coverage).
const METER_DIRECT_SPREAD: f32 = 0.175;

/// Resolve scene-authored `DistantLight`s into GI directional entries.
/// The direction toward the light is the anchor node's +Z world axis —
/// pxr `UsdLux` lights emit along their local −Z (camera convention).
/// A resolved punctual point light ready for `SceneLights` slot packing.
pub(crate) struct ScenePointLight {
	position: [f32; 3],
	color: [f32; 3],
	/// Punctual intensity in candela-equivalent units.
	intensity: f32,
	radius: f32,
}

/// A resolved cone spot light ready for `SceneLights` slot packing.
pub(crate) struct SceneSpotLight {
	position: [f32; 3],
	color: [f32; 3],
	intensity: f32,
	radius: f32,
	/// World-space unit axis the cone emits along.
	direction: [f32; 3],
	cone_inner_cos: f32,
	cone_outer_cos: f32,
}

/// Scene-authored lights resolved to world-space punctual/directional
/// entries, collected once per `begin_scene`.
#[derive(Default)]
pub(crate) struct CollectedSceneLights {
	dir: Vec<super::gi::GiDirectionalLight>,
	point: Vec<ScenePointLight>,
	spot: Vec<SceneSpotLight>,
}

/// Resolve every scene-authored light into world-space packing records.
/// Lights anchored to a dangling node id drop out rather than guess.
fn collect_scene_lights(scene: &Scene) -> CollectedSceneLights {
	if scene.lights.is_empty() {
		return CollectedSceneLights::default();
	}
	let worlds = super::anim_scene::compute_scene_node_worlds(scene);
	let idx_by_id: HashMap<SceneNodeId, usize> = scene
		.nodes
		.iter()
		.enumerate()
		.map(|(i, node)| (node.id, i))
		.collect();
	let world_of = |node: &SceneNodeId| idx_by_id.get(node).map(|&i| worlds[i]);
	let mut collected = CollectedSceneLights::default();
	for light in &scene.lights {
		match light {
			SceneLight::Distant {
				node,
				color,
				intensity,
				..
			} => {
				let Some(direction) = world_of(node).and_then(|world| {
					world
						.transform_direction(Vec3 {
							x: 0.0,
							y: 0.0,
							z: 1.0,
						})
						.try_normalized()
				}) else {
					continue;
				};
				collected.dir.push(super::gi::GiDirectionalLight {
					direction: [direction.x, direction.y, direction.z],
					color: *color,
					intensity: *intensity,
				});
			}
			SceneLight::Point {
				node,
				color,
				intensity,
				radius,
				..
			} => {
				let Some(position) = world_of(node).map(|world| world.transform_point(Vec3::default()))
				else {
					continue;
				};
				collected.point.push(ScenePointLight {
					position: [position.x, position.y, position.z],
					color: *color,
					intensity: *intensity,
					radius: *radius,
				});
			}
			SceneLight::Spot {
				node,
				color,
				intensity,
				radius,
				cone_inner_rad,
				cone_outer_rad,
				..
			} => {
				let Some(world) = world_of(node) else {
					continue;
				};
				let position = world.transform_point(Vec3::default());
				let Some(axis) = world
					.transform_direction(Vec3 {
						x: 0.0,
						y: 0.0,
						z: -1.0,
					})
					.try_normalized()
				else {
					continue;
				};
				collected.spot.push(SceneSpotLight {
					position: [position.x, position.y, position.z],
					color: *color,
					intensity: *intensity,
					radius: *radius,
					direction: [axis.x, axis.y, axis.z],
					cone_inner_cos: cone_inner_rad.cos(),
					cone_outer_cos: cone_outer_rad.cos(),
				});
			}
			SceneLight::Dome { .. } => {}
		}
	}
	collected
}

fn build_glb_lights(
	config: &RendererConfig,
	camera: &Camera,
	bounds: super::Aabb,
	mode: GlbDisplayMode,
	lighting: &StudioLighting,
	scene_lights: &CollectedSceneLights,
) -> Result<([u8; SCENE_LIGHTS_SIZE], f32)> {
	let mut data = build_scene_lights(config);
	let eye = camera.position();
	let orientation = camera.transform();
	let right = orientation.right();
	let up = orientation.up();
	let front = -orientation.forward();
	let use_all = mode.is_lit() && effective_use_all_lights(mode, lighting);
	let studio_rig =
		lighting.env.kind == super::EnvironmentLightType::Studio && (use_all || lighting.env.show_dome);
	let image_median = lighting.image_dome.as_ref().map(|(_, median, _)| *median);
	let lum_scale = lighting.env.luminance_scale(image_median);
	// Estimated mean output luminance (cd/m²) driving auto-exposure; 0 for
	// display-space preview paths (Shaded clay, unlit inspection modes).
	let mut mean_luminance = 0.0_f32;
	let mut write = |offset: usize, values: &[f32]| {
		for (index, value) in values.iter().enumerate() {
			let offset = offset + index * 4;
			data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
		}
	};
	if studio_rig {
		let rig = &lighting.env.studio;
		let [key_dir, fill_dir, rim_dir] = studio_rig_directions(camera, rig.follow_camera);
		let lights = [
			(key_dir, rig.key, rig.key_color),
			(fill_dir, rig.fill, rig.fill_color),
			(rim_dir, rig.rim, rig.rim_color),
		];
		// Slots 5–7 retain lobe directions and colors when the surface uses the headlight.
		for (index, (direction, intensity, rgb)) in lights.into_iter().enumerate() {
			if !rgb.iter().all(|channel| (0.0..=1.0).contains(channel)) {
				return Err(Error::invalid_argument(
					"studio light RGB components must lie in 0..=1",
				));
			}
			let lobe_offset = (5 + index) * 32;
			write(lobe_offset, &[direction.x, direction.y, direction.z]);
			write(lobe_offset + 16, &rgb);
			if use_all {
				// Studio rig intensities are authored in lux, the same
				// directional-illuminance unit as the Physical sun.
				let offset = index * 32;
				write(offset, &[direction.x, direction.y, direction.z, intensity]);
				write(offset + 16, &rgb);
				mean_luminance += METER_ALBEDO * METER_DIRECT_SPREAD * intensity;
			}
		}
		// Lobe radiance is authored in cd/m²; the shader adds it inside
		// the normalized dome sample (pre `ambient_scale`), so convert to
		// the dome's texel unit here.
		write(
			SCENE_LIGHTS_LOBES_OFF,
			&[
				rig.key_lobe_intensity / lum_scale,
				rig.fill_lobe_intensity / lum_scale,
				rig.rim_lobe_intensity / lum_scale,
			],
		);
	}
	if use_all {
		write(
			SCENE_LIGHTS_AMBIENT_SCALE_OFF,
			&[lighting.env.intensity * lum_scale],
		);
		if lighting.environment_image().is_some() {
			mean_luminance +=
				METER_ALBEDO * lighting.env.intensity * lighting.env.dome_mean_luminance(image_median);
		}
		match lighting.env.kind {
			super::EnvironmentLightType::Studio => {
				data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
					.copy_from_slice(&3_i32.to_le_bytes());
			}
			super::EnvironmentLightType::Physical => {
				// The analytic sun is the key light: a world-anchored
				// directional driving the sharp shadow map and the GI bake.
				// A sun below the horizon contributes no direct light.
				let physical = &lighting.env.physical;
				let sun = physical.sun_direction();
				let intensity = if physical.sun_elevation_degrees > 0.0 {
					physical.sun_intensity
				} else {
					0.0
				};
				write(0, &[sun[0], sun[1], sun[2], intensity]);
				write(16, &[1.0, 0.96, 0.88]);
				data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
					.copy_from_slice(&1_i32.to_le_bytes());
				mean_luminance += METER_ALBEDO * METER_DIRECT_SPREAD * intensity;
			}
			super::EnvironmentLightType::Image => {
				// Pure IBL for PBR materials. Keep the headlight direction for
				// shadow projection and the Shaded mode's camera light.
				let head_dir = headlight_direction(camera);
				write(0, &[head_dir.x, head_dir.y, head_dir.z, 2.6]);
				write(16, &[1.0, 1.0, 1.0]);
				data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
					.copy_from_slice(&0_i32.to_le_bytes());
			}
		}
		// Scene-authored DistantLights fill the remaining directional slots
		// (8 total) behind the environment rig and feed the GI bake through
		// the same packed buffer. Packed directly — `write`'s borrow must
		// not overlap these accesses.
		let mut dir_count = i32::from_le_bytes(
			data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
				.try_into()
				.unwrap(),
		) as usize;
		for light in &scene_lights.dir {
			if dir_count >= 8 {
				break;
			}
			let offset = dir_count * 32;
			for (i, value) in light
				.direction
				.iter()
				.copied()
				.chain([light.intensity])
				.enumerate()
			{
				data[offset + i * 4..offset + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
			}
			for (i, value) in light.color.iter().enumerate() {
				data[offset + 16 + i * 4..offset + 20 + i * 4].copy_from_slice(&value.to_le_bytes());
			}
			dir_count += 1;
			mean_luminance += METER_ALBEDO * METER_DIRECT_SPREAD * light.intensity;
		}
		data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
			.copy_from_slice(&(dir_count as i32).to_le_bytes());
		// Authored punctual lights take the front of the point/spot
		// sections; per-frame emissive proxies fill the remaining point
		// slots (the render path reads this count as its base index).
		for (idx, light) in scene_lights
			.point
			.iter()
			.take(MAX_SCENE_POINT_LIGHTS)
			.enumerate()
		{
			let base = SCENE_LIGHTS_POINT_OFF + idx * 32;
			for (i, value) in [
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
				data[base + i * 4..base + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
			}
		}
		data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4].copy_from_slice(
			&(scene_lights.point.len().min(MAX_SCENE_POINT_LIGHTS) as i32).to_le_bytes(),
		);
		for (idx, light) in scene_lights
			.spot
			.iter()
			.take(MAX_SCENE_SPOT_LIGHTS)
			.enumerate()
		{
			let base = SCENE_LIGHTS_SPOT_OFF + idx * 64;
			for (i, value) in [
				light.position[0],
				light.position[1],
				light.position[2],
				light.intensity,
				light.color[0],
				light.color[1],
				light.color[2],
				light.radius,
				light.direction[0],
				light.direction[1],
				light.direction[2],
				light.cone_inner_cos,
				light.cone_outer_cos,
			]
			.into_iter()
			.enumerate()
			{
				data[base + i * 4..base + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
			}
		}
		data[SCENE_LIGHTS_SPOT_COUNT_OFF..SCENE_LIGHTS_SPOT_COUNT_OFF + 4]
			.copy_from_slice(&(scene_lights.spot.len().min(MAX_SCENE_SPOT_LIGHTS) as i32).to_le_bytes());
		data[SCENE_LIGHTS_USE_IBL_OFF..SCENE_LIGHTS_USE_IBL_OFF + 4]
			.copy_from_slice(&i32::from(lighting.environment_image().is_some()).to_le_bytes());
	} else if mode == GlbDisplayMode::Shaded {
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
		// Shaded mode while `directional_count = 0` selects the
		// camera headlight branch in `surface.frag.slang`.
		let head_dir = headlight_direction(camera);
		write(0, &[head_dir.x, head_dir.y, head_dir.z, 2.6]);
		write(16, &[1.0, 1.0, 1.0]);
		write(SCENE_LIGHTS_POINT_OFF, &[key.x, key.y, key.z, 1.0]);
		data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
			.copy_from_slice(&0_i32.to_le_bytes());
		data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
			.copy_from_slice(&1_i32.to_le_bytes());
	} else if mode.is_pbr() {
		// PBR with `L` (Use All Lights) off: single neutral directional
		// camera headlight with mild ambient and no IBL/fill/rim.
		let head_dir = headlight_direction(camera);
		write(0, &[head_dir.x, head_dir.y, head_dir.z, 2.6 * 1000.0]);
		write(16, &[1.0, 1.0, 1.0]);
		write(SCENE_LIGHTS_AMBIENT_SCALE_OFF, &[0.25]);
		data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
			.copy_from_slice(&1_i32.to_le_bytes());
		data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
			.copy_from_slice(&0_i32.to_le_bytes());
		data[SCENE_LIGHTS_USE_IBL_OFF..SCENE_LIGHTS_USE_IBL_OFF + 4]
			.copy_from_slice(&0_i32.to_le_bytes());
		mean_luminance = METER_ALBEDO * (0.25 + 2.6 * 1000.0 * METER_DIRECT_SPREAD);
	}
	let env_params = [
		lighting.env.rotation_degrees.to_radians(),
		lighting.env.blur.clamp(0.0, 1.0),
		lighting.env.intensity * lum_scale,
		// Unlit display scale — patched to `1/auto_exposure` by the
		// caller once the exposure factor is known.
		1.0,
	];
	for (index, value) in env_params.iter().enumerate() {
		let offset = SCENE_LIGHTS_ENV_PARAMS_OFF + index * 4;
		data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
	}
	// The Physical sun disk is display-only — the post pass composites it
	// analytically (UE's SkyAtmosphere likewise excludes the disk from the
	// captured sky) so specular dome sampling cannot hit it as single-texel
	// fireflies. Packed whenever the dome can show, not just under `L`.
	if lighting.env.kind == super::EnvironmentLightType::Physical {
		let physical = &lighting.env.physical;
		let radius = (physical.sun_angular_diameter_degrees * 0.5)
			.max(0.0)
			.to_radians();
		let omega = std::f32::consts::PI * radius * radius;
		// Same normalization the bake used: illuminance / (ω · zenith×1000),
		// then displayed scale (env.intensity × luminance_scale).
		let disk_lum = (physical.sun_intensity / (omega * lum_scale)).min(65504.0) * env_params[2];
		let sun = physical.sun_direction();
		let radius_out = if physical.sun_elevation_degrees > 0.0 {
			radius
		} else {
			0.0
		};
		for (bytes, value) in data[SCENE_LIGHTS_SUN_DISK_OFF..SCENE_LIGHTS_SUN_DISK_OFF + 16]
			.as_chunks_mut::<4>()
			.0
			.iter_mut()
			.zip([sun[0], sun[1], sun[2], radius_out])
		{
			bytes.copy_from_slice(&value.to_le_bytes());
		}
		for (bytes, value) in data[SCENE_LIGHTS_SUN_DISK_RGB_OFF..SCENE_LIGHTS_SUN_DISK_RGB_OFF + 16]
			.as_chunks_mut::<4>()
			.0
			.iter_mut()
			.zip([disk_lum, disk_lum * 0.94, disk_lum * 0.86, 0.0])
		{
			bytes.copy_from_slice(&value.to_le_bytes());
		}
	}
	Ok((data, mean_luminance))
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
	let mut out = Vec::with_capacity(mesh.vertices.len() * VERTEX_STRIDE);
	for vertex in &mesh.vertices {
		pack_mesh_vertex(&mut out, vertex, vertex.uv);
	}
	out
}

fn pack_mesh_vertex(out: &mut Vec<u8>, v: &MeshVertex, uv1: crate::vlm::Vec2) {
	for value in [
		v.position.x,
		v.position.y,
		v.position.z,
		v.normal.x,
		v.normal.y,
		v.normal.z,
		v.uv.x,
		v.uv.y,
		v.color.x,
		v.color.y,
		v.color.z,
		v.color.w,
		uv1.x,
		uv1.y,
	] {
		out.extend_from_slice(&value.to_le_bytes());
	}
}

/// Byte stride of one `SceneNodeRecord` in the compute input table: three
/// affine column vectors plus a `uint4` holding the parent index.
const SCENE_NODE_STRIDE: usize = 64;
/// Sentinel parent link marking a root node in the node table.
const SCENE_NODE_NONE: u32 = u32::MAX;

fn pack_scene_node(out: &mut Vec<u8>, local: &Mat4, parent: u32, depth: u32) {
	let start = out.len();
	out.reserve(SCENE_NODE_STRIDE);
	for axis in 0..3 {
		for row in &local.m {
			out.extend_from_slice(&row[axis].to_le_bytes());
		}
	}
	out.extend_from_slice(&parent.to_le_bytes());
	out.extend_from_slice(&depth.to_le_bytes());
	out.extend_from_slice(&[0; 8]);
	debug_assert_eq!(out.len() - start, SCENE_NODE_STRIDE);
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

/// Byte stride of one `SkinVertexRecord` in `scene_skinning.comp.slang` (48 bytes).
const SKIN_RECORD_STRIDE: usize = 48;
/// Bit 0 in `SkinVertexRecord::flags`: transform tangent xyz preserving handedness w.
const SKIN_FLAG_TANGENTS: u32 = 1;

#[derive(Clone)]
struct SceneMeshBuffers {
	vertices: Rc<MeshBuffer>,
	indices: Rc<MeshBuffer>,
	skin_records: Option<Rc<MeshBuffer>>,
}

/// Mesh-local geometric summary precomputed once in [`PackedSceneGeometry::compile`]
/// so [`PackedSceneGeometry::prepare`] transforms bounds and surface metadata in
/// O(1) per draw instead of re-scanning every vertex and triangle on each transform edit.
#[derive(Clone, Copy)]
struct LocalMeshSummary {
	vertex_bounds: Aabb,
	tri_bounds: Aabb,
	centroid: crate::vlm::Vec3,
	area: f32,
	weighted_normal: crate::vlm::Vec3,
}

impl LocalMeshSummary {
	fn empty() -> Self {
		let empty = unbounded_accumulator();
		Self {
			vertex_bounds: empty,
			tri_bounds: empty,
			centroid: Vec3::default(),
			area: 0.0,
			weighted_normal: Vec3::default(),
		}
	}

	fn from_mesh(mesh: &MeshData) -> Self {
		let mut vertex_bounds = unbounded_accumulator();
		for vertex in &mesh.vertices {
			include_point(&mut vertex_bounds, vertex.position);
		}
		let mut tri_bounds = unbounded_accumulator();
		let mut area = 0.0_f32;
		let mut weighted_pos = Vec3::default();
		let mut weighted_normal = Vec3::default();
		for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
			let p0 = mesh.vertices[a as usize].position;
			let p1 = mesh.vertices[b as usize].position;
			let p2 = mesh.vertices[c as usize].position;
			include_point(&mut tri_bounds, p0);
			include_point(&mut tri_bounds, p1);
			include_point(&mut tri_bounds, p2);
			let cross = (p1 - p0).cross(p2 - p0);
			let tri_area = 0.5 * cross.length();
			if tri_area.is_finite() && tri_area > 0.0 {
				area += tri_area;
				weighted_pos += (p0 + p1 + p2) * (tri_area / 3.0);
				weighted_normal += cross * 0.5;
			}
		}
		let center = if tri_bounds.min.x.is_finite() {
			tri_bounds.min * 0.5 + tri_bounds.max * 0.5
		} else {
			Vec3::default()
		};
		Self {
			vertex_bounds,
			tri_bounds,
			centroid: if area > 1e-12 {
				weighted_pos * (1.0 / area)
			} else {
				center
			},
			area,
			weighted_normal,
		}
	}

	fn world_meta(
		&self,
		world: &Mat4,
		normal_matrix: &crate::vlm::Mat3,
		det: f32,
		reflected: bool,
	) -> PacketSurfaceMeta {
		let bounds = transform_aabb(self.tri_bounds, world);
		let center = if bounds.min.x.is_finite() {
			bounds.min * 0.5 + bounds.max * 0.5
		} else {
			Vec3::default()
		};
		let area_scale = det.abs().powf(2.0 / 3.0);
		let area = self.area * area_scale;
		// Cofactor(L) = det(L) * L^{-T}; transforming the local area-weighted normal
		// by `normal_matrix` (and matching winding sign on reflection) yields the
		// exact world-space area-weighted normal direction in O(1).
		let wn = self.weighted_normal * *normal_matrix;
		let oriented = if (det < 0.0) ^ reflected { -wn } else { wn };
		PacketSurfaceMeta {
			center,
			centroid: if self.area > 1e-12 {
				world.transform_point(self.centroid)
			} else {
				center
			},
			area,
			radius: if bounds.min.x.is_finite() {
				((bounds.max - bounds.min).length() * 0.5).max(1e-4)
			} else {
				1e-4
			},
			mean_normal: oriented.try_normalized().unwrap_or_default(),
		}
	}
}

struct MeshRange {
	start: u32,
	count: u32,
	summary: LocalMeshSummary,
}

/// Mesh-local streams, shared by all instances and display modes of an asset.
pub(super) struct PackedSceneGeometry {
	vertices: Vec<u8>,
	/// The second half of the GLB triangle stream reverses winding for reflections.
	triangles: Vec<u8>,
	/// Packed 48-byte `SkinVertexRecord` entries for every skinned mesh vertex.
	skin_records: Vec<u8>,
	/// Mesh IDs whose vertices are deformed on GPU by `scene_skinning.comp`.
	skinned_meshes: HashSet<SceneMeshId>,
	index_count: u32,
	ranges: HashMap<SceneMeshId, MeshRange>,
	wire: OnceCell<Vec<u8>>,
	vertex_buffer: OnceCell<Rc<MeshBuffer>>,
	triangle_buffer: OnceCell<Rc<MeshBuffer>>,
	wire_buffer: OnceCell<Rc<MeshBuffer>>,
	skin_records_buffer: OnceCell<Rc<MeshBuffer>>,
	fingerprint: OnceCell<u64>,
	tangents: bool,
}

pub(super) struct PreparedSceneGeometry {
	/// Per-node table consumed by the scene-transform compute pass:
	/// `SCENE_NODE_STRIDE` bytes per scene node in `scene.nodes` order.
	nodes: Vec<u8>,
	/// Maximum hierarchy depth across all nodes (`0` = flat scene).
	max_depth: u32,
	packets: Vec<PreparedSceneDraw>,
	packet_meta: Vec<PacketSurfaceMeta>,
	bounds: Aabb,
}

struct PreparedSceneDraw {
	node_index: usize,
	packet: SceneDrawPacket,
	world: Mat4,
	world_to_mesh: Mat4,
	local_center: [f32; 3],
	local_radius: f32,
}

impl PackedSceneGeometry {
	pub(super) fn compile(
		scene: &Scene,
		shading: Option<&[GlbMeshShading]>,
		animation: Option<&super::SceneAnimation>,
	) -> Result<Self> {
		super::validate_scene(scene)?;
		let visible_meshes = shading.is_none().then(|| {
			let nodes = scene.nodes.iter().map(|node| (node.id, node)).collect();
			scene
				.nodes
				.iter()
				.filter(|node| node.mesh.0 != 0 && is_visible(node, &nodes))
				.map(|node| node.mesh)
				.collect::<HashSet<_>>()
		});
		// Map mesh_index -> (skin_idx, palette_base, palette_len) using the exact
		// deterministic running joint offset shared with `SceneAnimation::update_gpu_skin_palettes`.
		let mut skin_by_mesh: HashMap<usize, (usize, u32, u32)> = HashMap::new();
		if let Some(anim) = animation {
			let mut running_base = 0u32;
			for (skin_idx, skin) in anim.skins.iter().enumerate() {
				let Some(skel) = anim.skeletons.get(skin.binding.skeleton_index) else {
					continue;
				};
				let joint_count = u32::try_from(skel.skeleton.joint_count())
					.map_err(|_| Error::out_of_range("skeleton joint count exceeds u32"))?;
				skin_by_mesh.insert(skin.mesh_index, (skin_idx, running_base, joint_count));
				running_base = running_base
					.checked_add(joint_count)
					.ok_or_else(|| Error::out_of_range("scene skinning palette exceeds u32"))?;
			}
		}
		let mut vertices = Vec::new();
		let mut triangles = Vec::new();
		let mut skin_records = Vec::new();
		let mut skinned_meshes = HashSet::new();
		let mut ranges = HashMap::new();
		let mut index_count = 0u32;
		for mesh in &scene.meshes {
			if visible_meshes
				.as_ref()
				.is_some_and(|ids| !ids.contains(&mesh.id))
			{
				ranges.insert(
					mesh.id,
					MeshRange {
						start: index_count,
						count: 0,
						summary: LocalMeshSummary::empty(),
					},
				);
				continue;
			}
			let summary = LocalMeshSummary::from_mesh(&mesh.data);
			let base = u32::try_from(vertices.len() / VERTEX_STRIDE)
				.map_err(|_| Error::out_of_range("scene vertex count exceeds u32"))?;
			let mesh_idx = mesh.id.0 as usize - 1;
			let row = shading.and_then(|rows| rows.get(mesh_idx));
			let active_skin =
				skin_by_mesh
					.get(&mesh_idx)
					.and_then(|&(skin_idx, palette_base, palette_len)| {
						let skin = animation?.skins.get(skin_idx)?;
						(skin.bind_positions.len() == mesh.data.vertices.len()
							&& skin.bind_normals.len() == mesh.data.vertices.len()
							&& skin.binding.influences.len() == mesh.data.vertices.len()
							&& palette_len > 0)
							.then_some((skin, palette_base, palette_len))
					});
			let skin_has_tangents = active_skin.is_some_and(|(skin, _, _)| {
				skin.bind_tangents.is_some() && row.is_some_and(|r| r.tangents.is_some())
			});
			if let Some((skin, palette_base, palette_len)) = active_skin {
				skinned_meshes.insert(mesh.id);
				skin_records.reserve(mesh.data.vertices.len() * SKIN_RECORD_STRIDE);
				let flags = if skin_has_tangents {
					SKIN_FLAG_TANGENTS
				} else {
					0
				};
				for (index, inf) in skin.binding.influences.iter().enumerate() {
					let dst_vertex = base
						.checked_add(
							u32::try_from(index)
								.map_err(|_| Error::out_of_range("skinned vertex index exceeds u32"))?,
						)
						.ok_or_else(|| Error::out_of_range("skinned vertex index exceeds u32"))?;
					skin_records.extend_from_slice(&dst_vertex.to_le_bytes());
					skin_records.extend_from_slice(&palette_base.to_le_bytes());
					skin_records.extend_from_slice(&palette_len.to_le_bytes());
					skin_records.extend_from_slice(&flags.to_le_bytes());
					for &joint in &inf.joints {
						skin_records.extend_from_slice(&u32::from(joint).to_le_bytes());
					}
					for &weight in &inf.weights {
						skin_records.extend_from_slice(&weight.to_le_bytes());
					}
				}
			}
			for (index, vertex) in mesh.data.vertices.iter().enumerate() {
				let mut vertex = *vertex;
				if let Some((skin, _, _)) = active_skin {
					// Always store immutable bind-pose attributes so GPU skinning
					// never double-transforms CPU-deformed vertices.
					vertex.position = skin.bind_positions[index];
					vertex.normal = skin.bind_normals[index];
				}
				if shading.is_some() {
					vertex.color = active_skin
						.and_then(|(skin, _, _)| skin.bind_tangents.as_ref())
						.filter(|_| skin_has_tangents)
						.and_then(|values| values.get(index))
						.or_else(|| {
							row
								.and_then(|row| row.tangents.as_ref())
								.and_then(|values| values.get(index))
						})
						.copied()
						.unwrap_or_default();
					if row.is_some_and(|row| !row.has_normals) {
						vertex.normal = Vec3::default();
					}
				}
				let uv1 = row
					.and_then(|row| row.uv1.as_ref())
					.and_then(|uvs| uvs.get(index))
					.copied()
					.unwrap_or(vertex.uv);
				pack_mesh_vertex(&mut vertices, &vertex, uv1);
			}
			let count = u32::try_from(mesh.data.indices.len())
				.map_err(|_| Error::out_of_range("scene mesh index count exceeds u32"))?;
			ranges.insert(
				mesh.id,
				MeshRange {
					start: index_count,
					count,
					summary,
				},
			);
			index_count = index_count
				.checked_add(count)
				.ok_or_else(|| Error::out_of_range("scene index count exceeds u32"))?;
			for &index in &mesh.data.indices {
				let index = base
					.checked_add(index)
					.ok_or_else(|| Error::out_of_range("scene vertex index exceeds u32"))?;
				triangles.extend_from_slice(&index.to_le_bytes());
			}
		}
		if shading.is_some() {
			index_count
				.checked_mul(2)
				.ok_or_else(|| Error::out_of_range("scene reflected index stream exceeds u32"))?;
			let canonical = triangles.len();
			triangles.reserve(canonical);
			for start in (0..canonical).step_by(12) {
				triangles.extend_from_within(start..start + 4);
				triangles.extend_from_within(start + 8..start + 12);
				triangles.extend_from_within(start + 4..start + 8);
			}
		}
		Ok(Self {
			vertices,
			triangles,
			skin_records,
			skinned_meshes,
			index_count,
			ranges,
			wire: OnceCell::new(),
			vertex_buffer: OnceCell::new(),
			triangle_buffer: OnceCell::new(),
			wire_buffer: OnceCell::new(),
			skin_records_buffer: OnceCell::new(),
			fingerprint: OnceCell::new(),
			tangents: shading.is_some(),
		})
	}

	pub(super) fn prepare(&self, scene: &Scene) -> Result<PreparedSceneGeometry> {
		validate_scene_graph(scene, |id| self.ranges.contains_key(&id))?;
		// The compute pass indexes the table by `scene.nodes` position, so every
		// node — mesh-bearing or transform-only — occupies one record.
		let node_count = scene.nodes.len();
		let index_of: HashMap<_, _> = scene
			.nodes
			.iter()
			.enumerate()
			.map(|(index, node)| {
				u32::try_from(index)
					.map(|index| (node.id, index))
					.map_err(|_| Error::out_of_range("scene node index exceeds u32"))
			})
			.collect::<Result<_>>()?;
		let mut parent_indices: Vec<Option<usize>> = Vec::with_capacity(node_count);
		let mut parent_u32s: Vec<u32> = Vec::with_capacity(node_count);
		let mut local_matrices: Vec<Mat4> = Vec::with_capacity(node_count);
		for node in &scene.nodes {
			let parent = if node.parent.0 == 0 {
				parent_indices.push(None);
				SCENE_NODE_NONE
			} else {
				let p = index_of[&node.parent];
				parent_indices.push(Some(p as usize));
				p
			};
			parent_u32s.push(parent);
			local_matrices.push(node.local_transform.get_matrix());
		}
		// Resolve world matrices, effective visibility, and topological hierarchy
		// depth once in O(N) via memoization (handles arbitrary parent ordering).
		let mut world_cache: Vec<Option<Mat4>> = vec![None; node_count];
		let mut vis_cache: Vec<Option<bool>> = vec![None; node_count];
		let mut depth_cache: Vec<u32> = vec![0; node_count];
		let mut max_depth = 0u32;
		let mut stack: Vec<usize> = Vec::new();
		for start in 0..node_count {
			if world_cache[start].is_some() {
				continue;
			}
			let mut cur = start;
			while world_cache[cur].is_none() {
				stack.push(cur);
				match parent_indices[cur] {
					Some(p) if world_cache[p].is_none() => cur = p,
					_ => break,
				}
			}
			while let Some(idx) = stack.pop() {
				let (world, vis, depth) = match parent_indices[idx] {
					Some(p) => (
						local_matrices[idx] * world_cache[p].expect("parent world resolved"),
						scene.nodes[idx].visible && vis_cache[p].expect("parent visibility resolved"),
						depth_cache[p].saturating_add(1),
					),
					None => (local_matrices[idx], scene.nodes[idx].visible, 0),
				};
				world_cache[idx] = Some(world);
				vis_cache[idx] = Some(vis);
				depth_cache[idx] = depth;
				max_depth = max_depth.max(depth);
			}
		}
		let mut node_table = Vec::with_capacity(node_count * SCENE_NODE_STRIDE);
		for idx in 0..node_count {
			pack_scene_node(
				&mut node_table,
				&local_matrices[idx],
				parent_u32s[idx],
				depth_cache[idx],
			);
		}
		let mut packets = Vec::new();
		let mut packet_meta = Vec::new();
		let mut bounds = unbounded_accumulator();
		for (node_index, node) in scene.nodes.iter().enumerate() {
			let Some(range) = self.ranges.get(&node.mesh) else {
				continue;
			};
			if range.count == 0 || !vis_cache[node_index].unwrap_or(false) {
				continue;
			}
			let world = world_cache[node_index].expect("node world resolved");
			let normal = world
				.try_normal_matrix(crate::vlm::INVERSE_TOLERANCE)
				.ok_or_else(|| Error::invalid_argument("render::Scene world transform is singular"))?;
			let det = world.linear_part().determinant();
			let reflected = self.tangents && det < 0.0;
			let world_vbounds = transform_aabb(range.summary.vertex_bounds, &world);
			if world_vbounds.min.x.is_finite() {
				include_point(&mut bounds, world_vbounds.min);
				include_point(&mut bounds, world_vbounds.max);
			}
			let tb = range.summary.tri_bounds;
			let (local_center, local_radius) = if tb.min.x.is_finite() {
				let c = tb.min * 0.5 + tb.max * 0.5;
				let r = ((tb.max - tb.min).length() * 0.5).max(1e-4);
				([c.x, c.y, c.z], r)
			} else {
				([0.0; 3], 1e-4)
			};
			packet_meta.push(range.summary.world_meta(&world, &normal, det, reflected));
			packets.push(PreparedSceneDraw {
				node_index,
				packet: SceneDrawPacket {
					index_start: range.start + if reflected { self.index_count } else { 0 },
					index_count: range.count,
					material_id: node.material,
				},
				world,
				world_to_mesh: Mat4::new_from_affine(normal.transpose(), Vec3::default()),
				local_center,
				local_radius,
			});
		}
		Ok(PreparedSceneGeometry {
			nodes: node_table,
			max_depth,
			packets,
			packet_meta,
			bounds,
		})
	}

	fn indices(&self, wireframe: bool) -> &[u8] {
		if !wireframe {
			return &self.triangles;
		}
		self.wire.get_or_init(|| {
			let canonical = &self.triangles[..self.index_count as usize * 4];
			let mut wire = Vec::with_capacity(canonical.len() * 2);
			for triangle in canonical.as_chunks::<12>().0 {
				let (a, rest) = triangle.split_at(4);
				let (b, c) = rest.split_at(4);
				for index in [a, b, b, c, c, a] {
					wire.extend_from_slice(index);
				}
			}
			wire
		})
	}

	fn skin_record_count(&self) -> u32 {
		(self.skin_records.len() / SKIN_RECORD_STRIDE) as u32
	}

	fn is_skinned_mesh(&self, mesh_id: SceneMeshId) -> bool {
		self.skinned_meshes.contains(&mesh_id)
	}

	fn gpu_buffers(&self, runtime: &RuntimeHandle, wireframe: bool) -> Result<SceneMeshBuffers> {
		let index_cell = if wireframe {
			&self.wire_buffer
		} else {
			&self.triangle_buffer
		};
		let has_skins = !self.skin_records.is_empty();
		let need_v = self.vertex_buffer.get().is_none();
		let need_i = index_cell.get().is_none();
		let need_s = has_skins && self.skin_records_buffer.get().is_none();
		if need_v || need_i || need_s {
			let mut batch: Vec<(&[u8], vk::BufferUsageFlags)> = Vec::with_capacity(3);
			if need_v {
				let v_usage = if has_skins {
					vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT
						| vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT
						| vk::BufferUsageFlagBits::TRANSFER_SRC_BIT
				} else {
					vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT
				};
				batch.push((&self.vertices, v_usage));
			}
			if need_i {
				batch.push((
					self.indices(wireframe),
					vk::BufferUsageFlagBits::INDEX_BUFFER_BIT,
				));
			}
			if need_s {
				batch.push((
					&self.skin_records,
					vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
				));
			}
			let mut uploaded = runtime.upload_static_mesh_buffers(&batch)?.into_iter();
			if need_v && let Some(vb) = uploaded.next() {
				let _ = self.vertex_buffer.set(vb);
			}
			if need_i && let Some(ib) = uploaded.next() {
				let _ = index_cell.set(ib);
			}
			if need_s && let Some(sb) = uploaded.next() {
				let _ = self.skin_records_buffer.set(sb);
			}
		}
		Ok(SceneMeshBuffers {
			vertices: self
				.vertex_buffer
				.get()
				.expect("vertex buffer populated")
				.clone(),
			indices: index_cell.get().expect("index buffer populated").clone(),
			skin_records: self.skin_records_buffer.get().cloned(),
		})
	}

	fn fingerprint(&self) -> u64 {
		*self.fingerprint.get_or_init(|| {
			let mut hash = DefaultHasher::new();
			hash.write(&self.vertices);
			hash.write(&self.triangles);
			hash.write(&self.skin_records);
			hash.finish()
		})
	}
}

fn include_point(bounds: &mut Aabb, point: Vec3) {
	bounds.min.x = bounds.min.x.min(point.x);
	bounds.min.y = bounds.min.y.min(point.y);
	bounds.min.z = bounds.min.z.min(point.z);
	bounds.max.x = bounds.max.x.max(point.x);
	bounds.max.y = bounds.max.y.max(point.y);
	bounds.max.z = bounds.max.z.max(point.z);
}

fn unbounded_accumulator() -> Aabb {
	let splat = |v| Vec3 { x: v, y: v, z: v };
	Aabb {
		min: splat(f32::INFINITY),
		max: splat(f32::NEG_INFINITY),
	}
}

/// Transform an axis-aligned bounding box by an affine row-vector `Mat4`
/// (Arvo 1990) in O(1) — 9 multiply-adds instead of scanning every mesh vertex.
fn transform_aabb(aabb: Aabb, world: &Mat4) -> Aabb {
	if !aabb.min.x.is_finite() {
		return aabb;
	}
	let center = (aabb.min + aabb.max) * 0.5;
	let half = (aabb.max - aabb.min) * 0.5;
	let wc = world.transform_point(center);
	let ex =
		world.m[0][0].abs() * half.x + world.m[1][0].abs() * half.y + world.m[2][0].abs() * half.z;
	let ey =
		world.m[0][1].abs() * half.x + world.m[1][1].abs() * half.y + world.m[2][1].abs() * half.z;
	let ez =
		world.m[0][2].abs() * half.x + world.m[1][2].abs() * half.y + world.m[2][2].abs() * half.z;
	let e = Vec3 {
		x: ex,
		y: ey,
		z: ez,
	};
	Aabb {
		min: wc - e,
		max: wc + e,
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
	/// has a graphics queue, graphics pipelines and per-slot render targets are
	/// allocated. Mesh buffers are allocated when first needed.
	///
	/// # Errors
	///
	/// Returns an error for zero extent, zero or >4 target slots, invalid
	/// light/color config, a missing graphics queue when mesh capacity is
	/// requested, or device allocation failure.
	pub fn new(runtime: &'runtime Runtime, config: RendererConfig) -> Result<Self> {
		Self::new_with_readback(runtime, config, true)
	}

	/// Create a renderer for interactive GPU-presented viewports that never
	/// read full-resolution RGBA8 color frames back to host memory.
	#[cfg(feature = "viewer")]
	pub(crate) fn new_viewport(runtime: &'runtime Runtime, config: RendererConfig) -> Result<Self> {
		Self::new_with_readback(runtime, config, false)
	}

	fn new_with_readback(
		runtime: &'runtime Runtime,
		config: RendererConfig,
		color_readback: bool,
	) -> Result<Self> {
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
			surface_cull_pipeline,
			surface_mrt_pipelines,
			scene_shadow_pipeline,
			scene_shadow_opaque_pipeline,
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
			transform_descriptors,
			transform_pipeline,
			skinning_descriptors,
			skinning_pipeline,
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
			let surface_descriptors = handle
				.create_surface_descriptor_arena(surface_layouts.scene_layout, config.target_slot_count)?;
			let surface = handle.create_surface_pipeline(surface_layouts.scene_layout)?;
			// The blend pipeline reuses the opaque pipeline's layout.
			let surface_blend = handle.create_surface_blend_pipeline(surface.layout())?;
			let surface_cull = handle.create_surface_cull_pipeline(surface.layout())?;
			let surface_mrt = handle.create_surface_mrt_pipelines(surface.layout())?;
			let surface_wire = handle.create_surface_wire_pipeline(surface.layout())?;
			let scene_shadow = handle.create_scene_shadow_pipeline(surface.layout())?;
			let scene_shadow_opaque = handle.create_scene_shadow_opaque_pipeline(surface.layout())?;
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
			let (transform_descriptors, transform_pipeline) =
				handle.create_scene_transform(config.target_slot_count)?;
			let (skinning_descriptors, skinning_pipeline) =
				handle.create_scene_skinning(config.target_slot_count)?;
			(
				Some(vcl),
				Some(fc),
				Some(unlit),
				Some(unlit_descriptors),
				Some(unlit_layouts),
				Some(surface),
				Some(surface_wire),
				Some(surface_blend),
				Some(surface_cull),
				Some(surface_mrt),
				Some(scene_shadow),
				Some(scene_shadow_opaque),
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
				Some(transform_descriptors),
				Some(Arc::new(transform_pipeline)),
				Some(skinning_descriptors),
				Some(Arc::new(skinning_pipeline)),
			)
		} else {
			(
				None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
				None, None, None, None, None, None, None, None, None, None, None,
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
				pipelines: RefCell::new(HashMap::new()),
			}))
		})()?;
		let white_texture = mesh_enabled
			.then(|| texture_from_rgba8_on(runtime, &[255, 255, 255, 255], 1, 1))
			.transpose()?;
		let dummy_depth = mesh_enabled
			.then(|| handle.create_depth_fallback_attachment())
			.transpose()?;
		let supports_indirect_cull = mesh_enabled && handle.supports_indirect_cull();
		let (hiz_descriptors, hiz_pipeline) = if mesh_enabled {
			let (hd, hp) = handle.create_scene_hiz(config.target_slot_count)?;
			(Some(hd), Some(hp))
		} else {
			(None, None)
		};
		let (cull_descriptors, cull_pipeline) = if supports_indirect_cull {
			let (cd, cp) = handle.create_scene_cull(config.target_slot_count)?;
			(Some(cd), Some(cp))
		} else {
			(None, None)
		};
		let (post_compute_descriptors, post_compute_pipelines) = if let Some(layouts) = &surface_layouts
		{
			let (pcd, pcp) =
				handle.create_scene_post_compute(layouts.scene_layout, config.target_slot_count)?;
			(Some(pcd), Some(pcp))
		} else {
			(None, None)
		};
		let (
			exposure_descriptors,
			exposure_hist_pipeline,
			exposure_adapt_pipeline,
			exposure_adapt_set,
			exposure_hist_buf,
			exposure_state_buf,
		) = if mesh_enabled {
			let (ed, hp, ap) = handle.create_scene_exposure(config.target_slot_count)?;
			let hist_buf = handle.allocate_device_local_mesh_buffer(
				256 * 4,
				vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT | vk::BufferUsageFlagBits::TRANSFER_DST_BIT,
			)?;
			let state_buf =
				handle.allocate_mesh_buffer(32, vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT)?;
			let mut init_state = [0u8; 32];
			init_state[0..4].copy_from_slice(&1.0_f32.to_le_bytes());
			init_state[12..16].copy_from_slice(&1.0_f32.to_le_bytes());
			init_state[16..20].copy_from_slice(&1.0_f32.to_le_bytes());
			state_buf.write_and_flush(&init_state)?;
			let adapt_set = ed.write_adapt(hist_buf.raw(), state_buf.raw())?;
			(
				Some(ed),
				Some(hp),
				Some(ap),
				adapt_set,
				Some(hist_buf),
				Some(state_buf),
			)
		} else {
			(None, None, None, vk::DescriptorSet::default(), None, None)
		};
		// Zeroed fallback bound to `env_sh` when no convolved dome is active —
		// the `env_ibl` flag gates reads, but the descriptor must stay valid.
		let env_sh_zero = mesh_enabled
			.then(|| -> Result<MeshBuffer> {
				let buf = handle.allocate_mesh_buffer(
					crate::runtime::ENV_SH_RESULT_SIZE as usize,
					vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
				)?;
				buf.write_and_flush(&[0u8; 144])?;
				Ok(buf)
			})
			.transpose()?;

		let mut slots = Vec::with_capacity(config.target_slot_count as usize);
		for slot_index in 0..config.target_slot_count {
			let graphics = if mesh_enabled {
				let target = handle.allocate_render_target_with_readback(
					config.width,
					config.height,
					color_readback,
				)?;
				let scene_uniform = handle.allocate_mesh_buffer(
					SCENE_LIGHTS_SIZE,
					vk::BufferUsageFlagBits::UNIFORM_BUFFER_BIT,
				)?;
				let exposure_raw = exposure_state_buf
					.as_ref()
					.expect("exposure state buffer allocated")
					.raw();
				let white_view = white_texture
					.as_ref()
					.and_then(|t| t.native())
					.map(|n| n.view())
					.expect("white fallback texture allocated");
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
						exposure_raw,
						[white_view; 6],
					)?;
				Some(GraphicsSlot {
					target,
					vertex_buf: None,
					index_buf: None,
					node_buf: None,
					instance_buf: None,
					nodes_fingerprint: None,
					deformed_vertex_buf: None,
					skin_palette_buf: None,
					deformed_base_fp: None,
					skin_palette_fp: None,
					scene_uniform,
					post_set,
					material_ssbo: None,
					cull_params_buf: None,
					cull_inputs_buf: None,
					cull_inputs_fp: None,
					indirect_cmds_buf: None,
					indirect_counts_buf: None,
					occluded_buf: None,
					hiz_written_image: None,
					overlay_instance_buf: None,
					overlay_line_buf: None,
				})
			} else {
				None
			};
			slots.push(Slot {
				generation: 0,
				state: SlotState::Free,
				meter_valid: false,
				graphics,
				sampled_images: SmallVec::new(),
				env_prefiltered: None,
				scene_mesh: None,
				texture_lease: None,
			});
		}
		Ok(Self {
			runtime,
			config,
			max_shadow_extent: if mesh_enabled {
				handle.max_scene_shadow_extent().unwrap_or(0)
			} else {
				0
			},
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
				surface_cull_pipeline,
				surface_mrt_pipelines,
				scene_transparency: None,
				scene_shadow_pipeline,
				scene_shadow_opaque_pipeline,
				selection_mask_pipeline,
				selection_mask_wire_pipeline,
				scene_pick_pipeline: None,
				scene_pick_wire_pipeline: None,
				scene_overlay_mesh_pipeline: None,
				scene_overlay_line_pipeline: None,
				overlay_mesh_vb: None,
				overlay_mesh_ib: None,
				overlay_mesh_layout: (0, 0, 0, 0),
				scene_gbuffer_pipeline,
				gi_cache: None,
				gi_bvh_cache: None,
				canvas_grid_pipeline,
				scene_grid_pipeline,
				scene_post_pipeline,
				post_descriptors,
				_post_layouts: post_layouts,
				surface_descriptors,
				transform_descriptors,
				transform_pipeline,
				skinning_descriptors,
				skinning_pipeline,
				hiz_descriptors,
				hiz_pipeline,
				cull_descriptors,
				cull_pipeline,
				exposure_descriptors,
				exposure_hist_pipeline,
				exposure_adapt_pipeline,
				exposure_adapt_set,
				exposure_hist_buf,
				exposure_state_buf,
				exposure_hist_initialized: false,
				exposure_gpu_active: Cell::new(false),
				post_compute_descriptors,
				post_compute_pipelines,
				supports_indirect_cull,
				_surface_layouts: surface_layouts,
				textures: HashMap::new(),
				white_texture,
				dummy_depth,
				env_brdf_lut: None,
				prefiltered_dome: None,
				env_sh_zero,
				slots,
				retired_targets: Vec::new(),
				building: None,
				resolved_exposure: Cell::new(1.0),
				frame_mean_luminance: Cell::new(0.0),
				frame_dome_fill: Cell::new(0.0),
				meter_dome_fill: Cell::new(0.0),
				exposure_scene_fp: Cell::new(0),
				color_readback,
				pick_buffer_enabled: Cell::new(false),
				backface_culling: Cell::new(true),
				closed: false,
			})),
		})
	}

	/// Lazily bake the split-sum BRDF LUT once and convolve `dome` when its
	/// `Rc` identity changed — each environment rebake swaps the dome `Rc`,
	/// so a pointer key re-convolves exactly once per bake.
	fn ensure_env_ibl(
		&self,
		dome: &Rc<NativeRgbaImage>,
	) -> Result<(Rc<NativeRgbaImage>, Rc<crate::runtime::PrefilteredDome>)> {
		let handle = self.runtime.handle();
		let lut = {
			let mut state = self.state.borrow_mut();
			match state.env_brdf_lut.as_ref() {
				Some(lut) => lut.clone(),
				None => {
					let lut = handle.bake_env_brdf_lut()?;
					state.env_brdf_lut = Some(lut.clone());
					lut
				}
			}
		};
		if let Some((cached, convolved)) = self.state.borrow().prefiltered_dome.as_ref()
			&& cached.upgrade().is_some_and(|live| Rc::ptr_eq(&live, dome))
		{
			return Ok((lut, convolved.clone()));
		}
		let convolved = handle.convolve_environment_dome(dome)?;
		self.state.borrow_mut().prefiltered_dome = Some((Rc::downgrade(dome), convolved.clone()));
		Ok((lut, convolved))
	}

	/// Resize the render targets in place without rebuilding Vulkan pipelines,
	/// descriptor arenas, registered textures, or cached World GI probes.
	pub fn resize(&mut self, width: u32, height: u32) -> Result<()> {
		if width == 0 || height == 0 {
			return Err(Error::invalid_argument(
				"render::Renderer resize requires non-zero width and height",
			));
		}
		if self.config.width == width && self.config.height == height {
			return Ok(());
		}
		let events = {
			let state = self.state.borrow();
			if state.closed {
				return Err(Error::failed_precondition("render::Renderer is closed"));
			}
			if state.building.is_some() {
				return Err(Error::failed_precondition(
					"render::Renderer cannot resize with a frame in progress",
				));
			}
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
		let handle = self.runtime.handle();
		let mut state = self.state.borrow_mut();
		let color_readback = state.color_readback;
		let RendererState {
			slots,
			retired_targets,
			post_descriptors,
			exposure_state_buf,
			exposure_gpu_active,
			frame_mean_luminance,
			white_texture,
			..
		} = &mut *state;
		retired_targets.retain(|(lease, _)| lease.strong_count() > 0);
		let post_descriptors = post_descriptors.as_ref();
		let exposure_raw = exposure_state_buf
			.as_ref()
			.map(MeshBuffer::raw)
			.unwrap_or_default();
		let white_view = white_texture
			.as_ref()
			.and_then(|t| t.native())
			.map(|n| n.view());
		let mut new_targets = Vec::with_capacity(slots.len());
		for slot in slots.iter() {
			if slot.graphics.is_some() {
				new_targets.push(Some(handle.allocate_render_target_with_readback(
					width,
					height,
					color_readback,
				)?));
			} else {
				new_targets.push(None);
			}
		}
		for (slot_index, (slot, target)) in slots.iter_mut().zip(new_targets).enumerate() {
			slot.state = SlotState::Free;
			slot.meter_valid = false;
			slot.sampled_images.clear();
			slot.env_prefiltered = None;
			slot.scene_mesh = None;
			let active_lease = slot
				.texture_lease
				.take()
				.filter(|lease| lease.strong_count() > 0);
			if let (Some(gfx), Some(target)) = (slot.graphics.as_mut(), target) {
				let post_set = post_descriptors
					.ok_or_else(|| Error::failed_precondition("post descriptor arena unavailable"))?
					.write_scene_post_images(
						slot_index,
						target.hdr_sample_view,
						target.depth_view,
						target.selection.view,
						[target.selection.view, target.selection.view],
						target.depth_view,
						exposure_raw,
						[white_view.expect("white fallback view"); 6],
					)?;
				let old_target = std::mem::replace(&mut gfx.target, target);
				if let Some(lease) = active_lease {
					retired_targets.push((lease, old_target));
				}
				gfx.post_set = post_set;
				gfx.hiz_written_image = None;
			}
		}
		frame_mean_luminance.set(0.0);
		exposure_gpu_active.set(false);
		self.config.width = width;
		self.config.height = height;
		Ok(())
	}

	/// Return this session's fixed configuration.
	pub fn config(&self) -> &RendererConfig {
		&self.config
	}

	/// The pre-tonemap exposure multiplier applied by the last `begin_*`
	/// scene call — the metered auto-exposure factor, or the fixed manual
	/// `ScenePostConfig::exposure` when metering is off. `1.0` before the
	/// first frame; read back by viewports to display the live exposure.
	pub fn resolved_exposure(&self) -> f32 {
		self.state.borrow().resolved_exposure.get()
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

	#[cfg(feature = "viewer")]
	pub(crate) fn supported_shadow_map_resolutions(&self) -> Vec<ShadowMapResolution> {
		[
			ShadowMapResolution::K1,
			ShadowMapResolution::K2,
			ShadowMapResolution::K4,
		]
		.into_iter()
		.filter(|resolution| {
			SceneShadowLayout {
				tile_size: resolution.tile_size(),
				count: SCENE_SHADOW_CASCADES,
			}
			.extent()
				<= self.max_shadow_extent
		})
		.collect()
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
	/// Requires `has_mesh_path()`. The scene is validated and packed for this
	/// frame. Each visible mesh node produces one draw with its own transform;
	/// nodes with different materials bind different material UBOs and sets.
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
	/// The asset retains mesh-local vertex and index data independently of
	/// camera and rigid node transforms. Wireframe needs twice the canonical
	/// triangle index capacity.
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

	/// Enable or disable the per-frame GPU `R32_UINT` Node-ID pick buffer for
	/// O(1) viewport hover/click picking and O(rect) marquee box selection.
	pub fn set_pick_buffer_enabled(&self, enabled: bool) {
		self.state.borrow().pick_buffer_enabled.set(enabled);
	}

	/// Enable or disable hardware backface culling for single-sided opaque
	/// draws (Maya-style viewport shading override). Blend, wireframe, and
	/// double-sided draws are unaffected. Enabled by default.
	pub fn set_backface_culling(&self, enabled: bool) {
		self.state.borrow().backface_culling.set(enabled);
	}

	#[cfg(all(feature = "viewer", test))]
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
		self.begin_model_viewport_with_overlay(asset, camera, mode, grid, post, studio, selection, None)
	}

	#[cfg(feature = "viewer")]
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn begin_model_viewport_with_overlay(
		&self,
		asset: &GlbScene,
		camera: &Camera,
		mode: GlbDisplayMode,
		grid: Option<&SceneGridConfig>,
		post: &ScenePostConfig,
		studio: StudioLighting,
		selection: SceneSelectionHighlight<'_>,
		overlay: Option<SceneOverlayPayload>,
	) -> Result<()> {
		let lit = mode.is_lit();
		let post_fx = post.enabled && lit;
		let post = ScenePostConfig {
			// The viewport exposes tone mapping and exposure independently of PF.
			enabled: lit && (post_fx || post.tone_mapping || post.exposure_auto || post.exposure != 0.0),
			vignette: if post_fx { post.vignette } else { 0.0 },
			chromatic_aberration: if post_fx {
				post.chromatic_aberration
			} else {
				0.0
			},
			bloom: if post_fx { post.bloom } else { 0.0 },
			sun_flare: post_fx && post.sun_flare,
			ambient_occlusion: post.ambient_occlusion && lit,
			indirect_lighting: post.indirect_lighting && lit,
			world_gi: post.world_gi && mode.is_pbr(),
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
				overlay,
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
		let instances;
		let (packed, geometry) = if let Some((asset, _)) = glb {
			asset.prepare_geometry()?
		} else {
			standalone = PackedSceneGeometry::compile(scene, None, None)?;
			instances = standalone.prepare(scene)?;
			(&standalone, &instances)
		};
		let packets = &geometry.packets;
		#[cfg(feature = "viewer")]
		let visible_nodes = preview.selection.visible_nodes;
		let is_packet_visible = |_node_index: usize| -> bool {
			#[cfg(feature = "viewer")]
			{
				visible_nodes.is_none_or(|vis| vis.get(_node_index).copied().unwrap_or(false))
			}
			#[cfg(not(feature = "viewer"))]
			{
				true
			}
		};
		let empty = !packets.iter().any(|p| is_packet_visible(p.node_index));
		if empty && !preview.composite_over_canvas {
			return Err(Error::invalid_argument(
				"render::Renderer begin_frame_scene: compiled scene contains no visible geometry",
			));
		}
		let wireframe = glb.is_some_and(|(_, mode)| mode == GlbDisplayMode::Wireframe);
		let index_multiplier = if wireframe { 2 } else { 1 };
		let backface_culling = self.state.borrow().backface_culling.get();
		if !empty {
			self.validate_mesh_counts(
				packed.vertices.len() / VERTEX_STRIDE,
				packed.index_count as usize,
			)?;
			if wireframe && u64::from(packed.index_count) * 2 > u64::from(self.config.max_index_count) {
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
		let mut mat_keys: Vec<Option<crate::render::MaterialId>> = Vec::new();
		for packet in packets {
			if !is_packet_visible(packet.node_index) {
				continue;
			}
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
				mat_keys.push(key);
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
			let mut bounds = geometry.bounds;
			if let Some((glb_scene, _)) = glb
				&& !glb_scene.animation().skins.is_empty()
				&& let Some(skel_bounds) = glb_scene.animation().skeleton_bounds()
			{
				let pad = ((bounds.max - bounds.min).length() * 0.25).max(0.25);
				let pad_v = Vec3 {
					x: pad,
					y: pad,
					z: pad,
				};
				let padded = super::Aabb {
					min: skel_bounds.min - pad_v,
					max: skel_bounds.max + pad_v,
				};
				bounds.expand(padded);
			}
			bounds
		};
		let mut scene_mean_luminance = 0.0_f32;
		let mut scene_data = Box::new(if let Some((_, mode)) = glb {
			let scene_lights = collect_scene_lights(scene);
			let (data, mean) = build_glb_lights(
				&self.config,
				camera,
				safe_bounds,
				mode,
				&preview.studio,
				&scene_lights,
			)?;
			scene_mean_luminance = mean;
			data
		} else {
			build_scene_lights(&self.config)
		});
		let environment_image = preview.studio.environment_image();
		let dome_background =
			glb.is_some() && preview.studio.shows_dome() && environment_image.is_some();
		let dome_fill = if dome_background {
			let image_median = preview
				.studio
				.image_dome
				.as_ref()
				.map(|(_, median, _)| *median);
			preview.studio.env.intensity * preview.studio.env.dome_mean_luminance(image_median)
		} else {
			0.0
		};
		let analytic_luminance = scene_mean_luminance.max(dome_fill);
		let metered_luminance = {
			let state = self.state.borrow();
			let frame_mean = state.frame_mean_luminance.get();
			if scene_mean_luminance <= 0.0 {
				// Display-space preview modes do not adapt.
				scene_mean_luminance
			} else if frame_mean > 0.0 && state.meter_dome_fill.get() == dome_fill {
				// Bound eye adaptation to ±4 EV stops around the analytic lighting
				// estimate (like UE's MinEV100/MaxEV100) so a pure-black or
				// specular-only subject cannot send auto-exposure to extreme gain
				// and blow out subsequent frames to solid white.
				frame_mean.clamp(analytic_luminance * 0.0625, analytic_luminance * 16.0)
			} else {
				// Until a matching readback lands, avoid exposing the visible dome
				// as if it were a matte surface reflecting only part of its light.
				analytic_luminance
			}
		};
		let metered_exposure = if metered_luminance.is_finite() && metered_luminance > 0.0 {
			AUTO_EXPOSURE_TARGET / metered_luminance
		} else {
			1.0
		};
		let resolved_exposure = match preview.post {
			Some(config) if !config.exposure_auto => (-config.exposure).exp2(),
			_ => metered_exposure,
		}
		// Keep the reciprocal display-space scales (unlit, clear, bloom
		// threshold) inside fp32/fp16 range for extreme manual stops.
		.clamp(1e-7, 1e7);
		self.state.borrow().resolved_exposure.set(resolved_exposure);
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
			world: Mat4,
			albedo: [f32; 3],
			emission: [f32; 3],
			double_sided: bool,
		}
		let use_all_lights =
			glb.is_some_and(|(_, mode)| mode.is_lit() && effective_use_all_lights(mode, &preview.studio));
		let emission_luminance = if glb.is_some_and(|(_, mode)| mode.is_pbr()) {
			IMPORTED_EMISSION_LUMINANCE
		} else {
			1.0
		};
		let collect_emissive_lights = use_all_lights && preview.studio.emissive_lights;
		let world_gi_enabled = !wireframe
			&& !empty
			&& preview
				.post
				.is_some_and(|config| config.world_gi && config.world_gi_strength > 0.0)
			&& glb.is_none_or(|(_, mode)| mode.is_pbr());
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
		// Prepare each unique material once (O(M)) instead of repeating
		// validation, texture lookups, and UBO serialization per draw.
		struct ResolvedMaterialInfo {
			emission: [f32; 3],
			gi_albedo: [f32; 3],
			double_sided: bool,
			alpha_masked: bool,
			is_blend: bool,
			refracts: bool,
			uses_volume_depth: bool,
			split_transmission_faces: bool,
		}
		let material_by_id: HashMap<crate::render::MaterialId, &super::Material> = scene
			.materials
			.iter()
			.map(|entry| (entry.id, &entry.data))
			.collect();
		let fast_transmission = glb.is_some_and(|(_, mode)| mode.uses_camera_light());
		let full_transmission = glb.is_none_or(|(_, mode)| mode == GlbDisplayMode::Rendered);
		let mut materials: Vec<PendingMaterial> = Vec::with_capacity(mat_keys.len());
		let mut material_infos: Vec<ResolvedMaterialInfo> = Vec::with_capacity(mat_keys.len());
		for key in mat_keys {
			let material = key.and_then(|id| material_by_id.get(&id).copied());
			let mut surface = match material {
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
			let transmission = if !surface.unlit && (fast_transmission || full_transmission) {
				surface.transmission_weight
			} else {
				0.0
			};
			let refracts = full_transmission && transmission > 0.0;
			let uses_volume_depth = refracts && surface.transmission_thickness > 0.0;
			let imported = glb.and_then(|(asset, _)| key.map(|id| asset.materials[id.0 as usize - 1]));
			let emission_scale = surface.emission_scale * emission_luminance;
			let emission =
				if surface.emission_scale > 0.0 && (collect_emissive_lights || world_gi_enabled) {
					let tex_mean = glb
						.and_then(|(asset, _)| {
							imported
								.and_then(|m| m.maps[3])
								.map(|id| asset.image_mean_linear(id))
						})
						.unwrap_or([1.0, 1.0, 1.0]);
					std::array::from_fn(|ch| {
						(surface.emission_color[ch] * tex_mean[ch] * emission_scale).max(0.0)
					})
				} else {
					[0.0; 3]
				};
			if !surface.unlit {
				surface.emission_scale = emission_scale;
			}
			// The editable `SurfaceMaterial` copy is authoritative: it carries
			// authored `doubleSided` at import plus viewer "Two Sided" edits.
			// `imported` only covers buckets with no scene material record.
			let double_sided = if material.is_some() {
				surface.double_sided
			} else {
				imported.is_some_and(|material| material.double_sided)
			};
			let split_transmission_faces =
				refracts && !uses_volume_depth && (glb.is_none() || double_sided);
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
					if !double_sided {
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
					if let Some(material) = material.filter(|_| mode.is_pbr()) {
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
							if material.flip_normal_y {
								inspection_mode |= 1 << 14;
							}
						}
					}
					if mode == GlbDisplayMode::Shaded && transmission > 0.0 {
						// Only the transmission mask is needed for sorted alpha preview.
						images[5] = material
							.and_then(|m| m.maps[4])
							.and_then(|id| asset.sampled_image(id, false));
					}
					[None; 3]
				}
				None => [
					surface.base_color_texture,
					surface.orm_texture,
					surface.normal_texture,
				],
			};
			let is_blend =
				!wireframe && (surface.alpha_mode == super::AlphaMode::Blend || transmission > 0.0);
			let gi_albedo = if world_gi_enabled && !is_blend {
				let base_tex_mean = glb
					.and_then(|(asset, _)| {
						surface
							.base_color_texture
							.map(|handle| asset.image_mean_linear(handle.0 as usize - 1))
					})
					.unwrap_or([1.0, 1.0, 1.0]);
				let orm_metal_mean = glb
					.and_then(|(asset, _)| {
						imported
							.and_then(|m| m.maps[0])
							.map(|id| asset.image_mean_unorm(id)[2])
					})
					.unwrap_or(1.0);
				let trans_tex_mean = glb
					.and_then(|(asset, _)| {
						imported
							.and_then(|m| m.maps[4])
							.map(|id| asset.image_mean_unorm(id)[0])
					})
					.unwrap_or(1.0);
				let effective_metalness = (surface.metalness * orm_metal_mean).clamp(0.0, 1.0);
				let effective_transmission = (transmission * trans_tex_mean).clamp(0.0, 1.0);
				let diffuse_scale = (1.0 - effective_metalness) * (1.0 - effective_transmission);
				[
					(surface.base_color[0] * base_tex_mean[0] * diffuse_scale).clamp(0.0, 1.0),
					(surface.base_color[1] * base_tex_mean[1] * diffuse_scale).clamp(0.0, 1.0),
					(surface.base_color[2] * base_tex_mean[2] * diffuse_scale).clamp(0.0, 1.0),
				]
			} else {
				[0.0; 3]
			};
			materials.push(PendingMaterial {
				material_data: build_material_params(
					&surface,
					inspection_mode,
					occlusion_strength,
					transmission,
					coat_normal_scale,
				),
				textures,
				images,
				mip_filters,
			});
			material_infos.push(ResolvedMaterialInfo {
				emission,
				gi_albedo,
				double_sided,
				alpha_masked: surface.alpha_mode == super::AlphaMode::AlphaTest,
				is_blend,
				refracts,
				uses_volume_depth,
				split_transmission_faces,
			});
		}

		let mut draws: Vec<PendingDraw> = Vec::with_capacity(packets.len());
		let forward = camera.transform().forward();
		let frustum = extract_frustum_planes(&mvp);
		for (draw, meta) in packets.iter().zip(&geometry.packet_meta) {
			if !is_packet_visible(draw.node_index) {
				continue;
			}
			let center = &meta.center;
			let packet = &draw.packet;
			let mat_index = mat_slot_map[&packet.material_id];
			let info = &material_infos[mat_index];
			if collect_emissive_lights {
				let emission = info.emission;
				let peak = emission[0].max(emission[1]).max(emission[2]);
				if peak > 1e-5 && peak.is_finite() {
					let luma = 0.2126 * emission[0] + 0.7152 * emission[1] + 0.0722 * emission[2];
					let flux = luma * meta.area.max(1e-6);
					let light_pos = meta.centroid + meta.mean_normal * (meta.radius * 0.08);
					let light_radius = (meta.radius * 5.0 + scene_radius * 0.9).max(scene_radius * 0.25);
					let effective_area = meta.area.clamp(
						scene_radius * scene_radius * 0.005,
						scene_radius * scene_radius * 2.0,
					);
					let intensity = (peak * effective_area * 1.25)
						.min(light_radius * light_radius * 8.0 * emission_luminance);
					if light_pos.is_finite() && intensity.is_finite() && light_radius.is_finite() {
						emissive_candidates.push(EmissiveProxyLight {
							flux,
							position: [light_pos.x, light_pos.y, light_pos.z],
							intensity,
							color: emission.map(|channel| channel / peak),
							radius: light_radius,
						});
					}
				}
			}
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
			if world_gi_enabled && !info.is_blend {
				gi_packets.push(GiPacketSurface {
					index_start: packet.index_start,
					index_count: packet.index_count,
					world: draw.world,
					albedo: info.gi_albedo,
					emission: info.emission,
					double_sided: info.double_sided,
				});
			}
			let is_skinned_draw = packed.is_skinned_mesh(scene.nodes[draw.node_index].mesh);
			let camera_visible =
				is_skinned_draw || sphere_in_frustum(&frustum, *center, meta.radius * 1.005);
			let mut push_data = build_surface_push(&mvp, &draw.world_to_mesh);
			let mat_index_u32 = u32::try_from(mat_index)
				.map_err(|_| Error::out_of_range("scene material index exceeds u32"))?;
			push_data[120..124].copy_from_slice(&mat_index_u32.to_le_bytes());
			draws.push(PendingDraw {
				index_start: if wireframe {
					(packet.index_start % packed.index_count) * index_multiplier
				} else {
					packet.index_start
				},
				index_count: packet.index_count * index_multiplier,
				instance: u32::try_from(draw.node_index)
					.map_err(|_| Error::out_of_range("scene instance index exceeds u32"))?,
				view_depth: (*center - camera.position()).dot(forward),
				push_data,
				mat_index,
				is_blend: info.is_blend,
				refracts: info.refracts,
				uses_volume_depth: info.uses_volume_depth,
				split_transmission_faces: info.split_transmission_faces,
				cull_back: backface_culling
					&& !wireframe
					&& !info.is_blend
					&& glb.is_some()
					&& !info.double_sided,
				is_alpha_masked: info.alpha_masked,
				camera_visible,
				highlight_bits,
				local_center: draw.local_center,
				local_radius: draw.local_radius,
				is_skinned: is_skinned_draw,
			});
		}

		// Record authored point-light count before appending emissive proxies so
		// World GI traces authored punctual lights without double-counting
		// emissive mesh surfaces (already emitted directly by GI triangles).
		let authored_point_count = i32::from_le_bytes(
			scene_data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
				.try_into()
				.unwrap(),
		)
		.clamp(0, MAX_SCENE_POINT_LIGHTS as i32) as usize;
		if !emissive_candidates.is_empty() {
			emissive_candidates.sort_by(|a, b| b.flux.total_cmp(&a.flux));
			let authored = authored_point_count;
			let count = emissive_candidates
				.len()
				.min(MAX_SCENE_POINT_LIGHTS.saturating_sub(authored));
			for (idx, light) in emissive_candidates.iter().take(count).enumerate() {
				let base = SCENE_LIGHTS_POINT_OFF + (authored + idx) * 32;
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
				.copy_from_slice(&((authored + count) as i32).to_le_bytes());
		}

		draws.sort_by(|a, b| {
			a.is_blend.cmp(&b.is_blend).then_with(|| {
				if a.is_blend {
					// Back-to-front for alpha blending.
					b.view_depth.total_cmp(&a.view_depth)
				} else {
					// Front-to-back for Early-Z rejection on heavy PBR fragments,
					// breaking ties by material index to minimize descriptor rebinds.
					a.view_depth
						.total_cmp(&b.view_depth)
						.then_with(|| a.mat_index.cmp(&b.mat_index))
				}
			})
		});

		let glb_blend = glb.is_some()
			&& draws
				.iter()
				.any(|draw| draw.is_blend && draw.camera_visible);
		let refractive = draws
			.iter()
			.any(|draw| draw.refracts && draw.camera_visible);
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
			match preview.studio.env.kind {
				super::EnvironmentLightType::Studio => preview.studio.env.studio.key > 0.0,
				// A sun at or below the horizon owns no shadow map.
				super::EnvironmentLightType::Physical => {
					preview.studio.env.physical.sun_elevation_degrees > 0.0
						&& preview.studio.env.physical.sun_intensity > 0.0
				}
				super::EnvironmentLightType::Image => true,
			}
		} else {
			true
		};
		let shadow_direction = shadow_key_direction(camera, &preview.studio, use_all_lights);
		let tile_size = preview.studio.shadow_map_resolution.tile_size();
		let shadows = if shadows_allowed
			&& preview.studio.shadows
			&& key_lit
			&& draws.iter().any(|draw| !draw.is_blend)
		{
			shadow_cascade::fit(camera, safe_bounds, shadow_direction, tile_size)
		} else {
			None
		};
		let shadow_layout = shadows.as_ref().map(|shadows| SceneShadowLayout {
			tile_size,
			count: shadows.count,
		});
		if let Some(layout) = shadow_layout
			&& layout.extent() > self.max_shadow_extent
		{
			return Err(Error::missing_capability(format!(
				"{}x{} shadow atlas exceeds the device limit of {} texels per side",
				layout.extent(),
				layout.extent(),
				self.max_shadow_extent,
			)));
		}
		if let Some(shadows) = shadows {
			scene_data[SCENE_LIGHTS_SHADOW_COUNT_OFF..SCENE_LIGHTS_SHADOW_COUNT_OFF + 4]
				.copy_from_slice(&(shadows.count as i32).to_le_bytes());
			let forward = camera.transform().forward();
			for (bytes, value) in scene_data[SCENE_LIGHTS_SHADOW_FADES_OFF..][..64]
				.as_chunks_mut::<4>()
				.0
				.iter_mut()
				.zip(
					shadows
						.fade_starts
						.into_iter()
						.chain(shadows.fade_ends)
						.chain(shadows.depth_per_texel)
						.chain([forward.x, forward.y, forward.z, 0.0]),
				) {
				*bytes = value.to_le_bytes();
			}
			for (bytes, projection) in scene_data[SCENE_LIGHTS_SHADOW_VP_OFF..]
				.as_chunks_mut::<64>()
				.0
				.iter_mut()
				.zip(shadows.projections)
				.take(shadows.count)
			{
				bytes.copy_from_slice(&build_surface_push(&projection, &model)[..64]);
			}
		}
		let transparent_clear = self.config.clear_color.to_array() == [0.0; 4];
		let ground = (shadow_layout.is_some()
			&& preview.composite_over_canvas
			&& preview.studio.ground_shadows
			&& transparent_clear
			&& shadow_direction.y > 0.0
			&& camera.position().y > safe_bounds.min.y)
			.then_some(safe_bounds);
		if ground.is_some() {
			scene_data[SCENE_LIGHTS_GROUND_SOFT_OFF..SCENE_LIGHTS_GROUND_SOFT_OFF + 4]
				.copy_from_slice(&preview.studio.ground_shadow_softness.to_le_bytes());
		}
		let selection_outline = draws
			.iter()
			.any(|draw| draw.camera_visible && draw.highlight_bits != 0);
		let environment = environment_image
			.filter(|_| dome_background || use_all_lights)
			.cloned();
		self.state.borrow().frame_dome_fill.set(dome_fill);
		// Split-sum IBL: the BRDF LUT bakes once; the dome GGX prefilter +
		// SH9 projection re-run only when the dome image Rc itself changed.
		let env_ibl = match environment.as_ref() {
			Some(dome) => Some(self.ensure_env_ibl(dome)?),
			None => None,
		};
		scene_data[SCENE_LIGHTS_ENV_IBL_OFF..SCENE_LIGHTS_ENV_IBL_OFF + 4]
			.copy_from_slice(&(env_ibl.is_some() as i32 as f32).to_le_bytes());
		let mut sun_flare_xy: Option<[f32; 3]> = None;
		if environment.is_some()
			&& preview
				.post
				.is_some_and(|post| post.enabled && post.sun_flare)
			&& let Some(flare) = sun_flare_parameters(&preview.studio, camera, &mvp)
		{
			if flare[3] > 0.0 {
				sun_flare_xy = Some([flare[0], flare[1], flare[2]]);
			}
			for (bytes, value) in scene_data[SCENE_LIGHTS_SUN_FLARE_OFF..]
				.as_chunks_mut::<4>()
				.0
				.iter_mut()
				.zip(flare)
			{
				bytes.copy_from_slice(&value.to_le_bytes());
			}
		}
		// Merge ground grid directly into SceneLights + ScenePost resolve so we
		// skip the redundant second fullscreen grid render pass and depth layout flip.
		let merged_grid = if let Some(ref grid_push) = grid {
			scene_data[SCENE_LIGHTS_GRID_PARAMS_OFF..SCENE_LIGHTS_GRID_PARAMS_OFF + 48]
				.copy_from_slice(&grid_push[64..112]);
			scene_data[SCENE_LIGHTS_GRID_ORIGIN_OFF + 12..SCENE_LIGHTS_GRID_ORIGIN_OFF + 16]
				.copy_from_slice(&1.0_f32.to_le_bytes());
			true
		} else {
			false
		};
		let gpu_exposure = preview.post.is_none_or(|c| c.exposure_auto) && scene_mean_luminance > 0.0;
		let premultiplied_scene = glb_blend || refractive || multisampled;
		let post = build_post_push(
			&preview,
			camera,
			ground,
			PostPushFlags {
				premultiplied: premultiplied_scene,
				transparent_clear,
				selection_outline,
				ssr_enabled,
				dof_enabled,
				dome_background,
				gpu_exposure,
				sun_occ_buffer: sun_flare_xy.is_some(),
				merged_grid,
			},
			resolved_exposure,
		)?;
		let post_compute_params = {
			let proj_m = camera.get_projection_matrix().m;
			let mut inv_vp = [0u8; 64];
			inv_vp.copy_from_slice(&post[48..112]);
			let (do_bloom, bloom_threshold, do_ao, do_gi, ao_radius, ao_softness) = match preview.post {
				Some(c) => (
					c.enabled && c.bloom > 0.0,
					c.bloom_threshold / resolved_exposure,
					c.ambient_occlusion && c.ambient_occlusion_strength > 0.0,
					c.indirect_lighting && c.indirect_strength > 0.0,
					c.ambient_occlusion_radius,
					c.ambient_occlusion_softness,
				),
				None => (false, 1.0, false, false, 1.0, 0.0),
			};
			Box::new(ScenePostComputeParams {
				do_bloom,
				bloom_threshold,
				do_ao,
				do_gi,
				ao_radius,
				ao_softness,
				do_ssr: ssr_enabled,
				do_dof: dof_enabled,
				sun_flare_xy,
				premultiplied: premultiplied_scene,
				gpu_exposure,
				pc_exposure: resolved_exposure,
				proj: [
					proj_m[0][0],
					proj_m[1][1],
					proj_m[2][2],
					proj_m[3][2],
					proj_m[2][3],
					proj_m[3][3],
				],
				inv_vp,
			})
		};
		// Pack camera view-projection for SSR ray projection.
		for (out, value) in scene_data[SCENE_LIGHTS_VP_OFF..SCENE_LIGHTS_VP_OFF + 64]
			.as_chunks_mut::<4>()
			.0
			.iter_mut()
			.zip(mvp.m.iter().flatten())
		{
			*out = value.to_le_bytes();
		}
		// Unlit preview stays display-referred under exposure.
		scene_data[SCENE_LIGHTS_ENV_PARAMS_OFF + 12..SCENE_LIGHTS_ENV_PARAMS_OFF + 16]
			.copy_from_slice(&(1.0_f32 / resolved_exposure).to_le_bytes());
		if let Some(config) = preview.post {
			scene_data[SCENE_LIGHTS_TONEMAP_STRENGTH_OFF..SCENE_LIGHTS_TONEMAP_STRENGTH_OFF + 4]
				.copy_from_slice(&config.tone_mapping_strength.to_le_bytes());
			scene_data[SCENE_LIGHTS_AO_SOFT_OFF..SCENE_LIGHTS_AO_SOFT_OFF + 4]
				.copy_from_slice(&config.ambient_occlusion_softness.to_le_bytes());
			scene_data[SCENE_LIGHTS_BLOOM_STRENGTH_OFF..SCENE_LIGHTS_BLOOM_STRENGTH_OFF + 4]
				.copy_from_slice(&config.bloom.to_le_bytes());
			// The threshold is authored in display units: convert back to HDR
			// radiance by undoing the auto-exposure factor.
			scene_data[SCENE_LIGHTS_BLOOM_THRESHOLD_OFF..SCENE_LIGHTS_BLOOM_THRESHOLD_OFF + 4]
				.copy_from_slice(&(config.bloom_threshold / resolved_exposure).to_le_bytes());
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
			let mut point_lights = Vec::with_capacity(authored_point_count);
			for i in 0..authored_point_count {
				let off = SCENE_LIGHTS_POINT_OFF + i * 32;
				let position = [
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
				let radius = f32::from_le_bytes(scene_data[off + 28..off + 32].try_into().unwrap());
				if intensity > 0.0 && intensity.is_finite() {
					point_lights.push(super::gi::GiPointLight {
						position,
						color,
						intensity,
						radius,
					});
				}
			}
			let spot_count = i32::from_le_bytes(
				scene_data[SCENE_LIGHTS_SPOT_COUNT_OFF..SCENE_LIGHTS_SPOT_COUNT_OFF + 4]
					.try_into()
					.unwrap(),
			)
			.clamp(0, MAX_SCENE_SPOT_LIGHTS as i32) as usize;
			let mut spot_lights = Vec::with_capacity(spot_count);
			for i in 0..spot_count {
				let off = SCENE_LIGHTS_SPOT_OFF + i * 64;
				let position = [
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
				let radius = f32::from_le_bytes(scene_data[off + 28..off + 32].try_into().unwrap());
				let raw_dir = [
					f32::from_le_bytes(scene_data[off + 32..off + 36].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 36..off + 40].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 40..off + 44].try_into().unwrap()),
				];
				let cone_inner_cos = f32::from_le_bytes(scene_data[off + 44..off + 48].try_into().unwrap());
				let cone_outer_cos = f32::from_le_bytes(scene_data[off + 48..off + 52].try_into().unwrap());
				let len =
					(raw_dir[0] * raw_dir[0] + raw_dir[1] * raw_dir[1] + raw_dir[2] * raw_dir[2]).sqrt();
				if len > 1e-5 && intensity > 0.0 && intensity.is_finite() {
					spot_lights.push(super::gi::GiSpotLight {
						position,
						color,
						intensity,
						radius,
						direction: [raw_dir[0] / len, raw_dir[1] / len, raw_dir[2] / len],
						cone_inner_cos,
						cone_outer_cos,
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
			let gi_ambient = ambient_scale.max(0.0);
			let gi_bounces = preview.post.map_or(2, |c| c.world_gi_bounces.clamp(1, 4));
			let gi_diffuse_boost = preview
				.post
				.map_or(1.0, |c| c.world_gi_diffuse_boost.clamp(0.5, 4.0));
			let gi_sky_occlusion = preview
				.post
				.map_or(1.0, |c| c.world_gi_sky_occlusion.clamp(0.0, 1.0));
			let gi_quality = preview
				.post
				.map_or(1.0, |c| c.world_gi_quality.clamp(0.5, 2.0));

			// Compute studio lobe directions once (lightweight) so we can hash
			// environment parameters BEFORE rasterizing any CPU dome map.
			let studio_lobe_dirs = if glb.is_some()
				&& use_ibl
				&& preview.studio.env.kind == super::EnvironmentLightType::Studio
			{
				Some([5usize, 6, 7].map(|slot| {
					let off = slot * 32;
					let raw = [
						f32::from_le_bytes(scene_data[off..off + 4].try_into().unwrap()),
						f32::from_le_bytes(scene_data[off + 4..off + 8].try_into().unwrap()),
						f32::from_le_bytes(scene_data[off + 8..off + 12].try_into().unwrap()),
					];
					if preview.studio.env.studio.follow_camera {
						raw.map(|c| (c * 12.0).round() / 12.0)
					} else {
						raw
					}
				}))
			} else {
				None
			};

			// Split geometry+material fingerprint (drives cached GPU BVH upload)
			// from full lighting/settings fingerprint (drives GPU probe re-bake).
			let mut geom_fp: u64 = 0xcbf2_9ce4_8422_2325;
			let mix_into = |h: &mut u64, v: u64| {
				*h ^= v;
				*h = h.wrapping_mul(0x0100_0000_01b3);
			};
			mix_into(&mut geom_fp, packed.fingerprint());
			for v in [
				safe_bounds.min.x,
				safe_bounds.min.y,
				safe_bounds.min.z,
				safe_bounds.max.x,
				safe_bounds.max.y,
				safe_bounds.max.z,
			] {
				mix_into(&mut geom_fp, v.to_bits() as u64);
			}
			for pkt in &gi_packets {
				mix_into(&mut geom_fp, pkt.index_start as u64);
				mix_into(&mut geom_fp, pkt.index_count as u64);
				mix_into(&mut geom_fp, u64::from(pkt.double_sided));
				for value in pkt.world.m.into_iter().flatten() {
					mix_into(&mut geom_fp, value.to_bits() as u64);
				}
				for v in pkt.albedo.into_iter().chain(pkt.emission) {
					mix_into(&mut geom_fp, v.to_bits() as u64);
				}
			}

			let mut fp: u64 = geom_fp;
			let mut mix_u64 = |v: u64| {
				fp ^= v;
				fp = fp.wrapping_mul(0x0100_0000_01b3);
			};
			mix_u64(gi_bounces as u64);
			mix_u64(gi_diffuse_boost.to_bits() as u64);
			mix_u64(gi_sky_occlusion.to_bits() as u64);
			mix_u64(gi_quality.to_bits() as u64);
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
			mix_u64(point_lights.len() as u64);
			for pl in &point_lights {
				for c in pl
					.position
					.into_iter()
					.chain(pl.color)
					.chain([pl.intensity, pl.radius])
				{
					mix_u64(c.to_bits() as u64);
				}
			}
			mix_u64(spot_lights.len() as u64);
			for sl in &spot_lights {
				for c in sl
					.position
					.into_iter()
					.chain(sl.color)
					.chain(sl.direction)
					.chain([
						sl.intensity,
						sl.radius,
						sl.cone_inner_cos,
						sl.cone_outer_cos,
					]) {
					mix_u64(c.to_bits() as u64);
				}
			}
			mix_u64(gi_ambient.to_bits() as u64);
			if glb.is_some() {
				if use_ibl {
					let env = &preview.studio.env;
					match env.kind {
						super::EnvironmentLightType::Image => {
							if let Some((_, _, cpu)) = preview.studio.image_dome.as_ref() {
								mix_u64(1);
								mix_u64(std::rc::Rc::as_ptr(cpu) as usize as u64);
								mix_u64(cpu.width as u64);
								mix_u64(cpu.height as u64);
								mix_u64(env.rotation_degrees.to_bits() as u64);
							} else {
								mix_u64(0);
							}
						}
						super::EnvironmentLightType::Physical => {
							let p = &env.physical;
							mix_u64(2);
							for v in [
								p.sun_elevation_degrees,
								p.sun_azimuth_degrees,
								p.turbidity,
								p.ground_albedo,
								p.sun_angular_diameter_degrees,
								p.sun_intensity,
								env.rotation_degrees,
							] {
								mix_u64(v.to_bits() as u64);
							}
						}
						super::EnvironmentLightType::Studio => {
							let s = &env.studio;
							mix_u64(3);
							for v in s
								.sky_color
								.into_iter()
								.chain(s.ground_color)
								.chain(s.key_color)
								.chain(s.fill_color)
								.chain(s.rim_color)
								.chain([
									s.key_lobe_intensity,
									s.fill_lobe_intensity,
									s.rim_lobe_intensity,
									env.blur,
								]) {
								mix_u64(v.to_bits() as u64);
							}
							if let Some(dirs) = studio_lobe_dirs {
								for dir in dirs {
									for c in dir {
										mix_u64(c.to_bits() as u64);
									}
								}
							}
						}
					}
				} else {
					mix_u64(0);
				}
			} else {
				mix_u64(4);
				for i in 0..3 {
					let off = SCENE_LIGHTS_AMBIENT_COLOR_OFF + i * 4;
					let v = f32::from_le_bytes(scene_data[off..off + 4].try_into().unwrap());
					mix_u64(v.to_bits() as u64);
				}
			}

			let cached = self
				.state
				.borrow()
				.gi_cache
				.as_ref()
				.filter(|entry| entry.fingerprint == fp)
				.map(|entry| (entry.layout, entry.atlas.clone()));

			let baked = match cached {
				Some(hit) => Some(hit),
				None => {
					let handle = self.runtime.handle();
					let gpu_bvh = {
						let existing = self
							.state
							.borrow()
							.gi_bvh_cache
							.as_ref()
							.filter(|b| b.geom_fp == geom_fp)
							.map(|b| {
								(
									Arc::clone(&b.nodes),
									Arc::clone(&b.indices),
									Arc::clone(&b.tris),
								)
							});
						match existing {
							Some(hit) => Some(hit),
							None => {
								let mut tris = Vec::new();
								let vbytes = &packed.vertices;
								let ibytes = &packed.triangles;
								let read_pos = |v_idx: usize, world: &Mat4| -> Option<[f32; 3]> {
									let base = v_idx.checked_mul(VERTEX_STRIDE)?;
									let slice = vbytes.get(base..base + 12)?;
									let point = world.transform_point(Vec3 {
										x: f32::from_le_bytes(slice[0..4].try_into().unwrap()),
										y: f32::from_le_bytes(slice[4..8].try_into().unwrap()),
										z: f32::from_le_bytes(slice[8..12].try_into().unwrap()),
									});
									Some([point.x, point.y, point.z])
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
										if let (Some(p0), Some(p1), Some(p2)) = (
											read_pos(i0, &pkt.world),
											read_pos(i1, &pkt.world),
											read_pos(i2, &pkt.world),
										) && let Some(tri) =
											super::gi::GiTriangle::new(p0, p1, p2, pkt.albedo, pkt.emission)
										{
											tris.push(tri.with_double_sided(pkt.double_sided));
										}
									}
								}
								let bvh = super::gi::GiBvh::build(tris);
								if bvh.is_empty() {
									None
								} else {
									let (nodes_b, indices_b, tris_b) = bvh.pack_gpu_buffers();
									let upload_ssbo = |bytes: &[u8]| -> Result<Arc<MeshBuffer>> {
										let buf = handle.allocate_mesh_buffer(
											bytes.len().max(16),
											vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
										)?;
										buf.write_and_flush(bytes)?;
										Ok(Arc::new(buf))
									};
									let nodes = upload_ssbo(&nodes_b)?;
									let indices = upload_ssbo(&indices_b)?;
									let tris_buf = upload_ssbo(&tris_b)?;
									self.state.borrow_mut().gi_bvh_cache = Some(CachedGiBvh {
										geom_fp,
										nodes: Arc::clone(&nodes),
										indices: Arc::clone(&indices),
										tris: Arc::clone(&tris_buf),
									});
									Some((nodes, indices, tris_buf))
								}
							}
						}
					};
					if let Some((bvh_nodes, bvh_indices, bvh_tris)) = gpu_bvh {
						let layout = super::gi::compute_probe_grid(safe_bounds, gi_quality);
						let (env_mode, env_sky, env_ground, env_sh) = if glb.is_some() {
							if use_ibl && let Some((_, prefiltered)) = env_ibl.as_ref() {
								(
									2u32,
									[0.85_f32; 3],
									[0.24_f32; 3],
									(prefiltered.sh_buffer, prefiltered.sh_result_offset),
								)
							} else {
								let sh_zero = self
									.state
									.borrow()
									.env_sh_zero
									.as_ref()
									.expect("env SH fallback buffer allocated")
									.raw();
								(1u32, [0.85_f32; 3], [0.24_f32; 3], (sh_zero, 0))
							}
						} else {
							let amb_c = [
								f32::from_le_bytes(
									scene_data[SCENE_LIGHTS_AMBIENT_COLOR_OFF..SCENE_LIGHTS_AMBIENT_COLOR_OFF + 4]
										.try_into()
										.unwrap(),
								),
								f32::from_le_bytes(
									scene_data
										[SCENE_LIGHTS_AMBIENT_COLOR_OFF + 4..SCENE_LIGHTS_AMBIENT_COLOR_OFF + 8]
										.try_into()
										.unwrap(),
								),
								f32::from_le_bytes(
									scene_data
										[SCENE_LIGHTS_AMBIENT_COLOR_OFF + 8..SCENE_LIGHTS_AMBIENT_COLOR_OFF + 12]
										.try_into()
										.unwrap(),
								),
							];
							let sh_zero = self
								.state
								.borrow()
								.env_sh_zero
								.as_ref()
								.expect("env SH fallback buffer allocated")
								.raw();
							(1u32, amb_c, amb_c, (sh_zero, 0))
						};
						let dome_rot_rad = preview.studio.env.rotation_degrees.to_radians();
						// Pack 1408-byte GiBakeParams UBO matching `scene_gi_probes.comp.slang`.
						let mut params_bytes = [0u8; 1408];
						let write_f32 = |buf: &mut [u8], off: usize, v: f32| {
							buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
						};
						let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
							buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
						};
						for (i, v) in [
							layout.grid_min[0],
							layout.grid_min[1],
							layout.grid_min[2],
							layout.shadow_eps,
							layout.cell_size[0],
							layout.cell_size[1],
							layout.cell_size[2],
							layout.max_moment_dist,
							layout.inv_cell_size[0],
							layout.inv_cell_size[1],
							layout.inv_cell_size[2],
							gi_diffuse_boost,
						]
						.into_iter()
						.enumerate()
						{
							write_f32(&mut params_bytes, i * 4, v);
						}
						for (i, v) in [
							layout.dims[0],
							layout.dims[1],
							layout.dims[2],
							layout.rays_per_probe,
							dir_lights.len().min(8) as u32,
							point_lights.len().min(16) as u32,
							spot_lights.len().min(8) as u32,
							env_mode,
						]
						.into_iter()
						.enumerate()
						{
							write_u32(&mut params_bytes, 48 + i * 4, v);
						}
						for (i, v) in [
							env_sky[0],
							env_sky[1],
							env_sky[2],
							gi_ambient,
							env_ground[0],
							env_ground[1],
							env_ground[2],
							gi_sky_occlusion,
							dome_rot_rad,
							1.0_f32, // full update alpha (1.0 = exact replace)
							1.0_f32, // stride = 1 (all probes)
							0.0_f32, // phase = 0
						]
						.into_iter()
						.enumerate()
						{
							write_f32(&mut params_bytes, 80 + i * 4, v);
						}
						for (i, dl) in dir_lights.iter().take(8).enumerate() {
							let off = 128 + i * 32;
							for (j, v) in [
								dl.direction[0],
								dl.direction[1],
								dl.direction[2],
								dl.intensity,
								dl.color[0],
								dl.color[1],
								dl.color[2],
								0.0,
							]
							.into_iter()
							.enumerate()
							{
								write_f32(&mut params_bytes, off + j * 4, v);
							}
						}
						for (i, pl) in point_lights.iter().take(16).enumerate() {
							let off = 384 + i * 32;
							for (j, v) in [
								pl.position[0],
								pl.position[1],
								pl.position[2],
								pl.intensity,
								pl.color[0],
								pl.color[1],
								pl.color[2],
								pl.radius,
							]
							.into_iter()
							.enumerate()
							{
								write_f32(&mut params_bytes, off + j * 4, v);
							}
						}
						for (i, sl) in spot_lights.iter().take(8).enumerate() {
							let off = 896 + i * 64;
							for (j, v) in [
								sl.position[0],
								sl.position[1],
								sl.position[2],
								sl.intensity,
								sl.color[0],
								sl.color[1],
								sl.color[2],
								sl.radius,
								sl.direction[0],
								sl.direction[1],
								sl.direction[2],
								sl.cone_inner_cos,
								sl.cone_outer_cos,
								0.0,
								0.0,
								0.0,
							]
							.into_iter()
							.enumerate()
							{
								write_f32(&mut params_bytes, off + j * 4, v);
							}
						}
						let atlas = handle.bake_world_gi_gpu(
							layout.atlas_width(),
							layout.atlas_height(),
							layout.probe_count(),
							layout.rays_per_probe,
							gi_bounces,
							gi_sky_occlusion,
							&params_bytes,
							&bvh_nodes,
							&bvh_indices,
							&bvh_tris,
							env_sh,
							None,
						)?;
						self.state.borrow_mut().gi_cache = Some(CachedWorldGi {
							fingerprint: fp,
							layout,
							atlas: atlas.clone(),
						});
						Some((layout, atlas))
					} else {
						None
					}
				}
			};
			if let Some((layout, atlas)) = baked {
				let gi_strength = preview.post.map_or(1.0, |c| c.world_gi_strength);
				for (i, val) in [
					layout.grid_min[0],
					layout.grid_min[1],
					layout.grid_min[2],
					gi_strength,
				]
				.into_iter()
				.enumerate()
				{
					let off = SCENE_LIGHTS_GI_GRID_MIN_OFF + i * 4;
					scene_data[off..off + 4].copy_from_slice(&val.to_le_bytes());
				}
				for (i, val) in [
					layout.inv_cell_size[0],
					layout.inv_cell_size[1],
					layout.inv_cell_size[2],
					layout.mean_cell_size(),
				]
				.into_iter()
				.enumerate()
				{
					let off = SCENE_LIGHTS_GI_GRID_INV_CELL_OFF + i * 4;
					scene_data[off..off + 4].copy_from_slice(&val.to_le_bytes());
				}
				for (i, val) in [
					layout.dims[0] as i32,
					layout.dims[1] as i32,
					layout.dims[2] as i32,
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
		let mesh = (glb.is_some() && !empty)
			.then(|| packed.gpu_buffers(&self.runtime.handle(), wireframe))
			.transpose()?;
		// The scene-pass clear is display-authored: the device decodes it to
		// linear before it lands in the HDR attachment. Scale the decoded
		// value by 1/auto_exposure — like unlit emission — so the authored
		// color survives the post exposure multiply, then re-encode so the
		// device decode lands on the intended HDR value.
		let mut clear = self.config.clear_color.to_array();
		for channel in &mut clear[..3] {
			let decoded = if *channel <= 0.04045 {
				*channel / 12.92
			} else {
				((*channel + 0.055) / 1.055).powf(2.4)
			};
			let scaled = decoded / resolved_exposure;
			*channel = if scaled <= 0.0031308 {
				scaled * 12.92
			} else {
				1.055 * scaled.powf(1.0 / 2.4) - 0.055
			};
		}
		let needs_meter = preview.post.is_none_or(|c| c.exposure_auto);
		// Compute bloom downsamples HDR mip 0 directly; only SSGI, SSR,
		// DoF+chroma, or legacy CPU meter still require the HDR blit chain.
		let needs_hdr_mips = (needs_meter && !gpu_exposure)
			|| ssr_enabled
			|| preview.post.is_some_and(|c| {
				(c.enabled && dof_enabled && c.chromatic_aberration > 0.0)
					|| (c.indirect_lighting && c.indirect_strength > 0.0)
			});
		// Fingerprint the exposure-relevant scene content — geometry,
		// material parameters, bound images, and the camera-independent
		// light-rig/post regions of `scene_data`. Motion-only inputs (node
		// transforms, skin palettes, camera position/VPs, shadow cascade
		// state) stay out so animation and orbiting keep smooth log-space
		// adaptation while a true scene switch resets the adapted
		// luminance instead of blending the previous scene's meter into
		// the new frame.
		let scene_fp = {
			let mut h: u64 = 0xcbf2_9ce4_8422_2325;
			fn mix(h: &mut u64, v: u64) {
				*h ^= v;
				*h = h.wrapping_mul(0x0100_0000_01b3);
			}
			fn mix_bytes(h: &mut u64, bytes: &[u8]) {
				for chunk in bytes.chunks(8) {
					let mut word = [0u8; 8];
					word[..chunk.len()].copy_from_slice(chunk);
					mix(h, u64::from_le_bytes(word));
				}
			}
			mix(&mut h, packed.fingerprint());
			for mat in &materials {
				mix_bytes(&mut h, &mat.material_data);
				for handle in mat.textures.iter().flatten() {
					mix(&mut h, handle.0);
				}
				for image in mat.images.iter().flatten() {
					mix(&mut h, Rc::as_ptr(image) as usize as u64);
				}
				for filter in mat.mip_filters.iter() {
					mix(&mut h, *filter as u64);
				}
			}
			// Exclude camera-dependent and exposure-derived fields so orbiting
			// or GPU eye-adaptation updates never flip `scene_fp` and trigger
			// an oscillating reset back to the analytic estimate.
			let follow_camera = preview.studio.env.studio.follow_camera
				&& preview.studio.env.kind == super::EnvironmentLightType::Studio;
			if follow_camera {
				for i in 0..8 {
					let off = i * 32;
					mix_bytes(&mut h, &scene_data[off + 12..off + 28]);
				}
				mix_bytes(&mut h, &scene_data[256..SCENE_LIGHTS_CAMERA_POS_OFF]);
			} else {
				mix_bytes(&mut h, &scene_data[0..SCENE_LIGHTS_CAMERA_POS_OFF]);
			}
			for range in [
				SCENE_LIGHTS_SHADOW_COUNT_OFF..SCENE_LIGHTS_SHADOW_FADES_OFF,
				SCENE_LIGHTS_GROUND_SOFT_OFF..SCENE_LIGHTS_BLOOM_THRESHOLD_OFF,
				SCENE_LIGHTS_INDIRECT_STRENGTH_OFF..SCENE_LIGHTS_VP_OFF,
				SCENE_LIGHTS_GI_GRID_MIN_OFF..SCENE_LIGHTS_DOF_PARAMS_OFF,
				SCENE_LIGHTS_ENV_PARAMS_OFF..SCENE_LIGHTS_ENV_PARAMS_OFF + 12,
				SCENE_LIGHTS_LOBES_OFF..SCENE_LIGHTS_SUN_FLARE_OFF,
				SCENE_LIGHTS_SUN_DISK_OFF..SCENE_LIGHTS_SHADOW_VP_OFF,
				SCENE_LIGHTS_ENV_IBL_OFF..SCENE_LIGHTS_ENV_IBL_OFF + 4,
			] {
				mix_bytes(&mut h, &scene_data[range]);
			}
			// Post flags that never reach scene_data still change the resolve
			// path (e.g. `enabled` selects the tonemap branch); without them a
			// config-only change shares the previous frame's adaptation and the
			// resolved exposure drifts between otherwise identical renders.
			let post_fp = preview.post.map_or(0_u64, |c| {
				(c.enabled as u64)
					| (c.tone_mapping as u64) << 1
					| (c.exposure_auto as u64) << 2
					| (c.ambient_occlusion as u64) << 3
					| (c.indirect_lighting as u64) << 4
					| (c.world_gi as u64) << 5
					| (c.ssr as u64) << 6
					| (c.depth_of_field as u64) << 7
					| (c.sun_flare as u64) << 8
					| (c.tone_mapping_mode as u64) << 9
					| (c.msaa_samples as u64) << 12
					| (c.dof_aperture_blades as u64) << 20
					| (c.dof_focus_mode as u64) << 28
					| (c.world_gi_bounces as u64) << 32
			});
			mix(&mut h, post_fp);
			if let Some(c) = preview.post {
				// Never mix `c.exposure` when auto-exposure is active: the
				// viewport mirrors the live adapted EV into `c.exposure` every
				// frame so toggling to manual freezes cleanly; hashing it back
				// into `scene_fp` creates a feedback reset loop.
				let manual_exposure = if c.exposure_auto { 0.0_f32 } else { c.exposure };
				for v in [
					manual_exposure,
					c.bloom_threshold,
					c.vignette,
					c.chromatic_aberration,
					c.ambient_occlusion_strength,
					c.ambient_occlusion_radius,
					c.ambient_occlusion_softness,
					c.dof_focus_distance,
					c.dof_f_stop,
					c.dof_max_blur_px,
				] {
					mix(&mut h, v.to_bits() as u64);
				}
			}
			h
		};
		let (slot_idx, generation, env_changed) =
			self.acquire_free_slot_with_meter(needs_meter, scene_fp)?;
		let exposure_params = gpu_exposure.then_some(SceneExposureParams {
			analytic_luminance,
			dome_fill,
			premultiplied: premultiplied_scene,
			reset_adaptation: env_changed || !self.state.borrow().exposure_gpu_active.get(),
		});
		let node_count = u32::try_from(geometry.nodes.len() / SCENE_NODE_STRIDE)
			.map_err(|_| Error::out_of_range("scene node count exceeds u32"))?;
		let nodes_fp = (node_count > 0).then(|| {
			let mut h: u64 = 0xcbf2_9ce4_8422_2325;
			let mut mix = |v: u64| {
				h ^= v;
				h = h.wrapping_mul(0x0100_0000_01b3);
			};
			mix(u64::from(node_count));
			mix(u64::from(packed.tangents));
			for chunk in geometry.nodes.chunks(8) {
				let mut bytes = [0u8; 8];
				bytes[..chunk.len()].copy_from_slice(chunk);
				mix(u64::from_le_bytes(bytes));
			}
			h
		});
		let mut needs_transform = node_count > 0;
		let skin_record_count = packed.skin_record_count();
		let skin_palette_data = (mesh.is_some() && skin_record_count > 0)
			.then(|| glb.and_then(|(glb_scene, _)| glb_scene.animation().gpu_skin_palette()))
			.flatten();
		let mut skinning_params: Option<SceneSkinningParams> = None;
		let mut use_deformed_vertices = false;
		let mut pending_deformed_base_fp: Option<u64> = None;
		let mut pending_skin_palette_fp: Option<u64> = None;
		let upload = (|| {
			if mesh.is_none() {
				let (vertices, indices) = if empty {
					(&[][..], &[][..])
				} else {
					(packed.vertices.as_slice(), packed.indices(wireframe))
				};
				self.write_packed_mesh(slot_idx, vertices, indices)?;
			}
			let mut state = self.state.borrow_mut();
			let gfx = state.slots[slot_idx]
				.graphics
				.as_mut()
				.expect("mesh slot has graphics");
			if let Some((palette_bytes, palette_fp)) = skin_palette_data {
				let base_fp = packed.fingerprint();
				let vertex_bytes = packed.vertices.len();
				let reallocated = ensure_slot_device_mesh_buffer(
					&self.runtime.handle(),
					&mut gfx.deformed_vertex_buf,
					vertex_bytes,
					vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT
						| vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT
						| vk::BufferUsageFlagBits::TRANSFER_DST_BIT,
				)?;
				if reallocated {
					gfx.deformed_base_fp = None;
					gfx.skin_palette_fp = None;
				}
				let init_copy = gfx.deformed_base_fp != Some(base_fp);
				let needs_skin_dispatch =
					init_copy || gfx.skin_palette_fp != Some(palette_fp) || gfx.skin_palette_buf.is_none();
				if needs_skin_dispatch {
					gfx.skin_palette_fp = None;
					write_slot_mesh_buffer(
						&self.runtime.handle(),
						&mut gfx.skin_palette_buf,
						palette_bytes,
						vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
					)?;
					skinning_params = Some(SceneSkinningParams {
						record_count: skin_record_count,
						vertex_bytes: vertex_bytes as u64,
						palette_bytes: palette_bytes.len() as u64,
						init_copy,
					});
				}
				use_deformed_vertices = true;
				pending_deformed_base_fp = Some(base_fp);
				pending_skin_palette_fp = Some(palette_fp);
			}
			let instance_bytes = geometry.nodes.len() / SCENE_NODE_STRIDE * SURFACE_INSTANCE_STRIDE;
			let reuse_instances = nodes_fp.is_some()
				&& gfx.nodes_fingerprint == nodes_fp
				&& gfx.node_buf.is_some()
				&& gfx
					.instance_buf
					.as_ref()
					.is_some_and(|buf| buf.capacity >= instance_bytes);
			if reuse_instances {
				needs_transform = false;
				Ok(())
			} else {
				gfx.nodes_fingerprint = None;
				write_slot_mesh_buffer(
					&self.runtime.handle(),
					&mut gfx.node_buf,
					&geometry.nodes,
					vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
				)?;
				ensure_slot_mesh_buffer(
					&self.runtime.handle(),
					&mut gfx.instance_buf,
					instance_bytes,
					vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT | vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
				)
			}
		})();
		if let Err(e) = upload {
			self.release_slot(slot_idx, generation);
			return Err(e);
		}
		static ALLOW_PEEL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
		let allow_peel = *ALLOW_PEEL.get_or_init(|| std::env::var("OA_NO_PEEL").is_err());
		let mut state = self.state.borrow_mut();
		state.slots[slot_idx].scene_mesh = mesh;
		state.building = Some(Building {
			slot: slot_idx,
			generation,
			source: BuildingSource::Surface {
				scene_data,
				materials,
				draws,
				wireframe,
				grid: None,
				post: Box::new(post),
				msaa_samples,
				peel_transparency: allow_peel
					&& (refractive
						|| (glb_blend && glb.is_some_and(|(_, mode)| mode == GlbDisplayMode::Rendered))),
				shadow_layout,
				ssr_enabled,
				dof_enabled,
				hdr_mips: needs_hdr_mips,
				meter_copy: needs_meter && !gpu_exposure,
				environment,
				env_ibl,
				gi_atlas,
				transform: needs_transform.then_some(SceneTransformParams {
					node_count,
					tangents: packed.tangents,
					max_depth: geometry.max_depth,
				}),
				pending_nodes_fp: nodes_fp,
				skinning: skinning_params,
				use_deformed_vertices,
				pending_deformed_base_fp,
				pending_skin_palette_fp,
				clear,
				cull_camera: Box::new((mvp, frustum)),
				exposure_params,
				post_compute_params,
				overlay: preview.overlay.filter(|o| !o.is_empty()).map(Box::new),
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
					has_gpu_overlay: false,
					state: Rc::downgrade(&self.state),
					released: false,
				})
			}

			// ── Surface — multi-draw scene path ─────────────────────
			BuildingSource::Surface {
				scene_data,
				materials,
				draws,
				wireframe,
				grid,
				post,
				msaa_samples,
				peel_transparency,
				shadow_layout,
				ssr_enabled,
				dof_enabled,
				hdr_mips,
				meter_copy,
				environment,
				env_ibl,
				gi_atlas,
				transform,
				pending_nodes_fp,
				skinning,
				use_deformed_vertices,
				pending_deformed_base_fp,
				pending_skin_palette_fp,
				clear,
				cull_camera,
				exposure_params,
				post_compute_params,
				overlay,
			} => {
				let (mvp, frustum) = *cull_camera;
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
					let cull_p = msaa
						.as_ref()
						.map(|(_, _, pipelines)| &pipelines[3])
						.or(state.surface_cull_pipeline.as_ref())
						.ok_or_else(|| Error::failed_precondition("surface cull pipeline unavailable"))?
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
					let shadow_view = shadow_layout
						.map(|layout| gfx.target.ensure_shadow_map(layout.extent()))
						.transpose()?;
					let gbuffer_views = ssr_enabled
						.then(|| gfx.target.ensure_gbuffer())
						.transpose()?;
					let has_visible_blend_tris = draws
						.iter()
						.any(|draw| draw.is_blend && draw.camera_visible && draw.index_count >= 3);
					let dof_reuse_peel_depth =
						dof_enabled && peel_transparency && multisample.is_none() && has_visible_blend_tris;
					let dof_depth_view = if dof_reuse_peel_depth {
						Some(gfx.target.ensure_peel_layer0_view()?)
					} else {
						(dof_enabled && draws.iter().any(|draw| draw.is_blend))
							.then(|| gfx.target.ensure_dof_depth())
							.transpose()?
					};
					// Resolve the white-texture and depth fallback views.
					let white_view = state
						.white_texture
						.as_ref()
						.and_then(|t| t.native())
						.map(|n| n.view())
						.ok_or_else(|| {
							Error::failed_precondition("surface white fallback texture unavailable")
						})?;
					let dummy_depth_view = state
						.dummy_depth
						.as_ref()
						.map(|attachment| attachment.view)
						.ok_or_else(|| {
							Error::failed_precondition("surface depth fallback texture unavailable")
						})?;
					let post_fx_active = post_compute_params.any_active();
					let post_fx_views = if post_fx_active {
						let pc = state.slots[building.slot]
							.graphics
							.as_mut()
							.expect("graphics slot populated")
							.target
							.ensure_post_compute()?;
						[
							pc.bloom_mip_views[0],
							pc.ss_a.view,
							pc.ssr_add.view,
							pc.ssr_replace.view,
							pc.dof_result.view,
							pc.dof_coc.view,
						]
					} else {
						[white_view; 6]
					};
					{
						let gfx_r = state.slots[building.slot]
							.graphics
							.as_ref()
							.expect("graphics slot populated");
						let hdr_sample_view = gfx_r.target.hdr_sample_view;
						let depth_view = gfx_r.target.depth_view;
						let selection_view = gfx_r.target.selection.view;
						let gb_views = gbuffer_views.unwrap_or([selection_view, selection_view]);
						let trans_depth_view = dof_depth_view.unwrap_or(depth_view);
						let exposure_raw = state
							.exposure_state_buf
							.as_ref()
							.ok_or_else(|| Error::failed_precondition("exposure state buffer unavailable"))?
							.raw();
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
								exposure_raw,
								post_fx_views,
							)?;
						state.slots[building.slot]
							.graphics
							.as_mut()
							.expect("graphics slot populated")
							.post_set = post_set;
					}
					// Write scene descriptor set.
					let sh_zero = state
						.env_sh_zero
						.as_ref()
						.ok_or_else(|| Error::failed_precondition("env SH fallback buffer unavailable"))?
						.raw();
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
							shadow_view.unwrap_or(dummy_depth_view),
							[
								refraction_view.unwrap_or(white_view),
								refraction_depth.unwrap_or(dummy_depth_view),
							],
							gi_atlas.as_ref().map_or(white_view, |image| image.view()),
							[
								env_ibl.as_ref().map_or(white_view, |(_, p)| p.sample_view),
								env_ibl.as_ref().map_or(white_view, |(lut, _)| lut.view()),
							],
							env_ibl.as_ref().map_or(sh_zero, |(_, p)| p.sh_buffer),
							env_ibl.as_ref().map_or(0, |(_, p)| p.sh_result_offset),
						)?;
					sampled_images.extend(environment);
					sampled_images.extend(gi_atlas);
					sampled_images.extend(env_ibl.as_ref().map(|(lut, _)| lut.clone()));
					state.slots[building.slot].env_prefiltered = env_ibl.as_ref().map(|(_, p)| p.clone());
					// Pack all scene materials into one flat MaterialParams[] SSBO and
					// deduplicate their sampled textures into the set-0 bindless table.
					let mut bindless_textures: Vec<(vk::ImageView, MaterialMipFilter)> =
						vec![(white_view, MaterialMipFilter::Base)];
					let mut bindless_lookup: HashMap<(u64, u8), u32> = HashMap::new();
					bindless_lookup.insert((white_view.as_raw(), MaterialMipFilter::Base as u8), 0);
					let mut material_ssbo_bytes = vec![0u8; materials.len().max(1) * MATERIAL_PARAMS_SIZE];
					for (mat_index, mat) in materials.iter().enumerate() {
						let base = mat_index * MATERIAL_PARAMS_SIZE;
						material_ssbo_bytes[base..base + MATERIAL_PARAMS_SIZE]
							.copy_from_slice(&mat.material_data);
						let registered = |handle: Option<TextureHandle>| {
							handle
								.and_then(|h| state.textures.get(&h))
								.and_then(Texture::native)
						};
						for slot_i in 0..10 {
							let image = mat.images[slot_i].clone().or_else(|| {
								mat
									.textures
									.get(slot_i)
									.copied()
									.flatten()
									.and_then(|id| registered(Some(id)))
							});
							let tex_idx = if let Some(img) = image {
								let view = img.view();
								let filter = mat.mip_filters[slot_i];
								sampled_images.push(img);
								let key = (view.as_raw(), filter as u8);
								if let Some(&existing) = bindless_lookup.get(&key) {
									existing
								} else {
									let next_idx = u32::try_from(bindless_textures.len())
										.map_err(|_| Error::resource_exhausted("bindless texture table overflow"))?;
									if next_idx >= BINDLESS_TEXTURE_CAPACITY {
										return Err(Error::resource_exhausted(
											"scene unique material texture count exceeds bindless table capacity",
										));
									}
									bindless_textures.push((view, filter));
									bindless_lookup.insert(key, next_idx);
									next_idx
								}
							} else {
								0
							};
							let off = base + MATERIAL_TEX_IDX_OFF + slot_i * 4;
							material_ssbo_bytes[off..off + 4].copy_from_slice(&tex_idx.to_le_bytes());
						}
					}
					let mat_ssbo_raw = {
						let gfx = state.slots[building.slot]
							.graphics
							.as_mut()
							.ok_or_else(|| {
								Error::failed_precondition("surface graphics slot missing (material)")
							})?;
						write_slot_mesh_buffer(
							&handle,
							&mut gfx.material_ssbo,
							&material_ssbo_bytes,
							vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
						)?;
						gfx
							.material_ssbo
							.as_ref()
							.expect("material SSBO allocated")
							.raw()
					};
					state
						.surface_descriptors
						.as_ref()
						.unwrap()
						.write_scene_materials(
							building.slot,
							mat_ssbo_raw,
							material_ssbo_bytes.len() as u64,
							&bindless_textures,
							white_view,
						)?;
					let mut draw_cmds: Vec<SceneDrawCmd> = Vec::with_capacity(draws.len());
					for draw in &draws {
						draw_cmds.push(SceneDrawCmd {
							index_start: draw.index_start,
							index_count: draw.index_count,
							instance: draw.instance,
							push_data: draw.push_data,
							material_index: draw.mat_index as u32,
							is_blend: draw.is_blend,
							refracts: draw.refracts,
							split_transmission_faces: draw.split_transmission_faces,
							camera_visible: draw.camera_visible,
							cull_back: draw.cull_back,
							is_alpha_masked: draw.is_alpha_masked,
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
								push_data: *push_data,
							})
						}
						None => None,
					};
					// Record and submit. Zero-hitch OA DNA background specialization:
					// render with the precompiled uber-shader while `oa-jit-compile`
					// specializes `scene_post.frag.slang` for `post_flags`, then swap in
					// the dead-code-eliminated pipeline cleanly at the frame boundary.
					let uber_post = state
						.scene_post_pipeline
						.as_ref()
						.ok_or_else(|| Error::failed_precondition("scene-post pipeline unavailable"))?;
					let post_flags = post
						.get(0..4)
						.and_then(|bytes| bytes.try_into().ok())
						.map(u32::from_le_bytes);
					let specialized_post = post_flags.and_then(|flags| {
						let post_l = state._post_layouts.as_ref()?;
						let surf_l = state._surface_layouts.as_ref()?;
						handle.jit_admit_scene_post_pipeline(flags, post_l.sampler_layout, surf_l.scene_layout)
					});
					let (post_pipeline, post_layout) = match specialized_post.as_ref() {
						Some(specialized) => (specialized.raw(), specialized.layout()),
						None => (uber_post.raw(), uber_post.layout()),
					};
					let shadow = shadow_layout
						.map(|layout| {
							let projections = std::array::from_fn(|i| {
								let offset = SCENE_LIGHTS_SHADOW_VP_OFF + i * 64;
								let mut matrix = [0; 64];
								matrix.copy_from_slice(&scene_data[offset..offset + 64]);
								matrix
							});
							let pipeline = state
								.scene_shadow_pipeline
								.as_ref()
								.ok_or_else(|| Error::failed_precondition("scene shadow pipeline unavailable"))?;
							let opaque = state.scene_shadow_opaque_pipeline.as_ref().ok_or_else(|| {
								Error::failed_precondition("scene shadow opaque pipeline unavailable")
							})?;
							Ok::<_, Error>(SceneShadowDraw {
								pipeline: pipeline.raw(),
								opaque_pipeline: opaque.raw(),
								projections,
								layout,
							})
						})
						.transpose()?;
					let selection_mask_draws: Vec<SceneSelectionMaskDraw> = draws
						.iter()
						.filter(|draw| draw.camera_visible && draw.highlight_bits != 0)
						.map(|draw| {
							let mut push_data = draw.push_data;
							push_data[112..116].copy_from_slice(&draw.highlight_bits.to_le_bytes());
							SceneSelectionMaskDraw {
								index_start: draw.index_start,
								index_count: draw.index_count,
								instance: draw.instance,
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
					let pick_enabled = state.pick_buffer_enabled.get();
					let pick_draws: Vec<SceneSelectionMaskDraw> = if pick_enabled {
						draws
							.iter()
							.filter(|draw| draw.camera_visible)
							.map(|draw| {
								let mut push_data = draw.push_data;
								let pick_id = draw.instance.saturating_add(1);
								push_data[112..116].copy_from_slice(&pick_id.to_le_bytes());
								SceneSelectionMaskDraw {
									index_start: draw.index_start,
									index_count: draw.index_count,
									instance: draw.instance,
									push_data,
								}
							})
							.collect()
					} else {
						Vec::new()
					};
					let pick_pass = if pick_enabled {
						if state.scene_pick_pipeline.is_none() {
							state.scene_pick_pipeline = Some(handle.create_scene_pick_pipeline(pl, false)?);
						}
						if state.scene_pick_wire_pipeline.is_none() {
							state.scene_pick_wire_pipeline = Some(handle.create_scene_pick_pipeline(pl, true)?);
						}
						let pick_pipe = if wireframe {
							state
								.scene_pick_wire_pipeline
								.as_ref()
								.expect("pick wire pipeline created")
						} else {
							state
								.scene_pick_pipeline
								.as_ref()
								.expect("pick pipeline created")
						}
						.raw();
						state.slots[building.slot]
							.graphics
							.as_mut()
							.expect("graphics slot populated")
							.target
							.ensure_pick()?;
						Some((pick_pipe, pick_draws.as_slice()))
					} else {
						None
					};
					let overlay_draw = if let Some(ov) = overlay.as_deref() {
						if state.scene_overlay_mesh_pipeline.is_none() {
							state.scene_overlay_mesh_pipeline =
								Some(handle.create_scene_overlay_pipeline(false)?);
						}
						if state.scene_overlay_line_pipeline.is_none() {
							state.scene_overlay_line_pipeline = Some(handle.create_scene_overlay_pipeline(true)?);
						}
						if state.overlay_mesh_vb.is_none() || state.overlay_mesh_ib.is_none() {
							let (vb_bytes, ib_bytes, layout) = build_overlay_unit_meshes();
							let vb = handle
								.allocate_mesh_buffer(vb_bytes.len(), vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT)?;
							vb.write_and_flush(&vb_bytes)?;
							let ib = handle
								.allocate_mesh_buffer(ib_bytes.len(), vk::BufferUsageFlagBits::INDEX_BUFFER_BIT)?;
							ib.write_and_flush(&ib_bytes)?;
							state.overlay_mesh_vb = Some(vb);
							state.overlay_mesh_ib = Some(ib);
							state.overlay_mesh_layout = layout;
						}
						let sphere_count = ov.sphere_instances.len() as u32;
						let bone_count = ov.bone_instances.len() as u32;
						let total_instances = (sphere_count + bone_count).max(1) as usize;
						let mut inst_bytes = Vec::with_capacity(total_instances * OVERLAY_INSTANCE_STRIDE);
						for inst in ov.sphere_instances.iter().chain(ov.bone_instances.iter()) {
							for f in inst {
								inst_bytes.extend_from_slice(&f.to_le_bytes());
							}
						}
						if inst_bytes.is_empty() {
							inst_bytes.resize(OVERLAY_INSTANCE_STRIDE, 0);
						}
						let gfx_slot = state.slots[building.slot]
							.graphics
							.as_mut()
							.expect("graphics slot populated");
						write_slot_mesh_buffer(
							&handle,
							&mut gfx_slot.overlay_instance_buf,
							&inst_bytes,
							vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT,
						)?;
						let line_count = ov.line_vertices.len() as u32;
						let line_vb = if line_count > 0 {
							let mut line_bytes =
								Vec::with_capacity(ov.line_vertices.len() * OVERLAY_VERTEX_STRIDE);
							for v in &ov.line_vertices {
								for f in v {
									line_bytes.extend_from_slice(&f.to_le_bytes());
								}
							}
							write_slot_mesh_buffer(
								&handle,
								&mut gfx_slot.overlay_line_buf,
								&line_bytes,
								vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT,
							)?;
							gfx_slot
								.overlay_line_buf
								.as_ref()
								.expect("overlay line buffer populated")
								.raw()
						} else {
							vk::Buffer::default()
						};
						let mut ov_push = [0u8; 96];
						for (row_idx, row) in mvp.m.iter().enumerate() {
							for (col_idx, &val) in row.iter().enumerate() {
								let off = (row_idx * 4 + col_idx) * 4;
								ov_push[off..off + 4].copy_from_slice(&val.to_le_bytes());
							}
						}
						for (i, c) in ov.key_dir.iter().enumerate() {
							ov_push[64 + i * 4..68 + i * 4].copy_from_slice(&c.to_le_bytes());
						}
						ov_push[76..80].copy_from_slice(&ov.edge_width_px.to_le_bytes());
						for (i, c) in ov.fill_dir.iter().enumerate() {
							ov_push[80 + i * 4..84 + i * 4].copy_from_slice(&c.to_le_bytes());
						}
						ov_push[92..96].copy_from_slice(&0.0f32.to_le_bytes());
						let (sphere_idx_cnt, bone_idx_first, bone_idx_cnt, bone_vtx_off) =
							state.overlay_mesh_layout;
						let mesh_pipe = state
							.scene_overlay_mesh_pipeline
							.as_ref()
							.expect("overlay mesh pipeline created");
						let line_pipe = state
							.scene_overlay_line_pipeline
							.as_ref()
							.expect("overlay line pipeline created");
						Some(SceneOverlayDraw {
							mesh_pipeline: mesh_pipe.raw(),
							line_pipeline: line_pipe.raw(),
							pipeline_layout: mesh_pipe.layout(),
							push_data: ov_push,
							mesh_vertex_buffer: state
								.overlay_mesh_vb
								.as_ref()
								.expect("overlay mesh vb")
								.raw(),
							mesh_index_buffer: state
								.overlay_mesh_ib
								.as_ref()
								.expect("overlay mesh ib")
								.raw(),
							instance_buffer: state.slots[building.slot]
								.graphics
								.as_ref()
								.expect("graphics slot")
								.overlay_instance_buf
								.as_ref()
								.expect("overlay instance buffer")
								.raw(),
							sphere_index_count: sphere_idx_cnt,
							sphere_instance_count: sphere_count,
							bone_index_first: bone_idx_first,
							bone_index_count: bone_idx_cnt,
							bone_vertex_offset: bone_vtx_off,
							bone_instance_first: sphere_count,
							bone_instance_count: bone_count,
							line_vertex_buffer: line_vb,
							line_vertex_count: line_count,
						})
					} else {
						None
					};
					let has_gpu_overlay = overlay_draw.is_some();
					let gbuffer_pipeline = ssr_enabled
						.then(|| {
							state
								.scene_gbuffer_pipeline
								.as_ref()
								.map(GraphicsPipeline::raw)
								.ok_or_else(|| Error::failed_precondition("scene-gbuffer pipeline unavailable"))
						})
						.transpose()?;
					let mrt_pipelines = (ssr_enabled && multisample.is_none() && !wireframe)
						.then(|| {
							state
								.surface_mrt_pipelines
								.as_ref()
								.map(|[opaque, cull]| (opaque.raw(), cull.raw()))
								.ok_or_else(|| Error::failed_precondition("surface-mrt pipeline unavailable"))
						})
						.transpose()?;
					let dof_depth_pipeline = (!dof_reuse_peel_depth && dof_depth_view.is_some())
						.then(|| {
							state
								.scene_shadow_pipeline
								.as_ref()
								.map(GraphicsPipeline::raw)
								.ok_or_else(|| Error::failed_precondition("scene shadow pipeline unavailable"))
						})
						.transpose()?;
					let color_readback = state.color_readback;
					let supports_indirect_cull = state.supports_indirect_cull;
					let surface_scene_layout = state._surface_layouts.as_ref().map(|l| l.scene_layout);
					let mut retained_fused_ss: Option<Arc<ComputePipeline>> = None;
					let RendererState {
						scene_transparency,
						slots,
						transform_descriptors,
						transform_pipeline,
						skinning_descriptors,
						skinning_pipeline,
						hiz_descriptors,
						hiz_pipeline,
						cull_descriptors,
						cull_pipeline,
						exposure_descriptors,
						exposure_hist_pipeline,
						exposure_adapt_pipeline,
						exposure_adapt_set,
						exposure_hist_buf,
						exposure_state_buf,
						exposure_hist_initialized,
						exposure_gpu_active,
						post_compute_descriptors,
						post_compute_pipelines,
						..
					} = &mut *state;

					// Build 2-pass GPU compute auto-exposure pass when active.
					let exposure_pass = if let (
						Some(exp_params),
						Some(ed),
						Some(hist_pipe),
						Some(adapt_pipe),
						Some(hist_buf),
						Some(state_buf),
					) = (
						exposure_params.as_ref(),
						exposure_descriptors.as_ref(),
						exposure_hist_pipeline.as_ref(),
						exposure_adapt_pipeline.as_ref(),
						exposure_hist_buf.as_ref(),
						exposure_state_buf.as_ref(),
					) {
						let gfx = slots[building.slot]
							.graphics
							.as_ref()
							.expect("graphics slot populated");
						let hist_set = ed.write_hist(building.slot, gfx.target.hdr_view, hist_buf.raw())?;
						let mut hist_push = [0u8; 16];
						hist_push[0..4].copy_from_slice(&gfx.target.width.to_le_bytes());
						hist_push[4..8].copy_from_slice(&gfx.target.height.to_le_bytes());
						hist_push[8..12].copy_from_slice(&exp_params.dome_fill.to_le_bytes());
						hist_push[12..16].copy_from_slice(&u32::from(exp_params.premultiplied).to_le_bytes());
						let mut adapt_push = [0u8; 16];
						adapt_push[0..4].copy_from_slice(&exp_params.analytic_luminance.to_le_bytes());
						adapt_push[4..8].copy_from_slice(&AUTO_EXPOSURE_TARGET.to_le_bytes());
						adapt_push[8..12]
							.copy_from_slice(&u32::from(exp_params.reset_adaptation).to_le_bytes());
						Some(SceneExposurePass {
							hist_pipeline: hist_pipe.raw(),
							hist_layout: hist_pipe.layout(),
							hist_set,
							hist_push,
							adapt_pipeline: adapt_pipe.raw(),
							adapt_layout: adapt_pipe.layout(),
							adapt_set: *exposure_adapt_set,
							adapt_push,
							hist_buffer: hist_buf.raw(),
							state_buffer: state_buf.raw(),
							init_clear_hist: !*exposure_hist_initialized,
						})
					} else {
						None
					};

					// Build GPU frustum + two-phase Hi-Z occlusion culling & indirect
					// draw compaction passes for non-wireframe opaque scenes.
					let (mut hiz_pass, cull_pass) = if supports_indirect_cull
						&& !wireframe
						&& let (Some(hd), Some(hp), Some(cd), Some(cp)) = (
							hiz_descriptors.as_ref(),
							hiz_pipeline.as_ref(),
							cull_descriptors.as_ref(),
							cull_pipeline.as_ref(),
						) {
						let opaque_indices: Vec<usize> = draws
							.iter()
							.enumerate()
							.filter(|(_, d)| !d.is_blend)
							.map(|(i, _)| i)
							.collect();
						if !opaque_indices.is_empty() {
							// Group opaque draws into contiguous (cull_back, mat_index) buckets,
							// ordered front-to-back by each bucket's nearest draw for Early-Z.
							let mut by_key: HashMap<(bool, usize), Vec<usize>> = HashMap::new();
							for idx in opaque_indices {
								let d = &draws[idx];
								by_key
									.entry((d.cull_back, d.mat_index))
									.or_default()
									.push(idx);
							}
							let mut groups: Vec<((bool, usize), f32, Vec<usize>)> = by_key
								.into_iter()
								.map(|(key, list)| {
									let min_depth = list
										.iter()
										.map(|&i| draws[i].view_depth)
										.fold(f32::INFINITY, f32::min);
									(key, min_depth, list)
								})
								.collect();
							groups.sort_by(|a, b| {
								b.0
									.0
									.cmp(&a.0.0)
									.then_with(|| a.1.total_cmp(&b.1))
									.then_with(|| a.0.1.cmp(&b.0.1))
							});
							let opaque_count = draws.iter().filter(|d| !d.is_blend).count();
							let bucket_count = groups.len();
							let mut buckets = Vec::with_capacity(bucket_count);
							let mut cull_inputs_bytes = Vec::with_capacity(opaque_count * 48);
							let mut running_offset = 0u32;
							for (b_idx, ((cull_back, mat_index), _, list)) in groups.into_iter().enumerate() {
								let max_count = list.len() as u32;
								buckets.push(SceneIndirectBucket {
									cull_back,
									material_index: mat_index as u32,
									offset: running_offset,
									max_count,
									bucket_index: b_idx as u32,
								});
								for draw_i in list {
									let d = &draws[draw_i];
									cull_inputs_bytes.extend_from_slice(&d.index_start.to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&d.index_count.to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&d.instance.to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&(b_idx as u32).to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&d.local_center[0].to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&d.local_center[1].to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&d.local_center[2].to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&d.local_radius.to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&running_offset.to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&u32::from(d.is_skinned).to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&0u32.to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&0u32.to_le_bytes());
								}
								running_offset += max_count;
							}
							let inputs_fp = {
								let mut h = 0xcbf2_9ce4_8422_2325_u64;
								for chunk in cull_inputs_bytes.chunks(8) {
									let mut b = [0u8; 8];
									b[..chunk.len()].copy_from_slice(chunk);
									h ^= u64::from_le_bytes(b);
									h = h.wrapping_mul(0x0100_0000_01b3);
								}
								h
							};
							let gfx = slots[building.slot]
								.graphics
								.as_mut()
								.expect("graphics slot populated");
							let scene_w = gfx.target.width;
							let scene_h = gfx.target.height;
							let depth_view = gfx.target.depth_view;
							let hiz = gfx.target.ensure_hiz()?;
							let hiz_image = hiz.image;
							let hiz_sample_view = hiz.sample_view;
							let hiz_w = hiz.width;
							let hiz_h = hiz.height;
							let hiz_mips = hiz.mip_levels;
							let hiz_old_layout = hiz.layout;
							let prev_hiz_vp = hiz.vp;
							let mip_views = hiz.mip_views.clone();
							let need_hiz_writes = gfx.hiz_written_image != Some(hiz_image);
							let mut hiz_steps = Vec::with_capacity(hiz_mips as usize);
							let mut sw = scene_w;
							let mut sh = scene_h;
							for mip in 0..hiz_mips as usize {
								let dw = (hiz_w >> mip).max(1);
								let dh = (hiz_h >> mip).max(1);
								let (src_view, src_layout) = if mip == 0 {
									(depth_view, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
								} else {
									(
										mip_views[mip - 1],
										vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
									)
								};
								let set = if need_hiz_writes {
									hd.write_mip(building.slot, mip, src_view, src_layout, mip_views[mip])?
								} else {
									hd.set_for(building.slot, mip)?
								};
								hiz_steps.push(SceneHizMipStep {
									descriptor_set: set,
									src_width: sw,
									src_height: sh,
									dst_width: dw,
									dst_height: dh,
								});
								sw = dw;
								sh = dh;
							}
							gfx.hiz_written_image = Some(hiz_image);

							if gfx.cull_inputs_fp != Some(inputs_fp) || gfx.cull_inputs_buf.is_none() {
								write_slot_mesh_buffer(
									&handle,
									&mut gfx.cull_inputs_buf,
									&cull_inputs_bytes,
									vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
								)?;
								gfx.cull_inputs_fp = Some(inputs_fp);
							}
							let indirect_bytes = opaque_count * 20;
							let counts_bytes = bucket_count * 4;
							let occluded_bytes = (1 + opaque_count) * 4;
							ensure_slot_device_mesh_buffer(
								&handle,
								&mut gfx.indirect_cmds_buf,
								indirect_bytes,
								vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT
									| vk::BufferUsageFlagBits::INDIRECT_BUFFER_BIT,
							)?;
							ensure_slot_device_mesh_buffer(
								&handle,
								&mut gfx.indirect_counts_buf,
								counts_bytes,
								vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT
									| vk::BufferUsageFlagBits::INDIRECT_BUFFER_BIT
									| vk::BufferUsageFlagBits::TRANSFER_DST_BIT,
							)?;
							ensure_slot_device_mesh_buffer(
								&handle,
								&mut gfx.occluded_buf,
								occluded_bytes,
								vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT
									| vk::BufferUsageFlagBits::TRANSFER_DST_BIT,
							)?;
							let params_total = (SCENE_CULL_PARAMS_STRIDE * 2) as usize;
							ensure_slot_mesh_buffer(
								&handle,
								&mut gfx.cull_params_buf,
								params_total,
								vk::BufferUsageFlagBits::UNIFORM_BUFFER_BIT,
							)?;
							let enable_two_phase = prev_hiz_vp.is_some()
								&& multisample.is_none()
								&& hiz_old_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
							let mut params_bytes = vec![0u8; params_total];
							pack_cull_params(
								&mut params_bytes[0..192],
								prev_hiz_vp.as_ref().unwrap_or(&mvp),
								&frustum,
								opaque_count as u32,
								hiz_w,
								hiz_h,
								hiz_mips,
								enable_two_phase,
								0,
							);
							pack_cull_params(
								&mut params_bytes
									[SCENE_CULL_PARAMS_STRIDE as usize..SCENE_CULL_PARAMS_STRIDE as usize + 192],
								&mvp,
								&frustum,
								opaque_count as u32,
								hiz_w,
								hiz_h,
								hiz_mips,
								true,
								1,
							);
							let params_buf = gfx
								.cull_params_buf
								.as_ref()
								.expect("cull params buffer allocated");
							params_buf.write_and_flush(&params_bytes)?;
							let inst_buf = gfx
								.instance_buf
								.as_ref()
								.expect("scene instance buffer populated");
							let inputs_buf = gfx
								.cull_inputs_buf
								.as_ref()
								.expect("cull inputs buffer populated");
							let indirect_buf = gfx
								.indirect_cmds_buf
								.as_ref()
								.expect("indirect cmds buffer allocated");
							let counts_buf = gfx
								.indirect_counts_buf
								.as_ref()
								.expect("indirect counts buffer allocated");
							let occluded_buf = gfx
								.occluded_buf
								.as_ref()
								.expect("occluded buffer allocated");
							let phase0_set = cd.write_phase(
								building.slot,
								0,
								params_buf.raw(),
								0,
								inst_buf.raw(),
								inst_buf.capacity as u64,
								inputs_buf.raw(),
								cull_inputs_bytes.len() as u64,
								hiz_sample_view,
								indirect_buf.raw(),
								indirect_bytes as u64,
								counts_buf.raw(),
								counts_bytes as u64,
								occluded_buf.raw(),
								occluded_bytes as u64,
							)?;
							let phase1_set = enable_two_phase
								.then(|| {
									cd.write_phase(
										building.slot,
										1,
										params_buf.raw(),
										SCENE_CULL_PARAMS_STRIDE,
										inst_buf.raw(),
										inst_buf.capacity as u64,
										inputs_buf.raw(),
										cull_inputs_bytes.len() as u64,
										hiz_sample_view,
										indirect_buf.raw(),
										indirect_bytes as u64,
										counts_buf.raw(),
										counts_bytes as u64,
										occluded_buf.raw(),
										occluded_bytes as u64,
									)
								})
								.transpose()?;
							let group_count = (opaque_count as u32).div_ceil(SCENE_CULL_WORKGROUP[0]);
							let shared_opaque_push = build_surface_push(&mvp, &Mat4::identity());
							(
								Some(SceneHizPass {
									pipeline: hp.raw(),
									pipeline_layout: hp.layout(),
									hiz_image,
									mip_levels: hiz_mips,
									old_layout: hiz_old_layout,
									steps: hiz_steps,
								}),
								Some(SceneCullPass {
									pipeline: cp.raw(),
									pipeline_layout: cp.layout(),
									phase0_set,
									phase1_set,
									group_count,
									indirect_buffer: indirect_buf.raw(),
									counts_buffer: counts_buf.raw(),
									counts_bytes: counts_bytes as u64,
									occluded_buffer: occluded_buf.raw(),
									push_data: shared_opaque_push,
									buckets,
								}),
							)
						} else {
							(None, None)
						}
					} else {
						(None, None)
					};

					// Ensure dual min/max Hi-Z is built when SSR needs it even if indirect culling didn't run.
					if post_compute_params.do_ssr
						&& hiz_pass.is_none()
						&& let (Some(hd), Some(hp)) = (hiz_descriptors.as_ref(), hiz_pipeline.as_ref())
					{
						let gfx = slots[building.slot]
							.graphics
							.as_mut()
							.expect("graphics slot populated");
						let scene_w = gfx.target.width;
						let scene_h = gfx.target.height;
						let depth_view = gfx.target.depth_view;
						let hiz = gfx.target.ensure_hiz()?;
						let hiz_image = hiz.image;
						let hiz_w = hiz.width;
						let hiz_h = hiz.height;
						let hiz_mips = hiz.mip_levels;
						let hiz_old_layout = hiz.layout;
						let mip_views = hiz.mip_views.clone();
						let need_hiz_writes = gfx.hiz_written_image != Some(hiz_image);
						let mut hiz_steps = Vec::with_capacity(hiz_mips as usize);
						let mut sw = scene_w;
						let mut sh = scene_h;
						for mip in 0..hiz_mips as usize {
							let dw = (hiz_w >> mip).max(1);
							let dh = (hiz_h >> mip).max(1);
							let (src_view, src_layout) = if mip == 0 {
								(depth_view, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
							} else {
								(
									mip_views[mip - 1],
									vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
								)
							};
							let set = if need_hiz_writes {
								hd.write_mip(building.slot, mip, src_view, src_layout, mip_views[mip])?
							} else {
								hd.set_for(building.slot, mip)?
							};
							hiz_steps.push(SceneHizMipStep {
								descriptor_set: set,
								src_width: sw,
								src_height: sh,
								dst_width: dw,
								dst_height: dh,
							});
							sw = dw;
							sh = dh;
						}
						gfx.hiz_written_image = Some(hiz_image);
						hiz_pass = Some(SceneHizPass {
							pipeline: hp.raw(),
							pipeline_layout: hp.layout(),
							hiz_image,
							mip_levels: hiz_mips,
							old_layout: hiz_old_layout,
							steps: hiz_steps,
						});
					}

					// Build split compute post-processing pass (bloom, SSAO/SSGI, Hi-Z SSR, DoF, sun-occ).
					let post_compute_pass = if post_fx_active
						&& let (Some(pcd), Some(pcp), Some(exp_buf)) = (
							post_compute_descriptors.as_ref(),
							post_compute_pipelines.as_ref(),
							exposure_state_buf.as_ref(),
						) {
						let gfx = slots[building.slot]
							.graphics
							.as_ref()
							.expect("graphics slot populated");
						let full_w = gfx.target.width;
						let full_h = gfx.target.height;
						let hdr_sample_view = gfx.target.hdr_sample_view;
						let depth_view = gfx.target.depth_view;
						let selection_view = gfx.target.selection.view;
						let gb_views = gbuffer_views.unwrap_or([selection_view, selection_view]);
						let trans_depth_view = dof_depth_view.unwrap_or(depth_view);
						let (hiz_sample_view, hiz_w, hiz_h, hiz_mips) = match gfx.target.hiz.as_ref() {
							Some(h) if hiz_pass.is_some() => (h.sample_view, h.width, h.height, h.mip_levels),
							_ => (white_view, 0, 0, 0),
						};
						let pc_t = gfx
							.target
							.post_compute
							.as_ref()
							.expect("post compute targets populated");
						let fx_views = [
							pc_t.ss_a.view,
							pc_t.ss_b.view,
							pc_t.ssr_add.view,
							pc_t.ssr_replace.view,
							pc_t.dof_result.view,
							pc_t.dof_coc.view,
							pc_t.dof_tile_a.view,
							pc_t.dof_tile_b.view,
						];
						let fx_images = [
							pc_t.ss_a.image,
							pc_t.ss_b.image,
							pc_t.ssr_add.image,
							pc_t.ssr_replace.image,
							pc_t.dof_result.image,
							pc_t.dof_coc.image,
							pc_t.dof_tile_a.image,
							pc_t.dof_tile_b.image,
						];
						let fx_set = pcd.write_fx(
							building.slot,
							hdr_sample_view,
							depth_view,
							hiz_sample_view,
							gb_views,
							trans_depth_view,
							exp_buf.raw(),
							fx_views,
						)?;
						let sun_occ = post_compute_params.sun_flare_xy.map(|sun| {
							let aspect_x = full_w as f32 / full_h.max(1) as f32;
							let tap_y = (sun[2] * 0.75).max(1.0 / full_h.max(1) as f32);
							let tap_x = tap_y / aspect_x;
							let mut push = [0u8; 20];
							push[0..4].copy_from_slice(&sun[0].to_le_bytes());
							push[4..8].copy_from_slice(&sun[1].to_le_bytes());
							push[8..12].copy_from_slice(&tap_x.to_le_bytes());
							push[12..16].copy_from_slice(&tap_y.to_le_bytes());
							push[16..20].copy_from_slice(&1u32.to_le_bytes());
							(pcp.sun_occ.raw(), pcp.sun_occ.layout(), push)
						});
						let bloom = if post_compute_params.do_bloom {
							let mips = pc_t.bloom_mips as usize;
							let mut steps = Vec::with_capacity(mips * 2);
							let mut step_idx = 0usize;
							for mip in 0..mips {
								let src_v = if mip == 0 {
									hdr_sample_view
								} else {
									pc_t.bloom_mip_views[mip - 1]
								};
								let dst_v = pc_t.bloom_mip_views[mip];
								let [dw, dh] = pc_t.bloom_dims[mip];
								let set =
									pcd.write_bloom_step(building.slot, step_idx, src_v, dst_v, exp_buf.raw())?;
								step_idx += 1;
								let mut push = [0u8; 32];
								let mode = if mip == 0 { 0u32 } else { 1u32 };
								push[0..4].copy_from_slice(&mode.to_le_bytes());
								push[4..8].copy_from_slice(&dw.to_le_bytes());
								push[8..12].copy_from_slice(&dh.to_le_bytes());
								push[12..16].copy_from_slice(&post_compute_params.bloom_threshold.to_le_bytes());
								push[16..20].copy_from_slice(&post_compute_params.pc_exposure.to_le_bytes());
								push[20..24]
									.copy_from_slice(&u32::from(post_compute_params.gpu_exposure).to_le_bytes());
								push[24..28].copy_from_slice(&0.85_f32.to_le_bytes());
								steps.push(SceneBloomStep {
									descriptor_set: set,
									dst_mip: mip as u32,
									dst_width: dw,
									dst_height: dh,
									push_data: push,
								});
							}
							for mip in (0..mips.saturating_sub(1)).rev() {
								let src_v = pc_t.bloom_mip_views[mip + 1];
								let dst_v = pc_t.bloom_mip_views[mip];
								let [dw, dh] = pc_t.bloom_dims[mip];
								let set =
									pcd.write_bloom_step(building.slot, step_idx, src_v, dst_v, exp_buf.raw())?;
								step_idx += 1;
								let mut push = [0u8; 32];
								push[0..4].copy_from_slice(&2u32.to_le_bytes());
								push[4..8].copy_from_slice(&dw.to_le_bytes());
								push[8..12].copy_from_slice(&dh.to_le_bytes());
								push[12..16].copy_from_slice(&post_compute_params.bloom_threshold.to_le_bytes());
								push[16..20].copy_from_slice(&post_compute_params.pc_exposure.to_le_bytes());
								push[20..24]
									.copy_from_slice(&u32::from(post_compute_params.gpu_exposure).to_le_bytes());
								push[24..28].copy_from_slice(&0.85_f32.to_le_bytes());
								steps.push(SceneBloomStep {
									descriptor_set: set,
									dst_mip: mip as u32,
									dst_width: dw,
									dst_height: dh,
									push_data: push,
								});
							}
							Some((pcp.bloom.raw(), pcp.bloom.layout(), steps))
						} else {
							None
						};
						let (ss_lighting, ss_blur, ss_fused, ss_route_timing) =
							if post_compute_params.do_ao || post_compute_params.do_gi {
								let flags = u32::from(post_compute_params.do_ao)
									| (u32::from(post_compute_params.do_gi) << 1)
									| (u32::from(post_compute_params.premultiplied) << 2)
									| (u32::from(post_compute_params.gpu_exposure) << 3);
								let mut push52 = [0u8; 52];
								push52[0..4].copy_from_slice(&full_w.to_le_bytes());
								push52[4..8].copy_from_slice(&full_h.to_le_bytes());
								push52[8..12].copy_from_slice(&pc_t.half_width.to_le_bytes());
								push52[12..16].copy_from_slice(&pc_t.half_height.to_le_bytes());
								push52[16..20].copy_from_slice(&flags.to_le_bytes());
								push52[20..24].copy_from_slice(&post_compute_params.ao_radius.to_le_bytes());
								push52[24..28].copy_from_slice(&post_compute_params.pc_exposure.to_le_bytes());
								for (i, v) in post_compute_params.proj.iter().enumerate() {
									push52[28 + i * 4..32 + i * 4].copy_from_slice(&v.to_le_bytes());
								}
								let admission = if post_compute_params.ao_softness > 0.0
									&& let Some(scene_l) = surface_scene_layout
								{
									handle.jit_admit_fused_ss_post(
										flags,
										post_compute_params.ao_softness,
										pc_t.half_width,
										pc_t.half_height,
										pcd.fx_layout,
										scene_l,
									)
								} else {
									None
								};
								match admission {
									Some(RenderComputeAdmission::Fused {
										pipeline,
										workgroup,
										signature,
									}) => {
										let mut push56 = [0u8; 56];
										push56[0..52].copy_from_slice(&push52);
										push56[52..56].copy_from_slice(&post_compute_params.ao_softness.to_le_bytes());
										let raw_fused = (pipeline.raw(), pipeline.layout(), push56, workgroup);
										retained_fused_ss = Some(pipeline);
										(
											None,
											None,
											Some(raw_fused),
											Some((signature, ObservedRoute::Specialized)),
										)
									}
									other => {
										let timing = match other {
											Some(RenderComputeAdmission::Split { signature }) => {
												Some((signature, ObservedRoute::Tape))
											}
											_ => None,
										};
										let blur = (post_compute_params.ao_softness > 0.0).then(|| {
											let make_blur = |ax: i32, ay: i32| {
												let mut p = [0u8; 44];
												p[0..4].copy_from_slice(&full_w.to_le_bytes());
												p[4..8].copy_from_slice(&full_h.to_le_bytes());
												p[8..12].copy_from_slice(&pc_t.half_width.to_le_bytes());
												p[12..16].copy_from_slice(&pc_t.half_height.to_le_bytes());
												p[16..20].copy_from_slice(&ax.to_le_bytes());
												p[20..24].copy_from_slice(&ay.to_le_bytes());
												p[24..28].copy_from_slice(&post_compute_params.ao_softness.to_le_bytes());
												for (i, v) in post_compute_params.proj[2..6].iter().enumerate() {
													p[28 + i * 4..32 + i * 4].copy_from_slice(&v.to_le_bytes());
												}
												p
											};
											(
												pcp.ss_blur.raw(),
												pcp.ss_blur.layout(),
												make_blur(1, 0),
												make_blur(0, 1),
											)
										});
										(
											Some((pcp.ss_lighting.raw(), pcp.ss_lighting.layout(), push52)),
											blur,
											None,
											timing,
										)
									}
								}
							} else {
								(None, None, None, None)
							};
						let ssr = post_compute_params.do_ssr.then(|| {
							let mut push = [0u8; 112];
							push[0..4].copy_from_slice(&full_w.to_le_bytes());
							push[4..8].copy_from_slice(&full_h.to_le_bytes());
							push[8..12].copy_from_slice(&pc_t.half_width.to_le_bytes());
							push[12..16].copy_from_slice(&pc_t.half_height.to_le_bytes());
							push[16..20].copy_from_slice(&hiz_w.to_le_bytes());
							push[20..24].copy_from_slice(&hiz_h.to_le_bytes());
							push[24..28].copy_from_slice(&hiz_mips.to_le_bytes());
							push[28..32]
								.copy_from_slice(&u32::from(post_compute_params.premultiplied).to_le_bytes());
							for (i, v) in post_compute_params.proj[2..6].iter().enumerate() {
								push[32 + i * 4..36 + i * 4].copy_from_slice(&v.to_le_bytes());
							}
							push[48..112].copy_from_slice(&post_compute_params.inv_vp);
							(pcp.ssr.raw(), pcp.ssr.layout(), push)
						});
						let dof = post_compute_params.do_dof.then(|| {
							let mut push = [0u8; 48];
							push[4..8].copy_from_slice(&full_w.to_le_bytes());
							push[8..12].copy_from_slice(&full_h.to_le_bytes());
							push[12..16].copy_from_slice(&pc_t.half_width.to_le_bytes());
							push[16..20].copy_from_slice(&pc_t.half_height.to_le_bytes());
							push[20..24].copy_from_slice(&pc_t.tile_width.to_le_bytes());
							push[24..28].copy_from_slice(&pc_t.tile_height.to_le_bytes());
							push[28..32]
								.copy_from_slice(&u32::from(post_compute_params.premultiplied).to_le_bytes());
							for (i, v) in post_compute_params.proj[2..6].iter().enumerate() {
								push[32 + i * 4..36 + i * 4].copy_from_slice(&v.to_le_bytes());
							}
							(pcp.dof.raw(), pcp.dof.layout(), push)
						});
						Some(ScenePostComputePass {
							fx_set,
							half_width: pc_t.half_width,
							half_height: pc_t.half_height,
							tile_width: pc_t.tile_width,
							tile_height: pc_t.tile_height,
							old_fx_layout: pc_t.fx_layout,
							old_bloom_layout: pc_t.bloom_layout,
							fx_images,
							bloom_image: pc_t.bloom_image,
							bloom_mips: pc_t.bloom_mips,
							exposure_state_buffer: exp_buf.raw(),
							sun_occ,
							bloom,
							ss_lighting,
							ss_blur,
							ss_fused,
							ss_route_timing,
							ss_route_timings: None,
							ssr,
							dof,
						})
					} else {
						None
					};

					let ran_hiz = hiz_pass.is_some();
					let ran_exposure = exposure_pass.is_some();
					let post_draw = ScenePostDraw {
						shadow,
						selection_mask,
						pick: pick_pass,
						overlay: overlay_draw,
						gbuffer_pipeline,
						mrt_pipelines,
						dof_depth_pipeline,
						dof_reuse_peel_depth,
						transparency: scene_transparency
							.as_ref()
							.filter(|_| peel_transparency)
							.map(|passes| (passes, building.slot)),
						refraction: refraction_view.is_some(),
						refraction_depth: refraction_depth.is_some(),
						hdr_mips,
						meter_copy,
						color_readback,
						multisample,
						pipeline: post_pipeline,
						pipeline_layout: post_layout,
						descriptor_set: slots[building.slot]
							.graphics
							.as_ref()
							.expect("graphics slot populated")
							.post_set,
						push_data: post.to_vec(),
						hiz: hiz_pass,
						cull: cull_pass,
						exposure: exposure_pass,
						post_compute: post_compute_pass,
					};
					let transform_dispatch = transform
						.map(|params| {
							let gfx = slots[building.slot]
								.graphics
								.as_ref()
								.expect("graphics slot populated");
							let nodes = gfx.node_buf.as_ref().expect("scene node buffer populated");
							let instances = gfx
								.instance_buf
								.as_ref()
								.expect("scene instance buffer populated");
							let node_count = u64::from(params.node_count);
							let set = transform_descriptors
								.as_ref()
								.ok_or_else(|| {
									Error::failed_precondition("scene-transform descriptor arena unavailable")
								})?
								.write_slot(
									building.slot,
									nodes.raw(),
									node_count * SCENE_NODE_STRIDE as u64,
									instances.raw(),
									node_count * SURFACE_INSTANCE_STRIDE as u64,
								)?;
							let pipeline = transform_pipeline.as_ref().ok_or_else(|| {
								Error::failed_precondition("scene-transform pipeline unavailable")
							})?;
							let group_count = params.node_count.div_ceil(SCENE_TRANSFORM_WORKGROUP[0]);
							if group_count > pipeline.max_dispatch_group_count()[0] {
								return Err(Error::resource_exhausted(
									"scene node count exceeds compute dispatch limits",
								));
							}
							Ok(SceneTransformDispatch {
								pipeline: pipeline.clone(),
								descriptor_set: set,
								node_count: params.node_count,
								tangents: u32::from(params.tangents),
								max_depth: params.max_depth,
								group_count,
								node_buffer: nodes.raw(),
								node_size: node_count * SCENE_NODE_STRIDE as u64,
								instance_buffer: instances.raw(),
								instance_size: node_count * SURFACE_INSTANCE_STRIDE as u64,
							})
						})
						.transpose()?;
					let skinning_dispatch = skinning
						.map(|params| {
							let slot_ref = &slots[building.slot];
							let gfx = slot_ref.graphics.as_ref().expect("graphics slot populated");
							let mesh = slot_ref
								.scene_mesh
								.as_ref()
								.expect("skinned scene mesh populated");
							let records = mesh
								.skin_records
								.as_ref()
								.expect("skin records buffer populated");
							let palette = gfx
								.skin_palette_buf
								.as_ref()
								.expect("skin palette buffer populated");
							let out_vb = gfx
								.deformed_vertex_buf
								.as_ref()
								.expect("deformed vertex buffer populated");
							let records_size = u64::from(params.record_count) * SKIN_RECORD_STRIDE as u64;
							let set = skinning_descriptors
								.as_ref()
								.ok_or_else(|| {
									Error::failed_precondition("scene-skinning descriptor arena unavailable")
								})?
								.write_slot(
									building.slot,
									mesh.vertices.raw(),
									params.vertex_bytes,
									records.raw(),
									records_size,
									palette.raw(),
									params.palette_bytes,
									out_vb.raw(),
									params.vertex_bytes,
								)?;
							let pipeline = skinning_pipeline
								.as_ref()
								.ok_or_else(|| Error::failed_precondition("scene-skinning pipeline unavailable"))?;
							let group_count = params.record_count.div_ceil(SCENE_SKINNING_WORKGROUP[0]);
							if group_count > pipeline.max_dispatch_group_count()[0] {
								return Err(Error::resource_exhausted(
									"skinned vertex count exceeds compute dispatch limits",
								));
							}
							Ok(SceneSkinningDispatch {
								pipeline: pipeline.clone(),
								descriptor_set: set,
								push_data: params.record_count.to_le_bytes(),
								group_count,
								pre_copy: params.init_copy.then_some((
									mesh.vertices.raw(),
									out_vb.raw(),
									params.vertex_bytes,
								)),
								bind_buffer: mesh.vertices.raw(),
								bind_size: params.vertex_bytes,
								records_buffer: records.raw(),
								records_size,
								palette_buffer: palette.raw(),
								palette_size: params.palette_bytes,
								out_buffer: out_vb.raw(),
								out_size: params.vertex_bytes,
							})
						})
						.transpose()?;
					let slot_mut = &mut slots[building.slot];
					let gfx_mut = slot_mut.graphics.as_mut().expect("graphics slot populated");
					let (vertices, indices) = if use_deformed_vertices {
						let mesh = slot_mut
							.scene_mesh
							.as_ref()
							.expect("skinned scene mesh populated");
						(
							gfx_mut
								.deformed_vertex_buf
								.as_ref()
								.expect("deformed vertex buffer populated"),
							mesh.indices.as_ref(),
						)
					} else if let Some(mesh) = &slot_mut.scene_mesh {
						(mesh.vertices.as_ref(), mesh.indices.as_ref())
					} else {
						(
							gfx_mut
								.vertex_buf
								.as_ref()
								.expect("scene vertex buffer populated"),
							gfx_mut
								.index_buf
								.as_ref()
								.expect("scene index buffer populated"),
						)
					};
					let submitted_event = handle.record_and_submit_scene_frame(
						&mut gfx_mut.target,
						vertices,
						indices,
						gfx_mut
							.instance_buf
							.as_ref()
							.expect("scene instance buffer populated"),
						&gfx_mut.scene_uniform,
						clear,
						vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
						p,
						blend_p,
						cull_p,
						pl,
						scene_set,
						&draw_cmds,
						grid_draw.as_ref(),
						&post_draw,
						transform_dispatch.as_ref(),
						skinning_dispatch.as_ref(),
					)?;
					if let Some(specialized) = specialized_post {
						submitted_event.retain_until_complete(specialized);
					}
					if let Some(fused_ss) = retained_fused_ss {
						submitted_event.retain_until_complete(fused_ss);
					}
					gfx_mut.nodes_fingerprint = pending_nodes_fp;
					if use_deformed_vertices {
						gfx_mut.deformed_base_fp = pending_deformed_base_fp;
						gfx_mut.skin_palette_fp = pending_skin_palette_fp;
					}
					if ran_hiz && let Some(hiz) = gfx_mut.target.hiz_mut() {
						hiz.vp = Some(mvp);
					}
					if ran_exposure {
						*exposure_hist_initialized = true;
						exposure_gpu_active.set(true);
					}
					slot_mut.meter_valid = hdr_mips && meter_copy;
					Ok((submitted_event, has_gpu_overlay))
				})();
				let (producer, has_gpu_overlay) = match submitted {
					Ok(pair) => pair,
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
					has_gpu_overlay,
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
							gfx
								.vertex_buf
								.as_ref()
								.expect("indexed source has vertex buffer"),
							gfx
								.index_buf
								.as_ref()
								.expect("indexed source has index buffer"),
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
							slot.env_prefiltered = None;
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
					has_gpu_overlay: false,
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
		state
			.retired_targets
			.retain(|(lease, _)| lease.strong_count() > 0);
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
				slot.env_prefiltered = None;
				slot.scene_mesh = None;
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
		let mut state = self.state.borrow_mut();
		let gfx = state.slots[slot_idx]
			.graphics
			.as_mut()
			.expect("mesh slot has graphics");
		let runtime = self.runtime.handle();
		write_slot_mesh_buffer(
			&runtime,
			&mut gfx.vertex_buf,
			vertices,
			vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT,
		)?;
		write_slot_mesh_buffer(
			&runtime,
			&mut gfx.index_buf,
			indices,
			vk::BufferUsageFlagBits::INDEX_BUFFER_BIT,
		)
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
		let scene_fp = self.state.borrow().exposure_scene_fp.get();
		self
			.acquire_free_slot_with_meter(false, scene_fp)
			.map(|(idx, generation, _)| (idx, generation))
	}

	fn acquire_free_slot_with_meter(
		&self,
		wants_meter: bool,
		scene_fp: u64,
	) -> Result<(usize, u64, bool)> {
		let mut state = self.state.borrow_mut();
		let idx = state.free_slot_index()?;
		let dome_fill = state.frame_dome_fill.get();
		// The retiring slot's mip was rendered under the dome conditions
		// of its own begin_scene. When the environment changed since —
		// kind, intensity, Show Dome — the metered mean and the EMA it
		// feeds describe the old lighting, so discard the read and let
		// the analytic estimate drive this frame instead. A scene-content
		// fingerprint change means the same for the GPU adaptation state:
		// the previous scene's adapted luminance must not blend in.
		let env_changed = state.meter_dome_fill.replace(dome_fill) != dome_fill
			|| state.exposure_scene_fp.replace(scene_fp) != scene_fp;
		if env_changed {
			state.frame_mean_luminance.set(0.0);
		}
		let exposure_gpu_active = state.exposure_gpu_active.get();
		let entry = &mut state.slots[idx];
		entry.generation = entry.generation.checked_add(1).ok_or_else(|| {
			Error::resource_exhausted("render::Renderer target generation space is exhausted")
		})?;
		let generation = entry.generation;
		entry.sampled_images.clear();
		entry.env_prefiltered = None;
		entry.scene_mesh = None;
		entry.texture_lease = None;
		entry.state = SlotState::Building;
		let had_meter = std::mem::replace(&mut entry.meter_valid, false);
		let cpu_meter_mean = if wants_meter
			&& had_meter
			&& !env_changed
			&& !exposure_gpu_active
			&& let Some(graphics) = entry.graphics.as_ref()
			&& graphics.target.meter_region().is_some()
			&& let Ok(texels) = graphics.target.read_meter_rgba16f()
		{
			meter_mean_luminance(&texels, dome_fill)
		} else {
			None
		};
		let meter_mean = if wants_meter && !env_changed && exposure_gpu_active {
			if let Some(buf) = state.exposure_state_buf.as_ref() {
				let mut raw = [0u8; 16];
				if buf.read_prefix(&mut raw).is_ok() {
					let resolved = f32::from_le_bytes(raw[0..4].try_into().unwrap());
					let adapted = f32::from_le_bytes(raw[4..8].try_into().unwrap());
					if resolved.is_finite() && resolved > 0.0 {
						state.resolved_exposure.set(resolved);
					}
					(adapted.is_finite() && adapted > 0.0).then_some(adapted)
				} else {
					None
				}
			} else {
				None
			}
		} else {
			cpu_meter_mean
		};
		if let Some(mean) = meter_mean {
			if exposure_gpu_active {
				// GPU `scene_exposure_adapt` already applied the log-space EMA;
				// mirror its adapted luminance directly without double-smoothing.
				state.frame_mean_luminance.set(mean);
			} else {
				// The measured mean feeds back through the exposure-scaled
				// clear/unlit content of the next frame; a log-space half-blend
				// keeps the meter convergent (UE-style gradual adaptation)
				// instead of alternating between two measured means.
				let prev = state.frame_mean_luminance.get();
				state
					.frame_mean_luminance
					.set(if prev > 0.0 && (prev - mean).abs() > prev * 1e-6 {
						(0.5 * (prev.ln() + mean.ln())).exp()
					} else {
						mean
					});
			}
		}
		Ok((idx, generation, env_changed))
	}

	fn release_slot(&self, slot: usize, generation: u64) {
		let mut state = self.state.borrow_mut();
		if let Some(entry) = state.slots.get_mut(slot)
			&& entry.generation == generation
		{
			entry.state = SlotState::Free;
			entry.sampled_images.clear();
			entry.env_prefiltered = None;
			entry.scene_mesh = None;
			entry.texture_lease = None;
		}
	}
}

/// Serialize `CullParams` (192 bytes) for `scene_cull.comp.slang`.
#[allow(clippy::too_many_arguments)]
fn pack_cull_params(
	out: &mut [u8],
	hiz_vp: &Mat4,
	frustum: &[[f32; 4]; 6],
	draw_count: u32,
	hiz_width: u32,
	hiz_height: u32,
	hiz_mips: u32,
	enable_hiz: bool,
	phase: u32,
) {
	debug_assert_eq!(out.len(), 192);
	let mut off = 0usize;
	for row in &hiz_vp.m {
		for &v in row {
			out[off..off + 4].copy_from_slice(&v.to_le_bytes());
			off += 4;
		}
	}
	for plane in frustum {
		for &v in plane {
			out[off..off + 4].copy_from_slice(&v.to_le_bytes());
			off += 4;
		}
	}
	for v in [
		draw_count,
		hiz_width,
		hiz_height,
		hiz_mips,
		u32::from(enable_hiz),
		phase,
		0u32,
		0u32,
	] {
		out[off..off + 4].copy_from_slice(&v.to_le_bytes());
		off += 4;
	}
}

/// Extract the 6 normalized inward-facing frustum planes from a row-vector
/// Vulkan view-projection matrix (`clip = v * V * P`, `x,y ∈ [-w, w]`, `z ∈ [0, w]`).
fn extract_frustum_planes(mvp: &Mat4) -> [[f32; 4]; 6] {
	let col = |j: usize| [mvp.m[0][j], mvp.m[1][j], mvp.m[2][j], mvp.m[3][j]];
	let c0 = col(0);
	let c1 = col(1);
	let c2 = col(2);
	let c3 = col(3);
	let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
	let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
	let normalize = |p: [f32; 4]| {
		let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
		if len > 1e-8 && len.is_finite() {
			let inv = len.recip();
			[p[0] * inv, p[1] * inv, p[2] * inv, p[3] * inv]
		} else {
			[0.0; 4]
		}
	};
	[
		normalize(add(c3, c0)), // left:   w + x >= 0
		normalize(sub(c3, c0)), // right:  w - x >= 0
		normalize(add(c3, c1)), // bottom: w + y >= 0
		normalize(sub(c3, c1)), // top:    w - y >= 0
		normalize(c2),          // near:   z >= 0 (Vulkan [0, 1] depth)
		normalize(sub(c3, c2)), // far:    w - z >= 0
	]
}

#[inline]
fn sphere_in_frustum(planes: &[[f32; 4]; 6], center: Vec3, radius: f32) -> bool {
	if !radius.is_finite() || !center.is_finite() {
		return true;
	}
	for p in planes {
		if p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0 {
			continue;
		}
		let dist = p[0] * center.x + p[1] * center.y + p[2] * center.z + p[3];
		if dist < -radius {
			return false;
		}
	}
	true
}

fn write_slot_mesh_buffer(
	runtime: &RuntimeHandle,
	slot: &mut Option<MeshBuffer>,
	data: &[u8],
	usage: vk::BufferUsageFlags,
) -> Result<()> {
	ensure_slot_mesh_buffer(runtime, slot, data.len(), usage)?;
	if !data.is_empty() {
		slot
			.as_ref()
			.expect("slot mesh buffer allocated")
			.write_and_flush(data)?;
	}
	Ok(())
}

/// Grow `slot` to hold `capacity` bytes without writing; the device fills it.
fn ensure_slot_mesh_buffer(
	runtime: &RuntimeHandle,
	slot: &mut Option<MeshBuffer>,
	capacity: usize,
	usage: vk::BufferUsageFlags,
) -> Result<()> {
	let capacity = capacity.max(4);
	if slot
		.as_ref()
		.is_none_or(|buffer| buffer.capacity < capacity)
	{
		*slot = Some(runtime.allocate_mesh_buffer(capacity, usage)?);
	}
	Ok(())
}

fn ensure_slot_device_mesh_buffer(
	runtime: &RuntimeHandle,
	slot: &mut Option<MeshBuffer>,
	capacity: usize,
	usage: vk::BufferUsageFlags,
) -> Result<bool> {
	let capacity = capacity.max(4);
	if slot
		.as_ref()
		.is_none_or(|buffer| buffer.capacity < capacity)
	{
		*slot = Some(runtime.allocate_device_local_mesh_buffer(capacity, usage)?);
		return Ok(true);
	}
	Ok(false)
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

	/// True when the GPU instanced 3D overlay pass already rendered into this
	/// frame's color attachment.
	pub const fn has_gpu_overlay(&self) -> bool {
		self.has_gpu_overlay
	}

	/// Non-blocking O(1) GPU `R32_UINT` pick lookup at normalized viewport UV
	/// `(u, v)` in `[0, 1]`. Returns `Ok(None)` when the pick buffer was not
	/// enabled for this frame or the GPU producer has not completed yet;
	/// `Ok(Some(hit))` when the GPU pick buffer answered directly.
	pub fn try_pick_node_at(&self, u: f32, v: f32) -> Result<Option<Option<usize>>> {
		if !self.is_graphics || !self.producer.is_complete()? {
			return Ok(None);
		}
		let Some(state) = self.state.upgrade() else {
			return Ok(None);
		};
		let state = state.borrow();
		let Some(slot) = state.slots.get(self.slot) else {
			return Ok(None);
		};
		if slot.generation != self.generation {
			return Ok(None);
		}
		let Some(pick) = slot.graphics.as_ref().and_then(|g| g.target.pick()) else {
			return Ok(None);
		};
		if !pick.has_data {
			return Ok(None);
		}
		Ok(Some(pick.read_id_at(u, v)?))
	}

	/// Non-blocking GPU `R32_UINT` box-pick scan over normalized viewport rect
	/// `[u0, v0]..=[u1, v1]`. Returns `Ok(None)` when unavailable/in-flight.
	pub fn try_pick_nodes_in_rect(
		&self,
		u0: f32,
		v0: f32,
		u1: f32,
		v1: f32,
	) -> Result<Option<Vec<usize>>> {
		if !self.is_graphics || !self.producer.is_complete()? {
			return Ok(None);
		}
		let Some(state) = self.state.upgrade() else {
			return Ok(None);
		};
		let state = state.borrow();
		let Some(slot) = state.slots.get(self.slot) else {
			return Ok(None);
		};
		if slot.generation != self.generation {
			return Ok(None);
		}
		let Some(pick) = slot.graphics.as_ref().and_then(|g| g.target.pick()) else {
			return Ok(None);
		};
		if !pick.has_data {
			return Ok(None);
		}
		Ok(Some(pick.read_ids_in_rect(u0, v0, u1, v1)?))
	}

	/// Wait for this frame's GPU producer and read the picked scene node index
	/// at normalized viewport UV `(u, v)` from the `R32_UINT` pick buffer.
	pub fn pick_node_at(&self, u: f32, v: f32) -> Result<Option<usize>> {
		self.producer.wait()?;
		self
			.try_pick_node_at(u, v)?
			.ok_or_else(|| Error::failed_precondition("GPU pick buffer was not enabled for this frame"))
	}

	/// Wait for this frame's GPU producer and collect all unique visible scene
	/// node indices inside normalized viewport rect `[u0, v0]..=[u1, v1]`.
	pub fn pick_nodes_in_rect(&self, u0: f32, v0: f32, u1: f32, v1: f32) -> Result<Vec<usize>> {
		self.producer.wait()?;
		self
			.try_pick_nodes_in_rect(u0, v0, u1, v1)?
			.ok_or_else(|| Error::failed_precondition("GPU pick buffer was not enabled for this frame"))
	}

	/// Explicitly wait and read back RGBA8 pixels, releasing the ring slot.
	pub fn consume_readback(mut self) -> Result<Vec<u8>> {
		let result = if self.is_graphics {
			self.producer.wait()?;
			if let Some(state) = self.state.upgrade() {
				let state = state.borrow();
				let target = &state.slots[self.slot]
					.graphics
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("render::RenderFrame graphics slot missing"))?
					.target;
				if target.has_color_readback() {
					target.read_color_rgba8()
				} else {
					self.texture.runtime().readback_render_target_color(target)
				}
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
				slot.env_prefiltered = None;
				slot.scene_mesh = None;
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
	if config.max_materials_per_scene == 0 || config.max_materials_per_scene > 1024 {
		return Err(Error::invalid_argument(
			"render::RendererConfig max_materials_per_scene must be in [1, 1024]",
		));
	}
	Ok(())
}

/// Build the static unit UV sphere + 4-sided tapered bone pyramid vertex/index
/// buffers for GPU instanced 3D skeleton overlays.
///
/// Returns `(vertex_bytes, index_bytes, (sphere_index_count, bone_index_first, bone_index_count, bone_vertex_offset))`.
fn build_overlay_unit_meshes() -> (Vec<u8>, Vec<u8>, (u32, u32, u32, i32)) {
	let mut verts: Vec<[f32; 9]> = Vec::new();
	let mut indices: Vec<u32> = Vec::new();

	// 1. Unit UV sphere (6 stacks x 12 slices = 62 verts, 120 CCW outward tris).
	const STACKS: usize = 6;
	const SLICES: usize = 12;
	verts.push([0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]);
	for s in 1..STACKS {
		let phi = std::f32::consts::PI * (s as f32 / STACKS as f32);
		let y = phi.cos();
		let r = phi.sin();
		for k in 0..SLICES {
			let theta = std::f32::consts::TAU * (k as f32 / SLICES as f32);
			let x = r * theta.cos();
			let z = r * theta.sin();
			verts.push([x, y, z, x, y, z, 1.0, 1.0, 1.0]);
		}
	}
	let south = verts.len() as u32;
	verts.push([0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 1.0, 1.0]);
	for k in 0..SLICES as u32 {
		let next = (k + 1) % SLICES as u32;
		indices.extend_from_slice(&[0, 1 + next, 1 + k]);
	}
	for s in 0..(STACKS - 2) as u32 {
		let row0 = 1 + s * SLICES as u32;
		let row1 = row0 + SLICES as u32;
		for k in 0..SLICES as u32 {
			let next = (k + 1) % SLICES as u32;
			indices.extend_from_slice(&[row0 + k, row0 + next, row1 + next]);
			indices.extend_from_slice(&[row0 + k, row1 + next, row1 + k]);
		}
	}
	let last_row = 1 + (STACKS - 2) as u32 * SLICES as u32;
	for k in 0..SLICES as u32 {
		let next = (k + 1) % SLICES as u32;
		indices.extend_from_slice(&[south, last_row + k, last_row + next]);
	}
	let sphere_index_count = indices.len() as u32;

	// 2. Unit 4-sided tapered bone pyramid: base at y=0 with corners (±1,0,0),
	//    (0,0,±1), tip at (0,1,0). Faceted flat normals + barycentric ridge edges
	//    on the 4 shaft triangles (cap triangles carry bary=(1,1,1) -> no diagonal).
	let bone_vertex_offset = verts.len() as i32;
	let bone_index_first = indices.len() as u32;
	let c0 = [1.0f32, 0.0, 0.0];
	let c1 = [0.0f32, 0.0, 1.0];
	let c2 = [-1.0f32, 0.0, 0.0];
	let c3 = [0.0f32, 0.0, -1.0];
	let tip = [0.0f32, 1.0, 0.0];
	let push_tri = |verts: &mut Vec<[f32; 9]>,
	                indices: &mut Vec<u32>,
	                p0: [f32; 3],
	                p1: [f32; 3],
	                p2: [f32; 3],
	                edges: bool| {
		let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
		let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
		let nx = e1[1] * e2[2] - e1[2] * e2[1];
		let ny = e1[2] * e2[0] - e1[0] * e2[2];
		let nz = e1[0] * e2[1] - e1[1] * e2[0];
		let inv = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-8).recip();
		let n = [nx * inv, ny * inv, nz * inv];
		let base_idx = (verts.len() as i32 - bone_vertex_offset) as u32;
		let (b0, b1, b2) = if edges {
			([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
		} else {
			([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
		};
		verts.push([p0[0], p0[1], p0[2], n[0], n[1], n[2], b0[0], b0[1], b0[2]]);
		verts.push([p1[0], p1[1], p1[2], n[0], n[1], n[2], b1[0], b1[1], b1[2]]);
		verts.push([p2[0], p2[1], p2[2], n[0], n[1], n[2], b2[0], b2[1], b2[2]]);
		indices.extend_from_slice(&[base_idx, base_idx + 1, base_idx + 2]);
	};
	// 4 outward CCW shaft facets + 2 outward CCW base cap facets.
	push_tri(&mut verts, &mut indices, c0, tip, c1, true);
	push_tri(&mut verts, &mut indices, c1, tip, c2, true);
	push_tri(&mut verts, &mut indices, c2, tip, c3, true);
	push_tri(&mut verts, &mut indices, c3, tip, c0, true);
	push_tri(&mut verts, &mut indices, c0, c1, c2, false);
	push_tri(&mut verts, &mut indices, c0, c2, c3, false);
	let bone_index_count = indices.len() as u32 - bone_index_first;

	let mut vb_bytes = Vec::with_capacity(verts.len() * OVERLAY_VERTEX_STRIDE);
	for v in &verts {
		for f in v {
			vb_bytes.extend_from_slice(&f.to_le_bytes());
		}
	}
	let mut ib_bytes = Vec::with_capacity(indices.len() * 4);
	for idx in &indices {
		ib_bytes.extend_from_slice(&idx.to_le_bytes());
	}
	(
		vb_bytes,
		ib_bytes,
		(
			sphere_index_count,
			bone_index_first,
			bone_index_count,
			bone_vertex_offset,
		),
	)
}
