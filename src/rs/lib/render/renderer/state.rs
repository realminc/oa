use super::*;

use smallvec::SmallVec;
use std::{
	cell::{Cell, RefCell},
	collections::HashMap,
	rc::{Rc, Weak},
	sync::Arc,
};

use crate::{
	Error, Event, Result,
	render::material::{MATERIAL_GRAPH_TEXTURE_SLOTS, MaterialShader, TextureHandle},
	runtime::{
		ComputePipeline, GraphicsPipeline, MaterialMipFilter, MeshBuffer, NativeRgbaImage,
		RenderAttachment, RenderTarget, SceneCullDescriptors, SceneExposureDescriptors,
		SceneHizDescriptors, SceneLightGridDescriptors, ScenePostComputeDescriptors,
		ScenePostComputePipelines, SceneShadowLayout, SceneSkinningDescriptors, SceneTaaDescriptors,
		SceneTemporalDescriptors, SceneTransformDescriptors, SceneTransparency, SurfaceDescriptorArena,
		SurfaceDescriptorLayouts, TaaHistoryTargets, TemporalHistoryTargets, UnlitDescriptorArena,
		UnlitDescriptorLayouts,
	},
	vlm::Mat4,
};

use super::super::Texture;

// ── Internal state ────────────────────────────────────────────────────────────

pub(crate) struct RendererState {
	/// Vertex-color lit pipeline (original mesh path).
	pub(crate) pipeline: Option<GraphicsPipeline>,
	/// Flat-color material pipeline.
	pub(crate) flat_color_pipeline: Option<GraphicsPipeline>,
	/// Unlit textured material pipeline.
	pub(crate) unlit_pipeline: Option<GraphicsPipeline>,
	/// One sampled-image descriptor set per target-ring slot.
	pub(crate) unlit_descriptors: Option<UnlitDescriptorArena>,
	/// Owned descriptor set layouts for the unlit pipeline (set 1).
	/// Must be declared after `unlit_pipeline` so it drops after the pipeline.
	pub(crate) _unlit_layouts: Option<UnlitDescriptorLayouts>,
	/// Surface PBR material pipeline (opaque pass).
	pub(crate) surface_wire_pipeline: Option<GraphicsPipeline>,
	pub(crate) scene_multisample: Option<SceneMultisample>,
	pub(crate) surface_pipeline: Option<GraphicsPipeline>,
	/// Surface alpha-blend pipeline (transparent pass).
	/// Must be declared before `_surface_layouts` so it drops before
	/// the layout — but after `surface_pipeline` so destroy order is
	/// opaque then blend then layouts.
	pub(crate) surface_blend_pipeline: Option<GraphicsPipeline>,
	/// Surface opaque variant with hardware back-face culling.
	pub(crate) surface_cull_pipeline: Option<GraphicsPipeline>,
	/// Single-sample MRT opaque + cull pipelines emitting HDR + SSR G-buffer in one pass.
	pub(crate) surface_mrt_pipelines: Option<[GraphicsPipeline; 2]>,
	/// Lazily-created `[double_sided, cull_back]` vertex-only Z-prepass pipelines
	/// keyed by MSAA sample count (`samples.as_raw()`).
	pub(crate) z_prepass_pipelines: HashMap<u32, [GraphicsPipeline; 2]>,
	pub(crate) scene_transparency: Option<SceneTransparency>,
	pub(crate) scene_shadow_pipeline: Option<GraphicsPipeline>,
	/// Vertex-only shadow pipeline for opaque (non-alpha-tested) casters.
	pub(crate) scene_shadow_opaque_pipeline: Option<GraphicsPipeline>,
	/// Lazily-created Reverse-Z depth-only cutout pipeline for translucent DoF depth.
	pub(crate) scene_dof_depth_pipeline: Option<GraphicsPipeline>,
	pub(crate) selection_mask_pipeline: Option<GraphicsPipeline>,
	pub(crate) selection_mask_wire_pipeline: Option<GraphicsPipeline>,
	pub(crate) scene_pick_pipeline: Option<GraphicsPipeline>,
	pub(crate) scene_pick_wire_pipeline: Option<GraphicsPipeline>,
	pub(crate) scene_overlay_mesh_pipeline: Option<GraphicsPipeline>,
	pub(crate) scene_overlay_line_pipeline: Option<GraphicsPipeline>,
	pub(crate) overlay_mesh_vb: Option<MeshBuffer>,
	pub(crate) overlay_mesh_ib: Option<MeshBuffer>,
	/// `(sphere_index_count, bone_index_first, bone_index_count, bone_vertex_offset)`
	pub(crate) overlay_mesh_layout: (u32, u32, u32, i32),
	pub(crate) scene_gbuffer_pipeline: Option<GraphicsPipeline>,
	/// Cached Tier 3 world-space GI probe volume + GPU-baked FP32 atlas.
	pub(crate) gi_cache: Option<CachedWorldGi>,
	/// Cached GPU BVH SSBOs (reused across lighting/sky/bounce edits).
	pub(crate) gi_bvh_cache: Option<CachedGiBvh>,
	/// Procedural canvas-grid pipeline (vertexless fullscreen triangle).
	pub(crate) canvas_grid_pipeline: Option<GraphicsPipeline>,
	/// World-space ground-grid pipeline for scene frames (vertexless quad).
	pub(crate) scene_grid_pipeline: Option<GraphicsPipeline>,
	/// HDR → display resolve pipeline for scene frames (fragment fallback).
	pub(crate) scene_post_pipeline: Option<GraphicsPipeline>,
	/// Single-dispatch compute HDR → display resolve pipeline (Wave 4C).
	pub(crate) scene_post_comp_pipeline: Option<ComputePipeline>,
	/// One HDR-sample descriptor set per target-ring slot.
	pub(crate) post_descriptors: Option<UnlitDescriptorArena>,
	/// Owned single-sampler set layout for the post resolve pipeline.
	/// Must be declared after `scene_post_pipeline` so it drops after.
	pub(crate) _post_layouts: Option<UnlitDescriptorLayouts>,
	pub(crate) surface_descriptors: Option<SurfaceDescriptorArena>,
	/// One node/instances storage set per target-ring slot for the
	/// compute-produced instance stream.
	pub(crate) transform_descriptors: Option<SceneTransformDescriptors>,
	/// Compute pipeline composing node locals into the instance stream.
	pub(crate) transform_pipeline: Option<Arc<ComputePipeline>>,
	/// One bind/records/palette/out storage set per target-ring slot for GPU
	/// skeletal skinning.
	pub(crate) skinning_descriptors: Option<SceneSkinningDescriptors>,
	/// Compute pipeline running 4-influence GPU linear-blend skinning.
	pub(crate) skinning_pipeline: Option<Arc<ComputePipeline>>,
	/// Per-slot, per-mip descriptor arena and pipeline for conservative Hi-Z.
	pub(crate) hiz_descriptors: Option<SceneHizDescriptors>,
	pub(crate) hiz_pipeline: Option<ComputePipeline>,
	/// Per-slot descriptor arena and pipeline for GPU frustum + Hi-Z culling.
	pub(crate) cull_descriptors: Option<SceneCullDescriptors>,
	pub(crate) cull_pipeline: Option<ComputePipeline>,
	/// Per-slot descriptor arena and pipeline for Clustered 3D Froxel Light Grid.
	pub(crate) light_grid_descriptors: Option<SceneLightGridDescriptors>,
	pub(crate) light_grid_pipeline: Option<ComputePipeline>,
	/// 2-pass GPU compute auto-exposure descriptors, pipelines, and buffers.
	pub(crate) exposure_descriptors: Option<SceneExposureDescriptors>,
	pub(crate) exposure_hist_pipeline: Option<ComputePipeline>,
	pub(crate) exposure_adapt_pipeline: Option<ComputePipeline>,
	pub(crate) exposure_adapt_set: vk::DescriptorSet,
	pub(crate) exposure_hist_buf: Option<MeshBuffer>,
	pub(crate) exposure_state_buf: Option<MeshBuffer>,
	pub(crate) exposure_hist_initialized: bool,
	pub(crate) exposure_gpu_active: Cell<bool>,
	/// Split compute post-processing descriptors and pipelines.
	pub(crate) post_compute_descriptors: Option<ScenePostComputeDescriptors>,
	pub(crate) post_compute_pipelines: Option<ScenePostComputePipelines>,
	/// Unified half-resolution temporal reprojection & denoising (Wave 4A).
	pub(crate) temporal_descriptors: Option<SceneTemporalDescriptors>,
	pub(crate) temporal_pipeline: Option<ComputePipeline>,
	pub(crate) temporal_history: Option<TemporalHistoryState>,
	/// Full-resolution Halton-jittered Temporal Anti-Aliasing (Wave 4B).
	pub(crate) taa_descriptors: Option<SceneTaaDescriptors>,
	pub(crate) taa_pipeline: Option<ComputePipeline>,
	pub(crate) taa_history: Option<TaaHistoryState>,
	/// Per-object rigid & GPU-skinned motion vector pipeline & history (Wave 4D).
	pub(crate) scene_velocity_pipeline: Option<GraphicsPipeline>,
	pub(crate) motion_history: MotionHistoryState,
	pub(crate) supports_indirect_cull: bool,
	/// Owned descriptor set layouts for the Surface pipeline (sets 0+1).
	/// Must be declared after `surface_pipeline` so it drops after.
	pub(crate) _surface_layouts: Option<SurfaceDescriptorLayouts>,
	pub(crate) textures: HashMap<TextureHandle, Texture>,
	pub(crate) white_texture: Option<Texture>,
	/// 1×1 `D32_SFLOAT` depth image cleared to `1.0` in `SHADER_READ_ONLY_OPTIMAL`
	/// bound to `key_shadow_depth` (`Sampler2DShadow`) when shadows are off.
	pub(crate) dummy_depth: Option<RenderAttachment>,
	/// One-shot split-sum BRDF integration LUT (`scene_env_brdf.comp.slang`).
	pub(crate) env_brdf_lut: Option<Rc<NativeRgbaImage>>,
	/// GGX-prefiltered dome + SH9 buffer keyed by `Weak` handle of the source
	/// dome so environment rebakes trigger exactly one reconvolution without
	/// ABA pointer-reuse aliasing after a dome drops.
	pub(crate) prefiltered_dome: Option<(Weak<NativeRgbaImage>, Rc<crate::runtime::PrefilteredDome>)>,
	/// Small zeroed SSBO bound to `env_sh` when no dome is convolved — the
	/// `env_ibl` flag keeps it unread, but the descriptor must be valid.
	pub(crate) env_sh_zero: Option<MeshBuffer>,
	pub(crate) slots: Vec<Slot>,
	/// Old render targets swapped out by [`Renderer::resize`] while an external
	/// consumer (e.g. `Presenter`) still retains a `Texture` referencing their
	/// `color_view`. Dropped automatically once their lease count hits zero.
	pub(crate) retired_targets: Vec<(Weak<crate::render::texture::TextureSemantic>, RenderTarget)>,
	pub(crate) building: Option<Building>,
	/// Last host-side auto-exposure factor (midtone ÷ estimated mean scene
	/// luminance) written into the post resolve — read back by viewports to
	/// display the live metered exposure.
	pub(crate) resolved_exposure: Cell<f32>,
	/// Mean scene luminance (cd/m²) measured from the previous frame's
	/// deepest HDR mip — the real frame meter that refines the analytic
	/// estimate one frame later (UE-style adaptive exposure). `0` until the
	/// first metered frame completes.
	pub(crate) frame_mean_luminance: Cell<f32>,
	/// Estimated luminance (cd/m²) of the dome composited over uncovered
	/// pixels. Zero for a hidden dome or transparent canvas.
	pub(crate) frame_dome_fill: Cell<f32>,
	/// The `frame_dome_fill` that was current at the previous
	/// `acquire_free_slot` — i.e. under which the retiring mip was
	/// rendered. When it differs, the environment changed between frames
	/// and the metered mean no longer describes the new lighting.
	pub(crate) meter_dome_fill: Cell<f32>,
	/// Fingerprint of the exposure-relevant scene content (geometry,
	/// material parameters, bound images, light rig) as of the previous
	/// `acquire_free_slot`. Camera matrices, node transforms, and skin
	/// palettes are excluded so motion keeps smooth adaptation while a
	/// real scene switch resets the adapted luminance instead of
	/// blending the previous scene's meter into the new frame.
	pub(crate) exposure_scene_fp: Cell<u64>,
	/// True when the renderer allocates and copies full-resolution RGBA8 host
	/// readback buffers. Interactive GPU-presented viewports disable this.
	pub(crate) color_readback: bool,
	/// True when scene frames also record the GPU `R32_UINT` Node-ID pick pass.
	pub(crate) pick_buffer_enabled: Cell<bool>,
	/// True when single-sided opaque draws may hardware-cull backfaces.
	/// Viewport "Backface Culling" override; double-sided and blend draws
	/// never cull regardless.
	pub(crate) backface_culling: Cell<bool>,
	pub(crate) closed: bool,
}

impl RendererState {
	pub(crate) fn free_slot_index(&self) -> Result<usize> {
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

pub(crate) struct SceneMultisample {
	/// Sample-count bits the device supports for the scene formats.
	pub(crate) supported: vk::SampleCountFlags,
	pub(crate) depth_resolve: vk::ResolveModeFlags,
	pub(crate) scene_layout: vk::DescriptorSetLayout,
	/// `[wire, blend, opaque, cull]` pipelines per sample count, built on
	/// first use.
	pub(crate) pipelines: RefCell<HashMap<u32, Rc<[GraphicsPipeline; 4]>>>,
}

impl SceneMultisample {
	/// Supported counts in ascending order.
	pub(crate) fn counts(&self) -> impl DoubleEndedIterator<Item = vk::SampleCountFlags> + '_ {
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
	pub(crate) fn pick(&self, count: u32) -> Option<vk::SampleCountFlags> {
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
	pub(crate) fn pipelines_for(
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

pub(crate) struct Slot {
	pub(crate) generation: u64,
	pub(crate) state: SlotState,
	/// True when the slot's last submitted frame copied the deepest HDR mip
	/// into the readback meter region for auto-exposure sampling.
	pub(crate) meter_valid: bool,
	/// Present when the graphics path is enabled.
	pub(crate) graphics: Option<GraphicsSlot>,
	pub(crate) sampled_images: SmallVec<[Rc<NativeRgbaImage>; 1]>,
	/// Split-sum dome resources bound into the slot's scene set — retained
	/// until the slot is reused so in-flight frames keep valid descriptors.
	pub(crate) env_prefiltered: Option<Rc<crate::runtime::PrefilteredDome>>,
	pub(crate) scene_mesh: Option<SceneMeshBuffers>,
	pub(crate) texture_lease: Option<Weak<crate::render::texture::TextureSemantic>>,
}

pub(crate) struct GraphicsSlot {
	pub(crate) target: RenderTarget,
	pub(crate) vertex_buf: Option<MeshBuffer>,
	pub(crate) index_buf: Option<MeshBuffer>,
	/// Per-node local transforms and parent links read by the transform kernel.
	pub(crate) node_buf: Option<MeshBuffer>,
	/// Compute-produced per-node instance records, bound as the instance-rate
	/// vertex buffer (STORAGE write + VERTEX fetch).
	pub(crate) instance_buf: Option<MeshBuffer>,
	/// Fingerprint of the node table + tangent flag currently materialized in
	/// `instance_buf`, allowing pure camera orbits to skip upload + compute.
	pub(crate) nodes_fingerprint: Option<u64>,
	/// Per-slot `DEVICE_LOCAL` vertex buffer holding GPU-skinned vertices
	/// (seeded once from bind pose + updated by `scene_skinning.comp`).
	pub(crate) deformed_vertex_buf: Option<MeshBuffer>,
	/// Per-slot host-visible bone matrix palette SSBO for GPU skinning.
	pub(crate) skin_palette_buf: Option<MeshBuffer>,
	/// `PackedSceneGeometry::fingerprint()` currently seeded in `deformed_vertex_buf`.
	pub(crate) deformed_base_fp: Option<u64>,
	/// Bone palette fingerprint currently materialized in `deformed_vertex_buf`.
	pub(crate) skin_palette_fp: Option<u64>,
	pub(crate) scene_uniform: MeshBuffer,
	/// HDR-sample descriptor set for the scene-post resolve, written once at
	/// slot setup against `target.hdr_sample_view`.
	pub(crate) post_set: vk::DescriptorSet,
	/// Flat `MaterialParams[]` SSBO (256-byte stride) bound at set 0, binding 10.
	pub(crate) material_ssbo: Option<MeshBuffer>,
	/// Per-slot GPU culling UBO (Phase 0 at offset 0, Phase 1 at offset 256).
	pub(crate) cull_params_buf: Option<MeshBuffer>,
	/// Per-slot `CullDrawInput[]` SSBO (48 bytes per opaque draw).
	pub(crate) cull_inputs_buf: Option<MeshBuffer>,
	/// Fingerprint of the opaque draw inputs currently uploaded in `cull_inputs_buf`.
	pub(crate) cull_inputs_fp: Option<u64>,
	/// Per-slot `DEVICE_LOCAL` `VkDrawIndexedIndirectCommand[]` buffer.
	pub(crate) indirect_cmds_buf: Option<MeshBuffer>,
	/// Per-slot `DEVICE_LOCAL` atomic indirect draw count buffer.
	pub(crate) indirect_counts_buf: Option<MeshBuffer>,
	/// Per-slot `DEVICE_LOCAL` occluded draw index list for Phase-2 rescue.
	pub(crate) occluded_buf: Option<MeshBuffer>,
	/// `HizPyramid::image` handle currently bound in `hiz_descriptors` for this slot.
	pub(crate) hiz_written_image: Option<vk::Image>,
	/// Per-slot dynamic instance buffer for GPU instanced 3D overlays.
	pub(crate) overlay_instance_buf: Option<MeshBuffer>,
	/// Per-slot dynamic vertex buffer for GPU 3D overlay LRA lines.
	pub(crate) overlay_line_buf: Option<MeshBuffer>,
	/// Lazily allocated Wave 3B Clustered 3D Froxel Light Grid buffers.
	pub(crate) clustered_lights_buf: Option<MeshBuffer>,
	pub(crate) cluster_grid_buf: Option<MeshBuffer>,
	pub(crate) cluster_indices_buf: Option<MeshBuffer>,
}

pub(crate) struct CachedWorldGi {
	pub(crate) fingerprint: u64,
	pub(crate) layout: super::gi::GiGridLayout,
	pub(crate) atlas: Rc<NativeRgbaImage>,
}

pub(crate) struct CachedGiBvh {
	pub(crate) geom_fp: u64,
	pub(crate) nodes: Arc<MeshBuffer>,
	pub(crate) indices: Arc<MeshBuffer>,
	pub(crate) tris: Arc<MeshBuffer>,
}

pub(crate) struct Building {
	pub(crate) slot: usize,
	pub(crate) generation: u64,
	pub(crate) source: BuildingSource,
}

/// Deduplicated per-material payload carried in `BuildingSource::Surface`.
pub(crate) struct PendingMaterial {
	/// Serialized material params to upload once per unique material before submit.
	pub(crate) material_data: [u8; MATERIAL_PARAMS_SIZE],
	/// Registered Surface textures for the legacy scene route.
	pub(crate) textures: [Option<TextureHandle>; 3],
	/// GLB-local base color, metallic-roughness, normal, occlusion, emission,
	/// etc. (slots 0..10), followed by resolved material-graph texture images
	/// (slots 10..10+MATERIAL_GRAPH_TEXTURE_SLOTS).
	pub(crate) images: [Option<Rc<NativeRgbaImage>>; 10 + MATERIAL_GRAPH_TEXTURE_SLOTS],
	pub(crate) mip_filters: [MaterialMipFilter; 10],
	/// Graph-authored shader override: emitted statements + texture inputs
	/// (admitted at material tex-idx slots 10..10+MATERIAL_GRAPH_TEXTURE_SLOTS).
	pub(crate) shader: Option<MaterialShader>,
}

/// Per-draw packet carried in `BuildingSource::Surface`.
pub(crate) struct PendingDraw {
	pub(crate) index_start: u32,
	pub(crate) index_count: u32,
	pub(crate) instance: u32,
	pub(crate) view_depth: f32,
	/// 128-byte push block (MVP + model matrix).
	pub(crate) push_data: [u8; 128],
	/// Index into `materials` / `material_uniforms` / descriptor arena for this draw.
	pub(crate) mat_index: usize,
	/// True when this draw belongs to the transparent/blend pass.
	pub(crate) is_blend: bool,
	pub(crate) refracts: bool,
	pub(crate) split_transmission_faces: bool,
	pub(crate) uses_volume_depth: bool,
	/// Single-sided opaque non-wireframe draw — safe for hardware back-face
	/// culling.
	pub(crate) cull_back: bool,
	/// Alpha-cutout draw — shadow rasterization needs the fragment test.
	pub(crate) is_alpha_masked: bool,
	pub(crate) camera_visible: bool,
	pub(crate) highlight_bits: u32,
	pub(crate) local_center: [f32; 3],
	pub(crate) local_radius: f32,
	pub(crate) is_skinned: bool,
}

pub(crate) enum BuildingSource {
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
		skinning: Option<Box<SceneSkinningParams>>,
		/// True when raster binds `gfx.deformed_vertex_buf` instead of the static bind VB.
		use_deformed_vertices: bool,
		/// Fingerprints to stamp on `GraphicsSlot` once submit succeeds.
		pending_deformed_base_fp: Option<u64>,
		pending_skin_palette_fp: Option<u64>,
		/// Scene-pass clear color, pre-scaled by `1/auto_exposure` so the
		/// display-authored background stays WYSIWYG through the post exposure.
		clear: [f32; 4],
		/// Camera view-projection matrix (jittered when TAA is active), unjittered
		/// view-projection for temporal reprojection, and frustum planes for culling.
		cull_camera: Box<(Mat4, Mat4, [[f32; 4]; 6])>,
		/// Optional 2-pass GPU compute auto-exposure parameters.
		exposure_params: Option<SceneExposureParams>,
		/// Split compute post-processing stage parameters.
		post_compute_params: Box<ScenePostComputeParams>,
		/// Optional full-resolution Halton-jittered TAA parameters.
		taa_params: Option<SceneTaaParams>,
		/// Byte extents of current `instance_buf` and `deformed_vertex_buf` for
		/// Wave 4D per-object rigid & skinned motion-vector snapshots.
		motion_extents: (usize, usize),
		/// Optional GPU instanced 3D viewport overlay payload (skeletons/joints).
		overlay: Option<Box<SceneOverlayPayload>>,
		/// Optional Wave 3B Clustered 3D Froxel Light Grid payload (up to 512 local lights).
		light_grid: Option<Box<SceneLightGridPayload>>,
	},
	/// Procedural canvas grid — 100-byte push, vertexless 3-vertex draw.
	CanvasGrid {
		push_data: [u8; 100],
	},
}

/// Node-table extent for the compute instance pass in `BuildingSource::Surface`.
pub(crate) struct SceneTransformParams {
	pub(crate) node_count: u32,
	pub(crate) tangents: bool,
	pub(crate) max_depth: u32,
}

/// GPU auto-exposure compute parameters for `BuildingSource::Surface`.
pub(crate) struct SceneExposureParams {
	pub(crate) analytic_luminance: f32,
	pub(crate) dome_fill: f32,
	pub(crate) premultiplied: bool,
	pub(crate) reset_adaptation: bool,
}

/// Split compute post-processing stage parameters for `BuildingSource::Surface`.
pub(crate) struct ScenePostComputeParams {
	pub(crate) do_bloom: bool,
	pub(crate) bloom_threshold: f32,
	pub(crate) do_ao: bool,
	pub(crate) do_gi: bool,
	pub(crate) ao_radius: f32,
	pub(crate) ao_softness: f32,
	pub(crate) do_ssr: bool,
	pub(crate) do_dof: bool,
	pub(crate) sun_flare_xy: Option<[f32; 3]>,
	pub(crate) premultiplied: bool,
	pub(crate) gpu_exposure: bool,
	pub(crate) pc_exposure: f32,
	pub(crate) proj: [f32; 8],
	pub(crate) inv_vp: [u8; 64],
}

impl ScenePostComputeParams {
	pub(crate) fn any_active(&self) -> bool {
		self.do_bloom
			|| self.do_ao
			|| self.do_gi
			|| self.do_ssr
			|| self.do_dof
			|| self.sun_flare_xy.is_some()
	}
}

/// GPU skeletal-skinning extent for `BuildingSource::Surface`.
pub(crate) struct SceneSkinningParams {
	pub(crate) record_count: u32,
	pub(crate) vertex_bytes: u64,
	pub(crate) palette_bytes: u64,
	pub(crate) init_copy: bool,
}

/// Persistent ping-pong temporal history state owned by [`RendererState`] (Wave 4A).
pub(crate) struct TemporalHistoryState {
	pub(crate) targets: Arc<TemporalHistoryTargets>,
	pub(crate) bank_layouts: [vk::ImageLayout; 2],
	pub(crate) write_bank: usize,
	pub(crate) frame_index: u32,
	pub(crate) prev_vp: Option<Mat4>,
	pub(crate) prev_proj_fp: u64,
	pub(crate) prev_scene_fp: u64,
	pub(crate) prev_ss_mask: u8,
	pub(crate) prev_ssr_active: bool,
}

/// Per-frame parameters for full-resolution Halton-jittered TAA (Wave 4B).
#[derive(Clone, Copy)]
pub(crate) struct SceneTaaParams {
	pub(crate) jitter_uv: [f32; 2],
	pub(crate) sharpen: bool,
}

/// Persistent full-resolution ping-pong TAA history state owned by [`RendererState`] (Wave 4B).
pub(crate) struct TaaHistoryState {
	pub(crate) targets: Arc<TaaHistoryTargets>,
	pub(crate) bank_layouts: [vk::ImageLayout; 2],
	pub(crate) write_bank: usize,
	pub(crate) frame_index: u32,
	pub(crate) prev_vp: Option<Mat4>,
	pub(crate) prev_proj_fp: u64,
	pub(crate) prev_scene_fp: u64,
}

/// Persistent previous-frame GPU vertex & instance buffers for per-object rigid
/// and GPU-skinned motion vectors (Wave 4D).
#[derive(Default)]
pub(crate) struct MotionHistoryState {
	pub(crate) prev_instance_buf: Option<MeshBuffer>,
	pub(crate) prev_instance_bytes: usize,
	pub(crate) prev_deformed_vb: Option<MeshBuffer>,
	pub(crate) prev_deformed_bytes: usize,
	pub(crate) prev_vp: Option<Mat4>,
	pub(crate) prev_scene_fp: u64,
	pub(crate) prev_nodes_fp: Option<u64>,
	pub(crate) prev_deformed_base_fp: Option<u64>,
	pub(crate) prev_skin_fp: Option<u64>,
}

/// Wave 3B Clustered 3D Froxel Light Grid payload for `BuildingSource::Surface`.
pub(crate) struct SceneLightGridPayload {
	pub(crate) lights_bytes: Vec<u8>,
	pub(crate) push_data: [u8; 96],
	pub(crate) light_count: u32,
}

pub(crate) enum SlotState {
	Free,
	Building,
	Submitted(Event),
}

impl RendererState {
	pub(crate) fn mark_texture_consumed(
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
		std::mem::forget(std::mem::take(&mut self.z_prepass_pipelines));
		std::mem::forget(self.scene_transparency.take());
		std::mem::forget(self.scene_shadow_pipeline.take());
		std::mem::forget(self.scene_shadow_opaque_pipeline.take());
		std::mem::forget(self.scene_dof_depth_pipeline.take());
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
		std::mem::forget(self.scene_post_comp_pipeline.take());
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
		std::mem::forget(self.light_grid_descriptors.take());
		std::mem::forget(self.light_grid_pipeline.take());
		std::mem::forget(self.exposure_descriptors.take());
		std::mem::forget(self.exposure_hist_pipeline.take());
		std::mem::forget(self.exposure_adapt_pipeline.take());
		std::mem::forget(self.exposure_hist_buf.take());
		std::mem::forget(self.exposure_state_buf.take());
		std::mem::forget(self.post_compute_descriptors.take());
		std::mem::forget(self.post_compute_pipelines.take());
		std::mem::forget(self.temporal_descriptors.take());
		std::mem::forget(self.temporal_pipeline.take());
		std::mem::forget(self.temporal_history.take());
		std::mem::forget(self.taa_descriptors.take());
		std::mem::forget(self.taa_pipeline.take());
		std::mem::forget(self.taa_history.take());
		std::mem::forget(self.scene_velocity_pipeline.take());
		std::mem::forget(self.motion_history.prev_instance_buf.take());
		std::mem::forget(self.motion_history.prev_deformed_vb.take());
		std::mem::forget(self.env_brdf_lut.take());
		std::mem::forget(self.prefiltered_dome.take());
		std::mem::forget(self.env_sh_zero.take());
		std::mem::forget(self._surface_layouts.take());
	}
}

// ── Return-type aliases ───────────────────────────────────────────────────────

/// Resolved draw parameters from [`Renderer::resolve_graphics_source`].
pub(crate) type DrawParams = (
	u32,
	Vec<u8>,
	vk::ShaderStageFlags,
	vk::Pipeline,
	vk::PipelineLayout,
	Vec<vk::DescriptorSet>,
);
