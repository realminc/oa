use std::{
	mem::ManuallyDrop,
	sync::{Arc, Mutex, OnceLock},
};

use crate::{
	Error, Result,
	runtime::dna::kernel::{KernelId, ShaderRequirements},
};

pub(in crate::runtime) mod buffer;
pub(in crate::runtime) mod command;
pub(in crate::runtime) mod commands;
pub(in crate::runtime) mod descriptor;
pub(in crate::runtime) mod dispatch;
pub(in crate::runtime) mod image;
pub(crate) mod pipeline;
#[cfg(feature = "crypto")]
pub(in crate::runtime) mod pqc;
pub(in crate::runtime) mod retirement;
#[cfg_attr(
	not(test),
	expect(
		dead_code,
		reason = "private PQC storage substrate; secret algorithms are not admitted"
	)
)]
pub(in crate::runtime) mod secret_buffer;
pub(in crate::runtime) mod specialization;
pub(in crate::runtime) mod submit;
pub(in crate::runtime) mod swapchain;
pub(in crate::runtime) mod timeline;
pub(in crate::runtime) mod timestamp;
pub(in crate::runtime) mod transparency;
#[cfg(feature = "video")]
pub(in crate::runtime) mod video;
pub(in crate::runtime) mod vkcache;

use buffer::RecycledBuffer;
use command::{CommandPool, CommandPoolKind};
use commands::{RenderingCommands, SyncCommands};
use descriptor::DescriptorHeap;
use pipeline::{ComputePipeline, GraphicsPipeline};
use timeline::Timeline;

use super::{
	configuration::DeviceConfiguration, features::ExecutionProfile, physical::DevicePhysical,
};
use crate::runtime::Instance;

pub(super) const MAX_RECYCLED_STORAGE_BUFFERS: usize = 256;
pub(super) const MAX_RECYCLED_STORAGE_BYTES: usize = 256 * 1024 * 1024;

/// Per-draw parameters for [`Device::record_scene_frame`].
///
/// Each entry in the draw list is dispatched as one `vkCmdDrawIndexed` within
/// a single dynamic render pass. Push constants and the material descriptor
/// set (set 1) are re-bound per draw; the scene set (set 0) and vertex/index
/// buffers are bound once before the loop.
#[derive(Clone)]
pub(crate) struct SceneDrawCmd {
	/// First index in the shared mesh index buffer.
	pub index_start: u32,
	/// Number of indices for this draw.
	pub index_count: u32,
	/// Element in the frame's instance-rate vertex binding.
	pub instance: u32,
	/// Raw push constant bytes (must be `SURFACE_PUSH_SIZE` long).
	pub push_data: [u8; 128],
	/// Index into the bindless `materials[]` SSBO (also packed at offset 120 of `push_data`).
	pub material_index: u32,
	/// When `true` this draw belongs to the transparent/blend pass.
	pub is_blend: bool,
	/// Samples the HDR composite of draws behind this layer.
	pub refracts: bool,
	/// Blend the back faces of a two-sided thin sheet before its front faces.
	pub split_transmission_faces: bool,
	/// True when the draw's world bounding sphere intersects the camera frustum.
	/// Offscreen opaque draws stay in the list for shadow cascades only.
	pub camera_visible: bool,
	/// True when hardware `CullModeFlagBits::BACK_BIT` can safely cull backfaces
	/// before rasterization (single-sided opaque non-wireframe draw).
	pub cull_back: bool,
	/// True when shadow rasterization needs alpha-cutout fragment testing.
	pub is_alpha_masked: bool,
}

/// Compute stage producing the per-node instance stream consumed by the
/// Surface vertex stage's instance-rate binding, lowered into the frame's
/// executable graph as a `GraphNode::CustomCompute` ahead of the raster node.
///
/// The dispatch writes `instance_buffer` through storage descriptors; the
/// hazard plan derives the compute-write → vertex-attribute-read barrier
/// against the raster node's declared fetch. The whole frame retires under
/// the single submission event.
pub(crate) struct SceneTransformDispatch {
	/// Compute pipeline running `scene_instances.comp`; owns the push range.
	pub pipeline: Arc<ComputePipeline>,
	/// Set 0: node records in (binding 0), instance stream out (binding 1).
	pub descriptor_set: vk::DescriptorSet,
	/// Number of scene nodes in `node_buffer`.
	pub node_count: u32,
	/// Tangent-sign flag (1 when mesh tangents are packed in vertex colors).
	pub tangents: u32,
	/// Maximum hierarchy depth (`0` for flat scenes -> single dispatch).
	pub max_depth: u32,
	/// Workgroup count along X: `ceil(node_count / 64)`.
	pub group_count: u32,
	/// Node-table input read through storage descriptors.
	pub node_buffer: vk::Buffer,
	/// Byte range of `node_buffer` the dispatch reads.
	pub node_size: u64,
	/// Compute output consumed by vertex fetch; covered by the barrier.
	pub instance_buffer: vk::Buffer,
	/// Byte range of `instance_buffer` made visible to vertex fetch.
	pub instance_size: u64,
}

/// Compute stage evaluating 4-influence GPU skeletal skinning into the slot's
/// device-local vertex buffer ahead of the scene raster node.
pub(crate) struct SceneSkinningDispatch {
	/// Compute pipeline running `scene_skinning.comp`; owns the push range.
	pub pipeline: Arc<ComputePipeline>,
	/// Set 0: bind vertices (0), skin records (1), bone palette (2), out vertices (3).
	pub descriptor_set: vk::DescriptorSet,
	/// Raw push constant bytes: skinned vertex record count.
	pub push_data: [u8; 4],
	/// Workgroup count along X: `ceil(record_count / 64)`.
	pub group_count: u32,
	/// Optional one-time copy seeding `out_buffer` from `bind_buffer` (static +
	/// bind vertices) when this slot first sees a new `PackedSceneGeometry`.
	pub pre_copy: Option<(vk::Buffer, vk::Buffer, u64)>,
	pub bind_buffer: vk::Buffer,
	pub bind_size: u64,
	pub records_buffer: vk::Buffer,
	pub records_size: u64,
	pub palette_buffer: vk::Buffer,
	pub palette_size: u64,
	pub out_buffer: vk::Buffer,
	pub out_size: u64,
}

/// Parameters for the optional ground-grid pass inside
/// [`Device::record_scene_frame`].
///
/// The grid is one procedural quad drawn between opaque and blended meshes.
#[derive(Clone)]
pub(crate) struct SceneGridDraw {
	/// Vertexless scene-grid pipeline with depth test and writes.
	pub pipeline: vk::Pipeline,
	/// Pipeline layout owning the grid push range.
	pub pipeline_layout: vk::PipelineLayout,
	pub push_data: [u8; 112],
}

#[derive(Clone)]
pub(crate) struct SceneShadowDraw {
	pub pipeline: vk::Pipeline,
	pub opaque_pipeline: vk::Pipeline,
	pub projections: [[u8; 64]; image::SCENE_SHADOW_CASCADES],
	pub layout: SceneShadowLayout,
}

#[derive(Clone, Copy)]
pub(crate) struct SceneShadowLayout {
	pub tile_size: u32,
	pub count: usize,
}

impl SceneShadowLayout {
	pub(crate) fn extent(self) -> u32 {
		if self.count == 1 {
			self.tile_size
		} else {
			self.tile_size * 2
		}
	}
}

/// One draw call for the optional selection & hover silhouette mask pass
/// (also reused for the optional GPU `R32_UINT` Node-ID pick pass).
#[derive(Clone)]
pub(crate) struct SceneSelectionMaskDraw {
	pub index_start: u32,
	pub index_count: u32,
	pub instance: u32,
	pub push_data: [u8; 128],
}

/// Optional GPU `R32_UINT` Node-ID pick pass recorded inside `SceneFrameNode`.
#[derive(Clone)]
pub(crate) struct ScenePickFrame {
	pub pipeline: vk::Pipeline,
	pub draws: Vec<SceneSelectionMaskDraw>,
	pub color: SceneAttachmentView,
	pub depth: SceneAttachmentView,
	pub extent: [u32; 2],
	pub readback: vk::Buffer,
}

/// Optional GPU instanced 3D viewport overlay pass (joint spheres, bone
/// pyramids, and LRA line triads) drawn into the resolved display target with
/// hardware depth occlusion.
#[derive(Clone)]
pub(crate) struct SceneOverlayDraw {
	/// `true` clears a private depth buffer (x-ray through geometry); `false`
	/// loads and tests the resolved scene depth like normal geometry.
	pub xray: bool,
	pub mesh_pipeline: vk::Pipeline,
	pub line_pipeline: vk::Pipeline,
	pub pipeline_layout: vk::PipelineLayout,
	pub push_data: [u8; 96],
	/// Static unit mesh vertex buffer (`[sphere_verts, bone_verts]`).
	pub mesh_vertex_buffer: vk::Buffer,
	/// Static unit mesh index buffer (`[sphere_indices, bone_indices]`).
	pub mesh_index_buffer: vk::Buffer,
	/// Dynamic per-instance buffer (`[sphere_instances, bone_instances]`).
	pub instance_buffer: vk::Buffer,
	pub sphere_index_count: u32,
	pub sphere_instance_count: u32,
	pub bone_index_first: u32,
	pub bone_index_count: u32,
	pub bone_vertex_offset: i32,
	pub bone_instance_first: u32,
	pub bone_instance_count: u32,
	/// Optional dynamic vertex buffer of world-space LRA line vertices.
	pub line_vertex_buffer: vk::Buffer,
	pub line_vertex_count: u32,
}

/// One contiguous indirect-draw bucket for `vkCmdDrawIndexedIndirectCount`.
#[derive(Clone, Copy)]
pub(crate) struct SceneIndirectBucket {
	pub cull_back: bool,
	pub is_alpha_masked: bool,
	pub material_index: u32,
	/// Starting command index inside `indirect_cmds_buf`.
	pub offset: u32,
	/// Maximum number of draws in this bucket (`maxDrawCount`).
	pub max_count: u32,
	/// Index into `draw_counts_buf` (`countBufferOffset = bucket_index * 4`).
	pub bucket_index: u32,
}

/// Per-mip parameters for building the conservative max-depth Hi-Z pyramid.
#[derive(Clone, Copy)]
pub(crate) struct SceneHizMipStep {
	pub descriptor_set: vk::DescriptorSet,
	pub base_mip: u32,
	pub mip_count: u32,
	pub src_width: u32,
	pub src_height: u32,
	pub dst_width: u32,
	pub dst_height: u32,
}

/// Hi-Z depth pyramid build pass recorded inside `record_scene_raster`.
#[derive(Clone)]
pub(crate) struct SceneHizPass {
	pub pipeline: vk::Pipeline,
	pub pipeline_layout: vk::PipelineLayout,
	pub hiz_image: vk::Image,
	pub mip_levels: u32,
	pub old_layout: vk::ImageLayout,
	pub steps: Vec<SceneHizMipStep>,
}

/// Clustered 3D Froxel Light Grid injection compute pass (`scene_light_grid.comp.slang`).
#[derive(Clone, Copy)]
pub(crate) struct SceneLightGridPass {
	pub pipeline: vk::Pipeline,
	pub pipeline_layout: vk::PipelineLayout,
	pub descriptor_set: vk::DescriptorSet,
	pub grid_buffer: vk::Buffer,
	pub indices_buffer: vk::Buffer,
	pub push_data: [u8; 96],
}

/// GPU frustum + two-phase Hi-Z occlusion culling & indirect draw compaction.
#[derive(Clone)]
pub(crate) struct SceneCullPass {
	pub pipeline: vk::Pipeline,
	pub pipeline_layout: vk::PipelineLayout,
	pub phase0_set: vk::DescriptorSet,
	/// Present when a valid previous-frame Hi-Z pyramid was tested in Phase 0,
	/// enabling Phase 1 disocclusion rescue against the current frame's Hi-Z.
	pub phase1_set: Option<vk::DescriptorSet>,
	pub group_count: u32,
	pub indirect_buffer: vk::Buffer,
	pub counts_buffer: vk::Buffer,
	pub counts_bytes: u64,
	pub occluded_buffer: vk::Buffer,
	pub push_data: [u8; 128],
	pub buckets: Vec<SceneIndirectBucket>,
}

/// 2-pass GPU compute auto-exposure (256-bin log2 histogram + temporal adapt).
#[derive(Clone)]
pub(crate) struct SceneExposurePass {
	pub hist_pipeline: vk::Pipeline,
	pub hist_layout: vk::PipelineLayout,
	pub hist_set: vk::DescriptorSet,
	pub hist_push: [u8; 16],
	pub adapt_pipeline: vk::Pipeline,
	pub adapt_layout: vk::PipelineLayout,
	pub adapt_set: vk::DescriptorSet,
	pub adapt_push: [u8; 16],
	pub hist_buffer: vk::Buffer,
	pub state_buffer: vk::Buffer,
	pub init_clear_hist: bool,
}

/// One downsample or upsample step of the compute bloom pyramid.
#[derive(Clone, Copy)]
pub(crate) struct SceneBloomStep {
	pub descriptor_set: vk::DescriptorSet,
	pub dst_mip: u32,
	/// Number of mips written by this dispatch (`1` for Mode 0/1/2, `1..=3` for Mode 3 LDS SPD).
	pub mip_count: u32,
	/// True when `dst_mip` is currently in `SHADER_READ_ONLY_OPTIMAL` and must
	/// transition to `GENERAL` before this upsample step writes to it.
	pub pre_general_barrier: bool,
	pub dst_width: u32,
	pub dst_height: u32,
	pub push_data: [u8; 32],
}

/// Single-pass 4-mip LDS compute HDR mip-chain downsample pass (`scene_hdr_mips.comp.slang`).
#[derive(Clone, Copy)]
pub(crate) struct SceneHdrMipsPass {
	pub pipeline: vk::Pipeline,
	pub pipeline_layout: vk::PipelineLayout,
	pub descriptor_set: vk::DescriptorSet,
	pub dst1_width: u32,
	pub dst1_height: u32,
	pub mip_count: u32,
}

/// Unified half-resolution temporal reprojection & denoising pass (Wave 4A).
#[derive(Clone, Copy)]
pub(crate) struct SceneTemporalPass {
	pub pipeline: vk::Pipeline,
	pub pipeline_layout: vk::PipelineLayout,
	pub descriptor_set: vk::DescriptorSet,
	pub prev_images: [vk::Image; 4],
	pub prev_needs_init: bool,
	pub curr_images: [vk::Image; 4],
	pub curr_old_layout: vk::ImageLayout,
	pub push_data: [u8; 116],
}

/// Split compute post-processing passes executed before the slim resolve pass:
/// 1-thread sun-flare occlusion, Karis bloom pyramid, half-res SSAO/SSGI +
/// separable bilateral blur, half-res Hi-Z SSR, and half-res tile-culled DoF.
#[derive(Clone)]
pub(crate) struct ScenePostComputePass {
	pub fx_set: vk::DescriptorSet,
	pub half_width: u32,
	pub half_height: u32,
	pub tile_width: u32,
	pub tile_height: u32,
	pub old_fx_layout: vk::ImageLayout,
	pub old_bloom_layout: vk::ImageLayout,
	pub fx_images: [vk::Image; 8],
	pub bloom_image: vk::Image,
	pub bloom_mips: u32,
	pub exposure_state_buffer: vk::Buffer,
	/// 32-byte indirect dispatch arguments buffer (`[0..16)` DoF, `[16..32)` SSR).
	pub tile_indirect_buffer: vk::Buffer,
	/// Compacted active tile coordinate worklist SSBO for DoF & SSR indirect dispatch.
	pub active_tiles_buffer: vk::Buffer,
	/// Optional 1-thread sun-flare disk occlusion test (`exposure_state[1].x`).
	pub sun_occ: Option<(vk::Pipeline, vk::PipelineLayout, [u8; 20])>,
	/// Optional compute Karis bloom downsample + tent upsample pyramid.
	pub bloom: Option<(vk::Pipeline, vk::PipelineLayout, Vec<SceneBloomStep>)>,
	/// Optional half-res SSAO/SSGI + optional separable H/V bilateral blur.
	pub ss_lighting: Option<(vk::Pipeline, vk::PipelineLayout, [u8; 52])>,
	pub ss_blur: Option<(vk::Pipeline, vk::PipelineLayout, [u8; 44], [u8; 44])>,
	/// Optional OA DNA halo-tiled `groupshared` single-dispatch fused SSAO/SSGI +
	/// H/V bilateral blur pipeline (replaces `ss_lighting` + `ss_blur` + 2 barriers).
	pub ss_fused: Option<(vk::Pipeline, vk::PipelineLayout, [u8; 56], [u32; 3])>,
	/// Optional closed-loop autotuning `(signature, route)` bracketed around the
	/// active SS post section (`ss_fused` or split `ss_lighting + ss_blur`).
	pub ss_route_timing: Option<(u64, crate::runtime::dna::tuning::ObservedRoute)>,
	/// Live Vulkan timestamp query pool created during `record_scene_frame` for
	/// `ss_route_timing`.
	pub(crate) ss_route_timings: Option<std::sync::Arc<timestamp::RouteTimings>>,
	/// Optional half-res Hi-Z SSR pass.
	pub ssr: Option<(vk::Pipeline, vk::PipelineLayout, [u8; 128])>,
	/// Optional half-res 3-stage tile-culled DoF pass.
	pub dof: Option<(vk::Pipeline, vk::PipelineLayout, [u8; 48])>,
	/// Optional unified half-res temporal reprojection & denoising pass (SS + SSR).
	pub temporal: Option<SceneTemporalPass>,
}

/// Parameters for the HDR → display resolve pass inside
/// [`Device::record_scene_frame`].
///
/// After the scene draws finish into the linear HDR attachment, this
/// vertexless pass samples it and writes the final UNORM image.
pub(crate) struct ScenePostDraw<'a> {
	pub shadow: Option<SceneShadowDraw>,
	pub selection_mask: Option<(vk::Pipeline, &'a [SceneSelectionMaskDraw])>,
	/// Optional GPU `R32_UINT` Node-ID pick pass (reuses `SceneSelectionMaskDraw`
	/// with `face_pass = node_index + 1`).
	pub pick: Option<(vk::Pipeline, &'a [SceneSelectionMaskDraw])>,
	/// Optional GPU instanced 3D viewport overlay pass (skeletons/joints).
	pub overlay: Option<SceneOverlayDraw>,
	/// Optional single-sample G-buffer pipeline for SSR (used when MSAA or
	/// wireframe cannot emit MRT G-buffer attachments in the main opaque pass).
	pub gbuffer_pipeline: Option<vk::Pipeline>,
	/// Optional MRT opaque + cull pipelines emitting HDR + SSR G-buffer in one pass.
	pub mrt_pipelines: Option<(vk::Pipeline, vk::Pipeline)>,
	/// Optional vertex-only depth prepass pipelines `(double_sided, cull_back)`
	/// executed before dense opaque scenes to eliminate shading overdraw.
	pub z_prepass: Option<(vk::Pipeline, vk::Pipeline)>,
	/// Per-material JIT-specialized graph pipelines: `[opaque, opaque_cull, blend]`
	/// indexed by `material_index`. `None` falls back to the stock pipeline.
	pub material_graph_pipelines: Vec<[Option<Arc<GraphicsPipeline>>; 3]>,
	/// Optional single-sample depth-only pipeline for translucent DoF surface depth.
	pub dof_depth_pipeline: Option<vk::Pipeline>,
	/// True when DoF reuses single-sample `peel.layers[0]` as translucent depth.
	pub dof_reuse_peel_depth: bool,
	pub transparency: Option<(&'a transparency::SceneTransparency, usize)>,
	pub refraction: bool,
	pub refraction_depth: bool,
	/// True when any resolve stage or auto-exposure meter reads HDR mips > 0.
	pub hdr_mips: bool,
	/// Optional 4-mip LDS compute HDR mip-chain downsample pass (replaces serial blits).
	pub hdr_mips_compute: Option<SceneHdrMipsPass>,
	/// True when auto-exposure metering needs the deepest HDR mip copied to host.
	pub meter_copy: bool,
	/// True when the caller needs full-resolution RGBA8 GPU→host color readback.
	pub color_readback: bool,
	/// Hardware raster sample count and resolved depth mode, when enabled.
	pub multisample: Option<(vk::SampleCountFlags, vk::ResolveModeFlags)>,
	/// Vertexless scene-post pipeline (no depth, opaque).
	pub pipeline: vk::Pipeline,
	/// Pipeline layout owning the sampler set and post push range.
	pub pipeline_layout: vk::PipelineLayout,
	/// Optional single-dispatch compute resolve pipeline (`scene_post.comp.slang`)
	/// writing directly to storage display/TAA-staging color (Wave 4C).
	pub post_compute_resolve: Option<(vk::Pipeline, vk::PipelineLayout)>,
	/// Descriptor set 0: combined image sampler bound to the HDR view.
	pub descriptor_set: vk::DescriptorSet,
	/// Raw push constant bytes (must be `SCENE_POST_PUSH_SIZE` long).
	pub push_data: Vec<u8>,
	/// Optional Hi-Z depth pyramid build pass.
	pub hiz: Option<SceneHizPass>,
	/// Optional GPU frustum + two-phase Hi-Z indirect opaque culling pass.
	pub cull: Option<SceneCullPass>,
	/// Optional Clustered 3D Froxel Light Grid injection compute pass.
	pub light_grid: Option<SceneLightGridPass>,
	/// Optional 2-pass GPU compute auto-exposure histogram & adaptation pass.
	pub exposure: Option<SceneExposurePass>,
	/// Optional split compute post-processing passes (bloom, SSAO/SSGI, SSR, DoF, sun-occ).
	pub post_compute: Option<ScenePostComputePass>,
	/// Optional full-resolution Halton-jittered TAA compute resolve pass.
	pub taa: Option<SceneTaaPass>,
	/// Optional per-object rigid & GPU-skinned motion vector pass + snapshot copies (Wave 4D).
	pub velocity: Option<SceneVelocityPass>,
}

/// Per-object rigid & GPU-skinned motion vector pass + end-of-frame snapshots (Wave 4D).
#[derive(Clone, Copy)]
pub(crate) struct SceneVelocityPass {
	pub render: Option<SceneVelocityRender>,
	pub snapshot_instances: Option<(vk::Buffer, u64)>,
	pub snapshot_vertices: Option<(vk::Buffer, u64)>,
}

#[derive(Clone, Copy)]
pub(crate) struct SceneVelocityRender {
	pub pipeline: vk::Pipeline,
	pub pipeline_layout: vk::PipelineLayout,
	pub velocity_image: vk::Image,
	pub velocity_view: vk::ImageView,
	pub prev_vertex_buffer: vk::Buffer,
	pub prev_instance_buffer: vk::Buffer,
	pub push_data: [u8; 128],
}

/// Full-resolution Halton-jittered Temporal Anti-Aliasing pass (Wave 4B).
#[derive(Clone, Copy)]
pub(crate) struct SceneTaaPass {
	pub pipeline: vk::Pipeline,
	pub pipeline_layout: vk::PipelineLayout,
	pub descriptor_set: vk::DescriptorSet,
	pub staging_image: vk::Image,
	pub staging_view: vk::ImageView,
	pub prev_history_image: vk::Image,
	pub prev_history_layout: vk::ImageLayout,
	pub out_history_image: vk::Image,
	pub push_data: [u8; 96],
}

/// Image/view handles extracted from an owned `RenderAttachment` for a
/// pass payload — the owning attachment stays in the render target.
#[derive(Clone, Copy)]
pub(crate) struct SceneAttachmentView {
	pub image: vk::Image,
	pub view: vk::ImageView,
}

/// One raster frame as executable-graph data — the `GraphNode::Scene`
/// payload.
///
/// `record_scene_frame` resolves attachments, peel layers and layouts on
/// the host, then packs them here: every image/view, draw list, pipeline
/// and push record the pass body needs, plus the raw-handle buffer reads
/// the hazard plan orders against the frame's producers. Recording stays
/// imperative inside the node — attachment and layout sequencing are
/// internal — while compute→fetch buffer edges come from the shared
/// planner.
#[derive(Clone)]
pub(crate) struct SceneFrameNode {
	/// Declared raw-handle buffer accesses — vertex/index/instance fetch
	/// and uniform reads — joined into the executable hazard plan.
	pub graphics: Vec<crate::runtime::graph::executable::GraphicsBufferUse>,
	pub width: u32,
	pub height: u32,
	/// Final UNORM display attachment.
	pub color_image: vk::Image,
	pub color_view: vk::ImageView,
	/// Scene depth attachment.
	pub depth_image: vk::Image,
	pub depth_view: vk::ImageView,
	/// Linear HDR scene attachment sampled by the resolve.
	pub hdr_image: vk::Image,
	pub hdr_view: vk::ImageView,
	pub hdr_mip_levels: u32,
	/// True when this frame must generate HDR mips `1..hdr_mip_levels`.
	pub hdr_mips: bool,
	/// Optional 4-mip LDS compute HDR mip-chain downsample pass.
	pub hdr_mips_compute: Option<SceneHdrMipsPass>,
	/// True when this frame must copy `color_image` into `readback_buf`.
	pub color_readback: bool,
	/// Selection-silhouette mask attachment.
	pub selection_image: vk::Image,
	pub selection_view: vk::ImageView,
	/// Layouts the frame restores its attachments to on completion.
	pub old_color_layout: vk::ImageLayout,
	pub old_hdr_layout: vk::ImageLayout,
	pub old_selection_layout: vk::ImageLayout,
	pub old_gbuffer_layout: vk::ImageLayout,
	/// Readback destination for the final color image. When a mip chain
	/// exists, its tail also holds the deepest HDR mip for exposure metering.
	pub readback_buf: vk::Buffer,
	/// `(buffer_offset, width, height)` of the deepest-HDR-mip texel block in
	/// `readback_buf` for the auto-exposure meter.
	pub meter_region: Option<(u64, u32, u32)>,
	/// Vertex-rate then instance-rate vertex buffer bindings.
	pub vertex_buffers: [vk::Buffer; 2],
	pub index_buffer: vk::Buffer,
	/// Display-referred clear decoded to linear for the HDR attachment.
	pub clear_linear: [f32; 4],
	pub push_stages: vk::ShaderStageFlags,
	/// Opaque Surface pipeline, its alpha-blend variant, and the
	/// hardware back-face-culling variant for `cull_back` draws.
	pub pipeline: vk::Pipeline,
	pub blend_pipeline: vk::Pipeline,
	pub cull_pipeline: vk::Pipeline,
	pub pipeline_layout: vk::PipelineLayout,
	pub scene_set: vk::DescriptorSet,
	pub draws: Vec<SceneDrawCmd>,
	pub grid: Option<SceneGridDraw>,
	/// Shadow pipeline/push plus the resolved shadow-map image and view.
	pub shadow: Option<(SceneShadowDraw, SceneAttachmentView)>,
	/// Prepared depth-peel layers, descriptor sets, and pipelines.
	pub peel: Option<transparency::PeelFrame>,
	/// Selection-mask pipeline and owned draws.
	pub selection: Option<(vk::Pipeline, Vec<SceneSelectionMaskDraw>)>,
	/// Optional GPU `R32_UINT` Node-ID pick pass.
	pub pick: Option<ScenePickFrame>,
	/// Optional GPU instanced 3D viewport overlay pass.
	pub overlay: Option<SceneOverlayDraw>,
	/// MSAA sample count/depth mode plus the multisample color and depth
	/// attachments.
	pub multisample: Option<(
		(vk::SampleCountFlags, vk::ResolveModeFlags),
		[SceneAttachmentView; 2],
	)>,
	/// Opaque HDR snapshot for refraction and its mip count.
	pub refraction: Option<(vk::Image, u32)>,
	/// Opaque depth snapshot for transmission depth checks.
	pub refraction_depth: Option<vk::Image>,
	/// Single-sample G-buffer pipeline and its three attachments.
	pub gbuffer: Option<(vk::Pipeline, [SceneAttachmentView; 3])>,
	/// Optional MRT opaque + cull pipelines emitting HDR + SSR G-buffer in one pass.
	pub mrt_pipelines: Option<(vk::Pipeline, vk::Pipeline)>,
	/// Optional vertex-only depth prepass pipelines `(double_sided, cull_back)`
	/// executed before dense opaque scenes to eliminate shading overdraw.
	pub z_prepass: Option<(vk::Pipeline, vk::Pipeline)>,
	/// Per-material JIT-specialized graph pipelines: `[opaque, opaque_cull, blend]`
	/// indexed by `material_index`. `None` falls back to the stock pipeline.
	pub material_graph_pipelines: Vec<[Option<Arc<GraphicsPipeline>>; 3]>,
	/// Translucent DoF depth pipeline and its attachment.
	pub dof_depth: Option<(vk::Pipeline, SceneAttachmentView)>,
	/// True when DoF reuses `peel.layers[0]` as translucent depth.
	pub dof_reuse_peel_depth: bool,
	/// HDR → display resolve pipeline state.
	pub post_pipeline: vk::Pipeline,
	pub post_pipeline_layout: vk::PipelineLayout,
	/// Optional compute resolve pipeline (`scene_post.comp.slang`) bypassing
	/// the fullscreen triangle render pass when storage writes are supported.
	pub post_compute_resolve: Option<(vk::Pipeline, vk::PipelineLayout)>,
	pub post_descriptor_set: vk::DescriptorSet,
	pub post_push_data: Vec<u8>,
	/// Optional conservative max-depth Hi-Z pyramid build pass.
	pub hiz: Option<SceneHizPass>,
	/// Optional GPU frustum + two-phase Hi-Z indirect opaque culling pass.
	pub cull: Option<SceneCullPass>,
	/// Optional Clustered 3D Froxel Light Grid injection compute pass.
	pub light_grid: Option<SceneLightGridPass>,
	/// Optional 2-pass GPU compute auto-exposure histogram & adaptation pass.
	pub exposure: Option<SceneExposurePass>,
	/// Optional split compute post-processing passes (bloom, SSAO/SSGI, SSR, DoF, sun-occ).
	pub post_compute: Option<ScenePostComputePass>,
	/// Optional full-resolution Halton-jittered TAA compute resolve pass.
	pub taa: Option<SceneTaaPass>,
	/// Optional per-object rigid & GPU-skinned motion vector pass + snapshot copies.
	pub velocity: Option<SceneVelocityPass>,
}

/// Geometry source for one graphics frame record.
///
/// `Indexed` binds the shared vertex/index buffers and issues
/// `vkCmdDrawIndexed`; `Vertexless` binds nothing and issues `vkCmdDraw` —
/// the vertex shader derives positions from `SV_VertexID` (fullscreen
/// triangle and generated-geometry pipelines).
pub(in crate::runtime) enum FrameDraw {
	Indexed {
		vertex_buffer: vk::Buffer,
		index_buffer: vk::Buffer,
		index_count: u32,
	},
	Vertexless {
		vertex_count: u32,
	},
}

/// Vulkan executor resources, owned once by Device; never independently retained.
/// Explicit reduction-order selection for tile candidates:
/// `Deterministic` suppresses order-changing subgroup candidates,
/// `Throughput` offers every one the device supports, and `Default`
/// keeps each per-kernel flag in charge.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::runtime) enum TileReduceOrder {
	Default,
	Deterministic,
	Throughput,
}

pub(in crate::runtime) struct DeviceLogical {
	pub(super) handle: ManuallyDrop<std::sync::Arc<vk::Device>>,
	pub(super) sync_commands: SyncCommands,
	pub(super) rendering_commands: RenderingCommands,
	pub(super) allocator: ManuallyDrop<vk::mem::SynchronizedAllocator<'static>>,
	pub(super) command_pool: Mutex<CommandPool>,
	pub(super) graphics_command_pool: Mutex<Option<CommandPool>>,
	pub(super) transfer_command_pool: Mutex<Option<CommandPool>>,
	pub(super) video_decode_command_pool: Mutex<Option<CommandPool>>,
	pub(super) video_encode_command_pool: Mutex<Option<CommandPool>>,
	pub(super) worker_command_pools: command::WorkerCommandPoolBank,
	pub(super) timeline: Timeline,
	pub(super) descriptors: DescriptorHeap,
	pub(super) storage_pool: Mutex<StoragePool>,
	// None means unsupported; an empty OnceLock means admitted but not compiled.
	pub(super) pipelines: Vec<Option<OnceLock<ComputePipeline>>>,
	pub(super) pipeline_creation: Mutex<PipelineCreation>,
	/// Opt-in `OA_JIT_FUSION` specialization state; empty until the first fused
	/// node requests admission.
	pub(super) jit: Mutex<specialization::JitFusion>,
	/// Extension-kernel pipelines admitted through the public `oa::compute`
	/// surface, keyed by caller-derived content hash. Consulted before the jit
	/// table at record time; extension admissions never touch fusion census.
	pub(super) extensions: Mutex<std::collections::HashMap<Vec<u8>, Arc<pipeline::ComputePipeline>>>,
	/// Device-lifetime fusion decision counters; never affect routing.
	pub(super) fusion_census: crate::runtime::dna::fusion::census::FusionCensus,
	/// Tape-vs-per-op element bound for elementwise fusion, seeded per
	/// device at creation. Routing policy, not a capability bound.
	pub(super) tape_bound_elements: u32,
	/// Single-head SDPA merge admission, seeded per device at creation.
	/// Every current class seeds `false` — the route changed the canonical
	/// Byte-MoE trajectory on Xe and was net-negative on Haswell.
	pub(super) single_head_sdpa_route: bool,
	/// Per-submission estimated-cost budget in nanoseconds, seeded per
	/// device at creation. Plans over the estimate split at node
	/// boundaries; a single over-budget node declines before submission.
	pub(super) submission_budget_ns: u64,
	pub(super) compute_queue: vk::Queue,
	pub(super) graphics_queue: Option<vk::Queue>,
	pub(super) transfer_queue: Option<vk::Queue>,
	pub(super) video_decode_queue: Option<vk::Queue>,
	pub(super) video_encode_queue: Option<vk::Queue>,
	pub(super) timestamp_period_ns: f64,
	pub(super) compute_timestamp_valid_bits: u32,
}

#[derive(Default)]
pub(super) struct StoragePool {
	pub(super) free: Vec<RecycledBuffer>,
	pub(super) bytes: usize,
}

/// Serializes compute-pipeline creation and every host access to the primary
/// pipeline cache it owns.
///
/// Vulkan requires external synchronization for host access to one
/// `VkPipelineCache`: lazy creation in `require_kernel`, the primary-cache
/// snapshot, and the final worker merge all hold this lock, while parallel
/// preload workers compile against their own per-worker caches.
pub(super) struct PipelineCreation {
	pub(super) cache: Option<pipeline::PipelineCache>,
}

/// Exclusive host access to the primary pipeline cache.
///
/// Vulkan requires external synchronization for every host access to one
/// `VkPipelineCache`; holding this guard across a `vkCreate*Pipelines` call
/// satisfies that requirement. The handle is `NULL` when the driver cache is
/// absent, which requests uncached pipeline creation.
pub(in crate::runtime) struct PipelineCacheGuard<'a> {
	pub(in crate::runtime::device) _guard: std::sync::MutexGuard<'a, PipelineCreation>,
	pub(in crate::runtime::device) raw: vk::PipelineCache,
}

impl PipelineCacheGuard<'_> {
	pub(in crate::runtime) const fn raw(&self) -> vk::PipelineCache {
		self.raw
	}
}

impl DeviceLogical {
	pub(super) fn new(
		instance: &Instance,
		physical: &DevicePhysical,
		configuration: &DeviceConfiguration,
	) -> Result<Self> {
		let shader_requirements = KernelId::ALL
			.into_iter()
			.map(|kernel| {
				let artifact = kernel.artifact();
				if artifact.is_stub() {
					Ok(ShaderRequirements::default())
				} else {
					artifact.requirements()
				}
			})
			.collect::<Result<Vec<_>>>()?;
		let handle = std::sync::Arc::new(configuration.create_device(instance, physical.handle)?);

		let sync_commands = SyncCommands::new(instance, &handle, physical.api_version);
		let rendering_commands = RenderingCommands::new(instance, &handle, physical.api_version);

		// SAFETY: logical-device creation requested queue zero from this family, and
		// the logical device remains alive for the returned queue's full lifetime.
		let compute_queue =
			unsafe { handle.get_device_queue(physical.compute_queue_family, 0) }.map_err(Error::from)?;
		let graphics_queue = physical
			.graphics_queue_family
			.map(|family| {
				// SAFETY: logical-device creation requested queue zero from every unique
				// graphics family retained by physical-device selection.
				unsafe { handle.get_device_queue(family, 0) }.map_err(Error::from)
			})
			.transpose()?;
		let video_decode_queue = physical
			.video
			.decode_queue_family
			.map(|family| {
				// SAFETY: logical-device creation requested queue zero from every unique
				// selected video queue family and the device owns the returned handle.
				unsafe { handle.get_device_queue(family, 0) }.map_err(Error::from)
			})
			.transpose()?;
		let video_encode_queue = physical
			.video
			.encode_queue_family
			.map(|family| {
				// SAFETY: same queue-creation proof as the decode queue above.
				unsafe { handle.get_device_queue(family, 0) }.map_err(Error::from)
			})
			.transpose()?;
		// A dedicated transfer queue exists only when the transfer family is
		// distinct from compute — a same-family transfer resolves to the
		// compute queue instead of a second handle on one family.
		let transfer_queue = physical
			.transfer_queue_family
			.filter(|family| *family != physical.compute_queue_family)
			.map(|family| {
				// SAFETY: same queue-creation proof as the graphics queue above.
				unsafe { handle.get_device_queue(family, 0) }.map_err(Error::from)
			})
			.transpose()?;
		let mut command_pool = match CommandPool::new(
			&handle,
			physical.compute_queue_family,
			CommandPoolKind::Compute,
		) {
			Ok(command_pool) => command_pool,
			Err(error) => {
				// SAFETY: command-pool creation failed, so the device has no live child
				// resources. Creation used no allocation callbacks.
				if let Some(device) = std::sync::Arc::into_inner(handle) {
					unsafe {
						device.destroy(None);
					}
				}
				return Err(error);
			}
		};
		let mut timeline = match Timeline::new(&handle) {
			Ok(timeline) => timeline,
			Err(error) => {
				command_pool.destroy(&handle);
				// SAFETY: timeline creation failed and the command pool was destroyed, so the
				// device has no live children. No callbacks were installed.
				if let Some(device) = std::sync::Arc::into_inner(handle) {
					unsafe {
						device.destroy(None);
					}
				}
				return Err(error);
			}
		};

		// SAFETY: physical.handle belongs to this instance and created this device;
		// the allocator owns its own Arc<Device> clone. On success, Device retains
		// it until after allocator/device destruction.
		let allocator = match unsafe {
			vk::mem::Allocator::new_retained_from_physical_device(
				instance.raw(),
				physical.handle,
				handle.clone(),
			)
		} {
			Ok(allocator) => allocator,
			Err(source) => {
				timeline.destroy(&handle);
				command_pool.destroy(&handle);
				// SAFETY: allocator creation failed and both existing device children were
				// destroyed; new_retained consumed its Arc clone, so this Arc is sole.
				// No callbacks were installed.
				if let Some(device) = std::sync::Arc::into_inner(handle) {
					unsafe {
						device.destroy(None);
					}
				}
				return Err(Error::backend_failure(
					"Vulkan",
					"memory-allocator creation",
					source,
				));
			}
		};
		// SAFETY: the retained allocator carries no outstanding caller borrow, so
		// safe owned adoption applies and OA gets the synchronized surface.
		let allocator = vk::mem::SynchronizedAllocator::new_owned(allocator);
		let descriptors = match DescriptorHeap::new(&handle, physical.limits) {
			Ok(descriptors) => descriptors,
			Err(error) => {
				unsafe {
					let _ = allocator.with_allocator(|a| a.close());
				}
				drop(allocator);
				timeline.destroy(&handle);
				command_pool.destroy(&handle);
				// SAFETY: every successfully created device child was destroyed above;
				// the closed allocator's Arc clone is released, so this Arc is sole.
				if let Some(device) = std::sync::Arc::into_inner(handle) {
					unsafe {
						device.destroy(None);
					}
				}
				return Err(error);
			}
		};
		// DescriptorHeap owns its effective capacity, including pool-allocation
		// reductions. Do not overwrite the physical admission budget with it.
		let timestamp_period_ns = physical.limits.timestamp_period_ns;
		let compute_timestamp_valid_bits = physical.limits.compute_timestamp_valid_bits;
		// The persisted pipeline cache is best-effort: an unreadable or
		// driver-rejected blob degrades to uncached creation. Loading it only
		// after all fallible device children exist keeps the error paths above
		// free of an extra retained device reference.
		let pipeline_cache = pipeline::PipelineCache::open(&handle, physical);
		let mut logical = Self {
			handle: ManuallyDrop::new(handle),
			sync_commands,
			rendering_commands,
			allocator: ManuallyDrop::new(allocator),
			command_pool: Mutex::new(command_pool),
			graphics_command_pool: Mutex::new(None),
			transfer_command_pool: Mutex::new(None),
			video_decode_command_pool: Mutex::new(None),
			video_encode_command_pool: Mutex::new(None),
			worker_command_pools: command::WorkerCommandPoolBank::new(),
			timeline,
			descriptors,
			storage_pool: Mutex::new(StoragePool::default()),
			pipelines: Vec::with_capacity(KernelId::ALL.len()),
			pipeline_creation: Mutex::new(PipelineCreation {
				cache: pipeline_cache,
			}),
			jit: Mutex::new(specialization::JitFusion::new()),
			extensions: Mutex::new(std::collections::HashMap::new()),
			fusion_census: crate::runtime::dna::fusion::census::FusionCensus::new(),
			tape_bound_elements: crate::runtime::dna::fusion::tape_bound_seed(&physical.device_info()),
			single_head_sdpa_route: crate::runtime::dna::fusion::single_head_sdpa_seed(
				&physical.device_info(),
			),
			submission_budget_ns: crate::runtime::graph::executable::submission_budget_seed(
				&physical.device_info(),
			),
			compute_queue,
			graphics_queue,
			transfer_queue,
			video_decode_queue,
			video_encode_queue,
			timestamp_period_ns,
			compute_timestamp_valid_bits,
		};
		// From this point, Rust unwinds every created child through one owner,
		// including the UI layout if later compute-pipeline creation fails.
		for (kernel, requirements) in KernelId::ALL.into_iter().zip(shader_requirements) {
			let artifact = kernel.artifact();
			if artifact.is_stub() {
				logical.pipelines.push(None);
				continue;
			}
			if !configuration
				.missing_shader_requirements(
					physical.limits.subgroup_supported_stages,
					physical.limits.subgroup_supported_operations,
					requirements,
				)
				.is_empty()
			{
				logical.pipelines.push(None);
				continue;
			}
			// Pipeline creation is illegal above the queried shared-memory budget,
			// independently of Core/Compatibility or hardware/software identity.
			if artifact.workgroup_memory_size()? > physical.limits.max_compute_shared_memory_size {
				logical.pipelines.push(None);
				continue;
			}
			if physical.profile == ExecutionProfile::Compatibility
				&& logical
					.descriptors
					.bounded_layout(kernel.bounded_buffer_count())
					.is_none()
			{
				logical.pipelines.push(None);
				continue;
			}
			match pipeline::validate_artifact_limits(
				artifact.workgroup_size,
				artifact.push_constant_size()?,
				physical.limits,
			) {
				Ok(()) => {}
				Err(error) if error.kind() == crate::ErrorKind::MissingCapability => {
					logical.pipelines.push(None);
					continue;
				}
				Err(error) => return Err(error),
			}
			// Admission is metadata-only. Compile exactly the requested artifact
			// through require_kernel before recording its first dispatch. Optional
			// domains must not enter a driver compiler during Runtime construction.
			logical.pipelines.push(Some(OnceLock::new()));
		}

		Ok(logical)
	}

	/// Serialize the shared pipeline cache for the persistence coordinator.
	///
	/// Best-effort: a missing cache, poisoned lock or rejected query yields
	/// `None`, which the coordinator treats as "keep prior state".
	pub(super) fn pipeline_cache_data(&self) -> Option<Vec<u8>> {
		self
			.pipeline_creation
			.lock()
			.ok()?
			.cache
			.as_ref()?
			.data()
			.ok()
	}
}

impl Drop for DeviceLogical {
	fn drop(&mut self) {
		let storage_pool = match self.storage_pool.get_mut() {
			Ok(pool) => pool,
			Err(poisoned) => poisoned.into_inner(),
		};
		for mut buffer in storage_pool.free.drain(..) {
			// SAFETY: final device ownership proves no live buffer can reference these
			// pooled allocations, which were created by this allocator.
			unsafe {
				let _ = self
					.allocator
					.with_allocator(|allocator| allocator.free(&mut buffer.allocation));
				let _ = self.handle.destroy_buffer(buffer.handle, None);
			}
		}
		// Command retirement has released every external pipeline/query owner.
		// Drop the jit table before descriptors and the native-device ownership
		// check: its pipelines and unread query pools retain native-device Arcs.
		let jit = self
			.jit
			.get_mut()
			.unwrap_or_else(|poisoned| poisoned.into_inner());
		drop(std::mem::replace(jit, specialization::JitFusion::new()));
		for slot in self.pipelines.iter_mut().flatten() {
			// Release each pipeline's logical-device Arc before into_inner below.
			if let Some(mut pipeline) = slot.take() {
				pipeline.destroy(&self.handle);
			}
		}
		// The merged driver blob was already handed to the Runtime persistence
		// coordinator while the device was live; here the cache handle is just
		// destroyed before the device.
		let creation = match self.pipeline_creation.get_mut() {
			Ok(creation) => creation,
			Err(poisoned) => poisoned.into_inner(),
		};
		creation.cache.take();
		self.descriptors.destroy(&self.handle);
		// SAFETY: this executor is unpublished during construction or owned by
		// the final Device, so no buffer owner remains. The allocator was initialized
		// exactly once and is dropped exactly once before its device.
		unsafe {
			let _ = self.allocator.with_allocator(|allocator| allocator.close());
			ManuallyDrop::drop(&mut self.allocator);
		}
		self.timeline.destroy(&self.handle);
		let command_pool = match self.command_pool.get_mut() {
			Ok(command_pool) => command_pool,
			Err(poisoned) => poisoned.into_inner(),
		};
		command_pool.destroy(&self.handle);
		let video_decode_pool = match self.video_decode_command_pool.get_mut() {
			Ok(pool) => pool,
			Err(poisoned) => poisoned.into_inner(),
		};
		if let Some(pool) = video_decode_pool.as_mut() {
			pool.destroy(&self.handle);
		}
		let video_encode_pool = match self.video_encode_command_pool.get_mut() {
			Ok(pool) => pool,
			Err(poisoned) => poisoned.into_inner(),
		};
		if let Some(pool) = video_encode_pool.as_mut() {
			pool.destroy(&self.handle);
		}
		let graphics_pool = match self.graphics_command_pool.get_mut() {
			Ok(pool) => pool,
			Err(poisoned) => poisoned.into_inner(),
		};
		if let Some(pool) = graphics_pool.as_mut() {
			pool.destroy(&self.handle);
		}
		let transfer_pool = match self.transfer_command_pool.get_mut() {
			Ok(pool) => pool,
			Err(poisoned) => poisoned.into_inner(),
		};
		if let Some(pool) = transfer_pool.as_mut() {
			pool.destroy(&self.handle);
		}
		self.worker_command_pools.destroy(&self.handle);
		// SAFETY: the allocator, timeline, and command pools have been destroyed, and no
		// other logical-device children remain at this checkpoint.
		// SAFETY: all children are destroyed; the allocator's clone was released by
		// close, so this Arc is the sole device owner. No callbacks were installed.
		if let Some(device) =
			std::sync::Arc::into_inner(unsafe { ManuallyDrop::take(&mut self.handle) })
		{
			unsafe {
				device.destroy(None);
			}
		}
	}
}

#[cfg(test)]
#[path = "../../../../../test/rs/lib/runtime/device_logical_unit.rs"]
mod tests;

#[cfg(feature = "full")]
#[cfg(test)]
#[path = "../../../../../test/rs/lib/runtime/jit_device_unit.rs"]
mod jit_lab;
