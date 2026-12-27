//! Render-domain graphics pipelines and their descriptor layouts.
//!
//! Every render pass is a small [`GraphicsPipelineDesc`] returned by the
//! `*_pipeline_desc` functions below; [`crate::runtime::GraphicsPipeline`]
//! owns create-info assembly, shader-module lifetime, and failure cleanup.
//! Descriptor set layouts and per-frame arenas live beside the passes that
//! consume them.

use crate::{Error, Result};

use super::{
	GraphicsBlend, GraphicsDepth, GraphicsLayoutSource, GraphicsPipelineDesc, GraphicsPush,
	GraphicsVertexInput,
};

// Push-constant layout for the vertex-color lit graphics pipeline.
// Donor: oacpp/source/cpp/lib/oa/render/renderer3d.cpp `RenderPushConstants`.
// 64-byte row-major Mat4 + 16-byte Vec4 = 80 bytes total.
pub(crate) const GRAPHICS_PUSH_CONSTANT_SIZE: u32 = 80;

// Push size for flat-color: 64 (MVP) + 16 (material_color) + 16 (opacity+pad) = 96 bytes.
pub(crate) const FLAT_COLOR_PUSH_SIZE: u32 = 96;
// Push size for unlit: 64 (MVP) + 16 (tint) + 16 (uv_scale+uv_offset) = 96 bytes.
pub(crate) const UNLIT_PUSH_SIZE: u32 = 96;
// Push size for surface: 64 (MVP) + 64 (model matrix) = 128 bytes.
pub(crate) const SURFACE_PUSH_SIZE: u32 = 128;
/// Canvas-grid push size (100 bytes): grid parameters, fragment stage only.
pub(crate) const CANVAS_GRID_PUSH_SIZE: u32 = 100;
// Push size for scene-grid: 64 (MVP) + 16 (spacing/major/fade) + 16 (origin) +
// 16 (packed colors) = 112 bytes, vertex+fragment stages.
pub(crate) const SCENE_GRID_PUSH_SIZE: u32 = 112;
// Scene post settings and inverse-projection coefficients, fragment stage only.
pub(crate) const SCENE_POST_PUSH_SIZE: u32 = 128;
// Instanced 3D overlay push constants: view_proj (64) + key_dir_pad (16) + fill_dir_pad (16) = 96 bytes.
pub(crate) const SCENE_OVERLAY_PUSH_SIZE: u32 = 96;

/// Embedded SPIR-V for the vertex-color lit vertex shader.
static RENDER_VERT_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_vertex_color_lit_vert.spv"
));
/// Embedded SPIR-V for the vertex-color lit fragment shader.
static RENDER_FRAG_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_vertex_color_lit_frag.spv"
));

/// Embedded SPIR-V for the flat-color vertex shader.
static FLAT_COLOR_VERT_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_flat_color_vert.spv"
));
/// Embedded SPIR-V for the flat-color fragment shader.
static FLAT_COLOR_FRAG_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_flat_color_frag.spv"
));

/// Embedded SPIR-V for the unlit vertex shader.
static UNLIT_VERT_SPV: &[u8] =
	include_bytes!(concat!(env!("OA_SHADER_DIR"), "/render_unlit_vert.spv"));
/// Embedded SPIR-V for the unlit fragment shader.
static UNLIT_FRAG_SPV: &[u8] =
	include_bytes!(concat!(env!("OA_SHADER_DIR"), "/render_unlit_frag.spv"));

/// Embedded SPIR-V for the surface vertex shader.
static SURFACE_VERT_SPV: &[u8] =
	include_bytes!(concat!(env!("OA_SHADER_DIR"), "/render_surface_vert.spv"));
/// Embedded SPIR-V for the surface fragment shader.
static SURFACE_FRAG_SPV: &[u8] =
	include_bytes!(concat!(env!("OA_SHADER_DIR"), "/render_surface_frag.spv"));
/// Embedded SPIR-V for the MRT surface + SSR G-buffer fragment shader.
static SURFACE_MRT_FRAG_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_surface_mrt_frag.spv"
));

/// Embedded SPIR-V for the scene-grid vertex shader.
static SCENE_GRID_VERT_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_grid_vert.spv"
));
/// Embedded SPIR-V for the scene-grid fragment shader.
static SCENE_GRID_FRAG_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_grid_frag.spv"
));

/// Embedded SPIR-V for the scene-post vertex shader.
static SCENE_POST_VERT_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_post_vert.spv"
));
/// Embedded SPIR-V for the scene-post fragment shader.
static SCENE_POST_FRAG_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_post_frag.spv"
));
/// Flattened self-contained Slang source for OA DNA background JIT
/// specialization of `scene_post.frag.slang`.
pub(crate) const SCENE_POST_JIT_SOURCE: &str = include_str!(concat!(
	env!("OA_SHADER_DIR"),
	"/scene_post_jit_source.slang"
));

/// Flattened self-contained Slang source for OA DNA background JIT
/// specialization of `surface.frag.slang` — editor node-graph materials
/// splice emitted statements at [`SURFACE_GRAPH_MARKER`].
pub(crate) const SURFACE_JIT_SOURCE: &str =
	include_str!(concat!(env!("OA_SHADER_DIR"), "/surface_jit_source.slang"));
/// Splice marker inside the `OA_MATERIAL_GRAPH` block of the flattened
/// surface fragment source — replaced with emitted statements at emit time.
pub(crate) const SURFACE_GRAPH_MARKER: &str = "@@OA_MATERIAL_GRAPH@@";

/// Embedded SPIR-V for the UI canvas-grid vertex shader.
pub(super) static CANVAS_GRID_VERT_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_ui_canvas_grid_vert.spv"
));
/// Embedded SPIR-V for the UI canvas-grid fragment shader.
pub(super) static CANVAS_GRID_FRAG_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_ui_canvas_grid_frag.spv"
));

/// Embedded SPIR-V for the selection/hover mask fragment shader.
static SELECTION_MASK_FRAG_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_selection_mask_frag.spv"
));

/// Embedded SPIR-V for the GPU R32_UINT Node-ID pick fragment shader.
static SCENE_PICK_FRAG_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_pick_frag.spv"
));

/// Embedded SPIR-V for the instanced 3D viewport overlay vertex shader.
static SCENE_OVERLAY_VERT_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_overlay_vert.spv"
));

/// Embedded SPIR-V for the instanced 3D viewport overlay fragment shader.
static SCENE_OVERLAY_FRAG_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_overlay_frag.spv"
));

/// Embedded SPIR-V for the single-sample SSR G-buffer fragment shader.
static SCENE_GBUFFER_FRAG_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_gbuffer_frag.spv"
));

/// Embedded SPIR-V for the scene instance-propagation compute shader.
pub(crate) static SCENE_TRANSFORM_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_instances_comp.spv"
));

/// Embedded SPIR-V for the scene skeletal-skinning compute shader.
pub(crate) static SCENE_SKINNING_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_skinning_comp.spv"
));

/// Embedded SPIR-V for the 4-mip LDS conservative min/max Hi-Z downsample compute shader.
pub(crate) static SCENE_HIZ_SPV: &[u8] =
	include_bytes!(concat!(env!("OA_SHADER_DIR"), "/render_scene_hiz_comp.spv"));

/// Embedded SPIR-V for the 4-mip LDS single-pass HDR mip-chain downsample.
pub(crate) static SCENE_HDR_MIPS_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_hdr_mips_comp.spv"
));

/// Embedded SPIR-V for the Clustered 3D Froxel Light Grid injection shader.
pub(crate) static SCENE_LIGHT_GRID_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_light_grid_comp.spv"
));
pub(crate) const SCENE_LIGHT_GRID_WORKGROUP: [u32; 3] = [4, 4, 4];

/// Embedded SPIR-V for the unified half-res temporal SSAO/SSGI/SSR denoiser.
pub(crate) static SCENE_TEMPORAL_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_temporal_comp.spv"
));
pub(crate) const SCENE_TEMPORAL_WORKGROUP: [u32; 3] = [8, 8, 1];

/// Embedded SPIR-V for the full-resolution Halton-jittered TAA compute shader.
pub(crate) static SCENE_TAA_SPV: &[u8] =
	include_bytes!(concat!(env!("OA_SHADER_DIR"), "/render_scene_taa_comp.spv"));
pub(crate) const SCENE_TAA_WORKGROUP: [u32; 3] = [8, 8, 1];

/// Embedded SPIR-V for the single-dispatch compute HDR post resolve shader.
pub(crate) static SCENE_POST_COMP_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_post_comp.spv"
));
pub(crate) const SCENE_POST_COMP_WORKGROUP: [u32; 3] = [8, 8, 1];

/// Embedded SPIR-V for per-object rigid & GPU-skinned motion vectors (Wave 4D).
static SCENE_VELOCITY_VERT_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_velocity_vert.spv"
));
static SCENE_VELOCITY_FRAG_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_velocity_frag.spv"
));
pub(crate) const SCENE_VELOCITY_PUSH_SIZE: u32 = 128;
pub(crate) const MAX_CLUSTERED_LIGHTS: usize = 512;
pub(crate) const CLUSTERED_LIGHT_STRIDE: usize = 64;
pub(crate) const FROXEL_GRID_CELLS: usize = 16 * 9 * 24;
pub(crate) const CLUSTER_GRID_BYTES: usize = (1 + FROXEL_GRID_CELLS) * 8;
pub(crate) const CLUSTER_INDICES_BYTES: usize = 65_536 * 4;

/// Embedded SPIR-V for the GPU frustum + two-phase Hi-Z culling compute shader.
pub(crate) static SCENE_CULL_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_cull_comp.spv"
));

/// Embedded SPIR-V for the 256-bin GPU auto-exposure histogram compute shader.
pub(crate) static SCENE_EXPOSURE_HIST_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_exposure_hist_comp.spv"
));

/// Embedded SPIR-V for the 1-workgroup GPU exposure adaptation compute shader.
pub(crate) static SCENE_EXPOSURE_ADAPT_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_exposure_adapt_comp.spv"
));

/// Embedded SPIR-V for the environment dome-bake compute shader.
pub(crate) static ENV_BAKE_SPV: &[u8] =
	include_bytes!(concat!(env!("OA_SHADER_DIR"), "/render_env_bake_comp.spv"));

/// Embedded SPIR-V for the split-sum BRDF integration LUT bake kernel.
pub(crate) static SCENE_ENV_BRDF_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_env_brdf_comp.spv"
));

/// Embedded SPIR-V for the dome GGX-prefilter + SH9 convolution kernel.
pub(crate) static SCENE_ENV_CONVOLVE_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_env_convolve_comp.spv"
));

/// Embedded SPIR-V for the 1-thread sun-flare disk occlusion test.
pub(crate) static SCENE_SUN_OCC_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_sun_occ_comp.spv"
));

/// Embedded SPIR-V for the compute Karis bloom downsample/upsample pyramid.
pub(crate) static SCENE_BLOOM_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_bloom_comp.spv"
));

/// Embedded SPIR-V for half-resolution compute SSAO + SSGI.
pub(crate) static SCENE_SS_LIGHTING_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_ss_lighting_comp.spv"
));

/// Embedded SPIR-V for half-resolution separable bilateral SSAO/SSGI blur.
pub(crate) static SCENE_SS_BLUR_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_ss_blur_comp.spv"
));

/// Embedded SPIR-V for half-resolution Hi-Z SSR compute ray march.
pub(crate) static SCENE_SSR_SPV: &[u8] =
	include_bytes!(concat!(env!("OA_SHADER_DIR"), "/render_scene_ssr_comp.spv"));

/// Embedded SPIR-V for half-resolution tile-culled DoF compute passes.
pub(crate) static SCENE_DOF_SPV: &[u8] =
	include_bytes!(concat!(env!("OA_SHADER_DIR"), "/render_scene_dof_comp.spv"));

/// Embedded SPIR-V for GPU compute Tier 3 World-Space GI probe baking.
pub(crate) static SCENE_GI_PROBES_SPV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/render_scene_gi_probes_comp.spv"
));
pub(crate) const SCENE_GI_PROBES_WORKGROUP: [u32; 3] = [64, 1, 1];

/// Workgroup geometry for the dome-bake kernel
/// (`src/slang/graphics/scene/env_bake.comp.slang`): one invocation per lat-long
/// texel of the equirectangular dome image.
pub(crate) const ENV_BAKE_WORKGROUP: [u32; 3] = [8, 8, 1];

/// Workgroup geometry for the BRDF LUT bake kernel
/// (`scene_env_brdf.comp.slang`): one invocation per (NdotV, roughness) texel.
pub(crate) const ENV_BRDF_WORKGROUP: [u32; 3] = [8, 8, 1];

/// Workgroup geometry for the dome-convolve kernel
/// (`scene_env_convolve.comp.slang`): 64 lanes per group; the SH pass strides
/// source texels and the prefilter pass maps one row per workgroup.
pub(crate) const ENV_CONVOLVE_WORKGROUP: [u32; 3] = [64, 1, 1];

/// Number of independent SH partial lanes the convolve kernel reduces.
pub(crate) const ENV_SH_PARTIALS: u32 = 64 * 64;

/// Maximum mip levels a prefiltered dome may carry (12 covers 4096 px wide).
pub(crate) const MAX_ENV_MIPS: usize = 16;

/// Split-sum irradiance SH size in bytes: 9 float4 coefficients.
pub(crate) const ENV_SH_RESULT_SIZE: u64 = 9 * 16;

/// Number of descriptor sets rotated by [`EnvBakeDescriptors`] so consecutive
/// asynchronous environment bakes never wait on the GPU or mutate an in-flight
/// descriptor set.
const ENV_BAKE_RING_SLOTS: usize = 4;

/// Set 0 for the dome-bake kernel: binding 0 is the STORAGE_IMAGE view over
/// dome level zero. Rotates across a small descriptor ring so bakes submit
/// asynchronously without stalling the host thread.
pub(crate) struct EnvBakeDescriptors {
	device: std::sync::Arc<vk::Device>,
	pool: vk::DescriptorPool,
	pub(crate) layout: vk::DescriptorSetLayout,
	sets: [vk::DescriptorSet; ENV_BAKE_RING_SLOTS],
	in_flight: [Option<crate::runtime::Event>; ENV_BAKE_RING_SLOTS],
	cursor: usize,
}

impl EnvBakeDescriptors {
	pub(in crate::runtime) fn new(device: std::sync::Arc<vk::Device>) -> Result<Self> {
		let bindings = [vk::DescriptorSetLayoutBinding::new()
			.set_binding(0)
			.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
			.set_descriptor_count(1)
			.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT)];
		let layout_info = vk::DescriptorSetLayoutCreateInfo::new().set_bindings(&bindings);
		let layout =
			unsafe { device.create_descriptor_set_layout(&(layout_info).map_err(Error::from)?, None) }
				.map_err(|s| {
					Error::backend_failure("Vulkan", "env-bake descriptor-set-layout creation", s)
				})?;
		let ring_count = ENV_BAKE_RING_SLOTS as u32;
		let pool_sizes = [vk::DescriptorPoolSize::new()
			.set_type(vk::DescriptorType::STORAGE_IMAGE)
			.set_descriptor_count(ring_count)];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(ring_count)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(source) => {
					unsafe { device.destroy_descriptor_set_layout(layout, None) }?;
					return Err(Error::backend_failure(
						"Vulkan",
						"env-bake descriptor-pool creation",
						source,
					));
				}
			};
		let layouts = [layout; ENV_BAKE_RING_SLOTS];
		let alloc_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut sets = [vk::DescriptorSet::default(); ENV_BAKE_RING_SLOTS];
		if let Err(source) = unsafe { device.allocate_descriptor_sets(&alloc_info, &mut sets) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_descriptor_set_layout(layout, None)?;
			}
			return Err(Error::backend_failure(
				"Vulkan",
				"env-bake descriptor allocation",
				source,
			));
		}
		Ok(Self {
			device,
			pool,
			layout,
			sets,
			in_flight: std::array::from_fn(|_| None),
			cursor: 0,
		})
	}

	/// Acquire the next ring slot, rebind it to `level_zero_view` (GENERAL
	/// storage layout), and return `(slot_index, descriptor_set)` for the
	/// asynchronous bake dispatch. Only waits if all ring slots are still busy.
	pub(crate) fn write_target(
		&mut self,
		level_zero_view: vk::ImageView,
	) -> Result<(usize, vk::DescriptorSet)> {
		let slot = self.cursor;
		self.cursor = (self.cursor + 1) % ENV_BAKE_RING_SLOTS;
		if let Some(previous) = self.in_flight[slot].take()
			&& !previous.is_complete()?
		{
			previous.wait()?;
		}
		let set = self.sets[slot];
		let info = vk::DescriptorImageInfo::new()
			.set_image_view(level_zero_view)
			.set_image_layout(vk::ImageLayout::GENERAL);
		let write = vk::WriteDescriptorSet::new()
			.set_dst_set(set)
			.set_dst_binding(0)
			.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
			.set_image_info(std::slice::from_ref(&info));
		unsafe {
			self
				.device
				.update_descriptor_sets(&[write.map_err(Error::from)?], &[])
		}?;
		Ok((slot, set))
	}

	/// Record the submitted bake event for `slot` so future wraps never mutate
	/// the descriptor set while that bake is still executing.
	pub(crate) fn mark_in_flight(&mut self, slot: usize, event: crate::runtime::Event) {
		self.in_flight[slot] = Some(event);
	}
}

impl Drop for EnvBakeDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_descriptor_set_layout(self.layout, None);
		}
	}
}

/// Single-set arena for the split-sum BRDF LUT bake kernel
/// (`scene_env_brdf.comp.slang`): binding 0 is the STORAGE_IMAGE target.
/// The LUT is baked once per renderer, so no ring rotation is needed.
pub(crate) struct EnvLutDescriptors {
	device: std::sync::Arc<vk::Device>,
	pool: vk::DescriptorPool,
	pub(crate) layout: vk::DescriptorSetLayout,
	set: vk::DescriptorSet,
}

impl EnvLutDescriptors {
	pub(in crate::runtime) fn new(device: std::sync::Arc<vk::Device>) -> Result<Self> {
		let bindings = [vk::DescriptorSetLayoutBinding::new()
			.set_binding(0)
			.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
			.set_descriptor_count(1)
			.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT)];
		let layout_info = vk::DescriptorSetLayoutCreateInfo::new().set_bindings(&bindings);
		let layout =
			unsafe { device.create_descriptor_set_layout(&(layout_info).map_err(Error::from)?, None) }
				.map_err(|s| {
					Error::backend_failure("Vulkan", "env-lut descriptor-set-layout creation", s)
				})?;
		let pool_sizes = [vk::DescriptorPoolSize::new()
			.set_type(vk::DescriptorType::STORAGE_IMAGE)
			.set_descriptor_count(1)];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(1)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(source) => {
					unsafe { device.destroy_descriptor_set_layout(layout, None) }?;
					return Err(Error::backend_failure(
						"Vulkan",
						"env-lut descriptor-pool creation",
						source,
					));
				}
			};
		let layouts = [layout];
		let alloc_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut sets = [vk::DescriptorSet::default()];
		if let Err(source) = unsafe { device.allocate_descriptor_sets(&alloc_info, &mut sets) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_descriptor_set_layout(layout, None)?;
			}
			return Err(Error::backend_failure(
				"Vulkan",
				"env-lut descriptor allocation",
				source,
			));
		}
		Ok(Self {
			device,
			pool,
			layout,
			set: sets[0],
		})
	}

	/// Bind `storage_view` (GENERAL layout) as the LUT write target.
	pub(crate) fn write_target(&self, storage_view: vk::ImageView) -> Result<vk::DescriptorSet> {
		let info = vk::DescriptorImageInfo::new()
			.set_image_view(storage_view)
			.set_image_layout(vk::ImageLayout::GENERAL);
		let write = vk::WriteDescriptorSet::new()
			.set_dst_set(self.set)
			.set_dst_binding(0)
			.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
			.set_image_info(std::slice::from_ref(&info));
		unsafe {
			self
				.device
				.update_descriptor_sets(&[write.map_err(Error::from)?], &[])
		}?;
		Ok(self.set)
	}
}

impl Drop for EnvLutDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_descriptor_set_layout(self.layout, None);
		}
	}
}

/// Per-call ring slots so a dome convolve never rewrites descriptors that a
/// still in-flight earlier convolve may consume.
const ENV_CONVOLVE_RING_SLOTS: usize = 4;

/// Per-call, per-mip descriptor sets for `scene_env_convolve.comp.slang`:
/// binding 0 is the source dome combined sampler, binding 1 the dst-mip
/// storage image, binding 2 the SH partial/result storage buffer. Each call
/// uses `MAX_ENV_MIPS` consecutive sets; the SH dispatches reuse the mip-0
/// set (their storage-image binding goes unused).
pub(crate) struct DomeConvolveDescriptors {
	device: std::sync::Arc<vk::Device>,
	pool: vk::DescriptorPool,
	pub(crate) layout: vk::DescriptorSetLayout,
	sets: Vec<vk::DescriptorSet>,
	sampler: vk::Sampler,
	in_flight: [Option<crate::runtime::Event>; ENV_CONVOLVE_RING_SLOTS],
	cursor: usize,
}

impl DomeConvolveDescriptors {
	pub(in crate::runtime) fn new(device: std::sync::Arc<vk::Device>) -> Result<Self> {
		let bindings = [
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(0)
				.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(2)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
		];
		let layout_info = vk::DescriptorSetLayoutCreateInfo::new().set_bindings(&bindings);
		let layout =
			unsafe { device.create_descriptor_set_layout(&(layout_info).map_err(Error::from)?, None) }
				.map_err(|s| {
					Error::backend_failure("Vulkan", "dome-convolve descriptor-set-layout creation", s)
				})?;
		let sampler_info = vk::SamplerCreateInfo::new()
			.set_mag_filter(vk::Filter::LINEAR)
			.set_min_filter(vk::Filter::LINEAR)
			.set_mipmap_mode(vk::SamplerMipmapMode::LINEAR)
			.set_address_mode_u(vk::SamplerAddressMode::REPEAT)
			.set_address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_max_lod(0.0);
		let sampler = match unsafe { device.create_sampler(&sampler_info, None) } {
			Ok(s) => s,
			Err(source) => {
				unsafe { device.destroy_descriptor_set_layout(layout, None) }?;
				return Err(Error::backend_failure(
					"Vulkan",
					"dome-convolve sampler creation",
					source,
				));
			}
		};
		let total_sets = (ENV_CONVOLVE_RING_SLOTS * MAX_ENV_MIPS) as u32;
		let pool_sizes = [
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_descriptor_count(total_sets),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_descriptor_count(total_sets),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(total_sets),
		];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(total_sets)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(source) => {
					unsafe {
						device.destroy_sampler(sampler, None)?;
						device.destroy_descriptor_set_layout(layout, None)?;
					}
					return Err(Error::backend_failure(
						"Vulkan",
						"dome-convolve descriptor-pool creation",
						source,
					));
				}
			};
		let layouts = vec![layout; total_sets as usize];
		let alloc_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut sets = vec![vk::DescriptorSet::default(); total_sets as usize];
		if let Err(source) = unsafe { device.allocate_descriptor_sets(&alloc_info, &mut sets) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_sampler(sampler, None)?;
				device.destroy_descriptor_set_layout(layout, None)?;
			}
			return Err(Error::backend_failure(
				"Vulkan",
				"dome-convolve descriptor allocation",
				source,
			));
		}
		Ok(Self {
			device,
			pool,
			layout,
			sets,
			sampler,
			in_flight: std::array::from_fn(|_| None),
			cursor: 0,
		})
	}

	/// Acquire the next ring slot, waiting for its previous convolve if still
	/// in flight, and return the slot index for [`Self::write_mip`] calls.
	pub(crate) fn acquire_slot(&mut self) -> Result<usize> {
		let slot = self.cursor;
		self.cursor = (self.cursor + 1) % ENV_CONVOLVE_RING_SLOTS;
		if let Some(previous) = self.in_flight[slot].take()
			&& !previous.is_complete()?
		{
			previous.wait()?;
		}
		Ok(slot)
	}

	/// Record the submitted convolve event for `slot` so the ring never
	/// mutates descriptor sets while the dispatch is still executing.
	pub(crate) fn mark_in_flight(&mut self, slot: usize, event: crate::runtime::Event) {
		self.in_flight[slot] = Some(event);
	}

	/// Write one set inside `slot`: the dome sample source, the `mip` storage
	/// write target, and the SH work buffer. Returns the bound set.
	pub(crate) fn write_mip(
		&self,
		slot: usize,
		mip: usize,
		dome_view: vk::ImageView,
		dst_view: vk::ImageView,
		sh_buffer: vk::Buffer,
	) -> Result<vk::DescriptorSet> {
		let index = slot * MAX_ENV_MIPS + mip;
		let set = *self
			.sets
			.get(index)
			.ok_or_else(|| Error::internal("dome-convolve descriptor index out of range"))?;
		let dome_info = vk::DescriptorImageInfo::new()
			.set_sampler(self.sampler)
			.set_image_view(dome_view)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let dst_info = vk::DescriptorImageInfo::new()
			.set_image_view(dst_view)
			.set_image_layout(vk::ImageLayout::GENERAL);
		let sh_info = vk::DescriptorBufferInfo::new()
			.set_buffer(sh_buffer)
			.set_range(vk::WHOLE_SIZE);
		let writes = [
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_image_info(std::slice::from_ref(&dome_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&dst_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(2)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&sh_info))
				.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(set)
	}
}

impl Drop for DomeConvolveDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_sampler(self.sampler, None);
			let _ = self.device.destroy_descriptor_set_layout(self.layout, None);
		}
	}
}

/// R8G8B8A8_UNORM color attachment format used by all render targets.
pub(in crate::runtime) const RENDER_COLOR_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
/// R16G16B16A16_SFLOAT linear intermediate: every scene-frame pipeline renders
/// into it and the scene-post resolve encodes the display image from it.
pub(in crate::runtime) const RENDER_HDR_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
/// D32_SFLOAT depth attachment format used by all render targets.
pub(in crate::runtime) const RENDER_DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
/// R8G8_UNORM two-channel selection/hover mask format (`R` = selection, `G` = hover).
pub(in crate::runtime) const RENDER_SELECTION_FORMAT: vk::Format = vk::Format::R8G8_UNORM;
pub(in crate::runtime) const RENDER_PICK_FORMAT: vk::Format = vk::Format::R32_UINT;

/// Vertex-color lit 3D renderer pipeline: 80-byte vertex push block
/// (row-major Mat4 view-projection + Vec4 light/ambient), no descriptor
/// sets, depth write+test, opaque.
pub(crate) fn lit_pipeline_desc() -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "vertex-color lit",
		vertex_spv: RENDER_VERT_SPV,
		fragment_spv: RENDER_FRAG_SPV,
		layout: GraphicsLayoutSource::Owned {
			set_layouts: Vec::new(),
			push: GraphicsPush {
				size: GRAPHICS_PUSH_CONSTANT_SIZE,
				stages: vk::ShaderStageFlagBits::VERTEX_BIT,
			},
		},
		vertex: GraphicsVertexInput::MeshVertexLit,
		topology: vk::PrimitiveTopology::TRIANGLE_LIST,
		cull_mode: vk::CullModeFlagBits::NONE,
		depth: GraphicsDepth::WriteAndTest,
		blend: GraphicsBlend::Opaque,
		color_format: RENDER_COLOR_FORMAT,
		secondary_color_format: vk::Format::UNDEFINED,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: RENDER_DEPTH_FORMAT,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}

/// Flat-color material pipeline (Tier 1 — UI and debug): 96-byte push block
/// (MVP + material_color + opacity + pad), no descriptor sets, no depth,
/// premultiplied alpha.
pub(crate) fn flat_color_pipeline_desc() -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "flat-color",
		vertex_spv: FLAT_COLOR_VERT_SPV,
		fragment_spv: FLAT_COLOR_FRAG_SPV,
		layout: GraphicsLayoutSource::Owned {
			set_layouts: Vec::new(),
			push: GraphicsPush {
				size: FLAT_COLOR_PUSH_SIZE,
				stages: vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
			},
		},
		vertex: GraphicsVertexInput::MeshVertex,
		topology: vk::PrimitiveTopology::TRIANGLE_LIST,
		cull_mode: vk::CullModeFlagBits::NONE,
		depth: GraphicsDepth::Disabled,
		blend: GraphicsBlend::PremultipliedAlpha,
		color_format: RENDER_COLOR_FORMAT,
		secondary_color_format: vk::Format::UNDEFINED,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: RENDER_DEPTH_FORMAT,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}

/// Unlit textured material pipeline (Tier 2 — image/video): 96-byte push
/// block (MVP + tint + uv_scale + uv_offset), descriptor set 0 base-color
/// sampler, no depth, premultiplied alpha.
pub(crate) fn unlit_pipeline_desc(sampler_layout: vk::DescriptorSetLayout) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "unlit",
		vertex_spv: UNLIT_VERT_SPV,
		fragment_spv: UNLIT_FRAG_SPV,
		layout: GraphicsLayoutSource::Owned {
			set_layouts: vec![sampler_layout],
			push: GraphicsPush {
				size: UNLIT_PUSH_SIZE,
				stages: vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
			},
		},
		vertex: GraphicsVertexInput::MeshVertex,
		topology: vk::PrimitiveTopology::TRIANGLE_LIST,
		cull_mode: vk::CullModeFlagBits::NONE,
		depth: GraphicsDepth::Disabled,
		blend: GraphicsBlend::PremultipliedAlpha,
		color_format: RENDER_COLOR_FORMAT,
		secondary_color_format: vk::Format::UNDEFINED,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: RENDER_DEPTH_FORMAT,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}

/// Canvas-grid pipeline (raster compositor): vertexless fullscreen triangle,
/// 100-byte fragment push block carries all grid parameters, premultiplied
/// source-over blend.
pub(crate) fn canvas_grid_pipeline_desc() -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "canvas-grid",
		vertex_spv: CANVAS_GRID_VERT_SPV,
		fragment_spv: CANVAS_GRID_FRAG_SPV,
		layout: GraphicsLayoutSource::Owned {
			set_layouts: Vec::new(),
			push: GraphicsPush {
				size: CANVAS_GRID_PUSH_SIZE,
				stages: vk::ShaderStageFlagBits::FRAGMENT_BIT,
			},
		},
		vertex: GraphicsVertexInput::Vertexless,
		topology: vk::PrimitiveTopology::TRIANGLE_LIST,
		cull_mode: vk::CullModeFlagBits::NONE,
		depth: GraphicsDepth::Disabled,
		blend: GraphicsBlend::PremultipliedAlpha,
		color_format: RENDER_COLOR_FORMAT,
		secondary_color_format: vk::Format::UNDEFINED,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: RENDER_DEPTH_FORMAT,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}

/// Vertexless ground quad with a 112-byte vertex and fragment push block,
/// depth test and writes, and premultiplied alpha blending. It draws into
/// the resolved UNORM display target in a third pass so the ScenePost FX
/// chain never touches grid lines. Uncovered fragments discard before
/// writing depth.
pub(crate) fn scene_grid_pipeline_desc() -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "scene-grid",
		vertex_spv: SCENE_GRID_VERT_SPV,
		fragment_spv: SCENE_GRID_FRAG_SPV,
		layout: GraphicsLayoutSource::Owned {
			set_layouts: Vec::new(),
			push: GraphicsPush {
				size: SCENE_GRID_PUSH_SIZE,
				stages: vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
			},
		},
		vertex: GraphicsVertexInput::Vertexless,
		topology: vk::PrimitiveTopology::TRIANGLE_LIST,
		cull_mode: vk::CullModeFlagBits::NONE,
		depth: GraphicsDepth::WriteAndTestGreater,
		blend: GraphicsBlend::PremultipliedAlpha,
		color_format: RENDER_COLOR_FORMAT,
		secondary_color_format: vk::Format::UNDEFINED,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: RENDER_DEPTH_FORMAT,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}

/// Scene-post resolve pipeline: vertexless fullscreen triangle sampling the
/// linear HDR and depth attachments into the UNORM display target.
/// The fullscreen resolve has no depth attachment of its own.
pub(crate) fn scene_post_pipeline_desc(
	sampler_layout: vk::DescriptorSetLayout,
	scene_layout: vk::DescriptorSetLayout,
) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "scene-post",
		vertex_spv: SCENE_POST_VERT_SPV,
		fragment_spv: SCENE_POST_FRAG_SPV,
		layout: GraphicsLayoutSource::Owned {
			set_layouts: vec![sampler_layout, scene_layout],
			push: GraphicsPush {
				size: SCENE_POST_PUSH_SIZE,
				stages: vk::ShaderStageFlagBits::FRAGMENT_BIT,
			},
		},
		vertex: GraphicsVertexInput::Vertexless,
		topology: vk::PrimitiveTopology::TRIANGLE_LIST,
		cull_mode: vk::CullModeFlagBits::NONE,
		depth: GraphicsDepth::Disabled,
		blend: GraphicsBlend::Opaque,
		color_format: RENDER_COLOR_FORMAT,
		secondary_color_format: vk::Format::UNDEFINED,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: RENDER_DEPTH_FORMAT,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}

/// Surface PBR opaque pipeline (Tier 3): 128-byte vertex+fragment push block
/// (MVP + model + material_index), set 0 bindless scene/material descriptor set,
/// depth test/write, opaque. Writes linear radiance into the HDR intermediate;
/// the scene-post resolve owns the display encode.
pub(crate) fn surface_pipeline_desc(scene_layout: vk::DescriptorSetLayout) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "surface",
		vertex_spv: SURFACE_VERT_SPV,
		fragment_spv: SURFACE_FRAG_SPV,
		layout: GraphicsLayoutSource::Owned {
			set_layouts: vec![scene_layout],
			push: GraphicsPush {
				size: SURFACE_PUSH_SIZE,
				stages: vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
			},
		},
		vertex: GraphicsVertexInput::SurfaceVertex,
		topology: vk::PrimitiveTopology::TRIANGLE_LIST,
		cull_mode: vk::CullModeFlagBits::NONE,
		depth: GraphicsDepth::WriteAndTestGeq,
		blend: GraphicsBlend::Opaque,
		color_format: RENDER_HDR_FORMAT,
		secondary_color_format: vk::Format::UNDEFINED,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: RENDER_DEPTH_FORMAT,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}

/// Surface PBR opaque pipeline with hardware back-face culling for
/// single-sided materials — borrows the double-sided opaque pipeline's layout.
pub(crate) fn surface_cull_pipeline_desc(layout: vk::PipelineLayout) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "surface-cull",
		cull_mode: vk::CullModeFlagBits::BACK_BIT,
		depth: GraphicsDepth::WriteAndTestGeq,
		blend: GraphicsBlend::Opaque,
		..surface_blend_pipeline_desc(layout)
	}
}

/// Surface PBR opaque MRT pipeline writing HDR color (`Target0`), world
/// normal + roughness (`Target1`), and F0 + SSR mask (`Target2`) in one pass.
pub(crate) fn surface_mrt_pipeline_desc(
	layout: vk::PipelineLayout,
	cull_back: bool,
) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: if cull_back {
			"surface-mrt-cull"
		} else {
			"surface-mrt"
		},
		fragment_spv: SURFACE_MRT_FRAG_SPV,
		cull_mode: if cull_back {
			vk::CullModeFlagBits::BACK_BIT
		} else {
			vk::CullModeFlagBits::NONE
		},
		depth: GraphicsDepth::WriteAndTestGeq,
		blend: GraphicsBlend::Opaque,
		color_format: RENDER_HDR_FORMAT,
		secondary_color_format: RENDER_HDR_FORMAT,
		tertiary_color_format: RENDER_HDR_FORMAT,
		..surface_blend_pipeline_desc(layout)
	}
}

/// Depth-only cutout pass using the Surface vertex and material layout.
pub(crate) fn scene_shadow_pipeline_desc(layout: vk::PipelineLayout) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "scene-shadow",
		fragment_spv: include_bytes!(concat!(
			env!("OA_SHADER_DIR"),
			"/render_scene_shadow_frag.spv"
		)),
		color_format: vk::Format::UNDEFINED,
		depth: GraphicsDepth::WriteAndTest,
		blend: GraphicsBlend::Opaque,
		..surface_blend_pipeline_desc(layout)
	}
}

/// Vertex-only depth pass for non-alpha-tested opaque shadow casters —
/// skips the fragment stage and material descriptor binds completely.
pub(crate) fn scene_shadow_opaque_pipeline_desc(
	layout: vk::PipelineLayout,
) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "scene-shadow-opaque",
		fragment_spv: &[],
		color_format: vk::Format::UNDEFINED,
		depth: GraphicsDepth::WriteAndTest,
		blend: GraphicsBlend::Opaque,
		..surface_blend_pipeline_desc(layout)
	}
}

/// Reverse-Z depth-only cutout pass for translucent DoF depth prepass.
pub(crate) fn scene_dof_depth_pipeline_desc(layout: vk::PipelineLayout) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "scene-dof-depth",
		depth: GraphicsDepth::WriteAndTestGreater,
		..scene_shadow_pipeline_desc(layout)
	}
}

/// Vertex-only depth prepass (Z-prepass) for dense opaque non-masked geometry.
/// Populates the scene depth buffer at full raster rate with zero fragment
/// shader invocations so the subsequent PBR pass achieves exact Early-Z rejection.
pub(crate) fn scene_z_prepass_pipeline_desc(
	layout: vk::PipelineLayout,
	cull_back: bool,
	samples: vk::SampleCountFlags,
) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: if cull_back {
			"scene-z-prepass-cull"
		} else {
			"scene-z-prepass"
		},
		fragment_spv: &[],
		cull_mode: if cull_back {
			vk::CullModeFlagBits::BACK_BIT
		} else {
			vk::CullModeFlagBits::NONE
		},
		color_format: vk::Format::UNDEFINED,
		depth: GraphicsDepth::WriteAndTestGreater,
		blend: GraphicsBlend::Opaque,
		samples,
		..surface_blend_pipeline_desc(layout)
	}
}

/// Surface transparent pipeline: identical shaders and descriptor layout as
/// [`surface_pipeline_desc`] — borrows the opaque pipeline's layout — but
/// tests depth without writing it and blends premultiplied alpha for the
/// back-to-front transparent pass.
pub(crate) fn surface_blend_pipeline_desc(layout: vk::PipelineLayout) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "surface-blend",
		vertex_spv: SURFACE_VERT_SPV,
		fragment_spv: SURFACE_FRAG_SPV,
		layout: GraphicsLayoutSource::External(layout),
		vertex: GraphicsVertexInput::SurfaceVertex,
		topology: vk::PrimitiveTopology::TRIANGLE_LIST,
		cull_mode: vk::CullModeFlagBits::NONE,
		depth: GraphicsDepth::TestGreaterOnly,
		blend: GraphicsBlend::PremultipliedAlpha,
		color_format: RENDER_HDR_FORMAT,
		secondary_color_format: vk::Format::UNDEFINED,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: RENDER_DEPTH_FORMAT,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}
/// Surface shader variant with portable indexed line assembly.
pub(crate) fn surface_wire_pipeline_desc(layout: vk::PipelineLayout) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "surface-wire",
		vertex_spv: SURFACE_VERT_SPV,
		fragment_spv: SURFACE_FRAG_SPV,
		layout: GraphicsLayoutSource::External(layout),
		vertex: GraphicsVertexInput::SurfaceVertex,
		topology: vk::PrimitiveTopology::LINE_LIST,
		cull_mode: vk::CullModeFlagBits::NONE,
		depth: GraphicsDepth::WriteAndTestGreater,
		blend: GraphicsBlend::Opaque,
		color_format: RENDER_HDR_FORMAT,
		secondary_color_format: vk::Format::UNDEFINED,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: RENDER_DEPTH_FORMAT,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}

/// Selection & hover silhouette mask pipeline (triangles or wireframe lines),
/// writing `R8G8_UNORM` with `MAX` blending and no depth test.
pub(crate) fn selection_mask_pipeline_desc(
	layout: vk::PipelineLayout,
	wireframe: bool,
) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: if wireframe {
			"selection-mask-wire"
		} else {
			"selection-mask"
		},
		vertex_spv: SURFACE_VERT_SPV,
		fragment_spv: SELECTION_MASK_FRAG_SPV,
		layout: GraphicsLayoutSource::External(layout),
		vertex: GraphicsVertexInput::SurfaceVertex,
		topology: if wireframe {
			vk::PrimitiveTopology::LINE_LIST
		} else {
			vk::PrimitiveTopology::TRIANGLE_LIST
		},
		cull_mode: vk::CullModeFlagBits::NONE,
		depth: GraphicsDepth::Disabled,
		blend: GraphicsBlend::Max,
		color_format: RENDER_SELECTION_FORMAT,
		secondary_color_format: vk::Format::UNDEFINED,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: vk::Format::UNDEFINED,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}

/// Single-sample G-buffer pipeline for SSR, writing shaded world normal +
/// roughness (`SV_Target0`) and Fresnel `F0` + reflectivity mask (`SV_Target1`)
/// into `R16G16B16A16_SFLOAT` attachments with standard depth test/write.
pub(crate) fn scene_gbuffer_pipeline_desc(layout: vk::PipelineLayout) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "scene-gbuffer",
		vertex_spv: SURFACE_VERT_SPV,
		fragment_spv: SCENE_GBUFFER_FRAG_SPV,
		layout: GraphicsLayoutSource::External(layout),
		vertex: GraphicsVertexInput::SurfaceVertex,
		topology: vk::PrimitiveTopology::TRIANGLE_LIST,
		cull_mode: vk::CullModeFlagBits::NONE,
		depth: GraphicsDepth::WriteAndTestGreater,
		blend: GraphicsBlend::Opaque,
		color_format: RENDER_HDR_FORMAT,
		secondary_color_format: RENDER_HDR_FORMAT,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: RENDER_DEPTH_FORMAT,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}

/// GPU `R32_UINT` Node-ID pick pipeline (triangles or wireframe lines) with
/// hardware `D32_SFLOAT` depth testing and integer output (no blending).
pub(crate) fn scene_pick_pipeline_desc(
	layout: vk::PipelineLayout,
	wireframe: bool,
) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: if wireframe {
			"scene-pick-wire"
		} else {
			"scene-pick"
		},
		vertex_spv: SURFACE_VERT_SPV,
		fragment_spv: SCENE_PICK_FRAG_SPV,
		layout: GraphicsLayoutSource::External(layout),
		vertex: GraphicsVertexInput::SurfaceVertex,
		topology: if wireframe {
			vk::PrimitiveTopology::LINE_LIST
		} else {
			vk::PrimitiveTopology::TRIANGLE_LIST
		},
		cull_mode: vk::CullModeFlagBits::NONE,
		depth: GraphicsDepth::WriteAndTestGreater,
		blend: GraphicsBlend::Opaque,
		color_format: RENDER_PICK_FORMAT,
		secondary_color_format: vk::Format::UNDEFINED,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: RENDER_DEPTH_FORMAT,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}

/// Instanced 3D viewport overlay pipeline (joint spheres, tapered bone pyramids,
/// or unlit LRA line triads) rendered with hardware depth testing and
/// premultiplied alpha blending into the resolved display color target.
pub(crate) fn scene_overlay_pipeline_desc(line_list: bool) -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: if line_list {
			"scene-overlay-lines"
		} else {
			"scene-overlay-mesh"
		},
		vertex_spv: SCENE_OVERLAY_VERT_SPV,
		fragment_spv: SCENE_OVERLAY_FRAG_SPV,
		layout: GraphicsLayoutSource::Owned {
			set_layouts: Vec::new(),
			push: GraphicsPush {
				size: SCENE_OVERLAY_PUSH_SIZE,
				stages: vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
			},
		},
		vertex: GraphicsVertexInput::OverlayInstanced,
		topology: if line_list {
			vk::PrimitiveTopology::LINE_LIST
		} else {
			vk::PrimitiveTopology::TRIANGLE_LIST
		},
		cull_mode: if line_list {
			vk::CullModeFlagBits::NONE
		} else {
			vk::CullModeFlagBits::BACK_BIT
		},
		depth: GraphicsDepth::WriteAndTestGreater,
		blend: GraphicsBlend::PremultipliedAlpha,
		color_format: RENDER_COLOR_FORMAT,
		secondary_color_format: vk::Format::UNDEFINED,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: RENDER_DEPTH_FORMAT,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}

/// Depth-EQUAL per-object rigid & GPU-skinned motion vector pipeline (`R16G16_SFLOAT`).
pub(crate) fn scene_velocity_pipeline_desc() -> GraphicsPipelineDesc {
	GraphicsPipelineDesc {
		name: "scene-velocity",
		vertex_spv: SCENE_VELOCITY_VERT_SPV,
		fragment_spv: SCENE_VELOCITY_FRAG_SPV,
		layout: GraphicsLayoutSource::Owned {
			set_layouts: Vec::new(),
			push: GraphicsPush {
				size: SCENE_VELOCITY_PUSH_SIZE,
				stages: vk::ShaderStageFlagBits::VERTEX_BIT,
			},
		},
		vertex: GraphicsVertexInput::VelocityInstanced,
		topology: vk::PrimitiveTopology::TRIANGLE_LIST,
		cull_mode: vk::CullModeFlagBits::NONE,
		depth: GraphicsDepth::TestEqual,
		blend: GraphicsBlend::Opaque,
		color_format: vk::Format::R16G16_SFLOAT,
		secondary_color_format: vk::Format::UNDEFINED,
		tertiary_color_format: vk::Format::UNDEFINED,
		depth_format: RENDER_DEPTH_FORMAT,
		samples: vk::SampleCountFlagBits::_1_BIT,
	}
}

// ── Descriptor set layouts ────────────────────────────────────────────────────

/// Owned descriptor set layout for the unlit textured pipeline (set 0).
///
/// Binding 0: combined-image-sampler (base-color texture), fragment stage.
pub(crate) struct UnlitDescriptorLayouts {
	/// Set 0 layout (base-color sampler).
	pub(crate) sampler_layout: vk::DescriptorSetLayout,
	device: std::sync::Arc<vk::Device>,
}

impl UnlitDescriptorLayouts {
	pub(in crate::runtime) fn new(
		device: std::sync::Arc<vk::Device>,
		with_depth: bool,
	) -> Result<Self> {
		let post_stages = if with_depth {
			vk::ShaderStageFlagBits::FRAGMENT_BIT | vk::ShaderStageFlagBits::COMPUTE_BIT
		} else {
			vk::ShaderStageFlagBits::FRAGMENT_BIT
		};
		let sampler_binding = vk::DescriptorSetLayoutBinding::new()
			.set_binding(0)
			.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
			.set_descriptor_count(1)
			.set_stage_flags(post_stages);
		let depth_binding = vk::DescriptorSetLayoutBinding::new()
			.set_binding(1)
			.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
			.set_descriptor_count(1)
			.set_stage_flags(post_stages);
		let selection_binding = vk::DescriptorSetLayoutBinding::new()
			.set_binding(2)
			.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
			.set_descriptor_count(1)
			.set_stage_flags(post_stages);
		let gbuffer_normal_binding = vk::DescriptorSetLayoutBinding::new()
			.set_binding(3)
			.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
			.set_descriptor_count(1)
			.set_stage_flags(post_stages);
		let gbuffer_f0_binding = vk::DescriptorSetLayoutBinding::new()
			.set_binding(4)
			.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
			.set_descriptor_count(1)
			.set_stage_flags(post_stages);
		let translucent_depth_binding = vk::DescriptorSetLayoutBinding::new()
			.set_binding(5)
			.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
			.set_descriptor_count(1)
			.set_stage_flags(post_stages);
		let exposure_state_binding = vk::DescriptorSetLayoutBinding::new()
			.set_binding(6)
			.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
			.set_descriptor_count(1)
			.set_stage_flags(post_stages);
		let post_fx_binding = |binding| {
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(binding)
				.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_descriptor_count(1)
				.set_stage_flags(post_stages)
		};
		let out_color_binding = vk::DescriptorSetLayoutBinding::new()
			.set_binding(13)
			.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
			.set_descriptor_count(1)
			.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT);
		let bindings = [
			sampler_binding,
			depth_binding,
			selection_binding,
			gbuffer_normal_binding,
			gbuffer_f0_binding,
			translucent_depth_binding,
			exposure_state_binding,
			post_fx_binding(7),
			post_fx_binding(8),
			post_fx_binding(9),
			post_fx_binding(10),
			post_fx_binding(11),
			post_fx_binding(12),
			out_color_binding,
		];
		let bindings = &bindings[..if with_depth { 14 } else { 1 }];
		let info = vk::DescriptorSetLayoutCreateInfo::new().set_bindings(bindings);
		let layout =
			unsafe { device.create_descriptor_set_layout(&(info).map_err(Error::from)?, None) }
				.map_err(|s| Error::backend_failure("Vulkan", "unlit descriptor-set-layout creation", s))?;
		Ok(Self {
			sampler_layout: layout,
			device,
		})
	}
}

impl Drop for UnlitDescriptorLayouts {
	fn drop(&mut self) {
		let _ = unsafe {
			self
				.device
				.destroy_descriptor_set_layout(self.sampler_layout, None)
		};
	}
}

/// Per-frame sampled-image descriptors for the unlit pipeline.
///
/// One descriptor set is allocated for each renderer target slot. A set is
/// updated only after that slot's producer has completed, so descriptors are
/// never mutated while a submitted draw can still consume them.
pub(crate) struct UnlitDescriptorArena {
	device: std::sync::Arc<vk::Device>,
	pool: vk::DescriptorPool,
	sampler: vk::Sampler,
	sets: Vec<vk::DescriptorSet>,
}

impl UnlitDescriptorArena {
	pub(in crate::runtime) fn new(
		device: std::sync::Arc<vk::Device>,
		layout: vk::DescriptorSetLayout,
		set_count: u32,
		with_depth: bool,
	) -> Result<Self> {
		let sampler_info = vk::SamplerCreateInfo::new()
			.set_mag_filter(vk::Filter::LINEAR)
			.set_min_filter(vk::Filter::LINEAR)
			.set_mipmap_mode(if with_depth {
				vk::SamplerMipmapMode::LINEAR
			} else {
				vk::SamplerMipmapMode::NEAREST
			})
			.set_address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_min_lod(0.0)
			.set_max_lod(if with_depth { vk::LOD_CLAMP_NONE } else { 0.0 });
		let sampler = unsafe { device.create_sampler(&sampler_info, None) }
			.map_err(|source| Error::backend_failure("Vulkan", "unlit sampler creation", source))?;
		let pool_size = vk::DescriptorPoolSize::new()
			.set_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
			.set_descriptor_count(if with_depth { set_count * 7 } else { set_count });
		let depth_pool_size = vk::DescriptorPoolSize::new()
			.set_type(vk::DescriptorType::SAMPLED_IMAGE)
			.set_descriptor_count(set_count * 5);
		let exposure_pool_size = vk::DescriptorPoolSize::new()
			.set_type(vk::DescriptorType::STORAGE_BUFFER)
			.set_descriptor_count(set_count);
		let out_color_pool_size = vk::DescriptorPoolSize::new()
			.set_type(vk::DescriptorType::STORAGE_IMAGE)
			.set_descriptor_count(set_count);
		let pool_sizes = [
			pool_size,
			depth_pool_size,
			exposure_pool_size,
			out_color_pool_size,
		];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(set_count)
			.set_pool_sizes(&pool_sizes[..if with_depth { 4 } else { 1 }]);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(pool) => pool,
				Err(source) => {
					unsafe { device.destroy_sampler(sampler, None) }?;
					return Err(Error::backend_failure(
						"Vulkan",
						"unlit descriptor-pool creation",
						source,
					));
				}
			};
		let layouts = vec![layout; set_count as usize];
		let allocate_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts);
		let allocate_info = allocate_info.map_err(Error::from)?;
		let mut sets = vec![vk::DescriptorSet::default(); layouts.len()];
		let sets = match unsafe { device.allocate_descriptor_sets(&allocate_info, &mut sets) } {
			Ok(()) => sets,
			Err(source) => {
				unsafe {
					device.destroy_descriptor_pool(pool, None)?;
					device.destroy_sampler(sampler, None)?;
				}
				return Err(Error::backend_failure(
					"Vulkan",
					"unlit descriptor-set allocation",
					source,
				));
			}
		};
		Ok(Self {
			device,
			pool,
			sampler,
			sets,
		})
	}

	pub(crate) fn write_sampled_image(
		&self,
		set_index: usize,
		view: vk::ImageView,
	) -> Result<vk::DescriptorSet> {
		self.write_images(set_index, view, None, None, None, None, None, None, None)
	}

	#[allow(clippy::too_many_arguments)]
	pub(crate) fn write_scene_post_images(
		&self,
		set_index: usize,
		hdr: vk::ImageView,
		depth: vk::ImageView,
		selection: vk::ImageView,
		gbuffer: [vk::ImageView; 2],
		translucent_depth: vk::ImageView,
		exposure_state: vk::Buffer,
		post_fx: [vk::ImageView; 6],
		out_color: Option<vk::ImageView>,
	) -> Result<vk::DescriptorSet> {
		self.write_images(
			set_index,
			hdr,
			Some(depth),
			Some(selection),
			Some(gbuffer),
			Some(translucent_depth),
			Some(exposure_state),
			Some(post_fx),
			out_color,
		)
	}

	#[allow(clippy::too_many_arguments)]
	fn write_images(
		&self,
		set_index: usize,
		view: vk::ImageView,
		depth: Option<vk::ImageView>,
		selection: Option<vk::ImageView>,
		gbuffer: Option<[vk::ImageView; 2]>,
		translucent_depth: Option<vk::ImageView>,
		exposure_state: Option<vk::Buffer>,
		post_fx: Option<[vk::ImageView; 6]>,
		out_color: Option<vk::ImageView>,
	) -> Result<vk::DescriptorSet> {
		let set = *self
			.sets
			.get(set_index)
			.ok_or_else(|| Error::internal("unlit descriptor-set index is out of range"))?;
		let image = vk::DescriptorImageInfo::new()
			.set_sampler(self.sampler)
			.set_image_view(view)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let depth_info = depth.map(|depth| {
			vk::DescriptorImageInfo::new()
				.set_image_view(depth)
				.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
		});
		let selection_info = selection.map(|selection| {
			vk::DescriptorImageInfo::new()
				.set_image_view(selection)
				.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
		});
		let gbuffer_info = gbuffer.map(|[gbuffer_normal, gbuffer_f0]| {
			[
				vk::DescriptorImageInfo::new()
					.set_image_view(gbuffer_normal)
					.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
				vk::DescriptorImageInfo::new()
					.set_image_view(gbuffer_f0)
					.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
			]
		});
		let trans_depth_info = translucent_depth.map(|translucent_depth| {
			vk::DescriptorImageInfo::new()
				.set_image_view(translucent_depth)
				.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
		});
		let exposure_info = exposure_state.map(|buffer| {
			vk::DescriptorBufferInfo::new()
				.set_buffer(buffer)
				.set_range(32)
		});
		let post_fx_infos = post_fx.map(|views| {
			views.map(|v| {
				vk::DescriptorImageInfo::new()
					.set_sampler(self.sampler)
					.set_image_view(v)
					.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
			})
		});
		let out_color_info = out_color.map(|view| {
			vk::DescriptorImageInfo::new()
				.set_image_view(view)
				.set_image_layout(vk::ImageLayout::GENERAL)
		});
		let mut writes: smallvec::SmallVec<[vk::WriteDescriptorSet; 14]> = smallvec::SmallVec::new();
		writes.push(
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_image_info(std::slice::from_ref(&image))
				.map_err(Error::from)?,
		);
		if let Some(ref info) = depth_info {
			writes.push(
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(1)
					.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
					.set_image_info(std::slice::from_ref(info))
					.map_err(Error::from)?,
			);
		}
		if let Some(ref info) = selection_info {
			writes.push(
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(2)
					.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
					.set_image_info(std::slice::from_ref(info))
					.map_err(Error::from)?,
			);
		}
		if let Some(ref infos) = gbuffer_info {
			writes.push(
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(3)
					.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
					.set_image_info(std::slice::from_ref(&infos[0]))
					.map_err(Error::from)?,
			);
			writes.push(
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(4)
					.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
					.set_image_info(std::slice::from_ref(&infos[1]))
					.map_err(Error::from)?,
			);
		}
		if let Some(ref info) = trans_depth_info {
			writes.push(
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(5)
					.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
					.set_image_info(std::slice::from_ref(info))
					.map_err(Error::from)?,
			);
		}
		if let Some(ref info) = exposure_info {
			writes.push(
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(6)
					.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
					.set_buffer_info(std::slice::from_ref(info))
					.map_err(Error::from)?,
			);
		}
		if let Some(ref infos) = post_fx_infos {
			for (i, info) in infos.iter().enumerate() {
				writes.push(
					vk::WriteDescriptorSet::new()
						.set_dst_set(set)
						.set_dst_binding(7 + i as u32)
						.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
						.set_image_info(std::slice::from_ref(info))
						.map_err(Error::from)?,
				);
			}
		}
		if let Some(ref info) = out_color_info {
			writes.push(
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(13)
					.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
					.set_image_info(std::slice::from_ref(info))
					.map_err(Error::from)?,
			);
		}
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(set)
	}
}

impl Drop for UnlitDescriptorArena {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_sampler(self.sampler, None);
		}
	}
}

/// Owned descriptor set layouts for the Surface PBR pipeline.
///
/// Set 0, binding 0: scene lights UBO (`SceneLights`), fragment stage.
/// Maximum unique combined-image-sampler textures bound in set 0 binding 9
/// (`material_textures[BINDLESS_TEXTURE_CAPACITY]`). Slot 0 is always the white
/// fallback texture; slots `1..` store deduplicated material maps.
pub(crate) const BINDLESS_TEXTURE_CAPACITY: u32 = 1024;

/// Owned descriptor set layout for the bindless Surface PBR pipeline (set 0).
///
/// Bindings 0–8 carry scene lighting, dome/IBL, shadow, refraction, and GI.
/// Binding 9 is the bindless `COMBINED_IMAGE_SAMPLER[BINDLESS_TEXTURE_CAPACITY]`
/// material texture table; binding 10 is the `MaterialParams[]` SSBO.
pub(crate) struct SurfaceDescriptorLayouts {
	/// Set 0 layout (scene + bindless material textures + material SSBO).
	pub(crate) scene_layout: vk::DescriptorSetLayout,
	device: std::sync::Arc<vk::Device>,
}

impl SurfaceDescriptorLayouts {
	pub(in crate::runtime) fn new(
		device: std::sync::Arc<vk::Device>,
		partially_bound: bool,
	) -> Result<Self> {
		// Set 0: scene lights UBO + environment + shadow + refraction + GI + IBL + bindless materials.
		let scene_binding = vk::DescriptorSetLayoutBinding::new()
			.set_binding(0)
			.set_descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
			.set_descriptor_count(1)
			.set_stage_flags(
				vk::ShaderStageFlagBits::FRAGMENT_BIT | vk::ShaderStageFlagBits::COMPUTE_BIT,
			);
		let environment_binding = vk::DescriptorSetLayoutBinding::new()
			.set_binding(1)
			.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
			.set_descriptor_count(1)
			.set_stage_flags(
				vk::ShaderStageFlagBits::FRAGMENT_BIT | vk::ShaderStageFlagBits::COMPUTE_BIT,
			);
		let shadow_binding = vk::DescriptorSetLayoutBinding::new()
			.set_binding(2)
			.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
			.set_descriptor_count(1)
			.set_stage_flags(
				vk::ShaderStageFlagBits::FRAGMENT_BIT | vk::ShaderStageFlagBits::COMPUTE_BIT,
			);
		let refraction_binding = vk::DescriptorSetLayoutBinding::new()
			.set_binding(3)
			.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
			.set_descriptor_count(1)
			.set_stage_flags(vk::ShaderStageFlagBits::FRAGMENT_BIT);
		let scene_bindings = [
			scene_binding,
			environment_binding,
			shadow_binding,
			refraction_binding,
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(4)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::FRAGMENT_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(5)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::FRAGMENT_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(6)
				.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_descriptor_count(1)
				.set_stage_flags(
					vk::ShaderStageFlagBits::FRAGMENT_BIT | vk::ShaderStageFlagBits::COMPUTE_BIT,
				),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(7)
				.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_descriptor_count(1)
				.set_stage_flags(
					vk::ShaderStageFlagBits::FRAGMENT_BIT | vk::ShaderStageFlagBits::COMPUTE_BIT,
				),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(8)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::FRAGMENT_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(9)
				.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_descriptor_count(BINDLESS_TEXTURE_CAPACITY)
				.set_stage_flags(vk::ShaderStageFlagBits::FRAGMENT_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(10)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::FRAGMENT_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(11)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::FRAGMENT_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(12)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::FRAGMENT_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(13)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::FRAGMENT_BIT),
		];
		let binding_flags = [
			vk::DescriptorBindingFlags::empty(),
			vk::DescriptorBindingFlags::empty(),
			vk::DescriptorBindingFlags::empty(),
			vk::DescriptorBindingFlags::empty(),
			vk::DescriptorBindingFlags::empty(),
			vk::DescriptorBindingFlags::empty(),
			vk::DescriptorBindingFlags::empty(),
			vk::DescriptorBindingFlags::empty(),
			vk::DescriptorBindingFlags::empty(),
			if partially_bound {
				vk::DescriptorBindingFlagBits::PARTIALLY_BOUND_BIT
			} else {
				vk::DescriptorBindingFlags::empty()
			},
			vk::DescriptorBindingFlags::empty(),
			vk::DescriptorBindingFlags::empty(),
			vk::DescriptorBindingFlags::empty(),
			vk::DescriptorBindingFlags::empty(),
		];
		let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::new()
			.set_binding_flags(&binding_flags)
			.map_err(Error::from)?;
		let mut scene_info = vk::DescriptorSetLayoutCreateInfo::new()
			.set_bindings(&scene_bindings)
			.map_err(Error::from)?;
		if partially_bound {
			scene_info = scene_info.push_next(&mut flags_info).map_err(Error::from)?;
		}
		let scene_layout =
			unsafe { device.create_descriptor_set_layout(&scene_info, None) }.map_err(|s| {
				Error::backend_failure("Vulkan", "surface scene descriptor-set-layout creation", s)
			})?;

		Ok(Self {
			scene_layout,
			device,
		})
	}
}

impl Drop for SurfaceDescriptorLayouts {
	fn drop(&mut self) {
		unsafe {
			let _ = self
				.device
				.destroy_descriptor_set_layout(self.scene_layout, None);
		}
	}
}

/// Per-frame bindless uniform + sampled-image descriptors for the Surface pipeline.
///
/// Allocates one set-0 descriptor set per render-target slot containing scene
/// resources (bindings 0–8), the bindless material texture table (binding 9),
/// and the `MaterialParams[]` SSBO (binding 10).
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) enum MaterialMipFilter {
	#[default]
	Base,
	Nearest,
	Linear,
}

pub(crate) struct SurfaceDescriptorArena {
	device: std::sync::Arc<vk::Device>,
	pool: vk::DescriptorPool,
	sampler: vk::Sampler,
	mip_samplers: [vk::Sampler; 2],
	refraction_sampler: vk::Sampler,
	environment_sampler: vk::Sampler,
	shadow_sampler: vk::Sampler,
	scene_sets: Vec<vk::DescriptorSet>,
	partially_bound: bool,
}

impl SurfaceDescriptorArena {
	pub(in crate::runtime) fn new(
		device: std::sync::Arc<vk::Device>,
		scene_layout: vk::DescriptorSetLayout,
		set_count: u32,
		shadow_filter_linear: bool,
		partially_bound: bool,
	) -> Result<Self> {
		let sampler_info = |mode, max_lod| {
			vk::SamplerCreateInfo::new()
				.set_mag_filter(vk::Filter::LINEAR)
				.set_min_filter(vk::Filter::LINEAR)
				.set_mipmap_mode(mode)
				.set_address_mode_u(vk::SamplerAddressMode::REPEAT)
				.set_address_mode_v(vk::SamplerAddressMode::REPEAT)
				.set_address_mode_w(vk::SamplerAddressMode::REPEAT)
				.set_min_lod(0.0)
				.set_max_lod(max_lod)
		};
		let sampler =
			unsafe { device.create_sampler(&sampler_info(vk::SamplerMipmapMode::NEAREST, 0.0), None) }
				.map_err(|source| Error::backend_failure("Vulkan", "surface sampler creation", source))?;
		let pool_sizes = [
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_descriptor_count(set_count.saturating_mul(2)),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::UNIFORM_BUFFER)
				.set_descriptor_count(set_count),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_descriptor_count(set_count.saturating_mul(5 + BINDLESS_TEXTURE_CAPACITY)),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::STORAGE_BUFFER)
				// SH9 irradiance (8), MaterialParams[] (10), clustered lights/grid/indices (11..=13).
				.set_descriptor_count(set_count.saturating_mul(5)),
		];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(set_count)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(source) => {
					unsafe { device.destroy_sampler(sampler, None) }?;
					return Err(Error::backend_failure(
						"Vulkan",
						"surface descriptor-pool creation",
						source,
					));
				}
			};
		let layouts = vec![scene_layout; set_count as usize];
		let info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut scene_sets = vec![vk::DescriptorSet::default(); layouts.len()];
		if let Err(source) = unsafe { device.allocate_descriptor_sets(&info, &mut scene_sets) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_sampler(sampler, None)?;
			}
			return Err(Error::backend_failure(
				"Vulkan",
				"surface scene descriptor allocation",
				source,
			));
		}
		let mut arena = Self {
			device,
			pool,
			sampler,
			mip_samplers: [vk::Sampler::default(); 2],
			refraction_sampler: vk::Sampler::default(),
			environment_sampler: vk::Sampler::default(),
			shadow_sampler: vk::Sampler::default(),
			scene_sets,
			partially_bound,
		};
		for (entry, mode) in arena.mip_samplers.iter_mut().zip([
			vk::SamplerMipmapMode::NEAREST,
			vk::SamplerMipmapMode::LINEAR,
		]) {
			let info = sampler_info(mode, vk::LOD_CLAMP_NONE);
			*entry = unsafe { arena.device.create_sampler(&info, None) }.map_err(|source| {
				Error::backend_failure("Vulkan", "surface mip sampler creation", source)
			})?;
		}
		let refraction_info = sampler_info(vk::SamplerMipmapMode::LINEAR, vk::LOD_CLAMP_NONE)
			.set_address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE);
		arena.refraction_sampler = unsafe { arena.device.create_sampler(&refraction_info, None) }
			.map_err(|source| {
				Error::backend_failure("Vulkan", "surface refraction sampler creation", source)
			})?;
		// The dome needs the full mip chain for env blur and wraps in U
		// (longitude) while clamping V (poles are texel-clamped in shader).
		let environment_info = sampler_info(vk::SamplerMipmapMode::LINEAR, vk::LOD_CLAMP_NONE)
			.set_address_mode_u(vk::SamplerAddressMode::REPEAT)
			.set_address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE);
		arena.environment_sampler = unsafe { arena.device.create_sampler(&environment_info, None) }
			.map_err(|source| {
				Error::backend_failure("Vulkan", "surface environment sampler creation", source)
			})?;
		let shadow_filter = if shadow_filter_linear {
			vk::Filter::LINEAR
		} else {
			vk::Filter::NEAREST
		};
		let shadow_info = vk::SamplerCreateInfo::new()
			.set_mag_filter(shadow_filter)
			.set_min_filter(shadow_filter)
			.set_mipmap_mode(vk::SamplerMipmapMode::NEAREST)
			.set_address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_compare_enable(vk::TRUE)
			.set_compare_op(vk::CompareOp::LESS_OR_EQUAL)
			.set_min_lod(0.0)
			.set_max_lod(0.0);
		arena.shadow_sampler =
			unsafe { arena.device.create_sampler(&shadow_info, None) }.map_err(|source| {
				Error::backend_failure("Vulkan", "surface shadow sampler creation", source)
			})?;

		Ok(arena)
	}

	/// Write the scene-lights UBO into set 0 for `slot_index`.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn write_scene_slot(
		&self,
		slot_index: usize,
		scene_buffer: vk::Buffer,
		scene_size: u64,
		environment_view: vk::ImageView,
		shadow_view: vk::ImageView,
		[refraction_view, refraction_depth]: [vk::ImageView; 2],
		gi_probes_view: vk::ImageView,
		[env_prefiltered_view, env_brdf_lut_view]: [vk::ImageView; 2],
		env_sh_buffer: vk::Buffer,
		env_sh_offset: u64,
	) -> Result<vk::DescriptorSet> {
		let scene_set = *self
			.scene_sets
			.get(slot_index)
			.ok_or_else(|| Error::internal("surface scene set index is out of range"))?;
		let scene_info = vk::DescriptorBufferInfo::new()
			.set_buffer(scene_buffer)
			.set_range(scene_size);
		let lights = vk::WriteDescriptorSet::new()
			.set_dst_set(scene_set)
			.set_dst_binding(0)
			.set_descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
			.set_buffer_info(std::slice::from_ref(&scene_info));
		let environment_info = vk::DescriptorImageInfo::new()
			.set_sampler(self.environment_sampler)
			.set_image_view(environment_view)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let environment = vk::WriteDescriptorSet::new()
			.set_dst_set(scene_set)
			.set_dst_binding(1)
			.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
			.set_image_info(std::slice::from_ref(&environment_info));
		let shadow_info = vk::DescriptorImageInfo::new()
			.set_sampler(self.shadow_sampler)
			.set_image_view(shadow_view)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let shadow = vk::WriteDescriptorSet::new()
			.set_dst_set(scene_set)
			.set_dst_binding(2)
			.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
			.set_image_info(std::slice::from_ref(&shadow_info));
		let refraction_info = environment_info
			.set_sampler(self.refraction_sampler)
			.set_image_view(refraction_view);
		let refraction = vk::WriteDescriptorSet::new()
			.set_dst_set(scene_set)
			.set_dst_binding(3)
			.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
			.set_image_info(std::slice::from_ref(&refraction_info));
		let depth_info = vk::DescriptorImageInfo::new()
			.set_image_view(refraction_depth)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let depth = vk::WriteDescriptorSet::new()
			.set_dst_set(scene_set)
			.set_dst_binding(4)
			.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
			.set_image_info(std::slice::from_ref(&depth_info));
		let gi_info = vk::DescriptorImageInfo::new()
			.set_image_view(gi_probes_view)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let gi_probes = vk::WriteDescriptorSet::new()
			.set_dst_set(scene_set)
			.set_dst_binding(5)
			.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
			.set_image_info(std::slice::from_ref(&gi_info));
		let prefiltered_info = vk::DescriptorImageInfo::new()
			.set_sampler(self.environment_sampler)
			.set_image_view(env_prefiltered_view)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let env_prefiltered = vk::WriteDescriptorSet::new()
			.set_dst_set(scene_set)
			.set_dst_binding(6)
			.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
			.set_image_info(std::slice::from_ref(&prefiltered_info));
		let lut_info = vk::DescriptorImageInfo::new()
			.set_sampler(self.environment_sampler)
			.set_image_view(env_brdf_lut_view)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let env_brdf_lut = vk::WriteDescriptorSet::new()
			.set_dst_set(scene_set)
			.set_dst_binding(7)
			.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
			.set_image_info(std::slice::from_ref(&lut_info));
		let sh_info = vk::DescriptorBufferInfo::new()
			.set_buffer(env_sh_buffer)
			.set_offset(env_sh_offset)
			.set_range(ENV_SH_RESULT_SIZE);
		let env_sh = vk::WriteDescriptorSet::new()
			.set_dst_set(scene_set)
			.set_dst_binding(8)
			.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
			.set_buffer_info(std::slice::from_ref(&sh_info));
		let writes = [
			refraction.map_err(Error::from)?,
			depth.map_err(Error::from)?,
			lights.map_err(Error::from)?,
			environment.map_err(Error::from)?,
			shadow.map_err(Error::from)?,
			gi_probes.map_err(Error::from)?,
			env_prefiltered.map_err(Error::from)?,
			env_brdf_lut.map_err(Error::from)?,
			env_sh.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(scene_set)
	}

	/// Bind the Clustered 3D Froxel Light Grid SSBOs (bindings 11, 12, 13) into
	/// set 0 for `slot_index`. When no local lights are active, pass the zeroed
	/// fallback buffer for all three so descriptors remain valid and inactive.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn write_scene_light_grid(
		&self,
		slot_index: usize,
		lights_buffer: vk::Buffer,
		lights_size: u64,
		grid_buffer: vk::Buffer,
		grid_size: u64,
		indices_buffer: vk::Buffer,
		indices_size: u64,
	) -> Result<()> {
		let scene_set = *self
			.scene_sets
			.get(slot_index)
			.ok_or_else(|| Error::internal("surface scene set index is out of range"))?;
		let lights_info = vk::DescriptorBufferInfo::new()
			.set_buffer(lights_buffer)
			.set_range(lights_size);
		let grid_info = vk::DescriptorBufferInfo::new()
			.set_buffer(grid_buffer)
			.set_range(grid_size);
		let indices_info = vk::DescriptorBufferInfo::new()
			.set_buffer(indices_buffer)
			.set_range(indices_size);
		let writes = [
			vk::WriteDescriptorSet::new()
				.set_dst_set(scene_set)
				.set_dst_binding(11)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&lights_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(scene_set)
				.set_dst_binding(12)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&grid_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(scene_set)
				.set_dst_binding(13)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&indices_info))
				.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(())
	}

	/// Write the bindless material texture array (binding 9) and `MaterialParams[]`
	/// SSBO (binding 10) into set 0 for `slot_index` in a single Vulkan call.
	///
	/// `textures` must have slot 0 populated with the white fallback view; its
	/// length must not exceed `BINDLESS_TEXTURE_CAPACITY`.
	pub(crate) fn write_scene_materials(
		&self,
		slot_index: usize,
		materials_buffer: vk::Buffer,
		materials_size: u64,
		textures: &[(vk::ImageView, MaterialMipFilter)],
		white_view: vk::ImageView,
	) -> Result<()> {
		let scene_set = *self
			.scene_sets
			.get(slot_index)
			.ok_or_else(|| Error::internal("surface scene set index is out of range"))?;
		if textures.len() > BINDLESS_TEXTURE_CAPACITY as usize {
			return Err(Error::resource_exhausted(
				"scene unique material texture count exceeds bindless table capacity",
			));
		}
		let sampler_for = |filter: MaterialMipFilter| match filter {
			MaterialMipFilter::Base => self.sampler,
			MaterialMipFilter::Nearest => self.mip_samplers[0],
			MaterialMipFilter::Linear => self.mip_samplers[1],
		};
		let target_len = if self.partially_bound {
			textures.len().max(1)
		} else {
			BINDLESS_TEXTURE_CAPACITY as usize
		};
		let mut image_infos = Vec::with_capacity(target_len);
		for &(view, filter) in textures {
			image_infos.push(
				vk::DescriptorImageInfo::new()
					.set_sampler(sampler_for(filter))
					.set_image_view(view)
					.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
			);
		}
		let fallback_info = vk::DescriptorImageInfo::new()
			.set_sampler(self.sampler)
			.set_image_view(white_view)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		while image_infos.len() < target_len {
			image_infos.push(fallback_info);
		}
		let mat_buf_info = vk::DescriptorBufferInfo::new()
			.set_buffer(materials_buffer)
			.set_range(materials_size);
		let writes = [
			vk::WriteDescriptorSet::new()
				.set_dst_set(scene_set)
				.set_dst_binding(9)
				.set_dst_array_element(0)
				.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_image_info(&image_infos)
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(scene_set)
				.set_dst_binding(10)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&mat_buf_info))
				.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(())
	}
}

impl Drop for SurfaceDescriptorArena {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_sampler(self.sampler, None);
			let _ = self.device.destroy_sampler(self.refraction_sampler, None);
			let _ = self.device.destroy_sampler(self.environment_sampler, None);
			let _ = self.device.destroy_sampler(self.shadow_sampler, None);
			for sampler in self.mip_samplers {
				let _ = self.device.destroy_sampler(sampler, None);
			}
		}
	}
}

/// Workgroup geometry and push ABI for the scene instance-propagation kernel
/// (`src/slang/graphics/scene/scene_instances.comp.slang`): one invocation per scene
/// node composes local transforms along the parent chain into the 96-byte
/// instance record the Surface vertex stage fetches.
pub(crate) const SCENE_TRANSFORM_WORKGROUP: [u32; 3] = [64, 1, 1];

/// Per-slot node/instances storage descriptors for the scene-transform pass.
///
/// Set 0 binding 0 reads packed node records (local affine + parent link);
/// binding 1 is the compute-written instance stream bound as the Surface
/// instance-rate vertex buffer. One set per render-target slot, rewritten
/// whenever a frame rebinds either buffer.
pub(crate) struct SceneTransformDescriptors {
	device: std::sync::Arc<vk::Device>,
	pool: vk::DescriptorPool,
	pub(crate) layout: vk::DescriptorSetLayout,
	sets: Vec<vk::DescriptorSet>,
}

impl SceneTransformDescriptors {
	pub(in crate::runtime) fn new(
		device: std::sync::Arc<vk::Device>,
		set_count: u32,
	) -> Result<Self> {
		let binding = |index| {
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(index)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT)
		};
		let bindings = [binding(0), binding(1)];
		let layout_info = vk::DescriptorSetLayoutCreateInfo::new().set_bindings(&bindings);
		let layout =
			unsafe { device.create_descriptor_set_layout(&(layout_info).map_err(Error::from)?, None) }
				.map_err(|s| {
					Error::backend_failure(
						"Vulkan",
						"scene-transform descriptor-set-layout creation",
						s,
					)
				})?;
		let pool_sizes = [vk::DescriptorPoolSize::new()
			.set_type(vk::DescriptorType::STORAGE_BUFFER)
			.set_descriptor_count(set_count.saturating_mul(2))];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(set_count)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(source) => {
					unsafe { device.destroy_descriptor_set_layout(layout, None) }?;
					return Err(Error::backend_failure(
						"Vulkan",
						"scene-transform descriptor-pool creation",
						source,
					));
				}
			};
		let layouts = vec![layout; set_count as usize];
		let alloc_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut sets = vec![vk::DescriptorSet::default(); set_count as usize];
		if let Err(source) = unsafe { device.allocate_descriptor_sets(&alloc_info, &mut sets) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_descriptor_set_layout(layout, None)?;
			}
			return Err(Error::backend_failure(
				"Vulkan",
				"scene-transform descriptor allocation",
				source,
			));
		}
		Ok(Self {
			device,
			pool,
			layout,
			sets,
		})
	}

	/// Write the node-table and instance buffers into the set for `slot_index`.
	pub(crate) fn write_slot(
		&self,
		slot_index: usize,
		nodes: vk::Buffer,
		nodes_size: u64,
		instances: vk::Buffer,
		instances_size: u64,
	) -> Result<vk::DescriptorSet> {
		let set = *self
			.sets
			.get(slot_index)
			.ok_or_else(|| Error::internal("scene-transform set index is out of range"))?;
		let nodes_info = vk::DescriptorBufferInfo::new()
			.set_buffer(nodes)
			.set_range(nodes_size);
		let instances_info = vk::DescriptorBufferInfo::new()
			.set_buffer(instances)
			.set_range(instances_size);
		let writes = [
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&nodes_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&instances_info))
				.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(set)
	}
}

impl Drop for SceneTransformDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_descriptor_set_layout(self.layout, None);
		}
	}
}

/// Workgroup geometry for the scene skeletal-skinning compute kernel
/// (`src/slang/graphics/scene/scene_skinning.comp.slang`).
pub(crate) const SCENE_SKINNING_WORKGROUP: [u32; 3] = [64, 1, 1];

/// Per-slot storage descriptors for the GPU skeletal-skinning compute pass.
///
/// Set 0 binding 0 reads immutable bind-pose vertices; binding 1 reads packed
/// `SkinVertexRecord` entries; binding 2 reads the per-frame bone matrix
/// palette; binding 3 writes deformed vertices into the slot's vertex buffer.
pub(crate) struct SceneSkinningDescriptors {
	device: std::sync::Arc<vk::Device>,
	pool: vk::DescriptorPool,
	pub(crate) layout: vk::DescriptorSetLayout,
	sets: Vec<vk::DescriptorSet>,
}

impl SceneSkinningDescriptors {
	pub(in crate::runtime) fn new(
		device: std::sync::Arc<vk::Device>,
		set_count: u32,
	) -> Result<Self> {
		let binding = |index| {
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(index)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT)
		};
		let bindings = [binding(0), binding(1), binding(2), binding(3)];
		let layout_info = vk::DescriptorSetLayoutCreateInfo::new().set_bindings(&bindings);
		let layout =
			unsafe { device.create_descriptor_set_layout(&(layout_info).map_err(Error::from)?, None) }
				.map_err(|s| {
					Error::backend_failure("Vulkan", "scene-skinning descriptor-set-layout creation", s)
				})?;
		let pool_sizes = [vk::DescriptorPoolSize::new()
			.set_type(vk::DescriptorType::STORAGE_BUFFER)
			.set_descriptor_count(set_count.saturating_mul(4))];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(set_count)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(source) => {
					unsafe { device.destroy_descriptor_set_layout(layout, None) }?;
					return Err(Error::backend_failure(
						"Vulkan",
						"scene-skinning descriptor-pool creation",
						source,
					));
				}
			};
		let layouts = vec![layout; set_count as usize];
		let alloc_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut sets = vec![vk::DescriptorSet::default(); set_count as usize];
		if let Err(source) = unsafe { device.allocate_descriptor_sets(&alloc_info, &mut sets) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_descriptor_set_layout(layout, None)?;
			}
			return Err(Error::backend_failure(
				"Vulkan",
				"scene-skinning descriptor allocation",
				source,
			));
		}
		Ok(Self {
			device,
			pool,
			layout,
			sets,
		})
	}

	/// Write the bind-pose, skin-record, bone-palette, and deformed vertex
	/// buffers into the descriptor set for `slot_index`.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn write_slot(
		&self,
		slot_index: usize,
		bind_vertices: vk::Buffer,
		bind_vertices_size: u64,
		records: vk::Buffer,
		records_size: u64,
		palette: vk::Buffer,
		palette_size: u64,
		out_vertices: vk::Buffer,
		out_vertices_size: u64,
	) -> Result<vk::DescriptorSet> {
		let set = *self
			.sets
			.get(slot_index)
			.ok_or_else(|| Error::internal("scene-skinning set index is out of range"))?;
		let infos = [
			vk::DescriptorBufferInfo::new()
				.set_buffer(bind_vertices)
				.set_range(bind_vertices_size),
			vk::DescriptorBufferInfo::new()
				.set_buffer(records)
				.set_range(records_size),
			vk::DescriptorBufferInfo::new()
				.set_buffer(palette)
				.set_range(palette_size),
			vk::DescriptorBufferInfo::new()
				.set_buffer(out_vertices)
				.set_range(out_vertices_size),
		];
		let writes = [
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&infos[0]))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&infos[1]))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(2)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&infos[2]))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(3)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&infos[3]))
				.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(set)
	}
}

impl Drop for SceneSkinningDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_descriptor_set_layout(self.layout, None);
		}
	}
}

/// Workgroup geometry and maximum mip levels for the 4-mip LDS Hi-Z pyramid pass.
pub(crate) const SCENE_HIZ_WORKGROUP: [u32; 3] = [16, 16, 1];
pub(crate) const MAX_HIZ_MIPS: usize = 16;

/// Per-slot, per-batch descriptor sets for 4-mip LDS `scene_hiz.comp.slang`
/// (binding 0: `SAMPLED_IMAGE` source depth/mip, bindings 1..=4: `STORAGE_IMAGE` dst mips 0..3).
pub(crate) struct SceneHizDescriptors {
	device: std::sync::Arc<vk::Device>,
	pool: vk::DescriptorPool,
	pub(crate) layout: vk::DescriptorSetLayout,
	sets: Vec<vk::DescriptorSet>,
}

impl SceneHizDescriptors {
	pub(in crate::runtime) fn new(
		device: std::sync::Arc<vk::Device>,
		set_count: u32,
	) -> Result<Self> {
		let storage = |binding| {
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(binding)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT)
		};
		let bindings = [
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(0)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
			storage(1),
			storage(2),
			storage(3),
			storage(4),
		];
		let layout_info = vk::DescriptorSetLayoutCreateInfo::new().set_bindings(&bindings);
		let layout =
			unsafe { device.create_descriptor_set_layout(&(layout_info).map_err(Error::from)?, None) }
				.map_err(|s| Error::backend_failure("Vulkan", "scene-hiz descriptor layout", s))?;
		let total_sets = set_count.saturating_mul(MAX_HIZ_MIPS as u32);
		let pool_sizes = [
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_descriptor_count(total_sets),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_descriptor_count(total_sets.saturating_mul(4)),
		];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(total_sets)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(source) => {
					unsafe { device.destroy_descriptor_set_layout(layout, None) }?;
					return Err(Error::backend_failure(
						"Vulkan",
						"scene-hiz descriptor pool",
						source,
					));
				}
			};
		let layouts = vec![layout; total_sets as usize];
		let alloc_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut sets = vec![vk::DescriptorSet::default(); total_sets as usize];
		if let Err(source) = unsafe { device.allocate_descriptor_sets(&alloc_info, &mut sets) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_descriptor_set_layout(layout, None)?;
			}
			return Err(Error::backend_failure(
				"Vulkan",
				"scene-hiz descriptor allocation",
				source,
			));
		}
		Ok(Self {
			device,
			pool,
			layout,
			sets,
		})
	}

	pub(crate) fn set_for(&self, slot_index: usize, batch: usize) -> Result<vk::DescriptorSet> {
		let idx = slot_index * MAX_HIZ_MIPS + batch;
		self
			.sets
			.get(idx)
			.copied()
			.ok_or_else(|| Error::internal("scene-hiz descriptor index out of range"))
	}

	pub(crate) fn write_batch(
		&self,
		slot_index: usize,
		batch: usize,
		src_view: vk::ImageView,
		src_layout: vk::ImageLayout,
		dst_views: [vk::ImageView; 4],
	) -> Result<vk::DescriptorSet> {
		let idx = slot_index * MAX_HIZ_MIPS + batch;
		let set = *self
			.sets
			.get(idx)
			.ok_or_else(|| Error::internal("scene-hiz descriptor index out of range"))?;
		let src_info = vk::DescriptorImageInfo::new()
			.set_image_view(src_view)
			.set_image_layout(src_layout);
		let dst_infos = dst_views.map(|view| {
			vk::DescriptorImageInfo::new()
				.set_image_view(view)
				.set_image_layout(vk::ImageLayout::GENERAL)
		});
		let writes = [
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_image_info(std::slice::from_ref(&src_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&dst_infos[0]))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(2)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&dst_infos[1]))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(3)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&dst_infos[2]))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(4)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&dst_infos[3]))
				.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(set)
	}
}

impl Drop for SceneHizDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_descriptor_set_layout(self.layout, None);
		}
	}
}

/// Workgroup geometry and stride constants for GPU frustum + Hi-Z culling.
pub(crate) const SCENE_CULL_WORKGROUP: [u32; 3] = [64, 1, 1];
pub(crate) const SCENE_CULL_PARAMS_SIZE: u64 = 192;
pub(crate) const SCENE_CULL_PARAMS_STRIDE: u64 = 256;

/// Per-slot descriptor arena for `scene_cull.comp.slang` (2 sets per slot:
/// phase 0 against previous Hi-Z and phase 1 against current Hi-Z).
pub(crate) struct SceneCullDescriptors {
	device: std::sync::Arc<vk::Device>,
	pool: vk::DescriptorPool,
	pub(crate) layout: vk::DescriptorSetLayout,
	sets: Vec<vk::DescriptorSet>,
}

impl SceneCullDescriptors {
	pub(in crate::runtime) fn new(
		device: std::sync::Arc<vk::Device>,
		set_count: u32,
	) -> Result<Self> {
		let bindings = [
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(0)
				.set_descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(2)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(3)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(4)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(5)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(6)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
		];
		let layout_info = vk::DescriptorSetLayoutCreateInfo::new().set_bindings(&bindings);
		let layout =
			unsafe { device.create_descriptor_set_layout(&(layout_info).map_err(Error::from)?, None) }
				.map_err(|s| Error::backend_failure("Vulkan", "scene-cull descriptor layout", s))?;
		let total_sets = set_count.saturating_mul(2);
		let pool_sizes = [
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::UNIFORM_BUFFER)
				.set_descriptor_count(total_sets),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(total_sets.saturating_mul(5)),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_descriptor_count(total_sets),
		];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(total_sets)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(source) => {
					unsafe { device.destroy_descriptor_set_layout(layout, None) }?;
					return Err(Error::backend_failure(
						"Vulkan",
						"scene-cull descriptor pool",
						source,
					));
				}
			};
		let layouts = vec![layout; total_sets as usize];
		let alloc_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut sets = vec![vk::DescriptorSet::default(); total_sets as usize];
		if let Err(source) = unsafe { device.allocate_descriptor_sets(&alloc_info, &mut sets) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_descriptor_set_layout(layout, None)?;
			}
			return Err(Error::backend_failure(
				"Vulkan",
				"scene-cull descriptor allocation",
				source,
			));
		}
		Ok(Self {
			device,
			pool,
			layout,
			sets,
		})
	}

	#[allow(clippy::too_many_arguments)]
	pub(crate) fn write_phase(
		&self,
		slot_index: usize,
		phase: usize,
		params_buf: vk::Buffer,
		params_offset: u64,
		instances_buf: vk::Buffer,
		instances_size: u64,
		inputs_buf: vk::Buffer,
		inputs_size: u64,
		hiz_view: vk::ImageView,
		indirect_buf: vk::Buffer,
		indirect_size: u64,
		counts_buf: vk::Buffer,
		counts_size: u64,
		occluded_buf: vk::Buffer,
		occluded_size: u64,
	) -> Result<vk::DescriptorSet> {
		let set = *self
			.sets
			.get(slot_index * 2 + phase)
			.ok_or_else(|| Error::internal("scene-cull descriptor index out of range"))?;
		let params_info = vk::DescriptorBufferInfo::new()
			.set_buffer(params_buf)
			.set_offset(params_offset)
			.set_range(SCENE_CULL_PARAMS_SIZE);
		let inst_info = vk::DescriptorBufferInfo::new()
			.set_buffer(instances_buf)
			.set_range(instances_size);
		let in_info = vk::DescriptorBufferInfo::new()
			.set_buffer(inputs_buf)
			.set_range(inputs_size);
		let hiz_info = vk::DescriptorImageInfo::new()
			.set_image_view(hiz_view)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let ind_info = vk::DescriptorBufferInfo::new()
			.set_buffer(indirect_buf)
			.set_range(indirect_size);
		let cnt_info = vk::DescriptorBufferInfo::new()
			.set_buffer(counts_buf)
			.set_range(counts_size);
		let occ_info = vk::DescriptorBufferInfo::new()
			.set_buffer(occluded_buf)
			.set_range(occluded_size);
		let writes = [
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
				.set_buffer_info(std::slice::from_ref(&params_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&inst_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(2)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&in_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(3)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_image_info(std::slice::from_ref(&hiz_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(4)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&ind_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(5)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&cnt_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(6)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&occ_info))
				.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(set)
	}
}

impl Drop for SceneCullDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_descriptor_set_layout(self.layout, None);
		}
	}
}

/// Workgroup geometries for GPU compute auto-exposure histogram & adaptation.
pub(crate) const SCENE_EXPOSURE_HIST_WORKGROUP: [u32; 3] = [16, 16, 1];
pub(crate) const SCENE_EXPOSURE_ADAPT_WORKGROUP: [u32; 3] = [256, 1, 1];

/// Descriptor arena for the 2-pass GPU compute auto-exposure pipeline.
pub(crate) struct SceneExposureDescriptors {
	device: std::sync::Arc<vk::Device>,
	pool: vk::DescriptorPool,
	pub(crate) hist_layout: vk::DescriptorSetLayout,
	pub(crate) adapt_layout: vk::DescriptorSetLayout,
	hist_sets: Vec<vk::DescriptorSet>,
	adapt_set: vk::DescriptorSet,
}

impl SceneExposureDescriptors {
	pub(in crate::runtime) fn new(
		device: std::sync::Arc<vk::Device>,
		set_count: u32,
	) -> Result<Self> {
		let hist_bindings = [
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(0)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
		];
		let hist_layout = unsafe {
			device.create_descriptor_set_layout(
				&(vk::DescriptorSetLayoutCreateInfo::new()
					.set_bindings(&hist_bindings)
					.map_err(Error::from)?),
				None,
			)
		}
		.map_err(|s| Error::backend_failure("Vulkan", "exposure-hist descriptor layout", s))?;
		let adapt_bindings = [
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(0)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT),
		];
		let adapt_layout = match unsafe {
			device.create_descriptor_set_layout(
				&(vk::DescriptorSetLayoutCreateInfo::new()
					.set_bindings(&adapt_bindings)
					.map_err(Error::from)?),
				None,
			)
		} {
			Ok(l) => l,
			Err(source) => {
				unsafe { device.destroy_descriptor_set_layout(hist_layout, None) }?;
				return Err(Error::backend_failure(
					"Vulkan",
					"exposure-adapt descriptor layout",
					source,
				));
			}
		};
		let pool_sizes = [
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_descriptor_count(set_count),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(set_count + 2),
		];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(set_count + 1)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(source) => {
					unsafe {
						device.destroy_descriptor_set_layout(adapt_layout, None)?;
						device.destroy_descriptor_set_layout(hist_layout, None)?;
					}
					return Err(Error::backend_failure(
						"Vulkan",
						"exposure descriptor pool",
						source,
					));
				}
			};
		let mut layouts = vec![hist_layout; set_count as usize];
		layouts.push(adapt_layout);
		let alloc_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut sets = vec![vk::DescriptorSet::default(); layouts.len()];
		if let Err(source) = unsafe { device.allocate_descriptor_sets(&alloc_info, &mut sets) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_descriptor_set_layout(adapt_layout, None)?;
				device.destroy_descriptor_set_layout(hist_layout, None)?;
			}
			return Err(Error::backend_failure(
				"Vulkan",
				"exposure descriptor allocation",
				source,
			));
		}
		let adapt_set = sets.pop().expect("adapt descriptor set allocated");
		Ok(Self {
			device,
			pool,
			hist_layout,
			adapt_layout,
			hist_sets: sets,
			adapt_set,
		})
	}

	pub(crate) fn write_hist(
		&self,
		slot_index: usize,
		hdr_view: vk::ImageView,
		hist_buf: vk::Buffer,
	) -> Result<vk::DescriptorSet> {
		let set = *self
			.hist_sets
			.get(slot_index)
			.ok_or_else(|| Error::internal("exposure-hist set index out of range"))?;
		let hdr_info = vk::DescriptorImageInfo::new()
			.set_image_view(hdr_view)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let hist_info = vk::DescriptorBufferInfo::new()
			.set_buffer(hist_buf)
			.set_range(256 * 4);
		let writes = [
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_image_info(std::slice::from_ref(&hdr_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&hist_info))
				.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(set)
	}

	pub(crate) fn write_adapt(
		&self,
		hist_buf: vk::Buffer,
		state_buf: vk::Buffer,
	) -> Result<vk::DescriptorSet> {
		let hist_info = vk::DescriptorBufferInfo::new()
			.set_buffer(hist_buf)
			.set_range(256 * 4);
		let state_info = vk::DescriptorBufferInfo::new()
			.set_buffer(state_buf)
			.set_range(32);
		let writes = [
			vk::WriteDescriptorSet::new()
				.set_dst_set(self.adapt_set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&hist_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(self.adapt_set)
				.set_dst_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&state_info))
				.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(self.adapt_set)
	}
}

impl Drop for SceneExposureDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self
				.device
				.destroy_descriptor_set_layout(self.adapt_layout, None);
			let _ = self
				.device
				.destroy_descriptor_set_layout(self.hist_layout, None);
		}
	}
}

/// Descriptor sets for the split compute post-processing passes:
/// - `fx_layout`: shared by `scene_sun_occ`, `scene_ss_lighting`, `scene_ss_blur`,
///   `scene_ssr`, and `scene_dof` (set 0; set 1 is `SurfaceDescriptorLayouts::scene_layout`),
///   including bindings 15..=16 for SSR/DoF indirect tile classification.
/// - `bloom_layout`: 7 per-step sets per slot for `scene_bloom` (4 down + 3 up).
/// - `hdr_mips_layout`: 1 set per slot for 4-mip LDS `scene_hdr_mips`.
pub(crate) struct ScenePostComputeDescriptors {
	device: std::sync::Arc<vk::Device>,
	pool: vk::DescriptorPool,
	sampler: vk::Sampler,
	pub(crate) fx_layout: vk::DescriptorSetLayout,
	pub(crate) bloom_layout: vk::DescriptorSetLayout,
	pub(crate) hdr_mips_layout: vk::DescriptorSetLayout,
	fx_sets: Vec<vk::DescriptorSet>,
	hdr_mips_sets: Vec<vk::DescriptorSet>,
	bloom_sets: Vec<[vk::DescriptorSet; 7]>,
}

impl ScenePostComputeDescriptors {
	pub(in crate::runtime) fn new(
		device: std::sync::Arc<vk::Device>,
		set_count: u32,
	) -> Result<Self> {
		let sampler_info = vk::SamplerCreateInfo::new()
			.set_mag_filter(vk::Filter::LINEAR)
			.set_min_filter(vk::Filter::LINEAR)
			.set_mipmap_mode(vk::SamplerMipmapMode::LINEAR)
			.set_address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_min_lod(0.0)
			.set_max_lod(vk::LOD_CLAMP_NONE);
		let sampler = unsafe { device.create_sampler(&sampler_info, None) }
			.map_err(|s| Error::backend_failure("Vulkan", "post-compute sampler", s))?;
		let b = |binding, ty| {
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(binding)
				.set_descriptor_type(ty)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT)
		};
		let fx_bindings = [
			b(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
			b(1, vk::DescriptorType::SAMPLED_IMAGE),
			b(2, vk::DescriptorType::SAMPLED_IMAGE),
			b(3, vk::DescriptorType::SAMPLED_IMAGE),
			b(4, vk::DescriptorType::SAMPLED_IMAGE),
			b(5, vk::DescriptorType::SAMPLED_IMAGE),
			b(6, vk::DescriptorType::STORAGE_BUFFER),
			b(7, vk::DescriptorType::STORAGE_IMAGE),
			b(8, vk::DescriptorType::STORAGE_IMAGE),
			b(9, vk::DescriptorType::STORAGE_IMAGE),
			b(10, vk::DescriptorType::STORAGE_IMAGE),
			b(11, vk::DescriptorType::STORAGE_IMAGE),
			b(12, vk::DescriptorType::STORAGE_IMAGE),
			b(13, vk::DescriptorType::STORAGE_IMAGE),
			b(14, vk::DescriptorType::STORAGE_IMAGE),
			b(15, vk::DescriptorType::STORAGE_BUFFER),
			b(16, vk::DescriptorType::STORAGE_BUFFER),
		];
		let fx_layout = match unsafe {
			device.create_descriptor_set_layout(
				&(vk::DescriptorSetLayoutCreateInfo::new()
					.set_bindings(&fx_bindings)
					.map_err(Error::from)?),
				None,
			)
		} {
			Ok(l) => l,
			Err(s) => {
				unsafe { device.destroy_sampler(sampler, None) }?;
				return Err(Error::backend_failure(
					"Vulkan",
					"post-compute fx layout",
					s,
				));
			}
		};
		let bloom_bindings = [
			b(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
			b(1, vk::DescriptorType::STORAGE_IMAGE),
			b(2, vk::DescriptorType::STORAGE_BUFFER),
			b(3, vk::DescriptorType::STORAGE_IMAGE),
			b(4, vk::DescriptorType::STORAGE_IMAGE),
		];
		let bloom_layout = match unsafe {
			device.create_descriptor_set_layout(
				&(vk::DescriptorSetLayoutCreateInfo::new()
					.set_bindings(&bloom_bindings)
					.map_err(Error::from)?),
				None,
			)
		} {
			Ok(l) => l,
			Err(s) => {
				unsafe {
					device.destroy_descriptor_set_layout(fx_layout, None)?;
					device.destroy_sampler(sampler, None)?;
				}
				return Err(Error::backend_failure(
					"Vulkan",
					"post-compute bloom layout",
					s,
				));
			}
		};
		let hdr_mips_bindings = [
			b(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
			b(1, vk::DescriptorType::STORAGE_IMAGE),
			b(2, vk::DescriptorType::STORAGE_IMAGE),
			b(3, vk::DescriptorType::STORAGE_IMAGE),
			b(4, vk::DescriptorType::STORAGE_IMAGE),
		];
		let hdr_mips_layout = match unsafe {
			device.create_descriptor_set_layout(
				&(vk::DescriptorSetLayoutCreateInfo::new()
					.set_bindings(&hdr_mips_bindings)
					.map_err(Error::from)?),
				None,
			)
		} {
			Ok(l) => l,
			Err(s) => {
				unsafe {
					device.destroy_descriptor_set_layout(bloom_layout, None)?;
					device.destroy_descriptor_set_layout(fx_layout, None)?;
					device.destroy_sampler(sampler, None)?;
				}
				return Err(Error::backend_failure(
					"Vulkan",
					"post-compute hdr-mips layout",
					s,
				));
			}
		};
		let bloom_count = set_count * 7;
		let pool_sizes = [
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_descriptor_count(set_count * 2 + bloom_count),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_descriptor_count(set_count * 5),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(set_count * 3 + bloom_count),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_descriptor_count(set_count * 12 + bloom_count * 3),
		];
		let total_sets = set_count * 2 + bloom_count;
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(total_sets)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(s) => {
					unsafe {
						device.destroy_descriptor_set_layout(hdr_mips_layout, None)?;
						device.destroy_descriptor_set_layout(bloom_layout, None)?;
						device.destroy_descriptor_set_layout(fx_layout, None)?;
						device.destroy_sampler(sampler, None)?;
					}
					return Err(Error::backend_failure(
						"Vulkan",
						"post-compute descriptor pool",
						s,
					));
				}
			};
		let mut layouts = Vec::with_capacity(total_sets as usize);
		layouts.resize(set_count as usize, fx_layout);
		layouts.resize((set_count * 2) as usize, hdr_mips_layout);
		layouts.resize(total_sets as usize, bloom_layout);
		let alloc_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut sets = vec![vk::DescriptorSet::default(); layouts.len()];
		if let Err(s) = unsafe { device.allocate_descriptor_sets(&alloc_info, &mut sets) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_descriptor_set_layout(hdr_mips_layout, None)?;
				device.destroy_descriptor_set_layout(bloom_layout, None)?;
				device.destroy_descriptor_set_layout(fx_layout, None)?;
				device.destroy_sampler(sampler, None)?;
			}
			return Err(Error::backend_failure(
				"Vulkan",
				"post-compute descriptor alloc",
				s,
			));
		}
		let mut rest = sets.split_off(set_count as usize);
		let bloom_flat = rest.split_off(set_count as usize);
		let bloom_sets = bloom_flat.as_chunks::<7>().0.to_vec();
		Ok(Self {
			device,
			pool,
			sampler,
			fx_layout,
			bloom_layout,
			hdr_mips_layout,
			fx_sets: sets,
			hdr_mips_sets: rest,
			bloom_sets,
		})
	}

	#[allow(clippy::too_many_arguments)]
	pub(crate) fn write_fx(
		&self,
		slot_index: usize,
		hdr_sample: vk::ImageView,
		scene_depth: vk::ImageView,
		hiz_sample: vk::ImageView,
		gbuffer: [vk::ImageView; 2],
		translucent_depth: vk::ImageView,
		exposure_state: vk::Buffer,
		storage_views: [vk::ImageView; 8],
		tile_indirect: vk::Buffer,
		active_tiles: vk::Buffer,
		active_tiles_bytes: u64,
	) -> Result<vk::DescriptorSet> {
		let set = *self
			.fx_sets
			.get(slot_index)
			.ok_or_else(|| Error::internal("post-compute fx set index out of range"))?;
		let hdr_info = vk::DescriptorImageInfo::new()
			.set_sampler(self.sampler)
			.set_image_view(hdr_sample)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let depth_info = vk::DescriptorImageInfo::new()
			.set_image_view(scene_depth)
			.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
		let hiz_info = vk::DescriptorImageInfo::new()
			.set_image_view(hiz_sample)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let gb0_info = vk::DescriptorImageInfo::new()
			.set_image_view(gbuffer[0])
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let gb1_info = vk::DescriptorImageInfo::new()
			.set_image_view(gbuffer[1])
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let trans_info = vk::DescriptorImageInfo::new()
			.set_image_view(translucent_depth)
			.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
		let exp_info = vk::DescriptorBufferInfo::new()
			.set_buffer(exposure_state)
			.set_range(32);
		let indirect_info = vk::DescriptorBufferInfo::new()
			.set_buffer(tile_indirect)
			.set_range(32);
		let tiles_info = vk::DescriptorBufferInfo::new()
			.set_buffer(active_tiles)
			.set_range(active_tiles_bytes);
		let storage_infos = storage_views.map(|v| {
			vk::DescriptorImageInfo::new()
				.set_image_view(v)
				.set_image_layout(vk::ImageLayout::GENERAL)
		});
		let mut writes = Vec::with_capacity(17);
		writes.push(
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_image_info(std::slice::from_ref(&hdr_info))
				.map_err(Error::from)?,
		);
		for (binding, info) in [
			(1, &depth_info),
			(2, &hiz_info),
			(3, &gb0_info),
			(4, &gb1_info),
			(5, &trans_info),
		] {
			writes.push(
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(binding)
					.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
					.set_image_info(std::slice::from_ref(info))
					.map_err(Error::from)?,
			);
		}
		writes.push(
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(6)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&exp_info))
				.map_err(Error::from)?,
		);
		for (i, info) in storage_infos.iter().enumerate() {
			writes.push(
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(7 + i as u32)
					.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
					.set_image_info(std::slice::from_ref(info))
					.map_err(Error::from)?,
			);
		}
		writes.push(
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(15)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&indirect_info))
				.map_err(Error::from)?,
		);
		writes.push(
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(16)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&tiles_info))
				.map_err(Error::from)?,
		);
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(set)
	}

	pub(crate) fn write_hdr_mips(
		&self,
		slot_index: usize,
		src_mip0: vk::ImageView,
		dst_mips: [vk::ImageView; 4],
	) -> Result<vk::DescriptorSet> {
		let set = *self
			.hdr_mips_sets
			.get(slot_index)
			.ok_or_else(|| Error::internal("post-compute hdr-mips set index out of range"))?;
		let src_info = vk::DescriptorImageInfo::new()
			.set_sampler(self.sampler)
			.set_image_view(src_mip0)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let dst_infos = dst_mips.map(|v| {
			vk::DescriptorImageInfo::new()
				.set_image_view(v)
				.set_image_layout(vk::ImageLayout::GENERAL)
		});
		let writes = [
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_image_info(std::slice::from_ref(&src_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&dst_infos[0]))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(2)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&dst_infos[1]))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(3)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&dst_infos[2]))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(4)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&dst_infos[3]))
				.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(set)
	}

	pub(crate) fn write_bloom_step(
		&self,
		slot_index: usize,
		step_index: usize,
		src_view: vk::ImageView,
		dst_view: vk::ImageView,
		extra_dst: [vk::ImageView; 2],
		exposure_state: vk::Buffer,
	) -> Result<vk::DescriptorSet> {
		let set = *self
			.bloom_sets
			.get(slot_index)
			.and_then(|s| s.get(step_index))
			.ok_or_else(|| Error::internal("post-compute bloom set index out of range"))?;
		let src_info = vk::DescriptorImageInfo::new()
			.set_sampler(self.sampler)
			.set_image_view(src_view)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let dst_info = vk::DescriptorImageInfo::new()
			.set_image_view(dst_view)
			.set_image_layout(vk::ImageLayout::GENERAL);
		let extra_info_0 = vk::DescriptorImageInfo::new()
			.set_image_view(extra_dst[0])
			.set_image_layout(vk::ImageLayout::GENERAL);
		let extra_info_1 = vk::DescriptorImageInfo::new()
			.set_image_view(extra_dst[1])
			.set_image_layout(vk::ImageLayout::GENERAL);
		let exp_info = vk::DescriptorBufferInfo::new()
			.set_buffer(exposure_state)
			.set_range(32);
		let writes = [
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_image_info(std::slice::from_ref(&src_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&dst_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(2)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&exp_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(3)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&extra_info_0))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(4)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&extra_info_1))
				.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(set)
	}
}

impl Drop for ScenePostComputeDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self
				.device
				.destroy_descriptor_set_layout(self.hdr_mips_layout, None);
			let _ = self
				.device
				.destroy_descriptor_set_layout(self.bloom_layout, None);
			let _ = self
				.device
				.destroy_descriptor_set_layout(self.fx_layout, None);
			let _ = self.device.destroy_sampler(self.sampler, None);
		}
	}
}

/// All 7 compute pipelines backing HDR mip SPD and the split post-processing pipeline.
pub(crate) struct ScenePostComputePipelines {
	pub(crate) hdr_mips: super::ComputePipeline,
	pub(crate) sun_occ: super::ComputePipeline,
	pub(crate) bloom: super::ComputePipeline,
	pub(crate) ss_lighting: super::ComputePipeline,
	pub(crate) ss_blur: super::ComputePipeline,
	pub(crate) ssr: super::ComputePipeline,
	pub(crate) dof: super::ComputePipeline,
}

/// Per-slot descriptor arena for `scene_light_grid.comp.slang` (Wave 3B):
/// binding 0 = `ClusteredLight[]`, binding 1 = `cluster_grid[]`, binding 2 = `cluster_indices[]`.
pub(crate) struct SceneLightGridDescriptors {
	device: std::sync::Arc<vk::Device>,
	pub(crate) layout: vk::DescriptorSetLayout,
	pool: vk::DescriptorPool,
	sets: Vec<vk::DescriptorSet>,
}

impl SceneLightGridDescriptors {
	pub(in crate::runtime) fn new(
		device: std::sync::Arc<vk::Device>,
		set_count: u32,
	) -> Result<Self> {
		let b = |binding| {
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(binding)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT)
		};
		let bindings = [b(0), b(1), b(2)];
		let layout = unsafe {
			device.create_descriptor_set_layout(
				&(vk::DescriptorSetLayoutCreateInfo::new()
					.set_bindings(&bindings)
					.map_err(Error::from)?),
				None,
			)
		}
		.map_err(|s| Error::backend_failure("Vulkan", "light-grid descriptor layout", s))?;
		let pool_sizes = [vk::DescriptorPoolSize::new()
			.set_type(vk::DescriptorType::STORAGE_BUFFER)
			.set_descriptor_count(set_count.saturating_mul(3))];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(set_count)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(s) => {
					unsafe { device.destroy_descriptor_set_layout(layout, None) }?;
					return Err(Error::backend_failure(
						"Vulkan",
						"light-grid descriptor pool",
						s,
					));
				}
			};
		let layouts = vec![layout; set_count as usize];
		let alloc_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut sets = vec![vk::DescriptorSet::default(); layouts.len()];
		if let Err(s) = unsafe { device.allocate_descriptor_sets(&alloc_info, &mut sets) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_descriptor_set_layout(layout, None)?;
			}
			return Err(Error::backend_failure(
				"Vulkan",
				"light-grid descriptor alloc",
				s,
			));
		}
		Ok(Self {
			device,
			layout,
			pool,
			sets,
		})
	}

	#[allow(clippy::too_many_arguments)]
	pub(crate) fn write_slot(
		&self,
		slot_index: usize,
		lights_buffer: vk::Buffer,
		lights_size: u64,
		grid_buffer: vk::Buffer,
		grid_size: u64,
		indices_buffer: vk::Buffer,
		indices_size: u64,
	) -> Result<vk::DescriptorSet> {
		let set = *self
			.sets
			.get(slot_index)
			.ok_or_else(|| Error::internal("light-grid descriptor slot index out of range"))?;
		let lights_info = vk::DescriptorBufferInfo::new()
			.set_buffer(lights_buffer)
			.set_range(lights_size);
		let grid_info = vk::DescriptorBufferInfo::new()
			.set_buffer(grid_buffer)
			.set_range(grid_size);
		let indices_info = vk::DescriptorBufferInfo::new()
			.set_buffer(indices_buffer)
			.set_range(indices_size);
		let writes = [
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&lights_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(1)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&grid_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(2)
				.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_buffer_info(std::slice::from_ref(&indices_info))
				.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(set)
	}
}

impl Drop for SceneLightGridDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_descriptor_set_layout(self.layout, None);
		}
	}
}

/// Per-slot descriptor arena for `scene_temporal.comp.slang` (Wave 4A):
/// bindings 0..4 = current SAMPLED_IMAGE (depth, ss, ssr_add, ssr_rep),
/// bindings 4..8 = previous history COMBINED_IMAGE_SAMPLER,
/// bindings 8..12 = current output history STORAGE_IMAGE.
pub(crate) struct SceneTemporalDescriptors {
	device: std::sync::Arc<vk::Device>,
	pub(crate) layout: vk::DescriptorSetLayout,
	pool: vk::DescriptorPool,
	sampler: vk::Sampler,
	sets: Vec<vk::DescriptorSet>,
}

impl SceneTemporalDescriptors {
	pub(in crate::runtime) fn new(
		device: std::sync::Arc<vk::Device>,
		set_count: u32,
	) -> Result<Self> {
		let b = |binding, ty| {
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(binding)
				.set_descriptor_type(ty)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT)
		};
		let bindings = [
			b(0, vk::DescriptorType::SAMPLED_IMAGE),
			b(1, vk::DescriptorType::SAMPLED_IMAGE),
			b(2, vk::DescriptorType::SAMPLED_IMAGE),
			b(3, vk::DescriptorType::SAMPLED_IMAGE),
			b(4, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
			b(5, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
			b(6, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
			b(7, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
			b(8, vk::DescriptorType::STORAGE_IMAGE),
			b(9, vk::DescriptorType::STORAGE_IMAGE),
			b(10, vk::DescriptorType::STORAGE_IMAGE),
			b(11, vk::DescriptorType::STORAGE_IMAGE),
			b(12, vk::DescriptorType::SAMPLED_IMAGE),
		];
		let layout = unsafe {
			device.create_descriptor_set_layout(
				&(vk::DescriptorSetLayoutCreateInfo::new()
					.set_bindings(&bindings)
					.map_err(Error::from)?),
				None,
			)
		}
		.map_err(|s| Error::backend_failure("Vulkan", "temporal descriptor layout", s))?;
		let sampler_info = vk::SamplerCreateInfo::new()
			.set_mag_filter(vk::Filter::LINEAR)
			.set_min_filter(vk::Filter::LINEAR)
			.set_mipmap_mode(vk::SamplerMipmapMode::NEAREST)
			.set_address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_max_lod(0.0);
		let sampler = match unsafe { device.create_sampler(&sampler_info, None) } {
			Ok(s) => s,
			Err(s) => {
				unsafe { device.destroy_descriptor_set_layout(layout, None) }?;
				return Err(Error::backend_failure("Vulkan", "temporal sampler", s));
			}
		};
		let pool_sizes = [
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_descriptor_count(set_count.saturating_mul(5)),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_descriptor_count(set_count.saturating_mul(4)),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_descriptor_count(set_count.saturating_mul(4)),
		];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(set_count)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(s) => {
					unsafe {
						device.destroy_sampler(sampler, None)?;
						device.destroy_descriptor_set_layout(layout, None)?;
					}
					return Err(Error::backend_failure(
						"Vulkan",
						"temporal descriptor pool",
						s,
					));
				}
			};
		let layouts = vec![layout; set_count as usize];
		let alloc_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut sets = vec![vk::DescriptorSet::default(); layouts.len()];
		if let Err(s) = unsafe { device.allocate_descriptor_sets(&alloc_info, &mut sets) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_sampler(sampler, None)?;
				device.destroy_descriptor_set_layout(layout, None)?;
			}
			return Err(Error::backend_failure(
				"Vulkan",
				"temporal descriptor alloc",
				s,
			));
		}
		Ok(Self {
			device,
			layout,
			pool,
			sampler,
			sets,
		})
	}

	#[allow(clippy::too_many_arguments)]
	pub(crate) fn write_slot(
		&self,
		slot_index: usize,
		scene_depth: vk::ImageView,
		cur_fx: [vk::ImageView; 3],
		prev_views: [vk::ImageView; 4],
		out_views: [vk::ImageView; 4],
		motion_vectors: vk::ImageView,
	) -> Result<vk::DescriptorSet> {
		let set = *self
			.sets
			.get(slot_index)
			.ok_or_else(|| Error::internal("temporal descriptor slot index out of range"))?;
		let depth_info = vk::DescriptorImageInfo::new()
			.set_image_view(scene_depth)
			.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
		let cur_infos = cur_fx.map(|v| {
			vk::DescriptorImageInfo::new()
				.set_image_view(v)
				.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
		});
		let prev_infos = prev_views.map(|v| {
			vk::DescriptorImageInfo::new()
				.set_sampler(self.sampler)
				.set_image_view(v)
				.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
		});
		let out_infos = out_views.map(|v| {
			vk::DescriptorImageInfo::new()
				.set_image_view(v)
				.set_image_layout(vk::ImageLayout::GENERAL)
		});
		let mv_info = vk::DescriptorImageInfo::new()
			.set_image_view(motion_vectors)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let mut writes = Vec::with_capacity(13);
		writes.push(
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_image_info(std::slice::from_ref(&depth_info))
				.map_err(Error::from)?,
		);
		for (i, info) in cur_infos.iter().enumerate() {
			writes.push(
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(1 + i as u32)
					.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
					.set_image_info(std::slice::from_ref(info))
					.map_err(Error::from)?,
			);
		}
		for (i, info) in prev_infos.iter().enumerate() {
			writes.push(
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(4 + i as u32)
					.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
					.set_image_info(std::slice::from_ref(info))
					.map_err(Error::from)?,
			);
		}
		for (i, info) in out_infos.iter().enumerate() {
			writes.push(
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(8 + i as u32)
					.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
					.set_image_info(std::slice::from_ref(info))
					.map_err(Error::from)?,
			);
		}
		writes.push(
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(12)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_image_info(std::slice::from_ref(&mv_info))
				.map_err(Error::from)?,
		);
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(set)
	}
}

impl Drop for SceneTemporalDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_sampler(self.sampler, None);
			let _ = self.device.destroy_descriptor_set_layout(self.layout, None);
		}
	}
}

/// Per-slot descriptor arena for full-res Halton-jittered TAA (`scene_taa.comp.slang`).
pub(crate) struct SceneTaaDescriptors {
	device: std::sync::Arc<vk::Device>,
	pub(crate) layout: vk::DescriptorSetLayout,
	pool: vk::DescriptorPool,
	sampler: vk::Sampler,
	sets: Vec<vk::DescriptorSet>,
}

impl SceneTaaDescriptors {
	pub(in crate::runtime) fn new(
		device: std::sync::Arc<vk::Device>,
		set_count: u32,
	) -> Result<Self> {
		let b = |binding, ty| {
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(binding)
				.set_descriptor_type(ty)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT)
		};
		let bindings = [
			b(0, vk::DescriptorType::SAMPLED_IMAGE),
			b(1, vk::DescriptorType::SAMPLED_IMAGE),
			b(2, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
			b(3, vk::DescriptorType::STORAGE_IMAGE),
			b(4, vk::DescriptorType::STORAGE_IMAGE),
			b(5, vk::DescriptorType::SAMPLED_IMAGE),
		];
		let layout = unsafe {
			device.create_descriptor_set_layout(
				&(vk::DescriptorSetLayoutCreateInfo::new()
					.set_bindings(&bindings)
					.map_err(Error::from)?),
				None,
			)
		}
		.map_err(|s| Error::backend_failure("Vulkan", "TAA descriptor layout", s))?;
		let sampler_info = vk::SamplerCreateInfo::new()
			.set_mag_filter(vk::Filter::LINEAR)
			.set_min_filter(vk::Filter::LINEAR)
			.set_mipmap_mode(vk::SamplerMipmapMode::NEAREST)
			.set_address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
			.set_max_lod(0.0);
		let sampler = match unsafe { device.create_sampler(&sampler_info, None) } {
			Ok(s) => s,
			Err(s) => {
				unsafe { device.destroy_descriptor_set_layout(layout, None) }?;
				return Err(Error::backend_failure("Vulkan", "TAA sampler", s));
			}
		};
		let pool_sizes = [
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_descriptor_count(set_count.saturating_mul(3)),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_descriptor_count(set_count),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_descriptor_count(set_count.saturating_mul(2)),
		];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(set_count)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(s) => {
					unsafe {
						device.destroy_sampler(sampler, None)?;
						device.destroy_descriptor_set_layout(layout, None)?;
					}
					return Err(Error::backend_failure("Vulkan", "TAA descriptor pool", s));
				}
			};
		let layouts = vec![layout; set_count as usize];
		let alloc_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut sets = vec![vk::DescriptorSet::default(); layouts.len()];
		if let Err(s) = unsafe { device.allocate_descriptor_sets(&alloc_info, &mut sets) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_sampler(sampler, None)?;
				device.destroy_descriptor_set_layout(layout, None)?;
			}
			return Err(Error::backend_failure("Vulkan", "TAA descriptor alloc", s));
		}
		Ok(Self {
			device,
			layout,
			pool,
			sampler,
			sets,
		})
	}

	#[allow(clippy::too_many_arguments)]
	pub(crate) fn write_slot(
		&self,
		slot_index: usize,
		cur_color: vk::ImageView,
		scene_depth: vk::ImageView,
		prev_history: vk::ImageView,
		out_history: vk::ImageView,
		out_color: vk::ImageView,
		motion_vectors: vk::ImageView,
	) -> Result<vk::DescriptorSet> {
		let set = *self
			.sets
			.get(slot_index)
			.ok_or_else(|| Error::internal("TAA descriptor slot index out of range"))?;
		let cur_info = vk::DescriptorImageInfo::new()
			.set_image_view(cur_color)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let depth_info = vk::DescriptorImageInfo::new()
			.set_image_view(scene_depth)
			.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
		let prev_info = vk::DescriptorImageInfo::new()
			.set_sampler(self.sampler)
			.set_image_view(prev_history)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let out_hist_info = vk::DescriptorImageInfo::new()
			.set_image_view(out_history)
			.set_image_layout(vk::ImageLayout::GENERAL);
		let out_col_info = vk::DescriptorImageInfo::new()
			.set_image_view(out_color)
			.set_image_layout(vk::ImageLayout::GENERAL);
		let mv_info = vk::DescriptorImageInfo::new()
			.set_image_view(motion_vectors)
			.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
		let writes = [
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(0)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_image_info(std::slice::from_ref(&cur_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(1)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_image_info(std::slice::from_ref(&depth_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(2)
				.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
				.set_image_info(std::slice::from_ref(&prev_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(3)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&out_hist_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(4)
				.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_image_info(std::slice::from_ref(&out_col_info))
				.map_err(Error::from)?,
			vk::WriteDescriptorSet::new()
				.set_dst_set(set)
				.set_dst_binding(5)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_image_info(std::slice::from_ref(&mv_info))
				.map_err(Error::from)?,
		];
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(set)
	}
}

impl Drop for SceneTaaDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_sampler(self.sampler, None);
			let _ = self.device.destroy_descriptor_set_layout(self.layout, None);
		}
	}
}

/// 4-slot descriptor ring (2 ping-pong sets per slot) for async GPU World GI
/// probe baking (`scene_gi_probes.comp.slang`).
pub(crate) struct SceneGiProbesDescriptors {
	device: std::sync::Arc<vk::Device>,
	pub(crate) layout: vk::DescriptorSetLayout,
	pool: vk::DescriptorPool,
	sets: [[vk::DescriptorSet; 2]; 4],
	in_flight: [Option<crate::Event>; 4],
	next_slot: usize,
}

impl SceneGiProbesDescriptors {
	pub(in crate::runtime) fn new(device: std::sync::Arc<vk::Device>) -> Result<Self> {
		let b = |binding, ty| {
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(binding)
				.set_descriptor_type(ty)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT)
		};
		let bindings = [
			b(0, vk::DescriptorType::UNIFORM_BUFFER),
			b(1, vk::DescriptorType::STORAGE_BUFFER),
			b(2, vk::DescriptorType::STORAGE_BUFFER),
			b(3, vk::DescriptorType::STORAGE_BUFFER),
			b(4, vk::DescriptorType::STORAGE_BUFFER),
			b(5, vk::DescriptorType::STORAGE_BUFFER),
			b(6, vk::DescriptorType::STORAGE_BUFFER),
			b(7, vk::DescriptorType::STORAGE_IMAGE),
			b(8, vk::DescriptorType::STORAGE_IMAGE),
			b(9, vk::DescriptorType::STORAGE_IMAGE),
		];
		let layout = unsafe {
			device.create_descriptor_set_layout(
				&(vk::DescriptorSetLayoutCreateInfo::new()
					.set_bindings(&bindings)
					.map_err(Error::from)?),
				None,
			)
		}
		.map_err(|s| Error::backend_failure("Vulkan", "gi-probes descriptor layout", s))?;
		let total_sets = 8u32;
		let pool_sizes = [
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::UNIFORM_BUFFER)
				.set_descriptor_count(total_sets),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::STORAGE_BUFFER)
				.set_descriptor_count(total_sets * 6),
			vk::DescriptorPoolSize::new()
				.set_type(vk::DescriptorType::STORAGE_IMAGE)
				.set_descriptor_count(total_sets * 3),
		];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(total_sets)
			.set_pool_sizes(&pool_sizes);
		let pool =
			match unsafe { device.create_descriptor_pool(&(pool_info).map_err(Error::from)?, None) } {
				Ok(p) => p,
				Err(s) => {
					unsafe { device.destroy_descriptor_set_layout(layout, None) }?;
					return Err(Error::backend_failure(
						"Vulkan",
						"gi-probes descriptor pool",
						s,
					));
				}
			};
		let layouts = [layout; 8];
		let alloc_info = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(pool)
			.set_set_layouts(&layouts)
			.map_err(Error::from)?;
		let mut flat = [vk::DescriptorSet::default(); 8];
		if let Err(s) = unsafe { device.allocate_descriptor_sets(&alloc_info, &mut flat) } {
			unsafe {
				device.destroy_descriptor_pool(pool, None)?;
				device.destroy_descriptor_set_layout(layout, None)?;
			}
			return Err(Error::backend_failure(
				"Vulkan",
				"gi-probes descriptor alloc",
				s,
			));
		}
		let sets = [
			[flat[0], flat[1]],
			[flat[2], flat[3]],
			[flat[4], flat[5]],
			[flat[6], flat[7]],
		];
		Ok(Self {
			device,
			layout,
			pool,
			sets,
			in_flight: [const { None }; 4],
			next_slot: 0,
		})
	}

	pub(crate) fn acquire_slot(&mut self) -> Result<usize> {
		let slot = self.next_slot;
		if let Some(event) = self.in_flight[slot].take()
			&& !event.is_complete()?
		{
			event.wait()?;
		}
		self.next_slot = (slot + 1) % 4;
		Ok(slot)
	}

	pub(crate) fn mark_in_flight(&mut self, slot: usize, event: crate::Event) {
		self.in_flight[slot] = Some(event);
	}

	#[allow(clippy::too_many_arguments)]
	pub(crate) fn write_pair(
		&self,
		slot: usize,
		params_ubo: vk::Buffer,
		params_size: u64,
		bvh_nodes: vk::Buffer,
		bvh_indices: vk::Buffer,
		bvh_tris: vk::Buffer,
		env_sh: (vk::Buffer, u64),
		ray_hits: vk::Buffer,
		face_weights: vk::Buffer,
		atlas_out: vk::ImageView,
		atlas_a: vk::ImageView,
		atlas_b: vk::ImageView,
	) -> Result<[vk::DescriptorSet; 2]> {
		let pair = self.sets[slot];
		let ubo_info = vk::DescriptorBufferInfo::new()
			.set_buffer(params_ubo)
			.set_range(params_size);
		let nodes_info = vk::DescriptorBufferInfo::new()
			.set_buffer(bvh_nodes)
			.set_range(vk::WHOLE_SIZE);
		let idx_info = vk::DescriptorBufferInfo::new()
			.set_buffer(bvh_indices)
			.set_range(vk::WHOLE_SIZE);
		let tris_info = vk::DescriptorBufferInfo::new()
			.set_buffer(bvh_tris)
			.set_range(vk::WHOLE_SIZE);
		let sh_info = vk::DescriptorBufferInfo::new()
			.set_buffer(env_sh.0)
			.set_offset(env_sh.1)
			.set_range(ENV_SH_RESULT_SIZE);
		let rays_info = vk::DescriptorBufferInfo::new()
			.set_buffer(ray_hits)
			.set_range(vk::WHOLE_SIZE);
		let fw_info = vk::DescriptorBufferInfo::new()
			.set_buffer(face_weights)
			.set_range(vk::WHOLE_SIZE);
		let out_info = vk::DescriptorImageInfo::new()
			.set_image_view(atlas_out)
			.set_image_layout(vk::ImageLayout::GENERAL);
		let a_info = vk::DescriptorImageInfo::new()
			.set_image_view(atlas_a)
			.set_image_layout(vk::ImageLayout::GENERAL);
		let b_info = vk::DescriptorImageInfo::new()
			.set_image_view(atlas_b)
			.set_image_layout(vk::ImageLayout::GENERAL);

		let mut writes = Vec::with_capacity(20);
		for (p_idx, &set) in pair.iter().enumerate() {
			let (prev_info, next_info) = if p_idx == 0 {
				(&a_info, &b_info)
			} else {
				(&b_info, &a_info)
			};
			writes.push(
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(0)
					.set_descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
					.set_buffer_info(std::slice::from_ref(&ubo_info))
					.map_err(Error::from)?,
			);
			for (binding, info) in [
				(1, &nodes_info),
				(2, &idx_info),
				(3, &tris_info),
				(4, &sh_info),
				(5, &rays_info),
				(6, &fw_info),
			] {
				writes.push(
					vk::WriteDescriptorSet::new()
						.set_dst_set(set)
						.set_dst_binding(binding)
						.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
						.set_buffer_info(std::slice::from_ref(info))
						.map_err(Error::from)?,
				);
			}
			for (binding, info) in [(7, &out_info), (8, prev_info), (9, next_info)] {
				writes.push(
					vk::WriteDescriptorSet::new()
						.set_dst_set(set)
						.set_dst_binding(binding)
						.set_descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
						.set_image_info(std::slice::from_ref(info))
						.map_err(Error::from)?,
				);
			}
		}
		unsafe { self.device.update_descriptor_sets(&writes, &[]) }?;
		Ok(pair)
	}
}

impl Drop for SceneGiProbesDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_descriptor_set_layout(self.layout, None);
		}
	}
}
