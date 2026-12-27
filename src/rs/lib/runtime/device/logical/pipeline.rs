use crate::{Error, Result, runtime::dna::kernel::ShaderArtifact};

use super::super::physical::DeviceLimits;

/// Custom pipeline families — render passes in [`render`], UI raster
/// families in [`ui`]. The generic descriptor-driven builder lives in this
/// module; each family only declares what differs.
pub(crate) mod render;
pub(crate) mod ui;

pub(crate) const SURFACE_INSTANCE_STRIDE: usize = 96;
pub(crate) const OVERLAY_VERTEX_STRIDE: usize = 36;
pub(crate) const OVERLAY_INSTANCE_STRIDE: usize = 80;

// ── Graphics pipeline descriptors ────────────────────────────────────────────

/// Push-constant block contract for an owned pipeline layout.
#[derive(Clone, Copy)]
pub(crate) struct GraphicsPush {
	/// Block size in bytes; validated against the device limit when the
	/// caller supplies one.
	pub(crate) size: u32,
	/// Stages that read the block.
	pub(crate) stages: vk::ShaderStageFlagBits,
}

/// Where a graphics pipeline's layout comes from.
#[derive(Clone)]
pub(crate) enum GraphicsLayoutSource {
	/// Create and own a layout from descriptor set layouts and a push block.
	Owned {
		/// Descriptor set layouts in set order (empty for push-only layouts).
		set_layouts: Vec<vk::DescriptorSetLayout>,
		/// Push-constant block contract.
		push: GraphicsPush,
	},
	/// Borrow a caller-owned layout; the pipeline never destroys it. Used by
	/// the Surface transparent pass (shares the opaque layout) and by every
	/// UI raster family (shares the compositor's per-heap layouts).
	External(vk::PipelineLayout),
}

/// Vertex-fetch configuration for a graphics pipeline.
#[derive(Clone, Copy)]
pub(crate) enum GraphicsVertexInput {
	/// MeshVertex, all four attributes: position(0,f3,off0), normal(1,f3,off12),
	/// uv(2,f2,off24), color(3,f4,off32) — packed stride 56.
	MeshVertex,
	/// Surface vertex with secondary UVs and a per-instance affine/normal binding.
	SurfaceVertex,
	/// Instanced 3D viewport overlay vertex (position, normal, bary) + per-instance
	/// transform & color binding.
	OverlayInstanced,
	/// Per-object rigid & GPU-skinned motion vector vertex input:
	/// binding 0 = cur_pos (stride 56), binding 1 = prev_pos (stride 56),
	/// binding 2 = cur_world[3xvec4] (stride 96, INSTANCE),
	/// binding 3 = prev_world[3xvec4] (stride 96, INSTANCE).
	VelocityInstanced,
	/// Vertex-color lit variant: position(0,f3,off0), normal(1,f3,off12),
	/// color(2,f4,off32) — packed stride 56. The lit shader skips uv attributes
	/// and reads vertex color at location 2.
	MeshVertexLit,
	ImGui,
	/// No vertex buffers — the vertex shader derives geometry from
	/// SV_VertexID (fullscreen triangle / instanced quads).
	Vertexless,
}

/// Depth-attachment behavior for a graphics pipeline.
#[derive(Clone, Copy)]
pub(crate) enum GraphicsDepth {
	/// No depth test or write.
	Disabled,
	/// Depth test and write with LESS compare (standard-Z shadow / simple mesh).
	WriteAndTest,
	/// Depth test and write with GREATER compare (Reverse-Z scene pass).
	WriteAndTestGreater,
	/// Depth test and write with GREATER_OR_EQUAL compare (Reverse-Z Z-prepass-compatible opaque PBR).
	WriteAndTestGeq,
	/// Depth test with GREATER compare, no write (Reverse-Z back-to-front transparent).
	TestGreaterOnly,
	/// Shade the fragment selected by a depth peel or velocity pass, leaving depth intact.
	TestEqual,
}

/// Fixed-function blend state for the single color attachment.
#[derive(Clone, Copy)]
pub(crate) enum GraphicsBlend {
	/// Blend disabled — the fragment value replaces the attachment, matching
	/// a compute path that stored into the compose image directly.
	Opaque,
	/// `src + dst * (1 - src.a)` — fragments return premultiplied alpha,
	/// reproducing the compute `uiSourceOver` result exactly.
	PremultipliedAlpha,
	/// `dst * src` — coverage masks multiply into the attachment.
	Modulate,
	/// `src + dst` — contributions accumulate into the attachment.
	Additive,
	/// `max(src, dst)` per channel — retains highest priority mask value.
	Max,
}

/// One graphics pipeline described declaratively.
///
/// Every render or UI pass reduces to this record: which shaders, where the
/// layout comes from, vertex fetch, depth behavior, blend mode, and
/// attachment formats. [`GraphicsPipeline::create`] owns all create-info
/// assembly, shader-module lifetime, and failure cleanup — passes differ only
/// in the fields of this record.
pub(crate) struct GraphicsPipelineDesc {
	/// Diagnostic name used in creation errors.
	pub(crate) name: &'static str,
	/// SPIR-V bytes for the vertex stage.
	pub(crate) vertex_spv: &'static [u8],
	/// SPIR-V bytes for the fragment stage; empty for depth-only vertex passes.
	pub(crate) fragment_spv: &'static [u8],
	/// Owned or borrowed pipeline layout.
	pub(crate) layout: GraphicsLayoutSource,
	/// Vertex-fetch state.
	pub(crate) vertex: GraphicsVertexInput,
	/// Mesh assembly before rasterization.
	pub(crate) topology: vk::PrimitiveTopology,
	/// Hardware face culling mode (`NONE` or `BACK_BIT`).
	pub(crate) cull_mode: vk::CullModeFlags,
	/// Depth test/write behavior.
	pub(crate) depth: GraphicsDepth,
	/// Color-attachment blend state.
	pub(crate) blend: GraphicsBlend,
	/// Primary color attachment format; `UNDEFINED` for depth-only passes.
	pub(crate) color_format: vk::Format,
	/// Optional second color attachment format (e.g. G-buffer MRT); `UNDEFINED`
	/// for single-color and depth-only passes.
	pub(crate) secondary_color_format: vk::Format,
	/// Optional third color attachment format (e.g. HDR + G-buffer MRT);
	/// `UNDEFINED` for 0-, 1-, and 2-color passes.
	pub(crate) tertiary_color_format: vk::Format,
	/// Depth attachment format; `UNDEFINED` when the pass has no depth target.
	pub(crate) depth_format: vk::Format,
	pub(crate) samples: vk::SampleCountFlags,
}

// ── Graphics pipeline ─────────────────────────────────────────────────────────

/// Owned graphics pipeline created from a [`GraphicsPipelineDesc`].
///
/// Holds the pipeline handle and its layout. A borrowed layout
/// ([`GraphicsLayoutSource::External`]) is retained for binding but never
/// destroyed with the pipeline; an owned layout retires in `Drop`.
///
/// Uses Vulkan 1.3 dynamic rendering (no render-pass object), dynamic
/// viewport and scissor, triangle-list assembly, fill rasterization with no
/// culling, and one color attachment.
pub(crate) struct GraphicsPipeline {
	handle: vk::Pipeline,
	layout: vk::PipelineLayout,
	owns_layout: bool,
	device: std::sync::Arc<vk::Device>,
}

impl GraphicsPipeline {
	/// Create a graphics pipeline described by `desc`.
	///
	/// `max_push_constants_size`, when supplied, is validated against the push
	/// block of an owned layout; borrowed layouts carry their owner's contract.
	///
	/// # Errors
	///
	/// Returns an error when the device push-constant limit is too small for
	/// an owned layout, when the SPIR-V blobs are malformed, or when layout,
	/// shader-module, or pipeline creation fails.
	pub(crate) fn create(
		device: &std::sync::Arc<vk::Device>,
		max_push_constants_size: Option<u32>,
		cache: vk::PipelineCache,
		desc: &GraphicsPipelineDesc,
	) -> Result<Self> {
		let vert_words = decode_spirv_bytes(desc.vertex_spv)?;
		let frag_words = if desc.fragment_spv.is_empty() {
			None
		} else {
			Some(decode_spirv_bytes(desc.fragment_spv)?)
		};
		Self::create_with_words(
			device,
			max_push_constants_size,
			cache,
			desc,
			&vert_words,
			frag_words.as_deref(),
			false,
		)
	}

	/// Create a graphics pipeline with full per-sample shading (`sampleShadingEnable`,
	/// `minSampleShading = 1.0`) when `desc.samples > 1`, ensuring `FragCoord.z`
	/// matches hardware MSAA sample depths across drivers.
	pub(crate) fn create_sample_shaded(
		device: &std::sync::Arc<vk::Device>,
		max_push_constants_size: Option<u32>,
		cache: vk::PipelineCache,
		desc: &GraphicsPipelineDesc,
	) -> Result<Self> {
		let vert_words = decode_spirv_bytes(desc.vertex_spv)?;
		let frag_words = if desc.fragment_spv.is_empty() {
			None
		} else {
			Some(decode_spirv_bytes(desc.fragment_spv)?)
		};
		Self::create_with_words(
			device,
			max_push_constants_size,
			cache,
			desc,
			&vert_words,
			frag_words.as_deref(),
			desc.samples != vk::SampleCountFlagBits::_1_BIT,
		)
	}

	/// Create a graphics pipeline using `desc`'s vertex stage and layout/render
	/// state with caller-supplied JIT-specialized fragment SPIR-V `fragment_words`.
	pub(crate) fn create_with_fragment_words(
		device: &std::sync::Arc<vk::Device>,
		max_push_constants_size: Option<u32>,
		cache: vk::PipelineCache,
		desc: &GraphicsPipelineDesc,
		fragment_words: &[u32],
	) -> Result<Self> {
		let vert_words = decode_spirv_bytes(desc.vertex_spv)?;
		Self::create_with_words(
			device,
			max_push_constants_size,
			cache,
			desc,
			&vert_words,
			Some(fragment_words),
			false,
		)
	}

	fn create_with_words(
		device: &std::sync::Arc<vk::Device>,
		max_push_constants_size: Option<u32>,
		cache: vk::PipelineCache,
		desc: &GraphicsPipelineDesc,
		vert_words: &[u32],
		frag_words: Option<&[u32]>,
		sample_shading: bool,
	) -> Result<Self> {
		let (layout, owns_layout) = match &desc.layout {
			GraphicsLayoutSource::External(layout) => (*layout, false),
			GraphicsLayoutSource::Owned { set_layouts, push } => {
				if max_push_constants_size.is_some_and(|limit| push.size > limit) {
					return Err(Error::missing_capability(format!(
						"{} pipeline requires {} bytes of push constants",
						desc.name, push.size
					)));
				}
				let push_range = vk::PushConstantRange::new()
					.set_stage_flags(push.stages)
					.set_offset(0)
					.set_size(push.size);
				let layout_info = vk::PipelineLayoutCreateInfo::new()
					.set_set_layouts(set_layouts)
					.map_err(Error::from)?
					.set_push_constant_ranges(std::slice::from_ref(&push_range));
				let layout =
					unsafe { device.create_pipeline_layout(&(layout_info).map_err(Error::from)?, None) }
						.map_err(|s| {
							Error::backend_failure("Vulkan", "graphics pipeline-layout creation", s)
						})?;
				(layout, true)
			}
		};
		let release_layout = |device: &vk::Device| {
			if owns_layout {
				destroy_pipeline_layout(device, layout);
			}
		};

		let vert_module =
			create_shader_module(device, vert_words).inspect_err(|_| release_layout(device))?;
		let frag_module = match frag_words {
			Some(words) => match create_shader_module(device, words) {
				Ok(m) => Some(m),
				Err(e) => {
					unsafe { device.destroy_shader_module(vert_module, None) }?;
					release_layout(device);
					return Err(e);
				}
			},
			None => None,
		};

		let handle = match create_graphics_pipeline_handle(
			device,
			layout,
			vert_module,
			frag_module,
			desc,
			cache,
			sample_shading,
		) {
			Ok(h) => h,
			Err(e) => {
				release_layout(device);
				return Err(e);
			}
		};
		Ok(Self {
			handle,
			layout,
			owns_layout,
			device: std::sync::Arc::clone(device),
		})
	}

	pub(crate) const fn raw(&self) -> vk::Pipeline {
		self.handle
	}

	pub(crate) const fn layout(&self) -> vk::PipelineLayout {
		self.layout
	}
}

impl Drop for GraphicsPipeline {
	fn drop(&mut self) {
		destroy_pipeline(&self.device, self.handle);
		if self.owns_layout {
			destroy_pipeline_layout(&self.device, self.layout);
		}
	}
}

/// Assemble the create-info chain and create one graphics pipeline, then
/// destroy both shader modules regardless of outcome.
fn create_graphics_pipeline_handle(
	device: &vk::Device,
	layout: vk::PipelineLayout,
	vert_module: vk::ShaderModule,
	frag_module: Option<vk::ShaderModule>,
	desc: &GraphicsPipelineDesc,
	cache: vk::PipelineCache,
	sample_shading: bool,
) -> Result<vk::Pipeline> {
	let mut stages = Vec::with_capacity(2);
	stages.push(
		vk::PipelineShaderStageCreateInfo::new()
			.set_stage(vk::ShaderStageFlagBits::VERTEX_BIT)
			.set_module(vert_module)
			.set_name(c"main"),
	);
	if let Some(frag_module) = frag_module {
		stages.push(
			vk::PipelineShaderStageCreateInfo::new()
				.set_stage(vk::ShaderStageFlagBits::FRAGMENT_BIT)
				.set_module(frag_module)
				.set_name(c"main"),
		);
	}

	let attribute = |location: u32, format: vk::Format, offset: u32| {
		vk::VertexInputAttributeDescription::new()
			.set_location(location)
			.set_binding(0)
			.set_format(format)
			.set_offset(offset)
	};
	let stride = match desc.vertex {
		GraphicsVertexInput::ImGui => 20,
		GraphicsVertexInput::OverlayInstanced => OVERLAY_VERTEX_STRIDE as u32,
		_ => 56,
	};
	let binding = vk::VertexInputBindingDescription::new()
		.set_binding(0)
		.set_stride(stride)
		.set_input_rate(vk::VertexInputRate::VERTEX);
	let mut attributes: Vec<vk::VertexInputAttributeDescription> = match desc.vertex {
		GraphicsVertexInput::Vertexless => Vec::new(),
		GraphicsVertexInput::ImGui => vec![
			attribute(0, vk::Format::R32G32_SFLOAT, 0),
			attribute(1, vk::Format::R32G32_SFLOAT, 8),
			attribute(2, vk::Format::R8G8B8A8_UNORM, 16),
		],
		// position, normal, color at location 2 — the lit shader consumes no uv.
		GraphicsVertexInput::MeshVertexLit => vec![
			attribute(0, vk::Format::R32G32B32_SFLOAT, 0),
			attribute(1, vk::Format::R32G32B32_SFLOAT, 12),
			attribute(2, vk::Format::R32G32B32A32_SFLOAT, 32),
		],
		// position, normal, uv, color.
		GraphicsVertexInput::MeshVertex => vec![
			attribute(0, vk::Format::R32G32B32_SFLOAT, 0),
			attribute(1, vk::Format::R32G32B32_SFLOAT, 12),
			attribute(2, vk::Format::R32G32_SFLOAT, 24),
			attribute(3, vk::Format::R32G32B32A32_SFLOAT, 32),
		],
		// position, normal, uv0, color/tangent, uv1.
		GraphicsVertexInput::SurfaceVertex => vec![
			attribute(0, vk::Format::R32G32B32_SFLOAT, 0),
			attribute(1, vk::Format::R32G32B32_SFLOAT, 12),
			attribute(2, vk::Format::R32G32_SFLOAT, 24),
			attribute(3, vk::Format::R32G32B32A32_SFLOAT, 32),
			attribute(4, vk::Format::R32G32_SFLOAT, 48),
		],
		// position, normal, bary/color (binding 0) + 5x vec4 instance (binding 1).
		GraphicsVertexInput::OverlayInstanced => vec![
			attribute(0, vk::Format::R32G32B32_SFLOAT, 0),
			attribute(1, vk::Format::R32G32B32_SFLOAT, 12),
			attribute(2, vk::Format::R32G32B32_SFLOAT, 24),
		],
		// cur_pos (binding 0), prev_pos (binding 1), cur_world (binding 2), prev_world (binding 3).
		GraphicsVertexInput::VelocityInstanced => vec![
			attribute(0, vk::Format::R32G32B32_SFLOAT, 0),
			attribute(1, vk::Format::R32G32B32_SFLOAT, 0).set_binding(1),
		],
	};
	// Keep the six FP32 vec4 columns in the portable vertex-input limits.
	let instanced_stride = match desc.vertex {
		GraphicsVertexInput::OverlayInstanced => OVERLAY_INSTANCE_STRIDE as u32,
		_ => SURFACE_INSTANCE_STRIDE as u32,
	};
	let velocity_bindings = [
		binding,
		vk::VertexInputBindingDescription::new()
			.set_binding(1)
			.set_stride(56)
			.set_input_rate(vk::VertexInputRate::VERTEX),
		vk::VertexInputBindingDescription::new()
			.set_binding(2)
			.set_stride(SURFACE_INSTANCE_STRIDE as u32)
			.set_input_rate(vk::VertexInputRate::INSTANCE),
		vk::VertexInputBindingDescription::new()
			.set_binding(3)
			.set_stride(SURFACE_INSTANCE_STRIDE as u32)
			.set_input_rate(vk::VertexInputRate::INSTANCE),
	];
	let bindings = [
		binding,
		vk::VertexInputBindingDescription::new()
			.set_binding(1)
			.set_stride(instanced_stride)
			.set_input_rate(vk::VertexInputRate::INSTANCE),
	];
	let has_instance_binding = matches!(
		desc.vertex,
		GraphicsVertexInput::SurfaceVertex | GraphicsVertexInput::OverlayInstanced
	);
	match desc.vertex {
		GraphicsVertexInput::SurfaceVertex => {
			for column in 0..6 {
				attributes
					.push(attribute(5 + column, vk::Format::R32G32B32A32_SFLOAT, column * 16).set_binding(1));
			}
		}
		GraphicsVertexInput::OverlayInstanced => {
			for column in 0..5 {
				attributes
					.push(attribute(3 + column, vk::Format::R32G32B32A32_SFLOAT, column * 16).set_binding(1));
			}
		}
		GraphicsVertexInput::VelocityInstanced => {
			for column in 0..3 {
				attributes
					.push(attribute(2 + column, vk::Format::R32G32B32A32_SFLOAT, column * 16).set_binding(2));
			}
			for column in 0..3 {
				attributes
					.push(attribute(5 + column, vk::Format::R32G32B32A32_SFLOAT, column * 16).set_binding(3));
			}
		}
		_ => {}
	}
	let vertex_input = if attributes.is_empty() {
		vk::PipelineVertexInputStateCreateInfo::new()
	} else {
		let binding_slice: &[vk::VertexInputBindingDescription] =
			if matches!(desc.vertex, GraphicsVertexInput::VelocityInstanced) {
				&velocity_bindings
			} else {
				&bindings[..if has_instance_binding { 2 } else { 1 }]
			};
		vk::PipelineVertexInputStateCreateInfo::new()
			.set_vertex_binding_descriptions(binding_slice)
			.map_err(Error::from)?
			.set_vertex_attribute_descriptions(&attributes)
			.map_err(Error::from)?
	};

	let assembly = vk::PipelineInputAssemblyStateCreateInfo::new().set_topology(desc.topology);
	let viewport_state = vk::PipelineViewportStateCreateInfo::new()
		.set_viewport_count(1)
		.set_scissor_count(1);
	let raster = vk::PipelineRasterizationStateCreateInfo::new()
		.set_polygon_mode(vk::PolygonMode::FILL)
		.set_cull_mode(desc.cull_mode)
		.set_front_face(vk::FrontFace::COUNTER_CLOCKWISE)
		.set_line_width(1.0);
	let multisample = {
		let base =
			vk::PipelineMultisampleStateCreateInfo::new().set_rasterization_samples(desc.samples);
		if sample_shading {
			base
				.set_sample_shading_enable(u32::from(true))
				.set_min_sample_shading(1.0)
		} else {
			base
		}
	};

	let depth_stencil = match desc.depth {
		GraphicsDepth::Disabled => vk::PipelineDepthStencilStateCreateInfo::new(),
		GraphicsDepth::WriteAndTest
		| GraphicsDepth::WriteAndTestGreater
		| GraphicsDepth::WriteAndTestGeq => vk::PipelineDepthStencilStateCreateInfo::new()
			.set_depth_test_enable(u32::from(true))
			.set_depth_write_enable(u32::from(true))
			.set_depth_compare_op(match desc.depth {
				GraphicsDepth::WriteAndTestGreater => vk::CompareOp::GREATER,
				GraphicsDepth::WriteAndTestGeq => vk::CompareOp::GREATER_OR_EQUAL,
				_ => vk::CompareOp::LESS,
			})
			.set_min_depth_bounds(0.0)
			.set_max_depth_bounds(1.0),
		GraphicsDepth::TestGreaterOnly | GraphicsDepth::TestEqual => {
			vk::PipelineDepthStencilStateCreateInfo::new()
				.set_depth_test_enable(u32::from(true))
				.set_depth_write_enable(u32::from(false))
				.set_depth_compare_op(match desc.depth {
					GraphicsDepth::TestEqual => vk::CompareOp::EQUAL,
					_ => vk::CompareOp::GREATER,
				})
				.set_min_depth_bounds(0.0)
				.set_max_depth_bounds(1.0)
		}
	};

	let write_mask = vk::ColorComponentFlagBits::R_BIT
		| vk::ColorComponentFlagBits::G_BIT
		| vk::ColorComponentFlagBits::B_BIT
		| vk::ColorComponentFlagBits::A_BIT;
	let blend_attachment = match desc.blend {
		GraphicsBlend::Opaque => {
			vk::PipelineColorBlendAttachmentState::new().set_color_write_mask(write_mask)
		}
		GraphicsBlend::PremultipliedAlpha => vk::PipelineColorBlendAttachmentState::new()
			.set_blend_enable(u32::from(true))
			.set_src_color_blend_factor(vk::BlendFactor::ONE)
			.set_dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
			.set_color_blend_op(vk::BlendOp::ADD)
			.set_src_alpha_blend_factor(vk::BlendFactor::ONE)
			.set_dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
			.set_alpha_blend_op(vk::BlendOp::ADD)
			.set_color_write_mask(write_mask),
		GraphicsBlend::Modulate => vk::PipelineColorBlendAttachmentState::new()
			.set_blend_enable(u32::from(true))
			.set_src_color_blend_factor(vk::BlendFactor::ZERO)
			.set_dst_color_blend_factor(vk::BlendFactor::SRC_COLOR)
			.set_color_blend_op(vk::BlendOp::ADD)
			.set_src_alpha_blend_factor(vk::BlendFactor::ZERO)
			.set_dst_alpha_blend_factor(vk::BlendFactor::SRC_ALPHA)
			.set_alpha_blend_op(vk::BlendOp::ADD)
			.set_color_write_mask(write_mask),
		GraphicsBlend::Additive => vk::PipelineColorBlendAttachmentState::new()
			.set_blend_enable(u32::from(true))
			.set_src_color_blend_factor(vk::BlendFactor::ONE)
			.set_dst_color_blend_factor(vk::BlendFactor::ONE)
			.set_color_blend_op(vk::BlendOp::ADD)
			.set_src_alpha_blend_factor(vk::BlendFactor::ONE)
			.set_dst_alpha_blend_factor(vk::BlendFactor::ONE)
			.set_alpha_blend_op(vk::BlendOp::ADD)
			.set_color_write_mask(write_mask),
		GraphicsBlend::Max => vk::PipelineColorBlendAttachmentState::new()
			.set_blend_enable(u32::from(true))
			.set_src_color_blend_factor(vk::BlendFactor::ONE)
			.set_dst_color_blend_factor(vk::BlendFactor::ONE)
			.set_color_blend_op(vk::BlendOp::MAX)
			.set_src_alpha_blend_factor(vk::BlendFactor::ONE)
			.set_dst_alpha_blend_factor(vk::BlendFactor::ONE)
			.set_alpha_blend_op(vk::BlendOp::MAX)
			.set_color_write_mask(write_mask),
	};
	let color_count = usize::from(desc.color_format != vk::Format::UNDEFINED)
		+ usize::from(desc.secondary_color_format != vk::Format::UNDEFINED)
		+ usize::from(desc.tertiary_color_format != vk::Format::UNDEFINED);
	let blend_attachments = [blend_attachment, blend_attachment, blend_attachment];
	let color_blend = vk::PipelineColorBlendStateCreateInfo::new()
		.set_attachments(&blend_attachments[..color_count])
		.map_err(Error::from)?;

	let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
	let dynamic = vk::PipelineDynamicStateCreateInfo::new()
		.set_dynamic_states(&dynamic_states)
		.map_err(Error::from)?;
	let color_formats = [
		desc.color_format,
		desc.secondary_color_format,
		desc.tertiary_color_format,
	];
	let mut rendering = vk::PipelineRenderingCreateInfo::new()
		.set_color_attachment_formats(&color_formats[..color_count])
		.map_err(Error::from)?
		.set_depth_attachment_format(desc.depth_format);
	let pipeline_info = vk::GraphicsPipelineCreateInfo::new()
		.push_next(&mut rendering)
		.map_err(Error::from)?
		.set_stages(&stages)
		.map_err(Error::from)?
		.set_vertex_input_state(&vertex_input)
		.set_input_assembly_state(&assembly)
		.set_viewport_state(&viewport_state)
		.set_rasterization_state(&raster)
		.set_multisample_state(&multisample)
		.set_depth_stencil_state(&depth_stencil)
		.set_color_blend_state(&color_blend)
		.set_dynamic_state(&dynamic)
		.set_layout(layout);

	let mut pipelines = [vk::Pipeline::default(); 1];
	// SAFETY: the create-info chain and output buffer remain live and writable
	// for the call; partial output is destroyed on failure.
	let result = unsafe {
		device.create_graphics_pipelines(
			cache,
			std::slice::from_ref(&pipeline_info),
			None,
			&mut pipelines,
		)
	};
	unsafe {
		let _ = device.destroy_shader_module(vert_module, None);
		if let Some(frag_module) = frag_module {
			let _ = device.destroy_shader_module(frag_module, None);
		}
	}
	match result {
		Ok(vk::Result::SUCCESS) => Ok(pipelines[0]),
		result => {
			for handle in pipelines
				.into_iter()
				.filter(|handle| *handle != vk::Pipeline::default())
			{
				destroy_pipeline(device, handle);
			}
			Err(Error::backend_dispatch_failure(
				"Vulkan",
				"graphics-pipeline creation",
				result,
			))
		}
	}
}

pub(crate) fn decode_spirv_bytes(bytes: &[u8]) -> Result<Vec<u32>> {
	if bytes.len() < 4 || !bytes.len().is_multiple_of(4) {
		return Err(Error::backend_failure(
			"Vulkan",
			"graphics shader SPIR-V byte length",
			std::io::Error::other("not a multiple of 4"),
		));
	}
	Ok(
		bytes
			.chunks(4)
			.map(|c| {
				let mut word = [0u8; 4];
				word.copy_from_slice(c);
				u32::from_le_bytes(word)
			})
			.collect(),
	)
}

fn create_shader_module(device: &vk::Device, words: &[u32]) -> Result<vk::ShaderModule> {
	let info = vk::ShaderModuleCreateInfo::new().set_code(words);
	unsafe { device.create_shader_module(&info, None) }
		.map_err(|s| Error::backend_failure("Vulkan", "graphics shader-module creation", s))
}

// ── Pipeline cache persistence ────────────────────────────────────────────────

/// File name of the legacy raw driver blob below `var/vk`, retained only as a
/// migration source for the scoped `.vkcache` envelope.
const LEGACY_PIPELINE_CACHE_FILE: &str = "pipeline.vcache";

/// Path of the legacy raw pipeline cache — read once for import, never written.
pub(in crate::runtime) fn legacy_pipeline_cache_path() -> crate::Path {
	crate::Path::var()
		.join("vk")
		.join(LEGACY_PIPELINE_CACHE_FILE)
}

/// Owned `VkPipelineCache` optionally seeded with persisted driver data.
///
/// Vulkan requires external synchronization for every host access to one
/// pipeline cache. Serialized single-pipeline creation shares this cache under
/// the device creation lock; parallel preload gives each worker its own cache
/// and merges worker caches back only after every worker has joined.
pub(in crate::runtime::device) struct PipelineCache {
	handle: vk::PipelineCache,
	device: std::sync::Arc<vk::Device>,
	initial_data_bytes: usize,
}

impl PipelineCache {
	/// Create a pipeline cache seeded with `initial_data` (empty means cold).
	///
	/// # Errors
	/// Returns an error when `vkCreatePipelineCache` rejects the seed data or
	/// fails on the device.
	pub(in crate::runtime::device) fn new(
		device: std::sync::Arc<vk::Device>,
		initial_data: &[u8],
	) -> Result<Self> {
		let info = vk::PipelineCacheCreateInfo::new()
			.set_initial_data(initial_data)
			.map_err(Error::from)?;
		// SAFETY: the seed slice outlives the call, and the retained device
		// outlives the returned cache.
		let handle = unsafe { device.create_pipeline_cache(&info, None) }
			.map_err(|s| Error::backend_failure("Vulkan", "pipeline-cache creation", s))?;
		Ok(Self {
			handle,
			device,
			initial_data_bytes: initial_data.len(),
		})
	}

	/// Open a pipeline cache seeded with persisted driver data.
	///
	/// The authoritative source is the scope's `.vkcache` driver section. A
	/// legacy `pipeline.vcache` is imported only when no envelope exists for
	/// this scope, and only after its standard Vulkan header validates against
	/// the selected device. An absent, mismatched or corrupt seed still
	/// produces a live cold cache; `None` is returned only when the driver
	/// cannot create any cache, in which case callers run uncached.
	pub(in crate::runtime::device) fn open(
		device: &std::sync::Arc<vk::Device>,
		physical: &super::super::physical::DevicePhysical,
	) -> Option<Self> {
		let scope = super::vkcache::VkCacheScope::new(physical);
		let path = scope.path();
		let (initial_data, source) = if path.is_file() {
			// A present envelope is authoritative: no legacy import, even when
			// the driver section is absent or fails validation.
			let data = super::vkcache::VkCacheFile::open(&path, &scope)
				.ok()
				.and_then(|file| {
					file
						.section(super::vkcache::SECTION_DRIVER_PIPELINE_CACHE)
						.filter(|section| section.version == 1)
						.map(|section| section.bytes.clone())
				})
				.filter(|bytes| super::vkcache::driver_blob_matches_scope(bytes, &scope))
				.unwrap_or_default();
			(data, path.display().to_string())
		} else {
			let legacy = legacy_pipeline_cache_path();
			let data = crate::Filesystem::read_binary(&legacy)
				.ok()
				.filter(|bytes| super::vkcache::driver_blob_matches_scope(bytes, &scope))
				.unwrap_or_default();
			(data, legacy.display().to_string())
		};
		match Self::new(std::sync::Arc::clone(device), &initial_data) {
			Ok(cache) => {
				if !initial_data.is_empty() {
					crate::log_info!(
						crate::LogComponent::COMPUTE,
						"pipeline cache: loaded {} bytes from {}",
						initial_data.len(),
						source
					);
				}
				Some(cache)
			}
			Err(_) if !initial_data.is_empty() => {
				crate::log_warn!(
					crate::LogComponent::COMPUTE,
					"pipeline cache: driver rejected persisted data; starting cold"
				);
				Self::new(std::sync::Arc::clone(device), &[]).ok()
			}
			Err(_) => None,
		}
	}

	/// Serialize the driver-owned cache blob.
	pub(in crate::runtime::device) fn data(&self) -> Result<Vec<u8>> {
		// SAFETY: `handle` is a live cache created on this device.
		unsafe { self.device.get_pipeline_cache_data(self.handle) }
			.map_err(|s| Error::backend_failure("Vulkan", "pipeline-cache data query", s))
	}

	/// Merge externally synchronized worker caches into this cache.
	///
	/// Callers must have joined every thread that produced `sources`; no host
	/// may touch source or destination concurrently with the merge.
	pub(in crate::runtime::device) fn merge(&self, sources: &[vk::PipelineCache]) -> Result<()> {
		if sources.is_empty() {
			return Ok(());
		}
		// SAFETY: the caller joins all producer threads before merging, so
		// sources and destination are externally synchronized.
		unsafe { self.device.merge_pipeline_caches(self.handle, sources) }
			.map_err(|s| Error::backend_failure("Vulkan", "pipeline-cache merge", s))
	}

	pub(in crate::runtime::device) const fn raw(&self) -> vk::PipelineCache {
		self.handle
	}

	pub(in crate::runtime::device) const fn initial_data_bytes(&self) -> usize {
		self.initial_data_bytes
	}
}

impl Drop for PipelineCache {
	fn drop(&mut self) {
		// SAFETY: the handle belongs to `device` and is destroyed at most once.
		let _ = unsafe { self.device.destroy_pipeline_cache(self.handle, None) };
	}
}

// ── Compute pipeline ──────────────────────────────────────────────────────────

pub(crate) struct ComputePipeline {
	handle: vk::Pipeline,
	layout: vk::PipelineLayout,
	max_dispatch_group_count: [u32; 3],
	push_constant_size: u32,
	device: std::sync::Arc<vk::Device>,
}

impl ComputePipeline {
	pub(in crate::runtime::device) fn new(
		device: std::sync::Arc<vk::Device>,
		descriptor_layout: vk::DescriptorSetLayout,
		artifact: &'static ShaderArtifact,
		limits: DeviceLimits,
		cache: vk::PipelineCache,
	) -> Result<Self> {
		Self::from_words(
			device,
			descriptor_layout,
			&artifact.spirv_words()?,
			artifact.workgroup_size,
			limits,
			cache,
		)
	}

	/// Consume validated SPIR-V synchronously; the module does not borrow its words.
	/// Callers own target, descriptor, capability and validation admission.
	pub(in crate::runtime::device) fn from_words(
		device: std::sync::Arc<vk::Device>,
		descriptor_layout: vk::DescriptorSetLayout,
		words: &[u32],
		workgroup_size: [u32; 3],
		limits: DeviceLimits,
		cache: vk::PipelineCache,
	) -> Result<Self> {
		let push_constant_size = crate::runtime::dna::kernel::reflect_push_constant_size(words)?;
		Self::from_words_with_push_size(
			device,
			descriptor_layout,
			words,
			workgroup_size,
			push_constant_size,
			limits,
			cache,
		)
	}

	/// Build a compute pipeline whose shader reads parameters from descriptors
	/// only (zero push-constant range).
	pub(in crate::runtime::device) fn from_words_without_push(
		device: std::sync::Arc<vk::Device>,
		descriptor_layout: vk::DescriptorSetLayout,
		words: &[u32],
		workgroup_size: [u32; 3],
		limits: DeviceLimits,
		cache: vk::PipelineCache,
	) -> Result<Self> {
		Self::from_words_with_push_size(
			device,
			descriptor_layout,
			words,
			workgroup_size,
			0,
			limits,
			cache,
		)
	}

	pub(in crate::runtime::device) fn from_words_with_layouts(
		device: std::sync::Arc<vk::Device>,
		descriptor_layouts: &[vk::DescriptorSetLayout],
		words: &[u32],
		workgroup_size: [u32; 3],
		limits: DeviceLimits,
		cache: vk::PipelineCache,
	) -> Result<Self> {
		let push_constant_size = crate::runtime::dna::kernel::reflect_push_constant_size(words)?;
		Self::from_words_with_layouts_and_push_size(
			device,
			descriptor_layouts,
			words,
			workgroup_size,
			push_constant_size,
			limits,
			cache,
		)
	}

	fn from_words_with_push_size(
		device: std::sync::Arc<vk::Device>,
		descriptor_layout: vk::DescriptorSetLayout,
		words: &[u32],
		workgroup_size: [u32; 3],
		push_constant_size: u32,
		limits: DeviceLimits,
		cache: vk::PipelineCache,
	) -> Result<Self> {
		Self::from_words_with_layouts_and_push_size(
			device,
			&[descriptor_layout],
			words,
			workgroup_size,
			push_constant_size,
			limits,
			cache,
		)
	}

	fn from_words_with_layouts_and_push_size(
		device: std::sync::Arc<vk::Device>,
		descriptor_layouts: &[vk::DescriptorSetLayout],
		words: &[u32],
		workgroup_size: [u32; 3],
		push_constant_size: u32,
		limits: DeviceLimits,
		cache: vk::PipelineCache,
	) -> Result<Self> {
		if push_constant_size > 0 {
			validate_artifact_limits(workgroup_size, push_constant_size, limits)?;
		}

		let push_range = vk::PushConstantRange::new()
			.set_stage_flags(vk::ShaderStageFlagBits::COMPUTE_BIT)
			.set_offset(0)
			.set_size(push_constant_size);
		let push_ranges = [push_range];
		let push_slice = if push_constant_size > 0 {
			&push_ranges[..]
		} else {
			&[]
		};
		let layout_info = vk::PipelineLayoutCreateInfo::new()
			.set_set_layouts(descriptor_layouts)
			.map_err(Error::from)?
			.set_push_constant_ranges(push_slice);
		// SAFETY: the shared descriptor layout is live and the reflected push range
		// fits the queried device limit and Vulkan's four-byte alignment requirements.
		let layout =
			unsafe { device.create_pipeline_layout(&(layout_info).map_err(Error::from)?, None) }
				.map_err(|source| {
					Error::backend_failure("Vulkan", "compute pipeline-layout creation", source)
				})?;

		let module_info = vk::ShaderModuleCreateInfo::new().set_code(words);
		// SAFETY: the caller's spirv-val and reflection admission proved a complete
		// SPIR-V word stream; the device remains live through pipeline creation.
		let module = match unsafe { device.create_shader_module(&module_info, None) } {
			Ok(module) => module,
			Err(source) => {
				destroy_pipeline_layout(&device, layout);
				return Err(Error::backend_failure(
					"Vulkan",
					"compute shader-module creation",
					source,
				));
			}
		};

		let stage = vk::PipelineShaderStageCreateInfo::new()
			.set_stage(vk::ShaderStageFlagBits::COMPUTE_BIT)
			.set_module(module)
			.set_name(c"main");
		let pipeline_info = vk::ComputePipelineCreateInfo::new()
			.set_stage(stage)
			.set_layout(layout);
		// SAFETY: the module contains the reflected compute entry point, and the
		// pipeline layout exactly matches its validated descriptor and push ABI.
		let mut pipelines = [vk::Pipeline::default(); 1];
		let pipeline_result =
			unsafe { device.create_compute_pipelines(cache, &[pipeline_info], None, &mut pipelines) };
		// The module is no longer needed after pipeline creation, successful or not.
		unsafe {
			let _ = device.destroy_shader_module(module, None);
		}
		let handle = match pipeline_result {
			Ok(vk::Result::SUCCESS) => pipelines[0],
			result => {
				for pipeline in pipelines
					.into_iter()
					.filter(|handle| *handle != vk::Pipeline::default())
				{
					destroy_pipeline(&device, pipeline);
				}
				destroy_pipeline_layout(&device, layout);
				return Err(Error::backend_dispatch_failure(
					"Vulkan",
					"compute-pipeline creation",
					result,
				));
			}
		};

		Ok(Self {
			handle,
			layout,
			max_dispatch_group_count: limits.max_compute_work_group_count,
			push_constant_size,
			device,
		})
	}

	pub(in crate::runtime::device) fn destroy(&mut self, device: &vk::Device) {
		destroy_pipeline(device, self.handle);
		destroy_pipeline_layout(device, self.layout);
		self.handle = vk::Pipeline::NULL;
		self.layout = vk::PipelineLayout::NULL;
	}

	pub(crate) const fn raw(&self) -> vk::Pipeline {
		self.handle
	}

	pub(crate) const fn layout(&self) -> vk::PipelineLayout {
		self.layout
	}

	pub(crate) const fn max_dispatch_group_count(&self) -> [u32; 3] {
		self.max_dispatch_group_count
	}

	pub(crate) const fn push_constant_size(&self) -> u32 {
		self.push_constant_size
	}
}

impl Drop for ComputePipeline {
	fn drop(&mut self) {
		// Registry teardown explicitly destroys pipelines before descriptor layouts;
		// owned specializations instead retire with the last recorded command.
		if self.handle != vk::Pipeline::NULL {
			destroy_pipeline(&self.device, self.handle);
		}
		if self.layout != vk::PipelineLayout::NULL {
			destroy_pipeline_layout(&self.device, self.layout);
		}
	}
}

pub(in crate::runtime::device) fn validate_artifact_limits(
	workgroup_size: [u32; 3],
	push_constant_size: u32,
	limits: DeviceLimits,
) -> Result<()> {
	let invocation_count = workgroup_size
		.into_iter()
		.try_fold(1_u32, u32::checked_mul)
		.ok_or_else(|| Error::missing_capability("shader workgroup size overflows u32"))?;
	if push_constant_size > limits.max_push_constants_size
		|| invocation_count > limits.max_compute_work_group_invocations
		|| workgroup_size
			.into_iter()
			.zip(limits.max_compute_work_group_size)
			.any(|(required, available)| required > available)
	{
		return Err(Error::missing_capability(
			"selected device cannot admit the reflected compute shader ABI",
		));
	}
	Ok(())
}

fn destroy_pipeline(device: &vk::Device, pipeline: vk::Pipeline) {
	// SAFETY: the handle belongs to `device` and is destroyed at most once after use.
	let _ = unsafe { device.destroy_pipeline(pipeline, None) };
}

fn destroy_pipeline_layout(device: &vk::Device, layout: vk::PipelineLayout) {
	// SAFETY: the layout belongs to `device` and no live pipeline uses it.
	let _ = unsafe { device.destroy_pipeline_layout(layout, None) };
}
