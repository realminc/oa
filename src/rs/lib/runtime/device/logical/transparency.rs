//! Bounded depth peeling for glTF transparency using the same Surface vertex
//! and material ABI as regular draws.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use crate::{Error, Result, runtime::Device};

use super::{
	SceneDrawCmd,
	image::{RenderAttachment, RenderTarget, SAMPLED_SCENE_DEPTH_USAGE},
	pipeline::{
		GraphicsBlend, GraphicsDepth, GraphicsLayoutSource, GraphicsPipeline, GraphicsPipelineDesc,
		render::{RENDER_DEPTH_FORMAT, SurfaceDescriptorLayouts, surface_pipeline_desc},
	},
};
use crate::runtime::device::NativeFlagBits;

const LAYER_LIMIT: usize = 4;
const PEEL_PREVIOUS_OFFSET: usize = 116;
const SOLID_DEPTH_LAYOUT: vk::ImageLayout = vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
const DEPTH_ATTACHMENT_LAYOUT: vk::ImageLayout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
const DEPTH_TESTS: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
	vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT.as_raw()
		| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT.as_raw(),
);

struct Pipelines {
	composite: GraphicsPipeline,
	select: GraphicsPipeline,
}

pub(crate) struct SceneTransparency {
	device: Arc<Device>,
	scene_layout: vk::DescriptorSetLayout,
	pipelines: Rc<Pipelines>,
	/// `[select, composite]` pairs per MSAA sample count, built on first use.
	msaa_pipelines: RefCell<HashMap<u32, Rc<Pipelines>>>,
	descriptors: PeelDescriptors,
}

struct PeelDescriptors {
	device: Arc<vk::Device>,
	layout: vk::DescriptorSetLayout,
	pool: vk::DescriptorPool,
	sets: Vec<vk::DescriptorSet>,
}

impl PeelDescriptors {
	fn new(device: &Arc<vk::Device>, slots: u32) -> Result<Self> {
		let bindings = [0, 1].map(|index| {
			vk::DescriptorSetLayoutBinding::new()
				.set_binding(index)
				.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
				.set_descriptor_count(1)
				.set_stage_flags(vk::ShaderStageFlagBits::FRAGMENT_BIT)
		});
		let layout_info = vk::DescriptorSetLayoutCreateInfo::new().set_bindings(&bindings)?;
		let layout = unsafe { device.create_descriptor_set_layout(&layout_info, None) }?;
		let mut descriptors = Self {
			device: Arc::clone(device),
			layout,
			pool: vk::DescriptorPool::default(),
			sets: Vec::new(),
		};
		let count = slots * LAYER_LIMIT as u32;
		let sizes = [vk::DescriptorPoolSize::new()
			.set_type(vk::DescriptorType::SAMPLED_IMAGE)
			.set_descriptor_count(count * 2)];
		let pool_info = vk::DescriptorPoolCreateInfo::new()
			.set_max_sets(count)
			.set_pool_sizes(&sizes)?;
		descriptors.pool = unsafe { device.create_descriptor_pool(&pool_info, None) }?;
		let layouts = vec![layout; count as usize];
		let request = vk::DescriptorSetAllocateInfo::new()
			.set_descriptor_pool(descriptors.pool)
			.set_set_layouts(&layouts)?;
		descriptors
			.sets
			.resize(layouts.len(), vk::DescriptorSet::default());
		unsafe { device.allocate_descriptor_sets(&request, &mut descriptors.sets) }?;
		Ok(descriptors)
	}

	fn write(
		&self,
		slot: usize,
		layers: &[RenderAttachment],
		solid_view: vk::ImageView,
	) -> Result<()> {
		let first = slot * LAYER_LIMIT;
		let sets = &self.sets[first..first + layers.len()];
		let mut previous_view = solid_view;
		for (&set, layer) in sets.iter().zip(layers) {
			let infos = [solid_view, previous_view].map(|view| {
				vk::DescriptorImageInfo::new()
					.set_image_view(view)
					.set_image_layout(SOLID_DEPTH_LAYOUT)
			});
			let write = |binding| {
				vk::WriteDescriptorSet::new()
					.set_dst_set(set)
					.set_dst_binding(binding)
					.set_descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
					.set_image_info(std::slice::from_ref(&infos[binding as usize]))
			};
			unsafe {
				self
					.device
					.update_descriptor_sets(&[write(0)?, write(1)?], &[])
			}?;
			previous_view = layer.view;
		}
		Ok(())
	}
}

impl Drop for PeelDescriptors {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_descriptor_pool(self.pool, None);
			let _ = self.device.destroy_descriptor_set_layout(self.layout, None);
		}
	}
}

impl SceneTransparency {
	pub(in crate::runtime) fn new(
		device: &Arc<Device>,
		layouts: &SurfaceDescriptorLayouts,
		slots: u32,
	) -> Result<Self> {
		let descriptors = PeelDescriptors::new(&device.logical.handle, slots)?;
		let pipelines = Self::create_pipelines(
			device,
			layouts.scene_layout,
			descriptors.layout,
			vk::SampleCountFlagBits::_1_BIT,
			include_bytes!(concat!(
				env!("OA_SHADER_DIR"),
				"/render_scene_peel_frag.spv"
			))
			.as_slice(),
		)?;
		Ok(Self {
			device: Arc::clone(device),
			scene_layout: layouts.scene_layout,
			pipelines: Rc::new(pipelines),
			msaa_pipelines: RefCell::new(HashMap::new()),
			descriptors,
		})
	}

	/// Build one `[select, composite]` pipeline pair for `samples`.
	fn create_pipelines(
		device: &Device,
		scene_layout: vk::DescriptorSetLayout,
		peel_layout: vk::DescriptorSetLayout,
		samples: vk::SampleCountFlags,
		fragment_spv: &'static [u8],
	) -> Result<Pipelines> {
		let mut desc = surface_pipeline_desc(scene_layout);
		let cache = device.pipeline_cache()?;
		let create_pipeline = |desc: &GraphicsPipelineDesc, sample_shaded: bool| {
			if sample_shaded {
				GraphicsPipeline::create_sample_shaded(
					&device.logical.handle,
					Some(device.physical.limits.max_push_constants_size),
					cache.raw(),
					desc,
				)
			} else {
				GraphicsPipeline::create(
					&device.logical.handle,
					Some(device.physical.limits.max_push_constants_size),
					cache.raw(),
					desc,
				)
			}
		};
		desc.samples = samples;
		desc.name = "transparent depth peel";
		desc.depth = GraphicsDepth::WriteAndTestGreater;
		let hdr_format = desc.color_format;
		desc.fragment_spv = fragment_spv;
		desc.color_format = vk::Format::UNDEFINED;
		if let GraphicsLayoutSource::Owned { set_layouts, .. } = &mut desc.layout {
			set_layouts.push(peel_layout);
		}
		let select = create_pipeline(&desc, samples != vk::SampleCountFlagBits::_1_BIT)?;
		desc.name = "transparent layer composite";
		desc.fragment_spv = include_bytes!(concat!(
			env!("OA_SHADER_DIR"),
			"/render_scene_peel_composite_frag.spv"
		));
		desc.color_format = hdr_format;
		desc.depth = GraphicsDepth::TestEqual;
		desc.blend = GraphicsBlend::PremultipliedAlpha;
		desc.layout = GraphicsLayoutSource::External(select.layout());
		let composite = create_pipeline(&desc, false)?;
		Ok(Pipelines { select, composite })
	}

	/// MSAA peel pipelines for `samples`, built on first use.
	fn pipelines_for(&self, samples: vk::SampleCountFlags) -> Result<Rc<Pipelines>> {
		if let Some(pipelines) = self.msaa_pipelines.borrow().get(&samples.as_raw()) {
			return Ok(Rc::clone(pipelines));
		}
		let pipelines = Rc::new(Self::create_pipelines(
			&self.device,
			self.scene_layout,
			self.descriptors.layout,
			samples,
			include_bytes!(concat!(
				env!("OA_SHADER_DIR"),
				"/render_scene_peel_msaa_frag.spv"
			))
			.as_slice(),
		)?);
		self
			.msaa_pipelines
			.borrow_mut()
			.insert(samples.as_raw(), Rc::clone(&pipelines));
		Ok(pipelines)
	}

	pub(in crate::runtime) fn prepare(
		&self,
		target: &mut RenderTarget,
		slot: usize,
		samples: Option<vk::SampleCountFlags>,
		draws: &[SceneDrawCmd],
	) -> Result<usize> {
		if let Some(samples) = samples {
			if !self
				.device
				.supports_multisampled_peeling([target.width, target.height], samples)
			{
				return Ok(0);
			}
			self.pipelines_for(samples)?;
		}
		let count = draws
			.iter()
			.filter(|draw| draw.is_blend)
			.map(|draw| (draw.index_count / 3) as usize)
			.fold(0_usize, |count, triangles| {
				(count + triangles).min(LAYER_LIMIT)
			});
		target.ensure_peel_depths(samples.unwrap_or(vk::SampleCountFlagBits::_1_BIT), count)?;
		let solid_view = samples
			.and(target.msaa.as_ref())
			.map_or(target.depth_view, |[_, depth]| depth.view);
		self
			.descriptors
			.write(slot, target.peel_depths(count), solid_view)?;
		Ok(count)
	}

	pub(in crate::runtime) fn frame(
		&self,
		target: &RenderTarget,
		slot: usize,
		count: usize,
		samples: Option<vk::SampleCountFlags>,
	) -> Result<PeelFrame> {
		let pipelines = match samples {
			Some(samples) => self
				.msaa_pipelines
				.borrow()
				.get(&samples.as_raw())
				.cloned()
				.ok_or_else(|| Error::internal("multisampled depth peel pipelines missing"))?,
			None => Rc::clone(&self.pipelines),
		};
		let first = slot * LAYER_LIMIT;
		Ok(PeelFrame {
			pipelines,
			layers: target
				.peel_depths(count)
				.iter()
				.map(|layer| PeelLayer {
					image: layer.image,
					view: layer.view,
				})
				.collect(),
			sets: self.descriptors.sets[first..first + count].to_vec(),
			solid_image: if samples.is_some() {
				target
					.msaa
					.as_ref()
					.ok_or_else(|| Error::internal("multisampled scene target missing"))?[1]
					.image
			} else {
				target.depth_image
			},
		})
	}
}

/// Image/view pair for one prepared depth-peel layer. Owned so the frame
/// payload can live inside an executable-graph node.
#[derive(Clone, Copy)]
pub(in crate::runtime) struct PeelLayer {
	pub(in crate::runtime) image: vk::Image,
	pub(in crate::runtime) view: vk::ImageView,
}

/// Owned peel-layer data for one frame: pipelines, layer attachments, the
/// descriptor sets binding each previous layer, and the opaque-depth image.
#[derive(Clone)]
pub(in crate::runtime) struct PeelFrame {
	pipelines: Rc<Pipelines>,
	pub(in crate::runtime) layers: Vec<PeelLayer>,
	sets: Vec<vk::DescriptorSet>,
	solid_image: vk::Image,
}

impl PeelFrame {
	pub(in crate::runtime) fn composite(&self) -> &GraphicsPipeline {
		&self.pipelines.composite
	}

	pub(in crate::runtime) fn record_depths(
		&self,
		device: &Device,
		cmd: vk::CommandBuffer,
		rect: vk::Rect2D,
		draws: &[SceneDrawCmd],
	) -> Result<()> {
		let fragment = vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT;
		let sample_read = vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT;
		let depth_write = vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
		let depth_read_write = vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT | depth_write;
		let range = vk::ImageSubresourceRange::new()
			.set_aspect_mask(vk::ImageAspectFlagBits::DEPTH_BIT)
			.set_level_count(1)
			.set_layer_count(1);
		let transition = |image, old_layout, new_layout| {
			vk::ImageMemoryBarrier2::new()
				.set_image(image)
				.set_subresource_range(range)
				.set_old_layout(old_layout)
				.set_new_layout(new_layout)
		};
		let barrier = |images: &[vk::ImageMemoryBarrier2]| -> Result<()> {
			let dependency = vk::DependencyInfo::new().set_image_memory_barriers(images)?;
			unsafe {
				device
					.logical
					.sync_commands
					.pipeline_barrier(device.raw(), cmd, &dependency)
			}?;
			Ok(())
		};
		barrier(&[transition(
			self.solid_image,
			DEPTH_ATTACHMENT_LAYOUT,
			SOLID_DEPTH_LAYOUT,
		)
		.set_src_stage_mask(DEPTH_TESTS)
		.set_src_access_mask(depth_write)
		.set_dst_stage_mask(fragment)
		.set_dst_access_mask(sample_read)])?;
		let select = &self.pipelines.select;
		unsafe { device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, select.raw()) }?;
		for (index, (layer, &set)) in self.layers.iter().zip(&self.sets).enumerate() {
			barrier(&[transition(
				layer.image,
				vk::ImageLayout::UNDEFINED,
				DEPTH_ATTACHMENT_LAYOUT,
			)
			.set_dst_stage_mask(DEPTH_TESTS)
			.set_dst_access_mask(depth_read_write)])?;
			let attachment = vk::RenderingAttachmentInfo::new()
				.set_image_view(layer.view)
				.set_image_layout(DEPTH_ATTACHMENT_LAYOUT)
				.set_load_op(vk::AttachmentLoadOp::CLEAR)
				.set_store_op(vk::AttachmentStoreOp::STORE)
				.set_clear_value(vk::ClearValue {
					depth_stencil: vk::ClearDepthStencilValue {
						depth: 0.0,
						stencil: 0,
					},
				});
			let info = vk::RenderingInfo::new()
				.set_render_area(rect)
				.set_layer_count(1)
				.set_depth_attachment(&attachment);
			unsafe {
				device
					.logical
					.rendering_commands
					.begin(device.raw(), cmd, &info)?;
				device.cmd_bind_descriptor_sets(
					cmd,
					vk::PipelineBindPoint::GRAPHICS,
					select.layout(),
					1,
					&[set],
					&[],
				)?;
				for draw in draws
					.iter()
					.filter(|draw| draw.is_blend && draw.camera_visible)
				{
					let mut push_data = draw.push_data;
					push_data[PEEL_PREVIOUS_OFFSET..PEEL_PREVIOUS_OFFSET + 4]
						.copy_from_slice(&u32::from(index != 0).to_le_bytes());
					device.record_surface_draw(cmd, select.layout(), draw, &push_data)?;
				}
				device.logical.rendering_commands.end(device.raw(), cmd)?;
			}
			barrier(&[
				transition(layer.image, DEPTH_ATTACHMENT_LAYOUT, SOLID_DEPTH_LAYOUT)
					.set_src_stage_mask(DEPTH_TESTS)
					.set_src_access_mask(depth_write)
					.set_dst_stage_mask(fragment)
					.set_dst_access_mask(sample_read),
			])?;
		}
		let mut to_composite = smallvec::SmallVec::<[_; LAYER_LIMIT + 1]>::new();
		for image in
			std::iter::once(self.solid_image).chain(self.layers.iter().map(|layer| layer.image))
		{
			to_composite.push(
				transition(image, SOLID_DEPTH_LAYOUT, DEPTH_ATTACHMENT_LAYOUT)
					.set_src_stage_mask(fragment | DEPTH_TESTS)
					.set_src_access_mask(sample_read | depth_write)
					.set_dst_stage_mask(DEPTH_TESTS)
					.set_dst_access_mask(depth_read_write),
			);
		}
		barrier(&to_composite)
	}
}

impl Device {
	pub(in crate::runtime) fn supports_multisampled_peeling(
		&self,
		[width, height]: [u32; 2],
		samples: vk::SampleCountFlags,
	) -> bool {
		if !self.configuration.features().sample_rate_shading {
			return false;
		}
		let query = vk::PhysicalDeviceImageFormatInfo2::new()
			.set_format(RENDER_DEPTH_FORMAT)
			.set_type(vk::ImageType::_2D)
			.set_tiling(vk::ImageTiling::OPTIMAL)
			.set_usage(SAMPLED_SCENE_DEPTH_USAGE);
		let mut result = vk::ImageFormatProperties2::new();
		let supported = unsafe {
			self
				.instance
				.raw()
				.get_physical_device_image_format_properties2(self.physical.handle, &query, &mut result)
		};
		let properties = result.image_format_properties;
		supported.is_ok()
			&& width <= properties.max_extent.width
			&& height <= properties.max_extent.height
			&& properties.sample_counts.contains(samples)
	}

	/// Push constants and issue one indexed Surface draw (material is indexed via set 0).
	pub(in crate::runtime) unsafe fn record_surface_draw(
		&self,
		cmd: vk::CommandBuffer,
		layout: vk::PipelineLayout,
		draw: &SceneDrawCmd,
		push_data: &[u8; 128],
	) -> Result<()> {
		unsafe {
			self.cmd_push_constants(
				cmd,
				layout,
				vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
				0,
				push_data,
			)?;
			self.cmd_draw_indexed(cmd, draw.index_count, 1, draw.index_start, 0, draw.instance)?;
		}
		Ok(())
	}
}
