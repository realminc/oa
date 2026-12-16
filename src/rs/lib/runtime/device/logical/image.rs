use std::sync::Arc;

use crate::{Error, Result};

use super::pipeline::render::{
	RENDER_COLOR_FORMAT, RENDER_DEPTH_FORMAT, RENDER_HDR_FORMAT, RENDER_SELECTION_FORMAT,
};
use crate::runtime::Device;

pub(crate) const SCENE_SHADOW_SIZE: u32 = 1024;
pub(super) const PEEL_DEPTH_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
	vk::ImageUsageFlagBits::DEPTH_STENCIL_ATTACHMENT_BIT.as_raw()
		| vk::ImageUsageFlagBits::SAMPLED_BIT.as_raw(),
);

/// One render target slot: device-local color (R8G8B8A8_UNORM + SAMPLED), a
/// linear HDR intermediate (R16G16B16A16_SFLOAT) that scene frames render
/// into before the post resolve writes the display image, and depth
/// (D32_SFLOAT) images with their views, plus a host-visible readback
/// buffer for explicit color readback.
///
/// Donor: oacpp/source/cpp/lib/oa/render/renderer3d.cpp `RenderTarget` /
/// `createTarget`, adapted to retain single-sample HDR and depth resolves.
pub(crate) struct RenderTarget {
	device: Arc<Device>,
	pub(crate) color_image: vk::Image,
	pub(crate) color_view: vk::ImageView,
	color_allocation: Option<vk::mem::Allocation>,
	pub(crate) hdr_image: vk::Image,
	pub(crate) hdr_view: vk::ImageView,
	pub(crate) hdr_sample_view: vk::ImageView,
	pub(crate) hdr_mip_levels: u32,
	hdr_allocation: Option<vk::mem::Allocation>,
	pub(crate) depth_image: vk::Image,
	pub(crate) depth_view: vk::ImageView,
	depth_allocation: Option<vk::mem::Allocation>,
	/// Host-visible readback buffer: `width * height * 4` bytes.
	readback: vk::Buffer,
	readback_allocation: Option<vk::mem::Allocation>,
	pub(crate) width: u32,
	pub(crate) height: u32,
	/// Tracks the current Vulkan image layout so barriers can derive the correct
	/// `old_layout` on the next frame without assuming UNDEFINED every time.
	pub(crate) color_layout: vk::ImageLayout,
	/// Same tracking for the HDR intermediate.
	pub(crate) hdr_layout: vk::ImageLayout,
	/// Two-channel selection/hover silhouette mask (`R` = selection, `G` = hover).
	pub(crate) selection: RenderAttachment,
	/// Layout tracker for `selection`.
	pub(crate) selection_layout: vk::ImageLayout,
	/// Lazy single-sample G-buffer for SSR: `[normal_roughness, f0_mask, depth]`.
	pub(crate) gbuffer: Option<[RenderAttachment; 3]>,
	/// Layout tracker for `gbuffer[0..2]`.
	pub(crate) gbuffer_layout: vk::ImageLayout,
	/// Lazy single-sample depth buffer for translucent draws consumed by DoF.
	pub(crate) dof_depth: Option<RenderAttachment>,
	pub(crate) shadow: Option<RenderAttachment>,
	pub(crate) refraction: Option<RenderAttachment>,
	pub(crate) refraction_depth: Option<RenderAttachment>,
	pub(crate) msaa: Option<[RenderAttachment; 2]>,
	/// Sample count `msaa` was allocated for; recreated when it changes.
	msaa_samples: vk::SampleCountFlags,
	peel_depths: Vec<RenderAttachment>,
	peel_samples: vk::SampleCountFlags,
}

impl RenderTarget {
	pub(in crate::runtime) fn new(device: &Arc<Device>, width: u32, height: u32) -> Result<Self> {
		if !device.optimal_format_supports(
			RENDER_DEPTH_FORMAT,
			vk::FormatFeatureFlagBits::DEPTH_STENCIL_ATTACHMENT_BIT
				| vk::FormatFeatureFlagBits::SAMPLED_IMAGE_BIT,
		) {
			return Err(Error::missing_capability(
				"sampleable D32 scene depth is required",
			));
		}
		// Color: R8G8B8A8_UNORM — color attachment, transfer src, sampled
		let color_usage = vk::ImageUsageFlagBits::COLOR_ATTACHMENT_BIT
			| vk::ImageUsageFlagBits::TRANSFER_SRC_BIT
			| vk::ImageUsageFlagBits::SAMPLED_BIT;
		let (color_image, mut color_alloc) = alloc_image(
			device,
			width,
			height,
			RENDER_COLOR_FORMAT,
			color_usage,
			vk::SampleCountFlagBits::_1_BIT,
			1,
		)?;
		let color_view = match create_view(
			device.raw(),
			color_image,
			RENDER_COLOR_FORMAT,
			vk::ImageAspectFlagBits::COLOR_BIT,
			1,
		) {
			Ok(v) => v,
			Err(e) => {
				unsafe {
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(color_image, &mut color_alloc))
				}??;
				return Err(e);
			}
		};

		// D32_SFLOAT is sampled with texel loads by the post resolve.
		let depth_usage = vk::ImageUsageFlagBits::DEPTH_STENCIL_ATTACHMENT_BIT
			| vk::ImageUsageFlagBits::TRANSFER_SRC_BIT
			| vk::ImageUsageFlagBits::SAMPLED_BIT;
		let (depth_image, mut depth_alloc) = match alloc_image(
			device,
			width,
			height,
			RENDER_DEPTH_FORMAT,
			depth_usage,
			vk::SampleCountFlagBits::_1_BIT,
			1,
		) {
			Ok(pair) => pair,
			Err(e) => {
				unsafe {
					device.destroy_image_view(color_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(color_image, &mut color_alloc))??;
				}
				return Err(e);
			}
		};
		let depth_view = match create_view(
			device.raw(),
			depth_image,
			RENDER_DEPTH_FORMAT,
			vk::ImageAspectFlagBits::DEPTH_BIT,
			1,
		) {
			Ok(v) => v,
			Err(e) => {
				unsafe {
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(depth_image, &mut depth_alloc))??;
					device.destroy_image_view(color_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(color_image, &mut color_alloc))??;
				}
				return Err(e);
			}
		};

		// Readback buffer: host-visible, width * height * 4 bytes
		let readback_bytes = (width as u64)
			.checked_mul(height as u64)
			.and_then(|pixels| pixels.checked_mul(4))
			.ok_or_else(|| Error::out_of_range("render target readback size overflows u64"))?;
		let buf_info = vk::BufferCreateInfo::new()
			.set_size(readback_bytes)
			.set_usage(vk::BufferUsageFlagBits::TRANSFER_DST_BIT)
			.set_sharing_mode(vk::SharingMode::EXCLUSIVE);
		let alloc_info = vk::mem::AllocationCreateInfo::new()
			.set_usage(vk::mem::MemoryUsage::PreferHost)
			.set_host_access(vk::mem::HostAccess::Random)
			.set_required_flags(vk::MemoryPropertyFlagBits::HOST_VISIBLE_BIT);
		let (readback, mut readback_alloc) = match unsafe {
			device
				.allocator()
				.with_allocator(|a| a.create_buffer_with_options(&buf_info, &alloc_info))
		} {
			Ok(Ok(pair)) => pair,
			Ok(Err(source)) | Err(source) => {
				unsafe {
					device.destroy_image_view(depth_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(depth_image, &mut depth_alloc))??;
					device.destroy_image_view(color_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(color_image, &mut color_alloc))??;
				}
				return Err(Error::backend_failure(
					"Vulkan",
					"render target readback buffer allocation",
					source,
				));
			}
		};

		// HDR intermediate: R16G16B16A16_SFLOAT — scene color attachment (mip 0),
		// downsampled into a mip chain before the post resolve for HDR bloom and
		// screen-space indirect bounce sampling.
		let mut hdr_usage = vk::ImageUsageFlagBits::COLOR_ATTACHMENT_BIT
			| vk::ImageUsageFlagBits::SAMPLED_BIT
			| vk::ImageUsageFlagBits::TRANSFER_SRC_BIT;
		let hdr_mip_levels = if device.optimal_format_supports(
			RENDER_HDR_FORMAT,
			vk::FormatFeatureFlagBits::BLIT_SRC_BIT
				| vk::FormatFeatureFlagBits::BLIT_DST_BIT
				| vk::FormatFeatureFlagBits::SAMPLED_IMAGE_FILTER_LINEAR_BIT,
		) {
			hdr_usage = hdr_usage | vk::ImageUsageFlagBits::TRANSFER_DST_BIT;
			(width.max(height).ilog2() + 1).min(5)
		} else {
			1
		};
		let (hdr_image, mut hdr_alloc) = match alloc_image(
			device,
			width,
			height,
			RENDER_HDR_FORMAT,
			hdr_usage,
			vk::SampleCountFlagBits::_1_BIT,
			hdr_mip_levels,
		) {
			Ok(pair) => pair,
			Err(e) => {
				unsafe {
					device.destroy_image_view(depth_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(depth_image, &mut depth_alloc))??;
					device.destroy_image_view(color_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(color_image, &mut color_alloc))??;
					device
						.allocator()
						.with_allocator(|a| a.destroy_buffer(readback, &mut readback_alloc))??;
				}
				return Err(e);
			}
		};
		let hdr_view = match create_view(
			device.raw(),
			hdr_image,
			RENDER_HDR_FORMAT,
			vk::ImageAspectFlagBits::COLOR_BIT,
			1,
		) {
			Ok(v) => v,
			Err(e) => {
				unsafe {
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(hdr_image, &mut hdr_alloc))??;
					device.destroy_image_view(depth_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(depth_image, &mut depth_alloc))??;
					device.destroy_image_view(color_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(color_image, &mut color_alloc))??;
					device
						.allocator()
						.with_allocator(|a| a.destroy_buffer(readback, &mut readback_alloc))??;
				}
				return Err(e);
			}
		};
		let hdr_sample_view = match create_view(
			device.raw(),
			hdr_image,
			RENDER_HDR_FORMAT,
			vk::ImageAspectFlagBits::COLOR_BIT,
			hdr_mip_levels,
		) {
			Ok(v) => v,
			Err(e) => {
				unsafe {
					device.destroy_image_view(hdr_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(hdr_image, &mut hdr_alloc))??;
					device.destroy_image_view(depth_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(depth_image, &mut depth_alloc))??;
					device.destroy_image_view(color_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(color_image, &mut color_alloc))??;
					device
						.allocator()
						.with_allocator(|a| a.destroy_buffer(readback, &mut readback_alloc))??;
				}
				return Err(e);
			}
		};

		let selection = match RenderAttachment::new(
			device,
			[width, height],
			vk::SampleCountFlagBits::_1_BIT,
			RENDER_SELECTION_FORMAT,
			vk::ImageUsageFlagBits::COLOR_ATTACHMENT_BIT | vk::ImageUsageFlagBits::SAMPLED_BIT,
			vk::ImageAspectFlagBits::COLOR_BIT,
		) {
			Ok(att) => att,
			Err(e) => {
				unsafe {
					device.destroy_image_view(hdr_sample_view, None)?;
					device.destroy_image_view(hdr_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(hdr_image, &mut hdr_alloc))??;
					device.destroy_image_view(depth_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(depth_image, &mut depth_alloc))??;
					device.destroy_image_view(color_view, None)?;
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(color_image, &mut color_alloc))??;
					device
						.allocator()
						.with_allocator(|a| a.destroy_buffer(readback, &mut readback_alloc))??;
				}
				return Err(e);
			}
		};

		Ok(Self {
			device: device.clone(),
			color_image,
			color_view,
			color_allocation: Some(color_alloc),
			hdr_image,
			hdr_view,
			hdr_sample_view,
			hdr_mip_levels,
			hdr_allocation: Some(hdr_alloc),
			depth_image,
			depth_view,
			depth_allocation: Some(depth_alloc),
			readback,
			readback_allocation: Some(readback_alloc),
			width,
			height,
			color_layout: vk::ImageLayout::UNDEFINED,
			hdr_layout: vk::ImageLayout::UNDEFINED,
			selection,
			selection_layout: vk::ImageLayout::UNDEFINED,
			gbuffer: None,
			gbuffer_layout: vk::ImageLayout::UNDEFINED,
			dof_depth: None,
			msaa: None,
			msaa_samples: vk::SampleCountFlagBits::_1_BIT,
			peel_depths: Vec::new(),
			peel_samples: vk::SampleCountFlagBits::_1_BIT,
			refraction: None,
			refraction_depth: None,
			shadow: None,
		})
	}

	pub(in crate::runtime) fn ensure_multisample(
		&mut self,
		samples: vk::SampleCountFlags,
	) -> Result<()> {
		if self.msaa.is_some() && self.msaa_samples != samples {
			// A target reaches this call only after its last consumer has
			// retired, so dropping the attachments frees them safely.
			self.msaa = None;
		}
		if self.msaa.is_none() {
			let color = RenderAttachment::new(
				&self.device,
				[self.width, self.height],
				samples,
				RENDER_HDR_FORMAT,
				vk::ImageUsageFlagBits::COLOR_ATTACHMENT_BIT,
				vk::ImageAspectFlagBits::COLOR_BIT,
			)?;
			let depth = RenderAttachment::new(
				&self.device,
				[self.width, self.height],
				samples,
				RENDER_DEPTH_FORMAT,
				if self
					.device
					.supports_multisampled_peeling([self.width, self.height], samples)
				{
					PEEL_DEPTH_USAGE
				} else {
					vk::ImageUsageFlagBits::DEPTH_STENCIL_ATTACHMENT_BIT
				},
				vk::ImageAspectFlagBits::DEPTH_BIT,
			)?;
			self.msaa = Some([color, depth]);
			self.msaa_samples = samples;
		}
		Ok(())
	}

	pub(super) fn ensure_peel_depths(
		&mut self,
		samples: vk::SampleCountFlags,
		layer_count: usize,
	) -> Result<()> {
		if self.peel_samples != samples {
			// A slot reaches this call only after its last consumer has retired.
			self.peel_depths.clear();
			self.peel_samples = samples;
		}
		while self.peel_depths.len() < layer_count {
			self.peel_depths.push(RenderAttachment::new(
				&self.device,
				[self.width, self.height],
				samples,
				RENDER_DEPTH_FORMAT,
				PEEL_DEPTH_USAGE,
				vk::ImageAspectFlagBits::DEPTH_BIT,
			)?);
		}
		Ok(())
	}

	pub(super) fn peel_depths(&self, count: usize) -> &[RenderAttachment] {
		&self.peel_depths[..count]
	}

	pub(crate) fn ensure_gbuffer(&mut self) -> Result<[vk::ImageView; 2]> {
		if let Some([normal, f0, _]) = &self.gbuffer {
			return Ok([normal.view, f0.view]);
		}
		let color_usage =
			vk::ImageUsageFlagBits::COLOR_ATTACHMENT_BIT | vk::ImageUsageFlagBits::SAMPLED_BIT;
		let normal = RenderAttachment::new(
			&self.device,
			[self.width, self.height],
			vk::SampleCountFlagBits::_1_BIT,
			RENDER_HDR_FORMAT,
			color_usage,
			vk::ImageAspectFlagBits::COLOR_BIT,
		)?;
		let f0 = RenderAttachment::new(
			&self.device,
			[self.width, self.height],
			vk::SampleCountFlagBits::_1_BIT,
			RENDER_HDR_FORMAT,
			color_usage,
			vk::ImageAspectFlagBits::COLOR_BIT,
		)?;
		let depth = RenderAttachment::new(
			&self.device,
			[self.width, self.height],
			vk::SampleCountFlagBits::_1_BIT,
			RENDER_DEPTH_FORMAT,
			vk::ImageUsageFlagBits::DEPTH_STENCIL_ATTACHMENT_BIT,
			vk::ImageAspectFlagBits::DEPTH_BIT,
		)?;
		let views = [normal.view, f0.view];
		self.gbuffer = Some([normal, f0, depth]);
		self.gbuffer_layout = vk::ImageLayout::UNDEFINED;
		Ok(views)
	}

	pub(crate) fn ensure_dof_depth(&mut self) -> Result<vk::ImageView> {
		if let Some(depth) = &self.dof_depth {
			return Ok(depth.view);
		}
		let depth = RenderAttachment::new(
			&self.device,
			[self.width, self.height],
			vk::SampleCountFlagBits::_1_BIT,
			RENDER_DEPTH_FORMAT,
			vk::ImageUsageFlagBits::DEPTH_STENCIL_ATTACHMENT_BIT | vk::ImageUsageFlagBits::SAMPLED_BIT,
			vk::ImageAspectFlagBits::DEPTH_BIT,
		)?;
		let view = depth.view;
		self.dof_depth = Some(depth);
		Ok(view)
	}

	pub(crate) fn ensure_refraction_image(&mut self) -> Result<vk::ImageView> {
		if let Some(image) = &self.refraction {
			return Ok(image.view);
		}
		let mut usage = vk::ImageUsageFlagBits::TRANSFER_DST_BIT | vk::ImageUsageFlagBits::SAMPLED_BIT;
		let mut mip_levels = 1;
		if self.device.optimal_format_supports(
			RENDER_HDR_FORMAT,
			vk::FormatFeatureFlagBits::BLIT_SRC_BIT
				| vk::FormatFeatureFlagBits::BLIT_DST_BIT
				| vk::FormatFeatureFlagBits::SAMPLED_IMAGE_FILTER_LINEAR_BIT,
		) {
			mip_levels = self.width.max(self.height).ilog2() + 1;
			usage = usage | vk::ImageUsageFlagBits::TRANSFER_SRC_BIT;
		}
		let image = RenderAttachment::new_with_mips(
			&self.device,
			[self.width, self.height],
			vk::SampleCountFlagBits::_1_BIT,
			RENDER_HDR_FORMAT,
			usage,
			vk::ImageAspectFlagBits::COLOR_BIT,
			mip_levels,
		)?;
		let view = image.view;
		self.refraction = Some(image);
		Ok(view)
	}

	pub(crate) fn ensure_refraction_depth(&mut self) -> Result<vk::ImageView> {
		if let Some(image) = &self.refraction_depth {
			return Ok(image.view);
		}
		let image = RenderAttachment::new(
			&self.device,
			[self.width, self.height],
			vk::SampleCountFlagBits::_1_BIT,
			RENDER_DEPTH_FORMAT,
			vk::ImageUsageFlagBits::TRANSFER_DST_BIT | vk::ImageUsageFlagBits::SAMPLED_BIT,
			vk::ImageAspectFlagBits::DEPTH_BIT,
		)?;
		let view = image.view;
		self.refraction_depth = Some(image);
		Ok(view)
	}

	pub(crate) fn ensure_shadow_map(&mut self) -> Result<vk::ImageView> {
		if let Some(map) = &self.shadow {
			return Ok(map.view);
		}
		let map = RenderAttachment::new(
			&self.device,
			[SCENE_SHADOW_SIZE; 2],
			vk::SampleCountFlagBits::_1_BIT,
			RENDER_DEPTH_FORMAT,
			vk::ImageUsageFlagBits::DEPTH_STENCIL_ATTACHMENT_BIT | vk::ImageUsageFlagBits::SAMPLED_BIT,
			vk::ImageAspectFlagBits::DEPTH_BIT,
		)?;
		let view = map.view;
		self.shadow = Some(map);
		Ok(view)
	}

	/// Read back the color buffer into a host `Vec<u8>` after the producer event
	/// has completed. Flushes and maps the readback buffer for a single frame.
	///
	/// # Safety
	/// The caller must ensure the readback buffer is not in active GPU use.
	pub(crate) fn read_color_rgba8(&self) -> Result<Vec<u8>> {
		let alloc = self
			.readback_allocation
			.as_ref()
			.ok_or_else(|| Error::failed_precondition("render target readback allocation is gone"))?;
		// SAFETY: the caller contract makes this readback buffer idle; the
		// allocation is live and uniquely owned by this render target.
		let ptr = unsafe { self.device.allocator().with_allocator(|a| a.map(alloc)) }
			.map_err(|s| Error::backend_failure("Vulkan", "render target readback map", s))?;
		let byte_count = (self.width as usize) * (self.height as usize) * 4;
		let result =
			unsafe { std::slice::from_raw_parts(ptr.map_err(Error::from)?.cast::<u8>(), byte_count) }
				.to_vec();
		// SAFETY: balances the map above; the copied Vec owns all read bytes.
		unsafe {
			self
				.device
				.allocator()
				.with_allocator(|a| a.unmap(alloc))??;
		}
		Ok(result)
	}

	pub(crate) const fn readback_buffer(&self) -> vk::Buffer {
		self.readback
	}
}

impl Drop for RenderTarget {
	fn drop(&mut self) {
		unsafe {
			let _ = self.device.destroy_image_view(self.depth_view, None);
			if let Some(mut alloc) = self.depth_allocation.take() {
				let _ = self
					.device
					.allocator()
					.with_allocator(|a| a.destroy_image(self.depth_image, &mut alloc));
			}
			let _ = self.device.destroy_image_view(self.color_view, None);
			if let Some(mut alloc) = self.color_allocation.take() {
				let _ = self
					.device
					.allocator()
					.with_allocator(|a| a.destroy_image(self.color_image, &mut alloc));
			}
			let _ = self.device.destroy_image_view(self.hdr_sample_view, None);
			let _ = self.device.destroy_image_view(self.hdr_view, None);
			if let Some(mut alloc) = self.hdr_allocation.take() {
				let _ = self
					.device
					.allocator()
					.with_allocator(|a| a.destroy_image(self.hdr_image, &mut alloc));
			}
			if let Some(mut alloc) = self.readback_allocation.take() {
				let _ = self
					.device
					.allocator()
					.with_allocator(|a| a.destroy_buffer(self.readback, &mut alloc));
			}
		}
	}
}

pub(crate) struct RenderAttachment {
	device: Arc<Device>,
	pub(crate) image: vk::Image,
	pub(crate) view: vk::ImageView,
	pub(crate) mip_levels: u32,
	allocation: vk::mem::Allocation,
}

impl RenderAttachment {
	fn new(
		device: &Arc<Device>,
		extent: [u32; 2],
		samples: vk::SampleCountFlags,
		format: vk::Format,
		usage: vk::ImageUsageFlags,
		aspect: vk::ImageAspectFlags,
	) -> Result<Self> {
		Self::new_with_mips(device, extent, samples, format, usage, aspect, 1)
	}

	fn new_with_mips(
		device: &Arc<Device>,
		[width, height]: [u32; 2],
		samples: vk::SampleCountFlags,
		format: vk::Format,
		usage: vk::ImageUsageFlags,
		aspect: vk::ImageAspectFlags,
		mip_levels: u32,
	) -> Result<Self> {
		let (image, mut allocation) =
			alloc_image(device, width, height, format, usage, samples, mip_levels)?;
		match create_view(device.raw(), image, format, aspect, mip_levels) {
			Ok(view) => Ok(Self {
				device: device.clone(),
				image,
				view,
				mip_levels,
				allocation,
			}),
			Err(error) => {
				unsafe {
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(image, &mut allocation))
				}??;
				Err(error)
			}
		}
	}
}

impl Drop for RenderAttachment {
	fn drop(&mut self) {
		// Target leases retain these attachments until the exact producer retires.
		unsafe {
			let _ = self.device.destroy_image_view(self.view, None);
			let _ = self
				.device
				.allocator()
				.with_allocator(|a| a.destroy_image(self.image, &mut self.allocation));
		}
	}
}

fn alloc_image(
	device: &Arc<Device>,
	width: u32,
	height: u32,
	format: vk::Format,
	usage: vk::ImageUsageFlags,
	samples: vk::SampleCountFlags,
	mip_levels: u32,
) -> Result<(vk::Image, vk::mem::Allocation)> {
	let info = vk::ImageCreateInfo::new()
		.set_image_type(vk::ImageType::_2D)
		.set_format(format)
		.set_extent(vk::Extent3D {
			width,
			height,
			depth: 1,
		})
		.set_mip_levels(mip_levels)
		.set_array_layers(1)
		.set_samples(samples)
		.set_tiling(vk::ImageTiling::OPTIMAL)
		.set_usage(usage)
		.set_sharing_mode(vk::SharingMode::EXCLUSIVE)
		.set_initial_layout(vk::ImageLayout::UNDEFINED);
	let alloc_info = vk::mem::AllocationCreateInfo::new()
		.set_usage(vk::mem::MemoryUsage::PreferDevice)
		.set_required_flags(vk::MemoryPropertyFlagBits::DEVICE_LOCAL_BIT);
	unsafe {
		device
			.allocator()
			.with_allocator(|a| a.create_image_with_options(&info, &alloc_info))
	}
	.map_err(|s| Error::backend_failure("Vulkan", "render target image allocation", s))?
	.map_err(|s| Error::backend_failure("Vulkan", "render target image allocation", s))
}

fn create_view(
	device: &vk::Device,
	image: vk::Image,
	format: vk::Format,
	aspect: vk::ImageAspectFlags,
	mip_levels: u32,
) -> Result<vk::ImageView> {
	let range = vk::ImageSubresourceRange::new()
		.set_aspect_mask(aspect)
		.set_level_count(mip_levels)
		.set_layer_count(1);
	let info = vk::ImageViewCreateInfo::new()
		.set_image(image)
		.set_view_type(vk::ImageViewType::_2D)
		.set_format(format)
		.set_subresource_range(range);
	unsafe { device.create_image_view(&info, None) }
		.map_err(|s| Error::backend_failure("Vulkan", "render target image-view creation", s))
}

pub(crate) struct NativeRgbaImage {
	device: Arc<Device>,
	pub(in crate::runtime) handle: vk::Image,
	pub(in crate::runtime) view: vk::ImageView,
	allocation: Option<vk::mem::Allocation>,
	pub(in crate::runtime) width: u32,
	pub(in crate::runtime) height: u32,
	pub(crate) mip_levels: u32,
}

impl NativeRgbaImage {
	pub(in crate::runtime) fn new(
		device: &Arc<Device>,
		width: u32,
		height: u32,
		format: vk::Format,
		mip_levels: u32,
	) -> Result<Self> {
		if matches!(
			format,
			vk::Format::R8G8B8A8_SRGB | vk::Format::R16G16B16A16_SFLOAT
		) && !device.optimal_format_supports(
			format,
			vk::FormatFeatureFlagBits::SAMPLED_IMAGE_BIT
				| vk::FormatFeatureFlagBits::SAMPLED_IMAGE_FILTER_LINEAR_BIT
				| vk::FormatFeatureFlagBits::TRANSFER_SRC_BIT
				| vk::FormatFeatureFlagBits::TRANSFER_DST_BIT,
		) {
			return Err(Error::missing_capability(
				"Vulkan device lacks filterable sampled image support for the requested color format",
			));
		}
		let info = vk::ImageCreateInfo::new()
			.set_image_type(vk::ImageType::_2D)
			.set_format(format)
			.set_extent(vk::Extent3D {
				width,
				height,
				depth: 1,
			})
			.set_mip_levels(mip_levels)
			.set_array_layers(1)
			.set_samples(vk::SampleCountFlagBits::_1_BIT)
			.set_tiling(vk::ImageTiling::OPTIMAL)
			.set_usage(
				vk::ImageUsageFlagBits::TRANSFER_DST_BIT
					| vk::ImageUsageFlagBits::TRANSFER_SRC_BIT
					| vk::ImageUsageFlagBits::SAMPLED_BIT,
			)
			.set_sharing_mode(vk::SharingMode::EXCLUSIVE)
			.set_initial_layout(vk::ImageLayout::UNDEFINED);
		let allocation_info = vk::mem::AllocationCreateInfo::new()
			.set_usage(vk::mem::MemoryUsage::PreferDevice)
			.set_required_flags(vk::MemoryPropertyFlagBits::DEVICE_LOCAL_BIT);
		let (handle, allocation) = unsafe {
			device
				.allocator()
				.with_allocator(|a| a.create_image_with_options(&info, &allocation_info))
		}
		.map_err(|source| Error::backend_failure("Vulkan", "RGBA texture-image allocation", source))?
		.map_err(|source| Error::backend_failure("Vulkan", "RGBA texture-image allocation", source))?;
		let range = vk::ImageSubresourceRange::new()
			.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
			.set_level_count(mip_levels)
			.set_layer_count(1);
		let view_info = vk::ImageViewCreateInfo::new()
			.set_image(handle)
			.set_view_type(vk::ImageViewType::_2D)
			.set_format(format)
			.set_subresource_range(range);
		let view = match unsafe { device.create_image_view(&view_info, None) } {
			Ok(view) => view,
			Err(source) => {
				let mut allocation = allocation;
				unsafe {
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(handle, &mut allocation))
				}??;
				return Err(Error::backend_failure(
					"Vulkan",
					"RGBA texture-image view creation",
					source,
				));
			}
		};
		Ok(Self {
			device: device.clone(),
			handle,
			view,
			allocation: Some(allocation),
			width,
			height,
			mip_levels,
		})
	}

	/// Record the level-zero copy and the optional chain of filtered blits.
	pub(in crate::runtime) fn record_upload(
		&self,
		buffer: vk::Buffer,
	) -> Result<crate::runtime::RecordedCommandBuffer> {
		let handle = self.handle;
		let Self {
			width,
			height,
			mip_levels,
			..
		} = *self;
		self.device.record_compute_commands(|command| {
			let range = vk::ImageSubresourceRange::new()
				.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
				.set_level_count(mip_levels)
				.set_layer_count(1);
			let transfer_stages = if mip_levels > 1 {
				vk::PipelineStageFlagBits2::COPY_BIT | vk::PipelineStageFlagBits2::BLIT_BIT
			} else {
				vk::PipelineStageFlagBits2::COPY_BIT
			};
			let record_barriers = |barriers: &[vk::ImageMemoryBarrier2]| unsafe {
				self.device.pipeline_barrier(
					command,
					&vk::DependencyInfo::new()
						.set_image_memory_barriers(barriers)
						.map_err(Error::from)?,
				)
			};
			let to_transfer = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::NONE)
				.set_dst_stage_mask(transfer_stages)
				.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
				.set_old_layout(vk::ImageLayout::UNDEFINED)
				.set_new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
				.set_image(handle)
				.set_subresource_range(range);
			record_barriers(&[to_transfer])?;
			let copy = vk::BufferImageCopy::new()
				.set_image_subresource(
					vk::ImageSubresourceLayers::new()
						.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
						.set_layer_count(1),
				)
				.set_image_extent(vk::Extent3D {
					width,
					height,
					depth: 1,
				});
			unsafe {
				self.device.cmd_copy_buffer_to_image(
					command,
					buffer,
					handle,
					vk::ImageLayout::TRANSFER_DST_OPTIMAL,
					&[copy],
				)
			}?;

			let layer = |level| {
				vk::ImageSubresourceLayers::new()
					.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
					.set_mip_level(level)
					.set_layer_count(1)
			};
			let offsets = |level: u32| {
				[
					vk::Offset3D::new(),
					vk::Offset3D {
						x: (width >> level).max(1) as i32,
						y: (height >> level).max(1) as i32,
						z: 1,
					},
				]
			};
			for level in 1..mip_levels {
				let source_level = level - 1;
				let source_ready = vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(transfer_stages)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::BLIT_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
					.set_old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
					.set_new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
					.set_image(handle)
					.set_subresource_range(range.set_base_mip_level(source_level).set_level_count(1));
				record_barriers(&[source_ready])?;
				let blit = vk::ImageBlit::new()
					.set_src_subresource(layer(source_level))
					.set_src_offsets(offsets(source_level))
					.set_dst_subresource(layer(level))
					.set_dst_offsets(offsets(level));
				unsafe {
					self.device.cmd_blit_image(
						command,
						handle,
						vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
						handle,
						vk::ImageLayout::TRANSFER_DST_OPTIMAL,
						&[blit],
						vk::Filter::LINEAR,
					)
				}?;
			}
			let to_read = |old_layout, range| {
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(transfer_stages)
					.set_src_access_mask(
						vk::AccessFlagBits2::TRANSFER_WRITE_BIT | vk::AccessFlagBits2::TRANSFER_READ_BIT,
					)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(old_layout)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(handle)
					.set_subresource_range(range)
			};
			let last = to_read(
				vk::ImageLayout::TRANSFER_DST_OPTIMAL,
				range.set_base_mip_level(mip_levels - 1).set_level_count(1),
			);
			if mip_levels > 1 {
				let sources = to_read(
					vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
					range.set_level_count(mip_levels - 1),
				);
				record_barriers(&[sources, last])?;
			} else {
				record_barriers(&[last])?;
			}
			Ok(())
		})
	}

	pub(crate) const fn view(&self) -> vk::ImageView {
		self.view
	}
}

impl Drop for NativeRgbaImage {
	fn drop(&mut self) {
		let _ = unsafe { self.device.destroy_image_view(self.view, None) };
		if let Some(mut allocation) = self.allocation.take() {
			let _ = unsafe {
				self
					.device
					.allocator()
					.with_allocator(|a| a.destroy_image(self.handle, &mut allocation))
			};
		}
	}
}
