use std::sync::Arc;

use crate::{Error, Result};

use super::pipeline::render::{
	RENDER_COLOR_FORMAT, RENDER_DEPTH_FORMAT, RENDER_HDR_FORMAT, RENDER_PICK_FORMAT,
	RENDER_SELECTION_FORMAT,
};
use crate::runtime::Device;

pub(crate) const SCENE_SHADOW_CASCADES: usize = 4;
pub(in crate::runtime) const SAMPLED_SCENE_DEPTH_USAGE: vk::ImageUsageFlags =
	vk::ImageUsageFlags::from_raw(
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
	pub(crate) color_supports_storage: bool,
	color_allocation: Option<vk::mem::Allocation>,
	pub(crate) hdr_image: vk::Image,
	pub(crate) hdr_view: vk::ImageView,
	pub(crate) hdr_sample_view: vk::ImageView,
	/// Per-mip storage views for levels `1..hdr_mip_levels` (empty when the device
	/// lacks formatless storage-image writes on `RENDER_HDR_FORMAT`).
	pub(crate) hdr_mip_views: Vec<vk::ImageView>,
	pub(crate) hdr_mip_levels: u32,
	hdr_allocation: Option<vk::mem::Allocation>,
	pub(crate) depth_image: vk::Image,
	pub(crate) depth_view: vk::ImageView,
	depth_allocation: Option<vk::mem::Allocation>,
	/// Host-visible readback buffer: `width * height * 4` bytes of display
	/// color plus an aligned tail with the deepest HDR mip for metering.
	readback: vk::Buffer,
	readback_allocation: Option<vk::mem::Allocation>,
	/// Byte offset of the meter region inside `readback` (RGBA16F texels of
	/// the deepest HDR mip). Zero-sized region when no mip chain exists.
	meter_offset: u64,
	/// Deepest HDR mip extent; `[0, 0]` when the format admits no blit chain.
	meter_dims: [u32; 2],
	/// True when `readback` reserves full-resolution RGBA8 color storage.
	color_readback: bool,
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
	/// Lazy full-res `R16G16_SFLOAT` per-object rigid + skinned motion vector buffer (Wave 4D).
	pub(crate) velocity: Option<RenderAttachment>,
	/// Lazy conservative min/max depth Hi-Z pyramid (`R32G32_SFLOAT`, full mip chain
	/// from `(width/2).max(1) × (height/2).max(1)` down to `1×1`) used for
	/// two-phase GPU occlusion culling (.y max) and Hi-Z SSR (.x min).
	pub(crate) hiz: Option<HizPyramid>,
	/// Lazy half-resolution & bloom-pyramid attachments for compute post FX.
	pub(crate) post_compute: Option<PostComputeTargets>,
	/// Lazy GPU `R32_UINT` Node-ID pick target & host-visible readback buffer.
	pub(crate) pick: Option<PickTarget>,
	pub(crate) shadow: Option<(u32, RenderAttachment)>,
	pub(crate) refraction: Option<RenderAttachment>,
	pub(crate) refraction_depth: Option<RenderAttachment>,
	pub(crate) msaa: Option<[RenderAttachment; 2]>,
	/// Sample count `msaa` was allocated for; recreated when it changes.
	msaa_samples: vk::SampleCountFlags,
	peel_depths: Vec<RenderAttachment>,
	peel_samples: vk::SampleCountFlags,
}

impl RenderTarget {
	pub(in crate::runtime) fn new_with_readback(
		device: &Arc<Device>,
		width: u32,
		height: u32,
		color_readback: bool,
	) -> Result<Self> {
		if !device.optimal_format_supports(
			RENDER_DEPTH_FORMAT,
			vk::FormatFeatureFlagBits::DEPTH_STENCIL_ATTACHMENT_BIT
				| vk::FormatFeatureFlagBits::SAMPLED_IMAGE_BIT,
		) {
			return Err(Error::missing_capability(
				"sampleable D32 scene depth is required",
			));
		}
		// Color: R8G8B8A8_UNORM — color attachment, transfer src, sampled, plus
		// optional storage writes for full-res TAA compute resolve.
		let color_supports_storage = device.optimal_format_supports(
			RENDER_COLOR_FORMAT,
			vk::FormatFeatureFlagBits::STORAGE_IMAGE_BIT,
		);
		let mut color_usage = vk::ImageUsageFlagBits::COLOR_ATTACHMENT_BIT
			| vk::ImageUsageFlagBits::TRANSFER_SRC_BIT
			| vk::ImageUsageFlagBits::SAMPLED_BIT;
		if color_supports_storage {
			color_usage = color_usage | vk::ImageUsageFlagBits::STORAGE_BIT;
		}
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

		// HDR mip count is decided here so the readback tail can reserve the
		// auto-exposure meter region (the deepest mip copied to host).
		let mut hdr_usage = vk::ImageUsageFlagBits::COLOR_ATTACHMENT_BIT
			| vk::ImageUsageFlagBits::SAMPLED_BIT
			| vk::ImageUsageFlagBits::TRANSFER_SRC_BIT;
		let hdr_storage_req = vk::FormatFeatureFlagBits2::STORAGE_IMAGE_BIT
			| vk::FormatFeatureFlagBits2::STORAGE_WRITE_WITHOUT_FORMAT_BIT;
		let hdr_storage_ok = device.optimal_format_supports2(RENDER_HDR_FORMAT, hdr_storage_req);
		let hdr_mip_levels = if device.optimal_format_supports(
			RENDER_HDR_FORMAT,
			vk::FormatFeatureFlagBits::BLIT_SRC_BIT
				| vk::FormatFeatureFlagBits::BLIT_DST_BIT
				| vk::FormatFeatureFlagBits::SAMPLED_IMAGE_FILTER_LINEAR_BIT,
		) {
			hdr_usage = hdr_usage | vk::ImageUsageFlagBits::TRANSFER_DST_BIT;
			if hdr_storage_ok {
				hdr_usage = hdr_usage | vk::ImageUsageFlagBits::STORAGE_BIT;
			}
			(width.max(height).ilog2() + 1).min(5)
		} else {
			1
		};
		let meter_dims = if hdr_mip_levels > 1 {
			[
				(width >> (hdr_mip_levels - 1)).max(1),
				(height >> (hdr_mip_levels - 1)).max(1),
			]
		} else {
			[0, 0]
		};

		// Readback buffer: when `color_readback` is enabled, reserve
		// `width * height * 4` bytes for display color plus an 8-byte-aligned
		// tail for the deepest HDR mip (RGBA16F) exposure meter. Interactive
		// viewports that present on-GPU skip the color region entirely.
		let color_bytes = if color_readback {
			(width as u64)
				.checked_mul(height as u64)
				.and_then(|pixels| pixels.checked_mul(4))
				.ok_or_else(|| Error::out_of_range("render target readback size overflows u64"))?
		} else {
			0
		};
		let meter_offset = (color_bytes + 7) & !7;
		let meter_bytes = u64::from(meter_dims[0])
			.checked_mul(u64::from(meter_dims[1]))
			.and_then(|pixels| pixels.checked_mul(8))
			.ok_or_else(|| Error::out_of_range("render target meter size overflows u64"))?;
		let readback_bytes = (meter_offset + meter_bytes).max(16);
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

		let mut hdr_mip_views = Vec::new();
		if hdr_storage_ok && hdr_mip_levels > 1 {
			for level in 1..hdr_mip_levels {
				let range = vk::ImageSubresourceRange::new()
					.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
					.set_base_mip_level(level)
					.set_level_count(1)
					.set_layer_count(1);
				let info = vk::ImageViewCreateInfo::new()
					.set_image(hdr_image)
					.set_view_type(vk::ImageViewType::_2D)
					.set_format(RENDER_HDR_FORMAT)
					.set_subresource_range(range);
				match unsafe { device.raw().create_image_view(&info, None) } {
					Ok(v) => hdr_mip_views.push(v),
					Err(s) => {
						unsafe {
							for v in hdr_mip_views {
								let _ = device.destroy_image_view(v, None);
							}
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
						return Err(Error::backend_failure(
							"Vulkan",
							"HDR mip storage image view creation",
							s,
						));
					}
				}
			}
		}

		Ok(Self {
			device: device.clone(),
			color_image,
			color_view,
			color_supports_storage,
			color_allocation: Some(color_alloc),
			hdr_image,
			hdr_view,
			hdr_sample_view,
			hdr_mip_views,
			hdr_mip_levels,
			hdr_allocation: Some(hdr_alloc),
			depth_image,
			depth_view,
			depth_allocation: Some(depth_alloc),
			readback,
			readback_allocation: Some(readback_alloc),
			meter_offset,
			meter_dims,
			color_readback,
			width,
			height,
			color_layout: vk::ImageLayout::UNDEFINED,
			hdr_layout: vk::ImageLayout::UNDEFINED,
			selection,
			selection_layout: vk::ImageLayout::UNDEFINED,
			gbuffer: None,
			gbuffer_layout: vk::ImageLayout::UNDEFINED,
			dof_depth: None,
			velocity: None,
			hiz: None,
			post_compute: None,
			pick: None,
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
					SAMPLED_SCENE_DEPTH_USAGE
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
				SAMPLED_SCENE_DEPTH_USAGE,
				vk::ImageAspectFlagBits::DEPTH_BIT,
			)?);
		}
		Ok(())
	}

	pub(super) fn peel_depths(&self, count: usize) -> &[RenderAttachment] {
		&self.peel_depths[..count]
	}

	/// Ensure single-sample peel layer 0 exists and return its depth view so
	/// DoF can reuse frontmost translucent depth directly without a separate pass.
	pub(crate) fn ensure_peel_layer0_view(&mut self) -> Result<vk::ImageView> {
		self.ensure_peel_depths(vk::SampleCountFlagBits::_1_BIT, 1)?;
		Ok(self.peel_depths[0].view)
	}

	pub(crate) fn ensure_velocity(&mut self) -> Result<(vk::Image, vk::ImageView)> {
		if let Some(vel) = &self.velocity {
			return Ok((vel.image, vel.view));
		}
		let vel = RenderAttachment::new(
			&self.device,
			[self.width, self.height],
			vk::SampleCountFlagBits::_1_BIT,
			vk::Format::R16G16_SFLOAT,
			vk::ImageUsageFlagBits::COLOR_ATTACHMENT_BIT | vk::ImageUsageFlagBits::SAMPLED_BIT,
			vk::ImageAspectFlagBits::COLOR_BIT,
		)?;
		let pair = (vel.image, vel.view);
		self.velocity = Some(vel);
		Ok(pair)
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

	pub(crate) fn ensure_shadow_map(&mut self, extent: u32) -> Result<vk::ImageView> {
		if let Some((allocated_extent, map)) = &self.shadow
			&& *allocated_extent == extent
		{
			return Ok(map.view);
		}
		// This slot has retired. Release the old map before allocating a larger one.
		self.shadow = None;
		let map = RenderAttachment::new(
			&self.device,
			[extent; 2],
			vk::SampleCountFlagBits::_1_BIT,
			RENDER_DEPTH_FORMAT,
			SAMPLED_SCENE_DEPTH_USAGE,
			vk::ImageAspectFlagBits::DEPTH_BIT,
		)?;
		let view = map.view;
		self.shadow = Some((extent, map));
		Ok(view)
	}

	/// Read back the color buffer into a host `Vec<u8>` after the producer event
	/// has completed. Flushes and maps the readback buffer for a single frame.
	///
	/// # Safety
	/// The caller must ensure the readback buffer is not in active GPU use.
	pub(crate) const fn has_color_readback(&self) -> bool {
		self.color_readback
	}

	pub(crate) fn read_color_rgba8(&self) -> Result<Vec<u8>> {
		if !self.color_readback {
			return Err(Error::failed_precondition(
				"render target was allocated without host color readback",
			));
		}
		self.read_region(0, (self.width as usize) * (self.height as usize) * 4)
	}

	/// Deepest-HDR-mip copy region inside the readback buffer —
	/// `(buffer_offset, width, height)` of the fp16 texel block — when the
	/// format admits the blit chain the frame meter needs.
	pub(crate) fn meter_region(&self) -> Option<(u64, u32, u32)> {
		(self.meter_dims[0] > 0).then_some((self.meter_offset, self.meter_dims[0], self.meter_dims[1]))
	}

	/// Read the meter region's RGBA16F texels. Same caller contract as
	/// [`Self::read_color_rgba8`]: the region must not be in active GPU use.
	pub(crate) fn read_meter_rgba16f(&self) -> Result<Vec<u8>> {
		self.read_region(
			self.meter_offset as usize,
			(self.meter_dims[0] as usize) * (self.meter_dims[1] as usize) * 8,
		)
	}

	fn read_region(&self, offset: usize, byte_count: usize) -> Result<Vec<u8>> {
		let alloc = self
			.readback_allocation
			.as_ref()
			.ok_or_else(|| Error::failed_precondition("render target readback allocation is gone"))?;
		// SAFETY: the caller contract makes this readback buffer idle; the
		// allocation is live and uniquely owned by this render target, and
		// offset + byte_count stays inside the allocated size.
		let ptr = unsafe { self.device.allocator().with_allocator(|a| a.map(alloc)) }
			.map_err(|s| Error::backend_failure("Vulkan", "render target readback map", s))?;
		let result = unsafe {
			std::slice::from_raw_parts(
				ptr.map_err(Error::from)?.cast::<u8>().add(offset),
				byte_count,
			)
		}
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

	/// Lazily allocate the conservative min/max depth Hi-Z pyramid (`R32G32_SFLOAT`).
	pub(crate) fn ensure_hiz(&mut self) -> Result<&HizPyramid> {
		if self.hiz.is_none() {
			self.hiz = Some(HizPyramid::new(&self.device, self.width, self.height)?);
		}
		Ok(self.hiz.as_ref().expect("hiz pyramid populated"))
	}

	pub(crate) fn hiz_mut(&mut self) -> Option<&mut HizPyramid> {
		self.hiz.as_mut()
	}

	/// Lazily allocate the half-res compute post-processing and bloom targets.
	pub(crate) fn ensure_post_compute(&mut self) -> Result<&PostComputeTargets> {
		if self.post_compute.is_none() {
			self.post_compute = Some(PostComputeTargets::new(
				&self.device,
				self.width,
				self.height,
			)?);
		}
		Ok(
			self
				.post_compute
				.as_ref()
				.expect("post compute targets populated"),
		)
	}

	pub(crate) fn post_compute_mut(&mut self) -> Option<&mut PostComputeTargets> {
		self.post_compute.as_mut()
	}

	/// Lazily allocate the GPU `R32_UINT` Node-ID pick target and host-visible
	/// readback buffer. Uses 1:1 extent for small viewports (≤ 512 px) and
	/// crisp half-resolution for larger viewports to keep readback tiny.
	pub(crate) fn ensure_pick(&mut self) -> Result<&PickTarget> {
		if self.pick.is_none() {
			let pick_w = if self.width > 512 {
				self.width.div_ceil(2)
			} else {
				self.width
			};
			let pick_h = if self.height > 512 {
				self.height.div_ceil(2)
			} else {
				self.height
			};
			self.pick = Some(PickTarget::new(&self.device, pick_w.max(1), pick_h.max(1))?);
		}
		Ok(self.pick.as_ref().expect("pick target populated"))
	}

	pub(crate) fn pick(&self) -> Option<&PickTarget> {
		self.pick.as_ref()
	}

	pub(crate) fn set_pick_has_data(&mut self, has_data: bool) {
		if let Some(pick) = &mut self.pick {
			pick.has_data = has_data;
		}
	}

	pub(crate) const fn readback_buffer(&self) -> vk::Buffer {
		self.readback
	}
}

/// Lazy GPU `R32_UINT` Node-ID pick target (`color` + `depth` + host-visible
/// readback buffer) owned by one [`RenderTarget`] slot.
pub(crate) struct PickTarget {
	device: Arc<Device>,
	pub(crate) color: RenderAttachment,
	pub(crate) depth: RenderAttachment,
	pub(crate) readback: vk::Buffer,
	readback_allocation: Option<vk::mem::Allocation>,
	pub(crate) width: u32,
	pub(crate) height: u32,
	pub(crate) has_data: bool,
}

impl PickTarget {
	fn new(device: &Arc<Device>, width: u32, height: u32) -> Result<Self> {
		let color = RenderAttachment::new(
			device,
			[width, height],
			vk::SampleCountFlagBits::_1_BIT,
			RENDER_PICK_FORMAT,
			vk::ImageUsageFlagBits::COLOR_ATTACHMENT_BIT | vk::ImageUsageFlagBits::TRANSFER_SRC_BIT,
			vk::ImageAspectFlagBits::COLOR_BIT,
		)?;
		let depth = RenderAttachment::new(
			device,
			[width, height],
			vk::SampleCountFlagBits::_1_BIT,
			RENDER_DEPTH_FORMAT,
			vk::ImageUsageFlagBits::DEPTH_STENCIL_ATTACHMENT_BIT,
			vk::ImageAspectFlagBits::DEPTH_BIT,
		)?;
		let bytes = u64::from(width)
			.checked_mul(u64::from(height))
			.and_then(|n| n.checked_mul(4))
			.ok_or_else(|| Error::out_of_range("pick target size overflows u64"))?
			.max(16);
		let buf_info = vk::BufferCreateInfo::new()
			.set_size(bytes)
			.set_usage(vk::BufferUsageFlagBits::TRANSFER_DST_BIT)
			.set_sharing_mode(vk::SharingMode::EXCLUSIVE);
		let alloc_info = vk::mem::AllocationCreateInfo::new()
			.set_usage(vk::mem::MemoryUsage::PreferHost)
			.set_host_access(vk::mem::HostAccess::Random)
			.set_required_flags(vk::MemoryPropertyFlagBits::HOST_VISIBLE_BIT);
		let (readback, readback_alloc) = unsafe {
			device
				.allocator()
				.with_allocator(|a| a.create_buffer_with_options(&buf_info, &alloc_info))
		}
		.map_err(|source| {
			Error::backend_failure("Vulkan", "pick target readback buffer allocation", source)
		})?
		.map_err(|source| {
			Error::backend_failure("Vulkan", "pick target readback buffer allocation", source)
		})?;
		Ok(Self {
			device: Arc::clone(device),
			color,
			depth,
			readback,
			readback_allocation: Some(readback_alloc),
			width,
			height,
			has_data: false,
		})
	}

	/// Read the picked scene node index at normalized viewport UV `(u, v)` in
	/// `[0, 1]`. Caller must ensure the producer event has completed.
	pub(crate) fn read_id_at(&self, u: f32, v: f32) -> Result<Option<usize>> {
		if !self.has_data || !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
			return Ok(None);
		}
		let alloc = self
			.readback_allocation
			.as_ref()
			.ok_or_else(|| Error::failed_precondition("pick readback allocation is gone"))?;
		let px = ((u * self.width as f32).floor() as i64).clamp(0, (self.width - 1) as i64) as usize;
		let py = ((v * self.height as f32).floor() as i64).clamp(0, (self.height - 1) as i64) as usize;
		let idx = py * self.width as usize + px;
		let ptr = unsafe { self.device.allocator().with_allocator(|a| a.map(alloc)) }
			.map_err(|s| Error::backend_failure("Vulkan", "pick readback map", s))?;
		let raw = unsafe {
			let base = ptr.map_err(Error::from)?.cast::<u32>();
			std::ptr::read_unaligned(base.add(idx))
		};
		unsafe {
			self
				.device
				.allocator()
				.with_allocator(|a| a.unmap(alloc))??;
		}
		Ok((raw > 0).then(|| (raw - 1) as usize))
	}

	/// Collect unique picked scene node indices inside normalized viewport rect
	/// `[u0, v0]..=[u1, v1]`. Caller must ensure the producer event has completed.
	pub(crate) fn read_ids_in_rect(&self, u0: f32, v0: f32, u1: f32, v1: f32) -> Result<Vec<usize>> {
		if !self.has_data {
			return Ok(Vec::new());
		}
		let x_min = u0.min(u1).clamp(0.0, 1.0);
		let x_max = u0.max(u1).clamp(0.0, 1.0);
		let y_min = v0.min(v1).clamp(0.0, 1.0);
		let y_max = v0.max(v1).clamp(0.0, 1.0);
		let px0 =
			((x_min * self.width as f32).floor() as i64).clamp(0, (self.width - 1) as i64) as usize;
		let px1 =
			((x_max * self.width as f32).floor() as i64).clamp(0, (self.width - 1) as i64) as usize;
		let py0 =
			((y_min * self.height as f32).floor() as i64).clamp(0, (self.height - 1) as i64) as usize;
		let py1 =
			((y_max * self.height as f32).floor() as i64).clamp(0, (self.height - 1) as i64) as usize;
		let alloc = self
			.readback_allocation
			.as_ref()
			.ok_or_else(|| Error::failed_precondition("pick readback allocation is gone"))?;
		let ptr = unsafe { self.device.allocator().with_allocator(|a| a.map(alloc)) }
			.map_err(|s| Error::backend_failure("Vulkan", "pick readback map", s))?;
		let mut seen = std::collections::HashSet::new();
		let mut hits = Vec::new();
		let w = self.width as usize;
		unsafe {
			let base = ptr.map_err(Error::from)?.cast::<u32>();
			for y in py0..=py1 {
				let row = base.add(y * w);
				for x in px0..=px1 {
					let raw = std::ptr::read_unaligned(row.add(x));
					if raw > 0 {
						let node = (raw - 1) as usize;
						if seen.insert(node) {
							hits.push(node);
						}
					}
				}
			}
			self
				.device
				.allocator()
				.with_allocator(|a| a.unmap(alloc))??;
		}
		hits.sort_unstable();
		Ok(hits)
	}
}

impl Drop for PickTarget {
	fn drop(&mut self) {
		if let Some(mut alloc) = self.readback_allocation.take() {
			let _ = unsafe {
				self
					.device
					.allocator()
					.with_allocator(|a| a.destroy_buffer(self.readback, &mut alloc))
			};
		}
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
			for &v in &self.hdr_mip_views {
				let _ = self.device.destroy_image_view(v, None);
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

pub(crate) struct HizPyramid {
	device: Arc<Device>,
	pub(crate) image: vk::Image,
	allocation: Option<vk::mem::Allocation>,
	pub(crate) sample_view: vk::ImageView,
	pub(crate) mip_views: Vec<vk::ImageView>,
	pub(crate) width: u32,
	pub(crate) height: u32,
	pub(crate) mip_levels: u32,
	pub(crate) layout: vk::ImageLayout,
	/// Camera view-projection matrix of the frame that last populated this pyramid.
	pub(crate) vp: Option<crate::vlm::Mat4>,
}

impl HizPyramid {
	pub(crate) fn new(device: &Arc<Device>, scene_width: u32, scene_height: u32) -> Result<Self> {
		let width = (scene_width / 2).max(1);
		let height = (scene_height / 2).max(1);
		let mip_levels =
			(width.max(height).ilog2() + 1).min(super::pipeline::render::MAX_HIZ_MIPS as u32);
		let usage = vk::ImageUsageFlagBits::STORAGE_BIT | vk::ImageUsageFlagBits::SAMPLED_BIT;
		let (image, mut allocation) = alloc_image(
			device,
			width,
			height,
			vk::Format::R32G32_SFLOAT,
			usage,
			vk::SampleCountFlagBits::_1_BIT,
			mip_levels,
		)?;
		let sample_view = match create_view(
			device.raw(),
			image,
			vk::Format::R32G32_SFLOAT,
			vk::ImageAspectFlagBits::COLOR_BIT,
			mip_levels,
		) {
			Ok(v) => v,
			Err(e) => {
				unsafe {
					let _ = device
						.allocator()
						.with_allocator(|a| a.destroy_image(image, &mut allocation));
				}
				return Err(e);
			}
		};
		let mut mip_views = Vec::with_capacity(mip_levels as usize);
		for level in 0..mip_levels {
			let range = vk::ImageSubresourceRange::new()
				.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
				.set_base_mip_level(level)
				.set_level_count(1)
				.set_layer_count(1);
			let info = vk::ImageViewCreateInfo::new()
				.set_image(image)
				.set_view_type(vk::ImageViewType::_2D)
				.set_format(vk::Format::R32G32_SFLOAT)
				.set_subresource_range(range);
			match unsafe { device.raw().create_image_view(&info, None) } {
				Ok(v) => mip_views.push(v),
				Err(s) => {
					unsafe {
						for v in mip_views {
							let _ = device.destroy_image_view(v, None);
						}
						let _ = device.destroy_image_view(sample_view, None);
						let _ = device
							.allocator()
							.with_allocator(|a| a.destroy_image(image, &mut allocation));
					}
					return Err(Error::backend_failure(
						"Vulkan",
						"Hi-Z mip image view creation",
						s,
					));
				}
			}
		}
		Ok(Self {
			device: device.clone(),
			image,
			allocation: Some(allocation),
			sample_view,
			mip_views,
			width,
			height,
			mip_levels,
			layout: vk::ImageLayout::UNDEFINED,
			vp: None,
		})
	}
}

impl Drop for HizPyramid {
	fn drop(&mut self) {
		unsafe {
			for &view in &self.mip_views {
				let _ = self.device.destroy_image_view(view, None);
			}
			let _ = self.device.destroy_image_view(self.sample_view, None);
			if let Some(mut alloc) = self.allocation.take() {
				let _ = self
					.device
					.allocator()
					.with_allocator(|a| a.destroy_image(self.image, &mut alloc));
			}
		}
	}
}

/// Half-resolution compute post-processing and bloom pyramid attachments
/// lazily owned by a [`RenderTarget`].
///
/// The 8 screen-space post intermediates (`ss_a`, `ss_b`, `ssr_add`,
/// `ssr_replace`, `dof_result`, `dof_coc`, `dof_tile_a`, `dof_tile_b`) are
/// backed by a VMA-aliased [`TransientAttachmentPool`], automatically aliasing
/// `ss_b` (lifetime passes 1..=2) with post-SS targets (passes 3..=5).
/// Unsigned linear HDR targets (`bloom`, `ssr_replace`) use
/// `B10G11R11_UFLOAT_PACK32` when formatless storage read/write is supported.
pub(crate) struct PostComputeTargets {
	device: Arc<Device>,
	pub(crate) half_width: u32,
	pub(crate) half_height: u32,
	pub(crate) tile_width: u32,
	pub(crate) tile_height: u32,
	pub(crate) bloom_image: vk::Image,
	bloom_allocation: Option<vk::mem::Allocation>,
	pub(crate) bloom_mip_views: Vec<vk::ImageView>,
	pub(crate) bloom_dims: Vec<[u32; 2]>,
	pub(crate) bloom_mips: u32,
	pub(crate) bloom_layout: vk::ImageLayout,
	pub(in crate::runtime) fx_pool: TransientAttachmentPool,
	pub(crate) fx_layout: vk::ImageLayout,
	/// 32-byte `DEVICE_LOCAL` indirect dispatch arguments buffer:
	/// offset 0 = DoF Mode 2 `[x, 1, 1]`, offset 16 = SSR Mode 1 `[x, 1, 1]`.
	pub(crate) tile_indirect_buf: vk::Buffer,
	tile_indirect_alloc: Option<vk::mem::Allocation>,
	/// Compacted active tile coordinate worklist (`tx | (ty << 16)`):
	/// `[0..dof_tiles)` for DoF 16×16 tiles, `[dof_tiles..)` for SSR 8×8 tiles.
	pub(crate) active_tiles_buf: vk::Buffer,
	active_tiles_alloc: Option<vk::mem::Allocation>,
	pub(crate) active_tiles_bytes: u64,
}

impl PostComputeTargets {
	pub(crate) fn new(device: &Arc<Device>, scene_width: u32, scene_height: u32) -> Result<Self> {
		let half_width = scene_width.div_ceil(2).max(1);
		let half_height = scene_height.div_ceil(2).max(1);
		let tile_width = half_width.div_ceil(16).max(1);
		let tile_height = half_height.div_ceil(16).max(1);
		let bloom_mips = (half_width.max(half_height).ilog2() + 1).clamp(1, 4);
		let usage = vk::ImageUsageFlagBits::STORAGE_BIT | vk::ImageUsageFlagBits::SAMPLED_BIT;
		let compact_hdr_req = vk::FormatFeatureFlagBits2::STORAGE_IMAGE_BIT
			| vk::FormatFeatureFlagBits2::SAMPLED_IMAGE_FILTER_LINEAR_BIT
			| vk::FormatFeatureFlagBits2::STORAGE_READ_WITHOUT_FORMAT_BIT
			| vk::FormatFeatureFlagBits2::STORAGE_WRITE_WITHOUT_FORMAT_BIT;
		let compact_hdr_fmt =
			if device.optimal_format_supports2(vk::Format::B10G11R11_UFLOAT_PACK32, compact_hdr_req) {
				vk::Format::B10G11R11_UFLOAT_PACK32
			} else {
				vk::Format::R16G16B16A16_SFLOAT
			};
		let (bloom_image, mut bloom_alloc) = alloc_image(
			device,
			half_width,
			half_height,
			compact_hdr_fmt,
			usage,
			vk::SampleCountFlagBits::_1_BIT,
			bloom_mips,
		)?;
		let mut bloom_mip_views = Vec::with_capacity(bloom_mips as usize);
		let mut bloom_dims = Vec::with_capacity(bloom_mips as usize);
		for level in 0..bloom_mips {
			let range = vk::ImageSubresourceRange::new()
				.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
				.set_base_mip_level(level)
				.set_level_count(1)
				.set_layer_count(1);
			let info = vk::ImageViewCreateInfo::new()
				.set_image(bloom_image)
				.set_view_type(vk::ImageViewType::_2D)
				.set_format(compact_hdr_fmt)
				.set_subresource_range(range);
			match unsafe { device.raw().create_image_view(&info, None) } {
				Ok(v) => {
					bloom_mip_views.push(v);
					bloom_dims.push([(half_width >> level).max(1), (half_height >> level).max(1)]);
				}
				Err(s) => {
					unsafe {
						for v in bloom_mip_views {
							let _ = device.destroy_image_view(v, None);
						}
						let _ = device
							.allocator()
							.with_allocator(|a| a.destroy_image(bloom_image, &mut bloom_alloc));
					}
					return Err(Error::backend_failure(
						"Vulkan",
						"bloom mip image view creation",
						s,
					));
				}
			}
		}
		let spec = |w, h, format, first_pass, last_pass| TransientImageSpec {
			width: w,
			height: h,
			format,
			usage,
			aspect: vk::ImageAspectFlagBits::COLOR_BIT,
			mip_levels: 1,
			samples: vk::SampleCountFlagBits::_1_BIT,
			first_pass,
			last_pass,
		};
		let specs = [
			// 0: ss_a (SSAO/SSGI output -> scene_post)
			spec(
				half_width,
				half_height,
				vk::Format::R16G16B16A16_SFLOAT,
				0,
				5,
			),
			// 1: ss_b (bilateral blur scratch only -> disjoint from passes 3..=5)
			spec(
				half_width,
				half_height,
				vk::Format::R16G16B16A16_SFLOAT,
				1,
				2,
			),
			// 2: ssr_add (SSR output -> scene_post)
			spec(
				half_width,
				half_height,
				vk::Format::R16G16B16A16_SFLOAT,
				3,
				5,
			),
			// 3: ssr_replace (unsigned RGB -> scene_post)
			spec(half_width, half_height, compact_hdr_fmt, 3, 5),
			// 4: dof_result (DoF gather output -> scene_post; aliases ss_b)
			spec(
				half_width,
				half_height,
				vk::Format::R16G16B16A16_SFLOAT,
				4,
				5,
			),
			// 5: dof_coc (DoF CoC -> scene_post)
			spec(half_width, half_height, vk::Format::R16G16_SFLOAT, 4, 5),
			// 6: dof_tile_a (DoF Mode 0->1 scratch)
			spec(tile_width, tile_height, vk::Format::R16G16_SFLOAT, 4, 4),
			// 7: dof_tile_b (DoF Mode 1->2 scratch)
			spec(tile_width, tile_height, vk::Format::R16G16_SFLOAT, 4, 4),
		];
		let fx_pool = match TransientAttachmentPool::new(device, &specs) {
			Ok(pool) => pool,
			Err(err) => {
				unsafe {
					for v in bloom_mip_views {
						let _ = device.destroy_image_view(v, None);
					}
					let _ = device
						.allocator()
						.with_allocator(|a| a.destroy_image(bloom_image, &mut bloom_alloc));
				}
				return Err(err);
			}
		};
		let ssr_tile_w = half_width.div_ceil(8).max(1);
		let ssr_tile_h = half_height.div_ceil(8).max(1);
		let total_tile_entries = u64::from(tile_width) * u64::from(tile_height)
			+ u64::from(ssr_tile_w) * u64::from(ssr_tile_h);
		let active_tiles_bytes = (total_tile_entries * 4).max(16);
		let dev_alloc_info = vk::mem::AllocationCreateInfo::new()
			.set_usage(vk::mem::MemoryUsage::PreferDevice)
			.set_required_flags(vk::MemoryPropertyFlagBits::DEVICE_LOCAL_BIT);
		let ind_info = vk::BufferCreateInfo::new()
			.set_size(32)
			.set_usage(
				vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT
					| vk::BufferUsageFlagBits::INDIRECT_BUFFER_BIT
					| vk::BufferUsageFlagBits::TRANSFER_DST_BIT,
			)
			.set_sharing_mode(vk::SharingMode::EXCLUSIVE);
		let (tile_indirect_buf, mut tile_indirect_alloc) = match unsafe {
			device
				.allocator()
				.with_allocator(|a| a.create_buffer_with_options(&ind_info, &dev_alloc_info))
		} {
			Ok(Ok(pair)) => pair,
			Ok(Err(s)) | Err(s) => {
				unsafe {
					for v in bloom_mip_views {
						let _ = device.destroy_image_view(v, None);
					}
					let _ = device
						.allocator()
						.with_allocator(|a| a.destroy_image(bloom_image, &mut bloom_alloc));
				}
				return Err(Error::backend_failure(
					"Vulkan",
					"post-compute tile indirect buffer creation",
					s,
				));
			}
		};
		let tiles_info = vk::BufferCreateInfo::new()
			.set_size(active_tiles_bytes)
			.set_usage(vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT)
			.set_sharing_mode(vk::SharingMode::EXCLUSIVE);
		let (active_tiles_buf, active_tiles_alloc) = match unsafe {
			device
				.allocator()
				.with_allocator(|a| a.create_buffer_with_options(&tiles_info, &dev_alloc_info))
		} {
			Ok(Ok(pair)) => pair,
			Ok(Err(s)) | Err(s) => {
				unsafe {
					let _ = device
						.allocator()
						.with_allocator(|a| a.destroy_buffer(tile_indirect_buf, &mut tile_indirect_alloc));
					for v in bloom_mip_views {
						let _ = device.destroy_image_view(v, None);
					}
					let _ = device
						.allocator()
						.with_allocator(|a| a.destroy_image(bloom_image, &mut bloom_alloc));
				}
				return Err(Error::backend_failure(
					"Vulkan",
					"post-compute active tiles buffer creation",
					s,
				));
			}
		};
		Ok(Self {
			device: device.clone(),
			half_width,
			half_height,
			tile_width,
			tile_height,
			bloom_image,
			bloom_allocation: Some(bloom_alloc),
			bloom_mip_views,
			bloom_dims,
			bloom_mips,
			bloom_layout: vk::ImageLayout::UNDEFINED,
			fx_pool,
			fx_layout: vk::ImageLayout::UNDEFINED,
			tile_indirect_buf,
			tile_indirect_alloc: Some(tile_indirect_alloc),
			active_tiles_buf,
			active_tiles_alloc: Some(active_tiles_alloc),
			active_tiles_bytes,
		})
	}

	pub(crate) fn fx_images(&self) -> [vk::Image; 8] {
		std::array::from_fn(|i| self.fx_pool.attachment(i).0)
	}

	pub(crate) fn fx_views(&self) -> [vk::ImageView; 8] {
		std::array::from_fn(|i| self.fx_pool.attachment(i).1)
	}

	pub(crate) fn post_resolve_views(&self) -> [vk::ImageView; 6] {
		[
			self.bloom_mip_views[0],
			self.fx_pool.attachment(0).1,
			self.fx_pool.attachment(2).1,
			self.fx_pool.attachment(3).1,
			self.fx_pool.attachment(4).1,
			self.fx_pool.attachment(5).1,
		]
	}
}

/// One ping-pong bank of half-resolution persistent temporal history targets:
/// `[depth (R32F), ss (RGBA16F), ssr_add (RGBA16F), ssr_rep (B10G11R11/RGBA16F)]`.
pub(crate) struct TemporalHistoryBank {
	pub(crate) images: [vk::Image; 4],
	pub(crate) views: [vk::ImageView; 4],
	allocations: [Option<vk::mem::Allocation>; 4],
}

/// Persistent 2-bank ping-pong temporal history for half-res SSAO/SSGI + Hi-Z SSR
/// denoising (Wave 4A). Owned by `RendererState` and lazily allocated/resized.
pub(crate) struct TemporalHistoryTargets {
	device: Arc<Device>,
	pub(crate) half_width: u32,
	pub(crate) half_height: u32,
	pub(crate) banks: [TemporalHistoryBank; 2],
}

impl TemporalHistoryTargets {
	pub(crate) fn new(device: &Arc<Device>, half_width: u32, half_height: u32) -> Result<Self> {
		let usage = vk::ImageUsageFlagBits::STORAGE_BIT | vk::ImageUsageFlagBits::SAMPLED_BIT;
		let compact_hdr_req = vk::FormatFeatureFlagBits2::STORAGE_IMAGE_BIT
			| vk::FormatFeatureFlagBits2::SAMPLED_IMAGE_FILTER_LINEAR_BIT
			| vk::FormatFeatureFlagBits2::STORAGE_READ_WITHOUT_FORMAT_BIT
			| vk::FormatFeatureFlagBits2::STORAGE_WRITE_WITHOUT_FORMAT_BIT;
		let compact_hdr_fmt =
			if device.optimal_format_supports2(vk::Format::B10G11R11_UFLOAT_PACK32, compact_hdr_req) {
				vk::Format::B10G11R11_UFLOAT_PACK32
			} else {
				vk::Format::R16G16B16A16_SFLOAT
			};
		let formats = [
			vk::Format::R32_SFLOAT,
			vk::Format::R16G16B16A16_SFLOAT,
			vk::Format::R16G16B16A16_SFLOAT,
			compact_hdr_fmt,
		];
		let create_bank = || -> Result<TemporalHistoryBank> {
			let mut images = [vk::Image::default(); 4];
			let mut views = [vk::ImageView::default(); 4];
			let mut allocations: [Option<vk::mem::Allocation>; 4] = [None, None, None, None];
			for i in 0..4 {
				let (img, alloc) = match alloc_image(
					device,
					half_width,
					half_height,
					formats[i],
					usage,
					vk::SampleCountFlagBits::_1_BIT,
					1,
				) {
					Ok(pair) => pair,
					Err(err) => {
						unsafe {
							for j in 0..i {
								let _ = device.destroy_image_view(views[j], None);
								if let Some(mut a) = allocations[j].take() {
									let _ = device
										.allocator()
										.with_allocator(|al| al.destroy_image(images[j], &mut a));
								}
							}
						}
						return Err(err);
					}
				};
				let range = vk::ImageSubresourceRange::new()
					.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
					.set_level_count(1)
					.set_layer_count(1);
				let info = vk::ImageViewCreateInfo::new()
					.set_image(img)
					.set_view_type(vk::ImageViewType::_2D)
					.set_format(formats[i])
					.set_subresource_range(range);
				let view = match unsafe { device.raw().create_image_view(&info, None) } {
					Ok(v) => v,
					Err(s) => {
						let mut alloc = alloc;
						unsafe {
							let _ = device
								.allocator()
								.with_allocator(|al| al.destroy_image(img, &mut alloc));
							for j in 0..i {
								let _ = device.destroy_image_view(views[j], None);
								if let Some(mut a) = allocations[j].take() {
									let _ = device
										.allocator()
										.with_allocator(|al| al.destroy_image(images[j], &mut a));
								}
							}
						}
						return Err(Error::backend_failure(
							"Vulkan",
							"temporal history image view creation",
							s,
						));
					}
				};
				images[i] = img;
				views[i] = view;
				allocations[i] = Some(alloc);
			}
			Ok(TemporalHistoryBank {
				images,
				views,
				allocations,
			})
		};
		let bank0 = create_bank()?;
		let bank1 = match create_bank() {
			Ok(b) => b,
			Err(err) => {
				let mut b0 = bank0;
				unsafe {
					for i in 0..4 {
						let _ = device.destroy_image_view(b0.views[i], None);
						if let Some(mut a) = b0.allocations[i].take() {
							let _ = device
								.allocator()
								.with_allocator(|al| al.destroy_image(b0.images[i], &mut a));
						}
					}
				}
				return Err(err);
			}
		};
		Ok(Self {
			device: device.clone(),
			half_width,
			half_height,
			banks: [bank0, bank1],
		})
	}
}

impl Drop for TemporalHistoryTargets {
	fn drop(&mut self) {
		unsafe {
			for bank in &mut self.banks {
				for i in 0..4 {
					let _ = self.device.destroy_image_view(bank.views[i], None);
					if let Some(mut a) = bank.allocations[i].take() {
						let _ = self
							.device
							.allocator()
							.with_allocator(|al| al.destroy_image(bank.images[i], &mut a));
					}
				}
			}
		}
	}
}

/// Persistent full-resolution staging color + 2-bank ping-pong `RGBA16F` history
/// for Halton-jittered Temporal Anti-Aliasing (Wave 4B). Owned by `RendererState`
/// and lazily allocated only when `ScenePostConfig::taa` is enabled.
pub(crate) struct TaaHistoryTargets {
	pub(crate) width: u32,
	pub(crate) height: u32,
	pub(crate) staging_color: RenderAttachment,
	pub(crate) history: [RenderAttachment; 2],
}

impl TaaHistoryTargets {
	pub(crate) fn new(device: &Arc<Device>, width: u32, height: u32) -> Result<Self> {
		let staging_color = RenderAttachment::new(
			device,
			[width, height],
			vk::SampleCountFlagBits::_1_BIT,
			RENDER_COLOR_FORMAT,
			vk::ImageUsageFlagBits::COLOR_ATTACHMENT_BIT
				| vk::ImageUsageFlagBits::STORAGE_BIT
				| vk::ImageUsageFlagBits::SAMPLED_BIT,
			vk::ImageAspectFlagBits::COLOR_BIT,
		)?;
		let history_usage = vk::ImageUsageFlagBits::STORAGE_BIT | vk::ImageUsageFlagBits::SAMPLED_BIT;
		let history0 = RenderAttachment::new(
			device,
			[width, height],
			vk::SampleCountFlagBits::_1_BIT,
			vk::Format::R16G16B16A16_SFLOAT,
			history_usage,
			vk::ImageAspectFlagBits::COLOR_BIT,
		)?;
		let history1 = RenderAttachment::new(
			device,
			[width, height],
			vk::SampleCountFlagBits::_1_BIT,
			vk::Format::R16G16B16A16_SFLOAT,
			history_usage,
			vk::ImageAspectFlagBits::COLOR_BIT,
		)?;
		Ok(Self {
			width,
			height,
			staging_color,
			history: [history0, history1],
		})
	}
}

impl Drop for PostComputeTargets {
	fn drop(&mut self) {
		unsafe {
			for &view in &self.bloom_mip_views {
				let _ = self.device.destroy_image_view(view, None);
			}
			if let Some(mut alloc) = self.bloom_allocation.take() {
				let _ = self
					.device
					.allocator()
					.with_allocator(|a| a.destroy_image(self.bloom_image, &mut alloc));
			}
			if let Some(mut alloc) = self.active_tiles_alloc.take() {
				let _ = self
					.device
					.allocator()
					.with_allocator(|a| a.destroy_buffer(self.active_tiles_buf, &mut alloc));
			}
			if let Some(mut alloc) = self.tile_indirect_alloc.take() {
				let _ = self
					.device
					.allocator()
					.with_allocator(|a| a.destroy_buffer(self.tile_indirect_buf, &mut alloc));
			}
		}
	}
}

/// Shared ownership of a `PrefilteredDome`'s Vulkan handles so asynchronous
/// convolve submissions can retain them until GPU completion (same pattern
/// as `NativeRgbaImageOwner`; raw handles are `Send`).
pub(in crate::runtime) struct PrefilteredDomeOwner {
	device: Arc<Device>,
	image: vk::Image,
	allocation: Option<vk::mem::Allocation>,
	sample_view: vk::ImageView,
	mip_views: Vec<vk::ImageView>,
	sh_buffer: vk::Buffer,
	sh_allocation: Option<vk::mem::Allocation>,
}

impl Drop for PrefilteredDomeOwner {
	fn drop(&mut self) {
		unsafe {
			for &view in &self.mip_views {
				let _ = self.device.destroy_image_view(view, None);
			}
			let _ = self.device.destroy_image_view(self.sample_view, None);
			if let Some(mut alloc) = self.allocation.take() {
				let _ = self
					.device
					.allocator()
					.with_allocator(|a| a.destroy_image(self.image, &mut alloc));
			}
			if let Some(mut alloc) = self.sh_allocation.take() {
				let _ = self
					.device
					.allocator()
					.with_allocator(|a| a.destroy_buffer(self.sh_buffer, &mut alloc));
			}
		}
	}
}

/// Split-sum environment resources produced by `scene_env_convolve`:
/// a GGX-prefiltered RGBA16F equirect mip chain (mip 0 = exact dome copy,
/// deeper mips = increasing perceptual roughness) plus the cosine-convolved
/// SH9 irradiance tail of `sh_buffer` (`partial` lanes then 9 coefficients).
pub(crate) struct PrefilteredDome {
	device: Arc<Device>,
	owner: Arc<PrefilteredDomeOwner>,
	pub(crate) image: vk::Image,
	pub(crate) sample_view: vk::ImageView,
	pub(crate) mip_views: Vec<vk::ImageView>,
	/// Device-local storage buffer: SH partial lanes then 9 coefficients.
	pub(crate) sh_buffer: vk::Buffer,
	/// Byte offset of the final 9-coefficient irradiance region.
	pub(crate) sh_result_offset: u64,
	pub(crate) width: u32,
	pub(crate) height: u32,
	pub(crate) mip_levels: u32,
}

impl PrefilteredDome {
	pub(crate) fn new(
		device: &Arc<Device>,
		width: u32,
		height: u32,
		mip_levels: u32,
	) -> Result<Self> {
		let usage = vk::ImageUsageFlagBits::STORAGE_BIT
			| vk::ImageUsageFlagBits::SAMPLED_BIT
			| vk::ImageUsageFlagBits::TRANSFER_DST_BIT;
		if !device.optimal_format_supports(
			vk::Format::R16G16B16A16_SFLOAT,
			vk::FormatFeatureFlagBits::STORAGE_IMAGE_BIT
				| vk::FormatFeatureFlagBits::SAMPLED_IMAGE_FILTER_LINEAR_BIT
				| vk::FormatFeatureFlagBits::TRANSFER_DST_BIT,
		) {
			return Err(Error::missing_capability(
				"Vulkan device lacks storage/filterable support for the prefiltered dome format",
			));
		}
		let (image, mut allocation) = alloc_image(
			device,
			width,
			height,
			vk::Format::R16G16B16A16_SFLOAT,
			usage,
			vk::SampleCountFlagBits::_1_BIT,
			mip_levels,
		)?;
		let sample_view = match create_view(
			device.raw(),
			image,
			vk::Format::R16G16B16A16_SFLOAT,
			vk::ImageAspectFlagBits::COLOR_BIT,
			mip_levels,
		) {
			Ok(v) => v,
			Err(e) => {
				unsafe {
					let _ = device
						.allocator()
						.with_allocator(|a| a.destroy_image(image, &mut allocation));
				}
				return Err(e);
			}
		};
		let mut mip_views = Vec::with_capacity(mip_levels as usize);
		for level in 0..mip_levels {
			let range = vk::ImageSubresourceRange::new()
				.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
				.set_base_mip_level(level)
				.set_level_count(1)
				.set_layer_count(1);
			let info = vk::ImageViewCreateInfo::new()
				.set_image(image)
				.set_view_type(vk::ImageViewType::_2D)
				.set_format(vk::Format::R16G16B16A16_SFLOAT)
				.set_subresource_range(range);
			match unsafe { device.raw().create_image_view(&info, None) } {
				Ok(v) => mip_views.push(v),
				Err(s) => {
					unsafe {
						for v in mip_views {
							let _ = device.destroy_image_view(v, None);
						}
						let _ = device.destroy_image_view(sample_view, None);
						let _ = device
							.allocator()
							.with_allocator(|a| a.destroy_image(image, &mut allocation));
					}
					return Err(Error::backend_failure(
						"Vulkan",
						"prefiltered dome mip image view creation",
						s,
					));
				}
			}
		}
		let partials = super::pipeline::render::ENV_SH_PARTIALS as u64;
		let sh_result_offset = partials * 9 * 16;
		let buf_info = vk::BufferCreateInfo::new()
			.set_size(sh_result_offset + super::pipeline::render::ENV_SH_RESULT_SIZE)
			.set_usage(vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT)
			.set_sharing_mode(vk::SharingMode::EXCLUSIVE);
		let alloc_info = vk::mem::AllocationCreateInfo::new()
			.set_usage(vk::mem::MemoryUsage::PreferDevice)
			.set_required_flags(vk::MemoryPropertyFlagBits::DEVICE_LOCAL_BIT);
		// SAFETY: create structures are initialized; `device` retains
		// VMA/device lifetime.
		let (sh_buffer, sh_allocation) = match unsafe {
			device
				.allocator()
				.with_allocator(|a| a.create_buffer_with_options(&buf_info, &alloc_info))
		} {
			Ok(Ok(pair)) => pair,
			Ok(Err(s)) | Err(s) => {
				unsafe {
					for v in mip_views {
						let _ = device.destroy_image_view(v, None);
					}
					let _ = device.destroy_image_view(sample_view, None);
					let _ = device
						.allocator()
						.with_allocator(|a| a.destroy_image(image, &mut allocation));
				}
				return Err(Error::backend_failure(
					"Vulkan",
					"prefiltered dome SH buffer allocation",
					s,
				));
			}
		};
		let owner = Arc::new(PrefilteredDomeOwner {
			device: device.clone(),
			image,
			allocation: Some(allocation),
			sample_view,
			mip_views: mip_views.clone(),
			sh_buffer,
			sh_allocation: Some(sh_allocation),
		});
		Ok(Self {
			device: device.clone(),
			owner,
			image,
			sample_view,
			mip_views,
			sh_buffer,
			sh_result_offset,
			width,
			height,
			mip_levels,
		})
	}

	/// Clone the shared handle owner for asynchronous submission retention.
	#[cfg(feature = "viewer")]
	pub(in crate::runtime) fn retain_owner(&self) -> Arc<PrefilteredDomeOwner> {
		Arc::clone(&self.owner)
	}

	/// Record the convolve submission: copy dome mip 0, run the GGX prefilter
	/// per deeper mip, then project the dome to the cosine-convolved SH9.
	/// `dome` must already be in SHADER_READ_ONLY; `sets[m]` must bind
	/// (dome view, `mip_views[m]`, `sh_buffer`) — the SH passes reuse `sets[0]`.
	/// Returns the command buffer leaving everything SHADER_READ_ONLY.
	#[cfg(feature = "viewer")]
	pub(in crate::runtime) fn record_convolve(
		&self,
		pipeline: &super::pipeline::ComputePipeline,
		dome: &NativeRgbaImage,
		sets: &[vk::DescriptorSet],
		samples: u32,
	) -> Result<crate::runtime::RecordedCommandBuffer> {
		let Self {
			width,
			height,
			mip_levels,
			..
		} = *self;
		let dome_handle = dome.handle;
		let image = self.image;
		let sh_raw = self.sh_buffer;
		let partials = super::pipeline::render::ENV_SH_PARTIALS;
		self.device.record_compute_commands(|command| {
			let color = vk::ImageAspectFlagBits::COLOR_BIT;
			let mip_range = |base, count| {
				vk::ImageSubresourceRange::new()
					.set_aspect_mask(color)
					.set_base_mip_level(base)
					.set_level_count(count)
					.set_layer_count(1)
			};
			let barrier = |image, old, new, range| {
				vk::ImageMemoryBarrier2::new()
					.set_old_layout(old)
					.set_new_layout(new)
					.set_image(image)
					.set_subresource_range(range)
			};
			let record_image_barriers = |barriers: &[vk::ImageMemoryBarrier2]| unsafe {
				self.device.pipeline_barrier(
					command,
					&vk::DependencyInfo::new()
						.set_image_memory_barriers(barriers)
						.map_err(Error::from)?,
				)
			};
			let record_buffer_barrier = |src_access, dst_access, dst_stage| unsafe {
				self.device.pipeline_barrier(
					command,
					&vk::DependencyInfo::new()
						.set_buffer_memory_barriers(&[vk::BufferMemoryBarrier2::new()
							.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
							.set_src_access_mask(src_access)
							.set_dst_stage_mask(dst_stage)
							.set_dst_access_mask(dst_access)
							.set_buffer(sh_raw)
							.set_size(vk::WHOLE_SIZE)])
						.map_err(Error::from)?,
				)
			};
			// Stage 1: dome mip 0 -> TRANSFER_SRC, dst mip 0 -> TRANSFER_DST,
			// deeper dst mips -> GENERAL for the storage writes. The dome was
			// produced by an earlier ordered submission, so the layout change
			// carries no execution dependency (src_stage NONE).
			let mut stage1 = Vec::with_capacity(3);
			stage1.push(
				barrier(
					dome_handle,
					vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
					vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
					mip_range(0, 1),
				)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT),
			);
			stage1.push(
				barrier(
					image,
					vk::ImageLayout::UNDEFINED,
					vk::ImageLayout::TRANSFER_DST_OPTIMAL,
					mip_range(0, 1),
				)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT),
			);
			if mip_levels > 1 {
				stage1.push(
					barrier(
						image,
						vk::ImageLayout::UNDEFINED,
						vk::ImageLayout::GENERAL,
						mip_range(1, mip_levels - 1),
					)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_WRITE_BIT),
				);
			}
			record_image_barriers(&stage1)?;
			let layer = |mip| {
				vk::ImageSubresourceLayers::new()
					.set_aspect_mask(color)
					.set_mip_level(mip)
					.set_layer_count(1)
			};
			let copy = vk::ImageCopy::new()
				.set_src_subresource(layer(0))
				.set_dst_subresource(layer(0))
				.set_extent(vk::Extent3D {
					width,
					height,
					depth: 1,
				});
			unsafe {
				self.device.raw().cmd_copy_image(
					command,
					dome_handle,
					vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
					image,
					vk::ImageLayout::TRANSFER_DST_OPTIMAL,
					&[copy],
				)?;
			}
			// Dome back to sampled for the convolve reads; dst mip 0 to GENERAL
			// so `sets[0]` (whose binding 1 references mip 0 as a storage image)
			// satisfies Vulkan's static image-layout check during the SH passes.
			record_image_barriers(&[
				barrier(
					dome_handle,
					vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
					vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
					mip_range(0, 1),
				)
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT),
				barrier(
					image,
					vk::ImageLayout::TRANSFER_DST_OPTIMAL,
					vk::ImageLayout::GENERAL,
					mip_range(0, 1),
				)
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_WRITE_BIT),
			])?;
			unsafe {
				self
					.device
					.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, pipeline.raw())?;
			}
			let push = |mode: u32, dst_mip: u32| -> Result<()> {
				let mut bytes = [0u8; 32];
				for (slot, value) in [
					mode, dst_mip, mip_levels, width, height, partials, samples, 0,
				]
				.iter()
				.enumerate()
				{
					bytes[slot * 4..slot * 4 + 4].copy_from_slice(&value.to_le_bytes());
				}
				unsafe {
					self.device.cmd_push_constants(
						command,
						pipeline.layout(),
						vk::ShaderStageFlagBits::COMPUTE_BIT,
						0,
						&bytes,
					)?;
				}
				Ok(())
			};
			// Stage 2: GGX prefilter dispatches, one set per dst mip.
			for mip in 1..mip_levels {
				let set = *sets
					.get(mip as usize)
					.ok_or_else(|| Error::internal("convolve descriptor mip out of range"))?;
				unsafe {
					self.device.cmd_bind_descriptor_sets(
						command,
						vk::PipelineBindPoint::COMPUTE,
						pipeline.layout(),
						0,
						&[set],
						&[],
					)?;
				}
				push(1, mip)?;
				let mip_w = (width >> mip).max(1);
				let mip_h = (height >> mip).max(1);
				unsafe {
					self
						.device
						.cmd_dispatch(command, mip_w.div_ceil(64), mip_h, 1)?;
				}
			}
			// Stage 3: SH projection partials then reduce on the same set
			// (its storage-image binding goes unused by those modes).
			let sh_set = *sets
				.first()
				.ok_or_else(|| Error::internal("convolve descriptor arena is empty"))?;
			unsafe {
				self.device.cmd_bind_descriptor_sets(
					command,
					vk::PipelineBindPoint::COMPUTE,
					pipeline.layout(),
					0,
					&[sh_set],
					&[],
				)?;
			}
			push(0, 0)?;
			unsafe {
				self.device.cmd_dispatch(command, partials / 64, 1, 1)?;
			}
			record_buffer_barrier(
				vk::AccessFlagBits2::SHADER_WRITE_BIT,
				vk::AccessFlagBits2::SHADER_READ_BIT,
				vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT,
			)?;
			push(2, 0)?;
			unsafe {
				self.device.cmd_dispatch(command, 1, 1, 1)?;
			}
			// Stage 4: everything -> shader-read for the fragment consumer.
			record_buffer_barrier(
				vk::AccessFlagBits2::SHADER_WRITE_BIT,
				vk::AccessFlagBits2::SHADER_READ_BIT,
				vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT,
			)?;
			record_image_barriers(&[barrier(
				image,
				vk::ImageLayout::GENERAL,
				vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
				mip_range(0, mip_levels),
			)
			.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
			.set_src_access_mask(vk::AccessFlagBits2::SHADER_WRITE_BIT)
			.set_dst_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
			.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)])?;
			Ok(())
		})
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
	/// Allocate a 1×1 `D32_SFLOAT` depth image suitable as a static
	/// `SHADER_READ_ONLY_OPTIMAL` fallback for hardware shadow comparison
	/// samplers when directional shadows are disabled.
	pub(crate) fn new_depth_fallback(device: &Arc<Device>) -> Result<Self> {
		Self::new(
			device,
			[1, 1],
			vk::SampleCountFlagBits::_1_BIT,
			RENDER_DEPTH_FORMAT,
			vk::ImageUsageFlagBits::SAMPLED_BIT | vk::ImageUsageFlagBits::TRANSFER_DST_BIT,
			vk::ImageAspectFlagBits::DEPTH_BIT,
		)
	}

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

/// Shared ownership of a `NativeRgbaImage`'s Vulkan handles so asynchronous
/// GPU uploads/bakes and aliased sRGB/linear views can share one image cleanly.
pub(in crate::runtime) struct NativeRgbaImageOwner {
	device: Arc<Device>,
	handle: vk::Image,
	view: vk::ImageView,
	extra_view: Option<vk::ImageView>,
	allocation: Option<vk::mem::Allocation>,
}

impl Drop for NativeRgbaImageOwner {
	fn drop(&mut self) {
		if let Some(extra) = self.extra_view.take() {
			let _ = unsafe { self.device.destroy_image_view(extra, None) };
		}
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

/// Owned auxiliary `vk::ImageView` destroyed automatically once retained by a
/// retiring submission `Event` or promoted `NativeRgbaImage` view.
pub(in crate::runtime) struct OwnedImageView {
	device: Arc<Device>,
	pub(in crate::runtime) view: vk::ImageView,
}

impl Drop for OwnedImageView {
	fn drop(&mut self) {
		let _ = unsafe { self.device.destroy_image_view(self.view, None) };
	}
}

pub(crate) struct NativeRgbaImage {
	device: Arc<Device>,
	owner: Arc<NativeRgbaImageOwner>,
	/// Optional per-view override (used when promoting progressively streamed mip
	/// base levels over the same underlying GPU `VkImage` allocation).
	_owned_view: Option<OwnedImageView>,
	pub(in crate::runtime) handle: vk::Image,
	pub(in crate::runtime) view: vk::ImageView,
	format: vk::Format,
	pub(in crate::runtime) width: u32,
	pub(in crate::runtime) height: u32,
	pub(crate) mip_levels: u32,
	pub(crate) base_mip: u32,
}

impl NativeRgbaImage {
	pub(in crate::runtime) fn new(
		device: &Arc<Device>,
		width: u32,
		height: u32,
		format: vk::Format,
		mip_levels: u32,
		storage: bool,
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
		let mut usage = vk::ImageUsageFlagBits::TRANSFER_DST_BIT
			| vk::ImageUsageFlagBits::TRANSFER_SRC_BIT
			| vk::ImageUsageFlagBits::SAMPLED_BIT;
		if storage {
			if !device.optimal_format_supports(format, vk::FormatFeatureFlagBits::STORAGE_IMAGE_BIT) {
				return Err(Error::missing_capability(
					"Vulkan device lacks storage-image support for the requested color format",
				));
			}
			usage = usage | vk::ImageUsageFlagBits::STORAGE_BIT;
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
			.set_usage(usage)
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
		let owner = Arc::new(NativeRgbaImageOwner {
			device: device.clone(),
			handle,
			view,
			extra_view: None,
			allocation: Some(allocation),
		});
		Ok(Self {
			device: device.clone(),
			owner,
			_owned_view: None,
			handle,
			view,
			format,
			width,
			height,
			mip_levels,
			base_mip: 0,
		})
	}

	/// Allocate a `DEVICE_LOCAL` sampled image for block-compressed (BC1/BC3/BC4/
	/// BC5/BC7) or pre-mipped KTX2 textures with an initial `base_mip` view.
	pub(in crate::runtime) fn new_with_base_mip(
		device: &Arc<Device>,
		width: u32,
		height: u32,
		format: vk::Format,
		mip_levels: u32,
		base_mip: u32,
	) -> Result<Self> {
		let mip_levels = mip_levels.max(1);
		let base_mip = base_mip.min(mip_levels - 1);
		if is_bc_compressed_format(format) && !device.physical().features.texture_compression_bc {
			return Err(Error::missing_capability(
				"Vulkan device does not support BC compressed texture formats",
			));
		}
		if !device.optimal_format_supports(
			format,
			vk::FormatFeatureFlagBits::SAMPLED_IMAGE_BIT | vk::FormatFeatureFlagBits::TRANSFER_DST_BIT,
		) {
			return Err(Error::missing_capability(
				"Vulkan device lacks optimal sampled/transfer support for requested texture format",
			));
		}
		let mut usage = vk::ImageUsageFlagBits::TRANSFER_DST_BIT | vk::ImageUsageFlagBits::SAMPLED_BIT;
		if !is_bc_compressed_format(format)
			&& device.optimal_format_supports(format, vk::FormatFeatureFlagBits::TRANSFER_SRC_BIT)
		{
			usage = usage | vk::ImageUsageFlagBits::TRANSFER_SRC_BIT;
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
			.set_usage(usage)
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
		.map_err(|source| {
			Error::backend_failure("Vulkan", "compressed/streamed texture allocation", source)
		})?
		.map_err(|source| {
			Error::backend_failure("Vulkan", "compressed/streamed texture allocation", source)
		})?;
		let range = vk::ImageSubresourceRange::new()
			.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
			.set_base_mip_level(base_mip)
			.set_level_count(mip_levels - base_mip)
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
					"compressed/streamed texture view creation",
					source,
				));
			}
		};
		let owner = Arc::new(NativeRgbaImageOwner {
			device: device.clone(),
			handle,
			view,
			extra_view: None,
			allocation: Some(allocation),
		});
		Ok(Self {
			device: device.clone(),
			owner,
			_owned_view: None,
			handle,
			view,
			format,
			width,
			height,
			mip_levels,
			base_mip,
		})
	}

	/// Create a new view handle sharing the same underlying GPU image allocation
	/// with an updated `base_mip` (used to promote progressively streamed mips).
	pub(in crate::runtime) fn with_base_mip_view(&self, new_base_mip: u32) -> Result<Self> {
		let clamped = new_base_mip.min(self.mip_levels.saturating_sub(1));
		let range = vk::ImageSubresourceRange::new()
			.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
			.set_base_mip_level(clamped)
			.set_level_count(self.mip_levels - clamped)
			.set_layer_count(1);
		let view_info = vk::ImageViewCreateInfo::new()
			.set_image(self.handle)
			.set_view_type(vk::ImageViewType::_2D)
			.set_format(self.format)
			.set_subresource_range(range);
		let view = unsafe { self.device.create_image_view(&view_info, None) }
			.map_err(|source| Error::backend_failure("Vulkan", "streamed mip view promotion", source))?;
		Ok(Self {
			device: self.device.clone(),
			owner: Arc::clone(&self.owner),
			_owned_view: Some(OwnedImageView {
				device: self.device.clone(),
				view,
			}),
			handle: self.handle,
			view,
			format: self.format,
			width: self.width,
			height: self.height,
			mip_levels: self.mip_levels,
			base_mip: clamped,
		})
	}

	/// Record uploads for an explicit set of `(mip_level, buffer_offset, mip_w, mip_h)`
	/// subresources into `command` (transitioning each mip `UNDEFINED -> TRANSFER_DST -> SHADER_READ_ONLY`).
	pub(in crate::runtime) fn record_upload_mip_regions_into(
		&self,
		command: vk::CommandBuffer,
		staging: vk::Buffer,
		regions: &[(u32, u64, u32, u32)],
	) -> Result<()> {
		if regions.is_empty() {
			return Ok(());
		}
		let mut to_dst = Vec::with_capacity(regions.len());
		let mut copies = Vec::with_capacity(regions.len());
		let mut to_read = Vec::with_capacity(regions.len());
		for &(mip, offset, w, h) in regions {
			let range = vk::ImageSubresourceRange::new()
				.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
				.set_base_mip_level(mip)
				.set_level_count(1)
				.set_layer_count(1);
			to_dst.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::empty())
					.set_src_access_mask(vk::AccessFlagBits2::empty())
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
					.set_image(self.handle)
					.set_subresource_range(range),
			);
			copies.push(
				vk::BufferImageCopy::new()
					.set_buffer_offset(offset)
					.set_image_subresource(
						vk::ImageSubresourceLayers::new()
							.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
							.set_mip_level(mip)
							.set_layer_count(1),
					)
					.set_image_extent(vk::Extent3D {
						width: w.max(1),
						height: h.max(1),
						depth: 1,
					}),
			);
			to_read.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(self.handle)
					.set_subresource_range(range),
			);
		}
		unsafe {
			self.device.pipeline_barrier(
				command,
				&vk::DependencyInfo::new()
					.set_image_memory_barriers(&to_dst)
					.map_err(Error::from)?,
			)?;
			self.device.raw().cmd_copy_buffer_to_image(
				command,
				staging,
				self.handle,
				vk::ImageLayout::TRANSFER_DST_OPTIMAL,
				&copies,
			)?;
			self.device.pipeline_barrier(
				command,
				&vk::DependencyInfo::new()
					.set_image_memory_barriers(&to_read)
					.map_err(Error::from)?,
			)?;
		}
		Ok(())
	}

	/// Allocate one `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` RGBA8 image with both
	/// `R8G8B8A8_SRGB` and `R8G8B8A8_UNORM` views sharing the same GPU memory.
	///
	/// Avoids allocating and uploading two separate textures when a single
	/// image asset is sampled in both sRGB (color) and linear (data) slots.
	pub(in crate::runtime) fn new_mutable_srgb_linear(
		device: &Arc<Device>,
		width: u32,
		height: u32,
		srgb_mips: u32,
		linear_mips: u32,
	) -> Result<(Self, Self)> {
		let mip_levels = srgb_mips.max(linear_mips).max(1);
		for fmt in [vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM] {
			if !device.optimal_format_supports(
				fmt,
				vk::FormatFeatureFlagBits::SAMPLED_IMAGE_BIT
					| vk::FormatFeatureFlagBits::SAMPLED_IMAGE_FILTER_LINEAR_BIT
					| vk::FormatFeatureFlagBits::TRANSFER_SRC_BIT
					| vk::FormatFeatureFlagBits::TRANSFER_DST_BIT,
			) {
				return Err(Error::missing_capability(
					"Vulkan device lacks filterable sampled image support for mutable RGBA8 views",
				));
			}
		}
		let usage = vk::ImageUsageFlagBits::TRANSFER_DST_BIT
			| vk::ImageUsageFlagBits::TRANSFER_SRC_BIT
			| vk::ImageUsageFlagBits::SAMPLED_BIT;
		let formats = [vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM];
		let mut format_list = vk::ImageFormatListCreateInfo::new()
			.set_view_formats(&formats)
			.map_err(Error::from)?;
		let info = vk::ImageCreateInfo::new()
			.push_next(&mut format_list)
			.map_err(Error::from)?
			.set_flags(vk::ImageCreateFlagBits::MUTABLE_FORMAT_BIT)
			.set_image_type(vk::ImageType::_2D)
			.set_format(vk::Format::R8G8B8A8_SRGB)
			.set_extent(vk::Extent3D {
				width,
				height,
				depth: 1,
			})
			.set_mip_levels(mip_levels)
			.set_array_layers(1)
			.set_samples(vk::SampleCountFlagBits::_1_BIT)
			.set_tiling(vk::ImageTiling::OPTIMAL)
			.set_usage(usage)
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
		.map_err(|source| Error::backend_failure("Vulkan", "mutable RGBA image allocation", source))?
		.map_err(|source| Error::backend_failure("Vulkan", "mutable RGBA image allocation", source))?;
		let make_view = |fmt: vk::Format, levels: u32| -> Result<vk::ImageView> {
			let range = vk::ImageSubresourceRange::new()
				.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
				.set_level_count(levels)
				.set_layer_count(1);
			let view_info = vk::ImageViewCreateInfo::new()
				.set_image(handle)
				.set_view_type(vk::ImageViewType::_2D)
				.set_format(fmt)
				.set_subresource_range(range);
			unsafe { device.create_image_view(&view_info, None) }.map_err(|source| {
				Error::backend_failure("Vulkan", "mutable RGBA image view creation", source)
			})
		};
		let srgb_view = match make_view(vk::Format::R8G8B8A8_SRGB, srgb_mips.max(1)) {
			Ok(v) => v,
			Err(error) => {
				let mut allocation = allocation;
				unsafe {
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(handle, &mut allocation))
				}??;
				return Err(error);
			}
		};
		let linear_view = match make_view(vk::Format::R8G8B8A8_UNORM, linear_mips.max(1)) {
			Ok(v) => v,
			Err(error) => {
				let _ = unsafe { device.destroy_image_view(srgb_view, None) };
				let mut allocation = allocation;
				unsafe {
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(handle, &mut allocation))
				}??;
				return Err(error);
			}
		};
		let owner = Arc::new(NativeRgbaImageOwner {
			device: device.clone(),
			handle,
			view: srgb_view,
			extra_view: Some(linear_view),
			allocation: Some(allocation),
		});
		let srgb = Self {
			device: device.clone(),
			owner: Arc::clone(&owner),
			_owned_view: None,
			handle,
			view: srgb_view,
			format: vk::Format::R8G8B8A8_SRGB,
			width,
			height,
			mip_levels,
			base_mip: 0,
		};
		let linear = Self {
			device: device.clone(),
			owner,
			_owned_view: None,
			handle,
			view: linear_view,
			format: vk::Format::R8G8B8A8_UNORM,
			width,
			height,
			mip_levels,
			base_mip: 0,
		};
		Ok((srgb, linear))
	}

	/// Record a mip-0 image→buffer readback for on-demand host export (e.g. USD
	/// texture repacking), restoring `SHADER_READ_ONLY_OPTIMAL` afterward.
	pub(in crate::runtime) fn record_readback_level_zero(
		&self,
		dst_buffer: vk::Buffer,
	) -> Result<crate::runtime::RecordedCommandBuffer> {
		let handle = self.handle;
		let width = self.width;
		let height = self.height;
		self.device.record_compute_commands(|command| {
			let range = vk::ImageSubresourceRange::new()
				.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
				.set_level_count(1)
				.set_layer_count(1);
			let to_src = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
				.set_old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
				.set_new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
				.set_image(handle)
				.set_subresource_range(range);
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
			let restore = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
				.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
				.set_image(handle)
				.set_subresource_range(range);
			unsafe {
				self.device.pipeline_barrier(
					command,
					&vk::DependencyInfo::new()
						.set_image_memory_barriers(std::slice::from_ref(&to_src))
						.map_err(Error::from)?,
				)?;
				self.device.cmd_copy_image_to_buffer(
					command,
					handle,
					vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
					dst_buffer,
					&[copy],
				)?;
				self.device.pipeline_barrier(
					command,
					&vk::DependencyInfo::new()
						.set_image_memory_barriers(std::slice::from_ref(&restore))
						.map_err(Error::from)?,
				)?;
			}
			Ok(())
		})
	}

	/// Record a GPU-to-GPU copy of all mip levels from `self` into `dst`,
	/// transitioning `dst` from `UNDEFINED` to `SHADER_READ_ONLY_OPTIMAL` and
	/// restoring `self` to `SHADER_READ_ONLY_OPTIMAL`.
	pub(in crate::runtime) fn record_copy_to(
		&self,
		dst: &Self,
	) -> Result<crate::runtime::RecordedCommandBuffer> {
		if self.width != dst.width
			|| self.height != dst.height
			|| self.mip_levels != dst.mip_levels
			|| self.format != dst.format
		{
			return Err(Error::invalid_argument(
				"native image GPU copy requires matching extent, mips, and format",
			));
		}
		let src_handle = self.handle;
		let dst_handle = dst.handle;
		let width = self.width;
		let height = self.height;
		let mip_levels = self.mip_levels;
		self.device.record_compute_commands(|command| {
			let range = vk::ImageSubresourceRange::new()
				.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
				.set_level_count(mip_levels)
				.set_layer_count(1);
			let before = [
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
					.set_old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
					.set_image(src_handle)
					.set_subresource_range(range),
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::empty())
					.set_src_access_mask(vk::AccessFlagBits2::empty())
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
					.set_image(dst_handle)
					.set_subresource_range(range),
			];
			let regions: Vec<vk::ImageCopy> = (0..mip_levels)
				.map(|mip| {
					let layer = vk::ImageSubresourceLayers::new()
						.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
						.set_mip_level(mip)
						.set_layer_count(1);
					vk::ImageCopy::new()
						.set_src_subresource(layer)
						.set_dst_subresource(layer)
						.set_extent(vk::Extent3D {
							width: (width >> mip).max(1),
							height: (height >> mip).max(1),
							depth: 1,
						})
				})
				.collect();
			let after = [
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(src_handle)
					.set_subresource_range(range),
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(dst_handle)
					.set_subresource_range(range),
			];
			unsafe {
				self.device.pipeline_barrier(
					command,
					&vk::DependencyInfo::new()
						.set_image_memory_barriers(&before)
						.map_err(Error::from)?,
				)?;
				self.device.raw().cmd_copy_image(
					command,
					src_handle,
					vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
					dst_handle,
					vk::ImageLayout::TRANSFER_DST_OPTIMAL,
					&regions,
				)?;
				self.device.pipeline_barrier(
					command,
					&vk::DependencyInfo::new()
						.set_image_memory_barriers(&after)
						.map_err(Error::from)?,
				)?;
			}
			Ok(())
		})
	}

	/// Record the level-zero copy and optional chain of filtered blits into an
	/// open command buffer, enabling batched multi-texture uploads in one submit.
	pub(in crate::runtime) fn record_upload_into(
		&self,
		command: vk::CommandBuffer,
		buffer: vk::Buffer,
	) -> Result<()> {
		let handle = self.handle;
		let Self {
			width,
			height,
			mip_levels,
			..
		} = *self;
		let range = vk::ImageSubresourceRange::new()
			.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
			.set_level_count(mip_levels)
			.set_layer_count(1);
		let transfer_stages = if mip_levels > 1 {
			vk::PipelineStageFlagBits2::COPY_BIT | vk::PipelineStageFlagBits2::BLIT_BIT
		} else {
			vk::PipelineStageFlagBits2::COPY_BIT
		};
		let to_transfer = vk::ImageMemoryBarrier2::new()
			.set_src_stage_mask(vk::PipelineStageFlagBits2::NONE)
			.set_dst_stage_mask(transfer_stages)
			.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
			.set_old_layout(vk::ImageLayout::UNDEFINED)
			.set_new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
			.set_image(handle)
			.set_subresource_range(range);
		unsafe {
			self.device.pipeline_barrier(
				command,
				&vk::DependencyInfo::new()
					.set_image_memory_barriers(std::slice::from_ref(&to_transfer))
					.map_err(Error::from)?,
			)
		}?;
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

		self.record_mip_tail(
			command,
			range,
			vk::ImageLayout::TRANSFER_DST_OPTIMAL,
			transfer_stages,
			vk::AccessFlagBits2::TRANSFER_WRITE_BIT,
		)
	}

	/// Record the level-zero copy and the optional chain of filtered blits.
	pub(in crate::runtime) fn record_upload(
		&self,
		buffer: vk::Buffer,
	) -> Result<crate::runtime::RecordedCommandBuffer> {
		self
			.device
			.record_compute_commands(|command| self.record_upload_into(command, buffer))
	}

	/// Record the level-zero compute dispatch and the same mip chain the
	/// upload path emits. `descriptor_set` must bind this image's level-zero
	/// storage view; `push` is the kernel's push-constant payload.
	#[cfg(feature = "viewer")]
	pub(in crate::runtime) fn record_bake(
		&self,
		pipeline: &super::pipeline::ComputePipeline,
		descriptor_set: vk::DescriptorSet,
		push: &[u8],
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
			let record_barriers = |barriers: &[vk::ImageMemoryBarrier2]| unsafe {
				self.device.pipeline_barrier(
					command,
					&vk::DependencyInfo::new()
						.set_image_memory_barriers(barriers)
						.map_err(Error::from)?,
				)
			};
			// Level zero is written by the dispatch in GENERAL; deeper levels
			// start UNDEFINED and are claimed by the blit chain.
			let to_general = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::NONE)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_WRITE_BIT)
				.set_old_layout(vk::ImageLayout::UNDEFINED)
				.set_new_layout(vk::ImageLayout::GENERAL)
				.set_image(handle)
				.set_subresource_range(range.set_level_count(1));
			if mip_levels > 1 {
				let to_transfer = vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::NONE)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::BLIT_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
					.set_image(handle)
					.set_subresource_range(range.set_base_mip_level(1).set_level_count(mip_levels - 1));
				record_barriers(&[to_general, to_transfer])?;
			} else {
				record_barriers(&[to_general])?;
			}
			unsafe {
				self
					.device
					.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, pipeline.raw())?;
				self.device.cmd_bind_descriptor_sets(
					command,
					vk::PipelineBindPoint::COMPUTE,
					pipeline.layout(),
					0,
					&[descriptor_set],
					&[],
				)?;
				self.device.cmd_push_constants(
					command,
					pipeline.layout(),
					vk::ShaderStageFlagBits::COMPUTE_BIT,
					0,
					push,
				)?;
				self
					.device
					.cmd_dispatch(command, width.div_ceil(8), height.div_ceil(8), 1)?;
			}
			self.record_mip_tail(
				command,
				range,
				vk::ImageLayout::GENERAL,
				vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT,
				vk::AccessFlagBits2::SHADER_WRITE_BIT,
			)
		})
	}

	/// Record the filtered blit chain from level zero through `mip_levels - 1`
	/// and the final SHADER_READ_ONLY transition. The caller guarantees level
	/// zero already holds produced data in `level_zero_layout`, made visible
	/// by `level_zero_src_stage`/`level_zero_src_access`; deeper levels are
	/// TRANSFER_DST.
	fn record_mip_tail(
		&self,
		command: vk::CommandBuffer,
		range: vk::ImageSubresourceRange,
		level_zero_layout: vk::ImageLayout,
		level_zero_src_stage: vk::PipelineStageFlagBits2,
		level_zero_src_access: vk::AccessFlagBits2,
	) -> Result<()> {
		let handle = self.handle;
		let Self {
			width,
			height,
			mip_levels,
			..
		} = *self;
		let record_barriers = |barriers: &[vk::ImageMemoryBarrier2]| unsafe {
			self.device.pipeline_barrier(
				command,
				&vk::DependencyInfo::new()
					.set_image_memory_barriers(barriers)
					.map_err(Error::from)?,
			)
		};
		let transfer_stages =
			vk::PipelineStageFlagBits2::COPY_BIT | vk::PipelineStageFlagBits2::BLIT_BIT;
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
			let (src_stage, src_access, src_layout) = if source_level == 0 {
				(
					level_zero_src_stage,
					level_zero_src_access,
					level_zero_layout,
				)
			} else {
				(
					transfer_stages,
					vk::AccessFlagBits2::TRANSFER_WRITE_BIT,
					vk::ImageLayout::TRANSFER_DST_OPTIMAL,
				)
			};
			let source_ready = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(src_stage)
				.set_src_access_mask(src_access)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::BLIT_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
				.set_old_layout(src_layout)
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
		let to_read = |old_layout, src_stage, src_access, range| {
			vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(src_stage)
				.set_src_access_mask(src_access)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_old_layout(old_layout)
				.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
				.set_image(handle)
				.set_subresource_range(range)
		};
		if mip_levels > 1 {
			let sources = to_read(
				vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
				transfer_stages,
				vk::AccessFlagBits2::TRANSFER_WRITE_BIT | vk::AccessFlagBits2::TRANSFER_READ_BIT,
				range.set_level_count(mip_levels - 1),
			);
			let last = to_read(
				vk::ImageLayout::TRANSFER_DST_OPTIMAL,
				transfer_stages,
				vk::AccessFlagBits2::TRANSFER_WRITE_BIT | vk::AccessFlagBits2::TRANSFER_READ_BIT,
				range.set_base_mip_level(mip_levels - 1).set_level_count(1),
			);
			record_barriers(&[sources, last])?;
		} else {
			let last = to_read(
				level_zero_layout,
				level_zero_src_stage,
				level_zero_src_access,
				range,
			);
			record_barriers(&[last])?;
		}
		Ok(())
	}

	/// Create a level-zero-only view for a compute storage binding, wrapped in
	/// an RAII owner so async bake events can retire it without host waits.
	#[cfg(feature = "viewer")]
	pub(in crate::runtime) fn create_level_zero_view(&self) -> Result<OwnedImageView> {
		let range = vk::ImageSubresourceRange::new()
			.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
			.set_level_count(1)
			.set_layer_count(1);
		let info = vk::ImageViewCreateInfo::new()
			.set_image(self.handle)
			.set_view_type(vk::ImageViewType::_2D)
			.set_format(self.format)
			.set_subresource_range(range);
		let view = unsafe { self.device.create_image_view(&info, None) }
			.map_err(|source| Error::backend_failure("Vulkan", "dome level view creation", source))?;
		Ok(OwnedImageView {
			device: self.device.clone(),
			view,
		})
	}

	/// Clone the shared handle owner for asynchronous submission retention.
	#[cfg(feature = "viewer")]
	pub(in crate::runtime) fn retain_owner(&self) -> Arc<NativeRgbaImageOwner> {
		Arc::clone(&self.owner)
	}

	pub(crate) const fn view(&self) -> vk::ImageView {
		self.view
	}

	pub(crate) const fn width(&self) -> u32 {
		self.width
	}

	pub(crate) const fn height(&self) -> u32 {
		self.height
	}

	pub(in crate::runtime) const fn format(&self) -> vk::Format {
		self.format
	}

	pub(crate) const fn is_compressed(&self) -> bool {
		is_bc_compressed_format(self.format)
	}

	pub(crate) const fn resident_extent(&self) -> [u32; 2] {
		let w = self.width >> self.base_mip;
		let h = self.height >> self.base_mip;
		[if w == 0 { 1 } else { w }, if h == 0 { 1 } else { h }]
	}
}

/// Specification for one transient render attachment placed inside a shared
/// VMA-aliased [`TransientAttachmentPool`].
#[derive(Clone, Copy, Debug)]
pub(in crate::runtime) struct TransientImageSpec {
	pub width: u32,
	pub height: u32,
	pub format: vk::Format,
	pub usage: vk::ImageUsageFlags,
	pub aspect: vk::ImageAspectFlags,
	pub mip_levels: u32,
	pub samples: vk::SampleCountFlags,
	pub first_pass: usize,
	pub last_pass: usize,
}

/// Real VMA-backed pool of disjoint-lifetime transient `VkImage`s bound to
/// shared `DEVICE_LOCAL` allocations via interval-sweep aliasing
/// (`alias_render_attachments` + `vmaBindImageMemory2`).
#[allow(dead_code)]
pub(in crate::runtime) struct TransientAttachmentPool {
	device: Arc<Device>,
	allocations: Vec<vk::mem::Allocation>,
	images: Vec<vk::Image>,
	views: Vec<vk::ImageView>,
	plan: crate::runtime::graph::render_graph::TransientAliasPlan,
}

#[allow(dead_code)]
impl TransientAttachmentPool {
	pub(in crate::runtime) fn new(
		device: &Arc<Device>,
		specs: &[TransientImageSpec],
	) -> Result<Self> {
		use crate::runtime::graph::render_graph::{TransientAttachmentDesc, alias_render_attachments};
		let make_info = |spec: TransientImageSpec| {
			vk::ImageCreateInfo::new()
				.set_flags(vk::ImageCreateFlagBits::ALIAS_BIT)
				.set_image_type(vk::ImageType::_2D)
				.set_format(spec.format)
				.set_extent(vk::Extent3D {
					width: spec.width.max(1),
					height: spec.height.max(1),
					depth: 1,
				})
				.set_mip_levels(spec.mip_levels.max(1))
				.set_array_layers(1)
				.set_samples(spec.samples)
				.set_tiling(vk::ImageTiling::OPTIMAL)
				.set_usage(spec.usage)
				.set_sharing_mode(vk::SharingMode::EXCLUSIVE)
				.set_initial_layout(vk::ImageLayout::UNDEFINED)
		};

		// 1. Probe exact per-image VkMemoryRequirements without retaining unbound images.
		let mut descs = Vec::with_capacity(specs.len());
		for (id, &spec) in specs.iter().enumerate() {
			let info = make_info(spec);
			let probe = unsafe { device.raw().create_image(&info, None) }.map_err(|source| {
				Error::backend_failure("Vulkan", "transient aliased image probe creation", source)
			})?;
			let mut reqs = vk::MemoryRequirements::new();
			let req_res = unsafe { device.raw().get_image_memory_requirements(probe, &mut reqs) };
			let _ = unsafe { device.raw().destroy_image(probe, None) };
			if let Err(source) = req_res {
				return Err(Error::backend_failure(
					"Vulkan",
					"transient aliased image memory requirements",
					source,
				));
			}
			descs.push(TransientAttachmentDesc {
				id,
				size: reqs.size,
				alignment: reqs.alignment,
				memory_type_bits: reqs.memory_type_bits,
				first_pass: spec.first_pass,
				last_pass: spec.last_pass,
			});
		}

		// 2. Pack disjoint lifetimes into shared aliasable DEVICE_LOCAL pools.
		let plan = alias_render_attachments(&descs);
		let mut allocations: Vec<vk::mem::Allocation> = Vec::with_capacity(plan.pools.len());
		for pool in &plan.pools {
			let reqs = vk::MemoryRequirements::new()
				.set_size(pool.size.max(1))
				.set_alignment(pool.alignment.max(1))
				.set_memory_type_bits(pool.memory_type_bits);
			let alloc_info = vk::mem::AllocationCreateInfo::new()
				.set_required_flags(vk::MemoryPropertyFlagBits::DEVICE_LOCAL_BIT)
				.set_can_alias(true);
			let alloc = match unsafe {
				device
					.allocator()
					.with_allocator(|a| a.allocate_with_options(&reqs, &alloc_info))
			} {
				Ok(Ok(a)) => a,
				Ok(Err(source)) | Err(source) => {
					for mut prev in allocations {
						let _ = unsafe { device.allocator().with_allocator(|a| a.free(&mut prev)) };
					}
					return Err(Error::backend_failure(
						"Vulkan",
						"transient aliased memory pool allocation",
						source,
					));
				}
			};
			allocations.push(alloc);
		}

		// 3. Create and bind every aliased VkImage at its planned pool offset.
		let mut images = Vec::with_capacity(specs.len());
		let mut views = Vec::with_capacity(specs.len());
		let cleanup = |device: &Arc<Device>,
		               views: &[vk::ImageView],
		               images: &[vk::Image],
		               allocations: Vec<vk::mem::Allocation>| {
			for &v in views {
				let _ = unsafe { device.destroy_image_view(v, None) };
			}
			for &img in images {
				let _ = unsafe { device.raw().destroy_image(img, None) };
			}
			for mut a in allocations {
				let _ = unsafe { device.allocator().with_allocator(|al| al.free(&mut a)) };
			}
		};
		for (idx, placement) in plan.placements.iter().enumerate() {
			let spec = specs[idx];
			let info = make_info(spec);
			let alloc = &allocations[placement.pool_index];
			let image = match unsafe {
				device
					.allocator()
					.with_allocator(|a| a.create_aliasing_image(alloc, placement.offset, &info))
			} {
				Ok(Ok(img)) => img,
				Ok(Err(source)) | Err(source) => {
					cleanup(device, &views, &images, allocations);
					return Err(Error::backend_failure(
						"Vulkan",
						"transient aliased image creation and bind",
						source,
					));
				}
			};
			images.push(image);
			let view = match create_view(
				device.raw(),
				image,
				spec.format,
				spec.aspect,
				spec.mip_levels.max(1),
			) {
				Ok(v) => v,
				Err(err) => {
					cleanup(device, &views, &images, allocations);
					return Err(err);
				}
			};
			views.push(view);
		}

		Ok(Self {
			device: Arc::clone(device),
			allocations,
			images,
			views,
			plan,
		})
	}

	pub(in crate::runtime) fn attachment(&self, index: usize) -> (vk::Image, vk::ImageView) {
		(self.images[index], self.views[index])
	}

	pub(in crate::runtime) const fn unaliased_bytes(&self) -> u64 {
		self.plan.unaliased_bytes
	}

	pub(in crate::runtime) const fn aliased_bytes(&self) -> u64 {
		self.plan.aliased_bytes
	}

	pub(in crate::runtime) const fn saved_bytes(&self) -> u64 {
		self.plan.saved_bytes()
	}

	pub(in crate::runtime) fn pool_count(&self) -> usize {
		self.allocations.len()
	}
}

impl Drop for TransientAttachmentPool {
	fn drop(&mut self) {
		for view in self.views.drain(..) {
			let _ = unsafe { self.device.destroy_image_view(view, None) };
		}
		for image in self.images.drain(..) {
			let _ = unsafe { self.device.raw().destroy_image(image, None) };
		}
		for mut alloc in self.allocations.drain(..) {
			let _ = unsafe {
				self
					.device
					.allocator()
					.with_allocator(|a| a.free(&mut alloc))
			};
		}
	}
}

pub(in crate::runtime) const fn is_bc_compressed_format(format: vk::Format) -> bool {
	matches!(
		format,
		vk::Format::BC1_RGB_UNORM_BLOCK
			| vk::Format::BC1_RGB_SRGB_BLOCK
			| vk::Format::BC1_RGBA_UNORM_BLOCK
			| vk::Format::BC1_RGBA_SRGB_BLOCK
			| vk::Format::BC2_UNORM_BLOCK
			| vk::Format::BC2_SRGB_BLOCK
			| vk::Format::BC3_UNORM_BLOCK
			| vk::Format::BC3_SRGB_BLOCK
			| vk::Format::BC4_UNORM_BLOCK
			| vk::Format::BC4_SNORM_BLOCK
			| vk::Format::BC5_UNORM_BLOCK
			| vk::Format::BC5_SNORM_BLOCK
			| vk::Format::BC6H_UFLOAT_BLOCK
			| vk::Format::BC6H_SFLOAT_BLOCK
			| vk::Format::BC7_UNORM_BLOCK
			| vk::Format::BC7_SRGB_BLOCK
	)
}
