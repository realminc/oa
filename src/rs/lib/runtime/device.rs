//! One retained device domain and its queried information.

pub(in crate::runtime) mod features;
pub(in crate::runtime) mod physical;

mod configuration;
pub(super) mod info;
pub(super) mod logical;

/// Bitwise membership test for generated `vk::*FlagBits*` newtypes.
///
/// The generated bindings expose `BitAnd`/`BitOr` but no named membership
/// helper; this restores the conventional `flags.contains(bit)` spelling for
/// private native code.
pub(in crate::runtime) trait NativeFlagBits:
	Copy + PartialEq + std::ops::BitAnd<Output = Self>
{
	fn contains(self, member: Self) -> bool {
		(self & member) == member
	}
}

macro_rules! impl_native_flag_bits {
	($($ty:ty),* $(,)?) => {
		$(impl NativeFlagBits for $ty {})*
	};
}

impl_native_flag_bits! {
	vk::FormatFeatureFlagBits,
	vk::ImageCreateFlagBits,
	vk::ImageUsageFlagBits,
	vk::QueueFlagBits,
	vk::ShaderStageFlagBits,
	vk::CompositeAlphaFlagBitsKHR,
	vk::SampleCountFlagBits,
	vk::ResolveModeFlagBits,
	vk::VideoCapabilityFlagBitsKHR,
	vk::VideoChromaSubsamplingFlagBitsKHR,
	vk::VideoCodingControlFlagBitsKHR,
	vk::VideoComponentBitDepthFlagBitsKHR,
	vk::VideoDecodeCapabilityFlagBitsKHR,
	vk::VideoDecodeH264PictureLayoutFlagBitsKHR,
	vk::VideoEncodeFeedbackFlagBitsKHR,
	vk::VideoEncodeH265CtbSizeFlagBitsKHR,
	vk::VideoEncodeH265TransformBlockSizeFlagBitsKHR,
	vk::VideoEncodeRateControlModeFlagBitsKHR,
	vk::AccessFlagBits2,
	vk::PipelineStageFlagBits2,
	vk::BufferUsageFlagBits,
	vk::QueryResultFlagBits,
}

#[cfg(feature = "crypto")]
use std::sync::OnceLock;
use std::sync::{Arc, Mutex};

#[cfg(feature = "crypto")]
use crate::runtime::Buffer;
use crate::{
	Error, Result,
	runtime::{
		BufferAccess, Instance,
		dna::{ir::elementwise::Program, kernel::KernelId, tuning::ObservedRoute},
		graph::executable::{
			AccessState, CustomComputeNode, ExecutableGraph, GraphNode, GraphicsBufferUse, QueueAffinity,
			QueueFamilies,
		},
	},
};

use configuration::DeviceConfiguration;
use features::ExecutionProfile;
use info::log_compute_device;
#[cfg(feature = "crypto")]
use logical::pqc;
#[cfg(feature = "crypto")]
use logical::secret_buffer;
#[cfg(feature = "video")]
use logical::video;
use logical::{
	DeviceLogical, FrameDraw, MAX_RECYCLED_STORAGE_BUFFERS, MAX_RECYCLED_STORAGE_BYTES,
	PipelineCacheGuard, SceneAttachmentView, SceneDrawCmd, SceneFrameNode, SceneGridDraw,
	SceneHizPass, ScenePostDraw, SceneSkinningDispatch, SceneTransformDispatch, TileReduceOrder,
	buffer::{MeshBuffer, RecycledBuffer},
	command::{CommandPool, CommandPoolKind, RecordedCommandBuffer, ReusableCommandBuffer},
	commands::{RenderingCommands, SyncCommands},
	image::RenderTarget,
	pipeline::{self, ComputePipeline},
	specialization,
	timestamp::{RouteTimings, TimestampPair},
	vkcache,
};
pub(in crate::runtime) use physical::DevicePhysical;

/// Runtime-private execution domain, retained by resources through `Arc<Device>`.
/// Queried facts and executor resources each have one authoritative owner.
/// Split-sum IBL lazy bundle: BRDF-LUT arena+pipeline then dome-convolve
/// arena+pipeline (`scene_env_brdf` / `scene_env_convolve`).
#[cfg(feature = "viewer")]
type EnvIblBundle = (
	pipeline::render::EnvLutDescriptors,
	pipeline::ComputePipeline,
	pipeline::render::DomeConvolveDescriptors,
	pipeline::ComputePipeline,
);

/// Owned executor fields never retain this Arc, preventing ownership cycles.
pub(crate) struct Device {
	// Drop executor resources before releasing their owning Vulkan instance.
	// env_bake drops first: its pool and pipeline hold vk::Device Arcs that
	// must release before DeviceLogical's sole-owner destroy check, and its
	// destruction calls device dispatch that requires a live instance.
	#[cfg(feature = "viewer")]
	env_bake: Mutex<
		Option<(
			pipeline::render::EnvBakeDescriptors,
			pipeline::ComputePipeline,
		)>,
	>,
	#[cfg(feature = "viewer")]
	env_ibl: Mutex<Option<EnvIblBundle>>,
	gi_probes: Mutex<
		Option<(
			pipeline::render::SceneGiProbesDescriptors,
			pipeline::ComputePipeline,
		)>,
	>,
	logical: DeviceLogical,
	physical: DevicePhysical,
	configuration: DeviceConfiguration,
	instance: super::instance::Instance,
}

impl Device {
	// ====== composition and queried facts ======

	pub(in crate::runtime) fn new(
		instance: &super::instance::Instance,
		physical: DevicePhysical,
	) -> crate::Result<Arc<Self>> {
		let configuration = DeviceConfiguration::new(instance, &physical);
		let logical = DeviceLogical::new(instance, &physical, &configuration)?;
		Ok(Arc::new(Self {
			logical,
			physical,
			configuration,
			instance: instance.clone(),
			#[cfg(feature = "viewer")]
			env_bake: Mutex::new(None),
			#[cfg(feature = "viewer")]
			env_ibl: Mutex::new(None),
			gi_probes: Mutex::new(None),
		}))
	}

	pub(in crate::runtime) fn logical(&self) -> &DeviceLogical {
		&self.logical
	}

	pub(in crate::runtime) fn compute_shared_memory_bytes(&self) -> u32 {
		self.physical.limits.max_compute_shared_memory_size
	}

	/// Queried per-dimension compute dispatch group limits.
	pub(in crate::runtime) const fn max_compute_work_group_count(&self) -> [u32; 3] {
		self.physical.limits.max_compute_work_group_count
	}

	/// Flatten linear work across two queried dispatch dimensions.
	pub(in crate::runtime) fn linear_dispatch_grid(
		&self,
		count: u32,
		group_size: u32,
	) -> crate::Result<[u32; 3]> {
		let limits = self.physical.limits;
		if group_size == 0
			|| group_size > limits.max_compute_work_group_size[0]
			|| group_size > limits.max_compute_work_group_invocations
		{
			return Err(crate::Error::invalid_argument(
				"linear dispatch group size exceeds device limits",
			));
		}
		let groups = count.div_ceil(group_size).max(1);
		let x = groups.min(limits.max_compute_work_group_count[0]);
		if x == 0 || limits.max_compute_work_group_count[1] == 0 {
			return Err(crate::Error::missing_capability(
				"device has no usable compute dispatch grid",
			));
		}
		let y = groups.div_ceil(x);
		if y > limits.max_compute_work_group_count[1] {
			return Err(crate::Error::invalid_argument(
				"linear work exceeds queried compute dispatch grid",
			));
		}
		Ok([x, y, 1])
	}

	/// Return whether the selected device can calibrate its timestamp domain
	/// against a POSIX monotonic host clock.
	pub(in crate::runtime) fn supports_clock_calibration(&self) -> bool {
		self.physical.limits.compute_timestamp_valid_bits != 0
			&& (self
				.configuration
				.extension_enabled(vk::KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME)
				|| self
					.configuration
					.extension_enabled(vk::EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME))
	}

	/// Sample paired device/host timestamps and retain the lowest-deviation
	/// pair, matching the donor `oa::Runtime::calibrateClock`.
	pub(in crate::runtime) fn calibrate_clock(
		&self,
		sample_count: u32,
	) -> crate::Result<crate::ClockCalibration> {
		if !(1..=1024).contains(&sample_count) {
			return Err(crate::Error::invalid_argument(
				"clock calibration sample count must be in [1, 1024]",
			));
		}
		if !self.supports_clock_calibration() {
			return Err(crate::Error::unavailable(
				"selected device does not expose calibrated timestamps",
			));
		}
		let use_khr = self
			.configuration
			.extension_enabled(vk::KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
		let instance = self.instance.raw();
		let query_domains = |count: *mut u32, domains: *mut vk::TimeDomainKHR| unsafe {
			if use_khr {
				instance.get_physical_device_calibrateable_time_domains_khr(
					self.physical.handle,
					count,
					domains,
				)
			} else {
				instance.get_physical_device_calibrateable_time_domains_ext(
					self.physical.handle,
					count,
					domains,
				)
			}
		};
		let mut domain_count = 0_u32;
		let count_result = query_domains(&mut domain_count, std::ptr::null_mut());
		match count_result {
			Ok(vk::Result::SUCCESS) if domain_count > 0 => {}
			Err(vk::CallError::MissingCommand(_)) => {
				return Err(crate::Error::unavailable(
					"calibrated timestamp entry points are unavailable",
				));
			}
			_ => {
				return Err(crate::Error::backend_dispatch_failure(
					"Vulkan",
					"calibrated timestamp domain query",
					count_result,
				));
			}
		}
		let mut domains = vec![vk::TimeDomainKHR::DEVICE_KHR; domain_count as usize];
		let list_result = query_domains(&mut domain_count, domains.as_mut_ptr());
		if let Err(vk::CallError::MissingCommand(_)) = list_result {
			return Err(crate::Error::unavailable(
				"calibrated timestamp entry points are unavailable",
			));
		}
		if list_result != Ok(vk::Result::SUCCESS) {
			return Err(crate::Error::backend_dispatch_failure(
				"Vulkan",
				"calibrated timestamp domain enumeration",
				list_result,
			));
		}
		let has_device = domains.contains(&vk::TimeDomainKHR::DEVICE_KHR);
		let has_monotonic = domains.contains(&vk::TimeDomainKHR::CLOCK_MONOTONIC_KHR);
		let has_monotonic_raw = domains.contains(&vk::TimeDomainKHR::CLOCK_MONOTONIC_RAW_KHR);
		if !has_device || !(has_monotonic || has_monotonic_raw) {
			return Err(crate::Error::unavailable(
				"device and POSIX monotonic clock domains cannot be calibrated together",
			));
		}

		let host_domain = if has_monotonic_raw {
			vk::TimeDomainKHR::CLOCK_MONOTONIC_RAW_KHR
		} else {
			vk::TimeDomainKHR::CLOCK_MONOTONIC_KHR
		};
		let infos = [
			vk::CalibratedTimestampInfoKHR::new().set_time_domain(vk::TimeDomainKHR::DEVICE_KHR),
			vk::CalibratedTimestampInfoKHR::new().set_time_domain(host_domain),
		];
		let device = self.raw();
		let mut best = crate::ClockCalibration::default();
		let mut have_best = false;
		for _ in 0..sample_count {
			let mut timestamps = [0_u64; 2];
			let mut maximum_deviation = 0_u64;
			// SAFETY: infos describes two domains; timestamps has room for two
			// results and maximum_deviation is a live u64. The extension is
			// enabled on this device.
			let sample_result = unsafe {
				if use_khr {
					device.get_calibrated_timestamps_khr(
						2,
						infos.as_ptr(),
						timestamps.as_mut_ptr(),
						&mut maximum_deviation,
					)
				} else {
					device.get_calibrated_timestamps_ext(
						2,
						infos.as_ptr(),
						timestamps.as_mut_ptr(),
						&mut maximum_deviation,
					)
				}
			};
			if let Err(vk::CallError::MissingCommand(_)) = sample_result {
				return Err(crate::Error::unavailable(
					"calibrated timestamp entry points are unavailable",
				));
			}
			if sample_result != Ok(vk::Result::SUCCESS) {
				return Err(crate::Error::backend_dispatch_failure(
					"Vulkan",
					"calibrated timestamp sample",
					sample_result,
				));
			}
			if have_best && maximum_deviation >= best.maximum_deviation_nanoseconds {
				continue;
			}
			let valid_bits = self.physical.limits.compute_timestamp_valid_bits;
			if valid_bits < 64 {
				timestamps[0] &= (1_u64 << valid_bits) - 1;
			}
			best = crate::ClockCalibration {
				device_timestamp_ticks: timestamps[0],
				host_timestamp_nanoseconds: timestamps[1],
				maximum_deviation_nanoseconds: maximum_deviation,
				device_nanoseconds_per_tick: self.physical.limits.timestamp_period_ns,
				device_timestamp_valid_bits: valid_bits,
				host_clock_domain: if has_monotonic_raw {
					crate::HostClockDomain::MonotonicRaw
				} else {
					crate::HostClockDomain::Monotonic
				},
			};
			have_best = true;
		}
		Ok(best)
	}

	// ====== logical execution ======

	pub(in crate::runtime) fn device_info(&self) -> crate::DeviceInfo {
		let mut info = self.physical.device_info();
		// Public descriptor capacities describe the actual heap, not the larger
		// admission budget. Keep the queried physical snapshot immutable.
		let (buffers, images) = self.descriptor_capacities();
		info.hardware.storage_buffer_descriptors = buffers;
		info.hardware.storage_image_descriptors = images;
		info
	}

	pub(in crate::runtime) fn configuration(&self) -> &DeviceConfiguration {
		&self.configuration
	}

	pub(super) fn descriptor_capacities(&self) -> (u32, u32) {
		self.logical.descriptors.capacities()
	}

	pub(in crate::runtime) fn execution_profile_name(&self) -> &'static str {
		match self.physical.profile {
			ExecutionProfile::Core => "Core (Vulkan 1.3+)",
			ExecutionProfile::Compatibility => "Compatibility (Vulkan 1.2)",
		}
	}

	pub(in crate::runtime) fn log_identity(&self) {
		// Currently always 1 device; the outer block is structured to
		// accept multiple devices (`,`-separated) when multi-device is added.
		let sched = crate::runtime::scheduler::TaskScheduler::shared();
		let topo = sched.topology();
		crate::log_info!(
			crate::LogComponent::OWNERSHIP,
			"oa::Runtime · v{} · Vulkan · 1 device {{",
			env!("CARGO_PKG_VERSION")
		);
		crate::log_info!(
			crate::LogComponent::RUNTIME,
			"  host: {} · sched {} fg / {} bg · jit {}",
			topo.summary(),
			sched.worker_count(crate::runtime::scheduler::TaskClass::Foreground),
			sched.worker_count(crate::runtime::scheduler::TaskClass::Background),
			topo.recommended_jit_workers()
		);
		log_compute_device(self, "  ", /* is_last */ true);
		crate::log_info!(crate::LogComponent::RUNTIME, "}}");
	}

	#[cfg(feature = "video")]
	pub(in crate::runtime) fn video_device_capabilities(
		&self,
	) -> Result<crate::video::VideoDeviceCapabilities> {
		let video = self.physical.video;
		let decoder_available = self.logical.video_decode_queue.is_some()
			&& video.decode_result_status_queries
			&& (video.h264_decode || video.h265_decode || video.av1_decode || video.vp9_decode);
		let encoder_available =
			self.logical.video_encode_queue.is_some() && (video.h264_encode || video.h265_encode);

		Ok(crate::video::VideoDeviceCapabilities {
			decode_queue_family: video.decode_queue_family,
			encode_queue_family: video.encode_queue_family,
			decode_result_status_queries: video.decode_result_status_queries,
			encode_result_status_queries: video.encode_result_status_queries,
			h264_decode: video.h264_decode,
			h265_decode: video.h265_decode,
			av1_decode: video.av1_decode,
			vp9_decode: video.vp9_decode,
			h264_encode: video.h264_encode,
			h265_encode: video.h265_encode,
			av1_encode: video.av1_encode,
			video_queues_enabled: self.logical.video_decode_queue.is_some()
				|| self.logical.video_encode_queue.is_some(),
			decoder_sessions_available: decoder_available,
			encoder_sessions_available: encoder_available,
		})
	}

	pub(in crate::runtime) fn has_graphics_queue(&self) -> bool {
		self.logical.graphics_queue.is_some()
			&& self.configuration.features().dynamic_rendering
			&& self.configuration.features().shader_draw_parameters
	}

	pub(in crate::runtime) fn require_ui_bindings(&self) -> Result<()> {
		if !self.optimal_format_supports(
			vk::Format::R8G8B8A8_UNORM,
			vk::FormatFeatureFlagBits::COLOR_ATTACHMENT_BIT
				| vk::FormatFeatureFlagBits::TRANSFER_SRC_BIT
				| vk::FormatFeatureFlagBits::TRANSFER_DST_BIT,
		) {
			return Err(Error::missing_capability(
				"UI requires RGBA8 color-attachment and transfer image support",
			));
		}
		if !self.has_graphics_queue() {
			return Err(Error::missing_capability(
				"UI requires a graphics queue with dynamic rendering",
			));
		}
		Ok(())
	}

	pub(in crate::runtime) fn supports_swapchain(&self) -> bool {
		self
			.configuration
			.extension_enabled(vk::KHR_SWAPCHAIN_EXTENSION_NAME)
	}

	pub(in crate::runtime) fn optimal_format_supports(
		&self,
		format: vk::Format,
		required: vk::FormatFeatureFlags,
	) -> bool {
		// SAFETY: the physical device and its owning instance are retained by this
		// Device. This query only reads immutable format capabilities.
		let mut properties = vk::FormatProperties::new();
		// SAFETY: the physical device and its owning instance are retained by this
		// Device; `properties` is live and writable for the call.
		let result = unsafe {
			self.instance.raw().get_physical_device_format_properties(
				self.physical.handle,
				format,
				&mut properties,
			)
		};
		matches!(result, Ok(())) && properties.optimal_tiling_features.contains(required)
	}

	pub(in crate::runtime) fn optimal_format_supports2(
		&self,
		format: vk::Format,
		required: vk::FormatFeatureFlags2,
	) -> bool {
		let mut properties3 = vk::FormatProperties3::new();
		let mut properties2 = match vk::FormatProperties2::new().push_next(&mut properties3) {
			Ok(p) => p,
			Err(_) => return false,
		};
		// SAFETY: the physical device and its owning instance are retained by this
		// Device; `properties2` and chained `properties3` are live for the call.
		let result = unsafe {
			self.instance.raw().get_physical_device_format_properties2(
				self.physical.handle,
				format,
				&mut properties2,
			)
		};
		matches!(result, Ok(())) && (properties3.optimal_tiling_features & required) == required
	}

	/// Lock the pipeline-creation state and return the primary cache handle.
	///
	/// The returned guard holds the creation lock for its lifetime; pass
	/// [`PipelineCacheGuard::raw`] to `vkCreate*Pipelines` while the guard is
	/// alive. A missing cache yields `NULL` for uncached creation.
	pub(in crate::runtime) fn pipeline_cache(&self) -> Result<PipelineCacheGuard<'_>> {
		let guard = self
			.logical
			.pipeline_creation
			.lock()
			.map_err(|_| Error::failed_precondition("Vulkan pipeline creation lock is poisoned"))?;
		let raw = guard
			.cache
			.as_ref()
			.map_or(vk::PipelineCache::NULL, pipeline::PipelineCache::raw);
		Ok(PipelineCacheGuard { _guard: guard, raw })
	}

	/// Create the vertex-color lit graphics pipeline for this device.
	pub(in crate::runtime) fn create_graphics_pipeline(&self) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::lit_pipeline_desc(),
		)
	}

	/// Create the flat-color material pipeline for this device.
	pub(in crate::runtime) fn create_flat_color_pipeline(
		&self,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::flat_color_pipeline_desc(),
		)
	}

	/// Create the procedural canvas-grid pipeline for this device.
	pub(in crate::runtime) fn create_canvas_grid_pipeline(
		&self,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::canvas_grid_pipeline_desc(),
		)
	}

	/// Create the world-space ground-grid Vulkan pipeline for scene frames.
	pub(in crate::runtime) fn create_scene_grid_pipeline(
		&self,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::scene_grid_pipeline_desc(),
		)
	}

	/// Create the HDR → display resolve pipeline for scene frames.
	pub(in crate::runtime) fn create_scene_post_pipeline(
		&self,
		sampler_layout: vk::DescriptorSetLayout,
		scene_layout: vk::DescriptorSetLayout,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::scene_post_pipeline_desc(sampler_layout, scene_layout),
		)
	}

	/// Create the single-dispatch compute HDR → display resolve pipeline (Wave 4C).
	pub(in crate::runtime) fn create_scene_post_compute_resolve_pipeline(
		&self,
		sampler_layout: vk::DescriptorSetLayout,
		scene_layout: vk::DescriptorSetLayout,
	) -> Result<ComputePipeline> {
		let words = pipeline::decode_spirv_bytes(pipeline::render::SCENE_POST_COMP_SPV)?;
		let cache = self.pipeline_cache()?;
		pipeline::ComputePipeline::from_words_with_layouts(
			std::sync::Arc::clone(&self.logical.handle),
			&[sampler_layout, scene_layout],
			&words,
			pipeline::render::SCENE_POST_COMP_WORKGROUP,
			self.physical.limits,
			cache.raw(),
		)
	}

	/// Create the depth-EQUAL rigid & GPU-skinned motion vector pipeline (Wave 4D).
	pub(in crate::runtime) fn create_scene_velocity_pipeline(
		&self,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::scene_velocity_pipeline_desc(),
		)
	}

	/// Create the Reverse-Z depth-only cutout pipeline for translucent DoF depth.
	pub(in crate::runtime) fn create_scene_dof_depth_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::scene_dof_depth_pipeline_desc(layout),
		)
	}

	/// Create a compute pipeline for an ad-hoc embedded artifact on the shared
	/// bindless descriptor layout. Reserved for non-registry kernels such as
	/// the video encoder's RGBA→NV12 conversion.
	#[cfg(oa_profile = "core")]
	pub(in crate::runtime) fn create_compute_pipeline(
		&self,
		artifact: &'static crate::runtime::dna::kernel::ShaderArtifact,
	) -> Result<pipeline::ComputePipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::ComputePipeline::new(
			std::sync::Arc::clone(&self.logical.handle),
			self.descriptor_layout(),
			artifact,
			self.physical.limits,
			cache.raw(),
		)
	}

	/// Create the owned descriptor set layouts for the unlit pipeline.
	pub(in crate::runtime) fn create_unlit_descriptor_layouts(
		&self,
		with_depth: bool,
	) -> Result<pipeline::render::UnlitDescriptorLayouts> {
		pipeline::render::UnlitDescriptorLayouts::new(
			std::sync::Arc::clone(&self.logical.handle),
			with_depth,
		)
	}

	pub(in crate::runtime) fn create_unlit_descriptor_arena(
		&self,
		layout: vk::DescriptorSetLayout,
		set_count: u32,
		with_depth: bool,
	) -> Result<pipeline::render::UnlitDescriptorArena> {
		pipeline::render::UnlitDescriptorArena::new(
			std::sync::Arc::clone(&self.logical.handle),
			layout,
			set_count,
			with_depth,
		)
	}

	/// Create the owned descriptor set layout for the bindless Surface pipeline.
	pub(in crate::runtime) fn create_surface_descriptor_layouts(
		&self,
	) -> Result<pipeline::render::SurfaceDescriptorLayouts> {
		let partially_bound = self
			.configuration
			.features()
			.descriptor_binding_partially_bound;
		pipeline::render::SurfaceDescriptorLayouts::new(
			std::sync::Arc::clone(&self.logical.handle),
			partially_bound,
		)
	}

	pub(in crate::runtime) fn create_surface_descriptor_arena(
		&self,
		scene_layout: vk::DescriptorSetLayout,
		set_count: u32,
	) -> Result<pipeline::render::SurfaceDescriptorArena> {
		let shadow_filter_linear = self.optimal_format_supports(
			pipeline::render::RENDER_DEPTH_FORMAT,
			vk::FormatFeatureFlagBits::SAMPLED_IMAGE_FILTER_LINEAR_BIT,
		);
		let partially_bound = self
			.configuration
			.features()
			.descriptor_binding_partially_bound;
		pipeline::render::SurfaceDescriptorArena::new(
			std::sync::Arc::clone(&self.logical.handle),
			scene_layout,
			set_count,
			shadow_filter_linear,
			partially_bound,
		)
	}

	/// Create the per-slot node/instances descriptor arena and the compute
	/// pipeline for scene instance propagation. The pipeline borrows the
	/// arena's set layout; the arena outlives it in `RendererState` order.
	pub(in crate::runtime) fn create_scene_transform(
		&self,
		set_count: u32,
	) -> Result<(pipeline::render::SceneTransformDescriptors, ComputePipeline)> {
		let descriptors = pipeline::render::SceneTransformDescriptors::new(
			std::sync::Arc::clone(&self.logical.handle),
			set_count,
		)?;
		let words = pipeline::decode_spirv_bytes(pipeline::render::SCENE_TRANSFORM_SPV)?;
		let cache = self.pipeline_cache()?;
		let pipeline = pipeline::ComputePipeline::from_words(
			std::sync::Arc::clone(&self.logical.handle),
			descriptors.layout,
			&words,
			pipeline::render::SCENE_TRANSFORM_WORKGROUP,
			self.physical.limits,
			cache.raw(),
		)?;
		Ok((descriptors, pipeline))
	}

	/// Create the per-slot descriptor arena and compute pipeline for GPU
	/// skeletal skinning (`scene_skinning.comp.slang`).
	pub(in crate::runtime) fn create_scene_skinning(
		&self,
		set_count: u32,
	) -> Result<(pipeline::render::SceneSkinningDescriptors, ComputePipeline)> {
		let descriptors = pipeline::render::SceneSkinningDescriptors::new(
			std::sync::Arc::clone(&self.logical.handle),
			set_count,
		)?;
		let words = pipeline::decode_spirv_bytes(pipeline::render::SCENE_SKINNING_SPV)?;
		let cache = self.pipeline_cache()?;
		let pipeline = pipeline::ComputePipeline::from_words(
			std::sync::Arc::clone(&self.logical.handle),
			descriptors.layout,
			&words,
			pipeline::render::SCENE_SKINNING_WORKGROUP,
			self.physical.limits,
			cache.raw(),
		)?;
		Ok((descriptors, pipeline))
	}

	pub(in crate::runtime) fn supports_indirect_cull(&self) -> bool {
		let f = self.configuration.features();
		f.draw_indirect_count && f.multi_draw_indirect && f.draw_indirect_first_instance
	}

	pub(in crate::runtime) fn create_scene_hiz(
		&self,
		set_count: u32,
	) -> Result<(pipeline::render::SceneHizDescriptors, ComputePipeline)> {
		let descriptors = pipeline::render::SceneHizDescriptors::new(
			std::sync::Arc::clone(&self.logical.handle),
			set_count,
		)?;
		let words = pipeline::decode_spirv_bytes(pipeline::render::SCENE_HIZ_SPV)?;
		let cache = self.pipeline_cache()?;
		let pipeline = pipeline::ComputePipeline::from_words(
			std::sync::Arc::clone(&self.logical.handle),
			descriptors.layout,
			&words,
			pipeline::render::SCENE_HIZ_WORKGROUP,
			self.physical.limits,
			cache.raw(),
		)?;
		Ok((descriptors, pipeline))
	}

	pub(in crate::runtime) fn create_scene_light_grid(
		&self,
		set_count: u32,
	) -> Result<(pipeline::render::SceneLightGridDescriptors, ComputePipeline)> {
		let descriptors = pipeline::render::SceneLightGridDescriptors::new(
			std::sync::Arc::clone(&self.logical.handle),
			set_count,
		)?;
		let words = pipeline::decode_spirv_bytes(pipeline::render::SCENE_LIGHT_GRID_SPV)?;
		let cache = self.pipeline_cache()?;
		let pipeline = pipeline::ComputePipeline::from_words(
			std::sync::Arc::clone(&self.logical.handle),
			descriptors.layout,
			&words,
			pipeline::render::SCENE_LIGHT_GRID_WORKGROUP,
			self.physical.limits,
			cache.raw(),
		)?;
		Ok((descriptors, pipeline))
	}

	pub(in crate::runtime) fn create_scene_temporal(
		&self,
		set_count: u32,
	) -> Result<(pipeline::render::SceneTemporalDescriptors, ComputePipeline)> {
		let descriptors = pipeline::render::SceneTemporalDescriptors::new(
			std::sync::Arc::clone(&self.logical.handle),
			set_count,
		)?;
		let words = pipeline::decode_spirv_bytes(pipeline::render::SCENE_TEMPORAL_SPV)?;
		let cache = self.pipeline_cache()?;
		let pipeline = pipeline::ComputePipeline::from_words(
			std::sync::Arc::clone(&self.logical.handle),
			descriptors.layout,
			&words,
			pipeline::render::SCENE_TEMPORAL_WORKGROUP,
			self.physical.limits,
			cache.raw(),
		)?;
		Ok((descriptors, pipeline))
	}

	pub(in crate::runtime) fn create_scene_taa(
		&self,
		set_count: u32,
	) -> Result<(pipeline::render::SceneTaaDescriptors, ComputePipeline)> {
		let descriptors = pipeline::render::SceneTaaDescriptors::new(
			std::sync::Arc::clone(&self.logical.handle),
			set_count,
		)?;
		let words = pipeline::decode_spirv_bytes(pipeline::render::SCENE_TAA_SPV)?;
		let cache = self.pipeline_cache()?;
		let pipeline = pipeline::ComputePipeline::from_words(
			std::sync::Arc::clone(&self.logical.handle),
			descriptors.layout,
			&words,
			pipeline::render::SCENE_TAA_WORKGROUP,
			self.physical.limits,
			cache.raw(),
		)?;
		Ok((descriptors, pipeline))
	}

	pub(in crate::runtime) fn create_scene_cull(
		&self,
		set_count: u32,
	) -> Result<(pipeline::render::SceneCullDescriptors, ComputePipeline)> {
		let descriptors = pipeline::render::SceneCullDescriptors::new(
			std::sync::Arc::clone(&self.logical.handle),
			set_count,
		)?;
		let words = pipeline::decode_spirv_bytes(pipeline::render::SCENE_CULL_SPV)?;
		let cache = self.pipeline_cache()?;
		let pipeline = pipeline::ComputePipeline::from_words_without_push(
			std::sync::Arc::clone(&self.logical.handle),
			descriptors.layout,
			&words,
			pipeline::render::SCENE_CULL_WORKGROUP,
			self.physical.limits,
			cache.raw(),
		)?;
		Ok((descriptors, pipeline))
	}

	pub(in crate::runtime) fn create_scene_exposure(
		&self,
		set_count: u32,
	) -> Result<(
		pipeline::render::SceneExposureDescriptors,
		ComputePipeline,
		ComputePipeline,
	)> {
		let descriptors = pipeline::render::SceneExposureDescriptors::new(
			std::sync::Arc::clone(&self.logical.handle),
			set_count,
		)?;
		let cache = self.pipeline_cache()?;
		let hist_words = pipeline::decode_spirv_bytes(pipeline::render::SCENE_EXPOSURE_HIST_SPV)?;
		let hist_pipeline = pipeline::ComputePipeline::from_words(
			std::sync::Arc::clone(&self.logical.handle),
			descriptors.hist_layout,
			&hist_words,
			pipeline::render::SCENE_EXPOSURE_HIST_WORKGROUP,
			self.physical.limits,
			cache.raw(),
		)?;
		let adapt_words = pipeline::decode_spirv_bytes(pipeline::render::SCENE_EXPOSURE_ADAPT_SPV)?;
		let adapt_pipeline = pipeline::ComputePipeline::from_words(
			std::sync::Arc::clone(&self.logical.handle),
			descriptors.adapt_layout,
			&adapt_words,
			pipeline::render::SCENE_EXPOSURE_ADAPT_WORKGROUP,
			self.physical.limits,
			cache.raw(),
		)?;
		Ok((descriptors, hist_pipeline, adapt_pipeline))
	}

	pub(in crate::runtime) fn create_scene_post_compute(
		&self,
		scene_layout: vk::DescriptorSetLayout,
		set_count: u32,
	) -> Result<(
		pipeline::render::ScenePostComputeDescriptors,
		pipeline::render::ScenePostComputePipelines,
	)> {
		let descriptors = pipeline::render::ScenePostComputeDescriptors::new(
			std::sync::Arc::clone(&self.logical.handle),
			set_count,
		)?;
		let cache = self.pipeline_cache()?;
		let fx_only = [descriptors.fx_layout];
		let fx_and_scene = [descriptors.fx_layout, scene_layout];
		let bloom_only = [descriptors.bloom_layout];
		let hdr_mips_only = [descriptors.hdr_mips_layout];
		let build =
			|spv: &[u8], layouts: &[vk::DescriptorSetLayout], wg: [u32; 3]| -> Result<ComputePipeline> {
				let words = pipeline::decode_spirv_bytes(spv)?;
				pipeline::ComputePipeline::from_words_with_layouts(
					std::sync::Arc::clone(&self.logical.handle),
					layouts,
					&words,
					wg,
					self.physical.limits,
					cache.raw(),
				)
			};
		let pipelines = pipeline::render::ScenePostComputePipelines {
			hdr_mips: build(
				pipeline::render::SCENE_HDR_MIPS_SPV,
				&hdr_mips_only,
				[16, 16, 1],
			)?,
			sun_occ: build(pipeline::render::SCENE_SUN_OCC_SPV, &fx_only, [1, 1, 1])?,
			bloom: build(pipeline::render::SCENE_BLOOM_SPV, &bloom_only, [8, 8, 1])?,
			ss_lighting: build(
				pipeline::render::SCENE_SS_LIGHTING_SPV,
				&fx_and_scene,
				[8, 8, 1],
			)?,
			ss_blur: build(pipeline::render::SCENE_SS_BLUR_SPV, &fx_only, [8, 8, 1])?,
			ssr: build(pipeline::render::SCENE_SSR_SPV, &fx_and_scene, [8, 8, 1])?,
			dof: build(pipeline::render::SCENE_DOF_SPV, &fx_and_scene, [16, 16, 1])?,
		};
		Ok((descriptors, pipelines))
	}

	/// Allocate and initialize a 1×1 `D32_SFLOAT` depth image cleared to `1.0`
	/// in `SHADER_READ_ONLY_OPTIMAL` layout for shadow-sampler fallback binding.
	pub(in crate::runtime) fn record_depth_fallback_init(
		&self,
		attachment: &logical::image::RenderAttachment,
	) -> Result<RecordedCommandBuffer> {
		let image = attachment.image;
		self.record_presentation_commands(|command| {
			let range = vk::ImageSubresourceRange::new()
				.set_aspect_mask(vk::ImageAspectFlagBits::DEPTH_BIT)
				.set_level_count(1)
				.set_layer_count(1);
			let to_clear = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::NONE)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::CLEAR_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
				.set_old_layout(vk::ImageLayout::UNDEFINED)
				.set_new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
				.set_image(image)
				.set_subresource_range(range);
			unsafe {
				self.pipeline_barrier(
					command,
					&vk::DependencyInfo::new()
						.set_image_memory_barriers(std::slice::from_ref(&to_clear))
						.map_err(Error::from)?,
				)?;
				let clear = vk::ClearDepthStencilValue::new().set_depth(1.0);
				self.logical.handle.cmd_clear_depth_stencil_image(
					command,
					image,
					vk::ImageLayout::TRANSFER_DST_OPTIMAL,
					&clear,
					&[range],
				)?;
				let to_read = vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::CLEAR_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(image)
					.set_subresource_range(range);
				self.pipeline_barrier(
					command,
					&vk::DependencyInfo::new()
						.set_image_memory_barriers(std::slice::from_ref(&to_read))
						.map_err(Error::from)?,
				)?;
			}
			Ok(())
		})
	}

	/// Lazily create and return the dome-bake descriptor arena and compute
	/// pipeline (`env_bake.comp.slang`). The returned tuple borrows from the
	/// lazily held pair — the caller submits the bake while the Mutex guard
	/// is dropped, and repeated calls reuse the same objects.
	#[cfg(feature = "viewer")]
	pub(in crate::runtime) fn env_bake(
		&self,
	) -> Result<
		std::sync::MutexGuard<
			'_,
			Option<(
				pipeline::render::EnvBakeDescriptors,
				pipeline::ComputePipeline,
			)>,
		>,
	> {
		let mut guard = self
			.env_bake
			.lock()
			.map_err(|_| Error::failed_precondition("env-bake pipeline lock is poisoned"))?;
		if guard.is_none() {
			let descriptors =
				pipeline::render::EnvBakeDescriptors::new(std::sync::Arc::clone(&self.logical.handle))?;
			let words = pipeline::decode_spirv_bytes(pipeline::render::ENV_BAKE_SPV)?;
			let cache = self.pipeline_cache()?;
			let pipeline = pipeline::ComputePipeline::from_words(
				std::sync::Arc::clone(&self.logical.handle),
				descriptors.layout,
				&words,
				pipeline::render::ENV_BAKE_WORKGROUP,
				self.physical.limits,
				cache.raw(),
			)?;
			*guard = Some((descriptors, pipeline));
		}
		Ok(guard)
	}

	/// Lazily create and return the split-sum IBL descriptor arenas and
	/// compute pipelines: the one-shot BRDF LUT bake
	/// (`scene_env_brdf.comp.slang`) and the dome GGX prefilter + SH9
	/// projection (`scene_env_convolve.comp.slang`).
	#[cfg(feature = "viewer")]
	pub(in crate::runtime) fn env_ibl(
		&self,
	) -> Result<std::sync::MutexGuard<'_, Option<EnvIblBundle>>> {
		let mut guard = self
			.env_ibl
			.lock()
			.map_err(|_| Error::failed_precondition("env-ibl pipeline lock is poisoned"))?;
		if guard.is_none() {
			let lut_descriptors =
				pipeline::render::EnvLutDescriptors::new(std::sync::Arc::clone(&self.logical.handle))?;
			let lut_words = pipeline::decode_spirv_bytes(pipeline::render::SCENE_ENV_BRDF_SPV)?;
			let cache = self.pipeline_cache()?;
			let lut_pipeline = pipeline::ComputePipeline::from_words(
				std::sync::Arc::clone(&self.logical.handle),
				lut_descriptors.layout,
				&lut_words,
				pipeline::render::ENV_BRDF_WORKGROUP,
				self.physical.limits,
				cache.raw(),
			)?;
			let convolve_descriptors = pipeline::render::DomeConvolveDescriptors::new(
				std::sync::Arc::clone(&self.logical.handle),
			)?;
			let convolve_words = pipeline::decode_spirv_bytes(pipeline::render::SCENE_ENV_CONVOLVE_SPV)?;
			let convolve_pipeline = pipeline::ComputePipeline::from_words(
				std::sync::Arc::clone(&self.logical.handle),
				convolve_descriptors.layout,
				&convolve_words,
				pipeline::render::ENV_CONVOLVE_WORKGROUP,
				self.physical.limits,
				cache.raw(),
			)?;
			*guard = Some((
				lut_descriptors,
				lut_pipeline,
				convolve_descriptors,
				convolve_pipeline,
			));
		}
		Ok(guard)
	}

	/// Lazily create and return the GPU compute World GI probe baker descriptors
	/// and pipeline (`scene_gi_probes.comp.slang`).
	#[allow(clippy::type_complexity)]
	pub(in crate::runtime) fn gi_probes(
		&self,
	) -> Result<
		std::sync::MutexGuard<
			'_,
			Option<(
				pipeline::render::SceneGiProbesDescriptors,
				pipeline::ComputePipeline,
			)>,
		>,
	> {
		let mut guard = self
			.gi_probes
			.lock()
			.map_err(|_| Error::failed_precondition("gi-probes pipeline lock is poisoned"))?;
		if guard.is_none() {
			let descriptors = pipeline::render::SceneGiProbesDescriptors::new(std::sync::Arc::clone(
				&self.logical.handle,
			))?;
			let words = pipeline::decode_spirv_bytes(pipeline::render::SCENE_GI_PROBES_SPV)?;
			let cache = self.pipeline_cache()?;
			let pipeline = pipeline::ComputePipeline::from_words(
				std::sync::Arc::clone(&self.logical.handle),
				descriptors.layout,
				&words,
				pipeline::render::SCENE_GI_PROBES_WORKGROUP,
				self.physical.limits,
				cache.raw(),
			)?;
			*guard = Some((descriptors, pipeline));
		}
		Ok(guard)
	}

	/// Create the unlit textured material pipeline for this device.
	///
	/// `sampler_layout` is the descriptor-set layout for set 1 (one combined
	/// image sampler at binding 0, the base-color texture).
	pub(in crate::runtime) fn create_unlit_pipeline(
		&self,
		sampler_layout: vk::DescriptorSetLayout,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::unlit_pipeline_desc(sampler_layout),
		)
	}

	/// Create the bindless Surface PBR pipeline for this device.
	///
	/// `scene_layout` is set 0 (scene lights UBO + IBL + bindless material textures/SSBO).
	pub(in crate::runtime) fn create_surface_pipeline(
		&self,
		scene_layout: vk::DescriptorSetLayout,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::surface_pipeline_desc(scene_layout),
		)
	}

	pub(in crate::runtime) fn create_surface_wire_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::surface_wire_pipeline_desc(layout),
		)
	}

	/// Surface opaque variant with hardware back-face culling.
	pub(in crate::runtime) fn create_surface_cull_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::surface_cull_pipeline_desc(layout),
		)
	}

	pub(in crate::runtime) fn create_surface_mrt_pipelines(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<[pipeline::GraphicsPipeline; 2]> {
		let cache = self.pipeline_cache()?;
		let opaque = pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::surface_mrt_pipeline_desc(layout, false),
		)?;
		let cull = pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::surface_mrt_pipeline_desc(layout, true),
		)?;
		Ok([opaque, cull])
	}

	pub(in crate::runtime) fn create_scene_shadow_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::scene_shadow_pipeline_desc(layout),
		)
	}

	/// Vertex-only depth pipeline for opaque shadow casters.
	pub(in crate::runtime) fn create_scene_shadow_opaque_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::scene_shadow_opaque_pipeline_desc(layout),
		)
	}

	/// Vertex-only `[double_sided, cull_back]` Z-prepass pipelines for dense opaque scenes.
	pub(in crate::runtime) fn create_scene_z_prepass_pipelines(
		&self,
		layout: vk::PipelineLayout,
		samples: vk::SampleCountFlags,
	) -> Result<[pipeline::GraphicsPipeline; 2]> {
		let cache = self.pipeline_cache()?;
		let double_sided = pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::scene_z_prepass_pipeline_desc(layout, false, samples),
		)?;
		let cull_back = pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::scene_z_prepass_pipeline_desc(layout, true, samples),
		)?;
		Ok([double_sided, cull_back])
	}

	pub(in crate::runtime) fn create_selection_mask_pipeline(
		&self,
		layout: vk::PipelineLayout,
		wireframe: bool,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::selection_mask_pipeline_desc(layout, wireframe),
		)
	}

	pub(in crate::runtime) fn create_scene_pick_pipeline(
		&self,
		layout: vk::PipelineLayout,
		wireframe: bool,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::scene_pick_pipeline_desc(layout, wireframe),
		)
	}

	pub(in crate::runtime) fn create_scene_overlay_pipeline(
		&self,
		line_list: bool,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::scene_overlay_pipeline_desc(line_list),
		)
	}

	pub(in crate::runtime) fn create_scene_gbuffer_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::scene_gbuffer_pipeline_desc(layout),
		)
	}

	/// Create the Surface transparent-blend pipeline for this device.
	///
	/// Shares the same pipeline layout (and descriptor set layouts) as the
	/// opaque variant; only the depth-write and blend state differ.
	pub(in crate::runtime) fn create_surface_blend_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<pipeline::GraphicsPipeline> {
		let cache = self.pipeline_cache()?;
		pipeline::GraphicsPipeline::create(
			&self.logical.handle,
			Some(self.physical.limits.max_push_constants_size),
			cache.raw(),
			&pipeline::render::surface_blend_pipeline_desc(layout),
		)
	}

	/// Maximum square D32 sampled depth atlas usable as a render area.
	pub(in crate::runtime) fn max_scene_shadow_extent(&self) -> Option<u32> {
		let query = vk::PhysicalDeviceImageFormatInfo2::new()
			.set_format(pipeline::render::RENDER_DEPTH_FORMAT)
			.set_type(vk::ImageType::_2D)
			.set_tiling(vk::ImageTiling::OPTIMAL)
			.set_usage(logical::image::SAMPLED_SCENE_DEPTH_USAGE);
		let mut image = vk::ImageFormatProperties2::new();
		let mut device = vk::PhysicalDeviceProperties2::new();
		// SAFETY: the retained instance owns the physical device, and both outputs are live.
		unsafe {
			let instance = self.instance.raw();
			instance
				.get_physical_device_image_format_properties2(self.physical.handle, &query, &mut image)
				.ok()?;
			instance
				.get_physical_device_properties2(self.physical.handle, &mut device)
				.ok()?;
		}
		let image = image.image_format_properties;
		let limits = device.properties.limits;
		let max_square_texels = image.max_resource_size / 4; // D32, one sample.
		Some(
			image
				.max_extent
				.width
				.min(image.max_extent.height)
				.min(u32::try_from(max_square_texels.isqrt()).ok()?)
				.min(limits.max_framebuffer_width)
				.min(limits.max_framebuffer_height)
				.min(limits.max_viewport_dimensions[0])
				.min(limits.max_viewport_dimensions[1])
				.min(limits.viewport_bounds_range[1] as u32),
		)
	}

	/// Donor: oacpp/source/cpp/lib/oa/render/renderer3d.cpp target admission.
	/// Use SAMPLE_ZERO when MIN is unavailable so devices can still resolve HDR
	/// coverage and provide single-sample depth to the grid and SSAO.
	/// Returns the sample-count bitmask supported by both scene formats and
	/// the device limits, plus the best depth-resolve mode. `None` when no
	/// multisampled scene path is possible.
	pub(in crate::runtime) fn scene_multisample(
		&self,
		width: u32,
		height: u32,
	) -> Option<(vk::SampleCountFlags, vk::ResolveModeFlags)> {
		use pipeline::render::{RENDER_DEPTH_FORMAT, RENDER_HDR_FORMAT};
		let mut common = vk::SampleCountFlagBits::_2_BIT
			| vk::SampleCountFlagBits::_4_BIT
			| vk::SampleCountFlagBits::_8_BIT
			| vk::SampleCountFlagBits::_16_BIT
			| vk::SampleCountFlagBits::_32_BIT
			| vk::SampleCountFlagBits::_64_BIT;
		for (format, usage) in [
			(
				RENDER_HDR_FORMAT,
				vk::ImageUsageFlagBits::COLOR_ATTACHMENT_BIT,
			),
			(
				RENDER_DEPTH_FORMAT,
				vk::ImageUsageFlagBits::DEPTH_STENCIL_ATTACHMENT_BIT,
			),
		] {
			let query = vk::PhysicalDeviceImageFormatInfo2::new()
				.set_format(format)
				.set_type(vk::ImageType::_2D)
				.set_tiling(vk::ImageTiling::OPTIMAL)
				.set_usage(usage);
			let mut properties = vk::ImageFormatProperties2::new();
			// SAFETY: the retained instance owns this physical device and the query is read-only.
			unsafe {
				self
					.instance
					.raw()
					.get_physical_device_image_format_properties2(
						self.physical.handle,
						&query,
						&mut properties,
					)
			}
			.ok()?;
			let properties = properties.image_format_properties;
			if width > properties.max_extent.width || height > properties.max_extent.height {
				return None;
			}
			common = common & properties.sample_counts;
		}
		let mut depth = vk::PhysicalDeviceDepthStencilResolveProperties::new();
		let mut properties = vk::PhysicalDeviceProperties2::new()
			.push_next(&mut depth)
			.ok()?;
		// SAFETY: the retained instance owns this device and the output chain is live.
		unsafe {
			self
				.instance
				.raw()
				.get_physical_device_properties2(self.physical.handle, &mut properties)
		}
		.ok()?;
		let limits = properties.properties.limits;
		let common =
			common & limits.framebuffer_color_sample_counts & limits.framebuffer_depth_sample_counts;
		if common == vk::SampleCountFlagBits::empty() {
			return None;
		}
		// Reverse-Z: closest depth is MAX_BIT (1.0 near -> 0.0 far).
		let mode = [
			vk::ResolveModeFlagBits::MAX_BIT,
			vk::ResolveModeFlagBits::SAMPLE_ZERO_BIT,
		]
		.into_iter()
		.find(|&mode| depth.supported_depth_resolve_modes.contains(mode))?;
		Some((common, mode))
	}

	pub(in crate::runtime) fn create_multisampled_surface_pipelines(
		&self,
		scene_layout: vk::DescriptorSetLayout,
		samples: vk::SampleCountFlags,
	) -> Result<[pipeline::GraphicsPipeline; 4]> {
		let cache = self.pipeline_cache()?;
		let create = |mut desc: pipeline::GraphicsPipelineDesc| {
			desc.samples = samples;
			pipeline::GraphicsPipeline::create(
				&self.logical.handle,
				Some(self.physical.limits.max_push_constants_size),
				cache.raw(),
				&desc,
			)
		};
		let opaque = create(pipeline::render::surface_pipeline_desc(scene_layout))?;
		let wire = create(pipeline::render::surface_wire_pipeline_desc(
			opaque.layout(),
		))?;
		let blend = create(pipeline::render::surface_blend_pipeline_desc(
			opaque.layout(),
		))?;
		let cull = create(pipeline::render::surface_cull_pipeline_desc(
			opaque.layout(),
		))?;
		Ok([wire, blend, opaque, cull])
	}

	/// Allocate a device-local buffer for static geometry or GPU compute outputs.
	pub(in crate::runtime) fn allocate_device_local_mesh_buffer(
		self: &Arc<Self>,
		size: usize,
		usage: vk::BufferUsageFlags,
	) -> Result<MeshBuffer> {
		MeshBuffer::new_device_local(self, size, usage)
	}

	/// Allocate a host-visible persistently-mapped buffer for mesh vertex or index data.
	pub(in crate::runtime) fn allocate_mesh_buffer(
		self: &Arc<Self>,
		size: usize,
		usage: vk::BufferUsageFlags,
	) -> Result<MeshBuffer> {
		MeshBuffer::new(self, size, usage)
	}

	#[cfg(feature = "video")]
	pub(in crate::runtime) fn video_decode_capabilities(
		&self,
		profile: crate::video::VideoDecodeProfile,
	) -> Result<crate::video::VideoDecodeCapabilities> {
		video::query_decode_capabilities(&self.instance, &self.physical, profile)
	}

	#[cfg(feature = "video")]
	pub(in crate::runtime) fn video_decode_formats(
		&self,
		profile: crate::video::VideoDecodeProfile,
	) -> Result<crate::video::VideoDecodeFormats> {
		video::query_decode_formats(&self.instance, &self.physical, profile)
	}

	#[cfg(feature = "video")]
	pub(in crate::runtime) fn video_encode_capabilities(
		&self,
		profile: crate::video::VideoEncodeProfile,
	) -> Result<crate::video::VideoEncodeCapabilities> {
		video::query_encode_capabilities(&self.instance, &self.physical, profile)
	}

	#[cfg(feature = "video")]
	pub(in crate::runtime) fn video_encode_formats(
		&self,
		profile: crate::video::VideoEncodeProfile,
	) -> Result<crate::video::VideoEncodeFormats> {
		video::query_encode_formats(&self.instance, &self.physical, profile)
	}

	pub(in crate::runtime) fn physical(&self) -> &DevicePhysical {
		&self.physical
	}

	/// Merged driver cache bytes for the Runtime persistence coordinator, or
	/// `None` when no cache exists or the query fails — the coordinator keeps
	/// the previously committed section in that case.
	pub(in crate::runtime) fn pipeline_cache_data(&self) -> Option<Vec<u8>> {
		self.logical.pipeline_cache_data()
	}

	/// Device-lifetime fusion decision counters.
	pub(in crate::runtime) fn fusion_census(
		&self,
	) -> &crate::runtime::dna::fusion::census::FusionCensus {
		&self.logical.fusion_census
	}

	/// Per-device tape-vs-per-op element bound for elementwise fusion.
	/// Below or equal, a fused segment may take the tape route; above, the
	/// tape route declines and the segment splits to per-op kernels unless
	/// JIT admits a specialization.
	pub(in crate::runtime) fn tape_bound_elements(&self) -> u32 {
		self.logical.tape_bound_elements
	}

	/// Per-device single-head SDPA merge admission. Routing policy, not a
	/// capability bound — the qualified trajectory record, not kernel
	/// presence, is the gate.
	pub(in crate::runtime) fn single_head_sdpa_route(&self) -> bool {
		self.logical.single_head_sdpa_route
	}

	/// Per-device estimated submission-cost budget in nanoseconds. Plans
	/// whose summed node estimates exceed it split at legal node
	/// boundaries; a single node over budget declines before submission
	/// with a typed error. Estimate, not a hang guarantee.
	pub(in crate::runtime) fn submission_budget_ns(&self) -> u64 {
		self.logical.submission_budget_ns
	}

	/// Whether zero-hitch background graphics JIT specialization is enabled.
	/// Enabled by default (falls back transparently to the precompiled uber-shader
	/// while compiling or when `libslang-compiler` is unavailable); set
	/// `OA_JIT_GRAPHICS=0` to disable explicitly.
	pub(in crate::runtime) fn jit_graphics_enabled(&self) -> bool {
		!matches!(
			std::env::var("OA_JIT_GRAPHICS").as_deref(),
			Ok("0" | "false" | "FALSE" | "off" | "OFF")
		)
	}

	/// Zero-hitch background uber-to-JIT specialization for `scene_post.frag.slang`.
	///
	/// Returns `None` while the background `oa-jit-compile` thread compiles and
	/// validates the dead-code-eliminated fragment SPIR-V for `post_flags`, then
	/// returns the published [`pipeline::GraphicsPipeline`] on subsequent frames.
	pub(in crate::runtime) fn jit_admit_scene_post_pipeline(
		&self,
		post_flags: u32,
		sampler_layout: vk::DescriptorSetLayout,
		scene_layout: vk::DescriptorSetLayout,
	) -> Option<Arc<pipeline::GraphicsPipeline>> {
		if !self.jit_graphics_enabled() {
			return None;
		}
		let mut key = Vec::with_capacity(24);
		key.extend_from_slice(b"oa.gfx.scene_post.v2:");
		key.extend_from_slice(&post_flags.to_le_bytes());
		let desc = pipeline::render::scene_post_pipeline_desc(sampler_layout, scene_layout);
		self.logical.jit.lock().ok()?.admit_graphics_fragment(
			self,
			key,
			|| {
				format!(
					"#define OA_SPECIALIZED_POST_FLAGS {post_flags}u\n{}",
					pipeline::render::SCENE_POST_JIT_SOURCE
				)
			},
			&desc,
		)
	}

	/// Zero-hitch background uber-to-JIT specialization for `scene_post.comp.slang`.
	pub(in crate::runtime) fn jit_admit_scene_post_compute_pipeline(
		&self,
		post_flags: u32,
		sampler_layout: vk::DescriptorSetLayout,
		scene_layout: vk::DescriptorSetLayout,
	) -> Option<Arc<ComputePipeline>> {
		if !self.jit_graphics_enabled() {
			return None;
		}
		let mut key = Vec::with_capacity(28);
		key.extend_from_slice(b"oa.comp.scene_post.v2:");
		key.extend_from_slice(&post_flags.to_le_bytes());
		let sig = 0x504f_5354_0000_0000_u64 ^ u64::from(post_flags);
		match self.logical.jit.lock().ok()?.admit_render_compute(
			self,
			sig,
			key,
			pipeline::render::SCENE_POST_COMP_WORKGROUP,
			&[sampler_layout, scene_layout],
			|| {
				format!(
					"#define OA_SCENE_POST_COMPUTE\n#define OA_SPECIALIZED_POST_FLAGS {post_flags}u\n{}",
					pipeline::render::SCENE_POST_JIT_SOURCE
				)
			},
		) {
			logical::specialization::RenderComputeAdmission::Fused { pipeline, .. } => Some(pipeline),
			logical::specialization::RenderComputeAdmission::Split { .. } => None,
		}
	}

	/// Request a background JIT-specialized `surface` fragment pipeline for an
	/// editor node-graph material. `statements` splice into the
	/// `OA_MATERIAL_GRAPH` block of the flattened surface fragment source and
	/// compose with `OA_SPECIALIZED_SURFACE_FLAGS` (`feat_flags`) so unused
	/// display modes, inactive PBR lobes, and `discard` paths are dead-code
	/// eliminated identically to standard materials (preserving Hardware
	/// Early-Z on opaque graph materials).
	#[allow(clippy::too_many_arguments)]
	pub(in crate::runtime) fn jit_admit_surface_graph(
		&self,
		feat_flags: u32,
		statements: &str,
		cull_back: bool,
		mrt: bool,
		blend: bool,
		samples: vk::SampleCountFlags,
		scene_layout: vk::DescriptorSetLayout,
		surface_layout: vk::PipelineLayout,
	) -> Option<Arc<pipeline::GraphicsPipeline>> {
		if !self.jit_graphics_enabled() {
			return None;
		}
		let mut key = Vec::with_capacity(statements.len() + 56);
		key.extend_from_slice(b"oa.gfx.surface_graph.v4:");
		key.push(u8::from(cull_back));
		key.push(u8::from(mrt));
		key.push(u8::from(blend));
		key.extend_from_slice(&samples.as_raw().to_le_bytes());
		key.extend_from_slice(&feat_flags.to_le_bytes());
		key.extend_from_slice(statements.as_bytes());
		let mut desc = if blend {
			pipeline::render::surface_blend_pipeline_desc(surface_layout)
		} else if mrt {
			pipeline::render::surface_mrt_pipeline_desc(surface_layout, cull_back)
		} else if cull_back {
			pipeline::render::surface_cull_pipeline_desc(surface_layout)
		} else {
			pipeline::render::surface_pipeline_desc(scene_layout)
		};
		desc.samples = samples;
		let statements = statements.to_owned();
		let mrt_define = if mrt && !blend {
			"#define SURFACE_MRT_GBUFFER 1\n"
		} else {
			""
		};
		self.logical.jit.lock().ok()?.admit_graphics_fragment(
			self,
			key,
			move || {
				format!(
					"{mrt_define}#define OA_SPECIALIZED_SURFACE_FLAGS {feat_flags}u\n#define OA_MATERIAL_GRAPH 1\n{}",
					pipeline::render::SURFACE_JIT_SOURCE
						.replace(pipeline::render::SURFACE_GRAPH_MARKER, &statements)
				)
			},
			&desc,
		)
	}

	/// Request a background JIT-specialized `surface` fragment pipeline for a
	/// standard (non-graph) material keyed by its active feature bitmask
	/// (`OA_SPECIALIZED_SURFACE_FLAGS`). Dead-code-eliminates inactive display
	/// modes, shading lobes (coat/sheen/anisotropy/transmission/SSS/World GI),
	/// and `discard` paths to shrink VGPR pressure and restore Hardware Early-Z.
	#[allow(clippy::too_many_arguments)]
	pub(in crate::runtime) fn jit_admit_surface_features(
		&self,
		feat_flags: u32,
		cull_back: bool,
		mrt: bool,
		blend: bool,
		samples: vk::SampleCountFlags,
		scene_layout: vk::DescriptorSetLayout,
		surface_layout: vk::PipelineLayout,
	) -> Option<Arc<pipeline::GraphicsPipeline>> {
		if !self.jit_graphics_enabled() {
			return None;
		}
		let mut key = Vec::with_capacity(40);
		key.extend_from_slice(b"oa.gfx.surface_feat.v2:");
		key.push(u8::from(cull_back));
		key.push(u8::from(mrt));
		key.push(u8::from(blend));
		key.extend_from_slice(&samples.as_raw().to_le_bytes());
		key.extend_from_slice(&feat_flags.to_le_bytes());
		let mut desc = if blend {
			pipeline::render::surface_blend_pipeline_desc(surface_layout)
		} else if mrt {
			pipeline::render::surface_mrt_pipeline_desc(surface_layout, cull_back)
		} else if cull_back {
			pipeline::render::surface_cull_pipeline_desc(surface_layout)
		} else {
			pipeline::render::surface_pipeline_desc(scene_layout)
		};
		desc.samples = samples;
		let mrt_define = if mrt && !blend {
			"#define SURFACE_MRT_GBUFFER 1\n"
		} else {
			""
		};
		self.logical.jit.lock().ok()?.admit_graphics_fragment(
			self,
			key,
			move || {
				format!(
					"{mrt_define}#define OA_SPECIALIZED_SURFACE_FLAGS {feat_flags}u\n{}",
					pipeline::render::SURFACE_JIT_SOURCE
				)
			},
			&desc,
		)
	}

	/// True while any graphics shader specialization is still compiling or
	/// waiting to be published on the next frame.
	pub(in crate::runtime) fn has_pending_graphics_jit(&self) -> bool {
		let census = self.fusion_census();
		self
			.logical
			.jit
			.lock()
			.ok()
			.is_some_and(|mut jit| jit.has_pending_graphics_jit(census))
	}

	/// True when a background graphics shader compile has finished and is
	/// ready to be promoted into a live pipeline on the next frame submit.
	pub(in crate::runtime) fn has_ready_graphics_jit(&self) -> bool {
		let census = self.fusion_census();
		self
			.logical
			.jit
			.lock()
			.ok()
			.is_some_and(|mut jit| jit.has_ready_graphics_jit(census))
	}

	/// Closed-loop autotuned OA DNA admission for halo-tiled `groupshared`
	/// fused SSAO/SSGI + H/V bilateral blur.
	pub(in crate::runtime) fn jit_admit_fused_ss_post(
		&self,
		flags: u32,
		ao_softness: f32,
		half_width: u32,
		half_height: u32,
		fx_layout: vk::DescriptorSetLayout,
		scene_layout: vk::DescriptorSetLayout,
	) -> Option<specialization::RenderComputeAdmission> {
		if !self.jit_graphics_enabled() {
			return None;
		}
		let spec = crate::runtime::dna::render_fusion::FusedSsSpec::from_params_with_f16(
			flags,
			ao_softness,
			self.physical.limits.max_compute_shared_memory_size,
			self.physical.features.shader_float16,
		)?;
		let signature = spec.route_signature(half_width, half_height);
		let key = spec.artifact_key();
		let workgroup = spec.workgroup_size();
		let layouts = [fx_layout, scene_layout];
		Some(self.logical.jit.lock().ok()?.admit_render_compute(
			self,
			signature,
			key,
			workgroup,
			&layouts,
			|| crate::runtime::dna::render_fusion::emit_fused_ss_blur_slang(&spec),
		))
	}

	/// Inspect closed-loop GPU timing observation summary for `signature`.
	#[allow(dead_code)]
	pub(in crate::runtime) fn jit_route_observation(
		&self,
		signature: u64,
	) -> Option<specialization::RouteObservationSummary> {
		self
			.logical
			.jit
			.lock()
			.ok()?
			.route_observation_summary(signature)
	}

	/// Create a `RouteTimings` query pool scoped to the graphics queue family's
	/// timestamp domain (used by closed-loop render-compute autotuning).
	pub(in crate::runtime) fn graphics_route_timings(
		self: &Arc<Self>,
		entries: Vec<(u64, crate::runtime::dna::tuning::ObservedRoute)>,
	) -> Result<Arc<RouteTimings>> {
		let family = self
			.physical
			.graphics_queue_family
			.ok_or_else(|| Error::missing_capability("no Vulkan graphics queue is enabled"))?;
		let valid_bits = self.physical.timestamp_valid_bits(family);
		RouteTimings::new(self, entries, self.logical.timestamp_period_ns, valid_bits)
	}

	/// Number of published specialized graphics pipelines cached on this device.
	#[allow(dead_code)]
	pub(in crate::runtime) fn jit_graphics_specialization_count(&self) -> usize {
		self
			.logical
			.jit
			.lock()
			.map(|jit| jit.graphics_pipeline_count())
			.unwrap_or(0)
	}

	/// Whether the opt-in `OA_JIT_FUSION` specialization route is enabled.
	pub(in crate::runtime) fn jit_fusion_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_JIT_FUSION")
	}

	/// Opt-in `OA_JIT_FUSION` admission: compile or restore the program's
	/// specialization and ensure a dispatchable pipeline exists. The artifact
	/// key is returned for the fused node on success; every failure mode —
	/// gate off, compiler or `spirv-val` absent, artifact or pipeline
	/// rejected — returns `None` so the canonical tape route executes.
	/// `tape_eligible` is `false` above the tape element bound; there the
	/// specialized route is the only fused route and no tape probe runs.
	pub(in crate::runtime) fn jit_admit(
		&self,
		program: &Program,
		tape_eligible: bool,
	) -> Option<Vec<u8>> {
		if !self.jit_fusion_enabled() {
			self
				.fusion_census()
				.jit(crate::runtime::dna::fusion::census::JitOutcome::Disabled);
			return None;
		}
		self
			.logical
			.jit
			.lock()
			.ok()?
			.admit(self, program, tape_eligible)
	}

	/// Whether the opt-in `OA_TILE_GEMM` tile-template route is enabled.
	pub(in crate::runtime) fn tile_gemm_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_GEMM")
	}

	/// Ungated tile-template admission: synchronously compile and publish
	/// the block program's pipeline, returning its artifact key for the
	/// jit override on success. Callers own the route's opt-in gate;
	/// every failure mode returns `None` so the canonical registry
	/// kernel executes.
	/// Route-observation signature for a tile block program — one problem
	/// class per (template, geometry, descriptor profile).
	pub(in crate::runtime) fn tile_signature(
		&self,
		program: &crate::runtime::dna::ir::tile::BlockProgram,
	) -> u64 {
		specialization::block_signature(program)
	}

	pub(in crate::runtime) fn jit_admit_tile(
		&self,
		program: &crate::runtime::dna::ir::tile::BlockProgram,
	) -> Option<Vec<u8>> {
		self.logical.jit.lock().ok()?.admit_block(self, program)
	}

	/// CC-12 candidate evidence for `tile_signature`: `(specialized
	/// median ns, contributing samples, admission attempts)` recorded
	/// under the signature — live observations first, restored
	/// `.vkcache` medians while a window is still empty.
	pub(in crate::runtime) fn tile_route_stats(&self, signature: u64) -> (Option<u64>, usize, u64) {
		self
			.logical
			.jit
			.lock()
			.map(|mut jit| jit.route_stats(self, signature))
			.unwrap_or((None, 0, 0))
	}

	/// Opt-in `OA_TILE_GEMM` admission: synchronously compile and publish
	/// the block program's pipeline, returning its artifact key for the
	/// jit override on success. Every failure mode returns `None` so the
	/// canonical registry kernel executes.
	pub(in crate::runtime) fn jit_admit_tile_gemm(
		&self,
		program: &crate::runtime::dna::ir::tile::BlockProgram,
	) -> Option<Vec<u8>> {
		if !self.tile_gemm_enabled() {
			return None;
		}
		self.jit_admit_tile(program)
	}

	/// Whether the opt-in `OA_TILE_SOFTMAX` tile-template route is enabled.
	pub(in crate::runtime) fn tile_softmax_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_SOFTMAX")
	}

	/// Whether the opt-in `OA_TILE_VIDEO` route is enabled.
	pub(in crate::runtime) fn tile_video_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_VIDEO")
	}

	/// Opt-in `OA_TILE_VIDEO` admission on the block pipeline table —
	/// the `to_matrix` typed plane-load programs.
	pub(in crate::runtime) fn jit_admit_tile_video(
		&self,
		program: &crate::runtime::dna::ir::tile::BlockProgram,
	) -> Option<Vec<u8>> {
		if !self.tile_video_enabled() {
			return None;
		}
		self.jit_admit_tile(program)
	}

	/// Whether the opt-in `OA_TILE_IMAGE` route is enabled.
	pub(in crate::runtime) fn tile_image_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_IMAGE")
	}

	/// Opt-in `OA_TILE_IMAGE` admission on the block pipeline table —
	/// the image gather programs.
	pub(in crate::runtime) fn jit_admit_tile_image(
		&self,
		program: &crate::runtime::dna::ir::tile::BlockProgram,
	) -> Option<Vec<u8>> {
		if !self.tile_image_enabled() {
			return None;
		}
		self.jit_admit_tile(program)
	}

	/// Whether the opt-in `OA_TILE_AUDIO` route is enabled.
	pub(in crate::runtime) fn tile_audio_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_AUDIO")
	}

	/// Opt-in `OA_TILE_AUDIO` admission on the block pipeline table —
	/// the audio `channel_normalize` programs.
	pub(in crate::runtime) fn jit_admit_tile_audio(
		&self,
		program: &crate::runtime::dna::ir::tile::BlockProgram,
	) -> Option<Vec<u8>> {
		if !self.tile_audio_enabled() {
			return None;
		}
		self.jit_admit_tile(program)
	}

	/// Opt-in `OA_TILE_SOFTMAX` admission on the same block pipeline
	/// table as `jit_admit_tile_gemm`.
	pub(in crate::runtime) fn jit_admit_tile_softmax(
		&self,
		program: &crate::runtime::dna::ir::tile::BlockProgram,
	) -> Option<Vec<u8>> {
		if !self.tile_softmax_enabled() {
			return None;
		}
		self.jit_admit_tile(program)
	}

	/// Whether the opt-in `OA_TILE_GEMV` route is enabled.
	pub(in crate::runtime) fn tile_gemv_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_GEMV")
	}

	/// Opt-in `OA_TILE_GEMV` admission on the block pipeline table.
	pub(in crate::runtime) fn jit_admit_tile_gemv(
		&self,
		program: &crate::runtime::dna::ir::tile::BlockProgram,
	) -> Option<Vec<u8>> {
		if !self.tile_gemv_enabled() {
			return None;
		}
		self.jit_admit_tile(program)
	}

	/// Whether the opt-in `OA_TILE_LOG_SOFTMAX` route is enabled.
	pub(in crate::runtime) fn tile_log_softmax_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_LOG_SOFTMAX")
	}

	/// Whether the opt-in `OA_TILE_RMS_NORM` route is enabled.
	pub(in crate::runtime) fn tile_rms_norm_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_RMS_NORM")
	}

	/// Whether the opt-in `OA_TILE_LAYER_NORM` route is enabled.
	pub(in crate::runtime) fn tile_layer_norm_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_LAYER_NORM")
	}

	/// Whether the opt-in `OA_TILE_SOFTMAX_BACKWARD` route is enabled.
	pub(in crate::runtime) fn tile_softmax_backward_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_SOFTMAX_BACKWARD")
	}

	/// Whether the opt-in `OA_TILE_LOG_SOFTMAX_BACKWARD` route is enabled.
	pub(in crate::runtime) fn tile_log_softmax_backward_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_LOG_SOFTMAX_BACKWARD")
	}

	/// Whether the opt-in `OA_TILE_LAYER_NORM_BACKWARD` route is enabled.
	pub(in crate::runtime) fn tile_layer_norm_backward_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_LAYER_NORM_BACKWARD")
	}

	/// Whether the opt-in `OA_TILE_RMS_NORM_BACKWARD` route is enabled.
	pub(in crate::runtime) fn tile_rms_norm_backward_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_RMS_NORM_BACKWARD")
	}

	/// Whether the opt-in `OA_TILE_LINEAR` route is enabled.
	pub(in crate::runtime) fn tile_linear_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_LINEAR")
	}

	/// Whether the opt-in `OA_TILE_LINEAR_ACT` route is enabled.
	pub(in crate::runtime) fn tile_linear_act_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_LINEAR_ACT")
	}

	/// Whether the opt-in `OA_TILE_SUM` route is enabled.
	pub(in crate::runtime) fn tile_sum_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_SUM")
	}

	/// Whether the opt-in `OA_TILE_SUM_AXIS` route is enabled.
	pub(in crate::runtime) fn tile_sum_axis_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_SUM_AXIS")
	}

	/// Whether the opt-in `OA_TILE_LINEAR_TRIPLE` route is enabled.
	pub(in crate::runtime) fn tile_linear_triple_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_LINEAR_TRIPLE")
	}

	pub(in crate::runtime) fn tile_linear_concat_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_LINEAR_CONCAT")
	}

	/// Whether the opt-in `OA_TILE_RESIDUAL_NORM` route is enabled.
	pub(in crate::runtime) fn tile_residual_norm_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_RESIDUAL_NORM")
	}

	/// Whether the opt-in `OA_TILE_QKV` route is enabled.
	pub(in crate::runtime) fn tile_qkv_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_QKV")
	}

	/// Whether the opt-in `OA_TILE_GATE_UP` route is enabled.
	pub(in crate::runtime) fn tile_gate_up_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_GATE_UP")
	}

	/// Whether the opt-in `OA_TILE_GROUPED_LINEAR_ACT` route is enabled.
	pub(in crate::runtime) fn tile_grouped_linear_act_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_GROUPED_LINEAR_ACT")
	}

	/// Whether the opt-in `OA_TILE_GROUPED_LINEAR` route is enabled.
	pub(in crate::runtime) fn tile_grouped_linear_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_GROUPED_LINEAR")
	}

	/// Whether the opt-in `OA_TILE_GROUPED_GEMM` route is enabled.
	pub(in crate::runtime) fn tile_grouped_gemm_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_GROUPED_GEMM")
	}

	/// Whether the opt-in `OA_TILE_GROUPED_BACKWARD` route is enabled.
	pub(in crate::runtime) fn tile_grouped_backward_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_GROUPED_BACKWARD")
	}

	/// Whether the opt-in `OA_TILE_MOE` route is enabled.
	pub(in crate::runtime) fn tile_moe_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_MOE")
	}

	/// Whether the opt-in `OA_TILE_CONV` route is enabled.
	pub(in crate::runtime) fn tile_conv_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_CONV")
	}

	/// Whether the opt-in `OA_TILE_POOL` route is enabled.
	pub(in crate::runtime) fn tile_pool_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_POOL")
	}

	/// Whether the opt-in `OA_TILE_CROSS_ENTROPY` route is enabled.
	pub(in crate::runtime) fn tile_cross_entropy_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_CROSS_ENTROPY")
	}

	/// Whether the opt-in `OA_TILE_EMBEDDING` route is enabled.
	pub(in crate::runtime) fn tile_embedding_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_EMBEDDING")
	}

	/// Whether the opt-in `OA_TILE_MAX` route is enabled.
	pub(in crate::runtime) fn tile_max_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_MAX")
	}

	/// Whether the opt-in `OA_TILE_MAX_WAVE` subgroup route is enabled.
	pub(in crate::runtime) fn tile_max_wave_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_MAX_WAVE")
	}

	/// Whether the opt-in `OA_TILE_ATTENTION` route is enabled.
	pub(in crate::runtime) fn tile_attention_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_ATTENTION")
	}

	/// Whether the opt-in `OA_TILE_LINEAR_BACKWARD` route is enabled.
	pub(in crate::runtime) fn tile_linear_backward_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_LINEAR_BACKWARD")
	}

	/// Whether the opt-in `OA_TILE_SUM_WAVE` subgroup route is enabled.
	/// The wave candidate changes sum's reduction order versus the
	/// shared tree, so callers qualify it against a tolerance oracle.
	pub(in crate::runtime) fn tile_sum_wave_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_SUM_WAVE")
	}

	/// Explicit reduction-order mode: `OA_TILE_REDUCE_ORDER=throughput`
	/// offers every subgroup-order candidate the device supports, and
	/// `deterministic` suppresses order-changing candidates even when
	/// their per-kernel flag is set. Unset keeps the per-kernel flags.
	pub(in crate::runtime) fn tile_reduce_order(&self) -> TileReduceOrder {
		match crate::EnvFlag::get_string("OA_TILE_REDUCE_ORDER", "").as_str() {
			"throughput" => TileReduceOrder::Throughput,
			"deterministic" => TileReduceOrder::Deterministic,
			_ => TileReduceOrder::Default,
		}
	}

	/// Whether an order-changing subgroup reduction candidate is offered
	/// under the order mode, the per-kernel flag, and the queried
	/// subgroup arithmetic support.
	pub(in crate::runtime) fn tile_reduce_wave_offered(&self, per_kernel_flag: bool) -> bool {
		let offered = match self.tile_reduce_order() {
			TileReduceOrder::Deterministic => false,
			TileReduceOrder::Throughput => true,
			TileReduceOrder::Default => per_kernel_flag,
		};
		offered
			&& (self.physical().limits.subgroup_supported_stages & vk::ShaderStageFlagBits::COMPUTE_BIT)
				== vk::ShaderStageFlagBits::COMPUTE_BIT
			&& (self.physical().limits.subgroup_supported_operations
				& vk::SubgroupFeatureFlagBits::ARITHMETIC_BIT)
				== vk::SubgroupFeatureFlagBits::ARITHMETIC_BIT
	}

	/// Whether the opt-in `OA_TILE_GEMM_BIAS` route for the
	/// `matmul_nt_bias*` epilogue donors is enabled.
	pub(in crate::runtime) fn tile_gemm_bias_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_GEMM_BIAS")
	}

	/// Whether the opt-in `OA_TILE_GEMM_SEARCH` geometry search is
	/// enabled: the seed tile stays the `OA_TILE_GEMM` candidate while
	/// the flag admits the bounded 32/64 row-column set as measured
	/// CC-12 candidates.
	pub(in crate::runtime) fn tile_gemm_search_enabled(&self) -> bool {
		crate::EnvFlag::is_set("OA_TILE_GEMM_SEARCH")
	}

	/// Record-time pipeline lookup for a key `jit_admit` prepared. Extension
	/// pipelines admitted through `admit_extension_pipeline` resolve first;
	/// the fusion jit table is consulted only on a miss.
	pub(in crate::runtime) fn jit_pipeline(
		&self,
		key: &[u8],
	) -> Option<std::sync::Arc<pipeline::ComputePipeline>> {
		if let Ok(extensions) = self.logical.extensions.lock()
			&& let Some(pipeline) = extensions.get(key)
		{
			return Some(pipeline.clone());
		}
		self.logical.jit.lock().ok()?.pipeline(self, key)
	}

	/// Admit a caller-owned SPIR-V stream as an extension-kernel pipeline under
	/// `key`. Identical keys reuse the cached pipeline; validation (SPIR-V
	/// structure, push range, workgroup limits) happens inside
	/// [`pipeline::ComputePipeline::from_words`].
	pub(crate) fn admit_extension_pipeline(
		&self,
		key: Vec<u8>,
		words: &[u32],
		workgroup_size: [u32; 3],
	) -> Result<Arc<pipeline::ComputePipeline>> {
		let mut extensions = self
			.logical
			.extensions
			.lock()
			.map_err(|_| Error::internal("extension pipeline table lock poisoned"))?;
		if let Some(pipeline) = extensions.get(&key) {
			return Ok(pipeline.clone());
		}
		let pipeline = pipeline::ComputePipeline::from_words(
			self.raw_arc(),
			self.descriptor_layout(),
			words,
			workgroup_size,
			self.physical().limits,
			self.pipeline_cache()?.raw(),
		)?;
		let pipeline = Arc::new(pipeline);
		extensions.insert(key, pipeline.clone());
		Ok(pipeline)
	}

	/// `.vkcache` section updates covering every admitted JIT artifact.
	pub(in crate::runtime) fn jit_section_updates(&self) -> Vec<vkcache::SectionUpdate> {
		let census = self.fusion_census();
		self
			.logical
			.jit
			.lock()
			.map(|mut fusion| fusion.section_updates(census))
			.unwrap_or_default()
	}

	/// Create a per-dispatch route-timing pool for one recorded graph.
	pub(in crate::runtime) fn route_timings(
		self: &Arc<Self>,
		entries: Vec<(u64, ObservedRoute)>,
	) -> Result<Arc<RouteTimings>> {
		RouteTimings::new(
			self,
			entries,
			self.logical.timestamp_period_ns,
			self.logical.compute_timestamp_valid_bits,
		)
	}

	/// Queue a recorded route-timing pool for lazy observation readback.
	pub(in crate::runtime) fn jit_observe_timings(&self, timings: Arc<RouteTimings>) {
		if let Ok(mut fusion) = self.logical.jit.lock() {
			fusion.observe(timings);
		}
	}

	pub(in crate::runtime) fn instance(&self) -> &Instance {
		&self.instance
	}

	pub(in crate::runtime) fn graphics_queue_handle(&self) -> Result<vk::Queue> {
		self
			.logical
			.graphics_queue
			.as_ref()
			.copied()
			.ok_or_else(|| Error::missing_capability("no Vulkan graphics queue is enabled"))
	}

	#[cfg(feature = "video")]
	pub(in crate::runtime) fn create_video_decode_session(
		self: &Arc<Self>,
		profile: crate::video::VideoDecodeProfile,
		coded_extent: crate::video::VideoExtent,
		max_dpb_slots: u32,
		max_active_references: u32,
	) -> Result<video::DecodeSession> {
		video::create_decode_session(
			self,
			profile,
			coded_extent,
			max_dpb_slots,
			max_active_references,
		)
	}

	#[cfg(feature = "video")]
	pub(in crate::runtime) fn create_video_encode_session(
		self: &Arc<Self>,
		settings: &crate::video::VideoEncodeConfig,
		plan: crate::video::VideoEncodePlan,
	) -> Result<video::EncodeSession> {
		video::create_encode_session(self, settings, plan)
	}

	pub(in crate::runtime) fn allocator(&self) -> &vk::mem::SynchronizedAllocator<'static> {
		&self.logical.allocator
	}

	pub(in crate::runtime) fn bind_storage_buffer(
		&self,
		buffer: vk::Buffer,
		size: vk::DeviceSize,
	) -> Result<u32> {
		self
			.logical
			.descriptors
			.bind_storage_buffer(&self.logical.handle, buffer, size)
	}

	pub(in crate::runtime) fn release_storage_buffer(&self, index: u32) {
		self.logical.descriptors.release_storage_buffer(index);
	}

	/// Return the total descriptor writes issued against the device heap.
	///
	/// Writes amortize at buffer/image binding, not per dispatch — the
	/// per-plan census compares a capture's before/after snapshots.
	pub(in crate::runtime) fn descriptor_write_count(&self) -> u64 {
		self.logical.descriptors.write_count()
	}

	/// Return the shared descriptor set for command recording.
	pub(in crate::runtime) fn descriptor_set(&self) -> vk::DescriptorSet {
		self.logical.descriptors.set()
	}

	/// Return the shared bindless descriptor set layout for pipeline creation.
	pub(in crate::runtime) fn descriptor_layout(&self) -> vk::DescriptorSetLayout {
		self.logical.descriptors.layout()
	}

	pub(in crate::runtime) fn bounded_descriptor_layout(
		&self,
		count: u32,
	) -> Option<vk::DescriptorSetLayout> {
		self.logical.descriptors.bounded_layout(count)
	}

	/// Allocate one STORAGE_IMAGE descriptor slot (binding=1) and write `view`.
	pub(in crate::runtime) fn bind_storage_image(&self, view: vk::ImageView) -> Result<u32> {
		self
			.logical
			.descriptors
			.bind_storage_image(&self.logical.handle, view)
	}

	pub(in crate::runtime) fn release_storage_image(&self, index: u32) {
		self.logical.descriptors.release_storage_image(index);
	}

	pub(super) fn take_recycled_storage_buffer(&self, size: usize) -> Option<RecycledBuffer> {
		let mut pool = match self.logical.storage_pool.lock() {
			Ok(pool) => pool,
			Err(poisoned) => poisoned.into_inner(),
		};
		let index = pool.free.iter().rposition(|buffer| buffer.size == size)?;
		let buffer = pool.free.swap_remove(index);
		pool.bytes = pool.bytes.saturating_sub(buffer.size);
		Some(buffer)
	}

	pub(super) fn recycle_storage_buffer(&self, buffer: RecycledBuffer) -> Option<RecycledBuffer> {
		let mut pool = match self.logical.storage_pool.lock() {
			Ok(pool) => pool,
			Err(poisoned) => poisoned.into_inner(),
		};
		let Some(bytes) = pool.bytes.checked_add(buffer.size) else {
			return Some(buffer);
		};
		if pool.free.len() >= MAX_RECYCLED_STORAGE_BUFFERS || bytes > MAX_RECYCLED_STORAGE_BYTES {
			return Some(buffer);
		}
		pool.bytes = bytes;
		pool.free.push(buffer);
		None
	}

	pub(in crate::runtime) fn discard_one_recycled_storage_buffer(&self) -> bool {
		let buffer = {
			let mut pool = match self.logical.storage_pool.lock() {
				Ok(pool) => pool,
				Err(poisoned) => poisoned.into_inner(),
			};
			let Some(buffer) = pool.free.pop() else {
				return false;
			};
			pool.bytes = pool.bytes.saturating_sub(buffer.size);
			buffer
		};
		self.destroy_recycled_storage_buffer(buffer);
		true
	}

	fn destroy_recycled_storage_buffer(&self, mut buffer: RecycledBuffer) {
		self.release_storage_buffer(buffer.descriptor_index);
		// SAFETY: the pool exclusively owns this completed buffer/allocation pair,
		// and this device owns the allocator that created it.
		unsafe {
			let _ = self
				.allocator()
				.destroy_buffer(buffer.handle, &mut buffer.allocation);
		}
	}

	pub(in crate::runtime) fn same_as(&self, other: &Self) -> bool {
		std::ptr::eq(self, other)
	}

	#[cfg(feature = "crypto")]
	pub(in crate::runtime) fn prepare_mlkem_keygen<'a>(
		self: &'a Arc<Self>,
		seed: secret_buffer::SecretBinding<'a>,
		private: secret_buffer::SecretBinding<'a>,
		public: &Buffer,
		k: u32,
	) -> Result<pqc::PreparedSecretKeygen<'a>> {
		let operands = pqc::SecretKeygenOperands::mlkem(self, seed, private, public, k)?;
		self.prepare_secret_keygen(operands)
	}

	#[cfg(feature = "crypto")]
	pub(in crate::runtime) fn prepare_mldsa_keygen<'a>(
		self: &'a Arc<Self>,
		seed: secret_buffer::SecretBinding<'a>,
		private: secret_buffer::SecretBinding<'a>,
		public: &Buffer,
		parameter: u32,
	) -> Result<pqc::PreparedSecretKeygen<'a>> {
		let operands = pqc::SecretKeygenOperands::mldsa(self, seed, private, public, parameter)?;
		self.prepare_secret_keygen(operands)
	}

	#[cfg(feature = "crypto")]
	fn prepare_secret_keygen<'a>(
		self: &'a Arc<Self>,
		operands: pqc::SecretKeygenOperands<'a>,
	) -> Result<pqc::PreparedSecretKeygen<'a>> {
		let kernel = operands.kernel();
		self.require_kernel(kernel)?;
		let pipeline = self
			.logical
			.pipelines
			.get(kernel.index())
			.and_then(Option::as_ref)
			.and_then(OnceLock::get)
			.ok_or_else(|| Error::missing_capability("PQC keygen pipeline unavailable"))?;
		operands.prepare(pipeline)
	}

	#[cfg(feature = "crypto")]
	pub(super) fn prepare_secret_consumer<'a>(
		self: &'a Arc<Self>,
		operands: pqc::SecretConsumerOperands<'a>,
	) -> Result<pqc::PreparedSecretConsumer<'a>> {
		if !operands.belongs_to(self) {
			return Err(Error::invalid_argument(
				"PQC operands require their originating Device",
			));
		}
		let kernel = operands.kernel();
		self.require_kernel(kernel)?;
		let pipeline = self
			.logical
			.pipelines
			.get(kernel.index())
			.and_then(Option::as_ref)
			.and_then(OnceLock::get)
			.ok_or_else(|| Error::missing_capability("PQC consumer pipeline unavailable"))?;
		operands.prepare(pipeline)
	}

	pub(in crate::runtime) fn require_kernel(&self, kernel: KernelId) -> Result<()> {
		let pipeline = self.logical.pipelines.get(kernel.index()).ok_or_else(|| {
			Error::internal(format!(
				"{} has no generated pipeline-table slot",
				kernel.report_name()
			))
		})?;
		if let Some(slot) = pipeline {
			if slot.get().is_none() {
				// Serialize fallible first-use creation without publishing partial state.
				// The OnceLock keeps immutable pipeline borrows valid through recording;
				// Device remains the sole retained owner and destruction boundary.
				let mut creation = self
					.logical
					.pipeline_creation
					.lock()
					.map_err(|_| Error::failed_precondition("Vulkan pipeline creation lock is poisoned"))?;
				if slot.get().is_none() {
					let artifact = kernel.artifact();
					let layout = if self.physical.profile == ExecutionProfile::Compatibility {
						self
							.logical
							.descriptors
							.bounded_layout(kernel.bounded_buffer_count())
							.ok_or_else(|| {
								Error::missing_capability("bounded pipeline descriptor layout is unavailable")
							})?
					} else {
						self.logical.descriptors.layout()
					};
					let cache = creation
						.cache
						.as_ref()
						.map_or(vk::PipelineCache::NULL, pipeline::PipelineCache::raw);
					let created = match ComputePipeline::new(
						std::sync::Arc::clone(&self.logical.handle),
						layout,
						artifact,
						self.physical.limits,
						cache,
					) {
						Ok(pipeline) => pipeline,
						Err(first_error) => {
							if creation.cache.is_none() {
								return Err(first_error);
							}
							// A corrupt or incompatible persisted blob must not make
							// the shader unloadable; drop the cache and its persisted
							// driver section only, then retry creation uncached.
							let scope = vkcache::VkCacheScope::new(&self.physical);
							let scope_path = scope.path();
							crate::log_warn!(
								crate::LogComponent::COMPUTE,
								"pipeline cache: creation failed for {}; dropping {}",
								kernel.report_name(),
								scope_path.display()
							);
							creation.cache = None;
							let _ = vkcache::update(
								&scope_path,
								&scope,
								&[vkcache::SectionUpdate::remove(
									vkcache::SECTION_DRIVER_PIPELINE_CACHE,
								)],
							);
							ComputePipeline::new(
								std::sync::Arc::clone(&self.logical.handle),
								layout,
								artifact,
								self.physical.limits,
								vk::PipelineCache::NULL,
							)?
						}
					};
					if let Err(mut duplicate) = slot.set(created) {
						// A second publication would violate the serialized owning boundary.
						// Destroy only our unpublished pipeline, preserving the retained one.
						duplicate.destroy(&self.logical.handle);
						return Err(Error::internal(
							"Vulkan pipeline was published outside its creation lock",
						));
					}
				}
			}
			return Ok(());
		}
		if self.physical.profile == ExecutionProfile::Compatibility {
			return Err(Error::missing_capability(format!(
				"{} has no device-admitted bounded SPIR-V 1.5 pipeline on the Compatibility profile",
				kernel.report_name()
			)));
		}
		let requirements = kernel.artifact().requirements()?;
		let missing = self.configuration.missing_shader_requirements(
			self.physical.limits.subgroup_supported_stages,
			self.physical.limits.subgroup_supported_operations,
			requirements,
		);
		if missing.is_empty() {
			return Err(Error::missing_capability(format!(
				"{} has no qualified Vulkan pipeline",
				kernel.report_name()
			)));
		}
		Err(Error::missing_capability(format!(
			"{} requires Vulkan capabilities not enabled on this device: {}",
			kernel.report_name(),
			missing.join(", ")
		)))
	}

	/// Compile every admitted-but-unbuilt kernel pipeline, spreading work
	/// across `OA_SHADER_LOAD_THREADS` workers.
	///
	/// Vulkan requires external synchronization for one pipeline cache, so
	/// each worker receives its own cache seeded with the primary cache's
	/// snapshot; worker caches merge back into the primary cache only after
	/// all workers join. A single worker (or a warm persisted cache) reuses
	/// the serialized `require_kernel` path.
	///
	/// # Errors
	/// Returns the last pipeline-creation failure after all jobs finish; one
	/// failing shader does not stop the remaining pipelines from compiling.
	pub(in crate::runtime) fn preload_pipelines(&self) -> Result<()> {
		let mut jobs = Vec::new();
		for kernel in KernelId::ALL {
			let Some(Some(slot)) = self.logical.pipelines.get(kernel.index()) else {
				continue;
			};
			if slot.get().is_some() {
				continue;
			}
			let artifact = kernel.artifact();
			let layout = if self.physical.profile == ExecutionProfile::Compatibility {
				self
					.logical
					.descriptors
					.bounded_layout(kernel.bounded_buffer_count())
					.ok_or_else(|| {
						Error::missing_capability("bounded pipeline descriptor layout is unavailable")
					})?
			} else {
				self.logical.descriptors.layout()
			};
			jobs.push((kernel, artifact, layout));
		}
		if jobs.is_empty() {
			return Ok(());
		}

		// Snapshot the primary cache once before workers start; the immutable
		// seed gives every worker the warm data without sharing one cache.
		// "warm" is the persisted-seed size, not the queried blob size — even a
		// cold cache serializes a non-empty driver header.
		let (initial, warm) = {
			let creation = self
				.logical
				.pipeline_creation
				.lock()
				.map_err(|_| Error::failed_precondition("Vulkan pipeline creation lock is poisoned"))?;
			let initial = creation
				.cache
				.as_ref()
				.and_then(|cache| cache.data().ok())
				.unwrap_or_default();
			let warm = creation
				.cache
				.as_ref()
				.is_some_and(|cache| cache.initial_data_bytes() != 0);
			(initial, warm)
		};
		let configured = crate::EnvFlag::get_int("OA_SHADER_LOAD_THREADS", 0);
		let hardware = std::thread::available_parallelism().map_or(1, |count| count.get());
		let workers = if configured > 0 {
			usize::try_from(configured).unwrap_or(64).min(64)
		} else if warm {
			1
		} else {
			(hardware / 2).clamp(1, 8)
		}
		.clamp(1, jobs.len());

		crate::log_info!(
			crate::LogComponent::COMPUTE,
			"Loading {} shader pipeline{} on demand ({} thread{}, {} cache)",
			jobs.len(),
			if jobs.len() == 1 { "" } else { "s" },
			workers,
			if workers == 1 { "" } else { "s" },
			if warm { "warm" } else { "cold" }
		);
		let load_begin = std::time::Instant::now();

		let mut failures: Vec<(KernelId, Error)> = Vec::new();
		if workers == 1 {
			for (kernel, _, _) in &jobs {
				if let Err(error) = self.require_kernel(*kernel) {
					failures.push((*kernel, error));
				}
			}
		} else {
			let device = Arc::clone(&self.logical.handle);
			let worker_caches = (0..workers)
				.map(|_| pipeline::PipelineCache::new(Arc::clone(&device), &initial).ok())
				.collect::<Vec<_>>();
			let next = std::sync::atomic::AtomicUsize::new(0);
			let worker_failures = Mutex::new(Vec::<(KernelId, Error)>::new());
			let pipelines = &self.logical.pipelines;
			let limits = self.physical.limits;
			let scheduler = crate::runtime::scheduler::TaskScheduler::shared();
			scheduler.parallel_for(
				crate::runtime::scheduler::TaskClass::Background,
				worker_caches.len(),
				1,
				|worker_idx| {
					let cache = worker_caches[worker_idx]
						.as_ref()
						.map_or(vk::PipelineCache::NULL, pipeline::PipelineCache::raw);
					loop {
						let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
						let Some((kernel, artifact, layout)) = jobs.get(index) else {
							break;
						};
						let Some(Some(slot)) = pipelines.get(kernel.index()) else {
							continue;
						};
						if slot.get().is_some() {
							continue;
						}
						// A corrupt or incompatible worker cache must not make
						// the shader unloadable; retry this pipeline uncached
						// without mutating the shared primary cache.
						let created =
							ComputePipeline::new(Arc::clone(&device), *layout, artifact, limits, cache).or_else(
								|_| {
									ComputePipeline::new(
										Arc::clone(&device),
										*layout,
										artifact,
										limits,
										vk::PipelineCache::NULL,
									)
								},
							);
						match created {
							Ok(pipeline) => {
								if let Err(mut duplicate) = slot.set(pipeline) {
									duplicate.destroy(&device);
								}
							}
							Err(error) => {
								let _ = worker_failures
									.lock()
									.map(|mut failures| failures.push((*kernel, error)));
							}
						}
					}
				},
			);
			// Merge only after every worker has joined; sources and destination
			// are then externally synchronized for vkMergePipelineCaches.
			let creation = self
				.logical
				.pipeline_creation
				.lock()
				.map_err(|_| Error::failed_precondition("Vulkan pipeline creation lock is poisoned"))?;
			if let Some(cache) = creation.cache.as_ref() {
				let sources = worker_caches
					.iter()
					.flatten()
					.map(pipeline::PipelineCache::raw)
					.collect::<Vec<_>>();
				if let Err(error) = cache.merge(&sources) {
					crate::log_warn!(
						crate::LogComponent::COMPUTE,
						"pipeline cache: worker merge failed: {error}"
					);
				}
			}
			failures.append(&mut worker_failures.into_inner().unwrap_or_default());
		}
		let load_ms = load_begin.elapsed().as_secs_f64() * 1000.0;
		for (kernel, error) in &failures {
			crate::log_warn!(
				crate::LogComponent::COMPUTE,
				"Failed to load shader '{}' on demand: {}",
				kernel.report_name(),
				error
			);
		}
		crate::log_info!(
			crate::LogComponent::COMPUTE,
			"Loaded {}/{} shader pipeline{} on demand (failed={}, threads={}, {:.2} ms)",
			jobs.len() - failures.len(),
			jobs.len(),
			if jobs.len() == 1 { "" } else { "s" },
			failures.len(),
			workers,
			load_ms
		);
		match failures.pop() {
			Some((_, error)) => Err(error),
			None => Ok(()),
		}
	}

	pub(in crate::runtime) fn raw(&self) -> &vk::Device {
		&self.logical().handle
	}

	/// Retained shared ownership of the native device. Consumers that keep
	/// `vk::Device` references across Runtime borrows clone this Arc; teardown
	/// order remains owned by DeviceLogical's ManuallyDrop.
	pub(in crate::runtime) fn raw_arc(&self) -> Arc<vk::Device> {
		(*self.logical().handle).clone()
	}

	pub(in crate::runtime) fn sync_commands(&self) -> &SyncCommands {
		&self.logical.sync_commands
	}

	/// Copy the dynamic-rendering dispatch table for cross-module recording.
	pub(in crate::runtime) fn rendering_commands(&self) -> RenderingCommands {
		self.logical.rendering_commands.clone()
	}

	/// # Safety
	/// `command` must be recording on this device and the dependency must name
	/// valid retained resources with legal synchronization scopes.
	pub(in crate::runtime) unsafe fn pipeline_barrier(
		&self,
		command: vk::CommandBuffer,
		dependency: &vk::DependencyInfo<'_>,
	) -> Result<()> {
		unsafe {
			self
				.logical
				.sync_commands
				.pipeline_barrier(&self.logical.handle, command, dependency)
				.map_err(Error::from)
		}
	}

	/// Queue submission through the enabled synchronization spelling —
	/// `vkQueueSubmit2` on Core, `vkQueueSubmit2KHR` where the Compatibility
	/// profile only exposes the KHR entry point.
	///
	/// # Safety
	/// The queue, command buffers, semaphores and fence must be valid for this
	/// device and obey the Vulkan submission synchronization rules.
	pub(in crate::runtime) unsafe fn queue_submit2(
		&self,
		queue: vk::Queue,
		submits: &[vk::SubmitInfo2<'_>],
		fence: vk::Fence,
	) -> Result<()> {
		unsafe {
			self
				.logical
				.sync_commands
				.submit(&self.logical.handle, queue, submits, fence)
				.map_err(Error::from)
		}
	}

	/// Timestamp write through the enabled synchronization spelling —
	/// `vkCmdWriteTimestamp2` on Core, `vkCmdWriteTimestamp2KHR` on
	/// Compatibility.
	///
	/// # Safety
	/// The query pool and index must be valid and the command buffer recording.
	pub(in crate::runtime) unsafe fn write_timestamp(
		&self,
		command: vk::CommandBuffer,
		stage: vk::PipelineStageFlags2,
		pool: vk::QueryPool,
		query: u32,
	) -> Result<()> {
		unsafe {
			self
				.logical
				.sync_commands
				.write_timestamp(&self.logical.handle, command, stage, pool, query)
				.map_err(Error::from)
		}
	}

	pub(in crate::runtime) fn record_empty(&self) -> Result<RecordedCommandBuffer> {
		let mut command_pool = match self.logical.command_pool.lock() {
			Ok(command_pool) => command_pool,
			Err(poisoned) => poisoned.into_inner(),
		};
		command_pool.record_empty(&self.logical.handle)
	}

	pub(in crate::runtime) fn record_present_clear(
		&self,
		image: vk::Image,
		color: [f32; 4],
	) -> Result<RecordedCommandBuffer> {
		let family = self
			.physical
			.graphics_queue_family
			.ok_or_else(|| Error::missing_capability("no Vulkan graphics queue is enabled"))?;
		let mut slot = self
			.logical
			.graphics_command_pool
			.lock()
			.unwrap_or_else(|poisoned| poisoned.into_inner());
		if slot.is_none() {
			*slot = Some(CommandPool::new(
				&self.logical.handle,
				family,
				CommandPoolKind::Graphics,
			)?);
		}
		slot
			.as_mut()
			.expect("graphics command pool initialized")
			.record_custom(&self.logical.handle, |command| {
				let range = vk::ImageSubresourceRange::new()
					.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
					.set_level_count(1)
					.set_layer_count(1);
				let barrier = vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::NONE)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::CLEAR_BIT)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
					.set_image(image)
					.set_subresource_range(range);
				let barriers = [barrier];
				let dependency = vk::DependencyInfo::new().set_image_memory_barriers(&barriers);
				unsafe { self.pipeline_barrier(command, &(dependency).map_err(Error::from)?) }?;
				let clear = vk::ClearColorValue { float32: color };
				unsafe {
					self.cmd_clear_color_image(
						command,
						image,
						vk::ImageLayout::TRANSFER_DST_OPTIMAL,
						&clear,
						&[range],
					)
				}?;
				let barrier = vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::CLEAR_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::NONE)
					.set_old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
					.set_new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
					.set_image(image)
					.set_subresource_range(range);
				let barriers = [barrier];
				let dependency = vk::DependencyInfo::new().set_image_memory_barriers(&barriers);
				unsafe { self.pipeline_barrier(command, &(dependency).map_err(Error::from)?) }?;
				Ok(())
			})
	}

	pub(in crate::runtime) fn record_present_blit(
		&self,
		source: vk::Image,
		source_extent: [u32; 2],
		target: vk::Image,
		target_extent: [u32; 2],
	) -> Result<RecordedCommandBuffer> {
		let family = self
			.physical
			.graphics_queue_family
			.ok_or_else(|| Error::missing_capability("no Vulkan graphics queue is enabled"))?;
		let mut slot = self
			.logical
			.graphics_command_pool
			.lock()
			.unwrap_or_else(|poisoned| poisoned.into_inner());
		if slot.is_none() {
			*slot = Some(CommandPool::new(
				&self.logical.handle,
				family,
				CommandPoolKind::Graphics,
			)?);
		}
		slot
			.as_mut()
			.expect("graphics command pool initialized")
			.record_custom(&self.logical.handle, |command| {
				let range = vk::ImageSubresourceRange::new()
					.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
					.set_level_count(1)
					.set_layer_count(1);
				let barriers = [
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::BLIT_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
						.set_old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
						.set_new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
						.set_image(source)
						.set_subresource_range(range),
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::NONE)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::BLIT_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
						.set_old_layout(vk::ImageLayout::UNDEFINED)
						.set_new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
						.set_image(target)
						.set_subresource_range(range),
				];
				unsafe {
					self
						.logical
						.sync_commands
						.pipeline_barrier(
							&self.logical.handle,
							command,
							&(vk::DependencyInfo::new().set_image_memory_barriers(&barriers))
								.map_err(Error::from)?,
						)
						.map_err(Error::from)?
				};
				let region = vk::ImageBlit::new()
					.set_src_subresource(
						vk::ImageSubresourceLayers::new()
							.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
							.set_layer_count(1),
					)
					.set_src_offsets([
						vk::Offset3D::new(),
						vk::Offset3D {
							x: source_extent[0] as i32,
							y: source_extent[1] as i32,
							z: 1,
						},
					])
					.set_dst_subresource(
						vk::ImageSubresourceLayers::new()
							.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
							.set_layer_count(1),
					)
					.set_dst_offsets([
						vk::Offset3D::new(),
						vk::Offset3D {
							x: target_extent[0] as i32,
							y: target_extent[1] as i32,
							z: 1,
						},
					]);
				unsafe {
					self.cmd_blit_image(
						command,
						source,
						vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
						target,
						vk::ImageLayout::TRANSFER_DST_OPTIMAL,
						&[region],
						vk::Filter::LINEAR,
					)
				}?;
				let barriers = [
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::BLIT_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
						.set_old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
						.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
						.set_image(source)
						.set_subresource_range(range),
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::BLIT_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::NONE)
						.set_old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
						.set_new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
						.set_image(target)
						.set_subresource_range(range),
				];
				unsafe {
					self
						.logical
						.sync_commands
						.pipeline_barrier(
							&self.logical.handle,
							command,
							&(vk::DependencyInfo::new().set_image_memory_barriers(&barriers))
								.map_err(Error::from)?,
						)
						.map_err(Error::from)?
				};
				Ok(())
			})
	}

	pub(in crate::runtime) fn submit_present(
		&self,
		command: &RecordedCommandBuffer,
		wait: vk::Semaphore,
		signal: vk::Semaphore,
		fence: vk::Fence,
	) -> Result<()> {
		let queue = *self
			.logical
			.graphics_queue
			.as_ref()
			.ok_or_else(|| Error::missing_capability("no Vulkan graphics queue is enabled"))?;
		let waits = [vk::SemaphoreSubmitInfo::new()
			.set_semaphore(wait)
			.set_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)];
		let commands = [vk::CommandBufferSubmitInfo::new().set_command_buffer(command.raw())];
		let signals = [vk::SemaphoreSubmitInfo::new()
			.set_semaphore(signal)
			.set_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)];
		let submits = [vk::SubmitInfo2::new()
			.set_wait_semaphore_infos(&waits)
			.map_err(Error::from)?
			.set_command_buffer_infos(&commands)
			.map_err(Error::from)?
			.set_signal_semaphore_infos(&signals)
			.map_err(Error::from)?];
		unsafe {
			self
				.logical
				.sync_commands
				.submit(&self.logical.handle, queue, &submits, fence)
				.map_err(|source| Error::backend_failure("Vulkan", "presentation queue submission", source))
		}
	}

	/// Record one graphics frame: barrier → begin rendering → draw → end rendering
	/// → image-to-buffer copy → barrier back to SHADER_READ_ONLY.
	///
	/// `push_data` is the raw bytes of the push constant block. `push_stages`
	/// selects which shader stages the push constants are visible to.
	#[allow(clippy::too_many_arguments)]
	pub(in crate::runtime) fn record_mesh_frame(
		&self,
		target: &mut RenderTarget,
		vertex_buffer: vk::Buffer,
		index_buffer: vk::Buffer,
		index_count: u32,
		clear_color: [f32; 4],
		push_data: &[u8],
		push_stages: vk::ShaderStageFlags,
		pipeline: vk::Pipeline,
		pipeline_layout: vk::PipelineLayout,
		descriptor_sets: &[vk::DescriptorSet],
	) -> Result<RecordedCommandBuffer> {
		self.record_draw_frame(
			target,
			FrameDraw::Indexed {
				vertex_buffer,
				index_buffer,
				index_count,
			},
			clear_color,
			push_data,
			push_stages,
			pipeline,
			pipeline_layout,
			descriptor_sets,
		)
	}

	/// Record one vertexless graphics frame — the vertex shader derives
	/// geometry from SV_VertexID, so no vertex or index buffers are bound.
	#[allow(clippy::too_many_arguments)]
	pub(in crate::runtime) fn record_vertexless_frame(
		&self,
		target: &mut RenderTarget,
		vertex_count: u32,
		clear_color: [f32; 4],
		push_data: &[u8],
		push_stages: vk::ShaderStageFlags,
		pipeline: vk::Pipeline,
		pipeline_layout: vk::PipelineLayout,
		descriptor_sets: &[vk::DescriptorSet],
	) -> Result<RecordedCommandBuffer> {
		self.record_draw_frame(
			target,
			FrameDraw::Vertexless { vertex_count },
			clear_color,
			push_data,
			push_stages,
			pipeline,
			pipeline_layout,
			descriptor_sets,
		)
	}

	#[allow(clippy::too_many_arguments)]
	fn record_draw_frame(
		&self,
		target: &mut RenderTarget,
		draw: FrameDraw,
		clear_color: [f32; 4],
		push_data: &[u8],
		push_stages: vk::ShaderStageFlags,
		pipeline: vk::Pipeline,
		pipeline_layout: vk::PipelineLayout,
		descriptor_sets: &[vk::DescriptorSet],
	) -> Result<RecordedCommandBuffer> {
		let family = self
			.physical
			.graphics_queue_family
			.ok_or_else(|| Error::missing_capability("no Vulkan graphics queue is enabled"))?;
		let mut slot = self
			.logical
			.graphics_command_pool
			.lock()
			.unwrap_or_else(|p| p.into_inner());
		if slot.is_none() {
			*slot = Some(CommandPool::new(
				&self.logical.handle,
				family,
				CommandPoolKind::Graphics,
			)?);
		}
		let color_image = target.color_image;
		let depth_image = target.depth_image;
		let color_view = target.color_view;
		let depth_view = target.depth_view;
		let readback_buf = target.readback_buffer();
		let width = target.width;
		let height = target.height;
		let old_color_layout = target.color_layout;
		let color_range = vk::ImageSubresourceRange::new()
			.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
			.set_level_count(1)
			.set_layer_count(1);
		let depth_range = vk::ImageSubresourceRange::new()
			.set_aspect_mask(vk::ImageAspectFlagBits::DEPTH_BIT)
			.set_level_count(1)
			.set_layer_count(1);
		let result = slot
			.as_mut()
			.expect("graphics command pool initialized")
			.record_custom(&self.logical.handle, |cmd| {
				// 1. barrier: transition color attachment and depth to write layouts.
				let to_attachment = [
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(
							if old_color_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
								vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT
							} else {
								vk::PipelineStageFlags2::empty()
							},
						)
						.set_src_access_mask(
							if old_color_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
								vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
							} else {
								vk::AccessFlags2::empty()
							},
						)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
						.set_old_layout(old_color_layout)
						.set_new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
						.set_image(color_image)
						.set_subresource_range(color_range),
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlags2::empty())
						.set_dst_stage_mask(
							vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
								| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT,
						)
						.set_dst_access_mask(
							vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
								| vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
						)
						.set_old_layout(vk::ImageLayout::UNDEFINED)
						.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
						.set_image(depth_image)
						.set_subresource_range(depth_range),
				];
				unsafe {
					self
						.logical
						.sync_commands
						.pipeline_barrier(
							&self.logical.handle,
							cmd,
							&(vk::DependencyInfo::new()
								.set_image_memory_barriers(&to_attachment)
								.map_err(Error::from)?),
						)
						.map_err(Error::from)?
				};
				// 2. begin dynamic rendering
				let clear_cv = vk::ClearColorValue {
					float32: clear_color,
				};
				let clear_dv = vk::ClearDepthStencilValue {
					depth: 1.0,
					stencil: 0,
				};
				let color_att = vk::RenderingAttachmentInfo::new()
					.set_image_view(color_view)
					.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_load_op(vk::AttachmentLoadOp::CLEAR)
					.set_store_op(vk::AttachmentStoreOp::STORE)
					.set_clear_value(vk::ClearValue { color: clear_cv });
				let depth_att = vk::RenderingAttachmentInfo::new()
					.set_image_view(depth_view)
					.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
					.set_load_op(vk::AttachmentLoadOp::CLEAR)
					.set_store_op(vk::AttachmentStoreOp::DONT_CARE)
					.set_clear_value(vk::ClearValue {
						depth_stencil: clear_dv,
					});
				let rendering_info = vk::RenderingInfo::new()
					.set_render_area(vk::Rect2D {
						offset: vk::Offset2D::new(),
						extent: vk::Extent2D { width, height },
					})
					.set_layer_count(1)
					.set_color_attachments(std::slice::from_ref(&color_att))
					.map_err(Error::from)?
					.set_depth_attachment(&depth_att);
				unsafe {
					self
						.logical
						.rendering_commands
						.begin(&self.logical.handle, cmd, &rendering_info)
				}?;
				// 3. set dynamic viewport and scissor
				let viewport = vk::Viewport {
					x: 0.0,
					y: 0.0,
					width: width as f32,
					height: height as f32,
					min_depth: 0.0,
					max_depth: 1.0,
				};
				let scissor = vk::Rect2D {
					offset: vk::Offset2D::new(),
					extent: vk::Extent2D { width, height },
				};
				unsafe {
					self.cmd_set_viewport(cmd, 0, &[viewport])?;
					self.cmd_set_scissor(cmd, 0, &[scissor])?;
				};
				// 4. bind pipeline and push constants
				unsafe {
					self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline)?;
					self.cmd_push_constants(cmd, pipeline_layout, push_stages, 0, push_data)?;
					if !descriptor_sets.is_empty() {
						self.cmd_bind_descriptor_sets(
							cmd,
							vk::PipelineBindPoint::GRAPHICS,
							pipeline_layout,
							0,
							descriptor_sets,
							&[],
						)?;
					}
				};
				// 5. bind vertex/index buffers (indexed) and draw
				unsafe {
					match draw {
						FrameDraw::Indexed {
							vertex_buffer,
							index_buffer,
							index_count,
						} => {
							self.cmd_bind_vertex_buffers(cmd, 0, &[vertex_buffer], &[0])?;
							self.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32)?;
							self.cmd_draw_indexed(cmd, index_count, 1, 0, 0, 0)?;
						}
						FrameDraw::Vertexless { vertex_count } => {
							self.cmd_draw(cmd, vertex_count, 1, 0, 0)?;
						}
					}
				};
				// 6. end rendering
				unsafe {
					self
						.logical
						.rendering_commands
						.end(&self.logical.handle, cmd)
				}?;
				// 7. barrier: color attachment → TRANSFER_SRC for readback
				let to_transfer = vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
					.set_old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
					.set_image(color_image)
					.set_subresource_range(color_range);
				unsafe {
					self
						.logical
						.sync_commands
						.pipeline_barrier(
							&self.logical.handle,
							cmd,
							&(vk::DependencyInfo::new())
								.set_image_memory_barriers(std::slice::from_ref(&to_transfer))
								.map_err(Error::from)?,
						)
						.map_err(Error::from)?
				};
				// 8. copy color image to host-visible readback buffer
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
					self.cmd_copy_image_to_buffer(
						cmd,
						color_image,
						vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
						readback_buf,
						&[copy],
					)
				}?;
				// 9. barrier: TRANSFER_SRC → SHADER_READ_ONLY for future Presenter blit
				let to_sampled = vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(color_image)
					.set_subresource_range(color_range);
				unsafe {
					self
						.logical
						.sync_commands
						.pipeline_barrier(
							&self.logical.handle,
							cmd,
							&(vk::DependencyInfo::new())
								.set_image_memory_barriers(std::slice::from_ref(&to_sampled))
								.map_err(Error::from)?,
						)
						.map_err(Error::from)?
				};
				Ok(())
			});
		if result.is_ok() {
			target.color_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
		}
		result
	}

	/// Record one render pass with opaque draws first then optional blend draws.
	///
	/// `draws` carries all draw commands; entries with `is_blend == false` are
	/// emitted first (front-to-back order, depth write on via `pipeline`), then
	/// entries with `is_blend == true` are emitted with `blend_pipeline` (depth
	/// test on, depth write off, premultiplied alpha blend).
	///
	/// `push_stages` covers both Surface stages (world-to-clip and world-to-mesh).
	#[allow(clippy::too_many_arguments)]
	/// The scene renders linear radiance into the HDR intermediate; `post`
	/// then resolves it into the UNORM display attachment. `clear_color` is
	/// display-referred like the other frame entry points — it is linearized
	/// for the HDR attachment so the resolve encodes it untouched.
	#[allow(clippy::too_many_arguments)]
	/// Record one scene frame as an executable graph: an optional
	/// `CustomCompute` transform dispatch producing the instance stream,
	/// followed by a `Scene` raster node carrying the resolved pass payload.
	/// The shared hazard plan derives the compute-write → vertex-fetch
	/// barrier between them; both nodes resolve to the graphics family, so
	/// the frame records into one command buffer and retires under the
	/// single submission event.
	#[inline(never)]
	fn plan_live_scene_render_graph(
		&self,
		target: &RenderTarget,
		post: &ScenePostDraw,
		has_async_compute: bool,
	) -> crate::runtime::graph::render_graph::RenderGraphPlan {
		use crate::runtime::graph::render_graph::{
			ImageAccess, ImageSubresourceKey, RenderGraphPlan, RenderPassDesc,
		};
		let compute_q = if has_async_compute {
			QueueAffinity::Compute
		} else {
			QueueAffinity::Graphics
		};
		let mut passes = Vec::with_capacity(8);
		let hdr = ImageSubresourceKey::color(target.hdr_image.as_raw(), 0, target.hdr_mip_levels);
		let depth = ImageSubresourceKey::depth(target.depth_image.as_raw());
		let color = ImageSubresourceKey::color(target.color_image.as_raw(), 0, 1);

		if let Some((_, ref map)) = target.shadow
			&& post.shadow.is_some()
		{
			passes.push(RenderPassDesc {
				name: "shadow_cascades",
				queue: QueueAffinity::Graphics,
				reads: Vec::new(),
				writes: vec![(
					ImageSubresourceKey::depth(map.image.as_raw()),
					ImageAccess::depth_attachment_write(true),
				)],
				side_effect: false,
			});
		}
		passes.push(RenderPassDesc {
			name: "scene_main_raster",
			queue: QueueAffinity::Graphics,
			reads: target
				.shadow
				.as_ref()
				.filter(|_| post.shadow.is_some())
				.map(|(_, map)| {
					vec![(
						ImageSubresourceKey::depth(map.image.as_raw()),
						ImageAccess::depth_sampled_read(
							vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
								| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT,
						),
					)]
				})
				.unwrap_or_default(),
			writes: vec![
				(hdr, ImageAccess::color_attachment_write(true)),
				(depth, ImageAccess::depth_attachment_write(true)),
			],
			side_effect: post.pick.is_some(),
		});
		if post.post_compute.is_some() {
			passes.push(RenderPassDesc {
				name: "scene_post_compute",
				queue: compute_q,
				reads: vec![
					(
						hdr,
						ImageAccess::sampled_read(vk::PipelineStageFlags2::from_raw(
							vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT.as_raw(),
						)),
					),
					(
						depth,
						ImageAccess::depth_sampled_read(vk::PipelineStageFlags2::from_raw(
							vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT.as_raw(),
						)),
					),
				],
				writes: Vec::new(),
				side_effect: true,
			});
		}
		let resolve_dst = post.taa.map_or(color, |t| {
			ImageSubresourceKey::color(t.staging_image.as_raw(), 0, 1)
		});
		let resolve_is_comp = post.post_compute_resolve.is_some();
		let resolve_stage = vk::PipelineStageFlags2::from_raw(if resolve_is_comp {
			vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT.as_raw()
		} else {
			vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT.as_raw()
		});
		passes.push(RenderPassDesc {
			name: if resolve_is_comp {
				"scene_post_compute_resolve"
			} else {
				"scene_post_fragment_resolve"
			},
			queue: if resolve_is_comp {
				compute_q
			} else {
				QueueAffinity::Graphics
			},
			reads: vec![
				(hdr, ImageAccess::sampled_read(resolve_stage)),
				(depth, ImageAccess::depth_sampled_read(resolve_stage)),
			],
			writes: vec![(
				resolve_dst,
				if resolve_is_comp {
					ImageAccess::compute_storage_write(true)
				} else {
					ImageAccess::color_attachment_write(true)
				},
			)],
			side_effect: false,
		});
		if let Some(taa) = post.taa {
			let comp_stage =
				vk::PipelineStageFlags2::from_raw(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT.as_raw());
			passes.push(RenderPassDesc {
				name: "scene_taa",
				queue: compute_q,
				reads: vec![
					(
						ImageSubresourceKey::color(taa.staging_image.as_raw(), 0, 1),
						ImageAccess::sampled_read(comp_stage),
					),
					(depth, ImageAccess::depth_sampled_read(comp_stage)),
				],
				writes: vec![(color, ImageAccess::compute_storage_write(true))],
				side_effect: false,
			});
		}
		let mut initial_layouts = std::collections::BTreeMap::new();
		initial_layouts.insert((target.color_image.as_raw(), 0), target.color_layout);
		initial_layouts.insert((target.hdr_image.as_raw(), 0), target.hdr_layout);
		RenderGraphPlan::compile(&passes, &[target.color_image.as_raw()], &initial_layouts)
	}

	#[allow(clippy::too_many_arguments)]
	pub(in crate::runtime) fn record_scene_frame(
		self: &Arc<Self>,
		target: &mut RenderTarget,
		vertex_buf: &MeshBuffer,
		instance_buf: &MeshBuffer,
		index_buf: &MeshBuffer,
		uniform_buf: &MeshBuffer,
		clear_color: [f32; 4],
		push_stages: vk::ShaderStageFlags,
		pipeline: vk::Pipeline,
		blend_pipeline: vk::Pipeline,
		cull_pipeline: vk::Pipeline,
		pipeline_layout: vk::PipelineLayout,
		scene_set: vk::DescriptorSet,
		draws: &[SceneDrawCmd],
		grid: Option<&SceneGridDraw>,
		post: &ScenePostDraw,
		transform: Option<&SceneTransformDispatch>,
		skinning: Option<&SceneSkinningDispatch>,
	) -> Result<logical::command::RecordedBatch> {
		if let Some((samples, _)) = post.multisample {
			target.ensure_multisample(samples)?;
		}
		let peel_count = post.transparency.map_or(Ok(0), |(passes, slot)| {
			passes.prepare(
				target,
				slot,
				post.multisample.map(|(samples, _)| samples),
				draws,
			)
		})?;
		let peel = post
			.transparency
			.filter(|_| peel_count != 0)
			.map(|(passes, slot)| {
				passes.frame(
					target,
					slot,
					peel_count,
					post.multisample.map(|(samples, _)| samples),
				)
			})
			.transpose()?;
		let refraction = post
			.refraction
			.then(|| {
				target
					.refraction
					.as_ref()
					.map(|image| (image.image, image.mip_levels))
					.ok_or_else(|| Error::internal("missing opaque scene snapshot"))
			})
			.transpose()?;
		let refraction_depth = post
			.refraction_depth
			.then(|| {
				target
					.refraction_depth
					.as_ref()
					.map(|image| image.image)
					.ok_or_else(|| Error::internal("missing opaque depth snapshot"))
			})
			.transpose()?;
		// The display-referred clear lands in the linear HDR attachment; decode
		// it so the resolve encodes the bytes the UNORM path wrote before.
		let srgb_to_linear = |value: f32| -> f32 {
			if value <= 0.04045 {
				value / 12.92
			} else {
				((value + 0.055) / 1.055).powf(2.4)
			}
		};
		let clear_linear = [
			srgb_to_linear(clear_color[0]),
			srgb_to_linear(clear_color[1]),
			srgb_to_linear(clear_color[2]),
			clear_color[3],
		];
		let scene_attachment: fn(&logical::image::RenderAttachment) -> SceneAttachmentView =
			|attachment| SceneAttachmentView {
				image: attachment.image,
				view: attachment.view,
			};
		let has_dedicated_async_compute = self
			.physical
			.graphics_queue_family
			.is_some_and(|gfx_fam| gfx_fam != self.physical.compute_queue_family);
		let pre_compute_queue = if has_dedicated_async_compute {
			QueueAffinity::Compute
		} else {
			QueueAffinity::Graphics
		};
		let _live_rg_plan =
			self.plan_live_scene_render_graph(target, post, has_dedicated_async_compute);
		debug_assert!(!_live_rg_plan.live_passes.is_empty());
		let mut nodes = Vec::with_capacity(
			2 + transform.map_or(0, |t| (t.max_depth + 1) as usize) + usize::from(skinning.is_some()),
		);
		if let Some(transform) = transform {
			for depth in 0..=transform.max_depth {
				let mut push_data = [0u8; 12];
				push_data[0..4].copy_from_slice(&transform.node_count.to_le_bytes());
				push_data[4..8].copy_from_slice(&transform.tangents.to_le_bytes());
				push_data[8..12].copy_from_slice(&depth.to_le_bytes());
				nodes.push(GraphNode::CustomCompute(CustomComputeNode {
					operation: "scene_instance_transform",
					queue: pre_compute_queue,
					pipeline: transform.pipeline.raw(),
					pipeline_layout: transform.pipeline.layout(),
					descriptor_set: transform.descriptor_set,
					push_data: push_data.to_vec(),
					workgroups: [transform.group_count, 1, 1],
					buffers: Vec::new(),
					graphics: vec![
						GraphicsBufferUse {
							buffer: transform.node_buffer,
							size: transform.node_size,
							access: AccessState::from_access(BufferAccess::Read),
						},
						GraphicsBufferUse {
							buffer: transform.instance_buffer,
							size: transform.instance_size,
							access: AccessState::from_access(if depth == 0 {
								BufferAccess::Write
							} else {
								BufferAccess::ReadWrite
							}),
						},
					],
					pre_copy: None,
					retained: transform.pipeline.clone(),
				}));
			}
		}
		if let Some(skinning) = skinning {
			nodes.push(GraphNode::CustomCompute(CustomComputeNode {
				operation: "scene_skeletal_skinning",
				queue: pre_compute_queue,
				pipeline: skinning.pipeline.raw(),
				pipeline_layout: skinning.pipeline.layout(),
				descriptor_set: skinning.descriptor_set,
				push_data: skinning.push_data.to_vec(),
				workgroups: [skinning.group_count, 1, 1],
				buffers: Vec::new(),
				graphics: vec![
					GraphicsBufferUse {
						buffer: skinning.bind_buffer,
						size: skinning.bind_size,
						access: AccessState::from_access(BufferAccess::Read),
					},
					GraphicsBufferUse {
						buffer: skinning.records_buffer,
						size: skinning.records_size,
						access: AccessState::from_access(BufferAccess::Read),
					},
					GraphicsBufferUse {
						buffer: skinning.palette_buffer,
						size: skinning.palette_size,
						access: AccessState::from_access(BufferAccess::Read),
					},
					GraphicsBufferUse {
						buffer: skinning.out_buffer,
						size: skinning.out_size,
						access: AccessState::from_access(BufferAccess::Write),
					},
				],
				pre_copy: skinning.pre_copy,
				retained: skinning.pipeline.clone(),
			}));
		}
		let mut post_compute = post.post_compute.clone();
		let ss_timings = if let Some(ref mut pc_mut) = post_compute
			&& let Some((sig, route)) = pc_mut.ss_route_timing
		{
			let timings = self.graphics_route_timings(vec![(sig, route)]).ok();
			pc_mut.ss_route_timings = timings.clone();
			timings
		} else {
			None
		};
		nodes.push(GraphNode::Scene(Box::new(SceneFrameNode {
			graphics: vec![
				GraphicsBufferUse {
					buffer: vertex_buf.raw(),
					size: vertex_buf.capacity as u64,
					access: AccessState::VERTEX_INPUT,
				},
				GraphicsBufferUse {
					buffer: instance_buf.raw(),
					size: instance_buf.capacity as u64,
					access: if post.cull.is_some() {
						AccessState::VERTEX_AND_COMPUTE_READ
					} else {
						AccessState::VERTEX_INPUT
					},
				},
				GraphicsBufferUse {
					buffer: index_buf.raw(),
					size: index_buf.capacity as u64,
					access: AccessState::VERTEX_INPUT,
				},
				GraphicsBufferUse {
					buffer: uniform_buf.raw(),
					size: uniform_buf.capacity as u64,
					access: AccessState::UNIFORM_READ,
				},
			],
			width: target.width,
			height: target.height,
			color_image: target.color_image,
			color_view: target.color_view,
			depth_image: target.depth_image,
			depth_view: target.depth_view,
			hdr_image: target.hdr_image,
			hdr_view: target.hdr_view,
			hdr_mip_levels: target.hdr_mip_levels,
			hdr_mips: post.hdr_mips && target.hdr_mip_levels > 1,
			hdr_mips_compute: post.hdr_mips_compute,
			color_readback: post.color_readback,
			selection_image: target.selection.image,
			selection_view: target.selection.view,
			old_color_layout: target.color_layout,
			old_hdr_layout: target.hdr_layout,
			old_selection_layout: target.selection_layout,
			old_gbuffer_layout: target.gbuffer_layout,
			readback_buf: target.readback_buffer(),
			meter_region: (post.hdr_mips && post.meter_copy)
				.then(|| target.meter_region())
				.flatten(),
			vertex_buffers: [vertex_buf.raw(), instance_buf.raw()],
			index_buffer: index_buf.raw(),
			clear_linear,
			push_stages,
			pipeline,
			blend_pipeline,
			cull_pipeline,
			pipeline_layout,
			scene_set,
			draws: draws.to_vec(),
			grid: grid.cloned(),
			shadow: post
				.shadow
				.as_ref()
				.zip(target.shadow.as_ref())
				.map(|(draw, (_, map))| (draw.clone(), scene_attachment(map))),
			peel,
			selection: post
				.selection_mask
				.map(|(pipeline, draws)| (pipeline, draws.to_vec())),
			pick: post.pick.and_then(|(pipeline, draws)| {
				target.pick().map(|pick| logical::ScenePickFrame {
					pipeline,
					draws: draws.to_vec(),
					color: scene_attachment(&pick.color),
					depth: scene_attachment(&pick.depth),
					extent: [pick.width, pick.height],
					readback: pick.readback,
				})
			}),
			overlay: post.overlay.clone(),
			multisample: post
				.multisample
				.zip(target.msaa.as_ref())
				.map(|(resolve, attachments)| (resolve, attachments.each_ref().map(scene_attachment))),
			refraction,
			refraction_depth,
			gbuffer: post
				.gbuffer_pipeline
				.zip(target.gbuffer.as_ref())
				.map(|(pipeline, attachments)| (pipeline, attachments.each_ref().map(scene_attachment))),
			mrt_pipelines: post.mrt_pipelines,
			z_prepass: post.z_prepass,
			material_graph_pipelines: post.material_graph_pipelines.clone(),
			dof_depth: post
				.dof_depth_pipeline
				.zip(target.dof_depth.as_ref())
				.map(|(pipeline, attachment)| (pipeline, scene_attachment(attachment))),
			dof_reuse_peel_depth: post.dof_reuse_peel_depth,
			post_pipeline: post.pipeline,
			post_pipeline_layout: post.pipeline_layout,
			post_compute_resolve: post.post_compute_resolve,
			post_descriptor_set: post.descriptor_set,
			post_push_data: post.push_data.clone(),
			hiz: post.hiz.clone(),
			cull: post.cull.clone(),
			light_grid: post.light_grid,
			exposure: post.exposure.clone(),
			post_compute,
			taa: post.taa,
			velocity: post.velocity,
		})));
		let graph = ExecutableGraph::from_nodes(nodes, QueueFamilies::from_physical(self.physical()))?;
		let families = graph.node_families();
		let mut batch = logical::command::RecordedBatch::new(self);
		let mut start = 0;
		while start < families.len() {
			let fam = families[start];
			let mut end = start + 1;
			while end < families.len() && families[end] == fam {
				end += 1;
			}
			let mut recorded = self.record_graph_range(&graph, start..end, None, None)?;
			if end == families.len()
				&& let Some(ref timings) = ss_timings
			{
				recorded.attach_route_timings(Arc::clone(timings));
				self.jit_observe_timings(Arc::clone(timings));
			}
			batch.push(recorded);
			start = end;
		}
		target.color_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
		target.hdr_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
		target.selection_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
		target.set_pick_has_data(post.pick.is_some());
		if post.gbuffer_pipeline.is_some() && target.gbuffer.is_some() {
			target.gbuffer_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
		}
		if post.hiz.is_some()
			&& let Some(hiz) = target.hiz_mut()
		{
			hiz.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
		}
		if post.post_compute.is_some()
			&& let Some(pc) = target.post_compute_mut()
		{
			pc.fx_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
			pc.bloom_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
		}
		Ok(batch)
	}

	/// Build the conservative max-depth Hi-Z pyramid (`R32_SFLOAT`, full mip chain)
	/// from `scene_depth` (which must already be in `DEPTH_STENCIL_READ_ONLY_OPTIMAL`).
	/// Leaves all mips of `hiz.hiz_image` in `SHADER_READ_ONLY_OPTIMAL`.
	fn record_hiz_build(
		&self,
		cmd: vk::CommandBuffer,
		hiz: &SceneHizPass,
		old_layout: vk::ImageLayout,
	) -> Result<()> {
		let all_mips = vk::ImageSubresourceRange::new()
			.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
			.set_level_count(hiz.mip_levels)
			.set_layer_count(1);
		let to_general = [vk::ImageMemoryBarrier2::new()
			.set_src_stage_mask(if old_layout == vk::ImageLayout::UNDEFINED {
				vk::PipelineStageFlagBits2::empty()
			} else {
				vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
					| vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
			})
			.set_src_access_mask(if old_layout == vk::ImageLayout::UNDEFINED {
				vk::AccessFlagBits2::empty()
			} else {
				vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
			})
			.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
			.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
			.set_old_layout(old_layout)
			.set_new_layout(vk::ImageLayout::GENERAL)
			.set_image(hiz.hiz_image)
			.set_subresource_range(all_mips)];
		unsafe {
			self
				.logical
				.sync_commands
				.pipeline_barrier(
					&self.logical.handle,
					cmd,
					&(vk::DependencyInfo::new()
						.set_image_memory_barriers(&to_general)
						.map_err(Error::from)?),
				)
				.map_err(Error::from)?;
			self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, hiz.pipeline)?;
		}
		for step in &hiz.steps {
			let mut push = [0u8; 24];
			push[0..4].copy_from_slice(&step.src_width.to_le_bytes());
			push[4..8].copy_from_slice(&step.src_height.to_le_bytes());
			push[8..12].copy_from_slice(&step.dst_width.to_le_bytes());
			push[12..16].copy_from_slice(&step.dst_height.to_le_bytes());
			push[16..20].copy_from_slice(&u32::from(step.base_mip == 0).to_le_bytes());
			push[20..24].copy_from_slice(&step.mip_count.to_le_bytes());
			let mip_range = vk::ImageSubresourceRange::new()
				.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
				.set_base_mip_level(step.base_mip)
				.set_level_count(step.mip_count)
				.set_layer_count(1);
			let to_sampled = [vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_old_layout(vk::ImageLayout::GENERAL)
				.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
				.set_image(hiz.hiz_image)
				.set_subresource_range(mip_range)];
			unsafe {
				self.cmd_bind_descriptor_sets(
					cmd,
					vk::PipelineBindPoint::COMPUTE,
					hiz.pipeline_layout,
					0,
					&[step.descriptor_set],
					&[],
				)?;
				self.cmd_push_constants(
					cmd,
					hiz.pipeline_layout,
					vk::ShaderStageFlagBits::COMPUTE_BIT,
					0,
					&push,
				)?;
				self.cmd_dispatch(
					cmd,
					step.dst_width.div_ceil(16),
					step.dst_height.div_ceil(16),
					1,
				)?;
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_image_memory_barriers(&to_sampled)
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?;
			}
		}
		Ok(())
	}

	#[inline(never)]
	#[allow(clippy::too_many_arguments)]
	fn record_scene_velocity(
		&self,
		cmd: vk::CommandBuffer,
		vel: logical::SceneVelocityRender,
		depth_image: vk::Image,
		depth_view: vk::ImageView,
		vertex_buffers: [vk::Buffer; 2],
		index_buffer: vk::Buffer,
		draws: &[SceneDrawCmd],
		width: u32,
		height: u32,
		color_range: vk::ImageSubresourceRange,
		depth_range: vk::ImageSubresourceRange,
	) -> Result<()> {
		let pre = [
			vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
				.set_old_layout(vk::ImageLayout::UNDEFINED)
				.set_new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
				.set_image(vel.velocity_image)
				.set_subresource_range(color_range),
			vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(
					vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
						| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT,
				)
				.set_src_access_mask(vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
				.set_dst_stage_mask(
					vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
						| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT,
				)
				.set_dst_access_mask(vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT)
				.set_old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
				.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
				.set_image(depth_image)
				.set_subresource_range(depth_range),
		];
		let vel_att = vk::RenderingAttachmentInfo::new()
			.set_image_view(vel.velocity_view)
			.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
			.set_load_op(vk::AttachmentLoadOp::CLEAR)
			.set_store_op(vk::AttachmentStoreOp::STORE)
			.set_clear_value(vk::ClearValue {
				color: vk::ClearColorValue {
					float32: [-10.0, -10.0, 0.0, 0.0],
				},
			});
		let vel_depth_att = vk::RenderingAttachmentInfo::new()
			.set_image_view(depth_view)
			.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
			.set_load_op(vk::AttachmentLoadOp::LOAD)
			.set_store_op(vk::AttachmentStoreOp::STORE);
		let info = vk::RenderingInfo::new()
			.set_render_area(vk::Rect2D {
				offset: vk::Offset2D::new(),
				extent: vk::Extent2D { width, height },
			})
			.set_layer_count(1)
			.set_color_attachments(std::slice::from_ref(&vel_att))
			.map_err(Error::from)?
			.set_depth_attachment(&vel_depth_att);
		let viewport = vk::Viewport {
			x: 0.0,
			y: 0.0,
			width: width as f32,
			height: height as f32,
			min_depth: 0.0,
			max_depth: 1.0,
		};
		let scissor = vk::Rect2D {
			offset: vk::Offset2D::new(),
			extent: vk::Extent2D { width, height },
		};
		unsafe {
			self
				.logical
				.sync_commands
				.pipeline_barrier(
					&self.logical.handle,
					cmd,
					&(vk::DependencyInfo::new()
						.set_image_memory_barriers(&pre)
						.map_err(Error::from)?),
				)
				.map_err(Error::from)?;
			self
				.logical
				.rendering_commands
				.begin(&self.logical.handle, cmd, &info)?;
			self.cmd_set_viewport(cmd, 0, &[viewport])?;
			self.cmd_set_scissor(cmd, 0, &[scissor])?;
			self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, vel.pipeline)?;
			self.cmd_push_constants(
				cmd,
				vel.pipeline_layout,
				vk::ShaderStageFlagBits::VERTEX_BIT,
				0,
				&vel.push_data,
			)?;
			self.cmd_bind_vertex_buffers(
				cmd,
				0,
				&[
					vertex_buffers[0],
					vel.prev_vertex_buffer,
					vertex_buffers[1],
					vel.prev_instance_buffer,
				],
				&[0, 0, 0, 0],
			)?;
			self.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32)?;
			for draw in draws.iter().filter(|d| !d.is_blend && d.camera_visible) {
				self.cmd_draw_indexed(cmd, draw.index_count, 1, draw.index_start, 0, draw.instance)?;
			}
			self
				.logical
				.rendering_commands
				.end(&self.logical.handle, cmd)?;
		}
		Ok(())
	}

	#[inline(never)]
	fn record_scene_motion_snapshots(
		&self,
		cmd: vk::CommandBuffer,
		vel: logical::SceneVelocityPass,
		vertex_buffers: [vk::Buffer; 2],
	) -> Result<()> {
		let mut pre_barriers = Vec::with_capacity(2);
		let mut post_barriers = Vec::with_capacity(2);
		if let Some((dst_inst, bytes)) = vel.snapshot_instances
			&& bytes > 0
		{
			pre_barriers.push(
				vk::BufferMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::VERTEX_ATTRIBUTE_INPUT_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::VERTEX_ATTRIBUTE_READ_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_buffer(dst_inst)
					.set_offset(0)
					.set_size(bytes),
			);
			post_barriers.push(
				vk::BufferMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::VERTEX_ATTRIBUTE_INPUT_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::VERTEX_ATTRIBUTE_READ_BIT)
					.set_buffer(dst_inst)
					.set_offset(0)
					.set_size(bytes),
			);
		}
		if let Some((dst_vb, bytes)) = vel.snapshot_vertices
			&& bytes > 0
		{
			pre_barriers.push(
				vk::BufferMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::VERTEX_ATTRIBUTE_INPUT_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::VERTEX_ATTRIBUTE_READ_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_buffer(dst_vb)
					.set_offset(0)
					.set_size(bytes),
			);
			post_barriers.push(
				vk::BufferMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::VERTEX_ATTRIBUTE_INPUT_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::VERTEX_ATTRIBUTE_READ_BIT)
					.set_buffer(dst_vb)
					.set_offset(0)
					.set_size(bytes),
			);
		}
		if pre_barriers.is_empty() {
			return Ok(());
		}
		unsafe {
			self
				.logical
				.sync_commands
				.pipeline_barrier(
					&self.logical.handle,
					cmd,
					&(vk::DependencyInfo::new()
						.set_buffer_memory_barriers(&pre_barriers)
						.map_err(Error::from)?),
				)
				.map_err(Error::from)?;
			if let Some((dst_inst, bytes)) = vel.snapshot_instances
				&& bytes > 0
			{
				self.cmd_copy_buffer(
					cmd,
					vertex_buffers[1],
					dst_inst,
					&[vk::BufferCopy::new().set_size(bytes)],
				)?;
			}
			if let Some((dst_vb, bytes)) = vel.snapshot_vertices
				&& bytes > 0
			{
				self.cmd_copy_buffer(
					cmd,
					vertex_buffers[0],
					dst_vb,
					&[vk::BufferCopy::new().set_size(bytes)],
				)?;
			}
			self
				.logical
				.sync_commands
				.pipeline_barrier(
					&self.logical.handle,
					cmd,
					&(vk::DependencyInfo::new()
						.set_buffer_memory_barriers(&post_barriers)
						.map_err(Error::from)?),
				)
				.map_err(Error::from)?;
		}
		Ok(())
	}

	#[inline(never)]
	#[allow(clippy::too_many_arguments)]
	fn record_scene_post_compute_resolve(
		&self,
		cmd: vk::CommandBuffer,
		pipeline: vk::Pipeline,
		layout: vk::PipelineLayout,
		post_descriptor_set: vk::DescriptorSet,
		scene_set: vk::DescriptorSet,
		push_data: &[u8],
		width: u32,
		height: u32,
	) -> Result<()> {
		unsafe {
			self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline)?;
			self.cmd_bind_descriptor_sets(
				cmd,
				vk::PipelineBindPoint::COMPUTE,
				layout,
				0,
				&[post_descriptor_set, scene_set],
				&[],
			)?;
			self.cmd_push_constants(
				cmd,
				layout,
				vk::ShaderStageFlagBits::COMPUTE_BIT,
				0,
				push_data,
			)?;
			self.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1)?;
		}
		Ok(())
	}

	#[inline(never)]
	fn record_scene_taa(
		&self,
		cmd: vk::CommandBuffer,
		taa: &logical::SceneTaaPass,
		staging_from_compute: bool,
		width: u32,
		height: u32,
		color_range: vk::ImageSubresourceRange,
	) -> Result<()> {
		let mut pre_barriers = Vec::with_capacity(3);
		let (stg_stage, stg_access, stg_old_layout) = if staging_from_compute {
			(
				vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT,
				vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
				vk::ImageLayout::GENERAL,
			)
		} else {
			(
				vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT,
				vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT,
				vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
			)
		};
		pre_barriers.push(
			vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(stg_stage)
				.set_src_access_mask(stg_access)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_old_layout(stg_old_layout)
				.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
				.set_image(taa.staging_image)
				.set_subresource_range(color_range),
		);
		let prev_undef = taa.prev_history_layout == vk::ImageLayout::UNDEFINED;
		pre_barriers.push(
			vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(if prev_undef {
					vk::PipelineStageFlags2::empty()
				} else {
					vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
				})
				.set_src_access_mask(if prev_undef {
					vk::AccessFlags2::empty()
				} else {
					vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT
				})
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_old_layout(taa.prev_history_layout)
				.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
				.set_image(taa.prev_history_image)
				.set_subresource_range(color_range),
		);
		pre_barriers.push(
			vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_src_access_mask(
					vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
						| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
				)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
				.set_old_layout(vk::ImageLayout::UNDEFINED)
				.set_new_layout(vk::ImageLayout::GENERAL)
				.set_image(taa.out_history_image)
				.set_subresource_range(color_range),
		);
		unsafe {
			self
				.logical
				.sync_commands
				.pipeline_barrier(
					&self.logical.handle,
					cmd,
					&(vk::DependencyInfo::new()
						.set_image_memory_barriers(&pre_barriers)
						.map_err(Error::from)?),
				)
				.map_err(Error::from)?;
			self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, taa.pipeline)?;
			self.cmd_bind_descriptor_sets(
				cmd,
				vk::PipelineBindPoint::COMPUTE,
				taa.pipeline_layout,
				0,
				&[taa.descriptor_set],
				&[],
			)?;
			self.cmd_push_constants(
				cmd,
				taa.pipeline_layout,
				vk::ShaderStageFlagBits::COMPUTE_BIT,
				0,
				&taa.push_data,
			)?;
			self.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1)?;
		}
		Ok(())
	}

	#[inline(never)]
	fn record_scene_light_grid(
		&self,
		cmd: vk::CommandBuffer,
		lg: logical::SceneLightGridPass,
	) -> Result<()> {
		let pre_lg = [vk::BufferMemoryBarrier2::new()
			.set_src_stage_mask(vk::PipelineStageFlagBits2::TRANSFER_BIT)
			.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
			.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
			.set_dst_access_mask(
				vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
					| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
			)
			.set_buffer(lg.grid_buffer)
			.set_offset(0)
			.set_size(8)];
		let post_lg = [
			vk::BufferMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT)
				.set_buffer(lg.grid_buffer)
				.set_offset(0)
				.set_size(vk::WHOLE_SIZE),
			vk::BufferMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT)
				.set_buffer(lg.indices_buffer)
				.set_offset(0)
				.set_size(vk::WHOLE_SIZE),
		];
		unsafe {
			self.cmd_fill_buffer(cmd, lg.grid_buffer, 0, 8, 0)?;
			self
				.logical
				.sync_commands
				.pipeline_barrier(
					&self.logical.handle,
					cmd,
					&(vk::DependencyInfo::new()
						.set_buffer_memory_barriers(&pre_lg)
						.map_err(Error::from)?),
				)
				.map_err(Error::from)?;
			self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, lg.pipeline)?;
			self.cmd_bind_descriptor_sets(
				cmd,
				vk::PipelineBindPoint::COMPUTE,
				lg.pipeline_layout,
				0,
				&[lg.descriptor_set],
				&[],
			)?;
			self.cmd_push_constants(
				cmd,
				lg.pipeline_layout,
				vk::ShaderStageFlagBits::COMPUTE_BIT,
				0,
				&lg.push_data,
			)?;
			self.cmd_dispatch(cmd, 4, 3, 6)?;
			self
				.logical
				.sync_commands
				.pipeline_barrier(
					&self.logical.handle,
					cmd,
					&(vk::DependencyInfo::new()
						.set_buffer_memory_barriers(&post_lg)
						.map_err(Error::from)?),
				)
				.map_err(Error::from)?;
		}
		Ok(())
	}

	#[inline(never)]
	#[allow(clippy::too_many_arguments)]
	fn record_scene_z_prepass(
		&self,
		cmd: vk::CommandBuffer,
		frame: &SceneFrameNode,
		zp_double: vk::Pipeline,
		zp_cull: vk::Pipeline,
		viewport: vk::Viewport,
		scissor: vk::Rect2D,
		clear_dv: vk::ClearDepthStencilValue,
		depth_range: vk::ImageSubresourceRange,
	) -> Result<()> {
		let depth_image = frame.depth_image;
		let depth_view = frame.depth_view;
		let multisample = frame.multisample;
		let vertex_buffers = frame.vertex_buffers;
		let index_buffer = frame.index_buffer;
		let pipeline_layout = frame.pipeline_layout;
		let push_stages = frame.push_stages;
		let draws = &frame.draws;
		let (zp_depth_image, zp_depth_view) = match multisample {
			Some((_, [_, msaa_depth])) => (msaa_depth.image, msaa_depth.view),
			None => (depth_image, depth_view),
		};
		let zp_depth_att = vk::RenderingAttachmentInfo::new()
			.set_image_view(zp_depth_view)
			.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
			.set_load_op(vk::AttachmentLoadOp::CLEAR)
			.set_store_op(vk::AttachmentStoreOp::STORE)
			.set_clear_value(vk::ClearValue {
				depth_stencil: clear_dv,
			});
		let zp_info = vk::RenderingInfo::new()
			.set_render_area(scissor)
			.set_layer_count(1)
			.set_color_attachments(&[])
			.map_err(Error::from)?
			.set_depth_attachment(&zp_depth_att);
		let depth_tests = vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
			| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT;
		let zp_to_shade = [vk::ImageMemoryBarrier2::new()
			.set_src_stage_mask(depth_tests)
			.set_src_access_mask(vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
			.set_dst_stage_mask(depth_tests)
			.set_dst_access_mask(
				vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
					| vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
			)
			.set_old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
			.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
			.set_image(zp_depth_image)
			.set_subresource_range(depth_range)];
		unsafe {
			self
				.logical
				.rendering_commands
				.begin(&self.logical.handle, cmd, &zp_info)?;
			self.cmd_set_viewport(cmd, 0, &[viewport])?;
			self.cmd_set_scissor(cmd, 0, &[scissor])?;
			self.cmd_bind_vertex_buffers(cmd, 0, &vertex_buffers, &[0, 0])?;
			self.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32)?;
			if let Some(cull) = frame.cull.as_ref() {
				self.cmd_push_constants(cmd, pipeline_layout, push_stages, 0, &cull.push_data)?;
				let mut bound = vk::Pipeline::default();
				for bucket in cull
					.buckets
					.iter()
					.filter(|b| b.cull_back && !b.is_alpha_masked)
				{
					if bound != zp_cull {
						self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, zp_cull)?;
						bound = zp_cull;
					}
					self.cmd_draw_indexed_indirect_count(
						cmd,
						cull.indirect_buffer,
						u64::from(bucket.offset) * 20,
						cull.counts_buffer,
						u64::from(bucket.bucket_index) * 4,
						bucket.max_count,
						20,
					)?;
				}
				for bucket in cull
					.buckets
					.iter()
					.filter(|b| !b.cull_back && !b.is_alpha_masked)
				{
					if bound != zp_double {
						self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, zp_double)?;
						bound = zp_double;
					}
					self.cmd_draw_indexed_indirect_count(
						cmd,
						cull.indirect_buffer,
						u64::from(bucket.offset) * 20,
						cull.counts_buffer,
						u64::from(bucket.bucket_index) * 4,
						bucket.max_count,
						20,
					)?;
				}
			} else {
				let mut bound = vk::Pipeline::default();
				for draw in draws
					.iter()
					.filter(|d| !d.is_blend && !d.is_alpha_masked && d.camera_visible && d.cull_back)
				{
					if bound != zp_cull {
						self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, zp_cull)?;
						bound = zp_cull;
					}
					self.cmd_push_constants(cmd, pipeline_layout, push_stages, 0, &draw.push_data)?;
					self.cmd_draw_indexed(cmd, draw.index_count, 1, draw.index_start, 0, draw.instance)?;
				}
				for draw in draws
					.iter()
					.filter(|d| !d.is_blend && !d.is_alpha_masked && d.camera_visible && !d.cull_back)
				{
					if bound != zp_double {
						self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, zp_double)?;
						bound = zp_double;
					}
					self.cmd_push_constants(cmd, pipeline_layout, push_stages, 0, &draw.push_data)?;
					self.cmd_draw_indexed(cmd, draw.index_count, 1, draw.index_start, 0, draw.instance)?;
				}
			}
			self
				.logical
				.rendering_commands
				.end(&self.logical.handle, cmd)?;
			self
				.logical
				.sync_commands
				.pipeline_barrier(
					&self.logical.handle,
					cmd,
					&(vk::DependencyInfo::new()
						.set_image_memory_barriers(&zp_to_shade)
						.map_err(Error::from)?),
				)
				.map_err(Error::from)?;
		}
		Ok(())
	}

	#[inline(never)]
	fn record_scene_post_compute(
		&self,
		cmd: vk::CommandBuffer,
		pc: &logical::ScenePostComputePass,
		scene_set: vk::DescriptorSet,
	) -> Result<()> {
		let single_mip = vk::ImageSubresourceRange::new()
			.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
			.set_level_count(1)
			.set_layer_count(1);
		let all_bloom = vk::ImageSubresourceRange::new()
			.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
			.set_level_count(pc.bloom_mips)
			.set_layer_count(1);
		let mut init_barriers: smallvec::SmallVec<[vk::ImageMemoryBarrier2; 9]> =
			smallvec::SmallVec::new();
		let fx_src_stage = if pc.old_fx_layout == vk::ImageLayout::UNDEFINED {
			vk::PipelineStageFlagBits2::empty()
		} else {
			vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
				| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
		};
		let fx_src_access = if pc.old_fx_layout == vk::ImageLayout::UNDEFINED {
			vk::AccessFlagBits2::empty()
		} else {
			vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
		};
		// Phase 4C: `ss_b` (fx_images[1], lifetime [1..=2]) is VMA-aliased in
		// `TransientAttachmentPool` with post-SS targets (fx_images[2..8]).
		// Transition only `ss_a` + `ss_b` + `bloom` before SS passes, then emit
		// an explicit aliasing handoff barrier for `fx_images[2..8]` after SS
		// completes and before SSR/DoF run.
		init_barriers.push(
			vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(fx_src_stage)
				.set_src_access_mask(fx_src_access)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_dst_access_mask(
					vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
						| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
				)
				.set_old_layout(pc.old_fx_layout)
				.set_new_layout(vk::ImageLayout::GENERAL)
				.set_image(pc.fx_images[0])
				.set_subresource_range(single_mip),
		);
		init_barriers.push(
			vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(
					vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
						| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT,
				)
				.set_src_access_mask(
					vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
						| vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
						| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
				)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_dst_access_mask(
					vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
						| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
				)
				.set_old_layout(vk::ImageLayout::UNDEFINED)
				.set_new_layout(vk::ImageLayout::GENERAL)
				.set_image(pc.fx_images[1])
				.set_subresource_range(single_mip),
		);
		let bloom_target_layout = if pc.bloom.is_some() {
			vk::ImageLayout::GENERAL
		} else {
			vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
		};
		let bloom_dst_stage = if pc.bloom.is_some() {
			vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
		} else {
			vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
		};
		let bloom_dst_access = if pc.bloom.is_some() {
			vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT | vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT
		} else {
			vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
		};
		if pc.bloom.is_some() || pc.old_bloom_layout == vk::ImageLayout::UNDEFINED {
			let bloom_src_stage = if pc.old_bloom_layout == vk::ImageLayout::UNDEFINED {
				vk::PipelineStageFlagBits2::empty()
			} else {
				vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
					| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
			};
			let bloom_src_access = if pc.old_bloom_layout == vk::ImageLayout::UNDEFINED {
				vk::AccessFlagBits2::empty()
			} else {
				vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
			};
			init_barriers.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(bloom_src_stage)
					.set_src_access_mask(bloom_src_access)
					.set_dst_stage_mask(bloom_dst_stage)
					.set_dst_access_mask(bloom_dst_access)
					.set_old_layout(pc.old_bloom_layout)
					.set_new_layout(bloom_target_layout)
					.set_image(pc.bloom_image)
					.set_subresource_range(all_bloom),
			);
		}
		let emit_img_barriers = |barriers: &[vk::ImageMemoryBarrier2]| -> Result<()> {
			unsafe {
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_image_memory_barriers(barriers)
							.map_err(Error::from)?),
					)
					.map_err(Error::from)
			}
		};
		emit_img_barriers(&init_barriers)?;

		if let Some((pipe, layout, push)) = pc.sun_occ {
			let sun_barrier = [vk::BufferMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
				.set_dst_stage_mask(
					vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
						| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT,
				)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT)
				.set_buffer(pc.exposure_state_buffer)
				.set_offset(16)
				.set_size(16)];
			unsafe {
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe)?;
				self.cmd_bind_descriptor_sets(
					cmd,
					vk::PipelineBindPoint::COMPUTE,
					layout,
					0,
					&[pc.fx_set],
					&[],
				)?;
				self.cmd_push_constants(cmd, layout, vk::ShaderStageFlagBits::COMPUTE_BIT, 0, &push)?;
				self.cmd_dispatch(cmd, 1, 1, 1)?;
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_buffer_memory_barriers(&sun_barrier)
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?;
			}
		}

		if let Some((pipe, layout, ref steps)) = pc.bloom {
			unsafe {
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe)?;
			}
			for step in steps {
				let base_range = vk::ImageSubresourceRange::new()
					.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
					.set_base_mip_level(step.dst_mip)
					.set_level_count(1)
					.set_layer_count(1);
				if step.pre_general_barrier {
					// Upsample pass writes back into `dst_mip` (previously SHADER_READ_ONLY).
					emit_img_barriers(&[vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_dst_access_mask(
							vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
								| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
						)
						.set_old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
						.set_new_layout(vk::ImageLayout::GENERAL)
						.set_image(pc.bloom_image)
						.set_subresource_range(base_range)])?;
				}
				unsafe {
					self.cmd_bind_descriptor_sets(
						cmd,
						vk::PipelineBindPoint::COMPUTE,
						layout,
						0,
						&[step.descriptor_set],
						&[],
					)?;
					self.cmd_push_constants(
						cmd,
						layout,
						vk::ShaderStageFlagBits::COMPUTE_BIT,
						0,
						&step.push_data,
					)?;
					self.cmd_dispatch(
						cmd,
						step.dst_width.div_ceil(8),
						step.dst_height.div_ceil(8),
						1,
					)?;
				}
				if step.mip_count > 1 {
					// Wave 3A Mode 3 LDS SPD: transition ONLY the coarsest written mip
					// to SHADER_READ_ONLY_OPTIMAL; keep intermediate mips in GENERAL
					// with a storage W->RW barrier so upsample writes them directly
					// without SHADER_READ_ONLY -> GENERAL pre-barriers.
					let coarsest_mip = step.dst_mip + step.mip_count - 1;
					let coarsest_range = vk::ImageSubresourceRange::new()
						.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
						.set_base_mip_level(coarsest_mip)
						.set_level_count(1)
						.set_layer_count(1);
					let intermediate_range = vk::ImageSubresourceRange::new()
						.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
						.set_base_mip_level(step.dst_mip)
						.set_level_count(step.mip_count - 1)
						.set_layer_count(1);
					emit_img_barriers(&[
						vk::ImageMemoryBarrier2::new()
							.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
							.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
							.set_dst_stage_mask(
								vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
									| vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT,
							)
							.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
							.set_old_layout(vk::ImageLayout::GENERAL)
							.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
							.set_image(pc.bloom_image)
							.set_subresource_range(coarsest_range),
						vk::ImageMemoryBarrier2::new()
							.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
							.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
							.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
							.set_dst_access_mask(
								vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
									| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
							)
							.set_old_layout(vk::ImageLayout::GENERAL)
							.set_new_layout(vk::ImageLayout::GENERAL)
							.set_image(pc.bloom_image)
							.set_subresource_range(intermediate_range),
					])?;
				} else {
					emit_img_barriers(&[vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
						.set_dst_stage_mask(
							vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
								| vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT,
						)
						.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
						.set_old_layout(vk::ImageLayout::GENERAL)
						.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
						.set_image(pc.bloom_image)
						.set_subresource_range(base_range)])?;
				}
			}
		}

		if pc.ss_fused.is_some() || pc.ss_lighting.is_some() {
			if let Some(ref timings) = pc.ss_route_timings {
				timings.record_reset(cmd)?;
				timings.record_before(cmd, 0)?;
			}
			if let Some((pipe, layout, push, wg)) = pc.ss_fused {
				unsafe {
					self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe)?;
					self.cmd_bind_descriptor_sets(
						cmd,
						vk::PipelineBindPoint::COMPUTE,
						layout,
						0,
						&[pc.fx_set, scene_set],
						&[],
					)?;
					self.cmd_push_constants(cmd, layout, vk::ShaderStageFlagBits::COMPUTE_BIT, 0, &push)?;
					self.cmd_dispatch(
						cmd,
						pc.half_width.div_ceil(wg[0]),
						pc.half_height.div_ceil(wg[1]),
						1,
					)?;
				}
			} else if let Some((pipe, layout, push)) = pc.ss_lighting {
				unsafe {
					self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe)?;
					self.cmd_bind_descriptor_sets(
						cmd,
						vk::PipelineBindPoint::COMPUTE,
						layout,
						0,
						&[pc.fx_set, scene_set],
						&[],
					)?;
					self.cmd_push_constants(cmd, layout, vk::ShaderStageFlagBits::COMPUTE_BIT, 0, &push)?;
					self.cmd_dispatch(
						cmd,
						pc.half_width.div_ceil(8),
						pc.half_height.div_ceil(8),
						1,
					)?;
				}
				if let Some((blur_pipe, blur_layout, push_h, push_v)) = pc.ss_blur {
					let storage_rw = |img| {
						[vk::ImageMemoryBarrier2::new()
							.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
							.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
							.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
							.set_dst_access_mask(
								vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
									| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
							)
							.set_old_layout(vk::ImageLayout::GENERAL)
							.set_new_layout(vk::ImageLayout::GENERAL)
							.set_image(img)
							.set_subresource_range(single_mip)]
					};
					emit_img_barriers(&storage_rw(pc.fx_images[0]))?;
					unsafe {
						self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, blur_pipe)?;
						self.cmd_bind_descriptor_sets(
							cmd,
							vk::PipelineBindPoint::COMPUTE,
							blur_layout,
							0,
							&[pc.fx_set],
							&[],
						)?;
						self.cmd_push_constants(
							cmd,
							blur_layout,
							vk::ShaderStageFlagBits::COMPUTE_BIT,
							0,
							&push_h,
						)?;
						self.cmd_dispatch(
							cmd,
							pc.half_width.div_ceil(8),
							pc.half_height.div_ceil(8),
							1,
						)?;
					}
					emit_img_barriers(&storage_rw(pc.fx_images[1]))?;
					unsafe {
						self.cmd_push_constants(
							cmd,
							blur_layout,
							vk::ShaderStageFlagBits::COMPUTE_BIT,
							0,
							&push_v,
						)?;
						self.cmd_dispatch(
							cmd,
							pc.half_width.div_ceil(8),
							pc.half_height.div_ceil(8),
							1,
						)?;
					}
				}
			}
			if let Some(ref timings) = pc.ss_route_timings {
				timings.record_after(cmd, 0)?;
			}
		}

		// Aliasing handoff barrier: `ss_b` (fx_images[1]) is dead after SS blur;
		// synchronize prior compute/fragment accesses and transition post-SS
		// attachments (`ssr_add`, `ssr_replace`, `dof_result`, `dof_coc`,
		// `dof_tile_a`, `dof_tile_b`) from UNDEFINED -> GENERAL before SSR/DoF.
		let mut post_ss_barriers: smallvec::SmallVec<[vk::ImageMemoryBarrier2; 6]> =
			smallvec::SmallVec::new();
		for &img in &pc.fx_images[2..8] {
			post_ss_barriers.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(
						vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
							| vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT,
					)
					.set_src_access_mask(
						vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT
							| vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
							| vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT,
					)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_dst_access_mask(
						vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
							| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
					)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::GENERAL)
					.set_image(img)
					.set_subresource_range(single_mip),
			);
		}
		emit_img_barriers(&post_ss_barriers)?;

		// Reset 32-byte SSR/DoF indirect dispatch args (`[0, 1, 1, 0, 0, 1, 1, 0]`)
		// before classification passes write active tile counts.
		if pc.ssr.is_some() || pc.dof.is_some() {
			let mut init_indirect = [0u8; 32];
			init_indirect[4..8].copy_from_slice(&1u32.to_le_bytes());
			init_indirect[8..12].copy_from_slice(&1u32.to_le_bytes());
			init_indirect[20..24].copy_from_slice(&1u32.to_le_bytes());
			init_indirect[24..28].copy_from_slice(&1u32.to_le_bytes());
			let init_bar = [vk::BufferMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::TRANSFER_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_dst_access_mask(
					vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
						| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
				)
				.set_buffer(pc.tile_indirect_buffer)
				.set_offset(0)
				.set_size(32)];
			unsafe {
				self
					.raw()
					.cmd_update_buffer(cmd, pc.tile_indirect_buffer, 0, &init_indirect)?;
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_buffer_memory_barriers(&init_bar)
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?;
			}
		}

		if let Some((pipe, layout, mut push)) = pc.ssr {
			let ssr_ind_bars = [
				vk::BufferMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::DRAW_INDIRECT_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::INDIRECT_COMMAND_READ_BIT)
					.set_buffer(pc.tile_indirect_buffer)
					.set_offset(16)
					.set_size(16),
				vk::BufferMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT)
					.set_buffer(pc.active_tiles_buffer)
					.set_offset(0)
					.set_size(vk::WHOLE_SIZE),
			];
			unsafe {
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe)?;
				self.cmd_bind_descriptor_sets(
					cmd,
					vk::PipelineBindPoint::COMPUTE,
					layout,
					0,
					&[pc.fx_set, scene_set],
					&[],
				)?;
				// Mode 0: lightweight 8x8 tile classification + inactive clear.
				push[124..128].copy_from_slice(&0u32.to_le_bytes());
				self.cmd_push_constants(cmd, layout, vk::ShaderStageFlagBits::COMPUTE_BIT, 0, &push)?;
				self.cmd_dispatch(
					cmd,
					pc.half_width.div_ceil(8),
					pc.half_height.div_ceil(8),
					1,
				)?;
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_buffer_memory_barriers(&ssr_ind_bars)
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?;
				// Mode 1: DispatchIndirect hierarchical Hi-Z raymarch over glossy tiles only.
				push[124..128].copy_from_slice(&1u32.to_le_bytes());
				self.cmd_push_constants(cmd, layout, vk::ShaderStageFlagBits::COMPUTE_BIT, 0, &push)?;
				self.cmd_dispatch_indirect(cmd, pc.tile_indirect_buffer, 16)?;
			}
		}

		if let Some((pipe, layout, mut push)) = pc.dof {
			let tile_rw = |img| {
				[vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT)
					.set_old_layout(vk::ImageLayout::GENERAL)
					.set_new_layout(vk::ImageLayout::GENERAL)
					.set_image(img)
					.set_subresource_range(single_mip)]
			};
			let dof_ind_bars = [
				vk::BufferMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::DRAW_INDIRECT_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::INDIRECT_COMMAND_READ_BIT)
					.set_buffer(pc.tile_indirect_buffer)
					.set_offset(0)
					.set_size(16),
				vk::BufferMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT)
					.set_buffer(pc.active_tiles_buffer)
					.set_offset(0)
					.set_size(vk::WHOLE_SIZE),
			];
			unsafe {
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe)?;
				self.cmd_bind_descriptor_sets(
					cmd,
					vk::PipelineBindPoint::COMPUTE,
					layout,
					0,
					&[pc.fx_set, scene_set],
					&[],
				)?;
				// Mode 0: CoC + 16x16 wave-reduced tile min/max CoC.
				push[0..4].copy_from_slice(&0u32.to_le_bytes());
				self.cmd_push_constants(cmd, layout, vk::ShaderStageFlagBits::COMPUTE_BIT, 0, &push)?;
				self.cmd_dispatch(cmd, pc.tile_width, pc.tile_height, 1)?;
			}
			emit_img_barriers(&tile_rw(pc.fx_images[6]))?;
			unsafe {
				// Mode 1: 3x3 tile dilation + wave-ballot active tile compaction.
				push[0..4].copy_from_slice(&1u32.to_le_bytes());
				self.cmd_push_constants(cmd, layout, vk::ShaderStageFlagBits::COMPUTE_BIT, 0, &push)?;
				self.cmd_dispatch(
					cmd,
					pc.tile_width.div_ceil(16),
					pc.tile_height.div_ceil(16),
					1,
				)?;
				let dof_tile_b_bar = tile_rw(pc.fx_images[7]);
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_image_memory_barriers(&dof_tile_b_bar)
							.map_err(Error::from)?
							.set_buffer_memory_barriers(&dof_ind_bars)
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?;
				// Mode 2: DispatchIndirect 32-tap Vogel-disk gather over active tiles only.
				push[0..4].copy_from_slice(&2u32.to_le_bytes());
				self.cmd_push_constants(cmd, layout, vk::ShaderStageFlagBits::COMPUTE_BIT, 0, &push)?;
				self.cmd_dispatch_indirect(cmd, pc.tile_indirect_buffer, 0)?;
			}
		}

		// Transition only the 5 fragment-sampled images (`ss_a`, `ssr_add`,
		// `ssr_replace`, `dof_result`, `dof_coc`) to SHADER_READ_ONLY_OPTIMAL;
		// leave compute-only scratch (`ss_b`, `dof_tile_a`, `dof_tile_b`)
		// untouched so aliased memory never receives conflicting transitions.
		let mut to_frag: smallvec::SmallVec<[vk::ImageMemoryBarrier2; 5]> = smallvec::SmallVec::new();
		let to_frag_dst_stage = vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
			| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT;
		for &img in &[
			pc.fx_images[0],
			pc.fx_images[2],
			pc.fx_images[3],
			pc.fx_images[4],
			pc.fx_images[5],
		] {
			to_frag.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
					.set_dst_stage_mask(to_frag_dst_stage)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::GENERAL)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(img)
					.set_subresource_range(single_mip),
			);
		}
		emit_img_barriers(&to_frag)?;

		// Wave 4A: Unified half-res temporal reprojection & variance-clamped
		// denoising pass for SSAO/SSGI and Hi-Z SSR. Writes directly into the
		// persistent ping-pong history bank sampled by `scene_post.frag.slang`.
		if let Some(tp) = pc.temporal {
			let mut pre_tp: smallvec::SmallVec<[vk::ImageMemoryBarrier2; 8]> = smallvec::SmallVec::new();
			let curr_src_stage = if tp.curr_old_layout == vk::ImageLayout::UNDEFINED {
				vk::PipelineStageFlagBits2::empty()
			} else {
				vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
					| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
			};
			let curr_src_access = if tp.curr_old_layout == vk::ImageLayout::UNDEFINED {
				vk::AccessFlagBits2::empty()
			} else {
				vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
			};
			for img in tp.curr_images {
				pre_tp.push(
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(curr_src_stage)
						.set_src_access_mask(curr_src_access)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
						.set_old_layout(tp.curr_old_layout)
						.set_new_layout(vk::ImageLayout::GENERAL)
						.set_image(img)
						.set_subresource_range(single_mip),
				);
			}
			if tp.prev_needs_init {
				for img in tp.prev_images {
					pre_tp.push(
						vk::ImageMemoryBarrier2::new()
							.set_src_stage_mask(vk::PipelineStageFlagBits2::empty())
							.set_src_access_mask(vk::AccessFlagBits2::empty())
							.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
							.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
							.set_old_layout(vk::ImageLayout::UNDEFINED)
							.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
							.set_image(img)
							.set_subresource_range(single_mip),
					);
				}
			}
			emit_img_barriers(&pre_tp)?;
			unsafe {
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, tp.pipeline)?;
				self.cmd_bind_descriptor_sets(
					cmd,
					vk::PipelineBindPoint::COMPUTE,
					tp.pipeline_layout,
					0,
					&[tp.descriptor_set],
					&[],
				)?;
				self.cmd_push_constants(
					cmd,
					tp.pipeline_layout,
					vk::ShaderStageFlagBits::COMPUTE_BIT,
					0,
					&tp.push_data,
				)?;
				self.cmd_dispatch(
					cmd,
					pc.half_width.div_ceil(8),
					pc.half_height.div_ceil(8),
					1,
				)?;
			}
			let post_tp = tp.curr_images.map(|img| {
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
					.set_dst_stage_mask(
						vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
							| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT,
					)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::GENERAL)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(img)
					.set_subresource_range(single_mip)
			});
			emit_img_barriers(&post_tp)?;
		}
		Ok(())
	}

	/// Record a `GraphNode::Scene` payload: the imperative pass sequence —
	/// shadow, opaque/grid/blend, peel, selection, G-buffer, resolve and
	/// readback — with its internal attachment barriers unchanged. Buffer
	/// edges to graph producers were already emitted by the planner ahead
	/// of this node.
	pub(in crate::runtime::device) fn record_scene_raster(
		&self,
		cmd: vk::CommandBuffer,
		frame: &SceneFrameNode,
	) -> Result<()> {
		let vertex_buffers = frame.vertex_buffers;
		let index_buffer = frame.index_buffer;
		let pipeline = frame.pipeline;
		let blend_pipeline = frame.blend_pipeline;
		let pipeline_layout = frame.pipeline_layout;
		let scene_set = frame.scene_set;
		let push_stages = frame.push_stages;
		let clear_linear = frame.clear_linear;
		let draws: &[SceneDrawCmd] = &frame.draws;
		let grid = frame.grid.as_ref();
		let shadow = frame.shadow.as_ref();
		let peel = frame.peel.as_ref();
		let selection = frame.selection.as_ref();
		let multisample = frame.multisample;
		let refraction = frame.refraction;
		let refraction_depth = frame.refraction_depth;
		let gbuffer = frame.gbuffer.as_ref();
		let dof_depth = frame.dof_depth.as_ref();
		let color_image = frame.color_image;
		let color_view = frame.color_view;
		let depth_image = frame.depth_image;
		let depth_view = frame.depth_view;
		let hdr_image = frame.hdr_image;
		let hdr_view = frame.hdr_view;
		let hdr_mip_levels = frame.hdr_mip_levels;
		let selection_image = frame.selection_image;
		let selection_view = frame.selection_view;
		let old_color_layout = frame.old_color_layout;
		let old_hdr_layout = frame.old_hdr_layout;
		let old_selection_layout = frame.old_selection_layout;
		let old_gbuffer_layout = frame.old_gbuffer_layout;
		let width = frame.width;
		let height = frame.height;
		let readback_buf = frame.readback_buf;
		let meter_region = frame.meter_region;
		let post_pipeline = frame.post_pipeline;
		let post_pipeline_layout = frame.post_pipeline_layout;
		let post_descriptor_set = frame.post_descriptor_set;
		let color_range = vk::ImageSubresourceRange::new()
			.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
			.set_level_count(1)
			.set_layer_count(1);
		let depth_range = vk::ImageSubresourceRange::new()
			.set_aspect_mask(vk::ImageAspectFlagBits::DEPTH_BIT)
			.set_level_count(1)
			.set_layer_count(1);
		if let Some((shadow_draw, map)) = shadow {
			let extent = shadow_draw.layout.tile_size;
			let render_extent = shadow_draw.layout.extent();
			let depth_tests = vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
				| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT;
			let depth_write = vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
			let depth_layout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
			let barrier = vk::ImageMemoryBarrier2::new()
				.set_image(map.image)
				.set_subresource_range(depth_range)
				.set_src_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
				.set_dst_stage_mask(depth_tests)
				.set_dst_access_mask(depth_write | vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT)
				.set_old_layout(vk::ImageLayout::UNDEFINED)
				.set_new_layout(depth_layout);
			let depth = vk::RenderingAttachmentInfo::new()
				.set_image_view(map.view)
				.set_image_layout(depth_layout)
				.set_load_op(vk::AttachmentLoadOp::CLEAR)
				.set_store_op(vk::AttachmentStoreOp::STORE)
				.set_clear_value(vk::ClearValue {
					depth_stencil: vk::ClearDepthStencilValue {
						depth: 1.0,
						stencil: 0,
					},
				});
			let rect = vk::Rect2D {
				offset: vk::Offset2D::new(),
				extent: vk::Extent2D {
					width: render_extent,
					height: render_extent,
				},
			};
			let rendering = vk::RenderingInfo::new()
				.set_render_area(rect)
				.set_layer_count(1)
				.set_depth_attachment(&depth);
			// SAFETY: The retired slot owns the atlas and the prepared draws
			// retain their resources. Each viewport and scissor stays in its tile.
			unsafe {
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&vk::DependencyInfo::new()
							.set_image_memory_barriers(&[barrier])
							.map_err(Error::from)?,
					)
					.map_err(Error::from)?;
				self
					.logical
					.rendering_commands
					.begin(&self.logical.handle, cmd, &rendering)?;
				self.cmd_bind_vertex_buffers(cmd, 0, &vertex_buffers, &[0, 0])?;
				self.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32)?;
				for (i, projection) in shadow_draw.projections[..shadow_draw.layout.count]
					.iter()
					.enumerate()
				{
					let x = (i % 2) as i32 * extent as i32;
					let y = (i / 2) as i32 * extent as i32;
					self.cmd_set_viewport(
						cmd,
						0,
						&[vk::Viewport {
							x: x as f32,
							y: y as f32,
							width: extent as f32,
							height: extent as f32,
							min_depth: 0.0,
							max_depth: 1.0,
						}],
					)?;
					self.cmd_set_scissor(
						cmd,
						0,
						&[vk::Rect2D {
							offset: vk::Offset2D { x, y },
							extent: vk::Extent2D {
								width: extent,
								height: extent,
							},
						}],
					)?;
					self.cmd_push_constants(cmd, pipeline_layout, push_stages, 0, projection)?;
					// Opaque casters run on the vertex-only pipeline — no
					// fragment stage and no material descriptor binds.
					self.cmd_bind_pipeline(
						cmd,
						vk::PipelineBindPoint::GRAPHICS,
						shadow_draw.opaque_pipeline,
					)?;
					for draw in draws
						.iter()
						.filter(|draw| !draw.is_blend && !draw.is_alpha_masked)
					{
						self.cmd_draw_indexed(cmd, draw.index_count, 1, draw.index_start, 0, draw.instance)?;
					}
					if draws
						.iter()
						.any(|draw| !draw.is_blend && draw.is_alpha_masked)
					{
						self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, shadow_draw.pipeline)?;
						self.cmd_bind_descriptor_sets(
							cmd,
							vk::PipelineBindPoint::GRAPHICS,
							pipeline_layout,
							0,
							&[scene_set],
							&[],
						)?;
						let mut last_mat: Option<u32> = None;
						for draw in draws
							.iter()
							.filter(|draw| !draw.is_blend && draw.is_alpha_masked)
						{
							if last_mat != Some(draw.material_index) {
								self.cmd_push_constants(
									cmd,
									pipeline_layout,
									push_stages,
									120,
									&draw.material_index.to_le_bytes(),
								)?;
								last_mat = Some(draw.material_index);
							}
							self.cmd_draw_indexed(
								cmd,
								draw.index_count,
								1,
								draw.index_start,
								0,
								draw.instance,
							)?;
						}
					}
				}
				self
					.logical
					.rendering_commands
					.end(&self.logical.handle, cmd)?;
			}
			let to_sample = vk::ImageMemoryBarrier2::new()
				.set_image(map.image)
				.set_subresource_range(depth_range)
				.set_src_stage_mask(depth_tests)
				.set_src_access_mask(depth_write)
				.set_dst_stage_mask(
					vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
						| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT,
				)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_old_layout(depth_layout)
				.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
			unsafe {
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&vk::DependencyInfo::new()
							.set_image_memory_barriers(&[to_sample])
							.map_err(Error::from)?,
					)
					.map_err(Error::from)?;
			}
		}
		let mrt_gbuffer = multisample.is_none() && gbuffer.is_some() && frame.mrt_pipelines.is_some();
		let mut current_hiz_layout = frame
			.hiz
			.as_ref()
			.map_or(vk::ImageLayout::UNDEFINED, |h| h.old_layout);
		// 0b. Phase-0 GPU frustum + previous-frame Hi-Z occlusion culling into
		// compacted VkDrawIndexedIndirectCommand buffers before the opaque pass.
		if let Some(cull) = frame.cull.as_ref() {
			if let Some(hiz) = frame.hiz.as_ref()
				&& current_hiz_layout == vk::ImageLayout::UNDEFINED
			{
				let all_mips = vk::ImageSubresourceRange::new()
					.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
					.set_level_count(hiz.mip_levels)
					.set_layer_count(1);
				let init_hiz = [vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::empty())
					.set_src_access_mask(vk::AccessFlagBits2::empty())
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(hiz.hiz_image)
					.set_subresource_range(all_mips)];
				unsafe {
					self
						.logical
						.sync_commands
						.pipeline_barrier(
							&self.logical.handle,
							cmd,
							&(vk::DependencyInfo::new()
								.set_image_memory_barriers(&init_hiz)
								.map_err(Error::from)?),
						)
						.map_err(Error::from)?;
				}
				current_hiz_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
			}
			let pre_cull = [
				vk::BufferMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::TRANSFER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_dst_access_mask(
						vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
							| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
					)
					.set_buffer(cull.counts_buffer)
					.set_offset(0)
					.set_size(cull.counts_bytes),
				vk::BufferMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::TRANSFER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_dst_access_mask(
						vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
							| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
					)
					.set_buffer(cull.occluded_buffer)
					.set_offset(0)
					.set_size(4),
			];
			let post_cull = [
				vk::BufferMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::DRAW_INDIRECT_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::INDIRECT_COMMAND_READ_BIT)
					.set_buffer(cull.indirect_buffer)
					.set_offset(0)
					.set_size(vk::WHOLE_SIZE),
				vk::BufferMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::DRAW_INDIRECT_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::INDIRECT_COMMAND_READ_BIT)
					.set_buffer(cull.counts_buffer)
					.set_offset(0)
					.set_size(cull.counts_bytes),
			];
			unsafe {
				self.cmd_fill_buffer(cmd, cull.counts_buffer, 0, cull.counts_bytes, 0)?;
				self.cmd_fill_buffer(cmd, cull.occluded_buffer, 0, 4, 0)?;
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_buffer_memory_barriers(&pre_cull)
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?;
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, cull.pipeline)?;
				self.cmd_bind_descriptor_sets(
					cmd,
					vk::PipelineBindPoint::COMPUTE,
					cull.pipeline_layout,
					0,
					&[cull.phase0_set],
					&[],
				)?;
				self.cmd_dispatch(cmd, cull.group_count, 1, 1)?;
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_buffer_memory_barriers(&post_cull)
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?;
			}
		}
		// 0c. Wave 3B: Clustered 3D Froxel Light Grid injection (16x9x24 froxels,
		// up to 512 unified point + spot + emissive local lights).
		if let Some(lg) = frame.light_grid {
			self.record_scene_light_grid(cmd, lg)?;
		}
		// 1. barrier: transition color attachment and depth to write layouts.
		let mut to_attachment: smallvec::SmallVec<[_; 6]> = smallvec::smallvec![
			vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(
					if old_hdr_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
						vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT
					} else {
						vk::PipelineStageFlags2::empty()
					},
				)
				.set_src_access_mask(
					if old_hdr_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
						vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
					} else {
						vk::AccessFlags2::empty()
					},
				)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
				.set_old_layout(old_hdr_layout)
				.set_new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
				.set_image(hdr_image)
				.set_subresource_range(color_range),
			vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
				.set_dst_stage_mask(
					vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
						| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT
						| vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT,
				)
				.set_dst_access_mask(
					vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
						| vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
						| vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT,
				)
				.set_old_layout(vk::ImageLayout::UNDEFINED)
				.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
				.set_image(depth_image)
				.set_subresource_range(depth_range),
		];
		if let Some((snapshot, mip_levels)) = refraction {
			// The shared Surface pipeline binds the snapshot for opaque draws too.
			// Its contents become defined when the first transmissive draw copies HDR.
			to_attachment.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(snapshot)
					.set_subresource_range(color_range.set_level_count(mip_levels)),
			);
		}
		if let Some(snapshot) = refraction_depth {
			to_attachment.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(snapshot)
					.set_subresource_range(depth_range),
			);
		}
		if let Some((_, [color, depth])) = multisample {
			// Transient contents are discarded on every pass. Slot reuse has
			// already retired the prior producer.
			to_attachment.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
					.set_dst_access_mask(
						vk::AccessFlagBits2::COLOR_ATTACHMENT_READ_BIT
							| vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT,
					)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_image(color.image)
					.set_subresource_range(color_range),
			);
			to_attachment.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
					.set_dst_stage_mask(
						vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
							| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT,
					)
					.set_dst_access_mask(
						vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
							| vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
					)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
					.set_image(depth.image)
					.set_subresource_range(depth_range),
			);
		}
		if mrt_gbuffer && let Some((_, [gb_normal, gb_f0, _])) = gbuffer {
			let prev_stage = if old_gbuffer_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
				vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT
			} else {
				vk::PipelineStageFlags2::empty()
			};
			let prev_access = if old_gbuffer_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
				vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
			} else {
				vk::AccessFlags2::empty()
			};
			for image in [gb_normal.image, gb_f0.image] {
				to_attachment.push(
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(prev_stage)
						.set_src_access_mask(prev_access)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
						.set_old_layout(old_gbuffer_layout)
						.set_new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
						.set_image(image)
						.set_subresource_range(color_range),
				);
			}
		}
		unsafe {
			self
				.logical
				.sync_commands
				.pipeline_barrier(
					&self.logical.handle,
					cmd,
					&(vk::DependencyInfo::new()
						.set_image_memory_barriers(&to_attachment)
						.map_err(Error::from)?),
				)
				.map_err(Error::from)?
		};
		// 2. optional Vertex-Only Depth Prepass (Z-prepass) for dense opaque
		// non-masked geometry — primes depth at full raster rate with zero
		// fragment invocations so the subsequent PBR pass gets exact Early-Z.
		let viewport = vk::Viewport {
			x: 0.0,
			y: 0.0,
			width: width as f32,
			height: height as f32,
			min_depth: 0.0,
			max_depth: 1.0,
		};
		let scissor = vk::Rect2D {
			offset: vk::Offset2D::new(),
			extent: vk::Extent2D { width, height },
		};
		let clear_cv = vk::ClearColorValue {
			float32: clear_linear,
		};
		let clear_dv = vk::ClearDepthStencilValue {
			depth: 0.0,
			stencil: 0,
		};
		let z_prepass_ran = if let Some((zp_double, zp_cull)) = frame.z_prepass {
			self.record_scene_z_prepass(
				cmd,
				frame,
				zp_double,
				zp_cull,
				viewport,
				scissor,
				clear_dv,
				depth_range,
			)?;
			true
		} else {
			false
		};

		// 3. begin main opaque dynamic rendering
		let mut color_att = vk::RenderingAttachmentInfo::new()
			.set_image_view(hdr_view)
			.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
			.set_load_op(vk::AttachmentLoadOp::CLEAR)
			.set_store_op(vk::AttachmentStoreOp::STORE)
			.set_clear_value(vk::ClearValue { color: clear_cv });
		let mut depth_att = vk::RenderingAttachmentInfo::new()
			.set_image_view(depth_view)
			.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
			.set_load_op(if z_prepass_ran {
				vk::AttachmentLoadOp::LOAD
			} else {
				vk::AttachmentLoadOp::CLEAR
			})
			// The ground grid draws after the resolve against this depth.
			.set_store_op(vk::AttachmentStoreOp::STORE)
			.set_clear_value(vk::ClearValue {
				depth_stencil: clear_dv,
			});
		// Donor: renderer3d.cpp dynamic-rendering attachment resolve, with
		// HDR and sampled depth as the single-sample destinations.
		if let Some(((_, depth_mode), [color, depth])) = multisample {
			color_att = color_att
				.set_image_view(color.view)
				.set_resolve_mode(vk::ResolveModeFlagBits::AVERAGE_BIT)
				.set_resolve_image_view(hdr_view)
				.set_resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
				.set_store_op(if refraction.is_some() || peel.is_some() {
					vk::AttachmentStoreOp::STORE
				} else {
					vk::AttachmentStoreOp::DONT_CARE
				});
			depth_att = depth_att
				.set_image_view(depth.view)
				.set_resolve_mode(depth_mode)
				.set_resolve_image_view(depth_view)
				.set_resolve_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
				.set_store_op(if refraction.is_some() || peel.is_some() {
					vk::AttachmentStoreOp::STORE
				} else {
					vk::AttachmentStoreOp::DONT_CARE
				});
		}
		let mrt_color_atts = if mrt_gbuffer && let Some((_, [gb_normal, gb_f0, _])) = gbuffer {
			Some([
				vk::RenderingAttachmentInfo::new()
					.set_image_view(hdr_view)
					.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_load_op(vk::AttachmentLoadOp::CLEAR)
					.set_store_op(vk::AttachmentStoreOp::STORE)
					.set_clear_value(vk::ClearValue { color: clear_cv }),
				vk::RenderingAttachmentInfo::new()
					.set_image_view(gb_normal.view)
					.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_load_op(vk::AttachmentLoadOp::CLEAR)
					.set_store_op(vk::AttachmentStoreOp::STORE)
					.set_clear_value(vk::ClearValue {
						color: vk::ClearColorValue {
							float32: [0.0, 1.0, 0.0, 1.0],
						},
					}),
				vk::RenderingAttachmentInfo::new()
					.set_image_view(gb_f0.view)
					.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_load_op(vk::AttachmentLoadOp::CLEAR)
					.set_store_op(vk::AttachmentStoreOp::STORE)
					.set_clear_value(vk::ClearValue {
						color: vk::ClearColorValue { float32: [0.0; 4] },
					}),
			])
		} else {
			None
		};
		let initial_color_slice = mrt_color_atts
			.as_ref()
			.map_or(std::slice::from_ref(&color_att), <[_; 3]>::as_slice);
		let rendering_info = vk::RenderingInfo::new()
			.set_render_area(vk::Rect2D {
				offset: vk::Offset2D::new(),
				extent: vk::Extent2D { width, height },
			})
			.set_layer_count(1)
			.set_color_attachments(initial_color_slice)
			.map_err(Error::from)?
			.set_depth_attachment(&depth_att);
		unsafe {
			self
				.logical
				.rendering_commands
				.begin(&self.logical.handle, cmd, &rendering_info)
		}?;
		// 3b. set dynamic viewport and scissor
		unsafe {
			self.cmd_set_viewport(cmd, 0, &[viewport])?;
			self.cmd_set_scissor(cmd, 0, &[scissor])?;
		};
		// 4. bind vertex/index buffers and scene set (set 0) once
		unsafe {
			self.cmd_bind_vertex_buffers(cmd, 0, &vertex_buffers, &[0, 0])?;
			self.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32)?;
			self.cmd_bind_descriptor_sets(
				cmd,
				vk::PipelineBindPoint::GRAPHICS,
				pipeline_layout,
				0,
				&[scene_set],
				&[],
			)?;
		};

		// 5a. opaque pass — hardware-culled draws first on the cull pipeline,
		// then the remaining visible non-blend draws on the shared pipeline.
		// When single-sample SSR is active, MRT pipelines emit HDR + G-buffer in one pass.
		let (opaque_pipeline, opaque_cull_pipeline) =
			if mrt_gbuffer && let Some((mrt_opaque, mrt_cull)) = frame.mrt_pipelines {
				(mrt_opaque, mrt_cull)
			} else {
				(pipeline, frame.cull_pipeline)
			};
		let graph_pipeline_for = |mat_idx: u32, slot: usize, stock: vk::Pipeline| {
			frame
				.material_graph_pipelines
				.get(mat_idx as usize)
				.and_then(|variants| variants[slot].as_ref())
				.map_or(stock, |pipeline| pipeline.raw())
		};
		let draw_indirect_buckets = |cull: &logical::SceneCullPass| -> Result<()> {
			let mut last_mat: Option<u32> = None;
			let mut bound = opaque_cull_pipeline;
			unsafe {
				self.cmd_push_constants(cmd, pipeline_layout, push_stages, 0, &cull.push_data)?;
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, bound)?;
				for bucket in cull.buckets.iter().filter(|b| b.cull_back) {
					let want = graph_pipeline_for(bucket.material_index, 1, opaque_cull_pipeline);
					if bound != want {
						self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, want)?;
						bound = want;
					}
					if last_mat != Some(bucket.material_index) {
						self.cmd_push_constants(
							cmd,
							pipeline_layout,
							push_stages,
							120,
							&bucket.material_index.to_le_bytes(),
						)?;
						last_mat = Some(bucket.material_index);
					}
					self.cmd_draw_indexed_indirect_count(
						cmd,
						cull.indirect_buffer,
						u64::from(bucket.offset) * 20,
						cull.counts_buffer,
						u64::from(bucket.bucket_index) * 4,
						bucket.max_count,
						20,
					)?;
				}
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, opaque_pipeline)?;
				bound = opaque_pipeline;
				for bucket in cull.buckets.iter().filter(|b| !b.cull_back) {
					let want = graph_pipeline_for(bucket.material_index, 0, opaque_pipeline);
					if bound != want {
						self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, want)?;
						bound = want;
					}
					if last_mat != Some(bucket.material_index) {
						self.cmd_push_constants(
							cmd,
							pipeline_layout,
							push_stages,
							120,
							&bucket.material_index.to_le_bytes(),
						)?;
						last_mat = Some(bucket.material_index);
					}
					self.cmd_draw_indexed_indirect_count(
						cmd,
						cull.indirect_buffer,
						u64::from(bucket.offset) * 20,
						cull.counts_buffer,
						u64::from(bucket.bucket_index) * 4,
						bucket.max_count,
						20,
					)?;
				}
			}
			Ok(())
		};
		if let Some(cull) = frame.cull.as_ref() {
			draw_indirect_buckets(cull)?;
			// Phase-2 disocclusion rescue (single-sample): build current-frame
			// Hi-Z from Phase-1 depth, re-test only occluded[] candidates, and
			// rasterize rescued draws with LOAD_OP_LOAD so zero pixels ever pop.
			if let (Some(phase1_set), Some(hiz)) = (cull.phase1_set, frame.hiz.as_ref())
				&& multisample.is_none()
			{
				let depth_tests = vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
					| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT;
				let depth_to_read = [vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(depth_tests)
					.set_src_access_mask(vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
					.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
					.set_image(depth_image)
					.set_subresource_range(depth_range)];
				unsafe {
					self.logical.rendering_commands.end(self.raw(), cmd)?;
					self
						.logical
						.sync_commands
						.pipeline_barrier(
							&self.logical.handle,
							cmd,
							&(vk::DependencyInfo::new()
								.set_image_memory_barriers(&depth_to_read)
								.map_err(Error::from)?),
						)
						.map_err(Error::from)?;
				}
				self.record_hiz_build(cmd, hiz, current_hiz_layout)?;
				current_hiz_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
				let pre_p2 = [
					vk::BufferMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::TRANSFER_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_dst_access_mask(
							vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
								| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
						)
						.set_buffer(cull.counts_buffer)
						.set_offset(0)
						.set_size(cull.counts_bytes),
					vk::BufferMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT)
						.set_buffer(cull.occluded_buffer)
						.set_offset(0)
						.set_size(vk::WHOLE_SIZE),
					vk::BufferMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::DRAW_INDIRECT_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::INDIRECT_COMMAND_READ_BIT)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
						.set_buffer(cull.indirect_buffer)
						.set_offset(0)
						.set_size(vk::WHOLE_SIZE),
				];
				let post_p2_bufs = [
					vk::BufferMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::DRAW_INDIRECT_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::INDIRECT_COMMAND_READ_BIT)
						.set_buffer(cull.indirect_buffer)
						.set_offset(0)
						.set_size(vk::WHOLE_SIZE),
					vk::BufferMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::DRAW_INDIRECT_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::INDIRECT_COMMAND_READ_BIT)
						.set_buffer(cull.counts_buffer)
						.set_offset(0)
						.set_size(cull.counts_bytes),
				];
				let depth_to_att = [vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_dst_stage_mask(depth_tests)
					.set_dst_access_mask(
						vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
							| vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
					)
					.set_old_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
					.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
					.set_image(depth_image)
					.set_subresource_range(depth_range)];
				let p2_color = vk::RenderingAttachmentInfo::new()
					.set_image_view(hdr_view)
					.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_load_op(vk::AttachmentLoadOp::LOAD)
					.set_store_op(vk::AttachmentStoreOp::STORE);
				let p2_depth = vk::RenderingAttachmentInfo::new()
					.set_image_view(depth_view)
					.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
					.set_load_op(vk::AttachmentLoadOp::LOAD)
					.set_store_op(vk::AttachmentStoreOp::STORE);
				let p2_mrt = if mrt_gbuffer && let Some((_, [gb_normal, gb_f0, _])) = gbuffer {
					Some([
						vk::RenderingAttachmentInfo::new()
							.set_image_view(hdr_view)
							.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
							.set_load_op(vk::AttachmentLoadOp::LOAD)
							.set_store_op(vk::AttachmentStoreOp::STORE),
						vk::RenderingAttachmentInfo::new()
							.set_image_view(gb_normal.view)
							.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
							.set_load_op(vk::AttachmentLoadOp::LOAD)
							.set_store_op(vk::AttachmentStoreOp::STORE),
						vk::RenderingAttachmentInfo::new()
							.set_image_view(gb_f0.view)
							.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
							.set_load_op(vk::AttachmentLoadOp::LOAD)
							.set_store_op(vk::AttachmentStoreOp::STORE),
					])
				} else {
					None
				};
				let p2_color_slice = p2_mrt
					.as_ref()
					.map_or(std::slice::from_ref(&p2_color), <[_; 3]>::as_slice);
				let p2_info = vk::RenderingInfo::new()
					.set_render_area(scissor)
					.set_layer_count(1)
					.set_color_attachments(p2_color_slice)
					.map_err(Error::from)?
					.set_depth_attachment(&p2_depth);
				unsafe {
					self.cmd_fill_buffer(cmd, cull.counts_buffer, 0, cull.counts_bytes, 0)?;
					self
						.logical
						.sync_commands
						.pipeline_barrier(
							&self.logical.handle,
							cmd,
							&(vk::DependencyInfo::new()
								.set_buffer_memory_barriers(&pre_p2)
								.map_err(Error::from)?),
						)
						.map_err(Error::from)?;
					self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, cull.pipeline)?;
					self.cmd_bind_descriptor_sets(
						cmd,
						vk::PipelineBindPoint::COMPUTE,
						cull.pipeline_layout,
						0,
						&[phase1_set],
						&[],
					)?;
					self.cmd_dispatch(cmd, cull.group_count, 1, 1)?;
					self
						.logical
						.sync_commands
						.pipeline_barrier(
							&self.logical.handle,
							cmd,
							&(vk::DependencyInfo::new()
								.set_buffer_memory_barriers(&post_p2_bufs)
								.map_err(Error::from)?
								.set_image_memory_barriers(&depth_to_att)
								.map_err(Error::from)?),
						)
						.map_err(Error::from)?;
					self
						.logical
						.rendering_commands
						.begin(&self.logical.handle, cmd, &p2_info)?;
					self.cmd_set_viewport(cmd, 0, &[viewport])?;
					self.cmd_set_scissor(cmd, 0, &[scissor])?;
					self.cmd_bind_vertex_buffers(cmd, 0, &vertex_buffers, &[0, 0])?;
					self.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32)?;
					self.cmd_bind_descriptor_sets(
						cmd,
						vk::PipelineBindPoint::GRAPHICS,
						pipeline_layout,
						0,
						&[scene_set],
						&[],
					)?;
				}
				draw_indirect_buckets(cull)?;
			}
		} else {
			let mut bound = opaque_cull_pipeline;
			unsafe {
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, bound)?;
			}
			for draw in draws
				.iter()
				.filter(|d| !d.is_blend && d.camera_visible && d.cull_back)
			{
				let want = graph_pipeline_for(draw.material_index, 1, opaque_cull_pipeline);
				if bound != want {
					unsafe {
						self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, want)?;
					}
					bound = want;
				}
				unsafe {
					self.cmd_push_constants(cmd, pipeline_layout, push_stages, 0, &draw.push_data)?;
					self.cmd_draw_indexed(cmd, draw.index_count, 1, draw.index_start, 0, draw.instance)?;
				}
			}
			bound = opaque_pipeline;
			unsafe {
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, bound)?;
			}
			for draw in draws
				.iter()
				.filter(|d| !d.is_blend && d.camera_visible && !d.cull_back)
			{
				let want = graph_pipeline_for(draw.material_index, 0, opaque_pipeline);
				if bound != want {
					unsafe {
						self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, want)?;
					}
					bound = want;
				}
				unsafe {
					self.cmd_push_constants(cmd, pipeline_layout, push_stages, 0, &draw.push_data)?;
					self.cmd_draw_indexed(cmd, draw.index_count, 1, draw.index_start, 0, draw.instance)?;
				}
			}
		}

		let color_load = color_att.set_load_op(vk::AttachmentLoadOp::LOAD);
		let depth_load = depth_att.set_load_op(vk::AttachmentLoadOp::LOAD);
		let resume_info = || {
			vk::RenderingInfo::new()
				.set_render_area(scissor)
				.set_layer_count(1)
				.set_color_attachments(std::slice::from_ref(&color_load))
		};
		let mut depth_to_snapshot = refraction_depth;
		let mut refresh_backdrop = |snapshot, mip_levels| -> Result<()> {
			let color_attachment = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
			let copy_src = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
			let copy_dst = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
			let color_output = vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT;
			let transfer = vk::PipelineStageFlagBits2::TRANSFER_BIT;
			let color_write = vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT;
			let color_read_write = vk::AccessFlagBits2::COLOR_ATTACHMENT_READ_BIT | color_write;
			let color_barrier = |image, old_layout, new_layout| {
				vk::ImageMemoryBarrier2::new()
					.set_image(image)
					.set_subresource_range(color_range)
					.set_old_layout(old_layout)
					.set_new_layout(new_layout)
			};
			let to_copy = [
				color_barrier(hdr_image, color_attachment, copy_src)
					.set_src_stage_mask(color_output)
					.set_src_access_mask(color_write)
					.set_dst_stage_mask(transfer)
					.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT),
				color_barrier(
					snapshot,
					vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
					copy_dst,
				)
				.set_subresource_range(color_range.set_level_count(mip_levels))
				.set_src_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_dst_stage_mask(transfer)
				.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT),
			];
			let barrier = |images: &[vk::ImageMemoryBarrier2]| -> Result<()> {
				let dependency = vk::DependencyInfo::new()
					.set_image_memory_barriers(images)
					.map_err(Error::from)?;
				unsafe {
					self
						.logical
						.sync_commands
						.pipeline_barrier(&self.logical.handle, cmd, &dependency)
				}?;
				Ok(())
			};
			barrier(&to_copy)?;
			let layers = vk::ImageSubresourceLayers::new()
				.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
				.set_layer_count(1);
			let region = vk::ImageCopy::new()
				.set_src_subresource(layers)
				.set_dst_subresource(layers)
				.set_extent(vk::Extent3D {
					width,
					height,
					depth: 1,
				});
			unsafe {
				self
					.raw()
					.cmd_copy_image(cmd, hdr_image, copy_src, snapshot, copy_dst, &[region])
			}?;

			let mip_offsets = |level: u32| {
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
				let previous = level - 1;
				barrier(&[color_barrier(snapshot, copy_dst, copy_src)
					.set_subresource_range(color_range.set_base_mip_level(previous))
					.set_src_stage_mask(transfer)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_dst_stage_mask(transfer)
					.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)])?;
				let blit = vk::ImageBlit::new()
					.set_src_subresource(layers.set_mip_level(previous))
					.set_dst_subresource(layers.set_mip_level(level))
					.set_src_offsets(mip_offsets(previous))
					.set_dst_offsets(mip_offsets(level));
				unsafe {
					self.raw().cmd_blit_image(
						cmd,
						snapshot,
						copy_src,
						snapshot,
						copy_dst,
						&[blit],
						vk::Filter::LINEAR,
					)
				}?;
			}
			let snapshot_ready = |old_layout, range| {
				color_barrier(
					snapshot,
					old_layout,
					vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
				)
				.set_subresource_range(range)
				.set_src_stage_mask(transfer)
				.set_src_access_mask(
					vk::AccessFlagBits2::TRANSFER_READ_BIT | vk::AccessFlagBits2::TRANSFER_WRITE_BIT,
				)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
			};
			let mut resume: smallvec::SmallVec<[_; 6]> = smallvec::smallvec![
				color_barrier(hdr_image, copy_src, color_attachment)
					.set_src_stage_mask(transfer)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
					.set_dst_stage_mask(color_output)
					.set_dst_access_mask(color_read_write),
				snapshot_ready(copy_dst, color_range.set_base_mip_level(mip_levels - 1)),
			];
			if mip_levels > 1 {
				resume.push(snapshot_ready(
					copy_src,
					color_range.set_level_count(mip_levels - 1),
				));
			}
			let depth_tests = vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
				| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT;
			let depth_attachment = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
			let depth_write = vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
			let depth_read_write = vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT | depth_write;
			let depth_barrier = |image| {
				vk::ImageMemoryBarrier2::new()
					.set_image(image)
					.set_subresource_range(depth_range)
					.set_old_layout(depth_attachment)
					.set_new_layout(depth_attachment)
					.set_src_stage_mask(depth_tests | color_output)
					.set_src_access_mask(depth_write | color_write)
					.set_dst_stage_mask(depth_tests | color_output)
					.set_dst_access_mask(depth_read_write | color_write)
			};
			if let Some(snapshot) = depth_to_snapshot.take() {
				// Transparent draws leave depth unchanged, so copy it once.
				let sampled = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
				let transition = |image, old_layout, new_layout| {
					vk::ImageMemoryBarrier2::new()
						.set_image(image)
						.set_subresource_range(depth_range)
						.set_old_layout(old_layout)
						.set_new_layout(new_layout)
				};
				barrier(&[
					transition(depth_image, depth_attachment, copy_src)
						.set_src_stage_mask(depth_tests | color_output)
						.set_src_access_mask(depth_write | color_write)
						.set_dst_stage_mask(transfer)
						.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT),
					transition(snapshot, sampled, copy_dst)
						.set_src_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
						.set_dst_stage_mask(transfer)
						.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT),
				])?;
				let depth_layers = layers.set_aspect_mask(vk::ImageAspectFlagBits::DEPTH_BIT);
				let depth_region = vk::ImageCopy::new()
					.set_src_subresource(depth_layers)
					.set_dst_subresource(depth_layers)
					.set_extent(vk::Extent3D {
						width,
						height,
						depth: 1,
					});
				unsafe {
					self.raw().cmd_copy_image(
						cmd,
						depth_image,
						copy_src,
						snapshot,
						copy_dst,
						&[depth_region],
					)
				}?;
				resume.push(
					transition(depth_image, copy_src, depth_attachment)
						.set_src_stage_mask(transfer)
						.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
						.set_dst_stage_mask(depth_tests | color_output)
						.set_dst_access_mask(depth_read_write | color_write),
				);
				resume.push(
					transition(snapshot, copy_dst, sampled)
						.set_src_stage_mask(transfer)
						.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT),
				);
			} else {
				resume.push(depth_barrier(depth_image));
			}
			if let Some((_, [color, depth])) = multisample {
				resume.push(depth_barrier(depth.image));
				resume.push(
					color_barrier(color.image, color_attachment, color_attachment)
						.set_src_stage_mask(color_output)
						.set_src_access_mask(color_write)
						.set_dst_stage_mask(color_output)
						.set_dst_access_mask(color_read_write),
				);
			}
			barrier(&resume)?;
			Ok(())
		};

		let end_scene = || -> Result<()> {
			unsafe { self.logical.rendering_commands.end(self.raw(), cmd) }?;
			Ok(())
		};
		let begin_scene = |info: &vk::RenderingInfo<'_>| -> Result<()> {
			unsafe { self.logical.rendering_commands.begin(self.raw(), cmd, info) }?;
			Ok(())
		};
		let mut peel_dof_image: Option<vk::Image> = None;
		// 5b. Select depths near-to-far, then shade the retained layers in
		// reverse order. Every layer sees the HDR accumulated behind it.
		if let Some(peel) = peel {
			end_scene()?;
			peel.record_depths(self, cmd, scissor, draws)?;
			let composite = peel.composite();
			unsafe {
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, composite.raw())?;
				self.cmd_bind_descriptor_sets(
					cmd,
					vk::PipelineBindPoint::GRAPHICS,
					composite.layout(),
					0,
					&[scene_set],
					&[],
				)?;
			}
			let first_layer_image = peel.layers.first().map(|l| l.image);
			for layer in peel.layers.iter().rev() {
				if let Some((snapshot, mip_levels)) = refraction {
					refresh_backdrop(snapshot, mip_levels)?;
				} else {
					let color_output = vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT;
					let color_write = vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT;
					let color_ready = vk::MemoryBarrier2::new()
						.set_src_stage_mask(color_output)
						.set_src_access_mask(color_write)
						.set_dst_stage_mask(color_output)
						.set_dst_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_READ_BIT | color_write);
					let dependencies = [color_ready];
					let dependency = vk::DependencyInfo::new().set_memory_barriers(&dependencies)?;
					unsafe {
						self
							.logical
							.sync_commands
							.pipeline_barrier(self.raw(), cmd, &dependency)
					}?;
				}
				let keep_for_dof = frame.dof_reuse_peel_depth && first_layer_image == Some(layer.image);
				let layer_depth = vk::RenderingAttachmentInfo::new()
					.set_image_view(layer.view)
					.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
					.set_load_op(vk::AttachmentLoadOp::LOAD)
					.set_store_op(if keep_for_dof {
						vk::AttachmentStoreOp::STORE
					} else {
						vk::AttachmentStoreOp::DONT_CARE
					});
				begin_scene(&resume_info()?.set_depth_attachment(&layer_depth))?;
				for draw in draws
					.iter()
					.filter(|draw| draw.is_blend && draw.camera_visible)
				{
					unsafe { self.record_surface_draw(cmd, composite.layout(), draw, &draw.push_data) }?;
				}
				end_scene()?;
			}
			if frame.dof_reuse_peel_depth {
				peel_dof_image = first_layer_image;
			}
		} else {
			let has_visible_blend = draws.iter().any(|d| d.is_blend && d.camera_visible);
			let has_refractive_blend = draws
				.iter()
				.any(|d| d.is_blend && d.camera_visible && d.refracts);
			if has_refractive_blend {
				// Capture the opaque HDR backdrop + mip chain once per frame rather
				// than ending/restarting the render pass per refractive draw call.
				let (snapshot, mip_levels) =
					refraction.ok_or_else(|| Error::internal("missing transmissive backdrop"))?;
				end_scene()?;
				refresh_backdrop(snapshot, mip_levels)?;
				begin_scene(&resume_info()?.set_depth_attachment(&depth_load))?;
			} else if mrt_gbuffer && has_visible_blend {
				// Switch from the 3-attachment MRT opaque pass to the 1-attachment
				// HDR pass before drawing transparent meshes.
				end_scene()?;
				begin_scene(&resume_info()?.set_depth_attachment(&depth_load))?;
			}
			if has_visible_blend {
				let mut bound = blend_pipeline;
				unsafe {
					self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, bound)?;
				}
				for draw in draws.iter().filter(|d| d.is_blend && d.camera_visible) {
					let want = graph_pipeline_for(draw.material_index, 2, blend_pipeline);
					if bound != want {
						unsafe {
							self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, want)?;
						}
						bound = want;
					}
					const FACE_PASS_OFFSET: usize = 112;
					const ALL_FACES: &[u32] = &[0];
					const BACK_THEN_FRONT: &[u32] = &[1, 2];
					let passes = if draw.split_transmission_faces {
						BACK_THEN_FRONT
					} else {
						ALL_FACES
					};
					for &face_pass in passes {
						let mut push_data = draw.push_data;
						push_data[FACE_PASS_OFFSET..FACE_PASS_OFFSET + 4]
							.copy_from_slice(&face_pass.to_le_bytes());
						unsafe { self.record_surface_draw(cmd, pipeline_layout, draw, &push_data) }?;
					}
				}
			}
			end_scene()?;
		}
		// 7. Downsample HDR mip chain for bloom, SSGI, SSR, or exposure metering
		// when needed; otherwise transition HDR directly for the resolve pass.
		let mut to_resolve: smallvec::SmallVec<[vk::ImageMemoryBarrier2; 5]> =
			smallvec::SmallVec::new();
		let hdr_read_stages = if frame.exposure.is_some()
			|| frame.post_compute.is_some()
			|| frame.post_compute_resolve.is_some()
		{
			vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
				| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
		} else {
			vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
		};
		let depth_read_stages = if frame.hiz.is_some()
			|| frame.post_compute.is_some()
			|| frame.post_compute_resolve.is_some()
			|| frame.taa.is_some()
		{
			vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
				| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
		} else {
			vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
		};
		if frame.hdr_mips && hdr_mip_levels > 1 {
			if let Some(hm) = frame.hdr_mips_compute {
				// Phase 4B: 4-mip LDS single-pass HDR mip-chain downsample
				// (replaces 4 serial `vkCmdBlitImage` calls, 4 inter-mip barriers,
				// and the `ALL_COMMANDS_BIT` stall with 1 compute dispatch).
				let upper_mips = color_range
					.set_base_mip_level(1)
					.set_level_count(hdr_mip_levels - 1);
				let upper_src_stage = if old_hdr_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
					vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
						| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
				} else {
					vk::PipelineStageFlagBits2::empty()
				};
				let upper_src_access = if old_hdr_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
					vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
				} else {
					vk::AccessFlagBits2::empty()
				};
				let to_spd = [
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
						.set_dst_stage_mask(hdr_read_stages)
						.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
						.set_old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
						.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
						.set_image(hdr_image)
						.set_subresource_range(color_range),
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(upper_src_stage)
						.set_src_access_mask(upper_src_access)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
						.set_old_layout(vk::ImageLayout::UNDEFINED)
						.set_new_layout(vk::ImageLayout::GENERAL)
						.set_image(hdr_image)
						.set_subresource_range(upper_mips),
				];
				let mut push = [0u8; 16];
				push[0..4].copy_from_slice(&hm.dst1_width.to_le_bytes());
				push[4..8].copy_from_slice(&hm.dst1_height.to_le_bytes());
				push[8..12].copy_from_slice(&hm.mip_count.to_le_bytes());
				unsafe {
					self
						.logical
						.sync_commands
						.pipeline_barrier(
							&self.logical.handle,
							cmd,
							&(vk::DependencyInfo::new()
								.set_image_memory_barriers(&to_spd)
								.map_err(Error::from)?),
						)
						.map_err(Error::from)?;
					self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, hm.pipeline)?;
					self.cmd_bind_descriptor_sets(
						cmd,
						vk::PipelineBindPoint::COMPUTE,
						hm.pipeline_layout,
						0,
						&[hm.descriptor_set],
						&[],
					)?;
					self.cmd_push_constants(
						cmd,
						hm.pipeline_layout,
						vk::ShaderStageFlagBits::COMPUTE_BIT,
						0,
						&push,
					)?;
					self.cmd_dispatch(
						cmd,
						hm.dst1_width.div_ceil(16),
						hm.dst1_height.div_ceil(16),
						1,
					)?;
				}
				if let Some((meter_offset, meter_w, meter_h)) = meter_region {
					let layers = vk::ImageSubresourceLayers::new()
						.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
						.set_layer_count(1);
					let to_meter = [vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
						.set_old_layout(vk::ImageLayout::GENERAL)
						.set_new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
						.set_image(hdr_image)
						.set_subresource_range(color_range.set_base_mip_level(hdr_mip_levels - 1))];
					unsafe {
						self
							.logical
							.sync_commands
							.pipeline_barrier(
								&self.logical.handle,
								cmd,
								&(vk::DependencyInfo::new()
									.set_image_memory_barriers(&to_meter)
									.map_err(Error::from)?),
							)
							.map_err(Error::from)?;
						let meter_copy = vk::BufferImageCopy::new()
							.set_buffer_offset(meter_offset)
							.set_image_subresource(layers.set_mip_level(hdr_mip_levels - 1))
							.set_image_extent(vk::Extent3D {
								width: meter_w,
								height: meter_h,
								depth: 1,
							});
						self.cmd_copy_image_to_buffer(
							cmd,
							hdr_image,
							vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
							readback_buf,
							&[meter_copy],
						)?;
					}
					if hdr_mip_levels > 2 {
						to_resolve.push(
							vk::ImageMemoryBarrier2::new()
								.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
								.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
								.set_dst_stage_mask(hdr_read_stages)
								.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
								.set_old_layout(vk::ImageLayout::GENERAL)
								.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
								.set_image(hdr_image)
								.set_subresource_range(
									color_range
										.set_base_mip_level(1)
										.set_level_count(hdr_mip_levels - 2),
								),
						);
					}
					to_resolve.push(
						vk::ImageMemoryBarrier2::new()
							.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
							.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
							.set_dst_stage_mask(hdr_read_stages)
							.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
							.set_old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
							.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
							.set_image(hdr_image)
							.set_subresource_range(color_range.set_base_mip_level(hdr_mip_levels - 1)),
					);
				} else {
					to_resolve.push(
						vk::ImageMemoryBarrier2::new()
							.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
							.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
							.set_dst_stage_mask(hdr_read_stages)
							.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
							.set_old_layout(vk::ImageLayout::GENERAL)
							.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
							.set_image(hdr_image)
							.set_subresource_range(upper_mips),
					);
				}
			} else {
				let transfer = vk::PipelineStageFlagBits2::TRANSFER_BIT;
				let copy_src = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
				let copy_dst = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
				let to_blit = [
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
						.set_dst_stage_mask(transfer)
						.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
						.set_old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
						.set_new_layout(copy_src)
						.set_image(hdr_image)
						.set_subresource_range(color_range),
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(
							if old_hdr_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
								vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT
							} else {
								vk::PipelineStageFlags2::empty()
							},
						)
						.set_src_access_mask(
							if old_hdr_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
								vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
							} else {
								vk::AccessFlags2::empty()
							},
						)
						.set_dst_stage_mask(transfer)
						.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
						.set_old_layout(vk::ImageLayout::UNDEFINED)
						.set_new_layout(copy_dst)
						.set_image(hdr_image)
						.set_subresource_range(
							color_range
								.set_base_mip_level(1)
								.set_level_count(hdr_mip_levels - 1),
						),
				];
				unsafe {
					self
						.logical
						.sync_commands
						.pipeline_barrier(
							&self.logical.handle,
							cmd,
							&(vk::DependencyInfo::new()
								.set_image_memory_barriers(&to_blit)
								.map_err(Error::from)?),
						)
						.map_err(Error::from)?;
				}
				let layers = vk::ImageSubresourceLayers::new()
					.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
					.set_layer_count(1);
				let mip_offsets = |level: u32| {
					[
						vk::Offset3D::new(),
						vk::Offset3D {
							x: (width >> level).max(1) as i32,
							y: (height >> level).max(1) as i32,
							z: 1,
						},
					]
				};
				for level in 1..hdr_mip_levels {
					let previous = level - 1;
					let blit = vk::ImageBlit::new()
						.set_src_subresource(layers.set_mip_level(previous))
						.set_dst_subresource(layers.set_mip_level(level))
						.set_src_offsets(mip_offsets(previous))
						.set_dst_offsets(mip_offsets(level));
					unsafe {
						self.raw().cmd_blit_image(
							cmd,
							hdr_image,
							copy_src,
							hdr_image,
							copy_dst,
							&[blit],
							vk::Filter::LINEAR,
						)?;
					}
					if level + 1 < hdr_mip_levels {
						let next_src = [vk::ImageMemoryBarrier2::new()
							.set_src_stage_mask(transfer)
							.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
							.set_dst_stage_mask(transfer)
							.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
							.set_old_layout(copy_dst)
							.set_new_layout(copy_src)
							.set_image(hdr_image)
							.set_subresource_range(color_range.set_base_mip_level(level))];
						unsafe {
							self
								.logical
								.sync_commands
								.pipeline_barrier(
									&self.logical.handle,
									cmd,
									&(vk::DependencyInfo::new()
										.set_image_memory_barriers(&next_src)
										.map_err(Error::from)?),
								)
								.map_err(Error::from)?;
						}
					}
				}
				if let Some((meter_offset, meter_w, meter_h)) = meter_region {
					// Auto-exposure meter: deepest HDR mip → the readback tail.
					let to_meter = [vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(transfer)
						.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
						.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
						.set_old_layout(copy_dst)
						.set_new_layout(copy_src)
						.set_image(hdr_image)
						.set_subresource_range(color_range.set_base_mip_level(hdr_mip_levels - 1))];
					unsafe {
						self
							.logical
							.sync_commands
							.pipeline_barrier(
								&self.logical.handle,
								cmd,
								&(vk::DependencyInfo::new()
									.set_image_memory_barriers(&to_meter)
									.map_err(Error::from)?),
							)
							.map_err(Error::from)?;
						let meter_copy = vk::BufferImageCopy::new()
							.set_buffer_offset(meter_offset)
							.set_image_subresource(layers.set_mip_level(hdr_mip_levels - 1))
							.set_image_extent(vk::Extent3D {
								width: meter_w,
								height: meter_h,
								depth: 1,
							});
						self.cmd_copy_image_to_buffer(cmd, hdr_image, copy_src, readback_buf, &[meter_copy])?;
					}
				}
				to_resolve.push(
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(transfer)
						.set_src_access_mask(
							vk::AccessFlagBits2::TRANSFER_READ_BIT | vk::AccessFlagBits2::TRANSFER_WRITE_BIT,
						)
						.set_dst_stage_mask(hdr_read_stages)
						.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
						.set_old_layout(copy_src)
						.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
						.set_image(hdr_image)
						.set_subresource_range(color_range.set_level_count(hdr_mip_levels - 1)),
				);
				to_resolve.push(
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(transfer)
						.set_src_access_mask(if meter_region.is_some() {
							vk::AccessFlagBits2::TRANSFER_READ_BIT
						} else {
							vk::AccessFlagBits2::TRANSFER_WRITE_BIT
						})
						.set_dst_stage_mask(hdr_read_stages)
						.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
						.set_old_layout(if meter_region.is_some() {
							copy_src
						} else {
							copy_dst
						})
						.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
						.set_image(hdr_image)
						.set_subresource_range(color_range.set_base_mip_level(hdr_mip_levels - 1)),
				);
			}
		} else {
			to_resolve.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
					.set_dst_stage_mask(hdr_read_stages)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(hdr_image)
					.set_subresource_range(color_range),
			);
			if hdr_mip_levels > 1 && old_hdr_layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
				// First-frame transition for unused upper mips so the full-chain
				// `hdr_sample_view` satisfies layout validation without blitting.
				to_resolve.push(
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlags2::empty())
						.set_src_access_mask(vk::AccessFlags2::empty())
						.set_dst_stage_mask(hdr_read_stages)
						.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
						.set_old_layout(vk::ImageLayout::UNDEFINED)
						.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
						.set_image(hdr_image)
						.set_subresource_range(
							color_range
								.set_base_mip_level(1)
								.set_level_count(hdr_mip_levels - 1),
						),
				);
			}
		}
		let resolve_is_compute = frame.post_compute_resolve.is_some();
		if let Some(taa) = frame.taa.as_ref() {
			to_resolve.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_dst_stage_mask(if resolve_is_compute {
						vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
					} else {
						vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT
					})
					.set_dst_access_mask(if resolve_is_compute {
						vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT
					} else {
						vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT
					})
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(if resolve_is_compute {
						vk::ImageLayout::GENERAL
					} else {
						vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
					})
					.set_image(taa.staging_image)
					.set_subresource_range(color_range),
			);
			to_resolve.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(
						if old_color_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
							vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT
						} else {
							vk::PipelineStageFlags2::empty()
						},
					)
					.set_src_access_mask(
						if old_color_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
							vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
						} else {
							vk::AccessFlags2::empty()
						},
					)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::GENERAL)
					.set_image(color_image)
					.set_subresource_range(color_range),
			);
		} else {
			to_resolve.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(
						if old_color_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
							vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT
						} else {
							vk::PipelineStageFlags2::empty()
						},
					)
					.set_src_access_mask(
						if old_color_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
							vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
						} else {
							vk::AccessFlags2::empty()
						},
					)
					.set_dst_stage_mask(if resolve_is_compute {
						vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
					} else {
						vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT
					})
					.set_dst_access_mask(if resolve_is_compute {
						vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT
					} else {
						vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT
					})
					.set_old_layout(if resolve_is_compute {
						vk::ImageLayout::UNDEFINED
					} else {
						old_color_layout
					})
					.set_new_layout(if resolve_is_compute {
						vk::ImageLayout::GENERAL
					} else {
						vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
					})
					.set_image(color_image)
					.set_subresource_range(color_range),
			);
		}
		to_resolve.push(
			vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(
					vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
						| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT
						| vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT,
				)
				.set_src_access_mask(
					vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
						| vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT,
				)
				.set_dst_stage_mask(depth_read_stages)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
				.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
				.set_image(depth_image)
				.set_subresource_range(depth_range),
		);
		// 7b. optional selection & hover silhouette mask pass into R8G8_UNORM.
		let selection_drawn = if let Some((sel_pipeline, sel_draws)) = selection
			&& !sel_draws.is_empty()
		{
			let to_sel_att = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(
					if old_selection_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
						vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT
					} else {
						vk::PipelineStageFlags2::empty()
					},
				)
				.set_src_access_mask(
					if old_selection_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
						vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
					} else {
						vk::AccessFlags2::empty()
					},
				)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
				.set_dst_access_mask(
					vk::AccessFlagBits2::COLOR_ATTACHMENT_READ_BIT
						| vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT,
				)
				.set_old_layout(old_selection_layout)
				.set_new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
				.set_image(selection_image)
				.set_subresource_range(color_range);
			let sel_att = vk::RenderingAttachmentInfo::new()
				.set_image_view(selection_view)
				.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
				.set_load_op(vk::AttachmentLoadOp::CLEAR)
				.set_store_op(vk::AttachmentStoreOp::STORE)
				.set_clear_value(vk::ClearValue {
					color: vk::ClearColorValue { float32: [0.0; 4] },
				});
			let sel_info = vk::RenderingInfo::new()
				.set_render_area(vk::Rect2D {
					offset: vk::Offset2D::new(),
					extent: vk::Extent2D { width, height },
				})
				.set_layer_count(1)
				.set_color_attachments(std::slice::from_ref(&sel_att))
				.map_err(Error::from)?;
			unsafe {
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&vk::DependencyInfo::new()
							.set_image_memory_barriers(&[to_sel_att])
							.map_err(Error::from)?,
					)
					.map_err(Error::from)?;
				self
					.logical
					.rendering_commands
					.begin(&self.logical.handle, cmd, &sel_info)?;
				self.cmd_set_viewport(cmd, 0, &[viewport])?;
				self.cmd_set_scissor(cmd, 0, &[scissor])?;
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *sel_pipeline)?;
				self.cmd_bind_vertex_buffers(cmd, 0, &vertex_buffers, &[0, 0])?;
				self.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32)?;
				for draw in sel_draws {
					self.cmd_push_constants(cmd, pipeline_layout, push_stages, 0, &draw.push_data)?;
					self.cmd_draw_indexed(cmd, draw.index_count, 1, draw.index_start, 0, draw.instance)?;
				}
				self
					.logical
					.rendering_commands
					.end(&self.logical.handle, cmd)?;
			}
			true
		} else {
			false
		};
		if selection_drawn {
			to_resolve.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
					.set_dst_stage_mask(hdr_read_stages)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(selection_image)
					.set_subresource_range(color_range),
			);
		} else if old_selection_layout == vk::ImageLayout::UNDEFINED {
			to_resolve.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlags2::empty())
					.set_src_access_mask(vk::AccessFlags2::empty())
					.set_dst_stage_mask(hdr_read_stages)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(selection_image)
					.set_subresource_range(color_range),
			);
		}
		// 7b2. optional GPU R32_UINT Node-ID pick pass + host readback copy.
		if let Some(pick) = frame.pick.as_ref() {
			let (pick_pipe, pick_draws, pick_color, pick_depth, [ref pick_w, ref pick_h], pick_buf) = (
				&pick.pipeline,
				&pick.draws,
				&pick.color,
				&pick.depth,
				pick.extent,
				&pick.readback,
			);
			let to_pick_att = [
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_image(pick_color.image)
					.set_subresource_range(color_range),
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(
						vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
							| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT,
					)
					.set_dst_stage_mask(
						vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
							| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT,
					)
					.set_dst_access_mask(
						vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
							| vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
					)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
					.set_image(pick_depth.image)
					.set_subresource_range(depth_range),
			];
			let pick_color_att = vk::RenderingAttachmentInfo::new()
				.set_image_view(pick_color.view)
				.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
				.set_load_op(vk::AttachmentLoadOp::CLEAR)
				.set_store_op(vk::AttachmentStoreOp::STORE)
				.set_clear_value(vk::ClearValue {
					color: vk::ClearColorValue { uint32: [0; 4] },
				});
			let pick_depth_att = vk::RenderingAttachmentInfo::new()
				.set_image_view(pick_depth.view)
				.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
				.set_load_op(vk::AttachmentLoadOp::CLEAR)
				.set_store_op(vk::AttachmentStoreOp::DONT_CARE)
				.set_clear_value(vk::ClearValue {
					depth_stencil: vk::ClearDepthStencilValue {
						depth: 0.0,
						stencil: 0,
					},
				});
			let pick_info = vk::RenderingInfo::new()
				.set_render_area(vk::Rect2D {
					offset: vk::Offset2D::new(),
					extent: vk::Extent2D {
						width: *pick_w,
						height: *pick_h,
					},
				})
				.set_layer_count(1)
				.set_color_attachments(std::slice::from_ref(&pick_color_att))
				.map_err(Error::from)?
				.set_depth_attachment(&pick_depth_att);
			let pick_viewport = vk::Viewport {
				x: 0.0,
				y: 0.0,
				width: *pick_w as f32,
				height: *pick_h as f32,
				min_depth: 0.0,
				max_depth: 1.0,
			};
			let pick_scissor = vk::Rect2D {
				offset: vk::Offset2D::new(),
				extent: vk::Extent2D {
					width: *pick_w,
					height: *pick_h,
				},
			};
			let to_pick_copy = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
				.set_old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
				.set_new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
				.set_image(pick_color.image)
				.set_subresource_range(color_range);
			let pick_copy = vk::BufferImageCopy::new()
				.set_image_subresource(
					vk::ImageSubresourceLayers::new()
						.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
						.set_layer_count(1),
				)
				.set_image_extent(vk::Extent3D {
					width: *pick_w,
					height: *pick_h,
					depth: 1,
				});
			let pick_host_barrier = vk::BufferMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::HOST_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::HOST_READ_BIT)
				.set_buffer(*pick_buf)
				.set_offset(0)
				.set_size(u64::from(*pick_w) * u64::from(*pick_h) * 4);
			unsafe {
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_image_memory_barriers(&to_pick_att)
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?;
				self
					.logical
					.rendering_commands
					.begin(&self.logical.handle, cmd, &pick_info)?;
				self.cmd_set_viewport(cmd, 0, &[pick_viewport])?;
				self.cmd_set_scissor(cmd, 0, &[pick_scissor])?;
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *pick_pipe)?;
				self.cmd_bind_vertex_buffers(cmd, 0, &vertex_buffers, &[0, 0])?;
				self.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32)?;
				for draw in pick_draws {
					self.cmd_push_constants(cmd, pipeline_layout, push_stages, 0, &draw.push_data)?;
					self.cmd_draw_indexed(cmd, draw.index_count, 1, draw.index_start, 0, draw.instance)?;
				}
				self
					.logical
					.rendering_commands
					.end(&self.logical.handle, cmd)?;
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_image_memory_barriers(std::slice::from_ref(&to_pick_copy))
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?;
				self.cmd_copy_image_to_buffer(
					cmd,
					pick_color.image,
					vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
					*pick_buf,
					&[pick_copy],
				)?;
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_buffer_memory_barriers(std::slice::from_ref(&pick_host_barrier))
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?;
			}
		}
		// 7c. optional single-sample G-buffer pass for SSR (shaded world normal,
		// roughness, and Fresnel F0). Skipped when single-sample MRT already
		// populated the G-buffer during the main opaque pass.
		let gbuffer_drawn = if mrt_gbuffer && let Some((_, [gb_normal, gb_f0, _])) = gbuffer {
			for image in [gb_normal.image, gb_f0.image] {
				to_resolve.push(
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
						.set_dst_stage_mask(hdr_read_stages)
						.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
						.set_old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
						.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
						.set_image(image)
						.set_subresource_range(color_range),
				);
			}
			true
		} else if let Some((gb_pipeline, [gb_normal, gb_f0, gb_depth])) = gbuffer {
			let prev_stage = if old_gbuffer_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
				vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT
			} else {
				vk::PipelineStageFlags2::empty()
			};
			let prev_access = if old_gbuffer_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
				vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
			} else {
				vk::AccessFlags2::empty()
			};
			let to_gb_att = [
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(prev_stage)
					.set_src_access_mask(prev_access)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
					.set_old_layout(old_gbuffer_layout)
					.set_new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_image(gb_normal.image)
					.set_subresource_range(color_range),
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(prev_stage)
					.set_src_access_mask(prev_access)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
					.set_old_layout(old_gbuffer_layout)
					.set_new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_image(gb_f0.image)
					.set_subresource_range(color_range),
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
					.set_dst_stage_mask(
						vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
							| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT,
					)
					.set_dst_access_mask(
						vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
							| vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
					)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
					.set_image(gb_depth.image)
					.set_subresource_range(depth_range),
			];
			let gb_color_atts = [
				vk::RenderingAttachmentInfo::new()
					.set_image_view(gb_normal.view)
					.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_load_op(vk::AttachmentLoadOp::CLEAR)
					.set_store_op(vk::AttachmentStoreOp::STORE)
					.set_clear_value(vk::ClearValue {
						color: vk::ClearColorValue {
							float32: [0.0, 1.0, 0.0, 1.0],
						},
					}),
				vk::RenderingAttachmentInfo::new()
					.set_image_view(gb_f0.view)
					.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_load_op(vk::AttachmentLoadOp::CLEAR)
					.set_store_op(vk::AttachmentStoreOp::STORE)
					.set_clear_value(vk::ClearValue {
						color: vk::ClearColorValue { float32: [0.0; 4] },
					}),
			];
			let gb_depth_att = vk::RenderingAttachmentInfo::new()
				.set_image_view(gb_depth.view)
				.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
				.set_load_op(vk::AttachmentLoadOp::CLEAR)
				.set_store_op(vk::AttachmentStoreOp::DONT_CARE)
				.set_clear_value(vk::ClearValue {
					depth_stencil: vk::ClearDepthStencilValue {
						depth: 0.0,
						stencil: 0,
					},
				});
			let gb_info = vk::RenderingInfo::new()
				.set_render_area(vk::Rect2D {
					offset: vk::Offset2D::new(),
					extent: vk::Extent2D { width, height },
				})
				.set_layer_count(1)
				.set_color_attachments(&gb_color_atts)
				.map_err(Error::from)?
				.set_depth_attachment(&gb_depth_att);
			unsafe {
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&vk::DependencyInfo::new()
							.set_image_memory_barriers(&to_gb_att)
							.map_err(Error::from)?,
					)
					.map_err(Error::from)?;
				self
					.logical
					.rendering_commands
					.begin(&self.logical.handle, cmd, &gb_info)?;
				self.cmd_set_viewport(cmd, 0, &[viewport])?;
				self.cmd_set_scissor(cmd, 0, &[scissor])?;
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *gb_pipeline)?;
				self.cmd_bind_vertex_buffers(cmd, 0, &vertex_buffers, &[0, 0])?;
				self.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32)?;
				self.cmd_bind_descriptor_sets(
					cmd,
					vk::PipelineBindPoint::GRAPHICS,
					pipeline_layout,
					0,
					&[scene_set],
					&[],
				)?;
				for draw in draws.iter().filter(|d| !d.is_blend && d.camera_visible) {
					self.cmd_push_constants(cmd, pipeline_layout, push_stages, 0, &draw.push_data)?;
					self.cmd_draw_indexed(cmd, draw.index_count, 1, draw.index_start, 0, draw.instance)?;
				}
				self
					.logical
					.rendering_commands
					.end(&self.logical.handle, cmd)?;
			}
			for image in [gb_normal.image, gb_f0.image] {
				to_resolve.push(
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
						.set_src_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
						.set_dst_stage_mask(hdr_read_stages)
						.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
						.set_old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
						.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
						.set_image(image)
						.set_subresource_range(color_range),
				);
			}
			true
		} else {
			false
		};
		let _ = gbuffer_drawn;
		// 7d. optional single-sample depth pass for translucent draws so DoF
		// focuses translucent surfaces (glass, plastic) at their true depth.
		// Reuses peel layer 0 directly when single-sample OIT peel already wrote it.
		if let Some(peel_img) = peel_dof_image {
			to_resolve.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(
						vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
							| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT,
					)
					.set_src_access_mask(
						vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
							| vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
					)
					.set_dst_stage_mask(depth_read_stages)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
					.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
					.set_image(peel_img)
					.set_subresource_range(depth_range),
			);
		} else if let Some((dof_pipeline, dof_att)) = dof_depth {
			let to_dof_att = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)
				.set_dst_stage_mask(
					vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
						| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT,
				)
				.set_dst_access_mask(
					vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
						| vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
				)
				.set_old_layout(vk::ImageLayout::UNDEFINED)
				.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
				.set_image(dof_att.image)
				.set_subresource_range(depth_range);
			let depth_attachment = vk::RenderingAttachmentInfo::new()
				.set_image_view(dof_att.view)
				.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
				.set_load_op(vk::AttachmentLoadOp::CLEAR)
				.set_store_op(vk::AttachmentStoreOp::STORE)
				.set_clear_value(vk::ClearValue {
					depth_stencil: vk::ClearDepthStencilValue {
						depth: 0.0,
						stencil: 0,
					},
				});
			let dof_info = vk::RenderingInfo::new()
				.set_render_area(vk::Rect2D {
					offset: vk::Offset2D::new(),
					extent: vk::Extent2D { width, height },
				})
				.set_layer_count(1)
				.set_depth_attachment(&depth_attachment);
			unsafe {
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&vk::DependencyInfo::new()
							.set_image_memory_barriers(&[to_dof_att])
							.map_err(Error::from)?,
					)
					.map_err(Error::from)?;
				self
					.logical
					.rendering_commands
					.begin(&self.logical.handle, cmd, &dof_info)?;
				self.cmd_set_viewport(cmd, 0, &[viewport])?;
				self.cmd_set_scissor(cmd, 0, &[scissor])?;
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *dof_pipeline)?;
				self.cmd_bind_vertex_buffers(cmd, 0, &vertex_buffers, &[0, 0])?;
				self.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32)?;
				self.cmd_bind_descriptor_sets(
					cmd,
					vk::PipelineBindPoint::GRAPHICS,
					pipeline_layout,
					0,
					&[scene_set],
					&[],
				)?;
				for draw in draws.iter().filter(|d| d.is_blend && d.camera_visible) {
					self.cmd_push_constants(cmd, pipeline_layout, push_stages, 0, &draw.push_data)?;
					self.cmd_draw_indexed(cmd, draw.index_count, 1, draw.index_start, 0, draw.instance)?;
				}
				self
					.logical
					.rendering_commands
					.end(&self.logical.handle, cmd)?;
			}
			to_resolve.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(
						vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
							| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT,
					)
					.set_src_access_mask(vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
					.set_dst_stage_mask(depth_read_stages)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
					.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
					.set_image(dof_att.image)
					.set_subresource_range(depth_range),
			);
		}
		// 7d2. optional per-object rigid & GPU-skinned motion vector pass (Wave 4D).
		// Runs depth-EQUAL while depth_image is still in DEPTH_STENCIL_ATTACHMENT_OPTIMAL.
		if let Some(vel) = frame.velocity.and_then(|v| v.render) {
			self.record_scene_velocity(
				cmd,
				vel,
				depth_image,
				depth_view,
				vertex_buffers,
				index_buffer,
				draws,
				width,
				height,
				color_range,
				depth_range,
			)?;
			to_resolve.push(
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(vel.velocity_image)
					.set_subresource_range(color_range),
			);
		}
		unsafe {
			self
				.logical
				.sync_commands
				.pipeline_barrier(
					&self.logical.handle,
					cmd,
					&(vk::DependencyInfo::new()
						.set_image_memory_barriers(&to_resolve)
						.map_err(Error::from)?),
				)
				.map_err(Error::from)?
		};
		// 7e. Build final Hi-Z depth pyramid from the completed scene depth
		// buffer for the next frame's Phase-0 occlusion culling (and future SSR).
		if let Some(hiz) = frame.hiz.as_ref() {
			self.record_hiz_build(cmd, hiz, current_hiz_layout)?;
		}
		// 7f. 2-pass GPU compute auto-exposure: 256-bin log2 luminance histogram
		// + 1-workgroup adaptation SSBO read directly by the resolve pass below
		// (zero CPU readback and zero-frame lag).
		if let Some(exp) = frame.exposure.as_ref() {
			if exp.init_clear_hist {
				let init_hist = [vk::BufferMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::TRANSFER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_dst_access_mask(
						vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
							| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
					)
					.set_buffer(exp.hist_buffer)
					.set_offset(0)
					.set_size(256 * 4)];
				unsafe {
					self.cmd_fill_buffer(cmd, exp.hist_buffer, 0, 256 * 4, 0)?;
					self
						.logical
						.sync_commands
						.pipeline_barrier(
							&self.logical.handle,
							cmd,
							&(vk::DependencyInfo::new()
								.set_buffer_memory_barriers(&init_hist)
								.map_err(Error::from)?),
						)
						.map_err(Error::from)?;
				}
			}
			let hist_to_adapt = [vk::BufferMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_dst_access_mask(
					vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
						| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
				)
				.set_buffer(exp.hist_buffer)
				.set_offset(0)
				.set_size(256 * 4)];
			let adapt_to_post = [vk::BufferMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
				.set_dst_stage_mask(
					vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
						| vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT,
				)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT)
				.set_buffer(exp.state_buffer)
				.set_offset(0)
				.set_size(32)];
			unsafe {
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, exp.hist_pipeline)?;
				self.cmd_bind_descriptor_sets(
					cmd,
					vk::PipelineBindPoint::COMPUTE,
					exp.hist_layout,
					0,
					&[exp.hist_set],
					&[],
				)?;
				self.cmd_push_constants(
					cmd,
					exp.hist_layout,
					vk::ShaderStageFlagBits::COMPUTE_BIT,
					0,
					&exp.hist_push,
				)?;
				// Each thread processes a 2x2 pixel block (32x32 pixels per workgroup).
				self.cmd_dispatch(cmd, width.div_ceil(32), height.div_ceil(32), 1)?;
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_buffer_memory_barriers(&hist_to_adapt)
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?;
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, exp.adapt_pipeline)?;
				self.cmd_bind_descriptor_sets(
					cmd,
					vk::PipelineBindPoint::COMPUTE,
					exp.adapt_layout,
					0,
					&[exp.adapt_set],
					&[],
				)?;
				self.cmd_push_constants(
					cmd,
					exp.adapt_layout,
					vk::ShaderStageFlagBits::COMPUTE_BIT,
					0,
					&exp.adapt_push,
				)?;
				self.cmd_dispatch(cmd, 1, 1, 1)?;
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_buffer_memory_barriers(&adapt_to_post)
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?;
			}
		}
		// 7g. Split compute post-processing: 1-thread sun-flare occlusion,
		// Karis bloom pyramid, half-res SSAO/SSGI + separable bilateral blur,
		// half-res Hi-Z SSR, and half-res tile-culled DoF.
		if let Some(pc) = frame.post_compute.as_ref() {
			self.record_scene_post_compute(cmd, pc, scene_set)?;
		}
		// 8. resolve pass: single-dispatch compute HDR resolve (`scene_post.comp.slang`)
		// when storage writes are supported, falling back to the fullscreen triangle
		// dynamic render pass otherwise.
		let viewport = vk::Viewport {
			x: 0.0,
			y: 0.0,
			width: width as f32,
			height: height as f32,
			min_depth: 0.0,
			max_depth: 1.0,
		};
		let scissor = vk::Rect2D {
			offset: vk::Offset2D::new(),
			extent: vk::Extent2D { width, height },
		};
		let mut color_in_general = false;
		if let Some((comp_pipe, comp_layout)) = frame.post_compute_resolve {
			self.record_scene_post_compute_resolve(
				cmd,
				comp_pipe,
				comp_layout,
				post_descriptor_set,
				scene_set,
				&frame.post_push_data,
				width,
				height,
			)?;
			color_in_general = true;
		} else {
			let resolve_view = frame.taa.as_ref().map_or(color_view, |t| t.staging_view);
			let resolve_att = vk::RenderingAttachmentInfo::new()
				.set_image_view(resolve_view)
				.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
				.set_load_op(vk::AttachmentLoadOp::DONT_CARE)
				.set_store_op(vk::AttachmentStoreOp::STORE);
			let resolve_info = vk::RenderingInfo::new()
				.set_render_area(vk::Rect2D {
					offset: vk::Offset2D::new(),
					extent: vk::Extent2D { width, height },
				})
				.set_layer_count(1)
				.set_color_attachments(std::slice::from_ref(&resolve_att))
				.map_err(Error::from)?;
			unsafe {
				self
					.logical
					.rendering_commands
					.begin(&self.logical.handle, cmd, &resolve_info)?;
				self.cmd_set_viewport(cmd, 0, &[viewport])?;
				self.cmd_set_scissor(cmd, 0, &[scissor])?;
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, post_pipeline)?;
				self.cmd_bind_descriptor_sets(
					cmd,
					vk::PipelineBindPoint::GRAPHICS,
					post_pipeline_layout,
					0,
					&[post_descriptor_set, scene_set],
					&[],
				)?;
				self.cmd_push_constants(
					cmd,
					post_pipeline_layout,
					vk::ShaderStageFlagBits::FRAGMENT_BIT,
					0,
					&frame.post_push_data,
				)?;
				self.cmd_draw(cmd, 3, 1, 0, 0)?;
				self
					.logical
					.rendering_commands
					.end(&self.logical.handle, cmd)?;
			}
		}
		// 8b. optional full-resolution Halton-jittered TAA compute resolve.
		if let Some(taa) = frame.taa.as_ref() {
			self.record_scene_taa(cmd, taa, resolve_is_compute, width, height, color_range)?;
			color_in_general = true;
		}
		// 9. optional grid pass: depth-tested ground lines into the
		// resolved display target so post FX never fringes them. The
		// barriers order the display writes and restore the sampled
		// depth to attachment access before the grid pass.
		if let Some(grid) = grid {
			let (col_src_stage, col_src_access, col_old_layout) = if color_in_general {
				(
					vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT,
					vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
					vk::ImageLayout::GENERAL,
				)
			} else {
				(
					vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT,
					vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT,
					vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
				)
			};
			color_in_general = false;
			let sync_attachments = [
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(col_src_stage)
					.set_src_access_mask(col_src_access)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
					.set_dst_access_mask(
						vk::AccessFlagBits2::COLOR_ATTACHMENT_READ_BIT
							| vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT,
					)
					.set_old_layout(col_old_layout)
					.set_new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_image(color_image)
					.set_subresource_range(color_range),
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(if frame.taa.is_some() || resolve_is_compute {
						vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
							| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
					} else {
						vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
					})
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_dst_stage_mask(
						vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
							| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT,
					)
					.set_dst_access_mask(
						vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
							| vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
					)
					.set_old_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
					.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
					.set_image(depth_image)
					.set_subresource_range(depth_range),
			];
			unsafe {
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_image_memory_barriers(&sync_attachments)
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?
			};
			let grid_att = vk::RenderingAttachmentInfo::new()
				.set_image_view(color_view)
				.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
				.set_load_op(vk::AttachmentLoadOp::LOAD)
				.set_store_op(vk::AttachmentStoreOp::STORE);
			let grid_depth_att = vk::RenderingAttachmentInfo::new()
				.set_image_view(depth_view)
				.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
				.set_load_op(vk::AttachmentLoadOp::LOAD)
				.set_store_op(vk::AttachmentStoreOp::DONT_CARE);
			let grid_info = vk::RenderingInfo::new()
				.set_render_area(vk::Rect2D {
					offset: vk::Offset2D::new(),
					extent: vk::Extent2D { width, height },
				})
				.set_layer_count(1)
				.set_color_attachments(std::slice::from_ref(&grid_att))
				.map_err(Error::from)?
				.set_depth_attachment(&grid_depth_att);
			unsafe {
				self
					.logical
					.rendering_commands
					.begin(&self.logical.handle, cmd, &grid_info)?;
				self.cmd_set_viewport(cmd, 0, &[viewport])?;
				self.cmd_set_scissor(cmd, 0, &[scissor])?;
				self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, grid.pipeline)?;
				self.cmd_push_constants(
					cmd,
					grid.pipeline_layout,
					vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
					0,
					&grid.push_data,
				)?;
				self.cmd_draw(cmd, 6, 1, 0, 0)?;
				self
					.logical
					.rendering_commands
					.end(&self.logical.handle, cmd)?;
			}
		}
		// 9b. optional GPU instanced 3D viewport overlay pass (skeleton joint
		// spheres, tapered bone pyramids, and LRA line triads) blended over
		// the resolved display attachment. X-ray mode clears a private depth
		// buffer; depth-sorted mode loads the scene depth like the grid pass.
		if let Some(overlay) = &frame.overlay {
			let (col_src_stage, col_src_access, col_old_layout) = if color_in_general {
				(
					vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT,
					vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
					vk::ImageLayout::GENERAL,
				)
			} else {
				(
					vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT,
					vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT,
					vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
				)
			};
			color_in_general = false;
			let depth_old_layout = if overlay.xray {
				vk::ImageLayout::UNDEFINED
			} else if grid.is_some() {
				vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
			} else {
				vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
			};
			let sync_overlay = [
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(col_src_stage)
					.set_src_access_mask(col_src_access)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
					.set_dst_access_mask(
						vk::AccessFlagBits2::COLOR_ATTACHMENT_READ_BIT
							| vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT,
					)
					.set_old_layout(col_old_layout)
					.set_new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
					.set_image(color_image)
					.set_subresource_range(color_range),
				vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(
						vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
							| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT
							| vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
							| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT,
					)
					.set_src_access_mask(
						vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
							| vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
					)
					.set_dst_stage_mask(
						vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT
							| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT,
					)
					.set_dst_access_mask(
						vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
							| vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
					)
					.set_old_layout(depth_old_layout)
					.set_new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
					.set_image(depth_image)
					.set_subresource_range(depth_range),
			];
			let ov_color_att = vk::RenderingAttachmentInfo::new()
				.set_image_view(color_view)
				.set_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
				.set_load_op(vk::AttachmentLoadOp::LOAD)
				.set_store_op(vk::AttachmentStoreOp::STORE);
			let ov_depth_att = vk::RenderingAttachmentInfo::new()
				.set_image_view(depth_view)
				.set_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
				.set_load_op(if overlay.xray {
					vk::AttachmentLoadOp::CLEAR
				} else {
					vk::AttachmentLoadOp::LOAD
				})
				.set_store_op(vk::AttachmentStoreOp::DONT_CARE)
				.set_clear_value(vk::ClearValue {
					depth_stencil: vk::ClearDepthStencilValue {
						depth: 0.0,
						stencil: 0,
					},
				});
			let ov_info = vk::RenderingInfo::new()
				.set_render_area(vk::Rect2D {
					offset: vk::Offset2D::new(),
					extent: vk::Extent2D { width, height },
				})
				.set_layer_count(1)
				.set_color_attachments(std::slice::from_ref(&ov_color_att))
				.map_err(Error::from)?
				.set_depth_attachment(&ov_depth_att);
			let ov_stages = vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT;
			unsafe {
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new()
							.set_image_memory_barriers(&sync_overlay)
							.map_err(Error::from)?),
					)
					.map_err(Error::from)?;
				self
					.logical
					.rendering_commands
					.begin(&self.logical.handle, cmd, &ov_info)?;
				self.cmd_set_viewport(cmd, 0, &[viewport])?;
				self.cmd_set_scissor(cmd, 0, &[scissor])?;
				if overlay.sphere_instance_count > 0 || overlay.bone_instance_count > 0 {
					self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, overlay.mesh_pipeline)?;
					self.cmd_push_constants(
						cmd,
						overlay.pipeline_layout,
						ov_stages,
						0,
						&overlay.push_data,
					)?;
					self.cmd_bind_vertex_buffers(
						cmd,
						0,
						&[overlay.mesh_vertex_buffer, overlay.instance_buffer],
						&[0, 0],
					)?;
					self.cmd_bind_index_buffer(cmd, overlay.mesh_index_buffer, 0, vk::IndexType::UINT32)?;
					if overlay.bone_instance_count > 0 {
						self.cmd_draw_indexed(
							cmd,
							overlay.bone_index_count,
							overlay.bone_instance_count,
							overlay.bone_index_first,
							overlay.bone_vertex_offset,
							overlay.bone_instance_first,
						)?;
					}
					if overlay.sphere_instance_count > 0 {
						self.cmd_draw_indexed(
							cmd,
							overlay.sphere_index_count,
							overlay.sphere_instance_count,
							0,
							0,
							0,
						)?;
					}
				}
				if overlay.line_vertex_count > 0 {
					let mut line_push = overlay.push_data;
					line_push[92..96].copy_from_slice(&1.0f32.to_le_bytes());
					self.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, overlay.line_pipeline)?;
					self.cmd_push_constants(cmd, overlay.pipeline_layout, ov_stages, 0, &line_push)?;
					self.cmd_bind_vertex_buffers(
						cmd,
						0,
						&[overlay.line_vertex_buffer, overlay.instance_buffer],
						&[0, 0],
					)?;
					self.cmd_draw(cmd, overlay.line_vertex_count, 1, 0, 0)?;
				}
				self
					.logical
					.rendering_commands
					.end(&self.logical.handle, cmd)?;
			}
		}
		let (final_src_stage, final_src_access, final_old_layout) = if color_in_general {
			(
				vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT,
				vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
				vk::ImageLayout::GENERAL,
			)
		} else {
			(
				vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT,
				vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT,
				vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
			)
		};
		if frame.color_readback {
			// 10. barrier: color attachment (or TAA storage output) → TRANSFER_SRC for host readback
			let to_transfer = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(final_src_stage)
				.set_src_access_mask(final_src_access)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
				.set_old_layout(final_old_layout)
				.set_new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
				.set_image(color_image)
				.set_subresource_range(color_range);
			unsafe {
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new())
							.set_image_memory_barriers(std::slice::from_ref(&to_transfer))
							.map_err(Error::from)?,
					)
					.map_err(Error::from)?
			};
			// 11. copy color image to host-visible readback buffer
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
				self.cmd_copy_image_to_buffer(
					cmd,
					color_image,
					vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
					readback_buf,
					&[copy],
				)
			}?;
			// 12. barrier: TRANSFER_SRC → SHADER_READ_ONLY for future Presenter blit
			let to_sampled = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
				.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
				.set_image(color_image)
				.set_subresource_range(color_range);
			unsafe {
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new())
							.set_image_memory_barriers(std::slice::from_ref(&to_sampled))
							.map_err(Error::from)?,
					)
					.map_err(Error::from)?
			};
		} else {
			// Interactive GPU-only viewport: transition directly for UI presentation
			// without copying the full framebuffer back to host memory.
			let to_sampled = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(final_src_stage)
				.set_src_access_mask(final_src_access)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_old_layout(final_old_layout)
				.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
				.set_image(color_image)
				.set_subresource_range(color_range);
			unsafe {
				self
					.logical
					.sync_commands
					.pipeline_barrier(
						&self.logical.handle,
						cmd,
						&(vk::DependencyInfo::new())
							.set_image_memory_barriers(std::slice::from_ref(&to_sampled))
							.map_err(Error::from)?,
					)
					.map_err(Error::from)?
			};
		}
		if let Some(vel) = frame.velocity {
			self.record_scene_motion_snapshots(cmd, vel, vertex_buffers)?;
		}
		Ok(())
	}

	/// Record compositor compute work in the family used for presentation submission.
	pub(in crate::runtime) fn record_presentation_commands(
		&self,
		record: impl FnOnce(vk::CommandBuffer) -> Result<()>,
	) -> Result<RecordedCommandBuffer> {
		let family = self
			.physical
			.graphics_queue_family
			.ok_or_else(|| Error::missing_capability("no graphics queue is enabled"))?;
		let mut slot = self
			.logical
			.graphics_command_pool
			.lock()
			.unwrap_or_else(|p| p.into_inner());
		if slot.is_none() {
			*slot = Some(CommandPool::new(
				&self.logical.handle,
				family,
				CommandPoolKind::Graphics,
			)?);
		}
		slot
			.as_mut()
			.expect("graphics command pool initialized")
			.record_custom(&self.logical.handle, record)
	}

	pub(in crate::runtime) fn record_compute_commands(
		&self,
		record: impl FnOnce(vk::CommandBuffer) -> Result<()>,
	) -> Result<RecordedCommandBuffer> {
		let mut command_pool = match self.logical.command_pool.lock() {
			Ok(command_pool) => command_pool,
			Err(poisoned) => poisoned.into_inner(),
		};
		command_pool.record_custom(&self.logical.handle, record)
	}

	#[cfg(feature = "video")]
	pub(in crate::runtime) fn record_video_decode(
		&self,
		record: impl FnOnce(vk::CommandBuffer) -> Result<()>,
	) -> Result<RecordedCommandBuffer> {
		let family = self
			.physical
			.video
			.decode_queue_family
			.ok_or_else(|| Error::missing_capability("no Vulkan Video decode queue is enabled"))?;
		let mut slot = match self.logical.video_decode_command_pool.lock() {
			Ok(slot) => slot,
			Err(poisoned) => poisoned.into_inner(),
		};
		if slot.is_none() {
			*slot = Some(CommandPool::new(
				&self.logical.handle,
				family,
				CommandPoolKind::VideoDecode,
			)?);
		}
		slot
			.as_mut()
			.expect("video decode command pool was initialized")
			.record_custom(&self.logical.handle, record)
	}

	#[cfg(feature = "video")]
	pub(in crate::runtime) fn record_video_encode(
		&self,
		record: impl FnOnce(vk::CommandBuffer) -> Result<()>,
	) -> Result<RecordedCommandBuffer> {
		let family = self
			.physical
			.video
			.encode_queue_family
			.ok_or_else(|| Error::missing_capability("no Vulkan Video encode queue is enabled"))?;
		let mut slot = match self.logical.video_encode_command_pool.lock() {
			Ok(slot) => slot,
			Err(poisoned) => poisoned.into_inner(),
		};
		if slot.is_none() {
			*slot = Some(CommandPool::new(
				&self.logical.handle,
				family,
				CommandPoolKind::VideoEncode,
			)?);
		}
		slot
			.as_mut()
			.expect("video encode command pool was initialized")
			.record_custom(&self.logical.handle, record)
	}

	/// Queue-family index a command pool kind records for; the resolved
	/// family drives both recording and queue selection at submission.
	pub(in crate::runtime) fn family_for_pool_kind(&self, kind: CommandPoolKind) -> Result<u32> {
		let physical = &self.physical;
		match kind {
			CommandPoolKind::Compute => Ok(physical.compute_queue_family),
			CommandPoolKind::Graphics => physical
				.graphics_queue_family
				.ok_or_else(|| Error::missing_capability("no Vulkan graphics queue is enabled")),
			CommandPoolKind::Transfer => physical
				.transfer_queue_family
				.filter(|family| *family != physical.compute_queue_family)
				.ok_or_else(|| Error::missing_capability("no dedicated Vulkan transfer queue is enabled")),
			CommandPoolKind::VideoDecode => physical
				.video
				.decode_queue_family
				.ok_or_else(|| Error::missing_capability("no Vulkan Video decode queue is enabled")),
			CommandPoolKind::VideoEncode => physical
				.video
				.encode_queue_family
				.ok_or_else(|| Error::missing_capability("no Vulkan Video encode queue is enabled")),
		}
	}

	/// Run `record` against the command pool serving `family`, lazily
	/// creating the pool for enabled non-compute families on first use.
	fn with_pool_for_family<R>(
		&self,
		family: u32,
		record: impl FnOnce(&mut CommandPool) -> Result<R>,
	) -> Result<R> {
		let physical = &self.physical;
		if family == physical.compute_queue_family {
			let mut pool = self
				.logical
				.command_pool
				.lock()
				.unwrap_or_else(|poisoned| poisoned.into_inner());
			return record(&mut pool);
		}
		let (slot, kind) = if physical.transfer_queue_family == Some(family) {
			(
				&self.logical.transfer_command_pool,
				CommandPoolKind::Transfer,
			)
		} else if physical.graphics_queue_family == Some(family) {
			(
				&self.logical.graphics_command_pool,
				CommandPoolKind::Graphics,
			)
		} else if physical.video.decode_queue_family == Some(family) {
			(
				&self.logical.video_decode_command_pool,
				CommandPoolKind::VideoDecode,
			)
		} else if physical.video.encode_queue_family == Some(family) {
			(
				&self.logical.video_encode_command_pool,
				CommandPoolKind::VideoEncode,
			)
		} else {
			return Err(Error::missing_capability(format!(
				"no queue or command pool is enabled for queue family {family}"
			)));
		};
		let mut slot = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
		if slot.is_none() {
			*slot = Some(CommandPool::new(&self.logical.handle, family, kind)?);
		}
		record(slot.as_mut().expect("command pool was initialized"))
	}

	/// Record `graph`'s node range `nodes` on the queue family the range
	/// resolves to. Every node in the range must share one resolved family;
	/// queue-run splitting is the caller's contract.
	fn record_graph_range(
		self: &Arc<Self>,
		graph: &ExecutableGraph,
		nodes: std::ops::Range<usize>,
		timing: Option<TimestampPair>,
		reusable_device: Option<Arc<Device>>,
	) -> Result<RecordedCommandBuffer> {
		let family = graph
			.node_families()
			.get(nodes.start)
			.copied()
			.ok_or_else(|| Error::invalid_argument("execution graph range is empty"))?;
		self.with_pool_for_family(family, |pool| {
			pool.record_compute_graph(
				self,
				&self.logical.pipelines,
				self.logical.descriptors.set(),
				graph,
				nodes.clone(),
				timing.clone(),
				reusable_device.clone(),
			)
		})
	}

	pub(in crate::runtime) fn record_fresh_graph_range(
		self: &Arc<Self>,
		graph: &ExecutableGraph,
		nodes: std::ops::Range<usize>,
		timed: bool,
	) -> Result<RecordedCommandBuffer> {
		let timing = if timed {
			let family = graph
				.node_families()
				.get(nodes.start)
				.copied()
				.ok_or_else(|| Error::invalid_argument("execution graph range is empty"))?;
			Some(self.timestamp_pair_for(family)?)
		} else {
			None
		};
		self.record_graph_range(graph, nodes, timing, None)
	}

	pub(in crate::runtime) fn record_compute_graph(
		self: &Arc<Self>,
		graph: &ExecutableGraph,
	) -> Result<RecordedCommandBuffer> {
		self.record_graph_range(graph, 0..graph.nodes().len(), None, None)
	}

	pub(in crate::runtime) fn record_reusable_compute_graph(
		self: &Arc<Self>,
		graph: &ExecutableGraph,
	) -> Result<ReusableCommandBuffer> {
		let command =
			self.record_graph_range(graph, 0..graph.nodes().len(), None, Some(self.clone()))?;
		command.reusable().ok_or_else(|| {
			Error::backend_failure(
				"Vulkan",
				"reusable command-buffer recording",
				std::io::Error::other("recording did not retain reusable ownership"),
			)
		})
	}

	/// Record one queue run of a mixed-family graph as a reusable command.
	/// The range's resolved family selects the pool and, at submission,
	/// the queue.
	pub(in crate::runtime) fn record_reusable_graph_range(
		self: &Arc<Self>,
		graph: &ExecutableGraph,
		nodes: std::ops::Range<usize>,
	) -> Result<ReusableCommandBuffer> {
		let command = self.record_graph_range(graph, nodes, None, Some(self.clone()))?;
		command.reusable().ok_or_else(|| {
			Error::backend_failure(
				"Vulkan",
				"reusable command-buffer recording",
				std::io::Error::other("recording did not retain reusable ownership"),
			)
		})
	}

	/// Create a fresh timestamp pair against this device's compute queue
	/// timestamp capability.
	pub(in crate::runtime) fn new_timestamp_pair(self: &Arc<Self>) -> Result<TimestampPair> {
		self.timestamp_pair_for(self.physical.compute_queue_family)
	}

	/// Create a timestamp pair for a specific queue family. Families
	/// advertising zero timestamp-valid bits cannot bracket timing.
	pub(in crate::runtime) fn timestamp_pair_for(
		self: &Arc<Self>,
		family: u32,
	) -> Result<TimestampPair> {
		let valid_bits = self.physical.timestamp_valid_bits(family);
		if valid_bits == 0 {
			return Err(Error::missing_capability(format!(
				"queue family {family} reports no timestamp support"
			)));
		}
		TimestampPair::new(self, self.logical.timestamp_period_ns, valid_bits)
	}

	pub(in crate::runtime) fn record_timed_compute_graph(
		self: &Arc<Self>,
		graph: &ExecutableGraph,
	) -> Result<RecordedCommandBuffer> {
		let timing = self.new_timestamp_pair()?;
		self.record_timed_compute_graph_with(graph, timing)
	}

	/// Record a timed compute graph using a caller-owned timestamp pair. A
	/// reusable named device timer shares one pair across submissions.
	pub(in crate::runtime) fn record_timed_compute_graph_with(
		self: &Arc<Self>,
		graph: &ExecutableGraph,
		timing: TimestampPair,
	) -> Result<RecordedCommandBuffer> {
		self.record_graph_range(graph, 0..graph.nodes().len(), Some(timing), None)
	}

	pub(in crate::runtime) fn time_reusable_command(
		self: &Arc<Self>,
		command: RecordedCommandBuffer,
	) -> Result<RecordedCommandBuffer> {
		let timing = self.timestamp_pair_for(self.family_for_pool_kind(command.pool_kind())?)?;
		self.time_reusable_command_with(command, timing)
	}

	/// Wrap a reusable command in begin/end timestamp brackets using a
	/// caller-owned pair. The bracket commands record in the same queue
	/// family as the command they wrap — a submission's bracket buffers
	/// must share its queue.
	pub(in crate::runtime) fn time_reusable_command_with(
		self: &Arc<Self>,
		command: RecordedCommandBuffer,
		timing: TimestampPair,
	) -> Result<RecordedCommandBuffer> {
		let family = self.family_for_pool_kind(command.pool_kind())?;
		self.with_pool_for_family(family, |pool| {
			let before = pool.record_custom(self.raw(), |buffer| timing.record_begin(buffer))?;
			let after = match pool.record_custom(self.raw(), |buffer| timing.record_end(buffer)) {
				Ok(after) => after,
				Err(error) => {
					pool.free_handle(self.raw(), before.raw());
					return Err(error);
				}
			};
			Ok(command.with_timing_brackets(before, after, timing))
		})
	}
}

/// Exact timeline dependency wait edge for [`Device::submit_with_waits`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::runtime) struct TimelineWait {
	pub epoch: u64,
	pub stage_mask: vk::PipelineStageFlags2,
}

impl Device {
	pub(in crate::runtime) fn submit(
		&self,
		command: &RecordedCommandBuffer,
		epoch: u64,
	) -> Result<()> {
		if epoch > 1 {
			let prev = [TimelineWait {
				epoch: epoch.saturating_sub(1),
				stage_mask: vk::PipelineStageFlags2::from_raw(
					vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT.as_raw(),
				),
			}];
			self.submit_with_waits(command, epoch, &prev)
		} else {
			self.submit_with_waits(command, epoch, &[])
		}
	}

	/// Submit `command` signaling `epoch` after only the exact `waits` timeline
	/// dependencies complete — replacing the global `epoch - 1` `ALL_COMMANDS_BIT`
	/// serialization stall for independent async compute/transfer work.
	pub(in crate::runtime) fn submit_with_waits(
		&self,
		command: &RecordedCommandBuffer,
		epoch: u64,
		waits: &[TimelineWait],
	) -> Result<()> {
		let command_infos = command
			.submission_handles()
			.into_iter()
			.map(|handle| vk::CommandBufferSubmitInfo::new().set_command_buffer(handle))
			.collect::<Vec<_>>();
		let signal_infos = [vk::SemaphoreSubmitInfo::new()
			.set_semaphore(self.logical.timeline.raw())
			.set_value(epoch)
			.set_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)];
		let wait_infos: Vec<vk::SemaphoreSubmitInfo> = waits
			.iter()
			.filter(|w| w.epoch > 0)
			.map(|w| {
				vk::SemaphoreSubmitInfo::new()
					.set_semaphore(self.logical.timeline.raw())
					.set_value(w.epoch)
					.set_stage_mask(w.stage_mask)
			})
			.collect();
		let submit_infos = [vk::SubmitInfo2::new()
			.set_wait_semaphore_infos(&wait_infos)
			.map_err(Error::from)?
			.set_command_buffer_infos(&command_infos)
			.map_err(Error::from)?
			.set_signal_semaphore_infos(&signal_infos)
			.map_err(Error::from)?];
		let queue = match command.pool_kind() {
			CommandPoolKind::Compute => self.logical.compute_queue,
			CommandPoolKind::Graphics => *self
				.logical
				.graphics_queue
				.as_ref()
				.ok_or_else(|| Error::missing_capability("no Vulkan graphics queue is enabled"))?,
			CommandPoolKind::Transfer => *self.logical.transfer_queue.as_ref().ok_or_else(|| {
				Error::missing_capability("no dedicated Vulkan transfer queue is enabled")
			})?,
			CommandPoolKind::VideoDecode => *self
				.logical
				.video_decode_queue
				.as_ref()
				.ok_or_else(|| Error::missing_capability("no Vulkan Video decode queue is enabled"))?,
			CommandPoolKind::VideoEncode => *self
				.logical
				.video_encode_queue
				.as_ref()
				.ok_or_else(|| Error::missing_capability("no Vulkan Video encode queue is enabled"))?,
		};

		// SAFETY: synchronization2 and timeline semaphores were enabled; the recorded
		// primary command buffer belongs to the selected queue family and is not pending.
		// The previous signal's first scope covers every earlier runtime submission;
		// this submission waits on that exact timeline value at ALL_COMMANDS,
		// making writes to any Matrix input buffer available and visible before its
		// consumer dispatch. Buffer/image ownership transfers remain the recording
		// path's responsibility when queue families differ. Recorded commands retain
		// their resources until the signaled epoch is retired. The new signal uses the
		// next strictly increasing value.
		unsafe { self.queue_submit2(queue, &submit_infos, vk::Fence::default()) }
			.map_err(|source| Error::backend_failure("Vulkan", "queue submission", source))
	}

	/// Record `count` independent primary command buffers in parallel across
	/// OA's Foreground P-core worker pool, checking out an exclusive per-worker
	/// `VkCommandPool` for each concurrent worker so Vulkan command recording
	/// scales with zero pool lock contention.
	#[allow(dead_code)]
	pub(in crate::runtime) fn record_parallel_custom<F>(
		&self,
		kind: CommandPoolKind,
		count: usize,
		record_fn: F,
	) -> Result<Vec<RecordedCommandBuffer>>
	where
		F: Fn(usize, vk::CommandBuffer) -> Result<()> + Sync,
	{
		if count == 0 {
			return Ok(Vec::new());
		}
		let queue_family = match kind {
			CommandPoolKind::Compute => self.physical.compute_queue_family,
			CommandPoolKind::Graphics => self.physical.graphics_queue_family.ok_or_else(|| {
				Error::missing_capability("parallel graphics recording requires a graphics queue")
			})?,
			CommandPoolKind::Transfer => self
				.physical
				.transfer_queue_family
				.unwrap_or(self.physical.compute_queue_family),
			CommandPoolKind::VideoDecode | CommandPoolKind::VideoEncode => {
				return Err(Error::invalid_argument(
					"parallel recording supports Compute, Graphics, and Transfer queues",
				));
			}
		};
		let mut results: Vec<Option<Result<RecordedCommandBuffer>>> =
			(0..count).map(|_| None).collect();
		crate::runtime::scheduler::TaskScheduler::shared().parallel_for_slice_mut(
			crate::runtime::scheduler::TaskClass::Foreground,
			&mut results,
			1,
			|idx, slot| {
				let res = (|| {
					let pool =
						self
							.logical
							.worker_command_pools
							.checkout(&self.logical.handle, queue_family, kind)?;
					let recorded = logical::command::CommandPool::record_custom_in_worker_pool(
						&pool,
						&self.logical.handle,
						|cmd| record_fn(idx, cmd),
					);
					self
						.logical
						.worker_command_pools
						.checkin(queue_family, kind, pool);
					recorded
				})();
				*slot = Some(res);
			},
		);
		let mut out = Vec::with_capacity(count);
		for slot in results {
			match slot {
				Some(Ok(cmd)) => out.push(cmd),
				Some(Err(err)) => {
					for prev in out {
						self.free(prev);
					}
					return Err(err);
				}
				None => {
					for prev in out {
						self.free(prev);
					}
					return Err(Error::internal("parallel command recording slot missing"));
				}
			}
		}
		Ok(out)
	}

	/// Submit multiple primary command buffers (e.g. recorded concurrently via
	/// [`Self::record_parallel_custom`]) in one atomic `vkQueueSubmit2` batch,
	/// waiting on `waits` and signaling `epoch` once all command buffers finish.
	#[allow(dead_code)]
	pub(in crate::runtime) fn submit_batch_with_waits(
		&self,
		commands: &[&RecordedCommandBuffer],
		epoch: u64,
		waits: &[TimelineWait],
	) -> Result<()> {
		let Some(first) = commands.first() else {
			return Err(Error::invalid_argument(
				"submit_batch_with_waits requires at least one command buffer",
			));
		};
		let kind = first.pool_kind();
		let mut command_infos = Vec::with_capacity(commands.len());
		for command in commands {
			if command.pool_kind() != kind {
				return Err(Error::invalid_argument(
					"submit_batch_with_waits requires all command buffers to share one queue kind",
				));
			}
			for handle in command.submission_handles() {
				command_infos.push(vk::CommandBufferSubmitInfo::new().set_command_buffer(handle));
			}
		}
		let signal_infos = [vk::SemaphoreSubmitInfo::new()
			.set_semaphore(self.logical.timeline.raw())
			.set_value(epoch)
			.set_stage_mask(vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT)];
		let wait_infos: Vec<vk::SemaphoreSubmitInfo> = waits
			.iter()
			.filter(|w| w.epoch > 0)
			.map(|w| {
				vk::SemaphoreSubmitInfo::new()
					.set_semaphore(self.logical.timeline.raw())
					.set_value(w.epoch)
					.set_stage_mask(w.stage_mask)
			})
			.collect();
		let submit = if wait_infos.is_empty() {
			vk::SubmitInfo2::new()
				.set_command_buffer_infos(&command_infos)
				.map_err(Error::from)?
				.set_signal_semaphore_infos(&signal_infos)
				.map_err(Error::from)?
		} else {
			vk::SubmitInfo2::new()
				.set_wait_semaphore_infos(&wait_infos)
				.map_err(Error::from)?
				.set_command_buffer_infos(&command_infos)
				.map_err(Error::from)?
				.set_signal_semaphore_infos(&signal_infos)
				.map_err(Error::from)?
		};
		let submit_infos = [submit];
		let queue = match kind {
			CommandPoolKind::Compute => self.logical.compute_queue,
			CommandPoolKind::Graphics => self.logical.graphics_queue.ok_or_else(|| {
				Error::missing_capability("graphics submission requires a graphics queue")
			})?,
			CommandPoolKind::Transfer => self
				.logical
				.transfer_queue
				.unwrap_or(self.logical.compute_queue),
			CommandPoolKind::VideoDecode => self.logical.video_decode_queue.ok_or_else(|| {
				Error::missing_capability("video decode submission requires a video decode queue")
			})?,
			CommandPoolKind::VideoEncode => self.logical.video_encode_queue.ok_or_else(|| {
				Error::missing_capability("video encode submission requires a video encode queue")
			})?,
		};
		// SAFETY: synchronization2 and timeline semaphores are enabled; all
		// primary command buffers belong to `kind`'s queue family and remain
		// live until `epoch` retires.
		unsafe { self.queue_submit2(queue, &submit_infos, vk::Fence::default()) }
			.map_err(|source| Error::backend_failure("Vulkan", "batch queue submission", source))
	}

	pub(in crate::runtime) fn free(&self, mut command: RecordedCommandBuffer) {
		if let Some(pair) = command.take_brackets() {
			for bracket in *pair {
				self.free(bracket);
			}
		}
		// Drop reusable ownership before taking the pool lock. Its final owner frees
		// the shared handle through this same mutex.
		let Some((handle, pool, worker_pool, _bounded_sets)) = command.into_owned_handle() else {
			return;
		};
		if let Some(worker_pool) = worker_pool {
			let mut guard = match worker_pool.lock() {
				Ok(guard) => guard,
				Err(poisoned) => poisoned.into_inner(),
			};
			guard.free_handle(&self.logical.handle, handle);
			return;
		}
		self.free_command_buffer_handle(handle, pool);
	}

	pub(super) fn free_command_buffer_handle(
		&self,
		handle: vk::CommandBuffer,
		pool: CommandPoolKind,
	) {
		match pool {
			CommandPoolKind::Compute => {
				let mut command_pool = match self.logical.command_pool.lock() {
					Ok(command_pool) => command_pool,
					Err(poisoned) => poisoned.into_inner(),
				};
				command_pool.free_handle(&self.logical.handle, handle);
			}
			CommandPoolKind::Graphics => {
				let mut slot = match self.logical.graphics_command_pool.lock() {
					Ok(pool) => pool,
					Err(poisoned) => poisoned.into_inner(),
				};
				if let Some(command_pool) = slot.as_mut() {
					command_pool.free_handle(&self.logical.handle, handle);
				}
			}
			CommandPoolKind::Transfer => {
				let mut slot = match self.logical.transfer_command_pool.lock() {
					Ok(pool) => pool,
					Err(poisoned) => poisoned.into_inner(),
				};
				if let Some(command_pool) = slot.as_mut() {
					command_pool.free_handle(&self.logical.handle, handle);
				}
			}
			CommandPoolKind::VideoDecode => {
				let mut slot = match self.logical.video_decode_command_pool.lock() {
					Ok(slot) => slot,
					Err(poisoned) => poisoned.into_inner(),
				};
				if let Some(command_pool) = slot.as_mut() {
					command_pool.free_handle(&self.logical.handle, handle);
				}
			}
			CommandPoolKind::VideoEncode => {
				let mut slot = match self.logical.video_encode_command_pool.lock() {
					Ok(slot) => slot,
					Err(poisoned) => poisoned.into_inner(),
				};
				if let Some(command_pool) = slot.as_mut() {
					command_pool.free_handle(&self.logical.handle, handle);
				}
			}
		}
	}

	pub(in crate::runtime) fn is_complete(&self, epoch: u64) -> Result<bool> {
		self
			.logical
			.timeline
			.is_complete(&self.logical.handle, epoch)
	}

	pub(in crate::runtime) fn wait(&self, epoch: u64) -> Result<()> {
		self.logical.timeline.wait(&self.logical.handle, epoch)
	}

	/// Host NUMA node attached to this GPU's PCIe root complex, when discovered
	/// via `VK_EXT_pci_bus_info` + Linux sysfs.
	pub(in crate::runtime) fn pcie_numa_node(&self) -> Option<u32> {
		self.physical.pcie_numa_node
	}

	/// Optional PCIe `(domain, bus, device, function)` from `VK_EXT_pci_bus_info`.
	#[allow(dead_code)]
	pub(in crate::runtime) fn pcie_bus_info(&self) -> Option<[u32; 4]> {
		self.physical.pcie_bus_info
	}

	/// Current completed value of this device's Vulkan timeline semaphore.
	#[allow(dead_code)]
	pub(in crate::runtime) fn host_timeline_value(&self) -> Result<u64> {
		self.logical.timeline.current_value(&self.logical.handle)
	}

	/// Signal `value` directly from the host CPU (`vkSignalSemaphore`), waking
	/// any GPU queue batch waiting on `value` without main-thread polling.
	#[allow(dead_code)]
	pub(in crate::runtime) fn signal_host_timeline(&self, value: u64) -> Result<()> {
		self.logical.timeline.signal(&self.logical.handle, value)
	}

	/// Wait on `value` from a host worker, entering a Foreground standby
	/// oversubscription scope so P-cores remain saturated while blocked on GPU
	/// completion.
	#[allow(dead_code)]
	pub(in crate::runtime) fn wait_host_timeline(&self, value: u64) -> Result<()> {
		let _over = crate::runtime::scheduler::TaskScheduler::shared().oversubscription_scope();
		self.logical.timeline.wait(&self.logical.handle, value)
	}

	/// Query DNA's empirical CPU-inline vs parallel/GPU placement route for
	/// `(op_name, problem_size)` backed by `.vkcache` rolling medians.
	#[allow(dead_code)]
	pub(in crate::runtime) fn choose_grain_route(
		&self,
		op_name: &str,
		problem_size: usize,
	) -> crate::runtime::dna::tuning::GrainDecision {
		let mut jit = match self.logical.jit.lock() {
			Ok(g) => g,
			Err(p) => p.into_inner(),
		};
		jit.choose_grain_route(self, op_name, problem_size)
	}

	/// Feed an observed nanosecond duration into DNA's `.vkcache`-persisted
	/// CPU/GPU grain autotuner.
	#[allow(dead_code)]
	pub(in crate::runtime) fn record_grain_timing(
		&self,
		signature: u64,
		route: crate::runtime::dna::tuning::ExecutionRoute,
		duration_ns: u64,
	) {
		let mut jit = match self.logical.jit.lock() {
			Ok(g) => g,
			Err(p) => p.into_inner(),
		};
		jit.record_grain_timing(signature, route, duration_ns);
	}

	/// Execute an operation via DNA's empirical CPU/GPU grain autotuner, timing
	/// whichever route was selected and updating the `.vkcache` rolling median.
	#[allow(dead_code)]
	pub(in crate::runtime) fn run_autotuned_grain<T>(
		&self,
		op_name: &str,
		problem_size: usize,
		inline_fn: impl FnOnce() -> T,
		accel_fn: impl FnOnce() -> T,
	) -> (crate::runtime::dna::tuning::ExecutionRoute, T) {
		let decision = self.choose_grain_route(op_name, problem_size);
		let started = std::time::Instant::now();
		let output = match decision.route {
			crate::runtime::dna::tuning::ExecutionRoute::InlineCpu => inline_fn(),
			crate::runtime::dna::tuning::ExecutionRoute::ParallelOrGpu => accel_fn(),
		};
		let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
		self.record_grain_timing(decision.signature, decision.route, elapsed_ns);
		(decision.route, output)
	}

	// ====== vk native commands ======

	/// `vkCmdDispatch` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_dispatch`.
	#[inline]
	pub(crate) unsafe fn cmd_dispatch(
		&self,
		command_buffer: vk::CommandBuffer,
		group_count_x: u32,
		group_count_y: u32,
		group_count_z: u32,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_dispatch(command_buffer, group_count_x, group_count_y, group_count_z)
		}
	}

	/// `vkCmdDispatchIndirect` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_dispatch_indirect`.
	#[inline]
	pub(crate) unsafe fn cmd_dispatch_indirect(
		&self,
		command_buffer: vk::CommandBuffer,
		buffer: vk::Buffer,
		offset: vk::DeviceSize,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_dispatch_indirect(command_buffer, buffer, offset)
		}
	}

	/// `vkCmdBindPipeline` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_bind_pipeline`.
	#[inline]
	pub(crate) unsafe fn cmd_bind_pipeline(
		&self,
		command_buffer: vk::CommandBuffer,
		pipeline_bind_point: vk::PipelineBindPoint,
		pipeline: vk::Pipeline,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_bind_pipeline(command_buffer, pipeline_bind_point, pipeline)
		}
	}

	/// `vkCmdBindDescriptorSets` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_bind_descriptor_sets`.
	#[inline]
	pub(crate) unsafe fn cmd_bind_descriptor_sets(
		&self,
		command_buffer: vk::CommandBuffer,
		pipeline_bind_point: vk::PipelineBindPoint,
		layout: vk::PipelineLayout,
		first_set: u32,
		descriptor_sets: &[vk::DescriptorSet],
		dynamic_offsets: &[u32],
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self.raw().cmd_bind_descriptor_sets(
				command_buffer,
				pipeline_bind_point,
				layout,
				first_set,
				descriptor_sets,
				dynamic_offsets,
			)
		}
	}

	/// `vkCmdPushConstants` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_push_constants`.
	#[inline]
	pub(crate) unsafe fn cmd_push_constants(
		&self,
		command_buffer: vk::CommandBuffer,
		layout: vk::PipelineLayout,
		stage_flags: vk::ShaderStageFlags,
		offset: u32,
		values: &[u8],
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_push_constants(command_buffer, layout, stage_flags, offset, values)
		}
	}

	/// `vkCmdCopyBuffer` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_copy_buffer`.
	#[inline]
	pub(crate) unsafe fn cmd_copy_buffer(
		&self,
		command_buffer: vk::CommandBuffer,
		src_buffer: vk::Buffer,
		dst_buffer: vk::Buffer,
		regions: &[vk::BufferCopy],
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_copy_buffer(command_buffer, src_buffer, dst_buffer, regions)
		}
	}

	/// `vkCmdCopyBufferToImage` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_copy_buffer_to_image`.
	#[inline]
	pub(crate) unsafe fn cmd_copy_buffer_to_image(
		&self,
		command_buffer: vk::CommandBuffer,
		src_buffer: vk::Buffer,
		dst_image: vk::Image,
		dst_image_layout: vk::ImageLayout,
		regions: &[vk::BufferImageCopy],
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self.raw().cmd_copy_buffer_to_image(
				command_buffer,
				src_buffer,
				dst_image,
				dst_image_layout,
				regions,
			)
		}
	}

	/// `vkCmdCopyImageToBuffer` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_copy_image_to_buffer`.
	#[inline]
	pub(crate) unsafe fn cmd_copy_image_to_buffer(
		&self,
		command_buffer: vk::CommandBuffer,
		src_image: vk::Image,
		src_image_layout: vk::ImageLayout,
		dst_buffer: vk::Buffer,
		regions: &[vk::BufferImageCopy],
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self.raw().cmd_copy_image_to_buffer(
				command_buffer,
				src_image,
				src_image_layout,
				dst_buffer,
				regions,
			)
		}
	}

	/// `vkCmdBlitImage` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_blit_image`.
	#[inline]
	#[allow(clippy::too_many_arguments)]
	pub(crate) unsafe fn cmd_blit_image(
		&self,
		command_buffer: vk::CommandBuffer,
		src_image: vk::Image,
		src_image_layout: vk::ImageLayout,
		dst_image: vk::Image,
		dst_image_layout: vk::ImageLayout,
		regions: &[vk::ImageBlit],
		filter: vk::Filter,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self.raw().cmd_blit_image(
				command_buffer,
				src_image,
				src_image_layout,
				dst_image,
				dst_image_layout,
				regions,
				filter,
			)
		}
	}

	/// `vkCmdFillBuffer` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_fill_buffer`.
	#[inline]
	pub(crate) unsafe fn cmd_fill_buffer(
		&self,
		command_buffer: vk::CommandBuffer,
		buffer: vk::Buffer,
		offset: vk::DeviceSize,
		size: vk::DeviceSize,
		data: u32,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_fill_buffer(command_buffer, buffer, offset, size, data)
		}
	}

	/// `vkCmdClearColorImage` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_clear_color_image`.
	#[inline]
	pub(crate) unsafe fn cmd_clear_color_image(
		&self,
		command_buffer: vk::CommandBuffer,
		image: vk::Image,
		image_layout: vk::ImageLayout,
		color: &vk::ClearColorValue,
		ranges: &[vk::ImageSubresourceRange],
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_clear_color_image(command_buffer, image, image_layout, color, ranges)
		}
	}

	/// `vkCmdPipelineBarrier2` on this device's native dispatch table.
	///
	/// Profile-agnostic callers should prefer [`Device::pipeline_barrier`],
	/// which resolves the Core/KHR spelling from the enabled command set.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_pipeline_barrier2`.
	#[inline]
	pub(crate) unsafe fn cmd_pipeline_barrier2(
		&self,
		command_buffer: vk::CommandBuffer,
		dependency_info: &vk::DependencyInfo<'_>,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_pipeline_barrier2(command_buffer, dependency_info)
		}
	}

	/// `vkCmdResetQueryPool` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_reset_query_pool`.
	#[inline]
	pub(crate) unsafe fn cmd_reset_query_pool(
		&self,
		command_buffer: vk::CommandBuffer,
		query_pool: vk::QueryPool,
		first_query: u32,
		query_count: u32,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_reset_query_pool(command_buffer, query_pool, first_query, query_count)
		}
	}

	/// `vkCmdBeginQuery` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_begin_query`.
	#[inline]
	pub(crate) unsafe fn cmd_begin_query(
		&self,
		command_buffer: vk::CommandBuffer,
		query_pool: vk::QueryPool,
		query: u32,
		flags: vk::QueryControlFlags,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_begin_query(command_buffer, query_pool, query, flags)
		}
	}

	/// `vkCmdEndQuery` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_end_query`.
	#[inline]
	pub(crate) unsafe fn cmd_end_query(
		&self,
		command_buffer: vk::CommandBuffer,
		query_pool: vk::QueryPool,
		query: u32,
	) -> std::result::Result<(), vk::CallError> {
		unsafe { self.raw().cmd_end_query(command_buffer, query_pool, query) }
	}

	/// `vkCmdSetViewport` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_set_viewport`.
	#[inline]
	pub(crate) unsafe fn cmd_set_viewport(
		&self,
		command_buffer: vk::CommandBuffer,
		first_viewport: u32,
		viewports: &[vk::Viewport],
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_set_viewport(command_buffer, first_viewport, viewports)
		}
	}

	/// `vkCmdSetScissor` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_set_scissor`.
	#[inline]
	pub(crate) unsafe fn cmd_set_scissor(
		&self,
		command_buffer: vk::CommandBuffer,
		first_scissor: u32,
		scissors: &[vk::Rect2D],
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_set_scissor(command_buffer, first_scissor, scissors)
		}
	}

	/// `vkCmdBindVertexBuffers` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_bind_vertex_buffers`.
	#[inline]
	pub(crate) unsafe fn cmd_bind_vertex_buffers(
		&self,
		command_buffer: vk::CommandBuffer,
		first_binding: u32,
		buffers: &[vk::Buffer],
		offsets: &[vk::DeviceSize],
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_bind_vertex_buffers(command_buffer, first_binding, buffers, offsets)
		}
	}

	/// `vkCmdBindIndexBuffer` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_bind_index_buffer`.
	#[inline]
	pub(crate) unsafe fn cmd_bind_index_buffer(
		&self,
		command_buffer: vk::CommandBuffer,
		buffer: vk::Buffer,
		offset: vk::DeviceSize,
		index_type: vk::IndexType,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_bind_index_buffer(command_buffer, buffer, offset, index_type)
		}
	}

	/// `vkCmdDraw` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_draw`.
	#[inline]
	pub(crate) unsafe fn cmd_draw(
		&self,
		command_buffer: vk::CommandBuffer,
		vertex_count: u32,
		instance_count: u32,
		first_vertex: u32,
		first_instance: u32,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self.raw().cmd_draw(
				command_buffer,
				vertex_count,
				instance_count,
				first_vertex,
				first_instance,
			)
		}
	}

	/// `vkCmdDrawIndexed` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_draw_indexed`.
	#[inline]
	pub(crate) unsafe fn cmd_draw_indexed(
		&self,
		command_buffer: vk::CommandBuffer,
		index_count: u32,
		instance_count: u32,
		first_index: u32,
		vertex_offset: i32,
		first_instance: u32,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self.raw().cmd_draw_indexed(
				command_buffer,
				index_count,
				instance_count,
				first_index,
				vertex_offset,
				first_instance,
			)
		}
	}

	/// `vkCmdDrawIndexedIndirectCount` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_draw_indexed_indirect_count`.
	#[inline]
	#[allow(clippy::too_many_arguments)]
	pub(crate) unsafe fn cmd_draw_indexed_indirect_count(
		&self,
		command_buffer: vk::CommandBuffer,
		buffer: vk::Buffer,
		offset: vk::DeviceSize,
		count_buffer: vk::Buffer,
		count_buffer_offset: vk::DeviceSize,
		max_draw_count: u32,
		stride: u32,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self.raw().cmd_draw_indexed_indirect_count(
				command_buffer,
				buffer,
				offset,
				count_buffer,
				count_buffer_offset,
				max_draw_count,
				stride,
			)
		}
	}

	/// `vkCmdBeginVideoCodingKHR` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_begin_video_coding_khr`.
	#[inline]
	pub(crate) unsafe fn cmd_begin_video_coding_khr(
		&self,
		command_buffer: vk::CommandBuffer,
		p_begin_info: *const vk::VideoBeginCodingInfoKHR<'_>,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_begin_video_coding_khr(command_buffer, p_begin_info)
		}
	}

	/// `vkCmdDecodeVideoKHR` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_decode_video_khr`.
	#[inline]
	pub(crate) unsafe fn cmd_decode_video_khr(
		&self,
		command_buffer: vk::CommandBuffer,
		p_decode_info: *const vk::VideoDecodeInfoKHR<'_>,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_decode_video_khr(command_buffer, p_decode_info)
		}
	}

	/// `vkCmdEncodeVideoKHR` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_encode_video_khr`.
	#[inline]
	pub(crate) unsafe fn cmd_encode_video_khr(
		&self,
		command_buffer: vk::CommandBuffer,
		p_encode_info: *const vk::VideoEncodeInfoKHR<'_>,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_encode_video_khr(command_buffer, p_encode_info)
		}
	}

	/// `vkCmdControlVideoCodingKHR` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_control_video_coding_khr`.
	#[inline]
	pub(crate) unsafe fn cmd_control_video_coding_khr(
		&self,
		command_buffer: vk::CommandBuffer,
		p_coding_control_info: *const vk::VideoCodingControlInfoKHR<'_>,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_control_video_coding_khr(command_buffer, p_coding_control_info)
		}
	}

	/// `vkCmdEndVideoCodingKHR` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::cmd_end_video_coding_khr`.
	#[inline]
	pub(crate) unsafe fn cmd_end_video_coding_khr(
		&self,
		command_buffer: vk::CommandBuffer,
		p_end_coding_info: *const vk::VideoEndCodingInfoKHR<'_>,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.cmd_end_video_coding_khr(command_buffer, p_end_coding_info)
		}
	}

	/// `vkQueuePresentKHR` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::queue_present_khr`.
	#[inline]
	pub(crate) unsafe fn queue_present_khr(
		&self,
		queue: vk::Queue,
		p_present_info: *const vk::PresentInfoKHR<'_>,
	) -> std::result::Result<vk::Result, vk::CallError> {
		unsafe { self.raw().queue_present_khr(queue, p_present_info) }
	}

	/// `vkAcquireNextImageKHR` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::acquire_next_image_khr`.
	#[inline]
	pub(crate) unsafe fn acquire_next_image_khr(
		&self,
		swapchain: vk::SwapchainKHR,
		timeout: u64,
		semaphore: vk::Semaphore,
		fence: vk::Fence,
		p_image_index: *mut u32,
	) -> std::result::Result<vk::Result, vk::CallError> {
		unsafe {
			self
				.raw()
				.acquire_next_image_khr(swapchain, timeout, semaphore, fence, p_image_index)
		}
	}

	/// `vkWaitForFences` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::wait_for_fences`.
	#[inline]
	pub(crate) unsafe fn wait_for_fences(
		&self,
		fences: &[vk::Fence],
		wait_all: bool,
		timeout_ns: u64,
	) -> std::result::Result<bool, vk::CallError> {
		unsafe { self.raw().wait_for_fences(fences, wait_all, timeout_ns) }
	}

	/// `vkResetFences` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::reset_fences`.
	#[inline]
	pub(crate) unsafe fn reset_fences(
		&self,
		fences: &[vk::Fence],
	) -> std::result::Result<(), vk::CallError> {
		unsafe { self.raw().reset_fences(fences) }
	}

	/// `vkDeviceWaitIdle` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::device_wait_idle`.
	#[inline]
	pub(crate) unsafe fn device_wait_idle(&self) -> std::result::Result<(), vk::CallError> {
		unsafe { self.raw().device_wait_idle() }
	}

	/// `vkGetQueryPoolResults` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::get_query_pool_results`.
	#[inline]
	pub(crate) unsafe fn get_query_pool_results(
		&self,
		query_pool: vk::QueryPool,
		first_query: u32,
		query_count: u32,
		data: &mut [u8],
		stride: vk::DeviceSize,
		flags: vk::QueryResultFlags,
	) -> std::result::Result<vk::Result, vk::CallError> {
		unsafe {
			self
				.raw()
				.get_query_pool_results(query_pool, first_query, query_count, data, stride, flags)
		}
	}

	/// `vkGetVideoSessionMemoryRequirementsKHR` on this device's native
	/// dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to
	/// `vk::Device::get_video_session_memory_requirements_khr`.
	#[inline]
	pub(crate) unsafe fn get_video_session_memory_requirements_khr(
		&self,
		video_session: vk::VideoSessionKHR,
		p_memory_requirements_count: *mut u32,
		p_memory_requirements: *mut vk::VideoSessionMemoryRequirementsKHR<'_>,
	) -> std::result::Result<vk::Result, vk::CallError> {
		unsafe {
			self.raw().get_video_session_memory_requirements_khr(
				video_session,
				p_memory_requirements_count,
				p_memory_requirements,
			)
		}
	}

	/// `vkGetEncodedVideoSessionParametersKHR` on this device's native
	/// dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to
	/// `vk::Device::get_encoded_video_session_parameters_khr`.
	#[inline]
	pub(crate) unsafe fn get_encoded_video_session_parameters_khr(
		&self,
		p_video_session_parameters_info: *const vk::VideoEncodeSessionParametersGetInfoKHR<'_>,
		p_feedback_info: *mut vk::VideoEncodeSessionParametersFeedbackInfoKHR<'_>,
		p_data_size: *mut usize,
		p_data: *mut std::ffi::c_void,
	) -> std::result::Result<vk::Result, vk::CallError> {
		unsafe {
			self.raw().get_encoded_video_session_parameters_khr(
				p_video_session_parameters_info,
				p_feedback_info,
				p_data_size,
				p_data,
			)
		}
	}

	/// `vkCreateImageView` on this device's native dispatch table. Returned
	/// handles are owned and destroyed by the caller's existing OA wrapper.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::create_image_view`.
	#[inline]
	pub(crate) unsafe fn create_image_view(
		&self,
		create_info: &vk::ImageViewCreateInfo<'_>,
		allocator: Option<&vk::AllocationCallbacks>,
	) -> std::result::Result<vk::ImageView, vk::CallError> {
		unsafe { self.raw().create_image_view(create_info, allocator) }
	}

	/// `vkDestroyImageView` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::destroy_image_view`;
	/// the caller owns the destroyed handle's lifetime.
	#[inline]
	pub(crate) unsafe fn destroy_image_view(
		&self,
		image_view: vk::ImageView,
		allocator: Option<&vk::AllocationCallbacks>,
	) -> std::result::Result<(), vk::CallError> {
		unsafe { self.raw().destroy_image_view(image_view, allocator) }
	}

	/// `vkCreateSemaphore` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::create_semaphore`.
	#[inline]
	pub(crate) unsafe fn create_semaphore(
		&self,
		create_info: &vk::SemaphoreCreateInfo<'_>,
		allocator: Option<&vk::AllocationCallbacks>,
	) -> std::result::Result<vk::Semaphore, vk::CallError> {
		unsafe { self.raw().create_semaphore(create_info, allocator) }
	}

	/// `vkDestroySemaphore` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::destroy_semaphore`.
	#[inline]
	pub(crate) unsafe fn destroy_semaphore(
		&self,
		semaphore: vk::Semaphore,
		allocator: Option<&vk::AllocationCallbacks>,
	) -> std::result::Result<(), vk::CallError> {
		unsafe { self.raw().destroy_semaphore(semaphore, allocator) }
	}

	/// `vkCreateFence` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::create_fence`.
	#[inline]
	pub(crate) unsafe fn create_fence(
		&self,
		create_info: &vk::FenceCreateInfo,
		allocator: Option<&vk::AllocationCallbacks>,
	) -> std::result::Result<vk::Fence, vk::CallError> {
		unsafe { self.raw().create_fence(create_info, allocator) }
	}

	/// `vkDestroyFence` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::destroy_fence`.
	#[inline]
	pub(crate) unsafe fn destroy_fence(
		&self,
		fence: vk::Fence,
		allocator: Option<&vk::AllocationCallbacks>,
	) -> std::result::Result<(), vk::CallError> {
		unsafe { self.raw().destroy_fence(fence, allocator) }
	}

	/// `vkCreateQueryPool` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::create_query_pool`.
	#[inline]
	pub(crate) unsafe fn create_query_pool(
		&self,
		create_info: &vk::QueryPoolCreateInfo<'_>,
		allocator: Option<&vk::AllocationCallbacks>,
	) -> std::result::Result<vk::QueryPool, vk::CallError> {
		unsafe { self.raw().create_query_pool(create_info, allocator) }
	}

	/// `vkDestroyQueryPool` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::destroy_query_pool`.
	#[inline]
	pub(crate) unsafe fn destroy_query_pool(
		&self,
		query_pool: vk::QueryPool,
		allocator: Option<&vk::AllocationCallbacks>,
	) -> std::result::Result<(), vk::CallError> {
		unsafe { self.raw().destroy_query_pool(query_pool, allocator) }
	}

	/// `vkCreateSwapchainKHR` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::create_swapchain_khr`.
	#[inline]
	pub(crate) unsafe fn create_swapchain_khr(
		&self,
		p_create_info: *const vk::SwapchainCreateInfoKHR<'_>,
		p_allocator: *const vk::AllocationCallbacks,
		p_swapchain: *mut vk::SwapchainKHR,
	) -> std::result::Result<vk::Result, vk::CallError> {
		unsafe {
			self
				.raw()
				.create_swapchain_khr(p_create_info, p_allocator, p_swapchain)
		}
	}

	/// `vkDestroySwapchainKHR` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::destroy_swapchain_khr`.
	#[inline]
	pub(crate) unsafe fn destroy_swapchain_khr(
		&self,
		swapchain: vk::SwapchainKHR,
		p_allocator: *const vk::AllocationCallbacks,
	) -> std::result::Result<(), vk::CallError> {
		unsafe { self.raw().destroy_swapchain_khr(swapchain, p_allocator) }
	}

	/// `vkCreateVideoSessionKHR` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::create_video_session_khr`.
	#[inline]
	pub(crate) unsafe fn create_video_session_khr(
		&self,
		p_create_info: *const vk::VideoSessionCreateInfoKHR<'_>,
		p_allocator: *const vk::AllocationCallbacks,
		p_video_session: *mut vk::VideoSessionKHR,
	) -> std::result::Result<vk::Result, vk::CallError> {
		unsafe {
			self
				.raw()
				.create_video_session_khr(p_create_info, p_allocator, p_video_session)
		}
	}

	/// `vkDestroyVideoSessionKHR` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to `vk::Device::destroy_video_session_khr`.
	#[inline]
	pub(crate) unsafe fn destroy_video_session_khr(
		&self,
		video_session: vk::VideoSessionKHR,
		p_allocator: *const vk::AllocationCallbacks,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.destroy_video_session_khr(video_session, p_allocator)
		}
	}

	/// `vkCreateVideoSessionParametersKHR` on this device's native dispatch
	/// table.
	///
	/// # Safety
	/// Identical valid-usage obligations to
	/// `vk::Device::create_video_session_parameters_khr`.
	#[inline]
	pub(crate) unsafe fn create_video_session_parameters_khr(
		&self,
		p_create_info: *const vk::VideoSessionParametersCreateInfoKHR<'_>,
		p_allocator: *const vk::AllocationCallbacks,
		p_video_session_parameters: *mut vk::VideoSessionParametersKHR,
	) -> std::result::Result<vk::Result, vk::CallError> {
		unsafe {
			self.raw().create_video_session_parameters_khr(
				p_create_info,
				p_allocator,
				p_video_session_parameters,
			)
		}
	}

	/// `vkDestroyVideoSessionParametersKHR` on this device's native dispatch
	/// table.
	///
	/// # Safety
	/// Identical valid-usage obligations to
	/// `vk::Device::destroy_video_session_parameters_khr`.
	#[inline]
	pub(crate) unsafe fn destroy_video_session_parameters_khr(
		&self,
		video_session_parameters: vk::VideoSessionParametersKHR,
		p_allocator: *const vk::AllocationCallbacks,
	) -> std::result::Result<(), vk::CallError> {
		unsafe {
			self
				.raw()
				.destroy_video_session_parameters_khr(video_session_parameters, p_allocator)
		}
	}

	/// `vkBindVideoSessionMemoryKHR` on this device's native dispatch table.
	///
	/// # Safety
	/// Identical valid-usage obligations to
	/// `vk::Device::bind_video_session_memory_khr`.
	#[inline]
	pub(crate) unsafe fn bind_video_session_memory_khr(
		&self,
		video_session: vk::VideoSessionKHR,
		bind_session_memory_info_count: u32,
		p_bind_session_memory_infos: *const vk::BindVideoSessionMemoryInfoKHR<'_>,
	) -> std::result::Result<vk::Result, vk::CallError> {
		unsafe {
			self.raw().bind_video_session_memory_khr(
				video_session,
				bind_session_memory_info_count,
				p_bind_session_memory_infos,
			)
		}
	}
}

pub use info::{DeviceKind, DeviceSummary};
