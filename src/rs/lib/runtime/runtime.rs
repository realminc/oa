#[cfg(feature = "crypto")]
mod pqc;

use std::sync::Arc;

use std::{cell::RefCell, marker::PhantomData, rc::Rc};

use crate::{Error, LogComponent, LogLevel, LogOptions, Matrix, Result};

#[cfg(feature = "audio")]
use super::AudioSemanticDispatch;
#[cfg(feature = "image")]
use super::ImageSemanticDispatch;
#[cfg(feature = "window")]
use super::PresentationSurface;
#[cfg(feature = "ml")]
use super::QuantSemanticDispatch;
#[cfg(feature = "crypto")]
use super::SecretBinding;
use super::{
	Buffer, BufferBinding, ClockCalibration, CommandPoolKind, ComputeDispatch, ComputePipeline,
	DeferredRetirement, Device, DevicePhysical, Event, ExecutionPlan, GraphicsPipeline, Instance,
	MeshBuffer, NativeRgbaImage, OptionalSemanticDispatch, PushConstant, RecordedCommandBuffer,
	RenderAttachment, RenderTarget, RetirementService, RetirementTicket, SceneCullDescriptors,
	SceneDrawCmd, SceneExposureDescriptors, SceneGridDraw, SceneHizDescriptors,
	SceneLightGridDescriptors, ScenePostDraw, SceneSkinningDescriptors, SceneSkinningDispatch,
	SceneTaaDescriptors, SceneTemporalDescriptors, SceneTransformDescriptors, SceneTransformDispatch,
	SecretBuffer, SecretErasure, SemanticDispatch, Storage, SurfaceDescriptorArena,
	SurfaceDescriptorLayouts, TaaHistoryTargets, TemporalHistoryTargets, TimelineWait, Timer,
	TransientAttachmentPool, TransientImageSpec, UnlitDescriptorArena, UnlitDescriptorLayouts,
	device::logical::command::RecordedBatch,
	log::{LogSelection, Logger},
	session::ExecutionSession,
};
#[cfg(feature = "video")]
use super::{
	DecodeSession, EncodeSession,
	session::{RecordedDecodeStep, RecordedEncodeStep},
};
pub use crate::runtime::types::RuntimeRequirements;

/// Policy for selecting the local device owned by an runtime.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceSelection {
	/// Select a compatible hardware device by queried resource capacity.
	#[default]
	Automatic,
	/// Select an exact physical-device ordinal, including software Vulkan CPU.
	/// Use [`Runtime::available_devices`] to discover current ordinals.
	Index(usize),
}

impl RuntimeRequirements {
	/// Require a graphics-capable queue family.
	pub fn graphics(mut self) -> Self {
		self.graphics = true;
		self
	}

	/// Require graphics and swapchain readiness.
	///
	/// The builder must also receive the window's required instance extensions.
	pub fn presentation(mut self) -> Self {
		self.graphics = true;
		self.presentation = true;
		self
	}

	/// Require support for one exact Vulkan Video decode profile.
	#[cfg(feature = "video")]
	pub fn video_decode(mut self, profile: crate::video::VideoDecodeProfile) -> Self {
		if !self.video_decode.contains(&profile) {
			self.video_decode.push(profile);
		}
		self
	}

	/// Require device support for one exact Vulkan Video encode profile.
	///
	/// This checks Vulkan capability only. OA encoder-session readiness is a
	/// separate runtime capability.
	#[cfg(feature = "video")]
	pub fn video_encode(mut self, profile: crate::video::VideoEncodeProfile) -> Self {
		if !self.video_encode.contains(&profile) {
			self.video_encode.push(profile);
		}
		self
	}
}

/// Configuration used to construct one OA execution runtime.
#[derive(Clone, Debug, Default)]
#[must_use]
pub struct RuntimeBuilder {
	device_selection: DeviceSelection,
	requirements: RuntimeRequirements,
	log_options: LogOptions,
	instance_extensions: Vec<String>,
}

impl RuntimeBuilder {
	/// Create a builder using automatic hardware-device selection.
	pub fn new() -> Self {
		Self {
			device_selection: DeviceSelection::Automatic,
			requirements: RuntimeRequirements::default(),
			log_options: LogOptions::new(),
			instance_extensions: Vec::new(),
		}
	}

	/// Require optional device services during physical-device admission.
	pub fn requirements(mut self, requirements: RuntimeRequirements) -> Self {
		self.requirements = requirements;
		self
	}

	/// Select how this runtime chooses its single local device.
	pub const fn devices(mut self, selection: DeviceSelection) -> Self {
		self.device_selection = selection;
		self
	}

	/// Configure the logging session owned by the constructed runtime.
	pub fn logging(mut self, options: LogOptions) -> Self {
		self.log_options = options;
		self
	}

	/// Require caller-selected Vulkan instance extensions.
	///
	/// This is the explicit construction seam required by a future WSI Presenter.
	/// Headless callers leave it empty. Extension names are validated before the
	/// Vulkan instance is created; no raw instance handle crosses this boundary.
	pub fn instance_extensions(
		mut self,
		extensions: impl IntoIterator<Item = impl Into<String>>,
	) -> Self {
		self.instance_extensions = extensions.into_iter().map(Into::into).collect();
		self
	}

	/// Construct the configured runtime and its execution services.
	///
	/// # Errors
	///
	/// Returns an error when the backend cannot be loaded, its required API is
	/// unavailable, the requested device does not exist or lacks OA's required
	/// capabilities, logging configuration or file creation fails, or a device
	/// service cannot be constructed.
	pub fn build(self) -> Result<Runtime> {
		Runtime::build(
			self.device_selection,
			self.requirements,
			self.log_options,
			self.instance_extensions,
		)
	}
}

/// Sole owner of OA's local execution services.
///
/// The current one-device recorder is thread-affine. `Runtime` intentionally
/// remains neither `Send` nor `Sync` until concurrent queue scheduling and
/// submission synchronization are implemented and verified.
///
/// Clones share the execution handle and persistence guard: `.vkcache`
/// persistence runs once, when the last `Runtime` clone drops, never per
/// temporary handle. A clone does not own the log-selection restore that the
/// constructing runtime performs on drop.
pub struct Runtime {
	// Restore thread-local selection before closing the logger and releasing the
	// execution handle. Rust drops fields in declaration order.
	_log_selection: LogSelection,
	logger: Logger,
	handle: RuntimeHandle,
	persistence: Rc<RuntimePersistence>,
	_not_send_sync: PhantomData<Rc<()>>,
}

impl Clone for Runtime {
	fn clone(&self) -> Self {
		Self {
			_log_selection: self._log_selection.detached(),
			logger: self.logger.clone(),
			handle: self.handle.clone(),
			persistence: self.persistence.clone(),
			_not_send_sync: PhantomData,
		}
	}
}

/// One-shot `.vkcache` persistence owner shared by every `Runtime` clone of one
/// runtime. Dropping the last clone fires the single snapshot write, matching
/// the lifetime semantics the runtime had before it became cloneable.
struct RuntimePersistence {
	handle: RuntimeHandle,
}

thread_local! {
	static DEFAULT_RUNTIME: RefCell<Option<Runtime>> = const { RefCell::new(None) };
}

pub(crate) enum CaptureAttempt<T> {
	Captured { plan: Box<ExecutionPlan>, output: T },
	Rejected { error: Error, output: T },
}

/// Runtime-owned implementation for public hardware video decoder sessions.
#[cfg(feature = "video")]
pub(crate) struct VideoDecoderBackend {
	runtime: RuntimeHandle,
	session: Arc<DecodeSession>,
	recording: Option<Vec<RecordedDecodeStep>>,
	av1_ready: Vec<Option<Event>>,
	av1_host_frames: Vec<Option<crate::video::VideoHostPlanes>>,
	vp9_ready: Vec<Option<Event>>,
	vp9_host_frames: Vec<Option<crate::video::VideoHostPlanes>>,
}

#[cfg(feature = "video")]
impl VideoDecoderBackend {
	pub(crate) fn create(
		runtime: &Runtime,
		profile: crate::video::VideoDecodeProfile,
		coded_extent: crate::video::VideoExtent,
	) -> Result<Self> {
		Self::create_on_handle(&runtime.handle, profile, coded_extent)
	}

	fn create_on_handle(
		runtime: &RuntimeHandle,
		profile: crate::video::VideoDecodeProfile,
		coded_extent: crate::video::VideoExtent,
	) -> Result<Self> {
		let device = runtime.state.borrow().device.clone();
		let capabilities = device.video_decode_capabilities(profile)?;
		let device_capabilities = device.video_device_capabilities()?;
		if !device_capabilities.supports_decode_result_status_queries() {
			return Err(Error::missing_capability(
				"the public decoder requires Vulkan Video result-status queries",
			));
		}
		let max_dpb_slots = if matches!(profile, crate::video::VideoDecodeProfile::H264 { .. }) {
			capabilities.max_dpb_slots().min(16)
		} else {
			capabilities.max_dpb_slots()
		};
		let max_active_references = capabilities
			.max_active_reference_pictures()
			.min(max_dpb_slots);
		let session = device.create_video_decode_session(
			profile,
			coded_extent,
			max_dpb_slots,
			max_active_references,
		)?;
		Ok(Self {
			runtime: runtime.clone(),
			session: Arc::new(session),
			recording: None,
			av1_ready: vec![None; max_dpb_slots as usize],
			av1_host_frames: vec![None; max_dpb_slots as usize],
			vp9_ready: vec![None; max_dpb_slots as usize],
			vp9_host_frames: vec![None; max_dpb_slots as usize],
		})
	}

	pub(crate) fn require_decode_submission(&self) -> Result<()> {
		if self.recording.is_none() {
			require_immediate_batch(&self.runtime.state.borrow())?;
		}
		self.session.validate_ownership()
	}

	fn queue_device(&self) -> Result<Arc<Device>> {
		let state = self.runtime.state.borrow();
		require_immediate_batch(&state)?;
		Ok(state.device.clone())
	}

	fn submit_native_batch(
		&self,
		frame: &crate::runtime::NativeDecodedFrame,
		commands: RecordedBatch,
	) -> Result<Event> {
		let mut state = self.runtime.state.borrow_mut();
		let start = state.next_epoch;
		match submit_recorded_batch(&mut state, commands, false) {
			Ok(event) => {
				frame.mark_consumed(&event)?;
				Ok(event)
			}
			Err(error) => {
				if state.next_epoch != start {
					// At least one ownership command may have executed without
					// its matching return. Do not reuse the decoder's DPB.
					frame.invalidate_ownership();
				}
				Err(error)
			}
		}
	}

	fn session_mut(&mut self) -> Result<&mut DecodeSession> {
		self.session.validate_ownership()?;
		Arc::get_mut(&mut self.session)
			.ok_or_else(|| Error::failed_precondition("video decode session still has pending commands"))
	}

	fn complete_decode(&self, submitted: Result<Event>) -> Result<Event> {
		let event = submitted.and_then(|event| {
			event.wait()?;
			Ok(event)
		});
		let event = event.inspect_err(|_| self.session.invalidate_ownership())?;
		self
			.session
			.verify_decode_result()
			.inspect_err(|_| self.session.invalidate_ownership())?;
		Ok(event)
	}

	fn read_decoded_picture(
		&mut self,
		device: &Arc<Device>,
		decode: RecordedCommandBuffer,
	) -> Result<(crate::video::VideoHostPlanes, Event)> {
		let mut commands = RecordedBatch::new(device);
		commands.push(decode);
		// Recording already advanced the decoder's tracked state. A
		// discarded producer cannot be followed by another decode.
		let copy = self
			.session_mut()?
			.record_decode_readback(device)
			.inspect_err(|_| self.session.invalidate_ownership())?;
		commands.push(copy);
		commands.retain(self.session.clone());
		let submitted = submit_recorded_batch(&mut self.runtime.state.borrow_mut(), commands, false);
		let completion = self.complete_decode(submitted)?;
		Ok((self.session.read_decode_yuv420()?, completion))
	}

	fn complete_native_picture(&self, mut command: RecordedCommandBuffer) -> Result<Event> {
		command.retain(self.session.clone());
		let submitted = submit_recorded(&mut self.runtime.state.borrow_mut(), command);
		self.complete_decode(submitted)
	}

	pub(crate) fn set_h264_parameters(
		&mut self,
		sps: &crate::video::H264SequenceParameterSet,
		pps: &crate::video::H264PictureParameterSet,
	) -> Result<()> {
		let coded_extent = crate::video::VideoExtent {
			width: sps.coded_width()?,
			height: sps.coded_height()?,
		};
		self.configure_coded_extent(coded_extent, |session| {
			session.set_h264_parameters(sps, pps)
		})
	}

	fn configure_coded_extent(
		&mut self,
		coded_extent: crate::video::VideoExtent,
		configure: impl FnOnce(&mut DecodeSession) -> Result<()>,
	) -> Result<()> {
		if self.session.decode_extent() == coded_extent {
			return configure(self.session_mut()?);
		}
		let mut replacement =
			Self::create_on_handle(&self.runtime, self.session.decode_profile(), coded_extent)?;
		configure(replacement.session_mut()?)?;
		replacement.recording = self.recording.take();
		*self = replacement;
		Ok(())
	}

	pub(crate) fn restart_h265(&mut self) -> Result<()> {
		self.session_mut()?.restart_h265();
		Ok(())
	}

	pub(crate) fn set_h265_parameters(
		&mut self,
		vps: &crate::video::H265VideoParameterSet,
		sps: &crate::video::H265SequenceParameterSet,
		pps: &crate::video::H265PictureParameterSet,
	) -> Result<()> {
		let coded_extent = crate::video::VideoExtent {
			width: sps.coded_width,
			height: sps.coded_height,
		};
		self.configure_coded_extent(coded_extent, |session| {
			session.set_h265_parameters(vps, sps, pps)
		})
	}

	pub(crate) fn set_av1_parameters(
		&mut self,
		sequence: &crate::video::Av1SequenceHeader,
	) -> Result<()> {
		self.session_mut()?.set_av1_parameters(sequence)
	}

	pub(crate) fn decode_h264(
		&mut self,
		coded_slice: &[u8],
		sps: &crate::video::H264SequenceParameterSet,
		pps: &crate::video::H264PictureParameterSet,
		slice: &crate::video::H264SliceHeader,
	) -> Result<crate::video::VideoHostPlanes> {
		let device = self.queue_device()?;
		self.session_mut()?.upload_bitstream(coded_slice)?;
		let command = self
			.session_mut()?
			.record_h264_picture_for_readback(&device, sps, pps, slice)?;
		Ok(self.read_decoded_picture(&device, command)?.0)
	}

	pub(crate) fn begin_decode_capture(&self) -> Result<Self> {
		let state = self.runtime.state.borrow();
		if !state.capture_active || state.secret_scope.is_some() {
			return Err(Error::failed_precondition(
				"recorded video decode requires an active Runtime capture",
			));
		}
		drop(state);
		self.session.require_capture_support()?;
		let mut backend = Self::create_on_handle(
			&self.runtime,
			self.session.decode_profile(),
			self.session.decode_extent(),
		)?;
		backend.recording = Some(Vec::new());
		Ok(backend)
	}

	pub(crate) fn finish_decode_capture(mut self) -> Result<()> {
		let steps = self
			.recording
			.take()
			.ok_or_else(|| Error::internal("video decode capture has no recording"))?;
		let mut state = self.runtime.state.borrow_mut();
		let device = state.device.clone();
		state
			.session
			.record_video_decode(&device, &self.session, steps)
	}

	fn append_decode_step(&mut self, step: RecordedDecodeStep) -> Result<()> {
		self
			.recording
			.as_mut()
			.ok_or_else(|| Error::internal("video decode capture has no recording"))?
			.push(step);
		Ok(())
	}

	fn record_coded_picture(
		&mut self,
		prepare: impl FnOnce(
			&mut DecodeSession,
		) -> Result<(super::device::logical::video::PreparedDecode, u32)>,
	) -> Result<u32> {
		let (picture, slot) = prepare(self.session_mut()?)?;
		self.append_decode_step(RecordedDecodeStep::Picture(picture))?;
		Ok(slot)
	}

	fn record_planes(&mut self, slot: u32) -> Result<crate::video::DevicePlanar> {
		let copy = self.session.retain_replay_planes(slot)?;
		let extent = copy.extent();
		let planes =
			self.allocate_decoded_planes(copy.format(), extent.width as usize, extent.height as usize)?;
		self.append_decode_step(RecordedDecodeStep::Planes(Arc::new(copy), planes.clone()))?;
		Ok(planes)
	}

	pub(crate) fn record_h264_picture(
		&mut self,
		coded_slice: &[u8],
		sps: &crate::video::H264SequenceParameterSet,
		pps: &crate::video::H264PictureParameterSet,
		slice: &crate::video::H264SliceHeader,
	) -> Result<crate::video::DevicePlanar> {
		let slot = self
			.record_coded_picture(|session| session.prepare_h264_picture(coded_slice, sps, pps, slice))?;
		self.record_planes(slot)
	}

	pub(crate) fn record_h265_picture(
		&mut self,
		coded_slice: &[u8],
		sps: &crate::video::H265SequenceParameterSet,
		pps: &crate::video::H265PictureParameterSet,
		slice: &crate::video::H265SliceHeader,
	) -> Result<crate::video::DevicePlanar> {
		let slot = self
			.record_coded_picture(|session| session.prepare_h265_picture(coded_slice, sps, pps, slice))?;
		self.record_planes(slot)
	}

	pub(crate) fn record_av1_picture(
		&mut self,
		data: &[u8],
		picture: &crate::video::Av1Picture,
	) -> Result<Option<crate::video::DevicePlanar>> {
		let frame = &picture.frame;
		if frame.show_existing_frame {
			let slot = self.session_mut()?.resolve_av1_show_existing_slot(frame)?;
			return self.record_planes(slot).map(Some);
		}
		let slot = self.record_coded_picture(|session| session.prepare_av1_picture(data, picture))?;
		frame
			.show_frame
			.then(|| self.record_planes(slot))
			.transpose()
	}

	pub(crate) fn record_vp9_picture(
		&mut self,
		data: &[u8],
		picture: &crate::video::Vp9Picture,
	) -> Result<Option<crate::video::DevicePlanar>> {
		if picture.show_existing_frame {
			let slot = self
				.session_mut()?
				.resolve_vp9_show_existing_slot(picture)?;
			return self.record_planes(slot).map(Some);
		}
		let slot = self.record_coded_picture(|session| session.prepare_vp9_picture(data, picture))?;
		picture
			.show_frame
			.then(|| self.record_planes(slot))
			.transpose()
	}

	pub(crate) fn allocate_decoded_planes(
		&self,
		format: crate::video::VideoPixelFormat,
		width: usize,
		height: usize,
	) -> Result<crate::video::DevicePlanar> {
		let planes = crate::video::plane_extents(format, width, height)?
			.into_iter()
			.map(|plane| {
				let count = plane
					.width
					.checked_mul(plane.height)
					.ok_or_else(|| Error::out_of_range("decoded plane size overflows usize"))?;
				Matrix::allocate(
					&self.runtime,
					vec![plane.height, plane.width],
					count,
					crate::DType::U8,
				)
			})
			.collect::<Result<Vec<_>>>()?;
		Ok(crate::video::DevicePlanar {
			planes: Rc::new(planes),
			format,
			width,
			height,
		})
	}

	pub(crate) fn stage_native_planes(
		&self,
		frame: &crate::runtime::NativeDecodedFrame,
		planes: &[Matrix],
	) -> Result<()> {
		let copy = Arc::new(self.session.retain_plane_copy(frame)?);
		let mut state = self.runtime.state.borrow_mut();
		if state.secret_scope.is_some() {
			return Err(Error::failed_precondition(
				"video staging cannot enter secret lowering",
			));
		}
		let device = state.device.clone();
		state.session.record_video_planes(&device, copy, planes)
	}

	pub(crate) fn stage_native_canvas_planes(
		&mut self,
		frame: &crate::runtime::NativeDecodedFrame,
	) -> Result<(crate::runtime::Storage, crate::video::CanvasYuvLayout)> {
		let device = self.queue_device()?;
		if device.physical().graphics_queue_family != Some(device.physical().compute_queue_family) {
			return Err(Error::missing_capability(
				"video canvas requires a unified graphics and compute queue",
			));
		}
		let crate::runtime::device::logical::video::NativeCanvasTransfer {
			commands,
			planes,
			layout,
		} = self
			.session
			.record_native_plane_transfer(&device, frame, true)?;
		let completion = self.submit_native_batch(frame, commands)?;
		let storage = crate::runtime::Storage::from_submitted_buffer(&device, planes, completion)?;
		Ok((storage, layout))
	}

	pub(crate) fn decode_h264_native(
		&mut self,
		coded_slice: &[u8],
		sps: &crate::video::H264SequenceParameterSet,
		pps: &crate::video::H264PictureParameterSet,
		slice: &crate::video::H264SliceHeader,
	) -> Result<crate::runtime::NativeDecodedFrame> {
		let device = self.queue_device()?;
		self.session_mut()?.upload_bitstream(coded_slice)?;
		let (command, slot) = self
			.session_mut()?
			.record_h264_picture_native(&device, sps, pps, slice)?;
		let event = self.complete_native_picture(command)?;
		self.session.native_frame(slot, event)
	}

	pub(crate) fn decode_h265(
		&mut self,
		coded_slice: &[u8],
		sps: &crate::video::H265SequenceParameterSet,
		pps: &crate::video::H265PictureParameterSet,
		slice: &crate::video::H265SliceHeader,
	) -> Result<crate::video::VideoHostPlanes> {
		let device = self.queue_device()?;
		self.session_mut()?.upload_bitstream(coded_slice)?;
		let command = self
			.session_mut()?
			.record_h265_picture_for_readback(&device, sps, pps, slice)?;
		Ok(self.read_decoded_picture(&device, command)?.0)
	}

	pub(crate) fn decode_h265_native(
		&mut self,
		coded_slice: &[u8],
		sps: &crate::video::H265SequenceParameterSet,
		pps: &crate::video::H265PictureParameterSet,
		slice: &crate::video::H265SliceHeader,
	) -> Result<crate::runtime::NativeDecodedFrame> {
		let device = self.queue_device()?;
		self.session_mut()?.upload_bitstream(coded_slice)?;
		let (command, slot) = self
			.session_mut()?
			.record_h265_picture_native(&device, sps, pps, slice)?;
		let event = self.complete_native_picture(command)?;
		self.session.native_frame(slot, event)
	}

	pub(crate) fn decode_av1(
		&mut self,
		access_unit: &[u8],
		picture: &crate::video::Av1Picture,
	) -> Result<crate::video::VideoHostPlanes> {
		let tiles = picture
			.tiles
			.as_ref()
			.ok_or_else(|| Error::invalid_argument("coded AV1 picture has no tile payloads"))?;
		let device = self.queue_device()?;
		self.session_mut()?.upload_bitstream(access_unit)?;
		let (command, slot) = self.session_mut()?.record_av1_picture_for_readback(
			&device,
			&picture.sequence,
			&picture.frame,
			picture.frame_header_offset,
			tiles,
		)?;
		let (decoded, decode_event) = self.read_decoded_picture(&device, command)?;
		let index =
			usize::try_from(slot).map_err(|_| Error::internal("AV1 output slot exceeds usize"))?;
		*self
			.av1_ready
			.get_mut(index)
			.ok_or_else(|| Error::internal("AV1 output slot exceeds readiness storage"))? =
			Some(decode_event);
		*self
			.av1_host_frames
			.get_mut(index)
			.ok_or_else(|| Error::internal("AV1 output slot exceeds host-frame storage"))? =
			Some(decoded.clone());
		Ok(decoded)
	}

	pub(crate) fn decode_av1_native(
		&mut self,
		access_unit: &[u8],
		picture: &crate::video::Av1Picture,
	) -> Result<crate::runtime::NativeDecodedFrame> {
		let tiles = picture
			.tiles
			.as_ref()
			.ok_or_else(|| Error::invalid_argument("coded AV1 picture has no tile payloads"))?;
		let device = self.queue_device()?;
		self.session_mut()?.upload_bitstream(access_unit)?;
		let (command, slot) = self.session_mut()?.record_av1_picture_native(
			&device,
			&picture.sequence,
			&picture.frame,
			picture.frame_header_offset,
			tiles,
		)?;
		let event = self.complete_native_picture(command)?;
		let index =
			usize::try_from(slot).map_err(|_| Error::internal("AV1 output slot exceeds usize"))?;
		*self
			.av1_ready
			.get_mut(index)
			.ok_or_else(|| Error::internal("AV1 output slot exceeds readiness storage"))? =
			Some(event.clone());
		self.session.native_frame(slot, event)
	}

	pub(crate) fn show_existing_av1(
		&mut self,
		frame: &crate::video::Av1FrameHeader,
	) -> Result<crate::video::VideoHostPlanes> {
		let slot = self.session_mut()?.resolve_av1_show_existing_slot(frame)?;
		let index =
			usize::try_from(slot).map_err(|_| Error::internal("AV1 show-existing slot exceeds usize"))?;
		self
			.av1_host_frames
			.get(index)
			.and_then(Clone::clone)
			.ok_or_else(|| Error::failed_precondition("AV1 show-existing host frame is unavailable"))
	}

	pub(crate) fn show_existing_av1_native(
		&mut self,
		frame: &crate::video::Av1FrameHeader,
	) -> Result<crate::runtime::NativeDecodedFrame> {
		let slot = self.session_mut()?.resolve_av1_show_existing_slot(frame)?;
		let index =
			usize::try_from(slot).map_err(|_| Error::internal("AV1 show-existing slot exceeds usize"))?;
		let ready = self
			.av1_ready
			.get(index)
			.and_then(Clone::clone)
			.ok_or_else(|| Error::failed_precondition("AV1 show-existing readiness is unavailable"))?;
		self.session.native_frame(slot, ready)
	}

	pub(crate) fn decode_vp9(
		&mut self,
		access_unit: &[u8],
		picture: &crate::video::Vp9Picture,
	) -> Result<crate::video::VideoHostPlanes> {
		let device = self.queue_device()?;
		self
			.session_mut()?
			.upload_vp9_picture(access_unit, picture)?;
		let (command, slot) = self
			.session_mut()?
			.record_vp9_picture_for_readback(&device, picture)?;
		let (decoded, decode_event) = self.read_decoded_picture(&device, command)?;
		let index =
			usize::try_from(slot).map_err(|_| Error::internal("VP9 output slot exceeds usize"))?;
		*self
			.vp9_ready
			.get_mut(index)
			.ok_or_else(|| Error::internal("VP9 output slot exceeds readiness storage"))? =
			Some(decode_event);
		*self
			.vp9_host_frames
			.get_mut(index)
			.ok_or_else(|| Error::internal("VP9 output slot exceeds host-frame storage"))? =
			Some(decoded.clone());
		Ok(decoded)
	}

	pub(crate) fn decode_vp9_native(
		&mut self,
		access_unit: &[u8],
		picture: &crate::video::Vp9Picture,
	) -> Result<crate::runtime::NativeDecodedFrame> {
		let device = self.queue_device()?;
		self
			.session_mut()?
			.upload_vp9_picture(access_unit, picture)?;
		let (command, slot) = self
			.session_mut()?
			.record_vp9_picture_native(&device, picture)?;
		let event = self.complete_native_picture(command)?;
		let index =
			usize::try_from(slot).map_err(|_| Error::internal("VP9 output slot exceeds usize"))?;
		*self
			.vp9_ready
			.get_mut(index)
			.ok_or_else(|| Error::internal("VP9 output slot exceeds readiness storage"))? =
			Some(event.clone());
		self.session.native_frame(slot, event)
	}

	pub(crate) fn show_existing_vp9(
		&mut self,
		picture: &crate::video::Vp9Picture,
	) -> Result<crate::video::VideoHostPlanes> {
		let slot = self
			.session_mut()?
			.resolve_vp9_show_existing_slot(picture)?;
		let index =
			usize::try_from(slot).map_err(|_| Error::internal("VP9 show-existing slot exceeds usize"))?;
		self
			.vp9_host_frames
			.get(index)
			.and_then(Clone::clone)
			.ok_or_else(|| Error::failed_precondition("VP9 show-existing host frame is unavailable"))
	}

	pub(crate) fn show_existing_vp9_native(
		&mut self,
		picture: &crate::video::Vp9Picture,
	) -> Result<crate::runtime::NativeDecodedFrame> {
		let slot = self
			.session_mut()?
			.resolve_vp9_show_existing_slot(picture)?;
		let index =
			usize::try_from(slot).map_err(|_| Error::internal("VP9 show-existing slot exceeds usize"))?;
		let ready = self
			.vp9_ready
			.get(index)
			.and_then(Clone::clone)
			.ok_or_else(|| Error::failed_precondition("VP9 show-existing readiness is unavailable"))?;
		self.session.native_frame(slot, ready)
	}

	pub(crate) fn read_native_yuv420(
		&mut self,
		frame: &crate::runtime::NativeDecodedFrame,
	) -> Result<crate::video::VideoHostPlanes> {
		let device = self.queue_device()?;
		let commands = self.session_mut()?.record_native_readback(&device, frame)?;
		self.submit_native_batch(frame, commands)?.wait()?;
		self.session.read_decode_yuv420()
	}

	/// Convert one retained native frame to tightly packed RGBA8 device storage.
	///
	/// The pack and conversion submissions mirror [`read_native_yuv420`]'s queue
	/// round trip but never cross to the host: the returned Storage adopts the
	/// freshly converted buffer with `Submitted` readiness, so queue-ordered
	/// consumers (for example a Texture upload) see the finished pixels. No wait
	/// is performed here; `completion` orders the caller's later submissions.
	pub(crate) fn read_native_rgba8(
		&mut self,
		frame: &crate::runtime::NativeDecodedFrame,
		color_space: u32,
		full_range: bool,
	) -> Result<(crate::runtime::Storage, u32, u32)> {
		let device = self.queue_device()?;
		let crate::runtime::device::logical::video::NativePresentation {
			commands,
			rgba,
			extent,
		} = self
			.session_mut()?
			.record_native_presentation(&device, frame, color_space, full_range)?;
		let completion = self.submit_native_batch(frame, commands)?;
		let storage = crate::runtime::Storage::from_submitted_buffer(&device, rgba, completion)?;
		Ok((storage, extent.width, extent.height))
	}

	pub(crate) fn runtime(&self) -> &RuntimeHandle {
		&self.runtime
	}
}

/// BT.709 color-space selector for the RGBA→NV12 conversion kernel.
#[cfg(feature = "video")]
const ENCODE_COLOR_SPACE_BT709: u32 = 1;

/// Runtime-owned implementation for public hardware video encoder sessions.
///
/// Owns the encode-slot event ring: each submitted job holds the completion
/// event of its encode-queue submission until the slot is harvested. Packets
/// harvested ahead of their caller-visible return point accumulate in `ready`
/// and drain through `submit_rgba` and `flush`, so no encoded frame is lost.
#[cfg(feature = "video")]
pub(crate) struct VideoEncoderBackend {
	runtime: RuntimeHandle,
	session: Arc<EncodeSession>,
	settings: crate::video::VideoEncodeConfig,
	submission: EncodeSubmission,
	pending: Vec<Option<Event>>,
	ready: Vec<crate::video::EncodedVideoPacket>,
	recording: Option<Vec<RecordedEncodeStep>>,
	next_slot: usize,
}

#[cfg(feature = "video")]
enum EncodeSubmission {
	Ready,
	Partial(Event),
	Unconfirmed,
}

#[cfg(feature = "video")]
impl VideoEncoderBackend {
	pub(crate) fn create(
		runtime: &Runtime,
		settings: crate::video::VideoEncodeConfig,
	) -> Result<Self> {
		let capabilities = runtime.query_video_encode_capabilities(settings.profile)?;
		let plan = settings.validate_for_device(capabilities)?;
		let session = runtime
			.handle
			.state
			.borrow()
			.device
			.create_video_encode_session(&settings, plan)?;
		let slots = session.slot_count();
		Ok(Self {
			runtime: runtime.handle.clone(),
			session: Arc::new(session),
			settings,
			submission: EncodeSubmission::Ready,
			pending: vec![None; slots],
			ready: Vec::new(),
			recording: None,
			next_slot: 0,
		})
	}

	/// The runtime timeline serializes conversion and encode across both queues.
	/// Its latest outstanding event covers all earlier uses of this session.
	pub(crate) fn retire(self) {
		let latest = match &self.submission {
			EncodeSubmission::Ready => self
				.pending
				.iter()
				.flatten()
				.max_by_key(|event| event.epoch()),
			EncodeSubmission::Partial(event) => Some(event),
			EncodeSubmission::Unconfirmed => {
				// A queue accepted work, but submission retirement could not
				// publish its completion. The session may still be in use.
				std::mem::forget(self.session);
				return;
			}
		};
		if let Some(event) = latest {
			event.retain_until_complete(self.session);
		}
	}

	pub(crate) fn coded_extent(&self) -> crate::video::VideoExtent {
		self.session.coded_extent()
	}

	pub(crate) fn visible_extent(&self) -> crate::video::VideoExtent {
		self.session.visible_extent()
	}

	pub(crate) fn cached_headers(&self) -> &[u8] {
		self.session.cached_headers()
	}

	/// Begin replayable encode recording against a fresh retained session.
	/// The live session keeps its own GOP/DPB state; the capture owns a new
	/// `EncodeSession` whose replay-facing images transition once up front,
	/// so every recorded replay sees steady-state layouts.
	pub(crate) fn begin_encode_capture(&self) -> Result<Self> {
		{
			let state = self.runtime.state.borrow();
			if !state.capture_active || state.secret_scope.is_some() {
				return Err(Error::failed_precondition(
					"recorded video encode requires an active Runtime capture",
				));
			}
		}
		let session = {
			let device = self.runtime.state.borrow().device.clone();
			let capabilities = device.video_encode_capabilities(self.settings.profile)?;
			let plan = self.settings.validate_for_device(capabilities)?;
			Arc::new(device.create_video_encode_session(&self.settings, plan)?)
		};
		Ok(Self {
			runtime: self.runtime.clone(),
			session,
			settings: self.settings,
			submission: EncodeSubmission::Ready,
			pending: vec![None; self.session.slot_count()],
			ready: Vec::new(),
			recording: Some(Vec::new()),
			next_slot: self.next_slot,
		})
	}

	pub(crate) fn finish_encode_capture(mut self) -> Result<()> {
		let steps = self
			.recording
			.take()
			.ok_or_else(|| Error::internal("video encode capture has no recording"))?;
		let mut state = self.runtime.state.borrow_mut();
		let device = state.device.clone();
		state
			.session
			.record_video_encode(&device, &self.session, steps)
	}

	fn append_encode_step(&mut self, step: RecordedEncodeStep) -> Result<()> {
		self
			.recording
			.as_mut()
			.ok_or_else(|| Error::internal("video encode capture has no recording"))?
			.push(step);
		Ok(())
	}

	/// Record one RGBA frame's conversion + encode into the capture. The
	/// RGBA upload happens on the host now; only the conversion dispatch and
	/// `vkCmdEncodeVideoKHR` become graph nodes.
	pub(crate) fn record_rgba(
		&mut self,
		rgba: &[u8],
		presentation_timestamp_micros: u64,
		color_space: u32,
		full_range: bool,
	) -> Result<()> {
		if self.recording.is_none() {
			return Err(Error::failed_precondition(
				"video encode capture is not recording",
			));
		}
		self.session.validate_ownership()?;
		let index = self.next_slot;
		self.session.write_rgba(index, rgba)?;
		let input = Arc::new(self.session.retain_conversion(
			index,
			self.session.visible_extent(),
			color_space,
			full_range,
		)?);
		let picture = self
			.session
			.prepare_encode_frame(index, presentation_timestamp_micros)?;
		self.append_encode_step(RecordedEncodeStep {
			input: Some(input),
			planes: Vec::new(),
			picture,
		})?;
		self.next_slot = (index + 1) % self.pending.len();
		Ok(())
	}

	/// Record one frame whose input planes are already graph storage
	/// (compute-produced NV12/P010 planes — the decode → compute → encode
	/// chain). The staging copy is a graph node on the compute family.
	pub(crate) fn record_planes(
		&mut self,
		planes: &[crate::Matrix],
		presentation_timestamp_micros: u64,
	) -> Result<()> {
		if self.recording.is_none() {
			return Err(Error::failed_precondition(
				"video encode capture is not recording",
			));
		}
		self.session.validate_ownership()?;
		let index = self.next_slot;
		let input = Arc::new(self.session.retain_input_copy(index)?);
		let expected = input.plane_bytes().len();
		if planes.len() != expected {
			return Err(Error::invalid_argument(format!(
				"encode input expects {expected} planes, got {}",
				planes.len()
			)));
		}
		let storages = planes
			.iter()
			.map(|plane| plane.storage().clone())
			.collect::<Vec<_>>();
		let picture = self
			.session
			.prepare_encode_frame(index, presentation_timestamp_micros)?;
		self.append_encode_step(RecordedEncodeStep {
			input: Some(input),
			planes: storages,
			picture,
		})?;
		self.next_slot = (index + 1) % self.pending.len();
		Ok(())
	}

	/// Encode one RGBA8 frame synchronously and return its access unit.
	///
	/// The job uses the shared slot ring: if the target slot still carries a
	/// pending async job it is harvested into `ready` first, then this frame's
	/// own event is awaited before the packet is returned.
	pub(crate) fn encode_rgba(
		&mut self,
		rgba: &[u8],
		presentation_timestamp_micros: u64,
	) -> Result<crate::video::EncodedVideoPacket> {
		let index = self.submit_slot(
			rgba,
			presentation_timestamp_micros,
			ENCODE_COLOR_SPACE_BT709,
			false,
			true,
		)?;
		self.harvest_slot(index)
	}

	/// Encode one RGBA64 frame synchronously and return its access unit.
	///
	/// The session must carry a wide-component profile (ten- or twelve-bit
	/// luma); an eight-bit session rejects the input length check.
	pub(crate) fn encode_rgba16(
		&mut self,
		rgba: &[u16],
		presentation_timestamp_micros: u64,
	) -> Result<crate::video::EncodedVideoPacket> {
		// SAFETY: u16 elements are fully initialized over exactly `rgba.len() * 2`
		// contiguous bytes, and u8 requires no alignment. The session copies the
		// bytes into its own staging buffer before returning, so the view cannot
		// outlive the source.
		let bytes = unsafe {
			std::slice::from_raw_parts(rgba.as_ptr().cast::<u8>(), std::mem::size_of_val(rgba))
		};
		let index = self.submit_slot(
			bytes,
			presentation_timestamp_micros,
			ENCODE_COLOR_SPACE_BT709,
			false,
			true,
		)?;
		self.harvest_slot(index)
	}

	/// Queue one RGBA8 frame asynchronously and harvest every completed packet.
	pub(crate) fn submit_rgba(
		&mut self,
		rgba: &[u8],
		presentation_timestamp_micros: u64,
		color_space: u32,
		full_range: bool,
	) -> Result<Vec<crate::video::EncodedVideoPacket>> {
		self.submit_slot(
			rgba,
			presentation_timestamp_micros,
			color_space,
			full_range,
			false,
		)?;
		Ok(std::mem::take(&mut self.ready))
	}

	/// Wait for every pending encode job and return all remaining packets.
	pub(crate) fn flush(&mut self) -> Result<Vec<crate::video::EncodedVideoPacket>> {
		require_immediate_batch(&self.runtime.state.borrow())?;
		// The ring may have wrapped. Visit oldest submission first, rather than
		// physical slot zero, so muxers receive monotonically ordered packets.
		for offset in 0..self.pending.len() {
			let index = (self.next_slot + offset) % self.pending.len();
			if self.session.slot_pending(index) {
				let packet = self.harvest_slot(index)?;
				self.ready.push(packet);
			}
		}
		Ok(std::mem::take(&mut self.ready))
	}

	/// Upload and submit one frame on the next ring slot, returning its index.
	///
	/// The target slot's prior pending job (if any) is waited and harvested
	/// first. When `synchronous` is clear, completed slots elsewhere in the
	/// ring are also harvested non-blockingly into `ready`.
	fn submit_slot(
		&mut self,
		rgba: &[u8],
		presentation_timestamp_micros: u64,
		color_space: u32,
		full_range: bool,
		synchronous: bool,
	) -> Result<usize> {
		if self.recording.is_some() {
			return Err(Error::failed_precondition(
				"immediate encode submission during capture; use record_rgba",
			));
		}
		let device = {
			let state = self.runtime.state.borrow();
			require_immediate_batch(&state)?;
			state.device.clone()
		};
		let index = self.next_slot;
		if !matches!(self.submission, EncodeSubmission::Ready) {
			return Err(Error::failed_precondition(
				"encoder requires reopening after a partial submission",
			));
		}
		if self.session.slot_pending(index) {
			let packet = self.harvest_slot(index)?;
			self.ready.push(packet);
		}
		self.session.write_rgba(index, rgba)?;
		let mut commands = RecordedBatch::new(&device);
		commands.push(self.session.record_conversion(
			&device,
			index,
			self.session.visible_extent(),
			color_space,
			full_range,
		)?);
		commands.push(self.session.record_frame(&device, index)?);
		let event = {
			let mut state = self.runtime.state.borrow_mut();
			let starting_epoch = state.next_epoch;
			let mut accepted = None;
			match submit_recorded_batch_with(&mut state, commands, false, |state, command| {
				let event = submit_recorded(state, command)?;
				accepted = Some(event.clone());
				Ok(event)
			}) {
				Ok(event) => event,
				Err(error) => {
					if state.next_epoch != starting_epoch {
						self.submission = match accepted {
							Some(event) if event.epoch() == state.next_epoch => EncodeSubmission::Partial(event),
							_ => EncodeSubmission::Unconfirmed,
						};
					}
					return Err(error);
				}
			}
		};
		self.next_slot = (index + 1) % self.pending.len();
		self
			.session
			.mark_pending(index, presentation_timestamp_micros);
		self.pending[index] = Some(event);
		if !synchronous {
			for offset in 0..self.pending.len() {
				let slot = (self.next_slot + offset) % self.pending.len();
				if slot == index {
					continue;
				}
				let complete = match &self.pending[slot] {
					Some(candidate) => candidate.is_complete()?,
					None => false,
				};
				if complete {
					let packet = self.harvest_slot(slot)?;
					self.ready.push(packet);
				} else if self.pending[slot].is_some() {
					// Never publish a later packet ahead of an earlier pending job.
					break;
				}
			}
		}
		Ok(index)
	}

	/// Wait the slot's event, read its feedback and bitstream, and build the
	/// access unit. Cached codec headers are prepended to keyframe packets so
	/// every random-access point is self-describing Annex-B.
	fn harvest_slot(&mut self, index: usize) -> Result<crate::video::EncodedVideoPacket> {
		let event = self.pending[index]
			.as_ref()
			.ok_or_else(|| Error::failed_precondition("encode slot has no pending submission"))?;
		event.wait()?;
		let feedback = self.session.read_feedback(index)?;
		let keyframe = self.session.slot_is_keyframe(index);
		let pts = self.session.slot_presentation_timestamp(index);
		let headers = if keyframe {
			self.session.cached_headers()
		} else {
			&[]
		};
		let length = headers
			.len()
			.checked_add(feedback.bytes_written as usize)
			.ok_or_else(|| Error::out_of_range("encoded packet size overflowed"))?;
		let mut packet = Vec::new();
		packet
			.try_reserve_exact(length)
			.map_err(|_| Error::resource_exhausted("encoded packet allocation failed"))?;
		packet.extend_from_slice(headers);
		packet.resize(length, 0);
		self.session.read_bitstream(
			index,
			u64::from(feedback.bitstream_offset),
			&mut packet[headers.len()..],
		)?;
		let packet = crate::video::EncodedVideoPacket::new(packet, pts, keyframe)?;
		self.session.mark_completed(index);
		self.pending[index] = None;
		Ok(packet)
	}
}

/// Runtime-tracked compose image allocation — cleaned up on `destroy_compose_image`.
struct ComposeImageEntry {
	image: vk::Image,
	view: vk::ImageView,
	alloc: vk::mem::Allocation,
}

struct RuntimeState {
	// Fields drop in declaration order. Retirement disconnects first and joins only
	// an already-drained host worker; an active worker retains the device and
	// transitive instance ownership until every submitted epoch completes.
	retirement: RetirementService,
	session: ExecutionSession,
	device: Arc<Device>,
	next_epoch: u64,
	last_pool_kind: Option<CommandPoolKind>,
	last_compute_epoch: u64,
	capture_active: bool,
	capture_generation: u64,
	/// Active deferred secret-lowering batch. While set, every recorded
	/// submission defers into this ordered batch instead of queueing.
	secret_scope: Option<SecretScopeState>,
	/// Live compose images allocated for UI layers.
	compose_images: RefCell<Vec<ComposeImageEntry>>,
	/// Measured matmul winners recorded by qualification, replayed only after
	/// full revalidation against the live registry and problem/device contract.
	matmul_route_cache: super::dna::provider::blas::MatmulRouteCache,
	/// `true` when the `.vkcache` GEMM section existed but failed its inner
	/// codec. A failed-load snapshot must never replace another writer's
	/// qualified observations, so persistence preserves that section verbatim.
	matmul_route_section_corrupt: bool,
	/// Active runtime-scoped precision override installed by
	/// [`crate::ml::PrecisionScope`]. Stored inside `RuntimeState` to keep
	/// `RuntimeHandle` a single pointer.
	#[cfg(feature = "ml")]
	precision_override: std::cell::Cell<Option<crate::ml::StoragePrecision>>,
}

/// Classification metadata for one deferred node. The scope records whether a
/// command consumes secrets, records erasure, or retains public outputs —
/// never secret bytes, handles, or raw descriptor data.
#[derive(Clone, Copy)]
pub(crate) struct SecretScopeNode {
	pub(crate) uses_secret: bool,
	pub(crate) records_erasure: bool,
	pub(crate) retains_public: bool,
}

struct DeferredSubmission {
	epoch: u64,
	command: RecordedCommandBuffer,
	deferred: DeferredRetirement,
	ticket: RetirementTicket,
}

struct SecretScopeState {
	pending: Vec<DeferredSubmission>,
	nodes: Vec<SecretScopeNode>,
}

/// Thread-affine shared access to the execution owner retained by its values.
#[derive(Clone)]
pub(crate) struct RuntimeHandle {
	state: Rc<RefCell<RuntimeState>>,
}

/// Timestamp placement for one eager flush or checkpoint. `Borrowed` records a
/// caller-owned named-timer pair; the timer owns the reading, so the submission
/// event does not expose a duration.
enum FlushTiming {
	Untimed,
	Fresh,
	Borrowed(super::TimestampPair),
}

/// Unique private value; only in-flight commands may share its storage lifetime.
/// No Clone, Debug, mapping, export, Matrix conversion or implicit erasure.
#[cfg(feature = "crypto")]
pub(crate) struct MlKemDeviceKey {
	runtime: RuntimeHandle,
	private: Arc<SecretBuffer>,
	public: Buffer,
	k: u32,
	ready: Event,
}

/// Unique private value; only in-flight commands may share its storage lifetime.
/// No Clone, Debug, mapping, export, Matrix conversion or implicit erasure.
#[cfg(feature = "crypto")]
pub(crate) struct MlDsaDeviceKey {
	runtime: RuntimeHandle,
	private: Arc<SecretBuffer>,
	public: Buffer,
	parameter: u32,
	ready: Event,
}

/// Unique private shared-secret value. Readiness retains its originating Runtime;
/// command references retain storage only, with no mapping or implicit erasure.
#[cfg(feature = "crypto")]
pub(crate) struct MlKemSharedSecret {
	runtime: RuntimeHandle,
	private: Arc<SecretBuffer>,
	ready: Event,
}

/// Transactional ownership of one semantic operation's composite lowering.
///
/// Child operations retain executable work while their semantic identities are
/// suppressed. The outermost commit assigns every emitted node to the parent
/// contract; dropping an unfinished scope rolls back only its emitted work.
pub(crate) struct SemanticLoweringScope {
	runtime: RuntimeHandle,
	active: bool,
}

/// Deferred secret-execution batch owned by one Runtime.
///
/// While this scope is active, recorded secret and ordinary submissions defer
/// into an ordered batch carrying secret classification metadata only — never
/// secret bytes. `commit` submits the batch in order; abandoning it frees the
/// recorded commands and fails their reserved completions without submission
/// or waiting.
pub(crate) struct SecretLoweringScope {
	runtime: RuntimeHandle,
	active: bool,
}

impl SecretLoweringScope {
	/// Classification snapshot of the deferred nodes. Diagnostics may observe
	/// flags and order only; no secret bytes or native handles are exposed.
	pub(crate) fn nodes(&self) -> Vec<SecretScopeNode> {
		self
			.runtime
			.state
			.borrow()
			.secret_scope
			.as_ref()
			.map(|scope| scope.nodes.clone())
			.unwrap_or_default()
	}

	/// Submit every deferred command in recorded order. Per-operation events
	/// and erasure tickets issued during the scope resolve through their own
	/// exact epochs; the returned event describes the final node.
	///
	/// On failure, unsubmitted nodes are freed and their completions failed;
	/// already-submitted nodes retire normally.
	pub(crate) fn commit(mut self) -> Result<Event> {
		let mut state = self.runtime.state.borrow_mut();
		let Some(scope) = state.secret_scope.take() else {
			return Err(Error::failed_precondition(
				"secret lowering scope is no longer active",
			));
		};
		self.active = false;
		let mut pending = scope.pending;
		if pending.is_empty() {
			return Err(Error::invalid_argument(
				"secret lowering scope recorded no submissions",
			));
		}
		let mut result = Ok(None);
		while let Some(item) = pending.first() {
			if let Err(error) = state.device.submit(&item.command, item.epoch) {
				result = Err(error);
				break;
			}
			state.next_epoch = item.epoch;
			let timing = item.command.timing();
			let ticket = item.ticket.clone();
			let item = pending.remove(0);
			if let Err(error) = state
				.retirement
				.retire_deferred(item.deferred, item.command, item.epoch)
			{
				result = Err(error);
				break;
			}
			result = Ok(Some(Event::new(
				state.device.clone(),
				item.epoch,
				ticket,
				timing,
			)));
		}
		for item in pending {
			item.deferred.fail();
			state.device.free(item.command);
		}
		result.and_then(|event| event.ok_or_else(|| Error::internal("secret batch produced no event")))
	}
}

impl Drop for SecretLoweringScope {
	fn drop(&mut self) {
		if !self.active {
			return;
		}
		let mut state = self.runtime.state.borrow_mut();
		let Some(scope) = state.secret_scope.take() else {
			return;
		};
		for item in scope.pending {
			item.deferred.fail();
			state.device.free(item.command);
		}
	}
}

impl Runtime {
	/// List every Vulkan device, including software CPU implementations.
	///
	/// Creates a temporary instance but no logical device, allocator or pipelines.
	/// A listed device may still fail OA capability admission. Ordinals are scoped
	/// to the current loader and ICD configuration, not stable across machines.
	///
	/// # Errors
	/// Returns backend initialization or enumeration errors.
	pub fn available_devices() -> Result<Vec<super::DeviceSummary>> {
		let instance = Instance::new(&[])?;
		DevicePhysical::enumerate(&instance)
	}

	/// Return queried device facts and the allocated descriptor capacities.
	pub fn device_info(&self) -> crate::DeviceInfo {
		self.handle.device_info()
	}

	/// Return runtime-lifetime fusion decision and decline counters.
	///
	/// Counts reflect fusion passes that already ran: eager work is fused when
	/// it is flushed and captured work when it is captured. This query does not
	/// flush, submit or wait, and plan replay does not change the counters.
	/// The record is a diagnostic; it never influences route selection.
	pub fn fusion_stats(&self) -> super::FusionStats {
		self.handle.fusion_stats()
	}

	/// Begin explicit runtime configuration.
	pub fn builder() -> RuntimeBuilder {
		RuntimeBuilder::new()
	}

	/// Create an runtime using one compute-capable Vulkan device.
	///
	/// # Errors
	///
	/// Returns an error when Vulkan cannot be loaded, no hardware device meets
	/// the compiled Core or Compatibility profile requirements,
	/// or logical-device creation fails.
	pub fn new() -> Result<Self> {
		Self::builder().build()
	}

	/// Initialize this thread's default compute runtime before its first use.
	///
	/// Initialization is lazy and attempted again after a failure. The selected
	/// runtime remains thread-affine and is reused by later default operations.
	///
	/// # Errors
	///
	/// Returns the same backend or device-selection error as [`Runtime::new`].
	pub fn init_default() -> Result<()> {
		DEFAULT_RUNTIME.with(|slot| {
			if slot.borrow().is_none() {
				let runtime = Self::new()?;
				*slot.borrow_mut() = Some(runtime);
			}
			Ok(())
		})
	}

	/// Install `runtime` as this thread's default compute runtime.
	///
	/// Replaces any runtime previously stored by [`Runtime::init_default`] or an
	/// earlier `set_default` call. The previous default is dropped after the
	/// new runtime is installed.
	pub fn set_default(runtime: Runtime) {
		DEFAULT_RUNTIME.with(|slot| {
			*slot.borrow_mut() = Some(runtime);
		});
	}

	/// True while any graphics shader specialization is compiling or waiting
	/// to publish on the next frame.
	pub(crate) fn has_pending_graphics_jit(&self) -> bool {
		self.handle.has_pending_graphics_jit()
	}

	/// True when a background graphics shader compile has finished and is
	/// ready to publish on the next frame submit.
	pub(crate) fn has_ready_graphics_jit(&self) -> bool {
		self.handle.has_ready_graphics_jit()
	}

	/// Return this thread's default compute runtime.
	///
	/// Initialization is lazy on first use and the returned handle clones the
	/// installed runtime, so it remains valid if the default is later replaced.
	///
	/// # Errors
	///
	/// Returns the same backend or device-selection error as [`Runtime::new`].
	pub fn current() -> Result<Self> {
		Self::init_default()?;
		DEFAULT_RUNTIME.with(|slot| {
			Ok(
				slot
					.borrow()
					.as_ref()
					.expect("default runtime initialized above")
					.clone(),
			)
		})
	}

	/// Access this thread's lazily initialized default compute runtime.
	///
	/// # Errors
	///
	/// Returns an runtime initialization error or an error from `use_runtime`.
	pub fn with_default<T>(use_runtime: impl FnOnce(&Self) -> Result<T>) -> Result<T> {
		Self::init_default()?;
		DEFAULT_RUNTIME.with(|slot| {
			let selected = slot.borrow();
			let runtime = selected
				.as_ref()
				.expect("default runtime initialized above");
			use_runtime(runtime)
		})
	}

	/// Return whether this Runtime has an executable graphics path.
	///
	/// Both profiles require enabled dynamic rendering and a graphics queue.
	/// Presentation additionally requires WSI support and
	/// per-surface present-support negotiation.
	pub fn has_graphics(&self) -> bool {
		self.handle.state.borrow().device.has_graphics_queue()
	}

	/// Return whether this Runtime's device can calibrate its timestamp domain
	/// against a POSIX monotonic host clock.
	pub fn supports_clock_calibration(&self) -> bool {
		self
			.handle
			.state
			.borrow()
			.device
			.supports_clock_calibration()
	}

	/// Sample paired device/host timestamps and retain the lowest-deviation
	/// pair.
	///
	/// `sample_count` selects the best of `[1, 1024]` quasi-simultaneous
	/// samples; recalibrate long-running traces periodically because a value
	/// farther than half a device-clock period from the sample is inherently
	/// ambiguous.
	///
	/// # Errors
	///
	/// Returns `InvalidArgument` when `sample_count` is outside `[1, 1024]`,
	/// `Unavailable` when the device lacks calibrated timestamps or usable
	/// domains, and a backend error when sampling fails.
	pub fn calibrate_clock(&self, sample_count: u32) -> Result<ClockCalibration> {
		self
			.handle
			.state
			.borrow()
			.device
			.calibrate_clock(sample_count)
	}

	/// Create one SDL3 Vulkan surface borrowing this Runtime and window.
	#[cfg(feature = "window")]
	pub fn new_presentation_surface<'window>(
		&self,
		window: &'window super::SdlWindow,
	) -> Result<super::PresentationSurface<'window>> {
		let state = self.handle.state.borrow();
		PresentationSurface::create(&state.device, window)
	}

	/// Create one SDL3 Vulkan surface owning `window` (used by detached panel windows).
	#[cfg(feature = "viewer")]
	pub(crate) fn new_owned_presentation_surface(
		&self,
		window: super::SdlWindow,
	) -> Result<super::PresentationSurface<'static>> {
		let state = self.handle.state.borrow();
		PresentationSurface::create_owned(&state.device, window)
	}

	pub fn owns_matrix(&self, matrix: &Matrix) -> bool {
		self.handle.same_as(matrix.runtime())
	}

	pub(crate) fn same_as_handle(&self, handle: &RuntimeHandle) -> bool {
		self.handle.same_as(handle)
	}

	pub(crate) fn begin_stable_resource_frame(&self) -> Result<()> {
		self.handle.begin_stable_resource_frame()
	}

	pub(crate) fn seal_all_stable_resources_external(&self) -> Result<()> {
		self.handle.seal_all_stable_resources_external()
	}

	pub(crate) fn seal_stable_resource_inputs(&self) -> Result<()> {
		self.handle.seal_stable_resource_inputs()
	}

	pub(crate) fn end_stable_resource_frame(&self) {
		self.handle.end_stable_resource_frame();
	}

	pub(crate) fn has_pending_work(&self) -> bool {
		self.handle.has_pending_work()
	}

	pub(crate) fn abort_pending_work(&self) {
		self.handle.abort_pending_work();
	}

	#[cfg(feature = "video")]
	pub(crate) fn query_video_device_capabilities(
		&self,
	) -> Result<crate::video::VideoDeviceCapabilities> {
		self
			.handle
			.state
			.borrow()
			.device
			.video_device_capabilities()
	}

	#[cfg(feature = "video")]
	pub(crate) fn query_video_decode_capabilities(
		&self,
		profile: crate::video::VideoDecodeProfile,
	) -> Result<crate::video::VideoDecodeCapabilities> {
		self
			.handle
			.state
			.borrow()
			.device
			.video_decode_capabilities(profile)
	}

	#[cfg(feature = "video")]
	pub(crate) fn query_video_decode_formats(
		&self,
		profile: crate::video::VideoDecodeProfile,
	) -> Result<crate::video::VideoDecodeFormats> {
		self
			.handle
			.state
			.borrow()
			.device
			.video_decode_formats(profile)
	}

	#[cfg(feature = "video")]
	pub(crate) fn query_video_encode_capabilities(
		&self,
		profile: crate::video::VideoEncodeProfile,
	) -> Result<crate::video::VideoEncodeCapabilities> {
		self
			.handle
			.state
			.borrow()
			.device
			.video_encode_capabilities(profile)
	}

	#[cfg(feature = "video")]
	pub(crate) fn query_video_encode_formats(
		&self,
		profile: crate::video::VideoEncodeProfile,
	) -> Result<crate::video::VideoEncodeFormats> {
		self
			.handle
			.state
			.borrow()
			.device
			.video_encode_formats(profile)
	}

	pub(super) fn build(
		selection: DeviceSelection,
		requirements: RuntimeRequirements,
		log_options: LogOptions,
		instance_extensions: Vec<String>,
	) -> Result<Self> {
		let logger = Logger::new(log_options)?;
		let log_selection = logger.select();
		let instance = Instance::new(&instance_extensions)?;
		if requirements.presentation && !instance.surface_enabled() {
			return Err(Error::invalid_argument(
				"presentation readiness requires Vulkan surface instance extensions",
			));
		}
		let physical_device = DevicePhysical::select(&instance, selection, &requirements)?;
		let device = Device::new(&instance, physical_device)?;
		let retirement = RetirementService::new(&device);
		device.log_identity();
		// Opt-in upfront compilation; the default stays lazy so optional
		// domains never enter a driver compiler during Runtime construction.
		if crate::EnvFlag::is_set("OA_SHADER_PRELOAD")
			&& let Err(error) = device.preload_pipelines()
		{
			crate::log_warn!(
				crate::LogComponent::RUNTIME,
				"embedded shader preload failed: {error}"
			);
		}

		// Best-effort measured-route replay through the scoped `.vkcache`
		// envelope: a missing section is normal; a present but malformed one is
		// evidence worth surfacing while it is preserved for a later writer.
		// Either way the empty cache fails closed to structural routing — never
		// to a partially accepted record.
		let vkcache_scope = super::device::logical::vkcache::VkCacheScope::new(device.physical());
		let vkcache_path = vkcache_scope.path();
		let mut matmul_route_section_corrupt = false;
		let mut matmul_route_cache = super::dna::provider::blas::MatmulRouteCache::new();
		if vkcache_path.is_file() {
			match super::device::logical::vkcache::VkCacheFile::open(&vkcache_path, &vkcache_scope) {
				Ok(file) => {
					if let Some(section) =
						file.section(super::device::logical::vkcache::SECTION_GEMM_MEASURED_ROUTES)
					{
						match super::dna::provider::blas::MatmulRouteCache::from_bytes(&section.bytes) {
							Ok(cache) => matmul_route_cache = cache,
							Err(error) => {
								matmul_route_section_corrupt = true;
								crate::log_warn!(
									crate::LogComponent::RUNTIME,
									"discarding malformed vkcache matmul route section: {error}"
								);
							}
						}
					}
				}
				Err(error) => {
					crate::log_warn!(
						crate::LogComponent::RUNTIME,
						"discarding vkcache artifact for route replay: {error}"
					);
				}
			}
		}
		// Legacy migration: scope-matching records from the unscoped file merge
		// in; it stays on disk for other scopes and is never written again.
		let route_cache_path = super::dna::provider::blas::route_cache_path();
		if let Ok(legacy) = super::dna::provider::blas::MatmulRouteCache::load(&route_cache_path) {
			let (vendor_id, device_id, driver_id, driver_version) = vkcache_scope.device_route_scope();
			matmul_route_cache.merge_scope(&legacy, vendor_id, device_id, driver_id, driver_version);
		}

		let handle = RuntimeHandle {
			state: Rc::new(RefCell::new(RuntimeState {
				retirement,
				session: ExecutionSession::new(),
				device,
				next_epoch: 0,
				last_pool_kind: None,
				last_compute_epoch: 0,
				capture_active: false,
				capture_generation: 0,
				secret_scope: None,
				compose_images: RefCell::new(Vec::new()),
				matmul_route_cache,
				matmul_route_section_corrupt,
				#[cfg(feature = "ml")]
				precision_override: std::cell::Cell::new(None),
			})),
		};
		Ok(Self {
			_log_selection: log_selection,
			logger,
			persistence: Rc::new(RuntimePersistence {
				handle: handle.clone(),
			}),
			handle,
			_not_send_sync: PhantomData,
		})
	}

	/// Submit an explicit completion checkpoint to this runtime's compute queue.
	///
	/// Pending eager operations are submitted together as one batch. When no
	/// eager work is pending, an empty checkpoint is submitted. The returned
	/// event completes after that exact queue point. Dropping it does not wait.
	///
	/// # Errors
	///
	/// Returns an error when command recording, submission, or retirement fails,
	/// or when the runtime exhausts its timeline epoch space.
	pub fn checkpoint(&self) -> Result<Event> {
		self.handle.checkpoint(false)
	}

	/// Submit pending eager work with one device timestamp pair around the batch.
	///
	/// Unlike [`Runtime::checkpoint`], this requires at least one pending operation;
	/// there is no meaningful device interval for an empty queue checkpoint.
	///
	/// # Errors
	///
	/// Returns the errors from [`Runtime::checkpoint`], `MissingCapability` when
	/// timestamps are unavailable, or `FailedPrecondition` for an empty batch.
	pub fn checkpoint_timed(&self) -> Result<Event> {
		self.handle.checkpoint(true)
	}

	/// Submit pending eager work bracketed by a device [`Timer`]'s timestamps.
	///
	/// The timer must be initialized for `TimerDomain::Device` on this runtime
	/// and is single-flight: a new tagged submission is rejected while the
	/// previous one is pending. The returned event carries no timing; the
	/// elapsed device duration is committed through [`Timer::commit`].
	///
	/// Donor: `oa::Runtime::submit(oa::Timer*)` in
	/// `oacpp/source/cpp/lib/oa/runtime/runtime/runtime.cpp`.
	///
	/// # Errors
	///
	/// Returns the errors from [`Runtime::checkpoint_timed`], or
	/// `FailedPrecondition` when the timer is host-domain, uninitialized, or
	/// still pending, or `InvalidArgument` when it was initialized by another
	/// runtime.
	pub fn checkpoint_with_timer(&self, timer: &mut Timer) -> Result<Event> {
		let device = self.handle.state.borrow().device.clone();
		timer.prepare_device_submit(&device)?;
		let pair = timer
			.device_pair()
			.expect("device timer was checked")
			.clone();
		let event = self.handle.checkpoint_timed_with(&pair)?;
		timer.attach_event(event.clone());
		Ok(event)
	}

	/// Create a device timestamp pair for a named [`Timer`].
	pub(crate) fn device_timestamp_pair(&self) -> Result<super::TimestampPair> {
		self
			.handle
			.state
			.borrow()
			.device
			.clone()
			.new_timestamp_pair()
	}

	/// Capture an isolated operation sequence as an immutable execution plan.
	///
	/// Capture records but never submits or waits. The returned value may include
	/// matrices produced by the plan; those matrices become observable only after
	/// [`Runtime::submit`] is called for the returned plan.
	///
	/// # Errors
	///
	/// Returns an error when eager work is already pending, capture is nested, the
	/// closure fails, or the closure records no executable work.
	pub fn capture<T>(&self, capture: impl FnOnce() -> Result<T>) -> Result<(ExecutionPlan, T)> {
		let guard = CaptureGuard::begin(self.handle.clone())?;
		let output = capture()?;
		let plan = guard.finish(&[])?;
		Ok((plan, output))
	}

	pub(crate) fn capture_with_initialized_state<T>(
		&self,
		state: &[&Matrix],
		capture: impl FnOnce() -> Result<T>,
	) -> Result<(ExecutionPlan, T)> {
		let snapshots = state
			.iter()
			.map(|value| {
				if !self.owns_matrix(value) {
					return Err(Error::invalid_argument(
						"capture state belongs to another runtime",
					));
				}
				value.storage().initialized_readiness()
			})
			.collect::<Result<Vec<_>>>()?;
		let result = self.capture(capture);
		for (value, previous) in state.iter().zip(snapshots) {
			previous.restore(value.storage());
		}
		result
	}

	pub(crate) fn capture_observed_matrix(
		&self,
		capture: impl FnOnce() -> Result<Matrix>,
	) -> Result<(ExecutionPlan, Matrix)> {
		let guard = CaptureGuard::begin(self.handle.clone())?;
		let output = capture()?;
		let plan = guard.finish(&[&output])?;
		Ok((plan, output))
	}

	pub(crate) fn capture_observed_training_matrix_preserving<O>(
		&self,
		capture: impl FnOnce() -> Result<O>,
		observed: impl Fn(&O) -> Vec<&Matrix>,
	) -> Result<CaptureAttempt<O>> {
		let guard = CaptureGuard::begin(self.handle.clone())?;
		let output = capture()?;
		let observed = observed(&output);
		Ok(match guard.finish_preserving(&observed) {
			Ok(plan) => CaptureAttempt::Captured {
				plan: Box::new(plan),
				output,
			},
			Err(error) => CaptureAttempt::Rejected { error, output },
		})
	}

	/// Submit an immutable execution plan to its originating runtime.
	///
	/// Any pending eager batch is submitted first. The returned event identifies
	/// exact completion of this plan replay. Submission does not wait.
	///
	/// # Errors
	///
	/// Returns an error when the plan belongs to another runtime, capture is active,
	/// eager flushing fails, or command recording, submission, or retirement fails.
	pub fn submit(&self, plan: &ExecutionPlan) -> Result<Event> {
		self.handle.submit_plan(plan, false)
	}

	/// Submit a plan with one device timestamp pair around its complete graph.
	///
	/// The returned event exposes the device duration through
	/// [`Event::try_device_duration`] and [`Event::device_duration`]. Timing adds
	/// instrumentation only to this replay and does not wait.
	///
	/// # Errors
	///
	/// Returns the errors from [`Runtime::submit`], or `MissingCapability` when the
	/// selected compute queue cannot provide timestamps.
	pub fn submit_timed(&self, plan: &ExecutionPlan) -> Result<Event> {
		self.handle.submit_plan(plan, true)
	}

	/// Write one record through this runtime's logging session.
	///
	/// Filtered records return successfully without formatting or output.
	///
	/// # Errors
	///
	/// Returns the first retained console or file output failure, or an error if
	/// the logging session has already been closed.
	pub fn log(&self, level: LogLevel, component: LogComponent, text: impl AsRef<str>) -> Result<()> {
		self.logger.write_text(level, component, text.as_ref())
	}

	/// Change this runtime logger's minimum severity.
	pub fn set_log_level(&self, level: LogLevel) {
		self.logger.set_level(level);
	}

	/// Return this runtime logger's current minimum severity.
	pub fn log_level(&self) -> LogLevel {
		self.logger.level()
	}

	/// Return the active log-file path when file output is enabled.
	pub fn log_path(&self) -> Option<std::path::PathBuf> {
		self.logger.path()
	}

	/// Flush this runtime's logging session and report any retained sink failure.
	///
	/// # Errors
	///
	/// Returns the first console or file output failure.
	pub fn flush_log(&self) -> Result<()> {
		self.logger.flush()
	}

	/// Explicitly close this runtime's logging session before releasing the runtime.
	///
	/// Existing values retain the execution services they require, but no longer
	/// have a selected runtime logging session after this call consumes `self`.
	///
	/// # Errors
	///
	/// Returns the first console or file flush failure.
	pub fn close(self) -> Result<()> {
		if crate::EnvFlag::is_set("OA_JIT_TRACE") {
			crate::log_info!(
				LogComponent::COMPUTE,
				"fusion census {}",
				self.fusion_stats()
			);
			let state = self.handle.state.borrow();
			let census = state.device.fusion_census();
			crate::log_info!(
				LogComponent::COMPUTE,
				"fusion host_ns {}",
				census.fusion_ns()
			);
			for stats in census.pair_diagnostics() {
				crate::log_info!(LogComponent::COMPUTE, "fusion pair {stats}");
			}
			for stats in census.merge_diagnostics() {
				crate::log_info!(LogComponent::COMPUTE, "fusion merge {stats}");
			}
		}
		crate::log_info!(LogComponent::OWNERSHIP, "closing Vulkan compute runtime");
		self.logger.close()
	}

	pub(crate) fn handle(&self) -> RuntimeHandle {
		self.handle.clone()
	}
}

impl Drop for RuntimePersistence {
	fn drop(&mut self) {
		// One Runtime-owned persistence point: gather subsystem snapshots while
		// the device is live, then merge them into the scoped `.vkcache`
		// envelope under its atomic writer policy. The cache is disposable
		// qualified state — a borrow, query or I/O failure never fails runtime
		// destruction and never replaces committed observations.
		let snapshot = self.handle.state.try_borrow().ok().map(|state| {
			let scope = super::device::logical::vkcache::VkCacheScope::new(state.device.physical());
			let driver = state.device.pipeline_cache_data();
			let jit = state.device.jit_section_updates();
			let (vendor_id, device_id, driver_id, driver_version) = scope.device_route_scope();
			let gemm = if state.matmul_route_section_corrupt {
				// The loaded section failed its inner codec; preserve whatever
				// qualified records it may still hold for another writer.
				None
			} else {
				Some(state.matmul_route_cache.serialize_scope(
					vendor_id,
					device_id,
					driver_id,
					driver_version,
				))
			};
			(scope, driver, gemm, jit)
		});
		let Some((scope, driver, gemm, jit)) = snapshot else {
			return;
		};
		let mut updates = Vec::with_capacity(2);
		if let Some(blob) = driver {
			updates.push(super::device::logical::vkcache::SectionUpdate::replace(
				super::device::logical::vkcache::SECTION_DRIVER_PIPELINE_CACHE,
				1,
				blob,
			));
		}
		match gemm {
			Some(Some(payload)) => {
				updates.push(super::device::logical::vkcache::SectionUpdate::replace(
					super::device::logical::vkcache::SECTION_GEMM_MEASURED_ROUTES,
					1,
					payload,
				));
			}
			Some(None) => {
				updates.push(super::device::logical::vkcache::SectionUpdate::remove(
					super::device::logical::vkcache::SECTION_GEMM_MEASURED_ROUTES,
				));
			}
			None => {}
		}
		updates.extend(jit);
		if updates.is_empty() {
			return;
		}
		let path = scope.path();
		if super::device::logical::vkcache::update(&path, &scope, &updates).is_ok() {
			// The scoped artifact committed; the legacy raw driver blob has
			// been imported or superseded and is never written again.
			let _ = crate::Filesystem::remove_file(
				&super::device::logical::pipeline::legacy_pipeline_cache_path(),
			);
		}
	}
}

impl RuntimeHandle {
	pub(crate) fn device_info(&self) -> crate::DeviceInfo {
		self.state.borrow().device.device_info()
	}

	/// Borrow the selected device for resource creation and admission checks.
	pub(crate) fn descriptor_write_count(&self) -> u64 {
		self.state.borrow().device.descriptor_write_count()
	}

	pub(crate) fn device(&self) -> Arc<Device> {
		self.state.borrow().device.clone()
	}

	/// Record one extension-kernel dispatch admitted through `oa::compute`.
	/// See [`ExecutionSession::record_extension`].
	pub(crate) fn record_extension(
		&self,
		kernel: &crate::compute::Kernel,
		buffers: &[BufferBinding<'_>],
		push_constants: &[PushConstant],
		workgroups: [u32; 3],
	) -> Result<()> {
		let mut state = self.state.borrow_mut();
		let device = state.device.clone();
		state
			.session
			.record_extension(&device, kernel, buffers, push_constants, workgroups)
	}

	pub(in crate::runtime) fn fusion_stats(&self) -> super::FusionStats {
		self.state.borrow().device.fusion_census().snapshot()
	}

	/// Add one captured plan's DNN partition outcomes to the fusion census.
	pub(in crate::runtime) fn record_dnn_partitions(&self, applied: u32, fallback: u32) {
		self
			.state
			.borrow()
			.device
			.fusion_census()
			.dnn(applied, fallback);
	}

	/// The admission profile of the selected device — whether descriptor
	/// indices baked into fused op tapes are bound-slot positions
	/// (Compatibility) or global heap indices (Core).
	pub(in crate::runtime) fn execution_profile(&self) -> super::device::features::ExecutionProfile {
		self.state.borrow().device.physical().profile
	}

	/// Snapshot the device facts matmul planning reads.
	///
	/// The contract records queried limits plus the *enabled* capability
	/// surface so candidate legality never claims a feature that device
	/// admission left disabled.
	pub(in crate::runtime) fn matmul_device_contract(
		&self,
	) -> super::dna::provider::blas::MatmulDeviceContract {
		super::dna::provider::blas::MatmulDeviceContract::from_device(
			self.state.borrow().device.as_ref(),
		)
	}

	/// Whether the enabled device capability surface admits FP16-storage
	/// lowering (`shaderFloat16` + 16-bit storage-buffer access). Reports the
	/// device contract only — the caller decides how a request is resolved.
	pub(crate) fn fp16_storage_capable(&self) -> bool {
		self.matmul_device_contract().caps_mask & super::dna::provider::blas::CAP_F16_STORAGE != 0
	}

	/// Return the active runtime-scoped precision override, if a
	/// [`crate::ml::PrecisionScope`] is entered on this runtime.
	#[cfg(feature = "ml")]
	pub(crate) fn precision_override(&self) -> Option<crate::ml::StoragePrecision> {
		self.state.borrow().precision_override.get()
	}

	/// Install or restore the runtime-scoped precision override and return the
	/// previous value. Never submits or waits on Vulkan work.
	#[cfg(feature = "ml")]
	pub(crate) fn replace_precision_override(
		&self,
		override_value: Option<crate::ml::StoragePrecision>,
	) -> Option<crate::ml::StoragePrecision> {
		self
			.state
			.borrow()
			.precision_override
			.replace(override_value)
	}

	/// Admits and lazily builds one kernel's pipeline against the live device
	/// contract — the donor's plan revalidation immediately before recording.
	/// Provider-fused dispatches introduce kernels that source nodes never
	/// required, so lowering must admit them here rather than inferring
	/// availability from source-node admission.
	pub(in crate::runtime) fn require_kernel(
		&self,
		kernel: super::dna::kernel::KernelId,
	) -> Result<()> {
		self.state.borrow().device.require_kernel(kernel)
	}

	/// Measured winner recorded for one exact route key, if any.
	///
	/// Returns `None` when the donor's `OA_DISABLE_GEMM_ROUTE_CACHE` opt-out is
	/// set; the flag is read once, matching the donor's cached env semantics.
	pub(in crate::runtime) fn matmul_measured_route(
		&self,
		key: &super::dna::provider::blas::MatmulRouteKey,
	) -> Option<u64> {
		if super::dna::provider::blas::measured_route_cache_disabled() {
			return None;
		}
		self.state.borrow().matmul_route_cache.query(key)
	}

	pub(crate) fn owns_event(&self, event: &Event) -> bool {
		event.comes_from(&self.state.borrow().device)
	}

	/// Upload host RGBA8 bytes directly into a `DEVICE_LOCAL` `NativeRgbaImage`
	/// via a transient AVX-streamed staging buffer, avoiding any retained
	/// duplicate `Matrix` SSBO copy.
	pub(crate) fn upload_native_rgba_bytes(
		&self,
		rgba: &[u8],
		width: u32,
		height: u32,
		srgb: bool,
	) -> Result<Rc<NativeRgbaImage>> {
		let format = if srgb {
			vk::Format::R8G8B8A8_SRGB
		} else {
			vk::Format::R8G8B8A8_UNORM
		};
		let mut state = self.state.borrow_mut();
		if format != vk::Format::R8G8B8A8_UNORM {
			let physical = state.device.physical();
			if physical.graphics_queue_family != Some(physical.compute_queue_family)
				|| !state.device.has_graphics_queue()
			{
				return Err(Error::missing_capability(
					"sampled color image requires one shared compute and graphics queue",
				));
			}
		}
		let staging = state
			.device
			.allocate_mesh_buffer(rgba.len(), vk::BufferUsageFlagBits::TRANSFER_SRC_BIT)?;
		staging.write_and_flush(rgba)?;
		let image = Rc::new(NativeRgbaImage::new(
			&state.device,
			width,
			height,
			format,
			1,
			false,
		)?);
		let command = image.record_upload(staging.raw())?;
		let event = submit_recorded(&mut state, command)?;
		drop(state);
		event.wait()?;
		drop(staging);
		Ok(image)
	}

	/// Deep-copy an existing `NativeRgbaImage` entirely on the GPU without a
	/// host readback or duplicate `Matrix` allocation.
	pub(crate) fn copy_native_rgba_image(
		&self,
		src: &NativeRgbaImage,
	) -> Result<Rc<NativeRgbaImage>> {
		let mut state = self.state.borrow_mut();
		let dst = Rc::new(NativeRgbaImage::new(
			&state.device,
			src.width,
			src.height,
			src.format(),
			src.mip_levels,
			false,
		)?);
		let command = src.record_copy_to(&dst)?;
		let event = submit_recorded(&mut state, command)?;
		drop(state);
		event.wait()?;
		Ok(dst)
	}

	/// Upload a pre-mipped block-compressed (BC1/BC3/BC4/BC5/BC7) or uncompressed
	/// KTX2 image into a `DEVICE_LOCAL` Vulkan image in one batched submit.
	pub(crate) fn upload_native_compressed_mips(
		&self,
		width: u32,
		height: u32,
		format: vk::Format,
		mips: &[&[u8]],
	) -> Result<Rc<NativeRgbaImage>> {
		if mips.is_empty() {
			return Err(Error::invalid_argument(
				"compressed texture upload requires at least one mip level",
			));
		}
		let mut regions = Vec::with_capacity(mips.len());
		let mut total_bytes: usize = 0;
		for (mip, data) in mips.iter().enumerate() {
			let aligned = total_bytes
				.checked_add(15)
				.map(|v| v & !15)
				.ok_or_else(|| Error::out_of_range("compressed texture staging size overflow"))?;
			let w = (width >> mip).max(1);
			let h = (height >> mip).max(1);
			regions.push((mip as u32, aligned as u64, w, h));
			total_bytes = aligned
				.checked_add(data.len())
				.ok_or_else(|| Error::out_of_range("compressed texture staging size overflow"))?;
		}
		let mut state = self.state.borrow_mut();
		let staging = state.device.allocate_mesh_buffer(
			total_bytes.max(16),
			vk::BufferUsageFlagBits::TRANSFER_SRC_BIT,
		)?;
		for (&(_, offset, _, _), data) in regions.iter().zip(mips.iter()) {
			staging.write_at_and_flush(offset as usize, data)?;
		}
		let image = Rc::new(NativeRgbaImage::new_with_base_mip(
			&state.device,
			width,
			height,
			format,
			mips.len() as u32,
			0,
		)?);
		let command = state.device.record_compute_commands(|cmd| {
			image.record_upload_mip_regions_into(cmd, staging.raw(), &regions)
		})?;
		let event = submit_recorded(&mut state, command)?;
		drop(state);
		event.wait()?;
		drop(staging);
		Ok(image)
	}

	/// Allocate a full mip-chain `DEVICE_LOCAL` image and immediately upload only
	/// the coarse placeholder tail (`initial_base_mip..total_mips`), returning a
	/// render-ready image whose finer mips can be promoted progressively via
	/// [`Self::stream_image_mips_async`].
	pub(crate) fn allocate_streamed_image(
		&self,
		width: u32,
		height: u32,
		format: vk::Format,
		total_mips: u32,
		initial_base_mip: u32,
		initial_mips: &[(u32, &[u8])],
	) -> Result<Rc<NativeRgbaImage>> {
		let mut regions = Vec::with_capacity(initial_mips.len());
		let mut total_bytes: usize = 0;
		for &(mip, data) in initial_mips {
			let aligned = total_bytes
				.checked_add(15)
				.map(|v| v & !15)
				.ok_or_else(|| Error::out_of_range("streamed placeholder staging size overflow"))?;
			let w = (width >> mip).max(1);
			let h = (height >> mip).max(1);
			regions.push((mip, aligned as u64, w, h));
			total_bytes = aligned
				.checked_add(data.len())
				.ok_or_else(|| Error::out_of_range("streamed placeholder staging size overflow"))?;
		}
		let mut state = self.state.borrow_mut();
		let staging = state.device.allocate_mesh_buffer(
			total_bytes.max(16),
			vk::BufferUsageFlagBits::TRANSFER_SRC_BIT,
		)?;
		for (&(_, offset, _, _), &(_, data)) in regions.iter().zip(initial_mips.iter()) {
			staging.write_at_and_flush(offset as usize, data)?;
		}
		let image = Rc::new(NativeRgbaImage::new_with_base_mip(
			&state.device,
			width,
			height,
			format,
			total_mips,
			initial_base_mip,
		)?);
		let command = state.device.record_compute_commands(|cmd| {
			image.record_upload_mip_regions_into(cmd, staging.raw(), &regions)
		})?;
		let event = submit_recorded(&mut state, command)?;
		drop(state);
		event.wait()?;
		drop(staging);
		Ok(image)
	}

	/// Submit one budgeted asynchronous batch of finer mip-level uploads across
	/// one or more streamed images in a single staging buffer and command buffer.
	///
	/// The caller must retain the returned `Arc<MeshBuffer>` until the returned
	/// `Event` completes (`event.is_complete()?`), then promote each image via
	/// [`Self::promote_streamed_image_base_mip`].
	pub(crate) fn stream_image_mips_async(
		&self,
		batch: &[(&NativeRgbaImage, u32, &[u8])],
	) -> Result<(Event, Arc<MeshBuffer>)> {
		if batch.is_empty() {
			return Err(Error::invalid_argument(
				"async mip stream batch must not be empty",
			));
		}
		let mut offsets = Vec::with_capacity(batch.len());
		let mut total_bytes: usize = 0;
		for &(_, _, data) in batch {
			let aligned = total_bytes
				.checked_add(15)
				.map(|v| v & !15)
				.ok_or_else(|| Error::out_of_range("async mip stream staging size overflow"))?;
			offsets.push(aligned);
			total_bytes = aligned
				.checked_add(data.len())
				.ok_or_else(|| Error::out_of_range("async mip stream staging size overflow"))?;
		}
		let mut state = self.state.borrow_mut();
		let staging = Arc::new(state.device.allocate_mesh_buffer(
			total_bytes.max(16),
			vk::BufferUsageFlagBits::TRANSFER_SRC_BIT,
		)?);
		for (&offset, &(_, _, data)) in offsets.iter().zip(batch.iter()) {
			staging.write_at_and_flush(offset, data)?;
		}
		let staging_raw = staging.raw();
		let command = state.device.record_compute_commands(|cmd| {
			for (&offset, &(image, mip, _)) in offsets.iter().zip(batch.iter()) {
				let w = (image.width >> mip).max(1);
				let h = (image.height >> mip).max(1);
				image.record_upload_mip_regions_into(cmd, staging_raw, &[(mip, offset as u64, w, h)])?;
			}
			Ok(())
		})?;
		let event = submit_recorded_with_waits(&mut state, command, &[])?;
		Ok((event, staging))
	}

	/// Request a background JIT-specialized `scene_post` graphics pipeline for
	/// `post_flags`. Returns `None` while compiling (zero hitch; caller uses the
	/// precompiled uber-shader) and `Some(Arc<GraphicsPipeline>)` once ready.
	pub(crate) fn jit_admit_scene_post_pipeline(
		&self,
		post_flags: u32,
		sampler_layout: vk::DescriptorSetLayout,
		scene_layout: vk::DescriptorSetLayout,
	) -> Option<Arc<GraphicsPipeline>> {
		let state = self.state.borrow();
		state
			.device
			.jit_admit_scene_post_pipeline(post_flags, sampler_layout, scene_layout)
	}

	pub(crate) fn jit_admit_scene_post_compute_pipeline(
		&self,
		post_flags: u32,
		sampler_layout: vk::DescriptorSetLayout,
		scene_layout: vk::DescriptorSetLayout,
	) -> Option<Arc<ComputePipeline>> {
		let state = self.state.borrow();
		state
			.device
			.jit_admit_scene_post_compute_pipeline(post_flags, sampler_layout, scene_layout)
	}

	/// Request a background JIT-specialized `surface` fragment pipeline for an
	/// editor node-graph material (see `Device::jit_admit_surface_graph`).
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn jit_admit_surface_graph(
		&self,
		feat_flags: u32,
		statements: &str,
		cull_back: bool,
		mrt: bool,
		blend: bool,
		samples: vk::SampleCountFlags,
		scene_layout: vk::DescriptorSetLayout,
		surface_layout: vk::PipelineLayout,
	) -> Option<Arc<GraphicsPipeline>> {
		let state = self.state.borrow();
		state.device.jit_admit_surface_graph(
			feat_flags,
			statements,
			cull_back,
			mrt,
			blend,
			samples,
			scene_layout,
			surface_layout,
		)
	}

	/// Request a background JIT-specialized `surface` fragment pipeline for a
	/// standard (non-graph) material keyed by `OA_SPECIALIZED_SURFACE_FLAGS`
	/// (see `Device::jit_admit_surface_features`).
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn jit_admit_surface_features(
		&self,
		feat_flags: u32,
		cull_back: bool,
		mrt: bool,
		blend: bool,
		samples: vk::SampleCountFlags,
		scene_layout: vk::DescriptorSetLayout,
		surface_layout: vk::PipelineLayout,
	) -> Option<Arc<GraphicsPipeline>> {
		let state = self.state.borrow();
		state.device.jit_admit_surface_features(
			feat_flags,
			cull_back,
			mrt,
			blend,
			samples,
			scene_layout,
			surface_layout,
		)
	}

	/// True while any graphics shader specialization is compiling or waiting
	/// to publish on the next frame.
	pub(crate) fn has_pending_graphics_jit(&self) -> bool {
		let state = self.state.borrow();
		state.device.has_pending_graphics_jit()
	}

	/// True when a background graphics shader compile has finished and is
	/// ready to publish on the next frame submit.
	pub(crate) fn has_ready_graphics_jit(&self) -> bool {
		let state = self.state.borrow();
		state.device.has_ready_graphics_jit()
	}

	/// Number of specialized graphics pipelines published on this runtime's device.
	#[allow(dead_code)]
	pub(crate) fn jit_graphics_specialization_count(&self) -> usize {
		let state = self.state.borrow();
		state.device.jit_graphics_specialization_count()
	}

	/// Closed-loop autotuned OA DNA admission for halo-tiled `groupshared` fused
	/// SSAO/SSGI + H/V bilateral blur.
	pub(crate) fn jit_admit_fused_ss_post(
		&self,
		flags: u32,
		ao_softness: f32,
		half_width: u32,
		half_height: u32,
		fx_layout: vk::DescriptorSetLayout,
		scene_layout: vk::DescriptorSetLayout,
	) -> Option<super::device::logical::specialization::RenderComputeAdmission> {
		let state = self.state.borrow();
		state.device.jit_admit_fused_ss_post(
			flags,
			ao_softness,
			half_width,
			half_height,
			fx_layout,
			scene_layout,
		)
	}

	/// Inspect closed-loop GPU route observation summary for `signature`.
	#[allow(dead_code)]
	pub(crate) fn jit_route_observation(
		&self,
		signature: u64,
	) -> Option<super::device::logical::specialization::RouteObservationSummary> {
		let state = self.state.borrow();
		state.device.jit_route_observation(signature)
	}

	/// Allocate a VMA-aliased pool of disjoint-lifetime transient render
	/// attachments on this runtime's device.
	#[allow(dead_code)]
	pub(in crate::runtime) fn allocate_transient_attachments(
		&self,
		specs: &[TransientImageSpec],
	) -> Result<TransientAttachmentPool> {
		let state = self.state.borrow();
		TransientAttachmentPool::new(&state.device, specs)
	}

	/// Create a promoted view of a streamed image with a finer `base_mip` once
	/// its asynchronous upload `Event` has completed.
	pub(crate) fn promote_streamed_image_base_mip(
		&self,
		image: &NativeRgbaImage,
		new_base_mip: u32,
	) -> Result<Rc<NativeRgbaImage>> {
		Ok(Rc::new(image.with_base_mip_view(new_base_mip)?))
	}

	pub(crate) fn upload_native_rgba_image(
		&self,
		storage: &Storage,
		width: u32,
		height: u32,
		srgb: bool,
	) -> Result<Rc<NativeRgbaImage>> {
		self.upload_native_rgba_texture(storage, width, height, srgb, false)
	}

	pub(crate) fn upload_native_rgba_texture(
		&self,
		storage: &Storage,
		width: u32,
		height: u32,
		srgb: bool,
		mipmapped: bool,
	) -> Result<Rc<NativeRgbaImage>> {
		let format = if srgb {
			vk::Format::R8G8B8A8_SRGB
		} else {
			vk::Format::R8G8B8A8_UNORM
		};
		self.upload_native_image(storage, width, height, format, mipmapped)
	}

	#[cfg(feature = "viewer")]
	pub(crate) fn upload_native_hdr_image(
		&self,
		storage: &Storage,
		width: u32,
		height: u32,
	) -> Result<Rc<NativeRgbaImage>> {
		self.upload_native_image(
			storage,
			width,
			height,
			vk::Format::R16G16B16A16_SFLOAT,
			true,
		)
	}

	/// Bake a [`crate::render::EnvironmentLight`] dome into a mipmapped RGBA16F
	/// equirectangular image via `env_bake.comp.slang`, synchronously.
	///
	/// Returns the dome with all levels in SHADER_READ_ONLY layout.
	///
	/// # Errors
	/// Returns an error when the device lacks storage-image support for
	/// R16G16B16A16, when pipeline/descriptor creation fails, or when the
	/// bake submission fails.
	#[cfg(feature = "viewer")]
	pub(crate) fn bake_environment_dome(
		&self,
		environment: &crate::render::EnvironmentLight,
	) -> Result<Rc<NativeRgbaImage>> {
		const ENV_BAKE_WIDTH: u32 = 1024;
		const ENV_BAKE_HEIGHT: u32 = 512;
		let mut state = self.state.borrow_mut();
		let device = Arc::clone(&state.device);
		let can_blit = device.has_graphics_queue()
			&& device.physical().graphics_queue_family == Some(device.physical().compute_queue_family)
			&& device.optimal_format_supports(
				vk::Format::R16G16B16A16_SFLOAT,
				vk::FormatFeatureFlagBits::BLIT_SRC_BIT
					| vk::FormatFeatureFlagBits::BLIT_DST_BIT
					| vk::FormatFeatureFlagBits::SAMPLED_IMAGE_FILTER_LINEAR_BIT,
			);
		let mip_levels = if can_blit {
			ENV_BAKE_WIDTH.max(ENV_BAKE_HEIGHT).ilog2() + 1
		} else {
			1
		};
		let image = Rc::new(NativeRgbaImage::new(
			&device,
			ENV_BAKE_WIDTH,
			ENV_BAKE_HEIGHT,
			vk::Format::R16G16B16A16_SFLOAT,
			mip_levels,
			true,
		)?);
		let level_view = image.create_level_zero_view()?;
		// Pack the EnvBakePush layout (four float4 slots, 64 bytes).
		let mut push = [0u8; 64];
		let mut put = |index: usize, values: &[f32]| {
			for (slot, value) in values.iter().enumerate() {
				push[index * 4 + slot * 4..index * 4 + slot * 4 + 4].copy_from_slice(&value.to_le_bytes());
			}
		};
		let (mode, sun, params) = match environment.kind {
			crate::render::EnvironmentLightType::Physical => {
				let physical = &environment.physical;
				(
					0.0_f32,
					physical.sun_direction(),
					[
						physical.turbidity,
						physical.ground_albedo,
						(physical.sun_angular_diameter_degrees * 0.5).to_radians(),
						physical.sun_intensity,
					],
				)
			}
			_ => (1.0, [0.0, 1.0, 0.0], [0.0; 4]),
		};
		let studio = &environment.studio;
		put(0, &[sun[0], sun[1], sun[2], mode]);
		put(4, &params);
		put(8, &studio.sky_color);
		put(12, &studio.ground_color);
		let (slot, command) = {
			let mut guard = device.env_bake()?;
			let (descriptors, pipeline) = guard
				.as_mut()
				.ok_or_else(|| Error::internal("env-bake pipeline disappeared"))?;
			let (slot, set) = descriptors.write_target(level_view.view)?;
			(slot, image.record_bake(pipeline, set, &push)?)
		};
		let event = submit_recorded_with_waits(&mut state, command, &[])?;
		// Drop `level_view` before the image owner once the bake epoch retires.
		event.retain_until_complete((level_view, image.retain_owner()));
		if let Ok(mut guard) = device.env_bake()
			&& let Some((descriptors, _)) = guard.as_mut()
		{
			descriptors.mark_in_flight(slot, event);
		}
		Ok(image)
	}

	/// Bake the 256x256 split-sum BRDF integration LUT
	/// (`scene_env_brdf.comp.slang`): out.rg = (scale, bias) for
	/// `specular = prefiltered * (f0 * scale + bias)`. Baked once per device;
	/// the returned image lands in SHADER_READ_ONLY after one async submit.
	#[cfg(feature = "viewer")]
	pub(crate) fn bake_env_brdf_lut(&self) -> Result<Rc<NativeRgbaImage>> {
		const LUT_SIZE: u32 = 256;
		const LUT_SAMPLES: u32 = 64;
		let mut state = self.state.borrow_mut();
		let device = Arc::clone(&state.device);
		let image = Rc::new(NativeRgbaImage::new(
			&device,
			LUT_SIZE,
			LUT_SIZE,
			vk::Format::R16G16B16A16_SFLOAT,
			1,
			true,
		)?);
		let level_view = image.create_level_zero_view()?;
		let command = {
			let mut guard = device.env_ibl()?;
			let (descriptors, pipeline, _, _) = guard
				.as_mut()
				.ok_or_else(|| Error::internal("env-ibl pipeline disappeared"))?;
			let set = descriptors.write_target(level_view.view)?;
			device.record_compute_commands(|command| {
				let range = vk::ImageSubresourceRange::new()
					.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
					.set_level_count(1)
					.set_layer_count(1);
				let to_general = vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::NONE)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_WRITE_BIT)
					.set_old_layout(vk::ImageLayout::UNDEFINED)
					.set_new_layout(vk::ImageLayout::GENERAL)
					.set_image(image.handle)
					.set_subresource_range(range);
				unsafe {
					device.pipeline_barrier(
						command,
						&vk::DependencyInfo::new()
							.set_image_memory_barriers(&[to_general])
							.map_err(Error::from)?,
					)?;
					device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, pipeline.raw())?;
					device.cmd_bind_descriptor_sets(
						command,
						vk::PipelineBindPoint::COMPUTE,
						pipeline.layout(),
						0,
						&[set],
						&[],
					)?;
					let mut push = [0u8; 16];
					push[..4].copy_from_slice(&LUT_SAMPLES.to_le_bytes());
					device.cmd_push_constants(
						command,
						pipeline.layout(),
						vk::ShaderStageFlagBits::COMPUTE_BIT,
						0,
						&push,
					)?;
					device.cmd_dispatch(command, LUT_SIZE / 8, LUT_SIZE / 8, 1)?;
					device.pipeline_barrier(
						command,
						&vk::DependencyInfo::new()
							.set_image_memory_barriers(&[vk::ImageMemoryBarrier2::new()
								.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
								.set_src_access_mask(vk::AccessFlagBits2::SHADER_WRITE_BIT)
								.set_dst_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
								.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
								.set_old_layout(vk::ImageLayout::GENERAL)
								.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
								.set_image(image.handle)
								.set_subresource_range(range)])
							.map_err(Error::from)?,
					)?;
				}
				Ok(())
			})?
		};
		let event = submit_recorded(&mut state, command)?;
		event.retain_until_complete((level_view, image.retain_owner()));
		Ok(image)
	}

	/// Convolve `dome` into the split-sum IBL resources
	/// (`scene_env_convolve.comp.slang`): a GGX-prefiltered equirect mip chain
	/// (mip 0 = exact copy) plus the cosine-convolved SH9 irradiance
	/// coefficients at `sh_result_offset` inside `sh_buffer`.
	#[cfg(feature = "viewer")]
	pub(crate) fn convolve_environment_dome(
		&self,
		dome: &Rc<NativeRgbaImage>,
	) -> Result<Rc<super::PrefilteredDome>> {
		const CONVOLVE_SAMPLES: u32 = 64;
		let mut state = self.state.borrow_mut();
		let device = Arc::clone(&state.device);
		let mip_levels = dome
			.mip_levels
			.min(super::device::logical::pipeline::render::MAX_ENV_MIPS as u32)
			.max(1);
		let prefiltered = Rc::new(super::PrefilteredDome::new(
			&device,
			dome.width,
			dome.height,
			mip_levels,
		)?);
		let (slot, _sets, command) = {
			let mut guard = device.env_ibl()?;
			let (_, _, descriptors, pipeline) = guard
				.as_mut()
				.ok_or_else(|| Error::internal("env-ibl pipeline disappeared"))?;
			let slot = descriptors.acquire_slot()?;
			let mut sets = Vec::with_capacity(mip_levels as usize);
			for mip in 0..mip_levels as usize {
				sets.push(descriptors.write_mip(
					slot,
					mip,
					dome.view(),
					prefiltered.mip_views[mip],
					prefiltered.sh_buffer,
				)?);
			}
			let command =
				prefiltered.record_convolve(pipeline, dome.as_ref(), &sets, CONVOLVE_SAMPLES)?;
			(slot, sets, command)
		};
		let waits = compute_stage_wait(state.last_compute_epoch);
		let event = submit_recorded_with_waits(&mut state, command, &waits)?;
		event.retain_until_complete((dome.retain_owner(), prefiltered.retain_owner()));
		if let Ok(mut guard) = device.env_ibl()
			&& let Some((_, _, descriptors, _)) = guard.as_mut()
		{
			descriptors.mark_in_flight(slot, event);
		}
		Ok(prefiltered)
	}

	/// Upload a 4-channel FP32 image (e.g. Tier 3 world-space GI probe atlas).
	#[allow(dead_code)]
	pub(crate) fn upload_native_rgba32f_image(
		&self,
		storage: &Storage,
		width: u32,
		height: u32,
	) -> Result<Rc<NativeRgbaImage>> {
		self.upload_native_image(
			storage,
			width,
			height,
			vk::Format::R32G32B32A32_SFLOAT,
			false,
		)
	}

	/// Bake Tier 3 World-Space GI irradiance probes asynchronously on GPU compute
	/// (`scene_gi_probes.comp.slang`) and return the `R32G32B32A32_SFLOAT` probe
	/// atlas already transitioned to `SHADER_READ_ONLY_OPTIMAL`.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn bake_world_gi_gpu(
		&self,
		atlas_width: u32,
		atlas_height: u32,
		probe_count: u32,
		rays_per_probe: u32,
		bounces: u32,
		sky_occlusion: f32,
		params_bytes: &[u8],
		bvh_nodes: &Arc<MeshBuffer>,
		bvh_indices: &Arc<MeshBuffer>,
		bvh_tris: &Arc<MeshBuffer>,
		env_sh: (vk::Buffer, u64),
		prev_atlas: Option<&Rc<NativeRgbaImage>>,
	) -> Result<Rc<NativeRgbaImage>> {
		let mut state = self.state.borrow_mut();
		let device = Arc::clone(&state.device);
		let reuse_prev = prev_atlas
			.filter(|prev| prev.width == atlas_width && prev.height == atlas_height)
			.cloned();
		let atlas_out = match reuse_prev.as_ref() {
			Some(existing) => existing.clone(),
			None => Rc::new(NativeRgbaImage::new(
				&device,
				atlas_width,
				atlas_height,
				vk::Format::R32G32B32A32_SFLOAT,
				1,
				true,
			)?),
		};
		let atlas_a = Rc::new(NativeRgbaImage::new(
			&device,
			atlas_width,
			atlas_height,
			vk::Format::R32G32B32A32_SFLOAT,
			1,
			true,
		)?);
		let atlas_b = Rc::new(NativeRgbaImage::new(
			&device,
			atlas_width,
			atlas_height,
			vk::Format::R32G32B32A32_SFLOAT,
			1,
			true,
		)?);
		let params_ubo = Arc::new(device.allocate_mesh_buffer(
			params_bytes.len().max(16),
			vk::BufferUsageFlagBits::UNIFORM_BUFFER_BIT,
		)?);
		params_ubo.write_and_flush(params_bytes)?;
		let ray_hits_bytes = (probe_count as usize)
			.saturating_mul(rays_per_probe as usize)
			.saturating_mul(32)
			.max(32);
		let ray_hits = Arc::new(device.allocate_device_local_mesh_buffer(
			ray_hits_bytes,
			vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
		)?);
		let face_weights_bytes = (probe_count as usize).saturating_mul(32).max(32);
		let face_weights = Arc::new(device.allocate_device_local_mesh_buffer(
			face_weights_bytes,
			vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
		)?);

		let old_out_layout = if reuse_prev.is_some() {
			vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
		} else {
			vk::ImageLayout::UNDEFINED
		};
		let (slot, command) = {
			let mut guard = device.gi_probes()?;
			let (descriptors, pipeline) = guard
				.as_mut()
				.ok_or_else(|| Error::internal("gi-probes pipeline disappeared"))?;
			let slot = descriptors.acquire_slot()?;
			let sets = descriptors.write_pair(
				slot,
				params_ubo.raw(),
				params_bytes.len() as u64,
				bvh_nodes.raw(),
				bvh_indices.raw(),
				bvh_tris.raw(),
				env_sh,
				ray_hits.raw(),
				face_weights.raw(),
				atlas_out.view(),
				atlas_a.view(),
				atlas_b.view(),
			)?;
			let out_img = atlas_out.handle;
			let a_img = atlas_a.handle;
			let b_img = atlas_b.handle;
			let rays_raw = ray_hits.raw();
			let fw_raw = face_weights.raw();
			let command = device.record_compute_commands(|cmd| {
				let range = vk::ImageSubresourceRange::new()
					.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
					.set_level_count(1)
					.set_layer_count(1);
				let to_general = [
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(if old_out_layout == vk::ImageLayout::UNDEFINED {
							vk::PipelineStageFlagBits2::NONE
						} else {
							vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT
						})
						.set_src_access_mask(if old_out_layout == vk::ImageLayout::UNDEFINED {
							vk::AccessFlagBits2::NONE
						} else {
							vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT
						})
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_dst_access_mask(
							vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
								| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
						)
						.set_old_layout(old_out_layout)
						.set_new_layout(vk::ImageLayout::GENERAL)
						.set_image(out_img)
						.set_subresource_range(range),
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::NONE)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_dst_access_mask(
							vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
								| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
						)
						.set_old_layout(vk::ImageLayout::UNDEFINED)
						.set_new_layout(vk::ImageLayout::GENERAL)
						.set_image(a_img)
						.set_subresource_range(range),
					vk::ImageMemoryBarrier2::new()
						.set_src_stage_mask(vk::PipelineStageFlagBits2::NONE)
						.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
						.set_dst_access_mask(
							vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT
								| vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT,
						)
						.set_old_layout(vk::ImageLayout::UNDEFINED)
						.set_new_layout(vk::ImageLayout::GENERAL)
						.set_image(b_img)
						.set_subresource_range(range),
				];
				let emit_push = |mode: u32, pass_idx: u32| -> Result<()> {
					let mut push = [0u8; 16];
					push[0..4].copy_from_slice(&mode.to_le_bytes());
					push[4..8].copy_from_slice(&pass_idx.to_le_bytes());
					push[8..12].copy_from_slice(&bounces.to_le_bytes());
					unsafe {
						device.cmd_push_constants(
							cmd,
							pipeline.layout(),
							vk::ShaderStageFlagBits::COMPUTE_BIT,
							0,
							&push,
						)?;
					}
					Ok(())
				};
				let img_rw = |img| {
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
						.set_image(img)
						.set_subresource_range(range)
				};
				unsafe {
					device.pipeline_barrier(
						cmd,
						&vk::DependencyInfo::new()
							.set_image_memory_barriers(&to_general)
							.map_err(Error::from)?,
					)?;
					device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline.raw())?;
					device.cmd_bind_descriptor_sets(
						cmd,
						vk::PipelineBindPoint::COMPUTE,
						pipeline.layout(),
						0,
						&[sets[0]],
						&[],
					)?;
					emit_push(0, 1)?;
					device.cmd_dispatch(cmd, probe_count, 1, 1)?;
				}
				if bounces > 1 {
					let buf_barriers = [
						vk::BufferMemoryBarrier2::new()
							.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
							.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
							.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
							.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT)
							.set_buffer(rays_raw)
							.set_size(vk::WHOLE_SIZE),
						vk::BufferMemoryBarrier2::new()
							.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
							.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
							.set_dst_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
							.set_dst_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_READ_BIT)
							.set_buffer(fw_raw)
							.set_size(vk::WHOLE_SIZE),
					];
					let pass1_imgs = [img_rw(out_img), img_rw(a_img), img_rw(b_img)];
					unsafe {
						device.pipeline_barrier(
							cmd,
							&vk::DependencyInfo::new()
								.set_buffer_memory_barriers(&buf_barriers)
								.map_err(Error::from)?
								.set_image_memory_barriers(&pass1_imgs)
								.map_err(Error::from)?,
						)?;
					}
					for pass in 2..=bounces {
						let set_idx = ((pass - 2) & 1) as usize;
						unsafe {
							device.cmd_bind_descriptor_sets(
								cmd,
								vk::PipelineBindPoint::COMPUTE,
								pipeline.layout(),
								0,
								&[sets[set_idx]],
								&[],
							)?;
							emit_push(1, pass)?;
							device.cmd_dispatch(cmd, probe_count, 1, 1)?;
						}
						if pass < bounces || sky_occlusion < 1.0 {
							let next_img = if set_idx == 0 { b_img } else { a_img };
							let step_imgs = [img_rw(out_img), img_rw(next_img)];
							unsafe {
								device.pipeline_barrier(
									cmd,
									&vk::DependencyInfo::new()
										.set_image_memory_barriers(&step_imgs)
										.map_err(Error::from)?,
								)?;
							}
						}
					}
				} else if sky_occlusion < 1.0 {
					let step_imgs = [img_rw(out_img)];
					unsafe {
						device.pipeline_barrier(
							cmd,
							&vk::DependencyInfo::new()
								.set_image_memory_barriers(&step_imgs)
								.map_err(Error::from)?,
						)?;
					}
				}
				if sky_occlusion < 1.0 {
					unsafe {
						device.cmd_bind_descriptor_sets(
							cmd,
							vk::PipelineBindPoint::COMPUTE,
							pipeline.layout(),
							0,
							&[sets[0]],
							&[],
						)?;
						emit_push(2, bounces)?;
						device.cmd_dispatch(cmd, probe_count, 1, 1)?;
					}
				}
				let to_sampled = [vk::ImageMemoryBarrier2::new()
					.set_src_stage_mask(vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT)
					.set_src_access_mask(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT)
					.set_dst_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
					.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
					.set_old_layout(vk::ImageLayout::GENERAL)
					.set_new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
					.set_image(out_img)
					.set_subresource_range(range)];
				unsafe {
					device.pipeline_barrier(
						cmd,
						&vk::DependencyInfo::new()
							.set_image_memory_barriers(&to_sampled)
							.map_err(Error::from)?,
					)?;
				}
				Ok(())
			})?;
			(slot, command)
		};
		let waits = compute_stage_wait(state.last_compute_epoch);
		let event = submit_recorded_with_waits(&mut state, command, &waits)?;
		event.retain_until_complete((
			atlas_out.retain_owner(),
			atlas_a.retain_owner(),
			atlas_b.retain_owner(),
			params_ubo,
			ray_hits,
			face_weights,
			Arc::clone(bvh_nodes),
			Arc::clone(bvh_indices),
			Arc::clone(bvh_tris),
		));
		if let Ok(mut guard) = device.gi_probes()
			&& let Some((descriptors, _)) = guard.as_mut()
		{
			descriptors.mark_in_flight(slot, event);
		}
		Ok(atlas_out)
	}

	/// Upload a batch of RGBA8 textures (with optional GPU mip generation) in a
	/// single command buffer submission and fence wait instead of draining the
	/// GPU queue once per texture.
	/// Upload a batch of RGBA8 textures in a single GPU command buffer.
	///
	/// Each entry specifies `(storage, width, height, needs_srgb, srgb_mips,
	/// needs_linear, linear_mips)`. When an image requires both sRGB and linear
	/// views, a single `MUTABLE_FORMAT` image is allocated and uploaded once
	/// with two aliased views, halving VRAM and transfer bandwidth.
	#[allow(clippy::type_complexity)]
	pub(crate) fn upload_native_rgba_batch(
		&self,
		uploads: &[(&Storage, u32, u32, bool, bool, bool, bool)],
	) -> Result<Vec<(Option<Rc<NativeRgbaImage>>, Option<Rc<NativeRgbaImage>>)>> {
		if uploads.is_empty() {
			return Ok(Vec::new());
		}
		for &(storage, _, _, _, _, _, _) in uploads {
			if storage.needs_flush() {
				self.flush()?;
			}
			storage.wait_ready()?;
		}
		let mut state = self.state.borrow_mut();
		let has_graphics = state.device.has_graphics_queue();
		let same_family = state.device.physical().graphics_queue_family
			== Some(state.device.physical().compute_queue_family);
		let mut results = Vec::with_capacity(uploads.len());
		let mut upload_targets: Vec<(Rc<NativeRgbaImage>, vk::Buffer)> =
			Vec::with_capacity(uploads.len());
		let mip_count = |device: &Device, format: vk::Format, w: u32, h: u32, wanted: bool| -> u32 {
			let can_blit = wanted
				&& has_graphics
				&& same_family
				&& device.optimal_format_supports(
					format,
					vk::FormatFeatureFlagBits::BLIT_SRC_BIT
						| vk::FormatFeatureFlagBits::BLIT_DST_BIT
						| vk::FormatFeatureFlagBits::SAMPLED_IMAGE_FILTER_LINEAR_BIT,
				);
			if can_blit { w.max(h).ilog2() + 1 } else { 1 }
		};
		for &(storage, width, height, needs_srgb, srgb_mips, needs_linear, linear_mips) in uploads {
			let buffer = storage
				.buffer()
				.ok_or_else(|| {
					Error::failed_precondition("native Texture upload requires non-empty storage")
				})?
				.raw();
			if needs_srgb && (!same_family || !has_graphics) {
				return Err(Error::missing_capability(
					"sampled color image requires one shared compute and graphics queue",
				));
			}
			match (needs_srgb, needs_linear) {
				(true, true) => {
					let s_levels = mip_count(
						&state.device,
						vk::Format::R8G8B8A8_SRGB,
						width,
						height,
						srgb_mips,
					);
					let l_levels = mip_count(
						&state.device,
						vk::Format::R8G8B8A8_UNORM,
						width,
						height,
						linear_mips,
					);
					let (srgb_img, linear_img) = NativeRgbaImage::new_mutable_srgb_linear(
						&state.device,
						width,
						height,
						s_levels,
						l_levels,
					)?;
					let srgb_rc = Rc::new(srgb_img);
					let linear_rc = Rc::new(linear_img);
					upload_targets.push((srgb_rc.clone(), buffer));
					results.push((Some(srgb_rc), Some(linear_rc)));
				}
				(true, false) => {
					let levels = mip_count(
						&state.device,
						vk::Format::R8G8B8A8_SRGB,
						width,
						height,
						srgb_mips,
					);
					let srgb_rc = Rc::new(NativeRgbaImage::new(
						&state.device,
						width,
						height,
						vk::Format::R8G8B8A8_SRGB,
						levels,
						false,
					)?);
					upload_targets.push((srgb_rc.clone(), buffer));
					results.push((Some(srgb_rc), None));
				}
				(false, true) => {
					let levels = mip_count(
						&state.device,
						vk::Format::R8G8B8A8_UNORM,
						width,
						height,
						linear_mips,
					);
					let linear_rc = Rc::new(NativeRgbaImage::new(
						&state.device,
						width,
						height,
						vk::Format::R8G8B8A8_UNORM,
						levels,
						false,
					)?);
					upload_targets.push((linear_rc.clone(), buffer));
					results.push((None, Some(linear_rc)));
				}
				(false, false) => results.push((None, None)),
			}
		}
		if !upload_targets.is_empty() {
			let command = state.device.record_compute_commands(|cmd| {
				for (image, buffer) in &upload_targets {
					image.record_upload_into(cmd, *buffer)?;
				}
				Ok(())
			})?;
			let event = submit_recorded(&mut state, command)?;
			drop(state);
			event.wait()?;
		}
		Ok(results)
	}

	/// Read back mip level 0 of an uploaded RGBA8 `NativeRgbaImage` on demand
	/// (used for `Texture::read_rgba8` and USD export without retaining
	/// permanent duplicate CPU/SSBO texture copies).
	pub(crate) fn readback_native_rgba_level_zero(&self, image: &NativeRgbaImage) -> Result<Vec<u8>> {
		let byte_len = usize::try_from(image.width)
			.ok()
			.and_then(|w| {
				usize::try_from(image.height)
					.ok()
					.and_then(|h| w.checked_mul(h))
			})
			.and_then(|px| px.checked_mul(4))
			.ok_or_else(|| Error::out_of_range("texture readback size overflows usize"))?;
		let mut state = self.state.borrow_mut();
		let readback = Storage::new_from_bytes(&state.device, &vec![0_u8; byte_len])?;
		let readback_buffer = readback
			.buffer()
			.ok_or_else(|| Error::internal("non-empty texture readback has no Vulkan buffer"))?
			.raw();
		let command = image.record_readback_level_zero(readback_buffer)?;
		let event = submit_recorded(&mut state, command)?;
		readback.mark_submitted(event.clone());
		drop(state);
		event.wait()?;
		let mut out = vec![0_u8; byte_len];
		readback.read_prefix(&mut out)?;
		Ok(out)
	}

	fn upload_native_image(
		&self,
		storage: &Storage,
		width: u32,
		height: u32,
		format: vk::Format,
		mipmapped: bool,
	) -> Result<Rc<NativeRgbaImage>> {
		// Host-written storage has no GPU producer. Device-produced storage
		// still flushes and waits for its exact producing event.
		if storage.needs_flush() {
			self.flush()?;
		}
		storage.wait_ready()?;
		let mut state = self.state.borrow_mut();
		if format != vk::Format::R8G8B8A8_UNORM {
			let physical = state.device.physical();
			if physical.graphics_queue_family != Some(physical.compute_queue_family)
				|| !state.device.has_graphics_queue()
			{
				return Err(Error::missing_capability(
					"sampled color image requires one shared compute and graphics queue",
				));
			}
		}
		let can_blit = mipmapped
			&& state.device.has_graphics_queue()
			&& state.device.physical().graphics_queue_family
				== Some(state.device.physical().compute_queue_family)
			&& state.device.optimal_format_supports(
				format,
				vk::FormatFeatureFlagBits::BLIT_SRC_BIT
					| vk::FormatFeatureFlagBits::BLIT_DST_BIT
					| vk::FormatFeatureFlagBits::SAMPLED_IMAGE_FILTER_LINEAR_BIT,
			);
		let mip_levels = if can_blit {
			width.max(height).ilog2() + 1
		} else {
			1
		};
		let image = Rc::new(NativeRgbaImage::new(
			&state.device,
			width,
			height,
			format,
			mip_levels,
			false,
		)?);
		let buffer = storage
			.buffer()
			.ok_or_else(|| {
				Error::failed_precondition("native Texture upload requires non-empty storage")
			})?
			.raw();
		let command = image.record_upload(buffer)?;
		let event = submit_recorded(&mut state, command)?;
		drop(state);
		event.wait()?;
		Ok(image)
	}

	pub(crate) fn same_as(&self, other: &Self) -> bool {
		Rc::ptr_eq(&self.state, &other.state)
	}

	/// Create a `GraphicsPipeline` for the vertex-color lit 3D renderer.
	pub(crate) fn create_graphics_pipeline(&self) -> Result<GraphicsPipeline> {
		self.state.borrow().device.create_graphics_pipeline()
	}

	/// Allocate a host-visible persistently-mapped mesh buffer.
	pub(crate) fn allocate_mesh_buffer(
		&self,
		size: usize,
		usage: vk::BufferUsageFlags,
	) -> Result<MeshBuffer> {
		self.state.borrow().device.allocate_mesh_buffer(size, usage)
	}

	/// Upload one or more static geometry buffers into `DEVICE_LOCAL` memory in a
	/// single batched staging allocation and command submission.
	pub(crate) fn upload_static_mesh_buffers(
		&self,
		uploads: &[(&[u8], vk::BufferUsageFlags)],
	) -> Result<Vec<Rc<MeshBuffer>>> {
		if uploads.is_empty() {
			return Ok(Vec::new());
		}
		let mut offsets = Vec::with_capacity(uploads.len());
		let mut total_bytes: usize = 0;
		for &(bytes, _) in uploads {
			if bytes.is_empty() {
				return Err(Error::invalid_argument(
					"static mesh upload requires non-empty data",
				));
			}
			let aligned = total_bytes
				.checked_add(15)
				.map(|v| v & !15)
				.ok_or_else(|| Error::out_of_range("static mesh staging size overflow"))?;
			offsets.push(aligned);
			total_bytes = aligned
				.checked_add(bytes.len())
				.ok_or_else(|| Error::out_of_range("static mesh staging size overflow"))?;
		}
		let mut state = self.state.borrow_mut();
		let staging = state
			.device
			.allocate_mesh_buffer(total_bytes, vk::BufferUsageFlagBits::TRANSFER_SRC_BIT)?;
		let mut destinations = Vec::with_capacity(uploads.len());
		for (&(bytes, usage), &offset) in uploads.iter().zip(&offsets) {
			staging.write_at_offset(offset, bytes)?;
			destinations.push(Rc::new(
				state
					.device
					.allocate_device_local_mesh_buffer(bytes.len(), usage)?,
			));
		}
		staging.flush_range(0, total_bytes)?;
		let staging_raw = staging.raw();
		let command = state.device.record_compute_commands(|cmd| {
			for ((dst, &(bytes, _)), &offset) in destinations.iter().zip(uploads).zip(&offsets) {
				let region = vk::BufferCopy::new()
					.set_src_offset(offset as u64)
					.set_dst_offset(0)
					.set_size(bytes.len() as u64);
				// SAFETY: staging and destination ranges are valid and non-overlapping;
				// staging stays alive until `event.wait()` completes below.
				unsafe {
					state.device.cmd_copy_buffer(
						cmd,
						staging_raw,
						dst.raw(),
						std::slice::from_ref(&region),
					)?;
				}
			}
			Ok(())
		})?;
		let event = submit_recorded(&mut state, command)?;
		drop(state);
		event.wait()?;
		drop(staging);
		Ok(destinations)
	}

	/// Allocate one `RenderTarget` with optional full-resolution color readback.
	pub(crate) fn allocate_render_target_with_readback(
		&self,
		width: u32,
		height: u32,
		color_readback: bool,
	) -> Result<RenderTarget> {
		let state = self.state.borrow();
		RenderTarget::new_with_readback(&state.device, width, height, color_readback)
	}

	/// Copy immutable command entry points before recording borrows RuntimeState.
	/// This retains no additional device owner or mutable execution state.
	pub(crate) fn ui_sync_commands(&self) -> super::SyncCommands {
		self.state.borrow().device.sync_commands().clone()
	}

	/// Copy the dynamic-rendering dispatch table for UI raster recording.
	pub(crate) fn ui_rendering_commands(&self) -> super::RenderingCommands {
		self.state.borrow().device.rendering_commands()
	}

	pub(crate) fn require_ui_bindings(&self) -> Result<()> {
		self.state.borrow().device.require_ui_bindings()
	}

	pub(crate) fn prepare_ui_sources(&self) -> Result<()> {
		self.flush_impl(FlushTiming::Untimed)?;
		Ok(())
	}

	pub(in crate::runtime) fn validate_ui_presentation(&self, device: &Arc<Device>) -> Result<()> {
		let state = self.state.borrow();
		if !Arc::ptr_eq(&state.device, device) {
			return Err(Error::invalid_argument(
				"UI and Presenter belong to different Runtimes",
			));
		}
		if device.physical().graphics_queue_family != Some(device.physical().compute_queue_family) {
			return Err(Error::missing_capability(
				"UI presentation requires the unified compute/graphics family selected by RuntimeRequirements::presentation",
			));
		}
		Ok(())
	}

	pub(crate) fn ui_buffer_info(&self, storage: &Storage) -> Result<vk::DescriptorBufferInfo> {
		let state = self.state.borrow();
		if !storage.belongs_to(&state.device) {
			return Err(Error::invalid_argument(
				"UI source belongs to another Runtime",
			));
		}
		let buffer = storage
			.buffer()
			.ok_or_else(|| Error::invalid_argument("UI source is empty"))?;
		Ok(
			vk::DescriptorBufferInfo::new()
				.set_buffer(buffer.raw())
				.set_range(buffer.size()),
		)
	}

	/// Run `f` while holding the primary pipeline-cache synchronization lock.
	///
	/// `f` receives the primary cache handle (`NULL` when no driver cache is
	/// present). Holding the lock across every `vkCreate*Pipelines` call inside
	/// `f` satisfies Vulkan's external-synchronization requirement for the
	/// shared cache.
	///
	/// # Errors
	/// Returns an error when the pipeline-creation lock is poisoned or `f`
	/// fails.
	pub(crate) fn with_pipeline_cache<T>(
		&self,
		f: impl FnOnce(vk::PipelineCache) -> Result<T>,
	) -> Result<T> {
		let state = self.state.borrow();
		let cache = state.device.pipeline_cache()?;
		f(cache.raw())
	}

	/// Return retained shared ownership of the Vulkan device for command recording.
	pub(crate) fn raw_device(&self) -> Arc<vk::Device> {
		self.state.borrow().device.raw_arc()
	}

	/// Create a device-local R8G8B8A8_UNORM color-attachment image and its view.
	/// Returns `(raw_image, view)`; the allocation and view are retired by
	/// `destroy_compose_image`.
	pub(crate) fn create_compose_image(
		&self,
		width: u32,
		height: u32,
	) -> Result<(vk::Image, vk::ImageView)> {
		let state = self.state.borrow();
		let device = &state.device;
		let image_info = vk::ImageCreateInfo::new()
			.set_image_type(vk::ImageType::_2D)
			.set_format(vk::Format::R8G8B8A8_UNORM)
			.set_extent(vk::Extent3D {
				width,
				height,
				depth: 1,
			})
			.set_mip_levels(1)
			.set_array_layers(1)
			.set_samples(vk::SampleCountFlagBits::_1_BIT)
			.set_tiling(vk::ImageTiling::OPTIMAL)
			.set_usage(
				vk::ImageUsageFlagBits::COLOR_ATTACHMENT_BIT
					| vk::ImageUsageFlagBits::TRANSFER_SRC_BIT
					| vk::ImageUsageFlagBits::TRANSFER_DST_BIT,
			)
			.set_sharing_mode(vk::SharingMode::EXCLUSIVE)
			.set_initial_layout(vk::ImageLayout::UNDEFINED);
		let alloc_info =
			vk::mem::AllocationCreateInfo::new().set_usage(vk::mem::MemoryUsage::PreferDevice);
		let (image, mut alloc) = unsafe {
			device
				.allocator()
				.with_allocator(|a| a.create_image_with_options(&image_info, &alloc_info))
		}
		.map_err(|source| Error::backend_failure("Vulkan", "UI compose image allocation", source))?
		.map_err(Error::from)?;
		let view_info = vk::ImageViewCreateInfo::new()
			.set_image(image)
			.set_view_type(vk::ImageViewType::_2D)
			.set_format(vk::Format::R8G8B8A8_UNORM)
			.set_subresource_range(
				vk::ImageSubresourceRange::new()
					.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
					.set_level_count(1)
					.set_layer_count(1),
			);
		let view = match unsafe { device.create_image_view(&view_info, None) } {
			Ok(view) => view,
			Err(source) => {
				unsafe {
					device
						.allocator()
						.with_allocator(|a| a.destroy_image(image, &mut alloc))
				}??;
				return Err(Error::backend_failure(
					"Vulkan",
					"UI compose image view creation",
					source,
				));
			}
		};
		// The allocation and view live in the runtime registry; the UI layer
		// owns the image lifetime and calls destroy_compose_image.
		state
			.compose_images
			.borrow_mut()
			.push(ComposeImageEntry { image, view, alloc });
		Ok((image, view))
	}

	/// Destroy the compose image, its view, and its allocation.
	pub(crate) fn destroy_compose_image(&self, raw_image: vk::Image) {
		if let Ok(state) = self.state.try_borrow() {
			let mut entries = state.compose_images.borrow_mut();
			if let Some(pos) = entries.iter().position(|e| e.image == raw_image) {
				let mut entry = entries.swap_remove(pos);
				unsafe {
					let _ = state.device.destroy_image_view(entry.view, None);
					let _ = state
						.device
						.allocator()
						.destroy_image(entry.image, &mut entry.alloc);
				}
			}
		}
	}

	/// Return the bindless storage-buffer index for runtime-owned storage.
	pub(crate) fn storage_descriptor_index(&self, storage: &Storage) -> Result<u32> {
		let state = self.state.borrow();
		let buffer = storage
			.buffer()
			.ok_or_else(|| Error::invalid_argument("UI source storage must not be empty"))?;
		if !storage.belongs_to(&state.device) {
			return Err(Error::invalid_argument(
				"UI source storage belongs to a different Runtime",
			));
		}
		Ok(buffer.descriptor_index())
	}

	/// Record one UI raster composition followed by an exact RGBA8 readback.
	///
	/// The pass records on the graphics pool: `record` draws into `image` as a
	/// color attachment, then the same command buffer transitions it to
	/// TRANSFER_SRC and copies it into the returned readback storage.
	/// This is the private Vulkan seam used by the backend-neutral UI API. The
	/// returned storage becomes host-observable after the returned event completes.
	pub(crate) fn submit_ui_readback(
		&self,
		image: vk::Image,
		width: u32,
		height: u32,
		record: impl FnOnce(&vk::Device, vk::CommandBuffer) -> Result<()>,
	) -> Result<(Event, Storage)> {
		let byte_len = usize::try_from(width)
			.ok()
			.and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
			.and_then(|pixels| pixels.checked_mul(4))
			.ok_or_else(|| Error::out_of_range("UI readback byte count overflows usize"))?;
		let mut state = self.state.borrow_mut();
		let readback = Storage::new_from_bytes(&state.device, &vec![0_u8; byte_len])?;
		let readback_buffer = readback
			.buffer()
			.ok_or_else(|| Error::internal("non-empty UI readback has no Vulkan buffer"))?
			.raw();
		let device = state.device.clone();
		let command = device.record_presentation_commands(|command_buffer| {
			record(device.raw(), command_buffer)?;
			let range = vk::ImageSubresourceRange::new()
				.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
				.set_level_count(1)
				.set_layer_count(1);
			let to_copy = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
				.set_old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
				.set_new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
				.set_image(image)
				.set_subresource_range(range);
			unsafe {
				device.pipeline_barrier(
					command_buffer,
					&(vk::DependencyInfo::new()
						.set_image_memory_barriers(std::slice::from_ref(&to_copy))
						.map_err(Error::from)?),
				)?;
				device.cmd_copy_image_to_buffer(
					command_buffer,
					image,
					vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
					readback_buffer,
					&[vk::BufferImageCopy::new()
						.set_image_subresource(
							vk::ImageSubresourceLayers::new()
								.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
								.set_layer_count(1),
						)
						.set_image_extent(vk::Extent3D {
							width,
							height,
							depth: 1,
						})],
				)?;
			}
			Ok(())
		})?;
		let event = submit_recorded(&mut state, command)?;
		readback.mark_submitted(event.clone());
		Ok((event, readback))
	}

	/// On-demand one-shot GPU→host readback of a `RenderTarget`'s color image
	/// for interactive targets allocated without persistent host readback.
	pub(crate) fn readback_render_target_color(&self, target: &RenderTarget) -> Result<Vec<u8>> {
		let byte_len = usize::try_from(target.width)
			.ok()
			.and_then(|w| {
				usize::try_from(target.height)
					.ok()
					.and_then(|h| w.checked_mul(h))
			})
			.and_then(|pixels| pixels.checked_mul(4))
			.ok_or_else(|| Error::out_of_range("render target readback size overflows usize"))?;
		let mut state = self.state.borrow_mut();
		let readback = Storage::new_from_bytes(&state.device, &vec![0_u8; byte_len])?;
		let readback_buffer = readback
			.buffer()
			.ok_or_else(|| Error::internal("non-empty render target readback has no Vulkan buffer"))?
			.raw();
		let device = state.device.clone();
		let image = target.color_image;
		let old_layout = target.color_layout;
		let width = target.width;
		let height = target.height;
		let command = device.record_presentation_commands(|command_buffer| {
			let range = vk::ImageSubresourceRange::new()
				.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
				.set_level_count(1)
				.set_layer_count(1);
			let to_copy = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
				.set_old_layout(old_layout)
				.set_new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
				.set_image(image)
				.set_subresource_range(range);
			let restore = vk::ImageMemoryBarrier2::new()
				.set_src_stage_mask(vk::PipelineStageFlagBits2::COPY_BIT)
				.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_READ_BIT)
				.set_dst_stage_mask(vk::PipelineStageFlagBits2::FRAGMENT_SHADER_BIT)
				.set_dst_access_mask(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT)
				.set_old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
				.set_new_layout(old_layout)
				.set_image(image)
				.set_subresource_range(range);
			unsafe {
				device.pipeline_barrier(
					command_buffer,
					&(vk::DependencyInfo::new()
						.set_image_memory_barriers(std::slice::from_ref(&to_copy))
						.map_err(Error::from)?),
				)?;
				device.cmd_copy_image_to_buffer(
					command_buffer,
					image,
					vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
					readback_buffer,
					&[vk::BufferImageCopy::new()
						.set_image_subresource(
							vk::ImageSubresourceLayers::new()
								.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
								.set_layer_count(1),
						)
						.set_image_extent(vk::Extent3D {
							width,
							height,
							depth: 1,
						})],
				)?;
				device.pipeline_barrier(
					command_buffer,
					&(vk::DependencyInfo::new()
						.set_image_memory_barriers(std::slice::from_ref(&restore))
						.map_err(Error::from)?),
				)?;
			}
			Ok(())
		})?;
		let event = submit_recorded(&mut state, command)?;
		readback.mark_submitted(event.clone());
		drop(state);
		event.wait()?;
		let mut out = vec![0_u8; byte_len];
		readback.read_prefix(&mut out)?;
		Ok(out)
	}

	/// Record one mesh draw into `target` and submit it on the graphics queue.
	///
	/// `push_data` is raw push-constant bytes; `push_stages` selects which
	/// shader stages are visible to those bytes.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn record_and_submit_mesh_frame(
		&self,
		target: &mut RenderTarget,
		vertex_buf: &MeshBuffer,
		index_buf: &MeshBuffer,
		index_count: u32,
		clear_color: [f32; 4],
		push_data: &[u8],
		push_stages: vk::ShaderStageFlags,
		pipeline: vk::Pipeline,
		pipeline_layout: vk::PipelineLayout,
		descriptor_sets: &[vk::DescriptorSet],
	) -> Result<Event> {
		let mut state = self.state.borrow_mut();
		let command = state.device.record_mesh_frame(
			target,
			vertex_buf.raw(),
			index_buf.raw(),
			index_count,
			clear_color,
			push_data,
			push_stages,
			pipeline,
			pipeline_layout,
			descriptor_sets,
		)?;
		submit_recorded(&mut state, command)
	}

	/// Record one vertexless graphics frame and submit it on the graphics queue.
	///
	/// No vertex or index buffers are bound; the vertex shader derives
	/// geometry from `SV_VertexID` (fullscreen-triangle pipelines such as the
	/// canvas grid).
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn record_and_submit_vertexless_frame(
		&self,
		target: &mut RenderTarget,
		vertex_count: u32,
		clear_color: [f32; 4],
		push_data: &[u8],
		push_stages: vk::ShaderStageFlags,
		pipeline: vk::Pipeline,
		pipeline_layout: vk::PipelineLayout,
		descriptor_sets: &[vk::DescriptorSet],
	) -> Result<Event> {
		let mut state = self.state.borrow_mut();
		let command = state.device.record_vertexless_frame(
			target,
			vertex_count,
			clear_color,
			push_data,
			push_stages,
			pipeline,
			pipeline_layout,
			descriptor_sets,
		)?;
		submit_recorded(&mut state, command)
	}

	/// Record one scene frame (multiple draws) and submit it on the graphics queue.
	///
	/// `draws` is sorted so that opaque entries come before blend entries by the
	/// caller. Both opaque and blend commands share `pipeline_layout`; the device
	/// function switches to `blend_pipeline` for entries with `is_blend == true`.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn record_and_submit_scene_frame(
		&self,
		target: &mut RenderTarget,
		vertex_buf: &MeshBuffer,
		index_buf: &MeshBuffer,
		instance_buf: &MeshBuffer,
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
	) -> Result<Event> {
		let mut state = self.state.borrow_mut();
		let mut batch = state.device.record_scene_frame(
			target,
			vertex_buf,
			instance_buf,
			index_buf,
			uniform_buf,
			clear_color,
			push_stages,
			pipeline,
			blend_pipeline,
			cull_pipeline,
			pipeline_layout,
			scene_set,
			draws,
			grid,
			post,
			transform,
			skinning,
		)?;
		if batch.len() == 1 {
			let command = batch.next().expect("nonempty scene batch");
			return submit_recorded(&mut state, command);
		}
		// Multi-queue async-compute fork/join: submit pre-raster compute runs
		// on the async-compute queue and hand off via exact timeline wait.
		let mut last_event: Option<Event> = None;
		while let Some(command) = batch.next() {
			let waits = last_event.as_ref().map(|ev| {
				[TimelineWait {
					epoch: ev.epoch(),
					stage_mask: vk::PipelineStageFlagBits2::VERTEX_INPUT_BIT
						| vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT,
				}]
			});
			let wait_slice: &[TimelineWait] = match waits.as_ref() {
				Some(w) => w,
				None => &[],
			};
			last_event = Some(submit_recorded_with_waits(&mut state, command, wait_slice)?);
		}
		last_event.ok_or_else(|| Error::internal("empty scene command batch"))
	}

	/// Create the flat-color material Vulkan pipeline, borrowing the device.
	pub(crate) fn create_flat_color_pipeline(&self) -> Result<GraphicsPipeline> {
		self.state.borrow().device.create_flat_color_pipeline()
	}

	/// Create the procedural canvas-grid Vulkan pipeline, borrowing the device.
	pub(crate) fn create_canvas_grid_pipeline(&self) -> Result<GraphicsPipeline> {
		self.state.borrow().device.create_canvas_grid_pipeline()
	}

	/// Create the world-space ground-grid Vulkan pipeline for scene frames.
	pub(crate) fn create_scene_grid_pipeline(&self) -> Result<GraphicsPipeline> {
		self.state.borrow().device.create_scene_grid_pipeline()
	}

	/// Create the HDR → display resolve Vulkan pipeline for scene frames.
	pub(crate) fn create_scene_post_pipeline(
		&self,
		sampler_layout: vk::DescriptorSetLayout,
		scene_layout: vk::DescriptorSetLayout,
	) -> Result<GraphicsPipeline> {
		self
			.state
			.borrow()
			.device
			.create_scene_post_pipeline(sampler_layout, scene_layout)
	}

	/// Create the single-dispatch compute HDR → display resolve pipeline.
	pub(crate) fn create_scene_post_compute_resolve_pipeline(
		&self,
		sampler_layout: vk::DescriptorSetLayout,
		scene_layout: vk::DescriptorSetLayout,
	) -> Result<ComputePipeline> {
		self
			.state
			.borrow()
			.device
			.create_scene_post_compute_resolve_pipeline(sampler_layout, scene_layout)
	}

	/// Create the depth-EQUAL rigid & GPU-skinned motion vector pipeline (Wave 4D).
	pub(crate) fn create_scene_velocity_pipeline(&self) -> Result<GraphicsPipeline> {
		self.state.borrow().device.create_scene_velocity_pipeline()
	}

	/// Create the Reverse-Z depth-only cutout pipeline for translucent DoF depth.
	pub(crate) fn create_scene_dof_depth_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<GraphicsPipeline> {
		self
			.state
			.borrow()
			.device
			.create_scene_dof_depth_pipeline(layout)
	}

	/// Create the owned descriptor set layouts for the unlit pipeline.
	pub(crate) fn create_unlit_descriptor_layouts(
		&self,
		with_depth: bool,
	) -> Result<UnlitDescriptorLayouts> {
		self
			.state
			.borrow()
			.device
			.create_unlit_descriptor_layouts(with_depth)
	}

	pub(crate) fn create_unlit_descriptor_arena(
		&self,
		layout: vk::DescriptorSetLayout,
		set_count: u32,
		with_depth: bool,
	) -> Result<UnlitDescriptorArena> {
		self
			.state
			.borrow()
			.device
			.create_unlit_descriptor_arena(layout, set_count, with_depth)
	}

	/// Create the owned descriptor set layouts for the Surface pipeline.
	pub(crate) fn create_surface_descriptor_layouts(&self) -> Result<SurfaceDescriptorLayouts> {
		self
			.state
			.borrow()
			.device
			.create_surface_descriptor_layouts()
	}

	/// Create the scene instance-propagation descriptor arena and compute
	/// pipeline for the mixed compute+raster scene frame.
	pub(crate) fn create_scene_transform(
		&self,
		set_count: u32,
	) -> Result<(SceneTransformDescriptors, ComputePipeline)> {
		self.state.borrow().device.create_scene_transform(set_count)
	}

	/// Create the GPU skeletal-skinning descriptor arena and compute pipeline.
	pub(crate) fn create_scene_skinning(
		&self,
		set_count: u32,
	) -> Result<(SceneSkinningDescriptors, ComputePipeline)> {
		self.state.borrow().device.create_scene_skinning(set_count)
	}

	/// True when the logical device supports `vkCmdDrawIndexedIndirectCount`
	/// with multi-draw indirect and non-zero `firstInstance`.
	pub(crate) fn supports_indirect_cull(&self) -> bool {
		self.state.borrow().device.supports_indirect_cull()
	}

	/// Create the conservative max-depth Hi-Z pyramid descriptor arena & pipeline.
	pub(crate) fn create_scene_hiz(
		&self,
		set_count: u32,
	) -> Result<(SceneHizDescriptors, ComputePipeline)> {
		self.state.borrow().device.create_scene_hiz(set_count)
	}

	pub(crate) fn create_scene_light_grid(
		&self,
		set_count: u32,
	) -> Result<(SceneLightGridDescriptors, ComputePipeline)> {
		self
			.state
			.borrow()
			.device
			.create_scene_light_grid(set_count)
	}

	pub(crate) fn create_scene_temporal(
		&self,
		set_count: u32,
	) -> Result<(SceneTemporalDescriptors, ComputePipeline)> {
		self.state.borrow().device.create_scene_temporal(set_count)
	}

	pub(crate) fn create_temporal_history_targets(
		&self,
		half_width: u32,
		half_height: u32,
	) -> Result<TemporalHistoryTargets> {
		let device = self.device();
		TemporalHistoryTargets::new(&device, half_width, half_height)
	}

	pub(crate) fn create_scene_taa(
		&self,
		set_count: u32,
	) -> Result<(SceneTaaDescriptors, ComputePipeline)> {
		self.state.borrow().device.create_scene_taa(set_count)
	}

	pub(crate) fn create_taa_history_targets(
		&self,
		width: u32,
		height: u32,
	) -> Result<TaaHistoryTargets> {
		let device = self.device();
		TaaHistoryTargets::new(&device, width, height)
	}

	/// Create the GPU frustum + two-phase Hi-Z culling descriptor arena & pipeline.
	pub(crate) fn create_scene_cull(
		&self,
		set_count: u32,
	) -> Result<(SceneCullDescriptors, ComputePipeline)> {
		self.state.borrow().device.create_scene_cull(set_count)
	}

	/// Create the 2-pass GPU compute auto-exposure descriptors and pipelines.
	pub(crate) fn create_scene_exposure(
		&self,
		set_count: u32,
	) -> Result<(SceneExposureDescriptors, ComputePipeline, ComputePipeline)> {
		self.state.borrow().device.create_scene_exposure(set_count)
	}

	/// Create the split compute post-processing descriptors and pipelines.
	pub(crate) fn create_scene_post_compute(
		&self,
		scene_layout: vk::DescriptorSetLayout,
		set_count: u32,
	) -> Result<(
		super::ScenePostComputeDescriptors,
		super::ScenePostComputePipelines,
	)> {
		self
			.state
			.borrow()
			.device
			.create_scene_post_compute(scene_layout, set_count)
	}

	/// Allocate a `DEVICE_LOCAL` mesh buffer for GPU-produced geometry (such
	/// as per-slot deformed skinned vertex streams).
	pub(crate) fn allocate_device_local_mesh_buffer(
		&self,
		byte_size: usize,
		usage: vk::BufferUsageFlags,
	) -> Result<MeshBuffer> {
		self
			.state
			.borrow()
			.device
			.allocate_device_local_mesh_buffer(byte_size, usage)
	}

	/// Create and clear a 1×1 `D32_SFLOAT` depth image in
	/// `SHADER_READ_ONLY_OPTIMAL` layout for hardware shadow sampler fallback.
	pub(crate) fn create_depth_fallback_attachment(&self) -> Result<RenderAttachment> {
		let mut state = self.state.borrow_mut();
		let attachment = RenderAttachment::new_depth_fallback(&state.device)?;
		let command = state.device.record_depth_fallback_init(&attachment)?;
		let _ = submit_recorded(&mut state, command)?;
		Ok(attachment)
	}

	pub(crate) fn create_surface_descriptor_arena(
		&self,
		scene_layout: vk::DescriptorSetLayout,
		set_count: u32,
	) -> Result<SurfaceDescriptorArena> {
		self
			.state
			.borrow()
			.device
			.create_surface_descriptor_arena(scene_layout, set_count)
	}

	/// Create the unlit textured Vulkan pipeline, borrowing the device.
	pub(crate) fn create_unlit_pipeline(
		&self,
		sampler_layout: vk::DescriptorSetLayout,
	) -> Result<GraphicsPipeline> {
		self
			.state
			.borrow()
			.device
			.create_unlit_pipeline(sampler_layout)
	}

	/// Create the Surface PBR Vulkan pipeline, borrowing the device.
	pub(crate) fn create_surface_pipeline(
		&self,
		scene_layout: vk::DescriptorSetLayout,
	) -> Result<GraphicsPipeline> {
		self
			.state
			.borrow()
			.device
			.create_surface_pipeline(scene_layout)
	}

	pub(crate) fn create_surface_wire_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<GraphicsPipeline> {
		self
			.state
			.borrow()
			.device
			.create_surface_wire_pipeline(layout)
	}

	/// Create the Surface opaque pipeline with hardware back-face culling,
	/// borrowing the device.
	pub(crate) fn create_surface_cull_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<GraphicsPipeline> {
		self
			.state
			.borrow()
			.device
			.create_surface_cull_pipeline(layout)
	}

	pub(crate) fn create_surface_mrt_pipelines(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<[GraphicsPipeline; 2]> {
		self
			.state
			.borrow()
			.device
			.create_surface_mrt_pipelines(layout)
	}

	/// Create the Surface transparent-blend pipeline, borrowing the device.
	///
	/// Reuses the `layout` from the opaque Surface pipeline so the
	/// descriptor sets remain compatible.
	pub(crate) fn create_scene_shadow_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<GraphicsPipeline> {
		self
			.state
			.borrow()
			.device
			.create_scene_shadow_pipeline(layout)
	}

	/// Create the vertex-only shadow pipeline for opaque casters.
	pub(crate) fn create_scene_shadow_opaque_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<GraphicsPipeline> {
		self
			.state
			.borrow()
			.device
			.create_scene_shadow_opaque_pipeline(layout)
	}

	/// Create `[double_sided, cull_back]` vertex-only Z-prepass pipelines for
	/// dense opaque scenes at the given MSAA sample count.
	pub(crate) fn create_scene_z_prepass_pipelines(
		&self,
		layout: vk::PipelineLayout,
		samples: vk::SampleCountFlags,
	) -> Result<[GraphicsPipeline; 2]> {
		self
			.state
			.borrow()
			.device
			.create_scene_z_prepass_pipelines(layout, samples)
	}

	pub(crate) fn create_selection_mask_pipeline(
		&self,
		layout: vk::PipelineLayout,
		wireframe: bool,
	) -> Result<GraphicsPipeline> {
		self
			.state
			.borrow()
			.device
			.create_selection_mask_pipeline(layout, wireframe)
	}

	pub(crate) fn create_scene_pick_pipeline(
		&self,
		layout: vk::PipelineLayout,
		wireframe: bool,
	) -> Result<GraphicsPipeline> {
		self
			.state
			.borrow()
			.device
			.create_scene_pick_pipeline(layout, wireframe)
	}

	pub(crate) fn create_scene_overlay_pipeline(&self, line_list: bool) -> Result<GraphicsPipeline> {
		self
			.state
			.borrow()
			.device
			.create_scene_overlay_pipeline(line_list)
	}

	pub(crate) fn create_scene_gbuffer_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<GraphicsPipeline> {
		self
			.state
			.borrow()
			.device
			.create_scene_gbuffer_pipeline(layout)
	}

	pub(crate) fn create_surface_blend_pipeline(
		&self,
		layout: vk::PipelineLayout,
	) -> Result<GraphicsPipeline> {
		self
			.state
			.borrow()
			.device
			.create_surface_blend_pipeline(layout)
	}

	pub(crate) fn create_scene_transparency(
		&self,
		layouts: &SurfaceDescriptorLayouts,
		slots: u32,
	) -> Result<super::SceneTransparency> {
		let state = self.state.borrow();
		super::SceneTransparency::new(&state.device, layouts, slots)
	}

	pub(crate) fn max_scene_shadow_extent(&self) -> Option<u32> {
		self.state.borrow().device.max_scene_shadow_extent()
	}

	pub(crate) fn scene_multisample(
		&self,
		width: u32,
		height: u32,
	) -> Option<(vk::SampleCountFlags, vk::ResolveModeFlags)> {
		self.state.borrow().device.scene_multisample(width, height)
	}

	pub(crate) fn create_multisampled_surface_pipelines(
		&self,
		scene_layout: vk::DescriptorSetLayout,
		samples: vk::SampleCountFlags,
	) -> Result<[GraphicsPipeline; 4]> {
		self
			.state
			.borrow()
			.device
			.create_multisampled_surface_pipelines(scene_layout, samples)
	}

	pub(crate) fn create_storage(&self, bytes: &[u8]) -> Result<Storage> {
		let mut state = self.state.borrow_mut();
		let device = state.device.clone();
		state.session.create_storage(&device, bytes)
	}

	pub(crate) fn validate_storage_owner(&self, storage: &Storage) -> Result<()> {
		if !storage.belongs_to(&self.state.borrow().device) {
			return Err(Error::invalid_argument(
				"storage belongs to a different Runtime",
			));
		}
		Ok(())
	}

	pub(crate) fn create_output_storage(&self, byte_len: usize) -> Result<Storage> {
		let mut state = self.state.borrow_mut();
		let device = state.device.clone();
		state.session.create_output_storage(&device, byte_len)
	}

	pub(crate) fn begin_stable_resource_frame(&self) -> Result<()> {
		self
			.state
			.borrow_mut()
			.session
			.begin_stable_resource_frame()
	}

	pub(crate) fn seal_all_stable_resources_external(&self) -> Result<()> {
		self
			.state
			.borrow_mut()
			.session
			.seal_all_stable_resources_external()
	}

	pub(crate) fn seal_stable_resource_inputs(&self) -> Result<()> {
		self
			.state
			.borrow_mut()
			.session
			.seal_stable_resource_inputs()
	}

	pub(crate) fn end_stable_resource_frame(&self) {
		self.state.borrow_mut().session.end_stable_resource_frame();
	}

	pub(crate) fn has_pending_work(&self) -> bool {
		!self.state.borrow().session.is_empty()
	}

	pub(crate) fn abort_pending_work(&self) {
		self.state.borrow_mut().session.abort();
	}

	pub(super) fn create_alias_arena(&self, size: usize) -> Result<Buffer> {
		let device = self.state.borrow().device.clone();
		Buffer::host_visible_alias_arena(&device, size)
	}

	pub(super) fn release_stable_transient_resources(&self, retired: &[Buffer]) {
		self
			.state
			.borrow_mut()
			.session
			.release_stable_transient_resources(retired);
	}

	pub(crate) fn capture_active(&self) -> bool {
		self.state.borrow().capture_active
	}

	pub(crate) fn capture_generation(&self) -> Option<u64> {
		let state = self.state.borrow();
		state.capture_active.then_some(state.capture_generation)
	}

	pub(crate) fn begin_semantic_lowering(&self) -> Result<SemanticLoweringScope> {
		self.state.borrow_mut().session.begin_semantic_lowering()?;
		Ok(SemanticLoweringScope {
			runtime: self.clone(),
			active: true,
		})
	}

	/// Begin a deferred secret-lowering batch. While the returned scope is
	/// active, every recorded submission on this runtime defers into the
	/// scope's ordered batch instead of queueing; `commit` submits it in
	/// order and `Drop` abandons it without submission or waiting.
	pub(crate) fn begin_secret_lowering(&self) -> Result<SecretLoweringScope> {
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"secret lowering cannot begin during capture",
				));
			}
			if state.secret_scope.is_some() {
				return Err(Error::failed_precondition(
					"a secret lowering scope is already active",
				));
			}
		}
		let mut state = self.state.borrow_mut();
		state.secret_scope = Some(SecretScopeState {
			pending: Vec::new(),
			nodes: Vec::new(),
		});
		Ok(SecretLoweringScope {
			runtime: self.clone(),
			active: true,
		})
	}

	#[cfg_attr(
		not(test),
		expect(
			dead_code,
			reason = "private PQC ownership substrate; no secret algorithm is admitted"
		)
	)]
	pub(super) fn allocate_secret_buffer(&self, bytes: usize) -> Result<SecretBuffer> {
		let state = self.state.borrow();
		if state.capture_active {
			return Err(Error::failed_precondition(
				"secret allocation cannot enter capture",
			));
		}
		SecretBuffer::new(&state.device, bytes)
	}

	#[cfg_attr(
		not(test),
		expect(
			dead_code,
			reason = "private PQC ownership substrate; no secret algorithm is admitted"
		)
	)]
	pub(super) fn erase_secret_buffer(
		&self,
		secret: SecretBuffer,
		final_consumer: &Event,
	) -> Result<SecretErasure> {
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"secret erasure cannot enter capture",
				));
			}
			if !secret.belongs_to(&state.device) || !final_consumer.comes_from(&state.device) {
				return Err(Error::invalid_argument(
					"secret erasure requires its originating Runtime",
				));
			}
		}
		// Flush only at this explicit execution boundary. Queue submission waits
		// on the preceding runtime epoch, including the exact final consumer.
		self.flush_impl(FlushTiming::Untimed)?;
		let mut state = self.state.borrow_mut();
		let (command, witness) = secret.record_erasure()?;
		let event = submit_recorded(&mut state, command)?;
		Ok(SecretErasure::new(event, witness))
	}
}

#[cfg(feature = "crypto")]
impl RuntimeHandle {
	#[cfg_attr(
		not(test),
		expect(
			dead_code,
			reason = "private entropy execution; no secret algorithm is admitted"
		)
	)]
	pub(super) fn consume_secret_entropy<const N: usize>(
		&self,
		entropy: crate::crypto::entropy::Entropy<N>,
		consumer: impl FnOnce(&Arc<Device>, vk::CommandBuffer, SecretBinding<'_>) -> Result<()>,
	) -> Result<SecretErasure> {
		if self.state.borrow().capture_active {
			return Err(Error::failed_precondition(
				"secret entropy cannot enter capture",
			));
		}
		self.flush_impl(FlushTiming::Untimed)?;
		entropy.consume(|bytes| {
			let mut state = self.state.borrow_mut();
			let secret = SecretBuffer::new(&state.device, N)?;
			let (command, witness) = secret.record_entropy_consumer(bytes, consumer)?;
			let event = submit_recorded(&mut state, command)?;
			Ok(SecretErasure::new(event, witness))
		})
	}

	/// Private qualification route, not public long-lived key generation.
	/// Returns only the public encoding and exact erasure of seed/private storage.
	#[cfg_attr(
		not(test),
		expect(dead_code, reason = "ML-KEM secret operation admission is planned")
	)]
	pub(super) fn prove_mlkem_keygen(
		&self,
		k: u32,
		entropy: crate::crypto::entropy::Entropy<64>,
	) -> Result<(Buffer, SecretErasure)> {
		if !(2..=4).contains(&k) {
			return Err(Error::invalid_argument("ML-KEM k must be 2, 3 or 4"));
		}
		if self.state.borrow().capture_active {
			return Err(Error::failed_precondition(
				"ML-KEM secret execution cannot enter capture",
			));
		}
		self
			.state
			.borrow()
			.device
			.require_kernel(super::dna::kernel::KernelId::CryptographyMlKemKeygenU8)?;
		self.flush_impl(FlushTiming::Untimed)?;
		entropy.consume(|bytes| {
			let mut state = self.state.borrow_mut();
			let public = Buffer::host_visible_storage(
				&state.device,
				usize::try_from(384 * k + 32)
					.map_err(|_| Error::invalid_argument("ML-KEM public extent overflow"))?,
			)?;
			let private = SecretBuffer::new(
				&state.device,
				usize::try_from(768 * k + 96)
					.map_err(|_| Error::invalid_argument("ML-KEM private extent overflow"))?,
			)?;
			let seed = SecretBuffer::new(&state.device, 64)?;
			let (command, witness) = seed.record_mlkem_keygen(bytes, private, &public, k)?;
			let event = submit_recorded(&mut state, command)?;
			Ok((public, SecretErasure::new(event, witness)))
		})
	}

	/// Private asynchronous keygen: key readiness and entropy erasure are exact
	/// evidence from the same submission. Secret storage never leaves this module.
	pub(super) fn generate_mlkem_key(
		&self,
		k: u32,
		entropy: crate::crypto::entropy::Entropy<64>,
	) -> Result<(MlKemDeviceKey, SecretErasure)> {
		if !(2..=4).contains(&k) {
			return Err(Error::invalid_argument("ML-KEM k must be 2, 3 or 4"));
		}
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"ML-KEM secret execution cannot enter capture",
				));
			}
			state
				.device
				.require_kernel(super::dna::kernel::KernelId::CryptographyMlKemKeygenU8)?;
		}
		self.flush_impl(FlushTiming::Untimed)?;
		entropy.consume(|bytes| {
			let mut state = self.state.borrow_mut();
			let public = Buffer::host_visible_storage(
				&state.device,
				usize::try_from(384 * k + 32)
					.map_err(|_| Error::invalid_argument("ML-KEM public extent overflow"))?,
			)?;
			let private = Arc::new(SecretBuffer::new(
				&state.device,
				usize::try_from(768 * k + 96)
					.map_err(|_| Error::invalid_argument("ML-KEM private extent overflow"))?,
			)?);
			let seed = SecretBuffer::new(&state.device, 64)?;
			let (command, witness) = seed.record_mlkem_retained_keygen(bytes, &private, &public, k)?;
			let ready = submit_recorded(&mut state, command)?;
			let erasure = SecretErasure::new(ready.clone(), witness);
			Ok((
				MlKemDeviceKey {
					runtime: self.clone(),
					private,
					public,
					k,
					ready,
				},
				erasure,
			))
		})
	}

	/// Import caller-supplied FIPS 203 decapsulation-key bytes. The encapsulation
	/// key embedded in dk supplies the public transport through a fresh exclusive
	/// buffer. Import reports an upload boundary, not a key-validity proof.
	pub(super) fn import_mlkem_key(
		&self,
		k: u32,
		decapsulation_key: &[u8],
	) -> Result<(MlKemDeviceKey, SecretErasure)> {
		if !(2..=4).contains(&k) {
			return Err(Error::invalid_argument("ML-KEM k must be 2, 3 or 4"));
		}
		let private_len = usize::try_from(768 * k + 96)
			.map_err(|_| Error::invalid_argument("ML-KEM private extent overflow"))?;
		let public_len = usize::try_from(384 * k + 32)
			.map_err(|_| Error::invalid_argument("ML-KEM public extent overflow"))?;
		if decapsulation_key.len() != private_len {
			return Err(Error::invalid_argument(
				"ML-KEM decapsulation-key extent mismatch",
			));
		}
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"ML-KEM secret execution cannot enter capture",
				));
			}
		}
		self.flush_impl(FlushTiming::Untimed)?;
		let mut state = self.state.borrow_mut();
		let public = Buffer::host_visible_storage(&state.device, public_len)?;
		// FIPS 203 dk is dkPKE (384k) || ek (384k+32) || H(ek) || z; the ek
		// range is public material by construction.
		let ek_offset = usize::try_from(384 * k)
			.map_err(|_| Error::invalid_argument("ML-KEM public offset overflow"))?;
		public.write(0, &decapsulation_key[ek_offset..ek_offset + public_len])?;
		let private = Arc::new(SecretBuffer::new(&state.device, private_len)?);
		let (command, witness) = private.record_secret_import(decapsulation_key, |_, _| Ok(()))?;
		let ready = submit_recorded(&mut state, command)?;
		let erasure = SecretErasure::new(ready.clone(), witness);
		Ok((
			MlKemDeviceKey {
				runtime: self.clone(),
				private,
				public,
				k,
				ready,
			},
			erasure,
		))
	}

	/// Explicit consuming boundary. Submission order includes key generation
	/// and all previous consumers; failure leaves storage quarantined.
	pub(super) fn erase_mlkem_key(&self, key: MlKemDeviceKey) -> Result<SecretErasure> {
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"ML-KEM secret erasure cannot enter capture",
				));
			}
			if !Rc::ptr_eq(&key.runtime.state, &self.state)
				|| !key.private.belongs_to(&state.device)
				|| !key.ready.comes_from(&state.device)
			{
				return Err(Error::invalid_argument(
					"ML-KEM key requires its originating Runtime",
				));
			}
		}
		self.flush_impl(FlushTiming::Untimed)?;
		let mut state = self.state.borrow_mut();
		let (command, witness) = key.private.record_retained_erasure()?;
		let event = submit_recorded(&mut state, command)?;
		Ok(SecretErasure::new(event, witness))
	}

	pub(super) fn generate_mldsa_key(
		&self,
		parameter: u32,
		entropy: crate::crypto::entropy::Entropy<32>,
	) -> Result<(MlDsaDeviceKey, SecretErasure)> {
		let (seed_len, public_len, private_len) =
			super::dna::kernel::KernelId::mldsa_keygen_layout(parameter)
				.ok_or_else(|| Error::invalid_argument("ML-DSA parameter set must be 44, 65 or 87"))?;
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"ML-DSA secret execution cannot enter capture",
				));
			}
			state
				.device
				.require_kernel(super::dna::kernel::KernelId::CryptographyMlDsaKeygenU8)?;
		}
		self.flush_impl(FlushTiming::Untimed)?;
		entropy.consume(|bytes| {
			let mut state = self.state.borrow_mut();
			let public = Buffer::host_visible_storage(
				&state.device,
				usize::try_from(public_len)
					.map_err(|_| Error::invalid_argument("ML-DSA public extent overflow"))?,
			)?;
			let private = Arc::new(SecretBuffer::new(
				&state.device,
				usize::try_from(private_len)
					.map_err(|_| Error::invalid_argument("ML-DSA private extent overflow"))?,
			)?);
			let seed = SecretBuffer::new(
				&state.device,
				usize::try_from(seed_len)
					.map_err(|_| Error::invalid_argument("ML-DSA seed extent overflow"))?,
			)?;
			let (command, witness) =
				seed.record_mldsa_retained_keygen(bytes, &private, &public, parameter)?;
			let ready = submit_recorded(&mut state, command)?;
			let erasure = SecretErasure::new(ready.clone(), witness);
			Ok((
				MlDsaDeviceKey {
					runtime: self.clone(),
					private,
					public,
					parameter,
					ready,
				},
				erasure,
			))
		})
	}

	/// Import caller-supplied FIPS 204 signing-key bytes with their public key.
	/// The public value is copied into fresh exclusive storage in the same
	/// submission, so later caller-side mutation cannot alias the retained key.
	/// Import reports an upload boundary, not a key-pair consistency proof.
	pub(super) fn import_mldsa_key(
		&self,
		parameter: u32,
		secret_key: &[u8],
		public_key: &Buffer,
	) -> Result<(MlDsaDeviceKey, SecretErasure)> {
		let (_, public_len, private_len) = super::dna::kernel::KernelId::mldsa_keygen_layout(parameter)
			.ok_or_else(|| Error::invalid_argument("ML-DSA parameter set must be 44, 65 or 87"))?;
		let private_len = usize::try_from(private_len)
			.map_err(|_| Error::invalid_argument("ML-DSA private extent overflow"))?;
		let public_len = usize::try_from(public_len)
			.map_err(|_| Error::invalid_argument("ML-DSA public extent overflow"))?;
		if secret_key.len() != private_len || public_key.byte_len() != public_len {
			return Err(Error::invalid_argument("ML-DSA key extent mismatch"));
		}
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"ML-DSA secret execution cannot enter capture",
				));
			}
			if !public_key.belongs_to(&state.device) {
				return Err(Error::invalid_argument(
					"ML-DSA public key requires the same Runtime device",
				));
			}
		}
		self.flush_impl(FlushTiming::Untimed)?;
		let mut state = self.state.borrow_mut();
		let public = Buffer::host_visible_storage(&state.device, public_len)?;
		let private = Arc::new(SecretBuffer::new(&state.device, private_len)?);
		let (command, witness) = private.record_secret_import(secret_key, |device, command| {
			// SAFETY: both public buffers are live, disjoint, equally sized and
			// carry transfer usage; the barrier above already orders the copy.
			unsafe {
				device.cmd_copy_buffer(
					command,
					public_key.raw(),
					public.raw(),
					&[vk::BufferCopy::new().set_size(public_len as u64)],
				)?;
			}
			Ok(())
		})?;
		let ready = submit_recorded(&mut state, command)?;
		let erasure = SecretErasure::new(ready.clone(), witness);
		Ok((
			MlDsaDeviceKey {
				runtime: self.clone(),
				private,
				public,
				parameter,
				ready,
			},
			erasure,
		))
	}

	/// Explicit consuming boundary. Submission order includes key generation
	/// and all previous consumers; failure leaves storage quarantined.
	pub(super) fn erase_mldsa_key(&self, key: MlDsaDeviceKey) -> Result<SecretErasure> {
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"ML-DSA secret erasure cannot enter capture",
				));
			}
			if !Rc::ptr_eq(&key.runtime.state, &self.state)
				|| !key.private.belongs_to(&state.device)
				|| !key.public.belongs_to(&state.device)
				|| !key.ready.comes_from(&state.device)
			{
				return Err(Error::invalid_argument(
					"ML-DSA key requires its originating Runtime",
				));
			}
		}
		self.flush_impl(FlushTiming::Untimed)?;
		let mut state = self.state.borrow_mut();
		let (command, witness) = key.private.record_retained_erasure()?;
		let event = submit_recorded(&mut state, command)?;
		Ok(SecretErasure::new(event, witness))
	}

	/// Private FIPS 204 internal-mu interface. The 64-byte public representative
	/// is already H(tr || M', 64); raw messages require separate framing.
	/// Returns public signature storage (zero on failure), a public success word,
	/// and exact entropy-erasure completion. No rejection count is exposed.
	#[cfg_attr(
		not(test),
		expect(dead_code, reason = "private ML-DSA signing integration")
	)]
	pub(super) fn sign_mldsa_mu(
		&self,
		key: &MlDsaDeviceKey,
		mu: &Buffer,
		entropy: crate::crypto::entropy::Entropy<32>,
	) -> Result<(Buffer, Buffer, SecretErasure)> {
		let (seed_len, _, mu_len, sig_len) =
			super::dna::kernel::KernelId::mldsa_sign_layout(key.parameter)
				.ok_or_else(|| Error::invalid_argument("ML-DSA parameter set must be 44, 65 or 87"))?;
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"ML-DSA secret execution cannot enter capture",
				));
			}
			if !Rc::ptr_eq(&key.runtime.state, &self.state)
				|| !key.private.belongs_to(&state.device)
				|| !key.public.belongs_to(&state.device)
				|| !key.ready.comes_from(&state.device)
				|| !mu.belongs_to(&state.device)
				|| mu.size() != mu_len
			{
				return Err(Error::invalid_argument(
					"ML-DSA signing ownership or mu extent mismatch",
				));
			}
			state
				.device
				.require_kernel(super::dna::kernel::KernelId::CryptographyMlDsaSignU8)?;
		}
		self.flush_impl(FlushTiming::Untimed)?;
		entropy.consume(|bytes| {
			let mut state = self.state.borrow_mut();
			let signature = Buffer::host_visible_storage(
				&state.device,
				usize::try_from((sig_len + 3) & !3)
					.map_err(|_| Error::invalid_argument("ML-DSA signature extent overflow"))?,
			)?;
			let status = Buffer::host_visible_storage(&state.device, 4)?;
			let seed = SecretBuffer::new(
				&state.device,
				usize::try_from(seed_len)
					.map_err(|_| Error::invalid_argument("ML-DSA randomness extent overflow"))?,
			)?;
			let (command, witness) = seed.record_mldsa_sign(
				bytes,
				&key.private,
				[mu, &signature, &status],
				key.parameter,
			)?;
			let event = submit_recorded(&mut state, command)?;
			Ok((signature, status, SecretErasure::new(event, witness)))
		})
	}

	/// Private pure ML-DSA signing. Message/context storage is public, packed
	/// and padded to at least one complete word; lengths exclude padding.
	/// The device forms H(tr || 0 || context length || context || message, 64).
	/// No host key readback, internal-message mode or prehash mode is implied.
	pub(super) fn sign_mldsa_message(
		&self,
		key: &MlDsaDeviceKey,
		message: &Buffer,
		context: &Buffer,
		lengths: [u32; 2],
		entropy: crate::crypto::entropy::Entropy<32>,
	) -> Result<(Buffer, Buffer, SecretErasure)> {
		let (seed_len, _, _, sig_len) = super::dna::kernel::KernelId::mldsa_sign_layout(key.parameter)
			.ok_or_else(|| Error::invalid_argument("ML-DSA parameter set must be 44, 65 or 87"))?;
		if lengths[1] > 255 {
			return Err(Error::invalid_argument("ML-DSA context exceeds 255 bytes"));
		}
		let extents = lengths.map(|length| length.checked_add(3).map(|n| u64::from((n & !3).max(4))));
		let [Some(message_extent), Some(context_extent)] = extents else {
			return Err(Error::invalid_argument("ML-DSA input extent overflow"));
		};
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"ML-DSA secret execution cannot enter capture",
				));
			}
			if !Rc::ptr_eq(&key.runtime.state, &self.state)
				|| !key.private.belongs_to(&state.device)
				|| !key.public.belongs_to(&state.device)
				|| !key.ready.comes_from(&state.device)
				|| !message.belongs_to(&state.device)
				|| !context.belongs_to(&state.device)
				|| message.size() != message_extent
				|| context.size() != context_extent
				|| message.raw() == context.raw()
			{
				return Err(Error::invalid_argument(
					"ML-DSA signing ownership, alias or input extent mismatch",
				));
			}
			state
				.device
				.require_kernel(super::dna::kernel::KernelId::CryptographyMlDsaMuU8)?;
			state
				.device
				.require_kernel(super::dna::kernel::KernelId::CryptographyMlDsaSignU8)?;
		}
		self.flush_impl(FlushTiming::Untimed)?;
		entropy.consume(|bytes| {
			let mut state = self.state.borrow_mut();
			let signature = Buffer::host_visible_storage(
				&state.device,
				usize::try_from((sig_len + 3) & !3)
					.map_err(|_| Error::invalid_argument("ML-DSA signature extent overflow"))?,
			)?;
			let status = Buffer::host_visible_storage(&state.device, 4)?;
			let seed = SecretBuffer::new(
				&state.device,
				usize::try_from(seed_len)
					.map_err(|_| Error::invalid_argument("ML-DSA randomness extent overflow"))?,
			)?;
			let (command, witness) = seed.record_mldsa_sign_message(
				bytes,
				&key.private,
				&key.public,
				[message, context, &signature, &status],
				key.parameter,
				lengths,
			)?;
			let event = submit_recorded(&mut state, command)?;
			Ok((signature, status, SecretErasure::new(event, witness)))
		})
	}

	/// Private HashML-DSA framing for a precomputed public digest. The generated
	/// NIST hash identity fixes its length and OID. This does not compute the
	/// prehash, admit a FIPS-validated module or imply full hash-family coverage.
	pub(super) fn sign_mldsa_prehashed(
		&self,
		key: &MlDsaDeviceKey,
		digest: &Buffer,
		context: &Buffer,
		algorithm: u32,
		context_length: u32,
		entropy: crate::crypto::entropy::Entropy<32>,
	) -> Result<(Buffer, Buffer, SecretErasure)> {
		let (seed_len, _, _, sig_len) = super::dna::kernel::KernelId::mldsa_sign_layout(key.parameter)
			.ok_or_else(|| Error::invalid_argument("ML-DSA parameter set must be 44, 65 or 87"))?;
		if context_length > 255 {
			return Err(Error::invalid_argument("ML-DSA context exceeds 255 bytes"));
		}
		let digest_extent = super::dna::kernel::KernelId::mldsa_prehash_bytes(algorithm)
			.ok_or_else(|| Error::invalid_argument("ML-DSA prehash identity is unknown"))?;
		let context_extent = u64::from(((context_length + 3) & !3).max(4));
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"ML-DSA secret execution cannot enter capture",
				));
			}
			if !Rc::ptr_eq(&key.runtime.state, &self.state)
				|| !key.private.belongs_to(&state.device)
				|| !key.public.belongs_to(&state.device)
				|| !key.ready.comes_from(&state.device)
				|| !digest.belongs_to(&state.device)
				|| !context.belongs_to(&state.device)
				|| digest.size() != digest_extent
				|| context.size() != context_extent
				|| digest.raw() == context.raw()
			{
				return Err(Error::invalid_argument(
					"ML-DSA signing ownership, alias or input extent mismatch",
				));
			}
			state
				.device
				.require_kernel(super::dna::kernel::KernelId::CryptographyMlDsaMuU8)?;
			state
				.device
				.require_kernel(super::dna::kernel::KernelId::CryptographyMlDsaSignU8)?;
		}
		self.flush_impl(FlushTiming::Untimed)?;
		entropy.consume(|bytes| {
			let mut state = self.state.borrow_mut();
			let signature = Buffer::host_visible_storage(
				&state.device,
				usize::try_from((sig_len + 3) & !3)
					.map_err(|_| Error::invalid_argument("ML-DSA signature extent overflow"))?,
			)?;
			let status = Buffer::host_visible_storage(&state.device, 4)?;
			let seed = SecretBuffer::new(
				&state.device,
				usize::try_from(seed_len)
					.map_err(|_| Error::invalid_argument("ML-DSA randomness extent overflow"))?,
			)?;
			let (command, witness) = seed.record_mldsa_sign_prehashed(
				bytes,
				&key.private,
				&key.public,
				[digest, context, &signature, &status],
				key.parameter,
				algorithm,
				context_length,
			)?;
			let event = submit_recorded(&mut state, command)?;
			Ok((signature, status, SecretErasure::new(event, witness)))
		})
	}

	fn validate_mlkem_key(&self, key: &MlKemDeviceKey) -> Result<()> {
		let state = self.state.borrow();
		if state.capture_active {
			return Err(Error::failed_precondition(
				"ML-KEM secret execution cannot enter capture",
			));
		}
		if !Rc::ptr_eq(&key.runtime.state, &self.state)
			|| !key.private.belongs_to(&state.device)
			|| !key.public.belongs_to(&state.device)
			|| !key.ready.comes_from(&state.device)
		{
			return Err(Error::invalid_argument(
				"ML-KEM key requires its originating Runtime",
			));
		}
		Ok(())
	}

	/// Private retained-key route; external encapsulation keys are not admitted.
	/// Status is public key canonicality, never ciphertext rejection.
	#[cfg_attr(
		not(test),
		expect(dead_code, reason = "private ML-KEM shared-secret integration")
	)]
	pub(super) fn encapsulate_mlkem(
		&self,
		key: &MlKemDeviceKey,
		entropy: crate::crypto::entropy::Entropy<32>,
	) -> Result<(MlKemSharedSecret, Buffer, Buffer, SecretErasure)> {
		self.validate_mlkem_key(key)?;
		self.encapsulate_mlkem_public(key.k, &key.public, entropy)
	}

	/// Private external-public-key qualification route. Canonicality is checked
	/// on device before the KEM formula; status never reports ciphertext rejection.
	pub(super) fn encapsulate_mlkem_public(
		&self,
		k: u32,
		public: &Buffer,
		entropy: crate::crypto::entropy::Entropy<32>,
	) -> Result<(MlKemSharedSecret, Buffer, Buffer, SecretErasure)> {
		if !(2..=4).contains(&k) {
			return Err(Error::invalid_argument("ML-KEM k must be 2, 3 or 4"));
		}
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"ML-KEM secret encapsulation cannot enter capture",
				));
			}
			if !public.belongs_to(&state.device) || public.size() != u64::from(384 * k + 32) {
				return Err(Error::invalid_argument(
					"ML-KEM public-key ownership or extent mismatch",
				));
			}
		}
		self
			.state
			.borrow()
			.device
			.require_kernel(super::dna::kernel::KernelId::CryptographyMlKemEncapsU8)?;
		self.flush_impl(FlushTiming::Untimed)?;
		entropy.consume(|bytes| {
			let mut state = self.state.borrow_mut();
			let ciphertext_size = 32 * if k == 4 { 11 * k + 5 } else { 10 * k + 4 };
			let ciphertext = Buffer::host_visible_storage(
				&state.device,
				usize::try_from(ciphertext_size)
					.map_err(|_| Error::invalid_argument("ML-KEM ciphertext extent overflow"))?,
			)?;
			let status = Buffer::host_visible_storage(&state.device, 4)?;
			let private = Arc::new(SecretBuffer::new(&state.device, 32)?);
			let seed = SecretBuffer::new(&state.device, 32)?;
			let (command, witness) =
				seed.record_mlkem_encaps(bytes, public, &private, &ciphertext, &status, k)?;
			let ready = submit_recorded(&mut state, command)?;
			let erasure = SecretErasure::new(ready.clone(), witness);
			Ok((
				MlKemSharedSecret {
					runtime: self.clone(),
					private,
					ready,
				},
				ciphertext,
				status,
				erasure,
			))
		})
	}

	/// Retained generated keys only. A malformed ciphertext of the correct size
	/// follows implicit rejection entirely on device; no rejection flag escapes.
	pub(super) fn decapsulate_mlkem(
		&self,
		key: &MlKemDeviceKey,
		ciphertext: &Buffer,
	) -> Result<(MlKemSharedSecret, SecretErasure)> {
		self.validate_mlkem_key(key)?;
		let expected = u64::from(
			32 * if key.k == 4 {
				11 * key.k + 5
			} else {
				10 * key.k + 4
			},
		);
		{
			let state = self.state.borrow();
			if !ciphertext.belongs_to(&state.device) || ciphertext.size() != expected {
				return Err(Error::invalid_argument(
					"ML-KEM ciphertext ownership or extent mismatch",
				));
			}
			state
				.device
				.require_kernel(super::dna::kernel::KernelId::CryptographyMlKemDecapsU8)?;
		}
		self.flush_impl(FlushTiming::Untimed)?;
		let mut state = self.state.borrow_mut();
		let private = Arc::new(SecretBuffer::new(&state.device, 32)?);
		let (command, witness) = key
			.private
			.record_mlkem_decaps(ciphertext, &private, key.k)?;
		let ready = submit_recorded(&mut state, command)?;
		let erasure = SecretErasure::new(ready.clone(), witness);
		Ok((
			MlKemSharedSecret {
				runtime: self.clone(),
				private,
				ready,
			},
			erasure,
		))
	}

	pub(super) fn erase_mlkem_shared_secret(
		&self,
		secret: MlKemSharedSecret,
	) -> Result<SecretErasure> {
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"ML-KEM secret erasure cannot enter capture",
				));
			}
			if !Rc::ptr_eq(&secret.runtime.state, &self.state)
				|| !secret.private.belongs_to(&state.device)
				|| !secret.ready.comes_from(&state.device)
			{
				return Err(Error::invalid_argument(
					"ML-KEM shared secret requires its originating Runtime",
				));
			}
		}
		self.flush_impl(FlushTiming::Untimed)?;
		let mut state = self.state.borrow_mut();
		let (command, witness) = secret.private.record_retained_erasure()?;
		let event = submit_recorded(&mut state, command)?;
		Ok(SecretErasure::new(event, witness))
	}

	/// Declassification boundary: the shared secret stays private while a
	/// keyed hash absorbs public info and emits only public derived bytes.
	pub(super) fn derive_mlkem_shared_secret(
		&self,
		secret: &MlKemSharedSecret,
		info: &Buffer,
		info_len: u32,
		output_len: u32,
	) -> Result<(Buffer, SecretErasure)> {
		{
			let state = self.state.borrow();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"ML-KEM shared-secret derivation cannot enter capture",
				));
			}
			if !Rc::ptr_eq(&secret.runtime.state, &self.state)
				|| !secret.private.belongs_to(&state.device)
				|| !secret.ready.comes_from(&state.device)
			{
				return Err(Error::invalid_argument(
					"ML-KEM shared secret requires its originating Runtime",
				));
			}
			if !info.belongs_to(&state.device) {
				return Err(Error::invalid_argument(
					"ML-KEM derivation info requires the originating device",
				));
			}
			state
				.device
				.require_kernel(super::dna::kernel::KernelId::CryptographyMlKemSharedDeriveU8)?;
		}
		self.flush_impl(FlushTiming::Untimed)?;
		let mut state = self.state.borrow_mut();
		let output = Buffer::host_visible_storage(
			&state.device,
			usize::try_from(output_len)
				.map_err(|_| Error::invalid_argument("ML-KEM derivation extent overflow"))?,
		)?;
		let (command, witness) = secret
			.private
			.record_shared_derive(info, &output, info_len, output_len)?;
		let event = submit_recorded(&mut state, command)?;
		Ok((output, SecretErasure::new(event, witness)))
	}
}

impl RuntimeHandle {
	pub(crate) fn checkpoint(&self, timed: bool) -> Result<Event> {
		self.checkpoint_impl(if timed {
			FlushTiming::Fresh
		} else {
			FlushTiming::Untimed
		})
	}

	/// Checkpoint with a caller-owned timestamp pair. The pair is retained
	/// through command retirement but not exposed on the returned event.
	pub(crate) fn checkpoint_timed_with(&self, pair: &super::TimestampPair) -> Result<Event> {
		self.checkpoint_impl(FlushTiming::Borrowed(pair.clone()))
	}

	fn checkpoint_impl(&self, timing: FlushTiming) -> Result<Event> {
		let timed = !matches!(timing, FlushTiming::Untimed);
		if let Some(event) = self.flush_impl(timing)? {
			return Ok(event);
		}
		if timed {
			return Err(Error::failed_precondition(
				"timed checkpoint requires pending eager work",
			));
		}
		let mut state = self.state.borrow_mut();
		let command = state.device.record_empty()?;
		submit_recorded(&mut state, command)
	}

	pub(crate) fn record_semantic(
		&self,
		dispatch: ComputeDispatch<'_>,
		semantic: SemanticDispatch<'_>,
	) -> Result<()> {
		let mut state = self.state.borrow_mut();
		let device = state.device.clone();
		state.session.record_semantic(&device, dispatch, semantic)
	}

	pub(crate) fn compute_shared_memory_bytes(&self) -> u32 {
		self.state.borrow().device.compute_shared_memory_bytes()
	}

	pub(crate) fn uses_compatibility_profile(&self) -> bool {
		self.state.borrow().device.physical().profile
			== super::device::features::ExecutionProfile::Compatibility
	}

	pub(crate) fn linear_dispatch_grid(&self, count: u32, group_size: u32) -> Result<[u32; 3]> {
		self
			.state
			.borrow()
			.device
			.linear_dispatch_grid(count, group_size)
	}

	/// Queried per-dimension compute dispatch group limits of the selected device.
	pub(crate) fn max_compute_work_group_count(&self) -> [u32; 3] {
		self.state.borrow().device.max_compute_work_group_count()
	}

	pub(crate) fn record_optional_semantic(
		&self,
		dispatch: ComputeDispatch<'_>,
		semantic: OptionalSemanticDispatch<'_>,
	) -> Result<()> {
		let mut state = self.state.borrow_mut();
		let device = state.device.clone();
		state
			.session
			.record_optional_semantic(&device, dispatch, semantic)
	}

	pub(crate) fn record_fused_semantic(
		&self,
		dispatch: ComputeDispatch<'_>,
		semantics: &[SemanticDispatch<'_>],
	) -> Result<()> {
		let mut state = self.state.borrow_mut();
		let device = state.device.clone();
		state
			.session
			.record_fused_semantic(&device, dispatch, semantics)
	}

	pub(crate) fn record_split_semantic(
		&self,
		dispatches: &[ComputeDispatch<'_>],
		semantic: SemanticDispatch<'_>,
	) -> Result<()> {
		let mut state = self.state.borrow_mut();
		let device = state.device.clone();
		state
			.session
			.record_split_semantic(&device, dispatches, semantic)
	}

	pub(crate) fn record_split_optional_semantic(
		&self,
		dispatches: &[ComputeDispatch<'_>],
		semantic: OptionalSemanticDispatch<'_>,
	) -> Result<()> {
		let mut state = self.state.borrow_mut();
		let device = state.device.clone();
		state
			.session
			.record_split_optional_semantic(&device, dispatches, semantic)
	}

	#[cfg(feature = "audio")]
	pub(crate) fn record_audio_semantic(
		&self,
		dispatch: ComputeDispatch<'_>,
		semantic: AudioSemanticDispatch<'_>,
	) -> Result<()> {
		let mut state = self.state.borrow_mut();
		let device = state.device.clone();
		state
			.session
			.record_audio_semantic(&device, dispatch, semantic)
	}

	#[cfg(feature = "image")]
	pub(crate) fn record_image_semantic(
		&self,
		dispatch: ComputeDispatch<'_>,
		semantic: ImageSemanticDispatch<'_>,
	) -> Result<()> {
		let mut state = self.state.borrow_mut();
		let device = state.device.clone();
		state
			.session
			.record_image_semantic(&device, dispatch, semantic)
	}

	#[cfg(feature = "image")]
	pub(crate) fn record_image_split_semantic(
		&self,
		dispatches: &[ComputeDispatch<'_>],
		semantic: ImageSemanticDispatch<'_>,
	) -> Result<()> {
		let mut state = self.state.borrow_mut();
		let device = state.device.clone();
		state
			.session
			.record_image_split_semantic(&device, dispatches, semantic)
	}

	#[cfg(feature = "audio")]
	pub(crate) fn record_audio_split_semantic(
		&self,
		dispatches: &[ComputeDispatch<'_>],
		semantic: AudioSemanticDispatch<'_>,
	) -> Result<()> {
		let mut state = self.state.borrow_mut();
		let device = state.device.clone();
		state
			.session
			.record_audio_split_semantic(&device, dispatches, semantic)
	}

	pub(crate) fn attach_semantic_autograd(
		&self,
		matrix_value: u64,
		sequence: u64,
	) -> Result<Option<(super::SemanticOpId, u64)>> {
		self
			.state
			.borrow_mut()
			.session
			.attach_autograd(matrix_value, sequence)
	}

	pub(crate) fn semantic_operation_count(&self) -> usize {
		self.state.borrow().session.semantic_operation_count()
	}

	pub(crate) fn complete_semantic_autograd(
		&self,
		forward: super::SemanticOpId,
		sequence: u64,
		generation: u64,
		backward_first: usize,
	) -> Result<()> {
		self
			.state
			.borrow_mut()
			.session
			.complete_autograd(forward, sequence, generation, backward_first)
	}

	pub(crate) fn flush(&self) -> Result<Option<Event>> {
		self.flush_impl(FlushTiming::Untimed)
	}

	fn flush_impl(&self, timing: FlushTiming) -> Result<Option<Event>> {
		let mut state = self.state.borrow_mut();
		if state.capture_active {
			return Err(Error::failed_precondition(
				"cannot submit eager work while execution capture is active",
			));
		}
		let device = state.device.clone();
		let Some(pending) = state.session.take(&device, &[])? else {
			return Ok(None);
		};
		let runs = pending.graph.queue_runs();
		if runs.len() > 1 {
			let start = state.next_epoch;
			let completion = (|| {
				if matches!(timing, FlushTiming::Borrowed(_)) {
					return Err(Error::missing_capability(
						"borrowed timing requires a single queue family",
					));
				}
				let timed = matches!(timing, FlushTiming::Fresh);
				let mut commands = RecordedBatch::new(&device);
				for run in runs {
					let command = device
						.record_reusable_graph_range(&pending.graph, run.nodes)?
						.submission();
					commands.push(if timed {
						device.time_reusable_command(command)?
					} else {
						command
					});
				}
				submit_recorded_batch(&mut state, commands, timed)
			})();
			return match completion {
				Ok(event) => {
					pending.mark_submitted(&event);
					Ok(Some(event))
				}
				Err(error) => {
					if state.next_epoch != start {
						pending.graph.invalidate_video_owners();
					}
					pending.mark_failed();
					Err(error)
				}
			};
		}
		let borrowed = matches!(timing, FlushTiming::Borrowed(_));
		let recorded = match timing {
			FlushTiming::Untimed => state.device.record_compute_graph(&pending.graph),
			FlushTiming::Fresh => state.device.record_timed_compute_graph(&pending.graph),
			FlushTiming::Borrowed(pair) => state
				.device
				.record_timed_compute_graph_with(&pending.graph, pair),
		};
		let recorded = recorded.map(|mut command| {
			if borrowed {
				command.suppress_event_timing();
			}
			command
		});
		match recorded {
			Ok(command) => match submit_recorded(&mut state, command) {
				Ok(event) => {
					pending.mark_submitted(&event);
					Ok(Some(event))
				}
				Err(error) => {
					pending.mark_failed();
					Err(error)
				}
			},
			Err(error) => {
				pending.mark_failed();
				Err(error)
			}
		}
	}

	fn submit_plan(&self, plan: &ExecutionPlan, timed: bool) -> Result<Event> {
		if !plan.belongs_to(self) {
			return Err(Error::invalid_argument(
				"execution plan belongs to another runtime",
			));
		}
		self.flush()?;
		let mut state = self.state.borrow_mut();
		let ranges = match plan.submission_ranges(&state.device) {
			Ok(ranges) => ranges,
			Err(error) => {
				plan.mark_failed();
				return Err(error);
			}
		};
		// One submission range maps to one command buffer; ranges are
		// bounded by queue runs, so each command stays on one queue family.
		// Recording against the full graph keeps both sides of every
		// cross-family ownership transfer — the producer range emits the
		// release and the consumer range's first hazard emits the acquire.
		let start = state.next_epoch;
		let completion = (|| {
			plan.graph().validate_video_owners()?;
			let mut commands = RecordedBatch::new(&state.device);
			if plan.graph().has_video() {
				for range in ranges {
					commands.push(
						state
							.device
							.record_fresh_graph_range(plan.graph(), range, timed)?,
					);
				}
				plan.count_command_recording();
			} else if ranges.len() > plan.graph().queue_runs().len() {
				for range in ranges {
					let command = state
						.device
						.record_reusable_graph_range(plan.graph(), range)?
						.submission();
					commands.push(if timed {
						state.device.time_reusable_command(command)?
					} else {
						command
					});
				}
			} else {
				for command in plan.reusable_commands(&state.device)? {
					commands.push(if timed {
						state.device.time_reusable_command(command)?
					} else {
						command
					});
				}
			}
			submit_recorded_batch(&mut state, commands, timed)
		})();
		match completion {
			Ok(event) => {
				plan.mark_submitted(&event);
				Ok(event)
			}
			Err(error) => {
				if state.next_epoch != start {
					plan.graph().invalidate_video_owners();
				}
				plan.mark_failed();
				Err(error)
			}
		}
	}
}

impl SemanticLoweringScope {
	/// Record one private physical dispatch owned by this composite lowering.
	pub(crate) fn record_physical(&self, dispatch: ComputeDispatch<'_>) -> Result<()> {
		let mut state = self.runtime.state.borrow_mut();
		let device = state.device.clone();
		state.session.record_physical_lowering(&device, dispatch)
	}

	pub(crate) fn commit(mut self, semantic: SemanticDispatch<'_>) -> Result<()> {
		let result = self
			.runtime
			.state
			.borrow_mut()
			.session
			.finish_semantic_lowering(semantic);
		self.active = false;
		result.map(|_| ())
	}

	pub(crate) fn commit_optional(mut self, semantic: OptionalSemanticDispatch<'_>) -> Result<()> {
		let result = self
			.runtime
			.state
			.borrow_mut()
			.session
			.finish_optional_semantic_lowering(semantic);
		self.active = false;
		result.map(|_| ())
	}

	#[cfg(feature = "ml")]
	pub(crate) fn commit_quant(mut self, semantic: QuantSemanticDispatch<'_>) -> Result<()> {
		let result = self
			.runtime
			.state
			.borrow_mut()
			.session
			.finish_quant_semantic_lowering(semantic);
		self.active = false;
		result.map(|_| ())
	}
}

impl Drop for SemanticLoweringScope {
	fn drop(&mut self) {
		if !self.active {
			return;
		}
		self
			.runtime
			.state
			.borrow_mut()
			.session
			.cancel_semantic_lowering();
	}
}

struct CaptureGuard {
	runtime: RuntimeHandle,
	active: bool,
	/// Heap descriptor writes issued before capture began; the delta at
	/// finish is this plan's binding cost (OA-CC-21 census).
	descriptor_writes_before: u64,
}

/// Movable private recording transaction used by stateful domain sessions.
pub(crate) struct RecordingTransaction {
	guard: Option<CaptureGuard>,
}

impl RecordingTransaction {
	pub(crate) fn begin(runtime: RuntimeHandle) -> Result<Self> {
		Ok(Self {
			guard: Some(CaptureGuard::begin(runtime)?),
		})
	}

	pub(crate) fn submit(mut self, timed: bool) -> Result<Event> {
		let guard = self.guard.take().expect("recording transaction guard");
		let runtime = guard.runtime.clone();
		let plan = guard.finish(&[])?;
		runtime.submit_plan(&plan, timed)
	}
}

impl CaptureGuard {
	fn begin(runtime: RuntimeHandle) -> Result<Self> {
		{
			let mut state = runtime.state.borrow_mut();
			if state.capture_active {
				return Err(Error::failed_precondition(
					"nested execution capture is not supported",
				));
			}
			if !state.session.is_empty() {
				return Err(Error::failed_precondition(
					"pending eager work must be submitted before execution capture",
				));
			}
			state.session.begin_capture()?;
			state.capture_active = true;
			state.capture_generation = state.capture_generation.wrapping_add(1).max(1);
		}
		let descriptor_writes_before = runtime.descriptor_write_count();
		Ok(Self {
			runtime,
			active: true,
			descriptor_writes_before,
		})
	}

	fn finish(mut self, observed_outputs: &[&Matrix]) -> Result<ExecutionPlan> {
		let pending = {
			let mut state = self.runtime.state.borrow_mut();
			let device = state.device.clone();
			let pending = match state.session.take(&device, observed_outputs) {
				Ok(pending) => pending,
				Err(error) => {
					state.session.abort_capture();
					state.capture_active = false;
					self.active = false;
					return Err(error);
				}
			};
			state.session.end_capture();
			state.capture_active = false;
			self.active = false;
			pending
		};
		let Some(pending) = pending else {
			return Err(Error::failed_precondition(
				"execution capture recorded no executable work",
			));
		};
		pending.mark_captured();
		let mut plan = ExecutionPlan::new(self.runtime.clone(), pending, false)?;
		plan.set_descriptor_write_count(
			self
				.runtime
				.descriptor_write_count()
				.saturating_sub(self.descriptor_writes_before),
		);
		Ok(plan)
	}

	fn finish_preserving(mut self, observed_outputs: &[&Matrix]) -> Result<ExecutionPlan> {
		let pending = {
			let mut state = self.runtime.state.borrow_mut();
			let pending = state.session.snapshot(&state.device, observed_outputs);
			state.capture_active = false;
			self.active = false;
			state.session.end_capture();
			pending?
		};
		let Some(pending) = pending else {
			return Err(Error::failed_precondition(
				"execution capture recorded no executable work",
			));
		};
		let mut plan = ExecutionPlan::new(self.runtime.clone(), pending, true)?;
		plan.set_descriptor_write_count(
			self
				.runtime
				.descriptor_write_count()
				.saturating_sub(self.descriptor_writes_before),
		);
		plan.validate_training_replay_safety()?;
		let mut state = self.runtime.state.borrow_mut();
		plan.precompile(&state.device)?;
		state.session.commit_captured_snapshot()?;
		Ok(plan)
	}
}

impl Drop for CaptureGuard {
	fn drop(&mut self) {
		if !self.active {
			return;
		}
		let mut state = self.runtime.state.borrow_mut();
		state.session.abort_capture();
		state.capture_active = false;
	}
}

fn require_immediate_batch(state: &RuntimeState) -> Result<()> {
	if state.capture_active || state.secret_scope.is_some() {
		return Err(Error::failed_precondition(
			"an immediate command batch requires an runtime outside capture and secret lowering",
		));
	}
	Ok(())
}

/// Submit a fully recorded batch through the runtime timeline and publish
/// its last exact epoch. A failed submit leaves the remaining commands in
/// the batch guard, which frees them without submitting.
fn submit_recorded_batch(
	state: &mut RuntimeState,
	batch: RecordedBatch,
	timed: bool,
) -> Result<Event> {
	submit_recorded_batch_with(state, batch, timed, submit_recorded)
}

fn submit_recorded_batch_with(
	state: &mut RuntimeState,
	mut batch: RecordedBatch,
	timed: bool,
	mut submit: impl FnMut(&mut RuntimeState, RecordedCommandBuffer) -> Result<Event>,
) -> Result<Event> {
	require_immediate_batch(state)?;
	if !batch.belongs_to(&state.device) {
		return Err(Error::invalid_argument(
			"command batch belongs to another runtime",
		));
	}
	let count = u64::try_from(batch.len())
		.ok()
		.filter(|count| *count != 0)
		.ok_or_else(|| Error::invalid_argument("command batch must be nonempty"))?;
	state
		.next_epoch
		.checked_add(count)
		.ok_or_else(|| Error::resource_exhausted("Vulkan submission epoch exhausted"))?;
	#[cfg(feature = "video")]
	let mut statuses = Vec::new();
	#[cfg(feature = "video")]
	let mut receipts = Vec::new();
	let first_command = batch.next().expect("nonempty command batch");
	#[cfg(feature = "video")]
	{
		statuses.extend(first_command.decode_statuses.iter().cloned());
		receipts.extend(first_command.encode_receipts.iter().cloned());
	}
	let mut completion = submit(state, first_command)?;
	let first = timed.then(|| completion.clone());
	while let Some(command) = batch.next() {
		#[cfg(feature = "video")]
		{
			statuses.extend(command.decode_statuses.iter().cloned());
			receipts.extend(command.encode_receipts.iter().cloned());
		}
		completion = submit(state, command)?;
	}
	if let Some(first) = first {
		completion.set_timing_start(&first);
	}
	#[cfg(feature = "video")]
	{
		completion.set_decode_statuses(statuses);
		completion.set_encode_receipts(receipts);
	}
	Ok(completion)
}

fn submit_recorded(state: &mut RuntimeState, command: RecordedCommandBuffer) -> Result<Event> {
	if let Some(scope) = &mut state.secret_scope {
		let index = u64::try_from(scope.pending.len())
			.ok()
			.and_then(|index| index.checked_add(1));
		let Some(epoch) = index.and_then(|index| state.next_epoch.checked_add(index)) else {
			state.device.free(command);
			return Err(Error::resource_exhausted(
				"Vulkan submission epoch exhausted",
			));
		};
		if let Err(error) = state.retirement.prepare() {
			state.device.free(command);
			return Err(error);
		}
		let (deferred, ticket) = state.retirement.reserve();
		let node = SecretScopeNode {
			uses_secret: command.has_secret_use(),
			records_erasure: command.has_secret_erasure(),
			retains_public: command.has_public_resources(),
		};
		scope.nodes.push(node);
		let timing = command.timing();
		scope.pending.push(DeferredSubmission {
			epoch,
			command,
			deferred,
			ticket: ticket.clone(),
		});
		return Ok(Event::new(state.device.clone(), epoch, ticket, timing));
	}
	let Some(epoch) = state.next_epoch.checked_add(1) else {
		state.device.free(command);
		return Err(Error::resource_exhausted(
			"Vulkan submission epoch exhausted",
		));
	};
	if let Err(error) = state.retirement.prepare() {
		state.device.free(command);
		return Err(error);
	}
	let pool_kind = command.pool_kind();
	if let Err(error) = state.device.submit(&command, epoch) {
		state.device.free(command);
		return Err(error);
	}
	let timing = command.timing();
	state.next_epoch = epoch;
	state.last_pool_kind = Some(pool_kind);
	if pool_kind == CommandPoolKind::Compute {
		state.last_compute_epoch = epoch;
	}
	let retirement = state.retirement.retire(command, epoch)?;
	Ok(Event::new(state.device.clone(), epoch, retirement, timing))
}

fn compute_stage_wait(epoch: u64) -> Vec<TimelineWait> {
	if epoch == 0 {
		Vec::new()
	} else {
		vec![TimelineWait {
			epoch,
			stage_mask: vk::PipelineStageFlags2::from_raw(
				vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT.as_raw(),
			),
		}]
	}
}

/// Submit `command` waiting only on exact `waits` timeline dependencies instead
/// of serializing behind `epoch - 1` at `ALL_COMMANDS_BIT`.
///
/// When `command` targets a different Vulkan queue family than the previous
/// submission, a monotonic guard edge is added so the shared timeline semaphore
/// always advances in strict order.
fn submit_recorded_with_waits(
	state: &mut RuntimeState,
	command: RecordedCommandBuffer,
	waits: &[TimelineWait],
) -> Result<Event> {
	if state.secret_scope.is_some() {
		return submit_recorded(state, command);
	}
	let Some(epoch) = state.next_epoch.checked_add(1) else {
		state.device.free(command);
		return Err(Error::resource_exhausted(
			"Vulkan submission epoch exhausted",
		));
	};
	if let Err(error) = state.retirement.prepare() {
		state.device.free(command);
		return Err(error);
	}
	let pool_kind = command.pool_kind();
	let mut effective_waits: Vec<TimelineWait> = waits
		.iter()
		.copied()
		.filter(|w| w.epoch > 0 && w.epoch <= state.next_epoch)
		.collect();
	if state.next_epoch > 0
		&& let Some(prev_kind) = state.last_pool_kind
	{
		let same_family = state
			.device
			.family_for_pool_kind(prev_kind)
			.ok()
			.zip(state.device.family_for_pool_kind(pool_kind).ok())
			.is_some_and(|(a, b)| a == b);
		if !same_family && !effective_waits.iter().any(|w| w.epoch == state.next_epoch) {
			effective_waits.push(TimelineWait {
				epoch: state.next_epoch,
				stage_mask: vk::PipelineStageFlags2::from_raw(
					vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT.as_raw(),
				),
			});
		}
	}
	if let Err(error) = state
		.device
		.submit_with_waits(&command, epoch, &effective_waits)
	{
		state.device.free(command);
		return Err(error);
	}
	let timing = command.timing();
	state.next_epoch = epoch;
	state.last_pool_kind = Some(pool_kind);
	if pool_kind == CommandPoolKind::Compute {
		state.last_compute_epoch = epoch;
	}
	let retirement = state.retirement.retire(command, epoch)?;
	Ok(Event::new(state.device.clone(), epoch, retirement, timing))
}

#[cfg(feature = "crypto")]
#[cfg(test)]
#[path = "../../../../test/rs/lib/runtime/secret_runtime_unit.rs"]
mod secret_tests;

#[cfg(test)]
#[path = "../../../../test/rs/lib/runtime/device_owner_unit.rs"]
mod device_owner_tests;

#[cfg(feature = "full")]
#[cfg(test)]
#[path = "../../../../test/rs/lib/runtime/jit_chain_unit.rs"]
mod jit_chain_tests;

#[cfg(test)]
#[path = "../../../../test/rs/lib/runtime/recorded_batch_unit.rs"]
mod recorded_batch_tests;
