//! Progressive budgeted texture mip streamer.
//!
//! Renders immediately using a coarse low-mip placeholder (`<= 64×64` by
//! default, uploaded in < 0.2 ms), then asynchronously streams finer mip levels
//! (`128 → 256 → 512 → 1024 → 4096`) over a budgeted per-frame transfer ring
//! (`DEFAULT_STREAM_BUDGET_BYTES = 8 MiB/frame`), promoting each texture's
//! active `VkImageView` base mip once its exact Vulkan transfer `Event`
//! completes.

use std::{cell::RefCell, collections::VecDeque, rc::Rc, sync::Arc};

use crate::{
	Error, Event, Result, Runtime,
	runtime::{MeshBuffer, NativeRgbaImage, RuntimeHandle},
};

use super::{Ktx2Image, Texture, texture::texture_from_native};

/// Default per-frame host→GPU mip streaming budget (8 MiB).
pub const DEFAULT_STREAM_BUDGET_BYTES: usize = 8 * 1024 * 1024;

/// Default maximum edge (pixels) for immediate placeholder residency.
pub const DEFAULT_PLACEHOLDER_MAX_EDGE: u32 = 64;

/// Summary returned by one [`MipStreamer::pump`] tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MipStreamStatus {
	/// Number of finer mip levels promoted into live `VkImageView`s on this tick.
	pub promoted_mips: usize,
	/// Number of mip levels submitted asynchronously on this tick.
	pub submitted_mips: usize,
	/// Staging bytes submitted on this tick.
	pub submitted_bytes: usize,
	/// Pending mip bytes still queued for future frames.
	pub pending_bytes: usize,
	/// Number of in-flight asynchronous GPU transfer batches.
	pub in_flight_batches: usize,
}

struct StreamedTextureInner {
	runtime: RuntimeHandle,
	native: Rc<NativeRgbaImage>,
	width: u32,
	height: u32,
	resident_base_mip: u32,
	/// Previously active views kept alive until the caller drops older frames.
	retired_views: Vec<(Event, Rc<NativeRgbaImage>)>,
}

/// Handle to a progressively streamed GPU texture whose resident resolution
/// improves seamlessly as [`MipStreamer::pump`] promotes finer mip levels.
#[derive(Clone)]
pub struct StreamedTexture {
	inner: Rc<RefCell<StreamedTextureInner>>,
}

impl StreamedTexture {
	/// Return a [`Texture`] backed by the currently resident `VkImageView`.
	pub fn texture(&self) -> Result<Texture> {
		let inner = self.inner.borrow();
		texture_from_native(inner.runtime.clone(), Rc::clone(&inner.native))
	}

	/// Currently resident mip dimensions `[width, height]`.
	pub fn resident_extent(&self) -> [u32; 2] {
		self.inner.borrow().native.resident_extent()
	}

	/// Full target texture dimensions `[width, height]`.
	pub fn full_extent(&self) -> [u32; 2] {
		let inner = self.inner.borrow();
		[inner.width, inner.height]
	}

	/// Currently resident base mip level (`0` = full resolution).
	pub fn resident_base_mip(&self) -> u32 {
		self.inner.borrow().resident_base_mip
	}

	/// True once mip level 0 (full resolution) is resident on GPU.
	pub fn is_fully_resident(&self) -> bool {
		self.inner.borrow().resident_base_mip == 0
	}
}

struct PendingMipJob {
	target: Rc<RefCell<StreamedTextureInner>>,
	mip_level: u32,
	bytes: Vec<u8>,
}

struct InFlightBatch {
	event: Event,
	_staging: Arc<MeshBuffer>,
	promotions: Vec<(Rc<RefCell<StreamedTextureInner>>, u32)>,
}

/// Budgeted asynchronous mip-level streaming scheduler over one [`Runtime`].
pub struct MipStreamer {
	runtime: RuntimeHandle,
	budget_bytes: usize,
	queue: VecDeque<PendingMipJob>,
	pending_bytes: usize,
	in_flight: Vec<InFlightBatch>,
}

impl MipStreamer {
	/// Create a streamer bound to `runtime` with a per-frame transfer byte budget.
	pub fn new(runtime: &Runtime, budget_bytes: usize) -> Self {
		Self {
			runtime: runtime.handle(),
			budget_bytes: budget_bytes.max(1),
			queue: VecDeque::new(),
			pending_bytes: 0,
			in_flight: Vec::new(),
		}
	}

	/// Return the configured per-frame byte budget.
	pub const fn budget_bytes(&self) -> usize {
		self.budget_bytes
	}

	/// Return total bytes still queued for future asynchronous transfers.
	pub const fn pending_bytes(&self) -> usize {
		self.pending_bytes
	}

	/// True when no pending mip jobs or in-flight GPU transfers remain.
	pub fn is_idle(&self) -> bool {
		self.queue.is_empty() && self.in_flight.is_empty()
	}

	/// Enqueue a pre-mipped KTX2 texture (BC1/BC3/BC4/BC5/BC7 or RGBA8):
	/// immediately uploads the coarse placeholder tail (`<= placeholder_max_edge`)
	/// and queues finer mips coarsest-to-finest for budgeted async promotion.
	pub fn enqueue_ktx2(
		&mut self,
		ktx2: Ktx2Image,
		placeholder_max_edge: u32,
	) -> Result<StreamedTexture> {
		let total_mips = ktx2.mips.len() as u32;
		let initial_base = choose_placeholder_base_mip(
			ktx2.width,
			ktx2.height,
			total_mips,
			placeholder_max_edge.max(1),
		);
		let initial_mips: Vec<(u32, &[u8])> = (initial_base..total_mips)
			.map(|mip| (mip, ktx2.mips[mip as usize].as_slice()))
			.collect();
		let native = self.runtime.allocate_streamed_image(
			ktx2.width,
			ktx2.height,
			ktx2.format.vk_format(),
			total_mips,
			initial_base,
			&initial_mips,
		)?;
		let inner = Rc::new(RefCell::new(StreamedTextureInner {
			runtime: self.runtime.clone(),
			native,
			width: ktx2.width,
			height: ktx2.height,
			resident_base_mip: initial_base,
			retired_views: Vec::new(),
		}));
		// Queue finer mips coarsest-to-finest so every promoted base_mip is contiguous.
		for mip in (0..initial_base).rev() {
			let bytes = ktx2.mips[mip as usize].clone();
			self.pending_bytes = self.pending_bytes.saturating_add(bytes.len());
			self.queue.push_back(PendingMipJob {
				target: Rc::clone(&inner),
				mip_level: mip,
				bytes,
			});
		}
		Ok(StreamedTexture { inner })
	}

	/// Enqueue a packed RGBA8 texture by generating its CPU mip chain, uploading
	/// the coarse placeholder tail immediately, and streaming finer mips
	/// asynchronously within the per-frame budget.
	pub fn enqueue_rgba8(
		&mut self,
		rgba: &[u8],
		width: u32,
		height: u32,
		srgb: bool,
		placeholder_max_edge: u32,
	) -> Result<StreamedTexture> {
		if width == 0 || height == 0 {
			return Err(Error::invalid_argument(
				"MipStreamer::enqueue_rgba8 requires non-zero dimensions",
			));
		}
		let expected = (width as usize)
			.checked_mul(height as usize)
			.and_then(|n| n.checked_mul(4))
			.ok_or_else(|| Error::out_of_range("RGBA8 texture size overflows usize"))?;
		if rgba.len() != expected {
			return Err(Error::invalid_argument(
				"MipStreamer::enqueue_rgba8 byte length mismatch",
			));
		}
		let mips = build_rgba8_mip_chain(rgba, width, height);
		let ktx2 = Ktx2Image {
			width,
			height,
			format: if srgb {
				super::Ktx2Format::Rgba8Srgb
			} else {
				super::Ktx2Format::Rgba8Unorm
			},
			mips,
		};
		self.enqueue_ktx2(ktx2, placeholder_max_edge)
	}

	/// Poll completed asynchronous transfer batches, promote newly resident
	/// `VkImageView`s, and submit up to `budget_bytes` of pending mip uploads.
	/// Never blocks on the GPU.
	pub fn pump(&mut self) -> Result<MipStreamStatus> {
		let mut status = MipStreamStatus::default();
		// 1. Poll in-flight batches and promote completed mip levels.
		let mut still_in_flight = Vec::with_capacity(self.in_flight.len());
		for batch in self.in_flight.drain(..) {
			if batch.event.is_complete()? {
				for (target, new_mip) in batch.promotions {
					let mut inner = target.borrow_mut();
					inner
						.retired_views
						.retain(|(ev, _)| !matches!(ev.is_complete(), Ok(true)));
					if new_mip < inner.resident_base_mip {
						let promoted = self
							.runtime
							.promote_streamed_image_base_mip(&inner.native, new_mip)?;
						let old = std::mem::replace(&mut inner.native, promoted);
						inner.resident_base_mip = new_mip;
						inner.retired_views.push((batch.event.clone(), old));
						status.promoted_mips += 1;
					}
				}
			} else {
				still_in_flight.push(batch);
			}
		}
		self.in_flight = still_in_flight;

		// 2. Pop up to `budget_bytes` of pending mip levels (always admitting at
		//    least one job if nothing is currently in flight so large 4K mips
		//    make forward progress).
		let mut jobs = Vec::new();
		let mut batch_bytes = 0usize;
		while let Some(front) = self.queue.front() {
			let job_bytes = front.bytes.len();
			if !jobs.is_empty() && batch_bytes.saturating_add(job_bytes) > self.budget_bytes {
				break;
			}
			if jobs.is_empty() && !self.in_flight.is_empty() && job_bytes > self.budget_bytes {
				break;
			}
			let job = self.queue.pop_front().expect("front exists");
			self.pending_bytes = self.pending_bytes.saturating_sub(job.bytes.len());
			batch_bytes = batch_bytes.saturating_add(job.bytes.len());
			jobs.push(job);
		}

		if !jobs.is_empty() {
			// Retain Rc clones of current NativeRgbaImages for the duration of recording.
			let natives: Vec<Rc<NativeRgbaImage>> = jobs
				.iter()
				.map(|j| Rc::clone(&j.target.borrow().native))
				.collect();
			let refs: Vec<(&NativeRgbaImage, u32, &[u8])> = natives
				.iter()
				.zip(jobs.iter())
				.map(|(img, job)| (img.as_ref(), job.mip_level, job.bytes.as_slice()))
				.collect();
			let (event, staging) = self.runtime.stream_image_mips_async(&refs)?;
			let promotions: Vec<_> = jobs
				.iter()
				.map(|j| (Rc::clone(&j.target), j.mip_level))
				.collect();
			status.submitted_mips = jobs.len();
			status.submitted_bytes = batch_bytes;
			self.in_flight.push(InFlightBatch {
				event,
				_staging: staging,
				promotions,
			});
		}

		status.pending_bytes = self.pending_bytes;
		status.in_flight_batches = self.in_flight.len();
		Ok(status)
	}

	/// Explicitly wait for any currently in-flight transfer batch to finish,
	/// then run one [`Self::pump`] tick to promote its views.
	pub fn wait_next(&mut self) -> Result<MipStreamStatus> {
		if let Some(first) = self.in_flight.first() {
			first.event.wait()?;
		}
		self.pump()
	}
}

fn choose_placeholder_base_mip(
	width: u32,
	height: u32,
	total_mips: u32,
	placeholder_max_edge: u32,
) -> u32 {
	for mip in 0..total_mips {
		let w = (width >> mip).max(1);
		let h = (height >> mip).max(1);
		if w.max(h) <= placeholder_max_edge {
			return mip;
		}
	}
	total_mips.saturating_sub(1)
}

fn build_rgba8_mip_chain(base: &[u8], mut width: u32, mut height: u32) -> Vec<Vec<u8>> {
	let total = width.max(height).ilog2() + 1;
	let mut mips = Vec::with_capacity(total as usize);
	mips.push(base.to_vec());
	while width > 1 || height > 1 {
		let prev = mips.last().expect("mip 0 pushed");
		let next_w = (width / 2).max(1);
		let next_h = (height / 2).max(1);
		let mut next = vec![0u8; (next_w as usize) * (next_h as usize) * 4];
		for y in 0..next_h as usize {
			let sy0 = (y * 2).min(height as usize - 1);
			let sy1 = (sy0 + 1).min(height as usize - 1);
			for x in 0..next_w as usize {
				let sx0 = (x * 2).min(width as usize - 1);
				let sx1 = (sx0 + 1).min(width as usize - 1);
				let idx = [
					(sy0 * width as usize + sx0) * 4,
					(sy0 * width as usize + sx1) * 4,
					(sy1 * width as usize + sx0) * 4,
					(sy1 * width as usize + sx1) * 4,
				];
				let dst = (y * next_w as usize + x) * 4;
				for c in 0..4 {
					let sum = u32::from(prev[idx[0] + c])
						+ u32::from(prev[idx[1] + c])
						+ u32::from(prev[idx[2] + c])
						+ u32::from(prev[idx[3] + c]);
					next[dst + c] = ((sum + 2) >> 2) as u8;
				}
			}
		}
		mips.push(next);
		width = next_w;
		height = next_h;
	}
	mips
}
