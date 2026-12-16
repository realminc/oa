//! Dynamic texture requests from Dear ImGui v1.93.1-docking.
//!
//! imgui.h: ImTextureFormat, ImTextureStatus, ImTextureRect, ImTextureData,
//! and ImTextureRef. imgui_draw.cpp: ImTextureData::Create/DestroyPixels,
//! ImTextureDataQueueUpload, and ImTextureDataUpdateNewFrame. The backend
//! consumes pending requests and reports through set_tex_id/set_status.

use super::TextureId;

pub(crate) const TEXTURE_INVALID: TextureId = TextureId(0);

#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TextureFormat {
	Rgba32,
	Alpha8,
}

impl TextureFormat {
	fn bytes_per_pixel(self) -> usize {
		match self {
			TextureFormat::Rgba32 => 4,
			TextureFormat::Alpha8 => 1,
		}
	}
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TextureStatus {
	Ok,
	Destroyed,
	WantCreate,
	WantUpdates,
	WantDestroy,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct TextureRect {
	pub(crate) x: u16,
	pub(crate) y: u16,
	pub(crate) w: u16,
	pub(crate) h: u16,
}

/// Either a resolved backend identifier or a texture awaiting creation,
/// resolved lazily against the context registry like donor `ImTextureRef`.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TextureRef {
	Id(TextureId),
	Texture(u32),
}

const EMPTY_UPDATE: TextureRect = TextureRect {
	x: u16::MAX,
	y: u16::MAX,
	w: 0,
	h: 0,
};

/// Donor `ImTextureData`: specs, pixels, and the update bookkeeping a
/// backend consumes each frame.
#[allow(dead_code)]
pub(crate) struct Texture {
	pub(crate) unique_id: u32,
	pub(crate) status: TextureStatus,
	pub(crate) tex_id: TextureId,
	pub(crate) format: TextureFormat,
	pub(crate) width: u32,
	pub(crate) height: u32,
	pixels: Option<Vec<u8>>,
	pub(crate) used: TextureRect,
	pub(crate) update_rect: TextureRect,
	pub(crate) updates: Vec<TextureRect>,
	pub(crate) unused_frames: u32,
	want_destroy_next_frame: bool,
}

#[allow(dead_code)]
impl Texture {
	pub(crate) fn new(unique_id: u32) -> Self {
		Self {
			unique_id,
			status: TextureStatus::Destroyed,
			tex_id: TEXTURE_INVALID,
			format: TextureFormat::Rgba32,
			width: 0,
			height: 0,
			pixels: None,
			used: TextureRect::default(),
			update_rect: EMPTY_UPDATE,
			updates: Vec::new(),
			unused_frames: 0,
			want_destroy_next_frame: false,
		}
	}

	/// Donor `ImTextureData::Create`: allocate zeroed pixels and request
	/// backend creation.
	pub(crate) fn create(&mut self, format: TextureFormat, width: u32, height: u32) {
		debug_assert_eq!(self.status, TextureStatus::Destroyed);
		self.destroy_pixels();
		self.format = format;
		self.status = TextureStatus::WantCreate;
		self.width = width;
		self.height = height;
		self.pixels = Some(vec![
			0;
			width as usize
				* height as usize
				* format.bytes_per_pixel()
		]);
		self.used = TextureRect::default();
		self.update_rect = EMPTY_UPDATE;
	}

	/// Donor `ImTextureData::DestroyPixels`.
	pub(crate) fn destroy_pixels(&mut self) {
		self.pixels = None;
	}

	/// Donor `ImTextureDataQueueUpload`: grow the queued-update union and
	/// record the rect unless the pending create already covers it.
	pub(crate) fn queue_upload(&mut self, x: u32, y: u32, w: u32, h: u32) {
		debug_assert!(!matches!(
			self.status,
			TextureStatus::WantDestroy | TextureStatus::Destroyed
		));
		let req = TextureRect {
			x: u16::try_from(x).expect("texture update x fits u16"),
			y: u16::try_from(y).expect("texture update y fits u16"),
			w: u16::try_from(w).expect("texture update w fits u16"),
			h: u16::try_from(h).expect("texture update h fits u16"),
		};
		let new_x1 = if self.update_rect.w == 0 {
			0
		} else {
			u32::from(self.update_rect.x) + u32::from(self.update_rect.w)
		}
		.max(x + w);
		let new_y1 = if self.update_rect.h == 0 {
			0
		} else {
			u32::from(self.update_rect.y) + u32::from(self.update_rect.h)
		}
		.max(y + h);
		self.update_rect = TextureRect {
			x: self.update_rect.x.min(req.x),
			y: self.update_rect.y.min(req.y),
			w: u16::try_from(new_x1 - u32::from(self.update_rect.x.min(req.x)))
				.expect("update rect w fits u16"),
			h: u16::try_from(new_y1 - u32::from(self.update_rect.y.min(req.y)))
				.expect("update rect h fits u16"),
		};
		self.used = TextureRect {
			x: self.used.x.min(req.x),
			y: self.used.y.min(req.y),
			w: u16::try_from(
				(u32::from(self.used.x) + u32::from(self.used.w)).max(x + w)
					- u32::from(self.used.x.min(req.x)),
			)
			.expect("used rect w fits u16"),
			h: u16::try_from(
				(u32::from(self.used.y) + u32::from(self.used.h)).max(y + h)
					- u32::from(self.used.y.min(req.y)),
			)
			.expect("used rect h fits u16"),
		};
		if matches!(self.status, TextureStatus::Ok | TextureStatus::WantUpdates) {
			self.status = TextureStatus::WantUpdates;
			self.updates.push(req);
		}
	}

	/// Donor `ImTextureData::SetStatus`: an unscheduled backend destroy with
	/// live pixels immediately re-requests creation.
	pub(crate) fn set_status(&mut self, status: TextureStatus) {
		self.status = status;
		if status == TextureStatus::Destroyed && !self.want_destroy_next_frame && self.pixels.is_some()
		{
			self.status = TextureStatus::WantCreate;
		}
	}

	/// Donor `ImTextureData::SetTexID`.
	pub(crate) fn set_tex_id(&mut self, tex_id: TextureId) {
		self.tex_id = tex_id;
	}

	/// Acknowledge a backend request once its resources are ready.
	pub(crate) fn acknowledge(&mut self, id: TextureId, status: TextureStatus) {
		self.set_tex_id(id);
		if status == TextureStatus::Ok {
			self.clear_updates();
		}
		self.set_status(status);
	}

	pub(crate) fn tex_ref(&self) -> TextureRef {
		TextureRef::Texture(self.unique_id)
	}

	pub(crate) fn pixels(&self) -> &[u8] {
		self
			.pixels
			.as_deref()
			.expect("texture pixels are allocated")
	}

	pub(crate) fn pixels_mut(&mut self) -> &mut [u8] {
		self
			.pixels
			.as_deref_mut()
			.expect("texture pixels are allocated")
	}

	/// Copy an RGBA8 sub-rectangle into the CPU pixel buffer and queue a dirty
	/// upload rect for the backend (`ImTextureData::WantUpdates`).
	pub(crate) fn blit_rgba8(&mut self, x: u32, y: u32, w: u32, h: u32, rgba: &[u8]) {
		if w == 0 || h == 0 {
			return;
		}
		debug_assert_eq!(self.format, TextureFormat::Rgba32);
		debug_assert!(x + w <= self.width && y + h <= self.height);
		debug_assert_eq!(rgba.len(), (w * h * 4) as usize);
		let stride = self.width as usize * 4;
		let row_bytes = w as usize * 4;
		let dst = self.pixels_mut();
		for row in 0..h as usize {
			let dst_off = (y as usize + row) * stride + x as usize * 4;
			let src_off = row * row_bytes;
			dst[dst_off..dst_off + row_bytes].copy_from_slice(&rgba[src_off..src_off + row_bytes]);
		}
		self.queue_upload(x, y, w, h);
	}

	/// Copy an 8-bit coverage bitmap as white-with-alpha RGBA8 pixels and queue
	/// a dirty upload rect for the backend.
	pub(crate) fn blit_alpha8_as_rgba8(&mut self, x: u32, y: u32, w: u32, h: u32, alpha: &[u8]) {
		if w == 0 || h == 0 {
			return;
		}
		debug_assert_eq!(self.format, TextureFormat::Rgba32);
		debug_assert!(x + w <= self.width && y + h <= self.height);
		debug_assert_eq!(alpha.len(), (w * h) as usize);
		let stride = self.width as usize * 4;
		let dst = self.pixels_mut();
		for row in 0..h as usize {
			let dst_row = (y as usize + row) * stride + x as usize * 4;
			let src_row = row * w as usize;
			for col in 0..w as usize {
				let o = dst_row + col * 4;
				dst[o] = 255;
				dst[o + 1] = 255;
				dst[o + 2] = 255;
				dst[o + 3] = alpha[src_row + col];
			}
		}
		self.queue_upload(x, y, w, h);
	}

	/// Queue a destroy for the next frame; the texture may still be drawn
	/// during the current one, like donor `WantDestroyNextFrame`.
	pub(crate) fn request_destroy(&mut self) {
		self.want_destroy_next_frame = true;
	}

	/// Backend consumed the queued upload rectangles (`Updates.Size = 0`
	/// after honoring `WantUpdates`).
	pub(crate) fn clear_updates(&mut self) {
		self.updates.clear();
	}

	/// Donor `ImTextureDataUpdateNewFrame`: returns true when the scheduled
	/// destroy completed and the texture leaves the registry.
	pub(crate) fn update_new_frame(&mut self) -> bool {
		if self.status == TextureStatus::Ok {
			self.updates.clear();
			self.update_rect = EMPTY_UPDATE;
		}
		if self.want_destroy_next_frame
			&& !matches!(
				self.status,
				TextureStatus::Destroyed | TextureStatus::WantDestroy
			) {
			self.status = TextureStatus::WantDestroy;
		}
		// A texture that never reached the backend needs no destroy request.
		if self.status == TextureStatus::WantDestroy && self.tex_id == TEXTURE_INVALID {
			self.status = TextureStatus::Destroyed;
		}
		let mut remove = false;
		if self.status == TextureStatus::Destroyed {
			if self.want_destroy_next_frame {
				remove = true;
			} else {
				// The backend dropped it unscheduled: recreate.
				self.status = TextureStatus::WantCreate;
			}
		}
		if self.status == TextureStatus::WantDestroy {
			self.unused_frames += 1;
		}
		remove
	}
}
