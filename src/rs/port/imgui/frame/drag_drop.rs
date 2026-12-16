//! Generic Drag-and-Drop API from Dear ImGui v1.93.1-docking (144727f).
//!
//! imgui.cpp: `BeginDragDropSource`, `SetDragDropPayload`, `EndDragDropSource`,
//! `BeginDragDropTarget`, `BeginDragDropTargetCustom`, `AcceptDragDropPayload`,
//! `EndDragDropTarget`, `GetDragDropPayload`, `ClearDragDrop`,
//! `RenderDragDropTargetRectForItem`.

use super::{Font, Frame, MouseButton, Rect, RoundCorners, mul_alpha};

/// Bitflags mirroring `ImGuiDragDropFlags_` in Dear ImGui v1.93.1-docking.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DragDropFlags(pub(crate) u32);

#[allow(dead_code)]
impl DragDropFlags {
	pub const NONE: Self = Self(0);
	// BeginDragDropSource() flags
	pub const SOURCE_NO_PREVIEW_TOOLTIP: Self = Self(1 << 0);
	pub const SOURCE_NO_DISABLE_HOVER: Self = Self(1 << 1);
	pub(crate) const SOURCE_NO_HOLD_TO_OPEN_OTHERS: Self = Self(1 << 2);
	pub(crate) const SOURCE_ALLOW_NULL_ID: Self = Self(1 << 3);
	pub const SOURCE_EXTERN: Self = Self(1 << 4);
	pub const PAYLOAD_AUTO_EXPIRE: Self = Self(1 << 5);
	pub(crate) const PAYLOAD_NO_CROSS_CONTEXT: Self = Self(1 << 6);
	pub(crate) const PAYLOAD_NO_CROSS_PROCESS: Self = Self(1 << 7);
	// AcceptDragDropPayload() flags
	pub const ACCEPT_BEFORE_DELIVERY: Self = Self(1 << 10);
	pub const ACCEPT_NO_DRAW_DEFAULT_RECT: Self = Self(1 << 11);
	pub(crate) const ACCEPT_NO_PREVIEW_TOOLTIP: Self = Self(1 << 12);
	pub(crate) const ACCEPT_DRAW_AS_HOVERED: Self = Self(1 << 13);
	pub const ACCEPT_PEEK_ONLY: Self =
		Self(Self::ACCEPT_BEFORE_DELIVERY.0 | Self::ACCEPT_NO_DRAW_DEFAULT_RECT.0);

	pub(crate) const fn contains(self, other: Self) -> bool {
		(self.0 & other.0) == other.0
	}

	pub const fn or(self, other: Self) -> Self {
		Self(self.0 | other.0)
	}
}

/// Drag-and-drop payload mirroring `ImGuiPayload`.
#[allow(dead_code)]
#[derive(Clone, Debug, Default)]
pub struct DragDropPayload {
	pub(crate) source_id: u32,
	pub(crate) source_parent_id: u32,
	pub(crate) data_type: String,
	pub(crate) data: Vec<u8>,
	pub(crate) data_frame_count: Option<u64>,
	pub(crate) preview: bool,
	pub(crate) delivery: bool,
}

#[allow(dead_code)]
impl DragDropPayload {
	pub fn is_data_type(&self, data_type: &str) -> bool {
		self.data_type == data_type
	}

	pub fn is_preview(&self) -> bool {
		self.preview
	}

	pub fn is_delivery(&self) -> bool {
		self.delivery
	}

	pub fn bytes(&self) -> &[u8] {
		&self.data
	}

	pub fn as_usize(&self) -> Option<usize> {
		let arr: [u8; 8] = self.data.as_slice().try_into().ok()?;
		Some(u64::from_le_bytes(arr) as usize)
	}
}

pub(super) struct DragDropState {
	pub(super) active: bool,
	pub(super) within_source: bool,
	pub(super) within_target: bool,
	pub(super) source_flags: DragDropFlags,
	pub(super) source_frame_count: u64,
	pub(super) mouse_button: i8,
	pub(super) payload: DragDropPayload,
	pub(super) target_rect: Rect,
	pub(super) target_clip_rect: Rect,
	pub(super) target_id: u32,
	pub(super) accept_id_curr: u32,
	pub(super) accept_id_curr_rect_surface: f32,
	pub(super) accept_id_prev: u32,
	pub(super) accept_flags_curr: DragDropFlags,
	pub(super) accept_flags_prev: DragDropFlags,
	pub(super) accept_frame_count: u64,
}

impl Default for DragDropState {
	fn default() -> Self {
		Self {
			active: false,
			within_source: false,
			within_target: false,
			source_flags: DragDropFlags::NONE,
			source_frame_count: 0,
			mouse_button: -1,
			payload: DragDropPayload::default(),
			target_rect: super::EMPTY_CLIP,
			target_clip_rect: super::EMPTY_CLIP,
			target_id: 0,
			accept_id_curr: 0,
			accept_id_curr_rect_surface: f32::MAX,
			accept_id_prev: 0,
			accept_flags_curr: DragDropFlags::NONE,
			accept_flags_prev: DragDropFlags::NONE,
			accept_frame_count: 0,
		}
	}
}

impl DragDropState {
	pub(super) fn clear(&mut self) {
		*self = Self::default();
	}

	/// Donor `NewFrame` drag-drop maintenance: rotate previous-frame acceptance
	/// and expire finished or abandoned drags.
	pub(super) fn begin_frame(
		&mut self,
		frame_count: u64,
		mouse_down: &[bool; 3],
		mouse_released: &[bool; 3],
	) {
		self.accept_id_prev = self.accept_id_curr;
		self.accept_flags_prev = self.accept_flags_curr;
		self.accept_id_curr = 0;
		self.accept_id_curr_rect_surface = f32::MAX;
		self.accept_flags_curr = DragDropFlags::NONE;
		self.within_source = false;
		self.within_target = false;
		self.payload.preview = false;
		self.payload.delivery = false;

		if !self.active {
			return;
		}
		if self
			.source_flags
			.contains(DragDropFlags::PAYLOAD_AUTO_EXPIRE)
			&& self.source_frame_count + 1 < frame_count
		{
			self.clear();
			return;
		}
		if self.mouse_button >= 0 {
			let btn = self.mouse_button as usize;
			// Keep drag alive through the exact release frame so targets can deliver,
			// then clear on the following frame.
			if !mouse_down[btn] && !mouse_released[btn] {
				self.clear();
			}
		} else if self.source_flags.contains(DragDropFlags::SOURCE_EXTERN)
			&& self.source_frame_count + 1 < frame_count
		{
			self.clear();
		}
	}
}

fn mouse_button_from_i8(button: i8) -> Option<MouseButton> {
	match button {
		0 => Some(MouseButton::Left),
		1 => Some(MouseButton::Right),
		2 => Some(MouseButton::Middle),
		_ => None,
	}
}

impl Frame<'_> {
	/// Begin a drag-and-drop source attached to the previously submitted item
	/// (or an external source when `DragDropFlags::SOURCE_EXTERN` is set).
	/// Inside `submit`, call [`Self::set_drag_drop_payload`] and optionally draw
	/// a preview tooltip.
	/// Donor: `imgui.cpp::BeginDragDropSource` / `EndDragDropSource`.
	#[allow(dead_code)]
	pub fn with_drag_drop_source(
		&mut self,
		flags: DragDropFlags,
		font: &Font,
		submit: impl FnOnce(&mut Self),
	) -> bool {
		let mut mouse_btn = MouseButton::Left;
		let source_id: u32;
		let source_parent_id: u32;
		let source_drag_active: bool;

		if !flags.contains(DragDropFlags::SOURCE_EXTERN) {
			source_id = self.last_status.id;
			if source_id == 0 {
				return false;
			}
			if self.context.active != Some(source_id) {
				return false;
			}
			if let Some(btn) = mouse_button_from_i8(self.context.active_mouse_button) {
				mouse_btn = btn;
			}
			if !self.is_mouse_down(mouse_btn) {
				return false;
			}
			source_parent_id = self.id_seed;
			source_drag_active = self.is_mouse_dragging(mouse_btn, -1.0);
		} else {
			source_id = super::hash_label(b"#SourceExtern", 0);
			source_parent_id = 0;
			source_drag_active = true;
			self.context.active = Some(source_id);
			self.context.active_seen = true;
		}

		if self.context.drag_drop.within_target || !source_drag_active {
			return false;
		}

		let btn_idx =
			if flags.contains(DragDropFlags::SOURCE_EXTERN) && !self.is_mouse_down(MouseButton::Left) {
				-1
			} else {
				mouse_btn as i8
			};

		if !self.context.drag_drop.active {
			self.context.drag_drop.clear();
			self.context.drag_drop.active = true;
			self.context.drag_drop.source_flags = flags;
			self.context.drag_drop.mouse_button = btn_idx;
			self.context.drag_drop.payload.source_id = source_id;
			self.context.drag_drop.payload.source_parent_id = source_parent_id;
		}
		self.context.drag_drop.source_frame_count = self.context.frame_count;
		self.context.drag_drop.within_source = true;

		if !flags.contains(DragDropFlags::SOURCE_NO_DISABLE_HOVER)
			&& !flags.contains(DragDropFlags::SOURCE_EXTERN)
		{
			self.last_status.hovered = false;
			self.last_status.hovered_rect = false;
		}

		let suppress_tooltip = flags.contains(DragDropFlags::SOURCE_NO_PREVIEW_TOOLTIP)
			|| (self.context.drag_drop.accept_id_prev != 0
				&& self
					.context
					.drag_drop
					.accept_flags_prev
					.contains(DragDropFlags::ACCEPT_NO_PREVIEW_TOOLTIP));

		if suppress_tooltip {
			submit(self);
		} else {
			self.with_tooltip(font, |frame| {
				submit(frame);
			});
		}

		// EndDragDropSource: discard drag if SetDragDropPayload was never called.
		if self.context.drag_drop.payload.data_frame_count.is_none() {
			self.context.drag_drop.clear();
		}
		self.context.drag_drop.within_source = false;
		true
	}

	/// Attach typed payload bytes to the active drag source. Returns whether a
	/// target accepted the payload on the current or previous frame.
	/// Donor: `imgui.cpp::SetDragDropPayload`.
	#[allow(dead_code)]
	pub fn set_drag_drop_payload(&mut self, data_type: &str, data: &[u8]) -> bool {
		if !self.context.drag_drop.within_source {
			return false;
		}
		let frame_count = self.context.frame_count;
		let dd = &mut self.context.drag_drop;
		dd.payload.data_type.clear();
		dd.payload.data_type.push_str(data_type);
		dd.payload.data.clear();
		dd.payload.data.extend_from_slice(data);
		dd.payload.data_frame_count = Some(frame_count);
		dd.accept_frame_count == frame_count || dd.accept_frame_count + 1 == frame_count
	}

	/// Begin a drag-and-drop target over the previously submitted item.
	/// Donor: `imgui.cpp::BeginDragDropTarget` / `EndDragDropTarget`.
	#[allow(dead_code)]
	pub fn with_drag_drop_target<T>(&mut self, submit: impl FnOnce(&mut Self) -> T) -> Option<T> {
		if !self.context.drag_drop.active
			|| self.context.drag_drop.within_source
			|| self.context.drag_drop.within_target
		{
			return None;
		}
		if !self.last_status.hovered_rect {
			return None;
		}
		let id = self.last_status.id;
		if id == 0 || id == self.context.drag_drop.payload.source_id {
			return None;
		}
		let rect = self.last_status.rect;
		let clip = self.last_status.clip_rect;
		self.run_drag_drop_target(rect, clip, id, submit)
	}

	/// Begin a drag-and-drop target over an explicit rectangle and ID.
	/// Donor: `imgui.cpp::BeginDragDropTargetCustom` / `EndDragDropTarget`.
	#[allow(dead_code)]
	pub fn with_drag_drop_target_custom<T>(
		&mut self,
		rect: Rect,
		id: u32,
		submit: impl FnOnce(&mut Self) -> T,
	) -> Option<T> {
		if !self.context.drag_drop.active
			|| self.context.drag_drop.within_source
			|| self.context.drag_drop.within_target
		{
			return None;
		}
		if id == 0 || id == self.context.drag_drop.payload.source_id {
			return None;
		}
		let pos = self.context.position;
		if !self.clip.contains(pos) || !rect.contains(pos) {
			return None;
		}
		self.run_drag_drop_target(rect, self.clip, id, submit)
	}

	fn run_drag_drop_target<T>(
		&mut self,
		rect: Rect,
		clip: Rect,
		id: u32,
		submit: impl FnOnce(&mut Self) -> T,
	) -> Option<T> {
		self.context.drag_drop.target_rect = rect;
		self.context.drag_drop.target_clip_rect = clip;
		self.context.drag_drop.target_id = id;
		self.context.drag_drop.within_target = true;

		let out = submit(self);

		// EndDragDropTarget: clear drag state immediately after delivery.
		self.context.drag_drop.within_target = false;
		if self.context.drag_drop.payload.delivery {
			self.context.drag_drop.clear();
		}
		Some(out)
	}

	/// Accept the active drag-and-drop payload if it matches `data_type` (or any
	/// type when `None`). Returns `Some(payload)` on delivery, or also during
	/// preview when `DragDropFlags::ACCEPT_BEFORE_DELIVERY` is set.
	/// Donor: `imgui.cpp::AcceptDragDropPayload`.
	#[allow(dead_code)]
	pub fn accept_drag_drop_payload(
		&mut self,
		data_type: Option<&str>,
		mut flags: DragDropFlags,
		font: &Font,
	) -> Option<DragDropPayload> {
		if !self.context.drag_drop.active || !self.context.drag_drop.within_target {
			return None;
		}
		self.context.drag_drop.payload.data_frame_count?;
		if let Some(expected) = data_type
			&& !self.context.drag_drop.payload.is_data_type(expected)
		{
			return None;
		}

		// Accept smallest drag target bounding box so nested targets work
		// regardless of submission order (donor imgui.cpp:16205-16211).
		let r = self.context.drag_drop.target_rect;
		let r_surface = r.width().max(0.0) * r.height().max(0.0);
		if r_surface > self.context.drag_drop.accept_id_curr_rect_surface {
			return None;
		}

		let target_id = self.context.drag_drop.target_id;
		let was_accepted_previously = self.context.drag_drop.accept_id_prev == target_id;
		self.context.drag_drop.accept_flags_curr = flags;
		self.context.drag_drop.accept_id_curr = target_id;
		self.context.drag_drop.accept_id_curr_rect_surface = r_surface;
		self.context.drag_drop.accept_frame_count = self.context.frame_count;

		let preview = was_accepted_previously;
		self.context.drag_drop.payload.preview = preview;

		if self
			.context
			.drag_drop
			.source_flags
			.contains(DragDropFlags::ACCEPT_NO_DRAW_DEFAULT_RECT)
		{
			flags = flags.or(DragDropFlags::ACCEPT_NO_DRAW_DEFAULT_RECT);
		}
		if preview && !flags.contains(DragDropFlags::ACCEPT_NO_DRAW_DEFAULT_RECT) {
			let clip = self.context.drag_drop.target_clip_rect;
			let display_r = r.intersection(clip).unwrap_or(r);
			let accent = self.context.style.colors.nav_highlight;
			let saved_clip = self.clip;
			self.clip = clip;
			self.rect_filled_rounded(
				display_r,
				mul_alpha(accent, 0.18),
				self.context.style.frame_rounding,
				RoundCorners::ALL,
				font.white,
			);
			self.rect_stroke(
				display_r,
				accent,
				self.context.style.frame_rounding,
				RoundCorners::ALL,
				2.0,
				font.white,
			);
			self.clip = saved_clip;
		}

		let delivery = if self
			.context
			.drag_drop
			.source_flags
			.contains(DragDropFlags::SOURCE_EXTERN)
			&& self.context.drag_drop.mouse_button == -1
		{
			was_accepted_previously
				&& self.context.drag_drop.source_frame_count < self.context.frame_count
		} else if let Some(btn) = mouse_button_from_i8(self.context.drag_drop.mouse_button) {
			was_accepted_previously && !self.is_mouse_down(btn)
		} else {
			false
		};
		self.context.drag_drop.payload.delivery = delivery;

		if !delivery && !flags.contains(DragDropFlags::ACCEPT_BEFORE_DELIVERY) {
			return None;
		}
		Some(self.context.drag_drop.payload.clone())
	}

	/// Peek the active drag-and-drop payload, if any.
	/// Donor: `imgui.cpp::GetDragDropPayload`.
	#[allow(dead_code)]
	pub(crate) fn drag_drop_payload(&self) -> Option<&DragDropPayload> {
		(self.context.drag_drop.active && self.context.drag_drop.payload.data_frame_count.is_some())
			.then_some(&self.context.drag_drop.payload)
	}

	/// Whether a drag-and-drop operation is currently active.
	#[allow(dead_code)]
	pub fn is_drag_drop_active(&self) -> bool {
		self.context.drag_drop.active
	}
}
