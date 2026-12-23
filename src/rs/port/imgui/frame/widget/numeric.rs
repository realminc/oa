//! Numeric drag, slider, and scalar type-in from Dear ImGui v1.93.1-docking.
//!
//! imgui_widgets.cpp: DragBehaviorT, SliderBehaviorT, DragScalar, SliderScalar,
//! InputScalar, TempInputScalar.
//!
//! Features:
//! - Relative scrubbing with accumulated sub-precision remainder (`accum`).
//! - Shift (10x coarse) and Alt (0.01x fine) speed modifiers.
//! - Logarithmic and AlwaysClamp modes.
//! - Seamless `TempInputScalar` inline type-in on click-without-drag (Drag),
//!   double-click, Ctrl+Click, or keyboard Enter/Space activation.
//! - Escape cancels both drag and type-in, restoring the initial value without
//!   reporting `is_item_deactivated_after_edit()`.

use super::super::{
	ActiveSource, Font, Frame, Key, MouseCursor, Rect, RoundCorners, TextFieldStyle, visible_label,
};

const DRAG_MOUSE_THRESHOLD_FACTOR: f32 = 0.50;
const DRAG_SPEED_DEFAULT_RATIO: f32 = 1.0 / 100.0;
const CTRL_DRAG_SPEED_DEFAULT_RATIO: f32 = 1.0 / 200.0;

/// Bitflags mirroring `ImGuiSliderFlags`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SliderFlags(pub(crate) u32);

#[allow(dead_code)]
impl SliderFlags {
	pub const NONE: Self = Self(0);
	pub const ALWAYS_CLAMP: Self = Self(1 << 4);
	pub(crate) const LOGARITHMIC: Self = Self(1 << 5);
	pub(crate) const NO_ROUND_TO_FORMAT: Self = Self(1 << 6);
	pub const NO_INPUT: Self = Self(1 << 7);
	pub(crate) const NO_SPEED_TWEAKS: Self = Self(1 << 9);
	/// Prefix the readout with an explicit `+` for non-negative values
	/// (camera-style EV compensation convention).
	pub const SHOW_SIGN: Self = Self(1 << 10);

	pub(crate) const fn contains(self, other: Self) -> bool {
		(self.0 & other.0) == other.0
	}

	pub const fn or(self, other: Self) -> Self {
		Self(self.0 | other.0)
	}
}

pub(in super::super) struct DragState {
	pub(in super::super) id: u32,
	pub(in super::super) initial: f32,
	pub(in super::super) accum: f32,
	pub(in super::super) last_mouse_x: f32,
	pub(in super::super) moved_past_threshold: bool,
}

pub(in super::super) struct TempInputState {
	pub(in super::super) id: u32,
	pub(in super::super) buffer: String,
	pub(in super::super) initial: f32,
}

impl Frame<'_> {
	/// Bounded or unbounded relative float drag widget with inline type-in.
	/// Donor: `imgui_widgets.cpp::ImGui::DragScalar` / `DragBehaviorT`.
	#[allow(clippy::too_many_arguments)]
	#[allow(dead_code)]
	pub(crate) fn drag_f32(
		&mut self,
		label: &str,
		value: &mut f32,
		speed: f32,
		min: f32,
		max: f32,
		decimals: usize,
		flags: SliderFlags,
		font: &Font,
		size: f32,
	) -> bool {
		let id = self.id(label);
		let style = self.context.style.clone();
		let w = self.calc_item_width();
		let h = size + style.frame_padding[1] * 2.0;
		let frame_bb = self.item_rect([w, h]);
		let text = visible_label(label);
		let mut total_bb = frame_bb;
		if !text.is_empty() {
			let label_w = font.line_width(text, size);
			total_bb.max[0] += style.item_inner_spacing[0] + label_w;
		}
		let changed = self.drag_f32_in_rect(
			id, frame_bb, value, speed, min, max, decimals, flags, font, size,
		);
		if !text.is_empty() {
			let label_bb = Rect::new(
				[
					frame_bb.max[0] + style.item_inner_spacing[0],
					frame_bb.min[1],
				],
				[total_bb.max[0], frame_bb.max[1]],
			);
			self.label(text, font, size, label_bb, [0.0, 0.5], style.colors.text);
		}
		changed
	}

	/// Multi-component float drag row (e.g. X / Y / Z transform row) using
	/// `push_multi_items_widths`.
	#[allow(clippy::too_many_arguments)]
	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn drag_f32_n(
		&mut self,
		label: &str,
		values: &mut [f32],
		speed: f32,
		min: f32,
		max: f32,
		decimals: usize,
		flags: SliderFlags,
		font: &Font,
		size: f32,
	) -> bool {
		if values.is_empty() {
			return false;
		}
		let full_w = self.calc_item_width();
		let inner_x = self.context.style.item_inner_spacing[0];
		let mut any_changed = false;
		self.with_id(label, |frame| {
			frame.push_multi_items_widths(values.len(), full_w);
			for (idx, val) in values.iter_mut().enumerate() {
				if idx > 0 {
					frame.same_line(0.0, inner_x);
				}
				let comp = format!("##c{idx}");
				if frame.drag_f32(&comp, val, speed, min, max, decimals, flags, font, size) {
					any_changed = true;
				}
				frame.pop_item_width();
			}
		});
		any_changed
	}

	#[allow(clippy::too_many_arguments)]
	#[doc(hidden)]
	pub fn drag_f32_in_rect(
		&mut self,
		id: u32,
		rect: Rect,
		value: &mut f32,
		mut speed: f32,
		min: f32,
		max: f32,
		decimals: usize,
		flags: SliderFlags,
		font: &Font,
		size: f32,
	) -> bool {
		// Check if currently in inline TempInputScalar mode.
		if self.context.temp_input.as_ref().is_some_and(|t| t.id == id) {
			return self.run_temp_input_f32(id, rect, value, min, max, flags, font, size, false);
		}

		self.nav_item(id, rect, true);
		let hovered = self.item_hoverable(id, rect, false);
		let no_input = flags.contains(SliderFlags::NO_INPUT);
		let click = hovered && self.context.mouse_clicked[0];
		let ctrl_click = click && self.context.ctrl();
		let double_click =
			hovered && self.context.mouse_clicked[0] && self.context.mouse_click_count[0] == 2;
		let nav_activate = self.context.nav_activate == Some(id);

		if !no_input && (ctrl_click || double_click || nav_activate) {
			self.context.drag_state = None;
			return self.start_temp_input_f32(id, rect, value, min, max, decimals, flags, font, size);
		}

		let mut changed = false;
		let mut cancelled = false;
		if click {
			self
				.context
				.set_active(id, ActiveSource::Mouse, 0, rect.min);
			if let Some(item) = self.context.last_item {
				self.context.set_nav(item);
			}
			self.context.drag_state = Some(DragState {
				id,
				initial: *value,
				accum: 0.0,
				last_mouse_x: self.context.position[0],
				moved_past_threshold: false,
			});
		}

		let mut enter_temp_input = false;
		if self.context.active == Some(id) {
			self.context.active_seen = true;
			if self.context.key_pressed(Key::Escape) {
				if let Some(ds) = self.context.drag_state.take()
					&& ds.id == id
				{
					*value = ds.initial;
				}
				self.context.clear_active_cancelled(id);
				cancelled = true;
			} else if !self.context.mouse_down[0] {
				let moved = self
					.context
					.drag_state
					.take()
					.is_some_and(|ds| ds.id == id && ds.moved_past_threshold);
				if !moved && !no_input && hovered {
					// Click without drag enters inline type-in (Dear ImGui DragScalar convention).
					enter_temp_input = true;
				} else {
					self.context.clear_active(id);
				}
			} else if let Some(mut ds) = self.context.drag_state.take()
				&& ds.id == id
			{
				let is_bounded = min < max;
				if speed == 0.0 && is_bounded && (max - min).is_finite() {
					speed = (max - min) * DRAG_SPEED_DEFAULT_RATIO;
				}
				let thresh = 6.0 * DRAG_MOUSE_THRESHOLD_FACTOR;
				let past = self.context.mouse_drag_max_distance_sqr[0] >= thresh * thresh;
				let mouse_x = self.context.position[0];
				let mut delta = mouse_x - ds.last_mouse_x;
				ds.last_mouse_x = mouse_x;
				if past {
					ds.moved_past_threshold = true;
					if !flags.contains(SliderFlags::NO_SPEED_TWEAKS) {
						if self.context.alt() {
							delta *= 0.01;
						}
						if self.context.shift() {
							delta *= 10.0;
						}
					}
					let adjust = delta * speed;
					let pushing_outward =
						is_bounded && ((*value >= max && adjust > 0.0) || (*value <= min && adjust < 0.0));
					if pushing_outward {
						ds.accum = 0.0;
					} else if adjust != 0.0 {
						ds.accum += adjust;
						let mut next = *value + ds.accum;
						if !flags.contains(SliderFlags::NO_ROUND_TO_FORMAT) {
							next = round_decimals(next, decimals);
						}
						ds.accum -= next - *value;
						if next == 0.0 {
							next = 0.0; // Clear -0.0 sign.
						}
						if is_bounded {
							next = next.clamp(min, max);
						}
						if next != *value {
							*value = next;
							changed = true;
						}
					}
				}
				self.context.drag_state = Some(ds);
			}
		}

		if enter_temp_input {
			self.context.clear_active(id);
			return self.start_temp_input_f32(id, rect, value, min, max, decimals, flags, font, size);
		}

		if changed && !cancelled {
			self.context.mark_active_edited(id);
		}
		self.record_item_status(id, rect, hovered, changed);

		let style = self.context.style.clone();
		let active = self.context.active == Some(id);
		let bg = if active {
			style.colors.frame_bg_active
		} else if hovered {
			style.colors.frame_bg_hovered
		} else {
			style.colors.frame_bg
		};
		self.render_frame(rect, bg, true, style.frame_rounding, font.white);
		let formatted = format_f32(*value, decimals);
		self.label_ellipsis(&formatted, font, size, rect, [0.5, 0.5], style.colors.text);
		changed
	}

	/// Bounded horizontal float slider with grab handle and Ctrl+Click / double-click
	/// inline `TempInputScalar` editing.
	/// Donor: `imgui_widgets.cpp::ImGui::SliderScalar` / `SliderBehaviorT`.
	#[allow(clippy::too_many_arguments)]
	#[allow(dead_code)]
	pub fn slider_f32(
		&mut self,
		label: &str,
		value: &mut f32,
		min: f32,
		max: f32,
		decimals: usize,
		flags: SliderFlags,
		font: &Font,
		size: f32,
	) -> bool {
		let id = self.id(label);
		let style = self.context.style.clone();
		let w = self.calc_item_width();
		let h = size + style.frame_padding[1] * 2.0;
		let frame_bb = self.item_rect([w, h]);
		let text = visible_label(label);
		let changed =
			self.slider_f32_in_rect(id, frame_bb, value, min, max, decimals, flags, font, size);
		if !text.is_empty() {
			let label_w = font.line_width(text, size);
			let label_bb = Rect::new(
				[
					frame_bb.max[0] + style.item_inner_spacing[0],
					frame_bb.min[1],
				],
				[
					frame_bb.max[0] + style.item_inner_spacing[0] + label_w,
					frame_bb.max[1],
				],
			);
			self.label(text, font, size, label_bb, [0.0, 0.5], style.colors.text);
		}
		changed
	}

	#[allow(clippy::too_many_arguments)]
	#[doc(hidden)]
	pub fn slider_f32_in_rect(
		&mut self,
		id: u32,
		rect: Rect,
		value: &mut f32,
		min: f32,
		max: f32,
		decimals: usize,
		flags: SliderFlags,
		font: &Font,
		size: f32,
	) -> bool {
		if self.context.temp_input.as_ref().is_some_and(|t| t.id == id) {
			return self.run_temp_input_f32(id, rect, value, min, max, flags, font, size, false);
		}

		self.nav_item(id, rect, true);
		let hovered = self.item_hoverable(id, rect, false);
		let no_input = flags.contains(SliderFlags::NO_INPUT);
		let click = hovered && self.context.mouse_clicked[0];
		let ctrl_click = click && self.context.ctrl();
		let double_click =
			hovered && self.context.mouse_clicked[0] && self.context.mouse_click_count[0] == 2;
		let nav_activate = self.context.nav_activate == Some(id);

		if !no_input && (ctrl_click || double_click || nav_activate) {
			return self.start_temp_input_f32(id, rect, value, min, max, decimals, flags, font, size);
		}

		let style = self.context.style.clone();
		let grab_pad = 2.0_f32;
		let inner_w = (rect.width() - grab_pad * 2.0).max(1.0);
		let grab_sz = style.grab_min_size.min(inner_w);
		let travel = (inner_w - grab_sz).max(0.0);
		let slider_min_x = rect.min[0] + grab_pad + grab_sz * 0.5;
		let slider_max_x = rect.max[0] - grab_pad - grab_sz * 0.5;

		if click {
			self
				.context
				.set_active(id, ActiveSource::Mouse, 0, rect.min);
			if let Some(item) = self.context.last_item {
				self.context.set_nav(item);
			}
			self.context.drag_state = Some(DragState {
				id,
				initial: *value,
				accum: 0.0,
				last_mouse_x: self.context.position[0],
				moved_past_threshold: true,
			});
		}

		let mut changed = false;
		let mut cancelled = false;
		if self.context.active == Some(id) {
			self.context.active_seen = true;
			if self.context.key_pressed(Key::Escape) {
				if let Some(ds) = self.context.drag_state.take()
					&& ds.id == id
				{
					*value = ds.initial;
				}
				self.context.clear_active_cancelled(id);
				cancelled = true;
			} else if !self.context.mouse_down[0] {
				self.context.drag_state = None;
				self.context.clear_active(id);
			} else if (max - min).abs() > 0.0 && travel > 0.0 {
				let t = ((self.context.position[0] - slider_min_x) / (slider_max_x - slider_min_x))
					.clamp(0.0, 1.0);
				let mut next = if flags.contains(SliderFlags::LOGARITHMIC) && min > 0.0 && max > min {
					min * (max / min).powf(t)
				} else {
					min + (max - min) * t
				};
				if !flags.contains(SliderFlags::NO_ROUND_TO_FORMAT) {
					next = round_decimals(next, decimals);
				}
				next = next.clamp(min.min(max), min.max(max));
				if next == 0.0 {
					next = 0.0;
				}
				if next != *value {
					*value = next;
					changed = true;
				}
			}
		}

		if changed && !cancelled {
			self.context.mark_active_edited(id);
		}
		self.record_item_status(id, rect, hovered, changed);

		let active = self.context.active == Some(id);
		let bg = if active {
			style.colors.frame_bg_active
		} else if hovered {
			style.colors.frame_bg_hovered
		} else {
			style.colors.frame_bg
		};
		self.render_frame(rect, bg, true, style.frame_rounding, font.white);

		let ratio = if (max - min).abs() > 0.0 {
			if flags.contains(SliderFlags::LOGARITHMIC) && min > 0.0 && max > min {
				((*value).clamp(min, max) / min).ln() / (max / min).ln()
			} else {
				((*value - min) / (max - min)).clamp(0.0, 1.0)
			}
		} else {
			0.0
		};
		let grab_x = rect.min[0] + grab_pad + travel * ratio;
		let grab_bb = Rect::new(
			[grab_x, rect.min[1] + grab_pad],
			[grab_x + grab_sz, rect.max[1] - grab_pad],
		);
		let grab_col = if active {
			style.colors.slider_grab_active
		} else {
			style.colors.slider_grab
		};
		self.rect_filled_rounded(
			grab_bb,
			grab_col,
			style.grab_rounding,
			RoundCorners::ALL,
			font.white,
		);

		let formatted = format_f32(*value, decimals);
		self.label_ellipsis(&formatted, font, size, rect, [0.5, 0.5], style.colors.text);
		changed
	}

	/// Direct text-entry float input with optional `[-]` / `[+]` step buttons.
	/// Donor: `imgui_widgets.cpp::ImGui::InputScalar`.
	#[allow(clippy::too_many_arguments)]
	#[allow(dead_code)]
	pub(crate) fn input_f32(
		&mut self,
		label: &str,
		value: &mut f32,
		step: f32,
		min: f32,
		max: f32,
		decimals: usize,
		font: &Font,
		size: f32,
	) -> bool {
		let id = self.id(label);
		let style = self.context.style.clone();
		let h = size + style.frame_padding[1] * 2.0;
		let total_w = self.calc_item_width();
		let has_step = step > 0.0;
		let btn_w = h;
		let gap = style.item_inner_spacing[0];
		let field_w = if has_step {
			(total_w - (btn_w + gap) * 2.0).max(24.0)
		} else {
			total_w
		};
		let field_bb = self.item_rect([field_w, h]);
		let mut changed = if self.context.temp_input.as_ref().is_some_and(|t| t.id == id) {
			self.run_temp_input_f32(
				id,
				field_bb,
				value,
				min,
				max,
				SliderFlags::ALWAYS_CLAMP,
				font,
				size,
				false,
			)
		} else {
			self.nav_item(id, field_bb, true);
			let hovered = self.item_hoverable(id, field_bb, false);
			let click = hovered && self.context.mouse_clicked[0];
			let nav = self.context.nav_activate == Some(id);
			if click || nav {
				self.start_temp_input_f32(
					id,
					field_bb,
					value,
					min,
					max,
					decimals,
					SliderFlags::ALWAYS_CLAMP,
					font,
					size,
				)
			} else {
				self.record_item_status(id, field_bb, hovered, false);
				let bg = if hovered {
					style.colors.frame_bg_hovered
				} else {
					style.colors.frame_bg
				};
				self.render_frame(field_bb, bg, true, style.frame_rounding, font.white);
				let formatted = format_f32(*value, decimals);
				let inner = Rect::new(
					[field_bb.min[0] + style.frame_padding[0], field_bb.min[1]],
					[field_bb.max[0] - style.frame_padding[0], field_bb.max[1]],
				);
				self.label_ellipsis(&formatted, font, size, inner, [0.0, 0.5], style.colors.text);
				false
			}
		};

		if has_step {
			self.same_line(0.0, gap);
			if self.repeat_button(&format!("-##{label}_minus"), [btn_w, h], font, size) {
				let mut next = *value - step;
				if min < max {
					next = next.clamp(min, max);
				}
				if next != *value {
					*value = next;
					changed = true;
				}
			}
			self.same_line(0.0, gap);
			if self.repeat_button(&format!("+##{label}_plus"), [btn_w, h], font, size) {
				let mut next = *value + step;
				if min < max {
					next = next.clamp(min, max);
				}
				if next != *value {
					*value = next;
					changed = true;
				}
			}
		}
		changed
	}

	/// Multi-component Maya-style numeric input row (e.g. X / Y / Z transform
	/// fields): plain LMB click enters text input; Ctrl + LMB horizontal drag
	/// scrubs the clicked component like a virtual slider.
	#[allow(clippy::too_many_arguments)]
	#[doc(hidden)]
	pub fn input_f32_ctrl_drag_n(
		&mut self,
		label: &str,
		values: &mut [f32],
		speed: f32,
		min: f32,
		max: f32,
		decimals: usize,
		flags: SliderFlags,
		font: &Font,
		size: f32,
	) -> bool {
		if values.is_empty() {
			return false;
		}
		let full_w = self.calc_item_width();
		let inner_x = self.context.style.item_inner_spacing[0];
		let h = size + self.context.style.frame_padding[1] * 2.0;
		let mut any_changed = false;
		self.with_id(label, |frame| {
			frame.push_multi_items_widths(values.len(), full_w);
			for (idx, val) in values.iter_mut().enumerate() {
				if idx > 0 {
					frame.same_line(0.0, inner_x);
				}
				let comp_id = frame.id(&format!("##c{idx}"));
				let w = frame.calc_item_width();
				let rect = frame.item_rect([w, h]);
				if frame.input_f32_ctrl_drag_in_rect(
					comp_id, rect, val, speed, min, max, decimals, flags, font, size,
				) {
					any_changed = true;
				}
				frame.pop_item_width();
			}
		});
		any_changed
	}

	/// Maya-style numeric input field:
	/// - Plain LMB click or keyboard activation opens inline text entry.
	/// - Ctrl + LMB click-and-drag scrubs horizontally like a virtual slider
	///   (Shift = 10x coarse, Alt = 0.01x fine, Escape restores initial value).
	#[allow(clippy::too_many_arguments)]
	#[doc(hidden)]
	pub fn input_f32_ctrl_drag_in_rect(
		&mut self,
		id: u32,
		rect: Rect,
		value: &mut f32,
		speed: f32,
		min: f32,
		max: f32,
		decimals: usize,
		flags: SliderFlags,
		font: &Font,
		size: f32,
	) -> bool {
		self.input_f32_ctrl_drag_in_box(
			id, rect, rect, value, speed, min, max, decimals, flags, font, size,
		)
	}

	/// Variant of [`Self::input_f32_ctrl_drag_in_rect`] where `ctrl_drag_rect`
	/// defines an expanded Ctrl+LMB virtual-slider hit region (e.g. a combined
	/// label + numeric field pill such as the viewport Exposure box) while plain
	/// LMB clicks only focus text entry inside `rect`.
	#[allow(clippy::too_many_arguments)]
	#[doc(hidden)]
	pub fn input_f32_ctrl_drag_in_box(
		&mut self,
		id: u32,
		rect: Rect,
		ctrl_drag_rect: Rect,
		value: &mut f32,
		mut speed: f32,
		min: f32,
		max: f32,
		decimals: usize,
		flags: SliderFlags,
		font: &Font,
		size: f32,
	) -> bool {
		if self.context.temp_input.as_ref().is_some_and(|t| t.id == id) {
			return self.run_temp_input_f32(id, rect, value, min, max, flags, font, size, false);
		}

		self.nav_item(id, rect, true);
		let hovered = self.item_hoverable(id, rect, false);
		let no_input = flags.contains(SliderFlags::NO_INPUT);
		let ctrl = self.context.ctrl();
		let ctrl_hovered = ctrl
			&& (hovered || (ctrl_drag_rect != rect && self.item_hoverable(id, ctrl_drag_rect, false)));
		let click = hovered && self.context.mouse_clicked[0];
		let ctrl_click = ctrl_hovered && self.context.mouse_clicked[0];
		let nav_activate = self.context.nav_activate == Some(id);

		if !no_input && !ctrl_click && (click || nav_activate) {
			self.context.drag_state = None;
			return self.start_temp_input_f32(id, rect, value, min, max, decimals, flags, font, size);
		}

		let mut changed = false;
		let mut cancelled = false;
		if ctrl_click {
			self
				.context
				.set_active(id, ActiveSource::Mouse, 0, rect.min);
			if let Some(item) = self.context.last_item {
				self.context.set_nav(item);
			}
			self.context.drag_state = Some(DragState {
				id,
				initial: *value,
				accum: 0.0,
				last_mouse_x: self.context.position[0],
				moved_past_threshold: true,
			});
		}

		if self.context.active == Some(id) {
			self.context.active_seen = true;
			if self.context.key_pressed(Key::Escape) {
				if let Some(ds) = self.context.drag_state.take()
					&& ds.id == id
				{
					*value = ds.initial;
				}
				self.context.clear_active_cancelled(id);
				cancelled = true;
			} else if !self.context.mouse_down[0] {
				if self
					.context
					.drag_state
					.as_ref()
					.is_some_and(|ds| ds.id == id)
				{
					self.context.drag_state = None;
				}
				self.context.clear_active(id);
			} else if let Some(mut ds) = self.context.drag_state.take()
				&& ds.id == id
			{
				let is_bounded = min < max;
				if speed == 0.0 && is_bounded && (max - min).is_finite() {
					speed = (max - min) * CTRL_DRAG_SPEED_DEFAULT_RATIO;
				}
				let mouse_x = self.context.position[0];
				let mut delta = mouse_x - ds.last_mouse_x;
				ds.last_mouse_x = mouse_x;
				if !flags.contains(SliderFlags::NO_SPEED_TWEAKS) {
					if self.context.alt() {
						delta *= 0.01;
					}
					if self.context.shift() {
						delta *= 10.0;
					}
				}
				let adjust = delta * speed;
				let pushing_outward =
					is_bounded && ((*value >= max && adjust > 0.0) || (*value <= min && adjust < 0.0));
				if pushing_outward {
					ds.accum = 0.0;
				} else if adjust != 0.0 {
					ds.accum += adjust;
					let mut next = *value + ds.accum;
					if !flags.contains(SliderFlags::NO_ROUND_TO_FORMAT) {
						next = round_decimals(next, decimals);
					}
					ds.accum -= next - *value;
					if next == 0.0 {
						next = 0.0; // Clear -0.0 sign.
					}
					if is_bounded {
						next = next.clamp(min, max);
					}
					if next != *value {
						*value = next;
						changed = true;
					}
				}
				self.context.drag_state = Some(ds);
			}
		}

		if changed && !cancelled {
			self.context.mark_active_edited(id);
		}
		self.record_item_status(id, rect, hovered, changed);

		let style = self.context.style.clone();
		let active = self.context.active == Some(id);
		if ctrl_hovered || active {
			self.set_mouse_cursor(MouseCursor::ResizeEW);
		}
		let bg = if active {
			style.colors.frame_bg_active
		} else if hovered {
			style.colors.frame_bg_hovered
		} else {
			style.colors.frame_bg
		};
		self.render_frame(rect, bg, true, style.frame_rounding, font.white);
		if active && min < max && (max - min).is_finite() {
			let t = ((*value - min) / (max - min)).clamp(0.0, 1.0);
			let bar_h = 2.0_f32.min(rect.height());
			let bar_w = (rect.width() * t).max(0.0);
			if bar_w > 0.0 {
				let bar = Rect::new(
					[rect.min[0], rect.max[1] - bar_h],
					[rect.min[0] + bar_w, rect.max[1]],
				);
				self.rect_filled_rounded(
					bar,
					style.colors.slider_grab_active,
					style.frame_rounding,
					RoundCorners::BOTTOM,
					font.white,
				);
			}
		}
		let formatted = format_f32(*value, decimals);
		let formatted = if flags.contains(SliderFlags::SHOW_SIGN) && !formatted.starts_with('-') {
			format!("+{formatted}")
		} else {
			formatted
		};
		let inner = Rect::new(
			[rect.min[0] + style.frame_padding[0], rect.min[1]],
			[rect.max[0] - style.frame_padding[0], rect.max[1]],
		);
		self.label_ellipsis(&formatted, font, size, inner, [0.0, 0.5], style.colors.text);
		changed
	}

	#[allow(clippy::too_many_arguments)]
	fn start_temp_input_f32(
		&mut self,
		id: u32,
		rect: Rect,
		value: &mut f32,
		min: f32,
		max: f32,
		decimals: usize,
		flags: SliderFlags,
		font: &Font,
		size: f32,
	) -> bool {
		self.context.temp_input = Some(TempInputState {
			id,
			buffer: format_f32(*value, decimals),
			initial: *value,
		});
		self.run_temp_input_f32(id, rect, value, min, max, flags, font, size, true)
	}

	#[allow(clippy::too_many_arguments)]
	fn run_temp_input_f32(
		&mut self,
		id: u32,
		rect: Rect,
		value: &mut f32,
		min: f32,
		max: f32,
		flags: SliderFlags,
		font: &Font,
		size: f32,
		force_activate: bool,
	) -> bool {
		let Some(mut temp) = self.context.temp_input.take() else {
			return false;
		};
		let style = self.context.style.clone();
		let field_style = TextFieldStyle {
			size,
			padding: [
				style.frame_padding[0],
				((rect.height() - size) * 0.5).max(0.0),
			],
			background: style.colors.frame_bg_active,
			text: style.colors.text,
			hint: style.colors.text_disabled,
			selection: style.colors.text_selected_bg,
			auto_select_all: true,
		};
		let was_editing = self.context.text_edit.as_ref().is_some_and(|e| e.id == id);
		self.input_text_in_rect(
			id,
			rect,
			"",
			&mut temp.buffer,
			font,
			&field_style,
			force_activate,
		);
		let still_editing = self.context.text_edit.as_ref().is_some_and(|e| e.id == id);

		let mut changed = false;
		if still_editing {
			// Keep temp input alive; don't overwrite live float until commit
			// (or if parsed cleanly, wait for Enter/blur like InputScalar).
			self.context.temp_input = Some(temp);
		} else {
			let cancelled = self.context.deactivated_id == Some(id)
				&& self.context.deactivated_after_edit_id != Some(id)
				&& self.context.key_pressed(Key::Escape);
			let _ = was_editing;
			if !cancelled
				&& let Ok(mut parsed) = temp.buffer.trim().parse::<f32>()
				&& parsed.is_finite()
			{
				if flags.contains(SliderFlags::ALWAYS_CLAMP) && min < max {
					parsed = parsed.clamp(min, max);
				}
				if parsed == 0.0 {
					parsed = 0.0;
				}
				if parsed != *value {
					*value = parsed;
					changed = true;
					self.context.deactivated_id = Some(id);
					self.context.deactivated_after_edit_id = Some(id);
					self.last_status.edited = true;
					self.last_status.deactivated = true;
					self.last_status.deactivated_after_edit = true;
				}
			} else if cancelled {
				*value = temp.initial;
			}
		}
		changed
	}
}

fn round_decimals(value: f32, decimals: usize) -> f32 {
	let factor = 10_f32.powi(decimals.min(6) as i32);
	(value * factor).round() / factor
}

pub(in super::super) fn format_f32(value: f32, decimals: usize) -> String {
	let v = if value == 0.0 { 0.0 } else { value };
	format!("{v:.prec$}", prec = decimals.min(6))
}
