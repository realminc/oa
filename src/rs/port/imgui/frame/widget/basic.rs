//! Core interactive widgets from Dear ImGui v1.93.1-docking (144727f).
//!
//! imgui_widgets.cpp: SeparatorEx, SeparatorTextEx, Checkbox, Selectable,
//! TreeNodeBehavior, CollapsingHeader.

use super::super::{
	Dir, Font, Frame, Rect, RoundCorners, TextArea, button_flags, item_flags, visible_label,
};

/// Bitflags mirroring `ImGuiSelectableFlags`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SelectableFlags(pub(crate) u32);

#[allow(dead_code)]
impl SelectableFlags {
	pub const NONE: Self = Self(0);
	pub(crate) const DONT_CLOSE_POPUPS: Self = Self(1 << 0);
	pub const SPAN_ALL_COLUMNS: Self = Self(1 << 1);
	pub(crate) const ALLOW_DOUBLE_CLICK: Self = Self(1 << 2);
	pub(crate) const DISABLED: Self = Self(1 << 3);
	pub const ALLOW_OVERLAP: Self = Self(1 << 4);

	pub(crate) const fn contains(self, other: Self) -> bool {
		(self.0 & other.0) == other.0
	}

	pub const fn or(self, other: Self) -> Self {
		Self(self.0 | other.0)
	}
}

/// Bitflags mirroring `ImGuiTreeNodeFlags`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TreeNodeFlags(pub(crate) u32);

#[allow(dead_code)]
impl TreeNodeFlags {
	pub const NONE: Self = Self(0);
	pub(crate) const SELECTED: Self = Self(1 << 0);
	pub(crate) const FRAMED: Self = Self(1 << 1);
	pub(crate) const ALLOW_OVERLAP: Self = Self(1 << 2);
	pub const NO_TREE_PUSH_ON_OPEN: Self = Self(1 << 3);
	pub const DEFAULT_OPEN: Self = Self(1 << 5);
	pub(crate) const OPEN_ON_DOUBLE_CLICK: Self = Self(1 << 6);
	pub(crate) const OPEN_ON_ARROW: Self = Self(1 << 7);
	pub const LEAF: Self = Self(1 << 8);
	pub(crate) const FRAME_PADDING: Self = Self(1 << 10);
	pub(crate) const SPAN_AVAIL_WIDTH: Self = Self(1 << 11);
	pub(crate) const SPAN_FULL_WIDTH: Self = Self(1 << 12);

	pub(crate) const fn contains(self, other: Self) -> bool {
		(self.0 & other.0) == other.0
	}

	pub const fn or(self, other: Self) -> Self {
		Self(self.0 | other.0)
	}
}

impl Frame<'_> {
	/// Horizontal 1px separator across the current content width.
	/// Donor: `imgui_widgets.cpp::SeparatorEx`.
	#[allow(dead_code)]
	pub fn separator(&mut self, font: &Font) {
		let x1 = self.layout.cursor[0];
		let avail = self.content_region_avail()[0].max(0.0);
		let rect = self.item_rect([avail, 1.0]);
		let col = self.context.style.colors.separator;
		self.filled_rect(
			Rect::new([x1, rect.min[1]], [rect.max[0], rect.min[1] + 1.0]),
			font.white,
			col,
		);
	}

	/// Labeled horizontal separator.
	/// Donor: `imgui_widgets.cpp::SeparatorTextEx`.
	#[allow(dead_code)]
	pub(crate) fn separator_text(&mut self, label: &str, font: &Font, size: f32) {
		let text = visible_label(label);
		let avail = self.content_region_avail()[0].max(0.0);
		let pad_y = self.context.style.frame_padding[1];
		let height = size + pad_y * 2.0;
		let rect = self.item_rect([avail, height]);
		let line_y = ((rect.min[1] + rect.max[1]) * 0.5).trunc();
		let sep_col = self.context.style.colors.separator;
		let text_col = self.context.style.colors.text;
		let lead = (16.0_f32).min(avail * 0.25);
		let gap = self.context.style.item_inner_spacing[0];
		let text_w = font.line_width(text, size);
		self.filled_rect(
			Rect::new([rect.min[0], line_y], [rect.min[0] + lead, line_y + 1.0]),
			font.white,
			sep_col,
		);
		let text_x = rect.min[0] + lead + gap;
		let text_bounds = Rect::new(
			[text_x, rect.min[1]],
			[(text_x + text_w).min(rect.max[0]), rect.max[1]],
		);
		self.label_ellipsis(text, font, size, text_bounds, [0.0, 0.5], text_col);
		let after_x = text_x + text_w + gap;
		if after_x < rect.max[0] {
			self.filled_rect(
				Rect::new([after_x, line_y], [rect.max[0], line_y + 1.0]),
				font.white,
				sep_col,
			);
		}
	}

	/// Toggleable checkbox with square frame, vector checkmark, and label.
	/// Donor: `imgui_widgets.cpp::ImGui::Checkbox`.
	#[allow(dead_code)]
	pub fn checkbox(&mut self, label: &str, value: &mut bool, font: &Font, size: f32) -> bool {
		let id = self.id(label);
		let text = visible_label(label);
		let pad = self.context.style.frame_padding;
		let inner_x = self.context.style.item_inner_spacing[0];
		let square_sz = size + pad[1] * 2.0;
		let text_w = if text.is_empty() {
			0.0
		} else {
			font.line_width(text, size)
		};
		let total_w = square_sz + if text_w > 0.0 { inner_x + text_w } else { 0.0 };
		let rect = self.item_rect([total_w, square_sz]);
		let content = self.nav_item(id, rect, false);
		let behavior = self.button_behavior(id, rect, content, 0);
		if behavior.pressed {
			*value = !*value;
			self.context.mark_active_edited(id);
		}
		self.record_item_status(id, rect, behavior.hovered, behavior.pressed);

		let style = self.context.style.clone();
		let check_bb = Rect::new(rect.min, [rect.min[0] + square_sz, rect.min[1] + square_sz]);
		let bg = if behavior.held {
			style.colors.frame_bg_active
		} else if behavior.hovered {
			style.colors.frame_bg_hovered
		} else {
			style.colors.frame_bg
		};
		self.render_frame(check_bb, bg, true, style.frame_rounding, font.white);
		if *value {
			let check_pad = (square_sz / 6.0).trunc().max(1.0);
			self.checkmark(
				[check_bb.min[0] + check_pad, check_bb.min[1] + check_pad],
				square_sz - check_pad * 2.0,
				style.colors.check_mark,
				font.white,
			);
		}
		if !text.is_empty() {
			let label_bounds = Rect::new(
				[check_bb.max[0] + inner_x, rect.min[1]],
				[rect.max[0], rect.max[1]],
			);
			self.label_wrapped(
				text,
				font,
				size,
				TextArea {
					bounds: label_bounds,
					align: [0.0, 0.5],
					wrap_width: 0.0,
				},
				style.colors.text,
			);
		}
		behavior.pressed
	}

	/// Selectable row item supporting `SpanAllColumns`, `AllowDoubleClick`,
	/// `DontClosePopups`, and `Disabled`.
	/// Donor: `imgui_widgets.cpp::ImGui::Selectable`.
	#[allow(dead_code)]
	pub fn selectable(
		&mut self,
		label: &str,
		selected: bool,
		flags: SelectableFlags,
		size_arg: [f32; 2],
		font: &Font,
		size: f32,
	) -> bool {
		let disabled = flags.contains(SelectableFlags::DISABLED);
		self.with_disabled(disabled, |frame| {
			frame.selectable_inner(label, selected, flags, size_arg, font, size)
		})
	}

	fn selectable_inner(
		&mut self,
		label: &str,
		selected: bool,
		flags: SelectableFlags,
		size_arg: [f32; 2],
		font: &Font,
		size: f32,
	) -> bool {
		let id = self.id(label);
		let text = visible_label(label);
		let avail = self.content_region_avail();
		let w = if size_arg[0] > 0.0 {
			size_arg[0]
		} else {
			avail[0].max(font.line_width(text, size))
		};
		let h = if size_arg[1] > 0.0 {
			size_arg[1]
		} else {
			size + self.context.style.frame_padding[1] * 2.0
		};
		let rect = self.item_rect([w, h]);

		// When inside a table with `SpanAllColumns`, extend hit & highlight across
		// the full table row width (using the table's parent clip so clicks in
		// later columns register on the row selectable).
		let mut hit_rect = rect;
		let span_all = flags.contains(SelectableFlags::SPAN_ALL_COLUMNS);
		let (saved_clip, effective_clip) = if span_all && let Some(body_clip) = self.table_body_clip() {
			if let Some(table) = self.active_table.as_ref() {
				hit_rect.min[0] = table.outer_rect.min[0];
				hit_rect.max[0] = table.outer_rect.max[0];
			}
			let prev = self.clip;
			self.clip = body_clip;
			(Some(prev), body_clip)
		} else {
			(None, self.clip)
		};

		let content = self.nav_item(id, hit_rect, false);
		let mut bf = 0u32;
		if flags.contains(SelectableFlags::ALLOW_DOUBLE_CLICK) {
			bf |= button_flags::PRESSED_ON_CLICK_RELEASE | button_flags::PRESSED_ON_DOUBLE_CLICK;
		}
		if flags.contains(SelectableFlags::ALLOW_OVERLAP) {
			bf |= button_flags::ALLOW_OVERLAP;
		}
		let behavior = self.button_behavior(id, hit_rect, content, bf);
		if let Some(prev) = saved_clip {
			self.clip = prev;
		}
		let pressed = if flags.contains(SelectableFlags::ALLOW_DOUBLE_CLICK) {
			behavior.pressed && self.is_mouse_double_clicked(super::super::MouseButton::Left)
		} else {
			behavior.pressed
		};
		self.record_item_status_clipped(id, hit_rect, effective_clip, behavior.hovered, pressed);

		let style = self.context.style.clone();
		if selected || behavior.hovered || behavior.held {
			let col = if behavior.held {
				style.colors.header_active
			} else if behavior.hovered {
				style.colors.header_hovered
			} else {
				// Distinct selection accent tint when selected & idle.
				style.colors.text_selected_bg
			};
			if span_all && self.active_table.is_some() {
				// Paint span highlight into the row background channel if split.
				self.paint_table_row_bg(hit_rect, col, font.white);
			} else {
				self.filled_rect(hit_rect, font.white, col);
			}
		}

		let pad_x = self.context.style.frame_padding[0] * 0.5;
		let text_bounds = Rect::new(
			[rect.min[0] + pad_x, rect.min[1]],
			[(rect.max[0] - pad_x).max(rect.min[0]), rect.max[1]],
		);
		self.label_ellipsis(text, font, size, text_bounds, [0.0, 0.5], style.colors.text);

		if pressed && !flags.contains(SelectableFlags::DONT_CLOSE_POPUPS) && self.popup_depth > 0 {
			self.close_current_popup();
		}
		pressed
	}

	/// Collapsing section header with persistent open/closed state in `Storage`.
	/// Donor: `imgui_widgets.cpp::ImGui::CollapsingHeader`.
	#[allow(dead_code)]
	pub fn collapsing_header(
		&mut self,
		label: &str,
		default_open: bool,
		font: &Font,
		size: f32,
	) -> bool {
		let mut flags = TreeNodeFlags::FRAMED
			.or(TreeNodeFlags::NO_TREE_PUSH_ON_OPEN)
			.or(TreeNodeFlags::SPAN_AVAIL_WIDTH);
		if default_open {
			flags = flags.or(TreeNodeFlags::DEFAULT_OPEN);
		}
		self.tree_node_ex(label, flags, font, size)
	}

	/// Tree node / disclosure row with persistent open state, arrow, and optional
	/// framed header styling.
	/// Donor: `imgui_widgets.cpp::ImGui::TreeNodeBehavior`.
	#[allow(dead_code)]
	pub fn tree_node_ex(
		&mut self,
		label: &str,
		flags: TreeNodeFlags,
		font: &Font,
		size: f32,
	) -> bool {
		let id = self.id(label);
		let text = visible_label(label);
		let style = self.context.style.clone();
		let framed = flags.contains(TreeNodeFlags::FRAMED);
		let leaf = flags.contains(TreeNodeFlags::LEAF);
		let pad = if framed || flags.contains(TreeNodeFlags::FRAME_PADDING) {
			style.frame_padding
		} else {
			[style.frame_padding[0], 2.0]
		};
		let height = size + pad[1] * 2.0;
		let avail_w = self.content_region_avail()[0];
		let width = if framed
			|| flags.contains(TreeNodeFlags::SPAN_AVAIL_WIDTH)
			|| flags.contains(TreeNodeFlags::SPAN_FULL_WIDTH)
		{
			avail_w.max(height)
		} else {
			(height + style.item_inner_spacing[0] + font.line_width(text, size) + pad[0] * 2.0)
				.min(avail_w.max(height))
		};
		let rect = self.item_rect([width, height]);
		let content = self.nav_item(id, rect, false);

		let default_open = flags.contains(TreeNodeFlags::DEFAULT_OPEN);
		let mut is_open = if leaf {
			true
		} else {
			self.context.storage_bool(id, default_open)
		};

		let mut bf = 0u32;
		if flags.contains(TreeNodeFlags::ALLOW_OVERLAP) {
			bf |= button_flags::ALLOW_OVERLAP;
		}
		if flags.contains(TreeNodeFlags::OPEN_ON_DOUBLE_CLICK) {
			bf |= button_flags::PRESSED_ON_CLICK_RELEASE | button_flags::PRESSED_ON_DOUBLE_CLICK;
		}
		let behavior = self.button_behavior(id, rect, content, bf);

		let arrow_zone_max_x = rect.min[0] + pad[0] + size + style.item_inner_spacing[0];
		let clicked_arrow = behavior.pressed && self.context.position[0] < arrow_zone_max_x;
		let mut toggled = false;
		if !leaf && behavior.pressed {
			if flags.contains(TreeNodeFlags::OPEN_ON_ARROW) {
				if clicked_arrow {
					toggled = true;
				}
			} else if flags.contains(TreeNodeFlags::OPEN_ON_DOUBLE_CLICK) {
				if self.is_mouse_double_clicked(super::super::MouseButton::Left) || clicked_arrow {
					toggled = true;
				}
			} else {
				toggled = true;
			}
		}
		// Right/Left keyboard navigation opens/closes focused tree node.
		if !leaf
			&& self.context.nav_id == id
			&& self.context.nav_cursor_visible
			&& ((!is_open && self.context.key_pressed(super::super::Key::RightArrow))
				|| (is_open && self.context.key_pressed(super::super::Key::LeftArrow)))
		{
			toggled = true;
		}
		if toggled {
			is_open = !is_open;
			self.context.set_storage_bool(id, is_open);
		}
		self.record_item_status(id, rect, behavior.hovered, toggled);

		let selected = flags.contains(TreeNodeFlags::SELECTED);
		if framed {
			let bg = if behavior.held {
				style.colors.header_active
			} else if behavior.hovered {
				style.colors.header_hovered
			} else {
				style.colors.button
			};
			self.rect_filled_rounded(
				rect,
				bg,
				style.frame_rounding,
				RoundCorners::ALL,
				font.white,
			);
		} else if selected || behavior.hovered || behavior.held {
			let bg = if behavior.held {
				style.colors.header_active
			} else if behavior.hovered {
				style.colors.header_hovered
			} else {
				style.colors.text_selected_bg
			};
			self.filled_rect(rect, font.white, bg);
		}

		let arrow_sz = if framed { size } else { size * 0.70 };
		let arrow_y = ((rect.min[1] + rect.max[1] - arrow_sz) * 0.5).trunc();
		let arrow_x = rect.min[0] + pad[0];
		if !leaf {
			let dir = if is_open { Dir::Down } else { Dir::Right };
			self.arrow(
				[arrow_x, arrow_y],
				arrow_sz,
				style.colors.text,
				dir,
				font.white,
			);
		}
		let text_x = arrow_x + size + style.item_inner_spacing[0];
		let text_bounds = Rect::new(
			[text_x, rect.min[1]],
			[(rect.max[0] - pad[0]).max(text_x), rect.max[1]],
		);
		self.label_ellipsis(text, font, size, text_bounds, [0.0, 0.5], style.colors.text);

		if is_open && !flags.contains(TreeNodeFlags::NO_TREE_PUSH_ON_OPEN) {
			self.indent(style.indent_spacing);
		}
		is_open
	}

	/// Matching pop for `tree_node_ex` when `NO_TREE_PUSH_ON_OPEN` was not set.
	#[allow(dead_code)]
	pub fn tree_pop(&mut self) {
		let indent = self.context.style.indent_spacing;
		self.unindent(indent);
	}

	/// Scoped repeating button (e.g. `[-]` / `[+]` step buttons).
	#[allow(dead_code)]
	pub(crate) fn repeat_button(
		&mut self,
		label: &str,
		size_arg: [f32; 2],
		font: &Font,
		font_size: f32,
	) -> bool {
		self.push_item_flag(item_flags::BUTTON_REPEAT, true);
		let style = self.context.style.clone();
		let colors = [
			style.colors.button,
			style.colors.button_hovered,
			style.colors.button_active,
		];
		let rect = self.item_rect(size_arg);
		let pressed = self.button(label, rect, font.white, colors);
		self.label(label, font, font_size, rect, [0.5, 0.5], style.colors.text);
		self.pop_item_flag();
		pressed
	}
}
