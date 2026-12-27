//! Popups, context menus, combos, menu bars, and tooltips from
//! Dear ImGui v1.93.1-docking (144727f).
//!
//! imgui.cpp: OpenPopupEx, BeginPopupEx, EndPopup, CloseCurrentPopup,
//! FindBestWindowPosForPopupEx.
//! imgui_widgets.cpp: BeginCombo, EndCombo, BeginMenuBar, BeginMenu,
//! MenuItemEx, BeginTooltipEx.
//!
//! Popups render into dedicated Z-ordered `DrawList` layers in
//! `Context::popup_draws` (and tooltips into `tooltip_draw`) that merge on top
//! of main window geometry in `Frame::finish()`, and record their screen rect
//! so underlying widgets are occluded from hover and clicks.

use super::super::{
	Dir, DrawList, Font, Frame, Layout, MouseButton, Rect, RoundCorners, TextArea, visible_label,
};

/// Bitflags mirroring `ImGuiPopupFlags`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PopupFlags(pub(crate) u32);

#[allow(dead_code)]
impl PopupFlags {
	pub const NONE: Self = Self(0);
	pub const MOUSE_BUTTON_RIGHT: Self = Self(1);
	pub(crate) const NO_OPEN_OVER_EXISTING_POPUP: Self = Self(1 << 5);

	pub(crate) const fn contains(self, other: Self) -> bool {
		(self.0 & other.0) == other.0
	}
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(in super::super) struct OpenPopup {
	pub(in super::super) id: u32,
	pub(in super::super) anchor: Rect,
	pub(in super::super) rect: Rect,
	pub(in super::super) has_rect: bool,
	pub(in super::super) open_frame: u64,
}

/// Donor `FindBestWindowPosForPopupEx`: place below `anchor`, flipping above
/// if the bottom edge exceeds `bounds`, and clamping horizontally/vertically
/// inside `bounds`.
pub(in super::super) fn find_best_popup_pos(
	anchor: Rect,
	size: [f32; 2],
	bounds: Rect,
) -> [f32; 2] {
	let mut x = anchor.min[0];
	let mut y = anchor.max[1];
	// Flip above anchor if placing below overflows the bottom edge and above fits better.
	if y + size[1] > bounds.max[1] && anchor.min[1] - size[1] >= bounds.min[1] {
		y = anchor.min[1] - size[1];
	}
	// Clamp inside display bounds.
	if x + size[0] > bounds.max[0] {
		x = (bounds.max[0] - size[0]).max(bounds.min[0]);
	}
	if x < bounds.min[0] {
		x = bounds.min[0];
	}
	if y + size[1] > bounds.max[1] {
		y = (bounds.max[1] - size[1]).max(bounds.min[1]);
	}
	if y < bounds.min[1] {
		y = bounds.min[1];
	}
	[x.trunc(), y.trunc()]
}

impl Frame<'_> {
	pub(in super::super) fn display_rect(&self) -> Rect {
		Rect::new(
			self.display.origin,
			[
				self.display.origin[0] + self.display.size[0],
				self.display.origin[1] + self.display.size[1],
			],
		)
	}

	/// Open popup `label` anchored at the current mouse position.
	#[allow(dead_code)]
	pub fn open_popup(&mut self, label: &str) {
		let pos = self.context.position;
		self.open_popup_anchored(label, Rect::new(pos, pos));
	}

	/// Open popup `label` anchored to `anchor` (e.g. a combo button or swatch).
	#[allow(dead_code)]
	pub(crate) fn open_popup_anchored(&mut self, label: &str, anchor: Rect) {
		let id = self.id(label);
		self.open_popup_by_id(id, anchor);
	}

	pub(in super::super) fn open_popup_by_id(&mut self, id: u32, anchor: Rect) {
		// Replace any popup at or deeper than the current nesting level.
		self.context.open_popups.truncate(self.popup_depth);
		self.context.open_popups.push(OpenPopup {
			id,
			anchor,
			rect: Rect::new([0.0; 2], [0.0; 2]),
			has_rect: false,
			open_frame: self.context.frame_count,
		});
	}

	/// Close the popup at the current nesting level (and any child popups).
	#[allow(dead_code)]
	pub fn close_current_popup(&mut self) {
		if self.popup_depth > 0 {
			self.context.open_popups.truncate(self.popup_depth - 1);
			if self.context.open_popups.is_empty() {
				self.context.color_picker_ref = None;
			}
		}
	}

	#[allow(dead_code)]
	pub fn is_popup_open(&self, label: &str) -> bool {
		let id = self.id(label);
		self.context.open_popups.iter().any(|p| p.id == id)
	}

	/// Open a context popup when the previous item is right-clicked.
	/// Donor: `imgui.cpp::BeginPopupContextItem`.
	#[allow(dead_code)]
	pub fn with_popup_context_item<T>(
		&mut self,
		label: &str,
		min_size: [f32; 2],
		font: &Font,
		submit: impl FnOnce(&mut Self) -> T,
	) -> Option<T> {
		let id = self.id(label);
		if self.last_status.hovered && self.is_mouse_released(MouseButton::Right) {
			let pos = self.context.position;
			self.open_popup_by_id(id, Rect::new(pos, pos));
		}
		self.with_popup_by_id(id, min_size, font, submit)
	}

	/// Open a context popup when right-clicking anywhere inside `rect`.
	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn with_popup_context_rect<T>(
		&mut self,
		label: &str,
		rect: Rect,
		min_size: [f32; 2],
		font: &Font,
		submit: impl FnOnce(&mut Self) -> T,
	) -> Option<T> {
		let id = self.id(label);
		let pos = self.context.position;
		if !self.is_occluded_by_popup()
			&& self.clip.contains(pos)
			&& rect.contains(pos)
			&& self.is_mouse_released(MouseButton::Right)
		{
			self.open_popup_by_id(id, Rect::new(pos, pos));
		}
		self.with_popup_by_id(id, min_size, font, submit)
	}

	/// Render popup `label` in an overlay Z-layer clamped inside display bounds.
	/// Returns `Some(T)` if the popup is open.
	#[allow(dead_code)]
	pub fn with_popup<T>(
		&mut self,
		label: &str,
		min_size: [f32; 2],
		font: &Font,
		submit: impl FnOnce(&mut Self) -> T,
	) -> Option<T> {
		let id = self.id(label);
		self.with_popup_by_id(id, min_size, font, submit)
	}

	pub(in super::super) fn with_popup_by_id<T>(
		&mut self,
		id: u32,
		min_size: [f32; 2],
		font: &Font,
		submit: impl FnOnce(&mut Self) -> T,
	) -> Option<T> {
		let level = self.context.open_popups.iter().position(|p| p.id == id)?;
		let popup = self.context.open_popups[level];
		let style = self.context.style.clone();
		let pad = style.popup_padding;
		let display_rect = self.display_rect();

		// Use previous frame's measured extent if available so flip-above works
		// accurately, falling back to `min_size` on the first frame.
		let estimated_size = if popup.has_rect {
			[
				popup.rect.width().max(min_size[0]),
				popup.rect.height().max(min_size[1]),
			]
		} else {
			[min_size[0].max(80.0), min_size[1].max(32.0)]
		};
		let pos = find_best_popup_pos(popup.anchor, estimated_size, display_rect);
		let max_w = (display_rect.max[0] - pos[0]).max(min_size[0]);
		let max_h = (display_rect.max[1] - pos[1]).max(min_size[1]);
		let outer_bounds = Rect::new(pos, [pos[0] + max_w, pos[1] + max_h]);

		// Allocate dedicated draw layer for this popup level.
		let draw_idx = self.context.popup_draws.len();
		self.context.popup_draws.push(DrawList::default());

		// Save parent Frame state (including channel_stack so popups opened
		// inside a section card's `channels_split` render into their own
		// overlay DrawList and strictly above all later sections).
		let saved_id = self.id_seed;
		let saved_clip = self.clip;
		let saved_layout = self.layout.clone();
		let saved_next_width = self.next_item_width.take();
		let saved_region_bounds = self.region_bounds;
		let saved_popup_depth = self.popup_depth;
		let saved_popup_draw = self.active_popup_draw;
		let saved_channels = std::mem::take(&mut self.channel_stack);

		self.id_seed = id;
		self.clip = outer_bounds
			.intersection(display_rect)
			.unwrap_or(display_rect);
		self.region_bounds = Rect::new(
			[pos[0] + pad[0], pos[1] + pad[1]],
			[
				(pos[0] + estimated_size[0] - pad[0]).max(pos[0] + pad[0]),
				(pos[1] + max_h - pad[1]).max(pos[1] + pad[1]),
			],
		);
		let inner_w = (estimated_size[0] - pad[0] * 2.0).max(1.0);
		let mut layout = Layout::new([pos[0] + pad[0], pos[1] + pad[1]], inner_w);
		layout.font_size = self.layout.font_size;
		layout.spacing = style.item_spacing;
		layout.frame_padding_y = style.frame_padding[1];
		self.layout = layout;
		self.popup_depth = level + 1;
		self.active_popup_draw = Some(draw_idx);

		// Split channels: ch 0 = popup background & border, ch 1 = popup content.
		self.channels_split(2);
		self.channels_set_current(1);
		let result = submit(self);

		let content_w = (self.layout.max[0] - (pos[0] + pad[0])).max(0.0);
		let content_h = (self.layout.max[1] - (pos[1] + pad[1])).max(0.0);
		let final_w = (content_w + pad[0] * 2.0)
			.max(min_size[0])
			.min(display_rect.width());
		let final_h = (content_h + pad[1] * 2.0)
			.max(min_size[1])
			.min(display_rect.height());
		let final_rect = Rect::new(pos, [pos[0] + final_w, pos[1] + final_h]);

		self.channels_set_current(0);
		self.rect_filled_rounded(
			final_rect,
			style.colors.popup_bg,
			style.popup_rounding,
			RoundCorners::ALL,
			font.white,
		);
		if style.popup_border_size > 0.0 {
			self.rect_stroke(
				final_rect,
				style.colors.border,
				style.popup_rounding,
				RoundCorners::ALL,
				style.popup_border_size,
				font.white,
			);
		}
		self.channels_merge();

		// Record measured popup rect for next-frame hit-test occlusion & clamping.
		if let Some(slot) = self.context.open_popups.get_mut(level)
			&& slot.id == id
		{
			slot.rect = final_rect;
			slot.has_rect = true;
		}

		// Restore parent Frame state.
		self.channel_stack = saved_channels;
		self.id_seed = saved_id;
		self.clip = saved_clip;
		self.layout = saved_layout;
		self.next_item_width = saved_next_width;
		self.region_bounds = saved_region_bounds;
		self.popup_depth = saved_popup_depth;
		self.active_popup_draw = saved_popup_draw;

		Some(result)
	}

	/// Dropdown combo box with preview label, right-aligned arrow, and
	/// bounds-clamped overlay popup list.
	/// Donor: `imgui_widgets.cpp::ImGui::BeginCombo` / `EndCombo`.
	#[allow(dead_code)]
	pub fn with_combo<T>(
		&mut self,
		label: &str,
		preview: &str,
		font: &Font,
		size: f32,
		submit: impl FnOnce(&mut Self) -> T,
	) -> Option<T> {
		let h = size + self.context.style.frame_padding[1] * 2.0;
		let w = self.calc_item_width();
		let frame_bb = self.item_rect([w, h]);
		self.with_combo_in_rect(label, preview, frame_bb, font, size, submit)
	}

	/// Draw and hit-test a combo within explicit bounds without advancing layout.
	#[doc(hidden)]
	pub fn with_combo_in_rect<T>(
		&mut self,
		label: &str,
		preview: &str,
		frame_bb: Rect,
		font: &Font,
		size: f32,
		submit: impl FnOnce(&mut Self) -> T,
	) -> Option<T> {
		let id = self.id(label);
		let style = self.context.style.clone();
		let h = frame_bb.height();
		let content = self.nav_item(id, frame_bb, false);
		let behavior = self.button_behavior(id, frame_bb, content, 0);
		self.record_item_status(id, frame_bb, behavior.hovered, false);

		let popup_id = self.id(&format!("{label}##combo_popup"));
		let is_open = self.context.open_popups.iter().any(|p| p.id == popup_id);
		if behavior.pressed {
			if is_open {
				self.context.open_popups.retain(|p| p.id != popup_id);
			} else {
				self.open_popup_by_id(popup_id, frame_bb);
			}
		}

		let bg = if behavior.held || is_open {
			style.colors.frame_bg_active
		} else if behavior.hovered {
			style.colors.frame_bg_hovered
		} else {
			style.colors.frame_bg
		};
		self.render_frame(frame_bb, bg, true, style.frame_rounding, font.white);

		let arrow_box_w = h;
		let arrow_x = frame_bb.max[0] - arrow_box_w;
		let arrow_bg = if behavior.hovered || is_open {
			style.colors.button_hovered
		} else {
			style.colors.button
		};
		self.rect_filled_rounded(
			Rect::new([arrow_x, frame_bb.min[1]], frame_bb.max),
			arrow_bg,
			style.frame_rounding,
			RoundCorners::RIGHT,
			font.white,
		);
		let arrow_sz = size * 0.85;
		self.arrow(
			[
				arrow_x + (arrow_box_w - arrow_sz) * 0.5,
				frame_bb.min[1] + (h - arrow_sz) * 0.5,
			],
			arrow_sz,
			style.colors.text,
			Dir::Down,
			font.white,
		);

		let preview_bb = Rect::new(
			[frame_bb.min[0] + style.frame_padding[0], frame_bb.min[1]],
			[
				(arrow_x - style.frame_padding[0]).max(frame_bb.min[0]),
				frame_bb.max[1],
			],
		);
		self.label_ellipsis(
			preview,
			font,
			size,
			preview_bb,
			[0.0, 0.5],
			style.colors.text,
		);

		let text = visible_label(label);
		if !text.is_empty() {
			let lw = font.line_width(text, size);
			let label_bb = Rect::new(
				[
					frame_bb.max[0] + style.item_inner_spacing[0],
					frame_bb.min[1],
				],
				[
					frame_bb.max[0] + style.item_inner_spacing[0] + lw,
					frame_bb.max[1],
				],
			);
			self.label(text, font, size, label_bb, [0.0, 0.5], style.colors.text);
		}

		self.with_popup_by_id(
			popup_id,
			[frame_bb.width(), h + style.popup_padding[1] * 2.0],
			font,
			submit,
		)
	}

	/// Horizontal menu bar sitting directly on the host surface (no nested box
	/// background, matching the Dark Modern title-bar requirement).
	/// Donor: `imgui_widgets.cpp::BeginMenuBar` / `EndMenuBar`.
	#[allow(dead_code)]
	pub fn with_menu_bar<T>(&mut self, rect: Rect, submit: impl FnOnce(&mut Self) -> T) -> T {
		let saved_clip = self.clip;
		let saved_layout = self.layout.clone();
		let saved_region = self.region_bounds;
		let saved_bar = self.active_menu_bar;

		self.clip = self.clip.intersection(rect).unwrap_or(rect);
		self.region_bounds = rect;
		let mut layout = Layout::new(rect.min, rect.width());
		layout.font_size = self.layout.font_size;
		layout.spacing = [2.0, 0.0];
		layout.frame_padding_y = self.context.style.frame_padding[1];
		self.layout = layout;
		self.set_horizontal_layout(true);
		self.active_menu_bar = true;

		let out = submit(self);
		self.menu_bar_max_x = self.menu_bar_max_x.max(self.layout.max[0]);

		self.clip = saved_clip;
		self.layout = saved_layout;
		self.region_bounds = saved_region;
		self.active_menu_bar = saved_bar;
		out
	}

	/// Top-level menu entry inside `with_menu_bar` (text on titlebar surface,
	/// subtle hover/open highlight, hover-switches when another menu is open).
	/// Donor: `imgui_widgets.cpp::BeginMenu`.
	#[allow(dead_code)]
	pub fn with_menu<T>(
		&mut self,
		label: &str,
		font: &Font,
		size: f32,
		submit: impl FnOnce(&mut Self) -> T,
	) -> Option<T> {
		let pad = self.context.style.frame_padding;
		let h = if self.active_menu_bar {
			self.region_bounds.height().max(size + pad[1] * 2.0)
		} else {
			size + pad[1] * 2.0
		};
		let w = font.line_width(visible_label(label), size) + pad[0] * 2.0;
		let rect = self.item_rect([w, h]);
		self.with_menu_in_rect(label, rect, font, size, submit)
	}

	/// Draw and hit-test a menu trigger within explicit bounds without advancing layout.
	#[doc(hidden)]
	pub fn with_menu_in_rect<T>(
		&mut self,
		label: &str,
		rect: Rect,
		font: &Font,
		size: f32,
		submit: impl FnOnce(&mut Self) -> T,
	) -> Option<T> {
		let id = self.id(label);
		let popup_id = self.id(&format!("{label}##menu_popup"));
		let style = self.context.style.clone();
		self.nav_item(id, rect, false);

		// Menu headers remain hoverable while another sibling menu popup is open
		// so moving the mouse across File -> View -> Display -> Camera switches
		// menus smoothly (exact Dear ImGui menu-bar behavior).
		let is_open = self.context.open_popups.iter().any(|p| p.id == popup_id);
		let sibling_open = self.active_menu_bar && !self.context.open_popups.is_empty() && !is_open;
		let hovered = if sibling_open {
			self.disabled_depth == 0
				&& self.clip.contains(self.context.position)
				&& rect.contains(self.context.position)
		} else {
			self.item_hoverable(id, rect, false)
		};
		let clicked = hovered && self.context.mouse_clicked[0];
		if clicked {
			if is_open || self.context.dismissed_popup_id == Some(popup_id) {
				self.context.open_popups.clear();
			} else {
				self.open_popup_by_id(popup_id, rect);
			}
		} else if sibling_open && hovered && self.context.pointer_moved {
			self.open_popup_by_id(popup_id, rect);
		}
		self.record_item_status(id, rect, hovered, false);

		let now_open = self.context.open_popups.iter().any(|p| p.id == popup_id);
		// Transparent when idle (sits cleanly on titlebar surface, never a
		// box-on-box!). A standalone trigger (viewport Shading) uses the
		// button palette so it reads like its sibling toolbar buttons;
		// menu-bar entries keep the header pair.
		if now_open || hovered {
			let bg = if self.active_menu_bar {
				if now_open {
					style.colors.header_active
				} else {
					style.colors.header_hovered
				}
			} else if now_open {
				style.colors.button_active
			} else {
				style.colors.button_hovered
			};
			self.rect_filled_rounded(
				rect,
				bg,
				style.frame_rounding,
				RoundCorners::ALL,
				font.white,
			);
		}
		self.label(
			visible_label(label),
			font,
			size,
			rect,
			[0.5, 0.5],
			style.colors.text,
		);

		self.with_popup_by_id(popup_id, [160.0, rect.height()], font, submit)
	}

	/// Menu item inside a popup or menu with optional shortcut hint, checkmark,
	/// and enabled flag.
	/// Donor: `imgui_widgets.cpp::MenuItemEx`.
	#[allow(clippy::too_many_arguments)]
	#[allow(dead_code)]
	pub fn menu_item(
		&mut self,
		label: &str,
		shortcut: &str,
		selected: bool,
		enabled: bool,
		font: &Font,
		size: f32,
	) -> bool {
		self.with_disabled(!enabled, |frame| {
			let id = frame.id(label);
			let text = visible_label(label);
			let style = frame.context.style.clone();
			let pad_x = style.frame_padding[0];
			let h = size + style.frame_padding[1] * 2.0;
			// Reserve the trailing checkmark column only when an item is
			// actually selected; otherwise right padding matches the left.
			let check_w = if selected {
				size + style.item_inner_spacing[0]
			} else {
				0.0
			};
			let text_w = font.line_width(text, size);
			let shortcut_w = if shortcut.is_empty() {
				0.0
			} else {
				font.line_width(shortcut, size) + pad_x * 2.0
			};
			let min_w = pad_x + text_w + shortcut_w + check_w + pad_x;
			let w = frame.content_region_avail()[0].max(min_w);
			let rect = frame.item_rect([w, h]);
			let content = frame.nav_item(id, rect, false);
			let behavior = frame.button_behavior(id, rect, content, 0);
			frame.record_item_status(id, rect, behavior.hovered, behavior.pressed);

			if behavior.hovered || behavior.held {
				let bg = if behavior.held {
					style.colors.header_active
				} else {
					style.colors.header_hovered
				};
				frame.rect_filled_rounded(
					rect,
					bg,
					style.frame_rounding,
					RoundCorners::ALL,
					font.white,
				);
			}
			let text_bb = Rect::new(
				[rect.min[0] + pad_x, rect.min[1]],
				[
					(rect.max[0] - pad_x - shortcut_w - check_w).max(rect.min[0] + pad_x),
					rect.max[1],
				],
			);
			frame.label_ellipsis(text, font, size, text_bb, [0.0, 0.5], style.colors.text);

			if !shortcut.is_empty() {
				let sc_bb = Rect::new(
					[rect.max[0] - pad_x - check_w - shortcut_w, rect.min[1]],
					[rect.max[0] - pad_x - check_w, rect.max[1]],
				);
				frame.label(
					shortcut,
					font,
					size,
					sc_bb,
					[1.0, 0.5],
					style.colors.text_disabled,
				);
			}
			if selected {
				let ck = size * 0.85;
				frame.checkmark(
					[rect.max[0] - pad_x - ck, rect.min[1] + (h - ck) * 0.5],
					ck,
					style.colors.check_mark,
					font.white,
				);
			}
			if behavior.pressed && frame.popup_depth > 0 {
				frame.context.open_popups.clear();
			}
			behavior.pressed
		})
	}

	/// Render a floating tooltip strictly on top of all windows and popups.
	/// Donor: `imgui_widgets.cpp::BeginTooltipEx`.
	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn with_tooltip<T>(&mut self, font: &Font, submit: impl FnOnce(&mut Self) -> T) -> T {
		let style = self.context.style.clone();
		let pad = style.window_padding;
		let display_rect = self.display_rect();
		let cursor = [
			self.context.position[0] + 16.0,
			self.context.position[1] + 16.0,
		];
		let pos = [
			cursor[0].clamp(
				display_rect.min[0],
				(display_rect.max[0] - 40.0).max(display_rect.min[0]),
			),
			cursor[1].clamp(
				display_rect.min[1],
				(display_rect.max[1] - 24.0).max(display_rect.min[1]),
			),
		];

		let saved_clip = self.clip;
		let saved_layout = self.layout.clone();
		let saved_region = self.region_bounds;
		let saved_tooltip = self.in_tooltip;
		let saved_channels = std::mem::take(&mut self.channel_stack);

		self.clip = display_rect;
		self.region_bounds = Rect::new(
			[pos[0] + pad[0], pos[1] + pad[1]],
			[display_rect.max[0] - pad[0], display_rect.max[1] - pad[1]],
		);
		let mut layout = Layout::new([pos[0] + pad[0], pos[1] + pad[1]], 280.0);
		layout.font_size = self.layout.font_size;
		layout.spacing = style.item_spacing;
		self.layout = layout;
		self.in_tooltip = true;

		self.channels_split(2);
		self.channels_set_current(1);
		let out = submit(self);
		let cw = (self.layout.max[0] - (pos[0] + pad[0])).max(0.0);
		let ch = (self.layout.max[1] - (pos[1] + pad[1])).max(0.0);
		let rect = Rect::new(
			pos,
			[pos[0] + cw + pad[0] * 2.0, pos[1] + ch + pad[1] * 2.0],
		);
		self.channels_set_current(0);
		self.rect_filled_rounded(
			rect,
			style.colors.popup_bg,
			style.popup_rounding,
			RoundCorners::ALL,
			font.white,
		);
		if style.popup_border_size > 0.0 {
			self.rect_stroke(
				rect,
				style.colors.border,
				style.popup_rounding,
				RoundCorners::ALL,
				style.popup_border_size,
				font.white,
			);
		}
		self.channels_merge();

		self.channel_stack = saved_channels;
		self.clip = saved_clip;
		self.layout = saved_layout;
		self.region_bounds = saved_region;
		self.in_tooltip = saved_tooltip;
		out
	}

	/// Show a single-line tooltip when the previous item is hovered.
	#[allow(dead_code)]
	pub fn set_item_tooltip(&mut self, text: &str, font: &Font, size: f32) {
		if self.last_status.hovered && !text.is_empty() {
			let col = self.context.style.colors.text;
			self.with_tooltip(font, |frame| {
				let w = font.line_width(text, size);
				let rect = frame.item_rect([w, size]);
				frame.label_wrapped(
					text,
					font,
					size,
					TextArea {
						bounds: rect,
						align: [0.0, 0.5],
						wrap_width: 0.0,
					},
					col,
				);
			});
		}
	}
}
