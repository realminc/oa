//! Multi-window Begin/End, Z-order stacking, and Focus Scopes from Dear ImGui
//! v1.93.1-docking (144727f).
//!
//! imgui.cpp: `Begin`, `End`, `SetNextWindowPos`, `SetNextWindowSize`,
//! `SetNextWindowCollapsed`, `SetNextWindowFocus`, `FocusWindow`,
//! `PushFocusScope`, `PopFocusScope`, `GetCurrentFocusScope`,
//! `IsInNavFocusRoute`.

use std::collections::BTreeMap;

use super::{
	Dir, DrawList, Font, Frame, MouseCursor, Rect, RoundCorners, button_flags, hash_label,
	visible_label,
};

/// Bitflags mirroring `ImGuiWindowFlags_` in Dear ImGui v1.93.1-docking (`imgui.h:1228`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WindowFlags(pub(crate) u32);

#[allow(dead_code)]
impl WindowFlags {
	pub const NONE: Self = Self(0);
	pub const NO_TITLE_BAR: Self = Self(1 << 0);
	pub const NO_RESIZE: Self = Self(1 << 1);
	pub const NO_MOVE: Self = Self(1 << 2);
	pub(crate) const NO_SCROLLBAR: Self = Self(1 << 3);
	pub(crate) const NO_SCROLL_WITH_MOUSE: Self = Self(1 << 4);
	pub const NO_COLLAPSE: Self = Self(1 << 5);
	pub const ALWAYS_AUTO_RESIZE: Self = Self(1 << 6);
	pub const NO_BACKGROUND: Self = Self(1 << 7);
	pub(crate) const NO_SAVED_SETTINGS: Self = Self(1 << 8);
	pub const NO_MOUSE_INPUTS: Self = Self(1 << 9);
	pub(crate) const MENU_BAR: Self = Self(1 << 10);
	pub const NO_FOCUS_ON_APPEARING: Self = Self(1 << 12);
	pub const NO_BRING_TO_FRONT_ON_FOCUS: Self = Self(1 << 13);
	pub(crate) const NO_NAV_INPUTS: Self = Self(1 << 16);
	pub(crate) const NO_NAV_FOCUS: Self = Self(1 << 17);
	pub(crate) const NO_DOCKING: Self = Self(1 << 19);
	pub(crate) const NO_NAV: Self = Self(Self::NO_NAV_INPUTS.0 | Self::NO_NAV_FOCUS.0);
	pub(crate) const NO_DECORATION: Self =
		Self(Self::NO_TITLE_BAR.0 | Self::NO_RESIZE.0 | Self::NO_SCROLLBAR.0 | Self::NO_COLLAPSE.0);
	pub(crate) const NO_INPUTS: Self = Self(Self::NO_MOUSE_INPUTS.0 | Self::NO_NAV.0);

	pub(crate) const fn contains(self, other: Self) -> bool {
		(self.0 & other.0) == other.0
	}

	pub const fn or(self, other: Self) -> Self {
		Self(self.0 | other.0)
	}
}

/// Condition flags mirroring `ImGuiCond_` (`imgui.h`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u32)]
pub enum Cond {
	#[default]
	Always = 1 << 0,
	Once = 1 << 1,
	FirstUseEver = 1 << 2,
	Appearing = 1 << 3,
}

#[derive(Default)]
pub(super) struct NextWindowData {
	pub(super) pos: Option<([f32; 2], Cond)>,
	pub(super) size: Option<([f32; 2], Cond)>,
	pub(super) collapsed: Option<(bool, Cond)>,
	pub(super) focus: bool,
}

pub(super) struct WindowState {
	pub(super) pos: [f32; 2],
	pub(super) size: [f32; 2],
	pub(super) collapsed: bool,
	pub(super) z_order: u64,
	pub(super) last_frame: u64,
	pub(super) content_size: [f32; 2],
	pub(super) flags: WindowFlags,
	pub(super) initialized: bool,
	pub(super) move_offset: [f32; 2],
	pub(super) resize_offset: [f32; 2],
}

impl WindowState {
	fn new(z_order: u64) -> Self {
		Self {
			pos: [40.0, 40.0],
			size: [260.0, 200.0],
			collapsed: false,
			z_order,
			last_frame: 0,
			content_size: [0.0, 0.0],
			flags: WindowFlags::NONE,
			initialized: false,
			move_offset: [0.0; 2],
			resize_offset: [0.0; 2],
		}
	}

	fn outer_rect(&self, title_h: f32) -> Rect {
		let h = if self.collapsed {
			title_h
		} else {
			self.size[1]
		};
		Rect::new(self.pos, [self.pos[0] + self.size[0], self.pos[1] + h])
	}
}

#[derive(Default)]
pub(super) struct WindowManager {
	pub(super) windows: BTreeMap<u32, WindowState>,
	pub(super) next_z: u64,
	pub(super) focused_window: Option<u32>,
	/// Back-to-front `(id, z_order, outer_rect)` from the previous frame for
	/// pointer occlusion and click-to-focus.
	pub(super) prev_rects: Vec<(u32, u64, Rect)>,
	/// Current frame's submitted windows `(id, z_order, outer_rect)` for next
	/// frame's occlusion snapshot.
	pub(super) curr_rects: Vec<(u32, u64, Rect)>,
	/// Per-window draw lists `(z_order, DrawList)` merged in Z-order on `finish()`.
	pub(super) window_draws: Vec<(u64, DrawList)>,
}

const MIN_WINDOW_W: f32 = 80.0;
const MIN_WINDOW_H: f32 = 48.0;

impl WindowManager {
	pub(super) fn begin_frame(&mut self) {
		self.prev_rects = std::mem::take(&mut self.curr_rects);
		self.prev_rects.sort_by_key(|&(_, z, _)| z);
		self.window_draws.clear();
	}

	pub(super) fn alloc_z(&mut self) -> u64 {
		self.next_z += 1;
		self.next_z
	}

	/// Returns `true` if a higher-Z window from the previous frame covers `point`.
	pub(super) fn occluded_above(&self, my_z: u64, point: [f32; 2]) -> bool {
		self
			.prev_rects
			.iter()
			.any(|&(_, z, rect)| z > my_z && rect.contains(point))
	}

	/// Returns the topmost window from the previous frame covering `point`.
	pub(super) fn topmost_at(&self, point: [f32; 2]) -> Option<u32> {
		self
			.prev_rects
			.iter()
			.rev()
			.find(|&&(_, _, rect)| rect.contains(point))
			.map(|&(id, _, _)| id)
	}
}

impl Frame<'_> {
	/// Set the position of the next `with_window` call (`SetNextWindowPos`).
	#[allow(dead_code)]
	pub fn set_next_window_pos(&mut self, pos: [f32; 2], cond: Cond) {
		self.next_window.pos = Some((pos, cond));
	}

	/// Set the size of the next `with_window` call (`SetNextWindowSize`).
	#[allow(dead_code)]
	pub fn set_next_window_size(&mut self, size: [f32; 2], cond: Cond) {
		self.next_window.size = Some((size, cond));
	}

	/// Set the collapsed state of the next `with_window` call (`SetNextWindowCollapsed`).
	#[allow(dead_code)]
	pub fn set_next_window_collapsed(&mut self, collapsed: bool, cond: Cond) {
		self.next_window.collapsed = Some((collapsed, cond));
	}

	/// Focus (and bring to front) the next `with_window` call (`SetNextWindowFocus`).
	#[allow(dead_code)]
	pub fn set_next_window_focus(&mut self) {
		self.next_window.focus = true;
	}

	/// Push a focus scope identifier onto the scope stack (`PushFocusScope`).
	#[allow(dead_code)]
	pub(crate) fn push_focus_scope(&mut self, id: u32) {
		self.focus_scope_stack.push(id);
	}

	/// Pop the top focus scope identifier (`PopFocusScope`).
	#[allow(dead_code)]
	pub(crate) fn pop_focus_scope(&mut self) {
		if self.focus_scope_stack.len() > 1 {
			self.focus_scope_stack.pop();
		}
	}

	/// Current active focus scope identifier (`GetCurrentFocusScope`).
	#[allow(dead_code)]
	pub(crate) fn current_focus_scope(&self) -> u32 {
		self.focus_scope_stack.last().copied().unwrap_or(0)
	}

	/// Whether `focus_scope_id` is the currently active nav focus scope
	/// (`IsInNavFocusRoute`).
	#[allow(dead_code)]
	pub(crate) fn is_in_nav_focus_route(&self, focus_scope_id: u32) -> bool {
		focus_scope_id != 0
			&& (self.context.nav_scope == focus_scope_id
				|| self.context.windows.focused_window == Some(focus_scope_id))
	}

	/// Whether the current window is focused (`IsWindowFocused`).
	#[allow(dead_code)]
	pub fn is_window_focused(&self) -> bool {
		self
			.current_window_id
			.is_some_and(|id| self.context.windows.focused_window == Some(id))
	}

	/// Outer position of the active `with_window` (or root display origin).
	#[allow(dead_code)]
	pub fn window_pos(&self) -> [f32; 2] {
		self
			.current_window_id
			.and_then(|id| self.context.windows.windows.get(&id))
			.map_or(self.region_bounds.min, |w| w.pos)
	}

	/// Outer size of the active `with_window` (or root region size).
	#[allow(dead_code)]
	pub fn window_size(&self) -> [f32; 2] {
		self
			.current_window_id
			.and_then(|id| self.context.windows.windows.get(&id))
			.map_or(
				[self.region_bounds.width(), self.region_bounds.height()],
				|w| w.size,
			)
	}

	/// Begin a movable, resizable, Z-ordered floating window (`ImGui::Begin`/`End`).
	/// Returns `true` when the window body was submitted (not collapsed or closed).
	#[allow(clippy::too_many_arguments)]
	#[allow(dead_code)]
	pub fn with_window(
		&mut self,
		name: &str,
		open: Option<&mut bool>,
		flags: WindowFlags,
		font: &Font,
		font_size: f32,
		submit: impl FnOnce(&mut Self),
	) -> bool {
		let next = std::mem::take(&mut self.next_window);
		if matches!(open.as_deref(), Some(false)) {
			return false;
		}
		let id = hash_label(name.as_bytes(), 0);
		let frame_count = self.context.frame_count;
		let style = self.context.style.clone();
		let title_h = if flags.contains(WindowFlags::NO_TITLE_BAR) {
			0.0
		} else {
			(font_size + style.frame_padding[1] * 2.0).round()
		};
		let pad = style.window_padding;

		let is_new = !self.context.windows.windows.contains_key(&id);
		let new_z = if is_new {
			self.context.windows.alloc_z()
		} else {
			0
		};
		let appearing = is_new
			|| self
				.context
				.windows
				.windows
				.get(&id)
				.is_some_and(|w| w.last_frame + 1 < frame_count);

		let should_apply = |cond: Cond, initialized: bool| -> bool {
			match cond {
				Cond::Always => true,
				Cond::Once | Cond::FirstUseEver => !initialized,
				Cond::Appearing => appearing,
			}
		};

		let win = self
			.context
			.windows
			.windows
			.entry(id)
			.or_insert_with(|| WindowState::new(new_z));
		let was_init = win.initialized;
		if let Some((pos, cond)) = next.pos
			&& should_apply(cond, was_init)
		{
			win.pos = pos;
		}
		if let Some((size, cond)) = next.size
			&& should_apply(cond, was_init)
		{
			win.size = [size[0].max(MIN_WINDOW_W), size[1].max(MIN_WINDOW_H)];
		}
		if let Some((collapsed, cond)) = next.collapsed
			&& should_apply(cond, was_init)
		{
			win.collapsed = collapsed;
		}
		if flags.contains(WindowFlags::ALWAYS_AUTO_RESIZE) && win.content_size[0] > 0.0 {
			win.size = [
				(win.content_size[0] + pad[0] * 2.0).max(MIN_WINDOW_W),
				(win.content_size[1] + title_h + pad[1] * 2.0).max(MIN_WINDOW_H),
			];
		}
		win.flags = flags;
		win.initialized = true;
		win.last_frame = frame_count;

		let mut z_order = win.z_order;
		let outer_before = win.outer_rect(title_h);

		// Focus & Z-order update (appearing, explicit SetNextWindowFocus, or click inside topmost window).
		let pointer = self.context.position;
		let clicked_any = self.context.mouse_clicked[0]
			|| self.context.mouse_clicked[1]
			|| self.context.mouse_clicked[2];
		let clicked_here = !flags.contains(WindowFlags::NO_MOUSE_INPUTS)
			&& clicked_any
			&& outer_before.contains(pointer)
			&& self
				.context
				.windows
				.topmost_at(pointer)
				.is_none_or(|top| top == id);
		let want_focus = next.focus
			|| clicked_here
			|| (appearing && !flags.contains(WindowFlags::NO_FOCUS_ON_APPEARING));
		if want_focus {
			self.context.windows.focused_window = Some(id);
			if !flags.contains(WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS) {
				z_order = self.context.windows.alloc_z();
				if let Some(w) = self.context.windows.windows.get_mut(&id) {
					w.z_order = z_order;
				}
			}
		}

		// Allocate dedicated DrawList for this window so Z-ordering merges cleanly in finish().
		let draw_idx = self.context.windows.window_draws.len();
		self
			.context
			.windows
			.window_draws
			.push((z_order, DrawList::default()));

		let saved_clip = self.clip;
		let saved_bounds = self.region_bounds;
		let saved_layout = self.layout.clone();
		let saved_seed = self.id_seed;
		let saved_channels = std::mem::take(&mut self.channel_stack);
		let saved_win_id = self.current_window_id;
		let saved_win_z = self.current_window_z;
		let saved_win_draw = self.active_window_draw;
		let saved_no_mouse = self.current_window_no_mouse;

		self.current_window_id = Some(id);
		self.current_window_z = z_order;
		self.active_window_draw = Some(draw_idx);
		self.current_window_no_mouse = flags.contains(WindowFlags::NO_MOUSE_INPUTS);
		self.id_seed = id;
		self.push_focus_scope(id);

		let display_rect = self.display_rect();
		self.clip = display_rect;

		let is_focused = self.context.windows.focused_window == Some(id);
		let mut pos = self.context.windows.windows[&id].pos;
		let mut size = self.context.windows.windows[&id].size;
		let mut collapsed = self.context.windows.windows[&id].collapsed;

		// Title bar: collapse arrow, drag-to-move, optional close button.
		if title_h > 0.0 {
			let title_rect = Rect::new(pos, [pos[0] + size[0], pos[1] + title_h]);
			let title_bg = if is_focused {
				style.colors.title_bg_active
			} else {
				style.colors.title_bg
			};
			self.rect_filled_rounded(
				title_rect,
				title_bg,
				style.window_rounding,
				RoundCorners::TOP,
				font.white,
			);

			let mut text_x0 = title_rect.min[0] + style.frame_padding[0];
			if !flags.contains(WindowFlags::NO_COLLAPSE) {
				let btn_rect = Rect::new(
					[title_rect.min[0] + 2.0, title_rect.min[1] + 2.0],
					[title_rect.min[0] + title_h - 2.0, title_rect.max[1] - 2.0],
				);
				let cid = self.id("##collapse");
				let c_content = self.nav_item(cid, btn_rect, false);
				let c_beh = self.button_behavior(cid, btn_rect, c_content, button_flags::NO_NAV_FOCUS);
				if c_beh.pressed {
					collapsed = !collapsed;
				}
				let asz = font_size * 0.7;
				self.arrow(
					[
						btn_rect.min[0] + (btn_rect.width() - asz) * 0.5,
						btn_rect.min[1] + (btn_rect.height() - asz) * 0.5,
					],
					asz,
					style.colors.text,
					if collapsed { Dir::Right } else { Dir::Down },
					font.white,
				);
				text_x0 = btn_rect.max[0] + 4.0;
			}

			let mut text_x1 = title_rect.max[0] - style.frame_padding[0];
			if let Some(is_open) = open {
				let close_rect = Rect::new(
					[title_rect.max[0] - title_h + 2.0, title_rect.min[1] + 2.0],
					[title_rect.max[0] - 2.0, title_rect.max[1] - 2.0],
				);
				let xid = self.id("##close");
				let x_content = self.nav_item(xid, close_rect, false);
				let x_beh = self.button_behavior(xid, close_rect, x_content, button_flags::NO_NAV_FOCUS);
				if x_beh.hovered || x_beh.held {
					self.filled_rect(
						close_rect,
						font.white,
						if x_beh.held {
							style.colors.button_active
						} else {
							style.colors.button_hovered
						},
					);
				}
				self.label(
					"x",
					font,
					font_size,
					close_rect,
					[0.5, 0.5],
					style.colors.text,
				);
				if x_beh.pressed {
					*is_open = false;
				}
				text_x1 = close_rect.min[0] - 4.0;
			}

			// Title bar move drag (uses AllowOverlap so collapse/close buttons win).
			if !flags.contains(WindowFlags::NO_MOVE) {
				let move_rect = Rect::new(
					[text_x0, title_rect.min[1]],
					[text_x1.max(text_x0), title_rect.max[1]],
				);
				let mid = self.id("##move");
				let was_active = self.context.active == Some(mid);
				let m_beh = self.button_behavior(
					mid,
					move_rect,
					move_rect,
					button_flags::PRESSED_ON_CLICK | button_flags::NO_NAV_FOCUS,
				);
				if m_beh.held {
					if !was_active && let Some(w) = self.context.windows.windows.get_mut(&id) {
						w.move_offset = [pointer[0] - pos[0], pointer[1] - pos[1]];
					}
					let off = self.context.windows.windows[&id].move_offset;
					pos = [(pointer[0] - off[0]).round(), (pointer[1] - off[1]).round()];
					if let Some(w) = self.context.windows.windows.get_mut(&id) {
						w.pos = pos;
					}
				}
			}

			let label_rect = Rect::new(
				[text_x0, title_rect.min[1]],
				[text_x1.max(text_x0), title_rect.max[1]],
			);
			self.label_ellipsis(
				visible_label(name),
				font,
				font_size,
				label_rect,
				[0.0, 0.5],
				style.colors.text,
			);
		}

		let outer = Rect::new(
			pos,
			[
				pos[0] + size[0],
				pos[1] + if collapsed { title_h } else { size[1] },
			],
		);

		let mut submitted = false;
		if !collapsed {
			let body_rect = Rect::new(
				[pos[0], pos[1] + title_h],
				[pos[0] + size[0], pos[1] + size[1]],
			);
			if !flags.contains(WindowFlags::NO_BACKGROUND) {
				self.rect_filled_rounded(
					body_rect,
					style.colors.window_bg,
					style.window_rounding,
					if title_h > 0.0 {
						RoundCorners::BOTTOM
					} else {
						RoundCorners::ALL
					},
					font.white,
				);
			}

			let inner_min = [body_rect.min[0] + pad[0], body_rect.min[1] + pad[1]];
			let inner_max = [
				(body_rect.max[0] - pad[0]).max(inner_min[0]),
				(body_rect.max[1] - pad[1]).max(inner_min[1]),
			];
			let inner_rect = Rect::new(inner_min, inner_max);
			self.clip = display_rect
				.intersection(inner_rect)
				.unwrap_or(super::EMPTY_CLIP);
			self.region_bounds = inner_rect;
			let mut body_layout = super::Layout::new(inner_min, (inner_rect.width() * 0.65).trunc());
			body_layout.font_size = font_size;
			body_layout.spacing = style.item_spacing;
			self.layout = body_layout;

			submit(self);
			submitted = true;

			let content_w = (self.layout.max[0] - inner_min[0]).max(0.0);
			let content_h = (self.layout.max[1] - inner_min[1]).max(0.0);
			if let Some(w) = self.context.windows.windows.get_mut(&id) {
				w.content_size = [content_w, content_h];
			}

			// Bottom-right resize grip.
			if !flags.contains(WindowFlags::NO_RESIZE) && !flags.contains(WindowFlags::ALWAYS_AUTO_RESIZE)
			{
				let grip_sz = 14.0;
				let grip_rect = Rect::new([outer.max[0] - grip_sz, outer.max[1] - grip_sz], outer.max);
				self.clip = display_rect;
				let rid = self.id("##resize");
				let was_active = self.context.active == Some(rid);
				let r_beh = self.button_behavior(
					rid,
					grip_rect,
					grip_rect,
					button_flags::PRESSED_ON_CLICK | button_flags::NO_NAV_FOCUS,
				);
				if r_beh.hovered || r_beh.held {
					self.set_mouse_cursor(MouseCursor::ResizeEW);
				}
				if r_beh.held {
					if !was_active && let Some(w) = self.context.windows.windows.get_mut(&id) {
						w.resize_offset = [outer.max[0] - pointer[0], outer.max[1] - pointer[1]];
					}
					let off = self.context.windows.windows[&id].resize_offset;
					size = [
						(pointer[0] + off[0] - pos[0]).round().max(MIN_WINDOW_W),
						(pointer[1] + off[1] - pos[1]).round().max(MIN_WINDOW_H),
					];
				}
				let grip_col = if r_beh.held {
					style.colors.separator_active
				} else if r_beh.hovered {
					style.colors.separator_hovered
				} else {
					style.colors.border
				};
				self.convex_poly_filled(
					&[
						[outer.max[0], outer.max[1] - grip_sz * 0.7],
						[outer.max[0], outer.max[1]],
						[outer.max[0] - grip_sz * 0.7, outer.max[1]],
					],
					grip_col,
					font.white,
				);
			}
		}

		// Outer window border.
		if !flags.contains(WindowFlags::NO_BACKGROUND) && style.window_border_size > 0.0 {
			self.clip = display_rect;
			self.rect_stroke(
				outer,
				style.colors.border,
				style.window_rounding,
				RoundCorners::ALL,
				style.window_border_size,
				font.white,
			);
		}

		// Commit updated geometry and record occlusion rect for next frame.
		if let Some(w) = self.context.windows.windows.get_mut(&id) {
			w.pos = pos;
			w.size = size;
			w.collapsed = collapsed;
		}
		if !flags.contains(WindowFlags::NO_MOUSE_INPUTS) {
			self.context.windows.curr_rects.push((id, z_order, outer));
		}

		self.pop_focus_scope();
		self.channel_stack = saved_channels;
		self.clip = saved_clip;
		self.region_bounds = saved_bounds;
		self.layout = saved_layout;
		self.id_seed = saved_seed;
		self.current_window_id = saved_win_id;
		self.current_window_z = saved_win_z;
		self.active_window_draw = saved_win_draw;
		self.current_window_no_mouse = saved_no_mouse;
		submitted
	}
}
