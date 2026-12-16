//! Tab bar widget from Dear ImGui v1.93.1-docking (144727f) with Dark Modern
//! top active-tab accent overline.
//!
//! imgui_widgets.cpp: BeginTabBar, EndTabBar, TabItemEx.

use super::super::{Font, Frame, MouseButton, Rect, RoundCorners, visible_label};

/// Bitflags mirroring `ImGuiTabBarFlags`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TabBarFlags(pub(crate) u32);

#[allow(dead_code)]
impl TabBarFlags {
	pub const NONE: Self = Self(0);
	/// Dock pane tab strip: gives tabs a readable minimum width and shrinks
	/// gracefully when the strip narrows.
	pub(crate) const DOCK_TABS: Self = Self(1 << 0);
}

/// Interaction and geometry metadata returned by [`Frame::tab_item_ex`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TabItemResponse {
	pub(crate) selected: bool,
	pub(crate) rect: Rect,
	pub(crate) hovered: bool,
	pub(crate) held: bool,
	pub(crate) pressed: bool,
	pub(crate) closed: bool,
	pub(crate) right_clicked: bool,
}

pub(in super::super) struct ActiveTabBar {
	bar_id: u32,
	flags: TabBarFlags,
	selected_id: u32,
	first_tab_id: u32,
	next_x: f32,
	bar_rect: Rect,
	min_tab_width: f32,
}

impl Frame<'_> {
	/// Begin a Dark Modern tab strip. Selected tab is persisted in `Storage`
	/// keyed by the tab bar's scoped ID.
	/// Donor: `imgui_widgets.cpp::BeginTabBar` / `EndTabBar`.
	#[allow(dead_code)]
	pub fn with_tab_bar<T>(
		&mut self,
		label: &str,
		flags: TabBarFlags,
		font: &Font,
		size: f32,
		submit: impl FnOnce(&mut Self) -> T,
	) -> T {
		let bar_id = self.id(label);
		let style = self.context.style.clone();
		let h = size + style.frame_padding[1] * 2.0 + 2.0;
		let avail_w = self.content_region_avail()[0].max(1.0);
		let bar_rect = self.item_rect([avail_w, h]);
		let min_tab_width = if flags.0 & TabBarFlags::DOCK_TABS.0 != 0 {
			(88.0 * (size / 13.0).max(0.75)).round()
		} else {
			0.0
		};
		self.with_tab_bar_in_rect(bar_id, bar_rect, flags, min_tab_width, font, submit)
	}

	/// Begin a Dark Modern tab strip strictly inside `bar_rect`, used by dock
	/// panes so the strip height and bounds match the leaf layout exactly.
	pub(crate) fn with_tab_bar_rect<T>(
		&mut self,
		label: &str,
		bar_rect: Rect,
		flags: TabBarFlags,
		min_tab_width: f32,
		font: &Font,
		submit: impl FnOnce(&mut Self) -> T,
	) -> T {
		let bar_id = self.id(label);
		self.with_tab_bar_in_rect(bar_id, bar_rect, flags, min_tab_width, font, submit)
	}

	fn with_tab_bar_in_rect<T>(
		&mut self,
		bar_id: u32,
		bar_rect: Rect,
		flags: TabBarFlags,
		min_tab_width: f32,
		font: &Font,
		submit: impl FnOnce(&mut Self) -> T,
	) -> T {
		let style = self.context.style.clone();
		// Tab strip background + bottom separator line.
		self.filled_rect(bar_rect, font.white, style.colors.tab);
		self.filled_rect(
			Rect::new([bar_rect.min[0], bar_rect.max[1] - 1.0], bar_rect.max),
			font.white,
			style.colors.border,
		);

		let selected_id = self.context.storage_u32(bar_id, 0);
		let prev_bar = self.active_tab_bar.replace(ActiveTabBar {
			bar_id,
			flags,
			selected_id,
			first_tab_id: 0,
			next_x: bar_rect.min[0],
			bar_rect,
			min_tab_width,
		});

		let out = submit(self);

		let finished = self.active_tab_bar.take().expect("active tab bar present");
		if finished.selected_id == 0 && finished.first_tab_id != 0 {
			self
				.context
				.set_storage_u32(finished.bar_id, finished.first_tab_id);
		}
		self.active_tab_bar = prev_bar;
		out
	}

	/// Submit one tab inside `with_tab_bar`. Draws the Dark Modern blue active
	/// overline (`#0078D4`) strictly above the active tab label.
	/// Returns `true` if this tab is currently selected.
	#[allow(dead_code)]
	pub fn tab_item(&mut self, label: &str, open: Option<&mut bool>, font: &Font, size: f32) -> bool {
		self
			.tab_item_ex(label, open, None, true, font, size)
			.selected
	}

	/// Extended tab item returning full slot rect, hover/hold/press, and
	/// supporting caller-owned selection (`external_selected`) and disabled tabs.
	pub(crate) fn tab_item_ex(
		&mut self,
		label: &str,
		open: Option<&mut bool>,
		external_selected: Option<bool>,
		enabled: bool,
		font: &Font,
		size: f32,
	) -> TabItemResponse {
		if let Some(ref is_open) = open
			&& !**is_open
		{
			return TabItemResponse::default();
		}
		let tab_id = self.id(label);
		let text = visible_label(label);
		let style = self.context.style.clone();
		let pad_x = style.frame_padding[0] + 4.0;
		let close_sz = if open.is_some() { size * 0.85 } else { 0.0 };
		let close_gap = if open.is_some() {
			style.item_inner_spacing[0]
		} else {
			0.0
		};
		let text_w = font.line_width(text, size);
		let natural_w = (pad_x * 2.0 + text_w + close_gap + close_sz).ceil();

		let (rect, bar_id, mut is_selected) = {
			let Some(bar) = self.active_tab_bar.as_mut() else {
				return TabItemResponse::default();
			};
			if bar.first_tab_id == 0 {
				bar.first_tab_id = tab_id;
			}
			let effective_selected = if let Some(ext) = external_selected {
				if ext {
					bar.selected_id = tab_id;
				}
				ext
			} else {
				let id = if bar.selected_id == 0 {
					bar.first_tab_id
				} else {
					bar.selected_id
				};
				id == tab_id
			};
			let avail_x = (bar.bar_rect.max[0] - bar.next_x).max(0.0);
			let desired_w = if bar.flags.0 & TabBarFlags::DOCK_TABS.0 != 0 {
				natural_w
					.max(bar.min_tab_width)
					.min(bar.bar_rect.width().max(1.0))
			} else {
				natural_w
			};
			let w = desired_w.min(avail_x);
			let rect = Rect::new(
				[bar.next_x, bar.bar_rect.min[1]],
				[bar.next_x + w, bar.bar_rect.max[1]],
			);
			bar.next_x = rect.max[0] + 1.0;
			(rect, bar.bar_id, effective_selected)
		};
		if rect.width() <= 1.0 {
			return TabItemResponse {
				selected: is_selected,
				rect,
				..TabItemResponse::default()
			};
		}

		// Optional close button hit rect.
		let close_rect = open.as_ref().map(|_| {
			let cx = rect.max[0] - pad_x * 0.6 - close_sz;
			let cy = rect.min[1] + (rect.height() - close_sz) * 0.5;
			Rect::new([cx, cy], [cx + close_sz, cy + close_sz])
		});

		let mut close_hovered = false;
		let mut closed = false;
		if let (Some(is_open), Some(crect)) = (open, close_rect) {
			let close_id = self.id(&format!("{label}##close"));
			let c_content = self.nav_item(close_id, crect, false);
			let c_beh = self.button_behavior(close_id, crect, c_content, 0);
			close_hovered = c_beh.hovered;
			if c_beh.pressed {
				*is_open = false;
				closed = true;
			}
		}

		let content = self.nav_item(tab_id, rect, false);
		let behavior = self.button_behavior(tab_id, rect, content, 0);
		let activated = behavior.pressed && !close_hovered;
		if activated {
			is_selected = true;
			self.context.set_storage_u32(bar_id, tab_id);
			if let Some(bar) = self.active_tab_bar.as_mut() {
				bar.selected_id = tab_id;
			}
		}
		self.record_item_status(tab_id, rect, behavior.hovered, activated);

		let bg = if is_selected {
			style.colors.tab_selected
		} else if behavior.hovered {
			style.colors.tab_hovered
		} else {
			style.colors.tab
		};
		self.rect_filled_rounded(rect, bg, style.tab_rounding, RoundCorners::TOP, font.white);

		// Dark Modern blue active-tab overline strictly above the active tab label.
		if is_selected {
			let line_h = style.tab_bar_overline_size;
			self.filled_rect(
				Rect::new(rect.min, [rect.max[0], rect.min[1] + line_h]),
				font.white,
				style.colors.tab_selected_overline,
			);
		}

		let text_max_x = close_rect
			.map_or(rect.max[0] - pad_x, |cr| cr.min[0] - close_gap)
			.max(rect.min[0] + pad_x);
		let text_rect = Rect::new(
			[rect.min[0] + pad_x, rect.min[1]],
			[text_max_x, rect.max[1]],
		);
		let text_col = if !enabled {
			style.colors.text_disabled
		} else if is_selected || behavior.hovered {
			style.colors.text
		} else {
			style.colors.text_disabled
		};
		self.label_ellipsis(text, font, size, text_rect, [0.0, 0.5], text_col);

		if let Some(crect) = close_rect {
			if close_hovered {
				self.circle_filled(
					crect.center(),
					close_sz * 0.55,
					style.colors.button_hovered,
					12,
					font.white,
				);
			}
			let p = close_sz * 0.25;
			let x0 = crect.min[0] + p;
			let y0 = crect.min[1] + p;
			let x1 = crect.max[0] - p;
			let y1 = crect.max[1] - p;
			let c_col = if close_hovered {
				style.colors.text
			} else {
				style.colors.text_disabled
			};
			self.line([x0, y0], [x1, y1], c_col, 1.25, font.white);
			self.line([x1, y0], [x0, y1], c_col, 1.25, font.white);
		}
		let right_clicked =
			behavior.hovered && !close_hovered && self.is_mouse_released(MouseButton::Right);
		TabItemResponse {
			selected: is_selected,
			rect,
			hovered: behavior.hovered && !close_hovered,
			held: behavior.held && !close_hovered,
			pressed: activated,
			closed,
			right_clicked,
		}
	}
}
