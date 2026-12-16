//! OA's native ImGui client-side title bar with caller-supplied menus.

use super::{ImguiFont, Ui, UiIcon, imgui::mouse_button};
use crate::{
	InputEvent, InputEventKind, Key as InputKey, Result,
	imgui::{
		Context, Display, Font, Frame, Key as ImguiKey, MouseCapture, Rect, RoundCorners, Style,
		hex_rgba,
	},
	runtime::{SdlWindow, window_decoration as metrics},
};

#[cfg(test)]
#[path = "../../../../test/rs/lib/render/title_bar_unit.rs"]
mod tests;

/// Actions returned by [`TitleBar::render_panel`] for a detached panel window.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PanelBarAction {
	pub(crate) keep_open: bool,
	pub(crate) dock: bool,
}

pub(crate) struct TitleBar {
	context: Context,
	font: Option<ImguiFont>,
	icons: Option<ImguiFont>,
	pointer_capture: MouseCapture<()>,
}

impl TitleBar {
	pub(crate) fn new() -> Self {
		Self {
			context: Context::new("WindowChrome"),
			font: None,
			icons: None,
			pointer_capture: MouseCapture::new(),
		}
	}

	pub(crate) fn has_open_menu(&self) -> bool {
		self.context.has_open_popup()
	}

	pub(crate) fn cancel(&mut self) {
		self.context.cancel_pointer();
		self.pointer_capture.clear();
	}

	/// Feed pointer/key events to the chrome and return `true` when the titlebar
	/// or an open menu popup owns the gesture (preventing click bleed-through).
	pub(crate) fn handle_event(&mut self, event: &InputEvent, scale: f32) -> bool {
		let bar_h = metrics::TITLE_HEIGHT as f32 * scale;
		let in_bar = event.mouse_y < bar_h;
		let menu_open = self.context.has_open_popup();
		let owns_pointer = self.pointer_capture.owner().is_some();
		match event.kind {
			InputEventKind::WindowBlur => {
				self.cancel();
				false
			}
			InputEventKind::KeyDown if menu_open && event.key == InputKey::Escape => {
				self.context.key_event(ImguiKey::Escape, true);
				true
			}
			InputEventKind::KeyUp if event.key == InputKey::Escape => {
				self.context.key_event(ImguiKey::Escape, false);
				false
			}
			InputEventKind::MouseMove if in_bar || menu_open || owns_pointer => {
				self
					.context
					.pointer_position([event.mouse_x, event.mouse_y]);
				menu_open || owns_pointer
			}
			InputEventKind::MouseDown if in_bar || menu_open || owns_pointer => {
				if let Some(btn) = mouse_button(event.button) {
					self.pointer_capture.press(btn, Some(()));
					self
						.context
						.pointer_position([event.mouse_x, event.mouse_y]);
					self.context.mouse_button(btn, true);
				}
				true
			}
			InputEventKind::MouseUp => {
				let Some(btn) = mouse_button(event.button) else {
					return false;
				};
				// Do not take the release from a gesture that started in the content.
				if !self.pointer_capture.release(btn) {
					return false;
				}
				self
					.context
					.pointer_position([event.mouse_x, event.mouse_y]);
				self.context.mouse_button(btn, false);
				true
			}
			InputEventKind::MouseScroll if in_bar || menu_open || owns_pointer => {
				self
					.context
					.pointer_position([event.mouse_x, event.mouse_y]);
				self.context.mouse_wheel([event.scroll_x, event.scroll_y]);
				true
			}
			_ => false,
		}
	}

	/// Draw the client frame. The menu callback or close button may end the session.
	pub(crate) fn render(
		&mut self,
		ui: &mut Ui<'_>,
		window: &SdlWindow,
		extent: [u32; 2],
		scale: [f32; 2],
		menu: impl FnOnce(&mut Frame<'_>, &Font, f32) -> Result<bool>,
	) -> Result<bool> {
		if !window.client_frame {
			return Ok(true);
		}
		let [w, h] = extent;
		if w == 0 || h == 0 {
			return Ok(true);
		}
		let avg_scale = ((scale[0] + scale[1]) * 0.5).max(0.5);
		let px = |value: i32| (value as f32 * scale[0]).round().max(1.0);
		let size = px(metrics::BUTTON_SIZE);
		let y = (metrics::OUTER_MARGIN as f32 * scale[1]).round().max(1.0);
		let inset = px(metrics::OUTER_MARGIN);
		let spacing_ctrl = px(metrics::CONTROL_SPACING);
		let menu_spacing = px(metrics::MENU_SPACING);
		let close_x = w as f32 - inset - size;
		let maximize_x = close_x - spacing_ctrl - size;
		let minimize_x = maximize_x - spacing_ctrl - size;
		let fullscreen_x = minimize_x - menu_spacing - size;
		let fullscreen = window.window.fullscreen_state() != sdl3::video::FullscreenType::Off;
		let maximized = window.window.is_maximized();

		let font_size = (13.0 * avg_scale).round().max(9.0);
		let icon_size = (11.0 * avg_scale).round().max(8.0);
		let fs_icon_size = (12.5 * avg_scale).round().max(9.0);
		let font_owner = ui.imgui_font(&mut self.font, font_size)?;
		let icon_owner = ui.imgui_icons(&mut self.icons, fs_icon_size)?;
		let font = &font_owner.font;
		let icons = &icon_owner.font;
		let style = Style::dark_modern().scaled(avg_scale);
		self.context.set_font_size(font_size);
		self.context.set_style(style.clone());

		let display = Display {
			origin: [0.0; 2],
			size: [w as f32, h as f32],
			framebuffer_scale: [1.0; 2],
		};
		let full_clip = Rect::new([0.0; 2], [w as f32, h as f32]);
		let mut frame = self.context.frame(display, full_clip);

		// Compact circular-hover window chrome buttons (`5px` logical inset inside
		// the `34×34` hit rect -> `24×24` pill) with ink-bounds-centered Lucide icons.
		let hover_inset = (5.0 * avg_scale).round();
		let icon_btn = |frame: &mut Frame<'_>,
		                id: &str,
		                rect: Rect,
		                icon: UiIcon,
		                isize: f32,
		                hover_col: u32,
		                tooltip: &str|
		 -> bool {
			let pressed = frame.button(id, rect, font.white, [0, 0, 0]);
			let hovered = frame.is_item_hovered();
			let active = frame.is_item_active();
			if hovered || active {
				let bg = if active {
					style.colors.button_active
				} else {
					hover_col
				};
				let radius = ((rect.width() - hover_inset * 2.0) * 0.5).max(rect.width() * 0.30);
				frame.circle_filled(rect.center(), radius, bg, 20, font.white);
			}
			if let Some(ch) = char::from_u32(icon.codepoint()) {
				let fg = if hovered || active {
					hex_rgba(0xFFFF_FFFF)
				} else {
					style.colors.text
				};
				frame.icon_centered(ch, icons, isize, rect, fg);
			}
			frame.set_item_tooltip(tooltip, font, font_size);
			pressed
		};

		// Left-side Realm `[R]` brand mark (`realm-app-dark.svg`).
		let brand_slot = Rect::new([inset, y], [inset + size, y + size]);
		let badge_side = (30.0 * avg_scale).round().min(size);
		let [bcx, bcy] = brand_slot.center();
		let badge_slot = Rect::new(
			[bcx - badge_side * 0.5, bcy - badge_side * 0.5],
			[bcx + badge_side * 0.5, bcy + badge_side * 0.5],
		);
		draw_realm_logo(&mut frame, badge_slot, avg_scale, font.white);

		// Menu bar sitting directly on the titlebar surface (no box-on-box).
		let strip_x = inset + size + menu_spacing;
		let strip_w = (fullscreen_x - menu_spacing - strip_x).max(0.0);
		let strip = Rect::new([strip_x, y], [strip_x + strip_w, y + size]);
		let mut running = frame.with_menu_bar(strip, |frame| menu(frame, font, font_size))?;
		let menu_end_px = frame.menu_bar_max_x();
		let menu_end_logical = if menu_end_px > 0.0 {
			(menu_end_px / scale[0]).ceil() as i32
		} else {
			0
		};
		window.set_menu_end_x(menu_end_logical);

		let fs_rect = Rect::new([fullscreen_x, y], [fullscreen_x + size, y + size]);
		if icon_btn(
			&mut frame,
			"##chrome_fullscreen",
			fs_rect,
			if fullscreen {
				UiIcon::ExitFullscreen
			} else {
				UiIcon::Fullscreen
			},
			fs_icon_size,
			style.colors.header_hovered,
			if fullscreen {
				"Exit fullscreen"
			} else {
				"Fullscreen"
			},
		) {
			window.toggle_fullscreen()?;
		}

		let min_rect = Rect::new([minimize_x, y], [minimize_x + size, y + size]);
		if icon_btn(
			&mut frame,
			"##chrome_minimize",
			min_rect,
			UiIcon::Minimize,
			icon_size,
			style.colors.header_hovered,
			"Minimize",
		) {
			window.minimize()?;
		}
		let max_rect = Rect::new([maximize_x, y], [maximize_x + size, y + size]);
		if icon_btn(
			&mut frame,
			"##chrome_maximize",
			max_rect,
			if maximized {
				UiIcon::Restore
			} else {
				UiIcon::Maximize
			},
			icon_size,
			style.colors.header_hovered,
			if maximized { "Restore" } else { "Maximize" },
		) {
			window.toggle_maximized()?;
		}
		let close_rect = Rect::new([close_x, y], [close_x + size, y + size]);
		if icon_btn(
			&mut frame,
			"##chrome_close",
			close_rect,
			UiIcon::Close,
			icon_size,
			hex_rgba(0xC42B_1CFF),
			"Close",
		) {
			running = false;
		}

		let draw_data = frame.finish();
		ui.imgui_draw(draw_data, |id| {
			if id == font_owner.font.white.texture {
				Some((&font_owner.texture, false))
			} else if id == icon_owner.font.white.texture {
				Some((&icon_owner.texture, false))
			} else {
				None
			}
		})?;
		Ok(running)
	}

	/// Draw a detached panel window's client-side title bar: Realm `[R]` logo,
	/// panel title, optional right-side `Dock` button, and `Minimize`/`Maximize`/`Close`.
	pub(crate) fn render_panel(
		&mut self,
		ui: &mut Ui<'_>,
		window: &SdlWindow,
		extent: [u32; 2],
		scale: [f32; 2],
		title: &str,
		dockable: bool,
	) -> Result<PanelBarAction> {
		let [w, h] = extent;
		if w == 0 || h == 0 {
			return Ok(PanelBarAction {
				keep_open: true,
				dock: false,
			});
		}
		if !window.client_frame && !dockable {
			return Ok(PanelBarAction {
				keep_open: true,
				dock: false,
			});
		}
		let avg_scale = ((scale[0] + scale[1]) * 0.5).max(0.5);
		let px = |value: i32| (value as f32 * scale[0]).round().max(1.0);
		let size = px(metrics::BUTTON_SIZE);
		let y = (metrics::OUTER_MARGIN as f32 * scale[1]).round().max(1.0);
		let inset = px(metrics::OUTER_MARGIN);
		let spacing_ctrl = px(metrics::CONTROL_SPACING);
		let menu_spacing = px(metrics::MENU_SPACING);
		let close_x = w as f32 - inset - size;
		let maximize_x = close_x - spacing_ctrl - size;
		let minimize_x = maximize_x - spacing_ctrl - size;
		let dock_x = if window.client_frame {
			minimize_x - menu_spacing - size
		} else {
			close_x
		};
		let maximized = window.window.is_maximized();
		window.set_menu_end_x(0);

		let font_size = (13.0 * avg_scale).round().max(9.0);
		let icon_size = (11.0 * avg_scale).round().max(8.0);
		let fs_icon_size = (12.5 * avg_scale).round().max(9.0);
		let font_owner = ui.imgui_font(&mut self.font, font_size)?;
		let icon_owner = ui.imgui_icons(&mut self.icons, fs_icon_size)?;
		let font = &font_owner.font;
		let icons = &icon_owner.font;
		let style = Style::dark_modern().scaled(avg_scale);
		self.context.set_font_size(font_size);
		self.context.set_style(style.clone());

		let display = Display {
			origin: [0.0; 2],
			size: [w as f32, h as f32],
			framebuffer_scale: [1.0; 2],
		};
		let full_clip = Rect::new([0.0; 2], [w as f32, h as f32]);
		let mut frame = self.context.frame(display, full_clip);

		// Title bar background strip so detached panels have a clean header.
		let bar_h = ((metrics::TITLE_HEIGHT as f32 + 1.0) * scale[1]).round();
		frame.filled_rect(
			Rect::new([0.0, 0.0], [w as f32, bar_h]),
			font.white,
			style.colors.title_bg_active,
		);
		frame.filled_rect(
			Rect::new([0.0, bar_h - 1.0], [w as f32, bar_h]),
			font.white,
			style.colors.border,
		);

		let brand_slot = Rect::new([inset, y], [inset + size, y + size]);
		let badge_side = (30.0 * avg_scale).round().min(size);
		let [bcx, bcy] = brand_slot.center();
		let badge_slot = Rect::new(
			[bcx - badge_side * 0.5, bcy - badge_side * 0.5],
			[bcx + badge_side * 0.5, bcy + badge_side * 0.5],
		);
		draw_realm_logo(&mut frame, badge_slot, avg_scale, font.white);

		let title_x = inset + size + menu_spacing;
		let right_edge = if dockable {
			dock_x
		} else if window.client_frame {
			minimize_x
		} else {
			w as f32 - inset
		};
		let title_max_x = (right_edge - menu_spacing).max(title_x);
		let title_rect = Rect::new([title_x, y], [title_max_x, y + size]);
		frame.label_ellipsis(
			title,
			font,
			font_size,
			title_rect,
			[0.0, 0.5],
			style.colors.text,
		);

		let hover_inset = (5.0 * avg_scale).round();
		let mut action = PanelBarAction {
			keep_open: true,
			dock: false,
		};

		// Dock-to-main-window button (occupies the 4th right-side control slot).
		if dockable {
			let dock_rect = Rect::new([dock_x, y], [dock_x + size, y + size]);
			let dock_pressed = frame.button("##panel_dock", dock_rect, font.white, [0, 0, 0]);
			let dock_hovered = frame.is_item_hovered();
			let dock_active = frame.is_item_active();
			if dock_hovered || dock_active {
				let bg = if dock_active {
					style.colors.button_active
				} else {
					style.colors.header_hovered
				};
				let radius = ((dock_rect.width() - hover_inset * 2.0) * 0.5).max(dock_rect.width() * 0.30);
				frame.circle_filled(dock_rect.center(), radius, bg, 20, font.white);
			}
			let dock_fg = if dock_hovered || dock_active {
				hex_rgba(0xFFFF_FFFF)
			} else {
				style.colors.text
			};
			draw_dock_icon(&mut frame, dock_rect, avg_scale, dock_fg, font.white);
			frame.set_item_tooltip("Dock to main window", font, font_size);
			if dock_pressed {
				action.dock = true;
			}
		}

		if window.client_frame {
			let icon_btn = |frame: &mut Frame<'_>,
			                id: &str,
			                rect: Rect,
			                icon: UiIcon,
			                isize: f32,
			                hover_col: u32,
			                tooltip: &str|
			 -> bool {
				let pressed = frame.button(id, rect, font.white, [0, 0, 0]);
				let hovered = frame.is_item_hovered();
				let active = frame.is_item_active();
				if hovered || active {
					let bg = if active {
						style.colors.button_active
					} else {
						hover_col
					};
					let radius = ((rect.width() - hover_inset * 2.0) * 0.5).max(rect.width() * 0.30);
					frame.circle_filled(rect.center(), radius, bg, 20, font.white);
				}
				if let Some(ch) = char::from_u32(icon.codepoint()) {
					let fg = if hovered || active {
						hex_rgba(0xFFFF_FFFF)
					} else {
						style.colors.text
					};
					frame.icon_centered(ch, icons, isize, rect, fg);
				}
				frame.set_item_tooltip(tooltip, font, font_size);
				pressed
			};

			let min_rect = Rect::new([minimize_x, y], [minimize_x + size, y + size]);
			if icon_btn(
				&mut frame,
				"##panel_minimize",
				min_rect,
				UiIcon::Minimize,
				icon_size,
				style.colors.header_hovered,
				"Minimize",
			) {
				window.minimize()?;
			}
			let max_rect = Rect::new([maximize_x, y], [maximize_x + size, y + size]);
			if icon_btn(
				&mut frame,
				"##panel_maximize",
				max_rect,
				if maximized {
					UiIcon::Restore
				} else {
					UiIcon::Maximize
				},
				icon_size,
				style.colors.header_hovered,
				if maximized { "Restore" } else { "Maximize" },
			) {
				window.toggle_maximized()?;
			}
			let close_rect = Rect::new([close_x, y], [close_x + size, y + size]);
			if icon_btn(
				&mut frame,
				"##panel_close",
				close_rect,
				UiIcon::Close,
				icon_size,
				hex_rgba(0xC42B_1CFF),
				"Close",
			) {
				action.keep_open = false;
			}
		}

		let draw_data = frame.finish();
		ui.imgui_draw(draw_data, |id| {
			if id == font_owner.font.white.texture {
				Some((&font_owner.texture, false))
			} else if id == icon_owner.font.white.texture {
				Some((&icon_owner.texture, false))
			} else {
				None
			}
		})?;
		Ok(action)
	}
}

/// Draw a crisp dock-to-window glyph centered inside `slot`.
fn draw_dock_icon(
	frame: &mut crate::imgui::Frame<'_>,
	slot: Rect,
	scale: f32,
	color: u32,
	white: crate::imgui::Texel,
) {
	let [cx, cy] = slot.center();
	let w = (13.0 * scale).round();
	let h = (11.0 * scale).round();
	let x0 = (cx - w * 0.5).round();
	let y0 = (cy - h * 0.5).round();
	let outer = Rect::new([x0, y0], [x0 + w, y0 + h]);
	let stroke = (1.3 * scale).max(1.0);
	frame.rect_stroke(
		outer,
		color,
		(2.0 * scale).round(),
		RoundCorners::ALL,
		stroke,
		white,
	);
	let bar_w = (4.0 * scale).round().max(2.0);
	frame.filled_rect(
		Rect::new(
			[outer.max[0] - bar_w - stroke, outer.min[1] + stroke],
			[outer.max[0] - stroke, outer.max[1] - stroke],
		),
		white,
		color,
	);
}

/// Draw the Realm `[R]` app mark (`@realminc/ui/public/logo/realm-app-dark.svg`)
/// centered inside `slot`: white rounded square (`rx = 96/512`) with the exact
/// dark `#0A0A0A` geometric `R` mark.
#[doc(hidden)]
pub fn draw_realm_logo(
	frame: &mut crate::imgui::Frame<'_>,
	slot: Rect,
	_scale: f32,
	white: crate::imgui::Texel,
) {
	let side = slot.width().min(slot.height()).round().max(1.0);
	let [cx, cy] = slot.center();
	let x0 = (cx - side * 0.5).round();
	let y0 = (cy - side * 0.5).round();
	let badge = Rect::new([x0, y0], [x0 + side, y0 + side]);
	let rounding = side * (96.0 / 512.0);
	frame.rect_filled_rounded(
		badge,
		hex_rgba(0xFFFF_FFFF),
		rounding,
		RoundCorners::ALL,
		white,
	);

	// Fit the exact `realm-app-dark.svg` R ribbon (309.4 × 308.0 in SVG space)
	// nearly edge-to-edge inside the badge with ~10% padding.
	let pad = (side * 0.10).round().max(1.0);
	let inner = (side - pad * 2.0).max(1.0);
	let map = |px: f32, py: f32| -> [f32; 2] {
		let u = (px - 12.0) / 130.0;
		let v = (py - 12.0) / 154.0;
		[x0 + pad + u * inner, y0 + pad + v * inner]
	};
	let ink = hex_rgba(0x0A0A_0AFF);
	let m_y = 44.0 + (35.0 / 130.0) * 122.0;
	let m_y_ov = 44.0 + (33.5 / 130.0) * 122.0;
	// Four strictly convex CW quads decomposing the two SVG subpaths with a
	// slight internal overlap along shared seams so AA fringes stay seamless.
	let quads: [[(f32, f32); 4]; 4] = [
		[(12.0, 12.0), (142.0, 12.0), (142.0, 44.0), (12.0, 44.0)],
		[(102.0, 42.0), (142.0, 42.0), (142.0, 74.0), (102.0, 106.16)],
		[(12.0, 44.0), (47.0, m_y), (47.0, 138.46), (12.0, 166.0)],
		[(45.5, m_y_ov), (142.0, 166.0), (94.0, 166.0), (45.5, 117.5)],
	];
	for quad in quads {
		let pts = quad.map(|(x, y)| map(x, y));
		frame.convex_poly_filled(&pts, ink, white);
	}
}
