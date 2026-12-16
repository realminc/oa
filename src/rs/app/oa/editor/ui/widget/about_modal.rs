//! Simple About window inspired by ALM Studio's About dialog.
//!
//! Rendered inside its own normal undocked, closable OS window: displays the
//! Realm `[R]` logo badge, application name, crate version, and a centered
//! `OK` button.

use oa::{
	InputEvent, InputEventKind, Key, Result,
	ui::{
		PixelRect, Ui,
		imgui::{
			BakedFont, Context, Display, MouseButton, Rect, RoundCorners, Style, draw_realm_logo,
			hex_rgba, mouse_button,
		},
	},
};

pub(in crate::editor) struct AboutModal {
	context: Context,
	font: Option<BakedFont>,
	title_font: Option<BakedFont>,
	owns_press: bool,
	close_requested: bool,
}

impl AboutModal {
	pub(in crate::editor) fn new() -> Self {
		Self {
			context: Context::new("EditorAboutWindow"),
			font: None,
			title_font: None,
			owns_press: false,
			close_requested: false,
		}
	}

	pub(in crate::editor) fn reset(&mut self) {
		self.owns_press = false;
		self.close_requested = false;
		self.context.cancel_pointer();
	}

	pub(in crate::editor) fn take_close_requested(&mut self) -> bool {
		std::mem::take(&mut self.close_requested)
	}

	pub(in crate::editor) fn handle_event(&mut self, event: &InputEvent, permit_start: bool) -> bool {
		match event.kind {
			InputEventKind::WindowBlur => {
				self.context.cancel_pointer();
				self.owns_press = false;
				false
			}
			InputEventKind::KeyDown
				if matches!(event.key, Key::Escape | Key::Return) && !event.key_repeat =>
			{
				self.close_requested = true;
				true
			}
			InputEventKind::MouseMove => {
				self
					.context
					.pointer_position([event.mouse_x, event.mouse_y]);
				self.owns_press
			}
			InputEventKind::MouseDown if permit_start => {
				if let Some(btn) = mouse_button(event.button) {
					self
						.context
						.pointer_position([event.mouse_x, event.mouse_y]);
					self.context.mouse_button(btn, true);
					if btn == MouseButton::Left {
						self.owns_press = true;
					}
				}
				true
			}
			InputEventKind::MouseUp if self.owns_press => {
				if let Some(btn) = mouse_button(event.button) {
					self
						.context
						.pointer_position([event.mouse_x, event.mouse_y]);
					self.context.mouse_button(btn, false);
					if btn == MouseButton::Left {
						self.owns_press = false;
					}
				}
				true
			}
			_ => false,
		}
	}

	pub(in crate::editor) fn draw(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		if rect.w == 0 || rect.h == 0 {
			return Ok(());
		}
		let Some([compose_w, compose_h]) = ui.compose_extent() else {
			return Ok(());
		};
		let scale = ui.content_scale().max(0.5);
		let font_size = (13.0 * scale).round().max(9.0);
		let title_size = (18.0 * scale).round().max(12.0);
		let font_owner = ui.imgui_font(&mut self.font, font_size)?;
		let title_owner = ui.imgui_font(&mut self.title_font, title_size)?;
		let font = font_owner.font();
		let title_font = title_owner.font();
		let style = Style::dark_modern().scaled(scale);
		self.context.set_font_size(font_size);
		self.context.set_style(style.clone());

		let display = Display {
			origin: [0.0; 2],
			size: [compose_w as f32, compose_h as f32],
			framebuffer_scale: [1.0; 2],
		};
		let body = Rect::new(
			[rect.x as f32, rect.y as f32],
			[rect.x as f32 + rect.w as f32, rect.y as f32 + rect.h as f32],
		);
		let mut frame = self.context.frame(display, body);

		// Solid Dark Modern window background.
		frame.filled_rect(body, font.white_texel(), hex_rgba(0x1F1F_1FFF));

		let w = body.width();
		let h = body.height();
		let footer_h = (56.0 * scale).round().min((h * 0.35).max(36.0 * scale));
		let div_y = (body.max()[1] - footer_h).round();
		let content_h = (div_y - body.min()[1]).max(1.0);

		// Vertically center logo + title + version above the footer divider.
		let logo_side = (52.0 * scale).round();
		let gap_logo_title = (12.0 * scale).round();
		let title_h = (title_size + 4.0 * scale).round();
		let gap_title_ver = (4.0 * scale).round();
		let ver_h = (font_size + 4.0 * scale).round();
		let block_h = logo_side + gap_logo_title + title_h + gap_title_ver + ver_h;
		let top_y = (body.min()[1] + ((content_h - block_h) * 0.5).max(8.0 * scale)).round();

		// Centered Realm `[R]` icon logo.
		let logo_x = body.min()[0] + ((w - logo_side) * 0.5).round();
		let logo_slot = Rect::new([logo_x, top_y], [logo_x + logo_side, top_y + logo_side]);
		draw_realm_logo(&mut frame, logo_slot, scale, font.white_texel());

		// Centered title: "OA Editor".
		let title_y = logo_slot.max()[1] + gap_logo_title;
		let title_rect = Rect::new(
			[body.min()[0] + 16.0 * scale, title_y],
			[body.max()[0] - 16.0 * scale, title_y + title_h],
		);
		frame.label(
			"OA Editor",
			title_font,
			title_size,
			title_rect,
			[0.5, 0.5],
			style.colors.text,
		);

		// Centered version line.
		let ver_y = title_rect.max()[1] + gap_title_ver;
		let ver_rect = Rect::new(
			[body.min()[0] + 16.0 * scale, ver_y],
			[body.max()[0] - 16.0 * scale, ver_y + ver_h],
		);
		let version_text = format!("Version {}", env!("CARGO_PKG_VERSION"));
		frame.label(
			&version_text,
			font,
			font_size,
			ver_rect,
			[0.5, 0.5],
			style.colors.text_disabled,
		);

		// Subtle divider above the centered OK button.
		frame.filled_rect(
			Rect::new(
				[body.min()[0], div_y],
				[body.max()[0], div_y + (1.0 * scale).max(1.0)],
			),
			font.white_texel(),
			style.colors.border,
		);

		// Centered OK button.
		let btn_w = (96.0 * scale).round().min((w - 32.0 * scale).max(48.0));
		let btn_h = (30.0 * scale).round();
		let btn_x = body.min()[0] + ((w - btn_w) * 0.5).round();
		let btn_y = div_y + ((footer_h - btn_h) * 0.5).round();
		let btn_rect = Rect::new([btn_x, btn_y], [btn_x + btn_w, btn_y + btn_h]);
		let pressed = frame.button("##about_ok", btn_rect, font.white_texel(), [0, 0, 0]);
		let hovered = frame.is_item_hovered();
		let active = frame.is_item_active();
		let btn_bg = if active {
			style.colors.button_active
		} else if hovered {
			style.colors.button_hovered
		} else {
			style.colors.button
		};
		frame.rect_filled_rounded(
			btn_rect,
			btn_bg,
			(6.0 * scale).round(),
			RoundCorners::ALL,
			font.white_texel(),
		);
		frame.rect_stroke(
			btn_rect,
			style.colors.border,
			(6.0 * scale).round(),
			RoundCorners::ALL,
			1.0,
			font.white_texel(),
		);
		frame.label(
			"OK",
			font,
			font_size,
			btn_rect,
			[0.5, 0.5],
			style.colors.text,
		);

		ui.draw_imgui(frame, |id| {
			font_owner.resolve(id).or_else(|| title_owner.resolve(id))
		})?;
		if pressed {
			self.close_requested = true;
		}
		Ok(())
	}
}
