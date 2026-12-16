//! Color swatch button, ColorEdit3/4, and HSV ColorPicker4 from
//! Dear ImGui v1.93.1-docking (144727f).
//!
//! imgui_widgets.cpp: ColorButton, ColorEdit4, ColorPicker4,
//! RenderColorRectWithAlphaCheckerboard.
//!
//! Color pickers open inside a bounds-clamped overlay popup (`with_popup_by_id`)
//! so they always render cleanly above neighboring sections and never bleed
//! clicks to underlying controls.

use super::super::super::style::{col_from_f32, col_u32, hsv_to_rgb, rgb_to_hsv};
use super::super::{ActiveSource, Font, Frame, Rect, RoundCorners, SliderFlags, visible_label};

/// Bitflags mirroring `ImGuiColorEditFlags`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ColorEditFlags(pub(crate) u32);

#[allow(dead_code)]
impl ColorEditFlags {
	pub const NONE: Self = Self(0);
	pub const NO_ALPHA: Self = Self(1 << 1);
	pub const NO_PICKER: Self = Self(1 << 2);
	pub(crate) const NO_INPUTS: Self = Self(1 << 5);
	pub const NO_LABEL: Self = Self(1 << 7);

	pub(crate) const fn contains(self, other: Self) -> bool {
		(self.0 & other.0) == other.0
	}

	pub const fn or(self, other: Self) -> Self {
		Self(self.0 | other.0)
	}
}

impl Frame<'_> {
	/// Render a color swatch with checkerboard alpha preview behind translucent colors.
	/// Donor: `imgui_widgets.cpp::ImGui::ColorButton`.
	#[allow(dead_code)]
	pub fn color_button(
		&mut self,
		label: &str,
		rgba: [f32; 4],
		flags: ColorEditFlags,
		size_arg: [f32; 2],
		font: &Font,
	) -> bool {
		let id = self.id(label);
		let h = if size_arg[1] > 0.0 {
			size_arg[1]
		} else {
			self.frame_height()
		};
		let w = if size_arg[0] > 0.0 { size_arg[0] } else { h };
		let rect = self.item_rect([w, h]);
		let content = self.nav_item(id, rect, false);
		let behavior = self.button_behavior(id, rect, content, 0);
		self.record_item_status(id, rect, behavior.hovered, false);

		let style = self.context.style.clone();
		let show_alpha = !flags.contains(ColorEditFlags::NO_ALPHA) && rgba[3] < 0.999;
		if show_alpha {
			self.draw_checkerboard(rect, (h * 0.25).clamp(4.0, 8.0), font.white);
			// Left half opaque, right half with alpha (Dear ImGui AlphaPreviewHalf).
			let mid_x = ((rect.min[0] + rect.max[0]) * 0.5).trunc();
			let opaque = col_from_f32([rgba[0], rgba[1], rgba[2], 1.0]);
			let alpha_col = col_from_f32(rgba);
			self.rect_filled_rounded(
				Rect::new(rect.min, [mid_x, rect.max[1]]),
				opaque,
				style.frame_rounding,
				RoundCorners::LEFT,
				font.white,
			);
			self.rect_filled_rounded(
				Rect::new([mid_x, rect.min[1]], rect.max),
				alpha_col,
				style.frame_rounding,
				RoundCorners::RIGHT,
				font.white,
			);
		} else {
			let col = col_from_f32([rgba[0], rgba[1], rgba[2], 1.0]);
			self.rect_filled_rounded(
				rect,
				col,
				style.frame_rounding,
				RoundCorners::ALL,
				font.white,
			);
		}
		let border = if behavior.hovered {
			style.colors.nav_highlight
		} else {
			style.colors.border
		};
		self.rect_stroke(
			rect,
			border,
			style.frame_rounding,
			RoundCorners::ALL,
			1.0,
			font.white,
		);
		behavior.pressed
	}

	/// RGB color editor row: clickable swatch opening a bounds-clamped HSV picker
	/// popup above all neighboring sections, plus optional R/G/B drag channels.
	#[allow(dead_code)]
	pub fn color_edit3(
		&mut self,
		label: &str,
		rgb: &mut [f32; 3],
		flags: ColorEditFlags,
		font: &Font,
		size: f32,
	) -> bool {
		let mut rgba = [rgb[0], rgb[1], rgb[2], 1.0];
		let changed = self.color_edit4(
			label,
			&mut rgba,
			flags.or(ColorEditFlags::NO_ALPHA),
			font,
			size,
		);
		if changed {
			*rgb = [rgba[0], rgba[1], rgba[2]];
		}
		changed
	}

	/// RGBA color editor row with popup HSV `color_picker4`.
	/// Donor: `imgui_widgets.cpp::ImGui::ColorEdit4`.
	#[allow(dead_code)]
	pub fn color_edit4(
		&mut self,
		label: &str,
		rgba: &mut [f32; 4],
		flags: ColorEditFlags,
		font: &Font,
		size: f32,
	) -> bool {
		let style = self.context.style.clone();
		let h = size + style.frame_padding[1] * 2.0;
		let total_w = self.calc_item_width();
		let inner_x = style.item_inner_spacing[0];
		let no_alpha = flags.contains(ColorEditFlags::NO_ALPHA);
		let no_inputs = flags.contains(ColorEditFlags::NO_INPUTS);
		let no_picker = flags.contains(ColorEditFlags::NO_PICKER);
		let mut changed = false;

		self.with_id(label, |frame| {
			let swatch_w = if no_inputs { total_w } else { h };
			let pressed = frame.color_button("##swatch", *rgba, flags, [swatch_w, h], font);
			let swatch_rect = frame.last_status.rect;
			let popup_id = frame.id("##picker_popup");

			if pressed && !no_picker {
				if frame.context.open_popups.iter().any(|p| p.id == popup_id) {
					frame.context.open_popups.retain(|p| p.id != popup_id);
					frame.context.color_picker_ref = None;
				} else {
					frame.context.color_picker_ref = Some((popup_id, *rgba));
					frame.open_popup_by_id(popup_id, swatch_rect);
				}
			}

			if !no_inputs {
				let channels = if no_alpha { 3 } else { 4 };
				let inputs_w = (total_w - swatch_w - inner_x).max(32.0);
				frame.same_line(0.0, inner_x);
				frame.set_next_item_width(inputs_w);
				if frame.drag_f32_n(
					"##channels",
					&mut rgba[..channels],
					0.005,
					0.0,
					1.0,
					3,
					SliderFlags::ALWAYS_CLAMP,
					font,
					size,
				) {
					changed = true;
				}
			}

			if !flags.contains(ColorEditFlags::NO_LABEL) {
				let text = visible_label(label);
				if !text.is_empty() {
					frame.same_line(0.0, inner_x);
					let lw = font.line_width(text, size);
					let rect = frame.item_rect([lw, h]);
					frame.label(text, font, size, rect, [0.0, 0.5], style.colors.text);
				}
			}

			if !no_picker {
				let picker_w = 220.0;
				let picker_h = if no_alpha { 215.0 } else { 235.0 };
				if let Some(edited) =
					frame.with_popup_by_id(popup_id, [picker_w, picker_h], font, |frame| {
						frame.color_picker4("##picker", rgba, flags, font, size)
					}) {
					changed |= edited;
				}
			}
		});
		changed
	}

	/// Interactive HSV Saturation-Value square, Hue spectrum bar, optional Alpha
	/// bar, current/original swatches, and RGB/Hex controls.
	/// Donor: `imgui_widgets.cpp::ImGui::ColorPicker4`.
	#[allow(dead_code)]
	pub fn color_picker4(
		&mut self,
		label: &str,
		rgba: &mut [f32; 4],
		flags: ColorEditFlags,
		font: &Font,
		size: f32,
	) -> bool {
		let style = self.context.style.clone();
		let no_alpha = flags.contains(ColorEditFlags::NO_ALPHA);
		let inner_x = style.item_inner_spacing[0];
		let sv_sz = 152.0_f32;
		let bar_w = 18.0_f32;
		let mut changed = false;

		let [mut h, mut s, mut v] = rgb_to_hsv(rgba[0], rgba[1], rgba[2]);

		self.with_id(label, |frame| {
			// --- 1. 2D Saturation/Value square ---
			let sv_rect = frame.item_rect([sv_sz, sv_sz]);
			let sv_id = frame.id("##sv");
			frame.nav_item(sv_id, sv_rect, false);
			let sv_hov = frame.item_hoverable(sv_id, sv_rect, false);
			if sv_hov && frame.context.mouse_clicked[0] {
				frame
					.context
					.set_active(sv_id, ActiveSource::Mouse, 0, sv_rect.min);
			}
			if frame.context.active == Some(sv_id) {
				frame.context.active_seen = true;
				if !frame.context.mouse_down[0] {
					frame.context.clear_active(sv_id);
				} else {
					s = ((frame.context.position[0] - sv_rect.min[0]) / sv_rect.width()).clamp(0.0, 1.0);
					v =
						(1.0 - (frame.context.position[1] - sv_rect.min[1]) / sv_rect.height()).clamp(0.0, 1.0);
					let rgb = hsv_to_rgb(h, s, v);
					rgba[0] = rgb[0];
					rgba[1] = rgb[1];
					rgba[2] = rgb[2];
					frame.context.mark_active_edited(sv_id);
					changed = true;
				}
			}
			frame.record_item_status(sv_id, sv_rect, sv_hov, changed);

			// Draw SV gradient: white->pure_hue horizontally, transparent->black vertically.
			let hue_rgb = hsv_to_rgb(h, 1.0, 1.0);
			let col_hue = col_from_f32([hue_rgb[0], hue_rgb[1], hue_rgb[2], 1.0]);
			let col_white = col_u32(255, 255, 255, 255);
			let col_black = col_u32(0, 0, 0, 255);
			let col_black_t = col_u32(0, 0, 0, 0);
			frame.quad_multicolor(
				sv_rect,
				[col_white, col_hue, col_hue, col_white],
				font.white,
			);
			frame.quad_multicolor(
				sv_rect,
				[col_black_t, col_black_t, col_black, col_black],
				font.white,
			);
			frame.rect_stroke(
				sv_rect,
				style.colors.border,
				0.0,
				RoundCorners::NONE,
				1.0,
				font.white,
			);
			// Reticle
			let cx = sv_rect.min[0] + s * sv_rect.width();
			let cy = sv_rect.min[1] + (1.0 - v) * sv_rect.height();
			frame.circle_stroke([cx, cy], 5.0, col_black, 12, 2.0, font.white);
			frame.circle_stroke([cx, cy], 4.0, col_white, 12, 1.5, font.white);

			// --- 2. Vertical Hue spectrum bar ---
			frame.same_line(0.0, inner_x);
			let hue_rect = frame.item_rect([bar_w, sv_sz]);
			let hue_id = frame.id("##hue");
			frame.nav_item(hue_id, hue_rect, false);
			let hue_hov = frame.item_hoverable(hue_id, hue_rect, false);
			if hue_hov && frame.context.mouse_clicked[0] {
				frame
					.context
					.set_active(hue_id, ActiveSource::Mouse, 0, hue_rect.min);
			}
			if frame.context.active == Some(hue_id) {
				frame.context.active_seen = true;
				if !frame.context.mouse_down[0] {
					frame.context.clear_active(hue_id);
				} else {
					h =
						((frame.context.position[1] - hue_rect.min[1]) / hue_rect.height()).clamp(0.0, 0.9999);
					let rgb = hsv_to_rgb(h, s, v);
					rgba[0] = rgb[0];
					rgba[1] = rgb[1];
					rgba[2] = rgb[2];
					frame.context.mark_active_edited(hue_id);
					changed = true;
				}
			}
			let spectrum = [
				col_u32(255, 0, 0, 255),
				col_u32(255, 255, 0, 255),
				col_u32(0, 255, 0, 255),
				col_u32(0, 255, 255, 255),
				col_u32(0, 0, 255, 255),
				col_u32(255, 0, 255, 255),
				col_u32(255, 0, 0, 255),
			];
			let seg_h = hue_rect.height() / 6.0;
			for i in 0..6 {
				let seg = Rect::new(
					[hue_rect.min[0], hue_rect.min[1] + i as f32 * seg_h],
					[hue_rect.max[0], hue_rect.min[1] + (i + 1) as f32 * seg_h],
				);
				frame.quad_multicolor(
					seg,
					[spectrum[i], spectrum[i], spectrum[i + 1], spectrum[i + 1]],
					font.white,
				);
			}
			let hy = hue_rect.min[1] + h * hue_rect.height();
			frame.filled_rect(
				Rect::new(
					[hue_rect.min[0] - 1.0, hy - 1.5],
					[hue_rect.max[0] + 1.0, hy + 1.5],
				),
				font.white,
				col_white,
			);

			// --- 3. Optional vertical Alpha bar ---
			if !no_alpha {
				frame.same_line(0.0, inner_x);
				let a_rect = frame.item_rect([bar_w, sv_sz]);
				let a_id = frame.id("##alpha");
				frame.nav_item(a_id, a_rect, false);
				let a_hov = frame.item_hoverable(a_id, a_rect, false);
				if a_hov && frame.context.mouse_clicked[0] {
					frame
						.context
						.set_active(a_id, ActiveSource::Mouse, 0, a_rect.min);
				}
				if frame.context.active == Some(a_id) {
					frame.context.active_seen = true;
					if !frame.context.mouse_down[0] {
						frame.context.clear_active(a_id);
					} else {
						rgba[3] =
							(1.0 - (frame.context.position[1] - a_rect.min[1]) / a_rect.height()).clamp(0.0, 1.0);
						frame.context.mark_active_edited(a_id);
						changed = true;
					}
				}
				frame.draw_checkerboard(a_rect, 6.0, font.white);
				let top_c = col_from_f32([rgba[0], rgba[1], rgba[2], 1.0]);
				let bot_c = col_from_f32([rgba[0], rgba[1], rgba[2], 0.0]);
				frame.quad_multicolor(a_rect, [top_c, top_c, bot_c, bot_c], font.white);
				let ay = a_rect.min[1] + (1.0 - rgba[3]) * a_rect.height();
				frame.filled_rect(
					Rect::new(
						[a_rect.min[0] - 1.0, ay - 1.5],
						[a_rect.max[0] + 1.0, ay + 1.5],
					),
					font.white,
					col_white,
				);
			}

			// --- 4. Current vs Original swatch + Hex readout ---
			let row_w = sv_sz + inner_x + bar_w + if no_alpha { 0.0 } else { inner_x + bar_w };
			let sw_h = size + style.frame_padding[1] * 2.0;
			let sw_w = 32.0;
			frame.color_button("##cur", *rgba, flags, [sw_w, sw_h], font);
			if let Some((_, orig)) = frame.context.color_picker_ref {
				frame.same_line(0.0, 2.0);
				if frame.color_button("##orig", orig, flags, [sw_w, sw_h], font) {
					*rgba = orig;
					changed = true;
				}
			}
			frame.same_line(0.0, inner_x);
			let hex = if no_alpha {
				format!(
					"#{:02X}{:02X}{:02X}",
					(rgba[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
					(rgba[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
					(rgba[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
				)
			} else {
				format!(
					"#{:02X}{:02X}{:02X}{:02X}",
					(rgba[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
					(rgba[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
					(rgba[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
					(rgba[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
				)
			};
			let hex_rect = frame.item_rect([(row_w - sw_w * 2.0 - inner_x).max(52.0), sw_h]);
			frame.label(&hex, font, size, hex_rect, [0.0, 0.5], style.colors.text);

			// --- 5. RGB(A) fine drag channels ---
			let ch = if no_alpha { 3 } else { 4 };
			frame.set_next_item_width(row_w);
			if frame.drag_f32_n(
				"##rgb_drags",
				&mut rgba[..ch],
				0.005,
				0.0,
				1.0,
				3,
				SliderFlags::ALWAYS_CLAMP,
				font,
				size,
			) {
				changed = true;
			}
		});
		changed
	}

	fn draw_checkerboard(&mut self, rect: Rect, grid: f32, white: super::super::Texel) {
		let c0 = col_u32(204, 204, 204, 255);
		let c1 = col_u32(128, 128, 128, 255);
		self.filled_rect(rect, white, c0);
		let mut y = rect.min[1];
		let mut row = 0usize;
		while y < rect.max[1] {
			let y1 = (y + grid).min(rect.max[1]);
			let mut x = rect.min[0] + if row % 2 == 1 { grid } else { 0.0 };
			while x < rect.max[0] {
				let x1 = (x + grid).min(rect.max[0]);
				self.filled_rect(Rect::new([x, y], [x1, y1]), white, c1);
				x += grid * 2.0;
			}
			y += grid;
			row += 1;
		}
	}
}
