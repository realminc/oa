//! Style geometry and Dark Modern palette from Dear ImGui v1.93.1-docking
//! and `GitHub/editor` `Source/Private/Editor/Core/Prefs.cpp` (`1e08dfa`).
//!
//! Colors use Dear ImGui `IM_COL32` byte order: red in the low byte, alpha in
//! the high byte (`0xAA_BB_GG_RR`).

/// Convert `#RRGGBBAA` hex literal into Dear ImGui `IM_COL32` (`0xAA_BB_GG_RR`).
pub const fn hex_rgba(rrggbbaa: u32) -> u32 {
	rrggbbaa.swap_bytes()
}

pub(crate) const fn col_u32(r: u8, g: u8, b: u8, a: u8) -> u32 {
	(r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
}

pub(crate) fn col_from_f32(rgba: [f32; 4]) -> u32 {
	let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
	col_u32(byte(rgba[0]), byte(rgba[1]), byte(rgba[2]), byte(rgba[3]))
}

pub fn mul_alpha(color: u32, factor: f32) -> u32 {
	let a = (((color >> 24) & 0xff) as f32 * factor.clamp(0.0, 1.0) + 0.5) as u32;
	(color & 0x00ff_ffff) | (a.min(255) << 24)
}

/// Scale the RGB channels of an `IM_COL32` color, keeping alpha unchanged.
pub fn mul_rgb(color: u32, factor: f32) -> u32 {
	let f = factor.clamp(0.0, 1.0);
	let ch = |shift: u32| ((((color >> shift) & 0xff) as f32 * f + 0.5) as u32) & 0xff;
	ch(0) | (ch(8) << 8) | (ch(16) << 16) | (color & 0xff00_0000)
}

/// Convert HSV (`h, s, v` in `0..=1`) to RGB (`0..=1`).
/// Donor: `imgui.cpp::ColorConvertHSVtoRGB`.
pub(crate) fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
	if s <= 0.0 {
		return [v, v, v];
	}
	let h = (h.rem_euclid(1.0)) * 6.0;
	let i = h.floor() as i32;
	let f = h - i as f32;
	let p = v * (1.0 - s);
	let q = v * (1.0 - s * f);
	let t = v * (1.0 - s * (1.0 - f));
	match i % 6 {
		0 => [v, t, p],
		1 => [q, v, p],
		2 => [p, v, t],
		3 => [p, q, v],
		4 => [t, p, v],
		_ => [v, p, q],
	}
}

/// Convert RGB (`0..=1`) to HSV (`h, s, v` in `0..=1`).
/// Donor: `imgui.cpp::ColorConvertRGBtoHSV`.
pub(crate) fn rgb_to_hsv(mut r: f32, mut g: f32, mut b: f32) -> [f32; 3] {
	let mut k = 0.0_f32;
	if g < b {
		std::mem::swap(&mut g, &mut b);
		k = -1.0;
	}
	if r < g {
		std::mem::swap(&mut r, &mut g);
		k = -2.0 / 6.0 - k;
	}
	let chroma = r - g.min(b);
	let h = (k + (g - b) / (6.0 * chroma + 1e-20)).abs();
	let s = chroma / (r + 1e-20);
	let v = r;
	[h, s, v]
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct StyleColors {
	pub text: u32,
	pub text_disabled: u32,
	pub window_bg: u32,
	pub(crate) child_bg: u32,
	pub popup_bg: u32,
	pub border: u32,
	pub(crate) border_shadow: u32,
	pub frame_bg: u32,
	pub(crate) frame_bg_hovered: u32,
	pub(crate) frame_bg_active: u32,
	pub(crate) title_bg: u32,
	pub(crate) title_bg_active: u32,
	pub(crate) menu_bar_bg: u32,
	pub(crate) scrollbar_bg: u32,
	pub(crate) scrollbar_grab: u32,
	pub(crate) scrollbar_grab_hovered: u32,
	pub(crate) scrollbar_grab_active: u32,
	pub(crate) check_mark: u32,
	pub(crate) slider_grab: u32,
	pub slider_grab_active: u32,
	pub button: u32,
	pub button_hovered: u32,
	pub button_active: u32,
	pub(crate) header: u32,
	pub header_hovered: u32,
	pub header_active: u32,
	pub separator: u32,
	pub(crate) separator_hovered: u32,
	pub(crate) separator_active: u32,
	pub(crate) tab: u32,
	pub(crate) tab_hovered: u32,
	pub(crate) tab_selected: u32,
	pub(crate) tab_selected_overline: u32,
	pub(crate) docking_preview: u32,
	pub(crate) docking_empty_bg: u32,
	pub(crate) table_header_bg: u32,
	pub(crate) table_border_strong: u32,
	pub(crate) table_border_light: u32,
	pub(crate) table_row_bg: u32,
	pub(crate) table_row_bg_alt: u32,
	pub text_selected_bg: u32,
	pub nav_highlight: u32,
	pub(crate) modal_dim_bg: u32,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct Style {
	pub(crate) window_padding: [f32; 2],
	pub(crate) window_rounding: f32,
	pub(crate) window_border_size: f32,
	pub(crate) child_rounding: f32,
	pub(crate) child_border_size: f32,
	pub(crate) popup_rounding: f32,
	pub(crate) popup_border_size: f32,
	pub(crate) popup_padding: [f32; 2],
	pub(crate) frame_padding: [f32; 2],
	pub frame_rounding: f32,
	pub(crate) frame_border_size: f32,
	pub(crate) item_spacing: [f32; 2],
	pub(crate) item_inner_spacing: [f32; 2],
	pub(crate) cell_padding: [f32; 2],
	pub(crate) indent_spacing: f32,
	pub(crate) scrollbar_size: f32,
	pub(crate) scrollbar_rounding: f32,
	pub(crate) grab_min_size: f32,
	pub(crate) grab_rounding: f32,
	pub(crate) tab_rounding: f32,
	pub(crate) tab_bar_overline_size: f32,
	pub(crate) disabled_alpha: f32,
	pub colors: StyleColors,
}

impl Default for Style {
	fn default() -> Self {
		Self::dark_modern()
	}
}

impl Style {
	/// Padding on each side of a table cell, in frame coordinates.
	pub fn cell_padding(&self) -> [f32; 2] {
		self.cell_padding
	}

	/// VS Code "Dark Modern" palette and geometry from `editor/.../Prefs.cpp`.
	pub fn dark_modern() -> Self {
		Self {
			window_padding: [8.0, 8.0],
			window_rounding: 0.0,
			window_border_size: 1.0,
			child_rounding: 0.0,
			child_border_size: 1.0,
			popup_rounding: 0.0,
			popup_border_size: 1.0,
			popup_padding: [4.0, 4.0],
			frame_padding: [6.0, 4.0],
			frame_rounding: 0.0,
			frame_border_size: 0.0,
			item_spacing: [8.0, 4.0],
			item_inner_spacing: [4.0, 4.0],
			cell_padding: [4.0, 2.0],
			indent_spacing: 16.0,
			scrollbar_size: 12.0,
			scrollbar_rounding: 0.0,
			grab_min_size: 10.0,
			grab_rounding: 0.0,
			tab_rounding: 0.0,
			tab_bar_overline_size: 2.0,
			disabled_alpha: 0.60,
			colors: StyleColors {
				text: hex_rgba(0xCCCC_CCFF),
				text_disabled: hex_rgba(0x6E76_81FF),
				window_bg: hex_rgba(0x1F1F_1FFF),
				child_bg: hex_rgba(0x1F1F_1FFF),
				popup_bg: hex_rgba(0x1F1F_1FFF),
				border: hex_rgba(0x2B2B_2BFF),
				border_shadow: hex_rgba(0x0000_0000),
				frame_bg: hex_rgba(0x1A1A_1AFF),
				frame_bg_hovered: hex_rgba(0x2525_25FF),
				frame_bg_active: hex_rgba(0x2222_22FF),
				title_bg: hex_rgba(0x1818_18FF),
				title_bg_active: hex_rgba(0x1818_18FF),
				menu_bar_bg: hex_rgba(0x1818_18FF),
				scrollbar_bg: hex_rgba(0x1F1F_1F60),
				scrollbar_grab: hex_rgba(0x4242_42FF),
				scrollbar_grab_hovered: hex_rgba(0x4F4F_4FFF),
				scrollbar_grab_active: hex_rgba(0x5A5A_5AFF),
				check_mark: hex_rgba(0x0078_D4FF),
				slider_grab: hex_rgba(0x0078_D4FF),
				slider_grab_active: hex_rgba(0x026E_C1FF),
				button: hex_rgba(0x3131_31FF),
				button_hovered: hex_rgba(0x3C3C_3CFF),
				button_active: hex_rgba(0x0078_D4FF),
				header: hex_rgba(0x1F1F_1FFF),
				header_hovered: hex_rgba(0x3C3C_3CFF),
				header_active: hex_rgba(0x4545_45FF),
				separator: hex_rgba(0x2B2B_2BFF),
				separator_hovered: hex_rgba(0x0078_D4CC),
				separator_active: hex_rgba(0x0078_D4FF),
				tab: hex_rgba(0x1818_18FF),
				tab_hovered: hex_rgba(0x2525_25FF),
				tab_selected: hex_rgba(0x1F1F_1FFF),
				tab_selected_overline: hex_rgba(0x0078_D4FF),
				docking_preview: hex_rgba(0x0078_D4B3),
				docking_empty_bg: hex_rgba(0x1F1F_1FFF),
				table_header_bg: hex_rgba(0x2020_20FF),
				table_border_strong: hex_rgba(0x2B2B_2BFF),
				table_border_light: hex_rgba(0x2B2B_2B80),
				table_row_bg: hex_rgba(0x0000_0000),
				table_row_bg_alt: hex_rgba(0xFFFF_FF06),
				text_selected_bg: hex_rgba(0x0078_D459),
				nav_highlight: hex_rgba(0x0078_D4FF),
				modal_dim_bg: hex_rgba(0x0000_00B3),
			},
		}
	}

	/// Scale all spatial metrics by `scale` (for 100% / 150% / 200% DPI),
	/// matching `ImGuiStyle::ScaleAllSizes`.
	#[allow(dead_code)]
	pub fn scaled(&self, scale: f32) -> Self {
		let s = |v: f32| (v * scale).trunc();
		let s2 = |v: [f32; 2]| [s(v[0]), s(v[1])];
		let mut out = self.clone();
		out.window_padding = s2(self.window_padding);
		out.window_rounding = s(self.window_rounding);
		out.child_rounding = s(self.child_rounding);
		out.popup_rounding = s(self.popup_rounding);
		out.popup_padding = s2(self.popup_padding);
		out.frame_padding = s2(self.frame_padding);
		out.frame_rounding = s(self.frame_rounding);
		out.item_spacing = s2(self.item_spacing);
		out.item_inner_spacing = s2(self.item_inner_spacing);
		out.cell_padding = s2(self.cell_padding);
		out.indent_spacing = s(self.indent_spacing);
		out.scrollbar_size = s(self.scrollbar_size).max(1.0);
		out.scrollbar_rounding = s(self.scrollbar_rounding);
		out.grab_min_size = s(self.grab_min_size).max(1.0);
		out.grab_rounding = s(self.grab_rounding);
		out.tab_rounding = s(self.tab_rounding);
		out.tab_bar_overline_size = (self.tab_bar_overline_size * scale).round().max(1.0);
		out
	}
}
