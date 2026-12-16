//! Canvas background and grid overlays. Donor: `oa::Viewer::renderVisualWorkspace`.

use super::config::{ViewerCanvasBackground, ViewerConfig};
use crate::imgui::{Context, Display, Rect, RoundCorners, hex_rgba};
use crate::input::Navigation;
use crate::ui::{ImguiFont, Ui, types::PixelRect};
use crate::{Color, Result};

/// Cached native ImGui context and font strike for the viewer stats HUD badge.
pub struct HudState {
	context: Context,
	font: Option<ImguiFont>,
}

impl Default for HudState {
	fn default() -> Self {
		Self {
			context: Context::new("ViewerHud"),
			font: None,
		}
	}
}

/// Preserve the donor's image-space guide geometry and background composition.
/// Donor: `oa::Viewer::renderVisualWorkspace` (mechanical Rust adaptation).
///
/// `zoom` is the content scale factor driving decimal grid spacing; the 3-D
/// model viewport passes `1.0` for screen-space parity at rest.
pub fn draw_canvas_background(
	ui: &mut Ui<'_>,
	rect: PixelRect,
	destination: PixelRect,
	zoom: f32,
	content_scale: f32,
	allow_grid: bool,
	config: &ViewerConfig,
) -> Result<()> {
	let gradient = config.canvas_background == ViewerCanvasBackground::Gradient;
	let draw_grid = allow_grid && config.show_canvas_grid;
	if !gradient && !draw_grid {
		return Ok(());
	}
	let mut minor_spacing = 100.0 * zoom;
	for _ in 0..8 {
		if minor_spacing >= 8.0 {
			break;
		}
		minor_spacing *= 10.0;
	}
	let origin = [
		destination.x as f32 + destination.w as f32 * 0.5,
		destination.y as f32 + destination.h as f32 * 0.5,
	];
	let radius = (0.5 * (destination.w as f32).hypot(destination.h as f32)).max(1.0);
	ui.grid(
		rect,
		crate::ui::UiGridConfig {
			origin,
			minor_spacing: [minor_spacing; 2],
			minor_thickness: 0.65 * content_scale,
			major_thickness: 0.90 * content_scale,
			super_major_thickness: content_scale,
			axis_thickness: 1.25 * content_scale,
			guide_fade_center: origin,
			guide_fade_inner_radius: radius,
			guide_fade_outer_radius: radius * 3.5,
			background_top: Color::new_from_u32(0x1F1F1FA6),
			background_bottom: Color::new_from_u32(0x181818A6),
			fill_background: gradient,
			draw_grid,
			draw_axes: draw_grid,
			radial_guide_fade: true,
			dither_background: gradient,
			..Default::default()
		},
	);
	Ok(())
}

/// Draw optional status in a bottom-right overlay box.
///
/// `bottom_inset` reserves the transport block height so the box clears the
/// timeline in temporal modes. Startup help belongs in the log, as in the
/// donor.
pub fn draw_hud(
	ui: &mut Ui<'_>,
	viewport: PixelRect,
	navigation: &Navigation,
	mode: &str,
	bottom_inset: f32,
	config: &ViewerConfig,
	state: &mut HudState,
) -> Result<()> {
	if !config.show_stats || viewport.w == 0 || viewport.h == 0 {
		return Ok(());
	}
	let scale = ui.content_scale();
	let text = format!("{mode}  {:.0}%", navigation.zoom() * 100.0);
	let font_size = (24.0 * scale).round().max(11.0);
	let font_owner = ui.imgui_font(&mut state.font, font_size)?;
	let font = &font_owner.font;
	let pad_x = (12.0 * scale).round();
	let pad_y = (8.0 * scale).round();
	let box_w = (font.line_width(&text, font_size) + 2.0 * pad_x)
		.ceil()
		.max(1.0);
	let box_h = (font_size + 2.0 * pad_y).ceil().max(1.0);
	let margin = (16.0 * scale).round();
	let box_x = ((viewport.x + viewport.w as i32) as f32 - margin - box_w).round();
	let box_y = ((viewport.y + viewport.h as i32) as f32 - bottom_inset - margin - box_h).round();
	let rect = Rect::new([box_x, box_y], [box_x + box_w, box_y + box_h]);

	let display = Display {
		origin: [0.0; 2],
		size: [viewport.w as f32, viewport.h as f32],
		framebuffer_scale: [1.0; 2],
	};
	let full_clip = Rect::new([0.0; 2], [viewport.w as f32, viewport.h as f32]);
	let mut frame = state.context.frame(display, full_clip);
	frame.rect_filled_rounded(
		rect,
		hex_rgba(0x0000_0080),
		(6.0 * scale).round(),
		RoundCorners::ALL,
		font.white,
	);
	frame.label(
		&text,
		font,
		font_size,
		rect,
		[0.5, 0.5],
		hex_rgba(0xFFFF_FFFF),
	);
	let font_tex_id = font.white.texture;
	ui.imgui_draw(frame.finish(), |id| {
		(id == font_tex_id).then_some((&font_owner.texture, false))
	})?;
	Ok(())
}
