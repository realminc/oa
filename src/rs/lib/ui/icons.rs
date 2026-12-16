//! Icon coverage glyphs in the shared text atlas.
//!
//! `tool/gen/font/generate.py` rasterizes the Lucide icon font (ISC,
//! `src/font/Lucide`) under `FontId::Icons` and emits the `UiIcon` codepoint
//! map in `icons.gen.rs` beside this file. Icons draw through the same
//! hinted coverage blit as text.

use super::{
	UiState,
	command::UiCmd,
	text::FontId,
	types::{PixelRect, UiIcon},
};
use crate::Color;

/// Emit one centered icon glyph record into the frame.
///
/// Donor: `oa::Ui::iconButton`.
pub(super) fn draw(
	state: &mut UiState,
	rect: PixelRect,
	bounds: PixelRect,
	kind: UiIcon,
	scale: f32,
	window_control: bool,
	colors: [Color; 2],
) {
	let [icon, _transport] = colors;
	let Some(ch) = char::from_u32(kind.codepoint()) else {
		return;
	};
	let nominal: f32 = if window_control {
		8.0
	} else if matches!(kind, UiIcon::Play | UiIcon::Pause) {
		32.0
	} else {
		16.0
	};
	let size = nominal * scale;
	let Some(info) = state.text_atlas.find_glyph(FontId::Icons, ch, size) else {
		return;
	};
	let gscale = size / info.raster_size;
	let ink_w = info.ink_w * gscale;
	let ink_h = info.ink_h * gscale;
	let x = rect.x as f32 + (rect.w as f32 - ink_w) * 0.5 - info.bearing_x * gscale;
	let y = rect.y as f32 + rect.h as f32 * 0.5 + size * 0.35 - info.bearing_y * gscale;
	// One glyph record mirrors `emit_text`: six f32 (pad, x, y, w, h) then
	// six u32 (atlas rect, color, reserved).
	let mut bytes = Vec::with_capacity(48);
	for value in [0.0_f32, 0.0, x, y, ink_w, ink_h] {
		bytes.extend_from_slice(&value.to_le_bytes());
	}
	for value in [
		info.atlas_x as u32,
		info.atlas_y as u32,
		info.atlas_w as u32,
		info.atlas_h as u32,
		icon.to_u32(),
		0,
	] {
		bytes.extend_from_slice(&value.to_le_bytes());
	}
	let Ok(storage) = state.runtime.create_storage(&bytes) else {
		return;
	};
	let Ok(glyph_idx) = state.runtime.storage_descriptor_index(&storage) else {
		return;
	};
	state.cmds.push(UiCmd::Glyphs {
		glyph_idx,
		atlas_idx: state.text_atlas.descriptor(),
		count: 1,
		dst: None,
		clip: bounds,
		atlas_w: state.text_atlas.width(),
		atlas_h: state.text_atlas.height(),
	});
	state.frame_storages.push(storage);
}
