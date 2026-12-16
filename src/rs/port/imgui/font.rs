//! Text measurement and geometry from Dear ImGui v1.93.1-docking (144727f).
//!
//! imgui.cpp: RenderTextClippedEx. imgui_draw.cpp:
//! ImFontCalcWordWrapPositionEx, ImFontCalcTextSizeEx, ImFont::RenderText,
//! and ImTextCalcWordWrapNextLineStart. Rust strings supply decoded Unicode
//! scalars. The caller supplies one baked font strike and its atlas binding.

use std::collections::BTreeMap;

use super::texture::{Texture, TextureFormat, TextureStatus};
use super::{Rect, TextureId};

mod raster;
pub(crate) use raster::OutlineFont;

#[derive(Clone, Copy)]
pub(crate) struct Glyph {
	pub(crate) advance: f32,
	pub(crate) bounds: Rect,
	pub(crate) uv: Rect,
}

/// Glyph geometry for a rasterized font strike.
#[derive(Clone)]
pub struct Font {
	pub(crate) baked_size: f32,
	pub(crate) glyphs: BTreeMap<char, Glyph>,
	pub(crate) white: Texel,
}

#[derive(Clone, Copy)]
pub(crate) struct TextArea {
	pub(crate) bounds: Rect,
	pub(crate) align: [f32; 2],
	pub(crate) wrap_width: f32,
}

impl Font {
	/// Solid atlas sample for widgets and untextured primitives.
	pub fn white_texel(&self) -> Texel {
		self.white
	}

	fn glyph(&self, codepoint: char) -> Option<&Glyph> {
		self
			.glyphs
			.get(&codepoint)
			.or_else(|| self.glyphs.get(&'\u{fffd}'))
			.or_else(|| self.glyphs.get(&'?'))
	}

	fn advance(&self, codepoint: char, scale: f32) -> f32 {
		self
			.glyph(codepoint)
			.map_or(0.0, |glyph| glyph.advance * scale)
	}

	fn wrap_position(&self, text: &str, size: f32, wrap_width: f32) -> usize {
		let scale = size / self.baked_size;
		let wrap_width = wrap_width / scale;
		let mut line_width = 0.0;
		let mut blank_width = 0.0;
		let mut span_end = 0;
		let mut span_width = 0.0;
		let mut previous = CharClass::Other;

		for (index, ch) in text.char_indices() {
			if ch == '\n' {
				return index;
			}
			if ch == '\r' {
				continue;
			}
			let char_width = self.advance(ch, 1.0);
			let current = CharClass::of(ch);
			if current == CharClass::Blank {
				if previous != CharClass::Blank {
					span_end = index;
					line_width += span_width;
					span_width = 0.0;
				}
				blank_width += char_width;
			} else {
				if previous == CharClass::Punct && current != CharClass::Punct && !ch.is_ascii_digit() {
					span_end = index;
					line_width += span_width + blank_width;
					span_width = 0.0;
					blank_width = 0.0;
				}
				span_width += char_width;
			}
			if span_width + blank_width + line_width > wrap_width {
				if span_width + blank_width > wrap_width {
					return if index == 0 { ch.len_utf8() } else { index };
				}
				return span_end;
			}
			previous = current;
		}
		text.len()
	}

	fn next_line_start(text: &str, index: usize) -> usize {
		let mut next = index;
		while text[next..]
			.chars()
			.next()
			.is_some_and(|ch| ch == ' ' || ch == '\t')
		{
			next += text[next..].chars().next().map_or(0, char::len_utf8);
		}
		if text[next..].starts_with('\n') {
			next += 1;
		}
		next
	}

	pub(crate) fn measure_wrapped(&self, text: &str, size: f32, wrap_width: f32) -> [f32; 2] {
		let scale = size / self.baked_size;
		let mut text_width = 0.0_f32;
		let mut line_width = 0.0;
		let mut height = 0.0;
		let mut cursor = 0;
		let mut wrap_end = None;
		while cursor < text.len() {
			if wrap_width > 0.0 {
				let end = match wrap_end {
					Some(end) => end,
					None => {
						let end = cursor + self.wrap_position(&text[cursor..], size, wrap_width - line_width);
						wrap_end = Some(end);
						end
					}
				};
				if cursor >= end {
					text_width = text_width.max(line_width);
					height += size;
					line_width = 0.0;
					cursor = Self::next_line_start(text, cursor);
					wrap_end = None;
					continue;
				}
			}

			let Some(ch) = text[cursor..].chars().next() else {
				break;
			};
			cursor += ch.len_utf8();
			match ch {
				'\n' => {
					text_width = text_width.max(line_width);
					height += size;
					line_width = 0.0;
				}
				'\r' => {}
				_ => line_width += self.advance(ch, scale),
			}
		}
		if line_width > 0.0 || height == 0.0 {
			height += size;
		}
		[text_width.max(line_width).ceil(), height]
	}

	pub(super) fn draw_label_wrapped(
		&self,
		text: &str,
		size: f32,
		area: TextArea,
		window_clip: Rect,
		emit: impl FnMut(Rect, Rect),
	) {
		let Some(clip) = area.bounds.intersection(window_clip) else {
			return;
		};
		let text_size = self.measure_wrapped(text, size, area.wrap_width);
		let origin: [f32; 2] = std::array::from_fn(|axis| {
			let slack = area.bounds.max[axis] - area.bounds.min[axis] - text_size[axis];
			(area.bounds.min[axis] + (slack * area.align[axis]).max(0.0)).trunc()
		});
		self.draw_text(text, size, origin, area.wrap_width, clip, emit);
	}

	pub fn line_width(&self, text: &str, size: f32) -> f32 {
		let scale = size / self.baked_size;
		text.chars().map(|ch| self.advance(ch, scale)).sum()
	}

	/// Lay out a single line of text centered around `(0, 0)` in local units,
	/// emitting `(local_glyph_rect, uv_rect)` for each visible glyph.
	///
	/// Used by 3D viewport gizmos (such as the Navigation Cube) to project glyph
	/// corners directly onto 3D planes.
	pub(crate) fn layout_centered_line(
		&self,
		text: &str,
		size: f32,
		mut emit: impl FnMut(Rect, Rect),
	) {
		let scale = size / self.baked_size;
		let mut x = 0.0_f32;
		let mut min_y = f32::INFINITY;
		let mut max_y = f32::NEG_INFINITY;
		for ch in text.chars() {
			if let Some(g) = self.glyph(ch) {
				if g.bounds.width() > 0.0 && g.bounds.height() > 0.0 {
					min_y = min_y.min(g.bounds.min[1] * scale);
					max_y = max_y.max(g.bounds.max[1] * scale);
				}
				x += g.advance * scale;
			}
		}
		if !min_y.is_finite() || !max_y.is_finite() || x <= 0.0 {
			return;
		}
		let cx = x * 0.5;
		let cy = (min_y + max_y) * 0.5;
		let mut cursor_x = -cx;
		for ch in text.chars() {
			let Some(g) = self.glyph(ch) else {
				continue;
			};
			if g.bounds.width() > 0.0 && g.bounds.height() > 0.0 {
				let rect = Rect {
					min: [
						cursor_x + g.bounds.min[0] * scale,
						g.bounds.min[1] * scale - cy,
					],
					max: [
						cursor_x + g.bounds.max[0] * scale,
						g.bounds.max[1] * scale - cy,
					],
				};
				emit(rect, g.uv);
			}
			cursor_x += g.advance * scale;
		}
	}

	/// Return `(prefix_byte_end, prefix_width)` for the longest UTF-8 prefix
	/// whose advance width fits within `max_width`.
	/// Donor: `imgui_draw.cpp::ImFont::CalcTextSizeA` width cutoff.
	pub(crate) fn fit_prefix(&self, text: &str, size: f32, max_width: f32) -> (usize, f32) {
		let scale = size / self.baked_size;
		let mut width = 0.0_f32;
		for (index, ch) in text.char_indices() {
			if ch == '\n' {
				return (index, width);
			}
			let adv = self.advance(ch, scale);
			if width + adv > max_width {
				return (index, width);
			}
			width += adv;
		}
		(text.len(), width)
	}

	/// Render single-line text, truncating with an ellipsis (`…` or `...`) when
	/// it exceeds `bounds.width()`.
	/// Donor: `imgui.cpp::ImGui::RenderTextEllipsis`.
	pub(crate) fn draw_label_ellipsis(
		&self,
		text: &str,
		size: f32,
		bounds: Rect,
		align: [f32; 2],
		window_clip: Rect,
		mut emit: impl FnMut(Rect, Rect),
	) {
		let Some(clip) = bounds.intersection(window_clip) else {
			return;
		};
		let avail_w = bounds.width();
		let full_w = self.line_width(text, size);
		let origin_y = {
			let slack = bounds.height() - size;
			(bounds.min[1] + (slack * align[1]).max(0.0)).trunc()
		};
		if full_w <= avail_w {
			let slack_x = avail_w - full_w;
			let origin_x = (bounds.min[0] + (slack_x * align[0]).max(0.0)).trunc();
			self.draw_text(text, size, [origin_x, origin_y], 0.0, clip, emit);
			return;
		}
		let ellipsis = if self.glyphs.contains_key(&'\u{2026}') {
			"\u{2026}"
		} else {
			"..."
		};
		let ellipsis_w = self.line_width(ellipsis, size);
		let prefix_max = (avail_w - ellipsis_w).max(0.0);
		let (cut, prefix_w) = self.fit_prefix(text, size, prefix_max);
		let origin_x = bounds.min[0].trunc();
		if cut > 0 {
			self.draw_text(
				&text[..cut],
				size,
				[origin_x, origin_y],
				0.0,
				clip,
				&mut emit,
			);
		}
		let ellipsis_x = (origin_x + prefix_w).trunc();
		self.draw_text(ellipsis, size, [ellipsis_x, origin_y], 0.0, clip, emit);
	}

	/// Emit one glyph centered by its **visible ink bounding box** inside
	/// `target` (eliminates vertical/horizontal bearing drift on icon glyphs).
	pub(crate) fn draw_glyph_centered(
		&self,
		codepoint: char,
		size: f32,
		target: Rect,
		window_clip: Rect,
		mut emit: impl FnMut(Rect, Rect),
	) {
		let Some(clip) = target.intersection(window_clip) else {
			return;
		};
		let Some(glyph) = self.glyph(codepoint) else {
			return;
		};
		let scale = size / self.baked_size;
		let ink_w = glyph.bounds.width() * scale;
		let ink_h = glyph.bounds.height() * scale;
		if ink_w <= 0.0 || ink_h <= 0.0 {
			return;
		}
		let x = (target.min[0] + (target.width() - ink_w) * 0.5).round();
		let y = (target.min[1] + (target.height() - ink_h) * 0.5).round();
		let glyph_bounds = Rect {
			min: [x, y],
			max: [x + ink_w, y + ink_h],
		};
		let Some(clipped) = glyph_bounds.intersection(clip) else {
			return;
		};
		let uv_at = |edge: [f32; 2]| {
			std::array::from_fn(|axis| {
				let relative =
					(edge[axis] - glyph_bounds.min[axis]) / (glyph_bounds.max[axis] - glyph_bounds.min[axis]);
				glyph.uv.min[axis] + relative * (glyph.uv.max[axis] - glyph.uv.min[axis])
			})
		};
		emit(
			clipped,
			Rect {
				min: uv_at(clipped.min),
				max: uv_at(clipped.max),
			},
		);
	}

	pub(super) fn line_index(&self, text: &str, size: f32, x: f32) -> usize {
		let scale = size / self.baked_size;
		let mut left = 0.0;
		for (index, ch) in text.char_indices() {
			let width = self.advance(ch, scale);
			if x < left + width * 0.5 {
				return index;
			}
			left += width;
		}
		text.len()
	}

	pub(super) fn draw_text(
		&self,
		text: &str,
		size: f32,
		origin: [f32; 2],
		wrap_width: f32,
		clip: Rect,
		mut emit: impl FnMut(Rect, Rect),
	) {
		let [mut x, mut y] = origin;
		let origin_x = x;
		let scale = size / self.baked_size;
		let mut cursor = 0;
		let mut wrap_end = None;

		while cursor < text.len() {
			if wrap_width > 0.0 {
				let end = match wrap_end {
					Some(end) => end,
					None => {
						let end =
							cursor + self.wrap_position(&text[cursor..], size, wrap_width - (x - origin_x));
						wrap_end = Some(end);
						end
					}
				};
				if cursor >= end {
					x = origin_x;
					y += size;
					if y > clip.max[1] {
						break;
					}
					wrap_end = None;
					cursor = Self::next_line_start(text, cursor);
					continue;
				}
			}

			let Some(ch) = text[cursor..].chars().next() else {
				break;
			};
			cursor += ch.len_utf8();
			match ch {
				'\n' => {
					x = origin_x;
					y += size;
					if y > clip.max[1] {
						break;
					}
					continue;
				}
				'\r' => continue,
				_ => {}
			}
			let Some(glyph) = self.glyph(ch) else {
				continue;
			};
			let glyph_bounds = Rect {
				min: [
					x + glyph.bounds.min[0] * scale,
					y + glyph.bounds.min[1] * scale,
				],
				max: [
					x + glyph.bounds.max[0] * scale,
					y + glyph.bounds.max[1] * scale,
				],
			};
			x += glyph.advance * scale;
			let Some(clipped) = glyph_bounds.intersection(clip) else {
				continue;
			};
			// Interpolate both clipped edges from the original glyph rectangle.
			let uv_at = |edge: [f32; 2]| {
				std::array::from_fn(|axis| {
					let relative = (edge[axis] - glyph_bounds.min[axis])
						/ (glyph_bounds.max[axis] - glyph_bounds.min[axis]);
					glyph.uv.min[axis] + relative * (glyph.uv.max[axis] - glyph.uv.min[axis])
				})
			};
			let uv = Rect {
				min: uv_at(clipped.min),
				max: uv_at(clipped.max),
			};
			emit(clipped, uv);
		}
	}
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum CharClass {
	Blank,
	Punct,
	Other,
}

impl CharClass {
	fn of(ch: char) -> Self {
		match ch {
			' ' | '\t' | '\u{3000}' => Self::Blank,
			'.' | ',' | ';' | '!' | '?' | '"' | '\u{3001}' | '\u{3002}' => Self::Punct,
			_ => Self::Other,
		}
	}
}

/// The white atlas pixel used by the untextured widget frame.
#[derive(Clone, Copy)]
pub struct Texel {
	pub(crate) texture: TextureId,
	pub(crate) uv: [f32; 2],
}

/// Shelf-packed atlas using the `ImFontAtlas` dirty-rectangle protocol from
/// Dear ImGui v1.93.1-docking `imgui_draw.cpp`. Font ownership is independent
/// of the widget context so multiple contexts can share a prepared strike.
pub(crate) struct DynamicFontAtlas {
	pub(crate) texture: Texture,
	cursor_x: u32,
	cursor_y: u32,
	shelf_h: u32,
	font: Font,
}

impl DynamicFontAtlas {
	pub(crate) fn new(width: u32, height: u32, baked_size: f32) -> Self {
		let mut texture = Texture::new(0);
		texture.create(TextureFormat::Rgba32, width, height);
		for pixel in texture.pixels_mut().as_chunks_mut::<4>().0 {
			pixel[..3].fill(255);
		}
		texture.blit_rgba8(0, 0, 2, 2, &[255; 16]);
		Self {
			texture,
			cursor_x: 3,
			cursor_y: 0,
			shelf_h: 2,
			font: Font {
				baked_size,
				glyphs: BTreeMap::new(),
				white: Texel {
					texture: TextureId(0),
					uv: [0.5 / width as f32, 0.5 / height as f32],
				},
			},
		}
	}

	pub(crate) fn contains(&self, ch: char) -> bool {
		self.font.glyphs.contains_key(&ch)
	}

	pub(crate) fn glyph_count(&self) -> usize {
		self.font.glyphs.len()
	}

	/// Pack coverage and queue one dirty rectangle. A failed allocation
	/// leaves the shelf available for later, smaller glyphs.
	pub(crate) fn pack_glyph(
		&mut self,
		ch: char,
		advance: f32,
		bounds: Rect,
		[width, height]: [u32; 2],
		alpha: &[u8],
	) -> Option<Glyph> {
		let uv = if width == 0 || height == 0 {
			Rect::new(self.font.white.uv, self.font.white.uv)
		} else {
			const PAD: u32 = 1;
			let w = self.texture.width;
			let h = self.texture.height;
			let (x, y, shelf_height) = if self.cursor_x + width > w {
				(0, self.cursor_y + self.shelf_h + PAD, 0)
			} else {
				(self.cursor_x, self.cursor_y, self.shelf_h)
			};
			if y + height > h || width > w {
				return None;
			}
			self.cursor_x = x + width + PAD;
			self.cursor_y = y;
			self.shelf_h = shelf_height.max(height);
			self
				.texture
				.blit_alpha8_as_rgba8(x, y, width, height, alpha);
			let inv_w = 1.0 / w as f32;
			let inv_h = 1.0 / h as f32;
			Rect::new(
				[x as f32 * inv_w, y as f32 * inv_h],
				[(x + width) as f32 * inv_w, (y + height) as f32 * inv_h],
			)
		};
		let glyph = Glyph {
			advance,
			bounds,
			uv,
		};
		self.font.glyphs.insert(ch, glyph);
		Some(glyph)
	}

	/// Publish an immutable metrics snapshot paired to the uploaded pixels.
	pub(crate) fn publish(&mut self, id: TextureId) -> Font {
		self.texture.acknowledge(id, TextureStatus::Ok);
		self.font.white.texture = id;
		self.font.clone()
	}
}
