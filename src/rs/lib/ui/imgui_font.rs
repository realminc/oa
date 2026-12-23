//! Sampled Dear ImGui atlas binding for OA's existing hinted font strikes.
//!
//! The ImGui port owns glyph geometry. OA's font generator already rasterizes
//! and packs these glyphs, so this adapter uploads only the rows containing
//! the active IBM Plex Sans strike. UVs retain the source padding and metrics.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{COVERAGE, FontId, SANS, metadata};
use crate::{
	Error, Result, Runtime, Texture,
	imgui::{Font, Glyph, Rect, Texel, TextureId},
	render::texture_from_rgba8_on,
};

static NEXT_BAKED_TEXTURE_ID: AtomicU64 = AtomicU64::new(1);

fn next_baked_texture_id() -> Result<TextureId> {
	let id = NEXT_BAKED_TEXTURE_ID
		.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
			current.checked_add(1)
		})
		.map_err(|_| Error::resource_exhausted("ImGui atlas texture IDs exhausted"))?;
	Ok(TextureId(id))
}

/// Sampled atlas and glyph metrics for an OA baked font strike.
#[derive(Clone)]
pub struct BakedFont {
	pub(crate) font: Font,
	pub(crate) texture: Texture,
	strike: usize,
}

impl crate::Ui<'_> {
	/// Select the nearest baked IBM Plex Sans strike for a size in pixels.
	/// Keep the cache between frames. A strike or runtime change replaces the
	/// binding after upload succeeds. In-flight draws retain the prior texture.
	///
	/// # Errors
	///
	/// Returns an error for a closed compositor, an invalid size, or an atlas
	/// lookup or upload failure.
	pub fn imgui_font<'cache>(
		&self,
		cache: &'cache mut Option<BakedFont>,
		size: f32,
	) -> Result<&'cache BakedFont> {
		let state = self
			.state
			.as_ref()
			.ok_or_else(|| Error::failed_precondition("Ui is closed"))?;
		if !size.is_finite() || size <= 0.0 {
			return Err(Error::invalid_argument(
				"ImGui font size must be positive and finite",
			));
		}
		let strike = metadata()
			.nearest_strike(size)
			.ok_or_else(|| Error::failed_precondition("OA font has no baked strikes"))?;
		if cache
			.as_ref()
			.is_none_or(|font| font.strike != strike || !font.texture.runtime().same_as(&state.runtime))
		{
			let key = (0_u8, strike);
			let shared = if let Some(existing) = state.baked_fonts.borrow().get(&key) {
				existing.clone()
			} else {
				let texture_id = next_baked_texture_id()?;
				let uploaded = BakedFont::upload(self.runtime, FontId::Sans, strike, texture_id)?;
				state.baked_fonts.borrow_mut().insert(key, uploaded.clone());
				uploaded
			};
			*cache = Some(shared);
		}
		Ok(cache.as_ref().expect("selected atlas strike has an owner"))
	}

	/// Upload OA's baked Lucide icon strike (`FontId::Icons`) with exact ink
	/// bounds (`[0..ink_w, 0..ink_h]`) so `Frame::icon_centered` centers each
	/// icon visually inside its hover target at any DPI scale.
	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn imgui_icons<'cache>(
		&self,
		cache: &'cache mut Option<BakedFont>,
		size: f32,
	) -> Result<&'cache BakedFont> {
		let state = self
			.state
			.as_ref()
			.ok_or_else(|| Error::failed_precondition("Ui is closed"))?;
		if !size.is_finite() || size <= 0.0 {
			return Err(Error::invalid_argument(
				"ImGui icon size must be positive and finite",
			));
		}
		let strike = metadata()
			.nearest_strike(size)
			.ok_or_else(|| Error::failed_precondition("OA icon font has no baked strikes"))?;
		if cache
			.as_ref()
			.is_none_or(|font| font.strike != strike || !font.texture.runtime().same_as(&state.runtime))
		{
			let key = (1_u8, strike);
			let shared = if let Some(existing) = state.baked_fonts.borrow().get(&key) {
				existing.clone()
			} else {
				let texture_id = next_baked_texture_id()?;
				let uploaded = BakedFont::upload(self.runtime, FontId::Icons, strike, texture_id)?;
				state.baked_fonts.borrow_mut().insert(key, uploaded.clone());
				uploaded
			};
			*cache = Some(shared);
		}
		Ok(cache.as_ref().expect("selected icon strike has an owner"))
	}
}

impl BakedFont {
	/// Glyph geometry for text and widgets.
	pub fn font(&self) -> &Font {
		&self.font
	}

	/// Resolve the atlas ID to a straight-alpha texture binding.
	pub fn resolve(&self, id: TextureId) -> Option<(&Texture, bool)> {
		(id == self.font.white.texture).then_some((&self.texture, false))
	}

	fn upload(
		runtime: &Runtime,
		font_id: FontId,
		strike: usize,
		texture_id: TextureId,
	) -> Result<Self> {
		let metadata = metadata();
		let width = metadata.width as usize;
		let baked_size = metadata.strikes[strike] as f32;
		let baseline = if font_id == FontId::Icons {
			0.0
		} else {
			let face = rustybuzz::Face::from_slice(SANS, 0)
				.ok_or_else(|| Error::failed_precondition("embedded OA font is invalid"))?;
			let ascent = f32::from(face.ascender());
			let descent = f32::from(face.descender());
			(ascent * baked_size / (ascent - descent)).round()
		};
		let glyphs: Vec<_> = metadata
			.codepoints
			.iter()
			.enumerate()
			.filter_map(|(index, &codepoint)| {
				let codepoint = char::from_u32(codepoint)?;
				let glyph = metadata.glyph(font_id, index, strike)?;
				Some((codepoint, glyph))
			})
			.collect();
		let ink = || {
			glyphs
				.iter()
				.map(|(_, glyph)| glyph)
				.filter(|glyph| glyph.atlas_w > 0.0 && glyph.atlas_h > 0.0)
		};
		let first_row = ink()
			.map(|g| g.atlas_y as usize)
			.min()
			.ok_or_else(|| Error::failed_precondition("baked OA font has no visible glyphs"))?
			.saturating_sub(1);
		let end_row = ink()
			.map(|g| (g.atlas_y + g.atlas_h) as usize + 1)
			.max()
			.expect("ink was present")
			.min(metadata.height as usize);
		let coverage = COVERAGE
			.get(first_row * width..end_row * width)
			.ok_or_else(|| Error::failed_precondition("baked OA glyph rows exceed the atlas"))?;
		// One transparent guard row separates the glyphs from the white pixel.
		let height = end_row - first_row + 2;
		let mut rgba = Vec::with_capacity(width * height * 4);
		for &alpha in coverage {
			rgba.extend_from_slice(&[255, 255, 255, alpha]);
		}
		for _ in 0..width * 2 {
			rgba.extend_from_slice(&[255, 255, 255, 0]);
		}
		rgba[(height - 1) * width * 4 + 3] = 255;
		let white = Texel {
			texture: texture_id,
			uv: [0.5 / width as f32, (height as f32 - 0.5) / height as f32],
		};

		let mut metrics = BTreeMap::new();
		for (codepoint, glyph) in glyphs {
			let (x, y) = if font_id == FontId::Icons {
				(0.0, 0.0)
			} else {
				(glyph.bearing_x, baseline - glyph.bearing_y)
			};
			let u = glyph.atlas_x / width as f32;
			let atlas_y = glyph.atlas_y - first_row as f32;
			let v = atlas_y / height as f32;
			let bounds = if codepoint.is_whitespace() {
				Rect {
					min: [0.0; 2],
					max: [0.0; 2],
				}
			} else {
				Rect {
					min: [x, y],
					max: [x + glyph.atlas_w, y + glyph.atlas_h],
				}
			};
			metrics.insert(
				codepoint,
				Glyph {
					advance: glyph.advance,
					bounds,
					uv: Rect {
						min: [u, v],
						max: [
							(glyph.atlas_x + glyph.atlas_w) / width as f32,
							(atlas_y + glyph.atlas_h) / height as f32,
						],
					},
				},
			);
		}
		if let Some(space) = metrics.get(&' ') {
			metrics.insert(
				'\t',
				Glyph {
					advance: space.advance * 4.0,
					bounds: space.bounds,
					uv: space.uv,
				},
			);
		}
		let texture = texture_from_rgba8_on(runtime, &rgba, width, height)?;
		Ok(Self {
			font: Font {
				baked_size,
				glyphs: metrics,
				white,
			},
			texture,
			strike,
		})
	}
}

impl crate::ui::UiIcon {
	/// Code point in the baked OA icon font.
	pub const fn imgui_codepoint(self) -> u32 {
		self.codepoint()
	}
}
