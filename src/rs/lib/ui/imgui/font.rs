//! OA binding for on-demand rasterized ImGui font strikes.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::{
	Error, Result, Texture, Ui,
	imgui::{
		DynamicFontAtlas, Font, OutlineFont, TextureId,
		texture::{TEXTURE_INVALID, TextureStatus},
	},
	render::texture_from_rgba8_on,
};

const ATLAS_EXTENT: u32 = 512;
static NEXT_ATLAS_ID: AtomicU64 = AtomicU64::new(1 << 63);

/// One caller-supplied TrueType or OpenType outline font at a fixed pixel size.
/// Prepare the text with [`Ui::prepare_imgui_font`] before submitting widgets.
/// A strike can be shared by multiple ImGui contexts using the same Runtime.
pub struct DynamicFont {
	bytes: Box<[u8]>,
	size: f32,
	atlas: DynamicFontAtlas,
	binding: Option<FontBinding>,
}

struct FontBinding {
	metrics: Font,
	texture: Texture,
}

impl DynamicFont {
	/// Load the first face in `bytes` at a size from 1 to 128 pixels.
	/// Glyphs are rasterized from the outline when first requested.
	///
	/// # Errors
	///
	/// Returns an error when the font cannot be parsed or the size is invalid.
	pub fn new(bytes: &[u8], size: f32) -> Result<Self> {
		if !(1.0..=128.0).contains(&size) || OutlineFont::parse(bytes).is_none() {
			return Err(Error::invalid_argument(
				"invalid ImGui outline font or pixel size",
			));
		}
		Ok(Self {
			bytes: bytes.into(),
			size,
			atlas: DynamicFontAtlas::new(ATLAS_EXTENT, ATLAS_EXTENT, size),
			binding: None,
		})
	}

	/// Metrics from the most recent successful preparation.
	pub fn font(&self) -> Option<&Font> {
		self.binding.as_ref().map(|binding| &binding.metrics)
	}

	/// Resolve this atlas as a straight-alpha texture for [`Ui::draw_imgui`].
	pub fn resolve(&self, id: TextureId) -> Option<(&Texture, bool)> {
		let binding = self.binding.as_ref()?;
		(id == binding.metrics.white.texture).then_some((&binding.texture, false))
	}

	/// Discard cached glyphs and retire the sampled atlas. Recorded draws
	/// retain their texture through the compositor's consuming submission.
	pub fn clear_atlas(&mut self) {
		self.atlas.texture.request_destroy();
		self.atlas.texture.update_new_frame();
		self
			.atlas
			.texture
			.acknowledge(TEXTURE_INVALID, TextureStatus::Destroyed);
		self.binding = None;
		self.atlas = DynamicFontAtlas::new(ATLAS_EXTENT, ATLAS_EXTENT, self.size);
	}
}

impl Ui<'_> {
	/// Prepare glyphs needed by the supplied labels, values, and fallback text.
	/// Reuse the strike between frames. Coverage for unseen glyphs is batched
	/// into one upload. A published atlas stays immutable for recorded draws.
	/// Unsupported code points use the strike's replacement glyph or `?`.
	///
	/// # Errors
	///
	/// Returns an error when the compositor is closed, glyphs exceed the atlas
	/// capacity, or upload fails. The last published atlas stays available.
	pub fn prepare_imgui_font(&self, font: &mut DynamicFont, text: &str) -> Result<()> {
		let state = self
			.state
			.as_ref()
			.ok_or_else(|| Error::failed_precondition("Ui is closed"))?;
		let atlas = &mut font.atlas;
		let source = OutlineFont::parse(&font.bytes).expect("validated outline font");
		for ch in ['\u{fffd}', '?'].into_iter().chain(text.chars()) {
			if ch.is_control() || atlas.contains(ch) {
				continue;
			}
			let glyph = source
				.rasterize(ch, font.size, ATLAS_EXTENT)
				.map_err(Error::resource_exhausted)?;
			if let Some(glyph) = glyph {
				atlas
					.pack_glyph(ch, glyph.advance, glyph.bounds, glyph.extent, &glyph.alpha)
					.ok_or_else(|| Error::resource_exhausted("ImGui dynamic font atlas is full"))?;
			}
		}
		let binding = font
			.binding
			.as_mut()
			.filter(|binding| binding.texture.runtime().same_as(&state.runtime));
		if let Some(binding) = binding
			&& atlas.texture.status == TextureStatus::Ok
		{
			if binding.metrics.glyphs.len() != atlas.glyph_count() {
				binding.metrics = atlas.publish(binding.metrics.white.texture);
			}
			return Ok(());
		}

		// OA textures are immutable sampled values. Publish a new generation
		// for WantCreate and WantUpdates so recorded frames keep their binding.
		let id = TextureId(
			NEXT_ATLAS_ID
				.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
				.map_err(|_| Error::resource_exhausted("ImGui atlas texture IDs exhausted"))?,
		);
		let texture = texture_from_rgba8_on(
			self.runtime,
			atlas.texture.pixels(),
			ATLAS_EXTENT as usize,
			ATLAS_EXTENT as usize,
		)?;
		let metrics = atlas.publish(id);
		atlas.texture.update_new_frame();
		font.binding = Some(FontBinding { metrics, texture });
		Ok(())
	}
}
