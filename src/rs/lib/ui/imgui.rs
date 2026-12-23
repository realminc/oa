//! Experimental native Rust Dear ImGui widgets for the OA compositor.
//!
//! Keep a [Context] and font binding between frames. Queue platform input
//! on the context in arrival order, build widgets through a [Frame], then
//! append the frame with [Ui::draw_imgui] between [Ui::begin_frame] and
//! [Ui::end_frame]. The same compositor frame can contain OA image, video,
//! and GPU-backed diagnostic draws.
//!
mod font;
mod input;
mod vulkan;

use crate::{Error, Result, Texture, Ui};

pub use crate::imgui::{
	ColorEditFlags, Cond, Context, Dir, Display, DockNode, DockNodeFlags, DragDropFlags,
	DragDropPayload, Font, Frame, Key, ListClipper, MouseButton, MouseCursor, PopupFlags, Rect,
	RoundCorners, ScrollbarStyle, SelectableFlags, SliderFlags, SortDirection, Style, TabBarFlags,
	TableColumnFlags, TableColumnSortSpec, TableFlags, TableSortSpecs, Texel, TextFieldStyle,
	TextureId, TreeNodeFlags, WindowFlags, hex_rgba, mul_alpha, mul_rgb,
};

pub use super::text::BakedFont;
#[cfg(feature = "viewer")]
#[doc(hidden)]
pub use super::title_bar::draw_realm_logo;
pub use font::DynamicFont;
pub(crate) use input::may_produce_text;
#[doc(hidden)]
pub use input::{WidgetTextInput, mouse_button};

impl Ui<'_> {
	/// Finish an ImGui frame and append its draws to the current compositor frame.
	///
	/// Resolve each visible draw's frame-local texture ID to an OA texture and
	/// an alpha flag. Use `true` for premultiplied textures and `false` for
	/// straight-alpha textures. [BakedFont::resolve] supplies the atlas binding.
	/// Display size multiplied by framebuffer scale must match the compose extent.
	///
	/// # Errors
	///
	/// Returns an error if the compositor has no open frame, the geometry or
	/// display extent is invalid, a texture is unavailable or incompatible, or
	/// the geometry upload fails.
	pub fn draw_imgui<'texture>(
		&mut self,
		mut frame: Frame<'_>,
		resolve: impl Fn(TextureId) -> Option<(&'texture Texture, bool)>,
	) -> Result<()> {
		if !self.state.as_ref().is_some_and(|state| state.in_frame) {
			return Err(Error::failed_precondition(
				"ImGui drawing requires an open Ui frame",
			));
		}
		self.imgui_draw(frame.finish(), resolve)
	}
}
