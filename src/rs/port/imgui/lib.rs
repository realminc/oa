//! Portable Rust translations from Dear ImGui v1.93.1-docking.

mod draw;
mod font;
mod frame;
mod input;
mod pointer;
mod style;
pub(crate) mod texture;

pub use draw::{Dir, Display, Rect, RoundCorners, TextureId};
#[allow(unused_imports)]
pub(crate) use draw::{DrawChannels, DrawList};
#[allow(unused_imports)]
pub(crate) use font::{DynamicFontAtlas, Glyph, OutlineFont, TextArea};
pub use font::{Font, Texel};
pub use frame::{
	ColorEditFlags, Cond, Context, DockNode, DockNodeFlags, DragDropFlags, DragDropPayload, Frame,
	Key, ListClipper, MouseCursor, PopupFlags, ScrollbarStyle, SelectableFlags, SliderFlags,
	SortDirection, TabBarFlags, TableColumnFlags, TableColumnSortSpec, TableFlags, TableSortSpecs,
	TextFieldStyle, TreeNodeFlags, WindowFlags,
};
#[allow(unused_imports)]
pub(crate) use frame::{
	DockZone, SplitAxis, SplitterResponse, TabItemResponse, button_flags, classify_dock_zone,
	dock_zone_preview_rect, draw_dock_preview_and_compass, draw_dragged_tab_pill,
};
pub(crate) use input::{InputChange, InputQueue};
pub use pointer::MouseButton;
pub(crate) use pointer::MouseCapture;
pub use style::{Style, hex_rgba, mul_alpha, mul_rgb};
#[allow(unused_imports)]
pub(crate) use style::{StyleColors, col_from_f32, col_u32, hsv_to_rgb, rgb_to_hsv};

#[cfg(test)]
#[path = "../../../../test/rs/port/imgui_capture_unit.rs"]
mod capture_tests;

#[cfg(test)]
#[path = "../../../../test/rs/port/imgui_input_unit.rs"]
mod input_tests;

#[cfg(test)]
#[path = "../../../../test/rs/port/imgui_frame_unit.rs"]
mod frame_tests;

#[cfg(test)]
#[path = "../../../../test/rs/port/imgui_texture_unit.rs"]
mod texture_tests;

#[cfg(test)]
#[path = "../../../../test/rs/port/imgui_widgets_unit.rs"]
mod widgets_tests;
