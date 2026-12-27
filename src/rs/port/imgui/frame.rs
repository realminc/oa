//! Single-window mouse and keyboard widget frame from Dear ImGui
//! v1.93.1-docking.
//!
//! imgui.cpp: ImHashStr, FindRenderedTextEnd, ItemAdd (including the
//! nav/active clip early-out exemptions), ItemHoverable, KeepAliveID,
//! UpdateMouseWheel, scroll target clamping, ItemSize/SameLine cursor flow,
//! window-local cursor placement, Indent, PushItemWidth/SetNextItemWidth/
//! CalcItemWidth/CalcItemSize, GetContentRegionAvail, clipped child regions,
//! and keyboard navigation: NavInitWindow/NaveUpdate request lifecycle,
//! NavScoreItem box-distance scoring, NavProcessItemForTabbingRequest, and
//! ScrollToRectEx/SetScrollFromPos visibility scrolling.
//! imgui_widgets.cpp: ButtonBehavior (default left-button press/release and
//! Space/Enter nav activation), NewLine/Spacing/Dummy/AlignTextToFramePadding,
//! and the ButtonEx frame-color selection. OA supplies the baked font strike.

use super::style::{Style, mul_alpha};
use super::texture::{Texture, TextureFormat, TextureRef, TextureStatus};
use super::{
	Dir, Display, DrawChannels, DrawList, Font, InputChange, InputQueue, MouseButton, Rect,
	RoundCorners, Texel, TextArea, TextureId,
};

mod dock;
mod drag_drop;
mod widget;
mod window;

pub use dock::{DockNode, DockNodeFlags};
pub(crate) use dock::{
	DockZone, SplitAxis, SplitterResponse, classify_dock_zone, dock_zone_preview_rect,
	draw_dock_preview_and_compass, draw_dragged_tab_pill,
};
pub use drag_drop::{DragDropFlags, DragDropPayload};
pub use numeric::SliderFlags;
pub use popup::PopupFlags;
pub use tab::TabBarFlags;
pub(crate) use tab::TabItemResponse;
pub use table::{SortDirection, TableColumnFlags, TableColumnSortSpec, TableFlags, TableSortSpecs};
pub use text_edit::TextFieldStyle;
pub use widget::{ColorEditFlags, ListClipper, SelectableFlags, TreeNodeFlags};
use widget::{numeric, popup, tab, table, text_edit};
pub use window::{Cond, WindowFlags};

/// OS cursor shape requested by a hovered or active widget during a frame.
/// Donor: `imgui.h::ImGuiMouseCursor`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MouseCursor {
	#[default]
	Arrow,
	TextInput,
	ResizeAll,
	ResizeNS,
	ResizeEW,
	Hand,
}

const CRC32C: [u32; 256] = {
	let mut table = [0; 256];
	let mut index = 0;
	while index < table.len() {
		let mut remainder = index as u32;
		let mut bit = 0;
		while bit < 8 {
			remainder = (remainder >> 1) ^ (0x82f63b78 & 0u32.wrapping_sub(remainder & 1));
			bit += 1;
		}
		table[index] = remainder;
		index += 1;
	}
	table
};

fn hash_label(mut bytes: &[u8], seed: u32) -> u32 {
	let mut crc = !seed;
	while let Some((&byte, rest)) = bytes.split_first() {
		if let Some(rest) = bytes.strip_prefix(b"###") {
			crc = !seed;
			bytes = rest;
		} else {
			crc = (crc >> 8) ^ CRC32C[((crc as u8) ^ byte) as usize];
			bytes = rest;
		}
	}
	!crc
}

pub(super) fn visible_label(label: &str) -> &str {
	label.split_once("##").map_or(label, |(visible, _)| visible)
}

const DEFAULT_ITEM_SPACING: [f32; 2] = [8.0, 4.0];
const DEFAULT_INDENT_SPACING: f32 = 21.0;
const DEFAULT_FONT_SIZE: f32 = 12.0;
const DEFAULT_FRAME_PADDING_Y: f32 = 3.0;
const DEFAULT_INNER_SPACING_X: f32 = 4.0;
const EMPTY_CLIP: Rect = Rect {
	min: [0.0; 2],
	max: [0.0; 2],
};

/// Track/thumb metrics and colors for scrollbars; `None` keeps them off.
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub struct ScrollbarStyle {
	pub white: Texel,
	pub bg: u32,
	pub grab: u32,
	pub grab_hovered: u32,
	pub grab_active: u32,
	pub size: f32,
	pub padding: f32,
	pub grab_min: f32,
	pub scroll_by_page: bool,
	/// Extra spacing (px) between scrolled content and the scrollbar track.
	pub gap: f32,
	/// Draw clickable directional triangle buttons (`▲`/`▼` or `◀`/`▶`) at
	/// both ends of the scrollbar track.
	pub show_arrows: bool,
	/// Optional top inset (px) for the vertical scrollbar track so it starts
	/// cleanly below a frozen header row.
	pub vertical_top_inset: f32,
}

#[derive(Clone)]
struct Layout {
	origin: [f32; 2],
	spacing: [f32; 2],
	indent_spacing: f32,
	indent: f32,
	cursor: [f32; 2],
	prev_line: [f32; 2],
	max: [f32; 2],
	prev_height: f32,
	curr_height: f32,
	prev_text_base: f32,
	curr_text_base: f32,
	same_line: bool,
	set_pos: bool,
	horizontal: bool,
	font_size: f32,
	frame_padding_y: f32,
	inner_spacing_x: f32,
	item_width: f32,
	item_width_default: f32,
	item_width_stack: Vec<f32>,
}

impl Layout {
	fn new(origin: [f32; 2], item_width_default: f32) -> Self {
		Self {
			origin,
			spacing: DEFAULT_ITEM_SPACING,
			indent_spacing: DEFAULT_INDENT_SPACING,
			indent: 0.0,
			cursor: origin,
			prev_line: origin,
			max: origin,
			prev_height: 0.0,
			curr_height: 0.0,
			prev_text_base: 0.0,
			curr_text_base: 0.0,
			same_line: false,
			set_pos: false,
			horizontal: false,
			font_size: DEFAULT_FONT_SIZE,
			frame_padding_y: DEFAULT_FRAME_PADDING_Y,
			inner_spacing_x: DEFAULT_INNER_SPACING_X,
			item_width: item_width_default,
			item_width_default,
			item_width_stack: Vec::new(),
		}
	}
}

enum PointerEvent {
	Position([f32; 2]),
	Button(u8, bool, Option<u32>),
	Wheel([f32; 2]),
}

/// Platform key identities accepted by `key_event`; the subset of the
/// donor's `ImGuiKey` the frame consumes.
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
#[repr(u32)]
pub enum Key {
	Tab,
	LeftArrow,
	RightArrow,
	UpArrow,
	DownArrow,
	PageUp,
	PageDown,
	Home,
	End,
	Insert,
	Delete,
	Backspace,
	Space,
	Enter,
	Escape,
	LeftCtrl,
	LeftShift,
	LeftAlt,
	RightCtrl,
	RightShift,
	RightAlt,
	A,
	C,
	V,
	X,
	Y,
	Z,
	GamepadDpadLeft,
	GamepadDpadRight,
	GamepadDpadUp,
	GamepadDpadDown,
	GamepadFaceDown,
	GamepadFaceRight,
	GamepadL1,
	GamepadR1,
}

/// Which input family owns the active id, like the donor's
/// `ActiveIdSource`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ActiveSource {
	None,
	Mouse,
	Keyboard,
}

#[allow(dead_code)]
enum FrameEvent {
	Pointer(PointerEvent),
	Key { key: Key, down: bool },
	AnalogKey { key: Key, value: f32 },
	Text(char),
	Paste(String),
	Composition(text_edit::Composition),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NavDir {
	Left,
	Right,
	Up,
	Down,
}

/// Donor `ImGuiNavItemData`: an item registered for focus, with its rect in
/// the owning region's content space.
#[derive(Clone, Copy)]
struct NavItem {
	id: u32,
	region: u32,
	scope: u32,
	rect: Rect,
	inputable: bool,
	/// `LastItemData.ItemFlags`: the pushed item flags at registration.
	item_flags: u32,
}

/// Donor `ImGuiWindowFlags` scrolling subset for `with_child_flags`.
#[derive(Clone, Copy, Default)]
pub(crate) struct RegionFlags {
	pub no_scrollbar: bool,
	pub no_scroll_with_mouse: bool,
}

/// Donor `ImGuiButtonFlags` subset consumed by `button_behavior`. Bit
/// positions mirror imgui.h/imgui_internal.h of the pinned version;
/// `PressedOnDragDropHold` needs drag-and-drop and is not handled yet.
pub(crate) mod button_flags {
	pub const MOUSE_LEFT: u32 = 1 << 0;
	pub const MOUSE_RIGHT: u32 = 1 << 1;
	pub const MOUSE_MIDDLE: u32 = 1 << 2;
	#[allow(dead_code)]
	pub const ENABLE_NAV: u32 = 1 << 3;
	pub const PRESSED_ON_CLICK: u32 = 1 << 4;
	pub const PRESSED_ON_CLICK_RELEASE: u32 = 1 << 5;
	pub const PRESSED_ON_CLICK_RELEASE_ANYWHERE: u32 = 1 << 6;
	pub const PRESSED_ON_RELEASE: u32 = 1 << 7;
	pub const PRESSED_ON_DOUBLE_CLICK: u32 = 1 << 8;
	pub const PRESSED_ON_DRAG_DROP_HOLD: u32 = 1 << 9;
	pub const ALLOW_OVERLAP: u32 = 1 << 12;
	pub const NO_HOLDING_ACTIVE_ID: u32 = 1 << 17;
	pub const NO_NAV_FOCUS: u32 = 1 << 18;
	pub const NO_HOVERED_ON_FOCUS: u32 = 1 << 19;
	#[allow(dead_code)]
	pub const NO_FOCUS: u32 = 1 << 22;
	const MOUSE_MASK: u32 = MOUSE_LEFT | MOUSE_RIGHT | MOUSE_MIDDLE;
	pub const PRESSED_ON_MASK: u32 = PRESSED_ON_CLICK
		| PRESSED_ON_CLICK_RELEASE
		| PRESSED_ON_CLICK_RELEASE_ANYWHERE
		| PRESSED_ON_RELEASE
		| PRESSED_ON_DOUBLE_CLICK
		| PRESSED_ON_DRAG_DROP_HOLD;
	pub fn with_defaults(flags: u32, item_flags: u32) -> u32 {
		let mut flags = flags;
		if flags & MOUSE_MASK == 0 {
			flags |= MOUSE_LEFT;
		}
		if flags & PRESSED_ON_MASK == 0 {
			// `ButtonRepeat` defaults to click, everything else to
			// click+release (`PressedOnDefault_`).
			flags |= if item_flags & super::item_flags::BUTTON_REPEAT != 0 {
				PRESSED_ON_CLICK
			} else {
				PRESSED_ON_CLICK_RELEASE
			};
		}
		flags
	}
}

/// Donor `ImGuiItemFlags` subset read through the item-flag stack
/// (`PushItemFlag`/`PopItemFlag`). Repeat lives here — the pinned version
/// moved `ImGuiButtonFlags_Repeat` to `ImGuiItemFlags_ButtonRepeat`.
pub(crate) mod item_flags {
	pub const BUTTON_REPEAT: u32 = 1 << 3;
	pub const ALLOW_OVERLAP: u32 = 1 << 14;
}

/// `ButtonBehavior` outputs.
#[derive(Clone, Copy, Default)]
pub(crate) struct Behavior {
	pub hovered: bool,
	pub held: bool,
	pub pressed: bool,
}

/// Donor `ImGuiLastItemData` / `ImGuiItemStatusFlags` subset for inspector
/// queries (`IsItemHovered`, `IsItemEdited`, `IsItemDeactivatedAfterEdit`, etc.).
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(crate) struct LastItemStatus {
	pub(crate) id: u32,
	pub(crate) rect: Rect,
	pub(crate) clip_rect: Rect,
	pub(crate) hovered: bool,
	pub(crate) hovered_rect: bool,
	pub(crate) active: bool,
	pub(crate) focused: bool,
	pub(crate) edited: bool,
	pub(crate) activated: bool,
	pub(crate) deactivated: bool,
	pub(crate) deactivated_after_edit: bool,
}

impl Default for LastItemStatus {
	fn default() -> Self {
		Self {
			id: 0,
			rect: EMPTY_CLIP,
			clip_rect: EMPTY_CLIP,
			hovered: false,
			hovered_rect: false,
			active: false,
			focused: false,
			edited: false,
			activated: false,
			deactivated: false,
			deactivated_after_edit: false,
		}
	}
}

/// Persistent per-ID widget storage (open tree nodes, collapsing headers,
/// active tabs, etc.), mirroring `ImGuiStorage`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum StorageValue {
	Bool(bool),
	U32(u32),
	F32(f32),
}

// Key-repeat approximation at a fixed 60 fps frame rate: the donor's
// KeyRepeatDelay (0.275 s) and nav-move rate (KeyRepeatRate * 0.80 = 0.04 s)
// become a 17-frame delay and a 3-frame rate.
const NAV_REPEAT_DELAY: u64 = 17;
const NAV_REPEAT_RATE: u64 = 3;
const NAV_CURSOR_COLOR: u32 = 0xffff_b23d;

#[derive(Clone, Copy)]
struct ScrollState {
	scroll: [f32; 2],
	target: [f32; 2],
	target_ratio: [f32; 2],
	max: [f32; 2],
	content: [f32; 2],
	bounds: Rect,
	step: [f32; 2],
	order: usize,
	wheel: bool,
}

#[derive(Clone, Copy)]
struct ScrollRegion {
	id: u32,
	bounds: Rect,
	origin: [f32; 2],
	content_max: [f32; 2],
	step: [f32; 2],
	order: usize,
	wheel: bool,
}

impl Default for ScrollState {
	fn default() -> Self {
		Self {
			scroll: [0.0; 2],
			target: [f32::MAX; 2],
			target_ratio: [0.0; 2],
			max: [0.0; 2],
			content: [0.0; 2],
			bounds: EMPTY_CLIP,
			step: [0.0; 2],
			order: 0,
			wheel: true,
		}
	}
}

/// Persistent widget, focus, layout, and queued input state for one UI.
pub struct Context {
	root_id: u32,
	input: InputQueue<FrameEvent>,
	queued_position: [f32; 2],
	queued_down: [bool; 3],
	position: [f32; 2],
	mouse_down: [bool; 3],
	mouse_clicked: [bool; 3],
	mouse_released: [bool; 3],
	mouse_down_frames: [u64; 3],
	mouse_click_count: [u32; 3],
	mouse_last_click_frame: [u64; 3],
	mouse_last_click_pos: [[f32; 2]; 3],
	mouse_clicked_pos: [[f32; 2]; 3],
	mouse_drag_max_distance_sqr: [f32; 3],
	wheel: [f32; 2],
	wheel_axis_avg: [f32; 2],
	wheel_remainder: [f32; 2],
	wheel_start_frame: Option<u64>,
	frame_count: u64,
	keys: std::collections::BTreeMap<u32, u64>,
	pressed: std::collections::BTreeSet<u32>,
	analog_keys: std::collections::BTreeMap<u32, f32>,
	committed_text: Vec<char>,
	paste: Option<String>,
	composition: Option<text_edit::Composition>,
	clipboard_write: Option<String>,
	clipboard_text: String,
	clipboard_read_requested: bool,
	text_edit: Option<text_edit::TextEdit>,
	text_input_area: Option<Rect>,
	pointer_moved: bool,
	hovered_prev: Option<u32>,
	active: Option<u32>,
	active_prev: Option<u32>,
	/// `ActiveIdIsAlive`: whether the active item was resubmitted this
	/// frame (`KeepAliveID` in `ItemAdd`, or `SetActiveID` on claim).
	active_seen: bool,
	active_mouse_button: i8,
	active_source: ActiveSource,
	active_just_activated: bool,
	active_click_offset: [f32; 2],
	active_edited: bool,
	deactivated_id: Option<u32>,
	deactivated_after_edit_id: Option<u32>,
	style: Style,
	storage: std::collections::BTreeMap<u32, StorageValue>,
	drag_state: Option<numeric::DragState>,
	temp_input: Option<numeric::TempInputState>,
	open_popups: Vec<popup::OpenPopup>,
	dismissed_popup_id: Option<u32>,
	popup_draws: Vec<DrawList>,
	tooltip_draw: DrawList,
	color_picker_ref: Option<(u32, [f32; 4])>,
	table_states: std::collections::BTreeMap<u32, table::TableState>,
	drag_drop: drag_drop::DragDropState,
	dock: dock::DockContext,
	windows: window::WindowManager,
	nav_enable_keyboard: bool,
	nav_enable_gamepad: bool,
	nav_id: u32,
	nav_id_alive: bool,
	nav_last_id: u32,
	nav_region: u32,
	nav_scope: u32,
	nav_rect: Rect,
	nav_cursor_visible: bool,
	nav_just_moved_to: u32,
	nav_init_request: bool,
	nav_init_from_move: bool,
	nav_init_result: Option<NavItem>,
	nav_submitted: bool,
	nav_scoring: bool,
	nav_move_dir: Option<NavDir>,
	nav_allow_current: bool,
	nav_page_move: bool,
	nav_edge_scroll_y: bool,
	nav_move_activate: bool,
	nav_focus_api: bool,
	nav_also_score_visible: bool,
	nav_result_visible: Option<NavItem>,
	nav_result_visible_dist: (f32, f32),
	nav_item_regions: std::collections::BTreeSet<u32>,
	last_item: Option<NavItem>,
	nav_tabbing: bool,
	nav_tabbing_dir: i32,
	nav_tabbing_counter: i32,
	nav_tabbing_first: Option<NavItem>,
	nav_wrap_first: Option<NavItem>,
	nav_wrap_last: Option<NavItem>,
	nav_result: Option<NavItem>,
	nav_result_dist: (f32, f32),
	nav_scoring_rect: Rect,
	nav_preferred_pos: [f32; 2],
	nav_activate: Option<u32>,
	nav_activate_down: Option<u32>,
	nav_next_activate: Option<u32>,
	scrollbar_style: Option<ScrollbarStyle>,
	scrollbar_seek_mode: i32,
	scrollbar_click_delta: f32,
	scrollbar_press_frame: u64,
	font_size: f32,
	scroll: std::collections::BTreeMap<u32, ScrollState>,
	textures: Vec<Texture>,
	draw: DrawList,
}

impl Context {
	/// Create an independent context with a stable root ID derived from `window`.
	pub fn new(window: &str) -> Self {
		Self {
			root_id: hash_label(window.as_bytes(), 0),
			input: InputQueue::new(),
			queued_position: [f32::NEG_INFINITY; 2],
			queued_down: [false; 3],
			position: [f32::NEG_INFINITY; 2],
			mouse_down: [false; 3],
			mouse_clicked: [false; 3],
			mouse_released: [false; 3],
			mouse_down_frames: [0; 3],
			mouse_click_count: [0; 3],
			mouse_last_click_frame: [0; 3],
			mouse_last_click_pos: [[f32::NEG_INFINITY; 2]; 3],
			mouse_clicked_pos: [[f32::NEG_INFINITY; 2]; 3],
			mouse_drag_max_distance_sqr: [0.0; 3],
			wheel: [0.0; 2],
			wheel_axis_avg: [0.0; 2],
			wheel_remainder: [0.0; 2],
			wheel_start_frame: None,
			frame_count: 0,
			keys: std::collections::BTreeMap::new(),
			pressed: std::collections::BTreeSet::new(),
			analog_keys: std::collections::BTreeMap::new(),
			committed_text: Vec::new(),
			paste: None,
			composition: None,
			clipboard_write: None,
			clipboard_text: String::new(),
			clipboard_read_requested: false,
			text_edit: None,
			text_input_area: None,
			pointer_moved: false,
			hovered_prev: None,
			active: None,
			active_prev: None,
			active_seen: false,
			active_mouse_button: -1,
			active_source: ActiveSource::None,
			active_just_activated: false,
			active_click_offset: [0.0; 2],
			active_edited: false,
			deactivated_id: None,
			deactivated_after_edit_id: None,
			style: Style::dark_modern(),
			storage: std::collections::BTreeMap::new(),
			drag_state: None,
			temp_input: None,
			open_popups: Vec::new(),
			dismissed_popup_id: None,
			popup_draws: Vec::new(),
			tooltip_draw: DrawList::default(),
			color_picker_ref: None,
			table_states: std::collections::BTreeMap::new(),
			drag_drop: drag_drop::DragDropState::default(),
			dock: dock::DockContext::default(),
			windows: window::WindowManager::default(),
			nav_enable_keyboard: false,
			nav_enable_gamepad: false,
			nav_id: 0,
			nav_id_alive: false,
			nav_last_id: 0,
			nav_region: 0,
			nav_scope: 0,
			nav_rect: EMPTY_CLIP,
			nav_cursor_visible: false,
			nav_just_moved_to: 0,
			nav_init_request: false,
			nav_init_from_move: false,
			nav_init_result: None,
			nav_submitted: false,
			nav_scoring: false,
			nav_move_dir: None,
			nav_allow_current: false,
			nav_page_move: false,
			nav_edge_scroll_y: false,
			nav_move_activate: false,
			nav_focus_api: false,
			nav_also_score_visible: false,
			nav_result_visible: None,
			nav_result_visible_dist: (f32::MAX, f32::MAX),
			nav_item_regions: std::collections::BTreeSet::new(),
			last_item: None,
			nav_tabbing: false,
			nav_tabbing_dir: 0,
			nav_tabbing_counter: 0,
			nav_tabbing_first: None,
			nav_wrap_first: None,
			nav_wrap_last: None,
			nav_result: None,
			nav_result_dist: (f32::MAX, f32::MAX),
			nav_scoring_rect: EMPTY_CLIP,
			nav_preferred_pos: [f32::MAX; 2],
			nav_activate: None,
			nav_activate_down: None,
			nav_next_activate: None,
			scrollbar_style: None,
			scrollbar_seek_mode: 0,
			scrollbar_click_delta: 0.0,
			scrollbar_press_frame: 0,
			font_size: DEFAULT_FONT_SIZE,
			scroll: std::collections::BTreeMap::new(),
			textures: Vec::new(),
			draw: DrawList::default(),
		}
	}

	fn texture(&mut self, unique: u32) -> &mut Texture {
		self
			.textures
			.iter_mut()
			.find(|texture| texture.unique_id == unique)
			.expect("texture request refers to a live texture")
	}

	/// Mutable access to a registered `Texture` for CPU pixel writes and
	/// sub-rect upload queuing (`DynamicFontAtlas`).
	#[allow(dead_code)]
	pub(crate) fn texture_mut(&mut self, unique: u32) -> &mut Texture {
		self.texture(unique)
	}

	/// Register a texture and request backend creation, like
	/// `ImTextureData::Create` on a fresh atlas entry.
	#[allow(dead_code)]
	pub(crate) fn texture_create(&mut self, format: TextureFormat, width: u32, height: u32) -> u32 {
		let unique = self
			.textures
			.iter()
			.map(|texture| texture.unique_id + 1)
			.max()
			.unwrap_or(0);
		self.textures.push(Texture::new(unique));
		self.texture(unique).create(format, width, height);
		unique
	}

	/// Donor `ImTextureDataQueueUpload`.
	#[allow(dead_code)]
	pub(crate) fn texture_queue_upload(&mut self, unique: u32, rect: [u32; 4]) {
		self
			.texture(unique)
			.queue_upload(rect[0], rect[1], rect[2], rect[3]);
	}

	/// Queue the texture's destroy for the next frame
	/// (`WantDestroyNextFrame`); it remains drawable until then.
	#[allow(dead_code)]
	pub(crate) fn texture_request_destroy(&mut self, unique: u32) {
		self.texture(unique).request_destroy();
	}

	/// Backend ack: assign the identifier produced by honoring a
	/// `WantCreate`/`WantUpdates`/`WantDestroy` request, then settle status.
	#[allow(dead_code)]
	pub(crate) fn texture_ack(&mut self, unique: u32, tex_id: TextureId, status: TextureStatus) {
		self.texture(unique).acknowledge(tex_id, status);
	}

	/// Status of a registered texture, or `None` once its scheduled destroy
	/// completed and it left the registry.
	#[allow(dead_code)]
	pub(crate) fn texture_status(&self, unique: u32) -> Option<TextureStatus> {
		self
			.textures
			.iter()
			.find(|texture| texture.unique_id == unique)
			.map(|texture| texture.status)
	}

	/// Textures with an unhonored backend request, matching the donor's
	/// per-frame `DrawData->Textures` collection.
	#[allow(dead_code)]
	pub(crate) fn textures_pending(&self) -> impl Iterator<Item = &Texture> {
		self
			.textures
			.iter()
			.filter(|texture| !matches!(texture.status, TextureStatus::Ok | TextureStatus::Destroyed))
	}

	/// Resolve a `TextureRef` to its backend identifier, like
	/// `ImTextureRef::GetTexID`.
	#[allow(dead_code)]
	pub(crate) fn tex_ref_id(&self, tex_ref: TextureRef) -> TextureId {
		match tex_ref {
			TextureRef::Id(id) => id,
			TextureRef::Texture(unique) => {
				self
					.textures
					.iter()
					.find(|texture| texture.unique_id == unique)
					.expect("texture ref refers to a live texture")
					.tex_id
			}
		}
	}

	/// Donor `ImTextureDataUpdateNewFrame` per registered texture, run at
	/// frame start before widgets submit.
	fn update_textures(&mut self) {
		self
			.textures
			.retain_mut(|texture| !texture.update_new_frame());
	}

	fn key_down(&self, key: Key) -> bool {
		self.keys.contains_key(&(key as u32))
	}

	fn key_pressed(&self, key: Key) -> bool {
		self.pressed.contains(&(key as u32))
	}

	/// Donor `CalcTypematicRepeatAmount` reduced to whole frames: first
	/// press counts, then repeats after the delay at the nav-move rate.
	fn key_repeat(&self, key: Key) -> bool {
		if self.key_pressed(key) {
			return true;
		}
		let Some(&since) = self.keys.get(&(key as u32)) else {
			return false;
		};
		let held = self.frame_count - since;
		held >= NAV_REPEAT_DELAY && (held - NAV_REPEAT_DELAY).is_multiple_of(NAV_REPEAT_RATE)
	}

	fn shift(&self) -> bool {
		self.key_down(Key::LeftShift) || self.key_down(Key::RightShift)
	}

	fn ctrl(&self) -> bool {
		self.key_down(Key::LeftCtrl) || self.key_down(Key::RightCtrl)
	}

	fn alt(&self) -> bool {
		self.key_down(Key::LeftAlt) || self.key_down(Key::RightAlt)
	}

	/// Donor `NavUpdate`: apply last frame's init and move results, resolve
	/// activation, then create this frame's directional or tabbing request.
	/// Scoring happens while items submit; the result applies next frame.
	fn nav_update(&mut self) {
		self.nav_just_moved_to = 0;
		if let Some(item) = self.nav_init_result.take() {
			if self.nav_id != item.id {
				self.nav_just_moved_to = item.id;
			}
			self.set_nav(item);
			self.nav_id_alive = true;
			// Only init requests created by a move reveal the cursor.
			if self.nav_init_from_move {
				self.nav_cursor_visible = true;
			}
		}
		self.nav_init_request = false;
		self.nav_init_from_move = false;
		if self.nav_submitted {
			self.nav_apply_result();
		}
		if self
			.nav_next_activate
			.is_some_and(|id| self.text_edit.as_ref().is_some_and(|edit| edit.id != id))
		{
			self.end_text_input();
		}
		self.nav_tabbing_counter = 0;
		self.nav_submitted = false;
		self.nav_scoring = false;

		let nav_active = self.nav_enable_keyboard || self.nav_enable_gamepad;

		// `NavUpdateCancelRequest`: one action per press. Pointer-only contexts
		// also allow Escape to dismiss their popups.
		let cancel_pressed = ((self.nav_enable_keyboard || self.has_open_popup())
			&& self.key_pressed(Key::Escape))
			|| (self.nav_enable_gamepad && self.key_pressed(Key::GamepadFaceRight));
		if self.text_edit.is_none() && cancel_pressed {
			if self.active.is_some() {
				self.active = None;
			} else if self.open_popups.pop().is_some() {
				if self.open_popups.is_empty() {
					self.color_picker_ref = None;
				}
			} else {
				self.nav_id = 0;
			}
		}

		// Activation: queued activation wins (donor NavNextActivateId),
		// otherwise Space/GamepadFaceDown tweaks and Enter inputs the focused item.
		self.nav_activate = None;
		self.nav_activate_down = None;
		if let Some(next) = self.nav_next_activate.take() {
			self.nav_activate = Some(next);
			self.nav_activate_down = Some(next);
		}
		if self.nav_id != 0 && self.nav_cursor_visible && nav_active {
			let kb_tweak =
				self.nav_enable_keyboard && self.key_pressed(Key::Space) && self.active.is_none();
			let gp_tweak =
				self.nav_enable_gamepad && self.key_pressed(Key::GamepadFaceDown) && self.active.is_none();
			let input = self.nav_enable_keyboard
				&& self.key_pressed(Key::Enter)
				&& (self.active.is_none() || self.active == Some(self.nav_id));
			if kb_tweak || gp_tweak || input {
				self.nav_activate = Some(self.nav_id);
			}
			let kb_down =
				self.nav_enable_keyboard && (self.key_down(Key::Space) || self.key_down(Key::Enter));
			let gp_down = self.nav_enable_gamepad && self.key_down(Key::GamepadFaceDown);
			if (kb_down || gp_down) && (self.active.is_none() || self.active == Some(self.nav_id)) {
				self.nav_activate_down = Some(self.nav_id);
			}
		}

		// This frame's request: directional arrows / gamepad D-pad first, then tabbing.
		let mut dir = None;
		if self.text_edit.is_none() {
			if self.nav_enable_keyboard {
				for (key, want) in [
					(Key::LeftArrow, NavDir::Left),
					(Key::RightArrow, NavDir::Right),
					(Key::UpArrow, NavDir::Up),
					(Key::DownArrow, NavDir::Down),
				] {
					if self.key_repeat(key) {
						dir = Some(want);
					}
				}
			}
			if dir.is_none() && self.nav_enable_gamepad {
				for (key, want) in [
					(Key::GamepadDpadLeft, NavDir::Left),
					(Key::GamepadDpadRight, NavDir::Right),
					(Key::GamepadDpadUp, NavDir::Up),
					(Key::GamepadDpadDown, NavDir::Down),
				] {
					if self.key_repeat(key) {
						dir = Some(want);
					}
				}
			}
		}
		self.nav_tabbing = false;
		if let Some(dir) = dir {
			self.nav_submit(dir);
		} else if self.text_edit.is_none() && self.nav_page_moves() {
		} else if self.key_pressed(Key::Tab) && !self.ctrl() && !self.alt() {
			// Tabbing works without keyboard nav but then only stops at
			// inputable items (see `nav_process_item`).
			self.nav_tabbing_dir = if self.shift() {
				-1
			} else if !self.nav_cursor_visible && self.active.is_none() {
				0
			} else {
				1
			};
			self.nav_submitted = true;
			self.nav_scoring = true;
			self.nav_tabbing = true;
			self.nav_tabbing_counter = -1;
			self.nav_result = None;
			self.nav_tabbing_first = None;
			self.nav_result_dist = (f32::MAX, f32::MAX);
		}
		// Donor `NavInitWindow`: while no item was ever focused
		// (`NavLastIds == 0`), keep an init request armed so the first
		// submitted item takes focus next frame. An Escape cancel clears
		// `nav_id` but not `nav_last_id`, so focus stays cleared. Unlike a
		// from-move init, this one does not reveal the cursor.
		if self.nav_last_id == 0 && nav_active && !self.nav_init_request {
			self.nav_init_request = true;
			self.nav_init_from_move = false;
		}
		// Donor `NavLayersActiveMask` bookkeeping: the set of regions that
		// submitted navigable items is rebuilt every frame and read here,
		// so it reflects last frame's submission.
		self.nav_item_regions.clear();
		self.nav_id_alive = false;
	}

	/// Donor `NavUpdatePageUpPageDown` (Y-only subset): PageUp/PageDown
	/// submit offset scoring moves, Home/End aim at the content edges with
	/// a deferred edge scroll. When the nav region has no navigable items,
	/// the keys scroll the region directly instead.
	fn nav_page_moves(&mut self) -> bool {
		if !self.nav_enable_keyboard && !self.nav_enable_gamepad {
			return false;
		}
		let page_up_held = (self.nav_enable_keyboard && self.key_down(Key::PageUp))
			|| (self.nav_enable_gamepad && self.key_down(Key::GamepadL1));
		let page_down_held = (self.nav_enable_keyboard && self.key_down(Key::PageDown))
			|| (self.nav_enable_gamepad && self.key_down(Key::GamepadR1));
		let page_up_rep = (self.nav_enable_keyboard && self.key_repeat(Key::PageUp))
			|| (self.nav_enable_gamepad && self.key_repeat(Key::GamepadL1));
		let page_down_rep = (self.nav_enable_keyboard && self.key_repeat(Key::PageDown))
			|| (self.nav_enable_gamepad && self.key_repeat(Key::GamepadR1));
		let home_pressed = self.nav_enable_keyboard && self.key_repeat(Key::Home);
		let end_pressed = self.nav_enable_keyboard && self.key_repeat(Key::End);
		if page_up_held == page_down_held && home_pressed == end_pressed {
			return false;
		}
		let region = self.nav_region;
		let Some(state) = self.scroll.get(&region).copied() else {
			return false;
		};
		let inner_h = state.bounds.max[1] - state.bounds.min[1];
		if !self.nav_item_regions.contains(&region) && state.max[1] > 0.0 {
			// Fallback manual scroll when the region has no navigable items.
			if page_up_rep {
				self.set_scroll(region, 1, state.scroll[1] - inner_h);
			} else if page_down_rep {
				self.set_scroll(region, 1, state.scroll[1] + inner_h);
			} else if home_pressed {
				self.set_scroll(region, 1, 0.0);
			} else {
				self.set_scroll(region, 1, state.max[1]);
			}
			return true;
		}
		let rect_h = (self.nav_rect.max[1] - self.nav_rect.min[1]).max(0.0);
		let page_offset = (inner_h - self.font_size + rect_h).max(0.0);
		if page_up_rep {
			// The rect moves up, so the request scores downward.
			self.nav_submit_full(NavDir::Down, -page_offset, true, true, false, false, false);
		} else if page_down_rep {
			self.nav_submit_full(NavDir::Up, page_offset, true, true, false, false, false);
		} else if home_pressed {
			self.nav_rect.min[1] = 0.0;
			self.nav_rect.max[1] = 0.0;
			if self.nav_rect.min[0] > self.nav_rect.max[0] {
				self.nav_rect.min[0] = 0.0;
				self.nav_rect.max[0] = 0.0;
			}
			self.nav_submit_full(NavDir::Down, 0.0, true, false, true, false, false);
		} else {
			self.nav_rect.min[1] = state.content[1];
			self.nav_rect.max[1] = state.content[1];
			if self.nav_rect.min[0] > self.nav_rect.max[0] {
				self.nav_rect.min[0] = 0.0;
				self.nav_rect.max[0] = 0.0;
			}
			self.nav_submit_full(NavDir::Up, 0.0, true, false, true, false, false);
		}
		true
	}

	/// Donor `SetActiveID` + `ActiveIdClickOffset`/`ActiveIdMouseButton`
	/// bookkeeping, taking the activating button and the rect it landed on.
	pub(super) fn set_active(
		&mut self,
		id: u32,
		source: ActiveSource,
		button: i8,
		rect_min: [f32; 2],
	) {
		if let Some(old) = self.active
			&& old != id
		{
			self.deactivated_id = Some(old);
			if self.active_edited {
				self.deactivated_after_edit_id = Some(old);
			}
			self.active_edited = false;
		}
		self.active = Some(id);
		self.active_seen = true;
		self.active_source = source;
		self.active_mouse_button = button;
		self.active_just_activated = true;
		if source == ActiveSource::Mouse {
			self.active_click_offset = [
				self.position[0] - rect_min[0],
				self.position[1] - rect_min[1],
			];
		}
	}

	pub(super) fn mark_active_edited(&mut self, id: u32) {
		if self.active == Some(id) {
			self.active_edited = true;
		}
	}

	pub(super) fn clear_active(&mut self, id: u32) {
		if self.active == Some(id) {
			self.deactivated_id = Some(id);
			if self.active_edited {
				self.deactivated_after_edit_id = Some(id);
			}
			self.active_edited = false;
			self.active = None;
			self.active_source = ActiveSource::None;
			self.active_mouse_button = -1;
		}
	}

	pub(super) fn clear_active_cancelled(&mut self, id: u32) {
		if self.active == Some(id) {
			self.active_edited = false;
			self.clear_active(id);
		}
	}

	/// Donor `SetScrollX/Y`: queue a direct scroll target.
	fn set_scroll(&mut self, region: u32, axis: usize, target: f32) {
		let Some(state) = self.scroll.get_mut(&region) else {
			return;
		};
		state.target[axis] = target;
		state.target_ratio[axis] = 0.0;
	}

	/// Donor `NavMoveRequestSubmit`: open scoring for a directional move,
	/// falling back to an init request when nothing has focus yet.
	fn nav_submit(&mut self, dir: NavDir) {
		self.nav_submit_full(dir, 0.0, false, false, false, false, false);
	}

	/// `NavMoveRequestSubmit` with the move-flag subset the port models:
	/// `page_offset` shifts the scoring rect, `allow_current` permits the
	/// focused item to score, `page_move` marks a paged move and enables
	/// the visible-set result, `edge_scroll` replaces `scroll_to_rect`
	/// with a scroll-to-edge target, `activate` activates the landing
	/// item, and `focus_api` lets every item stop a tabbing request.
	#[allow(clippy::too_many_arguments)]
	fn nav_submit_full(
		&mut self,
		dir: NavDir,
		page_offset: f32,
		allow_current: bool,
		page_move: bool,
		edge_scroll: bool,
		activate: bool,
		focus_api: bool,
	) {
		self.nav_submitted = true;
		self.nav_scoring = true;
		self.nav_move_dir = Some(dir);
		self.nav_allow_current = allow_current;
		self.nav_page_move = page_move;
		self.nav_edge_scroll_y = edge_scroll;
		self.nav_move_activate = activate;
		self.nav_focus_api = focus_api;
		self.nav_result = None;
		self.nav_result_visible = None;
		self.nav_result_visible_dist = (f32::MAX, f32::MAX);
		self.nav_also_score_visible = false;
		self.nav_result = None;
		self.nav_tabbing_first = None;
		self.nav_wrap_first = None;
		self.nav_wrap_last = None;
		self.nav_tabbing_counter = 0;
		self.nav_result_dist = (f32::MAX, f32::MAX);
		if self.nav_id == 0 {
			self.nav_init_request = true;
			self.nav_init_from_move = true;
			self.nav_init_result = None;
			self.nav_cursor_visible = true;
		}
		// NavBiasScoringRect: prefer the recorded axis position, defaulting
		// to the left (X) or vertical center (Y) of the nav rect.
		let Some(state) = self.scroll.get(&self.nav_region).copied() else {
			self.nav_scoring_rect = EMPTY_CLIP;
			return;
		};
		let offset = [
			state.bounds.min[0] - state.scroll[0],
			state.bounds.min[1] - state.scroll[1],
		];
		if self.nav_preferred_pos[0] == f32::MAX {
			self.nav_preferred_pos[0] =
				(self.nav_rect.min[0] + 1.0).min(self.nav_rect.max[0]) - offset[0];
		}
		if self.nav_preferred_pos[1] == f32::MAX {
			self.nav_preferred_pos[1] = (self.nav_rect.min[1] + self.nav_rect.max[1]) * 0.5 - offset[1];
		}
		let mut rect = Rect {
			min: [
				self.nav_rect.min[0] + offset[0],
				self.nav_rect.min[1] + offset[1],
			],
			max: [
				self.nav_rect.max[0] + offset[0],
				self.nav_rect.max[1] + offset[1],
			],
		};
		// `IsPageMove`: when the focused rect already sits inside the
		// region, a second result is scored among the >=70%-visible items.
		if page_move {
			self.nav_also_score_visible = rect.min[0] >= state.bounds.min[0]
				&& rect.min[1] >= state.bounds.min[1]
				&& rect.max[0] <= state.bounds.max[0]
				&& rect.max[1] <= state.bounds.max[1];
			rect.min[1] += page_offset;
			rect.max[1] += page_offset;
		}
		match dir {
			NavDir::Up | NavDir::Down => {
				let x = self.nav_preferred_pos[0] + offset[0];
				rect.min[0] = x;
				rect.max[0] = x;
			}
			NavDir::Left | NavDir::Right => {
				let y = self.nav_preferred_pos[1] + offset[1];
				rect.min[1] = y;
				rect.max[1] = y;
			}
		}
		self.nav_scoring_rect = rect;
	}

	/// Donor `NavMoveRequestApplyResult`: pick the scored (or wrapped
	/// tabbing) result, scroll it into view, and move focus.
	fn nav_apply_result(&mut self) {
		let mut result = self.nav_result;
		if result.is_none()
			&& self.nav_tabbing
			&& (self.nav_tabbing_counter == 1 || self.nav_tabbing_dir == 0)
		{
			result = self.nav_tabbing_first;
		}
		// Popup / menu vertical navigation wrap-around (donor `ImGuiNavMoveFlags_LoopY`).
		if result.is_none() && !self.nav_tabbing {
			match self.nav_move_dir {
				Some(NavDir::Down) => result = self.nav_wrap_first,
				Some(NavDir::Up) => result = self.nav_wrap_last,
				_ => {}
			}
		}
		// `AlsoScoreVisibleSet`: prefer the best still-visible item.
		if self.nav_also_score_visible
			&& self.nav_move_dir.is_some()
			&& let Some(visible) = self.nav_result_visible
			&& visible.id != self.nav_id
		{
			result = Some(visible);
		}
		self.nav_result = None;
		self.nav_result_visible = None;
		self.nav_tabbing_first = None;
		self.nav_wrap_first = None;
		self.nav_wrap_last = None;
		let move_axis = usize::from(matches!(self.nav_move_dir, Some(NavDir::Up | NavDir::Down)));
		match result {
			Some(item) => {
				// `ScrollToEdgeY` scrolls to the content edge instead of
				// the item rect (Home/End).
				if self.nav_edge_scroll_y {
					// Donor `SetScrollY(window->ScrollMax.y)`: snapshot the
					// current max, don't re-clamp an open-ended target.
					let edge = if self.nav_move_dir == Some(NavDir::Up) {
						self.scroll.get(&item.region).map(|state| state.max[1])
					} else {
						Some(0.0)
					};
					if let Some(edge) = edge {
						self.set_scroll(item.region, 1, edge);
					}
				} else {
					self.scroll_to_rect(item.region, item.rect);
				}
				if self.active != Some(item.id) {
					self.active = None;
				}
				if self.nav_id != item.id || self.nav_page_move {
					self.nav_just_moved_to = item.id;
				}
				// SetNavID clears both preferred axes; a directional move
				// then restores the move axis to the result center.
				self.set_nav(item);
				if !self.nav_tabbing {
					self.nav_preferred_pos[move_axis] =
						(item.rect.min[move_axis] + item.rect.max[move_axis]) * 0.5;
				}
				if (self.nav_tabbing && item.inputable) || self.nav_move_activate {
					self.nav_next_activate = Some(item.id);
				}
				self.nav_cursor_visible = true;
			}
			None => {
				// A failed move with a focused item still reveals the
				// cursor (`SetNavCursorVisibleAfterMove`); tabbing sets
				// `NoSetNavCursorVisible` so it skips this.
				if self.nav_id != 0 && !self.nav_tabbing {
					self.nav_cursor_visible = true;
				}
				self.nav_preferred_pos[move_axis] = f32::MAX;
			}
		}
	}

	fn set_nav(&mut self, item: NavItem) {
		self.nav_id = item.id;
		self.nav_last_id = item.id;
		self.nav_region = item.region;
		self.nav_scope = item.scope;
		self.nav_rect = item.rect;
		self.nav_preferred_pos = [f32::MAX; 2];
	}

	/// Donor `ScrollToRectEx` with `KeepVisibleEdge` on both axes:
	/// `rect` is in `region`'s content space.
	fn scroll_to_rect(&mut self, region: u32, rect: Rect) {
		let Some(state) = self.scroll.get(&region).copied() else {
			return;
		};
		let bounds = state.bounds;
		let item = Rect {
			min: [
				rect.min[0] + bounds.min[0] - state.scroll[0],
				rect.min[1] + bounds.min[1] - state.scroll[1],
			],
			max: [
				rect.max[0] + bounds.min[0] - state.scroll[0],
				rect.max[1] + bounds.min[1] - state.scroll[1],
			],
		};
		let scroll_rect = Rect {
			min: [bounds.min[0] - 1.0, bounds.min[1] - 1.0],
			max: [bounds.max[0] + 1.0, bounds.max[1] + 1.0],
		};
		for axis in [0, 1] {
			let fully =
				item.min[axis] >= scroll_rect.min[axis] && item.max[axis] <= scroll_rect.max[axis];
			let can_be_fully = (item.max[axis] - item.min[axis]) + DEFAULT_ITEM_SPACING[axis] * 2.0
				<= scroll_rect.max[axis] - scroll_rect.min[axis];
			if fully {
				continue;
			}
			if item.min[axis] < scroll_rect.min[axis] || !can_be_fully {
				self.set_scroll_from_pos(
					region,
					axis,
					item.min[axis] - DEFAULT_ITEM_SPACING[axis] - bounds.min[axis],
					0.0,
				);
			} else if item.max[axis] >= scroll_rect.max[axis] {
				self.set_scroll_from_pos(
					region,
					axis,
					item.max[axis] + DEFAULT_ITEM_SPACING[axis] - bounds.min[axis],
					1.0,
				);
			}
		}
	}

	/// Donor `SetScrollFromPosX/Y`: convert a content-space position into a
	/// scroll target, keeping the edge/center ratio.
	fn set_scroll_from_pos(&mut self, region: u32, axis: usize, local: f32, ratio: f32) {
		let Some(state) = self.scroll.get_mut(&region) else {
			return;
		};
		state.target[axis] = (local + state.scroll[axis]).trunc();
		state.target_ratio[axis] = ratio;
	}

	/// Donor `NavScoreItemDistInterval`.
	fn dist_interval(cand_min: f32, cand_max: f32, curr_min: f32, curr_max: f32) -> f32 {
		if cand_max < curr_min {
			return cand_max - curr_min;
		}
		if curr_max < cand_min {
			return cand_min - curr_max;
		}
		0.0
	}

	/// Donor `ImGetDirQuadrantFromDelta`.
	fn dir_quadrant(dx: f32, dy: f32) -> NavDir {
		if dx.abs() > dy.abs() {
			if dx > 0.0 {
				NavDir::Right
			} else {
				NavDir::Left
			}
		} else if dy > 0.0 {
			NavDir::Down
		} else {
			NavDir::Up
		}
	}

	/// Donor `NavScoreItem` (single main layer; menu-layer axial fallback
	/// and debug paths are not ported). Returns whether `cand` beats the
	/// current best and updates `dist`.
	fn score_item(
		nav_id: u32,
		move_dir: Option<NavDir>,
		curr: Rect,
		cand: Rect,
		cand_id: u32,
		dist: &mut (f32, f32),
	) -> bool {
		let mut dbx = Self::dist_interval(cand.min[0], cand.max[0], curr.min[0], curr.max[0]);
		let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
		let dby = Self::dist_interval(
			lerp(cand.min[1], cand.max[1], 0.2),
			lerp(cand.min[1], cand.max[1], 0.8),
			lerp(curr.min[1], curr.max[1], 0.2),
			lerp(curr.min[1], curr.max[1], 0.8),
		);
		if dby != 0.0 && dbx != 0.0 {
			dbx = dbx / 1000.0 + if dbx > 0.0 { 1.0 } else { -1.0 };
		}
		let dist_box = dbx.abs() + dby.abs();
		let dcx = (cand.min[0] + cand.max[0]) - (curr.min[0] + curr.max[0]);
		let dcy = (cand.min[1] + cand.max[1]) - (curr.min[1] + curr.max[1]);
		let dist_center = dcx.abs() + dcy.abs();
		let quadrant = if dbx != 0.0 || dby != 0.0 {
			Self::dir_quadrant(dbx, dby)
		} else if dcx != 0.0 || dcy != 0.0 {
			Self::dir_quadrant(dcx, dcy)
		} else if cand_id < nav_id {
			NavDir::Left
		} else {
			NavDir::Right
		};
		let Some(dir) = move_dir else {
			return false;
		};
		if quadrant != dir {
			return false;
		}
		let (best_box, best_center) = *dist;
		if dist_box < best_box {
			*dist = (dist_box, dist_center);
			return true;
		}
		if dist_box == best_box {
			if dist_center < best_center {
				*dist = (best_box, dist_center);
				return true;
			}
			if dist_center == best_center {
				// Later items tie-break toward the move direction, so
				// same-distance candidates link in submission order.
				let axis_dist = match dir {
					NavDir::Up | NavDir::Down => dby,
					NavDir::Left | NavDir::Right => dbx,
				};
				if axis_dist < 0.0 {
					return true;
				}
			}
		}
		false
	}

	/// Donor `NavProcessItem` + `NavProcessItemForTabbingRequest`: register
	/// one submitted item for the pending init/scoring request, and keep
	/// `nav_rect` tracking the focused item. `rect` is in `region` content
	/// space; `abs` is its clipped position this frame.
	fn nav_process_item(&mut self, item: NavItem, abs: Rect, in_popup: bool) {
		let id = item.id;
		let region = item.region;
		let scope = item.scope;
		let inputable = item.inputable;
		self.nav_item_regions.insert(region);
		if self.nav_init_request && self.nav_init_result.is_none() {
			self.nav_init_result = Some(item);
		}
		if self.nav_scoring {
			if self.nav_tabbing {
				// Tabbing requests stay inside the focused id scope; the
				// focus API (`SetKeyboardFocusHere`) may stop on anything.
				if scope == self.nav_scope {
					let can_stop =
						self.nav_enable_keyboard || self.nav_enable_gamepad || inputable || self.nav_focus_api;
					match self.nav_tabbing_dir {
						1 => {
							if can_stop && self.nav_tabbing_first.is_none() {
								self.nav_tabbing_first = Some(item);
							}
							if can_stop && self.nav_tabbing_counter > 0 {
								self.nav_tabbing_counter -= 1;
								if self.nav_tabbing_counter == 0 {
									self.nav_result = Some(item);
								}
							} else if self.nav_id == id {
								self.nav_tabbing_counter = 1;
							}
						}
						-1 => {
							if self.nav_id == id {
								if self.nav_result.is_some() {
									self.nav_scoring = false;
								}
							} else if can_stop {
								self.nav_result = Some(item);
							}
						}
						_ => {
							if can_stop && self.nav_id == id {
								self.nav_result = Some(item);
							}
							if can_stop && self.nav_tabbing_first.is_none() {
								self.nav_tabbing_first = Some(item);
							}
						}
					}
				}
			} else {
				if in_popup
					&& (scope == self.nav_scope || self.nav_id == 0)
					&& matches!(self.nav_move_dir, Some(NavDir::Up | NavDir::Down))
				{
					if self.nav_wrap_first.is_none() {
						self.nav_wrap_first = Some(item);
					}
					self.nav_wrap_last = Some(item);
				}
				if (region == self.nav_region || self.nav_region == 0)
					&& (self.nav_id != id || self.nav_allow_current)
					&& Self::score_item(
						self.nav_id,
						self.nav_move_dir,
						self.nav_scoring_rect,
						abs,
						id,
						&mut self.nav_result_dist,
					) {
					self.nav_result = Some(item);
				}
				// `AlsoScoreVisibleSet`: items at least 70% visible in the
				// region score into a second result the apply prefers.
				if self.nav_also_score_visible
					&& region == self.nav_region
					&& (self.nav_id != id || self.nav_allow_current)
				{
					let height = abs.max[1] - abs.min[1];
					let bounds = self.scroll.get(&region).map(|state| state.bounds);
					if let Some(bounds) = bounds {
						let visible = abs.max[1].min(bounds.max[1]) - abs.min[1].max(bounds.min[1]);
						if height > 0.0
							&& visible >= height * 0.70
							&& Self::score_item(
								self.nav_id,
								self.nav_move_dir,
								self.nav_scoring_rect,
								abs,
								id,
								&mut self.nav_result_visible_dist,
							) {
							self.nav_result_visible = Some(item);
						}
					}
				}
			}
		}
		if self.nav_id == id {
			self.nav_scope = scope;
			self.nav_region = region;
			self.nav_rect = item.rect;
			self.nav_id_alive = true;
		}
	}

	pub fn pointer_position(&mut self, position: [f32; 2]) {
		if self.queued_position != position {
			self.queued_position = position;
			self.input.push(
				InputChange::MousePosition,
				FrameEvent::Pointer(PointerEvent::Position(position)),
			);
		}
	}

	pub fn mouse_button(&mut self, button: MouseButton, down: bool) {
		self.mouse_button_clicks(button, down, None);
	}

	pub fn mouse_button_clicks(&mut self, button: MouseButton, down: bool, clicks: Option<u32>) {
		let index = button.index();
		if index >= 3 {
			return;
		}
		if self.queued_down[index] != down {
			self.queued_down[index] = down;
			self.input.push(
				InputChange::MouseButton(button),
				FrameEvent::Pointer(PointerEvent::Button(index as u8, down, clicks)),
			);
		}
	}

	#[doc(hidden)]
	pub fn left_button(&mut self, down: bool) {
		self.mouse_button(MouseButton::Left, down)
	}

	#[allow(dead_code)]
	pub fn key_event(&mut self, key: Key, down: bool) {
		// Matches the donor's `may_produce_text` marking for digital keys.
		let may_produce_text = matches!(
			key,
			Key::Space | Key::A | Key::C | Key::V | Key::X | Key::Y | Key::Z
		);
		self.input.push(
			InputChange::Key {
				key: key as u32,
				down,
				may_produce_text,
			},
			FrameEvent::Key { key, down },
		);
	}

	pub fn text_event(&mut self, text: &str) {
		for ch in text.chars() {
			self.input.push(InputChange::Text, FrameEvent::Text(ch));
		}
	}

	pub fn composition(&mut self, text: String, start: i32, length: i32) {
		self.input.push(
			InputChange::Other,
			FrameEvent::Composition(text_edit::Composition::new(text, start, length)),
		);
	}

	pub(crate) fn paste(&mut self, text: String) {
		self.input.push(InputChange::Text, FrameEvent::Paste(text));
	}

	pub fn take_clipboard_write(&mut self) -> Option<String> {
		self.clipboard_write.take()
	}

	/// Provide OS clipboard contents so context-menu Paste actions can read it.
	#[allow(dead_code)]
	pub fn provide_clipboard(&mut self, text: String) {
		self.clipboard_text = text;
	}

	/// Returns `true` if a widget requested an OS clipboard read this frame.
	#[allow(dead_code)]
	pub fn take_clipboard_read(&mut self) -> bool {
		std::mem::replace(&mut self.clipboard_read_requested, false)
	}

	/// Whether a generic drag-and-drop operation is currently active.
	#[allow(dead_code)]
	pub fn is_drag_drop_active(&self) -> bool {
		self.drag_drop.active
	}

	/// Add or fetch a dock node (`DockBuilderAddNode`).
	#[allow(dead_code)]
	pub fn dock_builder_add_node(&mut self, node_id: u32, flags: DockNodeFlags) -> u32 {
		self.dock.add_node(node_id, flags)
	}

	/// Remove a dock node and its subtree (`DockBuilderRemoveNode`).
	#[allow(dead_code)]
	pub fn dock_builder_remove_node(&mut self, node_id: u32) {
		self.dock.remove_node(node_id);
	}

	/// Collapse child splits back into `node_id` (`DockBuilderRemoveNodeChildNodes`).
	#[allow(dead_code)]
	pub fn dock_builder_remove_node_child_nodes(&mut self, node_id: u32) {
		self.dock.remove_node_child_nodes(node_id);
	}

	/// Set a dock node's position (`DockBuilderSetNodePos`).
	#[allow(dead_code)]
	pub fn dock_builder_set_node_pos(&mut self, node_id: u32, pos: [f32; 2]) {
		self.dock.set_node_pos(node_id, pos);
	}

	/// Set a dock node's size (`DockBuilderSetNodeSize`).
	#[allow(dead_code)]
	pub fn dock_builder_set_node_size(&mut self, node_id: u32, size: [f32; 2]) {
		self.dock.set_node_size(node_id, size);
	}

	/// Split `node_id` in `split_dir` returning `(id_at_dir, id_at_opposite_dir)`.
	/// Donor: `DockBuilderSplitNode`.
	#[allow(dead_code)]
	pub fn dock_builder_split_node(
		&mut self,
		node_id: u32,
		split_dir: Dir,
		size_ratio_for_node_at_dir: f32,
	) -> Option<(u32, u32)> {
		self
			.dock
			.split_node(node_id, split_dir, size_ratio_for_node_at_dir)
	}

	/// Dock `window_name` into leaf `node_id` (`DockBuilderDockWindow`).
	#[allow(dead_code)]
	pub fn dock_builder_dock_window(&mut self, window_name: &str, node_id: u32) {
		self.dock.dock_window(window_name, node_id);
	}

	/// Undock `window_name` from its current dock node.
	#[allow(dead_code)]
	pub fn dock_builder_undock_window(&mut self, window_name: &str) {
		self.dock.undock_window(window_name);
	}

	/// Inspect a dock node (`DockBuilderGetNode`).
	#[allow(dead_code)]
	pub fn dock_builder_get_node(&self, node_id: u32) -> Option<&DockNode> {
		self.dock.node(node_id)
	}

	/// Inspect the central node of a dockspace (`DockBuilderGetCentralNode`).
	#[allow(dead_code)]
	pub fn dock_builder_get_central_node(&self, dockspace_id: u32) -> Option<&DockNode> {
		self.dock.central_node(dockspace_id)
	}

	/// Finalize a dock builder tree (`DockBuilderFinish`).
	#[allow(dead_code)]
	pub fn dock_builder_finish(&mut self, root_id: u32) {
		self.dock.finish(root_id);
	}

	/// Export all dock trees and window bindings in Dear ImGui `.ini` format.
	#[allow(dead_code)]
	pub fn save_dock_settings_to_ini(&self) -> String {
		self.dock.save_ini()
	}

	/// Import dock trees and window bindings from Dear ImGui `.ini` text.
	/// Returns `false` and retains the current layout if the dock tree is invalid.
	pub fn load_dock_settings_from_ini(&mut self, ini: &str) -> bool {
		let Some(dock) = dock::DockContext::parse_ini(ini) else {
			return false;
		};
		self.dock = dock;
		true
	}

	/// Whether a dock tab drag is currently active.
	#[allow(dead_code)]
	pub fn is_dock_dragging(&self) -> bool {
		self.dock.is_dragging()
	}

	#[doc(hidden)]
	pub fn has_pending_input(&self) -> bool {
		!self.input.is_empty()
	}

	pub fn text_input_area(&self) -> Option<Rect> {
		self.text_input_area
	}

	#[doc(hidden)]
	pub fn end_text_input(&mut self) {
		if let Some(edit) = self.text_edit.take() {
			self.clear_active(edit.id);
		}
		self.text_input_area = None;
		self.composition = None;
	}

	/// End an active `TempInputScalar` float edit on external blur and return
	/// its parsed (optionally clamped) value if valid and finite.
	#[doc(hidden)]
	pub fn finish_temp_input_f32(&mut self, min: f32, max: f32, clamp: bool) -> Option<f32> {
		self.end_text_input();
		let temp = self.temp_input.take()?;
		let mut parsed = temp.buffer.trim().parse::<f32>().ok()?;
		if !parsed.is_finite() {
			return None;
		}
		if clamp && min < max {
			parsed = parsed.clamp(min, max);
		}
		if parsed == 0.0 {
			parsed = 0.0;
		}
		Some(parsed)
	}

	/// Donor `ImGuiConfigFlags_NavEnableKeyboard`: enables arrow-key focus
	/// moves, Space/Enter activation, and all-item tabbing.
	#[allow(dead_code)]
	pub fn set_nav_keyboard(&mut self, enabled: bool) {
		self.nav_enable_keyboard = enabled;
	}

	/// Donor `ImGuiConfigFlags_NavEnableGamepad`: enables D-pad navigation,
	/// FaceDown activation, FaceRight cancel, and L1/R1 paging.
	#[allow(dead_code)]
	pub fn set_nav_gamepad(&mut self, enabled: bool) {
		self.nav_enable_gamepad = enabled;
	}

	/// Queue an analog key/axis reading in `[0.0, 1.0]` (`ImGuiIO::AddKeyAnalogEvent`).
	/// Values `>= 0.5` synthesize a digital press for navigation/activation.
	#[allow(dead_code)]
	pub fn analog_key_event(&mut self, key: Key, value: f32) {
		self.input.push(
			InputChange::AnalogKey(key as u32),
			FrameEvent::AnalogKey {
				key,
				value: value.clamp(0.0, 1.0),
			},
		);
	}

	/// Last processed analog value for `key` in `[0.0, 1.0]`.
	#[allow(dead_code)]
	pub(crate) fn key_analog(&self, key: Key) -> f32 {
		self.analog_keys.get(&(key as u32)).copied().unwrap_or(0.0)
	}

	pub fn mouse_wheel(&mut self, delta: [f32; 2]) -> bool {
		self.input.push(
			InputChange::MouseWheel,
			FrameEvent::Pointer(PointerEvent::Wheel(delta)),
		);
		self.scroll_target(self.queued_position, delta).is_some()
	}

	pub fn set_font_size(&mut self, size: f32) {
		self.font_size = size;
	}

	#[allow(dead_code)]
	pub fn set_style(&mut self, style: Style) {
		self.style = style;
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn style(&self) -> &Style {
		&self.style
	}

	#[allow(dead_code)]
	pub(crate) fn storage_bool(&self, id: u32, default: bool) -> bool {
		match self.storage.get(&id) {
			Some(&StorageValue::Bool(v)) => v,
			_ => default,
		}
	}

	#[allow(dead_code)]
	pub(crate) fn set_storage_bool(&mut self, id: u32, value: bool) {
		self.storage.insert(id, StorageValue::Bool(value));
	}

	#[allow(dead_code)]
	pub(crate) fn storage_u32(&self, id: u32, default: u32) -> u32 {
		match self.storage.get(&id) {
			Some(&StorageValue::U32(v)) => v,
			_ => default,
		}
	}

	#[allow(dead_code)]
	pub(crate) fn set_storage_u32(&mut self, id: u32, value: u32) {
		self.storage.insert(id, StorageValue::U32(value));
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn has_open_popup(&self) -> bool {
		!self.open_popups.is_empty()
	}

	/// Whether any open popup's last-measured rect contains `pos`.
	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn popup_contains(&self, pos: [f32; 2]) -> bool {
		self
			.open_popups
			.iter()
			.any(|popup| popup.has_rect && popup.rect.contains(pos))
	}

	#[allow(dead_code)]
	pub(crate) fn close_all_popups(&mut self) {
		self.open_popups.clear();
		self.dismissed_popup_id = None;
		self.color_picker_ref = None;
	}

	/// Enable scrollbars with the given metrics and colors (`None` disables).
	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn set_scrollbar_style(&mut self, style: Option<ScrollbarStyle>) {
		self.scrollbar_style = style;
	}

	fn scroll_axis_target(&self, position: [f32; 2], axis: usize) -> Option<u32> {
		self
			.scroll
			.iter()
			.filter(|(_, state)| state.wheel && state.bounds.contains(position) && state.max[axis] > 0.0)
			.max_by_key(|(_, state)| state.order)
			.map(|(&id, _)| id)
	}

	fn scroll_target(&self, position: [f32; 2], delta: [f32; 2]) -> Option<u32> {
		let x = (delta[0] != 0.0)
			.then(|| self.scroll_axis_target(position, 0))
			.flatten();
		let y = (delta[1] != 0.0)
			.then(|| self.scroll_axis_target(position, 1))
			.flatten();
		x.or(y)
	}

	fn find_wheeling_region(&mut self, wheel: [f32; 2]) -> Option<u32> {
		let position = self.position;
		let regions = [
			(wheel[0] != 0.0)
				.then(|| self.scroll_axis_target(position, 0))
				.flatten(),
			(wheel[1] != 0.0)
				.then(|| self.scroll_axis_target(position, 1))
				.flatten(),
		];
		if regions == [None, None] {
			return None;
		}
		if regions[0] == regions[1] || regions[0].is_none() || regions[1].is_none() {
			return regions[1].or(regions[0]);
		}
		if self.wheel_start_frame.is_none() {
			self.wheel_start_frame = Some(self.frame_count);
		}
		if (self.wheel_start_frame == Some(self.frame_count) && wheel[0] != 0.0 && wheel[1] != 0.0)
			|| self.wheel_axis_avg[0] == self.wheel_axis_avg[1]
		{
			self.wheel_remainder = wheel;
			return None;
		}
		regions[usize::from(self.wheel_axis_avg[0] <= self.wheel_axis_avg[1])]
	}

	fn update_mouse_wheel(&mut self) {
		let mut wheel = self.wheel;
		for (axis, &sample) in wheel.iter().enumerate() {
			self.wheel_axis_avg[axis] = self.wheel_axis_avg[axis] * (29.0 / 30.0) + sample.abs() / 30.0;
		}
		wheel = std::array::from_fn(|axis| wheel[axis] + self.wheel_remainder[axis]);
		self.wheel_remainder = [0.0; 2];
		if wheel == [0.0; 2] {
			return;
		}
		let Some(id) = self.find_wheeling_region(wheel) else {
			return;
		};
		let Some(state) = self.scroll.get_mut(&id) else {
			return;
		};
		let mut can = [
			wheel[0] != 0.0 && state.max[0] > 0.0,
			wheel[1] != 0.0 && state.max[1] > 0.0,
		];
		if can == [true, true] {
			can[usize::from(self.wheel_axis_avg[0] > self.wheel_axis_avg[1])] = false;
		}
		for axis in 0..2 {
			if can[axis] {
				state.target[axis] = (state.scroll[axis] - wheel[axis] * state.step[axis]).trunc();
				state.target_ratio[axis] = 0.0;
			}
		}
	}

	fn begin_scroll(&mut self, id: u32, bounds: Rect) -> [f32; 2] {
		let Some(state) = self.scroll.get_mut(&id) else {
			return [0.0; 2];
		};
		let size = [bounds.max[0] - bounds.min[0], bounds.max[1] - bounds.min[1]];
		state.max = [
			(state.content[0] - size[0]).max(0.0),
			(state.content[1] - size[1]).max(0.0),
		];
		for axis in [0, 1] {
			if state.target[axis] < f32::MAX {
				// CalcNextScrollFromScrollTargetAndClamp: the target is a
				// content-space position; the ratio selects the visible
				// fraction to subtract (edge-anchored scrolling).
				let visible = size[axis];
				state.scroll[axis] = state.target[axis] - state.target_ratio[axis] * visible;
				state.target[axis] = f32::MAX;
				state.target_ratio[axis] = 0.0;
			}
			state.scroll[axis] = state.scroll[axis].max(0.0).round().min(state.max[axis]);
		}
		state.scroll
	}

	/// Donor `Scrollbar`/`ScrollbarEx` for one axis of a scroll region. Runs
	/// before content layout like the donor's `Begin`-time call, so a drag
	/// already moves this frame's offset; draws the track and grab into the
	/// region clip. Returns `held` so the caller can keep `active` alive.
	/// Modifier-Shift absolute seeking is not modeled (no key modifiers yet).
	fn scrollbar_ex(
		&mut self,
		axis: usize,
		region: u32,
		bounds: Rect,
		clip: Rect,
		clicked: bool,
	) -> bool {
		let Some(style) = self.scrollbar_style else {
			return false;
		};
		let Some(state) = self.scroll.get(&region).copied() else {
			return false;
		};
		if state.max[axis] <= 0.0 {
			return false;
		}
		let bb_frame = if axis == 1 {
			Rect {
				min: [bounds.max[0] - style.size, bounds.min[1]],
				max: bounds.max,
			}
		} else {
			Rect {
				min: [bounds.min[0], bounds.max[1] - style.size],
				max: bounds.max,
			}
		};
		let frame_w = bb_frame.max[0] - bb_frame.min[0];
		let frame_h = bb_frame.max[1] - bb_frame.min[1];
		if frame_w <= 0.0 || frame_h <= 0.0 {
			return false;
		}
		let mut alpha = 1.0f32;
		if axis == 1 && frame_h < frame_w {
			alpha = (frame_h / (frame_w * 2.0).max(1.0)).clamp(0.0, 1.0);
		}
		if alpha <= 0.0 {
			return false;
		}
		let allow_interaction = alpha >= 1.0;
		let padding = style.padding.min(frame_w.min(frame_h) * 0.5).trunc();
		let track_len = bb_frame.max[axis] - bb_frame.min[axis];
		let use_arrows = style.show_arrows && track_len > style.size * 2.5;
		let arrow_btn = if use_arrows { style.size } else { 0.0 };
		let (dec_rect, inc_rect) = if axis == 1 {
			(
				Rect {
					min: bb_frame.min,
					max: [bb_frame.max[0], bb_frame.min[1] + arrow_btn],
				},
				Rect {
					min: [bb_frame.min[0], bb_frame.max[1] - arrow_btn],
					max: bb_frame.max,
				},
			)
		} else {
			(
				Rect {
					min: bb_frame.min,
					max: [bb_frame.min[0] + arrow_btn, bb_frame.max[1]],
				},
				Rect {
					min: [bb_frame.max[0] - arrow_btn, bb_frame.min[1]],
					max: bb_frame.max,
				},
			)
		};
		let mut bb_min = [bb_frame.min[0] + padding, bb_frame.min[1] + padding];
		let mut bb_max = [bb_frame.max[0] - padding, bb_frame.max[1] - padding];
		bb_min[axis] += arrow_btn;
		bb_max[axis] -= arrow_btn;
		let size_v = bb_max[axis] - bb_min[axis];
		if size_v < 1.0 {
			return false;
		}
		let visible = bounds.max[axis] - bounds.min[axis];
		let win_size_v = (state.max[axis] + visible).max(1.0);
		let grab_h_minsize = size_v.min(style.grab_min);
		let grab_h_pixels = (size_v * visible / win_size_v)
			.clamp(grab_h_minsize, size_v)
			.trunc();
		let grab_h_norm = grab_h_pixels / size_v;
		let scroll_max = state.max[axis].max(1.0);

		let id = hash_label(if axis == 1 { b"#SCROLLV" } else { b"#SCROLLH" }, region);
		let hovered = clip.contains(self.position)
			&& bb_frame.contains(self.position)
			&& self.active.is_none_or(|active| active == id);
		let dec_hovered = use_arrows && hovered && dec_rect.contains(self.position);
		let inc_hovered = use_arrows && hovered && inc_rect.contains(self.position);
		let mut just_activated = false;
		if hovered && clicked {
			self.active = Some(id);
			just_activated = true;
			self.scrollbar_press_frame = self.frame_count;
		}
		let held = self.active == Some(id) && self.mouse_down[0];
		if self.active == Some(id) && !self.mouse_down[0] {
			self.active = None;
		}
		let mut scroll = state.scroll[axis];
		let mut scroll_ratio = (scroll / scroll_max).clamp(0.0, 1.0);
		let mut grab_v_norm = scroll_ratio * (size_v - grab_h_pixels) / size_v;
		if held && allow_interaction && grab_h_norm < 1.0 {
			let clicked_v_norm = ((self.position[axis] - bb_min[axis]) / size_v).clamp(0.0, 1.0);
			let held_dir = if clicked_v_norm < grab_v_norm {
				-1
			} else if clicked_v_norm > grab_v_norm + grab_h_norm {
				1
			} else {
				0
			};
			if just_activated {
				if use_arrows && dec_rect.contains(self.position) {
					self.scrollbar_seek_mode = -2;
					self.scrollbar_click_delta = 0.0;
				} else if use_arrows && inc_rect.contains(self.position) {
					self.scrollbar_seek_mode = 2;
					self.scrollbar_click_delta = 0.0;
				} else {
					let scroll_to_clicked = !style.scroll_by_page || held_dir == 0;
					self.scrollbar_seek_mode = if scroll_to_clicked { 0 } else { held_dir };
					self.scrollbar_click_delta = if held_dir == 0 {
						clicked_v_norm - grab_v_norm - grab_h_norm * 0.5
					} else {
						0.0
					};
				}
			}
			if self.scrollbar_seek_mode == 0 {
				scroll = ((((clicked_v_norm - self.scrollbar_click_delta - grab_h_norm * 0.5)
					/ (1.0 - grab_h_norm))
					.clamp(0.0, 1.0))
					* scroll_max)
					.trunc();
			} else if self.scrollbar_seek_mode.abs() == 2 {
				let held_frames = self.frame_count - self.scrollbar_press_frame;
				let inside = if self.scrollbar_seek_mode < 0 {
					dec_rect.contains(self.position)
				} else {
					inc_rect.contains(self.position)
				};
				if inside
					&& (held_frames == 0 || (held_frames >= 15 && (held_frames - 15).is_multiple_of(3)))
				{
					let step = (visible * 0.15).clamp(24.0, 64.0).trunc();
					let delta = if self.scrollbar_seek_mode > 0 {
						step
					} else {
						-step
					};
					scroll = (scroll + delta).clamp(0.0, scroll_max);
				}
			} else {
				// Page repeat approximated at ~60fps: donor delay 0.25s, rate 0.05s.
				let held_frames = self.frame_count - self.scrollbar_press_frame;
				if held_dir == self.scrollbar_seek_mode
					&& (held_frames == 0 || (held_frames >= 15 && (held_frames - 15).is_multiple_of(3)))
				{
					let page = if self.scrollbar_seek_mode > 0 {
						visible
					} else {
						-visible
					};
					scroll = (scroll + page.trunc()).clamp(0.0, scroll_max);
				}
			}
			if let Some(state) = self.scroll.get_mut(&region) {
				state.scroll[axis] = scroll;
			}
			scroll_ratio = (scroll / scroll_max).clamp(0.0, 1.0);
			grab_v_norm = scroll_ratio * (size_v - grab_h_pixels) / size_v;
		}

		let apply_alpha = |color: u32| -> u32 {
			let a = (((color >> 24) & 0xff) as f32 * alpha) as u32;
			(color & 0x00ff_ffff) | (a << 24)
		};
		let grab_col = apply_alpha(if held && self.scrollbar_seek_mode == 0 {
			style.grab_active
		} else if hovered && !dec_hovered && !inc_hovered {
			style.grab_hovered
		} else {
			style.grab
		});
		let white_uv = Rect {
			min: style.white.uv,
			max: style.white.uv,
		};
		self
			.draw
			.quad(bb_frame, white_uv, style.bg, style.white.texture, clip);
		let grab_rect = if axis == 1 {
			let y = bb_min[1] + (bb_max[1] - bb_min[1]) * grab_v_norm;
			Rect {
				min: [bb_min[0], y],
				max: [bb_max[0], y + grab_h_pixels],
			}
		} else {
			let x = bb_min[0] + (bb_max[0] - bb_min[0]) * grab_v_norm;
			Rect {
				min: [x, bb_min[1]],
				max: [x + grab_h_pixels, bb_max[1]],
			}
		};
		self
			.draw
			.quad(grab_rect, white_uv, grab_col, style.white.texture, clip);
		if use_arrows {
			let arrow_sz = (arrow_btn * 0.72).max(5.0);
			let (dec_dir, inc_dir) = if axis == 1 {
				(Dir::Up, Dir::Down)
			} else {
				(Dir::Left, Dir::Right)
			};
			let dec_col = apply_alpha(if held && self.scrollbar_seek_mode == -2 {
				style.grab_active
			} else if dec_hovered {
				style.grab_hovered
			} else {
				style.grab
			});
			let inc_col = apply_alpha(if held && self.scrollbar_seek_mode == 2 {
				style.grab_active
			} else if inc_hovered {
				style.grab_hovered
			} else {
				style.grab
			});
			self.draw.arrow(
				[
					dec_rect.min[0] + (dec_rect.width() - arrow_sz) * 0.5,
					dec_rect.min[1] + (dec_rect.height() - arrow_sz) * 0.5,
				],
				arrow_sz,
				dec_col,
				dec_dir,
				style.white,
				clip,
			);
			self.draw.arrow(
				[
					inc_rect.min[0] + (inc_rect.width() - arrow_sz) * 0.5,
					inc_rect.min[1] + (inc_rect.height() - arrow_sz) * 0.5,
				],
				arrow_sz,
				inc_col,
				inc_dir,
				style.white,
				clip,
			);
		}
		held
	}

	/// Focused item id, for tests and nav consumers.
	#[allow(dead_code)]
	pub(crate) fn nav_id(&self) -> u32 {
		self.nav_id
	}

	pub fn cancel_pointer(&mut self) {
		self.input.clear();
		self.queued_position = [f32::NEG_INFINITY; 2];
		self.position = self.queued_position;
		self.queued_down = [false; 3];
		self.mouse_down = [false; 3];
		self.mouse_clicked = [false; 3];
		self.mouse_released = [false; 3];
		self.wheel = [0.0; 2];
		self.wheel_axis_avg = [0.0; 2];
		self.wheel_remainder = [0.0; 2];
		self.wheel_start_frame = None;
		self.hovered_prev = None;
		self.keys.clear();
		self.pressed.clear();
		self.clipboard_write = None;
		self.end_text_input();
		self.drag_state = None;
		self.temp_input = None;
		self.active_edited = false;
		self.deactivated_id = None;
		self.deactivated_after_edit_id = None;
		self.open_popups.clear();
		self.dismissed_popup_id = None;
		self.color_picker_ref = None;
		self.drag_drop.clear();
		self.dock.clear_drag();
		self.active = None;
	}

	/// Begin a frame and consume the next ordered prefix of queued input.
	/// Submit it through the compositor before beginning another frame.
	pub fn frame(&mut self, display: Display, clip: Rect) -> Frame<'_> {
		let was_down = self.mouse_down[0];
		self.frame_count += 1;
		self.wheel = [0.0; 2];
		self.active_prev = self.active;
		self.active_just_activated = false;
		self.deactivated_id = None;
		self.deactivated_after_edit_id = None;
		self.mouse_clicked = [false; 3];
		self.mouse_released = [false; 3];
		for button in 0..3 {
			if self.mouse_down[button] {
				self.mouse_down_frames[button] += 1;
			}
		}
		self.pressed.clear();
		self.committed_text.clear();
		self.paste = None;
		self.pointer_moved = false;
		let editing_text = self.text_edit.is_some();
		self.input.drain_frame(editing_text, |event| match event {
			FrameEvent::Pointer(PointerEvent::Position(position)) => {
				self.pointer_moved |= self.position != position;
				self.position = position;
				self.nav_cursor_visible = false;
				for button in 0..3 {
					if self.mouse_down[button] {
						let dx = position[0] - self.mouse_clicked_pos[button][0];
						let dy = position[1] - self.mouse_clicked_pos[button][1];
						let d2 = dx * dx + dy * dy;
						if d2 > self.mouse_drag_max_distance_sqr[button] {
							self.mouse_drag_max_distance_sqr[button] = d2;
						}
					}
				}
			}
			FrameEvent::Pointer(PointerEvent::Button(button, down, clicks)) => {
				let button = usize::from(button);
				if self.mouse_down[button] != down {
					self.mouse_down[button] = down;
					if down {
						self.mouse_clicked[button] = true;
						self.mouse_clicked_pos[button] = self.position;
						self.mouse_drag_max_distance_sqr[button] = 0.0;
						// Donor double-click window: ~0.5s and a few pixels.
						let repeat = self
							.frame_count
							.saturating_sub(self.mouse_last_click_frame[button])
							<= 30 && {
							let dx = self.position[0] - self.mouse_last_click_pos[button][0];
							let dy = self.position[1] - self.mouse_last_click_pos[button][1];
							dx * dx + dy * dy <= 36.0
						};
						self.mouse_click_count[button] = clicks.unwrap_or_else(|| {
							if repeat {
								self.mouse_click_count[button] + 1
							} else {
								1
							}
						});
						self.mouse_last_click_frame[button] = self.frame_count;
						self.mouse_last_click_pos[button] = self.position;
					} else {
						self.mouse_released[button] = true;
					}
				}
			}
			FrameEvent::Pointer(PointerEvent::Wheel(delta)) => {
				self.wheel[0] += delta[0];
				self.wheel[1] += delta[1];
			}
			FrameEvent::Key { key, down } => {
				if down {
					if let std::collections::btree_map::Entry::Vacant(slot) = self.keys.entry(key as u32) {
						slot.insert(self.frame_count);
						self.pressed.insert(key as u32);
					}
				} else {
					self.keys.remove(&(key as u32));
				}
			}
			FrameEvent::AnalogKey { key, value } => {
				let k = key as u32;
				let clamped = value.clamp(0.0, 1.0);
				self.analog_keys.insert(k, clamped);
				if clamped >= 0.5 {
					if let std::collections::btree_map::Entry::Vacant(slot) = self.keys.entry(k) {
						slot.insert(self.frame_count);
						self.pressed.insert(k);
					}
				} else {
					self.keys.remove(&k);
				}
			}
			FrameEvent::Text(c) => {
				self.composition = None;
				self.committed_text.push(c);
			}
			FrameEvent::Paste(text) => {
				self.composition = None;
				self.paste = Some(text);
			}
			FrameEvent::Composition(composition) => self.composition = Some(composition),
		});
		if self.mouse_clicked[0]
			&& self
				.text_edit
				.as_ref()
				.is_some_and(|edit| !edit.bounds.contains(self.position))
		{
			self.end_text_input();
		}
		self.text_input_area = None;
		self.draw.clear();
		self.popup_draws.clear();
		self.tooltip_draw.clear();
		self.windows.begin_frame();
		self.dismissed_popup_id = None;
		if !self.open_popups.is_empty() && self.mouse_clicked.iter().any(|&clicked| clicked) {
			let pos = self.position;
			// Keep the deepest popup containing the click and its ancestors.
			let hit = self
				.open_popups
				.iter()
				.rposition(|p| p.has_rect && p.rect.contains(pos));
			match hit {
				Some(level) => self.open_popups.truncate(level + 1),
				None => {
					// Only dismiss popups that were already laid out on a prior frame.
					if self.open_popups.iter().any(|p| p.has_rect) {
						self.dismissed_popup_id = self.open_popups.first().map(|p| p.id);
						self.open_popups.clear();
						self.color_picker_ref = None;
					}
				}
			}
		}
		self.update_mouse_wheel();
		self
			.drag_drop
			.begin_frame(self.frame_count, &self.mouse_down, &self.mouse_released);
		self.update_textures();
		self.nav_update();
		let root_id = self.root_id;
		let scroll = self.begin_scroll(root_id, clip);
		let mut scrollbar_held = false;
		if self.scrollbar_style.is_some() {
			let clicked = !was_down && self.mouse_down[0];
			scrollbar_held |= self.scrollbar_ex(1, root_id, clip, clip, clicked);
			scrollbar_held |= self.scrollbar_ex(0, root_id, clip, clip, clicked);
		}
		let scroll = self
			.scroll
			.get(&root_id)
			.map(|state| state.scroll)
			.unwrap_or(scroll);
		let width_default = ((clip.max[0] - clip.min[0]) * 0.65).trunc();
		let mut layout = Layout::new(
			[clip.min[0] - scroll[0], clip.min[1] - scroll[1]],
			width_default,
		);
		let font_size = self.font_size;
		layout.font_size = font_size;
		let content_max = layout.max;
		let origin = layout.origin;
		self.active_seen = scrollbar_held;
		Frame {
			id_seed: root_id,
			region: root_id,
			region_bounds: clip,
			region_scroll: scroll,
			region_wheel: true,
			clicked: !was_down && self.mouse_down[0],
			context: self,
			display,
			clip,
			layout,
			next_item_width: None,
			hovered: None,
			hovered_allows_overlap: false,
			item_flags: 0,
			item_flags_stack: Vec::new(),
			regions: vec![ScrollRegion {
				id: root_id,
				bounds: clip,
				origin,
				content_max,
				step: wheel_step(clip, font_size),
				order: 0,
				wheel: true,
			}],
			next_region_order: 1,
			last_status: LastItemStatus::default(),
			disabled_depth: 0,
			alpha_mul: 1.0,
			clip_stack: Vec::new(),
			channel_stack: Vec::new(),
			popup_depth: 0,
			active_popup_draw: None,
			in_tooltip: false,
			overlays_merged: false,
			active_table: None,
			active_tab_bar: None,
			active_menu_bar: false,
			menu_bar_max_x: 0.0,
			mouse_cursor: MouseCursor::Arrow,
			next_window: window::NextWindowData::default(),
			focus_scope_stack: vec![root_id],
			current_window_id: None,
			current_window_z: 0,
			active_window_draw: None,
			current_window_no_mouse: false,
		}
	}
}

/// Widget submission for one frame, scoped to an exclusive context borrow.
pub struct Frame<'context> {
	context: &'context mut Context,
	id_seed: u32,
	region: u32,
	region_bounds: Rect,
	region_scroll: [f32; 2],
	region_wheel: bool,
	next_item_width: Option<f32>,
	clicked: bool,
	hovered: Option<u32>,
	hovered_allows_overlap: bool,
	display: Display,
	clip: Rect,
	layout: Layout,
	/// Donor `g.CurrentItemFlags` + `ItemFlagsStack`: pushed per item.
	item_flags: u32,
	item_flags_stack: Vec<u32>,
	regions: Vec<ScrollRegion>,
	next_region_order: usize,
	last_status: LastItemStatus,
	disabled_depth: u32,
	alpha_mul: f32,
	clip_stack: Vec<Rect>,
	channel_stack: Vec<DrawChannels>,
	popup_depth: usize,
	active_popup_draw: Option<usize>,
	in_tooltip: bool,
	overlays_merged: bool,
	active_table: Option<table::ActiveTable>,
	active_tab_bar: Option<tab::ActiveTabBar>,
	active_menu_bar: bool,
	menu_bar_max_x: f32,
	mouse_cursor: MouseCursor,
	next_window: window::NextWindowData,
	focus_scope_stack: Vec<u32>,
	current_window_id: Option<u32>,
	current_window_z: u64,
	active_window_draw: Option<usize>,
	current_window_no_mouse: bool,
}

impl Frame<'_> {
	/// Set the OS cursor shape requested for this frame (`ImGui::SetMouseCursor`).
	#[allow(dead_code)]
	pub(crate) fn set_mouse_cursor(&mut self, cursor: MouseCursor) {
		self.mouse_cursor = cursor;
	}

	/// Cursor shape requested by widgets during this frame (`ImGui::GetMouseCursor`).
	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn mouse_cursor(&self) -> MouseCursor {
		self.mouse_cursor
	}

	/// Rightmost X coordinate occupied by items submitted inside `with_menu_bar`.
	#[allow(dead_code)]
	pub(crate) fn menu_bar_max_x(&self) -> f32 {
		self.menu_bar_max_x
	}
	/// Queue a texture region upload while items are being submitted.
	#[allow(dead_code)]
	pub(crate) fn texture_queue_upload(&mut self, unique: u32, rect: [u32; 4]) {
		self.context.texture_queue_upload(unique, rect);
	}

	/// Queue a texture's destroy for the next frame.
	#[allow(dead_code)]
	pub(crate) fn texture_request_destroy(&mut self, unique: u32) {
		self.context.texture_request_destroy(unique);
	}

	/// Donor `PushItemFlag`/`PopItemFlag`: the flag stays in effect for
	/// the items submitted between the two calls.
	#[allow(dead_code)]
	pub(crate) fn push_item_flag(&mut self, flag: u32, enabled: bool) {
		if enabled {
			self.item_flags |= flag;
		} else {
			self.item_flags &= !flag;
		}
		self.item_flags_stack.push(self.item_flags);
	}

	#[allow(dead_code)]
	pub(crate) fn pop_item_flag(&mut self) {
		self.item_flags_stack.pop();
		self.item_flags = self.item_flags_stack.last().copied().unwrap_or(0);
	}

	/// Enable held-button repeat for the items submitted by `submit`.
	pub fn with_button_repeat<T>(&mut self, submit: impl FnOnce(&mut Self) -> T) -> T {
		self.push_item_flag(item_flags::BUTTON_REPEAT, true);
		let result = submit(self);
		self.pop_item_flag();
		result
	}

	pub fn with_id<T>(&mut self, label: &str, submit: impl FnOnce(&mut Self) -> T) -> T {
		let seed = self.id_seed;
		self.id_seed = self.id(label);
		let result = submit(self);
		self.id_seed = seed;
		result
	}

	#[doc(hidden)]
	pub fn id(&self, label: &str) -> u32 {
		hash_label(label.as_bytes(), self.id_seed)
	}

	/// Reset the line layout for this frame. Item spacing defaults to the
	/// pinned style's 8×4 pixels and indentation to 21 pixels.
	pub fn set_layout(&mut self, origin: [f32; 2], spacing: [f32; 2]) {
		let scroll = self.region_scroll;
		let width_default = self.layout.item_width_default;
		self.layout = Layout::new(
			[origin[0] - scroll[0], origin[1] - scroll[1]],
			width_default,
		);
		self.layout.spacing = spacing;
		self.layout.font_size = self.context.font_size;
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn cursor(&self) -> [f32; 2] {
		self.layout.cursor
	}

	#[allow(dead_code)]
	pub(crate) fn content_max(&self) -> [f32; 2] {
		self.layout.max
	}

	/// Donor `SetCursorScreenPos`: place the next item without changing the
	/// previous-line record.
	#[doc(hidden)]
	pub fn set_cursor(&mut self, position: [f32; 2]) {
		self.layout.cursor = position;
		self.layout.set_pos = true;
	}

	/// Donor `GetCursorPos`: window-local position of the next item, with
	/// scroll already factored out.
	#[allow(dead_code)]
	pub(crate) fn cursor_pos(&self) -> [f32; 2] {
		[
			self.layout.cursor[0] - self.layout.origin[0],
			self.layout.cursor[1] - self.layout.origin[1],
		]
	}

	/// Donor `GetCursorPosX`.
	#[allow(dead_code)]
	pub(crate) fn cursor_pos_x(&self) -> f32 {
		self.layout.cursor[0] - self.layout.origin[0]
	}

	/// Donor `GetCursorPosY`.
	#[allow(dead_code)]
	pub(crate) fn cursor_pos_y(&self) -> f32 {
		self.layout.cursor[1] - self.layout.origin[1]
	}

	/// Donor `SetCursorPos`: window-local position, converted back to screen
	/// space against the current scroll.
	#[allow(dead_code)]
	pub(crate) fn set_cursor_pos(&mut self, position: [f32; 2]) {
		self.layout.cursor = [
			self.layout.origin[0] + position[0],
			self.layout.origin[1] + position[1],
		];
		self.layout.set_pos = true;
	}

	/// Donor `SetCursorPosX`.
	#[allow(dead_code)]
	pub(crate) fn set_cursor_pos_x(&mut self, x: f32) {
		self.layout.cursor[0] = self.layout.origin[0] + x;
		self.layout.set_pos = true;
	}

	/// Donor `SetCursorPosY`.
	#[allow(dead_code)]
	pub(crate) fn set_cursor_pos_y(&mut self, y: f32) {
		self.layout.cursor[1] = self.layout.origin[1] + y;
		self.layout.set_pos = true;
	}

	/// Donor `GetContentRegionAvail`: remaining window-local extent from the
	/// cursor to the region's content boundary.
	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn content_region_avail(&self) -> [f32; 2] {
		[
			self.region_bounds.max[0] - self.region_scroll[0] - self.layout.cursor[0],
			self.region_bounds.max[1] - self.region_scroll[1] - self.layout.cursor[1],
		]
	}

	#[allow(dead_code)]
	pub(crate) fn clip(&self) -> Rect {
		self.clip
	}

	/// Donor `ItemSize`: finish the current line, update the content bounds,
	/// and truncate the next cursor position to pixel boundaries. A
	/// non-negative baseline raises the line when the previously recorded
	/// text baseline is higher.
	pub(crate) fn item_size_baseline(&mut self, size: [f32; 2], text_baseline_y: f32) {
		let layout = &mut self.layout;
		let baseline_offset = if text_baseline_y >= 0.0 {
			(layout.curr_text_base - text_baseline_y).max(0.0)
		} else {
			0.0
		};
		let line_y = if layout.same_line {
			layout.prev_line[1]
		} else {
			layout.cursor[1]
		};
		let line_height = layout
			.curr_height
			.max(layout.cursor[1] - line_y + size[1] + baseline_offset);
		layout.prev_line = [layout.cursor[0] + size[0], line_y];
		layout.cursor = [
			(layout.origin[0] + layout.indent).trunc(),
			(line_y + line_height + layout.spacing[1]).trunc(),
		];
		layout.max[0] = layout.max[0].max(layout.prev_line[0]);
		layout.max[1] = layout.max[1].max(layout.cursor[1] - layout.spacing[1]);
		layout.prev_height = line_height;
		layout.curr_height = 0.0;
		layout.prev_text_base = layout.curr_text_base.max(text_baseline_y);
		layout.curr_text_base = 0.0;
		layout.same_line = false;
		layout.set_pos = false;
		if layout.horizontal {
			self.same_line(0.0, -1.0);
		}
	}

	/// `ItemSize` without a baseline override.
	pub(crate) fn item_size(&mut self, size: [f32; 2]) {
		self.item_size_baseline(size, -1.0);
	}

	/// Donor `NewLine`: close the current line, preserving a partial line's
	/// height or producing a font-sized empty line. LayoutType is backed up
	/// and restored — a newline does not cancel horizontal layout.
	#[allow(dead_code)]
	pub(crate) fn new_line(&mut self) {
		let horizontal = self.layout.horizontal;
		self.layout.horizontal = false;
		self.layout.same_line = false;
		let size = if self.layout.curr_height > 0.0 {
			[0.0; 2]
		} else {
			[0.0, self.layout.font_size]
		};
		self.item_size(size);
		self.layout.horizontal = horizontal;
	}

	/// Donor `DC.LayoutType`: horizontal mode makes every `ItemSize` end in
	/// `SameLine`, so items run along the row instead of down the column.
	#[allow(dead_code)]
	pub(crate) fn set_horizontal_layout(&mut self, horizontal: bool) {
		self.layout.horizontal = horizontal;
	}

	/// Donor `Spacing`: advance by one item's vertical spacing.
	#[allow(dead_code)]
	pub(crate) fn spacing(&mut self) {
		self.item_size([0.0; 2]);
	}

	/// Donor `Dummy`: reserve an invisible item and return its bounds.
	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn dummy(&mut self, size: [f32; 2]) -> Rect {
		self.item_rect(size)
	}

	/// Donor `AlignTextToFramePadding`: raise the current line to frame
	/// height and record the frame's text baseline offset.
	#[allow(dead_code)]
	pub(crate) fn align_text_to_frame_padding(&mut self) {
		let layout = &mut self.layout;
		layout.curr_height = layout
			.curr_height
			.max(layout.font_size + layout.frame_padding_y * 2.0);
		layout.curr_text_base = layout.curr_text_base.max(layout.frame_padding_y);
	}

	/// Donor `SameLine`: return to the previous line after explicit offset
	/// handling. A negative spacing uses the item spacing only when no explicit
	/// horizontal offset is supplied.
	#[allow(dead_code)]
	pub(crate) fn same_line(&mut self, offset_from_start_x: f32, spacing_w: f32) {
		let layout = &mut self.layout;
		let spacing = if offset_from_start_x != 0.0 {
			spacing_w.max(0.0)
		} else if spacing_w < 0.0 {
			layout.spacing[0]
		} else {
			spacing_w
		};
		layout.cursor = if offset_from_start_x != 0.0 {
			[
				layout.origin[0] + offset_from_start_x + spacing,
				layout.prev_line[1],
			]
		} else {
			[layout.prev_line[0] + spacing, layout.prev_line[1]]
		};
		layout.curr_height = layout.prev_height;
		layout.curr_text_base = layout.prev_text_base;
		layout.same_line = true;
	}

	/// Rect consumed by the next item, followed by donor cursor advancement.
	/// Consuming an item clears the pending `set_next_item_width`, matching the
	/// donor's `NextItemData::ClearFlags` inside `ItemAdd`.
	pub fn item_rect(&mut self, size: [f32; 2]) -> Rect {
		self.next_item_width = None;
		let rect = Rect {
			min: self.layout.cursor,
			max: [
				self.layout.cursor[0] + size[0],
				self.layout.cursor[1] + size[1],
			],
		};
		self.item_size(size);
		rect
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn indent(&mut self, width: f32) {
		let layout = &mut self.layout;
		layout.indent += if width == 0.0 {
			layout.indent_spacing
		} else {
			width
		};
		layout.cursor[0] = layout.origin[0] + layout.indent;
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn unindent(&mut self, width: f32) {
		let layout = &mut self.layout;
		layout.indent -= if width == 0.0 {
			layout.indent_spacing
		} else {
			width
		};
		layout.cursor[0] = layout.origin[0] + layout.indent;
	}

	/// Temporarily inset the right content edge so nested cards keep
	/// symmetrical left/right padding for both rows and nested headers.
	#[doc(hidden)]
	pub fn with_right_inset<T>(&mut self, inset: f32, body: impl FnOnce(&mut Self) -> T) -> T {
		let saved = self.region_bounds.max[0];
		self.region_bounds.max[0] = (saved - inset).max(self.region_bounds.min[0]);
		let out = body(self);
		self.region_bounds.max[0] = saved;
		out
	}

	/// Donor `SetNextItemWidth`: width consumed by the next item only.
	#[allow(dead_code)]
	pub fn set_next_item_width(&mut self, width: f32) {
		self.next_item_width = Some(width);
	}

	/// Donor `PushItemWidth`: zero restores the region default.
	#[allow(dead_code)]
	pub(crate) fn push_item_width(&mut self, width: f32) {
		let layout = &mut self.layout;
		layout.item_width_stack.push(layout.item_width);
		layout.item_width = if width == 0.0 {
			layout.item_width_default
		} else {
			width
		};
		self.next_item_width = None;
	}

	/// Donor `PushMultiItemsWidths`: split `full_width` across `components`
	/// same-line items, reserving inner spacing between them.
	#[allow(dead_code)]
	pub(crate) fn push_multi_items_widths(&mut self, components: usize, full_width: f32) {
		debug_assert!(components > 0);
		let layout = &mut self.layout;
		layout.item_width_stack.push(layout.item_width);
		let items = full_width - layout.inner_spacing_x * (components - 1) as f32;
		let mut previous = items;
		for index in (1..components).rev() {
			let next = (items * index as f32 / components as f32).trunc();
			layout.item_width_stack.push((previous - next).max(1.0));
			previous = next;
		}
		layout.item_width = previous.max(1.0);
		self.next_item_width = None;
	}

	/// Donor `PopItemWidth`: restore the previous width; an empty stack is a
	/// no-op like the donor's user-error path.
	#[allow(dead_code)]
	pub(crate) fn pop_item_width(&mut self) {
		if let Some(width) = self.layout.item_width_stack.pop() {
			self.layout.item_width = width;
		}
	}

	/// Donor `CalcItemWidth`: a pending `set_next_item_width` wins; negative
	/// widths extend from the available content region.
	#[allow(dead_code)]
	pub(crate) fn calc_item_width(&self) -> f32 {
		let width = self.next_item_width.unwrap_or(self.layout.item_width);
		let width = if width < 0.0 {
			(self.content_region_avail()[0] + width).max(1.0)
		} else {
			width
		};
		width.trunc()
	}

	/// Donor `CalcItemSize`: zero takes the per-axis default, negative values
	/// extend from the available content region with a 4-pixel floor.
	pub(crate) fn calc_item_size(&self, size: [f32; 2], default: [f32; 2]) -> [f32; 2] {
		let avail = if size[0] < 0.0 || size[1] < 0.0 {
			Some(self.content_region_avail())
		} else {
			None
		};
		std::array::from_fn(|axis| {
			if size[axis] == 0.0 {
				default[axis]
			} else if size[axis] < 0.0 {
				(avail.expect("avail computed when a size component is negative")[axis] + size[axis])
					.max(4.0)
			} else {
				size[axis]
			}
		})
	}

	/// Scoped `BeginChild`: reserve the region at the current cursor, give the
	/// child an independent layout, intersect its clip with the parent, and push
	/// its ID namespace for the submitted items. Like `BeginChildEx`, a zero
	/// size axis fills the available content region and a negative axis is
	/// relative to it.
	/// `BeginChild` with the scrolling subset of window flags.
	pub(crate) fn with_child_flags<T>(
		&mut self,
		label: &str,
		size: [f32; 2],
		flags: RegionFlags,
		submit: impl FnOnce(&mut Self) -> T,
	) -> T {
		let avail = self.content_region_avail();
		let size = self.calc_item_size(size, avail);
		let bounds = self.item_rect(size);
		let parent_clip = self.clip;
		let parent_layout = self.layout.clone();
		let parent_bounds = self.region_bounds;
		let parent_scroll = self.region_scroll;
		let parent_wheel = self.region_wheel;
		let child_id = self.id(label);
		let parent_region = self.region;
		let order = self.next_region_order;
		self.next_region_order += 1;
		self.with_id(label, |frame| {
			frame.region = child_id;
			let outer_clip = bounds.intersection(parent_clip).unwrap_or(EMPTY_CLIP);
			let mut content_bounds = bounds;
			if !flags.no_scrollbar
				&& let Some(style) = frame.context.scrollbar_style
				&& let Some(state) = frame.context.scroll.get(&child_id)
			{
				let [width, height] = [bounds.width(), bounds.height()];
				let gutter = style.size + style.gap.max(0.0);
				let mut vertical = state.content[1] > height;
				let horizontal = state.content[0] > width - if vertical { gutter } else { 0.0 };
				vertical |= horizontal && state.content[1] > height - gutter;
				if vertical {
					content_bounds.max[0] = (bounds.max[0] - gutter).max(bounds.min[0]);
				}
				if horizontal {
					content_bounds.max[1] = (bounds.max[1] - gutter).max(bounds.min[1]);
				}
			}
			let scroll = frame.context.begin_scroll(child_id, content_bounds);
			if !flags.no_scrollbar {
				let top_inset = frame
					.context
					.scrollbar_style
					.map_or(0.0, |s| s.vertical_top_inset.max(0.0));
				// Each track stops at the other gutter; the shared corner is not draggable.
				let right = Rect::new(
					[
						bounds.min[0],
						(bounds.min[1] + top_inset).min(content_bounds.max[1]),
					],
					[bounds.max[0], content_bounds.max[1]],
				);
				let bottom = Rect::new(bounds.min, [content_bounds.max[0], bounds.max[1]]);
				frame.context.active_seen |=
					frame
						.context
						.scrollbar_ex(1, child_id, right, outer_clip, frame.clicked);
				frame.context.active_seen |=
					frame
						.context
						.scrollbar_ex(0, child_id, bottom, outer_clip, frame.clicked);
			}
			frame.region_bounds = content_bounds;
			frame.clip = content_bounds
				.intersection(parent_clip)
				.unwrap_or(EMPTY_CLIP);
			frame.region_wheel = !flags.no_scroll_with_mouse;
			let scroll = frame
				.context
				.scroll
				.get(&child_id)
				.map(|state| state.scroll)
				.unwrap_or(scroll);
			frame.region_scroll = scroll;
			let width = content_bounds.max[0] - content_bounds.min[0];
			let width_default = if width > 0.0 {
				(width * 0.65).trunc()
			} else {
				(parent_layout.font_size * 16.0).trunc()
			};
			let mut layout = Layout::new(
				[bounds.min[0] - scroll[0], bounds.min[1] - scroll[1]],
				width_default,
			);
			layout.spacing = parent_layout.spacing;
			layout.indent_spacing = parent_layout.indent_spacing;
			layout.font_size = parent_layout.font_size;
			layout.frame_padding_y = parent_layout.frame_padding_y;
			layout.inner_spacing_x = parent_layout.inner_spacing_x;
			frame.layout = layout;
			let result = submit(frame);
			let region = ScrollRegion {
				id: child_id,
				bounds,
				origin: frame.layout.origin,
				content_max: frame.layout.max,
				step: wheel_step(bounds, frame.layout.font_size),
				order,
				wheel: frame.region_wheel,
			};
			frame.clip = parent_clip;
			frame.layout = parent_layout;
			frame.region = parent_region;
			frame.region_bounds = parent_bounds;
			frame.region_scroll = parent_scroll;
			frame.region_wheel = parent_wheel;
			frame.regions.push(region);
			result
		})
	}

	pub fn with_child<T>(
		&mut self,
		label: &str,
		size: [f32; 2],
		submit: impl FnOnce(&mut Self) -> T,
	) -> T {
		self.with_child_flags(label, size, RegionFlags::default(), submit)
	}

	/// Register an item for keyboard navigation, like the donor's
	/// `NavProcessItem` call inside `ItemAdd`: keeps `nav_rect` tracking the
	/// focused item and feeds init/move/tabbing scoring. `rect` is the
	/// item's absolute rectangle; the returned rect is the same item in the
	/// region's content space. Nav registration runs even when the item is
	/// clipped, matching the donor.
	pub(crate) fn nav_item(&mut self, id: u32, rect: Rect, inputable: bool) -> Rect {
		let content = Rect {
			min: [
				rect.min[0] - self.region_bounds.min[0] + self.region_scroll[0],
				rect.min[1] - self.region_bounds.min[1] + self.region_scroll[1],
			],
			max: [
				rect.max[0] - self.region_bounds.min[0] + self.region_scroll[0],
				rect.max[1] - self.region_bounds.min[1] + self.region_scroll[1],
			],
		};
		let scope = if self.focus_scope_stack.len() > 1 {
			self.current_focus_scope()
		} else {
			self.id_seed
		};
		let in_popup = self.popup_depth > 0;
		let context = &mut self.context;
		let item = NavItem {
			id,
			region: self.region,
			scope,
			rect: content,
			inputable,
			item_flags: self.item_flags,
		};
		context.last_item = Some(item);
		context.active_seen |= context.active == Some(id);
		if context.nav_id == id || context.nav_scoring || context.nav_init_request {
			context.nav_process_item(item, rect, in_popup);
		}
		content
	}

	/// Donor `SetItemDefaultFocus`: when an init request is pending, make
	/// the last submitted item the focused one instead of the first.
	#[allow(dead_code)]
	pub fn set_item_default_focus(&mut self) {
		let context = &mut self.context;
		if !context.nav_init_request {
			return;
		}
		if let Some(item) = context.last_item {
			context.nav_init_result = Some(item);
			context.nav_init_request = false;
			context.scroll_to_rect(item.region, item.rect);
		}
	}

	/// Donor `SetKeyboardFocusHere`: queue a focus-API tabbing request
	/// landing `offset` stops ahead and activating whatever it lands on.
	/// A negative offset resolves to the last submitted item.
	#[allow(dead_code)]
	pub fn set_keyboard_focus_here(&mut self, offset: i32) {
		let context = &mut self.context;
		context.nav_submitted = true;
		context.nav_scoring = true;
		context.nav_tabbing = true;
		context.nav_focus_api = true;
		context.nav_move_activate = true;
		context.nav_result = None;
		context.nav_tabbing_first = None;
		context.nav_result_dist = (f32::MAX, f32::MAX);
		if offset < 0 {
			context.nav_result = context.last_item;
			context.nav_tabbing_dir = 0;
			context.nav_tabbing_counter = 0;
		} else {
			context.nav_tabbing_dir = 1;
			context.nav_tabbing_counter = offset + 1;
		}
	}

	pub(super) fn is_occluded_by_popup(&self) -> bool {
		if self.in_tooltip {
			return false;
		}
		let pos = self.context.position;
		self
			.context
			.open_popups
			.iter()
			.skip(self.popup_depth)
			.any(|p| p.has_rect && p.rect.contains(pos))
	}

	pub(super) fn is_occluded_by_window(&self) -> bool {
		if self.popup_depth > 0 || self.in_tooltip {
			return false;
		}
		self.current_window_no_mouse
			|| self
				.context
				.windows
				.occluded_above(self.current_window_z, self.context.position)
	}

	pub(super) fn item_hoverable(&mut self, id: u32, rect: Rect, allow_overlap: bool) -> bool {
		if self.disabled_depth > 0 || self.is_occluded_by_popup() || self.is_occluded_by_window() {
			return false;
		}
		let context = &self.context;
		// A mouse-held active (button press, drag) blocks other hovers; a
		// persistent non-held active like a focused text field does not —
		// otherwise items can never hover while a field keeps focus.
		let held_active = context.active.is_some_and(|active| {
			active != id
				&& context.active_mouse_button >= 0
				&& context.mouse_down[context.active_mouse_button as usize]
		});
		if !self.clip.contains(context.position)
			|| !rect.contains(context.position)
			|| (!self.hovered_allows_overlap && self.hovered.is_some_and(|hovered| hovered != id))
			|| held_active
		{
			return false;
		}
		self.hovered = Some(id);
		self.hovered_allows_overlap = allow_overlap;
		!allow_overlap || context.hovered_prev == Some(id)
	}

	pub(super) fn record_item_status(&mut self, id: u32, rect: Rect, hovered: bool, edited: bool) {
		self.record_item_status_clipped(id, rect, self.clip, hovered, edited);
	}

	pub(super) fn record_item_status_clipped(
		&mut self,
		id: u32,
		rect: Rect,
		clip_rect: Rect,
		hovered: bool,
		edited: bool,
	) {
		let ctx = &self.context;
		let active = ctx.active == Some(id);
		let activated = active && ctx.active_just_activated;
		let deactivated = ctx.deactivated_id == Some(id) || (!active && ctx.active_prev == Some(id));
		let deactivated_after_edit = ctx.deactivated_after_edit_id == Some(id);
		let hovered_rect = self.disabled_depth == 0
			&& !self.is_occluded_by_popup()
			&& !self.is_occluded_by_window()
			&& clip_rect.contains(ctx.position)
			&& rect.contains(ctx.position);
		self.last_status = LastItemStatus {
			id,
			rect,
			clip_rect,
			hovered,
			hovered_rect,
			active,
			focused: ctx.nav_id == id && id != 0,
			edited,
			activated,
			deactivated,
			deactivated_after_edit,
		};
	}

	/// Write text to the OS clipboard (and local clipboard cache).
	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn set_clipboard_text(&mut self, text: String) {
		self.context.clipboard_text = text.clone();
		self.context.clipboard_write = Some(text);
	}

	/// Last clipboard text supplied via [`Context::provide_clipboard`] or
	/// written via [`Self::set_clipboard_text`].
	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn clipboard_text(&self) -> &str {
		&self.context.clipboard_text
	}

	/// Request an OS clipboard read after this frame finishes.
	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn request_clipboard_read(&mut self) {
		self.context.clipboard_read_requested = true;
	}

	pub(super) fn clipper_cursor_y(&self) -> f32 {
		if let Some(table) = self.active_table.as_ref() {
			table.row_max_y
		} else {
			self.layout.cursor[1]
		}
	}

	pub(super) fn clipper_visible_clip(&self) -> Rect {
		self.table_body_clip().unwrap_or(self.clip)
	}

	pub(super) fn clipper_nav_y_range(&self) -> Option<(f32, f32)> {
		if self.context.nav_scoring {
			let r = self.context.nav_scoring_rect;
			if r.max[1] > r.min[1] {
				return Some((r.min[1], r.max[1]));
			}
		}
		if self.context.nav_id != 0 && self.context.nav_region == self.region {
			let y0 = self.layout.origin[1] + self.context.nav_rect.min[1];
			let y1 = self.layout.origin[1] + self.context.nav_rect.max[1];
			if y1 > y0 {
				return Some((y0, y1));
			}
		}
		None
	}

	pub(super) fn clipper_seek_y(&mut self, target_y: f32, item_h: f32) {
		if self.active_table.is_some() {
			self.table_clipper_seek(target_y, item_h);
		} else {
			if target_y > self.layout.cursor[1] {
				self.layout.cursor[1] = target_y;
			}
			if target_y > self.layout.max[1] {
				self.layout.max[1] = target_y;
			}
			self.layout.same_line = false;
			self.layout.prev_height = item_h;
		}
	}

	pub(super) fn active_draw_mut(&mut self) -> &mut DrawList {
		if let Some(channels) = self.channel_stack.last_mut() {
			return channels.current_mut();
		}
		if self.in_tooltip {
			return &mut self.context.tooltip_draw;
		}
		if let Some(idx) = self.active_popup_draw {
			return &mut self.context.popup_draws[idx];
		}
		if let Some(idx) = self.active_window_draw {
			return &mut self.context.windows.window_draws[idx].1;
		}
		&mut self.context.draw
	}

	pub(super) fn effective_color(&self, color: u32) -> u32 {
		if self.alpha_mul < 1.0 {
			mul_alpha(color, self.alpha_mul)
		} else {
			color
		}
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn style(&self) -> &Style {
		&self.context.style
	}

	#[allow(dead_code)]
	pub(crate) fn frame_height(&self) -> f32 {
		self.layout.font_size + self.context.style.frame_padding[1] * 2.0
	}

	#[allow(dead_code)]
	pub(crate) fn frame_height_with_spacing(&self) -> f32 {
		self.frame_height() + self.layout.spacing[1]
	}

	#[allow(dead_code)]
	pub fn with_disabled<T>(&mut self, disabled: bool, submit: impl FnOnce(&mut Self) -> T) -> T {
		if !disabled {
			return submit(self);
		}
		let prev_alpha = self.alpha_mul;
		self.disabled_depth += 1;
		self.alpha_mul *= self.context.style.disabled_alpha;
		let out = submit(self);
		self.disabled_depth -= 1;
		self.alpha_mul = prev_alpha;
		out
	}

	#[allow(dead_code)]
	pub(crate) fn push_clip_rect(&mut self, rect: Rect, intersect_with_current: bool) {
		self.clip_stack.push(self.clip);
		self.clip = if intersect_with_current {
			self.clip.intersection(rect).unwrap_or(EMPTY_CLIP)
		} else {
			rect
		};
	}

	#[allow(dead_code)]
	pub(crate) fn pop_clip_rect(&mut self) {
		if let Some(prev) = self.clip_stack.pop() {
			self.clip = prev;
		}
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn channels_split(&mut self, count: usize) {
		self.channel_stack.push(DrawChannels::new(count));
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn channels_set_current(&mut self, channel: usize) {
		if let Some(top) = self.channel_stack.last_mut() {
			top.set_current(channel);
		}
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn channels_merge(&mut self) {
		if let Some(top) = self.channel_stack.pop() {
			let dst = self.active_draw_mut();
			for ch in &top.channels {
				dst.append(ch);
			}
		}
	}

	/// Current vertical scroll offset of the active region.
	#[doc(hidden)]
	pub fn scroll_y(&self) -> f32 {
		self.region_scroll[1]
	}

	/// Queue a vertical scroll offset for the active region (`ImGui::SetScrollY`).
	#[doc(hidden)]
	pub fn set_scroll_y(&mut self, y: f32) {
		self.context.set_scroll(self.region, 1, y.max(0.0));
	}

	// --- Item status & mouse query API ---

	#[allow(dead_code)]
	pub fn is_item_hovered(&self) -> bool {
		self.last_status.hovered
	}

	#[allow(dead_code)]
	pub fn is_item_active(&self) -> bool {
		self.last_status.active
	}

	#[allow(dead_code)]
	pub(crate) fn is_item_focused(&self) -> bool {
		self.last_status.focused
	}

	#[allow(dead_code)]
	pub(crate) fn is_item_clicked(&self, button: MouseButton) -> bool {
		self.last_status.hovered && self.is_mouse_clicked(button)
	}

	#[allow(dead_code)]
	pub(crate) fn is_item_activated(&self) -> bool {
		self.last_status.activated
	}

	#[allow(dead_code)]
	pub(crate) fn is_item_deactivated(&self) -> bool {
		self.last_status.deactivated
	}

	#[allow(dead_code)]
	pub fn is_item_deactivated_after_edit(&self) -> bool {
		self.last_status.deactivated_after_edit
	}

	#[allow(dead_code)]
	pub(crate) fn is_item_edited(&self) -> bool {
		self.last_status.edited
	}

	#[allow(dead_code)]
	pub(crate) fn item_rect_min(&self) -> [f32; 2] {
		self.last_status.rect.min
	}

	#[allow(dead_code)]
	pub(crate) fn item_rect_max(&self) -> [f32; 2] {
		self.last_status.rect.max
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn mouse_pos(&self) -> [f32; 2] {
		self.context.position
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn is_mouse_down(&self, button: MouseButton) -> bool {
		self
			.mouse_button_idx(button)
			.is_some_and(|b| self.context.mouse_down[b])
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn is_mouse_clicked(&self, button: MouseButton) -> bool {
		self
			.mouse_button_idx(button)
			.is_some_and(|b| self.context.mouse_clicked[b])
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn is_mouse_double_clicked(&self, button: MouseButton) -> bool {
		self
			.mouse_button_idx(button)
			.is_some_and(|b| self.context.mouse_clicked[b] && self.context.mouse_click_count[b] == 2)
	}

	#[allow(dead_code)]
	pub(crate) fn is_mouse_released(&self, button: MouseButton) -> bool {
		self
			.mouse_button_idx(button)
			.is_some_and(|b| self.context.mouse_released[b])
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn is_mouse_dragging(&self, button: MouseButton, lock_threshold: f32) -> bool {
		let Some(b) = self.mouse_button_idx(button) else {
			return false;
		};
		if !self.context.mouse_down[b] {
			return false;
		}
		let thresh = if lock_threshold < 0.0 {
			6.0
		} else {
			lock_threshold
		};
		self.context.mouse_drag_max_distance_sqr[b] >= thresh * thresh
	}

	#[allow(dead_code)]
	pub(crate) fn mouse_drag_delta(&self, button: MouseButton) -> [f32; 2] {
		let Some(b) = self.mouse_button_idx(button) else {
			return [0.0; 2];
		};
		if !self.context.mouse_down[b] && !self.context.mouse_released[b] {
			return [0.0; 2];
		}
		[
			self.context.position[0] - self.context.mouse_clicked_pos[b][0],
			self.context.position[1] - self.context.mouse_clicked_pos[b][1],
		]
	}

	fn mouse_button_idx(&self, button: MouseButton) -> Option<usize> {
		match button {
			MouseButton::Left => Some(0),
			MouseButton::Right => Some(1),
			MouseButton::Middle => Some(2),
			_ => None,
		}
	}

	/// Donor `ButtonBehavior` (imgui_widgets.cpp:550) over the queued
	/// input state: hover ownership, per-button press policy, held/release
	/// tracking, and nav activation. `rect` is the item's absolute
	/// rectangle; `content` is its region content-space rect used to keep
	/// the nav rect in sync on click-focus. Key-owner arbitration and the
	/// drag-and-drop hold path are not modeled.
	pub(crate) fn button_behavior(
		&mut self,
		id: u32,
		rect: Rect,
		content: Rect,
		flags: u32,
	) -> Behavior {
		use button_flags as bf;
		// Donor reads `LastItemData.ItemFlags` when the item registered
		// itself, `CurrentItemFlags` otherwise; the button flag merges in.
		let mut item_flags = self
			.context
			.last_item
			.filter(|item| item.id == id)
			.map(|item| item.item_flags)
			.unwrap_or(self.item_flags);
		if flags & bf::ALLOW_OVERLAP != 0 {
			item_flags |= item_flags::ALLOW_OVERLAP;
		}
		let flags = bf::with_defaults(flags, item_flags);
		let mut result = Behavior::default();
		let mut hovered = self.item_hoverable(id, rect, item_flags & item_flags::ALLOW_OVERLAP != 0);
		let context = &mut self.context;
		if hovered {
			let mut clicked = -1i32;
			let mut released = -1i32;
			for button in 0..3 {
				if flags & (bf::MOUSE_LEFT << button) != 0 {
					if context.mouse_clicked[button] && clicked < 0 {
						clicked = button as i32;
					}
					if context.mouse_released[button] && released < 0 {
						released = button as i32;
					}
				}
			}
			if clicked >= 0 && context.active != Some(id) {
				let region = self.region;
				let scope = self.id_seed;
				if flags & (bf::PRESSED_ON_CLICK_RELEASE | bf::PRESSED_ON_CLICK_RELEASE_ANYWHERE) != 0 {
					context.set_active(id, ActiveSource::Mouse, clicked as i8, rect.min);
					// Clicking moves keyboard focus without revealing it.
					if flags & bf::NO_NAV_FOCUS == 0 {
						context.set_nav(NavItem {
							id,
							region,
							scope,
							rect: content,
							inputable: false,
							item_flags,
						});
					}
				}
				if flags & bf::PRESSED_ON_CLICK != 0
					|| (flags & bf::PRESSED_ON_DOUBLE_CLICK != 0
						&& context.mouse_click_count[clicked as usize] == 2)
				{
					result.pressed = true;
					if flags & bf::NO_HOLDING_ACTIVE_ID != 0 {
						context.active = None;
						context.active_source = ActiveSource::None;
					} else {
						context.set_active(id, ActiveSource::Mouse, clicked as i8, rect.min);
					}
					if flags & bf::NO_NAV_FOCUS == 0 {
						context.set_nav(NavItem {
							id,
							region,
							scope,
							rect: content,
							inputable: false,
							item_flags,
						});
					}
				}
				if flags & bf::PRESSED_ON_RELEASE != 0 && flags & bf::NO_HOLDING_ACTIVE_ID == 0 {
					context.set_active(id, ActiveSource::Mouse, clicked as i8, rect.min);
				}
			}
			if released >= 0 && flags & bf::PRESSED_ON_RELEASE != 0 {
				// Repeat mode trumps the on-release report.
				let repeated = item_flags & item_flags::BUTTON_REPEAT != 0
					&& context.mouse_down_frames[released as usize] >= NAV_REPEAT_DELAY;
				if !repeated {
					result.pressed = true;
				}
				context.clear_active(id);
			}
			if context.active == Some(id) && item_flags & item_flags::BUTTON_REPEAT != 0 {
				let button = context.active_mouse_button;
				if button >= 0 {
					let frames = context.mouse_down_frames[button as usize];
					if frames > NAV_REPEAT_DELAY
						&& (frames - NAV_REPEAT_DELAY).is_multiple_of(NAV_REPEAT_RATE)
					{
						result.pressed = true;
					}
				}
			}
			if result.pressed {
				context.nav_cursor_visible = false;
			}
		}

		// Navigation reporting: the focused item counts as hovered and a
		// queued or key-driven activation presses it.
		if context.nav_id == id && context.nav_cursor_visible && flags & bf::NO_HOVERED_ON_FOCUS == 0 {
			hovered = true;
		}
		if context.nav_activate_down == Some(id) && context.nav_activate == Some(id) {
			result.pressed = true;
			context.set_active(id, ActiveSource::Keyboard, -1, rect.min);
			context.nav_activate = None;
		}
		result.hovered = hovered;

		// Donor's `if (g.ActiveId == id)` tail: hold while the owning
		// button is down, then fire on the release policy.
		if context.active == Some(id) {
			context.active_seen = true;
			match context.active_source {
				ActiveSource::Mouse => {
					let button = context.active_mouse_button;
					if button < 0 {
						context.active = None;
						context.active_source = ActiveSource::None;
					} else if context.mouse_down[button as usize] {
						result.held = true;
					} else {
						let button = button as usize;
						let release_in = hovered && flags & bf::PRESSED_ON_CLICK_RELEASE != 0;
						let release_anywhere = flags & bf::PRESSED_ON_CLICK_RELEASE_ANYWHERE != 0;
						let double_release = flags & bf::PRESSED_ON_DOUBLE_CLICK != 0
							&& context.mouse_released[button]
							&& context.mouse_click_count[button] == 2;
						let repeated = item_flags & item_flags::BUTTON_REPEAT != 0
							&& context.mouse_down_frames[button] >= NAV_REPEAT_DELAY;
						if (release_in || release_anywhere) && !double_release && !repeated {
							result.pressed = true;
						}
						context.active = None;
						context.active_source = ActiveSource::None;
						context.active_mouse_button = -1;
					}
				}
				ActiveSource::Keyboard => {
					if context.nav_activate_down == Some(id) {
						result.held = true;
					} else {
						context.active = None;
						context.active_source = ActiveSource::None;
						context.active_mouse_button = -1;
					}
				}
				ActiveSource::None => {}
			}
		}
		result
	}

	/// Default button with a square frame, activated by mouse or the nav
	/// cursor. Colors are ordered normal, hovered and held. The caller
	/// supplies the white texel.
	pub fn button(&mut self, label: &str, rect: Rect, white: Texel, colors: [u32; 3]) -> bool {
		let id = self.id(label);
		let content = self.nav_item(id, rect, false);
		// Donor ItemSize always extends CursorMaxPos, even for widgets that
		// place their rectangle explicitly.
		self.layout.max[0] = self.layout.max[0].max(rect.max[0]);
		self.layout.max[1] = self.layout.max[1].max(rect.max[1]);
		// Donor ItemAdd clip early-out: clipped items are skipped unless
		// they are active or navigation-relevant this frame.
		if !rect.intersects(self.clip)
			&& self.context.active != Some(id)
			&& self.context.active_prev != Some(id)
			&& self.context.nav_id != id
			&& self.context.nav_activate != Some(id)
		{
			return false;
		}
		let behavior = self.button_behavior(id, rect, content, 0);
		let context = &mut self.context;
		let color = if behavior.hovered || behavior.held {
			colors[if behavior.held { 2 } else { 1 }]
		} else {
			colors[0]
		};
		let pressed = behavior.pressed;
		let show_nav_cursor = context.nav_cursor_visible && context.nav_id == id;
		self.record_item_status(id, rect, behavior.hovered, pressed);
		self.filled_rect(rect, white, color);
		// Donor `RenderNavCursor`: the focused item gets the nav highlight
		// overlay while the cursor is visible.
		if show_nav_cursor {
			self.filled_rect(rect, white, NAV_CURSOR_COLOR);
		}
		pressed
	}

	/// Draw a filled rectangle without submitting an interactive item.
	pub fn filled_rect(&mut self, rect: Rect, white: Texel, color: u32) {
		let uv = Rect {
			min: white.uv,
			max: white.uv,
		};
		let color = self.effective_color(color);
		let clip = self.clip;
		self
			.active_draw_mut()
			.quad(rect, uv, color, white.texture, clip);
	}

	#[allow(dead_code)]
	pub fn rect_filled_rounded(
		&mut self,
		rect: Rect,
		color: u32,
		rounding: f32,
		corners: RoundCorners,
		white: Texel,
	) {
		let color = self.effective_color(color);
		let clip = self.clip;
		self
			.active_draw_mut()
			.rect_filled_rounded(rect, color, rounding, corners, white, clip);
	}

	#[allow(dead_code)]
	pub fn rect_stroke(
		&mut self,
		rect: Rect,
		color: u32,
		rounding: f32,
		corners: RoundCorners,
		thickness: f32,
		white: Texel,
	) {
		let color = self.effective_color(color);
		let clip = self.clip;
		self
			.active_draw_mut()
			.rect_stroke(rect, color, rounding, corners, thickness, white, clip);
	}

	/// Render a widget frame with optional rounding and border, matching
	/// `imgui.cpp::ImGui::RenderFrame`.
	#[allow(dead_code)]
	pub(crate) fn render_frame(
		&mut self,
		rect: Rect,
		fill: u32,
		borders: bool,
		rounding: f32,
		white: Texel,
	) {
		self.rect_filled_rounded(rect, fill, rounding, RoundCorners::ALL, white);
		let border_size = self.context.style.frame_border_size;
		let border_col = self.context.style.colors.border;
		if borders && border_size > 0.0 {
			self.rect_stroke(
				rect,
				border_col,
				rounding,
				RoundCorners::ALL,
				border_size,
				white,
			);
		}
	}

	#[allow(dead_code)]
	pub fn line(&mut self, a: [f32; 2], b: [f32; 2], color: u32, thickness: f32, white: Texel) {
		let color = self.effective_color(color);
		let clip = self.clip;
		self
			.active_draw_mut()
			.line(a, b, color, thickness, white, clip);
	}

	/// Append a filled circle using the atlas's solid-color texel.
	pub fn circle_filled(
		&mut self,
		center: [f32; 2],
		radius: f32,
		color: u32,
		segments: usize,
		white: Texel,
	) {
		let color = self.effective_color(color);
		let clip = self.clip;
		self
			.active_draw_mut()
			.circle_filled(center, radius, color, segments, white, clip);
	}

	/// Append a circle outline using the atlas's solid-color texel.
	pub fn circle_stroke(
		&mut self,
		center: [f32; 2],
		radius: f32,
		color: u32,
		segments: usize,
		thickness: f32,
		white: Texel,
	) {
		let color = self.effective_color(color);
		let clip = self.clip;
		self
			.active_draw_mut()
			.circle_stroke(center, radius, color, segments, thickness, white, clip);
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn arrow(&mut self, pos: [f32; 2], size: f32, color: u32, dir: Dir, white: Texel) {
		let color = self.effective_color(color);
		let clip = self.clip;
		self
			.active_draw_mut()
			.arrow(pos, size, color, dir, white, clip);
	}

	#[allow(dead_code)]
	pub(crate) fn checkmark(&mut self, pos: [f32; 2], size: f32, color: u32, white: Texel) {
		let color = self.effective_color(color);
		let clip = self.clip;
		self
			.active_draw_mut()
			.checkmark(pos, size, color, white, clip);
	}

	#[allow(dead_code)]
	pub(crate) fn quad_multicolor(&mut self, rect: Rect, colors: [u32; 4], white: Texel) {
		let colors = colors.map(|c| self.effective_color(c));
		let uv = Rect::new(white.uv, white.uv);
		let clip = self.clip;
		self
			.active_draw_mut()
			.quad_multicolor(rect, uv, colors, white.texture, clip);
	}

	/// Fill a convex polygon with points in clockwise screen order.
	pub fn convex_poly_filled(&mut self, points: &[[f32; 2]], color: u32, white: Texel) {
		let color = self.effective_color(color);
		let clip = self.clip;
		self
			.active_draw_mut()
			.convex_poly_filled(points, color, white, clip, true);
	}

	/// Fill a watertight solid convex polygon with no 0.5px anti-aliased edge
	/// inset (prevents hairline background bleed between shared 3D mesh edges).
	pub fn convex_poly_filled_solid(&mut self, points: &[[f32; 2]], color: u32, white: Texel) {
		let color = self.effective_color(color);
		let clip = self.clip;
		self
			.active_draw_mut()
			.convex_poly_filled(points, color, white, clip, false);
	}

	/// Fill a triangle with interpolated vertex colors and no AA fringe on shared edges.
	#[allow(dead_code)]
	pub(crate) fn triangle_filled_multicolor(
		&mut self,
		points: [[f32; 2]; 3],
		colors: [u32; 3],
		white: Texel,
	) {
		let colors = colors.map(|color| self.effective_color(color));
		let clip = self.clip;
		self
			.active_draw_mut()
			.triangle_filled_multicolor(points, colors, white, clip);
	}

	/// Stroke connected segments and optionally join the last point to the first.
	pub fn polyline(
		&mut self,
		points: &[[f32; 2]],
		color: u32,
		closed: bool,
		thickness: f32,
		white: Texel,
	) {
		let color = self.effective_color(color);
		let clip = self.clip;
		self
			.active_draw_mut()
			.polyline(points, color, closed, thickness, white, clip);
	}

	/// Draw a single centered text line with each glyph corner mapped into
	/// display space. The mapping receives coordinates relative to the line center.
	pub fn projected_label(
		&mut self,
		label: &str,
		font: &Font,
		size: f32,
		color: u32,
		project: impl Fn([f32; 2]) -> [f32; 2],
	) {
		font.layout_centered_line(label, size, |rect, uv| {
			let [x0, y0] = rect.min();
			let [x1, y1] = rect.max();
			let points = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(&project);
			self.quad_textured_points(points, uv, color, font.white_texel().texture);
		});
	}

	pub(crate) fn quad_textured_points(
		&mut self,
		positions: [[f32; 2]; 4],
		uv: Rect,
		color: u32,
		texture: TextureId,
	) {
		let color = self.effective_color(color);
		let clip = self.clip;
		self
			.active_draw_mut()
			.quad_textured_points(positions, uv, color, texture, clip);
	}

	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn label_ellipsis(
		&mut self,
		label: &str,
		font: &Font,
		size: f32,
		bounds: Rect,
		align: [f32; 2],
		color: u32,
	) {
		let text = visible_label(label);
		let color = self.effective_color(color);
		if !text.is_empty() && color >> 24 != 0 {
			let clip = self.clip;
			let draw = self.active_draw_mut();
			font.draw_label_ellipsis(text, size, bounds, align, clip, |rect, uv| {
				draw.quad(rect, uv, color, font.white.texture, clip);
			});
		}
	}

	/// Draw one icon/glyph centered by its exact visible ink bounds inside `target`.
	#[allow(dead_code)]
	#[doc(hidden)]
	pub fn icon_centered(
		&mut self,
		codepoint: char,
		font: &Font,
		size: f32,
		target: Rect,
		color: u32,
	) {
		let color = self.effective_color(color);
		if color >> 24 != 0 {
			let clip = self.clip;
			let draw = self.active_draw_mut();
			font.draw_glyph_centered(codepoint, size, target, clip, |rect, uv| {
				draw.quad(rect, uv, color, font.white.texture, clip);
			});
		}
	}

	/// Layout-owned button. This combines `item_rect` with the explicit
	/// rectangle button used by the current viewer bridge. A zero width uses
	/// `calc_item_width` and a zero height uses the framed-text height, like
	/// `ButtonEx`.
	#[doc(hidden)]
	pub fn button_sized(
		&mut self,
		label: &str,
		size: [f32; 2],
		white: Texel,
		colors: [u32; 3],
	) -> bool {
		let default = [
			self.calc_item_width(),
			self.layout.font_size + self.layout.frame_padding_y * 2.0,
		];
		let size = self.calc_item_size(size, default);
		let rect = self.item_rect(size);
		self.button(label, rect, white, colors)
	}

	/// Image with the donor's top-left UV convention and neutral tint.
	pub fn image(&mut self, rect: Rect, texture: TextureId) {
		if rect.intersects(self.clip) {
			let uv = Rect {
				min: [0.0; 2],
				max: [1.0; 2],
			};
			let color = self.effective_color(u32::MAX);
			let clip = self.clip;
			self.active_draw_mut().quad(rect, uv, color, texture, clip);
		}
	}

	/// Layout-owned image. Zero and negative size components follow
	/// `CalcItemSize`; a zero component resolves to itself, leaving a
	/// zero-size item.
	#[doc(hidden)]
	pub fn image_sized(&mut self, size: [f32; 2], texture: TextureId) {
		let size = self.calc_item_size(size, size);
		let rect = self.item_rect(size);
		self.image(rect, texture);
	}

	pub fn label(
		&mut self,
		label: &str,
		font: &Font,
		size: f32,
		bounds: Rect,
		align: [f32; 2],
		color: u32,
	) {
		self.label_wrapped(
			label,
			font,
			size,
			TextArea {
				bounds,
				align,
				wrap_width: 0.0,
			},
			color,
		);
	}

	pub(crate) fn label_wrapped(
		&mut self,
		label: &str,
		font: &Font,
		size: f32,
		area: TextArea,
		color: u32,
	) {
		self.draw_text(visible_label(label), font, size, area, color);
	}

	fn draw_text(&mut self, text: &str, font: &Font, size: f32, area: TextArea, color: u32) {
		let color = self.effective_color(color);
		if !text.is_empty() && color >> 24 != 0 {
			let clip = self.clip;
			let draw = self.active_draw_mut();
			font.draw_label_wrapped(text, size, area, clip, |rect, uv| {
				draw.quad(rect, uv, color, font.white.texture, clip);
			});
		}
	}

	#[allow(dead_code)]
	pub fn text_wrapped(&mut self, text: &str, font: &Font, size: f32, wrap_width: f32, color: u32) {
		let text_size = font.measure_wrapped(text, size, wrap_width);
		let bounds = self.item_rect(text_size);
		self.draw_text(
			text,
			font,
			size,
			TextArea {
				bounds,
				align: [0.0; 2],
				wrap_width,
			},
			color,
		);
	}

	#[allow(dead_code)]
	pub(crate) fn draw_data(&self) -> (Display, &DrawList) {
		(self.display, &self.context.draw)
	}

	/// Merge all popup and tooltip overlay draw lists in strict Z-order onto
	/// the main draw list and return the final draw data for submission.
	#[allow(dead_code)]
	pub(crate) fn finish(&mut self) -> (Display, &DrawList) {
		if !self.overlays_merged {
			self.overlays_merged = true;
			let mut windows = std::mem::take(&mut self.context.windows.window_draws);
			windows.sort_by_key(|(z, _)| *z);
			for (_, layer) in &windows {
				self.context.draw.append(layer);
			}
			let popups = std::mem::take(&mut self.context.popup_draws);
			for layer in &popups {
				self.context.draw.append(layer);
			}
			let tooltip = std::mem::take(&mut self.context.tooltip_draw);
			self.context.draw.append(&tooltip);
		}
		(self.display, &self.context.draw)
	}
}

impl Drop for Frame<'_> {
	fn drop(&mut self) {
		self.context.hovered_prev = self.hovered;
		if self.context.text_input_area.is_none() {
			self.context.end_text_input();
		}
		// Donor NewFrame GC: an id that was already active last frame and
		// was not kept alive this frame is cleared; a same-frame claim
		// survives through `SetActiveID`'s own keep-alive.
		if !self.context.active_seen && self.context.active == self.context.active_prev {
			self.context.active = None;
		}
		if let Some(root) = self.regions.first_mut() {
			root.origin = self.layout.origin;
			root.content_max = self.layout.max;
		}
		let regions = std::mem::take(&mut self.regions);
		for region in regions {
			let content = [
				region.content_max[0] - region.origin[0],
				region.content_max[1] - region.origin[1],
			];
			let state = self.context.scroll.entry(region.id).or_default();
			state.bounds = region.bounds;
			state.step = region.step;
			state.order = region.order;
			state.content = content;
			state.wheel = region.wheel;
		}
	}
}

fn wheel_step(bounds: Rect, font_size: f32) -> [f32; 2] {
	[
		(2.0 * font_size)
			.min((bounds.max[0] - bounds.min[0]) * 0.67)
			.trunc(),
		(5.0 * font_size)
			.min((bounds.max[1] - bounds.min[1]) * 0.67)
			.trunc(),
	]
}
