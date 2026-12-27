//! Workspace dock model for `ViewerMode::Workspace`.
//!
//! The workspace composes native Dear ImGui dock primitives — [`Frame::splitter`]
//! for horizontal/vertical pane splits, [`Frame::with_tab_bar_rect`] /
//! [`Frame::tab_item_ex`] for leaf pane tabs, and native ImGui docking preview
//! overlays for tab reorder and cross-pane redocking — into an editor-style
//! host. The dock layout is serializable application state:
//! [`Workspace::to_json`] and [`Workspace::from_json`] round-trip the node
//! tree, while pane content stays outside the serialized record.

use serde_json::Value;

use super::{ViewerLiveCapabilities, ViewerLiveSource};
use crate::imgui::{
	Context as ImguiContext, Display as ImguiDisplay, DockZone, DrawList as ImguiDrawList,
	Font as ImguiFontRef, MouseButton, MouseCapture, MouseCursor, Rect as ImguiRect, SplitAxis,
	Style as ImguiStyle, TabBarFlags, classify_dock_zone, draw_dock_preview_and_compass,
	draw_dragged_tab_pill,
};
use crate::input::{InputEvent, InputEventKind, InputState, Key};
use crate::ui::imgui::mouse_button;
use crate::ui::{ImguiFont, PixelRect, Ui, UiCursor, UiDirection, UiTabBarState, UiTabItem};
use crate::{Error, Result, Runtime};

/// Content provider rendered inside one workspace leaf pane.
///
/// Donor scope note: items are application-owned surfaces (figure views,
/// media views, inspectors); the workspace only routes geometry and events.
pub trait WorkspaceItem {
	/// Stable identifier referenced by `WorkspaceNode::Tabs::tabs`.
	fn id(&self) -> &str;
	/// Visible tab label.
	fn title(&self) -> &str;
	/// Whether the pane's tab shows a close button.
	fn closable(&self) -> bool {
		true
	}
	/// Optional minimum content height in logical pixels (excluding the tab bar).
	/// Defaults to `0.0` (uses the workspace's default minimum pane size).
	fn min_content_height(&self) -> f32 {
		0.0
	}
	/// Per-frame update. `delta_ms` is the frame time in milliseconds.
	fn update(&mut self, _delta_ms: f32) -> Result<()> {
		Ok(())
	}
	/// Render the item inside `rect`, clipped to the pane's panel scope.
	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()>;
	/// Pointer events are routed to the leaf under the cursor; key and text
	/// events are routed to the focused leaf (the last pane clicked).
	fn on_event(&mut self, _event: &InputEvent) -> Result<()> {
		Ok(())
	}
}

/// One node of the serializable dock tree.
#[derive(Clone, Debug)]
pub enum WorkspaceNode {
	/// Leaf pane: a tab bar over a set of item ids plus caller-owned tab state.
	Tabs {
		tabs: Vec<String>,
		state: UiTabBarState,
	},
	/// Interior split: two children laid out by `direction` at `ratio`.
	Split {
		direction: UiDirection,
		ratio: f32,
		first: Box<WorkspaceNode>,
		second: Box<WorkspaceNode>,
	},
}

impl WorkspaceNode {
	/// Leaf pane holding `tabs` with the first tab selected.
	pub fn tabs(tabs: &[&str]) -> Self {
		Self::Tabs {
			tabs: tabs.iter().map(|t| (*t).to_owned()).collect(),
			state: UiTabBarState::default(),
		}
	}

	/// Split `first`/`second` at `ratio` along `direction`.
	pub fn split(
		direction: UiDirection,
		ratio: f32,
		first: WorkspaceNode,
		second: WorkspaceNode,
	) -> Self {
		Self::Split {
			direction,
			ratio,
			first: Box::new(first),
			second: Box::new(second),
		}
	}

	/// Split where `first` opens at exactly its declared minimum extent.
	///
	/// The stored sentinel ratio (`-2.0`) resolves on the first layout pass to
	/// the fraction giving `first` precisely `min_node_extent(first)` pixels,
	/// after which it behaves like a normal draggable ratio.
	pub fn split_min_first(
		direction: UiDirection,
		first: WorkspaceNode,
		second: WorkspaceNode,
	) -> Self {
		Self::split(direction, -2.0, first, second)
	}

	/// Split where `second` opens at exactly its declared minimum extent.
	///
	/// The stored negative `ratio` is a startup sentinel: at the first layout
	/// pass the splitter resolves it to the fraction that gives `second`
	/// precisely `min_node_extent(second)` pixels, after which it behaves like
	/// a normal draggable ratio.
	pub fn split_min_second(
		direction: UiDirection,
		first: WorkspaceNode,
		second: WorkspaceNode,
	) -> Self {
		Self::split(direction, -1.0, first, second)
	}

	fn to_json_value(&self) -> Value {
		match self {
			Self::Tabs { tabs, state } => serde_json::json!({
				"kind": "tabs",
				"tabs": tabs,
				"selected": state.selected,
				"first_visible": state.first_visible,
			}),
			Self::Split {
				direction,
				ratio,
				first,
				second,
			} => serde_json::json!({
				"kind": "split",
				"direction": match direction {
					UiDirection::Row => "row",
					UiDirection::Column => "column",
				},
				"ratio": ratio,
				"first": first.to_json_value(),
				"second": second.to_json_value(),
			}),
		}
	}

	fn from_json_value(value: &Value) -> Result<Self> {
		let kind = value
			.get("kind")
			.and_then(Value::as_str)
			.ok_or_else(|| Error::invalid_argument("workspace node is missing a string `kind`"))?;
		match kind {
			"tabs" => {
				let tabs = value
					.get("tabs")
					.and_then(Value::as_array)
					.ok_or_else(|| Error::invalid_argument("workspace tabs node needs a `tabs` array"))?
					.iter()
					.map(|t| {
						t.as_str()
							.map(str::to_owned)
							.ok_or_else(|| Error::invalid_argument("workspace tab ids must be strings"))
					})
					.collect::<Result<Vec<String>>>()?;
				let selected = value.get("selected").and_then(Value::as_i64).unwrap_or(0) as i32;
				let first_visible = value
					.get("first_visible")
					.and_then(Value::as_i64)
					.unwrap_or(0) as i32;
				Ok(Self::Tabs {
					tabs,
					state: UiTabBarState {
						selected,
						first_visible,
						..UiTabBarState::default()
					},
				})
			}
			"split" => {
				let direction = match value.get("direction").and_then(Value::as_str) {
					Some("row") => UiDirection::Row,
					Some("column") => UiDirection::Column,
					_ => {
						return Err(Error::invalid_argument(
							"workspace split direction must be `row` or `column`",
						));
					}
				};
				let ratio =
					value.get("ratio").and_then(Value::as_f64).ok_or_else(|| {
						Error::invalid_argument("workspace split node needs a numeric `ratio`")
					})? as f32;
				if !ratio.is_finite() {
					return Err(Error::invalid_argument(
						"workspace split ratio must be finite",
					));
				}
				let first = value
					.get("first")
					.ok_or_else(|| Error::invalid_argument("workspace split node is missing `first`"))?;
				let second = value
					.get("second")
					.ok_or_else(|| Error::invalid_argument("workspace split node is missing `second`"))?;
				Ok(Self::Split {
					direction,
					ratio,
					first: Box::new(Self::from_json_value(first)?),
					second: Box::new(Self::from_json_value(second)?),
				})
			}
			_ => Err(Error::invalid_argument(
				"workspace node `kind` must be `tabs` or `split`",
			)),
		}
	}
}

/// `Rc<RefCell<T>>` adapter: registers shared item state — the ownership
/// pattern the Python bindings use for `FigureView` — as a workspace item.
/// `id`/`title`/`closable` are snapshotted at construction because RefCell
/// borrows cannot escape the trait's `&self` signatures; pane identity is
/// treated as stable for the workspace's lifetime.
pub struct SharedItem<T: WorkspaceItem> {
	inner: std::rc::Rc<std::cell::RefCell<T>>,
	id: String,
	title: String,
	closable: bool,
}

impl<T: WorkspaceItem> SharedItem<T> {
	/// Snapshot the item's identity and register the shared state.
	pub fn new(inner: std::rc::Rc<std::cell::RefCell<T>>) -> Self {
		let (id, title, closable) = {
			let borrowed = inner.borrow();
			(
				borrowed.id().to_owned(),
				borrowed.title().to_owned(),
				borrowed.closable(),
			)
		};
		Self {
			inner,
			id,
			title,
			closable,
		}
	}
}

impl<T: WorkspaceItem> WorkspaceItem for SharedItem<T> {
	fn id(&self) -> &str {
		&self.id
	}

	fn title(&self) -> &str {
		&self.title
	}

	fn closable(&self) -> bool {
		self.closable
	}

	fn update(&mut self, delta_ms: f32) -> Result<()> {
		self.inner.borrow_mut().update(delta_ms)
	}

	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		self.inner.borrow_mut().render(ui, rect)
	}

	fn on_event(&mut self, event: &InputEvent) -> Result<()> {
		self.inner.borrow_mut().on_event(event)
	}
}

/// Active tab drag state across frames for native ImGui tab reorder & redocking.
#[derive(Clone, Debug)]
struct ActiveTabDrag {
	source_path: String,
	tab_index: usize,
	label: String,
	press_pos: [f32; 2],
	dragging: bool,
}

/// Target tab for an open right-click context menu.
#[derive(Clone, Debug)]
struct TabContextTarget {
	path: String,
	tab_index: usize,
	item_id: String,
	closable: bool,
	pane_rect: PixelRect,
	open_pos: [f32; 2],
	just_opened: bool,
}

/// Unified native Dear ImGui dock chrome (splitters, tab strips, and redock
/// overlays) owned by [`Workspace`].
struct WorkspaceChrome {
	context: ImguiContext,
	tab_menu_ctx: ImguiContext,
	tab_menu_target: Option<TabContextTarget>,
	tab_menu_escape_down: bool,
	font: Option<ImguiFont>,
	drag: Option<ActiveTabDrag>,
	/// True when `Workspace::route_event` delivered pointer events since the
	/// last render pass so `sync_from_ui_input` does not double-feed them.
	saw_direct_pointer: bool,
	last_ui_pos: [f32; 2],
	last_ui_left_down: bool,
}

impl WorkspaceChrome {
	fn new() -> Self {
		Self {
			context: ImguiContext::new("workspace-chrome"),
			tab_menu_ctx: ImguiContext::new("workspace-tab-menu"),
			tab_menu_target: None,
			tab_menu_escape_down: false,
			font: None,
			drag: None,
			saw_direct_pointer: false,
			last_ui_pos: [0.0; 2],
			last_ui_left_down: false,
		}
	}

	fn has_open_popup(&self) -> bool {
		self.tab_menu_ctx.has_open_popup()
			|| self.tab_menu_target.as_ref().is_some_and(|t| t.just_opened)
	}

	fn cancel(&mut self) {
		self.context.cancel_pointer();
		self.tab_menu_ctx.cancel_pointer();
		self.tab_menu_target = None;
		self.tab_menu_escape_down = false;
		self.drag = None;
	}

	fn handle_event(&mut self, event: &InputEvent) {
		match event.kind {
			InputEventKind::WindowBlur => {
				self.cancel();
				self.saw_direct_pointer = true;
			}
			InputEventKind::KeyDown if event.key == Key::Escape => {
				self.drag = None;
				if self.has_open_popup() && !self.tab_menu_escape_down {
					self.tab_menu_ctx.key_event(crate::imgui::Key::Escape, true);
					self.tab_menu_escape_down = true;
				}
			}
			InputEventKind::KeyUp if event.key == Key::Escape && self.tab_menu_escape_down => {
				self.tab_menu_escape_down = false;
				self
					.tab_menu_ctx
					.key_event(crate::imgui::Key::Escape, false);
			}
			InputEventKind::MouseMove => {
				let pos = [event.mouse_x, event.mouse_y];
				self.context.pointer_position(pos);
				self.tab_menu_ctx.pointer_position(pos);
				self.saw_direct_pointer = true;
			}
			InputEventKind::MouseDown | InputEventKind::MouseUp => {
				if let Some(btn) = mouse_button(event.button) {
					let pos = [event.mouse_x, event.mouse_y];
					let down = event.kind == InputEventKind::MouseDown;
					if self.has_open_popup() {
						self.tab_menu_ctx.pointer_position(pos);
						self.tab_menu_ctx.mouse_button(btn, down);
						if !down {
							self.context.pointer_position(pos);
							self.context.mouse_button(btn, false);
						}
					} else {
						self.context.pointer_position(pos);
						self.context.mouse_button(btn, down);
					}
					self.saw_direct_pointer = true;
				}
			}
			_ => {}
		}
	}

	/// Synchronize pointer state from `InputState` when the caller routes events
	/// only through `Ui::route_event` (e.g. standalone `Workspace` tests) and
	/// did not also call `Workspace::route_event`.
	fn sync_from_ui_input(&mut self, input: &InputState) {
		let pos = [input.pointer_x, input.pointer_y];
		if self.saw_direct_pointer {
			self.saw_direct_pointer = false;
			self.last_ui_pos = pos;
			self.last_ui_left_down = input.l_button;
			return;
		}
		if pos != self.last_ui_pos || input.l_pressed || input.l_released {
			self.context.pointer_position(pos);
			self.last_ui_pos = pos;
		}
		if input.l_pressed {
			self.context.mouse_button(MouseButton::Left, true);
			self.last_ui_left_down = true;
		}
		if input.l_released || (!input.l_button && self.last_ui_left_down) {
			self.context.mouse_button(MouseButton::Left, false);
			self.last_ui_left_down = false;
		} else if input.l_button && !self.last_ui_left_down {
			self.context.mouse_button(MouseButton::Left, true);
			self.last_ui_left_down = true;
		}
	}
}

/// Editor-style dock host: a serializable node tree over registered items.
///
/// Implements [`ViewerLiveSource`] so a `Viewer` opened with
/// `ViewerMode::Workspace` renders and routes through it unchanged; the
/// dock layout round-trips through [`Workspace::to_json`] /
/// [`Workspace::from_json`] as application-owned state.
pub struct Workspace {
	root: WorkspaceNode,
	items: Vec<Box<dyn WorkspaceItem>>,
	/// Leaf geometry from the current render pass; tab drops resolve against
	/// these rects once the dock walk completes.
	panes: Vec<PaneHit>,
	/// Item that owns key/text events; set when a pane is clicked.
	focused: Option<String>,
	/// Pointer events stay with the leaf captured by the earliest held button.
	pointer_capture: MouseCapture<String>,
	/// (item id, content rect) pairs from the last rendered frame — the leaf
	/// rect minus its tab bar.
	content_rects: Vec<(String, PixelRect)>,
	/// Unified native Dear ImGui chrome for splitters, tab strips, and redock
	/// overlays.
	chrome: WorkspaceChrome,
	/// Whether tabs can be undocked (via drag-outside or tab context menu) into
	/// separate host windows.
	detachable: bool,
	/// Detach requests `(item_id, last_pane_rect)` emitted for the host loop.
	pending_detaches: Vec<(String, PixelRect)>,
}

/// One rendered leaf pane's geometry.
struct PaneHit {
	/// Dock path of the leaf (`"ws"`, `"ws/0"`, `"ws/1"`, ...).
	path: String,
	/// Full leaf rectangle, tab bar included.
	rect: PixelRect,
	/// Tab-bar strip inside `rect`.
	bar: PixelRect,
	/// Horizontal `[min_x, max_x]` bounds of each rendered tab in `bar`.
	tab_slots: Vec<[f32; 2]>,
}

impl Workspace {
	/// Empty workspace over `root`; register content with [`Workspace::add_item`].
	pub fn new(root: WorkspaceNode) -> Self {
		Self {
			root,
			items: Vec::new(),
			panes: Vec::new(),
			focused: None,
			pointer_capture: MouseCapture::new(),
			content_rects: Vec::new(),
			chrome: WorkspaceChrome::new(),
			detachable: false,
			pending_detaches: Vec::new(),
		}
	}

	/// Enable or disable tab undocking (drag outside workspace or tab context menu).
	pub fn set_detachable(&mut self, detachable: bool) {
		self.detachable = detachable;
	}

	/// Drain pending tab undock requests `(item_id, previous_pane_rect)`.
	pub fn take_detach_requests(&mut self) -> Vec<(String, PixelRect)> {
		std::mem::take(&mut self.pending_detaches)
	}

	/// Whether `id` is currently present in the dock tree.
	#[must_use]
	pub fn contains_tab(&self, id: &str) -> bool {
		node_contains_tab(&self.root, id)
	}

	/// Whether the dock tree contains no tabs.
	#[must_use]
	pub fn is_empty(&self) -> bool {
		node_is_empty(&self.root)
	}

	/// Remove `id` from the dock tree and collapse any emptied leaf.
	pub fn remove_tab(&mut self, id: &str) -> bool {
		let removed = node_remove_tab(&mut self.root, id);
		if removed {
			collapse_empty(&mut self.root);
			self.content_rects.retain(|(item_id, _)| item_id != id);
			self.chrome.drag = None;
		}
		removed
	}

	/// Whether a workspace chrome popup (such as a tab context menu) is open.
	#[must_use]
	pub fn has_open_popup(&self) -> bool {
		self.chrome.has_open_popup()
	}

	/// Cancel any active chrome drag or context menu (e.g. on focus loss).
	pub fn cancel_chrome(&mut self) {
		self.chrome.cancel();
	}

	/// Render one registered item directly inside `rect` (used for detached
	/// secondary OS panel windows).
	pub fn render_item(&mut self, id: &str, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		if rect.w == 0 || rect.h == 0 {
			return Ok(());
		}
		if let Some(item) = self.items.iter_mut().find(|i| i.id() == id) {
			ui.begin_clip_scope(rect);
			let result = item.render(ui, rect);
			ui.end_clip_scope();
			result?;
		}
		Ok(())
	}

	/// Route an input event directly to one registered item (used for detached
	/// secondary OS panel windows).
	pub fn route_item_event(&mut self, id: &str, event: &InputEvent) -> Result<()> {
		if let Some(item) = self.item_mut(id) {
			item.on_event(event)?;
		}
		Ok(())
	}

	/// Replace the dock tree with a parsed layout document (see
	/// [`Workspace::from_json`]); registered items are preserved.
	pub fn set_layout(&mut self, json: &str) -> Result<()> {
		self.root = Workspace::from_json(json)?.root;
		self.chrome.drag = None;
		Ok(())
	}

	/// Register `item` and append its id to the root tab set. Returns an
	/// error when the root is a split — multi-pane docks place tabs through
	/// [`Workspace::root_mut`] or [`Workspace::set_layout`].
	pub fn open_tab(&mut self, item: Box<dyn WorkspaceItem>) -> Result<()> {
		let id = item.id().to_owned();
		self.add_item(item);
		match &mut self.root {
			WorkspaceNode::Tabs { tabs, state } => {
				tabs.push(id);
				if state.selected < 0 {
					state.selected = 0;
				}
				Ok(())
			}
			WorkspaceNode::Split { .. } => Err(Error::invalid_argument(
				"Workspace::open_tab needs a tabbed root; place tabs on a split dock through root_mut or set_layout",
			)),
		}
	}

	/// Borrow the dock tree.
	pub fn root(&self) -> &WorkspaceNode {
		&self.root
	}

	/// Mutably borrow the dock tree (e.g. to attach or detach panes).
	pub fn root_mut(&mut self) -> &mut WorkspaceNode {
		&mut self.root
	}

	/// Register pane content. Registering a second item under an existing id
	/// replaces the previous entry.
	pub fn add_item(&mut self, item: Box<dyn WorkspaceItem>) {
		self.items.retain(|i| i.id() != item.id());
		self.items.push(item);
	}

	/// Look up registered content by id.
	pub fn item(&self, id: &str) -> Option<&dyn WorkspaceItem> {
		self.items.iter().find(|i| i.id() == id).map(|i| &**i)
	}

	/// Mutably look up registered content by id.
	pub fn item_mut(&mut self, id: &str) -> Option<&mut (dyn WorkspaceItem + '_)> {
		for item in &mut self.items {
			if item.id() == id {
				return Some(&mut **item);
			}
		}
		None
	}

	/// Registered item ids in registration order.
	pub fn item_ids(&self) -> impl Iterator<Item = &str> {
		self.items.iter().map(|i| i.id())
	}

	/// Content rect (leaf minus tab bar) that `id`'s pane received during the
	/// last [`Workspace::render`] call.
	#[must_use]
	pub fn item_rect(&self, id: &str) -> Option<PixelRect> {
		self
			.content_rects
			.iter()
			.find(|(item_id, _)| item_id == id)
			.map(|(_, rect)| *rect)
	}

	/// Move key/text focus to `id` without a pointer press.
	pub fn focus(&mut self, id: &str) {
		self.focused = Some(id.to_owned());
	}

	/// Serialize the dock tree (no item content) to a JSON document.
	pub fn to_json(&self) -> Result<String> {
		let document = serde_json::json!({
			"version": 1,
			"root": self.root.to_json_value(),
		});
		serde_json::to_string(&document)
			.map_err(|e| Error::backend_failure("serde_json", "workspace layout encode", e))
	}

	/// Parse a document produced by [`Workspace::to_json`]. Tab ids are
	/// preserved verbatim; items are registered separately and unresolved ids
	/// render as disabled tabs until content arrives.
	pub fn from_json(json: &str) -> Result<Self> {
		let document: Value = serde_json::from_str(json)
			.map_err(|e| Error::invalid_argument(format!("workspace layout JSON is malformed: {e}")))?;
		let version = document.get("version").and_then(Value::as_u64).unwrap_or(0);
		if version != 1 {
			return Err(Error::invalid_argument(
				"workspace layout version must be 1",
			));
		}
		let root = document
			.get("root")
			.ok_or_else(|| Error::invalid_argument("workspace layout document is missing `root`"))?;
		Ok(Self::new(WorkspaceNode::from_json_value(root)?))
	}

	/// Record one frame: walk the dock tree over `rect` using native ImGui
	/// splitters and tab strips, render each leaf's active item, and draw any
	/// active docking preview strictly on top of pane content.
	pub fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		self.panes.clear();
		self.content_rects.clear();
		if rect.w == 0 || rect.h == 0 {
			return Ok(());
		}
		let Some([compose_w, compose_h]) = ui.compose_extent() else {
			return Ok(());
		};
		let scale = ui.content_scale().max(0.5);
		let font_size = (13.0 * scale).round().max(9.0);
		let style = ImguiStyle::dark_modern().scaled(scale);

		self.chrome.sync_from_ui_input(ui.input());
		self.chrome.context.set_font_size(font_size);
		self.chrome.context.set_style(style.clone());

		let display = ImguiDisplay {
			origin: [0.0; 2],
			size: [compose_w as f32, compose_h as f32],
			framebuffer_scale: [1.0; 2],
		};
		let clip = pixel_to_imgui_rect(rect);

		// Phase 1: layout splitters + tab strips + pane backgrounds in one
		// native ImGui frame.
		let mut closes: Vec<(String, usize)> = Vec::new();
		let mut pressed_tab: Option<ActiveTabDrag> = None;
		let mut right_clicked_tab: Option<TabContextTarget> = None;
		let (pointer, left_down, requested_cursor) = {
			let font_owner = ui.imgui_font(&mut self.chrome.font, font_size)?;
			let font = &font_owner.font;
			let mut frame = self.chrome.context.frame(display, clip);
			frame.set_layout(clip.min, [0.0; 2]);
			let pointer = frame.mouse_pos();
			let left_down = frame.is_mouse_down(MouseButton::Left);
			let left_clicked = frame.is_mouse_clicked(MouseButton::Left);
			let active_drag = self.chrome.drag.as_ref();

			let mut pass = ChromePass {
				items: &self.items,
				panes: &mut self.panes,
				content_rects: &mut self.content_rects,
				closes: &mut closes,
				pressed_tab: &mut pressed_tab,
				right_clicked_tab: &mut right_clicked_tab,
				active_drag,
				left_clicked,
				pointer,
				scale,
				font_size,
				font,
				style: &style,
			};
			render_chrome_node(&mut self.root, &mut pass, &mut frame, rect, "ws");

			let requested_cursor = frame.mouse_cursor();
			let draw_data = frame.finish();
			ui.imgui_draw(draw_data, |id| {
				(id == font_owner.font.white.texture).then_some((&font_owner.texture, false))
			})?;
			(pointer, left_down, requested_cursor)
		};

		if let Some(target) = right_clicked_tab
			&& (self.detachable || target.closable)
		{
			self.chrome.tab_menu_target = Some(target);
		}

		let mapped_cursor = match requested_cursor {
			MouseCursor::ResizeEW => UiCursor::ResizeHorizontal,
			MouseCursor::ResizeNS => UiCursor::ResizeVertical,
			MouseCursor::ResizeAll | MouseCursor::TextInput | MouseCursor::Hand | MouseCursor::Arrow => {
				UiCursor::Default
			}
		};
		ui.set_cursor(mapped_cursor);

		// Apply any tab close before rendering leaf content.
		if !closes.is_empty() {
			for (path, close_idx) in closes {
				if let Some(WorkspaceNode::Tabs { tabs, state }) = node_at_mut(&mut self.root, &path)
					&& close_idx < tabs.len()
				{
					let removed = tabs.remove(close_idx);
					if state.selected >= tabs.len() as i32 {
						state.selected = tabs.len() as i32 - 1;
					}
					self.content_rects.retain(|(id, _)| id != &removed);
				}
			}
			collapse_empty(&mut self.root);
			self.chrome.drag = None;
		}

		// Phase 2: render each leaf's active item clipped to its content rect.
		for (tab_id, content_rect) in self.content_rects.clone() {
			if content_rect.w == 0 || content_rect.h == 0 {
				continue;
			}
			if let Some(item) = self.items.iter_mut().find(|i| i.id() == tab_id) {
				ui.begin_clip_scope(content_rect);
				let result = item.render(ui, content_rect);
				ui.end_clip_scope();
				result?;
			}
		}

		// Update tab drag state machine.
		if let Some(started) = pressed_tab {
			self.chrome.drag = Some(started);
		}
		let mut completed_drop: Option<(String, usize)> = None;
		if let Some(drag) = self.chrome.drag.as_mut() {
			if left_down {
				let dx = pointer[0] - drag.press_pos[0];
				let dy = pointer[1] - drag.press_pos[1];
				let threshold = 4.0 * scale;
				if dx.hypot(dy) >= threshold {
					drag.dragging = true;
				}
			} else {
				if drag.dragging {
					completed_drop = Some((drag.source_path.clone(), drag.tab_index));
				}
				self.chrome.drag = None;
			}
		}

		// Phase 3: draw docking preview overlay and tab context menu strictly on
		// top of all pane content.
		let full_clip = ImguiRect::new([0.0; 2], [compose_w as f32, compose_h as f32]);
		if let Some(drag) = self.chrome.drag.as_ref()
			&& drag.dragging
		{
			let font_owner = ui.imgui_font(&mut self.chrome.font, font_size)?;
			let overlay = build_dock_overlay(
				&self.panes,
				drag,
				pointer,
				rect,
				full_clip,
				self.detachable,
				&style,
				&font_owner.font,
				font_size,
				scale,
			);
			ui.imgui_draw((display, &overlay), |id| {
				(id == font_owner.font.white.texture).then_some((&font_owner.texture, false))
			})?;
		}

		// Render right-click tab context menu strictly above all pane content.
		if let Some(mut target) = self.chrome.tab_menu_target.clone() {
			self.chrome.tab_menu_ctx.set_font_size(font_size);
			self.chrome.tab_menu_ctx.set_style(style.clone());
			let mut do_undock = false;
			let mut do_close = false;
			let still_open = {
				let font_owner = ui.imgui_font(&mut self.chrome.font, font_size)?;
				let font = &font_owner.font;
				let mut frame = self.chrome.tab_menu_ctx.frame(display, full_clip);
				if target.just_opened {
					target.just_opened = false;
					frame.open_popup_anchored(
						"##ws_tab_ctx",
						ImguiRect::new(target.open_pos, target.open_pos),
					);
				}
				let open = frame
					.with_popup("##ws_tab_ctx", [132.0 * scale, 0.0], font, |frame| {
						if self.detachable && frame.menu_item("Undock", "", false, true, font, font_size) {
							do_undock = true;
						}
						if target.closable && frame.menu_item("Close", "", false, true, font, font_size) {
							do_close = true;
						}
					})
					.is_some();
				let draw_data = frame.finish();
				ui.imgui_draw(draw_data, |id| {
					(id == font_owner.font.white.texture).then_some((&font_owner.texture, false))
				})?;
				open
			};
			if do_undock {
				if self.remove_tab(&target.item_id) {
					self
						.pending_detaches
						.push((target.item_id, target.pane_rect));
				}
				self.chrome.tab_menu_target = None;
			} else if do_close {
				if let Some(WorkspaceNode::Tabs { tabs, state }) = node_at_mut(&mut self.root, &target.path)
					&& target.tab_index < tabs.len()
					&& tabs[target.tab_index] == target.item_id
				{
					tabs.remove(target.tab_index);
					if state.selected >= tabs.len() as i32 {
						state.selected = tabs.len() as i32 - 1;
					}
					self.content_rects.retain(|(id, _)| id != &target.item_id);
					collapse_empty(&mut self.root);
				} else {
					self.remove_tab(&target.item_id);
				}
				self.chrome.tab_menu_target = None;
			} else if still_open {
				self.chrome.tab_menu_target = Some(target);
			} else {
				self.chrome.tab_menu_target = None;
			}
		}

		// Apply completed tab drop after overlays have been recorded.
		if let Some((source, tab_index)) = completed_drop {
			self.apply_tab_drop(&source, tab_index as i32, pointer, rect);
		}
		Ok(())
	}

	/// Apply one released tab drag: dropping on another leaf's edge quarter
	/// splits that leaf so the tab opens a new pane on that side; dropping on
	/// its tab bar or center merges the tab into the leaf; dropping on the
	/// source bar reorders in place; dropping outside the workspace when
	/// `detachable` is enabled emits an undock request; anywhere else cancels.
	fn apply_tab_drop(
		&mut self,
		source: &str,
		index: i32,
		pointer: [f32; 2],
		workspace_rect: PixelRect,
	) {
		let [px, py] = pointer;
		if self.detachable && !rect_contains(workspace_rect, px, py) {
			let source_rect = self
				.panes
				.iter()
				.find(|p| p.path == source)
				.map(|p| p.rect)
				.unwrap_or(workspace_rect);
			if let Some(WorkspaceNode::Tabs { tabs, state }) = node_at_mut(&mut self.root, source)
				&& index >= 0
				&& (index as usize) < tabs.len()
			{
				let id = tabs.remove(index as usize);
				if state.selected >= tabs.len() as i32 {
					state.selected = tabs.len() as i32 - 1;
				}
				self.content_rects.retain(|(item_id, _)| item_id != &id);
				collapse_empty(&mut self.root);
				self.pending_detaches.push((id, source_rect));
			}
			return;
		}
		let Some(target) = self.panes.iter().find(|p| rect_contains(p.rect, px, py)) else {
			return;
		};
		let over_target_bar = rect_contains(target.bar, px, py);
		if target.path == source && !over_target_bar {
			// Dropped back onto the source leaf's content: no move.
			return;
		}
		let target_path = target.path.clone();
		let target_slots = target.tab_slots.clone();
		let zone = classify_dock_zone(pixel_to_imgui_rect(target.rect), [px, py]);

		let Some(WorkspaceNode::Tabs { tabs, state }) = node_at_mut(&mut self.root, source) else {
			return;
		};
		if index < 0 || index as usize >= tabs.len() {
			return;
		}
		let id = tabs.remove(index as usize);
		if state.selected >= tabs.len() as i32 {
			state.selected = tabs.len() as i32 - 1;
		}

		if target_path == source {
			// In-bar reorder: `insert` is a pre-removal boundary index.
			let insert = insertion_index_for_x(&target_slots, px);
			let at = if insert > index { insert - 1 } else { insert };
			tabs.insert(at.clamp(0, tabs.len() as i32) as usize, id);
			state.selected = at.clamp(0, tabs.len() as i32 - 1);
			return;
		}
		if !over_target_bar && zone != DockZone::Center {
			// Edge zone: wrap the target leaf in a new split so the dragged
			// tab opens a pane on that side.
			let direction = match zone {
				DockZone::Left | DockZone::Right => UiDirection::Row,
				DockZone::Top | DockZone::Bottom | DockZone::Center => UiDirection::Column,
			};
			let leaf = WorkspaceNode::Tabs {
				tabs: vec![id],
				state: UiTabBarState::default(),
			};
			let Some(target_node) = node_at_mut(&mut self.root, &target_path) else {
				return;
			};
			let existing = std::mem::replace(target_node, WorkspaceNode::tabs(&[]));
			let (first, second) = if matches!(zone, DockZone::Left | DockZone::Top) {
				(leaf, existing)
			} else {
				(existing, leaf)
			};
			*target_node = WorkspaceNode::Split {
				direction,
				ratio: 0.5,
				first: Box::new(first),
				second: Box::new(second),
			};
			collapse_empty(&mut self.root);
			return;
		}
		let Some(WorkspaceNode::Tabs {
			tabs: target_tabs,
			state: target_state,
		}) = node_at_mut(&mut self.root, &target_path)
		else {
			return;
		};
		let at = if over_target_bar {
			insertion_index_for_x(&target_slots, px)
		} else {
			target_tabs.len() as i32
		};
		let clamped = at.clamp(0, target_tabs.len() as i32) as usize;
		target_tabs.insert(clamped, id);
		target_state.selected = clamped as i32;
		collapse_empty(&mut self.root);
	}

	/// Forward keyboard input to the open dock popup instead of the host's shortcuts.
	/// An Escape pressed in the popup stays owned through its release.
	#[doc(hidden)]
	pub fn route_popup_keyboard(&mut self, event: &InputEvent) -> bool {
		let popup_key = self.chrome.has_open_popup()
			&& matches!(
				event.kind,
				InputEventKind::KeyDown
					| InputEventKind::KeyUp
					| InputEventKind::KeyChar
					| InputEventKind::TextEditing
			);
		let owned_escape = self.chrome.tab_menu_escape_down
			&& event.key == Key::Escape
			&& matches!(event.kind, InputEventKind::KeyDown | InputEventKind::KeyUp);
		if !popup_key && !owned_escape {
			return false;
		}
		self.chrome.handle_event(event);
		true
	}

	/// Route a UI-space input event: pointer events go to the leaf under the
	/// cursor (and move focus there on press); while a drag is in flight the
	/// leaf that received the press keeps the events across pane boundaries;
	/// key and text events go to the focused leaf unless a dock popup owns them.
	pub fn route_event(&mut self, event: &InputEvent) -> Result<()> {
		if self.route_popup_keyboard(event) {
			return Ok(());
		}
		let popup_was_open = self.chrome.has_open_popup();
		self.chrome.handle_event(event);
		if popup_was_open
			&& matches!(
				event.kind,
				InputEventKind::MouseDown | InputEventKind::MouseScroll
			) {
			return Ok(());
		}
		// Releases still retire the original capture if a dock popup opened
		// during that press. Unmatched releases never reach a leaf.
		let target = match event.kind {
			InputEventKind::MouseDown | InputEventKind::MouseUp => {
				let Some(button) = mouse_button(event.button) else {
					return Ok(());
				};
				if event.kind == InputEventKind::MouseDown {
					let owner = match self.pointer_capture.owner() {
						Some(owner) => owner.clone(),
						None => {
							let hit = self.content_at(event).cloned();
							if button == MouseButton::Left
								&& let Some(id) = &hit
							{
								self.focused = Some(id.clone());
							}
							hit
						}
					};
					self.pointer_capture.press(button, owner.clone());
					owner
				} else {
					let owner = self.pointer_capture.owner().cloned().flatten();
					if self.pointer_capture.release(button) {
						owner
					} else {
						None
					}
				}
			}
			InputEventKind::MouseMove | InputEventKind::MouseScroll => match self.pointer_capture.owner()
			{
				Some(owner) => owner.clone(),
				None => self.content_at(event).cloned(),
			},
			InputEventKind::MouseLeave => self.pointer_capture.owner().cloned().flatten(),
			InputEventKind::WindowBlur => {
				let owner = self.pointer_capture.owner().cloned().flatten();
				self.pointer_capture.clear();
				if let Some(id) = owner.as_deref()
					&& Some(id) != self.focused.as_deref()
					&& let Some(item) = self.item_mut(id)
				{
					item.on_event(event)?;
				}
				self.focused.clone()
			}
			_ => self.focused.clone(),
		};
		if let Some(id) = target
			&& let Some(item) = self.item_mut(&id)
		{
			item.on_event(event)?;
		}
		Ok(())
	}

	fn content_at(&self, event: &InputEvent) -> Option<&String> {
		// Tab bars and splitters live outside the leaf content.
		self
			.content_rects
			.iter()
			.find(|(_, rect)| rect.contains(event.mouse_x, event.mouse_y))
			.map(|(id, _)| id)
	}
}

impl Default for Workspace {
	/// One empty tabbed root — the common "add views and run" dock.
	fn default() -> Self {
		Self::new(WorkspaceNode::tabs(&[]))
	}
}

impl ViewerLiveSource for Workspace {
	fn capabilities(&self) -> ViewerLiveCapabilities {
		ViewerLiveCapabilities {
			receives_events: true,
			..ViewerLiveCapabilities::default()
		}
	}

	fn open(&mut self, _runtime: &Runtime) -> Result<()> {
		Ok(())
	}

	fn update(&mut self, delta_ms: f32) -> Result<()> {
		for item in &mut self.items {
			item.update(delta_ms)?;
		}
		Ok(())
	}

	fn render(&mut self, ui: &mut Ui<'_>, width: u32, height: u32) -> Result<()> {
		Workspace::render(self, ui, PixelRect::new(0, 0, width, height))
	}

	fn on_event(&mut self, event: &InputEvent) -> Result<()> {
		self.route_event(event)
	}

	fn close(&mut self) -> Result<()> {
		Ok(())
	}
}

/// Per-frame state threaded through Phase 1 (native ImGui chrome walk).
struct ChromePass<'a> {
	items: &'a [Box<dyn WorkspaceItem>],
	panes: &'a mut Vec<PaneHit>,
	content_rects: &'a mut Vec<(String, PixelRect)>,
	closes: &'a mut Vec<(String, usize)>,
	pressed_tab: &'a mut Option<ActiveTabDrag>,
	right_clicked_tab: &'a mut Option<TabContextTarget>,
	active_drag: Option<&'a ActiveTabDrag>,
	left_clicked: bool,
	pointer: [f32; 2],
	scale: f32,
	font_size: f32,
	font: &'a ImguiFontRef,
	style: &'a ImguiStyle,
}

fn rect_contains(rect: PixelRect, px: f32, py: f32) -> bool {
	px >= rect.x as f32
		&& py >= rect.y as f32
		&& px < (rect.x + rect.w as i32) as f32
		&& py < (rect.y + rect.h as i32) as f32
}

fn pixel_to_imgui_rect(rect: PixelRect) -> ImguiRect {
	ImguiRect::new(
		[rect.x as f32, rect.y as f32],
		[rect.x as f32 + rect.w as f32, rect.y as f32 + rect.h as f32],
	)
}

fn imgui_to_pixel_rect(rect: ImguiRect) -> PixelRect {
	let x = rect.min[0].round() as i32;
	let y = rect.min[1].round() as i32;
	let w = (rect.max[0].round() - x as f32).max(0.0) as u32;
	let h = (rect.max[1].round() - y as f32).max(0.0) as u32;
	PixelRect::new(x, y, w, h)
}

fn insertion_index_for_x(slots: &[[f32; 2]], px: f32) -> i32 {
	for (idx, &[x0, x1]) in slots.iter().enumerate() {
		if px < (x0 + x1) * 0.5 {
			return idx as i32;
		}
	}
	slots.len() as i32
}

fn insertion_bar_x(slots: &[[f32; 2]], bar: PixelRect, insert: i32) -> f32 {
	if slots.is_empty() || insert <= 0 {
		bar.x as f32 + 1.0
	} else if (insert as usize) >= slots.len() {
		slots[slots.len() - 1][1]
	} else {
		slots[insert as usize][0] - 0.5
	}
}

/// Merge leaf panes left empty by a completed move out of the split tree;
/// the root always keeps at least one node.
fn collapse_empty(node: &mut WorkspaceNode) {
	let WorkspaceNode::Split { first, second, .. } = node else {
		return;
	};
	collapse_empty(first);
	collapse_empty(second);
	let first_empty = matches!(&**first, WorkspaceNode::Tabs { tabs, .. } if tabs.is_empty());
	let second_empty = matches!(&**second, WorkspaceNode::Tabs { tabs, .. } if tabs.is_empty());
	if second_empty {
		*node = std::mem::replace(&mut **first, WorkspaceNode::tabs(&[]));
	} else if first_empty {
		*node = std::mem::replace(&mut **second, WorkspaceNode::tabs(&[]));
	}
}

/// Walk the dock tree inside Phase 1's single ImGui `Frame`, rendering
/// splitters, Dark Modern tab strips, and empty pane backgrounds while
/// collecting leaf content rects for Phase 2.
fn render_chrome_node(
	node: &mut WorkspaceNode,
	pass: &mut ChromePass<'_>,
	frame: &mut crate::imgui::Frame<'_>,
	rect: PixelRect,
	path: &str,
) {
	if rect.w == 0 || rect.h == 0 {
		return;
	}
	match node {
		WorkspaceNode::Tabs { tabs, state } => {
			let bar_h = (28.0 * pass.scale).round().max(1.0) as u32;
			let bar_rect = PixelRect {
				x: rect.x,
				y: rect.y,
				w: rect.w,
				h: bar_h.min(rect.h),
			};
			let content_rect = PixelRect {
				x: rect.x,
				y: rect.y + bar_rect.h as i32,
				w: rect.w,
				h: rect.h.saturating_sub(bar_rect.h),
			};
			let tab_items: Vec<UiTabItem> = tabs
				.iter()
				.map(|id| {
					let registered = pass.items.iter().find(|i| i.id() == id);
					UiTabItem {
						id: id.clone(),
						label: registered
							.map(|i| i.title().to_owned())
							.unwrap_or_else(|| id.clone()),
						dirty: false,
						closable: registered.is_none_or(|i| i.closable()),
						enabled: registered.is_some(),
					}
				})
				.collect();

			// Fill the pane content surface with Dark Modern window background
			// so empty panes or unloaded tabs match the dock theme cleanly.
			if content_rect.w > 0 && content_rect.h > 0 {
				frame.filled_rect(
					pixel_to_imgui_rect(content_rect),
					pass.font.white,
					pass.style.colors.docking_empty_bg,
				);
			}

			let clamped_selected = if tabs.is_empty() {
				-1
			} else {
				state.selected.clamp(0, tabs.len().saturating_sub(1) as i32)
			};
			state.selected = clamped_selected;
			state.drag_index = pass
				.active_drag
				.filter(|d| d.source_path == path && d.dragging)
				.map_or(-1, |d| d.tab_index as i32);

			let min_tab_w = (88.0 * pass.scale).round();
			let mut tab_slots = Vec::with_capacity(tab_items.len());
			frame.with_tab_bar_rect(
				path,
				pixel_to_imgui_rect(bar_rect),
				TabBarFlags::DOCK_TABS,
				min_tab_w,
				pass.font,
				|frame| {
					for (idx, item) in tab_items.iter().enumerate() {
						let mut open = true;
						let open_arg = item.closable.then_some(&mut open);
						let is_selected = state.selected == idx as i32;
						let resp = frame.tab_item_ex(
							&format!("{}##{path}/{}", item.label, item.id),
							open_arg,
							Some(is_selected),
							item.enabled,
							pass.font,
							pass.font_size,
						);
						tab_slots.push([resp.rect.min[0], resp.rect.max[0]]);
						if resp.closed {
							pass.closes.push((path.to_owned(), idx));
						} else if resp.right_clicked {
							state.selected = idx as i32;
							*pass.right_clicked_tab = Some(TabContextTarget {
								path: path.to_owned(),
								tab_index: idx,
								item_id: item.id.clone(),
								closable: item.closable,
								pane_rect: rect,
								open_pos: pass.pointer,
								just_opened: true,
							});
						} else if resp.held && pass.left_clicked {
							state.selected = idx as i32;
							*pass.pressed_tab = Some(ActiveTabDrag {
								source_path: path.to_owned(),
								tab_index: idx,
								label: item.label.clone(),
								press_pos: pass.pointer,
								dragging: false,
							});
						} else if resp.pressed {
							state.selected = idx as i32;
						}
					}
				},
			);

			pass.panes.push(PaneHit {
				path: path.to_owned(),
				rect,
				bar: bar_rect,
				tab_slots,
			});

			let selected = state.selected.clamp(0, tabs.len().saturating_sub(1) as i32);
			if let Some(tab_id) = tabs.get(selected.max(0) as usize).cloned() {
				pass.content_rects.push((tab_id, content_rect));
			}
		}
		WorkspaceNode::Split {
			direction,
			ratio,
			first,
			second,
		} => {
			let axis = match direction {
				UiDirection::Row => SplitAxis::Horizontal,
				UiDirection::Column => SplitAxis::Vertical,
			};
			let handle_size = (4.0 * pass.scale).round().max(2.0);
			let min_first = min_node_extent(first, pass.items, *direction, pass.scale, handle_size);
			let min_second = min_node_extent(second, pass.items, *direction, pass.scale, handle_size);
			// Negative ratios are startup sentinels (`-2.0` for `split_min_first`,
			// `-1.0` for `split_min_second`): resolve once to the child's declared
			// minimum extent, then treat it as an ordinary draggable ratio.
			if *ratio <= -1.5 {
				let total = match axis {
					SplitAxis::Horizontal => rect.w as f32,
					SplitAxis::Vertical => rect.h as f32,
				};
				*ratio = min_first / (total - handle_size).max(1.0);
			} else if *ratio < 0.0 {
				let total = match axis {
					SplitAxis::Horizontal => rect.w as f32,
					SplitAxis::Vertical => rect.h as f32,
				};
				*ratio = 1.0 - min_second / (total - handle_size).max(1.0);
			}
			let hover_extend = (2.0 * pass.scale).round().max(1.0);
			let split = frame.splitter(
				&format!("{path}##splitter"),
				pixel_to_imgui_rect(rect),
				axis,
				ratio,
				handle_size,
				min_first,
				min_second,
				hover_extend,
				pass.font,
			);
			let first_px = imgui_to_pixel_rect(split.first);
			let second_px = imgui_to_pixel_rect(split.second);
			render_chrome_node(first, pass, frame, first_px, &format!("{path}/0"));
			render_chrome_node(second, pass, frame, second_px, &format!("{path}/1"));
		}
	}
}

/// Minimum pixel extent of a dock subtree along `direction`, honoring any
/// item's `min_content_height()` (plus tab bar height) for vertical splits.
fn min_node_extent(
	node: &WorkspaceNode,
	items: &[Box<dyn WorkspaceItem>],
	direction: UiDirection,
	scale: f32,
	handle_size: f32,
) -> f32 {
	let default_min = (96.0 * scale).round();
	let is_column = matches!(direction, UiDirection::Column);
	match node {
		WorkspaceNode::Tabs { tabs, .. } => {
			if !is_column {
				return default_min;
			}
			let bar_h = (28.0 * scale).round();
			let max_content = tabs
				.iter()
				.filter_map(|id| items.iter().find(|i| i.id() == id))
				.map(|item| item.min_content_height())
				.fold(0.0_f32, f32::max);
			if max_content > 0.0 {
				(bar_h + (max_content * scale).round()).max(bar_h + (24.0 * scale).round())
			} else {
				default_min
			}
		}
		WorkspaceNode::Split {
			direction: child_dir,
			first,
			second,
			..
		} => {
			let a = min_node_extent(first, items, direction, scale, handle_size);
			let b = min_node_extent(second, items, direction, scale, handle_size);
			if matches!(child_dir, UiDirection::Column) == is_column {
				a + handle_size + b
			} else {
				a.max(b)
			}
		}
	}
}

/// Build the Phase 3 native ImGui docking preview overlay (tab insertion bar,
/// edge/center drop zone highlight + 5-zone compass, and dragged-tab ghost
/// pill) rendered strictly above all pane content.
#[allow(clippy::too_many_arguments)]
fn build_dock_overlay(
	panes: &[PaneHit],
	drag: &ActiveTabDrag,
	pointer: [f32; 2],
	workspace_rect: PixelRect,
	clip: ImguiRect,
	detachable: bool,
	style: &ImguiStyle,
	font: &ImguiFontRef,
	font_size: f32,
	scale: f32,
) -> ImguiDrawList {
	let mut draw = ImguiDrawList::default();
	let white_uv = ImguiRect::new(font.white.uv, font.white.uv);
	let fill_rect = |draw: &mut ImguiDrawList, rect: ImguiRect, color: u32| {
		draw.quad(rect, white_uv, color, font.white.texture, clip);
	};

	let [px, py] = pointer;
	let accent = style.colors.tab_selected_overline;
	let outside_workspace = detachable && !rect_contains(workspace_rect, px, py);

	if !outside_workspace && let Some(target) = panes.iter().find(|p| rect_contains(p.rect, px, py)) {
		if rect_contains(target.bar, px, py) {
			// Tab bar insertion bar (both in-bar reorder and cross-pane merge).
			let insert = insertion_index_for_x(&target.tab_slots, px);
			let x = insertion_bar_x(&target.tab_slots, target.bar, insert);
			let bar_y0 = target.bar.y as f32 + 2.0 * scale;
			let bar_y1 = (target.bar.y + target.bar.h as i32) as f32 - 2.0 * scale;
			let line_w = (2.0 * scale).round().max(2.0);
			fill_rect(
				&mut draw,
				ImguiRect::new([x - line_w * 0.5, bar_y0], [x + line_w * 0.5, bar_y1]),
				accent,
			);
			let cap = (4.0 * scale).round().max(3.0);
			fill_rect(
				&mut draw,
				ImguiRect::new([x - cap, bar_y0], [x + cap, bar_y0 + line_w]),
				accent,
			);
			fill_rect(
				&mut draw,
				ImguiRect::new([x - cap, bar_y1 - line_w], [x + cap, bar_y1]),
				accent,
			);
		} else if target.path != drag.source_path {
			// Cross-pane content drop-zone highlight + Dear ImGui docking compass.
			let target_rect = pixel_to_imgui_rect(target.rect);
			let zone = classify_dock_zone(target_rect, pointer);
			let content_rect = ImguiRect::new(
				[
					target.rect.x as f32,
					(target.bar.y + target.bar.h as i32) as f32,
				],
				[
					(target.rect.x + target.rect.w as i32) as f32,
					(target.rect.y + target.rect.h as i32) as f32,
				],
			);
			draw_dock_preview_and_compass(
				&mut draw,
				target_rect,
				content_rect,
				zone,
				true,
				style,
				font,
				scale,
				clip,
			);
		}
	}

	// Floating dragged-tab ghost pill near cursor.
	let pill_label = if outside_workspace {
		format!("{} · Undock", drag.label)
	} else {
		drag.label.clone()
	};
	draw_dragged_tab_pill(
		&mut draw,
		&pill_label,
		pointer,
		style,
		font,
		font_size,
		scale,
		clip,
	);
	draw
}

fn node_contains_tab(node: &WorkspaceNode, id: &str) -> bool {
	match node {
		WorkspaceNode::Tabs { tabs, .. } => tabs.iter().any(|t| t == id),
		WorkspaceNode::Split { first, second, .. } => {
			node_contains_tab(first, id) || node_contains_tab(second, id)
		}
	}
}

fn node_is_empty(node: &WorkspaceNode) -> bool {
	match node {
		WorkspaceNode::Tabs { tabs, .. } => tabs.is_empty(),
		WorkspaceNode::Split { first, second, .. } => node_is_empty(first) && node_is_empty(second),
	}
}

fn node_remove_tab(node: &mut WorkspaceNode, id: &str) -> bool {
	match node {
		WorkspaceNode::Tabs { tabs, state } => {
			if let Some(pos) = tabs.iter().position(|t| t == id) {
				tabs.remove(pos);
				if state.selected >= tabs.len() as i32 {
					state.selected = tabs.len() as i32 - 1;
				}
				true
			} else {
				false
			}
		}
		WorkspaceNode::Split { first, second, .. } => {
			node_remove_tab(first, id) || node_remove_tab(second, id)
		}
	}
}

/// Borrow the dock node at `path` (`"ws"`, `"ws/0"`, `"ws/1"`, ...), where
/// each numeric segment selects a split child (`0` = first, `1` = second).
fn node_at_mut<'a>(node: &'a mut WorkspaceNode, path: &str) -> Option<&'a mut WorkspaceNode> {
	let mut cur = node;
	for segment in path.split('/').skip(1) {
		let WorkspaceNode::Split { first, second, .. } = cur else {
			return None;
		};
		cur = match segment {
			"0" => first,
			"1" => second,
			_ => return None,
		};
	}
	Some(cur)
}
