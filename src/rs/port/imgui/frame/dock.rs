//! Single-window Docking Engine and splitters from Dear ImGui v1.93.1-docking (144727f).
//!
//! imgui_widgets.cpp: `SplitterBehavior`.
//! imgui.cpp: `DockSpace`, `DockNodeTreeUpdatePosSize`, `DockNodeTreeUpdateSplitter`,
//! `DockBuilderAddNode`, `DockBuilderRemoveNode`, `DockBuilderRemoveNodeChildNodes`,
//! `DockBuilderSetNodePos`, `DockBuilderSetNodeSize`, `DockBuilderSplitNode`,
//! `DockBuilderDockWindow`, `DockBuilderGetNode`, `DockBuilderGetCentralNode`,
//! `DockBuilderFinish`, `DockSettingsHandler_ReadLine`, `DockSettingsHandler_WriteAll`,
//! and Dark Modern 5-zone docking preview overlays.

use std::collections::BTreeMap;

use super::{
	Dir, DrawList, Font, Frame, Key, MouseButton, MouseCursor, Rect, RoundCorners, Style,
	TabBarFlags, button_flags, hash_label, mul_alpha,
};

/// Split orientation for [`Frame::splitter`] and [`DockNode`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SplitAxis {
	/// Left/right children separated by a vertical resize bar (`ImGuiAxis_X`).
	Horizontal,
	/// Top/bottom children separated by a horizontal resize bar (`ImGuiAxis_Y`).
	Vertical,
}

/// Geometry and interaction state returned by [`Frame::splitter`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitterResponse {
	pub(crate) first: Rect,
	pub(crate) handle: Rect,
	pub(crate) second: Rect,
	pub(crate) changed: bool,
	pub(crate) hovered: bool,
	pub(crate) held: bool,
}

/// Bitflags mirroring `ImGuiDockNodeFlags_` and internal saved dock flags in
/// Dear ImGui v1.93.1-docking (`imgui.h:1574`, `imgui_internal.h`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DockNodeFlags(pub(crate) u32);

#[allow(dead_code)]
impl DockNodeFlags {
	pub const NONE: Self = Self(0);
	pub const KEEP_ALIVE_ONLY: Self = Self(1 << 0);
	pub const NO_DOCKING_OVER_CENTRAL_NODE: Self = Self(1 << 2);
	pub const PASSTHRU_CENTRAL_NODE: Self = Self(1 << 3);
	pub const NO_DOCKING_SPLIT: Self = Self(1 << 4);
	pub const NO_RESIZE: Self = Self(1 << 5);
	pub const AUTO_HIDE_TAB_BAR: Self = Self(1 << 6);
	pub const NO_UNDOCKING: Self = Self(1 << 7);

	// Private / saved node flags matching imgui_internal.h.
	pub const DOCK_SPACE: Self = Self(1 << 10);
	pub(crate) const CENTRAL_NODE: Self = Self(1 << 11);
	pub(crate) const NO_TAB_BAR: Self = Self(1 << 12);
	pub(crate) const HIDDEN_TAB_BAR: Self = Self(1 << 13);
	pub(crate) const NO_WINDOW_MENU_BUTTON: Self = Self(1 << 14);
	pub(crate) const NO_CLOSE_BUTTON: Self = Self(1 << 15);

	const SHARED_MASK: u32 = Self::NO_DOCKING_OVER_CENTRAL_NODE.0
		| Self::PASSTHRU_CENTRAL_NODE.0
		| Self::NO_DOCKING_SPLIT.0
		| Self::NO_RESIZE.0
		| Self::AUTO_HIDE_TAB_BAR.0
		| Self::NO_UNDOCKING.0;

	pub(crate) const fn contains(self, other: Self) -> bool {
		(self.0 & other.0) == other.0
	}

	pub const fn or(self, other: Self) -> Self {
		Self(self.0 | other.0)
	}

	pub(crate) const fn without(self, other: Self) -> Self {
		Self(self.0 & !other.0)
	}

	const fn shared(self) -> Self {
		Self(self.0 & Self::SHARED_MASK)
	}
}

/// Drop zone within a dock leaf pane (center merges tabs, edges split).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DockZone {
	Center,
	Left,
	Right,
	Top,
	Bottom,
}

/// Classify `point` inside `rect` into one of the five docking zones (outer
/// 25% edge quarters split, inner 50% merges).
pub(crate) fn classify_dock_zone(rect: Rect, point: [f32; 2]) -> DockZone {
	let w = rect.width().max(1.0);
	let h = rect.height().max(1.0);
	let u = ((point[0] - rect.min[0]) / w).clamp(0.0, 1.0);
	let v = ((point[1] - rect.min[1]) / h).clamp(0.0, 1.0);
	const EDGE: f32 = 0.25;
	let dl = u;
	let dr = 1.0 - u;
	let dt = v;
	let db = 1.0 - v;
	let best = dl.min(dr).min(dt).min(db);
	if best > EDGE {
		DockZone::Center
	} else if best == dl {
		DockZone::Left
	} else if best == dr {
		DockZone::Right
	} else if best == dt {
		DockZone::Top
	} else {
		DockZone::Bottom
	}
}

/// Compute the translucent preview rectangle for dropping into `zone` of `rect`.
pub(crate) fn dock_zone_preview_rect(rect: Rect, zone: DockZone) -> Rect {
	let half_w = (rect.width() * 0.5).round();
	let half_h = (rect.height() * 0.5).round();
	match zone {
		DockZone::Center => rect,
		DockZone::Left => Rect::new(rect.min, [rect.min[0] + half_w, rect.max[1]]),
		DockZone::Right => Rect::new([rect.max[0] - half_w, rect.min[1]], rect.max),
		DockZone::Top => Rect::new(rect.min, [rect.max[0], rect.min[1] + half_h]),
		DockZone::Bottom => Rect::new([rect.min[0], rect.max[1] - half_h], rect.max),
	}
}

/// Draw the docking preview fill/border and centered 5-zone compass directly
/// into `draw` (clipped to `clip`). Used by both `Frame::dock_space` and
/// `Workspace` chrome.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_dock_preview_and_compass(
	draw: &mut DrawList,
	target_rect: Rect,
	content_rect: Rect,
	zone: DockZone,
	allow_split: bool,
	style: &Style,
	font: &Font,
	scale: f32,
	clip: Rect,
) {
	let accent = style.colors.tab_selected_overline;
	let preview_fill = style.colors.docking_preview;
	let preview_border = mul_alpha(accent, 0.92);
	let effective_zone = if allow_split { zone } else { DockZone::Center };
	let preview = dock_zone_preview_rect(target_rect, effective_zone);
	let radius = style.window_rounding;
	draw.rect_filled_rounded(
		preview,
		preview_fill,
		radius,
		RoundCorners::ALL,
		font.white,
		clip,
	);
	draw.rect_stroke(
		preview,
		preview_border,
		radius,
		RoundCorners::ALL,
		(2.0 * scale).round().max(1.0),
		font.white,
		clip,
	);

	// Centered 5-zone compass when target pane has room.
	let cell = (22.0 * scale).round();
	let gap = (4.0 * scale).round();
	if content_rect.width() >= cell * 4.5 && content_rect.height() >= cell * 4.5 {
		let c = content_rect.center();
		let step = cell + gap;
		let all_zones = [
			(DockZone::Center, [0.0, 0.0]),
			(DockZone::Left, [-step, 0.0]),
			(DockZone::Right, [step, 0.0]),
			(DockZone::Top, [0.0, -step]),
			(DockZone::Bottom, [0.0, step]),
		];
		let count = if allow_split { 5 } else { 1 };
		let bg_idle = mul_alpha(style.colors.title_bg, 0.88);
		let border_idle = style.colors.frame_bg_hovered;
		let inner_idle = mul_alpha(style.colors.text_disabled, 0.75);
		let white_uv = Rect::new(font.white.uv, font.white.uv);
		for &(z, [ox, oy]) in &all_zones[..count] {
			let active = z == effective_zone;
			let box_rect = Rect::new(
				[c[0] + ox - cell * 0.5, c[1] + oy - cell * 0.5],
				[c[0] + ox + cell * 0.5, c[1] + oy + cell * 0.5],
			);
			draw.rect_filled_rounded(
				box_rect,
				if active { accent } else { bg_idle },
				0.0,
				RoundCorners::NONE,
				font.white,
				clip,
			);
			draw.rect_stroke(
				box_rect,
				if active {
					style.colors.text
				} else {
					border_idle
				},
				0.0,
				RoundCorners::NONE,
				1.0,
				font.white,
				clip,
			);
			let pad = (4.0 * scale).round();
			let inner = Rect::new(
				[box_rect.min[0] + pad, box_rect.min[1] + pad],
				[box_rect.max[0] - pad, box_rect.max[1] - pad],
			);
			let half_w = inner.width() * 0.45;
			let half_h = inner.height() * 0.45;
			let glyph = match z {
				DockZone::Left => Rect::new(inner.min, [inner.min[0] + half_w, inner.max[1]]),
				DockZone::Right => Rect::new([inner.max[0] - half_w, inner.min[1]], inner.max),
				DockZone::Top => Rect::new(inner.min, [inner.max[0], inner.min[1] + half_h]),
				DockZone::Bottom => Rect::new([inner.min[0], inner.max[1] - half_h], inner.max),
				DockZone::Center => inner,
			};
			draw.quad(
				glyph,
				white_uv,
				if active {
					style.colors.text
				} else {
					inner_idle
				},
				font.white.texture,
				clip,
			);
		}
	}
}

/// Draw the floating dragged-tab ghost pill near `pointer`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_dragged_tab_pill(
	draw: &mut DrawList,
	label: &str,
	pointer: [f32; 2],
	style: &Style,
	font: &Font,
	font_size: f32,
	scale: f32,
	clip: Rect,
) {
	let accent = style.colors.tab_selected_overline;
	let white_uv = Rect::new(font.white.uv, font.white.uv);
	let pad_x = style.frame_padding[0] + 4.0 * scale;
	let pill_w = (font.line_width(label, font_size) + pad_x * 2.0)
		.clamp(64.0 * scale, 180.0 * scale)
		.round();
	let pill_h = (24.0 * scale).round();
	let pill_x = (pointer[0] + 12.0 * scale)
		.min(clip.max[0] - pill_w - 4.0)
		.max(clip.min[0] + 4.0);
	let pill_y = (pointer[1] - pill_h * 0.5)
		.min(clip.max[1] - pill_h - 4.0)
		.max(clip.min[1] + 4.0);
	let pill = Rect::new([pill_x, pill_y], [pill_x + pill_w, pill_y + pill_h]);
	draw.rect_filled_rounded(
		pill,
		mul_alpha(style.colors.popup_bg, 0.94),
		style.tab_rounding,
		RoundCorners::NONE,
		font.white,
		clip,
	);
	draw.quad(
		Rect::new(
			pill.min,
			[pill.max[0], pill.min[1] + style.tab_bar_overline_size],
		),
		white_uv,
		accent,
		font.white.texture,
		clip,
	);
	draw.rect_stroke(
		pill,
		style.colors.frame_bg_hovered,
		style.tab_rounding,
		RoundCorners::NONE,
		1.0,
		font.white,
		clip,
	);
	let text_rect = Rect::new(
		[pill.min[0] + pad_x, pill.min[1]],
		[pill.max[0] - pad_x, pill.max[1]],
	);
	font.draw_label_ellipsis(label, font_size, text_rect, [0.0, 0.5], clip, |pos, uv| {
		draw.quad(pos, uv, style.colors.text, font.white.texture, clip)
	});
}

/// One node in a single-window Dear ImGui dock tree (`ImGuiDockNode`).
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct DockNode {
	pub(crate) id: u32,
	pub(crate) parent: Option<u32>,
	pub(crate) children: [Option<u32>; 2],
	pub(crate) split_axis: Option<SplitAxis>,
	pub(crate) flags: DockNodeFlags,
	pub(crate) rect: Rect,
	pub(crate) tab_bar_rect: Rect,
	pub(crate) content_rect: Rect,
	pub(crate) size_ref: [f32; 2],
	pub(crate) windows: Vec<String>,
	pub(crate) selected_tab_id: u32,
	pub(crate) has_central_node_child: bool,
	pub(crate) last_frame_alive: u64,
}

#[allow(dead_code)]
impl DockNode {
	fn new(id: u32, flags: DockNodeFlags) -> Self {
		Self {
			id,
			parent: None,
			children: [None, None],
			split_axis: None,
			flags,
			rect: super::EMPTY_CLIP,
			tab_bar_rect: super::EMPTY_CLIP,
			content_rect: super::EMPTY_CLIP,
			size_ref: [0.0, 0.0],
			windows: Vec::new(),
			selected_tab_id: 0,
			has_central_node_child: flags.contains(DockNodeFlags::CENTRAL_NODE),
			last_frame_alive: 0,
		}
	}

	/// Persistent ID used to address this node in the dock builder.
	pub fn id(&self) -> u32 {
		self.id
	}

	pub fn is_root(&self) -> bool {
		self.parent.is_none()
	}

	pub fn is_split(&self) -> bool {
		self.children[0].is_some() && self.children[1].is_some()
	}

	pub fn is_leaf(&self) -> bool {
		!self.is_split()
	}

	pub fn is_dock_space(&self) -> bool {
		self.flags.contains(DockNodeFlags::DOCK_SPACE)
	}

	pub fn is_central_node(&self) -> bool {
		self.flags.contains(DockNodeFlags::CENTRAL_NODE)
	}

	pub fn selected_window(&self) -> Option<&str> {
		if self.windows.is_empty() {
			return None;
		}
		if self.selected_tab_id != 0
			&& let Some(w) = self
				.windows
				.iter()
				.find(|w| hash_label(w.as_bytes(), 0) == self.selected_tab_id)
		{
			return Some(w.as_str());
		}
		self.windows.first().map(String::as_str)
	}

	fn tab_bar_visible(&self) -> bool {
		if self.flags.contains(DockNodeFlags::NO_TAB_BAR)
			|| self.flags.contains(DockNodeFlags::HIDDEN_TAB_BAR)
		{
			return false;
		}
		if self.flags.contains(DockNodeFlags::AUTO_HIDE_TAB_BAR) && self.windows.len() <= 1 {
			return false;
		}
		!self.windows.is_empty()
	}
}

#[derive(Clone, Debug)]
struct DockDrag {
	dockspace_id: u32,
	source_node: u32,
	window_name: String,
	press_pos: [f32; 2],
	dragging: bool,
}

#[derive(Clone, Debug)]
struct LeafLayout {
	node_id: u32,
	rect: Rect,
	tab_bar_rect: Rect,
	content_rect: Rect,
	tab_slots: Vec<Rect>,
	flags: DockNodeFlags,
}

/// Persistent single-window docking state owned by [`super::Context`].
/// Donor: `ImGuiDockContext`.
#[derive(Default)]
pub(super) struct DockContext {
	nodes: BTreeMap<u32, DockNode>,
	window_to_node: BTreeMap<String, u32>,
	active_drag: Option<DockDrag>,
	pub(super) settings_dirty: bool,
}

const DOCK_SPLITTER_SIZE: f32 = 4.0;
const DOCK_MIN_NODE_SIZE: f32 = 48.0;
const MAX_DOCK_DEPTH: usize = 64;

impl DockContext {
	pub(super) fn clear_drag(&mut self) {
		self.active_drag = None;
	}

	pub(super) fn is_dragging(&self) -> bool {
		self.active_drag.as_ref().is_some_and(|d| d.dragging)
	}

	fn gen_node_id(&self) -> u32 {
		let mut id = 1u32;
		while self.nodes.contains_key(&id) {
			id = id.wrapping_add(1).max(1);
		}
		id
	}

	pub(super) fn add_node(&mut self, mut id: u32, mut flags: DockNodeFlags) -> u32 {
		if id == 0 {
			id = self.gen_node_id();
		}
		if let Some(existing) = self.nodes.get_mut(&id) {
			existing.flags = existing.flags.or(flags);
			return id;
		}
		if flags.contains(DockNodeFlags::DOCK_SPACE) {
			flags = flags.or(DockNodeFlags::CENTRAL_NODE);
		}
		self.nodes.insert(id, DockNode::new(id, flags));
		self.settings_dirty = true;
		id
	}

	pub(super) fn remove_node(&mut self, root_id: u32) {
		let mut stack = vec![root_id];
		let mut to_remove = Vec::new();
		while let Some(id) = stack.pop() {
			if let Some(node) = self.nodes.get(&id) {
				to_remove.push(id);
				for child in node.children.into_iter().flatten() {
					stack.push(child);
				}
			}
		}
		if let Some(parent_id) = self.nodes.get(&root_id).and_then(|n| n.parent)
			&& let Some(parent) = self.nodes.get_mut(&parent_id)
		{
			for slot in &mut parent.children {
				if *slot == Some(root_id) {
					*slot = None;
				}
			}
		}
		for id in &to_remove {
			if let Some(node) = self.nodes.remove(id) {
				for w in node.windows {
					if self.window_to_node.get(&w) == Some(id) {
						self.window_to_node.remove(&w);
					}
				}
			}
		}
		if !to_remove.is_empty() {
			self.settings_dirty = true;
		}
	}

	pub(super) fn remove_node_child_nodes(&mut self, root_id: u32) {
		let Some(root) = self.nodes.get(&root_id) else {
			return;
		};
		let mut stack: Vec<u32> = root.children.into_iter().flatten().collect();
		let mut removed = Vec::new();
		let mut moved_windows = Vec::new();
		let mut had_central = root.is_central_node();
		while let Some(id) = stack.pop() {
			if let Some(node) = self.nodes.get(&id) {
				removed.push(id);
				had_central |= node.is_central_node();
				for child in node.children.into_iter().flatten() {
					stack.push(child);
				}
			}
		}
		for id in removed {
			if let Some(node) = self.nodes.remove(&id) {
				moved_windows.extend(node.windows);
			}
		}
		if let Some(root) = self.nodes.get_mut(&root_id) {
			root.children = [None, None];
			root.split_axis = None;
			if had_central {
				root.flags = root.flags.or(DockNodeFlags::CENTRAL_NODE);
				root.has_central_node_child = true;
			}
			for w in moved_windows {
				if !root.windows.contains(&w) {
					root.windows.push(w.clone());
				}
				self.window_to_node.insert(w, root_id);
			}
			if root.selected_tab_id == 0
				&& let Some(first) = root.windows.first()
			{
				root.selected_tab_id = hash_label(first.as_bytes(), 0);
			}
		}
		self.settings_dirty = true;
	}

	pub(super) fn set_node_pos(&mut self, id: u32, pos: [f32; 2]) {
		if let Some(node) = self.nodes.get_mut(&id) {
			let sz = [node.rect.width(), node.rect.height()];
			node.rect = Rect::new(pos, [pos[0] + sz[0], pos[1] + sz[1]]);
		}
	}

	pub(super) fn set_node_size(&mut self, id: u32, size: [f32; 2]) {
		if let Some(node) = self.nodes.get_mut(&id) {
			let min = node.rect.min;
			node.rect = Rect::new(min, [min[0] + size[0].max(0.0), min[1] + size[1].max(0.0)]);
			node.size_ref = [size[0].max(0.0), size[1].max(0.0)];
		}
	}

	/// Split `node_id` along `split_dir` (`Left`, `Right`, `Up`, `Down`) with
	/// `size_ratio_for_node_at_dir` in `(0, 1)`. Returns `(id_at_dir, id_at_opposite_dir)`.
	/// Donor: `imgui.cpp::DockBuilderSplitNode`.
	pub(super) fn split_node(
		&mut self,
		node_id: u32,
		split_dir: Dir,
		size_ratio_for_node_at_dir: f32,
	) -> Option<(u32, u32)> {
		let (axis, dir_is_first) = match split_dir {
			Dir::Left => (SplitAxis::Horizontal, true),
			Dir::Right => (SplitAxis::Horizontal, false),
			Dir::Up => (SplitAxis::Vertical, true),
			Dir::Down => (SplitAxis::Vertical, false),
		};
		let parent_snapshot = self.nodes.get(&node_id)?.clone();
		if parent_snapshot.is_split() || !size_ratio_for_node_at_dir.is_finite() {
			return None;
		}
		let mut ancestor = parent_snapshot.parent;
		for depth in 1..=MAX_DOCK_DEPTH {
			let Some(id) = ancestor else { break };
			if depth == MAX_DOCK_DEPTH {
				return None;
			}
			ancestor = self.nodes.get(&id)?.parent;
		}
		let ratio_at_dir = size_ratio_for_node_at_dir.clamp(0.05, 0.95);
		let ratio_first = if dir_is_first {
			ratio_at_dir
		} else {
			1.0 - ratio_at_dir
		};

		let base_size = [
			if parent_snapshot.size_ref[0] > 0.0 {
				parent_snapshot.size_ref[0]
			} else if parent_snapshot.rect.width() > 0.0 {
				parent_snapshot.rect.width()
			} else {
				400.0
			},
			if parent_snapshot.size_ref[1] > 0.0 {
				parent_snapshot.size_ref[1]
			} else if parent_snapshot.rect.height() > 0.0 {
				parent_snapshot.rect.height()
			} else {
				300.0
			},
		];

		let id_0 = self.gen_node_id();
		let shared = parent_snapshot.flags.shared();
		let mut child_0 = DockNode::new(id_0, shared);
		child_0.parent = Some(node_id);
		self.nodes.insert(id_0, child_0);

		let id_1 = self.gen_node_id();
		let mut child_1 = DockNode::new(id_1, shared);
		child_1.parent = Some(node_id);
		self.nodes.insert(id_1, child_1);

		let (id_at_dir, id_at_opposite) = if dir_is_first {
			(id_0, id_1)
		} else {
			(id_1, id_0)
		};

		let (size_0, size_1) = match axis {
			SplitAxis::Horizontal => {
				let w0 = (base_size[0] * ratio_first).round().max(DOCK_MIN_NODE_SIZE);
				let w1 = (base_size[0] - w0).max(DOCK_MIN_NODE_SIZE);
				([w0, base_size[1]], [w1, base_size[1]])
			}
			SplitAxis::Vertical => {
				let h0 = (base_size[1] * ratio_first).round().max(DOCK_MIN_NODE_SIZE);
				let h1 = (base_size[1] - h0).max(DOCK_MIN_NODE_SIZE);
				([base_size[0], h0], [base_size[0], h1])
			}
		};

		// Move existing windows & CentralNode status from `node_id` into `id_at_opposite`.
		let was_central = parent_snapshot.is_central_node();
		let moved_windows = parent_snapshot.windows.clone();
		let prev_selected = parent_snapshot.selected_tab_id;

		if let Some(c0) = self.nodes.get_mut(&id_0) {
			c0.size_ref = size_0;
		}
		if let Some(c1) = self.nodes.get_mut(&id_1) {
			c1.size_ref = size_1;
		}
		if let Some(opp) = self.nodes.get_mut(&id_at_opposite) {
			if was_central {
				opp.flags = opp.flags.or(DockNodeFlags::CENTRAL_NODE);
				opp.has_central_node_child = true;
			}
			opp.windows = moved_windows.clone();
			opp.selected_tab_id = prev_selected;
		}
		for w in moved_windows {
			self.window_to_node.insert(w, id_at_opposite);
		}

		if let Some(parent) = self.nodes.get_mut(&node_id) {
			parent.children = [Some(id_0), Some(id_1)];
			parent.split_axis = Some(axis);
			parent.windows.clear();
			parent.selected_tab_id = 0;
			parent.flags = parent.flags.without(DockNodeFlags::CENTRAL_NODE);
			parent.has_central_node_child = was_central;
		}

		let root = self.root_of(node_id);
		self.refresh_central_flags(root);
		self.settings_dirty = true;
		Some((id_at_dir, id_at_opposite))
	}

	/// Dock `window_name` into leaf node `node_id`, removing it from any prior
	/// node (collapsing empty non-central leaves).
	pub(super) fn dock_window(&mut self, window_name: &str, node_id: u32) {
		self.dock_window_at(window_name, node_id, None);
	}

	fn dock_window_at(&mut self, window_name: &str, mut target_id: u32, insert_at: Option<usize>) {
		if !self.nodes.contains_key(&target_id) {
			return;
		}
		// Resolve split target to its fallback leaf.
		if self.nodes[&target_id].is_split()
			&& let Some(leaf) = self.find_fallback_leaf(target_id)
		{
			target_id = leaf;
		}
		// Remove from previous node first (remembering if target_id gets promoted
		// via empty-sibling collapse!).
		if let Some(prev_id) = self.window_to_node.get(window_name).copied() {
			if prev_id == target_id {
				if let Some(node) = self.nodes.get_mut(&target_id)
					&& let Some(old_idx) = node.windows.iter().position(|w| w == window_name)
				{
					let w = node.windows.remove(old_idx);
					let idx = insert_at
						.map(|pos| {
							let adjusted = if pos > old_idx { pos - 1 } else { pos };
							adjusted.min(node.windows.len())
						})
						.unwrap_or(node.windows.len());
					node.windows.insert(idx, w);
					node.selected_tab_id = hash_label(window_name.as_bytes(), 0);
				}
				self.settings_dirty = true;
				return;
			}
			let remapped = self.remove_window_from_node(window_name, prev_id);
			if let Some((old_sibling, promoted_parent)) = remapped
				&& target_id == old_sibling
			{
				target_id = promoted_parent;
			}
		}

		if let Some(node) = self.nodes.get_mut(&target_id) {
			let idx = insert_at
				.map(|p| p.min(node.windows.len()))
				.unwrap_or(node.windows.len());
			node.windows.insert(idx, window_name.to_owned());
			node.selected_tab_id = hash_label(window_name.as_bytes(), 0);
			self
				.window_to_node
				.insert(window_name.to_owned(), target_id);
			self.settings_dirty = true;
		}
	}

	pub(super) fn undock_window(&mut self, window_name: &str) {
		if let Some(node_id) = self.window_to_node.remove(window_name) {
			let _ = self.remove_window_from_node(window_name, node_id);
			self.settings_dirty = true;
		}
	}

	/// Remove `window_name` from `node_id`. If `node_id` becomes empty and is
	/// neither CentralNode nor a root DockSpace, remove it and merge its sibling
	/// into its parent (returning `Some((old_sibling_id, parent_id))`).
	fn remove_window_from_node(&mut self, window_name: &str, node_id: u32) -> Option<(u32, u32)> {
		let should_collapse = if let Some(node) = self.nodes.get_mut(&node_id) {
			if let Some(pos) = node.windows.iter().position(|w| w == window_name) {
				node.windows.remove(pos);
			}
			let tab_id = hash_label(window_name.as_bytes(), 0);
			if node.selected_tab_id == tab_id {
				node.selected_tab_id = node
					.windows
					.first()
					.map_or(0, |w| hash_label(w.as_bytes(), 0));
			}
			node.windows.is_empty()
				&& !node.is_central_node()
				&& !node.is_dock_space()
				&& node.parent.is_some()
		} else {
			false
		};
		if self.window_to_node.get(window_name) == Some(&node_id) {
			self.window_to_node.remove(window_name);
		}
		if !should_collapse {
			return None;
		}

		let parent_id = self.nodes.get(&node_id)?.parent?;
		let parent_children = self.nodes.get(&parent_id)?.children;
		let sibling_id = if parent_children[0] == Some(node_id) {
			parent_children[1]?
		} else {
			parent_children[0]?
		};
		self.nodes.remove(&node_id);
		let sibling = self.nodes.remove(&sibling_id)?;

		// Promote sibling's contents and subtree into `parent_id` (preserving
		// `parent_id`'s DockSpace flag & parent link).
		let sib_children = sibling.children;
		let sib_windows = sibling.windows.clone();
		for child_id in sib_children.into_iter().flatten() {
			if let Some(c) = self.nodes.get_mut(&child_id) {
				c.parent = Some(parent_id);
			}
		}
		for w in &sib_windows {
			self.window_to_node.insert(w.clone(), parent_id);
		}
		if let Some(parent) = self.nodes.get_mut(&parent_id) {
			let keep_dockspace = if parent.is_dock_space() {
				DockNodeFlags::DOCK_SPACE
			} else {
				DockNodeFlags::NONE
			};
			parent.children = sib_children;
			parent.split_axis = sibling.split_axis;
			parent.windows = sib_windows;
			parent.selected_tab_id = sibling.selected_tab_id;
			parent.flags = sibling.flags.or(keep_dockspace);
			parent.has_central_node_child = sibling.has_central_node_child;
		}
		let root = self.root_of(parent_id);
		self.refresh_central_flags(root);
		Some((sibling_id, parent_id))
	}

	pub(super) fn node(&self, id: u32) -> Option<&DockNode> {
		self.nodes.get(&id)
	}

	pub(super) fn window_node_id(&self, window_name: &str) -> Option<u32> {
		self.window_to_node.get(window_name).copied()
	}

	pub(super) fn central_node(&self, id: u32) -> Option<&DockNode> {
		let root = self.root_of(id);
		self.find_central_rec(root)
	}

	fn find_central_rec(&self, id: u32) -> Option<&DockNode> {
		let node = self.nodes.get(&id)?;
		if node.is_central_node() {
			return Some(node);
		}
		for child in node.children.into_iter().flatten() {
			if let Some(found) = self.find_central_rec(child) {
				return Some(found);
			}
		}
		None
	}

	fn find_fallback_leaf(&self, id: u32) -> Option<u32> {
		let node = self.nodes.get(&id)?;
		if node.is_leaf() {
			return Some(id);
		}
		for child in node.children.into_iter().flatten() {
			if let Some(found) = self.find_fallback_leaf(child) {
				return Some(found);
			}
		}
		None
	}

	fn root_of(&self, mut id: u32) -> u32 {
		while let Some(parent) = self.nodes.get(&id).and_then(|n| n.parent) {
			id = parent;
		}
		id
	}

	fn refresh_central_flags(&mut self, id: u32) -> bool {
		let Some((children, is_central)) = self
			.nodes
			.get(&id)
			.map(|n| (n.children, n.is_central_node()))
		else {
			return false;
		};
		let mut has = is_central;
		for child in children.into_iter().flatten() {
			has |= self.refresh_central_flags(child);
		}
		if let Some(node) = self.nodes.get_mut(&id) {
			node.has_central_node_child = has;
		}
		has
	}

	pub(super) fn finish(&mut self, root_id: u32) {
		let root = self.root_of(root_id);
		self.refresh_central_flags(root);
		if let Some(rect) = self.nodes.get(&root).map(|n| n.rect)
			&& rect.width() > 0.0
			&& rect.height() > 0.0
		{
			self.update_pos_size(root, rect, DOCK_SPLITTER_SIZE);
		}
	}

	/// Donor `DockNodeTreeUpdatePosSize` (`imgui.cpp:20711-20742`): compute exact
	/// child rectangles using `SizeRef` and central-node remainder priority.
	fn update_pos_size(&mut self, id: u32, rect: Rect, spacing: f32) {
		let Some((children, split_axis)) = self.nodes.get(&id).map(|n| (n.children, n.split_axis))
		else {
			return;
		};
		if let Some(node) = self.nodes.get_mut(&id) {
			node.rect = rect;
			if node.size_ref[0] <= 0.0 {
				node.size_ref[0] = rect.width();
			}
			if node.size_ref[1] <= 0.0 {
				node.size_ref[1] = rect.height();
			}
		}
		let (Some(c0_id), Some(c1_id), Some(axis)) = (children[0], children[1], split_axis) else {
			return;
		};
		let (c0_ref, c0_central) = self.nodes.get(&c0_id).map_or(([0.0; 2], false), |n| {
			(n.size_ref, n.has_central_node_child)
		});
		let (c1_ref, c1_central) = self.nodes.get(&c1_id).map_or(([0.0; 2], false), |n| {
			(n.size_ref, n.has_central_node_child)
		});

		let ax = match axis {
			SplitAxis::Horizontal => 0,
			SplitAxis::Vertical => 1,
		};
		let total = match axis {
			SplitAxis::Horizontal => rect.width(),
			SplitAxis::Vertical => rect.height(),
		};
		let avail = (total - spacing).max(0.0);
		let min_each = DOCK_MIN_NODE_SIZE.min(avail * 0.5);

		let size_0 = if c0_ref[ax] > 0.0 && c1_central && !c0_central {
			c0_ref[ax].clamp(min_each, (avail - min_each).max(min_each))
		} else if c1_ref[ax] > 0.0 && c0_central && !c1_central {
			let s1 = c1_ref[ax].clamp(min_each, (avail - min_each).max(min_each));
			(avail - s1).max(min_each)
		} else {
			let denom = (c0_ref[ax] + c1_ref[ax]).max(1.0);
			let ratio = if c0_ref[ax] > 0.0 && c1_ref[ax] > 0.0 {
				c0_ref[ax] / denom
			} else {
				0.5
			};
			(avail * ratio + 0.5)
				.trunc()
				.clamp(min_each, (avail - min_each).max(min_each))
		};
		let ratio = if avail > 0.0 { size_0 / avail } else { 0.5 };
		let (r0, _, r1) = split_rects(rect, axis, spacing, ratio);
		self.update_pos_size(c0_id, r0, spacing);
		self.update_pos_size(c1_id, r1, spacing);
	}

	/// Serialize dock trees and window dock bindings to Dear ImGui's
	/// `[Docking][Data]` + `[Window][Name]` `.ini` format.
	/// Donor: `imgui.cpp::DockSettingsHandler_WriteAll` (`22001-22065`).
	pub(super) fn save_ini(&self) -> String {
		let mut out = String::new();
		// Emit window bindings first (matching Dear ImGui's ini layout).
		for (name, &node_id) in &self.window_to_node {
			let order = self
				.nodes
				.get(&node_id)
				.and_then(|n| n.windows.iter().position(|w| w == name))
				.unwrap_or(0);
			out.push_str(&format!("[Window][{name}]\n"));
			out.push_str(&format!("DockId=0x{node_id:08X},{order}\n\n"));
		}

		// Collect root dock trees depth-first.
		let mut entries: Vec<(usize, &DockNode)> = Vec::new();
		for node in self.nodes.values() {
			if node.is_root() {
				self.collect_ini_nodes(node.id, 0, &mut entries);
			}
		}
		if entries.is_empty() {
			return out;
		}
		let max_depth = entries.iter().map(|(d, _)| *d).max().unwrap_or(0);
		out.push_str("[Docking][Data]\n");
		for (depth, node) in entries {
			let indent = "  ".repeat(depth);
			let kind = if node.is_dock_space() {
				"DockSpace"
			} else {
				"DockNode "
			};
			let pad = "  ".repeat(max_depth.saturating_sub(depth));
			out.push_str(&format!("{indent}{kind}{pad} ID=0x{:08X}", node.id));
			if let Some(parent) = node.parent {
				out.push_str(&format!(
					" Parent=0x{parent:08X} SizeRef={},{}",
					node.size_ref[0].round() as i32,
					node.size_ref[1].round() as i32,
				));
			} else {
				out.push_str(&format!(
					" Pos={},{} Size={},{}",
					node.rect.min[0].round() as i32,
					node.rect.min[1].round() as i32,
					node.rect.width().round() as i32,
					node.rect.height().round() as i32,
				));
			}
			if let Some(axis) = node.split_axis {
				let c = match axis {
					SplitAxis::Horizontal => 'X',
					SplitAxis::Vertical => 'Y',
				};
				out.push_str(&format!(" Split={c}"));
			}
			if node.flags.contains(DockNodeFlags::NO_RESIZE) {
				out.push_str(" NoResize=1");
			}
			if node.flags.contains(DockNodeFlags::CENTRAL_NODE) {
				out.push_str(" CentralNode=1");
			}
			if node.flags.contains(DockNodeFlags::NO_TAB_BAR) {
				out.push_str(" NoTabBar=1");
			}
			if node.flags.contains(DockNodeFlags::HIDDEN_TAB_BAR) {
				out.push_str(" HiddenTabBar=1");
			}
			if node.flags.contains(DockNodeFlags::NO_WINDOW_MENU_BUTTON) {
				out.push_str(" NoWindowMenuButton=1");
			}
			if node.flags.contains(DockNodeFlags::NO_CLOSE_BUTTON) {
				out.push_str(" NoCloseButton=1");
			}
			if node.selected_tab_id != 0 {
				out.push_str(&format!(" Selected=0x{:08X}", node.selected_tab_id));
			}
			out.push('\n');
		}
		out
	}

	fn collect_ini_nodes<'a>(&'a self, id: u32, depth: usize, out: &mut Vec<(usize, &'a DockNode)>) {
		if let Some(node) = self.nodes.get(&id) {
			out.push((depth, node));
			for child in node.children.into_iter().flatten() {
				self.collect_ini_nodes(child, depth + 1, out);
			}
		}
	}

	/// Parse Dear ImGui `[Docking][Data]` and `[Window][Name]` `.ini` sections
	/// and rebuild the dock tree and window tab assignments.
	/// Donor: `imgui.cpp::DockSettingsHandler_ReadLine` (`21939-21978`).
	pub(super) fn parse_ini(ini: &str) -> Option<Self> {
		let mut dock = Self::default();
		enum Section {
			None,
			Docking,
			Window(String),
		}
		let mut section = Section::None;
		let mut pending_windows: Vec<(u32, usize, String)> = Vec::new();
		let mut parsed_order: Vec<u32> = Vec::new();

		for raw_line in ini.lines() {
			let line = raw_line.trim();
			if line.is_empty() || line.starts_with(';') {
				continue;
			}
			if line.starts_with('[') && line.ends_with(']') {
				if line == "[Docking][Data]" {
					section = Section::Docking;
				} else if let Some(rest) = line.strip_prefix("[Window][")
					&& let Some(name) = rest.strip_suffix(']')
				{
					section = Section::Window(name.to_owned());
				} else {
					section = Section::None;
				}
				continue;
			}

			match &section {
				Section::Window(name) => {
					if let Some(val) = line.strip_prefix("DockId=") {
						let mut parts = val.split(',');
						if let Some(id_str) = parts.next()
							&& let Some(dock_id) = parse_hex_u32(id_str)
						{
							let order = parts
								.next()
								.and_then(|s| s.trim().parse::<usize>().ok())
								.unwrap_or(0);
							pending_windows.push((dock_id, order, name.clone()));
						}
					}
				}
				Section::Docking => {
					let (mut flags, rest) = if let Some(r) = line.strip_prefix("DockSpace") {
						(DockNodeFlags::DOCK_SPACE, r)
					} else if let Some(r) = line.strip_prefix("DockNode") {
						(DockNodeFlags::NONE, r)
					} else {
						continue;
					};
					let mut id = 0u32;
					let mut parent: Option<u32> = None;
					let mut pos = [0.0_f32; 2];
					let mut size = [0.0_f32; 2];
					let mut size_ref = [0.0_f32; 2];
					let mut split_axis: Option<SplitAxis> = None;
					let mut selected_tab_id = 0u32;

					for token in rest.split_whitespace() {
						if token.starts_with(';') {
							break;
						}
						if let Some(v) = token.strip_prefix("ID=") {
							id = parse_hex_u32(v).unwrap_or(0);
						} else if let Some(v) = token.strip_prefix("Parent=") {
							parent = parse_hex_u32(v).filter(|&p| p != 0);
						} else if let Some(v) = token.strip_prefix("Pos=") {
							if let Some(xy) = parse_pair_f32(v) {
								pos = xy;
							}
						} else if let Some(v) = token.strip_prefix("Size=") {
							if let Some(xy) = parse_pair_f32(v) {
								size = xy;
							}
						} else if let Some(v) = token.strip_prefix("SizeRef=") {
							if let Some(xy) = parse_pair_f32(v) {
								size_ref = xy;
							}
						} else if let Some(v) = token.strip_prefix("Split=") {
							split_axis = match v {
								"X" => Some(SplitAxis::Horizontal),
								"Y" => Some(SplitAxis::Vertical),
								_ => None,
							};
						} else if token == "NoResize=1" {
							flags = flags.or(DockNodeFlags::NO_RESIZE);
						} else if token == "CentralNode=1" {
							flags = flags.or(DockNodeFlags::CENTRAL_NODE);
						} else if token == "NoTabBar=1" {
							flags = flags.or(DockNodeFlags::NO_TAB_BAR);
						} else if token == "HiddenTabBar=1" {
							flags = flags.or(DockNodeFlags::HIDDEN_TAB_BAR);
						} else if token == "NoWindowMenuButton=1" {
							flags = flags.or(DockNodeFlags::NO_WINDOW_MENU_BUTTON);
						} else if token == "NoCloseButton=1" {
							flags = flags.or(DockNodeFlags::NO_CLOSE_BUTTON);
						} else if let Some(v) = token.strip_prefix("Selected=") {
							selected_tab_id = parse_hex_u32(v).unwrap_or(0);
						}
					}
					if id == 0 {
						continue;
					}
					let mut node = DockNode::new(id, flags);
					node.parent = parent;
					node.split_axis = split_axis;
					node.selected_tab_id = selected_tab_id;
					if parent.is_none() {
						node.rect = Rect::new(pos, [pos[0] + size[0], pos[1] + size[1]]);
						node.size_ref = size;
					} else {
						node.size_ref = size_ref;
					}
					if dock.nodes.insert(id, node).is_some() {
						return None;
					}
					parsed_order.push(id);
				}
				Section::None => {}
			}
		}

		// Link children in parsed order (child 0 then child 1).
		for id in parsed_order {
			if let Some(pid) = dock.nodes[&id].parent {
				let parent = dock.nodes.get_mut(&pid)?;
				if parent.children[0].is_none() {
					parent.children[0] = Some(id);
				} else if parent.children[1].is_none() {
					parent.children[1] = Some(id);
				} else {
					return None;
				}
			}
		}

		// Attach docked windows sorted by DockOrder.
		pending_windows.sort_by_key(|&(node_id, order, _)| (node_id, order));
		for (node_id, _, name) in pending_windows {
			if let Some(node) = dock.nodes.get_mut(&node_id) {
				if node.children[0].is_some() || dock.window_to_node.contains_key(&name) {
					return None;
				}
				node.windows.push(name.clone());
				dock.window_to_node.insert(name, node_id);
			}
		}

		let roots: Vec<u32> = dock
			.nodes
			.values()
			.filter(|n| n.is_root())
			.map(|n| n.id)
			.collect();
		let mut stack: Vec<_> = roots.iter().map(|&id| (id, 0)).collect();
		let mut visited = 0;
		while let Some((id, depth)) = stack.pop() {
			let node = &dock.nodes[&id];
			if depth > MAX_DOCK_DEPTH
				|| node.children[0].is_some() != node.children[1].is_some()
				|| node.children[0].is_some() != node.split_axis.is_some()
			{
				return None;
			}
			visited += 1;
			stack.extend(
				node
					.children
					.into_iter()
					.flatten()
					.map(|id| (id, depth + 1)),
			);
		}
		// Single-parent nodes outside a rooted tree belong to a cycle.
		if visited != dock.nodes.len() {
			return None;
		}
		for root in roots {
			dock.finish(root);
		}
		dock.settings_dirty = false;
		Some(dock)
	}
}

fn parse_hex_u32(s: &str) -> Option<u32> {
	let s = s.trim();
	let hex = s
		.strip_prefix("0x")
		.or_else(|| s.strip_prefix("0X"))
		.unwrap_or(s);
	u32::from_str_radix(hex, 16).ok()
}

fn parse_pair_f32(s: &str) -> Option<[f32; 2]> {
	let (a, b) = s.split_once(',')?;
	let x = a.trim().parse::<f32>().ok()?;
	let y = b.trim().parse::<f32>().ok()?;
	(x.is_finite() && y.is_finite()).then_some([x, y])
}

/// Compute `(first, handle, second)` sub-rectangles for a split region.
pub(crate) fn split_rects(
	rect: Rect,
	axis: SplitAxis,
	handle_px: f32,
	ratio: f32,
) -> (Rect, Rect, Rect) {
	let total = match axis {
		SplitAxis::Horizontal => rect.width(),
		SplitAxis::Vertical => rect.height(),
	};
	let handle = handle_px.clamp(0.0, total);
	let available = (total - handle).max(0.0);
	let first_len = (available * ratio.clamp(0.0, 1.0))
		.round()
		.clamp(0.0, available);
	match axis {
		SplitAxis::Horizontal => {
			let split_x = rect.min[0] + first_len;
			let second_x = (split_x + handle).min(rect.max[0]);
			(
				Rect::new(rect.min, [split_x, rect.max[1]]),
				Rect::new([split_x, rect.min[1]], [second_x, rect.max[1]]),
				Rect::new([second_x, rect.min[1]], rect.max),
			)
		}
		SplitAxis::Vertical => {
			let split_y = rect.min[1] + first_len;
			let second_y = (split_y + handle).min(rect.max[1]);
			(
				Rect::new(rect.min, [rect.max[0], split_y]),
				Rect::new([rect.min[0], split_y], [rect.max[0], second_y]),
				Rect::new([rect.min[0], second_y], rect.max),
			)
		}
	}
}

fn insertion_index_for_x(slots: &[Rect], px: f32) -> usize {
	for (i, slot) in slots.iter().enumerate() {
		if px < slot.center()[0] {
			return i;
		}
	}
	slots.len()
}

fn insertion_bar_x(slots: &[Rect], bar: Rect, insert: usize) -> f32 {
	if slots.is_empty() {
		bar.min[0] + 2.0
	} else if insert == 0 {
		slots[0].min[0] + 1.0
	} else if insert >= slots.len() {
		slots[slots.len() - 1].max[0] - 1.0
	} else {
		slots[insert].min[0]
	}
}

impl Frame<'_> {
	/// Submit a single-window DockSpace covering `rect`, updating node geometry,
	/// interactive splitters, leaf tab bars, tab drag/split/merge, and the
	/// top-layer docking preview + 5-zone compass overlay.
	/// Donor: `imgui.cpp::DockSpace`.
	#[allow(dead_code)]
	pub fn dock_space(
		&mut self,
		dockspace_id: u32,
		rect: Rect,
		flags: DockNodeFlags,
		font: &Font,
		font_size: f32,
	) -> u32 {
		let id = if dockspace_id != 0 {
			dockspace_id
		} else {
			self.id("##DockSpace")
		};
		let frame_count = self.context.frame_count;
		let root_flags = flags.or(DockNodeFlags::DOCK_SPACE);
		self.context.dock.add_node(id, root_flags);
		if let Some(root) = self.context.dock.nodes.get_mut(&id) {
			root.last_frame_alive = frame_count;
			root.flags = root.flags.or(root_flags);
		}
		if flags.contains(DockNodeFlags::KEEP_ALIVE_ONLY) {
			return id;
		}

		// Cancel an active tab drag on Escape.
		if self.context.key_pressed(Key::Escape) {
			self.context.dock.active_drag = None;
		}

		let scale = (font_size / 13.0).max(0.5);
		let splitter_px = (DOCK_SPLITTER_SIZE * scale).round().max(2.0);
		self.context.dock.refresh_central_flags(id);
		self.context.dock.update_pos_size(id, rect, splitter_px);

		let mut leaves = Vec::new();
		let mut closes: Vec<(u32, String)> = Vec::new();
		let mut started_drag: Option<DockDrag> = None;
		self.render_dock_node(
			id,
			id,
			splitter_px,
			font,
			font_size,
			scale,
			&mut leaves,
			&mut closes,
			&mut started_drag,
		);

		// Process closed tabs.
		for (node_id, win_name) in closes {
			let _ = self
				.context
				.dock
				.remove_window_from_node(&win_name, node_id);
			self.context.dock.settings_dirty = true;
			self.context.dock.active_drag = None;
		}

		// Advance interactive tab drag state machine.
		if let Some(drag) = started_drag {
			self.context.dock.active_drag = Some(drag);
		}
		let pointer = self.mouse_pos();
		let left_down = self.is_mouse_down(MouseButton::Left);
		let mut completed_drop: Option<(u32, String)> = None;
		if let Some(drag) = self.context.dock.active_drag.as_mut()
			&& drag.dockspace_id == id
		{
			if left_down {
				let dx = pointer[0] - drag.press_pos[0];
				let dy = pointer[1] - drag.press_pos[1];
				if dx.hypot(dy) >= 4.0 * scale {
					drag.dragging = true;
				}
			} else {
				if drag.dragging {
					completed_drop = Some((drag.source_node, drag.window_name.clone()));
				}
				self.context.dock.active_drag = None;
			}
		}

		// Emit top-layer docking preview + 5-zone compass + floating tab pill into
		// `tooltip_draw` so it renders strictly above all docked window contents.
		if let Some(drag) = self.context.dock.active_drag.clone()
			&& drag.dockspace_id == id
			&& drag.dragging
		{
			let style = self.context.style.clone();
			let display_clip = self.display_rect();
			let accent = style.colors.tab_selected_overline;
			let white_uv = Rect::new(font.white.uv, font.white.uv);
			let draw = &mut self.context.tooltip_draw;

			if let Some(target) = leaves.iter().find(|l| l.rect.contains(pointer)) {
				let over_bar = target.tab_bar_rect.height() > 0.0 && target.tab_bar_rect.contains(pointer);
				let no_over_central = target.flags.contains(DockNodeFlags::CENTRAL_NODE)
					&& target
						.flags
						.contains(DockNodeFlags::NO_DOCKING_OVER_CENTRAL_NODE);
				if over_bar && !no_over_central {
					let insert = insertion_index_for_x(&target.tab_slots, pointer[0]);
					let x = insertion_bar_x(&target.tab_slots, target.tab_bar_rect, insert);
					let y0 = target.tab_bar_rect.min[1] + 2.0 * scale;
					let y1 = target.tab_bar_rect.max[1] - 2.0 * scale;
					let lw = (2.0 * scale).round().max(2.0);
					draw.quad(
						Rect::new([x - lw * 0.5, y0], [x + lw * 0.5, y1]),
						white_uv,
						accent,
						font.white.texture,
						display_clip,
					);
				} else if target.node_id != drag.source_node {
					let allow_split = !target.flags.contains(DockNodeFlags::NO_DOCKING_SPLIT);
					let zone = classify_dock_zone(target.rect, pointer);
					if !(no_over_central && zone == DockZone::Center) {
						draw_dock_preview_and_compass(
							draw,
							target.rect,
							target.content_rect,
							zone,
							allow_split,
							&style,
							font,
							scale,
							display_clip,
						);
					}
				}
			}
			draw_dragged_tab_pill(
				draw,
				&drag.window_name,
				pointer,
				&style,
				font,
				font_size,
				scale,
				display_clip,
			);
		}

		// Commit completed tab drop (reorder, merge, or edge split).
		if let Some((source_node, window_name)) = completed_drop {
			self.apply_dock_drop(&leaves, source_node, &window_name, pointer);
			self.context.dock.refresh_central_flags(id);
			self.context.dock.update_pos_size(id, rect, splitter_px);
		}

		id
	}

	#[allow(clippy::too_many_arguments)]
	fn render_dock_node(
		&mut self,
		dockspace_id: u32,
		node_id: u32,
		splitter_px: f32,
		font: &Font,
		font_size: f32,
		scale: f32,
		leaves: &mut Vec<LeafLayout>,
		closes: &mut Vec<(u32, String)>,
		started_drag: &mut Option<DockDrag>,
	) {
		let Some(snapshot) = self.context.dock.nodes.get(&node_id).cloned() else {
			return;
		};
		if let Some(node) = self.context.dock.nodes.get_mut(&node_id) {
			node.last_frame_alive = self.context.frame_count;
		}
		let style = self.context.style.clone();

		if let (Some(c0_id), Some(c1_id), Some(axis)) = (
			snapshot.children[0],
			snapshot.children[1],
			snapshot.split_axis,
		) {
			let (c0_rect, c0_flags) = self
				.context
				.dock
				.nodes
				.get(&c0_id)
				.map_or((super::EMPTY_CLIP, DockNodeFlags::NONE), |n| {
					(n.rect, n.flags)
				});
			let (c1_rect, c1_flags) = self
				.context
				.dock
				.nodes
				.get(&c1_id)
				.map_or((super::EMPTY_CLIP, DockNodeFlags::NONE), |n| {
					(n.rect, n.flags)
				});
			let ax = match axis {
				SplitAxis::Horizontal => 0,
				SplitAxis::Vertical => 1,
			};
			let total = match axis {
				SplitAxis::Horizontal => snapshot.rect.width(),
				SplitAxis::Vertical => snapshot.rect.height(),
			};
			let avail = (total - splitter_px).max(1.0);
			let cur_first = match axis {
				SplitAxis::Horizontal => c0_rect.width(),
				SplitAxis::Vertical => c0_rect.height(),
			};
			let mut ratio = (cur_first / avail).clamp(0.05, 0.95);
			let no_resize = snapshot.flags.contains(DockNodeFlags::NO_RESIZE)
				|| c0_flags.contains(DockNodeFlags::NO_RESIZE)
				|| c1_flags.contains(DockNodeFlags::NO_RESIZE);

			if no_resize {
				let (_, handle, _) = split_rects(snapshot.rect, axis, splitter_px, ratio);
				self.filled_rect(handle, font.white, style.colors.separator);
			} else {
				let min_px = (DOCK_MIN_NODE_SIZE * scale).round();
				let res = self.splitter(
					&format!("##dock_split_{node_id:08x}"),
					snapshot.rect,
					axis,
					&mut ratio,
					splitter_px,
					min_px,
					min_px,
					(2.0 * scale).round(),
					font,
				);
				if res.changed {
					let new_first = match axis {
						SplitAxis::Horizontal => res.first.width(),
						SplitAxis::Vertical => res.first.height(),
					};
					let new_second = match axis {
						SplitAxis::Horizontal => res.second.width(),
						SplitAxis::Vertical => res.second.height(),
					};
					if let Some(c0) = self.context.dock.nodes.get_mut(&c0_id) {
						c0.size_ref[ax] = new_first;
					}
					if let Some(c1) = self.context.dock.nodes.get_mut(&c1_id) {
						c1.size_ref[ax] = new_second;
					}
					self
						.context
						.dock
						.update_pos_size(c0_id, res.first, splitter_px);
					self
						.context
						.dock
						.update_pos_size(c1_id, res.second, splitter_px);
					self.context.dock.settings_dirty = true;
				}
			}

			let _ = c1_rect;
			self.render_dock_node(
				dockspace_id,
				c0_id,
				splitter_px,
				font,
				font_size,
				scale,
				leaves,
				closes,
				started_drag,
			);
			self.render_dock_node(
				dockspace_id,
				c1_id,
				splitter_px,
				font,
				font_size,
				scale,
				leaves,
				closes,
				started_drag,
			);
			return;
		}

		// Leaf node: draw optional tab bar and compute content rect.
		let show_bar = snapshot.tab_bar_visible();
		let bar_h = if show_bar {
			(26.0 * scale).round().min(snapshot.rect.height())
		} else {
			0.0
		};
		let tab_bar_rect = Rect::new(
			snapshot.rect.min,
			[snapshot.rect.max[0], snapshot.rect.min[1] + bar_h],
		);
		let content_rect = Rect::new(
			[snapshot.rect.min[0], tab_bar_rect.max[1]],
			snapshot.rect.max,
		);
		if let Some(node) = self.context.dock.nodes.get_mut(&node_id) {
			node.tab_bar_rect = tab_bar_rect;
			node.content_rect = content_rect;
		}

		// Empty non-passthru central node background (`DockingEmptyBg`).
		if snapshot.windows.is_empty()
			&& !snapshot
				.flags
				.contains(DockNodeFlags::PASSTHRU_CENTRAL_NODE)
		{
			self.filled_rect(content_rect, font.white, style.colors.docking_empty_bg);
		}

		let mut tab_slots = Vec::with_capacity(snapshot.windows.len());
		let mut selected_tab_id = snapshot.selected_tab_id;
		if selected_tab_id == 0
			&& let Some(first) = snapshot.windows.first()
		{
			selected_tab_id = hash_label(first.as_bytes(), 0);
		}
		if show_bar && bar_h > 0.0 {
			let count = snapshot.windows.len().max(1) as f32;
			let min_tab_w = (88.0 * scale)
				.round()
				.min((tab_bar_rect.width() / count).floor());
			let closable = !snapshot.flags.contains(DockNodeFlags::NO_CLOSE_BUTTON);
			let allow_undock = !snapshot.flags.contains(DockNodeFlags::NO_UNDOCKING);
			let pointer = self.mouse_pos();
			self.with_tab_bar_rect(
				&format!("##dock_tabs_{node_id:08x}"),
				tab_bar_rect,
				TabBarFlags::DOCK_TABS,
				min_tab_w,
				font,
				|frame| {
					for name in &snapshot.windows {
						let tab_hash = hash_label(name.as_bytes(), 0);
						let mut open = true;
						let open_arg = closable.then_some(&mut open);
						let resp = frame.tab_item_ex(
							&format!("{name}##{node_id:08x}_{name}"),
							open_arg,
							Some(selected_tab_id == tab_hash),
							true,
							font,
							font_size,
						);
						tab_slots.push(resp.rect);
						if resp.closed {
							closes.push((node_id, name.clone()));
						} else if resp.pressed || resp.held {
							selected_tab_id = tab_hash;
							if resp.held
								&& allow_undock
								&& started_drag.is_none()
								&& frame.context.dock.active_drag.is_none()
							{
								*started_drag = Some(DockDrag {
									dockspace_id,
									source_node: node_id,
									window_name: name.clone(),
									press_pos: pointer,
									dragging: false,
								});
							}
						}
					}
				},
			);
		}
		if let Some(node) = self.context.dock.nodes.get_mut(&node_id) {
			node.selected_tab_id = selected_tab_id;
		}
		leaves.push(LeafLayout {
			node_id,
			rect: snapshot.rect,
			tab_bar_rect,
			content_rect,
			tab_slots,
			flags: snapshot.flags,
		});
	}

	fn apply_dock_drop(
		&mut self,
		leaves: &[LeafLayout],
		source_node: u32,
		window_name: &str,
		pointer: [f32; 2],
	) {
		let Some(target) = leaves.iter().find(|l| l.rect.contains(pointer)) else {
			return;
		};
		let over_bar = target.tab_bar_rect.height() > 0.0 && target.tab_bar_rect.contains(pointer);
		let no_over_central = target.flags.contains(DockNodeFlags::CENTRAL_NODE)
			&& target
				.flags
				.contains(DockNodeFlags::NO_DOCKING_OVER_CENTRAL_NODE);
		if target.node_id == source_node {
			if over_bar {
				let insert = insertion_index_for_x(&target.tab_slots, pointer[0]);
				self
					.context
					.dock
					.dock_window_at(window_name, source_node, Some(insert));
			}
			return;
		}

		if over_bar {
			if !no_over_central {
				let insert = insertion_index_for_x(&target.tab_slots, pointer[0]);
				self
					.context
					.dock
					.dock_window_at(window_name, target.node_id, Some(insert));
			}
			return;
		}

		let zone = classify_dock_zone(target.rect, pointer);
		let allow_split = !target.flags.contains(DockNodeFlags::NO_DOCKING_SPLIT);
		if zone == DockZone::Center || !allow_split {
			if !no_over_central {
				self.context.dock.dock_window(window_name, target.node_id);
			}
			return;
		}

		let dir = match zone {
			DockZone::Left => Dir::Left,
			DockZone::Right => Dir::Right,
			DockZone::Top => Dir::Up,
			DockZone::Bottom => Dir::Down,
			DockZone::Center => return,
		};
		if let Some((new_leaf, _)) = self.context.dock.split_node(target.node_id, dir, 0.5) {
			self.context.dock.dock_window(window_name, new_leaf);
		}
	}

	/// Render `window_name` inside its docked leaf node if it is currently
	/// selected. Returns `true` when visible and submitted.
	#[allow(dead_code)]
	pub fn with_docked_window(
		&mut self,
		window_name: &str,
		font: &Font,
		submit: impl FnOnce(&mut Self, Rect),
	) -> bool {
		let Some(node_id) = self.context.dock.window_node_id(window_name) else {
			return false;
		};
		let Some((selected, content_rect, passthru)) = self.context.dock.nodes.get(&node_id).map(|n| {
			(
				n.selected_window() == Some(window_name),
				n.content_rect,
				n.flags.contains(DockNodeFlags::PASSTHRU_CENTRAL_NODE),
			)
		}) else {
			return false;
		};
		if !selected || content_rect.width() <= 0.0 || content_rect.height() <= 0.0 {
			return false;
		}
		if !passthru {
			let bg = self.context.style.colors.window_bg;
			self.filled_rect(content_rect, font.white, bg);
		}
		let saved_clip = self.clip;
		let saved_bounds = self.region_bounds;
		let saved_layout = self.layout.clone();

		self.clip = saved_clip
			.intersection(content_rect)
			.unwrap_or(super::EMPTY_CLIP);
		self.region_bounds = content_rect;
		let mut layout = super::Layout::new(content_rect.min, (content_rect.width() * 0.65).trunc());
		layout.font_size = saved_layout.font_size;
		layout.spacing = self.context.style.item_spacing;
		self.layout = layout;
		self.with_id(window_name, |frame| submit(frame, content_rect));

		self.clip = saved_clip;
		self.region_bounds = saved_bounds;
		self.layout = saved_layout;
		true
	}

	/// Query the computed bounds of a dock node.
	#[allow(dead_code)]
	pub fn dock_node_rect(&self, node_id: u32) -> Option<Rect> {
		self.context.dock.node(node_id).map(|n| n.rect)
	}

	/// Query the computed content rectangle of a docked window.
	#[allow(dead_code)]
	pub fn dock_window_rect(&self, window_name: &str) -> Option<Rect> {
		let node_id = self.context.dock.window_node_id(window_name)?;
		self.context.dock.node(node_id).map(|n| n.content_rect)
	}

	/// Interactive pane splitter between two child regions.
	/// Donor: `imgui_widgets.cpp::SplitterBehavior`.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn splitter(
		&mut self,
		label: &str,
		rect: Rect,
		axis: SplitAxis,
		ratio: &mut f32,
		handle_size: f32,
		min_first: f32,
		min_second: f32,
		hover_extend: f32,
		font: &Font,
	) -> SplitterResponse {
		let handle_px = handle_size.max(1.0).round();
		let total = match axis {
			SplitAxis::Horizontal => rect.width(),
			SplitAxis::Vertical => rect.height(),
		};
		let available = total - handle_px;
		if available <= 0.0 {
			let empty = Rect::new(rect.min, rect.min);
			return SplitterResponse {
				first: empty,
				handle: empty,
				second: empty,
				changed: false,
				hovered: false,
				held: false,
			};
		}

		let (lo, hi) = if min_first + min_second <= available {
			(min_first / available, 1.0 - min_second / available)
		} else {
			let half = 0.5;
			(half, half)
		};
		let clamp_ratio = |r: f32| r.clamp(lo, hi);

		let initial_clamped = clamp_ratio(*ratio);
		let mut changed = (initial_clamped - *ratio).abs() > 1e-6;
		*ratio = initial_clamped;

		let (_, handle_rect, _) = split_rects(rect, axis, handle_px, *ratio);
		let interact = match axis {
			SplitAxis::Horizontal => Rect::new(
				[
					(handle_rect.min[0] - hover_extend).max(rect.min[0]),
					handle_rect.min[1],
				],
				[
					(handle_rect.max[0] + hover_extend).min(rect.max[0]),
					handle_rect.max[1],
				],
			),
			SplitAxis::Vertical => Rect::new(
				[
					handle_rect.min[0],
					(handle_rect.min[1] - hover_extend).max(rect.min[1]),
				],
				[
					handle_rect.max[0],
					(handle_rect.max[1] + hover_extend).min(rect.max[1]),
				],
			),
		};

		let id = self.id(label);
		let offset_key = id ^ 0x51A7_0001;
		let was_held = self.context.active == Some(id);
		let content = self.nav_item(id, interact, false);
		let behavior = self.button_behavior(id, interact, content, button_flags::NO_NAV_FOCUS);

		if behavior.hovered || behavior.held {
			self.set_mouse_cursor(match axis {
				SplitAxis::Horizontal => MouseCursor::ResizeEW,
				SplitAxis::Vertical => MouseCursor::ResizeNS,
			});
		}

		let ax = match axis {
			SplitAxis::Horizontal => 0,
			SplitAxis::Vertical => 1,
		};
		if behavior.held {
			if !was_held {
				// Record grab offset relative to the handle's leading edge so dragging
				// from the expanded hover strip never jumps the divider.
				let offset = self.mouse_pos()[ax] - handle_rect.min[ax];
				self.context.set_storage_u32(offset_key, offset.to_bits());
			}
			let offset = f32::from_bits(
				self
					.context
					.storage_u32(offset_key, (handle_px * 0.5).to_bits()),
			);
			let target_lead = self.mouse_pos()[ax] - offset - rect.min[ax];
			let next_ratio = clamp_ratio(target_lead / available);
			if (next_ratio - *ratio).abs() > 1e-5 {
				*ratio = next_ratio;
				changed = true;
			}
		}

		let (first, handle, second) = split_rects(rect, axis, handle_px, *ratio);
		let style = self.context.style.clone();
		let col = if behavior.held {
			style.colors.separator_active
		} else if behavior.hovered {
			style.colors.separator_hovered
		} else {
			style.colors.separator
		};
		self.filled_rect(handle, font.white, col);

		// Subtle 1px grip highlight when active or hovered.
		if behavior.hovered || behavior.held {
			let grip = mul_alpha(style.colors.text, 0.25);
			let center = handle.center();
			let half_len = (14.0 * (handle_px / 4.0).max(1.0)).min(match axis {
				SplitAxis::Horizontal => handle.height() * 0.25,
				SplitAxis::Vertical => handle.width() * 0.25,
			});
			let grip_rect = match axis {
				SplitAxis::Horizontal => Rect::new(
					[center[0] - 0.5, center[1] - half_len],
					[center[0] + 0.5, center[1] + half_len],
				),
				SplitAxis::Vertical => Rect::new(
					[center[0] - half_len, center[1] - 0.5],
					[center[0] + half_len, center[1] + 0.5],
				),
			};
			self.rect_filled_rounded(grip_rect, grip, 1.0, RoundCorners::ALL, font.white);
		}

		self.record_item_status(id, handle, behavior.hovered, behavior.held && changed);
		SplitterResponse {
			first,
			handle,
			second,
			changed,
			hovered: behavior.hovered,
			held: behavior.held,
		}
	}
}
