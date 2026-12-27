//! Native Dear ImGui Outliner pane for `oa edit`.
//!
//! Combines a full-width `Filter…` single-line editor and a borderless Dark
//! Modern DAG tree view: clipped scrolling with Dark Modern scrollbars,
//! Maya-style guide lines (`+/-` boxes for parents, filled dots for leaves),
//! ink-bounds-centered Lucide icons (`Camera`, `Light`, `Mesh`, `Group`,
//! `Node`), and
//! Maya / Blender / Qt `QTreeView` interaction conventions:
//! - Plain LMB click selects a node and sets the range anchor; LMB drag sweeps
//!   a selection range (`Ctrl` adds the swept range instead of replacing).
//! - `Shift + Click` selects a contiguous visible range from the anchor.
//! - `Ctrl + Click` toggles individual nodes; `Ctrl + Shift + Click` adds a range.
//! - `Ctrl + A` selects all visible nodes; clicking empty space clears selection.
//! - `Shift + Click` on a disclosure box acts recursively on the subtree.
//! - Double-click, `F2`, `Enter`, or context menu `Rename` opens inline undoable rename.
//! - `Up`/`Down`/`Home`/`End` (+ `Shift` range), `Left`/`Right` (+ `Shift` recursive),
//!   and `F` (reveal selected while hovered over Outliner).
//! - MMB drag reorders, reparents, or unparents to root (empty-space drop).
//! - Right-click context menu for Rename, Select Hierarchy, Expand/Collapse All,
//!   Show/Hide, Unparent to Root, and Isolate Selection.

use oa::{
	Error, InputEvent, InputEventKind, Key as InputKey, Result,
	ui::imgui::{
		Context, Display, Frame, ListClipper, MouseButton, MouseCursor, Rect, RoundCorners,
		ScrollbarStyle, SelectableFlags, Style, TableColumnFlags, TableFlags, Texel, TextFieldStyle,
		hex_rgba, mul_alpha, mul_rgb,
	},
	ui::{PixelRect, Ui, UiCursor, UiIcon},
};

use crate::editor::controller::{
	EditorState, ModelSelection, SelectionOp, VIEWPORT_ROWS, ViewportEntry, node_icon, node_label,
	outliner_rows,
};
use oa::ui::imgui::{BakedFont, WidgetTextInput, mouse_button};

struct InlineRename {
	index: usize,
	buffer: String,
	force_activate: bool,
}

/// USD stage subtree furniture color — a blue-green guide tone that
/// separates staged USD content from plain hierarchy, the way Maya tints
/// the guides under a proxyShape.
const STAGE_GUIDE: u32 = hex_rgba(0x45B8_A6FF);

/// Fill the cell-padding slivers above and below a row's painted band so the
/// highlight of consecutive rows abuts into one continuous block. Every row
/// state (selected / hovered / held / ancestor tint) covers the same band.
fn fill_row_slivers(frame: &mut Frame, bounds: Rect, pad_y: f32, color: u32, white: Texel) {
	frame.filled_rect(
		Rect::new(
			[bounds.min()[0], bounds.min()[1] - pad_y],
			[bounds.max()[0], bounds.min()[1]],
		),
		white,
		color,
	);
	frame.filled_rect(
		Rect::new(
			[bounds.min()[0], bounds.max()[1]],
			[bounds.max()[0], bounds.max()[1] + pad_y],
		),
		white,
		color,
	);
}

/// Manual middle-mouse reparent drag — Maya reserves LMB for selection and
/// uses MMB to move nodes, so this tracks the press, resolves the dragged
/// row once the frame geometry is known, and remembers the latest drop
/// target (row + zone, or empty space for unparent-to-root).
struct MmbDrag {
	press: [f32; 2],
	source: Option<usize>,
	active: bool,
	hover: Option<(usize, i8)>,
	hover_empty: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutlinerCtxAction {
	None,
	Rename,
	SelectHierarchy,
	ExpandAll,
	CollapseAll,
	ToggleVisible,
	Unparent,
	MoveToCurrentNamespace,
	Isolate,
}

pub(in crate::editor) struct ImguiOutliner {
	context: Context,
	font: Option<BakedFont>,
	icons: Option<BakedFont>,
	pub(in crate::editor) query: String,
	pub(in crate::editor) rect: PixelRect,
	owns_press: bool,
	focused: bool,
	hovered_pane: bool,
	last_ctrl: bool,
	last_shift: bool,
	anchor: Option<usize>,
	last_emitted: Vec<usize>,
	renaming: Option<InlineRename>,
	scroll_to_node: Option<(usize, bool)>,
	text_input: WidgetTextInput,
	mmb_drag: Option<MmbDrag>,
	mmb_drop: bool,
	sweep: Option<usize>,
	lmb_dragged: bool,
}

impl ImguiOutliner {
	pub(in crate::editor) fn new() -> Self {
		Self {
			context: Context::new("Outliner"),
			font: None,
			icons: None,
			query: String::new(),
			rect: PixelRect::default(),
			owns_press: false,
			focused: false,
			hovered_pane: false,
			last_ctrl: false,
			last_shift: false,
			anchor: None,
			last_emitted: Vec::new(),
			renaming: None,
			scroll_to_node: None,
			text_input: WidgetTextInput::default(),
			mmb_drag: None,
			mmb_drop: false,
			sweep: None,
			lmb_dragged: false,
		}
	}

	pub(in crate::editor) fn owns_press(&self) -> bool {
		self.owns_press || self.context.has_open_popup()
	}

	pub(in crate::editor) fn has_open_popup(&self) -> bool {
		self.context.has_open_popup()
	}

	pub(in crate::editor) fn captures_keyboard(&self) -> bool {
		self.has_open_popup() || self.renaming.is_some() || self.text_input.editing(&self.context)
	}

	pub(in crate::editor) fn finish_edit(&mut self) {
		self.text_input.finish(&mut self.context);
		self.focused = false;
		self.owns_press = false;
	}

	pub(in crate::editor) fn blur(&mut self) {
		self.text_input.blur(&mut self.context);
		self.renaming = None;
		self.focused = false;
		self.hovered_pane = false;
		self.owns_press = false;
		self.mmb_drag = None;
		self.mmb_drop = false;
		self.sweep = None;
	}

	pub(in crate::editor) fn track_hover(&mut self, event: &InputEvent) {
		match event.kind {
			InputEventKind::MouseMove
			| InputEventKind::MouseDown
			| InputEventKind::MouseUp
			| InputEventKind::MouseScroll => {
				self.hovered_pane = self.rect.contains(event.mouse_x, event.mouse_y);
			}
			InputEventKind::MouseLeave | InputEventKind::WindowBlur => {
				self.hovered_pane = false;
			}
			_ => {}
		}
	}

	pub(in crate::editor) fn pointer(&mut self, event: &InputEvent, permit_start: bool) {
		let pos = [event.mouse_x, event.mouse_y];
		let in_pane = self.rect.contains(pos[0], pos[1]) || self.context.has_open_popup();
		match event.kind {
			InputEventKind::MouseMove if in_pane || self.owns_press => {
				self.context.pointer_position(pos);
				self.text_input.sync_modifiers(&mut self.context, event);
			}
			InputEventKind::MouseDown if permit_start && in_pane => {
				if let Some(btn) = mouse_button(event.button) {
					self.context.pointer_position(pos);
					self.focused = true;
					self.last_ctrl = event.ctrl();
					self.last_shift = event.shift();
					if btn == MouseButton::Left {
						self.sweep = None;
						self.lmb_dragged = false;
						self.text_input.press(&mut self.context, event);
					} else {
						self.text_input.sync_modifiers(&mut self.context, event);
						self.context.mouse_button(btn, true);
						if btn == MouseButton::Middle {
							self.mmb_drag = Some(MmbDrag {
								press: pos,
								source: None,
								active: false,
								hover: None,
								hover_empty: false,
							});
						}
					}
					self.owns_press = true;
				}
			}
			InputEventKind::MouseUp if self.owns_press || in_pane => {
				if let Some(btn) = mouse_button(event.button) {
					self.context.pointer_position(pos);
					self.text_input.sync_modifiers(&mut self.context, event);
					self.context.mouse_button(btn, false);
					if btn == MouseButton::Left {
						self.last_ctrl = event.ctrl();
						self.last_shift = event.shift();
						self.owns_press = false;
					} else {
						if btn == MouseButton::Middle {
							self.mmb_drop = true;
						}
						if !self.context.has_open_popup() {
							self.owns_press = false;
						}
					}
				}
			}
			InputEventKind::MouseScroll if in_pane => {
				self.context.pointer_position(pos);
				self.text_input.sync_modifiers(&mut self.context, event);
				let wheel = if event.shift() && event.scroll_x == 0.0 {
					[event.scroll_y, 0.0]
				} else {
					[event.scroll_x, event.scroll_y]
				};
				self.context.mouse_wheel(wheel);
			}
			_ => {}
		}
	}

	pub(in crate::editor) fn text_event(
		&mut self,
		event: &InputEvent,
		clipboard: impl FnOnce() -> Option<String>,
	) -> bool {
		self
			.text_input
			.handle(&mut self.context, event, true, clipboard)
	}

	/// Handle Maya / Blender / Qt Outliner keyboard navigation, range selection,
	/// recursive expand/collapse, inline rename (`F2` / `Enter`), `Ctrl+A`, and
	/// reveal-selected (`F` while hovered over the Outliner).
	pub(in crate::editor) fn handle_key(
		&mut self,
		event: &InputEvent,
		shared: &mut EditorState,
	) -> bool {
		if event.kind != InputEventKind::KeyDown || self.captures_keyboard() {
			return false;
		}
		if !self.focused && !self.hovered_pane {
			return false;
		}
		let emitted = &self.last_emitted;
		match event.key {
			InputKey::F if self.hovered_pane && !event.ctrl() && !event.alt() && !event.shift() => {
				if let Some(target) = shared.selected.node() {
					shared.expand_ancestors(target);
					self.scroll_to_node = Some((target, true));
					return true;
				}
				false
			}
			InputKey::A if event.ctrl() && !event.alt() && !event.shift() => {
				if !emitted.is_empty() {
					shared.selected.apply_nodes(emitted, SelectionOp::Replace);
					self.anchor = emitted.first().copied();
					shared.view.dirty = true;
				}
				true
			}
			InputKey::F2 if !event.ctrl() && !event.alt() && !event.shift() => {
				self.begin_rename_selected(shared)
			}
			InputKey::Return | InputKey::KpEnter
				if self.focused && !event.ctrl() && !event.alt() && !event.shift() =>
			{
				self.begin_rename_selected(shared)
			}
			InputKey::Up | InputKey::Down | InputKey::Home | InputKey::End
				if !event.ctrl() && !event.alt() =>
			{
				if emitted.is_empty() {
					return false;
				}
				let current_pos = shared
					.selected
					.node()
					.and_then(|idx| emitted.iter().position(|&e| e == idx));
				let next_pos = match event.key {
					InputKey::Home => 0,
					InputKey::End => emitted.len() - 1,
					InputKey::Up => current_pos.map_or(emitted.len() - 1, |p| p.saturating_sub(1)),
					InputKey::Down => current_pos.map_or(0, |p| (p + 1).min(emitted.len() - 1)),
					_ => return false,
				};
				let target = emitted[next_pos];
				if event.shift() {
					let anchor = self
						.anchor
						.filter(|a| emitted.contains(a))
						.or_else(|| shared.selected.node().filter(|n| emitted.contains(n)))
						.unwrap_or(target);
					self.anchor = Some(anchor);
					let range = select_range(emitted, anchor, target);
					shared.selected.apply_nodes(&range, SelectionOp::Replace);
				} else {
					shared.selected.apply_nodes(&[target], SelectionOp::Replace);
					self.anchor = Some(target);
				}
				self.scroll_to_node = Some((target, false));
				shared.view.dirty = true;
				true
			}
			InputKey::Right if !event.ctrl() && !event.alt() => {
				let Some(idx) = shared.selected.node() else {
					return false;
				};
				if idx >= shared.rows.len() {
					return false;
				}
				if shared.rows[idx].has_children {
					if !shared.rows[idx].expanded {
						if event.shift() {
							shared.set_subtree_expanded(idx, true);
						} else {
							shared.rows[idx].expanded = true;
						}
					} else if let Some(pos) = emitted.iter().position(|&e| e == idx)
						&& let Some(&child) = emitted.get(pos + 1)
						&& shared
							.rows
							.get(child)
							.is_some_and(|r| r.parent == Some(idx))
					{
						shared.selected.apply_nodes(&[child], SelectionOp::Replace);
						self.anchor = Some(child);
						self.scroll_to_node = Some((child, false));
						shared.view.dirty = true;
					}
				}
				true
			}
			InputKey::Left if !event.ctrl() && !event.alt() => {
				let Some(idx) = shared.selected.node() else {
					return false;
				};
				if idx >= shared.rows.len() {
					return false;
				}
				if shared.rows[idx].has_children && shared.rows[idx].expanded {
					if event.shift() {
						shared.set_subtree_expanded(idx, false);
					} else {
						shared.rows[idx].expanded = false;
					}
				} else if let Some(parent) = shared.rows[idx].parent {
					shared.selected.apply_nodes(&[parent], SelectionOp::Replace);
					self.anchor = Some(parent);
					self.scroll_to_node = Some((parent, false));
					shared.view.dirty = true;
				}
				true
			}
			_ => false,
		}
	}

	fn begin_rename_selected(&mut self, shared: &EditorState) -> bool {
		let Some(index) = shared
			.selected
			.node()
			.filter(|index| self.last_emitted.contains(index))
		else {
			return false;
		};
		let Some(node) = shared.view.asset.scene().nodes.get(index) else {
			return false;
		};
		self.renaming = Some(InlineRename {
			index,
			buffer: node_label(node, index),
			force_activate: true,
		});
		self.text_input.request_focus();
		true
	}

	pub(in crate::editor) fn take_clipboard_write(&mut self) -> Option<String> {
		self.context.take_clipboard_write()
	}

	pub(in crate::editor) fn draw(
		&mut self,
		shared: &mut EditorState,
		ui: &mut Ui<'_>,
		rect: PixelRect,
	) -> Result<()> {
		self.rect = rect;
		let [width, height] = ui
			.compose_extent()
			.ok_or_else(|| Error::failed_precondition("Ui is closed"))?;
		let scale = ui.content_scale().max(0.5);
		let pad = (4.0 * scale).round();
		let filter_h = (24.0 * scale).round();
		if rect.h as f32 <= filter_h + 2.0 * pad || rect.w as f32 <= 2.0 * pad {
			self.blur();
			return Ok(());
		}

		let display = Display {
			origin: [0.0; 2],
			size: [width as f32, height as f32],
			framebuffer_scale: [1.0; 2],
		};
		let font_size = (13.0 * scale).round().max(9.0);
		let icon_size = (13.0 * scale).round().max(9.0);
		let font_owner = ui.imgui_font(&mut self.font, font_size)?;
		let icon_owner = ui.imgui_icons(&mut self.icons, icon_size)?;
		let font = font_owner.font();
		let icons = icon_owner.font();
		let style = Style::dark_modern().scaled(scale);
		self.context.set_font_size(font_size);
		self.context.set_style(style.clone());
		self.context.set_scrollbar_style(Some(ScrollbarStyle {
			white: font.white_texel(),
			bg: hex_rgba(0x1818_18FF),
			grab: hex_rgba(0x5252_52FF),
			grab_hovered: hex_rgba(0x6E6E_6EFF),
			grab_active: hex_rgba(0x8A8A_8AFF),
			size: (11.0 * scale).round().max(8.0),
			padding: (2.0 * scale).round().max(1.0),
			grab_min: (20.0 * scale).round().max(12.0),
			scroll_by_page: false,
			gap: pad,
			show_arrows: true,
			vertical_top_inset: 0.0,
		}));

		let clip = Rect::new(
			[rect.x as f32, rect.y as f32],
			[rect.x as f32 + rect.w as f32, rect.y as f32 + rect.h as f32],
		);
		let mut frame = self.context.frame(display, clip);
		frame.filled_rect(clip, font.white_texel(), style.colors.window_bg);

		// 1. Full-width Filter… input with uniform 4px outer padding.
		let pad_y = ((filter_h - font_size) * 0.5).max(1.0);
		let filter_w = (rect.w as f32 - 2.0 * pad).max(16.0);
		let filter_pos = [clip.min()[0] + pad, clip.min()[1] + pad];
		frame.set_layout(filter_pos, [4.0 * scale, 2.0 * scale]);
		frame.input_text(
			"##outliner_filter",
			"Filter…",
			&mut self.query,
			filter_w,
			font,
			&TextFieldStyle {
				size: font_size,
				padding: [6.0 * scale, pad_y],
				background: hex_rgba(0x1818_18FF),
				text: style.colors.text,
				hint: style.colors.text_disabled,
				selection: style.colors.text_selected_bg,
				auto_select_all: false,
			},
		);
		let filter_active = frame.is_item_active();
		frame.rect_stroke(
			Rect::new(
				filter_pos,
				[filter_pos[0] + filter_w, filter_pos[1] + filter_h],
			),
			if filter_active {
				style.colors.nav_highlight
			} else {
				style.colors.border
			},
			style.frame_rounding,
			RoundCorners::ALL,
			1.0,
			font.white_texel(),
		);

		let filter_query = self.query.trim().to_lowercase();
		let filtering = !filter_query.is_empty();
		let viewport_rows: Vec<_> = VIEWPORT_ROWS
			.iter()
			.filter(|(_, label, kind, _)| {
				!filtering
					|| label.to_lowercase().contains(&filter_query)
					|| kind.to_lowercase().contains(&filter_query)
			})
			.collect();
		let emitted: Vec<usize> = if filtering {
			shared
				.view
				.asset
				.scene()
				.nodes
				.iter()
				.enumerate()
				.filter_map(|(index, node)| {
					let (_, kind) = if shared
						.view
						.asset
						.animation()
						.joint_for_node(node.id)
						.is_some()
					{
						(UiIcon::Node, "joint")
					} else if shared
						.view
						.asset
						.scene()
						.lights
						.iter()
						.any(|l| l.node() == node.id)
					{
						(UiIcon::Light, "light")
					} else if shared
						.view
						.asset
						.scene()
						.cameras
						.iter()
						.any(|c| c.node == node.id)
					{
						(UiIcon::Camera, "camera")
					} else {
						node_icon(
							node,
							shared.rows[index].has_children,
							shared.view.asset.scene().stage_root == Some(node.id),
						)
					};
					(node_label(node, index)
						.to_lowercase()
						.contains(&filter_query)
						|| kind.to_lowercase().contains(&filter_query))
					.then_some(index)
				})
				.collect()
		} else {
			outliner_rows(&shared.rows)
		};

		// 2. Clipped scrollable single-column Dark Modern table with ListClipper
		// and generic Drag-and-Drop; no header row or auxiliary columns.
		let list_top = filter_pos[1] + filter_h + pad;
		let list_h = (clip.max()[1] - pad - list_top).max(1.0);
		let row_h = (21.0 * scale).round().max(font_size + 4.0);
		let row_stride = row_h + style.cell_padding()[1] * 2.0;
		let arrow_w = (12.0 * scale).round();
		// One indicator column per tree level — Qt/Maya tree guides need the
		// column wide enough for the +/- box plus a visible horizontal stub.
		let indent_step = arrow_w;
		let name_w = emitted
			.iter()
			.map(|&index| {
				let node = &shared.view.asset.scene().nodes[index];
				let depth = if filtering {
					0
				} else {
					shared.rows[index].depth.max(0)
				};
				font.line_width(&node_label(node, index), font_size)
					+ depth as f32 * indent_step
					+ arrow_w
					+ row_h
			})
			.chain(
				viewport_rows
					.iter()
					.map(|(_, label, _, _)| font.line_width(label, font_size) + arrow_w + row_h),
			)
			.fold(font.line_width("Name", font_size), f32::max)
			+ (2.0 * scale).round()
			+ 2.0 * style.cell_padding()[0];

		let mut pending_scroll = self.scroll_to_node.take();
		let mut renaming = self.renaming.take();
		let mut next_rename = None;
		let mut commit_rename: Option<(usize, String)> = None;
		let mut begin_rename_idx: Option<usize> = None;

		frame.set_cursor([clip.min()[0] + pad, list_top]);
		frame.with_child("##outliner_list", [filter_w, list_h], |frame| {
			let visible_w = frame.content_region_avail()[0].max(1.0);
			let table_w = visible_w.max(name_w.ceil());
			let flags = TableFlags::SIZING_STRETCH_PROP;

			let mut any_row_clicked = false;
			let mut toggle_expand: Option<(usize, bool)> = None;
			let mut pending_move: Option<(usize, usize, i8)> = None;
			let mut pending_unparent: Option<usize> = None;
			let mut ctx_action: Option<(usize, OutlinerCtxAction)> = None;
			let mouse_pos = frame.mouse_pos();

			// MMB drop targets are recomputed per frame while the drag runs.
			if let Some(drag) = self.mmb_drag.as_mut() {
				drag.hover = None;
				drag.hover_empty = false;
			}

			// Maya-style ancestor-chain highlight: tint every ancestor row of the
			// current selection so a deep selection stays traceable to the root.
			let mut ancestors = std::collections::HashSet::new();
			for &sel in shared.selected.nodes() {
				let mut cur = shared.rows.get(sel).and_then(|row| row.parent);
				while let Some(parent) = cur {
					if !ancestors.insert(parent) {
						break;
					}
					cur = shared.rows.get(parent).and_then(|row| row.parent);
				}
			}

			// Tree guide lines need each node's last-child status. Children emit
			// in index order, so the last child is the largest index per parent.
			let mut last_child = vec![true; shared.rows.len()];
			{
				let mut last_of: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
				for (i, row) in shared.rows.iter().enumerate() {
					if let Some(parent) = row.parent {
						last_of.insert(parent, i);
					}
				}
				for (i, row) in shared.rows.iter().enumerate() {
					if let Some(parent) = row.parent {
						last_child[i] = last_of[&parent] == i;
					}
				}
			}

			// Staged USD content below the stage container — the container
			// itself keeps the regular square +/- furniture, its descendants
			// draw guides, diamonds, and leaf dots in `STAGE_GUIDE`.
			let stage_root = shared.view.asset.scene().stage_root;
			let mut in_stage = vec![false; shared.rows.len()];
			if stage_root.is_some() {
				for (i, staged) in in_stage.iter_mut().enumerate() {
					let mut cur = shared.rows[i].parent;
					while let Some(node_index) = cur {
						if stage_root == Some(shared.view.asset.scene().nodes[node_index].id) {
							*staged = true;
							break;
						}
						cur = shared.rows[node_index].parent;
					}
				}
			}

			frame.with_table("##outliner_tbl", 1, flags, [table_w, 0.0], font, |frame| {
				frame.table_setup_column_ex(0, "", TableColumnFlags::WIDTH_STRETCH, 1.0, 0);

				// Apply queued scroll-to-node (e.g. `F` reveal or Up/Down navigation).
				if let Some((target_idx, center)) = pending_scroll.take()
					&& let Some(pos) = emitted.iter().position(|&i| i == target_idx)
				{
					let row_top = (viewport_rows.len() + pos) as f32 * row_stride;
					let row_bot = row_top + row_stride;
					let cur = frame.scroll_y();
					let vis_h = list_h.max(row_stride);
					if center {
						frame.set_scroll_y((row_top - (vis_h - row_stride) * 0.5).max(0.0));
					} else if row_top < cur {
						frame.set_scroll_y(row_top);
					} else if row_bot > cur + vis_h {
						frame.set_scroll_y((row_bot - vis_h).max(0.0));
					}
				}

				// Viewport rows (persp, ibl)
				let vp_len = viewport_rows.len();
				for (vp_ord, (selection, label, _kind, icon)) in viewport_rows.iter().enumerate() {
					frame.table_next_row(row_h, font);
					frame.table_next_column();
					let cell_start = frame.cursor();
					let cell_w = frame.content_region_avail()[0].max(1.0);
					let full_row_bounds = Rect::new(
						[cell_start[0] - style.cell_padding()[0], cell_start[1]],
						[cell_start[0] + table_w, cell_start[1] + row_h],
					);
					let selected = shared.selected.includes(*selection);
					let vp_clicked = frame.selectable(
						&format!("##vp_{label}"),
						selected,
						SelectableFlags::SPAN_ALL_COLUMNS.or(SelectableFlags::ALLOW_OVERLAP),
						[cell_w, row_h],
						font,
						font_size,
					);
					// Unified highlight band: hover/held/selected fill the
					// padding slivers too, so every state covers the same
					// stride and consecutive rows read as one block.
					{
						let band = if frame.is_item_active() {
							style.colors.header_active
						} else if frame.is_item_hovered() {
							style.colors.header_hovered
						} else if selected {
							style.colors.text_selected_bg
						} else {
							0
						};
						if band != 0 {
							fill_row_slivers(
								frame,
								full_row_bounds,
								style.cell_padding()[1],
								band,
								font.white_texel(),
							);
						}
					}
					if vp_clicked {
						any_row_clicked = true;
						if !self.lmb_dragged {
							let had_nodes = !shared.selected.nodes().is_empty();
							let op = if self.last_ctrl {
								SelectionOp::Toggle
							} else {
								SelectionOp::Replace
							};
							shared.selected.apply(&[*selection], &[], op);
							self.anchor = None;
							if had_nodes || self.last_ctrl {
								shared.view.dirty = true;
							}
						}
					}
					// Viewport rows join the unified sweep ordinal space
					// (0..vp_len ahead of the scene rows): a sweep ending here
					// selects this entry, a sweep crossing into scene rows
					// selects the covered nodes.
					{
						if frame.is_mouse_dragging(MouseButton::Left, -1.0)
							&& self.sweep.is_none()
							&& frame.is_item_active()
						{
							self.sweep = Some(vp_ord);
							self.anchor = None;
						}
						// The sweep survives into the release frame (LMB up)
						// so the final hovered row still applies before the
						// state is cleared below the table.
						let sweeping = frame.is_mouse_dragging(MouseButton::Left, -1.0)
							|| (self.sweep.is_some() && !frame.is_mouse_down(MouseButton::Left));
						if sweeping
							&& let Some(anchor) = self.sweep
							&& (anchor != vp_ord || self.lmb_dragged)
							&& full_row_bounds.contains(mouse_pos)
						{
							let lo = anchor.min(vp_ord);
							let hi = anchor.max(vp_ord);
							// Covered viewport rows — ordinals lo..=hi clamped to
							// the viewport band. The hovered entry stays last so
							// it remains the primary selection.
							let mut vp_entries: Vec<ViewportEntry> = (lo..=hi.min(vp_len - 1))
								.map(|o| viewport_rows[o].0)
								.collect();
							if vp_ord == lo {
								vp_entries.reverse();
							}
							let op = if self.last_ctrl {
								SelectionOp::Add
							} else {
								SelectionOp::Replace
							};
							if hi >= vp_len && !emitted.is_empty() {
								let a = lo.max(vp_len) - vp_len;
								let anchor_node = if anchor >= vp_len {
									emitted[(anchor - vp_len).min(emitted.len() - 1)]
								} else {
									emitted[a]
								};
								let range_nodes = select_range(&emitted, anchor_node, emitted[a]);
								shared.selected.apply(&vp_entries, &range_nodes, op);
							} else {
								shared.selected.apply(&vp_entries, &[], op);
							}
							self.anchor = None;
							shared.view.dirty = true;
							self.lmb_dragged = true;
						}
					}
					// Non-hierarchy entries skip the guide columns but keep the
					// same icon axis — one indicator column of left padding, so
					// their icons sit on the shared x used by every scene row.
					let icon_rect = Rect::new(
						[cell_start[0] + arrow_w, cell_start[1]],
						[cell_start[0] + arrow_w + row_h, cell_start[1] + row_h],
					);
					if let Some(ch) = char::from_u32(icon.imgui_codepoint()) {
						frame.icon_centered(ch, icons, icon_size, icon_rect, style.colors.text);
					}
					let text_rect = Rect::new(
						[icon_rect.max()[0] + (2.0 * scale).round(), cell_start[1]],
						[cell_start[0] + cell_w, cell_start[1] + row_h],
					);
					frame.label_ellipsis(
						label,
						font,
						font_size,
						text_rect,
						[0.0, 0.5],
						style.colors.text,
					);
				}

				// Scene DAG rows (virtualized via ListClipper).
				let mut clipper = ListClipper::new(emitted.len(), row_h);
				while let Some(range) = clipper.step(frame) {
					for (emit_i, &index) in emitted[range.clone()].iter().enumerate() {
						let row_ord = vp_len + range.start + emit_i;
						let node = &shared.view.asset.scene().nodes[index];
						let id = node.id;
						let label = node_label(node, index);
						let visible = node.visible;
						let row = &shared.rows[index];
						let has_children = row.has_children && !filtering;
						let has_any_children = row.has_children;
						let has_parent = row.parent.is_some();
						let expanded = row.expanded;
						let depth_us = if filtering {
							0usize
						} else {
							row.depth.max(0) as usize
						};
						let depth = depth_us as f32;
						let (icon, _) = if shared
							.view
							.asset
							.animation()
							.joint_for_node(node.id)
							.is_some()
						{
							(UiIcon::Node, "joint")
						} else if shared
							.view
							.asset
							.scene()
							.lights
							.iter()
							.any(|l| l.node() == node.id)
						{
							(UiIcon::Light, "light")
						} else if shared
							.view
							.asset
							.scene()
							.cameras
							.iter()
							.any(|c| c.node == node.id)
						{
							(UiIcon::Camera, "camera")
						} else {
							node_icon(
								node,
								row.has_children,
								shared.view.asset.scene().stage_root == Some(node.id),
							)
						};

						frame.table_next_row(row_h, font);
						frame.table_next_column();
						let cell_start = frame.cursor();
						let cell_w = frame.content_region_avail()[0].max(1.0);
						let row_bounds = Rect::new(cell_start, [cell_start[0] + cell_w, cell_start[1] + row_h]);
						// The painted row band starts at the column edge — one cell
						// padding left of the cursor — so selection/drop chrome
						// covers the same span the hover highlight does.
						let full_row_bounds = Rect::new(
							[cell_start[0] - style.cell_padding()[0], cell_start[1]],
							[cell_start[0] + table_w, cell_start[1] + row_h],
						);
						let max_indent = (cell_w - arrow_w - row_h).max(0.0);
						let x_indent = (depth * indent_step).min(max_indent);
						let levels = (x_indent / indent_step) as usize;
						let arrow_rect = Rect::new(
							[cell_start[0] + x_indent, cell_start[1]],
							[cell_start[0] + x_indent + arrow_w, cell_start[1] + row_h],
						);
						// Every row's icon follows its indicator column — a `+/-` box
						// for parents, a Maya-style filled dot for leaves — so icons
						// share one vertical axis across the whole tree.
						let icon_x = arrow_rect.max()[0];
						let icon_rect = Rect::new(
							[icon_x, cell_start[1]],
							[icon_x + row_h, cell_start[1] + row_h],
						);
						let text_rect = Rect::new(
							[icon_rect.max()[0] + (2.0 * scale).round(), cell_start[1]],
							[cell_start[0] + cell_w, cell_start[1] + row_h],
						);
						let selected = shared.selected.contains_node(index);
						let is_renaming_this = renaming.as_ref().is_some_and(|r| r.index == index);

						// Ancestor of a selection: faint selection tint across
						// the whole stride, including the padding slivers.
						if !selected && ancestors.contains(&index) {
							let pad_y = style.cell_padding()[1];
							frame.filled_rect(
								Rect::new(
									[full_row_bounds.min()[0], full_row_bounds.min()[1] - pad_y],
									[full_row_bounds.max()[0], full_row_bounds.max()[1] + pad_y],
								),
								font.white_texel(),
								mul_alpha(style.colors.text_selected_bg, 0.35),
							);
						}

						if !is_renaming_this {
							let row_clicked = frame.selectable(
								&format!("##node_{}", id.0),
								selected,
								SelectableFlags::SPAN_ALL_COLUMNS.or(SelectableFlags::ALLOW_OVERLAP),
								[cell_w, row_h],
								font,
								font_size,
							);
							let row_hovered = frame.is_item_hovered();
							// Unified highlight band: hover/held/selected fill
							// the padding slivers too, so every state covers
							// the same stride and rows merge into one block.
							{
								let band = if frame.is_item_active() {
									style.colors.header_active
								} else if row_hovered {
									style.colors.header_hovered
								} else if selected {
									style.colors.text_selected_bg
								} else {
									0
								};
								if band != 0 {
									fill_row_slivers(
										frame,
										full_row_bounds,
										style.cell_padding()[1],
										band,
										font.white_texel(),
									);
								}
							}
							if row_clicked {
								any_row_clicked = true;
								if self.lmb_dragged {
									// The drag already swept a range — the release click keeps it.
								} else if self.last_shift {
									let anchor = self
										.anchor
										.filter(|a| emitted.contains(a))
										.or_else(|| shared.selected.node().filter(|n| emitted.contains(n)))
										.unwrap_or(index);
									self.anchor = Some(anchor);
									let range_nodes = select_range(&emitted, anchor, index);
									let op = if self.last_ctrl {
										SelectionOp::Add
									} else {
										SelectionOp::Replace
									};
									shared.selected.apply_nodes(&range_nodes, op);
								} else if self.last_ctrl {
									shared.selected.apply_nodes(&[index], SelectionOp::Toggle);
									self.anchor = Some(index);
								} else {
									shared.selected.apply_nodes(&[index], SelectionOp::Replace);
									self.anchor = Some(index);
								}
								shared.view.dirty = true;
							}
							// Double-clicking a node's name opens inline undoable rename.
							if row_hovered
								&& !self.last_ctrl
								&& !self.last_shift
								&& frame.is_mouse_double_clicked(MouseButton::Left)
								&& !arrow_rect.contains(mouse_pos)
							{
								begin_rename_idx = Some(index);
							}
							// Right-clicking selects unselected row before opening context menu.
							if full_row_bounds.contains(mouse_pos)
								&& frame.is_mouse_clicked(MouseButton::Right)
								&& !selected
							{
								shared.selected.apply_nodes(&[index], SelectionOp::Replace);
								self.anchor = Some(index);
								shared.view.dirty = true;
							}
							// LMB press-and-drag sweeps a selection range anchored on
							// the row that owns the press; the release click is then
							// suppressed so the swept range survives.
							{
								if frame.is_mouse_dragging(MouseButton::Left, -1.0)
									&& self.sweep.is_none()
									&& frame.is_item_active()
								{
									self.sweep = Some(row_ord);
									self.anchor = Some(index);
								}
								let sweeping = frame.is_mouse_dragging(MouseButton::Left, -1.0)
									|| (self.sweep.is_some() && !frame.is_mouse_down(MouseButton::Left));
								if sweeping
									&& let Some(anchor) = self.sweep
									&& (anchor != row_ord || self.lmb_dragged)
									&& full_row_bounds.contains(mouse_pos)
								{
									let lo = anchor.min(row_ord);
									// A sweep anchored on a viewport row covers the
									// whole viewport band from that row down — those
									// entries co-select with the covered nodes.
									let vp_entries: Vec<ViewportEntry> = if lo < vp_len {
										(lo..vp_len).map(|o| viewport_rows[o].0).collect()
									} else {
										Vec::new()
									};
									let a = lo.max(vp_len) - vp_len;
									let anchor_node = if anchor >= vp_len {
										emitted[(anchor - vp_len).min(emitted.len() - 1)]
									} else {
										emitted[a]
									};
									let op = if self.last_ctrl {
										SelectionOp::Add
									} else {
										SelectionOp::Replace
									};
									let range_nodes = select_range(&emitted, anchor_node, index);
									shared.selected.apply(&vp_entries, &range_nodes, op);
									shared.view.dirty = true;
									self.lmb_dragged = true;
								}
							}
							// MMB drag reorders / reparents (Maya convention): resolve the
							// pressed row, then track the hovered drop zone with the accent
							// bar / fill preview.
							if let Some(drag) = self.mmb_drag.as_mut() {
								if drag.source.is_none() && full_row_bounds.contains(drag.press) {
									drag.source = Some(index);
								}
								if frame.is_mouse_dragging(MouseButton::Middle, -1.0) && drag.source.is_some() {
									drag.active = true;
								}
								if drag.active && drag.source != Some(index) && full_row_bounds.contains(mouse_pos)
								{
									let quarter = (row_h * 0.25).max(2.0);
									let zone: i8 = if mouse_pos[1] < row_bounds.min()[1] + quarter {
										0
									} else if mouse_pos[1] > row_bounds.max()[1] - quarter {
										1
									} else {
										2
									};
									drag.hover = Some((index, zone));
									let accent = style.colors.nav_highlight;
									if zone == 2 {
										let pad_y = style.cell_padding()[1];
										frame.rect_filled_rounded(
											Rect::new(
												[full_row_bounds.min()[0], full_row_bounds.min()[1] - pad_y],
												[full_row_bounds.max()[0], full_row_bounds.max()[1] + pad_y],
											),
											mul_alpha(accent, 0.25),
											style.frame_rounding,
											RoundCorners::ALL,
											font.white_texel(),
										);
									} else {
										let bar_y = if zone == 0 {
											full_row_bounds.min()[1]
										} else {
											full_row_bounds.max()[1] - 2.0
										};
										frame.filled_rect(
											Rect::new(
												[full_row_bounds.min()[0], bar_y],
												[full_row_bounds.max()[0], bar_y + 2.0],
											),
											font.white_texel(),
											accent,
										);
									}
								}
							}
						} else {
							// Keep table row height consistent while inline rename is active.
							frame.item_rect([cell_w, row_h]);
						}

						// Qt/Maya-style branch guides: a vertical rail hangs
						// from each ancestor level's indicator column while
						// that ancestor still has following siblings, and the
						// node's own level elbows into its disclosure box — or a
						// small filled circle like Maya when the node is a leaf.
						let box_w = (9.0 * scale).round();
						// Guides, dots, and +/- boxes share the row's text color so
						// the tree furniture reads as bright as the labels — rows
						// inside the stage subtree switch to `STAGE_GUIDE`.
						let staged = in_stage[index];
						let guide = if staged {
							STAGE_GUIDE
						} else {
							style.colors.text
						};
						let white = font.white_texel();
						let pad_y = style.cell_padding()[1];
						let (top, bot) = (cell_start[1] - pad_y, cell_start[1] + row_h + pad_y);
						if levels >= 1 {
							let mid = cell_start[1] + row_h * 0.5;
							let rail_x = |l: usize| cell_start[0] + l as f32 * indent_step + indent_step * 0.5;
							// The ancestor at depth l contributes a rail at
							// column l-1 while it has a following sibling.
							let mut cur = row.parent;
							let mut a = depth_us; // cur sits at depth a-1
							while let Some(parent) = cur {
								a = a.saturating_sub(1);
								if a >= 1 && a < levels && !last_child[parent] {
									let x = rail_x(a - 1);
									// A rail hanging inside the stage subtree —
									// from a staged ancestor or the stage
									// container itself — stays teal.
									let col = if in_stage[parent]
										|| stage_root == Some(shared.view.asset.scene().nodes[parent].id)
									{
										STAGE_GUIDE
									} else {
										style.colors.text
									};
									frame.line([x, top], [x, bot], col, 1.0, white);
								}
								cur = shared.rows[parent].parent;
							}
							// Own-level elbow: top-to-mid plus the stub into
							// the indicator/icon cell, extending down while
							// siblings of this node follow.
							let ex = rail_x(levels - 1);
							frame.line([ex, top], [ex, mid], guide, 1.0, white);
							if !last_child[index] {
								frame.line([ex, mid], [ex, bot], guide, 1.0, white);
							}
							let stub_end = cell_start[0]
								+ x_indent
								+ if has_children {
									(arrow_w - box_w) * 0.5
								} else {
									arrow_w * 0.5
								};
							frame.line([ex, mid], [stub_end.max(ex), mid], guide, 1.0, white);
							if !has_children {
								// A filled disc carries far more ink than the 1px
								// rails — darken it so it reads at the same weight.
								let dot_r = (2.0 * scale).round().max(1.0);
								frame.circle_filled([stub_end, mid], dot_r, mul_rgb(guide, 0.7), 12, white);
							}
						}
						if has_children {
							// The expander is a hit target only — no separate hover
							// chrome; the row hover already reads as one entry.
							if frame.button(
								&format!("##exp_{}", id.0),
								arrow_rect,
								font.white_texel(),
								[0, 0, 0],
							) {
								any_row_clicked = true;
								toggle_expand = Some((index, self.last_shift));
							}
							// Square +/- disclosure indicator centered in the
							// level's column instead of a triangle glyph.
							let bx = arrow_rect.min()[0] + (arrow_w - box_w) * 0.5;
							let by = arrow_rect.min()[1] + (row_h - box_w) * 0.5;
							let box_rect = Rect::new([bx, by], [bx + box_w, by + box_w]);
							let col = guide;
							let (cx, cy) = (bx + box_w * 0.5, by + box_w * 0.5);
							// Join the expanded box to the first child's rail at the row boundary.
							if expanded && (depth + 1.0) * indent_step <= max_indent {
								frame.line([cx, box_rect.max()[1]], [cx, bot], guide, 1.0, white);
							}
							if staged {
								// USD-staged parents mark their disclosure box as
								// a 45° diamond, like Maya's USD subtree.
								let r = box_w * 0.5;
								let diamond = [[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]];
								frame.polyline(&diamond, col, true, 1.0, white);
							} else {
								frame.rect_stroke(box_rect, col, 0.0, RoundCorners::NONE, 1.0, white);
							}
							let arm = (box_w * 0.5 - 2.0 * scale).max(1.0);
							frame.line([cx - arm, cy], [cx + arm, cy], col, 1.0, white);
							if !expanded {
								frame.line([cx, cy - arm], [cx, cy + arm], col, 1.0, white);
							}
						}
						if let Some(ch) = char::from_u32(icon.imgui_codepoint()) {
							let icon_col = if visible {
								style.colors.text
							} else {
								style.colors.text_disabled
							};
							frame.icon_centered(ch, icons, icon_size, icon_rect, icon_col);
						}
						if is_renaming_this && let Some(mut ren) = renaming.take() {
							let rename_id = frame.id(&format!("##rename_{}", id.0));
							let field_style = TextFieldStyle {
								size: font_size,
								padding: [
									(3.0 * scale).round(),
									((text_rect.height() - font_size) * 0.5).max(0.0),
								],
								background: hex_rgba(0x1818_18FF),
								text: style.colors.text,
								hint: style.colors.text_disabled,
								selection: style.colors.text_selected_bg,
								auto_select_all: true,
							};
							let force = ren.force_activate;
							ren.force_activate = false;
							frame.input_text_in_rect(
								rename_id,
								text_rect,
								"",
								&mut ren.buffer,
								font,
								&field_style,
								force,
							);
							frame.rect_stroke(
								text_rect,
								style.colors.nav_highlight,
								style.frame_rounding,
								RoundCorners::ALL,
								1.0,
								font.white_texel(),
							);
							if frame.is_item_active() {
								next_rename = Some(ren);
							} else if frame.is_item_deactivated_after_edit()
								|| (!force && !ren.buffer.trim().is_empty() && ren.buffer != label)
							{
								commit_rename = Some((ren.index, ren.buffer));
							}
						} else {
							let name_col = if visible {
								style.colors.text
							} else {
								style.colors.text_disabled
							};
							frame.label_ellipsis(&label, font, font_size, text_rect, [0.0, 0.5], name_col);
						}

						// Row right-click context menu.
						let cur_ns = shared.view.asset.current_namespace().to_owned();
						let node_ns = oa::render::split_namespace(&node.name).0;
						let can_move_ns = node_ns != cur_ns;
						let menu_items = 4
							+ usize::from(has_any_children) * 2
							+ usize::from(has_parent)
							+ usize::from(can_move_ns);
						let popup_h = (row_h * menu_items as f32) + (12.0 * scale).round();
						let popup_w = (188.0 * scale).round();
						let mut chosen = OutlinerCtxAction::None;
						frame.with_popup_context_rect(
							&format!("##outliner_ctx_{}", id.0),
							full_row_bounds,
							[popup_w, popup_h],
							font,
							|frame| {
								if frame.menu_item("Rename", "F2", false, true, font, font_size) {
									chosen = OutlinerCtxAction::Rename;
								}
								if frame.menu_item("Select Hierarchy", "", false, true, font, font_size) {
									chosen = OutlinerCtxAction::SelectHierarchy;
								}
								if has_any_children {
									if frame.menu_item("Expand All", "", false, true, font, font_size) {
										chosen = OutlinerCtxAction::ExpandAll;
									}
									if frame.menu_item("Collapse All", "", false, true, font, font_size) {
										chosen = OutlinerCtxAction::CollapseAll;
									}
								}
								let vis_label = if visible { "Hide" } else { "Show" };
								if frame.menu_item(vis_label, "H", false, true, font, font_size) {
									chosen = OutlinerCtxAction::ToggleVisible;
								}
								if has_parent
									&& frame.menu_item("Unparent to Root", "", false, true, font, font_size)
								{
									chosen = OutlinerCtxAction::Unparent;
								}
								if can_move_ns {
									let ns_lbl = format!("Move to {}", oa::render::display_namespace(&cur_ns));
									if frame.menu_item(&ns_lbl, "", false, true, font, font_size) {
										chosen = OutlinerCtxAction::MoveToCurrentNamespace;
									}
								}
								let iso_label = if shared.isolate_selection {
									"Exit Isolate"
								} else {
									"Isolate Selection"
								};
								if frame.menu_item(iso_label, "", false, true, font, font_size) {
									chosen = OutlinerCtxAction::Isolate;
								}
							},
						);
						if chosen != OutlinerCtxAction::None {
							ctx_action = Some((index, chosen));
						}
					}
				}
			});

			// Empty space below tree rows: click clears selection; drop unparents to root.
			let avail_rem = frame.content_region_avail()[1];
			let rem_h = if avail_rem > 2.0 {
				(avail_rem - 1.0).floor()
			} else if avail_rem <= 0.0 {
				(row_h * 1.5).round()
			} else {
				0.0
			};
			if rem_h > 0.0 {
				let empty_rect = frame.item_rect([table_w, rem_h]);
				let empty_clicked = frame.button(
					"##outliner_empty",
					empty_rect,
					font.white_texel(),
					[0, 0, 0],
				);
				if let Some(drag) = self.mmb_drag.as_mut()
					&& drag.active
					&& drag
						.source
						.is_some_and(|src| src < shared.rows.len() && shared.rows[src].parent.is_some())
					&& empty_rect.contains(mouse_pos)
				{
					drag.hover_empty = true;
					frame.filled_rect(
						Rect::new(
							empty_rect.min(),
							[empty_rect.max()[0], empty_rect.min()[1] + 2.0],
						),
						font.white_texel(),
						style.colors.nav_highlight,
					);
				}
				if empty_clicked
					&& !any_row_clicked
					&& renaming.is_none()
					&& ctx_action.is_none()
					&& !shared.selected.is_empty()
				{
					shared.selected = ModelSelection::default();
					self.anchor = None;
					shared.view.dirty = true;
				}
			}

			// The sweep stays armed through the release frame so the last
			// hovered row applies; once LMB is up it can be retired.
			if !frame.is_mouse_down(MouseButton::Left) {
				self.sweep = None;
			}

			// An MMB release delivers the drag's last hovered target: a row
			// zone reorders/reparents, empty space unparents to root.
			if self.mmb_drop {
				self.mmb_drop = false;
				if let Some(drag) = self.mmb_drag.take()
					&& drag.active
					&& let Some(src) = drag.source
					&& src < shared.rows.len()
				{
					if let Some((target, zone)) = drag.hover {
						pending_move = Some((src, target, zone));
					} else if drag.hover_empty {
						pending_unparent = Some(src);
					}
				}
			}

			if let Some((idx, recursive)) = toggle_expand {
				let next = !shared.rows[idx].expanded;
				if recursive {
					shared.set_subtree_expanded(idx, next);
				} else {
					shared.rows[idx].expanded = next;
				}
			}
			if let Some((dragged, target, zone)) = pending_move
				&& shared.level_stage.is_none()
			{
				let _ = shared.move_outliner_selection(dragged, target, zone);
			}
			if let Some(dragged) = pending_unparent
				&& shared.level_stage.is_none()
			{
				let _ = shared.unparent_outliner_selection(dragged);
			}
			if let Some((idx, action)) = ctx_action {
				match action {
					OutlinerCtxAction::Rename if shared.level_stage.is_none() => begin_rename_idx = Some(idx),
					OutlinerCtxAction::SelectHierarchy => {
						let sub = shared.subtree_indices(idx);
						shared.selected.apply_nodes(&sub, SelectionOp::Replace);
						self.anchor = Some(idx);
						shared.view.dirty = true;
					}
					OutlinerCtxAction::ExpandAll => shared.set_subtree_expanded(idx, true),
					OutlinerCtxAction::CollapseAll => shared.set_subtree_expanded(idx, false),
					OutlinerCtxAction::ToggleVisible if shared.level_stage.is_none() => {
						let nodes = shared.selected.nodes().to_vec();
						if !nodes.is_empty() {
							shared.toggle_visible_nodes(&nodes);
						}
					}
					OutlinerCtxAction::Unparent if shared.level_stage.is_none() => {
						let _ = shared.unparent_outliner_selection(idx);
					}
					OutlinerCtxAction::MoveToCurrentNamespace if shared.level_stage.is_none() => {
						let target_ns = shared.view.asset.current_namespace().to_owned();
						let _ = shared.move_selected_to_namespace(&target_ns);
					}
					OutlinerCtxAction::Isolate => {
						shared.isolate_selection = !shared.isolate_selection;
						shared.view.dirty = true;
					}
					_ => {}
				}
			}
		});

		if let Some((idx, new_name)) = commit_rename
			&& shared.level_stage.is_none()
		{
			shared.rename_node(idx, new_name);
		}
		if let Some(idx) = begin_rename_idx
			&& let Some(node) = shared.view.asset.scene().nodes.get(idx)
		{
			next_rename = Some(InlineRename {
				index: idx,
				buffer: node_label(node, idx),
				force_activate: true,
			});
		}
		self.renaming = next_rename;
		self.last_emitted = emitted;
		if pending_scroll.is_some() {
			self.scroll_to_node = pending_scroll;
		}

		let requested_cursor = frame.mouse_cursor();
		ui.draw_imgui(frame, |id| {
			font_owner.resolve(id).or_else(|| icon_owner.resolve(id))
		})?;
		if requested_cursor == MouseCursor::ResizeEW {
			ui.set_cursor(UiCursor::ResizeHorizontal);
		}
		self.text_input.finish_frame(&self.context, ui, scale);
		if self
			.renaming
			.as_ref()
			.is_some_and(|rename| rename.force_activate)
		{
			self.text_input.request_focus();
		}
		Ok(())
	}
}

/// Contiguous visible slice from `anchor` to `target` in `emitted` order,
/// ending with `target` so `target` becomes the active primary selection.
fn select_range(emitted: &[usize], anchor: usize, target: usize) -> Vec<usize> {
	let Some(pos_a) = emitted.iter().position(|&i| i == anchor) else {
		return vec![target];
	};
	let Some(pos_b) = emitted.iter().position(|&i| i == target) else {
		return vec![target];
	};
	if pos_a <= pos_b {
		emitted[pos_a..=pos_b].to_vec()
	} else {
		emitted[pos_b..=pos_a].iter().rev().copied().collect()
	}
}
