//! Native Dear ImGui Outliner pane for `oa edit`.
//!
//! Combines a full-width `Filter…` single-line editor, 3-column Dark Modern
//! table (`Name` / `Type` / visibility), clipped scrolling with Dark Modern
//! scrollbars, disclosure triangles, ink-bounds-centered Lucide icons
//! (`Camera`, `Light`, `Mesh`, `Group`, `Node`, `Eye`, `EyeOff`), and
//! Maya / Blender / Qt `QTreeView` interaction conventions:
//! - Plain LMB click selects a node and sets the range anchor.
//! - `Shift + Click` selects a contiguous visible range from the anchor.
//! - `Ctrl + Click` toggles individual nodes; `Ctrl + Shift + Click` adds a range.
//! - `Ctrl + A` selects all visible nodes; clicking empty space clears selection.
//! - `Shift + Click` on a disclosure triangle or eye icon acts recursively on the subtree.
//! - Double-click, `F2`, `Enter`, or context menu `Rename` opens inline undoable rename.
//! - `Up`/`Down`/`Home`/`End` (+ `Shift` range), `Left`/`Right` (+ `Shift` recursive),
//!   and `F` (reveal selected while hovered over Outliner).
//! - Drag-and-drop reorders, reparents, or unparents to root (empty-space drop).
//! - Right-click context menu for Rename, Select Hierarchy, Expand/Collapse All,
//!   Show/Hide, Unparent to Root, and Isolate Selection.

use oa::{
	Error, InputEvent, InputEventKind, Key as InputKey, Result,
	ui::imgui::{
		Context, Dir, Display, DragDropFlags, ListClipper, MouseButton, MouseCursor, Rect,
		RoundCorners, ScrollbarStyle, SelectableFlags, SortDirection, Style, TableColumnFlags,
		TableFlags, TextFieldStyle, hex_rgba, mul_alpha,
	},
	ui::{PixelRect, Ui, UiCursor, UiIcon},
};

use crate::editor::controller::{
	EditorState, ModelSelection, SelectionOp, VIEWPORT_ROWS, node_icon, node_label, outliner_rows,
};
use oa::ui::imgui::{BakedFont, WidgetTextInput, mouse_button};

struct InlineRename {
	index: usize,
	buffer: String,
	force_activate: bool,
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
	rect: PixelRect,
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
		}
	}

	pub(in crate::editor) fn owns_press(&self) -> bool {
		self.owns_press || self.context.is_drag_drop_active() || self.context.has_open_popup()
	}

	pub(in crate::editor) fn has_open_popup(&self) -> bool {
		self.context.has_open_popup()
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
						self.text_input.press(&mut self.context, event);
					} else {
						self.text_input.sync_modifiers(&mut self.context, event);
						self.context.mouse_button(btn, true);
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
					} else if !self.context.has_open_popup() {
						self.owns_press = false;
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
		if event.kind != InputEventKind::KeyDown
			|| self.text_input.editing(&self.context)
			|| self.renaming.is_some()
		{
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
		let Some(index) = shared.selected.node() else {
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
		let header_h = (24.0 * scale).round();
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
			vertical_top_inset: header_h,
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
		frame.rect_stroke(
			Rect::new(
				filter_pos,
				[filter_pos[0] + filter_w, filter_pos[1] + filter_h],
			),
			style.colors.border,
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
		let mut emitted: Vec<usize> = if filtering {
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
					} else {
						node_icon(node, shared.rows[index].has_children)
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

		// 2. Clipped scrollable 3-column Dark Modern table with frozen header,
		// resizable/sortable columns, ListClipper, and generic Drag-and-Drop.
		let list_top = filter_pos[1] + filter_h + pad;
		let list_h = (clip.max()[1] - pad - list_top).max(1.0);
		let row_h = (21.0 * scale).round().max(font_size + 4.0);
		let row_stride = row_h + style.cell_padding()[1] * 2.0;
		let eye_w = row_h;
		let arrow_w = (12.0 * scale).round();
		let indent_step = (7.0 * scale).round();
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
					.map(|(_, label, _, _)| font.line_width(label, font_size) + row_h),
			)
			.fold(font.line_width("Name", font_size), f32::max)
			+ (2.0 * scale).round()
			+ 2.0 * style.cell_padding()[0];

		let mut pending_scroll = self.scroll_to_node.take();
		let mut renaming = self.renaming.take();
		let mut commit_rename: Option<(usize, String)> = None;
		let mut begin_rename_idx: Option<usize> = None;

		frame.set_cursor([clip.min()[0] + pad, list_top]);
		frame.with_child("##outliner_list", [filter_w, list_h], |frame| {
			let visible_w = frame.content_region_avail()[0].max(1.0);
			let type_w = if visible_w - eye_w >= (105.0 * scale).round() {
				(52.0 * scale).round()
			} else {
				0.0
			};
			let table_w = visible_w.max((name_w + type_w + eye_w).ceil());
			let cols = if type_w > 0.0 { 3 } else { 2 };
			let flags = TableFlags::ROW_BG
				.or(TableFlags::BORDERS_INNER_V)
				.or(TableFlags::RESIZABLE)
				.or(TableFlags::SORTABLE)
				.or(TableFlags::SORT_TRISTATE)
				.or(TableFlags::SIZING_STRETCH_PROP);

			let mut any_row_clicked = false;
			let mut toggle_expand: Option<(usize, bool)> = None;
			let mut toggle_vis: Option<(usize, bool, bool)> = None;
			let mut pending_move: Option<(usize, usize, i8)> = None;
			let mut pending_unparent: Option<usize> = None;
			let mut ctx_action: Option<(usize, OutlinerCtxAction)> = None;
			let mouse_pos = frame.mouse_pos();

			frame.with_table(
				"##outliner_tbl",
				cols,
				flags,
				[table_w, 0.0],
				font,
				|frame| {
					let eye_flags = TableColumnFlags::WIDTH_FIXED
						.or(TableColumnFlags::NO_RESIZE)
						.or(TableColumnFlags::NO_SORT);
					frame.table_setup_column_ex(0, "Name", TableColumnFlags::WIDTH_STRETCH, 1.0, 0);
					if type_w > 0.0 {
						frame.table_setup_column_ex(1, "Type", TableColumnFlags::WIDTH_FIXED, type_w, 1);
						frame.table_setup_column_ex(2, "", eye_flags, eye_w, 2);
					} else {
						frame.table_setup_column_ex(1, "", eye_flags, eye_w, 2);
					}
					frame.table_setup_scroll_freeze(0, 1);
					frame.table_headers_row_with_height(font, font_size, header_h);

					// Apply interactive column sorting (tristate returns to tree order).
					let sort_specs = frame.table_sort_specs();
					let sorted = sort_specs.as_ref().is_some_and(|s| !s.specs.is_empty());
					if let Some(specs) = &sort_specs
						&& !specs.specs.is_empty()
					{
						let scene = shared.view.asset.scene();
						emitted.sort_by(|&a, &b| {
							for spec in &specs.specs {
								let ord = match spec.column_user_id {
									0 => node_label(&scene.nodes[a], a)
										.to_lowercase()
										.cmp(&node_label(&scene.nodes[b], b).to_lowercase()),
									1 => {
										let (_, ka) = node_icon(&scene.nodes[a], shared.rows[a].has_children);
										let (_, kb) = node_icon(&scene.nodes[b], shared.rows[b].has_children);
										ka.cmp(kb)
									}
									_ => std::cmp::Ordering::Equal,
								};
								if ord != std::cmp::Ordering::Equal {
									return if spec.sort_direction == SortDirection::Descending {
										ord.reverse()
									} else {
										ord
									};
								}
							}
							a.cmp(&b)
						});
					}

					// Apply queued scroll-to-node (e.g. `F` reveal or Up/Down navigation).
					if let Some((target_idx, center)) = pending_scroll.take()
						&& let Some(pos) = emitted.iter().position(|&i| i == target_idx)
					{
						let row_top = (viewport_rows.len() + pos) as f32 * row_stride;
						let row_bot = row_top + row_stride;
						let cur = frame.scroll_y();
						let vis_h = (list_h - header_h).max(row_stride);
						if center {
							frame.set_scroll_y((row_top - (vis_h - row_stride) * 0.5).max(0.0));
						} else if row_top < cur {
							frame.set_scroll_y(row_top);
						} else if row_bot > cur + vis_h {
							frame.set_scroll_y((row_bot - vis_h).max(0.0));
						}
					}

					// Viewport rows (persp, ibl)
					for (selection, label, kind, icon) in &viewport_rows {
						frame.table_next_row(row_h, font);
						frame.table_next_column();
						let cell_start = frame.cursor();
						let cell_w = frame.content_region_avail()[0].max(1.0);
						let selected = shared.selected == *selection;
						if frame.selectable(
							&format!("##vp_{label}"),
							selected,
							SelectableFlags::SPAN_ALL_COLUMNS.or(SelectableFlags::ALLOW_OVERLAP),
							[cell_w, row_h],
							font,
							font_size,
						) {
							any_row_clicked = true;
							let had_nodes = !shared.selected.nodes().is_empty();
							shared.selected = selection.clone();
							self.anchor = None;
							if had_nodes {
								shared.view.dirty = true;
							}
						}
						let icon_rect = Rect::new(cell_start, [cell_start[0] + row_h, cell_start[1] + row_h]);
						if let Some(ch) = char::from_u32(icon.imgui_codepoint()) {
							frame.icon_centered(ch, icons, icon_size, icon_rect, style.colors.text_disabled);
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

						if type_w > 0.0 {
							frame.table_next_column();
							let tw = frame.content_region_avail()[0].max(1.0);
							let trect = frame.item_rect([tw, row_h]);
							frame.label_ellipsis(
								kind,
								font,
								font_size,
								trect,
								[0.0, 0.5],
								style.colors.text_disabled,
							);
						}
						frame.table_next_column();
					}

					// Scene DAG rows (virtualized via ListClipper).
					let mut clipper = ListClipper::new(emitted.len(), row_h);
					while let Some(range) = clipper.step(frame) {
						for &index in &emitted[range] {
							let node = &shared.view.asset.scene().nodes[index];
							let id = node.id;
							let label = node_label(node, index);
							let visible = node.visible;
							let row = &shared.rows[index];
							let has_children = row.has_children && !filtering && !sorted;
							let has_any_children = row.has_children;
							let has_parent = row.parent.is_some();
							let expanded = row.expanded;
							let depth = if filtering || sorted {
								0.0
							} else {
								row.depth.max(0) as f32
							};
							let (icon, kind) = if shared
								.view
								.asset
								.animation()
								.joint_for_node(node.id)
								.is_some()
							{
								(UiIcon::Node, "joint")
							} else {
								node_icon(node, row.has_children)
							};

							frame.table_next_row(row_h, font);
							frame.table_next_column();
							let cell_start = frame.cursor();
							let cell_w = frame.content_region_avail()[0].max(1.0);
							let row_bounds =
								Rect::new(cell_start, [cell_start[0] + cell_w, cell_start[1] + row_h]);
							let full_row_bounds =
								Rect::new(cell_start, [cell_start[0] + table_w, cell_start[1] + row_h]);
							let x_indent = (depth * indent_step).min((cell_w - arrow_w - row_h).max(0.0));
							let arrow_rect = Rect::new(
								[cell_start[0] + x_indent, cell_start[1]],
								[cell_start[0] + x_indent + arrow_w, cell_start[1] + row_h],
							);
							let icon_rect = Rect::new(
								[arrow_rect.max()[0], cell_start[1]],
								[arrow_rect.max()[0] + row_h, cell_start[1] + row_h],
							);
							let text_rect = Rect::new(
								[icon_rect.max()[0] + (2.0 * scale).round(), cell_start[1]],
								[cell_start[0] + cell_w, cell_start[1] + row_h],
							);
							let selected = shared.selected.contains_node(index);
							let is_renaming_this = renaming.as_ref().is_some_and(|r| r.index == index);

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
								if row_clicked {
									any_row_clicked = true;
									if self.last_shift {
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
								if !sorted {
									frame.with_drag_drop_source(DragDropFlags::NONE, font, |frame| {
										frame.set_drag_drop_payload("OUTLINER_NODE", &(index as u64).to_le_bytes());
										let preview_w = font.line_width(&label, font_size).min(180.0 * scale);
										let preview_rect = frame.item_rect([preview_w, font_size + 2.0]);
										frame.label_ellipsis(
											&label,
											font,
											font_size,
											preview_rect,
											[0.0, 0.5],
											style.colors.text,
										);
									});
									frame.with_drag_drop_target(|frame| {
										let accept_flags = DragDropFlags::ACCEPT_BEFORE_DELIVERY
											.or(DragDropFlags::ACCEPT_NO_DRAW_DEFAULT_RECT);
										if let Some(payload) =
											frame.accept_drag_drop_payload(Some("OUTLINER_NODE"), accept_flags, font)
											&& let Some(dragged) = payload.as_usize()
											&& dragged != index
										{
											let quarter = (row_h * 0.25).max(2.0);
											let zone: i8 = if mouse_pos[1] < row_bounds.min()[1] + quarter {
												0
											} else if mouse_pos[1] > row_bounds.max()[1] - quarter {
												1
											} else {
												2
											};
											if payload.is_preview() {
												let accent = style.colors.nav_highlight;
												if zone == 2 {
													frame.rect_filled_rounded(
														row_bounds,
														mul_alpha(accent, 0.25),
														style.frame_rounding,
														RoundCorners::ALL,
														font.white_texel(),
													);
												} else {
													let bar_y = if zone == 0 {
														row_bounds.min()[1]
													} else {
														row_bounds.max()[1] - 2.0
													};
													frame.filled_rect(
														Rect::new(
															[row_bounds.min()[0], bar_y],
															[row_bounds.max()[0], bar_y + 2.0],
														),
														font.white_texel(),
														accent,
													);
												}
											}
											if payload.is_delivery() {
												pending_move = Some((dragged, index, zone));
											}
										}
									});
								}
							} else {
								// Keep table row height consistent while inline rename is active.
								frame.item_rect([cell_w, row_h]);
							}

							if has_children {
								if frame.button(
									&format!("##exp_{}", id.0),
									arrow_rect,
									font.white_texel(),
									[0, style.colors.header_hovered, style.colors.header_active],
								) {
									any_row_clicked = true;
									toggle_expand = Some((index, self.last_shift));
								}
								let asz = font_size * 0.72;
								frame.arrow(
									[
										arrow_rect.min()[0] + (arrow_rect.width() - asz) * 0.5,
										arrow_rect.min()[1] + (arrow_rect.height() - asz) * 0.5,
									],
									asz,
									style.colors.text_disabled,
									if expanded { Dir::Down } else { Dir::Right },
									font.white_texel(),
								);
							}
							if let Some(ch) = char::from_u32(icon.imgui_codepoint()) {
								frame.icon_centered(ch, icons, icon_size, icon_rect, style.colors.text_disabled);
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
									renaming = Some(ren);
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

							if type_w > 0.0 {
								frame.table_next_column();
								let tw = frame.content_region_avail()[0].max(1.0);
								let trect = frame.item_rect([tw, row_h]);
								frame.label_ellipsis(
									kind,
									font,
									font_size,
									trect,
									[0.0, 0.5],
									style.colors.text_disabled,
								);
							}

							// Visibility toggle with ink-bounds-centered Lucide Eye / EyeOff.
							frame.table_next_column();
							let eye_rect =
								frame.item_rect([eye_w.min(frame.content_region_avail()[0].max(1.0)), row_h]);
							if frame.button(
								&format!("##eye_{}", id.0),
								eye_rect,
								font.white_texel(),
								[0, style.colors.header_hovered, style.colors.header_active],
							) {
								any_row_clicked = true;
								toggle_vis = Some((index, !visible, self.last_shift));
							}
							let eye_icon = if visible { UiIcon::Eye } else { UiIcon::EyeOff };
							if let Some(ch) = char::from_u32(eye_icon.imgui_codepoint()) {
								let eye_col = if visible {
									style.colors.text
								} else {
									style.colors.text_disabled
								};
								frame.icon_centered(ch, icons, icon_size, eye_rect, eye_col);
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
				},
			);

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
				frame.with_drag_drop_target(|frame| {
					let accept_flags =
						DragDropFlags::ACCEPT_BEFORE_DELIVERY.or(DragDropFlags::ACCEPT_NO_DRAW_DEFAULT_RECT);
					if let Some(payload) =
						frame.accept_drag_drop_payload(Some("OUTLINER_NODE"), accept_flags, font)
						&& let Some(dragged) = payload.as_usize()
						&& shared.rows.get(dragged).is_some_and(|r| r.parent.is_some())
					{
						if payload.is_preview() {
							frame.filled_rect(
								Rect::new(
									empty_rect.min(),
									[empty_rect.max()[0], empty_rect.min()[1] + 2.0],
								),
								font.white_texel(),
								style.colors.nav_highlight,
							);
						}
						if payload.is_delivery() {
							pending_unparent = Some(dragged);
						}
					}
				});
				if empty_clicked
					&& !any_row_clicked
					&& renaming.is_none()
					&& ctx_action.is_none()
					&& shared.selected != ModelSelection::Empty
				{
					shared.selected = ModelSelection::Empty;
					self.anchor = None;
					shared.view.dirty = true;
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
			if let Some((idx, vis, recursive)) = toggle_vis {
				if recursive {
					let updates: Vec<(usize, bool)> = shared
						.subtree_indices(idx)
						.into_iter()
						.map(|i| (i, vis))
						.collect();
					shared.set_visible_nodes(&updates);
				} else {
					shared.set_visible_nodes(&[(idx, vis)]);
				}
			}
			if let Some((dragged, target, zone)) = pending_move {
				let _ = shared.move_outliner_node(dragged, target, zone);
			}
			if let Some(dragged) = pending_unparent {
				let _ = shared.unparent_outliner_node(dragged);
			}
			if let Some((idx, action)) = ctx_action {
				match action {
					OutlinerCtxAction::Rename => begin_rename_idx = Some(idx),
					OutlinerCtxAction::SelectHierarchy => {
						let sub = shared.subtree_indices(idx);
						shared.selected.apply_nodes(&sub, SelectionOp::Replace);
						self.anchor = Some(idx);
						shared.view.dirty = true;
					}
					OutlinerCtxAction::ExpandAll => shared.set_subtree_expanded(idx, true),
					OutlinerCtxAction::CollapseAll => shared.set_subtree_expanded(idx, false),
					OutlinerCtxAction::ToggleVisible => {
						let nodes = shared.selected.nodes().to_vec();
						if !nodes.is_empty() {
							shared.toggle_visible_nodes(&nodes);
						}
					}
					OutlinerCtxAction::Unparent => {
						let _ = shared.unparent_outliner_node(idx);
					}
					OutlinerCtxAction::MoveToCurrentNamespace => {
						let target_ns = shared.view.asset.current_namespace().to_owned();
						let _ = shared.move_selected_to_namespace(&target_ns);
					}
					OutlinerCtxAction::Isolate => {
						shared.isolate_selection = !shared.isolate_selection;
						shared.view.dirty = true;
					}
					OutlinerCtxAction::None => {}
				}
			}
		});

		if let Some((idx, new_name)) = commit_rename {
			shared.rename_node(idx, new_name);
		}
		if let Some(idx) = begin_rename_idx
			&& let Some(node) = shared.view.asset.scene().nodes.get(idx)
		{
			renaming = Some(InlineRename {
				index: idx,
				buffer: node_label(node, idx),
				force_activate: true,
			});
		}
		self.renaming = renaming;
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
