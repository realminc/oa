//! Maya-style Namespace Editor pane for `oa edit`.
//!
//! Provides hierarchical namespace inspection and management over the live
//! scene (`:` root plus nested `ns:sub` namespaces):
//! - Create child namespaces (`New`)
//! - Switch active current namespace (`Set Current` or double-click)
//! - Rename namespaces across nodes, joints, skeletons, and clips (`Rename`)
//! - Move selected scene nodes/rigs into a namespace (`Add Selected`)
//! - Select all nodes belonging to a namespace (`Select Contents`)
//! - Delete namespaces via Maya's three modes: `Merge → :`, `Merge → Parent`,
//!   or `Delete` (all fully undoable via `Ctrl+Z` / `Ctrl+Shift+Z`).

use std::cell::Cell;

use oa::{
	Error, InputEvent, InputEventKind, Key as InputKey, Result,
	render::{
		NamespaceDeleteMode, display_namespace, namespace_depth, namespace_is_same_or_descendant,
		short_namespace, split_namespace,
	},
	ui::{
		PixelRect, Ui, UiCursor,
		imgui::{
			BakedFont, Context, Display, Font, Key as WidgetKey, MouseButton, MouseCursor, Rect,
			RoundCorners, ScrollbarStyle, SelectableFlags, Style, TextFieldStyle, WidgetTextInput,
			hex_rgba, mouse_button,
		},
	},
};

use crate::editor::controller::{EditorState, SelectionOp};

#[derive(Clone, Copy, PartialEq, Eq)]
enum NoticeTone {
	Muted,
	Success,
	Error,
}

/// Persistent UI state for the Maya-style Namespace Editor pane.
pub(in crate::editor) struct ImguiNamespaceEditor {
	context: Context,
	font: Option<BakedFont>,
	rect: PixelRect,
	owns_press: bool,
	text_input: WidgetTextInput,
	selected_ns: String,
	name_input: String,
	recursive_contents: bool,
	last_ctrl: bool,
	notice: Option<(String, NoticeTone)>,
}

impl ImguiNamespaceEditor {
	pub(in crate::editor) fn new() -> Self {
		Self {
			context: Context::new("Namespaces"),
			font: None,
			rect: PixelRect::default(),
			owns_press: false,
			text_input: WidgetTextInput::default(),
			selected_ns: String::new(),
			name_input: String::new(),
			recursive_contents: true,
			last_ctrl: false,
			notice: None,
		}
	}

	pub(in crate::editor) fn owns_press(&self) -> bool {
		self.owns_press || self.context.has_open_popup()
	}

	pub(in crate::editor) fn blur(&mut self) {
		self.text_input.blur(&mut self.context);
		self.owns_press = false;
	}

	pub(in crate::editor) fn pointer(&mut self, event: &InputEvent, permit_start: bool) {
		let pos = [event.mouse_x, event.mouse_y];
		let in_pane = self.rect.contains(pos[0], pos[1]) || self.context.has_open_popup();
		match event.kind {
			InputEventKind::MouseMove if in_pane || self.owns_press => {
				self.text_input.sync_modifiers(&mut self.context, event);
				self.context.pointer_position(pos);
			}
			InputEventKind::MouseDown if permit_start && in_pane => {
				if let Some(btn) = mouse_button(event.button) {
					self.last_ctrl = event.ctrl();
					self.context.pointer_position(pos);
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
					self.last_ctrl = event.ctrl();
					self.text_input.sync_modifiers(&mut self.context, event);
					self.context.pointer_position(pos);
					self.context.mouse_button(btn, false);
					if btn == MouseButton::Left {
						self.owns_press = false;
					}
				}
			}
			InputEventKind::MouseScroll if in_pane => {
				self.text_input.sync_modifiers(&mut self.context, event);
				self.context.pointer_position(pos);
				self.context.mouse_wheel([event.scroll_x, event.scroll_y]);
			}
			InputEventKind::KeyDown | InputEventKind::KeyUp => {
				self.text_input.sync_modifiers(&mut self.context, event);
				if self.owns_press && event.key == InputKey::Escape {
					self
						.context
						.key_event(WidgetKey::Escape, event.kind == InputEventKind::KeyDown);
				}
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
		if rect.w == 0 || rect.h == 0 {
			return Ok(());
		}
		let [width, height] = ui
			.compose_extent()
			.ok_or_else(|| Error::failed_precondition("Ui is closed"))?;
		let scale = ui.content_scale().max(0.5);
		let display = Display {
			origin: [0.0; 2],
			size: [width as f32, height as f32],
			framebuffer_scale: [1.0; 2],
		};
		let font_size = (13.0 * scale).round().max(9.0);
		let small_font_size = (11.5 * scale).round().max(8.5);
		let font_owner = ui.imgui_font(&mut self.font, font_size)?;
		let font = font_owner.font();
		let mut style = Style::dark_modern().scaled(scale);
		style.frame_rounding = 0.0;
		self.context.set_font_size(font_size);
		self.context.set_style(style.clone());
		let pad = (4.0 * scale).round();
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

		// Snapshot live namespace list and validate selection.
		let namespaces = shared.view.asset.all_namespaces();
		if !namespaces.iter().any(|ns| ns == &self.selected_ns) {
			self.selected_ns.clear();
		}
		let current_ns = shared.view.asset.current_namespace().to_owned();
		let selected_is_root = self.selected_ns.is_empty();
		let has_scene_selection = !shared.selected.nodes().is_empty();

		let ns_counts: Vec<(String, usize, usize)> = namespaces
			.iter()
			.map(|ns| {
				let direct =
					shared
						.view
						.asset
						.namespaces()
						.node_count(shared.view.asset.scene(), ns, false);
				let total = shared
					.view
					.asset
					.namespaces()
					.node_count(shared.view.asset.scene(), ns, true);
				(ns.clone(), direct, total)
			})
			.collect();

		let contents: Vec<(usize, String, bool)> = shared
			.view
			.asset
			.scene()
			.nodes
			.iter()
			.enumerate()
			.filter(|(_, node)| {
				let node_ns = split_namespace(&node.name).0;
				if self.recursive_contents {
					namespace_is_same_or_descendant(node_ns, &self.selected_ns)
				} else {
					node_ns == self.selected_ns
				}
			})
			.map(|(idx, node)| (idx, node.name.clone(), shared.selected.contains_node(idx)))
			.collect();

		let clip = Rect::new(
			[rect.x as f32, rect.y as f32],
			[rect.x as f32 + rect.w as f32, rect.y as f32 + rect.h as f32],
		);
		let mut frame = self.context.frame(display, clip);
		frame.filled_rect(clip, font.white_texel(), style.colors.window_bg);

		let row_h = (22.0 * scale).round().max(font_size + 6.0);
		let ctx = NsCtx {
			font,
			font_size,
			small_font_size,
			row_h,
			gap: (4.0 * scale).round(),
			scale,
			indent: (3.0 * scale).round(),
			card_pad: (4.0 * scale).round(),
			body_bg: hex_rgba(0x2323_23FF),
			text_col: style.colors.text,
			muted_col: style.colors.text_disabled,
			accent_col: style.colors.button_active,
			border_col: style.colors.border,
			btn_colors: [
				style.colors.button,
				style.colors.button_hovered,
				style.colors.button_active,
			],
			row_drawn: Cell::new(false),
		};

		let mut do_new = false;
		let mut do_set_current: Option<String> = None;
		let mut do_rename = false;
		let mut do_add_selected = false;
		let mut do_select_contents = false;
		let mut do_delete: Option<NamespaceDeleteMode> = None;
		let mut clicked_content_node: Option<usize> = None;

		let scroll_w = (clip.width() - pad * 2.0).max(1.0);
		let scroll_h = (clip.height() - pad * 2.0).max(1.0);
		let scroll_origin = [clip.min()[0] + pad, clip.min()[1] + pad];
		frame.set_cursor(scroll_origin);
		frame.with_child("##ns_editor_scroll", [scroll_w, scroll_h], |frame| {
			frame.set_layout(scroll_origin, [4.0 * scale, 4.0 * scale]);

			// ── Namespaces hierarchy + Maya actions card ───────────────────────
			section_card(frame, "ns_tree_card", "Namespaces", true, &ctx, |frame| {
				// Current namespace header line.
				let avail_w = frame.content_region_avail()[0].max(80.0);
				let cur_row = frame.item_rect([avail_w, ctx.row_h]);
				let cur_label = format!("Current: {}", display_namespace(&current_ns));
				let root_btn_w = if current_ns.is_empty() {
					0.0
				} else {
					(62.0 * ctx.scale).round()
				};
				let label_max_x = if root_btn_w > 0.0 {
					(cur_row.max()[0] - root_btn_w - ctx.gap).max(cur_row.min()[0] + 40.0)
				} else {
					cur_row.max()[0]
				};
				frame.label_ellipsis(
					&cur_label,
					ctx.font,
					ctx.font_size,
					Rect::new(cur_row.min(), [label_max_x, cur_row.max()[1]]),
					[0.0, 0.5],
					ctx.text_col,
				);
				if root_btn_w > 0.0 {
					let root_rect = Rect::new(
						[cur_row.max()[0] - root_btn_w, cur_row.min()[1]],
						cur_row.max(),
					);
					if square_button(
						frame,
						"##ns-set-root",
						"Root (:)",
						root_rect,
						true,
						false,
						&ctx,
					) {
						do_set_current = Some(String::new());
					}
				}

				// Scrollable namespace tree box.
				let list_h = ((ns_counts.len().clamp(3, 8) as f32) * ctx.row_h + 4.0 * ctx.scale).round();
				let list_pos = frame.cursor();
				let list_rect = Rect::new(list_pos, [list_pos[0] + avail_w, list_pos[1] + list_h]);
				frame.filled_rect(list_rect, ctx.font.white_texel(), hex_rgba(0x1818_18FF));
				frame.rect_stroke(
					list_rect,
					ctx.border_col,
					0.0,
					RoundCorners::NONE,
					1.0,
					ctx.font.white_texel(),
				);
				frame.with_child("##ns_tree_list", [avail_w, list_h], |frame| {
					let inner_w = frame.content_region_avail()[0].max(40.0);
					for (ns, direct, total) in &ns_counts {
						let depth = namespace_depth(ns);
						let is_selected = *ns == self.selected_ns;
						let is_current = *ns == current_ns;
						let row_pos = frame.cursor();
						let clicked = frame.selectable(
							&format!("##ns_row_{ns}"),
							is_selected,
							SelectableFlags::ALLOW_OVERLAP,
							[inner_w, ctx.row_h],
							ctx.font,
							ctx.font_size,
						);
						if clicked {
							self.selected_ns = ns.clone();
						}
						if frame.is_item_hovered() && frame.is_mouse_double_clicked(MouseButton::Left) {
							self.selected_ns = ns.clone();
							do_set_current = Some(ns.clone());
						}

						let indent_px = (6.0 + depth as f32 * 14.0) * ctx.scale;
						let count_text = if ns.is_empty() || *direct == *total {
							format!("({direct})")
						} else {
							format!("({direct}/{total})")
						};
						let count_w = ctx.font.line_width(&count_text, ctx.small_font_size) + 8.0 * ctx.scale;
						let name_label = if ns.is_empty() {
							": (root)".to_owned()
						} else if depth > 1 {
							format!("└ {}", short_namespace(ns))
						} else {
							short_namespace(ns).to_owned()
						};
						let mut text_x = row_pos[0] + indent_px;
						if is_current {
							let sq = (6.0 * ctx.scale).round().max(5.0);
							let sq_y = row_pos[1] + (ctx.row_h - sq) * 0.5;
							frame.filled_rect(
								Rect::new([text_x, sq_y], [text_x + sq, sq_y + sq]),
								ctx.font.white_texel(),
								ctx.accent_col,
							);
							text_x += sq + 5.0 * ctx.scale;
						}
						let text_rect = Rect::new(
							[text_x, row_pos[1]],
							[
								(row_pos[0] + inner_w - count_w).max(text_x + 20.0),
								row_pos[1] + ctx.row_h,
							],
						);
						frame.label_ellipsis(
							&name_label,
							ctx.font,
							ctx.font_size,
							text_rect,
							[0.0, 0.5],
							if is_current || is_selected {
								ctx.text_col
							} else {
								hex_rgba(0xD2D2_D2FF)
							},
						);
						let count_rect = Rect::new(
							[(row_pos[0] + inner_w - count_w).max(row_pos[0]), row_pos[1]],
							[
								row_pos[0] + inner_w - 4.0 * ctx.scale,
								row_pos[1] + ctx.row_h,
							],
						);
						frame.label(
							&count_text,
							ctx.font,
							ctx.small_font_size,
							count_rect,
							[1.0, 0.5],
							ctx.muted_col,
						);
					}
				});

				// Inline name input field for New / Rename.
				let frame_style = frame.style().clone();
				let avail_w = frame.content_region_avail()[0].max(80.0);
				frame.input_text(
					"##ns-name-input",
					"Namespace name (e.g. char1)…",
					&mut self.name_input,
					avail_w,
					ctx.font,
					&TextFieldStyle {
						size: ctx.font_size,
						padding: [
							5.0 * ctx.scale,
							((ctx.row_h - ctx.font_size) * 0.5).max(0.0),
						],
						background: frame_style.colors.frame_bg,
						text: frame_style.colors.text,
						hint: frame_style.colors.text_disabled,
						selection: frame_style.colors.text_selected_bg,
						auto_select_all: false,
					},
				);

				// Row 1: New | Set Current | Rename (strictly square buttons)
				let btn_h = (24.0 * ctx.scale).round().max(ctx.row_h);
				let r1 = frame.item_rect([avail_w, btn_h]);
				let third_w = ((avail_w - ctx.gap * 2.0) / 3.0).floor().max(32.0);
				let r_new = Rect::new(r1.min(), [r1.min()[0] + third_w, r1.max()[1]]);
				let r_cur = Rect::new(
					[r_new.max()[0] + ctx.gap, r1.min()[1]],
					[r_new.max()[0] + ctx.gap + third_w, r1.max()[1]],
				);
				let r_ren = Rect::new([r_cur.max()[0] + ctx.gap, r1.min()[1]], r1.max());

				if square_button(frame, "##ns-new", "New", r_new, true, true, &ctx) {
					do_new = true;
				}
				let can_set_cur = self.selected_ns != current_ns;
				if square_button(
					frame,
					"##ns-set-cur",
					"Set Current",
					r_cur,
					can_set_cur,
					false,
					&ctx,
				) && can_set_cur
				{
					do_set_current = Some(self.selected_ns.clone());
				}
				let can_rename = !selected_is_root && !self.name_input.trim().is_empty();
				if square_button(
					frame,
					"##ns-rename",
					"Rename",
					r_ren,
					can_rename,
					false,
					&ctx,
				) && can_rename
				{
					do_rename = true;
				}

				// Row 2: Add Selected | Select Contents
				let r2 = frame.item_rect([avail_w, btn_h]);
				let half_w = ((avail_w - ctx.gap) * 0.5).floor().max(40.0);
				let r_add = Rect::new(r2.min(), [r2.min()[0] + half_w, r2.max()[1]]);
				let r_sel = Rect::new([r_add.max()[0] + ctx.gap, r2.min()[1]], r2.max());
				if square_button(
					frame,
					"##ns-add-sel",
					"Add Selected",
					r_add,
					has_scene_selection,
					false,
					&ctx,
				) && has_scene_selection
				{
					do_add_selected = true;
				}
				let has_contents = !contents.is_empty();
				if square_button(
					frame,
					"##ns-sel-contents",
					"Select Contents",
					r_sel,
					has_contents,
					false,
					&ctx,
				) && has_contents
				{
					do_select_contents = true;
				}

				// Row 3 (non-root): Maya's 3 delete/merge actions.
				let r3 = frame.item_rect([avail_w, btn_h]);
				let del_enabled = !selected_is_root;
				let r_mroot = Rect::new(r3.min(), [r3.min()[0] + third_w, r3.max()[1]]);
				let r_mparent = Rect::new(
					[r_mroot.max()[0] + ctx.gap, r3.min()[1]],
					[r_mroot.max()[0] + ctx.gap + third_w, r3.max()[1]],
				);
				let r_del = Rect::new([r_mparent.max()[0] + ctx.gap, r3.min()[1]], r3.max());
				if square_button(
					frame,
					"##ns-merge-root",
					"Merge → :",
					r_mroot,
					del_enabled,
					false,
					&ctx,
				) && del_enabled
				{
					do_delete = Some(NamespaceDeleteMode::MergeWithRoot);
				}
				if square_button(
					frame,
					"##ns-merge-parent",
					"Merge → Par",
					r_mparent,
					del_enabled,
					false,
					&ctx,
				) && del_enabled
				{
					do_delete = Some(NamespaceDeleteMode::MergeWithParent);
				}
				if square_button(
					frame,
					"##ns-delete",
					"Delete",
					r_del,
					del_enabled,
					false,
					&ctx,
				) && del_enabled
				{
					do_delete = Some(NamespaceDeleteMode::DeleteContents);
				}

				// Status notice line.
				if let Some((msg, tone)) = &self.notice {
					let col = match tone {
						NoticeTone::Muted => ctx.muted_col,
						NoticeTone::Success => hex_rgba(0x7FD6_9BFF),
						NoticeTone::Error => hex_rgba(0xF07A_7AFF),
					};
					let rect = frame.item_rect([avail_w, (ctx.small_font_size + 6.0).round()]);
					frame.label_ellipsis(msg, ctx.font, ctx.small_font_size, rect, [0.0, 0.5], col);
				}
			});

			// ── Contents of selected namespace card ───────────────────────────
			let contents_title = format!(
				"Contents · {} ({})",
				display_namespace(&self.selected_ns),
				contents.len()
			);
			section_card(
				frame,
				"ns_contents_card",
				&contents_title,
				true,
				&ctx,
				|frame| {
					let avail_w = frame.content_region_avail()[0].max(80.0);
					let opt_row = frame.item_rect([avail_w, ctx.row_h]);
					frame.set_cursor(opt_row.min());
					let _ = frame.checkbox(
						"##ns-recursive",
						&mut self.recursive_contents,
						ctx.font,
						ctx.font_size,
					);
					frame.label_ellipsis(
						"Include child namespaces",
						ctx.font,
						ctx.small_font_size,
						Rect::new(
							[opt_row.min()[0] + ctx.row_h + ctx.gap, opt_row.min()[1]],
							opt_row.max(),
						),
						[0.0, 0.5],
						ctx.muted_col,
					);

					let list_h = (contents.len().clamp(3, 10) as f32 * ctx.row_h + 4.0 * ctx.scale).round();
					let pos = frame.cursor();
					let box_rect = Rect::new(pos, [pos[0] + avail_w, pos[1] + list_h]);
					frame.filled_rect(box_rect, ctx.font.white_texel(), hex_rgba(0x1818_18FF));
					frame.rect_stroke(
						box_rect,
						ctx.border_col,
						0.0,
						RoundCorners::NONE,
						1.0,
						ctx.font.white_texel(),
					);
					frame.with_child("##ns_contents_list", [avail_w, list_h], |frame| {
						let inner_w = frame.content_region_avail()[0].max(40.0);
						if contents.is_empty() {
							let empty_rect = frame.item_rect([inner_w, ctx.row_h]);
							frame.label_ellipsis(
								"(empty namespace)",
								ctx.font,
								ctx.small_font_size,
								Rect::new(
									[empty_rect.min()[0] + 6.0 * ctx.scale, empty_rect.min()[1]],
									empty_rect.max(),
								),
								[0.0, 0.5],
								ctx.muted_col,
							);
						} else {
							for (idx, name, is_sel) in &contents {
								let rpos = frame.cursor();
								if frame.selectable(
									&format!("##ns_obj_{idx}"),
									*is_sel,
									SelectableFlags::ALLOW_OVERLAP,
									[inner_w, ctx.row_h],
									ctx.font,
									ctx.font_size,
								) {
									clicked_content_node = Some(*idx);
								}
								frame.label_ellipsis(
									name,
									ctx.font,
									ctx.font_size,
									Rect::new(
										[rpos[0] + 6.0 * ctx.scale, rpos[1]],
										[rpos[0] + inner_w - 4.0 * ctx.scale, rpos[1] + ctx.row_h],
									),
									[0.0, 0.5],
									ctx.text_col,
								);
							}
						}
					});
				},
			);
		});

		let requested_cursor = frame.mouse_cursor();
		ui.draw_imgui(frame, |id| font_owner.resolve(id))?;
		if requested_cursor == MouseCursor::ResizeEW {
			ui.set_cursor(UiCursor::ResizeHorizontal);
		}
		self.text_input.finish_frame(&self.context, ui, scale);

		// Apply deferred namespace actions cleanly with Undo/Redo.
		if do_new {
			let raw = self.name_input.trim().to_owned();
			let candidate = if raw.is_empty() {
				let next = shared
					.view
					.asset
					.next_available_namespace(&self.selected_ns, "namespace");
				short_namespace(&next).to_owned()
			} else {
				raw
			};
			match shared.create_namespace(&self.selected_ns, &candidate) {
				Ok(created) => {
					self.selected_ns = created.clone();
					self.name_input.clear();
					self.notice = Some((
						format!("Created {}", display_namespace(&created)),
						NoticeTone::Success,
					));
				}
				Err(err) => {
					self.notice = Some((format!("{err}"), NoticeTone::Error));
				}
			}
		} else if let Some(target) = do_set_current {
			match shared.set_current_namespace(&target) {
				Ok(()) => {
					self.notice = Some((
						format!("Current namespace → {}", display_namespace(&target)),
						NoticeTone::Muted,
					));
				}
				Err(err) => {
					self.notice = Some((format!("{err}"), NoticeTone::Error));
				}
			}
		} else if do_rename {
			let new_short = self.name_input.trim().to_owned();
			let old_ns = self.selected_ns.clone();
			match shared.rename_namespace(&old_ns, &new_short) {
				Ok(renamed) => {
					self.selected_ns = renamed.clone();
					self.name_input.clear();
					self.notice = Some((
						format!(
							"Renamed {} → {}",
							display_namespace(&old_ns),
							display_namespace(&renamed)
						),
						NoticeTone::Success,
					));
				}
				Err(err) => {
					self.notice = Some((format!("{err}"), NoticeTone::Error));
				}
			}
		} else if do_add_selected {
			let target = self.selected_ns.clone();
			match shared.move_selected_to_namespace(&target) {
				Ok(moved) => {
					self.notice = Some((
						format!("Moved {moved} node(s) → {}", display_namespace(&target)),
						NoticeTone::Success,
					));
				}
				Err(err) => {
					self.notice = Some((format!("{err}"), NoticeTone::Error));
				}
			}
		} else if do_select_contents {
			let count = shared.select_namespace_contents(&self.selected_ns, self.recursive_contents);
			self.notice = Some((
				format!(
					"Selected {count} node(s) in {}",
					display_namespace(&self.selected_ns)
				),
				NoticeTone::Muted,
			));
		} else if let Some(mode) = do_delete {
			let target = self.selected_ns.clone();
			let fallback = match mode {
				NamespaceDeleteMode::MergeWithParent => oa::render::parent_namespace(&target).to_owned(),
				_ => String::new(),
			};
			match shared.delete_namespace(&target, mode) {
				Ok(affected) => {
					self.selected_ns = fallback;
					let verb = match mode {
						NamespaceDeleteMode::MergeWithRoot => "Merged into :",
						NamespaceDeleteMode::MergeWithParent => "Merged into parent",
						NamespaceDeleteMode::DeleteContents => "Deleted",
					};
					self.notice = Some((format!("{verb} ({affected} node(s))"), NoticeTone::Success));
				}
				Err(err) => {
					self.notice = Some((format!("{err}"), NoticeTone::Error));
				}
			}
		} else if let Some(node_idx) = clicked_content_node {
			let op = if self.last_ctrl {
				SelectionOp::Toggle
			} else {
				SelectionOp::Replace
			};
			shared.selected.apply_nodes(&[node_idx], op);
			shared.expand_ancestors(node_idx);
			shared.view.dirty = true;
		}

		Ok(())
	}
}

struct NsCtx<'a> {
	font: &'a Font,
	font_size: f32,
	small_font_size: f32,
	row_h: f32,
	gap: f32,
	scale: f32,
	indent: f32,
	card_pad: f32,
	body_bg: u32,
	text_col: u32,
	muted_col: u32,
	accent_col: u32,
	border_col: u32,
	btn_colors: [u32; 3],
	row_drawn: Cell<bool>,
}

fn section_card(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	title: &str,
	default_open: bool,
	ctx: &NsCtx<'_>,
	body: impl FnOnce(&mut oa::ui::imgui::Frame<'_>),
) {
	let open = frame.collapsing_header(
		&format!("{title}##{id}"),
		default_open,
		ctx.font,
		ctx.font_size,
	);
	if !open {
		return;
	}
	let start = frame.cursor();
	let avail_w = frame.content_region_avail()[0].max(1.0);
	let card_pad = ctx.card_pad;
	let card_left = start[0] + ctx.indent;
	let card_right = (start[0] + avail_w - ctx.indent).max(card_left + 16.0);

	frame.channels_split(2);
	frame.channels_set_current(1);
	frame.indent(ctx.indent + card_pad);
	frame.set_cursor([card_left + card_pad, start[1] + card_pad]);
	ctx.row_drawn.set(false);
	frame.with_right_inset(ctx.indent + card_pad, |frame| {
		frame.with_id(id, |frame| body(frame));
	});
	ctx.row_drawn.set(false);
	let end_y = frame.cursor()[1] + card_pad;
	frame.unindent(ctx.indent + card_pad);

	let card_rect = Rect::new([card_left, start[1]], [card_right, end_y]);
	frame.channels_set_current(0);
	frame.filled_rect(card_rect, ctx.font.white_texel(), ctx.body_bg);
	frame.rect_stroke(
		card_rect,
		ctx.border_col,
		0.0,
		RoundCorners::NONE,
		1.0,
		ctx.font.white_texel(),
	);
	frame.channels_merge();
	frame.set_cursor([start[0], end_y]);
	frame.dummy([0.0, 0.0]);
}

fn square_button(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	label: &str,
	rect: Rect,
	enabled: bool,
	primary: bool,
	ctx: &NsCtx<'_>,
) -> bool {
	let colors = if !enabled {
		[hex_rgba(0x2828_28FF); 3]
	} else if primary {
		[ctx.accent_col, hex_rgba(0x4796_E6FF), hex_rgba(0x2368_AEFF)]
	} else {
		ctx.btn_colors
	};
	let pressed = frame.button(id, rect, ctx.font.white_texel(), colors) && enabled;
	frame.rect_stroke(
		rect,
		if enabled && primary {
			ctx.accent_col
		} else {
			ctx.border_col
		},
		0.0,
		RoundCorners::NONE,
		1.0,
		ctx.font.white_texel(),
	);
	frame.label_ellipsis(
		label,
		ctx.font,
		ctx.small_font_size,
		rect,
		[0.5, 0.5],
		if enabled { ctx.text_col } else { ctx.muted_col },
	);
	pressed
}
