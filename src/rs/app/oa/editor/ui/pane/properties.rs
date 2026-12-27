//! Native Dear ImGui Properties pane for `oa edit`.
//!
//! Renders Dark Modern section cards (`Node`, `Transform`, `Camera`, `Post`,
//! `Light`, `Material` with indented nested groups), right-aligned 1/3 labels,
//! Maya-style numeric input fields (plain click to type, Ctrl+LMB drag to
//! slide) with `[R]` reset buttons, path input with `[…][R]`, and overlay HSV
//! color picker popups strictly above neighboring sections.

use std::{cell::Cell, path::Path};

use oa::{
	Error, InputEvent, InputEventKind, Key as InputKey, Result,
	render::{
		AlphaMode, CameraFilmback, DepthOfFieldFocusMode, EnvironmentLightType, Material, MaterialId,
		ScenePostConfig, StudioSkyLight, SurfaceMaterial, ToneMappingMode,
	},
	ui::imgui::{
		ColorEditFlags, Context, Display, Font, Key as WidgetKey, MouseCursor, Rect, RoundCorners,
		SelectableFlags, SliderFlags, Style, TextFieldStyle, hex_rgba,
	},
	ui::{FileDialogKind, PixelRect, Ui, UiCursor},
	vlm::{RotationOrder, Vec3},
};

use crate::editor::{
	controller::{
		EditorState, JournalKind, JournalValue, ModelSelection, VIEWPORT_ROWS, ViewportEntry,
		node_icon, node_label,
	},
	graph::types::{AttrKind, AttrValue, plug_label},
	tool::DofPickerTool,
	ui::widget::tone_curve::ToneCurve,
};
use oa::{
	ui::imgui::{BakedFont, WidgetTextInput, mouse_button},
	viewer::viewport_mode::{
		DEFAULT_JOINT_RADIUS, EXPOSURE_EV_MAX, EXPOSURE_EV_MIN, ShadowMapResolution, StudioLighting,
		VIEWPORT_BLOOM_STRENGTH, VIEWPORT_INDIRECT_STRENGTH, VIEWPORT_SSR_STRENGTH,
		VIEWPORT_TONE_MAPPING_STRENGTH, VIEWPORT_WORLD_GI_STRENGTH,
	},
};

pub(in crate::editor) struct ImguiProperties {
	context: Context,
	font: Option<BakedFont>,
	rect: PixelRect,
	owns_press: bool,
	pending_paste_id: u32,
	text_input: WidgetTextInput,
	tone_curve: ToneCurve,
	stage_error: Option<String>,
	/// Active inspector tab: `scene:transform`, `scene:material`, or
	/// `graph:{id}` (Maya's attribute-editor tab strip).
	active_tab: String,
	/// Last-seen selections — a change activates that source's tab so the
	/// pane follows whatever the user last clicked (viewport vs node graph).
	last_scene_sel: ModelSelection,
	last_graph_sel: Vec<u64>,
	/// `(graph node, attr)` an open file dialog should write back — set by
	/// a texture node's `file` row `[…]` button.
	pending_file_attr: Option<(u64, String)>,
}

impl ImguiProperties {
	pub(in crate::editor) fn new() -> Self {
		Self {
			context: Context::new("Properties"),
			font: None,
			rect: PixelRect::default(),
			owns_press: false,
			pending_paste_id: 0,
			text_input: WidgetTextInput::default(),
			tone_curve: ToneCurve::default(),
			stage_error: None,
			active_tab: String::new(),
			last_scene_sel: ModelSelection::default(),
			last_graph_sel: Vec::new(),
			pending_file_attr: None,
		}
	}

	pub(in crate::editor) fn owns_press(&self) -> bool {
		self.owns_press || self.context.has_open_popup()
	}

	pub(in crate::editor) fn blur(&mut self) {
		self.text_input.blur(&mut self.context);
		self.owns_press = false;
		self.pending_paste_id = 0;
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
					self.context.pointer_position(pos);
					if btn == oa::ui::imgui::MouseButton::Left {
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
					self.text_input.sync_modifiers(&mut self.context, event);
					self.context.pointer_position(pos);
					self.context.mouse_button(btn, false);
					if btn == oa::ui::imgui::MouseButton::Left {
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

	pub(in crate::editor) fn take_clipboard_read(&mut self) -> bool {
		self.context.take_clipboard_read()
	}

	pub(in crate::editor) fn provide_clipboard(&mut self, text: String) {
		self.context.provide_clipboard(text);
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
		let font_owner = ui.imgui_font(&mut self.font, font_size)?;
		let font = font_owner.font();
		let style = Style::dark_modern().scaled(scale);
		self.context.set_font_size(font_size);
		self.context.set_style(style.clone());
		let pad = (4.0 * scale).round();
		self
			.context
			.set_scrollbar_style(Some(oa::ui::imgui::ScrollbarStyle {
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
		// Pane background matching Dark Modern #1F1F1F.
		frame.filled_rect(clip, font.white_texel(), style.colors.window_bg);

		let row_h = (22.0 * scale).round().max(font_size + 6.0);
		let indent = (3.0 * scale).round();
		let card_pad = (3.0 * scale).round();
		let body_bg = hex_rgba(0x2323_23FF);
		let sep_col = style.colors.separator;

		let pending_paste_id = Cell::new(self.pending_paste_id);
		let ctx = RowCtx {
			font,
			font_size,
			row_h,
			gap: (4.0 * scale).round(),
			scale,
			indent,
			card_pad,
			body_bg,
			sep_col,
			text_col: style.colors.text,
			rounding: style.frame_rounding,
			border_col: style.colors.border,
			btn_colors: [
				style.colors.button,
				style.colors.button_hovered,
				style.colors.button_active,
			],
			row_drawn: Cell::new(false),
			pending_paste_id: &pending_paste_id,
		};

		let merging = self.owns_press;
		if !merging && !shared.viewport_owns_press() {
			shared.end_edit_merge();
		}

		// ── Inspector tabs (Maya's attribute-editor strip) ────────────
		// Scene selection → Transform (+Material when every selected node
		// carries one); node-editor selection → one tab per graph node.
		let selection = shared.selected.clone();
		let mut graph_sel = shared.imgui_node_editor.borrow().graph_selection();
		graph_sel.sort_unstable();
		let mut tabs: Vec<(String, String)> = Vec::new();
		if !selection.nodes.is_empty() {
			tabs.push(("scene:transform".to_owned(), "Transform".to_owned()));
			if common_node_tabs(shared, &selection.nodes).1 {
				// One shared material → the tab is its name; when that material
				// has a surfacematerial node in the doc the tab IS its graph
				// inspector (same `graph:` id — no duplicate tab). Mixed
				// materials or no doc node fall back to the material card.
				match selection_shared_material(shared, &selection.nodes) {
					Some((mat_id, name)) => {
						let gid = {
							let ne = shared.imgui_node_editor.borrow();
							ne.doc()
								.nodes
								.iter()
								.find(|n| {
									n.type_name == "surfacematerial"
										&& matches!(n.attrs.get("material_id"), Some(AttrValue::I(m)) if *m == mat_id.0 as i64)
								})
								.map(|n| n.id)
						};
						match gid {
							Some(id) => tabs.push((format!("graph:{id}"), name)),
							None => tabs.push(("scene:material".to_owned(), name)),
						}
					}
					None => tabs.push(("scene:material".to_owned(), "Material".to_owned())),
				}
			}
		}
		{
			let ne = shared.imgui_node_editor.borrow();
			for &id in &graph_sel {
				let tab_id = format!("graph:{id}");
				if let Some(n) = ne.doc().find_node(id)
					&& !n.hidden
					&& !tabs.iter().any(|(t, _)| *t == tab_id)
				{
					tabs.push((tab_id, n.display_name.clone()));
				}
			}
		}
		// Follow the most recently changed selection source.
		let scene_changed = self.last_scene_sel != selection;
		let graph_changed = self.last_graph_sel != graph_sel;
		if graph_changed && !graph_sel.is_empty() {
			self.active_tab = format!("graph:{}", graph_sel[0]);
		} else if scene_changed && !selection.nodes.is_empty() {
			self.active_tab = "scene:transform".to_owned();
		}
		if tabs.iter().all(|(id, _)| *id != self.active_tab) {
			self.active_tab = tabs.first().map(|t| t.0.clone()).unwrap_or_default();
		}
		self.last_scene_sel = selection.clone();
		self.last_graph_sel = graph_sel;

		let scroll_w = (clip.width() - pad * 2.0).max(1.0);
		let tab_h = if tabs.is_empty() { 0.0 } else { row_h };
		let scroll_h = (clip.height() - pad * 2.0 - tab_h).max(1.0);
		let scroll_origin = [clip.min()[0] + pad, clip.min()[1] + pad + tab_h];
		// Tab buttons — same flat-button vocabulary as the pane toolbars.
		if tab_h > 0.0 {
			let white = font.white_texel();
			let tab_colors = [
				style.colors.button,
				style.colors.button_hovered,
				style.colors.button_active,
			];
			let tab_on = [
				style.colors.button_active,
				style.colors.slider_grab_active,
				style.colors.button_active,
			];
			let mut tx = scroll_origin[0];
			let ty = clip.min()[1] + pad;
			for (id, label) in &tabs {
				let w = label.chars().count() as f32 * font_size * 0.55 + 16.0 * scale;
				let rect = Rect::new([tx, ty], [tx + w, ty + tab_h]);
				tx += w + 2.0 * scale;
				let on = self.active_tab == *id;
				let pressed = frame.button(
					&format!("{id}##prop-tab"),
					rect,
					white,
					if on { tab_on } else { tab_colors },
				);
				frame.label(label, font, font_size, rect, [0.5; 2], style.colors.text);
				if pressed {
					self.active_tab = id.clone();
				}
			}
		}
		frame.set_cursor(scroll_origin);
		frame.with_child("##properties_scroll", [scroll_w, scroll_h], |frame| {
			frame.set_layout(scroll_origin, [4.0 * scale, 3.0 * scale]);
			self.stage_error = None;
			if let Some(id) = self
				.active_tab
				.strip_prefix("graph:")
				.and_then(|s| s.parse::<u64>().ok())
			{
				draw_graph_node_inspector(frame, shared, ui, id, &mut self.pending_file_attr, &ctx);
			} else if self.active_tab == "scene:material" && !selection.nodes.is_empty() {
				let nodes = &selection.nodes;
				let drawn = if nodes.len() == 1 {
					draw_node_inspector(frame, shared, nodes[0], merging, &ctx, SceneTab::Material)
				} else {
					draw_multi_node_inspector(frame, shared, nodes, merging, &ctx, SceneTab::Material)
				};
				self.stage_error = drawn.err().map(|error| error.to_string());
			// A heterogeneous sweep (persp + nodes, env + nodes, …) shows the
			// Node section only — the common inspector for the covered kinds.
			} else if !selection.nodes.is_empty() {
				let nodes = &selection.nodes;
				let drawn = if nodes.len() == 1 && selection.viewport.is_empty() {
					draw_node_inspector(frame, shared, nodes[0], merging, &ctx, SceneTab::Transform)
				} else {
					draw_multi_node_inspector(frame, shared, nodes, merging, &ctx, SceneTab::Transform)
				};
				self.stage_error = drawn.err().map(|error| error.to_string());
				if let Some(error) = &self.stage_error {
					let width = frame.content_region_avail()[0].max(1.0);
					frame.text_wrapped(error, ctx.font, ctx.font_size, width, ctx.text_col);
				}
			} else if tabs.is_empty() {
				match selection.viewport.last() {
					Some(ViewportEntry::Camera) => {
						draw_camera_inspector(frame, shared, merging, &ctx);
					}
					Some(ViewportEntry::Studio) => {
						draw_environment_inspector(frame, shared, ui, merging, &ctx);
					}
					Some(ViewportEntry::Renderer) => {
						draw_renderer_inspector(frame, shared, &mut self.tone_curve, merging, &ctx);
					}
					None => {}
				}
			}
		});

		let requested_cursor = frame.mouse_cursor();
		ui.draw_imgui(frame, |id| font_owner.resolve(id))?;
		if requested_cursor == MouseCursor::ResizeEW {
			ui.set_cursor(UiCursor::ResizeHorizontal);
		}
		self.pending_paste_id = pending_paste_id.get();
		self.text_input.finish_frame(&self.context, ui, scale);
		Ok(())
	}
}

struct RowCtx<'a> {
	font: &'a Font,
	font_size: f32,
	row_h: f32,
	gap: f32,
	scale: f32,
	indent: f32,
	card_pad: f32,
	body_bg: u32,
	sep_col: u32,
	text_col: u32,
	rounding: f32,
	border_col: u32,
	btn_colors: [u32; 3],
	/// Tracks whether a `property_row` was already emitted in the active section card
	/// so horizontal separators are drawn strictly between consecutive rows (never
	/// below the last row).
	row_drawn: Cell<bool>,
	/// Widget ID awaiting a deferred OS clipboard paste on the next frame.
	pending_paste_id: &'a Cell<u32>,
}

/// Slightly rounded section card with narrower indented rounded body drawn
/// strictly behind its rows via `channels_split(2)`.
fn section_card(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	title: &str,
	default_open: bool,
	ctx: &RowCtx<'_>,
	body: impl FnOnce(&mut oa::ui::imgui::Frame<'_>),
) {
	section_card_reset(frame, id, title, default_open, ctx, None::<fn()>, body);
}

fn section_card_reset(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	title: &str,
	default_open: bool,
	ctx: &RowCtx<'_>,
	on_reset: Option<impl FnOnce()>,
	body: impl FnOnce(&mut oa::ui::imgui::Frame<'_>),
) {
	let open = frame.collapsing_header(
		&format!("{title}##{id}"),
		default_open,
		ctx.font,
		ctx.font_size,
	);
	if let Some(reset) = on_reset {
		let mut do_reset = false;
		frame.with_popup_context_item(
			&format!("##ctx_{id}"),
			[130.0 * ctx.scale, ctx.row_h + 12.0 * ctx.scale],
			ctx.font,
			|frame| {
				if frame.menu_item("Reset Section", "", false, true, ctx.font, ctx.font_size) {
					do_reset = true;
				}
			},
		);
		if do_reset {
			reset();
		}
	}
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
	frame.rect_filled_rounded(
		card_rect,
		ctx.body_bg,
		ctx.rounding,
		RoundCorners::ALL,
		ctx.font.white_texel(),
	);
	frame.rect_stroke(
		card_rect,
		ctx.border_col,
		ctx.rounding,
		RoundCorners::ALL,
		1.0,
		ctx.font.white_texel(),
	);
	frame.channels_merge();
	frame.set_cursor([start[0], end_y]);
	frame.dummy([0.0, 0.0]);
}

/// Lay out one property row: right-aligned 1/3 label, 2/3 value rect, and a
/// subtle 1px horizontal separator between consecutive rows. Returns the full
/// row rectangle for right-click context menus.
fn property_row(
	frame: &mut oa::ui::imgui::Frame<'_>,
	label: &str,
	ctx: &RowCtx<'_>,
	draw_value: impl FnOnce(&mut oa::ui::imgui::Frame<'_>, Rect),
) -> Rect {
	property_row_layout(frame, label, ctx, false, draw_value)
}

fn property_row_layout(
	frame: &mut oa::ui::imgui::Frame<'_>,
	label: &str,
	ctx: &RowCtx<'_>,
	stacked: bool,
	draw_value: impl FnOnce(&mut oa::ui::imgui::Frame<'_>, Rect),
) -> Rect {
	let avail_w = frame.content_region_avail()[0].max(40.0);
	let row_rect = frame.item_rect([avail_w, if stacked { ctx.row_h * 2.0 } else { ctx.row_h }]);
	if ctx.row_drawn.replace(true) {
		let sep_y = row_rect.min()[1] - (2.0 * ctx.scale).round().max(1.0);
		frame.filled_rect(
			Rect::new([row_rect.min()[0], sep_y], [row_rect.max()[0], sep_y + 1.0]),
			ctx.font.white_texel(),
			ctx.sep_col,
		);
	}
	let label_w = if stacked {
		avail_w - (ctx.row_h * 0.9).round()
	} else {
		(avail_w / 3.0).trunc()
	};
	let gap = (6.0 * ctx.scale).round();
	let label_rect = Rect::new(
		row_rect.min(),
		[
			(row_rect.min()[0] + label_w - gap).max(row_rect.min()[0]),
			row_rect.min()[1] + ctx.row_h,
		],
	);
	if !label.is_empty() {
		frame.label_ellipsis(
			label,
			ctx.font,
			ctx.font_size,
			label_rect,
			[if stacked { 0.0 } else { 1.0 }, 0.5],
			ctx.text_col,
		);
	}
	let value_min = if stacked {
		[row_rect.min()[0], row_rect.min()[1] + ctx.row_h]
	} else {
		[row_rect.min()[0] + label_w, row_rect.min()[1]]
	};
	let value_rect = Rect::new(value_min, row_rect.max());
	let saved_cursor = frame.cursor();
	frame.set_cursor(value_rect.min());
	draw_value(frame, value_rect);
	frame.set_cursor(saved_cursor);
	row_rect
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PropCtxAction {
	None,
	Copy,
	Paste,
	Reset,
}

fn property_context_menu(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	row_rect: Rect,
	can_paste: bool,
	can_reset: bool,
	ctx: &RowCtx<'_>,
) -> PropCtxAction {
	let items = 1 + usize::from(can_paste) + usize::from(can_reset);
	let popup_h = (ctx.row_h * items as f32) + (12.0 * ctx.scale).round();
	let popup_w = (140.0 * ctx.scale).round();
	let mut action = PropCtxAction::None;
	frame.with_popup_context_rect(
		&format!("##prop_ctx_{id}"),
		row_rect,
		[popup_w, popup_h],
		ctx.font,
		|frame| {
			if frame.menu_item("Copy Value", "", false, true, ctx.font, ctx.font_size) {
				action = PropCtxAction::Copy;
			}
			if can_paste && frame.menu_item("Paste Value", "", false, true, ctx.font, ctx.font_size) {
				action = PropCtxAction::Paste;
			}
			if can_reset && frame.menu_item("Reset to Default", "", false, true, ctx.font, ctx.font_size)
			{
				action = PropCtxAction::Reset;
			}
		},
	);
	action
}

pub(in crate::editor) fn format_scalar(value: f32) -> String {
	format!("{value:.6}")
}

pub(in crate::editor) fn parse_scalar(text: &str) -> Option<f32> {
	text.trim().parse::<f32>().ok().filter(|v| v.is_finite())
}

pub(in crate::editor) fn format_vec(values: &[f32]) -> String {
	values
		.iter()
		.map(|v| format!("{v:.6}"))
		.collect::<Vec<_>>()
		.join(", ")
}

pub(in crate::editor) fn parse_vec(text: &str, expected: usize) -> Option<Vec<f32>> {
	let parts: Vec<f32> = text
		.split(|c: char| c == ',' || c.is_whitespace())
		.filter(|s| !s.is_empty())
		.map(|s| s.parse::<f32>().ok().filter(|v| v.is_finite()))
		.collect::<Option<Vec<f32>>>()?;
	if parts.len() == expected {
		Some(parts)
	} else {
		None
	}
}

pub(in crate::editor) fn parse_color3(text: &str) -> Option<[f32; 3]> {
	let trimmed = text.trim();
	if let Some(hex) = trimmed
		.strip_prefix('#')
		.or_else(|| trimmed.strip_prefix("0x"))
		&& (hex.len() == 6 || hex.len() == 8)
		&& let (Ok(r), Ok(g), Ok(b)) = (
			u8::from_str_radix(&hex[0..2], 16),
			u8::from_str_radix(&hex[2..4], 16),
			u8::from_str_radix(&hex[4..6], 16),
		) {
		return Some([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]);
	}
	let vals = parse_vec(trimmed, 3)?;
	Some([
		vals[0].clamp(0.0, 1.0),
		vals[1].clamp(0.0, 1.0),
		vals[2].clamp(0.0, 1.0),
	])
}

fn small_button(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	glyph: &str,
	rect: Rect,
	repeat: bool,
	ctx: &RowCtx<'_>,
) -> bool {
	let button = |frame: &mut oa::ui::imgui::Frame<'_>| {
		frame.button(id, rect, ctx.font.white_texel(), ctx.btn_colors)
	};
	let pressed = if repeat {
		frame.with_button_repeat(button)
	} else {
		button(frame)
	};
	frame.label(
		glyph,
		ctx.font,
		ctx.font_size,
		rect,
		[0.5, 0.5],
		ctx.text_col,
	);
	pressed
}

/// Optional trailing affix on scalar/color rows — the DoF focus picker, or
/// a `[T]` texture-feed toggle that highlights while an `image` node drives
/// the pin (Unreal's texture×factor convention).
enum RowAffix<'a> {
	Picker(&'a mut DofPickerTool),
	Tex { wired: bool, pressed: &'a mut bool },
}

/// The `[T]` texture-feed toggle — blue while wired.
fn tex_affix_button(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	rect: Rect,
	wired: bool,
	ctx: &RowCtx<'_>,
) -> bool {
	let blue = hex_rgba(0x5080DCFF);
	let colors = if wired { [blue; 3] } else { ctx.btn_colors };
	let pressed = frame.button(&format!("{id}##tex"), rect, ctx.font.white_texel(), colors);
	frame.set_item_tooltip(
		if wired {
			"Unplug the texture feed"
		} else {
			"Plug a texture feed (factor × texture)"
		},
		ctx.font,
		ctx.font_size,
	);
	let glyph_col = if wired {
		hex_rgba(0xFFFF_FFFF)
	} else {
		ctx.text_col
	};
	frame.label("T", ctx.font, ctx.font_size, rect, [0.5, 0.5], glyph_col);
	pressed
}

/// Bounded numeric input field with Maya-style Ctrl+LMB virtual sliding and
/// `[-][+][R]` step/reset affixes.
#[allow(clippy::too_many_arguments)]
fn scalar_row(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	label: &str,
	value: &mut f32,
	min: f32,
	max: f32,
	default: f32,
	ctx: &RowCtx<'_>,
) -> bool {
	scalar_row_flags(
		frame,
		id,
		label,
		value,
		min,
		max,
		default,
		ctx,
		SliderFlags::NONE,
		None,
	)
}

/// [`scalar_row`] that prefixes the readout with an explicit `+`/`-` sign
/// (camera-style EV compensation convention).
#[allow(clippy::too_many_arguments)]
fn scalar_row_signed(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	label: &str,
	value: &mut f32,
	min: f32,
	max: f32,
	default: f32,
	ctx: &RowCtx<'_>,
) -> bool {
	scalar_row_flags(
		frame,
		id,
		label,
		value,
		min,
		max,
		default,
		ctx,
		SliderFlags::SHOW_SIGN,
		None,
	)
}

#[allow(clippy::too_many_arguments)]
fn scalar_row_flags(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	label: &str,
	value: &mut f32,
	min: f32,
	max: f32,
	default: f32,
	ctx: &RowCtx<'_>,
	extra_flags: SliderFlags,
	affix: Option<RowAffix>,
) -> bool {
	let mut edited = false;
	let row_id = frame.id(id);
	if ctx.pending_paste_id.get() == row_id {
		ctx.pending_paste_id.set(0);
		if let Some(parsed) = parse_scalar(frame.clipboard_text()) {
			*value = parsed.clamp(min, max);
			edited = true;
		}
	}
	let btn_w = (ctx.row_h * 0.9).round();
	let gap = ctx.gap;
	let has_picker = matches!(&affix, Some(RowAffix::Picker(_)));
	let has_tex = matches!(&affix, Some(RowAffix::Tex { .. }));
	let avail = frame.content_region_avail()[0].max(40.0);
	let stacked =
		affix.is_some() && avail - (avail / 3.0).trunc() < 4.0 * (btn_w + gap) + 56.0 * ctx.scale;
	let row_rect = property_row_layout(frame, label, ctx, stacked, |frame, vrect| {
		// `[T]` sits rightmost (`[-][+][R][T]`); the picker keeps its slot
		// left of `R`.
		let tex_x = vrect.max()[0] - btn_w;
		let reset_x = if has_tex {
			tex_x - gap - btn_w
		} else {
			vrect.max()[0] - btn_w
		};
		let pick_x = reset_x - gap - btn_w;
		let plus_x = if has_picker { pick_x } else { reset_x } - gap - btn_w;
		let minus_x = plus_x - gap - btn_w;
		let min_field = if affix.is_some() { 1.0 } else { 24.0 };
		let field_max_x = (minus_x - gap).max(vrect.min()[0] + min_field);
		let field_rect = Rect::new(vrect.min(), [field_max_x, vrect.max()[1]]);
		let before_val = *value;
		if frame.input_f32_ctrl_drag_in_rect(
			row_id,
			field_rect,
			value,
			0.0,
			min,
			max,
			3,
			SliderFlags::ALWAYS_CLAMP.or(extra_flags),
			ctx.font,
			ctx.font_size,
		) || *value != before_val
		{
			edited = true;
		}
		let step = (max - min) * 0.01;
		let minus_rect = Rect::new([minus_x, vrect.min()[1]], [minus_x + btn_w, vrect.max()[1]]);
		let plus_rect = Rect::new([plus_x, vrect.min()[1]], [plus_x + btn_w, vrect.max()[1]]);
		let reset_rect = Rect::new([reset_x, vrect.min()[1]], [reset_x + btn_w, vrect.max()[1]]);
		if small_button(frame, &format!("{id}##minus"), "-", minus_rect, true, ctx) {
			*value = (*value - step).clamp(min, max);
			edited = true;
		}
		if small_button(frame, &format!("{id}##plus"), "+", plus_rect, true, ctx) {
			*value = (*value + step).clamp(min, max);
			edited = true;
		}
		if small_button(frame, &format!("{id}##reset"), "R", reset_rect, false, ctx) {
			*value = default;
			edited = true;
		}
		match affix {
			Some(RowAffix::Picker(picker)) => {
				let rect = Rect::new([pick_x, vrect.min()[1]], [pick_x + btn_w, vrect.max()[1]]);
				let colors = if picker.is_armed() {
					[ctx.btn_colors[2]; 3]
				} else {
					ctx.btn_colors
				};
				if frame.button(&format!("{id}##pick"), rect, ctx.font.white_texel(), colors) {
					picker.toggle();
				}
				frame.set_item_tooltip("Pick focus in the viewport", ctx.font, ctx.font_size);
				frame.label("P", ctx.font, ctx.font_size, rect, [0.5; 2], ctx.text_col);
			}
			Some(RowAffix::Tex { wired, pressed }) => {
				let rect = Rect::new([tex_x, vrect.min()[1]], vrect.max());
				if tex_affix_button(frame, id, rect, wired, ctx) {
					*pressed = true;
				}
			}
			None => {}
		}
	});
	match property_context_menu(frame, id, row_rect, true, true, ctx) {
		PropCtxAction::Copy => frame.set_clipboard_text(format_scalar(*value)),
		PropCtxAction::Paste => {
			ctx.pending_paste_id.set(row_id);
			frame.request_clipboard_read();
		}
		PropCtxAction::Reset => {
			*value = default;
			edited = true;
		}
		PropCtxAction::None => {}
	}
	edited
}

/// Unbounded non-negative numeric input field with Maya-style Ctrl+LMB virtual
/// sliding and a `[R]` reset affix (used for physical distances and HDR
/// emission scale).
#[allow(clippy::too_many_arguments)]
fn drag_scalar_row(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	label: &str,
	value: &mut f32,
	speed: f32,
	min: f32,
	default: f32,
	ctx: &RowCtx<'_>,
) -> bool {
	drag_scalar_row_affix(frame, id, label, value, speed, min, default, ctx, None)
}

/// `drag_scalar_row` with an optional trailing [`RowAffix`] (`[T]`).
#[allow(clippy::too_many_arguments)]
fn drag_scalar_row_affix(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	label: &str,
	value: &mut f32,
	speed: f32,
	min: f32,
	default: f32,
	ctx: &RowCtx<'_>,
	affix: Option<RowAffix>,
) -> bool {
	let mut edited = false;
	let row_id = frame.id(id);
	if ctx.pending_paste_id.get() == row_id {
		ctx.pending_paste_id.set(0);
		if let Some(parsed) = parse_scalar(frame.clipboard_text()) {
			*value = parsed.max(min);
			edited = true;
		}
	}
	let row_rect = property_row(frame, label, ctx, |frame, vrect| {
		let btn_w = (ctx.row_h * 0.9).round();
		let gap = ctx.gap;
		let has_tex = matches!(&affix, Some(RowAffix::Tex { .. }));
		let tex_x = vrect.max()[0] - btn_w;
		let reset_x = if has_tex {
			tex_x - gap - btn_w
		} else {
			vrect.max()[0] - btn_w
		};
		let field_max_x = (reset_x - gap).max(vrect.min()[0] + 36.0);
		let field_rect = Rect::new(vrect.min(), [field_max_x, vrect.max()[1]]);
		let before_val = *value;
		if frame.input_f32_ctrl_drag_in_rect(
			row_id,
			field_rect,
			value,
			speed,
			0.0,
			0.0,
			3,
			SliderFlags::NONE,
			ctx.font,
			ctx.font_size,
		) || *value != before_val
		{
			*value = value.max(min);
			edited = true;
		}
		let reset_rect = Rect::new([reset_x, vrect.min()[1]], [reset_x + btn_w, vrect.max()[1]]);
		if small_button(frame, &format!("{id}##reset"), "R", reset_rect, false, ctx) {
			*value = default;
			edited = true;
		}
		if let Some(RowAffix::Tex { wired, pressed }) = affix {
			let rect = Rect::new([tex_x, vrect.min()[1]], vrect.max());
			if tex_affix_button(frame, id, rect, wired, ctx) {
				*pressed = true;
			}
		}
	});
	match property_context_menu(frame, id, row_rect, true, true, ctx) {
		PropCtxAction::Copy => frame.set_clipboard_text(format_scalar(*value)),
		PropCtxAction::Paste => {
			ctx.pending_paste_id.set(row_id);
			frame.request_clipboard_read();
		}
		PropCtxAction::Reset => {
			*value = default;
			edited = true;
		}
		PropCtxAction::None => {}
	}
	edited
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VecEdit {
	None,
	Changed,
	Reset,
}

#[allow(clippy::too_many_arguments)]
fn vec_row_ex(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	label: &str,
	channels: &mut [f32],
	speed: f32,
	defaults: &[f32],
	ctx: &RowCtx<'_>,
) -> VecEdit {
	let mut edit = VecEdit::None;
	let row_id = frame.id(id);
	if ctx.pending_paste_id.get() == row_id {
		ctx.pending_paste_id.set(0);
		if let Some(vals) = parse_vec(frame.clipboard_text(), channels.len()) {
			channels.copy_from_slice(&vals);
			edit = VecEdit::Changed;
		}
	}
	let btn_w = (ctx.row_h * 0.9).round();
	let gap = ctx.gap;
	let n = channels.len();
	let avail = frame.content_region_avail()[0].max(40.0);
	// Keep the breakpoint in logical pixels so font strike rounding at fractional DPI
	// does not change the layout of an otherwise unchanged pane.
	let min_field_w = 48.0 * ctx.scale;
	let stacked = avail - (avail / 3.0).trunc() < n as f32 * (min_field_w + gap) + btn_w;
	let row_rect = property_row_layout(frame, label, ctx, stacked, |frame, vrect| {
		let reset_x = vrect.max()[0] - btn_w;
		let field_w = if stacked {
			vrect.width()
		} else {
			(reset_x - gap - vrect.min()[0]).max(0.0)
		};
		if n > 0 {
			let usable = (field_w - gap * (n.saturating_sub(1)) as f32).max(n as f32);
			let before_channels = channels.to_vec();
			let mut any_changed = false;
			frame.with_id(id, |frame| {
				for (idx, val) in channels.iter_mut().enumerate() {
					let x0 = vrect.min()[0] + (usable * idx as f32 / n as f32).round() + gap * idx as f32;
					let x1 = if idx + 1 == n {
						vrect.min()[0] + field_w
					} else {
						vrect.min()[0] + (usable * (idx + 1) as f32 / n as f32).round() + gap * idx as f32
					};
					let comp_rect = Rect::new([x0, vrect.min()[1]], [x1.max(x0 + 1.0), vrect.max()[1]]);
					let comp_id = frame.id(&format!("##c{idx}"));
					if frame.input_f32_ctrl_drag_in_rect(
						comp_id,
						comp_rect,
						val,
						speed,
						0.0,
						0.0,
						3,
						SliderFlags::NONE,
						ctx.font,
						ctx.font_size,
					) {
						any_changed = true;
					}
				}
			});
			if any_changed || channels != before_channels.as_slice() {
				edit = VecEdit::Changed;
			}
		}
		let reset_y = if stacked {
			vrect.min()[1] - ctx.row_h
		} else {
			vrect.min()[1]
		};
		let reset_rect = Rect::new([reset_x, reset_y], [vrect.max()[0], reset_y + ctx.row_h]);
		if small_button(frame, &format!("{id}##reset"), "R", reset_rect, false, ctx)
			&& defaults.len() == channels.len()
		{
			channels.copy_from_slice(defaults);
			edit = VecEdit::Reset;
		}
	});
	match property_context_menu(
		frame,
		id,
		row_rect,
		true,
		defaults.len() == channels.len(),
		ctx,
	) {
		PropCtxAction::Copy => frame.set_clipboard_text(format_vec(channels)),
		PropCtxAction::Paste => {
			ctx.pending_paste_id.set(row_id);
			frame.request_clipboard_read();
		}
		PropCtxAction::Reset if defaults.len() == channels.len() => {
			channels.copy_from_slice(defaults);
			edit = VecEdit::Reset;
		}
		PropCtxAction::Reset | PropCtxAction::None => {}
	}
	edit
}

#[allow(clippy::too_many_arguments)]
fn vec_row(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	label: &str,
	channels: &mut [f32],
	speed: f32,
	defaults: &[f32],
	ctx: &RowCtx<'_>,
) -> bool {
	vec_row_ex(frame, id, label, channels, speed, defaults, ctx) != VecEdit::None
}

fn color_row(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	label: &str,
	rgb: &mut [f32; 3],
	default: [f32; 3],
	ctx: &RowCtx<'_>,
) -> bool {
	color_row_affix(frame, id, label, rgb, default, ctx, None)
}

/// `color_row` with an optional trailing [`RowAffix`] (`[T]`).
fn color_row_affix(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	label: &str,
	rgb: &mut [f32; 3],
	default: [f32; 3],
	ctx: &RowCtx<'_>,
	affix: Option<RowAffix>,
) -> bool {
	let mut edited = false;
	let row_id = frame.id(id);
	if ctx.pending_paste_id.get() == row_id {
		ctx.pending_paste_id.set(0);
		if let Some(parsed) = parse_color3(frame.clipboard_text()) {
			*rgb = parsed;
			edited = true;
		}
	}
	let row_rect = property_row(frame, label, ctx, |frame, vrect| {
		let btn_w = (ctx.row_h * 0.9).round();
		let gap = ctx.gap;
		let has_tex = matches!(&affix, Some(RowAffix::Tex { .. }));
		let tex_x = vrect.max()[0] - btn_w;
		let reset_x = if has_tex {
			tex_x - gap - btn_w
		} else {
			vrect.max()[0] - btn_w
		};
		let field_w = (reset_x - gap - vrect.min()[0]).max(36.0);
		frame.set_next_item_width(field_w);
		if frame.color_edit3(
			&format!("##{id}"),
			rgb,
			ColorEditFlags::NO_LABEL,
			ctx.font,
			ctx.font_size,
		) {
			edited = true;
		}
		let reset_rect = Rect::new([reset_x, vrect.min()[1]], [reset_x + btn_w, vrect.max()[1]]);
		if small_button(frame, &format!("{id}##reset"), "R", reset_rect, false, ctx) {
			*rgb = default;
			edited = true;
		}
		if let Some(RowAffix::Tex { wired, pressed }) = affix {
			let rect = Rect::new([tex_x, vrect.min()[1]], vrect.max());
			if tex_affix_button(frame, id, rect, wired, ctx) {
				*pressed = true;
			}
		}
	});
	match property_context_menu(frame, id, row_rect, true, true, ctx) {
		PropCtxAction::Copy => frame.set_clipboard_text(format_vec(rgb)),
		PropCtxAction::Paste => {
			ctx.pending_paste_id.set(row_id);
			frame.request_clipboard_read();
		}
		PropCtxAction::Reset => {
			*rgb = default;
			edited = true;
		}
		PropCtxAction::None => {}
	}
	edited
}

fn text_ro_row(frame: &mut oa::ui::imgui::Frame<'_>, label: &str, value: &str, ctx: &RowCtx<'_>) {
	let row_rect = property_row(frame, label, ctx, |frame, vrect| {
		frame.label_ellipsis(
			value,
			ctx.font,
			ctx.font_size,
			vrect,
			[0.0, 0.5],
			ctx.text_col,
		);
	});
	if property_context_menu(frame, label, row_rect, false, false, ctx) == PropCtxAction::Copy {
		frame.set_clipboard_text(value.to_owned());
	}
}

/// Which scene inspector the active tab draws (Maya's per-node tabs).
#[derive(Clone, Copy, PartialEq, Eq)]
enum SceneTab {
	Transform,
	Material,
}

fn draw_node_inspector(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,
	index: usize,
	merging: bool,
	ctx: &RowCtx<'_>,
	tab: SceneTab,
) -> Result<()> {
	let node = &shared.view.asset.scene().nodes[index];
	let node_id = node.id;
	let is_container = shared.is_stage_container(index);
	let usd_path = shared.stage_path_for_node(index);
	let writable_path = usd_path.clone().filter(|_| shared.level_stage.is_some());
	let name = node_label(node, index);
	let namespace_label = oa::render::display_namespace(oa::render::split_namespace(&node.name).0);
	let joint_ref = shared.view.asset.animation().joint_for_node(node_id);
	let owning_skel = shared
		.view
		.asset
		.animation()
		.skeleton_for_node(shared.view.asset.scene(), index);
	let kind = if joint_ref.is_some() {
		"joint"
	} else {
		node_icon(
			node,
			shared.rows[index].has_children,
			shared.view.asset.scene().stage_root == Some(node.id),
		)
		.1
	};
	let material_id = node.material;

	if tab == SceneTab::Transform {
		section_card(frame, "node", "Node", true, ctx, |frame| {
			text_ro_row(frame, "Name", &name, ctx);
			text_ro_row(frame, "Namespace", &namespace_label, ctx);
			text_ro_row(frame, "Type", kind, ctx);
			if let Some(path) = &usd_path {
				text_ro_row(frame, "USD Path", path, ctx);
			}
		});
	}

	if tab == SceneTab::Transform
		&& let Some(skel_idx) = owning_skel
	{
		let anim = shared.view.asset.animation();
		let skel_clips: Vec<(usize, String)> = anim
			.clips_for_skeleton(skel_idx)
			.into_iter()
			.map(|ci| (ci, anim.clips[ci].name.clone()))
			.collect();
		if !skel_clips.is_empty() {
			let cur_ci = anim.skeleton_active_clip(skel_idx);
			let preview = cur_ci
				.and_then(|ci| anim.clips.get(ci).map(|c| c.name.clone()))
				.unwrap_or_else(|| "Bind / Rest Pose".to_owned());
			let mut next_clip: Option<Option<usize>> = None;
			section_card(frame, "rig_animation", "Animation", true, ctx, |frame| {
				property_row(frame, "Active Clip", ctx, |frame, vrect| {
					frame.with_combo_in_rect(
						"##prop_rig_clip",
						&preview,
						vrect,
						ctx.font,
						ctx.font_size,
						|frame| {
							for (ci, cname) in &skel_clips {
								if frame.selectable(
									&format!("{cname}##pclip_{skel_idx}_{ci}"),
									cur_ci == Some(*ci),
									SelectableFlags::NONE,
									[0.0, 0.0],
									ctx.font,
									ctx.font_size,
								) {
									next_clip = Some(Some(*ci));
								}
							}
							frame.separator(ctx.font);
							if frame.selectable(
								&format!("Bind / Rest Pose##prest_{skel_idx}"),
								cur_ci.is_none(),
								SelectableFlags::NONE,
								[0.0, 0.0],
								ctx.font,
								ctx.font_size,
							) {
								next_clip = Some(None);
							}
						},
					);
				});
			});
			if let Some(chosen) = next_clip {
				shared.view.select_skeleton_clip(skel_idx, chosen);
			}
		}
	}

	let mut node_edits = Vec::new();
	let mut vis_edit = None;
	let mut changed = false;

	if tab == SceneTab::Transform {
		section_card(frame, "transform", "Transform", true, ctx, |frame| {
			frame.with_disabled(is_container, |frame| {
				for (label, speed, which, defaults) in [
					("Translate", 0.01f32, 0u8, [0.0f32; 3]),
					("Rotate", 0.25, 1, [0.0; 3]),
					("Scale", 0.005, 2, [1.0; 3]),
					("Shear", 0.005, 3, [0.0; 3]),
				] {
					if let Some(before) = shared
						.view
						.asset
						.scene()
						.nodes
						.get(index)
						.map(|node| node.local_transform)
					{
						let mut channels = match which {
							0 => {
								let v = before.position();
								[v.x, v.y, v.z]
							}
							1 => {
								let v = before.rotation_degrees(RotationOrder::Xyz);
								[v.x, v.y, v.z]
							}
							2 => {
								let v = before.scale();
								[v.x, v.y, v.z]
							}
							_ => {
								let v = before.shear();
								[v.x, v.y, v.z]
							}
						};
						if vec_row(frame, label, label, &mut channels, speed, &defaults, ctx)
							&& let Some(node) = shared.view.asset.node_mut(index)
						{
							let v = Vec3 {
								x: channels[0],
								y: channels[1],
								z: channels[2],
							};
							match which {
								0 => node.local_transform.set_position(v),
								1 => node
									.local_transform
									.set_rotation_degrees(v, RotationOrder::Xyz),
								2 => node.local_transform.set_scale(v),
								_ => node.local_transform.set_shear(v),
							}
							node_edits.push((label.to_owned(), before, node.local_transform));
							changed = true;
						}
					}
				}
			});
			let mut visible = shared.view.asset.scene().nodes[index].visible;
			property_row(frame, "Visible", ctx, |frame, _| {
				if frame.checkbox("##node-visible", &mut visible, ctx.font, ctx.font_size) {
					shared.view.asset.set_visible(index, visible);
					vis_edit = Some(visible);
					changed = true;
				}
			});
		});
	}

	let had_tr_edits = !node_edits.is_empty() && tab == SceneTab::Transform;
	// A staged prim takes its transform edit in the level layer; the scene
	// node already carries the new local transform.
	if tab == SceneTab::Transform {
		match (&writable_path, node_edits.last()) {
			(Some(path), Some((_, _, redo))) => {
				shared.write_stage_transforms(&[(path.clone(), *redo)])?;
			}
			_ => {
				for (label, undo, redo) in node_edits {
					shared.record_edit(
						&label,
						merging,
						JournalKind::Transform(node_id),
						JournalValue::Transform(Box::new(undo)),
						JournalValue::Transform(Box::new(redo)),
					);
				}
			}
		}
		if had_tr_edits {
			shared.view.asset.sync_skeletons_from_scene();
			shared.refresh_row_bounds();
		}
	}
	if let Some(v) = vis_edit {
		shared.record_edit(
			"Visible",
			merging,
			JournalKind::Visible(node_id),
			JournalValue::Bool(!v),
			JournalValue::Bool(v),
		);
	}

	if tab == SceneTab::Transform
		&& let Some((skel_idx, joint_idx)) = joint_ref
	{
		let joint_info = shared
			.view
			.asset
			.animation()
			.skeletons
			.get(skel_idx)
			.and_then(|s| {
				let j = s.skeleton.joints().get(joint_idx as usize)?;
				let parent_name = j
					.parent
					.and_then(|p| s.skeleton.joints().get(p as usize))
					.map_or_else(|| "None (Root)".to_owned(), |p| p.name.clone());
				let world_pos = shared
					.view
					.asset
					.animation()
					.skeleton_world_matrices(skel_idx)
					.get(joint_idx as usize)
					.map(|m| [m.m[3][0], m.m[3][1], m.m[3][2]])
					.unwrap_or([0.0; 3]);
				Some((
					s.skeleton.name().to_owned(),
					j.path.clone(),
					parent_name,
					j.depth,
					j.bone_length,
					world_pos,
				))
			});
		if let Some((skel_name, path, parent_name, depth, bone_len, wp)) = joint_info {
			section_card(frame, "joint", "Joint", true, ctx, |frame| {
				text_ro_row(frame, "Skeleton", &skel_name, ctx);
				text_ro_row(frame, "Path", &path, ctx);
				text_ro_row(frame, "Parent", &parent_name, ctx);
				text_ro_row(frame, "Depth", &format!("{depth}"), ctx);
				text_ro_row(frame, "Bone Length", &format!("{bone_len:.3}"), ctx);
				text_ro_row(
					frame,
					"World Pos",
					&format!("{:.3}, {:.3}, {:.3}", wp[0], wp[1], wp[2]),
					ctx,
				);
				let mut show_axes = shared.view.show_joint_axes;
				property_row(frame, "Local Axes", ctx, |frame, _| {
					if frame.checkbox("##joint-axes", &mut show_axes, ctx.font, ctx.font_size) {
						shared.view.show_joint_axes = show_axes;
						shared.view.dirty = true;
					}
				});
				let rest_scale = shared.view.asset.animation().skeletons[skel_idx].rest_scale;
				let unit = (rest_scale * 0.008).max(1.0e-6);
				let mut radius = shared.view.asset.animation().skeletons[skel_idx]
					.joint_display_radii
					.get(joint_idx as usize)
					.copied()
					.unwrap_or(0.015)
					/ unit;
				if scalar_row(
					frame,
					"##joint-radius",
					"Radius",
					&mut radius,
					0.0,
					5.0,
					DEFAULT_JOINT_RADIUS,
					ctx,
				) && let Some(slot) = shared
					.view
					.asset
					.animation_mut()
					.skeletons
					.get_mut(skel_idx)
					.and_then(|s| s.joint_display_radii.get_mut(joint_idx as usize))
				{
					*slot = radius * unit;
					shared.view.dirty = true;
				}
			});
		}
	}

	let mut mat_edits = Vec::new();
	if tab == SceneTab::Material
		&& let Some(mat_id) = material_id
		&& let Some(material) = shared.view.asset.material_mut(mat_id)
	{
		// Same layout as the graph-node inspector: a Node card, then the
		// lobe groups as loose top-level sections.
		section_card(frame, "material", "Node", true, ctx, |frame| {
			text_ro_row(frame, "Name", &material.name, ctx);
			text_ro_row(frame, "Type", "Surface Material", ctx);
		});
		if let Material::Surface(surface) = &mut material.data {
			draw_surface_material_groups(frame, surface, &mut changed, &mut mat_edits, ctx);
		}
		for (label, undo, redo) in mat_edits {
			shared.record_edit(
				&label,
				merging,
				JournalKind::Material(mat_id),
				JournalValue::Material(Box::new(undo)),
				JournalValue::Material(Box::new(redo)),
			);
		}
	}
	shared.view.dirty |= changed;
	Ok(())
}

/// Returns `(has_transform, has_material)` describing which inspector tabs are
/// common to EVERY node in `nodes`.
pub(in crate::editor) fn common_node_tabs(shared: &EditorState, nodes: &[usize]) -> (bool, bool) {
	if nodes.is_empty() {
		return (false, false);
	}
	let scene = shared.view.asset.scene();
	let all_valid = nodes.iter().all(|&i| i < scene.nodes.len());
	if !all_valid {
		return (false, false);
	}
	let all_surface_material = nodes.iter().all(|&i| {
		scene.nodes[i].material.is_some_and(|mat_id| {
			scene
				.materials
				.iter()
				.any(|m| m.id == mat_id && matches!(m.data, Material::Surface(_)))
		})
	});
	(true, all_surface_material)
}

/// The single material shared by every selected node — `(id, name)`. `None`
/// when the selection mixes materials or carries none.
fn selection_shared_material(
	shared: &EditorState,
	nodes: &[usize],
) -> Option<(MaterialId, String)> {
	let scene = shared.view.asset.scene();
	let mut id: Option<MaterialId> = None;
	for &i in nodes {
		let mat_id = scene.nodes.get(i)?.material?;
		if let Some(prev) = id
			&& prev != mat_id
		{
			return None;
		}
		id = Some(mat_id);
	}
	let id = id?;
	let name = scene
		.materials
		.iter()
		.find(|m| m.id == id)
		.map(|m| m.name.clone())?;
	Some((id, name))
}

/// Inspector for a node-editor graph node — a `graph:{id}` tab body. Attrs
/// edit through `GraphCommand::SetAttr` on the shared document (journaled by
/// the graph's own undo); attrs with a wire on their plug are read-only —
/// the connection drives them, like Maya's connected attributes.
fn draw_graph_node_inspector(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,
	ui: &mut Ui<'_>,
	node_id: u64,
	file_target: &mut Option<(u64, String)>,
	ctx: &RowCtx<'_>,
) {
	// Clear stale file dialog target if the inspector switched to another node.
	if file_target.as_ref().is_some_and(|(nid, _)| *nid != node_id) {
		*file_target = None;
	}
	// A `[…]` browse on a `file` row resolves here.
	if file_target.is_some()
		&& let Some(path) = ui.take_file_dialog_result()
		&& let Some((nid, name)) = file_target.take()
	{
		shared
			.imgui_node_editor
			.borrow_mut()
			.set_node_attr(nid, name, AttrValue::S(path));
	}
	let (display_name, type_label, desc, attrs, wired, tex_wired, normal_feed, is_material) = {
		let ne = shared.imgui_node_editor.borrow();
		let Some(node) = ne.doc().find_node(node_id) else {
			return;
		};
		let Some(desc) = ne.node_desc(&node.type_name) else {
			return;
		};
		let wired: Vec<bool> = desc
			.attrs
			.iter()
			.map(|a| {
				ne.doc().input_wire(node_id, a.name).is_some()
					|| ne.doc().has_input_channel_wires(node_id, a.name)
			})
			.collect();
		// `image` feeds leave the attr live as the factor — the row stays
		// editable and `[T]` highlights.
		let tex_wired: Vec<bool> = desc
			.attrs
			.iter()
			.map(|a| {
				ne.doc()
					.input_wire(node_id, a.name)
					.and_then(|w| ne.doc().find_node(w.src_node))
					.is_some_and(|n| n.type_name == "image")
			})
			.collect();
		// Normal is connection-only (`normalmap` or custom vector feed).
		let normal_feed = ne
			.doc()
			.input_wire(node_id, "normal")
			.and_then(|w| ne.doc().find_node(w.src_node))
			.map(|n| (n.display_name.clone(), n.type_name == "normalmap"));
		(
			node.display_name.clone(),
			desc.display,
			desc,
			node.attrs.clone(),
			wired,
			tex_wired,
			normal_feed,
			node.type_name == "surfacematerial",
		)
	};
	section_card(frame, "gnode", "Node", true, ctx, |frame| {
		text_ro_row(frame, "Name", &display_name, ctx);
		text_ro_row(frame, "Type", type_label, ctx);
	});
	if desc.attrs.is_empty() {
		return;
	}
	let mut edits: Vec<(String, AttrValue)> = Vec::new();
	let mut toggles: Vec<(u64, String)> = Vec::new();
	// `wired`/`tex_wired` are positional over `desc.attrs`; resolve by name.
	let wire_state = |name: &str| -> (bool, bool) {
		desc
			.attrs
			.iter()
			.position(|a| a.name == name)
			.map(|i| {
				(
					wired.get(i).copied().unwrap_or(false),
					tex_wired.get(i).copied().unwrap_or(false),
				)
			})
			.unwrap_or((false, false))
	};
	// Texture nodes carry an embedded `texture` handle — with no `file`
	// value the row greys out as embedded instead of editing a dead path.
	let has_texture = matches!(attrs.get("texture"), Some(AttrValue::I(h)) if *h > 0);
	if is_material {
		// Grouped by `SurfaceMaterial` lobe, matching the Material card's
		// sections (Base … UV).
		for &(gid, title, names) in GRAPH_MATERIAL_GROUPS {
			section_card(frame, gid, title, title == "Base", ctx, |frame| {
				for &name in names {
					if name == "normal" {
						graph_normal_row(
							frame,
							node_id,
							normal_feed
								.as_ref()
								.map(|(label, is_nm)| (label.as_str(), *is_nm)),
							&mut toggles,
							ctx,
						);
						continue;
					}
					let Some(ad) = desc.attrs.iter().find(|a| a.name == name) else {
						continue;
					};
					let cur = attrs
						.get(name)
						.cloned()
						.unwrap_or_else(|| ad.default.clone());
					let (wired, tex) = wire_state(name);
					graph_attr_row(
						frame,
						ui,
						node_id,
						ad,
						&cur,
						wired,
						tex,
						has_texture,
						&mut edits,
						&mut toggles,
						file_target,
						ctx,
					);
				}
			});
		}
	} else {
		section_card(frame, "gattrs", "Attributes", true, ctx, |frame| {
			for ad in desc.attrs {
				let cur = attrs
					.get(ad.name)
					.cloned()
					.unwrap_or_else(|| ad.default.clone());
				let (wired, tex) = wire_state(ad.name);
				graph_attr_row(
					frame,
					ui,
					node_id,
					ad,
					&cur,
					wired,
					tex,
					has_texture,
					&mut edits,
					&mut toggles,
					file_target,
					ctx,
				);
			}
		});
	}
	for (name, value) in edits {
		shared
			.imgui_node_editor
			.borrow_mut()
			.set_node_attr(node_id, name, value);
	}
	for (nid, pin) in toggles {
		shared
			.imgui_node_editor
			.borrow_mut()
			.toggle_texture_feed(nid, &pin);
	}
}

/// `surfacematerial` attr sections — mirrors `draw_surface_material_groups`
/// (Base … UV) so a graph node's inspector reads like the Material card.
const GRAPH_MATERIAL_GROUPS: &[(&str, &str, &[&str])] = &[
	(
		"gmat-base",
		"Base",
		&[
			"base_color",
			"metalness",
			"specular_roughness",
			"diffuse_roughness",
			"ambient_occlusion",
		],
	),
	("gmat-normal", "Normal", &["normal", "normal_scale"]),
	(
		"gmat-specular",
		"Specular",
		&[
			"specular_IOR",
			"specular_anisotropy",
			"specular_anisotropy_rotation",
			"specular_color",
		],
	),
	(
		"gmat-transmission",
		"Transmission",
		&[
			"transmission",
			"transmission_thickness",
			"transmission_depth",
			"transmission_color",
		],
	),
	("gmat-emission", "Emission", &["emission_color", "emission"]),
	(
		"gmat-coat",
		"Coat",
		&["coat_weight", "coat_roughness", "coat_IOR", "coat_color"],
	),
	(
		"gmat-sheen",
		"Sheen",
		&["sheen_weight", "sheen_roughness", "sheen_color"],
	),
	(
		"gmat-subsurface",
		"Subsurface",
		&["subsurface_weight", "subsurface_color", "subsurface_radius"],
	),
	(
		"gmat-alpha",
		"Alpha",
		&[
			"opacity",
			"alpha_cutoff",
			"alpha_mode",
			"unlit",
			"double_sided",
		],
	),
	("gmat-uv", "UV", &["uv_scale", "uv_rotation", "uv_offset"]),
];

/// How a `surfacematerial` float pin edits, mirroring the Material card:
/// bounded lobes get `scalar_row`'s `[-][+][R]` steppers; unbounded lobes
/// (thickness, emission) get a plain drag with a floor.
#[derive(Clone, Copy)]
enum GraphFloatRow {
	Bounded(f32, f32),
	Drag(f32, f32),
}

/// Per-pin row spec for `surfacematerial`: `(pin, float_row, texable)`.
/// `texable` follows Unreal / OpenPBR material conventions — only lobes whose
/// per-pixel texture maps are physically meaningful and evaluated in the
/// surface shader get a `[T]` button (physical IORs, thresholds, scalar
/// intensities, distances, and UV transforms stay untextured).
const GRAPH_MATERIAL_ROWS: &[(&str, Option<GraphFloatRow>, bool)] = &[
	("base_color", None, true),
	("metalness", Some(GraphFloatRow::Bounded(0.0, 1.0)), true),
	(
		"specular_roughness",
		Some(GraphFloatRow::Bounded(0.0, 1.0)),
		true,
	),
	(
		"diffuse_roughness",
		Some(GraphFloatRow::Bounded(0.0, 1.0)),
		true,
	),
	(
		"ambient_occlusion",
		Some(GraphFloatRow::Bounded(0.0, 1.0)),
		true,
	),
	(
		"normal_scale",
		Some(GraphFloatRow::Bounded(0.0, 4.0)),
		false,
	),
	(
		"specular_IOR",
		Some(GraphFloatRow::Bounded(1.0, 2.5)),
		false,
	),
	(
		"specular_anisotropy",
		Some(GraphFloatRow::Bounded(0.0, 1.0)),
		true,
	),
	(
		"specular_anisotropy_rotation",
		Some(GraphFloatRow::Bounded(0.0, 1.0)),
		true,
	),
	("specular_color", None, true),
	("transmission", Some(GraphFloatRow::Bounded(0.0, 1.0)), true),
	(
		"transmission_thickness",
		Some(GraphFloatRow::Drag(0.005, 0.0)),
		true,
	),
	(
		"transmission_depth",
		Some(GraphFloatRow::Drag(0.005, 0.0)),
		false,
	),
	("transmission_color", None, false),
	("emission_color", None, true),
	("emission", Some(GraphFloatRow::Drag(0.05, 0.0)), false),
	("coat_weight", Some(GraphFloatRow::Bounded(0.0, 1.0)), true),
	(
		"coat_roughness",
		Some(GraphFloatRow::Bounded(0.0, 1.0)),
		true,
	),
	("coat_IOR", Some(GraphFloatRow::Bounded(1.0, 2.5)), false),
	("coat_color", None, true),
	("sheen_weight", Some(GraphFloatRow::Bounded(0.0, 1.0)), true),
	(
		"sheen_roughness",
		Some(GraphFloatRow::Bounded(0.0, 1.0)),
		true,
	),
	("sheen_color", None, true),
	(
		"subsurface_weight",
		Some(GraphFloatRow::Bounded(0.0, 1.0)),
		true,
	),
	("subsurface_color", None, true),
	("subsurface_radius", None, false),
	("opacity", Some(GraphFloatRow::Bounded(0.0, 1.0)), true),
	(
		"alpha_cutoff",
		Some(GraphFloatRow::Bounded(0.0, 1.0)),
		false,
	),
	("alpha_mode", None, false),
	("unlit", None, false),
	("double_sided", None, false),
	("uv_scale", None, false),
	(
		"uv_rotation",
		Some(GraphFloatRow::Bounded(
			-std::f32::consts::PI,
			std::f32::consts::PI,
		)),
		false,
	),
	("uv_offset", None, false),
];

/// Row spec for a `surfacematerial` pin (`None` when `name` isn't a
/// material pin). Row labels use the pin name (`plug_label`), never a
/// parallel label.
fn graph_material_row(name: &str) -> Option<&'static (&'static str, Option<GraphFloatRow>, bool)> {
	GRAPH_MATERIAL_ROWS.iter().find(|row| row.0 == name)
}

/// Connection-only `Normal` row on `surfacematerial` with a `[T]` button that
/// spawns/unplugs a `normalmap` node.
fn graph_normal_row(
	frame: &mut oa::ui::imgui::Frame<'_>,
	node_id: u64,
	feed: Option<(&str, bool)>,
	toggles: &mut Vec<(u64, String)>,
	ctx: &RowCtx<'_>,
) {
	let id = format!("gattr_{node_id}_normal");
	let is_wired = feed.is_some();
	let nm_wired = feed.is_some_and(|(_, is_nm)| is_nm);
	let text = feed.map_or("None", |(name, _)| name);
	let mut tex_pressed = false;
	frame.with_disabled(is_wired && !nm_wired, |frame| {
		property_row(frame, "Normal", ctx, |frame, vrect| {
			let btn_w = (ctx.row_h * 0.9).round();
			let tex_x = vrect.max()[0] - btn_w;
			let label_rect = Rect::new(
				vrect.min(),
				[(tex_x - ctx.gap).max(vrect.min()[0] + 20.0), vrect.max()[1]],
			);
			let col = if is_wired {
				ctx.text_col
			} else {
				frame.style().colors.text_disabled
			};
			frame.label(text, ctx.font, ctx.font_size, label_rect, [0.0, 0.5], col);
			let tex_rect = Rect::new([tex_x, vrect.min()[1]], vrect.max());
			if tex_affix_button(frame, &id, tex_rect, nm_wired, ctx) {
				tex_pressed = true;
			}
		});
	});
	if tex_pressed {
		toggles.push((node_id, "normal".to_owned()));
	}
}

/// One editable row for a graph-node attr; wired attrs draw disabled — the
/// connection drives them. Edits queue into `edits` for `SetAttr` dispatch.
#[allow(clippy::too_many_arguments)]
fn graph_attr_row(
	frame: &mut oa::ui::imgui::Frame<'_>,
	ui: &mut Ui<'_>,
	node_id: u64,
	ad: &crate::editor::graph::types::AttrDesc,
	cur: &AttrValue,
	is_wired: bool,
	tex_wired: bool,
	has_texture: bool,
	edits: &mut Vec<(String, AttrValue)>,
	toggles: &mut Vec<(u64, String)>,
	file_target: &mut Option<(u64, String)>,
	ctx: &RowCtx<'_>,
) {
	let id = format!("gattr_{node_id}_{}", ad.name);
	// Rows are named after the pin — node canvas and inspector always agree.
	let label = plug_label(ad.name);
	let mat_row = graph_material_row(ad.name);
	let float_row = mat_row.and_then(|row| row.1);
	let label = label.as_str();
	// `[T]` on texture-capable material pins (Unreal / OpenPBR lobes); wired
	// to a non-image source the whole row greys out — the attr is dead.
	let texable =
		matches!(ad.kind, AttrKind::Float | AttrKind::Color3) && mat_row.is_some_and(|row| row.2);
	frame.with_disabled(is_wired && !(tex_wired && texable), |frame| {
		// alpha_mode is an enum — a combo like the Material card, not a drag.
		if ad.name == "alpha_mode" {
			let cur_i = match cur {
				AttrValue::I(v) => *v,
				_ => 0,
			};
			let modes = [("Opaque", 0i64), ("Alpha Test", 1), ("Blend", 2)];
			let preview = modes
				.iter()
				.find(|m| m.1 == cur_i)
				.map(|m| m.0)
				.unwrap_or("Opaque");
			let mut picked = None;
			property_row(frame, label, ctx, |frame, vrect| {
				frame.set_next_item_width(vrect.width());
				frame.with_combo(
					&format!("##{id}"),
					preview,
					ctx.font,
					ctx.font_size,
					|frame| {
						for &(name, v) in &modes {
							if frame.selectable(
								name,
								v == cur_i,
								SelectableFlags::NONE,
								[0.0; 2],
								ctx.font,
								ctx.font_size,
							) {
								picked = Some(v);
							}
						}
					},
				);
			});
			if let Some(v) = picked {
				edits.push((ad.name.to_owned(), AttrValue::I(v)));
			}
			return;
		}
		match (ad.kind, cur) {
			(AttrKind::Float, AttrValue::F(v)) => {
				let mut val = *v as f32;
				let default = match ad.default {
					AttrValue::F(d) => d as f32,
					_ => 0.0,
				};
				let mut tex_pressed = false;
				let affix = texable.then_some(RowAffix::Tex {
					wired: tex_wired,
					pressed: &mut tex_pressed,
				});
				// Material pins reuse the Material card's row: bounded lobes
				// get scalar_row's [-][+][R] steppers; unbounded lobes drag.
				let changed = match float_row {
					Some(GraphFloatRow::Bounded(min, max)) => scalar_row_flags(
						frame,
						&id,
						label,
						&mut val,
						min,
						max,
						default,
						ctx,
						SliderFlags::NONE,
						affix,
					),
					Some(GraphFloatRow::Drag(speed, min)) => {
						drag_scalar_row_affix(frame, &id, label, &mut val, speed, min, default, ctx, affix)
					}
					None => drag_scalar_row_affix(
						frame,
						&id,
						label,
						&mut val,
						0.01,
						f32::NEG_INFINITY,
						default,
						ctx,
						affix,
					),
				};
				if tex_pressed {
					toggles.push((node_id, ad.name.to_owned()));
				}
				if changed {
					edits.push((ad.name.to_owned(), AttrValue::F(val as f64)));
				}
			}
			(AttrKind::Int, AttrValue::I(v)) => {
				let mut val = *v as f32;
				if drag_scalar_row(frame, &id, label, &mut val, 0.05, 0.0, 0.0, ctx) {
					edits.push((ad.name.to_owned(), AttrValue::I(val.round() as i64)));
				}
			}
			(AttrKind::Bool, AttrValue::B(v)) => {
				let mut flag = *v;
				property_row(frame, label, ctx, |frame, _| {
					if frame.checkbox(&format!("##{id}"), &mut flag, ctx.font, ctx.font_size) {
						edits.push((ad.name.to_owned(), AttrValue::B(flag)));
					}
				});
			}
			(AttrKind::Color3, AttrValue::V3(c)) => {
				let mut rgb = [c[0] as f32, c[1] as f32, c[2] as f32];
				let default = match ad.default {
					AttrValue::V3(d) => [d[0] as f32, d[1] as f32, d[2] as f32],
					_ => [0.0; 3],
				};
				let mut tex_pressed = false;
				let affix = texable.then_some(RowAffix::Tex {
					wired: tex_wired,
					pressed: &mut tex_pressed,
				});
				if color_row_affix(frame, &id, label, &mut rgb, default, ctx, affix) {
					edits.push((
						ad.name.to_owned(),
						AttrValue::V3([rgb[0] as f64, rgb[1] as f64, rgb[2] as f64]),
					));
				}
				if tex_pressed {
					toggles.push((node_id, ad.name.to_owned()));
				}
			}
			(AttrKind::Vector3, AttrValue::V3(c)) => {
				let mut tmp = [c[0] as f32, c[1] as f32, c[2] as f32];
				let dfl = match ad.default {
					AttrValue::V3(d) => [d[0] as f32, d[1] as f32, d[2] as f32],
					_ => [0.0; 3],
				};
				// uv_* attrs fold onto float2 fields — edit xy only.
				let n = if ad.name.starts_with("uv_") { 2 } else { 3 };
				if vec_row(frame, &id, label, &mut tmp[..n], 0.01, &dfl[..n], ctx) {
					edits.push((
						ad.name.to_owned(),
						AttrValue::V3([tmp[0] as f64, tmp[1] as f64, tmp[2] as f64]),
					));
				}
			}
			(AttrKind::Path, AttrValue::S(s)) => {
				// Textures embedded in a GLB/USDZ have no file to point at —
				// keep the same [input][…][R] layout, greyed out.
				let embedded = has_texture && s.is_empty();
				let mut buf = if embedded {
					String::from("Embedded texture")
				} else {
					s.clone()
				};
				let mut commit = false;
				let mut open = false;
				// Same `[…][R]` browse/clear as the environment EXR row.
				frame.with_disabled(embedded, |frame| {
					property_row(frame, label, ctx, |frame, vrect| {
						let btn_w = (ctx.row_h * 0.9).round();
						let gap = ctx.gap;
						let reset_x = vrect.max()[0] - btn_w;
						let browse_x = reset_x - gap - btn_w;
						let field_w = (browse_x - gap - vrect.min()[0]).max(36.0);
						let style = frame.style().clone();
						frame.input_text(
							&format!("##{id}"),
							"Texture file…",
							&mut buf,
							field_w,
							ctx.font,
							&TextFieldStyle {
								size: ctx.font_size,
								padding: [
									4.0 * ctx.scale,
									((ctx.row_h - ctx.font_size) * 0.5).max(0.0),
								],
								background: style.colors.frame_bg,
								text: style.colors.text,
								hint: style.colors.text_disabled,
								selection: style.colors.text_selected_bg,
								auto_select_all: false,
							},
						);
						if frame.is_item_deactivated_after_edit() {
							commit = true;
						}
						let browse_rect = Rect::new(
							[browse_x, vrect.min()[1]],
							[browse_x + btn_w, vrect.max()[1]],
						);
						if small_button(
							frame,
							&format!("##{id}-browse"),
							"…",
							browse_rect,
							false,
							ctx,
						) {
							open = true;
						}
						let reset_rect = Rect::new([reset_x, vrect.min()[1]], vrect.max());
						if small_button(frame, &format!("##{id}-reset"), "R", reset_rect, false, ctx) {
							buf.clear();
							commit = true;
						}
					});
				});
				if commit {
					edits.push((ad.name.to_owned(), AttrValue::S(buf)));
				}
				if open {
					*file_target = Some((node_id, ad.name.to_owned()));
					ui.request_file_dialog(FileDialogKind::Image);
				}
			}
			(_, AttrValue::S(s)) => text_ro_row(frame, label, s, ctx),
			_ => text_ro_row(frame, label, "—", ctx),
		}
	});
}

fn draw_multi_node_inspector(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,
	nodes: &[usize],
	merging: bool,
	ctx: &RowCtx<'_>,
	tab: SceneTab,
) -> Result<()> {
	let (has_transform, has_material) = common_node_tabs(shared, nodes);
	if !has_transform {
		return Ok(());
	}
	let primary = *nodes.last().expect("multi-selection is non-empty");
	let scene = shared.view.asset.scene();
	let first_kind = node_icon(
		&scene.nodes[nodes[0]],
		shared.rows[nodes[0]].has_children,
		scene.stage_root == Some(scene.nodes[nodes[0]].id),
	)
	.1;
	let common_kind = if nodes.iter().all(|&i| {
		node_icon(
			&scene.nodes[i],
			shared.rows[i].has_children,
			scene.stage_root == Some(scene.nodes[i].id),
		)
		.1 == first_kind
	}) {
		first_kind
	} else {
		"Mixed"
	};
	let count_label = format!("{} nodes", nodes.len());

	if tab == SceneTab::Transform {
		section_card(frame, "node", "Node", true, ctx, |frame| {
			text_ro_row(frame, "Selected", &count_label, ctx);
			text_ro_row(frame, "Type", common_kind, ctx);
		});
	}

	type TransformSnapshot = Vec<(oa::render::SceneNodeId, oa::Transform)>;
	type VisibleSnapshot = Vec<(oa::render::SceneNodeId, bool)>;
	let mut multi_tr_edits: Vec<(String, TransformSnapshot, TransformSnapshot)> = Vec::new();
	let mut multi_vis_edit: Option<(VisibleSnapshot, VisibleSnapshot)> = None;
	let mut changed = false;

	if tab == SceneTab::Transform {
		section_card(frame, "transform", "Transform", true, ctx, |frame| {
			for (label, speed, which, defaults) in [
				("Translate", 0.01f32, 0u8, [0.0f32; 3]),
				("Rotate", 0.25, 1, [0.0; 3]),
				("Scale", 0.005, 2, [1.0; 3]),
				("Shear", 0.005, 3, [0.0; 3]),
			] {
				let primary_tr = shared.view.asset.scene().nodes[primary].local_transform;
				let before_channels = match which {
					0 => {
						let v = primary_tr.position();
						[v.x, v.y, v.z]
					}
					1 => {
						let v = primary_tr.rotation_degrees(RotationOrder::Xyz);
						[v.x, v.y, v.z]
					}
					2 => {
						let v = primary_tr.scale();
						[v.x, v.y, v.z]
					}
					_ => {
						let v = primary_tr.shear();
						[v.x, v.y, v.z]
					}
				};
				let mut channels = before_channels;
				let edit = vec_row_ex(frame, label, label, &mut channels, speed, &defaults, ctx);
				if edit != VecEdit::None {
					let delta = [
						channels[0] - before_channels[0],
						channels[1] - before_channels[1],
						channels[2] - before_channels[2],
					];
					let mut undo_list = Vec::with_capacity(nodes.len());
					let mut redo_list = Vec::with_capacity(nodes.len());
					for &idx in nodes {
						// The stage container is a display marker — transforms
						// don't apply to it.
						if shared.is_stage_container(idx) {
							continue;
						}
						if let Some(node) = shared.view.asset.node_mut(idx) {
							let id = node.id;
							let before = node.local_transform;
							let cur = match which {
								0 => {
									let v = before.position();
									[v.x, v.y, v.z]
								}
								1 => {
									let v = before.rotation_degrees(RotationOrder::Xyz);
									[v.x, v.y, v.z]
								}
								2 => {
									let v = before.scale();
									[v.x, v.y, v.z]
								}
								_ => {
									let v = before.shear();
									[v.x, v.y, v.z]
								}
							};
							let next = if edit == VecEdit::Reset {
								defaults
							} else {
								[cur[0] + delta[0], cur[1] + delta[1], cur[2] + delta[2]]
							};
							let v = Vec3 {
								x: next[0],
								y: next[1],
								z: next[2],
							};
							match which {
								0 => node.local_transform.set_position(v),
								1 => node
									.local_transform
									.set_rotation_degrees(v, RotationOrder::Xyz),
								2 => node.local_transform.set_scale(v),
								_ => node.local_transform.set_shear(v),
							}
							undo_list.push((id, before));
							redo_list.push((id, node.local_transform));
						}
					}
					multi_tr_edits.push((label.to_owned(), undo_list, redo_list));
					changed = true;
				}
			}
			let mut visible = nodes
				.iter()
				.all(|&i| shared.view.asset.scene().nodes[i].visible);
			property_row(frame, "Visible", ctx, |frame, _| {
				if frame.checkbox("##node-visible", &mut visible, ctx.font, ctx.font_size) {
					let mut undo_list = Vec::with_capacity(nodes.len());
					let mut redo_list = Vec::with_capacity(nodes.len());
					for &idx in nodes {
						let node = &shared.view.asset.scene().nodes[idx];
						undo_list.push((node.id, node.visible));
						redo_list.push((node.id, visible));
					}
					for &idx in nodes {
						shared.view.asset.set_visible(idx, visible);
					}
					multi_vis_edit = Some((undo_list, redo_list));
					changed = true;
				}
			});
		});
	}

	let had_multi_tr = !multi_tr_edits.is_empty() && tab == SceneTab::Transform;
	let has_stage = shared.level_stage.is_some();
	if tab == SceneTab::Transform {
		for (label, undo, redo) in multi_tr_edits {
			// Staged prims take the edit in the layer; the scene nodes already
			// carry the new local transforms.
			let mut staged = Vec::new();
			let mut undo_plain = Vec::new();
			let mut redo_plain = Vec::new();
			for ((id, before), (_, after)) in undo.iter().zip(redo.iter()) {
				let path = has_stage
					.then(|| {
						shared
							.node_index(*id)
							.and_then(|index| shared.stage_path_for_node(index))
					})
					.flatten();
				match path {
					Some(path) => staged.push((path, *after)),
					None => {
						undo_plain.push((*id, *before));
						redo_plain.push((*id, *after));
					}
				}
			}
			if !staged.is_empty() {
				shared.write_stage_transforms(&staged)?;
			}
			if !undo_plain.is_empty() {
				shared.record_edit(
					&label,
					merging,
					JournalKind::MultiTransform,
					JournalValue::MultiTransform(undo_plain),
					JournalValue::MultiTransform(redo_plain),
				);
			}
		}
		if had_multi_tr {
			shared.refresh_row_bounds();
		}
		if let Some((undo, redo)) = multi_vis_edit {
			shared.record_edit(
				"Visible",
				merging,
				JournalKind::MultiVisible,
				JournalValue::MultiVisible(undo),
				JournalValue::MultiVisible(redo),
			);
		}
	}

	// Joint card is shown ONLY when every selected node is a skeleton joint.
	let joint_refs: Option<Vec<(usize, u32)>> = if tab != SceneTab::Transform {
		None
	} else {
		nodes
			.iter()
			.map(|&i| {
				shared
					.view
					.asset
					.animation()
					.joint_for_node(shared.view.asset.scene().nodes[i].id)
			})
			.collect()
	};
	if let Some(joint_refs) = joint_refs.filter(|refs| !refs.is_empty()) {
		let skels = &shared.view.asset.animation().skeletons;
		let (p_skel, p_joint) = joint_refs[joint_refs.len() - 1];
		let skel_label = if joint_refs.iter().all(|&(skel, _)| skel == p_skel) {
			skels
				.get(p_skel)
				.map(|s| s.skeleton.name().to_owned())
				.unwrap_or_else(|| "Mixed".to_owned())
		} else {
			"Mixed".to_owned()
		};
		let p_unit = (skels.get(p_skel).map_or(1.0, |s| s.rest_scale) * 0.008).max(1.0e-6);
		let mut radius = skels
			.get(p_skel)
			.and_then(|s| s.joint_display_radii.get(p_joint as usize))
			.copied()
			.unwrap_or(0.015)
			/ p_unit;
		section_card(frame, "joint", "Joint", true, ctx, |frame| {
			text_ro_row(frame, "Skeleton", &skel_label, ctx);
			let mut show_axes = shared.view.show_joint_axes;
			property_row(frame, "Local Axes", ctx, |frame, _| {
				if frame.checkbox("##joint-axes", &mut show_axes, ctx.font, ctx.font_size) {
					shared.view.show_joint_axes = show_axes;
					shared.view.dirty = true;
				}
			});
			if scalar_row(
				frame,
				"##joint-radius",
				"Radius",
				&mut radius,
				0.0,
				5.0,
				DEFAULT_JOINT_RADIUS,
				ctx,
			) {
				let anim = shared.view.asset.animation_mut();
				for &(skel, joint) in &joint_refs {
					let unit = (anim.skeletons.get(skel).map_or(1.0, |s| s.rest_scale) * 0.008).max(1.0e-6);
					if let Some(slot) = anim
						.skeletons
						.get_mut(skel)
						.and_then(|s| s.joint_display_radii.get_mut(joint as usize))
					{
						*slot = radius * unit;
					}
				}
				shared.view.dirty = true;
			}
		});
	}

	// Material card is shown ONLY when every selected node carries a SurfaceMaterial.
	if tab == SceneTab::Material && has_material {
		let mut mat_ids = Vec::new();
		for &idx in nodes {
			if let Some(mat_id) = shared.view.asset.scene().nodes[idx].material
				&& !mat_ids.contains(&mat_id)
			{
				mat_ids.push(mat_id);
			}
		}
		if mat_ids.len() == 1 {
			let mat_id = mat_ids[0];
			let mut mat_edits = Vec::new();
			if let Some(material) = shared.view.asset.material_mut(mat_id) {
				section_card(frame, "material", "Node", true, ctx, |frame| {
					text_ro_row(frame, "Name", &material.name, ctx);
					text_ro_row(frame, "Type", "Surface Material", ctx);
				});
				if let Material::Surface(surface) = &mut material.data {
					draw_surface_material_groups(frame, surface, &mut changed, &mut mat_edits, ctx);
				}
				for (label, undo, redo) in mat_edits {
					shared.record_edit(
						&label,
						merging,
						JournalKind::Material(mat_id),
						JournalValue::Material(Box::new(undo)),
						JournalValue::Material(Box::new(redo)),
					);
				}
			}
		} else if mat_ids.len() > 1 {
			let primary_mat_id = shared.view.asset.scene().nodes[primary]
				.material
				.unwrap_or(mat_ids[0]);
			let proxy_initial = shared
				.view
				.asset
				.scene()
				.materials
				.iter()
				.find(|m| m.id == primary_mat_id)
				.and_then(|m| match &m.data {
					Material::Surface(s) => Some(s.clone()),
					_ => None,
				});
			if let Some(before_proxy) = proxy_initial {
				let mut proxy = before_proxy.clone();
				let mut mat_edits = Vec::new();
				let mut proxy_changed = false;
				let mat_label = format!("{} materials", mat_ids.len());
				section_card(frame, "material", "Node", true, ctx, |frame| {
					text_ro_row(frame, "Name", &mat_label, ctx);
					text_ro_row(frame, "Type", "Surface Material", ctx);
				});
				draw_surface_material_groups(frame, &mut proxy, &mut proxy_changed, &mut mat_edits, ctx);
				if proxy_changed {
					let label = mat_edits
						.last()
						.map_or_else(|| String::from("Material"), |(l, _, _)| l.clone());
					let mut undo_list = Vec::with_capacity(mat_ids.len());
					let mut redo_list = Vec::with_capacity(mat_ids.len());
					for mat_id in mat_ids {
						if let Some(material) = shared.view.asset.material_mut(mat_id)
							&& let Material::Surface(surface) = &mut material.data
						{
							let before = surface.clone();
							apply_surface_diff(surface, &before_proxy, &proxy);
							undo_list.push((mat_id, Material::Surface(before)));
							redo_list.push((mat_id, Material::Surface(surface.clone())));
						}
					}
					shared.record_edit(
						&label,
						merging,
						JournalKind::MultiMaterial,
						JournalValue::MultiMaterial(undo_list),
						JournalValue::MultiMaterial(redo_list),
					);
					changed = true;
				}
			}
		}
	}

	shared.view.dirty |= changed;
	Ok(())
}

/// Propagate only the fields that changed between `before` and `after` onto `target`.
fn apply_surface_diff(
	target: &mut SurfaceMaterial,
	before: &SurfaceMaterial,
	after: &SurfaceMaterial,
) {
	macro_rules! sync {
		($field:ident) => {
			if before.$field != after.$field {
				target.$field = after.$field;
			}
		};
	}
	sync!(base_color);
	sync!(metalness);
	sync!(roughness);
	sync!(diffuse_roughness);
	sync!(normal_scale);
	sync!(specular_ior);
	sync!(specular_anisotropy);
	sync!(specular_anisotropy_rotation);
	sync!(specular_color);
	sync!(transmission_weight);
	sync!(transmission_thickness);
	sync!(transmission_color);
	sync!(transmission_depth);
	sync!(emission_color);
	sync!(emission_scale);
	sync!(coat_weight);
	sync!(coat_roughness);
	sync!(coat_ior);
	sync!(coat_color);
	sync!(sheen_weight);
	sync!(sheen_color);
	sync!(sheen_roughness);
	sync!(subsurface_weight);
	sync!(subsurface_color);
	sync!(subsurface_radius);
	sync!(opacity);
	sync!(alpha_mode);
	sync!(alpha_cutoff);
	sync!(unlit);
	sync!(double_sided);
	sync!(uv_scale);
	sync!(uv_rotation);
	sync!(uv_offset);
}

fn draw_surface_material_groups(
	frame: &mut oa::ui::imgui::Frame<'_>,
	surface: &mut SurfaceMaterial,
	changed: &mut bool,
	edits: &mut Vec<(String, Material, Material)>,
	ctx: &RowCtx<'_>,
) {
	let defs = SurfaceMaterial::default();

	let mat_scalar = |frame: &mut oa::ui::imgui::Frame<'_>,
	                  label: &str,
	                  surface: &mut SurfaceMaterial,
	                  lens: fn(&mut SurfaceMaterial) -> &mut f32,
	                  min: f32,
	                  max: f32,
	                  default: f32,
	                  changed: &mut bool,
	                  edits: &mut Vec<(String, Material, Material)>| {
		let before = surface.clone();
		if scalar_row(frame, label, label, lens(surface), min, max, default, ctx) {
			*changed = true;
			edits.push((
				label.to_owned(),
				Material::Surface(before),
				Material::Surface(surface.clone()),
			));
		}
	};
	let mat_color = |frame: &mut oa::ui::imgui::Frame<'_>,
	                 label: &str,
	                 surface: &mut SurfaceMaterial,
	                 lens: fn(&mut SurfaceMaterial) -> &mut [f32; 3],
	                 default: [f32; 3],
	                 changed: &mut bool,
	                 edits: &mut Vec<(String, Material, Material)>| {
		let before = surface.clone();
		if color_row(frame, label, label, lens(surface), default, ctx) {
			*changed = true;
			edits.push((
				label.to_owned(),
				Material::Surface(before),
				Material::Surface(surface.clone()),
			));
		}
	};

	// Indented nested collapsible groups inside Material, each with right-click
	// `Reset Section` context menu.
	let mut reset_group: Option<&str> = None;
	section_card_reset(
		frame,
		"mat-base",
		"Base",
		true,
		ctx,
		Some(|| reset_group = Some("Base")),
		|frame| {
			mat_color(
				frame,
				"Base Color",
				surface,
				|s| &mut s.base_color,
				defs.base_color,
				changed,
				edits,
			);
			mat_scalar(
				frame,
				"Metalness",
				surface,
				|s| &mut s.metalness,
				0.0,
				1.0,
				defs.metalness,
				changed,
				edits,
			);
			mat_scalar(
				frame,
				"Roughness",
				surface,
				|s| &mut s.roughness,
				0.0,
				1.0,
				defs.roughness,
				changed,
				edits,
			);
			mat_scalar(
				frame,
				"Diffuse Roughness",
				surface,
				|s| &mut s.diffuse_roughness,
				0.0,
				1.0,
				defs.diffuse_roughness,
				changed,
				edits,
			);
		},
	);
	section_card_reset(
		frame,
		"mat-normal",
		"Normal",
		false,
		ctx,
		Some(|| reset_group = Some("Normal")),
		|frame| {
			mat_scalar(
				frame,
				"Normal Scale",
				surface,
				|s| &mut s.normal_scale,
				0.0,
				4.0,
				defs.normal_scale,
				changed,
				edits,
			);
		},
	);
	section_card_reset(
		frame,
		"mat-specular",
		"Specular",
		false,
		ctx,
		Some(|| reset_group = Some("Specular")),
		|frame| {
			mat_scalar(
				frame,
				"IOR",
				surface,
				|s| &mut s.specular_ior,
				1.0,
				2.5,
				defs.specular_ior,
				changed,
				edits,
			);
			mat_scalar(
				frame,
				"Anisotropy",
				surface,
				|s| &mut s.specular_anisotropy,
				0.0,
				1.0,
				defs.specular_anisotropy,
				changed,
				edits,
			);
			mat_scalar(
				frame,
				"Aniso Rotation",
				surface,
				|s| &mut s.specular_anisotropy_rotation,
				0.0,
				1.0,
				defs.specular_anisotropy_rotation,
				changed,
				edits,
			);
			mat_color(
				frame,
				"Specular Color",
				surface,
				|s| &mut s.specular_color,
				defs.specular_color,
				changed,
				edits,
			);
		},
	);
	section_card_reset(
		frame,
		"mat-transmission",
		"Transmission",
		false,
		ctx,
		Some(|| reset_group = Some("Transmission")),
		|frame| {
			mat_scalar(
				frame,
				"Transmission Weight",
				surface,
				|s| &mut s.transmission_weight,
				0.0,
				1.0,
				defs.transmission_weight,
				changed,
				edits,
			);
			let before = surface.clone();
			if drag_scalar_row(
				frame,
				"Volume Thickness",
				"Volume Thickness",
				&mut surface.transmission_thickness,
				0.005,
				0.0,
				defs.transmission_thickness,
				ctx,
			) {
				*changed = true;
				edits.push((
					"Volume Thickness".to_owned(),
					Material::Surface(before),
					Material::Surface(surface.clone()),
				));
			}
			let before = surface.clone();
			if drag_scalar_row(
				frame,
				"Attenuation Distance",
				"Attenuation Distance",
				&mut surface.transmission_depth,
				0.005,
				0.0,
				defs.transmission_depth,
				ctx,
			) {
				*changed = true;
				edits.push((
					"Attenuation Distance".to_owned(),
					Material::Surface(before),
					Material::Surface(surface.clone()),
				));
			}
			mat_color(
				frame,
				"Attenuation Color",
				surface,
				|s| &mut s.transmission_color,
				defs.transmission_color,
				changed,
				edits,
			);
		},
	);
	section_card_reset(
		frame,
		"mat-emission",
		"Emission",
		false,
		ctx,
		Some(|| reset_group = Some("Emission")),
		|frame| {
			mat_color(
				frame,
				"Emission Color",
				surface,
				|s| &mut s.emission_color,
				defs.emission_color,
				changed,
				edits,
			);
			let before = surface.clone();
			if drag_scalar_row(
				frame,
				"Emission Scale",
				"Emission Scale",
				&mut surface.emission_scale,
				0.05,
				0.0,
				defs.emission_scale,
				ctx,
			) {
				*changed = true;
				edits.push((
					"Emission Scale".to_owned(),
					Material::Surface(before),
					Material::Surface(surface.clone()),
				));
			}
		},
	);
	section_card_reset(
		frame,
		"mat-coat",
		"Coat",
		false,
		ctx,
		Some(|| reset_group = Some("Coat")),
		|frame| {
			mat_scalar(
				frame,
				"Coat Weight",
				surface,
				|s| &mut s.coat_weight,
				0.0,
				1.0,
				defs.coat_weight,
				changed,
				edits,
			);
			mat_scalar(
				frame,
				"Coat Roughness",
				surface,
				|s| &mut s.coat_roughness,
				0.0,
				1.0,
				defs.coat_roughness,
				changed,
				edits,
			);
			mat_scalar(
				frame,
				"Coat IOR",
				surface,
				|s| &mut s.coat_ior,
				1.0,
				2.5,
				defs.coat_ior,
				changed,
				edits,
			);
			mat_color(
				frame,
				"Coat Color",
				surface,
				|s| &mut s.coat_color,
				defs.coat_color,
				changed,
				edits,
			);
		},
	);
	section_card_reset(
		frame,
		"mat-sheen",
		"Sheen",
		false,
		ctx,
		Some(|| reset_group = Some("Sheen")),
		|frame| {
			mat_scalar(
				frame,
				"Sheen Weight",
				surface,
				|s| &mut s.sheen_weight,
				0.0,
				1.0,
				defs.sheen_weight,
				changed,
				edits,
			);
			mat_scalar(
				frame,
				"Sheen Roughness",
				surface,
				|s| &mut s.sheen_roughness,
				0.0,
				1.0,
				defs.sheen_roughness,
				changed,
				edits,
			);
			mat_color(
				frame,
				"Sheen Color",
				surface,
				|s| &mut s.sheen_color,
				defs.sheen_color,
				changed,
				edits,
			);
		},
	);
	section_card_reset(
		frame,
		"mat-subsurface",
		"Subsurface",
		false,
		ctx,
		Some(|| reset_group = Some("Subsurface")),
		|frame| {
			mat_scalar(
				frame,
				"Subsurface Weight",
				surface,
				|s| &mut s.subsurface_weight,
				0.0,
				1.0,
				defs.subsurface_weight,
				changed,
				edits,
			);
			mat_color(
				frame,
				"Subsurface Color",
				surface,
				|s| &mut s.subsurface_color,
				defs.subsurface_color,
				changed,
				edits,
			);
			let before = surface.clone();
			if vec_row(
				frame,
				"Subsurface Radius",
				"Radius",
				&mut surface.subsurface_radius,
				0.01,
				&defs.subsurface_radius,
				ctx,
			) {
				*changed = true;
				edits.push((
					"Subsurface Radius".to_owned(),
					Material::Surface(before),
					Material::Surface(surface.clone()),
				));
			}
		},
	);
	section_card_reset(
		frame,
		"mat-alpha",
		"Alpha",
		false,
		ctx,
		Some(|| reset_group = Some("Alpha")),
		|frame| {
			mat_scalar(
				frame,
				"Opacity",
				surface,
				|s| &mut s.opacity,
				0.0,
				1.0,
				defs.opacity,
				changed,
				edits,
			);
			mat_scalar(
				frame,
				"Alpha Cutoff",
				surface,
				|s| &mut s.alpha_cutoff,
				0.0,
				1.0,
				defs.alpha_cutoff,
				changed,
				edits,
			);
			let modes = [
				("Opaque", AlphaMode::Opaque),
				("Alpha Test", AlphaMode::AlphaTest),
				("Blend", AlphaMode::Blend),
			];
			let preview = modes
				.iter()
				.find_map(|&(name, mode)| (mode == surface.alpha_mode).then_some(name))
				.unwrap_or("Opaque");
			let mut picked_alpha_mode = None;
			property_row(frame, "Alpha Mode", ctx, |frame, vrect| {
				frame.set_next_item_width(vrect.width());
				frame.with_combo(
					"##mat-alpha-mode",
					preview,
					ctx.font,
					ctx.font_size,
					|frame| {
						for &(name, mode) in &modes {
							if frame.selectable(
								name,
								surface.alpha_mode == mode,
								SelectableFlags::NONE,
								[0.0; 2],
								ctx.font,
								ctx.font_size,
							) {
								picked_alpha_mode = Some(mode);
							}
						}
					},
				);
			});
			if let Some(mode) = picked_alpha_mode
				&& mode != surface.alpha_mode
			{
				let before = surface.clone();
				surface.alpha_mode = mode;
				*changed = true;
				edits.push((
					"Alpha Mode".to_owned(),
					Material::Surface(before),
					Material::Surface(surface.clone()),
				));
			}
			let before = surface.clone();
			property_row(frame, "Unlit", ctx, |frame, _| {
				if frame.checkbox("##mat-unlit", &mut surface.unlit, ctx.font, ctx.font_size) {
					*changed = true;
					edits.push((
						"Unlit".to_owned(),
						Material::Surface(before),
						Material::Surface(surface.clone()),
					));
				}
			});
			let before = surface.clone();
			property_row(frame, "Two Sided", ctx, |frame, _| {
				if frame.checkbox(
					"##mat-two-sided",
					&mut surface.double_sided,
					ctx.font,
					ctx.font_size,
				) {
					*changed = true;
					edits.push((
						"Two Sided".to_owned(),
						Material::Surface(before),
						Material::Surface(surface.clone()),
					));
				}
			});
		},
	);
	section_card_reset(
		frame,
		"mat-uv",
		"UV",
		false,
		ctx,
		Some(|| reset_group = Some("UV")),
		|frame| {
			let before = surface.clone();
			if vec_row(
				frame,
				"UV Scale",
				"Scale",
				&mut surface.uv_scale,
				0.01,
				&defs.uv_scale,
				ctx,
			) {
				*changed = true;
				edits.push((
					"UV Scale".to_owned(),
					Material::Surface(before),
					Material::Surface(surface.clone()),
				));
			}
			mat_scalar(
				frame,
				"UV Rotation",
				surface,
				|s| &mut s.uv_rotation,
				-std::f32::consts::PI,
				std::f32::consts::PI,
				defs.uv_rotation,
				changed,
				edits,
			);
			let before = surface.clone();
			if vec_row(
				frame,
				"UV Offset",
				"Offset",
				&mut surface.uv_offset,
				0.01,
				&defs.uv_offset,
				ctx,
			) {
				*changed = true;
				edits.push((
					"UV Offset".to_owned(),
					Material::Surface(before),
					Material::Surface(surface.clone()),
				));
			}
		},
	);
	if let Some(group) = reset_group {
		let before = surface.clone();
		match group {
			"Base" => {
				surface.base_color = defs.base_color;
				surface.metalness = defs.metalness;
				surface.roughness = defs.roughness;
				surface.diffuse_roughness = defs.diffuse_roughness;
			}
			"Normal" => surface.normal_scale = defs.normal_scale,
			"Specular" => {
				surface.specular_ior = defs.specular_ior;
				surface.specular_anisotropy = defs.specular_anisotropy;
				surface.specular_anisotropy_rotation = defs.specular_anisotropy_rotation;
				surface.specular_color = defs.specular_color;
			}
			"Transmission" => {
				surface.transmission_weight = defs.transmission_weight;
				surface.transmission_thickness = defs.transmission_thickness;
				surface.transmission_depth = defs.transmission_depth;
				surface.transmission_color = defs.transmission_color;
			}
			"Emission" => {
				surface.emission_color = defs.emission_color;
				surface.emission_scale = defs.emission_scale;
			}
			"Coat" => {
				surface.coat_weight = defs.coat_weight;
				surface.coat_roughness = defs.coat_roughness;
				surface.coat_ior = defs.coat_ior;
				surface.coat_color = defs.coat_color;
			}
			"Sheen" => {
				surface.sheen_weight = defs.sheen_weight;
				surface.sheen_roughness = defs.sheen_roughness;
				surface.sheen_color = defs.sheen_color;
			}
			"Subsurface" => {
				surface.subsurface_weight = defs.subsurface_weight;
				surface.subsurface_color = defs.subsurface_color;
				surface.subsurface_radius = defs.subsurface_radius;
			}
			"Alpha" => {
				surface.opacity = defs.opacity;
				surface.alpha_cutoff = defs.alpha_cutoff;
				surface.alpha_mode = defs.alpha_mode;
				surface.unlit = defs.unlit;
				surface.double_sided = defs.double_sided;
			}
			"UV" => {
				surface.uv_scale = defs.uv_scale;
				surface.uv_rotation = defs.uv_rotation;
				surface.uv_offset = defs.uv_offset;
			}
			_ => {}
		}
		*changed = true;
		edits.push((
			format!("Reset {group}"),
			Material::Surface(before),
			Material::Surface(surface.clone()),
		));
	}
}

fn draw_camera_inspector(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,
	merging: bool,
	ctx: &RowCtx<'_>,
) {
	let (_, name, kind, _) = VIEWPORT_ROWS[0];
	section_card(frame, "cam-node", "Node", true, ctx, |frame| {
		text_ro_row(frame, "Name", name, ctx);
		text_ro_row(frame, "Type", kind, ctx);
	});
	section_card(frame, "cam-camera", "Camera", true, ctx, |frame| {
		// Authored scene cameras (USD `Camera` / glTF `cameras`) jump the
		// viewport to their placement, orientation, lens, and clip range —
		// a view action, so it is not journaled (same as orbit navigation).
		{
			let view = &mut shared.view;
			let scene = view.asset.scene();
			if !scene.cameras.is_empty() {
				let mut picked = None;
				property_row(frame, "Scene Cameras", ctx, |frame, vrect| {
					frame.set_next_item_width(vrect.width());
					frame.with_combo(
						"##scene-cams",
						"Select…",
						ctx.font,
						ctx.font_size,
						|frame| {
							for (index, cam) in scene.cameras.iter().enumerate() {
								let label = if cam.name.is_empty() {
									format!("Camera {}##scam_{index}", index + 1)
								} else {
									format!("{}##scam_{index}", cam.name)
								};
								if frame.selectable(
									&label,
									false,
									SelectableFlags::NONE,
									[0.0; 2],
									ctx.font,
									ctx.font_size,
								) {
									picked = Some(index);
								}
							}
						},
					);
				});
				if let Some(index) = picked
					&& view
						.orbit
						.apply_scene_camera(scene, &scene.cameras[index])
						.is_ok()
				{
					view.dirty = true;
				}
			}
		}

		let cam_snapshot = |cam: &oa::render::Camera| {
			[
				cam.fov_y(),
				cam.sensor_width_mm(),
				cam.sensor_height_mm(),
				cam.near(),
				cam.far(),
			]
		};
		let mut fov = shared.view.orbit.camera.fov_y();
		let before_optics = cam_snapshot(&shared.view.orbit.camera);
		if scalar_row(
			frame,
			"viewport-fov",
			"Field Of View",
			&mut fov,
			10.0,
			100.0,
			60.0,
			ctx,
		) {
			let cam = &mut shared.view.orbit.camera;
			cam.set_perspective(fov, cam.aspect(), cam.near(), cam.far());
			let after = cam_snapshot(cam);
			shared.view.dirty = true;
			shared.record_edit(
				"Field Of View",
				merging,
				JournalKind::CameraOptics,
				JournalValue::CameraOptics(before_optics),
				JournalValue::CameraOptics(after),
			);
		}

		let mut focal_mm = shared.view.orbit.camera.focal_length_mm();
		let before_optics = cam_snapshot(&shared.view.orbit.camera);
		if scalar_row(
			frame,
			"cam-focal-length",
			"Focal Length (mm)",
			&mut focal_mm,
			8.0,
			300.0,
			38.0,
			ctx,
		) {
			shared.view.orbit.camera.set_focal_length_mm(focal_mm);
			let after = cam_snapshot(&shared.view.orbit.camera);
			shared.view.dirty = true;
			shared.record_edit(
				"Focal Length",
				merging,
				JournalKind::CameraOptics,
				JournalValue::CameraOptics(before_optics),
				JournalValue::CameraOptics(after),
			);
		}

		let mut near_clip = shared.view.orbit.camera.near();
		let before_optics = cam_snapshot(&shared.view.orbit.camera);
		if scalar_row(
			frame,
			"cam-near-clip",
			"Near Clip Plane",
			&mut near_clip,
			1.0e-4,
			100.0,
			0.1,
			ctx,
		) {
			let far = shared.view.orbit.camera.far().max(near_clip + 1.0e-3);
			shared.view.orbit.set_clip_planes(near_clip, far);
			let after = cam_snapshot(&shared.view.orbit.camera);
			shared.view.dirty = true;
			shared.record_edit(
				"Near Clip Plane",
				merging,
				JournalKind::CameraOptics,
				JournalValue::CameraOptics(before_optics),
				JournalValue::CameraOptics(after),
			);
		}
		let mut far_clip = shared.view.orbit.camera.far();
		let before_optics = cam_snapshot(&shared.view.orbit.camera);
		if scalar_row(
			frame,
			"cam-far-clip",
			"Far Clip Plane",
			&mut far_clip,
			1.0,
			1.0e7,
			10000.0,
			ctx,
		) {
			let near = shared
				.view
				.orbit
				.camera
				.near()
				.min(far_clip - 1.0e-3)
				.max(1.0e-6);
			shared.view.orbit.set_clip_planes(near, far_clip);
			let after = cam_snapshot(&shared.view.orbit.camera);
			shared.view.dirty = true;
			shared.record_edit(
				"Far Clip Plane",
				merging,
				JournalKind::CameraOptics,
				JournalValue::CameraOptics(before_optics),
				JournalValue::CameraOptics(after),
			);
		}

		let before_optics = cam_snapshot(&shared.view.orbit.camera);
		let current_filmback = shared.view.orbit.camera.matching_filmback();
		let filmback_preview = current_filmback.map_or("Custom", |f| f.name);
		let mut picked_filmback: Option<CameraFilmback> = None;
		property_row(frame, "Filmback", ctx, |frame, vrect| {
			frame.set_next_item_width(vrect.width());
			frame.with_combo(
				"##filmback",
				filmback_preview,
				ctx.font,
				ctx.font_size,
				|frame| {
					for preset in CameraFilmback::PRESETS {
						let selected = current_filmback == Some(preset);
						if frame.selectable(
							preset.name,
							selected,
							SelectableFlags::NONE,
							[0.0; 2],
							ctx.font,
							ctx.font_size,
						) {
							picked_filmback = Some(preset);
						}
					}
				},
			);
		});
		if let Some(preset) = picked_filmback {
			shared.view.orbit.camera.set_filmback(preset);
			let after = cam_snapshot(&shared.view.orbit.camera);
			shared.view.dirty = true;
			shared.record_edit(
				"Filmback",
				false,
				JournalKind::CameraOptics,
				JournalValue::CameraOptics(before_optics),
				JournalValue::CameraOptics(after),
			);
		}

		let mut sensor_w = shared.view.orbit.camera.sensor_width_mm();
		let mut sensor_h = shared.view.orbit.camera.sensor_height_mm();
		let before_optics = cam_snapshot(&shared.view.orbit.camera);
		if scalar_row(
			frame,
			"cam-sensor-w",
			"Sensor Width (mm)",
			&mut sensor_w,
			4.0,
			100.0,
			CameraFilmback::FULL_FRAME_35MM.sensor_width_mm,
			ctx,
		) {
			shared
				.view
				.orbit
				.camera
				.set_sensor_size_mm(sensor_w, sensor_h);
			let after = cam_snapshot(&shared.view.orbit.camera);
			shared.view.dirty = true;
			shared.record_edit(
				"Sensor Width",
				merging,
				JournalKind::CameraOptics,
				JournalValue::CameraOptics(before_optics),
				JournalValue::CameraOptics(after),
			);
		}
		let before_optics = cam_snapshot(&shared.view.orbit.camera);
		if scalar_row(
			frame,
			"cam-sensor-h",
			"Sensor Height (mm)",
			&mut sensor_h,
			4.0,
			100.0,
			CameraFilmback::FULL_FRAME_35MM.sensor_height_mm,
			ctx,
		) {
			let cur_w = shared.view.orbit.camera.sensor_width_mm();
			shared.view.orbit.camera.set_sensor_size_mm(cur_w, sensor_h);
			let after = cam_snapshot(&shared.view.orbit.camera);
			shared.view.dirty = true;
			shared.record_edit(
				"Sensor Height",
				merging,
				JournalKind::CameraOptics,
				JournalValue::CameraOptics(before_optics),
				JournalValue::CameraOptics(after),
			);
		}
	});
	section_card(frame, "cam-dof", "Depth of Field", true, ctx, |frame| {
		let defs = ScenePostConfig::default();
		let before = shared.view.post;
		property_row(frame, "Enabled", ctx, |frame, _| {
			if frame.checkbox(
				"##dof-enabled",
				&mut shared.view.post.depth_of_field,
				ctx.font,
				ctx.font_size,
			) {
				shared.view.dirty = true;
				shared.record_edit(
					"Depth of Field",
					false,
					JournalKind::Post,
					JournalValue::Post(before),
					JournalValue::Post(shared.view.post),
				);
			}
		});

		let mode_preview = match shared.view.post.dof_focus_mode {
			DepthOfFieldFocusMode::Aim => "Aim (Orbit)",
			DepthOfFieldFocusMode::Manual => "Manual",
		};
		let mut picked_mode: Option<DepthOfFieldFocusMode> = None;
		property_row(frame, "Focus Mode", ctx, |frame, vrect| {
			frame.set_next_item_width(vrect.width());
			frame.with_combo(
				"##dof-mode",
				mode_preview,
				ctx.font,
				ctx.font_size,
				|frame| {
					for (mode, label) in [
						(DepthOfFieldFocusMode::Aim, "Aim (Orbit)"),
						(DepthOfFieldFocusMode::Manual, "Manual"),
					] {
						if frame.selectable(
							label,
							shared.view.post.dof_focus_mode == mode,
							SelectableFlags::NONE,
							[0.0; 2],
							ctx.font,
							ctx.font_size,
						) {
							picked_mode = Some(mode);
						}
					}
				},
			);
		});
		if let Some(mode) = picked_mode {
			let before = shared.view.post;
			if mode == DepthOfFieldFocusMode::Manual
				&& shared.view.post.dof_focus_mode != DepthOfFieldFocusMode::Manual
			{
				shared.view.post.dof_focus_distance = shared.view.orbit.camera.aim_distance().max(1.0e-3);
			}
			shared.view.post.dof_focus_mode = mode;
			shared.view.dirty = true;
			shared.record_edit(
				"Focus Mode",
				false,
				JournalKind::Post,
				JournalValue::Post(before),
				JournalValue::Post(shared.view.post),
			);
		}

		let camera = &shared.view.orbit.camera;
		let min_dist = 1.0e-3;
		let aim_dist = camera.aim_distance().max(camera.near().max(min_dist));
		let before = shared.view.post;
		let mut distance = match before.dof_focus_mode {
			DepthOfFieldFocusMode::Aim => aim_dist,
			DepthOfFieldFocusMode::Manual => before.dof_focus_distance,
		};
		let max_dist = (aim_dist * 4.0)
			.clamp(20.0, 500.0)
			.max(aim_dist)
			.max(distance);
		if scalar_row_flags(
			frame,
			"dof-focus-dist",
			"Focus Distance",
			&mut distance,
			min_dist,
			max_dist,
			aim_dist,
			ctx,
			SliderFlags::NONE,
			Some(RowAffix::Picker(&mut shared.dof_picker)),
		) {
			shared.view.post.dof_focus_mode = DepthOfFieldFocusMode::Manual;
			shared.view.post.dof_focus_distance = distance;
			if shared.view.post != before {
				shared.view.dirty = true;
				shared.record_edit(
					"Focus Distance",
					merging,
					JournalKind::Post,
					JournalValue::Post(before),
					JournalValue::Post(shared.view.post),
				);
			}
		}

		for (id, label, lens, min, max, default) in [
			(
				"dof-f-stop",
				"Aperture (f-stop)",
				(|p: &mut ScenePostConfig| &mut p.dof_f_stop) as fn(&mut ScenePostConfig) -> &mut f32,
				1.0,
				22.0,
				defs.dof_f_stop,
			),
			(
				"dof-max-blur",
				"Max Blur (px)",
				|p| &mut p.dof_max_blur_px,
				1.0,
				32.0,
				defs.dof_max_blur_px,
			),
		] {
			let before = shared.view.post;
			if scalar_row(
				frame,
				id,
				label,
				lens(&mut shared.view.post),
				min,
				max,
				default,
				ctx,
			) {
				shared.view.dirty = true;
				shared.record_edit(
					label,
					merging,
					JournalKind::Post,
					JournalValue::Post(before),
					JournalValue::Post(shared.view.post),
				);
			}
		}

		let blades = shared.view.post.dof_aperture_blades;
		let blades_preview = match blades {
			0 => "Circular".to_owned(),
			n => format!("{n} Blades"),
		};
		let mut picked_blades: Option<u32> = None;
		property_row(frame, "Aperture Blades", ctx, |frame, vrect| {
			frame.set_next_item_width(vrect.width());
			frame.with_combo(
				"##dof-blades",
				&blades_preview,
				ctx.font,
				ctx.font_size,
				|frame| {
					for (count, label) in [
						(0_u32, "Circular"),
						(5, "5 Blades"),
						(6, "6 Blades"),
						(7, "7 Blades"),
						(8, "8 Blades"),
					] {
						if frame.selectable(
							label,
							blades == count,
							SelectableFlags::NONE,
							[0.0; 2],
							ctx.font,
							ctx.font_size,
						) {
							picked_blades = Some(count);
						}
					}
				},
			);
		});
		if let Some(count) = picked_blades {
			let before = shared.view.post;
			shared.view.post.dof_aperture_blades = count;
			shared.view.dirty = true;
			shared.record_edit(
				"Aperture Blades",
				false,
				JournalKind::Post,
				JournalValue::Post(before),
				JournalValue::Post(shared.view.post),
			);
		}
	});
}
fn draw_renderer_inspector(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,
	tone_curve: &mut ToneCurve,
	merging: bool,
	ctx: &RowCtx<'_>,
) {
	let (_, name, kind, _) = VIEWPORT_ROWS[2];
	let defaults = ScenePostConfig::default();
	section_card(frame, "rdr-node", "Node", true, ctx, |frame| {
		text_ro_row(frame, "Name", name, ctx);
		text_ro_row(frame, "Type", kind, ctx);
	});
	section_card(
		frame,
		"rdr-ssao",
		"Screen-Space Ambient Occlusion",
		true,
		ctx,
		|frame| {
			post_toggle(frame, shared, "Enabled", |p| &mut p.ambient_occlusion, ctx);
			post_scalars(
				frame,
				shared,
				merging,
				ctx,
				&[
					(
						"Strength",
						|p| &mut p.ambient_occlusion_strength,
						0.0,
						2.0,
						defaults.ambient_occlusion_strength,
					),
					(
						"Radius",
						|p| &mut p.ambient_occlusion_radius,
						0.25,
						4.0,
						defaults.ambient_occlusion_radius,
					),
					(
						"Softness",
						|p| &mut p.ambient_occlusion_softness,
						0.0,
						4.0,
						defaults.ambient_occlusion_softness,
					),
				],
			);
		},
	);
	section_card(
		frame,
		"rdr-ssr",
		"Screen-Space Reflections",
		true,
		ctx,
		|frame| {
			post_toggle(frame, shared, "Enabled", |p| &mut p.ssr, ctx);
			post_scalars(
				frame,
				shared,
				merging,
				ctx,
				&[
					(
						"Strength",
						|p| &mut p.ssr_strength,
						0.0,
						2.0,
						VIEWPORT_SSR_STRENGTH,
					),
					(
						"Max Roughness",
						|p| &mut p.ssr_max_roughness,
						0.05,
						1.0,
						defaults.ssr_max_roughness,
					),
					("Blur", |p| &mut p.ssr_blur, 0.0, 2.0, defaults.ssr_blur),
				],
			);
		},
	);
	section_card(frame, "rdr-gi", "Global Illumination", true, ctx, |frame| {
		post_toggle(frame, shared, "World GI", |p| &mut p.world_gi, ctx);
		post_scalars(
			frame,
			shared,
			merging,
			ctx,
			&[
				(
					"World Strength",
					|p| &mut p.world_gi_strength,
					0.0,
					5.0,
					VIEWPORT_WORLD_GI_STRENGTH,
				),
				(
					"Diffuse Boost",
					|p| &mut p.world_gi_diffuse_boost,
					0.5,
					4.0,
					defaults.world_gi_diffuse_boost,
				),
				(
					"Sky Occlusion",
					|p| &mut p.world_gi_sky_occlusion,
					0.0,
					1.0,
					defaults.world_gi_sky_occlusion,
				),
				(
					"Probe Quality",
					|p| &mut p.world_gi_quality,
					0.5,
					2.0,
					defaults.world_gi_quality,
				),
			],
		);
		let bounces = shared.view.post.world_gi_bounces;
		let bounces_preview = if bounces == 1 {
			"1 Bounce".to_owned()
		} else {
			format!("{bounces} Bounces")
		};
		let mut picked_bounces: Option<u32> = None;
		property_row(frame, "Bounces", ctx, |frame, vrect| {
			frame.set_next_item_width(vrect.width());
			frame.with_combo(
				"##gi-bounces",
				&bounces_preview,
				ctx.font,
				ctx.font_size,
				|frame| {
					for (count, label) in [
						(1_u32, "1 Bounce"),
						(2, "2 Bounces"),
						(3, "3 Bounces"),
						(4, "4 Bounces"),
					] {
						if frame.selectable(
							label,
							bounces == count,
							SelectableFlags::NONE,
							[0.0; 2],
							ctx.font,
							ctx.font_size,
						) {
							picked_bounces = Some(count);
						}
					}
				},
			);
		});
		if let Some(count) = picked_bounces {
			let before = shared.view.post;
			shared.view.post.world_gi_bounces = count;
			record_post_change(shared, "GI Bounces", false, before);
		}
		post_toggle(
			frame,
			shared,
			"Screen-Space GI",
			|p| &mut p.indirect_lighting,
			ctx,
		);
		post_scalars(
			frame,
			shared,
			merging,
			ctx,
			&[
				(
					"Screen Strength",
					|p| &mut p.indirect_strength,
					0.0,
					5.0,
					VIEWPORT_INDIRECT_STRENGTH,
				),
				(
					"Screen Radius",
					|p| &mut p.indirect_radius,
					0.25,
					4.0,
					defaults.indirect_radius,
				),
			],
		);
	});
	section_card(frame, "rdr-tone", "Tone Mapping", true, ctx, |frame| {
		post_toggle(frame, shared, "Enabled", |p| &mut p.tone_mapping, ctx);
		// View-transform operator — mirrors the viewport toolbar's TM dropdown.
		let operator_preview = match shared.view.post.tone_mapping_mode {
			ToneMappingMode::Srgb => "sRGB",
			ToneMappingMode::Aces => "ACES",
			ToneMappingMode::KhronosNeutral => "Khronos Neutral",
		};
		let mut picked_operator = None;
		property_row(frame, "Operator", ctx, |frame, vrect| {
			frame.set_next_item_width(vrect.width());
			frame.with_combo(
				"##tm-mode",
				operator_preview,
				ctx.font,
				ctx.font_size,
				|frame| {
					for (mode, label) in [
						(ToneMappingMode::Srgb, "sRGB"),
						(ToneMappingMode::Aces, "ACES"),
						(ToneMappingMode::KhronosNeutral, "Khronos Neutral"),
					] {
						if frame.selectable(
							label,
							shared.view.post.tone_mapping_mode == mode,
							SelectableFlags::NONE,
							[0.0; 2],
							ctx.font,
							ctx.font_size,
						) {
							picked_operator = Some(mode);
						}
					}
				},
			);
		});
		if let Some(mode) = picked_operator {
			let before = shared.view.post;
			shared.view.post.tone_mapping_mode = mode;
			shared.view.dirty = true;
			shared.record_edit(
				"Tone Mapping",
				false,
				JournalKind::Post,
				JournalValue::Post(before),
				JournalValue::Post(shared.view.post),
			);
		}
		post_toggle(
			frame,
			shared,
			"Auto Exposure",
			|p| &mut p.exposure_auto,
			ctx,
		);
		// The exposure row edits a fixed EV; writing it drops metering
		// (`exposure_auto`), matching the viewport toolbar.
		let before = shared.view.post;
		if scalar_row_signed(
			frame,
			"Exposure",
			"Exposure (EV)",
			&mut shared.view.post.exposure,
			EXPOSURE_EV_MIN,
			EXPOSURE_EV_MAX,
			defaults.exposure,
			ctx,
		) {
			shared.view.post.exposure_auto = false;
			record_post_change(shared, "Exposure", merging, before);
		}
		post_scalars(
			frame,
			shared,
			merging,
			ctx,
			&[(
				"Tone Strength",
				|p| &mut p.tone_mapping_strength,
				0.0,
				1.0,
				VIEWPORT_TONE_MAPPING_STRENGTH,
			)],
		);
		let before = shared.view.post;
		let resolved_exposure = shared.view.resolved_exposure;
		tone_curve.draw(
			frame,
			&mut shared.view.post,
			resolved_exposure,
			ctx.font,
			ctx.font_size,
			ctx.scale,
		);
		record_post_change(shared, "Tone Curve", merging, before);
	});
	section_card(frame, "rdr-post", "Post Effects", true, ctx, |frame| {
		post_toggle(frame, shared, "Enabled", |p| &mut p.enabled, ctx);
		post_toggle(frame, shared, "Sun Flare", |p| &mut p.sun_flare, ctx);
		post_scalars(
			frame,
			shared,
			merging,
			ctx,
			&[
				("Bloom", |p| &mut p.bloom, 0.0, 1.5, VIEWPORT_BLOOM_STRENGTH),
				(
					"Bloom Threshold",
					|p| &mut p.bloom_threshold,
					0.1,
					4.0,
					defaults.bloom_threshold,
				),
				("Vignette", |p| &mut p.vignette, 0.0, 1.0, defaults.vignette),
				(
					"Chroma",
					|p| &mut p.chromatic_aberration,
					0.0,
					0.15,
					defaults.chromatic_aberration,
				),
			],
		);
	});
	section_card(frame, "rdr-msaa", "Anti-Aliasing", true, ctx, |frame| {
		let preview = if shared.view.post.taa {
			"TAA".to_owned()
		} else if shared.view.post.msaa_samples > 1 {
			format!("{}x MSAA", shared.view.post.msaa_samples)
		} else {
			"Off".to_owned()
		};
		let supported = shared.view.supported_msaa.clone();
		#[derive(Clone, Copy, PartialEq, Eq)]
		enum AaPick {
			Off,
			Taa,
			Msaa(u32),
		}
		let current = if shared.view.post.taa {
			AaPick::Taa
		} else if shared.view.post.msaa_samples > 1 {
			AaPick::Msaa(shared.view.post.msaa_samples)
		} else {
			AaPick::Off
		};
		let mut picked: Option<AaPick> = None;
		property_row(frame, "Method", ctx, |frame, vrect| {
			frame.set_next_item_width(vrect.width());
			frame.with_combo("##aa", &preview, ctx.font, ctx.font_size, |frame| {
				if frame.selectable(
					"Off",
					current == AaPick::Off,
					SelectableFlags::NONE,
					[0.0; 2],
					ctx.font,
					ctx.font_size,
				) {
					picked = Some(AaPick::Off);
				}
				if frame.selectable(
					"TAA",
					current == AaPick::Taa,
					SelectableFlags::NONE,
					[0.0; 2],
					ctx.font,
					ctx.font_size,
				) {
					picked = Some(AaPick::Taa);
				}
				for &samples in &supported {
					let item = format!("{samples}x MSAA");
					if frame.selectable(
						&item,
						current == AaPick::Msaa(samples),
						SelectableFlags::NONE,
						[0.0; 2],
						ctx.font,
						ctx.font_size,
					) {
						picked = Some(AaPick::Msaa(samples));
					}
				}
			});
		});
		if let Some(choice) = picked.filter(|&choice| choice != current) {
			let before = shared.view.post;
			match choice {
				AaPick::Off => {
					shared.view.set_taa_enabled(false);
					shared.view.set_msaa_samples(1);
				}
				AaPick::Taa => {
					shared.view.set_taa_enabled(true);
				}
				AaPick::Msaa(samples) => {
					shared.view.set_msaa_samples(samples);
				}
			}
			record_post_change(shared, "Anti-Aliasing", false, before);
		}
	});
}

type PostScalar = (
	&'static str,
	fn(&mut ScenePostConfig) -> &mut f32,
	f32,
	f32,
	f32,
);

fn post_scalars(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,
	merging: bool,
	ctx: &RowCtx<'_>,
	rows: &[PostScalar],
) {
	for &(label, field, min, max, default) in rows {
		let before = shared.view.post;
		if scalar_row(
			frame,
			label,
			label,
			field(&mut shared.view.post),
			min,
			max,
			default,
			ctx,
		) {
			record_post_change(shared, label, merging, before);
		}
	}
}

fn post_toggle(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,
	label: &str,
	field: fn(&mut ScenePostConfig) -> &mut bool,
	ctx: &RowCtx<'_>,
) {
	let before = shared.view.post;
	property_row(frame, label, ctx, |frame, _| {
		if frame.checkbox(
			&format!("##{label}"),
			field(&mut shared.view.post),
			ctx.font,
			ctx.font_size,
		) {
			record_post_change(shared, label, false, before);
		}
	});
}

fn record_post_change(
	shared: &mut EditorState,
	label: &str,
	merging: bool,
	before: ScenePostConfig,
) {
	if before != shared.view.post {
		shared.view.dirty = true;
		shared.record_edit(
			label,
			merging,
			JournalKind::Post,
			JournalValue::Post(before),
			JournalValue::Post(shared.view.post),
		);
	}
}

fn draw_environment_inspector(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,
	ui: &mut Ui<'_>,
	merging: bool,
	ctx: &RowCtx<'_>,
) {
	let (_, name, kind, _) = VIEWPORT_ROWS[1];
	section_card(frame, "env-node", "Node", true, ctx, |frame| {
		text_ro_row(frame, "Name", name, ctx);
		text_ro_row(frame, "Type", kind, ctx);
	});
	section_card(frame, "env-dome", "Environment", true, ctx, |frame| {
		let kinds = [
			(EnvironmentLightType::Physical, "Physical"),
			(EnvironmentLightType::Studio, "Studio"),
			(EnvironmentLightType::Image, "Image"),
		];
		let kind = shared.view.studio.env.kind;
		let preview = match kind {
			EnvironmentLightType::Physical => "Physical",
			EnvironmentLightType::Studio => "Studio",
			EnvironmentLightType::Image => "Image",
		};
		let mut picked: Option<EnvironmentLightType> = None;
		property_row(frame, "Environment Type", ctx, |frame, vrect| {
			frame.set_next_item_width(vrect.width());
			frame.with_combo("##env-kind", preview, ctx.font, ctx.font_size, |frame| {
				for (value, label) in kinds {
					if frame.selectable(
						label,
						kind == value,
						SelectableFlags::NONE,
						[0.0; 2],
						ctx.font,
						ctx.font_size,
					) && kind != value
					{
						picked = Some(value);
					}
				}
			});
		});
		if let Some(kind) = picked {
			let before = shared.view.studio.clone();
			shared.view.studio.set_environment_kind(kind);
			shared.record_studio_change("Environment Type", before, merging);
		}

		match shared.view.studio.env.kind {
			EnvironmentLightType::Physical => {
				let defs = StudioLighting::default().env.physical;
				for (label, lens, min, max, default) in [
					(
						"Sun Elevation",
						(|st: &mut StudioLighting| &mut st.env.physical.sun_elevation_degrees)
							as fn(&mut StudioLighting) -> &mut f32,
						-10.0,
						90.0,
						defs.sun_elevation_degrees,
					),
					(
						"Sun Azimuth",
						|st| &mut st.env.physical.sun_azimuth_degrees,
						-180.0,
						180.0,
						defs.sun_azimuth_degrees,
					),
					(
						"Sun Diameter",
						|st| &mut st.env.physical.sun_angular_diameter_degrees,
						0.1,
						5.0,
						defs.sun_angular_diameter_degrees,
					),
					(
						"Sun Intensity",
						|st| &mut st.env.physical.sun_intensity,
						0.0,
						150000.0,
						defs.sun_intensity,
					),
					(
						"Ground Albedo",
						|st| &mut st.env.physical.ground_albedo,
						0.0,
						1.0,
						defs.ground_albedo,
					),
				] {
					let before = shared.view.studio.clone();
					if scalar_row(
						frame,
						label,
						label,
						lens(&mut shared.view.studio),
						min,
						max,
						default,
						ctx,
					) {
						shared.record_studio_change(label, before, merging);
					}
				}
			}
			EnvironmentLightType::Studio => draw_studio_environment(frame, shared, merging, ctx),
			EnvironmentLightType::Image => draw_environment_image(frame, shared, ui, ctx),
		}

		// Sample the active source with its own energy, yaw, and prefilter level.
		// Physical orders Turbidity between Dome Intensity and Rotation:
		// sun controls → dome energy → atmosphere → framing.
		let mut defs = StudioLighting::default();
		defs.set_environment_kind(kind);
		#[allow(clippy::type_complexity)]
		let env_rows: &[(&str, fn(&mut StudioLighting) -> &mut f32, f32, f32, f32)] =
			if kind == EnvironmentLightType::Physical {
				&[
					(
						"Dome Intensity",
						|st| &mut st.env.intensity,
						0.0,
						4.0,
						defs.env.intensity,
					),
					(
						"Turbidity",
						|st| &mut st.env.physical.turbidity,
						1.7,
						10.0,
						defs.env.physical.turbidity,
					),
					(
						"Rotation",
						|st| &mut st.env.rotation_degrees,
						-180.0,
						180.0,
						defs.env.rotation_degrees,
					),
					("Blur", |st| &mut st.env.blur, 0.0, 1.0, defs.env.blur),
				]
			} else if kind == EnvironmentLightType::Image {
				&[
					(
						"Dome Luminance (cd/m^2)",
						|st| &mut st.env.intensity,
						0.0,
						20000.0,
						defs.env.intensity,
					),
					(
						"Rotation",
						|st| &mut st.env.rotation_degrees,
						-180.0,
						180.0,
						defs.env.rotation_degrees,
					),
					("Blur", |st| &mut st.env.blur, 0.0, 1.0, defs.env.blur),
				]
			} else {
				&[
					(
						"Dome Intensity",
						|st| &mut st.env.intensity,
						0.0,
						4.0,
						defs.env.intensity,
					),
					(
						"Rotation",
						|st| &mut st.env.rotation_degrees,
						-180.0,
						180.0,
						defs.env.rotation_degrees,
					),
					("Blur", |st| &mut st.env.blur, 0.0, 1.0, defs.env.blur),
				]
			};
		for &(label, lens, min, max, default) in env_rows {
			let before = shared.view.studio.clone();
			if scalar_row(
				frame,
				label,
				label,
				lens(&mut shared.view.studio),
				min,
				max,
				default,
				ctx,
			) {
				shared.record_studio_change(label, before, merging);
			}
		}

		let kind = shared.view.studio.env.kind;
		let before = shared.view.studio.clone();
		property_row(frame, "Show Dome", ctx, |frame, _| {
			if frame.checkbox(
				"##show-dome",
				&mut shared.view.studio.env.show_dome,
				ctx.font,
				ctx.font_size,
			) {
				shared.record_studio_change("Show Dome", before, merging);
			}
		});
		if kind == EnvironmentLightType::Studio {
			// Anchor the rig and its lobes to the camera (dynamic, like
			// the shaded preview) or to the world (static, like the sun).
			let before = shared.view.studio.clone();
			property_row(frame, "Follow Camera", ctx, |frame, _| {
				if frame.checkbox(
					"##follow-camera",
					&mut shared.view.studio.env.studio.follow_camera,
					ctx.font,
					ctx.font_size,
				) {
					shared.record_studio_change("Follow Camera", before, merging);
				}
			});
		}
		if kind == EnvironmentLightType::Image {
			if let Some(error) = &shared.environment_error {
				text_ro_row(frame, "Status", error, ctx);
			} else if !shared.view.studio.has_environment() {
				text_ro_row(frame, "Status", "No EXR loaded", ctx);
			}
		}
	});
	section_card(frame, "env-shadows", "Shadows", true, ctx, |frame| {
		let before = shared.view.studio.clone();
		property_row(frame, "Key Shadows", ctx, |frame, _| {
			if frame.checkbox(
				"##key-shadows",
				&mut shared.view.studio.shadows,
				ctx.font,
				ctx.font_size,
			) {
				shared.record_studio_change("Key Shadows", before, merging);
			}
		});
		if !shared.view.supported_shadow_map_resolutions.is_empty() {
			let label = |resolution| match resolution {
				ShadowMapResolution::K1 => "1K (1024)",
				ShadowMapResolution::K2 => "2K (2048)",
				ShadowMapResolution::K4 => "4K (4096)",
			};
			let current = shared.view.studio.shadow_map_resolution;
			let mut picked = current;
			property_row(frame, "Map Resolution", ctx, |frame, rect| {
				frame.set_next_item_width(rect.width());
				frame.with_combo(
					"##shadow-resolution",
					label(current),
					ctx.font,
					ctx.font_size,
					|frame| {
						for &resolution in &shared.view.supported_shadow_map_resolutions {
							if frame.selectable(
								label(resolution),
								current == resolution,
								SelectableFlags::NONE,
								[0.0; 2],
								ctx.font,
								ctx.font_size,
							) {
								picked = resolution;
							}
						}
					},
				);
			});
			if current != picked {
				let before = shared.view.studio.clone();
				shared.view.studio.shadow_map_resolution = picked;
				shared.record_studio_change("Shadow Map Resolution", before, false);
			}
		}
		let before = shared.view.studio.clone();
		property_row(frame, "Ground Shadows", ctx, |frame, _| {
			if frame.checkbox(
				"##ground-shadows",
				&mut shared.view.studio.ground_shadows,
				ctx.font,
				ctx.font_size,
			) {
				shared.record_studio_change("Ground Shadows", before, merging);
			}
		});
		let before = shared.view.studio.clone();
		if scalar_row(
			frame,
			"Ground Softness",
			"Ground Softness",
			&mut shared.view.studio.ground_shadow_softness,
			0.0,
			5.0,
			StudioLighting::default().ground_shadow_softness,
			ctx,
		) {
			shared.record_studio_change("Ground Softness", before, merging);
		}
	});
	section_card(frame, "env-light", "Light", true, ctx, |frame| {
		let before = shared.view.studio.clone();
		property_row(frame, "Emissive Lights", ctx, |frame, _| {
			if frame.checkbox(
				"##emissive-lights",
				&mut shared.view.studio.emissive_lights,
				ctx.font,
				ctx.font_size,
			) {
				shared.record_studio_change("Emissive Lights", before, merging);
			}
		});
	});
}

fn draw_studio_environment(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,
	merging: bool,
	ctx: &RowCtx<'_>,
) {
	let mut defaults = StudioSkyLight::default();
	for (light, color, intensity, lobe) in [
		(
			"Key",
			(|sky: &mut StudioSkyLight| &mut sky.key_color) as fn(&mut StudioSkyLight) -> &mut [f32; 3],
			(|sky: &mut StudioSkyLight| &mut sky.key) as fn(&mut StudioSkyLight) -> &mut f32,
			(|sky: &mut StudioSkyLight| &mut sky.key_lobe_intensity)
				as fn(&mut StudioSkyLight) -> &mut f32,
		),
		(
			"Fill",
			|sky| &mut sky.fill_color,
			|sky| &mut sky.fill,
			|sky| &mut sky.fill_lobe_intensity,
		),
		(
			"Rim",
			|sky| &mut sky.rim_color,
			|sky| &mut sky.rim,
			|sky| &mut sky.rim_lobe_intensity,
		),
	] {
		studio_color_row(
			frame,
			shared,
			&format!("{light} Color"),
			color,
			*color(&mut defaults),
			merging,
			ctx,
		);
		for (property, field, max) in [
			("Intensity (lux)", intensity, 20000.0),
			("Lobe (cd/m^2)", lobe, 16000.0),
		] {
			let label = format!("{light} {property}");
			let before = shared.view.studio.clone();
			if scalar_row(
				frame,
				&label,
				&label,
				field(&mut shared.view.studio.env.studio),
				0.0,
				max,
				*field(&mut defaults),
				ctx,
			) {
				shared.record_studio_change(&label, before, merging);
			}
		}
	}
	studio_color_row(
		frame,
		shared,
		"Sky Color",
		|sky| &mut sky.sky_color,
		defaults.sky_color,
		merging,
		ctx,
	);
	studio_color_row(
		frame,
		shared,
		"Ground Color",
		|sky| &mut sky.ground_color,
		defaults.ground_color,
		merging,
		ctx,
	);
}

fn studio_color_row(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,
	label: &str,
	field: fn(&mut StudioSkyLight) -> &mut [f32; 3],
	default: [f32; 3],
	merging: bool,
	ctx: &RowCtx<'_>,
) {
	let before = shared.view.studio.clone();
	if color_row(
		frame,
		label,
		label,
		field(&mut shared.view.studio.env.studio),
		default,
		ctx,
	) {
		shared.record_studio_change(label, before, merging);
	}
}

fn draw_environment_image(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,
	ui: &mut Ui<'_>,
	ctx: &RowCtx<'_>,
) {
	// Environment EXR path with horizontally clipped input_text + `[…][R]` browse/clear.
	let mut commit_path = false;
	let mut open_dialog = false;
	let env_row_id = frame.id("env-path");
	if ctx.pending_paste_id.get() == env_row_id {
		ctx.pending_paste_id.set(0);
		let pasted = frame.clipboard_text().trim();
		if !pasted.is_empty() {
			shared.environment_path = pasted.to_owned();
			commit_path = true;
		}
	}
	if let Some(path) = ui.take_file_dialog_result() {
		shared.environment_path = path;
		commit_path = true;
	}
	let env_row_rect = property_row(frame, "Environment", ctx, |frame, vrect| {
		let btn_w = (ctx.row_h * 0.9).round();
		let gap = ctx.gap;
		let reset_x = vrect.max()[0] - btn_w;
		let browse_x = reset_x - gap - btn_w;
		let field_w = (browse_x - gap - vrect.min()[0]).max(36.0);
		let style = frame.style().clone();
		frame.input_text(
			"##env-path",
			"Path to .exr…",
			&mut shared.environment_path,
			field_w,
			ctx.font,
			&TextFieldStyle {
				size: ctx.font_size,
				padding: [
					4.0 * ctx.scale,
					((ctx.row_h - ctx.font_size) * 0.5).max(0.0),
				],
				background: style.colors.frame_bg,
				text: style.colors.text,
				hint: style.colors.text_disabled,
				selection: style.colors.text_selected_bg,
				auto_select_all: false,
			},
		);
		if frame.is_item_deactivated_after_edit() {
			commit_path = true;
		}
		let browse_rect = Rect::new(
			[browse_x, vrect.min()[1]],
			[browse_x + btn_w, vrect.max()[1]],
		);
		if small_button(frame, "##env-browse", "…", browse_rect, false, ctx) {
			open_dialog = true;
		}
		let reset_rect = Rect::new([reset_x, vrect.min()[1]], vrect.max());
		if small_button(frame, "##env-reset", "R", reset_rect, false, ctx) {
			shared.environment_path.clear();
			commit_path = true;
		}
	});
	match property_context_menu(frame, "env-path", env_row_rect, true, true, ctx) {
		PropCtxAction::Copy => frame.set_clipboard_text(shared.environment_path.clone()),
		PropCtxAction::Paste => {
			ctx.pending_paste_id.set(env_row_id);
			frame.request_clipboard_read();
		}
		PropCtxAction::Reset => {
			shared.environment_path.clear();
			commit_path = true;
		}
		PropCtxAction::None => {}
	}
	if open_dialog {
		ui.request_file_dialog(FileDialogKind::Environment);
	}
	if commit_path {
		let path = shared.environment_path.trim();
		let result = if path.is_empty() {
			shared.view.studio.set_environment_file(ui.runtime(), None)
		} else {
			shared
				.view
				.studio
				.set_environment_file(ui.runtime(), Some(Path::new(path)))
		};
		match result {
			Ok(()) => {
				shared.environment_error = None;
				shared.view.dirty = true;
			}
			Err(err) => {
				shared.environment_error = Some(err.to_string());
			}
		}
	}
}
