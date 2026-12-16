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
		AlphaMode, CameraFilmback, DepthOfFieldFocusMode, Material, ScenePostConfig, SurfaceMaterial,
	},
	ui::imgui::{
		ColorEditFlags, Context, Display, Font, Key as WidgetKey, MouseCursor, Rect, RoundCorners,
		SelectableFlags, SliderFlags, Style, TextFieldStyle, hex_rgba,
	},
	ui::{PixelRect, Ui, UiCursor},
	vlm::{RotationOrder, Vec3},
};

use crate::editor::controller::{
	EditorState, JournalKind, JournalValue, ModelSelection, VIEWPORT_ROWS, node_icon, node_label,
};
use oa::{
	ui::imgui::{BakedFont, WidgetTextInput, mouse_button},
	viewer::viewport_mode::{
		DEFAULT_JOINT_RADIUS, EXPOSURE_MAX, EXPOSURE_MIN, StudioLighting, VIEWPORT_BLOOM_STRENGTH,
		VIEWPORT_INDIRECT_STRENGTH, VIEWPORT_SSR_STRENGTH, VIEWPORT_TONE_MAPPING_STRENGTH,
		VIEWPORT_WORLD_GI_STRENGTH,
	},
};

pub(in crate::editor) struct ImguiProperties {
	context: Context,
	font: Option<BakedFont>,
	rect: PixelRect,
	owns_press: bool,
	pending_paste_id: u32,
	text_input: WidgetTextInput,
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

		let scroll_w = (clip.width() - pad * 2.0).max(1.0);
		let scroll_h = (clip.height() - pad * 2.0).max(1.0);
		let scroll_origin = [clip.min()[0] + pad, clip.min()[1] + pad];
		frame.set_cursor(scroll_origin);
		frame.with_child("##properties_scroll", [scroll_w, scroll_h], |frame| {
			frame.set_layout(scroll_origin, [4.0 * scale, 3.0 * scale]);
			let selection = shared.selected.clone();
			match selection {
				ModelSelection::Empty => {}
				ModelSelection::Nodes(nodes) => {
					if nodes.len() == 1 {
						draw_node_inspector(frame, shared, nodes[0], merging, &ctx);
					} else if nodes.len() > 1 {
						draw_multi_node_inspector(frame, shared, &nodes, merging, &ctx);
					}
				}
				ModelSelection::Camera => {
					draw_camera_inspector(frame, shared, merging, &ctx);
				}
				ModelSelection::Studio => {
					draw_ibl_inspector(frame, shared, ui, merging, &ctx);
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
	let avail_w = frame.content_region_avail()[0].max(40.0);
	let row_rect = frame.item_rect([avail_w, ctx.row_h]);
	if ctx.row_drawn.replace(true) {
		let sep_y = row_rect.min()[1] - (2.0 * ctx.scale).round().max(1.0);
		frame.filled_rect(
			Rect::new([row_rect.min()[0], sep_y], [row_rect.max()[0], sep_y + 1.0]),
			ctx.font.white_texel(),
			ctx.sep_col,
		);
	}
	let label_w = (avail_w / 3.0).trunc();
	let gap = (6.0 * ctx.scale).round();
	let label_rect = Rect::new(
		row_rect.min(),
		[
			(row_rect.min()[0] + label_w - gap).max(row_rect.min()[0]),
			row_rect.max()[1],
		],
	);
	if !label.is_empty() {
		frame.label_ellipsis(
			label,
			ctx.font,
			ctx.font_size,
			label_rect,
			[1.0, 0.5],
			ctx.text_col,
		);
	}
	let value_rect = Rect::new(
		[row_rect.min()[0] + label_w, row_rect.min()[1]],
		row_rect.max(),
	);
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
	let mut edited = false;
	let row_id = frame.id(id);
	if ctx.pending_paste_id.get() == row_id {
		ctx.pending_paste_id.set(0);
		if let Some(parsed) = parse_scalar(frame.clipboard_text()) {
			*value = parsed.clamp(min, max);
			edited = true;
		}
	}
	let row_rect = property_row(frame, label, ctx, |frame, vrect| {
		let btn_w = (ctx.row_h * 0.9).round();
		let gap = ctx.gap;
		let reset_x = vrect.max()[0] - btn_w;
		let plus_x = reset_x - gap - btn_w;
		let minus_x = plus_x - gap - btn_w;
		let field_max_x = (minus_x - gap).max(vrect.min()[0] + 24.0);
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
			SliderFlags::ALWAYS_CLAMP,
			ctx.font,
			ctx.font_size,
		) || *value != before_val
		{
			edited = true;
		}
		let step = (max - min) * 0.01;
		let minus_rect = Rect::new([minus_x, vrect.min()[1]], [minus_x + btn_w, vrect.max()[1]]);
		let plus_rect = Rect::new([plus_x, vrect.min()[1]], [plus_x + btn_w, vrect.max()[1]]);
		let reset_rect = Rect::new([reset_x, vrect.min()[1]], vrect.max());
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
		let reset_x = vrect.max()[0] - btn_w;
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
		let reset_rect = Rect::new([reset_x, vrect.min()[1]], vrect.max());
		if small_button(frame, &format!("{id}##reset"), "R", reset_rect, false, ctx) {
			*value = default;
			edited = true;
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
	let row_rect = property_row(frame, label, ctx, |frame, vrect| {
		let btn_w = (ctx.row_h * 0.9).round();
		let gap = ctx.gap;
		let reset_x = vrect.max()[0] - btn_w;
		let field_w = (reset_x - gap - vrect.min()[0]).max(36.0);
		let n = channels.len();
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
		let reset_rect = Rect::new([reset_x, vrect.min()[1]], vrect.max());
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
		let reset_x = vrect.max()[0] - btn_w;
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
		let reset_rect = Rect::new([reset_x, vrect.min()[1]], vrect.max());
		if small_button(frame, &format!("{id}##reset"), "R", reset_rect, false, ctx) {
			*rgb = default;
			edited = true;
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

fn draw_node_inspector(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,
	index: usize,
	merging: bool,
	ctx: &RowCtx<'_>,
) {
	let node = &shared.view.asset.scene().nodes[index];
	let node_id = node.id;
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
		node_icon(node, shared.rows[index].has_children).1
	};
	let material_id = node.material;

	section_card(frame, "node", "Node", true, ctx, |frame| {
		text_ro_row(frame, "Name", &name, ctx);
		text_ro_row(frame, "Namespace", &namespace_label, ctx);
		text_ro_row(frame, "Type", kind, ctx);
	});

	if let Some(skel_idx) = owning_skel {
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

	if let Some((skel_idx, joint_idx)) = joint_ref {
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
				if scalar_row(
					frame,
					"##joint-radius",
					"Radius",
					&mut shared.view.joint_radius,
					0.0,
					5.0,
					DEFAULT_JOINT_RADIUS,
					ctx,
				) {
					shared.view.dirty = true;
				}
			});
		}
	}

	let mut node_edits = Vec::new();
	let mut vis_edit = None;
	let mut changed = false;

	section_card(frame, "transform", "Transform", true, ctx, |frame| {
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
		let mut visible = shared.view.asset.scene().nodes[index].visible;
		property_row(frame, "Visible", ctx, |frame, _| {
			if frame.checkbox("##node-visible", &mut visible, ctx.font, ctx.font_size) {
				shared.view.asset.set_visible(index, visible);
				vis_edit = Some(visible);
				changed = true;
			}
		});
	});

	let had_tr_edits = !node_edits.is_empty();
	for (label, undo, redo) in node_edits {
		shared.record_edit(
			&label,
			merging,
			JournalKind::Transform(node_id),
			JournalValue::Transform(Box::new(undo)),
			JournalValue::Transform(Box::new(redo)),
		);
	}
	if had_tr_edits {
		shared.view.asset.sync_skeletons_from_scene();
		shared.refresh_row_bounds();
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

	let mut mat_edits = Vec::new();
	if let Some(mat_id) = material_id
		&& let Some(material) = shared.view.asset.material_mut(mat_id)
	{
		section_card(frame, "material", "Material", true, ctx, |frame| {
			text_ro_row(frame, "Name", &material.name, ctx);
			if let Material::Surface(surface) = &mut material.data {
				draw_surface_material_groups(frame, surface, &mut changed, &mut mat_edits, ctx);
			}
		});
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

fn draw_multi_node_inspector(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,
	nodes: &[usize],
	merging: bool,
	ctx: &RowCtx<'_>,
) {
	let (has_transform, has_material) = common_node_tabs(shared, nodes);
	if !has_transform {
		return;
	}
	let primary = *nodes.last().expect("multi-selection is non-empty");
	let first_kind = node_icon(
		&shared.view.asset.scene().nodes[nodes[0]],
		shared.rows[nodes[0]].has_children,
	)
	.1;
	let common_kind = if nodes.iter().all(|&i| {
		node_icon(
			&shared.view.asset.scene().nodes[i],
			shared.rows[i].has_children,
		)
		.1 == first_kind
	}) {
		first_kind
	} else {
		"Mixed"
	};
	let count_label = format!("{} nodes", nodes.len());

	section_card(frame, "node", "Node", true, ctx, |frame| {
		text_ro_row(frame, "Selected", &count_label, ctx);
		text_ro_row(frame, "Type", common_kind, ctx);
	});

	type TransformSnapshot = Vec<(oa::render::SceneNodeId, oa::Transform)>;
	type VisibleSnapshot = Vec<(oa::render::SceneNodeId, bool)>;
	let mut multi_tr_edits: Vec<(String, TransformSnapshot, TransformSnapshot)> = Vec::new();
	let mut multi_vis_edit: Option<(VisibleSnapshot, VisibleSnapshot)> = None;
	let mut changed = false;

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

	let had_multi_tr = !multi_tr_edits.is_empty();
	for (label, undo, redo) in multi_tr_edits {
		shared.record_edit(
			&label,
			merging,
			JournalKind::MultiTransform,
			JournalValue::MultiTransform(undo),
			JournalValue::MultiTransform(redo),
		);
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

	// Material card is shown ONLY when every selected node carries a SurfaceMaterial.
	if has_material {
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
				section_card(frame, "material", "Material", true, ctx, |frame| {
					text_ro_row(frame, "Name", &material.name, ctx);
					if let Material::Surface(surface) = &mut material.data {
						draw_surface_material_groups(frame, surface, &mut changed, &mut mat_edits, ctx);
					}
				});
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
				section_card(frame, "material", "Material", true, ctx, |frame| {
					text_ro_row(frame, "Name", &mat_label, ctx);
					draw_surface_material_groups(frame, &mut proxy, &mut proxy_changed, &mut mat_edits, ctx);
				});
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
	sync!(specular_tint);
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
				"Specular Tint",
				surface,
				|s| &mut s.specular_tint,
				defs.specular_tint,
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
				surface.specular_tint = defs.specular_tint;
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
				shared.view.post.dof_focus_distance =
					shared.view.orbit.camera.aim_distance().clamp(0.05, 500.0);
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

		let aim_dist = shared.view.orbit.camera.aim_distance();
		match shared.view.post.dof_focus_mode {
			DepthOfFieldFocusMode::Aim => {
				let readout = format!("{aim_dist:.2} m");
				text_ro_row(frame, "Focus Distance", &readout, ctx);
			}
			DepthOfFieldFocusMode::Manual => {
				let before = shared.view.post;
				let max_dist = (aim_dist * 4.0).clamp(20.0, 500.0);
				if scalar_row(
					frame,
					"dof-focus-dist",
					"Focus Distance",
					&mut shared.view.post.dof_focus_distance,
					0.05,
					max_dist,
					aim_dist.clamp(0.05, max_dist),
					ctx,
				) {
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
	section_card(frame, "cam-post", "Post", true, ctx, |frame| {
		let defs = ScenePostConfig::default();
		for (label, lens, min, max, default) in [
			(
				"Exposure",
				(|p: &mut ScenePostConfig| &mut p.exposure) as fn(&mut ScenePostConfig) -> &mut f32,
				EXPOSURE_MIN,
				EXPOSURE_MAX,
				defs.exposure,
			),
			(
				"Tone Strength",
				|p| &mut p.tone_mapping_strength,
				0.0,
				1.0,
				VIEWPORT_TONE_MAPPING_STRENGTH,
			),
			("Vignette", |p| &mut p.vignette, 0.0, 1.0, defs.vignette),
			(
				"Chroma",
				|p| &mut p.chromatic_aberration,
				0.0,
				0.15,
				defs.chromatic_aberration,
			),
			(
				"SSAO Strength",
				|p| &mut p.ambient_occlusion_strength,
				0.0,
				2.0,
				defs.ambient_occlusion_strength,
			),
			(
				"SSAO Radius",
				|p| &mut p.ambient_occlusion_radius,
				0.25,
				4.0,
				defs.ambient_occlusion_radius,
			),
			(
				"SSAO Softness",
				|p| &mut p.ambient_occlusion_softness,
				0.0,
				4.0,
				defs.ambient_occlusion_softness,
			),
			("Bloom", |p| &mut p.bloom, 0.0, 1.5, VIEWPORT_BLOOM_STRENGTH),
			(
				"Bloom Threshold",
				|p| &mut p.bloom_threshold,
				0.1,
				4.0,
				defs.bloom_threshold,
			),
			(
				"SR Strength",
				|p| &mut p.ssr_strength,
				0.0,
				2.0,
				VIEWPORT_SSR_STRENGTH,
			),
			(
				"SR Max Roughness",
				|p| &mut p.ssr_max_roughness,
				0.05,
				1.0,
				defs.ssr_max_roughness,
			),
		] {
			let before = shared.view.post;
			if scalar_row(
				frame,
				label,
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
		for (label, lens) in [
			(
				"Post FX",
				(|p: &mut ScenePostConfig| &mut p.enabled) as fn(&mut ScenePostConfig) -> &mut bool,
			),
			("Tone Mapping", |p| &mut p.tone_mapping),
			("SSAO", |p| &mut p.ambient_occlusion),
			("Screen Reflections", |p| &mut p.ssr),
		] {
			let before = shared.view.post;
			property_row(frame, label, ctx, |frame, _| {
				if frame.checkbox(
					&format!("##{label}"),
					lens(&mut shared.view.post),
					ctx.font,
					ctx.font_size,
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
			});
		}
		if !shared.view.supported_msaa.is_empty() {
			let preview = if shared.view.post.msaa_samples > 1 {
				format!("{}x", shared.view.post.msaa_samples)
			} else {
				"Off".to_owned()
			};
			let supported = shared.view.supported_msaa.clone();
			let mut picked: Option<u32> = None;
			property_row(frame, "MSAA", ctx, |frame, vrect| {
				frame.set_next_item_width(vrect.width());
				frame.with_combo("##msaa", &preview, ctx.font, ctx.font_size, |frame| {
					if frame.selectable(
						"Off",
						shared.view.post.msaa_samples <= 1,
						SelectableFlags::NONE,
						[0.0; 2],
						ctx.font,
						ctx.font_size,
					) {
						picked = Some(1);
					}
					for &samples in &supported {
						let item = format!("{samples}x");
						if frame.selectable(
							&item,
							shared.view.post.msaa_samples == samples,
							SelectableFlags::NONE,
							[0.0; 2],
							ctx.font,
							ctx.font_size,
						) {
							picked = Some(samples);
						}
					}
				});
			});
			if let Some(samples) = picked {
				let before = shared.view.post;
				shared.view.set_msaa_samples(samples);
				shared.view.dirty = true;
				shared.record_edit(
					"MSAA",
					false,
					JournalKind::Post,
					JournalValue::Post(before),
					JournalValue::Post(shared.view.post),
				);
			}
		}
	});
}

fn draw_ibl_inspector(
	frame: &mut oa::ui::imgui::Frame<'_>,
	shared: &mut EditorState,

	ui: &mut Ui<'_>,
	merging: bool,
	ctx: &RowCtx<'_>,
) {
	let (_, name, kind, _) = VIEWPORT_ROWS[1];
	section_card(frame, "ibl-node", "Node", true, ctx, |frame| {
		text_ro_row(frame, "Name", name, ctx);
		text_ro_row(frame, "Type", kind, ctx);
	});
	section_card(frame, "ibl-light", "Light", true, ctx, |frame| {
		let defs = StudioLighting::default();
		for (label, lens, min, max, default) in [
			(
				"Key",
				(|st: &mut StudioLighting| &mut st.key) as fn(&mut StudioLighting) -> &mut f32,
				0.0,
				8.0,
				defs.key,
			),
			("Fill", |st| &mut st.fill, 0.0, 8.0, defs.fill),
			("Rim", |st| &mut st.rim, 0.0, 8.0, defs.rim),
			("Dome", |st| &mut st.dome, 0.0, 4.0, defs.dome),
			(
				"Ground Softness",
				|st| &mut st.ground_shadow_softness,
				0.0,
				5.0,
				defs.ground_shadow_softness,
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
				shared.view.dirty = true;
				shared.record_edit(
					label,
					merging,
					JournalKind::Studio,
					JournalValue::Studio(before),
					JournalValue::Studio(shared.view.studio.clone()),
				);
			}
		}
		for (label, lens) in [
			(
				"Key Shadows",
				(|st: &mut StudioLighting| &mut st.shadows) as fn(&mut StudioLighting) -> &mut bool,
			),
			("Ground Shadows", |st| &mut st.ground_shadows),
			("Emissive Lights", |st| &mut st.emissive_lights),
		] {
			let before = shared.view.studio.clone();
			property_row(frame, label, ctx, |frame, _| {
				if frame.checkbox(
					&format!("##{label}"),
					lens(&mut shared.view.studio),
					ctx.font,
					ctx.font_size,
				) {
					shared.view.dirty = true;
					shared.record_edit(
						label,
						merging,
						JournalKind::Studio,
						JournalValue::Studio(before),
						JournalValue::Studio(shared.view.studio.clone()),
					);
				}
			});
		}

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
			ui.request_file_dialog();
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
		let status = if let Some(err) = &shared.environment_error {
			err.as_str()
		} else if shared.view.studio.has_environment() {
			"EXR active"
		} else {
			"Procedural dome"
		};
		text_ro_row(frame, "Status", status, ctx);
	});
	section_card(frame, "ibl-gi", "Global Illumination", true, ctx, |frame| {
		let defs = ScenePostConfig::default();
		for (label, lens) in [
			(
				"World GI",
				(|p: &mut ScenePostConfig| &mut p.world_gi) as fn(&mut ScenePostConfig) -> &mut bool,
			),
			("Screen-Space GI", |p| &mut p.indirect_lighting),
		] {
			let before = shared.view.post;
			property_row(frame, label, ctx, |frame, _| {
				if frame.checkbox(
					&format!("##{label}"),
					lens(&mut shared.view.post),
					ctx.font,
					ctx.font_size,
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
			});
		}
		for (label, lens, min, max, default) in [
			(
				"World GI Strength",
				(|p: &mut ScenePostConfig| &mut p.world_gi_strength)
					as fn(&mut ScenePostConfig) -> &mut f32,
				0.0,
				2.5,
				VIEWPORT_WORLD_GI_STRENGTH,
			),
			(
				"SSGI Strength",
				|p| &mut p.indirect_strength,
				0.0,
				2.0,
				VIEWPORT_INDIRECT_STRENGTH,
			),
			(
				"SSGI Radius",
				|p| &mut p.indirect_radius,
				0.25,
				4.0,
				defs.indirect_radius,
			),
		] {
			let before = shared.view.post;
			if scalar_row(
				frame,
				label,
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
	});
}
