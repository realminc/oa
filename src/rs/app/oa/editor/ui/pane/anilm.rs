//! Native Dear ImGui AniLM prompt-to-animation pane for `oa edit`.
//!
//! Styled after the Dark Modern `Properties` pane:
//! - Full-width collapsible `Prompt` card with a multiline text editor
//!   (`Enter` for newlines, `Ctrl+Enter` to generate).
//! - Collapsible `AniLM` card with `New Skeleton` toggle, `Length (s)` field,
//!   `Seed` field with square `Rnd` / `R` controls, square `Generate` /
//!   `Cancel` buttons, and a live status line.

use std::{cell::Cell, time::Instant};

use oa::{
	Error, InputEvent, InputEventKind, Key as InputKey, Result,
	ui::{
		PixelRect, Ui, UiCursor,
		imgui::{
			BakedFont, Context, Display, Font, Key as WidgetKey, MouseButton, MouseCursor, Rect,
			RoundCorners, SliderFlags, Style, TextFieldStyle, WidgetTextInput, hex_rgba, mouse_button,
		},
	},
};

use crate::editor::{anilm::AnilmJobRequest, controller::EditorState};

const DEFAULT_TEMPERATURE: f32 = 0.7;
const DEFAULT_CFG_SCALE: f32 = 1.5;
const DEFAULT_SEED: u64 = 42;
const DEFAULT_LENGTH_SECS: f32 = 5.0;
const MIN_LENGTH_SECS: f32 = 0.4;
const MAX_LENGTH_SECS: f32 = 25.6;
/// 1 AniLM motion token = 4 frames @ 20 FPS = 0.2 seconds.
const LENGTH_STEP_SECS: f32 = 0.2;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::editor) enum StatusTone {
	Muted,
	Success,
	Error,
}

pub(in crate::editor) struct ImguiAnilm {
	context: Context,
	font: Option<BakedFont>,
	rect: PixelRect,
	owns_press: bool,
	text_input: WidgetTextInput,
	prompt: String,
	new_skeleton: bool,
	length_secs: f32,
	seed: u64,
	seed_text: String,
	rng_state: u64,
	submit_on_ctrl_enter: bool,
	status: Option<(String, StatusTone)>,
}

impl ImguiAnilm {
	pub(in crate::editor) fn new() -> Self {
		let seed_mix = Instant::now().elapsed().as_nanos() as u64 ^ 0x9E37_79B9_7F4A_7C15;
		Self {
			context: Context::new("AniLM"),
			font: None,
			rect: PixelRect::default(),
			owns_press: false,
			text_input: WidgetTextInput::default(),
			prompt: String::new(),
			new_skeleton: false,
			length_secs: DEFAULT_LENGTH_SECS,
			seed: DEFAULT_SEED,
			seed_text: DEFAULT_SEED.to_string(),
			rng_state: seed_mix.wrapping_add(DEFAULT_SEED),
			submit_on_ctrl_enter: false,
			status: None,
		}
	}

	pub(in crate::editor) fn owns_press(&self) -> bool {
		self.owns_press || self.context.has_open_popup()
	}

	pub(in crate::editor) fn blur(&mut self) {
		self.text_input.blur(&mut self.context);
		self.owns_press = false;
		self.submit_on_ctrl_enter = false;
	}

	pub(in crate::editor) fn set_status(&mut self, message: impl Into<String>, tone: StatusTone) {
		self.status = Some((message.into(), tone));
	}

	#[allow(dead_code)]
	pub(in crate::editor) fn prompt(&self) -> &str {
		&self.prompt
	}

	#[allow(dead_code)]
	pub(in crate::editor) fn length_secs(&self) -> f32 {
		self.length_secs
	}

	#[allow(dead_code)]
	pub(in crate::editor) fn seed(&self) -> u64 {
		self.seed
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
		let was_editing = self.text_input.editing(&self.context);
		let handled = self
			.text_input
			.handle(&mut self.context, event, true, clipboard);
		if was_editing
			&& event.kind == InputEventKind::KeyDown
			&& event.ctrl()
			&& matches!(event.key, InputKey::Return | InputKey::KpEnter)
			&& !event.key_repeat
		{
			self.submit_on_ctrl_enter = true;
		}
		handled
	}

	pub(in crate::editor) fn take_clipboard_write(&mut self) -> Option<String> {
		self.context.take_clipboard_write()
	}

	fn next_random_seed(&mut self) -> u64 {
		let mut z = self
			.rng_state
			.wrapping_add(0x9E37_79B9_7F4A_7C15)
			.wrapping_add(self.seed);
		self.rng_state = z;
		z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
		z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
		(z ^ (z >> 31)) % 1_000_000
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
		let mut style = Style::dark_modern().scaled(scale);
		style.frame_rounding = 0.0;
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
		frame.filled_rect(clip, font.white_texel(), style.colors.window_bg);

		let row_h = (22.0 * scale).round().max(font_size + 6.0);
		let ctx = RowCtx {
			font,
			font_size,
			row_h,
			gap: (4.0 * scale).round(),
			scale,
			indent: (3.0 * scale).round(),
			card_pad: (4.0 * scale).round(),
			body_bg: hex_rgba(0x2323_23FF),
			sep_col: style.colors.separator,
			text_col: style.colors.text,
			muted_col: style.colors.text_disabled,
			rounding: (3.0 * scale).round(),
			border_col: style.colors.border,
			btn_colors: [
				style.colors.button,
				style.colors.button_hovered,
				style.colors.button_active,
			],
			row_drawn: Cell::new(false),
		};

		let running = shared.anilm_client.is_running();
		let active_phase = shared.anilm_client.active_phase();
		let model_label = shared.anilm_client.model_label().map(str::to_owned);
		let can_generate = !running && !self.prompt.trim().is_empty();
		let mut trigger_generate = std::mem::take(&mut self.submit_on_ctrl_enter) && can_generate;
		let mut trigger_cancel = false;
		let mut randomize_seed = false;

		let scroll_w = (clip.width() - pad * 2.0).max(1.0);
		let scroll_h = (clip.height() - pad * 2.0).max(1.0);
		let scroll_origin = [clip.min()[0] + pad, clip.min()[1] + pad];
		frame.set_cursor(scroll_origin);
		frame.with_child("##anilm_scroll", [scroll_w, scroll_h], |frame| {
			frame.set_layout(scroll_origin, [4.0 * scale, 4.0 * scale]);

			// Full-width collapsible Prompt card (like Transform / Shape in Properties).
			section_card(frame, "anilm_prompt_card", "Prompt", true, &ctx, |frame| {
				let frame_style = frame.style().clone();
				let avail_w = frame.content_region_avail()[0].max(64.0);
				let line_h = (ctx.font_size + 2.0).max(1.0);
				let box_pad_x = (6.0 * ctx.scale).round();
				let box_pad_y = (5.0 * ctx.scale).round();
				let box_h = (line_h * 5.0 + box_pad_y * 2.0).round();
				let prompt_start = frame.cursor();
				frame.input_text_multiline(
					"##anilm-prompt",
					&mut self.prompt,
					[avail_w, box_h],
					ctx.font,
					&TextFieldStyle {
						size: ctx.font_size,
						padding: [box_pad_x, box_pad_y],
						background: frame_style.colors.frame_bg,
						text: frame_style.colors.text,
						hint: frame_style.colors.text_disabled,
						selection: frame_style.colors.text_selected_bg,
						auto_select_all: false,
					},
				);
				if self.prompt.is_empty() {
					let hint_rect = Rect::new(
						[prompt_start[0] + box_pad_x, prompt_start[1] + box_pad_y],
						[
							prompt_start[0] + avail_w - box_pad_x,
							prompt_start[1] + box_pad_y + line_h,
						],
					);
					frame.label_ellipsis(
						"Describe motion… (Ctrl+Enter to generate)",
						ctx.font,
						ctx.font_size,
						hint_rect,
						[0.0, 0.5],
						ctx.muted_col,
					);
				}
			});

			// Generation settings + actions card.
			section_card(frame, "anilm_settings", "AniLM", true, &ctx, |frame| {
				property_row(frame, "New Skeleton", &ctx, |frame, vrect| {
					let _ = frame.checkbox(
						"##anilm-new-skel",
						&mut self.new_skeleton,
						ctx.font,
						ctx.font_size,
					);
					let hint = if self.new_skeleton {
						"Create new rig each run"
					} else {
						"Reuse existing rig"
					};
					let hint_x = (vrect.min()[0] + ctx.row_h + ctx.gap).min(vrect.max()[0]);
					let hint_rect = Rect::new([hint_x, vrect.min()[1]], vrect.max());
					if hint_rect.width() > 24.0 {
						frame.label_ellipsis(
							hint,
							ctx.font,
							ctx.font_size,
							hint_rect,
							[0.0, 0.5],
							ctx.muted_col,
						);
					}
				});

				// Max animation length (seconds) when the prompt doesn't terminate earlier.
				property_row(frame, "Length (s)", &ctx, |frame, vrect| {
					let btn_w = (ctx.row_h * 0.9).round();
					let gap = ctx.gap;
					let reset_x = vrect.max()[0] - btn_w;
					let plus_x = reset_x - gap - btn_w;
					let minus_x = plus_x - gap - btn_w;
					let field_max_x = (minus_x - gap).max(vrect.min()[0] + 32.0);
					let field_rect = Rect::new(vrect.min(), [field_max_x, vrect.max()[1]]);
					let row_id = frame.id("##anilm-length");
					let _ = frame.input_f32_ctrl_drag_in_rect(
						row_id,
						field_rect,
						&mut self.length_secs,
						0.0,
						MIN_LENGTH_SECS,
						MAX_LENGTH_SECS,
						1,
						SliderFlags::ALWAYS_CLAMP,
						ctx.font,
						ctx.font_size,
					);
					let minus_rect = Rect::new([minus_x, vrect.min()[1]], [minus_x + btn_w, vrect.max()[1]]);
					if square_small_button(frame, "##anilm-len-dec", "-", minus_rect, true, &ctx) {
						self.length_secs =
							(self.length_secs - LENGTH_STEP_SECS).clamp(MIN_LENGTH_SECS, MAX_LENGTH_SECS);
					}
					let plus_rect = Rect::new([plus_x, vrect.min()[1]], [plus_x + btn_w, vrect.max()[1]]);
					if square_small_button(frame, "##anilm-len-inc", "+", plus_rect, true, &ctx) {
						self.length_secs =
							(self.length_secs + LENGTH_STEP_SECS).clamp(MIN_LENGTH_SECS, MAX_LENGTH_SECS);
					}
					let reset_rect = Rect::new([reset_x, vrect.min()[1]], vrect.max());
					if square_small_button(frame, "##anilm-len-reset", "R", reset_rect, false, &ctx) {
						self.length_secs = DEFAULT_LENGTH_SECS;
					}
				});

				// Deterministic seed control with square Rnd + Reset buttons.
				property_row(frame, "Seed", &ctx, |frame, vrect| {
					let reset_w = (ctx.row_h * 0.9).round();
					let rnd_w = (ctx.row_h * 1.65).round();
					let gap = ctx.gap;
					let reset_x = vrect.max()[0] - reset_w;
					let rnd_x = reset_x - gap - rnd_w;
					let field_w = (rnd_x - gap - vrect.min()[0]).max(32.0);
					let frame_style = frame.style().clone();
					frame.input_text(
						"##anilm-seed",
						"42",
						&mut self.seed_text,
						field_w,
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
							auto_select_all: true,
						},
					);
					if let Ok(parsed) = self.seed_text.trim().parse::<u64>() {
						self.seed = parsed;
					} else if frame.is_item_deactivated_after_edit() {
						self.seed_text = self.seed.to_string();
					}
					let rnd_rect = Rect::new([rnd_x, vrect.min()[1]], [rnd_x + rnd_w, vrect.max()[1]]);
					if square_small_button(frame, "##anilm-seed-rnd", "Rnd", rnd_rect, false, &ctx) {
						randomize_seed = true;
					}
					let reset_rect = Rect::new([reset_x, vrect.min()[1]], vrect.max());
					if square_small_button(frame, "##anilm-seed-reset", "R", reset_rect, false, &ctx) {
						self.seed = DEFAULT_SEED;
						self.seed_text = DEFAULT_SEED.to_string();
					}
				});

				// Square Generate and Cancel buttons.
				let btn_h = (26.0 * ctx.scale).round().max(ctx.row_h);
				let avail_w = frame.content_region_avail()[0].max(80.0);
				let actions_rect = frame.item_rect([avail_w, btn_h]);
				if ctx.row_drawn.replace(true) {
					let sep_y = actions_rect.min()[1] - (2.0 * ctx.scale).round().max(1.0);
					frame.filled_rect(
						Rect::new(
							[actions_rect.min()[0], sep_y],
							[actions_rect.max()[0], sep_y + 1.0],
						),
						ctx.font.white_texel(),
						ctx.sep_col,
					);
				}
				let half_w = ((avail_w - ctx.gap) * 0.5).floor().max(36.0);
				let gen_rect = Rect::new(
					actions_rect.min(),
					[actions_rect.min()[0] + half_w, actions_rect.max()[1]],
				);
				let cancel_rect = Rect::new(
					[gen_rect.max()[0] + ctx.gap, actions_rect.min()[1]],
					actions_rect.max(),
				);
				let gen_label = if running { "Generating…" } else { "Generate" };
				if square_action_button(
					frame,
					"##anilm-generate",
					gen_label,
					gen_rect,
					can_generate,
					true,
					&ctx,
				) {
					trigger_generate = true;
				}
				if square_action_button(
					frame,
					"##anilm-cancel",
					"Cancel",
					cancel_rect,
					running,
					false,
					&ctx,
				) {
					trigger_cancel = true;
				}

				// Compact status line.
				let (status_text, status_col) = if let Some((phase, secs)) = active_phase {
					(format!("{phase} ({secs:.1}s)"), hex_rgba(0x7FB4_FFFF))
				} else if let Some((ref text, tone)) = self.status {
					let col = match tone {
						StatusTone::Muted => ctx.muted_col,
						StatusTone::Success => hex_rgba(0x88D4_98FF),
						StatusTone::Error => hex_rgba(0xF080_80FF),
					};
					(text.clone(), col)
				} else if let Some(ref label) = model_label {
					let max_frames = length_to_tokens(self.length_secs) * 4;
					(
						format!("Ready · {label} · max {max_frames}f"),
						ctx.muted_col,
					)
				} else {
					(
						"No model found (train demo-4m or set OA_ANILM_MODEL)".to_owned(),
						hex_rgba(0xE8B8_6BFF),
					)
				};
				let status_rect = frame.item_rect([avail_w, (ctx.font_size + 6.0 * ctx.scale).round()]);
				frame.label_ellipsis(
					&status_text,
					ctx.font,
					(ctx.font_size * 0.92).max(9.0),
					status_rect,
					[0.0, 0.5],
					status_col,
				);
			});
		});

		let requested_cursor = frame.mouse_cursor();
		ui.draw_imgui(frame, |id| font_owner.resolve(id))?;
		if requested_cursor == MouseCursor::ResizeEW {
			ui.set_cursor(UiCursor::ResizeHorizontal);
		}
		self.text_input.finish_frame(&self.context, ui, scale);

		if randomize_seed {
			self.seed = self.next_random_seed();
			self.seed_text = self.seed.to_string();
		}
		if trigger_cancel {
			shared.anilm_client.cancel();
			self.set_status("Cancelled", StatusTone::Muted);
		} else if trigger_generate {
			if let Ok(parsed) = self.seed_text.trim().parse::<u64>() {
				self.seed = parsed;
			}
			self.seed_text = self.seed.to_string();
			let request = AnilmJobRequest {
				prompt: self.prompt.clone(),
				new_skeleton: self.new_skeleton,
				seed: self.seed,
				temperature: DEFAULT_TEMPERATURE,
				cfg_scale: DEFAULT_CFG_SCALE,
				max_length: length_to_tokens(self.length_secs),
			};
			match shared.anilm_client.submit(request) {
				Ok(_) => self.status = None,
				Err(err) => self.set_status(err, StatusTone::Error),
			}
		}
		Ok(())
	}
}

fn length_to_tokens(seconds: f32) -> usize {
	let clamped = seconds.clamp(MIN_LENGTH_SECS, MAX_LENGTH_SECS);
	(clamped / LENGTH_STEP_SECS).round().max(1.0) as usize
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
	muted_col: u32,
	rounding: f32,
	border_col: u32,
	btn_colors: [u32; 3],
	row_drawn: Cell<bool>,
}

fn section_card(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	title: &str,
	default_open: bool,
	ctx: &RowCtx<'_>,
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

fn square_small_button(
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
	frame.rect_stroke(
		rect,
		ctx.border_col,
		0.0,
		RoundCorners::NONE,
		1.0,
		ctx.font.white_texel(),
	);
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

fn square_action_button(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	label: &str,
	rect: Rect,
	enabled: bool,
	primary: bool,
	ctx: &RowCtx<'_>,
) -> bool {
	let style = frame.style().clone();
	let pressed = if enabled {
		frame.button(id, rect, ctx.font.white_texel(), [0, 0, 0])
	} else {
		false
	};
	let hovered = enabled && frame.is_item_hovered();
	let active = enabled && frame.is_item_active();
	let bg = if !enabled {
		hex_rgba(0x2A2A_2AFF)
	} else if primary {
		if active {
			hex_rgba(0x2054_92FF)
		} else if hovered {
			hex_rgba(0x3679_C4FF)
		} else {
			hex_rgba(0x2B66_ABFF)
		}
	} else if active {
		style.colors.button_active
	} else if hovered {
		style.colors.button_hovered
	} else {
		style.colors.button
	};
	let border = if primary && enabled {
		hex_rgba(0x4A8B_D6FF)
	} else {
		ctx.border_col
	};
	let text_col = if enabled { ctx.text_col } else { ctx.muted_col };
	frame.filled_rect(rect, ctx.font.white_texel(), bg);
	frame.rect_stroke(
		rect,
		border,
		0.0,
		RoundCorners::NONE,
		1.0,
		ctx.font.white_texel(),
	);
	frame.label(label, ctx.font, ctx.font_size, rect, [0.5, 0.5], text_col);
	pressed
}
