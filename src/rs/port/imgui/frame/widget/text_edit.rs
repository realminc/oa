//! Single-line UTF-8 editing from Dear ImGui v1.93.1-docking (144727f).
//! imgui_widgets.cpp: InputTextEx, InputTextFilterCharacter, and the UTF-8
//! STB_TEXTEDIT wrappers. imstb_textedit.h: coordinate lookup, selection,
//! cursor movement and reversible replace records. Rust strings own the
//! buffer, and undo uses bounded owned records in place of shared arrays.

use std::{collections::VecDeque, ops::Range};

use super::super::{ActiveSource, Context, Font, Frame, Key, Rect};

const UNDO_RECORDS: usize = 99;
const UNDO_BYTES: usize = 999;

pub struct TextFieldStyle {
	pub size: f32,
	pub padding: [f32; 2],
	pub background: u32,
	pub text: u32,
	pub hint: u32,
	pub selection: u32,
	/// Select the full value on activation, as in InputScalar.
	pub auto_select_all: bool,
}

pub(in super::super) struct TextEdit {
	pub(in super::super) id: u32,
	pub(in super::super) bounds: Rect,
	initial: String,
	last_value: String,
	cursor: usize,
	anchor: usize,
	scroll: f32,
	scroll_y: f32,
	preferred_x: Option<f32>,
	selecting: bool,
	undo: History,
	redo: History,
}

#[derive(Default)]
struct History {
	records: VecDeque<Replace>,
	bytes: usize,
}

struct Replace {
	at: usize,
	len: usize,
	restore: String,
}

impl History {
	fn push(&mut self, edit: Replace) {
		let bytes = edit.restore.len();
		if bytes > UNDO_BYTES {
			*self = Self::default();
			return;
		}
		while self.records.len() >= UNDO_RECORDS || self.bytes + bytes > UNDO_BYTES {
			if let Some(oldest) = self.records.pop_front() {
				self.bytes -= oldest.restore.len();
			}
		}
		self.bytes += bytes;
		self.records.push_back(edit);
	}

	fn apply(&mut self, value: &mut String, inverse: &mut Self) -> Option<usize> {
		let edit = self.records.pop_back()?;
		self.bytes -= edit.restore.len();
		let range = edit.at..edit.at + edit.len;
		inverse.push(Replace {
			at: edit.at,
			len: edit.restore.len(),
			restore: value[range.clone()].to_owned(),
		});
		value.replace_range(range, &edit.restore);
		Some(edit.at + edit.restore.len())
	}
}

impl TextEdit {
	fn new(id: u32, bounds: Rect, value: &str) -> Self {
		Self {
			id,
			bounds,
			initial: value.to_owned(),
			last_value: value.to_owned(),
			cursor: 0,
			anchor: 0,
			scroll: 0.0,
			scroll_y: 0.0,
			preferred_x: None,
			selecting: false,
			undo: History::default(),
			redo: History::default(),
		}
	}

	fn selection(&self) -> Range<usize> {
		self.cursor.min(self.anchor)..self.cursor.max(self.anchor)
	}

	fn move_cursor(&mut self, cursor: usize, extend: bool) {
		self.cursor = cursor;
		if !extend {
			self.anchor = cursor;
		}
		self.preferred_x = None;
	}

	fn move_cursor_vertical(&mut self, cursor: usize, extend: bool, pref_x: f32) {
		self.cursor = cursor;
		if !extend {
			self.anchor = cursor;
		}
		self.preferred_x = Some(pref_x);
	}

	fn select_all(&mut self, value: &str) {
		self.anchor = 0;
		self.cursor = value.len();
	}

	fn replace(&mut self, value: &mut String, range: Range<usize>, text: &str) {
		if range.is_empty() && text.is_empty() {
			return;
		}
		self.undo.push(Replace {
			at: range.start,
			len: text.len(),
			restore: value[range.clone()].to_owned(),
		});
		self.redo = History::default();
		self.move_cursor(range.start + text.len(), false);
		value.replace_range(range, text);
	}

	fn handle_key(&mut self, ctx: &mut Context, value: &mut String) {
		let shift = ctx.shift();
		let ctrl = ctx.ctrl();
		if let Some(right) = [(Key::LeftArrow, false), (Key::RightArrow, true)]
			.into_iter()
			.find_map(|(key, right)| ctx.key_repeat(key).then_some(right))
		{
			let range = self.selection();
			let cursor = if !shift && !range.is_empty() && !ctrl {
				if right { range.end } else { range.start }
			} else {
				self.adjacent(value, right, ctrl)
			};
			self.move_cursor(cursor, shift);
		} else if ctx.key_repeat(Key::Home) {
			self.move_cursor(0, shift);
		} else if ctx.key_repeat(Key::End) {
			self.move_cursor(value.len(), shift);
		} else if let Some(right) = [(Key::Delete, true), (Key::Backspace, false)]
			.into_iter()
			.find_map(|(key, right)| ctx.key_repeat(key).then_some(right))
		{
			let mut range = self.selection();
			if range.is_empty() && right {
				range.end = self.adjacent(value, true, ctrl);
			} else if range.is_empty() {
				range.start = self.adjacent(value, false, ctrl);
			}
			self.replace(value, range, "");
		} else if ctrl {
			if ctx.key_pressed(Key::A) {
				self.select_all(value);
			} else if ctx.key_pressed(Key::C) || ctx.key_pressed(Key::X) {
				let mut range = self.selection();
				if range.is_empty() {
					range = 0..value.len();
				}
				ctx.clipboard_write = Some(value[range.clone()].to_owned());
				if ctx.key_pressed(Key::X) {
					self.replace(value, range, "");
				}
			} else if ctx.key_pressed(Key::Z) && !shift {
				if let Some(cursor) = self.undo.apply(value, &mut self.redo) {
					self.move_cursor(cursor, false);
				}
			} else if (ctx.key_pressed(Key::Y) || (shift && ctx.key_pressed(Key::Z)))
				&& let Some(cursor) = self.redo.apply(value, &mut self.undo)
			{
				self.move_cursor(cursor, false);
			}
		}
	}

	fn adjacent(&self, value: &str, right: bool, by_word: bool) -> usize {
		if right {
			let mut candidates = value[self.cursor..].char_indices().skip(1);
			candidates
				.find(|&(index, _)| !by_word || word_boundary(value, self.cursor + index, false))
				.map_or(value.len(), |(index, _)| self.cursor + index)
		} else {
			value[..self.cursor]
				.char_indices()
				.rev()
				.find(|&(index, _)| !by_word || word_boundary(value, index, false))
				.map_or(0, |(index, _)| index)
		}
	}
}

// Windows/Linux word movement: punctuation and blanks are distinct classes.
fn word_boundary_from_left(value: &str, index: usize) -> bool {
	word_boundary(value, index, true)
}

fn word_boundary(value: &str, index: usize, from_left: bool) -> bool {
	fn blank(ch: char) -> bool {
		matches!(ch, ' ' | '\t' | '\u{3000}')
	}
	fn separator(ch: char) -> bool {
		",、.。;；(（)）{｛}｝[「]」|｜!！\\￥/・／\n\r".contains(ch)
	}
	let Some(left) = value[..index].chars().next_back() else {
		return false;
	};
	let right = value[index..].chars().next().unwrap_or('\0');
	let (previous, current) = if from_left {
		(right, left)
	} else {
		(left, right)
	};
	let previous_sep = separator(previous);
	let current_sep = separator(current);
	((blank(previous) || (!from_left && previous_sep)) && !current_sep && !blank(current))
		|| (current_sep && !previous_sep)
}

fn allowed(ch: char) -> bool {
	!ch.is_ascii_control() && !('\u{e000}'..='\u{f8ff}').contains(&ch)
}

pub(in super::super) struct Composition {
	text: String,
	selection: Range<usize>,
}

impl Composition {
	pub(in super::super) fn new(text: String, start: i32, length: i32) -> Self {
		let byte = |index: i32| {
			text
				.char_indices()
				.nth(index.max(0) as usize)
				.map_or(text.len(), |(byte, _)| byte)
		};
		let selection = byte(start)..byte(start.saturating_add(length.max(0)));
		Self { text, selection }
	}
}

impl Frame<'_> {
	/// A layout-owned, single-line InputTextWithHint. The string is published
	/// during editing. Enter validates and Escape restores the activation value.
	/// Returns `true` if `value` changed this frame.
	pub fn input_text(
		&mut self,
		label: &str,
		hint: &str,
		value: &mut String,
		width: f32,
		font: &Font,
		style: &TextFieldStyle,
	) -> bool {
		let rect = self.item_rect([width, style.size + 2.0 * style.padding[1]]);
		let id = self.id(label);
		self.input_text_in_rect(id, rect, hint, value, font, style, false)
	}

	/// Core single-line editor over an explicit `(id, rect)` used by both
	/// `input_text` and `TempInputScalar`.
	#[allow(clippy::too_many_arguments)]
	#[doc(hidden)]
	pub fn input_text_in_rect(
		&mut self,
		id: u32,
		rect: Rect,
		hint: &str,
		value: &mut String,
		font: &Font,
		style: &TextFieldStyle,
		force_activate: bool,
	) -> bool {
		self.nav_item(id, rect, true);
		let hovered = self.item_hoverable(id, rect, false);
		let before_value = value.clone();
		let ctx = &mut self.context;
		let click = hovered && ctx.mouse_clicked[0];
		let nav = ctx.nav_activate == Some(id);
		let active = ctx.text_edit.as_ref().is_some_and(|edit| edit.id == id);
		let select_all_on_click = (click || force_activate) && !active && style.auto_select_all;
		let edit = if active {
			ctx.text_edit.take()
		} else if click || nav || force_activate {
			let source = if click {
				ActiveSource::Mouse
			} else {
				ActiveSource::Keyboard
			};
			ctx.set_active(id, source, -1, rect.min);
			if let Some(item) = ctx.last_item {
				ctx.set_nav(item);
			}
			let mut edit = TextEdit::new(id, rect, value);
			if !click || ctx.ctrl() || select_all_on_click || force_activate {
				edit.select_all(value);
			}
			Some(edit)
		} else {
			None
		};
		let y = ((rect.min[1] + rect.max[1] - style.size) * 0.5).trunc();
		let inset = style.padding[0].min(((rect.max[0] - rect.min[0] - 2.0) * 0.5).max(0.0));
		let inner = Rect {
			min: [rect.min[0] + inset, rect.min[1]],
			max: [rect.max[0] - inset, rect.max[1]],
		};
		let mut caret = None;
		let mut selection = None;
		let mut composition_underline = None;
		let mut composed = None;
		let mut scroll = 0.0;
		let mut cancelled = false;
		if let Some(mut state) = edit {
			state.bounds = rect;
			let shift = ctx.shift();
			let ctrl = ctx.ctrl();
			// A caller replacing the live value invalidates byte offsets and
			// undo ranges, even if the new value has the same length.
			if state.last_value != *value {
				state = TextEdit::new(id, rect, value);
			}
			if click && !select_all_on_click {
				ctx.composition = None;
				let pos = font.line_index(
					value,
					style.size,
					ctx.position[0] - inner.min[0] + state.scroll,
				);
				state.selecting = !ctrl;
				if !shift && ctx.mouse_click_count[0] > 1 && ctx.mouse_click_count[0].is_multiple_of(2) {
					state.move_cursor(pos, false);
					state.move_cursor(state.adjacent(value, false, true), false);
					let end = value[state.cursor..]
						.char_indices()
						.skip(1)
						.map(|(index, _)| state.cursor + index)
						.find(|&index| word_boundary_from_left(value, index))
						.unwrap_or(value.len());
					state.move_cursor(end, true);
					state.selecting = false;
				} else if !shift && ctx.mouse_click_count[0] > 1 {
					state.select_all(value);
					state.selecting = false;
				} else if state.selecting {
					state.move_cursor(pos, shift);
				}
			} else if state.selecting && ctx.pointer_moved {
				let pos = font.line_index(
					value,
					style.size,
					ctx.position[0] - inner.min[0] + state.scroll,
				);
				state.move_cursor(pos, true);
			}
			state.selecting &= ctx.mouse_down[0];
			for ch in ctx.committed_text.drain(..).filter(|&ch| allowed(ch)) {
				state.replace(value, state.selection(), ch.encode_utf8(&mut [0; 4]));
			}
			if let Some(paste) = ctx.paste.take() {
				// The donor maps clipboard newlines to spaces in single-line
				// fields and preserves private-use characters from the clipboard.
				let text: String = paste
					.chars()
					.take_while(|&ch| ch != '\0')
					.filter_map(|ch| match ch {
						'\n' => Some(' '),
						'\0'..='\u{1f}' => None,
						_ => Some(ch),
					})
					.collect();
				if !text.is_empty() {
					state.replace(value, state.selection(), &text);
				}
			}

			let escape = ctx.key_pressed(Key::Escape);
			let composing = ctx
				.composition
				.as_ref()
				.is_some_and(|preedit| !preedit.text.is_empty());
			if escape && composing {
				ctx.composition = None;
			}
			let cancel = escape && !composing;
			let finish = cancel || (active && !composing && ctx.key_pressed(Key::Enter));
			if cancel {
				*value = std::mem::take(&mut state.initial);
				cancelled = true;
			} else if !finish {
				state.handle_key(ctx, value);
			}
			if finish {
				if cancelled {
					ctx.clear_active_cancelled(id);
				} else {
					ctx.clear_active(id);
				}
				ctx.composition = None;
			} else {
				let width = (inner.max[0] - inner.min[0]).max(0.0);
				let (display, cursor, selection_range, composition_range) = if let Some(preedit) = ctx
					.composition
					.as_ref()
					.filter(|preedit| !preedit.text.is_empty())
				{
					let range = state.selection();
					composed = Some(format!(
						"{}{}{}",
						&value[..range.start],
						preedit.text,
						&value[range.end..]
					));
					let start = range.start;
					let selection = start + preedit.selection.start..start + preedit.selection.end;
					(
						composed.as_deref().unwrap_or(value),
						selection.end,
						selection,
						start..start + preedit.text.len(),
					)
				} else {
					(value.as_str(), state.cursor, state.selection(), 0..0)
				};
				let offset = font.line_width(&display[..cursor], style.size);
				let visible = (width - 2.0).max(0.0);
				let step = width * 0.25;
				if offset < state.scroll {
					state.scroll = (offset - step).max(0.0).trunc();
				} else if offset - visible >= state.scroll {
					state.scroll = (offset - visible + step).trunc();
				}
				scroll = state.scroll;
				let x = (inner.min[0] + offset - scroll).trunc() + 1.0;
				caret = Some(Rect {
					min: [x, y],
					max: [x + 1.0, y + style.size],
				});
				let text_span = |range: Range<usize>, top| {
					(!range.is_empty()).then(|| {
						let origin = inner.min[0] - scroll;
						let x0 = origin + font.line_width(&display[..range.start], style.size);
						let x1 = origin + font.line_width(&display[..range.end], style.size);
						Rect {
							min: [x0, top],
							max: [x1, y + style.size],
						}
					})
				};
				selection = text_span(selection_range, y);
				composition_underline = text_span(composition_range, y + style.size - 1.0);
				ctx.text_input_area = caret;
				if state.last_value != *value {
					state.last_value.clone_from(value);
				}
				ctx.text_edit = Some(state);
			}
		}

		let edited = !cancelled && *value != before_value;
		if edited {
			self.context.mark_active_edited(id);
		}
		self.record_item_status(id, rect, hovered, edited);

		let white = font.white;
		let uv = Rect {
			min: white.uv,
			max: white.uv,
		};
		let bg = self.effective_color(style.background);
		let sel_col = self.effective_color(style.selection);
		let text_col = self.effective_color(style.text);
		let hint_col = self.effective_color(style.hint);
		let frame_clip = self.clip;
		self
			.active_draw_mut()
			.quad(rect, uv, bg, white.texture, frame_clip);
		if let Some(clip) = inner.intersection(frame_clip) {
			if let Some(highlight) = selection.and_then(|rect| rect.intersection(clip)) {
				self
					.active_draw_mut()
					.quad(highlight, uv, sel_col, white.texture, clip);
			}
			let display = composed.as_deref().unwrap_or(value);
			let (text, color) = if display.is_empty() {
				(hint, hint_col)
			} else {
				(display, text_col)
			};
			let draw = self.active_draw_mut();
			font.draw_text(
				text,
				style.size,
				[inner.min[0] - scroll, y],
				0.0,
				clip,
				|rect, uv| {
					draw.quad(rect, uv, color, white.texture, clip);
				},
			);
			if let Some(underline) = composition_underline.and_then(|rect| rect.intersection(clip)) {
				self
					.active_draw_mut()
					.quad(underline, uv, text_col, white.texture, clip);
			}
			if let Some(cursor) = caret.and_then(|rect| rect.intersection(clip)) {
				self
					.active_draw_mut()
					.quad(cursor, uv, text_col, white.texture, clip);
			}
		}
		edited
	}

	/// Multiline UTF-8 text editor (`ImGui::InputTextMultiline`).
	/// Supports vertical/horizontal cursor navigation (`Up`/`Down`/`PageUp`/`PageDown`,
	/// sticky preferred X, per-line `Home`/`End`, `Ctrl+Home`/`Ctrl+End`), `Enter`
	/// newline insertion (`Ctrl+Enter` commits), multi-line mouse click/drag
	/// selection, mouse-wheel vertical scrolling, undo/redo, copy/cut/paste, and
	/// Escape cancellation.
	/// Donor: `imgui_widgets.cpp::InputTextEx` (`ImGuiInputTextFlags_Multiline`).
	#[allow(dead_code)]
	pub fn input_text_multiline(
		&mut self,
		label: &str,
		value: &mut String,
		size_arg: [f32; 2],
		font: &Font,
		style: &TextFieldStyle,
	) -> bool {
		let avail = self.content_region_avail();
		let w = if size_arg[0] > 0.0 {
			size_arg[0]
		} else {
			avail[0].max(64.0)
		};
		let line_h = (style.size + 2.0).max(1.0);
		let h = if size_arg[1] > 0.0 {
			size_arg[1]
		} else {
			(line_h * 6.0 + style.padding[1] * 2.0).max(line_h + style.padding[1] * 2.0)
		};
		let rect = self.item_rect([w, h]);
		let id = self.id(label);
		self.nav_item(id, rect, true);
		let hovered = self.item_hoverable(id, rect, false);
		let before_value = value.clone();

		let inset_x = style.padding[0].min(((rect.width() - 2.0) * 0.5).max(0.0));
		let inset_y = style.padding[1].min(((rect.height() - 2.0) * 0.5).max(0.0));
		let inner = Rect::new(
			[rect.min[0] + inset_x, rect.min[1] + inset_y],
			[rect.max[0] - inset_x, rect.max[1] - inset_y],
		);
		let visible_lines = ((inner.height() / line_h).floor() as usize).max(1);

		let ctx = &mut self.context;
		let click = hovered && ctx.mouse_clicked[0];
		let nav = ctx.nav_activate == Some(id);
		let active = ctx.text_edit.as_ref().is_some_and(|edit| edit.id == id);
		let edit = if active {
			ctx.text_edit.take()
		} else if click || nav {
			let source = if click {
				ActiveSource::Mouse
			} else {
				ActiveSource::Keyboard
			};
			ctx.set_active(id, source, -1, rect.min);
			if let Some(item) = ctx.last_item {
				ctx.set_nav(item);
			}
			let mut edit = TextEdit::new(id, rect, value);
			if !click || ctx.ctrl() {
				edit.select_all(value);
			}
			Some(edit)
		} else {
			None
		};

		let mut caret: Option<Rect> = None;
		let mut sel_range: Range<usize> = 0..0;
		let mut scroll_x = 0.0_f32;
		let mut scroll_y = 0.0_f32;
		let mut cancelled = false;

		if let Some(mut state) = edit {
			state.bounds = rect;
			let shift = ctx.shift();
			let ctrl = ctx.ctrl();
			if state.last_value != *value {
				state = TextEdit::new(id, rect, value);
			}

			// Mouse-wheel vertical scroll inside multiline box.
			if hovered && ctx.wheel[1].abs() > 0.0 {
				let lines = line_ranges(value);
				let max_scroll_y = ((lines.len() as f32) * line_h - inner.height()).max(0.0);
				state.scroll_y = (state.scroll_y - ctx.wheel[1] * line_h * 3.0).clamp(0.0, max_scroll_y);
			}

			let hit_offset = |pos: [f32; 2], val: &str, sx: f32, sy: f32| -> usize {
				let lines = line_ranges(val);
				let rel_y = (pos[1] - inner.min[1] + sy).max(0.0);
				let line_idx = ((rel_y / line_h).floor() as usize).min(lines.len().saturating_sub(1));
				let line = lines[line_idx].clone();
				let local = font.line_index(&val[line.clone()], style.size, pos[0] - inner.min[0] + sx);
				line.start + local
			};

			if click {
				ctx.composition = None;
				let pos = hit_offset(ctx.position, value, state.scroll, state.scroll_y);
				state.selecting = !ctrl;
				if !shift && ctx.mouse_click_count[0] == 2 {
					state.move_cursor(pos, false);
					state.move_cursor(state.adjacent(value, false, true), false);
					let end = value[state.cursor..]
						.char_indices()
						.skip(1)
						.map(|(i, _)| state.cursor + i)
						.find(|&i| word_boundary_from_left(value, i))
						.unwrap_or(value.len());
					state.move_cursor(end, true);
					state.selecting = false;
				} else if !shift && ctx.mouse_click_count[0] >= 3 {
					// Triple-click selects the entire line.
					let lines = line_ranges(value);
					let li = line_of_offset(&lines, pos);
					let lr = lines[li].clone();
					state.move_cursor(lr.start, false);
					state.move_cursor(lr.end, true);
					state.selecting = false;
				} else if state.selecting {
					state.move_cursor(pos, shift);
				}
			} else if state.selecting && ctx.pointer_moved {
				let pos = hit_offset(ctx.position, value, state.scroll, state.scroll_y);
				state.move_cursor(pos, true);
			}
			state.selecting &= ctx.mouse_down[0];

			for ch in ctx.committed_text.drain(..).filter(|&ch| allowed(ch)) {
				state.replace(value, state.selection(), ch.encode_utf8(&mut [0; 4]));
			}
			if let Some(paste) = ctx.paste.take() {
				// Multiline preserves newlines (normalizing CRLF -> LF).
				let normalized = paste.replace("\r\n", "\n").replace('\r', "\n");
				let text: String = normalized
					.chars()
					.take_while(|&ch| ch != '\0')
					.filter(|&ch| ch == '\n' || ch == '\t' || !ch.is_ascii_control())
					.collect();
				if !text.is_empty() {
					state.replace(value, state.selection(), &text);
				}
			}

			let escape = ctx.key_pressed(Key::Escape);
			let enter = ctx.key_repeat(Key::Enter);
			let commit = active && ctrl && enter;
			if escape {
				*value = std::mem::take(&mut state.initial);
				cancelled = true;
			} else if !commit {
				if enter {
					state.replace(value, state.selection(), "\n");
				} else if ctx.key_repeat(Key::UpArrow)
					|| ctx.key_repeat(Key::DownArrow)
					|| ctx.key_repeat(Key::PageUp)
					|| ctx.key_repeat(Key::PageDown)
				{
					let lines = line_ranges(value);
					let cur_line = line_of_offset(&lines, state.cursor);
					let pref_x = state.preferred_x.unwrap_or_else(|| {
						let lr = &lines[cur_line];
						font.line_width(&value[lr.start..state.cursor], style.size)
					});
					let delta: isize = if ctx.key_repeat(Key::UpArrow) {
						-1
					} else if ctx.key_repeat(Key::DownArrow) {
						1
					} else if ctx.key_repeat(Key::PageUp) {
						-(visible_lines as isize)
					} else {
						visible_lines as isize
					};
					let target_line =
						(cur_line as isize + delta).clamp(0, lines.len().saturating_sub(1) as isize) as usize;
					let tr = &lines[target_line];
					let local = font.line_index(&value[tr.clone()], style.size, pref_x);
					state.move_cursor_vertical(tr.start + local, shift, pref_x);
				} else if ctx.key_repeat(Key::Home) {
					if ctrl {
						state.move_cursor(0, shift);
					} else {
						let lines = line_ranges(value);
						let li = line_of_offset(&lines, state.cursor);
						state.move_cursor(lines[li].start, shift);
					}
				} else if ctx.key_repeat(Key::End) {
					if ctrl {
						state.move_cursor(value.len(), shift);
					} else {
						let lines = line_ranges(value);
						let li = line_of_offset(&lines, state.cursor);
						state.move_cursor(lines[li].end, shift);
					}
				} else {
					state.handle_key(ctx, value);
				}
			}

			if escape || commit {
				if cancelled {
					ctx.clear_active_cancelled(id);
				} else {
					ctx.clear_active(id);
				}
				ctx.composition = None;
			} else {
				let lines = line_ranges(value);
				let cur_line = line_of_offset(&lines, state.cursor);
				let lr = &lines[cur_line];
				let cursor_x = font.line_width(&value[lr.start..state.cursor], style.size);
				let cursor_y = (cur_line as f32) * line_h;

				let vis_w = (inner.width() - 2.0).max(0.0);
				let step_x = inner.width() * 0.25;
				if cursor_x < state.scroll {
					state.scroll = (cursor_x - step_x).max(0.0).trunc();
				} else if cursor_x - vis_w >= state.scroll {
					state.scroll = (cursor_x - vis_w + step_x).trunc();
				}

				let max_scroll_y = ((lines.len() as f32) * line_h - inner.height()).max(0.0);
				if cursor_y < state.scroll_y {
					state.scroll_y = cursor_y;
				} else if cursor_y + line_h > state.scroll_y + inner.height() {
					state.scroll_y = (cursor_y + line_h - inner.height()).clamp(0.0, max_scroll_y);
				}
				state.scroll_y = state.scroll_y.clamp(0.0, max_scroll_y);

				scroll_x = state.scroll;
				scroll_y = state.scroll_y;
				let cx = (inner.min[0] + cursor_x - scroll_x).trunc() + 1.0;
				let cy = inner.min[1] + cursor_y - scroll_y;
				caret = Some(Rect::new([cx, cy], [cx + 1.0, cy + style.size]));
				sel_range = state.selection();
				ctx.text_input_area = caret;
				if state.last_value != *value {
					state.last_value.clone_from(value);
				}
				ctx.text_edit = Some(state);
			}
		}

		let edited = !cancelled && *value != before_value;
		if edited {
			self.context.mark_active_edited(id);
		}
		self.record_item_status(id, rect, hovered, edited);

		let white = font.white;
		let uv = Rect::new(white.uv, white.uv);
		let bg = self.effective_color(style.background);
		let sel_col = self.effective_color(style.selection);
		let text_col = self.effective_color(style.text);
		let frame_clip = self.clip;
		self
			.active_draw_mut()
			.quad(rect, uv, bg, white.texture, frame_clip);

		if let Some(clip) = inner.intersection(frame_clip) {
			let lines = line_ranges(value);
			for (idx, lr) in lines.iter().enumerate() {
				let ly = inner.min[1] + (idx as f32) * line_h - scroll_y;
				if ly + line_h < clip.min[1] || ly > clip.max[1] {
					continue;
				}
				// Selection highlight for this line.
				if !sel_range.is_empty() && sel_range.start <= lr.end && sel_range.end >= lr.start {
					let s0 = sel_range.start.max(lr.start);
					let s1 = sel_range.end.min(lr.end);
					let x0 = inner.min[0] - scroll_x + font.line_width(&value[lr.start..s0], style.size);
					let mut x1 = inner.min[0] - scroll_x + font.line_width(&value[lr.start..s1], style.size);
					if sel_range.end > lr.end {
						x1 += font.line_width(" ", style.size).max(4.0);
					}
					if let Some(hi) = Rect::new([x0, ly], [x1, ly + style.size]).intersection(clip) {
						self
							.active_draw_mut()
							.quad(hi, uv, sel_col, white.texture, clip);
					}
				}
				let line_str = &value[lr.clone()];
				if !line_str.is_empty() {
					let draw = self.active_draw_mut();
					font.draw_text(
						line_str,
						style.size,
						[inner.min[0] - scroll_x, ly],
						0.0,
						clip,
						|r, u| draw.quad(r, u, text_col, white.texture, clip),
					);
				}
			}
			if let Some(cursor) = caret.and_then(|r| r.intersection(clip)) {
				self
					.active_draw_mut()
					.quad(cursor, uv, text_col, white.texture, clip);
			}
		}
		edited
	}
}

/// Split `value` into byte ranges per line (excluding `\n`). Always returns at
/// least one range (`0..0` for an empty string).
fn line_ranges(value: &str) -> Vec<Range<usize>> {
	let mut out = Vec::new();
	let mut start = 0usize;
	for (idx, b) in value.bytes().enumerate() {
		if b == b'\n' {
			out.push(start..idx);
			start = idx + 1;
		}
	}
	out.push(start..value.len());
	out
}

fn line_of_offset(lines: &[Range<usize>], offset: usize) -> usize {
	for (i, lr) in lines.iter().enumerate() {
		if offset <= lr.end {
			return i;
		}
	}
	lines.len().saturating_sub(1)
}
