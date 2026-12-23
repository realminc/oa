//! Native input adaptation for ImGui text fields.
use crate::{
	imgui::{Context, Key as WidgetKey, MouseButton},
	input::{InputEvent, InputEventKind, Key},
	ui::{PixelRect, Ui},
};
use std::collections::HashSet;

pub fn mouse_button(button: i32) -> Option<MouseButton> {
	match button {
		1 => Some(MouseButton::Left),
		2 => Some(MouseButton::Middle),
		3 => Some(MouseButton::Right),
		4 => Some(MouseButton::Back),
		5 => Some(MouseButton::Forward),
		_ => None,
	}
}

/// Platform events shared by the viewport and Outliner text fields.
#[derive(Default)]
pub struct WidgetTextInput {
	focus_pending: bool,
	modifiers: [bool; 3],
	consumed_keys: HashSet<Key>,
}

impl WidgetTextInput {
	pub fn editing(&self, context: &Context) -> bool {
		self.focus_pending || context.text_input_area().is_some()
	}

	/// Capture input before a programmatically activated field is drawn.
	#[doc(hidden)]
	pub fn request_focus(&mut self) {
		self.focus_pending = true;
	}

	pub fn press(&mut self, context: &mut Context, event: &InputEvent) {
		self.update_modifiers(context, event);
		let clicks = u32::try_from(event.click_count)
			.ok()
			.filter(|&count| count > 0);
		context.mouse_button_clicks(MouseButton::Left, true, clicks);
		self.focus_pending = true;
	}

	pub fn finish_frame(&mut self, context: &Context, ui: &mut Ui<'_>, scale: f32) {
		self.focus_pending &= context.has_pending_input();
		if let Some(caret) = context.text_input_area() {
			self.focus_pending = false;
			ui.imgui_text_input_area(PixelRect::new(
				caret.min()[0] as i32,
				caret.min()[1] as i32,
				scale.ceil().max(1.0) as u32,
				(caret.max()[1] - caret.min()[1]).ceil() as u32,
			));
		}
	}

	pub fn finish(&mut self, context: &mut Context) {
		context.cancel_pointer();
		self.modifiers = [false; 3];
		self.focus_pending = false;
	}

	pub fn blur(&mut self, context: &mut Context) {
		self.finish(context);
		self.consumed_keys.clear();
	}

	pub fn sync_modifiers(&mut self, context: &mut Context, event: &InputEvent) {
		self.update_modifiers(context, event);
	}

	fn update_modifiers(&mut self, context: &mut Context, event: &InputEvent) {
		let modifiers = [event.ctrl(), event.shift(), event.alt()];
		for (index, key) in [
			WidgetKey::LeftCtrl,
			WidgetKey::LeftShift,
			WidgetKey::LeftAlt,
		]
		.into_iter()
		.enumerate()
		{
			if modifiers[index] != self.modifiers[index] {
				context.key_event(key, modifiers[index]);
			}
		}
		self.modifiers = modifiers;
	}

	pub fn handle(
		&mut self,
		context: &mut Context,
		event: &InputEvent,
		accept_text: bool,
		clipboard: impl FnOnce() -> Option<String>,
	) -> bool {
		let popup_open = context.has_open_popup();
		if event.kind == InputEventKind::KeyDown
			&& !popup_open
			&& !self.consumed_keys.contains(&event.key)
			&& (event.key == Key::F11 || (event.key == Key::O && event.ctrl()))
		{
			return false;
		}
		let editing = accept_text && self.editing(context);
		match event.kind {
			InputEventKind::KeyUp => {
				if !self.consumed_keys.remove(&event.key) {
					return false;
				}
				self.update_modifiers(context, event);
				if let Some(key) = widget_key(event.key) {
					context.key_event(key, false);
				}
			}
			InputEventKind::KeyDown
				if editing || popup_open || self.consumed_keys.contains(&event.key) =>
			{
				if !event.key_repeat {
					self.consumed_keys.insert(event.key);
				}
				self.update_modifiers(context, event);
				if editing && event.ctrl() && event.key == Key::V {
					if !event.key_repeat
						&& let Some(text) = clipboard()
					{
						context.paste(text);
					}
				} else if let Some(key) = widget_key(event.key) {
					context.key_event(key, true);
				}
			}
			InputEventKind::KeyChar if editing => context.text_event(&event.text),
			InputEventKind::TextEditing if editing => context.composition(
				event.text.clone(),
				event.text_selection_start,
				event.text_selection_length,
			),
			InputEventKind::KeyChar | InputEventKind::TextEditing if popup_open => {}
			_ => return false,
		}
		true
	}
}

fn widget_key(key: Key) -> Option<WidgetKey> {
	Some(match key {
		Key::Tab => WidgetKey::Tab,
		Key::Left => WidgetKey::LeftArrow,
		Key::Right => WidgetKey::RightArrow,
		Key::Up => WidgetKey::UpArrow,
		Key::Down => WidgetKey::DownArrow,
		Key::Home => WidgetKey::Home,
		Key::End => WidgetKey::End,
		Key::Delete => WidgetKey::Delete,
		Key::Backspace => WidgetKey::Backspace,
		Key::Return | Key::KpEnter => WidgetKey::Enter,
		Key::Escape => WidgetKey::Escape,
		Key::A => WidgetKey::A,
		Key::C => WidgetKey::C,
		Key::X => WidgetKey::X,
		Key::Y => WidgetKey::Y,
		Key::Z => WidgetKey::Z,
		_ => return None,
	})
}

// Donor: imgui.cpp, KeysMayBeCharInput and IsKeyChordPotentiallyCharInput.
// OA keys carry the SDL modifier snapshot. Keep Tab separate from committed
// text because the current UI handles focus traversal when routing the event.
pub(crate) fn may_produce_text(event: &InputEvent) -> bool {
	let key = event.key as u32;
	(!event.ctrl() || event.alt())
		&& ((Key::A as u32..=Key::Num0 as u32).contains(&key)
			|| (Key::Kp1 as u32..=Key::Kp0 as u32).contains(&key)
			|| matches!(
				event.key,
				Key::Space | Key::Minus | Key::Equals | Key::Comma | Key::Period | Key::Slash
			))
}
