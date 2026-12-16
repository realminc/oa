//! OA desktop input adapter for the experimental Dear ImGui queue.

use crate::imgui::{InputChange, InputQueue};
use crate::input::{InputEvent, InputEventKind, Key};
pub(super) use crate::ui::imgui::mouse_button;
use crate::ui::{Ui, imgui::may_produce_text};

pub(super) struct WidgetInput {
	queue: InputQueue<InputEvent>,
}

impl WidgetInput {
	pub(super) fn new() -> Self {
		Self {
			queue: InputQueue::new(),
		}
	}

	pub(super) fn push(&mut self, ui: &mut Ui<'_>, event: InputEvent) {
		if event.kind == InputEventKind::WindowBlur {
			// Cancel immediately, including when a minimized window draws no frame.
			self.queue.clear();
			ui.route_event(&event);
			return;
		}
		let change = match event.kind {
			InputEventKind::MouseMove => InputChange::MousePosition,
			InputEventKind::MouseDown | InputEventKind::MouseUp => {
				mouse_button(event.button).map_or(InputChange::Other, InputChange::MouseButton)
			}
			InputEventKind::MouseScroll if event.scroll_x != 0.0 || event.scroll_y != 0.0 => {
				InputChange::MouseWheel
			}
			InputEventKind::KeyDown | InputEventKind::KeyUp if event.key != Key::Unknown => {
				InputChange::Key {
					key: event.key as u32,
					down: event.kind == InputEventKind::KeyDown,
					may_produce_text: may_produce_text(&event),
				}
			}
			InputEventKind::KeyChar if !event.text.is_empty() => InputChange::Text,
			_ => InputChange::Other,
		};
		self.queue.push(change, event);
	}

	pub(super) fn cancel(&mut self, ui: &mut Ui<'_>) {
		self.push(
			ui,
			InputEvent {
				kind: InputEventKind::WindowBlur,
				..Default::default()
			},
		);
	}

	pub(super) fn drain_frame(&mut self, ui: &mut Ui<'_>) {
		self.queue.drain_frame(ui.wants_text_input(), |event| {
			ui.route_event(&event);
		});
	}
}
