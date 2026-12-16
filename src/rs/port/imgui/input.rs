//! Ordered frame input from Dear ImGui v1.92.8-docking,
//! `imgui.cpp::UpdateInputEvents` at b61e56346a92cfcaf1f43a545ca37b0b32239654.
//!
//! The mouse, digital-key and committed-text branches select a prefix of the
//! desktop event stream. The platform supplies key identities and character
//! eligibility and retains the original event as the payload.

use std::collections::{HashSet, VecDeque};

use super::MouseButton;

#[derive(Clone, Copy)]
pub(crate) enum InputChange {
	MousePosition,
	MouseButton(MouseButton),
	MouseWheel,
	Key {
		key: u32,
		down: bool,
		may_produce_text: bool,
	},
	/// Analog gamepad/trigger axis update (coalesces per-key within a frame,
	/// mirroring `imgui.cpp::UpdateInputEvents` analog key handling).
	AnalogKey(u32),
	Text,
	Other,
}

pub(crate) struct InputQueue<T> {
	pending: VecDeque<(InputChange, T)>,
	keys_down: HashSet<u32>,
}

impl<T> InputQueue<T> {
	pub(crate) fn new() -> Self {
		Self {
			pending: VecDeque::new(),
			keys_down: HashSet::new(),
		}
	}

	pub(crate) fn push(&mut self, change: InputChange, event: T) {
		self.pending.push_back((change, event));
	}

	pub(super) fn is_empty(&self) -> bool {
		self.pending.is_empty()
	}

	pub(crate) fn clear(&mut self) {
		self.pending.clear();
		self.keys_down.clear();
	}

	/// Deliver one frame in arrival order, retaining the suffix starting at
	/// the first event that would erase an edge in this frame.
	pub(crate) fn drain_frame(&mut self, editing_text: bool, mut deliver: impl FnMut(T)) {
		let mut mouse_moved = false;
		let mut mouse_wheeled = false;
		let mut mouse_buttons_changed = 0u8;
		let mut keys_changed = HashSet::new();
		let mut non_text_key_changed = false;
		let mut text_committed = false;

		while let Some(&(change, _)) = self.pending.front() {
			match change {
				InputChange::MousePosition => {
					if mouse_buttons_changed != 0
						|| mouse_wheeled
						|| !keys_changed.is_empty()
						|| text_committed
					{
						break;
					}
					mouse_moved = true;
				}
				InputChange::MouseButton(button) => {
					let mask = 1 << (button as u8);
					if mouse_buttons_changed & mask != 0 || mouse_wheeled {
						break;
					}
					mouse_buttons_changed |= mask;
				}
				InputChange::MouseWheel => {
					if mouse_moved || mouse_buttons_changed != 0 {
						break;
					}
					mouse_wheeled = true;
				}
				InputChange::Key {
					key,
					down,
					may_produce_text,
				} => {
					let changed = self.keys_down.contains(&key) != down;
					if changed && (keys_changed.contains(&key) || mouse_buttons_changed != 0)
						|| text_committed && !may_produce_text
					{
						break;
					}
					if changed {
						keys_changed.insert(key);
						if down {
							self.keys_down.insert(key);
						} else {
							self.keys_down.remove(&key);
						}
						non_text_key_changed |= editing_text && !may_produce_text;
					}
				}
				InputChange::AnalogKey(key) => {
					if keys_changed.contains(&key)
						|| mouse_buttons_changed != 0
						|| mouse_wheeled
						|| text_committed
					{
						break;
					}
				}
				InputChange::Text => {
					if mouse_buttons_changed != 0 || mouse_moved || mouse_wheeled || non_text_key_changed {
						break;
					}
					text_committed = editing_text;
				}
				InputChange::Other => {}
			}
			let (_, event) = self.pending.pop_front().expect("front event is present");
			deliver(event);
		}
	}
}
