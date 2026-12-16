//! Mouse-down ownership from Dear ImGui v1.92.8-docking, commit
//! b61e56346a92cfcaf1f43a545ca37b0b32239654, imgui.cpp,
//! `UpdateHoveredWindowAndCaptureFlags`.
//!
//! The donor records ownership at each click and selects the earliest held
//! button. The Rust adapter takes an ordered event stream and stores the
//! owner's identity, so the caller can route each event to the owning pane.
//! Deliver a release using the pre-release owner, then remove the button.

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MouseButton {
	Left,
	Right,
	Middle,
	Back,
	Forward,
}

impl MouseButton {
	/// Donor `ImGuiMouseButton` index for the three primary buttons.
	pub(crate) const fn index(self) -> usize {
		match self {
			Self::Left => 0,
			Self::Right => 1,
			Self::Middle => 2,
			Self::Back | Self::Forward => usize::MAX,
		}
	}
}

pub(crate) struct MouseCapture<T> {
	presses: Vec<(MouseButton, Option<T>)>,
}

impl<T> MouseCapture<T> {
	pub(crate) const fn new() -> Self {
		Self {
			presses: Vec::new(),
		}
	}

	pub(crate) fn press(&mut self, button: MouseButton, owner: Option<T>) {
		if !self.presses.iter().any(|(held, _)| *held == button) {
			self.presses.push((button, owner));
		}
	}

	pub(crate) fn release(&mut self, button: MouseButton) -> bool {
		let Some(index) = self.presses.iter().position(|(held, _)| *held == button) else {
			return false;
		};
		self.presses.remove(index);
		true
	}

	/// `Some(None)` means the first held button was pressed outside a pane.
	pub(crate) fn owner(&self) -> Option<&Option<T>> {
		self.presses.first().map(|(_, owner)| owner)
	}

	pub(crate) fn clear(&mut self) {
		self.presses.clear();
	}
}
