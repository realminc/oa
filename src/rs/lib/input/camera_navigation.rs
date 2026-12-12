//! 3-D viewport camera navigation configuration and named presets.
//!
//! Donor bindings audited against Maya (Alt + button, horizontal dolly drag
//! where right dollies in) and Blender/Max (middle-mouse orbit, vertical
//! dolly drag) conventions and the `vk_gltf_renderer` `camera_controls.cpp`
//! `kBindings` table. The schema-owned `CameraNavigationConfig` carries the
//! record; this module owns the named presets and gesture resolution.

pub use super::type_gen::CameraNavigationConfig;
use super::types::{
	INPUT_MOD_ALT, INPUT_MOD_CTRL, INPUT_MOD_NONE, INPUT_MOD_SHIFT, InputModifiers,
};

/// Named camera navigation scheme, selectable through `ViewerConfig`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CameraPreset {
	/// OA default — LMB orbit, MMB or Shift+LMB pan, RMB horizontal dolly drag.
	#[default]
	Oa,
	/// Maya — Alt+LMB tumble, Alt+MMB track, Alt+RMB horizontal dolly drag.
	Maya,
	/// Blender/Max-style — MMB orbit, Shift+MMB pan, Ctrl+MMB vertical dolly.
	Blender,
}

impl CameraPreset {
	/// Every named preset in menu order.
	pub const ALL: [Self; 3] = [Self::Oa, Self::Maya, Self::Blender];

	/// Short display label for menus and overlays.
	pub const fn label(self) -> &'static str {
		match self {
			Self::Oa => "OA",
			Self::Maya => "Maya",
			Self::Blender => "Blender",
		}
	}
}

/// Dolly drag axis selected by `CameraNavigationConfig::dolly_axis`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CameraDollyAxis {
	/// Vertical drag (Max/Blender convention).
	#[default]
	Vertical,
	/// Horizontal drag (Maya convention).
	Horizontal,
}

/// Drag gesture resolved from a press by `CameraNavigationConfig::gesture`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraGesture {
	Orbit,
	Pan,
	Dolly,
}

impl CameraNavigationConfig {
	#[inline]
	#[must_use]
	pub fn new() -> Self {
		Self::default()
	}

	/// Bindings and sensitivities for one named preset.
	pub fn preset(preset: CameraPreset) -> Self {
		match preset {
			CameraPreset::Oa => Self {
				orbit_button: 1,
				orbit_modifiers: INPUT_MOD_NONE,
				pan_button: 2,
				pan_modifiers: INPUT_MOD_NONE,
				pan_alternate_button: 1,
				pan_alternate_modifiers: INPUT_MOD_SHIFT,
				dolly_button: 3,
				dolly_modifiers: INPUT_MOD_NONE,
				dolly_axis: CameraDollyAxis::Horizontal as u32,
				dolly_drag_scale: -3.0,
				wheel_dolly_scale: -0.15,
				orbit_degrees_per_viewport: 180.0,
			},
			CameraPreset::Maya => Self {
				orbit_button: 1,
				orbit_modifiers: INPUT_MOD_ALT,
				pan_button: 2,
				pan_modifiers: INPUT_MOD_ALT,
				pan_alternate_button: 0,
				pan_alternate_modifiers: INPUT_MOD_NONE,
				dolly_button: 3,
				dolly_modifiers: INPUT_MOD_ALT,
				dolly_axis: CameraDollyAxis::Horizontal as u32,
				dolly_drag_scale: -3.0,
				wheel_dolly_scale: -0.15,
				orbit_degrees_per_viewport: 180.0,
			},
			CameraPreset::Blender => Self {
				orbit_button: 2,
				orbit_modifiers: INPUT_MOD_NONE,
				pan_button: 2,
				pan_modifiers: INPUT_MOD_SHIFT,
				pan_alternate_button: 0,
				pan_alternate_modifiers: INPUT_MOD_NONE,
				dolly_button: 2,
				dolly_modifiers: INPUT_MOD_CTRL,
				dolly_axis: CameraDollyAxis::Vertical as u32,
				dolly_drag_scale: 3.0,
				wheel_dolly_scale: -0.15,
				orbit_degrees_per_viewport: 180.0,
			},
		}
	}

	/// Resolve a mouse press to a drag gesture.
	///
	/// A binding matches when its button is pressed while its required
	/// modifier bits are held; extra modifiers do not disqualify it. The
	/// alternate pan binding is evaluated first so modified presses (for
	/// example Shift+LMB on the OA preset) reach pan rather than orbit, and
	/// orbit is evaluated last since presets give it the bare-button binding.
	pub fn gesture(&self, button: i32, modifiers: InputModifiers) -> Option<CameraGesture> {
		let bound = |button_field: u32, required: u32| {
			button_field != 0 && button == button_field as i32 && modifiers & required == required
		};
		if bound(self.pan_alternate_button, self.pan_alternate_modifiers) {
			return Some(CameraGesture::Pan);
		}
		if bound(self.pan_button, self.pan_modifiers) {
			return Some(CameraGesture::Pan);
		}
		if bound(self.dolly_button, self.dolly_modifiers) {
			return Some(CameraGesture::Dolly);
		}
		if bound(self.orbit_button, self.orbit_modifiers) {
			return Some(CameraGesture::Orbit);
		}
		None
	}

	/// Configured dolly drag axis.
	pub fn dolly_axis_kind(&self) -> CameraDollyAxis {
		match self.dolly_axis {
			1 => CameraDollyAxis::Horizontal,
			_ => CameraDollyAxis::Vertical,
		}
	}

	/// Logarithmic dolly magnitude for a drag delta in pixels within a
	/// `width`×`height` viewport. Positive values dolly out.
	pub fn dolly_log_delta(&self, dx: f32, dy: f32, width: f32, height: f32) -> f32 {
		let (delta, span) = match self.dolly_axis_kind() {
			CameraDollyAxis::Vertical => (dy, height),
			CameraDollyAxis::Horizontal => (dx, width),
		};
		delta / span.max(1.0) * self.dolly_drag_scale
	}

	/// Logarithmic dolly magnitude for one wheel step.
	pub fn wheel_log_delta(&self, scroll_y: f32) -> f32 {
		scroll_y * self.wheel_dolly_scale
	}
}

impl Default for CameraNavigationConfig {
	fn default() -> Self {
		Self::preset(CameraPreset::Oa)
	}
}
