//! One-shot depth-of-field focus picking for the Editor viewport.

use oa::{
	InputEvent, InputEventKind,
	render::{Camera, Scene, pick_node},
	ui::{
		PixelRect,
		imgui::{Font, Frame, Rect},
	},
	vlm::INVERSE_TOLERANCE,
};

use super::viewport_ray;

#[derive(Default)]
pub(in crate::editor) struct DofPickerTool {
	armed: bool,
}

impl DofPickerTool {
	pub(in crate::editor) fn is_armed(&self) -> bool {
		self.armed
	}

	pub(in crate::editor) fn toggle(&mut self) {
		self.armed = !self.armed;
	}

	pub(in crate::editor) fn cancel(&mut self) -> bool {
		std::mem::take(&mut self.armed)
	}

	pub(in crate::editor) fn wants_press(&self, event: &InputEvent) -> bool {
		self.armed && event.kind == InputEventKind::MouseDown && event.button == 1 && !event.alt()
	}

	/// Return the focus distance on a hit. A miss leaves the picker armed.
	pub(in crate::editor) fn pick(
		&mut self,
		scene: &Scene,
		camera: &Camera,
		rect: PixelRect,
		pos: [f32; 2],
	) -> Option<f32> {
		if !self.armed {
			return None;
		}
		let ray = viewport_ray(camera, rect, pos)?;
		let hit = pick_node(scene, ray, INVERSE_TOLERANCE)?;
		// The CoC shader uses axial depth, not the length of the off-axis pick ray.
		let depth = -camera.get_view_matrix().transform_point(hit.point).z;
		if !depth.is_finite() || depth <= 0.0 || depth > camera.far() {
			return None;
		}
		self.armed = false;
		Some(depth.max(1.0e-3))
	}

	pub(in crate::editor) fn draw_hint(
		&self,
		frame: &mut Frame<'_>,
		font: &Font,
		size: f32,
		scale: f32,
		clip: Rect,
	) {
		if !self.armed {
			return;
		}
		let hint = "Pick Focus: click a surface (Esc to cancel)";
		let inset = (8.0 * scale).round();
		let center = 0.5 * (clip.min()[0] + clip.max()[0]);
		let half_width = (0.5 * font.line_width(hint, size) + inset).min(0.5 * clip.width());
		let bottom = clip.max()[1] - inset;
		let badge = Rect::new(
			[center - half_width, bottom - size - inset],
			[center + half_width, bottom],
		);
		let colors = &frame.style().colors;
		let (background, text) = (colors.window_bg, colors.text);
		frame.filled_rect(badge, font.white_texel(), background);
		frame.label_ellipsis(hint, font, size, badge, [0.5; 2], text);
	}
}
