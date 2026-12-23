//! Application-owned viewport tools.

mod contract;
mod dof_picker;
mod transform_gizmo;

use oa::{
	render::Camera,
	ui::PixelRect,
	vlm::{INVERSE_TOLERANCE, Ray, Viewport},
};

pub(super) use contract::{
	ModelCameraOverlay, ModelOverlayView, ModelToolEdit, ModelToolView, ModelTransformTool,
	ViewportTool,
};
pub(super) use dof_picker::DofPickerTool;

pub(super) fn transform_gizmo() -> Box<dyn ModelTransformTool> {
	Box::new(transform_gizmo::TransformGizmoTool::default())
}

pub(super) fn viewport_ray(camera: &Camera, rect: PixelRect, pos: [f32; 2]) -> Option<Ray> {
	let viewport = Viewport {
		x: rect.x as f32,
		y: rect.y as f32,
		width: rect.w as f32,
		height: rect.h as f32,
		min_depth: 0.0,
		max_depth: 1.0,
	};
	camera.try_view_ray(viewport, pos[0], pos[1], INVERSE_TOLERANCE)
}
