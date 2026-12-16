//! Application-owned viewport tools.

mod contract;
mod transform_gizmo;

pub(super) use contract::{
	ModelCameraOverlay, ModelOverlayView, ModelToolEdit, ModelToolView, ModelTransformTool,
	ViewportTool,
};

pub(super) fn transform_gizmo() -> Box<dyn ModelTransformTool> {
	Box::new(transform_gizmo::TransformGizmo::default())
}
