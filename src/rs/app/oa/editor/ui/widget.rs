//! Widgets owned by the Editor.

pub(in crate::editor) mod about_modal;
pub(in crate::editor) mod navigation_cube;
pub(in crate::editor) mod node_canvas;
pub(in crate::editor) mod tone_curve;

use crate::editor::tool::ModelCameraOverlay;

pub(in crate::editor) fn navigation_cube() -> Box<dyn ModelCameraOverlay> {
	Box::new(navigation_cube::NavigationCube::new())
}
