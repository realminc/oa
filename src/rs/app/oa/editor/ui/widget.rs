//! Editor viewport widgets.

pub(in crate::editor) mod about_modal;
pub(in crate::editor) mod navigation_cube;

use crate::editor::tool::ModelCameraOverlay;

pub(in crate::editor) fn navigation_cube() -> Box<dyn ModelCameraOverlay> {
	Box::new(navigation_cube::NavigationCube::new())
}
