//! Editor viewport interaction contracts.

use oa::{
	InputEvent, Transform,
	render::{Camera, Scene, SceneNodeId},
	ui::{
		PixelRect,
		imgui::{Font, Frame},
	},
	viewer::viewport_mode::ViewportCameraAction,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewportTool {
	Navigate,
	Select,
	Translate,
	Rotate,
	Scale,
}

impl ViewportTool {
	pub fn is_transform(self) -> bool {
		matches!(self, Self::Translate | Self::Rotate | Self::Scale)
	}
}

/// Per-call read-only scene and framebuffer state. Selection indices refer to
/// this scene snapshot only; edits are sent back by stable scene node ID.
/// The host supplies the workspace's parent-before-child node ordering.
#[derive(Clone, Copy)]
pub struct ModelToolView<'a> {
	pub mode: ViewportTool,
	pub scene: &'a Scene,
	pub selected: &'a [usize],
	pub camera: &'a Camera,
	pub rect: PixelRect,
	pub scale: f32,
}

/// A completed drag. Each before/after pair names the same scene node.
pub struct ModelToolEdit {
	pub label: &'static str,
	pub changes: Vec<(SceneNodeId, Transform, Transform)>,
}

/// App-owned gesture state. The host owns pointer routing, scene mutation,
/// renderer invalidation, and the undo journal.
pub trait ModelTransformTool {
	fn is_dragging(&self) -> bool;
	/// Release captured input without emitting a journal entry.
	fn cancel(&mut self);
	/// Clear hover on `None`; return whether a handle owns the pointer.
	fn hover(&mut self, view: ModelToolView<'_>, position: Option<[f32; 2]>) -> bool;
	/// Capture a handle press, or a direct drag on the selected object with Move.
	fn begin_drag(&mut self, view: ModelToolView<'_>, position: [f32; 2], direct: bool) -> bool;
	/// Propose live local transforms for nodes in the current scene.
	fn update_drag(
		&mut self,
		view: ModelToolView<'_>,
		position: [f32; 2],
	) -> Vec<(SceneNodeId, Transform)>;
	/// Release capture and report the completed edit, if any.
	fn end_drag(&mut self, scene: &Scene) -> Option<ModelToolEdit>;
	fn draw(&mut self, view: ModelToolView<'_>, frame: &mut Frame<'_>, font: &Font, font_size: f32);
}

/// Immutable camera and framebuffer layout for an overlay draw.
pub struct ModelOverlayView<'a> {
	pub camera: &'a Camera,
	pub rect: PixelRect,
	pub toolbar_edge: [i32; 2],
	pub scale: f32,
}

/// App-owned camera overlay. The host arbitrates pointer capture and applies
/// camera requests; the overlay never mutates the camera.
pub trait ModelCameraOverlay {
	fn owns_press(&self) -> bool;
	fn blocks_pointer(&self, position: [f32; 2]) -> bool;
	fn cancel(&mut self);
	fn update_pointer(&mut self, event: &InputEvent, permit: bool);
	fn route_button(&mut self, event: &InputEvent, permit: bool) -> bool;
	fn drain_actions(&mut self) -> Vec<ViewportCameraAction>;
	fn draw(
		&mut self,
		view: ModelOverlayView<'_>,
		frame: &mut Frame<'_>,
		font: &Font,
		font_size: f32,
	);
}
