//! Standalone scene Editor command and default dock layout.

use oa::{
	UiDirection, Viewer, ViewerConfig, WorkspaceNode,
	input::CameraPreset,
	viewer::viewport_mode::{ModelView, ModelWorkspace},
};

mod anilm;
mod controller;
mod graph;
mod stage;
mod tool;
mod ui;

const DEFAULT_CAMERA_PRESET: CameraPreset = CameraPreset::Maya;

fn default_layout() -> WorkspaceNode {
	WorkspaceNode::split_min_first(
		UiDirection::Column,
		WorkspaceNode::tabs(&["model-shelf"]),
		WorkspaceNode::split(
			UiDirection::Row,
			0.76,
			WorkspaceNode::split_min_second(
				UiDirection::Column,
				WorkspaceNode::tabs(&["model-viewport"]),
				WorkspaceNode::tabs(&["model-timeline"]),
			),
			WorkspaceNode::split(
				UiDirection::Column,
				0.48,
				WorkspaceNode::tabs(&["model-outliner", "model-stage", "model-namespaces"]),
				WorkspaceNode::tabs(&["model-properties", "model-anilm", "model-node-editor"]),
			),
		),
	)
}

fn workspace(view: ModelView) -> Box<dyn ModelWorkspace> {
	Box::new(controller::EditorWorkspace::new(view, default_layout()))
}

pub(super) fn run(path: &str) -> oa::Result<()> {
	Viewer::new(ViewerConfig {
		path: path.to_owned(),
		title: "OA Editor".to_owned(),
		camera_preset: DEFAULT_CAMERA_PRESET,
		..ViewerConfig::default()
	})
	.run_model_workspace(workspace)
}
