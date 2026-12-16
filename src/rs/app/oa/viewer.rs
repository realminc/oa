//! Standalone media and scientific Viewer commands.

use std::error::Error;

use oa::plot::{Figure, FigureConfig, FigureView};
use oa::ui::UiDirection;
use oa::viewer::{Workspace, WorkspaceNode};
use oa::{Viewer, ViewerConfig, ViewerMode};

pub(super) fn run(path: &str, screenshot: &str) -> oa::Result<()> {
	if screenshot.is_empty() {
		Viewer::preview(path)
	} else {
		Viewer::save_model_screenshot(path, screenshot, 1280, 720)
	}
}

pub(super) fn run_workspace(layout: &str) -> Result<(), Box<dyn Error>> {
	let samples: Vec<f32> = (0..240).map(|i| (i as f32 * 0.05).sin()).collect();
	let mut signal = Figure::new(FigureConfig::default());
	signal.title("signal");
	signal.ax(0, 0).plot(&samples, Default::default());
	let mut signal = FigureView::new(signal);
	signal.set_name("signal");

	let mut throughput = Figure::new(FigureConfig::default());
	throughput.title("throughput");
	throughput
		.ax(0, 0)
		.bar(&[0.4, 0.8, 0.65, 0.9], Default::default());
	let mut throughput = FigureView::new(throughput);
	throughput.set_name("throughput");

	let mut workspace = if layout.is_empty() {
		Workspace::new(WorkspaceNode::split(
			UiDirection::Row,
			0.55,
			WorkspaceNode::tabs(&["signal"]),
			WorkspaceNode::tabs(&["throughput"]),
		))
	} else {
		Workspace::from_json(&std::fs::read_to_string(layout)?)?
	};
	workspace.add_item(Box::new(signal));
	workspace.add_item(Box::new(throughput));

	let mut viewer = Viewer::new(ViewerConfig {
		mode: ViewerMode::Workspace,
		title: "oa workspace".to_owned(),
		..ViewerConfig::default()
	});
	viewer.set_workspace(&mut workspace);
	Ok(viewer.run_standalone()?)
}
