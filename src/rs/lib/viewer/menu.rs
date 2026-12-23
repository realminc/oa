//! Menu contents and actions for the Viewer presentation session.

use super::{
	MediaState, ViewerAudioView, ViewerCanvasBackground, ViewerConfig, viewport_mode::DISPLAY_MODES,
};
use crate::{
	imgui::{Font, Frame},
	input::{CameraPreset, Navigation},
};

#[derive(Default)]
pub(super) struct MenuActions {
	pub(super) open_file: bool,
	pub(super) import_file: bool,
	pub(super) fit_to_window: bool,
	pub(super) quit: bool,
}

pub(super) fn draw(
	frame: &mut Frame<'_>,
	font: &Font,
	font_size: f32,
	media: &mut MediaState,
	nav: &mut Navigation,
	config: &mut ViewerConfig,
) -> MenuActions {
	let mut actions = MenuActions::default();
	let visual = media.has_visual_content();
	frame.with_menu("File", font, font_size, |frame| {
		if frame.menu_item(
			"Open File",
			"Ctrl+O",
			false,
			!matches!(media, MediaState::Live { .. } | MediaState::Workspace),
			font,
			font_size,
		) {
			actions.open_file = true;
		}
		if frame.menu_item(
			"Import…",
			"",
			false,
			matches!(media, MediaState::Model(_)),
			font,
			font_size,
		) {
			actions.import_file = true;
		}
		if frame.menu_item("Quit", "", false, true, font, font_size) {
			actions.quit = true;
		}
	});
	frame.with_menu("View", font, font_size, |frame| {
		if frame.menu_item("Fit to Window", "", false, visual, font, font_size) {
			actions.fit_to_window = true;
		}
		if frame.menu_item("Actual Size", "", false, visual, font, font_size) {
			nav.zoom_to_100();
		}
		if frame.menu_item(
			"Loop",
			"",
			config.loop_media,
			media.has_timeline(),
			font,
			font_size,
		) {
			config.loop_media = !config.loop_media;
			match media {
				MediaState::Video { player } => {
					if let Some(player) = player.as_mut() {
						player.set_looping(config.loop_media);
					}
				}
				MediaState::Audio { player, .. } => {
					if let Some(player) = player.as_ref() {
						player.set_loop(config.loop_media);
					}
				}
				_ => {}
			}
		}
		if frame.menu_item(
			"Timeline",
			"",
			config.show_timeline,
			media.has_timeline(),
			font,
			font_size,
		) {
			config.show_timeline = !config.show_timeline;
		}
		if frame.menu_item("Statistics", "", config.show_stats, true, font, font_size) {
			config.show_stats = !config.show_stats;
		}
		if frame.menu_item(
			&format!("Animation: {:?}", config.motion_speed),
			"",
			false,
			true,
			font,
			font_size,
		) {
			config.motion_speed = config.motion_speed.next();
		}
		if visual || matches!(media, MediaState::Model(_)) {
			frame.separator(font);
			if frame.menu_item(
				"Dark Canvas",
				"B",
				config.canvas_background == ViewerCanvasBackground::Dark,
				true,
				font,
				font_size,
			) {
				config.canvas_background = ViewerCanvasBackground::Dark;
			}
			if frame.menu_item(
				"Gradient Canvas",
				"B",
				config.canvas_background == ViewerCanvasBackground::Gradient,
				true,
				font,
				font_size,
			) {
				config.canvas_background = ViewerCanvasBackground::Gradient;
			}
			if frame.menu_item("Grid", "G", config.show_canvas_grid, true, font, font_size) {
				config.show_canvas_grid = !config.show_canvas_grid;
			}
		}
		if let MediaState::Audio {
			analysis: Some(analysis),
			..
		} = media
		{
			frame.separator(font);
			for (label, view, enabled) in [
				(
					"Waveform",
					ViewerAudioView::Waveform,
					analysis.envelope.is_some(),
				),
				(
					"Spectrum",
					ViewerAudioView::Spectrum,
					analysis.spectrum.is_some(),
				),
				(
					"Mel Spectrogram",
					ViewerAudioView::Mel,
					analysis.mel.is_some(),
				),
			] {
				if frame.menu_item(
					label,
					"",
					config.audio_view == view,
					enabled,
					font,
					font_size,
				) {
					config.audio_view = view;
				}
			}
		}
	});
	if let MediaState::Model(model) = media {
		frame.with_menu("Display", font, font_size, |frame| {
			for (_, mode, _, label) in DISPLAY_MODES {
				if frame.menu_item(
					label,
					"",
					model.display_mode() == mode,
					true,
					font,
					font_size,
				) {
					model.set_display_mode(mode);
				}
			}
			frame.separator(font);
			if frame.menu_item(
				"Post FX",
				"P",
				model.post_enabled(),
				model.display_mode().is_lit(),
				font,
				font_size,
			) {
				model.toggle_post();
			}
		});
		frame.with_menu("Camera", font, font_size, |frame| {
			for preset in CameraPreset::ALL {
				if frame.menu_item(
					preset.label(),
					"",
					config.camera_preset == preset,
					true,
					font,
					font_size,
				) {
					config.camera_preset = preset;
					model.set_camera_preset(preset);
				}
			}
			let labels = model.scene_camera_labels();
			if !labels.is_empty() {
				frame.separator(font);
				for (index, label) in labels.iter().enumerate() {
					if frame.menu_item(label, "", false, true, font, font_size) {
						model.apply_scene_camera(index);
					}
				}
			}
		});
	}
	actions
}
