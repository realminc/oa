//! Audio mode: open AudioPlayer and render waveform / spectrum / mel.
//!
//! Donor: `oa::Viewer::openAudio`, `oa::Viewer::renderAudio`.

use super::{
	audio_view::AudioAnalysis,
	config::{ViewerAudioView, ViewerConfig},
	widget_input::mouse_button,
};
use crate::audio::AudioPlayerConfig;
use crate::imgui::{Context, Display, Frame, MouseButton, Rect, button_flags, col_from_f32};
use crate::ui::{ImguiFont, PixelRect, Ui};
use crate::{AudioPlayer, InputEvent, InputEventKind, Result, Runtime};

/// Input capture and retained ImGui state for the waveform playhead.
pub(super) struct WaveformState {
	context: Context,
	font: Option<ImguiFont>,
	owns_press: bool,
}

impl Default for WaveformState {
	fn default() -> Self {
		Self {
			context: Context::new("ViewerWaveform"),
			font: None,
			owns_press: false,
		}
	}
}

impl WaveformState {
	fn cancel(&mut self) {
		self.context.cancel_pointer();
		self.owns_press = false;
	}

	pub(super) fn handle_event(
		&mut self,
		event: &InputEvent,
		rect: Option<PixelRect>,
		blocked: bool,
	) -> bool {
		let Some(rect) = rect.filter(|_| event.kind != InputEventKind::WindowBlur) else {
			self.cancel();
			return false;
		};
		let position = [event.mouse_x, event.mouse_y];
		match event.kind {
			InputEventKind::MouseMove => self.context.pointer_position(position),
			InputEventKind::MouseDown
				if !blocked
					&& mouse_button(event.button) == Some(MouseButton::Left)
					&& rect.contains(position[0], position[1]) =>
			{
				self.context.pointer_position(position);
				self.context.mouse_button(MouseButton::Left, true);
				self.owns_press = true;
			}
			InputEventKind::MouseUp
				if self.owns_press && mouse_button(event.button) == Some(MouseButton::Left) =>
			{
				self.context.pointer_position(position);
				self.context.mouse_button(MouseButton::Left, false);
				self.owns_press = false;
				return true;
			}
			_ => {}
		}
		self.owns_press
	}
}

/// Open an AudioPlayer for the path in config.
pub fn open(runtime: &Runtime, config: &ViewerConfig) -> Result<AudioPlayer> {
	let cfg = AudioPlayerConfig {
		uri: config.path.as_str().into(),
		loop_playback: config.loop_media,
		ring_milliseconds: config.audio_ring_ms,
	};
	let mut player = AudioPlayer::open(runtime, cfg)?;
	// Donor openAudio honors the viewer's initial transport state.
	if config.start_playing
		&& let Err(error) = player.play()
	{
		let _ = player.close();
		return Err(error);
	}
	Ok(player)
}

pub(super) fn visualization_rect(
	viewport: PixelRect,
	scale: f32,
	config: &ViewerConfig,
) -> PixelRect {
	let timeline = super::timeline::geometry(viewport, scale);
	let top = ((43.0 + 24.0) * scale).round() as i32;
	let bottom = if config.show_timeline {
		timeline.y - (46.0 * scale).round() as i32
	} else {
		viewport.h as i32 - (24.0 * scale).round() as i32
	};
	PixelRect::new(
		timeline.x,
		top,
		timeline.w,
		bottom.saturating_sub(top).max(1) as u32,
	)
}

/// Render GPU-backed audio analysis with a native ImGui waveform playhead.
pub(super) fn render(
	ui: &mut Ui<'_>,
	player: Option<&mut AudioPlayer>,
	analysis: Option<&AudioAnalysis>,
	viewport: PixelRect,
	config: &ViewerConfig,
	state: &mut WaveformState,
) -> Result<()> {
	if config.audio_view != ViewerAudioView::Waveform {
		state.cancel();
	}
	let Some(analysis) = analysis else {
		return Ok(());
	};
	let scale = ui.content_scale();
	let vis_rect = visualization_rect(viewport, scale, config);
	match config.audio_view {
		ViewerAudioView::Waveform => {
			if let Some(envelope) = &analysis.envelope {
				let mut fraction = player.as_ref().map_or(0.0, |player| {
					(player.position_us() as f64 / player.duration_us().max(1) as f64).clamp(0.0, 1.0)
				}) as f32;
				let display = Display {
					origin: [0.0; 2],
					size: [viewport.w as f32, viewport.h as f32],
					framebuffer_scale: [1.0; 2],
				};
				let bounds = Rect::new(
					[vis_rect.x as f32, vis_rect.y as f32],
					[
						vis_rect.x as f32 + vis_rect.w as f32,
						vis_rect.y as f32 + vis_rect.h as f32,
					],
				);
				let atlas = ui.imgui_font(&mut state.font, (16.0 * scale).round().max(1.0))?;
				let mut frame = state
					.context
					.frame(display, Rect::new(display.origin, display.size));
				let (seek, highlighted) = waveform_seek(&mut frame, bounds);
				if let Some(next) = seek
					&& next != fraction
				{
					fraction = next;
					if let Some(player) = player {
						player.seek((fraction as f64 * player.duration_us() as f64) as u64)?;
					}
				}
				let style = &config.style;
				ui.waveform_matrix_at(
					envelope,
					vis_rect,
					fraction,
					style.accent,
					crate::Color {
						a: 0.60,
						..style.text_secondary
					},
				)?;
				let inset = (20.0 * scale)
					.round()
					.clamp(1.0, vis_rect.h as f32)
					.min(vis_rect.w as f32);
				let center =
					bounds.min[0] + (inset * 0.5).floor() + ((bounds.width() - inset) * fraction).round();
				let width = (if highlighted { 3.0 } else { 2.0 } * scale)
					.round()
					.clamp(1.0, bounds.width());
				let x = (center - (width * 0.5).floor()).clamp(bounds.min[0], bounds.max[0] - width);
				let color = if highlighted {
					style.accent_hover
				} else {
					style.text
				};
				frame.filled_rect(
					Rect::new([x, bounds.min[1]], [x + width, bounds.max[1]]),
					atlas.font.white,
					col_from_f32(color.to_array()),
				);
				ui.draw_imgui(frame, |id| atlas.resolve(id))?;
			}
		}
		ViewerAudioView::Spectrum => {
			if let Some(spectrum) = &analysis.spectrum {
				ui.heatmap_matrix_at(spectrum, vis_rect, [-12.0, 6.5], 1, false)?;
			}
		}
		ViewerAudioView::Mel => {
			if let Some(mel) = &analysis.mel {
				ui.heatmap_matrix_at(mel, vis_rect, [-12.0, 6.5], 0, false)?;
			}
		}
	}
	ui.mask_rounded_rect(vis_rect, 15.0 * scale, config.style.background)?;
	ui.rect_outline_rounded_at(
		vis_rect,
		config.style.border_strong,
		scale.round().max(1.0) as u32,
		vis_rect,
		15.0 * scale,
	);
	Ok(())
}

fn waveform_seek(frame: &mut Frame<'_>, bounds: Rect) -> (Option<f32>, bool) {
	let id = frame.id("##viewer-waveform");
	let behavior = frame.button_behavior(
		id,
		bounds,
		bounds,
		button_flags::PRESSED_ON_CLICK
			| button_flags::PRESSED_ON_CLICK_RELEASE_ANYWHERE
			| button_flags::NO_NAV_FOCUS,
	);
	let fraction = (behavior.pressed || behavior.held)
		.then(|| ((frame.mouse_pos()[0] - bounds.min[0]) / bounds.width()).clamp(0.0, 1.0));
	(fraction, behavior.hovered || behavior.held)
}

#[cfg(test)]
#[path = "../../../../test/rs/lib/render/viewer_waveform_unit.rs"]
mod tests;
