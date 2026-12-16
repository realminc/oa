//! Native Dear ImGui playback transport layout and controls.
//! Donor: `oa::Viewer` temporal transport bar rendered via `crate::imgui`.

use super::{
	MediaState,
	config::{ViewerAudioView, ViewerConfig},
	widget_input::mouse_button,
};
use crate::{
	InputEvent, InputEventKind, Key as InputKey, Result,
	imgui::{
		Context, Display, Font, Frame, Key as ImguiKey, MouseButton, Rect, RoundCorners, Style,
		col_from_f32, hex_rgba,
	},
	ui::{ImguiFont, PixelRect, Ui, UiIcon},
};

/// Timeline scrubber row. The title row sits directly above it and the
/// control row directly below it within the bottom transport block.
pub(super) fn geometry(viewport: PixelRect, scale: f32) -> PixelRect {
	let px = |value: f32| (value * scale).round().max(1.0) as i32;
	let margin = px(if viewport.w as f32 / scale >= 550.0 {
		24.0
	} else {
		12.0
	});
	let inset = margin + px(12.0);
	PixelRect::new(
		inset,
		(viewport.h as i32 - margin - px(4.0) - px(34.0) * 2).max(0),
		(viewport.w as i32 - inset * 2).max(1) as u32,
		px(34.0) as u32,
	)
}

fn timestamp(microseconds: u64) -> String {
	let seconds = microseconds / 1_000_000;
	if seconds >= 3600 {
		format!(
			"{}:{:02}:{:02}",
			seconds / 3600,
			seconds / 60 % 60,
			seconds % 60
		)
	} else {
		format!("{}:{:02}", seconds / 60, seconds % 60)
	}
}

/// Only the bottom transport block owns timeline pointer gestures. The rest
/// of a video window remains the same navigable canvas as an image window.
pub(super) fn owns_pointer(viewport: PixelRect, scale: f32, y: f32) -> bool {
	let bar = geometry(viewport, scale);
	let title_top = bar.y - (34.0 * scale).round().max(1.0) as i32;
	y >= title_top as f32 && y < viewport.h as f32
}

/// Persistent transport interaction state + native ImGui context for playback
/// controls and the playback settings popup.
pub(super) struct TransportState {
	pub show_remaining: bool,
	pub(super) waveform: super::audio_mode::WaveformState,
	scrubbing: bool,
	resume_after_scrub: bool,
	context: Context,
	font: Option<ImguiFont>,
	icons: Option<ImguiFont>,
	owns_press: bool,
}

impl Default for TransportState {
	fn default() -> Self {
		Self {
			show_remaining: false,
			waveform: Default::default(),
			scrubbing: false,
			resume_after_scrub: false,
			context: Context::new("ViewerTimeline"),
			font: None,
			icons: None,
			owns_press: false,
		}
	}
}

impl TransportState {
	pub(super) fn has_open_popup(&self) -> bool {
		self.context.has_open_popup()
	}

	pub(super) fn is_scrubbing(&self) -> bool {
		self.scrubbing || self.owns_press
	}

	pub(super) fn cancel(&mut self) {
		self.context.cancel_pointer();
		self.owns_press = false;
		self.scrubbing = false;
	}

	/// Route pointer/Escape events into the native ImGui transport context.
	/// Returns `true` when the transport bar or its settings popup owns the event.
	pub(super) fn handle_event(
		&mut self,
		event: &InputEvent,
		viewport: PixelRect,
		scale: f32,
	) -> bool {
		let in_bar = owns_pointer(viewport, scale, event.mouse_y);
		let popup_open = self.context.has_open_popup();
		match event.kind {
			InputEventKind::WindowBlur => {
				self.cancel();
				false
			}
			InputEventKind::KeyDown if popup_open && event.key == InputKey::Escape => {
				self.context.key_event(ImguiKey::Escape, true);
				true
			}
			InputEventKind::KeyUp if event.key == InputKey::Escape => {
				self.context.key_event(ImguiKey::Escape, false);
				false
			}
			InputEventKind::MouseMove if in_bar || popup_open || self.owns_press => {
				self
					.context
					.pointer_position([event.mouse_x, event.mouse_y]);
				popup_open || self.owns_press
			}
			InputEventKind::MouseDown if in_bar || popup_open => {
				if let Some(btn) = mouse_button(event.button) {
					self
						.context
						.pointer_position([event.mouse_x, event.mouse_y]);
					self.context.mouse_button(btn, true);
					if btn == MouseButton::Left {
						self.owns_press = true;
					}
				}
				true
			}
			InputEventKind::MouseUp if self.owns_press || in_bar || popup_open => {
				if let Some(btn) = mouse_button(event.button) {
					self
						.context
						.pointer_position([event.mouse_x, event.mouse_y]);
					self.context.mouse_button(btn, false);
					if btn == MouseButton::Left {
						self.owns_press = false;
					}
				}
				popup_open || in_bar
			}
			_ => false,
		}
	}
}

/// Interactive horizontal scrubber track rendered via native Dear ImGui.
/// Returns `(value_changed, is_held)`.
#[allow(clippy::too_many_arguments)]
fn scrubber_bar(
	frame: &mut Frame<'_>,
	id_label: &str,
	rect: Rect,
	value: &mut f32,
	track_col: u32,
	fill_col: u32,
	thumb_col: u32,
	scale: f32,
	white: crate::imgui::Texel,
) -> (bool, bool) {
	let id = frame.id(id_label);
	let beh = frame.button_behavior(
		id,
		rect,
		rect,
		crate::imgui::button_flags::PRESSED_ON_CLICK | crate::imgui::button_flags::NO_NAV_FOCUS,
	);
	let mut changed = false;
	if beh.held {
		let w = rect.width().max(1.0);
		let next = ((frame.mouse_pos()[0] - rect.min[0]) / w).clamp(0.0, 1.0);
		if (next - *value).abs() > 1e-5 {
			*value = next;
			changed = true;
		}
	}
	let bar_h = if beh.hovered || beh.held {
		(6.0 * scale).round().max(2.0)
	} else {
		(4.0 * scale).round().max(2.0)
	};
	let cy = rect.center()[1];
	let track = Rect::new(
		[rect.min[0], (cy - bar_h * 0.5).round()],
		[rect.max[0], (cy + bar_h * 0.5).round()],
	);
	let radius = bar_h * 0.5;
	frame.rect_filled_rounded(track, track_col, radius, RoundCorners::ALL, white);
	let fill_w = (rect.width() * value.clamp(0.0, 1.0)).round();
	if fill_w > 0.0 {
		let fill = Rect::new(
			track.min,
			[(track.min[0] + fill_w).min(track.max[0]), track.max[1]],
		);
		frame.rect_filled_rounded(fill, fill_col, radius, RoundCorners::ALL, white);
	}
	if beh.hovered || beh.held {
		let thumb_x = (track.min[0] + fill_w).clamp(track.min[0], track.max[0]);
		let thumb_r = if beh.held {
			(7.0 * scale).round().max(4.0)
		} else {
			(5.5 * scale).round().max(3.5)
		};
		frame.circle_filled([thumb_x, cy], thumb_r, thumb_col, 16, white);
	}
	(changed, beh.held)
}

#[cfg(test)]
#[path = "../../../../test/rs/lib/render/viewer_timeline_unit.rs"]
mod tests;

/// Media snapshot + outputs from one transport frame (separated from `Ui` so
/// unit tests can verify transport interactions headlessly).
struct TransportSnapshot<'a> {
	title: &'a str,
	duration_us: u64,
	position_us: u64,
	is_playing: bool,
	is_audio_mode: bool,
	audio_available: bool,
	muted: bool,
	volume: f32,
	output_peak: f32,
	loop_media: bool,
	audio_view: ViewerAudioView,
	show_stats: bool,
	show_canvas_grid: bool,
	text_color: u32,
	surface_color: u32,
	accent_color: u32,
}

#[derive(Default)]
struct TransportActions {
	pause_for_scrub: bool,
	resume_after_scrub: bool,
	seek_fraction: Option<f32>,
	toggle_play: bool,
	step_delta: i32,
	toggle_mute: bool,
	set_volume: Option<f32>,
	toggle_loop: bool,
	set_audio_view: Option<ViewerAudioView>,
	toggle_stats: bool,
	toggle_grid: bool,
}

#[allow(clippy::too_many_arguments)]
fn submit_transport(
	frame: &mut Frame<'_>,
	viewport: PixelRect,
	scale: f32,
	font: &Font,
	icons: &Font,
	style: &Style,
	snap: &TransportSnapshot<'_>,
	show_remaining: &mut bool,
	scrubbing: &mut bool,
	resume_after_scrub: &mut bool,
) -> TransportActions {
	let mut actions = TransportActions::default();
	let bar_px = geometry(viewport, scale);
	let size = (34.0 * scale).round().max(1.0);
	let gap = (4.0 * scale).round().max(1.0);
	let controls_y = bar_px.y as f32 + bar_px.h as f32 + gap;
	let title_size = (18.0 * scale).round().max(11.0);
	let label_size = (12.0 * scale).round().max(9.0);
	let icon_size = (13.0 * scale).round().max(9.0);
	let hover_inset = (5.0 * scale).round();

	// Title row.
	let title_rect = Rect::new(
		[bar_px.x as f32, (bar_px.y as f32 - size).max(0.0)],
		[(bar_px.x + bar_px.w as i32) as f32, bar_px.y as f32],
	);
	frame.label_ellipsis(
		snap.title,
		font,
		title_size,
		title_rect,
		[0.0, 0.7],
		snap.text_color,
	);

	// Timeline scrubber row.
	if snap.duration_us != 0 {
		let bar_rect = Rect::new(
			[bar_px.x as f32, bar_px.y as f32],
			[
				(bar_px.x + bar_px.w as i32) as f32,
				(bar_px.y + bar_px.h as i32) as f32,
			],
		);
		let mut fraction = (snap.position_us as f64 / snap.duration_us as f64).clamp(0.0, 1.0) as f32;
		let (seek, active) = scrubber_bar(
			frame,
			"##viewer-transport",
			bar_rect,
			&mut fraction,
			snap.surface_color,
			snap.accent_color,
			hex_rgba(0xFFFF_FFFF),
			scale,
			font.white,
		);
		if active && !*scrubbing {
			*resume_after_scrub = snap.is_playing;
			actions.pause_for_scrub = true;
		}
		if seek {
			actions.seek_fraction = Some(fraction);
		}
		if !active && *scrubbing && std::mem::take(resume_after_scrub) && !snap.is_playing {
			actions.resume_after_scrub = true;
		}
		*scrubbing = active;
	}

	let icon_btn = |frame: &mut Frame<'_>,
	                id: &str,
	                rect: Rect,
	                icon: UiIcon,
	                enabled: bool,
	                tooltip: &str|
	 -> bool {
		let pressed = if enabled {
			frame.button(id, rect, font.white, [0, 0, 0])
		} else {
			false
		};
		let hovered = enabled && frame.is_item_hovered();
		let active = enabled && frame.is_item_active();
		if hovered || active {
			let bg = if active {
				style.colors.button_active
			} else {
				style.colors.button_hovered
			};
			let radius = ((rect.width() - hover_inset * 2.0) * 0.5).max(rect.width() * 0.30);
			frame.circle_filled(rect.center(), radius, bg, 20, font.white);
		}
		if let Some(ch) = char::from_u32(icon.codepoint()) {
			let fg = if !enabled {
				style.colors.text_disabled
			} else if hovered || active {
				hex_rgba(0xFFFF_FFFF)
			} else {
				snap.text_color
			};
			frame.icon_centered(ch, icons, icon_size, rect, fg);
		}
		if enabled {
			frame.set_item_tooltip(tooltip, font, label_size);
		}
		pressed
	};

	// Control row: play, step back, step forward, mute, volume slider + peak meter,
	// elapsed/remaining toggle, and settings popup trigger at the right edge.
	let play_rect = Rect::new(
		[bar_px.x as f32, controls_y],
		[bar_px.x as f32 + size, controls_y + size],
	);
	if icon_btn(
		frame,
		"##play_pause",
		play_rect,
		if snap.is_playing {
			UiIcon::Pause
		} else {
			UiIcon::Play
		},
		true,
		if snap.is_playing { "Pause" } else { "Play" },
	) {
		actions.toggle_play = true;
	}

	let prev_rect = Rect::new(
		[play_rect.max[0] + gap, controls_y],
		[play_rect.max[0] + gap + size, controls_y + size],
	);
	if icon_btn(
		frame,
		"##step_back",
		prev_rect,
		UiIcon::Previous,
		true,
		"Step backward",
	) {
		actions.step_delta = -1;
	}

	let next_rect = Rect::new(
		[prev_rect.max[0] + gap, controls_y],
		[prev_rect.max[0] + gap + size, controls_y + size],
	);
	if icon_btn(
		frame,
		"##step_fwd",
		next_rect,
		UiIcon::Next,
		true,
		"Step forward",
	) {
		actions.step_delta = 1;
	}

	let vol_rect = Rect::new(
		[next_rect.max[0] + gap, controls_y],
		[next_rect.max[0] + gap + size, controls_y + size],
	);
	if icon_btn(
		frame,
		"##mute_btn",
		vol_rect,
		if snap.muted {
			UiIcon::Muted
		} else {
			UiIcon::Volume
		},
		snap.audio_available,
		if snap.muted { "Unmute" } else { "Mute" },
	) {
		actions.toggle_mute = true;
	}

	let end = if snap.duration_us == 0 {
		"–".to_owned()
	} else if *show_remaining {
		format!(
			"-{}",
			timestamp(snap.duration_us.saturating_sub(snap.position_us))
		)
	} else {
		timestamp(snap.duration_us)
	};
	let elapsed = format!("{} / {}", timestamp(snap.position_us), end);
	let space = (10.0 * scale).round().max(1.0);
	let mut text_x = vol_rect.max[0] + space;
	let text_width = font
		.line_width(&elapsed, label_size)
		.max(elapsed.len() as f32 * 7.5 * scale)
		.ceil()
		.max(1.0);
	let settings_x = (bar_px.x + bar_px.w as i32) as f32 - size;
	let settings_rect = Rect::new(
		[settings_x, controls_y],
		[settings_x + size, controls_y + size],
	);

	if snap.audio_available {
		let available = settings_x - text_x - text_width - 2.0 * space;
		if available >= 64.0 * scale {
			let slider_w = available.min((96.0 * scale).round());
			let slider_rect = Rect::new([text_x, controls_y], [text_x + slider_w, controls_y + size]);
			let mut gain = snap.volume;
			let (vol_changed, _) = scrubber_bar(
				frame,
				"##volume_slider",
				slider_rect,
				&mut gain,
				snap.surface_color,
				snap.accent_color,
				hex_rgba(0xFFFF_FFFF),
				scale,
				font.white,
			);
			if vol_changed {
				actions.set_volume = Some(gain);
			}
			text_x += slider_w + space;
			let meter_w = (34.0 * scale).round().max(1.0);
			if settings_x - text_x >= text_width + meter_w + 2.0 * space {
				let meter_h = (4.0 * scale).round().max(1.0);
				let meter_y = controls_y + ((size - meter_h) * 0.5).round();
				let meter_rect = Rect::new([text_x, meter_y], [text_x + meter_w, meter_y + meter_h]);
				let r = meter_h * 0.5;
				frame.rect_filled_rounded(
					meter_rect,
					snap.surface_color,
					r,
					RoundCorners::ALL,
					font.white,
				);
				let peak_w = (meter_w * snap.output_peak.max(0.0).sqrt().clamp(0.0, 1.0)).round();
				if peak_w > 0.0 {
					let peak_rect = Rect::new(
						[text_x, meter_y],
						[(text_x + peak_w).min(text_x + meter_w), meter_y + meter_h],
					);
					frame.rect_filled_rounded(
						peak_rect,
						snap.accent_color,
						r,
						RoundCorners::ALL,
						font.white,
					);
				}
				text_x += meter_w + space;
			}
		}
	}

	let time_rect = Rect::new(
		[text_x, controls_y],
		[text_x + text_width, controls_y + size],
	);
	if frame.button("##toggle_remaining", time_rect, font.white, [0, 0, 0]) {
		*show_remaining = !*show_remaining;
	}
	frame.label(
		&elapsed,
		font,
		label_size,
		time_rect,
		[0.0, 0.5],
		snap.text_color,
	);

	if icon_btn(
		frame,
		"##playback_settings",
		settings_rect,
		UiIcon::Settings,
		true,
		"Playback settings",
	) {
		frame.open_popup_anchored("##timeline_settings", settings_rect);
	}

	let menu_font = (13.0 * scale).round().max(10.0);
	frame.with_popup("##timeline_settings", [176.0 * scale, 0.0], font, |frame| {
		if frame.menu_item("Loop", "", snap.loop_media, true, font, menu_font) {
			actions.toggle_loop = true;
			frame.close_current_popup();
		}
		if snap.is_audio_mode {
			frame.separator(font);
			for (label, view) in [
				("Waveform", ViewerAudioView::Waveform),
				("Spectrum", ViewerAudioView::Spectrum),
				("Mel Spectrogram", ViewerAudioView::Mel),
			] {
				if frame.menu_item(label, "", snap.audio_view == view, true, font, menu_font) {
					actions.set_audio_view = Some(view);
					frame.close_current_popup();
				}
			}
		}
		frame.separator(font);
		if frame.menu_item("Statistics", "", snap.show_stats, true, font, menu_font) {
			actions.toggle_stats = true;
			frame.close_current_popup();
		}
		if frame.menu_item(
			"Canvas Grid",
			"",
			snap.show_canvas_grid,
			!snap.is_audio_mode,
			font,
			menu_font,
		) {
			actions.toggle_grid = true;
			frame.close_current_popup();
		}
	});

	actions
}

pub(super) fn render(
	ui: &mut Ui<'_>,
	media: &mut MediaState,
	config: &mut ViewerConfig,
	viewport: PixelRect,
	state: &mut TransportState,
) -> Result<()> {
	if viewport.w == 0 || viewport.h == 0 {
		return Ok(());
	}
	let scale = ui.content_scale();
	let font_size = (13.0 * scale).round().max(9.0);
	let icon_size = (13.0 * scale).round().max(9.0);
	let font_owner = ui.imgui_font(&mut state.font, font_size)?;
	let icon_owner = ui.imgui_icons(&mut state.icons, icon_size)?;
	let font = &font_owner.font;
	let icons = &icon_owner.font;
	let style = Style::dark_modern().scaled(scale);
	state.context.set_font_size(font_size);
	state.context.set_style(style.clone());

	let to_u32 = |c: crate::Color| col_from_f32([c.r, c.g, c.b, c.a]);
	let is_audio_mode = matches!(media, MediaState::Audio { .. });
	let (audio_available, muted, volume, output_peak) = match media.audio_player() {
		Some(p) => (true, p.is_muted(), p.volume(), p.output_peak()),
		None => (false, false, 1.0, 0.0),
	};
	let snap = TransportSnapshot {
		title: &config.title,
		duration_us: media.duration_us(),
		position_us: media.position_us(),
		is_playing: media.is_playing(),
		is_audio_mode,
		audio_available,
		muted,
		volume,
		output_peak,
		loop_media: config.loop_media,
		audio_view: config.audio_view,
		show_stats: config.show_stats,
		show_canvas_grid: config.show_canvas_grid,
		text_color: to_u32(config.style.text),
		surface_color: to_u32(config.style.surface),
		accent_color: to_u32(config.style.accent),
	};

	let display = Display {
		origin: [0.0; 2],
		size: [viewport.w as f32, viewport.h as f32],
		framebuffer_scale: [1.0; 2],
	};
	let full_clip = Rect::new([0.0; 2], [viewport.w as f32, viewport.h as f32]);
	let mut frame = state.context.frame(display, full_clip);
	let actions = submit_transport(
		&mut frame,
		viewport,
		scale,
		font,
		icons,
		&style,
		&snap,
		&mut state.show_remaining,
		&mut state.scrubbing,
		&mut state.resume_after_scrub,
	);
	let font_tex = font.white.texture;
	let icon_tex = icons.white.texture;
	ui.imgui_draw(frame.finish(), |id| {
		if id == font_tex {
			Some((&font_owner.texture, false))
		} else if id == icon_tex {
			Some((&icon_owner.texture, false))
		} else {
			None
		}
	})?;

	// Apply requested playback & settings mutations.
	if actions.pause_for_scrub {
		media.pause_playback()?;
	}
	if let Some(fraction) = actions.seek_fraction {
		media.seek_fraction(fraction)?;
	}
	if actions.resume_after_scrub || actions.toggle_play {
		media.toggle_play()?;
	}
	if actions.step_delta != 0 {
		media.step_temporal(actions.step_delta)?;
	}
	if actions.toggle_mute
		&& let Some(player) = media.audio_player()
	{
		player.set_muted(!muted)?;
	}
	if let Some(gain) = actions.set_volume
		&& let Some(player) = media.audio_player()
	{
		player.set_volume(gain)?;
		player.set_muted(false)?;
	}
	if actions.toggle_loop {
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
	if let Some(view) = actions.set_audio_view {
		config.audio_view = view;
	}
	if actions.toggle_stats {
		config.show_stats = !config.show_stats;
	}
	if actions.toggle_grid {
		config.show_canvas_grid = !config.show_canvas_grid;
	}

	Ok(())
}
