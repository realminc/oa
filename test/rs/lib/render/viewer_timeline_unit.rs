use std::collections::BTreeMap;

use super::*;
use crate::imgui::{Glyph, Texel, TextureId};

fn test_font() -> Font {
	let white = Texel {
		texture: TextureId(1),
		uv: [0.5, 0.5],
	};
	let mut glyphs = BTreeMap::new();
	for code in 32u32..127 {
		let ch = char::from_u32(code).unwrap();
		glyphs.insert(
			ch,
			Glyph {
				advance: 8.0,
				bounds: Rect::new([0.0, 0.0], [7.0, 12.0]),
				uv: Rect::new([0.0, 0.0], [0.1, 0.1]),
			},
		);
	}
	Font {
		baked_size: 14.0,
		glyphs,
		white,
	}
}

#[test]
fn video_transport_leaves_canvas_gestures_available_at_each_scale() {
	for scale in [1.0, 1.5, 2.0] {
		let viewport = PixelRect::new(0, 0, (1280.0 * scale) as u32, (720.0 * scale) as u32);
		assert!(!owns_pointer(viewport, scale, 360.0 * scale));
		let bar = geometry(viewport, scale);
		assert!(owns_pointer(viewport, scale, bar.y as f32));
		assert!(owns_pointer(viewport, scale, viewport.h as f32 - 1.0));
		assert!(!owns_pointer(viewport, scale, viewport.h as f32));
	}
}

#[test]
fn imgui_transport_scrubs_pauses_resumes_and_toggles_controls() {
	let viewport = PixelRect::new(0, 0, 800, 480);
	let scale = 1.0;
	let font = test_font();
	let style = Style::dark_modern();
	let mut state = TransportState::default();
	let bar = geometry(viewport, scale);
	let controls_y = bar.y as f32 + bar.h as f32 + 4.0;

	let mut playing = true;
	let mut pos_us = 2_000_000u64;
	let dur_us = 10_000_000u64;

	let step = |state: &mut TransportState, playing: bool, pos_us: u64| -> TransportActions {
		let snap = TransportSnapshot {
			title: "clip.mp4",
			duration_us: dur_us,
			position_us: pos_us,
			is_playing: playing,
			is_audio_mode: true,
			audio_available: true,
			muted: false,
			volume: 0.75,
			output_peak: 0.25,
			loop_media: false,
			audio_view: ViewerAudioView::Waveform,
			show_stats: false,
			show_canvas_grid: false,
			text_color: hex_rgba(0xFFFF_FFFF),
			surface_color: hex_rgba(0x3030_30FF),
			accent_color: hex_rgba(0x0078_D4FF),
		};
		let display = Display {
			origin: [0.0; 2],
			size: [viewport.w as f32, viewport.h as f32],
			framebuffer_scale: [1.0; 2],
		};
		let clip = Rect::new([0.0; 2], [viewport.w as f32, viewport.h as f32]);
		let mut frame = state.context.frame(display, clip);
		let act = submit_transport(
			&mut frame,
			viewport,
			scale,
			&font,
			&font,
			&style,
			&snap,
			&mut state.show_remaining,
			&mut state.scrubbing,
			&mut state.resume_after_scrub,
		);
		let _ = frame.finish();
		act
	};

	// Frame 1: initial layout.
	let _ = step(&mut state, playing, pos_us);

	// Press at midpoint of scrubber bar -> pauses playback and seeks to ~0.5.
	let mid_x = bar.x as f32 + bar.w as f32 * 0.5;
	let mid_y = bar.y as f32 + bar.h as f32 * 0.5;
	assert!(state.handle_event(
		&InputEvent {
			kind: InputEventKind::MouseDown,
			button: 1,
			mouse_x: mid_x,
			mouse_y: mid_y,
			..Default::default()
		},
		viewport,
		scale,
	));
	let act = step(&mut state, playing, pos_us);
	assert!(act.pause_for_scrub);
	let frac = act.seek_fraction.expect("scrubber emits seek fraction");
	assert!((frac - 0.5).abs() < 0.02, "frac={frac}");
	playing = false;
	pos_us = (frac as f64 * dur_us as f64) as u64;
	assert!(state.is_scrubbing());

	// Drag to 75% and release -> resumes playback.
	let x75 = bar.x as f32 + bar.w as f32 * 0.75;
	assert!(state.handle_event(
		&InputEvent {
			kind: InputEventKind::MouseMove,
			mouse_x: x75,
			mouse_y: mid_y,
			..Default::default()
		},
		viewport,
		scale,
	));
	let act = step(&mut state, playing, pos_us);
	assert!((act.seek_fraction.unwrap_or(0.0) - 0.75).abs() < 0.02);

	state.handle_event(
		&InputEvent {
			kind: InputEventKind::MouseUp,
			button: 1,
			mouse_x: x75,
			mouse_y: mid_y,
			..Default::default()
		},
		viewport,
		scale,
	);
	let act = step(&mut state, playing, pos_us);
	assert!(act.resume_after_scrub);
	playing = true;
	assert!(!state.is_scrubbing());

	// Click Play/Pause button at left of control row.
	let play_x = bar.x as f32 + 17.0;
	let play_y = controls_y + 17.0;
	state.handle_event(
		&InputEvent {
			kind: InputEventKind::MouseDown,
			button: 1,
			mouse_x: play_x,
			mouse_y: play_y,
			..Default::default()
		},
		viewport,
		scale,
	);
	let _ = step(&mut state, playing, pos_us);
	state.handle_event(
		&InputEvent {
			kind: InputEventKind::MouseUp,
			button: 1,
			mouse_x: play_x,
			mouse_y: play_y,
			..Default::default()
		},
		viewport,
		scale,
	);
	let act = step(&mut state, playing, pos_us);
	assert!(act.toggle_play);

	// Click Settings button at right edge -> opens native ImGui playback settings popup.
	let set_x = (bar.x + bar.w as i32) as f32 - 17.0;
	state.handle_event(
		&InputEvent {
			kind: InputEventKind::MouseDown,
			button: 1,
			mouse_x: set_x,
			mouse_y: play_y,
			..Default::default()
		},
		viewport,
		scale,
	);
	let _ = step(&mut state, playing, pos_us);
	state.handle_event(
		&InputEvent {
			kind: InputEventKind::MouseUp,
			button: 1,
			mouse_x: set_x,
			mouse_y: play_y,
			..Default::default()
		},
		viewport,
		scale,
	);
	let _ = step(&mut state, playing, pos_us);
	assert!(state.has_open_popup());

	// Escape closes the settings popup.
	assert!(state.handle_event(
		&InputEvent {
			kind: InputEventKind::KeyDown,
			key: InputKey::Escape,
			..Default::default()
		},
		viewport,
		scale,
	));
	let _ = step(&mut state, playing, pos_us);
	assert!(!state.has_open_popup());
}
