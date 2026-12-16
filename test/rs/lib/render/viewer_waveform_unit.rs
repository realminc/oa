use super::{WaveformState, waveform_seek};
use crate::imgui::{Display, Rect};
use crate::{InputEvent, InputEventKind, PixelRect};

#[test]
fn waveform_scrub_owns_release_across_canvas_and_cancels_on_blur() {
	let mut state = WaveformState::default();
	let region = PixelRect::new(20, 20, 100, 40);
	let bounds = Rect::new([20.0; 2], [120.0, 60.0]);
	let display = Display {
		origin: [0.0; 2],
		size: [200.0, 100.0],
		framebuffer_scale: [1.0; 2],
	};
	let clip = Rect::new(display.origin, display.size);
	let event = |kind, x| InputEvent {
		kind,
		button: 1,
		mouse_x: x,
		mouse_y: 35.0,
		..Default::default()
	};

	let down = event(InputEventKind::MouseDown, 45.0);
	let up_outside = event(InputEventKind::MouseUp, 155.0);
	assert!(!state.handle_event(&down, Some(region), true));
	assert!(!state.handle_event(&up_outside, Some(region), false));
	assert_eq!(
		waveform_seek(&mut state.context.frame(display, clip), bounds).0,
		None
	);

	assert!(state.handle_event(&down, Some(region), false));
	assert!(state.handle_event(&up_outside, Some(region), true));
	assert_eq!(
		waveform_seek(&mut state.context.frame(display, clip), bounds).0,
		Some(0.25)
	);
	assert_eq!(
		waveform_seek(&mut state.context.frame(display, clip), bounds).0,
		Some(1.0)
	);

	assert!(state.handle_event(&down, Some(region), false));
	assert_eq!(
		waveform_seek(&mut state.context.frame(display, clip), bounds).0,
		Some(0.25)
	);
	assert!(!state.handle_event(
		&event(InputEventKind::WindowBlur, 45.0),
		Some(region),
		false
	));
	assert!(!state.handle_event(&up_outside, Some(region), false));
	assert_eq!(
		waveform_seek(&mut state.context.frame(display, clip), bounds).0,
		None
	);
}
