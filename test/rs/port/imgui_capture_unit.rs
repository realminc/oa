use super::{MouseButton, MouseCapture};

#[test]
fn drag_ownership_is_latched_to_the_earliest_held_button() {
	let mut capture = MouseCapture::new();
	assert_eq!(capture.owner(), None);

	capture.press(MouseButton::Left, None);
	capture.press(MouseButton::Right, Some("inspector"));
	assert_eq!(capture.owner(), Some(&None));
	assert!(capture.release(MouseButton::Left));
	assert_eq!(capture.owner(), Some(&Some("inspector")));
	assert!(capture.release(MouseButton::Right));
	assert_eq!(capture.owner(), None);

	capture.press(MouseButton::Right, Some("viewport"));
	capture.press(MouseButton::Right, Some("inspector"));
	capture.press(MouseButton::Left, Some("inspector"));
	assert_eq!(capture.owner(), Some(&Some("viewport")));
	assert!(capture.release(MouseButton::Left));
	assert_eq!(capture.owner(), Some(&Some("viewport")));
	assert!(capture.release(MouseButton::Right));
	assert_eq!(capture.owner(), None);
}

#[test]
fn focus_loss_discards_capture_and_late_release() {
	let mut capture = MouseCapture::new();
	capture.press(MouseButton::Middle, Some("viewport"));
	capture.clear();
	assert_eq!(capture.owner(), None);
	assert!(!capture.release(MouseButton::Middle));
	capture.press(MouseButton::Left, Some("inspector"));
	assert_eq!(capture.owner(), Some(&Some("inspector")));
}
