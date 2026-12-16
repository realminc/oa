use super::{InputChange, InputQueue, MouseButton};

fn drain(queue: &mut InputQueue<usize>, editing_text: bool) -> Vec<usize> {
	let mut events = Vec::new();
	queue.drain_frame(editing_text, |event| events.push(event));
	events
}

#[test]
fn mouse_batch_matches_dear_imgui_frame_boundaries() {
	use InputChange::{MouseButton as Button, MousePosition, MouseWheel};

	let mut queue = InputQueue::new();
	for (index, change) in [
		MousePosition,
		Button(MouseButton::Left),
		Button(MouseButton::Right),
		MousePosition,
		Button(MouseButton::Left),
		Button(MouseButton::Right),
		MouseWheel,
		MouseWheel,
	]
	.into_iter()
	.enumerate()
	{
		queue.push(change, index);
	}
	assert_eq!(drain(&mut queue, false), [0, 1, 2]);
	assert_eq!(drain(&mut queue, false), [3, 4, 5]);
	assert_eq!(drain(&mut queue, false), [6, 7]);
	assert!(drain(&mut queue, false).is_empty());
}

#[test]
fn committed_text_and_editing_keys_match_dear_imgui_frame_boundaries() {
	let letter = |down| InputChange::Key {
		key: 1,
		down,
		may_produce_text: true,
	};
	let arrow = |down| InputChange::Key {
		key: 2,
		down,
		may_produce_text: false,
	};
	let mut queue = InputQueue::new();
	for (index, change) in [
		letter(true),
		InputChange::Text,
		arrow(true),
		InputChange::Text,
		letter(false),
		arrow(false),
	]
	.into_iter()
	.enumerate()
	{
		queue.push(change, index);
	}
	assert_eq!(drain(&mut queue, true), [0, 1]);
	assert_eq!(drain(&mut queue, true), [2]);
	assert_eq!(drain(&mut queue, true), [3, 4]);
	assert_eq!(drain(&mut queue, true), [5]);
	assert!(drain(&mut queue, true).is_empty());
}

#[test]
fn clear_cancels_the_suffix_and_forgets_held_keys() {
	let key = |down| InputChange::Key {
		key: 1,
		down,
		may_produce_text: true,
	};
	let mut queue = InputQueue::new();
	queue.push(key(true), 0);
	queue.push(key(false), 1);
	assert_eq!(drain(&mut queue, false), [0]);
	queue.clear();
	queue.push(key(true), 2);
	queue.push(key(false), 3);
	assert_eq!(drain(&mut queue, false), [2]);
	assert_eq!(drain(&mut queue, false), [3]);
}
