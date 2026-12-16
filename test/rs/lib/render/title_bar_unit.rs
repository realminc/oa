use super::*;
use crate::imgui::{Texel, TextureId};

#[test]
fn dropdown_claims_overlapping_click_until_release() {
	let mut chrome = TitleBar::new();
	let mut dock = Context::new("Dock");
	let display = Display {
		origin: [0.0; 2],
		size: [400.0, 200.0],
		framebuffer_scale: [1.0; 2],
	};
	let clip = Rect::new([0.0; 2], display.size);
	let font = Font {
		baked_size: 13.0,
		glyphs: Default::default(),
		white: Texel {
			texture: TextureId(1),
			uv: [0.0; 2],
		},
	};
	let draw_menu = |chrome: &mut TitleBar| {
		let mut frame = chrome.context.frame(display, clip);
		frame.with_menu_bar(Rect::new([46.0, 6.0], [380.0, 40.0]), |frame| {
			frame.with_menu("File", &font, 13.0, |frame| {
				let selected = frame.menu_item("Open", "Ctrl+O", false, true, &font, 13.0);
				let bounds = Rect::new(frame.item_rect_min(), frame.item_rect_max());
				(selected, bounds)
			})
		})
	};
	let show_menu = |chrome: &mut TitleBar| {
		assert!(chrome.handle_event(&InputEvent::mouse_down(48.0, 20.0, 1, 1, 0), 1.0));
		assert!(draw_menu(chrome).is_some());
		assert!(chrome.handle_event(&InputEvent::mouse_up(48.0, 20.0, 1, 0), 1.0));
		draw_menu(chrome).expect("File menu is open").1
	};

	let overlap = show_menu(&mut chrome);
	let [x, y] = overlap.center();
	let press = InputEvent::mouse_down(x, y, 1, 1, 0);
	let release = InputEvent::mouse_up(x, y, 1, 0);
	let mut click_overlap = |chrome: &mut TitleBar| {
		let mut menu_selected = false;
		let mut pane_closed = false;
		for event in [&press, &release] {
			if !chrome.handle_event(event, 1.0) {
				dock.pointer_position([x, y]);
				dock.left_button(event.kind == InputEventKind::MouseDown);
			}
			menu_selected |= draw_menu(chrome).is_some_and(|(selected, _)| selected);
			let mut frame = dock.frame(display, clip);
			pane_closed |= frame.button("Close pane", overlap, font.white, [0; 3]);
		}
		(menu_selected, pane_closed)
	};
	assert_eq!(click_overlap(&mut chrome), (true, false));
	assert!(!chrome.has_open_menu());
	assert_eq!(click_overlap(&mut chrome), (false, true));

	show_menu(&mut chrome);
	let outside_press = InputEvent::mouse_down(300.0, 170.0, 1, 1, 0);
	let outside_release = InputEvent::mouse_up(300.0, 170.0, 1, 0);
	assert!(chrome.handle_event(&outside_press, 1.0));
	assert!(draw_menu(&mut chrome).is_none());
	assert!(chrome.handle_event(&outside_release, 1.0));
}

#[test]
fn title_bar_does_not_steal_release_from_content_drag() {
	let mut chrome = TitleBar::new();
	assert!(!chrome.handle_event(&InputEvent::mouse_down(60.0, 120.0, 1, 1, 0), 1.0));
	assert!(!chrome.handle_event(&InputEvent::mouse_move(60.0, 20.0, 0), 1.0));
	assert!(!chrome.handle_event(&InputEvent::mouse_up(60.0, 20.0, 1, 0), 1.0));
}
