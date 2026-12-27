//! Private `oa::ui` widget-behavior tests (attached via `#[path]` so they can
//! exercise `pub(crate)` field widgets directly).

use super::*;
use crate::{DeviceSelection, Runtime};

#[test]
fn imgui_popup_captures_platform_keys_until_release() {
	use crate::ui::imgui::{Context, Display, Rect, WidgetTextInput};

	let mut context = Context::new("popup input");
	let mut input = WidgetTextInput::default();
	let display = Display {
		origin: [0.0; 2],
		size: [320.0, 240.0],
		framebuffer_scale: [1.0; 2],
	};
	let clip = Rect::new(display.origin, display.size);
	let event = |kind, key| InputEvent {
		kind,
		key,
		..Default::default()
	};
	assert!(!input.handle(
		&mut context,
		&event(InputEventKind::KeyDown, Key::Delete),
		true,
		|| None
	));
	{
		let mut frame = context.frame(display, clip);
		frame.open_popup("menu");
		frame.finish();
	}
	assert!(input.handle(
		&mut context,
		&event(InputEventKind::KeyDown, Key::Delete),
		true,
		|| None
	));
	assert!(input.handle(
		&mut context,
		&event(InputEventKind::KeyDown, Key::Escape),
		true,
		|| None
	));
	{
		let mut frame = context.frame(display, clip);
		assert!(!frame.is_popup_open("menu"));
		frame.finish();
	}
	for key in [Key::Delete, Key::Escape] {
		assert!(input.handle(
			&mut context,
			&event(InputEventKind::KeyUp, key),
			true,
			|| None
		));
	}
	assert!(!input.handle(
		&mut context,
		&event(InputEventKind::KeyDown, Key::Delete),
		true,
		|| None
	));
}

impl Ui<'_> {
	fn slider_f32_field(&mut self, id: &str, rect: PixelRect, value: &mut f32) -> bool {
		self.slider_f32_impl(id, Some(rect), value, Some((0.0, 1.0)), 0.0, None)
	}
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn pointer_crossing_cannot_activate_a_splitter_or_stale_hovered_field() -> crate::Result<()> {
	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 160, 64)?;
	let root = PixelRect::new(0, 0, 160, 64);
	let field = PixelRect::new(88, 8, 64, 24);
	let event = |kind, x, dx| InputEvent {
		kind,
		mouse_x: x,
		mouse_y: 16.0,
		mouse_dx: dx,
		button: 1,
		..InputEvent::default()
	};
	let draw = |ui: &mut Ui<'_>, ratio: &mut f32, value: &mut f32| {
		ui.begin_frame(0.0);
		ui.split_pane("panes", root, ratio, UiSplitConfig::default());
		ui.slider_f32_field("value", field, value);
		ui.end_frame();
	};
	let mut ratio = 0.5;
	let mut value = 0.25;
	ui.route_event(&event(InputEventKind::MouseMove, 100.0, 0.0));
	draw(&mut ui, &mut ratio, &mut value);
	// The event batch changes pointer position before any widget draws again.
	ui.route_event(&event(InputEventKind::MouseDown, 30.0, 0.0));
	ui.route_event(&event(InputEventKind::MouseMove, 79.0, 49.0));
	draw(&mut ui, &mut ratio, &mut value);
	ui.route_event(&event(InputEventKind::MouseMove, 110.0, 31.0));
	draw(&mut ui, &mut ratio, &mut value);
	assert_eq!(ratio, 0.5);
	assert_eq!(value, 0.25);

	ui.route_event(&event(InputEventKind::MouseUp, 110.0, 0.0));
	draw(&mut ui, &mut ratio, &mut value);
	ui.route_event(&event(InputEventKind::MouseMove, 100.0, -10.0));
	ui.route_event(&event(InputEventKind::MouseDown, 100.0, 0.0));
	draw(&mut ui, &mut ratio, &mut value);
	assert_eq!(value, 0.25, "motion before the press is not a scrub");
	ui.route_event(&event(InputEventKind::MouseMove, 108.0, 8.0));
	draw(&mut ui, &mut ratio, &mut value);
	assert_eq!(value, 0.375);
	ui.route_event(&event(InputEventKind::WindowBlur, 108.0, 0.0));
	ui.route_event(&event(InputEventKind::MouseMove, 128.0, 20.0));
	draw(&mut ui, &mut ratio, &mut value);
	assert_eq!(value, 0.375);
	assert!(!ui.input().pointer_down);

	ui.route_event(&event(InputEventKind::MouseDown, 108.0, 0.0));
	ui.route_event(&event(InputEventKind::MouseMove, 116.0, 8.0));
	ui.route_event(&event(InputEventKind::MouseUp, 116.0, 0.0));
	ui.route_event(&event(InputEventKind::MouseMove, 144.0, 28.0));
	draw(&mut ui, &mut ratio, &mut value);
	assert_eq!(
		value, 0.5,
		"only held motion contributes to a same-frame scrub"
	);
	ui.close()
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn slider_field_scrubs_relative_with_modifier_rates() -> crate::Result<()> {
	use crate::input::{INPUT_MOD_SHIFT, InputEvent, InputEventKind};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 96, 48)?;
	let field = PixelRect::new(8, 8, 80, 24);
	let event = |kind, x, y, dx, modifiers| InputEvent {
		kind,
		mouse_x: x,
		mouse_y: y,
		mouse_dx: dx,
		button: 1,
		modifiers,
		..InputEvent::default()
	};
	let mut value = 0.25f32;
	// Press inside the field: relative scrub must not snap on press.
	ui.route_event(&event(InputEventKind::MouseMove, 48.0, 16.0, 0.0, 0));
	ui.route_event(&event(InputEventKind::MouseDown, 48.0, 16.0, 0.0, 0));
	ui.begin_frame(0.0);
	ui.begin_panel("p", PixelRect::new(0, 0, 96, 48));
	ui.slider_f32_field("s", field, &mut value);
	ui.end_panel();
	ui.end_frame();
	assert_eq!(value, 0.25, "press must not jump the value");
	// Drag 10 px: (max-min)/w * 10 = 1.0/80 * 10 = 0.125.
	ui.route_event(&event(InputEventKind::MouseMove, 58.0, 16.0, 10.0, 0));
	ui.begin_frame(0.0);
	ui.begin_panel("p", PixelRect::new(0, 0, 96, 48));
	ui.slider_f32_field("s", field, &mut value);
	ui.end_panel();
	ui.end_frame();
	assert!((value - 0.375).abs() < 1e-4, "10px drag: {value}");
	// Shift drag 10 px: fine rate 0.1 → +0.0125.
	ui.route_event(&event(
		InputEventKind::MouseMove,
		68.0,
		16.0,
		10.0,
		INPUT_MOD_SHIFT,
	));
	ui.begin_frame(0.0);
	ui.begin_panel("p", PixelRect::new(0, 0, 96, 48));
	ui.slider_f32_field("s", field, &mut value);
	ui.end_panel();
	ui.end_frame();
	assert!((value - 0.3875).abs() < 1e-4, "shift drag: {value}");
	// Release — a stray move afterwards must not scrub.
	ui.route_event(&event(InputEventKind::MouseUp, 68.0, 16.0, 0.0, 0));
	ui.route_event(&event(InputEventKind::MouseMove, 88.0, 16.0, 20.0, 0));
	ui.begin_frame(0.0);
	ui.begin_panel("p", PixelRect::new(0, 0, 96, 48));
	ui.slider_f32_field("s", field, &mut value);
	ui.end_panel();
	ui.end_frame();
	assert!((value - 0.3875).abs() < 1e-4, "released move: {value}");
	ui.close()?;
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn slider_field_type_in_and_reset() -> crate::Result<()> {
	use crate::input::{INPUT_MOD_CTRL, InputEvent, InputEventKind, Key};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 96, 48)?;
	let field = PixelRect::new(8, 8, 80, 24);
	let mut value = 0.25f32;
	let frame = |ui: &mut Ui, value: &mut f32| {
		ui.begin_frame(0.0);
		ui.begin_panel("p", PixelRect::new(0, 0, 96, 48));
		ui.slider_f32_field_reset("s", field, value, 0.0, 1.0, 0.5);
		ui.end_panel();
		ui.end_frame();
	};
	// Reset mark: press in the field's trailing 14 px restores the default.
	ui.route_event(&InputEvent {
		kind: InputEventKind::MouseDown,
		mouse_x: 84.0,
		mouse_y: 16.0,
		button: 1,
		..InputEvent::default()
	});
	frame(&mut ui, &mut value);
	assert_eq!(value, 0.5, "reset press must restore the default");
	ui.route_event(&InputEvent {
		kind: InputEventKind::MouseUp,
		mouse_x: 84.0,
		mouse_y: 16.0,
		button: 1,
		..InputEvent::default()
	});
	// Double-click enters type-in; Ctrl+A, type, Enter applies the parse.
	ui.route_event(&InputEvent {
		kind: InputEventKind::MouseDown,
		mouse_x: 40.0,
		mouse_y: 16.0,
		button: 1,
		click_count: 2,
		..InputEvent::default()
	});
	ui.route_event(&InputEvent {
		kind: InputEventKind::MouseUp,
		mouse_x: 40.0,
		mouse_y: 16.0,
		button: 1,
		..InputEvent::default()
	});
	frame(&mut ui, &mut value);
	ui.route_event(&InputEvent {
		kind: InputEventKind::KeyDown,
		key: Key::A,
		modifiers: INPUT_MOD_CTRL,
		..InputEvent::default()
	});
	ui.route_event(&InputEvent {
		kind: InputEventKind::KeyChar,
		text: "0.9".to_string(),
		..InputEvent::default()
	});
	ui.route_event(&InputEvent {
		kind: InputEventKind::KeyDown,
		key: Key::Return,
		..InputEvent::default()
	});
	frame(&mut ui, &mut value);
	assert!(
		(value - 0.9).abs() < 1e-6,
		"type-in must apply on Enter: {value}"
	);
	ui.close()?;
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn slider_field_right_click_offers_reset() -> crate::Result<()> {
	use crate::input::{InputEvent, InputEventKind};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 160, 120)?;
	let field = PixelRect::new(8, 8, 80, 24);
	let mut value = 0.25f32;
	let frame = |ui: &mut Ui, value: &mut f32| {
		ui.begin_frame(0.0);
		ui.begin_panel("p", PixelRect::new(0, 0, 160, 120));
		ui.slider_f32_field_reset("s", field, value, 0.0, 1.0, 0.5);
		ui.end_panel();
		ui.end_frame();
	};
	let press = |ui: &mut Ui, x: f32, y: f32, button: i32| {
		ui.route_event(&InputEvent {
			kind: InputEventKind::MouseDown,
			mouse_x: x,
			mouse_y: y,
			button,
			..InputEvent::default()
		});
		ui.route_event(&InputEvent {
			kind: InputEventKind::MouseUp,
			mouse_x: x,
			mouse_y: y,
			button,
			..InputEvent::default()
		});
	};
	// Right-press inside the field opens the context popup at the pointer.
	press(&mut ui, 48.0, 16.0, 3);
	frame(&mut ui, &mut value);
	assert!(
		ui.is_popup_open("__ctx_s"),
		"right press must open the reset menu"
	);
	// Popup opens at (4, 18) hugging 3 items: Reset at y 22, Copy at 47,
	// Paste at 72 (item height 21, gap 4).
	press(&mut ui, 48.0, 32.0, 1);
	frame(&mut ui, &mut value);
	assert_eq!(value, 0.5, "reset item must restore the default");
	assert!(
		!ui.is_popup_open("__ctx_s"),
		"activation must close the popup"
	);
	// Copy Value writes the formatted number to the clipboard channel.
	press(&mut ui, 48.0, 16.0, 3);
	frame(&mut ui, &mut value);
	press(&mut ui, 48.0, 57.0, 1);
	frame(&mut ui, &mut value);
	assert_eq!(
		ui.take_clipboard_write().as_deref(),
		Some("0.500000"),
		"copy item must write the value"
	);
	// Paste Value requests a clipboard read; the owner refills it after
	// the frame and the field applies the parse next frame.
	press(&mut ui, 48.0, 16.0, 3);
	frame(&mut ui, &mut value);
	press(&mut ui, 48.0, 82.0, 1);
	frame(&mut ui, &mut value);
	assert!(ui.take_clipboard_read(), "paste must request a read");
	ui.provide_clipboard("0.750000".to_string());
	frame(&mut ui, &mut value);
	assert!((value - 0.75).abs() < 1e-6, "paste must apply: {value}");
	ui.close()?;
	Ok(())
}

/// Every `UiIcon` variant maps to a rasterized Lucide codepoint in the shared
/// coverage atlas and `icons::draw` emits one glyph record per icon.
#[test]
#[ignore = "requires a Vulkan graphics device"]
fn icon_draw_uses_atlas_coverage() -> crate::Result<()> {
	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 96, 48)?;
	let kinds = [
		UiIcon::Previous,
		UiIcon::Next,
		UiIcon::Play,
		UiIcon::Pause,
		UiIcon::Menu,
		UiIcon::Minimize,
		UiIcon::Maximize,
		UiIcon::Restore,
		UiIcon::Close,
		UiIcon::Fullscreen,
		UiIcon::ExitFullscreen,
		UiIcon::Volume,
		UiIcon::Muted,
		UiIcon::Settings,
		UiIcon::Mesh,
		UiIcon::Group,
		UiIcon::Node,
		UiIcon::Camera,
		UiIcon::Light,
		UiIcon::Eye,
		UiIcon::EyeOff,
	];
	ui.begin_frame(0.0);
	{
		let state = ui.state.as_mut().expect("ui state");
		for kind in kinds {
			let ch = char::from_u32(kind.codepoint())
				.unwrap_or_else(|| panic!("{kind:?} must map to a codepoint"));
			let info = state
				.text_atlas
				.find_glyph(FontId::Icons, ch, 16.0)
				.unwrap_or_else(|| panic!("{kind:?} ({ch:?}) missing atlas coverage"));
			assert!(
				info.ink_w > 0.0 && info.ink_h > 0.0,
				"{kind:?} has empty ink"
			);
			icons::draw(
				state,
				PixelRect::new(0, 0, 32, 32),
				PixelRect::new(0, 0, 96, 48),
				kind,
				1.0,
				false,
				[
					Color::new(1.0, 1.0, 1.0, 1.0),
					Color::new(0.0, 0.0, 0.0, 0.0),
				],
			);
		}
		let glyph_cmds = state
			.cmds
			.cmds
			.iter()
			.filter(|cmd| matches!(cmd, UiCmd::Glyphs { count: 1, .. }))
			.count();
		assert_eq!(glyph_cmds, kinds.len(), "one glyph record per icon");
	}
	ui.end_frame();
	ui.close()?;
	Ok(())
}

/// Scrolled field text must crop at the field's inner rect instead of
/// dragging its clip left past the field edge.
#[test]
#[ignore = "requires a Vulkan graphics device"]
fn field_text_clips_while_scrolled() -> crate::Result<()> {
	use crate::input::{InputEvent, InputEventKind};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 160, 80)?;
	let field = PixelRect::new(8, 8, 100, 24);
	let mut value = String::new();
	let frame = |ui: &mut Ui, value: &mut String| {
		ui.begin_frame(0.0);
		ui.begin_panel("p", PixelRect::new(0, 0, 160, 80));
		ui.input_path_field("path", field, value);
		ui.end_panel();
		ui.end_frame();
	};
	// Focus the field, then type a value far wider than it so scroll_x
	// engages; the caret-tracking scroll must keep the clip on the field.
	ui.route_event(&InputEvent {
		kind: InputEventKind::MouseDown,
		mouse_x: 40.0,
		mouse_y: 16.0,
		button: 1,
		..InputEvent::default()
	});
	ui.route_event(&InputEvent {
		kind: InputEventKind::MouseUp,
		mouse_x: 40.0,
		mouse_y: 16.0,
		button: 1,
		..InputEvent::default()
	});
	frame(&mut ui, &mut value);
	ui.route_event(&InputEvent {
		kind: InputEventKind::KeyChar,
		text: "averylongenvironmenttexturepath".to_string(),
		..InputEvent::default()
	});
	frame(&mut ui, &mut value);
	let clips: Vec<PixelRect> = ui
		.state
		.as_ref()
		.expect("ui state")
		.cmds
		.cmds
		.iter()
		.filter_map(|cmd| match cmd {
			UiCmd::Glyphs { clip, .. } => Some(*clip),
			_ => None,
		})
		.collect();
	assert!(
		clips
			.iter()
			.any(|clip| clip.x >= field.x && clip.x + clip.w as i32 <= field.x + field.w as i32),
		"scrolled text must keep the field clip: {clips:?}"
	);
	ui.close()?;
	Ok(())
}

/// Popup content emits deferred so sibling widgets drawn afterwards do
/// not cover the menu.
#[test]
#[ignore = "requires a Vulkan graphics device"]
fn popup_commands_render_after_later_widgets() -> crate::Result<()> {
	use crate::input::{InputEvent, InputEventKind};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 200, 160)?;
	let header = PixelRect::new(0, 0, 200, 24);
	// Right-press on the band opens the group's menu in the same frame.
	ui.route_event(&InputEvent {
		kind: InputEventKind::MouseDown,
		mouse_x: 30.0,
		mouse_y: 10.0,
		button: 3,
		..InputEvent::default()
	});
	ui.route_event(&InputEvent {
		kind: InputEventKind::MouseUp,
		mouse_x: 30.0,
		mouse_y: 10.0,
		button: 3,
		..InputEvent::default()
	});
	ui.begin_frame(0.0);
	ui.begin_panel("p", PixelRect::new(0, 0, 200, 160));
	ui.collapsing_header_menu("grp", header, "Group", true, 0, || {});
	// A sibling row emitted after the popup call must land beneath it.
	let marker = Color::new(0.13, 0.31, 0.59, 1.0);
	ui.rect(PixelRect::new(0, 24, 200, 20), marker, 0.0)?;
	ui.end_panel();
	ui.end_frame();
	let cmds = &ui.state.as_ref().expect("ui state").cmds.cmds;
	let marker_idx = cmds
		.iter()
		.position(|cmd| matches!(cmd, UiCmd::Rect { color, .. } if *color == marker))
		.expect("marker rect");
	let popup_text_idx = cmds
		.iter()
		.rposition(|cmd| matches!(cmd, UiCmd::Glyphs { .. }))
		.expect("menu label text");
	assert!(
		marker_idx < popup_text_idx,
		"popup commands must come after later sibling widgets"
	);
	ui.close()?;
	Ok(())
}

/// Tooltips draw only after `delay_ms` of dwell on the same widget, and
/// land on top of the frame's other commands.
#[test]
#[ignore = "requires a Vulkan graphics device"]
fn tooltip_shows_after_dwell_on_top() -> crate::Result<()> {
	use crate::input::{InputEvent, InputEventKind};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 200, 100)?;
	let rect = PixelRect::new(8, 8, 60, 24);
	let frame = |ui: &mut Ui| {
		ui.begin_frame(16.0);
		ui.begin_panel("p", PixelRect::new(0, 0, 200, 100));
		ui.icon_button(
			"gear",
			rect,
			UiIcon::Settings,
			true,
			UiIconButtonStyle::Header,
		);
		ui.tooltip_on(
			"gear",
			rect,
			"Settings",
			crate::ui::UiTooltipConfig::default(),
		);
		ui.end_panel();
		ui.end_frame();
	};
	let glyph_cmds = |ui: &Ui| {
		ui.state
			.as_ref()
			.expect("ui state")
			.cmds
			.cmds
			.iter()
			.filter(|cmd| matches!(cmd, UiCmd::Glyphs { .. }))
			.count()
	};
	// Hover — 10 frames at 16ms stays under the 400ms dwell: only the
	// icon's own glyph record exists.
	ui.route_event(&InputEvent {
		kind: InputEventKind::MouseMove,
		mouse_x: 30.0,
		mouse_y: 16.0,
		..InputEvent::default()
	});
	for _ in 0..10 {
		frame(&mut ui);
	}
	assert_eq!(glyph_cmds(&ui), 1, "tooltip must wait for the dwell");
	// 20 more frames push past 400ms — the tooltip text is a second
	// glyph record drawn after every other command.
	for _ in 0..20 {
		frame(&mut ui);
	}
	assert_eq!(glyph_cmds(&ui), 2, "dwelled tooltip must emit text");
	let cmds = &ui.state.as_ref().expect("ui state").cmds.cmds;
	assert!(
		matches!(cmds.last(), Some(UiCmd::Glyphs { .. }))
			&& matches!(cmds.get(cmds.len() - 3), Some(UiCmd::Rect { .. })),
		"tooltip must draw on top of the frame"
	);
	ui.close()?;
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn menu_bar_menus_open_and_hug_items() -> crate::Result<()> {
	use crate::input::{InputEvent, InputEventKind};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 320, 240)?;
	let emit_bar = |ui: &mut Ui<'_>| {
		ui.begin_frame(0.0);
		ui.begin_panel("p", PixelRect::new(0, 0, 320, 240));
		ui.begin_menu_bar("bar", PixelRect::new(0, 0, 320, 24));
		if ui.menu("File") {
			ui.menu_item("Open File", false, true);
			ui.menu_item("Quit", false, true);
			ui.end_menu();
		}
		if ui.menu("View") {
			ui.menu_item("Grid", false, true);
			ui.end_menu();
		}
		ui.end_menu_bar();
		ui.end_panel();
		ui.end_frame();
	};
	// Frame 1: hover binds the "File" cell's id at the pointer.
	ui.route_event(&InputEvent {
		kind: InputEventKind::MouseMove,
		mouse_x: 12.0,
		mouse_y: 12.0,
		..InputEvent::default()
	});
	emit_bar(&mut ui);
	// Press+release over the same cell — activates on the next frame.
	for kind in [InputEventKind::MouseDown, InputEventKind::MouseUp] {
		ui.route_event(&InputEvent {
			kind,
			mouse_x: 12.0,
			mouse_y: 12.0,
			button: 1,
			..InputEvent::default()
		});
	}
	emit_bar(&mut ui);
	let state = ui.state.as_ref().expect("ui state");
	assert_ne!(state.popup_open, 0, "File menu must open on click");
	let measured = *state
		.popup_measured
		.values()
		.next()
		.expect("end_menu records a measured height");
	assert!(
		(30..100).contains(&measured),
		"two-item menu must hug content, got {measured}"
	);
	// The deferred popup background must carry the patched height.
	let patched = state
		.cmds
		.cmds
		.iter()
		.any(|cmd| matches!(cmd, UiCmd::Rect { rect, .. } if rect.h == measured as u32));
	assert!(patched, "popup background must adopt the measured height");
	ui.close()?;
	Ok(())
}
// quick probe appended to ui_unit tests

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn nav_dir_bubbles_and_activates_pane_widgets() -> crate::Result<()> {
	use crate::input::{InputEvent, InputEventKind, Key};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 96, 120)?;
	let mut open = true;
	let mut flag = false;
	let mut button_hit = 0;
	let draw = |ui: &mut Ui<'_>, open: &mut bool, flag: &mut bool, button_hit: &mut i32| {
		ui.begin_frame(0.0);
		ui.begin_panel("p", PixelRect::new(0, 0, 96, 120));
		*open = ui.collapsing_header("hdr", PixelRect::new(0, 0, 96, 24), "Section", *open);
		ui.checkbox_field("chk", PixelRect::new(8, 32, 80, 24), flag);
		if ui.button("Go") {
			*button_hit += 1;
		}
		ui.end_panel();
		ui.end_frame();
	};
	let key = |k| InputEvent {
		kind: InputEventKind::KeyDown,
		key: k,
		..InputEvent::default()
	};

	// Frame 1 — emit the widgets so `focusables` exists.
	draw(&mut ui, &mut open, &mut flag, &mut button_hit);
	assert_eq!(ui.state.as_ref().expect("ui state").focusables.len(), 3);

	// Tab grabs the header; Down bubbles past it to the checkbox because a
	// header only uses Left/Right.
	ui.route_event(&key(Key::Tab));
	draw(&mut ui, &mut open, &mut flag, &mut button_hit);
	ui.route_event(&key(Key::Down));
	draw(&mut ui, &mut open, &mut flag, &mut button_hit);
	// Space activates the focused checkbox.
	ui.route_event(&key(Key::Space));
	draw(&mut ui, &mut open, &mut flag, &mut button_hit);
	assert!(flag, "checkbox must activate from focused Space");

	// Down bubbles to the button; Enter activates it.
	ui.route_event(&key(Key::Down));
	draw(&mut ui, &mut open, &mut flag, &mut button_hit);
	ui.route_event(&key(Key::Return));
	draw(&mut ui, &mut open, &mut flag, &mut button_hit);
	assert_eq!(button_hit, 1, "button must activate from focused Enter");

	// Wrap back to the header; Left closes and Right reopens.
	ui.route_event(&key(Key::Down));
	draw(&mut ui, &mut open, &mut flag, &mut button_hit);
	ui.route_event(&key(Key::Left));
	draw(&mut ui, &mut open, &mut flag, &mut button_hit);
	assert!(!open, "Left on a focused header must close the section");
	ui.route_event(&key(Key::Right));
	draw(&mut ui, &mut open, &mut flag, &mut button_hit);
	assert!(open, "Right on a focused header must reopen the section");

	ui.close()?;
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn pane_affixes_and_section_card() -> crate::Result<()> {
	use crate::input::{InputEvent, InputEventKind};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 220, 120)?;
	let ev = |kind, x, y| InputEvent {
		kind,
		mouse_x: x,
		mouse_y: y,
		button: 1,
		..InputEvent::default()
	};

	let mut value = 0.5f32;
	// Field rect: value column of the property row is (80,10,126,22); four
	// 18px affix buttons carve an 80px strip: - + … R at x = 128/148/168/188.
	let draw = |ui: &mut Ui<'_>, value: &mut f32| -> (UiAffixAction, u32) {
		ui.begin_frame(0.0);
		ui.begin_panel("p", PixelRect::new(0, 0, 220, 120));
		ui.section_card(PixelRect::new(4, 4, 212, 66));
		let region = ui.property_row(
			"r",
			PixelRect::new(10, 10, 200, 22),
			"Metalness",
			"",
			UiPropertyRowConfig {
				label_fraction: 1.0 / 3.0,
				label_right: true,
				separator: true,
				..Default::default()
			},
		);
		let mut field = region.value;
		let action = ui.affixes(
			"r",
			&mut field,
			&[
				UiAffixButton::Minus,
				UiAffixButton::Plus,
				UiAffixButton::Browse,
				UiAffixButton::Reset,
			],
		);
		ui.slider_f32_field_reset("r", field, value, 0.0, 1.0, 0.5);
		let field_w = field.w;
		ui.end_panel();
		ui.end_frame();
		(action, field_w)
	};

	// Frame 1 — emit; the card, separator, and shrunken field must show.
	ui.route_event(&ev(InputEventKind::MouseMove, 177.0, 21.0));
	let (action, field_w) = draw(&mut ui, &mut value);
	assert!(action == UiAffixAction::default(), "no affix on emit frame");
	assert!(
		field_w < 126,
		"affix strip must shrink the field, got {field_w}"
	);
	let state = ui.state.as_ref().expect("ui state");
	assert!(
		state
			.cmds
			.cmds
			.iter()
			.any(|cmd| matches!(cmd, UiCmd::Rect { rect, corner_radius, .. } if rect.h == 1 && *corner_radius == 0.0)),
		"property row must draw its separator hairline"
	);
	assert!(
		state
			.cmds
			.cmds
			.iter()
			.any(|cmd| matches!(cmd, UiCmd::RectOutline { corner_radius, .. } if *corner_radius > 0.0)),
		"section card / header must draw a rounded outline"
	);

	// Click the `[…]` browse button (center ≈ 177,21).
	ui.route_event(&ev(InputEventKind::MouseDown, 177.0, 21.0));
	ui.route_event(&ev(InputEventKind::MouseUp, 177.0, 21.0));
	let (action, _) = draw(&mut ui, &mut value);
	assert!(action.browse, "browse affix must activate");
	assert!(
		matches!(
			ui.take_file_dialog_request(),
			Some(crate::ui::FileDialogKind::Environment)
		),
		"browse must raise the deferred environment file-dialog request"
	);
	ui.set_file_dialog_result("/tmp/env.exr".into());
	assert_eq!(
		ui.take_file_dialog_result().as_deref(),
		Some("/tmp/env.exr"),
		"file-dialog result must round-trip to the widget"
	);

	// Click the `[R]` reset button (rightmost, center ≈ 197,21).
	ui.route_event(&ev(InputEventKind::MouseMove, 197.0, 21.0));
	ui.route_event(&ev(InputEventKind::MouseDown, 197.0, 21.0));
	ui.route_event(&ev(InputEventKind::MouseUp, 197.0, 21.0));
	let (action, _) = draw(&mut ui, &mut value);
	assert!(action.reset && !action.plus, "reset affix must activate");

	ui.close()?;
	Ok(())
}

#[cfg(feature = "viewer")]
#[test]
#[ignore = "requires a Vulkan graphics device"]
fn imgui_indexed_draws_resolve_clip_offsets_and_both_alpha_conventions() -> crate::Result<()> {
	use crate::imgui::{Context, Display, DrawList, Rect, TextureId};
	use crate::render::texture_from_rgba8_on;

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 48, 36)?;
	let premultiplied = texture_from_rgba8_on(&runtime, &[128, 0, 0, 128], 1, 1)?;
	let straight = texture_from_rgba8_on(&runtime, &[0, 255, 0, 128], 1, 1)?;
	let white = TextureId(1);
	let red = TextureId(2);
	let display = Display {
		origin: [10.0, 20.0],
		size: [32.0, 24.0],
		framebuffer_scale: [1.5; 2],
	};
	let bounds = |min, max| Rect { min, max };
	let clip = bounds([8.0, 22.0], [30.0, 36.0]);
	let mut context = Context::new("Viewport");
	let mut frame = context.frame(display, clip);
	frame.image(bounds([10.0, 20.0], [42.0, 44.0]), red);
	frame.image(bounds([18.0, 26.0], [42.0, 44.0]), white);
	let source = frame.draw_data().1;
	// Exercise both offsets independently of the size threshold. Rebase the
	// second quad's local indices to zero as in the donor's 16-bit rollover.
	let mut draw = DrawList::default();
	draw.vertices.clone_from(&source.vertices);
	draw.indices.clone_from(&source.indices);
	draw.commands.clone_from(&source.commands);
	for index in &mut draw.indices[6..] {
		*index -= 4;
	}
	draw.commands[1].vertex_offset = 4;
	ui.begin_frame(0.0);
	ui.rect(
		PixelRect::new(0, 0, 48, 36),
		Color::new_from_u32(0x0000FFFF),
		0.0,
	)?;
	assert!(ui.imgui_draw((display, &draw), |_| None).is_err());
	ui.imgui_draw((display, &draw), |id| {
		if id == red {
			Some((&premultiplied, true))
		} else {
			Some((&straight, false))
		}
	})?;
	drop(premultiplied);
	drop(straight);
	ui.end_frame();
	let image = ui.render_rgba8()?;
	let read = |x: usize, y: usize| &image[4 * (y * 48 + x)..][..4];
	assert_eq!(read(1, 1), [0, 0, 255, 255]);
	assert_eq!(read(2, 4), [128, 0, 127, 255]);
	assert_eq!(read(13, 10), [64, 128, 63, 255]);
	assert_eq!(read(29, 23), [64, 128, 63, 255]);
	assert_eq!(read(30, 23), [0, 0, 255, 255]);
	assert_eq!(read(29, 24), [0, 0, 255, 255]);
	ui.resize(9, 7)?;
	ui.begin_frame(0.0);
	ui.end_frame();
	assert_eq!(ui.render_rgba8()?.len(), 9 * 7 * 4);
	ui.close()
}

#[cfg(feature = "viewer")]
#[test]
#[ignore = "requires a Vulkan graphics device"]
fn imgui_font_strike_replacement_keeps_recorded_glyphs_and_rejects_stale_ids() -> crate::Result<()>
{
	use crate::imgui::{Context, Display, Rect, TextureId};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 100, 40)?;
	let mut cache = None;
	let display = Display {
		origin: [0.0; 2],
		size: [100.0, 40.0],
		framebuffer_scale: [1.0; 2],
	};
	let clip = Rect {
		min: [0.0; 2],
		max: display.size,
	};
	let mut context = Context::new("Font replacement");
	let mut stale = Context::new("Old atlas");

	ui.begin_frame(0.0);
	ui.rect(
		PixelRect::new(0, 0, 100, 40),
		Color::new_from_u32(0x000000FF),
		0.0,
	)?;
	let old = ui.imgui_font(&mut cache, 12.0)?;
	let old_id = old.font.white.texture;
	let old_lease = old.texture.lease_weak();
	assert_eq!(ui.imgui_font(&mut cache, 12.25)?.font.white.texture, old_id);
	let old = cache.as_ref().unwrap();
	let mut frame = stale.frame(display, clip);
	frame.label(
		"Aé###mode",
		&old.font,
		12.0,
		Rect {
			min: [5.0, 4.0],
			max: [24.0, 31.0],
		},
		[0.0, 0.0],
		u32::MAX,
	);
	ui.imgui_draw(frame.draw_data(), |id| {
		(id == old_id).then_some((&old.texture, false))
	})?;

	let replacement = ui.imgui_font(&mut cache, 18.0)?;
	let new_id = replacement.font.white.texture;
	assert_ne!(new_id, old_id);
	// Two independent font caches used in the same frame must never collide on TextureId.
	let mut second_cache = None;
	let second = ui.imgui_font(&mut second_cache, 13.0)?;
	assert_ne!(
		second.font.white.texture, new_id,
		"independent BakedFont caches must receive distinct TextureIds"
	);
	assert_ne!(second.font.white.texture, old_id);
	let replacement = cache.as_ref().unwrap();
	assert!(
		old_lease.upgrade().is_some(),
		"the recorded list must own its atlas"
	);
	let resolve = |id: TextureId| (id == new_id).then_some((&replacement.texture, false));
	assert!(ui.imgui_draw(frame.draw_data(), resolve).is_err());
	let mut frame = context.frame(display, clip);
	frame.label(
		"Aé###mode",
		&replacement.font,
		18.0,
		Rect {
			min: [55.0, 4.0],
			max: [67.0, 31.0],
		},
		[0.0, 0.0],
		u32::MAX,
	);
	ui.imgui_draw(frame.draw_data(), resolve)?;
	drop(cache);

	ui.end_frame();
	let image = ui.render_rgba8()?;
	let bright = |min: usize, max: usize| {
		image
			.as_chunks::<4>()
			.0
			.iter()
			.enumerate()
			.filter(|(pixel, color)| (min..max).contains(&(pixel % 100)) && color[0] > 80)
			.count()
	};
	assert!(bright(5, 24) > 10, "old atlas glyph coverage was lost");
	assert!(bright(55, 67) > 10, "new atlas glyph coverage was lost");
	assert_eq!(
		bright(24, 55) + bright(67, 100),
		0,
		"glyphs escaped their clip"
	);
	ui.begin_frame(0.0);
	assert!(
		old_lease.upgrade().is_none(),
		"retired atlas lease was held after resetting the list"
	);
	ui.end_frame();
	ui.close()
}

/// The dock leaf's panel scope clipped every command to its padded inner
/// rect, leaving an ~8px `style.background` band around pane content —
/// visible as a brighter bevel under the viewport's transparent-clear
/// frame. Zero padding makes leaf content cover edge to edge.
#[test]
#[ignore = "requires a Vulkan graphics device"]
fn leaf_panel_zero_padding_covers_edge_to_edge() -> crate::Result<()> {
	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 64, 48)?;
	let rect = PixelRect::new(0, 0, 64, 48);
	let red = crate::Color::new(1.0, 0.0, 0.0, 1.0);
	let at = |image: &[u8], x: usize, y: usize| image[(y * 64 + x) * 4];

	// Default leaf padding: the outer band keeps the panel background.
	ui.begin_frame(16.0);
	ui.begin_panel("pane", rect);
	ui.rect(rect, red, 0.0)?;
	ui.end_panel();
	ui.end_frame();
	let image = ui.render_rgba8()?;
	assert!(at(&image, 32, 24) > 200, "interior must be covered");
	assert!(
		at(&image, 2, 24) < 80,
		"default padding leaves an outer band"
	);

	// Zero padding (the dock leaf path): content reaches the edge.
	ui.begin_frame(16.0);
	ui.begin_panel_with_layout(
		"pane",
		rect,
		UiLayout {
			padding: UiEdge::all(0.0),
			..Default::default()
		},
	);
	ui.rect(rect, red, 0.0)?;
	ui.end_panel();
	ui.end_frame();
	let image = ui.render_rgba8()?;
	for (x, y) in [
		(0, 0),
		(63, 0),
		(0, 47),
		(63, 47),
		(32, 0),
		(0, 24),
		(63, 24),
		(32, 47),
	] {
		assert!(at(&image, x, y) > 200, "edge pixel not covered at {x},{y}");
	}
	ui.close()
}
