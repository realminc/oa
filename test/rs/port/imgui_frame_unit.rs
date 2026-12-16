use super::frame::{Key, ScrollbarStyle, button_flags, item_flags, visible_label};
use super::*;

const DISPLAY: Display = Display {
	origin: [0.0; 2],
	size: [320.0, 240.0],
	framebuffer_scale: [1.0; 2],
};
const CLIP: Rect = Rect {
	min: [0.0; 2],
	max: DISPLAY.size,
};
const BUTTON: Rect = Rect {
	min: [32.0, 42.0],
	max: [88.0, 62.0],
};
const WHITE: Texel = Texel {
	texture: TextureId(1),
	uv: [0.5; 2],
};
const IMAGE: TextureId = TextureId(2);
const COLORS: [u32; 3] = [0xff604020, 0xff674828, 0xff806040];

#[test]
fn label_ids_match_pinned_oracle() {
	let mut context = Context::new("Viewport");
	let mut frame = context.frame(DISPLAY, CLIP);
	assert_eq!(frame.id("é"), 0x2fa2e4cb);
	frame.with_id("Display", |frame| {
		assert_eq!(frame.id("Mode###mode"), 0xd0618584);
		assert_eq!(frame.id("Different###mode"), frame.id("mode"));
		assert_eq!(frame.id("Mode##other"), 0xdd8a20f1);
	});
	assert_ne!(frame.id("mode"), 0xd0618584);
	assert_eq!(visible_label("Mode###mode"), "Mode");
	assert_eq!(visible_label("Mode##other"), "Mode");
	assert_eq!(visible_label("Éclairage"), "Éclairage");
}

#[test]
fn button_pressed_on_release_inside_and_keeps_its_id() {
	let mut context = Context::new("Viewport");
	let check = |context: &mut Context, label, expected| {
		let mut frame = context.frame(DISPLAY, CLIP);
		let pressed = frame.button(label, BUTTON, WHITE, COLORS);
		let color = frame.draw_data().1.vertices[0].color;
		assert_eq!((pressed, color), expected);
	};
	context.pointer_position([40.0, 49.0]);
	context.left_button(true);
	context.left_button(false);
	check(&mut context, "Mode###mode", (false, COLORS[2]));
	check(&mut context, "Renamed###mode", (true, COLORS[1]));
	context.left_button(true);
	check(&mut context, "Mode###mode", (false, COLORS[2]));
	context.pointer_position([99.0, 49.0]);
	context.left_button(false);
	check(&mut context, "Mode###mode", (false, COLORS[0]));

	context.pointer_position([40.0, 49.0]);
	context.left_button(true);
	check(&mut context, "Mode###mode", (false, COLORS[2]));
	context.cancel_pointer();
	context.left_button(false);
	check(&mut context, "Mode###mode", (false, COLORS[0]));

	context.pointer_position([40.0, 49.0]);
	context.left_button(true);
	check(&mut context, "Mode###mode", (false, COLORS[2]));
	drop(context.frame(DISPLAY, CLIP));
	context.left_button(false);
	check(&mut context, "Mode###mode", (false, COLORS[1]));
}

#[test]
fn indices_uvs_command_order_and_16_bit_rollover_match_donor() {
	let mut context = Context::new("Viewport");
	let mut frame = context.frame(DISPLAY, CLIP);
	frame.button("Mode###mode", BUTTON, WHITE, COLORS);
	frame.image(BUTTON, IMAGE);
	frame.image(BUTTON, IMAGE);
	let draw = frame.draw_data().1;
	assert_eq!(
		draw.indices,
		[0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 8, 9, 10, 8, 10, 11]
	);
	assert_eq!(draw.commands.len(), 2);
	assert_eq!(
		(draw.commands[1].first_index, draw.commands[1].count),
		(6, 12)
	);
	assert_eq!(draw.commands[1].clip, CLIP);
	assert_eq!(draw.vertices[0].uv, [0.5; 2]);
	assert_eq!(draw.vertices[5].position, [BUTTON.max[0], BUTTON.min[1]]);
	assert_eq!(draw.vertices[5].uv, [1.0, 0.0]);

	for _ in 3..16_384 {
		frame.image(BUTTON, IMAGE);
	}
	let draw = frame.draw_data().1;
	assert_eq!(draw.commands.len(), 3);
	let last = draw.commands[2];
	assert_eq!(last.vertex_offset, 65_532);
	assert_eq!(last.first_index, 98_298);
	assert_eq!(last.count, 6);
	assert_eq!(&draw.indices[98_298..], [0, 1, 2, 0, 2, 3]);
}

#[test]
fn label_measures_utf8_and_clips_quads_against_the_donor_trace() {
	let metric = |advance, bounds, uv| Glyph {
		advance,
		bounds,
		uv,
	};
	let area = |min, max| Rect { min, max };
	let font = Font {
		baked_size: 12.0,
		white: WHITE,
		glyphs: [
			(
				'A',
				metric(
					8.0,
					area([0.0, 2.0], [8.0, 10.0]),
					area([0.0, 0.125], [0.25, 0.375]),
				),
			),
			(
				'é',
				metric(
					6.0,
					area([0.0, 1.0], [6.0, 9.0]),
					area([0.25, 0.125], [0.625, 0.375]),
				),
			),
			(
				'?',
				metric(
					4.0,
					area([0.0, 1.0], [4.0, 9.0]),
					area([0.625, 0.125], [0.875, 0.375]),
				),
			),
		]
		.into_iter()
		.collect(),
	};
	assert_eq!(font.measure_wrapped("Aé\r\n☃", 12.0, 0.0), [14.0, 24.0]);
	assert_eq!(font.measure_wrapped("Aé\n", 12.0, 0.0), [14.0, 12.0]);

	let mut context = Context::new("Viewport");
	let mut frame = context.frame(DISPLAY, CLIP);
	frame.button("###mode", BUTTON, WHITE, COLORS);
	frame.label(
		"Aé###mode",
		&font,
		12.0,
		area([34.0, 44.0], [47.0, 60.0]),
		[0.0, 0.5],
		u32::MAX,
	);
	let draw = frame.draw_data().1;
	// White and font coverage use the same atlas binding and window clip.
	assert_eq!(draw.commands.len(), 1);
	assert_eq!(draw.commands[0].count, 18);
	assert_eq!(draw.vertices.len(), 12);
	assert_eq!(draw.vertices[4].position, [34.0, 48.0]);
	assert_eq!(draw.vertices[9].position, [47.0, 47.0]);
	assert_eq!(draw.vertices[9].uv, [0.5625, 0.125]);
	assert_eq!(draw.vertices[10].uv, [0.5625, 0.375]);

	drop(frame);
	let mut frame = context.frame(DISPLAY, area([40.0, 49.0], [60.0, 65.0]));
	frame.label(
		"Aé",
		&font,
		12.0,
		area([34.0, 44.0], [47.0, 60.0]),
		[0.0, 0.5],
		u32::MAX,
	);
	let draw = frame.draw_data().1;
	assert_eq!(draw.vertices[0].position, [40.0, 49.0]);
	assert_eq!(draw.vertices[0].uv, [0.1875, 0.15625]);
	assert_eq!(draw.vertices[4].position, [42.0, 49.0]);
	assert_eq!(draw.vertices[4].uv, [0.25, 0.1875]);
}

#[test]
fn wrapped_text_measures_draws_and_advances_layout() {
	let metric = |advance, bounds, uv| Glyph {
		advance,
		bounds,
		uv,
	};
	let area = |min, max| Rect { min, max };
	let font = Font {
		baked_size: 12.0,
		white: WHITE,
		glyphs: [
			(
				'A',
				metric(
					8.0,
					area([0.0, 2.0], [8.0, 10.0]),
					area([0.0, 0.125], [0.25, 0.375]),
				),
			),
			(
				' ',
				metric(
					4.0,
					area([0.0; 2], [0.0; 2]),
					area([0.25, 0.125], [0.375, 0.375]),
				),
			),
			(
				'B',
				metric(
					6.0,
					area([0.0, 2.0], [6.0, 10.0]),
					area([0.375, 0.125], [0.625, 0.375]),
				),
			),
			(
				'C',
				metric(
					7.0,
					area([0.0, 2.0], [7.0, 10.0]),
					area([0.625, 0.125], [0.875, 0.375]),
				),
			),
			(
				'.',
				metric(
					3.0,
					area([0.0, 7.0], [3.0, 10.0]),
					area([0.875, 0.125], [1.0, 0.375]),
				),
			),
		]
		.into_iter()
		.collect(),
	};
	assert_eq!(font.measure_wrapped("AA BB CC", 12.0, 20.0), [16.0, 36.0]);
	assert_eq!(font.measure_wrapped("AA   BB", 12.0, 16.0), [16.0, 24.0]);
	assert_eq!(font.measure_wrapped("AA.BB", 12.0, 20.0), [19.0, 24.0]);
	assert_eq!(font.measure_wrapped("AAAA", 12.0, 10.0), [8.0, 48.0]);

	let mut context = Context::new("Viewport");
	let mut frame = context.frame(DISPLAY, CLIP);
	frame.set_layout([10.0, 20.0], [8.0, 4.0]);
	frame.text_wrapped("AA BB CC", &font, 12.0, 20.0, u32::MAX);
	assert_eq!(frame.cursor(), [10.0, 60.0]);

	let draw = frame.draw_data().1;
	assert_eq!(draw.commands.len(), 1);
	assert_eq!(draw.vertices.len(), 24);
	assert_eq!(draw.vertices[0].position, [10.0, 22.0]);
	assert_eq!(draw.vertices[8].position, [10.0, 34.0]);
	assert_eq!(draw.vertices[16].position, [10.0, 46.0]);
}

#[test]
fn item_size_same_line_and_indent_match_donor_cursor_trace() {
	let mut context = Context::new("Viewport");
	let mut frame = context.frame(DISPLAY, CLIP);
	frame.set_layout([10.0, 20.0], [8.0, 4.0]);
	assert_eq!(frame.cursor(), [10.0, 20.0]);

	assert_eq!(
		frame.item_rect([50.0, 20.0]),
		Rect {
			min: [10.0, 20.0],
			max: [60.0, 40.0],
		}
	);
	assert_eq!(frame.cursor(), [10.0, 44.0]);
	frame.same_line(0.0, -1.0);
	assert_eq!(frame.cursor(), [68.0, 20.0]);
	assert_eq!(
		frame.item_rect([20.0, 10.0]),
		Rect {
			min: [68.0, 20.0],
			max: [88.0, 30.0],
		}
	);
	assert_eq!(frame.cursor(), [10.0, 44.0]);

	frame.same_line(30.0, 2.0);
	assert_eq!(frame.cursor(), [42.0, 20.0]);
	assert_eq!(
		frame.item_rect([10.0, 10.0]),
		Rect {
			min: [42.0, 20.0],
			max: [52.0, 30.0],
		}
	);
	assert_eq!(frame.cursor(), [10.0, 44.0]);

	frame.indent(12.0);
	assert_eq!(frame.cursor(), [22.0, 44.0]);
	assert_eq!(
		frame.item_rect([8.0, 6.0]),
		Rect {
			min: [22.0, 44.0],
			max: [30.0, 50.0],
		}
	);
	assert_eq!(frame.cursor(), [22.0, 54.0]);
	frame.unindent(12.0);
	assert_eq!(frame.cursor(), [10.0, 54.0]);
	assert_eq!(frame.content_max(), [88.0, 50.0]);
}

#[test]
fn sized_button_advances_layout_and_child_scopes_clip_and_ids() {
	let mut context = Context::new("Viewport");
	let child = Rect {
		min: [50.0, -10.0],
		max: [120.0, 50.0],
	};
	let outside = {
		let frame = context.frame(DISPLAY, CLIP);
		let id = frame.id("Mode");
		drop(frame);
		id
	};

	let mut frame = context.frame(DISPLAY, CLIP);
	frame.set_layout([4.0, 6.0], [8.0, 4.0]);
	assert!(!frame.button_sized("Mode", [20.0, 10.0], WHITE, COLORS));
	assert_eq!(frame.cursor(), [4.0, 20.0]);
	frame.set_cursor(child.min);
	frame.with_child("Region", [70.0, 60.0], |frame| {
		assert_eq!(
			frame.clip(),
			Rect {
				min: [50.0, 0.0],
				max: [120.0, 50.0],
			}
		);
		assert_ne!(frame.id("Mode"), outside);
		assert_eq!(
			frame.item_rect([4.0, 4.0]),
			Rect {
				min: [50.0, -10.0],
				max: [54.0, -6.0],
			}
		);
		assert_eq!(frame.cursor(), [50.0, -2.0]);
		frame.button("Mode", BUTTON, WHITE, COLORS);
	});
	assert_eq!(frame.clip(), CLIP);
	frame.button("Mode", BUTTON, WHITE, COLORS);

	let draw = frame.draw_data().1;
	assert_eq!(draw.commands.len(), 3);
	assert_eq!(draw.commands[0].clip, CLIP);
	assert_eq!(
		draw.commands[1].clip,
		Rect {
			min: [50.0, 0.0],
			max: [120.0, 50.0],
		}
	);
	assert_eq!(draw.commands[2].clip, CLIP);
	assert_eq!(frame.cursor(), [4.0, 54.0]);
}

#[test]
fn layout_state_matches_donor_trace() {
	let clip = Rect {
		min: [0.0; 2],
		max: [200.0, 100.0],
	};
	let mut context = Context::new("Viewport");
	let mut frame = context.frame(DISPLAY, clip);
	assert_eq!(frame.calc_item_width(), 130.0);

	frame.set_cursor_pos([10.0, 20.0]);
	assert_eq!(frame.cursor_pos(), [10.0, 20.0]);
	frame.set_cursor_pos_x(14.0);
	frame.set_cursor_pos_y(24.0);
	assert_eq!(frame.cursor_pos(), [14.0, 24.0]);

	frame.set_cursor_pos([0.0, 0.0]);
	frame.new_line();
	assert_eq!(frame.cursor_pos_y(), 16.0);
	frame.set_cursor_pos([0.0, 0.0]);
	frame.align_text_to_frame_padding();
	frame.new_line();
	assert_eq!(frame.cursor_pos_y(), 22.0);
	frame.spacing();
	assert_eq!(frame.cursor_pos_y(), 26.0);
	assert_eq!(
		frame.dummy([5.0, 7.0]),
		Rect {
			min: [0.0, 26.0],
			max: [5.0, 33.0],
		}
	);
	assert_eq!(frame.cursor_pos_y(), 37.0);
	assert_eq!(frame.content_region_avail(), [200.0, 63.0]);

	frame.push_item_width(50.0);
	assert_eq!(frame.calc_item_width(), 50.0);
	frame.set_next_item_width(80.0);
	assert_eq!(frame.calc_item_width(), 80.0);
	frame.dummy([0.0, 0.0]);
	assert_eq!(frame.calc_item_width(), 50.0);
	frame.set_next_item_width(-20.0);
	assert_eq!(frame.calc_item_width(), 180.0);
	frame.dummy([0.0, 0.0]);

	frame.push_multi_items_widths(3, 100.0);
	assert_eq!(frame.calc_item_width(), 30.0);
	frame.pop_item_width();
	assert_eq!(frame.calc_item_width(), 31.0);
	frame.pop_item_width();
	assert_eq!(frame.calc_item_width(), 31.0);
	frame.pop_item_width();
	assert_eq!(frame.calc_item_width(), 50.0);
	frame.pop_item_width();
	assert_eq!(frame.calc_item_width(), 130.0);

	let sized = frame.calc_item_size([0.0, -10.0], [50.0, 60.0]);
	assert_eq!(sized[0], 50.0);
	assert_eq!(sized[1], frame.content_region_avail()[1] - 10.0);

	frame.set_cursor_pos([0.0, 60.0]);
	let avail = frame.content_region_avail();
	frame.with_child("Fill", [0.0, 0.0], |frame| {
		assert_eq!(frame.cursor(), [0.0, 60.0]);
		assert_eq!(
			frame.clip(),
			Rect {
				min: [0.0, 60.0],
				max: [200.0, 100.0],
			}
		);
		assert_eq!(frame.calc_item_width(), 130.0);
	});
	frame.set_cursor_pos([0.0, 60.0]);
	frame.with_child("Inset", [-10.0, -20.0], |frame| {
		assert_eq!(
			frame.clip(),
			Rect {
				min: [0.0, 60.0],
				max: [avail[0] - 10.0, 60.0 + avail[1] - 20.0],
			}
		);
		assert_eq!(frame.calc_item_width(), 123.0);
	});

	frame.set_cursor_pos([0.0, 90.0]);
	frame.set_horizontal_layout(true);
	frame.item_size([10.0, 5.0]);
	assert_eq!(frame.cursor(), [18.0, 90.0]);
	frame.item_size([20.0, 3.0]);
	assert_eq!(frame.cursor(), [46.0, 90.0]);
	frame.new_line();
	assert_eq!(frame.cursor(), [0.0, 99.0]);
	frame.set_horizontal_layout(false);
}

#[test]
fn mouse_wheel_offsets_child_after_scroll_max_is_published() {
	let mut context = Context::new("Viewport");
	let clip = Rect {
		min: [0.0; 2],
		max: [50.0, 40.0],
	};
	context.pointer_position([25.0, 20.0]);
	let frame = |context: &mut Context, expected: f32| {
		let mut frame = context.frame(DISPLAY, clip);
		frame.with_child("Region", [50.0, 40.0], |frame| {
			assert_eq!(
				frame.item_rect([20.0, 100.0]),
				Rect {
					min: [0.0, expected],
					max: [20.0, expected + 100.0],
				}
			);
		});
	};

	frame(&mut context, 0.0);
	assert!(!context.mouse_wheel([0.0, -1.0]));
	frame(&mut context, 0.0);
	assert!(context.mouse_wheel([0.0, -1.0]));
	frame(&mut context, -26.0);
	assert!(context.mouse_wheel([0.0, -1.0]));
	frame(&mut context, -52.0);
	assert!(context.mouse_wheel([0.0, 2.0]));
	frame(&mut context, 0.0);
}

#[test]
fn mouse_wheel_bubbles_from_a_static_child_to_its_scrolling_parent() {
	let mut context = Context::new("Viewport");
	let clip = Rect {
		min: [0.0; 2],
		max: [50.0, 40.0],
	};
	context.pointer_position([25.0, 20.0]);
	let frame = |context: &mut Context, expected: f32| {
		let mut frame = context.frame(DISPLAY, clip);
		frame.with_child("Static", [50.0, 40.0], |frame| {
			frame.item_rect([20.0, 40.0]);
		});
		assert_eq!(frame.item_rect([0.0, 56.0]).min[1], expected + 44.0);
	};

	frame(&mut context, 0.0);
	frame(&mut context, 0.0);
	assert!(context.mouse_wheel([0.0, -1.0]));
	frame(&mut context, -26.0);
}

#[test]
fn dual_axis_wheel_selects_the_region_matching_the_stronger_axis() {
	let mut context = Context::new("Viewport");
	let clip = Rect {
		min: [0.0; 2],
		max: [50.0, 40.0],
	};
	context.pointer_position([25.0, 20.0]);
	let frame = |context: &mut Context, expected: f32| {
		let mut frame = context.frame(DISPLAY, clip);
		frame.with_child("Vertical", [100.0, 40.0], |frame| {
			assert_eq!(frame.item_rect([20.0, 100.0]).min, [expected, 0.0]);
		});
	};

	frame(&mut context, 0.0);
	frame(&mut context, 0.0);
	assert!(context.mouse_wheel([-2.0, -1.0]));
	frame(&mut context, 0.0);
	frame(&mut context, -48.0);
}

const SCROLLBAR: ScrollbarStyle = ScrollbarStyle {
	white: WHITE,
	bg: 0xff202020,
	grab: 0xff505050,
	grab_hovered: 0xff606060,
	grab_active: 0xff707070,
	size: 10.0,
	padding: 2.0,
	grab_min: 12.0,
	scroll_by_page: false,
	gap: 0.0,
	show_arrows: false,
	vertical_top_inset: 0.0,
};

#[test]
fn child_horizontal_scrollbar_stays_inside_and_accounts_for_vertical_gutter() {
	let mut context = Context::new("Viewport");
	context.set_scrollbar_style(Some(SCROLLBAR));
	let clip = Rect::new([0.0, 0.0], [160.0, 100.0]);
	let submit = |frame: &mut Frame<'_>| {
		frame.set_cursor([20.0, 15.0]);
		frame.with_child("Outliner", [100.0, 50.0], |frame| {
			let avail = frame.content_region_avail();
			let item = frame.item_rect([150.0, 48.0]);
			(avail, item.min)
		})
	};
	submit(&mut context.frame(DISPLAY, clip));
	let mut frame = context.frame(DISPLAY, clip);
	assert_eq!(submit(&mut frame), ([90.0, 40.0], [20.0, 15.0]));
	let vertices = &frame.draw_data().1.vertices;
	assert_eq!(vertices[0].position, [110.0, 15.0]);
	assert_eq!(vertices[2].position, [120.0, 55.0]);
	assert_eq!(vertices[8].position, [20.0, 55.0]);
	assert_eq!(vertices[10].position, [110.0, 65.0]);
	drop(frame);

	context.pointer_position([109.0, 60.0]);
	context.left_button(true);
	assert_eq!(
		submit(&mut context.frame(DISPLAY, clip)),
		([90.0, 40.0], [-40.0, 15.0])
	);
}

#[test]
fn scrollbar_grab_track_and_page_seek_match_pinned_oracle() {
	let mut context = Context::new("Viewport");
	context.set_scrollbar_style(Some(SCROLLBAR));
	let clip = Rect {
		min: [0.0; 2],
		max: [100.0, 50.0],
	};
	// Donor 1.93.1: track {92,2,98,48}, grab = trunc(46*50/150) = 15 px.
	let frame = |context: &mut Context, expected: f32| {
		let mut frame = context.frame(DISPLAY, clip);
		assert_eq!(frame.item_rect([20.0, 150.0]).min[1], -expected);
	};
	context.pointer_position([50.0, 25.0]);
	frame(&mut context, 0.0);
	let mut submitted = context.frame(DISPLAY, clip);
	assert_eq!(submitted.item_rect([20.0, 150.0]).min[1], 0.0);
	let vertices = &submitted.draw_data().1.vertices;
	assert_eq!(vertices[0].position, [90.0, 0.0]);
	assert_eq!(vertices[0].color, SCROLLBAR.bg);
	assert_eq!(vertices[4].position, [92.0, 2.0]);
	assert_eq!(vertices[4].color, SCROLLBAR.grab);
	drop(submitted);

	// Press on the grab: click-delta preserved, scroll unchanged.
	context.pointer_position([95.0, 10.0]);
	context.left_button(true);
	let mut submitted = context.frame(DISPLAY, clip);
	assert_eq!(submitted.item_rect([20.0, 150.0]).min[1], 0.0);
	assert_eq!(
		submitted.draw_data().1.vertices[4].color,
		SCROLLBAR.grab_active
	);
	drop(submitted);
	// Drag 10 px through 31 px of grab travel: trunc(10*100/31) = 32.
	context.pointer_position([95.0, 20.0]);
	frame(&mut context, 32.0);
	context.left_button(false);
	frame(&mut context, 32.0);
	// Track click below the grab centers it on the cursor: trunc(98.4) = 98.
	context.pointer_position([95.0, 40.0]);
	context.left_button(true);
	frame(&mut context, 98.0);
	context.left_button(false);
	frame(&mut context, 98.0);

	// Page mode: a track press pages one visible extent, then repeats.
	context.set_scrollbar_style(Some(ScrollbarStyle {
		scroll_by_page: true,
		..SCROLLBAR
	}));
	context.pointer_position([95.0, 10.0]);
	context.left_button(true);
	frame(&mut context, 48.0);
	for _ in 0..25 {
		let mut held = context.frame(DISPLAY, clip);
		held.item_rect([20.0, 150.0]);
	}
	frame(&mut context, 0.0);
	context.left_button(false);
	frame(&mut context, 0.0);
}

#[test]
fn scrollbar_gap_arrows_and_top_inset() {
	let mut context = Context::new("Arrows");
	context.set_scrollbar_style(Some(ScrollbarStyle {
		gap: 4.0,
		show_arrows: true,
		vertical_top_inset: 24.0,
		..SCROLLBAR
	}));
	let clip = Rect::new([0.0, 0.0], [160.0, 120.0]);
	let step = |ctx: &mut Context| -> (f32, f32, Rect) {
		let mut avail_w = 0.0;
		let mut scroll_y = 0.0;
		let mut frame = ctx.frame(DISPLAY, clip);
		frame.with_child("list", [160.0, 120.0], |frame| {
			avail_w = frame.content_region_avail()[0];
			scroll_y = -frame.cursor()[1];
			frame.item_rect([80.0, 300.0]);
		});
		let (_, draw) = frame.finish();
		// First quad emitted for the vertical scrollbar background gives its track rect.
		let track = draw
			.vertices
			.chunks(4)
			.find(|q| q[0].color == SCROLLBAR.bg)
			.map(|q| Rect::new(q[0].position, q[2].position))
			.unwrap_or(Rect::new([0.0; 2], [0.0; 2]));
		(avail_w, scroll_y, track)
	};
	// Frame 1 publishes content height; Frame 2 reserves size (10) + gap (4) = 14px.
	step(&mut context);
	let (avail_w, scroll0, track) = step(&mut context);
	assert_eq!(avail_w, 160.0 - 14.0);
	assert_eq!(scroll0, 0.0);
	assert_eq!(track.min[1], 24.0);
	assert_eq!(track.max[1], 120.0);

	// Click bottom down-arrow button (y in 110..120, x in 150..160) -> scrolls down.
	context.pointer_position([155.0, 115.0]);
	context.left_button(true);
	let (_, scroll_down, _) = step(&mut context);
	assert!(
		scroll_down >= 24.0,
		"down arrow must advance scroll_y ({scroll_down})"
	);
	context.left_button(false);
	step(&mut context);

	// Click top up-arrow button (y in 24..34, x in 150..160) -> scrolls back up.
	context.pointer_position([155.0, 29.0]);
	context.left_button(true);
	let (_, scroll_up, _) = step(&mut context);
	assert!(scroll_up < scroll_down, "up arrow must decrease scroll_y");
	context.left_button(false);
	step(&mut context);
}

#[test]
fn scrollbar_fades_and_stops_interacting_when_shorter_than_wide() {
	let mut context = Context::new("Viewport");
	context.set_scrollbar_style(Some(SCROLLBAR));
	// Region 100x8: bar frame {90,0,100,8} is 10 wide, 8 tall; alpha = 8/20.
	let clip = Rect {
		min: [0.0; 2],
		max: [100.0, 8.0],
	};
	context.pointer_position([95.0, 4.0]);
	let frame = |context: &mut Context| {
		let mut frame = context.frame(DISPLAY, clip);
		frame.item_rect([20.0, 150.0]).min[1]
	};
	frame(&mut context);
	frame(&mut context);
	context.left_button(true);
	assert_eq!(frame(&mut context), 0.0);
	context.left_button(false);
}

#[test]
fn keyboard_navigation_matches_pinned_oracle() {
	let mut context = Context::new("Viewport");
	context.set_nav_keyboard(true);
	let clip = Rect {
		min: [0.0; 2],
		max: [200.0, 40.0],
	};
	const POS: [[f32; 2]; 5] = [
		[0.0, 0.0],
		[0.0, 14.0],
		[60.0, 14.0],
		[0.0, 42.0],
		[0.0, 60.0],
	];
	const LABELS: [&str; 5] = ["a", "b", "c", "d", "e"];
	let submit = |context: &mut Context| {
		let cursor_y;
		let mut ids = [0; 5];
		let mut pressed = [false; 5];
		{
			let mut frame = context.frame(DISPLAY, clip);
			cursor_y = frame.cursor()[1];
			for (n, (label, &pos)) in LABELS.iter().zip(POS.iter()).enumerate() {
				ids[n] = frame.id(label);
				let rect = Rect {
					min: pos,
					max: [pos[0] + 40.0, pos[1] + 10.0],
				};
				pressed[n] = frame.button(label, rect, WHITE, COLORS);
			}
		}
		(cursor_y, ids, pressed)
	};
	let tap = |context: &mut Context, key: Key| {
		context.key_event(key, true);
		submit(context);
		context.key_event(key, false);
		submit(context)
	};

	let (_, ids, _) = submit(&mut context);
	assert_eq!(context.nav_id(), 0);

	// The seeded init request applies at the press frame's start, so "a"
	// owns the nav rect when the Down request scores: the move lands on b
	// when applied by the release frame, matching the donor trace.
	context.key_event(Key::DownArrow, true);
	submit(&mut context);
	assert_eq!(context.nav_id(), ids[0]);
	context.key_event(Key::DownArrow, false);
	submit(&mut context);
	assert_eq!(context.nav_id(), ids[1]);
	assert_eq!(tap(&mut context, Key::RightArrow).0, 0.0);
	assert_eq!(context.nav_id(), ids[2]);
	tap(&mut context, Key::DownArrow);
	assert_eq!(context.nav_id(), ids[3]);
	tap(&mut context, Key::DownArrow);
	assert_eq!(context.nav_id(), ids[4]);

	// e was scrolled into view: the next frame's layout carries the offset.
	assert!(submit(&mut context).0 < 0.0);

	// Tab wraps to the first item; Shift+Tab wraps back to the last.
	tap(&mut context, Key::Tab);
	assert_eq!(context.nav_id(), ids[0]);
	context.key_event(Key::LeftShift, true);
	context.key_event(Key::Tab, true);
	submit(&mut context);
	context.key_event(Key::Tab, false);
	context.key_event(Key::LeftShift, false);
	submit(&mut context);
	assert_eq!(context.nav_id(), ids[4]);

	// Space activates the focused item on the press edge.
	context.key_event(Key::Space, true);
	assert!(submit(&mut context).2[4]);
	context.key_event(Key::Space, false);
	assert!(!submit(&mut context).2[4]);

	// PageDown keeps the last still-visible item (b) over the clipped d,
	// matching the donor's AlsoScoreVisibleSet preference.
	tap(&mut context, Key::Tab);
	assert_eq!(context.nav_id(), ids[0]);
	tap(&mut context, Key::PageDown);
	assert_eq!(context.nav_id(), ids[1]);
	// A second PageDown scores the clipped d through the offset rect.
	tap(&mut context, Key::PageDown);
	assert_eq!(context.nav_id(), ids[3]);
	assert!(submit(&mut context).0 < 0.0);

	// End lands on the bottom item and edge-scrolls; the absolute
	// positions in this fixture grow ContentSize with scroll, settling
	// at the donor's 122 rather than the initial ScrollMax.
	tap(&mut context, Key::End);
	assert_eq!(context.nav_id(), ids[4]);
	submit(&mut context);
	submit(&mut context);
	let cursor = submit(&mut context).0;
	assert_eq!(cursor, -122.0);

	// Home lands on the top item and scrolls back to the top edge.
	tap(&mut context, Key::Home);
	assert_eq!(context.nav_id(), ids[0]);
	submit(&mut context);
	submit(&mut context);
	assert_eq!(submit(&mut context).0, 0.0);

	// Escape with no active item clears nav focus.
	tap(&mut context, Key::Escape);
	assert_eq!(context.nav_id(), 0);

	// set_keyboard_focus_here (donor SetKeyboardFocusHere) resolves the
	// first can_stop item submitted after the call site, then activates.
	{
		let mut frame = context.frame(DISPLAY, clip);
		for (n, (label, &pos)) in LABELS.iter().zip(POS.iter()).enumerate() {
			let rect = Rect {
				min: pos,
				max: [pos[0] + 40.0, pos[1] + 10.0],
			};
			frame.button(label, rect, WHITE, COLORS);
			if n == 2 {
				frame.set_keyboard_focus_here(0);
			}
		}
	}
	submit(&mut context);
	assert_eq!(context.nav_id(), ids[3]);
}

#[test]
fn button_behavior_matches_donor_trace() {
	let mut context = Context::new("Viewport");
	context.set_nav_keyboard(true);
	let rect = Rect {
		min: [10.0, 10.0],
		max: [50.0, 30.0],
	};
	let submit = |context: &mut Context, flags: u32, repeat: bool| {
		let mut frame = context.frame(DISPLAY, CLIP);
		if repeat {
			frame.push_item_flag(item_flags::BUTTON_REPEAT, true);
		}
		let id = frame.id("x");
		let content = frame.nav_item(id, rect, false);
		let behavior = frame.button_behavior(id, rect, content, flags);
		if repeat {
			frame.pop_item_flag();
		}
		(id, behavior.pressed, behavior.hovered, behavior.held)
	};

	// Navigation activation: the seeded init focuses the item, a move
	// reveals the cursor, and Space presses on the activate edge and
	// holds while down (donor ActiveIdSource_Keyboard).
	let (_, _, _, _) = submit(&mut context, 0, false);
	let (id, _, _, _) = submit(&mut context, 0, false);
	assert_eq!(context.nav_id(), id);
	context.key_event(Key::RightArrow, true);
	submit(&mut context, 0, false);
	context.key_event(Key::RightArrow, false);
	submit(&mut context, 0, false);
	context.key_event(Key::Space, true);
	let (_, pressed, _, _) = submit(&mut context, 0, false);
	assert!(pressed);
	let (_, pressed, _, held) = submit(&mut context, 0, false);
	assert!(!pressed && held);
	context.key_event(Key::Space, false);
	let (_, pressed, _, held) = submit(&mut context, 0, false);
	assert!(!pressed && !held);

	// Default press policy: no press on the down edge, held while down.
	context.pointer_position([30.0, 20.0]);
	let (_, _, hovered, held) = submit(&mut context, 0, false);
	assert!(hovered && !held);
	context.left_button(true);
	let (_, pressed, _, held) = submit(&mut context, 0, false);
	assert!(!pressed && held);
	// Dragging outside keeps the hold; releasing outside reports nothing.
	context.pointer_position([150.0, 20.0]);
	let (_, pressed, _, held) = submit(&mut context, 0, false);
	assert!(!pressed && held);
	context.left_button(false);
	let (_, pressed, _, held) = submit(&mut context, 0, false);
	assert!(!pressed && !held);
	// Releasing back inside reports the press.
	context.pointer_position([30.0, 20.0]);
	submit(&mut context, 0, false);
	context.left_button(true);
	let (_, pressed, _, held) = submit(&mut context, 0, false);
	assert!(!pressed && held);
	context.left_button(false);
	let (_, pressed, _, held) = submit(&mut context, 0, false);
	assert!(pressed && !held);

	// PressedOnClick reports on the down edge.
	context.left_button(true);
	let (_, pressed, _, held) = submit(&mut context, button_flags::PRESSED_ON_CLICK, false);
	assert!(pressed && held);
	context.left_button(false);
	submit(&mut context, 0, false);

	// ButtonRepeat: click default plus typematic repeats match the
	// donor's KeyRepeatDelay/KeyRepeatRate at 60 fps (6 in 30 frames).
	context.left_button(true);
	let mut presses = 0;
	for _ in 0..30 {
		presses += submit(&mut context, 0, true).1 as u32;
	}
	assert_eq!(presses, 6);
	context.left_button(false);
	submit(&mut context, 0, false);
}

#[test]
fn button_overlap_matches_donor_hover_ownership() {
	let mut context = Context::new("Viewport");
	let bounds = Rect {
		min: [10.0, 10.0],
		max: [50.0, 30.0],
	};
	let submit = |context: &mut Context, first_flags, second_flags: Option<u32>| {
		let mut frame = context.frame(DISPLAY, CLIP);
		let mut hover = |label, flags| {
			let id = frame.id(label);
			let content = frame.nav_item(id, bounds, false);
			frame.button_behavior(id, bounds, content, flags).hovered
		};
		let first = hover("x", first_flags);
		let second = second_flags.is_some_and(|flags| hover("second", flags));
		(first, second)
	};
	let overlap = button_flags::ALLOW_OVERLAP;
	context.pointer_position([30.0, 20.0]);
	assert_eq!(submit(&mut context, overlap, None), (false, false));
	assert_eq!(submit(&mut context, overlap, None), (true, false));
	assert_eq!(submit(&mut context, overlap, Some(0)), (true, true));
	assert_eq!(submit(&mut context, overlap, Some(0)), (false, true));
	assert_eq!(submit(&mut context, 0, Some(overlap)), (true, false));
}

fn edit_font() -> Font {
	Font {
		baked_size: 12.0,
		white: WHITE,
		glyphs: [(
			'?',
			Glyph {
				advance: 8.0,
				bounds: Rect {
					min: [0.0, 1.0],
					max: [7.0, 11.0],
				},
				uv: Rect {
					min: [0.1, 0.1],
					max: [0.3, 0.3],
				},
			},
		)]
		.into_iter()
		.collect(),
	}
}

const EDIT_STYLE: TextFieldStyle = TextFieldStyle {
	auto_select_all: false,
	size: 12.0,
	padding: [6.0, 3.0],
	background: 0xff282828,
	text: 0xffaaaaaa,
	hint: 0xff888888,
	selection: 0xff554422,
};

#[test]
fn single_line_edit_matches_donor_utf8_and_validation() {
	let mut ctx = Context::new("Edit");
	let font = edit_font();
	let submit = |ctx: &mut Context, value: &mut String| {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.set_cursor([10.0, 10.0]);
		frame.input_text("##edit", "Filter…", value, 180.0, &font, &EDIT_STYLE);
	};
	let mut value = String::new();
	let press = |ctx: &mut Context, key, value: &mut String| {
		ctx.key_event(key, true);
		submit(ctx, value);
		ctx.key_event(key, false);
		submit(ctx, value);
	};
	ctx.pointer_position([20.0, 20.0]);
	ctx.left_button(true);
	ctx.text_event("AéΩ");
	submit(&mut ctx, &mut value);
	assert!(ctx.text_input_area().is_some());
	assert!(value.is_empty());
	submit(&mut ctx, &mut value);
	assert_eq!(value, "AéΩ");
	ctx.left_button(false);
	submit(&mut ctx, &mut value);
	press(&mut ctx, Key::LeftArrow, &mut value);
	press(&mut ctx, Key::Backspace, &mut value);
	assert_eq!(value, "AΩ");
	ctx.key_event(Key::LeftCtrl, true);
	press(&mut ctx, Key::Z, &mut value);
	assert_eq!(value, "AéΩ");
	press(&mut ctx, Key::Y, &mut value);
	assert_eq!(value, "AΩ");
	press(&mut ctx, Key::A, &mut value);
	press(&mut ctx, Key::C, &mut value);
	assert_eq!(ctx.take_clipboard_write().as_deref(), Some("AΩ"));
	ctx.key_event(Key::LeftCtrl, false);
	submit(&mut ctx, &mut value);
	press(&mut ctx, Key::Escape, &mut value);
	assert!(value.is_empty());
	assert!(ctx.text_input_area().is_none());

	ctx.mouse_button_clicks(MouseButton::Left, true, Some(1));
	submit(&mut ctx, &mut value);
	ctx.left_button(false);
	submit(&mut ctx, &mut value);
	ctx.paste("naïve\n#材\t".to_owned());
	submit(&mut ctx, &mut value);
	press(&mut ctx, Key::Enter, &mut value);
	assert_eq!(value, "naïve #材");
	assert!(ctx.text_input_area().is_none());
}

#[test]
fn single_line_edit_clips_scroll_and_leaves_composition_uncommitted() {
	let mut ctx = Context::new("Edit geometry");
	let font = edit_font();
	let style = TextFieldStyle {
		size: 18.0,
		padding: [9.0, 4.5],
		..EDIT_STYLE
	};
	let submit = |ctx: &mut Context, value: &mut String| {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.set_cursor([10.0, 10.0]);
		frame.input_text("##path", "", value, 120.0, &font, &style);
		let draw = frame.draw_data().1;
		assert!(
			draw
				.vertices
				.iter()
				.skip(4)
				.all(|v| (19.0..=121.0).contains(&v.position[0]))
		);
		draw.vertices.iter().skip(4).count()
	};
	let path = "/home/é/テスト/long/path/env.exr";
	let mut value = path.to_owned();
	ctx.pointer_position([37.0, 19.0]);
	ctx.left_button(true);
	submit(&mut ctx, &mut value);
	// A move and release across the field's boundary in one frame extend the selection.
	ctx.pointer_position([480.0, 28.0]);
	ctx.left_button(false);
	submit(&mut ctx, &mut value);
	ctx.key_event(Key::LeftCtrl, true);
	ctx.key_event(Key::C, true);
	submit(&mut ctx, &mut value);
	assert_eq!(ctx.take_clipboard_write().as_deref(), Some(&path[2..]));
	ctx.key_event(Key::C, false);
	ctx.key_event(Key::LeftCtrl, false);
	submit(&mut ctx, &mut value);
	ctx.key_event(Key::Home, true);
	submit(&mut ctx, &mut value);
	assert_eq!(ctx.text_input_area().unwrap().min[0], 20.0);
	ctx.key_event(Key::Home, false);
	ctx.key_event(Key::End, true);
	submit(&mut ctx, &mut value);
	let scrolled = ctx.text_input_area().unwrap().min[0];
	assert!(scrolled > 20.0 && scrolled < 121.0);
	ctx.key_event(Key::End, false);
	ctx.composition("文é".to_owned(), 1, 1);
	let vertices = submit(&mut ctx, &mut value);
	assert!(vertices > 0);
	assert_eq!(value, path);
	ctx.text_event("文");
	submit(&mut ctx, &mut value);
	assert_eq!(value, format!("{path}文"));
	ctx.cancel_pointer();
	submit(&mut ctx, &mut value);
	assert!(ctx.text_input_area().is_none());
}

#[test]
fn single_line_edit_tabs_and_double_click_selects_word() {
	let mut ctx = Context::new("Fields");
	let font = edit_font();
	let mut first = "one two".to_owned();
	let mut second = "two".to_owned();
	let submit = |ctx: &mut Context, first: &mut String, second: &mut String| {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.input_text("first", "", first, 180.0, &font, &EDIT_STYLE);
		frame.input_text("second", "", second, 180.0, &font, &EDIT_STYLE);
	};
	ctx.pointer_position([18.0, 6.0]);
	ctx.mouse_button_clicks(MouseButton::Left, true, Some(2));
	submit(&mut ctx, &mut first, &mut second);
	ctx.left_button(false);
	submit(&mut ctx, &mut first, &mut second);
	ctx.text_event("1");
	submit(&mut ctx, &mut first, &mut second);
	assert_eq!(first, "1 two");
	ctx.key_event(Key::Tab, true);
	submit(&mut ctx, &mut first, &mut second);
	ctx.key_event(Key::Tab, false);
	submit(&mut ctx, &mut first, &mut second);
	ctx.text_event("2");
	submit(&mut ctx, &mut first, &mut second);
	assert_eq!(second, "2");
}

#[test]
fn wrapped_prose_preserves_hashes_and_breaks_at_utf8_boundaries() {
	let font = edit_font();
	assert_eq!(font.measure_wrapped("é##é", 12.0, 3.0), [8.0, 48.0]);
	let mut ctx = Context::new("Wrap");
	let mut frame = ctx.frame(DISPLAY, CLIP);
	frame.text_wrapped("é##é", &font, 12.0, 3.0, u32::MAX);
	assert_eq!(frame.cursor(), [0.0, 52.0]);
	assert_eq!(frame.draw_data().1.vertices.len(), 16);
}

#[test]
fn menu_bar_reports_used_extent_and_toggles_open_menu_closed_on_second_click() {
	let mut ctx = Context::new("Chrome");
	let font = edit_font();
	let strip = Rect::new([46.0, 6.0], [380.0, 40.0]);
	let run = |ctx: &mut Context| {
		let mut frame = ctx.frame(DISPLAY, Rect::new([0.0; 2], [400.0, 200.0]));
		let mut open_file = false;
		frame.with_menu_bar(strip, |frame| {
			frame.with_menu("File", &font, 13.0, |frame| {
				open_file = true;
				let _ = frame.menu_item("Open", "Ctrl+O", false, true, &font, 13.0);
			});
			frame.with_menu("Edit", &font, 13.0, |frame| {
				let _ = frame.menu_item("Undo", "Ctrl+Z", false, true, &font, 13.0);
			});
		});
		let max_x = frame.menu_bar_max_x();
		(open_file, max_x)
	};

	let (open0, max_x) = run(&mut ctx);
	assert!(!open0);
	assert!(max_x > strip.min[0] + 40.0 && max_x < strip.max[0]);

	// Click "File" header to open.
	ctx.pointer_position([58.0, 20.0]);
	ctx.left_button(true);
	let (open1, _) = run(&mut ctx);
	assert!(open1, "clicking menu header should open dropdown");
	ctx.left_button(false);
	let (open2, _) = run(&mut ctx);
	assert!(open2, "releasing click should keep dropdown open");

	// Click "File" header a second time to toggle it closed (not immediately reopen).
	ctx.left_button(true);
	let (open3, _) = run(&mut ctx);
	assert!(
		!open3,
		"clicking open menu header again should toggle it closed"
	);
}
