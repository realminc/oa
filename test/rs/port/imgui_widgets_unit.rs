//! Unit tests for Dear ImGui v1.93.1 draw primitives, Dark Modern style,
//! text ellipsis, ink-centered icons, core widgets, numeric editing,
//! popups/combos/menus/tooltips, color picker, tables, and tab bars.

use std::collections::BTreeMap;

use super::texture::{TextureRect, TextureStatus};
use super::{
	ColorEditFlags, Cond, Context, Dir, Display, DockNodeFlags, DragDropFlags, DynamicFontAtlas,
	Font, Frame, Glyph, Key, ListClipper, MouseButton, MouseCursor, Rect, RoundCorners,
	SelectableFlags, SliderFlags, SortDirection, SplitAxis, Style, TabBarFlags, TableColumnFlags,
	TableFlags, Texel, TextFieldStyle, TextureId, TreeNodeFlags, WindowFlags, hex_rgba, hsv_to_rgb,
	rgb_to_hsv,
};

const DISPLAY: Display = Display {
	origin: [0.0; 2],
	size: [400.0, 300.0],
	framebuffer_scale: [1.0; 2],
};

const CLIP: Rect = Rect {
	min: [0.0; 2],
	max: [400.0, 300.0],
};

fn test_font() -> Font {
	let white = Texel {
		texture: TextureId(1),
		uv: [0.5, 0.5],
	};
	let mut glyphs = BTreeMap::new();
	for code in 0x20u8..=0x7eu8 {
		let ch = char::from(code);
		glyphs.insert(
			ch,
			Glyph {
				advance: 7.0,
				bounds: Rect::new([0.0, 1.0], [6.0, 11.0]),
				uv: Rect::new([0.0, 0.0], [0.25, 0.25]),
			},
		);
	}
	glyphs.insert(
		'\u{2026}',
		Glyph {
			advance: 10.0,
			bounds: Rect::new([0.0, 1.0], [9.0, 11.0]),
			uv: Rect::new([0.25, 0.0], [0.5, 0.25]),
		},
	);
	// Asymmetric icon glyph to test ink-bounds centering.
	glyphs.insert(
		'\u{e11c}',
		Glyph {
			advance: 16.0,
			bounds: Rect::new([3.0, 5.0], [11.0, 9.0]), // 8x4 ink box
			uv: Rect::new([0.5, 0.0], [0.75, 0.25]),
		},
	);
	Font {
		baked_size: 12.0,
		glyphs,
		white,
	}
}

#[test]
fn draw_channels_merge_background_strictly_before_foreground() {
	let mut ctx = Context::new("Channels");
	let font = test_font();
	let bg_col = hex_rgba(0x1122_33FF);
	let fg_col = hex_rgba(0xAABB_CCFF);
	let mut frame = ctx.frame(DISPLAY, CLIP);
	frame.channels_split(2);
	frame.channels_set_current(1);
	frame.filled_rect(Rect::new([10.0, 10.0], [50.0, 30.0]), font.white, fg_col);
	frame.channels_set_current(0);
	frame.filled_rect(Rect::new([0.0, 0.0], [60.0, 40.0]), font.white, bg_col);
	frame.channels_merge();

	let (_, draw) = frame.finish();
	assert_eq!(draw.vertices.len(), 8);
	assert_eq!(draw.vertices[0].color, bg_col);
	assert_eq!(draw.vertices[4].color, fg_col);
}

#[test]
fn rounded_rect_and_shapes_emit_valid_indexed_geometry() {
	let mut ctx = Context::new("Shapes");
	let font = test_font();
	let col = hex_rgba(0x0078_D4FF);
	let mut frame = ctx.frame(DISPLAY, CLIP);
	frame.rect_filled_rounded(
		Rect::new([10.0, 10.0], [100.0, 40.0]),
		col,
		4.0,
		RoundCorners::ALL,
		font.white,
	);
	frame.rect_stroke(
		Rect::new([10.0, 50.0], [100.0, 80.0]),
		col,
		3.0,
		RoundCorners::ALL,
		1.0,
		font.white,
	);
	frame.arrow([120.0, 10.0], 12.0, col, Dir::Down, font.white);
	frame.checkmark([140.0, 10.0], 12.0, col, font.white);
	frame.circle_filled([170.0, 20.0], 8.0, col, 12, font.white);
	frame.quad_multicolor(
		Rect::new([10.0, 90.0], [50.0, 130.0]),
		[
			hex_rgba(0xFF00_00FF),
			hex_rgba(0x00FF_00FF),
			hex_rgba(0x0000_FFFF),
			hex_rgba(0xFFFF_FFFF),
		],
		font.white,
	);

	let (_, draw) = frame.finish();
	assert!(!draw.vertices.is_empty());
	assert!(draw.indices.len().is_multiple_of(3));
	// AA fringe must emit some transparent outer vertices and opaque inner vertices.
	assert!(draw.vertices.iter().any(|v| v.color >> 24 == 0));
	assert!(draw.vertices.iter().any(|v| v.color >> 24 == 255));
	for cmd in &draw.commands {
		assert!(cmd.count.is_multiple_of(3));
	}
}

#[test]
fn label_ellipsis_truncates_cleanly_within_bounds_and_icons_center_by_ink() {
	let mut ctx = Context::new("TextAndIcons");
	let font = test_font();
	let bounds = Rect::new([10.0, 10.0], [50.0, 26.0]); // 40px wide
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.label_ellipsis(
			"very_long_outliner_node_name",
			&font,
			12.0,
			bounds,
			[0.0, 0.5],
			u32::MAX,
		);
		let (_, draw) = frame.finish();
		assert!(!draw.vertices.is_empty());
		// Every emitted glyph vertex stays strictly inside bounds.max[0].
		for v in &draw.vertices {
			assert!(v.position[0] <= bounds.max[0] + 0.001);
			assert!(v.position[0] >= bounds.min[0] - 0.001);
		}
		// Last glyph uses the ellipsis UV (u in 0.25..0.5).
		let last = draw.vertices.last().unwrap();
		assert!(last.uv[0] >= 0.25 && last.uv[0] <= 0.5);
	}

	// Ink-bounds centered icon: 8x4 ink inside 24x24 target -> x=[108..116], y=[110..114].
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let target = Rect::new([100.0, 100.0], [124.0, 124.0]);
		frame.icon_centered('\u{e11c}', &font, 12.0, target, u32::MAX);
		let (_, draw) = frame.finish();
		assert_eq!(draw.vertices.len(), 4);
		assert_eq!(draw.vertices[0].position, [108.0, 110.0]);
		assert_eq!(draw.vertices[2].position, [116.0, 114.0]);
	}
}

#[test]
fn dark_modern_style_and_hsv_round_trip() {
	let style = Style::dark_modern();
	assert_eq!(style.colors.window_bg, hex_rgba(0x1F1F_1FFF));
	assert_eq!(style.colors.title_bg, hex_rgba(0x1818_18FF));
	assert_eq!(style.colors.tab_selected_overline, hex_rgba(0x0078_D4FF));
	let hi = style.scaled(2.0);
	assert_eq!(hi.frame_padding, [12.0, 8.0]);
	assert_eq!(hi.indent_spacing, 32.0);

	for rgb in [
		[1.0, 0.0, 0.0],
		[0.0, 1.0, 0.0],
		[0.0, 0.0, 1.0],
		[0.2, 0.55, 0.85],
		[0.5, 0.5, 0.5],
	] {
		let [h, s, v] = rgb_to_hsv(rgb[0], rgb[1], rgb[2]);
		let out = hsv_to_rgb(h, s, v);
		for i in 0..3 {
			assert!((out[i] - rgb[i]).abs() < 1e-4);
		}
	}
}

#[test]
fn checkbox_disabled_and_tree_node_storage_behavior() {
	let mut ctx = Context::new("Widgets");
	let font = test_font();
	let mut checked = false;

	// Click checkbox -> toggles and reports edited.
	ctx.pointer_position([8.0, 8.0]);
	ctx.left_button(true);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.checkbox("Enable", &mut checked, &font, 12.0);
	}
	ctx.left_button(false);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		assert!(frame.checkbox("Enable", &mut checked, &font, 12.0));
		assert!(checked);
		assert!(frame.is_item_edited());
	}

	// Disabled checkbox ignores click.
	ctx.left_button(true);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.with_disabled(true, |frame| {
			frame.checkbox("Enable", &mut checked, &font, 12.0);
		});
	}
	ctx.left_button(false);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let pressed = frame.with_disabled(true, |frame| {
			frame.checkbox("Enable", &mut checked, &font, 12.0)
		});
		assert!(!pressed);
		assert!(checked);
	}

	// TreeNode with OpenOnArrow: clicking label does NOT toggle; clicking arrow DOES.
	let flags = TreeNodeFlags::OPEN_ON_ARROW.or(TreeNodeFlags::SPAN_AVAIL_WIDTH);
	ctx.pointer_position([80.0, 8.0]); // over label, past arrow
	ctx.left_button(true);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		assert!(!frame.tree_node_ex("MeshNode", flags, &font, 12.0));
	}
	ctx.left_button(false);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		assert!(!frame.tree_node_ex("MeshNode", flags, &font, 12.0));
	}
	// Now click arrow zone (x = 10).
	ctx.pointer_position([10.0, 8.0]);
	ctx.left_button(true);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.tree_node_ex("MeshNode", flags, &font, 12.0);
	}
	ctx.left_button(false);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		assert!(frame.tree_node_ex("MeshNode", flags, &font, 12.0));
		frame.tree_pop();
	}
}

#[test]
fn drag_f32_scrub_modifiers_escape_cancel_and_temp_input() {
	let mut ctx = Context::new("Numeric");
	let font = test_font();
	let mut val = 1.0_f32;
	let submit = |ctx: &mut Context, val: &mut f32| -> (bool, bool, bool) {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.set_next_item_width(120.0);
		let changed = frame.drag_f32(
			"Exposure",
			val,
			0.1,
			0.0,
			10.0,
			2,
			SliderFlags::ALWAYS_CLAMP,
			&font,
			12.0,
		);
		(
			changed,
			frame.is_item_deactivated(),
			frame.is_item_deactivated_after_edit(),
		)
	};

	// 1. Relative drag + release reports deactivated_after_edit.
	ctx.pointer_position([40.0, 10.0]);
	ctx.left_button(true);
	submit(&mut ctx, &mut val);
	ctx.pointer_position([50.0, 10.0]); // +10px * 0.1 = +1.0 -> 2.0
	let (changed, _, _) = submit(&mut ctx, &mut val);
	assert!(changed);
	assert!((val - 2.0).abs() < 1e-4);
	// Shift coarse modifier: +5px * 10 * 0.1 = +5.0 -> 7.0
	// (InputQueue drains Key and subsequent MousePosition on consecutive frames.)
	ctx.key_event(Key::LeftShift, true);
	submit(&mut ctx, &mut val);
	ctx.pointer_position([55.0, 10.0]);
	let (changed, _, _) = submit(&mut ctx, &mut val);
	assert!(changed);
	assert!((val - 7.0).abs() < 1e-4);
	ctx.key_event(Key::LeftShift, false);
	submit(&mut ctx, &mut val);
	ctx.left_button(false);
	let (_, deact, deact_after_edit) = submit(&mut ctx, &mut val);
	assert!(deact);
	assert!(deact_after_edit);

	// 2. Escape mid-drag restores initial value (7.0) with deactivated_after_edit == false.
	// Start at x=80 (away from previous click at x=40 so it is a fresh single-click drag).
	ctx.pointer_position([80.0, 10.0]);
	ctx.left_button(true);
	submit(&mut ctx, &mut val);
	ctx.pointer_position([100.0, 10.0]);
	submit(&mut ctx, &mut val);
	assert!(val > 7.5);
	ctx.key_event(Key::Escape, true);
	let (_, deact, deact_after_edit) = submit(&mut ctx, &mut val);
	assert!((val - 7.0).abs() < 1e-4);
	assert!(deact);
	assert!(!deact_after_edit);
	ctx.key_event(Key::Escape, false);
	submit(&mut ctx, &mut val);
	ctx.left_button(false);
	submit(&mut ctx, &mut val);

	// 3. Click without drag enters TempInputScalar; type "3.25" + Enter commits.
	ctx.pointer_position([60.0, 10.0]);
	ctx.left_button(true);
	submit(&mut ctx, &mut val);
	ctx.left_button(false);
	submit(&mut ctx, &mut val);
	assert!(ctx.text_input_area().is_some());
	ctx.text_event("3.25");
	submit(&mut ctx, &mut val);
	ctx.key_event(Key::Enter, true);
	let (changed, deact, deact_after_edit) = submit(&mut ctx, &mut val);
	assert!(changed);
	assert!((val - 3.25).abs() < 1e-4);
	assert!(deact);
	assert!(deact_after_edit);
}

#[test]
fn drag_f32_n_dragging_over_neighbor_only_edits_first_component() {
	let mut ctx = Context::new("Transform");
	let font = test_font();
	let mut pos = [0.0_f32, 5.0, 10.0];
	let submit = |ctx: &mut Context, pos: &mut [f32; 3]| {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.set_next_item_width(180.0);
		frame.drag_f32_n(
			"Translate",
			pos,
			0.1,
			0.0,
			0.0,
			2,
			SliderFlags::NONE,
			&font,
			12.0,
		);
	};

	ctx.pointer_position([20.0, 10.0]); // inside X
	ctx.left_button(true);
	submit(&mut ctx, &mut pos);
	ctx.pointer_position([120.0, 10.0]); // dragged across Y into Z
	submit(&mut ctx, &mut pos);
	ctx.left_button(false);
	submit(&mut ctx, &mut pos);
	assert!((pos[0] - 10.0).abs() < 1e-4);
	assert_eq!(pos[1], 5.0);
	assert_eq!(pos[2], 10.0);
}

#[test]
fn input_f32_ctrl_drag_click_types_ctrl_drag_slides_and_escape_cancels() {
	let mut ctx = Context::new("MayaNumeric");
	let font = test_font();
	let rect = Rect::new([10.0, 10.0], [150.0, 32.0]);
	let mut val = 0.5_f32;
	let submit = |ctx: &mut Context, val: &mut f32| -> (bool, bool, bool, MouseCursor) {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let id = frame.id("Roughness");
		let changed = frame.input_f32_ctrl_drag_in_rect(
			id,
			rect,
			val,
			0.0,
			0.0,
			1.0,
			3,
			SliderFlags::ALWAYS_CLAMP,
			&font,
			12.0,
		);
		(
			changed,
			frame.is_item_deactivated(),
			frame.is_item_deactivated_after_edit(),
			frame.mouse_cursor(),
		)
	};

	// 1. Plain LMB click enters text input immediately; typing + Enter commits.
	ctx.pointer_position([50.0, 20.0]);
	ctx.left_button(true);
	submit(&mut ctx, &mut val);
	assert!(ctx.text_input_area().is_some());
	ctx.left_button(false);
	submit(&mut ctx, &mut val);
	ctx.text_event("0.75");
	submit(&mut ctx, &mut val);
	ctx.key_event(Key::Enter, true);
	let (changed, deact, deact_after_edit, _) = submit(&mut ctx, &mut val);
	assert!(changed);
	assert!((val - 0.75).abs() < 1e-4);
	assert!(deact);
	assert!(deact_after_edit);
	ctx.key_event(Key::Enter, false);
	submit(&mut ctx, &mut val);

	// 2. Plain LMB click + typing + click outside commits on blur.
	ctx.pointer_position([60.0, 20.0]);
	ctx.left_button(true);
	submit(&mut ctx, &mut val);
	ctx.left_button(false);
	submit(&mut ctx, &mut val);
	assert!(ctx.text_input_area().is_some());
	ctx.text_event("0.25");
	submit(&mut ctx, &mut val);
	ctx.pointer_position([220.0, 20.0]);
	ctx.left_button(true);
	let (changed, _, _, _) = submit(&mut ctx, &mut val);
	assert!(changed);
	assert!((val - 0.25).abs() < 1e-4);
	assert!(ctx.text_input_area().is_none());
	ctx.left_button(false);
	submit(&mut ctx, &mut val);

	// 3. Hovering with Ctrl shows ResizeEW cursor; Ctrl+LMB drag slides without opening text input.
	ctx.pointer_position([50.0, 20.0]);
	ctx.key_event(Key::LeftCtrl, true);
	let (_, _, _, cursor) = submit(&mut ctx, &mut val);
	assert_eq!(cursor, MouseCursor::ResizeEW);
	ctx.left_button(true);
	let (_, _, _, cursor) = submit(&mut ctx, &mut val);
	assert!(ctx.text_input_area().is_none());
	assert_eq!(cursor, MouseCursor::ResizeEW);
	// +40px * (1.0 / 200.0) = +0.20 -> 0.45
	ctx.pointer_position([90.0, 20.0]);
	let (changed, _, _, cursor) = submit(&mut ctx, &mut val);
	assert!(changed);
	assert!((val - 0.45).abs() < 1e-4);
	assert_eq!(cursor, MouseCursor::ResizeEW);
	// Releasing Ctrl mid-drag keeps sliding until LMB release.
	ctx.key_event(Key::LeftCtrl, false);
	submit(&mut ctx, &mut val);
	ctx.pointer_position([110.0, 20.0]); // +20px * 0.005 = +0.10 -> 0.55
	let (changed, _, _, _) = submit(&mut ctx, &mut val);
	assert!(changed);
	assert!((val - 0.55).abs() < 1e-4);
	// Shift coarse: +10px * 10 * 0.005 = +0.50 -> clamped to 1.0
	ctx.key_event(Key::LeftShift, true);
	submit(&mut ctx, &mut val);
	ctx.pointer_position([120.0, 20.0]);
	let (changed, _, _, _) = submit(&mut ctx, &mut val);
	assert!(changed);
	assert!((val - 1.0).abs() < 1e-4);
	ctx.key_event(Key::LeftShift, false);
	submit(&mut ctx, &mut val);
	ctx.left_button(false);
	let (_, deact, deact_after_edit, _) = submit(&mut ctx, &mut val);
	assert!(deact);
	assert!(deact_after_edit);
	assert!(ctx.text_input_area().is_none());

	// 4. Escape mid-Ctrl-drag restores initial value (1.0) with deactivated_after_edit == false.
	ctx.pointer_position([100.0, 20.0]);
	ctx.key_event(Key::LeftCtrl, true);
	submit(&mut ctx, &mut val);
	ctx.left_button(true);
	submit(&mut ctx, &mut val);
	ctx.pointer_position([40.0, 20.0]); // -60px * 0.005 = -0.30 -> 0.70
	submit(&mut ctx, &mut val);
	assert!(val < 0.75);
	ctx.key_event(Key::Escape, true);
	let (_, deact, deact_after_edit, _) = submit(&mut ctx, &mut val);
	assert!((val - 1.0).abs() < 1e-4);
	assert!(deact);
	assert!(!deact_after_edit);
	ctx.key_event(Key::Escape, false);
	ctx.key_event(Key::LeftCtrl, false);
	ctx.left_button(false);
	submit(&mut ctx, &mut val);
}

#[test]
fn input_f32_ctrl_drag_n_ctrl_drag_only_edits_clicked_component() {
	let mut ctx = Context::new("MayaTransform");
	let font = test_font();
	let mut pos = [0.0_f32, 5.0, 10.0];
	let submit = |ctx: &mut Context, pos: &mut [f32; 3]| {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.set_next_item_width(180.0);
		frame.input_f32_ctrl_drag_n(
			"Translate",
			pos,
			0.1,
			0.0,
			0.0,
			2,
			SliderFlags::NONE,
			&font,
			12.0,
		);
	};

	ctx.pointer_position([20.0, 10.0]); // inside X
	ctx.key_event(Key::LeftCtrl, true);
	submit(&mut ctx, &mut pos);
	ctx.left_button(true);
	submit(&mut ctx, &mut pos);
	ctx.pointer_position([120.0, 10.0]); // dragged across Y into Z
	submit(&mut ctx, &mut pos);
	ctx.left_button(false);
	ctx.key_event(Key::LeftCtrl, false);
	submit(&mut ctx, &mut pos);
	assert!((pos[0] - 10.0).abs() < 1e-4);
	assert_eq!(pos[1], 5.0);
	assert_eq!(pos[2], 10.0);
}

#[test]
fn escape_cancels_active_item_before_closing_nested_popups() {
	let mut ctx = Context::new("PopupEscape");
	ctx.set_nav_keyboard(true);
	let font = test_font();
	let button = Rect::new([120.0, 140.0], [200.0, 165.0]);
	let draw = |ctx: &mut Context, open| {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		if open {
			frame.open_popup_anchored("parent", Rect::new([40.0, 50.0], [40.0, 50.0]));
		}
		let parent = frame.with_popup("parent", [220.0, 165.0], &font, |frame| {
			if open {
				frame.open_popup_anchored("child", Rect::new([110.0, 130.0], [110.0, 130.0]));
			}
			frame.with_popup("child", [100.0, 60.0], &font, |frame| {
				let clicked = frame.button("Button", button, font.white, [u32::MAX; 3]);
				(frame.is_item_active(), clicked)
			})
		});
		frame.finish();
		parent
	};

	assert_eq!(draw(&mut ctx, true), Some(Some((false, false))));
	ctx.pointer_position([130.0, 150.0]);
	ctx.left_button(true);
	assert_eq!(draw(&mut ctx, false), Some(Some((true, false))));
	ctx.key_event(Key::Escape, true);
	assert_eq!(draw(&mut ctx, false), Some(Some((false, false))));
	ctx.left_button(false);
	ctx.key_event(Key::Escape, false);
	assert_eq!(draw(&mut ctx, false), Some(Some((false, false))));
	assert_eq!(draw(&mut ctx, false), Some(Some((false, false))));
	ctx.key_event(Key::Escape, true);
	assert_eq!(draw(&mut ctx, false), Some(None));
	ctx.key_event(Key::Escape, false);
	assert_eq!(draw(&mut ctx, false), Some(None));
	ctx.key_event(Key::Escape, true);
	assert_eq!(draw(&mut ctx, false), None);
}

#[test]
fn popup_renders_above_later_sections_occludes_underneath_and_flips_at_bottom() {
	let mut ctx = Context::new("PopupLayering");
	let font = test_font();
	let under_col = hex_rgba(0x4455_66FF);
	let popup_item_col = hex_rgba(0xEE11_22FF);

	let mut under_clicked = false;
	let mut popup_clicked = false;

	// Frame 1: open popup anchored at (10, 20..40).
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.open_popup_anchored("test_pop", Rect::new([10.0, 20.0], [90.0, 40.0]));
		frame.with_popup("test_pop", [120.0, 60.0], &font, |frame| {
			frame.filled_rect(
				Rect::new([18.0, 48.0], [100.0, 68.0]),
				font.white,
				popup_item_col,
			);
		});
		// Later section submitted AFTER the popup in code order!
		frame.button(
			"underneath",
			Rect::new([10.0, 40.0], [110.0, 80.0]),
			font.white,
			[under_col; 3],
		);
		let (_, draw) = frame.finish();
		// Later section's quad must appear BEFORE popup's item quad in final draw order!
		let under_idx = draw
			.vertices
			.iter()
			.position(|v| v.color == under_col)
			.expect("underneath rect emitted");
		let pop_idx = draw
			.vertices
			.iter()
			.position(|v| v.color == popup_item_col)
			.expect("popup rect emitted");
		assert!(
			under_idx < pop_idx,
			"popup must render strictly above later sections"
		);
	}

	// Frame 2: click at (50, 55) — inside BOTH the open popup and the underneath button.
	// Underneath button MUST be occluded; popup item MUST receive the click.
	ctx.pointer_position([50.0, 55.0]);
	ctx.left_button(true);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.with_popup("test_pop", [120.0, 60.0], &font, |frame| {
			frame.button(
				"in_pop",
				Rect::new([18.0, 48.0], [100.0, 68.0]),
				font.white,
				[popup_item_col; 3],
			);
		});
		if frame.button(
			"underneath",
			Rect::new([10.0, 40.0], [110.0, 80.0]),
			font.white,
			[under_col; 3],
		) {
			under_clicked = true;
		}
	}
	ctx.left_button(false);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.with_popup("test_pop", [120.0, 60.0], &font, |frame| {
			if frame.button(
				"in_pop",
				Rect::new([18.0, 48.0], [100.0, 68.0]),
				font.white,
				[popup_item_col; 3],
			) {
				popup_clicked = true;
			}
		});
		if frame.button(
			"underneath",
			Rect::new([10.0, 40.0], [110.0, 80.0]),
			font.white,
			[under_col; 3],
		) {
			under_clicked = true;
		}
	}
	assert!(popup_clicked);
	assert!(!under_clicked, "open popup must occlude widgets underneath");

	// Frame 3: click outside dismisses popup.
	ctx.pointer_position([350.0, 250.0]);
	ctx.left_button(true);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		assert!(!frame.is_popup_open("test_pop"));
		let _ = frame.finish();
	}
	ctx.left_button(false);

	// Bottom-edge anchor flips popup ABOVE anchor inside display bounds.
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.open_popup_anchored("bottom_pop", Rect::new([20.0, 270.0], [120.0, 290.0]));
		frame.with_popup("bottom_pop", [100.0, 80.0], &font, |frame| {
			assert!(
				frame.cursor()[1] < 270.0,
				"popup near bottom edge must flip above anchor"
			);
			frame.dummy([80.0, 60.0]);
		});
	}
}

#[test]
fn menu_bar_idle_has_no_box_background_and_combo_selects_and_closes() {
	let mut ctx = Context::new("Chrome");
	let font = test_font();

	// Idle menu bar emits only text glyphs (no opaque background box quads).
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.with_menu_bar(Rect::new([0.0, 0.0], [300.0, 24.0]), |frame| {
			frame.with_menu("File", &font, 12.0, |_| {});
			frame.with_menu("View", &font, 12.0, |_| {});
		});
		let (_, draw) = frame.finish();
		// "File" (4 glyphs) + "View" (4 glyphs) = 8 quads = 32 vertices, ZERO background quads.
		assert_eq!(draw.vertices.len(), 32);
	}

	// Combo opens popup and selecting an option updates value and closes popup.
	let mut selected = 0usize;
	let options = ["Perspective", "Orthographic"];
	let submit = |ctx: &mut Context, selected: &mut usize| -> bool {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.set_next_item_width(140.0);
		frame
			.with_combo("Projection", options[*selected], &font, 12.0, |frame| {
				for (idx, opt) in options.iter().enumerate() {
					if frame.selectable(
						opt,
						*selected == idx,
						SelectableFlags::NONE,
						[0.0; 2],
						&font,
						12.0,
					) {
						*selected = idx;
					}
				}
			})
			.is_some()
	};
	ctx.pointer_position([40.0, 10.0]);
	ctx.left_button(true);
	submit(&mut ctx, &mut selected);
	ctx.left_button(false);
	assert!(submit(&mut ctx, &mut selected));
	// Click second option inside combo popup (anchor bottom = 20, pad = 8, row0 = 20 + spacing 4 -> row1 y ~ 52).
	ctx.pointer_position([40.0, 56.0]);
	ctx.left_button(true);
	submit(&mut ctx, &mut selected);
	ctx.left_button(false);
	submit(&mut ctx, &mut selected);
	assert_eq!(selected, 1);
	assert!(!submit(&mut ctx, &mut selected));
}

#[test]
fn color_edit_opens_picker_popup_and_updates_rgb() {
	let mut ctx = Context::new("Color");
	let font = test_font();
	let mut rgb = [1.0_f32, 0.0, 0.0];
	let later_section_col = hex_rgba(0x2323_23FF);
	let popup_bg = Style::dark_modern().colors.popup_bg;

	// Click color swatch (at 0..20, 0..20) inside a channels_split(2) section card.
	ctx.pointer_position([10.0, 10.0]);
	ctx.left_button(true);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.channels_split(2);
		frame.channels_set_current(1);
		frame.set_next_item_width(180.0);
		frame.color_edit3("Base Color", &mut rgb, ColorEditFlags::NONE, &font, 12.0);
		frame.channels_merge();
	}
	ctx.left_button(false);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		// Section 1 (Base) using channels_split(2) with open color picker popup.
		frame.channels_split(2);
		frame.channels_set_current(1);
		frame.set_next_item_width(180.0);
		frame.color_edit3("Base Color", &mut rgb, ColorEditFlags::NONE, &font, 12.0);
		frame.channels_merge();

		// Section 2 (Normal/Specular) drawn AFTER Section 1.
		frame.channels_split(2);
		frame.channels_set_current(0);
		frame.filled_rect(
			Rect::new([0.0, 30.0], [200.0, 120.0]),
			font.white,
			later_section_col,
		);
		frame.channels_merge();

		let (_, draw) = frame.finish();
		let later_idx = draw
			.vertices
			.iter()
			.rposition(|v| v.color == later_section_col)
			.expect("later section emitted");
		let popup_idx = draw
			.vertices
			.iter()
			.position(|v| v.color == popup_bg)
			.expect("color picker popup emitted");
		assert!(
			later_idx < popup_idx,
			"color picker opened inside a section card must render strictly above later sections"
		);
	}
	assert!(ctx.has_open_popup());
}

#[test]
fn table_clips_columns_and_tab_bar_draws_blue_active_overline() {
	let mut ctx = Context::new("TableAndTabs");
	let font = test_font();
	let overline = Style::dark_modern().colors.tab_selected_overline;

	// Tab bar: active tab draws #0078D4 overline, clicking second tab switches.
	let mut active = "";
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.with_tab_bar("##props_tabs", TabBarFlags::NONE, &font, 12.0, |frame| {
			if frame.tab_item("Object", None, &font, 12.0) {
				active = "Object";
			}
			if frame.tab_item("Material", None, &font, 12.0) {
				active = "Material";
			}
		});
		let (_, draw) = frame.finish();
		assert_eq!(active, "Object");
		assert!(draw.vertices.iter().any(|v| v.color == overline));
	}

	// Click "Material" tab (starts after "Object" tab ~ 62px).
	ctx.pointer_position([90.0, 10.0]);
	ctx.left_button(true);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.with_tab_bar("##props_tabs", TabBarFlags::NONE, &font, 12.0, |frame| {
			if frame.tab_item("Object", None, &font, 12.0) {
				active = "Object";
			}
			if frame.tab_item("Material", None, &font, 12.0) {
				active = "Material";
			}
		});
	}
	ctx.left_button(false);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.with_tab_bar("##props_tabs", TabBarFlags::NONE, &font, 12.0, |frame| {
			if frame.tab_item("Object", None, &font, 12.0) {
				active = "Object";
			}
			if frame.tab_item("Material", None, &font, 12.0) {
				active = "Material";
			}
		});
		assert_eq!(active, "Material");
	}

	// Table: 3 columns (Stretch + Fixed + Fixed) clip text cleanly inside each column.
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let flags = TableFlags::ROW_BG
			.or(TableFlags::BORDERS_INNER_V)
			.or(TableFlags::SIZING_STRETCH_PROP);
		frame.with_table("##outliner", 3, flags, [300.0, 0.0], &font, |frame| {
			frame.table_setup_column(0, "Name", TableColumnFlags::WIDTH_STRETCH, 1.0);
			frame.table_setup_column(1, "Type", TableColumnFlags::WIDTH_FIXED, 60.0);
			frame.table_setup_column(2, "Vis", TableColumnFlags::WIDTH_FIXED, 24.0);
			frame.table_headers_row(&font, 12.0);
			frame.table_next_row(21.0, &font);
			assert!(frame.table_next_column());
			// Col 0 width = 300 - 60 - 24 = 216; inner avail = 216 - 8 = 208.
			assert!((frame.content_region_avail()[0] - 208.0).abs() < 1.0);
			frame.selectable(
				"ibl",
				true,
				SelectableFlags::SPAN_ALL_COLUMNS,
				[0.0; 2],
				&font,
				12.0,
			);
			assert!(frame.table_next_column());
			assert!((frame.content_region_avail()[0] - 52.0).abs() < 1.0);
			assert!(frame.table_next_column());
			assert!((frame.content_region_avail()[0] - 16.0).abs() < 1.0);
			assert!(!frame.table_next_column());
		});
		let (_, draw) = frame.finish();
		assert!(!draw.vertices.is_empty());
	}
}

#[test]
fn splitter_drags_horizontal_and_vertical_clamps_bounds_and_sets_cursor() {
	let mut ctx = Context::new("Splitter");
	let font = test_font();
	let bounds = Rect::new([0.0, 0.0], [400.0, 300.0]);
	let mut h_ratio = 0.5_f32;
	let mut v_ratio = 0.5_f32;

	// 1. Hovering the expanded horizontal split strip sets ResizeEW cursor without changing ratio.
	ctx.pointer_position([197.0, 150.0]); // 1px left of visual handle [198..202], inside hover_extend=2.
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let res = frame.splitter(
			"hsplit",
			bounds,
			SplitAxis::Horizontal,
			&mut h_ratio,
			4.0,
			80.0,
			80.0,
			2.0,
			&font,
		);
		assert!(res.hovered);
		assert!(!res.held);
		assert_eq!(frame.mouse_cursor(), MouseCursor::ResizeEW);
		assert!((h_ratio - 0.5).abs() < 1e-5);
		let _ = frame.finish();
	}

	// 2. Press on expanded strip, drag far right beyond min_second — clamps cleanly and holds capture.
	ctx.left_button(true);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let res = frame.splitter(
			"hsplit",
			bounds,
			SplitAxis::Horizontal,
			&mut h_ratio,
			4.0,
			80.0,
			80.0,
			2.0,
			&font,
		);
		assert!(res.held);
		// Initial press should not jump the handle.
		assert!((h_ratio - 0.5).abs() < 1e-4);
		let _ = frame.finish();
	}
	ctx.pointer_position([380.0, 150.0]);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let res = frame.splitter(
			"hsplit",
			bounds,
			SplitAxis::Horizontal,
			&mut h_ratio,
			4.0,
			80.0,
			80.0,
			2.0,
			&font,
		);
		assert!(res.held);
		assert!(res.changed);
		assert_eq!(frame.mouse_cursor(), MouseCursor::ResizeEW);
		assert!(
			(res.second.width() - 80.0).abs() <= 1.0,
			"min_second clamped: second={:?}",
			res.second
		);
		let _ = frame.finish();
	}
	ctx.left_button(false);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let res = frame.splitter(
			"hsplit",
			bounds,
			SplitAxis::Horizontal,
			&mut h_ratio,
			4.0,
			80.0,
			80.0,
			2.0,
			&font,
		);
		assert!(!res.held);
		let _ = frame.finish();
	}

	// 3. Vertical splitter drag sets ResizeNS cursor and clamps min_first.
	ctx.pointer_position([200.0, 150.0]);
	ctx.left_button(true);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let res = frame.splitter(
			"vsplit",
			bounds,
			SplitAxis::Vertical,
			&mut v_ratio,
			4.0,
			60.0,
			60.0,
			2.0,
			&font,
		);
		assert!(res.held);
		assert_eq!(frame.mouse_cursor(), MouseCursor::ResizeNS);
		let _ = frame.finish();
	}
	ctx.pointer_position([200.0, 10.0]);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let res = frame.splitter(
			"vsplit",
			bounds,
			SplitAxis::Vertical,
			&mut v_ratio,
			4.0,
			60.0,
			60.0,
			2.0,
			&font,
		);
		assert!(res.held);
		assert!(res.changed);
		assert!(
			(res.first.height() - 60.0).abs() <= 1.0,
			"min_first clamped: first={:?}",
			res.first
		);
		let _ = frame.finish();
	}
}

#[test]
fn dock_tab_bar_enforces_min_width_and_external_selection() {
	let mut ctx = Context::new("DockTabs");
	let font = test_font();
	let bar_rect = Rect::new([0.0, 0.0], [320.0, 28.0]);
	let mut selected_idx = 1usize;

	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.with_tab_bar_rect(
			"ws",
			bar_rect,
			TabBarFlags::DOCK_TABS,
			88.0,
			&font,
			|frame| {
				let r0 = frame.tab_item_ex("a##a", None, Some(selected_idx == 0), true, &font, 13.0);
				let r1 = frame.tab_item_ex("b##b", None, Some(selected_idx == 1), true, &font, 13.0);
				assert!(r0.rect.width() >= 88.0, "dock tab honors min width");
				assert!(r1.rect.width() >= 88.0, "dock tab honors min width");
				assert!(!r0.selected);
				assert!(r1.selected);
			},
		);
		let _ = frame.finish();
	}

	// Clicking tab 0 triggers held+pressed and selects it.
	ctx.pointer_position([40.0, 14.0]);
	ctx.left_button(true);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.with_tab_bar_rect(
			"ws",
			bar_rect,
			TabBarFlags::DOCK_TABS,
			88.0,
			&font,
			|frame| {
				let r0 = frame.tab_item_ex("a##a", None, Some(selected_idx == 0), true, &font, 13.0);
				if r0.held {
					selected_idx = 0;
				}
				let _ = frame.tab_item_ex("b##b", None, Some(selected_idx == 1), true, &font, 13.0);
			},
		);
		let _ = frame.finish();
	}
	assert_eq!(selected_idx, 0);
}

#[test]
fn table_inside_child_preserves_scroll_height_and_reserves_scrollbar_gutter() {
	let mut ctx = Context::new("OutlinerScroll");
	let font = test_font();
	let sb = crate::imgui::ScrollbarStyle {
		white: font.white,
		bg: hex_rgba(0x1818_18FF),
		grab: hex_rgba(0x5252_52FF),
		grab_hovered: hex_rgba(0x6E6E_6EFF),
		grab_active: hex_rgba(0x8A8A_8AFF),
		size: 11.0,
		padding: 2.0,
		grab_min: 16.0,
		scroll_by_page: false,
		gap: 0.0,
		show_arrows: false,
		vertical_top_inset: 0.0,
	};
	ctx.set_scrollbar_style(Some(sb));
	ctx.pointer_position([80.0, 60.0]);
	let clip = Rect::new([0.0, 0.0], [200.0, 120.0]);

	let submit = |ctx: &mut Context| -> (f32, f32, usize) {
		let mut avail_w = 0.0;
		let mut first_row_y = 0.0;
		let mut frame = ctx.frame(DISPLAY, clip);
		frame.with_child("##outliner_list", [200.0, 120.0], |frame| {
			avail_w = frame.content_region_avail()[0];
			let flags = TableFlags::ROW_BG.or(TableFlags::SIZING_STRETCH_PROP);
			frame.with_table("##tbl", 2, flags, [avail_w, 0.0], &font, |frame| {
				frame.table_setup_column(0, "Name", TableColumnFlags::WIDTH_STRETCH, 1.0);
				frame.table_setup_column(1, "Vis", TableColumnFlags::WIDTH_FIXED, 20.0);
				for i in 0..20 {
					frame.table_next_row(21.0, &font);
					frame.table_next_column();
					let r = frame.item_rect([frame.content_region_avail()[0].max(1.0), 21.0]);
					if i == 0 {
						first_row_y = r.min[1];
					}
					frame.table_next_column();
				}
			});
		});
		let (_, draw) = frame.finish();
		let sb_grab_verts = draw
			.vertices
			.iter()
			.filter(|v| v.color == sb.grab || v.color == sb.grab_hovered || v.color == sb.grab_active)
			.count();
		(avail_w, first_row_y, sb_grab_verts)
	};

	// Frame 1 measures full 20-row table height (> 120px).
	let (w1, y1, _) = submit(&mut ctx);
	assert!((w1 - 200.0).abs() < 1.0);
	// Frame 2 must activate the vertical scrollbar and shrink avail_w by 11px.
	let (w2, y2, sb_verts) = submit(&mut ctx);
	assert!(
		(w2 - 189.0).abs() < 1.0,
		"vertical scrollbar must reserve 11px gutter (avail_w={w2})"
	);
	assert!(
		sb_verts >= 4,
		"overflowing child table must render vertical scrollbar grab (verts={sb_verts})"
	);
	assert!((y2 - y1).abs() < 1.0);

	// Wheel scroll inside the child table must advance scroll offset and move row 0 upward.
	assert!(ctx.mouse_wheel([0.0, -2.0]));
	let (_, y3, _) = submit(&mut ctx);
	assert!(
		y3 < y2 - 20.0,
		"wheel scroll inside table child must scroll content (y2={y2}, y3={y3})"
	);
}

#[test]
fn table_column_resize_drags_and_double_click_resets_width() {
	let mut ctx = Context::new("TableResize");
	let font = test_font();
	let flags = TableFlags::RESIZABLE
		.or(TableFlags::BORDERS_INNER_V)
		.or(TableFlags::SIZING_STRETCH_PROP);
	let run = |ctx: &mut Context| -> (f32, f32, f32, MouseCursor) {
		let mut widths = [0.0; 3];
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.with_table("##resize_tbl", 3, flags, [300.0, 0.0], &font, |frame| {
			frame.table_setup_column_ex(0, "Name", TableColumnFlags::WIDTH_STRETCH, 1.0, 0);
			frame.table_setup_column_ex(1, "Type", TableColumnFlags::WIDTH_FIXED, 60.0, 1);
			frame.table_setup_column_ex(
				2,
				"Vis",
				TableColumnFlags::WIDTH_FIXED.or(TableColumnFlags::NO_RESIZE),
				24.0,
				2,
			);
			frame.table_headers_row(&font, 12.0);
			frame.table_next_row(20.0, &font);
			frame.table_next_column();
			widths[0] = frame.table_column_width(0);
			widths[1] = frame.table_column_width(1);
			widths[2] = frame.table_column_width(2);
		});
		let cur = frame.mouse_cursor();
		let _ = frame.finish();
		(widths[0], widths[1], widths[2], cur)
	};

	// Frame 1: initial widths are 216, 60, 24.
	let (w0, w1, w2, _) = run(&mut ctx);
	assert!((w0 - 216.0).abs() < 1.0);
	assert!((w1 - 60.0).abs() < 1.0);
	assert!((w2 - 24.0).abs() < 1.0);

	// Hover the border between col 0 and col 1 (x = 216) -> ResizeEW cursor.
	ctx.pointer_position([216.0, 10.0]);
	let (_, _, _, cur) = run(&mut ctx);
	assert_eq!(cur, MouseCursor::ResizeEW);

	// Press and drag left by 30px -> col 0 shrinks to ~186, col 1 widens to ~90, col 2 stays 24.
	ctx.left_button(true);
	let _ = run(&mut ctx);
	ctx.pointer_position([186.0, 10.0]);
	let (dw0, dw1, dw2, cur) = run(&mut ctx);
	assert_eq!(cur, MouseCursor::ResizeEW);
	assert!((dw0 - 186.0).abs() <= 1.0, "dw0={dw0}");
	assert!((dw1 - 90.0).abs() <= 1.0, "dw1={dw1}");
	assert!((dw2 - 24.0).abs() <= 1.0, "dw2={dw2}");

	// Release, then double-click the resized border (x = 186) -> resets to defaults.
	ctx.left_button(false);
	let _ = run(&mut ctx);
	ctx.pointer_position([186.0, 10.0]);
	ctx.mouse_button_clicks(MouseButton::Left, true, Some(2));
	let (rw0, rw1, rw2, _) = run(&mut ctx);
	assert!((rw0 - 216.0).abs() <= 1.0, "rw0={rw0}");
	assert!((rw1 - 60.0).abs() <= 1.0, "rw1={rw1}");
	assert!((rw2 - 24.0).abs() <= 1.0, "rw2={rw2}");
}

#[test]
fn table_sorting_tristate_multi_and_default_sort_match_donor() {
	let mut ctx = Context::new("TableSort");
	let font = test_font();
	let flags = TableFlags::SORTABLE
		.or(TableFlags::SORT_TRISTATE)
		.or(TableFlags::SORT_MULTI);
	let run = |ctx: &mut Context, clear_dirty: bool| {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let mut specs = None;
		frame.with_table("##sort_tbl", 3, flags, [300.0, 0.0], &font, |frame| {
			frame.table_setup_column_ex(0, "Name", TableColumnFlags::WIDTH_STRETCH, 1.0, 10);
			frame.table_setup_column_ex(1, "Type", TableColumnFlags::WIDTH_FIXED, 80.0, 20);
			frame.table_setup_column_ex(
				2,
				"Vis",
				TableColumnFlags::WIDTH_FIXED.or(TableColumnFlags::NO_SORT),
				30.0,
				30,
			);
			frame.table_headers_row(&font, 12.0);
			specs = frame.table_sort_specs();
			if clear_dirty {
				frame.table_clear_sort_specs_dirty();
			}
		});
		let _ = frame.finish();
		specs.expect("sortable table returns specs")
	};

	// Frame 1: SortTristate starts unsorted with dirty=true.
	let s0 = run(&mut ctx, true);
	assert!(s0.specs.is_empty());
	assert!(s0.specs_dirty);
	let s0_clean = run(&mut ctx, false);
	assert!(!s0_clean.specs_dirty);

	// Hover col 0 ("Name") first (AllowOverlap gates on hovered_prev, matching donor), then click -> Ascending.
	ctx.pointer_position([40.0, 8.0]);
	let _ = run(&mut ctx, false);
	ctx.left_button(true);
	let _ = run(&mut ctx, false);
	ctx.left_button(false);
	let s1 = run(&mut ctx, true);
	assert!(s1.specs_dirty);
	assert_eq!(s1.specs.len(), 1);
	assert_eq!(s1.specs[0].column_index, 0);
	assert_eq!(s1.specs[0].column_user_id, 10);
	assert_eq!(s1.specs[0].sort_direction, SortDirection::Ascending);

	// Click column 0 again -> Descending.
	ctx.left_button(true);
	let _ = run(&mut ctx, false);
	ctx.left_button(false);
	let s2 = run(&mut ctx, true);
	assert_eq!(s2.specs.len(), 1);
	assert_eq!(s2.specs[0].sort_direction, SortDirection::Descending);

	// Hover col 1 ("Type"), then Shift+click -> multi-sort [(0 Desc), (1 Asc)].
	ctx.pointer_position([220.0, 8.0]);
	ctx.key_event(Key::LeftShift, true);
	let _ = run(&mut ctx, false);
	ctx.left_button(true);
	let _ = run(&mut ctx, false);
	ctx.left_button(false);
	let s3 = run(&mut ctx, true);
	assert_eq!(s3.specs.len(), 2);
	assert_eq!(s3.specs[0].column_index, 0);
	assert_eq!(s3.specs[0].sort_order, 0);
	assert_eq!(s3.specs[0].sort_direction, SortDirection::Descending);
	assert_eq!(s3.specs[1].column_index, 1);
	assert_eq!(s3.specs[1].sort_order, 1);
	assert_eq!(s3.specs[1].column_user_id, 20);
	assert_eq!(s3.specs[1].sort_direction, SortDirection::Ascending);
	// Hover col 0, release Shift, then click without Shift -> cycles Descending -> None (unsorted).
	ctx.pointer_position([40.0, 8.0]);
	ctx.key_event(Key::LeftShift, false);
	let _ = run(&mut ctx, false);
	ctx.left_button(true);
	let _ = run(&mut ctx, false);
	ctx.left_button(false);
	let s4 = run(&mut ctx, true);
	assert!(s4.specs.is_empty());

	// Non-tristate table defaults to DEFAULT_SORT column automatically.
	let mut ctx2 = Context::new("TableDefaultSort");
	let mut frame = ctx2.frame(DISPLAY, CLIP);
	let mut def_specs = None;
	frame.with_table(
		"##def_sort",
		2,
		TableFlags::SORTABLE,
		[200.0, 0.0],
		&font,
		|frame| {
			frame.table_setup_column_ex(0, "A", TableColumnFlags::WIDTH_STRETCH, 1.0, 1);
			frame.table_setup_column_ex(
				1,
				"B",
				TableColumnFlags::WIDTH_STRETCH
					.or(TableColumnFlags::DEFAULT_SORT)
					.or(TableColumnFlags::PREFER_SORT_DESCENDING),
				1.0,
				2,
			);
			frame.table_headers_row(&font, 12.0);
			def_specs = frame.table_sort_specs();
		},
	);
	let _ = frame.finish();
	let def_specs = def_specs.unwrap();
	assert_eq!(def_specs.specs.len(), 1);
	assert_eq!(def_specs.specs[0].column_index, 1);
	assert_eq!(def_specs.specs[0].sort_direction, SortDirection::Descending);
}

#[test]
fn table_scroll_freeze_and_list_clipper_virtualize_rows_and_pin_header() {
	let mut ctx = Context::new("FreezeAndClipper");
	let font = test_font();
	let clip = Rect::new([0.0, 0.0], [240.0, 120.0]);
	ctx.pointer_position([80.0, 60.0]);

	let run = |ctx: &mut Context, include_idx: Option<usize>| -> (Vec<usize>, f32, usize, usize) {
		let mut yielded = Vec::new();
		let mut first_body_clip_y = 0.0;
		let mut frame = ctx.frame(DISPLAY, clip);
		frame.with_child("##scroll_tbl", [240.0, 120.0], |frame| {
			let avail_w = frame.content_region_avail()[0];
			frame.with_table(
				"##big_tbl",
				2,
				TableFlags::ROW_BG.or(TableFlags::BORDERS_INNER_V),
				[avail_w, 0.0],
				&font,
				|frame| {
					frame.table_setup_column(0, "Item", TableColumnFlags::WIDTH_STRETCH, 1.0);
					frame.table_setup_column(1, "Idx", TableColumnFlags::WIDTH_FIXED, 50.0);
					frame.table_setup_scroll_freeze(0, 1);
					frame.table_headers_row(&font, 12.0);

					let mut clipper = ListClipper::new(500, 20.0);
					if let Some(idx) = include_idx {
						clipper.include_item(idx);
					}
					while let Some(range) = clipper.step(frame) {
						for row in range {
							yielded.push(row);
							frame.table_next_row(20.0, &font);
							frame.table_next_column();
							if first_body_clip_y == 0.0 {
								first_body_clip_y = frame.clip().min[1];
							}
							let r = frame.item_rect([frame.content_region_avail()[0].max(1.0), 20.0]);
							frame.label_ellipsis(&format!("row_{row}"), &font, 12.0, r, [0.0, 0.5], u32::MAX);
							frame.table_next_column();
						}
					}
				},
			);
		});
		let (_, draw) = frame.finish();
		// Header bg color is Style::dark_modern().colors.table_header_bg.
		let hdr_col = Style::dark_modern().colors.table_header_bg;
		let hdr_pos = draw
			.vertices
			.iter()
			.position(|v| v.color == hdr_col)
			.unwrap_or(0);
		let hdr_min_y = draw
			.vertices
			.iter()
			.filter(|v| v.color == hdr_col)
			.map(|v| v.position[1])
			.fold(f32::MAX, f32::min);
		(
			yielded,
			first_body_clip_y,
			hdr_pos,
			hdr_min_y.round() as usize,
		)
	};

	// Frame 1 measures full 500-row table height; Frame 2 publishes scroll_max.
	let (y1, body_clip_y, _, hdr_y1) = run(&mut ctx, Some(400));
	assert!(
		y1.len() < 15,
		"clipper must skip off-screen rows (got {})",
		y1.len()
	);
	assert!(y1.contains(&0));
	assert!(y1.contains(&400));
	assert!(
		body_clip_y >= 16.0,
		"body rows clipped below frozen header (y={body_clip_y})"
	);
	assert_eq!(hdr_y1, 0);
	let _ = run(&mut ctx, None);

	// Scroll down: yielded start advances past row 0, yet frozen header remains pinned at y=0
	// and renders in a later channel (after body vertices).
	assert!(ctx.mouse_wheel([0.0, -5.0]));
	let (y2, body_clip_y2, hdr_pos, hdr_y2) = run(&mut ctx, None);
	assert!(
		y2[0] > 0,
		"scrolling down must advance clipped start (got {:?})",
		y2
	);
	assert_eq!(
		hdr_y2, 0,
		"frozen header must stay pinned at top after scrolling"
	);
	assert!(
		hdr_pos > 0,
		"frozen header channel must merge after body channel"
	);
	assert!(body_clip_y2 >= 16.0);
}

#[test]
fn drag_drop_source_preview_smallest_target_and_delivery() {
	let mut ctx = Context::new("DragDrop");
	let font = test_font();
	let outer_rect = Rect::new([0.0, 30.0], [200.0, 90.0]);
	let run = |ctx: &mut Context| -> (bool, bool, bool, Option<usize>, bool) {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let mut source_active = false;
		let mut preview = false;
		let mut delivered = None;
		let mut outer_accepted = false;

		let _ = frame.selectable(
			"RowA##a",
			false,
			SelectableFlags::NONE,
			[160.0, 22.0],
			&font,
			12.0,
		);
		if frame.with_drag_drop_source(DragDropFlags::NONE, &font, |frame| {
			frame.set_drag_drop_payload("OUTLINER_NODE", &42u64.to_le_bytes());
			let r = frame.item_rect([60.0, 14.0]);
			frame.label("RowA", &font, 12.0, r, [0.0, 0.5], u32::MAX);
		}) {
			source_active = true;
		}

		frame.set_cursor([10.0, 40.0]);
		let _ = frame.selectable(
			"RowB##b",
			false,
			SelectableFlags::NONE,
			[160.0, 22.0],
			&font,
			12.0,
		);
		frame.with_drag_drop_target(|frame| {
			if let Some(p) = frame.accept_drag_drop_payload(
				Some("OUTLINER_NODE"),
				DragDropFlags::ACCEPT_BEFORE_DELIVERY,
				&font,
			) {
				preview = p.is_preview();
				if p.is_delivery() {
					delivered = p.as_usize();
				}
			}
		});

		// Larger enclosing custom target must lose to RowB's smaller bounding box.
		let outer_id = frame.id("OuterDrop");
		frame.with_drag_drop_target_custom(outer_rect, outer_id, |frame| {
			if frame
				.accept_drag_drop_payload(
					Some("OUTLINER_NODE"),
					DragDropFlags::ACCEPT_BEFORE_DELIVERY,
					&font,
				)
				.is_some()
			{
				outer_accepted = true;
			}
		});

		let still_active = frame.is_drag_drop_active();
		let _ = frame.finish();
		(
			source_active,
			preview,
			outer_accepted,
			delivered,
			still_active,
		)
	};

	// Frame 1: press on RowA (y=10). Drag hasn't crossed threshold yet.
	ctx.pointer_position([40.0, 10.0]);
	ctx.left_button(true);
	let (src, prev, outer, deliv, active) = run(&mut ctx);
	assert!(!src && !prev && !outer && deliv.is_none() && !active);

	// Frame 2: drag down onto RowB (y=50). Source activates; RowB registers as target.
	ctx.pointer_position([40.0, 50.0]);
	let (src, prev, outer, deliv, active) = run(&mut ctx);
	assert!(src && active && !outer && deliv.is_none());
	assert!(!prev, "first frame over target registers accept_id_curr");

	// Frame 3: still hovering RowB -> preview is true, larger outer target rejected.
	let (src, prev, outer, deliv, active) = run(&mut ctx);
	assert!(src && prev && !outer && deliv.is_none() && active);

	// Frame 4: release mouse over RowB -> delivery fires with payload 42 and drag clears.
	ctx.left_button(false);
	let (_, _, _, deliv, active) = run(&mut ctx);
	assert_eq!(deliv, Some(42));
	assert!(!active, "drag-drop must clear immediately upon delivery");
}

#[test]
fn popup_context_rect_and_clipboard_round_trip() {
	let mut ctx = Context::new("PropCtx");
	let font = test_font();
	let row = Rect::new([10.0, 10.0], [180.0, 32.0]);

	// Right-click inside row rect opens context popup.
	ctx.pointer_position([40.0, 20.0]);
	ctx.mouse_button(MouseButton::Right, true);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let open = frame
			.with_popup_context_rect("##row_ctx", row, [120.0, 50.0], &font, |_| true)
			.is_some();
		assert!(!open);
		let _ = frame.finish();
	}
	ctx.mouse_button(MouseButton::Right, false);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let mut copied = false;
		let open = frame
			.with_popup_context_rect("##row_ctx", row, [120.0, 50.0], &font, |frame| {
				frame.set_clipboard_text("1.250000".to_owned());
				copied = true;
			})
			.is_some();
		assert!(open && copied);
		frame.request_clipboard_read();
		let _ = frame.finish();
	}
	assert_eq!(ctx.take_clipboard_write().as_deref(), Some("1.250000"));
	assert!(ctx.take_clipboard_read());
	assert!(!ctx.take_clipboard_read());
	ctx.provide_clipboard("3.5, 4.5, 5.5".to_owned());
	{
		let frame = ctx.frame(DISPLAY, CLIP);
		assert_eq!(frame.clipboard_text(), "3.5, 4.5, 5.5");
	}
}

#[test]
fn dock_builder_split_central_node_and_ini_round_trip() {
	let mut ctx = Context::new("DockHost");
	let font = test_font();
	let root_id = ctx.dock_builder_add_node(0x1000, DockNodeFlags::DOCK_SPACE);
	ctx.dock_builder_set_node_pos(root_id, [0.0, 0.0]);
	ctx.dock_builder_set_node_size(root_id, [400.0, 300.0]);

	// Split Right 25% for inspector side, then split inspector side Down 60% for Properties.
	let (right_id, central_id) = ctx
		.dock_builder_split_node(root_id, Dir::Right, 0.25)
		.expect("horizontal split");
	let (props_id, outliner_id) = ctx
		.dock_builder_split_node(right_id, Dir::Down, 0.60)
		.expect("vertical split");

	ctx.dock_builder_dock_window("Viewport", central_id);
	ctx.dock_builder_dock_window("Outliner", outliner_id);
	ctx.dock_builder_dock_window("Properties", props_id);
	ctx.dock_builder_finish(root_id);

	assert_eq!(
		ctx.dock_builder_get_central_node(root_id).map(|n| n.id),
		Some(central_id)
	);

	// Frame 1 at 400x300: all 3 windows render into non-overlapping content rects.
	let (vp1, out1, prop1) = {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.dock_space(root_id, CLIP, DockNodeFlags::NONE, &font, 13.0);
		let mut drew = [false; 3];
		drew[0] = frame.with_docked_window("Viewport", &font, |_, _| {});
		drew[1] = frame.with_docked_window("Outliner", &font, |_, _| {});
		drew[2] = frame.with_docked_window("Properties", &font, |_, _| {});
		assert_eq!(drew, [true, true, true]);
		let vp = frame.dock_window_rect("Viewport").unwrap();
		let out = frame.dock_window_rect("Outliner").unwrap();
		let prop = frame.dock_window_rect("Properties").unwrap();
		let _ = frame.finish();
		(vp, out, prop)
	};
	assert!(vp1.width() > 280.0 && out1.width() >= 90.0 && out1.width() <= 110.0);
	assert!(vp1.max[0] < out1.min[0]);
	assert!(out1.max[1] < prop1.min[1]);

	// Resize host to 600x300: CentralNode ("Viewport") absorbs the extra 200px while
	// non-central right column retains its ~100px SizeRef (donor imgui.cpp:20712).
	let wide_display = Display {
		origin: [0.0; 2],
		size: [600.0, 300.0],
		framebuffer_scale: [1.0; 2],
	};
	let wide_clip = Rect::new([0.0, 0.0], [600.0, 300.0]);
	let (vp2, out2) = {
		let mut frame = ctx.frame(wide_display, wide_clip);
		frame.dock_space(root_id, wide_clip, DockNodeFlags::NONE, &font, 13.0);
		let vp = frame.dock_window_rect("Viewport").unwrap();
		let out = frame.dock_window_rect("Outliner").unwrap();
		let _ = frame.finish();
		(vp, out)
	};
	assert!(
		(out2.width() - out1.width()).abs() <= 2.0,
		"out1={} out2={}",
		out1.width(),
		out2.width()
	);
	assert!(
		vp2.width() > vp1.width() + 190.0,
		"vp1={} vp2={}",
		vp1.width(),
		vp2.width()
	);

	// Round-trip through Dear ImGui [Docking][Data] + [Window][Name] .ini format.
	let ini = ctx.save_dock_settings_to_ini();
	assert!(ini.contains("[Docking][Data]"));
	assert!(ini.contains("DockSpace"));
	assert!(ini.contains("CentralNode=1"));
	assert!(ini.contains("Split=X"));
	assert!(ini.contains("Split=Y"));
	assert!(ini.contains("[Window][Viewport]"));

	let mut ctx2 = Context::new("DockHostReloaded");
	assert!(ctx2.load_dock_settings_from_ini(&ini));
	assert_eq!(
		ctx2.dock_builder_get_central_node(root_id).map(|n| n.id),
		Some(central_id)
	);
	let mut frame2 = ctx2.frame(wide_display, wide_clip);
	frame2.dock_space(root_id, wide_clip, DockNodeFlags::NONE, &font, 13.0);
	let vp_reloaded = frame2.dock_window_rect("Viewport").unwrap();
	let out_reloaded = frame2.dock_window_rect("Outliner").unwrap();
	let prop_reloaded = frame2.dock_window_rect("Properties").unwrap();
	let _ = frame2.finish();
	assert!((vp_reloaded.width() - vp2.width()).abs() <= 1.0);
	assert!((out_reloaded.width() - out2.width()).abs() <= 1.0);
	assert!(prop_reloaded.height() > out_reloaded.height());
}

#[test]
fn dock_space_interactive_splitter_tab_drag_split_merge_and_collapse() {
	let mut ctx = Context::new("DockInteract");
	let font = test_font();
	let root_id = ctx.dock_builder_add_node(0x2000, DockNodeFlags::DOCK_SPACE);
	ctx.dock_builder_set_node_size(root_id, [400.0, 300.0]);
	let (right_id, left_id) = ctx
		.dock_builder_split_node(root_id, Dir::Right, 0.50)
		.expect("split");
	ctx.dock_builder_dock_window("Viewport", left_id);
	ctx.dock_builder_dock_window("Outliner", right_id);
	ctx.dock_builder_dock_window("Inspector", right_id);
	ctx.dock_builder_finish(root_id);

	let step = |ctx: &mut Context| -> (Rect, Rect, MouseCursor, bool) {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.dock_space(root_id, CLIP, DockNodeFlags::NONE, &font, 13.0);
		let vp = frame.dock_window_rect("Viewport").unwrap();
		let out = frame.dock_window_rect("Outliner").unwrap();
		let cur = frame.mouse_cursor();
		let (_, draw) = frame.finish();
		let has_preview = draw
			.vertices
			.iter()
			.any(|v| v.color == Style::dark_modern().colors.docking_preview);
		(vp, out, cur, has_preview)
	};

	// Frame 1: initial 50/50 split (~198px each).
	let (vp0, out0, _, _) = step(&mut ctx);
	assert!((vp0.width() - 198.0).abs() <= 2.0);
	assert!((out0.width() - 198.0).abs() <= 2.0);

	// 1. Drag vertical splitter left by 40px -> Viewport shrinks, right pane widens.
	ctx.pointer_position([200.0, 150.0]);
	let (_, _, cur, _) = step(&mut ctx);
	assert_eq!(cur, MouseCursor::ResizeEW);
	ctx.left_button(true);
	let _ = step(&mut ctx);
	ctx.pointer_position([160.0, 150.0]);
	let (vp1, out1, _, _) = step(&mut ctx);
	assert!((vp1.width() - 158.0).abs() <= 3.0, "vp1={}", vp1.width());
	assert!(out1.width() > 230.0, "out1={}", out1.width());
	ctx.left_button(false);
	let _ = step(&mut ctx);

	// 2. Drag "Inspector" tab (second tab in right pane) onto bottom edge of Viewport -> splits Viewport vertically.
	let right_x = out1.min[0];
	ctx.pointer_position([right_x + 120.0, 12.0]);
	let _ = step(&mut ctx);
	ctx.left_button(true);
	let _ = step(&mut ctx);
	// Move onto bottom quarter of Viewport (x=80, y=280) -> preview overlay appears.
	ctx.pointer_position([80.0, 280.0]);
	let (_, _, _, has_preview) = step(&mut ctx);
	assert!(ctx.is_dock_dragging());
	assert!(
		has_preview,
		"cross-pane drag must render docking preview overlay"
	);
	ctx.left_button(false);
	let _ = step(&mut ctx);

	let (vp_after_split, insp_after_split) = {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.dock_space(root_id, CLIP, DockNodeFlags::NONE, &font, 13.0);
		let vp = frame.dock_window_rect("Viewport").unwrap();
		let insp = frame.dock_window_rect("Inspector").unwrap();
		let _ = frame.finish();
		(vp, insp)
	};
	assert!(
		vp_after_split.max[1] < insp_after_split.min[1],
		"Inspector must dock below Viewport (vp={vp_after_split:?}, insp={insp_after_split:?})"
	);

	// 3. Drag "Inspector" tab onto center of "Outliner" -> merges back & collapses empty vertical split.
	ctx.pointer_position([
		insp_after_split.min[0] + 30.0,
		insp_after_split.min[1] - 12.0,
	]);
	let _ = step(&mut ctx);
	ctx.left_button(true);
	let _ = step(&mut ctx);
	ctx.pointer_position([out1.center()[0], out1.center()[1]]);
	let _ = step(&mut ctx);
	ctx.left_button(false);
	let _ = step(&mut ctx);

	let (vp_collapsed, out_merged, insp_merged) = {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.dock_space(root_id, CLIP, DockNodeFlags::NONE, &font, 13.0);
		let vp = frame.dock_window_rect("Viewport").unwrap();
		let out = frame.dock_window_rect("Outliner").unwrap();
		let insp = frame.dock_window_rect("Inspector").unwrap();
		let _ = frame.finish();
		(vp, out, insp)
	};
	assert!(
		vp_collapsed.height() > 250.0,
		"collapsing emptied split must restore Viewport height (h={})",
		vp_collapsed.height()
	);
	assert_eq!(out_merged.min, insp_merged.min);
	assert_eq!(out_merged.max, insp_merged.max);
}

#[test]
fn dock_space_respects_auto_hide_tab_bar_and_no_resize() {
	let mut ctx = Context::new("DockFlags");
	let font = test_font();
	let root_id = ctx.dock_builder_add_node(
		0x3000,
		DockNodeFlags::DOCK_SPACE
			.or(DockNodeFlags::AUTO_HIDE_TAB_BAR)
			.or(DockNodeFlags::NO_RESIZE),
	);
	ctx.dock_builder_set_node_size(root_id, [400.0, 300.0]);
	ctx.dock_builder_dock_window("Solo", root_id);
	ctx.dock_builder_finish(root_id);

	// Single window with AUTO_HIDE_TAB_BAR -> content_rect spans full top (no tab bar).
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.dock_space(
			root_id,
			CLIP,
			DockNodeFlags::AUTO_HIDE_TAB_BAR.or(DockNodeFlags::NO_RESIZE),
			&font,
			13.0,
		);
		let r = frame.dock_window_rect("Solo").unwrap();
		assert_eq!(r.min[1], 0.0);
		let _ = frame.finish();
	}

	// Adding a second window reveals the tab bar (content_rect.min[1] > 0).
	ctx.dock_builder_dock_window("Second", root_id);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.dock_space(
			root_id,
			CLIP,
			DockNodeFlags::AUTO_HIDE_TAB_BAR.or(DockNodeFlags::NO_RESIZE),
			&font,
			13.0,
		);
		let r = frame.dock_window_rect("Solo").unwrap();
		assert!(r.min[1] >= 20.0);
		let _ = frame.finish();
	}
}

#[test]
fn input_text_multiline_edits_navigates_lines_selects_scrolls_and_cancels() {
	let mut ctx = Context::new("MultiEdit");
	let font = test_font();
	let style = TextFieldStyle {
		size: 12.0,
		padding: [4.0, 4.0],
		background: 0xff22_2222,
		text: 0xffff_ffff,
		hint: 0xff80_8080,
		selection: 0x8833_77cc,
		auto_select_all: false,
	};
	let mut text = String::from("abcde\nfghij");
	let step = |ctx: &mut Context, val: &mut String| -> bool {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let changed = frame.input_text_multiline("##notes", val, [200.0, 52.0], &font, &style);
		let _ = frame.finish();
		changed
	};

	// Click inside field to focus and place caret at end of line 0.
	ctx.pointer_position([120.0, 10.0]);
	ctx.left_button(true);
	step(&mut ctx, &mut text);
	ctx.left_button(false);
	step(&mut ctx, &mut text);

	// Enter inserts a newline; typing adds on the new line.
	ctx.key_event(Key::Enter, true);
	step(&mut ctx, &mut text);
	ctx.key_event(Key::Enter, false);
	step(&mut ctx, &mut text);
	ctx.text_event("XY");
	assert!(step(&mut ctx, &mut text));
	assert_eq!(text, "abcde\nXY\nfghij");

	// UpArrow moves up to line 0 keeping X; Home jumps to start of line 0; type '!'.
	ctx.key_event(Key::UpArrow, true);
	step(&mut ctx, &mut text);
	ctx.key_event(Key::UpArrow, false);
	step(&mut ctx, &mut text);
	ctx.key_event(Key::Home, true);
	step(&mut ctx, &mut text);
	ctx.key_event(Key::Home, false);
	step(&mut ctx, &mut text);
	ctx.text_event("!");
	assert!(step(&mut ctx, &mut text));
	assert_eq!(text, "!abcde\nXY\nfghij");

	// Ctrl+End jumps to document end; Paste preserves embedded newlines.
	ctx.key_event(Key::LeftCtrl, true);
	ctx.key_event(Key::End, true);
	step(&mut ctx, &mut text);
	ctx.key_event(Key::End, false);
	ctx.key_event(Key::LeftCtrl, false);
	step(&mut ctx, &mut text);
	ctx.paste(String::from("\nL4\nL5\nL6\nL7"));
	assert!(step(&mut ctx, &mut text));
	assert!(text.ends_with("\nL4\nL5\nL6\nL7"));

	// Mouse wheel scrolls inside multiline box without crashing.
	ctx.pointer_position([60.0, 24.0]);
	ctx.mouse_wheel([0.0, -2.0]);
	step(&mut ctx, &mut text);

	// Ctrl+Enter commits and deactivates; re-focusing and pressing Escape reverts to snapshot.
	let committed = text.clone();
	ctx.key_event(Key::LeftCtrl, true);
	ctx.key_event(Key::Enter, true);
	step(&mut ctx, &mut text);
	ctx.key_event(Key::Enter, false);
	ctx.key_event(Key::LeftCtrl, false);
	step(&mut ctx, &mut text);
	assert_eq!(text, committed);

	ctx.pointer_position([20.0, 10.0]);
	ctx.left_button(true);
	step(&mut ctx, &mut text);
	ctx.left_button(false);
	step(&mut ctx, &mut text);
	ctx.text_event("TEMP");
	step(&mut ctx, &mut text);
	assert_ne!(text, committed);
	ctx.key_event(Key::Escape, true);
	step(&mut ctx, &mut text);
	ctx.key_event(Key::Escape, false);
	assert_eq!(text, committed);
}

#[test]
fn floating_windows_z_order_occlusion_focus_drag_collapse_resize_and_focus_scope() {
	let mut ctx = Context::new("MultiWin");
	let font = test_font();
	let mut open_front = true;
	let mut back_clicks = 0u32;
	let mut front_clicks = 0u32;

	let run = |ctx: &mut Context,
	           open_front: &mut bool,
	           back_clicks: &mut u32,
	           front_clicks: &mut u32|
	 -> ([f32; 2], [f32; 2], bool, bool, bool, bool) {
		let mut back_pos = [0.0; 2];
		let mut back_size = [0.0; 2];
		let mut back_focused = false;
		let mut front_focused = false;
		let mut scope_route = false;

		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.set_next_window_pos([20.0, 20.0], Cond::Once);
		frame.set_next_window_size([180.0, 140.0], Cond::Once);
		frame.with_window("Back", None, WindowFlags::NONE, &font, 13.0, |frame| {
			back_pos = frame.window_pos();
			back_size = frame.window_size();
			back_focused = frame.is_window_focused();
			let my_scope = frame.current_focus_scope();
			scope_route = frame.is_in_nav_focus_route(my_scope);
			if frame.button_sized("BackBtn", [120.0, 24.0], font.white, [0xff33_3333; 3]) {
				*back_clicks += 1;
			}
		});

		frame.set_next_window_pos([80.0, 20.0], Cond::Once);
		frame.set_next_window_size([180.0, 140.0], Cond::Once);
		let front_body = frame.with_window(
			"Front",
			Some(open_front),
			WindowFlags::NONE,
			&font,
			13.0,
			|frame| {
				front_focused = frame.is_window_focused();
				if frame.button_sized("FrontBtn", [120.0, 24.0], font.white, [0xff33_3333; 3]) {
					*front_clicks += 1;
				}
			},
		);
		let _ = frame.finish();
		(
			back_pos,
			back_size,
			back_focused,
			front_focused,
			front_body,
			scope_route,
		)
	};

	// Frame 1 creates both windows; by Frame 2 Front is focused on top.
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	let (bp0, bs0, bf0, ff0, fbody0, _) = run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	assert_eq!(bp0, [20.0, 20.0]);
	assert_eq!(bs0, [180.0, 140.0]);
	assert!(!bf0 && ff0 && fbody0);

	// Clicking in the overlap area (x=110, y=58) hits FrontBtn, NOT BackBtn.
	ctx.pointer_position([110.0, 58.0]);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	ctx.left_button(true);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	ctx.left_button(false);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	assert_eq!(front_clicks, 1);
	assert_eq!(back_clicks, 0);

	// Clicking in exposed area of Back (x=40, y=58) brings Back to front & activates BackBtn.
	ctx.pointer_position([40.0, 58.0]);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	ctx.left_button(true);
	let (_, _, bf1, ff1, _, route1) = run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	assert!(bf1 && !ff1 && route1);
	ctx.left_button(false);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	assert_eq!(back_clicks, 1);

	// Drag Back title bar right by 30px and down by 10px.
	ctx.pointer_position([110.0, 30.0]);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	ctx.left_button(true);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	ctx.pointer_position([140.0, 40.0]);
	let (bp2, _, _, _, _, _) = run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	ctx.left_button(false);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	assert_eq!(bp2, [50.0, 30.0]);

	// Drag Back bottom-right resize grip (+20, +15).
	ctx.pointer_position([50.0 + 180.0 - 4.0, 30.0 + 140.0 - 4.0]);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	ctx.left_button(true);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	ctx.pointer_position([50.0 + 200.0 - 4.0, 30.0 + 155.0 - 4.0]);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	ctx.left_button(false);
	let (_, bs3, _, _, _, _) = run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	assert_eq!(bs3, [200.0, 155.0]);

	// Click Front close button (top-right of Front titlebar at x=80+180-10=250, y=30).
	ctx.pointer_position([250.0, 30.0]);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	ctx.left_button(true);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	ctx.left_button(false);
	run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	assert!(!open_front);
	let (_, _, _, _, fbody_closed, _) = run(
		&mut ctx,
		&mut open_front,
		&mut back_clicks,
		&mut front_clicks,
	);
	assert!(!fbody_closed);
}

#[test]
fn popup_menu_vertical_nav_wraps_around_top_and_bottom() {
	let mut ctx = Context::new("PopupNavWrap");
	ctx.set_nav_keyboard(true);
	let font = test_font();

	let run = |ctx: &mut Context, open_now: bool| -> [bool; 3] {
		let mut focused = [false; 3];
		let mut frame = ctx.frame(DISPLAY, CLIP);
		if open_now {
			frame.open_popup_anchored("wrap_menu", Rect::new([10.0, 10.0], [10.0, 10.0]));
		}
		frame.with_popup("wrap_menu", [140.0, 0.0], &font, |frame| {
			frame.menu_item("First", "", false, true, &font, 13.0);
			focused[0] = frame.is_item_focused();
			frame.menu_item("Second", "", false, true, &font, 13.0);
			focused[1] = frame.is_item_focused();
			frame.menu_item("Third", "", false, true, &font, 13.0);
			focused[2] = frame.is_item_focused();
		});
		let _ = frame.finish();
		focused
	};

	// Open popup & let NavInit focus "First".
	run(&mut ctx, true);
	assert_eq!(run(&mut ctx, false), [true, false, false]);

	// UpArrow from "First" wraps around to "Third".
	ctx.key_event(Key::UpArrow, true);
	run(&mut ctx, false);
	ctx.key_event(Key::UpArrow, false);
	assert_eq!(run(&mut ctx, false), [false, false, true]);

	// DownArrow from "Third" wraps around back to "First".
	ctx.key_event(Key::DownArrow, true);
	run(&mut ctx, false);
	ctx.key_event(Key::DownArrow, false);
	assert_eq!(run(&mut ctx, false), [true, false, false]);
}

#[test]
fn table_reorder_hide_and_context_menu_match_donor() {
	let mut ctx = Context::new("TableReorderHide");
	let font = test_font();
	let flags = TableFlags::REORDERABLE
		.or(TableFlags::HIDEABLE)
		.or(TableFlags::RESIZABLE)
		.or(TableFlags::CONTEXT_MENU_IN_BODY)
		.or(TableFlags::BORDERS_INNER_V);

	let run = |ctx: &mut Context, enable_kind: Option<bool>, try_hide_size: bool| {
		let mut frame = ctx.frame(DISPLAY, CLIP);
		let mut enabled = [false; 3];
		let mut order = Vec::new();
		let mut visible_cells = [false; 3];
		frame.with_table("##reord_tbl", 3, flags, [300.0, 0.0], &font, |frame| {
			frame.table_setup_column(0, "Name", TableColumnFlags::WIDTH_STRETCH, 1.0);
			frame.table_setup_column(
				1,
				"Kind",
				TableColumnFlags::WIDTH_STRETCH.or(TableColumnFlags::DEFAULT_HIDE),
				1.0,
			);
			frame.table_setup_column(
				2,
				"Size",
				TableColumnFlags::WIDTH_STRETCH.or(TableColumnFlags::NO_HIDE),
				1.0,
			);
			if let Some(en) = enable_kind {
				frame.table_set_column_enabled(1, en);
			}
			if try_hide_size {
				frame.table_set_column_enabled(2, false);
			}
			frame.table_headers_row(&font, 13.0);
			frame.table_next_row(20.0, &font);
			for (c, vis) in visible_cells.iter_mut().enumerate() {
				*vis = frame.table_set_column_index(c);
			}
			for (c, en) in enabled.iter_mut().enumerate() {
				*en = frame.table_is_column_enabled(c);
			}
			order = frame.table_column_display_order();
		});
		let _ = frame.finish();
		(enabled, order, visible_cells)
	};

	// Frame 1: Kind starts hidden via DEFAULT_HIDE; Size ignores hide request (NO_HIDE).
	let (en0, ord0, cells0) = run(&mut ctx, None, true);
	assert_eq!(en0, [true, false, true]);
	assert_eq!(cells0, [true, false, true]);
	assert_eq!(ord0, vec![0, 1, 2]);

	// Enable Kind so all 3 columns are 100px wide each: Name [0..100], Kind [100..200], Size [200..300].
	let (en1, _, cells1) = run(&mut ctx, Some(true), false);
	assert_eq!(en1, [true, true, true]);
	assert_eq!(cells1, [true, true, true]);

	// Hover Name header (AllowOverlap), press, and drag past Kind midpoint (x=160) -> swaps to [1, 0, 2].
	ctx.pointer_position([50.0, 10.0]);
	run(&mut ctx, None, false);
	ctx.left_button(true);
	run(&mut ctx, None, false);
	ctx.pointer_position([165.0, 10.0]);
	let (_, ord2, _) = run(&mut ctx, None, false);
	assert_eq!(ord2, vec![1, 0, 2]);
	ctx.left_button(false);
	run(&mut ctx, None, false);

	// Right-click header to open context menu and verify popup opens cleanly.
	ctx.pointer_position([50.0, 10.0]);
	ctx.mouse_button(MouseButton::Right, true);
	run(&mut ctx, None, false);
	ctx.mouse_button(MouseButton::Right, false);
	run(&mut ctx, None, false);
	// Render one frame with popup open so its layout/items execute.
	let (_, ord3, _) = run(&mut ctx, None, false);
	assert_eq!(ord3, vec![1, 0, 2]);
}

#[test]
fn gamepad_and_analog_key_navigation_and_coalescing() {
	let mut ctx = Context::new("GamepadNav");
	ctx.set_nav_gamepad(true);
	let font = test_font();

	let run = |ctx: &mut Context| -> ([bool; 2], [bool; 2]) {
		let mut focused = [false; 2];
		let mut pressed = [false; 2];
		let mut frame = ctx.frame(DISPLAY, CLIP);
		pressed[0] = frame.button_sized("One", [100.0, 24.0], font.white, [0xff33_3333; 3]);
		focused[0] = frame.is_item_focused();
		pressed[1] = frame.button_sized("Two", [100.0, 24.0], font.white, [0xff33_3333; 3]);
		focused[1] = frame.is_item_focused();
		let _ = frame.finish();
		(focused, pressed)
	};

	// NavInit focuses "One".
	run(&mut ctx);
	assert_eq!(run(&mut ctx).0, [true, false]);

	// Below-threshold analog reading (0.25) does NOT move focus.
	ctx.analog_key_event(Key::GamepadDpadDown, 0.25);
	run(&mut ctx);
	assert!((ctx.key_analog(Key::GamepadDpadDown) - 0.25).abs() < 1e-6);
	assert_eq!(run(&mut ctx).0, [true, false]);

	// Above-threshold analog reading (0.85) triggers GamepadDpadDown -> moves to "Two".
	ctx.analog_key_event(Key::GamepadDpadDown, 0.85);
	run(&mut ctx);
	assert!((ctx.key_analog(Key::GamepadDpadDown) - 0.85).abs() < 1e-6);
	ctx.analog_key_event(Key::GamepadDpadDown, 0.0);
	assert_eq!(run(&mut ctx).0, [false, true]);

	// GamepadFaceDown activates "Two".
	ctx.key_event(Key::GamepadFaceDown, true);
	let (_, pressed) = run(&mut ctx);
	assert_eq!(pressed, [false, true]);
	ctx.key_event(Key::GamepadFaceDown, false);
	run(&mut ctx);

	// GamepadFaceRight cancels nav focus.
	ctx.key_event(Key::GamepadFaceRight, true);
	run(&mut ctx);
	ctx.key_event(Key::GamepadFaceRight, false);
	assert_eq!(run(&mut ctx).0, [false, false]);
}

#[test]
fn dynamic_font_atlas_packs_glyphs_and_queues_subrect_uploads() {
	let mut atlas = DynamicFontAtlas::new(64, 64, 14.0);
	assert_eq!(atlas.texture.status, TextureStatus::WantCreate);

	assert_eq!(atlas.publish(TextureId(99)).white.texture, TextureId(99));
	atlas.texture.update_new_frame();

	let alpha = vec![200u8; 6 * 8];
	let glyph = atlas
		.pack_glyph('A', 8.0, Rect::new([0.0, 2.0], [6.0, 10.0]), [6, 8], &alpha)
		.expect("glyph fits in 64x64 atlas");
	let tex = &atlas.texture;
	assert_eq!(tex.status, TextureStatus::WantUpdates);
	assert_eq!(
		tex.updates,
		vec![TextureRect {
			x: 3,
			y: 0,
			w: 6,
			h: 8
		}]
	);
	assert!((glyph.uv.min[0] - 3.0 / 64.0).abs() < 1e-6);
	assert!((glyph.uv.max[0] - 9.0 / 64.0).abs() < 1e-6);
	assert!((glyph.uv.max[1] - 8.0 / 64.0).abs() < 1e-6);
}

/// Reproduces the node canvas palette: `open_popup` anchored at the
/// pointer position, `with_popup` + `menu_item`, then a click that
/// presses an item on the click-release frame.
#[test]
fn position_anchored_popup_menu_item_presses() {
	let mut ctx = Context::new("NodeCanvas");
	let font = test_font();
	let size = 13.0;
	let mut item_rect = None;
	let mut pressed = false;

	// Frame 1: open the palette at the pointer and lay out one item.
	ctx.pointer_position([100.0, 100.0]);
	{
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.open_popup("##palette");
		frame.with_popup("##palette", [240.0, 20.0], &font, |frame| {
			let fr = frame.item_rect([224.0, size * 1.4]);
			frame.label("filter", &font, size, fr, [0.0, 0.5], 0xffffffff);
			frame.menu_item("Surface Shader", "Surface", false, true, &font, size);
			item_rect = Some(true);
		});
		assert!(item_rect.is_some());
		let _ = frame.finish();
	}
	let _ = item_rect;

	// Sweep candidate click rows inside the popup until the item fires.
	let mut y = 105.0;
	while !pressed && y < 175.0 {
		let click = [150.0, y];
		ctx.pointer_position(click);
		ctx.mouse_button(MouseButton::Left, true);
		{
			let mut frame = ctx.frame(DISPLAY, CLIP);
			frame.with_popup("##palette", [240.0, 20.0], &font, |frame| {
				let fr = frame.item_rect([224.0, size * 1.4]);
				frame.label("filter", &font, size, fr, [0.0, 0.5], 0xffffffff);
				pressed |= frame.menu_item("Surface Shader", "Surface", false, true, &font, size);
			});
			let _ = frame.finish();
		}
		if !ctx.has_open_popup() {
			break;
		}
		ctx.pointer_position(click);
		ctx.mouse_button(MouseButton::Left, false);
		{
			let mut frame = ctx.frame(DISPLAY, CLIP);
			frame.with_popup("##palette", [240.0, 20.0], &font, |frame| {
				let fr = frame.item_rect([224.0, size * 1.4]);
				frame.label("filter", &font, size, fr, [0.0, 0.5], 0xffffffff);
				pressed |= frame.menu_item("Surface Shader", "Surface", false, true, &font, size);
			});
			let _ = frame.finish();
		}
		y += 6.0;
	}
	assert!(
		pressed,
		"click-release inside the item must press it (swept y up to {y})"
	);
}

/// A focused text field keeps `Context::active` while editing. It must
/// not block hover on other items: the palette's auto-focused filter
/// held `active`, so `item_hoverable` rejected every menu item until a
/// click deactivated the field ("hover works only after clicking").
#[test]
fn focused_text_field_does_not_block_popup_item_hover() {
	let mut ctx = Context::new("NodeCanvas");
	let font = test_font();
	let size = 13.0;
	let style = TextFieldStyle {
		size,
		padding: [6.0, 3.0],
		background: hex_rgba(0x1818_18FF),
		text: 0xffffffff,
		hint: 0x888888ff,
		selection: 0x0078d459,
		auto_select_all: false,
	};
	let mut value = String::new();
	let draw = |frame: &mut Frame, value: &mut String, force: bool, hovered: &mut bool| {
		frame.with_popup("##palette", [240.0, 20.0], &font, |frame| {
			let fr = frame.item_rect([224.0, size * 1.4]);
			let id = frame.id("##filter");
			frame.input_text_in_rect(id, fr, "Type", value, &font, &style, force);
			frame.menu_item("Surface Shader", "Surface", false, true, &font, size);
			*hovered = frame.is_item_hovered();
		});
	};

	// Frame 1: open the palette; the filter force-activates like the canvas.
	ctx.pointer_position([100.0, 100.0]);
	{
		let mut hovered = false;
		let mut frame = ctx.frame(DISPLAY, CLIP);
		frame.open_popup("##palette");
		draw(&mut frame, &mut value, true, &mut hovered);
		let _ = frame.finish();
	}

	// Sweep pointer rows inside the popup with no click: the item under
	// the pointer must report hovered while the filter still edits.
	let mut hovered = false;
	let mut y = 105.0;
	while !hovered && y < 175.0 {
		ctx.pointer_position([150.0, y]);
		let mut frame = ctx.frame(DISPLAY, CLIP);
		draw(&mut frame, &mut value, false, &mut hovered);
		let _ = frame.finish();
		y += 4.0;
	}
	assert!(
		hovered,
		"item under the pointer must hover while the filter holds active (swept y up to {y})"
	);
}
