use super::*;

fn hit_test(
	x: i32,
	y: i32,
	width: i32,
	height: i32,
	resizable: bool,
	maximized: bool,
) -> HitTestResult {
	hit_test_with_menu(x, y, width, height, resizable, maximized, 0)
}

#[test]
fn native_hit_regions_preserve_donor_controls_and_resize_precedence() {
	use HitTestResult::*;
	assert_eq!(hit_test(1, 1, 1280, 720, true, false), ResizeTopLeft);
	assert_eq!(
		hit_test(1279, 719, 1280, 720, true, false),
		ResizeBottomRight
	);
	assert_eq!(hit_test(600, 2, 1280, 720, true, false), ResizeTop);
	assert_eq!(hit_test(600, 20, 1280, 720, true, false), Draggable);
	for x in [23, 1143, 1183, 1220, 1257] {
		assert_eq!(hit_test(x, 20, 1280, 720, true, false), Normal);
	}
	assert_eq!(hit_test(600, 100, 1280, 720, true, false), Normal);
	assert_eq!(hit_test(1, 1, 1280, 720, true, true), Draggable);
	assert_eq!(hit_test(-1, 20, 1280, 720, true, false), Normal);
}

#[test]
fn menu_bar_strip_is_clickable_while_empty_title_bar_stays_draggable() {
	use HitTestResult::*;
	let menu_end = 220;
	// Menu items inside [OUTER_MARGIN..menu_end] must receive clicks (Normal).
	for x in [23, 55, 110, 219] {
		assert_eq!(
			hit_test_with_menu(x, 20, 1280, 720, true, false, menu_end),
			Normal
		);
	}
	// Empty title-bar space between the menus and right-side buttons stays draggable.
	assert_eq!(
		hit_test_with_menu(240, 20, 1280, 720, true, false, menu_end),
		Draggable
	);
	assert_eq!(
		hit_test_with_menu(600, 20, 1280, 720, true, false, menu_end),
		Draggable
	);
	// Right-side controls remain Normal.
	assert_eq!(
		hit_test_with_menu(1257, 20, 1280, 720, true, false, menu_end),
		Normal
	);
}
