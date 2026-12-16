use super::*;
use oa::ui::imgui::{Context, Display};

#[test]
fn navigation_cube_geometry_matches_divided_26_zone_contract() {
	use std::collections::BTreeSet;

	let zones = build_divided_cube_zones();
	assert_eq!(zones.len(), 26, "6 faces + 12 edges + 8 corners");
	assert_eq!(zones.iter().filter(|z| z.kind == ZoneKind::Face).count(), 6);
	assert_eq!(
		zones.iter().filter(|z| z.kind == ZoneKind::Edge).count(),
		12
	);
	assert_eq!(
		zones.iter().filter(|z| z.kind == ZoneKind::Corner).count(),
		8
	);

	let mut unique_vertices = BTreeSet::new();
	let mut total_quads = 0usize;
	for zone in &zones {
		let expected_facets = match zone.kind {
			ZoneKind::Face => 1,
			ZoneKind::Edge => 2,
			ZoneKind::Corner => 3,
		};
		assert_eq!(zone.facets.len(), expected_facets);
		total_quads += zone.facets.len();

		for facet in &zone.facets {
			// Every vertex must lie on the sharp unit cube surface with 3×3 grid cuts (±0.5, ±0.34375).
			for v in &facet.vertices {
				let max_abs = v.x.abs().max(v.y.abs()).max(v.z.abs());
				assert!(
					(max_abs - 0.5).abs() < 1e-5,
					"divided cube vertex must lie on outer ±0.5 cube surface: {v:?}"
				);
				for c in [v.x.abs(), v.y.abs(), v.z.abs()] {
					assert!(
						(c - 0.5).abs() < 1e-5 || (c - 0.34375).abs() < 1e-5,
						"unexpected divided cube coordinate {c} in zone {:?}",
						zone.dir
					);
				}
				unique_vertices.insert((
					(v.x * 100_000.0).round() as i32,
					(v.y * 100_000.0).round() as i32,
					(v.z * 100_000.0).round() as i32,
				));
			}
			// Quad vertices must be strictly CCW around the outward face normal.
			let e1 = facet.vertices[1] - facet.vertices[0];
			let e2 = facet.vertices[2] - facet.vertices[0];
			assert!(
				e1.cross(e2).dot(facet.normal) > 0.0,
				"facet in zone {:?} must wind CCW around outward normal",
				zone.dir
			);
		}
	}
	assert_eq!(
		total_quads, 54,
		"divided 3×3 cube must have 54 quads (6 faces × 9)"
	);
	assert_eq!(
		unique_vertices.len(),
		56,
		"divided 3×3 cube must share exactly 56 vertices matching navigationCube.usda"
	);
}

#[test]
fn navigation_cube_routes_camera_actions_and_keeps_pointer_capture() {
	let camera = Camera::new_perspective(
		Vec3 {
			x: 1.0,
			y: 0.65,
			z: 1.5,
		},
		Vec3::default(),
		40.0,
		1.5,
		0.1,
		100.0,
	);
	let layout = NavigationCubeLayout::compute(PixelRect::new(0, 0, 480, 320), 250, 32, 1.0)
		.expect("cube must fit in the viewport");
	let mut cube = NavigationCube::new();
	cube.layout = Some(layout);
	cube.last_basis = Some(ViewBasis::from_camera(&camera));
	assert!(cube.blocks_pointer(layout.center));
	assert!(!cube.blocks_pointer([0.0, 0.0]));

	let click = |cube: &mut NavigationCube, [x, y]: [f32; 2], button| {
		assert!(cube.route_button(&InputEvent::mouse_down(x, y, button, 1, 0), true));
		assert!(cube.owns_press());
		assert!(cube.route_button(&InputEvent::mouse_up(x, y, button, 0), false));
		assert!(!cube.owns_press());
		cube.drain_actions()
	};
	let actions = click(&mut cube, layout.center, 1);
	let &[ViewportCameraAction::Snap([x, y, z])] = actions.as_slice() else {
		panic!("expected a snap, got {actions:?}");
	};
	assert!(x >= 0 && y >= 0 && z > 0, "must hit a front-facing zone");
	assert_eq!(
		click(&mut cube, layout.proj_rect.center(), 1),
		[ViewportCameraAction::ToggleProjection]
	);
	assert_eq!(
		click(&mut cube, layout.home_rect.center(), 1),
		[ViewportCameraAction::Home]
	);
	assert_eq!(
		click(&mut cube, layout.center, 3),
		[ViewportCameraAction::ToggleProjection]
	);

	let [x, y] = layout.center;
	assert!(!cube.route_button(&InputEvent::mouse_down(x, y, 1, 1, 0), false));
	assert!(cube.route_button(&InputEvent::mouse_down(x, y, 1, 1, 0), true));
	cube.update_pointer(&InputEvent::mouse_move(x - 120.0, y + 10.0, 0), false);
	assert!(cube.route_button(&InputEvent::mouse_up(x - 120.0, y + 10.0, 1, 0), false));
	assert_eq!(
		cube.drain_actions(),
		[ViewportCameraAction::DragOrbit {
			dx: -120.0,
			dy: 10.0
		}]
	);
	assert!(!cube.owns_press());
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn navigation_cube_draws_in_the_compositor() -> oa::Result<()> {
	let runtime = oa::Runtime::builder().build()?;
	let rect = PixelRect::new(0, 0, 480, 320);
	let mut ui = oa::Ui::init(&runtime, rect.w, rect.h)?;
	let camera = Camera::default();
	let mut cache = None;
	let atlas = ui.imgui_font(&mut cache, 12.0)?;
	let mut context = Context::new("navigation-cube-test");
	let mut cube = NavigationCube::new();
	let display = Display {
		origin: [0.0; 2],
		size: [480.0, 320.0],
		framebuffer_scale: [1.0; 2],
	};
	let mut draw = |toolbar_edge| -> oa::Result<Vec<u8>> {
		ui.begin_frame(16.0);
		let mut frame = context.frame(display, Rect::new([0.0; 2], display.size));
		cube.draw(
			ModelOverlayView {
				camera: &camera,
				rect,
				toolbar_edge,
				scale: 1.0,
			},
			&mut frame,
			atlas.font(),
			12.0,
		);
		ui.draw_imgui(frame, |id| atlas.resolve(id))?;
		ui.end_frame();
		ui.render_rgba8()
	};
	let blank = draw([479, 319])?;
	let rendered = draw([250, 32])?;
	assert!(
		rendered
			.as_chunks::<4>()
			.0
			.iter()
			.zip(blank.as_chunks::<4>().0)
			.filter(|(a, b)| a != b)
			.count()
			> 500
	);
	ui.close()
}
