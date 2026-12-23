use oa::render::{SceneMeshId, SceneNode};
use oa::ui::imgui::{Context, Display};

use super::*;

fn node(id: u64, parent: u64) -> SceneNode {
	SceneNode {
		id: SceneNodeId(id),
		name: format!("node {id}"),
		parent: SceneNodeId(parent),
		mesh: SceneMeshId(0),
		material: None,
		local_transform: Transform::new(),
		visible: true,
	}
}

#[test]
fn ray_math_and_top_level_selection() {
	let ray = Ray {
		origin: Vec3 {
			x: 2.5,
			y: 0.0,
			z: 5.0,
		},
		direction: Vec3 {
			x: 0.0,
			y: 0.0,
			z: -1.0,
		},
	};
	let t = ray_axis_closest_t(
		ray,
		Vec3::default(),
		Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0,
		},
	)
	.unwrap();
	assert!((t - 2.5).abs() < 1e-4);
	let hit = ray_plane_intersect(
		ray,
		Vec3::default(),
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 1.0,
		},
	)
	.unwrap();
	assert!(
		(hit
			- Vec3 {
				x: 2.5,
				y: 0.0,
				z: 0.0
			})
		.length()
			< 1e-4
	);

	let scene = Scene {
		nodes: vec![node(10, 0), node(20, 10), node(30, 0)],
		..Default::default()
	};
	assert_eq!(
		top_level_selected(&parent_indices(&scene), &[0, 1, 2]),
		vec![0, 2]
	);
}

#[test]
fn gizmo_proposes_reversible_transforms() {
	let camera = Camera::new_perspective(
		Vec3 {
			x: 3.0,
			y: 2.5,
			z: 5.0,
		},
		Vec3::default(),
		40.0,
		1.5,
		0.1,
		100.0,
	);
	let rect = PixelRect::new(0, 0, 960, 640);
	let original = Transform::new();
	for (mode, start_offset, end_offset) in [
		(ViewportTool::Translate, [0.0, 0.0], [55.0, -25.0]),
		(ViewportTool::Rotate, [97.4, 0.0], [0.0, -97.4]),
		(ViewportTool::Rotate, [0.0, 0.0], [42.0, -32.0]),
		(ViewportTool::Scale, [0.0, 0.0], [45.0, -12.0]),
	] {
		let mut tool = TransformGizmoTool::default();
		let mut scene = Scene {
			nodes: vec![node(17, 0), node(34, 17)],
			..Default::default()
		};
		let view = ModelToolView {
			mode,
			scene: &scene,
			selected: &[0, 1],
			camera: &camera,
			rect,
			scale: 1.0,
		};
		let pivot = TransformGizmoTool::compute_frame(view, &parent_indices(&scene))
			.unwrap()
			.screen_pivot;
		let start = [pivot[0] + start_offset[0], pivot[1] + start_offset[1]];
		let end = [pivot[0] + end_offset[0], pivot[1] + end_offset[1]];
		assert!(tool.hover(view, Some(start)));
		if mode == ViewportTool::Rotate && start_offset == [0.0, 0.0] {
			assert_eq!(tool.hovered, Some(GizmoHandle::Trackball));
		}
		assert!(tool.begin_drag(view, start, false));
		let updates = tool.update_drag(view, end);
		let &[(id, after)] = updates.as_slice() else {
			panic!("expected one transform")
		};
		assert_eq!(id, SceneNodeId(17));
		assert_eq!(scene.nodes[0].local_transform, original);
		match mode {
			ViewportTool::Translate => assert!(after.position().length() > 0.05),
			ViewportTool::Rotate => {
				assert!(original.rotation().dot(after.rotation()).abs() < 0.99);
				assert_eq!(after.position(), original.position());
			}
			ViewportTool::Scale => {
				assert!(after.scale().x > 1.3);
				assert_eq!(after.scale().x, after.scale().y);
			}
			_ => unreachable!(),
		}
		scene.nodes[0].local_transform = after;
		assert_eq!(
			tool.end_drag(&scene).unwrap().changes,
			[(id, original, after)]
		);
		assert!(!tool.is_dragging());
	}
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn gizmo_draws_into_the_oa_compositor() -> oa::Result<()> {
	let runtime = oa::Runtime::builder().build()?;
	let rect = PixelRect::new(0, 0, 320, 240);
	let mut ui = oa::Ui::init(&runtime, rect.w, rect.h)?;
	let mut atlas = None;
	let font = ui.imgui_font(&mut atlas, 12.0)?;
	let camera = Camera::new();
	let scene = Scene {
		nodes: vec![node(17, 0)],
		..Default::default()
	};
	let display = Display {
		origin: [0.0; 2],
		size: [rect.w as f32, rect.h as f32],
		framebuffer_scale: [1.0; 2],
	};
	let mut context = Context::new("gizmo-test");
	let mut tool = TransformGizmoTool::default();
	let mut draw = |mode| -> oa::Result<Vec<u8>> {
		ui.begin_frame(16.0);
		let mut frame = context.frame(display, Rect::new([0.0; 2], display.size));
		let view = ModelToolView {
			mode,
			scene: &scene,
			selected: &[0],
			camera: &camera,
			rect,
			scale: 1.0,
		};
		tool.draw(view, &mut frame, font.font(), 12.0);
		ui.draw_imgui(frame, |id| font.resolve(id))?;
		ui.end_frame();
		ui.render_rgba8()
	};
	let blank = draw(ViewportTool::Navigate)?;
	for mode in [
		ViewportTool::Translate,
		ViewportTool::Rotate,
		ViewportTool::Scale,
	] {
		assert!(
			draw(mode)?
				.as_chunks::<4>()
				.0
				.iter()
				.zip(blank.as_chunks::<4>().0)
				.filter(|(a, b)| a != b)
				.count()
				> 100
		);
	}
	ui.close()
}
