use super::ModelMode;

#[test]
fn joint_sphere_shares_lighting_across_opaque_triangle_edges() -> crate::Result<()> {
	use std::collections::HashMap;

	use crate::{
		anim::Skeleton,
		imgui::{Context, Display, Rect, Texel, TextureId},
		render::{Camera, Scene, SceneAnimation, SceneSkeleton},
		ui::PixelRect,
		viewer::skeleton_overlay::{SkeletonOverlayOptions, draw_skeletons},
	};

	let (skeleton, _) = Skeleton::from_usd_paths(1, "Joint", &["root".into()], None, None)?;
	let mut animation = SceneAnimation::default();
	animation.skeletons.push(SceneSkeleton {
		skeleton,
		root_node: None,
		joint_nodes: vec![None],
		joint_display_radii: Vec::new(),
		rest_scale: 1.0,
		joint_bind_frames: Vec::new(),
		active_clip: None,
	});
	animation.finalize(&Scene::default());

	let mut context = Context::new("Joint sphere");
	let display = Display {
		origin: [0.0; 2],
		size: [256.0; 2],
		framebuffer_scale: [1.0; 2],
	};
	let mut frame = context.frame(display, Rect::new([0.0; 2], display.size));
	let white = Texel {
		texture: TextureId(1),
		uv: [0.5; 2],
	};
	let mut options = SkeletonOverlayOptions::new();
	options.uniform_radius = Some(5.0);
	draw_skeletons(
		&mut frame,
		white,
		&animation,
		&Camera::new_orthographic(0.12, 0.12, 0.1, 10.0),
		PixelRect::new(0, 0, 256, 256),
		1.0,
		options,
	);

	let (_, draw) = frame.draw_data();
	let mut colors_at_point = HashMap::new();
	for vertex in &draw.vertices {
		assert_eq!(vertex.color >> 24, 255);
		let point = vertex.position.map(f32::to_bits);
		assert_eq!(
			*colors_at_point.entry(point).or_insert(vertex.color),
			vertex.color
		);
	}
	assert!(
		colors_at_point.len() < draw.vertices.len(),
		"expected shared corners"
	);
	let (triangles, remainder) = draw.vertices.as_chunks::<3>();
	assert!(remainder.is_empty());
	assert!(
		triangles.iter().any(|triangle| triangle[1..]
			.iter()
			.any(|vertex| vertex.color != triangle[0].color)),
		"expected lighting to vary within a triangle"
	);
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn model_preview_orbits_without_editing_the_scene() -> crate::Result<()> {
	use std::path::Path;

	use super::{InputEvent, InputEventKind, Key, PixelRect, Runtime};

	let runtime = Runtime::builder()
		.devices(crate::DeviceSelection::Index(0))
		.build()?;
	let path =
		Path::new(env!("CARGO_MANIFEST_DIR")).join("test/fixtures/render/static-inspection.glb");
	let rect = PixelRect::new(0, 0, 320, 240);
	let mut model = ModelMode::open(&runtime, &path, rect, Default::default(), None)?;
	assert!(!model.is_editor());
	let initial_scene = model.content.view().asset.scene().clone();
	let initial_eye = model.content.view().orbit.camera.position();
	let mouse = |kind, mouse_dx| InputEvent {
		kind,
		button: 1,
		mouse_x: 160.0,
		mouse_y: 120.0,
		mouse_dx,
		..Default::default()
	};
	for key in [Key::W, Key::E, Key::R, Key::H] {
		model.handle_event(
			&InputEvent {
				kind: InputEventKind::KeyDown,
				key,
				..Default::default()
			},
			true,
		)?;
	}
	model.handle_event(&mouse(InputEventKind::MouseDown, 0.0), true)?;
	model.handle_event(&mouse(InputEventKind::MouseUp, 0.0), true)?;
	model.handle_event(&mouse(InputEventKind::MouseDown, 0.0), true)?;
	model.handle_event(&mouse(InputEventKind::MouseMove, 28.0), true)?;
	model.handle_event(&mouse(InputEventKind::MouseUp, 0.0), true)?;
	{
		let shared = model.content.view();
		assert_ne!(shared.orbit.camera.position(), initial_eye);
		assert_eq!(shared.asset.scene(), &initial_scene);
	}
	model.close()
}

#[test]
fn camera_drag_tracks_the_button_that_started_it() -> crate::Result<()> {
	use super::{Aabb, CameraNavigationConfig, InputEvent, InputEventKind, Orbit, PixelRect, Vec3};

	let bounds = Aabb {
		min: Vec3 {
			x: -1.0,
			y: -1.0,
			z: -1.0,
		},
		max: Vec3 {
			x: 1.0,
			y: 1.0,
			z: 1.0,
		},
	};
	let mut orbit = Orbit::fit(
		bounds,
		1.0,
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 1.0,
		},
		bounds,
		(60.0, CameraNavigationConfig::default()),
	)?;
	let rect = PixelRect::new(0, 0, 80, 80);
	let event = |kind, button, x, dx| InputEvent {
		kind,
		button,
		mouse_x: x,
		mouse_y: 35.0,
		mouse_dx: dx,
		..InputEvent::default()
	};
	let distance = orbit.camera.position().length();
	orbit.handle(&event(InputEventKind::MouseDown, 1, 50.0, 0.0), rect, true);
	orbit.handle(&event(InputEventKind::MouseDown, 3, 60.0, 0.0), rect, true);
	assert!(orbit.handle(
		&event(InputEventKind::MouseMove, 0, 92.0, 32.0),
		rect,
		false
	));
	assert!((orbit.camera.position().length() - distance).abs() < 1e-5);
	orbit.handle(&event(InputEventKind::MouseUp, 3, 92.0, 0.0), rect, false);
	assert!(orbit.handle(&event(InputEventKind::MouseMove, 0, 95.0, 3.0), rect, false));
	orbit.handle(&event(InputEventKind::MouseUp, 1, 95.0, 0.0), rect, false);
	assert!(!orbit.handle(&event(InputEventKind::MouseMove, 0, 99.0, 4.0), rect, false));
	Ok(())
}

#[test]
fn stationary_click_reports_a_pick_and_drags_do_not() -> crate::Result<()> {
	use super::{Aabb, CameraNavigationConfig, InputEvent, InputEventKind, Orbit, PixelRect, Vec3};

	let bounds = Aabb {
		min: Vec3 {
			x: -1.0,
			y: -1.0,
			z: -1.0,
		},
		max: Vec3 {
			x: 1.0,
			y: 1.0,
			z: 1.0,
		},
	};
	let mut orbit = Orbit::fit(
		bounds,
		1.0,
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 1.0,
		},
		bounds,
		(60.0, CameraNavigationConfig::default()),
	)?;
	let rect = PixelRect::new(0, 0, 80, 80);
	let event = |kind, button, x, dx| InputEvent {
		kind,
		button,
		mouse_x: x,
		mouse_y: 35.0,
		mouse_dx: dx,
		..InputEvent::default()
	};

	// A stationary press-release pair emits one click at the release point.
	orbit.handle(&event(InputEventKind::MouseDown, 1, 40.0, 0.0), rect, true);
	orbit.handle(&event(InputEventKind::MouseUp, 1, 40.0, 0.0), rect, true);
	assert_eq!(orbit.take_click(), Some((40.0, 35.0, 0)));
	assert_eq!(orbit.take_click(), None);

	// Dragging past the threshold turns the press into a gesture, not a click.
	orbit.handle(&event(InputEventKind::MouseDown, 1, 40.0, 0.0), rect, true);
	orbit.handle(
		&event(InputEventKind::MouseMove, 0, 50.0, 10.0),
		rect,
		false,
	);
	orbit.handle(&event(InputEventKind::MouseUp, 1, 50.0, 0.0), rect, false);
	assert_eq!(orbit.take_click(), None);

	// Sub-threshold jitter still reads as a click.
	orbit.handle(&event(InputEventKind::MouseDown, 1, 40.0, 0.0), rect, true);
	orbit.handle(&event(InputEventKind::MouseMove, 0, 42.0, 2.0), rect, false);
	orbit.handle(&event(InputEventKind::MouseUp, 1, 42.0, 0.0), rect, false);
	assert_eq!(orbit.take_click(), Some((42.0, 35.0, 0)));

	// Non-left buttons never select.
	orbit.handle(&event(InputEventKind::MouseDown, 3, 40.0, 0.0), rect, true);
	orbit.handle(&event(InputEventKind::MouseUp, 3, 40.0, 0.0), rect, true);
	assert_eq!(orbit.take_click(), None);

	// A release outside the pane cancels the click.
	orbit.handle(&event(InputEventKind::MouseDown, 1, 40.0, 0.0), rect, true);
	orbit.handle(&event(InputEventKind::MouseUp, 1, 200.0, 0.0), rect, false);
	assert_eq!(orbit.take_click(), None);
	Ok(())
}

impl ModelMode<'_> {
	pub(in crate::viewer) fn orbit_distance(&self) -> f32 {
		let shared = self.content.view();
		(shared.orbit.camera.position() - shared.orbit.pivot).length()
	}
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn display_shortcuts_retry_after_render_targets_are_released() -> crate::Result<()> {
	use super::{CameraNavigationConfig, GlbDisplayMode, InputEvent, InputEventKind, Key, PixelRect};
	use crate::{DeviceSelection, Runtime};
	use std::path::Path;

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut model = ModelMode::open(
		&runtime,
		Path::new(concat!(
			env!("CARGO_MANIFEST_DIR"),
			"/test/fixtures/render/static-inspection.glb"
		)),
		PixelRect::new(0, 0, 96, 64),
		CameraNavigationConfig::default(),
		None,
	)?;
	let keep_frame = |model: &ModelMode<'_>| -> crate::Result<_> {
		let shared = model.content.view();
		let frame = shared.frame.as_ref().expect("model frame");
		frame.producer().wait()?;
		Ok(frame.color().clone())
	};
	let key_event = |key| InputEvent {
		kind: InputEventKind::KeyDown,
		key,
		..Default::default()
	};
	let mut retained = vec![keep_frame(&model)?];
	for key in [Key::Num4, Key::Num5, Key::Num7] {
		model.handle_event(&key_event(key), true)?;
		model.update_frame()?;
		assert!(!model.content.view().dirty);
		retained.push(keep_frame(&model)?);
	}
	model.handle_event(&key_event(Key::Num6), true)?;
	model.update_frame()?;
	assert!(model.content.view().dirty);
	model.handle_event(&key_event(Key::Num4), true)?;
	model.update_frame()?;
	assert!(model.content.view().dirty);

	drop(retained.remove(0));
	model.update_frame()?;
	assert!(!model.content.view().dirty);
	assert_eq!(model.display_mode(), GlbDisplayMode::Wireframe);
	drop(keep_frame(&model)?);
	drop(retained);
	model.close()
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn ground_shadows_composite_behind_model_with_grid_hidden() -> crate::Result<()> {
	use super::StudioLighting;
	use crate::{
		Color, DeviceSelection, Runtime,
		render::{
			Camera, GlbDisplayMode, Renderer, RendererConfig, ScenePostConfig, compile_scene_packets,
			load_glb,
		},
		vlm::Vec3,
	};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let host = load_glb(concat!(
		env!("CARGO_MANIFEST_DIR"),
		"/test/fixtures/render/static-inspection.glb"
	))?;
	let (mesh, _) = compile_scene_packets(host.scene())?;
	let asset = host.upload(&runtime)?;
	let renderer = Renderer::new(
		&runtime,
		RendererConfig {
			width: 192,
			height: 128,
			clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
			max_vertex_count: mesh.vertices.len() as u32,
			max_index_count: mesh.indices.len() as u32,
			max_materials_per_scene: 2,
			target_slot_count: 1,
			..Default::default()
		},
	)?;
	let mut camera = Camera::new_orthographic(7.5, 5.0, 0.1, 25.0);
	camera.set_position(Vec3 {
		x: 0.0,
		y: 3.0,
		z: 6.0,
	});
	camera.look_at(Vec3::default());
	let render = |ground_shadows, softness, anti_aliasing, mode| -> crate::Result<Vec<u8>> {
		renderer.collect()?;
		renderer.begin_model_viewport(
			&asset,
			&camera,
			mode,
			None,
			&ScenePostConfig {
				enabled: false,
				msaa_samples: if anti_aliasing { 4 } else { 1 },
				..Default::default()
			},
			StudioLighting {
				ground_shadows,
				ground_shadow_softness: softness,
				..Default::default()
			},
			Default::default(),
		)?;
		renderer.submit_frame()?.consume_readback()
	};
	for anti_aliasing in [false, true] {
		let without = render(false, 5.0, anti_aliasing, GlbDisplayMode::Rendered)?;
		let with = render(true, 5.0, anti_aliasing, GlbDisplayMode::Rendered)?;
		let sharp = render(true, 0.0, anti_aliasing, GlbDisplayMode::Rendered)?;
		let mut shadowed_canvas = 0;
		let mut opaque_mesh = 0;
		let mut softened_edges = 0;
		for ((before, after), sharp) in without
			.as_chunks::<4>()
			.0
			.iter()
			.zip(with.as_chunks::<4>().0)
			.zip(sharp.as_chunks::<4>().0)
		{
			assert_eq!(
				before[..3],
				after[..3],
				"black catcher must preserve resolved mesh RGB"
			);
			assert_eq!(
				sharp[..3],
				after[..3],
				"ground softness must preserve model shading"
			);
			assert!(after[3] >= before[3]);
			if before[3] == 0 && after[3] > 16 {
				shadowed_canvas += 1;
			}
			if before[3] == 0 && sharp[3] == 0 && after[3] > 4 {
				softened_edges += 1;
			}
			if before[3] == 255 {
				assert_eq!(before, after);
				assert_eq!(before, sharp);
				opaque_mesh += 1;
			}
		}
		assert!(
			shadowed_canvas > 20,
			"catcher needs a visible shadow footprint"
		);
		assert!(opaque_mesh > 20, "fixture must have solid model pixels");
		assert!(
			softened_edges > 0,
			"a wider filter should feather the catcher edge"
		);
	}
	assert_eq!(
		render(false, 0.0, true, GlbDisplayMode::Textured)?,
		render(true, 5.0, true, GlbDisplayMode::Textured)?,
		"inspection modes must bypass the catcher"
	);
	renderer.close()
}

#[test]
fn move_scene_node_reorders_reparents_and_keeps_world() -> crate::Result<()> {
	use crate::Transform;
	use crate::render::{Scene, SceneMeshId, SceneNode, SceneNodeId, move_scene_node};
	use crate::vlm::Vec3;

	let node = |id: u64, parent: u64, x: f32| SceneNode {
		id: SceneNodeId(id),
		name: format!("n{id}"),
		parent: SceneNodeId(parent),
		mesh: SceneMeshId(0),
		material: None,
		local_transform: {
			let mut transform = Transform::default();
			transform.set_position(Vec3 { x, y: 0.0, z: 0.0 });
			transform
		},
		visible: true,
	};
	// Roots: 1(x=1) 4(x=4); children of 1: 2(x=1) 3(x=1).
	let mut scene = Scene {
		nodes: vec![
			node(1, 0, 1.0),
			node(2, 1, 1.0),
			node(3, 1, 1.0),
			node(4, 0, 4.0),
		],
		..Scene::default()
	};
	// Sibling reorder: node 3 before node 2 under parent 1.
	assert!(move_scene_node(&mut scene, 2, Some(0), 0)?);
	let order: Vec<u64> = scene.nodes.iter().map(|n| n.id.0).collect();
	assert_eq!(order, [1, 3, 2, 4], "siblings reorder in DFS emission");
	// Reparent node 4 under node 1 appended last: world must be kept —
	// parent world is x=1, node 4's world was x=4 → new local x=3.
	fn at(scene: &Scene, id: u64) -> &SceneNode {
		scene.nodes.iter().find(|n| n.id.0 == id).expect("node")
	}
	assert!(move_scene_node(&mut scene, 3, Some(0), usize::MAX)?);
	assert_eq!(at(&scene, 4).parent, SceneNodeId(1));
	let local = at(&scene, 4).local_transform.get_matrix();
	assert!(
		(local.transform_point(Vec3::default()).x - 3.0).abs() < 1e-4,
		"keep-world local x must be 3, got {}",
		local.transform_point(Vec3::default()).x
	);
	// Cycle: node 1 cannot move under its own child 2.
	fn index_of(scene: &Scene, id: u64) -> usize {
		scene.nodes.iter().position(|n| n.id.0 == id).unwrap()
	}
	let (one, two) = (index_of(&scene, 1), index_of(&scene, 2));
	assert!(!move_scene_node(&mut scene, one, Some(two), 0)?);
	// Re-root: node 3 back to the root list.
	let three = index_of(&scene, 3);
	assert!(move_scene_node(&mut scene, three, None, usize::MAX)?);
	assert_eq!(at(&scene, 3).parent, SceneNodeId(0));
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn independent_post_controls_shade_lit_modes_only() -> crate::Result<()> {
	use super::StudioLighting;
	use crate::{
		Color, DeviceSelection, Runtime,
		render::{
			Camera, GlbDisplayMode, Renderer, RendererConfig, ScenePostConfig, compile_scene_packets,
			load_glb,
		},
		vlm::Vec3,
	};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let host = load_glb(concat!(
		env!("CARGO_MANIFEST_DIR"),
		"/test/fixtures/render/static-inspection.glb"
	))?;
	let (mesh, _) = compile_scene_packets(host.scene())?;
	let asset = host.upload(&runtime)?;
	let renderer = Renderer::new(
		&runtime,
		RendererConfig {
			width: 192,
			height: 128,
			clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
			max_vertex_count: mesh.vertices.len() as u32,
			// Wireframe expands triangle indices into line edges.
			max_index_count: (mesh.indices.len() * 3) as u32,
			max_materials_per_scene: 2,
			target_slot_count: 1,
			..Default::default()
		},
	)?;
	let camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 3.0,
			z: 6.0,
		},
		Vec3::default(),
		35.0,
		192.0 / 128.0,
		0.1,
		25.0,
	);
	// Post `enabled` stays off: SSAO follows its own strength, not the
	// artistic-stage master switch.
	let render = |post: ScenePostConfig, mode| -> crate::Result<Vec<u8>> {
		renderer.collect()?;
		renderer.begin_model_viewport(
			&asset,
			&camera,
			mode,
			None,
			&post,
			StudioLighting::default(),
			Default::default(),
		)?;
		renderer.submit_frame()?.consume_readback()
	};
	let off = ScenePostConfig {
		enabled: false,
		tone_mapping: false,
		..Default::default()
	};
	let ao = ScenePostConfig {
		ambient_occlusion: true,
		ambient_occlusion_strength: 2.0,
		ambient_occlusion_radius: 4.0,
		..off
	};
	let tone = ScenePostConfig {
		tone_mapping: true,
		..off
	};
	let effects = ScenePostConfig {
		enabled: true,
		..off
	};
	let exposure = ScenePostConfig {
		exposure: 0.25,
		..off
	};
	for mode in [
		GlbDisplayMode::Rendered,
		GlbDisplayMode::Shaded,
		GlbDisplayMode::Textured,
	] {
		let plain = render(off, mode)?;
		let occluded = render(ao, mode)?;
		let changed = plain
			.as_chunks::<4>()
			.0
			.iter()
			.zip(occluded.as_chunks::<4>().0)
			.filter(|(before, after)| {
				before
					.iter()
					.zip(after.iter())
					.any(|(b, a)| b.abs_diff(*a) > 4)
			})
			.count();
		assert!(changed > 20, "SSAO must shade {mode:?} (only {changed} px)");
		let mapped = render(tone, mode)?;
		let processed = render(effects, mode)?;
		let dimmed = render(exposure, mode)?;
		assert_ne!(
			plain, mapped,
			"tone mapping is available with PF off in {mode:?}"
		);
		assert_ne!(
			plain, processed,
			"PF is available with tone mapping off in {mode:?}"
		);
		assert_ne!(
			plain, dimmed,
			"exposure is available with PF and TM off in {mode:?}"
		);
		assert_eq!(
			&plain[..4],
			&dimmed[..4],
			"exposure preserves canvas coverage"
		);
		assert_eq!(
			&plain[..4],
			&mapped[..4],
			"tone mapping preserves canvas coverage"
		);
		assert!(
			processed[3] > plain[3],
			"PF applies vignette over the canvas"
		);
	}
	for mode in [GlbDisplayMode::Wireframe, GlbDisplayMode::BaseColor] {
		assert_eq!(
			render(off, mode)?,
			render(
				ScenePostConfig {
					tone_mapping: true,
					enabled: true,
					exposure: exposure.exposure,
					..ao
				},
				mode
			)?,
			"{mode:?} resolves without AO, tone mapping, exposure, or artistic post FX"
		);
	}
	// Independent Use All Lights (`L`) and Shadows (`S`) work in Shaded & Textured too.
	for mode in [GlbDisplayMode::Shaded, GlbDisplayMode::Textured] {
		let render_studio = |studio: StudioLighting| -> crate::Result<Vec<u8>> {
			renderer.collect()?;
			renderer.begin_model_viewport(
				&asset,
				&camera,
				mode,
				None,
				&off,
				studio,
				Default::default(),
			)?;
			renderer.submit_frame()?.consume_readback()
		};
		let headlight_no_shadow = render_studio(StudioLighting {
			use_all_lights: Some(false),
			shadows: false,
			shadows_in_preview: true,
			..StudioLighting::default()
		})?;
		let headlight_with_shadow = render_studio(StudioLighting {
			use_all_lights: Some(false),
			shadows: true,
			shadows_in_preview: true,
			..StudioLighting::default()
		})?;
		let all_lights_no_shadow = render_studio(StudioLighting {
			use_all_lights: Some(true),
			shadows: false,
			shadows_in_preview: true,
			..StudioLighting::default()
		})?;
		assert_ne!(
			headlight_no_shadow, all_lights_no_shadow,
			"L (Use All Lights) must affect {mode:?}"
		);
		assert_ne!(
			headlight_no_shadow, headlight_with_shadow,
			"S (Shadows) must affect {mode:?}"
		);
	}
	renderer.close()
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn msaa_sample_count_switch_recreates_targets_and_pipelines() -> crate::Result<()> {
	use super::StudioLighting;
	use crate::{
		Color, DeviceSelection, Runtime,
		render::{
			Camera, GlbDisplayMode, Renderer, RendererConfig, ScenePostConfig, compile_scene_packets,
			load_glb,
		},
		vlm::Vec3,
	};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let host = load_glb(concat!(
		env!("CARGO_MANIFEST_DIR"),
		"/test/fixtures/render/static-inspection.glb"
	))?;
	let (mesh, _) = compile_scene_packets(host.scene())?;
	let asset = host.upload(&runtime)?;
	let renderer = Renderer::new(
		&runtime,
		RendererConfig {
			width: 192,
			height: 128,
			clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
			max_vertex_count: mesh.vertices.len() as u32,
			max_index_count: mesh.indices.len() as u32,
			max_materials_per_scene: 2,
			target_slot_count: 1,
			..Default::default()
		},
	)?;
	let camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 3.0,
			z: 6.0,
		},
		Vec3::default(),
		35.0,
		192.0 / 128.0,
		0.1,
		25.0,
	);
	let render = |msaa_samples| -> crate::Result<Vec<u8>> {
		renderer.collect()?;
		renderer.begin_model_viewport(
			&asset,
			&camera,
			GlbDisplayMode::Shaded,
			None,
			&ScenePostConfig {
				enabled: false,
				msaa_samples,
				..Default::default()
			},
			StudioLighting::default(),
			Default::default(),
		)?;
		renderer.submit_frame()?.consume_readback()
	};

	// Every supported count renders; each switch recreates the multisample
	// attachments and lazily builds that count's pipelines.
	for count in renderer.supported_msaa_samples() {
		let frame = render(count)?;
		assert_eq!(frame.len(), 192 * 128 * 4);
	}
	// An unsupported request clamps down instead of failing; 1× renders after
	// multisampled frames reuse the same target.
	if !renderer.supported_msaa_samples().contains(&64) {
		render(64)?;
	}
	render(1)?;
	renderer.close()
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn emissive_proxy_lights_ssgi_and_bloom_illuminate_nearby_surfaces() -> crate::Result<()> {
	use super::StudioLighting;
	use crate::{
		Color, DeviceSelection, Runtime,
		render::{
			Camera, GlbDisplayMode, Material, Renderer, RendererConfig, ScenePostConfig,
			compile_scene_packets, load_glb,
		},
		vlm::Vec3,
	};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let host = load_glb(concat!(
		env!("CARGO_MANIFEST_DIR"),
		"/test/fixtures/render/static-inspection.glb"
	))?;
	let (mesh, _) = compile_scene_packets(host.scene())?;
	let mut asset = host.upload(&runtime)?;
	let material_ids: Vec<_> = asset
		.scene()
		.materials
		.iter()
		.filter(|entry| matches!(entry.data, Material::Surface(_)))
		.map(|entry| entry.id)
		.collect();
	assert!(
		material_ids.len() >= 2,
		"static-inspection.glb must expose at least two surface materials"
	);
	// Make material 0 (front-facing quads at z = 0.25) a neutral matte receiver
	// and material 1 (double-sided quads) a bright orange-red emitter placed in
	// front of the receiver along +Z so proxy lights, SSGI bounce, and HDR bloom
	// are each independently observable.
	{
		let receiver = asset
			.surface_material_mut(material_ids[0])
			.expect("receiver surface material");
		receiver.base_color = [0.9, 0.9, 0.9];
		receiver.base_color_texture = None;
		receiver.roughness = 0.85;
		receiver.metalness = 0.0;
		receiver.emission_color = [0.0, 0.0, 0.0];
		receiver.emission_scale = 0.0;
	}
	{
		let emitter = asset
			.surface_material_mut(material_ids[1])
			.expect("emitter surface material");
		emitter.base_color = [0.05, 0.05, 0.05];
		emitter.base_color_texture = None;
		emitter.emission_color = [1.0, 0.25, 0.05];
		emitter.emission_scale = 5.0;
	}
	// Shift the emitter quads forward along +Z and slightly up so they sit in
	// the +N hemisphere of the front-facing receiver quads without occluding them.
	for node_index in 0..asset.scene().nodes.len() {
		let uses_emitter = asset.scene().nodes[node_index].mesh.0 == 2;
		if uses_emitter {
			let node = asset.node_mut(node_index).expect("emitter node");
			let mut pos = node.local_transform.position();
			pos.y += 0.35;
			pos.z += 0.95;
			node.local_transform.set_position(pos);
		}
	}

	let renderer = Renderer::new(
		&runtime,
		RendererConfig {
			width: 192,
			height: 128,
			clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
			max_vertex_count: mesh.vertices.len() as u32,
			max_index_count: (mesh.indices.len() * 2) as u32,
			max_materials_per_scene: material_ids.len() as u32 + 1,
			target_slot_count: 1,
			..Default::default()
		},
	)?;
	let camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 3.0,
			z: 6.0,
		},
		Vec3::default(),
		35.0,
		192.0 / 128.0,
		0.1,
		25.0,
	);
	let dark_studio = |emissive_lights: bool| StudioLighting {
		key: 0.0,
		fill: 0.0,
		rim: 0.0,
		dome: 0.0,
		shadows: false,
		ground_shadows: false,
		use_all_lights: Some(true),
		emissive_lights,
		..StudioLighting::default()
	};
	let base_post = ScenePostConfig {
		enabled: true,
		tone_mapping: true,
		vignette: 0.0,
		chromatic_aberration: 0.0,
		ambient_occlusion: false,
		bloom: 0.0,
		indirect_lighting: false,
		..Default::default()
	};
	let render = |mode, post: ScenePostConfig, studio: StudioLighting| -> crate::Result<Vec<u8>> {
		renderer.collect()?;
		renderer.begin_model_viewport(
			&asset,
			&camera,
			mode,
			None,
			&post,
			studio,
			Default::default(),
		)?;
		renderer.submit_frame()?.consume_readback()
	};
	let channel_sums = |rgba: &[u8]| -> (u64, u64, u64) {
		rgba
			.as_chunks::<4>()
			.0
			.iter()
			.fold((0, 0, 0), |(r, g, b), px| {
				(
					r + u64::from(px[0]),
					g + u64::from(px[1]),
					b + u64::from(px[2]),
				)
			})
	};

	// 1. Emissive proxy lights illuminate nearby non-emissive surfaces in both
	// Rendered and Shaded (with L=on) modes.
	let rendered_no_proxy = render(GlbDisplayMode::Rendered, base_post, dark_studio(false))?;
	let rendered_with_proxy = render(GlbDisplayMode::Rendered, base_post, dark_studio(true))?;
	let (r0, _, b0) = channel_sums(&rendered_no_proxy);
	let (r1, _, b1) = channel_sums(&rendered_with_proxy);
	assert!(
		r1 > r0 + 5000 && (r1 - r0) > (b1 - b0),
		"emissive proxy lights must warm-illuminate nearby surfaces in Rendered mode \
		 (no_proxy=({r0},{b0}), with_proxy=({r1},{b1}))"
	);

	let shaded_no_proxy = render(GlbDisplayMode::Shaded, base_post, dark_studio(false))?;
	let shaded_with_proxy = render(GlbDisplayMode::Shaded, base_post, dark_studio(true))?;
	assert_ne!(
		shaded_no_proxy, shaded_with_proxy,
		"emissive proxy lights must also illuminate Shaded mode when L is active"
	);

	// 2. Screen-space 1-bounce indirect lighting (SSGI) transfers radiance from
	// bright emitters to nearby surfaces even with proxy lights disabled.
	let ssgi_post = ScenePostConfig {
		indirect_lighting: true,
		indirect_strength: 1.5,
		indirect_radius: 2.0,
		..base_post
	};
	let rendered_with_ssgi = render(GlbDisplayMode::Rendered, ssgi_post, dark_studio(false))?;
	let (r_ssgi, _, b_ssgi) = channel_sums(&rendered_with_ssgi);
	assert!(
		r_ssgi > r0 + 500 && (r_ssgi - r0) > (b_ssgi - b0),
		"SSGI must bounce orange emitter radiance onto nearby geometry \
		 (no_ssgi=({r0},{b0}), with_ssgi=({r_ssgi},{b_ssgi}))"
	);

	// 3. Multi-mip HDR bloom produces soft glow on transparent background pixels
	// outside the emitter silhouette.
	let bloom_post = ScenePostConfig {
		bloom: 0.45,
		bloom_threshold: 1.0,
		..base_post
	};
	let rendered_with_bloom = render(GlbDisplayMode::Rendered, bloom_post, dark_studio(false))?;
	let halo_pixels = rendered_no_proxy
		.as_chunks::<4>()
		.0
		.iter()
		.zip(rendered_with_bloom.as_chunks::<4>().0.iter())
		.filter(|(plain, bloom)| plain[3] == 0 && bloom[0] > 0 && bloom[3] > 0)
		.count();
	assert!(
		halo_pixels > 20,
		"HDR bloom must cast visible glow outside the emissive silhouette (halo_pixels={halo_pixels})"
	);

	renderer.close()
}

#[test]
fn navigation_cube_orbit_animations_handle_poles_roll_home_and_ortho() -> crate::Result<()> {
	use super::{Aabb, CameraNavigationConfig, Orbit, Vec3};
	use crate::render::CameraProjection;
	use std::time::{Duration, Instant};

	let bounds = Aabb {
		min: Vec3 {
			x: -1.0,
			y: -1.0,
			z: -1.0,
		},
		max: Vec3 {
			x: 1.0,
			y: 1.0,
			z: 1.0,
		},
	};
	let mut orbit = Orbit::fit(
		bounds,
		16.0 / 9.0,
		Vec3 {
			x: 0.6,
			y: 0.4,
			z: 1.0,
		},
		bounds,
		(35.0, CameraNavigationConfig::default()),
	)?;
	let home_pos = orbit.camera.position();
	let home_rot = orbit.camera.transform().rotation();

	let finish = |orbit: &mut Orbit| {
		let future = Instant::now() + Duration::from_secs(2);
		assert!(orbit.step_animation_at(future));
		assert!(!orbit.step_animation_at(future));
	};

	// 1. Exact TOP pole view must validate with no gimbal singularity.
	orbit.animate_to_direction([0, 1, 0]);
	finish(&mut orbit);
	orbit.camera.validate()?;
	let top_dir = (orbit.camera.position() - bounds.center())
		.try_normalized()
		.unwrap();
	assert!((top_dir.y - 1.0).abs() < 1e-4, "TOP dir={top_dir:?}");

	// 2. 90° clockwise roll from TOP rotates the horizontal up vector by 90°.
	let up_before = orbit.camera.transform().up();
	orbit.animate_roll(90.0);
	finish(&mut orbit);
	orbit.camera.validate()?;
	let up_after = orbit.camera.transform().up();
	assert!(
		up_before.dot(up_after).abs() < 1e-4,
		"90° roll must produce orthogonal up: before={up_before:?} after={up_after:?}"
	);

	// 3. Diagonal isometric corner bevel (`[1, 1, 1]`).
	orbit.animate_to_direction([1, 1, 1]);
	finish(&mut orbit);
	orbit.camera.validate()?;
	let iso_dir = (orbit.camera.position() - bounds.center())
		.try_normalized()
		.unwrap();
	let expected = Vec3 {
		x: 1.0,
		y: 1.0,
		z: 1.0,
	}
	.try_normalized()
	.unwrap();
	assert!((iso_dir - expected).length() < 1e-4);

	// 4. Perspective <-> Orthographic toggle preserves valid projection + dolly.
	assert_eq!(orbit.camera.projection(), CameraProjection::Perspective);
	orbit.toggle_projection();
	assert_eq!(orbit.camera.projection(), CameraProjection::Orthographic);
	orbit.camera.validate()?;
	orbit.dolly(-0.2);
	orbit.camera.validate()?;
	orbit.toggle_projection();
	assert_eq!(orbit.camera.projection(), CameraProjection::Perspective);
	orbit.camera.validate()?;

	// 5. Home restores the initial fitted 3/4 orientation and position.
	orbit.animate_home();
	finish(&mut orbit);
	assert!((orbit.camera.position() - home_pos).length() < 1e-3);
	assert!(orbit.camera.transform().rotation().dot(home_rot).abs() > 0.9999);
	Ok(())
}
