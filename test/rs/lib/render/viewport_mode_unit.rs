use super::ModelMode;

#[test]
fn joint_sphere_shares_lighting_across_opaque_triangle_edges() -> crate::Result<()> {
	use std::collections::HashMap;

	use crate::{
		core::Skeleton,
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
	use super::{
		CameraNavigationConfig, InputEvent, InputEventKind, Key, PixelRect, SceneDisplayMode,
	};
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
	assert_eq!(model.display_mode(), SceneDisplayMode::Wireframe);
	drop(keep_frame(&model)?);
	drop(retained);
	model.close()
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn ground_shadows_composite_behind_model_with_grid_hidden() -> crate::Result<()> {
	use super::{ShadowMapResolution, StudioLighting};
	use crate::{
		Color, DeviceSelection, Runtime,
		render::{
			Camera, Renderer, RendererConfig, SceneDisplayMode, ScenePostConfig, compile_scene_packets,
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
	let render_at = |camera: &Camera,
	                 resolution,
	                 ground_shadows,
	                 softness,
	                 anti_aliasing,
	                 mode|
	 -> crate::Result<Vec<u8>> {
		renderer.collect()?;
		renderer.begin_model_viewport(
			&asset,
			camera,
			mode,
			None,
			&ScenePostConfig {
				enabled: false,
				tone_mapping: false,
				exposure_auto: false,
				exposure: 11.0,
				msaa_samples: if anti_aliasing { 4 } else { 1 },
				..Default::default()
			},
			StudioLighting {
				ground_shadows,
				ground_shadow_softness: softness,
				shadow_map_resolution: resolution,
				..Default::default()
			},
			Default::default(),
		)?;
		renderer.submit_frame()?.consume_readback()
	};
	let render = |ground_shadows, softness, anti_aliasing, mode| {
		render_at(
			&camera,
			ShadowMapResolution::K1,
			ground_shadows,
			softness,
			anti_aliasing,
			mode,
		)
	};
	for anti_aliasing in [false, true] {
		let without = render(false, 5.0, anti_aliasing, SceneDisplayMode::Rendered)?;
		let with = render(true, 5.0, anti_aliasing, SceneDisplayMode::Rendered)?;
		let sharp = render(true, 0.0, anti_aliasing, SceneDisplayMode::Rendered)?;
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
		render(false, 0.0, true, SceneDisplayMode::Textured)?,
		render(true, 5.0, true, SceneDisplayMode::Textured)?,
		"inspection modes must bypass the catcher"
	);
	let perspective =
		Camera::new_perspective(camera.position(), Vec3::default(), 40.0, 1.5, 0.1, 25.0);
	let perspective_alpha = |resolution, enabled| -> crate::Result<Vec<u8>> {
		Ok(
			render_at(
				&perspective,
				resolution,
				enabled,
				5.0,
				false,
				SceneDisplayMode::Rendered,
			)?
			.as_chunks::<4>()
			.0
			.iter()
			.map(|pixel| pixel[3])
			.collect(),
		)
	};
	let bare = perspective_alpha(ShadowMapResolution::K1, false)?;
	let first = perspective_alpha(ShadowMapResolution::K1, true)?;
	assert!(
		bare
			.iter()
			.zip(&first)
			.any(|(&bare, &shadow)| bare == 0 && shadow > 16)
	);
	for resolution in renderer
		.supported_shadow_map_resolutions()
		.into_iter()
		.skip(1)
	{
		let resized = perspective_alpha(resolution, true)?;
		assert_ne!(
			first, resized,
			"{resolution:?} must change the catcher filter footprint"
		);
		assert!(
			bare
				.iter()
				.zip(&resized)
				.any(|(&bare, &shadow)| bare == 0 && shadow > 16)
		);
	}
	assert_eq!(first, perspective_alpha(ShadowMapResolution::K1, true)?);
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
			let mut transform = Transform::new();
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
			Camera, Renderer, RendererConfig, SceneDisplayMode, ScenePostConfig, compile_scene_packets,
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
		SceneDisplayMode::Rendered,
		SceneDisplayMode::Shaded,
		SceneDisplayMode::Textured,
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
	for mode in [SceneDisplayMode::Wireframe, SceneDisplayMode::BaseColor] {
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
	for mode in [SceneDisplayMode::Shaded, SceneDisplayMode::Textured] {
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
			Camera, Renderer, RendererConfig, SceneDisplayMode, ScenePostConfig, compile_scene_packets,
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
			SceneDisplayMode::Shaded,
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

fn emissive_viewport_fixture(
	runtime: &crate::Runtime,
	emitter_position: crate::vlm::Vec3,
) -> crate::Result<(
	crate::render::SceneModel,
	crate::render::Renderer<'_>,
	crate::render::MaterialId,
)> {
	use crate::{
		Color, Transform,
		render::{Material, Renderer, RendererConfig, compile_scene_packets, load_glb},
	};

	let host = load_glb(concat!(
		env!("CARGO_MANIFEST_DIR"),
		"/test/fixtures/render/static-inspection.glb"
	))?;
	let (mesh, _) = compile_scene_packets(host.scene())?;
	let mut asset = host.upload(runtime)?;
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
	// Keep one instance of each panel, with the emitter facing the receiver.
	let mut kept_receiver = false;
	let mut kept_emitter = false;
	for index in 0..asset.scene().nodes.len() {
		let node = asset.node_mut(index).expect("fixture node");
		node.local_transform = Transform::new();
		if node.mesh.0 == 0 {
			continue;
		}
		if node.material == Some(material_ids[1]) {
			node.visible = !kept_emitter;
			kept_emitter = true;
			node.local_transform.set_position(emitter_position);
		} else {
			node.visible = !kept_receiver;
			kept_receiver = true;
		}
	}
	assert!(kept_emitter && kept_receiver);

	let renderer = Renderer::new(
		runtime,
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
	Ok((asset, renderer, material_ids[1]))
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn emissive_proxy_lights_ssgi_and_bloom_illuminate_nearby_surfaces() -> crate::Result<()> {
	use super::StudioLighting;
	use crate::{
		DeviceSelection, Runtime,
		render::{Camera, SceneDisplayMode, ScenePostConfig},
		vlm::Vec3,
	};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let (asset, renderer, _) = emissive_viewport_fixture(
		&runtime,
		Vec3 {
			x: 0.8,
			y: 0.0,
			z: 0.43,
		},
	)?;
	let camera = Camera::new_perspective(
		Vec3 {
			x: 0.35,
			y: 0.0,
			z: 3.0,
		},
		Vec3 {
			x: 0.35,
			y: 0.0,
			z: 0.0,
		},
		45.0,
		1.5,
		0.05,
		10.0,
	);
	let dark_studio = |emissive_lights: bool| StudioLighting {
		env: crate::EnvironmentLight {
			intensity: 0.0,
			studio: crate::StudioSkyLight {
				key: 0.0,
				fill: 0.0,
				rim: 0.0,
				..crate::StudioSkyLight::new()
			},
			..crate::EnvironmentLight::new()
		},
		shadows: false,
		ground_shadows: false,
		use_all_lights: Some(true),
		emissive_lights,
		..StudioLighting::default()
	};
	let base_post = ScenePostConfig {
		enabled: true,
		tone_mapping: true,
		exposure_auto: false,
		exposure: 10.0,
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
	let rendered_no_proxy = render(SceneDisplayMode::Rendered, base_post, dark_studio(false))?;
	let rendered_with_proxy = render(SceneDisplayMode::Rendered, base_post, dark_studio(true))?;
	let (r0, _, b0) = channel_sums(&rendered_no_proxy);
	let (r1, _, b1) = channel_sums(&rendered_with_proxy);
	assert!(
		r1 > r0 + 5000 && (r1 - r0) > (b1 - b0),
		"emissive proxy lights must warm-illuminate nearby surfaces in Rendered mode \
		 (no_proxy=({r0},{b0}), with_proxy=({r1},{b1}))"
	);

	let shaded_post = ScenePostConfig {
		exposure: 0.0,
		..base_post
	};
	let shaded_no_proxy = render(SceneDisplayMode::Shaded, shaded_post, dark_studio(false))?;
	let shaded_with_proxy = render(SceneDisplayMode::Shaded, shaded_post, dark_studio(true))?;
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
	let rendered_with_ssgi = render(SceneDisplayMode::Rendered, ssgi_post, dark_studio(false))?;
	let (r_ssgi, _, b_ssgi) = channel_sums(&rendered_with_ssgi);

	// 3. Multi-mip HDR bloom produces soft glow on transparent background pixels
	// outside the emitter silhouette.
	let bloom_post = ScenePostConfig {
		bloom: 0.45,
		bloom_threshold: 1.0,
		..base_post
	};
	let rendered_with_bloom = render(SceneDisplayMode::Rendered, bloom_post, dark_studio(false))?;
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

	assert!(
		r_ssgi > r0 + 500 && (r_ssgi - r0) > (b_ssgi - b0),
		"SSGI must bounce orange emitter radiance onto nearby geometry \
		 (no_ssgi=({r0},{b0}), with_ssgi=({r_ssgi},{b_ssgi}))"
	);
	renderer.close()
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn physical_viewport_keeps_emissive_bounce_visible() -> crate::Result<()> {
	use super::StudioLighting;
	use crate::{
		DeviceSelection, Runtime,
		render::{Camera, SceneDisplayMode, ScenePostConfig},
		vlm::Vec3,
	};
	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	// Put the emitter behind the camera to isolate world-space transport.
	let (mut asset, renderer, emission_material) = emissive_viewport_fixture(
		&runtime,
		Vec3 {
			x: -0.3,
			y: 0.0,
			z: 1.3,
		},
	)?;
	let camera = Camera::new_perspective(
		Vec3 {
			x: -0.2,
			y: 0.0,
			z: 0.9,
		},
		Vec3 {
			x: -0.2,
			y: 0.0,
			z: 0.25,
		},
		45.0,
		1.5,
		0.05,
		10.0,
	);
	let mut physical = StudioLighting::default();
	physical.set_environment_kind(crate::EnvironmentLightType::Physical);
	physical.env.show_dome = false;
	physical.sync_environment(&runtime)?;
	let physical_post = ScenePostConfig {
		enabled: false,
		exposure_auto: false,
		exposure: 15.0,
		tone_mapping: false,
		..ScenePostConfig::default()
	};
	let world_gi_post = ScenePostConfig {
		world_gi: true,
		..physical_post
	};
	let render = |asset: &crate::render::SceneModel, post| -> crate::Result<Vec<u8>> {
		renderer.collect()?;
		renderer.begin_model_viewport(
			asset,
			&camera,
			SceneDisplayMode::Rendered,
			None,
			&post,
			physical.clone(),
			Default::default(),
		)?;
		renderer.submit_frame()?.consume_readback()
	};
	let with_emitter = render(&asset, world_gi_post)?;
	let direct = render(&asset, physical_post)?;
	asset
		.surface_material_mut(emission_material)
		.expect("emitter material")
		.emission_scale = 0.0;
	let no_emission = render(&asset, world_gi_post)?;
	assert_eq!(
		direct,
		render(&asset, physical_post)?,
		"an off-screen emitter must not affect direct shading"
	);
	// With no direct sun or emitter bounce (sky dome only + a dark 0.05-albedo
	// facing panel), raising world_gi_strength from 1.0 to 2.5 must not multiply
	// or wash out the sky dome ambient.
	let mut sky_only = physical.clone();
	sky_only.env.physical.sun_intensity = 0.0;
	let render_sky = |post| -> crate::Result<Vec<u8>> {
		renderer.collect()?;
		renderer.begin_model_viewport(
			&asset,
			&camera,
			SceneDisplayMode::Rendered,
			None,
			&post,
			sky_only.clone(),
			Default::default(),
		)?;
		renderer.submit_frame()?.consume_readback()
	};
	let sky_base = render_sky(world_gi_post)?;
	let sky_boosted = render_sky(ScenePostConfig {
		world_gi_strength: 2.5,
		..world_gi_post
	})?;
	let (mut covered, mut sky_wash_delta) = (0_u64, 0_u64);
	for (base, boosted) in sky_base
		.as_chunks::<4>()
		.0
		.iter()
		.zip(sky_boosted.as_chunks::<4>().0)
	{
		if base[3] == 255 {
			covered += 1;
			sky_wash_delta += u64::from(boosted[0].abs_diff(base[0]))
				+ u64::from(boosted[1].abs_diff(base[1]))
				+ u64::from(boosted[2].abs_diff(base[2]));
		}
	}
	assert!(
		covered > 100 && sky_wash_delta < covered * 12,
		"raising world_gi_strength to 2.5 must not wash out sky ambient (covered={covered}, total_rgb_delta={sky_wash_delta})"
	);
	let lit_receivers = with_emitter
		.as_chunks::<4>()
		.0
		.iter()
		.zip(no_emission.as_chunks::<4>().0)
		.filter(|&(lit, unlit)| {
			let red = i16::from(lit[0]) - i16::from(unlit[0]);
			let blue = i16::from(lit[2]) - i16::from(unlit[2]);
			unlit[3] == 255 && red >= 2 && red - blue >= 2
		})
		.count();
	assert!(
		lit_receivers > 20,
		"expected visible warm GI under Physical daylight, got {lit_receivers} receiving pixels; center: lit {:?}, unlit {:?}, direct {:?}",
		&with_emitter[(64 * 192 + 96) * 4..(64 * 192 + 97) * 4],
		&no_emission[(64 * 192 + 96) * 4..(64 * 192 + 97) * 4],
		&direct[(64 * 192 + 96) * 4..(64 * 192 + 97) * 4],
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

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn auto_exposure_does_not_blow_out_a_visible_dome_behind_a_dark_subject() -> crate::Result<()> {
	use super::StudioLighting;
	use crate::{
		DeviceSelection, EnvironmentLightType, Runtime,
		render::{Camera, SceneDisplayMode, ScenePostConfig},
		vlm::Vec3,
	};
	use std::rc::Rc;

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let (mut asset, renderer, _) = emissive_viewport_fixture(
		&runtime,
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 8.0,
		},
	)?;
	let material_ids: Vec<_> = asset
		.scene()
		.materials
		.iter()
		.map(|material| material.id)
		.collect();
	for id in material_ids {
		let material = asset.surface_material_mut(id).expect("fixture material");
		material.base_color = [0.005; 3];
		material.emission_scale = 0.0;
		material.roughness = 1.0;
	}

	let mut studio = StudioLighting::default();
	studio.set_environment_kind(EnvironmentLightType::Image);
	studio.env.show_dome = true;
	// Uniform 1000 cd/m² background: exact luminance regardless of orbit or blur.
	let handle = runtime.handle();
	let storage = handle.create_storage(&[0u8, 0x3c].repeat(32))?;
	studio.image_dome = Some((
		handle.upload_native_hdr_image(&storage, 4, 2)?,
		1.0,
		Rc::new(crate::render::renderer::gi::GiDomeMap::from_pixels(
			vec![1.0; 24],
			4,
			2,
			0.0,
		)),
	));
	let camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 6.0,
		},
		Vec3::default(),
		45.0,
		1.5,
		0.05,
		20.0,
	);
	let post = ScenePostConfig {
		enabled: false,
		exposure_auto: true,
		tone_mapping: false,
		..Default::default()
	};
	for frame in 0..8 {
		renderer.collect()?;
		renderer.begin_model_viewport(
			&asset,
			&camera,
			SceneDisplayMode::Rendered,
			None,
			&post,
			studio.clone(),
			Default::default(),
		)?;
		let rgba = renderer.submit_frame()?.consume_readback()?;
		let corner = &rgba[..4];
		assert_eq!(corner[3], 255);
		assert!(
			(115..=145).contains(&corner[0]),
			"frame {frame}: visible dome should stay near the metered midtone, got {corner:?} at exposure {}",
			renderer.resolved_exposure(),
		);
	}
	renderer.close()
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn auto_exposure_physical_converges_without_oscillation() -> crate::Result<()> {
	use super::StudioLighting;
	use crate::{
		DeviceSelection, EnvironmentLightType, Runtime,
		render::{Camera, SceneDisplayMode, ScenePostConfig},
		vlm::Vec3,
	};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let (asset, renderer, _) = emissive_viewport_fixture(
		&runtime,
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 4.0,
		},
	)?;
	let mut studio = StudioLighting::default();
	studio.set_environment_kind(EnvironmentLightType::Physical);
	studio.env.show_dome = true;
	studio.sync_environment(&runtime)?;
	let mut post = ScenePostConfig {
		enabled: true,
		exposure_auto: true,
		bloom: 0.25,
		sun_flare: true,
		..Default::default()
	};
	let mut evs = Vec::with_capacity(10);
	for frame in 0..10 {
		let angle = frame as f32 * 0.03;
		let camera = Camera::new_perspective(
			Vec3 {
				x: angle.sin() * 4.0,
				y: 0.4,
				z: angle.cos() * 4.0,
			},
			Vec3::default(),
			45.0,
			1.5,
			0.05,
			40.0,
		);
		renderer.collect()?;
		renderer.begin_model_viewport(
			&asset,
			&camera,
			SceneDisplayMode::Rendered,
			None,
			&post,
			studio.clone(),
			Default::default(),
		)?;
		let resolved = renderer.resolved_exposure();
		let ev = -resolved.log2();
		// Mirror the live adapted EV into `post.exposure` just like
		// `viewport_mode.rs` does — this must NOT trip `scene_fp` and snap
		// GPU adaptation back to the analytic estimate.
		post.exposure = ev;
		let _rgba = renderer.submit_frame()?.consume_readback()?;
		evs.push(ev);
	}
	for window in evs[5..].windows(2) {
		let delta = (window[1] - window[0]).abs();
		assert!(
			delta < 0.15,
			"Physical auto-exposure should settle without oscillating; EV sequence = {evs:?}"
		);
	}
	renderer.close()
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn environment_dome_follows_source_and_visibility() -> crate::Result<()> {
	use super::StudioLighting;
	use crate::{
		Color, DeviceSelection, Runtime,
		render::{
			Camera, EnvironmentLightType, Renderer, RendererConfig, SceneDisplayMode, ScenePostConfig,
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

	// Camera faces +X at the horizon so the whole frame is dome: top half is
	// upper-hemisphere sky, bottom half the ground fade.
	let camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		},
		Vec3 {
			x: 5.0,
			y: 1.0,
			z: 0.0,
		},
		60.0,
		1.5,
		0.1,
		100.0,
	);
	// Fixed exposure per environment (`ev` in stops): the auto-exposure
	// meter normalizes the dome-intensity and lobe differences this test
	// asserts on by design.
	let sample = |studio: &mut StudioLighting, mode, ev: f32| -> crate::Result<([u8; 4], [u8; 4])> {
		studio.sync_environment(&runtime)?;
		renderer.collect()?;
		renderer.begin_model_viewport(
			&asset,
			&camera,
			mode,
			None,
			&ScenePostConfig {
				enabled: false,
				exposure_auto: false,
				exposure: ev,
				tone_mapping: false,
				msaa_samples: 1,
				..Default::default()
			},
			studio.clone(),
			Default::default(),
		)?;
		let rgba = renderer.submit_frame()?.consume_readback()?;
		let pixel = |y: usize| {
			let offset = (y * 192 + 96) * 4;
			rgba[offset..offset + 4].try_into().unwrap()
		};
		Ok((pixel(8), pixel(96)))
	};

	let mut studio = StudioLighting::default();
	let rendered = SceneDisplayMode::Rendered;
	let textured = SceneDisplayMode::Textured;
	studio.set_environment_kind(EnvironmentLightType::Physical);
	let (physical, _) = sample(&mut studio, rendered, 14.0)?;
	assert_eq!(physical[3], 255);
	assert!(physical[2] > physical[0] && physical[0] > 0, "{physical:?}");

	// Image without an EXR must use the canvas even with Show Dome enabled.
	studio.set_environment_kind(EnvironmentLightType::Image);
	studio.env.show_dome = true;
	assert_eq!(sample(&mut studio, rendered, 0.0)?.0, [0; 4]);
	assert!(!studio.has_environment());

	// Use a uniform linear red panorama so it is distinct from either bake.
	let red_rgba16f = [0, 0x3c, 0, 0, 0, 0, 0, 0x3c];
	let handle = runtime.handle();
	let storage = handle.create_storage(&red_rgba16f.repeat(8))?;
	studio.image_dome = Some((
		handle.upload_native_hdr_image(&storage, 4, 2)?,
		1.0,
		std::rc::Rc::new(crate::render::renderer::gi::GiDomeMap::from_pixels(
			[1.0, 0.0, 0.0].repeat(8),
			4,
			2,
			0.0,
		)),
	));
	let (image, _) = sample(&mut studio, rendered, 0.0)?;
	// Tone mapping can desaturate the red highlight at full dome intensity.
	assert_eq!(image[3], 255);
	assert!(image[0] > image[1], "{image:?}");
	assert_eq!(image[1], image[2]);
	studio.env.intensity = 0.35;
	let (dimmed, _) = sample(&mut studio, rendered, 0.0)?;
	assert!(image[0] > dimmed[0], "{image:?} vs {dimmed:?}");
	assert_eq!(dimmed[1..], [0, 0, 255]);
	studio.env.intensity = 1.0;

	studio.set_environment_kind(EnvironmentLightType::Studio);
	assert!(studio.env.show_dome);
	studio.env.show_dome = true;
	let (sky, ground) = sample(&mut studio, rendered, 8.0)?;
	assert_eq!(sky[3], 255);
	assert!(sky[0] > ground[0], "{sky:?} vs {ground:?}");
	assert_ne!(sky, image);
	let baked = studio.baked_dome.as_ref().unwrap().1.clone();

	studio.env.show_dome = false;
	assert_eq!(sample(&mut studio, rendered, 8.0)?.0, [0; 4]);
	studio.env.show_dome = true;
	assert_eq!(sample(&mut studio, textured, 8.0)?, (sky, ground));

	let original_rig = studio.env.studio;
	let neutral_rig = crate::StudioSkyLight {
		key_color: [1.0, 0.0, 0.0],
		fill_color: [0.0, 1.0, 0.0],
		rim_color: [0.0, 0.0, 1.0],
		key_lobe_intensity: 0.0,
		fill_lobe_intensity: 0.0,
		rim_lobe_intensity: 0.0,
		..original_rig
	};
	studio.env.blur = 1.0;
	studio.env.studio = neutral_rig;
	let (untinted, _) = sample(&mut studio, textured, 8.0)?;
	for (channel, rig) in [
		crate::StudioSkyLight {
			key_lobe_intensity: 1000.0,
			..neutral_rig
		},
		crate::StudioSkyLight {
			fill_lobe_intensity: 1000.0,
			..neutral_rig
		},
		crate::StudioSkyLight {
			rim_lobe_intensity: 1000.0,
			..neutral_rig
		},
	]
	.into_iter()
	.enumerate()
	{
		studio.env.studio = rig;
		let (tinted, _) = sample(&mut studio, textured, 8.0)?;
		assert!(
			tinted[channel] > untinted[channel],
			"{untinted:?} vs {tinted:?}"
		);
		for other in (0..4).filter(|&other| other != channel) {
			assert_eq!(tinted[other], untinted[other], "{untinted:?} vs {tinted:?}");
		}
	}
	studio.env.studio = original_rig;
	studio.env.blur = 0.0;
	assert!(std::rc::Rc::ptr_eq(
		&studio.baked_dome.as_ref().unwrap().1,
		&baked
	));

	studio.set_environment_kind(EnvironmentLightType::Physical);
	assert_eq!(sample(&mut studio, textured, 14.0)?.0, physical);
	studio.set_environment_kind(EnvironmentLightType::Image);
	assert!(studio.env.show_dome);
	studio.use_all_lights = Some(false);
	assert_eq!(sample(&mut studio, rendered, 0.0)?.0, image);
	studio.env.show_dome = false;
	assert_eq!(sample(&mut studio, rendered, 0.0)?.0, [0; 4]);

	// With the grid and vignette off, the Viewer must still submit a
	// background-only frame, then clear it when Show Dome is switched off.
	let mut viewport = ModelMode::open_empty(
		&runtime,
		crate::ui::PixelRect {
			x: 0,
			y: 0,
			w: 192,
			h: 128,
		},
		Default::default(),
		None,
	)?;
	{
		let mut view = viewport.content.view();
		if let Some(frame) = view.frame.take() {
			frame.producer().wait()?;
		}
		view.show_grid = false;
		view.post.vignette = 0.0;
		view.studio.env.show_dome = true;
		view.dirty = true;
	}
	viewport.update_frame()?;
	{
		let mut view = viewport.content.view();
		let rgba = view
			.frame
			.take()
			.expect("dome-only frame")
			.consume_readback()?;
		assert_eq!(rgba[3], 255);
		view.studio.env.show_dome = false;
		view.dirty = true;
	}
	viewport.update_frame()?;
	assert!(viewport.content.view().frame.is_none());
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn model_import_merges_repeated_files_under_namespaces() -> crate::Result<()> {
	use std::path::Path;

	use super::{PixelRect, Runtime};

	let runtime = Runtime::builder()
		.devices(crate::DeviceSelection::Index(0))
		.build()?;
	let path =
		Path::new(env!("CARGO_MANIFEST_DIR")).join("test/fixtures/render/static-inspection.glb");
	let rect = PixelRect::new(0, 0, 320, 240);
	let mut model = ModelMode::open(&runtime, &path, rect, Default::default(), None)?;
	let nodes = model.content.view().asset.scene().nodes.len();
	let bounds = model.content.view().bounds;
	model.import_model(&path)?;
	model.import_model(&path)?;
	{
		let view = model.content.view();
		assert_eq!(view.asset.scene().nodes.len(), nodes * 3);
		assert!(
			view.asset.scene().nodes[nodes..nodes * 2]
				.iter()
				.all(|node| node.name.starts_with("static_inspection:")),
			"first import is not under the file namespace"
		);
		assert!(
			view.asset.scene().nodes[nodes * 2..]
				.iter()
				.all(|node| node.name.starts_with("static_inspection_2:")),
			"second import did not get a suffixed namespace"
		);
	}
	model.update_frame()?;
	// Importing the same file again keeps the existing bounds (same geometry).
	assert_eq!(model.content.view().bounds, bounds);
	model.close()
}

#[test]
fn scene_camera_seeds_orbit_view() -> crate::Result<()> {
	use super::{Aabb, CameraNavigationConfig, Orbit, Vec3};
	use crate::{
		Transform,
		render::{Scene, SceneCamera, SceneMeshId, SceneNode, SceneNodeId, SceneProjection},
	};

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

	// Camera at (0, 2, 5), pitched so −Z passes the origin.
	let mut cam_node = SceneNode {
		id: SceneNodeId(1),
		name: "shot".into(),
		parent: SceneNodeId(0),
		mesh: SceneMeshId(0),
		material: None,
		local_transform: Transform::new(),
		visible: true,
	};
	cam_node.local_transform.set_position(Vec3 {
		x: 0.0,
		y: 2.0,
		z: 5.0,
	});
	let pitch = (-(2.0_f32 / 5.0)).atan().to_degrees();
	cam_node.local_transform.set_rotation_degrees(
		Vec3 {
			x: pitch,
			y: 0.0,
			z: 0.0,
		},
		crate::vlm::RotationOrder::Xyz,
	);
	let scene = Scene {
		nodes: vec![cam_node],
		..Scene::default()
	};
	let scene_cam = SceneCamera {
		node: SceneNodeId(1),
		name: "shot".into(),
		projection: SceneProjection::Perspective,
		focal_length_mm: 35.0,
		sensor_width_mm: 24.0,
		sensor_height_mm: 18.0,
		clip_near: 0.5,
		clip_far: 500.0,
	};
	orbit.apply_scene_camera(&scene, &scene_cam)?;

	let pos = orbit.camera.position();
	assert!(
		(pos
			- Vec3 {
				x: 0.0,
				y: 2.0,
				z: 5.0
			})
		.length()
			< 1.0e-5
	);
	// View direction (camera-forward = local −Z) aims at the origin.
	let view = orbit.camera.transform().forward();
	let aim = (Vec3::default() - pos)
		.try_normalized()
		.ok_or(crate::Error::invalid_argument("zero aim"))?;
	assert!((view - aim).length() < 1.0e-3);
	// Lens: fov_y = 2·atan(sensor_h / (2·focal)).
	let expected_fov = (2.0_f32 * (18.0_f32 / 70.0).atan()).to_degrees();
	assert!((orbit.camera.effective_fov_y() - expected_fov).abs() < 1.0e-3);
	// The pivot lands one fit radius ahead along the view direction.
	assert!(orbit.pivot.z < 5.0);
	assert!((orbit.pivot - (pos + view * orbit.radius)).length() < 1.0e-4);

	// A dangling node reference errors rather than guessing.
	let mut orphan = scene_cam.clone();
	orphan.node = SceneNodeId(9);
	assert!(orbit.apply_scene_camera(&scene, &orphan).is_err());
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn gpu_instanced_skeleton_overlay_renders_joints_and_bones() -> crate::Result<()> {
	use super::{
		SceneSelectionHighlight, SkeletonOverlayOptions, StudioLighting, build_skeleton_overlay_payload,
	};
	use crate::{
		Color, DeviceSelection, Runtime,
		core::Skeleton,
		render::{
			Camera, Renderer, RendererConfig, Scene, SceneAnimation, SceneDisplayMode, ScenePostConfig,
			SceneSkeleton,
		},
		vlm::{Mat4, Vec3},
	};
	let runtime = Runtime::builder()
		.devices(DeviceSelection::Index(0))
		.build()?;
	let mut child_local = Mat4::identity();
	child_local.m[3][1] = 1.0;
	let (skeleton, _) = Skeleton::from_usd_paths(
		1,
		"Rig",
		&["root".into(), "root/child".into()],
		None,
		Some(&[Mat4::identity(), child_local]),
	)?;
	let mut animation = SceneAnimation::default();
	animation.skeletons.push(SceneSkeleton {
		skeleton,
		root_node: None,
		joint_nodes: vec![Some(0), Some(1)],
		joint_display_radii: vec![0.12, 0.12],
		rest_scale: 1.0,
		joint_bind_frames: Vec::new(),
		active_clip: None,
	});
	animation.finalize(&Scene::default());

	let mut camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 0.5,
			z: 3.0,
		},
		Vec3 {
			x: 0.0,
			y: 0.5,
			z: 0.0,
		},
		45.0,
		1.0,
		0.1,
		50.0,
	);
	camera.look_at(Vec3 {
		x: 0.0,
		y: 0.5,
		z: 0.0,
	});

	let mut opts = SkeletonOverlayOptions::new();
	opts.primary_node = Some(0);
	opts.show_joint_axes = true;
	let payload = build_skeleton_overlay_payload(&animation, &camera, 1.0, opts)
		.expect("non-empty skeleton overlay payload");
	assert_eq!(payload.sphere_instances.len(), 2);
	assert_eq!(payload.bone_instances.len(), 1);
	assert!(!payload.line_vertices.is_empty());

	let asset = crate::render::load_glb(
		std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
			.join("test/fixtures/render/static-inspection.glb"),
	)?
	.upload(&runtime)?;
	let renderer = Renderer::new(
		&runtime,
		RendererConfig {
			width: 128,
			height: 128,
			target_slot_count: 1,
			max_vertex_count: 1024,
			max_index_count: 4096,
			max_materials_per_scene: 4,
			clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
			..Default::default()
		},
	)?;
	let mut studio = StudioLighting::for_model_viewport();
	studio.sync_environment(&runtime)?;
	renderer.begin_model_viewport_with_overlay(
		&asset,
		&camera,
		SceneDisplayMode::Shaded,
		None,
		&ScenePostConfig::default(),
		studio,
		SceneSelectionHighlight::default(),
		Some(payload),
	)?;
	let frame = renderer.submit_frame()?;
	assert!(frame.has_gpu_overlay());
	let pixels = frame.consume_readback()?;
	let lit_pixels = pixels
		.as_chunks::<4>()
		.0
		.iter()
		.filter(|px| px[3] > 200 && (px[0] > 40 || px[1] > 40 || px[2] > 40))
		.count();
	assert!(
		lit_pixels > 50,
		"expected GPU instanced skeleton overlay pixels, got {lit_pixels}"
	);
	renderer.close()?;
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn gpu_instanced_joint_sphere_renders_three_wireframe_rings_only() -> crate::Result<()> {
	use super::{
		SceneSelectionHighlight, SkeletonOverlayOptions, StudioLighting, build_skeleton_overlay_payload,
	};
	use crate::{
		Color, DeviceSelection, Runtime,
		core::Skeleton,
		render::{
			Camera, Renderer, RendererConfig, Scene, SceneAnimation, SceneDisplayMode, ScenePostConfig,
			SceneSkeleton,
		},
		vlm::{Mat4, Vec3},
	};
	let runtime = Runtime::builder()
		.devices(DeviceSelection::Index(0))
		.build()?;
	let (skeleton, _) = Skeleton::from_usd_paths(
		1,
		"SingleJoint",
		&["root".into()],
		None,
		Some(&[Mat4::identity()]),
	)?;
	let mut animation = SceneAnimation::default();
	animation.skeletons.push(SceneSkeleton {
		skeleton,
		root_node: None,
		joint_nodes: vec![Some(0)],
		joint_display_radii: vec![0.45],
		rest_scale: 1.0,
		joint_bind_frames: Vec::new(),
		active_clip: None,
	});
	animation.finalize(&Scene::default());
	animation.skeletons[0].joint_display_radii = vec![0.45];

	let mut camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 1.8,
		},
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 0.0,
		},
		45.0,
		1.0,
		0.1,
		50.0,
	);
	camera.look_at(Vec3 {
		x: 0.0,
		y: 0.0,
		z: 0.0,
	});

	let opts = SkeletonOverlayOptions::new();
	let payload = build_skeleton_overlay_payload(&animation, &camera, 1.0, opts)
		.expect("non-empty single-joint overlay payload");
	assert_eq!(payload.sphere_instances.len(), 1);
	assert!(
		payload.sphere_instances[0][19] > 0.5,
		"expected wireframe-on-shaded edge alpha enabled on joint spheres"
	);

	let asset = crate::render::load_glb(
		std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
			.join("test/fixtures/render/static-inspection.glb"),
	)?
	.upload(&runtime)?;
	let renderer = Renderer::new(
		&runtime,
		RendererConfig {
			width: 128,
			height: 128,
			target_slot_count: 1,
			max_vertex_count: 1024,
			max_index_count: 4096,
			max_materials_per_scene: 4,
			clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
			..Default::default()
		},
	)?;
	let mut studio = StudioLighting::for_model_viewport();
	studio.sync_environment(&runtime)?;
	renderer.begin_model_viewport_with_overlay(
		&asset,
		&camera,
		SceneDisplayMode::Shaded,
		None,
		&ScenePostConfig::default(),
		studio,
		SceneSelectionHighlight::default(),
		Some(payload),
	)?;
	let frame = renderer.submit_frame()?;
	assert!(frame.has_gpu_overlay());
	let pixels = frame.consume_readback()?;
	let luma = |x: usize, y: usize| -> u32 {
		let idx = (y * 128 + x) * 4;
		let px = &pixels[idx..idx + 4];
		assert!(px[3] > 200, "expected opaque joint pixel at ({x}, {y})");
		(u32::from(px[0]) + u32::from(px[1]) + u32::from(px[2])) / 3
	};
	// Center (64, 64) lies on both vertical (x = 0) and horizontal (y = 0) rings,
	// (64, 48) lies on the vertical ring, and (48, 64) lies on the horizontal ring.
	let center_ring = luma(64, 64);
	let vertical_ring = luma(64, 48);
	let horizontal_ring = luma(48, 64);
	// Interior quadrant (76, 50) lies on the upper-right lit side away from all 3
	// orthogonal great circles (despite sitting across tessellation slices).
	let shaded_interior = luma(76, 50);
	assert!(
		shaded_interior > center_ring + 45
			&& shaded_interior > vertical_ring + 45
			&& shaded_interior > horizontal_ring + 45,
		"expected dark 3-ring wireframe over bright shaded sphere interior: \
		 center={center_ring}, vert={vertical_ring}, horiz={horizontal_ring}, interior={shaded_interior}"
	);
	// Verify no spurious tessellation slice wireframe darkens the upper-right 45° diagonal.
	for step in 8..=20 {
		let diag_luma = luma(64 + step, 64 - step);
		assert!(
			diag_luma > center_ring + 40,
			"unexpected dark tessellation slice along 45° diagonal at ({}, {}): \
			 diag={diag_luma}, ring={center_ring}",
			64 + step,
			64 - step
		);
	}
	renderer.close()?;
	Ok(())
}
