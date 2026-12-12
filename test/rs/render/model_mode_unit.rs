use super::ModelMode;

impl ModelMode<'_> {
	pub(in crate::viewer) fn orbit_distance(&self) -> f32 {
		let shared = self.shared.borrow();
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
	)?;
	let keep_frame = |model: &ModelMode<'_>| -> crate::Result<_> {
		let shared = model.shared.borrow();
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
		assert!(!model.shared.borrow().dirty);
		retained.push(keep_frame(&model)?);
	}
	model.handle_event(&key_event(Key::Num6), true)?;
	model.update_frame()?;
	assert!(model.shared.borrow().dirty);
	model.handle_event(&key_event(Key::Num4), true)?;
	model.update_frame()?;
	assert!(model.shared.borrow().dirty);

	drop(retained.remove(0));
	model.update_frame()?;
	assert!(!model.shared.borrow().dirty);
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
	let render = |ground_shadows, anti_aliasing, mode| -> crate::Result<Vec<u8>> {
		renderer.collect()?;
		renderer.begin_model_viewport(
			&asset,
			&camera,
			mode,
			None,
			&ScenePostConfig {
				enabled: false,
				anti_aliasing,
				..Default::default()
			},
			StudioLighting {
				ground_shadows,
				..Default::default()
			},
		)?;
		renderer.submit_frame()?.consume_readback()
	};
	for anti_aliasing in [false, true] {
		let without = render(false, anti_aliasing, GlbDisplayMode::Rendered)?;
		let with = render(true, anti_aliasing, GlbDisplayMode::Rendered)?;
		let mut shadowed_canvas = 0;
		let mut opaque_mesh = 0;
		for (before, after) in without
			.as_chunks::<4>()
			.0
			.iter()
			.zip(with.as_chunks::<4>().0)
		{
			assert_eq!(
				before[..3],
				after[..3],
				"black catcher must preserve resolved mesh RGB"
			);
			assert!(after[3] >= before[3]);
			if before[3] == 0 && after[3] > 16 {
				shadowed_canvas += 1;
			}
			if before[3] == 255 {
				assert_eq!(before, after);
				opaque_mesh += 1;
			}
		}
		assert!(
			shadowed_canvas > 20,
			"catcher needs a visible shadow footprint"
		);
		assert!(opaque_mesh > 20, "fixture must have solid model pixels");
	}
	assert_eq!(
		render(false, true, GlbDisplayMode::Textured)?,
		render(true, true, GlbDisplayMode::Textured)?,
		"inspection modes must bypass the catcher"
	);
	renderer.close()
}
