use super::*;

#[test]
#[ignore = "requires Vulkan texture upload and UI raster composition"]
fn live_canvas_preserves_navigation_and_uses_shared_image_channels() -> Result<()> {
	let runtime = Runtime::builder().build()?;
	Runtime::set_default(runtime.clone());
	let config = ViewerConfig {
		mode: ViewerMode::Live,
		show_stats: false,
		show_help: false,
		..Default::default()
	};
	let mut media = MediaState::open(&runtime, &config, None, PixelRect::new(0, 0, 32, 32))?;
	let mut nav = Navigation::new();
	nav.set_viewport_size(320.0, 240.0)?;
	let texture = crate::render::texture_from_rgba8(&[231, 47, 13, 255].repeat(17 * 11), 17, 11)?;
	media.update_live_texture(Some(&texture), &mut nav)?;
	assert_eq!(media.content_size(), Some((17, 11)));
	assert!((nav.zoom() - 320.0 / 17.0).abs() < 0.001);
	nav.pan_by(23.0, -9.0);
	nav.keyboard_zoom_in();
	nav.update(1000.0);
	let navigation = (nav.pan_x(), nav.pan_y(), nav.zoom());
	let replacement = crate::render::texture_from_rgba8(&[231, 47, 13, 255].repeat(17 * 11), 17, 11)?;
	media.update_live_texture(Some(&replacement), &mut nav)?;
	assert_eq!(
		(nav.pan_x(), nav.pan_y(), nav.zoom()),
		navigation,
		"new live frames reset the camera"
	);
	media.handle_event(
		&crate::input::InputEvent {
			kind: InputEventKind::KeyDown,
			key: config.key_red,
			..Default::default()
		},
		&config,
	)?;
	let resized = crate::render::texture_from_rgba8(&[231, 47, 13, 255].repeat(23 * 13), 23, 13)?;
	media.update_live_texture(Some(&resized), &mut nav)?;
	assert_eq!(media.content_size(), Some((23, 13)));
	assert!((nav.zoom() - 320.0 / 23.0).abs() < 0.001);
	assert!(matches!(
		&media,
		MediaState::Live {
			channel_mode: image_mode::ChannelMode::Red,
			..
		}
	));
	let mut ui = Ui::init(&runtime, 320, 240)?;
	ui.begin_frame(16.0);
	render_frame(
		&mut ui,
		&mut media,
		&mut nav,
		&config,
		320,
		240,
		1.0,
		false,
		&mut timeline::TransportState::default(),
	)?;
	ui.end_frame();
	let pixels = ui.render_rgba8()?;
	let center = &pixels[(120 * 320 + 160) * 4..(120 * 320 + 160) * 4 + 4];
	for &channel in &center[..3] {
		assert!(channel.abs_diff(231) <= 1, "{center:?}");
	}
	assert_eq!(center[3], 255);
	ui.close()?;
	Ok(())
}

#[test]
#[ignore = "requires 10-bit Vulkan Video and UI raster composition"]
fn yuv_canvas_matches_rgba_and_keeps_reverse_history() -> Result<()> {
	use crate::video::{VideoPlayer, VideoPlayerConfig};

	let runtime = Runtime::builder()
		.requirements(crate::RuntimeRequirements::default().graphics())
		.build()?;
	Runtime::set_default(runtime.clone());
	let mut ui = Ui::init(&runtime, 1280, 720)?;
	let fixtures = [
		"shibuya_720p_30fps_h265_main10_10bit_420.mp4",
		"shibuya_720p_30fps_av1_main_10bit_420.mp4",
		"shibuya_720p_30fps_vp9_profile2_10bit_420.mp4",
	];
	for fixture in fixtures {
		let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
			.join("sdk/asset/video/clip")
			.join(fixture);
		let config = VideoPlayerConfig::default();
		let mut reference = VideoPlayer::new_native(&runtime, &path, config)?;
		let mut direct = VideoPlayer::new_native(&runtime, &path, config)?;
		direct.enable_canvas_yuv()?;
		let geometry = [
			PixelRect::new(0, 0, 1280, 720),
			PixelRect::new(-23, 31, 997, 557),
			PixelRect::new(-63, -17, 1589, 911),
		];
		let mut first = None;
		for dst in geometry {
			let expected_texture = reference.current_frame_texture()?;
			ui.begin_frame(0.0);
			ui.image_at(&expected_texture, dst)?;
			ui.end_frame();
			let expected = ui.render_rgba8()?;

			let staged = direct.prepare_viewer_frame()?;
			assert!(staged.canvas_planes().is_some(), "{fixture}");
			ui.begin_frame(0.0);
			ui.video_planes_at(&staged, dst)?;
			ui.end_frame();
			let actual = ui.render_rgba8()?;
			assert_eq!(actual.len(), expected.len());
			let largest_error = actual
				.into_iter()
				.zip(expected)
				.map(|(a, b)| a.abs_diff(b))
				.max();
			assert!(
				largest_error <= Some(1),
				"{fixture} at {dst:?}: {largest_error:?}"
			);
			first.get_or_insert(staged);
		}
		let index = direct.current_frame_index()?;
		direct.step_frames(1)?;
		direct.prepare_viewer_frame()?;
		direct.step_frames(-1)?;
		assert_eq!(direct.current_frame_index()?, index);
		let cached = direct.prepare_viewer_frame()?;
		let (cached_planes, _) = cached.canvas_planes().expect("cached YUV frame");
		let (first_planes, _) = first.as_ref().unwrap().canvas_planes().unwrap();
		assert!(cached_planes.same_as(first_planes), "{fixture}");
	}
	Ok(())
}

#[test]
#[ignore = "fixed-clock offscreen canvas throughput experiment"]
fn measure_yuv_canvas_throughput() -> Result<()> {
	use crate::video::{VideoPlayer, VideoPlayerConfig};
	use std::{path::Path, time::Instant};

	let runtime = Runtime::builder()
		.requirements(crate::RuntimeRequirements::default().graphics())
		.build()?;
	Runtime::set_default(runtime.clone());
	let mut ui = Ui::init(&runtime, 1280, 720)?;
	let dst = PixelRect::new(0, 0, 1280, 720);
	let mut measure = |path: &Path, trial: bool| -> Result<f64> {
		let started = Instant::now();
		let mut player = VideoPlayer::new_native(&runtime, path, VideoPlayerConfig::default())?;
		if trial {
			player.enable_canvas_yuv()?;
		}
		for index in 0..60 {
			let frame = player.prepare_viewer_frame()?;
			assert_eq!(frame.canvas_planes().is_some(), trial);
			assert_eq!(player.current_frame_index()?, index);
			ui.begin_frame(0.0);
			if let Some(texture) = frame.as_texture() {
				ui.image_at(texture, dst)?;
			} else {
				ui.video_planes_at(&frame, dst)?;
			}
			ui.end_frame();
			ui.render_rgba8()?;
			if index < 59 {
				player.step_frames(1)?;
			}
		}
		player.close();
		Ok(started.elapsed().as_secs_f64() * 1000.0)
	};

	for codec in ["h265_main10", "av1_main", "vp9_profile2"] {
		let path = Path::new(env!("CARGO_MANIFEST_DIR"))
			.join("sdk/asset/video/clip")
			.join(format!("shibuya_720p_30fps_{codec}_10bit_420.mp4"));
		measure(&path, false)?;
		measure(&path, true)?;
		let mut baseline = Vec::new();
		let mut trial = Vec::new();
		for pair in 0..5 {
			for direct in [pair % 2 != 0, pair % 2 == 0] {
				let elapsed = measure(&path, direct)?;
				if direct {
					trial.push(elapsed);
				} else {
					baseline.push(elapsed);
				}
			}
		}
		for (mode, mut times) in [("texture", baseline), ("yuv_canvas", trial)] {
			times.sort_by(f64::total_cmp);
			let median = times[2];
			let mut deviations: Vec<_> = times.iter().map(|time| (time - median).abs()).collect();
			deviations.sort_by(f64::total_cmp);
			println!(
				"OA_CANVAS_BENCH codec={codec} mode={mode} median_ms={median:.3} mad_ms={:.3} fps={:.1}",
				deviations[2],
				60000.0 / median
			);
		}
	}
	Ok(())
}

#[test]
#[ignore = "requires Vulkan raster and UI composition"]
fn glb_canvas_orbit_resize_and_failed_replacement() -> Result<()> {
	use crate::input::InputEvent;

	let runtime = Runtime::builder()
		.devices(crate::DeviceSelection::Index(0))
		.build()?;
	let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
		.join("test/fixtures/render/static-inspection.glb");
	let mut viewer = Viewer::new_with_path(path.to_string_lossy());
	let mut nav = Navigation::new();
	let mut timeline = timeline::TransportState::default();
	let mut ui = Ui::init_with_style(&runtime, 640, 480, crate::ui::UiStyle::viewer_dark())?;
	let viewport = model_mode::content_rect(640, 480, 1.0);
	let mut media = MediaState::open(&runtime, &viewer.config, None, viewport)?;
	let draw =
		|ui: &mut Ui<'_>, media: &mut MediaState<'_>, config: &ViewerConfig| -> Result<Vec<u8>> {
			let [w, h] = ui.compose_extent().unwrap();
			let MediaState::Model(model) = media else {
				panic!("expected model")
			};
			ui.begin_frame(16.0);
			model.render(ui, model_mode::content_rect(w, h, 1.0), 1.0, config)?;
			ui.end_frame();
			ui.render_rgba8()
		};
	// The first dock layout gives the renderer the actual viewport extent.
	draw(&mut ui, &mut media, &viewer.config)?;
	let original = draw(&mut ui, &mut media, &viewer.config)?;
	assert_eq!(original.len(), 640 * 480 * 4);
	for (key, mode, _, _) in model_mode::DISPLAY_MODES {
		let MediaState::Model(model) = &mut media else {
			panic!("expected model")
		};
		model.handle_event(
			&InputEvent {
				kind: InputEventKind::KeyDown,
				key,
				..Default::default()
			},
			true,
		)?;
		assert_eq!(model.display_mode(), mode);
		let frame = draw(&mut ui, &mut media, &viewer.config)?;
		assert_eq!(frame == original, key == Key::Num6);
	}
	// The dark and gradient canvases are UI layers under the resolved scene.
	// An empty corner must darken in both styles when 7 enables the post chain.
	let press_seven = |media: &mut MediaState<'_>| -> Result<()> {
		let MediaState::Model(model) = media else {
			panic!("expected model")
		};
		model.handle_event(
			&InputEvent {
				kind: InputEventKind::KeyDown,
				key: Key::Num7,
				..Default::default()
			},
			true,
		)
	};
	for background in [
		ViewerCanvasBackground::Gradient,
		ViewerCanvasBackground::Dark,
	] {
		let config = ViewerConfig {
			canvas_background: background,
			show_canvas_grid: false,
			..viewer.config.clone()
		};
		let with_post = draw(&mut ui, &mut media, &config)?;
		press_seven(&mut media)?;
		let without_post = draw(&mut ui, &mut media, &config)?;
		let corner = (76 * 640 + 8) * 4;
		assert!(with_post[corner] + 4 < without_post[corner]);
		press_seven(&mut media)?;
	}
	let MediaState::Model(model) = &mut media else {
		panic!("expected model")
	};
	model.handle_event(
		&InputEvent {
			kind: InputEventKind::KeyDown,
			key: Key::Num6,
			..Default::default()
		},
		true,
	)?;
	assert_eq!(draw(&mut ui, &mut media, &viewer.config)?, original);
	viewer.config.show_canvas_grid = false;
	assert_ne!(draw(&mut ui, &mut media, &viewer.config)?, original);
	viewer.config.show_canvas_grid = true;
	assert_eq!(draw(&mut ui, &mut media, &viewer.config)?, original);
	viewer.open_media_path(
		&runtime,
		&mut media,
		&mut nav,
		&mut timeline,
		&path.with_file_name("nonexistent-viewer-asset.glb"),
		viewport,
	)?;
	assert_eq!(viewer.config.path, path.to_string_lossy());
	assert_eq!(draw(&mut ui, &mut media, &viewer.config)?, original);

	let MediaState::Model(model) = &mut media else {
		panic!("expected model")
	};
	model.handle_event(
		&InputEvent {
			kind: InputEventKind::MouseDown,
			button: 1,
			mouse_x: 120.0,
			mouse_y: 120.0,
			..Default::default()
		},
		true,
	)?;
	model.handle_event(
		&InputEvent {
			kind: InputEventKind::MouseMove,
			mouse_dx: 70.0,
			mouse_dy: 45.0,
			..Default::default()
		},
		true,
	)?;
	model.handle_event(
		&InputEvent {
			kind: InputEventKind::MouseUp,
			button: 1,
			..Default::default()
		},
		true,
	)?;
	let rotated = draw(&mut ui, &mut media, &viewer.config)?;
	assert!(
		original
			.iter()
			.zip(rotated)
			.filter(|(a, b)| **a != *b)
			.count()
			> 2000
	);

	// The dolly has no scene-relative cap: repeated wheel events push the
	// orbit distance far past the fit distance, and the symmetric return
	// restores it. Near/far track the distance so both extremes render.
	let fit_distance = {
		let MediaState::Model(model) = &mut media else {
			panic!("expected model")
		};
		let fit_distance = model.orbit_distance();
		for _ in 0..40 {
			model.handle_event(
				&InputEvent {
					kind: InputEventKind::MouseScroll,
					mouse_x: 120.0,
					mouse_y: 120.0,
					scroll_y: -1.0,
					..Default::default()
				},
				true,
			)?;
		}
		assert!(
			model.orbit_distance() > fit_distance * 100.0,
			"dolly should exceed the fit distance by two orders of magnitude"
		);
		fit_distance
	};
	draw(&mut ui, &mut media, &viewer.config)?;
	{
		let MediaState::Model(model) = &mut media else {
			panic!("expected model")
		};
		for _ in 0..40 {
			model.handle_event(
				&InputEvent {
					kind: InputEventKind::MouseScroll,
					mouse_x: 120.0,
					mouse_y: 120.0,
					scroll_y: 1.0,
					..Default::default()
				},
				true,
			)?;
		}
		let returned = model.orbit_distance();
		assert!(
			(returned / fit_distance - 1.0).abs() < 0.01,
			"dolly-in should restore the fit distance: {returned}"
		);
	}

	// The right dock starts with a 28px tab and a 21px table header.
	let content = model_mode::content_rect(640, 480, 1.0);
	let pane_x = content.x + (content.w as f32 * 0.76) as i32;
	let root_row_x = (pane_x + 34) as f32;
	let root_row_y = (content.y + 28 + 21 + model_mode::VIEWPORT_ROWS.len() as i32 * 21 + 10) as f32;
	for kind in [InputEventKind::MouseDown, InputEventKind::MouseUp] {
		let event = InputEvent {
			kind,
			button: 1,
			mouse_x: root_row_x,
			mouse_y: root_row_y,
			..Default::default()
		};
		ui.route_event(&event);
		let MediaState::Model(model) = &mut media else {
			panic!("expected model")
		};
		model.handle_event(&event, true)?;
		draw(&mut ui, &mut media, &viewer.config)?;
	}
	let toggle_visibility = |media: &mut MediaState<'_>| -> Result<()> {
		let MediaState::Model(model) = media else {
			panic!("expected model")
		};
		model.handle_event(
			&InputEvent {
				kind: InputEventKind::KeyDown,
				key: Key::H,
				..Default::default()
			},
			true,
		)
	};
	toggle_visibility(&mut media)?;
	// With a plain dark canvas the fully hidden viewport is one uniform
	// compose clear — gradient/grid parity is exercised by other oracles.
	viewer.config.canvas_background = ViewerCanvasBackground::Dark;
	viewer.config.show_canvas_grid = false;
	let hidden = draw(&mut ui, &mut media, &viewer.config)?;
	let background = &hidden[(640 * 80 + 20) * 4..][..4];
	assert!((80..380_usize).all(|y| {
		hidden[(640 * y + 20) * 4..(640 * y + 380) * 4]
			.as_chunks::<4>()
			.0
			.iter()
			.all(|pixel| pixel == background)
	}));
	toggle_visibility(&mut media)?;
	assert_ne!(draw(&mut ui, &mut media, &viewer.config)?, hidden);

	ui.resize(530, 420)?;
	assert_eq!(
		draw(&mut ui, &mut media, &viewer.config)?.len(),
		530 * 420 * 4
	);
	viewer.open_media_path(
		&runtime,
		&mut media,
		&mut nav,
		&mut timeline,
		&path,
		model_mode::content_rect(530, 420, 1.0),
	)?;
	assert_eq!(
		draw(&mut ui, &mut media, &viewer.config)?.len(),
		530 * 420 * 4
	);
	ui.close()?;
	media.close()?;
	Ok(())
}

#[test]
#[ignore = "requires Vulkan raster and UI composition"]
fn premultiplied_viewport_frame_preserves_faint_grid_color() -> Result<()> {
	use crate::Color;
	use crate::render::{CanvasGridFrame, Renderer, RendererConfig};

	let runtime = Runtime::builder()
		.devices(crate::DeviceSelection::Index(0))
		.build()?;
	let renderer = Renderer::new(
		&runtime,
		RendererConfig {
			width: 8,
			height: 8,
			clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
			..Default::default()
		},
	)?;
	// An isolated fully covered grid line supplies a known premultiplied
	// source (64, 64, 64, 64), over an opaque 32-level canvas.
	renderer.begin_frame_canvas_grid(&CanvasGridFrame {
		dst_x: 0,
		dst_y: 0,
		dst_w: 8,
		dst_h: 8,
		origin: [4.5, 4.5],
		minor_spacing: [8.0, 8.0],
		major_every: 10,
		super_major_every: 100,
		thickness: [2.0; 4],
		background_top_rgba: 0,
		background_bottom_rgba: 0,
		minor_rgba: 0xFFFFFF40,
		major_rgba: 0,
		super_major_rgba: 0,
		axis_rgba: 0,
		fade_center: [4.5, 4.5],
		fade_radii: [0.0, 8.0],
		flags: 4,
	})?;
	let frame = renderer.submit_frame()?;
	let mut style = crate::ui::UiStyle::viewer_dark();
	style.background = Color::new_from_u32(0x202020FF);
	let mut ui = Ui::init_with_style(&runtime, 8, 8, style)?;
	ui.begin_frame(16.0);
	ui.premultiplied_image_at(frame.color(), crate::ui::PixelRect::new(0, 0, 8, 8))?;
	ui.end_frame();
	let pixels = ui.render_rgba8()?;
	let center = pixels.as_chunks::<4>().0[4 * 8 + 4];
	assert!(
		center[..3].iter().all(|c| c.abs_diff(88) <= 1),
		"{center:?}"
	);
	assert_eq!(center[3], 255);
	ui.close()?;
	drop(frame);
	renderer.close()?;
	Ok(())
}

#[test]
#[ignore = "requires Vulkan raster and UI composition"]
fn glb_material_fields_use_editor_palette_and_accept_pointer_input() -> Result<()> {
	use crate::input::InputEvent;
	use std::path::PathBuf;

	const WIDTH: u32 = 1280;
	const HEIGHT: u32 = 720;
	let runtime = Runtime::builder()
		.devices(crate::DeviceSelection::Index(0))
		.build()?;
	let path = std::env::var_os("OA_TEST_GLB_PATH").map_or_else(
		|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("test/fixtures/render/static-inspection.glb"),
		PathBuf::from,
	);
	let host = crate::render::load_glb(&path)?;
	let scene = host.scene();
	let rows = model_mode::scene_rows(scene);
	let ordinal = model_mode::outliner_rows(&rows)
		.into_iter()
		.position(|index| scene.nodes[index].material.is_some())
		.expect("asset needs a material-bearing node");
	let viewport = model_mode::content_rect(WIDTH, HEIGHT, 1.0);
	let mut model = model_mode::ModelMode::open(&runtime, &path, viewport, Default::default())?;
	let config = ViewerConfig::default();
	let mut ui = Ui::init_with_style(&runtime, WIDTH, HEIGHT, config.style.clone())?;
	let draw = |ui: &mut Ui<'_>, model: &mut model_mode::ModelMode<'_>| -> Result<Vec<u8>> {
		ui.begin_frame(16.0);
		model.render(ui, viewport, 1.0, &config)?;
		ui.end_frame();
		ui.render_rgba8()
	};
	let click =
		|ui: &mut Ui<'_>, model: &mut model_mode::ModelMode<'_>, x: f32, y: f32| -> Result<()> {
			for kind in [InputEventKind::MouseDown, InputEventKind::MouseUp] {
				let event = InputEvent {
					kind,
					button: 1,
					mouse_x: x,
					mouse_y: y,
					..Default::default()
				};
				ui.route_event(&event);
				model.handle_event(&event, true)?;
				draw(ui, model)?;
			}
			Ok(())
		};
	draw(&mut ui, &mut model)?;
	let dock_x = ((WIDTH - 4) as f32 * 0.76).round() as usize + 4;
	let properties_y =
		viewport.y as usize + ((viewport.h - 4) as f32 * 0.48).round() as usize + 4 + 28;
	let node_y =
		viewport.y as usize + 28 + 21 + (ordinal + model_mode::VIEWPORT_ROWS.len()) * 21 + 10;
	click(&mut ui, &mut model, (dock_x + 118) as f32, node_y as f32)?;
	let selected = draw(&mut ui, &mut model)?;
	let width = WIDTH as usize;
	let metalness_y = properties_y + 10 * 21;
	for top in [metalness_y, metalness_y + 21] {
		let has_blue_thumb = (top..top + 21).any(|y| {
			selected[(y * width + dock_x) * 4..((y + 1) * width) * 4]
				.as_chunks::<4>()
				.0
				.iter()
				.any(|pixel| {
					pixel[2] > pixel[1].saturating_add(35) && pixel[1] > pixel[0].saturating_add(55)
				})
		});
		assert!(has_blue_thumb, "material control should draw a blue thumb");
	}
	click(
		&mut ui,
		&mut model,
		(WIDTH - 54) as f32,
		(metalness_y + 10) as f32,
	)?;
	let edited = draw(&mut ui, &mut model)?;
	assert!(
		(metalness_y..metalness_y + 21).any(|y| {
			let row = (y * width + dock_x) * 4..((y + 1) * width) * 4;
			selected[row.clone()] != edited[row]
		}),
		"clicking the slider should move its thumb and update the value field"
	);
	if let Some(path) = std::env::var_os("OA_TEST_VIEWER_SCREENSHOT") {
		crate::image::save_rgba_file(&selected, WIDTH, HEIGHT, PathBuf::from(path), 95)?;
	}
	ui.close()?;
	model.close()?;
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan raster device and OpenImageIO for the supplied EXR"]
fn glb_dome_path_changes_rendered_lighting() -> Result<()> {
	use crate::input::InputEvent;
	use std::path::PathBuf;

	let Some(exr) = std::env::var_os("OA_TEST_ENVIRONMENT_EXR") else {
		return Ok(());
	};
	let runtime = Runtime::builder()
		.devices(crate::DeviceSelection::Index(0))
		.build()?;
	let path = std::env::var_os("OA_TEST_GLB_PATH").map_or_else(
		|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("test/fixtures/render/static-inspection.glb"),
		PathBuf::from,
	);
	const WIDTH: u32 = 800;
	const HEIGHT: u32 = 580;
	let viewport = model_mode::content_rect(WIDTH, HEIGHT, 1.0);
	let mut model = model_mode::ModelMode::open(&runtime, &path, viewport, Default::default())?;
	model.set_display_mode(crate::render::GlbDisplayMode::Rendered);
	let config = ViewerConfig::default();
	let mut ui = Ui::init_with_style(&runtime, WIDTH, HEIGHT, config.style.clone())?;
	let draw = |ui: &mut Ui<'_>, model: &mut model_mode::ModelMode<'_>| -> Result<Vec<u8>> {
		ui.begin_frame(16.0);
		model.render(ui, viewport, 1.0, &config)?;
		ui.end_frame();
		ui.render_rgba8()
	};
	draw(&mut ui, &mut model)?;
	let procedural = draw(&mut ui, &mut model)?;
	let mut click = |x: f32, y: f32| -> Result<()> {
		for kind in [InputEventKind::MouseDown, InputEventKind::MouseUp] {
			let event = InputEvent {
				kind,
				button: 1,
				mouse_x: x,
				mouse_y: y,
				..Default::default()
			};
			ui.route_event(&event);
			model.handle_event(&event, false)?;
			draw(&mut ui, &mut model)?;
		}
		Ok(())
	};
	let dock_x = ((WIDTH - 4) as f32 * 0.76).round() + 4.0;
	let attributes_y = viewport.y + ((viewport.h - 4) as f32 * 0.48).round() as i32 + 4 + 28;
	click(dock_x + 42.0, (viewport.y + 28 + 21 + 21 + 10) as f32)?;
	click(dock_x + 42.0, (attributes_y + 5 * 21 + 10) as f32)?;
	let path = exr.to_string_lossy();
	ui.route_event(&InputEvent {
		kind: InputEventKind::KeyChar,
		text: path.to_string(),
		..Default::default()
	});
	let enter = InputEvent {
		kind: InputEventKind::KeyDown,
		key: Key::Return,
		..Default::default()
	};
	ui.route_event(&enter);
	draw(&mut ui, &mut model)?;
	let textured = draw(&mut ui, &mut model)?;
	let left = |pixels: &[u8]| {
		pixels
			.as_chunks::<{ WIDTH as usize * 4 }>()
			.0
			.iter()
			.flat_map(|row| row[..((dock_x as usize - 8) * 4)].iter().copied())
			.collect::<Vec<_>>()
	};
	assert!(
		left(&procedural)
			.iter()
			.zip(left(&textured))
			.filter(|(a, b)| **a != *b)
			.count()
			> 200
	);
	if let Some(path) = std::env::var_os("OA_TEST_VIEWER_SCREENSHOT") {
		crate::image::save_rgba_file(&textured, WIDTH, HEIGHT, PathBuf::from(path), 95)?;
	}
	for _ in path.chars() {
		ui.route_event(&InputEvent {
			kind: InputEventKind::KeyDown,
			key: Key::Backspace,
			..Default::default()
		});
	}
	ui.route_event(&enter);
	draw(&mut ui, &mut model)?;
	assert_eq!(left(&procedural), left(&draw(&mut ui, &mut model)?));
	ui.close()?;
	model.close()?;
	Ok(())
}

#[test]
#[ignore = "requires live SDL/Vulkan presentation"]
fn glb_window_routes_drop_resize_minimize_and_quit() -> Result<()> {
	use std::{ffi::CString, path::PathBuf, thread, time::Duration};

	use sdl3::{
		event::{Event, WindowEvent},
		sys::{events, video::SDL_WindowID},
	};

	let packaged =
		PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("test/fixtures/render/static-inspection.glb");
	let replacement = std::env::var_os("OA_TEST_GLB_PATH").map_or_else(
		|| packaged.parent().unwrap().join("./static-inspection.glb"),
		PathBuf::from,
	);
	let dropped = CString::new(replacement.to_string_lossy().as_bytes()).unwrap();
	let missing = CString::new(
		packaged
			.with_file_name("nonexistent-model.glb")
			.to_string_lossy()
			.as_bytes(),
	)
	.unwrap();
	let window = SdlWindow::new("GLB Viewer test", 720, 540)?;
	let window_id = window.window.id();
	let runtime = Runtime::builder()
		.devices(crate::DeviceSelection::Index(0))
		.requirements(crate::RuntimeRequirements::default().presentation())
		.instance_extensions(window.required_instance_extensions()?)
		.build()?;
	let mut viewer = Viewer::new_with_path(packaged.to_string_lossy());
	let sdl = sdl3::init().unwrap();
	let subsystem = sdl.event().unwrap();
	let sender = subsystem.event_sender();

	thread::scope(|scope| {
		let event_thread = scope.spawn(|| {
			let send_window = |win_event| {
				sender
					.push_event(Event::Window {
						timestamp: 0,
						window_id,
						win_event,
					})
					.unwrap();
			};
			let send_drop = |path: &CString| {
				let event = events::SDL_DropEvent {
					r#type: events::SDL_EVENT_DROP_FILE,
					windowID: SDL_WindowID(window_id),
					data: path.as_ptr(),
					..Default::default()
				};
				let mut raw = events::SDL_Event::default();
				raw.drop = event;
				// SAFETY: SDL copies the event payload. The non-SDL CString buffer
				// stays alive until after the viewer has processed the queue.
				assert!(unsafe { events::SDL_PushEvent(&mut raw) });
			};
			thread::sleep(Duration::from_millis(450));
			send_drop(&dropped);
			thread::sleep(Duration::from_secs(3));
			send_window(WindowEvent::PixelSizeChanged(640, 480));
			send_window(WindowEvent::Minimized);
			thread::sleep(Duration::from_millis(100));
			send_window(WindowEvent::Restored);
			send_drop(&missing);
			thread::sleep(Duration::from_millis(200));
			sender.push_event(Event::Quit { timestamp: 0 }).unwrap();
		});
		let result = viewer.application_loop(&runtime, window, None);
		event_thread.join().unwrap();
		result
	})?;
	assert_eq!(viewer.config.path, replacement.to_string_lossy());
	Ok(())
}

#[test]
fn camera_navigation_presets_resolve_gestures() {
	use crate::input::{
		CameraDollyAxis, CameraGesture, CameraNavigationConfig, CameraPreset, INPUT_MOD_ALT,
		INPUT_MOD_CTRL, INPUT_MOD_NONE, INPUT_MOD_SHIFT,
	};

	let oa = CameraNavigationConfig::preset(CameraPreset::Oa);
	assert_eq!(oa.gesture(1, INPUT_MOD_NONE), Some(CameraGesture::Orbit));
	assert_eq!(oa.gesture(1, INPUT_MOD_SHIFT), Some(CameraGesture::Pan));
	assert_eq!(oa.gesture(2, INPUT_MOD_NONE), Some(CameraGesture::Pan));
	assert_eq!(oa.gesture(3, INPUT_MOD_NONE), Some(CameraGesture::Dolly));
	assert_eq!(oa.dolly_axis_kind(), CameraDollyAxis::Horizontal);
	// Horizontal axis: drag right dollies in, left dollies out; scroll-up
	// dollies in.
	assert!(oa.dolly_log_delta(90.0, 0.0, 800.0, 450.0) < 0.0);
	assert!(oa.dolly_log_delta(-90.0, 0.0, 800.0, 450.0) > 0.0);
	assert_eq!(oa.dolly_log_delta(0.0, 90.0, 800.0, 450.0), 0.0);
	assert!(oa.wheel_log_delta(1.0) < 0.0);
	assert_eq!(CameraNavigationConfig::default(), oa);

	let maya = CameraNavigationConfig::preset(CameraPreset::Maya);
	// Without Alt, Maya bindings swallow no presses.
	assert_eq!(maya.gesture(1, INPUT_MOD_NONE), None);
	assert_eq!(maya.gesture(1, INPUT_MOD_ALT), Some(CameraGesture::Orbit));
	assert_eq!(maya.gesture(2, INPUT_MOD_ALT), Some(CameraGesture::Pan));
	assert_eq!(maya.gesture(3, INPUT_MOD_ALT), Some(CameraGesture::Dolly));
	assert_eq!(maya.dolly_axis_kind(), CameraDollyAxis::Horizontal);
	// Horizontal axis: drag right dollies in, left dollies out (Maya).
	assert!(maya.dolly_log_delta(90.0, 0.0, 800.0, 450.0) < 0.0);
	assert!(maya.dolly_log_delta(-90.0, 0.0, 800.0, 450.0) > 0.0);

	let blender = CameraNavigationConfig::preset(CameraPreset::Blender);
	assert_eq!(
		blender.gesture(2, INPUT_MOD_NONE),
		Some(CameraGesture::Orbit)
	);
	assert_eq!(
		blender.gesture(2, INPUT_MOD_SHIFT),
		Some(CameraGesture::Pan)
	);
	assert_eq!(
		blender.gesture(2, INPUT_MOD_CTRL),
		Some(CameraGesture::Dolly)
	);
	assert_eq!(blender.dolly_axis_kind(), CameraDollyAxis::Vertical);
	// Vertical axis: drag down dollies out (up dollies in, Max/Blender).
	assert!(blender.dolly_log_delta(0.0, 90.0, 800.0, 450.0) > 0.0);

	assert_eq!(CameraPreset::ALL.len(), 3);
	assert_eq!(
		CameraPreset::ALL.map(|preset| preset.label()),
		["OA", "Maya", "Blender"]
	);
	assert_eq!(ViewerConfig::default().camera_preset, CameraPreset::Oa);
}

#[test]
fn outliner_rows_follow_expansion_and_kind_icons() {
	use crate::render::{Scene, SceneMesh, SceneMeshId, SceneNode, SceneNodeId};

	fn node(id: u64, name: &str, parent: u64, mesh: u64) -> SceneNode {
		SceneNode {
			id: SceneNodeId(id),
			name: name.to_string(),
			parent: SceneNodeId(parent),
			mesh: SceneMeshId(mesh),
			material: None,
			local_transform: crate::Transform::default(),
			visible: true,
		}
	}
	let scene = Scene {
		meshes: vec![SceneMesh {
			id: SceneMeshId(1),
			name: "heroMesh".to_string(),
			data: Default::default(),
		}],
		materials: Vec::new(),
		nodes: vec![
			node(1, "root", 0, 0),
			node(2, "hero", 1, 1),
			node(3, "armature", 1, 0),
			node(4, "lamp", 0, 0),
		],
	};
	let mut rows = model_mode::scene_rows(&scene);
	// Depth-first emission keeps sibling order.
	assert_eq!(model_mode::outliner_rows(&rows), [0, 1, 2, 3]);
	// Collapsing a parent hides its descendants but not its siblings.
	rows[0].expanded = false;
	assert_eq!(model_mode::outliner_rows(&rows), [0, 3]);
	rows[0].expanded = true;
	// Kind icons follow mesh/children/transform classification.
	assert_eq!(
		model_mode::node_icon(&scene.nodes[1], false).0,
		crate::ui::UiIcon::Mesh
	);
	assert_eq!(
		model_mode::node_icon(&scene.nodes[0], true).0,
		crate::ui::UiIcon::Group
	);
	assert_eq!(
		model_mode::node_icon(&scene.nodes[3], false).0,
		crate::ui::UiIcon::Node
	);
	assert_eq!(model_mode::node_label(&scene.nodes[1], 1), "hero");
}

#[test]
fn scene_grid_config_and_push_layout() -> Result<()> {
	use crate::render::{MeshVertex, renderer};

	let config = crate::render::SceneGridConfig {
		plane_y: -0.75,
		..Default::default()
	};
	config.validate()?;
	crate::render::SceneGridConfig {
		extent: f32::NAN,
		..config
	}
	.validate()
	.expect_err("non-finite extent is rejected");

	// A single position uses the minimum extent and centers the grid in XZ.
	let vertices = [MeshVertex {
		position: crate::vlm::Vec3 {
			x: -1.0,
			y: 0.0,
			z: 2.0,
		},
		normal: crate::vlm::Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		},
		uv: crate::vlm::Vec2 { x: 0.0, y: 0.0 },
		color: crate::vlm::Vec4 {
			x: 1.0,
			y: 1.0,
			z: 1.0,
			w: 1.0,
		},
	}];
	let extent = 4.0_f32;
	let spacing = extent / 24.0;

	let mvp = crate::vlm::Mat4::identity();
	let push = renderer::build_scene_grid_push(
		&mvp,
		&config,
		crate::render::Aabb {
			min: vertices[0].position,
			max: vertices[0].position,
		},
	)?;
	assert_eq!(&push[0..4], &1.0_f32.to_le_bytes());
	assert_eq!(&push[12..16], &0.0_f32.to_le_bytes()); // row-major identity
	assert_eq!(&push[64..68], &spacing.to_le_bytes());
	assert_eq!(&push[68..72], &10.0_f32.to_le_bytes()); // major_every
	assert_eq!(&push[72..76], &(extent * 0.7).to_le_bytes()); // fade_inner
	assert_eq!(&push[76..80], &extent.to_le_bytes()); // fade_outer
	assert_eq!(&push[80..84], &(-1.0_f32).to_le_bytes());
	assert_eq!(&push[84..88], &2.0_f32.to_le_bytes());
	assert_eq!(&push[88..92], &config.plane_y.to_le_bytes());
	assert_eq!(&push[96..100], &config.minor_rgba.to_le_bytes());
	assert_eq!(&push[108..112], &config.axis_z_rgba.to_le_bytes());
	Ok(())
}
