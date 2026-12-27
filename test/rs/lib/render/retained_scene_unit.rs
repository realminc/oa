use std::rc::Rc;

use crate::{
	Color, DeviceSelection, Result, Runtime, Transform,
	render::{
		EnvironmentLightType, Scene, SceneMesh, SceneNode, SceneNodeId, compile_scene, decode_glb,
	},
	vlm::{Quat, Vec3, Vec4},
};

use super::{Renderer, RendererConfig, VERTEX_STRIDE, build_glb_lights};
use crate::render::Camera;

#[test]
fn exposure_meter_normalizes_premultiplied_subject_coverage() {
	fn texel(rgb: f32, alpha: f32) -> Vec<u8> {
		[rgb, rgb, rgb, alpha]
			.into_iter()
			.flat_map(|value| crate::core::F16::from_f32(value).to_bits().to_le_bytes())
			.collect()
	}

	let opaque = texel(1600.0, 1.0);
	let empty = texel(0.0, 0.0);
	let sparse = [texel(100.0, 0.0625), empty.clone()].concat();
	let full = super::meter_mean_luminance(&opaque, 0.0).unwrap();
	assert!((full - 1600.0).abs() < 0.01);
	assert_eq!(super::meter_mean_luminance(&sparse, 0.0), Some(full));
	assert_eq!(super::meter_mean_luminance(&opaque, 4600.0), Some(full));
	assert_eq!(super::meter_mean_luminance(&empty, 4600.0), Some(4600.0));
	assert_eq!(super::meter_mean_luminance(&empty, 0.0), None);

	// The subject contributes 100 to two texels, and the visible dome
	// fills their remaining 31/16 texels. RGB must not be weighted twice.
	let mixed = super::meter_mean_luminance(&sparse, 4800.0).unwrap();
	assert!((mixed - 4700.0).abs() < 0.01);
}

#[test]
fn environment_sources_restore_independent_controls() {
	let mut unvisited = super::StudioLighting::default();
	unvisited.set_environment_kind(EnvironmentLightType::Image);
	assert_eq!(unvisited.env.intensity, 1000.0);

	let mut lighting = super::StudioLighting::for_model_viewport();
	let controls = |lighting: &super::StudioLighting| {
		(
			lighting.env.intensity,
			lighting.env.rotation_degrees,
			lighting.env.blur,
			lighting.env.show_dome,
			lighting.shadows,
			lighting.ground_shadows,
			lighting.ground_shadow_softness,
			lighting.emissive_lights,
		)
	};
	let defaults = controls(&lighting);
	assert_eq!(lighting.env.intensity, 0.35);
	lighting.env.intensity = 0.6;
	lighting.env.rotation_degrees = 35.0;
	lighting.env.blur = 0.2;
	lighting.env.show_dome = true;
	lighting.shadows = false;
	lighting.ground_shadow_softness = 3.0;
	let studio = controls(&lighting);

	lighting.set_environment_kind(EnvironmentLightType::Image);
	let mut image_defaults = defaults;
	image_defaults.0 = 1000.0;
	assert_eq!(controls(&lighting), image_defaults);
	lighting.env.intensity = 1.6;
	lighting.env.rotation_degrees = -25.0;
	lighting.env.blur = 0.7;
	lighting.ground_shadows = false;
	lighting.emissive_lights = false;
	let image = controls(&lighting);

	lighting.set_environment_kind(EnvironmentLightType::Physical);
	let mut physical_defaults = defaults;
	physical_defaults.0 = 1.0;
	physical_defaults.3 = true;
	assert_eq!(controls(&lighting), physical_defaults);
	lighting.env.intensity = 2.6;
	lighting.env.rotation_degrees = 80.0;
	lighting.env.blur = 0.45;
	lighting.ground_shadow_softness = 1.0;
	let physical = controls(&lighting);

	for (kind, expected) in [
		(EnvironmentLightType::Studio, studio),
		(EnvironmentLightType::Image, image),
		(EnvironmentLightType::Physical, physical),
	] {
		lighting.set_environment_kind(kind);
		assert_eq!(controls(&lighting), expected, "{kind:?}");
	}
}

#[test]
fn studio_light_colors_drive_punctual_and_lobe_slots() -> Result<()> {
	use crate::render::SceneDisplayMode;

	let camera = Camera::new();
	let bounds = crate::render::Aabb {
		min: Vec3::default(),
		max: Vec3::default(),
	};
	let config = RendererConfig::default();
	let mut lighting = super::StudioLighting::default();
	let colors = [[1.0, 0.1, 0.0], [0.0, 1.0, 0.2], [0.3, 0.0, 1.0]];
	[
		lighting.env.studio.key_color,
		lighting.env.studio.fill_color,
		lighting.env.studio.rim_color,
	] = colors;
	let empty_lights = super::CollectedSceneLights::default();
	let (full, _) = build_glb_lights(
		&config,
		&camera,
		bounds,
		SceneDisplayMode::Rendered,
		&lighting,
		&empty_lights,
	)?;
	lighting.use_all_lights = Some(false);
	lighting.env.show_dome = true;
	let (headlight, _) = build_glb_lights(
		&config,
		&camera,
		bounds,
		SceneDisplayMode::Textured,
		&lighting,
		&empty_lights,
	)?;
	for (index, color) in colors.into_iter().enumerate() {
		let direct_offset = index * 32 + 16;
		let lobe_offset = (5 + index) * 32 + 16;
		let rgb = color.map(f32::to_le_bytes);
		assert_eq!(&full[direct_offset..direct_offset + 12], rgb.as_flattened());
		assert_eq!(&full[lobe_offset..lobe_offset + 12], rgb.as_flattened());
		assert_eq!(
			&headlight[lobe_offset..lobe_offset + 12],
			rgb.as_flattened()
		);
	}
	lighting.env.studio.fill_color[0] = f32::NAN;
	assert!(
		build_glb_lights(
			&config,
			&camera,
			bounds,
			SceneDisplayMode::Textured,
			&lighting,
			&empty_lights
		)
		.is_err()
	);
	Ok(())
}

fn runtime() -> Result<Runtime> {
	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.and_then(|index| index.parse().ok())
		.unwrap_or(0);
	Runtime::builder()
		.devices(DeviceSelection::Index(device))
		.build()
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn physical_sun_flare_follows_visibility_and_post_toggles() -> Result<()> {
	use crate::render::{SceneDisplayMode, SceneModel, ScenePostConfig};

	let runtime = runtime()?;
	let mut asset = decode_glb(include_bytes!(
		"../../../fixtures/render/static-inspection.glb"
	))?
	.upload(&runtime)?;
	let renderer = Renderer::new(
		&runtime,
		RendererConfig {
			width: 192,
			height: 128,
			target_slot_count: 1,
			max_vertex_count: 8,
			max_index_count: 24,
			max_materials_per_scene: 2,
			clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
			..Default::default()
		},
	)?;
	let camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 5.0,
		},
		Vec3::default(),
		60.0,
		1.5,
		0.1,
		100.0,
	);
	asset.set_visible(0, false);
	asset.set_visible(1, false);
	let mut studio = super::StudioLighting::for_model_viewport();
	studio.set_environment_kind(EnvironmentLightType::Physical);
	studio.env.physical.sun_azimuth_degrees = -90.0;
	studio.env.physical.sun_elevation_degrees = 20.0;
	let mut post = ScenePostConfig {
		vignette: 0.0,
		chromatic_aberration: 0.0,
		..ScenePostConfig::default()
	};
	let draw = |asset: &SceneModel, studio: &mut super::StudioLighting, post: &ScenePostConfig| {
		studio.sync_environment(&runtime)?;
		renderer.collect()?;
		renderer.begin_model_viewport(
			asset,
			&camera,
			SceneDisplayMode::Textured,
			None,
			post,
			studio.clone(),
			Default::default(),
		)?;
		renderer.submit_frame()?.consume_readback()
	};
	let off = draw(&asset, &mut studio, &post)?;
	post.sun_flare = true;
	let on = draw(&asset, &mut studio, &post)?;
	assert!(
		super::sun_flare_parameters(&studio, &camera, &camera.get_view_projection_matrix()).is_some()
	);
	let changed = on
		.as_chunks::<4>()
		.0
		.iter()
		.zip(off.as_chunks::<4>().0)
		.filter(|(on, off)| (0..3).any(|c| on[c] > off[c].saturating_add(3)))
		.count();
	assert!(changed > 64, "flare brightened only {changed} pixels");
	post.enabled = false;
	assert!(draw(&asset, &mut studio, &post)? == off, "post effects off");
	post.enabled = true;

	// Aim the sun behind the opaque mesh: lift the node subtree, find an
	// interior mesh pixel, and unproject it into the sun's direction.
	asset.set_visible(0, true);
	asset.node_mut(0).unwrap().local_transform = Transform::new_trs_shear(
		Vec3 {
			x: 0.0,
			y: 1.5,
			z: 0.0,
		},
		Quat::identity(),
		Vec3 {
			x: 1.0,
			y: 1.0,
			z: 1.0,
		},
		Vec3::default(),
	);
	post.sun_flare = false;
	let scene = draw(&asset, &mut studio, &post)?;
	let dark = |x: usize, y: usize| scene[4 * (y * 192 + x)..][..3].iter().all(|c| *c < 200);
	let mut aim = None;
	'rows: for y in 2..64_usize {
		for x in 1..191_usize {
			if dark(x, y) && dark(x - 1, y) && dark(x + 1, y) && dark(x, y - 1) && dark(x, y + 1) {
				aim = Some((x, y));
				break 'rows;
			}
		}
	}
	let (ax, ay) = aim.expect("no interior mesh pixel over the Physical dome");
	let inverse = camera
		.get_view_projection_matrix()
		.try_inverse(0.0)
		.unwrap();
	// Self-check: unprojecting the live flare anchor must return the sun ray.
	let anchor =
		super::sun_flare_parameters(&studio, &camera, &camera.get_view_projection_matrix()).unwrap();
	let ray_at = |ux: f32, uy: f32| {
		let ndc = [ux * 2.0 - 1.0, uy * 2.0 - 1.0];
		let near = inverse.transform(Vec4 {
			x: ndc[0],
			y: ndc[1],
			z: 0.0,
			w: 1.0,
		});
		let mid = inverse.transform(Vec4 {
			x: ndc[0],
			y: ndc[1],
			z: 0.5,
			w: 1.0,
		});
		let ray = Vec3 {
			x: mid.x / mid.w - near.x / near.w,
			y: mid.y / mid.w - near.y / near.w,
			z: mid.z / mid.w - near.z / near.w,
		};
		let len = (ray.x * ray.x + ray.y * ray.y + ray.z * ray.z).sqrt();
		(ray.x / len, ray.y / len, ray.z / len)
	};
	let [sx, sy, sz] = studio.env.physical.sun_direction();
	let (rx, ry, rz) = ray_at(anchor[0], anchor[1]);
	assert!(
		(rx - sx).abs() < 0.02 && (ry - sy).abs() < 0.02 && (rz - sz).abs() < 0.02,
		"unproject convention: ({rx},{ry},{rz}) vs sun ({sx},{sy},{sz})"
	);
	let uv = [(ax as f32 + 0.5) / 192.0, (ay as f32 + 0.5) / 128.0];
	let (dx, dy, dz) = ray_at(uv[0], uv[1]);
	studio.env.physical.sun_elevation_degrees = dy.asin().to_degrees();
	studio.env.physical.sun_azimuth_degrees = dz.atan2(dx).to_degrees();
	assert!(dy > 0.0, "aimed sun must stay above the horizon");

	post.sun_flare = true;
	let blocked = draw(&asset, &mut studio, &post)?;
	post.sun_flare = false;
	let covered = draw(&asset, &mut studio, &post)?;
	let leaking = blocked
		.as_chunks::<4>()
		.0
		.iter()
		.zip(covered.as_chunks::<4>().0)
		.filter(|(on, off)| (0..3).any(|c| on[c] > off[c].saturating_add(3)))
		.count();
	assert_eq!(leaking, 0, "occluded sun still flared in {leaking} pixels");
	asset.set_visible(0, false);

	studio.env.physical.sun_azimuth_degrees = 90.0;
	let behind = draw(&asset, &mut studio, &post)?;
	post.sun_flare = true;
	assert!(
		draw(&asset, &mut studio, &post)? == behind,
		"sun behind camera"
	);

	studio.set_environment_kind(EnvironmentLightType::Studio);
	studio.env.show_dome = true;
	let non_physical = draw(&asset, &mut studio, &post)?;
	post.sun_flare = false;
	assert!(
		draw(&asset, &mut studio, &post)? == non_physical,
		"Studio dome"
	);
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn shared_mesh_buffers_survive_transform_visibility_and_asset_drop() -> Result<()> {
	let runtime = runtime()?;
	let mut asset = decode_glb(include_bytes!(
		"../../../fixtures/render/static-inspection.glb"
	))?
	.upload(&runtime)?;
	let renderer = Renderer::new(
		&runtime,
		RendererConfig {
			width: 96,
			height: 64,
			target_slot_count: 3,
			max_vertex_count: 8,
			max_index_count: 24,
			max_materials_per_scene: 2,
			clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
			..Default::default()
		},
	)?;
	let camera = Camera::new_orthographic(6.0, 4.0, 0.1, 10.0);
	let handle = runtime.handle();
	let (packed, data) = asset.prepare_geometry()?;
	assert_eq!(packed.vertices.len() / VERTEX_STRIDE, 8);
	assert_eq!(data.packets.len(), 4);
	renderer.begin_frame_glb(&asset, &camera, None)?;
	let first = renderer.submit_frame()?;
	let original = packed.gpu_buffers(&handle, false)?;
	let old_vertex = Rc::downgrade(&original.vertices);
	let old_index = Rc::downgrade(&original.indices);
	let wire = packed.gpu_buffers(&handle, true)?;
	assert!(Rc::ptr_eq(&original.vertices, &wire.vertices));
	assert!(!Rc::ptr_eq(&original.indices, &wire.indices));
	drop(wire);

	// The shared root moves both the rotated and the mirrored instance by eight pixels.
	let root = &mut asset.node_mut(0).unwrap().local_transform;
	root.set_position(Vec3 {
		x: 0.5,
		y: 0.25,
		z: 0.0,
	});
	renderer.begin_frame_glb(&asset, &camera, None)?;
	let shifted = renderer.submit_frame()?;
	let current = asset.prepare_geometry()?.0.gpu_buffers(&handle, false)?;
	assert!(Rc::ptr_eq(&original.vertices, &current.vertices));
	assert!(Rc::ptr_eq(&original.indices, &current.indices));
	drop(current);

	asset.set_visible(1, false);
	renderer.begin_frame_glb(&asset, &camera, None)?;
	let hidden = renderer.submit_frame()?;
	let current = asset.prepare_geometry()?.0.gpu_buffers(&handle, false)?;
	assert!(Rc::ptr_eq(&original.vertices, &current.vertices));
	assert!(Rc::ptr_eq(&original.indices, &current.indices));
	drop(current);
	drop(original);
	drop(asset);
	assert!(old_vertex.upgrade().is_some() && old_index.upgrade().is_some());

	let first = first.consume_readback()?;
	let shifted = shifted.consume_readback()?;
	let hidden = hidden.consume_readback()?;
	let mut covered = [0; 2];
	for y in 0..64 {
		for x in 0..88 {
			let start = (y * 96 + x) * 4;
			let before = &first[start..start + 4];
			let moved = &shifted[start + 32..start + 36];
			let visibility = &hidden[start + 32..start + 36];
			for (&a, &b) in before.iter().zip(moved) {
				assert!(
					a.abs_diff(b) <= 1,
					"translated pixel ({x}, {y}): {before:?} != {moved:?}"
				);
			}
			if before[3] != 0 {
				let side = usize::from(x >= 48);
				covered[side] += 1;
				if side == 0 {
					assert_eq!(visibility[3], 0, "hidden subtree pixel ({x}, {y})");
				} else {
					assert_eq!(visibility, moved);
				}
			}
		}
	}
	assert!(covered.into_iter().all(|count| count > 100));
	renderer.collect()?;
	assert!(old_vertex.upgrade().is_none() && old_index.upgrade().is_none());
	renderer.close()
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn instanced_surface_matches_baked_nonuniform_transform() -> Result<()> {
	let runtime = runtime()?;
	let asset = decode_glb(include_bytes!(
		"../../../fixtures/render/static-inspection.glb"
	))?;
	let mut mesh = asset.scene().meshes[0].clone();
	for vertex in &mut mesh.data.vertices {
		vertex.normal = Vec3 {
			x: 0.0,
			y: 0.6,
			z: 0.8,
		};
	}
	let root = Transform::new_trs_shear(
		Vec3 {
			x: 0.2,
			y: -0.1,
			z: 0.0,
		},
		Quat::try_from_axis_angle(
			Vec3 {
				x: 1.0,
				y: 0.0,
				z: 0.0,
			},
			0.5,
		)
		.unwrap(),
		Vec3 {
			x: 1.7,
			y: 0.6,
			z: 1.2,
		},
		Vec3 {
			x: 0.1,
			y: 0.0,
			z: 0.0,
		},
	);
	let leaf = SceneNode {
		id: SceneNodeId(2),
		name: "Rectangle".into(),
		parent: SceneNodeId(1),
		mesh: mesh.id,
		material: None,
		local_transform: Transform::new(),
		visible: true,
	};
	let scene = Scene {
		nodes: vec![
			leaf.clone(),
			SceneNode {
				id: SceneNodeId(1),
				name: "Parent".into(),
				parent: SceneNodeId(0),
				mesh: crate::render::SceneMeshId(0),
				material: None,
				local_transform: root,
				visible: true,
			},
		],
		meshes: vec![mesh],
		..Default::default()
	};
	let baked = Scene {
		meshes: vec![SceneMesh {
			id: leaf.mesh,
			name: "Baked rectangle".into(),
			data: compile_scene(&scene)?,
		}],
		nodes: vec![SceneNode {
			parent: SceneNodeId(0),
			..leaf
		}],
		..Default::default()
	};
	let renderer = Renderer::new(
		&runtime,
		RendererConfig {
			width: 96,
			height: 64,
			clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
			..Default::default()
		},
	)?;
	let camera = Camera::new_orthographic(6.0, 4.0, 0.1, 10.0);
	renderer.begin_frame_scene(&scene, &camera)?;
	let actual = renderer.submit_frame()?.consume_readback()?;
	renderer.begin_frame_scene(&baked, &camera)?;
	let expected = renderer.submit_frame()?.consume_readback()?;
	assert!(
		expected
			.as_chunks::<4>()
			.0
			.iter()
			.filter(|px| px[3] == 255)
			.count()
			> 100
	);
	assert!(
		actual
			.iter()
			.zip(&expected)
			.all(|(&a, &b)| a.abs_diff(b) <= 1)
	);
	renderer.close()
}

#[test]
#[ignore = "local material comparison"]
fn local_material_parity_probe() -> Result<()> {
	use crate::render::{SceneDisplayMode, ScenePostConfig, load_glb, load_usd};

	let runtime = runtime()?;
	let Ok(dir) = std::env::var("OA_TEST_ASSET_DIR") else {
		eprintln!("local_material_parity_probe: set OA_TEST_ASSET_DIR to a folder of glb/usdz pairs");
		return Ok(());
	};
	let dir = std::path::PathBuf::from(dir);
	let out = std::path::Path::new("var/tmp/material-parity/after");
	std::fs::create_dir_all(out).unwrap();
	let renderer = Renderer::new(
		&runtime,
		RendererConfig {
			width: 480,
			height: 320,
			target_slot_count: 1,
			max_vertex_count: 200_000,
			max_index_count: 500_000,
			max_materials_per_scene: 8,
			clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
			..Default::default()
		},
	)?;
	let mut lighting = super::StudioLighting::for_model_viewport();
	lighting.ground_shadows = false;
	let post = ScenePostConfig {
		vignette: 0.0,
		chromatic_aberration: 0.0,
		..Default::default()
	};
	for (label, stem) in [
		(
			"arch",
			"historic_desert_ruin_arch_stone_carved_08_xbkobbd_high",
		),
		("pebbles", "beach_sand_with_pebbles_weosabwga_high"),
		("stump", "broken_stump_rkswd_high"),
	] {
		let glb = load_glb(dir.join(format!("{stem}.glb")))?.upload(&runtime)?;
		let usd = load_usd(dir.join(format!("{stem}.usdz")))?.upload(&runtime)?;
		let bounds = glb.prepare_geometry()?.1.bounds;
		let usd_bounds = usd.prepare_geometry()?.1.bounds;
		let center = bounds.center();
		let extent = bounds.extent().length();
		eprintln!("{label}: {bounds:?} / {usd_bounds:?}");
		let camera = Camera::new_perspective(
			center
				+ extent
					* Vec3 {
						x: 0.45,
						y: 0.78,
						z: 0.72,
					},
			center,
			44.0,
			1.5,
			0.01,
			100.0,
		);
		for kind in [EnvironmentLightType::Studio, EnvironmentLightType::Physical] {
			lighting.set_environment_kind(kind);
			lighting.sync_environment(&runtime)?;
			// Ablation: Rendered with ambient dome off, then rig off.
			if label == "arch" {
				for ablation in ["noIBL", "noRig", "noShadow"] {
					let mut l = lighting.clone();
					if ablation == "noIBL" {
						l.env.intensity = 0.0;
					} else if ablation == "noShadow" {
						l.shadows = false;
					} else {
						l.env.studio.key = 0.0;
						l.env.studio.fill = 0.0;
						l.env.studio.rim = 0.0;
						l.env.studio.key_lobe_intensity = 0.0;
						l.env.studio.fill_lobe_intensity = 0.0;
						l.env.studio.rim_lobe_intensity = 0.0;
						l.env.physical.sun_intensity = 0.0;
					}
					l.sync_environment(&runtime)?;
					renderer.collect()?;
					renderer.begin_model_viewport(
						&glb,
						&camera,
						SceneDisplayMode::Rendered,
						None,
						&post,
						l,
						Default::default(),
					)?;
					let pixels = renderer.submit_frame()?.consume_readback()?;
					image_codec::save_buffer(
						out.join(format!("{label}-{kind:?}-glb-Rendered-{ablation}.png")),
						&pixels,
						480,
						320,
						image_codec::ColorType::Rgba8,
					)
					.unwrap();
				}
				if kind == EnvironmentLightType::Physical {
					for (env_i, sun_i) in [
						(0.2_f32, 10.0_f32),
						(0.2, 5.0),
						(0.2, 20.0),
						(0.1, 10.0),
						(0.35, 10.0),
					] {
						let mut l = lighting.clone();
						l.env.intensity = env_i;
						l.env.physical.sun_intensity = sun_i;
						l.sync_environment(&runtime)?;
						renderer.collect()?;
						renderer.begin_model_viewport(
							&glb,
							&camera,
							SceneDisplayMode::Rendered,
							None,
							&post,
							l,
							Default::default(),
						)?;
						let pixels = renderer.submit_frame()?.consume_readback()?;
						image_codec::save_buffer(
							out.join(format!(
								"{label}-Physical-glb-Rendered-env{env_i}-sun{sun_i}.png"
							)),
							&pixels,
							480,
							320,
							image_codec::ColorType::Rgba8,
						)
						.unwrap();
					}
				}
			}
			for (format, asset) in [("glb", &glb), ("usdz", &usd)] {
				for mode in [
					SceneDisplayMode::BaseColor,
					SceneDisplayMode::Textured,
					SceneDisplayMode::Rendered,
				] {
					renderer.collect()?;
					renderer.begin_model_viewport(
						asset,
						&camera,
						mode,
						None,
						&post,
						lighting.clone(),
						Default::default(),
					)?;
					let pixels = renderer.submit_frame()?.consume_readback()?;
					image_codec::save_buffer(
						out.join(format!("{label}-{kind:?}-{format}-{mode:?}.png")),
						&pixels,
						480,
						320,
						image_codec::ColorType::Rgba8,
					)
					.unwrap();
				}
			}
		}
	}
	Ok(())
}

#[test]
fn scene_distant_lights_fill_free_light_slots() -> Result<()> {
	use crate::{
		render::{SceneDisplayMode, SceneLight},
		vlm::RotationOrder,
	};

	// Light node pitched −90° about X maps local +Z (the DistantLight
	// "toward the light" axis) to world +Y.
	let mut light_node = SceneNode {
		id: SceneNodeId(1),
		name: "sun".into(),
		parent: SceneNodeId(0),
		mesh: crate::render::SceneMeshId(0),
		material: None,
		local_transform: Transform::new(),
		visible: true,
	};
	light_node.local_transform.set_rotation_degrees(
		Vec3 {
			x: -90.0,
			y: 0.0,
			z: 0.0,
		},
		RotationOrder::Xyz,
	);
	let mut scene = Scene {
		nodes: vec![light_node],
		lights: vec![SceneLight::Distant {
			node: SceneNodeId(1),
			name: "sun".into(),
			color: [1.0, 0.5, 0.25],
			intensity: 2000.0,
		}],
		..Scene::default()
	};
	let lights = super::collect_scene_lights(&scene);
	assert_eq!(lights.dir.len(), 1);
	let light = &lights.dir[0];
	assert!((light.direction[1] - 1.0).abs() < 1.0e-5);
	assert!(light.direction[0].abs() < 1.0e-5 && light.direction[2].abs() < 1.0e-5);
	assert_eq!(light.color, [1.0, 0.5, 0.25]);
	assert!((light.intensity - 2000.0).abs() < 1.0e-3);
	// A dangling node reference drops the light rather than guessing.
	scene.lights.push(SceneLight::Distant {
		node: SceneNodeId(99),
		name: "ghost".into(),
		color: [1.0; 3],
		intensity: 1.0,
	});
	assert_eq!(super::collect_scene_lights(&scene).dir.len(), 1);

	// With the default studio rig (3 punctual slots) the scene light packs
	// into the first free directional slot and raises the count.
	let camera = Camera::new();
	let bounds = crate::render::Aabb {
		min: Vec3::default(),
		max: Vec3::default(),
	};
	let config = RendererConfig::default();
	let lighting = super::StudioLighting::for_model_viewport();
	let (data, mean) = build_glb_lights(
		&config,
		&camera,
		bounds,
		SceneDisplayMode::Rendered,
		&lighting,
		&lights,
	)?;
	let offset = 3 * 32;
	assert_eq!(&data[offset..offset + 4], &0.0_f32.to_le_bytes());
	assert_eq!(
		&data[offset + 4..offset + 8],
		&1.0_f32.to_le_bytes(),
		"direction must be +Y"
	);
	assert_eq!(&data[offset + 12..offset + 16], &2000.0_f32.to_le_bytes());
	assert_eq!(&data[offset + 16..offset + 20], &1.0_f32.to_le_bytes());
	assert_eq!(&data[offset + 20..offset + 24], &0.5_f32.to_le_bytes());
	assert_eq!(&data[offset + 24..offset + 28], &0.25_f32.to_le_bytes());
	assert_eq!(
		&data[super::SCENE_LIGHTS_DIR_COUNT_OFF..super::SCENE_LIGHTS_DIR_COUNT_OFF + 4],
		&4_i32.to_le_bytes()
	);
	assert!(mean > 0.0);
	Ok(())
}

#[test]
fn scene_punctual_lights_fill_point_and_spot_slots() -> Result<()> {
	use crate::render::{SceneDisplayMode, SceneLight};

	// A point light at (1, 2, 3) packs position/intensity/color/radius
	// into the first point slot; a spot packs its −Z cone axis and inner/
	// outer cosines into the appended spot section.
	let mut point_node = SceneNode {
		id: SceneNodeId(1),
		name: "lamp".into(),
		parent: SceneNodeId(0),
		mesh: crate::render::SceneMeshId(0),
		material: None,
		local_transform: Transform::new(),
		visible: true,
	};
	point_node.local_transform.set_position(Vec3 {
		x: 1.0,
		y: 2.0,
		z: 3.0,
	});
	let spot_node = SceneNode {
		id: SceneNodeId(2),
		name: "key".into(),
		parent: SceneNodeId(0),
		mesh: crate::render::SceneMeshId(0),
		material: None,
		local_transform: Transform::new(),
		visible: true,
	};
	let scene = Scene {
		nodes: vec![point_node, spot_node],
		lights: vec![
			SceneLight::Point {
				node: SceneNodeId(1),
				name: "lamp".into(),
				color: [1.0, 0.5, 0.25],
				intensity: 400.0,
				radius: 6.0,
			},
			SceneLight::Spot {
				node: SceneNodeId(2),
				name: "key".into(),
				color: [0.8, 0.9, 1.0],
				intensity: 1200.0,
				radius: 0.0,
				cone_inner_rad: 15_f32.to_radians(),
				cone_outer_rad: 30_f32.to_radians(),
			},
		],
		..Scene::default()
	};
	let lights = super::collect_scene_lights(&scene);
	assert_eq!(lights.point.len(), 1);
	assert_eq!(lights.spot.len(), 1);

	let camera = Camera::new();
	let bounds = crate::render::Aabb {
		min: Vec3::default(),
		max: Vec3::default(),
	};
	let config = RendererConfig::default();
	let lighting = super::StudioLighting::for_model_viewport();
	let (data, _) = build_glb_lights(
		&config,
		&camera,
		bounds,
		SceneDisplayMode::Rendered,
		&lighting,
		&lights,
	)?;

	let pt = super::SCENE_LIGHTS_POINT_OFF;
	assert_eq!(&data[pt..pt + 4], &1.0_f32.to_le_bytes());
	assert_eq!(&data[pt + 4..pt + 8], &2.0_f32.to_le_bytes());
	assert_eq!(&data[pt + 8..pt + 12], &3.0_f32.to_le_bytes());
	assert_eq!(&data[pt + 12..pt + 16], &400.0_f32.to_le_bytes());
	assert_eq!(&data[pt + 28..pt + 32], &6.0_f32.to_le_bytes());
	assert_eq!(
		&data[super::SCENE_LIGHTS_PT_COUNT_OFF..super::SCENE_LIGHTS_PT_COUNT_OFF + 4],
		&1_i32.to_le_bytes()
	);

	let sp = super::SCENE_LIGHTS_SPOT_OFF;
	assert_eq!(&data[sp + 12..sp + 16], &1200.0_f32.to_le_bytes());
	// Identity node → cone axis is world −Z.
	assert_eq!(&data[sp + 40..sp + 44], &(-1.0_f32).to_le_bytes());
	assert_eq!(
		&data[sp + 44..sp + 48],
		&15_f32.to_radians().cos().to_le_bytes()
	);
	assert_eq!(
		&data[sp + 48..sp + 52],
		&30_f32.to_radians().cos().to_le_bytes()
	);
	assert_eq!(
		&data[super::SCENE_LIGHTS_SPOT_COUNT_OFF..super::SCENE_LIGHTS_SPOT_COUNT_OFF + 4],
		&1_i32.to_le_bytes()
	);
	Ok(())
}
