use std::{
	any::TypeId,
	time::{SystemTime, UNIX_EPOCH},
};

use oa::{ErrorKind, Texture};

test_vk!(
	host_texture_upload_preserves_unrelated_eager_batch,
	runtime,
	{
		let input = oa::Matrix::new_from_f32([2], &[3.0, 7.0])?;
		let pending = oa::matrix::add(&input, &input)?;
		assert_eq!(
			pending
				.try_read::<f32>()
				.expect_err("pending producer became ready")
				.kind(),
			ErrorKind::NotReady
		);
		let texture = oa::render::texture_from_rgba8(&[231, 47, 13, 255], 1, 1)?;
		assert_eq!(
			pending
				.try_read::<f32>()
				.expect_err("host texture upload submitted unrelated work")
				.kind(),
			ErrorKind::NotReady
		);
		assert_eq!(texture.read_rgba8()?, [231, 47, 13, 255]);
		assert_eq!(pending.read_f32()?, [6.0, 14.0]);
		Ok(())
	}
);

#[test]
fn root_texture_export_is_the_render_value_identity() {
	assert_eq!(TypeId::of::<Texture>(), TypeId::of::<oa::render::Texture>());
}

test_vk!(
	packed_texture_upload_readback_and_file_sink_are_exact,
	runtime,
	{
		let rgba = [
			255, 0, 0, 255, 0, 255, 0, 128, // row zero
			0, 0, 255, 64, 255, 255, 255, 0, // row one
		];
		let texture = oa::render::texture_from_rgba8(&rgba, 2, 2)?;
		assert_eq!((texture.width(), texture.height()), (2, 2));
		assert_eq!(texture.dtype(), oa::DType::U8);
		assert_eq!(texture.read_rgba8()?, rgba);
		assert_eq!(texture.clone().read_rgba8()?, rgba);

		let path = temporary_path();
		oa::render::save_texture_file(&texture, &path, 90)?;
		let decoded = image_codec::open(&path)
			.expect("saved texture PNG must decode")
			.to_rgba8();
		assert_eq!(decoded.into_raw(), rgba);
		let loaded = oa::render::texture_from_file(&path)?;
		assert_eq!((loaded.width(), loaded.height()), (2, 2));
		assert_eq!(loaded.read_rgba8()?, rgba);
		std::fs::remove_file(path).expect("temporary texture image removal failed");
		Ok(())
	}
);

test_vk!(packed_texture_rejects_invalid_host_ranges, runtime, {
	for error in [
		oa::render::texture_from_rgba8(&[], 0, 1)
			.err()
			.expect("zero width was accepted"),
		oa::render::texture_from_rgba8(&[0; 3], 1, 1)
			.err()
			.expect("short RGBA input was accepted"),
	] {
		assert_eq!(error.kind(), ErrorKind::InvalidArgument);
	}
	Ok(())
});

test_vk!(
	packed_texture_clear_and_whole_surface_blit_are_exact,
	runtime,
	{
		let source = oa::render::texture_from_rgba8(&[1, 2, 3, 4, 5, 6, 7, 8], 2, 1)?;
		let copy = oa::render::blit(&source)?;
		assert_eq!(copy.read_rgba8()?, source.read_rgba8()?);
		// Reusing a Texture across recording generations must not leave an
		// unbound semantic value behind after a host-observation checkpoint.
		let second_copy = oa::render::blit(&copy)?;
		assert_eq!(second_copy.read_rgba8()?, source.read_rgba8()?);
		let cleared = oa::render::clear(
			&source,
			oa::Color {
				r: 1.0,
				g: 0.5,
				b: 0.0,
				a: 0.25,
			},
		)?;
		assert_eq!(
			cleared.read_rgba8()?,
			vec![255, 128, 0, 64, 255, 128, 0, 64]
		);
		assert_eq!(source.read_rgba8()?, vec![1, 2, 3, 4, 5, 6, 7, 8]);
		let saturated = oa::render::clear(
			&source,
			oa::Color {
				r: -0.1,
				g: 2.0,
				b: 0.0,
				a: 1.0,
			},
		)?;
		assert_eq!(
			saturated.read_rgba8()?,
			vec![0, 255, 0, 255, 0, 255, 0, 255]
		);
		Ok(())
	}
);

test_vk!(
	packed_rgba_image_conversion_preserves_texture_semantics,
	runtime,
	{
		let image = oa::Image::new(
			oa::Matrix::new_from_slice([1, 2, 4], &[9_u8, 8, 7, 6, 5, 4, 3, 2])?,
			oa::ImageLayout::Hwc,
			oa::ImageFormat::Rgba,
		)?;
		let texture = oa::render::texture_from_image(&image)?;
		assert_eq!((texture.width(), texture.height()), (2, 1));
		assert_eq!(texture.read_rgba8()?, vec![9, 8, 7, 6, 5, 4, 3, 2]);
		Ok(())
	}
);

test_vk!(
	headless_renderer_uses_explicit_target_ring_leases,
	runtime,
	{
		let renderer = oa::render::Renderer::new(
			&runtime,
			oa::render::RendererConfig {
				width: 2,
				height: 1,
				target_slot_count: 1,
				max_vertex_count: 0,
				max_index_count: 0,
				..Default::default()
			},
		)?;
		let source = oa::render::texture_from_rgba8(&[1, 2, 3, 4, 5, 6, 7, 8], 2, 1)?;
		renderer.begin_frame(&source)?;
		let frame = renderer.submit_frame()?;
		assert_eq!((frame.width(), frame.height()), (2, 1));
		let timing = oa::video::VideoFrameTiming::new_from_microseconds(17, 33);
		let color = oa::video::VideoColorInfo::unspecified();
		let video_frame = oa::video::from_texture(frame.color(), timing, color)?;
		assert!(video_frame.ready_event().is_none());
		drop(video_frame);
		assert_eq!(frame.consume_readback()?, vec![1, 2, 3, 4, 5, 6, 7, 8]);
		renderer.begin_frame(&source)?;
		renderer.cancel_frame()?;
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	headless_renderer_draws_flat_color_geometry,
	runtime,
	"requires a hardware Vulkan graphics device",
	{
		let renderer = oa::render::Renderer::new(
			&runtime,
			oa::render::RendererConfig {
				width: 32,
				height: 32,
				target_slot_count: 1,
				max_vertex_count: 4,
				max_index_count: 6,
				clear_color: oa::Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		let mesh = oa::render::create_quad(1.0, 1.0)?;
		let camera = oa::render::Camera::new_orthographic(2.0, 2.0, 0.1, 10.0);
		let projected = camera
			.get_view_projection_matrix()
			.try_project_point(mesh.vertices[0].position, f32::EPSILON);
		let material = oa::render::FlatColorMaterial {
			color: oa::Color::new(1.0, 0.0, 0.0, 1.0),
			opacity: 1.0,
		};
		renderer.begin_frame_flat_color(&mesh, &camera, &material)?;
		let frame = renderer.submit_frame()?;
		let timing = oa::video::VideoFrameTiming::new_from_microseconds(17, 33);
		let color = oa::video::VideoColorInfo::unspecified();
		let error = oa::video::from_texture(frame.color(), timing, color)
			.err()
			.expect("render target must retain producer completion");
		assert_eq!(error.kind(), ErrorKind::InvalidArgument);
		let video_frame =
			oa::video::from_texture_with_ready(frame.color(), timing, color, frame.producer())?;
		assert!(video_frame.ready_event().is_some());
		let consumer = runtime.checkpoint()?;
		video_frame.mark_consumed(&consumer)?;
		let stale = video_frame
			.mark_consumed(frame.producer())
			.expect_err("an earlier event must not replace consumer completion");
		assert_eq!(stale.kind(), ErrorKind::InvalidArgument);
		consumer.wait()?;
		drop(video_frame);
		let retained_texture = frame.color().clone();
		let pixels = frame.consume_readback()?;
		let maxima = pixels
			.as_chunks::<4>()
			.0
			.iter()
			.fold([0_u8; 4], |mut maxima, pixel| {
				for channel in 0..4 {
					maxima[channel] = maxima[channel].max(pixel[channel]);
				}
				maxima
			});
		assert!(
			pixels
				.as_chunks::<4>()
				.0
				.iter()
				.any(|pixel| pixel[0] > 200 && pixel[1] < 10 && pixel[2] < 10),
			"flat-color draw produced no red pixels; channel maxima were {maxima:?}, first vertex projected to {projected:?}"
		);
		assert_eq!(
			renderer
				.begin_frame_flat_color(&mesh, &camera, &material)
				.expect_err("live render-target Texture alias allowed slot reuse")
				.kind(),
			ErrorKind::ResourceExhausted
		);
		drop(retained_texture);
		assert_eq!(renderer.collect()?, 1);
		renderer.begin_frame_flat_color(&mesh, &camera, &material)?;
		renderer.cancel_frame()?;
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	headless_renderer_samples_registered_unlit_texture,
	runtime,
	"requires a hardware Vulkan graphics device",
	{
		let renderer = oa::render::Renderer::new(
			&runtime,
			oa::render::RendererConfig {
				width: 32,
				height: 32,
				target_slot_count: 1,
				max_vertex_count: 4,
				max_index_count: 6,
				clear_color: oa::Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		let source = oa::render::texture_from_rgba8(
			&[
				255, 0, 0, 255, 0, 255, 0, 255, // row zero
				0, 0, 255, 255, 255, 255, 255, 255, // row one
			],
			2,
			2,
		)?;
		let handle = oa::render::TextureHandle(1);
		renderer.register_texture(handle, &source)?;
		let material = oa::render::UnlitMaterial {
			base_color_texture: Some(handle),
			..Default::default()
		};
		let mesh = oa::render::create_quad(2.0, 2.0)?;
		let camera = oa::render::Camera::new_orthographic(2.0, 2.0, 0.1, 10.0);
		renderer.begin_frame_unlit(&mesh, &camera, &material)?;
		let pixels = renderer.submit_frame()?.consume_readback()?;
		assert!(
			pixels.as_chunks::<4>().0.iter().any(|pixel| pixel[0] > 180),
			"unlit draw did not sample the registered texture"
		);
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	headless_renderer_draws_surface_scene,
	runtime,
	"requires a hardware Vulkan graphics device",
	{
		let renderer = oa::render::Renderer::new(
			&runtime,
			oa::render::RendererConfig {
				width: 32,
				height: 32,
				target_slot_count: 1,
				max_vertex_count: 4,
				max_index_count: 6,
				clear_color: oa::Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		let material_id = oa::render::MaterialId(1);
		let mesh_id = oa::render::SceneMeshId(1);
		let material = oa::render::SurfaceMaterial {
			base_color: [0.4, 0.0, 0.0],
			emission_color: [1.0, 0.0, 0.0],
			emission_scale: 1.0,
			..Default::default()
		};
		let scene = oa::render::Scene {
			stage_root: None,
			texture_paths: Vec::new(),
			default_camera: None,
			meshes: vec![oa::render::SceneMesh {
				id: mesh_id,
				name: "quad".into(),
				data: oa::render::create_quad(1.0, 1.0)?,
			}],
			materials: vec![oa::render::SceneMaterial {
				id: material_id,
				name: "emissive red".into(),
				data: oa::render::Material::Surface(material),
			}],
			nodes: vec![oa::render::SceneNode {
				id: oa::render::SceneNodeId(1),
				name: "quad".into(),
				parent: oa::render::SceneNodeId(0),
				mesh: mesh_id,
				material: Some(material_id),
				local_transform: oa::Transform::new(),
				visible: true,
			}],
			cameras: Vec::new(),
			lights: Vec::new(),
		};
		let camera = oa::render::Camera::new_orthographic(2.0, 2.0, 0.1, 10.0);
		renderer.begin_frame_scene(&scene, &camera)?;
		let pixels = renderer.submit_frame()?.consume_readback()?;
		assert!(
			pixels
				.as_chunks::<4>()
				.0
				.iter()
				.any(|pixel| pixel[0] > 180 && pixel[1] < 20 && pixel[2] < 20),
			"surface scene draw produced no emissive red pixels"
		);
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	headless_renderer_draws_heterogeneous_two_material_scene,
	runtime,
	"requires a hardware Vulkan graphics device",
	{
		// Two quads with two distinct materials: one emissive red, one emissive blue.
		// The renderer must submit both draws in one render pass and produce pixels
		// from both materials.
		let renderer = oa::render::Renderer::new(
			&runtime,
			oa::render::RendererConfig {
				width: 64,
				height: 32,
				target_slot_count: 1,
				max_vertex_count: 8,
				max_index_count: 12,
				clear_color: oa::Color::new(0.0, 0.0, 0.0, 1.0),
				max_materials_per_scene: 2,
				..Default::default()
			},
		)?;
		let red_id = oa::render::MaterialId(1);
		let blue_id = oa::render::MaterialId(2);
		let mesh_a = oa::render::SceneMeshId(1);
		let mesh_b = oa::render::SceneMeshId(2);
		// Left quad (-2..0 in X) — red emissive.
		let left_quad = oa::render::MeshData {
			vertices: vec![
				oa::render::MeshVertex {
					position: oa::vlm::Vec3 {
						x: -2.0,
						y: -1.0,
						z: 0.0,
					},
					normal: oa::vlm::Vec3 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
					},
					uv: oa::vlm::Vec2 { x: 0.0, y: 1.0 },
					color: oa::vlm::Vec4 {
						x: 1.0,
						y: 0.0,
						z: 0.0,
						w: 1.0,
					},
				},
				oa::render::MeshVertex {
					position: oa::vlm::Vec3 {
						x: 0.0,
						y: -1.0,
						z: 0.0,
					},
					normal: oa::vlm::Vec3 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
					},
					uv: oa::vlm::Vec2 { x: 1.0, y: 1.0 },
					color: oa::vlm::Vec4 {
						x: 1.0,
						y: 0.0,
						z: 0.0,
						w: 1.0,
					},
				},
				oa::render::MeshVertex {
					position: oa::vlm::Vec3 {
						x: 0.0,
						y: 1.0,
						z: 0.0,
					},
					normal: oa::vlm::Vec3 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
					},
					uv: oa::vlm::Vec2 { x: 1.0, y: 0.0 },
					color: oa::vlm::Vec4 {
						x: 1.0,
						y: 0.0,
						z: 0.0,
						w: 1.0,
					},
				},
				oa::render::MeshVertex {
					position: oa::vlm::Vec3 {
						x: -2.0,
						y: 1.0,
						z: 0.0,
					},
					normal: oa::vlm::Vec3 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
					},
					uv: oa::vlm::Vec2 { x: 0.0, y: 0.0 },
					color: oa::vlm::Vec4 {
						x: 1.0,
						y: 0.0,
						z: 0.0,
						w: 1.0,
					},
				},
			],
			indices: vec![0, 1, 2, 0, 2, 3],
			..Default::default()
		};
		// Right quad (0..2 in X) — blue emissive.
		let right_quad = oa::render::MeshData {
			vertices: vec![
				oa::render::MeshVertex {
					position: oa::vlm::Vec3 {
						x: 0.0,
						y: -1.0,
						z: 0.0,
					},
					normal: oa::vlm::Vec3 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
					},
					uv: oa::vlm::Vec2 { x: 0.0, y: 1.0 },
					color: oa::vlm::Vec4 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
						w: 1.0,
					},
				},
				oa::render::MeshVertex {
					position: oa::vlm::Vec3 {
						x: 2.0,
						y: -1.0,
						z: 0.0,
					},
					normal: oa::vlm::Vec3 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
					},
					uv: oa::vlm::Vec2 { x: 1.0, y: 1.0 },
					color: oa::vlm::Vec4 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
						w: 1.0,
					},
				},
				oa::render::MeshVertex {
					position: oa::vlm::Vec3 {
						x: 2.0,
						y: 1.0,
						z: 0.0,
					},
					normal: oa::vlm::Vec3 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
					},
					uv: oa::vlm::Vec2 { x: 1.0, y: 0.0 },
					color: oa::vlm::Vec4 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
						w: 1.0,
					},
				},
				oa::render::MeshVertex {
					position: oa::vlm::Vec3 {
						x: 0.0,
						y: 1.0,
						z: 0.0,
					},
					normal: oa::vlm::Vec3 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
					},
					uv: oa::vlm::Vec2 { x: 0.0, y: 0.0 },
					color: oa::vlm::Vec4 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
						w: 1.0,
					},
				},
			],
			indices: vec![0, 1, 2, 0, 2, 3],
			..Default::default()
		};
		let scene = oa::render::Scene {
			stage_root: None,
			texture_paths: Vec::new(),
			default_camera: None,
			meshes: vec![
				oa::render::SceneMesh {
					id: mesh_a,
					name: "left".into(),
					data: left_quad,
				},
				oa::render::SceneMesh {
					id: mesh_b,
					name: "right".into(),
					data: right_quad,
				},
			],
			materials: vec![
				oa::render::SceneMaterial {
					id: red_id,
					name: "red".into(),
					data: oa::render::Material::Surface(oa::render::SurfaceMaterial {
						emission_color: [1.0, 0.0, 0.0],
						emission_scale: 1.0,
						..Default::default()
					}),
				},
				oa::render::SceneMaterial {
					id: blue_id,
					name: "blue".into(),
					data: oa::render::Material::Surface(oa::render::SurfaceMaterial {
						emission_color: [0.0, 0.0, 1.0],
						emission_scale: 1.0,
						..Default::default()
					}),
				},
			],
			nodes: vec![
				oa::render::SceneNode {
					id: oa::render::SceneNodeId(1),
					name: "left node".into(),
					parent: oa::render::SceneNodeId(0),
					mesh: mesh_a,
					material: Some(red_id),
					local_transform: oa::Transform::new(),
					visible: true,
				},
				oa::render::SceneNode {
					id: oa::render::SceneNodeId(2),
					name: "right node".into(),
					parent: oa::render::SceneNodeId(0),
					mesh: mesh_b,
					material: Some(blue_id),
					local_transform: oa::Transform::new(),
					visible: true,
				},
			],
			cameras: Vec::new(),
			lights: Vec::new(),
		};
		let camera = oa::render::Camera::new_orthographic(4.0, 2.0, 0.1, 10.0);
		renderer.begin_frame_scene(&scene, &camera)?;
		let pixels = renderer.submit_frame()?.consume_readback()?;
		let has_red = pixels
			.as_chunks::<4>()
			.0
			.iter()
			.any(|p| p[0] > 150 && p[1] < 20 && p[2] < 20);
		let has_blue = pixels
			.as_chunks::<4>()
			.0
			.iter()
			.any(|p| p[2] > 150 && p[0] < 20 && p[1] < 20);
		assert!(
			has_red,
			"heterogeneous scene: red emissive quad not found in output"
		);
		assert!(
			has_blue,
			"heterogeneous scene: blue emissive quad not found in output"
		);
		renderer.close()?;
		Ok(())
	}
);

#[test]
fn scene_validation_rejects_a_parent_cycle() {
	let scene = oa::render::Scene {
		stage_root: None,
		texture_paths: Vec::new(),
		default_camera: None,
		meshes: vec![],
		materials: vec![],
		nodes: vec![
			oa::render::SceneNode {
				id: oa::render::SceneNodeId(1),
				name: "a".into(),
				parent: oa::render::SceneNodeId(2),
				mesh: oa::render::SceneMeshId(0),
				material: None,
				local_transform: oa::Transform::new(),
				visible: true,
			},
			oa::render::SceneNode {
				id: oa::render::SceneNodeId(2),
				name: "b".into(),
				parent: oa::render::SceneNodeId(1),
				mesh: oa::render::SceneMeshId(0),
				material: None,
				local_transform: oa::Transform::new(),
				visible: true,
			},
		],
		cameras: Vec::new(),
		lights: Vec::new(),
	};
	assert_eq!(
		oa::render::validate_scene(&scene)
			.expect_err("cycle accepted")
			.kind(),
		ErrorKind::InvalidArgument
	);
}

#[test]
fn quad_geometry_has_donor_winding_and_top_origin_uvs() {
	let quad = oa::render::create_quad(2.0, 4.0).expect("valid quad");
	assert_eq!(quad.indices, vec![0, 1, 2, 0, 2, 3]);
	assert_eq!(
		quad.vertices[0].position,
		oa::vlm::Vec3 {
			x: -1.0,
			y: 2.0,
			z: 0.0
		}
	);
	assert_eq!(quad.vertices[0].uv, oa::vlm::Vec2 { x: 0.0, y: 0.0 });
	assert_eq!(quad.vertices[2].uv, oa::vlm::Vec2 { x: 1.0, y: 1.0 });
	assert_eq!(
		oa::render::create_quad(0.0, 1.0)
			.expect_err("zero width accepted")
			.kind(),
		ErrorKind::InvalidArgument
	);
}

test_vk!(
	headless_renderer_draws_procedural_canvas_grid,
	runtime,
	"requires a hardware Vulkan graphics device",
	{
		let renderer = oa::render::Renderer::new(
			&runtime,
			oa::render::RendererConfig {
				width: 64,
				height: 64,
				target_slot_count: 1,
				max_vertex_count: 4,
				max_index_count: 6,
				clear_color: oa::Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		// Background + minor-grid only: cell interiors keep the gradient,
		// line pixels take the minor color.
		let frame = oa::render::CanvasGridFrame {
			dst_x: 0,
			dst_y: 0,
			dst_w: 64,
			dst_h: 64,
			origin: [32.0, 32.0],
			minor_spacing: [16.0, 16.0],
			major_every: 4,
			super_major_every: 4,
			thickness: [1.5, 2.0, 2.5, 3.0],
			background_top_rgba: 0xFF0000FF,
			background_bottom_rgba: 0xFF0000FF,
			minor_rgba: 0x00FF00FF,
			major_rgba: 0x0000FFFF,
			super_major_rgba: 0x0000FFFF,
			axis_rgba: 0xFFFFFFFF,
			fade_center: [32.0, 32.0],
			fade_radii: [16.0, 64.0],
			flags: 1 | 4,
		};
		renderer.begin_frame_canvas_grid(&frame)?;
		let pixels = renderer.submit_frame()?.consume_readback()?;
		let px = |x: usize, y: usize| pixels.as_chunks::<4>().0[y * 64 + x];
		// Cell interior (8,8): nearest minor line is 8px away — pure red
		// gradient background.
		let interior = px(8, 8);
		assert!(
			interior[0] > 200 && interior[1] < 40 && interior[2] < 40,
			"grid cell interior lost the red background: {interior:?}"
		);
		// (16,8) sits on the vertical minor line one spacing left of the
		// origin — no higher tier shares it, so the 1.5px-thick green minor
		// tier dominates.
		let line = px(16, 8);
		assert!(
			line[1] > 120 && line[0] < 120,
			"minor grid line missing at (16,8): {line:?}"
		);
		// (32,8) sits on the origin-crossing column, which is minor index 0
		// and therefore also a major index: the thicker blue major tier
		// blends over the minor line.
		let major = px(32, 8);
		assert!(
			major[2] > 120 && major[1] < 120,
			"major grid line missing at (32,8): {major:?}"
		);
		renderer.close()?;
		Ok(())
	}
);

fn temporary_path() -> std::path::PathBuf {
	let nonce = SystemTime::now()
		.duration_since(UNIX_EPOCH)
		.expect("system time before Unix epoch")
		.as_nanos();
	std::env::temp_dir().join(format!(
		"oa-render-texture-{}-{nonce}.png",
		std::process::id()
	))
}

test_vk!(
	headless_surface_eon_matches_normal_incidence_reference,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::{
			Color, Transform,
			render::{
				Camera, Material, MaterialId, Renderer, RendererConfig, Scene, SceneMaterial, SceneMesh,
				SceneMeshId, SceneNode, SceneNodeId, SurfaceMaterial, create_quad,
			},
			vlm::Vec3,
		};

		const SIZE: usize = 33;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: SIZE as u32,
				height: SIZE as u32,
				max_vertex_count: 4,
				max_index_count: 6,
				light_direction: [0.0, 0.0, 1.0],
				ambient: 0.0,
				clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
				..Default::default()
			},
		)?;
		let mut transform = Transform::new();
		transform.set_position(Vec3 {
			x: 0.0,
			y: 0.0,
			z: -1.0,
		});
		let mut scene = Scene {
			stage_root: None,
			texture_paths: Vec::new(),
			default_camera: None,
			meshes: vec![SceneMesh {
				id: SceneMeshId(1),
				name: "diffuse quad".into(),
				data: create_quad(1.0, 1.0)?,
			}],
			materials: vec![SceneMaterial {
				id: MaterialId(1),
				name: "diffuse".into(),
				data: Material::Surface(SurfaceMaterial {
					base_color: [1.0, 0.5, 0.0],
					specular_ior: 1.0,
					..Default::default()
				}),
			}],
			nodes: vec![SceneNode {
				id: SceneNodeId(1),
				name: "diffuse quad".into(),
				parent: SceneNodeId(0),
				mesh: SceneMeshId(1),
				material: Some(MaterialId(1)),
				local_transform: transform,
				visible: true,
			}],
			cameras: Vec::new(),
			lights: Vec::new(),
		};
		let camera = Camera::new_orthographic(2.0, 2.0, 0.1, 10.0);
		let render = |scene: &Scene| -> oa::Result<[u8; 4]> {
			renderer.collect()?;
			renderer.begin_frame_scene(scene, &camera)?;
			let bytes = renderer.submit_frame()?.consume_readback()?;
			Ok(bytes.as_chunks::<4>().0[SIZE * (SIZE / 2) + SIZE / 2])
		};
		let lambert = render(&scene)?;
		let Material::Surface(surface) = &mut scene.materials[0].data else {
			panic!("expected Surface");
		};
		surface.diffuse_roughness = 1.0;
		let eon = render(&scene)?;

		// JCGT Eq. 16 at normal incidence. The exact directional albedo
		// reduces to the Fujii A coefficient, independent of the fit.
		let pi = std::f64::consts::PI;
		let a = (1.5 - 2.0 / (3.0 * pi)).recip();
		let average = a * (1.0 + 2.0 / 3.0 - 28.0 / (15.0 * pi));
		for (channel, albedo) in [1.0, 0.5, 0.0].into_iter().enumerate() {
			let multiple = albedo * albedo * average / (1.0 - albedo * (1.0 - average));
			let expected = (albedo * a + multiple * (1.0 - a).powi(2) / (1.0 - average)) / pi;
			let display_byte = |value: f64| {
				let encoded = if value <= 0.0031308 {
					12.92 * value
				} else {
					1.055 * value.powf(1.0 / 2.4) - 0.055
				};
				(encoded * 255.0).round() as u8
			};
			assert!(
				lambert[channel].abs_diff(display_byte(albedo / pi)) <= 2,
				"{lambert:?}"
			);
			assert!(
				eon[channel].abs_diff(display_byte(expected)) <= 2,
				"{eon:?}, expected {expected}"
			);
		}
		renderer.close()
	}
);
