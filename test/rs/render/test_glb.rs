use oa::{
	Color, Result,
	render::{
		Camera, Material, MaterialId, Renderer, RendererConfig, SceneGridConfig, SceneMeshId,
		SceneNodeId, TextureHandle, compile_scene_packets, decode_glb, decode_gltf, load_glb,
		load_gltf, validate_scene,
	},
	vlm::Vec3,
};
use serde_json::{Value, json};

const FIXTURE: &[u8] = include_bytes!("../../fixtures/render/static-inspection.glb");
const WIDTH: usize = 96;
const HEIGHT: usize = 64;
const RECTANGLES: [[f32; 5]; 2] = [[-0.8, -0.7, 0.4, 0.7, 0.25], [-0.35, -0.5, 0.9, 0.65, 0.0]];
const TEXELS: [[u8; 3]; 4] = [
	[232, 140, 64],
	[128, 64, 216],
	[80, 216, 96],
	[250, 215, 58],
];

fn fixture_document() -> (Value, Vec<u8>) {
	let end = 20 + u32::from_le_bytes(FIXTURE[12..16].try_into().unwrap()) as usize;
	(
		serde_json::from_slice(&FIXTURE[20..end]).unwrap(),
		FIXTURE[end + 8..].to_vec(),
	)
}

fn make_glb(document: &Value, mut bin: Vec<u8>) -> Vec<u8> {
	let mut json = serde_json::to_vec(document).unwrap();
	json.resize(json.len().next_multiple_of(4), b' ');
	bin.resize(bin.len().next_multiple_of(4), 0);
	let mut glb = Vec::new();
	let length = 28 + json.len() + bin.len();
	glb.extend_from_slice(b"glTF");
	glb.extend_from_slice(&2_u32.to_le_bytes());
	glb.extend_from_slice(&(length as u32).to_le_bytes());
	for (kind, data) in [(b"JSON", json), (b"BIN\0", bin)] {
		glb.extend_from_slice(&(data.len() as u32).to_le_bytes());
		glb.extend_from_slice(kind);
		glb.extend_from_slice(&data);
	}
	glb
}

fn fixture_with(pointer: &str, value: Value) -> Vec<u8> {
	let (mut document, bin) = fixture_document();
	let (parent, name) = pointer.rsplit_once('/').unwrap();
	document.pointer_mut(parent).unwrap()[name] = value;
	make_glb(&document, bin)
}

fn assert_rejected(bytes: &[u8], message: &str) {
	let error = decode_glb(bytes)
		.err()
		.expect("malformed fixture was accepted");
	assert!(error.to_string().contains(message), "{error}");
}

#[test]
fn glb_file_matches_hand_built_geometry_and_materials() -> Result<()> {
	let asset = load_glb(concat!(
		env!("CARGO_MANIFEST_DIR"),
		"/test/fixtures/render/static-inspection.glb"
	))?;
	let scene = asset.scene();
	assert_eq!(scene.meshes.len(), 2);
	assert_eq!(scene.materials.len(), 2);
	assert_eq!(
		scene
			.nodes
			.iter()
			.map(|n| (n.id.0, n.parent.0, n.mesh.0))
			.collect::<Vec<_>>(),
		[
			(3, 0, 0),
			(1, 3, 0),
			(5, 1, 1),
			(6, 1, 2),
			(2, 3, 0),
			(7, 2, 1),
			(8, 2, 2)
		]
	);
	let Material::Surface(front) = &scene.materials[0].data else {
		panic!("expected Surface")
	};
	let Material::Surface(back) = &scene.materials[1].data else {
		panic!("expected Surface")
	};
	assert_eq!(front.base_color, [0.5, 0.75, 1.0]);
	assert_eq!(front.opacity, 0.2);
	assert_eq!(front.base_color_texture, Some(TextureHandle(1)));
	assert_eq!(back.base_color_texture, Some(TextureHandle(2)));
	assert_eq!((back.metalness, back.roughness), (0.2, 0.7));

	let (mesh, packets) = compile_scene_packets(scene)?;
	let mut expected_indices = Vec::new();
	for (index, packet) in packets.iter().enumerate() {
		let rectangle = index % 2;
		assert_eq!(packet.material_id, Some(MaterialId(rectangle as u64 + 1)));
		assert_eq!(
			(packet.index_start, packet.index_count),
			(6 * index as u32, 6)
		);
		let [left, bottom, right, top, z] = RECTANGLES[rectangle];
		for (corner, (x, y, u, v)) in [
			(left, bottom, 0.0, 1.0),
			(right, bottom, 1.0, 1.0),
			(right, top, 1.0, 0.0),
			(left, top, 0.0, 0.0),
		]
		.into_iter()
		.enumerate()
		{
			let actual = mesh.vertices[4 * index + corner];
			let (x, y) = if index < 2 {
				(-1.4 - y, 0.25 + x)
			} else {
				(1.4 - x, y - 0.15)
			};
			assert!((actual.position - Vec3 { x, y, z }).length_squared() < 1.0e-12);
			assert_eq!(
				actual.normal,
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: 1.0
				}
			);
			assert_eq!((actual.uv.x, actual.uv.y), (u, v));
		}
		let triangle_indices = if rectangle == 0 {
			[0, 1, 2, 0, 2, 3]
		} else {
			[0, 2, 1, 0, 3, 2]
		};
		expected_indices.extend(triangle_indices.map(|value| 4 * index as u32 + value));
	}
	assert_eq!(mesh.indices, expected_indices);
	Ok(())
}

#[test]
fn glb_accepts_skin_metadata_for_static_geometry() -> Result<()> {
	let (mut document, mut bin) = fixture_document();
	let offset = bin.len().next_multiple_of(4);
	bin.resize(offset, 0);
	for entry in [
		1.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
	] {
		bin.extend(entry.to_le_bytes());
	}
	let views = document["bufferViews"].as_array_mut().unwrap();
	let view = views.len();
	views.push(json!({"buffer": 0, "byteOffset": offset, "byteLength": 64}));
	let accessors = document["accessors"].as_array_mut().unwrap();
	let matrix = accessors.len();
	accessors.push(json!({"bufferView": view, "componentType": 5126, "count": 1, "type": "MAT4"}));
	document["buffers"][0]["byteLength"] = json!(bin.len());
	document["skins"] = json!([{"joints": [2], "inverseBindMatrices": matrix, "skeleton": 2}]);
	document["nodes"][0]["skin"] = json!(0);
	let asset = decode_glb(&make_glb(&document, bin.clone()))?;
	let original = decode_glb(FIXTURE)?;
	let (rigged, _) = compile_scene_packets(asset.scene())?;
	let (static_mesh, _) = compile_scene_packets(original.scene())?;
	assert_eq!(rigged, static_mesh);
	document["skins"][0]["inverseBindMatrices"] = json!(0);
	assert_rejected(&make_glb(&document, bin), "inverseBindMatrices");
	Ok(())
}

#[test]
fn glb_defaults_and_scene_selection() -> Result<()> {
	let (mut document, bin) = fixture_document();
	document.as_object_mut().unwrap().remove("scene");
	assert_eq!(
		decode_glb(&make_glb(&document, bin.clone()))?.scene().nodes[0].id,
		SceneNodeId(3)
	);
	document["scene"] = json!(1);
	let primitive = document["meshes"][0]["primitives"][0]
		.as_object_mut()
		.unwrap();
	primitive.remove("material");
	let attributes = primitive
		.get_mut("attributes")
		.unwrap()
		.as_object_mut()
		.unwrap();
	attributes.remove("NORMAL");
	attributes.remove("TEXCOORD_0");
	let asset = decode_glb(&make_glb(&document, bin))?;
	let scene = asset.scene();
	assert_eq!(scene.nodes[0].id, SceneNodeId(4));
	assert_eq!(scene.nodes[1].mesh, SceneMeshId(1));
	assert_eq!(scene.nodes[1].material, None);
	assert_eq!(scene.meshes[0].data.vertices[0].normal.z, 1.0);
	assert_eq!(scene.meshes[0].data.vertices[0].uv.x, 0.0);
	Ok(())
}

#[test]
fn glb_reuses_identical_uv_streams_across_material_maps() -> Result<()> {
	let (mut document, mut bin) = fixture_document();
	document["materials"][0]["normalTexture"] = json!({"index": 0, "texCoord": 1});
	let primary = decode_glb(FIXTURE)?.scene().meshes[0]
		.data
		.vertices
		.iter()
		.map(|vertex| vertex.uv)
		.collect::<Vec<_>>();
	let views = document["bufferViews"].as_array_mut().unwrap();
	let view = views.len();
	views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": primary.len() * 8}));
	for uv in primary {
		bin.extend(uv.x.to_le_bytes());
		bin.extend(uv.y.to_le_bytes());
	}
	document["buffers"][0]["byteLength"] = json!(bin.len());
	let accessors = document["accessors"].as_array_mut().unwrap();
	let accessor = accessors.len();
	accessors.push(json!({"bufferView": view, "componentType": 5126, "count": 4, "type": "VEC2"}));
	document["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"] = json!(accessor);
	decode_glb(&make_glb(&document, bin.clone()))?;
	let offset = bin.len() - 8;
	bin[offset..offset + 4].copy_from_slice(&10.0_f32.to_le_bytes());
	assert_rejected(&make_glb(&document, bin), "distinct UV streams");
	Ok(())
}

#[test]
fn glb_previews_triangles_in_a_mixed_line_and_triangle_scene() -> Result<()> {
	let (mut document, bin) = fixture_document();
	document["meshes"][0]["primitives"][0]["mode"] = json!(1);
	let asset = decode_glb(&make_glb(&document, bin))?;
	assert_eq!(asset.scene().meshes.len(), 1);
	Ok(())
}

#[test]
fn glb_rejects_malformed_and_unsupported_assets() {
	for end in [0, 3, 12, 19, FIXTURE.len() - 1] {
		assert!(decode_glb(&FIXTURE[..end]).is_err());
	}
	for (pointer, value, message) in [
		("/asset/version", json!("1.0"), "glTF 2.0"),
		(
			"/extensionsRequired",
			json!(["KHR_draco_mesh_compression"]),
			"outside this profile",
		),
		("/buffers/0/uri", json!("geometry.bin"), "embedded"),
		(
			"/images/1/uri",
			json!("https://example.test/texture.jpg"),
			"exactly one",
		),
		("/bufferViews/0/byteStride", json!(5), "stride"),
		("/bufferViews/0/byteOffset", json!(2), "alignment"),
		(
			"/bufferViews/1/byteLength",
			json!(usize::MAX),
			"exceeds its buffer",
		),
		("/accessors/0/count", json!(usize::MAX), "range"),
		("/accessors/0/count", json!(5), "exceeds its buffer view"),
		("/accessors/0/sparse", json!({}), "unknown field"),
		("/accessors/0/min", json!([0, 0, 0]), "min/max"),
		("/nodes/0/children", json!([2]), "cycle"),
		("/nodes/1/children", json!([0]), "multiple parent"),
		("/nodes/1/scale", json!([1, 1, 1]), "mutually exclusive"),
		("/nodes/0/scale", json!([0, 1, 1]), "singular"),
		("/nodes/0/rotation", json!([0, 0, 0, 0]), "unit quaternion"),
		("/nodes/0/mesh", json!(7), "missing mesh"),
		("/scenes/0/nodes", json!([0]), "already has a parent"),
		("/scenes/0/nodes", json!([2, 2]), "root twice"),
		("/scene", json!(9), "scene is missing"),
		("/textures/0/source", json!(10), "missing image"),
		("/samplers/0/wrapS", json!(33071), "linear repeat"),
		("/images/0/mimeType", json!("image/jpeg"), "MIME"),
		("/materials/0/alphaMode", json!("UNKNOWN"), "alphaMode"),
		("/meshes/0/primitives/0/mode", json!(5), "indexed triangles"),
	] {
		assert_rejected(&fixture_with(pointer, value), message);
	}
	let (document, bin) = fixture_document();
	let mut bad_vertex = bin.clone();
	bad_vertex[..4].copy_from_slice(&f32::NAN.to_le_bytes());
	assert_rejected(&make_glb(&document, bad_vertex), "nonfinite FP32");
	let mut bad_index = bin.clone();
	let offset = document["bufferViews"][1]["byteOffset"].as_u64().unwrap() as usize;
	bad_index[offset..offset + 2].copy_from_slice(&4_u16.to_le_bytes());
	assert_rejected(
		&make_glb(&document, bad_index),
		"index exceeds vertex count",
	);
	let mut broken_png = bin;
	let offset = document["bufferViews"][4]["byteOffset"].as_u64().unwrap() as usize;
	broken_png[offset + 8] = 0xff;
	assert_rejected(&make_glb(&document, broken_png), "GLB embedded image");
}

#[test]
fn scene_validation_reports_missing_ancestor_in_child_first_order() {
	let asset = decode_glb(FIXTURE).unwrap();
	let mut scene = asset.scene().clone();
	scene.nodes.reverse();
	scene.nodes.last_mut().unwrap().parent = SceneNodeId(99);
	assert!(validate_scene(&scene).is_err());
}

test_vk!(
	glb_headless_indexed_color_and_occlusion,
	runtime,
	"requires a hardware Vulkan graphics device",
	{
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				max_vertex_count: 16,
				max_index_count: 24,
				max_materials_per_scene: 2,
				clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		let asset = decode_glb(FIXTURE)?.upload(&runtime)?;
		let camera = Camera::new_orthographic(6.0, 4.0, 0.1, 10.0);
		renderer.begin_frame_glb(&asset, &camera, None)?;
		renderer.cancel_frame()?;
		renderer.begin_frame_glb(&asset, &camera, None)?;
		drop(asset);
		let frame = renderer.submit_frame()?;
		let rgba = frame.consume_readback()?;
		assert_fixture_colors(&rgba);
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	glb_headless_mip_filters_use_linear_light_average_at_distance,
	runtime,
	"requires Vulkan graphics with filterable sRGB blits",
	{
		let (mut document, bin) = fixture_document();
		document["extensionsUsed"] = json!(["KHR_texture_transform"]);
		document["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"] =
			json!({"KHR_texture_transform": {"scale": [63.0, 57.0]}});
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				max_vertex_count: 16,
				max_index_count: 24,
				max_materials_per_scene: 2,
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(6.0, 4.0, 0.1, 10.0);
		let expected = filtered_png(0.5, 0.5);
		for filter in [9729, 9985, 9987] {
			document["samplers"][0]["minFilter"] = json!(filter);
			let asset = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;
			assert!(!asset.uses_linear_minification_fallback());
			renderer.collect()?;
			renderer.begin_frame_glb(&asset, &camera, None)?;
			let pixels = renderer.submit_frame()?.consume_readback()?;
			let mut average_matches = 0;
			for y in 27..40 {
				for x in 67..79 {
					let rgb = &pixels[(y * WIDTH + x) * 4..][..3];
					if rgb
						.iter()
						.zip(expected)
						.all(|(&actual, mean)| actual.abs_diff(mean) <= 2)
					{
						average_matches += 1;
					}
				}
			}
			if filter == 9729 {
				assert!(
					average_matches < 30,
					"base-level sampling produced {average_matches} matches"
				);
			} else {
				assert_eq!(average_matches, 156, "mip filter {filter}");
			}
		}
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	glb_headless_display_modes_draw_geometry_and_apply_lighting_maps,
	runtime,
	"requires a hardware Vulkan graphics device",
	{
		use oa::render::{GlbDisplayMode, ScenePostConfig};

		let fixture = decode_glb(FIXTURE)?;
		let (mesh, _) = compile_scene_packets(fixture.scene())?;
		let asset = fixture.upload(&runtime)?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				max_vertex_count: mesh.vertices.len() as u32,
				max_index_count: (mesh.indices.len() * 2) as u32,
				max_materials_per_scene: 2,
				clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(6.0, 4.0, 0.1, 10.0);
		let post = ScenePostConfig::default();
		let render = |asset: &_, mode| -> Result<Vec<u8>> {
			renderer.collect()?;
			let post = (mode == GlbDisplayMode::Rendered).then_some(&post);
			renderer.begin_frame_glb_with_mode(asset, &camera, mode, None, post)?;
			renderer.submit_frame()?.consume_readback()
		};
		let wire = render(&asset, GlbDisplayMode::Wireframe)?;
		let shaded = render(&asset, GlbDisplayMode::Shaded)?;
		let textured = render(&asset, GlbDisplayMode::Textured)?;
		let rendered = render(&asset, GlbDisplayMode::Rendered)?;
		let coverage = |pixels: &[u8]| {
			pixels
				.as_chunks::<4>()
				.0
				.iter()
				.filter(|p| p[3] == 255)
				.count()
		};
		assert!(coverage(&wire) > 100 && coverage(&wire) < coverage(&shaded));
		assert!(coverage(&shaded) > 300);
		assert_eq!(coverage(&shaded), coverage(&textured));
		assert_eq!(coverage(&shaded), coverage(&rendered));
		let neutral = |p: &[u8; 4]| p[0].abs_diff(p[2]) < 22;
		assert!(shaded.as_chunks::<4>().0.iter().all(neutral));
		assert!(
			textured
				.as_chunks::<4>()
				.0
				.iter()
				.filter(|p| p[3] == 255 && !neutral(p))
				.count()
				> 100
		);
		assert_ne!(textured, rendered);

		let (mut document, bin) = fixture_document();
		document["materials"][0]["normalTexture"] = json!({"index":1});
		document["materials"][0]["occlusionTexture"] = json!({"index":1});
		document["materials"][0]["pbrMetallicRoughness"]["metallicRoughnessTexture"] =
			json!({"index":1});
		document["materials"][0]["emissiveFactor"] = json!([0.6, 0.1, 0.0]);
		let mapped = decode_glb(&make_glb(&document, bin))?.upload(&runtime)?;
		assert_eq!(render(&mapped, GlbDisplayMode::Shaded)?, shaded);
		assert_eq!(render(&mapped, GlbDisplayMode::Textured)?, textured);
		assert_ne!(render(&mapped, GlbDisplayMode::Rendered)?, rendered);
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	glb_headless_scene_grid_draws_ground_plane_lines,
	runtime,
	"requires a hardware Vulkan graphics device",
	{
		let source = decode_glb(FIXTURE)?;
		let (mesh, _) = compile_scene_packets(source.scene())?;
		let config = RendererConfig {
			width: WIDTH as u32,
			height: HEIGHT as u32,
			target_slot_count: 1,
			max_vertex_count: u32::try_from(mesh.vertices.len()).unwrap(),
			max_index_count: u32::try_from(mesh.indices.len()).unwrap(),
			max_materials_per_scene: 2,
			clear_color: Color::new(0.15, 0.15, 0.15, 1.0),
			..Default::default()
		};
		let asset = source.upload(&runtime)?;
		let camera = Camera::new_perspective(
			Vec3 {
				x: 0.0,
				y: 3.0,
				z: 6.0,
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 0.0,
			},
			45.0,
			WIDTH as f32 / HEIGHT as f32,
			0.1,
			50.0,
		);
		let render = |grid: Option<&SceneGridConfig>| -> Result<Vec<u8>> {
			let renderer = Renderer::new(&runtime, config.clone())?;
			renderer.begin_frame_glb(&asset, &camera, grid)?;
			let frame = renderer.submit_frame()?;
			let rgba = frame.consume_readback()?;
			renderer.close()?;
			Ok(rgba)
		};
		let plain = render(None)?;
		let grid = SceneGridConfig {
			extent: 8.0,
			spacing: 0.5,
			axis_x_rgba: 0,
			axis_z_rgba: 0,
			..Default::default()
		};
		let minor = render(Some(&SceneGridConfig {
			major_every: 0,
			..grid
		}))?;
		let tiled = render(Some(&grid))?;
		let x_axis = render(Some(&SceneGridConfig {
			axis_x_rgba: SceneGridConfig::default().axis_x_rgba,
			..grid
		}))?;
		let z_axis = render(Some(&SceneGridConfig {
			axis_z_rgba: SceneGridConfig::default().axis_z_rgba,
			..grid
		}))?;
		let brighter = |before: &[u8], after: &[u8]| {
			before
				.as_chunks::<4>()
				.0
				.iter()
				.zip(after.as_chunks::<4>().0)
				.zip(plain.as_chunks::<4>().0)
				.filter(|((a, b), base)| {
					base[..3] == [38, 38, 38]
						&& b[0] > a[0].saturating_add(2)
						&& b[1] > a[1].saturating_add(2)
						&& b[2] > a[2].saturating_add(2)
				})
				.count()
		};
		let darker = |before: &[u8], after: &[u8]| {
			before
				.as_chunks::<4>()
				.0
				.iter()
				.zip(after.as_chunks::<4>().0)
				.zip(plain.as_chunks::<4>().0)
				.filter(|((a, b), base)| {
					base[..3] == [38, 38, 38]
						&& a[0] > b[0].saturating_add(8)
						&& a[1] > b[1].saturating_add(8)
						&& a[2] > b[2].saturating_add(8)
				})
				.count()
		};
		assert!(
			brighter(&plain, &minor) > 200,
			"minor lines should lift the floor"
		);
		assert!(
			brighter(&minor, &tiled) > 20,
			"decade lines should be brighter"
		);
		assert!(
			darker(&tiled, &x_axis) > 5,
			"the X axis should darken the floor"
		);
		assert!(
			darker(&tiled, &z_axis) > 5,
			"the Z axis should darken the floor"
		);
		Ok(())
	}
);

fn assert_fixture_colors(rgba: &[u8]) {
	assert_eq!(rgba.len(), WIDTH * HEIGHT * 4);
	let mut regions = [0; 4];
	for (index, color) in rgba.as_chunks::<4>().0.iter().enumerate() {
		let x = (index % WIDTH) as f32 / 16.0 - 3.0 + 1.0 / 32.0;
		let y = 2.0 - (index / WIDTH) as f32 / 16.0 - 1.0 / 32.0;
		let (x, y) = if x < 0.0 {
			(y - 0.25, -x - 1.4)
		} else {
			(1.4 - x, y + 0.15)
		};
		let distance = |rect: [f32; 5]| {
			let [l, b, r, t, _] = rect;
			(x - l).min(y - b).min(r - x).min(t - y)
		};
		let a = distance(RECTANGLES[0]);
		let b = distance(RECTANGLES[1]);
		// Avoid pixel centers on an ownership edge. Interior overlaps must
		// keep the nearer PNG even though the JPEG is submitted afterward.
		if a.abs() < 0.002 || b.abs() < 0.002 {
			continue;
		}
		let (expected, region) = if a > 0.0 {
			let [l, bottom, r, top, _] = RECTANGLES[0];
			(
				filtered_png((x - l) / (r - l), (top - y) / (top - bottom)),
				if b > 0.0 { 0 } else { 1 },
			)
		} else if b > 0.0 {
			([45, 99, 215], 2)
		} else {
			([0, 0, 0], 3)
		};
		regions[region] += 1;
		for channel in 0..3 {
			assert!(
				color[channel].abs_diff(expected[channel]) <= 4,
				"pixel ({}, {}), region {region}: {color:?} vs {expected:?}",
				index % WIDTH,
				index / WIDTH
			);
		}
		assert_eq!(color[3], 255);
	}
	assert!(regions.into_iter().all(|count| count > 100), "{regions:?}");
}

fn filtered_png(u: f32, v: f32) -> [u8; 3] {
	fn axis(uv: f32) -> (usize, f32) {
		let texel = uv * 2.0 - 0.5;
		(
			texel.floor().rem_euclid(2.0) as usize,
			texel.fract().rem_euclid(1.0),
		)
	}
	let (x, fx) = axis(u);
	let (y, fy) = axis(v);
	std::array::from_fn(|channel| {
		let linear = |column: usize, row: usize| {
			let value = f32::from(TEXELS[(row % 2) * 2 + (column % 2)][channel]) / 255.0;
			if value < 0.04045 {
				value / 12.92
			} else {
				((value + 0.055) / 1.055).powf(2.4)
			}
		};
		let mix = |left, right, t| left * (1.0 - t) + right * t;
		let top = mix(linear(x, y), linear(x + 1, y), fx);
		let bottom = mix(linear(x, y + 1), linear(x + 1, y + 1), fx);
		let value: f32 = mix(top, bottom, fy) * [0.5, 0.75, 1.0][channel];
		((1.055 * value.powf(1.0 / 2.4) - 0.055) * 255.0).round() as u8
	})
}

#[test]
fn glb_ignores_attribute_streams_the_raster_path_does_not_use() -> Result<()> {
	let (mut document, bin) = fixture_document();
	// Sketchfab exports carry second UV sets, vertex colors, skin weights and
	// custom streams; the raster path consumes none of them yet but must not
	// reject the document.
	document["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"] = json!(0);
	document["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = json!(0);
	document["meshes"][0]["primitives"][0]["attributes"]["JOINTS_0"] = json!(0);
	document["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"] = json!(0);
	document["meshes"][0]["primitives"][0]["attributes"]["_BATCHID"] = json!(0);
	let asset = decode_glb(&make_glb(&document, bin))?;
	assert_eq!(asset.scene(), decode_glb(FIXTURE)?.scene());
	Ok(())
}

#[test]
fn glb_accepts_sketchfab_style_lighting_metadata_for_base_color() -> Result<()> {
	let (mut document, mut bin) = fixture_document();
	let tangent_offset = bin.len();
	for _ in 0..4 {
		bin.extend(
			[1_f32, 0.0, 0.0, -1.0]
				.into_iter()
				.flat_map(f32::to_le_bytes),
		);
	}
	let views = document["bufferViews"].as_array_mut().unwrap();
	let tangent_view = views.len();
	views.push(json!({"buffer":0, "byteOffset":tangent_offset, "byteLength":64, "target":34962}));
	let accessors = document["accessors"].as_array_mut().unwrap();
	let tangent_accessor = accessors.len();
	accessors
		.push(json!({"bufferView":tangent_view, "componentType":5126, "type":"VEC4", "count":4}));
	document["buffers"][0]["byteLength"] = json!(bin.len());
	document["meshes"][0]["primitives"][0]["attributes"]["TANGENT"] = json!(tangent_accessor);
	document["materials"][0]["normalTexture"] = json!({"index":1});
	document["materials"][0]["occlusionTexture"] = json!({"index":1, "strength":0.5});
	document["materials"][0]["pbrMetallicRoughness"]["metallicRoughnessTexture"] = json!({"index":1});
	document["samplers"][0]["minFilter"] = json!(9987);
	let asset = decode_glb(&make_glb(&document, bin.clone()))?;
	assert_eq!(asset.scene(), decode_glb(FIXTURE)?.scene());

	document["materials"][0]["normalTexture"]["index"] = json!(1000);
	assert_rejected(
		&make_glb(&document, bin.clone()),
		"missing material texture",
	);
	document["materials"][0]["normalTexture"]["index"] = json!(1);
	bin[tangent_offset + 12..tangent_offset + 16].copy_from_slice(&0.5_f32.to_le_bytes());
	assert_rejected(&make_glb(&document, bin), "signed handedness");
	Ok(())
}

test_vk!(
	glb_scene_texture_composes_on_device_and_reuses_ring,
	runtime,
	"requires a hardware Vulkan graphics device",
	{
		let asset = decode_glb(FIXTURE)?.upload(&runtime)?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				max_vertex_count: 16,
				max_index_count: 24,
				max_materials_per_scene: 2,
				clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		let mut ui = oa::Ui::init(&runtime, WIDTH as u32, HEIGHT as u32)?;
		let camera = Camera::new_orthographic(6.0, 4.0, 0.1, 10.0);
		for _ in 0..5 {
			ui.begin_frame(0.0);
			renderer.collect()?;
			renderer.begin_frame_glb(
				&asset,
				&camera,
				Some(&oa::render::SceneGridConfig::default()),
			)?;
			let frame = renderer.submit_frame()?;
			ui.image_at(
				frame.color(),
				oa::ui::PixelRect::new(0, 0, WIDTH as u32, HEIGHT as u32),
			)?;
			drop(frame);
			ui.end_frame();
			assert_fixture_colors(&ui.render_rgba8()?);
		}
		ui.close()?;
		renderer.close()?;
		Ok(())
	}
);

// ── .gltf documents and admitted glTF extensions ─────────────────────────────

fn base64(bytes: &[u8]) -> String {
	const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
	for chunk in bytes.chunks(3) {
		let pad = 3 - chunk.len();
		let group = chunk.iter().fold(0_u32, |acc, &b| acc << 8 | u32::from(b)) << (pad * 8);
		for index in 0..4 - pad {
			out.push(ALPHABET[(group >> (18 - index * 6)) as usize & 63] as char);
		}
		out.push_str(&"=".repeat(pad));
	}
	out
}

/// Promote the fixture's embedded buffer and images to `data:` URIs.
fn fixture_gltf() -> Vec<u8> {
	let (mut document, bin) = fixture_document();
	document["buffers"][0]["uri"] = json!(format!(
		"data:application/octet-stream;base64,{}",
		base64(&bin)
	));
	for image in [0, 1] {
		let view = &document["bufferViews"][4 + image];
		let start = view["byteOffset"].as_u64().unwrap() as usize;
		let end = start + view["byteLength"].as_u64().unwrap() as usize;
		let mime = document["images"][image]["mimeType"]
			.as_str()
			.unwrap()
			.to_owned();
		let entry = document["images"][image].as_object_mut().unwrap();
		entry.remove("bufferView");
		entry.insert(
			"uri".into(),
			json!(format!("data:{mime};base64,{}", base64(&bin[start..end]))),
		);
	}
	serde_json::to_vec(&document).unwrap()
}

#[test]
fn decode_gltf_accepts_data_uri_resources() -> Result<()> {
	let asset = decode_gltf(&fixture_gltf())?;
	assert_eq!(asset.scene(), decode_glb(FIXTURE)?.scene());
	Ok(())
}

#[test]
fn decode_gltf_rejects_external_file_uris() {
	let (mut document, _bin) = fixture_document();
	document["buffers"][0]["uri"] = json!("scene.bin");
	let bytes = serde_json::to_vec(&document).unwrap();
	let error = decode_gltf(&bytes).err().unwrap().to_string();
	assert!(error.contains("external resource URIs"), "{error}");
}

#[test]
fn load_gltf_resolves_relative_file_resources() -> Result<()> {
	let (mut document, bin) = fixture_document();
	document["buffers"][0]["uri"] = json!("scene.bin");
	let dir = std::env::temp_dir().join(format!("oa-gltf-{}", std::process::id()));
	std::fs::create_dir_all(&dir).unwrap();
	std::fs::write(dir.join("scene.bin"), &bin).unwrap();
	for (image, name) in [("texture.png", 0_usize), ("texture.jpg", 1)] {
		let view = &document["bufferViews"][4 + name];
		let start = view["byteOffset"].as_u64().unwrap() as usize;
		let end = start + view["byteLength"].as_u64().unwrap() as usize;
		std::fs::write(dir.join(image), &bin[start..end]).unwrap();
		let entry = document["images"][name].as_object_mut().unwrap();
		entry.remove("bufferView");
		entry.insert("uri".into(), json!(image));
	}
	std::fs::write(
		dir.join("model.gltf"),
		serde_json::to_vec(&document).unwrap(),
	)
	.unwrap();
	let asset = load_gltf(dir.join("model.gltf"))?;
	std::fs::remove_dir_all(&dir).unwrap();
	assert_eq!(asset.scene(), decode_glb(FIXTURE)?.scene());
	Ok(())
}

#[test]
fn load_gltf_rejects_escaping_resource_uris() -> Result<()> {
	let dir = std::env::temp_dir().join(format!("oa-gltf-escape-{}", std::process::id()));
	std::fs::create_dir_all(&dir).unwrap();
	for (name, uri) in [
		("escape", "../escape.bin"),
		("absolute", "/tmp/escape.bin"),
		("schemed", "file:///tmp/escape.bin"),
	] {
		let (mut document, _bin) = fixture_document();
		document["buffers"][0]["uri"] = json!(uri);
		std::fs::write(
			dir.join("model.gltf"),
			serde_json::to_vec(&document).unwrap(),
		)
		.unwrap();
		let error = load_gltf(dir.join("model.gltf")).err().unwrap().to_string();
		assert!(
			error.contains("not admitted") || error.contains("plain relative"),
			"{name}: {error}"
		);
	}
	std::fs::remove_dir_all(&dir).unwrap();
	Ok(())
}

#[test]
fn gltf_accepts_optional_extensions_and_rejects_unknown_required_extensions() {
	let (mut document, bin) = fixture_document();
	document["extensionsUsed"] = json!(["KHR_materials_specular"]);
	document["materials"][0]["extensions"] =
		json!({"KHR_materials_specular": {"specularFactor": 0.5}});
	assert!(decode_glb(&make_glb(&document, bin.clone())).is_ok());
	document["extensionsRequired"] = json!(["KHR_materials_specular"]);
	assert_rejected(
		&make_glb(&document, bin),
		"required glTF extension KHR_materials_specular",
	);
	let bytes = fixture_with(
		"/extensionsUsed",
		json!([
			"KHR_materials_unlit",
			"KHR_materials_emissive_strength",
			"KHR_texture_transform"
		]),
	);
	assert!(decode_glb(&bytes).is_ok());
}

#[test]
fn glb_static_import_accepts_animation_table() {
	let (mut document, mut bin) = fixture_document();
	let views = document["bufferViews"].as_array_mut().unwrap();
	let time_view = views.len();
	views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": 8}));
	for time in [0.0_f32, 1.0] {
		bin.extend(time.to_le_bytes());
	}
	let translation_view = views.len();
	views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": 24}));
	bin.extend([0; 24]);
	document["buffers"][0]["byteLength"] = json!(bin.len());
	let accessors = document["accessors"].as_array_mut().unwrap();
	let time_accessor = accessors.len();
	accessors.push(json!({"bufferView": time_view, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0], "max": [1]}));
	let translation_accessor = accessors.len();
	accessors.push(
		json!({"bufferView": translation_view, "componentType": 5126, "count": 2, "type": "VEC3"}),
	);
	document["animations"] = json!([{
		"channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
		"samplers": [{"input": time_accessor, "output": translation_accessor}]
	}]);
	assert!(decode_glb(&make_glb(&document, bin)).is_ok());
}

#[test]
fn khr_materials_unlit_marks_the_surface() -> Result<()> {
	let (mut document, bin) = fixture_document();
	document["extensionsUsed"] = json!(["KHR_materials_unlit"]);
	document["materials"][0]["extensions"] = json!({"KHR_materials_unlit": {}});
	let asset = decode_glb(&make_glb(&document, bin))?;
	let Material::Surface(unlit) = &asset.scene().materials[0].data else {
		panic!("expected a surface material");
	};
	assert!(unlit.unlit);
	let Material::Surface(lit) = &asset.scene().materials[1].data else {
		panic!("expected a surface material");
	};
	assert!(!lit.unlit);
	Ok(())
}

#[test]
fn khr_emissive_strength_scales_emission() -> Result<()> {
	let (mut document, bin) = fixture_document();
	document["extensionsUsed"] = json!(["KHR_materials_emissive_strength"]);
	document["materials"][0]["emissiveFactor"] = json!([0.5, 0.25, 0.0]);
	document["materials"][0]["extensions"] =
		json!({"KHR_materials_emissive_strength": {"emissiveStrength": 3.0}});
	let asset = decode_glb(&make_glb(&document, bin.clone()))?;
	let Material::Surface(material) = &asset.scene().materials[0].data else {
		panic!("expected a surface material");
	};
	assert_eq!(material.emission_color, [0.5, 0.25, 0.0]);
	assert_eq!(material.emission_scale, 3.0);

	document["materials"][0]["extensions"] =
		json!({"KHR_materials_emissive_strength": {"emissiveStrength": -1.0}});
	assert_rejected(&make_glb(&document, bin), "emissive strength");
	Ok(())
}

#[test]
fn khr_texture_transform_sets_the_shared_uv_transform() -> Result<()> {
	let (mut document, bin) = fixture_document();
	document["extensionsUsed"] = json!(["KHR_texture_transform"]);
	document["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"] =
		json!({"KHR_texture_transform": {"offset": [0.25, 0.5], "rotation": 0.5, "scale": [2.0, 2.0]}});
	let asset = decode_glb(&make_glb(&document, bin))?;
	let Material::Surface(material) = &asset.scene().materials[0].data else {
		panic!("expected a surface material");
	};
	assert_eq!(material.uv_scale, [2.0, 2.0]);
	assert_eq!(material.uv_offset, [0.25, 0.5]);
	assert_eq!(material.uv_rotation, 0.5);
	Ok(())
}

#[test]
fn khr_texture_transform_rejects_differing_transforms_and_uv_sets() {
	let (mut document, bin) = fixture_document();
	document["extensionsUsed"] = json!(["KHR_texture_transform"]);
	document["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"] =
		json!({"KHR_texture_transform": {"offset": [0.25, 0.5]}});
	document["materials"][0]["normalTexture"] =
		json!({"index": 1, "extensions": {"KHR_texture_transform": {"offset": [0.0, 0.0]}}});
	assert_rejected(
		&make_glb(&document, bin.clone()),
		"differing KHR_texture_transforms",
	);

	document["materials"][0]["normalTexture"] =
		json!({"index": 1, "extensions": {"KHR_texture_transform": {"texCoord": 1}}});
	assert_rejected(&make_glb(&document, bin), "requires TEXCOORD_0");
}

test_vk!(
	glb_headless_unlit_material_bypasses_lighting_and_adds_emission,
	runtime,
	"requires a hardware Vulkan graphics device",
	{
		use oa::render::GlbDisplayMode;

		let (mut document, bin) = fixture_document();
		document["extensionsUsed"] = json!(["KHR_materials_unlit", "KHR_materials_emissive_strength"]);
		document["materials"][0]["emissiveFactor"] = json!([0.4, 0.0, 0.0]);
		document["materials"][0]["extensions"] = json!({
			"KHR_materials_unlit": {},
			"KHR_materials_emissive_strength": {"emissiveStrength": 1.0}
		});
		let fixture = decode_glb(&make_glb(&document, bin))?;
		let (mesh, _) = compile_scene_packets(fixture.scene())?;
		let unlit = fixture.upload(&runtime)?;
		let lit = decode_glb(FIXTURE)?.upload(&runtime)?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				max_vertex_count: mesh.vertices.len() as u32,
				max_index_count: (mesh.indices.len() * 2) as u32,
				max_materials_per_scene: 2,
				clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(6.0, 4.0, 0.1, 10.0);
		let render = |asset: &_, mode| -> Result<Vec<u8>> {
			renderer.collect()?;
			renderer.begin_frame_glb_with_mode(asset, &camera, mode, None, None)?;
			renderer.submit_frame()?.consume_readback()
		};
		let unlit_rgba = render(&unlit, GlbDisplayMode::Textured)?;
		let lit_rgba = render(&lit, GlbDisplayMode::Textured)?;
		// Both screen quads instance both materials, so the unlit material
		// appears on each side: every changed pixel must gain red emission,
		// while the lit material's pixels stay identical.
		let (mut lifted, mut changed, mut identical) = (0_usize, 0_usize, 0_usize);
		for (unlit_px, lit_px) in unlit_rgba
			.as_chunks::<4>()
			.0
			.iter()
			.zip(lit_rgba.as_chunks::<4>().0)
		{
			if unlit_px[3] != 255 {
				continue;
			}
			if unlit_px == lit_px {
				identical += 1;
			} else {
				changed += 1;
				lifted += usize::from(unlit_px[0] >= lit_px[0]);
			}
		}
		assert!(
			changed > 100 && identical > 100 && lifted == changed,
			"unlit emission should lift only its material: {changed} changed, {lifted} lifted, {identical} identical"
		);
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	glb_headless_post_resolve_encodes_and_applies_fx,
	runtime,
	"requires a hardware Vulkan graphics device",
	{
		use oa::render::{GlbDisplayMode, ScenePostConfig};

		let srgb_decode = |byte: u8| -> f32 {
			let value = f32::from(byte) / 255.0;
			if value <= 0.04045 {
				value / 12.92
			} else {
				((value + 0.055) / 1.055).powf(2.4)
			}
		};
		let srgb_encode = |linear: f32| -> u8 {
			let encoded = if linear <= 0.0031308 {
				linear * 12.92
			} else {
				1.055 * linear.powf(1.0 / 2.4) - 0.055
			};
			(encoded * 255.0).round().clamp(0.0, 255.0) as u8
		};
		// Host mirror of the shader's Khronos PBR Neutral curve (Apache-2.0).
		let pbr_neutral = |rgb: [f32; 3]| -> [f32; 3] {
			const COMPRESSION_START: f32 = 0.76;
			const DESATURATION: f32 = 0.15;
			let channel_min = rgb[0].min(rgb[1]).min(rgb[2]);
			let offset = if channel_min < 0.08 {
				channel_min * (1.0 - 6.25 * channel_min)
			} else {
				0.04
			};
			let mut color = [rgb[0] - offset, rgb[1] - offset, rgb[2] - offset];
			let peak = color[0].max(color[1]).max(color[2]);
			if peak < COMPRESSION_START {
				return color;
			}
			let shoulder = 1.0 - COMPRESSION_START;
			let mapped_peak = 1.0 - shoulder * shoulder / (peak + shoulder - COMPRESSION_START);
			let gray_weight = 1.0 - 1.0 / (1.0 + DESATURATION * (peak - mapped_peak));
			for channel in &mut color {
				*channel =
					*channel * (mapped_peak / peak) * (1.0 - gray_weight) + mapped_peak * gray_weight;
			}
			color
		};

		let fixture = decode_glb(FIXTURE)?;
		let (mesh, _) = compile_scene_packets(fixture.scene())?;
		let asset = fixture.upload(&runtime)?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				max_vertex_count: mesh.vertices.len() as u32,
				max_index_count: (mesh.indices.len() * 2) as u32,
				max_materials_per_scene: 2,
				// A mid-gray background exercises the resolve on every pixel.
				clear_color: Color::new(0.5, 0.5, 0.5, 0.0),
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(6.0, 4.0, 0.1, 10.0);
		let render = |post: Option<&ScenePostConfig>| -> Result<Vec<u8>> {
			renderer.collect()?;
			renderer.begin_frame_glb_with_mode(&asset, &camera, GlbDisplayMode::Rendered, None, post)?;
			renderer.submit_frame()?.consume_readback()
		};
		// The resolve always runs: `None` and `enabled: false` take the same
		// flag-free path (sRGB encode only), so both frames are identical.
		let plain = render(None)?;
		let flat = render(Some(&ScenePostConfig {
			enabled: false,
			..Default::default()
		}))?;
		assert_eq!(plain, flat);
		let tonemap = render(Some(&ScenePostConfig {
			vignette: 0.0,
			chromatic_aberration: 0.0,
			..Default::default()
		}))?;
		assert_ne!(plain, tonemap);

		// Per-pixel oracle: each non-clipped covered pixel of the tone-mapped
		// frame must equal encode(pbr_neutral(decode(plain))) within f16/UNORM
		// quantization.
		let mut checked = 0_usize;
		for (linear_px, mapped_px) in plain
			.as_chunks::<4>()
			.0
			.iter()
			.zip(tonemap.as_chunks::<4>().0)
		{
			if linear_px[3] != 255 || linear_px[..3].iter().any(|&c| c >= 245) {
				continue;
			}
			let linear = [
				srgb_decode(linear_px[0]),
				srgb_decode(linear_px[1]),
				srgb_decode(linear_px[2]),
			];
			let expected = pbr_neutral(linear).map(|c| srgb_encode(c.clamp(0.0, 1.0)));
			for channel in 0..3 {
				assert!(
					mapped_px[channel].abs_diff(expected[channel]) <= 5,
					"tone-mapped pixel {mapped_px:?} vs expected {expected:?} from linear {linear_px:?}"
				);
			}
			checked += 1;
		}
		assert!(checked > 100, "only {checked} oracle pixels");

		// Vignette darkens the outer band and leaves the frame center untouched.
		let vignette = render(Some(&ScenePostConfig {
			vignette: 1.0,
			chromatic_aberration: 0.0,
			..Default::default()
		}))?;
		let (mut darker, mut centered) = (0_usize, 0_usize);
		for (index, (mapped_px, dark_px)) in tonemap
			.as_chunks::<4>()
			.0
			.iter()
			.zip(vignette.as_chunks::<4>().0)
			.enumerate()
		{
			let u = (index % WIDTH) as f32 / WIDTH as f32;
			let v = (index / WIDTH) as f32 / HEIGHT as f32;
			let distance = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt() * std::f32::consts::SQRT_2;
			if distance > 0.8 && dark_px[0] + 3 < mapped_px[0] {
				darker += 1;
			}
			if distance < 0.3 {
				assert_eq!(mapped_px, dark_px, "center pixel must not vignette");
				centered += 1;
			}
		}
		assert!(
			darker > WIDTH * HEIGHT / 16,
			"vignette should darken the corners: {darker}"
		);
		assert!(centered > 100, "center coverage {centered}");

		// Chromatic aberration splits channels asymmetrically near edges.
		let chroma = render(Some(&ScenePostConfig {
			vignette: 0.0,
			chromatic_aberration: 0.05,
			..Default::default()
		}))?;
		let center = ((HEIGHT / 2) * WIDTH + WIDTH / 2) * 4;
		assert_eq!(&tonemap[center..center + 4], &chroma[center..center + 4]);

		let asymmetric = tonemap
			.as_chunks::<4>()
			.0
			.iter()
			.zip(chroma.as_chunks::<4>().0)
			.filter(|(mapped_px, chroma_px)| {
				let red = i32::from(chroma_px[0]) - i32::from(mapped_px[0]);
				let blue = i32::from(chroma_px[2]) - i32::from(mapped_px[2]);
				(red - blue).abs() >= 3
			})
			.count();
		assert!(
			asymmetric > 20,
			"chroma should fringe channel edges: {asymmetric}"
		);
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	glb_headless_resolves_multisample_silhouettes_and_occludes_nearby_depth,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::render::{GlbDisplayMode, ScenePostConfig};

		let (mut document, mut bin) = fixture_document();
		let angle = 13.0_f32.to_radians();
		document["nodes"][0]["rotation"] = json!([0.0, 0.0, angle.sin(), angle.cos()]);
		// Move the rear quad inside the resolve's local view-space AO radius.
		document["accessors"][4]["min"][2] = json!(0.125);
		document["accessors"][4]["max"][2] = json!(0.125);
		let rear_view = &document["bufferViews"][2];
		let offset = rear_view["byteOffset"].as_u64().unwrap() as usize;
		let stride = rear_view["byteStride"].as_u64().unwrap() as usize;
		for vertex in 0..4 {
			let z = offset + vertex * stride + 8;
			bin[z..z + 4].copy_from_slice(&0.125_f32.to_le_bytes());
		}
		let fixture = decode_glb(&make_glb(&document, bin))?;
		let (mesh, _) = compile_scene_packets(fixture.scene())?;
		let asset = fixture.upload(&runtime)?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				max_vertex_count: mesh.vertices.len() as u32,
				max_index_count: mesh.indices.len() as u32,
				max_materials_per_scene: 2,
				clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(6.0, 4.0, 0.1, 10.0);
		let render = |post: &ScenePostConfig| -> Result<Vec<u8>> {
			renderer.collect()?;
			renderer.begin_frame_glb_with_mode(
				&asset,
				&camera,
				GlbDisplayMode::Rendered,
				None,
				Some(post),
			)?;
			renderer.submit_frame()?.consume_readback()
		};
		let neutral = ScenePostConfig {
			vignette: 0.0,
			chromatic_aberration: 0.0,
			..Default::default()
		};
		let base = render(&neutral)?;
		let aa = render(&ScenePostConfig {
			enabled: false,
			anti_aliasing: true,
			..neutral
		})?;
		let chroma_config = ScenePostConfig {
			tone_mapping: false,
			chromatic_aberration: 0.1,
			..neutral
		};
		let no_aa = render(&ScenePostConfig {
			enabled: false,
			..neutral
		})?;
		let no_aa_with_chroma = render(&chroma_config)?;
		let aa_with_chroma = render(&ScenePostConfig {
			anti_aliasing: true,
			..chroma_config
		})?;
		let ao = render(&ScenePostConfig {
			ambient_occlusion: 1.0,
			..neutral
		})?;
		let aa_with_ao = render(&ScenePostConfig {
			tone_mapping: false,
			anti_aliasing: true,
			ambient_occlusion: 1.0,
			..neutral
		})?;
		let strong_ao = render(&ScenePostConfig {
			ambient_occlusion: 2.0,
			..neutral
		})?;
		let small_radius = render(&ScenePostConfig {
			ambient_occlusion: 2.0,
			ambient_occlusion_radius: 0.25,
			..neutral
		})?;
		assert_eq!(
			small_radius, base,
			"small radius must exclude the rear quad"
		);
		assert!(
			strong_ao
				.as_chunks::<4>()
				.0
				.iter()
				.zip(ao.as_chunks::<4>().0)
				.any(|(strong, normal)| strong[..3] < normal[..3]),
			"strength 2 must increase the darkening"
		);

		assert!(
			base
				.as_chunks::<4>()
				.0
				.iter()
				.all(|px| matches!(px[3], 0 | 255))
		);
		assert!(
			aa.as_chunks::<4>()
				.0
				.iter()
				.filter(|px| (1..255).contains(&px[3]))
				.count()
				> 20
		);
		// 2× and 4× MSAA resolve opaque samples in exact coverage steps.
		assert!(
			aa.as_chunks::<4>()
				.0
				.iter()
				.all(|px| matches!(px[3], 0 | 64 | 128 | 191 | 255))
		);
		let mut multisampled_darkened = 0;
		// An outward fringe must survive compositing over the canvas. Its
		// premultiplied color and coverage must both reach past the mesh.
		let outward_fringe = |plain: &[u8], chroma: &[u8]| {
			plain
				.as_chunks::<4>()
				.0
				.iter()
				.zip(chroma.as_chunks::<4>().0)
				.filter(|(before, after)| {
					before[3] == 0 && after[3] > 16 && after[0].abs_diff(after[2]) > 16
				})
				.count()
		};
		let single_sample_fringe = outward_fringe(&no_aa, &no_aa_with_chroma);
		let multisample_fringe = outward_fringe(&aa, &aa_with_chroma);
		assert!(
			single_sample_fringe > 20 && multisample_fringe * 2 >= single_sample_fringe,
			"outward chroma fringe: {single_sample_fringe} single-sample, {multisample_fringe} MSAA"
		);
		for (before, after) in aa
			.as_chunks::<4>()
			.0
			.iter()
			.zip(aa_with_ao.as_chunks::<4>().0)
		{
			assert_eq!(before[3], after[3]);
			if before[3] == 255 && after[..3] < before[..3] {
				multisampled_darkened += 1;
			}
		}
		assert!(
			multisampled_darkened > 10,
			"SSAO must see the resolved depth"
		);
		let mut darkened = 0;
		for (before, after) in base.as_chunks::<4>().0.iter().zip(ao.as_chunks::<4>().0) {
			assert_eq!(before[3], after[3]);
			if before[3] == 0 {
				assert_eq!(before, after, "SSAO must leave the background alone");
			} else if u32::from(before[0]) + u32::from(before[1]) + u32::from(before[2])
				> u32::from(after[0]) + u32::from(after[1]) + u32::from(after[2]) + 3
			{
				darkened += 1;
			}
		}
		assert!(
			darkened > 10,
			"expected nearby occlusion, got {darkened} pixels"
		);
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	glb_headless_applies_mask_cutoff_and_blend_coverage,
	runtime,
	"requires a Vulkan raster device",
	{
		let (mut document, bin) = fixture_document();
		for material in document["materials"].as_array_mut().unwrap() {
			material["pbrMetallicRoughness"]["baseColorFactor"] = json!([1.0, 1.0, 1.0, 0.4]);
		}
		let opaque = decode_glb(&make_glb(&document, bin.clone()))?;
		let (mesh, _) = compile_scene_packets(opaque.scene())?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				max_vertex_count: mesh.vertices.len() as u32,
				max_index_count: mesh.indices.len() as u32,
				max_materials_per_scene: 2,
				clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(6.0, 4.0, 0.1, 10.0);
		let render = |asset: oa::render::GlbAsset| -> Result<Vec<u8>> {
			let asset = asset.upload(&runtime)?;
			renderer.collect()?;
			renderer.begin_frame_glb(&asset, &camera, None)?;
			renderer.submit_frame()?.consume_readback()
		};
		let opaque = render(opaque)?;
		assert!(
			opaque
				.as_chunks::<4>()
				.0
				.iter()
				.any(|pixel| pixel[3] == 255)
		);

		for material in document["materials"].as_array_mut().unwrap() {
			material["alphaMode"] = json!("MASK");
			material["alphaCutoff"] = json!(0.5);
		}
		let masked = render(decode_glb(&make_glb(&document, bin.clone()))?)?;
		assert!(masked.iter().all(|&channel| channel == 0));

		for material in document["materials"].as_array_mut().unwrap() {
			material["alphaMode"] = json!("BLEND");
		}
		let blended = render(decode_glb(&make_glb(&document, bin))?)?;
		assert!(
			blended
				.as_chunks::<4>()
				.0
				.iter()
				.any(|pixel| { pixel[3] == 102 && pixel[..3].iter().any(|&channel| channel > 0) })
		);
		assert!(
			blended
				.as_chunks::<4>()
				.0
				.iter()
				.all(|pixel| { pixel[3] < 255 && pixel[..3].iter().all(|&channel| channel <= pixel[3]) })
		);
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	glb_headless_studio_key_shadows_respect_cutouts_with_msaa,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::render::{GlbDisplayMode, ScenePostConfig};

		let (mut document, mut bin) = fixture_document();
		document["scene"] = json!(1);
		document["materials"][1]["pbrMetallicRoughness"] =
			json!({"baseColorFactor": [0.65, 0.65, 0.65, 1.0], "metallicFactor": 0.0});
		// Give the receiver the same front-facing winding as the caster.
		let index_start = document["bufferViews"][3]["byteOffset"].as_u64().unwrap() as usize;
		for (index, value) in [0_u32, 1, 2, 0, 2, 3].into_iter().enumerate() {
			let offset = index_start + 4 * index;
			bin[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
		}
		let opaque = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;
		document["materials"][0]["alphaMode"] = json!("MASK");
		document["materials"][0]["alphaCutoff"] = json!(0.5);
		let cutout = decode_glb(&make_glb(&document, bin))?.upload(&runtime)?;

		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: 192,
				height: 128,
				max_vertex_count: 8,
				max_index_count: 12,
				max_materials_per_scene: 2,
				target_slot_count: 1,
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(3.0, 2.0, 0.1, 10.0);
		let render = |asset: &oa::render::GlbScene, anti_aliasing| -> Result<Vec<u8>> {
			renderer.collect()?;
			renderer.begin_frame_glb_with_mode(
				asset,
				&camera,
				GlbDisplayMode::Rendered,
				None,
				Some(&ScenePostConfig {
					enabled: false,
					anti_aliasing,
					..Default::default()
				}),
			)?;
			renderer.submit_frame()?.consume_readback()
		};

		// The directional key points along (-0.65, 0.8, 1). The caster is
		// at z = 0.25, so the right edge of its shadow moves from x = 0.4
		// to x = 0.5625 on the receiver without covering x = 0.75.
		let shadow_pixel = (64 * 192 + 127) * 4;
		let lit_pixel = (64 * 192 + 144) * 4;
		for anti_aliasing in [false, true] {
			let shadow = render(&opaque, anti_aliasing)?;
			let open = render(&cutout, anti_aliasing)?;
			assert_eq!(shadow[shadow_pixel + 3], 255);
			assert_eq!(open[shadow_pixel + 3], 255);
			assert!(
				shadow[shadow_pixel] + 20 < open[shadow_pixel],
				"receiver under the key shadow: {} vs {} (MSAA {anti_aliasing})",
				shadow[shadow_pixel],
				open[shadow_pixel]
			);
			assert_eq!(
				&shadow[lit_pixel..lit_pixel + 4],
				&open[lit_pixel..lit_pixel + 4]
			);
		}
		renderer.close()?;
		Ok(())
	}
);
