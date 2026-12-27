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

const FIXTURE: &[u8] = include_bytes!("../../../fixtures/render/static-inspection.glb");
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
fn glb_supports_two_distinct_uv_streams_and_rejects_third() -> Result<()> {
	let (mut document, mut bin) = fixture_document();
	document["materials"][0]["normalTexture"] = json!({"index": 0, "texCoord": 1});
	let primary = decode_glb(FIXTURE)?.scene().meshes[0]
		.data
		.vertices
		.iter()
		.map(|vertex| vertex.uv)
		.collect::<Vec<_>>();
	let views = document["bufferViews"].as_array_mut().unwrap();
	let view1 = views.len();
	views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": primary.len() * 8}));
	for uv in &primary {
		bin.extend((uv.x + 0.5).to_le_bytes());
		bin.extend((uv.y + 0.25).to_le_bytes());
	}
	document["buffers"][0]["byteLength"] = json!(bin.len());
	let accessors = document["accessors"].as_array_mut().unwrap();
	let accessor1 = accessors.len();
	accessors.push(json!({"bufferView": view1, "componentType": 5126, "count": 4, "type": "VEC2"}));
	document["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"] = json!(accessor1);
	// Distinct TEXCOORD_0 + TEXCOORD_1 is supported natively via per-map UV sampling.
	decode_glb(&make_glb(&document, bin.clone()))?;

	// A third distinct UV stream (TEXCOORD_2) still requires per-map 3+ UV streams.
	document["materials"][0]["occlusionTexture"] = json!({"index": 0, "texCoord": 2});
	let views = document["bufferViews"].as_array_mut().unwrap();
	let view2 = views.len();
	views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": primary.len() * 8}));
	for uv in &primary {
		bin.extend((uv.x + 10.0).to_le_bytes());
		bin.extend(uv.y.to_le_bytes());
	}
	document["buffers"][0]["byteLength"] = json!(bin.len());
	let accessors = document["accessors"].as_array_mut().unwrap();
	let accessor2 = accessors.len();
	accessors.push(json!({"bufferView": view2, "componentType": 5126, "count": 4, "type": "VEC2"}));
	document["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_2"] = json!(accessor2);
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
		use oa::render::{SceneDisplayMode, ScenePostConfig};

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
			let post = (mode == SceneDisplayMode::Rendered).then_some(&post);
			renderer.begin_frame_glb_with_mode(asset, &camera, mode, None, post)?;
			renderer.submit_frame()?.consume_readback()
		};
		let wire = render(&asset, SceneDisplayMode::Wireframe)?;
		let shaded = render(&asset, SceneDisplayMode::Shaded)?;
		let textured = render(&asset, SceneDisplayMode::Textured)?;
		let rendered = render(&asset, SceneDisplayMode::Rendered)?;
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
		assert!(
			shaded
				.as_chunks::<4>()
				.0
				.iter()
				.all(|p| p[0] == p[2] && p[0] <= 128)
		);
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

		for (pointer, value) in [
			("/materials/0/normalTexture", json!({"index":1})),
			("/materials/0/occlusionTexture", json!({"index":1})),
			(
				"/materials/0/pbrMetallicRoughness/metallicRoughnessTexture",
				json!({"index":1}),
			),
			("/materials/0/emissiveFactor", json!([0.6, 0.1, 0.0])),
		] {
			let mapped = decode_glb(&fixture_with(pointer, value))?.upload(&runtime)?;
			assert_eq!(render(&mapped, SceneDisplayMode::Shaded)?, shaded);
			assert!(
				render(&mapped, SceneDisplayMode::Textured)? != textured,
				"{pointer} in Textured"
			);
			assert!(
				render(&mapped, SceneDisplayMode::Rendered)? != rendered,
				"{pointer} in Rendered"
			);
		}
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	glb_and_usd_render_equivalent_pbr_maps,
	runtime,
	"requires a Vulkan raster device",
	{
		use image_codec::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
		use oa::render::{SceneDisplayMode, load_usd};

		let (mut document, mut bin) = fixture_document();
		document["scene"] = json!(1);
		document["meshes"][0]["primitives"]
			.as_array_mut()
			.unwrap()
			.truncate(1);
		document["materials"][0] = json!({
			"pbrMetallicRoughness": {
				"baseColorFactor": [0.35, 0.21, 0.09, 1.0],
				"metallicRoughnessTexture": {"index": 2}
			},
			"occlusionTexture": {"index": 2},
			"normalTexture": {"index": 3}
		});
		let png = |texel: [u8; 3]| {
			let mut bytes = Vec::new();
			PngEncoder::new(&mut bytes)
				.write_image(&texel, 1, 1, ExtendedColorType::Rgb8)
				.unwrap();
			bytes
		};
		for (image, texel) in [(2, [96, 105, 150]), (3, [128, 55, 234])] {
			let data = png(texel);
			let views = document["bufferViews"].as_array_mut().unwrap();
			let view = views.len();
			bin.resize(bin.len().next_multiple_of(4), 0);
			views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": data.len()}));
			bin.extend_from_slice(&data);
			document["images"].as_array_mut().unwrap().push(json!({
				"bufferView": view, "mimeType": "image/png"
			}));
			document["textures"]
				.as_array_mut()
				.unwrap()
				.push(json!({"source": image}));
		}
		document["buffers"][0]["byteLength"] = json!(bin.len());
		let glb = decode_glb(&make_glb(&document, bin))?.upload(&runtime)?;

		// In USD the texture output replaces the authored input value. The
		// selected channels use different scales and its tangent frame is V-up.
		let usd = r#"#usda 1.0
def Material "Mat"
{
    token outputs:surface.connect = </Mat/Surface.outputs:surface>
    def Shader "Surface"
    {
        uniform token info:id = "UsdPreviewSurface"
        token outputs:surface
        color3f inputs:diffuseColor = (0.35, 0.21, 0.09)
        float inputs:metallic = 0.0
        float inputs:metallic.connect = </Mat/Scalars.outputs:b>
        float inputs:roughness = 1.0
        float inputs:roughness.connect = </Mat/Scalars.outputs:g>
        float inputs:occlusion.connect = </Mat/Scalars.outputs:r>
        normal3f inputs:normal.connect = </Mat/Normal.outputs:rgb>
    }
    def Shader "Scalars"
    {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @scalars.png@
        token inputs:sourceColorSpace = "raw"
        float4 inputs:scale = (0.5, 0.5, 2, 1)
        float outputs:r
        float outputs:g
        float outputs:b
    }
    def Shader "Normal"
    {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @normal.png@
        token inputs:sourceColorSpace = "raw"
        float4 inputs:scale = (2, 2, 2, 1)
        float4 inputs:bias = (-1, -1, -1, 0)
        float3 outputs:rgb
    }
}
def Mesh "Quad"
{
    int[] faceVertexCounts = [3, 3]
    int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
    point3f[] points = [(-0.8, -0.7, 0.25), (0.4, -0.7, 0.25), (0.4, 0.7, 0.25), (-0.8, 0.7, 0.25)]
    normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (interpolation = "vertex")
    texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (interpolation = "vertex")
    rel material:binding = </Mat>
}
"#;
		let dir = tempfile::tempdir().unwrap();
		let path = dir.path().join("scene.usda");
		std::fs::write(&path, usd).unwrap();
		std::fs::write(dir.path().join("scalars.png"), png([192, 210, 75])).unwrap();
		std::fs::write(dir.path().join("normal.png"), png([128, 200, 234])).unwrap();
		let usd = load_usd(path)?.upload(&runtime)?;

		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(3.0, 2.0, 0.1, 10.0);
		let render = |asset, mode| -> Result<_> {
			renderer.collect()?;
			renderer.begin_frame_glb_with_mode(asset, &camera, mode, None, None)?;
			renderer.submit_frame()?.consume_readback()
		};
		for mode in [SceneDisplayMode::Textured, SceneDisplayMode::Rendered] {
			let from_glb = render(&glb, mode)?;
			let from_usd = render(&usd, mode)?;
			let center = (HEIGHT / 2 * WIDTH + WIDTH / 2) * 4;
			assert!(from_glb[center] > 30 && from_glb[center + 3] == 255);
			let max_delta = from_glb
				.iter()
				.zip(&from_usd)
				.map(|(a, b)| a.abs_diff(*b))
				.max();
			assert!(
				max_delta <= Some(1),
				"{mode:?} GLB/USD readback differs by {max_delta:?}"
			);
		}
		renderer.close()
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
	oa::render::validate_scene(asset.scene())?;
	let baseline = decode_glb(FIXTURE)?;
	let Material::Surface(mat) = &asset.scene().materials[0].data else {
		panic!("expected Surface material");
	};
	let Material::Surface(base_mat) = &baseline.scene().materials[0].data else {
		panic!("expected Surface material");
	};
	assert_eq!(mat.base_color, base_mat.base_color);
	assert_eq!(mat.base_color_texture, base_mat.base_color_texture);
	// The added maps land on the second image (index 1 → handle 2).
	assert_eq!(mat.orm_texture, Some(oa::render::TextureHandle(2)));
	assert_eq!(mat.normal_texture, Some(oa::render::TextureHandle(2)));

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
	assert_eq!(asset.scene().texture_paths, ["texture.png", "texture.jpg"]);
	let mut expected = decode_glb(FIXTURE)?.scene().clone();
	expected.texture_paths = vec!["texture.png".to_owned(), "texture.jpg".to_owned()];
	assert_eq!(asset.scene(), &expected);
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
fn glb_applies_static_morph_targets_and_node_weight_overrides() -> Result<()> {
	let (mut document, mut bin) = fixture_document();
	let pos_accessor = document["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
		.as_u64()
		.unwrap() as usize;
	let vertex_count = document["accessors"][pos_accessor]["count"]
		.as_u64()
		.unwrap() as usize;
	let offset = bin.len().next_multiple_of(4);
	bin.resize(offset, 0);
	for _ in 0..vertex_count {
		for axis in [0.0_f32, 2.0, 0.0] {
			bin.extend(axis.to_le_bytes());
		}
	}
	let view = document["bufferViews"].as_array().unwrap().len();
	document["bufferViews"].as_array_mut().unwrap().push(
		json!({"buffer": 0, "byteOffset": offset, "byteLength": vertex_count * 12, "target": 34962}),
	);
	let delta_accessor = document["accessors"].as_array().unwrap().len();
	document["accessors"].as_array_mut().unwrap().push(json!({
		"bufferView": view,
		"componentType": 5126,
		"count": vertex_count,
		"type": "VEC3",
		"min": [0.0, 2.0, 0.0],
		"max": [0.0, 2.0, 0.0]
	}));
	document["buffers"][0]["byteLength"] = json!(bin.len());
	for primitive in document["meshes"][0]["primitives"].as_array_mut().unwrap() {
		primitive["targets"] = json!([{"POSITION": delta_accessor}]);
	}
	document["meshes"][0]["weights"] = json!([0.0]);

	let base = decode_glb(FIXTURE)?;
	let rest = decode_glb(&make_glb(&document, bin.clone()))?;
	assert_eq!(
		rest.scene().meshes[0].data.vertices[0].position,
		base.scene().meshes[0].data.vertices[0].position
	);

	document["meshes"][0]["weights"] = json!([0.5]);
	let half = decode_glb(&make_glb(&document, bin.clone()))?;
	let base_y = base.scene().meshes[0].data.vertices[0].position.y;
	assert!((half.scene().meshes[0].data.vertices[0].position.y - (base_y + 1.0)).abs() < 1.0e-5);

	document["nodes"][0]["weights"] = json!([1.0]);
	let overridden = decode_glb(&make_glb(&document, bin.clone()))?;
	let node0_draw = overridden
		.scene()
		.nodes
		.iter()
		.find(|n| n.mesh.0 != 0 && n.parent == SceneNodeId(1))
		.expect("node 0 draw");
	let node0_mesh = overridden
		.scene()
		.meshes
		.iter()
		.find(|m| m.id == node0_draw.mesh)
		.expect("node 0 morphed mesh");
	assert!((node0_mesh.data.vertices[0].position.y - (base_y + 2.0)).abs() < 1.0e-5);

	document["meshes"][0]["weights"] = json!([0.5, 0.25]);
	assert_rejected(&make_glb(&document, bin), "morph target count and weights");
	Ok(())
}

#[test]
fn khr_materials_pbr_specular_glossiness_converts_factors_and_textures() -> Result<()> {
	let (mut document, bin) = fixture_document();
	document["extensionsUsed"] = json!(["KHR_materials_pbrSpecularGlossiness"]);
	document["extensionsRequired"] = json!(["KHR_materials_pbrSpecularGlossiness"]);
	// Material 0: pure metallic factor-only (diffuse=[0,0,0], specular=[0.9,0.7,0.2], gloss=0.8)
	document["materials"][0] = json!({
		"name": "gold",
		"extensions": {
			"KHR_materials_pbrSpecularGlossiness": {
				"diffuseFactor": [0.0, 0.0, 0.0, 1.0],
				"specularFactor": [0.9, 0.7, 0.2],
				"glossinessFactor": 0.8
			}
		}
	});
	// Material 1: dielectric factor-only with alpha and textured specular-glossiness on Material 2
	document["materials"][1] = json!({
		"name": "matte",
		"extensions": {
			"KHR_materials_pbrSpecularGlossiness": {
				"diffuseFactor": [0.48, 0.24, 0.12, 0.75],
				"specularFactor": [0.0, 0.0, 0.0],
				"glossinessFactor": 0.3
			}
		}
	});
	document["materials"].as_array_mut().unwrap().push(json!({
		"name": "baked",
		"extensions": {
			"KHR_materials_pbrSpecularGlossiness": {
				"diffuseFactor": [0.5, 0.5, 0.5, 1.0],
				"diffuseTexture": {"index": 0},
				"specularFactor": [1.0, 1.0, 1.0],
				"glossinessFactor": 0.9,
				"specularGlossinessTexture": {"index": 1}
			}
		}
	}));
	let asset = decode_glb(&make_glb(&document, bin))?;
	let Material::Surface(gold) = &asset.scene().materials[0].data else {
		panic!("expected surface material");
	};
	assert!((gold.metalness - 1.0).abs() < 1.0e-5);
	assert!((gold.roughness - 0.2).abs() < 1.0e-5);
	assert!((gold.base_color[0] - 0.9).abs() < 1.0e-4);
	assert!((gold.base_color[1] - 0.7).abs() < 1.0e-4);
	assert!((gold.base_color[2] - 0.2).abs() < 1.0e-4);

	let Material::Surface(matte) = &asset.scene().materials[1].data else {
		panic!("expected surface material");
	};
	assert_eq!(matte.metalness, 0.0);
	assert!((matte.roughness - 0.7).abs() < 1.0e-5);
	assert!((matte.opacity - 0.75).abs() < 1.0e-5);

	let Material::Surface(baked) = &asset.scene().materials[2].data else {
		panic!("expected surface material");
	};
	assert!(baked.base_color_texture.is_some());
	assert_eq!(baked.base_color, [1.0, 1.0, 1.0]);
	assert_eq!(baked.metalness, 1.0);
	assert_eq!(baked.roughness, 1.0);
	Ok(())
}

#[test]
fn glb_hides_zero_scale_nodes_and_tolerates_matrix_rounding() -> Result<()> {
	let (mut document, bin) = fixture_document();
	document["nodes"][0]["scale"] = json!([0.0, 0.0, 0.0]);
	let asset = decode_glb(&make_glb(&document, bin.clone()))?;
	let hidden = asset
		.scene()
		.nodes
		.iter()
		.find(|node| node.id == SceneNodeId(1))
		.expect("node 0");
	assert!(!hidden.visible);

	let (mut document, bin) = fixture_document();
	// 32-bit JSON rounding drift (~5e-5 off-diagonal) in a pure TRS matrix is admitted.
	document["nodes"][1]["matrix"] = json!([
		1.0, 4.0e-5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0
	]);
	assert!(decode_glb(&make_glb(&document, bin.clone())).is_ok());

	// Genuine shear is still rejected.
	document["nodes"][1]["matrix"] = json!([
		1.0, 0.1, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0
	]);
	assert_rejected(&make_glb(&document, bin), "without shear");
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
		use oa::render::SceneDisplayMode;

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
		let unlit_rgba = render(&unlit, SceneDisplayMode::Textured)?;
		let lit_rgba = render(&lit, SceneDisplayMode::Textured)?;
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
		use oa::render::{SceneDisplayMode, ScenePostConfig, ToneMappingMode};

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
		// Host mirror of the shader's ACES filmic approximation (Hill RRT/ODT
		// fit on linear sRGB in/out).
		let aces_filmic = |rgb: [f32; 3]| -> [f32; 3] {
			const ACES_INPUT: [[f32; 3]; 3] = [
				[0.59719, 0.35458, 0.04823],
				[0.07600, 0.90834, 0.01566],
				[0.02840, 0.13383, 0.83777],
			];
			const ACES_OUTPUT: [[f32; 3]; 3] = [
				[1.60475, -0.53108, -0.07367],
				[-0.10208, 1.10813, -0.00605],
				[-0.00327, -0.07276, 1.07602],
			];
			let mul = |m: [[f32; 3]; 3], v: [f32; 3]| -> [f32; 3] {
				[
					m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
					m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
					m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
				]
			};
			let fitted = mul(ACES_INPUT, rgb)
				.map(|x| (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.432_951) + 0.238081));
			mul(ACES_OUTPUT, fitted)
		};
		let tone_map = |mode: ToneMappingMode, linear: [f32; 3]| -> [f32; 3] {
			match mode {
				ToneMappingMode::Srgb => linear,
				ToneMappingMode::Aces => aces_filmic(linear),
				ToneMappingMode::KhronosNeutral => pbr_neutral(linear),
			}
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
			renderer.begin_frame_glb_with_mode(
				&asset,
				&camera,
				SceneDisplayMode::Rendered,
				None,
				post,
			)?;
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
		let tone_only = ScenePostConfig {
			vignette: 0.0,
			chromatic_aberration: 0.0,
			..Default::default()
		};
		let tonemap = render(Some(&tone_only))?;
		assert_ne!(plain, tonemap);
		assert_eq!(
			plain,
			render(Some(&ScenePostConfig {
				tone_mapping_strength: 0.0,
				..tone_only
			}))?
		);
		for strength in [0.5, 0.75] {
			let partial = render(Some(&ScenePostConfig {
				tone_mapping_strength: strength,
				..tone_only
			}))?;
			assert_ne!(partial, plain);
			assert_ne!(partial, tonemap);
			for ((plain, full), partial) in plain
				.as_chunks::<4>()
				.0
				.iter()
				.zip(tonemap.as_chunks::<4>().0)
				.zip(partial.as_chunks::<4>().0)
			{
				assert_eq!(partial[3], full[3]);
				if full[3] != 255 {
					continue;
				}
				for channel in 0..3 {
					let unmapped = srgb_decode(plain[channel]);
					let mapped = srgb_decode(full[channel]);
					let expected = srgb_encode(unmapped + (mapped - unmapped) * strength);
					assert!(
						partial[channel].abs_diff(expected) <= 2,
						"tone blend {strength}: expected {expected}, got {}",
						partial[channel]
					);
				}
			}
		}

		// Per-pixel oracle: each non-clipped covered pixel of the tone-mapped
		// frame must equal encode(tone_map(decode(plain))) within f16/UNORM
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
			let expected =
				tone_map(tone_only.tone_mapping_mode, linear).map(|c| srgb_encode(c.clamp(0.0, 1.0)));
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
			let u = ((index % WIDTH) as f32 + 0.5) / WIDTH as f32;
			let v = ((index / WIDTH) as f32 + 0.5) / HEIGHT as f32;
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
		use oa::render::{SceneDisplayMode, ScenePostConfig};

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
				SceneDisplayMode::Rendered,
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
		let msaa_samples = renderer
			.supported_msaa_samples()
			.into_iter()
			.find(|&samples| samples >= 4)
			.unwrap_or(2);
		let aa = render(&ScenePostConfig {
			enabled: false,
			msaa_samples,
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
			msaa_samples,
			..chroma_config
		})?;
		let ao = render(&ScenePostConfig {
			ambient_occlusion: true,
			ambient_occlusion_softness: 0.0,
			..neutral
		})?;
		let soft_ao = render(&ScenePostConfig {
			ambient_occlusion: true,
			ambient_occlusion_softness: 3.0,
			..neutral
		})?;
		assert_ne!(soft_ao, ao, "softness must change the AO profile");
		assert!(
			base
				.as_chunks::<4>()
				.0
				.iter()
				.zip(soft_ao.as_chunks::<4>().0)
				.all(|(plain, soft)| plain[3] == soft[3] && (plain[3] != 0 || plain == soft))
		);
		let aa_with_ao = render(&ScenePostConfig {
			tone_mapping: false,
			msaa_samples,
			ambient_occlusion: true,
			..neutral
		})?;
		let strong_ao = render(&ScenePostConfig {
			ambient_occlusion: true,
			ambient_occlusion_strength: 2.0,
			ambient_occlusion_softness: 0.0,
			..neutral
		})?;
		let small_radius = render(&ScenePostConfig {
			ambient_occlusion: true,
			ambient_occlusion_strength: 2.0,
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
		let render = |asset: oa::render::SceneAsset| -> Result<Vec<u8>> {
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
		use oa::render::{SceneDisplayMode, ScenePostConfig};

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
		let cutout = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;
		document["nodes"][3]["translation"] = json!([-1.4, 0.0, -3.0]);
		document["nodes"]
			.as_array_mut()
			.unwrap()
			.push(json!({"mesh": 0, "translation": [1.6, 0.0, -12.0]}));
		document["scenes"][1]["nodes"] = json!([3, 4]);
		let cascaded_cutout = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;
		document["materials"][0]["alphaMode"] = json!("OPAQUE");
		let cascaded_opaque = decode_glb(&make_glb(&document, bin))?.upload(&runtime)?;

		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: 192,
				height: 128,
				max_vertex_count: 16,
				max_index_count: 24,
				max_materials_per_scene: 2,
				target_slot_count: 1,
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(3.0, 2.0, 0.1, 10.0);
		let render =
			|asset: &oa::render::SceneModel, camera: &Camera, anti_aliasing| -> Result<Vec<u8>> {
				renderer.collect()?;
				renderer.begin_frame_glb_with_mode(
					asset,
					camera,
					SceneDisplayMode::Rendered,
					None,
					Some(&ScenePostConfig {
						enabled: false,
						exposure_auto: false,
						exposure: 11.0,
						msaa_samples: if anti_aliasing { 4 } else { 1 },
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
			let shadow = render(&opaque, &camera, anti_aliasing)?;
			let open = render(&cutout, &camera, anti_aliasing)?;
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
		let perspective = Camera::new_perspective(
			Vec3::default(),
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: -1.0,
			},
			55.0,
			1.5,
			0.1,
			40.0,
		);
		let shadow = render(&cascaded_opaque, &perspective, false)?;
		let open = render(&cascaded_cutout, &perspective, false)?;
		let projection = perspective.get_projection_matrix();
		for (origin_x, depth) in [(-1.4_f32, 3.0_f32), (1.6, 12.0)] {
			// The two receivers fall in opposite corners of the shadow atlas.
			let pixel = |x: f32| {
				let ndc_x = (origin_x + x) * projection.m[0][0] / depth;
				(64 * 192 + ((ndc_x * 0.5 + 0.5) * 192.0) as usize) * 4
			};
			let blocked = pixel(0.49);
			let lit = pixel(0.75);
			assert_eq!(shadow[blocked + 3], 255);
			assert_eq!(open[blocked + 3], 255);
			assert!(
				shadow[blocked] + 20 < open[blocked],
				"receiver depth {depth}: shadow {} vs open {}",
				shadow[blocked],
				open[blocked]
			);
			assert_eq!(&shadow[lit..lit + 4], &open[lit..lit + 4]);
		}
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	glb_headless_transmission_keeps_reflections_on_zero_alpha,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::render::{SceneDisplayMode, ScenePostConfig};

		let (mut document, bin) = fixture_document();
		for material in document["materials"].as_array_mut().unwrap() {
			material["alphaMode"] = json!("BLEND");
			material["pbrMetallicRoughness"]["baseColorFactor"] = json!([1.0, 1.0, 1.0, 0.0]);
			material["pbrMetallicRoughness"]["metallicFactor"] = json!(0.0);
		}
		let ordinary = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;
		for material in document["materials"].as_array_mut().unwrap() {
			material["extensions"] = json!({
				"KHR_materials_transmission": {"transmissionFactor": 1.0},
				"KHR_materials_ior": {"ior": 1.5}
			});
		}
		let glass = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;
		document["materials"][0]["extensions"]["KHR_materials_transmission"]["transmissionTexture"] =
			json!({"index": 0});
		let masked_glass = decode_glb(&make_glb(&document, bin))?.upload(&runtime)?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				max_vertex_count: 16,
				max_index_count: 24,
				max_materials_per_scene: 2,
				clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(6.0, 4.0, 0.1, 10.0);
		let render = |asset, mode| -> Result<Vec<u8>> {
			renderer.collect()?;
			renderer.begin_frame_glb_with_mode(
				asset,
				&camera,
				mode,
				None,
				Some(&ScenePostConfig {
					enabled: false,
					..Default::default()
				}),
			)?;
			renderer.submit_frame()?.consume_readback()
		};
		for mode in [
			SceneDisplayMode::Shaded,
			SceneDisplayMode::Textured,
			SceneDisplayMode::Rendered,
		] {
			assert!(render(&ordinary, mode)?.iter().all(|&value| value == 0));
			let preview = render(&glass, mode)?;
			assert!(
				preview.as_chunks::<4>().0.iter().any(|pixel| {
					(1..255).contains(&pixel[3]) && pixel[..3].iter().any(|&value| value > 0)
				}),
				"{mode:?} must retain reflections on transmissive geometry"
			);
			assert_ne!(
				preview,
				render(&masked_glass, mode)?,
				"{mode:?} transmission texture"
			);
		}
		renderer.close()
	}
);

test_vk!(
	glb_headless_clearcoat_reflects_over_black_base,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::render::{SceneDisplayMode, ScenePostConfig};

		let (mut document, mut bin) = fixture_document();
		for material in document["materials"].as_array_mut().unwrap() {
			material["pbrMetallicRoughness"]["baseColorFactor"] = json!([0.0, 0.0, 0.0, 1.0]);
			material["pbrMetallicRoughness"]["metallicFactor"] = json!(1.0);
			material["pbrMetallicRoughness"]["roughnessFactor"] = json!(1.0);
		}
		let bare = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;
		for material in document["materials"].as_array_mut().unwrap() {
			material["extensions"] = json!({
				"KHR_materials_clearcoat": {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.25}
			});
		}
		let coated = decode_glb(&make_glb(&document, bin.clone()))?;
		let Material::Surface(surface) = &coated.scene().materials[0].data else {
			panic!("expected Surface");
		};
		assert_eq!((surface.coat_weight, surface.coat_roughness), (1.0, 0.25));
		let coated = coated.upload(&runtime)?;
		let view = document["bufferViews"].as_array().unwrap().len();
		let image = document["images"].as_array().unwrap().len();
		let texture = document["textures"].as_array().unwrap().len();
		bin.resize(bin.len().next_multiple_of(4), 0);
		let offset = bin.len();
		{
			use image_codec::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};

			PngEncoder::new(&mut bin)
				.write_image(&[0, 0, 255], 1, 1, ExtendedColorType::Rgb8)
				.unwrap();
		}
		document["bufferViews"]
			.as_array_mut()
			.unwrap()
			.push(json!({"buffer": 0, "byteOffset": offset, "byteLength": bin.len() - offset}));
		document["buffers"][0]["byteLength"] = json!(bin.len());
		document["images"]
			.as_array_mut()
			.unwrap()
			.push(json!({"bufferView": view, "mimeType": "image/png"}));
		document["textures"]
			.as_array_mut()
			.unwrap()
			.push(json!({"source": image}));
		for material in document["materials"].as_array_mut().unwrap() {
			material["extensions"]["KHR_materials_clearcoat"]["clearcoatRoughnessTexture"] =
				json!({"index": texture});
		}
		let smooth = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;
		for material in document["materials"].as_array_mut().unwrap() {
			material["extensions"]["KHR_materials_clearcoat"]["clearcoatNormalTexture"] =
				json!({"index": texture, "scale": 1.0});
		}
		let bumped = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;
		for material in document["materials"].as_array_mut().unwrap() {
			material["extensions"]["KHR_materials_clearcoat"]["clearcoatTexture"] =
				json!({"index": texture});
		}
		document["extensionsUsed"] = json!(["KHR_materials_clearcoat"]);
		document["extensionsRequired"] = json!(["KHR_materials_clearcoat"]);
		let masked = decode_glb(&make_glb(&document, bin))?.upload(&runtime)?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				max_vertex_count: 16,
				max_index_count: 24,
				max_materials_per_scene: 2,
				clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(6.0, 4.0, 0.1, 10.0);
		let render = |asset| -> Result<Vec<u8>> {
			renderer.collect()?;
			renderer.begin_frame_glb_with_mode(
				asset,
				&camera,
				SceneDisplayMode::Rendered,
				None,
				Some(&ScenePostConfig {
					enabled: false,
					..Default::default()
				}),
			)?;
			renderer.submit_frame()?.consume_readback()
		};
		let bare_pixels = render(&bare)?;
		let coated_pixels = render(&coated)?;
		assert!(
			bare_pixels
				.as_chunks::<4>()
				.0
				.iter()
				.zip(coated_pixels.as_chunks::<4>().0)
				.any(|(bare, coated)| bare[3] == 255
					&& coated[3] == 255
					&& coated[0] > bare[0].saturating_add(8))
		);
		let smooth_pixels = render(&smooth)?;
		assert_ne!(
			smooth_pixels, coated_pixels,
			"green must modulate coat roughness"
		);
		assert_ne!(
			render(&bumped)?,
			smooth_pixels,
			"coat normals must change the reflection"
		);
		assert_eq!(
			render(&masked)?,
			bare_pixels,
			"zero red must remove the coat"
		);
		renderer.close()
	}
);

test_vk!(
	glb_headless_volume_textures_scale_and_roughness_with_msaa,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::render::{SceneDisplayMode, ScenePostConfig};

		let (mut document, mut bin) = fixture_document();
		document["scene"] = json!(1);
		let index_start = document["bufferViews"][3]["byteOffset"].as_u64().unwrap() as usize;
		for (index, value) in [0_u32, 1, 2, 0, 2, 3].into_iter().enumerate() {
			let offset = index_start + 4 * index;
			bin[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
		}
		document["materials"][0] = json!({
			"doubleSided": true,
			"pbrMetallicRoughness": {"metallicFactor": 0.0},
			"extensions": {
				"KHR_materials_transmission": {"transmissionFactor": 1.0},
				"KHR_materials_ior": {"ior": 1.0}
			}
		});
		document["materials"][1] = json!({
			"doubleSided": true,
			"extensions": {"KHR_materials_unlit": {}}
		});
		let thin = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;

		// Dark plastic over an independently blended layer, like the robe material.
		let mut layers = document.clone();
		layers["materials"][0]["alphaMode"] = json!("BLEND");
		layers["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] =
			json!([0.0, 0.0, 0.0, 0.25]);
		layers["materials"][1]["alphaMode"] = json!("BLEND");
		layers["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"] =
			json!([0.0, 1.0, 0.0, 0.75]);
		let layers = decode_glb(&make_glb(&layers, bin.clone()))?.upload(&runtime)?;
		document["materials"][0]["extensions"]["KHR_materials_volume"] = json!({
			"thicknessFactor": 0.3,
			"attenuationDistance": 0.3,
			"attenuationColor": [1.0, 0.0025, 0.0025]
		});
		document["extensionsRequired"] = json!([
			"KHR_materials_transmission",
			"KHR_materials_ior",
			"KHR_materials_volume"
		]);
		document["extensionsUsed"] = document["extensionsRequired"].clone();
		let volume = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;
		let extension = "KHR_materials_volume";
		document["materials"][0]["extensions"][extension]["thicknessFactor"] =
			json!(0.3 * 128.0 / 255.0);
		let reduced = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;
		let mut scaled = document.clone();
		scaled["nodes"][3]["scale"] = json!([1.0, 1.0, 255.0 / 128.0]);
		let scaled = decode_glb(&make_glb(&scaled, bin.clone()))?.upload(&runtime)?;

		let mut frosted = document.clone();
		frosted["materials"][0]["extensions"]["KHR_materials_ior"]["ior"] = json!(1.5);
		frosted["materials"][0]["extensions"][extension]["attenuationColor"] = json!([1.0, 1.0, 1.0]);
		frosted["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"] = json!(0.0);
		let polished = decode_glb(&make_glb(&frosted, bin.clone()))?.upload(&runtime)?;
		frosted["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"] = json!(1.0);
		let frosted_asset = decode_glb(&make_glb(&frosted, bin.clone()))?.upload(&runtime)?;

		// At normal incidence the center ray hits the white backdrop. Tilt the
		// interface so refraction sends it left of that backdrop, still on screen.
		let mut tilted_bin = bin.clone();
		let normal_view = document["accessors"][1]["bufferView"].as_u64().unwrap() as usize;
		let normal_offset = document["bufferViews"][normal_view]["byteOffset"]
			.as_u64()
			.unwrap()
			+ document["accessors"][1]["byteOffset"].as_u64().unwrap();
		let normal_stride = document["bufferViews"][normal_view]["byteStride"]
			.as_u64()
			.unwrap();
		for vertex in 0..4 {
			let offset = (normal_offset + normal_stride * vertex) as usize;
			let tilt = std::f32::consts::FRAC_1_SQRT_2.to_le_bytes();
			tilted_bin[offset..offset + 4].copy_from_slice(&tilt);
			tilted_bin[offset + 8..offset + 12].copy_from_slice(&tilt);
		}
		frosted["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"] = json!(0.0);
		frosted["materials"][0]["extensions"][extension]["thicknessFactor"] = json!(1.8);
		let tilted = decode_glb(&make_glb(&frosted, tilted_bin.clone()))?.upload(&runtime)?;

		// Put a green opaque quad only in the displaced ray's footprint, closer
		// to the camera than the glass. The center must use the straight backdrop.
		let mut foreground = frosted;
		let mut primitive = foreground["meshes"][0]["primitives"][1].clone();
		primitive["material"] = json!(2);
		foreground["meshes"]
			.as_array_mut()
			.unwrap()
			.push(json!({"primitives": [primitive]}));
		foreground["materials"].as_array_mut().unwrap().push(json!({
			"doubleSided": true,
			"pbrMetallicRoughness": {"baseColorFactor": [0.0, 1.0, 0.0, 1.0]},
			"extensions": {"KHR_materials_unlit": {}}
		}));
		foreground["nodes"]
			.as_array_mut()
			.unwrap()
			.push(json!({"mesh": 1, "translation": [-1.25, 0.0, 0.5]}));
		foreground["scenes"][1]["nodes"]
			.as_array_mut()
			.unwrap()
			.push(json!(4));
		let foreground = decode_glb(&make_glb(&foreground, tilted_bin))?.upload(&runtime)?;

		use image_codec::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
		let view = document["bufferViews"].as_array().unwrap().len();
		let image = document["images"].as_array().unwrap().len();
		let texture = document["textures"].as_array().unwrap().len();
		bin.resize(bin.len().next_multiple_of(4), 0);
		let offset = bin.len();
		PngEncoder::new(&mut bin)
			.write_image(&[255, 128, 0], 1, 1, ExtendedColorType::Rgb8)
			.unwrap();
		document["bufferViews"]
			.as_array_mut()
			.unwrap()
			.push(json!({"buffer": 0, "byteOffset": offset, "byteLength": bin.len() - offset}));
		document["buffers"][0]["byteLength"] = json!(bin.len());
		document["images"]
			.as_array_mut()
			.unwrap()
			.push(json!({"bufferView": view, "mimeType": "image/png"}));
		document["textures"]
			.as_array_mut()
			.unwrap()
			.push(json!({"source": image}));
		document["materials"][0]["extensions"][extension]["thicknessFactor"] = json!(0.3);
		document["materials"][0]["extensions"][extension]["thicknessTexture"] =
			json!({"index": texture});
		let mapped = decode_glb(&make_glb(&document, bin))?.upload(&runtime)?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				max_vertex_count: 12,
				max_index_count: 18,
				max_materials_per_scene: 3,
				target_slot_count: 1,
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(3.0, 2.0, 0.1, 10.0);
		let render = |asset: &oa::render::SceneModel, anti_aliasing| -> Result<Vec<u8>> {
			renderer.collect()?;
			renderer.begin_frame_glb_with_mode(
				asset,
				&camera,
				SceneDisplayMode::Rendered,
				None,
				Some(&ScenePostConfig {
					enabled: false,
					msaa_samples: if anti_aliasing { 4 } else { 1 },
					..Default::default()
				}),
			)?;
			renderer.submit_frame()?.consume_readback()
		};
		let center = WIDTH * (HEIGHT / 2) + WIDTH / 2;
		for anti_aliasing in [false, true] {
			let layered = render(&layers, anti_aliasing)?;
			let green = layered.as_chunks::<4>().0[center];
			assert!(
				green[1] > 170 && green[0] < 60 && green[2] < 60,
				"{green:?}"
			);
			let thin = render(&thin, anti_aliasing)?;
			let volume = render(&volume, anti_aliasing)?;
			let white = thin.as_chunks::<4>().0[center];
			let red = volume.as_chunks::<4>().0[center];
			assert!(white[..3].iter().all(|&channel| channel > 240), "{white:?}");
			assert!(red[0] > 240 && red[1] < 15 && red[2] < 15, "{red:?}");
			let scaled_pixels = render(&scaled, anti_aliasing)?;
			assert_eq!(scaled_pixels.as_chunks::<4>().0[center], red);
			let polished = render(&polished, anti_aliasing)?;
			let frosted = render(&frosted_asset, anti_aliasing)?;
			let polished_pixel = polished.as_chunks::<4>().0[center];
			let frosted_pixel = frosted.as_chunks::<4>().0[center];
			assert!(
				polished_pixel[1] > 225 && frosted_pixel[1].saturating_add(30) < polished_pixel[1],
				"{polished_pixel:?} vs {frosted_pixel:?}"
			);
			let tilted = render(&tilted, anti_aliasing)?;
			let tilted_pixel = tilted.as_chunks::<4>().0[center];
			assert!(tilted_pixel[1] < 120, "{tilted_pixel:?}");
			let guarded = render(&foreground, anti_aliasing)?;
			let guarded_pixel = guarded.as_chunks::<4>().0[center];
			assert!(
				guarded_pixel[..3].iter().all(|&channel| channel > 225),
				"{guarded_pixel:?}"
			);
			let reduced = render(&reduced, anti_aliasing)?;
			let mapped = render(&mapped, anti_aliasing)?;
			let scalar_pixel = reduced.as_chunks::<4>().0[center];
			let mapped_pixel = mapped.as_chunks::<4>().0[center];
			assert!(
				scalar_pixel[1] > 30 && scalar_pixel[1] < 160,
				"{scalar_pixel:?}"
			);
			assert!(
				scalar_pixel
					.iter()
					.zip(mapped_pixel)
					.all(|(&a, b)| a.abs_diff(b) <= 1),
				"{scalar_pixel:?} vs {mapped_pixel:?}",
			);
		}
		renderer.close()
	}
);

test_vk!(
	glb_headless_surface_material_lobes,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::render::{AlphaMode, SurfaceMaterial};

		let (mut document, mut bin) = fixture_document();
		document["scene"] = json!(1);
		let index_start = document["bufferViews"][3]["byteOffset"].as_u64().unwrap() as usize;
		for (index, value) in [0_u32, 1, 2, 0, 2, 3].into_iter().enumerate() {
			let offset = index_start + 4 * index;
			bin[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
		}
		let asset = decode_glb(&make_glb(&document, bin))?;
		let mut scene = asset.scene().clone();
		let camera = Camera::new_orthographic(3.0, 2.0, 0.1, 10.0);
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				light_direction: [0.6, 0.1, 0.79],
				max_vertex_count: 8,
				max_index_count: 12,
				max_materials_per_scene: 2,
				target_slot_count: 1,
				..Default::default()
			},
		)?;
		let center = WIDTH * (HEIGHT / 2) + WIDTH / 2;
		let mut render = |surface| -> Result<[u8; 4]> {
			scene.materials[0].data = Material::Surface(surface);
			renderer.collect()?;
			renderer.begin_frame_scene(&scene, &camera)?;
			Ok(
				renderer
					.submit_frame()?
					.consume_readback()?
					.as_chunks::<4>()
					.0[center],
			)
		};
		let baseline = SurfaceMaterial {
			base_color: [0.4; 3],
			roughness: 0.35,
			alpha_mode: AlphaMode::Opaque,
			..Default::default()
		};
		let bare = render(baseline.clone())?;
		let coat = SurfaceMaterial {
			coat_weight: 1.0,
			coat_roughness: 0.35,
			..baseline.clone()
		};
		let clear = render(coat.clone())?;
		let absorbing = render(SurfaceMaterial {
			coat_color: [1.0, 0.1, 0.1],
			..coat
		})?;
		assert!(
			absorbing[1] < clear[1] && absorbing[0] == clear[0],
			"{absorbing:?} vs {clear:?}"
		);

		let anisotropic = SurfaceMaterial {
			specular_anisotropy: 0.85,
			..baseline.clone()
		};
		let parallel = render(anisotropic.clone())?;
		let perpendicular = render(SurfaceMaterial {
			specular_anisotropy_rotation: std::f32::consts::FRAC_PI_2,
			..anisotropic
		})?;
		assert!(
			parallel[0].abs_diff(perpendicular[0]) >= 2,
			"{parallel:?} vs {perpendicular:?}"
		);

		let fuzz = render(SurfaceMaterial {
			sheen_weight: 1.0,
			sheen_roughness: 1.0,
			sheen_color: [0.0, 0.0, 1.0],
			..baseline.clone()
		})?;
		assert!(fuzz[2] > fuzz[0], "{fuzz:?}");

		let scattering = render(SurfaceMaterial {
			subsurface_weight: 1.0,
			subsurface_color: [0.8, 0.1, 0.1],
			subsurface_radius: [1.0, 0.5, 0.5],
			..baseline
		})?;
		assert!(
			scattering[1] < bare[1] && scattering[0] > scattering[1],
			"{scattering:?} vs {bare:?}"
		);
		renderer.close()
	}
);

test_vk!(
	glb_headless_sorts_intersecting_transparency_per_sample,
	runtime,
	"requires a Vulkan raster device",
	{
		use image_codec::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
		use oa::render::{SceneDisplayMode, ScenePostConfig};

		let (mut document, mut bin) = fixture_document();
		document["scene"] = json!(1);
		let corners = [
			(-1.0_f32, -0.75_f32),
			(1.0, -0.75),
			(1.0, 0.75),
			(-1.0, 0.75),
		];
		for (layer, slope) in [-0.45_f32, 0.45].into_iter().enumerate() {
			let view = &document["bufferViews"][2 * layer];
			let start = view["byteOffset"].as_u64().unwrap() as usize;
			for ((x, y), vertex) in corners
				.into_iter()
				.zip(bin[start..start + 128].as_chunks_mut::<32>().0)
			{
				for (value, word) in [x, y, slope * x]
					.into_iter()
					.zip(vertex[..12].as_chunks_mut::<4>().0)
				{
					*word = value.to_le_bytes();
				}
			}
			document["accessors"][4 * layer]["min"] = json!([-1.0, -0.75, -0.45]);
			document["accessors"][4 * layer]["max"] = json!([1.0, 0.75, 0.45]);
		}
		let index_start = document["bufferViews"][3]["byteOffset"].as_u64().unwrap() as usize;
		for (value, word) in [0_u32, 1, 2, 0, 2, 3]
			.into_iter()
			.zip(bin[index_start..index_start + 24].as_chunks_mut::<4>().0)
		{
			*word = value.to_le_bytes();
		}
		for (index, color) in [[1.0, 0.0, 0.0, 0.5], [0.0, 0.0, 1.0, 0.5]]
			.into_iter()
			.enumerate()
		{
			document["materials"][index] = json!({
				"doubleSided": true,
				"alphaMode": "BLEND",
				"pbrMetallicRoughness": {"baseColorFactor": color},
				"extensions": {"KHR_materials_unlit": {}}
			});
		}
		let crossed = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;

		// Put both layers into one primitive with the same winding and material.
		// Constant UVs pick different texels so their composition order is observable.
		let mut folded_document = document.clone();
		let mut folded_bin = bin.clone();
		let mut vertices = Vec::new();
		for (layer, u) in [0.25_f32, 0.75].into_iter().enumerate() {
			let start = document["bufferViews"][2 * layer]["byteOffset"]
				.as_u64()
				.unwrap() as usize;
			let mut sheet = bin[start..start + 128].to_vec();
			for vertex in sheet.as_chunks_mut::<32>().0 {
				vertex[24..28].copy_from_slice(&u.to_le_bytes());
				vertex[28..32].copy_from_slice(&0.25_f32.to_le_bytes());
			}
			vertices.extend(sheet);
		}
		folded_document["bufferViews"][0]["byteOffset"] = json!(folded_bin.len());
		folded_document["bufferViews"][0]["byteLength"] = json!(vertices.len());
		folded_bin.extend(vertices);
		let indices = [0_u16, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
		folded_document["bufferViews"][1]["byteOffset"] = json!(folded_bin.len());
		folded_document["bufferViews"][1]["byteLength"] = json!(size_of_val(&indices));
		folded_bin.extend(indices.into_iter().flat_map(u16::to_le_bytes));
		let image_start = folded_bin.len();
		PngEncoder::new(&mut folded_bin)
			.write_image(&[255, 0, 0, 0, 0, 255], 2, 1, ExtendedColorType::Rgb8)
			.unwrap();
		folded_document["bufferViews"][4]["byteOffset"] = json!(image_start);
		folded_document["bufferViews"][4]["byteLength"] = json!(folded_bin.len() - image_start);
		folded_document["buffers"][0]["byteLength"] = json!(folded_bin.len());
		for accessor in &mut folded_document["accessors"].as_array_mut().unwrap()[..3] {
			accessor["count"] = json!(8);
		}
		folded_document["accessors"][3]["count"] = json!(indices.len());
		folded_document["meshes"][0]["primitives"]
			.as_array_mut()
			.unwrap()
			.truncate(1);
		folded_document["materials"][0]["pbrMetallicRoughness"] = json!({
			"baseColorFactor": [1.0, 1.0, 1.0, 0.5],
			"baseColorTexture": {"index": 0}
		});
		let folded = decode_glb(&make_glb(&folded_document, folded_bin))?.upload(&runtime)?;

		document["meshes"][0]["primitives"]
			.as_array_mut()
			.unwrap()
			.reverse();
		let reversed = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;
		document["materials"][1] = json!({
			"doubleSided": true,
			"alphaMode": "BLEND",
			"pbrMetallicRoughness": {"baseColorFactor": [0.5, 1.0, 1.0, 0.5], "metallicFactor": 0.0},
			"extensions": {
				"KHR_materials_transmission": {"transmissionFactor": 1.0},
				"KHR_materials_ior": {"ior": 1.0}
			}
		});
		let crossing_glass = decode_glb(&make_glb(&document, bin))?.upload(&runtime)?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
				target_slot_count: 1,
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(3.0, 2.0, 0.1, 10.0);
		let render = |asset, anti_aliasing| -> Result<[[u8; 4]; 2]> {
			renderer.collect()?;
			renderer.begin_frame_glb_with_mode(
				asset,
				&camera,
				SceneDisplayMode::Rendered,
				None,
				Some(&ScenePostConfig {
					enabled: false,
					msaa_samples: if anti_aliasing { 4 } else { 1 },
					..Default::default()
				}),
			)?;
			let bytes = renderer.submit_frame()?.consume_readback()?;
			let pixels = bytes.as_chunks::<4>().0;
			Ok([
				pixels[HEIGHT / 2 * WIDTH + 32],
				pixels[HEIGHT / 2 * WIDTH + 64],
			])
		};
		for anti_aliasing in [false, true, false] {
			let [left, right] = render(&crossed, anti_aliasing)?;
			assert_eq!([left, right], render(&reversed, anti_aliasing)?);
			// Linear 0.5 for the front layer and 0.25 for the rear layer.
			assert!(
				(185..=190).contains(&left[0]) && (134..=139).contains(&left[2]),
				"{left:?}"
			);
			assert!(
				(134..=139).contains(&right[0]) && (185..=190).contains(&right[2]),
				"{right:?}"
			);
			assert_eq!([left, right], render(&folded, anti_aliasing)?);

			let [left, right] = render(&crossing_glass, anti_aliasing)?;
			// Only the right side places glass in front of the red surface.
			assert!(
				(185..=190).contains(&left[0]) && (161..=169).contains(&right[0]),
				"{left:?} {right:?}"
			);
		}
		renderer.close()
	}
);

test_vk!(
	glb_headless_thin_sheet_composites_back_and_front_faces,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::render::{SceneDisplayMode, ScenePostConfig};

		let (mut document, mut bin) = fixture_document();
		document["scene"] = json!(1);
		document["materials"][0] = json!({
			"doubleSided": true,
			"alphaMode": "BLEND",
			"pbrMetallicRoughness": {"baseColorFactor": [0.5, 1.0, 1.0, 0.5], "metallicFactor": 0.0},
			"extensions": {
				"KHR_materials_transmission": {"transmissionFactor": 1.0},
				"KHR_materials_ior": {"ior": 1.0}
			}
		});
		document["materials"][1] =
			json!({"doubleSided":true,"extensions": {"KHR_materials_unlit": {}}});
		let front = bin[..128].to_vec();
		let mut back = front.clone();
		for vertex in back.as_chunks_mut::<32>().0 {
			vertex[8..12].copy_from_slice(&0.125_f32.to_le_bytes());
			vertex[20..24].copy_from_slice(&(-1.0_f32).to_le_bytes());
		}
		document["accessors"][0]["min"][2] = json!(0.125);
		document["bufferViews"][0]["byteOffset"] = json!(bin.len());
		document["bufferViews"][0]["byteLength"] = json!(front.len() + back.len());
		bin.extend(front);
		bin.extend(back);
		document["buffers"][0]["byteLength"] = json!(bin.len());
		for accessor in &mut document["accessors"].as_array_mut().unwrap()[..3] {
			accessor["count"] = json!(8);
		}
		let index_start = document["bufferViews"][1]["byteOffset"].as_u64().unwrap() as usize;
		for (index, value) in [0_u16, 1, 2, 4, 6, 5].into_iter().enumerate() {
			let offset = index_start + 2 * index;
			bin[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
		}
		let mut both = decode_glb(&make_glb(&document, bin.clone()))?.upload(&runtime)?;
		let glass_id = MaterialId(1);
		let surface = both.surface_material_mut(glass_id).unwrap();
		assert_eq!(surface.transmission_weight, 1.0);
		assert_eq!(surface.transmission_thickness, 0.0);
		document["materials"][0]["doubleSided"] = json!(false);
		let one = decode_glb(&make_glb(&document, bin))?.upload(&runtime)?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				max_vertex_count: 12,
				max_index_count: 12,
				max_materials_per_scene: 2,
				target_slot_count: 1,
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(3.0, 2.0, 0.1, 10.0);
		let render = |asset: &oa::render::SceneModel, anti_aliasing| -> Result<[u8; 4]> {
			renderer.collect()?;
			renderer.begin_frame_glb_with_mode(
				asset,
				&camera,
				SceneDisplayMode::Rendered,
				None,
				Some(&ScenePostConfig {
					enabled: false,
					msaa_samples: if anti_aliasing { 4 } else { 1 },
					..Default::default()
				}),
			)?;
			let pixels = renderer.submit_frame()?.consume_readback()?;
			Ok(pixels.as_chunks::<4>().0[39 * WIDTH + 53])
		};
		for anti_aliasing in [false, true] {
			let one = render(&one, anti_aliasing)?;
			let thin = render(&both, anti_aliasing)?;
			both
				.surface_material_mut(glass_id)
				.unwrap()
				.transmission_thickness = 0.125;
			let solid = render(&both, anti_aliasing)?;
			both
				.surface_material_mut(glass_id)
				.unwrap()
				.transmission_thickness = 0.0;
			// A covered face transmits 0.75 red. Two faces must transmit 0.75².
			assert!(
				(218..=231).contains(&one[0]) && (190..=207).contains(&thin[0]) && thin[1] > 245,
				"{one:?} vs {thin:?}"
			);
			// A thickness edit keeps the imported film's tint and shades the entry once.
			assert_eq!(one, solid);
		}
		renderer.close()
	}
);

test_vk!(
	glb_headless_native_surface_transmission_uses_world_space_absorption,
	runtime,
	"requires a Vulkan raster device",
	{
		let (mut document, bin) = fixture_document();
		document["scene"] = json!(1);
		let mut scene = decode_glb(&make_glb(&document, bin))?.scene().clone();
		let Material::Surface(surface) = &mut scene.materials[0].data else {
			panic!("expected Surface");
		};
		surface.specular_ior = 1.0;
		surface.metalness = 0.0;
		surface.transmission_weight = 1.0;
		surface.transmission_thickness = 0.125;
		surface.transmission_depth = 0.25;
		surface.transmission_color = [0.25, 1.0, 1.0];
		let Material::Surface(backdrop) = &mut scene.materials[1].data else {
			panic!("expected Surface");
		};
		backdrop.unlit = true;
		backdrop.base_color = [1.0; 3];
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(3.0, 2.0, 0.1, 10.0);
		renderer.begin_frame_scene(&scene, &camera)?;
		let pixels = renderer.submit_frame()?.consume_readback()?;
		let pixel = pixels.as_chunks::<4>().0[39 * WIDTH + 53];
		// 0.125 world units at a 0.25 reference distance gives sqrt(0.25).
		assert!(
			(185..=190).contains(&pixel[0]) && pixel[1..] == [255; 3],
			"{pixel:?}"
		);
		renderer.close()
	}
);

fn gi_ssr_quad_mesh(p: [[f32; 3]; 4], normal: [f32; 3]) -> oa::render::MeshData {
	use oa::render::{MeshData, MeshVertex};
	use oa::vlm::{Vec2, Vec4};
	let n = Vec3 {
		x: normal[0],
		y: normal[1],
		z: normal[2],
	};
	let vertices = p
		.into_iter()
		.zip([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
		.map(|(pos, uv)| MeshVertex {
			position: Vec3 {
				x: pos[0],
				y: pos[1],
				z: pos[2],
			},
			normal: n,
			uv: Vec2 { x: uv[0], y: uv[1] },
			color: Vec4 {
				x: 1.0,
				y: 1.0,
				z: 1.0,
				w: 1.0,
			},
		})
		.collect();
	let mut data = MeshData {
		vertices,
		indices: vec![0, 1, 2, 0, 2, 3],
		..Default::default()
	};
	oa::render::compute_bounds(&mut data);
	data
}

test_vk!(
	tier3_world_gi_illuminates_receiver_from_offscreen_emissive,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::render::{Scene, SceneMaterial, SceneMesh, SceneNode, SurfaceMaterial};
		// Receiver wall at z = 0 facing +Z (on-screen).
		let wall = gi_ssr_quad_mesh(
			[
				[-2.5, -2.5, 0.0],
				[2.5, -2.5, 0.0],
				[2.5, 2.5, 0.0],
				[-2.5, 2.5, 0.0],
			],
			[0.0, 0.0, 1.0],
		);
		// Emissive green panel at z = 3.5 facing -Z (behind camera at z = 2.0, off-screen).
		let emitter = gi_ssr_quad_mesh(
			[
				[2.0, -2.0, 3.5],
				[-2.0, -2.0, 3.5],
				[-2.0, 2.0, 3.5],
				[2.0, 2.0, 3.5],
			],
			[0.0, 0.0, -1.0],
		);
		let scene = Scene {
			stage_root: None,
			texture_paths: Vec::new(),
			default_camera: None,
			meshes: vec![
				SceneMesh {
					id: SceneMeshId(1),
					name: "wall".into(),
					data: wall,
				},
				SceneMesh {
					id: SceneMeshId(2),
					name: "emitter".into(),
					data: emitter,
				},
			],
			materials: vec![
				SceneMaterial {
					id: MaterialId(1),
					name: "diffuse_wall".into(),
					data: Material::Surface(SurfaceMaterial {
						base_color: [0.9, 0.9, 0.9],
						roughness: 0.9,
						metalness: 0.0,
						..Default::default()
					}),
				},
				SceneMaterial {
					id: MaterialId(2),
					name: "offscreen_emitter".into(),
					data: Material::Surface(SurfaceMaterial {
						base_color: [0.0, 0.0, 0.0],
						emission_color: [0.05, 1.0, 0.08],
						emission_scale: 12.0,
						..Default::default()
					}),
				},
			],
			nodes: vec![
				SceneNode {
					id: SceneNodeId(1),
					name: "wall".into(),
					parent: SceneNodeId(0),
					mesh: SceneMeshId(1),
					material: Some(MaterialId(1)),
					local_transform: oa::Transform::new(),
					visible: true,
				},
				SceneNode {
					id: SceneNodeId(2),
					name: "emitter".into(),
					parent: SceneNodeId(0),
					mesh: SceneMeshId(2),
					material: Some(MaterialId(2)),
					local_transform: oa::Transform::new(),
					visible: true,
				},
			],
			cameras: Vec::new(),
			lights: Vec::new(),
		};
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				ambient: 0.0,
				light_direction: [0.0, 0.0, -1.0],
				clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		let camera = Camera::new_perspective(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 2.0,
			},
			Vec3::default(),
			55.0,
			WIDTH as f32 / HEIGHT as f32,
			0.1,
			20.0,
		);
		let render_center = |world_gi: bool| -> Result<[u8; 4]> {
			renderer.collect()?;
			renderer.begin_frame_scene_with_post(
				&scene,
				&camera,
				Some(&oa::render::ScenePostConfig {
					enabled: false,
					world_gi,
					world_gi_strength: 1.5,
					..Default::default()
				}),
			)?;
			let pixels = renderer.submit_frame()?.consume_readback()?;
			Ok(pixels.as_chunks::<4>().0[(HEIGHT / 2) * WIDTH + (WIDTH / 2)])
		};
		let without_gi = render_center(false)?;
		let with_gi = render_center(true)?;
		assert!(
			without_gi[1] < 8,
			"expected dark receiver without world GI, got {without_gi:?}"
		);
		assert!(
			with_gi[1] > 180
				&& with_gi[1] > with_gi[0].saturating_add(80)
				&& with_gi[1] > with_gi[2].saturating_add(60),
			"expected green bounce from off-screen emissive with Tier 3 world GI: off={without_gi:?}, on={with_gi:?}"
		);
		renderer.close()
	}
);

test_vk!(
	ssr_reflects_emissive_object_on_glossy_metallic_floor,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::render::{Scene, SceneMaterial, SceneMesh, SceneNode, SurfaceMaterial};
		// Glossy metallic floor at y = 0 facing +Y.
		let floor = gi_ssr_quad_mesh(
			[
				[-4.0, 0.0, 4.0],
				[4.0, 0.0, 4.0],
				[4.0, 0.0, -4.0],
				[-4.0, 0.0, -4.0],
			],
			[0.0, 1.0, 0.0],
		);
		// Bright red emissive panel standing upright at z = -1.2 facing +Z.
		let emitter = gi_ssr_quad_mesh(
			[
				[-1.4, 0.05, -1.2],
				[1.4, 0.05, -1.2],
				[1.4, 2.2, -1.2],
				[-1.4, 2.2, -1.2],
			],
			[0.0, 0.0, 1.0],
		);
		let scene = Scene {
			stage_root: None,
			texture_paths: Vec::new(),
			default_camera: None,
			meshes: vec![
				SceneMesh {
					id: SceneMeshId(1),
					name: "floor".into(),
					data: floor,
				},
				SceneMesh {
					id: SceneMeshId(2),
					name: "emitter".into(),
					data: emitter,
				},
			],
			materials: vec![
				SceneMaterial {
					id: MaterialId(1),
					name: "chrome_floor".into(),
					data: Material::Surface(SurfaceMaterial {
						base_color: [0.95, 0.95, 0.95],
						roughness: 0.06,
						metalness: 1.0,
						..Default::default()
					}),
				},
				SceneMaterial {
					id: MaterialId(2),
					name: "red_emitter".into(),
					data: Material::Surface(SurfaceMaterial {
						base_color: [0.0, 0.0, 0.0],
						emission_color: [1.0, 0.12, 0.04],
						emission_scale: 3.5,
						..Default::default()
					}),
				},
			],
			nodes: vec![
				SceneNode {
					id: SceneNodeId(1),
					name: "floor".into(),
					parent: SceneNodeId(0),
					mesh: SceneMeshId(1),
					material: Some(MaterialId(1)),
					local_transform: oa::Transform::new(),
					visible: true,
				},
				SceneNode {
					id: SceneNodeId(2),
					name: "emitter".into(),
					parent: SceneNodeId(0),
					mesh: SceneMeshId(2),
					material: Some(MaterialId(2)),
					local_transform: oa::Transform::new(),
					visible: true,
				},
			],
			cameras: Vec::new(),
			lights: Vec::new(),
		};
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				ambient: 0.0,
				light_direction: [0.0, -1.0, 0.0],
				clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		let camera = Camera::new_perspective(
			Vec3 {
				x: 0.0,
				y: 1.1,
				z: 2.6,
			},
			Vec3 {
				x: 0.0,
				y: 0.35,
				z: -1.0,
			},
			50.0,
			WIDTH as f32 / HEIGHT as f32,
			0.1,
			30.0,
		);
		let render_floor = |ssr: bool| -> Result<[u8; 4]> {
			renderer.collect()?;
			renderer.begin_frame_scene_with_post(
				&scene,
				&camera,
				Some(&oa::render::ScenePostConfig {
					enabled: false,
					ssr,
					ssr_strength: 1.0,
					ssr_max_roughness: 0.55,
					..Default::default()
				}),
			)?;
			let pixels = renderer.submit_frame()?.consume_readback()?;
			// Sample the glossy floor in the lower-center below the standing panel.
			Ok(pixels.as_chunks::<4>().0[(HEIGHT * 3 / 4) * WIDTH + (WIDTH / 2)])
		};
		let without_ssr = render_floor(false)?;
		let with_ssr = render_floor(true)?;
		assert!(
			without_ssr[0] < 10,
			"expected dark glossy floor without SSR, got {without_ssr:?}"
		);
		assert!(
			with_ssr[0] > 180
				&& with_ssr[0] > with_ssr[1].saturating_add(60)
				&& with_ssr[1] > with_ssr[2].saturating_add(40),
			"expected red-orange reflection on metallic floor with SSR: off={without_ssr:?}, on={with_ssr:?}"
		);
		renderer.close()
	}
);

test_vk!(
	ssr_reflects_physical_radiance_without_blackout,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::render::{
			Camera, Material, MaterialId, Renderer, RendererConfig, Scene, SceneMaterial, SceneMesh,
			SceneMeshId, SceneNode, SceneNodeId, SurfaceMaterial,
		};

		const WIDTH: usize = 96;
		const HEIGHT: usize = 96;

		let floor = gi_ssr_quad_mesh(
			[
				[-3.0, 0.0, 3.0],
				[3.0, 0.0, 3.0],
				[3.0, 0.0, -3.0],
				[-3.0, 0.0, -3.0],
			],
			[0.0, 1.0, 0.0],
		);
		let wall = gi_ssr_quad_mesh(
			[
				[-1.4, 0.05, -0.75],
				[1.4, 0.05, -0.75],
				[1.4, 1.9, -0.75],
				[-1.4, 1.9, -0.75],
			],
			[0.0, 0.0, 1.0],
		);
		// Physical daylight radiance (~20,000 cd/m² at EV100 = 14) must not be
		// crushed to black by a unit-scale SSR radiance clamp.
		let scene = Scene {
			meshes: vec![
				SceneMesh {
					id: SceneMeshId(1),
					name: "floor".to_owned(),
					data: floor,
				},
				SceneMesh {
					id: SceneMeshId(2),
					name: "wall".to_owned(),
					data: wall,
				},
			],
			materials: vec![
				SceneMaterial {
					id: MaterialId(1),
					name: "glossy_metal".to_owned(),
					data: Material::Surface(SurfaceMaterial {
						base_color: [0.95, 0.95, 0.95],
						metalness: 1.0,
						roughness: 0.08,
						..SurfaceMaterial::default()
					}),
				},
				SceneMaterial {
					id: MaterialId(2),
					name: "physical_red_wall".to_owned(),
					data: Material::Surface(SurfaceMaterial {
						base_color: [0.0, 0.0, 0.0],
						roughness: 0.8,
						emission_color: [1.0, 0.35, 0.06],
						// `surface.frag.slang` scales emission by `1 / exposure` (`2^14 = 16384`),
						// putting ~32,768 cd/m² into the HDR buffer — physical daylight range.
						emission_scale: 2.0,
						..SurfaceMaterial::default()
					}),
				},
			],
			nodes: vec![
				SceneNode {
					id: SceneNodeId(1),
					name: "floor".to_owned(),
					parent: SceneNodeId(0),
					mesh: SceneMeshId(1),
					material: Some(MaterialId(1)),
					local_transform: oa::Transform::new(),
					visible: true,
				},
				SceneNode {
					id: SceneNodeId(2),
					name: "wall".to_owned(),
					parent: SceneNodeId(0),
					mesh: SceneMeshId(2),
					material: Some(MaterialId(2)),
					local_transform: oa::Transform::new(),
					visible: true,
				},
			],
			..Scene::default()
		};
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				max_vertex_count: 32,
				max_index_count: 64,
				max_materials_per_scene: 2,
				ambient: 0.0,
				light_direction: [0.0, -1.0, 0.0],
				clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
			},
		)?;
		let camera = Camera::new_perspective(
			Vec3 {
				x: 0.0,
				y: 1.1,
				z: 2.6,
			},
			Vec3 {
				x: 0.0,
				y: 0.35,
				z: -1.0,
			},
			50.0,
			WIDTH as f32 / HEIGHT as f32,
			0.1,
			30.0,
		);
		let render_floor_row = |ssr: bool| -> Result<Vec<[u8; 4]>> {
			renderer.collect()?;
			renderer.begin_frame_scene_with_post(
				&scene,
				&camera,
				Some(&oa::render::ScenePostConfig {
					enabled: true,
					exposure: 14.0,
					exposure_auto: false,
					tone_mapping: true,
					ssr,
					ssr_strength: 1.0,
					ssr_max_roughness: 0.55,
					..Default::default()
				}),
			)?;
			let pixels = renderer.submit_frame()?.consume_readback()?;
			let row = HEIGHT * 3 / 4;
			Ok(
				(36..60)
					.map(|x| pixels.as_chunks::<4>().0[row * WIDTH + x])
					.collect(),
			)
		};
		let without_ssr = render_floor_row(false)?;
		let with_ssr = render_floor_row(true)?;
		for px in &without_ssr {
			assert!(
				px[0] < 10,
				"expected dark floor without SSR at EV100=14, got {px:?}"
			);
		}
		// Every pixel across the reflection strip must be continuously lit (no dotted gaps).
		for (i, px) in with_ssr.iter().enumerate() {
			assert!(
				px[0] > 140 && px[0] > px[1].saturating_add(40) && px[1] > px[2].saturating_add(20),
				"expected continuous red-orange SSR reflection at strip offset {i} (no dotted gaps): {px:?}"
			);
		}
		renderer.close()
	}
);

#[test]
fn camera_filmback_and_focal_length_round_trip() {
	let mut cam = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 1.0,
			z: 4.0,
		},
		Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		},
		60.0,
		16.0 / 9.0,
		0.1,
		100.0,
	);
	assert!((cam.aim_distance() - 4.0).abs() < 1.0e-5);
	assert_eq!(
		cam.matching_filmback(),
		Some(oa::render::CameraFilmback::FULL_FRAME_35MM)
	);
	cam.set_focal_length_mm(50.0);
	assert!((cam.focal_length_mm() - 50.0).abs() < 1.0e-3);
	let ff_fov = cam.fov_y();
	// Switching to a smaller Super 35mm sensor with the same 50mm lens narrows FOV (crop factor).
	cam.set_filmback(oa::render::CameraFilmback::SUPER_35MM);
	assert!((cam.focal_length_mm() - 50.0).abs() < 1.0e-3);
	assert!(cam.fov_y() < ff_fov);
	// Switching to IMAX 70mm widens FOV.
	cam.set_filmback(oa::render::CameraFilmback::IMAX_70MM);
	assert!((cam.focal_length_mm() - 50.0).abs() < 1.0e-3);
	assert!(cam.fov_y() > ff_fov);
}

test_vk!(
	dof_blurs_out_of_focus_background_and_keeps_focal_plane_sharp,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::render::{
			MeshData, MeshVertex, Scene, SceneMaterial, SceneMesh, SceneNode, SurfaceMaterial,
			compute_bounds,
		};
		use oa::vlm::{Vec2, Vec4};
		const WIDTH: usize = 320;
		const HEIGHT: usize = 240;
		let quad = |x0: f32, x1: f32, y0: f32, y1: f32, z: f32| {
			let normal = Vec3 {
				x: 0.0,
				y: 0.0,
				z: 1.0,
			};
			let color = Vec4 {
				x: 1.0,
				y: 1.0,
				z: 1.0,
				w: 1.0,
			};
			let mut mesh = MeshData {
				vertices: vec![
					MeshVertex {
						position: Vec3 { x: x0, y: y0, z },
						normal,
						uv: Vec2 { x: 0.0, y: 0.0 },
						color,
					},
					MeshVertex {
						position: Vec3 { x: x1, y: y0, z },
						normal,
						uv: Vec2 { x: 1.0, y: 0.0 },
						color,
					},
					MeshVertex {
						position: Vec3 { x: x1, y: y1, z },
						normal,
						uv: Vec2 { x: 1.0, y: 1.0 },
						color,
					},
					MeshVertex {
						position: Vec3 { x: x0, y: y1, z },
						normal,
						uv: Vec2 { x: 0.0, y: 1.0 },
						color,
					},
				],
				indices: vec![0, 1, 2, 0, 2, 3],
				..MeshData::default()
			};
			compute_bounds(&mut mesh);
			mesh
		};
		// Green strip sits right on the focal plane (z = 0, distance 4m).
		// Red strip sits far behind the focal plane (z = -12, distance 16m).
		let scene = Scene {
			stage_root: None,
			texture_paths: Vec::new(),
			default_camera: None,
			meshes: vec![
				SceneMesh {
					id: SceneMeshId(1),
					name: "focal_green".into(),
					data: quad(-0.55, -0.25, -0.5, 0.5, 0.0),
				},
				SceneMesh {
					id: SceneMeshId(2),
					name: "far_red".into(),
					data: quad(1.0, 2.2, -2.0, 2.0, -12.0),
				},
			],
			materials: vec![
				SceneMaterial {
					id: MaterialId(1),
					name: "green".into(),
					data: Material::Surface(SurfaceMaterial {
						base_color: [0.0, 0.0, 0.0],
						emission_color: [0.0, 1.0, 0.0],
						emission_scale: 1.0,
						..Default::default()
					}),
				},
				SceneMaterial {
					id: MaterialId(2),
					name: "red".into(),
					data: Material::Surface(SurfaceMaterial {
						base_color: [0.0, 0.0, 0.0],
						emission_color: [1.0, 0.0, 0.0],
						emission_scale: 1.5,
						..Default::default()
					}),
				},
			],
			nodes: vec![
				SceneNode {
					id: SceneNodeId(1),
					name: "focal_green".into(),
					parent: SceneNodeId(0),
					mesh: SceneMeshId(1),
					material: Some(MaterialId(1)),
					local_transform: oa::Transform::new(),
					visible: true,
				},
				SceneNode {
					id: SceneNodeId(2),
					name: "far_red".into(),
					parent: SceneNodeId(0),
					mesh: SceneMeshId(2),
					material: Some(MaterialId(2)),
					local_transform: oa::Transform::new(),
					visible: true,
				},
			],
			cameras: Vec::new(),
			lights: Vec::new(),
		};
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				ambient: 0.0,
				clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		let mut camera = Camera::new_perspective(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 4.0,
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 0.0,
			},
			35.0,
			WIDTH as f32 / HEIGHT as f32,
			0.1,
			50.0,
		);
		camera.set_focal_length_mm(85.0);
		let render = |dof: bool| -> Result<Vec<[u8; 4]>> {
			renderer.collect()?;
			renderer.begin_frame_scene_with_post(
				&scene,
				&camera,
				Some(&oa::render::ScenePostConfig {
					enabled: false,
					depth_of_field: dof,
					dof_focus_mode: oa::render::DepthOfFieldFocusMode::Aim,
					dof_f_stop: 1.4,
					dof_max_blur_px: 16.0,
					dof_aperture_blades: 6,
					..Default::default()
				}),
			)?;
			let bytes = renderer.submit_frame()?.consume_readback()?;
			Ok(bytes.as_chunks::<4>().0.to_vec())
		};
		let sharp = render(false)?;
		let bokeh = render(true)?;
		let row = HEIGHT / 2;
		// Find the sharp right edge of the far red strip and sharp left edge of the focal green strip.
		let red_right = (0..WIDTH)
			.rfind(|&x| sharp[row * WIDTH + x][0] > 100)
			.expect("far red strip visible");
		let green_left = (0..WIDTH)
			.find(|&x| sharp[row * WIDTH + x][1] > 100)
			.expect("focal green strip visible");
		let outside_red_sharp = sharp[row * WIDTH + (red_right + 3).min(WIDTH - 1)];
		let outside_red_bokeh = bokeh[row * WIDTH + (red_right + 3).min(WIDTH - 1)];
		let outside_green_bokeh = bokeh[row * WIDTH + green_left.saturating_sub(3)];
		assert!(
			outside_red_sharp[0] < 5,
			"expected black outside sharp red strip, got {outside_red_sharp:?}"
		);
		assert!(
			outside_red_bokeh[0] > 35,
			"expected out-of-focus far red strip to bokeh-blur outside its edge, got {outside_red_bokeh:?}"
		);
		assert!(
			outside_green_bokeh[1] < 5,
			"expected focal-plane green strip to stay sharp outside its edge, got {outside_green_bokeh:?}"
		);
		// Verify lateral chromatic aberration still applies (blurred) on out-of-focus edges.
		let render_with_chroma = |chroma: f32| -> Result<Vec<[u8; 4]>> {
			renderer.collect()?;
			renderer.begin_frame_scene_with_post(
				&scene,
				&camera,
				Some(&oa::render::ScenePostConfig {
					enabled: true,
					tone_mapping: false,
					vignette: 0.0,
					chromatic_aberration: chroma,
					depth_of_field: true,
					dof_focus_mode: oa::render::DepthOfFieldFocusMode::Aim,
					dof_f_stop: 1.4,
					dof_max_blur_px: 16.0,
					dof_aperture_blades: 6,
					..Default::default()
				}),
			)?;
			let bytes = renderer.submit_frame()?.consume_readback()?;
			Ok(bytes.as_chunks::<4>().0.to_vec())
		};
		let bokeh_no_ca = render_with_chroma(0.0)?;
		let bokeh_with_ca = render_with_chroma(0.04)?;
		let ca_probe = row * WIDTH + red_right;
		assert_ne!(
			bokeh_no_ca[ca_probe][0], bokeh_with_ca[ca_probe][0],
			"expected chromatic aberration to shift blurred DoF channel near frame edge"
		);
		renderer.close()
	}
);

test_vk!(
	dof_keeps_focal_plane_translucent_surface_sharp_like_solid_geometry,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::render::{
			MeshData, MeshVertex, Scene, SceneMaterial, SceneMesh, SceneNode, SurfaceMaterial,
			compute_bounds,
		};
		use oa::vlm::{Vec2, Vec4};
		const WIDTH: usize = 320;
		const HEIGHT: usize = 240;
		let quad = |x0: f32, x1: f32, y0: f32, y1: f32, z: f32| {
			let normal = Vec3 {
				x: 0.0,
				y: 0.0,
				z: 1.0,
			};
			let color = Vec4 {
				x: 1.0,
				y: 1.0,
				z: 1.0,
				w: 1.0,
			};
			let mut mesh = MeshData {
				vertices: vec![
					MeshVertex {
						position: Vec3 { x: x0, y: y0, z },
						normal,
						uv: Vec2 { x: 0.0, y: 0.0 },
						color,
					},
					MeshVertex {
						position: Vec3 { x: x1, y: y0, z },
						normal,
						uv: Vec2 { x: 1.0, y: 0.0 },
						color,
					},
					MeshVertex {
						position: Vec3 { x: x1, y: y1, z },
						normal,
						uv: Vec2 { x: 1.0, y: 1.0 },
						color,
					},
					MeshVertex {
						position: Vec3 { x: x0, y: y1, z },
						normal,
						uv: Vec2 { x: 0.0, y: 1.0 },
						color,
					},
				],
				indices: vec![0, 1, 2, 0, 2, 3],
				..MeshData::default()
			};
			compute_bounds(&mut mesh);
			mesh
		};
		// Translucent focal-plane strip sits against empty background (z = 0, distance 4m).
		// Without translucent DoF depth, its pixels would inherit background depth = 1.0
		// and smear heavily under shallow depth of field.
		let scene = Scene {
			stage_root: None,
			texture_paths: Vec::new(),
			default_camera: None,
			meshes: vec![
				SceneMesh {
					id: SceneMeshId(1),
					name: "focal_translucent".into(),
					data: quad(-0.55, -0.20, -0.5, 0.5, 0.0),
				},
				SceneMesh {
					id: SceneMeshId(2),
					name: "far_red".into(),
					data: quad(1.0, 2.2, -2.0, 2.0, -12.0),
				},
			],
			materials: vec![
				SceneMaterial {
					id: MaterialId(1),
					name: "translucent_plastic".into(),
					data: Material::Surface(SurfaceMaterial {
						base_color: [0.0, 0.0, 0.0],
						emission_color: [0.0, 0.4, 1.0],
						emission_scale: 1.0,
						alpha_mode: oa::render::AlphaMode::Blend,
						opacity: 0.65,
						..Default::default()
					}),
				},
				SceneMaterial {
					id: MaterialId(2),
					name: "far_red".into(),
					data: Material::Surface(SurfaceMaterial {
						base_color: [0.0, 0.0, 0.0],
						emission_color: [1.0, 0.0, 0.0],
						emission_scale: 1.5,
						..Default::default()
					}),
				},
			],
			nodes: vec![
				SceneNode {
					id: SceneNodeId(1),
					name: "focal_translucent".into(),
					parent: SceneNodeId(0),
					mesh: SceneMeshId(1),
					material: Some(MaterialId(1)),
					local_transform: oa::Transform::new(),
					visible: true,
				},
				SceneNode {
					id: SceneNodeId(2),
					name: "far_red".into(),
					parent: SceneNodeId(0),
					mesh: SceneMeshId(2),
					material: Some(MaterialId(2)),
					local_transform: oa::Transform::new(),
					visible: true,
				},
			],
			cameras: Vec::new(),
			lights: Vec::new(),
		};
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				ambient: 0.0,
				clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		let mut camera = Camera::new_perspective(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 4.0,
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 0.0,
			},
			35.0,
			WIDTH as f32 / HEIGHT as f32,
			0.1,
			50.0,
		);
		camera.set_focal_length_mm(85.0);
		let render = |dof: bool| -> Result<Vec<[u8; 4]>> {
			renderer.collect()?;
			renderer.begin_frame_scene_with_post(
				&scene,
				&camera,
				Some(&oa::render::ScenePostConfig {
					enabled: false,
					depth_of_field: dof,
					dof_focus_mode: oa::render::DepthOfFieldFocusMode::Aim,
					dof_f_stop: 1.4,
					dof_max_blur_px: 16.0,
					dof_aperture_blades: 6,
					..Default::default()
				}),
			)?;
			let bytes = renderer.submit_frame()?.consume_readback()?;
			Ok(bytes.as_chunks::<4>().0.to_vec())
		};
		let sharp = render(false)?;
		let bokeh = render(true)?;
		let row = HEIGHT / 2;
		let blue_left = (0..WIDTH)
			.find(|&x| sharp[row * WIDTH + x][2] > 100)
			.expect("focal translucent strip visible");
		let blue_right = (0..WIDTH)
			.rfind(|&x| sharp[row * WIDTH + x][2] > 100)
			.expect("focal translucent strip right edge");
		let blue_mid = (blue_left + blue_right) / 2;
		let outside_blue_bokeh = bokeh[row * WIDTH + blue_left.saturating_sub(3)];
		assert!(
			outside_blue_bokeh[2] < 5,
			"expected focal-plane translucent strip to stay sharp outside its edge, got {outside_blue_bokeh:?}"
		);
		assert!(
			(bokeh[row * WIDTH + blue_mid][2] as i32 - sharp[row * WIDTH + blue_mid][2] as i32).abs()
				<= 4,
			"expected focal-plane translucent interior to stay crisp: sharp={:?} bokeh={:?}",
			sharp[row * WIDTH + blue_mid],
			bokeh[row * WIDTH + blue_mid]
		);
		let red_right = (0..WIDTH)
			.rfind(|&x| sharp[row * WIDTH + x][0] > 100)
			.expect("far red strip visible");
		let outside_red_bokeh = bokeh[row * WIDTH + (red_right + 3).min(WIDTH - 1)];
		assert!(
			outside_red_bokeh[0] > 35,
			"expected out-of-focus far red strip to still bokeh-blur, got {outside_red_bokeh:?}"
		);
		renderer.close()
	}
);

fn skinned_glb_bytes() -> Vec<u8> {
	let mut bin = Vec::<u8>::new();
	let push_bytes = |bin: &mut Vec<u8>, bytes: &[u8]| -> (usize, usize) {
		while !bin.len().is_multiple_of(4) {
			bin.push(0);
		}
		let off = bin.len();
		bin.extend_from_slice(bytes);
		(off, bytes.len())
	};
	let push_f32s = |bin: &mut Vec<u8>, vals: &[f32]| -> (usize, usize) {
		let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
		push_bytes(bin, &bytes)
	};
	let push_u16s = |bin: &mut Vec<u8>, vals: &[u16]| -> (usize, usize) {
		let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
		push_bytes(bin, &bytes)
	};

	// Mesh vertices: triangle (0,0,0), (1,0,0), (0,1,0)
	let (pos_off, pos_len) = push_f32s(&mut bin, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
	let (nrm_off, nrm_len) = push_f32s(&mut bin, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
	// JOINTS_0 (VEC4 u16): verts 0,1 -> joint 0; vert 2 -> joint 1
	let (jnt_off, jnt_len) = push_u16s(&mut bin, &[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
	// WEIGHTS_0 (VEC4 f32)
	let (wgt_off, wgt_len) = push_f32s(
		&mut bin,
		&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
	);
	let (idx_off, idx_len) = push_u16s(&mut bin, &[0, 1, 2]);
	// inverseBindMatrices (2x MAT4 column-major in glTF):
	// Joint 0 at (0,0,0) -> inv = I
	// Joint 1 at (0,1,0) -> inv = translation(0, -1, 0) in column-major (col 3 = [0, -1, 0, 1])
	let (ibm_off, ibm_len) = push_f32s(
		&mut bin,
		&[
			1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0,
			0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0,
		],
	);
	// Animation times: [0.0, 1.0]
	let (time_off, time_len) = push_f32s(&mut bin, &[0.0, 1.0]);
	// Animation translation for joint 1 (node 2): (0, 1, 0) -> (0, 3, 0)
	let (trn_off, trn_len) = push_f32s(&mut bin, &[0.0, 1.0, 0.0, 0.0, 3.0, 0.0]);

	let doc = json!({
		"asset": { "version": "2.0" },
		"scene": 0,
		"scenes": [{ "nodes": [0, 1] }],
		"nodes": [
			{ "name": "SkinnedMesh", "mesh": 0, "skin": 0 },
			{ "name": "RootJoint", "children": [2] },
			{ "name": "TipJoint", "translation": [0.0, 1.0, 0.0] }
		],
		"skins": [
			{ "name": "Rig", "joints": [1, 2], "inverseBindMatrices": 5 }
		],
		"meshes": [{
			"name": "Tri",
			"primitives": [{
				"attributes": {
					"POSITION": 0,
					"NORMAL": 1,
					"JOINTS_0": 2,
					"WEIGHTS_0": 3
				},
				"indices": 4
			}]
		}],
		"animations": [{
			"name": "Stretch",
			"samplers": [{ "input": 6, "output": 7, "interpolation": "LINEAR" }],
			"channels": [{ "sampler": 0, "target": { "node": 2, "path": "translation" } }]
		}],
		"buffers": [{ "byteLength": bin.len() }],
		"bufferViews": [
			{ "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
			{ "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len },
			{ "buffer": 0, "byteOffset": jnt_off, "byteLength": jnt_len },
			{ "buffer": 0, "byteOffset": wgt_off, "byteLength": wgt_len },
			{ "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len },
			{ "buffer": 0, "byteOffset": ibm_off, "byteLength": ibm_len },
			{ "buffer": 0, "byteOffset": time_off, "byteLength": time_len },
			{ "buffer": 0, "byteOffset": trn_off, "byteLength": trn_len }
		],
		"accessors": [
			{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] },
			{ "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
			{ "bufferView": 2, "componentType": 5123, "count": 3, "type": "VEC4" },
			{ "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4" },
			{ "bufferView": 4, "componentType": 5123, "count": 3, "type": "SCALAR" },
			{ "bufferView": 5, "componentType": 5126, "count": 2, "type": "MAT4" },
			{ "bufferView": 6, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0], "max": [1] },
			{ "bufferView": 7, "componentType": 5126, "count": 2, "type": "VEC3" }
		]
	});

	make_glb(&doc, bin)
}

#[test]
fn glb_decodes_skin_and_animation_and_deforms_skinned_vertices() -> Result<()> {
	let bytes = skinned_glb_bytes();
	let mut asset = decode_glb(&bytes)?;
	let anim = asset.animation();
	assert_eq!(anim.skeletons.len(), 1);
	assert_eq!(anim.skeletons[0].skeleton.joint_count(), 2);
	assert_eq!(anim.clips.len(), 1);
	assert_eq!(anim.clips[0].name, "Stretch");
	assert_eq!(anim.skins.len(), 1);

	// At t = 0.5s, TipJoint moves to (0, 2, 0), so vertex 2 moves from (0, 1, 0) -> (0, 2, 0).
	let changed = asset.evaluate_animation(0, 0.5, oa::core::AnimWrapMode::Clamp);
	assert!(changed);
	let verts = &asset.scene().meshes[0].data.vertices;
	assert!((verts[0].position.y - 0.0).abs() < 1e-4);
	assert!(
		(verts[2].position.y - 2.0).abs() < 1e-4,
		"expected skinned tip vertex y=2.0, got {:?}",
		verts[2].position
	);

	// Resetting to rest pose returns vertex 2 to y=1.0.
	asset.reset_to_rest_pose();
	assert!((asset.scene().meshes[0].data.vertices[2].position.y - 1.0).abs() < 1e-4);
	Ok(())
}

test_vk!(
	glb_headless_gpu_skinning_deforms_without_cpu_vertex_updates,
	runtime,
	"requires a hardware Vulkan graphics device",
	{
		let width = 64u32;
		let height = 64u32;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width,
				height,
				target_slot_count: 2,
				max_vertex_count: 32,
				max_index_count: 32,
				max_materials_per_scene: 2,
				clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		let mut asset = decode_glb(&skinned_glb_bytes())?.upload(&runtime)?;
		let mut camera = Camera::new_orthographic(4.0, 4.0, 0.1, 10.0);
		camera.set_position(Vec3 {
			x: 0.5,
			y: 1.0,
			z: 4.0,
		});
		camera.look_at(Vec3 {
			x: 0.5,
			y: 1.0,
			z: 0.0,
		});

		// Probe point (0.15, 1.5, 0) lies ABOVE the rest triangle (tip y=1.0),
		// and INSIDE the t=0.5s GPU-skinned triangle (tip y=2.0).
		let probe_x = ((0.15 - (0.5 - 2.0)) / 4.0 * width as f32).round() as usize;
		let probe_y = ((1.0 - (1.5 - (1.0 - 2.0)) / 4.0) * height as f32).round() as usize;
		let pixel_at = |rgba: &[u8]| -> [u8; 4] {
			let idx = (probe_y * width as usize + probe_x) * 4;
			[rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
		};

		// 1. Rest pose: probe pixel must be black background.
		renderer.begin_frame_glb(&asset, &camera, None)?;
		let rest_rgba = renderer.submit_frame()?.consume_readback()?;
		let rest_px = pixel_at(&rest_rgba);
		assert!(
			rest_px[0] < 10 && rest_px[1] < 10 && rest_px[2] < 10,
			"expected background at probe ({probe_x}, {probe_y}) in rest pose, got {rest_px:?}"
		);

		// 2. Live scene playback: updates GPU bone palette ONLY (CPU vertex 2 stays at y=1.0).
		assert!(asset.evaluate_scene_animation(0, 0.5, oa::core::AnimWrapMode::Clamp));
		assert!(
			(asset.scene().meshes[0].data.vertices[2].position.y - 1.0).abs() < 1e-4,
			"live scene playback must leave CPU vertices untouched in bind pose"
		);

		// 3. GPU skinning must stretch the triangle over the probe pixel.
		renderer.begin_frame_glb(&asset, &camera, None)?;
		let posed_rgba = renderer.submit_frame()?.consume_readback()?;
		let posed_px = pixel_at(&posed_rgba);
		assert!(
			posed_px[0] > 20 || posed_px[1] > 20 || posed_px[2] > 20,
			"expected GPU-skinned geometry at probe ({probe_x}, {probe_y}), got {posed_px:?}"
		);

		// 4. Subsequent frame with identical pose reuses cached GPU-skinned buffer identically.
		renderer.begin_frame_glb(&asset, &camera, None)?;
		let cached_rgba = renderer.submit_frame()?.consume_readback()?;
		assert_eq!(posed_rgba, cached_rgba);

		renderer.close()?;
		Ok(())
	}
);

#[test]
fn glb_asset_import_appends_models_under_namespaces() -> Result<()> {
	let mut asset = decode_glb(FIXTURE)?;
	let (nodes, meshes, materials) = (
		asset.scene().nodes.len(),
		asset.scene().meshes.len(),
		asset.scene().materials.len(),
	);
	let (skels, clips) = (
		asset.animation().skeletons.len(),
		asset.animation().clips.len(),
	);

	let base_max_id = asset
		.scene()
		.nodes
		.iter()
		.map(|n| n.id.0)
		.max()
		.unwrap_or(0);
	// A second copy of the same file lands under its own namespace.
	asset.import(decode_glb(FIXTURE)?, "two")?;
	// A skinned, animated model remaps its skeleton, skin, and clip references.
	asset.import(decode_glb(&skinned_glb_bytes())?, "rig")?;

	let scene = asset.scene();
	validate_scene(scene)?;
	let rig_nodes = scene.nodes.len() - nodes * 2;
	assert!(
		rig_nodes >= 3,
		"the skinned model contributes its nodes: {rig_nodes}"
	);
	assert_eq!(scene.meshes.len(), meshes * 2 + 1);
	assert_eq!(scene.materials.len(), materials * 2);

	// Imported identities are fresh and unique (ids are not positional).
	let mut ids = std::collections::HashSet::new();
	for node in &scene.nodes {
		assert!(node.id.0 != 0 && ids.insert(node.id.0));
	}
	for (i, node) in scene.nodes[nodes..].iter().enumerate() {
		assert!(node.id.0 > base_max_id, "imported node {i} id collides");
	}
	for node in &scene.nodes[nodes..] {
		assert!(node.parent.0 == 0 || ids.contains(&node.parent.0));
	}
	let mut mesh_ids = std::collections::HashSet::new();
	for mesh in &scene.meshes {
		assert!(mesh.id.0 != 0 && mesh_ids.insert(mesh.id.0));
	}
	for node in &scene.nodes[nodes..nodes * 2] {
		assert!(node.name.starts_with("two:"), "{}", node.name);
	}
	for node in &scene.nodes[nodes * 2..] {
		assert!(node.name.starts_with("rig:"), "{}", node.name);
	}

	let anim = asset.animation();
	assert_eq!(anim.skeletons.len(), skels + 1);
	assert_eq!(anim.skins.len(), 1);
	let skel = &anim.skeletons[skels];
	if let Some(root) = skel.root_node {
		assert!(root >= nodes * 2, "{root}");
	}
	for joint in &skel.joint_nodes {
		assert!(joint.is_some_and(|j| j >= nodes * 2), "{joint:?}");
	}
	let skin = &anim.skins[0];
	assert_eq!(skin.mesh_index, meshes * 2);
	assert!(skin.node_index >= nodes * 2, "{}", skin.node_index);
	assert_eq!(skin.binding.skeleton_index, skels);
	assert_eq!(anim.clips.len(), clips + 1);
	for clip in &anim.clips[clips..] {
		match &clip.data {
			oa::core::AnimationClipData::DenseSkeletal(d) => {
				assert_eq!(d.skeleton_index, skels)
			}
			oa::core::AnimationClipData::NodeTracks(tracks) => {
				for track in tracks {
					assert!(track.target_index >= nodes * 2, "{}", track.target_index);
				}
			}
		}
	}
	if let Some(clip) = skel.active_clip {
		assert!(clip >= clips, "{clip}");
	}
	assert!(
		anim.joint_node_map.values().any(|(s, _)| *s == skels),
		"imported joints are not in the joint map"
	);
	assert_eq!(anim.rest_node_transforms.len(), scene.nodes.len());
	Ok(())
}

test_vk!(
	glb_scene_copy_paste_duplicates_subtrees_with_fresh_ids,
	runtime,
	"requires a hardware Vulkan graphics device",
	{
		let mut scene = decode_glb(FIXTURE)?.upload(&runtime)?;
		let nodes = scene.scene().nodes.clone();
		let index_of = |id: u64| nodes.iter().position(|n| n.id.0 == id).unwrap();
		// The fixture hierarchy: id 3 is the root with children 1 and 2;
		// 1 owns 5 and 6; 2 owns 7 and 8.
		let id1 = index_of(1);
		let id5 = index_of(5);

		// Selecting a node together with its ancestor copies the subtree once.
		let forest = scene.copy_nodes(&[id1, id5]);
		assert_eq!(forest.len(), 3, "subtree of id 1: nodes 1, 5, 6");
		assert_eq!(
			forest[0].id.0, 1,
			"the top-level selection leads the forest"
		);

		let base_max = nodes.iter().map(|n| n.id.0).max().unwrap();
		let base_names: std::collections::HashSet<String> =
			nodes.iter().map(|n| n.name.clone()).collect();
		let roots = scene.paste_nodes(&forest);
		assert_eq!(roots.len(), 1);
		let merged = &scene.scene().nodes;
		assert_eq!(merged.len(), nodes.len() + 3);
		let copy = &merged[roots[0]];
		let (copy_id, copy_name) = (copy.id.0, copy.name.clone());
		assert!(copy_id > base_max);
		assert_eq!(
			copy.parent.0, 3,
			"the copy re-attaches under the original parent"
		);
		assert!(
			!base_names.contains(&copy_name),
			"copy got a fresh trailing-number name: {}",
			copy_name
		);
		// The subtree's intra-forest links rebind to fresh ids; meshes stay shared.
		let child_ids: std::collections::HashSet<u64> = merged
			.iter()
			.filter(|n| n.parent.0 == copy_id)
			.map(|n| n.id.0)
			.collect();
		assert_eq!(child_ids.len(), 2);
		let copy_meshes: std::collections::HashSet<u64> =
			merged[nodes.len()..].iter().map(|n| n.mesh.0).collect();
		let src_meshes: std::collections::HashSet<u64> = forest.iter().map(|n| n.mesh.0).collect();
		assert_eq!(
			copy_meshes, src_meshes,
			"duplicates instance the same meshes"
		);
		validate_scene(scene.scene())?;

		// A second paste still produces fresh ids and names.
		let roots2 = scene.paste_nodes(&forest);
		assert_eq!(roots2.len(), 1);
		assert!(
			scene.scene().nodes[roots2[0]].id.0 > copy_id,
			"second paste continues past the first copy"
		);
		assert_ne!(
			scene.scene().nodes[roots2[0]].name,
			copy_name,
			"second paste gets the next free name"
		);
		validate_scene(scene.scene())?;

		// Pasting after the recorded parent is gone falls back to scene roots.
		let orphan_forest = {
			let mut f = forest.clone();
			for node in &mut f {
				if node.parent.0 == 3 {
					node.parent = SceneNodeId(999);
				}
			}
			f
		};
		let roots3 = scene.paste_nodes(&orphan_forest);
		assert_eq!(scene.scene().nodes[roots3[0]].parent.0, 0);
		Ok(())
	}
);

/// Saving a scene to USDA and decoding it back must restore the hierarchy:
/// node names (including `ns:` namespaces via `oa:nodeName`), parent links,
/// world placement, and mesh/material/rig structure survive a save → open.
#[test]
fn usda_export_reimport_round_trips_scene_hierarchy_and_rig() -> Result<()> {
	use oa::render::{decode_usda, export_usda_string};

	let asset = decode_glb(FIXTURE)?;
	let usda = export_usda_string(asset.scene(), asset.animation(), None)?;
	let back = decode_usda(usda.as_bytes())?;
	let (a, b) = (asset.scene(), back.scene());
	assert_eq!(b.nodes.len(), a.nodes.len(), "node count survives the save");
	assert_eq!(
		b.meshes.len(),
		a.meshes.len(),
		"mesh count survives the save"
	);
	assert!(
		b.materials.len() <= a.materials.len() && !b.materials.is_empty(),
		"materials survive the save"
	);

	// Node ids are reassigned on import, so match by name and compare
	// parent-by-name plus world-space translation.
	fn world_of(scene: &oa::render::Scene, node: &oa::render::SceneNode) -> oa::vlm::Mat4 {
		let mut world = node.local_transform.get_matrix();
		let mut parent = node.parent.0;
		while parent != 0 {
			let p = scene
				.nodes
				.iter()
				.find(|n| n.id.0 == parent)
				.expect("parent");
			world = p.local_transform.get_matrix() * world;
			parent = p.parent.0;
		}
		world
	}
	fn parent_name(scene: &oa::render::Scene, node: &oa::render::SceneNode) -> String {
		if node.parent.0 == 0 {
			String::new()
		} else {
			scene
				.nodes
				.iter()
				.find(|n| n.id == node.parent)
				.map(|p| p.name.clone())
				.unwrap_or_default()
		}
	}
	// Pair positionally: export walks nodes in scene order and import reads
	// prims in file order, so the DFS sequence should be identical.
	for (i, node) in a.nodes.iter().enumerate() {
		let twin = &b.nodes[i];
		assert_eq!(twin.name, node.name, "node #{i} renamed on reimport");
		assert_eq!(
			parent_name(b, twin),
			parent_name(a, node),
			"parent of '{}' changed on reimport",
			node.name
		);
		for probe in [
			Vec3::default(),
			Vec3 {
				x: 1.0,
				y: 2.0,
				z: 3.0,
			},
		] {
			let (wa, wb) = (
				world_of(a, node).transform_point(probe),
				world_of(b, twin).transform_point(probe),
			);
			assert!(
				(wa.x - wb.x).abs() < 1e-4 && (wa.y - wb.y).abs() < 1e-4 && (wa.z - wb.z).abs() < 1e-4,
				"world transform of '{}' drifted: {wa:?} vs {wb:?}",
				node.name
			);
		}
	}

	// A rigged asset keeps its skeleton, skin binding, and animation clip.
	// (USD authors joints inside a Skeleton prim, so reimport gains a
	// container node — compare rig structure, not raw node count.)
	let rig = decode_glb(&skinned_glb_bytes())?;
	let usda = export_usda_string(rig.scene(), rig.animation(), None)?;
	let back = decode_usda(usda.as_bytes())?;
	let (sa, sb) = (
		&rig.animation().skeletons[0],
		&back.animation().skeletons[0],
	);
	assert_eq!(back.animation().skeletons.len(), 1);
	assert_eq!(back.animation().skins.len(), 1);
	assert_eq!(
		sb.skeleton.joint_count(),
		sa.skeleton.joint_count(),
		"joint count survives the save"
	);
	assert_eq!(
		back.animation().clips.len(),
		rig.animation().clips.len(),
		"clip count survives the save"
	);
	Ok(())
}

/// glTF `cameras` and `KHR_lights_punctual` populate the same authored
/// `Scene::cameras`/`Scene::lights` surface the USD evaluator feeds.
#[test]
fn gltf_cameras_and_punctual_lights_populate_scene_records() -> Result<()> {
	let (mut document, bin) = fixture_document();
	document["cameras"] = json!([
		{
			"type": "perspective",
			"name": "ShotCam",
			"perspective": {
				"yfov": 0.8,
				"aspectRatio": 1.7778,
				"znear": 0.5,
				"zfar": 200.0
			}
		},
		{
			"type": "orthographic",
			"name": "TopCam",
			"orthographic": { "xmag": 2.0, "ymag": 1.5, "znear": 0.1, "zfar": 50.0 }
		}
	]);
	document["extensions"] = json!({
		"KHR_lights_punctual": {
			"lights": [
				{ "type": "directional", "name": "KeyLight", "color": [1.0, 0.9, 0.8], "intensity": 2800.0 },
				{ "type": "point", "name": "Bulb", "intensity": 500.0, "range": 8.0 },
				{ "type": "spot", "name": "Spot", "intensity": 900.0, "spot": { "innerConeAngle": 0.2, "outerConeAngle": 0.6 } }
			]
		}
	});
	document["nodes"][0]["camera"] = json!(0);
	document["nodes"][0]["extensions"] = json!({ "KHR_lights_punctual": { "light": 0 } });
	document["nodes"][1]["camera"] = json!(1);
	document["nodes"][1]["extensions"] = json!({ "KHR_lights_punctual": { "light": 1 } });
	document["nodes"][2]["extensions"] = json!({ "KHR_lights_punctual": { "light": 2 } });
	let asset = decode_glb(&make_glb(&document, bin))?;
	let scene = asset.scene();

	assert_eq!(scene.cameras.len(), 2);
	let cam = &scene.cameras[0];
	assert_eq!(cam.name, "ShotCam");
	assert_eq!(cam.projection, oa::render::SceneProjection::Perspective);
	// yfov 0.8 rad → focal = 24 / (2·tan(0.4)) ≈ 28.38 mm on a 24 mm gate.
	assert!((cam.focal_length_mm - 28.3816).abs() < 0.01);
	assert!((cam.sensor_width_mm - 42.667).abs() < 0.01);
	assert_eq!(cam.sensor_height_mm, 24.0);
	assert_eq!(cam.clip_near, 0.5);
	assert_eq!(cam.clip_far, 200.0);
	let ortho = &scene.cameras[1];
	assert_eq!(ortho.projection, oa::render::SceneProjection::Orthographic);
	assert_eq!(ortho.sensor_width_mm, 4.0);
	assert_eq!(ortho.sensor_height_mm, 3.0);
	assert_eq!(ortho.clip_far, 50.0);

	assert_eq!(scene.lights.len(), 3);
	match &scene.lights[0] {
		oa::render::SceneLight::Distant {
			name,
			color,
			intensity,
			node,
		} => {
			assert_eq!(name, "KeyLight");
			assert_eq!(color, &[1.0, 0.9, 0.8]);
			// glTF intensity is absolute lux — the record carries it raw.
			assert_eq!(intensity, &2800.0);
			assert!(scene.nodes.iter().any(|n| n.id == *node));
		}
		other => panic!("expected Distant, got {other:?}"),
	}
	match &scene.lights[1] {
		oa::render::SceneLight::Point {
			name,
			intensity,
			radius,
			..
		} => {
			assert_eq!(name, "Bulb");
			// glTF punctual intensity is candela — passed through raw.
			assert_eq!(intensity, &500.0);
			// glTF `range` is the influence falloff window.
			assert_eq!(radius, &8.0);
		}
		other => panic!("expected Point, got {other:?}"),
	}
	match &scene.lights[2] {
		oa::render::SceneLight::Spot {
			name,
			intensity,
			cone_inner_rad,
			cone_outer_rad,
			..
		} => {
			assert_eq!(name, "Spot");
			assert_eq!(intensity, &900.0);
			assert_eq!(cone_inner_rad, &0.2);
			assert_eq!(cone_outer_rad, &0.6);
		}
		other => panic!("expected Spot, got {other:?}"),
	}
	Ok(())
}

/// A camera/light-only glTF scene (no geometry) loads — same gate as USD.
#[test]
fn gltf_camera_only_scene_loads_without_geometry() -> Result<()> {
	let document = json!({
		"asset": { "version": "2.0" },
		"scenes": [{ "nodes": [0] }],
		"nodes": [{ "name": "Cam", "camera": 0 }],
		"cameras": [{
			"type": "perspective",
			"perspective": { "yfov": 1.0, "znear": 0.1 }
		}],
		"meshes": [],
		"materials": [],
		"buffers": [],
		"bufferViews": [],
		"accessors": [],
		"images": [],
		"textures": [],
		"samplers": [],
		"skins": [],
		"animations": []
	});
	let asset = decode_gltf(&serde_json::to_vec(&document).unwrap())?;
	assert_eq!(asset.scene().cameras.len(), 1);
	assert!(asset.scene().meshes.is_empty());
	Ok(())
}

test_vk!(
	gpu_pick_buffer_identifies_nodes_at_pixel_and_rect,
	runtime,
	"requires a Vulkan raster device",
	{
		let (document, bin) = fixture_document();
		let asset = decode_glb(&make_glb(&document, bin))?.upload(&runtime)?;
		let (mesh, _) = compile_scene_packets(asset.scene())?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: WIDTH as u32,
				height: HEIGHT as u32,
				target_slot_count: 1,
				max_vertex_count: mesh.vertices.len() as u32,
				max_index_count: mesh.indices.len() as u32,
				max_materials_per_scene: 4,
				clear_color: Color::new(0.0, 0.0, 0.0, 0.0),
				..Default::default()
			},
		)?;
		renderer.set_pick_buffer_enabled(true);
		let camera = Camera::new_orthographic(6.0, 4.0, 0.1, 10.0);
		renderer.begin_frame_glb(&asset, &camera, None)?;
		let frame = renderer.submit_frame()?;

		// Fixture places node 0 on the left half and node 1 on the right half.
		let left = frame.pick_node_at(0.25, 0.5)?;
		let right = frame.pick_node_at(0.75, 0.5)?;
		let corner = frame.pick_node_at(0.02, 0.02)?;
		assert!(left.is_some(), "expected left quad node hit");
		assert!(right.is_some(), "expected right quad node hit");
		assert_ne!(
			left, right,
			"left and right quads must carry distinct node IDs"
		);
		assert_eq!(corner, None, "background corner must read 0 -> None");

		let boxed = frame.pick_nodes_in_rect(0.1, 0.2, 0.9, 0.8)?;
		assert!(
			boxed.contains(&left.unwrap()) && boxed.contains(&right.unwrap()),
			"full-viewport marquee must collect both visible nodes, got {boxed:?}"
		);
		let _ = frame.consume_readback()?;
		renderer.close()?;
		Ok(())
	}
);

fn build_test_ktx2(width: u32, height: u32, vk_format_raw: u32, mips: &[&[u8]]) -> Vec<u8> {
	let mut out = Vec::new();
	out.extend_from_slice(&oa::render::KTX2_MAGIC);
	out.extend_from_slice(&vk_format_raw.to_le_bytes());
	out.extend_from_slice(&1u32.to_le_bytes());
	out.extend_from_slice(&width.to_le_bytes());
	out.extend_from_slice(&height.to_le_bytes());
	out.extend_from_slice(&0u32.to_le_bytes());
	out.extend_from_slice(&0u32.to_le_bytes());
	out.extend_from_slice(&1u32.to_le_bytes());
	out.extend_from_slice(&(mips.len() as u32).to_le_bytes());
	out.extend_from_slice(&0u32.to_le_bytes());
	out.extend_from_slice(&[0u8; 32]);
	let index_start = out.len();
	out.resize(index_start + mips.len() * 24, 0);
	for (level, data) in mips.iter().enumerate() {
		while !out.len().is_multiple_of(16) {
			out.push(0);
		}
		let off = out.len() as u64;
		let len = data.len() as u64;
		let entry = index_start + level * 24;
		out[entry..entry + 8].copy_from_slice(&off.to_le_bytes());
		out[entry + 8..entry + 16].copy_from_slice(&len.to_le_bytes());
		out[entry + 16..entry + 24].copy_from_slice(&len.to_le_bytes());
		out.extend_from_slice(data);
	}
	out
}

test_vk!(
	ktx2_bc7_and_bc5_compressed_textures_upload_and_render,
	runtime,
	"requires a Vulkan raster device with BC texture compression",
	{
		// Valid BC7 mode-6 solid bright warm-orange block (16 bytes):
		// mode 6 = bit 6 set (0x40), endpoints near max, all indices 0.
		let bc7_block: [u8; 16] = [
			0x40, 0xFF, 0xFF, 0x7F, 0xFF, 0xFF, 0x3F, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
			0x00,
		];
		let m0 = bc7_block.repeat(4); // 8x8 -> 2x2 blocks = 64B
		let m1 = bc7_block.to_vec(); // 4x4 -> 1 block = 16B
		let m2 = bc7_block.to_vec(); // 2x2 -> 1 block = 16B
		let m3 = bc7_block.to_vec(); // 1x1 -> 1 block = 16B
		let bc7_ktx2 = build_test_ktx2(8, 8, 146, &[&m0, &m1, &m2, &m3]); // BC7_SRGB_BLOCK
		let tex_bc7 = oa::render::texture_from_ktx2_on(&runtime, &bc7_ktx2)?;
		assert_eq!((tex_bc7.width(), tex_bc7.height()), (8, 8));
		assert!(
			tex_bc7.read_rgba8().is_err(),
			"compressed BC7 texture must reject RGBA8 host readback"
		);

		// BC5 UNORM 4x4 normal block (16 bytes).
		let bc5_block = [0x80u8; 16];
		let bc5_ktx2 = build_test_ktx2(4, 4, 141, &[&bc5_block]); // BC5_UNORM_BLOCK
		let tex_bc5 = oa::render::texture_from_ktx2_on(&runtime, &bc5_ktx2)?;
		assert_eq!((tex_bc5.width(), tex_bc5.height()), (4, 4));

		// Sample the uploaded BC7 texture on a real GPU Unlit quad.
		let quad = oa::render::create_quad(2.0, 2.0)?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: 64,
				height: 64,
				target_slot_count: 1,
				max_vertex_count: 16,
				max_index_count: 32,
				max_materials_per_scene: 2,
				clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(2.0, 2.0, 0.1, 10.0);
		let tex_handle = oa::render::TextureHandle(1);
		renderer.register_texture(tex_handle, &tex_bc7)?;
		let mat = oa::render::UnlitMaterial {
			base_color_texture: Some(tex_handle),
			..Default::default()
		};
		renderer.begin_frame_unlit(&quad, &camera, &mat)?;
		let pixels = renderer.submit_frame()?.consume_readback()?;
		let non_black = pixels
			.as_chunks::<4>()
			.0
			.iter()
			.filter(|px| px[0] > 10 || px[1] > 10 || px[2] > 10)
			.count();
		assert!(
			non_black > 500,
			"expected sampled BC7 quad pixels, got {non_black}"
		);
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	mip_streamer_promotes_placeholder_to_full_resolution_under_budget,
	runtime,
	"requires a Vulkan raster device",
	{
		let width = 256u32;
		let height = 256u32;
		let mut rgba = vec![0u8; (width * height * 4) as usize];
		for y in 0..height {
			for x in 0..width {
				let off = ((y * width + x) * 4) as usize;
				rgba[off] = x as u8;
				rgba[off + 1] = y as u8;
				rgba[off + 2] = 200;
				rgba[off + 3] = 255;
			}
		}
		// Tight 32 KiB/frame budget forces multi-tick progressive streaming:
		// placeholder = 32x32 (mip 3), then mip 2 (64x64 = 16 KiB), mip 1 (128x128 = 64 KiB), mip 0 (256x256 = 256 KiB).
		let mut streamer = oa::render::MipStreamer::new(&runtime, 32 * 1024);
		let streamed = streamer.enqueue_rgba8(&rgba, width, height, false, 32)?;
		assert_eq!(streamed.resident_extent(), [32, 32]);
		assert_eq!(streamed.full_extent(), [256, 256]);
		assert!(!streamed.is_fully_resident());
		assert!(streamer.pending_bytes() > 0);

		let mut extents = vec![streamed.resident_extent()];
		let mut ticks = 0usize;
		while !streamer.is_idle() && ticks < 16 {
			let _ = streamer.wait_next()?;
			extents.push(streamed.resident_extent());
			ticks += 1;
		}
		assert!(streamer.is_idle(), "streamer should drain within 16 ticks");
		assert!(
			streamed.is_fully_resident(),
			"expected mip 0 resident, extents={extents:?}"
		);
		assert_eq!(streamed.resident_extent(), [256, 256]);
		assert!(
			ticks >= 3,
			"tight budget must stream across multiple frames, got {ticks}"
		);

		// Verify the promoted full-res Texture renders cleanly through Renderer.
		let tex = streamed.texture()?;
		let quad = oa::render::create_quad(2.0, 2.0)?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: 64,
				height: 64,
				target_slot_count: 1,
				max_vertex_count: 16,
				max_index_count: 32,
				max_materials_per_scene: 2,
				clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		let camera = Camera::new_orthographic(2.0, 2.0, 0.1, 10.0);
		let tex_handle = oa::render::TextureHandle(1);
		renderer.register_texture(tex_handle, &tex)?;
		let mat = oa::render::UnlitMaterial {
			base_color_texture: Some(tex_handle),
			..Default::default()
		};
		renderer.begin_frame_unlit(&quad, &camera, &mat)?;
		let pixels = renderer.submit_frame()?.consume_readback()?;
		assert!(
			pixels.as_chunks::<4>().0.iter().any(|px| px[2] > 150),
			"expected streamed blue channel in rendered frame"
		);
		renderer.close()?;
		Ok(())
	}
);

test_vk!(
	scene_post_jit_specialization_matches_uber_pixels,
	runtime,
	"requires a Vulkan raster device",
	{
		let asset = decode_glb(FIXTURE)?;
		let scene = asset.scene();
		let camera = Camera::new_perspective(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 3.0,
			},
			Vec3::default(),
			50.0,
			1.0,
			0.1,
			20.0,
		);
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: 128,
				height: 128,
				target_slot_count: 1,
				max_vertex_count: 16384,
				max_index_count: 32768,
				max_materials_per_scene: 8,
				clear_color: Color::new(0.05, 0.06, 0.08, 1.0),
				..Default::default()
			},
		)?;
		let post = oa::render::ScenePostConfig {
			enabled: true,
			tone_mapping: true,
			vignette: 0.25,
			chromatic_aberration: 0.0,
			..Default::default()
		};
		// Frame 0 uses the precompiled uber-shader immediately (zero hitch) while
		// queuing background Slang JIT specialization for this exact flag bitmask.
		renderer.begin_frame_scene_with_post(scene, &camera, Some(&post))?;
		let uber_pixels = renderer.submit_frame()?.consume_readback()?;

		// Wait briefly for the detached `oa-jit-compile` thread to publish the
		// specialized pipeline, then render again and verify exact pixel parity.
		std::thread::sleep(std::time::Duration::from_millis(700));
		renderer.collect()?;
		renderer.begin_frame_scene_with_post(scene, &camera, Some(&post))?;
		let jit_pixels = renderer.submit_frame()?.consume_readback()?;
		assert_eq!(uber_pixels.len(), jit_pixels.len());
		let max_diff = uber_pixels
			.iter()
			.zip(jit_pixels.iter())
			.map(|(&a, &b)| a.abs_diff(b))
			.max()
			.unwrap_or(0);
		assert!(
			max_diff <= 1,
			"specialized scene_post pixels must match uber-shader output (max_diff={max_diff})"
		);
		renderer.close()?;
		Ok(())
	}
);

#[cfg(feature = "viewer")]
test_vk!(
	glb_headless_material_graph_roughness_texture,
	runtime,
	"requires a Vulkan raster device",
	{
		use oa::render::{
			MATERIAL_GRAPH_TEXTURE_SLOTS, MaterialGraphTexture, MaterialShader, SceneDisplayMode,
			ScenePostConfig, SurfaceMaterial,
		};

		let mut model = oa::render::SceneAsset::empty().upload(&runtime)?;
		let node_idx = model.add_mesh_node(
			"sphere",
			oa::render::create_sphere(0.9, 24, 32)?,
			oa::Transform::new(),
		);
		// Write a glossy roughness PNG (12/255 ≈ 0.047) and load it through
		// `SceneModel::load_texture_file`.
		let mut pixels = vec![0u8; 64 * 64 * 4];
		for chunk in pixels.as_chunks_mut::<4>().0 {
			*chunk = [12u8, 12u8, 12u8, 255u8];
		}
		let tmp_path = std::env::temp_dir().join(format!(
			"oa_test_roughness_graph_{}.png",
			std::process::id()
		));
		let tex = oa::render::texture_from_rgba8_on(&runtime, &pixels, 64, 64)?;
		oa::render::save_texture_file(&tex, &tmp_path, 90)?;
		let handle = model.load_texture_file(&tmp_path)?;
		let _ = std::fs::remove_file(&tmp_path);

		let mut graph_textures = [None; MATERIAL_GRAPH_TEXTURE_SLOTS];
		graph_textures[0] = Some(MaterialGraphTexture {
			handle,
			srgb: false,
		});
		let mat_id = model.scene().nodes[node_idx]
			.material
			.expect("sphere material");
		let surface = model
			.surface_material_mut(mat_id)
			.expect("surface material");
		*surface = SurfaceMaterial {
			base_color: [0.8, 0.8, 0.8],
			metalness: 1.0,
			roughness: 1.0,
			shader: Some(MaterialShader {
				statements: std::sync::Arc::from(
					"\tmaterial.roughness = saturate(material.roughness * ((material_textures[material.tex_idx2.z].Sample(uv).rgb).x));\n\toa_graph_mask |= OA_GRAPH_ROUGHNESS;\n",
				),
				textures: graph_textures,
			}),
			..SurfaceMaterial::default()
		};

		let camera = Camera::new_perspective(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 2.8,
			},
			Vec3::default(),
			45.0,
			1.0,
			0.1,
			10.0,
		);
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: 128,
				height: 128,
				max_vertex_count: 4096,
				max_index_count: 16384,
				max_materials_per_scene: 4,
				target_slot_count: 1,
				..Default::default()
			},
		)?;
		let post = ScenePostConfig {
			enabled: true,
			exposure_auto: false,
			exposure: 0.0,
			ssr: true,
			..Default::default()
		};
		// Frame 0 uses the stock uber-shader (roughness = 1.0 matte) while
		// queuing background Slang JIT compilation for the MRT graph variant.
		renderer.begin_frame_glb_with_mode(
			&model,
			&camera,
			SceneDisplayMode::Rendered,
			None,
			Some(&post),
		)?;
		let uber_pixels = renderer.submit_frame()?.consume_readback()?;
		let mut max_diff = 0u8;
		for _ in 0..30 {
			std::thread::sleep(std::time::Duration::from_millis(100));
			renderer.collect()?;
			renderer.begin_frame_glb_with_mode(
				&model,
				&camera,
				SceneDisplayMode::Rendered,
				None,
				Some(&post),
			)?;
			let jit_pixels = renderer.submit_frame()?.consume_readback()?;
			max_diff = uber_pixels
				.iter()
				.zip(jit_pixels.iter())
				.map(|(&a, &b)| a.abs_diff(b))
				.max()
				.unwrap_or(0);
			if max_diff >= 40 {
				break;
			}
		}
		assert!(
			max_diff >= 40,
			"roughness graph texture must visibly change glossy vs rough shading (max_diff={max_diff})"
		);
		renderer.close()?;
		Ok(())
	}
);
