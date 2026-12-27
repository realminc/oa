//! External contracts for pure-Rust OpenUSD (`.usdz`, `.usdc`, `.usda`, `.usd`) import.

use oa::{
	Color, Result,
	render::{
		AlphaMode, Camera, Material, Renderer, RendererConfig, SceneDisplayMode, SceneNodeId,
		decode_usda, decode_usdz, load_usd, load_usd_preview,
	},
	vlm::Vec3,
};

#[test]
fn usd_subdivision_preview_matches_opensubdiv_creases_and_uv_seams() -> Result<()> {
	let text = r#"#usda 1.0
def Mesh "Fold" {
    point3f[] points = [(0,0,0), (2,0,0), (2,2,0), (0,2,0), (4,0,2), (4,2,2)]
    int[] faceVertexCounts = [4,4]
    int[] faceVertexIndices = [0,1,2,3,1,4,5,2]
    token interpolateBoundary = "edgeOnly"
    token faceVaryingLinearInterpolation = "all"
    int[] creaseLengths = [2]
    int[] creaseIndices = [1,2]
    float[] creaseSharpnesses = [0.5]
    int[] cornerIndices = [5]
    float[] cornerSharpnesses = [2]
    texCoord2f[] primvars:st = [(0,0),(1,0),(1,1),(0,1),(2,0),(3,0),(3,1),(2,1)] (
        interpolation = "faceVarying"
    )
    int[] primvars:st:indices = [0,1,2,3,4,5,6,7]
    def GeomSubset "Right" {
        uniform token familyName = "materialBind"
        int[] indices = [1]
        rel material:binding = </Fold/Finish>
    }
    def Material "Finish" {}
}
"#;
	let dir = tempfile::tempdir().unwrap();
	let path = dir.path().join("fold.usda");
	std::fs::write(&path, text).unwrap();
	let preview = load_usd_preview(&path)?;
	let mesh = |position: [f32; 3], uv: [f32; 2]| {
		preview.scene().meshes.iter().any(|mesh| {
			mesh.data.vertices.iter().any(|v| {
				let error = v.position
					- Vec3 {
						x: position[0],
						y: position[1],
						z: position[2],
					};
				error.length() < 1e-6
					&& (v.uv.x - uv[0]).abs() < 1e-6
					&& (v.uv.y - (1.0 - uv[1])).abs() < 1e-6
			})
		})
	};
	// Checked with OpenSubdiv 3.8 Far::PrimvarRefiner, Catmark/edgeOnly/FVar All.
	for (position, uv) in [
		([0.25, 0.25, 0.0], [0.0, 0.0]),
		([2.0, 0.0, 0.125], [1.0, 0.0]),
		([2.0, 1.0, 0.125], [1.0, 0.5]),
		([2.0, 1.0, 0.125], [2.0, 0.5]),
		([3.75, 0.25, 1.75], [3.0, 0.0]),
		([4.0, 2.0, 2.0], [3.0, 1.0]),
	] {
		assert!(
			mesh(position, uv),
			"missing refined sample {position:?}, {uv:?}"
		);
	}
	assert_eq!(preview.scene().meshes.len(), 2);
	assert!(
		preview
			.scene()
			.meshes
			.iter()
			.all(|m| m.data.indices.len() == 24)
	);
	assert!(
		preview
			.scene()
			.nodes
			.iter()
			.any(|n| n.material.is_some() && n.mesh.0 != 0)
	);
	let cage = load_usd(&path)?;
	assert!(
		cage
			.scene()
			.meshes
			.iter()
			.all(|m| m.data.indices.len() == 6)
	);
	assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
	let baked = oa::render::export_usda_string(preview.scene(), preview.animation(), None)?;
	assert!(baked.contains("subdivisionScheme = \"none\""));
	std::fs::write(&path, baked).unwrap();
	let baked_preview = load_usd_preview(&path)?;
	assert_eq!(
		baked_preview
			.scene()
			.meshes
			.iter()
			.map(|m| m.data.indices.len())
			.sum::<usize>(),
		48,
	);
	let polygon = text.replace(
		"token interpolateBoundary",
		"uniform token subdivisionScheme = \"none\"\n    token interpolateBoundary",
	);
	std::fs::write(&path, polygon).unwrap();
	assert!(
		load_usd_preview(&path)?
			.scene()
			.meshes
			.iter()
			.all(|m| m.data.indices.len() == 6)
	);
	Ok(())
}

#[test]
fn usd_subdivision_preview_smooths_closed_cage_and_ignores_holes() -> Result<()> {
	let text = r#"#usda 1.0
def Mesh "Cube" {
    point3f[] points = [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]
    int[] faceVertexCounts = [4,4,4,4,4,4]
    int[] faceVertexIndices = [0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7]
}
"#;
	let dir = tempfile::tempdir().unwrap();
	let path = dir.path().join("cube.usda");
	std::fs::write(&path, text).unwrap();
	let preview = load_usd_preview(&path)?;
	let mesh = &preview.scene().meshes[0].data;
	assert_eq!(mesh.vertices.len(), 26);
	assert_eq!(mesh.indices.len(), 144);
	let expected = Vec3 {
		x: 5.0 / 9.0,
		y: 5.0 / 9.0,
		z: 5.0 / 9.0,
	};
	assert!(
		mesh
			.vertices
			.iter()
			.any(|v| (v.position - expected).length() < 1e-6)
	);
	let with_hole = text.replace(
		"def Mesh \"Cube\" {",
		"def Mesh \"Cube\" {\n    int[] holeIndices = [1]",
	);
	std::fs::write(&path, with_hole).unwrap();
	assert_eq!(
		load_usd_preview(&path)?.scene().meshes[0]
			.data
			.indices
			.len(),
		120
	);
	Ok(())
}

#[test]
fn usda_decodes_mesh_xforms_up_axis_units_and_preview_surface() -> Result<()> {
	let usda = r#"#usda 1.0
(
    defaultPrim = "Root"
    metersPerUnit = 0.01
    upAxis = "Z"
)

def Xform "Root"
{
    def Scope "Materials"
    {
        def Material "MetalMat"
        {
            token outputs:surface.connect = </Root/Materials/MetalMat/Pbr.outputs:surface>
            def Shader "Pbr"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.8, 0.2, 0.1)
                float inputs:metallic = 0.9
                float inputs:roughness = 0.25
                float inputs:clearcoat = 0.6
                float inputs:ior = 1.6
                token outputs:surface
            }
        }
        def Material "SpecMat"
        {
            token outputs:surface.connect = </Root/Materials/SpecMat/Pbr.outputs:surface>
            def Shader "Pbr"
            {
                uniform token info:id = "UsdPreviewSurface"
                int inputs:useSpecularWorkflow = 1
                color3f inputs:diffuseColor = (0, 0, 0)
                color3f inputs:specularColor = (0.9, 0.7, 0.2)
                float inputs:glossiness = 0.8
                float inputs:opacity = 0.5
                token outputs:surface
            }
        }
    }

    def Xform "Body"
    {
        float3 xformOp:translate = (10, 20, 30)
        float3 xformOp:rotateXYZ = (0, 90, 0)
        float3 xformOp:scale = (2, 2, 2)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]

        def Mesh "QuadPair"
        {
            uniform bool doubleSided = 1
            int[] faceVertexCounts = [4, 3]
            int[] faceVertexIndices = [0, 1, 2, 3, 0, 2, 4]
            point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 2, 0)]
            normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)]
            texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 0.25), (0, 0.25), (0, 1)] (
                interpolation = "vertex"
            )
            rel material:binding = </Root/Materials/MetalMat>

            def GeomSubset "SubSpec"
            {
                uniform token familyName = "materialBind"
                int[] indices = [1]
                rel material:binding = </Root/Materials/SpecMat>
            }
        }
    }
}
"#;
	let asset = decode_usda(usda.as_bytes())?;
	let scene = asset.scene();
	// metersPerUnit=0.01 + upAxis=Z baked into roots: Root + Body + QuadPair group + 2 subset draws.
	assert_eq!(scene.meshes.len(), 2);
	assert_eq!(scene.materials.len(), 2);
	// Face 0 (quad -> 2 triangles = 6 indices) and Face 1 (tri -> 3 indices).
	let mut idx_counts: Vec<usize> = scene.meshes.iter().map(|m| m.data.indices.len()).collect();
	idx_counts.sort();
	assert_eq!(idx_counts, vec![3, 6]);
	// V coordinate flipped from USD bottom-left (0.25) to OA top-left (0.75).
	assert!(
		scene
			.meshes
			.iter()
			.flat_map(|m| m.data.vertices.iter())
			.any(|v| (v.uv.y - 0.75).abs() < 1e-5)
	);
	// Verify metallic-roughness and specular-glossiness materials converted properly.
	let metal = scene
		.materials
		.iter()
		.find(|m| m.name == "MetalMat")
		.expect("MetalMat");
	let Material::Surface(metal_s) = &metal.data else {
		panic!("expected Surface material");
	};
	assert!((metal_s.metalness - 0.9).abs() < 1e-5);
	assert!((metal_s.roughness - 0.25).abs() < 1e-5);
	assert!((metal_s.coat_weight - 0.6).abs() < 1e-5);
	assert!((metal_s.specular_ior - 1.6).abs() < 1e-5);

	let spec = scene
		.materials
		.iter()
		.find(|m| m.name == "SpecMat")
		.expect("SpecMat");
	let Material::Surface(spec_s) = &spec.data else {
		panic!("expected Surface material");
	};
	assert!((spec_s.metalness - 1.0).abs() < 1e-4);
	assert!((spec_s.roughness - 0.2).abs() < 1e-4);
	assert!((spec_s.opacity - 0.5).abs() < 1e-4);
	assert_eq!(spec_s.alpha_mode, AlphaMode::Blend);
	Ok(())
}

#[test]
fn usda_hides_zero_scale_and_invisible_prims() -> Result<()> {
	let usda = r#"#usda 1.0
def Xform "Root"
{
    def Mesh "Visible"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    }
    def Xform "ZeroScaled"
    {
        float3 xformOp:scale = (0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:scale"]
        def Mesh "HiddenChild"
        {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        }
    }
    def Mesh "ExplicitInvisible"
    {
        token visibility = "invisible"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    }
}
"#;
	let asset = decode_usda(usda.as_bytes())?;
	let nodes = &asset.scene().nodes;
	assert!(nodes.iter().find(|n| n.name == "Visible").unwrap().visible);
	assert!(
		!nodes
			.iter()
			.find(|n| n.name == "ZeroScaled")
			.unwrap()
			.visible
	);
	assert!(
		!nodes
			.iter()
			.find(|n| n.name == "ExplicitInvisible")
			.unwrap()
			.visible
	);
	Ok(())
}

/// Build a valid uncompressed ZIP (USDZ) archive in memory.
fn build_usdz(entries: &[(&str, &[u8])]) -> Vec<u8> {
	let mut archive = Vec::new();
	let mut central = Vec::new();
	for &(name, data) in entries {
		let local_offset = archive.len() as u32;
		let name_bytes = name.as_bytes();
		let len = data.len() as u32;
		// Local file header (30 bytes + name)
		archive.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
		archive.extend_from_slice(&20_u16.to_le_bytes());
		archive.extend_from_slice(&0_u16.to_le_bytes());
		archive.extend_from_slice(&0_u16.to_le_bytes()); // store
		archive.extend_from_slice(&0_u16.to_le_bytes());
		archive.extend_from_slice(&0_u16.to_le_bytes());
		archive.extend_from_slice(&0_u32.to_le_bytes()); // crc
		archive.extend_from_slice(&len.to_le_bytes());
		archive.extend_from_slice(&len.to_le_bytes());
		archive.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
		archive.extend_from_slice(&0_u16.to_le_bytes());
		archive.extend_from_slice(name_bytes);
		archive.extend_from_slice(data);

		// Central directory header (46 bytes + name)
		central.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
		central.extend_from_slice(&20_u16.to_le_bytes());
		central.extend_from_slice(&20_u16.to_le_bytes());
		central.extend_from_slice(&0_u16.to_le_bytes());
		central.extend_from_slice(&0_u16.to_le_bytes()); // store
		central.extend_from_slice(&0_u16.to_le_bytes());
		central.extend_from_slice(&0_u16.to_le_bytes());
		central.extend_from_slice(&0_u32.to_le_bytes());
		central.extend_from_slice(&len.to_le_bytes());
		central.extend_from_slice(&len.to_le_bytes());
		central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
		central.extend_from_slice(&0_u16.to_le_bytes());
		central.extend_from_slice(&0_u16.to_le_bytes());
		central.extend_from_slice(&0_u16.to_le_bytes());
		central.extend_from_slice(&0_u16.to_le_bytes());
		central.extend_from_slice(&0_u32.to_le_bytes());
		central.extend_from_slice(&local_offset.to_le_bytes());
		central.extend_from_slice(name_bytes);
	}
	let cd_offset = archive.len() as u32;
	let cd_size = central.len() as u32;
	archive.extend_from_slice(&central);
	// End of Central Directory (22 bytes)
	archive.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
	archive.extend_from_slice(&0_u16.to_le_bytes());
	archive.extend_from_slice(&0_u16.to_le_bytes());
	archive.extend_from_slice(&(entries.len() as u16).to_le_bytes());
	archive.extend_from_slice(&(entries.len() as u16).to_le_bytes());
	archive.extend_from_slice(&cd_size.to_le_bytes());
	archive.extend_from_slice(&cd_offset.to_le_bytes());
	archive.extend_from_slice(&0_u16.to_le_bytes());
	archive
}

fn minimal_1x1_png() -> Vec<u8> {
	// Valid 1x1 opaque red PNG
	let mut img = image_codec::RgbaImage::new(1, 1);
	img.put_pixel(0, 0, image_codec::Rgba([255, 0, 0, 255]));
	let mut out = Vec::new();
	image_codec::DynamicImage::ImageRgba8(img)
		.write_to(
			&mut std::io::Cursor::new(&mut out),
			image_codec::ImageFormat::Png,
		)
		.unwrap();
	out
}

#[test]
fn usdz_decodes_embedded_textures_and_rejects_malformed_archives() -> Result<()> {
	let usda = r#"#usda 1.0
def Xform "Scene"
{
    def Material "TexMat"
    {
        token outputs:surface.connect = </Scene/TexMat/Pbr.outputs:surface>
        def Shader "Pbr"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Scene/TexMat/DiffTex.outputs:rgb>
            float inputs:roughness.connect = </Scene/TexMat/DiffTex.outputs:r>
            token outputs:surface
        }
        def Shader "Uv"
        {
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st0"
            float2 outputs:result
        }
        def Shader "DiffTex"
        {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @0/red.png@
            float2 inputs:st.connect = </Scene/TexMat/Uv.outputs:result>
            float3 outputs:rgb
            float outputs:r
        }
    }
    def Mesh "Tri"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(-1, -1, 0), (1, -1, 0), (0, 1, 0)]
        texCoord2f[] primvars:st0 = [(0, 0), (1, 0), (0.5, 1)]
        rel material:binding = </Scene/TexMat>
    }
}
"#;
	let png = minimal_1x1_png();
	let pkg = build_usdz(&[("scene.usda", usda.as_bytes()), ("0/red.png", &png)]);
	let asset = decode_usdz(&pkg)?;
	let Material::Surface(mat) = &asset.scene().materials[0].data else {
		panic!("expected Surface material");
	};
	assert!(mat.base_color_texture.is_some());
	assert!(decode_usdz(b"not a zip").is_err());
	Ok(())
}

#[test]
fn usdz_export_packs_textures_and_reimport_restores_bindings() -> Result<()> {
	use oa::render::{ExportImage, export_usd_file, export_usda_string};

	let usda = r#"#usda 1.0
def Xform "Scene"
{
    def Material "TexMat"
    {
        token outputs:surface.connect = </Scene/TexMat/Pbr.outputs:surface>
        def Shader "Pbr"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Scene/TexMat/DiffTex.outputs:rgb>
            float inputs:roughness.connect = </Scene/TexMat/DiffTex.outputs:r>
            token outputs:surface
        }
        def Shader "Uv"
        {
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st"
            float2 outputs:result
        }
        def Shader "DiffTex"
        {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @textures/src.png@
            float2 inputs:st.connect = </Scene/TexMat/Uv.outputs:result>
            float3 outputs:rgb
            float outputs:r
        }
    }
    def Mesh "Tri"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(-1, -1, 0), (1, -1, 0), (0, 1, 0)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (0.5, 1)]
        rel material:binding = </Scene/TexMat>
    }
}
"#;
	let pkg = build_usdz(&[
		("scene.usda", usda.as_bytes()),
		("textures/src.png", &minimal_1x1_png()),
	]);
	let asset = decode_usdz(&pkg)?;
	let Material::Surface(src_mat) = &asset.scene().materials[0].data else {
		panic!("expected Surface material");
	};
	assert!(src_mat.base_color_texture.is_some());
	assert!(src_mat.orm_texture.is_some());

	// The ASCII stage must carry UsdUVTexture shader prims and file refs.
	let stage = export_usda_string(asset.scene(), asset.animation(), None)?;
	assert!(stage.contains("UsdUVTexture"), "{stage}");
	assert!(stage.contains("inputs:file = @textures/"), "{stage}");
	assert!(stage.contains("inputs:diffuseColor.connect"), "{stage}");
	assert!(stage.contains("inputs:roughness.connect"), "{stage}");

	// Export to a .usdz with a pixel resolver → texture payloads get packed.
	let dir = tempfile::tempdir().expect("tempdir");
	let usdz_path = dir.path().join("scene.usdz");
	export_usd_file(
		&usdz_path,
		asset.scene(),
		asset.animation(),
		None,
		Some(&|_| {
			Some(ExportImage {
				width: 1,
				height: 1,
				rgba: &[255, 0, 0, 255],
			})
		}),
		None,
	)?;
	let reopen = decode_usdz(&std::fs::read(&usdz_path).expect("read usdz"))?;
	let Material::Surface(re_mat) = &reopen.scene().materials[0].data else {
		panic!("expected Surface material on reimport");
	};
	assert!(re_mat.base_color_texture.is_some());
	assert!(re_mat.orm_texture.is_some());

	// Export to .usda → sibling textures/*.png files resolve via load_usd.
	let usda_path = dir.path().join("scene.usda");
	export_usd_file(
		&usda_path,
		asset.scene(),
		asset.animation(),
		None,
		Some(&|_| {
			Some(ExportImage {
				width: 1,
				height: 1,
				rgba: &[255, 0, 0, 255],
			})
		}),
		None,
	)?;
	assert!(
		std::fs::read_dir(dir.path().join("textures"))
			.expect("textures dir")
			.next()
			.is_some()
	);
	let reopen_disk = load_usd(&usda_path)?;
	let Material::Surface(disk_mat) = &reopen_disk.scene().materials[0].data else {
		panic!("expected Surface material on disk reimport");
	};
	assert!(disk_mat.base_color_texture.is_some());
	Ok(())
}

test_vk!(
	usdz_export_from_uploaded_scene_repacks_texture_payloads,
	runtime,
	"requires a Vulkan raster device",
	{
		let usda = r#"#usda 1.0
def Xform "Scene"
{
    def Material "TexMat"
    {
        token outputs:surface.connect = </Scene/TexMat/Pbr.outputs:surface>
        def Shader "Pbr"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Scene/TexMat/DiffTex.outputs:rgb>
            float inputs:roughness.connect = </Scene/TexMat/DiffTex.outputs:r>
            token outputs:surface
        }
        def Shader "Uv"
        {
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st"
            float2 outputs:result
        }
        def Shader "DiffTex"
        {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @textures/src.png@
            float2 inputs:st.connect = </Scene/TexMat/Uv.outputs:result>
            float3 outputs:rgb
            float outputs:r
        }
    }
    def Mesh "Tri"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(-1, -1, 0), (1, -1, 0), (0, 1, 0)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (0.5, 1)]
        rel material:binding = </Scene/TexMat>
    }
}
"#;
		let pkg = build_usdz(&[
			("scene.usda", usda.as_bytes()),
			("textures/src.png", &minimal_1x1_png()),
		]);
		let scene = decode_usdz(&pkg)?.upload(&runtime)?;

		let dir = tempfile::tempdir().expect("tempdir");
		let out_path = dir.path().join("scene.usdz");
		scene.export_usd(&out_path)?;

		let reopen = decode_usdz(&std::fs::read(&out_path).expect("read usdz"))?;
		let Material::Surface(mat) = &reopen.scene().materials[0].data else {
			panic!("expected Surface material on reimport");
		};
		assert!(mat.base_color_texture.is_some());
		assert!(mat.orm_texture.is_some());

		// The `oa:` block carries renderer-side GlbMaterial state. Exporting
		// the reimported scene must emit byte-identical `oa:` lines — any lost
		// extra (mip filters, occlusion strength, map slots) drifts here.
		let oa_lines = |path: &std::path::Path| {
			std::fs::read_to_string(path)
				.expect("read usda")
				.lines()
				.filter(|l| l.contains("oa:"))
				.map(str::to_owned)
				.collect::<Vec<_>>()
		};
		let first_usda = dir.path().join("first.usda");
		scene.export_usd(&first_usda)?;
		let reopen_scene = reopen.upload(&runtime)?;
		let second_usda = dir.path().join("second.usda");
		reopen_scene.export_usd(&second_usda)?;
		assert_eq!(oa_lines(&second_usda), oa_lines(&first_usda));
		Ok(())
	}
);

#[test]
#[ignore = "inspects all local .usdz files in OA_TEST_USDZ_DIR"]
fn usd_local_usdz_directory_gate() -> Result<()> {
	let Some(dir) = std::env::var_os("OA_TEST_USDZ_DIR") else {
		return Ok(());
	};
	let mut entries: Vec<_> = std::fs::read_dir(&dir)
		.expect("read OA_TEST_USDZ_DIR")
		.filter_map(|e| e.ok().map(|e| e.path()))
		.filter(|p| {
			p.extension()
				.is_some_and(|e| e.eq_ignore_ascii_case("usdz"))
		})
		.collect();
	entries.sort();
	assert!(
		!entries.is_empty(),
		"expected .usdz files in OA_TEST_USDZ_DIR"
	);
	for path in entries {
		let asset = load_usd(&path)?;
		let scene = asset.scene();
		eprintln!(
			"OK {}: {} meshes, {} nodes, {} materials",
			path.file_name().unwrap().to_string_lossy(),
			scene.meshes.len(),
			scene.nodes.len(),
			scene.materials.len(),
		);
		assert!(!scene.meshes.is_empty());
	}
	Ok(())
}

test_vk!(
	usd_headless_renders_usdz_textured_quad_on_gpu,
	runtime,
	"requires a Vulkan raster device",
	{
		let usda = r#"#usda 1.0
def Xform "Scene"
{
    def Material "RedMat"
    {
        token outputs:surface.connect = </Scene/RedMat/Pbr.outputs:surface>
        def Shader "Pbr"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Scene/RedMat/DiffTex.outputs:rgb>
            color3f inputs:emissiveColor.connect = </Scene/RedMat/DiffTex.outputs:rgb>
            token outputs:surface
        }
        def Shader "Uv"
        {
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st"
            float2 outputs:result
        }
        def Shader "DiffTex"
        {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @red.png@
            float2 inputs:st.connect = </Scene/RedMat/Uv.outputs:result>
            float3 outputs:rgb
        }
    }
    def Mesh "Quad"
    {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)]
        rel material:binding = </Scene/RedMat>
    }
}
"#;
		let png = minimal_1x1_png();
		let pkg = build_usdz(&[("scene.usda", usda.as_bytes()), ("red.png", &png)]);
		let uploaded = decode_usdz(&pkg)?.upload(&runtime)?;
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: 64,
				height: 64,
				target_slot_count: 1,
				clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
				..Default::default()
			},
		)?;
		let camera = Camera::new_perspective(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 2.5,
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 0.0,
			},
			45.0,
			1.0,
			0.1,
			20.0,
		);
		renderer.begin_frame_glb_with_mode(
			&uploaded,
			&camera,
			SceneDisplayMode::Rendered,
			None,
			None,
		)?;
		let bytes = renderer.submit_frame()?.consume_readback()?;
		let px = bytes.as_chunks::<4>().0[32 * 64 + 32];
		assert!(
			px[0] > 200 && px[1] < 60 && px[2] < 60,
			"expected bright red USDZ quad at center, got {px:?}"
		);
		renderer.close()
	}
);

#[test]
fn usda_decodes_skeleton_animation_and_skinned_mesh_deformation() -> Result<()> {
	let usda = r#"#usda 1.0
(
    defaultPrim = "Rig"
    framesPerSecond = 30
    timeCodesPerSecond = 30
    startTimeCode = 0
    endTimeCode = 30
    upAxis = "Y"
    metersPerUnit = 1
)

def SkelRoot "Rig"
{
    def Skeleton "Skel"
    {
        uniform token[] joints = ["root", "root/tip"]
        uniform matrix4d[] bindTransforms = [
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 2, 0, 1))
        ]
        uniform matrix4d[] restTransforms = [
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 2, 0, 1))
        ]
        rel skel:animationSource = </Rig/Anim>
    }

    def SkelAnimation "Anim"
    {
        uniform token[] joints = ["root", "root/tip"]
        float3[] translations.timeSamples = {
            0: [(0, 0, 0), (0, 2, 0)],
            30: [(0, 0, 0), (0, 5, 0)],
        }
        quatf[] rotations.timeSamples = {
            0: [(1, 0, 0, 0), (1, 0, 0, 0)],
            30: [(1, 0, 0, 0), (1, 0, 0, 0)],
        }
        half3[] scales = [(1, 1, 1), (1, 1, 1)]
    }

    def Mesh "Banner" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 2, 0)]
        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1)]
        int[] primvars:skel:jointIndices = [0, 0, 1] (
            elementSize = 1
            interpolation = "vertex"
        )
        float[] primvars:skel:jointWeights = [1, 1, 1] (
            elementSize = 1
            interpolation = "vertex"
        )
        rel skel:skeleton = </Rig/Skel>
    }
}
"#;
	let mut asset = decode_usda(usda.as_bytes())?;
	let anim = asset.animation();
	assert_eq!(anim.skeletons.len(), 1);
	assert_eq!(anim.skeletons[0].skeleton.joint_count(), 2);
	assert!((anim.skeletons[0].rest_scale - 2.0).abs() < 1e-4);
	assert_eq!(anim.clips.len(), 1);
	assert_eq!(anim.clips[0].start_frame, 0);
	assert_eq!(anim.clips[0].end_frame, 30);
	assert!((anim.clips[0].frames_per_second - 30.0).abs() < 1e-4);
	assert_eq!(anim.skins.len(), 1);

	// At t = 0.5s (frame 15), tip joint translates from y=2 to y=3.5 (+1.5),
	// so vertex 2 bound 100% to tip should deform from (0, 2, 0) to (0, 3.5, 0).
	let changed = asset.evaluate_animation(0, 0.5, oa::core::AnimWrapMode::Clamp);
	assert!(changed);
	assert!((asset.animation().skeletons[0].rest_scale - 2.0).abs() < 1e-4);
	let verts = &asset.scene().meshes[0].data.vertices;
	assert!((verts[0].position.y - 0.0).abs() < 1e-4);
	assert!(
		(verts[2].position.y - 3.5).abs() < 1e-4,
		"expected tip vertex y=3.5, got {:?}",
		verts[2].position
	);

	// Resetting to rest pose returns vertex 2 to y=2.0.
	asset.reset_to_rest_pose();
	let verts_rest = &asset.scene().meshes[0].data.vertices;
	assert!((verts_rest[2].position.y - 2.0).abs() < 1e-4);
	Ok(())
}

#[test]
#[ignore = "requires the FBX-converted USD dataset under OA_TEST_USD_DIR"]
fn usd_real_fbx_converted_dataset_skeletons_and_animations() -> Result<()> {
	let Some(root) = std::env::var_os("OA_TEST_USD_DIR") else {
		return Ok(());
	};
	let root = std::path::PathBuf::from(root);
	let sample_paths = [
		"Lyra/Character/Manny/Body/Actions/MM_Dash_Forward.usd",
		"Csc/Character/Manny/Body/Locomotion/MTN_Set/MTN_Backpack_Hold_A.usd",
		"Gas/Character/Manny/Body/Locomotion/Walk/M_Relaxed_Walk_Spin_LR_F_LFoot.usd",
	];
	let mut tested = 0usize;
	for relative in sample_paths {
		let path = root.join(relative);
		if !path.exists() {
			continue;
		}
		let disp = path.display();
		let mut asset = load_usd(&path)?;
		assert!(asset.has_skeletons(), "{disp}: expected skeleton-only USD");
		let anim = asset.animation();
		assert_eq!(anim.skeletons.len(), 1, "{disp}: expected 1 skeleton");
		assert!(
			anim.skeletons[0].skeleton.joint_count() >= 50,
			"{disp}: expected full humanoid skeleton, got {}",
			anim.skeletons[0].skeleton.joint_count()
		);
		assert!(
			!anim.clips.is_empty(),
			"{disp}: expected SkelAnimation clip"
		);
		let duration = anim.clips[0].duration_seconds;
		assert!(duration > 0.0, "{disp}: expected positive clip duration");

		// Evaluate start and mid-clip and confirm joints actually move.
		asset.evaluate_animation(0, 0.0, oa::core::AnimWrapMode::Loop);
		let worlds_start = asset.animation().skeleton_world_matrices(0).to_vec();
		let bounds = asset
			.animation()
			.skeleton_bounds()
			.expect("skeleton bounds");
		let height = bounds.max.y - bounds.min.y;
		assert!(
			height > 0.5 && height < 4.0,
			"{disp}: expected humanoid height in meters (metersPerUnit=0.01 applied), got {height}"
		);

		asset.evaluate_animation(0, duration * 0.5, oa::core::AnimWrapMode::Loop);
		let worlds_mid = asset.animation().skeleton_world_matrices(0);
		let max_delta = worlds_start
			.iter()
			.zip(worlds_mid.iter())
			.map(|(a, b)| {
				(a.m[3][0] - b.m[3][0]).abs()
					+ (a.m[3][1] - b.m[3][1]).abs()
					+ (a.m[3][2] - b.m[3][2]).abs()
			})
			.fold(0.0_f32, f32::max);
		assert!(
			max_delta > 1e-3,
			"{disp}: expected skeleton joints to animate between t=0 and mid-clip, max_delta={max_delta}"
		);

		asset.reset_to_rest_pose();
		tested += 1;
	}
	assert_eq!(
		tested,
		sample_paths.len(),
		"OA_TEST_USD_DIR is set: all sample clips must load"
	);
	Ok(())
}

#[test]
fn usd_meters_per_unit_scales_mesh_to_meter_bounds() -> Result<()> {
	// Maya cm convention: metersPerUnit = 0.01 with points authored at ±100 cm.
	let usda = br#"#usda 1.0
(
	defaultPrim = "pCube1"
	metersPerUnit = 0.01
	upAxis = "Y"
)
def Mesh "pCube1"
{
	int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
	int[] faceVertexIndices = [0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 7, 6, 6, 7, 1, 0, 1, 7, 5, 3, 6, 0, 2, 4]
	point3f[] points = [(-100, -100, 100), (100, -100, 100), (-100, 100, 100), (100, 100, 100), (-100, 100, -100), (100, 100, -100), (-100, -100, -100), (100, -100, -100)]
}
"#;
	let asset = decode_usda(usda)?;
	let scene = asset.scene();

	// World transform per node index via the parent chain.
	let index_by_id: std::collections::HashMap<u64, usize> = scene
		.nodes
		.iter()
		.enumerate()
		.map(|(i, n)| (n.id.0, i))
		.collect();
	let world_of = |node: &oa::render::SceneNode| {
		let mut world = node.local_transform.get_matrix();
		let mut parent = node.parent.0;
		while parent != 0 {
			let p = &scene.nodes[index_by_id[&parent]];
			world *= p.local_transform.get_matrix();
			parent = p.parent.0;
		}
		world
	};
	let mut span = 0.0_f32;
	for node in &scene.nodes {
		if node.mesh.0 == 0 {
			continue;
		}
		let world = world_of(node);
		for v in &scene.meshes[node.mesh.0 as usize - 1].data.vertices {
			let p = world.transform_point(v.position);
			span = span.max(p.x.abs()).max(p.y.abs()).max(p.z.abs());
		}
	}
	assert!(
		(span - 1.0).abs() < 1e-3,
		"centimeter-authored cube must span ±1 m in scene space, got ±{span}"
	);
	// The unit-correction root is synthesized and marked on the scene.
	// The unit correction is baked into the authored root's local transform —
	// open/import never synthesizes a container node.
	assert_eq!(scene.stage_root, None);
	Ok(())
}

/// Open/import never synthesizes a root node: the authored prims sit at the
/// scene root with the upAxis/metersPerUnit correction baked into their
/// local transforms. Only the stage-open path emits a container node —
/// `Scene::stage_root` marks it for level-stage path resolution.
#[test]
fn usd_open_bakes_stage_correction_into_authored_roots() -> Result<()> {
	let usda = |axis: &str, mpu: &str| {
		format!(
			r#"#usda 1.0
(
	defaultPrim = "Cube"
	upAxis = "{axis}"
	metersPerUnit = {mpu}
)
def Mesh "Cube"
{{
	int[] faceVertexCounts = [3]
	int[] faceVertexIndices = [0, 1, 2]
	point3f[] points = [(0, 0, 0), (100, 0, 0), (0, 100, 0)]
}}
"#
		)
	};
	let correcting = usda("Z", "0.01");

	// Anonymous decode: authored root, no synthesized node, correction baked.
	let scene = decode_usda(correcting.as_bytes())?.scene().clone();
	assert_eq!(scene.stage_root, None);
	let cube = scene
		.nodes
		.iter()
		.find(|n| n.name == "Cube")
		.expect("authored Cube prim");
	assert_eq!(cube.parent, SceneNodeId(0));
	// Z-up -> Y-up rotation + cm scale: the authored +Z=100 point lands at
	// +Y=1 m once the correction is folded into the root local transform.
	let tip = cube.local_transform.get_matrix().transform_point(Vec3 {
		x: 0.0,
		y: 0.0,
		z: 100.0,
	});
	assert!(
		tip.x.abs() < 1e-3 && (tip.y - 1.0).abs() < 1e-3 && tip.z.abs() < 1e-3,
		"correction must bake into the root local transform, got {tip:?}"
	);

	// Disk load behaves identically — no extra node either.
	let dir = tempfile::tempdir().unwrap();
	let path = dir.path().join("hinge.usda");
	std::fs::write(&path, &correcting).unwrap();
	let scene = load_usd(&path)?.scene().clone();
	assert_eq!(scene.stage_root, None);
	assert!(!scene.nodes.iter().any(|n| n.name == "hinge"));

	// Stage open keeps one container node named after the file stem.
	let layer = oa::usd::parse_usda(correcting.as_bytes())?;
	let scene = oa::render::evaluate_usd_layer(&layer, &path)?
		.scene()
		.clone();
	let root = scene.nodes.first().expect("stage container node");
	assert_eq!(root.name, "hinge");
	assert_eq!(scene.stage_root, Some(root.id));
	let cube = scene.nodes.iter().find(|n| n.name == "Cube").unwrap();
	assert_eq!(cube.parent, root.id);
	Ok(())
}

/// The `oa:` material attribute block must round-trip every `SurfaceMaterial`
/// (and every `Material` variant) 1:1 — the `UsdPreviewSurface` emitted beside
/// it is only a DCC-interop approximation and cannot express most fields.
#[test]
fn usda_oa_material_block_round_trips_full_surface_material() -> Result<()> {
	use oa::{
		Transform,
		render::{
			FlatColorMaterial, MaterialId, MeshData, MeshVertex, Scene, SceneAnimation, SceneMaterial,
			SceneMesh, SceneMeshId, SceneNode, SceneNodeId, SurfaceMaterial, UnlitMaterial,
			export_usda_string,
		},
		vlm::{Vec2, Vec3, Vec4},
	};

	let mesh = SceneMesh {
		id: SceneMeshId(1),
		name: "tri".into(),
		data: MeshData {
			vertices: vec![
				MeshVertex {
					position: Vec3::default(),
					normal: Vec3 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
					},
					uv: Vec2::default(),
					color: Vec4::default(),
				};
				3
			],
			indices: vec![0, 1, 2],
			..Default::default()
		},
	};
	// Every SurfaceMaterial field pushed off-default so a dropped or
	// mistranslated attribute fails the equality assert.
	let rich = SurfaceMaterial {
		base_color: [0.2, 0.4, 0.9],
		metalness: 0.65,
		roughness: 0.31,
		diffuse_roughness: 0.7,
		normal_scale: 1.8,
		specular_ior: 1.62,
		specular_anisotropy: 0.55,
		specular_anisotropy_rotation: 0.9,
		specular_color: [0.9, 0.6, 0.3],
		transmission_weight: 0.72,
		transmission_thickness: 0.4,
		transmission_color: [0.95, 0.8, 0.6],
		transmission_depth: 2.5,
		emission_color: [0.1, 0.8, 0.3],
		emission_scale: 4.0,
		coat_weight: 0.85,
		coat_roughness: 0.12,
		coat_ior: 1.9,
		coat_color: [0.7, 0.85, 1.0],
		sheen_weight: 0.6,
		sheen_color: [1.0, 0.5, 0.5],
		sheen_roughness: 0.45,
		subsurface_weight: 0.33,
		subsurface_color: [0.9, 0.4, 0.3],
		subsurface_radius: [1.5, 0.8, 0.4],
		opacity: 0.75,
		alpha_mode: AlphaMode::AlphaTest,
		alpha_cutoff: 0.35,
		unlit: true,
		uv_scale: [2.0, 0.5],
		uv_rotation: 0.7,
		uv_offset: [0.25, -0.5],
		..Default::default()
	};
	let scene = Scene {
		stage_root: None,
		texture_paths: Vec::new(),
		default_camera: None,
		meshes: vec![mesh],
		materials: vec![
			SceneMaterial {
				id: MaterialId(1),
				name: "Rich Surface".into(),
				data: Material::Surface(rich.clone()),
			},
			SceneMaterial {
				id: MaterialId(2),
				name: "Unlit Screen".into(),
				data: Material::Unlit(UnlitMaterial {
					tint: Color {
						r: 0.3,
						g: 0.6,
						b: 0.9,
						a: 0.5,
					},
					uv_scale: [3.0, 3.0],
					uv_offset: [0.1, 0.2],
					alpha_mode: AlphaMode::Blend,
					..Default::default()
				}),
			},
			SceneMaterial {
				id: MaterialId(3),
				name: "Debug Flat".into(),
				data: Material::FlatColor(FlatColorMaterial {
					color: Color {
						r: 1.0,
						g: 0.2,
						b: 0.2,
						a: 1.0,
					},
					opacity: 0.4,
				}),
			},
		],
		nodes: vec![
			SceneNode {
				id: SceneNodeId(1),
				name: "a".into(),
				parent: SceneNodeId(0),
				mesh: SceneMeshId(1),
				material: Some(MaterialId(1)),
				local_transform: Transform::new(),
				visible: true,
			},
			SceneNode {
				id: SceneNodeId(2),
				name: "b".into(),
				parent: SceneNodeId(0),
				mesh: SceneMeshId(1),
				material: Some(MaterialId(2)),
				local_transform: Transform::new(),
				visible: true,
			},
			SceneNode {
				id: SceneNodeId(3),
				name: "c".into(),
				parent: SceneNodeId(0),
				mesh: SceneMeshId(1),
				material: Some(MaterialId(3)),
				local_transform: Transform::new(),
				visible: true,
			},
		],
		cameras: Vec::new(),
		lights: Vec::new(),
	};

	let usda = export_usda_string(&scene, &SceneAnimation::default(), None)?;
	assert!(usda.contains("oa:materialKind"), "{usda}");
	assert!(usda.contains("oa:subsurfaceRadius"), "{usda}");

	let back = decode_usda(usda.as_bytes())?;
	for src in &scene.materials {
		let re = back
			.scene()
			.materials
			.iter()
			.find(|m| m.name == src.name)
			.unwrap_or_else(|| panic!("material '{}' lost on reimport", src.name));
		match (&src.data, &re.data) {
			(Material::Surface(a), Material::Surface(b)) => {
				assert_eq!(b, a, "SurfaceMaterial '{}' changed on reimport", src.name);
			}
			(Material::Unlit(a), Material::Unlit(b)) => {
				assert_eq!(b.tint, a.tint, "unlit tint drifted on reimport");
				assert_eq!(b.uv_scale, a.uv_scale);
				assert_eq!(b.uv_offset, a.uv_offset);
				assert_eq!(b.alpha_mode, a.alpha_mode);
			}
			(Material::FlatColor(a), Material::FlatColor(b)) => {
				assert_eq!(b, a, "FlatColorMaterial '{}' changed on reimport", src.name);
			}
			(a, b) => panic!(
				"material '{}' changed kind on reimport: {a:?} -> {b:?}",
				src.name
			),
		}
	}
	Ok(())
}

/// pxr interop: an exported scene's `.usda` and `.usdc` must both load and
/// dump through the reference `usdcat` tool (skipped when OpenUSD tools are
/// not installed).
#[test]
fn usd_export_stage_loads_in_pxr_usdcat() -> Result<()> {
	use oa::{
		Transform,
		render::{
			MaterialId, MeshData, MeshVertex, Scene, SceneAnimation, SceneMaterial, SceneMesh,
			SceneMeshId, SceneNode, SceneNodeId, SurfaceMaterial, export_usd_file,
		},
		vlm::{Vec2, Vec3, Vec4},
	};
	use std::process::Command;

	if Command::new("usdcat").arg("--help").output().is_err() {
		return Ok(());
	}

	let mesh = SceneMesh {
		id: SceneMeshId(1),
		name: "quad".into(),
		data: MeshData {
			vertices: vec![
				MeshVertex {
					position: Vec3 {
						x: -1.0,
						y: 0.0,
						z: -1.0,
					},
					normal: Vec3 {
						x: 0.0,
						y: 1.0,
						z: 0.0,
					},
					uv: Vec2::default(),
					color: Vec4::default(),
				};
				4
			],
			indices: vec![0, 1, 2, 0, 2, 3],
			..Default::default()
		},
	};
	let scene = Scene {
		stage_root: None,
		texture_paths: Vec::new(),
		default_camera: None,
		meshes: vec![mesh],
		materials: vec![SceneMaterial {
			id: MaterialId(1),
			name: "Ground".into(),
			data: Material::Surface(SurfaceMaterial {
				base_color: [0.4, 0.5, 0.3],
				roughness: 0.8,
				..Default::default()
			}),
		}],
		nodes: vec![
			SceneNode {
				id: SceneNodeId(1),
				name: "ground".into(),
				parent: SceneNodeId(0),
				mesh: SceneMeshId(1),
				material: Some(MaterialId(1)),
				local_transform: Transform::new(),
				visible: true,
			},
			SceneNode {
				id: SceneNodeId(2),
				name: "child".into(),
				parent: SceneNodeId(1),
				mesh: SceneMeshId(0),
				material: None,
				local_transform: {
					let mut t = Transform::new();
					t.set_position(Vec3 {
						x: 1.0,
						y: 2.0,
						z: 3.0,
					});
					t
				},
				visible: true,
			},
		],
		cameras: Vec::new(),
		lights: Vec::new(),
	};

	let dir = tempfile::tempdir().expect("tempdir");
	for ext in ["usda", "usdc", "usdz"] {
		let path = dir.path().join(format!("export.{ext}"));
		export_usd_file(&path, &scene, &SceneAnimation::default(), None, None, None)?;
		let out = Command::new("usdcat")
			.arg(&path)
			.output()
			.expect("spawn usdcat");
		let stderr = String::from_utf8_lossy(&out.stderr);
		assert!(
			out.status.success() && stderr.trim().is_empty(),
			"usdcat rejected exported {ext}: {stderr}"
		);
		let stdout = String::from_utf8_lossy(&out.stdout);
		assert!(stdout.contains("def"), "empty usdcat dump for {ext}");
		// Our own reader must also accept the binary round-trip.
		load_usd(&path)?;
	}
	Ok(())
}

/// Variant selection: the chosen variant's children graft onto the prim;
/// alternates are dropped from the composed layer.
#[test]
fn usd_compose_selects_variant_content() -> Result<()> {
	let usda = r#"#usda 1.0
def "Model" (
    variants = {
        string lod = "low"
    }
    variantSets = ["lod"]
)
{
    variantSet "lod" = {
        "high" {
            def Mesh "m"
            {
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                point3f[] points = [(-9, -9, 0), (9, -9, 0), (0, 9, 0)]
            }
        }
        "low" {
            def Mesh "m"
            {
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                point3f[] points = [(-1, -1, 0), (1, -1, 0), (0, 1, 0)]
            }
        }
    }
}
"#;
	let asset = decode_usda(usda.as_bytes())?;
	let mesh = &asset.scene().meshes[0].data;
	// "low" selected: bounds span ±1, not the "high" variant's ±9.
	let xs: Vec<f32> = mesh.vertices.iter().map(|v| v.position.x).collect();
	assert!(xs.iter().all(|x| x.abs() <= 1.0), "{xs:?}");
	Ok(())
}

/// Without a selection, the first listed variant wins — same as pxr's
/// fallback when `variants` metadata is absent.
#[test]
fn usd_compose_defaults_to_first_variant() -> Result<()> {
	let usda = r#"#usda 1.0
def "Model" (
    variantSets = ["lod"]
)
{
    variantSet "lod" = {
        "high" {
            def Mesh "m"
            {
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                point3f[] points = [(-9, -9, 0), (9, -9, 0), (0, 9, 0)]
            }
        }
        "low" {
            def Mesh "m"
            {
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                point3f[] points = [(-1, -1, 0), (1, -1, 0), (0, 1, 0)]
            }
        }
    }
}
"#;
	let asset = decode_usda(usda.as_bytes())?;
	let xs: Vec<f32> = asset.scene().meshes[0]
		.data
		.vertices
		.iter()
		.map(|v| v.position.x)
		.collect();
	assert!(xs.iter().any(|x| x.abs() > 2.0), "{xs:?}");
	Ok(())
}

/// Internal reference (`references = </Other>`) grafts the target prim's
/// subtree under the referencing prim.
#[test]
fn usd_compose_grafts_internal_reference() -> Result<()> {
	let usda = r#"#usda 1.0
def "Root"
{
    def "Placed" (
        prepend references = </Root/Source>
    )
    {
    }

    def "Source"
    {
        def Mesh "m"
        {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (2, 0, 0), (0, 2, 0)]
        }
    }
}
"#;
	let asset = decode_usda(usda.as_bytes())?;
	// Two mesh-bearing prims must appear: /Root/Source/m and the grafted
	// /Root/Placed/m.
	let mesh_nodes = asset.scene().nodes.iter().filter(|n| n.mesh.0 != 0).count();
	assert!(
		mesh_nodes >= 2,
		"expected grafted + source meshes: {mesh_nodes}"
	);
	Ok(())
}

/// File arcs: `subLayers` merge a base layer and `references` graft a
/// separate file's prim — the composed scene contains both layers' meshes.
#[test]
fn usd_compose_pulls_sublayers_and_file_references() -> Result<()> {
	let dir = tempfile::tempdir().expect("tempdir");
	let base_path = dir.path().join("base.usda");
	std::fs::write(
		&base_path,
		r#"#usda 1.0
def "Base"
{
    def Mesh "floor"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (4, 0, 0), (0, 4, 0)]
    }
}
"#,
	)
	.expect("write base");
	let prop_path = dir.path().join("prop.usda");
	std::fs::write(
		&prop_path,
		r#"#usda 1.0
(
    defaultPrim = "Chair"
)
def "Chair"
{
    def Mesh "seat"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    }
}
"#,
	)
	.expect("write prop");
	let root_path = dir.path().join("root.usda");
	std::fs::write(
		&root_path,
		r#"#usda 1.0
(
    subLayers = [
        @./base.usda@
    ]
)
def "Stage"
{
    def "PlacedChair" (
        prepend references = @./prop.usda@</Chair>
    )
    {
    }
}
"#,
	)
	.expect("write root");
	let asset = load_usd(&root_path)?;
	let mesh_nodes = asset.scene().nodes.iter().filter(|n| n.mesh.0 != 0).count();
	// /Base/floor (sublayer) + /Stage/PlacedChair/seat (reference graft).
	assert_eq!(mesh_nodes, 2, "sublayer + reference content missing");
	Ok(())
}

/// Composition cycles error out instead of recursing forever.
#[test]
fn usd_compose_rejects_reference_cycles() -> Result<()> {
	let dir = tempfile::tempdir().expect("tempdir");
	for name in ["a.usda", "b.usda"] {
		let other = if name == "a.usda" { "b.usda" } else { "a.usda" };
		std::fs::write(
			dir.path().join(name),
			format!(
				r#"#usda 1.0
def "Root"
{{
    def "P" (
        prepend references = @./{other}@</Root/P>
    )
    {{
    }}
}}
"#
			),
		)
		.expect("write layer");
	}
	assert!(load_usd(dir.path().join("a.usda")).is_err());
	Ok(())
}

/// pxr parity: our composed prim tree matches `usdcat -f` flattening of the
/// same multi-arc stage (sublayer + file reference + variant selection).
#[test]
fn usd_compose_matches_pxr_flattened_stage() -> Result<()> {
	use std::process::Command;
	if Command::new("usdcat").arg("--help").output().is_err() {
		return Ok(());
	}
	let dir = tempfile::tempdir().expect("tempdir");
	std::fs::write(
		dir.path().join("base.usda"),
		r#"#usda 1.0
def "Base"
{
    def Mesh "floor"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (4, 0, 0), (0, 4, 0)]
    }
}
"#,
	)
	.expect("write base");
	std::fs::write(
		dir.path().join("prop.usda"),
		r#"#usda 1.0
(
    defaultPrim = "Chair"
)
def "Chair"
{
    def Mesh "seat"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    }
}
"#,
	)
	.expect("write prop");
	let root_path = dir.path().join("root.usda");
	std::fs::write(
		&root_path,
		r#"#usda 1.0
(
    subLayers = [
        @./base.usda@
    ]
)
def "Stage"
{
    def "PlacedChair" (
        prepend references = @./prop.usda@</Chair>
    )
    {
    }

    def "VariantModel" (
        variants = {
            string lod = "low"
        }
        variantSets = ["lod"]
    )
    {
        variantSet "lod" = {
            "high" {
                def Mesh "hm"
                {
                    int[] faceVertexCounts = [3]
                    int[] faceVertexIndices = [0, 1, 2]
                    point3f[] points = [(0, 0, 0), (9, 0, 0), (0, 9, 0)]
                }
            }
            "low" {
                def Mesh "lm"
                {
                    int[] faceVertexCounts = [3]
                    int[] faceVertexIndices = [0, 1, 2]
                    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
                }
            }
        }
    }
}
"#,
	)
	.expect("write root");

	// pxr flattened prim names.
	let out = Command::new("usdcat")
		.arg("-f")
		.arg(&root_path)
		.output()
		.expect("spawn usdcat");
	let flat = String::from_utf8_lossy(&out.stdout);
	assert!(
		out.status.success(),
		"usdcat -f failed: {}",
		String::from_utf8_lossy(&out.stderr)
	);
	let pxr_prims: std::collections::BTreeSet<String> = flat
		.lines()
		.filter_map(|l| {
			let l = l.trim();
			l.strip_prefix("def ")
				.and_then(|r| r.rsplit('"').nth(1).map(str::to_owned))
		})
		.collect();

	// Our composed scene: mesh-bearing node names should equal pxr's mesh
	// prim names (the evaluator names nodes from prim paths).
	let asset = load_usd(&root_path)?;
	let our_meshes: std::collections::BTreeSet<String> = asset
		.scene()
		.nodes
		.iter()
		.filter(|n| n.mesh.0 != 0)
		.map(|n| n.name.clone())
		.collect();
	let pxr_meshes: std::collections::BTreeSet<String> = pxr_prims
		.iter()
		.filter(|p| flat.contains(&format!("def Mesh \"{p}\"")))
		.cloned()
		.collect();
	assert_eq!(
		our_meshes, pxr_meshes,
		"composed prim set diverges from pxr"
	);
	Ok(())
}

/// `PointInstancer`: prototype children are templates, not scene children —
/// each `protoIndices` entry produces one instance node carrying the
/// per-instance TRS, and the prototype's own root xform is dropped.
#[test]
fn usd_point_instancer_expands_instances() -> Result<()> {
	let usda = r#"#usda 1.0
def "Forest"
{
    def PointInstancer "Trees"
    {
        rel prototypes = [</Forest/Trees/Proto>]
        int[] protoIndices = [0, 0, 0]
        point3f[] positions = [(0, 0, 0), (5, 0, 0), (0, 0, 7)]
        half3[] scales = [(1, 1, 1), (2, 2, 2), (1, 1, 1)]
        int[] invisibleIds = [2]

        def "Proto"
        {
            double3 xformOp:translate = (9, 9, 9)
            uniform token[] xformOpOrder = ["xformOp:translate"]

            def Mesh "Trunk"
            {
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
            }
        }
    }
}
"#;
	let asset = decode_usda(usda.as_bytes())?;
	let nodes = &asset.scene().nodes;
	let by_name = |name: &str| nodes.iter().filter(|n| n.name == name).count();
	let parent_name = |n: &oa::render::SceneNode| {
		nodes
			.iter()
			.find(|p| p.id == n.parent)
			.map_or("", |p| p.name.as_str())
	};

	// Two visible instances (index 2 is in invisibleIds).
	let inst0 = nodes
		.iter()
		.find(|n| n.name == "Trees / 0")
		.expect("instance 0 node");
	let inst1 = nodes
		.iter()
		.find(|n| n.name == "Trees / 1")
		.expect("instance 1 node");
	assert_eq!(by_name("Trees / 2"), 0, "invisible instance materialized");
	assert_eq!(parent_name(inst0), "Trees");
	assert_eq!(inst0.local_transform.position(), Vec3::default());
	assert_eq!(inst1.local_transform.position().x, 5.0);
	assert_eq!(inst1.local_transform.scale().x, 2.0);

	// Prototype is not drawn as a direct child of the instancer — only the
	// two template copies under the instance nodes carry the mesh.
	let trunk_nodes: Vec<_> = nodes.iter().filter(|n| n.name == "Trunk").collect();
	assert_eq!(trunk_nodes.len(), 2, "expected one mesh node per instance");
	assert!(
		nodes
			.iter()
			.filter(|n| n.name == "Proto")
			.all(|n| parent_name(n) != "Trees"),
		"prototype rendered as a direct instancer child"
	);
	for n in trunk_nodes {
		assert_ne!(n.mesh.0, 0);
		let proto = nodes.iter().find(|p| p.id == n.parent).expect("proto node");
		assert_eq!(proto.name, "Proto");
		// Prototype root xform (9,9,9) must be suppressed — the instance
		// transform fully replaces it, so Proto's local stays identity.
		assert_eq!(proto.local_transform.position(), Vec3::default());
	}
	Ok(())
}

/// pxr evaluator parity: `purpose = guide` prims keep transforms but do not
/// draw; `visibility = "invisible"` inherits down the namespace; `class`
/// specifiers are abstract and never materialize scene nodes.
#[test]
fn usd_evaluator_honors_purpose_visibility_and_class() -> Result<()> {
	let usda = r#"#usda 1.0
def "Root"
{
    def Mesh "GuideMesh"
    {
        token purpose = "guide"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    }

    def "HiddenGroup"
    {
        token visibility = "invisible"

        def Mesh "HiddenMesh"
        {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        }
    }

    class "Template"
    {
        def Mesh "TemplateMesh"
        {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        }
    }
}
"#;
	let asset = decode_usda(usda.as_bytes())?;
	let nodes = &asset.scene().nodes;
	let guide = nodes
		.iter()
		.find(|n| n.name == "GuideMesh")
		.expect("guide node");
	assert_eq!(guide.mesh.0, 0, "guide purpose drew a mesh");
	let hidden = nodes
		.iter()
		.find(|n| n.name == "HiddenMesh")
		.expect("hidden mesh node");
	assert!(!hidden.visible, "inherited visibility did not reach child");
	assert!(
		nodes
			.iter()
			.all(|n| n.name != "Template" && n.name != "TemplateMesh"),
		"class prim subtree materialized"
	);
	Ok(())
}

/// UsdGeom `Camera` and UsdLux `DistantLight`/`DomeLight` prims populate
/// `Scene::cameras`/`Scene::lights`, anchored to their transform nodes.
#[test]
fn usd_camera_and_lights_populate_scene_records() -> Result<()> {
	let usda = r#"#usda 1.0
def "Studio"
{
    def Camera "HeroCam"
    {
        float focalLength = 35
        float horizontalAperture = 36
        float verticalAperture = 24
        float2 clippingRange = (0.5, 500)
        double3 xformOp:translate = (0, 2, 10)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def DistantLight "Sun"
    {
        color3f inputs:color = (1, 0.95, 0.8)
        float inputs:intensity = 2.5
    }

    def DomeLight "Sky"
    {
        color3f inputs:color = (0.8, 0.9, 1)
        float inputs:intensity = 1.5
        asset texture:file = @./env/sky.exr@
    }

    def SphereLight "Lamp"
    {
        color3f inputs:color = (1, 0.6, 0.3)
        float inputs:intensity = 300
    }

    def SpotLight "Key"
    {
        float inputs:intensity = 800
        float inputs:shaping:cone:angle = 30
        float inputs:shaping:cone:softness = 0.5
    }
}
"#;
	let asset = decode_usda(usda.as_bytes())?;
	let scene = asset.scene();

	let cam = scene.cameras.first().expect("camera record");
	assert_eq!(cam.name, "HeroCam");
	assert_eq!(cam.projection, oa::render::SceneProjection::Perspective);
	assert_eq!(cam.focal_length_mm, 35.0);
	assert_eq!(cam.sensor_width_mm, 36.0);
	assert_eq!(cam.sensor_height_mm, 24.0);
	assert_eq!(cam.clip_near, 0.5);
	assert_eq!(cam.clip_far, 500.0);
	let cam_node = scene
		.nodes
		.iter()
		.find(|n| n.id == cam.node)
		.expect("cam node");
	assert_eq!(cam_node.name, "HeroCam");
	assert_eq!(cam_node.local_transform.position().z, 10.0);

	assert_eq!(scene.lights.len(), 4);
	match &scene.lights[0] {
		oa::render::SceneLight::Distant {
			name,
			color,
			intensity,
			node,
		} => {
			assert_eq!(name, "Sun");
			assert_eq!(intensity, &2500.0);
			assert!((color[0] - 1.0).abs() < 1e-6);
			assert!(scene.nodes.iter().any(|n| n.id == *node && n.name == "Sun"));
		}
		other => panic!("expected Distant, got {other:?}"),
	}
	match &scene.lights[1] {
		oa::render::SceneLight::Dome {
			name,
			texture,
			intensity,
			..
		} => {
			assert_eq!(name, "Sky");
			assert_eq!(intensity, &1.5);
			assert_eq!(texture.as_deref(), Some("./env/sky.exr"));
		}
		other => panic!("expected Dome, got {other:?}"),
	}
	match &scene.lights[2] {
		oa::render::SceneLight::Point {
			name,
			intensity,
			radius,
			..
		} => {
			assert_eq!(name, "Lamp");
			assert_eq!(intensity, &300.0);
			assert_eq!(radius, &0.0);
		}
		other => panic!("expected Point, got {other:?}"),
	}
	match &scene.lights[3] {
		oa::render::SceneLight::Spot {
			name,
			intensity,
			cone_inner_rad,
			cone_outer_rad,
			..
		} => {
			assert_eq!(name, "Key");
			assert_eq!(intensity, &800.0);
			assert!((cone_outer_rad - 30_f32.to_radians()).abs() < 1.0e-5);
			// inner = outer × (1 − softness) = 30° × 0.5
			assert!((cone_inner_rad - 15_f32.to_radians()).abs() < 1.0e-5);
		}
		other => panic!("expected Spot, got {other:?}"),
	}
	Ok(())
}

/// Camera/light records round-trip through export: typed prims re-emit
/// and re-decode with matching parameters.
#[test]
fn usd_camera_and_lights_round_trip_through_export() -> Result<()> {
	use oa::{
		Transform,
		render::{Scene, SceneAnimation, SceneMeshId, SceneNode, SceneNodeId, export_usda_string},
	};
	let mut scene = Scene::default();
	let cam_node_id = SceneNodeId(1);
	let sun_node_id = SceneNodeId(2);
	let sky_node_id = SceneNodeId(3);
	let lamp_node_id = SceneNodeId(4);
	let key_node_id = SceneNodeId(5);
	for (id, name) in [
		(cam_node_id, "HeroCam"),
		(sun_node_id, "Sun"),
		(sky_node_id, "Sky"),
		(lamp_node_id, "Lamp"),
		(key_node_id, "Key"),
	] {
		scene.nodes.push(SceneNode {
			id,
			name: name.to_owned(),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(0),
			material: None,
			local_transform: Transform::new(),
			visible: true,
		});
	}
	scene.cameras.push(oa::render::SceneCamera {
		node: cam_node_id,
		name: "HeroCam".to_owned(),
		projection: oa::render::SceneProjection::Orthographic,
		focal_length_mm: 24.0,
		sensor_width_mm: 36.0,
		sensor_height_mm: 18.0,
		clip_near: 0.1,
		clip_far: 250.0,
	});
	scene.lights.push(oa::render::SceneLight::Distant {
		node: sun_node_id,
		name: "Sun".to_owned(),
		color: [1.0, 0.9, 0.75],
		intensity: 3.0,
	});
	scene.lights.push(oa::render::SceneLight::Dome {
		node: sky_node_id,
		name: "Sky".to_owned(),
		color: [0.7, 0.8, 1.0],
		intensity: 1.2,
		texture: Some("./env/sky.exr".to_owned()),
	});
	scene.lights.push(oa::render::SceneLight::Point {
		node: lamp_node_id,
		name: "Lamp".to_owned(),
		color: [1.0, 0.6, 0.3],
		intensity: 300.0,
		radius: 2.5,
	});
	scene.lights.push(oa::render::SceneLight::Spot {
		node: key_node_id,
		name: "Key".to_owned(),
		color: [1.0, 1.0, 0.9],
		intensity: 800.0,
		radius: 0.0,
		cone_inner_rad: 15_f32.to_radians(),
		cone_outer_rad: 30_f32.to_radians(),
	});

	let usda = export_usda_string(&scene, &SceneAnimation::default(), None)?;
	assert!(usda.contains("def Camera \"HeroCam\""));
	assert!(usda.contains("def DistantLight \"Sun\""));
	assert!(usda.contains("def DomeLight \"Sky\""));
	assert!(usda.contains("def SphereLight \"Lamp\""));
	assert!(usda.contains("def SpotLight \"Key\""));
	assert!(usda.contains("inputs:shaping:cone:angle"));

	let back = decode_usda(usda.as_bytes())?;
	let cam = back.scene().cameras.first().expect("camera record");
	assert_eq!(cam.projection, oa::render::SceneProjection::Orthographic);
	assert_eq!(cam.focal_length_mm, 24.0);
	assert_eq!(cam.clip_far, 250.0);
	assert_eq!(back.scene().lights.len(), 4);
	match &back.scene().lights[1] {
		oa::render::SceneLight::Dome {
			texture, intensity, ..
		} => {
			assert_eq!(texture.as_deref(), Some("./env/sky.exr"));
			assert_eq!(intensity, &1.2);
		}
		other => panic!("expected Dome, got {other:?}"),
	}
	match &back.scene().lights[2] {
		oa::render::SceneLight::Point { intensity, .. } => {
			assert_eq!(intensity, &300.0);
		}
		other => panic!("expected Point, got {other:?}"),
	}
	match &back.scene().lights[3] {
		oa::render::SceneLight::Spot {
			intensity,
			cone_inner_rad,
			cone_outer_rad,
			..
		} => {
			assert_eq!(intensity, &800.0);
			assert!((cone_outer_rad - 30_f32.to_radians()).abs() < 1.0e-5);
			assert!((cone_inner_rad - 15_f32.to_radians()).abs() < 1.0e-4);
		}
		other => panic!("expected Spot, got {other:?}"),
	}
	Ok(())
}

/// `load_usd` resolves `DomeLight` texture paths against the layer directory
/// (absolute output for the viewer environment loader); byte decoders keep
/// the authored relative path.
#[test]
fn usd_load_resolves_dome_texture_to_layer_relative_path() -> Result<()> {
	let dir = tempfile::tempdir().expect("tempdir");
	std::fs::create_dir_all(dir.path().join("env")).expect("env dir");
	std::fs::write(dir.path().join("env/sky.exr"), b"placeholder").expect("exr");
	let path = dir.path().join("dome.usda");
	std::fs::write(
		&path,
		r#"#usda 1.0
def "Studio"
{
    def DomeLight "Sky"
    {
        asset inputs:texture:file = @./env/sky.exr@
        float inputs:intensity = 1.5
    }
}
"#,
	)
	.expect("write usda");

	let asset = load_usd(&path)?;
	let oa::render::SceneLight::Dome { texture, .. } =
		asset.scene().lights.first().expect("dome light")
	else {
		panic!("expected Dome light");
	};
	let resolved = texture.as_deref().expect("texture path");
	assert!(
		std::path::Path::new(resolved).is_absolute(),
		"texture must resolve to an absolute path, got {resolved}"
	);
	assert!(resolved.ends_with("env/sky.exr"));

	// A texture pointing outside the layer directory is left unresolved.
	std::fs::write(
		&path,
		r#"#usda 1.0
def "Studio"
{
    def DomeLight "Sky"
    {
        asset inputs:texture:file = @../escape.exr@
    }
}
"#,
	)
	.expect("write usda");
	let asset = load_usd(&path)?;
	let oa::render::SceneLight::Dome { texture, .. } =
		asset.scene().lights.first().expect("dome light")
	else {
		panic!("expected Dome light");
	};
	assert_eq!(texture.as_deref(), Some("../escape.exr"));
	Ok(())
}

/// `decode_usdz` extracts a package-embedded `DomeLight` texture to a
/// stable cache path the viewer environment loader can open.
#[test]
fn usdz_dome_texture_extracts_to_cache_path() -> Result<()> {
	let usda = r#"#usda 1.0
def "Studio"
{
    def DomeLight "Sky"
    {
        asset inputs:texture:file = @env/sky.exr@
        float inputs:intensity = 1.0
    }
}
"#;
	let usdz = oa::usd::write_usdz(&[
		("scene.usda".to_owned(), usda.as_bytes().to_vec()),
		("env/sky.exr".to_owned(), b"oa-dome-fixture".to_vec()),
	])?;
	let asset = decode_usdz(&usdz)?;
	let oa::render::SceneLight::Dome { texture, .. } =
		asset.scene().lights.first().expect("dome light")
	else {
		panic!("expected Dome light");
	};
	let resolved = texture.as_deref().expect("extracted texture path");
	let extracted = std::path::Path::new(resolved);
	assert!(
		extracted.is_absolute(),
		"extraction must be absolute: {resolved}"
	);
	assert_eq!(
		std::fs::read(extracted).expect("extracted bytes"),
		b"oa-dome-fixture"
	);
	Ok(())
}

/// `UsdGeom Points` CPU-expands to octahedron marker triangles: six
/// vertices, eight triangles per point, honoring `widths` and
/// `primvars:displayColor`.
#[test]
fn usd_points_expand_to_marker_meshes() -> Result<()> {
	let usda = r#"#usda 1.0
def Points "Cloud"
{
    point3f[] points = [(0, 0, 0), (10, 0, 0)]
    float[] widths = [2.0, 4.0]
    color3f[] primvars:displayColor = [(1, 0, 0), (0, 1, 0)]
}
"#;
	let asset = decode_usda(usda.as_bytes())?;
	let scene = asset.scene();
	assert_eq!(scene.meshes.len(), 1);
	let mesh = &scene.meshes[0].data;
	assert_eq!(mesh.vertices.len(), 12, "two octahedron markers");
	assert_eq!(mesh.indices.len(), 48);
	// Width 2 → radius 1: first marker spans x in [-1, 1].
	let x_min = mesh
		.vertices
		.iter()
		.take(6)
		.map(|v| v.position.x)
		.fold(f32::INFINITY, f32::min);
	let x_max = mesh
		.vertices
		.iter()
		.take(6)
		.map(|v| v.position.x)
		.fold(f32::NEG_INFINITY, f32::max);
	assert_eq!((x_min, x_max), (-1.0, 1.0));
	// Second marker centered at x=10 with radius 2.
	let x_min = mesh
		.vertices
		.iter()
		.skip(6)
		.map(|v| v.position.x)
		.fold(f32::INFINITY, f32::min);
	let x_max = mesh
		.vertices
		.iter()
		.skip(6)
		.map(|v| v.position.x)
		.fold(f32::NEG_INFINITY, f32::max);
	assert_eq!((x_min, x_max), (8.0, 12.0));
	assert_eq!(mesh.vertices[0].color.x, 1.0, "displayColor applied");
	assert_eq!(mesh.vertices[6].color.y, 1.0, "displayColor applied");
	let node = scene
		.nodes
		.iter()
		.find(|n| n.name == "Cloud")
		.expect("points node");
	assert_eq!(node.mesh, scene.meshes[0].id);
	Ok(())
}

/// `UsdGeom BasisCurves` CPU-expands to ribbon strips: linear curves emit
/// two vertices per control point; cubic bezier curves subdivide each
/// 4-point span; authored `normals` orient the ribbon.
#[test]
fn usd_basis_curves_expand_to_ribbons() -> Result<()> {
	let usda = r#"#usda 1.0
def BasisCurves "Wires"
{
    int[] curveVertexCounts = [3]
    point3f[] points = [(0, 0, 0), (10, 0, 0), (10, 10, 0)]
    float[] widths = [1.0, 1.0, 1.0]
    normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1)]
    uniform token type = "linear"
}
def BasisCurves "Arc"
{
    int[] curveVertexCounts = [4]
    point3f[] points = [(0, 0, 5), (0, 0, 6), (0, 1, 7), (1, 1, 7)]
    float[] widths = [0.5]
    uniform token type = "cubic"
    uniform token basis = "bezier"
}
"#;
	let asset = decode_usda(usda.as_bytes())?;
	let scene = asset.scene();
	assert_eq!(scene.meshes.len(), 2);
	// Linear: 3 stations → 6 verts, 2 segments → 12 indices.
	let wires = &scene.meshes[0].data;
	assert_eq!(wires.vertices.len(), 6);
	assert_eq!(wires.indices.len(), 12);
	// Authored normals (0,0,1) orient the ribbon; tangent at station 0 is
	// +X, so the strip spreads in Y: positions vary only in ±Y around the
	// control points.
	for v in &wires.vertices {
		assert_eq!(v.normal.z, 1.0);
	}
	let spread_y = wires
		.vertices
		.iter()
		.take(2)
		.map(|v| v.position.y)
		.fold(0.0_f32, |a, b| a.max(b.abs()));
	assert_eq!(spread_y, 0.5, "half-width ribbon spread");
	// Cubic bezier: 4 ctrl → 1 span → 8 subdiv + 1 = 9 stations → 18 verts.
	let arc = &scene.meshes[1].data;
	assert_eq!(arc.vertices.len(), 18);
	assert_eq!(arc.indices.len(), 8 * 6);
	// Constant width 0.5 → half-width 0.25 spread perpendicular to travel.
	Ok(())
}

/// `RenderSettings.camera` names the authored default view; render-metadata
/// prims never materialize scene nodes; export round-trips the binding.
#[test]
fn usd_render_settings_select_default_camera() -> Result<()> {
	use oa::render::export_usda_string;

	let usda = r#"#usda 1.0
def Camera "Wide"
{
    float focalLength = 24
}
def Camera "Hero"
{
    float focalLength = 85
}
def Scope "Render"
{
    def RenderSettings "RenderSettings"
    {
        rel camera = </Hero>
        int2 resolution = (1920, 1080)
    }
    def RenderProduct "Product"
    {
        token productName = "beauty.exr"
    }
}
"#;
	let asset = decode_usda(usda.as_bytes())?;
	let scene = asset.scene();
	assert_eq!(scene.cameras.len(), 2);
	assert_eq!(
		scene.default_camera,
		Some(1),
		"RenderSettings.camera must select /Hero"
	);
	assert!(
		scene.nodes.iter().all(|n| !n.name.contains("Render")),
		"render-metadata prims must not create nodes: {:?}",
		scene
			.nodes
			.iter()
			.map(|n| n.name.as_str())
			.collect::<Vec<_>>()
	);

	// Round-trip: the exported layer re-emits RenderSettings bound to the
	// camera prim path and decode restores default_camera.
	let usda_out = export_usda_string(asset.scene(), asset.animation(), None)?;
	assert!(
		usda_out.contains("def RenderSettings"),
		"export must emit RenderSettings:\n{usda_out}"
	);
	assert!(
		usda_out.contains("rel camera") && usda_out.contains("/World/Hero"),
		"export must bind the Hero camera path:\n{usda_out}"
	);
	let asset2 = decode_usda(usda_out.as_bytes())?;
	assert_eq!(
		asset2.scene().default_camera,
		Some(1),
		"default_camera must survive export→decode"
	);
	Ok(())
}

#[test]
fn usdz_separate_roughness_metallic_occlusion_bind_to_surface_material() -> Result<()> {
	let usda = r#"#usda 1.0
(
    defaultPrim = "Snow"
)
def Xform "Snow"
{
    def Scope "Materials"
    {
        def Material "SnowMat"
        {
            token outputs:surface.connect = </Snow/Materials/SnowMat/pbr_shader.outputs:surface>
            def Shader "pbr_shader"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </Snow/Materials/SnowMat/tex_base.outputs:rgb>
                float inputs:metallic.connect = </Snow/Materials/SnowMat/tex_metallic.outputs:r>
                float inputs:roughness.connect = </Snow/Materials/SnowMat/tex_roughness.outputs:r>
                float inputs:occlusion.connect = </Snow/Materials/SnowMat/tex_occlusion.outputs:r>
                normal3f inputs:normal.connect = </Snow/Materials/SnowMat/tex_normal.outputs:rgb>
                token outputs:surface
            }
            def Shader "tex_base"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @0/albedo.png@
                color3f outputs:rgb
            }
            def Shader "tex_metallic"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @0/orm_metal.png@
                float outputs:r
            }
            def Shader "tex_roughness"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @0/orm_rough.png@
                float outputs:r
            }
            def Shader "tex_occlusion"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @0/orm_occl.png@
                float outputs:r
            }
            def Shader "tex_normal"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @0/normal.png@
                float3 outputs:rgb
            }
        }
    }
    def Mesh "Mesh0"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (0, 1)] (interpolation = "vertex")
        rel material:binding = </Snow/Materials/SnowMat>
    }
}
"#;
	let png = minimal_1x1_png();
	let pkg = build_usdz(&[
		("scene.usda", usda.as_bytes()),
		("0/albedo.png", &png),
		("0/orm_metal.png", &png),
		("0/orm_rough.png", &png),
		("0/orm_occl.png", &png),
		("0/normal.png", &png),
	]);
	let asset = decode_usdz(&pkg)?;
	let scene = asset.scene();
	let Material::Surface(mat) = &scene.materials[0].data else {
		panic!("expected Surface material");
	};
	let label = |h: Option<oa::render::TextureHandle>| {
		h.and_then(|h| scene.texture_paths.get(h.0 as usize - 1))
			.cloned()
	};
	assert_eq!(
		label(mat.base_color_texture).as_deref(),
		Some("0/albedo.png")
	);
	assert_eq!(
		label(mat.metalness_texture).as_deref(),
		Some("0/orm_metal.png")
	);
	assert_eq!(
		label(mat.roughness_texture).as_deref(),
		Some("0/orm_rough.png")
	);
	assert_eq!(
		label(mat.occlusion_texture).as_deref(),
		Some("0/orm_occl.png")
	);
	assert_eq!(label(mat.normal_texture).as_deref(), Some("0/normal.png"));
	assert!(mat.orm_texture.is_some());
	assert!((mat.roughness - 1.0).abs() < 1e-6);
	assert!((mat.metalness - 1.0).abs() < 1e-6);
	Ok(())
}
