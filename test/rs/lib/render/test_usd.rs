//! External contracts for pure-Rust OpenUSD (`.usdz`, `.usdc`, `.usda`, `.usd`) import.

use oa::{
	Color, Result,
	render::{
		AlphaMode, Camera, GlbDisplayMode, Material, Renderer, RendererConfig, decode_usda,
		decode_usdz, load_usd,
	},
	vlm::Vec3,
};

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
	// StageRoot (metersPerUnit=0.01, upAxis=Z) + Root + Body + QuadPair group + 2 subset draws.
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
		renderer.begin_frame_glb_with_mode(&uploaded, &camera, GlbDisplayMode::Rendered, None, None)?;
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
	let changed = asset.evaluate_animation(0, 0.5, oa::anim::AnimWrapMode::Clamp);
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
		asset.evaluate_animation(0, 0.0, oa::anim::AnimWrapMode::Loop);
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

		asset.evaluate_animation(0, duration * 0.5, oa::anim::AnimWrapMode::Loop);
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
