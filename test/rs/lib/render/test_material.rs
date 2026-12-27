//! External contracts for Material values: AlphaMode, FlatColorMaterial,
//! UnlitMaterial, SurfaceMaterial, Material, and the scene
//! material integration (SceneMaterial, SceneNode::material, validate_scene).

use oa::{
	AlphaMode, ErrorKind, FlatColorMaterial, Material, MaterialId, SceneMaterial, SurfaceMaterial,
	TextureHandle, Transform, UnlitMaterial,
	render::{Scene, SceneMeshId, SceneNode, SceneNodeId, validate_scene},
};

// ── AlphaMode ─────────────────────────────────────────────────────────────────

#[test]
fn alpha_mode_default_is_opaque() {
	assert_eq!(AlphaMode::default(), AlphaMode::Opaque);
}

// ── FlatColorMaterial ─────────────────────────────────────────────────────────

#[test]
fn flat_color_default_is_opaque_white() {
	let m = FlatColorMaterial::default();
	assert_eq!(m.color, oa::Color::new(1.0, 1.0, 1.0, 1.0));
	assert_eq!(m.opacity, 1.0);
	assert!(m.validate().is_ok());
}

#[test]
fn flat_color_validate_accepts_boundary_values() {
	let m = FlatColorMaterial {
		color: oa::Color::new(0.0, 0.0, 0.0, 0.0),
		opacity: 0.0,
	};
	assert!(m.validate().is_ok());
	let m = FlatColorMaterial {
		color: oa::Color::new(1.0, 1.0, 1.0, 1.0),
		opacity: 1.0,
	};
	assert!(m.validate().is_ok());
}

#[test]
fn flat_color_validate_rejects_out_of_range() {
	let m = FlatColorMaterial {
		color: oa::Color::new(1.1, 0.0, 0.0, 0.0),
		opacity: 1.0,
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
	let m = FlatColorMaterial {
		color: oa::Color::new(1.0, -0.1, 0.0, 0.0),
		opacity: 1.0,
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
}

#[test]
fn flat_color_validate_rejects_non_finite() {
	let m = FlatColorMaterial {
		color: oa::Color::new(f32::NAN, 0.0, 0.0, 1.0),
		opacity: 1.0,
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
	let m = FlatColorMaterial {
		color: oa::Color::new(1.0, 0.0, 0.0, 1.0),
		opacity: f32::INFINITY,
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
}

// ── UnlitMaterial ─────────────────────────────────────────────────────────────

#[test]
fn unlit_default_is_opaque_white_no_texture() {
	let m = UnlitMaterial::default();
	assert_eq!(m.base_color_texture, None);
	assert_eq!(m.tint, oa::Color::new(1.0, 1.0, 1.0, 1.0));
	assert_eq!(m.uv_scale, [1.0, 1.0]);
	assert_eq!(m.uv_offset, [0.0, 0.0]);
	assert_eq!(m.alpha_mode, AlphaMode::Opaque);
	assert!(m.validate().is_ok());
}

#[test]
fn unlit_validate_accepts_texture_handle_and_blend() {
	let m = UnlitMaterial {
		base_color_texture: Some(TextureHandle(1)),
		tint: oa::Color::new(0.5, 0.5, 0.5, 0.8),
		uv_scale: [2.0, 2.0],
		uv_offset: [-0.5, 0.25],
		alpha_mode: AlphaMode::Blend,
	};
	assert!(m.validate().is_ok());
}

#[test]
fn unlit_validate_rejects_nan_tint() {
	let m = UnlitMaterial {
		tint: oa::Color::new(f32::NAN, 1.0, 1.0, 1.0),
		..Default::default()
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
}

#[test]
fn unlit_validate_rejects_infinite_uv_scale() {
	let m = UnlitMaterial {
		uv_scale: [f32::INFINITY, 1.0],
		..Default::default()
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
}

#[test]
fn unlit_validate_rejects_reserved_zero_texture_handle() {
	let m = UnlitMaterial {
		base_color_texture: Some(TextureHandle(0)),
		..Default::default()
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
}

// ── SurfaceMaterial ───────────────────────────────────────────────────

#[test]
fn surface_default_is_neutral_gray_dielectric() {
	let m = SurfaceMaterial::default();
	assert_eq!(m.base_color, [0.8, 0.8, 0.8]);
	assert_eq!(m.metalness, 0.0);
	assert_eq!(m.roughness, 0.5);
	assert_eq!(m.diffuse_roughness, 0.0);
	assert_eq!(m.specular_ior, 1.5);
	assert_eq!(m.transmission_weight, 0.0);
	assert_eq!(m.transmission_thickness, 0.0);
	assert_eq!(m.transmission_color, [1.0; 3]);
	assert_eq!(m.transmission_depth, 0.0);
	assert_eq!(m.emission_scale, 0.0);
	assert_eq!(m.coat_weight, 0.0);
	assert_eq!(m.sheen_weight, 0.0);
	assert_eq!(m.subsurface_weight, 0.0);
	assert_eq!(m.opacity, 1.0);
	assert_eq!(m.alpha_mode, AlphaMode::Opaque);
	assert_eq!(m.uv_scale, [1.0, 1.0]);
	assert_eq!(m.uv_offset, [0.0, 0.0]);
	// All texture slots are None.
	assert!(m.base_color_texture.is_none());
	assert!(m.orm_texture.is_none());
	assert!(m.roughness_texture.is_none());
	assert!(m.metalness_texture.is_none());
	assert!(m.occlusion_texture.is_none());
	assert!(m.normal_texture.is_none());
	assert!(m.transmission_texture.is_none());
	assert!(m.thickness_texture.is_none());
	assert!(m.emission_texture.is_none());
	assert!(m.coat_weight_texture.is_none());
	assert!(m.coat_roughness_texture.is_none());
	assert!(m.coat_normal_texture.is_none());
	assert!(m.opacity_texture.is_none());
	assert!(m.validate().is_ok());
}

#[test]
fn surface_validate_accepts_fully_populated_material() {
	let m = SurfaceMaterial {
		base_color: [0.2, 0.4, 0.8],
		base_color_texture: Some(TextureHandle(1)),
		metalness: 1.0,
		roughness: 0.0,
		diffuse_roughness: 0.7,
		orm_texture: Some(TextureHandle(2)),
		roughness_texture: Some(TextureHandle(7)),
		metalness_texture: Some(TextureHandle(8)),
		occlusion_texture: Some(TextureHandle(9)),
		normal_texture: Some(TextureHandle(3)),
		normal_scale: 2.0,
		specular_ior: 2.4,
		specular_anisotropy: 0.6,
		specular_anisotropy_rotation: 1.0,
		specular_color: [0.9, 0.9, 1.0],
		transmission_weight: 0.5,
		transmission_thickness: 0.04,
		transmission_color: [0.9, 0.85, 1.0],
		transmission_depth: 0.08,
		transmission_texture: Some(TextureHandle(10)),
		thickness_texture: Some(TextureHandle(11)),
		emission_color: [1.0, 0.8, 0.0],
		emission_scale: 5.0,
		emission_texture: Some(TextureHandle(4)),
		coat_weight: 1.0,
		coat_roughness: 0.05,
		coat_ior: 1.5,
		coat_color: [1.0, 0.8, 0.75],
		coat_weight_texture: Some(TextureHandle(12)),
		coat_roughness_texture: Some(TextureHandle(13)),
		coat_normal_texture: Some(TextureHandle(5)),
		sheen_weight: 0.5,
		sheen_color: [1.0, 1.0, 1.0],
		sheen_roughness: 0.3,
		subsurface_weight: 0.8,
		subsurface_color: [0.9, 0.7, 0.6],
		subsurface_radius: [0.5, 0.3, 0.2],
		opacity: 0.9,
		opacity_texture: Some(TextureHandle(6)),
		alpha_mode: AlphaMode::Blend,
		alpha_cutoff: 0.5,
		unlit: false,
		double_sided: true,
		uv_scale: [2.0, 2.0],
		uv_rotation: 0.25,
		uv_offset: [0.1, 0.1],
		shader: None,
		graph: None,
	};
	assert!(m.validate().is_ok());
}

#[test]
fn surface_validate_rejects_metalness_above_one() {
	let m = SurfaceMaterial {
		metalness: 1.001,
		..Default::default()
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
}

#[test]
fn surface_validate_rejects_roughness_below_zero() {
	let m = SurfaceMaterial {
		roughness: -0.01,
		..Default::default()
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
}

#[test]
fn surface_validate_rejects_zero_ior() {
	let m = SurfaceMaterial {
		specular_ior: 0.0,
		..Default::default()
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
}

#[test]
fn surface_validate_rejects_negative_ior() {
	let m = SurfaceMaterial {
		specular_ior: -1.5,
		..Default::default()
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
}

#[test]
fn surface_validate_rejects_negative_emission_scale() {
	let m = SurfaceMaterial {
		emission_scale: -0.1,
		..Default::default()
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
}

#[test]
fn surface_validate_rejects_nan_base_color() {
	let m = SurfaceMaterial {
		base_color: [f32::NAN, 0.0, 0.0],
		..Default::default()
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
}

#[test]
fn surface_validate_rejects_negative_subsurface_radius() {
	let m = SurfaceMaterial {
		subsurface_radius: [1.0, -0.1, 1.0],
		..Default::default()
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
}

#[test]
fn surface_validate_rejects_reserved_zero_texture_handle() {
	let m = SurfaceMaterial {
		normal_texture: Some(TextureHandle(0)),
		..Default::default()
	};
	assert_eq!(m.validate().unwrap_err().kind(), ErrorKind::InvalidArgument);
}

// ── Material enum ─────────────────────────────────────────────────────────────

#[test]
fn material_default_is_surface_neutral_gray() {
	assert!(matches!(Material::default(), Material::Surface(_)));
}

#[test]
fn material_validate_delegates_to_inner() {
	let bad = Material::FlatColor(FlatColorMaterial {
		color: oa::Color::new(2.0, 0.0, 0.0, 1.0),
		opacity: 1.0,
	});
	assert_eq!(
		bad.validate().unwrap_err().kind(),
		ErrorKind::InvalidArgument
	);

	let ok = Material::Unlit(UnlitMaterial::default());
	assert!(ok.validate().is_ok());
}

// ── Scene material integration ────────────────────────────────────────────────

fn minimal_scene_with_material(mat_id: MaterialId, mat: Material) -> Scene {
	Scene {
		stage_root: None,
		texture_paths: Vec::new(),
		meshes: vec![],
		materials: vec![SceneMaterial {
			id: mat_id,
			name: "m".into(),
			data: mat,
		}],
		nodes: vec![SceneNode {
			id: SceneNodeId(1),
			name: "n".into(),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(0),
			material: Some(mat_id),
			local_transform: Transform::new(),
			visible: true,
		}],
		cameras: Vec::new(),
		lights: Vec::new(),
		default_camera: None,
	}
}

#[test]
fn scene_accepts_node_with_valid_material_ref() {
	let scene =
		minimal_scene_with_material(MaterialId(1), Material::Surface(SurfaceMaterial::default()));
	assert!(validate_scene(&scene).is_ok());
}

#[test]
fn scene_accepts_node_with_no_material() {
	let scene = Scene {
		stage_root: None,
		texture_paths: Vec::new(),
		default_camera: None,
		meshes: vec![],
		materials: vec![],
		nodes: vec![SceneNode {
			id: SceneNodeId(1),
			name: "n".into(),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(0),
			material: None,
			local_transform: Transform::new(),
			visible: true,
		}],
		cameras: Vec::new(),
		lights: Vec::new(),
	};
	assert!(validate_scene(&scene).is_ok());
}

#[test]
fn scene_rejects_duplicate_material_ids() {
	let scene = Scene {
		stage_root: None,
		texture_paths: Vec::new(),
		default_camera: None,
		meshes: vec![],
		materials: vec![
			SceneMaterial {
				id: MaterialId(1),
				name: "a".into(),
				data: Material::default(),
			},
			SceneMaterial {
				id: MaterialId(1),
				name: "b".into(),
				data: Material::default(),
			},
		],
		nodes: vec![],
		cameras: Vec::new(),
		lights: Vec::new(),
	};
	assert_eq!(
		validate_scene(&scene).unwrap_err().kind(),
		ErrorKind::InvalidArgument
	);
}

#[test]
fn scene_rejects_zero_material_id() {
	let scene = Scene {
		stage_root: None,
		texture_paths: Vec::new(),
		default_camera: None,
		meshes: vec![],
		materials: vec![SceneMaterial {
			id: MaterialId(0),
			name: "zero".into(),
			data: Material::default(),
		}],
		nodes: vec![],
		cameras: Vec::new(),
		lights: Vec::new(),
	};
	assert_eq!(
		validate_scene(&scene).unwrap_err().kind(),
		ErrorKind::InvalidArgument
	);
}

#[test]
fn scene_rejects_node_referencing_missing_material() {
	let scene = Scene {
		stage_root: None,
		texture_paths: Vec::new(),
		default_camera: None,
		meshes: vec![],
		materials: vec![],
		nodes: vec![SceneNode {
			id: SceneNodeId(1),
			name: "n".into(),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(0),
			material: Some(MaterialId(99)),
			local_transform: Transform::new(),
			visible: true,
		}],
		cameras: Vec::new(),
		lights: Vec::new(),
	};
	assert_eq!(
		validate_scene(&scene).unwrap_err().kind(),
		ErrorKind::InvalidArgument
	);
}

#[test]
fn scene_rejects_invalid_material_parameters() {
	let bad_mat = Material::FlatColor(FlatColorMaterial {
		color: oa::Color::new(99.0, 0.0, 0.0, 1.0), // out of range
		opacity: 1.0,
	});
	let scene = minimal_scene_with_material(MaterialId(1), bad_mat);
	assert_eq!(
		validate_scene(&scene).unwrap_err().kind(),
		ErrorKind::InvalidArgument
	);
}

#[test]
fn scene_material_compile_is_unaffected_by_material_presence() {
	// compile_scene bakes mesh geometry; material assignment doesn't change the
	// compiled MeshData (materials are GPU-side binding policy).
	use oa::render::{SceneMesh, create_quad};
	let quad = create_quad(2.0, 2.0).expect("quad");
	let mesh_id = SceneMeshId(1);
	let mat_id = MaterialId(1);
	let scene = Scene {
		stage_root: None,
		texture_paths: Vec::new(),
		default_camera: None,
		meshes: vec![SceneMesh {
			id: mesh_id,
			name: "q".into(),
			data: quad.clone(),
		}],
		materials: vec![SceneMaterial {
			id: mat_id,
			name: "flat".into(),
			data: Material::FlatColor(FlatColorMaterial::default()),
		}],
		nodes: vec![SceneNode {
			id: SceneNodeId(1),
			name: "n".into(),
			parent: SceneNodeId(0),
			mesh: mesh_id,
			material: Some(mat_id),
			local_transform: Transform::new(),
			visible: true,
		}],
		cameras: Vec::new(),
		lights: Vec::new(),
	};
	let compiled = oa::render::compile_scene(&scene).expect("compile");
	assert_eq!(compiled.vertices.len(), quad.vertices.len());
	assert_eq!(compiled.indices, quad.indices);
}
