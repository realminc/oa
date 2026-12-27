use super::super::doc::{GraphCommand, GraphOutcome, GraphWire};
use super::super::material::MaterialDomain;
use super::*;

fn add(doc: &mut NodeDocument, type_name: &str) -> u64 {
	match doc
		.execute(GraphCommand::AddNode {
			type_name: type_name.to_owned(),
			display_name: String::new(),
			pos: [0.0, 0.0],
			attrs: Vec::new(),
		})
		.unwrap()
	{
		GraphOutcome::Created(id) => id,
		_ => panic!("node was not created"),
	}
}

fn connect(doc: &mut NodeDocument, src_node: u64, src_pin: &str, dst_node: u64, dst_pin: &str) {
	doc
		.execute(GraphCommand::Connect {
			wire: GraphWire {
				src_node,
				src_pin: src_pin.to_owned(),
				dst_node,
				dst_pin: dst_pin.to_owned(),
			},
		})
		.unwrap();
}

#[test]
fn empty_graph_emits_nothing() {
	let mut doc = NodeDocument::new();
	let surf = add(&mut doc, "surfacematerial");
	assert!(emit_node_shader(&doc, &MaterialDomain, surf).is_none());
}

#[test]
fn constant_chain_emits_assignment() {
	let mut doc = NodeDocument::new();
	let surf = add(&mut doc, "surfacematerial");
	let color = add(&mut doc, "color");
	connect(&mut doc, color, "out", surf, "base_color");
	let shader = emit_node_shader(&doc, &MaterialDomain, surf).expect("shader");
	assert!(
		shader
			.statements
			.contains("material.base_color = max(float3(0.8, 0.8, 0.8), float3(0.0));"),
		"unexpected statements: {}",
		shader.statements
	);
}

#[test]
fn math_chain_composes() {
	let mut doc = NodeDocument::new();
	let surf = add(&mut doc, "surfacematerial");
	let add_node = add(&mut doc, "add");
	connect(&mut doc, add_node, "out", surf, "specular_roughness");
	let shader = emit_node_shader(&doc, &MaterialDomain, surf).expect("shader");
	assert!(
		shader
			.statements
			.contains("material.roughness = saturate((0.0 + 0.0));"),
		"unexpected statements: {}",
		shader.statements
	);
	assert!(shader.statements.contains("OA_GRAPH_ROUGHNESS"));
}

#[test]
fn roughness_image_uses_live_ubo_factor_and_linear_slot() {
	let mut doc = NodeDocument::new();
	let surf = add(&mut doc, "surfacematerial");
	let img = add(&mut doc, "image");
	doc
		.execute(GraphCommand::SetAttr {
			node: img,
			name: "texture".to_owned(),
			value: AttrValue::I(3),
		})
		.unwrap();
	connect(&mut doc, img, "out", surf, "specular_roughness");
	let shader1 = emit_node_shader(&doc, &MaterialDomain, surf).expect("shader");
	assert!(
		shader1.statements.contains(
			"material.roughness = saturate(material.roughness * ((material_textures[material.tex_idx2.z].Sample(uv).rgb).x));"
		),
		"unexpected statements: {}",
		shader1.statements
	);
	assert!(shader1.statements.contains("OA_GRAPH_ROUGHNESS"));
	assert_eq!(
		shader1.textures[0],
		Some(MaterialGraphTexture {
			handle: TextureHandle(3),
			srgb: false,
		})
	);
	// Editing the lobe attr must NOT change emitted statements (zero recompile).
	doc
		.execute(GraphCommand::SetAttr {
			node: surf,
			name: "specular_roughness".to_owned(),
			value: AttrValue::F(0.9),
		})
		.unwrap();
	let shader2 = emit_node_shader(&doc, &MaterialDomain, surf).expect("shader");
	assert_eq!(shader1.statements, shader2.statements);
}

#[test]
fn same_image_on_color_and_linear_lobes_splits_colorspace() {
	let mut doc = NodeDocument::new();
	let surf = add(&mut doc, "surfacematerial");
	let img = add(&mut doc, "image");
	doc
		.execute(GraphCommand::SetAttr {
			node: img,
			name: "texture".to_owned(),
			value: AttrValue::I(5),
		})
		.unwrap();
	connect(&mut doc, img, "out", surf, "specular_color");
	connect(&mut doc, img, "out", surf, "specular_roughness");
	let shader = emit_node_shader(&doc, &MaterialDomain, surf).expect("shader");
	assert_eq!(
		shader.textures[0],
		Some(MaterialGraphTexture {
			handle: TextureHandle(5),
			srgb: false,
		})
	);
	assert_eq!(
		shader.textures[1],
		Some(MaterialGraphTexture {
			handle: TextureHandle(5),
			srgb: true,
		})
	);
}

#[test]
fn orm_image_rgb_channels_drive_roughness_and_metalness_from_one_slot() {
	let mut doc = NodeDocument::new();
	let surf = add(&mut doc, "surfacematerial");
	let orm = add(&mut doc, "image");
	doc
		.execute(GraphCommand::SetAttr {
			node: orm,
			name: "texture".to_owned(),
			value: AttrValue::I(9),
		})
		.unwrap();
	connect(&mut doc, orm, "out.g", surf, "specular_roughness");
	connect(&mut doc, orm, "out.b", surf, "metalness");
	let shader = emit_node_shader(&doc, &MaterialDomain, surf).expect("shader");
	assert!(
		shader.statements.contains(
			"material.roughness = saturate(material.roughness * ((material_textures[material.tex_idx2.z].Sample(uv).rgb).g));"
		),
		"unexpected statements: {}",
		shader.statements
	);
	assert!(
		shader.statements.contains(
			"material.metalness = saturate(material.metalness * ((material_textures[material.tex_idx2.z].Sample(uv).rgb).b));"
		),
		"unexpected statements: {}",
		shader.statements
	);
	// Both linear channels share slot 0 (`tex_idx2.z`); slot 1 stays unused.
	assert_eq!(
		shader.textures[0],
		Some(MaterialGraphTexture {
			handle: TextureHandle(9),
			srgb: false,
		})
	);
	assert_eq!(shader.textures[1], None);
}

#[test]
fn color_input_rgb_channels_emit_and_fold_per_component() {
	let mut doc = NodeDocument::new();
	let surf = add(&mut doc, "surfacematerial");
	let flt = add(&mut doc, "float");
	let col = add(&mut doc, "color");
	doc
		.execute(GraphCommand::SetAttr {
			node: flt,
			name: "value".to_owned(),
			value: AttrValue::F(0.25),
		})
		.unwrap();
	doc
		.execute(GraphCommand::SetAttr {
			node: col,
			name: "value".to_owned(),
			value: AttrValue::V3([0.1, 0.6, 0.9]),
		})
		.unwrap();
	connect(&mut doc, flt, "out", surf, "base_color.r");
	connect(&mut doc, col, "out.b", surf, "base_color.g");
	// CPU fold picks up channel wires on both inputs and outputs.
	let folded = crate::editor::graph::material::eval_material_node(&doc, &MaterialDomain, surf);
	assert!((folded.base_color[0] - 0.25).abs() < 1e-6);
	assert!((folded.base_color[1] - 0.9).abs() < 1e-6);
	assert!((folded.base_color[2] - 0.8).abs() < 1e-6);
	// Slang emit writes only the wired components `.r` and `.g`.
	let shader = emit_node_shader(&doc, &MaterialDomain, surf).expect("shader");
	assert!(
		shader
			.statements
			.contains("material.base_color.r = max(float(0.25), 0.0);"),
		"unexpected statements: {}",
		shader.statements
	);
	assert!(
		shader
			.statements
			.contains("material.base_color.g = max((float3(0.1, 0.6, 0.9)).b, 0.0);"),
		"unexpected statements: {}",
		shader.statements
	);
	assert!(!shader.statements.contains("material.base_color.b"));
}

#[test]
fn seed_material_network_binds_packed_glb_orm_and_extra_maps() {
	use super::super::material::{eval_material_node, seed_material_network};
	use oa::render::{MaterialId, SurfaceMaterial};

	let surface = SurfaceMaterial {
		base_color_texture: Some(TextureHandle(1)),
		orm_texture: Some(TextureHandle(2)),
		occlusion_texture: Some(TextureHandle(2)),
		normal_texture: Some(TextureHandle(3)),
		transmission_texture: Some(TextureHandle(4)),
		thickness_texture: Some(TextureHandle(5)),
		emission_texture: Some(TextureHandle(6)),
		coat_weight_texture: Some(TextureHandle(7)),
		coat_roughness_texture: Some(TextureHandle(8)),
		opacity_texture: Some(TextureHandle(9)),
		..Default::default()
	};
	let paths: Vec<String> = [
		"albedo.png",
		"helmet_orm.png",
		"normal.png",
		"trans.png",
		"thick.png",
		"emit.png",
		"coat_w.png",
		"coat_r.png",
		"opac.png",
	]
	.into_iter()
	.map(str::to_owned)
	.collect();

	let mut doc = NodeDocument::new();
	let ids = seed_material_network(
		&mut doc,
		&surface,
		"Helmet",
		MaterialId(1),
		&paths,
		[0.0; 2],
	);
	let surf = ids[0];
	// 1 surfacematerial + 9 distinct texture handles (ORM shared across metalness/roughness/AO).
	assert_eq!(ids.len(), 10);
	let orm_wire_r = doc
		.input_wire(surf, "specular_roughness")
		.expect("roughness wire");
	let orm_wire_m = doc.input_wire(surf, "metalness").expect("metalness wire");
	let orm_wire_ao = doc
		.input_wire(surf, "ambient_occlusion")
		.expect("occlusion wire");
	assert_eq!(orm_wire_r.src_node, orm_wire_m.src_node);
	assert_eq!(orm_wire_r.src_node, orm_wire_ao.src_node);
	assert_eq!(orm_wire_r.src_pin, "out.g");
	assert_eq!(orm_wire_m.src_pin, "out.b");
	assert_eq!(orm_wire_ao.src_pin, "out.r");

	let folded = eval_material_node(&doc, &MaterialDomain, surf);
	assert_eq!(folded.base_color_texture, Some(TextureHandle(1)));
	assert_eq!(folded.orm_texture, Some(TextureHandle(2)));
	assert_eq!(folded.occlusion_texture, Some(TextureHandle(2)));
	assert_eq!(folded.normal_texture, Some(TextureHandle(3)));
	assert_eq!(folded.transmission_texture, Some(TextureHandle(4)));
	assert_eq!(folded.thickness_texture, Some(TextureHandle(5)));
	assert_eq!(folded.emission_texture, Some(TextureHandle(6)));
	assert_eq!(folded.coat_weight_texture, Some(TextureHandle(7)));
	assert_eq!(folded.coat_roughness_texture, Some(TextureHandle(8)));
	assert_eq!(folded.opacity_texture, Some(TextureHandle(9)));

	let shader = emit_node_shader(&doc, &MaterialDomain, surf).expect("shader");
	assert!(shader.statements.contains("OA_GRAPH_ROUGHNESS"));
	assert!(shader.statements.contains("OA_GRAPH_METALNESS"));
	assert!(shader.statements.contains("OA_GRAPH_OCCLUSION"));
	assert!(shader.statements.contains("OA_GRAPH_TRANSMISSION"));
	assert!(shader.statements.contains("OA_GRAPH_THICKNESS"));
	assert!(shader.statements.contains("OA_GRAPH_COAT_WEIGHT"));
	assert!(shader.statements.contains("OA_GRAPH_COAT_ROUGHNESS"));
}

#[test]
fn seed_material_network_binds_separate_usd_roughness_metalness_and_occlusion() {
	use super::super::material::{eval_material_node, seed_material_network};
	use oa::render::{MaterialId, SurfaceMaterial};

	let surface = SurfaceMaterial {
		base_color_texture: Some(TextureHandle(1)),
		normal_texture: Some(TextureHandle(2)),
		metalness_texture: Some(TextureHandle(3)),
		occlusion_texture: Some(TextureHandle(4)),
		roughness_texture: Some(TextureHandle(5)),
		orm_texture: Some(TextureHandle(6)),
		metalness: 1.0,
		roughness: 1.0,
		..Default::default()
	};
	let paths: Vec<String> = [
		"0/Snow_Embankment_uhppcirfa_High_4K_albedo.jpg",
		"0/Snow_Embankment_uhppcirfa_High_4K_normal_norm.jpg",
		"0/Snow_Embankment_uhppcirfa_High_4K_orm_metal_scale0.jpg",
		"0/Snow_Embankment_uhppcirfa_High_4K_orm_occl.jpg",
		"0/Snow_Embankment_uhppcirfa_High_4K_orm_rough.jpg",
		"",
	]
	.into_iter()
	.map(str::to_owned)
	.collect();

	let mut doc = NodeDocument::new();
	let ids = seed_material_network(&mut doc, &surface, "Snow", MaterialId(1), &paths, [0.0; 2]);
	let surf = ids[0];
	// 1 surfacematerial + 5 distinct real maps (albedo, metal, rough, occl, normal).
	assert_eq!(ids.len(), 6);
	let r_wire = doc
		.input_wire(surf, "specular_roughness")
		.expect("roughness wire")
		.clone();
	let m_wire = doc
		.input_wire(surf, "metalness")
		.expect("metalness wire")
		.clone();
	let o_wire = doc
		.input_wire(surf, "ambient_occlusion")
		.expect("occlusion wire")
		.clone();
	assert_ne!(r_wire.src_node, m_wire.src_node);
	assert_eq!(r_wire.src_pin, "out.r");
	assert_eq!(m_wire.src_pin, "out.r");
	assert_eq!(o_wire.src_pin, "out.r");
	assert_eq!(
		doc.find_node(r_wire.src_node).unwrap().display_name,
		"Snow_Embankment_uhppcirfa_High_4K_orm_rough.jpg"
	);
	assert_eq!(
		doc.find_node(m_wire.src_node).unwrap().display_name,
		"Snow_Embankment_uhppcirfa_High_4K_orm_metal_scale0.jpg"
	);

	let folded = eval_material_node(&doc, &MaterialDomain, surf);
	assert_eq!(folded.roughness_texture, Some(TextureHandle(5)));
	assert_eq!(folded.metalness_texture, Some(TextureHandle(3)));
	assert_eq!(folded.occlusion_texture, Some(TextureHandle(4)));
	assert_eq!(folded.orm_texture, None);

	// Disconnecting roughness clears its folded texture handle cleanly.
	doc
		.execute(GraphCommand::DisconnectMany {
			wires: vec![r_wire],
		})
		.unwrap();
	let after = eval_material_node(&doc, &MaterialDomain, surf);
	assert_eq!(after.roughness_texture, None);
	assert_eq!(after.metalness_texture, Some(TextureHandle(3)));
}
