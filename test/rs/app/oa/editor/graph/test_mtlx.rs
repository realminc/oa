use super::*;
use crate::editor::graph::doc::GraphOutcome;

fn add(doc: &mut NodeDocument, type_name: &str) -> u64 {
	match doc
		.execute(GraphCommand::AddNode {
			type_name: type_name.to_owned(),
			display_name: type_name.to_owned(),
			pos: [0.0, 0.0],
			attrs: Vec::new(),
		})
		.unwrap()
	{
		GraphOutcome::Created(id) => id,
		_ => panic!("node was not created"),
	}
}

fn connect(doc: &mut NodeDocument, src: u64, dst: u64, dst_pin: &str) {
	doc
		.execute(GraphCommand::Connect {
			wire: GraphWire {
				src_node: src,
				src_pin: "out".to_owned(),
				dst_node: dst,
				dst_pin: dst_pin.to_owned(),
			},
		})
		.unwrap();
}

#[test]
fn doc_round_trips_through_ir() {
	let mut doc = NodeDocument::new();
	let surf = add(&mut doc, "surfacematerial");
	let color = add(&mut doc, "color");
	connect(&mut doc, color, surf, "base_color");
	doc
		.execute(GraphCommand::SetAttr {
			node: color,
			name: "value".to_owned(),
			value: AttrValue::V3([0.2, 0.4, 0.6]),
		})
		.unwrap();

	let ir = document_to_materialx(&doc, &MaterialDomain).expect("IR");
	assert_eq!(ir.nodes.len(), 1);
	assert_eq!(ir.nodes[0].category, "constant");
	assert_eq!(ir.nodes[0].kind, "color3");
	let base = ir
		.shader_inputs
		.iter()
		.find(|i| i.name == "base_color")
		.unwrap();
	assert!(matches!(base.value, MaterialXInputValue::Node { .. }));

	let back = materialx_to_document(&ir, &MaterialDomain).unwrap();
	assert_eq!(back.nodes.len(), 2);
	assert_eq!(back.wires.len(), 1);
	let color2 = back.nodes.iter().find(|n| n.type_name == "color").unwrap();
	assert_eq!(
		color2.attrs.get("value"),
		Some(&AttrValue::V3([0.2, 0.4, 0.6]))
	);
}

#[test]
fn unwired_inputs_export_literals() {
	let mut doc = NodeDocument::new();
	let _surf = add(&mut doc, "surfacematerial");
	let ir = document_to_materialx(&doc, &MaterialDomain).expect("IR");
	let metal = ir
		.shader_inputs
		.iter()
		.find(|i| i.name == "base_metalness")
		.unwrap();
	assert_eq!(metal.value, MaterialXInputValue::Literal("0".to_owned()));
	// Normal is connection-only — no literal is emitted for it.
	assert!(!ir.shader_inputs.iter().any(|i| i.name == "geometry_normal"));
}

#[test]
fn xml_round_trips_via_lib_codec() {
	let mut doc = NodeDocument::new();
	let surf = add(&mut doc, "surfacematerial");
	let image = add(&mut doc, "image");
	let uv = add(&mut doc, "uv");
	connect(&mut doc, uv, image, "uv");
	connect(&mut doc, image, surf, "base_color");
	doc
		.execute(GraphCommand::SetAttr {
			node: image,
			name: "file".to_owned(),
			value: AttrValue::S("albedo.png".to_owned()),
		})
		.unwrap();

	let ir = document_to_materialx(&doc, &MaterialDomain).expect("IR");
	let xml = oa::render::encode_materialx_graph("mat", &ir).expect("encode");
	let ir2 = oa::render::decode_materialx_graph(xml.as_bytes()).expect("decode");
	assert_eq!(ir2.nodes.len(), 2);
	let back = materialx_to_document(&ir2, &MaterialDomain).unwrap();
	assert_eq!(back.nodes.len(), 3);
	assert_eq!(back.wires.len(), 2);
	let image2 = back.nodes.iter().find(|n| n.type_name == "image").unwrap();
	assert_eq!(
		image2.attrs.get("file"),
		Some(&AttrValue::S("albedo.png".to_owned()))
	);
}
