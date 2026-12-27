use super::*;

fn add(doc: &mut NodeDocument, type_name: &str, pos: [f32; 2]) -> u64 {
	match doc
		.execute(GraphCommand::AddNode {
			type_name: type_name.to_owned(),
			display_name: format!("{type_name} node"),
			pos,
			attrs: Vec::new(),
		})
		.unwrap()
	{
		GraphOutcome::Created(id) => id,
		_ => panic!("node was not created"),
	}
}

#[test]
fn serialize_round_trip_preserves_doc() {
	let mut doc = NodeDocument::new();
	let surf = add(&mut doc, "surfacematerial", [400.0, 100.0]);
	let color = add(&mut doc, "color", [40.0, 60.0]);
	doc
		.execute(GraphCommand::SetAttr {
			node: color,
			name: "value".to_owned(),
			value: AttrValue::V3([0.25, 0.5, 0.75]),
		})
		.unwrap();
	doc
		.execute(GraphCommand::Connect {
			wire: GraphWire {
				src_node: color,
				src_pin: "out".to_owned(),
				dst_node: surf,
				dst_pin: "base_color".to_owned(),
			},
		})
		.unwrap();

	let text = doc.serialize();
	// Serialization must be deterministic (sorted attrs).
	assert_eq!(text, doc.serialize());

	let back = NodeDocument::deserialize(&text).unwrap();
	assert_eq!(back.nodes.len(), 2);
	assert_eq!(back.wires.len(), 1);
	let surf2 = back
		.nodes
		.iter()
		.find(|n| n.type_name == "surfacematerial")
		.unwrap();
	assert_eq!(surf2.pos, [400.0, 100.0]);
	assert_eq!(surf2.display_name, "surfacematerial node");
	let color2 = back.nodes.iter().find(|n| n.type_name == "color").unwrap();
	assert_eq!(
		color2.attrs.get("value"),
		Some(&AttrValue::V3([0.25, 0.5, 0.75]))
	);
	assert_eq!(back.wires[0].dst_pin, "base_color");
	// Re-serialization reproduces the original text byte-for-byte.
	assert_eq!(back.serialize(), text);
}

#[test]
fn deserialize_rejects_foreign_text() {
	assert!(NodeDocument::deserialize("not a graph").is_err());
}

#[test]
fn undo_and_redo_bump_version() {
	let mut doc = NodeDocument::new();
	let a = add(&mut doc, "float", [0.0, 0.0]);
	let v1 = doc.version();
	doc
		.execute(GraphCommand::SetAttr {
			node: a,
			name: "value".to_owned(),
			value: AttrValue::F(0.75),
		})
		.unwrap();
	let v2 = doc.version();
	assert!(v2 > v1);
	assert!(doc.undo());
	let v3 = doc.version();
	assert!(v3 > v2, "undo must increment version so consumers refold");
	assert!(doc.redo());
	let v4 = doc.version();
	assert!(v4 > v3, "redo must increment version so consumers refold");
}

#[test]
fn connect_rejects_cycles() {
	let mut doc = NodeDocument::new();
	let a = add(&mut doc, "add", [0.0, 0.0]);
	let b = add(&mut doc, "multiply", [200.0, 0.0]);
	doc
		.execute(GraphCommand::Connect {
			wire: GraphWire {
				src_node: a,
				src_pin: "out".to_owned(),
				dst_node: b,
				dst_pin: "a".to_owned(),
			},
		})
		.unwrap();
	let cycle = doc.execute(GraphCommand::Connect {
		wire: GraphWire {
			src_node: b,
			src_pin: "out".to_owned(),
			dst_node: a,
			dst_pin: "a".to_owned(),
		},
	});
	assert!(cycle.is_err());
}

#[test]
fn noop_set_attr_skips_undo_entry() {
	let mut doc = NodeDocument::new();
	let a = add(&mut doc, "float", [0.0, 0.0]);
	doc
		.execute(GraphCommand::SetAttr {
			node: a,
			name: "value".to_owned(),
			value: AttrValue::F(0.25),
		})
		.unwrap();
	let v = doc.version();
	doc
		.execute(GraphCommand::SetAttr {
			node: a,
			name: "value".to_owned(),
			value: AttrValue::F(0.25),
		})
		.unwrap();
	assert_eq!(doc.version(), v);
}

#[test]
fn parent_color_and_rgb_channel_inputs_are_mutually_exclusive() {
	let mut doc = NodeDocument::new();
	let surf = add(&mut doc, "surfacematerial", [200.0, 0.0]);
	let f1 = add(&mut doc, "float", [0.0, 0.0]);
	let f2 = add(&mut doc, "float", [0.0, 80.0]);
	let col = add(&mut doc, "color", [0.0, 160.0]);
	// Wire R and G channels independently — both coexist.
	doc
		.execute(GraphCommand::Connect {
			wire: GraphWire {
				src_node: f1,
				src_pin: "out".to_owned(),
				dst_node: surf,
				dst_pin: "base_color.r".to_owned(),
			},
		})
		.unwrap();
	doc
		.execute(GraphCommand::Connect {
			wire: GraphWire {
				src_node: f2,
				src_pin: "out".to_owned(),
				dst_node: surf,
				dst_pin: "base_color.g".to_owned(),
			},
		})
		.unwrap();
	assert_eq!(doc.wires.len(), 2);
	// Wiring whole `base_color` replaces both `.r` and `.g`.
	doc
		.execute(GraphCommand::Connect {
			wire: GraphWire {
				src_node: col,
				src_pin: "out".to_owned(),
				dst_node: surf,
				dst_pin: "base_color".to_owned(),
			},
		})
		.unwrap();
	assert_eq!(doc.wires.len(), 1);
	assert_eq!(doc.wires[0].dst_pin, "base_color");
	// Wiring `.b` replaces the whole `base_color` wire.
	doc
		.execute(GraphCommand::Connect {
			wire: GraphWire {
				src_node: f1,
				src_pin: "out".to_owned(),
				dst_node: surf,
				dst_pin: "base_color.b".to_owned(),
			},
		})
		.unwrap();
	assert_eq!(doc.wires.len(), 1);
	assert_eq!(doc.wires[0].dst_pin, "base_color.b");
}
