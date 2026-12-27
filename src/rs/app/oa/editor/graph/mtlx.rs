//! MaterialX ↔ [`NodeDocument`] mapping for the material domain.
//!
//! `io/materialx.rs` owns the XML; this module translates between the
//! library's [`MaterialXGraph`] IR and the editor document so a graph can be
//! imported from, or exported to, a MaterialX 1.39 file. Only the material
//! domain's node set maps — the MTLX categories are chosen by
//! [`MaterialDomain`]'s type registry, not by the raw document.

use std::collections::HashMap;

use oa::{
	Error, Result,
	render::{MaterialXGraph, MaterialXInput, MaterialXInputValue, MaterialXNode},
};

use super::{
	doc::{GraphCommand, GraphWire, NodeDocument},
	material::{MaterialDomain, active_material},
	types::{AttrKind, AttrValue, NodeDomain},
};

/// surfaceshader binding table: `(mtlx input, pin == attr)` — one name is
/// the wired input and the unwired constant; `normal` is connection-only.
const SURF_INPUTS: &[(&str, &str)] = &[
	("base_color", "base_color"),
	("base_metalness", "metalness"),
	("base_diffuse_roughness", "diffuse_roughness"),
	("specular_roughness", "specular_roughness"),
	("specular_ior", "specular_IOR"),
	("specular_roughness_anisotropy", "specular_anisotropy"),
	("specular_rotation", "specular_anisotropy_rotation"),
	("specular_color", "specular_color"),
	("transmission_weight", "transmission"),
	("transmission_color", "transmission_color"),
	("transmission_depth", "transmission_depth"),
	("emission_color", "emission_color"),
	("emission_luminance", "emission"),
	("coat_weight", "coat_weight"),
	("coat_roughness", "coat_roughness"),
	("coat_ior", "coat_IOR"),
	("coat_color", "coat_color"),
	("fuzz_weight", "sheen_weight"),
	("fuzz_color", "sheen_color"),
	("fuzz_roughness", "sheen_roughness"),
	("subsurface_weight", "subsurface_weight"),
	("subsurface_color", "subsurface_color"),
	("subsurface_radius_scale", "subsurface_radius"),
	("geometry_opacity", "opacity"),
	("geometry_normal", "normal"),
];

/// MTLX output type per OA node type — the `<{cat} type="...">` signature.
fn mtlx_kind(type_name: &str) -> &'static str {
	match type_name {
		"color" | "image" | "mix" => "color3",
		"normalmap" => "vector3",
		"uv" => "vector2",
		_ => "float",
	}
}

/// OA type name for a MTLX node `(category, output type)` — `constant` is
/// disambiguated by dtype.
fn category_to_type(category: &str, kind: &str) -> Option<&'static str> {
	match category {
		"image" => Some("image"),
		"normalmap" => Some("normalmap"),
		"texcoord" => Some("uv"),
		"constant" => Some(if kind == "float" { "float" } else { "color" }),
		"add" => Some("add"),
		"multiply" => Some("multiply"),
		"mix" => Some("mix"),
		_ => None,
	}
}

/// MTLX category for an OA type (`constant` covers both literal nodes).
fn type_to_category(type_name: &str) -> &'static str {
	match type_name {
		"image" => "image",
		"normalmap" => "normalmap",
		"uv" => "texcoord",
		"float" | "color" => "constant",
		"add" => "add",
		"multiply" => "multiply",
		"mix" => "mix",
		_ => "",
	}
}

/// Input-pin name map for a node type: `(mtlx input name, our pin)`.
fn pin_map(type_name: &str) -> &'static [(&'static str, &'static str)] {
	match type_name {
		"add" | "multiply" => &[("in1", "a"), ("in2", "b")],
		"mix" => &[("bg", "a"), ("fg", "b"), ("mix", "t")],
		"image" | "normalmap" => &[("texcoord", "uv")],
		_ => &[],
	}
}

/// Sanitize a display/type name into a MaterialX identifier.
fn mtlx_name(base: &str, id: u64) -> String {
	let mut s: String = base
		.chars()
		.map(|c| {
			if c.is_ascii_alphanumeric() || c == '_' {
				c
			} else {
				'_'
			}
		})
		.collect();
	if s.is_empty() || s.as_bytes()[0].is_ascii_digit() {
		s.insert(0, 'n');
	}
	format!("{s}_{id}")
}

/// Export the document to the [`MaterialXGraph`] IR. `None` when the graph
/// has no `surfacematerial` node. Unknown node types are skipped (the
/// document may hold nodes a future domain defines).
pub(crate) fn document_to_materialx(
	doc: &NodeDocument,
	domain: &MaterialDomain,
) -> Option<MaterialXGraph> {
	let surf = active_material(doc)?;
	let names: HashMap<u64, String> = doc
		.nodes
		.iter()
		.map(|n| (n.id, mtlx_name(&n.display_name, n.id)))
		.collect();
	let node_name = |id: u64| names.get(&id).cloned().unwrap_or_default();

	let mut nodes = Vec::new();
	for node in &doc.nodes {
		// The material lobes export as shader_inputs; the terminal is the
		// mtlx `<material>` binding — neither is a node in the IR.
		if matches!(node.type_name.as_str(), "surfaceshader" | "surfacematerial") {
			continue;
		}
		let Some(desc) = domain.type_desc(&node.type_name) else {
			continue;
		};
		let category = type_to_category(&node.type_name);
		if category.is_empty() {
			continue;
		}
		let mut inputs = Vec::new();
		for &(mtlx_pin, pin) in pin_map(&node.type_name) {
			if let Some(w) = doc.input_wire(node.id, pin)
				&& names.contains_key(&w.src_node)
			{
				inputs.push(MaterialXInput {
					name: mtlx_pin.to_owned(),
					kind: mtlx_kind_for_input(&node.type_name, mtlx_pin),
					value: MaterialXInputValue::Node {
						node: node_name(w.src_node),
						output: String::new(),
					},
				});
			}
		}
		// Attr-carried inputs: `file` (image/normalmap), `value` (constant).
		for attr in desc.attrs {
			match attr.name {
				"file" | "value" => {
					if let Some(v) = node.attrs.get(attr.name) {
						inputs.push(MaterialXInput {
							name: attr.name.to_owned(),
							kind: mtlx_attr_kind(attr.kind),
							value: MaterialXInputValue::Literal(attr_text(v)),
						});
					}
				}
				_ => {}
			}
		}
		nodes.push(MaterialXNode {
			category: category.to_owned(),
			name: node_name(node.id),
			kind: mtlx_kind(&node.type_name).to_owned(),
			inputs,
			pos: Some(node.pos),
		});
	}

	let surf_desc = domain.type_desc("surfacematerial")?;
	let mut shader_inputs = Vec::new();
	for &(mtlx_name, pin) in SURF_INPUTS {
		if let Some(w) = doc.input_wire(surf.id, pin)
			&& names.contains_key(&w.src_node)
		{
			shader_inputs.push(MaterialXInput {
				name: mtlx_name.to_owned(),
				kind: surf_input_kind(mtlx_name),
				value: MaterialXInputValue::Node {
					node: node_name(w.src_node),
					output: String::new(),
				},
			});
		} else if pin != "normal" {
			let value = surf
				.attrs
				.get(pin)
				.cloned()
				.or_else(|| {
					surf_desc
						.attrs
						.iter()
						.find(|a| a.name == pin)
						.map(|a| a.default.clone())
				})
				.unwrap_or(AttrValue::F(0.0));
			shader_inputs.push(MaterialXInput {
				name: mtlx_name.to_owned(),
				kind: surf_input_kind(mtlx_name),
				value: MaterialXInputValue::Literal(attr_text(&value)),
			});
		}
	}
	Some(MaterialXGraph {
		material_name: "material".to_owned(),
		shader_name: "shader".to_owned(),
		shader_inputs,
		nodes,
	})
}

/// Import a [`MaterialXGraph`] into a fresh document: nodes, literal attrs,
/// connections, and positions (`xpos`/`ypos` preserved; missing positions
/// fall back to a depth-column layout left of the terminal).
pub(crate) fn materialx_to_document(
	graph: &MaterialXGraph,
	domain: &MaterialDomain,
) -> Result<NodeDocument> {
	let mut doc = NodeDocument::new();
	let surf_id = add(
		&mut doc,
		"surfacematerial",
		"Surface Material",
		[400.0, 240.0],
	)?;
	let mut ids: HashMap<&str, u64> = HashMap::new();
	for node in &graph.nodes {
		let Some(type_name) = category_to_type(&node.category, &node.kind) else {
			return Err(Error::invalid_argument(format!(
				"unsupported MaterialX node `{node}`",
				node = node.name
			)));
		};
		let id = add(
			&mut doc,
			type_name,
			&node.name,
			node.pos.unwrap_or([0.0; 2]),
		)?;
		ids.insert(node.name.as_str(), id);
	}
	let mut wires = Vec::new();
	for node in &graph.nodes {
		let dst = ids[node.name.as_str()];
		let type_name = category_to_type(&node.category, &node.kind).unwrap_or("");
		let desc = domain.type_desc(type_name);
		for input in &node.inputs {
			match &input.value {
				MaterialXInputValue::Literal(v) => {
					if let Some(attr) = literal_attr(input, desc) {
						doc.execute(GraphCommand::SetAttr {
							node: dst,
							name: attr.0,
							value: attr.1,
						})?;
					} else if let Some((_, pin)) = pin_map(type_name).iter().find(|(m, _)| *m == input.name) {
						// Literal on a wired-capable pin: fold into a
						// constant node feeding the pin.
						let const_type = if input.kind == "float" {
							"float"
						} else {
							"color"
						};
						let const_id = add(&mut doc, const_type, "constant", [0.0; 2])?;
						doc.execute(GraphCommand::SetAttr {
							node: const_id,
							name: "value".to_owned(),
							value: parse_literal(&input.kind, v)?,
						})?;
						wires.push(GraphWire {
							src_node: const_id,
							src_pin: "out".to_owned(),
							dst_node: dst,
							dst_pin: (*pin).to_owned(),
						});
					}
				}
				MaterialXInputValue::Node { node: src, output } => {
					let src_id = ids
						.get(src.as_str())
						.copied()
						.ok_or_else(|| Error::invalid_argument(format!("missing node `{src}`")))?;
					let pin = pin_map(type_name)
						.iter()
						.find(|(m, _)| *m == input.name)
						.map(|(_, p)| *p);
					if let Some(dst_pin) = pin {
						check_out(output)?;
						wires.push(GraphWire {
							src_node: src_id,
							src_pin: "out".to_owned(),
							dst_node: dst,
							dst_pin: dst_pin.to_owned(),
						});
					}
				}
			}
		}
	}
	for input in &graph.shader_inputs {
		let Some(&(_, pin)) = SURF_INPUTS.iter().find(|(m, _)| *m == input.name) else {
			continue;
		};
		match &input.value {
			MaterialXInputValue::Literal(v) => {
				if pin != "normal" {
					let value = parse_literal(&input.kind, v)?;
					doc.execute(GraphCommand::SetAttr {
						node: surf_id,
						name: pin.to_owned(),
						value,
					})?;
				}
			}
			MaterialXInputValue::Node { node: src, output } => {
				if let Some(&src_id) = ids.get(src.as_str()) {
					check_out(output)?;
					wires.push(GraphWire {
						src_node: src_id,
						src_pin: "out".to_owned(),
						dst_node: surf_id,
						dst_pin: pin.to_owned(),
					});
				}
			}
		}
	}
	for wire in wires {
		doc.execute(GraphCommand::Connect { wire })?;
	}
	layout_missing(&mut doc, &graph.nodes, &ids, surf_id);
	doc.clear_journal();
	Ok(doc)
}

fn add(doc: &mut NodeDocument, type_name: &str, display: &str, pos: [f32; 2]) -> Result<u64> {
	match doc.execute(GraphCommand::AddNode {
		type_name: type_name.to_owned(),
		display_name: display.to_owned(),
		pos,
		attrs: Vec::new(),
	})? {
		super::doc::GraphOutcome::Created(id) => Ok(id),
		_ => Err(Error::invalid_argument("node was not created")),
	}
}

/// Only `out` ports exist on the OA op set — reject other port refs.
fn check_out(output: &str) -> Result<()> {
	if output.is_empty() || output == "out" {
		Ok(())
	} else {
		Err(Error::invalid_argument(format!(
			"unsupported output port `{output}`"
		)))
	}
}

/// Input `<input type=...>` for a literal pin on this node type.
fn mtlx_kind_for_input(type_name: &str, mtlx_pin: &str) -> String {
	match (type_name, mtlx_pin) {
		("mix", "mix") => "float",
		("image" | "normalmap", "texcoord") => "vector2",
		_ => match type_name {
			"add" | "multiply" => "float",
			_ => "color3",
		},
	}
	.to_owned()
}

/// `type` attribute for an attr-carried literal (`file`, `value`).
fn mtlx_attr_kind(kind: AttrKind) -> String {
	match kind {
		AttrKind::Color3 => "color3",
		AttrKind::Path => "filename",
		_ => "float",
	}
	.to_owned()
}

/// MaterialX `type` for a surfaceshader input.
fn surf_input_kind(mtlx_input: &str) -> String {
	match mtlx_input {
		"base_color"
		| "specular_color"
		| "transmission_color"
		| "emission_color"
		| "coat_color"
		| "fuzz_color"
		| "subsurface_color"
		| "subsurface_radius_scale" => "color3",
		"geometry_normal" => "vector3",
		_ => "float",
	}
	.to_owned()
}

/// Attr-value → MaterialX literal text.
fn attr_text(v: &AttrValue) -> String {
	match v {
		AttrValue::F(f) => format!("{f}"),
		AttrValue::I(i) => format!("{i}"),
		AttrValue::B(b) => format!("{}", *b as u8),
		AttrValue::V3(v) => format!("{}, {}, {}", v[0], v[1], v[2]),
		AttrValue::S(s) => s.clone(),
	}
}

/// Literal input → (attr name, value) when the input feeds an attr slot
/// (`file`, `value`) rather than a pin.
fn literal_attr(
	input: &MaterialXInput,
	desc: Option<&super::types::NodeTypeDesc>,
) -> Option<(String, AttrValue)> {
	if input.name != "file" && input.name != "value" {
		return None;
	}
	let desc = desc?;
	desc.attrs.iter().find(|a| a.name == input.name)?;
	let value = if input.name == "file" {
		AttrValue::S(value_text(input).to_owned())
	} else {
		parse_literal(&input.kind, value_text(input)).ok()?
	};
	Some((input.name.to_owned(), value))
}

/// Parse `value=` text by its declared MaterialX type.
fn parse_literal(kind: &str, text: &str) -> Result<AttrValue> {
	match kind {
		"float" | "integer" => text
			.trim()
			.parse::<f64>()
			.map(AttrValue::F)
			.map_err(|err| Error::invalid_argument(format!("invalid float literal: {err}"))),
		"color3" | "vector3" => {
			let mut parts = text.split(',');
			let mut v = [0.0; 3];
			for component in &mut v {
				*component = parts
					.next()
					.and_then(|s| s.trim().parse::<f64>().ok())
					.ok_or_else(|| Error::invalid_argument("invalid color3 literal"))?;
			}
			Ok(AttrValue::V3(v))
		}
		"filename" => Ok(AttrValue::S(text.to_owned())),
		_ => Err(Error::invalid_argument(format!(
			"unsupported literal type `{kind}`"
		))),
	}
}

/// Literal text on a `Literal` input (empty for a node connection).
fn value_text(input: &MaterialXInput) -> &str {
	match &input.value {
		MaterialXInputValue::Literal(v) => v.as_str(),
		MaterialXInputValue::Node { .. } => "",
	}
}

/// Assign depth-column positions to nodes missing `xpos`/`ypos`.
fn layout_missing(
	doc: &mut NodeDocument,
	nodes: &[MaterialXNode],
	ids: &HashMap<&str, u64>,
	surf_id: u64,
) {
	let name_of: HashMap<u64, &str> = nodes
		.iter()
		.filter_map(|n| ids.get(n.name.as_str()).map(|&id| (id, n.name.as_str())))
		.collect();
	let mut depth: HashMap<u64, usize> = HashMap::new();
	for _ in 0..nodes.len().saturating_add(1) {
		let mut changed = false;
		for w in &doc.wires {
			if w.dst_node == surf_id {
				continue;
			}
			if name_of.contains_key(&w.dst_node) && name_of.contains_key(&w.src_node) {
				let d = depth.get(&w.src_node).copied().unwrap_or(0) + 1;
				if d > depth.get(&w.dst_node).copied().unwrap_or(0) {
					depth.insert(w.dst_node, d);
					changed = true;
				}
			}
		}
		if !changed {
			break;
		}
	}
	let mut columns: HashMap<usize, usize> = HashMap::new();
	for node in nodes {
		if node.pos.is_some() {
			continue;
		}
		let Some(&id) = ids.get(node.name.as_str()) else {
			continue;
		};
		let d = depth.get(&id).copied().unwrap_or(0);
		let lane = *columns.entry(d).and_modify(|n| *n += 1).or_insert(0);
		if let Some(n) = doc.find_node_mut(id) {
			n.pos = [400.0 - d as f32 * 220.0, 40.0 + lane as f32 * 110.0];
		}
	}
}

#[cfg(test)]
#[path = "../../../../../../test/rs/app/oa/editor/graph/test_mtlx.rs"]
mod tests;
