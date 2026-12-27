use roxmltree::{Document, Node, ParsingOptions};

use super::super::{AlphaMode, SurfaceMaterial};
use crate::{Error, Result};

const OA_MATERIALX_MAX_BYTES: usize = 64 * 1024;
const OA_MATERIALX_GRAPH_MAX_BYTES: usize = 256 * 1024;
const OA_MATERIALX_MAX_NODES: u32 = 256;
const OA_MATERIALX_COLOR_SPACE: &str = "lin_rec709_scene";

/// Node categories admitted in graph documents — the subset matching the
/// editor's material domain (plus `constant`, which DCC exporters emit for
/// literal-valued upstream nodes).
const OA_MATERIALX_NODE_CATEGORIES: &[&str] = &[
	"add",
	"constant",
	"image",
	"mix",
	"multiply",
	"normalmap",
	"texcoord",
];

/// Decode one MaterialX 1.39 OpenPBR Surface into an OA material value.
///
/// The document must contain one top-level `surfacematerial` bound directly
/// to one `open_pbr_surface` with constant inputs. It uses OpenPBR 1.1.2
/// defaults. Untagged RGB values are interpreted as linear Rec.709; no color
/// conversion is performed. Node names are validated but are not retained.
/// This host operation does not resolve includes or assets or use a runtime.
///
/// # Errors
///
/// Rejects malformed XML, documents larger than 64 KiB, unsupported nodes,
/// connections, color spaces or input values, and invalid material parameters.
pub fn decode_materialx(bytes: &[u8]) -> Result<SurfaceMaterial> {
	if bytes.len() > OA_MATERIALX_MAX_BYTES {
		return Err(invalid("document exceeds 64 KiB"));
	}
	let xml = std::str::from_utf8(bytes).map_err(|err| invalid(format!("invalid UTF-8: {err}")))?;
	let doc = Document::parse_with_options(
		xml,
		ParsingOptions {
			nodes_limit: OA_MATERIALX_MAX_NODES,
			..ParsingOptions::default()
		},
	)
	.map_err(|err| invalid(format!("invalid XML: {err}")))?;
	let root = doc.root_element();
	if root.tag_name().name() != "materialx" || root.attribute("version") != Some("1.39") {
		return Err(invalid("expected a MaterialX 1.39 document"));
	}
	validate_element(root, &["version", "colorspace"])?;
	if doc.root().children().any(|node| node.is_pi()) {
		return Err(invalid("XML processing instructions are not admitted"));
	}

	let mut shader = None;
	let mut material = None;
	for node in root.children().filter(Node::is_element) {
		let slot = match node.tag_name().name() {
			"open_pbr_surface" => &mut shader,
			"surfacematerial" => &mut material,
			kind => return Err(invalid(format!("unsupported node `{kind}`"))),
		};
		if slot.replace(node).is_some() {
			return Err(invalid("expected exactly one shader and one material"));
		}
	}
	let shader = shader.ok_or_else(|| invalid("missing OpenPBR Surface shader"))?;
	let material = material.ok_or_else(|| invalid("missing surface material"))?;
	validate_element(
		shader,
		&["name", "type", "version", "nodedef", "colorspace"],
	)?;
	validate_element(material, &["name", "type", "colorspace"])?;
	let shader_name = element_name(shader, "surfaceshader")?;
	if element_name(material, "material")? == shader_name {
		return Err(invalid("material and shader must have distinct names"));
	}
	if shader.attribute("version").is_some_and(|v| v != "1.1.2")
		|| shader
			.attribute("nodedef")
			.is_some_and(|name| name != "ND_open_pbr_surface_surfaceshader")
	{
		return Err(invalid(
			"expected the standard OpenPBR Surface 1.1.2 definition",
		));
	}
	let mut connections = material.children().filter(Node::is_element);
	let connection = connections
		.next()
		.ok_or_else(|| invalid("missing surface shader connection"))?;
	validate_input(connection, &["name", "type", "nodename"])?;
	if connections.next().is_some()
		|| connection.attribute("name") != Some("surfaceshader")
		|| connection.attribute("type") != Some("surfaceshader")
		|| connection.attribute("nodename") != Some(shader_name)
	{
		return Err(invalid(
			"material must connect only to the named OpenPBR Surface shader",
		));
	}

	// Omitted parameters belong to the MaterialX standard library, not to OA.
	let mut surface = SurfaceMaterial {
		base_color: [0.8; 3],
		metalness: 0.0,
		roughness: 0.3,
		diffuse_roughness: 0.0,
		specular_ior: 1.5,
		specular_anisotropy: 0.0,
		specular_color: [1.0; 3],
		transmission_weight: 0.0,
		transmission_color: [1.0; 3],
		transmission_depth: 0.0,
		transmission_thickness: 0.0,
		emission_color: [1.0; 3],
		emission_scale: 0.0,
		coat_weight: 0.0,
		coat_roughness: 0.0,
		coat_ior: 1.6,
		coat_color: [1.0; 3],
		sheen_weight: 0.0,
		sheen_color: [1.0; 3],
		sheen_roughness: 0.5,
		subsurface_weight: 0.0,
		subsurface_color: [0.8; 3],
		opacity: 1.0,
		..SurfaceMaterial::default()
	};
	let mut radius = 1.0;
	let mut radius_scale = [1.0, 0.5, 0.25];
	let mut thin_walled = false;
	let mut seen = Vec::new();
	for node in shader.children().filter(Node::is_element) {
		validate_input(node, &["name", "type", "value", "colorspace"])?;
		let input = Literal {
			name: required(node, "name")?,
			kind: required(node, "type")?,
			value: required(node, "value")?,
		};
		if seen.contains(&input.name) {
			return Err(invalid(format!("duplicate input `{}`", input.name)));
		}
		seen.push(input.name);
		if read_surface_input(&input, &mut surface)? {
			continue;
		}
		match input.name {
			"geometry_thin_walled" => thin_walled = input.boolean()?,
			"subsurface_radius" => radius = input.float()?,
			"subsurface_radius_scale" => radius_scale = input.color()?,
			// DCC exporters can author otherwise unsupported inputs at their neutral defaults.
			"base_weight" | "specular_weight" | "coat_darkening" => input.expect_float(1.0)?,
			"transmission_depth"
			| "transmission_scatter_anisotropy"
			| "transmission_dispersion_scale"
			| "subsurface_scatter_anisotropy"
			| "coat_roughness_anisotropy"
			| "thin_film_weight" => input.expect_float(0.0)?,
			"transmission_dispersion_abbe_number" => input.expect_float(20.0)?,
			"thin_film_thickness" => input.expect_float(0.5)?,
			"thin_film_ior" => input.expect_float(1.4)?,
			"transmission_scatter" if input.color()? == [0.0; 3] => {}
			name => {
				return Err(invalid(format!(
					"unsupported input or non-default value for `{name}`"
				)));
			}
		}
	}

	if radius < 0.0 {
		return Err(invalid("subsurface radius must be nonnegative"));
	}
	if (!thin_walled && surface.transmission_weight > 0.0)
		|| (thin_walled && surface.subsurface_weight > 0.0)
	{
		return Err(invalid(
			"the profile admits only thin-walled transmission and solid subsurface",
		));
	}
	surface.subsurface_radius = radius_scale.map(|scale| radius * scale);
	surface.alpha_mode = coverage_mode(surface.opacity);
	surface.validate()?;
	Ok(surface)
}

/// Encode a texture-free OA Surface as one MaterialX 1.39 material.
///
/// `name` is the material identifier: ASCII letters, digits and underscores,
/// not starting with a digit. The returned UTF-8 XML contains one constant
/// OpenPBR Surface 1.1.2 shader in linear Rec.709. Numeric emission values
/// are preserved as a preview intensity, not a photometric conversion.
///
/// # Errors
///
/// Rejects an invalid name or material, texture handles, bulk transmission,
/// noncanonical alpha modes, unlit shading, and other OA parameters that
/// cannot be represented by the constant OpenPBR profile.
pub fn encode_materialx(name: &str, surface: &SurfaceMaterial) -> Result<String> {
	if !valid_name(name) || name.len() > 255 {
		return Err(invalid(
			"material identifier must be valid ASCII and at most 255 bytes",
		));
	}
	surface.validate()?;
	if [
		surface.base_color_texture,
		surface.orm_texture,
		surface.normal_texture,
		surface.emission_texture,
		surface.coat_normal_texture,
		surface.opacity_texture,
	]
	.into_iter()
	.any(|handle| handle.is_some())
		|| surface.unlit
		|| surface.normal_scale != 1.0
		|| surface.uv_scale != [1.0; 2]
		|| surface.uv_rotation != 0.0
		|| surface.uv_offset != [0.0; 2]
		|| surface.specular_anisotropy_rotation != 0.0
		|| surface.transmission_depth != 0.0
		|| surface.transmission_thickness != 0.0
		|| (surface.transmission_weight > 0.0 && surface.subsurface_weight > 0.0)
		|| surface.alpha_mode != coverage_mode(surface.opacity)
		|| surface.alpha_cutoff != 0.5
	{
		return Err(invalid(
			"OA material has settings outside the constant OpenPBR profile",
		));
	}

	let radius = surface.subsurface_radius.into_iter().fold(0.0, f32::max);
	let radius_scale = if radius == 0.0 {
		[1.0; 3]
	} else {
		surface.subsurface_radius.map(|channel| channel / radius)
	};
	if surface
		.subsurface_radius
		.into_iter()
		.zip(radius_scale)
		.any(|(channel, scale)| channel > 0.0 && radius * scale == 0.0)
	{
		return Err(invalid(
			"subsurface radius channel is below the profile's representable range",
		));
	}

	let mut xml = format!(
		"<?xml version=\"1.0\"?>\n\
		 <materialx version=\"1.39\" colorspace=\"{OA_MATERIALX_COLOR_SPACE}\">\n  \
		 <open_pbr_surface name=\"{name}_shader\" type=\"surfaceshader\" version=\"1.1.2\">\n"
	);
	write_surface_inputs(&mut xml, surface)?;
	write_input(&mut xml, "subsurface_radius", "float", &radius.to_string());
	write_color(&mut xml, "subsurface_radius_scale", radius_scale)?;
	let thin_walled = surface.transmission_weight > 0.0;
	write_input(
		&mut xml,
		"geometry_thin_walled",
		"boolean",
		if thin_walled { "true" } else { "false" },
	);
	xml.push_str(&format!(
		"  </open_pbr_surface>\n  \
		 <surfacematerial name=\"{name}\" type=\"material\">\n    \
		 <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"{name}_shader\" />\n  \
		 </surfacematerial>\n</materialx>\n"
	));
	Ok(xml)
}

fn invalid(message: impl std::fmt::Display) -> Error {
	Error::invalid_argument(format!("MaterialX: {message}"))
}

// ── Node-graph codec ────────────────────────────────────────────────────────

/// How one `<input>` element binds: a literal `value=` string, or a
/// connection to another node's output. `nodegraph`/`output` references are
/// resolved at decode so the IR only ever carries flat node names.
#[derive(Clone, Debug, PartialEq)]
pub enum MaterialXInputValue {
	/// Literal `value=` attribute text ("0.5", "0.8, 0.8, 0.8", "tex.png").
	Literal(String),
	/// `nodename=` connection; `output` selects a port on multi-output
	/// nodes (empty = default output).
	Node { node: String, output: String },
}

/// One `<input>` element on a node or the shader terminal.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialXInput {
	pub name: String,
	/// MaterialX `type` attribute ("float", "color3", "filename", …).
	pub kind: String,
	pub value: MaterialXInputValue,
}

/// One functional node inside (or beside) a `<nodegraph>`.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialXNode {
	/// Element tag — the node category ("image", "multiply", …).
	pub category: String,
	pub name: String,
	/// MaterialX `type` attribute — the node's output dtype.
	pub kind: String,
	pub inputs: Vec<MaterialXInput>,
	/// Optional editor canvas position (`xpos`/`ypos` attributes — an OA
	/// convention for layout round-trip; other tools ignore them).
	pub pos: Option<[f32; 2]>,
}

/// A decoded MaterialX material with upstream-node connectivity: one
/// `surfacematerial` bound to one `open_pbr_surface`, whose inputs may be
/// literals or connections into a flattened pool of upstream nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialXGraph {
	/// `surfacematerial` element name.
	pub material_name: String,
	/// `open_pbr_surface` element name.
	pub shader_name: String,
	/// Inputs authored on the `open_pbr_surface` element.
	pub shader_inputs: Vec<MaterialXInput>,
	/// Upstream nodes, document order (nodegraph children and top-level
	/// nodes merged; names are globally unique).
	pub nodes: Vec<MaterialXNode>,
}

/// Decode a MaterialX 1.39 document into the [`MaterialXGraph`] IR.
///
/// Admits the [`decode_materialx`] envelope plus `<nodegraph>` elements,
/// top-level functional nodes, `nodename=` input connections, and
/// `nodegraph=`+`output=` shader-input references (resolved to their
/// internal node). Node categories are limited to
/// `OA_MATERIALX_NODE_CATEGORIES`. This host operation does not resolve
/// includes or assets or use a runtime.
///
/// # Errors
///
/// Rejects malformed XML, documents larger than 256 KiB, unsupported
/// elements/attributes/categories, duplicate node names, dangling
/// connections, and multiple/missing terminals.
pub fn decode_materialx_graph(bytes: &[u8]) -> Result<MaterialXGraph> {
	if bytes.len() > OA_MATERIALX_GRAPH_MAX_BYTES {
		return Err(invalid("document exceeds 256 KiB"));
	}
	let xml = std::str::from_utf8(bytes).map_err(|err| invalid(format!("invalid UTF-8: {err}")))?;
	let doc = Document::parse_with_options(
		xml,
		ParsingOptions {
			nodes_limit: OA_MATERIALX_MAX_NODES * 4,
			..ParsingOptions::default()
		},
	)
	.map_err(|err| invalid(format!("invalid XML: {err}")))?;
	let root = doc.root_element();
	if root.tag_name().name() != "materialx" || root.attribute("version") != Some("1.39") {
		return Err(invalid("expected a MaterialX 1.39 document"));
	}
	validate_element(root, &["version", "colorspace"])?;
	if doc.root().children().any(|node| node.is_pi()) {
		return Err(invalid("XML processing instructions are not admitted"));
	}

	let mut shader = None;
	let mut material = None;
	let mut graphs = Vec::new();
	let mut nodes = Vec::new();
	for node in root.children().filter(Node::is_element) {
		match node.tag_name().name() {
			"open_pbr_surface" => {
				if shader.replace(node).is_some() {
					return Err(invalid("expected exactly one OpenPBR Surface shader"));
				}
			}
			"surfacematerial" => {
				if material.replace(node).is_some() {
					return Err(invalid("expected exactly one surface material"));
				}
			}
			"nodegraph" => graphs.push(node),
			cat if OA_MATERIALX_NODE_CATEGORIES.contains(&cat) => nodes.push(node),
			kind => return Err(invalid(format!("unsupported node `{kind}`"))),
		}
	}
	let shader = shader.ok_or_else(|| invalid("missing OpenPBR Surface shader"))?;
	let material = material.ok_or_else(|| invalid("missing surface material"))?;
	validate_element(
		shader,
		&["name", "type", "version", "nodedef", "colorspace"],
	)?;
	validate_element(material, &["name", "type", "colorspace"])?;
	let shader_name = element_name(shader, "surfaceshader")?.to_owned();
	let material_name = element_name(material, "material")?.to_owned();
	if material_name == shader_name {
		return Err(invalid("material and shader must have distinct names"));
	}
	let mut connections = material.children().filter(Node::is_element);
	let connection = connections
		.next()
		.ok_or_else(|| invalid("missing surface shader connection"))?;
	validate_input(connection, &["name", "type", "nodename"])?;
	if connections.next().is_some()
		|| connection.attribute("name") != Some("surfaceshader")
		|| connection.attribute("type") != Some("surfaceshader")
		|| connection.attribute("nodename") != Some(shader_name.as_str())
	{
		return Err(invalid(
			"material must connect only to the named OpenPBR Surface shader",
		));
	}

	// Flatten nodes (top-level + nodegraph children) and index nodegraph
	// outputs so `nodegraph=`+`output=` refs resolve to internal nodes.
	let mut graph_nodes = Vec::new();
	let mut ng_outputs: Vec<(&str, &str, &str, Option<&str>)> = Vec::new();
	for ng in &graphs {
		validate_element(*ng, &["name", "nodedef", "colorspace"])?;
		let ng_name = required(*ng, "name")?;
		for child in ng.children().filter(Node::is_element) {
			match child.tag_name().name() {
				"output" => {
					validate_element(child, &["name", "type", "nodename", "output", "colorspace"])?;
					ng_outputs.push((
						ng_name,
						required(child, "name")?,
						required(child, "nodename")?,
						child.attribute("output"),
					));
				}
				cat if OA_MATERIALX_NODE_CATEGORIES.contains(&cat) => graph_nodes.push(child),
				kind => {
					return Err(invalid(format!("unsupported nodegraph element `{kind}`")));
				}
			}
		}
	}
	graph_nodes.extend(nodes);

	let mut seen = std::collections::HashSet::new();
	for &node in &graph_nodes {
		validate_element(
			node,
			&[
				"name",
				"type",
				"version",
				"nodedef",
				"colorspace",
				"xpos",
				"ypos",
			],
		)?;
		let name = required(node, "name")?;
		if !valid_name(name) || !seen.insert(name.to_owned()) {
			return Err(invalid(format!("invalid or duplicate node name `{name}`")));
		}
	}
	let resolve = |nodegraph: Option<&str>,
	               nodename: Option<&str>,
	               output: Option<&str>|
	 -> Result<(String, String)> {
		match (nodegraph, nodename) {
			(Some(ng), None) => {
				let port =
					output.ok_or_else(|| invalid(format!("nodegraph reference `{ng}` requires `output`")))?;
				let (.., target, target_out) = ng_outputs
					.iter()
					.find(|(g, o, ..)| *g == ng && *o == port)
					.ok_or_else(|| invalid(format!("missing nodegraph output `{ng}.{port}`")))?;
				Ok((
					(*target).to_owned(),
					target_out.unwrap_or_default().to_owned(),
				))
			}
			(None, Some(name)) => Ok((name.to_owned(), output.unwrap_or_default().to_owned())),
			_ => Err(invalid(
				"input requires exactly one of `nodename` or `nodegraph`",
			)),
		}
	};
	let read_input = |element: Node<'_, '_>| -> Result<MaterialXInput> {
		validate_input(
			element,
			&[
				"name",
				"type",
				"value",
				"nodename",
				"nodegraph",
				"output",
				"colorspace",
			],
		)?;
		let name = required(element, "name")?.to_owned();
		let kind = required(element, "type")?.to_owned();
		let value = match (
			element.attribute("value"),
			element.attribute("nodename"),
			element.attribute("nodegraph"),
		) {
			(Some(v), None, None) => MaterialXInputValue::Literal(v.to_owned()),
			(None, nodename, nodegraph) if nodename.is_some() || nodegraph.is_some() => {
				let (node, output) = resolve(nodegraph, nodename, element.attribute("output"))?;
				MaterialXInputValue::Node { node, output }
			}
			_ => {
				return Err(invalid(format!(
					"input `{name}` requires `value` or a node connection"
				)));
			}
		};
		Ok(MaterialXInput { name, kind, value })
	};

	let mut out_nodes = Vec::with_capacity(graph_nodes.len());
	for node in graph_nodes {
		let mut inputs = Vec::new();
		for child in node.children().filter(Node::is_element) {
			inputs.push(read_input(child)?);
		}
		let pos = match (node.attribute("xpos"), node.attribute("ypos")) {
			(Some(x), Some(y)) => match (x.parse::<f32>(), y.parse::<f32>()) {
				(Ok(x), Ok(y)) if x.is_finite() && y.is_finite() => Some([x, y]),
				_ => return Err(invalid("node `xpos`/`ypos` must be finite")),
			},
			(None, None) => None,
			_ => return Err(invalid("node `xpos` and `ypos` must be paired")),
		};
		out_nodes.push(MaterialXNode {
			category: node.tag_name().name().to_owned(),
			name: required(node, "name")?.to_owned(),
			kind: required(node, "type")?.to_owned(),
			inputs,
			pos,
		});
	}
	let node_names: std::collections::HashSet<&str> =
		out_nodes.iter().map(|n| n.name.as_str()).collect();
	let mut shader_inputs = Vec::new();
	for child in shader.children().filter(Node::is_element) {
		shader_inputs.push(read_input(child)?);
	}
	for input in shader_inputs
		.iter()
		.chain(out_nodes.iter().flat_map(|n| n.inputs.iter()))
	{
		if let MaterialXInputValue::Node { node, .. } = &input.value
			&& !node_names.contains(node.as_str())
		{
			return Err(invalid(format!(
				"input `{}` targets missing node `{node}`",
				input.name
			)));
		}
	}
	Ok(MaterialXGraph {
		material_name,
		shader_name,
		shader_inputs,
		nodes: out_nodes,
	})
}

/// Encode a [`MaterialXGraph`] as a MaterialX 1.39 document: upstream nodes
/// inside one `{name}_ng` nodegraph (with `<output>` ports for each
/// connected shader input), plus the `open_pbr_surface`/`surfacematerial`
/// terminal pair.
///
/// # Errors
///
/// Rejects invalid or duplicate names, node bindings that reference
/// missing nodes, and input lists longer than the document limits.
pub fn encode_materialx_graph(name: &str, graph: &MaterialXGraph) -> Result<String> {
	if !valid_name(name) || name.len() > 255 {
		return Err(invalid(
			"material identifier must be valid ASCII and at most 255 bytes",
		));
	}
	if !valid_name(&graph.shader_name)
		|| !valid_name(&graph.material_name)
		|| graph.shader_name == graph.material_name
	{
		return Err(invalid("invalid shader or material name"));
	}
	let ng_name = format!("{name}_ng");
	let names: std::collections::HashSet<&str> =
		graph.nodes.iter().map(|n| n.name.as_str()).collect();
	if names.len() != graph.nodes.len()
		|| graph.nodes.iter().any(|n| {
			!valid_name(&n.name)
				|| !OA_MATERIALX_NODE_CATEGORIES.contains(&n.category.as_str())
				|| !valid_name(&n.kind)
				|| !valid_name(&n.category)
		}) {
		return Err(invalid("invalid or duplicate node name, type, or category"));
	}
	for input in graph
		.shader_inputs
		.iter()
		.chain(graph.nodes.iter().flat_map(|n| n.inputs.iter()))
	{
		if !valid_name(&input.name) || !valid_name(&input.kind) {
			return Err(invalid(format!("invalid input `{}`", input.name)));
		}
		if let MaterialXInputValue::Node { node, .. } = &input.value
			&& !names.contains(node.as_str())
		{
			return Err(invalid(format!(
				"input `{}` targets missing node `{node}`",
				input.name
			)));
		}
	}

	let mut xml = format!(
		"<?xml version=\"1.0\"?>\n<materialx version=\"1.39\" colorspace=\"{OA_MATERIALX_COLOR_SPACE}\">\n"
	);
	if !graph.nodes.is_empty() {
		xml.push_str(&format!("  <nodegraph name=\"{ng_name}\">\n"));
		for node in &graph.nodes {
			let pos = node
				.pos
				.map(|p| format!(" xpos=\"{}\" ypos=\"{}\"", p[0], p[1]))
				.unwrap_or_default();
			xml.push_str(&format!(
				"    <{} name=\"{}\" type=\"{}\"{pos}>\n",
				node.category, node.name, node.kind
			));
			write_graph_inputs(&mut xml, &node.inputs);
			xml.push_str(&format!("    </{}>\n", node.category));
		}
	}
	// Each node-bound shader input needs a nodegraph `<output>` port.
	let mut outputs = Vec::new();
	let mut shader_lines = String::new();
	for (i, input) in graph.shader_inputs.iter().enumerate() {
		match &input.value {
			MaterialXInputValue::Literal(value) => shader_lines.push_str(&format!(
				"    <input name=\"{}\" type=\"{}\" value=\"{value}\" />\n",
				input.name, input.kind
			)),
			MaterialXInputValue::Node { node, output } => {
				let port = format!("out_{i}");
				outputs.push((
					port.clone(),
					input.kind.clone(),
					node.clone(),
					output.clone(),
				));
				shader_lines.push_str(&format!(
					"    <input name=\"{}\" type=\"{}\" nodegraph=\"{ng_name}\" output=\"{port}\" />\n",
					input.name, input.kind
				));
			}
		}
	}
	if !outputs.is_empty() {
		for (port, kind, node, output) in &outputs {
			let src = if output.is_empty() {
				String::new()
			} else {
				format!(" output=\"{output}\"")
			};
			xml.push_str(&format!(
				"    <output name=\"{port}\" type=\"{kind}\" nodename=\"{node}\"{src} />\n"
			));
		}
	}
	if !graph.nodes.is_empty() {
		xml.push_str("  </nodegraph>\n");
	}
	xml.push_str(&format!(
		"  <open_pbr_surface name=\"{}\" type=\"surfaceshader\" version=\"1.1.2\">\n{shader_lines}  </open_pbr_surface>\n  \
		 <surfacematerial name=\"{}\" type=\"material\">\n    \
		 <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"{}\" />\n  \
		 </surfacematerial>\n</materialx>\n",
		graph.shader_name, graph.material_name, graph.shader_name
	));
	Ok(xml)
}

fn write_graph_inputs(xml: &mut String, inputs: &[MaterialXInput]) {
	for input in inputs {
		match &input.value {
			MaterialXInputValue::Literal(value) => xml.push_str(&format!(
				"      <input name=\"{}\" type=\"{}\" value=\"{value}\" />\n",
				input.name, input.kind
			)),
			MaterialXInputValue::Node { node, output } => {
				let port = if output.is_empty() {
					String::new()
				} else {
					format!(" output=\"{output}\"")
				};
				xml.push_str(&format!(
					"      <input name=\"{}\" type=\"{}\" nodename=\"{node}\"{port} />\n",
					input.name, input.kind
				));
			}
		}
	}
}

fn coverage_mode(opacity: f32) -> AlphaMode {
	if opacity < 1.0 {
		AlphaMode::Blend
	} else {
		AlphaMode::Opaque
	}
}

fn required<'a>(node: Node<'a, '_>, key: &str) -> Result<&'a str> {
	node
		.attribute(key)
		.ok_or_else(|| invalid(format!("missing `{key}` on `{}`", node.tag_name().name())))
}

fn valid_name(name: &str) -> bool {
	let mut bytes = name.bytes();
	bytes
		.next()
		.is_some_and(|b| b == b'_' || b.is_ascii_alphabetic())
		&& bytes.all(|b| b == b'_' || b.is_ascii_alphanumeric())
}

fn element_name<'a>(node: Node<'a, '_>, kind: &str) -> Result<&'a str> {
	let name = required(node, "name")?;
	if !valid_name(name) || node.attribute("type") != Some(kind) {
		return Err(invalid(format!("invalid `{kind}` name or type")));
	}
	Ok(name)
}

fn validate_element(node: Node<'_, '_>, attributes: &[&str]) -> Result<()> {
	if node.tag_name().namespace().is_some()
		|| node
			.attributes()
			.any(|attr| attr.namespace().is_some() || !attributes.contains(&attr.name()))
		|| node.children().any(|child| {
			child.is_pi() || (child.is_text() && child.text().is_some_and(|text| !text.trim().is_empty()))
		}) {
		return Err(invalid(format!(
			"unsupported content or attribute on `{}`",
			node.tag_name().name()
		)));
	}
	if let Some(space) = node.attribute("colorspace")
		&& !matches!(
			space,
			OA_MATERIALX_COLOR_SPACE | "lin_rec709" | "data" | "none"
		) {
		return Err(invalid(format!("unsupported color space `{space}`")));
	}
	Ok(())
}

fn validate_input(node: Node<'_, '_>, attributes: &[&str]) -> Result<()> {
	validate_element(node, attributes)?;
	if node.tag_name().name() != "input" || node.children().any(|child| child.is_element()) {
		return Err(invalid("expected a leaf input element"));
	}
	Ok(())
}

struct Literal<'a> {
	name: &'a str,
	kind: &'a str,
	value: &'a str,
}

impl Literal<'_> {
	fn invalid(&self, expected: &str) -> Error {
		invalid(format!("input `{}` must be {expected}", self.name))
	}

	fn float(&self) -> Result<f32> {
		if self.kind == "float"
			&& let Ok(value) = self.value.trim().parse::<f32>()
			&& value.is_finite()
		{
			return Ok(value);
		}
		Err(self.invalid("a finite float"))
	}

	fn expect_float(&self, default: f32) -> Result<()> {
		if self.float()? != default {
			return Err(invalid(format!(
				"input `{}` is only admitted at {default}",
				self.name
			)));
		}
		Ok(())
	}

	fn boolean(&self) -> Result<bool> {
		match (self.kind, self.value.trim()) {
			("boolean", "true") => Ok(true),
			("boolean", "false") => Ok(false),
			_ => Err(self.invalid("a boolean")),
		}
	}

	fn color(&self) -> Result<[f32; 3]> {
		let err = || self.invalid("a color3 with three finite components in [0, 1]");
		if self.kind != "color3" {
			return Err(err());
		}
		let mut values = self.value.split(',');
		let mut color = [0.0; 3];
		for component in &mut color {
			*component = values
				.next()
				.and_then(|value| value.trim().parse::<f32>().ok())
				.filter(|value| (0.0..=1.0).contains(value))
				.ok_or_else(err)?;
		}
		if values.next().is_some() {
			return Err(err());
		}
		Ok(color)
	}
}

fn write_input(xml: &mut String, name: &str, kind: &str, value: &str) {
	xml.push_str(&format!(
		"    <input name=\"{name}\" type=\"{kind}\" value=\"{value}\" />\n"
	));
}

fn write_color(xml: &mut String, name: &str, color: [f32; 3]) -> Result<()> {
	if color.iter().any(|value| !(0.0..=1.0).contains(value)) {
		return Err(invalid(format!(
			"input `{name}` requires color components in [0, 1]"
		)));
	}
	let [r, g, b] = color;
	write_input(xml, name, "color3", &format!("{r}, {g}, {b}"));
	Ok(())
}

macro_rules! map_surface_inputs {
	(float { $($float:literal => $scalar:ident),+ $(,)? }
	 color { $($color:literal => $triple:ident),+ $(,)? }) => {
		fn read_surface_input(input: &Literal<'_>, surface: &mut SurfaceMaterial) -> Result<bool> {
			match input.name {
				$($float => surface.$scalar = input.float()?,)+
				$($color => surface.$triple = input.color()?,)+
				_ => return Ok(false),
			}
			Ok(true)
		}

		fn write_surface_inputs(xml: &mut String, surface: &SurfaceMaterial) -> Result<()> {
			$(write_input(xml, $float, "float", &surface.$scalar.to_string());)+
			$(write_color(xml, $color, surface.$triple)?;)+
			Ok(())
		}
	};
}

map_surface_inputs! {
	float {
		"base_metalness" => metalness,
		"base_diffuse_roughness" => diffuse_roughness,
		"specular_roughness" => roughness,
		"specular_ior" => specular_ior,
		"specular_roughness_anisotropy" => specular_anisotropy,
		"transmission_weight" => transmission_weight,
		"emission_luminance" => emission_scale,
		"coat_weight" => coat_weight,
		"coat_roughness" => coat_roughness,
		"coat_ior" => coat_ior,
		"fuzz_weight" => sheen_weight,
		"fuzz_roughness" => sheen_roughness,
		"subsurface_weight" => subsurface_weight,
		"geometry_opacity" => opacity,
	}
	color {
		"base_color" => base_color,
		"specular_color" => specular_color,
		"transmission_color" => transmission_color,
		"emission_color" => emission_color,
		"coat_color" => coat_color,
		"fuzz_color" => sheen_color,
		"subsurface_color" => subsurface_color,
	}
}
