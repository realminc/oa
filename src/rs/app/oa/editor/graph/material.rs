//! Material-graph domain: the `surfacematerial` root node plus the value
//! ops that feed it. First [`NodeDomain`] on the generic canvas; the
//! material node's input plugs mirror `SurfaceMaterial` lobes so a CPU
//! fold can produce the flat record while the Slang emitter is in flight.
//! The material node is the graph root — there is no shading-group terminal
//! (Unreal's model, not Maya's material → SG split).

use super::types::{
	AttrDesc, AttrKind, AttrValue, NodeDomain, NodeTypeDesc, PinRef, PlugDef, PlugDir, PlugType,
	channel_pin_name, split_channel_pin,
};

const IN: PlugDir = PlugDir::Input;
const OUT: PlugDir = PlugDir::Output;

const F: PlugType = PlugType::Float;
const I: PlugType = PlugType::Int;
const B: PlugType = PlugType::Bool;
const C3: PlugType = PlugType::Color3;
const V3: PlugType = PlugType::Vector3;
const fn f32_attr(name: &'static str, default: f64) -> AttrDesc {
	AttrDesc {
		name,
		kind: AttrKind::Float,
		default: AttrValue::F(default),
	}
}

const fn int_attr(name: &'static str, default: i64) -> AttrDesc {
	AttrDesc {
		name,
		kind: AttrKind::Int,
		default: AttrValue::I(default),
	}
}

const fn bool_attr(name: &'static str, default: bool) -> AttrDesc {
	AttrDesc {
		name,
		kind: AttrKind::Bool,
		default: AttrValue::B(default),
	}
}

const fn c3_attr(name: &'static str, default: [f64; 3]) -> AttrDesc {
	AttrDesc {
		name,
		kind: AttrKind::Color3,
		default: AttrValue::V3(default),
	}
}

const fn v3_attr(name: &'static str, default: [f64; 3]) -> AttrDesc {
	AttrDesc {
		name,
		kind: AttrKind::Vector3,
		default: AttrValue::V3(default),
	}
}

const fn in_plug(name: &'static str, dtype: PlugType) -> PlugDef {
	PlugDef {
		name,
		dir: IN,
		dtype,
	}
}

// Input pins share names with the node attrs — one name is the wired input,
// the unwired constant, the CPU-fold key and the emit lobe key. The pin set
// mirrors every `SurfaceMaterial` lobe (emitted slang field names differ;
// see `LOBE_MAP` in emit.rs).
static SURFACE_PLUGS: &[PlugDef] = &[
	// Base
	in_plug("base_color", C3),
	in_plug("metalness", F),
	in_plug("specular_roughness", F),
	in_plug("diffuse_roughness", F),
	in_plug("ambient_occlusion", F),
	// Normal
	in_plug("normal", V3),
	in_plug("normal_scale", F),
	// Specular
	in_plug("specular_IOR", F),
	in_plug("specular_anisotropy", F),
	in_plug("specular_anisotropy_rotation", F),
	in_plug("specular_color", C3),
	// Transmission
	in_plug("transmission", F),
	in_plug("transmission_thickness", F),
	in_plug("transmission_color", C3),
	in_plug("transmission_depth", F),
	// Emission
	in_plug("emission_color", C3),
	in_plug("emission", F),
	// Clear coat
	in_plug("coat_weight", F),
	in_plug("coat_roughness", F),
	in_plug("coat_IOR", F),
	in_plug("coat_color", C3),
	// Sheen
	in_plug("sheen_weight", F),
	in_plug("sheen_color", C3),
	in_plug("sheen_roughness", F),
	// Subsurface
	in_plug("subsurface_weight", F),
	in_plug("subsurface_color", C3),
	in_plug("subsurface_radius", V3),
	// Alpha
	in_plug("opacity", F),
	in_plug("alpha_cutoff", F),
	in_plug("alpha_mode", I),
	in_plug("unlit", B),
	in_plug("double_sided", B),
	// UV transform
	in_plug("uv_scale", V3),
	in_plug("uv_rotation", F),
	in_plug("uv_offset", V3),
	// The material's only output is its shaded color — the node is the
	// terminal; nothing consumes it today.
	PlugDef {
		name: "out",
		dir: OUT,
		dtype: C3,
	},
];

static FLOAT_PLUGS: &[PlugDef] = &[PlugDef {
	name: "out",
	dir: OUT,
	dtype: F,
}];

static COLOR_PLUGS: &[PlugDef] = &[PlugDef {
	name: "out",
	dir: OUT,
	dtype: C3,
}];

static IMAGE_PLUGS: &[PlugDef] = &[
	PlugDef {
		name: "uv",
		dir: IN,
		dtype: V3,
	},
	// Textures output their sampled color — no separate texture dtype.
	PlugDef {
		name: "out",
		dir: OUT,
		dtype: C3,
	},
];

static UV_PLUGS: &[PlugDef] = &[PlugDef {
	name: "out",
	dir: OUT,
	dtype: V3,
}];

static ADD_PLUGS: &[PlugDef] = &[
	PlugDef {
		name: "a",
		dir: IN,
		dtype: F,
	},
	PlugDef {
		name: "b",
		dir: IN,
		dtype: F,
	},
	PlugDef {
		name: "out",
		dir: OUT,
		dtype: F,
	},
];

static MULTIPLY_PLUGS: &[PlugDef] = &[
	PlugDef {
		name: "a",
		dir: IN,
		dtype: F,
	},
	PlugDef {
		name: "b",
		dir: IN,
		dtype: F,
	},
	PlugDef {
		name: "out",
		dir: OUT,
		dtype: F,
	},
];

static MIX_PLUGS: &[PlugDef] = &[
	PlugDef {
		name: "a",
		dir: IN,
		dtype: C3,
	},
	PlugDef {
		name: "b",
		dir: IN,
		dtype: C3,
	},
	PlugDef {
		name: "t",
		dir: IN,
		dtype: F,
	},
	PlugDef {
		name: "out",
		dir: OUT,
		dtype: C3,
	},
];

static NORMALMAP_PLUGS: &[PlugDef] = &[
	PlugDef {
		name: "uv",
		dir: IN,
		dtype: V3,
	},
	PlugDef {
		name: "out",
		dir: OUT,
		dtype: V3,
	},
];

static TYPES: &[NodeTypeDesc] = &[
	NodeTypeDesc {
		type_name: "surfacematerial",
		display: "Surface Material",
		category: "Surface",
		plugs: SURFACE_PLUGS,
		// Unwired-input defaults; mirror `SurfaceMaterial::default()`.
		attrs: &[
			// Base
			c3_attr("base_color", [0.8, 0.8, 0.8]),
			f32_attr("metalness", 0.0),
			f32_attr("specular_roughness", 0.5),
			f32_attr("diffuse_roughness", 0.0),
			f32_attr("ambient_occlusion", 1.0),
			// Normal
			f32_attr("normal_scale", 1.0),
			// Specular
			f32_attr("specular_IOR", 1.5),
			f32_attr("specular_anisotropy", 0.0),
			f32_attr("specular_anisotropy_rotation", 0.0),
			c3_attr("specular_color", [1.0, 1.0, 1.0]),
			// Transmission
			f32_attr("transmission", 0.0),
			f32_attr("transmission_thickness", 0.0),
			c3_attr("transmission_color", [1.0, 1.0, 1.0]),
			f32_attr("transmission_depth", 0.0),
			// Emission
			c3_attr("emission_color", [0.0, 0.0, 0.0]),
			f32_attr("emission", 0.0),
			// Clear coat
			f32_attr("coat_weight", 0.0),
			f32_attr("coat_roughness", 0.03),
			f32_attr("coat_IOR", 1.5),
			c3_attr("coat_color", [1.0, 1.0, 1.0]),
			// Sheen
			f32_attr("sheen_weight", 0.0),
			c3_attr("sheen_color", [1.0, 1.0, 1.0]),
			f32_attr("sheen_roughness", 0.3),
			// Subsurface
			f32_attr("subsurface_weight", 0.0),
			c3_attr("subsurface_color", [1.0, 1.0, 1.0]),
			v3_attr("subsurface_radius", [1.0, 1.0, 1.0]),
			// Alpha
			f32_attr("opacity", 1.0),
			f32_attr("alpha_cutoff", 0.5),
			// AlphaMode: 0 Opaque, 1 AlphaTest, 2 Blend.
			int_attr("alpha_mode", 0),
			bool_attr("unlit", false),
			bool_attr("double_sided", false),
			// UV transform (xy of the V3 attr drives the float2 field)
			v3_attr("uv_scale", [1.0, 1.0, 0.0]),
			f32_attr("uv_rotation", 0.0),
			v3_attr("uv_offset", [0.0, 0.0, 0.0]),
		],
		singleton: false,
	},
	NodeTypeDesc {
		type_name: "float",
		display: "Float",
		category: "Constant",
		plugs: FLOAT_PLUGS,
		attrs: &[f32_attr("value", 0.0)],
		singleton: false,
	},
	NodeTypeDesc {
		type_name: "color",
		display: "Color",
		category: "Constant",
		plugs: COLOR_PLUGS,
		attrs: &[AttrDesc {
			name: "value",
			kind: AttrKind::Color3,
			default: AttrValue::V3([0.8, 0.8, 0.8]),
		}],
		singleton: false,
	},
	NodeTypeDesc {
		type_name: "image",
		display: "Image",
		category: "Texture",
		plugs: IMAGE_PLUGS,
		attrs: &[AttrDesc {
			name: "file",
			kind: AttrKind::Path,
			default: AttrValue::S(String::new()),
		}],
		singleton: false,
	},
	NodeTypeDesc {
		type_name: "normalmap",
		display: "Normal Map",
		category: "Texture",
		plugs: NORMALMAP_PLUGS,
		attrs: &[AttrDesc {
			name: "file",
			kind: AttrKind::Path,
			default: AttrValue::S(String::new()),
		}],
		singleton: false,
	},
	NodeTypeDesc {
		type_name: "uv",
		display: "UV",
		category: "Geometry",
		plugs: UV_PLUGS,
		attrs: &[],
		singleton: false,
	},
	NodeTypeDesc {
		type_name: "add",
		display: "Add",
		category: "Math",
		plugs: ADD_PLUGS,
		attrs: &[],
		singleton: false,
	},
	NodeTypeDesc {
		type_name: "multiply",
		display: "Multiply",
		category: "Math",
		plugs: MULTIPLY_PLUGS,
		attrs: &[],
		singleton: false,
	},
	NodeTypeDesc {
		type_name: "mix",
		display: "Mix",
		category: "Color",
		plugs: MIX_PLUGS,
		attrs: &[],
		singleton: false,
	},
];

/// Material node-graph domain: static type registry + dtype connection
/// rules for the surfaceshader path.
pub(in crate::editor) struct MaterialDomain;

impl MaterialDomain {
	pub(in crate::editor) fn new() -> Self {
		Self
	}
}

impl NodeDomain for MaterialDomain {
	fn types(&self) -> &[NodeTypeDesc] {
		TYPES
	}

	fn type_desc(&self, type_name: &str) -> Option<&NodeTypeDesc> {
		TYPES.iter().find(|t| t.type_name == type_name)
	}

	/// Unreal-style implicit conversion: numeric plug dtypes interconnect —
	/// `float3 → float` reads `.x`, `float → float3` broadcasts — the CPU
	/// fold (`as_f64`/`read_c3`) and the emitter's `coerce` both handle it.
	/// `Bool` stays strict (no numeric meaning).
	fn can_connect(&self, src: PinRef<'_>, dst: PinRef<'_>) -> bool {
		if !(src.dir == PlugDir::Output && dst.dir == PlugDir::Input && src.node != dst.node) {
			return false;
		}
		if src.dtype == dst.dtype {
			return true;
		}
		let numeric = |t: PlugType| !matches!(t, PlugType::Bool);
		numeric(src.dtype) && numeric(dst.dtype)
	}
}

// ── CPU fold ─────────────────────────────────────────────────────────────

use oa::render::{AlphaMode, MaterialId, SurfaceMaterial, TextureHandle};

use super::doc::{GraphCommand, GraphNode, GraphOutcome, GraphWire, NodeDocument};

/// The active `surfacematerial` — the first in document order (material
/// nodes are the graph roots; nothing upstream nominates one).
pub(in crate::editor) fn active_material(doc: &NodeDocument) -> Option<&GraphNode> {
	doc.nodes.iter().find(|n| n.type_name == "surfacematerial")
}

/// Older documents may still carry `surfaceshader` records — either a
/// pre-split material node (renamed to `surfacematerial` here) or the
/// retired shading-group terminal (dropped with its wires). Runs on graph
/// load (`sync_binding`).
pub(in crate::editor) fn migrate_doc(doc: &mut NodeDocument) {
	let legacy: Vec<u64> = doc
		.nodes
		.iter()
		.filter(|n| n.type_name == "surfaceshader")
		.filter(|n| {
			!n.attrs.is_empty()
				|| doc
					.wires
					.iter()
					.any(|w| w.src_node == n.id || (w.dst_node == n.id && w.dst_pin != "surface"))
		})
		.map(|n| n.id)
		.collect();
	for id in legacy {
		if let Some(n) = doc.find_node_mut(id) {
			n.type_name = "surfacematerial".to_owned();
		}
	}
	let terminals: Vec<u64> = doc
		.nodes
		.iter()
		.filter(|n| n.type_name == "surfaceshader")
		.map(|n| n.id)
		.collect();
	if !terminals.is_empty() {
		let _ = doc.execute(GraphCommand::RemoveNodes { ids: terminals });
	}
}

/// Attr seed list mapping a `SurfaceMaterial` onto a `surfacematerial`
/// node — every lobe plus the `material` name tag used for dedup.
pub(in crate::editor) fn surface_attrs(
	surface: &SurfaceMaterial,
	material_name: &str,
	material_id: MaterialId,
) -> Vec<(String, AttrValue)> {
	let f = |v: f32| AttrValue::F(v as f64);
	let v3 = |c: [f32; 3]| AttrValue::V3([c[0] as f64, c[1] as f64, c[2] as f64]);
	let v2 = |c: [f32; 2]| AttrValue::V3([c[0] as f64, c[1] as f64, 0.0]);
	let alpha_mode = match surface.alpha_mode {
		AlphaMode::AlphaTest => 1,
		AlphaMode::Blend => 2,
		AlphaMode::Opaque => 0,
	};
	vec![
		(
			"material".to_owned(),
			AttrValue::S(material_name.to_owned()),
		),
		// Hidden: which scene material this network owns — the fold writes
		// each tagged node's subgraph back to its material.
		("material_id".to_owned(), AttrValue::I(material_id.0 as i64)),
		("base_color".to_owned(), v3(surface.base_color)),
		("metalness".to_owned(), f(surface.metalness)),
		("specular_roughness".to_owned(), f(surface.roughness)),
		("diffuse_roughness".to_owned(), f(surface.diffuse_roughness)),
		("ambient_occlusion".to_owned(), f(1.0)),
		("normal_scale".to_owned(), f(surface.normal_scale)),
		("specular_IOR".to_owned(), f(surface.specular_ior)),
		(
			"specular_anisotropy".to_owned(),
			f(surface.specular_anisotropy),
		),
		(
			"specular_anisotropy_rotation".to_owned(),
			f(surface.specular_anisotropy_rotation),
		),
		("specular_color".to_owned(), v3(surface.specular_color)),
		("transmission".to_owned(), f(surface.transmission_weight)),
		(
			"transmission_thickness".to_owned(),
			f(surface.transmission_thickness),
		),
		(
			"transmission_color".to_owned(),
			v3(surface.transmission_color),
		),
		(
			"transmission_depth".to_owned(),
			f(surface.transmission_depth),
		),
		("emission_color".to_owned(), v3(surface.emission_color)),
		("emission".to_owned(), f(surface.emission_scale)),
		("coat_weight".to_owned(), f(surface.coat_weight)),
		("coat_roughness".to_owned(), f(surface.coat_roughness)),
		("coat_IOR".to_owned(), f(surface.coat_ior)),
		("coat_color".to_owned(), v3(surface.coat_color)),
		("sheen_weight".to_owned(), f(surface.sheen_weight)),
		("sheen_color".to_owned(), v3(surface.sheen_color)),
		("sheen_roughness".to_owned(), f(surface.sheen_roughness)),
		("subsurface_weight".to_owned(), f(surface.subsurface_weight)),
		("subsurface_color".to_owned(), v3(surface.subsurface_color)),
		(
			"subsurface_radius".to_owned(),
			v3(surface.subsurface_radius),
		),
		("opacity".to_owned(), f(surface.opacity)),
		("alpha_cutoff".to_owned(), f(surface.alpha_cutoff)),
		("alpha_mode".to_owned(), AttrValue::I(alpha_mode)),
		("unlit".to_owned(), AttrValue::B(surface.unlit)),
		(
			"double_sided".to_owned(),
			AttrValue::B(surface.double_sided),
		),
		("uv_scale".to_owned(), v2(surface.uv_scale)),
		("uv_rotation".to_owned(), f(surface.uv_rotation)),
		("uv_offset".to_owned(), v2(surface.uv_offset)),
	]
}

/// Build a fresh document for `surface`: a `surfacematerial` node seeded
/// with every lobe attr plus `image`/`normalmap` nodes for its texture
/// handles. This is the editable graph form of an imported material —
/// used when the bound material carries no persisted `OAGRAPH1:` text so
/// binding no longer folds defaults over real values.
/// Seed a `surfacematerial` node (plus texture network) for `surface`
/// into `doc` — the work area may already hold other materials' networks;
/// ids are returned for selection. The `material_id` attr tags the node
/// so the per-material fold writes this subgraph back to its material.
pub(in crate::editor) fn seed_material_network(
	doc: &mut NodeDocument,
	surface: &SurfaceMaterial,
	material_name: &str,
	material_id: MaterialId,
	texture_paths: &[String],
	pos: [f32; 2],
) -> Vec<u64> {
	let Ok(GraphOutcome::Created(node_id)) = doc.execute(GraphCommand::AddNode {
		type_name: "surfacematerial".to_owned(),
		display_name: if material_name.is_empty() {
			"Surface Material".to_owned()
		} else {
			material_name.to_owned()
		},
		pos,
		attrs: surface_attrs(surface, material_name, material_id),
	}) else {
		return Vec::new();
	};
	let mut ids = vec![node_id];
	ids.extend(texture_nodes(
		doc,
		surface,
		texture_paths,
		node_id,
		[pos[0] - 280.0, pos[1]],
	));
	ids
}

/// Spawn `image`/`normalmap` nodes for every imported texture handle on
/// `surface`, wired into the matching `material_id` input pins (using `.r`/`.g`/`.b`
/// channel wires for packed ORM and single-channel PBR maps); returns the
/// created node ids. Shared handles (e.g. a glTF ORM map driving roughness,
/// metalness, and occlusion) deduplicate onto a single `image` node.
pub(in crate::editor) fn texture_nodes(
	doc: &mut NodeDocument,
	surface: &SurfaceMaterial,
	texture_paths: &[String],
	material_id: u64,
	pos: [f32; 2],
) -> Vec<u64> {
	let mut seeds: Vec<(TextureHandle, &str, &str, &str, &str)> = Vec::new();
	if let Some(h) = surface.base_color_texture {
		seeds.push((h, "image", "out", "base_color", "Base Color"));
	}
	if let Some(h) = surface.metalness_texture {
		seeds.push((h, "image", "out.r", "metalness", "Metalness"));
	} else if let Some(h) = surface.orm_texture {
		seeds.push((h, "image", "out.b", "metalness", "ORM"));
	}
	if let Some(h) = surface.roughness_texture {
		seeds.push((h, "image", "out.r", "specular_roughness", "Roughness"));
	} else if let Some(h) = surface.orm_texture {
		seeds.push((h, "image", "out.g", "specular_roughness", "ORM"));
	}
	if let Some(h) = surface.occlusion_texture {
		seeds.push((h, "image", "out.r", "ambient_occlusion", "Occlusion"));
	}
	if let Some(h) = surface.normal_texture {
		seeds.push((h, "normalmap", "out", "normal", "Normal Map"));
	}
	if let Some(h) = surface.transmission_texture {
		seeds.push((h, "image", "out.r", "transmission", "Transmission"));
	}
	if let Some(h) = surface.thickness_texture {
		seeds.push((h, "image", "out.g", "transmission_thickness", "Thickness"));
	}
	if let Some(h) = surface.emission_texture {
		seeds.push((h, "image", "out", "emission_color", "Emission"));
	}
	if let Some(h) = surface.coat_weight_texture {
		seeds.push((h, "image", "out.r", "coat_weight", "Coat Weight"));
	}
	if let Some(h) = surface.coat_roughness_texture {
		seeds.push((h, "image", "out.g", "coat_roughness", "Coat Roughness"));
	}
	if let Some(h) = surface.opacity_texture {
		seeds.push((h, "image", "out.r", "opacity", "Opacity"));
	}

	let mut created = Vec::new();
	let mut by_key: std::collections::HashMap<(TextureHandle, &str), u64> =
		std::collections::HashMap::new();
	for (handle, type_name, src_pin, dst_pin, fallback) in seeds {
		let id = if let Some(&existing) = by_key.get(&(handle, type_name)) {
			existing
		} else {
			let label = handle
				.0
				.checked_sub(1)
				.and_then(|i| texture_paths.get(i as usize))
				.cloned()
				.unwrap_or_default();
			let display = label
				.rsplit(['/', '\\'])
				.next()
				.filter(|s| !s.is_empty())
				.unwrap_or(fallback)
				.to_owned();
			let row = created.len() as f32;
			let Ok(GraphOutcome::Created(id)) = doc.execute(GraphCommand::AddNode {
				type_name: type_name.to_owned(),
				display_name: display,
				pos: [pos[0], pos[1] + row * 140.0],
				attrs: vec![
					("file".to_owned(), AttrValue::S(label)),
					("texture".to_owned(), AttrValue::I(handle.0 as i64)),
				],
			}) else {
				continue;
			};
			by_key.insert((handle, type_name), id);
			created.push(id);
			id
		};
		let _ = doc.execute(GraphCommand::Connect {
			wire: GraphWire {
				src_node: id,
				src_pin: src_pin.to_owned(),
				dst_node: material_id,
				dst_pin: dst_pin.to_owned(),
			},
		});
	}
	created
}

/// Cycle depth guard — the command layer rejects self-links, but undo states
/// or a pasted fragment can still form a loop.
const EVAL_DEPTH_MAX: u32 = 32;

/// Node attr value, falling back to the type-descriptor default.
fn attr_or_default(node: &GraphNode, desc: &NodeTypeDesc, name: &str) -> AttrValue {
	node
		.attrs
		.get(name)
		.cloned()
		.or_else(|| {
			desc
				.attrs
				.iter()
				.find(|a| a.name == name)
				.map(|a| a.default.clone())
		})
		.unwrap_or(AttrValue::F(0.0))
}

/// Attribute value on a math node's input pin: wired output, else `fallback`.
fn pin_f64(
	doc: &NodeDocument,
	domain: &dyn NodeDomain,
	node_id: u64,
	pin: &str,
	fallback: f64,
	depth: u32,
) -> f64 {
	doc
		.input_wire(node_id, pin)
		.and_then(|w| eval_output(doc, domain, w.src_node, &w.src_pin, depth + 1))
		.map(|v| v.as_f64())
		.unwrap_or(fallback)
}

fn pin_v3(
	doc: &NodeDocument,
	domain: &dyn NodeDomain,
	node_id: u64,
	pin: &str,
	fallback: [f64; 3],
	depth: u32,
) -> [f64; 3] {
	if let Some(w) = doc.input_wire(node_id, pin) {
		return eval_output(doc, domain, w.src_node, &w.src_pin, depth + 1)
			.map(|v| match v {
				AttrValue::V3(c) => c,
				other => [other.as_f64(); 3],
			})
			.unwrap_or(fallback);
	}
	let mut out = fallback;
	for (ch, slot) in out.iter_mut().enumerate() {
		let ch_pin = channel_pin_name(pin, ch);
		if let Some(w) = doc.input_wire(node_id, &ch_pin)
			&& let Some(v) = eval_output(doc, domain, w.src_node, &w.src_pin, depth + 1)
		{
			*slot = v.as_f64();
		}
	}
	out
}

/// Evaluate a node's output pin to a constant [`AttrValue`]; `None` for ops
/// without a CPU value (image/uv/normalmap — texture admission belongs to
/// the emit path). Supports `.r`/`.g`/`.b` sub-channel extraction on `Color3`
/// outputs.
fn eval_output(
	doc: &NodeDocument,
	domain: &dyn NodeDomain,
	node_id: u64,
	pin: &str,
	depth: u32,
) -> Option<AttrValue> {
	if depth > EVAL_DEPTH_MAX {
		return None;
	}
	let node = doc.find_node(node_id)?;
	if node.bypass {
		return None;
	}
	let desc = domain.type_desc(&node.type_name)?;
	let base = match node.type_name.as_str() {
		"float" | "color" => Some(attr_or_default(node, desc, "value")),
		"add" => Some(AttrValue::F(
			pin_f64(doc, domain, node_id, "a", 0.0, depth)
				+ pin_f64(doc, domain, node_id, "b", 0.0, depth),
		)),
		"multiply" => Some(AttrValue::F(
			pin_f64(doc, domain, node_id, "a", 0.0, depth)
				* pin_f64(doc, domain, node_id, "b", 1.0, depth),
		)),
		"mix" => {
			let a = pin_v3(doc, domain, node_id, "a", [0.0; 3], depth);
			let b = pin_v3(doc, domain, node_id, "b", [0.0; 3], depth);
			let t = pin_f64(doc, domain, node_id, "t", 0.5, depth);
			Some(AttrValue::V3(std::array::from_fn(|i| {
				a[i] + (b[i] - a[i]) * t
			})))
		}
		_ => None,
	}?;
	if let Some((_, ch)) = split_channel_pin(pin) {
		return Some(match base {
			AttrValue::V3(c) => AttrValue::F(c[ch]),
			other => AttrValue::F(other.as_f64()),
		});
	}
	Some(base)
}

/// Fold the material graph into the flat [`SurfaceMaterial`] record — the
/// viewport's pre-JIT fallback view of the graph. Wired inputs evaluate
/// their upstream constants; unwired inputs read the terminal's attrs.
/// Fold one `surfacematerial` node's wired inputs into a flat record —
/// the work area may hold several material networks, each folding its
/// own subgraph back to the material its `material_id` attr names.
pub(in crate::editor) fn eval_material_node(
	doc: &NodeDocument,
	domain: &dyn NodeDomain,
	surf_id: u64,
) -> SurfaceMaterial {
	let mut mat = SurfaceMaterial::default();
	let Some(surf) = doc.find_node(surf_id) else {
		return mat;
	};
	let Some(desc) = domain.type_desc(&surf.type_name) else {
		return mat;
	};
	let read_f = |pin: &str| -> f64 {
		doc
			.input_wire(surf_id, pin)
			.and_then(|w| eval_output(doc, domain, w.src_node, &w.src_pin, 0))
			.map(|v| v.as_f64())
			.unwrap_or_else(|| attr_or_default(surf, desc, pin).as_f64())
	};
	let read_c3 = |pin: &str, fallback: [f32; 3]| -> [f32; 3] {
		let base = match attr_or_default(surf, desc, pin) {
			AttrValue::V3(c) => [c[0] as f32, c[1] as f32, c[2] as f32],
			_ => fallback,
		};
		if let Some(w) = doc.input_wire(surf_id, pin) {
			return eval_output(doc, domain, w.src_node, &w.src_pin, 0)
				.map(|v| match v {
					AttrValue::V3(c) => [c[0] as f32, c[1] as f32, c[2] as f32],
					other => [other.as_f64() as f32; 3],
				})
				.unwrap_or(base);
		}
		let mut out = base;
		for (ch, slot) in out.iter_mut().enumerate() {
			let ch_pin = channel_pin_name(pin, ch);
			if let Some(w) = doc.input_wire(surf_id, &ch_pin)
				&& let Some(v) = eval_output(doc, domain, w.src_node, &w.src_pin, 0)
			{
				*slot = v.as_f64() as f32;
			}
		}
		out
	};
	let read_v2 = |pin: &str, fallback: [f32; 2]| -> [f32; 2] {
		let c = read_c3(pin, [fallback[0], fallback[1], 0.0]);
		[c[0], c[1]]
	};
	let read_b = |pin: &str| -> bool { read_f(pin) != 0.0 };
	// Base
	mat.base_color = read_c3("base_color", mat.base_color);
	mat.metalness = read_f("metalness") as f32;
	mat.roughness = read_f("specular_roughness") as f32;
	mat.diffuse_roughness = read_f("diffuse_roughness") as f32;
	// Normal
	mat.normal_scale = read_f("normal_scale") as f32;
	// Specular
	mat.specular_ior = read_f("specular_IOR") as f32;
	mat.specular_anisotropy = read_f("specular_anisotropy") as f32;
	mat.specular_anisotropy_rotation = read_f("specular_anisotropy_rotation") as f32;
	mat.specular_color = read_c3("specular_color", mat.specular_color);
	// Transmission
	mat.transmission_weight = read_f("transmission") as f32;
	mat.transmission_thickness = read_f("transmission_thickness") as f32;
	mat.transmission_color = read_c3("transmission_color", mat.transmission_color);
	mat.transmission_depth = read_f("transmission_depth") as f32;
	// Emission
	mat.emission_color = read_c3("emission_color", mat.emission_color);
	mat.emission_scale = read_f("emission") as f32;
	// Clear coat
	mat.coat_weight = read_f("coat_weight") as f32;
	mat.coat_roughness = read_f("coat_roughness") as f32;
	mat.coat_ior = read_f("coat_IOR") as f32;
	mat.coat_color = read_c3("coat_color", mat.coat_color);
	// Sheen
	mat.sheen_weight = read_f("sheen_weight") as f32;
	mat.sheen_color = read_c3("sheen_color", mat.sheen_color);
	mat.sheen_roughness = read_f("sheen_roughness") as f32;
	// Subsurface
	mat.subsurface_weight = read_f("subsurface_weight") as f32;
	mat.subsurface_color = read_c3("subsurface_color", mat.subsurface_color);
	mat.subsurface_radius = read_c3("subsurface_radius", mat.subsurface_radius);
	// Alpha
	mat.opacity = read_f("opacity") as f32;
	mat.alpha_cutoff = read_f("alpha_cutoff") as f32;
	mat.alpha_mode = match read_f("alpha_mode") as i64 {
		1 => AlphaMode::AlphaTest,
		2 => AlphaMode::Blend,
		_ => AlphaMode::Opaque,
	};
	mat.unlit = read_b("unlit");
	mat.double_sided = read_b("double_sided");
	// UV transform
	mat.uv_scale = read_v2("uv_scale", mat.uv_scale);
	mat.uv_rotation = read_f("uv_rotation") as f32;
	mat.uv_offset = read_v2("uv_offset", mat.uv_offset);
	// Direct image/normalmap feeds with default UVs bind straight to the
	// stock PBR texture slots (pre-JIT fallback & stock shader slots);
	// channel-extracted, custom-UV, or math networks also emit through
	// `emit_node_shader`.
	mat.base_color_texture = wired_texture(doc, surf_id, "base_color", "image");
	mat.normal_texture = wired_texture(doc, surf_id, "normal", "normalmap");
	mat.emission_texture = wired_texture(doc, surf_id, "emission_color", "image");
	let rough_pin = wired_texture_pin(doc, surf_id, "specular_roughness", "image");
	let metal_pin = wired_texture_pin(doc, surf_id, "metalness", "image");
	if let (Some((rh, Some(1))), Some((mh, Some(2)))) = (rough_pin, metal_pin)
		&& rh == mh
	{
		mat.orm_texture = Some(rh);
	} else {
		if let Some((h, None | Some(0))) = rough_pin {
			mat.roughness_texture = Some(h);
		}
		if let Some((h, None | Some(0))) = metal_pin {
			mat.metalness_texture = Some(h);
		}
	}
	mat.occlusion_texture = wired_texture_pin(doc, surf_id, "ambient_occlusion", "image")
		.filter(|&(_, ch)| matches!(ch, None | Some(0)))
		.map(|(h, _)| h);
	mat.transmission_texture = wired_texture_pin(doc, surf_id, "transmission", "image")
		.filter(|&(_, ch)| matches!(ch, None | Some(0)))
		.map(|(h, _)| h);
	mat.thickness_texture = wired_texture_pin(doc, surf_id, "transmission_thickness", "image")
		.filter(|&(_, ch)| ch == Some(1))
		.map(|(h, _)| h);
	mat.coat_weight_texture = wired_texture_pin(doc, surf_id, "coat_weight", "image")
		.filter(|&(_, ch)| matches!(ch, None | Some(0)))
		.map(|(h, _)| h);
	mat.coat_roughness_texture = wired_texture_pin(doc, surf_id, "coat_roughness", "image")
		.filter(|&(_, ch)| ch == Some(1))
		.map(|(h, _)| h);
	mat.opacity_texture = wired_texture_pin(doc, surf_id, "opacity", "image")
		.filter(|&(_, ch)| matches!(ch, None | Some(0)))
		.map(|(h, _)| h);
	mat
}

/// [`TextureHandle`] stored on a direct, default-UV whole-output texture node
/// wired into `pin`, if any.
fn wired_texture(
	doc: &NodeDocument,
	node_id: u64,
	pin: &str,
	expected_type: &str,
) -> Option<TextureHandle> {
	let (handle, ch) = wired_texture_pin(doc, node_id, pin, expected_type)?;
	ch.is_none().then_some(handle)
}

/// `(TextureHandle, optional RGB channel index)` stored on a direct,
/// default-UV texture node wired into `pin`, if any.
fn wired_texture_pin(
	doc: &NodeDocument,
	node_id: u64,
	pin: &str,
	expected_type: &str,
) -> Option<(TextureHandle, Option<usize>)> {
	let wire = doc.input_wire(node_id, pin)?;
	let ch = split_channel_pin(&wire.src_pin).map(|(_, c)| c);
	let node = doc.find_node(wire.src_node)?;
	if node.type_name != expected_type || node.bypass || doc.input_wire(node.id, "uv").is_some() {
		return None;
	}
	match node.attrs.get("texture") {
		Some(AttrValue::I(v)) if *v > 0 => Some((TextureHandle(*v as u64), ch)),
		_ => None,
	}
}
