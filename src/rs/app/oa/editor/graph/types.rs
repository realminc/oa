//! Domain-agnostic node-graph types shared by every editor graph canvas.
//!
//! Mirrors the plug/type contract in `Schema/graph.capnp` and the
//! `OaEditorNodeTypeDesc` registry from the C++ editor: a domain registers
//! [`NodeTypeDesc`] descriptors, the canvas draws and connects plugs by
//! [`PlugType`], and per-node attribute descriptors drive editing.

/// Socket data type carried by a plug. Drives plug color and connection
/// validation through [`NodeDomain::can_connect`]. The full vocabulary is
/// declared up front; later domains (DG, anim) construct the rest.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) enum PlugType {
	Float,
	Int,
	Bool,
	Color3,
	Vector3,
}

/// Plug direction on a node.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PlugDir {
	Input,
	Output,
}

/// One statically declared plug on a node type.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlugDef {
	pub name: &'static str,
	pub dir: PlugDir,
	pub dtype: PlugType,
}

/// Typed node attribute value (attrs are the non-wired inputs of a node).
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum AttrValue {
	F(f64),
	I(i64),
	B(bool),
	V3([f64; 3]),
	S(String),
}

impl AttrValue {
	/// Numeric view used by CPU-fold material evaluation.
	#[allow(dead_code)]
	pub(crate) fn as_f64(&self) -> f64 {
		match self {
			Self::F(v) => *v,
			Self::I(v) => *v as f64,
			Self::B(v) => f64::from(*v as u8),
			_ => 0.0,
		}
	}
}

/// Declared attribute kind; pairs with [`AttrDesc::default`].
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AttrKind {
	Float,
	Int,
	Bool,
	Color3,
	/// 3-component vector (V3-backed; not displayed as a color).
	Vector3,
	Text,
	Path,
}

/// One editable attribute slot on a node type. Read by the properties
/// integration (attr editing lands with the emit phase).
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct AttrDesc {
	pub name: &'static str,
	pub kind: AttrKind,
	pub default: AttrValue,
}

/// Node body view mode, cycled by `1`/`2`/`3`/`0` in the canvas.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ViewMode {
	Simple,
	Connected,
	Full,
}

impl ViewMode {
	pub(crate) fn next(self) -> Self {
		match self {
			Self::Simple => Self::Connected,
			Self::Connected => Self::Full,
			Self::Full => Self::Simple,
		}
	}
}

/// Human-readable plug/attr label — `base_color` → `Base Color`,
/// `uv_scale` → `UV Scale`, `specular_IOR` → `Specular IOR`. Internal names
/// stay `snake_case`; only display goes through here.
pub(crate) fn plug_label(name: &str) -> String {
	name
		.split('_')
		.map(|word| {
			if word.eq_ignore_ascii_case("uv") {
				return "UV".to_owned();
			}
			if word.eq_ignore_ascii_case("ior") {
				return "IOR".to_owned();
			}
			let mut chars = word.chars();
			match chars.next() {
				Some(first) => first.to_uppercase().chain(chars).collect(),
				None => String::new(),
			}
		})
		.collect::<Vec<_>>()
		.join(" ")
}

/// Static descriptor for one creatable node type, registered by the domain.
#[derive(Clone, Debug)]
pub(crate) struct NodeTypeDesc {
	/// Stable type id used in serialization and commands.
	pub type_name: &'static str,
	/// Human-readable label shown on the node and in the palette.
	pub display: &'static str,
	/// Palette group (e.g. "Texture", "Math", "Surface").
	pub category: &'static str,
	/// Statically declared plugs in draw order (inputs left, outputs right).
	pub plugs: &'static [PlugDef],
	/// Editable attribute slots (read once attr editing lands).
	#[allow(dead_code)]
	pub attrs: &'static [AttrDesc],
	/// Only one node of a singleton type may exist per document.
	pub singleton: bool,
}

/// RGB channel descriptors for expandable [`PlugType::Color3`] plugs:
/// `(wire suffix, display label, component index)`.
pub(crate) const RGB_CHANNELS: [(&str, &str, usize); 3] =
	[("r", "R", 0), ("g", "G", 1), ("b", "B", 2)];

/// Split a channel pin such as `"base_color.g"` into `Some(("base_color", 1))`.
/// Returns `None` for non-channel pin names.
pub(crate) fn split_channel_pin(pin: &str) -> Option<(&str, usize)> {
	let (base, ch) = pin.rsplit_once('.')?;
	let idx = match ch {
		"r" => 0,
		"g" => 1,
		"b" => 2,
		_ => return None,
	};
	Some((base, idx))
}

/// Build the canonical channel pin name `"<base>.r|g|b"`.
pub(crate) fn channel_pin_name(base: &str, ch: usize) -> String {
	let suffix = match ch {
		0 => "r",
		1 => "g",
		_ => "b",
	};
	format!("{base}.{suffix}")
}

/// Resolve a pin name — either a declared plug on `desc` or a `.r`/`.g`/`.b`
/// sub-channel of a [`PlugType::Color3`] plug — into `(dir, dtype)`.
pub(crate) fn resolve_plug(desc: &NodeTypeDesc, name: &str) -> Option<(PlugDir, PlugType)> {
	if let Some(p) = desc.plugs.iter().find(|p| p.name == name) {
		return Some((p.dir, p.dtype));
	}
	let (base, _) = split_channel_pin(name)?;
	let p = desc
		.plugs
		.iter()
		.find(|p| p.name == base && p.dtype == PlugType::Color3)?;
	Some((p.dir, PlugType::Float))
}

/// One resolved plug instance on a document node.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PinRef<'a> {
	pub node: u64,
	pub name: &'a str,
	pub dir: PlugDir,
	pub dtype: PlugType,
}

/// Domain adapter: supplies the node-type registry and connection rules for
/// one canvas. Material graphs are the first domain; anim/DG graphs reuse the
/// same canvas and document machinery.
pub(crate) trait NodeDomain {
	/// All creatable types, in palette order.
	fn types(&self) -> &[NodeTypeDesc];
	/// Resolve a type by name (must cover every type the document can hold).
	fn type_desc(&self, type_name: &str) -> Option<&NodeTypeDesc>;
	/// Whether `src` (an output pin) may drive `dst` (an input pin).
	fn can_connect(&self, src: PinRef<'_>, dst: PinRef<'_>) -> bool {
		src.dir == PlugDir::Output
			&& dst.dir == PlugDir::Input
			&& src.node != dst.node
			&& src.dtype == dst.dtype
	}
}
