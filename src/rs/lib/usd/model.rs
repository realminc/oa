//! Shared in-memory representation of a parsed OpenUSD layer (`.usdc` or `.usda`).

use std::collections::HashMap;

use crate::vlm::{Mat4, Mat4d, Quat};

/// OpenUSD spec kind (`SdfSpecType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsdSpecType {
	Attribute,
	Connection,
	Expression,
	Mapper,
	MapperArg,
	Prim,
	PseudoRoot,
	Relationship,
	RelationshipTarget,
	Variant,
	VariantSet,
	Unknown,
}

impl UsdSpecType {
	pub(crate) fn from_u32(v: u32) -> Self {
		match v {
			1 => Self::Attribute,
			2 => Self::Connection,
			3 => Self::Expression,
			4 => Self::Mapper,
			5 => Self::MapperArg,
			6 => Self::Prim,
			7 => Self::PseudoRoot,
			8 => Self::Relationship,
			9 => Self::RelationshipTarget,
			10 => Self::Variant,
			11 => Self::VariantSet,
			_ => Self::Unknown,
		}
	}
}

/// An asset reference arc (`SdfReference` / `SdfPayload`): an asset path plus
/// an optional target prim path (`@asset.usd@</root/prim>`).
#[derive(Clone, Debug, PartialEq)]
pub struct UsdReference {
	pub asset_path: String,
	pub prim_path: String,
}

/// Which list-edit op a `ListOp` slot carries (`SdfListOpType` on the wire).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListOpKind {
	None,
	Prepend,
	Append,
	Add,
	Delete,
	Ordered,
}

/// `Sdf*ListOp` — preserves authored list-edit operations so layering ops
/// (`prepend`, `append`, `add`, `delete`, `ordered`, `explicit`) survive
/// parsing and re-emission instead of being flattened away.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UsdListOp {
	pub explicit_items: Vec<UsdValue>,
	pub prepended_items: Vec<UsdValue>,
	pub appended_items: Vec<UsdValue>,
	pub added_items: Vec<UsdValue>,
	pub deleted_items: Vec<UsdValue>,
	pub ordered_items: Vec<UsdValue>,
}

impl UsdListOp {
	/// Effective items for a single-layer view: explicit items win outright;
	/// otherwise prepended then appended items minus deleted ones.
	pub fn effective_items(&self) -> Vec<&UsdValue> {
		if !self.explicit_items.is_empty() {
			return self.explicit_items.iter().collect();
		}
		let mut out: Vec<&UsdValue> = self.prepended_items.iter().collect();
		out.extend(self.appended_items.iter());
		out.retain(|v| !self.deleted_items.contains(v));
		out
	}

	pub fn slot_mut(&mut self, kind: ListOpKind) -> &mut Vec<UsdValue> {
		match kind {
			ListOpKind::None => &mut self.explicit_items,
			ListOpKind::Prepend => &mut self.prepended_items,
			ListOpKind::Append => &mut self.appended_items,
			ListOpKind::Add => &mut self.added_items,
			ListOpKind::Delete => &mut self.deleted_items,
			ListOpKind::Ordered => &mut self.ordered_items,
		}
	}
}

/// Typed value stored in a USD spec field.
#[derive(Clone, Debug, PartialEq)]
pub enum UsdValue {
	/// Authored `None` — blocks/inherits removal or an unset value.
	None,
	Bool(bool),
	Int(i32),
	UInt(u32),
	Int64(i64),
	Float(f32),
	Double(f64),
	String(String),
	Token(String),
	AssetPath(String),
	/// A single reference/payload arc (`@asset.usd@</prim>`).
	Reference(UsdReference),
	/// A list of reference/payload arcs.
	ReferenceArray(Vec<UsdReference>),
	/// An ordered metadata dictionary (`{ string k = v, ... }`) such as
	/// `customData`, `variants`, or `assetInfo`.
	Dictionary(Vec<(String, UsdValue)>),
	/// A list-edit field preserving authored op structure.
	ListOp(UsdListOp),
	Vec2f([f32; 2]),
	Vec3f([f32; 3]),
	Vec4f([f32; 4]),
	Vec2d([f64; 2]),
	Vec3d([f64; 3]),
	Vec4d([f64; 4]),
	/// Quaternion stored as `(x, y, z, w)` in OA convention (converted from USD `(real, i, j, k)`).
	Quatf([f32; 4]),
	/// 4×4 row-vector matrix (matching both OpenUSD `GfMatrix4d` and OA `Mat4`).
	Matrix4d([[f64; 4]; 4]),
	IntArray(Vec<i32>),
	FloatArray(Vec<f32>),
	DoubleArray(Vec<f64>),
	TokenArray(Vec<String>),
	StringArray(Vec<String>),
	Vec2fArray(Vec<[f32; 2]>),
	Vec3fArray(Vec<[f32; 3]>),
	/// Array of quaternions stored as `[x, y, z, w]` in OA convention (converted from USD `(real, i, j, k)`).
	QuatfArray(Vec<[f32; 4]>),
	/// Array of 4×4 row-vector matrices (OpenUSD `matrix4d[]`).
	Matrix4dArray(Vec<[[f64; 4]; 4]>),
	PathList(Vec<String>),
	/// A single `SdfPath` list-edit element (`</prim/path>`) inside a `ListOp`.
	Path(String),
	/// `asset[]` attribute values and `subLayers` — asset paths emitted with
	/// `@…@` quoting.
	AssetPathArray(Vec<String>),
	TimeSamples(Vec<(f64, UsdValue)>),
	Other,
}

impl UsdValue {
	pub fn as_f32(&self) -> Option<f32> {
		match *self {
			Self::Float(v) => Some(v),
			Self::Double(v) => Some(v as f32),
			Self::Int(v) => Some(v as f32),
			Self::UInt(v) => Some(v as f32),
			Self::Bool(v) => Some(if v { 1.0 } else { 0.0 }),
			_ => None,
		}
	}

	pub fn as_f64(&self) -> Option<f64> {
		match *self {
			Self::Double(v) => Some(v),
			Self::Float(v) => Some(f64::from(v)),
			Self::Int(v) => Some(f64::from(v)),
			Self::Int64(v) => Some(v as f64),
			_ => None,
		}
	}

	pub fn as_i32(&self) -> Option<i32> {
		match *self {
			Self::Int(v) => Some(v),
			Self::UInt(v) => i32::try_from(v).ok(),
			Self::Int64(v) => i32::try_from(v).ok(),
			Self::Bool(v) => Some(i32::from(v)),
			_ => None,
		}
	}

	pub fn as_bool(&self) -> Option<bool> {
		match *self {
			Self::Bool(v) => Some(v),
			Self::Int(v) => Some(v != 0),
			_ => None,
		}
	}

	pub fn as_int_array(&self) -> Option<&[i32]> {
		match self {
			Self::IntArray(v) => Some(v.as_slice()),
			_ => None,
		}
	}

	pub fn as_f32_array(&self) -> Option<&[f32]> {
		match self {
			Self::FloatArray(v) => Some(v.as_slice()),
			_ => None,
		}
	}

	pub fn as_str(&self) -> Option<&str> {
		match self {
			Self::Token(s) | Self::String(s) | Self::AssetPath(s) => Some(s.as_str()),
			_ => None,
		}
	}

	pub fn as_vec2(&self) -> Option<[f32; 2]> {
		match *self {
			Self::Vec2f(v) => Some(v),
			Self::Vec2d(v) => Some([v[0] as f32, v[1] as f32]),
			_ => None,
		}
	}

	pub fn as_vec3(&self) -> Option<[f32; 3]> {
		match *self {
			Self::Vec3f(v) => Some(v),
			Self::Vec3d(v) => Some([v[0] as f32, v[1] as f32, v[2] as f32]),
			_ => None,
		}
	}

	pub fn as_vec4(&self) -> Option<[f32; 4]> {
		match *self {
			Self::Vec4f(v) => Some(v),
			Self::Vec4d(v) => Some([v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32]),
			_ => None,
		}
	}

	/// `quatf` as an OA `Quat` — the stored `(x, y, z, w)` order is already OA's.
	pub fn as_quat(&self) -> Option<Quat> {
		match *self {
			Self::Quatf([x, y, z, w]) => Some(Quat { x, y, z, w }),
			_ => None,
		}
	}

	/// `matrix4d` narrowed to single precision, matching `as_vec3`.
	pub fn as_mat4(&self) -> Option<Mat4> {
		self.as_mat4d().map(Mat4d::cast)
	}

	/// `matrix4d` at full double precision.
	pub fn as_mat4d(&self) -> Option<Mat4d> {
		match *self {
			Self::Matrix4d(rows) => Some(Mat4d { m: rows }),
			_ => None,
		}
	}

	/// Flatten a token/string list — plain arrays or a `ListOp`'s effective
	/// items — into owned strings.
	pub fn as_string_list(&self) -> Option<Vec<String>> {
		match self {
			Self::TokenArray(v) | Self::StringArray(v) | Self::AssetPathArray(v) => Some(v.clone()),
			Self::ListOp(op) => Some(
				op.effective_items()
					.into_iter()
					.filter_map(|v| v.as_str().map(str::to_owned))
					.collect(),
			),
			_ => None,
		}
	}

	pub fn as_tokens(&self) -> Option<&[String]> {
		match self {
			Self::TokenArray(v) | Self::StringArray(v) => Some(v.as_slice()),
			_ => None,
		}
	}

	/// Flatten a path list — bare `Path`, plain `PathList`, or a `ListOp`'s
	/// effective items.
	pub fn as_path_list(&self) -> Option<Vec<String>> {
		match self {
			Self::Path(p) => Some(vec![p.clone()]),
			Self::PathList(v) => Some(v.clone()),
			Self::ListOp(op) => Some(
				op.effective_items()
					.into_iter()
					.filter_map(|v| match v {
						Self::Path(p) => Some(vec![p.clone()]),
						Self::PathList(p) => Some(p.clone()),
						_ => None,
					})
					.flatten()
					.collect(),
			),
			_ => None,
		}
	}

	pub fn as_paths(&self) -> Option<&[String]> {
		match self {
			Self::PathList(v) => Some(v.as_slice()),
			_ => None,
		}
	}

	pub fn as_vec3_array(&self) -> Option<&[[f32; 3]]> {
		match self {
			Self::Vec3fArray(v) => Some(v.as_slice()),
			_ => None,
		}
	}

	pub fn as_quat_array(&self) -> Option<&[[f32; 4]]> {
		match self {
			Self::QuatfArray(v) => Some(v.as_slice()),
			_ => None,
		}
	}

	pub fn as_matrix4d_array(&self) -> Option<&[[[f64; 4]; 4]]> {
		match self {
			Self::Matrix4dArray(v) => Some(v.as_slice()),
			_ => None,
		}
	}
}

/// One prim, attribute, or relationship specification at a canonical `SdfPath`.
#[derive(Clone, Debug)]
pub struct UsdSpec {
	pub spec_type: UsdSpecType,
	pub fields: HashMap<String, UsdValue>,
}

impl UsdSpec {
	pub(crate) fn new(spec_type: UsdSpecType) -> Self {
		Self {
			spec_type,
			fields: HashMap::new(),
		}
	}

	pub fn field(&self, name: &str) -> Option<&UsdValue> {
		self.fields.get(name)
	}

	/// Return the static default value, falling back to the earliest time sample
	/// when an attribute is purely time-sampled (e.g. animated xform ops).
	pub fn static_value(&self) -> Option<&UsdValue> {
		if let Some(default) = self.fields.get("default") {
			return Some(default);
		}
		if let Some(UsdValue::TimeSamples(samples)) = self.fields.get("timeSamples") {
			return samples.first().map(|(_, v)| v);
		}
		None
	}

	/// Return authored `timeSamples` if present.
	pub fn time_samples(&self) -> Option<&[(f64, UsdValue)]> {
		match self.fields.get("timeSamples") {
			Some(UsdValue::TimeSamples(samples)) => Some(samples.as_slice()),
			_ => None,
		}
	}
}

/// Parsed OpenUSD layer indexed by canonical `SdfPath` (`"/"`, `"/scene"`, `"/scene/Mesh.points"`).
#[derive(Clone, Debug, Default)]
pub struct UsdLayer {
	pub specs: HashMap<String, UsdSpec>,
}

impl UsdLayer {
	/// Empty layer (no specs; use [`UsdLayer::pseudo_root_mut`] to author
	/// layer metadata).
	#[inline]
	#[must_use]
	pub fn new() -> Self {
		Self::default()
	}

	pub fn spec(&self, path: &str) -> Option<&UsdSpec> {
		self.specs.get(path)
	}

	pub fn pseudo_root(&self) -> Option<&UsdSpec> {
		self.specs.get("/")
	}

	/// The pseudo-root spec, creating it if absent — for authoring layer
	/// metadata (`defaultPrim`, `upAxis`, `metersPerUnit`, `subLayers`, ...).
	pub fn pseudo_root_mut(&mut self) -> &mut UsdSpec {
		self
			.specs
			.entry("/".to_owned())
			.or_insert_with(|| UsdSpec::new(UsdSpecType::PseudoRoot))
	}

	pub fn property(&self, prim_path: &str, prop_name: &str) -> Option<&UsdSpec> {
		let full = if prim_path == "/" {
			format!("/.{prop_name}")
		} else {
			format!("{prim_path}.{prop_name}")
		};
		self.specs.get(&full)
	}

	pub fn attr_value(&self, prim_path: &str, attr_name: &str) -> Option<&UsdValue> {
		self.property(prim_path, attr_name)?.static_value()
	}

	pub fn prim_children(&self, prim_path: &str) -> &[String] {
		self
			.specs
			.get(prim_path)
			.and_then(|s| s.field("primChildren"))
			.and_then(UsdValue::as_tokens)
			.unwrap_or(&[])
	}

	pub fn properties(&self, prim_path: &str) -> &[String] {
		self
			.specs
			.get(prim_path)
			.and_then(|s| s.field("properties"))
			.and_then(UsdValue::as_tokens)
			.unwrap_or(&[])
	}
}

/// Convert IEEE 754 binary16 (`u16`) to `f32`.
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
	let sign = u32::from(bits & 0x8000) << 16;
	let exp = u32::from((bits >> 10) & 0x1f);
	let mant = u32::from(bits & 0x03ff);
	let out = if exp == 0 {
		if mant == 0 {
			sign
		} else {
			// Subnormal binary16
			let mut m = mant;
			let mut e = 127 - 14;
			while (m & 0x0400) == 0 {
				m <<= 1;
				e -= 1;
			}
			sign | (e << 23) | ((m & 0x03ff) << 13)
		}
	} else if exp == 31 {
		sign | 0x7f80_0000 | (mant << 13)
	} else {
		sign | ((exp + (127 - 15)) << 23) | (mant << 13)
	};
	f32::from_bits(out)
}
