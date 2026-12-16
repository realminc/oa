//! Shared in-memory representation of a parsed OpenUSD layer (`.usdc` or `.usda`).

use std::collections::HashMap;

/// OpenUSD spec kind (`SdfSpecType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UsdSpecType {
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
	pub(super) fn from_u32(v: u32) -> Self {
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

/// Typed value stored in a USD spec field.
#[derive(Clone, Debug)]
pub(super) enum UsdValue {
	Bool(bool),
	Int(i32),
	UInt(u32),
	Int64(i64),
	Float(f32),
	Double(f64),
	String(String),
	Token(String),
	AssetPath(String),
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
	TimeSamples(Vec<(f64, UsdValue)>),
	Other,
}

impl UsdValue {
	pub(super) fn as_f32(&self) -> Option<f32> {
		match *self {
			Self::Float(v) => Some(v),
			Self::Double(v) => Some(v as f32),
			Self::Int(v) => Some(v as f32),
			Self::UInt(v) => Some(v as f32),
			Self::Bool(v) => Some(if v { 1.0 } else { 0.0 }),
			_ => None,
		}
	}

	pub(super) fn as_f64(&self) -> Option<f64> {
		match *self {
			Self::Double(v) => Some(v),
			Self::Float(v) => Some(f64::from(v)),
			Self::Int(v) => Some(f64::from(v)),
			Self::Int64(v) => Some(v as f64),
			_ => None,
		}
	}

	pub(super) fn as_i32(&self) -> Option<i32> {
		match *self {
			Self::Int(v) => Some(v),
			Self::UInt(v) => i32::try_from(v).ok(),
			Self::Int64(v) => i32::try_from(v).ok(),
			Self::Bool(v) => Some(i32::from(v)),
			_ => None,
		}
	}

	pub(super) fn as_bool(&self) -> Option<bool> {
		match *self {
			Self::Bool(v) => Some(v),
			Self::Int(v) => Some(v != 0),
			_ => None,
		}
	}

	pub(super) fn as_str(&self) -> Option<&str> {
		match self {
			Self::Token(s) | Self::String(s) | Self::AssetPath(s) => Some(s.as_str()),
			_ => None,
		}
	}

	pub(super) fn as_vec2(&self) -> Option<[f32; 2]> {
		match *self {
			Self::Vec2f(v) => Some(v),
			Self::Vec2d(v) => Some([v[0] as f32, v[1] as f32]),
			_ => None,
		}
	}

	pub(super) fn as_vec3(&self) -> Option<[f32; 3]> {
		match *self {
			Self::Vec3f(v) => Some(v),
			Self::Vec3d(v) => Some([v[0] as f32, v[1] as f32, v[2] as f32]),
			_ => None,
		}
	}

	pub(super) fn as_vec4(&self) -> Option<[f32; 4]> {
		match *self {
			Self::Vec4f(v) => Some(v),
			Self::Vec4d(v) => Some([v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32]),
			_ => None,
		}
	}

	pub(super) fn as_tokens(&self) -> Option<&[String]> {
		match self {
			Self::TokenArray(v) | Self::StringArray(v) => Some(v.as_slice()),
			_ => None,
		}
	}

	pub(super) fn as_paths(&self) -> Option<&[String]> {
		match self {
			Self::PathList(v) => Some(v.as_slice()),
			_ => None,
		}
	}

	pub(super) fn as_vec3_array(&self) -> Option<&[[f32; 3]]> {
		match self {
			Self::Vec3fArray(v) => Some(v.as_slice()),
			_ => None,
		}
	}

	pub(super) fn as_quat_array(&self) -> Option<&[[f32; 4]]> {
		match self {
			Self::QuatfArray(v) => Some(v.as_slice()),
			_ => None,
		}
	}

	pub(super) fn as_matrix4d_array(&self) -> Option<&[[[f64; 4]; 4]]> {
		match self {
			Self::Matrix4dArray(v) => Some(v.as_slice()),
			_ => None,
		}
	}
}

/// One prim, attribute, or relationship specification at a canonical `SdfPath`.
#[derive(Clone, Debug)]
pub(super) struct UsdSpec {
	pub fields: HashMap<String, UsdValue>,
}

impl UsdSpec {
	pub(super) fn new(_spec_type: UsdSpecType) -> Self {
		Self {
			fields: HashMap::new(),
		}
	}

	pub(super) fn field(&self, name: &str) -> Option<&UsdValue> {
		self.fields.get(name)
	}

	/// Return the static default value, falling back to the earliest time sample
	/// when an attribute is purely time-sampled (e.g. animated xform ops).
	pub(super) fn static_value(&self) -> Option<&UsdValue> {
		if let Some(default) = self.fields.get("default") {
			return Some(default);
		}
		if let Some(UsdValue::TimeSamples(samples)) = self.fields.get("timeSamples") {
			return samples.first().map(|(_, v)| v);
		}
		None
	}

	/// Return authored `timeSamples` if present.
	pub(super) fn time_samples(&self) -> Option<&[(f64, UsdValue)]> {
		match self.fields.get("timeSamples") {
			Some(UsdValue::TimeSamples(samples)) => Some(samples.as_slice()),
			_ => None,
		}
	}
}

/// Parsed OpenUSD layer indexed by canonical `SdfPath` (`"/"`, `"/scene"`, `"/scene/Mesh.points"`).
#[derive(Clone, Debug, Default)]
pub(super) struct UsdLayer {
	pub specs: HashMap<String, UsdSpec>,
}

impl UsdLayer {
	pub(super) fn spec(&self, path: &str) -> Option<&UsdSpec> {
		self.specs.get(path)
	}

	pub(super) fn pseudo_root(&self) -> Option<&UsdSpec> {
		self.specs.get("/")
	}

	pub(super) fn property(&self, prim_path: &str, prop_name: &str) -> Option<&UsdSpec> {
		let full = if prim_path == "/" {
			format!("/.{prop_name}")
		} else {
			format!("{prim_path}.{prop_name}")
		};
		self.specs.get(&full)
	}

	pub(super) fn attr_value(&self, prim_path: &str, attr_name: &str) -> Option<&UsdValue> {
		self.property(prim_path, attr_name)?.static_value()
	}

	pub(super) fn prim_children(&self, prim_path: &str) -> &[String] {
		self
			.specs
			.get(prim_path)
			.and_then(|s| s.field("primChildren"))
			.and_then(UsdValue::as_tokens)
			.unwrap_or(&[])
	}

	pub(super) fn properties(&self, prim_path: &str) -> &[String] {
		self
			.specs
			.get(prim_path)
			.and_then(|s| s.field("properties"))
			.and_then(UsdValue::as_tokens)
			.unwrap_or(&[])
	}
}

/// Convert IEEE 754 binary16 (`u16`) to `f32`.
pub(super) fn f16_to_f32(bits: u16) -> f32 {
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
