//! Graph → Slang emission for the surface JIT specialization path.
//!
//! [`emit_node_shader`] walks the wired inputs of a `surfacematerial` node and
//! emits statement bodies assigning `material.<lobe>` fields (plus
//! `oa_graph_mask` override bits and optional `oa_graph_normal`), spliced into
//! the `OA_MATERIAL_GRAPH` block of `surface.frag.slang` (see
//! `Device::jit_admit_surface_graph`). Unwired inputs emit nothing — the flat
//! `SurfaceMaterial` fold in the material UBO stays authoritative for them,
//! keeping emitted source stable while attrs are edited.
//!
//! Direct `image` feeds on factor × texture lobes multiply the live UBO field
//! (`material.<field> *= sample`) instead of baking factor literals into Slang,
//! so dragging any lobe slider updates at 0 recompile cost.
//!
//! Emitted statements run after `float2 uv = surface_uv(input.uv, material)`
//! and may reference `material`, `oa_graph_mask`, `oa_graph_normal`, `uv`,
//! `input`, `materials`, `material_textures`, and `pc`. Image nodes sample
//! `material_textures[material.tex_idx2.z..tex_idx4.w]` — up to
//! [`MATERIAL_GRAPH_TEXTURE_SLOTS`] (10) graph slots, each tagged with sRGB vs
//! linear color space.

use std::fmt::Write;
use std::sync::Arc;

use oa::render::{
	MATERIAL_GRAPH_TEXTURE_SLOTS, MaterialGraphTexture, MaterialShader, TextureHandle,
};

use super::{
	doc::NodeDocument,
	types::{
		AttrValue, NodeDomain, NodeTypeDesc, PlugDir, PlugType, RGB_CHANNELS, channel_pin_name,
		resolve_plug, split_channel_pin,
	},
};

/// Cycle guard mirroring the CPU fold.
const EMIT_DEPTH_MAX: u32 = 32;

/// Bindless slot field expressions on `MaterialParams` for graph slots `0..10`.
const GRAPH_TEX_LANES: [&str; MATERIAL_GRAPH_TEXTURE_SLOTS] = [
	"tex_idx2.z",
	"tex_idx2.w",
	"tex_idx3.x",
	"tex_idx3.y",
	"tex_idx3.z",
	"tex_idx3.w",
	"tex_idx4.x",
	"tex_idx4.y",
	"tex_idx4.z",
	"tex_idx4.w",
];

/// Post-evaluation clamping applied to an emitted lobe assignment so shader
/// math (like `1.0 / ior` or roughness squared) never receives NaN/div-by-zero.
#[derive(Clone, Copy)]
enum LobeClamp {
	None,
	Unit,
	NonNeg,
	Ior,
}

/// One emitted surface lobe entry.
struct LobeSpec {
	pin: &'static str,
	field: &'static str,
	dtype: PlugType,
	/// `true` for color/albedo/tint maps sampled as sRGB; `false` for linear data.
	srgb: bool,
	/// Optional `OA_GRAPH_*` bit set in `oa_graph_mask` so `render_glb` skips
	/// any legacy imported map for the same channel.
	override_bit: Option<&'static str>,
	clamp: LobeClamp,
}

/// Deterministic emission order across every `surfacematerial` lobe.
static LOBE_MAP: &[LobeSpec] = &[
	LobeSpec {
		pin: "base_color",
		field: "base_color",
		dtype: PlugType::Color3,
		srgb: true,
		override_bit: None,
		clamp: LobeClamp::NonNeg,
	},
	LobeSpec {
		pin: "metalness",
		field: "metalness",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: Some("OA_GRAPH_METALNESS"),
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "specular_roughness",
		field: "roughness",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: Some("OA_GRAPH_ROUGHNESS"),
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "diffuse_roughness",
		field: "diffuse_roughness",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "ambient_occlusion",
		field: "occlusion_strength",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: Some("OA_GRAPH_OCCLUSION"),
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "normal_scale",
		field: "normal_scale",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::NonNeg,
	},
	LobeSpec {
		pin: "specular_IOR",
		field: "specular_ior",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::Ior,
	},
	LobeSpec {
		pin: "specular_anisotropy",
		field: "specular_anisotropy",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "specular_anisotropy_rotation",
		field: "specular_anisotropy_rotation",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::None,
	},
	LobeSpec {
		pin: "specular_color",
		field: "specular_color",
		dtype: PlugType::Color3,
		srgb: true,
		override_bit: None,
		clamp: LobeClamp::NonNeg,
	},
	LobeSpec {
		pin: "transmission",
		field: "transmission",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: Some("OA_GRAPH_TRANSMISSION"),
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "transmission_thickness",
		field: "volume_thickness",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: Some("OA_GRAPH_THICKNESS"),
		clamp: LobeClamp::NonNeg,
	},
	LobeSpec {
		pin: "transmission_color",
		field: "attenuation_color",
		dtype: PlugType::Color3,
		srgb: true,
		override_bit: None,
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "transmission_depth",
		field: "attenuation_distance",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::NonNeg,
	},
	LobeSpec {
		pin: "emission_color",
		field: "emission_color",
		dtype: PlugType::Color3,
		srgb: true,
		override_bit: Some("OA_GRAPH_EMISSION"),
		clamp: LobeClamp::NonNeg,
	},
	LobeSpec {
		pin: "emission",
		field: "emission_scale",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::NonNeg,
	},
	LobeSpec {
		pin: "coat_weight",
		field: "coat_weight",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: Some("OA_GRAPH_COAT_WEIGHT"),
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "coat_roughness",
		field: "coat_roughness",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: Some("OA_GRAPH_COAT_ROUGHNESS"),
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "coat_IOR",
		field: "coat_ior",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::Ior,
	},
	LobeSpec {
		pin: "coat_color",
		field: "coat_color",
		dtype: PlugType::Color3,
		srgb: true,
		override_bit: None,
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "sheen_weight",
		field: "sheen_weight",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "sheen_color",
		field: "sheen_color",
		dtype: PlugType::Color3,
		srgb: true,
		override_bit: None,
		clamp: LobeClamp::NonNeg,
	},
	LobeSpec {
		pin: "sheen_roughness",
		field: "sheen_roughness",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "subsurface_weight",
		field: "subsurface_weight",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "subsurface_color",
		field: "subsurface_color",
		dtype: PlugType::Color3,
		srgb: true,
		override_bit: None,
		clamp: LobeClamp::NonNeg,
	},
	LobeSpec {
		pin: "subsurface_radius",
		field: "subsurface_radius",
		dtype: PlugType::Vector3,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::NonNeg,
	},
	LobeSpec {
		pin: "opacity",
		field: "opacity",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::Unit,
	},
	LobeSpec {
		pin: "alpha_cutoff",
		field: "alpha_cutoff",
		dtype: PlugType::Float,
		srgb: false,
		override_bit: None,
		clamp: LobeClamp::Unit,
	},
	// `unlit`/`double_sided`/`alpha_mode` ride `inspection_mode` flags and
	// `uv_*` are float2 fields — the CPU fold writes them into the flat
	// record; nothing per-fragment to emit.
];

/// Emission state: image nodes encountered so far (bindless slot order).
struct Emit<'a> {
	doc: &'a NodeDocument,
	domain: &'a dyn NodeDomain,
	/// `(node_id, srgb)` pairs in encounter order — slots `0..10`.
	images: Vec<(u64, bool)>,
}

/// Node attr, falling back to the type-descriptor default.
fn attr_or_default<'a>(
	node: &'a super::doc::GraphNode,
	desc: &'a NodeTypeDesc,
	name: &str,
) -> &'a AttrValue {
	node
		.attrs
		.get(name)
		.or_else(|| {
			desc
				.attrs
				.iter()
				.find(|a| a.name == name)
				.map(|a| &a.default)
		})
		.unwrap_or(&AttrValue::F(0.0))
}

/// Declared dtype of `pin` on `desc` (`Float` when undeclared); resolves
/// `.r`/`.g`/`.b` sub-channels of `Color3` plugs to `PlugType::Float`.
fn pin_dtype(desc: &NodeTypeDesc, name: &str, dir: PlugDir) -> PlugType {
	resolve_plug(desc, name)
		.filter(|&(d, _)| d == dir)
		.map(|(_, t)| t)
		.unwrap_or(PlugType::Float)
}

/// Wrap `expr` (producing `have`) so it produces `want`.
fn coerce(expr: String, have: PlugType, want: PlugType) -> String {
	if have == want {
		return expr;
	}
	match (have, want) {
		(PlugType::Color3, PlugType::Vector3) | (PlugType::Vector3, PlugType::Color3) => expr,
		(_, PlugType::Color3 | PlugType::Vector3) => format!("float3({expr})"),
		(_, PlugType::Float) => format!("({expr}).x"),
		_ => expr,
	}
}

/// Apply a safe range clamp to an emitted lobe expression.
fn apply_clamp(expr: String, clamp: LobeClamp, dtype: PlugType) -> String {
	match clamp {
		LobeClamp::None => expr,
		LobeClamp::Unit => format!("saturate({expr})"),
		LobeClamp::NonNeg => match dtype {
			PlugType::Color3 | PlugType::Vector3 => format!("max({expr}, float3(0.0))"),
			_ => format!("max({expr}, 0.0)"),
		},
		LobeClamp::Ior => format!("max({expr}, 1.0)"),
	}
}

impl<'a> Emit<'a> {
	/// Reserve (or reuse) a bindless graph texture slot for `(node_id, srgb)`.
	fn alloc_image_slot(&mut self, node_id: u64, srgb: bool) -> Option<&'static str> {
		let key = (node_id, srgb);
		let slot = self
			.images
			.iter()
			.position(|&k| k == key)
			.unwrap_or_else(|| {
				self.images.push(key);
				self.images.len() - 1
			});
		GRAPH_TEX_LANES.get(slot).copied()
	}

	/// Inline Slang expression for `node_id`'s output pin (including `.r`/`.g`/`.b`
	/// sub-channels of `Color3` outputs).
	fn output(&mut self, node_id: u64, pin: &str, srgb: bool, depth: u32) -> String {
		if depth > EMIT_DEPTH_MAX {
			return "0.0".to_owned();
		}
		let Some(node) = self.doc.find_node(node_id) else {
			return "0.0".to_owned();
		};
		let Some(desc) = self.domain.type_desc(&node.type_name) else {
			return "0.0".to_owned();
		};
		let base = match node.type_name.as_str() {
			"float" => match attr_or_default(node, desc, "value") {
				AttrValue::F(v) => format!("float({v})"),
				_ => "float(0)".to_owned(),
			},
			"color" => match attr_or_default(node, desc, "value") {
				AttrValue::V3([r, g, b]) => format!("float3({r}, {g}, {b})"),
				_ => "float3(0.8, 0.8, 0.8)".to_owned(),
			},
			"add" => format!(
				"({} + {})",
				self.input(node_id, "a", "0.0", PlugType::Float, false, depth),
				self.input(node_id, "b", "0.0", PlugType::Float, false, depth),
			),
			"multiply" => format!(
				"({} * {})",
				self.input(node_id, "a", "0.0", PlugType::Float, false, depth),
				self.input(node_id, "b", "1.0", PlugType::Float, false, depth),
			),
			"mix" => format!(
				"lerp({}, {}, {})",
				self.input(node_id, "a", "float3(0.0)", PlugType::Color3, srgb, depth),
				self.input(node_id, "b", "float3(0.0)", PlugType::Color3, srgb, depth),
				self.input(node_id, "t", "0.5", PlugType::Float, false, depth),
			),
			"uv" => "float3(uv, 0.0)".to_owned(),
			"image" => {
				let Some(lane) = self.alloc_image_slot(node_id, srgb) else {
					return "float3(1.0)".to_owned();
				};
				let uv_expr = if self.doc.input_wire(node_id, "uv").is_some() {
					format!(
						"({}).xy",
						self.input(
							node_id,
							"uv",
							"float3(uv, 0.0)",
							PlugType::Vector3,
							false,
							depth
						)
					)
				} else {
					"uv".to_owned()
				};
				format!("material_textures[material.{lane}].Sample({uv_expr}).rgb")
			}
			"normalmap" => {
				let Some(lane) = self.alloc_image_slot(node_id, false) else {
					return "float3(0.0, 0.0, 1.0)".to_owned();
				};
				let uv_expr = if self.doc.input_wire(node_id, "uv").is_some() {
					format!(
						"({}).xy",
						self.input(
							node_id,
							"uv",
							"float3(uv, 0.0)",
							PlugType::Vector3,
							false,
							depth
						)
					)
				} else {
					"uv".to_owned()
				};
				format!(
					"surface_decode_imported_normal(material_textures[material.{lane}].Sample({uv_expr}).xyz, material)"
				)
			}
			_ => "0.0".to_owned(),
		};
		if let Some((_, ch)) = split_channel_pin(pin) {
			let swizzle = match ch {
				0 => "r",
				1 => "g",
				_ => "b",
			};
			return format!("({base}).{swizzle}");
		}
		base
	}

	/// Expression for input pin `pin` of `node_id`: wired output (coerced to
	/// the pin's declared dtype), composed per-channel `.r`/`.g`/`.b` inputs
	/// on a `Color3` pin, or `fallback`.
	fn input(
		&mut self,
		node_id: u64,
		pin: &str,
		fallback: &str,
		want: PlugType,
		srgb: bool,
		depth: u32,
	) -> String {
		if let Some(wire) = self.doc.input_wire(node_id, pin) {
			let src = self.output(wire.src_node, &wire.src_pin, srgb, depth + 1);
			let have = self
				.doc
				.find_node(wire.src_node)
				.and_then(|n| self.domain.type_desc(&n.type_name))
				.map(|d| pin_dtype(d, &wire.src_pin, PlugDir::Output))
				.unwrap_or(want);
			return coerce(src, have, want);
		}
		if want == PlugType::Color3 && self.doc.has_input_channel_wires(node_id, pin) {
			let ch_exprs: [String; 3] = std::array::from_fn(|ch| {
				let ch_pin = channel_pin_name(pin, ch);
				let swizzle = RGB_CHANNELS[ch].0;
				let ch_fb = format!("({fallback}).{swizzle}");
				self.input(node_id, &ch_pin, &ch_fb, PlugType::Float, srgb, depth)
			});
			return format!("float3({}, {}, {})", ch_exprs[0], ch_exprs[1], ch_exprs[2]);
		}
		fallback.to_owned()
	}
}

/// Per-material emit: shader statements for one `surfacematerial` node —
/// the work area may hold several material networks, each folding and
/// emitting its own subgraph. Returns `None` when every wired input is
/// handled directly by the stock PBR slots (no specialized pipeline needed).
pub(in crate::editor) fn emit_node_shader(
	doc: &NodeDocument,
	domain: &dyn NodeDomain,
	surf_id: u64,
) -> Option<MaterialShader> {
	let surf = doc.find_node(surf_id)?;
	let mut emit = Emit {
		doc,
		domain,
		images: Vec::new(),
	};
	let mut body = String::new();
	for spec in LOBE_MAP {
		let Some(wire) = doc.input_wire(surf.id, spec.pin) else {
			// Per-channel `.r`/`.g`/`.b` feeds on an expanded `Color3` input lobe.
			if spec.dtype == PlugType::Color3 && doc.has_input_channel_wires(surf.id, spec.pin) {
				let mut any_channel = false;
				for &(suffix, _, ch) in &RGB_CHANNELS {
					let ch_pin = channel_pin_name(spec.pin, ch);
					let Some(ch_wire) = doc.input_wire(surf.id, &ch_pin) else {
						continue;
					};
					let Some(src) = doc.find_node(ch_wire.src_node) else {
						continue;
					};
					if src.bypass {
						continue;
					}
					any_channel = true;
					let expr = emit.input(surf.id, &ch_pin, "1.0", PlugType::Float, spec.srgb, 0);
					let rhs = if src.type_name == "image" {
						apply_clamp(
							format!("material.{}.{suffix} * ({expr})", spec.field),
							spec.clamp,
							PlugType::Float,
						)
					} else {
						apply_clamp(expr, spec.clamp, PlugType::Float)
					};
					let _ = writeln!(body, "\tmaterial.{}.{suffix} = {rhs};", spec.field);
				}
				if any_channel && let Some(bit) = spec.override_bit {
					let _ = writeln!(body, "\toa_graph_mask |= {bit};");
				}
			}
			continue;
		};
		let Some(src) = doc.find_node(wire.src_node) else {
			continue;
		};
		if src.bypass {
			continue;
		}
		let textured = src
			.attrs
			.get("texture")
			.is_some_and(|v| matches!(v, AttrValue::I(v) if *v > 0));
		let default_uv = doc.input_wire(src.id, "uv").is_none();
		let whole_output = split_channel_pin(&wire.src_pin).is_none();
		// A direct default-UV whole-RGB textured image on `base_color` or
		// `emission_color` binds straight to the stock PBR slot — the shader
		// already multiplies `material.<field>` by that texel.
		if src.type_name == "image"
			&& textured
			&& default_uv
			&& whole_output
			&& (spec.field == "base_color" || spec.field == "emission_color")
		{
			continue;
		}
		if src.type_name == "image" {
			// Factor × texture on all other lobes (and custom-UV base/emission):
			// multiply the live UBO field (`material.<field>`) so dragging the
			// lobe slider updates with zero shader recompiles. A handle-less
			// image samples the bindless white fallback → factor unchanged.
			let tex = emit.input(surf.id, spec.pin, "float3(1.0)", spec.dtype, spec.srgb, 0);
			let rhs = apply_clamp(
				format!("material.{} * ({tex})", spec.field),
				spec.clamp,
				spec.dtype,
			);
			let _ = writeln!(body, "\tmaterial.{} = {rhs};", spec.field);
			if let Some(bit) = spec.override_bit {
				let _ = writeln!(body, "\toa_graph_mask |= {bit};");
			}
			continue;
		}
		let expr = emit.input(surf.id, spec.pin, "", spec.dtype, spec.srgb, 0);
		let rhs = apply_clamp(expr, spec.clamp, spec.dtype);
		let _ = writeln!(body, "\tmaterial.{} = {rhs};", spec.field);
		if let Some(bit) = spec.override_bit {
			let _ = writeln!(body, "\toa_graph_mask |= {bit};");
		}
	}
	// Normal pin: direct default-UV `normalmap` with a loaded texture binds to
	// `normal_texture` (`tex_idx0.z`); custom-UV normalmaps or math-driven
	// normals emit into `oa_graph_normal` + `OA_GRAPH_NORMAL`.
	if let Some(wire) = doc.input_wire(surf.id, "normal")
		&& let Some(src) = doc.find_node(wire.src_node)
		&& !src.bypass
	{
		let textured = src
			.attrs
			.get("texture")
			.is_some_and(|v| matches!(v, AttrValue::I(v) if *v > 0));
		let direct_flat =
			src.type_name == "normalmap" && textured && doc.input_wire(src.id, "uv").is_none();
		if !direct_flat && (src.type_name != "normalmap" || textured) {
			let expr = emit.input(
				surf.id,
				"normal",
				"float3(0.0, 0.0, 1.0)",
				PlugType::Vector3,
				false,
				0,
			);
			let _ = writeln!(body, "\toa_graph_normal = {expr};");
			let _ = writeln!(body, "\toa_graph_mask |= OA_GRAPH_NORMAL;");
		}
	}
	let mut textures = [None; MATERIAL_GRAPH_TEXTURE_SLOTS];
	for (slot, &(id, srgb)) in emit
		.images
		.iter()
		.take(MATERIAL_GRAPH_TEXTURE_SLOTS)
		.enumerate()
	{
		textures[slot] = doc
			.find_node(id)
			.and_then(|n| n.attrs.get("texture"))
			.and_then(|v| match v {
				AttrValue::I(v) if *v > 0 => Some(MaterialGraphTexture {
					handle: TextureHandle(*v as u64),
					srgb,
				}),
				_ => None,
			});
	}
	(!body.is_empty()).then(|| MaterialShader {
		statements: Arc::from(body.as_str()),
		textures,
	})
}

#[cfg(test)]
#[path = "../../../../../../test/rs/app/oa/editor/graph/test_emit.rs"]
mod tests;
