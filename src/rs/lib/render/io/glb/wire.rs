use std::io::Cursor;

use image_codec::{DynamicImage, ImageDecoder, ImageReader, Limits};
use serde::{Deserialize, de::IgnoredAny};

use super::*;

const OA_JSON_CHUNK: u32 = 0x4e4f534a;
const OA_BIN_CHUNK: u32 = 0x004e4942;
const OA_MAX_JSON_BYTES: usize = 2 * 1024 * 1024;

/// glTF extensions whose semantics this importer supports when required.
const ADMITTED_EXTENSIONS: &[&str] = &[
	"KHR_lights_punctual",
	"KHR_materials_clearcoat",
	"KHR_materials_emissive_strength",
	"KHR_materials_ior",
	"KHR_materials_pbrSpecularGlossiness",
	"KHR_materials_transmission",
	"KHR_materials_unlit",
	"KHR_materials_volume",
	"KHR_texture_transform",
];

/// Buffer and image blobs resolved from a document's URIs.
///
/// `images` carries one entry per document image; `None` marks
/// bufferView-backed images that decode straight out of `buffers`.
pub(super) struct ResolvedResources {
	pub buffers: Vec<Vec<u8>>,
	pub images: Vec<Option<Vec<u8>>>,
}

/// Decode a `data:` URI payload. Returns `None` for non-data URIs.
pub(super) fn data_uri_bytes(uri: &str) -> Result<Option<Vec<u8>>> {
	let Some(rest) = uri.strip_prefix("data:") else {
		return Ok(None);
	};
	let (meta, payload) = rest
		.split_once(',')
		.ok_or_else(|| invalid("malformed data URI"))?;
	if !meta.is_empty() && !meta.ends_with(";base64") {
		return Err(invalid("only base64-encoded data URIs are admitted"));
	}
	decode_base64(payload).map(Some)
}

fn decode_base64(text: &str) -> Result<Vec<u8>> {
	let bytes = text.as_bytes();
	let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
	let mut accumulator = 0_u32;
	let mut digits = 0_u32;
	for (index, &byte) in bytes.iter().enumerate() {
		if byte == b'=' {
			if !bytes[index..].iter().all(|&b| b == b'=') {
				return Err(invalid("invalid base64 data URI padding"));
			}
			break;
		}
		let digit = match byte {
			b'A'..=b'Z' => byte - b'A',
			b'a'..=b'z' => byte - b'a' + 26,
			b'0'..=b'9' => byte - b'0' + 52,
			b'+' => 62,
			b'/' => 63,
			_ => return Err(invalid("invalid base64 data URI payload")),
		};
		accumulator = accumulator << 6 | u32::from(digit);
		digits += 1;
		if digits == 4 {
			out.extend_from_slice(&accumulator.to_be_bytes()[1..]);
			accumulator = 0;
			digits = 0;
		}
	}
	// A trailing group of two digits carries one byte, three digits two.
	match digits {
		0 => {}
		2 => out.push((accumulator >> 4) as u8),
		3 => {
			out.push((accumulator >> 10) as u8);
			out.push((accumulator >> 2) as u8);
		}
		_ => return Err(invalid("invalid base64 data URI length")),
	}
	Ok(out)
}

/// Read the GLB container and return the document plus its one embedded buffer.
pub(super) fn read_glb_document(bytes: &[u8]) -> Result<(Document, Vec<Vec<u8>>)> {
	if bytes.len() > OA_MAX_FILE_BYTES {
		return Err(file_budget_error(bytes.len()));
	}
	let mut input = bytes;
	let magic = take(&mut input, 4)?;
	let version = read_word(&mut input)?;
	let length = read_word(&mut input)? as usize;
	if magic != b"glTF" || version != 2 || length != bytes.len() {
		return Err(invalid(
			"invalid magic, container version or declared file size",
		));
	}
	let (kind, json) = read_chunk(&mut input)?;
	if kind != OA_JSON_CHUNK || json.len() > OA_MAX_JSON_BYTES {
		return Err(invalid("expected a bounded first JSON chunk"));
	}
	let (kind, bin) = read_chunk(&mut input)?;
	if kind != OA_BIN_CHUNK || !input.is_empty() {
		return Err(invalid("expected exactly one BIN chunk after JSON"));
	}
	let document = parse_document(json)?;
	let [buffer] = document.buffers.as_slice() else {
		return Err(invalid("exactly one embedded buffer is required"));
	};
	if buffer.uri.is_some() {
		return Err(invalid("GLB buffers must be embedded in the BIN chunk"));
	}
	let (declared, padding) = bin
		.split_at_checked(buffer.byte_length)
		.ok_or_else(|| invalid("buffer length exceeds BIN chunk"))?;
	if declared.is_empty() || padding.len() > 3 || padding.iter().any(|&value| value != 0) {
		return Err(invalid("invalid BIN buffer or padding"));
	}
	Ok((document, vec![declared.to_vec()]))
}

/// Parse a standalone `.gltf` JSON document. URIs resolve separately.
pub(super) fn read_gltf_document(bytes: &[u8]) -> Result<Document> {
	if bytes.len() > OA_MAX_JSON_BYTES {
		return Err(exhausted("gltf JSON exceeds 2 MiB"));
	}
	parse_document(bytes)
}

fn parse_document(json: &[u8]) -> Result<Document> {
	let document: Document = serde_json::from_slice(json)
		.map_err(|error| invalid(&format!("invalid or unsupported JSON: {error}")))?;
	if document.asset.version != "2.0"
		|| document
			.asset
			.min_version
			.as_deref()
			.is_some_and(|version| version != "2.0")
	{
		return Err(invalid("only glTF 2.0 assets are admitted"));
	}
	for extension in &document.extensions_required {
		if !ADMITTED_EXTENSIONS.contains(&extension.as_str()) {
			return Err(invalid(&format!(
				"required glTF extension {extension} is outside this profile"
			)));
		}
	}
	Ok(document)
}

fn read_chunk<'a>(input: &mut &'a [u8]) -> Result<(u32, &'a [u8])> {
	let length = read_word(input)? as usize;
	let kind = read_word(input)?;
	if !length.is_multiple_of(4) {
		return Err(invalid("unaligned chunk length"));
	}
	Ok((kind, take(input, length)?))
}

fn read_word(input: &mut &[u8]) -> Result<u32> {
	let (bytes, tail) = input
		.split_first_chunk::<4>()
		.ok_or_else(|| invalid("truncated GLB header"))?;
	*input = tail;
	Ok(u32::from_le_bytes(*bytes))
}

fn take<'a>(input: &mut &'a [u8], length: usize) -> Result<&'a [u8]> {
	let (head, tail) = input
		.split_at_checked(length)
		.ok_or_else(|| invalid("truncated GLB chunk"))?;
	*input = tail;
	Ok(head)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Document {
	asset: Asset,
	#[serde(default)]
	#[serde(rename = "extensionsUsed")]
	_extensions_used: Vec<String>,
	#[serde(default)]
	extensions_required: Vec<String>,
	pub scene: Option<usize>,
	pub scenes: Vec<WireScene>,
	pub nodes: Vec<Node>,
	#[serde(default)]
	pub skins: Vec<Skin>,
	#[serde(default)]
	pub animations: Vec<WireAnimation>,
	pub meshes: Vec<Mesh>,
	#[serde(default)]
	pub materials: Vec<WireMaterial>,
	#[serde(default)]
	textures: Vec<WireTexture>,
	#[serde(default)]
	samplers: Vec<Sampler>,
	#[serde(default)]
	pub images: Vec<WireImage>,
	buffers: Vec<Buffer>,
	buffer_views: Vec<BufferView>,
	accessors: Vec<Accessor>,
	#[serde(default)]
	pub cameras: Vec<WireCamera>,
	/// Document-level extension block (`KHR_lights_punctual`); keys for
	/// unmodeled extensions are skipped.
	pub extensions: Option<DocumentExtensions>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

/// Document-level extension block.
#[derive(Deserialize)]
pub(super) struct DocumentExtensions {
	/// `KHR_lights_punctual` light table referenced by node extensions.
	#[serde(rename = "KHR_lights_punctual")]
	pub lights_punctual: Option<PunctualLights>,
}

/// `KHR_lights_punctual` extension payload: the document's light table.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PunctualLights {
	pub lights: Vec<PunctualLight>,
}

/// One `KHR_lights_punctual` light. `directional` maps onto
/// `SceneLight::Distant` (lux), `point` onto `SceneLight::Point`, and
/// `spot` onto `SceneLight::Spot` — punctual `intensity` is natively
/// candela in both. `range` limits attenuation distance.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PunctualLight {
	#[serde(rename = "type")]
	pub kind: String,
	pub color: Option<[f32; 3]>,
	pub intensity: Option<f32>,
	pub range: Option<f32>,
	pub name: Option<String>,
	pub spot: Option<WireSpot>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

/// `KHR_lights_punctual` `spot` block: cone half-angles in radians.
/// Absent `innerConeAngle` defaults to 0 and absent `outerConeAngle` to
/// π/4 per the spec.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct WireSpot {
	pub inner_cone_angle: Option<f32>,
	pub outer_cone_angle: Option<f32>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

/// glTF 2.0 camera definition (perspective or orthographic).
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct WireCamera {
	#[serde(rename = "type")]
	pub kind: String,
	pub perspective: Option<WirePerspective>,
	pub orthographic: Option<WireOrthographic>,
	pub name: Option<String>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

/// Perspective projection parameters (`yfov`/`zfar` optional per spec:
/// `zfar` absent means an infinite far plane, `aspectRatio` absent means
/// the viewport aspect applies).
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct WirePerspective {
	pub aspect_ratio: Option<f32>,
	pub yfov: f32,
	pub zfar: Option<f32>,
	pub znear: f32,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

/// Orthographic projection parameters (`xmag`/`ymag` are the half extents
/// of the view box).
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct WireOrthographic {
	pub xmag: f32,
	pub ymag: f32,
	pub zfar: f32,
	pub znear: f32,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Asset {
	version: String,
	min_version: Option<String>,
	#[serde(rename = "generator")]
	_generator: Option<String>,
	#[serde(rename = "copyright")]
	_copyright: Option<String>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WireScene {
	#[serde(default)]
	pub nodes: Vec<usize>,
	#[serde(rename = "name")]
	_name: Option<String>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Node {
	pub name: Option<String>,
	pub mesh: Option<usize>,
	pub skin: Option<usize>,
	/// Index into `Document.cameras` — the node's camera.
	pub camera: Option<usize>,
	/// Node-level extensions (`KHR_lights_punctual` light reference).
	pub extensions: Option<NodeExtensions>,
	#[serde(default)]
	pub children: Vec<usize>,
	matrix: Option<[f32; 16]>,
	scale: Option<[f32; 3]>,
	translation: Option<[f32; 3]>,
	rotation: Option<[f32; 4]>,
	#[serde(default)]
	pub weights: Vec<f32>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

/// Node-level extension block; unmodeled keys are skipped.
#[derive(Deserialize)]
pub(super) struct NodeExtensions {
	/// `KHR_lights_punctual` light reference into the document light table.
	#[serde(rename = "KHR_lights_punctual")]
	pub lights_punctual: Option<NodeLightRef>,
}

/// The node's `KHR_lights_punctual` payload: an index into the document's
/// `extensions.KHR_lights_punctual.lights` table.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NodeLightRef {
	pub light: usize,
}

/// Skin metadata for skeletal deformation.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Skin {
	pub joints: Vec<usize>,
	pub inverse_bind_matrices: Option<usize>,
	pub skeleton: Option<usize>,
	pub name: Option<String>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

/// glTF 2.0 animation clip.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct WireAnimation {
	pub name: Option<String>,
	#[serde(default)]
	pub channels: Vec<WireAnimChannel>,
	#[serde(default)]
	pub samplers: Vec<WireAnimSampler>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct WireAnimChannel {
	pub sampler: usize,
	pub target: WireAnimTarget,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct WireAnimTarget {
	pub node: Option<usize>,
	pub path: String,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct WireAnimSampler {
	pub input: usize,
	#[serde(default)]
	pub interpolation: Option<String>,
	pub output: usize,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

impl Node {
	/// glTF 2.0 core lacks a visibility boolean; exporters hide animated
	/// subtrees in the rest pose by authoring uniform zero scale `[0, 0, 0]`.
	pub(super) fn is_hidden_zero_scale(&self) -> bool {
		self.matrix.is_none() && self.scale == Some([0.0; 3])
	}

	pub(super) fn transform(&self) -> Result<Transform> {
		if let Some(matrix) = self.matrix {
			if self.scale.is_some() || self.rotation.is_some() || self.translation.is_some() {
				return Err(invalid("matrix and TRS are mutually exclusive"));
			}
			let [x, y, z, t] = matrix.as_chunks::<4>().0 else {
				return Err(invalid("expected a 4×4 node matrix"));
			};
			// glTF column-major column vectors become OA row-major row vectors
			// with the same serialized order. Both spaces are right-handed, Y-up.
			let matrix = Mat4 {
				m: [*x, *y, *z, *t],
			};
			if !matrix.is_affine(0.0) {
				return Err(invalid("node matrix must be finite and affine"));
			}
			let mut value = Transform::new();
			value.set_matrix(matrix)?;
			if value.shear().length_squared() > 1.0e-6 {
				return Err(invalid(
					"node matrix must be decomposable to TRS without shear",
				));
			}
			return Ok(value);
		}
		let [x, y, z, w] = self.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]);
		let squared_norm = x * x + y * y + z * z + w * w;
		if (squared_norm - 1.0).abs() > 1.0e-4 || !squared_norm.is_finite() {
			return Err(invalid("node rotation must be a unit quaternion"));
		}
		let scale = if self.is_hidden_zero_scale() {
			[1.0; 3]
		} else {
			self.scale.unwrap_or([1.0; 3])
		};
		let transform = Transform::new_trs_shear(
			vec3(self.translation.unwrap_or_default()),
			Quat { x, y, z, w },
			vec3(scale),
			Vec3::default(),
		);
		if !transform.is_finite()
			|| transform
				.get_matrix()
				.try_normal_matrix(INVERSE_TOLERANCE)
				.is_none()
		{
			return Err(invalid("node TRS is singular or nonfinite"));
		}
		Ok(transform)
	}
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Mesh {
	pub name: Option<String>,
	pub primitives: Vec<Primitive>,
	#[serde(default)]
	pub weights: Vec<f32>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Primitive {
	attributes: Attributes,
	indices: usize,
	pub material: Option<usize>,
	mode: Option<u32>,
	#[serde(default)]
	pub targets: Vec<MorphTarget>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
pub(super) struct MorphTarget {
	#[serde(rename = "POSITION")]
	position: Option<usize>,
	#[serde(rename = "NORMAL")]
	normal: Option<usize>,
	#[serde(rename = "TANGENT")]
	tangent: Option<usize>,
	#[serde(flatten)]
	_extra: std::collections::BTreeMap<String, serde_json::Value>,
}

impl Primitive {
	pub(super) fn is_line_list(&self) -> bool {
		self.mode == Some(1)
	}
}

#[derive(Deserialize)]
struct Attributes {
	#[serde(rename = "POSITION")]
	position: usize,
	#[serde(rename = "NORMAL")]
	normal: Option<usize>,
	#[serde(rename = "TANGENT")]
	tangent: Option<usize>,
	#[serde(rename = "TEXCOORD_0")]
	uv: Option<usize>,
	/// Additional UV sets and vertex channels. Only referenced UVs are decoded.
	#[serde(flatten)]
	extra: std::collections::BTreeMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct WireMaterial {
	pub name: Option<String>,
	pub pbr_metallic_roughness: Option<Pbr>,
	pub normal_texture: Option<NormalBinding>,
	pub occlusion_texture: Option<OcclusionBinding>,
	pub alpha_mode: Option<String>,
	#[serde(rename = "alphaCutoff")]
	pub alpha_cutoff: Option<f32>,
	pub emissive_factor: Option<[f32; 3]>,
	pub emissive_texture: Option<TextureBinding>,
	#[serde(default)]
	pub double_sided: bool,
	pub extensions: Option<MaterialExtensions>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Pbr {
	pub base_color_factor: Option<[f32; 4]>,
	pub base_color_texture: Option<TextureBinding>,
	pub metallic_roughness_texture: Option<TextureBinding>,
	pub metallic_factor: Option<f32>,
	pub roughness_factor: Option<f32>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct TextureBinding {
	index: usize,
	#[serde(default)]
	pub tex_coord: u32,
	pub extensions: Option<TextureExtensions>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct NormalBinding {
	pub index: usize,
	#[serde(default)]
	pub tex_coord: u32,
	pub scale: Option<f32>,
	pub extensions: Option<TextureExtensions>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct OcclusionBinding {
	pub index: usize,
	#[serde(default)]
	pub tex_coord: u32,
	pub strength: Option<f32>,
	pub extensions: Option<TextureExtensions>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

/// Per-texture-binding extensions. Only `KHR_texture_transform` is admitted.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct TextureExtensions {
	#[serde(rename = "KHR_texture_transform")]
	pub texture_transform: Option<TextureTransform>,
}

/// `KHR_texture_transform` parameters. Applied as scale → rotate → translate,
/// matching the extension's matrix composition order.
#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct TextureTransform {
	pub offset: Option<[f32; 2]>,
	pub rotation: Option<f32>,
	pub scale: Option<[f32; 2]>,
	pub tex_coord: Option<u32>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

/// Per-material extensions. `KHR_materials_unlit` is a flag object;
/// `KHR_materials_emissive_strength` carries an HDR multiplier.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct MaterialExtensions {
	#[serde(rename = "KHR_materials_unlit")]
	pub unlit: Option<IgnoredAny>,
	#[serde(rename = "KHR_materials_emissive_strength")]
	pub emissive_strength: Option<EmissiveStrength>,
	#[serde(rename = "KHR_materials_transmission")]
	pub transmission: Option<Transmission>,
	#[serde(rename = "KHR_materials_volume")]
	pub volume: Option<Volume>,
	#[serde(rename = "KHR_materials_ior")]
	pub ior: Option<IndexOfRefraction>,
	#[serde(rename = "KHR_materials_clearcoat")]
	pub clearcoat: Option<Clearcoat>,
	#[serde(rename = "KHR_materials_pbrSpecularGlossiness")]
	pub pbr_specular_glossiness: Option<PbrSpecularGlossiness>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct PbrSpecularGlossiness {
	pub diffuse_factor: Option<[f32; 4]>,
	pub diffuse_texture: Option<TextureBinding>,
	pub specular_factor: Option<[f32; 3]>,
	pub glossiness_factor: Option<f32>,
	pub specular_glossiness_texture: Option<TextureBinding>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Transmission {
	pub transmission_factor: Option<f32>,
	pub transmission_texture: Option<TextureBinding>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Volume {
	pub thickness_factor: Option<f32>,
	pub thickness_texture: Option<TextureBinding>,
	pub attenuation_distance: Option<f32>,
	pub attenuation_color: Option<[f32; 3]>,
}

#[derive(Deserialize)]
pub(super) struct IndexOfRefraction {
	pub ior: Option<f32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Clearcoat {
	pub clearcoat_factor: Option<f32>,
	pub clearcoat_roughness_factor: Option<f32>,
	pub clearcoat_texture: Option<TextureBinding>,
	pub clearcoat_roughness_texture: Option<TextureBinding>,
	pub clearcoat_normal_texture: Option<NormalBinding>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct EmissiveStrength {
	pub emissive_strength: f32,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireTexture {
	source: usize,
	sampler: Option<usize>,
	#[serde(rename = "name")]
	_name: Option<String>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Sampler {
	mag_filter: Option<u32>,
	min_filter: Option<u32>,
	wrap_s: Option<u32>,
	wrap_t: Option<u32>,
	#[serde(rename = "name")]
	_name: Option<String>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct WireImage {
	buffer_view: Option<usize>,
	uri: Option<String>,
	mime_type: Option<String>,
	name: Option<String>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

impl WireImage {
	/// Source provenance for `Scene::texture_paths`: the external file `uri`
	/// when present (excluding inline `data:` URIs), else the authored image
	/// `name` (embedded images may still carry a name); `None` when neither
	/// exists.
	pub(super) fn source_label(&self) -> Option<&str> {
		self
			.uri
			.as_deref()
			.filter(|u| !u.starts_with("data:"))
			.or(self.name.as_deref())
	}
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Buffer {
	byte_length: usize,
	uri: Option<String>,
	#[serde(rename = "name")]
	_name: Option<String>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct BufferView {
	buffer: usize,
	#[serde(default)]
	byte_offset: usize,
	byte_length: usize,
	byte_stride: Option<usize>,
	target: Option<u32>,
	#[serde(rename = "name")]
	_name: Option<String>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Accessor {
	buffer_view: usize,
	#[serde(default)]
	byte_offset: usize,
	component_type: Component,
	#[serde(default)]
	normalized: bool,
	count: usize,
	#[serde(rename = "type")]
	shape: Shape,
	min: Option<Vec<f32>>,
	max: Option<Vec<f32>>,
	#[serde(rename = "name")]
	_name: Option<String>,
	#[serde(rename = "extras")]
	_extras: Option<IgnoredAny>,
}

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(try_from = "u32")]
enum Component {
	U8,
	U16,
	U32,
	F32,
}

impl TryFrom<u32> for Component {
	type Error = &'static str;

	fn try_from(value: u32) -> std::result::Result<Self, Self::Error> {
		match value {
			5121 => Ok(Self::U8),
			5123 => Ok(Self::U16),
			5125 => Ok(Self::U32),
			5126 => Ok(Self::F32),
			_ => Err("expected U8, U16, U32 or FP32 accessor componentType"),
		}
	}
}

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
enum Shape {
	Scalar = 1,
	Vec2 = 2,
	Vec3 = 3,
	Vec4 = 4,
	Mat4 = 16,
}

impl Document {
	/// Resolve every buffer and standalone image URI through `read`, charging
	/// all blobs against the encoded-resource budget. Buffers declare
	/// `byteLength`; resolved bytes may carry trailing padding.
	pub(super) fn resolve_resources(
		&self,
		mut read: impl FnMut(&str) -> Result<Vec<u8>>,
	) -> Result<ResolvedResources> {
		let mut remaining = OA_MAX_FILE_BYTES;
		let mut charge = |bytes: Vec<u8>| {
			if bytes.len() > remaining {
				return Err(exhausted("resolved resource budget exceeded"));
			}
			remaining -= bytes.len();
			Ok(bytes)
		};
		let mut buffers = Vec::with_capacity(self.buffers.len());
		for buffer in &self.buffers {
			let Some(uri) = &buffer.uri else {
				return Err(invalid("gltf buffers require a URI"));
			};
			let bytes = charge(read(uri)?)?;
			let declared = bytes
				.get(..buffer.byte_length)
				.ok_or_else(|| invalid("buffer URI resolves below byteLength"))?;
			buffers.push(declared.to_vec());
		}
		let mut images = Vec::with_capacity(self.images.len());
		for image in &self.images {
			images.push(match (&image.uri, &image.buffer_view) {
				(Some(_), Some(_)) => {
					return Err(invalid("image carries both URI and bufferView"));
				}
				(Some(uri), None) => Some(charge(read(uri)?)?),
				(None, Some(_)) => None,
				(None, None) => return Err(invalid("image needs a URI or bufferView")),
			});
		}
		Ok(ResolvedResources { buffers, images })
	}

	pub(super) fn validate_static_skins(&self) -> Result<()> {
		for node in &self.nodes {
			if node
				.skin
				.is_some_and(|skin| skin >= self.skins.len() || node.mesh.is_none())
			{
				return Err(invalid("node skin requires a valid skin and mesh"));
			}
		}
		for skin in &self.skins {
			let mut joints = std::collections::HashSet::with_capacity(skin.joints.len());
			if skin.joints.is_empty()
				|| skin
					.joints
					.iter()
					.any(|&joint| joint >= self.nodes.len() || !joints.insert(joint))
				|| skin.skeleton.is_some_and(|root| root >= self.nodes.len())
			{
				return Err(invalid("skin joint or skeleton reference is invalid"));
			}
			if let Some(index) = skin.inverse_bind_matrices {
				let accessor = self.accessor(index)?;
				if accessor.shape != Shape::Mat4
					|| accessor.component_type != Component::F32
					|| accessor.count < skin.joints.len()
				{
					return Err(invalid(
						"skin inverseBindMatrices requires FP32 MAT4 values for all joints",
					));
				}
			}
		}
		Ok(())
	}

	pub(super) fn validate_views(&self, buffers: &[Vec<u8>]) -> Result<()> {
		for view in &self.buffer_views {
			view.bytes(buffers)?;
			if view
				.byte_stride
				.is_some_and(|stride| !(4..=252).contains(&stride) || !stride.is_multiple_of(4))
				|| view
					.target
					.is_some_and(|target| !matches!(target, 34962 | 34963))
			{
				return Err(invalid("invalid buffer view stride or target"));
			}
		}
		let mut uses = vec![None; self.buffer_views.len()];
		for accessor in &self.accessors {
			self.elements(accessor, buffers)?;
			let view = &self.buffer_views[accessor.buffer_view];
			let kind = match accessor.shape {
				Shape::Scalar if accessor.component_type == Component::F32 => ViewUse::AnimationTime,
				Shape::Scalar => ViewUse::Indices,
				Shape::Mat4 => ViewUse::Matrix,
				_ => ViewUse::Vertex,
			};
			let previous = uses[accessor.buffer_view].replace(kind);
			if previous.is_some_and(|previous| previous != kind)
				|| (previous.is_some()
					&& kind == ViewUse::Vertex
					&& view.target == Some(34962)
					&& view.byte_stride.is_none())
			{
				return Err(invalid(
					"buffer view mixes accessor uses or omits shared vertex stride",
				));
			}
		}
		for image in &self.images {
			if image.uri.is_some() == image.buffer_view.is_some() {
				return Err(invalid("image needs exactly one of URI or bufferView"));
			}
			let Some(view_index) = image.buffer_view else {
				continue;
			};
			if image.mime_type.is_none() {
				return Err(invalid("bufferView images require a MIME type"));
			}
			let view = self.view(view_index)?;
			if uses[view_index].is_some() || view.byte_stride.is_some() || view.target.is_some() {
				return Err(invalid("embedded image view must contain only image bytes"));
			}
		}
		Ok(())
	}

	fn accessor(&self, index: usize) -> Result<&Accessor> {
		self
			.accessors
			.get(index)
			.ok_or_else(|| invalid("missing accessor"))
	}

	fn view(&self, index: usize) -> Result<&BufferView> {
		self
			.buffer_views
			.get(index)
			.ok_or_else(|| invalid("missing buffer view"))
	}

	fn elements<'a>(&self, accessor: &Accessor, buffers: &'a [Vec<u8>]) -> Result<Elements<'a>> {
		let view = self.view(accessor.buffer_view)?;
		let target = match (accessor.shape, accessor.component_type) {
			(Shape::Vec2 | Shape::Vec3 | Shape::Vec4, Component::F32)
			| (Shape::Vec4, Component::U8 | Component::U16) => Some(34962),
			(Shape::Scalar, Component::U16 | Component::U32) => Some(34963),
			(Shape::Scalar | Shape::Mat4, Component::F32) => None,
			_ => return Err(invalid("unsupported accessor shape or component type")),
		};
		let component_width = match accessor.component_type {
			Component::U8 => 1,
			Component::U16 => 2,
			Component::U32 | Component::F32 => 4,
		};
		let element_width = component_width * accessor.shape as usize;
		let stride = view.byte_stride.unwrap_or(element_width);
		let allow_normalized = accessor.shape == Shape::Vec4
			&& matches!(accessor.component_type, Component::U8 | Component::U16);
		if (accessor.normalized && !allow_normalized)
			|| stride < element_width
			|| (target != Some(34962) && view.byte_stride.is_some())
			|| view.target.is_some() && view.target != target
			|| !accessor.byte_offset.is_multiple_of(component_width)
			|| !view.byte_offset.is_multiple_of(component_width)
		{
			return Err(invalid(
				"invalid accessor alignment, stride, normalization or buffer target",
			));
		}
		for bound in [&accessor.min, &accessor.max].into_iter().flatten() {
			if bound.len() != accessor.shape as usize || bound.iter().any(|value| !value.is_finite()) {
				return Err(invalid("invalid accessor bounds"));
			}
		}
		let end = accessor
			.count
			.checked_sub(1)
			.and_then(|last| last.checked_mul(stride))
			.and_then(|offset| offset.checked_add(element_width))
			.and_then(|offset| offset.checked_add(accessor.byte_offset))
			.ok_or_else(|| invalid("empty or overflowing accessor range"))?;
		let bytes = view
			.bytes(buffers)?
			.get(accessor.byte_offset..end)
			.ok_or_else(|| invalid("accessor exceeds its buffer view"))?;
		Ok(Elements { bytes, stride })
	}

	pub(super) fn mesh_primitive(
		&self,
		primitive: &Primitive,
		buffers: &[Vec<u8>],
		uv_sets: &[u32],
		weights: &[f32],
		budget: &mut GeometryBudget,
	) -> Result<(MeshData, GlbMeshShading)> {
		let position = self.accessor(primitive.attributes.position)?;
		let indices = self.accessor(primitive.indices)?;
		if primitive.mode.unwrap_or(4) != 4
			|| position.shape != Shape::Vec3
			|| indices.shape != Shape::Scalar
			|| !indices.count.is_multiple_of(3)
		{
			return Err(invalid(
				"expected indexed triangles and FP32 VEC3 positions",
			));
		}
		budget.charge(position.count, indices.count)?;
		let positions = self.elements(position, buffers)?;
		let normal = primitive
			.attributes
			.normal
			.map(|id| self.attribute(id, Shape::Vec3, position.count, buffers))
			.transpose()?;
		let tangent = primitive
			.attributes
			.tangent
			.map(|id| self.attribute(id, Shape::Vec4, position.count, buffers))
			.transpose()?;
		let mut active_targets = Vec::new();
		for (target_index, target) in primitive.targets.iter().enumerate() {
			let delta_pos = target
				.position
				.map(|id| self.attribute(id, Shape::Vec3, position.count, buffers))
				.transpose()?;
			let delta_norm = target
				.normal
				.map(|id| self.attribute(id, Shape::Vec3, position.count, buffers))
				.transpose()?;
			let delta_tan = target
				.tangent
				.map(|id| self.attribute(id, Shape::Vec3, position.count, buffers))
				.transpose()?;
			let weight = weights.get(target_index).copied().unwrap_or(0.0);
			if weight != 0.0 {
				active_targets.push((weight, delta_pos, delta_norm, delta_tan));
			}
		}
		let read_uv = |set| {
			let accessor = if set == 0 {
				primitive.attributes.uv
			} else {
				primitive
					.attributes
					.extra
					.get(&format!("TEXCOORD_{set}"))
					.and_then(serde_json::Value::as_u64)
					.and_then(|index| usize::try_from(index).ok())
			};
			accessor
				.map(|id| self.attribute(id, Shape::Vec2, position.count, buffers))
				.transpose()
		};
		let (primary_set, other_sets) = uv_sets.split_first().unwrap_or((&0, &[]));
		let uv = read_uv(*primary_set)?;
		if !uv_sets.is_empty() && uv.is_none() {
			return Err(invalid(&format!(
				"textured primitive is missing TEXCOORD_{primary_set}"
			)));
		}
		let (secondary_uv, extra_uvs) = match other_sets.split_first() {
			Some((&second_set, rest)) => {
				let second = read_uv(second_set)?.ok_or_else(|| {
					invalid(&format!(
						"textured primitive is missing TEXCOORD_{second_set}"
					))
				})?;
				let extras = rest
					.iter()
					.map(|&set| {
						read_uv(set)?
							.ok_or_else(|| invalid(&format!("textured primitive is missing TEXCOORD_{set}")))
					})
					.collect::<Result<Vec<_>>>()?;
				(Some(second), extras)
			}
			None => (None, Vec::new()),
		};
		let mut vertices = Vec::with_capacity(position.count);
		let mut tangents = tangent
			.filter(|_| normal.is_some())
			.map(|_| Vec::with_capacity(position.count));
		let mut uv1 = secondary_uv.map(|_| Vec::with_capacity(position.count));
		let mut base_min = [f32::INFINITY; 3];
		let mut base_max = [f32::NEG_INFINITY; 3];
		for index in 0..position.count {
			let base_pos = positions.floats::<3>(index)?;
			for axis in 0..3 {
				base_min[axis] = base_min[axis].min(base_pos[axis]);
				base_max[axis] = base_max[axis].max(base_pos[axis]);
			}
			let mut pos = base_pos;
			let mut normal_vec = match normal {
				Some(elements) => vec3(elements.floats::<3>(index)?),
				None => Vec3 {
					x: 0.0,
					y: 0.0,
					z: 1.0,
				},
			};
			if (normal_vec.length_squared() - 1.0).abs() > 1.0e-3 {
				return Err(invalid("vertex normal must have unit length"));
			}
			let mut tangent_vec = if let Some(tangent) = tangent {
				let [x, y, z, w] = tangent.floats::<4>(index)?;
				if ((x * x + y * y + z * z) - 1.0).abs() > 1.0e-3 || w.abs() != 1.0 {
					return Err(invalid(
						"vertex tangent needs a unit direction and signed handedness",
					));
				}
				Some([x, y, z, w])
			} else {
				None
			};
			if !active_targets.is_empty() {
				let mut norm_morphed = false;
				let mut tan_morphed = false;
				for &(weight, delta_pos, delta_norm, delta_tan) in &active_targets {
					if let Some(elements) = delta_pos {
						let [dx, dy, dz] = elements.floats::<3>(index)?;
						pos[0] += weight * dx;
						pos[1] += weight * dy;
						pos[2] += weight * dz;
					}
					if normal.is_some()
						&& let Some(elements) = delta_norm
					{
						let [dx, dy, dz] = elements.floats::<3>(index)?;
						normal_vec.x += weight * dx;
						normal_vec.y += weight * dy;
						normal_vec.z += weight * dz;
						norm_morphed = true;
					}
					if let (Some(tan), Some(elements)) = (&mut tangent_vec, delta_tan) {
						let [dx, dy, dz] = elements.floats::<3>(index)?;
						tan[0] += weight * dx;
						tan[1] += weight * dy;
						tan[2] += weight * dz;
						tan_morphed = true;
					}
				}
				if pos.iter().any(|v| !v.is_finite()) {
					return Err(invalid("morphed vertex position is nonfinite"));
				}
				if norm_morphed {
					let len = normal_vec.length_squared().sqrt();
					if !len.is_finite() || len <= 1.0e-6 {
						return Err(invalid("morphed vertex normal is degenerate"));
					}
					normal_vec.x /= len;
					normal_vec.y /= len;
					normal_vec.z /= len;
				}
				if tan_morphed && let Some(tan) = &mut tangent_vec {
					let len = (tan[0] * tan[0] + tan[1] * tan[1] + tan[2] * tan[2]).sqrt();
					if !len.is_finite() || len <= 1.0e-6 {
						return Err(invalid("morphed vertex tangent is degenerate"));
					}
					tan[0] /= len;
					tan[1] /= len;
					tan[2] /= len;
				}
			}
			if let (Some([x, y, z, w]), Some(output)) = (tangent_vec, &mut tangents) {
				output.push(Vec4 { x, y, z, w });
			}
			let position = vec3(pos);
			let [x, y] = uv.map_or(Ok([0.0; 2]), |elements| elements.floats::<2>(index))?;
			if let (Some(second), Some(output)) = (secondary_uv, &mut uv1) {
				let [u1, v1] = second.floats::<2>(index)?;
				output.push(Vec2 { x: u1, y: v1 });
			}
			for &other in &extra_uvs {
				if other.floats::<2>(index)? != [x, y] {
					return Err(invalid(
						"material uses more than two distinct UV streams and needs per-map UV sampling",
					));
				}
			}
			vertices.push(MeshVertex {
				position,
				normal: normal_vec,
				uv: Vec2 { x, y },
				color: Vec4 {
					x: 1.0,
					y: 1.0,
					z: 1.0,
					w: 1.0,
				},
			});
		}
		if position.min.as_deref() != Some(&base_min) || position.max.as_deref() != Some(&base_max) {
			return Err(invalid("POSITION min/max must match the decoded bounds"));
		}
		let index_bytes = self.elements(indices, buffers)?.bytes;
		let mut decoded = Vec::with_capacity(indices.count);
		match indices.component_type {
			Component::U16 => {
				for bytes in index_bytes.as_chunks::<2>().0 {
					let value = u16::from_le_bytes(*bytes);
					if value == u16::MAX {
						return Err(invalid("reserved U16 primitive restart index"));
					}
					decoded.push(u32::from(value));
				}
			}
			Component::U32 => {
				decoded.extend(
					index_bytes
						.as_chunks::<4>()
						.0
						.iter()
						.copied()
						.map(u32::from_le_bytes),
				);
			}
			Component::U8 | Component::F32 => return Err(invalid("indices must be U16 or U32")),
		}
		if decoded
			.iter()
			.any(|&index| index as usize >= vertices.len())
		{
			return Err(invalid("index exceeds vertex count"));
		}
		let mut mesh = MeshData {
			vertices,
			indices: decoded,
			..MeshData::default()
		};
		compute_bounds(&mut mesh);
		Ok((
			mesh,
			GlbMeshShading {
				has_normals: normal.is_some(),
				tangents,
				uv1,
			},
		))
	}

	fn attribute<'a>(
		&self,
		index: usize,
		shape: Shape,
		count: usize,
		buffers: &'a [Vec<u8>],
	) -> Result<Elements<'a>> {
		let accessor = self.accessor(index)?;
		if accessor.shape != shape || accessor.count != count {
			return Err(invalid("attribute shape or vertex count mismatch"));
		}
		self.elements(accessor, buffers)
	}

	/// Read optional `JOINTS_0` + `WEIGHTS_0` skinning influences for a mesh primitive.
	pub(super) fn read_primitive_skin_influences(
		&self,
		primitive: &Primitive,
		vertex_count: usize,
		buffers: &[Vec<u8>],
	) -> Result<Option<Vec<crate::core::SkinInfluence>>> {
		let joints_id = primitive
			.attributes
			.extra
			.get("JOINTS_0")
			.and_then(serde_json::Value::as_u64)
			.and_then(|v| usize::try_from(v).ok());
		let weights_id = primitive
			.attributes
			.extra
			.get("WEIGHTS_0")
			.and_then(serde_json::Value::as_u64)
			.and_then(|v| usize::try_from(v).ok());
		let (Some(joints_id), Some(weights_id)) = (joints_id, weights_id) else {
			return Ok(None);
		};
		let j_acc = self.accessor(joints_id)?;
		let w_acc = self.accessor(weights_id)?;
		if j_acc.shape != Shape::Vec4
			|| j_acc.count != vertex_count
			|| !matches!(j_acc.component_type, Component::U8 | Component::U16)
		{
			return Err(invalid(
				"JOINTS_0 must be U8 or U16 VEC4 matching vertex count",
			));
		}
		if w_acc.shape != Shape::Vec4
			|| w_acc.count != vertex_count
			|| !matches!(
				w_acc.component_type,
				Component::F32 | Component::U8 | Component::U16
			) {
			return Err(invalid(
				"WEIGHTS_0 must be F32, U8, or U16 VEC4 matching vertex count",
			));
		}
		let j_el = self.elements(j_acc, buffers)?;
		let w_el = self.elements(w_acc, buffers)?;
		let mut out = Vec::with_capacity(vertex_count);
		for i in 0..vertex_count {
			let j_start = i * j_el.stride;
			let joints = match j_acc.component_type {
				Component::U8 => [
					u16::from(j_el.bytes[j_start]),
					u16::from(j_el.bytes[j_start + 1]),
					u16::from(j_el.bytes[j_start + 2]),
					u16::from(j_el.bytes[j_start + 3]),
				],
				Component::U16 => [
					u16::from_le_bytes([j_el.bytes[j_start], j_el.bytes[j_start + 1]]),
					u16::from_le_bytes([j_el.bytes[j_start + 2], j_el.bytes[j_start + 3]]),
					u16::from_le_bytes([j_el.bytes[j_start + 4], j_el.bytes[j_start + 5]]),
					u16::from_le_bytes([j_el.bytes[j_start + 6], j_el.bytes[j_start + 7]]),
				],
				_ => [0; 4],
			};
			let w_start = i * w_el.stride;
			let weights = match w_acc.component_type {
				Component::F32 => w_el.floats::<4>(i)?,
				Component::U8 => [
					f32::from(w_el.bytes[w_start]) / 255.0,
					f32::from(w_el.bytes[w_start + 1]) / 255.0,
					f32::from(w_el.bytes[w_start + 2]) / 255.0,
					f32::from(w_el.bytes[w_start + 3]) / 255.0,
				],
				Component::U16 => [
					f32::from(u16::from_le_bytes([
						w_el.bytes[w_start],
						w_el.bytes[w_start + 1],
					])) / 65535.0,
					f32::from(u16::from_le_bytes([
						w_el.bytes[w_start + 2],
						w_el.bytes[w_start + 3],
					])) / 65535.0,
					f32::from(u16::from_le_bytes([
						w_el.bytes[w_start + 4],
						w_el.bytes[w_start + 5],
					])) / 65535.0,
					f32::from(u16::from_le_bytes([
						w_el.bytes[w_start + 6],
						w_el.bytes[w_start + 7],
					])) / 65535.0,
				],
				Component::U32 => [0.0; 4],
			};
			out.push(crate::core::SkinInfluence::normalized(joints, weights));
		}
		Ok(Some(out))
	}

	/// Read a MAT4 FP32 accessor (e.g. `inverseBindMatrices`).
	pub(super) fn read_mat4_list(
		&self,
		accessor_index: usize,
		buffers: &[Vec<u8>],
	) -> Result<Vec<Mat4>> {
		let acc = self.accessor(accessor_index)?;
		if acc.shape != Shape::Mat4 || acc.component_type != Component::F32 {
			return Err(invalid("expected FP32 MAT4 accessor"));
		}
		let el = self.elements(acc, buffers)?;
		let mut out = Vec::with_capacity(acc.count);
		for i in 0..acc.count {
			let f = el.floats::<16>(i)?;
			// glTF column-major column-vector matrix == OA row-major row-vector matrix.
			out.push(Mat4 {
				m: [
					[f[0], f[1], f[2], f[3]],
					[f[4], f[5], f[6], f[7]],
					[f[8], f[9], f[10], f[11]],
					[f[12], f[13], f[14], f[15]],
				],
			});
		}
		Ok(out)
	}

	/// Read a SCALAR FP32 accessor (e.g. animation keyframe timestamps).
	pub(super) fn read_scalar_f32(
		&self,
		accessor_index: usize,
		buffers: &[Vec<u8>],
	) -> Result<Vec<f32>> {
		let acc = self.accessor(accessor_index)?;
		if acc.shape != Shape::Scalar || acc.component_type != Component::F32 {
			return Err(invalid("expected FP32 SCALAR accessor"));
		}
		let el = self.elements(acc, buffers)?;
		let mut out = Vec::with_capacity(acc.count);
		for i in 0..acc.count {
			out.push(el.floats::<1>(i)?[0]);
		}
		Ok(out)
	}

	/// Read a VEC3 FP32 accessor (e.g. animation translation/scale outputs).
	pub(super) fn read_vec3_list(
		&self,
		accessor_index: usize,
		buffers: &[Vec<u8>],
	) -> Result<Vec<Vec3>> {
		let acc = self.accessor(accessor_index)?;
		if acc.shape != Shape::Vec3 || acc.component_type != Component::F32 {
			return Err(invalid("expected FP32 VEC3 accessor"));
		}
		let el = self.elements(acc, buffers)?;
		let mut out = Vec::with_capacity(acc.count);
		for i in 0..acc.count {
			out.push(vec3(el.floats::<3>(i)?));
		}
		Ok(out)
	}

	/// Read a VEC4 accessor as quaternions (FP32 or normalized U8/U16).
	pub(super) fn read_quat_list(
		&self,
		accessor_index: usize,
		buffers: &[Vec<u8>],
	) -> Result<Vec<Quat>> {
		let acc = self.accessor(accessor_index)?;
		if acc.shape != Shape::Vec4 {
			return Err(invalid("expected VEC4 accessor for rotation"));
		}
		let el = self.elements(acc, buffers)?;
		let mut out = Vec::with_capacity(acc.count);
		for i in 0..acc.count {
			let [x, y, z, w] = match acc.component_type {
				Component::F32 => el.floats::<4>(i)?,
				Component::U8 => {
					let s = i * el.stride;
					[
						f32::from(el.bytes[s]) / 255.0,
						f32::from(el.bytes[s + 1]) / 255.0,
						f32::from(el.bytes[s + 2]) / 255.0,
						f32::from(el.bytes[s + 3]) / 255.0,
					]
				}
				Component::U16 => {
					let s = i * el.stride;
					[
						f32::from(u16::from_le_bytes([el.bytes[s], el.bytes[s + 1]])) / 65535.0,
						f32::from(u16::from_le_bytes([el.bytes[s + 2], el.bytes[s + 3]])) / 65535.0,
						f32::from(u16::from_le_bytes([el.bytes[s + 4], el.bytes[s + 5]])) / 65535.0,
						f32::from(u16::from_le_bytes([el.bytes[s + 6], el.bytes[s + 7]])) / 65535.0,
					]
				}
				Component::U32 => return Err(invalid("unsupported rotation component type")),
			};
			let q = Quat { x, y, z, w };
			out.push(q.try_normalized().unwrap_or_else(Quat::identity));
		}
		Ok(out)
	}

	pub(super) fn validate_textures(&self) -> Result<()> {
		for texture in &self.textures {
			if texture.source >= self.images.len() {
				return Err(invalid("texture references a missing image"));
			}
			if let Some(index) = texture.sampler {
				let sampler = self
					.samplers
					.get(index)
					.ok_or_else(|| invalid("missing sampler"))?;
				if sampler.mag_filter.unwrap_or(9729) != 9729
					|| !matches!(sampler.min_filter.unwrap_or(9729), 9729 | 9985 | 9987)
					|| sampler.wrap_s.unwrap_or(10497) != 10497
					|| sampler.wrap_t.unwrap_or(10497) != 10497
				{
					return Err(invalid("only linear repeat samplers are admitted"));
				}
			}
		}
		Ok(())
	}

	pub(super) fn texture_image(&self, index: usize) -> Result<(usize, MaterialMipFilter)> {
		let texture = self
			.textures
			.get(index)
			.ok_or_else(|| invalid("missing material texture"))?;
		let min_filter = texture
			.sampler
			.and_then(|index| self.samplers.get(index))
			.and_then(|sampler| sampler.min_filter);
		let mip_filter = match min_filter {
			Some(9985) => MaterialMipFilter::Nearest,
			Some(9987) => MaterialMipFilter::Linear,
			_ => MaterialMipFilter::Base,
		};
		Ok((texture.source, mip_filter))
	}

	pub(super) fn base_color_image(
		&self,
		binding: &TextureBinding,
	) -> Result<(usize, MaterialMipFilter)> {
		self.texture_image(binding.index)
	}

	pub(super) fn decode_images(
		&self,
		buffers: &[Vec<u8>],
		resolved: &[Option<Vec<u8>>],
		image_usage: &[ImageUsage],
		inspection: &mut GlbInspection,
	) -> Result<Vec<Option<DecodedImage>>> {
		let mut sources = Vec::with_capacity(self.images.len());
		let image_error = |error| Error::backend_failure("image codec", "GLB embedded image", error);
		for (index, (image, &usage)) in self.images.iter().zip(image_usage).enumerate() {
			let bytes: &[u8] = match (image.buffer_view, resolved.get(index)) {
				(Some(view_index), _) => self.view(view_index)?.bytes(buffers)?,
				(None, Some(Some(blob))) => blob,
				_ => return Err(invalid("image data is unresolved")),
			};
			let format = match (image.mime_type.as_deref(), image_codec::guess_format(bytes)) {
				(Some("image/png") | None, Ok(image_codec::ImageFormat::Png)) => {
					image_codec::ImageFormat::Png
				}
				(Some("image/jpeg") | None, Ok(image_codec::ImageFormat::Jpeg)) => {
					image_codec::ImageFormat::Jpeg
				}
				_ => {
					return Err(invalid(
						"image must be PNG or JPEG matching its declared MIME type",
					));
				}
			};
			if !usage.srgb && !usage.linear && !usage.host_decode {
				sources.push(None);
				continue;
			}
			let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
			let mut limits = Limits::default();
			limits.max_image_width = Some(OA_MAX_SOURCE_IMAGE_EDGE);
			limits.max_image_height = Some(OA_MAX_SOURCE_IMAGE_EDGE);
			limits.max_alloc = Some(OA_MAX_IMAGE_BYTES as u64);
			reader.limits(limits);
			let decoder = reader.into_decoder().map_err(image_error)?;
			let (width, height) = decoder.dimensions();
			if width == 0
				|| height == 0
				|| width > OA_MAX_SOURCE_IMAGE_EDGE
				|| height > OA_MAX_SOURCE_IMAGE_EDGE
				|| decoder.color_type().bits_per_pixel() / decoder.color_type().channel_count() as u16 > 8
			{
				return Err(invalid(
					"embedded image requires bounded dimensions and 8-bit channels",
				));
			}
			let mut extent = [width, height];
			while extent.into_iter().any(|edge| edge > OA_MAX_IMAGE_EDGE) {
				extent = half_extent(extent);
			}
			sources.push(Some((bytes, format, usage, [width, height], extent)));
		}
		let cost = |usage: ImageUsage, [width, height]: [u32; 2]| usage.resident_bytes(width, height);
		let mut remaining: usize = sources
			.iter()
			.flatten()
			.map(|(_, _, usage, _, extent)| cost(*usage, *extent))
			.sum();
		while remaining > OA_MAX_MATERIAL_IMAGE_BYTES {
			let (_, _, usage, _, extent) = sources
				.iter_mut()
				.flatten()
				.max_by_key(|(_, _, usage, _, extent)| cost(*usage, *extent))
				.ok_or_else(|| exhausted("decoded image budget exceeded"))?;
			let smaller = half_extent(*extent);
			remaining -= cost(*usage, *extent) - cost(*usage, smaller);
			*extent = smaller;
		}
		type DecodeTask<'a> = (
			&'a [u8],
			image_codec::ImageFormat,
			ImageUsage,
			[u32; 2],
			[u32; 2],
		);
		type DecodeSlot = std::sync::Mutex<Option<Result<(Option<DecodedImage>, usize)>>>;
		let decode_one = |source: Option<DecodeTask<'_>>| -> Result<(Option<DecodedImage>, usize)> {
			let Some((bytes, format, usage, src_dims, [width, height])) = source else {
				return Ok((None, 0));
			};
			let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
			let mut limits = Limits::default();
			limits.max_image_width = Some(OA_MAX_SOURCE_IMAGE_EDGE);
			limits.max_image_height = Some(OA_MAX_SOURCE_IMAGE_EDGE);
			limits.max_alloc = Some(OA_MAX_IMAGE_BYTES as u64);
			reader.limits(limits);
			let decoder = reader.into_decoder().map_err(image_error)?;
			let reduce = src_dims != [width, height];
			let image = DynamicImage::from_decoder(decoder).map_err(image_error)?;
			let image = if reduce {
				image.resize_exact(width, height, image_codec::imageops::FilterType::Triangle)
			} else {
				image
			};
			Ok((
				Some(DecodedImage {
					usage,
					rgba: image.into_rgba8().into_raw(),
					width,
					height,
				}),
				usize::from(reduce),
			))
		};
		let active_count = sources.iter().filter(|s| s.is_some()).count();
		let worker_count = std::thread::available_parallelism()
			.map_or(1, usize::from)
			.min(8)
			.min(active_count);
		if worker_count <= 1 {
			let mut decoded = Vec::with_capacity(sources.len());
			for source in sources {
				let (img, reduced) = decode_one(source)?;
				inspection.reduced_images += reduced;
				decoded.push(img);
			}
			return Ok(decoded);
		}
		let results: Vec<DecodeSlot> = (0..sources.len())
			.map(|_| std::sync::Mutex::new(None))
			.collect();
		crate::runtime::scheduler::TaskScheduler::shared().parallel_for(
			crate::runtime::scheduler::TaskClass::Background,
			sources.len(),
			1,
			|i| {
				let res = decode_one(sources[i]);
				if let Ok(mut slot) = results[i].lock() {
					*slot = Some(res);
				}
			},
		);
		let mut decoded = Vec::with_capacity(sources.len());
		for slot in results {
			let res = slot
				.into_inner()
				.map_err(|_| Error::internal("GLB parallel image decode slot poisoned"))?
				.ok_or_else(|| Error::internal("GLB parallel image decode slot missing"))??;
			inspection.reduced_images += res.1;
			decoded.push(res.0);
		}
		Ok(decoded)
	}
}

fn half_extent(extent: [u32; 2]) -> [u32; 2] {
	extent.map(|edge| (edge / 2).max(1))
}

#[derive(Clone, Copy, PartialEq)]
enum ViewUse {
	AnimationTime,
	Matrix,
	Vertex,
	Indices,
}

impl BufferView {
	fn bytes<'a>(&self, buffers: &'a [Vec<u8>]) -> Result<&'a [u8]> {
		if self.byte_length == 0 {
			return Err(invalid("buffer view must reference nonempty bytes"));
		}
		buffers
			.get(self.buffer)
			.ok_or_else(|| invalid("buffer view references a missing buffer"))?
			.get(self.byte_offset..)
			.and_then(|tail| tail.get(..self.byte_length))
			.ok_or_else(|| invalid("buffer view exceeds its buffer"))
	}
}

#[derive(Clone, Copy)]
struct Elements<'a> {
	bytes: &'a [u8],
	stride: usize,
}

impl Elements<'_> {
	fn floats<const N: usize>(self, index: usize) -> Result<[f32; N]> {
		// Shape, stride and the last element's end are checked by elements().
		let start = index * self.stride;
		let bytes = self.bytes[start..start + N * 4].as_chunks::<4>().0;
		let value = std::array::from_fn(|i| f32::from_le_bytes(bytes[i]));
		if value.iter().any(|v| !v.is_finite()) {
			return Err(invalid("nonfinite FP32 vertex attribute"));
		}
		Ok(value)
	}
}
