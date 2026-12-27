//! Pure-Rust OpenUSD (`.usdz`, `.usdc`, `.usda`, `.usd`) static scene adapter.
//!
//! Decodes USDZ packages, binary Crate (`PXR-USDC`) layers, and ASCII
//! (`#usda 1.0`) layers directly into OA's validated [`SceneAsset`] / [`Scene`]
//! representation without external C++ OpenUSD library dependencies.

mod subdivision;

use std::{
	collections::HashMap,
	fs::File,
	io::{Cursor, Read},
	path::{Component, Path, PathBuf},
};

use image_codec::{DynamicImage, ImageDecoder, ImageReader, Limits};

use crate::{
	Color, Error, Result, Transform,
	core::{
		AnimInterpolation, AnimationClip, AnimationClipData, DenseSkeletalClip, Skeleton, SkinBinding,
		SkinInfluence, TrackSamples, TransformTrack,
	},
	runtime::MaterialMipFilter,
	vlm::{INVERSE_TOLERANCE, Mat4, Quat, Vec2, Vec3, Vec4},
};

use super::super::{
	AlphaMode, FlatColorMaterial, Material, MaterialId, MeshData, MeshVertex, Scene, SceneAnimation,
	SceneAsset, SceneCamera, SceneLight, SceneMaterial, SceneMesh, SceneMeshId, SceneNode,
	SceneNodeId, SceneProjection, SceneSkeleton, SkinnedMeshBind, SurfaceMaterial, TextureHandle,
	UnlitMaterial, compute_bounds, validate_scene,
};
use super::glb::{
	DecodedImage, GlbInspection, GlbMaterial, GlbMeshShading, ImageUsage, OA_MAX_IMAGE_BYTES,
	OA_MAX_IMAGE_EDGE, OA_MAX_MATERIAL_IMAGE_BYTES, OA_MAX_SOURCE_IMAGE_EDGE, linear_to_srgb_u8,
	spec_gloss_to_metal_rough, srgb_u8_to_linear,
};

use crate::usd::{
	UsdLayer, UsdValue, UsdzPackage, compose::rebase_disk_layer_assets, compose_layer,
	normalize_entry_path, parse_usda, parse_usdc,
};

use subdivision::Subdivision;

const OA_USD_MAX_FILE_BYTES: usize = 4 * 1024 * 1024 * 1024;
const OA_USD_MAX_NODES: usize = 65_536;
const OA_USD_MAX_PRIMITIVES: usize = 65_536;
const OA_USD_MAX_VERTICES: usize = 16_000_000;
const OA_USD_MAX_INDICES: usize = 64_000_000;
const OA_USD_MAX_SUBDIV_CORNERS_PER_MESH: usize = 400_000;
const OA_USD_MAX_SUBDIV_PREVIEW_VERTICES: usize = 4_000_000;

#[derive(Clone, Copy)]
enum Evaluation {
	Cage,
	Preview,
}

/// Load a static USD scene (`.usdz`, `.usdc`, `.usda`, or `.usd`) from disk.
///
/// Format is auto-detected from file magic (`PK` ZIP for USDZ, `PXR-USDC` for
/// binary crate, or UTF-8 `#usda` text). Relative texture references in
/// standalone `.usd`/`.usdc`/`.usda` files resolve safely inside the layer's
/// directory.
///
/// # Errors
///
/// Returns an I/O, format, validation, or budget error.
pub fn load_usd(path: impl AsRef<Path>) -> Result<SceneAsset> {
	load_disk_usd(path.as_ref(), Evaluation::Cage, None)
}

/// Load a disk-backed USD preview, including valid empty stages and one
/// bounded Catmull-Clark step for supported subdivision meshes.
///
/// # Errors
/// Returns the same decoding and evaluation errors as [`load_usd`].
#[doc(hidden)]
pub fn load_usd_preview(path: &Path) -> Result<SceneAsset> {
	load_disk_usd(path, Evaluation::Preview, None)
}

/// Stage-open preview: like [`load_usd_preview`] but keeps the synthesized
/// stage container node (`Scene::stage_root`) that level-stage path
/// resolution maps against.
///
/// # Errors
/// Returns an error for the same conditions as [`load_usd_preview`].
#[doc(hidden)]
pub fn load_usd_preview_stage(path: &Path) -> Result<SceneAsset> {
	load_disk_usd(
		path,
		Evaluation::Preview,
		path.file_stem().and_then(|stem| stem.to_str()),
	)
}

fn load_disk_usd(path: &Path, mode: Evaluation, stage_label: Option<&str>) -> Result<SceneAsset> {
	let bytes = read_bounded(path)?;
	if bytes.starts_with(b"PK\x03\x04") {
		return decode_usdz_inner(&bytes, mode, stage_label);
	}
	let layer = parse_layer_auto(&bytes)?;
	evaluate_disk_layer(&layer, path, mode, stage_label)
}

/// Compose and evaluate an in-memory USD root authored at `path`.
/// This uses the same mesh preview policy as [`load_usd_preview`].
///
/// # Errors
/// Returns an error if the directory, composition, asset decoding, or scene
/// evaluation fails. External assets use the same path policy as [`load_usd`].
#[doc(hidden)]
pub fn evaluate_usd_layer(layer: &UsdLayer, path: &Path) -> Result<SceneAsset> {
	evaluate_disk_layer(
		layer,
		path,
		Evaluation::Preview,
		path.file_stem().and_then(|stem| stem.to_str()),
	)
}

fn evaluate_disk_layer(
	layer: &UsdLayer,
	path: &Path,
	mode: Evaluation,
	stage_label: Option<&str>,
) -> Result<SceneAsset> {
	let filename = path
		.file_name()
		.ok_or_else(|| invalid("missing USD root filename"))?;
	let root = path
		.parent()
		.filter(|base| !base.as_os_str().is_empty())
		.unwrap_or_else(|| Path::new("."))
		.canonicalize()
		.map_err(|error| Error::io("USD directory resolve", error))?;
	let root_path = path.canonicalize().unwrap_or_else(|_| root.join(filename));
	let composed = compose_layer(layer, &mut |asset_path| {
		resolve_disk_asset_path(&root, asset_path)?
			.map(|resolved| {
				if resolved == root_path {
					return Err(invalid("USD composition arc returns to the root layer"));
				}
				let layer = parse_layer_auto(&read_bounded(&resolved)?)?;
				Ok(rebase_disk_layer_assets(layer, asset_path))
			})
			.transpose()
	})?;
	let mut asset = evaluate_layer(&composed, mode, stage_label, |asset_path| {
		resolve_disk_asset(&root, asset_path)
	})?;
	// Dome light textures are consumed through a filesystem path by the
	// viewer environment loader — resolve them under the layer directory
	// with the same plain-relative-path policy as `resolve_disk_asset`.
	resolve_dome_textures(asset.scene_mut(), |texture| {
		let rel = PathBuf::from(normalize_entry_path(texture));
		if rel.as_os_str().is_empty() || rel.components().any(|c| !matches!(c, Component::Normal(_))) {
			return None;
		}
		root.join(rel).canonicalize().ok().and_then(|canonical| {
			canonical
				.starts_with(&root)
				.then(|| canonical.to_str().map(str::to_owned))
				.flatten()
		})
	});
	Ok(asset)
}

/// Decode a self-contained `.usdz` package from bytes.
///
/// # Errors
///
/// Rejects malformed ZIP/USDZ packages, unsupported compression, invalid USD
/// layers, or assets exceeding OA geometry/image budgets.
pub fn decode_usdz(bytes: &[u8]) -> Result<SceneAsset> {
	decode_usdz_inner(bytes, Evaluation::Cage, None)
}

fn decode_usdz_inner(
	bytes: &[u8],
	mode: Evaluation,
	stage_label: Option<&str>,
) -> Result<SceneAsset> {
	if bytes.len() > OA_USD_MAX_FILE_BYTES {
		return Err(exhausted("USDZ file exceeds size budget"));
	}
	let pkg = UsdzPackage::parse(bytes)?;
	let layer = parse_layer_auto(pkg.root_bytes())?;
	let composed = compose_layer(&layer, &mut |asset_path| {
		pkg
			.get(asset_path)
			.map_or(Ok(None), |bytes| parse_layer_auto(bytes).map(Some))
	})?;
	let mut asset = evaluate_layer(&composed, mode, stage_label, |asset_path| {
		Ok(pkg.get(asset_path).map(|b| b.to_vec()))
	})?;
	// Package-embedded dome textures extract to a stable cache path for the
	// viewer environment loader.
	resolve_dome_textures(asset.scene_mut(), |texture| {
		pkg
			.get(texture)
			.and_then(|bytes| extract_dome_texture(texture, bytes))
	});
	Ok(asset)
}

/// Decode a standalone binary `.usdc` (`PXR-USDC`) layer from bytes (no external textures).
///
/// # Errors
///
/// Rejects invalid `PXR-USDC` buffers or scenes without valid mesh geometry.
pub fn decode_usdc(bytes: &[u8]) -> Result<SceneAsset> {
	if bytes.len() > OA_USD_MAX_FILE_BYTES {
		return Err(exhausted("USDC file exceeds size budget"));
	}
	let layer = parse_usdc(bytes)?;
	// Local arcs (internal references, variant selection) still compose.
	let composed = compose_layer(&layer, &mut |_| Ok(None))?;
	evaluate_layer(&composed, Evaluation::Cage, None, |_| Ok(None))
}

/// Decode a standalone ASCII `.usda` (`#usda 1.0`) layer from bytes (no external textures).
///
/// # Errors
///
/// Rejects malformed USDA syntax or scenes without valid mesh geometry.
pub fn decode_usda(bytes: &[u8]) -> Result<SceneAsset> {
	if bytes.len() > OA_USD_MAX_FILE_BYTES {
		return Err(exhausted("USDA file exceeds size budget"));
	}
	let layer = parse_usda(bytes)?;
	// Local arcs (internal references, variant selection) still compose.
	let composed = compose_layer(&layer, &mut |_| Ok(None))?;
	evaluate_layer(&composed, Evaluation::Cage, None, |_| Ok(None))
}

fn parse_layer_auto(bytes: &[u8]) -> Result<UsdLayer> {
	if bytes.starts_with(b"PXR-USDC") {
		parse_usdc(bytes)
	} else {
		parse_usda(bytes)
	}
}

// ── Stage evaluator & OA scene builder ───────────────────────────────────────

#[derive(Clone, Debug)]
struct TexRef {
	asset_path: String,
	channel: Channel,
	scale: [f32; 4],
	bias: [f32; 4],
	uv_name: String,
	uv_scale: [f32; 2],
	uv_offset: [f32; 2],
	uv_rotation: f32,
}

impl TexRef {
	fn scalar(&self) -> ScalarSample {
		let index = self.channel.index();
		ScalarSample {
			channel: self.channel,
			scale: self.scale[index],
			bias: self.bias[index],
		}
	}
}

#[derive(Clone, Copy)]
struct ScalarSample {
	channel: Channel,
	scale: f32,
	bias: f32,
}

impl ScalarSample {
	fn sample(self, rgba: &[u8], offset: usize) -> f32 {
		self.channel.sample_linear_u8(rgba, offset) * self.scale + self.bias
	}
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Channel {
	Rgb,
	R,
	G,
	B,
	A,
}

impl Channel {
	fn from_output(name: &str) -> Self {
		match name {
			"r" => Self::R,
			"g" => Self::G,
			"b" => Self::B,
			"a" => Self::A,
			_ => Self::Rgb,
		}
	}

	fn index(self) -> usize {
		match self {
			Self::R | Self::Rgb => 0,
			Self::G => 1,
			Self::B => 2,
			Self::A => 3,
		}
	}

	fn sample_linear_u8(self, rgba: &[u8], off: usize) -> f32 {
		f32::from(rgba[off + self.index()]) / 255.0
	}
}

#[derive(Default)]
struct UsdImagePool {
	/// Normalized asset path -> raw image index in `raw_entries`.
	by_path: HashMap<String, usize>,
	raw_entries: Vec<(String, Vec<u8>)>,
	raw_usage: Vec<ImageUsage>,
	/// Synthesized images queued to run after raw images are decoded.
	synth_jobs: Vec<SynthJob>,
	next_image_index: usize,
}

enum SynthJob {
	/// Pack diffuse RGB (+ optional opacity channel) into an sRGB RGBA base-color texture.
	BaseColorOpacity {
		dst_index: usize,
		diffuse_img: Option<usize>,
		diffuse_factor: [f32; 3],
		opacity_img: Option<(usize, Channel)>,
		opacity_factor: f32,
	},
	/// Pack metallic and/or roughness scalar textures into linear ORM (R=255, G=roughness, B=metalness).
	Orm {
		dst_index: usize,
		rough_img: Option<(usize, ScalarSample)>,
		rough_factor: f32,
		metal_img: Option<(usize, ScalarSample)>,
		metal_factor: f32,
	},
	/// Remap a USD scalar occlusion output into the renderer’s red channel.
	Occlusion {
		dst_index: usize,
		src_img: usize,
		sample: ScalarSample,
	},
	/// Convert Specular-Glossiness (`useSpecularWorkflow = 1`) into sRGB base color + linear ORM.
	SpecGloss {
		bc_index: usize,
		orm_index: usize,
		diffuse_img: Option<usize>,
		diffuse_factor: [f32; 3],
		opacity_img: Option<(usize, Channel)>,
		opacity_factor: f32,
		spec_img: Option<usize>,
		spec_factor: [f32; 3],
		gloss_img: Option<(usize, Channel)>,
		gloss_factor: f32,
	},
}

impl UsdImagePool {
	fn register_raw(
		&mut self,
		asset_path: &str,
		resolve: &mut dyn FnMut(&str) -> Result<Option<Vec<u8>>>,
	) -> Result<Option<usize>> {
		let key = normalize_entry_path(asset_path);
		if key.is_empty() {
			return Ok(None);
		}
		if let Some(&idx) = self.by_path.get(&key) {
			return Ok(Some(idx));
		}
		let Some(bytes) = resolve(&key)? else {
			return Ok(None);
		};
		let idx = self.raw_entries.len();
		self.raw_entries.push((key.clone(), bytes));
		self.raw_usage.push(ImageUsage::default());
		self.by_path.insert(key, idx);
		Ok(Some(idx))
	}

	fn finalize_raw_count(&mut self) {
		self.next_image_index = self.raw_entries.len();
	}

	fn alloc_synth(&mut self) -> usize {
		let idx = self.next_image_index;
		self.next_image_index += 1;
		idx
	}

	fn decode_all(self, inspection: &mut GlbInspection) -> Result<Vec<Option<DecodedImage>>> {
		let image_error = |error| Error::backend_failure("image codec", "USD embedded image", error);
		let mut sources = Vec::with_capacity(self.raw_entries.len());
		for ((_, bytes), &usage) in self.raw_entries.iter().zip(&self.raw_usage) {
			if !usage.srgb && !usage.linear && !usage.host_decode {
				sources.push(None);
				continue;
			}
			let format = image_codec::guess_format(bytes).map_err(image_error)?;
			let mut reader = ImageReader::with_format(Cursor::new(bytes.as_slice()), format);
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
			{
				return Err(invalid("USD texture dimensions exceed supported bounds"));
			}
			let mut extent = [width, height];
			while extent.into_iter().any(|edge| edge > OA_MAX_IMAGE_EDGE) {
				extent = [extent[0].div_ceil(2).max(1), extent[1].div_ceil(2).max(1)];
			}
			sources.push(Some((
				bytes.as_slice(),
				format,
				usage,
				[width, height],
				extent,
			)));
		}
		let cost = |usage: ImageUsage, [w, h]: [u32; 2]| usage.resident_bytes(w, h);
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
				.ok_or_else(|| exhausted("USD decoded image budget exceeded"))?;
			let smaller = [(extent[0] / 2).max(1), (extent[1] / 2).max(1)];
			if smaller == *extent {
				break;
			}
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
		let mut images: Vec<Option<DecodedImage>> = if worker_count <= 1 {
			let mut decoded = Vec::with_capacity(sources.len());
			for source in sources {
				let (img, reduced) = decode_one(source)?;
				inspection.reduced_images += reduced;
				decoded.push(img);
			}
			decoded
		} else {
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
					.map_err(|_| Error::internal("USD parallel image decode slot poisoned"))?
					.ok_or_else(|| Error::internal("USD parallel image decode slot missing"))??;
				inspection.reduced_images += res.1;
				decoded.push(res.0);
			}
			decoded
		};

		if !self.synth_jobs.is_empty() {
			images.resize_with(self.next_image_index, || None);
			for job in &self.synth_jobs {
				match job {
					SynthJob::BaseColorOpacity {
						dst_index,
						diffuse_img,
						diffuse_factor,
						opacity_img,
						opacity_factor,
					} => {
						let diff = diffuse_img.and_then(|i| images[i].as_ref());
						let opac = opacity_img.and_then(|(i, ch)| images[i].as_ref().map(|img| (img, ch)));
						images[*dst_index] = Some(synth_base_color_opacity(
							diff,
							*diffuse_factor,
							opac,
							*opacity_factor,
						));
					}
					SynthJob::Orm {
						dst_index,
						rough_img,
						rough_factor,
						metal_img,
						metal_factor,
					} => {
						let rough =
							rough_img.and_then(|(i, sample)| images[i].as_ref().map(|img| (img, sample)));
						let metal =
							metal_img.and_then(|(i, sample)| images[i].as_ref().map(|img| (img, sample)));
						images[*dst_index] = Some(synth_orm(rough, *rough_factor, metal, *metal_factor));
					}
					SynthJob::Occlusion {
						dst_index,
						src_img,
						sample,
					} => {
						if let Some(src) = images[*src_img].as_ref() {
							images[*dst_index] = Some(synth_occlusion(src, *sample));
						}
					}
					SynthJob::SpecGloss {
						bc_index,
						orm_index,
						diffuse_img,
						diffuse_factor,
						opacity_img,
						opacity_factor,
						spec_img,
						spec_factor,
						gloss_img,
						gloss_factor,
					} => {
						let diff = diffuse_img.and_then(|i| images[i].as_ref());
						let opac = opacity_img.and_then(|(i, ch)| images[i].as_ref().map(|img| (img, ch)));
						let spec = spec_img.and_then(|i| images[i].as_ref());
						let gloss = gloss_img.and_then(|(i, ch)| images[i].as_ref().map(|img| (img, ch)));
						let (bc, orm) = synth_spec_gloss(
							diff,
							*diffuse_factor,
							opac,
							*opacity_factor,
							spec,
							*spec_factor,
							gloss,
							*gloss_factor,
						);
						images[*bc_index] = Some(bc);
						images[*orm_index] = Some(orm);
					}
				}
			}
			for (slot, usage) in images.iter_mut().zip(&self.raw_usage) {
				if !usage.srgb && !usage.linear {
					*slot = None;
				}
			}
		}
		Ok(images)
	}
}

struct ParsedMaterial {
	name: String,
	surface: SurfaceMaterial,
	glb: GlbMaterial,
	uv_names: Vec<String>,
}

/// `oa:` extension attributes on a Material prim — the authoritative,
/// lossless record written by OA's exporter. When present these fields
/// override the `UsdPreviewSurface` translation.
#[derive(Default)]
struct OaMaterialAttrs {
	kind: Option<String>,
	name: Option<String>,
	tint: Option<[f32; 4]>,
	color: Option<[f32; 4]>,
	alpha_mode: Option<i32>,
	unlit: Option<bool>,
	uv_scale: Option<[f32; 2]>,
	uv_offset: Option<[f32; 2]>,
	uv_rotation: Option<f32>,
	// SurfaceMaterial scalars/vectors (Option = attribute authored).
	base_color: Option<[f32; 3]>,
	metalness: Option<f32>,
	roughness: Option<f32>,
	diffuse_roughness: Option<f32>,
	normal_scale: Option<f32>,
	specular_ior: Option<f32>,
	specular_anisotropy: Option<f32>,
	specular_anisotropy_rotation: Option<f32>,
	specular_color: Option<[f32; 3]>,
	transmission_weight: Option<f32>,
	transmission_thickness: Option<f32>,
	transmission_depth: Option<f32>,
	transmission_color: Option<[f32; 3]>,
	emission_color: Option<[f32; 3]>,
	emission_scale: Option<f32>,
	coat_weight: Option<f32>,
	coat_roughness: Option<f32>,
	coat_ior: Option<f32>,
	coat_color: Option<[f32; 3]>,
	sheen_weight: Option<f32>,
	sheen_roughness: Option<f32>,
	sheen_color: Option<[f32; 3]>,
	subsurface_weight: Option<f32>,
	subsurface_color: Option<[f32; 3]>,
	subsurface_radius: Option<[f32; 3]>,
	opacity: Option<f32>,
	alpha_cutoff: Option<f32>,
	// GlbMaterial extras.
	flip_normal_y: Option<bool>,
	double_sided: Option<bool>,
	occlusion_strength: Option<f32>,
	authored_volume: Option<bool>,
	coat_normal_scale: Option<f32>,
	uv1_mask: Option<i32>,
	mip_filters: Option<Vec<i32>>,
	/// `oa:map*` texture file paths in GlbMaterial order:
	/// orm, normal, occlusion, emissive, transmission, coat,
	/// coat_roughness, coat_normal, thickness.
	maps: [Option<String>; 9],
	/// `SurfaceMaterial.opacity_texture` file path (`oa:mapOpacity`).
	map_opacity: Option<String>,
	/// `SurfaceMaterial.graph` serialized node-document text
	/// (`oa:materialGraph`).
	graph: Option<String>,
}

impl OaMaterialAttrs {
	fn map_paths(&self) -> impl Iterator<Item = &String> {
		self.maps.iter().flatten().chain(self.map_opacity.iter())
	}
}

struct MaterialBuildInput {
	mat_path: String,
	name: String,
	double_sided: bool,
	use_specular_workflow: bool,
	diffuse_factor: [f32; 3],
	diffuse_tex: Option<TexRef>,
	opacity_factor: f32,
	opacity_tex: Option<TexRef>,
	opacity_threshold: f32,
	metallic_factor: f32,
	metallic_tex: Option<TexRef>,
	roughness_factor: f32,
	roughness_tex: Option<TexRef>,
	specular_factor: [f32; 3],
	specular_tex: Option<TexRef>,
	glossiness_factor: f32,
	glossiness_tex: Option<TexRef>,
	normal_tex: Option<TexRef>,
	occlusion_tex: Option<TexRef>,
	emissive_factor: [f32; 3],
	emissive_tex: Option<TexRef>,
	emissive_authored: bool,
	ior: f32,
	clearcoat: f32,
	clearcoat_roughness: f32,
	oa: OaMaterialAttrs,
}

fn evaluate_layer(
	layer: &UsdLayer,
	mode: Evaluation,
	stage_label: Option<&str>,
	mut resolve_asset: impl FnMut(&str) -> Result<Option<Vec<u8>>>,
) -> Result<SceneAsset> {
	// 1. Stage-level upAxis and metersPerUnit.
	let pseudo = layer.pseudo_root();
	let up_axis = pseudo
		.and_then(|r| r.field("upAxis"))
		.and_then(UsdValue::as_str)
		.unwrap_or("Y");
	let meters_per_unit = pseudo
		.and_then(|r| r.field("metersPerUnit"))
		.and_then(UsdValue::as_f64)
		.map_or(1.0_f32, |v| {
			let f = v as f32;
			if f.is_finite() && f > 0.0 { f } else { 1.0 }
		});

	// 2. Collect all Material prims referenced anywhere in the layer.
	let mut material_paths: Vec<String> = layer
		.specs
		.iter()
		.filter(|(_, spec)| spec.field("typeName").and_then(UsdValue::as_str) == Some("Material"))
		.map(|(path, _)| path.clone())
		.collect();
	material_paths.sort();

	let mut mat_inputs = Vec::with_capacity(material_paths.len());
	let mut pool = UsdImagePool::default();
	for mat_path in &material_paths {
		let input = extract_material_input(layer, mat_path);
		// Pre-register all raw texture files so `raw_entries.len()` is known before allocating synth indices.
		for tex in [
			&input.diffuse_tex,
			&input.opacity_tex,
			&input.metallic_tex,
			&input.roughness_tex,
			&input.specular_tex,
			&input.glossiness_tex,
			&input.normal_tex,
			&input.occlusion_tex,
			&input.emissive_tex,
		]
		.into_iter()
		.flatten()
		{
			let _ = pool.register_raw(&tex.asset_path, &mut resolve_asset)?;
		}
		for path in input.oa.map_paths() {
			let _ = pool.register_raw(path, &mut resolve_asset)?;
		}
		mat_inputs.push(input);
	}
	pool.finalize_raw_count();

	// 3. Build OA SurfaceMaterial + GlbMaterial records and queue texture packing jobs.
	let mut scene = Scene::default();
	let mut glb_materials = Vec::with_capacity(mat_inputs.len());
	let mut mat_uv_names: Vec<Vec<String>> = Vec::with_capacity(mat_inputs.len());
	let mut mat_index_by_path: HashMap<String, usize> = HashMap::with_capacity(mat_inputs.len());
	let mut inspection = GlbInspection::default();

	for (index, mut input) in mat_inputs.into_iter().enumerate() {
		let mat_path = input.mat_path.clone();
		let oa = std::mem::take(&mut input.oa);
		let mut parsed = build_oa_material(input, &mut pool, &mut inspection);
		let data = apply_oa_material(&oa, &mut parsed, &pool);
		let id = MaterialId(index as u64 + 1);
		scene.materials.push(SceneMaterial {
			id,
			name: parsed.name,
			data,
		});
		glb_materials.push(parsed.glb);
		mat_uv_names.push(parsed.uv_names);
		mat_index_by_path.insert(mat_path, index);
	}

	// 4. A stage preview shows all roots. defaultPrim selects a reference
	// target, not visibility; keep the single-model import policy for Cage.
	let default_prim = pseudo
		.and_then(|r| r.field("defaultPrim"))
		.and_then(UsdValue::as_str)
		.map(|name| format!("/{name}"));
	let root_prims: Vec<String> = match (mode, default_prim) {
		(Evaluation::Cage, Some(path)) if layer.spec(&path).is_some() => vec![path],
		_ => layer
			.prim_children("/")
			.iter()
			.map(|name| format!("/{name}"))
			.collect(),
	};

	// Optional stage-correction root node when upAxis == "Z" or metersPerUnit != 1.0.
	let stage_rot = if up_axis.eq_ignore_ascii_case("Z") {
		let half = -std::f32::consts::FRAC_PI_4;
		Quat {
			x: half.sin(),
			y: 0.0,
			z: 0.0,
			w: half.cos(),
		}
	} else {
		Quat {
			x: 0.0,
			y: 0.0,
			z: 0.0,
			w: 1.0,
		}
	};
	let needs_stage_root =
		up_axis.eq_ignore_ascii_case("Z") || (meters_per_unit - 1.0).abs() > 1.0e-6;
	// Stage opens keep a synthesized container node so the level can be
	// addressed as one object in the outliner; plain open/import bakes the
	// correction into the authored roots instead of inventing a prim.
	let stage_correction = Transform::new_trs_shear(
		Vec3::default(),
		stage_rot,
		Vec3 {
			x: meters_per_unit,
			y: meters_per_unit,
			z: meters_per_unit,
		},
		Vec3::default(),
	);
	let stage_root_id = if let Some(stage_label) = stage_label {
		let id = SceneNodeId(1);
		scene.nodes.push(SceneNode {
			id,
			name: stage_label.to_owned(),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(0),
			material: None,
			local_transform: stage_correction,
			visible: true,
		});
		scene.stage_root = Some(id);
		id
	} else {
		SceneNodeId(0)
	};

	let mut mesh_shading = Vec::new();
	let mut total_verts = 0_usize;
	let mut total_indices = 0_usize;
	let mut animation = SceneAnimation::default();
	// Prim paths parallel to `scene.cameras`; resolved against
	// `RenderSettings.camera` targets after the traversal completes.
	let mut camera_paths: Vec<String> = Vec::new();
	let mut render_camera_targets: Vec<String> = Vec::new();

	// Stage timing metadata for SkelAnimation clips.
	let stage_fps = pseudo
		.and_then(|r| {
			r.field("timeCodesPerSecond")
				.or_else(|| r.field("framesPerSecond"))
		})
		.and_then(UsdValue::as_f64)
		.filter(|&v| v.is_finite() && v > 0.0)
		.unwrap_or(30.0) as f32;
	let stage_start_tc = pseudo
		.and_then(|r| r.field("startTimeCode"))
		.and_then(UsdValue::as_f64)
		.filter(|v| v.is_finite());
	let stage_end_tc = pseudo
		.and_then(|r| r.field("endTimeCode"))
		.and_then(UsdValue::as_f64)
		.filter(|v| v.is_finite());

	// Track Skeleton paths -> (skeleton_index, old_to_new joint remap, anim_source_path).
	let mut skeleton_by_path: HashMap<String, (usize, Vec<u32>, Option<String>)> = HashMap::new();
	let mut anim_prims: Vec<(String, Option<usize>)> = Vec::new();
	struct PendingUsdSkin {
		mesh_index: usize,
		node_index: usize,
		skeleton_path: Option<String>,
		geom_bind_transform: Mat4,
		influences: Vec<SkinInfluence>,
	}
	let mut pending_usd_skins: Vec<PendingUsdSkin> = Vec::new();
	// `xformOp:transform.timeSamples` collected per created node; folded into
	// a NodeTracks clip after traversal.
	let mut pending_node_tracks: Vec<TransformTrack> = Vec::new();
	// `oa:meshKey` -> (mesh index, mesh id) lets instanced Mesh prims re-share
	// one parsed mesh instead of duplicating geometry on every save → open.
	let mut mesh_by_key: HashMap<String, (usize, SceneMeshId)> = HashMap::new();

	// Depth-first traversal of the prim hierarchy.
	struct Visit {
		path: String,
		parent_id: SceneNodeId,
		inherited_mat: Option<usize>,
		inherited_skel: Option<usize>,
		parent_world: Mat4,
		/// Prototype roots under a `PointInstancer` drop their own local
		/// xform — the instance transform replaces it (pxr semantics).
		suppress_local_xform: bool,
		/// pxr visibility inherits and can only go invisible.
		parent_visible: bool,
		/// Resolved `purpose` (`default`/`render`/`proxy`/`guide`) inherited
		/// down the namespace; non-render purposes skip their own draws.
		inherited_purpose: Option<String>,
	}
	// Identity when the file needs no correction.
	let stage_world = stage_correction.get_matrix();
	let mut stack: Vec<Visit> = Vec::new();
	for path in root_prims.into_iter().rev() {
		// `oa:sceneRoot` marks the exporter's /World wrapper: the prim is a
		// transparent container whose children attach to the stage directly,
		// so save → open does not compound a wrapper node.
		if layer
			.attr_value(&path, "oa:sceneRoot")
			.and_then(UsdValue::as_bool)
			.unwrap_or(false)
		{
			let (root_xform, _) = evaluate_xform(layer, &path)?;
			let root_world = root_xform.get_matrix() * stage_world;
			for child in layer.prim_children(&path).iter().rev() {
				stack.push(Visit {
					path: format!("{path}/{child}"),
					parent_id: stage_root_id,
					inherited_mat: resolve_material_binding(layer, &path, &mat_index_by_path),
					inherited_skel: None,
					parent_world: root_world,
					suppress_local_xform: false,
					parent_visible: true,
					inherited_purpose: None,
				});
			}
			continue;
		}
		stack.push(Visit {
			path,
			parent_id: stage_root_id,
			inherited_mat: None,
			inherited_skel: None,
			parent_world: stage_world,
			suppress_local_xform: false,
			parent_visible: true,
			inherited_purpose: None,
		});
	}

	let mut collect_node_track = |prim_path: &str, target_index: usize| {
		if let Some(track) = node_track_from_time_samples(layer, prim_path, target_index, stage_fps) {
			pending_node_tracks.push(track);
		}
	};

	while let Some(visit) = stack.pop() {
		let Some(spec) = layer.spec(&visit.path) else {
			continue;
		};
		let type_name = spec
			.field("typeName")
			.and_then(UsdValue::as_str)
			.unwrap_or("");
		// `class` prims are abstract definitions — never instantiated as scene
		// nodes (prototype expansion pushes already-resolved concrete paths).
		if spec.field("specifier").and_then(UsdValue::as_str) == Some("class")
			&& !visit.suppress_local_xform
		{
			continue;
		}
		// Skip non-renderable definition containers (Materials, Shaders).
		if matches!(type_name, "Material" | "Shader" | "GeomSubset") {
			continue;
		}
		// UsdRender settings/product/var prims carry metadata, not draws —
		// never nodes. `RenderSettings.camera` is collected in a post-pass
		// (settings can live outside the defaultPrim subtree).
		if matches!(
			type_name,
			"RenderSettings" | "RenderProduct" | "RenderVar" | "RenderPass" | "RenderFilter"
		) {
			continue;
		}
		if type_name == "SkelAnimation" {
			anim_prims.push((visit.path.clone(), visit.inherited_skel));
			continue;
		}
		if scene.nodes.len() >= OA_USD_MAX_NODES {
			return Err(exhausted("USD node count exceeds budget"));
		}

		let (local_transform, xform_visible) = if visit.suppress_local_xform {
			(Transform::new(), true)
		} else {
			evaluate_xform(layer, &visit.path)?
		};
		let attr_visible = layer
			.attr_value(&visit.path, "visibility")
			.and_then(UsdValue::as_str)
			!= Some("invisible");
		let visible = visit.parent_visible && xform_visible && attr_visible;
		// `purpose` inherits down the namespace; `guide`/`proxy` prims keep
		// their transform container but never draw geometry.
		let purpose = layer
			.attr_value(&visit.path, "purpose")
			.and_then(UsdValue::as_str)
			.map(str::to_owned)
			.or_else(|| visit.inherited_purpose.clone());
		let render_purpose = !matches!(purpose.as_deref(), Some("guide" | "proxy"));
		let bound_mat =
			resolve_material_binding(layer, &visit.path, &mat_index_by_path).or(visit.inherited_mat);
		let world = local_transform.get_matrix() * visit.parent_world;
		if !world.is_finite() {
			return Err(invalid("USD world transform is nonfinite"));
		}
		// No synthesized stage root (open/import): scene-root nodes carry the
		// stage correction baked into their local transform.
		let local_transform = if needs_stage_root && visit.parent_id == SceneNodeId(0) {
			let mut baked = local_transform;
			baked.set_matrix(world)?;
			baked
		} else {
			local_transform
		};

		let node_name = layer
			.attr_value(&visit.path, "oa:nodeName")
			.and_then(UsdValue::as_str)
			.filter(|s| !s.trim().is_empty())
			.map(str::to_owned)
			.unwrap_or_else(|| {
				visit
					.path
					.rsplit_once('/')
					.map_or(visit.path.as_str(), |(_, n)| n)
					.to_owned()
			});
		let node_id = SceneNodeId(scene.nodes.len() as u64 + 1);

		if type_name == "Skeleton" {
			let Some(joint_paths) = layer
				.attr_value(&visit.path, "joints")
				.and_then(UsdValue::as_tokens)
			else {
				continue;
			};
			if joint_paths.is_empty() {
				continue;
			}
			let bind_mats: Option<Vec<Mat4>> = layer
				.attr_value(&visit.path, "bindTransforms")
				.and_then(UsdValue::as_matrix4d_array)
				.map(|arr| {
					arr
						.iter()
						.map(|rows| Mat4 {
							m: rows.map(|r| r.map(|v| v as f32)),
						})
						.collect()
				});
			let rest_mats: Option<Vec<Mat4>> = layer
				.attr_value(&visit.path, "restTransforms")
				.and_then(UsdValue::as_matrix4d_array)
				.map(|arr| {
					arr
						.iter()
						.map(|rows| Mat4 {
							m: rows.map(|r| r.map(|v| v as f32)),
						})
						.collect()
				});
			let parent_ns = if visit.parent_id.0 != 0 {
				scene
					.nodes
					.iter()
					.find(|n| n.id == visit.parent_id)
					.map(|n| super::super::split_namespace(&n.name).0.to_owned())
					.unwrap_or_default()
			} else {
				String::new()
			};
			let skel_node_name =
				if super::super::split_namespace(&node_name).0.is_empty() && !parent_ns.is_empty() {
					super::super::join_namespace(&parent_ns, &node_name)
				} else {
					node_name.clone()
				};
			let skel_ns = super::super::split_namespace(&skel_node_name).0.to_owned();
			let skel_idx = animation.skeletons.len();
			let (mut skeleton, old_to_new) = Skeleton::from_usd_paths(
				skel_idx as u32,
				skel_node_name.clone(),
				joint_paths,
				bind_mats.as_deref(),
				rest_mats.as_deref(),
			)?;
			if !skel_ns.is_empty() {
				for j in 0..skeleton.joint_count() {
					let local = skeleton.joints()[j].name.clone();
					skeleton.set_joint_name(j, super::super::join_namespace(&skel_ns, &local));
				}
			}

			// Container node for the Skeleton prim itself (holds any Skeleton-prim xformOp).
			let skel_container_idx = scene.nodes.len();
			scene.nodes.push(SceneNode {
				id: node_id,
				name: skel_node_name,
				parent: visit.parent_id,
				mesh: SceneMeshId(0),
				material: None,
				local_transform,
				visible,
			});
			collect_node_track(&visit.path, skel_container_idx);

			// Emit each skeleton joint as a real SceneNode in topological order.
			let mut joint_nodes = Vec::with_capacity(skeleton.joint_count());
			for joint in skeleton.joints() {
				if scene.nodes.len() >= OA_USD_MAX_NODES {
					return Err(exhausted("USD skeleton joint count exceeds node budget"));
				}
				let j_node_idx = scene.nodes.len();
				let j_node_id = SceneNodeId(j_node_idx as u64 + 1);
				let parent_scene_id = match joint.parent {
					Some(pj) => joint_nodes
						.get(pj as usize)
						.and_then(|opt: &Option<usize>| *opt)
						.map_or(node_id, |idx| scene.nodes[idx].id),
					None => node_id,
				};
				scene.nodes.push(SceneNode {
					id: j_node_id,
					name: joint.name.clone(),
					parent: parent_scene_id,
					mesh: SceneMeshId(0),
					material: None,
					local_transform: joint.rest_transform,
					visible: true,
				});
				joint_nodes.push(Some(j_node_idx));
			}

			let anim_source = layer
				.property(&visit.path, "skel:animationSource")
				.and_then(|s| s.field("targetPaths"))
				.and_then(UsdValue::as_paths)
				.and_then(|paths| paths.first().cloned());

			animation.skeletons.push(SceneSkeleton {
				skeleton,
				root_node: Some(skel_container_idx),
				joint_nodes,
				joint_display_radii: Vec::new(),
				rest_scale: 1.0,
				joint_bind_frames: Vec::new(),
				active_clip: None,
			});
			skeleton_by_path.insert(visit.path.clone(), (skel_idx, old_to_new, anim_source));

			// Continue into children (e.g. nested `def SkelAnimation "Animation"`).
			for child in layer.prim_children(&visit.path).iter().rev() {
				let child_path = format!("{}/{child}", visit.path);
				stack.push(Visit {
					path: child_path,
					parent_id: node_id,
					inherited_mat: bound_mat,
					inherited_skel: Some(skel_idx),
					parent_world: world,
					suppress_local_xform: false,
					parent_visible: visible,
					inherited_purpose: purpose.clone(),
				});
			}
		} else if type_name == "Mesh" && render_purpose {
			let mesh_double_sided = layer
				.attr_value(&visit.path, "doubleSided")
				.and_then(UsdValue::as_bool)
				.unwrap_or(false);
			let subsets = collect_geom_subsets(layer, &visit.path, &mat_index_by_path);
			let skel_rel = layer
				.property(&visit.path, "skel:skeleton")
				.and_then(|s| s.field("targetPaths"))
				.and_then(UsdValue::as_paths)
				.and_then(|p| p.first().cloned());
			let geom_bind = layer
				.attr_value(&visit.path, "primvars:skel:geomBindTransform")
				.and_then(UsdValue::as_mat4)
				.unwrap_or_else(Mat4::identity);
			let prims = build_usd_mesh(
				layer,
				&visit.path,
				bound_mat,
				&subsets,
				&mat_uv_names,
				(&mut total_verts, &mut total_indices),
				mode,
			)?;
			if prims.is_empty() {
				continue;
			}
			// Mark bound material double-sided if the USD mesh requests it.
			if mesh_double_sided {
				for (_, _, mat_idx, _) in &prims {
					if let Some(idx) = *mat_idx {
						glb_materials[idx].double_sided = true;
						if let Material::Surface(surface) = &mut scene.materials[idx].data {
							surface.double_sided = true;
						}
					}
				}
			}
			if prims.len() == 1 {
				let (mesh_data, shading, mat_idx, skin_inf) = prims.into_iter().next().unwrap();
				let mesh_key = layer
					.attr_value(&visit.path, "oa:meshKey")
					.and_then(UsdValue::as_str)
					.map(str::to_owned);
				let (mesh_idx, mesh_id) = match mesh_key.as_deref().and_then(|key| mesh_by_key.get(key)) {
					Some(&(idx, id)) => (idx, id),
					_ => {
						if scene.meshes.len() >= OA_USD_MAX_PRIMITIVES {
							return Err(exhausted("USD primitive count exceeds budget"));
						}
						let mesh_idx = scene.meshes.len();
						let mesh_id = SceneMeshId(mesh_idx as u64 + 1);
						scene.meshes.push(SceneMesh {
							id: mesh_id,
							name: node_name.clone(),
							data: mesh_data,
						});
						mesh_shading.push(shading);
						if let Some(key) = mesh_key {
							mesh_by_key.insert(key, (mesh_idx, mesh_id));
						}
						(mesh_idx, mesh_id)
					}
				};
				let draw_node_idx = scene.nodes.len();
				scene.nodes.push(SceneNode {
					id: node_id,
					name: node_name,
					parent: visit.parent_id,
					mesh: mesh_id,
					material: mat_idx.map(|i| scene.materials[i].id),
					local_transform,
					visible,
				});
				collect_node_track(&visit.path, draw_node_idx);
				if let Some(influences) = skin_inf {
					pending_usd_skins.push(PendingUsdSkin {
						mesh_index: mesh_idx,
						node_index: draw_node_idx,
						skeleton_path: skel_rel,
						geom_bind_transform: geom_bind,
						influences,
					});
				}
			} else {
				// Multi-subset mesh: create a parent group node plus one child draw per subset.
				let group_node_idx = scene.nodes.len();
				scene.nodes.push(SceneNode {
					id: node_id,
					name: node_name.clone(),
					parent: visit.parent_id,
					mesh: SceneMeshId(0),
					material: None,
					local_transform,
					visible,
				});
				collect_node_track(&visit.path, group_node_idx);
				for (sub_i, (mesh_data, shading, mat_idx, skin_inf)) in prims.into_iter().enumerate() {
					if scene.meshes.len() >= OA_USD_MAX_PRIMITIVES || scene.nodes.len() >= OA_USD_MAX_NODES {
						return Err(exhausted("USD subset budget exceeded"));
					}
					let mesh_idx = scene.meshes.len();
					let mesh_id = SceneMeshId(mesh_idx as u64 + 1);
					let sub_name = format!("{node_name} / {sub_i}");
					scene.meshes.push(SceneMesh {
						id: mesh_id,
						name: sub_name.clone(),
						data: mesh_data,
					});
					mesh_shading.push(shading);
					let child_idx = scene.nodes.len();
					let child_id = SceneNodeId(child_idx as u64 + 1);
					scene.nodes.push(SceneNode {
						id: child_id,
						name: sub_name,
						parent: node_id,
						mesh: mesh_id,
						material: mat_idx.map(|i| scene.materials[i].id),
						local_transform: Transform::new(),
						visible: true,
					});
					if let Some(influences) = skin_inf {
						pending_usd_skins.push(PendingUsdSkin {
							mesh_index: mesh_idx,
							node_index: child_idx,
							skeleton_path: skel_rel.clone(),
							geom_bind_transform: geom_bind,
							influences,
						});
					}
				}
			}
		} else if type_name == "PointInstancer" {
			// pxr: a PointInstancer's children are prototypes, not scene
			// children — they are drawn once per instance transform.
			let proto_paths: Vec<String> = layer
				.property(&visit.path, "prototypes")
				.and_then(|s| s.field("targetPaths"))
				.and_then(UsdValue::as_path_list)
				.unwrap_or_default();
			let proto_indices = layer
				.attr_value(&visit.path, "protoIndices")
				.and_then(UsdValue::as_int_array);
			let positions = layer
				.attr_value(&visit.path, "positions")
				.and_then(UsdValue::as_vec3_array);
			if proto_paths.is_empty() || proto_indices.is_none() || positions.is_none() {
				continue;
			}
			let proto_indices = proto_indices.unwrap_or_default();
			let positions = positions.unwrap_or_default();
			if proto_indices.len() != positions.len() {
				return Err(invalid(
					"USD PointInstancer protoIndices/positions length mismatch",
				));
			}
			let orientations = layer
				.attr_value(&visit.path, "orientations")
				.and_then(UsdValue::as_quat_array)
				.unwrap_or_default();
			let scales = layer
				.attr_value(&visit.path, "scales")
				.and_then(UsdValue::as_vec3_array)
				.unwrap_or_default();
			let invisible: Vec<i64> = layer
				.attr_value(&visit.path, "invisibleIds")
				.and_then(UsdValue::as_int_array)
				.map(|ids| ids.iter().map(|&i| i as i64).collect())
				.unwrap_or_default();

			let inst_node_idx = scene.nodes.len();
			scene.nodes.push(SceneNode {
				id: node_id,
				name: node_name.clone(),
				parent: visit.parent_id,
				mesh: SceneMeshId(0),
				material: None,
				local_transform,
				visible,
			});
			collect_node_track(&visit.path, inst_node_idx);

			for (i, &proto_idx) in proto_indices.iter().enumerate() {
				if invisible.contains(&(i as i64)) {
					continue;
				}
				let proto_idx = usize::try_from(proto_idx)
					.map_err(|_| invalid("USD PointInstancer protoIndices out of range"))?;
				let Some(proto_path) = proto_paths.get(proto_idx) else {
					return Err(invalid("USD PointInstancer protoIndices out of range"));
				};
				if scene.nodes.len() >= OA_USD_MAX_NODES {
					return Err(exhausted("USD instance count exceeds node budget"));
				}
				let inst_transform = Transform::new_trs_shear(
					Vec3 {
						x: positions[i][0],
						y: positions[i][1],
						z: positions[i][2],
					},
					orientations
						.get(i)
						.map(|&[x, y, z, w]| Quat { x, y, z, w })
						.unwrap_or_else(Quat::identity),
					scales.get(i).map_or(
						Vec3 {
							x: 1.0,
							y: 1.0,
							z: 1.0,
						},
						|&s| Vec3 {
							x: s[0],
							y: s[1],
							z: s[2],
						},
					),
					Vec3::default(),
				);
				let inst_id = SceneNodeId(scene.nodes.len() as u64 + 1);
				scene.nodes.push(SceneNode {
					id: inst_id,
					name: format!("{node_name} / {i}"),
					parent: node_id,
					mesh: SceneMeshId(0),
					material: None,
					local_transform: inst_transform,
					visible: true,
				});
				stack.push(Visit {
					path: proto_path.clone(),
					parent_id: inst_id,
					inherited_mat: bound_mat,
					inherited_skel: visit.inherited_skel,
					parent_world: world * inst_transform.get_matrix(),
					suppress_local_xform: true,
					parent_visible: visible,
					inherited_purpose: purpose.clone(),
				});
			}
		} else if (type_name == "Points" || type_name == "BasisCurves") && render_purpose {
			// Triangle-only renderer: CPU-expand `Points` markers and
			// `BasisCurves` ribbons into mesh data at evaluation time.
			// Non-render purposes fall through to a bare container node.
			let display_color = layer
				.attr_value(&visit.path, "primvars:displayColor")
				.and_then(UsdValue::as_vec3_array)
				.unwrap_or(&[]);
			let built = if type_name == "Points" {
				usd_points_to_mesh(
					layer,
					&visit.path,
					display_color,
					&mut total_verts,
					&mut total_indices,
				)?
			} else {
				usd_basis_curves_to_mesh(
					layer,
					&visit.path,
					display_color,
					&mut total_verts,
					&mut total_indices,
				)?
			};
			let Some(mesh_data) = built else {
				continue;
			};
			if scene.meshes.len() >= OA_USD_MAX_PRIMITIVES {
				return Err(exhausted("USD primitive count exceeds budget"));
			}
			if layer
				.attr_value(&visit.path, "doubleSided")
				.and_then(UsdValue::as_bool)
				.unwrap_or(false)
				&& let Some(idx) = bound_mat
			{
				glb_materials[idx].double_sided = true;
				if let Material::Surface(surface) = &mut scene.materials[idx].data {
					surface.double_sided = true;
				}
			}
			let mesh_id = SceneMeshId(scene.meshes.len() as u64 + 1);
			scene.meshes.push(SceneMesh {
				id: mesh_id,
				name: node_name.clone(),
				data: mesh_data,
			});
			mesh_shading.push(GlbMeshShading {
				has_normals: true,
				tangents: None,
				uv1: None,
			});
			let draw_node_idx = scene.nodes.len();
			scene.nodes.push(SceneNode {
				id: node_id,
				name: node_name,
				parent: visit.parent_id,
				mesh: mesh_id,
				material: bound_mat.map(|i| scene.materials[i].id),
				local_transform,
				visible,
			});
			collect_node_track(&visit.path, draw_node_idx);
		} else {
			// Skip pure-Scope containers holding only non-draw prims
			// (Materials, Shaders, render-metadata).
			let children = layer.prim_children(&visit.path);
			let only_metadata = !children.is_empty()
				&& children.iter().all(|c| {
					let child_path = format!("{}/{c}", visit.path);
					matches!(
						layer
							.spec(&child_path)
							.and_then(|s| s.field("typeName"))
							.and_then(UsdValue::as_str),
						Some(
							"Material"
								| "Shader"
								| "GeomSubset"
								| "RenderSettings"
								| "RenderProduct"
								| "RenderVar"
								| "RenderPass"
								| "RenderFilter"
						)
					)
				});
			if only_metadata {
				continue;
			}
			let plain_node_idx = scene.nodes.len();
			scene.nodes.push(SceneNode {
				id: node_id,
				name: node_name.clone(),
				parent: visit.parent_id,
				mesh: SceneMeshId(0),
				material: None,
				local_transform,
				visible,
			});
			collect_node_track(&visit.path, plain_node_idx);
			match type_name {
				"Camera" => {
					let attr_f32 = |name: &str| {
						layer
							.attr_value(&visit.path, name)
							.and_then(UsdValue::as_f32)
					};
					let projection = layer
						.attr_value(&visit.path, "projection")
						.and_then(UsdValue::as_str)
						.unwrap_or("perspective");
					let clip = layer
						.attr_value(&visit.path, "clippingRange")
						.and_then(UsdValue::as_vec2)
						.unwrap_or([0.01, 1.0e6]);
					scene.cameras.push(SceneCamera {
						node: node_id,
						name: node_name.clone(),
						projection: if projection == "orthographic" {
							SceneProjection::Orthographic
						} else {
							SceneProjection::Perspective
						},
						focal_length_mm: attr_f32("focalLength").unwrap_or(50.0),
						sensor_width_mm: attr_f32("horizontalAperture").unwrap_or(20.955),
						sensor_height_mm: attr_f32("verticalAperture").unwrap_or(15.2908),
						clip_near: clip[0],
						clip_far: clip[1],
					});
					camera_paths.push(visit.path.clone());
				}
				"DistantLight" | "DomeLight" | "SphereLight" | "CylinderLight" | "DiskLight"
				| "RectLight" | "SpotLight" => {
					// pxr authors `inputs:`-prefixed attrs; accept the bare
					// names too for hand-written files.
					let light_attr = |base: &str| {
						layer
							.attr_value(&visit.path, &format!("inputs:{base}"))
							.or_else(|| layer.attr_value(&visit.path, base))
					};
					let color = light_attr("color")
						.and_then(UsdValue::as_vec3)
						.unwrap_or([1.0; 3]);
					let intensity = light_attr("intensity")
						.and_then(UsdValue::as_f32)
						.unwrap_or(1.0);
					match type_name {
						"DistantLight" => scene.lights.push(SceneLight::Distant {
							node: node_id,
							name: node_name.clone(),
							color,
							intensity: intensity * USD_DIR_LUX_SCALE,
						}),
						"DomeLight" => scene.lights.push(SceneLight::Dome {
							node: node_id,
							name: node_name.clone(),
							color,
							intensity,
							texture: light_attr("texture:file")
								.and_then(UsdValue::as_str)
								.map(str::to_owned),
						}),
						"SpotLight" => {
							// pxr `shaping:cone:angle` is the outer
							// half-angle in degrees (default 90);
							// `shaping:cone:softness` 0..1 narrows the
							// full-intensity inner cone: inner =
							// outer × (1 − softness).
							let outer = light_attr("shaping:cone:angle")
								.and_then(UsdValue::as_f32)
								.unwrap_or(90.0)
								.clamp(0.0, 180.0)
								.to_radians();
							let softness = light_attr("shaping:cone:softness")
								.and_then(UsdValue::as_f32)
								.unwrap_or(0.0)
								.clamp(0.0, 1.0);
							scene.lights.push(SceneLight::Spot {
								node: node_id,
								name: node_name.clone(),
								color,
								intensity,
								radius: 0.0,
								cone_inner_rad: outer * (1.0 - softness),
								cone_outer_rad: outer,
							});
						}
						// Sphere/Cylinder/Disk/Rect emitters degrade to a
						// punctual point at the anchor (no renderer area-
						// light surface): position and spectral output are
						// honored, shape extent is not.
						_ => scene.lights.push(SceneLight::Point {
							node: node_id,
							name: node_name.clone(),
							color,
							intensity,
							radius: 0.0,
						}),
					}
				}
				_ => {}
			}
			for child in children.iter().rev() {
				let child_path = format!("{}/{child}", visit.path);
				stack.push(Visit {
					path: child_path,
					parent_id: node_id,
					inherited_mat: bound_mat,
					inherited_skel: visit.inherited_skel,
					parent_world: world,
					suppress_local_xform: false,
					parent_visible: visible,
					inherited_purpose: purpose.clone(),
				});
			}
		}
	}

	// Bind skinned USD meshes to their resolved Skeleton (remapping joint indices).
	for pending in pending_usd_skins {
		let resolved = pending
			.skeleton_path
			.as_deref()
			.and_then(|p| skeleton_by_path.get(p))
			.or_else(|| skeleton_by_path.values().next());
		let Some((skel_idx, old_to_new, _)) = resolved else {
			continue;
		};
		let remapped_influences: Vec<SkinInfluence> = pending
			.influences
			.into_iter()
			.map(|inf| {
				let joints = inf.joints.map(|j| {
					old_to_new
						.get(j as usize)
						.and_then(|&nj| u16::try_from(nj).ok())
						.unwrap_or(0)
				});
				SkinInfluence {
					joints,
					weights: inf.weights,
				}
			})
			.collect();
		let mesh = &scene.meshes[pending.mesh_index];
		animation.skins.push(SkinnedMeshBind {
			mesh_index: pending.mesh_index,
			node_index: pending.node_index,
			binding: SkinBinding {
				skeleton_index: *skel_idx,
				geom_bind_transform: pending.geom_bind_transform,
				influences: remapped_influences,
			},
			bind_positions: mesh.data.vertices.iter().map(|v| v.position).collect(),
			bind_normals: mesh.data.vertices.iter().map(|v| v.normal).collect(),
			bind_tangents: mesh_shading
				.get(pending.mesh_index)
				.and_then(|s| s.tangents.clone()),
		});
	}

	// Parse all discovered SkelAnimation prims into DenseSkeletalClips.
	// Honor each Skeleton's `rel skel:animationSource` first so sibling
	// SkelAnimation prims under separate SkelRoots bind to their own Skeleton.
	let mut anim_source_to_skel: HashMap<&str, usize> = HashMap::new();
	for (skel_idx, _, anim_source) in skeleton_by_path.values() {
		if let Some(src) = anim_source {
			anim_source_to_skel.insert(src.as_str(), *skel_idx);
		}
	}
	let mut anim_path_to_clip: HashMap<String, usize> = HashMap::new();
	for (anim_path, owner_skel) in anim_prims {
		let target_skel = anim_source_to_skel
			.get(anim_path.as_str())
			.copied()
			.or(owner_skel)
			.or_else(|| (!animation.skeletons.is_empty()).then_some(0));
		let Some(skel_idx) = target_skel else {
			continue;
		};
		if let Some(clip) = parse_usd_skel_animation(
			layer,
			&anim_path,
			skel_idx,
			&animation.skeletons[skel_idx].skeleton,
			stage_fps,
			stage_start_tc,
			stage_end_tc,
		) {
			let clip_idx = animation.clips.len();
			anim_path_to_clip.insert(anim_path, clip_idx);
			animation.clips.push(clip);
		}
	}
	// Honor each Skeleton's `rel skel:animationSource` for its per-skeleton active clip.
	let mut default_clip_set = false;
	for (skel_idx, _, anim_source) in skeleton_by_path.values() {
		if let Some(src) = anim_source
			&& let Some(&clip_idx) = anim_path_to_clip.get(src)
		{
			if let Some(skel) = animation.skeletons.get_mut(*skel_idx) {
				skel.active_clip = Some(clip_idx);
			}
			if !default_clip_set {
				animation.default_clip = clip_idx;
				default_clip_set = true;
			}
		}
	}

	// Fold collected xformOp timeSamples into one NodeTracks clip.
	if !pending_node_tracks.is_empty() {
		let mut end_time: f32 = 0.0;
		for track in &pending_node_tracks {
			for samples in [
				track.translation.as_ref().map(|s| &s.times),
				track.rotation.as_ref().map(|s| &s.times),
				track.scale.as_ref().map(|s| &s.times),
			]
			.into_iter()
			.flatten()
			{
				if let Some(&last) = samples.last() {
					end_time = end_time.max(last);
				}
			}
		}
		let end_frame = (end_time * stage_fps).ceil().max(1.0) as i32;
		animation.clips.push(AnimationClip {
			name: "NodeTracks".to_owned(),
			frames_per_second: stage_fps,
			start_frame: 0,
			end_frame,
			duration_seconds: end_time,
			data: AnimationClipData::NodeTracks(pending_node_tracks),
		});
	}

	animation.bind_default_skeleton_clips();
	animation.finalize(&scene);

	// A `RenderSettings.camera` relationship names the authored default
	// view. Settings can live outside the defaultPrim subtree, so scan the
	// layer rather than visited nodes; sorted paths keep the pick
	// deterministic (pxr defines no ordering between settings prims).
	let mut settings_paths: Vec<&String> = layer
		.specs
		.iter()
		.filter(|(_, s)| s.field("typeName").and_then(UsdValue::as_str) == Some("RenderSettings"))
		.map(|(p, _)| p)
		.collect();
	settings_paths.sort();
	for path in settings_paths {
		if let Some(target) = layer
			.property(path, "camera")
			.and_then(|s| s.field("targetPaths"))
			.and_then(UsdValue::as_path_list)
			.and_then(|p| p.into_iter().next())
		{
			render_camera_targets.push(target);
		}
	}
	scene.default_camera = render_camera_targets
		.first()
		.and_then(|target| camera_paths.iter().position(|p| p == target));

	if matches!(mode, Evaluation::Cage)
		&& scene.meshes.is_empty()
		&& scene.cameras.is_empty()
		&& scene.lights.is_empty()
		&& !animation.has_skeletons()
	{
		return Err(invalid(
			"USD stage contains no indexed mesh geometry, cameras, lights, or skeleton",
		));
	}
	validate_scene(&scene)?;
	// Texture provenance: invert the raw path→slot registry before the
	// pool is consumed; synthesized jobs (packing/spec-gloss rewrites)
	// land past the raw count and keep the empty label.
	scene.texture_paths = vec![String::new(); pool.next_image_index];
	for (path, index) in &pool.by_path {
		scene.texture_paths[*index] = path.clone();
	}
	let images = pool.decode_all(&mut inspection)?;
	Ok(SceneAsset::from_parts(
		scene,
		images,
		glb_materials,
		mesh_shading,
		inspection,
		animation,
	))
}

// ── Transform evaluation ─────────────────────────────────────────────────────

/// Rebuild a [`TransformTrack`] from a prim's `xformOp:transform.timeSamples`
/// (OA `NodeTracks` export or authored USD xform animation). `target_index`
/// is the scene node index the track drives. Returns `None` when the prim
/// has no transform time samples or a sample fails TRS decomposition.
fn node_track_from_time_samples(
	layer: &UsdLayer,
	prim_path: &str,
	target_index: usize,
	stage_fps: f32,
) -> Option<TransformTrack> {
	let samples = layer
		.property(prim_path, "xformOp:transform")?
		.time_samples()?;
	if samples.is_empty() {
		return None;
	}
	let fps = if stage_fps.is_finite() && stage_fps > 0.0 {
		stage_fps
	} else {
		30.0
	};
	let mut times = Vec::with_capacity(samples.len());
	let mut translations = Vec::with_capacity(samples.len());
	let mut rotations = Vec::with_capacity(samples.len());
	let mut scales = Vec::with_capacity(samples.len());
	for (time_code, value) in samples {
		let Some(m) = value.as_mat4() else {
			continue;
		};
		let mut tr = Transform::new();
		tr.set_matrix(m).ok()?;
		times.push((*time_code / f64::from(fps)) as f32);
		translations.push(tr.position());
		rotations.push(tr.rotation());
		scales.push(tr.scale());
	}
	if times.is_empty() {
		return None;
	}
	Some(TransformTrack {
		target_index,
		translation: Some(TrackSamples {
			times: times.clone(),
			values: translations,
			interpolation: AnimInterpolation::Linear,
		}),
		rotation: Some(TrackSamples {
			times: times.clone(),
			values: rotations,
			interpolation: AnimInterpolation::Linear,
		}),
		scale: Some(TrackSamples {
			times,
			values: scales,
			interpolation: AnimInterpolation::Linear,
		}),
	})
}

#[doc(hidden)]
pub fn evaluate_xform(layer: &UsdLayer, prim_path: &str) -> Result<(Transform, bool)> {
	let Some(order) = layer
		.attr_value(prim_path, "xformOpOrder")
		.and_then(UsdValue::as_tokens)
	else {
		return Ok((Transform::new(), true));
	};
	let mut mat = Mat4::identity();
	let mut visible = true;
	// OpenUSD row-vector composition: rightmost op applies first to local points.
	for raw_op in order.iter().rev() {
		if raw_op == "!resetXformStack!" {
			continue;
		}
		let (invert, op_name) = match raw_op.strip_prefix("!invert!") {
			Some(stripped) => (true, stripped),
			None => (false, raw_op.as_str()),
		};
		let Some(val) = layer.attr_value(prim_path, op_name) else {
			continue;
		};
		let kind = op_name
			.strip_prefix("xformOp:")
			.unwrap_or(op_name)
			.split(':')
			.next()
			.unwrap_or("");
		let op_mat = match kind {
			"transform" => match val.as_mat4() {
				Some(m) => {
					if !m.is_finite() {
						return Err(invalid("USD xformOp:transform is nonfinite"));
					}
					if m.try_normal_matrix(INVERSE_TOLERANCE).is_none() {
						visible = false;
						Mat4::identity()
					} else {
						m
					}
				}
				None => Mat4::identity(),
			},
			"translate" => {
				let t = val.as_vec3().unwrap_or([0.0; 3]);
				Mat4 {
					m: [
						[1.0, 0.0, 0.0, 0.0],
						[0.0, 1.0, 0.0, 0.0],
						[0.0, 0.0, 1.0, 0.0],
						[t[0], t[1], t[2], 1.0],
					],
				}
			}
			"scale" => {
				let s = val.as_vec3().unwrap_or([1.0; 3]);
				if s == [0.0; 3] || (s[0].abs() < 1e-8 && s[1].abs() < 1e-8 && s[2].abs() < 1e-8) {
					visible = false;
					Mat4::identity()
				} else {
					let sx = if s[0].abs() < 1e-8 { 1.0 } else { s[0] };
					let sy = if s[1].abs() < 1e-8 { 1.0 } else { s[1] };
					let sz = if s[2].abs() < 1e-8 { 1.0 } else { s[2] };
					Mat4 {
						m: [
							[sx, 0.0, 0.0, 0.0],
							[0.0, sy, 0.0, 0.0],
							[0.0, 0.0, sz, 0.0],
							[0.0, 0.0, 0.0, 1.0],
						],
					}
				}
			}
			"rotateX" => rot_x_mat(val.as_f32().unwrap_or(0.0).to_radians()),
			"rotateY" => rot_y_mat(val.as_f32().unwrap_or(0.0).to_radians()),
			"rotateZ" => rot_z_mat(val.as_f32().unwrap_or(0.0).to_radians()),
			"rotateXYZ" => {
				let r = val.as_vec3().unwrap_or([0.0; 3]);
				rot_x_mat(r[0].to_radians()) * rot_y_mat(r[1].to_radians()) * rot_z_mat(r[2].to_radians())
			}
			"rotateXZY" => {
				let r = val.as_vec3().unwrap_or([0.0; 3]);
				rot_x_mat(r[0].to_radians()) * rot_z_mat(r[2].to_radians()) * rot_y_mat(r[1].to_radians())
			}
			"rotateYXZ" => {
				let r = val.as_vec3().unwrap_or([0.0; 3]);
				rot_y_mat(r[1].to_radians()) * rot_x_mat(r[0].to_radians()) * rot_z_mat(r[2].to_radians())
			}
			"rotateYZX" => {
				let r = val.as_vec3().unwrap_or([0.0; 3]);
				rot_y_mat(r[1].to_radians()) * rot_z_mat(r[2].to_radians()) * rot_x_mat(r[0].to_radians())
			}
			"rotateZXY" => {
				let r = val.as_vec3().unwrap_or([0.0; 3]);
				rot_z_mat(r[2].to_radians()) * rot_x_mat(r[0].to_radians()) * rot_y_mat(r[1].to_radians())
			}
			"rotateZYX" => {
				let r = val.as_vec3().unwrap_or([0.0; 3]);
				rot_z_mat(r[2].to_radians()) * rot_y_mat(r[1].to_radians()) * rot_x_mat(r[0].to_radians())
			}
			"orient" => match val.as_quat() {
				Some(quat) => {
					let q = quat.try_normalized().unwrap_or_else(Quat::identity);
					Transform::new_trs_shear(
						Vec3::default(),
						q,
						Vec3 {
							x: 1.0,
							y: 1.0,
							z: 1.0,
						},
						Vec3::default(),
					)
					.get_matrix()
				}
				None => Mat4::identity(),
			},
			_ => Mat4::identity(),
		};
		let op_mat = if invert {
			op_mat.try_inverse(0.0).unwrap_or_else(Mat4::identity)
		} else {
			op_mat
		};
		mat *= op_mat;
	}
	if !mat.is_finite() || mat.try_normal_matrix(INVERSE_TOLERANCE).is_none() {
		return Ok((Transform::new(), false));
	}
	let mut transform = Transform::new();
	if transform.set_matrix(mat).is_err() {
		return Ok((Transform::new(), false));
	}
	Ok((transform, visible))
}

fn rot_x_mat(rad: f32) -> Mat4 {
	let (s, c) = rad.sin_cos();
	Mat4 {
		m: [
			[1.0, 0.0, 0.0, 0.0],
			[0.0, c, s, 0.0],
			[0.0, -s, c, 0.0],
			[0.0, 0.0, 0.0, 1.0],
		],
	}
}

fn rot_y_mat(rad: f32) -> Mat4 {
	let (s, c) = rad.sin_cos();
	Mat4 {
		m: [
			[c, 0.0, -s, 0.0],
			[0.0, 1.0, 0.0, 0.0],
			[s, 0.0, c, 0.0],
			[0.0, 0.0, 0.0, 1.0],
		],
	}
}

fn rot_z_mat(rad: f32) -> Mat4 {
	let (s, c) = rad.sin_cos();
	Mat4 {
		m: [
			[c, s, 0.0, 0.0],
			[-s, c, 0.0, 0.0],
			[0.0, 0.0, 1.0, 0.0],
			[0.0, 0.0, 0.0, 1.0],
		],
	}
}

// ── Material & UsdPreviewSurface resolution ──────────────────────────────────

fn resolve_material_binding(
	layer: &UsdLayer,
	prim_path: &str,
	mat_index_by_path: &HashMap<String, usize>,
) -> Option<usize> {
	for rel_name in ["material:binding:preview", "material:binding"] {
		if let Some(prop) = layer.property(prim_path, rel_name)
			&& let Some(paths) = prop.field("targetPaths").and_then(UsdValue::as_paths)
		{
			for target in paths {
				if let Some(&idx) = mat_index_by_path.get(target) {
					return Some(idx);
				}
			}
		}
	}
	None
}

/// `oa:map*` attribute names in `GlbMaterial.maps` order:
/// orm, normal, occlusion, emissive, transmission, coat, coat_roughness,
/// coat_normal, thickness.
const OA_MAP_ATTRS: [&str; 9] = [
	"oa:mapOrm",
	"oa:mapNormal",
	"oa:mapOcclusion",
	"oa:mapEmissive",
	"oa:mapTransmission",
	"oa:mapCoatColor",
	"oa:mapCoatRoughness",
	"oa:mapCoatNormal",
	"oa:mapThickness",
];

fn extract_oa_material_attrs(layer: &UsdLayer, mat_path: &str) -> OaMaterialAttrs {
	let a = |name: &str| layer.attr_value(mat_path, name);
	let f = |name: &str| a(name).and_then(UsdValue::as_f32);
	let b = |name: &str| a(name).and_then(UsdValue::as_bool);
	OaMaterialAttrs {
		kind: a("oa:materialKind")
			.and_then(UsdValue::as_str)
			.map(str::to_owned),
		name: a("oa:nodeName")
			.and_then(UsdValue::as_str)
			.map(str::to_owned),
		tint: a("oa:tint").and_then(UsdValue::as_vec4),
		color: a("oa:color").and_then(UsdValue::as_vec4),
		alpha_mode: a("oa:alphaMode").and_then(UsdValue::as_i32),
		unlit: b("oa:unlit"),
		uv_scale: a("oa:uvScale").and_then(UsdValue::as_vec2),
		uv_offset: a("oa:uvOffset").and_then(UsdValue::as_vec2),
		uv_rotation: f("oa:uvRotation"),
		base_color: a("oa:baseColor").and_then(UsdValue::as_vec3),
		metalness: f("oa:metalness"),
		roughness: f("oa:roughness"),
		diffuse_roughness: f("oa:diffuseRoughness"),
		normal_scale: f("oa:normalScale"),
		specular_ior: f("oa:specularIor"),
		specular_anisotropy: f("oa:specularAnisotropy"),
		specular_anisotropy_rotation: f("oa:specularAnisotropyRotation"),
		// `oa:specularTint` is the pre-rename spelling — accept it for files
		// written before the attr matched the OpenPBR name.
		specular_color: a("oa:specularColor")
			.and_then(UsdValue::as_vec3)
			.or_else(|| a("oa:specularTint").and_then(UsdValue::as_vec3)),
		transmission_weight: f("oa:transmissionWeight"),
		transmission_thickness: f("oa:transmissionThickness"),
		transmission_depth: f("oa:transmissionDepth"),
		transmission_color: a("oa:transmissionColor").and_then(UsdValue::as_vec3),
		emission_color: a("oa:emissionColor").and_then(UsdValue::as_vec3),
		emission_scale: f("oa:emissionScale"),
		coat_weight: f("oa:coatWeight"),
		coat_roughness: f("oa:coatRoughness"),
		coat_ior: f("oa:coatIor"),
		coat_color: a("oa:coatColor").and_then(UsdValue::as_vec3),
		sheen_weight: f("oa:sheenWeight"),
		sheen_roughness: f("oa:sheenRoughness"),
		sheen_color: a("oa:sheenColor").and_then(UsdValue::as_vec3),
		subsurface_weight: f("oa:subsurfaceWeight"),
		subsurface_color: a("oa:subsurfaceColor").and_then(UsdValue::as_vec3),
		subsurface_radius: a("oa:subsurfaceRadius").and_then(UsdValue::as_vec3),
		opacity: f("oa:opacity"),
		alpha_cutoff: f("oa:alphaCutoff"),
		flip_normal_y: b("oa:flipNormalY"),
		double_sided: b("oa:doubleSided"),
		occlusion_strength: f("oa:occlusionStrength"),
		authored_volume: b("oa:authoredVolume"),
		coat_normal_scale: f("oa:coatNormalScale"),
		uv1_mask: a("oa:uv1Mask").and_then(UsdValue::as_i32),
		mip_filters: a("oa:mipFilters")
			.and_then(UsdValue::as_int_array)
			.map(<[i32]>::to_vec),
		maps: OA_MAP_ATTRS.map(|name| a(name).and_then(UsdValue::as_str).map(str::to_owned)),
		map_opacity: a("oa:mapOpacity")
			.and_then(UsdValue::as_str)
			.map(str::to_owned),
		graph: a("oa:materialGraph")
			.and_then(UsdValue::as_str)
			.map(str::to_owned),
	}
}

/// Applies authored `oa:` material attributes over the preview-surface
/// translation. All fields are optional: files without `oa:` attributes
/// (foreign USD) return the preview translation untouched.
fn apply_oa_material(
	oa: &OaMaterialAttrs,
	parsed: &mut ParsedMaterial,
	pool: &UsdImagePool,
) -> Material {
	if let Some(name) = &oa.name {
		parsed.name = name.clone();
	}
	{
		let s = &mut parsed.surface;
		macro_rules! restore {
			($($field:ident),+) => {
				$(if let Some(v) = oa.$field { s.$field = v; })+
			};
		}
		restore!(
			base_color,
			metalness,
			roughness,
			diffuse_roughness,
			normal_scale,
			specular_ior,
			specular_anisotropy,
			specular_anisotropy_rotation,
			specular_color,
			transmission_weight,
			transmission_thickness,
			transmission_depth,
			transmission_color,
			emission_color,
			emission_scale,
			coat_weight,
			coat_roughness,
			coat_ior,
			coat_color,
			sheen_weight,
			sheen_roughness,
			sheen_color,
			subsurface_weight,
			subsurface_color,
			subsurface_radius,
			opacity,
			alpha_cutoff
		);
		if let Some(v) = oa.alpha_mode {
			s.alpha_mode = match v {
				1 => AlphaMode::AlphaTest,
				2 => AlphaMode::Blend,
				_ => AlphaMode::Opaque,
			};
		}
		if let Some(v) = oa.unlit {
			s.unlit = v;
		}
		if let Some(v) = oa.uv_scale {
			s.uv_scale = v;
		}
		if let Some(v) = oa.uv_offset {
			s.uv_offset = v;
		}
		if let Some(v) = oa.uv_rotation {
			s.uv_rotation = v;
		}
		if let Some(v) = &oa.graph {
			s.graph = Some(v.as_str().into());
		}
	}
	// When the `oa:` block is present it is authoritative for the renderer
	// map table — absent `oa:map*` attributes clear preview-derived slots,
	// so a synthesized `occlusion.connect` does not invent a map slot the
	// original material never had.
	let authoritative = oa.kind.is_some();
	let idx_of = |path: &str| pool.by_path.get(&normalize_entry_path(path)).copied();
	let map_idx = |path: &Option<String>| path.as_ref().and_then(|p| idx_of(p));
	if authoritative {
		for (slot, path) in oa.maps.iter().enumerate() {
			parsed.glb.maps[slot] = map_idx(path);
		}
		parsed.surface.orm_texture = parsed.glb.maps[0].map(|i| TextureHandle(i as u64 + 1));
		parsed.surface.normal_texture = parsed.glb.maps[1].map(|i| TextureHandle(i as u64 + 1));
		parsed.surface.occlusion_texture = parsed.glb.maps[2].map(|i| TextureHandle(i as u64 + 1));
		parsed.surface.emission_texture = parsed.glb.maps[3].map(|i| TextureHandle(i as u64 + 1));
		parsed.surface.transmission_texture = parsed.glb.maps[4].map(|i| TextureHandle(i as u64 + 1));
		parsed.surface.coat_weight_texture = parsed.glb.maps[5].map(|i| TextureHandle(i as u64 + 1));
		parsed.surface.coat_roughness_texture = parsed.glb.maps[6].map(|i| TextureHandle(i as u64 + 1));
		parsed.surface.coat_normal_texture = parsed.glb.maps[7].map(|i| TextureHandle(i as u64 + 1));
		parsed.surface.thickness_texture = parsed.glb.maps[8].map(|i| TextureHandle(i as u64 + 1));
		parsed.surface.opacity_texture = map_idx(&oa.map_opacity).map(|i| TextureHandle(i as u64 + 1));
	} else {
		for (slot, path) in oa.maps.iter().enumerate() {
			if let Some(path) = path {
				parsed.glb.maps[slot] = idx_of(path);
				let handle = parsed.glb.maps[slot].map(|i| TextureHandle(i as u64 + 1));
				match slot {
					0 => parsed.surface.orm_texture = handle,
					1 => parsed.surface.normal_texture = handle,
					2 => parsed.surface.occlusion_texture = handle,
					3 => parsed.surface.emission_texture = handle,
					4 => parsed.surface.transmission_texture = handle,
					5 => parsed.surface.coat_weight_texture = handle,
					6 => parsed.surface.coat_roughness_texture = handle,
					7 => parsed.surface.coat_normal_texture = handle,
					8 => parsed.surface.thickness_texture = handle,
					_ => {}
				}
			}
		}
		if let Some(path) = &oa.map_opacity {
			parsed.surface.opacity_texture = idx_of(path).map(|i| TextureHandle(i as u64 + 1));
		}
	}
	{
		let g = &mut parsed.glb;
		if let Some(v) = oa.flip_normal_y {
			g.flip_normal_y = v;
		}
		if let Some(v) = oa.double_sided {
			g.double_sided = v;
			parsed.surface.double_sided = v;
		}
		if let Some(v) = oa.occlusion_strength {
			g.occlusion_strength = v;
		}
		if let Some(v) = oa.authored_volume {
			g.authored_volume = v;
		}
		if let Some(v) = oa.coat_normal_scale {
			g.coat_normal_scale = v;
		}
		if let Some(v) = oa.uv1_mask {
			g.uv1_mask = v as u32;
		}
		if let Some(filters) = &oa.mip_filters {
			for (i, v) in filters.iter().enumerate().take(10) {
				g.mip_filters[i] = match v {
					1 => MaterialMipFilter::Nearest,
					2 => MaterialMipFilter::Linear,
					_ => MaterialMipFilter::Base,
				};
			}
		}
	}
	match oa.kind.as_deref() {
		Some("unlit") => Material::Unlit(UnlitMaterial {
			base_color_texture: parsed.surface.base_color_texture,
			tint: oa
				.tint
				.map(|[r, g, b, a]| Color { r, g, b, a })
				.unwrap_or_default(),
			uv_scale: oa.uv_scale.unwrap_or([1.0, 1.0]),
			uv_offset: oa.uv_offset.unwrap_or([0.0, 0.0]),
			alpha_mode: match oa.alpha_mode {
				Some(1) => AlphaMode::AlphaTest,
				Some(2) => AlphaMode::Blend,
				_ => AlphaMode::Opaque,
			},
		}),
		Some("flat") => Material::FlatColor(FlatColorMaterial {
			color: oa
				.color
				.map(|[r, g, b, a]| Color { r, g, b, a })
				.unwrap_or_default(),
			opacity: oa.opacity.unwrap_or(1.0),
		}),
		_ => Material::Surface(std::mem::take(&mut parsed.surface)),
	}
}

fn extract_material_input(layer: &UsdLayer, mat_path: &str) -> MaterialBuildInput {
	let name = mat_path
		.rsplit_once('/')
		.map_or(mat_path, |(_, n)| n)
		.to_owned();
	let mut out = MaterialBuildInput {
		mat_path: mat_path.to_owned(),
		name,
		double_sided: false,
		use_specular_workflow: false,
		diffuse_factor: [0.18, 0.18, 0.18],
		diffuse_tex: None,
		opacity_factor: 1.0,
		opacity_tex: None,
		opacity_threshold: 0.0,
		metallic_factor: 0.0,
		metallic_tex: None,
		roughness_factor: 0.5,
		roughness_tex: None,
		specular_factor: [0.0, 0.0, 0.0],
		specular_tex: None,
		glossiness_factor: 0.0,
		glossiness_tex: None,
		normal_tex: None,
		occlusion_tex: None,
		emissive_factor: [0.0, 0.0, 0.0],
		emissive_tex: None,
		emissive_authored: false,
		ior: 1.5,
		clearcoat: 0.0,
		clearcoat_roughness: 0.01,
		oa: extract_oa_material_attrs(layer, mat_path),
	};

	let shader_path = find_preview_surface_shader(layer, mat_path);
	let Some(shader_path) = shader_path else {
		out.diffuse_factor = [0.8, 0.8, 0.8];
		return out;
	};

	out.use_specular_workflow = layer
		.attr_value(&shader_path, "inputs:useSpecularWorkflow")
		.and_then(UsdValue::as_i32)
		.is_some_and(|v| v != 0);

	if let Some(v) = layer
		.attr_value(&shader_path, "inputs:diffuseColor")
		.and_then(UsdValue::as_vec3)
	{
		out.diffuse_factor = v.map(|c| c.clamp(0.0, 1.0));
	}
	out.diffuse_tex = resolve_uv_texture(layer, &shader_path, "inputs:diffuseColor");
	if out.diffuse_tex.is_some()
		&& layer
			.attr_value(&shader_path, "inputs:diffuseColor")
			.is_none()
	{
		out.diffuse_factor = [1.0, 1.0, 1.0];
	}

	if let Some(v) = layer
		.attr_value(&shader_path, "inputs:opacity")
		.and_then(UsdValue::as_f32)
	{
		out.opacity_factor = v.clamp(0.0, 1.0);
	}
	out.opacity_tex = resolve_uv_texture(layer, &shader_path, "inputs:opacity");
	if let Some(v) = layer
		.attr_value(&shader_path, "inputs:opacityThreshold")
		.and_then(UsdValue::as_f32)
	{
		out.opacity_threshold = v.clamp(0.0, 1.0);
	}

	if let Some(v) = layer
		.attr_value(&shader_path, "inputs:metallic")
		.and_then(UsdValue::as_f32)
	{
		out.metallic_factor = v.clamp(0.0, 1.0);
	}
	out.metallic_tex = resolve_uv_texture(layer, &shader_path, "inputs:metallic");

	if let Some(v) = layer
		.attr_value(&shader_path, "inputs:roughness")
		.and_then(UsdValue::as_f32)
	{
		out.roughness_factor = v.clamp(0.0, 1.0);
	}
	out.roughness_tex = resolve_uv_texture(layer, &shader_path, "inputs:roughness");

	if let Some(v) = layer
		.attr_value(&shader_path, "inputs:specularColor")
		.and_then(UsdValue::as_vec3)
	{
		out.specular_factor = v.map(|c| c.clamp(0.0, 1.0));
	}
	out.specular_tex = resolve_uv_texture(layer, &shader_path, "inputs:specularColor");
	if out.specular_tex.is_some()
		&& layer
			.attr_value(&shader_path, "inputs:specularColor")
			.is_none()
	{
		out.specular_factor = [1.0, 1.0, 1.0];
	}

	if let Some(v) = layer
		.attr_value(&shader_path, "inputs:glossiness")
		.and_then(UsdValue::as_f32)
	{
		out.glossiness_factor = v.clamp(0.0, 1.0);
	}
	out.glossiness_tex = resolve_uv_texture(layer, &shader_path, "inputs:glossiness");
	if out.glossiness_tex.is_some()
		&& layer
			.attr_value(&shader_path, "inputs:glossiness")
			.is_none()
	{
		out.glossiness_factor = 1.0;
	}

	out.normal_tex = resolve_uv_texture(layer, &shader_path, "inputs:normal");
	out.occlusion_tex = resolve_uv_texture(layer, &shader_path, "inputs:occlusion");

	if let Some(v) = layer
		.attr_value(&shader_path, "inputs:emissiveColor")
		.and_then(UsdValue::as_vec3)
	{
		out.emissive_factor = v.map(|c| c.max(0.0));
		out.emissive_authored = true;
	}
	out.emissive_tex = resolve_uv_texture(layer, &shader_path, "inputs:emissiveColor");
	if out.emissive_tex.is_some() && !out.emissive_authored {
		out.emissive_factor = [1.0, 1.0, 1.0];
	}

	if let Some(v) = layer
		.attr_value(&shader_path, "inputs:ior")
		.and_then(UsdValue::as_f32)
		&& v.is_finite()
		&& v >= 1.0
	{
		out.ior = v;
	}
	if let Some(v) = layer
		.attr_value(&shader_path, "inputs:clearcoat")
		.and_then(UsdValue::as_f32)
	{
		out.clearcoat = v.clamp(0.0, 1.0);
	}
	if let Some(v) = layer
		.attr_value(&shader_path, "inputs:clearcoatRoughness")
		.and_then(UsdValue::as_f32)
	{
		out.clearcoat_roughness = v.clamp(0.0, 1.0);
	}

	out
}

fn find_preview_surface_shader(layer: &UsdLayer, mat_path: &str) -> Option<String> {
	for out_name in ["outputs:surface", "outputs:glslfx:surface"] {
		if let Some(prop) = layer.property(mat_path, out_name)
			&& let Some(conns) = prop.field("connectionPaths").and_then(UsdValue::as_paths)
		{
			for conn in conns {
				let prim = conn.split_once('.').map_or(conn.as_str(), |(p, _)| p);
				if layer.attr_value(prim, "info:id").and_then(UsdValue::as_str) == Some("UsdPreviewSurface")
				{
					return Some(prim.to_owned());
				}
			}
		}
	}
	// Fallback: scan child shaders of Material for UsdPreviewSurface.
	for child in layer.prim_children(mat_path) {
		let child_path = format!("{mat_path}/{child}");
		if layer
			.attr_value(&child_path, "info:id")
			.and_then(UsdValue::as_str)
			== Some("UsdPreviewSurface")
		{
			return Some(child_path);
		}
	}
	None
}

fn resolve_uv_texture(layer: &UsdLayer, shader_path: &str, input_name: &str) -> Option<TexRef> {
	let prop = layer.property(shader_path, input_name)?;
	let conn = prop
		.field("connectionPaths")
		.and_then(UsdValue::as_paths)?
		.first()?;
	let (tex_prim, out_attr) = conn.split_once('.')?;
	if layer
		.attr_value(tex_prim, "info:id")
		.and_then(UsdValue::as_str)
		!= Some("UsdUVTexture")
	{
		return None;
	}
	let asset_path = layer
		.attr_value(tex_prim, "inputs:file")
		.and_then(UsdValue::as_str)?
		.to_owned();
	if asset_path.is_empty() {
		return None;
	}
	let out_channel = out_attr.strip_prefix("outputs:").unwrap_or(out_attr);
	let scale = layer
		.attr_value(tex_prim, "inputs:scale")
		.and_then(UsdValue::as_vec4)
		.unwrap_or([1.0, 1.0, 1.0, 1.0]);
	let bias = layer
		.attr_value(tex_prim, "inputs:bias")
		.and_then(UsdValue::as_vec4)
		.unwrap_or([0.0, 0.0, 0.0, 0.0]);
	let (uv_name, uv_scale, uv_offset, uv_rotation) = resolve_st_reader(layer, tex_prim);
	Some(TexRef {
		asset_path,
		channel: Channel::from_output(out_channel),
		scale,
		bias,
		uv_name,
		uv_scale,
		uv_offset,
		uv_rotation,
	})
}

fn resolve_st_reader(layer: &UsdLayer, tex_prim: &str) -> (String, [f32; 2], [f32; 2], f32) {
	let mut uv_scale = [1.0, 1.0];
	let mut uv_offset = [0.0, 0.0];
	let mut uv_rotation = 0.0_f32;
	let Some(st_conn) = layer
		.property(tex_prim, "inputs:st")
		.and_then(|p| p.field("connectionPaths"))
		.and_then(UsdValue::as_paths)
		.and_then(|v| v.first())
	else {
		return ("st".to_owned(), uv_scale, uv_offset, uv_rotation);
	};
	let mut cur = st_conn.split_once('.').map_or(st_conn.as_str(), |(p, _)| p);
	if layer.attr_value(cur, "info:id").and_then(UsdValue::as_str) == Some("UsdTransform2d") {
		if let Some(s) = layer
			.attr_value(cur, "inputs:scale")
			.and_then(UsdValue::as_vec2)
		{
			uv_scale = s;
		}
		if let Some(t) = layer
			.attr_value(cur, "inputs:translation")
			.and_then(UsdValue::as_vec2)
		{
			uv_offset = t;
		}
		if let Some(r) = layer
			.attr_value(cur, "inputs:rotation")
			.and_then(UsdValue::as_f32)
		{
			uv_rotation = r.to_radians();
		}
		if let Some(next_conn) = layer
			.property(cur, "inputs:in")
			.and_then(|p| p.field("connectionPaths"))
			.and_then(UsdValue::as_paths)
			.and_then(|v| v.first())
		{
			cur = next_conn
				.split_once('.')
				.map_or(next_conn.as_str(), |(p, _)| p);
		}
	}
	let uv_name = layer
		.attr_value(cur, "inputs:varname")
		.and_then(UsdValue::as_str)
		.unwrap_or("st")
		.to_owned();
	(uv_name, uv_scale, uv_offset, uv_rotation)
}

fn build_oa_material(
	input: MaterialBuildInput,
	pool: &mut UsdImagePool,
	inspection: &mut GlbInspection,
) -> ParsedMaterial {
	let raw_id = |tex: &Option<TexRef>, pool: &UsdImagePool| -> Option<usize> {
		let path = normalize_entry_path(&tex.as_ref()?.asset_path);
		pool.by_path.get(&path).copied()
	};

	let diff_raw = raw_id(&input.diffuse_tex, pool);
	let opac_raw = raw_id(&input.opacity_tex, pool);
	let metal_raw = raw_id(&input.metallic_tex, pool);
	let rough_raw = raw_id(&input.roughness_tex, pool);
	let spec_raw = raw_id(&input.specular_tex, pool);
	let gloss_raw = raw_id(&input.glossiness_tex, pool);
	let norm_raw = raw_id(&input.normal_tex, pool);
	let occl_raw = raw_id(&input.occlusion_tex, pool);
	let emis_raw = raw_id(&input.emissive_tex, pool);

	// Track UV set names across slots (`0 = base_color, 1 = orm, 2 = normal, 3 = occlusion, 4 = emissive`).
	let slot_texes: [Option<&TexRef>; 5] = [
		input
			.diffuse_tex
			.as_ref()
			.or(input.opacity_tex.as_ref())
			.or(input.specular_tex.as_ref()),
		input
			.roughness_tex
			.as_ref()
			.or(input.metallic_tex.as_ref())
			.or(input.glossiness_tex.as_ref())
			.or(input.specular_tex.as_ref()),
		input.normal_tex.as_ref(),
		input.occlusion_tex.as_ref(),
		input.emissive_tex.as_ref(),
	];
	let mut uv_names: Vec<String> = Vec::new();
	let mut uv_scale = [1.0, 1.0];
	let mut uv_offset = [0.0, 0.0];
	let mut uv_rotation = 0.0;
	for tex in slot_texes.into_iter().flatten() {
		if !uv_names.contains(&tex.uv_name) && uv_names.len() < 2 {
			uv_names.push(tex.uv_name.clone());
		}
		if uv_scale == [1.0, 1.0] && uv_offset == [0.0, 0.0] && uv_rotation == 0.0 {
			uv_scale = tex.uv_scale;
			uv_offset = tex.uv_offset;
			uv_rotation = tex.uv_rotation;
		}
	}
	let mut uv1_mask = 0_u32;
	if let Some(second_uv) = uv_names.get(1) {
		for (slot, tex) in slot_texes.iter().enumerate() {
			if tex.is_some_and(|t| &t.uv_name == second_uv) {
				uv1_mask |= 1_u32 << (16 + slot);
			}
		}
	}

	let alpha_mode = if input.opacity_threshold > 0.0 {
		AlphaMode::AlphaTest
	} else if opac_raw.is_some() || input.opacity_factor < 0.999 {
		AlphaMode::Blend
	} else {
		AlphaMode::Opaque
	};

	let mut mip_filters = [MaterialMipFilter::Linear; 10];
	let (base_color, opacity, metalness, roughness, base_color_tex, orm_tex) =
		if input.use_specular_workflow {
			let has_any_sg_tex =
				diff_raw.is_some() || opac_raw.is_some() || spec_raw.is_some() || gloss_raw.is_some();
			if has_any_sg_tex {
				for idx in [diff_raw, opac_raw, spec_raw, gloss_raw]
					.into_iter()
					.flatten()
				{
					pool.raw_usage[idx].host_decode = true;
				}
				let bc_idx = pool.alloc_synth();
				let orm_idx = pool.alloc_synth();
				let diff_scale = input
					.diffuse_tex
					.as_ref()
					.map_or([1.0; 3], |t| [t.scale[0], t.scale[1], t.scale[2]]);
				let spec_scale = input
					.specular_tex
					.as_ref()
					.map_or([1.0; 3], |t| [t.scale[0], t.scale[1], t.scale[2]]);
				let gloss_scale = input.glossiness_tex.as_ref().map_or(1.0, |t| t.scale[0]);
				pool.synth_jobs.push(SynthJob::SpecGloss {
					bc_index: bc_idx,
					orm_index: orm_idx,
					diffuse_img: diff_raw,
					diffuse_factor: [
						input.diffuse_factor[0] * diff_scale[0],
						input.diffuse_factor[1] * diff_scale[1],
						input.diffuse_factor[2] * diff_scale[2],
					],
					opacity_img: opac_raw.map(|i| {
						(
							i,
							input.opacity_tex.as_ref().map_or(Channel::A, |t| t.channel),
						)
					}),
					opacity_factor: input.opacity_factor,
					spec_img: spec_raw,
					spec_factor: [
						input.specular_factor[0] * spec_scale[0],
						input.specular_factor[1] * spec_scale[1],
						input.specular_factor[2] * spec_scale[2],
					],
					gloss_img: gloss_raw.map(|i| {
						(
							i,
							input
								.glossiness_tex
								.as_ref()
								.map_or(Channel::R, |t| t.channel),
						)
					}),
					gloss_factor: (input.glossiness_factor * gloss_scale).clamp(0.0, 1.0),
				});
				([1.0; 3], 1.0, 1.0, 1.0, Some(bc_idx), Some(orm_idx))
			} else {
				let (bc, m, r) = spec_gloss_to_metal_rough(
					input.diffuse_factor,
					input.specular_factor,
					input.glossiness_factor,
				);
				(bc, input.opacity_factor, m, r, None, None)
			}
		} else {
			// Metallic-Roughness workflow
			let same_alpha_tex = diff_raw.is_some()
				&& diff_raw == opac_raw
				&& input
					.opacity_tex
					.as_ref()
					.is_some_and(|t| t.channel == Channel::A);
			let (bc, op, bc_tex) = if opac_raw.is_some() && !same_alpha_tex {
				if let Some(d) = diff_raw {
					pool.raw_usage[d].host_decode = true;
				}
				if let Some(o) = opac_raw {
					pool.raw_usage[o].host_decode = true;
				}
				let dst = pool.alloc_synth();
				pool.synth_jobs.push(SynthJob::BaseColorOpacity {
					dst_index: dst,
					diffuse_img: diff_raw,
					diffuse_factor: input.diffuse_factor,
					opacity_img: opac_raw.map(|i| {
						(
							i,
							input.opacity_tex.as_ref().map_or(Channel::R, |t| t.channel),
						)
					}),
					opacity_factor: input.opacity_factor,
				});
				([1.0; 3], 1.0, Some(dst))
			} else if let Some(d) = diff_raw {
				pool.raw_usage[d].srgb = true;
				pool.raw_usage[d].srgb_mips = true;
				let scale = input
					.diffuse_tex
					.as_ref()
					.map_or([1.0; 3], |t| [t.scale[0], t.scale[1], t.scale[2]]);
				(
					[
						(input.diffuse_factor[0] * scale[0]).clamp(0.0, 1.0),
						(input.diffuse_factor[1] * scale[1]).clamp(0.0, 1.0),
						(input.diffuse_factor[2] * scale[2]).clamp(0.0, 1.0),
					],
					input.opacity_factor,
					Some(d),
				)
			} else {
				(input.diffuse_factor, input.opacity_factor, None)
			};

			let (m, r, orm) = if metal_raw.is_some() || rough_raw.is_some() {
				if let Some(mi) = metal_raw {
					pool.raw_usage[mi].host_decode = true;
					// Keep standalone metalness maps GPU-sampled so the node
					// editor can bind the original texture directly.
					if metal_raw != rough_raw {
						pool.raw_usage[mi].linear = true;
						pool.raw_usage[mi].linear_mips = true;
					}
				}
				if let Some(ri) = rough_raw {
					pool.raw_usage[ri].host_decode = true;
					if rough_raw != metal_raw {
						pool.raw_usage[ri].linear = true;
						pool.raw_usage[ri].linear_mips = true;
					}
				}
				let dst = pool.alloc_synth();
				// Keep untextured channels neutral (1.0) inside the synthetic
				// ORM image and leave their scalar factor on `SurfaceMaterial`
				// so both stock ORM shading and node-graph editing agree.
				pool.synth_jobs.push(SynthJob::Orm {
					dst_index: dst,
					rough_img: rough_raw.map(|i| {
						let t = input.roughness_tex.as_ref().unwrap();
						(i, t.scalar())
					}),
					rough_factor: 1.0,
					metal_img: metal_raw.map(|i| {
						let t = input.metallic_tex.as_ref().unwrap();
						(i, t.scalar())
					}),
					metal_factor: 1.0,
				});
				let m = if metal_raw.is_some() {
					1.0
				} else {
					input.metallic_factor
				};
				let r = if rough_raw.is_some() {
					1.0
				} else {
					input.roughness_factor
				};
				(m, r, Some(dst))
			} else {
				(input.metallic_factor, input.roughness_factor, None)
			};
			(bc, op, m, r, bc_tex, orm)
		};

	let normal_tex = norm_raw.inspect(|&i| {
		pool.raw_usage[i].linear = true;
		pool.raw_usage[i].linear_mips = true;
	});
	let occlusion_tex = occl_raw.map(|i| {
		let sample = input.occlusion_tex.as_ref().unwrap().scalar();
		if sample.channel.index() == 0 && sample.scale == 1.0 && sample.bias == 0.0 {
			pool.raw_usage[i].linear = true;
			pool.raw_usage[i].linear_mips = true;
			i
		} else {
			pool.raw_usage[i].host_decode = true;
			let dst = pool.alloc_synth();
			pool.synth_jobs.push(SynthJob::Occlusion {
				dst_index: dst,
				src_img: i,
				sample,
			});
			dst
		}
	});
	let emissive_tex = emis_raw.inspect(|&i| {
		pool.raw_usage[i].srgb = true;
		pool.raw_usage[i].srgb_mips = true;
	});

	let maps = [
		orm_tex,
		normal_tex,
		occlusion_tex,
		emissive_tex,
		None,
		None,
		None,
		None,
		None,
	];
	if maps.iter().any(Option::is_some) {
		inspection.lighting_maps = true;
	}
	for (slot, map) in maps.iter().enumerate() {
		if map.is_none() {
			mip_filters[slot + 1] = MaterialMipFilter::Base;
		}
	}
	if base_color_tex.is_none() {
		mip_filters[0] = MaterialMipFilter::Base;
	}

	let emissive_peak = input.emissive_factor[0]
		.max(input.emissive_factor[1])
		.max(input.emissive_factor[2]);
	let (emission_color, emission_scale) = if emissive_peak > 1.0 {
		(
			[
				input.emissive_factor[0] / emissive_peak,
				input.emissive_factor[1] / emissive_peak,
				input.emissive_factor[2] / emissive_peak,
			],
			emissive_peak,
		)
	} else if emissive_peak > 0.0 || emissive_tex.is_some() {
		(
			input.emissive_factor,
			if emissive_peak > 0.0 { 1.0 } else { 0.0 },
		)
	} else {
		([0.0; 3], 0.0)
	};

	// Separate roughness/metalness textures (e.g. Quixel USD assets where
	// `inputs:roughness` and `inputs:metallic` reference distinct maps) stay
	// directly addressable on `SurfaceMaterial` alongside the packed `orm_tex`.
	let distinct_mr = !input.use_specular_workflow && rough_raw != metal_raw;
	let roughness_texture = distinct_mr
		.then_some(rough_raw)
		.flatten()
		.map(|i| TextureHandle(i as u64 + 1));
	let metalness_texture = distinct_mr
		.then_some(metal_raw)
		.flatten()
		.map(|i| TextureHandle(i as u64 + 1));
	let standalone_opacity = opac_raw
		.filter(|&o| Some(o) != diff_raw)
		.inspect(|&i| {
			pool.raw_usage[i].linear = true;
			pool.raw_usage[i].linear_mips = true;
		})
		.map(|i| TextureHandle(i as u64 + 1));

	ParsedMaterial {
		name: input.name,
		surface: SurfaceMaterial {
			base_color,
			base_color_texture: base_color_tex.map(|i| TextureHandle(i as u64 + 1)),
			orm_texture: orm_tex.map(|i| TextureHandle(i as u64 + 1)),
			roughness_texture,
			metalness_texture,
			occlusion_texture: occlusion_tex.map(|i| TextureHandle(i as u64 + 1)),
			normal_texture: normal_tex.map(|i| TextureHandle(i as u64 + 1)),
			emission_texture: emissive_tex.map(|i| TextureHandle(i as u64 + 1)),
			opacity_texture: standalone_opacity,
			metalness,
			roughness,
			specular_ior: input.ior,
			coat_weight: input.clearcoat,
			coat_roughness: input.clearcoat_roughness,
			emission_color,
			emission_scale,
			opacity,
			alpha_mode,
			alpha_cutoff: if input.opacity_threshold > 0.0 {
				input.opacity_threshold
			} else {
				0.5
			},
			double_sided: input.double_sided,
			uv_scale,
			uv_offset,
			uv_rotation,
			..SurfaceMaterial::default()
		},
		glb: GlbMaterial {
			flip_normal_y: true,
			double_sided: input.double_sided,
			maps,
			mip_filters,
			occlusion_strength: 1.0,
			authored_volume: false,
			coat_normal_scale: 1.0,
			uv1_mask,
		},
		uv_names,
	}
}

// ── Mesh triangulation & primvar decoding ────────────────────────────────────

struct GeomSubsetInfo {
	faces: Vec<usize>,
	material: Option<usize>,
}

fn collect_geom_subsets(
	layer: &UsdLayer,
	mesh_path: &str,
	mat_index_by_path: &HashMap<String, usize>,
) -> Vec<GeomSubsetInfo> {
	let mut out = Vec::new();
	for child in layer.prim_children(mesh_path) {
		let child_path = format!("{mesh_path}/{child}");
		let Some(spec) = layer.spec(&child_path) else {
			continue;
		};
		if spec.field("typeName").and_then(UsdValue::as_str) != Some("GeomSubset") {
			continue;
		}
		let family = layer
			.attr_value(&child_path, "familyName")
			.and_then(UsdValue::as_str)
			.unwrap_or("materialBind");
		if family != "materialBind" {
			continue;
		}
		let Some(UsdValue::IntArray(indices)) = layer.attr_value(&child_path, "indices") else {
			continue;
		};
		let faces: Vec<usize> = indices
			.iter()
			.filter_map(|&i| usize::try_from(i).ok())
			.collect();
		if !faces.is_empty() {
			out.push(GeomSubsetInfo {
				faces,
				material: resolve_material_binding(layer, &child_path, mat_index_by_path),
			});
		}
	}
	out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Interp {
	Vertex,
	Varying,
	FaceVarying,
	Uniform,
	Constant,
}

impl Interp {
	fn parse(s: Option<&str>) -> Self {
		match s {
			Some("faceVarying") => Self::FaceVarying,
			Some("varying") => Self::Varying,
			Some("uniform") => Self::Uniform,
			Some("constant") => Self::Constant,
			_ => Self::Vertex,
		}
	}
}

struct Primvar2<'a> {
	values: &'a [[f32; 2]],
	indices: Option<&'a [i32]>,
	interp: Interp,
}

impl<'a> Primvar2<'a> {
	fn raw_sample(&self, vertex_idx: usize, corner_idx: usize, face_idx: usize) -> [f32; 2] {
		let raw_idx = match self.interp {
			Interp::Vertex | Interp::Varying => vertex_idx,
			Interp::FaceVarying => corner_idx,
			Interp::Uniform => face_idx,
			Interp::Constant => 0,
		};
		let val_idx = match self.indices {
			Some(idxs) => idxs
				.get(raw_idx)
				.and_then(|&v| usize::try_from(v).ok())
				.unwrap_or(0),
			None => raw_idx,
		};
		self.values.get(val_idx).copied().unwrap_or([0.0, 0.0])
	}

	fn sample(&self, vertex_idx: usize, corner_idx: usize, face_idx: usize) -> [f32; 2] {
		let [u, v] = self.raw_sample(vertex_idx, corner_idx, face_idx);
		// USD uses bottom-left texture origin; flip V to OA's top-left origin.
		[u, 1.0 - v]
	}
}

struct Primvar3<'a> {
	values: &'a [[f32; 3]],
	indices: Option<&'a [i32]>,
	interp: Interp,
}

impl<'a> Primvar3<'a> {
	fn sample(&self, vertex_idx: usize, corner_idx: usize, face_idx: usize) -> Vec3 {
		let raw_idx = match self.interp {
			Interp::Vertex | Interp::Varying => vertex_idx,
			Interp::FaceVarying => corner_idx,
			Interp::Uniform => face_idx,
			Interp::Constant => 0,
		};
		let val_idx = match self.indices {
			Some(idxs) => idxs
				.get(raw_idx)
				.and_then(|&v| usize::try_from(v).ok())
				.unwrap_or(0),
			None => raw_idx,
		};
		let [x, y, z] = self.values.get(val_idx).copied().unwrap_or([0.0, 0.0, 1.0]);
		let len = (x * x + y * y + z * z).sqrt();
		if len.is_finite() && len > 1e-6 {
			Vec3 {
				x: x / len,
				y: y / len,
				z: z / len,
			}
		} else {
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 1.0,
			}
		}
	}
}

fn find_uv_primvar<'a>(layer: &'a UsdLayer, mesh_path: &str, name: &str) -> Option<Primvar2<'a>> {
	let candidates = [
		format!("primvars:{name}"),
		"primvars:st".to_owned(),
		"primvars:st0".to_owned(),
		"primvars:UVMap".to_owned(),
	];
	for attr in candidates {
		if let Some(prop) = layer.property(mesh_path, &attr)
			&& let Some(UsdValue::Vec2fArray(values)) = prop.static_value()
		{
			let interp = Interp::parse(prop.field("interpolation").and_then(UsdValue::as_str));
			let idx_name = format!("{attr}:indices");
			let indices = layer
				.attr_value(mesh_path, &idx_name)
				.and_then(|v| match v {
					UsdValue::IntArray(arr) => Some(arr.as_slice()),
					_ => None,
				});
			return Some(Primvar2 {
				values,
				indices,
				interp,
			});
		}
	}
	// Last-resort scan for any Vec2fArray primvar on the mesh.
	for prop_name in layer.properties(mesh_path) {
		if prop_name.starts_with("primvars:")
			&& let Some(prop) = layer.property(mesh_path, prop_name)
			&& let Some(UsdValue::Vec2fArray(values)) = prop.static_value()
		{
			let interp = Interp::parse(prop.field("interpolation").and_then(UsdValue::as_str));
			let idx_name = format!("{prop_name}:indices");
			let indices = layer
				.attr_value(mesh_path, &idx_name)
				.and_then(|v| match v {
					UsdValue::IntArray(arr) => Some(arr.as_slice()),
					_ => None,
				});
			return Some(Primvar2 {
				values,
				indices,
				interp,
			});
		}
	}
	None
}

fn find_normals_primvar<'a>(layer: &'a UsdLayer, mesh_path: &str) -> Option<Primvar3<'a>> {
	for attr in ["normals", "primvars:normals"] {
		if let Some(prop) = layer.property(mesh_path, attr)
			&& let Some(UsdValue::Vec3fArray(values)) = prop.static_value()
		{
			let interp = Interp::parse(prop.field("interpolation").and_then(UsdValue::as_str));
			let idx_name = format!("{attr}:indices");
			let indices = layer
				.attr_value(mesh_path, &idx_name)
				.and_then(|v| match v {
					UsdValue::IntArray(arr) => Some(arr.as_slice()),
					_ => None,
				});
			return Some(Primvar3 {
				values,
				indices,
				interp,
			});
		}
	}
	None
}

#[allow(clippy::too_many_arguments)]
type UsdMeshPrim = (
	MeshData,
	GlbMeshShading,
	Option<usize>,
	Option<Vec<SkinInfluence>>,
);

fn read_usd_point_skin_influences(
	layer: &UsdLayer,
	mesh_path: &str,
	point_count: usize,
) -> Option<Vec<SkinInfluence>> {
	let idx_prop = layer.property(mesh_path, "primvars:skel:jointIndices")?;
	let wgt_prop = layer.property(mesh_path, "primvars:skel:jointWeights")?;
	let UsdValue::IntArray(indices) = idx_prop.static_value()? else {
		return None;
	};
	let UsdValue::FloatArray(weights) = wgt_prop.static_value()? else {
		return None;
	};
	if indices.is_empty() || indices.len() != weights.len() {
		return None;
	}
	let elem_size = idx_prop
		.field("elementSize")
		.and_then(UsdValue::as_i32)
		.and_then(|v| usize::try_from(v).ok())
		.filter(|&v| v > 0)
		.unwrap_or_else(|| (indices.len() / point_count.max(1)).max(1));
	let constant = idx_prop.field("interpolation").and_then(UsdValue::as_str) == Some("constant");
	let mut out = Vec::with_capacity(point_count);
	for vi in 0..point_count {
		let base = if constant { 0 } else { vi * elem_size };
		if base + elem_size > indices.len() {
			out.push(SkinInfluence::default());
			continue;
		}
		// Keep the top-4 largest weights if elementSize > 4.
		let mut pairs: [(u16, f32); 4] = [(0, 0.0); 4];
		for k in 0..elem_size {
			let j = u16::try_from(indices[base + k]).unwrap_or(0);
			let w = weights[base + k];
			if !w.is_finite() || w <= 0.0 {
				continue;
			}
			if k < 4 {
				pairs[k] = (j, w);
			} else if let Some(min_slot) = pairs
				.iter()
				.enumerate()
				.min_by(|a, b| a.1.1.total_cmp(&b.1.1))
				.map(|(slot, _)| slot)
				&& w > pairs[min_slot].1
			{
				pairs[min_slot] = (j, w);
			}
		}
		out.push(SkinInfluence::normalized(
			[pairs[0].0, pairs[1].0, pairs[2].0, pairs[3].0],
			[pairs[0].1, pairs[1].1, pairs[2].1, pairs[3].1],
		));
	}
	Some(out)
}

fn parse_usd_skel_animation(
	layer: &UsdLayer,
	anim_path: &str,
	skeleton_index: usize,
	skeleton: &Skeleton,
	stage_fps: f32,
	stage_start_tc: Option<f64>,
	stage_end_tc: Option<f64>,
) -> Option<AnimationClip> {
	let anim_joints = layer
		.attr_value(anim_path, "joints")
		.and_then(UsdValue::as_tokens)?;
	if anim_joints.is_empty() {
		return None;
	}

	// Map each animation channel to its target joint index in `skeleton`.
	let mut mapped_channels: Vec<(usize, u32)> = Vec::with_capacity(anim_joints.len());
	for (src_ch, path) in anim_joints.iter().enumerate() {
		if let Some(skel_joint) = skeleton.find_joint(path) {
			mapped_channels.push((src_ch, skel_joint));
		}
	}
	if mapped_channels.is_empty() {
		return None;
	}
	let src_n = anim_joints.len();
	let ch_n = mapped_channels.len();

	let rot_prop = layer.property(anim_path, "rotations");
	let trans_prop = layer.property(anim_path, "translations");
	let scale_prop = layer.property(anim_path, "scales");

	let rot_samples = rot_prop.and_then(|p| p.time_samples());
	let trans_samples = trans_prop.and_then(|p| p.time_samples());
	let scale_samples = scale_prop.and_then(|p| p.time_samples());

	let rot_static = rot_prop
		.and_then(|p| p.field("default"))
		.and_then(UsdValue::as_quat_array);
	let trans_static = trans_prop
		.and_then(|p| p.field("default"))
		.and_then(UsdValue::as_vec3_array);
	let scale_static = scale_prop
		.and_then(|p| p.field("default"))
		.and_then(UsdValue::as_vec3_array);

	// Build sorted unique union of timeCodes across all time-sampled tracks.
	let mut time_codes: Vec<f64> = Vec::new();
	if let Some(samples) = rot_samples {
		time_codes.extend(samples.iter().map(|(t, _)| *t));
	}
	if let Some(samples) = trans_samples {
		time_codes.extend(samples.iter().map(|(t, _)| *t));
	}
	if let Some(samples) = scale_samples {
		time_codes.extend(samples.iter().map(|(t, _)| *t));
	}
	time_codes.retain(|t| t.is_finite());
	time_codes.sort_by(f64::total_cmp);
	time_codes.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-6);
	if time_codes.is_empty() {
		// Static pose SkelAnimation (single frame at startTimeCode or 0).
		time_codes.push(stage_start_tc.unwrap_or(0.0));
	}

	let hold_sample = |samples: &[(f64, UsdValue)], tc: f64| -> usize {
		let pos = samples.partition_point(|(t, _)| *t <= tc + 1.0e-6);
		pos.saturating_sub(1)
	};

	let frames = time_codes.len();
	let fps = if stage_fps.is_finite() && stage_fps > 0.0 {
		stage_fps
	} else {
		30.0
	};
	let frame_times: Vec<f32> = time_codes
		.iter()
		.map(|&tc| (tc / f64::from(fps)) as f32)
		.collect();

	// Pack translations (frame-major if time-sampled, single-frame if static).
	let mut translations = Vec::new();
	if let Some(samples) = trans_samples
		&& !samples.is_empty()
	{
		translations.reserve(frames * ch_n);
		for &tc in &time_codes {
			let idx = hold_sample(samples, tc);
			let arr = samples[idx].1.as_vec3_array();
			for &(src_ch, _) in &mapped_channels {
				let v = arr
					.filter(|a| a.len() >= src_n)
					.map(|a| a[src_ch])
					.unwrap_or([0.0; 3]);
				translations.push(Vec3 {
					x: v[0],
					y: v[1],
					z: v[2],
				});
			}
		}
	} else if let Some(arr) = trans_static
		&& arr.len() >= src_n
	{
		translations.reserve(ch_n);
		for &(src_ch, _) in &mapped_channels {
			let v = arr[src_ch];
			translations.push(Vec3 {
				x: v[0],
				y: v[1],
				z: v[2],
			});
		}
	}

	// Pack rotations (frame-major if time-sampled, single-frame if static).
	let mut rotations = Vec::new();
	if let Some(samples) = rot_samples
		&& !samples.is_empty()
	{
		rotations.reserve(frames * ch_n);
		for &tc in &time_codes {
			let idx = hold_sample(samples, tc);
			let arr = samples[idx].1.as_quat_array();
			for &(src_ch, _) in &mapped_channels {
				let q = arr
					.filter(|a| a.len() >= src_n)
					.map(|a| {
						let [x, y, z, w] = a[src_ch];
						Quat { x, y, z, w }
							.try_normalized()
							.unwrap_or_else(Quat::identity)
					})
					.unwrap_or_else(Quat::identity);
				rotations.push(q);
			}
		}
	} else if let Some(arr) = rot_static
		&& arr.len() >= src_n
	{
		rotations.reserve(ch_n);
		for &(src_ch, _) in &mapped_channels {
			let [x, y, z, w] = arr[src_ch];
			rotations.push(
				Quat { x, y, z, w }
					.try_normalized()
					.unwrap_or_else(Quat::identity),
			);
		}
	}

	// Pack scales (skip if all unit `(1, 1, 1)` to save work during playback).
	let mut scales = Vec::new();
	if let Some(samples) = scale_samples
		&& !samples.is_empty()
	{
		scales.reserve(frames * ch_n);
		for &tc in &time_codes {
			let idx = hold_sample(samples, tc);
			let arr = samples[idx].1.as_vec3_array();
			for &(src_ch, _) in &mapped_channels {
				let s = arr
					.filter(|a| a.len() >= src_n)
					.map(|a| a[src_ch])
					.unwrap_or([1.0; 3]);
				scales.push(Vec3 {
					x: s[0],
					y: s[1],
					z: s[2],
				});
			}
		}
	} else if let Some(arr) = scale_static
		&& arr.len() >= src_n
	{
		let non_unit = mapped_channels.iter().any(|&(src_ch, _)| {
			let s = arr[src_ch];
			(s[0] - 1.0).abs() > 1.0e-4 || (s[1] - 1.0).abs() > 1.0e-4 || (s[2] - 1.0).abs() > 1.0e-4
		});
		if non_unit {
			scales.reserve(ch_n);
			for &(src_ch, _) in &mapped_channels {
				let s = arr[src_ch];
				scales.push(Vec3 {
					x: s[0],
					y: s[1],
					z: s[2],
				});
			}
		}
	}

	if translations.is_empty() && rotations.is_empty() && scales.is_empty() {
		return None;
	}

	// Check uniform spacing for O(1) direct indexing.
	let frame_step = if frames > 1 {
		frame_times[1] - frame_times[0]
	} else {
		1.0 / fps
	};
	let is_uniform = frames > 1
		&& frame_step > 1.0e-6
		&& frame_times.windows(2).all(|w| {
			let dt = w[1] - w[0];
			(dt - frame_step).abs() <= frame_step * 1.0e-3 + 1.0e-5
		});

	let first_tc = time_codes[0];
	let last_tc = *time_codes.last().unwrap_or(&first_tc);
	let start_frame = stage_start_tc.unwrap_or(first_tc).min(first_tc).round() as i32;
	let end_frame = stage_end_tc
		.unwrap_or(last_tc)
		.max(last_tc)
		.round()
		.max(start_frame as f64) as i32;
	let duration_seconds = ((last_tc - first_tc).max(0.0) / f64::from(fps)) as f32;
	let name = anim_path
		.rsplit_once('/')
		.map_or(anim_path, |(_, leaf)| leaf)
		.to_owned();

	Some(AnimationClip {
		name,
		frames_per_second: fps,
		start_frame,
		end_frame,
		duration_seconds,
		data: AnimationClipData::DenseSkeletal(DenseSkeletalClip {
			skeleton_index,
			joint_indices: mapped_channels.into_iter().map(|(_, j)| j).collect(),
			frame_times,
			translations,
			rotations,
			scales,
			is_uniform,
			frame_step,
		}),
	})
}

fn build_usd_mesh(
	layer: &UsdLayer,
	mesh_path: &str,
	default_mat: Option<usize>,
	subsets: &[GeomSubsetInfo],
	mat_uv_names: &[Vec<String>],
	totals: (&mut usize, &mut usize),
	mode: Evaluation,
) -> Result<Vec<UsdMeshPrim>> {
	let (total_verts, total_indices) = totals;
	let Some(UsdValue::Vec3fArray(points)) = layer.attr_value(mesh_path, "points") else {
		return Ok(Vec::new());
	};
	let Some(UsdValue::IntArray(face_counts)) = layer.attr_value(mesh_path, "faceVertexCounts")
	else {
		return Ok(Vec::new());
	};
	let Some(UsdValue::IntArray(face_indices)) = layer.attr_value(mesh_path, "faceVertexIndices")
	else {
		return Ok(Vec::new());
	};
	if points.is_empty() || face_counts.is_empty() || face_indices.is_empty() {
		return Ok(Vec::new());
	}

	let left_handed = layer
		.attr_value(mesh_path, "orientation")
		.and_then(UsdValue::as_str)
		== Some("leftHanded");
	let normals = find_normals_primvar(layer, mesh_path);
	let point_influences = read_usd_point_skin_influences(layer, mesh_path, points.len());

	// Precompute face corner start offsets.
	let mut face_starts = Vec::with_capacity(face_counts.len());
	let mut cursor = 0_usize;
	for &count in face_counts {
		let c = usize::try_from(count).map_err(|_| invalid("negative USD faceVertexCount"))?;
		face_starts.push(cursor);
		cursor = cursor
			.checked_add(c)
			.ok_or_else(|| invalid("USD faceVertexIndices overflow"))?;
	}
	if cursor > face_indices.len() {
		return Err(invalid(
			"USD faceVertexIndices shorter than sum of faceVertexCounts",
		));
	}
	let refinement = (matches!(mode, Evaluation::Preview)
		&& point_influences.is_none()
		&& cursor <= OA_USD_MAX_SUBDIV_CORNERS_PER_MESH
		&& points.len() <= OA_USD_MAX_SUBDIV_CORNERS_PER_MESH
		&& face_counts.len() <= OA_USD_MAX_SUBDIV_CORNERS_PER_MESH
		&& total_verts.saturating_add((cursor * 4).max(points.len() + cursor + face_counts.len()))
			<= OA_USD_MAX_SUBDIV_PREVIEW_VERTICES
		&& total_indices.saturating_add(cursor * 6) <= OA_USD_MAX_INDICES)
		.then(|| Subdivision::build(layer, mesh_path, points.len(), face_counts, face_indices))
		.flatten();
	if refinement.as_ref().is_some_and(|sub| sub.counts.is_empty()) {
		return Ok(Vec::new());
	}
	let refined_points = refinement
		.as_ref()
		.map(|sub| sub.interpolate(|i| points[i], false));
	let refined_normals = refinement
		.as_ref()
		.zip(refined_points.as_ref())
		.map(|(sub, points)| sub.normals(points, left_handed));

	// Partition faces into `(face_list, material_index)` groups.
	let mut groups: Vec<(Vec<usize>, Option<usize>)> = Vec::new();
	if subsets.is_empty() {
		groups.push(((0..face_counts.len()).collect(), default_mat));
	} else {
		let mut covered = vec![false; face_counts.len()];
		for sub in subsets {
			let mut faces = Vec::new();
			for &f in &sub.faces {
				if f < face_counts.len() && !covered[f] {
					covered[f] = true;
					faces.push(f);
				}
			}
			if !faces.is_empty() {
				groups.push((faces, sub.material.or(default_mat)));
			}
		}
		let remainder: Vec<usize> = (0..face_counts.len()).filter(|&f| !covered[f]).collect();
		if !remainder.is_empty() {
			groups.push((remainder, default_mat));
		}
	}

	let (points, face_counts, face_indices) =
		if let Some((sub, points)) = refinement.as_ref().zip(refined_points.as_ref()) {
			face_starts = (0..sub.counts.len()).map(|face| face * 4).collect();
			for (faces, _) in &mut groups {
				*faces = faces
					.iter()
					.flat_map(|&face| sub.children[face].clone())
					.collect();
			}
			(
				points.as_slice(),
				sub.counts.as_slice(),
				sub.indices.as_slice(),
			)
		} else {
			(
				points.as_slice(),
				face_counts.as_slice(),
				face_indices.as_slice(),
			)
		};
	let normals = if let Some((values, interp)) = &refined_normals {
		Some(Primvar3 {
			values,
			interp: *interp,
			indices: None,
		})
	} else {
		normals
	};
	let mut results = Vec::with_capacity(groups.len());
	for (faces, mat_idx) in groups {
		let uv_names = mat_idx.map_or(&[][..], |i| mat_uv_names[i].as_slice());
		let uv0 = find_uv_primvar(
			layer,
			mesh_path,
			uv_names.first().map_or("st", String::as_str),
		);
		let uv1_pv = uv_names
			.get(1)
			.and_then(|name| find_uv_primvar(layer, mesh_path, name));
		let refined_uv0 = refinement
			.as_ref()
			.zip(uv0.as_ref())
			.map(|(sub, pv)| sub.uv(pv));
		let refined_uv1 = refinement
			.as_ref()
			.zip(uv1_pv.as_ref())
			.map(|(sub, pv)| sub.uv(pv));
		let uv0 = preview_uv(uv0, refined_uv0.as_ref());
		let uv1_pv = preview_uv(uv1_pv, refined_uv1.as_ref());

		let can_share_vertices = subsets.is_empty()
			&& normals.as_ref().is_none_or(|n| {
				matches!(n.interp, Interp::Vertex | Interp::Varying) && n.indices.is_none()
			}) && uv0
			.as_ref()
			.is_none_or(|u| matches!(u.interp, Interp::Vertex | Interp::Varying) && u.indices.is_none())
			&& uv1_pv.as_ref().is_none_or(|u| {
				matches!(u.interp, Interp::Vertex | Interp::Varying) && u.indices.is_none()
			});

		let mut vertices = Vec::new();
		let mut indices = Vec::new();
		let mut uv1_out = uv1_pv.as_ref().map(|_| Vec::new());
		let mut vert_influences = point_influences.as_ref().map(|_| Vec::new());

		if can_share_vertices {
			vertices.reserve(points.len());
			if let Some(u1) = &mut uv1_out {
				u1.reserve(points.len());
			}
			if let (Some(src), Some(dst)) = (&point_influences, &mut vert_influences) {
				dst.extend_from_slice(src);
			}
			for (vi, &[x, y, z]) in points.iter().enumerate() {
				if !x.is_finite() || !y.is_finite() || !z.is_finite() {
					return Err(invalid("USD mesh vertex position is nonfinite"));
				}
				let normal = normals.as_ref().map_or(
					Vec3 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
					},
					|n| n.sample(vi, vi, 0),
				);
				let [u, v] = uv0.as_ref().map_or([0.0, 0.0], |pv| pv.sample(vi, vi, 0));
				if let (Some(pv), Some(out)) = (&uv1_pv, &mut uv1_out) {
					let [u1, v1] = pv.sample(vi, vi, 0);
					out.push(Vec2 { x: u1, y: v1 });
				}
				vertices.push(MeshVertex {
					position: Vec3 { x, y, z },
					normal,
					uv: Vec2 { x: u, y: v },
					color: Vec4 {
						x: 1.0,
						y: 1.0,
						z: 1.0,
						w: 1.0,
					},
				});
			}
			for &face_idx in &faces {
				let c = face_counts[face_idx] as usize;
				if c < 3 {
					continue;
				}
				let start = face_starts[face_idx];
				let v0 = usize::try_from(face_indices[start])
					.ok()
					.filter(|&i| i < points.len())
					.ok_or_else(|| invalid("USD faceVertexIndex out of bounds"))?;
				for k in 1..c - 1 {
					let v1 = usize::try_from(face_indices[start + k])
						.ok()
						.filter(|&i| i < points.len())
						.ok_or_else(|| invalid("USD faceVertexIndex out of bounds"))?;
					let v2 = usize::try_from(face_indices[start + k + 1])
						.ok()
						.filter(|&i| i < points.len())
						.ok_or_else(|| invalid("USD faceVertexIndex out of bounds"))?;
					if left_handed {
						indices.extend_from_slice(&[v0 as u32, v2 as u32, v1 as u32]);
					} else {
						indices.extend_from_slice(&[v0 as u32, v1 as u32, v2 as u32]);
					}
				}
			}
		} else {
			// Expand per-corner vertices for faceVarying / uniform / indexed primvars or subsets.
			for &face_idx in &faces {
				let c = face_counts[face_idx] as usize;
				if c < 3 {
					continue;
				}
				let start = face_starts[face_idx];
				let base = vertices.len() as u32;
				for local in 0..c {
					let corner = start + local;
					let vi = usize::try_from(face_indices[corner])
						.ok()
						.filter(|&i| i < points.len())
						.ok_or_else(|| invalid("USD faceVertexIndex out of bounds"))?;
					let [x, y, z] = points[vi];
					if !x.is_finite() || !y.is_finite() || !z.is_finite() {
						return Err(invalid("USD mesh vertex position is nonfinite"));
					}
					let normal = normals.as_ref().map_or(
						Vec3 {
							x: 0.0,
							y: 0.0,
							z: 1.0,
						},
						|n| n.sample(vi, corner, face_idx),
					);
					let [u, v] = uv0
						.as_ref()
						.map_or([0.0, 0.0], |pv| pv.sample(vi, corner, face_idx));
					if let (Some(pv), Some(out)) = (&uv1_pv, &mut uv1_out) {
						let [u1, v1] = pv.sample(vi, corner, face_idx);
						out.push(Vec2 { x: u1, y: v1 });
					}
					if let (Some(src), Some(dst)) = (&point_influences, &mut vert_influences) {
						dst.push(src[vi]);
					}
					vertices.push(MeshVertex {
						position: Vec3 { x, y, z },
						normal,
						uv: Vec2 { x: u, y: v },
						color: Vec4 {
							x: 1.0,
							y: 1.0,
							z: 1.0,
							w: 1.0,
						},
					});
				}
				for k in 1..c - 1 {
					let k = k as u32;
					if left_handed {
						indices.extend_from_slice(&[base, base + k + 1, base + k]);
					} else {
						indices.extend_from_slice(&[base, base + k, base + k + 1]);
					}
				}
			}
		}

		if indices.is_empty() {
			continue;
		}
		*total_verts = total_verts
			.checked_add(vertices.len())
			.filter(|&v| v <= OA_USD_MAX_VERTICES)
			.ok_or_else(|| exhausted("USD vertex count exceeds budget"))?;
		*total_indices = total_indices
			.checked_add(indices.len())
			.filter(|&v| v <= OA_USD_MAX_INDICES)
			.ok_or_else(|| exhausted("USD index count exceeds budget"))?;

		let mut mesh = MeshData {
			vertices,
			indices,
			..MeshData::default()
		};
		compute_bounds(&mut mesh);
		results.push((
			mesh,
			GlbMeshShading {
				has_normals: normals.is_some(),
				tangents: None,
				uv1: uv1_out,
			},
			mat_idx,
			vert_influences,
		));
	}
	Ok(results)
}

fn preview_uv<'a>(
	cage: Option<Primvar2<'a>>,
	preview: Option<&'a (Vec<[f32; 2]>, Interp)>,
) -> Option<Primvar2<'a>> {
	if let Some((values, interp)) = preview {
		Some(Primvar2 {
			values,
			interp: *interp,
			indices: None,
		})
	} else {
		cage
	}
}

// ── UsdGeom Points / BasisCurves triangle expansion ──────────────────────────
//
// The renderer is triangle-only: `Points` markers and `BasisCurves` ribbons
// are CPU-expanded into `MeshData` at evaluation time. Expansion preserves
// authored positions, widths, and (for curves) authored normals.

/// Octahedron marker for `Points` — six shared vertices, eight triangles,
/// smooth radial normals read as spheres in any lit mode.
const POINT_MARKER_DIRS: [[f32; 3]; 6] = [
	[1.0, 0.0, 0.0],
	[-1.0, 0.0, 0.0],
	[0.0, 1.0, 0.0],
	[0.0, -1.0, 0.0],
	[0.0, 0.0, 1.0],
	[0.0, 0.0, -1.0],
];
const POINT_MARKER_TRIS: [[u32; 3]; 8] = [
	[0, 2, 4],
	[4, 2, 1],
	[1, 2, 3],
	[3, 2, 0],
	[0, 4, 5],
	[5, 4, 1],
	[1, 5, 3],
	[3, 5, 0],
];
/// Uniform subdivision count per cubic span (and per curve in `constant`
/// width mode) — 8 keeps silhouette error small without exploding counts.
const CURVE_SUBDIV: usize = 8;

/// Expand a UsdGeom `Points` prim into a triangle mesh of octahedron
/// markers. `display_color` is the `primvars:displayColor` array (empty,
/// constant, or one entry per point). Returns `Ok(None)` when the prim
/// has no `points` array.
fn usd_points_to_mesh(
	layer: &UsdLayer,
	path: &str,
	display_color: &[[f32; 3]],
	total_verts: &mut usize,
	total_indices: &mut usize,
) -> Result<Option<MeshData>> {
	let Some(points) = layer
		.attr_value(path, "points")
		.and_then(UsdValue::as_vec3_array)
	else {
		return Ok(None);
	};
	if points.is_empty() {
		return Ok(None);
	}
	let widths = layer
		.attr_value(path, "widths")
		.and_then(UsdValue::as_f32_array)
		.unwrap_or(&[]);
	if !(widths.is_empty() || widths.len() == 1 || widths.len() == points.len()) {
		return Err(invalid("USD Points widths length does not match points"));
	}
	if !(display_color.is_empty() || display_color.len() == 1 || display_color.len() == points.len())
	{
		return Err(invalid(
			"USD Points displayColor length does not match points",
		));
	}
	*total_verts = total_verts
		.checked_add(points.len() * 6)
		.filter(|&v| v <= OA_USD_MAX_VERTICES)
		.ok_or_else(|| exhausted("USD vertex count exceeds budget"))?;
	*total_indices = total_indices
		.checked_add(points.len() * 24)
		.filter(|&v| v <= OA_USD_MAX_INDICES)
		.ok_or_else(|| exhausted("USD index count exceeds budget"))?;

	let mut mesh = MeshData::default();
	for (i, point) in points.iter().enumerate() {
		let radius = (widths
			.get(i)
			.or_else(|| widths.first())
			.copied()
			.unwrap_or(1.0)
			* 0.5)
			.max(1.0e-4);
		let base = mesh.vertices.len() as u32;
		let color = display_color
			.get(i)
			.or_else(|| display_color.first())
			.copied()
			.unwrap_or([1.0; 3]);
		for dir in POINT_MARKER_DIRS {
			let offset = Vec3 {
				x: dir[0] * radius,
				y: dir[1] * radius,
				z: dir[2] * radius,
			};
			mesh.vertices.push(MeshVertex {
				position: Vec3 {
					x: point[0] + offset.x,
					y: point[1] + offset.y,
					z: point[2] + offset.z,
				},
				normal: Vec3 {
					x: dir[0],
					y: dir[1],
					z: dir[2],
				},
				uv: Vec2::default(),
				color: Vec4 {
					x: color[0],
					y: color[1],
					z: color[2],
					w: 1.0,
				},
			});
		}
		for tri in POINT_MARKER_TRIS {
			mesh.indices.extend(tri.iter().map(|i| base + i));
		}
	}
	compute_bounds(&mut mesh);
	Ok(Some(mesh))
}

/// Per-station record for one tessellated curve.
#[derive(Clone)]
struct CurveStation {
	position: [f32; 3],
	half_width: f32,
	normal: Option<[f32; 3]>,
	color: [f32; 3],
}

/// Uniform cubic basis weights for one span (control points `P0..P3`).
fn usd_cubic_weights(basis: &str, t: f32) -> Option<[f32; 4]> {
	let t2 = t * t;
	let t3 = t2 * t;
	Some(match basis {
		"bezier" => {
			let u = 1.0 - t;
			[u * u * u, 3.0 * u * u * t, 3.0 * u * t2, t3]
		}
		"bspline" => [
			(1.0 - t) * (1.0 - t) * (1.0 - t) / 6.0,
			(3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
			(-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
			t3 / 6.0,
		],
		"catmullRom" => [
			(-t3 + 2.0 * t2 - t) * 0.5,
			(3.0 * t3 - 5.0 * t2 + 2.0) * 0.5,
			(-3.0 * t3 + 4.0 * t2 + t) * 0.5,
			(t3 - t2) * 0.5,
		],
		// `hermite`/`power` bases have no shared weight table (parameterized
		// tangents / power form); unsupported bases error out earlier.
		_ => return None,
	})
}

/// Sample one curve's control points through its type/basis/wrap into
/// stations. `widths`/`normals`/`display_color` index the curve's
/// control-point range (each may be empty or hold a single constant entry).
fn usd_curve_stations(
	kind: &str,
	basis: &str,
	wrap: &str,
	points: &[[f32; 3]],
	widths: &[f32],
	normals: Option<&[[f32; 3]]>,
	display_color: &[[f32; 3]],
) -> Result<Vec<CurveStation>> {
	let vertex_width = |i: usize| {
		widths
			.get(i)
			.or_else(|| widths.first())
			.copied()
			.unwrap_or(1.0)
	};
	let vertex_color = |i: usize| {
		display_color
			.get(i)
			.or_else(|| display_color.first())
			.copied()
			.unwrap_or([1.0; 3])
	};
	let mut stations: Vec<CurveStation> = Vec::new();
	let mut push = |position: [f32; 3], i: usize, n: Option<[f32; 3]>| {
		stations.push(CurveStation {
			position,
			half_width: (vertex_width(i) * 0.5).max(1.0e-4),
			normal: n,
			color: vertex_color(i),
		});
	};
	match kind {
		"linear" => {
			for (i, p) in points.iter().enumerate() {
				push(*p, i, normals.map(|ns| ns[i]));
			}
			if wrap == "periodic" && stations.len() > 1 {
				let first = stations[0].clone();
				stations.push(first);
			}
		}
		"cubic" => {
			// pxr span rules: bezier consumes 4 points per span
			// ((n−1) % 3 == 0); bspline/catmullRom slide a 4-point
			// window (n ≥ 4). `periodic`/`pinned` wrap states degrade
			// to the nonperiodic span set.
			let span_count = match basis {
				"bezier" => {
					if points.len() < 4 || !(points.len() - 1).is_multiple_of(3) {
						return Err(invalid(
							"USD BasisCurves bezier vertex count must satisfy (n-1) % 3 == 0",
						));
					}
					(points.len() - 1) / 3
				}
				"bspline" | "catmullRom" => {
					if points.len() < 4 {
						return Err(invalid("USD BasisCurves cubic needs >= 4 points"));
					}
					points.len() - 3
				}
				_ => return Err(invalid("USD BasisCurves basis is unsupported")),
			};
			for span in 0..span_count {
				let ctrl = match basis {
					"bezier" => span * 3,
					_ => span,
				};
				for step in 0..=CURVE_SUBDIV {
					// Share the span-end station between adjacent spans.
					if span > 0 && step == 0 {
						continue;
					}
					let t = step as f32 / CURVE_SUBDIV as f32;
					let w = usd_cubic_weights(basis, t)
						.ok_or_else(|| invalid("USD BasisCurves basis is unsupported"))?;
					let mut pos = [0.0_f32; 3];
					let mut wid = 0.0_f32;
					let mut nrm = [0.0_f32; 3];
					let mut col = [0.0_f32; 3];
					for (k, &wk) in w.iter().enumerate() {
						let ci = (ctrl + k).min(points.len() - 1);
						for c in 0..3 {
							pos[c] += wk * points[ci][c];
						}
						wid += wk * vertex_width(ci);
						if let Some(ns) = normals {
							for c in 0..3 {
								nrm[c] += wk * ns[ci][c];
							}
						}
						if !display_color.is_empty() {
							let vc = vertex_color(ci);
							for c in 0..3 {
								col[c] += wk * vc[c];
							}
						} else {
							col = [1.0; 3];
						}
					}
					stations.push(CurveStation {
						position: pos,
						half_width: (wid * 0.5).max(1.0e-4),
						normal: normals.map(|_| nrm),
						color: col,
					});
				}
			}
		}
		_ => return Err(invalid("USD BasisCurves type is unsupported")),
	}
	Ok(stations)
}

/// A perpendicular to `t` chosen from the least-aligned axis.
fn perpendicular_of(t: Vec3) -> Vec3 {
	let axis = if t.x.abs() < 0.9 {
		Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0,
		}
	} else {
		Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		}
	};
	t.cross(axis).try_normalized().unwrap_or(Vec3 {
		x: 0.0,
		y: 1.0,
		z: 0.0,
	})
}

/// Expand a UsdGeom `BasisCurves` prim into ribbon-strip triangles: two
/// vertices per station (`p ± side·half_width`), one quad per segment.
/// Authored `normals` orient the ribbon; otherwise a parallel-transported
/// frame keeps the strip stable.
fn usd_basis_curves_to_mesh(
	layer: &UsdLayer,
	path: &str,
	display_color: &[[f32; 3]],
	total_verts: &mut usize,
	total_indices: &mut usize,
) -> Result<Option<MeshData>> {
	let Some(points) = layer
		.attr_value(path, "points")
		.and_then(UsdValue::as_vec3_array)
	else {
		return Ok(None);
	};
	let Some(counts) = layer
		.attr_value(path, "curveVertexCounts")
		.and_then(UsdValue::as_int_array)
	else {
		return Ok(None);
	};
	if points.is_empty() || counts.is_empty() {
		return Ok(None);
	}
	let kind = layer
		.attr_value(path, "type")
		.and_then(UsdValue::as_str)
		.unwrap_or("cubic");
	let basis = layer
		.attr_value(path, "basis")
		.and_then(UsdValue::as_str)
		.unwrap_or("bezier");
	let wrap = layer
		.attr_value(path, "wrap")
		.and_then(UsdValue::as_str)
		.unwrap_or("nonperiodic");
	let all_widths = layer
		.attr_value(path, "widths")
		.and_then(UsdValue::as_f32_array)
		.unwrap_or(&[]);
	let all_normals = layer
		.attr_value(path, "normals")
		.and_then(UsdValue::as_vec3_array);

	let mut curves = Vec::with_capacity(counts.len());
	let mut offset = 0usize;
	for &count in counts {
		let count = usize::try_from(count)
			.map_err(|_| invalid("USD BasisCurves curveVertexCounts out of range"))?;
		if offset + count > points.len() {
			return Err(invalid("USD BasisCurves curveVertexCounts exceed points"));
		}
		let cp = &points[offset..offset + count];
		if !(all_widths.is_empty() || all_widths.len() == 1 || all_widths.len() == points.len()) {
			return Err(invalid(
				"USD BasisCurves widths length does not match points",
			));
		}
		let widths = if all_widths.len() == points.len() {
			&all_widths[offset..offset + count]
		} else {
			all_widths
		};
		let normals = all_normals.map(|ns| {
			if ns.len() == points.len() {
				&ns[offset..offset + count]
			} else {
				ns
			}
		});
		if let Some(ns) = normals
			&& !(ns.is_empty() || ns.len() == count)
		{
			return Err(invalid(
				"USD BasisCurves normals length does not match points",
			));
		}
		let colors = if display_color.len() == points.len() {
			&display_color[offset..offset + count]
		} else if display_color.is_empty() || display_color.len() == 1 {
			display_color
		} else {
			return Err(invalid(
				"USD BasisCurves displayColor length does not match points",
			));
		};
		curves.push(usd_curve_stations(
			kind, basis, wrap, cp, widths, normals, colors,
		)?);
		offset += count;
	}
	if offset != points.len() {
		return Err(invalid(
			"USD BasisCurves curveVertexCounts do not cover points",
		));
	}

	let vert_total: usize = curves.iter().map(|c| c.len() * 2).sum();
	let index_total: usize = curves.iter().map(|c| c.len().saturating_sub(1) * 6).sum();
	*total_verts = total_verts
		.checked_add(vert_total)
		.filter(|&v| v <= OA_USD_MAX_VERTICES)
		.ok_or_else(|| exhausted("USD vertex count exceeds budget"))?;
	*total_indices = total_indices
		.checked_add(index_total)
		.filter(|&v| v <= OA_USD_MAX_INDICES)
		.ok_or_else(|| exhausted("USD index count exceeds budget"))?;

	let mut mesh = MeshData::default();
	for stations in &curves {
		if stations.len() < 2 {
			continue;
		}
		let n = stations.len();
		let mut carry: Option<Vec3> = None;
		let base = mesh.vertices.len() as u32;
		let mut arc = 0.0_f32;
		for i in 0..n {
			let p = Vec3 {
				x: stations[i].position[0],
				y: stations[i].position[1],
				z: stations[i].position[2],
			};
			let prev = Vec3 {
				x: stations[i.saturating_sub(1)].position[0],
				y: stations[i.saturating_sub(1)].position[1],
				z: stations[i.saturating_sub(1)].position[2],
			};
			let next_i = (i + 1).min(n - 1);
			let next = Vec3 {
				x: stations[next_i].position[0],
				y: stations[next_i].position[1],
				z: stations[next_i].position[2],
			};
			if i > 0 {
				arc += (p - prev).length();
			}
			let tangent = (next - prev).try_normalized().unwrap_or(Vec3 {
				x: 0.0,
				y: 0.0,
				z: 1.0,
			});
			// Authored normals orient the ribbon; otherwise parallel
			// transport the previous normal onto the new tangent plane.
			let normal = stations[i]
				.normal
				.map(|ns| Vec3 {
					x: ns[0],
					y: ns[1],
					z: ns[2],
				})
				.and_then(|v| v.try_normalized())
				.or(carry)
				.map(|n| {
					(n - tangent * n.dot(tangent))
						.try_normalized()
						.unwrap_or_else(|| perpendicular_of(tangent))
				})
				.unwrap_or_else(|| perpendicular_of(tangent));
			carry = Some(normal);
			let side = tangent.cross(normal).try_normalized().unwrap_or(normal);
			let hw = stations[i].half_width;
			let col = stations[i].color;
			for (sign, v) in [(1.0_f32, 1.0_f32), (-1.0_f32, 0.0_f32)] {
				mesh.vertices.push(MeshVertex {
					position: p + side * (sign * hw),
					normal,
					uv: Vec2 { x: arc, y: v },
					color: Vec4 {
						x: col[0],
						y: col[1],
						z: col[2],
						w: 1.0,
					},
				});
			}
		}
		for i in 0..n - 1 {
			let a = base + (i as u32) * 2;
			mesh
				.indices
				.extend_from_slice(&[a, a + 1, a + 2, a + 1, a + 3, a + 2]);
		}
	}
	compute_bounds(&mut mesh);
	Ok(Some(mesh))
}

// ── Texture channel synthesis helpers ────────────────────────────────────────

fn sample_offset(img: &DecodedImage, x: usize, y: usize, width: usize, height: usize) -> usize {
	if img.width as usize == width && img.height as usize == height {
		(y * width + x) * 4
	} else {
		let sx = (x * img.width as usize) / width;
		let sy = (y * img.height as usize) / height;
		(sy * img.width as usize + sx) * 4
	}
}

fn synth_base_color_opacity(
	diff: Option<&DecodedImage>,
	diffuse_factor: [f32; 3],
	opac: Option<(&DecodedImage, Channel)>,
	opacity_factor: f32,
) -> DecodedImage {
	const LUT: usize = 4096;
	let srgb_lut: [f32; 256] = std::array::from_fn(|i| srgb_u8_to_linear(i as u8));
	let lin_lut: Vec<u8> = (0..=LUT)
		.map(|i| linear_to_srgb_u8(i as f32 / LUT as f32))
		.collect();
	let (w0, h0) = diff.map_or((1, 1), |i| (i.width, i.height));
	let (w1, h1) = opac.map_or((1, 1), |(i, _)| (i.width, i.height));
	let width = w0.max(w1);
	let height = h0.max(h1);
	let (wu, hu) = (width as usize, height as usize);
	let mut rgba = vec![0_u8; wu * hu * 4];
	for y in 0..hu {
		for x in 0..wu {
			let dst = (y * wu + x) * 4;
			let rgb = if let Some(img) = diff {
				let off = sample_offset(img, x, y, wu, hu);
				[
					srgb_lut[img.rgba[off] as usize] * diffuse_factor[0],
					srgb_lut[img.rgba[off + 1] as usize] * diffuse_factor[1],
					srgb_lut[img.rgba[off + 2] as usize] * diffuse_factor[2],
				]
			} else {
				diffuse_factor
			};
			let a = if let Some((img, ch)) = opac {
				let off = sample_offset(img, x, y, wu, hu);
				ch.sample_linear_u8(&img.rgba, off) * opacity_factor
			} else {
				opacity_factor
			};
			for c in 0..3 {
				let idx = ((rgb[c].clamp(0.0, 1.0) * LUT as f32 + 0.5) as usize).min(LUT);
				rgba[dst + c] = lin_lut[idx];
			}
			rgba[dst + 3] = (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
		}
	}
	DecodedImage {
		usage: ImageUsage {
			srgb: true,
			srgb_mips: true,
			..ImageUsage::default()
		},
		rgba,
		width,
		height,
	}
}

fn synth_orm(
	rough: Option<(&DecodedImage, ScalarSample)>,
	rough_factor: f32,
	metal: Option<(&DecodedImage, ScalarSample)>,
	metal_factor: f32,
) -> DecodedImage {
	let (w0, h0) = rough.map_or((1, 1), |(i, _)| (i.width, i.height));
	let (w1, h1) = metal.map_or((1, 1), |(i, _)| (i.width, i.height));
	let width = w0.max(w1);
	let height = h0.max(h1);
	let (wu, hu) = (width as usize, height as usize);
	let mut rgba = vec![255_u8; wu * hu * 4];
	for y in 0..hu {
		for x in 0..wu {
			let dst = (y * wu + x) * 4;
			let value = |source: Option<(&DecodedImage, ScalarSample)>, fallback| {
				source.map_or(fallback, |(img, sample)| {
					sample.sample(&img.rgba, sample_offset(img, x, y, wu, hu))
				})
			};
			rgba[dst + 1] = unorm8(value(rough, rough_factor));
			rgba[dst + 2] = unorm8(value(metal, metal_factor));
		}
	}
	DecodedImage {
		usage: ImageUsage {
			linear: true,
			linear_mips: true,
			..ImageUsage::default()
		},
		rgba,
		width,
		height,
	}
}

fn unorm8(value: f32) -> u8 {
	(value.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn synth_occlusion(src: &DecodedImage, sample: ScalarSample) -> DecodedImage {
	let mut rgba = src.rgba.clone();
	for px in rgba.as_chunks_mut::<4>().0 {
		let value = unorm8(sample.sample(px, 0));
		*px = [value, value, value, 255];
	}
	DecodedImage {
		usage: ImageUsage {
			linear: true,
			linear_mips: true,
			..ImageUsage::default()
		},
		rgba,
		width: src.width,
		height: src.height,
	}
}

#[allow(clippy::too_many_arguments)]
fn synth_spec_gloss(
	diff: Option<&DecodedImage>,
	diffuse_factor: [f32; 3],
	opac: Option<(&DecodedImage, Channel)>,
	opacity_factor: f32,
	spec: Option<&DecodedImage>,
	spec_factor: [f32; 3],
	gloss: Option<(&DecodedImage, Channel)>,
	gloss_factor: f32,
) -> (DecodedImage, DecodedImage) {
	const LUT: usize = 4096;
	let srgb_lut: [f32; 256] = std::array::from_fn(|i| srgb_u8_to_linear(i as u8));
	let lin_lut: Vec<u8> = (0..=LUT)
		.map(|i| linear_to_srgb_u8(i as f32 / LUT as f32))
		.collect();
	let mut width = 1_u32;
	let mut height = 1_u32;
	for img in [diff, opac.map(|(i, _)| i), spec, gloss.map(|(i, _)| i)]
		.into_iter()
		.flatten()
	{
		width = width.max(img.width);
		height = height.max(img.height);
	}
	let (wu, hu) = (width as usize, height as usize);
	let mut bc_rgba = vec![0_u8; wu * hu * 4];
	let mut orm_rgba = vec![255_u8; wu * hu * 4];
	for y in 0..hu {
		for x in 0..wu {
			let dst = (y * wu + x) * 4;
			let diffuse = if let Some(img) = diff {
				let off = sample_offset(img, x, y, wu, hu);
				[
					srgb_lut[img.rgba[off] as usize] * diffuse_factor[0],
					srgb_lut[img.rgba[off + 1] as usize] * diffuse_factor[1],
					srgb_lut[img.rgba[off + 2] as usize] * diffuse_factor[2],
				]
			} else {
				diffuse_factor
			};
			let alpha = if let Some((img, ch)) = opac {
				let off = sample_offset(img, x, y, wu, hu);
				ch.sample_linear_u8(&img.rgba, off) * opacity_factor
			} else {
				opacity_factor
			};
			let specular = if let Some(img) = spec {
				let off = sample_offset(img, x, y, wu, hu);
				[
					srgb_lut[img.rgba[off] as usize] * spec_factor[0],
					srgb_lut[img.rgba[off + 1] as usize] * spec_factor[1],
					srgb_lut[img.rgba[off + 2] as usize] * spec_factor[2],
				]
			} else {
				spec_factor
			};
			let glossiness = if let Some((img, ch)) = gloss {
				let off = sample_offset(img, x, y, wu, hu);
				ch.sample_linear_u8(&img.rgba, off) * gloss_factor
			} else {
				gloss_factor
			};
			let (base_rgb, metallic, roughness) =
				spec_gloss_to_metal_rough(diffuse, specular, glossiness);
			for c in 0..3 {
				let idx = ((base_rgb[c].clamp(0.0, 1.0) * LUT as f32 + 0.5) as usize).min(LUT);
				bc_rgba[dst + c] = lin_lut[idx];
			}
			bc_rgba[dst + 3] = (alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
			orm_rgba[dst + 1] = (roughness.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
			orm_rgba[dst + 2] = (metallic.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
		}
	}
	(
		DecodedImage {
			usage: ImageUsage {
				srgb: true,
				srgb_mips: true,
				..ImageUsage::default()
			},
			rgba: bc_rgba,
			width,
			height,
		},
		DecodedImage {
			usage: ImageUsage {
				linear: true,
				linear_mips: true,
				..ImageUsage::default()
			},
			rgba: orm_rgba,
			width,
			height,
		},
	)
}

// ── File & path helpers ──────────────────────────────────────────────────────

fn read_bounded(path: &Path) -> Result<Vec<u8>> {
	let mut bytes = Vec::new();
	let file = File::open(path).map_err(|error| Error::io("USD file open", error))?;
	file
		.take((OA_USD_MAX_FILE_BYTES + 1) as u64)
		.read_to_end(&mut bytes)
		.map_err(|error| Error::io("USD file read", error))?;
	if bytes.len() > OA_USD_MAX_FILE_BYTES {
		return Err(exhausted("USD file exceeds size budget"));
	}
	Ok(bytes)
}

fn resolve_disk_asset(root: &Path, asset_path: &str) -> Result<Option<Vec<u8>>> {
	resolve_disk_asset_path(root, asset_path)?
		.map(|path| read_bounded(&path))
		.transpose()
}

fn resolve_disk_asset_path(root: &Path, asset_path: &str) -> Result<Option<PathBuf>> {
	let rel = PathBuf::from(normalize_entry_path(asset_path));
	if rel.as_os_str().is_empty() || rel.components().any(|c| !matches!(c, Component::Normal(_))) {
		return Err(invalid("USD asset path must be a plain relative path"));
	}
	let resolved = root.join(rel);
	let Ok(canonical) = resolved.canonicalize() else {
		return Ok(None);
	};
	if !canonical.starts_with(root) {
		return Err(invalid("USD asset path escapes the layer directory"));
	}
	Ok(Some(canonical))
}

/// Rewrite `SceneLight::Dome` texture paths through `resolve` so importers
/// can hand the viewer a filesystem path (dome decode goes through
/// `oiiotool` on a real file).
fn resolve_dome_textures(scene: &mut Scene, mut resolve: impl FnMut(&str) -> Option<String>) {
	for light in &mut scene.lights {
		if let SceneLight::Dome {
			texture: Some(texture),
			..
		} = light
			&& let Some(resolved) = resolve(texture)
		{
			*texture = resolved;
		}
	}
}

/// Extract a package-embedded dome texture to a content-keyed cache file and
/// return its path. Re-extraction is skipped while the cached copy exists.
fn extract_dome_texture(asset_path: &str, bytes: &[u8]) -> Option<String> {
	let cache_base = std::env::var_os("XDG_CACHE_HOME")
		.filter(|val| !val.is_empty())
		.map(PathBuf::from)
		.or_else(|| {
			std::env::var_os("HOME")
				.filter(|val| !val.is_empty())
				.map(|home| PathBuf::from(home).join(".cache"))
		})?;
	let dir = cache_base.join("oa").join("usdz-dome");
	use std::hash::{Hash, Hasher};
	let mut hasher = std::collections::hash_map::DefaultHasher::new();
	bytes.hash(&mut hasher);
	asset_path.hash(&mut hasher);
	let extension = Path::new(asset_path)
		.extension()
		.and_then(|ext| ext.to_str())
		.unwrap_or("exr");
	let file = dir.join(format!("{:016x}.{extension}", hasher.finish()));
	if !file.is_file() {
		std::fs::create_dir_all(&dir).ok()?;
		std::fs::write(&file, bytes).ok()?;
	}
	file.to_str().map(str::to_owned)
}

/// USD `DistantLight` intensity is a unitless multiplier — map `1.0` to a
/// studio-key-order illuminance so authored lights land in the directional
/// slots in the same lux unit as the Physical sun and the studio rig.
/// `usd_export` divides by the same factor on emit.
pub(crate) const USD_DIR_LUX_SCALE: f32 = 1000.0;

fn invalid(msg: &str) -> Error {
	Error::invalid_argument(format!("USD: {msg}"))
}

fn exhausted(msg: &str) -> Error {
	Error::resource_exhausted(format!("USD: {msg}"))
}
