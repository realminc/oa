//! Bounded static glTF 2.0 binary asset adapter.
//!
//! The C++ render-asset roadmap defines this slice, but has no GLB importer
//! to port. Wire semantics come from the Khronos glTF 2.0 specification.
//! Geometry, transforms, materials and image upload reuse OA implementations.

mod wire;

use std::{
	cell::{OnceCell, RefCell},
	collections::{HashMap, HashSet},
	fs::File,
	hash::{DefaultHasher, Hasher},
	io::Read,
	path::{Component, Path, PathBuf},
	rc::Rc,
	sync::Arc,
};

use crate::{
	Error, Joint, Result, Runtime, Transform,
	core::{
		AnimInterpolation, AnimWrapMode, AnimationClip, AnimationClipData, Skeleton, SkeletonJoint,
		SkinBinding, SkinInfluence, TrackSamples, TransformTrack,
	},
	runtime::{MaterialMipFilter, NativeRgbaImage, RuntimeHandle},
	vlm::{INVERSE_TOLERANCE, Mat4, Quat, Vec2, Vec3, Vec4},
};

use super::super::{
	Material, MaterialId, MeshData, MeshVertex, NamespaceDeleteMode, Scene, SceneAnimation,
	SceneCamera, SceneLight, SceneMaterial, SceneMesh, SceneMeshId, SceneNamespaces, SceneNode,
	SceneNodeId, SceneProjection, SceneSkeleton, SkinnedMeshBind, SurfaceMaterial, TextureHandle,
	compute_bounds, join_namespace, move_scene_node,
	namespace::{rewrite_dag_name_namespace, unique_local_name},
	namespace_is_same_or_descendant, normalize_namespace, parent_namespace, rewrite_namespace_prefix,
	split_namespace, validate_namespace_segment, validate_scene,
};

use super::super::renderer::{PackedSceneGeometry, PreparedSceneGeometry};

use wire::{Document, ResolvedResources, read_glb_document, read_gltf_document};

const OA_MAX_FILE_BYTES: usize = 4 * 1024 * 1024 * 1024;
const OA_MAX_NODES: usize = 65_536;
const OA_MAX_DEPTH: usize = 32;
const OA_MAX_PRIMITIVES: usize = 65_536;
const OA_MAX_NAME_BYTES: usize = 256;
const OA_MAX_MATERIALS: usize = 4096;
const OA_MAX_IMAGES: usize = 4096;
pub(in crate::render) const OA_MAX_IMAGE_EDGE: u32 = 4096;
pub(in crate::render) const OA_MAX_SOURCE_IMAGE_EDGE: u32 = 8192;
pub(in crate::render) const OA_MAX_IMAGE_BYTES: usize = 256 * 1024 * 1024;
pub(in crate::render) const OA_MAX_MATERIAL_IMAGE_BYTES: usize = 256 * 1024 * 1024;
const OA_MAX_VERTICES: usize = 16_000_000;
const OA_MAX_INDICES: usize = 64_000_000;

/// Display shading for an admitted static GLB scene.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SceneDisplayMode {
	/// The base-color factor and texture, with display transfer.
	#[default]
	BaseColor = 1,
	/// One hardware-rasterized line per triangle edge.
	Wireframe = 2,
	/// Neutral surfaces lit by a camera-relative point light.
	Shaded = 3,
	/// PBR materials under a camera light, with optional scene lighting.
	Textured = 4,
	/// Studio-lit PBR preview with optional post effects.
	Rendered = 5,
}

impl SceneDisplayMode {
	#[doc(hidden)]
	pub fn is_lit(self) -> bool {
		matches!(self, Self::Shaded | Self::Textured | Self::Rendered)
	}

	pub(in crate::render) fn is_pbr(self) -> bool {
		matches!(self, Self::Textured | Self::Rendered)
	}

	pub(in crate::render) fn uses_camera_light(self) -> bool {
		matches!(self, Self::Shaded | Self::Textured)
	}
}

/// One validated GLB/glTF/USD scene with decoded material images and optional
/// skeletal/animation data.
pub struct SceneAsset {
	scene: Scene,
	images: Vec<Option<DecodedImage>>,
	materials: Vec<GlbMaterial>,
	mesh_shading: Vec<GlbMeshShading>,
	inspection: GlbInspection,
	animation: SceneAnimation,
	namespaces: SceneNamespaces,
}

#[derive(Default)]
pub(crate) struct GlbInspection {
	pub lighting_maps: bool,
	pub linear_minification: bool,
	pub reduced_images: usize,
	pub omitted_lines: usize,
}

#[derive(Clone, Copy, Default)]
pub(in crate::render) struct ImageUsage {
	pub srgb: bool,
	pub linear: bool,
	pub srgb_mips: bool,
	pub linear_mips: bool,
	/// Decoded on host for material conversion without direct GPU upload.
	pub host_decode: bool,
}

impl ImageUsage {
	pub(in crate::render) fn resident_bytes(self, mut width: u32, mut height: u32) -> usize {
		let gpu_variants = usize::from(self.srgb) + usize::from(self.linear);
		let base_variants = if gpu_variants == 0 && self.host_decode {
			1
		} else {
			gpu_variants
		};
		let mut bytes = width as usize * height as usize * 4 * base_variants;
		let mip_variants = usize::from(self.srgb_mips) + usize::from(self.linear_mips);
		if mip_variants != 0 {
			while width > 1 || height > 1 {
				width = (width / 2).max(1);
				height = (height / 2).max(1);
				bytes += width as usize * height as usize * 4 * mip_variants;
			}
		}
		bytes
	}
}

pub(in crate::render) struct DecodedImage {
	pub usage: ImageUsage,
	pub rgba: Vec<u8>,
	pub width: u32,
	pub height: u32,
}

#[derive(Clone, Copy)]
pub(in crate::render) struct GlbMaterial {
	/// USD tangent-space Y is reversed when its UVs are converted to V-down.
	pub flip_normal_y: bool,
	pub double_sided: bool,
	/// Lighting texture indices in material sampler order after base color.
	pub maps: [Option<usize>; 9],
	pub mip_filters: [MaterialMipFilter; 10],
	pub occlusion_strength: f32,
	/// The imported volume uses the authored base-color transmission tint.
	pub authored_volume: bool,
	pub coat_normal_scale: f32,
	/// Bitmask (`1 << (16 + slot)`) selecting the secondary UV stream (`uv1`)
	/// for each of the 10 texture slots (`0 = base_color`, `1..=9 = maps`).
	pub uv1_mask: u32,
}

#[derive(Clone)]
pub(in crate::render) struct GlbMeshShading {
	pub has_normals: bool,
	pub tangents: Option<Vec<Vec4>>,
	/// Optional secondary UV stream (`TEXCOORD_1` or second distinct material UV set).
	pub uv1: Option<Vec<Vec2>>,
}

#[derive(Default)]
struct GlbImage {
	srgb: Option<Rc<NativeRgbaImage>>,
	linear: Option<Rc<NativeRgbaImage>>,
	mean_linear: [f32; 3],
	mean_unorm: [f32; 3],
	/// CPU-side pixels kept after upload so USD save/export can repack them.
	decoded: Option<DecodedImage>,
}

pub(in crate::render) fn srgb_u8_to_linear(v: u8) -> f32 {
	let s = f32::from(v) / 255.0;
	if s <= 0.04045 {
		s / 12.92
	} else {
		((s + 0.055) / 1.055).powf(2.4)
	}
}

pub(in crate::render) fn linear_to_srgb_u8(v: f32) -> u8 {
	let c = v.clamp(0.0, 1.0);
	let s = if c <= 0.003_130_8 {
		c * 12.92
	} else {
		1.055 * c.powf(1.0 / 2.4) - 0.055
	};
	(s * 255.0 + 0.5) as u8
}

const DIELECTRIC_SPECULAR: f32 = 0.04;

fn perceived_brightness(c: [f32; 3]) -> f32 {
	(0.299 * c[0] * c[0] + 0.587 * c[1] * c[1] + 0.114 * c[2] * c[2]).sqrt()
}

/// Khronos `KHR_materials_pbrSpecularGlossiness` to metallic-roughness metallic solver.
fn solve_metallic(diffuse_b: f32, specular_b: f32, one_minus_specular_strength: f32) -> f32 {
	if specular_b < DIELECTRIC_SPECULAR {
		return 0.0;
	}
	let a = DIELECTRIC_SPECULAR;
	let b = diffuse_b * one_minus_specular_strength / (1.0 - DIELECTRIC_SPECULAR) + specular_b
		- 2.0 * DIELECTRIC_SPECULAR;
	let c = DIELECTRIC_SPECULAR - specular_b;
	let d = (b * b - 4.0 * a * c).max(0.0);
	((-b + d.sqrt()) / (2.0 * a)).clamp(0.0, 1.0)
}

/// Convert linear `KHR_materials_pbrSpecularGlossiness` parameters to
/// linear metallic-roughness `(base_color, metalness, roughness)`.
pub(in crate::render) fn spec_gloss_to_metal_rough(
	diffuse: [f32; 3],
	specular: [f32; 3],
	glossiness: f32,
) -> ([f32; 3], f32, f32) {
	const EPSILON: f32 = 1.0e-6;
	let one_minus_specular_strength = 1.0 - specular[0].max(specular[1]).max(specular[2]);
	let metallic = solve_metallic(
		perceived_brightness(diffuse),
		perceived_brightness(specular),
		one_minus_specular_strength,
	);
	let base_color = if metallic <= EPSILON {
		let scale = one_minus_specular_strength / (1.0 - DIELECTRIC_SPECULAR);
		[
			(diffuse[0] * scale).clamp(0.0, 1.0),
			(diffuse[1] * scale).clamp(0.0, 1.0),
			(diffuse[2] * scale).clamp(0.0, 1.0),
		]
	} else {
		let denom = (1.0 - DIELECTRIC_SPECULAR) * (1.0 - metallic).max(EPSILON);
		let diff_scale = one_minus_specular_strength / denom;
		let m2 = metallic * metallic;
		std::array::from_fn(|ch| {
			let from_diffuse = diffuse[ch] * diff_scale;
			let from_specular = (specular[ch] - DIELECTRIC_SPECULAR * (1.0 - metallic)) / metallic;
			(from_diffuse * (1.0 - m2) + from_specular * m2).clamp(0.0, 1.0)
		})
	};
	let roughness = (1.0 - glossiness).clamp(0.0, 1.0);
	(base_color, metallic, roughness)
}

struct PendingSpecGlossBake {
	base_color_index: usize,
	orm_index: usize,
	base_color_mips: bool,
	orm_mips: bool,
	diffuse_image: Option<usize>,
	sg_image: Option<usize>,
	diffuse_factor: [f32; 4],
	specular_factor: [f32; 3],
	glossiness_factor: f32,
}

fn bake_specular_glossiness(
	bake: &PendingSpecGlossBake,
	diffuse_img: Option<&DecodedImage>,
	sg_img: Option<&DecodedImage>,
) -> (DecodedImage, DecodedImage) {
	const SRGB_LUT_STEPS: usize = 4096;
	let srgb_lut: [f32; 256] = std::array::from_fn(|i| srgb_u8_to_linear(i as u8));
	let lin_to_srgb_lut: Vec<u8> = (0..=SRGB_LUT_STEPS)
		.map(|i| linear_to_srgb_u8(i as f32 / SRGB_LUT_STEPS as f32))
		.collect();
	let encode_srgb = |v: f32| -> u8 {
		let idx = (v.clamp(0.0, 1.0) * SRGB_LUT_STEPS as f32 + 0.5) as usize;
		lin_to_srgb_lut[idx.min(SRGB_LUT_STEPS)]
	};
	let (w_d, h_d) = diffuse_img.map_or((1, 1), |img| (img.width, img.height));
	let (w_s, h_s) = sg_img.map_or((1, 1), |img| (img.width, img.height));
	let width = w_d.max(w_s);
	let height = h_d.max(h_s);
	let pixel_count = width as usize * height as usize;
	let mut bc_rgba = vec![0_u8; pixel_count * 4];
	let mut orm_rgba = vec![0_u8; pixel_count * 4];
	let same_diff = diffuse_img.is_some_and(|img| img.width == width && img.height == height);
	let same_sg = sg_img.is_some_and(|img| img.width == width && img.height == height);
	for y in 0..height as usize {
		for x in 0..width as usize {
			let dst = (y * width as usize + x) * 4;
			let (diffuse, alpha) = if let Some(img) = diffuse_img {
				let off = if same_diff {
					dst
				} else {
					let sx = (x * img.width as usize) / width as usize;
					let sy = (y * img.height as usize) / height as usize;
					(sy * img.width as usize + sx) * 4
				};
				(
					[
						srgb_lut[img.rgba[off] as usize] * bake.diffuse_factor[0],
						srgb_lut[img.rgba[off + 1] as usize] * bake.diffuse_factor[1],
						srgb_lut[img.rgba[off + 2] as usize] * bake.diffuse_factor[2],
					],
					(f32::from(img.rgba[off + 3]) / 255.0) * bake.diffuse_factor[3],
				)
			} else {
				(
					[
						bake.diffuse_factor[0],
						bake.diffuse_factor[1],
						bake.diffuse_factor[2],
					],
					bake.diffuse_factor[3],
				)
			};
			let (specular, glossiness) = if let Some(img) = sg_img {
				let off = if same_sg {
					dst
				} else {
					let sx = (x * img.width as usize) / width as usize;
					let sy = (y * img.height as usize) / height as usize;
					(sy * img.width as usize + sx) * 4
				};
				(
					[
						srgb_lut[img.rgba[off] as usize] * bake.specular_factor[0],
						srgb_lut[img.rgba[off + 1] as usize] * bake.specular_factor[1],
						srgb_lut[img.rgba[off + 2] as usize] * bake.specular_factor[2],
					],
					(f32::from(img.rgba[off + 3]) / 255.0) * bake.glossiness_factor,
				)
			} else {
				(bake.specular_factor, bake.glossiness_factor)
			};
			let (base_rgb, metallic, roughness) =
				spec_gloss_to_metal_rough(diffuse, specular, glossiness);
			bc_rgba[dst] = encode_srgb(base_rgb[0]);
			bc_rgba[dst + 1] = encode_srgb(base_rgb[1]);
			bc_rgba[dst + 2] = encode_srgb(base_rgb[2]);
			bc_rgba[dst + 3] = (alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
			orm_rgba[dst] = 255;
			orm_rgba[dst + 1] = (roughness.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
			orm_rgba[dst + 2] = (metallic.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
			orm_rgba[dst + 3] = 255;
		}
	}
	(
		DecodedImage {
			usage: ImageUsage {
				srgb: true,
				srgb_mips: bake.base_color_mips,
				..ImageUsage::default()
			},
			rgba: bc_rgba,
			width,
			height,
		},
		DecodedImage {
			usage: ImageUsage {
				linear: true,
				linear_mips: bake.orm_mips,
				..ImageUsage::default()
			},
			rgba: orm_rgba,
			width,
			height,
		},
	)
}

fn compute_mean_unorm(rgba: &[u8], width: u32, height: u32) -> [f32; 3] {
	let w = width as usize;
	let h = height as usize;
	if w == 0 || h == 0 || rgba.len() < w * h * 4 {
		return [1.0; 3];
	}
	let step_x = (w / 64).max(1);
	let step_y = (h / 64).max(1);
	let mut sum = [0.0_f64; 3];
	let mut count = 0_u64;
	let mut y = 0;
	while y < h {
		let mut x = 0;
		while x < w {
			let off = (y * w + x) * 4;
			sum[0] += f64::from(rgba[off]) / 255.0;
			sum[1] += f64::from(rgba[off + 1]) / 255.0;
			sum[2] += f64::from(rgba[off + 2]) / 255.0;
			count += 1;
			x += step_x;
		}
		y += step_y;
	}
	if count == 0 {
		return [1.0; 3];
	}
	let inv = (count as f64).recip();
	[
		(sum[0] * inv) as f32,
		(sum[1] * inv) as f32,
		(sum[2] * inv) as f32,
	]
}

fn compute_mean_linear_srgb(rgba: &[u8], width: u32, height: u32) -> [f32; 3] {
	static SRGB_LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
	let lut = SRGB_LUT.get_or_init(|| std::array::from_fn(|i| srgb_u8_to_linear(i as u8)));
	let w = width as usize;
	let h = height as usize;
	if w == 0 || h == 0 || rgba.len() < w * h * 4 {
		return [1.0; 3];
	}
	let step_x = (w / 64).max(1);
	let step_y = (h / 64).max(1);
	let mut sum = [0.0_f64; 3];
	let mut count = 0_u64;
	let mut y = 0;
	while y < h {
		let mut x = 0;
		while x < w {
			let off = (y * w + x) * 4;
			sum[0] += f64::from(lut[rgba[off] as usize]);
			sum[1] += f64::from(lut[rgba[off + 1] as usize]);
			sum[2] += f64::from(lut[rgba[off + 2] as usize]);
			count += 1;
			x += step_x;
		}
		y += step_y;
	}
	if count == 0 {
		return [1.0; 3];
	}
	let inv = 1.0 / count as f64;
	[
		(sum[0] * inv) as f32,
		(sum[1] * inv) as f32,
		(sum[2] * inv) as f32,
	]
}

#[cfg(feature = "viewer")]
type MeshSnapshotEntry = (Arc<SceneMesh>, Arc<GlbMeshShading>);

/// An uploaded GLB/glTF/USD scene with sampled images and optional live skeletal
/// animation state on one Runtime.
pub struct SceneModel {
	pub(in crate::render) scene: Scene,
	pub(in crate::render) runtime: RuntimeHandle,
	images: Vec<GlbImage>,
	pub(in crate::render) materials: Vec<GlbMaterial>,
	pub(in crate::render) mesh_shading: Vec<GlbMeshShading>,
	inspection: GlbInspection,
	animation: SceneAnimation,
	namespaces: SceneNamespaces,
	mesh_geometry: OnceCell<PackedSceneGeometry>,
	geometry: OnceCell<PreparedSceneGeometry>,
	/// Copy-on-write cache of immutable `SceneMesh` blobs shared across Editor
	/// undo/redo snapshots so structural edits do not deep-clone vertex/index buffers.
	#[cfg(feature = "viewer")]
	mesh_snapshot_cache: RefCell<HashMap<u64, MeshSnapshotEntry>>,
}

/// Lightweight copy-on-write undo/redo snapshot for [`SceneModel`]: immutable
/// mesh geometry is shared via `Arc<SceneMesh>` across snapshots instead of
/// deep-cloning vertex and index arrays on every journaled edit.
#[cfg(feature = "viewer")]
#[doc(hidden)]
#[derive(Clone)]
pub struct SceneUndoSnapshot {
	meshes: Vec<Arc<SceneMesh>>,
	mesh_shading: Vec<Arc<GlbMeshShading>>,
	materials: Vec<SceneMaterial>,
	glb_materials: Vec<GlbMaterial>,
	nodes: Vec<SceneNode>,
	cameras: Vec<SceneCamera>,
	default_camera: Option<usize>,
	lights: Vec<SceneLight>,
	stage_root: Option<SceneNodeId>,
	texture_paths: Vec<String>,
	animation: SceneAnimation,
	namespaces: SceneNamespaces,
}

impl SceneAsset {
	/// Create a valid empty scene asset (zero meshes, zero skeletons) for
	/// launching the Editor or resetting via `File → New`.
	pub fn empty() -> Self {
		Self {
			scene: Scene::default(),
			images: Vec::new(),
			materials: Vec::new(),
			mesh_shading: Vec::new(),
			inspection: GlbInspection::default(),
			animation: SceneAnimation::default(),
			namespaces: SceneNamespaces::default(),
		}
	}

	pub(in crate::render) fn from_parts(
		scene: Scene,
		images: Vec<Option<DecodedImage>>,
		materials: Vec<GlbMaterial>,
		mesh_shading: Vec<GlbMeshShading>,
		inspection: GlbInspection,
		animation: SceneAnimation,
	) -> Self {
		let mut namespaces = SceneNamespaces::default();
		for node in &scene.nodes {
			let (ns, _) = split_namespace(&node.name);
			if !ns.is_empty() {
				namespaces.register(ns);
			}
		}
		Self {
			scene,
			images,
			materials,
			mesh_shading,
			inspection,
			animation,
			namespaces,
		}
	}

	/// The validated scene snapshot, including primitive instances and material IDs.
	pub const fn scene(&self) -> &Scene {
		&self.scene
	}

	/// Mutable scene access for importers resolving authored asset paths.
	pub(crate) const fn scene_mut(&mut self) -> &mut Scene {
		&mut self.scene
	}

	/// Imported skeletons, skinning bindings, and animation clips.
	pub const fn animation(&self) -> &SceneAnimation {
		&self.animation
	}

	/// True when the asset contains at least one imported skeleton.
	pub fn has_skeletons(&self) -> bool {
		!self.animation.skeletons.is_empty()
	}

	/// Evaluate clip `clip_index` at `time_seconds` on the host scene,
	/// updating node transforms, skeleton world matrices, and skinned meshes.
	pub fn evaluate_animation(
		&mut self,
		clip_index: usize,
		time_seconds: f32,
		wrap_mode: AnimWrapMode,
	) -> bool {
		self.animation.evaluate(
			&mut self.scene,
			&mut self.mesh_shading,
			clip_index,
			time_seconds,
			wrap_mode,
		)
	}

	/// Reset all nodes, skeletons, and skinned meshes to their imported rest pose.
	pub fn reset_to_rest_pose(&mut self) -> bool {
		self
			.animation
			.reset_to_rest_pose(&mut self.scene, &mut self.mesh_shading)
	}

	#[cfg(feature = "viewer")]
	pub(crate) const fn preview_adjustments(&self) -> (usize, usize) {
		(
			self.inspection.reduced_images,
			self.inspection.omitted_lines,
		)
	}

	/// Upload embedded color and data images on the selected Runtime.
	///
	/// # Errors
	///
	/// Returns a device capability, allocation or exact upload failure.
	/// Merge `other` into this asset (`File → Import`): nodes, meshes,
	/// materials, images, skeletons, skins, and clips are appended with fresh
	/// identities and `other`'s references remapped. Imported node names are
	/// prefixed with `ns_prefix` when non-empty, so the file appears as its
	/// own namespace in the outliner.
	///
	/// # Errors
	/// Returns an error when an index overflows or the merged scene fails
	/// validation.
	pub fn import(&mut self, mut other: SceneAsset, ns_prefix: &str) -> Result<()> {
		let image_offset = self.images.len();
		self.images.append(&mut other.images);
		merge_asset_into(
			&mut AssetCore {
				scene: &mut self.scene,
				materials: &mut self.materials,
				mesh_shading: &mut self.mesh_shading,
				inspection: &mut self.inspection,
				animation: &mut self.animation,
				namespaces: &mut self.namespaces,
			},
			image_offset,
			other,
			ns_prefix,
		)
	}

	pub fn upload(self, runtime: &Runtime) -> Result<SceneModel> {
		let mut inspection = self.inspection;
		let handle = runtime.handle();
		let images = upload_glb_images(&handle, self.images, &mut inspection)?;
		Ok(SceneModel {
			scene: self.scene,
			runtime: handle,
			images,
			materials: self.materials,
			mesh_shading: self.mesh_shading,
			inspection,
			animation: self.animation,
			namespaces: self.namespaces,
			mesh_geometry: OnceCell::new(),
			geometry: OnceCell::new(),
			#[cfg(feature = "viewer")]
			mesh_snapshot_cache: RefCell::new(HashMap::new()),
		})
	}
}

/// Upload a decoded-image list to GPU textures (sRGB/linear variants per
/// [`ImageUsage`]) in bounded staging batches so loading an asset submits a
/// handful of command buffers rather than stalling the GPU queue per texture.
fn upload_glb_images(
	handle: &RuntimeHandle,
	images: Vec<Option<DecodedImage>>,
	inspection: &mut GlbInspection,
) -> Result<Vec<GlbImage>> {
	// Cap peak staging buffer bytes per GPU batch (~64 MiB) so large 4K assets
	// batch smoothly without spiking host staging memory.
	const MAX_BATCH_BYTES: usize = 64 * 1024 * 1024;
	let mut uploaded_images: Vec<GlbImage> = (0..images.len()).map(|_| GlbImage::default()).collect();
	let mut storages: Vec<crate::runtime::Storage> = Vec::new();
	// `(image_slot, storage_index, width, height, needs_srgb, srgb_mips, needs_linear, linear_mips)`
	#[allow(clippy::type_complexity)]
	let mut pending: Vec<(usize, usize, u32, u32, bool, bool, bool, bool)> = Vec::new();
	let mut batch_bytes = 0usize;

	#[allow(clippy::type_complexity)]
	let flush_batch = |storages: &mut Vec<crate::runtime::Storage>,
	                  pending: &mut Vec<(usize, usize, u32, u32, bool, bool, bool, bool)>,
	                  uploaded_images: &mut [GlbImage],
	                  inspection: &mut GlbInspection|
	 -> Result<()> {
		if pending.is_empty() {
			storages.clear();
			return Ok(());
		}
		let specs: Vec<_> = pending
			.iter()
			.map(
				|&(_, s_idx, w, h, needs_srgb, srgb_mips, needs_linear, linear_mips)| {
					(
						&storages[s_idx],
						w,
						h,
						needs_srgb,
						srgb_mips,
						needs_linear,
						linear_mips,
					)
				},
			)
			.collect();
		let natives = handle.upload_native_rgba_batch(&specs)?;
		for (
			&(slot, _, w, h, _needs_srgb, srgb_mips, _needs_linear, linear_mips),
			(srgb_native, linear_native),
		) in pending.iter().zip(natives)
		{
			if let Some(native) = srgb_native {
				inspection.linear_minification |= srgb_mips && w.max(h) > 1 && native.mip_levels == 1;
				uploaded_images[slot].srgb = Some(native);
			}
			if let Some(native) = linear_native {
				inspection.linear_minification |= linear_mips && w.max(h) > 1 && native.mip_levels == 1;
				uploaded_images[slot].linear = Some(native);
			}
		}
		pending.clear();
		storages.clear();
		Ok(())
	};

	for (slot, image) in images.into_iter().enumerate() {
		let Some(image) = image else {
			continue;
		};
		let needs_srgb = image.usage.srgb;
		let needs_linear = image.usage.linear;
		if needs_srgb {
			uploaded_images[slot].mean_linear =
				compute_mean_linear_srgb(&image.rgba, image.width, image.height);
		}
		if needs_linear {
			uploaded_images[slot].mean_unorm = compute_mean_unorm(&image.rgba, image.width, image.height);
		}
		if needs_srgb || needs_linear {
			if batch_bytes > 0 && batch_bytes.saturating_add(image.rgba.len()) > MAX_BATCH_BYTES {
				flush_batch(
					&mut storages,
					&mut pending,
					&mut uploaded_images,
					inspection,
				)?;
				batch_bytes = 0;
			}
			let s_idx = storages.len();
			batch_bytes = batch_bytes.saturating_add(image.rgba.len());
			storages.push(handle.create_storage(&image.rgba)?);
			pending.push((
				slot,
				s_idx,
				image.width,
				image.height,
				needs_srgb,
				image.usage.srgb_mips,
				needs_linear,
				image.usage.linear_mips,
			));
		} else {
			// Retain host-only images (never uploaded to GPU); GPU-resident
			// textures are read back on demand only during USD export, avoiding
			// permanent duplicate CPU RGBA8 copies in RAM.
			uploaded_images[slot].decoded = Some(image);
		}
	}
	flush_batch(
		&mut storages,
		&mut pending,
		&mut uploaded_images,
		inspection,
	)?;
	Ok(uploaded_images)
}

/// Borrowed field set shared by [`SceneAsset`] and [`SceneModel`] — the merge
/// target for `import` once the caller has handled `other`'s images.
struct AssetCore<'a> {
	scene: &'a mut Scene,
	materials: &'a mut Vec<GlbMaterial>,
	mesh_shading: &'a mut Vec<GlbMeshShading>,
	inspection: &'a mut GlbInspection,
	animation: &'a mut SceneAnimation,
	namespaces: &'a mut SceneNamespaces,
}

/// Merge `other`'s non-image fields into `target` (`File → Import`).
/// `image_offset` is the caller's image-count before `other`'s images were
/// appended — every imported image reference shifts by it.
fn merge_asset_into(
	target: &mut AssetCore<'_>,
	image_offset: usize,
	mut other: SceneAsset,
	ns_prefix: &str,
) -> Result<()> {
	let mesh_off = target.scene.meshes.len();
	let node_off = target.scene.nodes.len();
	let skel_off = target.animation.skeletons.len();
	let clip_off = target.animation.clips.len();
	// Ids are not positional (draw/skeleton nodes share each space), so fresh
	// ids continue past the largest existing id rather than past the count.
	let mesh_id_off = target
		.scene
		.meshes
		.iter()
		.map(|m| m.id.0)
		.max()
		.unwrap_or(0);
	let mat_id_off = target
		.scene
		.materials
		.iter()
		.map(|m| m.id.0)
		.max()
		.unwrap_or(0);
	let node_id_off = target.scene.nodes.iter().map(|n| n.id.0).max().unwrap_or(0);
	let bump = |x: usize, off: usize| -> Result<usize> {
		x.checked_add(off)
			.ok_or_else(|| Error::out_of_range("render::SceneAsset import index overflow"))
	};
	let image_offset64 = u64::try_from(image_offset)
		.map_err(|_| Error::out_of_range("render::SceneAsset import id overflow"))?;
	let id64 = |off: u64, i: usize| -> Result<u64> {
		let i =
			u64::try_from(i).map_err(|_| Error::out_of_range("render::SceneAsset import id overflow"))?;
		off
			.checked_add(i + 1)
			.ok_or_else(|| Error::out_of_range("render::SceneAsset import id overflow"))
	};

	// Mesh and material identities continue past the largest existing id
	// (mesh_shading and the sampler table are indexed by `id.0 - 1`, so the
	// imported rows land at `mesh_id_off + i`); node ids follow the same rule.
	let mut mesh_ids = HashMap::new();
	for (i, mesh) in other.scene.meshes.iter_mut().enumerate() {
		let new_id = SceneMeshId(id64(mesh_id_off, i)?);
		mesh_ids.insert(mesh.id.0, new_id);
		mesh.id = new_id;
	}
	let mut mat_ids = HashMap::new();
	for (i, sm) in other.scene.materials.iter_mut().enumerate() {
		let new_id = MaterialId(id64(mat_id_off, i)?);
		mat_ids.insert(sm.id.0, new_id);
		sm.id = new_id;
		let shift = |h: &mut Option<TextureHandle>| -> Result<()> {
			if let Some(h) = h {
				h.0 = h.0.checked_add(image_offset64).ok_or_else(|| {
					Error::out_of_range("render::SceneAsset import texture handle overflow")
				})?;
			}
			Ok(())
		};
		match &mut sm.data {
			Material::Surface(m) => {
				shift(&mut m.base_color_texture)?;
				shift(&mut m.orm_texture)?;
				shift(&mut m.roughness_texture)?;
				shift(&mut m.metalness_texture)?;
				shift(&mut m.occlusion_texture)?;
				shift(&mut m.normal_texture)?;
				shift(&mut m.transmission_texture)?;
				shift(&mut m.thickness_texture)?;
				shift(&mut m.emission_texture)?;
				shift(&mut m.coat_weight_texture)?;
				shift(&mut m.coat_roughness_texture)?;
				shift(&mut m.coat_normal_texture)?;
				shift(&mut m.opacity_texture)?;
			}
			Material::Unlit(m) => shift(&mut m.base_color_texture)?,
			Material::FlatColor(_) => {}
		}
	}
	for gm in &mut other.materials {
		for index in gm.maps.iter_mut().flatten() {
			*index = bump(*index, image_offset)?;
		}
	}
	let mut node_ids = HashMap::new();
	for (i, node) in other.scene.nodes.iter_mut().enumerate() {
		let new_id = SceneNodeId(id64(node_id_off, i)?);
		node_ids.insert(node.id.0, new_id);
		node.id = new_id;
		if !ns_prefix.is_empty() {
			node.name = if node.name.is_empty() {
				ns_prefix.to_owned()
			} else {
				join_namespace(ns_prefix, &node.name)
			};
		}
	}
	// A stage container survives the merge as the host scene's stage root —
	// level-stage path resolution maps against it.
	if let Some(stage_root) = other.scene.stage_root {
		target.scene.stage_root = node_ids.get(&stage_root.0).copied();
	}
	for node in &mut other.scene.nodes {
		if node.parent.0 != 0 {
			node.parent = *node_ids.get(&node.parent.0).ok_or_else(|| {
				Error::invalid_argument("imported node parent id is not in the imported scene")
			})?;
		}
		if node.mesh.0 != 0 {
			node.mesh = *mesh_ids.get(&node.mesh.0).ok_or_else(|| {
				Error::invalid_argument("imported node mesh id is not in the imported scene")
			})?;
		}
		if let Some(id) = node.material {
			node.material = Some(*mat_ids.get(&id.0).ok_or_else(|| {
				Error::invalid_argument("imported node material id is not in the imported scene")
			})?);
		}
		let (ns, _) = split_namespace(&node.name);
		if !ns.is_empty() {
			target.namespaces.register(ns);
		}
	}
	for skel in &mut other.animation.skeletons {
		if let Some(root) = &mut skel.root_node {
			*root = bump(*root, node_off)?;
		}
		for j in skel.joint_nodes.iter_mut().flatten() {
			*j = bump(*j, node_off)?;
		}
		if let Some(clip) = &mut skel.active_clip {
			*clip = bump(*clip, clip_off)?;
		}
	}
	for skin in &mut other.animation.skins {
		skin.mesh_index = bump(skin.mesh_index, mesh_off)?;
		skin.node_index = bump(skin.node_index, node_off)?;
		skin.binding.skeleton_index = bump(skin.binding.skeleton_index, skel_off)?;
	}
	for clip in &mut other.animation.clips {
		match &mut clip.data {
			AnimationClipData::DenseSkeletal(dense) => {
				dense.skeleton_index = bump(dense.skeleton_index, skel_off)?;
			}
			AnimationClipData::NodeTracks(tracks) => {
				for track in tracks {
					track.target_index = bump(track.target_index, node_off)?;
				}
			}
		}
	}

	for camera in &mut other.scene.cameras {
		camera.node = *node_ids.get(&camera.node.0).ok_or_else(|| {
			Error::invalid_argument("imported camera node id is not in the imported scene")
		})?;
	}
	for light in &mut other.scene.lights {
		let id = light.node().0;
		*light.node_mut() = *node_ids.get(&id).ok_or_else(|| {
			Error::invalid_argument("imported light node id is not in the imported scene")
		})?;
	}

	let camera_base = target.scene.cameras.len();
	target.scene.meshes.append(&mut other.scene.meshes);
	target.scene.materials.append(&mut other.scene.materials);
	// Provenance labels follow the same handle index space: imported
	// handles were shifted by `image_offset`, so pad the target table to
	// that offset and append the imported labels.
	target
		.scene
		.texture_paths
		.resize(image_offset, String::new());
	target
		.scene
		.texture_paths
		.append(&mut other.scene.texture_paths);
	target.scene.nodes.append(&mut other.scene.nodes);
	target.scene.cameras.append(&mut other.scene.cameras);
	target.scene.lights.append(&mut other.scene.lights);
	// The target's own default camera wins; an imported default applies
	// only when the target has none.
	if target.scene.default_camera.is_none() {
		target.scene.default_camera = other.scene.default_camera.map(|i| i + camera_base);
	}
	target.materials.append(&mut other.materials);
	target.mesh_shading.append(&mut other.mesh_shading);
	target.inspection.lighting_maps |= other.inspection.lighting_maps;
	target.inspection.linear_minification |= other.inspection.linear_minification;
	target.inspection.reduced_images = target
		.inspection
		.reduced_images
		.saturating_add(other.inspection.reduced_images);
	target.inspection.omitted_lines = target
		.inspection
		.omitted_lines
		.saturating_add(other.inspection.omitted_lines);
	target
		.animation
		.skeletons
		.append(&mut other.animation.skeletons);
	target.animation.skins.append(&mut other.animation.skins);
	if target.animation.clips.is_empty() {
		target.animation.default_clip = other.animation.default_clip;
	}
	target.animation.clips.append(&mut other.animation.clips);
	// Imported nodes take their authored transforms as the rest pose; existing
	// nodes keep theirs (finalize rewrites the whole list).
	let preserved_rest = target.animation.rest_node_transforms.clone();
	target.animation.finalize(target.scene);
	let keep = preserved_rest
		.len()
		.min(target.animation.rest_node_transforms.len());
	target.animation.rest_node_transforms[..keep].clone_from_slice(&preserved_rest[..keep]);
	validate_scene(target.scene)
}

impl SceneModel {
	/// Merge another loaded asset into this uploaded scene (`File → Import`):
	/// `other`'s images are uploaded first, then every node, mesh, material,
	/// skeleton, skin, and clip is appended with fresh identities under the
	/// `ns_prefix` namespace. Cached draw geometry is invalidated so the next
	/// frame re-packs the merged scene.
	///
	/// # Errors
	/// Returns an image upload, index-overflow, or scene-validation error.
	#[doc(hidden)]
	pub fn import(&mut self, mut other: SceneAsset, ns_prefix: &str) -> Result<()> {
		let image_offset = self.images.len();
		let mut uploaded = upload_glb_images(
			&self.runtime,
			std::mem::take(&mut other.images),
			&mut self.inspection,
		)?;
		self.images.append(&mut uploaded);
		merge_asset_into(
			&mut AssetCore {
				scene: &mut self.scene,
				materials: &mut self.materials,
				mesh_shading: &mut self.mesh_shading,
				inspection: &mut self.inspection,
				animation: &mut self.animation,
				namespaces: &mut self.namespaces,
			},
			image_offset,
			other,
			ns_prefix,
		)?;
		self.mesh_geometry = OnceCell::new();
		self.geometry = OnceCell::new();
		Ok(())
	}

	pub(in crate::render) fn prepare_geometry(
		&self,
	) -> Result<(&PackedSceneGeometry, &PreparedSceneGeometry)> {
		let packed = if let Some(packed) = self.mesh_geometry.get() {
			packed
		} else {
			let packed =
				PackedSceneGeometry::compile(&self.scene, Some(&self.mesh_shading), Some(&self.animation))?;
			self.mesh_geometry.get_or_init(|| packed)
		};
		if let Some(geometry) = self.geometry.get() {
			return Ok((packed, geometry));
		}
		let geometry = packed.prepare(&self.scene)?;
		Ok((packed, self.geometry.get_or_init(|| geometry)))
	}

	fn invalidate_deformed_geometry(&mut self) {
		// Static bind-pose vertex/index + skin-record buffers stay resident on
		// the GPU across pose changes; only the prepared node table refreshes.
		self.geometry.take();
	}

	pub(in crate::render) fn sampled_image(
		&self,
		index: usize,
		srgb: bool,
	) -> Option<Rc<NativeRgbaImage>> {
		let image = self.images.get(index)?;
		if srgb {
			image.srgb.clone()
		} else {
			image.linear.clone()
		}
	}

	pub(in crate::render) fn image_mean_linear(&self, index: usize) -> [f32; 3] {
		self
			.images
			.get(index)
			.map_or([1.0; 3], |img| img.mean_linear)
	}

	pub(in crate::render) fn image_mean_unorm(&self, index: usize) -> [f32; 3] {
		self
			.images
			.get(index)
			.map_or([1.0; 3], |img| img.mean_unorm)
	}

	/// The scene snapshot used by [`super::super::Renderer::begin_frame_glb`].
	pub const fn scene(&self) -> &Scene {
		&self.scene
	}

	/// Imported skeletons, skinning bindings, and animation clips.
	pub const fn animation(&self) -> &SceneAnimation {
		&self.animation
	}

	/// Mutable skeleton access for display-only joint styling edits.
	pub fn animation_mut(&mut self) -> &mut SceneAnimation {
		&mut self.animation
	}

	/// True when the scene contains at least one imported skeleton.
	pub fn has_skeletons(&self) -> bool {
		!self.animation.skeletons.is_empty()
	}

	/// Evaluate clip `clip_index` at `time_seconds`, updating scene node
	/// transforms, skeleton world matrices, and live skinned meshes.
	///
	/// Invalidates cached GPU mesh geometry only when visible meshes changed.
	pub fn evaluate_animation(
		&mut self,
		clip_index: usize,
		time_seconds: f32,
		wrap_mode: AnimWrapMode,
	) -> bool {
		let mesh_dirty = self.animation.evaluate(
			&mut self.scene,
			&mut self.mesh_shading,
			clip_index,
			time_seconds,
			wrap_mode,
		);
		if mesh_dirty {
			self.invalidate_deformed_geometry();
		}
		mesh_dirty
	}

	/// Evaluate all concurrently active scene clips (primary clip plus any
	/// independent skeletons and disjoint animated objects) at `time_seconds`.
	pub fn evaluate_scene_animation(
		&mut self,
		primary_clip_index: usize,
		time_seconds: f32,
		wrap_mode: AnimWrapMode,
	) -> bool {
		let mesh_dirty = self.animation.evaluate_scene(
			&mut self.scene,
			&mut self.mesh_shading,
			primary_clip_index,
			time_seconds,
			wrap_mode,
		);
		if mesh_dirty {
			self.invalidate_deformed_geometry();
		}
		mesh_dirty
	}

	/// Reset all nodes, skeletons, and skinned meshes to their imported rest pose.
	pub fn reset_to_rest_pose(&mut self) -> bool {
		let mesh_dirty = self
			.animation
			.reset_to_rest_pose(&mut self.scene, &mut self.mesh_shading);
		if mesh_dirty {
			self.invalidate_deformed_geometry();
		}
		mesh_dirty
	}

	/// Assign `clip_index` to `skeleton_index` (`None` holds only that skeleton
	/// in bind/rest pose), leaving every other skeleton's active animation intact.
	pub fn set_skeleton_active_clip(
		&mut self,
		skeleton_index: usize,
		clip_index: Option<usize>,
	) -> bool {
		let mesh_dirty = self.animation.set_skeleton_active_clip(
			&mut self.scene,
			&mut self.mesh_shading,
			skeleton_index,
			clip_index,
		);
		if mesh_dirty {
			self.invalidate_deformed_geometry();
		}
		mesh_dirty
	}

	/// Scene namespace registry (explicit namespaces and active current namespace).
	pub const fn namespaces(&self) -> &SceneNamespaces {
		&self.namespaces
	}

	/// Active current namespace (`""` means root `:`).
	pub fn current_namespace(&self) -> &str {
		&self.namespaces.current
	}

	/// All namespaces present in the scene in Maya tree order, starting with root `""`.
	pub fn all_namespaces(&self) -> Vec<String> {
		self.namespaces.all_namespaces(&self.scene)
	}

	/// Return the next unused namespace path (e.g. `anim1`, `anim2`, …) under `parent_ns`.
	pub fn next_available_namespace(&self, parent_ns: &str, base: &str) -> String {
		self.namespaces.next_available(&self.scene, parent_ns, base)
	}

	/// Set Maya's current active namespace (`""` or `":"` for root).
	///
	/// # Errors
	///
	/// Returns an error if the namespace path is invalid or does not exist.
	pub fn set_current_namespace(&mut self, ns: &str) -> Result<()> {
		let norm = normalize_namespace(ns)?;
		if !norm.is_empty() && !self.namespaces.contains(&self.scene, &norm) {
			return Err(Error::not_found(format!(
				"Namespace ':{norm}' does not exist"
			)));
		}
		self.namespaces.current = norm;
		Ok(())
	}

	/// Create a new namespace `name` under `parent_ns` (`""` for root) and return
	/// its full normalized path.
	///
	/// # Errors
	///
	/// Returns an error if `name` is invalid or the namespace already exists.
	pub fn create_namespace(&mut self, parent_ns: &str, name: &str) -> Result<String> {
		let parent = normalize_namespace(parent_ns)?;
		let leaf = normalize_namespace(name)?;
		if leaf.is_empty() {
			return Err(Error::invalid_argument("Namespace name must not be empty"));
		}
		let full = if parent.is_empty() {
			leaf
		} else {
			format!("{parent}:{leaf}")
		};
		if self.namespaces.contains(&self.scene, &full) {
			return Err(Error::already_exists(format!(
				"Namespace ':{full}' already exists"
			)));
		}
		self.namespaces.register(&full);
		Ok(full)
	}

	/// Rename a non-root namespace `old_ns` to sibling name `new_short_name`,
	/// updating every node, child namespace, skeleton, joint, and namespaced clip.
	///
	/// # Errors
	///
	/// Returns an error when `old_ns` is root/missing, `new_short_name` is invalid,
	/// or the target namespace already exists.
	pub fn rename_namespace(&mut self, old_ns: &str, new_short_name: &str) -> Result<String> {
		let old = normalize_namespace(old_ns)?;
		if old.is_empty() {
			return Err(Error::invalid_argument(
				"Cannot rename the root namespace ':'",
			));
		}
		if !self.namespaces.contains(&self.scene, &old) {
			return Err(Error::not_found(format!(
				"Namespace ':{old}' does not exist"
			)));
		}
		let new_leaf = validate_namespace_segment(new_short_name)?;
		let parent = parent_namespace(&old);
		let new_full = if parent.is_empty() {
			new_leaf
		} else {
			format!("{parent}:{new_leaf}")
		};
		if new_full == old {
			return Ok(new_full);
		}
		if self.namespaces.contains(&self.scene, &new_full) {
			return Err(Error::already_exists(format!(
				"Namespace ':{new_full}' already exists"
			)));
		}

		// Update explicit namespace set & current namespace.
		let mut next_explicit = std::collections::BTreeSet::new();
		for entry in &self.namespaces.explicit {
			if let Some(rewritten) = rewrite_namespace_prefix(entry, &old, &new_full) {
				if !rewritten.is_empty() {
					next_explicit.insert(rewritten);
				}
			} else {
				next_explicit.insert(entry.clone());
			}
		}
		next_explicit.insert(new_full.clone());
		self.namespaces.explicit = next_explicit;
		if let Some(rewritten) = rewrite_namespace_prefix(&self.namespaces.current, &old, &new_full) {
			self.namespaces.current = rewritten;
		}

		// Update scene nodes.
		for node in &mut self.scene.nodes {
			if let Some(renamed) = rewrite_dag_name_namespace(&node.name, &old, &new_full) {
				node.name = renamed;
			}
		}
		// Update skeleton names and joint names.
		for skel in &mut self.animation.skeletons {
			if let Some(renamed) = rewrite_dag_name_namespace(skel.skeleton.name(), &old, &new_full) {
				skel.skeleton.set_name(renamed);
			}
			for j in 0..skel.skeleton.joint_count() {
				if let Some(renamed) =
					rewrite_dag_name_namespace(&skel.skeleton.joints()[j].name, &old, &new_full)
				{
					skel.skeleton.set_joint_name(j, renamed);
				}
			}
		}
		// Update clip names whose prefix matches the renamed namespace.
		for clip in &mut self.animation.clips {
			if let Some(renamed) = rewrite_dag_name_namespace(&clip.name, &old, &new_full) {
				clip.name = renamed;
			}
		}
		Ok(new_full)
	}

	/// Move the specified scene nodes (promoting selected skeleton joints/roots
	/// to include the entire skeleton rig and its clips) into `target_ns`.
	///
	/// Returns the number of nodes whose name changed.
	///
	/// # Errors
	///
	/// Returns an error if `target_ns` is invalid.
	pub fn move_nodes_to_namespace(
		&mut self,
		node_indices: &[usize],
		target_ns: &str,
	) -> Result<usize> {
		let target = normalize_namespace(target_ns)?;
		if !target.is_empty() {
			self.namespaces.register(&target);
		}
		let count = self.scene.nodes.len();
		let mut affected_nodes = vec![false; count];
		let mut affected_skels = std::collections::HashSet::new();

		for &idx in node_indices {
			if idx >= count {
				continue;
			}
			affected_nodes[idx] = true;
			if let Some(skel_idx) = self.animation.skeleton_for_node(&self.scene, idx) {
				affected_skels.insert(skel_idx);
			}
		}
		// Keep every affected skeleton's root + joints together in one namespace.
		for &skel_idx in &affected_skels {
			if let Some(skel) = self.animation.skeletons.get(skel_idx) {
				if let Some(root) = skel.root_node
					&& root < count
				{
					affected_nodes[root] = true;
				}
				for &j_idx in skel.joint_nodes.iter().flatten() {
					if j_idx < count {
						affected_nodes[j_idx] = true;
					}
				}
			}
		}

		// Track existing local names in `target` (excluding non-joint nodes being moved)
		// so top-level roots/meshes don't collide on move.
		let joint_node_set: std::collections::HashSet<usize> = self
			.animation
			.skeletons
			.iter()
			.flat_map(|s| s.joint_nodes.iter().flatten().copied())
			.collect();
		let mut used_in_target: std::collections::HashSet<String> = self
			.scene
			.nodes
			.iter()
			.enumerate()
			.filter(|(i, n)| {
				!affected_nodes[*i] && !joint_node_set.contains(i) && split_namespace(&n.name).0 == target
			})
			.map(|(_, n)| split_namespace(&n.name).1.to_owned())
			.collect();

		let mut changed = 0usize;
		for (i, node) in self.scene.nodes.iter_mut().enumerate() {
			if !affected_nodes[i] {
				continue;
			}
			let (cur_ns, short) = split_namespace(&node.name);
			if cur_ns == target {
				continue;
			}
			let final_short = if joint_node_set.contains(&i) {
				short.to_owned()
			} else {
				let unique = unique_local_name(&used_in_target, short);
				used_in_target.insert(unique.clone());
				unique
			};
			node.name = join_namespace(&target, &final_short);
			changed += 1;
		}

		for &skel_idx in &affected_skels {
			if let Some(skel) = self.animation.skeletons.get_mut(skel_idx) {
				if let Some(root_idx) = skel.root_node
					&& let Some(root_node) = self.scene.nodes.get(root_idx)
				{
					skel.skeleton.set_name(root_node.name.clone());
				} else {
					let short = split_namespace(skel.skeleton.name()).1.to_owned();
					skel.skeleton.set_name(join_namespace(&target, &short));
				}
				for (j, node_opt) in skel.joint_nodes.iter().enumerate() {
					let new_jname = if let Some(ni) = *node_opt
						&& let Some(n) = self.scene.nodes.get(ni)
					{
						n.name.clone()
					} else {
						let short = split_namespace(&skel.skeleton.joints()[j].name)
							.1
							.to_owned();
						join_namespace(&target, &short)
					};
					skel.skeleton.set_joint_name(j, new_jname);
				}
			}
			for clip in &mut self.animation.clips {
				if matches!(
					&clip.data,
					AnimationClipData::DenseSkeletal(d) if d.skeleton_index == skel_idx
				) {
					let short = split_namespace(&clip.name).1.to_owned();
					clip.name = join_namespace(&target, &short);
				}
			}
		}

		Ok(changed)
	}

	/// Delete a non-root namespace using Maya's `MergeWithRoot`, `MergeWithParent`,
	/// or `DeleteContents` rule. Returns the number of affected nodes.
	///
	/// # Errors
	///
	/// Returns an error if `ns` is root `:` or does not exist.
	#[cfg(feature = "viewer")]
	pub fn delete_namespace(&mut self, ns: &str, mode: NamespaceDeleteMode) -> Result<usize> {
		let target = normalize_namespace(ns)?;
		if target.is_empty() {
			return Err(Error::invalid_argument(
				"Cannot delete the root namespace ':'",
			));
		}
		if !self.namespaces.contains(&self.scene, &target) {
			return Err(Error::not_found(format!(
				"Namespace ':{target}' does not exist"
			)));
		}

		let matching_nodes: Vec<usize> = self
			.scene
			.nodes
			.iter()
			.enumerate()
			.filter(|(_, n)| namespace_is_same_or_descendant(split_namespace(&n.name).0, &target))
			.map(|(i, _)| i)
			.collect();
		let affected = matching_nodes.len();

		match mode {
			NamespaceDeleteMode::DeleteContents => {
				if !matching_nodes.is_empty() {
					let _ = self.delete_nodes(&matching_nodes);
				}
			}
			NamespaceDeleteMode::MergeWithRoot => {
				if !matching_nodes.is_empty() {
					let _ = self.move_nodes_to_namespace(&matching_nodes, "")?;
				}
			}
			NamespaceDeleteMode::MergeWithParent => {
				let dest = parent_namespace(&target).to_owned();
				if !matching_nodes.is_empty() {
					let _ = self.move_nodes_to_namespace(&matching_nodes, &dest)?;
				}
			}
		}

		self
			.namespaces
			.explicit
			.retain(|entry| !namespace_is_same_or_descendant(entry, &target));
		if namespace_is_same_or_descendant(&self.namespaces.current, &target) {
			self.namespaces.current = match mode {
				NamespaceDeleteMode::MergeWithParent => parent_namespace(&target).to_owned(),
				_ => String::new(),
			};
		}
		Ok(affected)
	}

	/// Recompute skeleton world matrices and GPU skinning palettes after
	/// interactive node/joint edits (e.g. from Transform Gizmo or Properties).
	pub fn sync_skeletons_from_scene(&mut self) {
		self.animation.sync_skeleton_worlds_from_scene(&self.scene);
		if self.animation.update_skinning_gpu_only(&self.scene) {
			self.invalidate_deformed_geometry();
		}
	}

	/// Materialize CPU-skinned vertices if live GPU playback moved the skeleton.
	pub fn sync_cpu_skinning_if_dirty(&mut self) {
		self
			.animation
			.sync_cpu_skinning_if_dirty(&mut self.scene, &mut self.mesh_shading);
	}

	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn set_visible(&mut self, node_index: usize, visible: bool) {
		if let Some(node) = self.scene.nodes.get_mut(node_index)
			&& node.visible != visible
		{
			node.visible = visible;
			self.geometry.take();
		}
	}

	/// Edit an imported Surface material's parameters for subsequent rendered
	/// frames. The material keeps its identity and imported lighting maps.
	///
	/// Returns `None` if the material ID is absent. Frame preparation validates
	/// the edited parameters before submitting work.
	pub fn surface_material_mut(&mut self, id: MaterialId) -> Option<&mut SurfaceMaterial> {
		match &mut self.material_mut(id)?.data {
			Material::Surface(surface) => Some(surface),
			_ => None,
		}
	}

	/// The material record for viewer inspection and factor editing.
	///
	/// `None` when `id` is not in the scene's material library.  Edits take
	/// effect on the next `begin_frame_glb` call; material parameters are
	/// re-serialized per frame.
	#[doc(hidden)]
	pub fn material_mut(&mut self, id: MaterialId) -> Option<&mut SceneMaterial> {
		self.scene.materials.iter_mut().find(|entry| entry.id == id)
	}

	/// Append a new editable [`SurfaceMaterial`] to the scene library and
	/// return its [`MaterialId`].
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn add_surface_material(&mut self, name: &str, surface: SurfaceMaterial) -> MaterialId {
		let next = self
			.scene
			.materials
			.iter()
			.map(|m| m.id.0)
			.max()
			.unwrap_or(0)
			.max(self.materials.len() as u64)
			.saturating_add(1);
		let id = MaterialId(next);
		let slot = (next as usize).saturating_sub(1);
		if self.materials.len() <= slot {
			self.materials.resize(
				slot + 1,
				GlbMaterial {
					flip_normal_y: false,
					double_sided: false,
					maps: [None; 9],
					mip_filters: [MaterialMipFilter::default(); 10],
					occlusion_strength: 1.0,
					authored_volume: false,
					coat_normal_scale: 1.0,
					uv1_mask: 0,
				},
			);
		}
		self.scene.materials.push(SceneMaterial {
			id,
			name: if name.is_empty() {
				format!("SurfaceMaterial{next}")
			} else {
				name.to_owned()
			},
			data: Material::Surface(surface),
		});
		id
	}

	/// Decode an external image file (PNG, JPEG, WebP, BMP, TGA, TIFF, HDR)
	/// and upload mipmapped sRGB + linear GPU views into the scene's texture
	/// pool, deduplicating by path. Returns the [`TextureHandle`] for binding
	/// on material lobes or graph image nodes.
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn load_texture_file(&mut self, path: impl AsRef<Path>) -> Result<TextureHandle> {
		let path = path.as_ref();
		let label = path.to_string_lossy().into_owned();
		if label.is_empty() {
			return Err(Error::invalid_argument("texture file path is empty"));
		}
		if let Some(idx) = self.scene.texture_paths.iter().position(|p| p == &label)
			&& let Some(img) = self.images.get(idx)
			&& img.srgb.is_some()
			&& img.linear.is_some()
		{
			return Ok(TextureHandle((idx + 1) as u64));
		}
		if self.images.len() >= OA_MAX_IMAGES {
			return Err(Error::resource_exhausted("scene texture limit reached"));
		}
		let mut reader = image_codec::ImageReader::open(path)
			.map_err(|err| Error::invalid_argument(format!("failed to open texture `{label}`: {err}")))?
			.with_guessed_format()
			.map_err(|err| {
				Error::invalid_argument(format!("failed to probe texture `{label}`: {err}"))
			})?;
		let mut limits = image_codec::Limits::default();
		limits.max_image_width = Some(OA_MAX_SOURCE_IMAGE_EDGE);
		limits.max_image_height = Some(OA_MAX_SOURCE_IMAGE_EDGE);
		limits.max_alloc = Some(OA_MAX_IMAGE_BYTES as u64);
		reader.limits(limits);
		let mut image = reader.decode().map_err(|err| {
			Error::invalid_argument(format!("failed to decode texture `{label}`: {err}"))
		})?;
		let (mut width, mut height) = (image.width(), image.height());
		if width == 0 || height == 0 {
			return Err(Error::invalid_argument(format!(
				"texture `{label}` has zero dimensions"
			)));
		}
		let max_edge = width.max(height);
		if max_edge > OA_MAX_IMAGE_EDGE {
			let scale = f64::from(OA_MAX_IMAGE_EDGE) / f64::from(max_edge);
			width = ((f64::from(width) * scale).round() as u32).max(1);
			height = ((f64::from(height) * scale).round() as u32).max(1);
			image = image.resize_exact(width, height, image_codec::imageops::FilterType::Triangle);
			self.inspection.reduced_images += 1;
		}
		let decoded = DecodedImage {
			usage: ImageUsage {
				srgb: true,
				linear: true,
				srgb_mips: true,
				linear_mips: true,
				host_decode: false,
			},
			rgba: image.into_rgba8().into_raw(),
			width,
			height,
		};
		let uploaded = upload_glb_images(&self.runtime, vec![Some(decoded)], &mut self.inspection)?
			.into_iter()
			.next()
			.ok_or_else(|| Error::internal("texture upload produced no image"))?;
		let idx = self.images.len();
		self.images.push(uploaded);
		if self.scene.texture_paths.len() < idx {
			self.scene.texture_paths.resize(idx, String::new());
		}
		if self.scene.texture_paths.len() == idx {
			self.scene.texture_paths.push(label);
		} else {
			self.scene.texture_paths[idx] = label;
		}
		Ok(TextureHandle((idx + 1) as u64))
	}

	/// The mutable node record for viewer transform editing.
	///
	/// `None` when `index` is out of range. Invalidates instance draw data
	/// without discarding mesh buffers.
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn node_mut(&mut self, index: usize) -> Option<&mut SceneNode> {
		if index >= self.scene.nodes.len() {
			return None;
		}
		self.geometry.take();
		self.scene.nodes.get_mut(index)
	}

	/// Move `index` under `new_parent` at sibling position `position`,
	/// preserving the node's world transform — see [`move_scene_node`].
	///
	/// # Errors
	///
	/// Returns an error when `new_parent`'s world transform is singular
	/// and the keep-world recompute cannot run.
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn move_node(
		&mut self,
		index: usize,
		new_parent: Option<usize>,
		position: usize,
	) -> Result<bool> {
		let old_ids: Vec<SceneNodeId> = self.scene.nodes.iter().map(|n| n.id).collect();
		let moved_id = self.scene.nodes.get(index).map(|n| n.id);
		let moved = move_scene_node(&mut self.scene, index, new_parent, position)?;
		if moved {
			self.remap_animation_after_reorder(&old_ids, moved_id);
			self.geometry.take();
		}
		Ok(moved)
	}

	/// Create a new root group node (`group_name`). When `selected_indices` is
	/// non-empty, reparents the top-level selected nodes (promoting selected
	/// skeleton joints to their skeleton's `root_node`) under the new group
	/// while preserving world transforms. Returns the new group's node index.
	///
	/// # Errors
	///
	/// Returns an error if reparenting encounters a singular transform.
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn group_nodes(&mut self, group_name: &str, selected_indices: &[usize]) -> Result<usize> {
		let count = self.scene.nodes.len();
		// Map selected indices to top-level SceneNodeIds (promoting skeleton joints
		// to their owning skeleton container so rig hierarchies stay intact).
		let mut promoted: Vec<usize> = Vec::with_capacity(selected_indices.len());
		for &raw_idx in selected_indices {
			if raw_idx >= count {
				continue;
			}
			let node_id = self.scene.nodes[raw_idx].id;
			let target_idx = self
				.animation
				.joint_for_node(node_id)
				.and_then(|(skel_idx, _)| self.animation.skeletons.get(skel_idx))
				.and_then(|skel| skel.root_node)
				.unwrap_or(raw_idx);
			if !promoted.contains(&target_idx) {
				promoted.push(target_idx);
			}
		}

		let promoted_ids: std::collections::HashSet<SceneNodeId> = promoted
			.iter()
			.map(|&idx| self.scene.nodes[idx].id)
			.collect();
		let id_to_idx: std::collections::HashMap<SceneNodeId, usize> = self
			.scene
			.nodes
			.iter()
			.enumerate()
			.map(|(i, n)| (n.id, i))
			.collect();
		let mut target_ids: Vec<SceneNodeId> = Vec::with_capacity(promoted.len());
		for &idx in &promoted {
			let mut cursor = self.scene.nodes[idx].parent;
			let mut has_selected_ancestor = false;
			let mut guard = 0usize;
			while cursor.0 != 0 && guard < count {
				if promoted_ids.contains(&cursor) {
					has_selected_ancestor = true;
					break;
				}
				cursor = id_to_idx
					.get(&cursor)
					.map_or(SceneNodeId(0), |&pi| self.scene.nodes[pi].parent);
				guard += 1;
			}
			if !has_selected_ancestor {
				target_ids.push(self.scene.nodes[idx].id);
			}
		}

		// The group lands at the selection's level: the common parent of the
		// top-level targets, in the first target's sibling slot. A selection
		// spanning different parents groups at the scene root.
		let (group_parent_id, group_slot) =
			target_ids
				.first()
				.map_or((SceneNodeId(0), usize::MAX), |&first_id| {
					let Some(first_idx) = self.scene.nodes.iter().position(|n| n.id == first_id) else {
						return (SceneNodeId(0), usize::MAX);
					};
					let parent_id = self.scene.nodes[first_idx].parent;
					let shared = target_ids.iter().all(|&target_id| {
						self
							.scene
							.nodes
							.iter()
							.find(|n| n.id == target_id)
							.is_some_and(|n| n.parent == parent_id)
					});
					if !shared {
						return (SceneNodeId(0), usize::MAX);
					}
					// Sibling order follows scene order — the slot is the count
					// of same-parent siblings preceding the first target.
					let slot = self.scene.nodes[..first_idx]
						.iter()
						.filter(|n| n.parent == parent_id)
						.count();
					(parent_id, slot)
				});

		let group_id = SceneNodeId(
			self
				.scene
				.nodes
				.iter()
				.map(|n| n.id.0)
				.max()
				.unwrap_or(0)
				.saturating_add(1),
		);
		self.scene.nodes.push(SceneNode {
			id: group_id,
			name: group_name.to_owned(),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(0),
			material: None,
			local_transform: Transform::new(),
			visible: true,
		});
		self.animation.rest_node_transforms.push(Transform::new());

		// Parent the group under the selection's level before reparenting the
		// targets — it takes the first target's slot so it replaces the
		// selection in the sibling order.
		if group_parent_id.0 != 0 || group_slot != usize::MAX {
			let group_idx = self.scene.nodes.len() - 1;
			let parent_idx = if group_parent_id.0 == 0 {
				None
			} else {
				self
					.scene
					.nodes
					.iter()
					.position(|n| n.id == group_parent_id)
			};
			let old_ids: Vec<SceneNodeId> = self.scene.nodes.iter().map(|n| n.id).collect();
			if move_scene_node(&mut self.scene, group_idx, parent_idx, group_slot)? {
				self.remap_animation_after_reorder(&old_ids, Some(group_id));
			}
		}

		for (child_pos, target_id) in target_ids.into_iter().enumerate() {
			let Some(target_idx) = self.scene.nodes.iter().position(|n| n.id == target_id) else {
				continue;
			};
			let Some(group_idx) = self.scene.nodes.iter().position(|n| n.id == group_id) else {
				break;
			};
			let old_ids: Vec<SceneNodeId> = self.scene.nodes.iter().map(|n| n.id).collect();
			if move_scene_node(&mut self.scene, target_idx, Some(group_idx), child_pos)? {
				self.remap_animation_after_reorder(&old_ids, Some(target_id));
			}
		}

		self.sync_skeletons_from_scene();
		self.geometry.take();
		let final_idx = self
			.scene
			.nodes
			.iter()
			.position(|n| n.id == group_id)
			.unwrap_or(self.scene.nodes.len().saturating_sub(1));
		Ok(final_idx)
	}

	#[cfg(feature = "viewer")]
	fn remap_animation_after_reorder(
		&mut self,
		old_ids: &[SceneNodeId],
		reparented_id: Option<SceneNodeId>,
	) {
		let id_to_new: std::collections::HashMap<SceneNodeId, usize> = self
			.scene
			.nodes
			.iter()
			.enumerate()
			.map(|(i, n)| (n.id, i))
			.collect();
		let map_idx = |old_idx: usize| -> Option<usize> {
			let id = *old_ids.get(old_idx)?;
			id_to_new.get(&id).copied()
		};
		for skel in &mut self.animation.skeletons {
			skel.root_node = skel.root_node.and_then(&map_idx);
			for slot in &mut skel.joint_nodes {
				*slot = slot.and_then(&map_idx);
			}
		}
		for skin in &mut self.animation.skins {
			if let Some(new_idx) = map_idx(skin.node_index) {
				skin.node_index = new_idx;
			}
		}
		for clip in &mut self.animation.clips {
			if let AnimationClipData::NodeTracks(tracks) = &mut clip.data {
				for track in tracks {
					if let Some(new_idx) = map_idx(track.target_index) {
						track.target_index = new_idx;
					}
				}
			}
		}
		let old_rest_by_id: std::collections::HashMap<SceneNodeId, Transform> = old_ids
			.iter()
			.copied()
			.zip(self.animation.rest_node_transforms.iter().copied())
			.collect();
		self.animation.rest_node_transforms = self
			.scene
			.nodes
			.iter()
			.map(|node| {
				if Some(node.id) == reparented_id {
					node.local_transform
				} else {
					old_rest_by_id
						.get(&node.id)
						.copied()
						.unwrap_or(node.local_transform)
				}
			})
			.collect();
		self.animation.sync_skeleton_worlds_from_scene(&self.scene);
	}

	/// Capture a lightweight copy-on-write snapshot for Editor undo/redo,
	/// sharing immutable mesh vertex/index buffers via `Arc<SceneMesh>`.
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn skeleton_animation_snapshot(&self) -> SceneUndoSnapshot {
		let mut cache = self.mesh_snapshot_cache.borrow_mut();
		let mut meshes = Vec::with_capacity(self.scene.meshes.len());
		let mut mesh_shading = Vec::with_capacity(self.scene.meshes.len());
		for (index, mesh) in self.scene.meshes.iter().enumerate() {
			let key = scene_mesh_snapshot_key(mesh);
			if let Some((shared_mesh, shared_shading)) = cache.get(&key)
				&& shared_mesh.id == mesh.id
				&& shared_mesh.name == mesh.name
				&& shared_mesh.data.vertices.len() == mesh.data.vertices.len()
				&& shared_mesh.data.indices.len() == mesh.data.indices.len()
			{
				meshes.push(Arc::clone(shared_mesh));
				mesh_shading.push(Arc::clone(shared_shading));
				continue;
			}
			let shared_mesh = Arc::new(mesh.clone());
			let shading = self
				.mesh_shading
				.get(index)
				.cloned()
				.unwrap_or(GlbMeshShading {
					has_normals: true,
					tangents: None,
					uv1: None,
				});
			let shared_shading = Arc::new(shading);
			if cache.len() >= 256 {
				cache.clear();
			}
			cache.insert(key, (Arc::clone(&shared_mesh), Arc::clone(&shared_shading)));
			meshes.push(shared_mesh);
			mesh_shading.push(shared_shading);
		}
		SceneUndoSnapshot {
			meshes,
			mesh_shading,
			materials: self.scene.materials.clone(),
			glb_materials: self.materials.clone(),
			nodes: self.scene.nodes.clone(),
			cameras: self.scene.cameras.clone(),
			default_camera: self.scene.default_camera,
			lights: self.scene.lights.clone(),
			stage_root: self.scene.stage_root,
			texture_paths: self.scene.texture_paths.clone(),
			animation: self.animation.clone(),
			namespaces: self.namespaces.clone(),
		}
	}

	/// Restore a previously captured copy-on-write [`SceneUndoSnapshot`].
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn restore_skeleton_animation_snapshot(&mut self, mut snapshot: SceneUndoSnapshot) {
		snapshot.animation.reset_eval_cache();
		self.scene = Scene {
			meshes: snapshot.meshes.iter().map(|m| m.as_ref().clone()).collect(),
			materials: snapshot.materials,
			nodes: snapshot.nodes,
			cameras: snapshot.cameras,
			default_camera: snapshot.default_camera,
			lights: snapshot.lights,
			stage_root: snapshot.stage_root,
			texture_paths: snapshot.texture_paths,
		};
		self.mesh_shading = snapshot
			.mesh_shading
			.iter()
			.map(|s| s.as_ref().clone())
			.collect();
		self.materials = snapshot.glb_materials;
		self.animation = snapshot.animation;
		self.namespaces = snapshot.namespaces;
		self.mesh_geometry.take();
		self.geometry.take();
	}

	/// Append a procedural mesh node (e.g. from the Editor Shelf) with a shared
	/// Maya-style default `lambert1` PBR surface material, returning the new
	/// node index.
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn add_mesh_node(&mut self, name: &str, mesh: MeshData, transform: Transform) -> usize {
		let mat_id = self
			.scene
			.materials
			.iter()
			.find(|m| m.name == "lambert1")
			.map(|m| m.id)
			.unwrap_or_else(|| {
				let id = MaterialId((self.scene.materials.len() + 1) as u64);
				self.scene.materials.push(SceneMaterial {
					id,
					name: "lambert1".to_owned(),
					data: Material::Surface(SurfaceMaterial {
						base_color: [0.5, 0.5, 0.5],
						roughness: 0.65,
						metalness: 0.0,
						..SurfaceMaterial::default()
					}),
				});
				self.materials.push(GlbMaterial {
					flip_normal_y: false,
					double_sided: false,
					maps: [None; 9],
					mip_filters: [MaterialMipFilter::default(); 10],
					occlusion_strength: 1.0,
					authored_volume: false,
					coat_normal_scale: 1.0,
					uv1_mask: 0,
				});
				id
			});
		let mesh_id = SceneMeshId((self.scene.meshes.len() + 1) as u64);
		self.scene.meshes.push(SceneMesh {
			id: mesh_id,
			name: format!("{name}Shape"),
			data: mesh,
		});
		self.mesh_shading.push(GlbMeshShading {
			has_normals: true,
			tangents: None,
			uv1: None,
		});
		let node_id = SceneNodeId(
			self
				.scene
				.nodes
				.iter()
				.map(|n| n.id.0)
				.max()
				.unwrap_or(0)
				.saturating_add(1),
		);
		let node_idx = self.scene.nodes.len();
		self.scene.nodes.push(SceneNode {
			id: node_id,
			name: name.to_owned(),
			parent: SceneNodeId(0),
			mesh: mesh_id,
			material: Some(mat_id),
			local_transform: transform,
			visible: true,
		});
		self.animation.rest_node_transforms.push(transform);
		self.animation.sync_skeleton_worlds_from_scene(&self.scene);
		self.mesh_geometry.take();
		self.geometry.take();
		node_idx
	}

	/// Append a scene-authored light node (Directional, Point, or Spot) to the
	/// live scene, returning its new node index.
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn add_light_node(
		&mut self,
		name: &str,
		mut light: SceneLight,
		transform: Transform,
	) -> usize {
		let node_id = SceneNodeId(
			self
				.scene
				.nodes
				.iter()
				.map(|n| n.id.0)
				.max()
				.unwrap_or(0)
				.saturating_add(1),
		);
		*light.node_mut() = node_id;
		let node_idx = self.scene.nodes.len();
		self.scene.nodes.push(SceneNode {
			id: node_id,
			name: name.to_owned(),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(0),
			material: None,
			local_transform: transform,
			visible: true,
		});
		self.scene.lights.push(light);
		self.animation.rest_node_transforms.push(transform);
		self.animation.sync_skeleton_worlds_from_scene(&self.scene);
		node_idx
	}

	/// Append a scene-authored camera node to the live scene, returning its new
	/// node index.
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn add_camera_node(
		&mut self,
		name: &str,
		mut camera: SceneCamera,
		transform: Transform,
	) -> usize {
		let node_id = SceneNodeId(
			self
				.scene
				.nodes
				.iter()
				.map(|n| n.id.0)
				.max()
				.unwrap_or(0)
				.saturating_add(1),
		);
		camera.node = node_id;
		let node_idx = self.scene.nodes.len();
		self.scene.nodes.push(SceneNode {
			id: node_id,
			name: name.to_owned(),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(0),
			material: None,
			local_transform: transform,
			visible: true,
		});
		self.scene.cameras.push(camera);
		self.animation.rest_node_transforms.push(transform);
		self.animation.sync_skeleton_worlds_from_scene(&self.scene);
		node_idx
	}

	/// Append a new animated skeleton rig and its clip to the live scene,
	/// returning `(root_node_index, skeleton_index, clip_index)`.
	///
	/// # Errors
	///
	/// Returns an error if `clip` is not a dense skeletal clip.
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn append_skeleton_clip(
		&mut self,
		root_name: &str,
		skeleton: Skeleton,
		mut clip: AnimationClip,
	) -> Result<(usize, usize, usize)> {
		let AnimationClipData::DenseSkeletal(dense) = &mut clip.data else {
			return Err(Error::invalid_argument(
				"append_skeleton_clip requires a DenseSkeletal animation clip",
			));
		};
		let preserved_rest = self.animation.rest_node_transforms.clone();
		let mut next_id = self
			.scene
			.nodes
			.iter()
			.map(|n| n.id.0)
			.max()
			.unwrap_or(0)
			.saturating_add(1);
		let root_idx = self.scene.nodes.len();
		let root_id = SceneNodeId(next_id);
		next_id = next_id.saturating_add(1);
		self.scene.nodes.push(SceneNode {
			id: root_id,
			name: root_name.to_owned(),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(0),
			material: None,
			local_transform: Transform::new(),
			visible: true,
		});

		let mut joint_nodes = Vec::with_capacity(skeleton.joint_count());
		for joint in skeleton.joints() {
			let j_idx = self.scene.nodes.len();
			let j_id = SceneNodeId(next_id);
			next_id = next_id.saturating_add(1);
			let parent_id = match joint.parent {
				Some(pj) => joint_nodes
					.get(pj as usize)
					.and_then(|opt: &Option<usize>| *opt)
					.map_or(root_id, |idx| self.scene.nodes[idx].id),
				None => root_id,
			};
			self.scene.nodes.push(SceneNode {
				id: j_id,
				name: joint.name.clone(),
				parent: parent_id,
				mesh: SceneMeshId(0),
				material: None,
				local_transform: joint.rest_transform,
				visible: true,
			});
			joint_nodes.push(Some(j_idx));
		}

		let (root_ns, _) = split_namespace(root_name);
		if !root_ns.is_empty() {
			self.namespaces.register(root_ns);
		}
		let skel_idx = self.animation.skeletons.len();
		dense.skeleton_index = skel_idx;
		let clip_idx = self.animation.clips.len();
		self.animation.skeletons.push(SceneSkeleton {
			skeleton,
			root_node: Some(root_idx),
			joint_nodes,
			joint_display_radii: Vec::new(),
			rest_scale: 1.0,
			joint_bind_frames: Vec::new(),
			active_clip: Some(clip_idx),
		});
		self.animation.clips.push(clip);
		self.animation.finalize(&self.scene);
		let restore_len = preserved_rest
			.len()
			.min(self.animation.rest_node_transforms.len());
		self.animation.rest_node_transforms[..restore_len]
			.clone_from_slice(&preserved_rest[..restore_len]);
		self.animation.reset_eval_cache();
		self.geometry.take();
		Ok((root_idx, skel_idx, clip_idx))
	}

	/// Replace or attach a dense skeletal animation clip on an existing skeleton
	/// (`skeleton_index`), keeping the scene's skeleton count unchanged.
	///
	/// Returns the active clip index.
	///
	/// # Errors
	///
	/// Returns an error when `skeleton_index` is out of bounds or `clip` is not
	/// a dense skeletal clip.
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn replace_skeleton_clip(
		&mut self,
		skeleton_index: usize,
		mut clip: AnimationClip,
	) -> Result<usize> {
		if skeleton_index >= self.animation.skeletons.len() {
			return Err(Error::out_of_range(
				"replace_skeleton_clip skeleton index is out of range",
			));
		}
		let AnimationClipData::DenseSkeletal(dense) = &mut clip.data else {
			return Err(Error::invalid_argument(
				"replace_skeleton_clip requires a DenseSkeletal animation clip",
			));
		};
		dense.skeleton_index = skeleton_index;
		let existing = self.animation.clips.iter().rposition(|c| {
			matches!(
				&c.data,
				AnimationClipData::DenseSkeletal(d) if d.skeleton_index == skeleton_index
			)
		});
		let clip_idx = match existing {
			Some(idx) => {
				self.animation.clips[idx] = clip;
				idx
			}
			None => {
				let idx = self.animation.clips.len();
				self.animation.clips.push(clip);
				idx
			}
		};
		if let Some(skel) = self.animation.skeletons.get_mut(skeleton_index) {
			skel.active_clip = Some(clip_idx);
		}
		self.animation.reset_eval_cache();
		Ok(clip_idx)
	}

	/// Delete the specified scene node indices along with their descendants and
	/// any skeletons owned by deleted nodes, remapping surviving skeleton, skin,
	/// and animation clip indices cleanly.
	///
	/// Returns `true` when at least one node was removed.
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn delete_nodes(&mut self, indices: &[usize]) -> bool {
		let count = self.scene.nodes.len();
		if count == 0 || indices.is_empty() {
			return false;
		}
		let mut removed = vec![false; count];
		let mut any = false;
		for &idx in indices {
			if idx < count && !removed[idx] {
				removed[idx] = true;
				any = true;
			}
		}
		if !any {
			return false;
		}

		// Cascade removal to descendants and to any skeleton whose root or joint is removed.
		loop {
			let mut changed = false;
			for i in 0..count {
				if removed[i] {
					continue;
				}
				let parent_id = self.scene.nodes[i].parent;
				if parent_id.0 != 0
					&& let Some(p_idx) = self.scene.nodes.iter().position(|n| n.id == parent_id)
					&& removed[p_idx]
				{
					removed[i] = true;
					changed = true;
				}
			}
			for skel in &self.animation.skeletons {
				let root_removed = skel
					.root_node
					.is_some_and(|idx| idx < count && removed[idx]);
				let any_joint_removed = skel
					.joint_nodes
					.iter()
					.flatten()
					.any(|&idx| idx < count && removed[idx]);
				if root_removed || any_joint_removed {
					if let Some(root_idx) = skel.root_node
						&& root_idx < count
						&& !removed[root_idx]
					{
						removed[root_idx] = true;
						changed = true;
					}
					for &j_idx in skel.joint_nodes.iter().flatten() {
						if j_idx < count && !removed[j_idx] {
							removed[j_idx] = true;
							changed = true;
						}
					}
				}
			}
			if !changed {
				break;
			}
		}

		let old_rest = self.animation.rest_node_transforms.clone();
		let mut old_to_new: Vec<Option<usize>> = vec![None; count];
		let mut new_nodes = Vec::with_capacity(count);
		let mut new_rest = Vec::with_capacity(count);
		for (old_idx, node) in self.scene.nodes.drain(..).enumerate() {
			if removed[old_idx] {
				continue;
			}
			let new_idx = new_nodes.len();
			old_to_new[old_idx] = Some(new_idx);
			new_rest.push(
				old_rest
					.get(old_idx)
					.copied()
					.unwrap_or(node.local_transform),
			);
			new_nodes.push(node);
		}
		self.scene.nodes = new_nodes;
		let surviving: HashSet<SceneNodeId> = self.scene.nodes.iter().map(|n| n.id).collect();
		// A stage container removed through the outliner drops the marker too —
		// the layer session may still merge the subtree back on refresh.
		if self
			.scene
			.stage_root
			.is_some_and(|id| !surviving.contains(&id))
		{
			self.scene.stage_root = None;
		}
		let default_cam_node = self
			.scene
			.default_camera
			.and_then(|i| self.scene.cameras.get(i))
			.map(|c| c.node);
		self
			.scene
			.cameras
			.retain(|camera| surviving.contains(&camera.node));
		self.scene.default_camera =
			default_cam_node.and_then(|id| self.scene.cameras.iter().position(|c| c.node == id));
		self
			.scene
			.lights
			.retain(|light| surviving.contains(&light.node()));

		// Remap surviving skeletons.
		let mut skel_old_to_new: Vec<Option<usize>> = vec![None; self.animation.skeletons.len()];
		let mut new_skeletons = Vec::with_capacity(self.animation.skeletons.len());
		for (old_skel, mut skel) in self.animation.skeletons.drain(..).enumerate() {
			let root_removed = skel
				.root_node
				.is_some_and(|idx| idx >= count || removed[idx]);
			let any_joint_removed = skel
				.joint_nodes
				.iter()
				.flatten()
				.any(|&idx| idx >= count || removed[idx]);
			if root_removed || any_joint_removed {
				continue;
			}
			skel.root_node = skel.root_node.and_then(|idx| old_to_new[idx]);
			for slot in &mut skel.joint_nodes {
				*slot = slot.and_then(|idx| old_to_new[idx]);
			}
			let new_skel_idx = new_skeletons.len();
			skel_old_to_new[old_skel] = Some(new_skel_idx);
			new_skeletons.push(skel);
		}
		self.animation.skeletons = new_skeletons;

		// Remap surviving skins.
		let mut new_skins = Vec::with_capacity(self.animation.skins.len());
		for mut skin in self.animation.skins.drain(..) {
			if let (Some(new_node), Some(new_skel)) = (
				old_to_new.get(skin.node_index).copied().flatten(),
				skel_old_to_new
					.get(skin.binding.skeleton_index)
					.copied()
					.flatten(),
			) {
				skin.node_index = new_node;
				skin.binding.skeleton_index = new_skel;
				new_skins.push(skin);
			}
		}
		self.animation.skins = new_skins;

		// Remap surviving animation clips.
		let mut clip_old_to_new: Vec<Option<usize>> = vec![None; self.animation.clips.len()];
		let mut new_clips = Vec::with_capacity(self.animation.clips.len());
		for (old_clip_idx, mut clip) in self.animation.clips.drain(..).enumerate() {
			match &mut clip.data {
				AnimationClipData::DenseSkeletal(dense) => {
					if let Some(new_skel) = skel_old_to_new.get(dense.skeleton_index).copied().flatten() {
						dense.skeleton_index = new_skel;
						let new_clip_idx = new_clips.len();
						clip_old_to_new[old_clip_idx] = Some(new_clip_idx);
						new_clips.push(clip);
					}
				}
				AnimationClipData::NodeTracks(tracks) => {
					tracks.retain_mut(|track| {
						if let Some(new_idx) = old_to_new.get(track.target_index).copied().flatten() {
							track.target_index = new_idx;
							true
						} else {
							false
						}
					});
					if !tracks.is_empty() {
						let new_clip_idx = new_clips.len();
						clip_old_to_new[old_clip_idx] = Some(new_clip_idx);
						new_clips.push(clip);
					}
				}
			}
		}
		self.animation.clips = new_clips;
		for skel in &mut self.animation.skeletons {
			skel.active_clip = skel
				.active_clip
				.and_then(|old_ci| clip_old_to_new.get(old_ci).copied().flatten());
		}
		if self.animation.default_clip >= self.animation.clips.len() {
			self.animation.default_clip = 0;
		}
		self.animation.finalize(&self.scene);
		if new_rest.len() == self.animation.rest_node_transforms.len() {
			self.animation.rest_node_transforms = new_rest;
		}
		self.animation.reset_eval_cache();
		self.geometry.take();
		true
	}

	/// Snapshot the subtrees rooted at `indices` as a self-contained node
	/// forest for copy/paste. Nodes selected together with one of their
	/// ancestors copy once, inside that ancestor's subtree. Each forest root
	/// keeps its original parent id so a paste can re-attach under the same
	/// parent while it still exists.
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn copy_nodes(&self, indices: &[usize]) -> Vec<SceneNode> {
		let count = self.scene.nodes.len();
		if count == 0 {
			return Vec::new();
		}
		let index_by_id: HashMap<u64, usize> = self
			.scene
			.nodes
			.iter()
			.enumerate()
			.map(|(i, n)| (n.id.0, i))
			.collect();
		let mut selected: Vec<usize> = indices.iter().copied().filter(|&i| i < count).collect();
		selected.sort_unstable();
		selected.dedup();
		let set: std::collections::HashSet<usize> = selected.iter().copied().collect();
		let mut children: HashMap<u64, Vec<usize>> = HashMap::new();
		for (i, n) in self.scene.nodes.iter().enumerate() {
			children.entry(n.parent.0).or_default().push(i);
		}
		let mut members = vec![false; count];
		let mut forest = Vec::new();
		for idx in selected {
			// Skip a node already covered by a selected ancestor.
			let mut parent = self.scene.nodes[idx].parent.0;
			let covered = loop {
				if parent == 0 {
					break false;
				}
				let Some(&p) = index_by_id.get(&parent) else {
					break false;
				};
				if set.contains(&p) {
					break true;
				}
				parent = self.scene.nodes[p].parent.0;
			};
			if covered {
				continue;
			}
			// Depth-first so parents precede their descendants in the forest.
			let mut stack = vec![idx];
			while let Some(i) = stack.pop() {
				if members[i] {
					continue;
				}
				members[i] = true;
				forest.push(self.scene.nodes[i].clone());
				if let Some(kids) = children.get(&self.scene.nodes[i].id.0) {
					stack.extend(kids.iter().rev());
				}
			}
		}
		forest
	}

	/// Instantiate a forest produced by `copy_nodes`: clones receive fresh
	/// identities, intra-forest parent links rebind, and each forest root
	/// re-attaches under its recorded parent while that node still exists —
	/// otherwise it becomes a scene root. Every new root gets a unique
	/// trailing-number name (`pCube1` → `pCube2`). Meshes and materials stay
	/// shared by identity (a duplicate is an instance, not a geometry copy).
	/// Returns the new root node indices, parents before descendants.
	#[cfg(feature = "viewer")]
	#[doc(hidden)]
	pub fn paste_nodes(&mut self, forest: &[SceneNode]) -> Vec<usize> {
		if forest.is_empty() {
			return Vec::new();
		}
		let existing: std::collections::HashSet<u64> =
			self.scene.nodes.iter().map(|n| n.id.0).collect();
		let mut next = existing.iter().copied().max().unwrap_or(0) + 1;
		let mut remap: HashMap<u64, SceneNodeId> = HashMap::with_capacity(forest.len());
		for src in forest {
			remap.entry(src.id.0).or_insert_with(|| {
				let id = SceneNodeId(next);
				next += 1;
				id
			});
		}
		let mut taken: std::collections::HashSet<String> =
			self.scene.nodes.iter().map(|n| n.name.clone()).collect();
		let mut roots = Vec::new();
		for src in forest {
			let mut node = src.clone();
			node.id = remap[&src.id.0];
			let is_root = !remap.contains_key(&src.parent.0);
			node.parent = if is_root && src.parent.0 != 0 && existing.contains(&src.parent.0) {
				src.parent
			} else if is_root {
				SceneNodeId(0)
			} else {
				remap[&src.parent.0]
			};
			if is_root {
				// Bump the trailing number to the smallest free `base{n}`
				// inside the node's own namespace.
				let (ns, leaf) = split_namespace(&node.name);
				let trimmed = leaf.trim_end_matches(|c: char| c.is_ascii_digit());
				let (base, start) = if trimmed.len() == leaf.len() {
					(leaf.to_owned(), 1usize)
				} else {
					(
						trimmed.to_owned(),
						leaf[trimmed.len()..].parse().unwrap_or(1) + 1,
					)
				};
				for n in start.. {
					let candidate = join_namespace(ns, &format!("{base}{n}"));
					if !taken.contains(&candidate) {
						node.name = candidate;
						break;
					}
				}
				taken.insert(node.name.clone());
				roots.push(self.scene.nodes.len());
			}
			self.scene.nodes.push(node);
		}
		// Imported roots take their authored local transforms as rest pose;
		// existing nodes keep theirs (finalize rewrites the whole list).
		let preserved_rest = self.animation.rest_node_transforms.clone();
		self.animation.finalize(&self.scene);
		let keep = preserved_rest
			.len()
			.min(self.animation.rest_node_transforms.len());
		self.animation.rest_node_transforms[..keep].clone_from_slice(&preserved_rest[..keep]);
		self.animation.reset_eval_cache();
		self.geometry.take();
		roots
	}

	/// Export the full live scene (groups, meshes, materials, skeletons, skins,
	/// and animations) to a standards-compliant `.usda`, `.usd`, or `.usdz` file.
	///
	/// # Errors
	///
	/// Returns an error on non-finite scene data or filesystem failure.
	#[cfg(feature = "viewer")]
	pub fn export_usd(&self, path: impl AsRef<Path>) -> Result<()> {
		let extras = self.export_material_extras();
		let readback_cache = self.materialize_export_images();
		super::super::export_usd_file(
			path.as_ref(),
			&self.scene,
			&self.animation,
			None,
			Some(&|handle| self.export_image(handle, &readback_cache)),
			Some(&extras),
		)
	}

	/// Export the selected scene node(s) (plus descendants, promoted skeletons,
	/// referenced meshes/materials, skins, and animations) to a `.usda`, `.usd`,
	/// or `.usdz` file.
	///
	/// # Errors
	///
	/// Returns an error if `selected_nodes` contains no valid nodes or on export failure.
	#[cfg(feature = "viewer")]
	pub fn export_usd_selection(
		&self,
		path: impl AsRef<Path>,
		selected_nodes: &[usize],
	) -> Result<()> {
		let extras = self.export_material_extras();
		let readback_cache = self.materialize_export_images();
		super::super::export_usd_file(
			path.as_ref(),
			&self.scene,
			&self.animation,
			Some(selected_nodes),
			Some(&|handle| self.export_image(handle, &readback_cache)),
			Some(&extras),
		)
	}

	/// On-demand GPU→CPU readback of mip-0 pixels for USD export only, so normal
	/// viewing/editing retains zero duplicate CPU RGBA8 texture memory.
	#[cfg(feature = "viewer")]
	fn materialize_export_images(&self) -> std::collections::HashMap<usize, (u32, u32, Vec<u8>)> {
		let mut out = std::collections::HashMap::new();
		for (idx, image) in self.images.iter().enumerate() {
			if image.decoded.is_some() {
				continue;
			}
			let Some(native) = image.srgb.as_ref().or(image.linear.as_ref()) else {
				continue;
			};
			if let Ok(rgba) = self.runtime.readback_native_rgba_level_zero(native) {
				out.insert(idx, (native.width(), native.height(), rgba));
			}
		}
		out
	}

	/// Resolve a material `TextureHandle` to its decoded or on-demand GPU
	/// readback pixels for USD export packing (`handle.0 - 1` is the image index).
	#[cfg(feature = "viewer")]
	fn export_image<'a>(
		&'a self,
		handle: u64,
		readback_cache: &'a std::collections::HashMap<usize, (u32, u32, Vec<u8>)>,
	) -> Option<super::super::ExportImage<'a>> {
		let idx = usize::try_from(handle).ok()?.checked_sub(1)?;
		if let Some(image) = self.images.get(idx).and_then(|img| img.decoded.as_ref()) {
			return Some(super::super::ExportImage {
				width: image.width,
				height: image.height,
				rgba: &image.rgba,
			});
		}
		let (width, height, rgba) = readback_cache.get(&idx)?;
		Some(super::super::ExportImage {
			width: *width,
			height: *height,
			rgba,
		})
	}

	/// Collect renderer-side `GlbMaterial` state for the lossless `oa:`
	/// attribute block (`MaterialExtras` indexed by `MaterialId.0 - 1`).
	#[cfg(feature = "viewer")]
	fn export_material_extras(&self) -> Vec<super::super::MaterialExtras> {
		self
			.materials
			.iter()
			.enumerate()
			.map(|(i, m)| super::super::MaterialExtras {
				flip_normal_y: m.flip_normal_y,
				// The editable `SurfaceMaterial` copy wins: it carries viewer
				// two-sided edits; `GlbMaterial` only mirrors authored input.
				double_sided: self
					.scene
					.materials
					.iter()
					.find(|entry| entry.id == MaterialId(i as u64 + 1))
					.and_then(|entry| match &entry.data {
						Material::Surface(surface) => Some(surface.double_sided),
						_ => None,
					})
					.unwrap_or(m.double_sided),
				occlusion_strength: m.occlusion_strength,
				authored_volume: m.authored_volume,
				coat_normal_scale: m.coat_normal_scale,
				uv1_mask: m.uv1_mask,
				mip_filters: m.mip_filters.map(|f| f as u8),
				maps: m.maps.map(|o| o.and_then(|i| u32::try_from(i).ok())),
			})
			.collect()
	}

	/// Whether the asset has lighting maps for the rendered preview.
	pub const fn has_lighting_maps(&self) -> bool {
		self.inspection.lighting_maps
	}

	/// Whether a material sampler uses the glTF linear level-zero fallback.
	pub const fn uses_linear_minification_fallback(&self) -> bool {
		self.inspection.linear_minification
	}
}

/// Load one self-contained static GLB scene from a file, without GPU work.
///
/// # Errors
///
/// Returns an I/O error or one of the errors from [`decode_glb`].
pub fn load_glb(path: impl AsRef<Path>) -> Result<SceneAsset> {
	let path = path.as_ref();
	decode_glb(&read_bounded(path)?)
}

/// Load a static `.gltf` JSON document, resolving `data:` URIs and plain
/// relative file URIs against the document's directory. Absolute paths, URI
/// schemes and `..` escapes are rejected; the canonicalized resource must
/// stay inside the document directory.
///
/// # Errors
///
/// Returns an I/O error or one of the errors from [`decode_gltf`].
pub fn load_gltf(path: impl AsRef<Path>) -> Result<SceneAsset> {
	let path = path.as_ref();
	let bytes = read_bounded(path)?;
	let document = read_gltf_document(&bytes)?;
	let base = path.parent().unwrap_or_else(|| Path::new("."));
	let root = base
		.canonicalize()
		.map_err(|error| Error::io("glTF directory resolve", error))?;
	let resolved = document.resolve_resources(|uri| resource_bytes(&root, uri))?;
	finish(document, resolved)
}

/// Decode the default scene (or first scene if unspecified) of a static GLB.
/// Admits indexed triangles, FP32 geometry and embedded PNG/JPEG images.
///
/// # Errors
///
/// Rejects malformed or out-of-profile content, external resources and assets
/// exceeding the fixed geometry, hierarchy, file or decoded image budgets.
pub fn decode_glb(bytes: &[u8]) -> Result<SceneAsset> {
	let (document, buffers) = read_glb_document(bytes)?;
	finish(
		document,
		ResolvedResources {
			buffers,
			images: Vec::new(),
		},
	)
}

/// Decode a standalone `.gltf` JSON document from bytes. Only `data:` URIs
/// resolve; external file URIs require [`load_gltf`].
///
/// # Errors
///
/// Rejects malformed or out-of-profile content, non-`data:` URIs and assets
/// exceeding the fixed geometry, hierarchy or decoded image budgets.
pub fn decode_gltf(bytes: &[u8]) -> Result<SceneAsset> {
	let document = read_gltf_document(bytes)?;
	let resolved = document.resolve_resources(|uri| {
		wire::data_uri_bytes(uri)?.ok_or_else(|| invalid("external resource URIs require load_gltf"))
	})?;
	finish(document, resolved)
}

fn finish(document: Document, resolved: ResolvedResources) -> Result<SceneAsset> {
	let buffers = &resolved.buffers;
	let selected = document
		.scenes
		.get(document.scene.unwrap_or_default())
		.ok_or_else(|| invalid("default scene is missing"))?;
	if document.nodes.len() > OA_MAX_NODES
		|| document.meshes.len() > OA_MAX_PRIMITIVES
		|| document.materials.len() > OA_MAX_MATERIALS
		|| document.images.len() > OA_MAX_IMAGES
	{
		return Err(exhausted("asset object budget exceeded"));
	}
	if document
		.nodes
		.iter()
		.map(|node| &node.name)
		.chain(document.meshes.iter().map(|mesh| &mesh.name))
		.chain(document.materials.iter().map(|material| &material.name))
		.flatten()
		.any(|name| name.len() > OA_MAX_NAME_BYTES)
	{
		return Err(exhausted("scene name budget exceeded"));
	}
	document.validate_views(buffers)?;
	document.validate_static_skins()?;
	document.validate_textures()?;
	let (parents, locals) = node_hierarchy(&document)?;
	let mut scene = Scene::default();
	let mut materials = Vec::with_capacity(document.materials.len());
	let mut image_usage = vec![ImageUsage::default(); document.images.len()];
	let mut next_image_index = document.images.len();
	let mut pending_bakes = Vec::new();
	let mut material_uv_sets = Vec::with_capacity(document.materials.len());
	let mut inspection = GlbInspection::default();
	for (index, material) in document.materials.iter().enumerate() {
		let extensions = material.extensions.as_ref();
		let spec_gloss = extensions.and_then(|e| e.pbr_specular_glossiness.as_ref());
		let pbr = material.pbr_metallic_roughness.as_ref();
		let (factor, metalness, roughness, slot0_binding, slot1_binding, sg_bake_needed) = if let Some(
			sg,
		) =
			spec_gloss
		{
			let diffuse_factor = sg.diffuse_factor.unwrap_or([1.0; 4]);
			let specular_factor = sg.specular_factor.unwrap_or([1.0; 3]);
			let glossiness_factor = sg.glossiness_factor.unwrap_or(1.0);
			if diffuse_factor
				.into_iter()
				.chain(specular_factor)
				.chain([glossiness_factor])
				.any(|value| !(0.0..=1.0).contains(&value))
			{
				return Err(invalid("material factors must be in [0, 1]"));
			}
			let diff_tex = sg.diffuse_texture.as_ref();
			let sg_tex = sg.specular_glossiness_texture.as_ref();
			let needs_bake = sg_tex.is_some()
				|| (diff_tex.is_some() && perceived_brightness(specular_factor) >= DIELECTRIC_SPECULAR);
			if needs_bake {
				if let (Some(d), Some(s)) = (diff_tex, sg_tex)
					&& d.tex_coord != s.tex_coord
				{
					return Err(invalid(
						"KHR_materials_pbrSpecularGlossiness diffuseTexture and specularGlossinessTexture must share a UV set",
					));
				}
				(
					[1.0; 4],
					1.0,
					1.0,
					diff_tex.or(sg_tex),
					sg_tex.or(diff_tex),
					Some((diffuse_factor, specular_factor, glossiness_factor)),
				)
			} else {
				let (base_rgb, metalness, roughness) = spec_gloss_to_metal_rough(
					[diffuse_factor[0], diffuse_factor[1], diffuse_factor[2]],
					specular_factor,
					glossiness_factor,
				);
				(
					[base_rgb[0], base_rgb[1], base_rgb[2], diffuse_factor[3]],
					metalness,
					roughness,
					diff_tex,
					None,
					None,
				)
			}
		} else {
			let factor = pbr.and_then(|m| m.base_color_factor).unwrap_or([1.0; 4]);
			let metalness = pbr.and_then(|m| m.metallic_factor).unwrap_or(1.0);
			let roughness = pbr.and_then(|m| m.roughness_factor).unwrap_or(1.0);
			if factor
				.into_iter()
				.chain([metalness, roughness])
				.any(|value| !(0.0..=1.0).contains(&value))
			{
				return Err(invalid("material factors must be in [0, 1]"));
			}
			(
				factor,
				metalness,
				roughness,
				pbr.and_then(|m| m.base_color_texture.as_ref()),
				pbr.and_then(|m| m.metallic_roughness_texture.as_ref()),
				None,
			)
		};
		let alpha_mode = match material.alpha_mode.as_deref().unwrap_or("OPAQUE") {
			"OPAQUE" => super::super::AlphaMode::Opaque,
			"MASK" => super::super::AlphaMode::AlphaTest,
			"BLEND" => super::super::AlphaMode::Blend,
			_ => return Err(invalid("unknown material alphaMode")),
		};
		let alpha_cutoff = material.alpha_cutoff.unwrap_or(0.5);
		if !alpha_cutoff.is_finite() || alpha_cutoff < 0.0 {
			return Err(invalid(
				"material alphaCutoff must be finite and nonnegative",
			));
		}

		let emission = material.emissive_factor.unwrap_or([0.0; 3]);
		if emission.iter().any(|value| !(0.0..=1.0).contains(value)) {
			return Err(invalid("emissive factors must be in [0, 1]"));
		}
		let clearcoat = extensions.and_then(|e| e.clearcoat.as_ref());
		let coat_weight = clearcoat.and_then(|c| c.clearcoat_factor).unwrap_or(0.0);
		let coat_roughness = clearcoat
			.and_then(|c| c.clearcoat_roughness_factor)
			.unwrap_or(0.0);
		if !(0.0..=1.0).contains(&coat_weight) || !(0.0..=1.0).contains(&coat_roughness) {
			return Err(invalid("invalid clearcoat factor or roughness"));
		}
		let coat_texture = clearcoat.and_then(|c| c.clearcoat_texture.as_ref());
		let coat_roughness_texture = clearcoat.and_then(|c| c.clearcoat_roughness_texture.as_ref());
		let coat_normal_texture = clearcoat.and_then(|c| c.clearcoat_normal_texture.as_ref());
		let coat_normal_scale = coat_normal_texture.and_then(|b| b.scale).unwrap_or(1.0);
		if !coat_normal_scale.is_finite() {
			return Err(invalid("coat normal texture scale must be finite"));
		}
		let volume = extensions.and_then(|e| e.volume.as_ref());
		let thickness_texture = volume.and_then(|v| v.thickness_texture.as_ref());
		let thickness = volume.and_then(|v| v.thickness_factor).unwrap_or(0.0);
		let attenuation_distance = volume.and_then(|v| v.attenuation_distance);
		let attenuation_color = volume.and_then(|v| v.attenuation_color).unwrap_or([1.0; 3]);
		if !thickness.is_finite()
			|| thickness < 0.0
			|| attenuation_distance.is_some_and(|d| !d.is_finite() || d <= 0.0)
			|| attenuation_color.iter().any(|c| !(0.0..=1.0).contains(c))
		{
			return Err(invalid("invalid volume thickness or attenuation"));
		}
		let transmission = extensions.and_then(|e| e.transmission.as_ref());
		let transmission_factor = transmission
			.and_then(|t| t.transmission_factor)
			.unwrap_or(0.0);
		let transmission_texture = transmission.and_then(|t| t.transmission_texture.as_ref());
		let ior = extensions
			.and_then(|e| e.ior.as_ref())
			.and_then(|e| e.ior)
			.unwrap_or(1.5);
		if !(0.0..=1.0).contains(&transmission_factor) || !ior.is_finite() || (ior != 0.0 && ior < 1.0)
		{
			return Err(invalid("invalid material transmission factor or IOR"));
		}
		// glTF uses zero as the legacy perfect-Fresnel sentinel.
		let ior = if ior == 0.0 { f32::MAX } else { ior };
		let unlit = extensions.is_some_and(|e| e.unlit.is_some());
		let emissive_strength = extensions
			.and_then(|e| e.emissive_strength.as_ref())
			.map_or(1.0, |e| e.emissive_strength);
		if !emissive_strength.is_finite() || emissive_strength < 0.0 {
			return Err(invalid("emissive strength must be finite and nonnegative"));
		}
		// KHR_texture_transform is per-binding, but SurfaceMaterial carries one
		// shared UV transform; reject materials that need per-map variants.
		let mut uv_transform = None;
		let bindings = [
			slot0_binding.map(|b| (b.tex_coord, &b.extensions)),
			slot1_binding.map(|b| (b.tex_coord, &b.extensions)),
			material
				.normal_texture
				.as_ref()
				.map(|b| (b.tex_coord, &b.extensions)),
			material
				.occlusion_texture
				.as_ref()
				.map(|b| (b.tex_coord, &b.extensions)),
			material
				.emissive_texture
				.as_ref()
				.map(|b| (b.tex_coord, &b.extensions)),
			transmission_texture.map(|b| (b.tex_coord, &b.extensions)),
			coat_texture.map(|b| (b.tex_coord, &b.extensions)),
			coat_roughness_texture.map(|b| (b.tex_coord, &b.extensions)),
			coat_normal_texture.map(|b| (b.tex_coord, &b.extensions)),
			thickness_texture.map(|b| (b.tex_coord, &b.extensions)),
		];
		let mut uv_sets = Vec::new();
		for (set, extensions) in bindings.into_iter().flatten() {
			if !uv_sets.contains(&set) {
				uv_sets.push(set);
			}
			let Some(next) = extensions
				.as_ref()
				.and_then(|e| e.texture_transform.as_ref())
			else {
				continue;
			};
			if next.tex_coord.is_some_and(|coord| coord != 0) {
				return Err(invalid("KHR_texture_transform requires TEXCOORD_0"));
			}
			if let Some(first) = uv_transform {
				if first != next {
					return Err(invalid(
						"differing KHR_texture_transforms need per-map UV transforms",
					));
				}
			} else {
				uv_transform = Some(next);
			}
		}
		let secondary_uv_set = uv_sets.get(1).copied();
		let mut uv1_mask = 0_u32;
		for (slot, binding) in bindings.iter().enumerate() {
			if let Some((set, _)) = binding
				&& Some(*set) == secondary_uv_set
			{
				uv1_mask |= 1_u32 << (16 + slot);
			}
		}
		let (uv_scale, uv_offset, uv_rotation) =
			uv_transform.map_or(([1.0; 2], [0.0; 2], 0.0), |transform| {
				(
					transform.scale.unwrap_or([1.0; 2]),
					transform.offset.unwrap_or([0.0; 2]),
					transform.rotation.unwrap_or(0.0),
				)
			});
		if uv_scale
			.into_iter()
			.chain(uv_offset)
			.chain([uv_rotation])
			.any(|value| !value.is_finite())
		{
			return Err(invalid("KHR_texture_transform values must be finite"));
		}
		let mut mip_filters = [MaterialMipFilter::Base; 10];
		let (base_color_texture, orm) =
			if let (Some(sg), Some((diffuse_factor, specular_factor, glossiness_factor))) =
				(spec_gloss, sg_bake_needed)
			{
				let src_diffuse = sg
					.diffuse_texture
					.as_ref()
					.map(|b| document.base_color_image(b))
					.transpose()?;
				let src_sg = sg
					.specular_glossiness_texture
					.as_ref()
					.map(|b| document.base_color_image(b))
					.transpose()?;
				if let Some((img, _)) = src_diffuse {
					image_usage[img].host_decode = true;
				}
				if let Some((img, _)) = src_sg {
					image_usage[img].host_decode = true;
				}
				let bc_index = next_image_index;
				let orm_index = next_image_index + 1;
				next_image_index += 2;
				let bc_mip = src_diffuse
					.or(src_sg)
					.map_or(MaterialMipFilter::Base, |(_, f)| f);
				let orm_mip = src_sg
					.or(src_diffuse)
					.map_or(MaterialMipFilter::Base, |(_, f)| f);
				mip_filters[0] = bc_mip;
				mip_filters[1] = orm_mip;
				pending_bakes.push(PendingSpecGlossBake {
					base_color_index: bc_index,
					orm_index,
					base_color_mips: bc_mip != MaterialMipFilter::Base,
					orm_mips: orm_mip != MaterialMipFilter::Base,
					diffuse_image: src_diffuse.map(|(i, _)| i),
					sg_image: src_sg.map(|(i, _)| i),
					diffuse_factor,
					specular_factor,
					glossiness_factor,
				});
				(Some(bc_index), Some(orm_index))
			} else {
				let mut mark_pbr =
					|binding: Option<(usize, MaterialMipFilter)>, srgb: bool, slot: usize| {
						binding.map(|(image, mip_filter)| {
							if srgb {
								image_usage[image].srgb = true;
								image_usage[image].srgb_mips |= mip_filter != MaterialMipFilter::Base;
							} else {
								image_usage[image].linear = true;
								image_usage[image].linear_mips |= mip_filter != MaterialMipFilter::Base;
							}
							mip_filters[slot] = mip_filter;
							image
						})
					};
				let base_color_texture = mark_pbr(
					slot0_binding
						.map(|binding| document.base_color_image(binding))
						.transpose()?,
					true,
					0,
				);
				let orm = mark_pbr(
					slot1_binding
						.map(|binding| document.base_color_image(binding))
						.transpose()?,
					false,
					1,
				);
				(base_color_texture, orm)
			};
		let mut mark = |binding: Option<(usize, MaterialMipFilter)>, srgb: bool, slot: usize| {
			binding.map(|(image, mip_filter)| {
				if srgb {
					image_usage[image].srgb = true;
					image_usage[image].srgb_mips |= mip_filter != MaterialMipFilter::Base;
				} else {
					image_usage[image].linear = true;
					image_usage[image].linear_mips |= mip_filter != MaterialMipFilter::Base;
				}
				mip_filters[slot] = mip_filter;
				image
			})
		};
		let normal = mark(
			material
				.normal_texture
				.as_ref()
				.map(|binding| document.texture_image(binding.index))
				.transpose()?,
			false,
			2,
		);
		let normal_scale = material
			.normal_texture
			.as_ref()
			.and_then(|binding| binding.scale)
			.unwrap_or(1.0);
		if !normal_scale.is_finite() {
			return Err(invalid("normal texture scale must be finite"));
		}
		let occlusion = mark(
			material
				.occlusion_texture
				.as_ref()
				.map(|binding| document.texture_image(binding.index))
				.transpose()?,
			false,
			3,
		);
		let occlusion_strength = material
			.occlusion_texture
			.as_ref()
			.and_then(|binding| binding.strength)
			.unwrap_or(1.0);
		if !(0.0..=1.0).contains(&occlusion_strength) {
			return Err(invalid("occlusion texture strength must be in [0, 1]"));
		}
		let emission_map = mark(
			material
				.emissive_texture
				.as_ref()
				.map(|binding| document.base_color_image(binding))
				.transpose()?,
			true,
			4,
		);
		let transmission_map = mark(
			transmission_texture
				.map(|b| document.base_color_image(b))
				.transpose()?,
			false,
			5,
		);
		let coat_map = mark(
			coat_texture
				.map(|b| document.base_color_image(b))
				.transpose()?,
			false,
			6,
		);
		let coat_roughness_map = mark(
			coat_roughness_texture
				.map(|b| document.base_color_image(b))
				.transpose()?,
			false,
			7,
		);
		let coat_normal_map = mark(
			coat_normal_texture
				.map(|b| document.texture_image(b.index))
				.transpose()?,
			false,
			8,
		);
		let thickness_map = mark(
			thickness_texture
				.map(|b| document.base_color_image(b))
				.transpose()?,
			false,
			9,
		);
		let maps = [
			orm,
			normal,
			occlusion,
			emission_map,
			transmission_map,
			coat_map,
			coat_roughness_map,
			coat_normal_map,
			thickness_map,
		];
		let lighting_maps = maps.iter().any(Option::is_some);
		inspection.lighting_maps |= lighting_maps;
		material_uv_sets.push(uv_sets);
		scene.materials.push(SceneMaterial {
			id: MaterialId(resource_id(index)),
			name: material
				.name
				.clone()
				.unwrap_or_else(|| format!("Material {index}")),
			data: Material::Surface(SurfaceMaterial {
				base_color: [factor[0], factor[1], factor[2]],
				base_color_texture: base_color_texture.map(|image| TextureHandle(resource_id(image))),
				metalness,
				roughness,
				orm_texture: orm.map(|image| TextureHandle(resource_id(image))),
				occlusion_texture: occlusion.map(|image| TextureHandle(resource_id(image))),
				normal_texture: normal.map(|image| TextureHandle(resource_id(image))),
				transmission_texture: transmission_map.map(|image| TextureHandle(resource_id(image))),
				thickness_texture: thickness_map.map(|image| TextureHandle(resource_id(image))),
				emission_texture: emission_map.map(|image| TextureHandle(resource_id(image))),
				coat_weight_texture: coat_map.map(|image| TextureHandle(resource_id(image))),
				coat_roughness_texture: coat_roughness_map.map(|image| TextureHandle(resource_id(image))),
				coat_normal_texture: coat_normal_map.map(|image| TextureHandle(resource_id(image))),
				normal_scale,
				specular_ior: ior,
				transmission_weight: transmission_factor,
				transmission_thickness: thickness,
				transmission_color: attenuation_color,
				transmission_depth: attenuation_distance.unwrap_or(0.0),
				coat_weight,
				coat_roughness,
				emission_color: emission,
				emission_scale: if emission == [0.0; 3] {
					0.0
				} else {
					emissive_strength
				},
				opacity: if alpha_mode == super::super::AlphaMode::AlphaTest && alpha_cutoff > 1.0 {
					0.0
				} else {
					factor[3]
				},
				alpha_mode,
				alpha_cutoff: alpha_cutoff.min(1.0),
				unlit,
				double_sided: material.double_sided,
				uv_scale,
				uv_offset,
				uv_rotation,
				..SurfaceMaterial::default()
			}),
		});
		materials.push(GlbMaterial {
			flip_normal_y: false,
			double_sided: material.double_sided,
			maps,
			mip_filters,
			occlusion_strength,
			authored_volume: thickness > 0.0,
			coat_normal_scale,
			uv1_mask,
		});
	}

	let mut skinned_meshes = std::collections::HashSet::new();
	for node in &document.nodes {
		if node.skin.is_some()
			&& let Some(mesh_idx) = node.mesh
		{
			skinned_meshes.insert(mesh_idx);
		}
	}
	let mut geometry = GeometryBudget::default();
	let mut mesh_ranges = Vec::with_capacity(document.meshes.len());
	let mut mesh_materials = Vec::new();
	let mut mesh_shading = Vec::new();
	let mut mesh_skin_influences: Vec<Option<Vec<SkinInfluence>>> = Vec::new();
	for (index, mesh) in document.meshes.iter().enumerate() {
		let is_skinned = skinned_meshes.contains(&index);
		let start = scene.meshes.len();
		if mesh.primitives.is_empty() || mesh.primitives.len() > OA_MAX_PRIMITIVES - start {
			return Err(invalid("missing primitives or primitive budget exceeded"));
		}
		if mesh.weights.iter().any(|w| !w.is_finite()) {
			return Err(invalid("mesh morph weights must be finite"));
		}
		let target_count = mesh.primitives[0].targets.len();
		if mesh
			.primitives
			.iter()
			.any(|p| p.targets.len() != target_count)
			|| (!mesh.weights.is_empty() && mesh.weights.len() != target_count)
		{
			return Err(invalid("mesh morph target count and weights must match"));
		}
		for (primitive_index, primitive) in mesh.primitives.iter().enumerate() {
			let material = primitive
				.material
				.map(|index| {
					scene
						.materials
						.get(index)
						.ok_or_else(|| invalid("primitive material is missing"))
				})
				.transpose()?;
			if primitive.is_line_list() {
				inspection.omitted_lines += 1;
				continue;
			}
			let uv_sets = primitive
				.material
				.map_or(&[][..], |index| &material_uv_sets[index]);
			let (data, shading) =
				document.mesh_primitive(primitive, buffers, uv_sets, &mesh.weights, &mut geometry)?;
			let influences = if is_skinned {
				document.read_primitive_skin_influences(primitive, data.vertices.len(), buffers)?
			} else {
				None
			};
			mesh_shading.push(shading);
			mesh_skin_influences.push(influences);
			let name = mesh.name.clone().unwrap_or_else(|| format!("Mesh {index}"));
			scene.meshes.push(SceneMesh {
				id: SceneMeshId(resource_id(scene.meshes.len())),
				name: format!("{name} / {primitive_index}"),
				data,
			});
			mesh_materials.push(material.map(|entry| entry.id));
		}
		mesh_ranges.push(start..scene.meshes.len());
	}

	let mut roots = std::collections::HashSet::new();
	for scene in &document.scenes {
		roots.clear();
		for &index in &scene.nodes {
			let parent = parents
				.get(index)
				.ok_or_else(|| invalid("scene root is missing"))?;
			if parent.is_some() {
				return Err(invalid("scene root already has a parent"));
			}
			if !roots.insert(index) {
				return Err(invalid("scene lists a root twice"));
			}
		}
	}
	let mut stack: Vec<_> = selected
		.nodes
		.iter()
		.rev()
		.map(|&index| (index, Mat4::identity()))
		.collect();
	let mut instances = GeometryBudget::default();
	let mut draw_count = 0;
	let mut gltf_node_to_scene_node: std::collections::HashMap<usize, usize> =
		std::collections::HashMap::with_capacity(document.nodes.len());
	let mut gltf_node_worlds: Vec<Mat4> = vec![Mat4::identity(); document.nodes.len()];
	let mut pending_skinned_draws: Vec<(usize, usize, usize)> = Vec::new();
	while let Some((index, parent_world)) = stack.pop() {
		let source = &document.nodes[index];
		let local = locals[index];
		let world = local.get_matrix() * parent_world;
		if !world.is_finite() || world.try_normal_matrix(INVERSE_TOLERANCE).is_none() {
			return Err(invalid("singular or nonfinite world transform"));
		}
		gltf_node_worlds[index] = world;
		let id = SceneNodeId(resource_id(index));
		let scene_node_idx = scene.nodes.len();
		gltf_node_to_scene_node.insert(index, scene_node_idx);
		scene.nodes.push(SceneNode {
			id,
			name: source
				.name
				.clone()
				.unwrap_or_else(|| format!("Node {index}")),
			parent: parents[index].map_or(SceneNodeId(0), |value| SceneNodeId(resource_id(value))),
			mesh: SceneMeshId(0),
			material: None,
			local_transform: local,
			visible: !source.is_hidden_zero_scale(),
		});
		if let Some(mesh_index) = source.mesh {
			let range = if !source.weights.is_empty()
				&& source.weights != document.meshes[mesh_index].weights
			{
				let mesh_def = &document.meshes[mesh_index];
				let start = scene.meshes.len();
				if mesh_def.primitives.len() > OA_MAX_PRIMITIVES - start {
					return Err(exhausted("primitive budget exceeded"));
				}
				let base_name = mesh_def
					.name
					.clone()
					.unwrap_or_else(|| format!("Mesh {mesh_index}"));
				for (primitive_index, primitive) in mesh_def.primitives.iter().enumerate() {
					if primitive.is_line_list() {
						continue;
					}
					let material = primitive
						.material
						.map(|mat_idx| scene.materials[mat_idx].id);
					let uv_sets = primitive
						.material
						.map_or(&[][..], |mat_idx| &material_uv_sets[mat_idx]);
					let (data, shading) =
						document.mesh_primitive(primitive, buffers, uv_sets, &source.weights, &mut geometry)?;
					let influences = if source.skin.is_some() {
						document.read_primitive_skin_influences(primitive, data.vertices.len(), buffers)?
					} else {
						None
					};
					mesh_shading.push(shading);
					mesh_skin_influences.push(influences);
					scene.meshes.push(SceneMesh {
						id: SceneMeshId(resource_id(scene.meshes.len())),
						name: format!("{base_name} / {primitive_index}"),
						data,
					});
					mesh_materials.push(material);
				}
				start..scene.meshes.len()
			} else {
				mesh_ranges[mesh_index].clone()
			};
			for primitive in range {
				let mesh = &scene.meshes[primitive];
				instances.charge(mesh.data.vertices.len(), mesh.data.indices.len())?;
				if draw_count >= OA_MAX_PRIMITIVES {
					return Err(exhausted("primitive instance budget exceeded"));
				}
				if mesh
					.data
					.vertices
					.iter()
					.any(|v| !world.transform_point(v.position).is_finite())
				{
					return Err(invalid("world-space vertex is nonfinite"));
				}
				let draw_node_idx = scene.nodes.len();
				scene.nodes.push(SceneNode {
					id: SceneNodeId(resource_id(document.nodes.len() + draw_count)),
					name: mesh.name.clone(),
					parent: id,
					mesh: mesh.id,
					material: mesh_materials[primitive],
					local_transform: Transform::new(),
					visible: true,
				});
				if let Some(skin_idx) = source.skin {
					pending_skinned_draws.push((primitive, draw_node_idx, skin_idx));
				}
				draw_count += 1;
			}
		}
		stack.extend(source.children.iter().rev().map(|&child| (child, world)));
	}

	// glTF `cameras` and `KHR_lights_punctual` populate the same authored
	// camera/light surface the USD evaluator feeds.
	let punctual_lights = document
		.extensions
		.as_ref()
		.and_then(|ext| ext.lights_punctual.as_ref())
		.map(|p| &p.lights[..])
		.unwrap_or(&[]);
	for (index, source) in document.nodes.iter().enumerate() {
		let Some(&scene_node_idx) = gltf_node_to_scene_node.get(&index) else {
			continue;
		};
		let node_id = scene.nodes[scene_node_idx].id;
		let node_name = scene.nodes[scene_node_idx].name.clone();
		if let Some(camera_index) = source.camera {
			let camera = document
				.cameras
				.get(camera_index)
				.ok_or_else(|| invalid("glTF node camera index out of range"))?;
			scene.cameras.push(gltf_camera(
				camera,
				node_id,
				camera.name.clone().unwrap_or(node_name.clone()),
			)?);
		}
		if let Some(light_ref) = source
			.extensions
			.as_ref()
			.and_then(|ext| ext.lights_punctual.as_ref())
		{
			let light = punctual_lights
				.get(light_ref.light)
				.ok_or_else(|| invalid("KHR_lights_punctual light index out of range"))?;
			// `directional` → Distant (lux); `point`/`spot` → Point/Spot
			// (KHR punctual intensity is candela — the same unit the
			// records carry). `range` is the influence falloff window.
			let name = light.name.clone().unwrap_or(node_name);
			let color = light.color.unwrap_or([1.0; 3]);
			match light.kind.as_str() {
				"directional" => scene.lights.push(SceneLight::Distant {
					node: node_id,
					name,
					color,
					intensity: light.intensity.unwrap_or(1.0),
				}),
				"point" => scene.lights.push(SceneLight::Point {
					node: node_id,
					name,
					color,
					intensity: light.intensity.unwrap_or(1.0),
					radius: light.range.unwrap_or(0.0),
				}),
				"spot" => {
					let (inner, outer) = light
						.spot
						.as_ref()
						.map(|s| {
							(
								s.inner_cone_angle.unwrap_or(0.0),
								s.outer_cone_angle.unwrap_or(std::f32::consts::FRAC_PI_4),
							)
						})
						.unwrap_or((0.0, std::f32::consts::FRAC_PI_4));
					scene.lights.push(SceneLight::Spot {
						node: node_id,
						name,
						color,
						intensity: light.intensity.unwrap_or(1.0),
						radius: light.range.unwrap_or(0.0),
						cone_inner_rad: inner.clamp(0.0, std::f32::consts::FRAC_PI_2),
						cone_outer_rad: outer.clamp(0.0, std::f32::consts::FRAC_PI_2),
					});
				}
				_ => {}
			}
		}
	}

	let animation = build_gltf_animation(
		&document,
		buffers,
		&parents,
		&locals,
		&gltf_node_worlds,
		&gltf_node_to_scene_node,
		&mut scene,
		&mut mesh_shading,
		&mesh_skin_influences,
		&pending_skinned_draws,
	)?;
	if draw_count == 0
		&& !animation.has_skeletons()
		&& scene.cameras.is_empty()
		&& scene.lights.is_empty()
	{
		return Err(invalid("selected scene contains no indexed geometry"));
	}
	validate_scene(&scene)?;
	let mut images =
		document.decode_images(buffers, &resolved.images, &image_usage, &mut inspection)?;
	if !pending_bakes.is_empty() {
		images.resize_with(next_image_index, || None);
		for bake in &pending_bakes {
			let diffuse_img = bake.diffuse_image.and_then(|i| images[i].as_ref());
			let sg_img = bake.sg_image.and_then(|i| images[i].as_ref());
			let (bc, orm) = bake_specular_glossiness(bake, diffuse_img, sg_img);
			images[bake.base_color_index] = Some(bc);
			images[bake.orm_index] = Some(orm);
		}
		for (slot, usage) in images.iter_mut().zip(&image_usage) {
			if !usage.srgb && !usage.linear {
				*slot = None;
			}
		}
	}
	scene.texture_paths = vec![String::new(); next_image_index];
	for (i, image) in document.images.iter().enumerate() {
		if let Some(label) = image.source_label() {
			scene.texture_paths[i] = label.to_owned();
		}
	}
	Ok(SceneAsset::from_parts(
		scene,
		images,
		materials,
		mesh_shading,
		inspection,
		animation,
	))
}

#[allow(clippy::too_many_arguments)]
fn build_gltf_animation(
	document: &Document,
	buffers: &[Vec<u8>],
	parents: &[Option<usize>],
	locals: &[Transform],
	gltf_node_worlds: &[Mat4],
	gltf_node_to_scene_node: &std::collections::HashMap<usize, usize>,
	scene: &mut Scene,
	mesh_shading: &mut [GlbMeshShading],
	mesh_skin_influences: &[Option<Vec<SkinInfluence>>],
	pending_skinned_draws: &[(usize, usize, usize)],
) -> Result<SceneAnimation> {
	let mut animation = SceneAnimation::default();
	let mut skin_remaps: Vec<Vec<u32>> = Vec::with_capacity(document.skins.len());

	for (skin_idx, skin) in document.skins.iter().enumerate() {
		let ibm_list = match skin.inverse_bind_matrices {
			Some(acc_idx) => document.read_mat4_list(acc_idx, buffers)?,
			None => vec![Mat4::identity(); skin.joints.len()],
		};
		let mut gltf_to_joint: std::collections::HashMap<usize, u32> =
			std::collections::HashMap::with_capacity(skin.joints.len());
		for (j, &gltf_node) in skin.joints.iter().enumerate() {
			gltf_to_joint.insert(gltf_node, j as u32);
		}

		let mut raw_joints = Vec::with_capacity(skin.joints.len());
		for (j, &gltf_node) in skin.joints.iter().enumerate() {
			// Walk ancestors until hitting another joint in this skin (handles intermediate empty nodes).
			let mut cur = parents[gltf_node];
			let mut parent_joint = None;
			while let Some(anc) = cur {
				if let Some(&pj) = gltf_to_joint.get(&anc) {
					parent_joint = Some(pj);
					break;
				}
				cur = parents[anc];
			}
			let name = document.nodes[gltf_node]
				.name
				.clone()
				.unwrap_or_else(|| format!("Joint {j}"));
			let rest = locals[gltf_node];
			let inv_bind = ibm_list.get(j).copied().unwrap_or_else(Mat4::identity);
			let bind = inv_bind
				.try_affine_inverse(INVERSE_TOLERANCE)
				.or_else(|| inv_bind.try_inverse(INVERSE_TOLERANCE))
				.unwrap_or(gltf_node_worlds[gltf_node]);
			raw_joints.push(SkeletonJoint {
				name: name.clone(),
				path: name,
				parent: parent_joint,
				depth: 0,
				joint: Joint::from(rest),
				rest_transform: rest,
				bind_transform: bind,
				inverse_bind_matrix: inv_bind,
				bone_length: rest.position().length(),
			});
		}

		let skel_name = skin
			.name
			.clone()
			.unwrap_or_else(|| format!("Skeleton {skin_idx}"));
		let (skeleton, old_to_new) = Skeleton::new(skin_idx as u32, skel_name, raw_joints)?;
		let mut joint_nodes = vec![None; skeleton.joint_count()];
		for (old_j, &gltf_node) in skin.joints.iter().enumerate() {
			let new_j = old_to_new[old_j] as usize;
			joint_nodes[new_j] = gltf_node_to_scene_node.get(&gltf_node).copied();
		}
		let root_node = skin
			.skeleton
			.and_then(|r| gltf_node_to_scene_node.get(&r).copied());
		animation.skeletons.push(SceneSkeleton {
			skeleton,
			root_node,
			joint_nodes,
			joint_display_radii: Vec::new(),
			rest_scale: 1.0,
			joint_bind_frames: Vec::new(),
			active_clip: None,
		});
		skin_remaps.push(old_to_new);
	}

	// Bind skinned meshes with remapped topological joint indices.
	for &(mesh_idx, draw_node_idx, skin_idx) in pending_skinned_draws {
		let Some(Some(raw_influences)) = mesh_skin_influences.get(mesh_idx) else {
			continue;
		};
		let Some(remap) = skin_remaps.get(skin_idx) else {
			continue;
		};
		let remapped_influences: Vec<SkinInfluence> = raw_influences
			.iter()
			.map(|inf| {
				let joints = inf.joints.map(|j| {
					remap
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
		let mesh = &scene.meshes[mesh_idx];
		let bind_positions = mesh.data.vertices.iter().map(|v| v.position).collect();
		let bind_normals = mesh.data.vertices.iter().map(|v| v.normal).collect();
		let bind_tangents = mesh_shading.get(mesh_idx).and_then(|s| s.tangents.clone());
		animation.skins.push(SkinnedMeshBind {
			mesh_index: mesh_idx,
			node_index: draw_node_idx,
			binding: SkinBinding {
				skeleton_index: skin_idx,
				geom_bind_transform: Mat4::identity(),
				influences: remapped_influences,
			},
			bind_positions,
			bind_normals,
			bind_tangents,
		});
	}

	// Decode glTF 2.0 animations into NodeTracks clips.
	for (anim_idx, wire_anim) in document.animations.iter().enumerate() {
		let mut tracks_by_node: std::collections::BTreeMap<usize, TransformTrack> =
			std::collections::BTreeMap::new();
		let mut min_time = f32::INFINITY;
		let mut max_time = f32::NEG_INFINITY;

		for channel in &wire_anim.channels {
			let Some(gltf_node) = channel.target.node else {
				continue;
			};
			let Some(&scene_node_idx) = gltf_node_to_scene_node.get(&gltf_node) else {
				continue;
			};
			let Some(sampler) = wire_anim.samplers.get(channel.sampler) else {
				continue;
			};
			let interpolation = match sampler.interpolation.as_deref().unwrap_or("LINEAR") {
				"STEP" => AnimInterpolation::Step,
				"CUBICSPLINE" => AnimInterpolation::CubicSpline,
				_ => AnimInterpolation::Linear,
			};
			let Ok(times) = document.read_scalar_f32(sampler.input, buffers) else {
				continue;
			};
			if times.is_empty() {
				continue;
			}
			let t0 = times[0];
			let t1 = *times.last().unwrap_or(&t0);
			min_time = min_time.min(t0);
			max_time = max_time.max(t1);

			let track = tracks_by_node
				.entry(scene_node_idx)
				.or_insert_with(|| TransformTrack {
					target_index: scene_node_idx,
					translation: None,
					rotation: None,
					scale: None,
				});
			match channel.target.path.as_str() {
				"translation" => {
					if let Ok(values) = document.read_vec3_list(sampler.output, buffers) {
						let ts = TrackSamples {
							times,
							values,
							interpolation,
						};
						if ts.validate().is_ok() {
							track.translation = Some(ts);
						}
					}
				}
				"rotation" => {
					if let Ok(values) = document.read_quat_list(sampler.output, buffers) {
						let ts = TrackSamples {
							times,
							values,
							interpolation,
						};
						if ts.validate().is_ok() {
							track.rotation = Some(ts);
						}
					}
				}
				"scale" => {
					if let Ok(values) = document.read_vec3_list(sampler.output, buffers) {
						let ts = TrackSamples {
							times,
							values,
							interpolation,
						};
						if ts.validate().is_ok() {
							track.scale = Some(ts);
						}
					}
				}
				_ => {}
			}
		}

		let tracks: Vec<TransformTrack> = tracks_by_node.into_values().collect();
		if tracks.is_empty() {
			continue;
		}
		let fps = 30.0_f32;
		let t_start = if min_time.is_finite() { min_time } else { 0.0 };
		let t_end = if max_time.is_finite() {
			max_time.max(t_start)
		} else {
			t_start
		};
		let start_frame = (t_start * fps).round() as i32;
		let end_frame = (t_end * fps).round().max(start_frame as f32) as i32;
		let name = wire_anim
			.name
			.clone()
			.filter(|s| !s.trim().is_empty())
			.unwrap_or_else(|| format!("Animation {}", anim_idx + 1));
		animation.clips.push(AnimationClip {
			name,
			frames_per_second: fps,
			start_frame,
			end_frame,
			duration_seconds: (t_end - t_start).max(0.0),
			data: AnimationClipData::NodeTracks(tracks),
		});
	}

	animation.bind_default_skeleton_clips();
	animation.finalize(scene);
	Ok(animation)
}

fn node_hierarchy(document: &Document) -> Result<(Vec<Option<usize>>, Vec<Transform>)> {
	let mut parents = vec![None; document.nodes.len()];
	let mut locals = Vec::with_capacity(document.nodes.len());
	for (index, node) in document.nodes.iter().enumerate() {
		if node.mesh.is_some_and(|mesh| mesh >= document.meshes.len()) {
			return Err(invalid("node references a missing mesh"));
		}
		if !node.weights.is_empty() {
			let Some(mesh_index) = node.mesh else {
				return Err(invalid("node morph weights require a mesh"));
			};
			let target_count = document.meshes[mesh_index]
				.primitives
				.first()
				.map_or(0, |p| p.targets.len());
			if node.weights.len() != target_count || node.weights.iter().any(|w| !w.is_finite()) {
				return Err(invalid(
					"node morph weights must be finite and match mesh morph targets",
				));
			}
		}
		for &child in &node.children {
			let parent = parents
				.get_mut(child)
				.ok_or_else(|| invalid("node child is missing"))?;
			if parent.replace(index).is_some() {
				return Err(invalid("node has multiple parent references"));
			}
		}
		locals.push(node.transform()?);
	}
	for &parent in &parents {
		let mut next = parent;
		for _ in 1..OA_MAX_DEPTH {
			let Some(index) = next else { break };
			next = parents[index];
		}
		if next.is_some() {
			return Err(invalid(
				"node hierarchy contains a cycle or exceeds the depth limit",
			));
		}
	}
	Ok((parents, locals))
}

#[derive(Default)]
struct GeometryBudget {
	vertices: usize,
	indices: usize,
}

impl GeometryBudget {
	fn charge(&mut self, vertices: usize, indices: usize) -> Result<()> {
		if vertices > OA_MAX_VERTICES - self.vertices || indices > OA_MAX_INDICES - self.indices {
			return Err(exhausted(&format!(
				"geometry budget exceeded: adding {vertices} vertices and {indices} indices to {} vertices and {} indices (limits {OA_MAX_VERTICES} and {OA_MAX_INDICES})",
				self.vertices, self.indices
			)));
		}
		self.vertices += vertices;
		self.indices += indices;
		Ok(())
	}
}

fn resource_id(index: usize) -> u64 {
	// All source tables and expanded draws are bounded far below u64::MAX.
	index as u64 + 1
}

/// glTF camera → [`SceneCamera`], anchored to its node's transform
/// (glTF cameras look down local −Z, the same convention as UsdGeom).
/// glTF's `yfov` maps to the mm lens convention: a fixed 24 mm sensor
/// height with `aspectRatio` giving the gate width (full-frame 3:2 when
/// the file leaves the aspect to the viewport).
fn gltf_camera(camera: &wire::WireCamera, node: SceneNodeId, name: String) -> Result<SceneCamera> {
	const SENSOR_HEIGHT_MM: f32 = 24.0;
	match camera.kind.as_str() {
		"perspective" => {
			let p = camera
				.perspective
				.as_ref()
				.ok_or_else(|| invalid("perspective camera missing perspective parameters"))?;
			let aspect = p.aspect_ratio.unwrap_or(1.5);
			if !(p.yfov.is_finite()
				&& p.yfov > 0.0
				&& p.yfov < std::f32::consts::PI
				&& p.znear.is_finite()
				&& p.znear > 0.0
				&& p.zfar.is_none_or(|far| far > p.znear)
				&& aspect.is_finite()
				&& aspect > 0.0)
			{
				return Err(invalid("perspective camera parameters out of range"));
			}
			Ok(SceneCamera {
				node,
				name,
				projection: SceneProjection::Perspective,
				focal_length_mm: SENSOR_HEIGHT_MM / (2.0 * (p.yfov / 2.0).tan()),
				sensor_width_mm: SENSOR_HEIGHT_MM * aspect,
				sensor_height_mm: SENSOR_HEIGHT_MM,
				clip_near: p.znear,
				clip_far: p.zfar.unwrap_or(1.0e6),
			})
		}
		"orthographic" => {
			let o = camera
				.orthographic
				.as_ref()
				.ok_or_else(|| invalid("orthographic camera missing orthographic parameters"))?;
			if !(o.xmag.is_finite()
				&& o.xmag > 0.0
				&& o.ymag.is_finite()
				&& o.ymag > 0.0
				&& o.znear.is_finite()
				&& o.zfar > o.znear)
			{
				return Err(invalid("orthographic camera parameters out of range"));
			}
			Ok(SceneCamera {
				node,
				name,
				projection: SceneProjection::Orthographic,
				focal_length_mm: 50.0,
				sensor_width_mm: o.xmag * 2.0,
				sensor_height_mm: o.ymag * 2.0,
				clip_near: o.znear.max(1.0e-6),
				clip_far: o.zfar,
			})
		}
		other => Err(invalid(&format!("unknown glTF camera type '{other}'"))),
	}
}

fn invalid(message: &str) -> Error {
	Error::invalid_argument(format!("GLB: {message}"))
}

fn exhausted(message: &str) -> Error {
	Error::resource_exhausted(format!("GLB: {message}"))
}

fn vec3([x, y, z]: [f32; 3]) -> Vec3 {
	Vec3 { x, y, z }
}

fn file_budget_error(bytes: usize) -> Error {
	exhausted(&format!(
		"file has at least {bytes} bytes, exceeding the {OA_MAX_FILE_BYTES}-byte limit"
	))
}

fn read_bounded(path: &Path) -> Result<Vec<u8>> {
	let mut bytes = Vec::new();
	let file = File::open(path).map_err(|error| Error::io("GLB file open", error))?;
	file
		.take((OA_MAX_FILE_BYTES + 1) as u64)
		.read_to_end(&mut bytes)
		.map_err(|error| Error::io("GLB file read", error))?;
	if bytes.len() > OA_MAX_FILE_BYTES {
		return Err(file_budget_error(bytes.len()));
	}
	Ok(bytes)
}

/// Read one resolved resource: `data:` URIs decode inline; file URIs must be
/// plain relative paths that canonicalize inside the document directory.
fn resource_bytes(root: &Path, uri: &str) -> Result<Vec<u8>> {
	if let Some(bytes) = wire::data_uri_bytes(uri)? {
		return Ok(bytes);
	}
	let relative = uri_path(uri)?;
	let resolved = root.join(&relative);
	let canonical = resolved
		.canonicalize()
		.map_err(|error| Error::io("GLB resource resolve", error))?;
	if !canonical.starts_with(root) {
		return Err(invalid("resource URI escapes the document directory"));
	}
	let mut bytes = Vec::new();
	File::open(&canonical)
		.map_err(|error| Error::io("GLB resource open", error))?
		.take((OA_MAX_FILE_BYTES + 1) as u64)
		.read_to_end(&mut bytes)
		.map_err(|error| Error::io("GLB resource read", error))?;
	Ok(bytes)
}

/// Percent-decode a URI into a plain relative path. Absolute paths, URI
/// schemes, backslashes and `.`/`..` segments are rejected.
fn uri_path(uri: &str) -> Result<PathBuf> {
	let first = uri.split('/').next().unwrap_or_default();
	if uri.starts_with('/') || first.contains(':') || uri.contains('\\') {
		return Err(invalid(
			"absolute or schemed resource URIs are not admitted",
		));
	}
	let bytes = uri.as_bytes();
	let mut decoded = Vec::with_capacity(bytes.len());
	let mut index = 0;
	while index < bytes.len() {
		if bytes[index] == b'%' {
			let hex = |i: usize| bytes.get(i).and_then(|&b| (b as char).to_digit(16));
			let (Some(high), Some(low)) = (hex(index + 1), hex(index + 2)) else {
				return Err(invalid("invalid percent-encoding in resource URI"));
			};
			decoded.push((high * 16 + low) as u8);
			index += 3;
		} else {
			decoded.push(bytes[index]);
			index += 1;
		}
	}
	let text = String::from_utf8(decoded).map_err(|_| invalid("resource URI is not valid UTF-8"))?;
	let path = PathBuf::from(text);
	if path
		.components()
		.any(|part| !matches!(part, Component::Normal(_)))
	{
		return Err(invalid("resource URI must be a plain relative path"));
	}
	Ok(path)
}

#[cfg(feature = "viewer")]
fn scene_mesh_snapshot_key(mesh: &SceneMesh) -> u64 {
	let mut h = DefaultHasher::new();
	h.write_u64(mesh.id.0);
	h.write(mesh.name.as_bytes());
	h.write_usize(mesh.data.vertices.len());
	h.write_usize(mesh.data.indices.len());
	h.write_u8(u8::from(mesh.data.bounds_dirty));
	for v in [
		mesh.data.bounds.min.x,
		mesh.data.bounds.min.y,
		mesh.data.bounds.min.z,
		mesh.data.bounds.max.x,
		mesh.data.bounds.max.y,
		mesh.data.bounds.max.z,
	] {
		h.write_u32(v.to_bits());
	}
	let v_len = mesh.data.vertices.len();
	if v_len > 0 {
		let step = (v_len / 8).max(1);
		let mut i = 0;
		while i < v_len {
			let p = mesh.data.vertices[i].position;
			h.write_u32(p.x.to_bits());
			h.write_u32(p.y.to_bits());
			h.write_u32(p.z.to_bits());
			i += step;
		}
	}
	let i_len = mesh.data.indices.len();
	if i_len > 0 {
		let step = (i_len / 8).max(1);
		let mut i = 0;
		while i < i_len {
			h.write_u32(mesh.data.indices[i]);
			i += step;
		}
	}
	h.finish()
}
