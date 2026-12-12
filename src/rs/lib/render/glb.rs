//! Bounded static glTF 2.0 binary asset adapter.
//!
//! The C++ render-asset roadmap defines this slice, but has no GLB importer
//! to port. Wire semantics come from the Khronos glTF 2.0 specification.
//! Geometry, transforms, materials and image upload reuse OA implementations.

mod wire;

use std::{
	cell::OnceCell,
	fs::File,
	io::Read,
	path::{Component, Path, PathBuf},
	rc::Rc,
};

use crate::{
	Error, Result, Runtime, Transform,
	runtime::{MaterialMipFilter, NativeRgbaImage, RuntimeHandle},
	vlm::{INVERSE_TOLERANCE, Mat4, Quat, Vec2, Vec3, Vec4},
};

use super::{
	Material, MaterialId, MeshData, MeshVertex, Scene, SceneMaterial, SceneMesh, SceneMeshId,
	SceneNode, SceneNodeId, SurfaceMaterial, TextureHandle, compute_bounds, validate_scene,
};

use super::renderer::PreparedSceneGeometry;

use wire::{Document, ResolvedResources, read_glb_document, read_gltf_document};

const OA_MAX_FILE_BYTES: usize = 160 * 1024 * 1024;
const OA_MAX_NODES: usize = 2048;
const OA_MAX_DEPTH: usize = 32;
const OA_MAX_PRIMITIVES: usize = 2048;
const OA_MAX_NAME_BYTES: usize = 256;
const OA_MAX_MATERIALS: usize = 64;
const OA_MAX_IMAGES: usize = 64;
const OA_MAX_IMAGE_EDGE: u32 = 4096;
const OA_MAX_SOURCE_IMAGE_EDGE: u32 = 8192;
const OA_MAX_IMAGE_BYTES: usize = 256 * 1024 * 1024;
const OA_MAX_MATERIAL_IMAGE_BYTES: usize = 256 * 1024 * 1024;
const OA_MAX_VERTICES: usize = 1_250_000;
const OA_MAX_INDICES: usize = 6_000_000;

/// Display shading for an admitted static GLB scene.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GlbDisplayMode {
	/// The base-color factor and texture, with display transfer.
	#[default]
	BaseColor = 1,
	/// One hardware-rasterized line per triangle edge.
	Wireframe = 2,
	/// Neutral surfaces lit by a camera-relative point light.
	Shaded = 3,
	/// Base-color textures and factors under the same point light.
	Textured = 4,
	/// Studio-lit PBR preview with tone mapping and display transfer.
	Rendered = 5,
}

/// One validated static GLB scene with decoded, host-owned material images.
pub struct GlbAsset {
	scene: Scene,
	images: Vec<Option<DecodedImage>>,
	materials: Vec<GlbMaterial>,
	mesh_shading: Vec<GlbMeshShading>,
	inspection: GlbInspection,
}

#[derive(Default)]
pub(crate) struct GlbInspection {
	pub lighting_maps: bool,
	pub linear_minification: bool,
	pub reduced_images: usize,
	pub omitted_lines: usize,
}

#[derive(Clone, Copy, Default)]
struct ImageUsage {
	srgb: bool,
	linear: bool,
	srgb_mips: bool,
	linear_mips: bool,
}

impl ImageUsage {
	fn resident_bytes(self, mut width: u32, mut height: u32) -> usize {
		let mut bytes =
			width as usize * height as usize * 4 * (usize::from(self.srgb) + usize::from(self.linear));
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

struct DecodedImage {
	usage: ImageUsage,
	rgba: Vec<u8>,
	width: u32,
	height: u32,
}

#[derive(Clone, Copy)]
pub(super) struct GlbMaterial {
	pub double_sided: bool,
	/// Metallic-roughness, normal, occlusion and emission, in sampler order.
	pub maps: [Option<usize>; 4],
	pub mip_filters: [MaterialMipFilter; 5],
	pub occlusion_strength: f32,
}

pub(super) struct GlbMeshShading {
	pub has_normals: bool,
	pub tangents: Option<Vec<Vec4>>,
}

#[derive(Default)]
struct GlbImage {
	srgb: Option<Rc<NativeRgbaImage>>,
	linear: Option<Rc<NativeRgbaImage>>,
}

/// A static GLB scene with sampled images uploaded to one Runtime.
pub struct GlbScene {
	pub(super) scene: Scene,
	pub(super) runtime: RuntimeHandle,
	images: Vec<GlbImage>,
	pub(super) materials: Vec<GlbMaterial>,
	pub(super) mesh_shading: Vec<GlbMeshShading>,
	inspection: GlbInspection,
	geometry: OnceCell<PreparedSceneGeometry>,
}

impl GlbAsset {
	/// The validated scene snapshot, including primitive instances and material IDs.
	pub const fn scene(&self) -> &Scene {
		&self.scene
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
	pub fn upload(self, runtime: &Runtime) -> Result<GlbScene> {
		let mut images = Vec::with_capacity(self.images.len());
		let mut inspection = self.inspection;
		let handle = runtime.handle();
		for image in self.images {
			let mut uploaded = GlbImage::default();
			if let Some(image) = image {
				let storage = handle.create_storage(&image.rgba)?;
				let mut upload = |srgb, mipmapped| {
					let native = handle.upload_native_rgba_texture(
						&storage,
						image.width,
						image.height,
						srgb,
						mipmapped,
					)?;
					inspection.linear_minification |=
						mipmapped && image.width.max(image.height) > 1 && native.mip_levels == 1;
					Ok::<_, Error>(native)
				};
				uploaded.srgb = image
					.usage
					.srgb
					.then(|| upload(true, image.usage.srgb_mips))
					.transpose()?;
				uploaded.linear = image
					.usage
					.linear
					.then(|| upload(false, image.usage.linear_mips))
					.transpose()?;
			}
			images.push(uploaded);
		}
		Ok(GlbScene {
			scene: self.scene,
			runtime: handle,
			images,
			materials: self.materials,
			mesh_shading: self.mesh_shading,
			inspection,
			geometry: OnceCell::new(),
		})
	}
}

impl GlbScene {
	pub(super) fn prepare_geometry(&self) -> Result<&PreparedSceneGeometry> {
		if let Some(geometry) = self.geometry.get() {
			return Ok(geometry);
		}
		let geometry = PreparedSceneGeometry::compile(&self.scene, Some(&self.mesh_shading))?;
		Ok(self.geometry.get_or_init(|| geometry))
	}

	pub(super) fn sampled_image(&self, index: usize, srgb: bool) -> Option<Rc<NativeRgbaImage>> {
		let image = self.images.get(index)?;
		if srgb {
			image.srgb.clone()
		} else {
			image.linear.clone()
		}
	}

	/// The scene snapshot used by [`super::Renderer::begin_frame_glb`].
	pub const fn scene(&self) -> &Scene {
		&self.scene
	}

	#[cfg(feature = "viewer")]
	pub(crate) fn set_visible(&mut self, node_index: usize, visible: bool) {
		let node = &mut self.scene.nodes[node_index];
		if node.visible != visible {
			node.visible = visible;
			self.geometry.take();
		}
	}

	/// The material record for viewer inspection and factor editing.
	///
	/// `None` when `id` is not in the scene's material library.  Edits take
	/// effect on the next `begin_frame_glb` call; material parameters are
	/// re-serialized per frame.
	#[cfg(feature = "viewer")]
	pub(crate) fn material_mut(&mut self, id: MaterialId) -> Option<&mut SceneMaterial> {
		self.scene.materials.iter_mut().find(|entry| entry.id == id)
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
pub fn load_glb(path: impl AsRef<Path>) -> Result<GlbAsset> {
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
pub fn load_gltf(path: impl AsRef<Path>) -> Result<GlbAsset> {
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
pub fn decode_glb(bytes: &[u8]) -> Result<GlbAsset> {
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
pub fn decode_gltf(bytes: &[u8]) -> Result<GlbAsset> {
	let document = read_gltf_document(bytes)?;
	let resolved = document.resolve_resources(|uri| {
		wire::data_uri_bytes(uri)?.ok_or_else(|| invalid("external resource URIs require load_gltf"))
	})?;
	finish(document, resolved)
}

fn finish(document: Document, resolved: ResolvedResources) -> Result<GlbAsset> {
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
	let mut material_uv_sets = Vec::with_capacity(document.materials.len());
	let mut inspection = GlbInspection::default();
	for (index, material) in document.materials.iter().enumerate() {
		let pbr = material.pbr_metallic_roughness.as_ref();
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
		let alpha_mode = match material.alpha_mode.as_deref().unwrap_or("OPAQUE") {
			"OPAQUE" => super::AlphaMode::Opaque,
			"MASK" => super::AlphaMode::AlphaTest,
			"BLEND" => super::AlphaMode::Blend,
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
		let extensions = material.extensions.as_ref();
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
			pbr
				.and_then(|m| m.base_color_texture.as_ref())
				.map(|b| (b.tex_coord, &b.extensions)),
			pbr
				.and_then(|m| m.metallic_roughness_texture.as_ref())
				.map(|b| (b.tex_coord, &b.extensions)),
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
		let mut mip_filters = [MaterialMipFilter::Base; 5];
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
		let base_color_texture = mark(
			pbr
				.and_then(|m| m.base_color_texture.as_ref())
				.map(|binding| document.base_color_image(binding))
				.transpose()?,
			true,
			0,
		);
		let orm = mark(
			pbr
				.and_then(|m| m.metallic_roughness_texture.as_ref())
				.map(|binding| document.base_color_image(binding))
				.transpose()?,
			false,
			1,
		);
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
		let maps = [orm, normal, occlusion, emission_map];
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
				normal_scale,
				emission_color: emission,
				emission_scale: if emission == [0.0; 3] {
					0.0
				} else {
					emissive_strength
				},
				opacity: if alpha_mode == super::AlphaMode::AlphaTest && alpha_cutoff > 1.0 {
					0.0
				} else {
					factor[3]
				},
				alpha_mode,
				alpha_cutoff: alpha_cutoff.min(1.0),
				unlit,
				uv_scale,
				uv_offset,
				uv_rotation,
				..SurfaceMaterial::default()
			}),
		});
		materials.push(GlbMaterial {
			double_sided: material.double_sided,
			maps,
			mip_filters,
			occlusion_strength,
		});
	}

	let mut geometry = GeometryBudget::default();
	let mut mesh_ranges = Vec::with_capacity(document.meshes.len());
	let mut mesh_materials = Vec::new();
	let mut mesh_shading = Vec::new();
	for (index, mesh) in document.meshes.iter().enumerate() {
		let start = scene.meshes.len();
		if mesh.primitives.is_empty() || mesh.primitives.len() > OA_MAX_PRIMITIVES - start {
			return Err(invalid("missing primitives or primitive budget exceeded"));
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
			let (data, shading) = document.mesh_primitive(primitive, buffers, uv_sets, &mut geometry)?;
			mesh_shading.push(shading);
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
	while let Some((index, parent_world)) = stack.pop() {
		let source = &document.nodes[index];
		let local = locals[index];
		let world = local.get_matrix() * parent_world;
		if !world.is_finite() || world.try_normal_matrix(INVERSE_TOLERANCE).is_none() {
			return Err(invalid("singular or nonfinite world transform"));
		}
		let id = SceneNodeId(resource_id(index));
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
			visible: true,
		});
		if let Some(mesh) = source.mesh {
			for primitive in mesh_ranges[mesh].clone() {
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
				scene.nodes.push(SceneNode {
					id: SceneNodeId(resource_id(document.nodes.len() + draw_count)),
					name: mesh.name.clone(),
					parent: id,
					mesh: mesh.id,
					material: mesh_materials[primitive],
					local_transform: Transform::default(),
					visible: true,
				});
				draw_count += 1;
			}
		}
		stack.extend(source.children.iter().rev().map(|&child| (child, world)));
	}
	if draw_count == 0 {
		return Err(invalid("selected scene contains no indexed geometry"));
	}
	validate_scene(&scene)?;
	let images = document.decode_images(buffers, &resolved.images, &image_usage, &mut inspection)?;
	Ok(GlbAsset {
		scene,
		images,
		materials,
		mesh_shading,
		inspection,
	})
}

fn node_hierarchy(document: &Document) -> Result<(Vec<Option<usize>>, Vec<Transform>)> {
	let mut parents = vec![None; document.nodes.len()];
	let mut locals = Vec::with_capacity(document.nodes.len());
	for (index, node) in document.nodes.iter().enumerate() {
		if node.mesh.is_some_and(|mesh| mesh >= document.meshes.len()) {
			return Err(invalid("node references a missing mesh"));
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
