//! CPU semantic mesh, material, and scene snapshots, independent of renderer
//! storage.

use std::{
	collections::{HashMap, HashSet},
	hash::{DefaultHasher, Hasher},
	sync::{Arc, Mutex, OnceLock},
};

use crate::{
	Error, Result,
	core::transform::Transform,
	vlm::{Mat4, Ray, Vec2, Vec3, Vec4},
};

use super::{
	material::{Material, MaterialId},
	mesh::Aabb,
};

/// Stable identity of one mesh in a [`Scene`]. Zero is invalid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SceneMeshId(pub u64);

/// Stable identity of one node in a [`Scene`]. Zero is invalid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SceneNodeId(pub u64);

/// CPU vertex contract used by the first scene compiler.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshVertex {
	pub position: Vec3,
	pub normal: Vec3,
	pub uv: Vec2,
	pub color: Vec4,
}

/// Indexed triangle-list mesh snapshot.
///
/// `bounds` and `bounds_dirty` mirror the OA donor fields. Constructed values
/// from `mesh::create_*` have up-to-date bounds; directly assembled `MeshData`
/// values start with `bounds_dirty = true` and `bounds = Aabb::default()`.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshData {
	pub vertices: Vec<MeshVertex>,
	pub indices: Vec<u32>,
	/// Cached tight AABB; valid when `bounds_dirty` is `false`.
	pub bounds: Aabb,
	/// Set to `true` when vertices have changed since the last `compute_bounds`.
	pub bounds_dirty: bool,
}

impl Default for MeshData {
	fn default() -> Self {
		Self {
			vertices: Vec::new(),
			indices: Vec::new(),
			bounds: Aabb::default(),
			bounds_dirty: true,
		}
	}
}

/// Named immutable mesh value in a semantic scene.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneMesh {
	pub id: SceneMeshId,
	pub name: String,
	pub data: MeshData,
}

/// Named material entry in a semantic scene.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneMaterial {
	/// Unique non-zero material identity within this scene.
	pub id: MaterialId,
	pub name: String,
	pub data: Material,
}

/// One hierarchy node that optionally instances a mesh.
///
/// `local_transform` is the donor `oa::Transform localTransform` — a TRS
/// semantic value, not a raw matrix.
///
/// `material` overrides the renderer's default material for this node.
/// `None` falls back to `FlatColor { color: [0.8, 0.8, 0.8, 1.0] }` at draw
/// time.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneNode {
	pub id: SceneNodeId,
	pub name: String,
	pub parent: SceneNodeId,
	pub mesh: SceneMeshId,
	/// Optional material override. References a [`SceneMaterial`] in the same
	/// [`Scene`] by identity.
	pub material: Option<MaterialId>,
	pub local_transform: Transform,
	pub visible: bool,
}

/// Projection shape of a [`SceneCamera`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SceneProjection {
	/// Pinhole perspective projection.
	#[default]
	Perspective,
	/// Parallel orthographic projection.
	Orthographic,
}

/// Named camera anchored to a scene node.
///
/// The node's transform (and any node-track animation) places the camera;
/// the record carries lens and clip parameters. `sensor_*_mm` are the
/// physical gate dimensions paired with `focal_length_mm` — the same
/// convention USD `horizontalAperture`/`verticalAperture` uses.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneCamera {
	/// Node carrying the camera's placement.
	pub node: SceneNodeId,
	pub name: String,
	pub projection: SceneProjection,
	pub focal_length_mm: f32,
	pub sensor_width_mm: f32,
	pub sensor_height_mm: f32,
	pub clip_near: f32,
	pub clip_far: f32,
}

/// Scene-authored light anchored to a scene node.
///
/// The node's transform orients the light — `Distant` emits along the
/// node's local −Z axis in world space (the USD `DistantLight`
/// convention).
#[derive(Clone, Debug, PartialEq)]
pub enum SceneLight {
	/// Infinite-distance directional light (USD `DistantLight` /
	/// `KHR_lights_punctual` `directional`).
	Distant {
		/// Node carrying the light's orientation.
		node: SceneNodeId,
		name: String,
		/// Linear RGB light color.
		color: [f32; 3],
		/// Directional illuminance in lux.
		intensity: f32,
	},
	/// Environment dome (USD `DomeLight`). `texture` is an optional dome
	/// image asset path resolved against the source layer.
	Dome {
		/// Node carrying the dome's rotation.
		node: SceneNodeId,
		name: String,
		/// Linear RGB tint color.
		color: [f32; 3],
		/// Dome radiance multiplier (USD `intensity` convention).
		intensity: f32,
		texture: Option<String>,
	},
	/// Omnidirectional punctual light (`KHR_lights_punctual` `point`; USD
	/// `SphereLight` plus punctual approximations of `CylinderLight`,
	/// `DiskLight`, and `RectLight`).
	Point {
		/// Node carrying the light's position.
		node: SceneNodeId,
		name: String,
		/// Linear RGB light color.
		color: [f32; 3],
		/// Punctual intensity in candela-equivalent units (the 1/d²
		/// attenuation treats `intensity` as candela; glTF `point`
		/// intensity is natively candela).
		intensity: f32,
		/// Smooth influence falloff radius in world units; `0` disables
		/// the window (glTF `range`; USD has no cutoff and passes 0).
		radius: f32,
	},
	/// Cone spot light (USD `SpotLight` / `KHR_lights_punctual` `spot`).
	/// The cone emits along the node's local −Z axis, matching the
	/// `Distant` emission convention.
	Spot {
		/// Node carrying the light's position and cone axis.
		node: SceneNodeId,
		name: String,
		/// Linear RGB light color.
		color: [f32; 3],
		/// Punctual intensity in candela-equivalent units.
		intensity: f32,
		/// Smooth influence falloff radius in world units; `0` disables.
		radius: f32,
		/// Full-intensity inner cone half-angle in radians.
		cone_inner_rad: f32,
		/// Cutoff outer cone half-angle in radians.
		cone_outer_rad: f32,
	},
}

impl SceneLight {
	/// Node carrying the light's transform.
	pub fn node(&self) -> SceneNodeId {
		*self.node_ref()
	}
	fn node_ref(&self) -> &SceneNodeId {
		match self {
			Self::Distant { node, .. }
			| Self::Dome { node, .. }
			| Self::Point { node, .. }
			| Self::Spot { node, .. } => node,
		}
	}
	/// Mutable access to the anchoring node id (used when remapping ids
	/// on scene import).
	pub(crate) fn node_mut(&mut self) -> &mut SceneNodeId {
		match self {
			Self::Distant { node, .. }
			| Self::Dome { node, .. }
			| Self::Point { node, .. }
			| Self::Spot { node, .. } => node,
		}
	}
}

/// Caller-owned CPU semantic scene snapshot.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scene {
	pub meshes: Vec<SceneMesh>,
	/// Material library for this scene.
	pub materials: Vec<SceneMaterial>,
	pub nodes: Vec<SceneNode>,
	/// Cameras authored in the scene file.
	pub cameras: Vec<SceneCamera>,
	/// Index into `cameras` naming the authored default view
	/// (USD `RenderSettings.camera`). `None` falls back to the first camera.
	pub default_camera: Option<usize>,
	/// Lights authored in the scene file.
	pub lights: Vec<SceneLight>,
	/// Synthesized axis/unit-correction root node id when the importer
	/// inserted one (USD `upAxis`/`metersPerUnit` normalization); it is not
	/// an authored prim and should be skipped when mapping nodes back to
	/// authored paths.
	pub stage_root: Option<SceneNodeId>,
	/// Best-effort source label per image index (`TextureHandle.0 - 1`):
	/// the USD `inputs:file` asset path, glTF `uri`, or image `name`.
	/// `""` (or a missing entry) for embedded or importer-synthesized
	/// textures that have no source path.
	pub texture_paths: Vec<String>,
}

/// Validate one scene without retaining or uploading it.
pub fn validate_scene(scene: &Scene) -> Result<()> {
	// ── Meshes ────────────────────────────────────────────────────────────────
	let mut meshes = HashSet::new();
	for mesh in &scene.meshes {
		if mesh.id.0 == 0 || !meshes.insert(mesh.id) {
			return Err(Error::invalid_argument(
				"render::Scene mesh IDs must be non-zero and unique",
			));
		}
		validate_mesh(&mesh.data)?;
	}
	validate_scene_graph(scene, |id| meshes.contains(&id))
}

pub(super) fn validate_scene_graph(
	scene: &Scene,
	has_mesh: impl Fn(SceneMeshId) -> bool,
) -> Result<()> {
	// ── Materials ─────────────────────────────────────────────────────────────
	let mut materials = HashSet::new();
	for mat in &scene.materials {
		if mat.id.0 == 0 || !materials.insert(mat.id) {
			return Err(Error::invalid_argument(
				"render::Scene material IDs must be non-zero and unique",
			));
		}
		mat.data.validate().map_err(|e| {
			Error::invalid_argument(format!("render::Scene material '{}': {}", mat.name, e))
		})?;
	}

	// ── Nodes ─────────────────────────────────────────────────────────────────
	let mut nodes = HashMap::new();
	for node in &scene.nodes {
		// Transform is always finite by construction (validate catches
		// any degenerate rotation introduced through set_matrix).
		if node.id.0 == 0
			|| nodes.insert(node.id, (node.parent, None)).is_some()
			|| !node.local_transform.is_finite()
		{
			return Err(Error::invalid_argument(
				"render::Scene nodes require unique non-zero IDs and finite transforms",
			));
		}
		if node.mesh.0 != 0 && !has_mesh(node.mesh) {
			return Err(Error::invalid_argument(
				"render::Scene node references a missing mesh",
			));
		}
		if node
			.material
			.is_some_and(|mat_id| !materials.contains(&mat_id))
		{
			return Err(Error::invalid_argument(
				"render::Scene node references a missing material",
			));
		}
	}

	// ── Cameras and lights ────────────────────────────────────────────────────
	for camera in &scene.cameras {
		if !nodes.contains_key(&camera.node) {
			return Err(Error::invalid_argument(
				"render::Scene camera references a missing node",
			));
		}
	}
	if scene
		.default_camera
		.is_some_and(|i| i >= scene.cameras.len())
	{
		return Err(Error::invalid_argument(
			"render::Scene default_camera index is out of range",
		));
	}
	for light in &scene.lights {
		if !nodes.contains_key(&light.node()) {
			return Err(Error::invalid_argument(
				"render::Scene light references a missing node",
			));
		}
	}

	// ── Hierarchy ─────────────────────────────────────────────────────────────
	for (traversal, node) in scene.nodes.iter().enumerate() {
		let mut id = node.id;
		while id.0 != 0 {
			let (parent, visited) = nodes
				.get_mut(&id)
				.ok_or_else(|| Error::invalid_argument("render::Scene node parent is missing"))?;
			if let Some(previous) = *visited {
				if previous == traversal {
					return Err(Error::invalid_argument(
						"render::Scene hierarchy contains a cycle",
					));
				}
				// Every earlier traversal reached a root or a validated ancestor.
				break;
			}
			*visited = Some(traversal);
			id = *parent;
		}
	}
	Ok(())
}

/// Move `index` under `new_parent` at sibling position `position`,
/// preserving the node's world transform.  `None` re-roots the node.
/// `position` counts the destination's children after the node is
/// removed from its previous slot.
///
/// The `scene.nodes` vector is re-emitted depth-first so parents stay
/// ahead of descendants and sibling order carries the insertion.
/// Returns `false` without changes when an index is out of range or the
/// move would put the node inside its own subtree.
///
/// # Errors
///
/// Returns an error when `new_parent`'s world transform is singular and
/// the keep-world recompute cannot run.
pub(crate) fn move_scene_node(
	scene: &mut Scene,
	index: usize,
	new_parent: Option<usize>,
	position: usize,
) -> Result<bool> {
	let nodes = &scene.nodes;
	let count = nodes.len();
	if index >= count || new_parent.is_some_and(|parent| parent >= count) {
		return Ok(false);
	}
	// Reject moves that would put the node inside its own subtree.
	let mut cursor = new_parent;
	while let Some(parent) = cursor {
		if parent == index {
			return Ok(false);
		}
		let id = nodes[parent].parent;
		cursor = if id.0 == 0 {
			None
		} else {
			nodes.iter().position(|node| node.id == id)
		};
	}
	// World matrices — parents precede descendants in the vector.
	let mut worlds = Vec::with_capacity(count);
	let mut positions = HashMap::with_capacity(count);
	for (i, node) in nodes.iter().enumerate() {
		let parent_world = positions
			.get(&node.parent)
			.map(|&parent| worlds[parent])
			.unwrap_or_else(Mat4::identity);
		worlds.push(node.local_transform.get_matrix() * parent_world);
		positions.insert(node.id, i);
	}
	let parent_world = new_parent.map_or_else(Mat4::identity, |parent| worlds[parent]);
	let inverse = parent_world
		.try_affine_inverse(crate::vlm::INVERSE_TOLERANCE)
		.ok_or_else(|| {
			Error::invalid_argument("render::move_scene_node requires a non-singular parent transform")
		})?;
	let parent_id = new_parent.map_or(SceneNodeId(0), |parent| nodes[parent].id);
	let node_world = worlds[index];
	let nodes = &mut scene.nodes;
	let node = &mut nodes[index];
	node.parent = parent_id;
	node.local_transform.set_matrix(node_world * inverse)?;
	// Sibling lists grouped by parent id — splice the node into its
	// destination slot and re-emit depth-first.
	let mut children: HashMap<SceneNodeId, Vec<usize>> = HashMap::new();
	let mut roots: Vec<usize> = Vec::new();
	for (i, node) in nodes.iter().enumerate() {
		if node.parent.0 == 0 {
			roots.push(i);
		} else {
			children.entry(node.parent).or_default().push(i);
		}
	}
	let list = if parent_id.0 == 0 {
		&mut roots
	} else {
		children.entry(parent_id).or_default()
	};
	if let Some(existing) = list.iter().position(|&i| i == index) {
		list.remove(existing);
	}
	list.insert(position.min(list.len()), index);
	let mut order = Vec::with_capacity(count);
	let mut stack: Vec<usize> = roots.iter().rev().copied().collect();
	while let Some(i) = stack.pop() {
		order.push(i);
		if let Some(list) = children.get(&nodes[i].id) {
			stack.extend(list.iter().rev().copied());
		}
	}
	if order.len() != count {
		return Ok(false);
	}
	let rebuilt = order.iter().map(|&i| nodes[i].clone()).collect();
	scene.nodes = rebuilt;
	Ok(true)
}

/// Compile visible scene instances into one deterministic indexed mesh snapshot.
pub fn compile_scene(scene: &Scene) -> Result<MeshData> {
	let (mesh, _) = compile_scene_packets(scene)?;
	Ok(mesh)
}

/// Per-node draw range produced by [`compile_scene_packets`].
///
/// `index_start` and `index_count` are measured in indices of the merged buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneDrawPacket {
	/// First index in the merged index buffer for this node.
	pub index_start: u32,
	/// Number of indices (must be a multiple of 3).
	pub index_count: u32,
	/// The material assigned to this node; `None` means use the renderer
	/// default.
	pub material_id: Option<MaterialId>,
}

/// Compile visible scene nodes into a merged `MeshData` and one
/// [`SceneDrawPacket`] per visible node that contributes geometry.
///
/// The returned mesh has world-space positions and normals; each packet
/// records the index range within the merged buffer that belongs to that
/// node. Draw order follows the scene's node order.
pub fn compile_scene_packets(scene: &Scene) -> Result<(MeshData, Vec<SceneDrawPacket>)> {
	validate_scene(scene)?;
	let node_by_id: HashMap<_, _> = scene.nodes.iter().map(|node| (node.id, node)).collect();
	let mesh_by_id: HashMap<_, _> = scene.meshes.iter().map(|mesh| (mesh.id, mesh)).collect();
	let mut output = MeshData::default();
	let mut packets = Vec::new();
	for node in &scene.nodes {
		if !is_visible(node, &node_by_id) || node.mesh.0 == 0 {
			continue;
		}
		let world = world_transform(node, &node_by_id);
		let normal_matrix = world
			.try_normal_matrix(crate::vlm::INVERSE_TOLERANCE)
			.ok_or_else(|| Error::invalid_argument("render::Scene world transform is singular"))?;
		let base = u32::try_from(output.vertices.len())
			.map_err(|_| Error::out_of_range("render::Scene vertex count exceeds u32"))?;
		let index_start = u32::try_from(output.indices.len())
			.map_err(|_| Error::out_of_range("render::Scene index count exceeds u32"))?;
		let mesh = mesh_by_id[&node.mesh];
		output
			.vertices
			.extend(mesh.data.vertices.iter().map(|vertex| MeshVertex {
				position: world.transform_point(vertex.position),
				normal: vertex.normal * normal_matrix,
				..*vertex
			}));
		for &index in &mesh.data.indices {
			output.indices.push(
				base
					.checked_add(index)
					.ok_or_else(|| Error::out_of_range("render::Scene index overflows u32"))?,
			);
		}
		let index_count = u32::try_from(mesh.data.indices.len())
			.map_err(|_| Error::out_of_range("render::Scene index count exceeds u32"))?;
		packets.push(SceneDrawPacket {
			index_start,
			index_count,
			material_id: node.material,
		});
	}
	Ok((output, packets))
}

/// The nearest visible triangle hit from [`pick_node`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneHit {
	/// Index of the hit node in `Scene::nodes`.
	pub node: usize,
	/// World-space distance along the ray to the hit point.
	pub distance: f32,
	/// World-space hit point.
	pub point: Vec3,
	/// Barycentric `(u, v)` weights of the hit on the triangle; the `v0`
	/// weight is `1 - u - v`.
	pub barycentric: Vec2,
	/// Triangle ordinal within the node's mesh (index slot divided by 3).
	pub triangle: usize,
}

/// Cast `ray` (world space) against every visible mesh node, returning the
/// nearest triangle hit.
///
/// The ray is transformed into each node's local space by the inverse world
/// matrix with an unnormalized direction, so the affine parameter is shared
/// and triangle distances compare directly in world units — non-uniform
/// scale and shear remain exact. Nodes with singular world transforms are
/// skipped. `tolerance` is the singularity tolerance forwarded to
/// [`Mat4::try_inverse`].
pub fn pick_node(scene: &Scene, ray: Ray, tolerance: f32) -> Option<SceneHit> {
	let node_by_id: HashMap<_, _> = scene.nodes.iter().map(|node| (node.id, node)).collect();
	let mesh_by_id: HashMap<_, _> = scene
		.meshes
		.iter()
		.map(|mesh| (mesh.id, &mesh.data))
		.collect();

	// Broad phase: compute local rays and AABB entry distances, then visit
	// nodes front-to-back so occluded meshes behind an already-hit node exit
	// early without traversing their BVH.
	let mut candidates: Vec<(usize, &MeshData, Ray, f32)> = Vec::new();
	for (index, node) in scene.nodes.iter().enumerate() {
		if node.mesh.0 == 0 || !is_visible(node, &node_by_id) {
			continue;
		}
		let Some(mesh) = mesh_by_id.get(&node.mesh) else {
			continue;
		};
		let Some(inverse) = world_transform(node, &node_by_id).try_inverse(tolerance) else {
			continue;
		};
		let local = Ray {
			origin: inverse.transform_point(ray.origin),
			direction: inverse.transform_direction(ray.direction),
		};
		if !local.origin.is_finite() || !local.direction.is_finite() {
			continue;
		}
		let bounds = local_bounds(mesh);
		let min = [bounds.min.x, bounds.min.y, bounds.min.z];
		let max = [bounds.max.x, bounds.max.y, bounds.max.z];
		let Some(t_near) = ray_aabb_t_near(local, min, max, f32::INFINITY) else {
			continue;
		};
		candidates.push((index, *mesh, local, t_near));
	}
	candidates.sort_unstable_by(|a, b| a.3.total_cmp(&b.3));

	let mut hit: Option<SceneHit> = None;
	for (index, mesh, local, t_near) in candidates {
		if hit.is_some_and(|h| t_near >= h.distance) {
			break;
		}
		let triangles = mesh.indices.as_chunks::<3>().0;
		if triangles.len() < MESH_BVH_THRESHOLD {
			for (triangle, &[a, b, c]) in triangles.iter().enumerate() {
				let (v0, v1, v2) = (
					mesh.vertices[a as usize].position,
					mesh.vertices[b as usize].position,
					mesh.vertices[c as usize].position,
				);
				let Some(triangle_hit) = local.try_intersect_triangle(v0, v1, v2) else {
					continue;
				};
				if triangle_hit.distance < 0.0 || hit.is_some_and(|h| triangle_hit.distance >= h.distance) {
					continue;
				}
				hit = Some(SceneHit {
					node: index,
					distance: triangle_hit.distance,
					point: ray.point_at(triangle_hit.distance),
					barycentric: triangle_hit.barycentric,
					triangle,
				});
			}
		} else {
			let bvh = cached_mesh_bvh(mesh);
			if let Some((triangle, distance, barycentric)) =
				bvh.intersect(mesh, local, hit.map_or(f32::INFINITY, |h| h.distance))
			{
				hit = Some(SceneHit {
					node: index,
					distance,
					point: ray.point_at(distance),
					barycentric,
					triangle,
				});
			}
		}
	}
	hit
}

// ── Cached per-mesh BLAS BVH ─────────────────────────────────────────────────

/// Minimum triangle count before building and caching a flat BLAS BVH.
const MESH_BVH_THRESHOLD: usize = 64;
/// Maximum triangles per BVH leaf node.
const MESH_BVH_LEAF_SIZE: usize = 4;
/// Maximum cached per-mesh BLAS BVHs kept in memory.
const MESH_BVH_CACHE_CAPACITY: usize = 64;

#[derive(Clone, Copy, Debug)]
struct MeshBvhNode {
	min: [f32; 3],
	/// Internal node: left child index (right child is `left_or_first + 1`).
	/// Leaf node: first slot in `MeshBvh::tri_indices`.
	left_or_first: u32,
	max: [f32; 3],
	/// `0` = internal node; `> 0` = triangle count in leaf.
	count: u32,
}

struct MeshBvh {
	nodes: Vec<MeshBvhNode>,
	tri_indices: Vec<u32>,
}

fn ray_aabb_t_near(ray: Ray, min: [f32; 3], max: [f32; 3], t_max: f32) -> Option<f32> {
	let origin = [ray.origin.x, ray.origin.y, ray.origin.z];
	let dir = [ray.direction.x, ray.direction.y, ray.direction.z];
	let mut t_min = 0.0f32;
	let mut t_hi = t_max;
	for axis in 0..3 {
		let d = dir[axis];
		if d.abs() <= 1.0e-12 {
			if origin[axis] < min[axis] || origin[axis] > max[axis] {
				return None;
			}
			continue;
		}
		let inv = 1.0 / d;
		let mut t0 = (min[axis] - origin[axis]) * inv;
		let mut t1 = (max[axis] - origin[axis]) * inv;
		if t0 > t1 {
			std::mem::swap(&mut t0, &mut t1);
		}
		t_min = t_min.max(t0);
		t_hi = t_hi.min(t1);
		if t_hi < t_min {
			return None;
		}
	}
	Some(t_min)
}

fn mesh_bvh_fingerprint(mesh: &MeshData) -> u64 {
	let mut h = DefaultHasher::new();
	h.write_usize(mesh.vertices.len());
	h.write_usize(mesh.indices.len());
	let bounds = local_bounds(mesh);
	for v in [
		bounds.min.x,
		bounds.min.y,
		bounds.min.z,
		bounds.max.x,
		bounds.max.y,
		bounds.max.z,
	] {
		h.write_u32(v.to_bits());
	}
	let v_len = mesh.vertices.len();
	if v_len > 0 {
		let step = (v_len / 16).max(1);
		let mut i = 0;
		while i < v_len {
			let p = mesh.vertices[i].position;
			h.write_u32(p.x.to_bits());
			h.write_u32(p.y.to_bits());
			h.write_u32(p.z.to_bits());
			i += step;
		}
		let last = mesh.vertices[v_len - 1].position;
		h.write_u32(last.x.to_bits());
		h.write_u32(last.y.to_bits());
		h.write_u32(last.z.to_bits());
	}
	let i_len = mesh.indices.len();
	if i_len > 0 {
		let step = (i_len / 16).max(1);
		let mut i = 0;
		while i < i_len {
			h.write_u32(mesh.indices[i]);
			i += step;
		}
		h.write_u32(mesh.indices[i_len - 1]);
	}
	h.finish()
}

fn cached_mesh_bvh(mesh: &MeshData) -> Arc<MeshBvh> {
	static CACHE: OnceLock<Mutex<HashMap<u64, Arc<MeshBvh>>>> = OnceLock::new();
	let key = mesh_bvh_fingerprint(mesh);
	let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
	if let Ok(guard) = cache.lock()
		&& let Some(bvh) = guard.get(&key)
	{
		return Arc::clone(bvh);
	}
	let built = Arc::new(MeshBvh::build(mesh));
	if let Ok(mut guard) = cache.lock() {
		if guard.len() >= MESH_BVH_CACHE_CAPACITY {
			guard.clear();
		}
		guard.insert(key, Arc::clone(&built));
	}
	built
}

impl MeshBvh {
	fn build(mesh: &MeshData) -> Self {
		let triangles = mesh.indices.as_chunks::<3>().0;
		let tri_count = triangles.len();
		let mut tri_bounds: Vec<([f32; 3], [f32; 3], [f32; 3])> =
			vec![([0.0; 3], [0.0; 3], [0.0; 3]); tri_count];
		let compute_tri_bound = |ti: usize| {
			let [a, b, c] = triangles[ti];
			let v0 = mesh.vertices[a as usize].position;
			let v1 = mesh.vertices[b as usize].position;
			let v2 = mesh.vertices[c as usize].position;
			let min = [
				v0.x.min(v1.x).min(v2.x),
				v0.y.min(v1.y).min(v2.y),
				v0.z.min(v1.z).min(v2.z),
			];
			let max = [
				v0.x.max(v1.x).max(v2.x),
				v0.y.max(v1.y).max(v2.y),
				v0.z.max(v1.z).max(v2.z),
			];
			let centroid = [
				(min[0] + max[0]) * 0.5,
				(min[1] + max[1]) * 0.5,
				(min[2] + max[2]) * 0.5,
			];
			(min, max, centroid)
		};
		if tri_count >= 4096 {
			crate::runtime::scheduler::TaskScheduler::shared().parallel_for_slice_mut(
				crate::runtime::scheduler::TaskClass::Foreground,
				&mut tri_bounds,
				1024,
				|ti, slot| *slot = compute_tri_bound(ti),
			);
		} else {
			for (ti, slot) in tri_bounds.iter_mut().enumerate() {
				*slot = compute_tri_bound(ti);
			}
		}
		let mut tri_indices: Vec<u32> = (0..tri_count as u32).collect();
		let mut nodes = Vec::with_capacity((tri_count / 2).max(1));
		nodes.push(MeshBvhNode {
			min: [0.0; 3],
			left_or_first: 0,
			max: [0.0; 3],
			count: tri_count as u32,
		});
		if tri_count >= 8192 {
			Self::build_parallel_top_down(tri_count, &tri_bounds, &mut tri_indices, &mut nodes);
		} else {
			Self::subdivide(0, 0, tri_count, &tri_bounds, &mut tri_indices, &mut nodes);
		}
		Self { nodes, tri_indices }
	}

	/// Partition the top 3 levels sequentially into up to 8 disjoint triangle
	/// sub-ranges, build each subtree concurrently on the Foreground pool with
	/// zero locks, then stitch the flat node arrays deterministically.
	fn build_parallel_top_down(
		tri_count: usize,
		tri_bounds: &[([f32; 3], [f32; 3], [f32; 3])],
		tri_indices: &mut [u32],
		nodes: &mut Vec<MeshBvhNode>,
	) {
		const PARALLEL_SPLIT_DEPTH: usize = 3;
		let mut frontier: Vec<(usize, usize, usize)> = Vec::with_capacity(1 << PARALLEL_SPLIT_DEPTH);
		Self::collect_parallel_frontier(
			0,
			0,
			tri_count,
			PARALLEL_SPLIT_DEPTH,
			tri_bounds,
			tri_indices,
			nodes,
			&mut frontier,
		);
		if frontier.len() <= 1 {
			for (node_idx, first, count) in frontier {
				Self::subdivide(node_idx, first, count, tri_bounds, tri_indices, nodes);
			}
			return;
		}
		// Sort by ascending `first` so `split_at_mut` produces disjoint mutable
		// slices with zero unsafe code.
		frontier.sort_unstable_by_key(|&(_, first, _)| first);
		let mut subtrees: Vec<(usize, usize, &mut [u32], Vec<MeshBvhNode>)> =
			Vec::with_capacity(frontier.len());
		let mut rest: &mut [u32] = tri_indices;
		let mut cursor = 0usize;
		for (node_idx, first, count) in frontier {
			let skip = first - cursor;
			let (_, tail) = rest.split_at_mut(skip);
			let (sub, next_rest) = tail.split_at_mut(count);
			subtrees.push((node_idx, first, sub, Vec::new()));
			rest = next_rest;
			cursor = first + count;
		}
		crate::runtime::scheduler::TaskScheduler::shared().parallel_for_slice_mut(
			crate::runtime::scheduler::TaskClass::Foreground,
			&mut subtrees,
			1,
			|_k, out| {
				let count = out.2.len();
				let mut local = Vec::with_capacity((count / 2).max(1));
				local.push(MeshBvhNode {
					min: [0.0; 3],
					left_or_first: 0,
					max: [0.0; 3],
					count: count as u32,
				});
				Self::subdivide(0, 0, count, tri_bounds, out.2, &mut local);
				out.3 = local;
			},
		);
		// Stitch every local subtree into the root `nodes` array.
		for (node_idx, base_first, _sub, mut local) in subtrees {
			if local.is_empty() {
				continue;
			}
			let dst_base = nodes.len();
			for n in &mut local {
				if n.count > 0 {
					n.left_or_first += base_first as u32;
				} else {
					n.left_or_first = (n.left_or_first as usize - 1 + dst_base) as u32;
				}
			}
			nodes[node_idx] = local[0];
			nodes.extend_from_slice(&local[1..]);
		}
	}

	#[allow(clippy::too_many_arguments)]
	fn collect_parallel_frontier(
		node_idx: usize,
		first: usize,
		count: usize,
		depth_left: usize,
		tri_bounds: &[([f32; 3], [f32; 3], [f32; 3])],
		tri_indices: &mut [u32],
		nodes: &mut Vec<MeshBvhNode>,
		frontier: &mut Vec<(usize, usize, usize)>,
	) {
		if depth_left == 0 || count <= MESH_BVH_LEAF_SIZE * 4 {
			frontier.push((node_idx, first, count));
			return;
		}
		let mut bmin = [f32::INFINITY; 3];
		let mut bmax = [f32::NEG_INFINITY; 3];
		let mut cmin = [f32::INFINITY; 3];
		let mut cmax = [f32::NEG_INFINITY; 3];
		for &ti in &tri_indices[first..first + count] {
			let (tmin, tmax, tc) = tri_bounds[ti as usize];
			for a in 0..3 {
				bmin[a] = bmin[a].min(tmin[a]);
				bmax[a] = bmax[a].max(tmax[a]);
				cmin[a] = cmin[a].min(tc[a]);
				cmax[a] = cmax[a].max(tc[a]);
			}
		}
		nodes[node_idx].min = bmin;
		nodes[node_idx].max = bmax;
		let extents = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
		let axis = if extents[1] > extents[0] && extents[1] >= extents[2] {
			1
		} else if extents[2] > extents[0] {
			2
		} else {
			0
		};
		if extents[axis] <= 1.0e-7 {
			nodes[node_idx].left_or_first = first as u32;
			nodes[node_idx].count = count as u32;
			return;
		}
		let split = 0.5 * (cmin[axis] + cmax[axis]);
		let mut i = first;
		let mut j = first + count;
		while i < j {
			let ti = tri_indices[i] as usize;
			if tri_bounds[ti].2[axis] < split {
				i += 1;
			} else {
				j -= 1;
				tri_indices.swap(i, j);
			}
		}
		let left_count = i - first;
		let left_count = if left_count == 0 || left_count == count {
			count / 2
		} else {
			left_count
		};
		let right_count = count - left_count;
		let left_child = nodes.len();
		nodes.push(MeshBvhNode {
			min: [0.0; 3],
			left_or_first: first as u32,
			max: [0.0; 3],
			count: left_count as u32,
		});
		nodes.push(MeshBvhNode {
			min: [0.0; 3],
			left_or_first: (first + left_count) as u32,
			max: [0.0; 3],
			count: right_count as u32,
		});
		nodes[node_idx].left_or_first = left_child as u32;
		nodes[node_idx].count = 0;
		Self::collect_parallel_frontier(
			left_child,
			first,
			left_count,
			depth_left - 1,
			tri_bounds,
			tri_indices,
			nodes,
			frontier,
		);
		Self::collect_parallel_frontier(
			left_child + 1,
			first + left_count,
			right_count,
			depth_left - 1,
			tri_bounds,
			tri_indices,
			nodes,
			frontier,
		);
	}

	fn subdivide(
		node_idx: usize,
		first: usize,
		count: usize,
		tri_bounds: &[([f32; 3], [f32; 3], [f32; 3])],
		tri_indices: &mut [u32],
		nodes: &mut Vec<MeshBvhNode>,
	) {
		let mut bmin = [f32::INFINITY; 3];
		let mut bmax = [f32::NEG_INFINITY; 3];
		let mut cmin = [f32::INFINITY; 3];
		let mut cmax = [f32::NEG_INFINITY; 3];
		for &ti in &tri_indices[first..first + count] {
			let (tmin, tmax, tc) = tri_bounds[ti as usize];
			for a in 0..3 {
				bmin[a] = bmin[a].min(tmin[a]);
				bmax[a] = bmax[a].max(tmax[a]);
				cmin[a] = cmin[a].min(tc[a]);
				cmax[a] = cmax[a].max(tc[a]);
			}
		}
		nodes[node_idx].min = bmin;
		nodes[node_idx].max = bmax;
		if count <= MESH_BVH_LEAF_SIZE {
			nodes[node_idx].left_or_first = first as u32;
			nodes[node_idx].count = count as u32;
			return;
		}
		let extents = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
		let axis = if extents[1] > extents[0] && extents[1] >= extents[2] {
			1
		} else if extents[2] > extents[0] {
			2
		} else {
			0
		};
		if extents[axis] <= 1.0e-7 {
			nodes[node_idx].left_or_first = first as u32;
			nodes[node_idx].count = count as u32;
			return;
		}
		let split = 0.5 * (cmin[axis] + cmax[axis]);
		let mut i = first;
		let mut j = first + count;
		while i < j {
			let ti = tri_indices[i] as usize;
			if tri_bounds[ti].2[axis] < split {
				i += 1;
			} else {
				j -= 1;
				tri_indices.swap(i, j);
			}
		}
		let left_count = i - first;
		let left_count = if left_count == 0 || left_count == count {
			count / 2
		} else {
			left_count
		};
		let right_count = count - left_count;
		let left_child = nodes.len();
		nodes.push(MeshBvhNode {
			min: [0.0; 3],
			left_or_first: first as u32,
			max: [0.0; 3],
			count: left_count as u32,
		});
		nodes.push(MeshBvhNode {
			min: [0.0; 3],
			left_or_first: (first + left_count) as u32,
			max: [0.0; 3],
			count: right_count as u32,
		});
		nodes[node_idx].left_or_first = left_child as u32;
		nodes[node_idx].count = 0;
		Self::subdivide(
			left_child,
			first,
			left_count,
			tri_bounds,
			tri_indices,
			nodes,
		);
		Self::subdivide(
			left_child + 1,
			first + left_count,
			right_count,
			tri_bounds,
			tri_indices,
			nodes,
		);
	}

	fn intersect(
		&self,
		mesh: &MeshData,
		local: Ray,
		mut best_dist: f32,
	) -> Option<(usize, f32, Vec2)> {
		let triangles = mesh.indices.as_chunks::<3>().0;
		let mut best: Option<(usize, f32, Vec2)> = None;
		let mut stack = [0u32; 64];
		let mut sp = 0usize;
		ray_aabb_t_near(local, self.nodes[0].min, self.nodes[0].max, best_dist)?;
		stack[sp] = 0;
		sp += 1;
		while sp > 0 {
			sp -= 1;
			let node = self.nodes[stack[sp] as usize];
			if node.count > 0 {
				let start = node.left_or_first as usize;
				let end = start + node.count as usize;
				for &tri_idx in &self.tri_indices[start..end] {
					let [a, b, c] = triangles[tri_idx as usize];
					let (v0, v1, v2) = (
						mesh.vertices[a as usize].position,
						mesh.vertices[b as usize].position,
						mesh.vertices[c as usize].position,
					);
					let Some(tri_hit) = local.try_intersect_triangle(v0, v1, v2) else {
						continue;
					};
					if tri_hit.distance >= 0.0 && tri_hit.distance < best_dist {
						best_dist = tri_hit.distance;
						best = Some((tri_idx as usize, tri_hit.distance, tri_hit.barycentric));
					}
				}
			} else {
				let left_idx = node.left_or_first;
				let right_idx = left_idx + 1;
				let left_node = self.nodes[left_idx as usize];
				let right_node = self.nodes[right_idx as usize];
				let t_left = ray_aabb_t_near(local, left_node.min, left_node.max, best_dist);
				let t_right = ray_aabb_t_near(local, right_node.min, right_node.max, best_dist);
				match (t_left, t_right) {
					(Some(tl), Some(tr)) => {
						if sp + 2 <= stack.len() {
							if tl <= tr {
								stack[sp] = right_idx;
								stack[sp + 1] = left_idx;
							} else {
								stack[sp] = left_idx;
								stack[sp + 1] = right_idx;
							}
							sp += 2;
						}
					}
					(Some(_), None) => {
						if sp < stack.len() {
							stack[sp] = left_idx;
							sp += 1;
						}
					}
					(None, Some(_)) => {
						if sp < stack.len() {
							stack[sp] = right_idx;
							sp += 1;
						}
					}
					(None, None) => {}
				}
			}
		}
		best
	}
}

/// Return `mesh`'s local-space bounds, recomputing them when the cached
/// `bounds` field is stale.
fn local_bounds(mesh: &MeshData) -> Aabb {
	if !mesh.bounds_dirty {
		return mesh.bounds;
	}
	let mut bounds = None::<Aabb>;
	for vertex in &mesh.vertices {
		let point = Aabb {
			min: vertex.position,
			max: vertex.position,
		};
		bounds.get_or_insert(point).expand(point);
	}
	bounds.unwrap_or_default()
}

fn validate_mesh(mesh: &MeshData) -> Result<()> {
	if !mesh.indices.len().is_multiple_of(3)
		|| mesh
			.indices
			.iter()
			.any(|index| *index as usize >= mesh.vertices.len())
		|| mesh.vertices.iter().any(|v| {
			!v.position.is_finite() || !v.normal.is_finite() || !v.uv.is_finite() || !v.color.is_finite()
		}) {
		return Err(Error::invalid_argument(
			"render::MeshData requires finite vertices and in-range triangle indices",
		));
	}
	Ok(())
}

/// Accumulate local transforms up to the root, returning a world-space Mat4.
pub(super) fn world_transform(node: &SceneNode, nodes: &HashMap<SceneNodeId, &SceneNode>) -> Mat4 {
	let mut result = node.local_transform.get_matrix();
	let mut parent = node.parent;
	while parent.0 != 0 {
		let value = nodes[&parent];
		result *= value.local_transform.get_matrix();
		parent = value.parent;
	}
	result
}

pub(super) fn is_visible(node: &SceneNode, nodes: &HashMap<SceneNodeId, &SceneNode>) -> bool {
	if !node.visible {
		return false;
	}
	let mut parent = node.parent;
	while parent.0 != 0 {
		let value = nodes[&parent];
		if !value.visible {
			return false;
		}
		parent = value.parent;
	}
	true
}
