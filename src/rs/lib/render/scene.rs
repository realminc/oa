//! CPU semantic mesh, material, and scene snapshots, independent of renderer
//! storage.

use std::collections::{HashMap, HashSet};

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

/// Caller-owned CPU semantic scene snapshot.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scene {
	pub meshes: Vec<SceneMesh>,
	/// Material library for this scene.
	pub materials: Vec<SceneMaterial>,
	pub nodes: Vec<SceneNode>,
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
		if node.mesh.0 != 0 && !meshes.contains(&node.mesh) {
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
	let (mesh, _, packets) = compile_packets(scene, false, None)?;
	Ok((mesh, packets.into_iter().map(|draw| draw.packet).collect()))
}

pub(super) struct CompiledSceneDraw {
	pub node_index: usize,
	pub packet: SceneDrawPacket,
	pub world_to_mesh: Mat4,
}

pub(super) fn compile_packets(
	scene: &Scene,
	preserve_front_face: bool,
	glb_shading: Option<(&[super::glb::GlbMeshShading], bool)>,
) -> Result<(MeshData, Vec<Vec2>, Vec<CompiledSceneDraw>)> {
	validate_scene(scene)?;
	let node_by_id: HashMap<_, _> = scene.nodes.iter().map(|node| (node.id, node)).collect();
	let mesh_by_id: HashMap<_, _> = scene.meshes.iter().map(|mesh| (mesh.id, mesh)).collect();
	let mut output = MeshData::default();
	let mut uv1_output = Vec::new();
	let mut packets = Vec::new();
	for (node_index, node) in scene.nodes.iter().enumerate() {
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
		let mirrored = preserve_front_face && world.linear_part().determinant() < 0.0;
		let shading = glb_shading.map(|(rows, _)| &rows[mesh.id.0 as usize - 1]);
		let use_tangents = glb_shading.is_some_and(|(_, use_tangents)| use_tangents);
		let tangents = shading.and_then(|entry| entry.tangents.as_deref());
		let mesh_uv1 = shading.and_then(|entry| entry.uv1.as_deref());
		if glb_shading.is_some() {
			if let Some(uv1) = mesh_uv1 {
				uv1_output.extend_from_slice(uv1);
			} else {
				uv1_output.extend(mesh.data.vertices.iter().map(|v| v.uv));
			}
		}
		output.vertices.extend(
			mesh
				.data
				.vertices
				.iter()
				.enumerate()
				.map(|(index, vertex)| {
					// The GLB render-preview shader consumes tangents through this private
					// packed vertex lane. The public scene continues to carry vertex colors.
					let color = if use_tangents {
						tangents.map_or(crate::vlm::Vec4::default(), |tangents| {
							let tangent = tangents[index];
							let direction = crate::vlm::Vec3 {
								x: tangent.x,
								y: tangent.y,
								z: tangent.z,
							} * world.linear_part();
							crate::vlm::Vec4 {
								x: direction.x,
								y: direction.y,
								z: direction.z,
								w: if mirrored { -tangent.w } else { tangent.w },
							}
						})
					} else {
						vertex.color
					};
					MeshVertex {
						position: world.transform_point(vertex.position),
						normal: if shading.is_none_or(|entry| entry.has_normals) {
							vertex.normal * normal_matrix
						} else {
							crate::vlm::Vec3::default()
						},
						color,
						..*vertex
					}
				}),
		);
		for triangle in mesh.data.indices.as_chunks::<3>().0 {
			let [a, b, c] = *triangle;
			let ordered = if mirrored { [a, c, b] } else { [a, b, c] };
			for index in ordered {
				output.indices.push(
					base
						.checked_add(index)
						.ok_or_else(|| Error::out_of_range("render::Scene index overflows u32"))?,
				);
			}
		}
		let index_count = u32::try_from(mesh.data.indices.len())
			.map_err(|_| Error::out_of_range("render::Scene index count exceeds u32"))?;
		packets.push(CompiledSceneDraw {
			node_index,
			packet: SceneDrawPacket {
				index_start,
				index_count,
				material_id: node.material,
			},
			world_to_mesh: Mat4::new_from_affine(normal_matrix.transpose(), Default::default()),
		});
	}
	Ok((output, uv1_output, packets))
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
	let mut hit: Option<SceneHit> = None;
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
		if local.try_intersect_aabb(bounds.min, bounds.max).is_none() {
			continue;
		}
		for (triangle, indices) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
			let [a, b, c] = *indices;
			let (v0, v1, v2) = (
				mesh.vertices[a as usize].position,
				mesh.vertices[b as usize].position,
				mesh.vertices[c as usize].position,
			);
			let Some(triangle_hit) = local.try_intersect_triangle(v0, v1, v2) else {
				continue;
			};
			if triangle_hit.distance < 0.0 || hit.is_some_and(|hit| triangle_hit.distance >= hit.distance)
			{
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
	}
	hit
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
fn world_transform(node: &SceneNode, nodes: &HashMap<SceneNodeId, &SceneNode>) -> Mat4 {
	let mut result = node.local_transform.get_matrix();
	let mut parent = node.parent;
	while parent.0 != 0 {
		let value = nodes[&parent];
		result *= value.local_transform.get_matrix();
		parent = value.parent;
	}
	result
}

fn is_visible(node: &SceneNode, nodes: &HashMap<SceneNodeId, &SceneNode>) -> bool {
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
