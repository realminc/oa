use super::*;

use std::{
	cell::OnceCell,
	collections::{HashMap, HashSet},
	hash::{DefaultHasher, Hasher},
	rc::Rc,
};

use crate::{
	Error, Result,
	render::material::SurfaceMaterial,
	runtime::{MeshBuffer, OVERLAY_VERTEX_STRIDE, RuntimeHandle},
	vlm::{Mat4, Vec3},
};

use super::super::{
	Aabb, MeshData, MeshVertex, Scene, SceneDrawPacket, SceneMeshId,
	io::glb::GlbMeshShading,
	scene::{is_visible, validate_scene_graph},
};

#[cfg(feature = "viewer")]
#[derive(Clone, Copy, Default)]
pub(crate) struct SceneSelectionHighlight<'a> {
	pub(crate) selected: &'a [usize],
	pub(crate) primary: &'a [usize],
	pub(crate) hovered: &'a [usize],
	/// Optional per-node visibility override (Isolate View) evaluated during
	/// packet emission so isolation never mutates `SceneModel` or drops cached geometry.
	pub(crate) visible_nodes: Option<&'a [bool]>,
}

/// GPU instanced 3D viewport overlay payload (joint spheres, tapered bone
/// pyramids, and LRA line triads) submitted as part of a scene frame.
pub(crate) struct SceneOverlayPayload {
	/// Per-instance 80-byte records (`world_x`, `world_y`, `world_z`, `base_rgba`, `edge_rgba`).
	pub(crate) sphere_instances: Vec<[f32; 20]>,
	pub(crate) bone_instances: Vec<[f32; 20]>,
	/// Unlit world-space line vertices (`position.xyz`, `[alpha, 0, 0]`, `srgb.rgb`).
	pub(crate) line_vertices: Vec<[f32; 9]>,
	pub(crate) key_dir: [f32; 3],
	pub(crate) fill_dir: [f32; 3],
	pub(crate) edge_width_px: f32,
	/// `true` draws through scene geometry (x-ray, own cleared depth);
	/// `false` depth-tests against the scene depth buffer.
	pub(crate) xray: bool,
}

impl SceneOverlayPayload {
	pub(crate) fn is_empty(&self) -> bool {
		self.sphere_instances.is_empty()
			&& self.bone_instances.is_empty()
			&& self.line_vertices.is_empty()
	}
}

#[derive(Default)]
pub(crate) struct ScenePreview<'a> {
	pub(crate) post: Option<&'a ScenePostConfig>,
	pub(crate) studio: StudioLighting,
	pub(crate) composite_over_canvas: bool,
	#[cfg(feature = "viewer")]
	pub(crate) selection: SceneSelectionHighlight<'a>,
	pub(crate) overlay: Option<SceneOverlayPayload>,
}

pub(crate) fn build_material_params(
	material: &SurfaceMaterial,
	inspection_mode: u32,
	occlusion_strength: f32,
	transmission: f32,
	coat_normal_scale: f32,
) -> [u8; MATERIAL_PARAMS_SIZE] {
	let mut data = [0_u8; MATERIAL_PARAMS_SIZE];
	let mut write = |offset: usize, value: f32| {
		data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
	};
	for (index, value) in material.base_color.iter().enumerate() {
		write(index * 4, *value);
	}
	write(12, material.metalness);
	write(16, material.roughness);
	write(20, material.normal_scale);
	write(24, material.specular_ior);
	write(28, material.emission_scale);
	for (index, value) in material.specular_color.iter().enumerate() {
		write(32 + index * 4, *value);
	}
	write(44, material.opacity);
	for (index, value) in material.emission_color.iter().enumerate() {
		write(48 + index * 4, *value);
	}
	write(64, material.uv_scale[0]);
	write(68, material.uv_scale[1]);
	write(72, material.uv_offset[0]);
	write(76, material.uv_offset[1]);
	write(80, occlusion_strength);
	write(84, material.uv_rotation);
	write(92, material.alpha_cutoff);
	write(96, transmission);
	write(100, material.coat_weight);
	write(104, material.coat_roughness);
	write(108, material.coat_ior);
	write(112, coat_normal_scale);
	write(116, material.diffuse_roughness);
	write(
		120,
		if transmission > 0.0 {
			material.transmission_thickness
		} else {
			0.0
		},
	);
	write(124, material.transmission_depth);
	for (index, value) in material.transmission_color.into_iter().enumerate() {
		write(128 + index * 4, value);
	}
	write(140, material.specular_anisotropy);
	for (index, value) in material.coat_color.into_iter().enumerate() {
		write(144 + index * 4, value);
	}
	write(156, material.specular_anisotropy_rotation);
	for (index, value) in material.sheen_color.into_iter().enumerate() {
		write(160 + index * 4, value);
	}
	write(172, material.sheen_weight);
	for (index, value) in material.subsurface_color.into_iter().enumerate() {
		write(176 + index * 4, value);
	}
	write(188, material.subsurface_weight);
	for (index, value) in material.subsurface_radius.into_iter().enumerate() {
		write(192 + index * 4, value);
	}
	write(204, material.sheen_roughness);
	data[60..64].copy_from_slice(&inspection_mode.to_le_bytes());
	data[88..92].copy_from_slice(&u32::from(material.unlit).to_le_bytes());
	data
}

pub(crate) fn mesh_vertex_bytes(mesh: &MeshData) -> Vec<u8> {
	let mut out = Vec::with_capacity(mesh.vertices.len() * VERTEX_STRIDE);
	for vertex in &mesh.vertices {
		pack_mesh_vertex(&mut out, vertex, vertex.uv);
	}
	out
}

pub(crate) fn pack_mesh_vertex(out: &mut Vec<u8>, v: &MeshVertex, uv1: crate::vlm::Vec2) {
	for value in [
		v.position.x,
		v.position.y,
		v.position.z,
		v.normal.x,
		v.normal.y,
		v.normal.z,
		v.uv.x,
		v.uv.y,
		v.color.x,
		v.color.y,
		v.color.z,
		v.color.w,
		uv1.x,
		uv1.y,
	] {
		out.extend_from_slice(&value.to_le_bytes());
	}
}

/// Byte stride of one `SceneNodeRecord` in the compute input table: three
/// affine column vectors plus a `uint4` holding the parent index.
pub(crate) const SCENE_NODE_STRIDE: usize = 64;
/// Sentinel parent link marking a root node in the node table.
pub(crate) const SCENE_NODE_NONE: u32 = u32::MAX;

pub(crate) fn pack_scene_node(out: &mut Vec<u8>, local: &Mat4, parent: u32, depth: u32) {
	let start = out.len();
	out.reserve(SCENE_NODE_STRIDE);
	for axis in 0..3 {
		for row in &local.m {
			out.extend_from_slice(&row[axis].to_le_bytes());
		}
	}
	out.extend_from_slice(&parent.to_le_bytes());
	out.extend_from_slice(&depth.to_le_bytes());
	out.extend_from_slice(&[0; 8]);
	debug_assert_eq!(out.len() - start, SCENE_NODE_STRIDE);
}

/// Geometric summary of one compiled draw packet for depth sorting and
/// emissive proxy-light extraction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PacketSurfaceMeta {
	/// AABB midpoint for back-to-front transparent sorting.
	pub(crate) center: crate::vlm::Vec3,
	/// Triangle area-weighted surface centroid.
	pub(crate) centroid: crate::vlm::Vec3,
	/// Total surface area of triangles in this packet (world units²).
	pub(crate) area: f32,
	/// Half-diagonal of the packet's AABB.
	pub(crate) radius: f32,
	/// Area-weighted outward unit normal, or zero for closed symmetric meshes.
	pub(crate) mean_normal: crate::vlm::Vec3,
}

/// Byte stride of one `SkinVertexRecord` in `scene_skinning.comp.slang` (48 bytes).
pub(crate) const SKIN_RECORD_STRIDE: usize = 48;
/// Bit 0 in `SkinVertexRecord::flags`: transform tangent xyz preserving handedness w.
pub(crate) const SKIN_FLAG_TANGENTS: u32 = 1;

#[derive(Clone)]
pub(crate) struct SceneMeshBuffers {
	pub(crate) vertices: Rc<MeshBuffer>,
	pub(crate) indices: Rc<MeshBuffer>,
	pub(crate) skin_records: Option<Rc<MeshBuffer>>,
}

/// Mesh-local geometric summary precomputed once in [`PackedSceneGeometry::compile`]
/// so [`PackedSceneGeometry::prepare`] transforms bounds and surface metadata in
/// O(1) per draw instead of re-scanning every vertex and triangle on each transform edit.
#[derive(Clone, Copy)]
pub(crate) struct LocalMeshSummary {
	pub(crate) vertex_bounds: Aabb,
	pub(crate) tri_bounds: Aabb,
	pub(crate) centroid: crate::vlm::Vec3,
	pub(crate) area: f32,
	pub(crate) weighted_normal: crate::vlm::Vec3,
}

impl LocalMeshSummary {
	pub(crate) fn empty() -> Self {
		let empty = unbounded_accumulator();
		Self {
			vertex_bounds: empty,
			tri_bounds: empty,
			centroid: Vec3::default(),
			area: 0.0,
			weighted_normal: Vec3::default(),
		}
	}

	pub(crate) fn from_mesh(mesh: &MeshData) -> Self {
		let mut vertex_bounds = unbounded_accumulator();
		for vertex in &mesh.vertices {
			include_point(&mut vertex_bounds, vertex.position);
		}
		let mut tri_bounds = unbounded_accumulator();
		let mut area = 0.0_f32;
		let mut weighted_pos = Vec3::default();
		let mut weighted_normal = Vec3::default();
		for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
			let p0 = mesh.vertices[a as usize].position;
			let p1 = mesh.vertices[b as usize].position;
			let p2 = mesh.vertices[c as usize].position;
			include_point(&mut tri_bounds, p0);
			include_point(&mut tri_bounds, p1);
			include_point(&mut tri_bounds, p2);
			let cross = (p1 - p0).cross(p2 - p0);
			let tri_area = 0.5 * cross.length();
			if tri_area.is_finite() && tri_area > 0.0 {
				area += tri_area;
				weighted_pos += (p0 + p1 + p2) * (tri_area / 3.0);
				weighted_normal += cross * 0.5;
			}
		}
		let center = if tri_bounds.min.x.is_finite() {
			tri_bounds.min * 0.5 + tri_bounds.max * 0.5
		} else {
			Vec3::default()
		};
		Self {
			vertex_bounds,
			tri_bounds,
			centroid: if area > 1e-12 {
				weighted_pos * (1.0 / area)
			} else {
				center
			},
			area,
			weighted_normal,
		}
	}

	pub(crate) fn world_meta(
		&self,
		world: &Mat4,
		normal_matrix: &crate::vlm::Mat3,
		det: f32,
		reflected: bool,
	) -> PacketSurfaceMeta {
		let bounds = transform_aabb(self.tri_bounds, world);
		let center = if bounds.min.x.is_finite() {
			bounds.min * 0.5 + bounds.max * 0.5
		} else {
			Vec3::default()
		};
		let area_scale = det.abs().powf(2.0 / 3.0);
		let area = self.area * area_scale;
		// Cofactor(L) = det(L) * L^{-T}; transforming the local area-weighted normal
		// by `normal_matrix` (and matching winding sign on reflection) yields the
		// exact world-space area-weighted normal direction in O(1).
		let wn = self.weighted_normal * *normal_matrix;
		let oriented = if (det < 0.0) ^ reflected { -wn } else { wn };
		PacketSurfaceMeta {
			center,
			centroid: if self.area > 1e-12 {
				world.transform_point(self.centroid)
			} else {
				center
			},
			area,
			radius: if bounds.min.x.is_finite() {
				((bounds.max - bounds.min).length() * 0.5).max(1e-4)
			} else {
				1e-4
			},
			mean_normal: oriented.try_normalized().unwrap_or_default(),
		}
	}
}

pub(crate) struct MeshRange {
	pub(crate) start: u32,
	pub(crate) count: u32,
	pub(crate) summary: LocalMeshSummary,
}

/// Mesh-local streams, shared by all instances and display modes of an asset.
pub(crate) struct PackedSceneGeometry {
	pub(crate) vertices: Vec<u8>,
	/// The second half of the GLB triangle stream reverses winding for reflections.
	pub(crate) triangles: Vec<u8>,
	/// Packed 48-byte `SkinVertexRecord` entries for every skinned mesh vertex.
	pub(crate) skin_records: Vec<u8>,
	/// Mesh IDs whose vertices are deformed on GPU by `scene_skinning.comp`.
	pub(crate) skinned_meshes: HashSet<SceneMeshId>,
	pub(crate) index_count: u32,
	pub(crate) ranges: HashMap<SceneMeshId, MeshRange>,
	pub(crate) wire: OnceCell<Vec<u8>>,
	pub(crate) vertex_buffer: OnceCell<Rc<MeshBuffer>>,
	pub(crate) triangle_buffer: OnceCell<Rc<MeshBuffer>>,
	pub(crate) wire_buffer: OnceCell<Rc<MeshBuffer>>,
	pub(crate) skin_records_buffer: OnceCell<Rc<MeshBuffer>>,
	pub(crate) fingerprint: OnceCell<u64>,
	pub(crate) tangents: bool,
}

pub(crate) struct PreparedSceneGeometry {
	/// Per-node table consumed by the scene-transform compute pass:
	/// `SCENE_NODE_STRIDE` bytes per scene node in `scene.nodes` order.
	pub(crate) nodes: Vec<u8>,
	/// Maximum hierarchy depth across all nodes (`0` = flat scene).
	pub(crate) max_depth: u32,
	pub(crate) packets: Vec<PreparedSceneDraw>,
	pub(crate) packet_meta: Vec<PacketSurfaceMeta>,
	pub(crate) bounds: Aabb,
}

pub(crate) struct PreparedSceneDraw {
	pub(crate) node_index: usize,
	pub(crate) packet: SceneDrawPacket,
	pub(crate) world: Mat4,
	pub(crate) world_to_mesh: Mat4,
	pub(crate) local_center: [f32; 3],
	pub(crate) local_radius: f32,
}

impl PackedSceneGeometry {
	pub(in crate::render) fn compile(
		scene: &Scene,
		shading: Option<&[GlbMeshShading]>,
		animation: Option<&super::super::SceneAnimation>,
	) -> Result<Self> {
		super::super::validate_scene(scene)?;
		let visible_meshes = shading.is_none().then(|| {
			let nodes = scene.nodes.iter().map(|node| (node.id, node)).collect();
			scene
				.nodes
				.iter()
				.filter(|node| node.mesh.0 != 0 && is_visible(node, &nodes))
				.map(|node| node.mesh)
				.collect::<HashSet<_>>()
		});
		// Map mesh_index -> (skin_idx, palette_base, palette_len) using the exact
		// deterministic running joint offset shared with `SceneAnimation::update_gpu_skin_palettes`.
		let mut skin_by_mesh: HashMap<usize, (usize, u32, u32)> = HashMap::new();
		if let Some(anim) = animation {
			let mut running_base = 0u32;
			for (skin_idx, skin) in anim.skins.iter().enumerate() {
				let Some(skel) = anim.skeletons.get(skin.binding.skeleton_index) else {
					continue;
				};
				let joint_count = u32::try_from(skel.skeleton.joint_count())
					.map_err(|_| Error::out_of_range("skeleton joint count exceeds u32"))?;
				skin_by_mesh.insert(skin.mesh_index, (skin_idx, running_base, joint_count));
				running_base = running_base
					.checked_add(joint_count)
					.ok_or_else(|| Error::out_of_range("scene skinning palette exceeds u32"))?;
			}
		}
		let mut vertices = Vec::new();
		let mut triangles = Vec::new();
		let mut skin_records = Vec::new();
		let mut skinned_meshes = HashSet::new();
		let mut ranges = HashMap::new();
		let mut index_count = 0u32;
		for mesh in &scene.meshes {
			if visible_meshes
				.as_ref()
				.is_some_and(|ids| !ids.contains(&mesh.id))
			{
				ranges.insert(
					mesh.id,
					MeshRange {
						start: index_count,
						count: 0,
						summary: LocalMeshSummary::empty(),
					},
				);
				continue;
			}
			let summary = LocalMeshSummary::from_mesh(&mesh.data);
			let base = u32::try_from(vertices.len() / VERTEX_STRIDE)
				.map_err(|_| Error::out_of_range("scene vertex count exceeds u32"))?;
			let mesh_idx = mesh.id.0 as usize - 1;
			let row = shading.and_then(|rows| rows.get(mesh_idx));
			let active_skin =
				skin_by_mesh
					.get(&mesh_idx)
					.and_then(|&(skin_idx, palette_base, palette_len)| {
						let skin = animation?.skins.get(skin_idx)?;
						(skin.bind_positions.len() == mesh.data.vertices.len()
							&& skin.bind_normals.len() == mesh.data.vertices.len()
							&& skin.binding.influences.len() == mesh.data.vertices.len()
							&& palette_len > 0)
							.then_some((skin, palette_base, palette_len))
					});
			let skin_has_tangents = active_skin.is_some_and(|(skin, _, _)| {
				skin.bind_tangents.is_some() && row.is_some_and(|r| r.tangents.is_some())
			});
			if let Some((skin, palette_base, palette_len)) = active_skin {
				skinned_meshes.insert(mesh.id);
				skin_records.reserve(mesh.data.vertices.len() * SKIN_RECORD_STRIDE);
				let flags = if skin_has_tangents {
					SKIN_FLAG_TANGENTS
				} else {
					0
				};
				for (index, inf) in skin.binding.influences.iter().enumerate() {
					let dst_vertex = base
						.checked_add(
							u32::try_from(index)
								.map_err(|_| Error::out_of_range("skinned vertex index exceeds u32"))?,
						)
						.ok_or_else(|| Error::out_of_range("skinned vertex index exceeds u32"))?;
					skin_records.extend_from_slice(&dst_vertex.to_le_bytes());
					skin_records.extend_from_slice(&palette_base.to_le_bytes());
					skin_records.extend_from_slice(&palette_len.to_le_bytes());
					skin_records.extend_from_slice(&flags.to_le_bytes());
					for &joint in &inf.joints {
						skin_records.extend_from_slice(&u32::from(joint).to_le_bytes());
					}
					for &weight in &inf.weights {
						skin_records.extend_from_slice(&weight.to_le_bytes());
					}
				}
			}
			for (index, vertex) in mesh.data.vertices.iter().enumerate() {
				let mut vertex = *vertex;
				if let Some((skin, _, _)) = active_skin {
					// Always store immutable bind-pose attributes so GPU skinning
					// never double-transforms CPU-deformed vertices.
					vertex.position = skin.bind_positions[index];
					vertex.normal = skin.bind_normals[index];
				}
				if shading.is_some() {
					vertex.color = active_skin
						.and_then(|(skin, _, _)| skin.bind_tangents.as_ref())
						.filter(|_| skin_has_tangents)
						.and_then(|values| values.get(index))
						.or_else(|| {
							row
								.and_then(|row| row.tangents.as_ref())
								.and_then(|values| values.get(index))
						})
						.copied()
						.unwrap_or_default();
					if row.is_some_and(|row| !row.has_normals) {
						vertex.normal = Vec3::default();
					}
				}
				let uv1 = row
					.and_then(|row| row.uv1.as_ref())
					.and_then(|uvs| uvs.get(index))
					.copied()
					.unwrap_or(vertex.uv);
				pack_mesh_vertex(&mut vertices, &vertex, uv1);
			}
			let count = u32::try_from(mesh.data.indices.len())
				.map_err(|_| Error::out_of_range("scene mesh index count exceeds u32"))?;
			ranges.insert(
				mesh.id,
				MeshRange {
					start: index_count,
					count,
					summary,
				},
			);
			index_count = index_count
				.checked_add(count)
				.ok_or_else(|| Error::out_of_range("scene index count exceeds u32"))?;
			for &index in &mesh.data.indices {
				let index = base
					.checked_add(index)
					.ok_or_else(|| Error::out_of_range("scene vertex index exceeds u32"))?;
				triangles.extend_from_slice(&index.to_le_bytes());
			}
		}
		if shading.is_some() {
			index_count
				.checked_mul(2)
				.ok_or_else(|| Error::out_of_range("scene reflected index stream exceeds u32"))?;
			let canonical = triangles.len();
			triangles.reserve(canonical);
			for start in (0..canonical).step_by(12) {
				triangles.extend_from_within(start..start + 4);
				triangles.extend_from_within(start + 8..start + 12);
				triangles.extend_from_within(start + 4..start + 8);
			}
		}
		Ok(Self {
			vertices,
			triangles,
			skin_records,
			skinned_meshes,
			index_count,
			ranges,
			wire: OnceCell::new(),
			vertex_buffer: OnceCell::new(),
			triangle_buffer: OnceCell::new(),
			wire_buffer: OnceCell::new(),
			skin_records_buffer: OnceCell::new(),
			fingerprint: OnceCell::new(),
			tangents: shading.is_some(),
		})
	}

	pub(crate) fn prepare(&self, scene: &Scene) -> Result<PreparedSceneGeometry> {
		validate_scene_graph(scene, |id| self.ranges.contains_key(&id))?;
		// The compute pass indexes the table by `scene.nodes` position, so every
		// node — mesh-bearing or transform-only — occupies one record.
		let node_count = scene.nodes.len();
		let index_of: HashMap<_, _> = scene
			.nodes
			.iter()
			.enumerate()
			.map(|(index, node)| {
				u32::try_from(index)
					.map(|index| (node.id, index))
					.map_err(|_| Error::out_of_range("scene node index exceeds u32"))
			})
			.collect::<Result<_>>()?;
		let mut parent_indices: Vec<Option<usize>> = Vec::with_capacity(node_count);
		let mut parent_u32s: Vec<u32> = Vec::with_capacity(node_count);
		let mut local_matrices: Vec<Mat4> = Vec::with_capacity(node_count);
		for node in &scene.nodes {
			let parent = if node.parent.0 == 0 {
				parent_indices.push(None);
				SCENE_NODE_NONE
			} else {
				let p = index_of[&node.parent];
				parent_indices.push(Some(p as usize));
				p
			};
			parent_u32s.push(parent);
			local_matrices.push(node.local_transform.get_matrix());
		}
		// Resolve world matrices, effective visibility, and topological hierarchy
		// depth once in O(N) via memoization (handles arbitrary parent ordering).
		let mut world_cache: Vec<Option<Mat4>> = vec![None; node_count];
		let mut vis_cache: Vec<Option<bool>> = vec![None; node_count];
		let mut depth_cache: Vec<u32> = vec![0; node_count];
		let mut max_depth = 0u32;
		let mut stack: Vec<usize> = Vec::new();
		for start in 0..node_count {
			if world_cache[start].is_some() {
				continue;
			}
			let mut cur = start;
			while world_cache[cur].is_none() {
				stack.push(cur);
				match parent_indices[cur] {
					Some(p) if world_cache[p].is_none() => cur = p,
					_ => break,
				}
			}
			while let Some(idx) = stack.pop() {
				let (world, vis, depth) = match parent_indices[idx] {
					Some(p) => (
						local_matrices[idx] * world_cache[p].expect("parent world resolved"),
						scene.nodes[idx].visible && vis_cache[p].expect("parent visibility resolved"),
						depth_cache[p].saturating_add(1),
					),
					None => (local_matrices[idx], scene.nodes[idx].visible, 0),
				};
				world_cache[idx] = Some(world);
				vis_cache[idx] = Some(vis);
				depth_cache[idx] = depth;
				max_depth = max_depth.max(depth);
			}
		}
		let mut node_table = Vec::with_capacity(node_count * SCENE_NODE_STRIDE);
		for idx in 0..node_count {
			pack_scene_node(
				&mut node_table,
				&local_matrices[idx],
				parent_u32s[idx],
				depth_cache[idx],
			);
		}
		let mut packets = Vec::new();
		let mut packet_meta = Vec::new();
		let mut bounds = unbounded_accumulator();
		for (node_index, node) in scene.nodes.iter().enumerate() {
			let Some(range) = self.ranges.get(&node.mesh) else {
				continue;
			};
			if range.count == 0 || !vis_cache[node_index].unwrap_or(false) {
				continue;
			}
			let world = world_cache[node_index].expect("node world resolved");
			let normal = world
				.try_normal_matrix(crate::vlm::INVERSE_TOLERANCE)
				.ok_or_else(|| Error::invalid_argument("render::Scene world transform is singular"))?;
			let det = world.linear_part().determinant();
			let reflected = self.tangents && det < 0.0;
			let world_vbounds = transform_aabb(range.summary.vertex_bounds, &world);
			if world_vbounds.min.x.is_finite() {
				include_point(&mut bounds, world_vbounds.min);
				include_point(&mut bounds, world_vbounds.max);
			}
			let tb = range.summary.tri_bounds;
			let (local_center, local_radius) = if tb.min.x.is_finite() {
				let c = tb.min * 0.5 + tb.max * 0.5;
				let r = ((tb.max - tb.min).length() * 0.5).max(1e-4);
				([c.x, c.y, c.z], r)
			} else {
				([0.0; 3], 1e-4)
			};
			packet_meta.push(range.summary.world_meta(&world, &normal, det, reflected));
			packets.push(PreparedSceneDraw {
				node_index,
				packet: SceneDrawPacket {
					index_start: range.start + if reflected { self.index_count } else { 0 },
					index_count: range.count,
					material_id: node.material,
				},
				world,
				world_to_mesh: Mat4::new_from_affine(normal.transpose(), Vec3::default()),
				local_center,
				local_radius,
			});
		}
		Ok(PreparedSceneGeometry {
			nodes: node_table,
			max_depth,
			packets,
			packet_meta,
			bounds,
		})
	}

	pub(crate) fn indices(&self, wireframe: bool) -> &[u8] {
		if !wireframe {
			return &self.triangles;
		}
		self.wire.get_or_init(|| {
			let canonical = &self.triangles[..self.index_count as usize * 4];
			let mut wire = Vec::with_capacity(canonical.len() * 2);
			for triangle in canonical.as_chunks::<12>().0 {
				let (a, rest) = triangle.split_at(4);
				let (b, c) = rest.split_at(4);
				for index in [a, b, b, c, c, a] {
					wire.extend_from_slice(index);
				}
			}
			wire
		})
	}

	pub(crate) fn skin_record_count(&self) -> u32 {
		(self.skin_records.len() / SKIN_RECORD_STRIDE) as u32
	}

	pub(crate) fn is_skinned_mesh(&self, mesh_id: SceneMeshId) -> bool {
		self.skinned_meshes.contains(&mesh_id)
	}

	pub(crate) fn gpu_buffers(
		&self,
		runtime: &RuntimeHandle,
		wireframe: bool,
	) -> Result<SceneMeshBuffers> {
		let index_cell = if wireframe {
			&self.wire_buffer
		} else {
			&self.triangle_buffer
		};
		let has_skins = !self.skin_records.is_empty();
		let need_v = self.vertex_buffer.get().is_none();
		let need_i = index_cell.get().is_none();
		let need_s = has_skins && self.skin_records_buffer.get().is_none();
		if need_v || need_i || need_s {
			let mut batch: Vec<(&[u8], vk::BufferUsageFlags)> = Vec::with_capacity(3);
			if need_v {
				let v_usage = if has_skins {
					vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT
						| vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT
						| vk::BufferUsageFlagBits::TRANSFER_SRC_BIT
				} else {
					vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT
				};
				batch.push((&self.vertices, v_usage));
			}
			if need_i {
				batch.push((
					self.indices(wireframe),
					vk::BufferUsageFlagBits::INDEX_BUFFER_BIT,
				));
			}
			if need_s {
				batch.push((
					&self.skin_records,
					vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
				));
			}
			let mut uploaded = runtime.upload_static_mesh_buffers(&batch)?.into_iter();
			if need_v && let Some(vb) = uploaded.next() {
				let _ = self.vertex_buffer.set(vb);
			}
			if need_i && let Some(ib) = uploaded.next() {
				let _ = index_cell.set(ib);
			}
			if need_s && let Some(sb) = uploaded.next() {
				let _ = self.skin_records_buffer.set(sb);
			}
		}
		Ok(SceneMeshBuffers {
			vertices: self
				.vertex_buffer
				.get()
				.expect("vertex buffer populated")
				.clone(),
			indices: index_cell.get().expect("index buffer populated").clone(),
			skin_records: self.skin_records_buffer.get().cloned(),
		})
	}

	pub(crate) fn fingerprint(&self) -> u64 {
		*self.fingerprint.get_or_init(|| {
			let mut hash = DefaultHasher::new();
			hash.write(&self.vertices);
			hash.write(&self.triangles);
			hash.write(&self.skin_records);
			hash.finish()
		})
	}
}

pub(crate) fn include_point(bounds: &mut Aabb, point: Vec3) {
	bounds.min.x = bounds.min.x.min(point.x);
	bounds.min.y = bounds.min.y.min(point.y);
	bounds.min.z = bounds.min.z.min(point.z);
	bounds.max.x = bounds.max.x.max(point.x);
	bounds.max.y = bounds.max.y.max(point.y);
	bounds.max.z = bounds.max.z.max(point.z);
}

pub(crate) fn unbounded_accumulator() -> Aabb {
	let splat = |v| Vec3 { x: v, y: v, z: v };
	Aabb {
		min: splat(f32::INFINITY),
		max: splat(f32::NEG_INFINITY),
	}
}

/// Transform an axis-aligned bounding box by an affine row-vector `Mat4`
/// (Arvo 1990) in O(1) — 9 multiply-adds instead of scanning every mesh vertex.
pub(crate) fn transform_aabb(aabb: Aabb, world: &Mat4) -> Aabb {
	if !aabb.min.x.is_finite() {
		return aabb;
	}
	let center = (aabb.min + aabb.max) * 0.5;
	let half = (aabb.max - aabb.min) * 0.5;
	let wc = world.transform_point(center);
	let ex =
		world.m[0][0].abs() * half.x + world.m[1][0].abs() * half.y + world.m[2][0].abs() * half.z;
	let ey =
		world.m[0][1].abs() * half.x + world.m[1][1].abs() * half.y + world.m[2][1].abs() * half.z;
	let ez =
		world.m[0][2].abs() * half.x + world.m[1][2].abs() * half.y + world.m[2][2].abs() * half.z;
	let e = Vec3 {
		x: ex,
		y: ey,
		z: ez,
	};
	Aabb {
		min: wc - e,
		max: wc + e,
	}
}

/// Build the static unit UV sphere + 4-sided tapered bone pyramid vertex/index
/// buffers for GPU instanced 3D skeleton overlays.
///
/// Returns `(vertex_bytes, index_bytes, (sphere_index_count, bone_index_first, bone_index_count, bone_vertex_offset))`.
pub(crate) fn build_overlay_unit_meshes() -> (Vec<u8>, Vec<u8>, (u32, u32, u32, i32)) {
	let mut verts: Vec<[f32; 9]> = Vec::new();
	let mut indices: Vec<u32> = Vec::new();

	// 1. Unit UV sphere (6 stacks x 12 slices = 62 verts, 120 CCW outward tris).
	//    Store local unit-sphere `(x, y, z)` in the `bary` channel so the overlay
	//    fragment shader isolates exclusively the 3 orthogonal great-circle rings
	//    (`y = 0` horizontal equator, `x = 0` and `z = 0` front/side meridians)
	//    rather than drawing all latitude/longitude tessellation slices.
	const STACKS: usize = 6;
	const SLICES: usize = 12;
	verts.push([0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
	for s in 1..STACKS {
		let phi = std::f32::consts::PI * (s as f32 / STACKS as f32);
		let y = phi.cos();
		let r = phi.sin();
		for k in 0..SLICES {
			let theta = std::f32::consts::TAU * (k as f32 / SLICES as f32);
			let x = r * theta.cos();
			let z = r * theta.sin();
			verts.push([x, y, z, x, y, z, x, y, z]);
		}
	}
	let south = verts.len() as u32;
	verts.push([0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0]);
	for k in 0..SLICES as u32 {
		let next = (k + 1) % SLICES as u32;
		indices.extend_from_slice(&[0, 1 + next, 1 + k]);
	}
	for s in 0..(STACKS - 2) as u32 {
		let row0 = 1 + s * SLICES as u32;
		let row1 = row0 + SLICES as u32;
		for k in 0..SLICES as u32 {
			let next = (k + 1) % SLICES as u32;
			indices.extend_from_slice(&[row0 + k, row0 + next, row1 + next]);
			indices.extend_from_slice(&[row0 + k, row1 + next, row1 + k]);
		}
	}
	let last_row = 1 + (STACKS - 2) as u32 * SLICES as u32;
	for k in 0..SLICES as u32 {
		let next = (k + 1) % SLICES as u32;
		indices.extend_from_slice(&[south, last_row + k, last_row + next]);
	}
	let sphere_index_count = indices.len() as u32;

	// 2. Unit 4-sided tapered bone pyramid: base at y=0 with corners (±1,0,0),
	//    (0,0,±1), tip at (0,1,0). Faceted flat normals + barycentric ridge edges
	//    on the 4 shaft triangles (cap triangles carry bary=(1,1,1) -> no diagonal).
	let bone_vertex_offset = verts.len() as i32;
	let bone_index_first = indices.len() as u32;
	let c0 = [1.0f32, 0.0, 0.0];
	let c1 = [0.0f32, 0.0, 1.0];
	let c2 = [-1.0f32, 0.0, 0.0];
	let c3 = [0.0f32, 0.0, -1.0];
	let tip = [0.0f32, 1.0, 0.0];
	let push_tri = |verts: &mut Vec<[f32; 9]>,
	                indices: &mut Vec<u32>,
	                p0: [f32; 3],
	                p1: [f32; 3],
	                p2: [f32; 3],
	                edges: bool| {
		let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
		let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
		let nx = e1[1] * e2[2] - e1[2] * e2[1];
		let ny = e1[2] * e2[0] - e1[0] * e2[2];
		let nz = e1[0] * e2[1] - e1[1] * e2[0];
		let inv = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-8).recip();
		let n = [nx * inv, ny * inv, nz * inv];
		let base_idx = (verts.len() as i32 - bone_vertex_offset) as u32;
		let (b0, b1, b2) = if edges {
			([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
		} else {
			([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
		};
		verts.push([p0[0], p0[1], p0[2], n[0], n[1], n[2], b0[0], b0[1], b0[2]]);
		verts.push([p1[0], p1[1], p1[2], n[0], n[1], n[2], b1[0], b1[1], b1[2]]);
		verts.push([p2[0], p2[1], p2[2], n[0], n[1], n[2], b2[0], b2[1], b2[2]]);
		indices.extend_from_slice(&[base_idx, base_idx + 1, base_idx + 2]);
	};
	// 4 outward CCW shaft facets + 2 outward CCW base cap facets.
	push_tri(&mut verts, &mut indices, c0, tip, c1, true);
	push_tri(&mut verts, &mut indices, c1, tip, c2, true);
	push_tri(&mut verts, &mut indices, c2, tip, c3, true);
	push_tri(&mut verts, &mut indices, c3, tip, c0, true);
	push_tri(&mut verts, &mut indices, c0, c1, c2, false);
	push_tri(&mut verts, &mut indices, c0, c2, c3, false);
	let bone_index_count = indices.len() as u32 - bone_index_first;

	let mut vb_bytes = Vec::with_capacity(verts.len() * OVERLAY_VERTEX_STRIDE);
	for v in &verts {
		for f in v {
			vb_bytes.extend_from_slice(&f.to_le_bytes());
		}
	}
	let mut ib_bytes = Vec::with_capacity(indices.len() * 4);
	for idx in &indices {
		ib_bytes.extend_from_slice(&idx.to_le_bytes());
	}
	(
		vb_bytes,
		ib_bytes,
		(
			sphere_index_count,
			bone_index_first,
			bone_index_count,
			bone_vertex_offset,
		),
	)
}
