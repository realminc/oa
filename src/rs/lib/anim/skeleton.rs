//! Topologically ordered skeletal hierarchy, bind/rest transforms, and
//! zero-allocation forward kinematics / skinning palette evaluation.

use std::collections::{HashMap, VecDeque};

use crate::{
	Error, Result,
	core::Transform,
	vlm::{INVERSE_TOLERANCE, Mat4, Vec3},
};

use super::Joint;

/// One joint in a validated, topologically sorted [`Skeleton`].
///
/// Every parent precedes all of its children (`parent < index`), so forward
/// kinematics executes in one contiguous linear pass with no recursion.
#[derive(Clone, Debug, PartialEq)]
pub struct SkeletonJoint {
	/// Short display name (e.g. `"thigh_l"`).
	pub name: String,
	/// Full hierarchy path (e.g. `"root/pelvis/thigh_l"`).
	pub path: String,
	/// Parent joint index within [`Skeleton::joints`], or `None` for a root.
	pub parent: Option<u32>,
	/// Tree depth (`0` for roots).
	pub depth: u16,
	/// Maya-semantic joint authoring metadata (orientation, limits, DOF, stiffness).
	pub joint: Joint,
	/// Local rest transform applied when a joint has no active animation channel.
	pub rest_transform: Transform,
	/// Bind-pose world (skeleton-space) matrix.
	pub bind_transform: Mat4,
	/// Precomputed inverse of the bind matrix (`inv(bind_transform)`), or authored
	/// glTF `inverseBindMatrices` entry.
	pub inverse_bind_matrix: Mat4,
	/// Cached distance from this joint to its parent in rest pose.
	pub bone_length: f32,
}

/// Directed parent-to-child bone edge inside a [`Skeleton`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoneEdge {
	pub parent: u32,
	pub child: u32,
}

/// Validated, cache-friendly, topologically ordered skeletal hierarchy.
#[derive(Clone, Debug, PartialEq)]
pub struct Skeleton {
	id: u32,
	name: String,
	joints: Vec<SkeletonJoint>,
	bone_edges: Vec<BoneEdge>,
	/// Contiguous BFS depth level boundaries: level `d` occupies
	/// `level_offsets[d]..level_offsets[d + 1]`.
	level_offsets: Vec<u32>,
	name_map: HashMap<String, u32>,
	path_map: HashMap<String, u32>,
}

impl Skeleton {
	/// Validate an arbitrary joint list, topologically sort it by breadth-first
	/// depth level (parents strictly before children), and return `(skeleton, old_to_new)`.
	///
	/// # Errors
	///
	/// Returns an error if `joints` is empty, contains an out-of-range parent,
	/// contains a cycle, or has non-finite transforms.
	pub fn new(
		id: u32,
		name: impl Into<String>,
		joints: Vec<SkeletonJoint>,
	) -> Result<(Self, Vec<u32>)> {
		let count = joints.len();
		if count == 0 {
			return Err(Error::invalid_argument(
				"Skeleton requires at least one joint",
			));
		}
		if count > u16::MAX as usize {
			return Err(Error::out_of_range(
				"Skeleton joint count exceeds supported u16 limit",
			));
		}

		let mut children: Vec<Vec<usize>> = vec![Vec::new(); count];
		let mut roots = Vec::new();
		for (i, joint) in joints.iter().enumerate() {
			joint.rest_transform.validate()?;
			if !joint.bind_transform.is_finite() || !joint.inverse_bind_matrix.is_finite() {
				return Err(Error::invalid_argument(
					"Skeleton bind and inverse bind matrices must be finite",
				));
			}
			match joint.parent {
				None => roots.push(i),
				Some(parent) => {
					let p = parent as usize;
					if p >= count || p == i {
						return Err(Error::invalid_argument(
							"Skeleton joint parent index is out of range or self-referential",
						));
					}
					children[p].push(i);
				}
			}
		}

		// BFS topological ordering so joints are grouped by contiguous depth level.
		let mut queue = VecDeque::with_capacity(count);
		let mut order = Vec::with_capacity(count);
		let mut depths = vec![0_u16; count];
		for &root in &roots {
			queue.push_back(root);
		}
		while let Some(idx) = queue.pop_front() {
			order.push(idx);
			let next_depth = depths[idx].saturating_add(1);
			for &child in &children[idx] {
				depths[child] = next_depth;
				queue.push_back(child);
			}
		}
		if order.len() != count {
			return Err(Error::invalid_argument(
				"Skeleton hierarchy contains a cycle or disconnected component",
			));
		}

		let mut old_to_new = vec![0_u32; count];
		for (new_idx, &old_idx) in order.iter().enumerate() {
			old_to_new[old_idx] = new_idx as u32;
		}

		let mut sorted = Vec::with_capacity(count);
		let mut bone_edges = Vec::with_capacity(count.saturating_sub(roots.len()));
		let mut level_offsets = Vec::new();
		let mut name_map = HashMap::with_capacity(count);
		let mut path_map = HashMap::with_capacity(count);
		let mut current_depth: Option<u16> = None;

		for (new_idx, &old_idx) in order.iter().enumerate() {
			let mut entry = joints[old_idx].clone();
			let depth = depths[old_idx];
			if current_depth != Some(depth) {
				level_offsets.push(new_idx as u32);
				current_depth = Some(depth);
			}
			entry.depth = depth;
			entry.parent = entry.parent.map(|p| old_to_new[p as usize]);
			entry.bone_length = entry.rest_transform.position().length();
			if let Some(parent_new) = entry.parent {
				bone_edges.push(BoneEdge {
					parent: parent_new,
					child: new_idx as u32,
				});
			}
			path_map.entry(entry.path.clone()).or_insert(new_idx as u32);
			name_map.entry(entry.name.clone()).or_insert(new_idx as u32);
			sorted.push(entry);
		}
		level_offsets.push(count as u32);

		Ok((
			Self {
				id,
				name: name.into(),
				joints: sorted,
				bone_edges,
				level_offsets,
				name_map,
				path_map,
			},
			old_to_new,
		))
	}

	/// Build a validated [`Skeleton`] from OpenUSD `Skeleton` attributes.
	///
	/// Joint paths use `/` delimiters (e.g. `"root/pelvis/spine_01"`). Parent
	/// relationships are inferred from each path's prefix. Missing
	/// `rest_transforms` or `bind_transforms` are derived cleanly from the
	/// available array (or identity if neither is supplied).
	///
	/// # Errors
	///
	/// Returns an error if `joint_paths` is empty, transform array lengths do not
	/// match `joint_paths`, or matrices are non-finite.
	pub fn from_usd_paths(
		id: u32,
		name: impl Into<String>,
		joint_paths: &[String],
		bind_transforms: Option<&[Mat4]>,
		rest_transforms: Option<&[Mat4]>,
	) -> Result<(Self, Vec<u32>)> {
		let count = joint_paths.len();
		if count == 0 {
			return Err(Error::invalid_argument(
				"USD Skeleton requires at least one joint path",
			));
		}
		if let Some(bind) = bind_transforms
			&& bind.len() != count
		{
			return Err(Error::invalid_argument(
				"USD Skeleton bindTransforms length must match joints count",
			));
		}
		if let Some(rest) = rest_transforms
			&& rest.len() != count
		{
			return Err(Error::invalid_argument(
				"USD Skeleton restTransforms length must match joints count",
			));
		}

		// Map path -> original index to infer parents from slash-delimited paths.
		let mut by_path = HashMap::with_capacity(count);
		for (i, path) in joint_paths.iter().enumerate() {
			by_path.insert(path.as_str(), i as u32);
		}
		let mut parents = vec![None; count];
		for (i, path) in joint_paths.iter().enumerate() {
			let mut prefix = path.as_str();
			while let Some((parent_path, _)) = prefix.rsplit_once('/') {
				if let Some(&parent_idx) = by_path.get(parent_path)
					&& parent_idx as usize != i
				{
					parents[i] = Some(parent_idx);
					break;
				}
				prefix = parent_path;
			}
		}

		// Build rest local transforms and bind world matrices.
		let mut locals = Vec::with_capacity(count);
		for i in 0..count {
			let local_mat = if let Some(rest) = rest_transforms {
				rest[i]
			} else if let Some(bind) = bind_transforms {
				if let Some(p) = parents[i] {
					bind[p as usize]
						.try_affine_inverse(INVERSE_TOLERANCE)
						.map_or(bind[i], |parent_inv| bind[i] * parent_inv)
				} else {
					bind[i]
				}
			} else {
				Mat4::identity()
			};
			let mut transform = Transform::default();
			if local_mat.is_finite() && transform.set_matrix(local_mat).is_err() {
				// Fall back to translation-only if a degenerate rest matrix occurs.
				transform = Transform::default();
				transform.set_position(Vec3 {
					x: local_mat.m[3][0],
					y: local_mat.m[3][1],
					z: local_mat.m[3][2],
				});
			}
			locals.push(transform);
		}

		// Compute fallback bind matrices if bindTransforms was omitted.
		let mut fallback_bind = vec![Mat4::identity(); count];
		if bind_transforms.is_none() {
			// Iterative parent propagation (handles arbitrary input order).
			let mut resolved = vec![false; count];
			for _ in 0..count {
				let mut progress = false;
				for i in 0..count {
					if resolved[i] {
						continue;
					}
					match parents[i] {
						None => {
							fallback_bind[i] = locals[i].get_matrix();
							resolved[i] = true;
							progress = true;
						}
						Some(p) if resolved[p as usize] => {
							fallback_bind[i] = locals[i].get_matrix() * fallback_bind[p as usize];
							resolved[i] = true;
							progress = true;
						}
						_ => {}
					}
				}
				if !progress {
					break;
				}
			}
		}

		let mut joints = Vec::with_capacity(count);
		for i in 0..count {
			let path = joint_paths[i].clone();
			let short_name = path
				.rsplit_once('/')
				.map_or(path.as_str(), |(_, leaf)| leaf)
				.to_owned();
			let bind = bind_transforms.map_or(fallback_bind[i], |b| b[i]);
			let inv_bind = bind
				.try_affine_inverse(INVERSE_TOLERANCE)
				.or_else(|| bind.try_inverse(INVERSE_TOLERANCE))
				.unwrap_or_else(Mat4::identity);
			let rest = locals[i];
			joints.push(SkeletonJoint {
				name: short_name,
				path,
				parent: parents[i],
				depth: 0,
				joint: Joint::from(rest),
				rest_transform: rest,
				bind_transform: bind,
				inverse_bind_matrix: inv_bind,
				bone_length: rest.position().length(),
			});
		}

		Self::new(id, name, joints)
	}

	/// Stable skeleton identity.
	pub const fn id(&self) -> u32 {
		self.id
	}

	/// Human-readable skeleton name.
	pub fn name(&self) -> &str {
		&self.name
	}

	/// Update the skeleton's display name (for example on namespace rename/move).
	pub fn set_name(&mut self, name: impl Into<String>) {
		self.name = name.into();
	}

	/// Update one joint's display name while keeping its lookup map consistent.
	pub fn set_joint_name(&mut self, index: usize, name: impl Into<String>) {
		if let Some(joint) = self.joints.get_mut(index) {
			joint.name = name.into();
			self.name_map.clear();
			for (i, j) in self.joints.iter().enumerate() {
				self.name_map.entry(j.name.clone()).or_insert(i as u32);
			}
		}
	}

	/// All joints in topological level order.
	pub fn joints(&self) -> &[SkeletonJoint] {
		&self.joints
	}

	/// Number of joints.
	pub fn joint_count(&self) -> usize {
		self.joints.len()
	}

	/// Cached `(parent, child)` bone edges for display and traversal.
	pub fn bone_edges(&self) -> &[BoneEdge] {
		&self.bone_edges
	}

	/// Contiguous depth-level ranges `[level_offsets[d]..level_offsets[d + 1]]`.
	pub fn level_offsets(&self) -> &[u32] {
		&self.level_offsets
	}

	/// Look up a joint index by full path, falling back to short leaf name.
	pub fn find_joint(&self, path_or_name: &str) -> Option<u32> {
		if let Some(&idx) = self.path_map.get(path_or_name) {
			return Some(idx);
		}
		if let Some(&idx) = self.name_map.get(path_or_name) {
			return Some(idx);
		}
		path_or_name
			.rsplit_once('/')
			.and_then(|(_, leaf)| self.name_map.get(leaf).copied())
	}

	/// Fill `out` with every joint's local rest transform without reallocating
	/// when capacity is already sufficient.
	pub fn fill_rest_local_transforms(&self, out: &mut Vec<Transform>) {
		out.clear();
		out.reserve(self.joints.len());
		for joint in &self.joints {
			out.push(joint.rest_transform);
		}
	}

	/// Evaluate world-space joint matrices in one flat topological pass.
	///
	/// Uses OA's row-vector convention: `world[i] = local[i] * world[parent]`.
	/// `local_transforms.len()` must be at least `self.joint_count()`.
	pub fn compute_world_transforms(
		&self,
		local_transforms: &[Transform],
		root_world: Mat4,
		out_world: &mut Vec<Mat4>,
	) {
		let count = self.joints.len();
		out_world.resize(count, Mat4::identity());
		for i in 0..count {
			let local = local_transforms[i].get_matrix();
			let parent_world = match self.joints[i].parent {
				Some(p) => out_world[p as usize],
				None => root_world,
			};
			out_world[i] = local * parent_world;
		}
	}

	/// Evaluate rest-pose world matrices under `root_world`.
	pub fn compute_rest_world_transforms(&self, root_world: Mat4, out_world: &mut Vec<Mat4>) {
		let count = self.joints.len();
		out_world.resize(count, Mat4::identity());
		for i in 0..count {
			let local = self.joints[i].rest_transform.get_matrix();
			let parent_world = match self.joints[i].parent {
				Some(p) => out_world[p as usize],
				None => root_world,
			};
			out_world[i] = local * parent_world;
		}
	}

	/// Compute linear-blend skinning matrices in one tight pass:
	/// `palette[j] = geom_bind * inverse_bind[j] * world[j] * mesh_world_inv`.
	///
	/// Under OA's row-vector convention, transforming a bind-pose mesh-space
	/// vertex `v` by `palette[j]` maps `v` through:
	/// 1. `geom_bind` (mesh bind space -> skeleton space)
	/// 2. `inverse_bind[j]` (skeleton space -> joint `j` local space)
	/// 3. `world[j]` (joint `j` local space -> animated world space)
	/// 4. `mesh_world_inv` (animated world space -> target mesh space; pass
	///    `Mat4::identity()` to produce world-space skinned vertices directly)
	pub fn compute_skinning_palette(
		&self,
		world_transforms: &[Mat4],
		geom_bind: Mat4,
		mesh_world_inv: Mat4,
		out_palette: &mut Vec<Mat4>,
	) {
		let count = self.joints.len();
		out_palette.resize(count, Mat4::identity());
		for i in 0..count {
			out_palette[i] =
				geom_bind * self.joints[i].inverse_bind_matrix * world_transforms[i] * mesh_world_inv;
		}
	}
}
