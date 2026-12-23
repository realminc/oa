//! Shared scene-level skeletal animation, skinning, and live pose evaluation
//! attached to imported GLB/glTF and OpenUSD assets.

use std::{
	collections::{HashMap, hash_map::DefaultHasher},
	hash::{Hash, Hasher},
};

use crate::{
	Transform,
	anim::skin_vertices,
	core::{AnimWrapMode, AnimationClip, AnimationClipData, ClipEvalCursor, Skeleton, SkinBinding},
	vlm::{INVERSE_TOLERANCE, Mat4, Vec3, Vec4},
};

use super::{Aabb, Scene, SceneNodeId, glb::GlbMeshShading};

/// One skeleton bound to its owning scene hierarchy nodes.
#[derive(Clone, Debug)]
pub struct SceneSkeleton {
	/// Topologically sorted OA skeleton.
	pub skeleton: Skeleton,
	/// Optional parent container node in `Scene::nodes` (e.g. `SkelRoot` / `StageRoot`),
	/// whose world transform maps skeleton-local space into world space.
	pub root_node: Option<usize>,
	/// Maps `joint_index` -> `Scene::nodes` index so joints participate directly in
	/// Outliner selection, Properties editing, and Transform Gizmo manipulation.
	pub joint_nodes: Vec<Option<usize>>,
	/// Fixed world-space display radius per joint, computed once at skeleton
	/// creation from the rest pose so joint spheres and bone pyramid bases never
	/// dynamically rescale when joints animate or move.
	pub joint_display_radii: Vec<f32>,
	/// Diagonal of the skeleton's rest-pose world bounds, or `1.0` for
	/// degenerate bounds. Normalizes the viewport's uniform display radius.
	pub rest_scale: f32,
	/// Fixed joint-local orthonormal basis `[u, v, axis]` baked once from the
	/// bind/rest pose so each joint sphere's poles align with the bone axis
	/// (north pole on the outgoing pyramid base, south pole on the incoming
	/// pyramid tip) and its `0°/90°/180°/270°` meridians align with the pyramid
	/// base corners as the joint rotates.
	pub joint_bind_frames: Vec<[Vec3; 3]>,
	/// Per-skeleton active clip index in [`SceneAnimation::clips`], or `None`
	/// when this skeleton is held in its bind/rest pose.
	pub active_clip: Option<usize>,
}

/// Bind-pose geometry and skinning weights for one skinned mesh in a scene.
#[derive(Clone, Debug)]
pub struct SkinnedMeshBind {
	/// Index into `Scene::meshes`.
	pub mesh_index: usize,
	/// Index into `Scene::nodes` that instances this skinned mesh.
	pub node_index: usize,
	/// Driving skeleton and per-vertex influences.
	pub binding: SkinBinding,
	/// Immutable bind-pose vertex positions.
	pub bind_positions: Vec<Vec3>,
	/// Immutable bind-pose vertex normals.
	pub bind_normals: Vec<Vec3>,
	/// Immutable bind-pose vertex tangents (when present).
	pub bind_tangents: Option<Vec<Vec4>>,
}

/// Scene-level animation container plus reusable zero-allocation evaluation buffers.
#[derive(Clone, Debug, Default)]
pub struct SceneAnimation {
	pub skeletons: Vec<SceneSkeleton>,
	pub clips: Vec<AnimationClip>,
	pub skins: Vec<SkinnedMeshBind>,
	/// Immutable rest-pose local transforms for every node in `Scene::nodes`.
	pub rest_node_transforms: Vec<Transform>,
	/// Default clip index selected by the asset (e.g. USD `skel:animationSource`).
	pub default_clip: usize,
	/// Fast O(1) lookup from `SceneNodeId` -> `(skeleton_index, joint_index)`.
	pub joint_node_map: HashMap<SceneNodeId, (usize, u32)>,
	// Reusable evaluation scratch buffers (zero per-frame allocations).
	cursor: ClipEvalCursor,
	clip_cursors: Vec<ClipEvalCursor>,
	last_clip: Option<usize>,
	skeleton_locals: Vec<Vec<Transform>>,
	skeleton_worlds: Vec<Vec<Mat4>>,
	skin_palette: Vec<Mat4>,
	deformed_positions: Vec<Vec3>,
	deformed_normals: Vec<Vec3>,
	deformed_tangents: Vec<Vec4>,
	/// Flat row-major bone matrices (`64` bytes per joint) for all skins in
	/// `self.skins` order, uploaded directly to the GPU skinning compute pass.
	gpu_skin_palette_bytes: Vec<u8>,
	/// Content fingerprint of `gpu_skin_palette_bytes` for per-slot caching.
	gpu_skin_palette_fp: u64,
	/// True when GPU bone palettes advanced without running CPU vertex skinning.
	cpu_skin_dirty: bool,
}

impl SceneAnimation {
	/// Rebuild derived lookup maps and initial rest-pose world joint matrices.
	pub fn finalize(&mut self, scene: &Scene) {
		self.rest_node_transforms = scene.nodes.iter().map(|n| n.local_transform).collect();
		self.joint_node_map.clear();
		self.skeleton_locals.clear();
		self.skeleton_worlds.clear();
		for (skel_idx, skel) in self.skeletons.iter().enumerate() {
			let count = skel.skeleton.joint_count();
			let mut locals = Vec::with_capacity(count);
			skel.skeleton.fill_rest_local_transforms(&mut locals);
			self.skeleton_locals.push(locals);
			self.skeleton_worlds.push(vec![Mat4::identity(); count]);
			for (joint_idx, &node_opt) in skel.joint_nodes.iter().enumerate() {
				if let Some(node_idx) = node_opt
					&& let Some(node) = scene.nodes.get(node_idx)
				{
					self
						.joint_node_map
						.insert(node.id, (skel_idx, joint_idx as u32));
				}
			}
		}
		self.sync_skeleton_worlds_from_scene(scene);

		// Bake fixed per-joint display radii and bind-pose alignment frames once
		// from the initial rest-pose world matrices so joint spheres and bone bases
		// keep a constant size and stay aligned to the bind-pose bone vectors.
		for (skel_idx, skel) in self.skeletons.iter_mut().enumerate() {
			let worlds = &self.skeleton_worlds[skel_idx];
			let count = skel.skeleton.joint_count().min(worlds.len());
			(skel.joint_display_radii, skel.rest_scale) =
				compute_joint_display_sizes(&skel.skeleton, &worlds[..count]);
			skel.joint_bind_frames = compute_fixed_joint_bind_frames(&skel.skeleton, &worlds[..count]);
		}
		self.update_gpu_skin_palettes(scene);
	}

	/// Whether this asset has at least one skeleton.
	pub fn has_skeletons(&self) -> bool {
		!self.skeletons.is_empty()
	}

	/// Whether this asset has at least one animation clip.
	pub fn has_clips(&self) -> bool {
		!self.clips.is_empty()
	}

	/// Clear cached clip evaluation cursors so the next evaluation restarts cleanly.
	pub(super) fn reset_eval_cache(&mut self) {
		self.cursor.reset();
		for cursor in &mut self.clip_cursors {
			cursor.reset();
		}
		self.last_clip = None;
	}

	/// Bind any unassigned skeleton to its own latest [`DenseSkeletalClip`](crate::core::DenseSkeletalClip).
	/// Called once during asset import so every imported skeleton plays its own
	/// animation independently by default.
	pub fn bind_default_skeleton_clips(&mut self) {
		for (skel_idx, skel) in self.skeletons.iter_mut().enumerate() {
			let valid = skel.active_clip.is_some_and(|ci| {
				self.clips.get(ci).is_some_and(|clip| {
					matches!(
						&clip.data,
						AnimationClipData::DenseSkeletal(dense) if dense.skeleton_index == skel_idx
					)
				})
			});
			if !valid {
				skel.active_clip = self.clips.iter().rposition(|clip| {
					matches!(
						&clip.data,
						AnimationClipData::DenseSkeletal(dense) if dense.skeleton_index == skel_idx
					)
				});
			}
		}
	}

	/// All clip indices targeting `skeleton_index`.
	pub fn clips_for_skeleton(&self, skeleton_index: usize) -> Vec<usize> {
		self
			.clips
			.iter()
			.enumerate()
			.filter_map(|(idx, clip)| match &clip.data {
				AnimationClipData::DenseSkeletal(dense) if dense.skeleton_index == skeleton_index => {
					Some(idx)
				}
				_ => None,
			})
			.collect()
	}

	/// Active clip currently assigned to `skeleton_index`, if any.
	pub fn skeleton_active_clip(&self, skeleton_index: usize) -> Option<usize> {
		self
			.skeletons
			.get(skeleton_index)
			.and_then(|skel| skel.active_clip)
			.filter(|&ci| ci < self.clips.len())
	}

	/// Resolve which skeleton owns `node_index` (either as a joint or as `root_node`).
	pub fn skeleton_for_node(&self, scene: &Scene, node_index: usize) -> Option<usize> {
		let node = scene.nodes.get(node_index)?;
		if let Some((skel_idx, _)) = self.joint_for_node(node.id) {
			return Some(skel_idx);
		}
		self
			.skeletons
			.iter()
			.position(|skel| skel.root_node == Some(node_index))
	}

	/// Assign `clip_index` to `skeleton_index` (`None` switches only this
	/// skeleton to bind/rest pose) without disturbing any other skeleton's
	/// active animation. Returns `true` when mesh geometry needs recompilation.
	pub(super) fn set_skeleton_active_clip(
		&mut self,
		scene: &mut Scene,
		mesh_shading: &mut [GlbMeshShading],
		skeleton_index: usize,
		clip_index: Option<usize>,
	) -> bool {
		let Some(skel) = self.skeletons.get_mut(skeleton_index) else {
			return false;
		};
		if let Some(ci) = clip_index {
			let matches_skel = self.clips.get(ci).is_some_and(|clip| {
				matches!(
					&clip.data,
					AnimationClipData::DenseSkeletal(dense) if dense.skeleton_index == skeleton_index
				)
			});
			if !matches_skel {
				return false;
			}
			skel.active_clip = Some(ci);
			if let Some(cursor) = self.clip_cursors.get_mut(ci) {
				cursor.reset();
			}
			return false;
		}
		skel.active_clip = None;
		self.reset_skeleton_to_rest_pose(scene, mesh_shading, skeleton_index)
	}

	/// Reset only `skeleton_index`'s joints to their rest pose, leaving every
	/// other skeleton and root transform untouched.
	pub(super) fn reset_skeleton_to_rest_pose(
		&mut self,
		scene: &mut Scene,
		mesh_shading: &mut [GlbMeshShading],
		skeleton_index: usize,
	) -> bool {
		let Some(skel) = self.skeletons.get(skeleton_index) else {
			return false;
		};
		for (joint_idx, node_opt) in skel.joint_nodes.iter().enumerate() {
			if let Some(node_idx) = *node_opt
				&& let Some(node) = scene.nodes.get_mut(node_idx)
				&& let Some(joint) = skel.skeleton.joints().get(joint_idx)
			{
				node.local_transform = joint.rest_transform;
			}
		}
		self.sync_skeleton_worlds_from_scene(scene);
		self.apply_skinning(scene, mesh_shading)
	}

	/// Return all clip indices that play concurrently in DCC scene playback:
	/// each skeleton plays its own assigned `active_clip`, plus any active
	/// disjoint `NodeTracks` clips.
	pub fn active_scene_clips(&self, primary_clip_index: usize) -> Vec<usize> {
		if self.clips.is_empty() {
			return Vec::new();
		}
		let mut active = Vec::new();
		let mut driven_nodes: std::collections::HashSet<usize> = std::collections::HashSet::new();

		// 1. Every skeleton plays its own unique assigned animation clip.
		for (skel_idx, skel) in self.skeletons.iter().enumerate() {
			if let Some(clip_idx) = skel.active_clip
				&& let Some(clip) = self.clips.get(clip_idx)
				&& matches!(
					&clip.data,
					AnimationClipData::DenseSkeletal(dense) if dense.skeleton_index == skel_idx
				) && !active.contains(&clip_idx)
			{
				active.push(clip_idx);
			}
		}

		// 2. If the primary clip is a NodeTracks clip, include it first among node tracks.
		let primary = primary_clip_index.min(self.clips.len() - 1);
		if let AnimationClipData::NodeTracks(tracks) = &self.clips[primary].data
			&& !tracks.is_empty()
		{
			for track in tracks {
				driven_nodes.insert(track.target_index);
			}
			if !active.contains(&primary) {
				active.push(primary);
			}
		}

		// 3. Also include disjoint NodeTracks clips (non-skeleton animated objects).
		let skeleton_joint_nodes: std::collections::HashSet<usize> = self
			.skeletons
			.iter()
			.flat_map(|s| s.joint_nodes.iter().flatten().copied())
			.collect();
		for (clip_idx, clip) in self.clips.iter().enumerate() {
			if active.contains(&clip_idx) {
				continue;
			}
			if let AnimationClipData::NodeTracks(tracks) = &clip.data {
				let overlaps = tracks.iter().any(|t| {
					driven_nodes.contains(&t.target_index) || skeleton_joint_nodes.contains(&t.target_index)
				});
				if !overlaps && !tracks.is_empty() {
					for track in tracks {
						driven_nodes.insert(track.target_index);
					}
					active.push(clip_idx);
				}
			}
		}

		active
	}

	/// Look up `(skeleton_index, joint_index)` for a `SceneNodeId`.
	pub fn joint_for_node(&self, node_id: SceneNodeId) -> Option<(usize, u32)> {
		self.joint_node_map.get(&node_id).copied()
	}

	/// Evaluated world-space joint matrices for skeleton `skeleton_index`.
	pub fn skeleton_world_matrices(&self, skeleton_index: usize) -> &[Mat4] {
		self
			.skeleton_worlds
			.get(skeleton_index)
			.map_or(&[], Vec::as_slice)
	}

	/// Compute tight world-space bounds across all skeleton joints (useful for
	/// framing skeleton-only USD animation assets).
	pub fn skeleton_bounds(&self) -> Option<Aabb> {
		let mut bounds: Option<Aabb> = None;
		for worlds in &self.skeleton_worlds {
			for mat in worlds {
				let p = Vec3 {
					x: mat.m[3][0],
					y: mat.m[3][1],
					z: mat.m[3][2],
				};
				if !p.is_finite() {
					continue;
				}
				let point = Aabb { min: p, max: p };
				match &mut bounds {
					Some(existing) => existing.expand(point),
					None => bounds = Some(point),
				}
			}
		}
		// Pad slightly so single-joint or flat skeletons have a non-zero framing volume.
		if let Some(ref mut b) = bounds {
			let ext = b.extent();
			let pad = ext.x.max(ext.y).max(ext.z).max(0.1) * 0.05;
			b.min.x -= pad;
			b.min.y -= pad;
			b.min.z -= pad;
			b.max.x += pad;
			b.max.y += pad;
			b.max.z += pad;
		}
		bounds
	}

	/// Reset all nodes, skeletons, and skinned meshes to their immutable rest/bind pose.
	/// Returns `true` if mesh geometry was modified and needs GPU recompilation.
	pub(super) fn reset_to_rest_pose(
		&mut self,
		scene: &mut Scene,
		mesh_shading: &mut [GlbMeshShading],
	) -> bool {
		for (node, &rest) in scene.nodes.iter_mut().zip(&self.rest_node_transforms) {
			node.local_transform = rest;
		}
		self.sync_skeleton_worlds_from_scene(scene);
		for skin in &self.skins {
			if let Some(mesh) = scene.meshes.get_mut(skin.mesh_index) {
				for (v, (&pos, &norm)) in mesh
					.data
					.vertices
					.iter_mut()
					.zip(skin.bind_positions.iter().zip(&skin.bind_normals))
				{
					v.position = pos;
					v.normal = norm;
				}
				super::mesh::compute_bounds(&mut mesh.data);
			}
			if let (Some(bt), Some(shading)) =
				(&skin.bind_tangents, mesh_shading.get_mut(skin.mesh_index))
				&& let Some(ref mut dst) = shading.tangents
			{
				dst.clone_from(bt);
			}
		}
		self.update_gpu_skin_palettes(scene);
		self.cpu_skin_dirty = false;
		!scene.meshes.is_empty()
	}

	/// Recompute all skeleton world matrices from current `Scene::nodes` transforms
	/// (for example after the user edits a joint with the Transform Gizmo or Properties).
	pub fn sync_skeleton_worlds_from_scene(&mut self, scene: &Scene) {
		if self.skeletons.is_empty() {
			return;
		}
		let node_worlds = compute_scene_node_worlds(scene);
		if self.skeleton_worlds.len() != self.skeletons.len() {
			self
				.skeleton_worlds
				.resize_with(self.skeletons.len(), Vec::new);
		}
		if self.skeleton_locals.len() != self.skeletons.len() {
			self
				.skeleton_locals
				.resize_with(self.skeletons.len(), Vec::new);
		}
		for (skel_idx, skel) in self.skeletons.iter().enumerate() {
			let count = skel.skeleton.joint_count();
			let worlds = &mut self.skeleton_worlds[skel_idx];
			worlds.resize(count, Mat4::identity());
			let locals = &mut self.skeleton_locals[skel_idx];
			if locals.len() != count {
				skel.skeleton.fill_rest_local_transforms(locals);
			}
			let all_mapped = skel.joint_nodes.len() == count
				&& skel
					.joint_nodes
					.iter()
					.all(|opt| opt.is_some_and(|idx| idx < node_worlds.len()));
			if all_mapped {
				for (j, node_opt) in skel.joint_nodes.iter().enumerate() {
					if let Some(node_idx) = *node_opt {
						locals[j] = scene.nodes[node_idx].local_transform;
						worlds[j] = node_worlds[node_idx];
					}
				}
			} else {
				let root_world = skel
					.root_node
					.and_then(|idx| node_worlds.get(idx).copied())
					.unwrap_or_else(Mat4::identity);
				skel
					.skeleton
					.compute_world_transforms(locals, root_world, worlds);
			}
		}
	}

	/// Compute flat row-major bone palettes for every skin without deforming
	/// CPU mesh vertices. Used by GPU compute skinning during live playback and
	/// interactive joint manipulation.
	pub(super) fn update_gpu_skin_palettes(&mut self, scene: &Scene) -> bool {
		if self.skins.is_empty() {
			self.gpu_skin_palette_bytes.clear();
			self.gpu_skin_palette_fp = 0;
			return false;
		}
		let node_worlds = compute_scene_node_worlds(scene);
		let total_joints: usize = self
			.skins
			.iter()
			.map(|skin| {
				self
					.skeletons
					.get(skin.binding.skeleton_index)
					.map_or(0, |s| s.skeleton.joint_count())
			})
			.sum();
		self.gpu_skin_palette_bytes.clear();
		self.gpu_skin_palette_bytes.reserve(total_joints * 64);
		let identity = Mat4::identity();
		for skin in &self.skins {
			let Some(skel) = self.skeletons.get(skin.binding.skeleton_index) else {
				continue;
			};
			let joint_count = skel.skeleton.joint_count();
			if let Some(worlds) = self.skeleton_worlds.get(skin.binding.skeleton_index) {
				let mesh_world_inv = node_worlds
					.get(skin.node_index)
					.and_then(|m| {
						m.try_affine_inverse(INVERSE_TOLERANCE)
							.or_else(|| m.try_inverse(INVERSE_TOLERANCE))
					})
					.unwrap_or_else(Mat4::identity);
				skel.skeleton.compute_skinning_palette(
					worlds,
					skin.binding.geom_bind_transform,
					mesh_world_inv,
					&mut self.skin_palette,
				);
			} else {
				self.skin_palette.clear();
			}
			for j in 0..joint_count {
				let mat = self.skin_palette.get(j).unwrap_or(&identity);
				for row in &mat.m {
					for &value in row {
						self
							.gpu_skin_palette_bytes
							.extend_from_slice(&value.to_le_bytes());
					}
				}
			}
		}
		let mut hasher = DefaultHasher::new();
		self.gpu_skin_palette_bytes.hash(&mut hasher);
		self.gpu_skin_palette_fp = hasher.finish();
		true
	}

	/// Packed GPU bone palette bytes (`64` bytes per joint) and content
	/// fingerprint when the scene carries at least one skinned mesh.
	pub(super) fn gpu_skin_palette(&self) -> Option<(&[u8], u64)> {
		(!self.skins.is_empty() && !self.gpu_skin_palette_bytes.is_empty())
			.then_some((&self.gpu_skin_palette_bytes, self.gpu_skin_palette_fp))
	}

	/// Update only the GPU skinning palettes and defer CPU vertex deformation
	/// until a CPU consumer explicitly requests it.
	pub(super) fn update_skinning_gpu_only(&mut self, scene: &Scene) -> bool {
		if self.update_gpu_skin_palettes(scene) {
			self.cpu_skin_dirty = true;
			true
		} else {
			false
		}
	}

	/// Materialize CPU deformed vertices on demand if live GPU playback moved
	/// the skeleton without running CPU skinning.
	pub(super) fn sync_cpu_skinning_if_dirty(
		&mut self,
		scene: &mut Scene,
		mesh_shading: &mut [GlbMeshShading],
	) {
		if self.cpu_skin_dirty {
			let _ = self.apply_skinning(scene, mesh_shading);
		}
	}

	/// Apply live linear-blend skinning to all skinned meshes from current
	/// `skeleton_worlds`. Returns `true` if any skinned mesh vertices were updated.
	pub(super) fn apply_skinning(
		&mut self,
		scene: &mut Scene,
		mesh_shading: &mut [GlbMeshShading],
	) -> bool {
		if self.skins.is_empty() {
			return false;
		}
		let node_worlds = compute_scene_node_worlds(scene);
		self.gpu_skin_palette_bytes.clear();
		for skin in &self.skins {
			let Some(skel) = self.skeletons.get(skin.binding.skeleton_index) else {
				continue;
			};
			let Some(worlds) = self.skeleton_worlds.get(skin.binding.skeleton_index) else {
				continue;
			};
			let mesh_world_inv = node_worlds
				.get(skin.node_index)
				.and_then(|m| {
					m.try_affine_inverse(INVERSE_TOLERANCE)
						.or_else(|| m.try_inverse(INVERSE_TOLERANCE))
				})
				.unwrap_or_else(Mat4::identity);
			skel.skeleton.compute_skinning_palette(
				worlds,
				skin.binding.geom_bind_transform,
				mesh_world_inv,
				&mut self.skin_palette,
			);
			for mat in &self.skin_palette {
				for row in &mat.m {
					for &value in row {
						self
							.gpu_skin_palette_bytes
							.extend_from_slice(&value.to_le_bytes());
					}
				}
			}

			let vcount = skin.bind_positions.len();
			self.deformed_positions.resize(vcount, Vec3::default());
			self.deformed_normals.resize(vcount, Vec3::default());
			let has_tangents = skin.bind_tangents.is_some()
				&& mesh_shading
					.get(skin.mesh_index)
					.is_some_and(|s| s.tangents.is_some());
			if has_tangents {
				self.deformed_tangents.resize(vcount, Vec4::default());
			}

			skin_vertices(
				&skin.bind_positions,
				&skin.bind_normals,
				skin.bind_tangents.as_deref(),
				&skin.binding.influences,
				&self.skin_palette,
				&mut self.deformed_positions,
				&mut self.deformed_normals,
				has_tangents.then(|| &mut self.deformed_tangents[..vcount]),
			);

			if let Some(mesh) = scene.meshes.get_mut(skin.mesh_index) {
				for (v, (&pos, &norm)) in mesh
					.data
					.vertices
					.iter_mut()
					.zip(self.deformed_positions.iter().zip(&self.deformed_normals))
				{
					v.position = pos;
					v.normal = norm;
				}
				super::mesh::compute_bounds(&mut mesh.data);
			}
			if has_tangents
				&& let Some(shading) = mesh_shading.get_mut(skin.mesh_index)
				&& let Some(ref mut dst) = shading.tangents
				&& dst.len() == vcount
			{
				dst.copy_from_slice(&self.deformed_tangents[..vcount]);
			}
		}
		let mut hasher = DefaultHasher::new();
		self.gpu_skin_palette_bytes.hash(&mut hasher);
		self.gpu_skin_palette_fp = hasher.finish();
		self.cpu_skin_dirty = false;
		true
	}

	/// Evaluate clip `clip_index` at `time_seconds`, updating scene node
	/// transforms, skeleton world matrices, and skinned mesh vertices.
	///
	/// Returns `true` if visible mesh geometry changed (so cached compiled Vulkan
	/// geometry should be invalidated). Skeleton-only scenes return `false` so
	/// playback runs with zero mesh buffer uploads.
	pub(super) fn evaluate(
		&mut self,
		scene: &mut Scene,
		mesh_shading: &mut [GlbMeshShading],
		clip_index: usize,
		time_seconds: f32,
		wrap_mode: AnimWrapMode,
	) -> bool {
		self.evaluate_inner(
			scene,
			mesh_shading,
			clip_index,
			time_seconds,
			wrap_mode,
			true,
		)
	}

	fn evaluate_inner(
		&mut self,
		scene: &mut Scene,
		mesh_shading: &mut [GlbMeshShading],
		clip_index: usize,
		time_seconds: f32,
		wrap_mode: AnimWrapMode,
		sync_cpu_vertices: bool,
	) -> bool {
		if clip_index >= self.clips.len() {
			return false;
		}
		if self.last_clip != Some(clip_index) {
			self.cursor.reset();
			self.last_clip = Some(clip_index);
			// Restore rest pose before switching clips so un-animated joints don't retain old poses.
			for (node, &rest) in scene.nodes.iter_mut().zip(&self.rest_node_transforms) {
				node.local_transform = rest;
			}
		}

		let mut mesh_dirty = false;
		let clip = &self.clips[clip_index];
		match &clip.data {
			AnimationClipData::DenseSkeletal(dense) => {
				let skel_idx = dense.skeleton_index;
				if let Some(skel) = self.skeletons.get(skel_idx) {
					if self.skeleton_locals.len() <= skel_idx {
						self.skeleton_locals.resize_with(skel_idx + 1, Vec::new);
					}
					let locals = &mut self.skeleton_locals[skel_idx];
					skel.skeleton.fill_rest_local_transforms(locals);
					let t = clip.wrap_time(time_seconds, wrap_mode);
					dense.sample_into(t, &mut self.cursor, locals);

					// Sync sampled joint locals onto their paired SceneNodes so Outliner,
					// Properties, and Transform Gizmo reflect the live pose.
					for (joint_idx, &local) in locals.iter().enumerate() {
						if let Some(Some(node_idx)) = skel.joint_nodes.get(joint_idx)
							&& let Some(node) = scene.nodes.get_mut(*node_idx)
						{
							node.local_transform = local;
						}
					}

					// Fast forward-kinematics pass under root_node's world matrix.
					let root_world = skel
						.root_node
						.map(|idx| scene_node_world(scene, idx))
						.unwrap_or_else(Mat4::identity);
					if self.skeleton_worlds.len() <= skel_idx {
						self.skeleton_worlds.resize_with(skel_idx + 1, Vec::new);
					}
					skel.skeleton.compute_world_transforms(
						locals,
						root_world,
						&mut self.skeleton_worlds[skel_idx],
					);
				}
			}
			AnimationClipData::NodeTracks(_) => {
				// Restore rest transforms for all nodes first, then sample animated channels.
				let n = scene.nodes.len().min(self.rest_node_transforms.len());
				let mut scratch: Vec<Transform> = self.rest_node_transforms[..n].to_vec();
				clip.sample_into(time_seconds, wrap_mode, &mut self.cursor, &mut scratch);
				for (node, tr) in scene.nodes.iter_mut().zip(scratch) {
					node.local_transform = tr;
				}
				self.sync_skeleton_worlds_from_scene(scene);
				mesh_dirty = !scene.meshes.is_empty();
			}
		}

		let skinned = if sync_cpu_vertices {
			self.apply_skinning(scene, mesh_shading)
		} else {
			self.update_skinning_gpu_only(scene)
		};
		if skinned {
			mesh_dirty = true;
		}
		mesh_dirty
	}

	/// Evaluate all concurrently active scene clips (primary clip plus any
	/// independent skeletons and disjoint animated objects) at `time_seconds`.
	///
	/// Unlike [`Self::evaluate`], this preserves user-authored transforms on
	/// container/group nodes, plays every skeleton in the scene together, and
	/// updates only the GPU skinning bone palettes without CPU vertex loops.
	pub(super) fn evaluate_scene(
		&mut self,
		scene: &mut Scene,
		mesh_shading: &mut [GlbMeshShading],
		primary_clip_index: usize,
		time_seconds: f32,
		wrap_mode: AnimWrapMode,
	) -> bool {
		if self.clips.is_empty() {
			return false;
		}
		let active_clips = self.active_scene_clips(primary_clip_index);
		if active_clips.len() == 1
			&& matches!(
				self.clips[active_clips[0]].data,
				AnimationClipData::NodeTracks(_)
			) {
			return self.evaluate_inner(
				scene,
				mesh_shading,
				active_clips[0],
				time_seconds,
				wrap_mode,
				false,
			);
		}
		if self.clip_cursors.len() < self.clips.len() {
			self
				.clip_cursors
				.resize_with(self.clips.len(), ClipEvalCursor::default);
		}
		let mut mesh_dirty = false;
		let mut any_node_tracks = false;
		for &clip_idx in &active_clips {
			let clip = &self.clips[clip_idx];
			let cursor = &mut self.clip_cursors[clip_idx];
			match &clip.data {
				AnimationClipData::DenseSkeletal(dense) => {
					let skel_idx = dense.skeleton_index;
					if let Some(skel) = self.skeletons.get(skel_idx) {
						if self.skeleton_locals.len() <= skel_idx {
							self.skeleton_locals.resize_with(skel_idx + 1, Vec::new);
						}
						let locals = &mut self.skeleton_locals[skel_idx];
						skel.skeleton.fill_rest_local_transforms(locals);
						let t = clip.wrap_time(time_seconds, wrap_mode);
						dense.sample_into(t, cursor, locals);
						for (joint_idx, &local) in locals.iter().enumerate() {
							if let Some(Some(node_idx)) = skel.joint_nodes.get(joint_idx)
								&& let Some(node) = scene.nodes.get_mut(*node_idx)
							{
								node.local_transform = local;
							}
						}
						let root_world = skel
							.root_node
							.map(|idx| scene_node_world(scene, idx))
							.unwrap_or_else(Mat4::identity);
						if self.skeleton_worlds.len() <= skel_idx {
							self.skeleton_worlds.resize_with(skel_idx + 1, Vec::new);
						}
						skel.skeleton.compute_world_transforms(
							locals,
							root_world,
							&mut self.skeleton_worlds[skel_idx],
						);
					}
				}
				AnimationClipData::NodeTracks(tracks) => {
					let n = scene.nodes.len();
					let mut scratch: Vec<Transform> = scene
						.nodes
						.iter()
						.map(|node| node.local_transform)
						.collect();
					for track in tracks {
						if let Some(&rest) = self.rest_node_transforms.get(track.target_index)
							&& track.target_index < n
						{
							scratch[track.target_index] = rest;
						}
					}
					clip.sample_into(time_seconds, wrap_mode, cursor, &mut scratch);
					for track in tracks {
						if track.target_index < n {
							scene.nodes[track.target_index].local_transform = scratch[track.target_index];
						}
					}
					any_node_tracks = true;
					mesh_dirty = !scene.meshes.is_empty();
				}
			}
		}
		if any_node_tracks {
			self.sync_skeleton_worlds_from_scene(scene);
		}
		if self.update_skinning_gpu_only(scene) {
			mesh_dirty = true;
		}
		mesh_dirty
	}
}

fn scene_node_world(scene: &Scene, index: usize) -> Mat4 {
	let Some(node) = scene.nodes.get(index) else {
		return Mat4::identity();
	};
	let mut result = node.local_transform.get_matrix();
	let mut parent_id = node.parent;
	let mut guard = 0usize;
	while parent_id.0 != 0 && guard < scene.nodes.len() {
		let Some(parent) = scene.nodes.iter().find(|n| n.id == parent_id) else {
			break;
		};
		result *= parent.local_transform.get_matrix();
		parent_id = parent.parent;
		guard += 1;
	}
	result
}

pub(super) fn compute_scene_node_worlds(scene: &Scene) -> Vec<Mat4> {
	let count = scene.nodes.len();
	let mut id_to_idx = HashMap::with_capacity(count);
	for (i, node) in scene.nodes.iter().enumerate() {
		id_to_idx.insert(node.id, i);
	}
	let mut worlds = vec![Mat4::identity(); count];
	let mut computed = vec![false; count];
	for i in 0..count {
		compute_node_world_recursive(scene, &id_to_idx, i, &mut worlds, &mut computed);
	}
	worlds
}

fn compute_node_world_recursive(
	scene: &Scene,
	id_to_idx: &HashMap<SceneNodeId, usize>,
	index: usize,
	worlds: &mut [Mat4],
	computed: &mut [bool],
) -> Mat4 {
	if computed[index] {
		return worlds[index];
	}
	computed[index] = true;
	let node = &scene.nodes[index];
	let local = node.local_transform.get_matrix();
	let world = if node.parent.0 == 0 {
		local
	} else if let Some(&parent_idx) = id_to_idx.get(&node.parent) {
		let pw = compute_node_world_recursive(scene, id_to_idx, parent_idx, worlds, computed);
		local * pw
	} else {
		local
	};
	worlds[index] = world;
	world
}

/// Compute the per-joint display radii and uniform scale from the same rest bounds.
fn compute_joint_display_sizes(skeleton: &Skeleton, rest_worlds: &[Mat4]) -> (Vec<f32>, f32) {
	let count = rest_worlds.len();
	if count == 0 {
		return (Vec::new(), 1.0);
	}
	let pos_of = |m: &Mat4| Vec3 {
		x: m.m[3][0],
		y: m.m[3][1],
		z: m.m[3][2],
	};

	let mut min_p = pos_of(&rest_worlds[0]);
	let mut max_p = min_p;
	for m in rest_worlds.iter().skip(1) {
		let p = pos_of(m);
		if p.is_finite() {
			min_p = min_p.min(p);
			max_p = max_p.max(p);
		}
	}
	let diag = (max_p - min_p).length();
	let skel_scale = if diag.is_finite() && diag > 1.0e-4 {
		diag
	} else {
		1.0
	};
	let min_r = skel_scale * 0.0014;
	let max_r = skel_scale * 0.0135;

	let mut len_sum = vec![0.0_f32; count];
	let mut len_cnt = vec![0_u32; count];
	let mut has_child = vec![false; count];
	for edge in skeleton.bone_edges() {
		let p = edge.parent as usize;
		let c = edge.child as usize;
		if p >= count || c >= count {
			continue;
		}
		let len = (pos_of(&rest_worlds[c]) - pos_of(&rest_worlds[p])).length();
		if len.is_finite() && len > 1.0e-5 {
			has_child[p] = true;
			len_sum[p] += len;
			len_cnt[p] += 1;
			len_sum[c] += len;
			len_cnt[c] += 1;
		}
	}

	let mut radii = Vec::with_capacity(count);
	for j in 0..count {
		let ref_len = if len_cnt[j] > 0 {
			len_sum[j] / len_cnt[j] as f32
		} else {
			skel_scale * 0.04
		};
		let r = (ref_len * if has_child[j] { 0.056 } else { 0.046 }).clamp(min_r, max_r);
		radii.push(r);
	}
	(radii, skel_scale)
}

/// Orthonormalize the upper-left 3×3 rotation rows of a row-vector `Mat4`.
fn orthonormal_rows(m: &Mat4) -> (Vec3, Vec3, Vec3) {
	let rx = Vec3 {
		x: m.m[0][0],
		y: m.m[0][1],
		z: m.m[0][2],
	}
	.try_normalized()
	.unwrap_or(Vec3 {
		x: 1.0,
		y: 0.0,
		z: 0.0,
	});
	let raw_y = Vec3 {
		x: m.m[1][0],
		y: m.m[1][1],
		z: m.m[1][2],
	};
	let ry = (raw_y - rx * raw_y.dot(rx))
		.try_normalized()
		.unwrap_or_else(|| {
			let fallback = if rx.y.abs() < 0.9 {
				Vec3 {
					x: 0.0,
					y: 1.0,
					z: 0.0,
				}
			} else {
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: 1.0,
				}
			};
			fallback.cross(rx).try_normalized().unwrap_or(Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0,
			})
		});
	let rz = rx.cross(ry).try_normalized().unwrap_or(Vec3 {
		x: 0.0,
		y: 0.0,
		z: 1.0,
	});
	(rx, ry, rz)
}

/// Bake a joint-local orthonormal basis `[u_local, v_local, axis_local]` for
/// every joint from the bind/rest pose so the sphere poles align cleanly with
/// the bone direction (`+axis` on the outgoing pyramid base, `-axis` on the
/// incoming pyramid tip).
fn compute_fixed_joint_bind_frames(skeleton: &Skeleton, rest_worlds: &[Mat4]) -> Vec<[Vec3; 3]> {
	let count = rest_worlds.len();
	if count == 0 {
		return Vec::new();
	}
	let pos_of = |m: &Mat4| Vec3 {
		x: m.m[3][0],
		y: m.m[3][1],
		z: m.m[3][2],
	};

	let mut child_dir_sum = vec![Vec3::default(); count];
	let mut first_child_dir: Vec<Option<Vec3>> = vec![None; count];
	let mut parent_in_dir: Vec<Option<Vec3>> = vec![None; count];
	for edge in skeleton.bone_edges() {
		let p = edge.parent as usize;
		let c = edge.child as usize;
		if p >= count || c >= count {
			continue;
		}
		if let Some(dir) = (pos_of(&rest_worlds[c]) - pos_of(&rest_worlds[p])).try_normalized() {
			child_dir_sum[p] += dir;
			if first_child_dir[p].is_none() {
				first_child_dir[p] = Some(dir);
			}
			if parent_in_dir[c].is_none() {
				parent_in_dir[c] = Some(dir);
			}
		}
	}

	let mut frames = Vec::with_capacity(count);
	for j in 0..count {
		let axis_w = child_dir_sum[j]
			.try_normalized()
			.or(first_child_dir[j])
			.or(parent_in_dir[j])
			.unwrap_or(Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0,
			});

		let (rx, ry, rz) = orthonormal_rows(&rest_worlds[j]);
		// Pick the joint rotation axis least parallel to `axis_w` so `u_w` stays
		// anchored naturally to the joint's bind-pose twist.
		let candidates = [
			ry,
			rz,
			rx,
			Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0,
			},
			Vec3 {
				x: 1.0,
				y: 0.0,
				z: 0.0,
			},
		];
		let mut best = candidates[0];
		let mut best_dot = 2.0_f32;
		for cand in candidates {
			let d = cand.dot(axis_w).abs();
			if d < best_dot {
				best_dot = d;
				best = cand;
				if d < 0.75 {
					break;
				}
			}
		}
		let u_w = best.cross(axis_w).try_normalized().unwrap_or(Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0,
		});
		let v_w = axis_w.cross(u_w).try_normalized().unwrap_or(Vec3 {
			x: 0.0,
			y: 0.0,
			z: 1.0,
		});

		// Transform world frame into joint-local coordinates via the transpose of
		// the orthonormal 3×3 rotation rows.
		let to_local = |w: Vec3| Vec3 {
			x: w.dot(rx),
			y: w.dot(ry),
			z: w.dot(rz),
		};
		frames.push([to_local(u_w), to_local(v_w), to_local(axis_w)]);
	}
	frames
}
