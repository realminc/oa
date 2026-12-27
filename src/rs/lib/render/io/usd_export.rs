//! Standards-compliant OpenUSD 1.0 (`.usda` / `.usdz`) scene and selection
//! exporter for OA [`Scene`] + [`SceneAnimation`] assets.
//!
//! Exports full `Xform` hierarchies, `Mesh` geometry with normals/UVs and
//! `UsdPreviewSurface` materials, `SkelRoot` + `Skeleton` + `SkelAnimation`
//! rigs (including `SkelBindingAPI` skinning bindings), and `NodeTracks`
//! transform animations so exported files open cleanly in Maya, Blender,
//! Reality Composer, and OA itself.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::{
	Error, Result,
	core::{AnimationClip, AnimationClipData, DenseSkeletalClip, TransformTrack},
	usd::{UsdLayer, UsdListOp, UsdSpec, UsdSpecType, UsdValue, unique_prim_name},
	vlm::{Mat4, Quat, Vec3},
};

use super::super::{
	AlphaMode, Material, MaterialId, Scene, SceneAnimation, SceneCamera, SceneLight, SceneMeshId,
	SceneNodeId, SceneProjection, SkinnedMeshBind, TextureHandle,
	anim_scene::compute_scene_node_worlds,
};

#[cfg(feature = "viewer")]
use std::{io::Write as _, path::Path};

/// Serialize a full scene (when `selected_nodes` is `None`) or a selected
/// subset (when `selected_nodes` is `Some`) to OpenUSD 1.0 ASCII (`.usda`).
///
/// Selected skeleton joints are automatically promoted to their owning
/// skeleton's container node so exported rigs remain complete and valid.
///
/// # Errors
///
/// Returns an error if `selected_nodes` yields no valid nodes or if any
/// exported geometry, transform, or animation contains non-finite values.
pub fn export_usda_string(
	scene: &Scene,
	animation: &SceneAnimation,
	selected_nodes: Option<&[usize]>,
) -> Result<String> {
	crate::usd::emit_usda(&export_stage(scene, animation, selected_nodes, None)?.0)
}

/// Shared stage builder returning the [`UsdLayer`] plus the texture image
/// handles (`TextureHandle.0` values) referenced by emitted materials.
/// `extras` carries renderer-side `GlbMaterial` state (indexed by
/// `MaterialId.0 - 1`) packed into the lossless `oa:` attribute block.
fn export_stage(
	scene: &Scene,
	animation: &SceneAnimation,
	selected_nodes: Option<&[usize]>,
	extras: Option<&[MaterialExtras]>,
) -> Result<(UsdLayer, BTreeSet<u64>)> {
	let node_count = scene.nodes.len();
	let id_to_idx: HashMap<SceneNodeId, usize> = scene
		.nodes
		.iter()
		.enumerate()
		.map(|(i, n)| (n.id, i))
		.collect();
	let node_worlds = compute_scene_node_worlds(scene);

	// Map container root_node -> skeleton_index and collect all joint SceneNode indices.
	let mut root_to_skel: HashMap<usize, usize> = HashMap::new();
	let mut joint_node_set: HashSet<usize> = HashSet::new();
	for (skel_idx, skel) in animation.skeletons.iter().enumerate() {
		if let Some(root_idx) = skel.root_node {
			root_to_skel.insert(root_idx, skel_idx);
		}
		for &j_idx in skel.joint_nodes.iter().flatten() {
			joint_node_set.insert(j_idx);
		}
	}

	// Determine exported node set and top-level export roots.
	let (included, top_roots): (Vec<bool>, Vec<usize>) = match selected_nodes {
		None => {
			let included = vec![true; node_count];
			let roots: Vec<usize> = scene
				.nodes
				.iter()
				.enumerate()
				.filter(|(i, n)| n.parent.0 == 0 && !joint_node_set.contains(i))
				.map(|(i, _)| i)
				.collect();
			(included, roots)
		}
		Some(sel) => {
			let mut promoted: Vec<usize> = Vec::with_capacity(sel.len());
			for &raw_idx in sel {
				if raw_idx >= node_count {
					continue;
				}
				let node_id = scene.nodes[raw_idx].id;
				let target = animation
					.joint_for_node(node_id)
					.and_then(|(skel_idx, _)| animation.skeletons.get(skel_idx))
					.and_then(|s| s.root_node)
					.unwrap_or(raw_idx);
				if !promoted.contains(&target) {
					promoted.push(target);
				}
			}
			let promoted_ids: HashSet<SceneNodeId> =
				promoted.iter().map(|&i| scene.nodes[i].id).collect();
			let mut roots = Vec::new();
			for &idx in &promoted {
				let mut cursor = scene.nodes[idx].parent;
				let mut has_ancestor = false;
				let mut guard = 0usize;
				while cursor.0 != 0 && guard < node_count {
					if promoted_ids.contains(&cursor) {
						has_ancestor = true;
						break;
					}
					cursor = id_to_idx
						.get(&cursor)
						.map_or(SceneNodeId(0), |&pi| scene.nodes[pi].parent);
					guard += 1;
				}
				if !has_ancestor {
					roots.push(idx);
				}
			}
			if roots.is_empty() {
				return Err(Error::invalid_argument(
					"USD export selection contains no valid scene nodes",
				));
			}
			let mut included = vec![false; node_count];
			for &r in &roots {
				included[r] = true;
			}
			loop {
				let mut changed = false;
				for i in 0..node_count {
					if included[i] {
						continue;
					}
					let pid = scene.nodes[i].parent;
					if pid.0 != 0
						&& let Some(&p_idx) = id_to_idx.get(&pid)
						&& included[p_idx]
					{
						included[i] = true;
						changed = true;
					}
				}
				// Include any skeleton whose root_node is included.
				for skel in &animation.skeletons {
					if skel
						.root_node
						.is_some_and(|r| r < node_count && included[r])
					{
						for &j_idx in skel.joint_nodes.iter().flatten() {
							if j_idx < node_count && !included[j_idx] {
								included[j_idx] = true;
								changed = true;
							}
						}
					}
				}
				if !changed {
					break;
				}
			}
			(included, roots)
		}
	};

	// Build parent -> ordered children lookup (skipping skeleton joint nodes since
	// joints are authored directly inside their Skeleton prim).
	let mut children_by_parent: HashMap<usize, Vec<usize>> = HashMap::new();
	for (i, node) in scene.nodes.iter().enumerate() {
		if !included[i] || joint_node_set.contains(&i) {
			continue;
		}
		if node.parent.0 != 0
			&& let Some(&p_idx) = id_to_idx.get(&node.parent)
			&& included[p_idx]
		{
			children_by_parent.entry(p_idx).or_default().push(i);
		}
	}

	// Scene cameras/lights anchor to nodes — index them by node position so
	// emit_node can emit typed Camera/DistantLight/DomeLight prims.
	let mut camera_by_node: HashMap<usize, &SceneCamera> = HashMap::new();
	for camera in &scene.cameras {
		if let Some(&idx) = id_to_idx.get(&camera.node) {
			camera_by_node.insert(idx, camera);
		}
	}
	let mut light_by_node: HashMap<usize, &SceneLight> = HashMap::new();
	for light in &scene.lights {
		if let Some(&idx) = id_to_idx.get(&light.node()) {
			light_by_node.insert(idx, light);
		}
	}

	// Collect exported skeletons, skins, materials, and clips.
	let exported_skels: HashSet<usize> = animation
		.skeletons
		.iter()
		.enumerate()
		.filter(|(_, skel)| {
			skel
				.root_node
				.is_some_and(|r| r < node_count && included[r])
				|| (skel.root_node.is_none()
					&& skel
						.joint_nodes
						.iter()
						.flatten()
						.any(|&j| j < node_count && included[j]))
		})
		.map(|(idx, _)| idx)
		.collect();

	// Index skins by mesh node_index (only when both mesh node and skeleton are exported).
	let mut skin_by_node: HashMap<usize, &SkinnedMeshBind> = HashMap::new();
	for skin in &animation.skins {
		if skin.node_index < node_count
			&& included[skin.node_index]
			&& exported_skels.contains(&skin.binding.skeleton_index)
		{
			skin_by_node.insert(skin.node_index, skin);
		}
	}

	// Scene-node index -> (exported skeleton index, joint index): NodeTracks
	// clips that animate joints are converted to dense SkelAnimation channels
	// (USD authors joint motion on SkelAnimation prims, not on Xform prims).
	let mut joint_owner: HashMap<usize, (usize, u32)> = HashMap::new();
	for &skel_idx in &exported_skels {
		for (joint_idx, node_idx) in animation.skeletons[skel_idx].joint_nodes.iter().enumerate() {
			if let Some(idx) = node_idx {
				joint_owner.insert(*idx, (skel_idx, joint_idx as u32));
			}
		}
	}

	// Index clips driving exported skeletons or exported non-joint nodes.
	let mut skel_clips: HashMap<usize, Vec<(usize, &AnimationClip, &DenseSkeletalClip)>> =
		HashMap::new();
	let mut node_tracks: HashMap<usize, (&AnimationClip, &TransformTrack)> = HashMap::new();
	// (clip index, skeleton index, [(joint index, track)]) in discovery order.
	type JointTrackGroups<'a> = Vec<(usize, usize, Vec<(u32, &'a TransformTrack)>)>;
	let mut joint_track_groups: JointTrackGroups<'_> = Vec::new();
	let mut stage_fps: Option<f32> = None;
	let mut stage_start: Option<i32> = None;
	let mut stage_end: Option<i32> = None;

	for (clip_idx, clip) in animation.clips.iter().enumerate() {
		let mut clip_used = false;
		match &clip.data {
			AnimationClipData::DenseSkeletal(dense) => {
				if exported_skels.contains(&dense.skeleton_index) {
					skel_clips
						.entry(dense.skeleton_index)
						.or_default()
						.push((clip_idx, clip, dense));
					clip_used = true;
				}
			}
			AnimationClipData::NodeTracks(tracks) => {
				for track in tracks {
					if let Some(&(skel_idx, joint_idx)) = joint_owner.get(&track.target_index) {
						let group = joint_track_groups
							.iter_mut()
							.find(|(c, s, _)| *c == clip_idx && *s == skel_idx)
							.map(|(_, _, g)| g);
						match group {
							Some(g) => g.push((joint_idx, track)),
							None => joint_track_groups.push((clip_idx, skel_idx, vec![(joint_idx, track)])),
						}
						clip_used = true;
					} else if track.target_index < node_count
						&& included[track.target_index]
						&& !joint_node_set.contains(&track.target_index)
					{
						node_tracks
							.entry(track.target_index)
							.or_insert((clip, track));
						clip_used = true;
					}
				}
			}
		}
		if clip_used {
			let fps = if clip.frames_per_second.is_finite() && clip.frames_per_second > 0.0 {
				clip.frames_per_second
			} else {
				24.0
			};
			let base_fps = *stage_fps.get_or_insert(fps);
			let scale = base_fps / fps;
			let s = (clip.start_frame as f32 * scale).floor() as i32;
			let e = (clip.end_frame.max(clip.start_frame) as f32 * scale).ceil() as i32;
			stage_start = Some(stage_start.map_or(s, |cur| cur.min(s)));
			stage_end = Some(stage_end.map_or(e, |cur| cur.max(e)));
		}
	}

	let fps = stage_fps.unwrap_or(24.0);

	// Bake joint-targeted NodeTracks into dense SkelAnimation channels. Track
	// times are resampled on the union of all channel keys; channels a track
	// does not animate hold the joint node's authored local transform.
	let mut converted_clips: Vec<(usize, usize, DenseSkeletalClip)> = Vec::new();
	for (clip_idx, skel_idx, group) in &joint_track_groups {
		let mut times: Vec<f32> = Vec::new();
		for (_, track) in group {
			for samples in [
				track.translation.as_ref().map(|s| &s.times),
				track.rotation.as_ref().map(|s| &s.times),
				track.scale.as_ref().map(|s| &s.times),
			]
			.into_iter()
			.flatten()
			{
				times.extend_from_slice(samples);
			}
		}
		times.retain(|t| t.is_finite());
		times.sort_by(f32::total_cmp);
		times.dedup_by(|a, b| (*a - *b).abs() <= 1e-5);
		if times.is_empty() {
			continue;
		}
		let mut dense = DenseSkeletalClip {
			skeleton_index: *skel_idx,
			joint_indices: Vec::with_capacity(group.len()),
			frame_times: times.clone(),
			translations: Vec::with_capacity(times.len() * group.len()),
			rotations: Vec::with_capacity(times.len() * group.len()),
			scales: Vec::with_capacity(times.len() * group.len()),
			is_uniform: false,
			frame_step: 0.0,
		};
		if times.len() > 1 {
			let step = times[1] - times[0];
			let uniform = step > 0.0 && times.windows(2).all(|w| (w[1] - w[0] - step).abs() <= 1e-5);
			dense.is_uniform = uniform;
			dense.frame_step = if uniform { step } else { 0.0 };
		}
		for &(joint_idx, track) in group {
			dense.joint_indices.push(joint_idx);
			let local = &scene.nodes[track.target_index].local_transform;
			let (mut tc, mut rc, mut sc) = (0usize, 0usize, 0usize);
			for &t in &times {
				dense.translations.push(
					track
						.translation
						.as_ref()
						.map_or(local.position(), |s| s.sample(t, &mut tc)),
				);
				dense.rotations.push(
					track
						.rotation
						.as_ref()
						.map_or(local.rotation(), |s| s.sample(t, &mut rc)),
				);
				dense.scales.push(
					track
						.scale
						.as_ref()
						.map_or(local.scale(), |s| s.sample(t, &mut sc)),
				);
			}
		}
		converted_clips.push((*skel_idx, *clip_idx, dense));
	}
	for (skel_idx, clip_idx, dense) in &converted_clips {
		skel_clips
			.entry(*skel_idx)
			.or_default()
			.push((*clip_idx, &animation.clips[*clip_idx], dense));
	}

	// Collect referenced materials and assign unique prim names under /World/Materials.
	let mut used_mat_ids: Vec<MaterialId> = Vec::new();
	for (i, node) in scene.nodes.iter().enumerate() {
		if included[i]
			&& let Some(mat_id) = node.material
			&& !used_mat_ids.contains(&mat_id)
		{
			used_mat_ids.push(mat_id);
		}
	}
	let mut mat_paths: HashMap<MaterialId, String> = HashMap::new();
	let mut used_mat_names: HashSet<String> = HashSet::new();
	for &mat_id in &used_mat_ids {
		let raw = scene
			.materials
			.iter()
			.find(|m| m.id == mat_id)
			.map(|m| m.name.as_str())
			.unwrap_or("Material");
		let prim_name = unique_prim_name(raw, "Material", &mut used_mat_names);
		mat_paths.insert(mat_id, format!("/World/Materials/{prim_name}"));
	}

	// Precompute USD prim paths for every exported skeleton so skinned meshes can
	// emit exact `rel skel:skeleton = <...>` paths regardless of traversal order.
	let mut node_prim_names: HashMap<usize, String> = HashMap::new();
	let mut skel_prim_paths: HashMap<usize, String> = HashMap::new();
	{
		let mut root_names = HashSet::new();
		root_names.insert("Materials".to_owned());
		for &root_idx in &top_roots {
			assign_prim_names(
				scene,
				root_idx,
				"/World",
				&children_by_parent,
				&root_to_skel,
				&mut root_names,
				&mut node_prim_names,
				&mut skel_prim_paths,
			);
		}
		// Handle any skeleton with `root_node == None`.
		for &skel_idx in &exported_skels {
			if animation.skeletons[skel_idx].root_node.is_none() {
				let name = unique_prim_name(
					animation.skeletons[skel_idx].skeleton.name(),
					"SkeletonRig",
					&mut root_names,
				);
				skel_prim_paths.insert(skel_idx, format!("/World/{name}/Skeleton"));
			}
		}
	}

	let mesh_by_id: HashMap<SceneMeshId, usize> = scene
		.meshes
		.iter()
		.enumerate()
		.map(|(i, m)| (m.id, i))
		.collect();

	// Assemble the layer: stage metadata, /World wrapper, and all specs.
	let mut layer = UsdLayer::default();
	{
		let root = layer
			.specs
			.entry("/".to_owned())
			.or_insert_with(|| UsdSpec::new(UsdSpecType::PseudoRoot));
		root.fields.insert(
			"defaultPrim".to_owned(),
			UsdValue::Token("World".to_owned()),
		);
		if let (Some(start), Some(end)) = (stage_start, stage_end) {
			root
				.fields
				.insert("startTimeCode".to_owned(), UsdValue::Int(start));
			root
				.fields
				.insert("endTimeCode".to_owned(), UsdValue::Int(end));
			root.fields.insert(
				"framesPerSecond".to_owned(),
				UsdValue::Double(f64::from(fps)),
			);
			root.fields.insert(
				"timeCodesPerSecond".to_owned(),
				UsdValue::Double(f64::from(fps)),
			);
		}
		root
			.fields
			.insert("metersPerUnit".to_owned(), UsdValue::Double(1.0));
		root
			.fields
			.insert("upAxis".to_owned(), UsdValue::Token("Y".to_owned()));
	}

	layer.define_prim("/World", "Xform");
	// Marks the export wrapper so OA's loader treats /World as a transparent
	// container instead of compounding a node on every save → open round-trip.
	layer.create_custom_attribute("/World", "oa:sceneRoot", "bool", UsdValue::Bool(true));

	// Emit /World/Materials scope.
	let mut used_textures: BTreeSet<u64> = BTreeSet::new();
	if !used_mat_ids.is_empty() {
		layer.define_prim("/World/Materials", "Scope");
		for &mat_id in &used_mat_ids {
			let Some(mat) = scene.materials.iter().find(|m| m.id == mat_id) else {
				continue;
			};
			let path = &mat_paths[&mat_id];
			let prim_name = path.rsplit_once('/').map_or(path.as_str(), |(_, n)| n);
			let extra = usize::try_from(mat_id.0 - 1)
				.ok()
				.and_then(|idx| extras.and_then(|e| e.get(idx)));
			emit_material(&mut layer, prim_name, mat, &mut used_textures, extra)?;
		}
	}

	let export_ctx = ExportCtx {
		scene,
		animation,
		node_worlds: &node_worlds,
		children_by_parent: &children_by_parent,
		root_to_skel: &root_to_skel,
		mesh_by_id: &mesh_by_id,
		mat_paths: &mat_paths,
		skin_by_node: &skin_by_node,
		skel_clips: &skel_clips,
		skel_prim_paths: &skel_prim_paths,
		node_prim_names: &node_prim_names,
		node_tracks: &node_tracks,
		camera_by_node: &camera_by_node,
		light_by_node: &light_by_node,
		stage_fps: fps,
		selection_mode: selected_nodes.is_some(),
	};

	for &root_idx in &top_roots {
		emit_node(&mut layer, &export_ctx, root_idx, "/World", true)?;
	}

	// Round-trip the authored default view as a `RenderSettings` prim bound
	// to the camera's emitted prim path.
	if let Some(&cam_idx) = scene
		.default_camera
		.and_then(|i| scene.cameras.get(i))
		.and_then(|c| id_to_idx.get(&c.node))
		.filter(|&&i| included[i])
	{
		let mut segments = vec![node_prim_names[&cam_idx].clone()];
		let mut cursor = cam_idx;
		let mut chain_complete = true;
		while let Some(&p_idx) = id_to_idx.get(&scene.nodes[cursor].parent) {
			if !included[p_idx] {
				chain_complete = false;
				break;
			}
			segments.push(node_prim_names[&p_idx].clone());
			cursor = p_idx;
		}
		if chain_complete {
			segments.reverse();
			let cam_path = format!("/World/{}", segments.join("/"));
			layer.define_prim("/Render", "Scope");
			layer.define_prim("/Render/RenderSettings", "RenderSettings");
			layer.create_relationship("/Render/RenderSettings", "camera", vec![cam_path]);
		}
	}

	// Emit rootless skeletons directly under /World.
	for &skel_idx in &exported_skels {
		if animation.skeletons[skel_idx].root_node.is_none() {
			let skel_path = &skel_prim_paths[&skel_idx];
			let rig_path = skel_path
				.strip_suffix("/Skeleton")
				.unwrap_or(skel_path.as_str());
			let rig_name = rig_path.rsplit_once('/').map_or("Rig", |(_, n)| n);
			let rig = format!("/World/{rig_name}");
			layer.define_prim(&rig, "SkelRoot");
			emit_skeleton_and_clips(&mut layer, &export_ctx, skel_idx, &rig)?;
		}
	}

	Ok((layer, used_textures))
}

/// Borrowed RGBA8 texture pixels for USD export packing, resolved by
/// `TextureHandle.0` (OA resource id: image index + 1).
#[cfg(feature = "viewer")]
pub struct ExportImage<'a> {
	pub width: u32,
	pub height: u32,
	pub rgba: &'a [u8],
}

/// Renderer-side material state packed into `oa:` attributes so OA USD
/// round-trips restore fields `UsdPreviewSurface` cannot express.
/// Indexed by `MaterialId.0 - 1` (same as the scene material table).
#[derive(Clone, Copy, Debug, Default)]
pub struct MaterialExtras {
	pub flip_normal_y: bool,
	pub double_sided: bool,
	pub occlusion_strength: f32,
	pub authored_volume: bool,
	pub coat_normal_scale: f32,
	pub uv1_mask: u32,
	/// `MaterialMipFilter` per sampler slot: 0 = Base, 1 = Nearest, 2 = Linear.
	pub mip_filters: [u8; 10],
	/// Lighting-map image indices (`TextureHandle.0 - 1`) in GlbMaterial
	/// order: orm, normal, occlusion, emissive, transmission, coat,
	/// coat_roughness, coat_normal, thickness.
	pub maps: [Option<u32>; 9],
}

/// Write a full scene or selection to a `.usda`, `.usd`, `.usdc`, or `.usdz`
/// file atomically.
///
/// `.usdz` writes an uncompressed, 64-byte-aligned ZIP archive containing
/// `scene.usdc` (the canonical usdz layer encoding; Maya, Blender, and OA
/// read it). `.usda` and `.usd` write UTF-8 OpenUSD 1.0 ASCII; `.usdc` and
/// `.usdb` write the `PXR-USDC` v0.8.0 crate format.
///
/// When `textures` is supplied, referenced images are re-encoded as PNG and
/// packed as `textures/<index>.png` entries inside the `.usdz` archive or as
/// sibling files next to a `.usda`/`.usd` layer.
///
/// # Errors
///
/// Returns an error on invalid selection, non-finite data, or filesystem failure.
#[cfg(feature = "viewer")]
pub fn export_usd_file<'s>(
	path: &Path,
	scene: &Scene,
	animation: &SceneAnimation,
	selected_nodes: Option<&[usize]>,
	textures: Option<&'s dyn Fn(u64) -> Option<ExportImage<'s>>>,
	material_extras: Option<&[MaterialExtras]>,
) -> Result<()> {
	let (layer, used_textures) = export_stage(scene, animation, selected_nodes, material_extras)?;
	let ext = path
		.extension()
		.and_then(|e| e.to_str())
		.map(str::to_ascii_lowercase);
	let is_usdz = ext.as_deref() == Some("usdz");
	let is_crate = matches!(ext.as_deref(), Some("usdc") | Some("usdb"));
	let directory = path
		.parent()
		.filter(|parent| !parent.as_os_str().is_empty())
		.unwrap_or_else(|| Path::new("."));
	if let Some(parent) = path
		.parent()
		.filter(|parent| !parent.as_os_str().is_empty())
	{
		std::fs::create_dir_all(parent)
			.map_err(|error| Error::io("create USD export directory", error))?;
	}

	// Re-encode referenced textures once, keyed by OA image index.
	let mut payloads: Vec<(String, Vec<u8>)> = Vec::new();
	for handle in &used_textures {
		let image_idx = handle - 1;
		let rel_path = format!("textures/{image_idx}.png");
		let Some(image) = textures.and_then(|resolve| resolve(*handle)) else {
			continue;
		};
		let png = crate::image::encode_rgba(
			image.rgba,
			image.width,
			image.height,
			crate::image::ImageCodec::Png,
			0,
		)?;
		payloads.push((rel_path, png));
	}

	let mut file = tempfile::NamedTempFile::new_in(directory)
		.map_err(|error| Error::io("create USD export temp file", error))?;
	if is_usdz {
		// The layer ships as `scene.usdc` inside the archive (crate encoding is
		// the canonical usdz payload; `usdcat` and DCCs accept either).
		let mut entries = Vec::with_capacity(payloads.len() + 1);
		entries.push(("scene.usdc".to_owned(), crate::usd::write_usdc(&layer)?));
		entries.extend(payloads.iter().cloned());
		let archive = crate::usd::write_usdz(&entries)?;
		file
			.as_file_mut()
			.write_all(&archive)
			.map_err(|error| Error::io("write USDZ archive", error))?;
	} else if is_crate {
		let bytes = crate::usd::write_usdc(&layer)?;
		file
			.as_file_mut()
			.write_all(&bytes)
			.map_err(|error| Error::io("write USDC file", error))?;
		if !payloads.is_empty() {
			let tex_dir = directory.join("textures");
			std::fs::create_dir_all(&tex_dir)
				.map_err(|error| Error::io("create USD texture directory", error))?;
			for (rel_path, bytes) in &payloads {
				std::fs::write(directory.join(rel_path), bytes)
					.map_err(|error| Error::io("write USD texture file", error))?;
			}
		}
	} else {
		let stage = crate::usd::emit_usda(&layer)?;
		file
			.as_file_mut()
			.write_all(stage.as_bytes())
			.map_err(|error| Error::io("write USDA file", error))?;
		if !payloads.is_empty() {
			let tex_dir = directory.join("textures");
			std::fs::create_dir_all(&tex_dir)
				.map_err(|error| Error::io("create USD texture directory", error))?;
			for (rel_path, bytes) in &payloads {
				std::fs::write(directory.join(rel_path), bytes)
					.map_err(|error| Error::io("write USD texture file", error))?;
			}
		}
	}
	file
		.persist(path)
		.map_err(|error| Error::io("publish USD export file", error.error))?;
	Ok(())
}

struct ExportCtx<'a> {
	scene: &'a Scene,
	animation: &'a SceneAnimation,
	node_worlds: &'a [Mat4],
	children_by_parent: &'a HashMap<usize, Vec<usize>>,
	root_to_skel: &'a HashMap<usize, usize>,
	mesh_by_id: &'a HashMap<SceneMeshId, usize>,
	mat_paths: &'a HashMap<MaterialId, String>,
	skin_by_node: &'a HashMap<usize, &'a SkinnedMeshBind>,
	skel_clips: &'a HashMap<usize, Vec<(usize, &'a AnimationClip, &'a DenseSkeletalClip)>>,
	skel_prim_paths: &'a HashMap<usize, String>,
	node_prim_names: &'a HashMap<usize, String>,
	node_tracks: &'a HashMap<usize, (&'a AnimationClip, &'a TransformTrack)>,
	camera_by_node: &'a HashMap<usize, &'a SceneCamera>,
	light_by_node: &'a HashMap<usize, &'a SceneLight>,
	stage_fps: f32,
	selection_mode: bool,
}

#[allow(clippy::too_many_arguments)]
fn assign_prim_names(
	scene: &Scene,
	node_idx: usize,
	parent_path: &str,
	children_by_parent: &HashMap<usize, Vec<usize>>,
	root_to_skel: &HashMap<usize, usize>,
	sibling_names: &mut HashSet<String>,
	out_names: &mut HashMap<usize, String>,
	skel_prim_paths: &mut HashMap<usize, String>,
) {
	let fallback = if root_to_skel.contains_key(&node_idx) {
		"Rig"
	} else if scene.nodes[node_idx].mesh.0 != 0 {
		"Mesh"
	} else {
		"Group"
	};
	let name = unique_prim_name(&scene.nodes[node_idx].name, fallback, sibling_names);
	let this_path = format!("{parent_path}/{name}");
	out_names.insert(node_idx, name);
	let mut child_names = HashSet::new();
	if let Some(&skel_idx) = root_to_skel.get(&node_idx) {
		child_names.insert("Skeleton".to_owned());
		child_names.insert("Animation".to_owned());
		skel_prim_paths.insert(skel_idx, format!("{this_path}/Skeleton"));
	}
	if let Some(children) = children_by_parent.get(&node_idx) {
		for &child_idx in children {
			assign_prim_names(
				scene,
				child_idx,
				&this_path,
				children_by_parent,
				root_to_skel,
				&mut child_names,
				out_names,
				skel_prim_paths,
			);
		}
	}
}

fn emit_node(
	layer: &mut UsdLayer,
	ctx: &ExportCtx<'_>,
	node_idx: usize,
	parent_path: &str,
	is_top_root: bool,
) -> Result<()> {
	let node = &ctx.scene.nodes[node_idx];
	let prim_name = &ctx.node_prim_names[&node_idx];
	let prim_path = format!("{parent_path}/{prim_name}");
	let skel_opt = ctx.root_to_skel.get(&node_idx).copied();
	let mesh_opt = (node.mesh.0 != 0)
		.then(|| ctx.mesh_by_id.get(&node.mesh).copied())
		.flatten();
	let skin_opt = ctx.skin_by_node.get(&node_idx).copied();
	let camera_opt = ctx.camera_by_node.get(&node_idx).copied();
	let light_opt = ctx.light_by_node.get(&node_idx).copied();

	let prim_type = if camera_opt.is_some() {
		"Camera"
	} else if let Some(light) = light_opt {
		match light {
			SceneLight::Distant { .. } => "DistantLight",
			SceneLight::Dome { .. } => "DomeLight",
			SceneLight::Point { .. } => "SphereLight",
			SceneLight::Spot { .. } => "SpotLight",
		}
	} else if skel_opt.is_some() {
		"SkelRoot"
	} else if mesh_opt.is_some() {
		"Mesh"
	} else {
		"Xform"
	};

	let spec = layer.define_prim(&prim_path, prim_type);
	if skin_opt.is_some() {
		spec.fields.insert(
			"apiSchemas".to_owned(),
			UsdValue::ListOp(UsdListOp::prepended(vec![UsdValue::Token(
				"SkelBindingAPI".to_owned(),
			)])),
		);
	}

	if !node.visible {
		layer.create_attribute(
			&prim_path,
			"visibility",
			"token",
			UsdValue::Token("invisible".to_owned()),
		);
	}
	// Preserve the exact node name when prim-name sanitization would change
	// it (namespaces, subset draw names like `Mesh / 0`, punctuation).
	if node.name != *prim_name {
		let attr = layer.create_attribute(
			&prim_path,
			"oa:nodeName",
			"string",
			UsdValue::String(node.name.clone()),
		);
		attr
			.fields
			.insert("custom".to_owned(), UsdValue::Bool(true));
	}
	// Lets OA's loader re-share one parsed mesh across instanced Mesh prims
	// (USD emits geometry per prim; the key restores glTF-style instancing).
	if mesh_opt.is_some() {
		let attr = layer.create_attribute(
			&prim_path,
			"oa:meshKey",
			"string",
			UsdValue::String(node.mesh.0.to_string()),
		);
		attr
			.fields
			.insert("custom".to_owned(), UsdValue::Bool(true));
	}

	// Transform: when exporting a selection subset, top-level selected nodes are
	// re-rooted under /World using their exact world transform so poses don't shift.
	let local_mat = if is_top_root && ctx.selection_mode && node.parent.0 != 0 {
		ctx.node_worlds[node_idx]
	} else {
		node.local_transform.get_matrix()
	};
	if !local_mat.is_finite() {
		return Err(Error::data_loss(format!(
			"USD export node '{}' has a non-finite transform",
			node.name
		)));
	}
	if let Some(&(clip, track)) = ctx.node_tracks.get(&node_idx) {
		emit_node_track_xform(layer, &prim_path, node, clip, track, ctx.stage_fps)?;
	} else if !is_identity_mat4(&local_mat) {
		layer.create_attribute(
			&prim_path,
			"xformOp:transform",
			"matrix4d",
			mat_value(&local_mat),
		);
		let attr = layer.create_attribute(
			&prim_path,
			"xformOpOrder",
			"token[]",
			UsdValue::TokenArray(vec!["xformOp:transform".to_owned()]),
		);
		attr.fields.insert(
			"variability".to_owned(),
			UsdValue::Token("uniform".to_owned()),
		);
	}

	if let Some(camera) = camera_opt {
		layer.create_attribute(
			&prim_path,
			"projection",
			"token",
			UsdValue::Token(
				match camera.projection {
					SceneProjection::Perspective => "perspective",
					SceneProjection::Orthographic => "orthographic",
				}
				.to_owned(),
			),
		);
		layer.create_attribute(
			&prim_path,
			"focalLength",
			"float",
			UsdValue::Float(camera.focal_length_mm),
		);
		layer.create_attribute(
			&prim_path,
			"horizontalAperture",
			"float",
			UsdValue::Float(camera.sensor_width_mm),
		);
		layer.create_attribute(
			&prim_path,
			"verticalAperture",
			"float",
			UsdValue::Float(camera.sensor_height_mm),
		);
		layer.create_attribute(
			&prim_path,
			"clippingRange",
			"float2",
			UsdValue::Vec2f([camera.clip_near, camera.clip_far]),
		);
	}
	if let Some(light) = light_opt {
		let (color, intensity) = match light {
			// `SceneLight::Distant` carries lux; USD `intensity` is the
			// unitless multiplier (the eval side scales by the same 1000).
			SceneLight::Distant {
				color, intensity, ..
			} => (*color, *intensity / super::usd::USD_DIR_LUX_SCALE),
			// Dome, Point, and Spot intensities pass through unchanged —
			// dome is a radiance multiplier and punctuals are already in
			// the candela-equivalent unit USD `intensity` encodes.
			SceneLight::Dome {
				color, intensity, ..
			}
			| SceneLight::Point {
				color, intensity, ..
			}
			| SceneLight::Spot {
				color, intensity, ..
			} => (*color, *intensity),
		};
		layer.create_attribute(
			&prim_path,
			"inputs:color",
			"color3f",
			UsdValue::Vec3f(color),
		);
		layer.create_attribute(
			&prim_path,
			"inputs:intensity",
			"float",
			UsdValue::Float(intensity),
		);
		match light {
			SceneLight::Dome {
				texture: Some(path),
				..
			} => {
				layer.create_attribute(
					&prim_path,
					"texture:file",
					"asset",
					UsdValue::AssetPath(path.clone()),
				);
			}
			// `SceneLight::Point.radius` is our influence window, not the
			// SphereLight emitter radius — no USD field carries it.
			SceneLight::Spot {
				cone_inner_rad,
				cone_outer_rad,
				..
			} => {
				layer.create_attribute(
					&prim_path,
					"inputs:shaping:cone:angle",
					"float",
					UsdValue::Float(cone_outer_rad.to_degrees()),
				);
				// pxr softness narrows the inner cone: inner = outer × (1 − s).
				let softness = if *cone_outer_rad > 1.0e-6 {
					(1.0 - cone_inner_rad / cone_outer_rad).clamp(0.0, 1.0)
				} else {
					0.0
				};
				layer.create_attribute(
					&prim_path,
					"inputs:shaping:cone:softness",
					"float",
					UsdValue::Float(softness),
				);
			}
			_ => {}
		}
	}

	if let Some(mesh_idx) = mesh_opt {
		emit_mesh_body(layer, &prim_path, ctx, mesh_idx, node.material, skin_opt)?;
	}

	if let Some(skel_idx) = skel_opt {
		emit_skeleton_and_clips(layer, ctx, skel_idx, &prim_path)?;
	}

	if let Some(children) = ctx.children_by_parent.get(&node_idx) {
		for &child_idx in children {
			emit_node(layer, ctx, child_idx, &prim_path, false)?;
		}
	}
	Ok(())
}

fn emit_node_track_xform(
	layer: &mut UsdLayer,
	prim_path: &str,
	node: &super::super::SceneNode,
	clip: &AnimationClip,
	track: &TransformTrack,
	stage_fps: f32,
) -> Result<()> {
	let mut times: Vec<f32> = Vec::new();
	if let Some(ref s) = track.translation {
		times.extend_from_slice(&s.times);
	}
	if let Some(ref s) = track.rotation {
		times.extend_from_slice(&s.times);
	}
	if let Some(ref s) = track.scale {
		times.extend_from_slice(&s.times);
	}
	if times.is_empty() {
		layer.create_attribute(
			prim_path,
			"xformOp:transform",
			"matrix4d",
			mat_value(&node.local_transform.get_matrix()),
		);
	} else {
		times.sort_by(|a, b| a.total_cmp(b));
		times.dedup_by(|a, b| (*a - *b).abs() <= 1e-5);
		let mut samples = Vec::with_capacity(times.len());
		let mut cursors = [0usize; 3];
		for t in &times {
			let mut tr = node.local_transform;
			if let Some(ref s) = track.translation {
				tr.set_position(s.sample(*t, &mut cursors[0]));
			}
			if let Some(ref s) = track.rotation {
				tr.set_rotation(s.sample(*t, &mut cursors[1]));
			}
			if let Some(ref s) = track.scale {
				tr.set_scale(s.sample(*t, &mut cursors[2]));
			}
			let m = tr.get_matrix();
			if !m.is_finite() {
				return Err(Error::data_loss(format!(
					"USD export animated transform for '{}' is non-finite",
					node.name
				)));
			}
			let tc = (*t * stage_fps).clamp(clip.start_frame as f32, f32::MAX);
			samples.push((f64::from(tc), mat_value(&m)));
		}
		let attr = layer.create_attribute(
			prim_path,
			"xformOp:transform",
			"matrix4d",
			UsdValue::TimeSamples(samples),
		);
		// The samples live in `timeSamples`, not `default`.
		if let Some(UsdValue::TimeSamples(ts)) = attr.fields.remove("default") {
			attr
				.fields
				.insert("timeSamples".to_owned(), UsdValue::TimeSamples(ts));
		}
	}
	let attr = layer.create_attribute(
		prim_path,
		"xformOpOrder",
		"token[]",
		UsdValue::TokenArray(vec!["xformOp:transform".to_owned()]),
	);
	attr.fields.insert(
		"variability".to_owned(),
		UsdValue::Token("uniform".to_owned()),
	);
	Ok(())
}

fn emit_mesh_body(
	layer: &mut UsdLayer,
	prim_path: &str,
	ctx: &ExportCtx<'_>,
	mesh_idx: usize,
	material_id: Option<MaterialId>,
	skin: Option<&SkinnedMeshBind>,
) -> Result<()> {
	let mesh = &ctx.scene.meshes[mesh_idx].data;
	let verts = &mesh.vertices;
	if verts.is_empty() || mesh.indices.is_empty() || !mesh.indices.len().is_multiple_of(3) {
		return Ok(());
	}
	let tri_count = mesh.indices.len() / 3;

	// For skinned meshes export bind-pose vertices so Maya/Blender don't double-deform.
	let points: Vec<[f32; 3]> = if let Some(s) = skin
		&& s.bind_positions.len() == verts.len()
	{
		for p in &s.bind_positions {
			ensure_finite_vec3(*p, "mesh point")?;
		}
		s.bind_positions.iter().map(|p| [p.x, p.y, p.z]).collect()
	} else {
		for v in verts {
			ensure_finite_vec3(v.position, "mesh point")?;
		}
		verts
			.iter()
			.map(|v| [v.position.x, v.position.y, v.position.z])
			.collect()
	};
	let normals: Vec<[f32; 3]> = if let Some(s) = skin
		&& s.bind_normals.len() == verts.len()
	{
		s.bind_normals.iter().map(|p| [p.x, p.y, p.z]).collect()
	} else {
		verts
			.iter()
			.map(|v| [v.normal.x, v.normal.y, v.normal.z])
			.collect()
	};
	let uvs: Vec<[f32; 2]> = verts.iter().map(|v| [v.uv.x, 1.0 - v.uv.y]).collect();

	layer
		.create_attribute(
			prim_path,
			"subdivisionScheme",
			"token",
			UsdValue::Token("none".to_owned()),
		)
		.fields
		.insert(
			"variability".to_owned(),
			UsdValue::Token("uniform".to_owned()),
		);
	layer.create_attribute(
		prim_path,
		"faceVertexCounts",
		"int[]",
		UsdValue::IntArray(vec![3; tri_count]),
	);
	layer.create_attribute(
		prim_path,
		"faceVertexIndices",
		"int[]",
		UsdValue::IntArray(mesh.indices.iter().map(|i| *i as i32).collect()),
	);
	layer.create_attribute(
		prim_path,
		"points",
		"point3f[]",
		UsdValue::Vec3fArray(points),
	);
	let attr = layer.create_attribute(
		prim_path,
		"normals",
		"normal3f[]",
		UsdValue::Vec3fArray(normals),
	);
	attr.fields.insert(
		"interpolation".to_owned(),
		UsdValue::Token("vertex".to_owned()),
	);
	let attr = layer.create_attribute(
		prim_path,
		"primvars:st",
		"texCoord2f[]",
		UsdValue::Vec2fArray(uvs),
	);
	attr.fields.insert(
		"interpolation".to_owned(),
		UsdValue::Token("vertex".to_owned()),
	);

	if let Some(mat_id) = material_id
		&& let Some(mat_path) = ctx.mat_paths.get(&mat_id)
	{
		layer.create_relationship(prim_path, "material:binding", vec![mat_path.clone()]);
	}

	if let Some(s) = skin
		&& let Some(skel_path) = ctx.skel_prim_paths.get(&s.binding.skeleton_index)
	{
		layer.create_relationship(prim_path, "skel:skeleton", vec![skel_path.clone()]);
		layer.create_attribute(
			prim_path,
			"primvars:skel:geomBindTransform",
			"matrix4d",
			mat_value(&s.binding.geom_bind_transform),
		);
		let mut joint_indices = Vec::with_capacity(s.binding.influences.len() * 4);
		let mut joint_weights = Vec::with_capacity(s.binding.influences.len() * 4);
		for inf in &s.binding.influences {
			for k in 0..4 {
				joint_indices.push(inf.joints[k] as i32);
				joint_weights.push(inf.weights[k]);
			}
		}
		let attr = layer.create_attribute(
			prim_path,
			"primvars:skel:jointIndices",
			"int[]",
			UsdValue::IntArray(joint_indices),
		);
		attr
			.fields
			.insert("elementSize".to_owned(), UsdValue::Int(4));
		attr.fields.insert(
			"interpolation".to_owned(),
			UsdValue::Token("vertex".to_owned()),
		);
		let attr = layer.create_attribute(
			prim_path,
			"primvars:skel:jointWeights",
			"float[]",
			UsdValue::FloatArray(joint_weights),
		);
		attr
			.fields
			.insert("elementSize".to_owned(), UsdValue::Int(4));
		attr.fields.insert(
			"interpolation".to_owned(),
			UsdValue::Token("vertex".to_owned()),
		);
	}
	Ok(())
}

fn emit_skeleton_and_clips(
	layer: &mut UsdLayer,
	ctx: &ExportCtx<'_>,
	skel_idx: usize,
	rig_path: &str,
) -> Result<()> {
	let skel_entry = &ctx.animation.skeletons[skel_idx];
	let skel = &skel_entry.skeleton;
	let skel_path = format!("{rig_path}/Skeleton");

	let joint_paths: Vec<String> = skel.joints().iter().map(|j| j.path.clone()).collect();
	let bind_mats: Vec<[[f64; 4]; 4]> = skel
		.joints()
		.iter()
		.map(|j| mat4_array(&j.bind_transform))
		.collect();
	let rest_mats: Vec<[[f64; 4]; 4]> = skel
		.joints()
		.iter()
		.map(|j| mat4_array(&j.rest_transform.get_matrix()))
		.collect();

	let clips = ctx
		.skel_clips
		.get(&skel_idx)
		.map(Vec::as_slice)
		.unwrap_or(&[]);
	let mut anim_names: Vec<String> = Vec::with_capacity(clips.len());
	let mut used_anim_names = HashSet::new();
	let mut active_anim_name: Option<String> = None;
	for (pos, &(clip_idx, clip, _)) in clips.iter().enumerate() {
		let fallback = if pos == 0 {
			"Animation"
		} else {
			"Animation_Take"
		};
		let preferred = if pos == 0 {
			"Animation"
		} else {
			clip.name.as_str()
		};
		let name = unique_prim_name(preferred, fallback, &mut used_anim_names);
		if skel_entry.active_clip == Some(clip_idx) {
			active_anim_name = Some(name.clone());
		}
		anim_names.push(name);
	}

	let bound_anim = active_anim_name
		.as_deref()
		.or_else(|| anim_names.first().map(String::as_str))
		.map(|name| format!("{rig_path}/{name}"));
	crate::usd::skel::add_skeleton(
		layer,
		&skel_path,
		&joint_paths,
		&bind_mats,
		&rest_mats,
		bound_anim.as_deref(),
	)?;

	for (anim_name, &(_, clip, dense)) in anim_names.iter().zip(clips.iter()) {
		emit_skel_animation(layer, rig_path, skel, anim_name, clip, dense, ctx.stage_fps)?;
	}
	Ok(())
}

fn emit_skel_animation(
	layer: &mut UsdLayer,
	rig_path: &str,
	skel: &crate::core::Skeleton,
	anim_name: &str,
	clip: &AnimationClip,
	dense: &DenseSkeletalClip,
	stage_fps: f32,
) -> Result<()> {
	let anim_path = format!("{rig_path}/{anim_name}");
	let ch_n = dense.joint_indices.len();
	let frame_n = dense.frame_times.len();
	if ch_n == 0 || frame_n == 0 {
		return Ok(());
	}

	let anim_joints: Vec<String> = dense
		.joint_indices
		.iter()
		.filter_map(|&ji| skel.joints().get(ji as usize))
		.map(|j| j.path.clone())
		.collect();
	if anim_joints.len() != ch_n {
		return Err(Error::data_loss(format!(
			"USD export SkelAnimation '{}' references an out-of-range joint",
			clip.name
		)));
	}

	let time_codes: Vec<f64> = dense
		.frame_times
		.iter()
		.map(|&t| f64::from(t * stage_fps))
		.collect();
	// Odd channel lengths fall back to identity channels (translations drop out
	// entirely) rather than failing the export.
	let translations: Vec<[f32; 3]> = if matches!(dense.translations.len(), n if n == frame_n * ch_n || n == ch_n)
	{
		dense.translations.iter().map(|v| [v.x, v.y, v.z]).collect()
	} else {
		Vec::new()
	};
	let mut rotations: Vec<[f32; 4]> = dense
		.rotations
		.iter()
		.map(|q| {
			let q = q.try_normalized().unwrap_or_else(Quat::identity);
			[q.x, q.y, q.z, q.w]
		})
		.collect();
	if rotations.len() != frame_n * ch_n && rotations.len() != ch_n {
		rotations = vec![[0.0, 0.0, 0.0, 1.0]; ch_n];
	}
	let mut scales: Vec<[f32; 3]> = dense.scales.iter().map(|v| [v.x, v.y, v.z]).collect();
	if scales.len() != frame_n * ch_n && scales.len() != ch_n {
		scales = vec![[1.0, 1.0, 1.0]; ch_n];
	}
	crate::usd::skel::add_skel_animation(
		layer,
		&anim_path,
		&crate::usd::skel::SkelClipChannels {
			joint_paths: &anim_joints,
			time_codes: &time_codes,
			translations: &translations,
			rotations: &rotations,
			scales: &scales,
		},
	)
}

fn emit_material(
	layer: &mut UsdLayer,
	prim_name: &str,
	scene_mat: &super::super::SceneMaterial,
	used_textures: &mut BTreeSet<u64>,
	extras: Option<&MaterialExtras>,
) -> Result<()> {
	let mat = &scene_mat.data;
	let surface = match mat {
		Material::Surface(s) => Some(s),
		_ => None,
	};
	let (diffuse, metallic, roughness, emissive, opacity) = match mat {
		Material::Surface(s) => (
			s.base_color,
			s.metalness,
			s.roughness,
			[
				s.emission_color[0] * s.emission_scale,
				s.emission_color[1] * s.emission_scale,
				s.emission_color[2] * s.emission_scale,
			],
			s.opacity,
		),
		Material::FlatColor(f) => (
			[f.color.r, f.color.g, f.color.b],
			0.0,
			0.5,
			[0.0; 3],
			f.color.a,
		),
		Material::Unlit(u) => ([u.tint.r, u.tint.g, u.tint.b], 0.0, 1.0, [0.0; 3], u.tint.a),
	};
	let mat_path = format!("/World/Materials/{prim_name}");

	// (shader name, texture handle, color space); ORM unpacks R=occlusion,
	// G=roughness, B=metalness into the matching PreviewSurface inputs.
	let bc_tex = match mat {
		Material::Surface(s) => s.base_color_texture,
		Material::Unlit(u) => u.base_color_texture,
		Material::FlatColor(_) => None,
	};
	let tex_slots: &[(&str, Option<TextureHandle>, &str)] = &[
		("DiffuseTexture", bc_tex, "sRGB"),
		("OrmTexture", surface.and_then(|s| s.orm_texture), "raw"),
		(
			"NormalTexture",
			surface.and_then(|s| s.normal_texture),
			"raw",
		),
		(
			"EmissiveTexture",
			surface.and_then(|s| s.emission_texture),
			"sRGB",
		),
		(
			"OpacityTexture",
			surface.and_then(|s| s.opacity_texture),
			"raw",
		),
	];
	let has_textures = tex_slots.iter().any(|(_, h, _)| h.is_some());

	layer.define_prim(&mat_path, "Material");
	emit_oa_material(layer, &mat_path, scene_mat, extras, used_textures);
	let surf_attr = layer.create_attribute(
		&mat_path,
		"outputs:surface",
		"token",
		UsdValue::Token("".to_owned()),
	);
	surf_attr.fields.remove("default");
	surf_attr.fields.insert(
		"connectionPaths".to_owned(),
		UsdValue::PathList(vec![format!("{mat_path}/PreviewSurface.outputs:surface")]),
	);

	let shader_path = format!("{mat_path}/PreviewSurface");
	layer.define_prim(&shader_path, "Shader");
	let attr = layer.create_attribute(
		&shader_path,
		"info:id",
		"token",
		UsdValue::Token("UsdPreviewSurface".to_owned()),
	);
	attr.fields.insert(
		"variability".to_owned(),
		UsdValue::Token("uniform".to_owned()),
	);
	if let Some(handle) = bc_tex {
		layer.connect_attribute(
			&shader_path,
			"inputs:diffuseColor",
			"color3f",
			&format!("{mat_path}/DiffuseTexture.outputs:rgb"),
		);
		used_textures.insert(handle.0);
	} else {
		layer.create_attribute(
			&shader_path,
			"inputs:diffuseColor",
			"color3f",
			UsdValue::Vec3f(diffuse),
		);
	}
	if let Some(handle) = surface.and_then(|s| s.orm_texture) {
		layer.connect_attribute(
			&shader_path,
			"inputs:occlusion",
			"float",
			&format!("{mat_path}/OrmTexture.outputs:r"),
		);
		layer.connect_attribute(
			&shader_path,
			"inputs:roughness",
			"float",
			&format!("{mat_path}/OrmTexture.outputs:g"),
		);
		layer.connect_attribute(
			&shader_path,
			"inputs:metallic",
			"float",
			&format!("{mat_path}/OrmTexture.outputs:b"),
		);
		used_textures.insert(handle.0);
	} else {
		layer.create_attribute(
			&shader_path,
			"inputs:metallic",
			"float",
			UsdValue::Float(metallic),
		);
		layer.create_attribute(
			&shader_path,
			"inputs:roughness",
			"float",
			UsdValue::Float(roughness),
		);
	}
	if let Some(handle) = surface.and_then(|s| s.normal_texture) {
		layer.connect_attribute(
			&shader_path,
			"inputs:normal",
			"normal3f",
			&format!("{mat_path}/NormalTexture.outputs:rgb"),
		);
		used_textures.insert(handle.0);
	}
	if let Some(handle) = surface.and_then(|s| s.emission_texture) {
		layer.connect_attribute(
			&shader_path,
			"inputs:emissiveColor",
			"color3f",
			&format!("{mat_path}/EmissiveTexture.outputs:rgb"),
		);
		used_textures.insert(handle.0);
	} else if emissive.iter().any(|&v| v.abs() > 1e-6) {
		layer.create_attribute(
			&shader_path,
			"inputs:emissiveColor",
			"color3f",
			UsdValue::Vec3f(emissive),
		);
	}
	if let Some(handle) = surface.and_then(|s| s.opacity_texture) {
		layer.connect_attribute(
			&shader_path,
			"inputs:opacity",
			"float",
			&format!("{mat_path}/OpacityTexture.outputs:r"),
		);
		used_textures.insert(handle.0);
	} else if surface
		.is_some_and(|s| s.alpha_mode != AlphaMode::Opaque && s.base_color_texture.is_some())
	{
		// Non-opaque surfaces pack alpha into the base-color texture.
		layer.connect_attribute(
			&shader_path,
			"inputs:opacity",
			"float",
			&format!("{mat_path}/DiffuseTexture.outputs:a"),
		);
	} else if (opacity - 1.0).abs() > 1e-4 {
		layer.create_attribute(
			&shader_path,
			"inputs:opacity",
			"float",
			UsdValue::Float(opacity),
		);
	}
	if let Some(s) = surface {
		if s.alpha_mode == AlphaMode::AlphaTest {
			layer.create_attribute(
				&shader_path,
				"inputs:opacityThreshold",
				"float",
				UsdValue::Float(s.alpha_cutoff),
			);
		}
		if (s.specular_ior - 1.5).abs() > 1e-4 {
			layer.create_attribute(
				&shader_path,
				"inputs:ior",
				"float",
				UsdValue::Float(s.specular_ior),
			);
		}
		if s.coat_weight > 1e-6 {
			layer.create_attribute(
				&shader_path,
				"inputs:clearcoat",
				"float",
				UsdValue::Float(s.coat_weight),
			);
			layer.create_attribute(
				&shader_path,
				"inputs:clearcoatRoughness",
				"float",
				UsdValue::Float(s.coat_roughness),
			);
		}
	}
	let out_attr = layer.create_attribute(
		&shader_path,
		"outputs:surface",
		"token",
		UsdValue::Token("".to_owned()),
	);
	out_attr.fields.remove("default");

	if has_textures {
		let (uv_scale, uv_offset, uv_rotation) = match mat {
			Material::Surface(s) => (s.uv_scale, s.uv_offset, s.uv_rotation),
			Material::Unlit(u) => (u.uv_scale, u.uv_offset, 0.0),
			Material::FlatColor(_) => ([1.0, 1.0], [0.0, 0.0], 0.0),
		};
		let primvar_path = format!("{mat_path}/PrimvarSt");
		layer.define_prim(&primvar_path, "Shader");
		let attr = layer.create_attribute(
			&primvar_path,
			"info:id",
			"token",
			UsdValue::Token("UsdPrimvarReader_float2".to_owned()),
		);
		attr.fields.insert(
			"variability".to_owned(),
			UsdValue::Token("uniform".to_owned()),
		);
		layer.create_attribute(
			&primvar_path,
			"inputs:varname",
			"string",
			UsdValue::String("st".to_owned()),
		);
		let out_attr = layer.create_attribute(
			&primvar_path,
			"outputs:result",
			"float2",
			UsdValue::Vec2f([0.0, 0.0]),
		);
		out_attr.fields.remove("default");

		let uv_identity = uv_scale == [1.0, 1.0] && uv_offset == [0.0, 0.0] && uv_rotation.abs() < 1e-6;
		let st_source = if uv_identity {
			"PrimvarSt"
		} else {
			let uv_path = format!("{mat_path}/UvTransform");
			layer.define_prim(&uv_path, "Shader");
			let attr = layer.create_attribute(
				&uv_path,
				"info:id",
				"token",
				UsdValue::Token("UsdTransform2d".to_owned()),
			);
			attr.fields.insert(
				"variability".to_owned(),
				UsdValue::Token("uniform".to_owned()),
			);
			layer.connect_attribute(
				&uv_path,
				"inputs:in",
				"float2",
				&format!("{mat_path}/PrimvarSt.outputs:result"),
			);
			layer.create_attribute(
				&uv_path,
				"inputs:scale",
				"float2",
				UsdValue::Vec2f(uv_scale),
			);
			layer.create_attribute(
				&uv_path,
				"inputs:translation",
				"float2",
				UsdValue::Vec2f(uv_offset),
			);
			layer.create_attribute(
				&uv_path,
				"inputs:rotation",
				"float",
				UsdValue::Float(uv_rotation.to_degrees()),
			);
			let out_attr = layer.create_attribute(
				&uv_path,
				"outputs:result",
				"float2",
				UsdValue::Vec2f([0.0, 0.0]),
			);
			out_attr.fields.remove("default");
			"UvTransform"
		};

		for &(shader_name, handle, color_space) in tex_slots {
			let Some(handle) = handle else { continue };
			let image_idx = handle.0 - 1;
			let tex_path = format!("{mat_path}/{shader_name}");
			layer.define_prim(&tex_path, "Shader");
			let attr = layer.create_attribute(
				&tex_path,
				"info:id",
				"token",
				UsdValue::Token("UsdUVTexture".to_owned()),
			);
			attr.fields.insert(
				"variability".to_owned(),
				UsdValue::Token("uniform".to_owned()),
			);
			layer.connect_attribute(
				&tex_path,
				"inputs:st",
				"float2",
				&format!("{mat_path}/{st_source}.outputs:result"),
			);
			layer.create_attribute(
				&tex_path,
				"inputs:file",
				"asset",
				UsdValue::AssetPath(format!("textures/{image_idx}.png")),
			);
			layer.create_attribute(
				&tex_path,
				"inputs:sourceColorSpace",
				"token",
				UsdValue::Token(color_space.to_owned()),
			);
			match shader_name {
				"OrmTexture" => {
					for ch in ["r", "g", "b"] {
						let a = layer.create_attribute(
							&tex_path,
							&format!("outputs:{ch}"),
							"float",
							UsdValue::Float(0.0),
						);
						a.fields.remove("default");
					}
				}
				"OpacityTexture" => {
					let a = layer.create_attribute(&tex_path, "outputs:r", "float", UsdValue::Float(0.0));
					a.fields.remove("default");
				}
				"DiffuseTexture" => {
					let a = layer.create_attribute(
						&tex_path,
						"outputs:rgb",
						"float3",
						UsdValue::Vec3f([0.0; 3]),
					);
					a.fields.remove("default");
					let a = layer.create_attribute(&tex_path, "outputs:a", "float", UsdValue::Float(0.0));
					a.fields.remove("default");
				}
				_ => {
					let a = layer.create_attribute(
						&tex_path,
						"outputs:rgb",
						"float3",
						UsdValue::Vec3f([0.0; 3]),
					);
					a.fields.remove("default");
				}
			}
		}
	}
	Ok(())
}

/// `oa:` extension block — the authoritative, lossless material record for
/// OA loaders. The `UsdPreviewSurface` emitted beside it is a DCC-interop
/// approximation; `oa:` attributes restore every `SurfaceMaterial` field
/// (and `GlbMaterial` state via [`MaterialExtras`]) verbatim.
fn emit_oa_material(
	layer: &mut UsdLayer,
	mat_path: &str,
	mat: &super::super::SceneMaterial,
	extras: Option<&MaterialExtras>,
	used_textures: &mut BTreeSet<u64>,
) {
	macro_rules! f {
		($name:literal, $v:expr) => {
			layer.create_custom_attribute(mat_path, $name, "float", UsdValue::Float($v))
		};
	}
	macro_rules! v2 {
		($name:literal, $v:expr) => {
			layer.create_custom_attribute(mat_path, $name, "float2", UsdValue::Vec2f($v))
		};
	}
	macro_rules! v3 {
		($name:literal, $v:expr) => {
			layer.create_custom_attribute(mat_path, $name, "color3f", UsdValue::Vec3f($v))
		};
	}
	macro_rules! v4 {
		($name:literal, $v:expr) => {
			layer.create_custom_attribute(mat_path, $name, "color4f", UsdValue::Vec4f($v))
		};
	}
	macro_rules! b {
		($name:literal, $v:expr) => {
			layer.create_custom_attribute(mat_path, $name, "bool", UsdValue::Bool($v))
		};
	}
	macro_rules! i32v {
		($name:literal, $v:expr) => {
			layer.create_custom_attribute(mat_path, $name, "int", UsdValue::Int($v))
		};
	}
	let alpha_mode_idx = |m: AlphaMode| match m {
		AlphaMode::Opaque => 0,
		AlphaMode::AlphaTest => 1,
		AlphaMode::Blend => 2,
	};
	if !mat.name.is_empty() {
		layer.create_custom_attribute(
			mat_path,
			"oa:nodeName",
			"string",
			UsdValue::String(mat.name.clone()),
		);
	}
	match &mat.data {
		Material::Surface(s) => {
			layer.create_custom_attribute(
				mat_path,
				"oa:materialKind",
				"token",
				UsdValue::Token("surface".to_owned()),
			);
			v3!("oa:baseColor", s.base_color);
			f!("oa:metalness", s.metalness);
			f!("oa:roughness", s.roughness);
			f!("oa:diffuseRoughness", s.diffuse_roughness);
			f!("oa:normalScale", s.normal_scale);
			f!("oa:specularIor", s.specular_ior);
			f!("oa:specularAnisotropy", s.specular_anisotropy);
			f!(
				"oa:specularAnisotropyRotation",
				s.specular_anisotropy_rotation
			);
			v3!("oa:specularColor", s.specular_color);
			f!("oa:transmissionWeight", s.transmission_weight);
			f!("oa:transmissionThickness", s.transmission_thickness);
			f!("oa:transmissionDepth", s.transmission_depth);
			v3!("oa:transmissionColor", s.transmission_color);
			v3!("oa:emissionColor", s.emission_color);
			f!("oa:emissionScale", s.emission_scale);
			f!("oa:coatWeight", s.coat_weight);
			f!("oa:coatRoughness", s.coat_roughness);
			f!("oa:coatIor", s.coat_ior);
			v3!("oa:coatColor", s.coat_color);
			f!("oa:sheenWeight", s.sheen_weight);
			f!("oa:sheenRoughness", s.sheen_roughness);
			v3!("oa:sheenColor", s.sheen_color);
			f!("oa:subsurfaceWeight", s.subsurface_weight);
			v3!("oa:subsurfaceColor", s.subsurface_color);
			v3!("oa:subsurfaceRadius", s.subsurface_radius);
			f!("oa:opacity", s.opacity);
			f!("oa:alphaCutoff", s.alpha_cutoff);
			i32v!("oa:alphaMode", alpha_mode_idx(s.alpha_mode));
			b!("oa:unlit", s.unlit);
			v2!("oa:uvScale", s.uv_scale);
			v2!("oa:uvOffset", s.uv_offset);
			f!("oa:uvRotation", s.uv_rotation);
			if let Some(graph) = &s.graph {
				layer.create_custom_attribute(
					mat_path,
					"oa:materialGraph",
					"string",
					UsdValue::String(graph.to_string()),
				);
			}
			// Surface-level texture fields that have `oa:map*` equivalents are
			// emitted whenever `extras` did not already cover the slot, so the
			// authoritative block still lists every binding preview connects
			// would restore on reimport.
			for (attr, handle, slot) in [
				("oa:mapOrm", s.orm_texture, 0usize),
				("oa:mapNormal", s.normal_texture, 1),
				("oa:mapOcclusion", s.occlusion_texture, 2),
				("oa:mapEmissive", s.emission_texture, 3),
				("oa:mapTransmission", s.transmission_texture, 4),
				("oa:mapCoatWeight", s.coat_weight_texture, 5),
				("oa:mapCoatRoughness", s.coat_roughness_texture, 6),
				("oa:mapCoatNormal", s.coat_normal_texture, 7),
				("oa:mapThickness", s.thickness_texture, 8),
				("oa:mapOpacity", s.opacity_texture, usize::MAX),
			] {
				let covered = slot != usize::MAX && extras.is_some_and(|x| x.maps[slot].is_some());
				if !covered && let Some(h) = handle {
					let idx = h.0 - 1;
					layer.create_custom_attribute(
						mat_path,
						attr,
						"string",
						UsdValue::String(format!("textures/{idx}.png")),
					);
					used_textures.insert(h.0);
				}
			}
		}
		Material::Unlit(u) => {
			layer.create_custom_attribute(
				mat_path,
				"oa:materialKind",
				"token",
				UsdValue::Token("unlit".to_owned()),
			);
			v4!("oa:tint", [u.tint.r, u.tint.g, u.tint.b, u.tint.a]);
			v2!("oa:uvScale", u.uv_scale);
			v2!("oa:uvOffset", u.uv_offset);
			i32v!("oa:alphaMode", alpha_mode_idx(u.alpha_mode));
		}
		Material::FlatColor(fc) => {
			layer.create_custom_attribute(
				mat_path,
				"oa:materialKind",
				"token",
				UsdValue::Token("flat".to_owned()),
			);
			v4!("oa:color", [fc.color.r, fc.color.g, fc.color.b, fc.color.a]);
			f!("oa:opacity", fc.opacity);
		}
	}
	let Some(x) = extras else { return };
	b!("oa:flipNormalY", x.flip_normal_y);
	b!("oa:doubleSided", x.double_sided);
	f!("oa:occlusionStrength", x.occlusion_strength);
	b!("oa:authoredVolume", x.authored_volume);
	f!("oa:coatNormalScale", x.coat_normal_scale);
	i32v!("oa:uv1Mask", x.uv1_mask as i32);
	layer.create_custom_attribute(
		mat_path,
		"oa:mipFilters",
		"int[]",
		UsdValue::IntArray(x.mip_filters.iter().map(|v| *v as i32).collect()),
	);
	const MAP_ATTRS: [&str; 9] = [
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
	for (slot, idx) in x.maps.iter().enumerate() {
		let Some(idx) = idx else { continue };
		layer.create_custom_attribute(
			mat_path,
			MAP_ATTRS[slot],
			"string",
			UsdValue::String(format!("textures/{idx}.png")),
		);
		used_textures.insert(u64::from(*idx) + 1);
	}
}

// ── Layer construction helpers ──────────────────────────────────────────────

/// Create (or get) a `def` prim spec at `path` and register it in its parent's
/// `primChildren`. Returns the spec for further field edits.
fn mat4_array(m: &Mat4) -> [[f64; 4]; 4] {
	m.cast::<f64>().m
}

fn mat_value(m: &Mat4) -> UsdValue {
	UsdValue::Matrix4d(mat4_array(m))
}

fn is_identity_mat4(m: &Mat4) -> bool {
	let id: Mat4 = Mat4::identity();
	for r in 0usize..4 {
		for c in 0usize..4 {
			let diff: f32 = m.m[r][c] - id.m[r][c];
			if diff.abs() > 1e-6_f32 {
				return false;
			}
		}
	}
	true
}

fn ensure_finite_vec3(v: Vec3, label: &str) -> Result<()> {
	if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
		return Err(Error::data_loss(format!(
			"USD export contains non-finite {label}"
		)));
	}
	Ok(())
}
