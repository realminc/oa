//! Standards-compliant OpenUSD 1.0 (`.usda` / `.usdz`) scene and selection
//! exporter for OA [`Scene`] + [`SceneAnimation`] assets.
//!
//! Exports full `Xform` hierarchies, `Mesh` geometry with normals/UVs and
//! `UsdPreviewSurface` materials, `SkelRoot` + `Skeleton` + `SkelAnimation`
//! rigs (including `SkelBindingAPI` skinning bindings), and `NodeTracks`
//! transform animations so exported files open cleanly in Maya, Blender,
//! Reality Composer, and OA itself.

use std::{
	collections::{HashMap, HashSet},
	fmt::Write as _,
};

use crate::{
	Error, Result,
	anim::{AnimationClip, AnimationClipData, DenseSkeletalClip, TransformTrack},
	vlm::{Mat4, Quat, Vec3},
};

use super::{
	Material, MaterialId, Scene, SceneAnimation, SceneMeshId, SceneNodeId, SkinnedMeshBind,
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

	// Index clips driving exported skeletons or exported non-joint nodes.
	let mut skel_clips: HashMap<usize, Vec<(usize, &AnimationClip, &DenseSkeletalClip)>> =
		HashMap::new();
	let mut node_tracks: HashMap<usize, (&AnimationClip, &TransformTrack)> = HashMap::new();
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
					if track.target_index < node_count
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

	// Emit OpenUSD 1.0 stage header.
	let mut out = String::with_capacity(8192);
	writeln!(out, "#usda 1.0").unwrap();
	writeln!(out, "(").unwrap();
	writeln!(out, "    defaultPrim = \"World\"").unwrap();
	if let (Some(start), Some(end)) = (stage_start, stage_end) {
		writeln!(out, "    startTimeCode = {start}").unwrap();
		writeln!(out, "    endTimeCode = {end}").unwrap();
		writeln!(out, "    framesPerSecond = {}", fmt_f32(fps)).unwrap();
		writeln!(out, "    timeCodesPerSecond = {}", fmt_f32(fps)).unwrap();
	}
	writeln!(out, "    metersPerUnit = 1").unwrap();
	writeln!(out, "    upAxis = \"Y\"").unwrap();
	writeln!(out, ")\n").unwrap();

	writeln!(out, "def Xform \"World\"").unwrap();
	writeln!(out, "{{").unwrap();

	// Emit /World/Materials scope.
	if !used_mat_ids.is_empty() {
		writeln!(out, "    def Scope \"Materials\"").unwrap();
		writeln!(out, "    {{").unwrap();
		for &mat_id in &used_mat_ids {
			let Some(mat) = scene.materials.iter().find(|m| m.id == mat_id) else {
				continue;
			};
			let path = &mat_paths[&mat_id];
			let prim_name = path.rsplit_once('/').map_or(path.as_str(), |(_, n)| n);
			emit_material(&mut out, prim_name, &mat.data)?;
		}
		writeln!(out, "    }}\n").unwrap();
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
		stage_fps: fps,
		selection_mode: selected_nodes.is_some(),
	};

	for &root_idx in &top_roots {
		emit_node(&mut out, &export_ctx, root_idx, "/World", true, 1)?;
	}

	// Emit rootless skeletons directly under /World.
	for &skel_idx in &exported_skels {
		if animation.skeletons[skel_idx].root_node.is_none() {
			let skel_path = &skel_prim_paths[&skel_idx];
			let rig_path = skel_path
				.strip_suffix("/Skeleton")
				.unwrap_or(skel_path.as_str());
			let rig_name = rig_path.rsplit_once('/').map_or("Rig", |(_, n)| n);
			writeln!(out, "    def SkelRoot \"{rig_name}\"").unwrap();
			writeln!(out, "    {{").unwrap();
			emit_skeleton_and_clips(&mut out, &export_ctx, skel_idx, rig_path, 2)?;
			writeln!(out, "    }}").unwrap();
		}
	}

	writeln!(out, "}}").unwrap();
	Ok(out)
}

/// Write a full scene or selection to a `.usda`, `.usd`, or `.usdz` file atomically.
///
/// `.usdz` writes an uncompressed, 64-byte-aligned ZIP archive containing
/// `scene.usda` (compatible with Maya, Blender, Reality Composer, and OA).
/// `.usda` and `.usd` write UTF-8 OpenUSD 1.0 ASCII directly.
///
/// # Errors
///
/// Returns an error on invalid selection, non-finite data, or filesystem failure.
#[cfg(feature = "viewer")]
pub fn export_usd_file(
	path: &Path,
	scene: &Scene,
	animation: &SceneAnimation,
	selected_nodes: Option<&[usize]>,
) -> Result<()> {
	let stage = export_usda_string(scene, animation, selected_nodes)?;
	let is_usdz = path
		.extension()
		.and_then(|e| e.to_str())
		.is_some_and(|ext| ext.eq_ignore_ascii_case("usdz"));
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
	let mut file = tempfile::NamedTempFile::new_in(directory)
		.map_err(|error| Error::io("create USD export temp file", error))?;
	if is_usdz {
		let mut archive = zip::ZipWriter::new(file.as_file_mut());
		archive
			.start_file(
				"scene.usda",
				zip::write::SimpleFileOptions::default()
					.compression_method(zip::CompressionMethod::Stored)
					.with_alignment(64),
			)
			.map_err(|error| Error::io("start USDZ archive layer", error.into()))?;
		archive
			.write_all(stage.as_bytes())
			.map_err(|error| Error::io("write USDZ layer", error))?;
		archive
			.finish()
			.map_err(|error| Error::io("finish USDZ archive", error.into()))?;
	} else {
		file
			.as_file_mut()
			.write_all(stage.as_bytes())
			.map_err(|error| Error::io("write USDA file", error))?;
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
	out: &mut String,
	ctx: &ExportCtx<'_>,
	node_idx: usize,
	parent_path: &str,
	is_top_root: bool,
	indent_level: usize,
) -> Result<()> {
	let node = &ctx.scene.nodes[node_idx];
	let prim_name = &ctx.node_prim_names[&node_idx];
	let prim_path = format!("{parent_path}/{prim_name}");
	let indent = "    ".repeat(indent_level);
	let inner = "    ".repeat(indent_level + 1);
	let skel_opt = ctx.root_to_skel.get(&node_idx).copied();
	let mesh_opt = (node.mesh.0 != 0)
		.then(|| ctx.mesh_by_id.get(&node.mesh).copied())
		.flatten();
	let skin_opt = ctx.skin_by_node.get(&node_idx).copied();

	let prim_type = if skel_opt.is_some() {
		"SkelRoot"
	} else if mesh_opt.is_some() {
		"Mesh"
	} else {
		"Xform"
	};

	if skin_opt.is_some() {
		writeln!(
			out,
			"{indent}def {prim_type} \"{prim_name}\" (prepend apiSchemas = [\"SkelBindingAPI\"])"
		)
		.unwrap();
	} else {
		writeln!(out, "{indent}def {prim_type} \"{prim_name}\"").unwrap();
	}
	writeln!(out, "{indent}{{").unwrap();

	if !node.visible {
		writeln!(out, "{inner}token visibility = \"invisible\"").unwrap();
	}
	if node.name.contains(':') {
		let escaped = node.name.replace('\\', "\\\\").replace('"', "\\\"");
		writeln!(out, "{inner}custom string oa:nodeName = \"{escaped}\"").unwrap();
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
		emit_node_track_xform(out, &inner, node, clip, track, ctx.stage_fps)?;
	} else if !is_identity_mat4(&local_mat) {
		writeln!(
			out,
			"{inner}matrix4d xformOp:transform = {}",
			fmt_mat4(&local_mat)
		)
		.unwrap();
		writeln!(
			out,
			"{inner}uniform token[] xformOpOrder = [\"xformOp:transform\"]"
		)
		.unwrap();
	}

	if let Some(mesh_idx) = mesh_opt {
		emit_mesh_body(out, ctx, mesh_idx, node.material, skin_opt, &inner)?;
	}

	if let Some(skel_idx) = skel_opt {
		emit_skeleton_and_clips(out, ctx, skel_idx, &prim_path, indent_level + 1)?;
	}

	if let Some(children) = ctx.children_by_parent.get(&node_idx) {
		for &child_idx in children {
			emit_node(out, ctx, child_idx, &prim_path, false, indent_level + 1)?;
		}
	}

	writeln!(out, "{indent}}}").unwrap();
	Ok(())
}

fn emit_node_track_xform(
	out: &mut String,
	inner: &str,
	node: &super::SceneNode,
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
		let m = node.local_transform.get_matrix();
		writeln!(out, "{inner}matrix4d xformOp:transform = {}", fmt_mat4(&m)).unwrap();
		writeln!(
			out,
			"{inner}uniform token[] xformOpOrder = [\"xformOp:transform\"]"
		)
		.unwrap();
		return Ok(());
	}
	times.sort_by(|a, b| a.total_cmp(b));
	times.dedup_by(|a, b| (*a - *b).abs() <= 1e-5);
	writeln!(out, "{inner}matrix4d xformOp:transform.timeSamples = {{").unwrap();
	let mut cursors = [0usize; 3];
	for t in times {
		let mut tr = node.local_transform;
		if let Some(ref s) = track.translation {
			tr.set_position(s.sample(t, &mut cursors[0]));
		}
		if let Some(ref s) = track.rotation {
			tr.set_rotation(s.sample(t, &mut cursors[1]));
		}
		if let Some(ref s) = track.scale {
			tr.set_scale(s.sample(t, &mut cursors[2]));
		}
		let m = tr.get_matrix();
		if !m.is_finite() {
			return Err(Error::data_loss(format!(
				"USD export animated transform for '{}' is non-finite",
				node.name
			)));
		}
		let tc = (t * stage_fps).clamp(clip.start_frame as f32, f32::MAX);
		writeln!(out, "{inner}    {}: {},", fmt_timecode(tc), fmt_mat4(&m)).unwrap();
	}
	writeln!(out, "{inner}}}").unwrap();
	writeln!(
		out,
		"{inner}uniform token[] xformOpOrder = [\"xformOp:transform\"]"
	)
	.unwrap();
	Ok(())
}

fn emit_mesh_body(
	out: &mut String,
	ctx: &ExportCtx<'_>,
	mesh_idx: usize,
	material_id: Option<MaterialId>,
	skin: Option<&SkinnedMeshBind>,
	inner: &str,
) -> Result<()> {
	let mesh = &ctx.scene.meshes[mesh_idx].data;
	let verts = &mesh.vertices;
	if verts.is_empty() || mesh.indices.is_empty() || !mesh.indices.len().is_multiple_of(3) {
		return Ok(());
	}
	let tri_count = mesh.indices.len() / 3;
	let counts = vec!["3"; tri_count].join(", ");
	let indices = mesh
		.indices
		.iter()
		.map(u32::to_string)
		.collect::<Vec<_>>()
		.join(", ");

	// For skinned meshes export bind-pose vertices so Maya/Blender don't double-deform.
	let points: Vec<String> = if let Some(s) = skin
		&& s.bind_positions.len() == verts.len()
	{
		for p in &s.bind_positions {
			ensure_finite_vec3(*p, "mesh point")?;
		}
		s.bind_positions.iter().copied().map(fmt_vec3).collect()
	} else {
		for v in verts {
			ensure_finite_vec3(v.position, "mesh point")?;
		}
		verts.iter().map(|v| fmt_vec3(v.position)).collect()
	};
	let normals: Vec<String> = if let Some(s) = skin
		&& s.bind_normals.len() == verts.len()
	{
		s.bind_normals.iter().copied().map(fmt_vec3).collect()
	} else {
		verts.iter().map(|v| fmt_vec3(v.normal)).collect()
	};
	let uvs: Vec<String> = verts
		.iter()
		.map(|v| format!("({}, {})", fmt_f32(v.uv.x), fmt_f32(1.0 - v.uv.y)))
		.collect();

	writeln!(out, "{inner}int[] faceVertexCounts = [{counts}]").unwrap();
	writeln!(out, "{inner}int[] faceVertexIndices = [{indices}]").unwrap();
	writeln!(out, "{inner}point3f[] points = [{}]", points.join(", ")).unwrap();
	writeln!(
		out,
		"{inner}normal3f[] normals = [{}] (\n{inner}    interpolation = \"vertex\"\n{inner})",
		normals.join(", ")
	)
	.unwrap();
	writeln!(
		out,
		"{inner}texCoord2f[] primvars:st = [{}] (\n{inner}    interpolation = \"vertex\"\n{inner})",
		uvs.join(", ")
	)
	.unwrap();

	if let Some(mat_id) = material_id
		&& let Some(mat_path) = ctx.mat_paths.get(&mat_id)
	{
		writeln!(out, "{inner}rel material:binding = <{mat_path}>").unwrap();
	}

	if let Some(s) = skin
		&& let Some(skel_path) = ctx.skel_prim_paths.get(&s.binding.skeleton_index)
	{
		writeln!(out, "{inner}rel skel:skeleton = <{skel_path}>").unwrap();
		writeln!(
			out,
			"{inner}matrix4d primvars:skel:geomBindTransform = {}",
			fmt_mat4(&s.binding.geom_bind_transform)
		)
		.unwrap();
		let mut joint_indices = Vec::with_capacity(s.binding.influences.len() * 4);
		let mut joint_weights = Vec::with_capacity(s.binding.influences.len() * 4);
		for inf in &s.binding.influences {
			for k in 0..4 {
				joint_indices.push(inf.joints[k].to_string());
				joint_weights.push(fmt_f32(inf.weights[k]));
			}
		}
		writeln!(
			out,
			"{inner}int[] primvars:skel:jointIndices = [{}] (\n{inner}    elementSize = 4\n{inner}    interpolation = \"vertex\"\n{inner})",
			joint_indices.join(", ")
		)
		.unwrap();
		writeln!(
			out,
			"{inner}float[] primvars:skel:jointWeights = [{}] (\n{inner}    elementSize = 4\n{inner}    interpolation = \"vertex\"\n{inner})",
			joint_weights.join(", ")
		)
		.unwrap();
	}
	Ok(())
}

fn emit_skeleton_and_clips(
	out: &mut String,
	ctx: &ExportCtx<'_>,
	skel_idx: usize,
	rig_path: &str,
	indent_level: usize,
) -> Result<()> {
	let skel_entry = &ctx.animation.skeletons[skel_idx];
	let skel = &skel_entry.skeleton;
	let indent = "    ".repeat(indent_level);
	let inner = "    ".repeat(indent_level + 1);

	let joint_paths: Vec<String> = skel
		.joints()
		.iter()
		.map(|j| format!("\"{}\"", j.path))
		.collect();
	let bind_mats: Vec<String> = skel
		.joints()
		.iter()
		.map(|j| fmt_mat4(&j.bind_transform))
		.collect();
	let rest_mats: Vec<String> = skel
		.joints()
		.iter()
		.map(|j| fmt_mat4(&j.rest_transform.get_matrix()))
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

	writeln!(
		out,
		"{indent}def Skeleton \"Skeleton\" (prepend apiSchemas = [\"SkelBindingAPI\"])"
	)
	.unwrap();
	writeln!(out, "{indent}{{").unwrap();
	writeln!(
		out,
		"{inner}uniform token[] joints = [{}]",
		joint_paths.join(", ")
	)
	.unwrap();
	writeln!(
		out,
		"{inner}uniform matrix4d[] bindTransforms = [{}]",
		bind_mats.join(", ")
	)
	.unwrap();
	writeln!(
		out,
		"{inner}uniform matrix4d[] restTransforms = [{}]",
		rest_mats.join(", ")
	)
	.unwrap();
	if let Some(bound_anim) = active_anim_name
		.as_deref()
		.or_else(|| anim_names.first().map(String::as_str))
	{
		writeln!(
			out,
			"{inner}rel skel:animationSource = <{rig_path}/{bound_anim}>"
		)
		.unwrap();
	}
	writeln!(out, "{indent}}}").unwrap();

	for (anim_name, &(_, clip, dense)) in anim_names.iter().zip(clips.iter()) {
		emit_skel_animation(
			out,
			skel,
			anim_name,
			clip,
			dense,
			ctx.stage_fps,
			indent_level,
		)?;
	}
	Ok(())
}

fn emit_skel_animation(
	out: &mut String,
	skel: &crate::anim::Skeleton,
	anim_name: &str,
	clip: &AnimationClip,
	dense: &DenseSkeletalClip,
	stage_fps: f32,
	indent_level: usize,
) -> Result<()> {
	let indent = "    ".repeat(indent_level);
	let inner = "    ".repeat(indent_level + 1);
	let ch_n = dense.joint_indices.len();
	let frame_n = dense.frame_times.len();
	if ch_n == 0 || frame_n == 0 {
		return Ok(());
	}

	let anim_joints: Vec<String> = dense
		.joint_indices
		.iter()
		.filter_map(|&ji| skel.joints().get(ji as usize))
		.map(|j| format!("\"{}\"", j.path))
		.collect();
	if anim_joints.len() != ch_n {
		return Err(Error::data_loss(format!(
			"USD export SkelAnimation '{}' references an out-of-range joint",
			clip.name
		)));
	}

	writeln!(out, "{indent}def SkelAnimation \"{anim_name}\"").unwrap();
	writeln!(out, "{indent}{{").unwrap();
	writeln!(
		out,
		"{inner}uniform token[] joints = [{}]",
		anim_joints.join(", ")
	)
	.unwrap();

	let time_codes: Vec<f32> = dense.frame_times.iter().map(|&t| t * stage_fps).collect();

	// Translations.
	if dense.translations.len() == frame_n * ch_n {
		writeln!(out, "{inner}float3[] translations.timeSamples = {{").unwrap();
		for (f, &tc) in time_codes.iter().enumerate() {
			let slice = &dense.translations[f * ch_n..(f + 1) * ch_n];
			for &v in slice {
				ensure_finite_vec3(v, "animation translation")?;
			}
			let row = slice
				.iter()
				.copied()
				.map(fmt_vec3)
				.collect::<Vec<_>>()
				.join(", ");
			writeln!(out, "{inner}    {}: [{row}],", fmt_timecode(tc)).unwrap();
		}
		writeln!(out, "{inner}}}").unwrap();
	} else if dense.translations.len() == ch_n {
		let row = dense
			.translations
			.iter()
			.copied()
			.map(fmt_vec3)
			.collect::<Vec<_>>()
			.join(", ");
		writeln!(out, "{inner}float3[] translations = [{row}]").unwrap();
	}

	// Rotations (OpenUSD quatf is (w, x, y, z)).
	if dense.rotations.len() == frame_n * ch_n {
		writeln!(out, "{inner}quatf[] rotations.timeSamples = {{").unwrap();
		for (f, &tc) in time_codes.iter().enumerate() {
			let slice = &dense.rotations[f * ch_n..(f + 1) * ch_n];
			let row = slice
				.iter()
				.copied()
				.map(fmt_quat)
				.collect::<Vec<_>>()
				.join(", ");
			writeln!(out, "{inner}    {}: [{row}],", fmt_timecode(tc)).unwrap();
		}
		writeln!(out, "{inner}}}").unwrap();
	} else if dense.rotations.len() == ch_n {
		let row = dense
			.rotations
			.iter()
			.copied()
			.map(fmt_quat)
			.collect::<Vec<_>>()
			.join(", ");
		writeln!(out, "{inner}quatf[] rotations = [{row}]").unwrap();
	} else {
		let row = vec!["(1, 0, 0, 0)"; ch_n].join(", ");
		writeln!(out, "{inner}quatf[] rotations = [{row}]").unwrap();
	}

	// Scales.
	if dense.scales.len() == frame_n * ch_n {
		writeln!(out, "{inner}half3[] scales.timeSamples = {{").unwrap();
		for (f, &tc) in time_codes.iter().enumerate() {
			let slice = &dense.scales[f * ch_n..(f + 1) * ch_n];
			let row = slice
				.iter()
				.copied()
				.map(fmt_vec3)
				.collect::<Vec<_>>()
				.join(", ");
			writeln!(out, "{inner}    {}: [{row}],", fmt_timecode(tc)).unwrap();
		}
		writeln!(out, "{inner}}}").unwrap();
	} else if dense.scales.len() == ch_n {
		let row = dense
			.scales
			.iter()
			.copied()
			.map(fmt_vec3)
			.collect::<Vec<_>>()
			.join(", ");
		writeln!(out, "{inner}half3[] scales = [{row}]").unwrap();
	} else {
		let row = vec!["(1, 1, 1)"; ch_n].join(", ");
		writeln!(out, "{inner}half3[] scales = [{row}]").unwrap();
	}

	writeln!(out, "{indent}}}").unwrap();
	Ok(())
}

fn emit_material(out: &mut String, prim_name: &str, mat: &Material) -> Result<()> {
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
	writeln!(out, "        def Material \"{prim_name}\"").unwrap();
	writeln!(out, "        {{").unwrap();
	writeln!(
		out,
		"            token outputs:surface.connect = </World/Materials/{prim_name}/PreviewSurface.outputs:surface>"
	)
	.unwrap();
	writeln!(out, "            def Shader \"PreviewSurface\"").unwrap();
	writeln!(out, "            {{").unwrap();
	writeln!(
		out,
		"                uniform token info:id = \"UsdPreviewSurface\""
	)
	.unwrap();
	writeln!(
		out,
		"                color3f inputs:diffuseColor = ({}, {}, {})",
		fmt_f32(diffuse[0]),
		fmt_f32(diffuse[1]),
		fmt_f32(diffuse[2])
	)
	.unwrap();
	writeln!(
		out,
		"                float inputs:metallic = {}",
		fmt_f32(metallic)
	)
	.unwrap();
	writeln!(
		out,
		"                float inputs:roughness = {}",
		fmt_f32(roughness)
	)
	.unwrap();
	if emissive.iter().any(|&v| v.abs() > 1e-6) {
		writeln!(
			out,
			"                color3f inputs:emissiveColor = ({}, {}, {})",
			fmt_f32(emissive[0]),
			fmt_f32(emissive[1]),
			fmt_f32(emissive[2])
		)
		.unwrap();
	}
	if (opacity - 1.0).abs() > 1e-4 {
		writeln!(
			out,
			"                float inputs:opacity = {}",
			fmt_f32(opacity)
		)
		.unwrap();
	}
	writeln!(out, "                token outputs:surface").unwrap();
	writeln!(out, "            }}").unwrap();
	writeln!(out, "        }}").unwrap();
	Ok(())
}

fn unique_prim_name(raw: &str, fallback: &str, used: &mut HashSet<String>) -> String {
	let mut base = String::with_capacity(raw.len().max(fallback.len()));
	for ch in raw.chars() {
		if ch.is_ascii_alphanumeric() || ch == '_' {
			base.push(ch);
		} else {
			base.push('_');
		}
	}
	let base = base.trim_matches('_');
	let mut candidate = if base.is_empty() {
		fallback.to_owned()
	} else if base.as_bytes()[0].is_ascii_digit() {
		format!("_{base}")
	} else {
		base.to_owned()
	};
	if used.insert(candidate.clone()) {
		return candidate;
	}
	for suffix in 2usize.. {
		let next = format!("{candidate}_{suffix}");
		if used.insert(next.clone()) {
			candidate = next;
			break;
		}
	}
	candidate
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

fn fmt_f32(v: f32) -> String {
	if !v.is_finite() || v.abs() < 1e-9 {
		"0".to_owned()
	} else {
		format!("{v}")
	}
}

fn fmt_timecode(tc: f32) -> String {
	let rounded = tc.round();
	if (tc - rounded).abs() <= 1e-3 {
		format!("{}", rounded as i64)
	} else {
		format!("{tc:.4}")
	}
}

fn fmt_vec3(v: Vec3) -> String {
	format!("({}, {}, {})", fmt_f32(v.x), fmt_f32(v.y), fmt_f32(v.z))
}

fn fmt_quat(q: Quat) -> String {
	let q = q.try_normalized().unwrap_or_else(Quat::identity);
	format!(
		"({}, {}, {}, {})",
		fmt_f32(q.w),
		fmt_f32(q.x),
		fmt_f32(q.y),
		fmt_f32(q.z)
	)
}

fn fmt_mat4(m: &Mat4) -> String {
	let r = |row: usize| {
		format!(
			"({}, {}, {}, {})",
			fmt_f32(m.m[row][0]),
			fmt_f32(m.m[row][1]),
			fmt_f32(m.m[row][2]),
			fmt_f32(m.m[row][3])
		)
	};
	format!("({}, {}, {}, {})", r(0), r(1), r(2), r(3))
}
