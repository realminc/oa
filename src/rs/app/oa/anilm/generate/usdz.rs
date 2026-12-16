use std::{fmt::Write as _, io::Write as _, path::Path};

use crate::anilm::corpus::human_ml3d_recover_world_joints;
use oa::{
	Error, Result,
	anim::{AnimationClip, AnimationClipData, DenseSkeletalClip, Skeleton},
	vlm::{Mat4, Quat, Vec3},
};
use tempfile::NamedTempFile;
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

pub(in crate::anilm) const CMP_FPS: f32 = 20.0;
pub(in crate::anilm) const CMP_JOINT_COUNT: usize = 22;

// Direct structural port of oacpp/sdk/cpp/lib/rig/skHumanMl3d.inc.
pub(in crate::anilm) const CMP_JOINTS: [(&str, usize); CMP_JOINT_COUNT] = [
	("pelvis", 0),
	("left_hip", 0),
	("right_hip", 0),
	("spine1", 0),
	("left_knee", 1),
	("right_knee", 2),
	("spine2", 3),
	("left_ankle", 4),
	("right_ankle", 5),
	("spine3", 6),
	("left_foot", 7),
	("right_foot", 8),
	("neck", 9),
	("left_collar", 9),
	("right_collar", 9),
	("head", 12),
	("left_shoulder", 13),
	("right_shoulder", 14),
	("left_elbow", 16),
	("right_elbow", 17),
	("left_wrist", 18),
	("right_wrist", 19),
];

pub(super) fn write_cmp_clip(path: &Path, features: &[f32], frames: usize) -> Result<()> {
	let world = human_ml3d_recover_world_joints(features, frames, 263)?;
	let (world, _) = world.as_chunks::<3>();
	let world: Vec<_> = world.iter().map(|&[x, y, z]| Vec3 { x, y, z }).collect();
	let stage = cmp_stage(&world)?;

	let directory = path
		.parent()
		.filter(|parent| !parent.as_os_str().is_empty());
	let mut file = NamedTempFile::new_in(directory.unwrap_or_else(|| Path::new(".")))
		.map_err(|error| Error::io("create AniLM USDZ", error))?;
	let mut archive = ZipWriter::new(file.as_file_mut());
	// USDZ requires an uncompressed package and 64-byte-aligned member data.
	archive
		.start_file(
			"animation.usda",
			SimpleFileOptions::default()
				.compression_method(CompressionMethod::Stored)
				.with_alignment(64),
		)
		.map_err(|error| Error::io("start AniLM USDZ layer", error.into()))?;
	archive
		.write_all(stage.as_bytes())
		.map_err(|error| Error::io("write AniLM USDZ layer", error))?;
	archive
		.finish()
		.map_err(|error| Error::io("finish AniLM USDZ", error.into()))?;
	file
		.persist(path)
		.map_err(|error| Error::io("publish AniLM USDZ", error.error))?;
	Ok(())
}

/// Recovered world and parent-local joint translations for one CMP motion clip.
pub(crate) struct CmpMotionFrames {
	pub(crate) world_frames: Vec<[Vec3; CMP_JOINT_COUNT]>,
	pub(crate) local_frames: Vec<[Vec3; CMP_JOINT_COUNT]>,
}

/// Recover finite 22-joint world and parent-local translation frames from
/// denormalized `[frames, 263]` CMP motion features.
pub(crate) fn recover_cmp_frames(features: &[f32], frames: usize) -> Result<CmpMotionFrames> {
	if frames == 0 {
		return Err(Error::invalid_argument(
			"AniLM motion clip must contain at least one frame",
		));
	}
	let world = human_ml3d_recover_world_joints(features, frames, 263)?;
	let (world, rem) = world.as_chunks::<3>();
	if !rem.is_empty() || world.len() != frames * CMP_JOINT_COUNT {
		return Err(Error::data_loss(
			"AniLM recovered joint count does not match 22-joint CMP rig",
		));
	}
	let world: Vec<_> = world.iter().map(|&[x, y, z]| Vec3 { x, y, z }).collect();
	let (world_chunks, _) = world.as_chunks::<CMP_JOINT_COUNT>();
	let world_frames = world_chunks.to_vec();
	let mut local_frames = world_frames.clone();
	for (world_row, local_row) in world_frames.iter().zip(&mut local_frames) {
		for (joint, &(_, parent)) in CMP_JOINTS.iter().enumerate().skip(1) {
			local_row[joint] = world_row[joint] - world_row[parent];
		}
	}
	if world_frames
		.iter()
		.flatten()
		.chain(local_frames.iter().flatten())
		.any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
	{
		return Err(Error::data_loss(
			"AniLM motion contains non-finite joint translations",
		));
	}
	Ok(CmpMotionFrames {
		world_frames,
		local_frames,
	})
}

/// Build an OA [`Skeleton`] and [`AnimationClip`] directly from recovered CMP frames.
pub(crate) fn build_cmp_skeleton_and_clip(
	rig_name: &str,
	clip_name: &str,
	frames: &CmpMotionFrames,
) -> Result<(Skeleton, AnimationClip)> {
	let mut paths = Vec::with_capacity(CMP_JOINT_COUNT);
	paths.push(CMP_JOINTS[0].0.to_owned());
	for &(name, parent) in &CMP_JOINTS[1..] {
		paths.push(format!("{}/{name}", paths[parent]));
	}
	let bind_mats: Vec<Mat4> = frames.world_frames[0]
		.iter()
		.copied()
		.map(Mat4::translation)
		.collect();
	let rest_mats: Vec<Mat4> = frames.local_frames[0]
		.iter()
		.copied()
		.map(Mat4::translation)
		.collect();
	let (mut skeleton, old_to_new) =
		Skeleton::from_usd_paths(0, rig_name, &paths, Some(&bind_mats), Some(&rest_mats))?;
	let (ns, _) = oa::render::split_namespace(rig_name);
	if !ns.is_empty() {
		for j in 0..skeleton.joint_count() {
			let local = skeleton.joints()[j].name.clone();
			skeleton.set_joint_name(j, oa::render::join_namespace(ns, &local));
		}
	}
	let clip = build_dense_cmp_clip(clip_name, old_to_new, &frames.local_frames);
	Ok((skeleton, clip))
}

/// Build an [`AnimationClip`] targeting an existing compatible 22-joint CMP skeleton,
/// or return `None` if `skeleton` does not contain all 22 CMP joint names.
pub(crate) fn build_cmp_clip_for_skeleton(
	skeleton: &Skeleton,
	clip_name: &str,
	frames: &CmpMotionFrames,
) -> Option<AnimationClip> {
	let mut joint_indices = Vec::with_capacity(CMP_JOINT_COUNT);
	for &(name, _) in &CMP_JOINTS {
		let idx = skeleton
			.joints()
			.iter()
			.position(|j| oa::render::split_namespace(&j.name).1 == name)?;
		joint_indices.push(u32::try_from(idx).ok()?);
	}
	Some(build_dense_cmp_clip(
		clip_name,
		joint_indices,
		&frames.local_frames,
	))
}

fn build_dense_cmp_clip(
	clip_name: &str,
	joint_indices: Vec<u32>,
	local_frames: &[[Vec3; CMP_JOINT_COUNT]],
) -> AnimationClip {
	let frame_count = local_frames.len();
	let frame_step = 1.0 / CMP_FPS;
	let frame_times: Vec<f32> = (0..frame_count).map(|f| f as f32 * frame_step).collect();
	let mut translations = Vec::with_capacity(frame_count * CMP_JOINT_COUNT);
	for row in local_frames {
		translations.extend_from_slice(row);
	}
	let rotations = vec![Quat::identity(); CMP_JOINT_COUNT];
	let end_frame = frame_count.saturating_sub(1);
	AnimationClip {
		name: clip_name.to_owned(),
		frames_per_second: CMP_FPS,
		start_frame: 0,
		end_frame: end_frame as i32,
		duration_seconds: end_frame as f32 * frame_step,
		data: AnimationClipData::DenseSkeletal(DenseSkeletalClip {
			skeleton_index: 0,
			joint_indices,
			frame_times,
			translations,
			rotations,
			scales: Vec::new(),
			is_uniform: true,
			frame_step,
		}),
	}
}

// Mechanical single-clip adaptation of oacpp/sdk/cpp/lib/rig/skeleton.cpp
// (usdClipFromWorldJoints) and oacpp/sdk/cpp/lib/anim/usd.cpp (writeUsda).
// Keep joints in meters and declare metersPerUnit = 1. The donor uses cm.
fn cmp_stage(world: &[Vec3]) -> Result<String> {
	let mut paths = Vec::with_capacity(CMP_JOINTS.len());
	paths.push(CMP_JOINTS[0].0.to_owned());
	for &(name, parent) in &CMP_JOINTS[1..] {
		paths.push(format!("{}/{name}", paths[parent]));
	}
	let joints = format!("\"{}\"", paths.join("\", \""));
	let (world_frames, _) = world.as_chunks::<{ CMP_JOINTS.len() }>();
	let mut local_frames = world_frames.to_vec();
	for (world, local) in world_frames.iter().zip(&mut local_frames) {
		for (joint, &(_, parent)) in CMP_JOINTS.iter().enumerate().skip(1) {
			local[joint] = world[joint] - world[parent];
		}
	}
	if world
		.iter()
		.chain(local_frames.iter().flatten())
		.any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
	{
		return Err(Error::data_loss(
			"AniLM preview contains non-finite joint translations",
		));
	}
	let bind = world_frames[0]
		.iter()
		.copied()
		.map(translation_matrix)
		.collect::<Vec<_>>()
		.join(", ");
	let rest = local_frames[0]
		.iter()
		.copied()
		.map(translation_matrix)
		.collect::<Vec<_>>()
		.join(", ");
	let mut stage = format!(
		r#"#usda 1.0
(
    defaultPrim = "Rig"
    startTimeCode = 0
    endTimeCode = {}
    framesPerSecond = 20
    timeCodesPerSecond = 20
    metersPerUnit = 1
    upAxis = "Y"
)

def SkelRoot "Rig"
{{
    def Skeleton "Skeleton" (prepend apiSchemas = ["SkelBindingAPI"])
    {{
        uniform token[] joints = [{joints}]
        uniform matrix4d[] bindTransforms = [{bind}]
        uniform matrix4d[] restTransforms = [{rest}]
        rel skel:animationSource = </Rig/Animation>
    }}

    def SkelAnimation "Animation"
    {{
        uniform token[] joints = [{joints}]
        float3[] translations.timeSamples = {{
"#,
		local_frames.len() - 1
	);
	for (frame, row) in local_frames.iter().enumerate() {
		let translations = row
			.iter()
			.map(|Vec3 { x, y, z }| format!("({x}, {y}, {z})"))
			.collect::<Vec<_>>()
			.join(", ");
		writeln!(stage, "            {frame}: [{translations}],").expect("writing to String succeeds");
	}
	let rotations = ["(1, 0, 0, 0)"; CMP_JOINTS.len()].join(", ");
	let scales = ["(1, 1, 1)"; CMP_JOINTS.len()].join(", ");
	writeln!(
		stage,
		"        }}\n        quatf[] rotations = [{rotations}]\n        half3[] scales = [{scales}]\n    }}\n}}"
	)
	.expect("writing to String succeeds");
	Ok(stage)
}

fn translation_matrix(Vec3 { x, y, z }: Vec3) -> String {
	format!("((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), ({x}, {y}, {z}, 1))")
}
