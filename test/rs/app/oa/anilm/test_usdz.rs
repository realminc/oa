use std::{fs, io::Cursor};

use oa::{core::AnimWrapMode, render::load_usd};
use zip::{CompressionMethod, ZipArchive};

use super::usdz::{
	build_cmp_clip_for_skeleton, build_cmp_skeleton_and_clip, recover_cmp_frames, write_cmp_clip,
};

#[test]
fn cmp_direct_skeleton_and_clip_builder_matches_usdz_contract()
-> Result<(), Box<dyn std::error::Error>> {
	let mut features = [0.0; 2 * 263];
	features[1] = 1.0;
	features[3] = 1.0;
	features[11] = 2.0;
	features[263 + 3] = 1.0;
	features[263 + 11] = 2.0;

	let recovered = recover_cmp_frames(&features, 2)?;
	let (skeleton, clip) = build_cmp_skeleton_and_clip("AniLM_Rig", "AniLM: punch", &recovered)?;
	assert_eq!(skeleton.joint_count(), 22);
	assert_eq!(clip.frames_per_second, 20.0);
	assert_eq!(clip.end_frame, 1);

	let remapped = build_cmp_clip_for_skeleton(&skeleton, "AniLM: kick", &recovered)
		.expect("CMP skeleton must match itself");
	assert_eq!(remapped.name, "AniLM: kick");
	assert_eq!(remapped.end_frame, 1);
	Ok(())
}

#[test]
fn cmp_usdz_round_trips_animated_skeleton() -> Result<(), Box<dyn std::error::Error>> {
	let directory = tempfile::tempdir()?;
	let output = directory.path().join("preview.usdz");
	let mut features = [0.0; 2 * 263];
	// Frame zero moves the next root one meter in X. Spine1 is at a fixed
	// height of two meters in the canonical root-invariant coordinates.
	features[1] = 1.0;
	features[3] = 1.0;
	features[11] = 2.0;
	features[263 + 3] = 1.0;
	features[263 + 11] = 2.0;
	write_cmp_clip(&output, &features, 2)?;
	let mut zip = ZipArchive::new(Cursor::new(fs::read(&output)?))?;
	assert_eq!(zip.len(), 1);
	let layer = zip.by_index(0)?;
	assert_eq!(layer.name(), "animation.usda");
	assert_eq!(layer.compression(), CompressionMethod::Stored);
	assert_eq!(layer.data_start() % 64, 0);

	let mut asset = load_usd(&output)?;
	assert_eq!(asset.animation().skeletons[0].skeleton.joint_count(), 22);
	assert_eq!(asset.animation().clips.len(), 1);
	assert_eq!(asset.animation().clips[0].frames_per_second, 20.0);
	assert_eq!(asset.animation().clips[0].end_frame, 1);
	for (time, expected_x) in [(0.0, 0.0), (0.05, 1.0)] {
		asset.evaluate_animation(0, time, AnimWrapMode::Clamp);
		let spine = asset.animation().skeleton_world_matrices(0)[3].translation_part();
		assert!((spine.x - expected_x).abs() < 1e-5);
		assert!((spine.y - 2.0).abs() < 1e-5);
	}
	assert!(write_cmp_clip(&output, &[], 2).is_err());
	assert_eq!(load_usd(&output)?.animation().clips.len(), 1);
	Ok(())
}
