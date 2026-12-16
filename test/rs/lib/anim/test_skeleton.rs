//! Skeletal hierarchy, dense/sparse clip sampling, 4-bone linear-blend skinning,
//! and Maya-style playback transport contracts.

use std::f32::consts::FRAC_PI_2;

use oa::{
	Result,
	anim::{
		AnimInterpolation, AnimWrapMode, AnimationClip, AnimationClipData, ClipEvalCursor,
		DenseSkeletalClip, Joint, PlaybackLoopMode, PlaybackState, Skeleton, SkeletonJoint,
		SkinInfluence, TrackSamples, TransformTrack, skin_vertices,
	},
	core::Transform,
	vlm::{Mat4, Quat, Vec3, Vec4},
};

const fn v3(x: f32, y: f32, z: f32) -> Vec3 {
	Vec3 { x, y, z }
}

const fn v4(x: f32, y: f32, z: f32, w: f32) -> Vec4 {
	Vec4 { x, y, z, w }
}

fn quat_axis_angle(axis: Vec3, radians: f32) -> Quat {
	let half = radians * 0.5;
	let s = half.sin();
	Quat {
		x: axis.x * s,
		y: axis.y * s,
		z: axis.z * s,
		w: half.cos(),
	}
}

fn approx_vec3(a: Vec3, b: Vec3, eps: f32) {
	assert!(
		(a.x - b.x).abs() <= eps && (a.y - b.y).abs() <= eps && (a.z - b.z).abs() <= eps,
		"vec3 mismatch: got {a:?}, expected {b:?} (eps={eps})"
	);
}

#[test]
fn skeleton_topological_sort_levels_and_cycle_rejection() -> Result<()> {
	// Intentionally supply joints out of topological order:
	// 0: hand (parent=2 forearm)
	// 1: root (parent=None)
	// 2: forearm (parent=3 upper_arm)
	// 3: upper_arm (parent=1 root)
	let make_joint = |name: &str, path: &str, parent: Option<u32>, y: f32| {
		let mut rest = Transform::default();
		rest.set_position(v3(0.0, y, 0.0));
		SkeletonJoint {
			name: name.to_string(),
			path: path.to_string(),
			parent,
			depth: 0,
			joint: Joint::default(),
			rest_transform: rest,
			bind_transform: Mat4::identity(),
			inverse_bind_matrix: Mat4::identity(),
			bone_length: y,
		}
	};

	let input = vec![
		make_joint("hand", "root/upper_arm/forearm/hand", Some(2), 0.5),
		make_joint("root", "root", None, 0.0),
		make_joint("forearm", "root/upper_arm/forearm", Some(3), 1.0),
		make_joint("upper_arm", "root/upper_arm", Some(1), 1.0),
	];

	let (skel, old_to_new) = Skeleton::new(1, "Arm", input)?;
	assert_eq!(skel.joint_count(), 4);
	assert_eq!(skel.bone_edges().len(), 3);
	assert_eq!(skel.level_offsets(), &[0, 1, 2, 3, 4]);

	// Verify strict parent < child invariant in sorted order.
	for (i, j) in skel.joints().iter().enumerate() {
		if let Some(p) = j.parent {
			assert!((p as usize) < i, "parent {p} must precede child {i}");
		}
	}
	assert_eq!(skel.joints()[old_to_new[1] as usize].name, "root");
	assert_eq!(skel.joints()[old_to_new[0] as usize].name, "hand");
	assert_eq!(skel.find_joint("forearm"), Some(old_to_new[2]));
	assert_eq!(
		skel.find_joint("root/upper_arm/forearm/hand"),
		Some(old_to_new[0])
	);

	// Cycle rejection: A -> B -> A
	let cyclic = vec![
		make_joint("a", "a", Some(1), 1.0),
		make_joint("b", "b", Some(0), 1.0),
	];
	assert!(Skeleton::new(2, "Cyclic", cyclic).is_err());

	// Empty skeleton rejection
	assert!(Skeleton::new(3, "Empty", Vec::new()).is_err());
	Ok(())
}

#[test]
fn skeleton_from_usd_paths_fk_and_skinning_palette() -> Result<()> {
	let paths = vec![
		"root".to_string(),
		"root/spine".to_string(),
		"root/spine/head".to_string(),
	];
	let bind_mats = vec![
		Mat4::translation(v3(0.0, 0.0, 0.0)),
		Mat4::translation(v3(0.0, 1.0, 0.0)),
		Mat4::translation(v3(0.0, 2.0, 0.0)),
	];
	let rest_mats = vec![
		Mat4::translation(v3(0.0, 0.0, 0.0)),
		Mat4::translation(v3(0.0, 1.0, 0.0)),
		Mat4::translation(v3(0.0, 1.0, 0.0)),
	];

	let (skel, _) =
		Skeleton::from_usd_paths(10, "Chain", &paths, Some(&bind_mats), Some(&rest_mats))?;
	assert_eq!(skel.joint_count(), 3);
	assert_eq!(skel.joints()[0].parent, None);
	assert_eq!(skel.joints()[1].parent, Some(0));
	assert_eq!(skel.joints()[2].parent, Some(1));

	// Rotate spine +90 degrees around Z so head (local +Y = 1) moves to (-1, 1, 0).
	let mut locals = Vec::new();
	skel.fill_rest_local_transforms(&mut locals);
	locals[1].set_rotation(quat_axis_angle(v3(0.0, 0.0, 1.0), FRAC_PI_2));

	let mut worlds = Vec::new();
	skel.compute_world_transforms(&locals, Mat4::identity(), &mut worlds);
	let head_pos = v3(worlds[2].m[3][0], worlds[2].m[3][1], worlds[2].m[3][2]);
	approx_vec3(head_pos, v3(-1.0, 1.0, 0.0), 1e-5);

	// Skinning palette: head vertex originally at bind (0, 2, 0) should land at (-1, 1, 0).
	let mut palette = Vec::new();
	skel.compute_skinning_palette(&worlds, Mat4::identity(), Mat4::identity(), &mut palette);
	let mut out_p = [Vec3::default()];
	let mut out_n = [Vec3::default()];
	skin_vertices(
		&[v3(0.0, 2.0, 0.0)],
		&[v3(0.0, 1.0, 0.0)],
		None,
		&[SkinInfluence::normalized(
			[2, 0, 0, 0],
			[1.0, 0.0, 0.0, 0.0],
		)],
		&palette,
		&mut out_p,
		&mut out_n,
		None,
	);
	approx_vec3(out_p[0], v3(-1.0, 1.0, 0.0), 1e-5);
	approx_vec3(out_n[0], v3(-1.0, 0.0, 0.0), 1e-5);
	Ok(())
}

#[test]
fn skin_vertices_analytical_four_bone_lbs_with_normals_and_tangents() {
	// Joint 0: translate (+2, 0, 0)
	// Joint 1: rotate +90 deg around Z then translate (0, +4, 0)
	let m0 = Mat4::translation(v3(2.0, 0.0, 0.0));
	let m1 = Mat4::try_from_quaternion(quat_axis_angle(v3(0.0, 0.0, 1.0), FRAC_PI_2)).unwrap()
		* Mat4::translation(v3(0.0, 4.0, 0.0));
	let palette = [m0, m1];

	let bind_p = [v3(1.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), v3(1.0, 0.0, 0.0)];
	let bind_n = [v3(1.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), v3(1.0, 0.0, 0.0)];
	let bind_t = [
		v4(0.0, 1.0, 0.0, -1.0),
		v4(0.0, 1.0, 0.0, 1.0),
		v4(0.0, 1.0, 0.0, -1.0),
	];
	let influences = [
		SkinInfluence::normalized([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
		SkinInfluence::normalized([1, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
		// Unnormalized 2.0 + 2.0 -> 0.5 / 0.5 blend
		SkinInfluence::normalized([0, 1, 0, 0], [2.0, 2.0, 0.0, 0.0]),
	];

	let mut out_p = [Vec3::default(); 3];
	let mut out_n = [Vec3::default(); 3];
	let mut out_t = [Vec4::default(); 3];
	skin_vertices(
		&bind_p,
		&bind_n,
		Some(&bind_t),
		&influences,
		&palette,
		&mut out_p,
		&mut out_n,
		Some(&mut out_t),
	);

	// Joint 0: (1,0,0) -> (3,0,0), normal (1,0,0), tangent (0,1,0,-1)
	approx_vec3(out_p[0], v3(3.0, 0.0, 0.0), 1e-5);
	approx_vec3(out_n[0], v3(1.0, 0.0, 0.0), 1e-5);
	assert!((out_t[0].w - (-1.0)).abs() < 1e-5);

	// Joint 1: (1,0,0) rotated +90 Z -> (0,1,0) + (0,4,0) = (0,5,0)
	approx_vec3(out_p[1], v3(0.0, 5.0, 0.0), 1e-5);
	approx_vec3(out_n[1], v3(0.0, 1.0, 0.0), 1e-5);
	approx_vec3(
		v3(out_t[1].x, out_t[1].y, out_t[1].z),
		v3(-1.0, 0.0, 0.0),
		1e-5,
	);
	assert!((out_t[1].w - 1.0).abs() < 1e-5);

	// 50/50 blend: average of (3,0,0) and (0,5,0) = (1.5, 2.5, 0)
	approx_vec3(out_p[2], v3(1.5, 2.5, 0.0), 1e-5);
	let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
	approx_vec3(out_n[2], v3(inv_sqrt2, inv_sqrt2, 0.0), 1e-5);
	assert!((out_t[2].w - (-1.0)).abs() < 1e-5);
}

#[test]
fn animation_clip_dense_and_sparse_sampling_and_antipodal_slerp() -> Result<()> {
	// 1. Dense uniform clip with antipodal quaternion sign flip (q and -q represent same rotation).
	let q0 = Quat::identity();
	let q1_raw = quat_axis_angle(v3(0.0, 1.0, 0.0), FRAC_PI_2);
	let q1_neg = Quat {
		x: -q1_raw.x,
		y: -q1_raw.y,
		z: -q1_raw.z,
		w: -q1_raw.w,
	};
	let dense = DenseSkeletalClip {
		skeleton_index: 0,
		joint_indices: vec![0],
		frame_times: vec![0.0, 1.0],
		translations: vec![v3(0.0, 0.0, 0.0), v3(10.0, 0.0, 0.0)],
		rotations: vec![q0, q1_neg],
		scales: vec![v3(1.0, 1.0, 1.0), v3(2.0, 2.0, 2.0)],
		is_uniform: true,
		frame_step: 1.0,
	};
	let clip = AnimationClip {
		name: "Dense".to_string(),
		duration_seconds: 1.0,
		frames_per_second: 30.0,
		start_frame: 0,
		end_frame: 30,
		data: AnimationClipData::DenseSkeletal(dense),
	};

	let mut pose = vec![Transform::default()];
	let mut cursor = ClipEvalCursor::default();
	clip.sample_into(0.5, AnimWrapMode::Loop, &mut cursor, &mut pose);
	approx_vec3(pose[0].position(), v3(5.0, 0.0, 0.0), 1e-5);
	approx_vec3(pose[0].scale(), v3(1.5, 1.5, 1.5), 1e-5);
	// Shortest-arc midpoint between 0 and 90 deg around Y is 45 deg (not 225 deg!).
	let expected_q = quat_axis_angle(v3(0.0, 1.0, 0.0), FRAC_PI_2 * 0.5);
	let rot = pose[0].rotation();
	let dot =
		(rot.x * expected_q.x + rot.y * expected_q.y + rot.z * expected_q.z + rot.w * expected_q.w)
			.abs();
	assert!(dot > 0.9999, "antipodal slerp took long arc: dot={dot}");

	// 2. Sparse multi-channel clip testing Step + CubicSpline.
	let step_track = TransformTrack {
		target_index: 0,
		translation: Some(TrackSamples {
			times: vec![0.0, 1.0],
			values: vec![v3(1.0, 0.0, 0.0), v3(5.0, 0.0, 0.0)],
			interpolation: AnimInterpolation::Step,
		}),
		rotation: None,
		scale: Some(TrackSamples {
			times: vec![0.0, 1.0],
			// CubicSpline: [in_t, val, out_t] per keyframe. Zero tangents => smoothstep(0.5) = 0.5.
			values: vec![
				v3(0.0, 0.0, 0.0),
				v3(1.0, 1.0, 1.0),
				v3(0.0, 0.0, 0.0),
				v3(0.0, 0.0, 0.0),
				v3(3.0, 3.0, 3.0),
				v3(0.0, 0.0, 0.0),
			],
			interpolation: AnimInterpolation::CubicSpline,
		}),
	};
	step_track.translation.as_ref().unwrap().validate()?;
	step_track.scale.as_ref().unwrap().validate()?;
	let sparse_clip = AnimationClip {
		name: "Sparse".to_string(),
		duration_seconds: 1.0,
		frames_per_second: 24.0,
		start_frame: 0,
		end_frame: 24,
		data: AnimationClipData::NodeTracks(vec![step_track]),
	};
	assert_eq!(sparse_clip.keyframe_frames(), vec![0, 24]);

	cursor.reset();
	sparse_clip.sample_into(0.5, AnimWrapMode::Clamp, &mut cursor, &mut pose);
	// Step holds key 0 until t >= 1.0.
	approx_vec3(pose[0].position(), v3(1.0, 0.0, 0.0), 1e-5);
	// Smoothstep midpoint between 1 and 3 is 2.
	approx_vec3(pose[0].scale(), v3(2.0, 2.0, 2.0), 1e-5);
	Ok(())
}

#[test]
fn playback_state_maya_dual_range_loop_once_pingpong_and_snap() {
	let mut pb = PlaybackState::default();
	pb.set_anim_start(10);
	pb.set_anim_end(100);
	pb.set_playback_range(20, 40);
	pb.set_fps(20.0);
	pb.set_frame(20.0);
	assert_eq!(pb.anim_start(), 10);
	assert_eq!(pb.anim_end(), 100);
	assert_eq!(pb.playback_start(), 20);
	assert_eq!(pb.playback_end(), 40);

	// Loop wrap: advance 25 frames (25 steps of 0.05s @ 20fps = 1.25s) from 20 -> wraps to 25.
	pb.set_playing(true);
	pb.set_loop_mode(PlaybackLoopMode::Loop);
	for _ in 0..25 {
		assert!(pb.step(0.05));
	}
	assert!((pb.current_frame_f64() - 25.0).abs() < 1e-4);

	// Once mode: stops and clamps at playback_end.
	pb.set_loop_mode(PlaybackLoopMode::Once);
	pb.set_frame(38.0);
	pb.set_playing(true);
	for _ in 0..5 {
		pb.step(0.05);
	}
	assert_eq!(pb.current_frame(), 40);
	assert!(!pb.is_playing());

	// PingPong mode: bounces back cleanly inside playback_start..=playback_end.
	pb.set_loop_mode(PlaybackLoopMode::PingPong);
	pb.set_frame(38.0);
	pb.set_playing(true);
	for _ in 0..5 {
		assert!(pb.step(0.05)); // +5 frames -> 43 -> bounces to 37
	}
	assert!((pb.current_frame_f64() - 37.0).abs() < 1e-4);

	// Snap vs smooth evaluation time.
	pb.set_frame(20.6);
	pb.set_snap_to_frames(false);
	let smooth_t = pb.evaluation_time_seconds();
	pb.set_snap_to_frames(true);
	let snapped_t = pb.evaluation_time_seconds();
	assert!((smooth_t - 20.6 / 20.0).abs() < 1e-5);
	assert!((snapped_t - 21.0 / 20.0).abs() < 1e-5);

	// Reset playback range restores full animation extent.
	pb.reset_playback_range();
	assert_eq!(pb.playback_start(), 10);
	assert_eq!(pb.playback_end(), 100);
}
