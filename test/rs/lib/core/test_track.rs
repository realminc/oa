//! Skeletal and node-track clip sampling contracts.

use std::f32::consts::FRAC_PI_2;

use oa::{
	Result,
	core::{
		AnimInterpolation, AnimWrapMode, AnimationClip, AnimationClipData, ClipEvalCursor,
		DenseSkeletalClip, TrackSamples, Transform, TransformTrack,
	},
	vlm::{Quat, Vec3},
};

const fn v3(x: f32, y: f32, z: f32) -> Vec3 {
	Vec3 { x, y, z }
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

	let mut pose = vec![Transform::new()];
	let mut cursor = ClipEvalCursor::new();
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
