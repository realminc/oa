//! Skeleton forward-kinematics palette evaluation feeding the LBS
//! `skin_vertices` evaluator.

use std::f32::consts::FRAC_PI_2;

use oa::{
	Result,
	anim::skin_vertices,
	core::{Skeleton, SkinInfluence},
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
