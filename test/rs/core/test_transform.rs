use oa::{
	core::transform::{Transform, quaternion_from_six_d, quaternion_to_six_d},
	vlm::{Quat, RotationOrder, Vec3},
};

fn assert_vec3_near(actual: Vec3, expected: Vec3, eps: f32) {
	assert!(
		(actual.x - expected.x).abs() <= eps
			&& (actual.y - expected.y).abs() <= eps
			&& (actual.z - expected.z).abs() <= eps,
		"expected {expected:?}, got {actual:?}"
	);
}

#[test]
fn look_at_orients_negative_z_toward_target() {
	let world_up = Vec3 {
		x: 0.0,
		y: 1.0,
		z: 0.0,
	};
	for (eye, target) in [
		(
			Vec3 {
				x: 16.0,
				y: 12.0,
				z: 16.0,
			},
			Vec3 {
				x: 0.0,
				y: 2.0,
				z: 0.0,
			},
		),
		(
			Vec3 {
				x: -10.0,
				y: 4.0,
				z: -12.0,
			},
			Vec3 {
				x: 1.0,
				y: 0.0,
				z: 2.0,
			},
		),
		(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: -5.0,
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 0.0,
			},
		),
		(
			Vec3 {
				x: 5.0,
				y: 0.0,
				z: 0.0,
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 0.0,
			},
		),
	] {
		let mut transform = Transform::default();
		transform.set_position(eye);
		transform.look_at(target, world_up);
		let expected_forward = (target - eye).try_normalized().expect("non-zero direction");
		assert_vec3_near(transform.forward(), expected_forward, 1.0e-5);
		assert!(transform.up().dot(world_up) > 0.0);
	}
}

#[test]
fn six_d_rotation_round_trips_basis_vectors() {
	for degrees in [
		Vec3 {
			x: 35.0,
			y: -70.0,
			z: 20.0,
		},
		Vec3 {
			x: 140.0,
			y: 15.0,
			z: -25.0,
		},
		Vec3 {
			x: -10.0,
			y: 165.0,
			z: 45.0,
		},
		Vec3 {
			x: 20.0,
			y: 10.0,
			z: 170.0,
		},
	] {
		let q = Quat::try_from_euler_degrees(degrees, RotationOrder::Xyz).expect("valid euler");
		let recovered = quaternion_from_six_d(quaternion_to_six_d(q));
		for axis in [
			Vec3 {
				x: 1.0,
				y: 0.0,
				z: 0.0,
			},
			Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0,
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 1.0,
			},
		] {
			assert_vec3_near(
				recovered.try_rotate(axis).expect("rotate"),
				q.try_rotate(axis).expect("rotate"),
				1.0e-5,
			);
		}
	}
}
