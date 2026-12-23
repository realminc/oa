use oa::{
	core::{Joint, JointDegreesOfFreedom, JointRotationLimits},
	vlm::{AffineDecomposition, Mat4, Quat, RotationOrder, Vec3},
};

fn expect_vec3_near(actual: Vec3, expected: Vec3, tolerance: f32) {
	assert!(
		(actual.x - expected.x).abs() <= tolerance
			&& (actual.y - expected.y).abs() <= tolerance
			&& (actual.z - expected.z).abs() <= tolerance,
		"expected {expected:?}, got {actual:?}"
	);
}

fn expect_mat4_near(actual: Mat4, expected: Mat4, tolerance: f32) {
	for row in 0..4 {
		for column in 0..4 {
			assert!(
				(actual.m[row][column] - expected.m[row][column]).abs() <= tolerance,
				"mismatch at [{row}][{column}]: expected {expected:?}, got {actual:?}"
			);
		}
	}
}

fn radians(degrees: f32) -> f32 {
	oa::vlm::radians(degrees)
}

// ---- Joint ---------------------------------------------------------------

#[test]
fn joint_member_and_function_set_operate_on_one_locked_value() {
	let mut joint = Joint::new();
	joint.transform_mut().set_position(Vec3 {
		x: 2.0,
		y: 3.0,
		z: 4.0,
	});
	joint
		.set_orientation(
			Quat::try_from_axis_angle(
				Vec3 {
					x: 0.0,
					y: 1.0,
					z: 0.0,
				},
				radians(25.0),
			)
			.expect("axis angle"),
		)
		.expect("set orientation");
	joint
		.set_scale_orientation(
			Quat::try_from_axis_angle(
				Vec3 {
					x: 1.0,
					y: 0.0,
					z: 0.0,
				},
				radians(15.0),
			)
			.expect("axis angle"),
		)
		.expect("set scale orientation");
	joint.set_rotation_order(RotationOrder::Zyx);
	joint
		.set_preferred_angles(Vec3 {
			x: 10.0,
			y: 20.0,
			z: 30.0,
		})
		.expect("preferred angles");
	joint
		.set_stiffness(Vec3 {
			x: 0.1,
			y: 0.2,
			z: 0.3,
		})
		.expect("stiffness");

	assert!(joint.validate().is_ok());
	assert_eq!(joint.rotation_order(), RotationOrder::Zyx);
	expect_vec3_near(
		joint.preferred_angles(),
		Vec3 {
			x: 10.0,
			y: 20.0,
			z: 30.0,
		},
		1.0e-4,
	);
	expect_vec3_near(
		joint.stiffness(),
		Vec3 {
			x: 0.1,
			y: 0.2,
			z: 0.3,
		},
		1.0e-4,
	);
}

#[test]
fn joint_matrix_matches_maya_joint_factor_order() {
	let mut joint = Joint::new();
	joint.transform_mut().set_position(Vec3 {
		x: 7.0,
		y: -3.0,
		z: 2.0,
	});
	joint.transform_mut().set_scale(Vec3 {
		x: 2.0,
		y: 3.0,
		z: 4.0,
	});
	joint.transform_mut().set_shear(Vec3 {
		x: 0.1,
		y: -0.2,
		z: 0.3,
	});
	joint
		.set_scale_orientation(
			Quat::try_from_axis_angle(
				Vec3 {
					x: 1.0,
					y: 0.0,
					z: 0.0,
				},
				radians(13.0),
			)
			.expect("axis angle"),
		)
		.expect("set scale orientation");
	joint.transform_mut().set_rotation(
		Quat::try_from_axis_angle(
			Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0,
			},
			radians(29.0),
		)
		.expect("axis angle"),
	);
	joint
		.set_orientation(
			Quat::try_from_axis_angle(
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: 1.0,
				},
				radians(-37.0),
			)
			.expect("axis angle"),
		)
		.expect("set orientation");

	let scale_and_shear = AffineDecomposition {
		scale: joint.transform().scale(),
		shear: joint.transform().shear(),
		..AffineDecomposition::default()
	};
	let parent_scale = Vec3 {
		x: 5.0,
		y: 2.0,
		z: 0.5,
	};
	let expected = Mat4::compose_affine(scale_and_shear).expect("compose")
		* Mat4::try_from_quaternion(joint.scale_orientation()).expect("quat")
		* Mat4::try_from_quaternion(joint.transform().rotation()).expect("quat")
		* Mat4::try_from_quaternion(joint.orientation()).expect("quat")
		* Mat4::scaling(Vec3 {
			x: 0.2,
			y: 0.5,
			z: 2.0,
		}) * Mat4::translation(joint.transform().position());
	expect_mat4_near(
		joint.matrix(parent_scale).expect("matrix"),
		expected,
		2.0e-5,
	);
	expect_mat4_near(
		Mat4::try_from_quaternion(joint.oriented_rotation()).expect("quat"),
		Mat4::try_from_quaternion(joint.transform().rotation()).expect("quat")
			* Mat4::try_from_quaternion(joint.orientation()).expect("quat"),
		2.0e-5,
	);
}

#[test]
fn joint_segment_scale_compensation_can_be_disabled() {
	let mut joint = Joint::new();
	joint.transform_mut().set_scale(Vec3 {
		x: 2.0,
		y: 3.0,
		z: 4.0,
	});
	let parent_scale = Vec3 {
		x: 5.0,
		y: 6.0,
		z: 7.0,
	};
	let compensated = joint.matrix(parent_scale).expect("matrix");
	joint.set_segment_scale_compensate(false);
	let uncompensated = joint.matrix(parent_scale).expect("matrix");

	assert_ne!(compensated, uncompensated);
	expect_mat4_near(
		uncompensated,
		Mat4::scaling(Vec3 {
			x: 2.0,
			y: 3.0,
			z: 4.0,
		}),
		1.0e-4,
	);
}

#[test]
fn joint_orientation_and_limits_match_authoring_semantics() {
	let mut joint = Joint::new();
	joint
		.set_orientation(
			Quat::try_from_euler_degrees(
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: 90.0,
				},
				RotationOrder::Xyz,
			)
			.expect("euler"),
		)
		.expect("set orientation");
	joint.transform_mut().set_rotation(
		Quat::try_from_euler_degrees(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 90.0,
			},
			RotationOrder::Xyz,
		)
		.expect("euler"),
	);
	expect_vec3_near(
		joint
			.oriented_rotation()
			.try_rotate(Vec3 {
				x: 1.0,
				y: 0.0,
				z: 0.0,
			})
			.expect("rotate"),
		Vec3 {
			x: -1.0,
			y: 0.0,
			z: 0.0,
		},
		1.0e-4,
	);

	let limits = JointRotationLimits {
		minimum_degrees: Vec3 {
			x: -10.0,
			y: -20.0,
			z: -30.0,
		},
		maximum_degrees: Vec3 {
			x: 10.0,
			y: 20.0,
			z: 30.0,
		},
		minimum_enabled: JointDegreesOfFreedom {
			x: true,
			y: false,
			z: true,
		},
		maximum_enabled: JointDegreesOfFreedom {
			x: true,
			y: true,
			z: false,
		},
	};
	joint.set_rotation_limits(limits).expect("limits");
	expect_vec3_near(
		joint
			.clamp_rotation_degrees(Vec3 {
				x: -50.0,
				y: 50.0,
				z: 50.0,
			})
			.expect("clamp"),
		Vec3 {
			x: -10.0,
			y: 20.0,
			z: 50.0,
		},
		1.0e-4,
	);
}

#[test]
fn joint_rejects_invalid_authoring_state() {
	let mut joint = Joint::new();
	assert!(
		joint
			.set_orientation(Quat {
				x: 0.0,
				y: 0.0,
				z: 0.0,
				w: 0.0,
			})
			.is_err()
	);
	assert!(
		joint
			.set_stiffness(Vec3 {
				x: -1.0,
				y: 0.0,
				z: 0.0,
			})
			.is_err()
	);

	let limits = JointRotationLimits {
		minimum_degrees: Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0,
		},
		maximum_degrees: Vec3 {
			x: -1.0,
			y: 0.0,
			z: 0.0,
		},
		minimum_enabled: JointDegreesOfFreedom {
			x: true,
			y: false,
			z: false,
		},
		maximum_enabled: JointDegreesOfFreedom {
			x: true,
			y: false,
			z: false,
		},
	};
	assert!(joint.set_rotation_limits(limits).is_err());
	assert!(
		joint
			.matrix(Vec3 {
				x: 0.0,
				y: 1.0,
				z: 1.0,
			})
			.is_err()
	);
}
