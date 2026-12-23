use oa::vlm::{
	AffineDecomposition, DualQuat, Mat3, Mat4, Mat4d, Quat, Quatd, Ray, RotationOrder, Vec2, Vec3,
	Vec3d, Vec4, Viewport, cartesian_to_spherical, catmull_rom, cubic, hermite,
	spherical_to_cartesian,
};

fn close(a: f32, b: f32) -> bool {
	(a - b).abs() <= 1.0e-5_f32.max(1.0e-5 * a.abs().max(b.abs()))
}

fn vec3_close(a: Vec3, b: Vec3) -> bool {
	close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z)
}

macro_rules! matrix_product_contract {
	($name:ident, $matrix:ident, $scalar:ty, $size:expr) => {
		#[test]
		fn $name() {
			// An independent row/column dot-product oracle preserves IEEE
			// accumulation order. NaN payload propagation is not an API promise.
			let check = |left: $matrix<$scalar>, right: $matrix<$scalar>| {
				let actual = left * right;
				for row in 0..$size {
					for column in 0..$size {
						let mut expected: $scalar = 0.0;
						for inner in 0..$size {
							expected += left.m[row][inner] * right.m[inner][column];
						}
						let value = actual.m[row][column];
						if expected.is_nan() {
							assert!(value.is_nan());
						} else {
							assert_eq!(value.to_bits(), expected.to_bits());
						}
					}
				}
				let mut assigned = left;
				assigned *= right;
				for (value, expected) in assigned.m.iter().flatten().zip(actual.m.iter().flatten()) {
					assert!(value.is_nan() && expected.is_nan() || value.to_bits() == expected.to_bits());
				}
			};
			let mut seed = 0x1234_5678_u32;
			let mut next = || {
				seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
				(seed >> 16) as $scalar / 2048.0 - 16.0
			};
			for _ in 0..128 {
				let left = $matrix {
					m: std::array::from_fn(|_| std::array::from_fn(|_| next())),
				};
				let right = $matrix {
					m: std::array::from_fn(|_| std::array::from_fn(|_| next())),
				};
				check(left, right);
			}
			for special in [
				0.0,
				-0.0,
				<$scalar>::from_bits(1),
				<$scalar>::MIN_POSITIVE,
				<$scalar>::MAX,
				-<$scalar>::MAX,
				<$scalar>::INFINITY,
				<$scalar>::NEG_INFINITY,
				<$scalar>::NAN,
			] {
				for index in 0..($size * $size) {
					let mut left = $matrix::identity();
					left.m[index / $size][index % $size] = special;
					check(
						left,
						$matrix {
							m: [[-0.5; $size]; $size],
						},
					);
					check(
						$matrix {
							m: [[2.0; $size]; $size],
						},
						left,
					);
				}
			}
		}
	};
}

matrix_product_contract!(mat3_product_f32_preserves_accumulation, Mat3, f32, 3);
matrix_product_contract!(mat3_product_f64_preserves_accumulation, Mat3, f64, 3);
matrix_product_contract!(mat4_product_f32_preserves_accumulation, Mat4, f32, 4);
matrix_product_contract!(mat4_product_f64_preserves_accumulation, Mat4, f64, 4);

macro_rules! normalization_contract {
	($test:ident, $value:ident, $scalar:ty, $norm:ident, $length:expr, {$($field:ident: $component:expr),+}) => {
		#[test]
		fn $test() {
			for scale in [
				<$scalar>::from_bits(1), <$scalar>::MIN_POSITIVE / 8.0,
				0.125, 1.0, -1.0, <$scalar>::MAX / 32.0,
			] {
				let input = $value { $($field: ($component as $scalar) * scale),+ };
				let unit = input.try_normalized().expect("finite nonzero normalization");
				let sign = if scale < 0.0 { -1.0 } else { 1.0 };
				$(assert!((unit.$field - sign * ($component as $scalar) / ($length as $scalar)).abs() <= 16.0 * <$scalar>::EPSILON);)+
				assert!((unit.$norm() - 1.0).abs() <= 16.0 * <$scalar>::EPSILON);
				let expected = scale.abs() * ($length as $scalar);
				assert!((input.$norm() - expected).abs() <= (expected * 16.0 * <$scalar>::EPSILON).max(<$scalar>::from_bits(1)));
			}
			let zero = $value { $($field: 0.0 as $scalar),+ };
			assert!(zero.try_normalized().is_none());
			assert_eq!(zero.$norm(), 0.0);
			for bad in [<$scalar>::NAN, <$scalar>::INFINITY, <$scalar>::NEG_INFINITY] {
				let input = $value { $($field: bad),+ };
				assert!(input.try_normalized().is_none());
				assert!(!input.$norm().is_finite());
			}
		}
	};
}

normalization_contract!(vec2_normalization_extremes_f32, Vec2, f32, length, 5.0, {x: 3.0, y: 4.0});
normalization_contract!(vec2_normalization_extremes_f64, Vec2, f64, length, 5.0, {x: 3.0, y: 4.0});
normalization_contract!(vec3_normalization_extremes_f32, Vec3, f32, length, 13.0, {x: 3.0, y: 4.0, z: 12.0});
normalization_contract!(vec3_normalization_extremes_f64, Vec3, f64, length, 13.0, {x: 3.0, y: 4.0, z: 12.0});
normalization_contract!(vec4_normalization_extremes_f32, Vec4, f32, length, 13.0, {x: 3.0, y: 4.0, z: 12.0, w: 0.0});
normalization_contract!(vec4_normalization_extremes_f64, Vec4, f64, length, 13.0, {x: 3.0, y: 4.0, z: 12.0, w: 0.0});
normalization_contract!(quaternion_normalization_extremes_f32, Quat, f32, norm, 13.0, {x: 3.0, y: 4.0, z: 12.0, w: 0.0});
normalization_contract!(quaternion_normalization_extremes_f64, Quat, f64, norm, 13.0, {x: 3.0, y: 4.0, z: 12.0, w: 0.0});

#[test]
fn vector_projection_preserves_scaled_and_invalid_paths() {
	let input = Vec3 {
		x: 3.0_f64,
		y: 4.0,
		z: 0.0,
	};
	for magnitude in [f64::from_bits(1), f64::MAX / 2.0, 1.0] {
		let onto = Vec3 {
			x: magnitude,
			y: 0.0,
			z: 0.0,
		};
		assert_eq!(
			input.try_project_onto(onto, 0.0),
			Some(Vec3 {
				x: 3.0,
				y: 0.0,
				z: 0.0
			})
		);
	}
	assert!(input.try_project_onto(Vec3::default(), 0.0).is_none());
	assert!(input.try_project_onto(input, f64::NAN).is_none());
	assert!(input.try_project_onto(input, -1.0).is_none());
	assert!(
		input
			.try_project_onto(
				Vec3 {
					x: f64::INFINITY,
					y: 0.0,
					z: 0.0
				},
				0.0
			)
			.is_none()
	);
}

#[test]
fn values_are_packed_and_have_stable_defaults() {
	assert_eq!(size_of::<Vec2>(), 2 * size_of::<f32>());
	assert_eq!(size_of::<Vec3>(), 3 * size_of::<f32>());
	assert_eq!(size_of::<Vec4>(), 4 * size_of::<f32>());
	assert_eq!(size_of::<Quat>(), 4 * size_of::<f32>());
	assert_eq!(size_of::<Mat3>(), 9 * size_of::<f32>());
	assert_eq!(size_of::<Mat4>(), 16 * size_of::<f32>());
	assert_eq!(Quat::<f32>::default(), Quat::<f32>::identity());
	assert_eq!(Viewport::<f32>::default().min_depth, 0.0);
	assert_eq!(Viewport::<f32>::default().max_depth, 1.0);
}

#[test]
fn vector_geometry_is_right_handed_and_robust() {
	let x = Vec3 {
		x: 1.0,
		y: 0.0,
		z: 0.0,
	};
	let y = Vec3 {
		x: 0.0,
		y: 1.0,
		z: 0.0,
	};
	assert_eq!(
		x.cross(y),
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 1.0
		}
	);
	assert_eq!(x.dot(y), 0.0);
	assert!(Vec3::<f32>::default().try_normalized().is_none());
	assert!(
		Vec3 {
			x: f32::NAN,
			y: 0.0,
			z: 0.0
		}
		.try_normalized()
		.is_none()
	);

	let tiny = Vec3 {
		x: f32::MIN_POSITIVE / 8.0,
		y: 0.0,
		z: 0.0,
	};
	assert_eq!(tiny.try_normalized(), Some(x));
	let huge = Vec3 {
		x: f32::MAX / 4.0,
		y: f32::MAX / 4.0,
		z: 0.0,
	};
	let unit = huge.try_normalized().expect("finite extreme vector");
	assert!(close(unit.length(), 1.0));
}

#[test]
fn quaternion_rotation_matches_row_vector_matrix_rotation() {
	let rotation = Quat::try_from_axis_angle(
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 1.0,
		},
		std::f32::consts::FRAC_PI_2,
	)
	.expect("valid axis angle");
	let vector = Vec3 {
		x: 1.0,
		y: 0.0,
		z: 0.0,
	};
	let quaternion_result = rotation.try_rotate(vector).expect("unit quaternion");
	let matrix = Mat4::try_from_quaternion(rotation).expect("unit quaternion");
	let matrix_result = matrix.transform_direction(vector);
	assert!(vec3_close(
		quaternion_result,
		Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0
		}
	));
	assert!(vec3_close(matrix_result, quaternion_result));
}

#[test]
fn all_euler_orders_round_trip_by_rotation() {
	let angles = Vec3 {
		x: 0.31,
		y: -0.47,
		z: 0.83,
	};
	for order in [
		RotationOrder::Xyz,
		RotationOrder::Xzy,
		RotationOrder::Yxz,
		RotationOrder::Yzx,
		RotationOrder::Zxy,
		RotationOrder::Zyx,
	] {
		let rotation = Quat::try_from_euler_radians(angles, order).expect("finite angles");
		let recovered = rotation
			.try_to_euler_radians(order)
			.expect("valid quaternion");
		let round_trip =
			Quat::try_from_euler_radians(recovered, order).expect("recovered finite angles");
		assert!(rotation.approximately_equal(round_trip, 1.0e-5, 1.0e-5));
	}
}

#[test]
fn shortest_path_interpolation_handles_opposite_quaternion_signs() {
	let rotation = Quat::try_from_axis_angle(
		Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		},
		0.7,
	)
	.expect("valid rotation");
	let interpolated = rotation
		.try_slerp(-rotation, 0.5)
		.expect("valid interpolation");
	assert!(rotation.approximately_equal(interpolated, 1.0e-5, 1.0e-5));
}

#[test]
fn row_vector_composition_applies_left_matrix_first() {
	let translation = Mat4::translation(Vec3 {
		x: 2.0,
		y: 0.0,
		z: 0.0,
	});
	let scaling = Mat4::scaling(Vec3 {
		x: 3.0,
		y: 3.0,
		z: 3.0,
	});
	let point = Vec3 {
		x: 1.0,
		y: 0.0,
		z: 0.0,
	};
	assert_eq!(
		(translation * scaling).transform_point(point),
		Vec3 {
			x: 9.0,
			y: 0.0,
			z: 0.0
		}
	);
}

#[test]
fn matrix_inverse_rejects_singular_and_recovers_affine_transform() {
	let rotation = Quat::try_from_euler_degrees(
		Vec3 {
			x: 13.0,
			y: -27.0,
			z: 41.0,
		},
		RotationOrder::Yzx,
	)
	.expect("finite angles");
	let transform = Mat4::try_compose_trs(
		Vec3 {
			x: 4.0,
			y: -2.0,
			z: 7.0,
		},
		rotation,
		Vec3 {
			x: 2.0,
			y: 3.0,
			z: 4.0,
		},
	)
	.expect("valid TRS");
	let inverse = transform
		.try_inverse(f32::EPSILON * 32.0)
		.expect("invertible transform");
	assert!((transform * inverse).is_identity(1.0e-4));
	assert!(
		Mat4::scaling(Vec3 {
			x: 1.0,
			y: 0.0,
			z: 1.0
		})
		.try_inverse(f32::EPSILON * 32.0)
		.is_none()
	);
}

#[test]
fn affine_decomposition_preserves_signed_scale_shear_and_reflection() {
	let input = AffineDecomposition {
		translation: Vec3 {
			x: 5.0,
			y: -3.0,
			z: 2.0,
		},
		rotation: Quat::try_from_euler_degrees(
			Vec3 {
				x: 11.0,
				y: 23.0,
				z: -17.0,
			},
			RotationOrder::Zxy,
		)
		.expect("finite angles"),
		scale: Vec3 {
			x: -2.0,
			y: 3.0,
			z: 4.0,
		},
		shear: Vec3 {
			x: 0.2,
			y: -0.1,
			z: 0.3,
		},
		reflected: true,
	};
	let matrix = Mat4::compose_affine(input).expect("finite decomposition");
	let output = matrix.try_decompose_affine(1.0e-5).expect("affine matrix");
	let recomposed = Mat4::compose_affine(output).expect("finite decomposition");
	assert!(recomposed.approximately_equal(matrix, 1.0e-4, 1.0e-4));
	assert!(output.reflected);
	assert!(matrix.try_decompose_trs(1.0e-5).is_none());
}

#[test]
fn look_at_uses_camera_forward_negative_z() {
	let eye = Vec3 {
		x: 0.0,
		y: 0.0,
		z: 5.0,
	};
	let view = Mat4::try_look_at(
		eye,
		Vec3::default(),
		Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		},
		1.0e-5,
	)
	.expect("valid camera basis");
	assert!(vec3_close(
		view.transform_point(Vec3::default()),
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: -5.0,
		}
	));
	assert!(
		Mat4::try_look_at(
			eye,
			eye,
			Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0
			},
			1.0e-5
		)
		.is_none()
	);
}

#[test]
fn projections_map_vulkan_depth_range() {
	let perspective = Mat4::try_perspective(90.0, 1.0, 1.0, 10.0).expect("valid projection");
	let near = perspective
		.try_project_point(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: -1.0,
			},
			1.0e-5,
		)
		.expect("project near");
	let far = perspective
		.try_project_point(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: -10.0,
			},
			1.0e-5,
		)
		.expect("project far");
	assert!(close(near.z, 0.0));
	assert!(close(far.z, 1.0));

	let reversed = Mat4::try_perspective_reverse_z(90.0, 1.0, 1.0, 10.0).expect("valid projection");
	assert!(close(
		reversed
			.try_project_point(
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: -1.0
				},
				1.0e-5
			)
			.expect("project near")
			.z,
		1.0
	));
	assert!(close(
		reversed
			.try_project_point(
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: -10.0
				},
				1.0e-5
			)
			.expect("project far")
			.z,
		0.0
	));
}

#[test]
fn projection_variants_preserve_lens_and_depth_contracts() {
	let off_center = Mat4::try_perspective_off_center(-1.0, 2.0, -2.0, 1.0, 1.0, 9.0)
		.expect("valid off-center perspective");
	assert!(close(
		off_center
			.try_project_point(
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: -1.0,
				},
				1.0e-5,
			)
			.expect("project near")
			.z,
		0.0,
	));
	let shifted = Mat4::try_perspective_shifted(70.0, 1.5, 0.1, 100.0, Vec2 { x: 0.2, y: -0.3 })
		.expect("valid shifted perspective");
	assert!(close(shifted.m[2][0], -0.2));
	assert!(close(shifted.m[2][1], 0.3));

	let orthographic =
		Mat4::try_orthographic(8.0, 6.0, 1.0, 13.0, 2.0).expect("valid orthographic projection");
	assert!(close(
		orthographic
			.try_project_point(
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: -5.0,
				},
				1.0e-5,
			)
			.expect("project point")
			.z,
		1.0 / 3.0,
	));
	let infinite =
		Mat4::try_perspective_reverse_z_infinite(90.0, 1.0, 0.5).expect("valid infinite projection");
	assert!(close(
		infinite
			.try_project_point(
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: -0.5,
				},
				1.0e-5,
			)
			.expect("project near")
			.z,
		1.0,
	));
}

#[test]
fn normal_matrix_uses_inverse_transpose() {
	let transform = Mat4::scaling(Vec3 {
		x: 2.0,
		y: 3.0,
		z: 4.0,
	});
	let normal_matrix = transform
		.try_normal_matrix(f32::EPSILON * 32.0)
		.expect("invertible affine matrix");
	let normal = normal_matrix
		.try_transform_normal(
			Vec3 {
				x: 1.0,
				y: 1.0,
				z: 0.0,
			},
			f32::EPSILON * 32.0,
		)
		.expect("non-zero normal");
	let expected = Vec3 {
		x: 0.5,
		y: 1.0 / 3.0,
		z: 0.0,
	}
	.try_normalized()
	.expect("non-zero expected normal");
	assert!(vec3_close(normal, expected));
}

#[test]
fn rotation_extraction_rejects_scale_shear_and_reflection() {
	assert!(Quat::try_from_rotation_matrix(Mat3::identity(), 1.0e-5).is_some());
	let scaled = Mat3 {
		m: [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
	};
	let sheared = Mat3 {
		m: [[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
	};
	let reflected = Mat3 {
		m: [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
	};
	assert!(Quat::try_from_rotation_matrix(scaled, 1.0e-5).is_none());
	assert!(Quat::try_from_rotation_matrix(sheared, 1.0e-5).is_none());
	assert!(Quat::try_from_rotation_matrix(reflected, 1.0e-5).is_none());
}

#[test]
fn spherical_cartesian_conversion_round_trips() {
	let spherical = Vec3 {
		x: 0.7,
		y: -0.3,
		z: 12.0,
	};
	let cartesian = spherical_to_cartesian(spherical.x, spherical.y, spherical.z);
	let recovered = cartesian_to_spherical(cartesian);
	assert!(vec3_close(spherical, recovered));
}

#[test]
fn top_origin_viewport_round_trips_odd_extents() {
	let viewport = Viewport {
		x: 7.0,
		y: 11.0,
		width: 641.0,
		height: 479.0,
		min_depth: 0.2,
		max_depth: 0.9,
	};
	let point = Vec3 {
		x: -0.37,
		y: 0.61,
		z: 0.43,
	};
	let projected = viewport
		.try_project(point, Mat4::identity(), 1.0e-5)
		.expect("valid viewport");
	let recovered = viewport
		.try_unproject(projected, Mat4::identity(), f32::EPSILON * 32.0)
		.expect("invertible transform");
	assert!(vec3_close(point, recovered));
	assert!(projected.y < viewport.y + viewport.height * 0.5);
}

#[test]
fn element_wise_functions_match_scalar_oracle() {
	let value = Vec3 {
		x: 2.5_f32,
		y: -1.5,
		z: 0.75,
	};
	assert_eq!(
		value.floor(),
		Vec3 {
			x: 2.0,
			y: -2.0,
			z: 0.0
		}
	);
	assert_eq!(
		value.ceil(),
		Vec3 {
			x: 3.0,
			y: -1.0,
			z: 1.0
		}
	);
	assert_eq!(
		value.trunc(),
		Vec3 {
			x: 2.0,
			y: -1.0,
			z: 0.0
		}
	);
	assert_eq!(
		value.fract(),
		Vec3 {
			x: 0.5,
			y: 0.5,
			z: 0.75
		}
	);
	assert_eq!(
		value.sign(),
		Vec3 {
			x: 1.0,
			y: -1.0,
			z: 1.0
		}
	);
	let divisor = Vec3 {
		x: 2.0,
		y: 2.0,
		z: 2.0,
	};
	assert_eq!(
		value.modulo(divisor),
		Vec3 {
			x: 0.5,
			y: 0.5,
			z: 0.75
		}
	);
	let edge = Vec3 {
		x: 1.0,
		y: -1.0,
		z: 1.0,
	};
	assert_eq!(
		value.step(edge),
		Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0
		}
	);
	let ramp = Vec3 {
		x: 0.5,
		y: 0.0,
		z: 1.0,
	}
	.smoothstep(
		Vec3::default(),
		Vec3 {
			x: 1.0,
			y: 1.0,
			z: 1.0,
		},
	);
	assert_eq!(
		ramp,
		Vec3 {
			x: 0.5,
			y: 0.0,
			z: 1.0
		}
	);

	let powers = Vec3 {
		x: 2.0,
		y: 4.0,
		z: 8.0,
	};
	assert_eq!(
		powers.pow(Vec3 {
			x: 3.0,
			y: 0.5,
			z: 1.0
		}),
		Vec3 {
			x: 8.0,
			y: 2.0,
			z: 8.0
		}
	);
	assert!(vec3_close(
		powers.inverse_sqrt(),
		Vec3 {
			x: 1.0 / (2.0_f32).sqrt(),
			y: 0.5,
			z: 1.0 / (8.0_f32).sqrt()
		}
	));
	assert!(close(powers.exp().ln().x, 2.0));
	assert_eq!(powers.exp2().log2().x, 2.0);
}

#[test]
fn wrap_modes_follow_glsl_semantics() {
	let value = Vec3 {
		x: 1.25_f32,
		y: -0.7,
		z: 3.6,
	};
	assert!(vec3_close(
		value.repeat(),
		Vec3 {
			x: 0.25,
			y: 0.3,
			z: 0.6
		}
	));
	assert!(vec3_close(
		value.mirror_clamp(),
		Vec3 {
			x: 0.25,
			y: 0.7,
			z: 0.6
		}
	));
	assert!(vec3_close(
		value.mirror_repeat(),
		Vec3 {
			x: 0.75,
			y: 0.7,
			z: 0.4
		}
	));
}

#[test]
fn vector_queries_classify_geometry() {
	let x = Vec3 {
		x: 2.0_f32,
		y: 0.0,
		z: 0.0,
	};
	let y = Vec3 {
		x: 0.0,
		y: -3.0,
		z: 0.0,
	};
	assert!(x.are_collinear(x * 4.0, 1.0e-5));
	assert!(!x.are_collinear(y, 1.0e-5));
	assert!(x.are_orthogonal(y, 1.0e-5));
	assert!(!x.are_orthogonal(x, 1.0e-5));
	assert!(
		Vec3 {
			x: 1.0e-7,
			y: 0.0,
			z: 0.0
		}
		.is_null(1.0e-5)
	);
	assert!(!x.is_null(1.0e-5));
	assert!(
		Vec3 {
			x: 3.0_f32,
			y: -4.0,
			z: 0.0
		}
		.mixed_product(
			Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 1.0
			}
		)
		.abs()
			> 0.0
	);
}

#[test]
fn two_dimensional_helpers_follow_winding() {
	let x = Vec2 { x: 1.0_f32, y: 0.0 };
	let y = Vec2 { x: 0.0, y: 1.0 };
	assert_eq!(x.cross(y), 1.0);
	assert_eq!(y.cross(x), -1.0);
	assert_eq!(
		Vec2 { x: 3.0, y: 4.0 }.perpendicular(),
		Vec2 { x: -4.0, y: 3.0 }
	);
	assert!(close(
		x.try_oriented_angle(y, 1.0e-5)
			.expect("non-degenerate vectors"),
		std::f32::consts::FRAC_PI_2
	));
	assert!(close(
		y.try_oriented_angle(x, 1.0e-5)
			.expect("non-degenerate vectors"),
		-std::f32::consts::FRAC_PI_2
	));
	assert!(Vec2::default().try_oriented_angle(x, 1.0e-5).is_none());
}

#[test]
fn spline_evaluation_reaches_endpoints() {
	let a = Vec3 {
		x: 0.0_f32,
		y: 0.0,
		z: 0.0,
	};
	let b = Vec3 {
		x: 1.0,
		y: 2.0,
		z: -1.0,
	};
	let c = Vec3 {
		x: 3.0,
		y: -1.0,
		z: 2.0,
	};
	let d = Vec3 {
		x: 4.0,
		y: 4.0,
		z: 4.0,
	};
	assert_eq!(catmull_rom(a, b, c, d, 0.0), b);
	assert_eq!(catmull_rom(a, b, c, d, 1.0), c);
	assert_eq!(hermite(a, Vec3::default(), d, Vec3::default(), 0.0), a);
	assert_eq!(hermite(a, Vec3::default(), d, Vec3::default(), 1.0), d);
	assert_eq!(
		hermite(a, Vec3::default(), d, Vec3::default(), 0.5),
		(a + d) * 0.5
	);
	assert_eq!(cubic(0.0_f32, 0.0, 0.0, 2.0, 0.5), 2.0);
	assert_eq!(cubic(1.0_f32, 0.0, 0.0, 0.0, 2.0), 8.0);
	let rotation_a = Quat::try_from_axis_angle(
		Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		},
		0.3,
	)
	.expect("valid rotation");
	let rotation_b = Quat::try_from_axis_angle(
		Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0,
		},
		-0.4,
	)
	.expect("valid rotation");
	assert!(
		catmull_rom(rotation_a, rotation_a, rotation_b, rotation_b, 0.0)
			.approximately_equal(rotation_a, 1.0e-5, 1.0e-5)
	);
	assert!(
		catmull_rom(rotation_a, rotation_a, rotation_b, rotation_b, 1.0)
			.approximately_equal(rotation_b, 1.0e-5, 1.0e-5)
	);
}

#[test]
fn ray_intersections_follow_glm_contracts() {
	let ray = Ray::try_new(
		Vec3::default(),
		Vec3 {
			x: 0.0_f32,
			y: 0.0,
			z: -1.0,
		},
	)
	.expect("valid ray");
	assert!(close(
		ray
			.try_intersect_plane(
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: -5.0
				},
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: 1.0
				}
			)
			.expect("plane hit"),
		5.0
	));
	assert!(
		ray
			.try_intersect_plane(
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: 5.0
				},
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: 1.0
				}
			)
			.is_none()
	);
	assert!(
		Ray::try_new(
			Vec3::default(),
			Vec3 {
				x: 1.0,
				y: 0.0,
				z: 0.0
			}
		)
		.expect("valid ray")
		.try_intersect_plane(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: -5.0
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 1.0
			}
		)
		.is_none()
	);

	let hit = ray
		.try_intersect_triangle(
			Vec3 {
				x: -1.0,
				y: -1.0,
				z: -10.0,
			},
			Vec3 {
				x: 1.0,
				y: -1.0,
				z: -10.0,
			},
			Vec3 {
				x: 0.0,
				y: 1.0,
				z: -10.0,
			},
		)
		.expect("triangle hit");
	assert!(close(hit.distance, 10.0));
	assert!(close(hit.barycentric.x, 0.25));
	assert!(close(hit.barycentric.y, 0.5));
	assert!(
		Ray::try_new(
			Vec3 {
				x: 4.0,
				y: 4.0,
				z: 0.0
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: -1.0
			}
		)
		.expect("valid ray")
		.try_intersect_triangle(
			Vec3 {
				x: -1.0,
				y: -1.0,
				z: -10.0
			},
			Vec3 {
				x: 1.0,
				y: -1.0,
				z: -10.0
			},
			Vec3 {
				x: 0.0,
				y: 1.0,
				z: -10.0
			}
		)
		.is_none()
	);

	assert!(close(
		ray
			.try_intersect_sphere(
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: -10.0
				},
				1.0
			)
			.expect("sphere hit"),
		9.0
	));
	assert!(close(
		Ray::try_new(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: -10.0
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: -1.0
			}
		)
		.expect("valid ray")
		.try_intersect_sphere(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: -10.0
			},
			1.0
		)
		.expect("inside hit"),
		1.0
	));
	assert!(
		ray
			.try_intersect_sphere(
				Vec3 {
					x: 5.0,
					y: 0.0,
					z: -10.0
				},
				1.0
			)
			.is_none()
	);

	let minimum = Vec3 {
		x: -1.0,
		y: -1.0,
		z: -5.0,
	};
	let maximum = Vec3 {
		x: 1.0,
		y: 1.0,
		z: -3.0,
	};
	assert!(close(
		ray.try_intersect_aabb(minimum, maximum).expect("box hit"),
		3.0
	));
	assert!(close(
		Ray::try_new(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: -4.0
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: -1.0
			}
		)
		.expect("valid ray")
		.try_intersect_aabb(minimum, maximum)
		.expect("inside box"),
		1.0
	));
	assert!(
		Ray::try_new(
			Vec3 {
				x: 5.0,
				y: 0.0,
				z: 0.0
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: -1.0
			}
		)
		.expect("valid ray")
		.try_intersect_aabb(minimum, maximum)
		.is_none()
	);
	assert!(Ray::<f32>::try_new(Vec3::default(), Vec3::default()).is_none());
}

#[test]
fn segment_and_triangle_helpers_are_robust() {
	let start = Vec3 {
		x: -2.0_f32,
		y: 0.0,
		z: 0.0,
	};
	let end = Vec3 {
		x: 2.0,
		y: 0.0,
		z: 0.0,
	};
	let point = Vec3 {
		x: 0.5,
		y: 3.0,
		z: 0.0,
	};
	assert_eq!(
		point
			.try_closest_point_on_segment(start, end, 1.0e-5)
			.expect("non-degenerate segment"),
		Vec3 {
			x: 0.5,
			y: 0.0,
			z: 0.0
		}
	);
	assert_eq!(
		Vec3 {
			x: 9.0,
			y: 3.0,
			z: 0.0
		}
		.try_closest_point_on_segment(start, end, 1.0e-5)
		.expect("non-degenerate segment"),
		end
	);
	assert!(
		point
			.try_closest_point_on_segment(start, start, 1.0e-5)
			.is_none()
	);
	assert_eq!(
		Vec3::try_triangle_normal(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 0.0
			},
			Vec3 {
				x: 1.0,
				y: 0.0,
				z: 0.0
			},
			Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0
			}
		)
		.expect("non-degenerate triangle"),
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 1.0
		}
	);
	assert!(Vec3::try_triangle_normal(start, Vec3::default(), end).is_none());
}

#[test]
fn quaternion_lerp_squad_and_vector_rotation() {
	let a = Quat::identity();
	let b = Quat::try_from_axis_angle(
		Vec3 {
			x: 0.0_f32,
			y: 1.0,
			z: 0.0,
		},
		std::f32::consts::PI,
	)
	.expect("valid rotation");
	assert_eq!(a.lerp(b, 0.5), a * 0.5 + b * 0.5);
	assert!(
		a.try_squad(b, a, b, 0.0)
			.expect("valid squad")
			.approximately_equal(a, 1.0e-5, 1.0e-5)
	);
	assert!(
		a.try_squad(b, a, b, 1.0)
			.expect("valid squad")
			.approximately_equal(b, 1.0e-5, 1.0e-5)
	);
	assert!(a.try_squad(b, a, b, f32::NAN).is_none());
	assert!(vec3_close(
		Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0
		}
		.try_rotated(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 1.0
			},
			std::f32::consts::FRAC_PI_2
		)
		.expect("valid rotation"),
		Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0
		}
	));
}

#[test]
fn orthonormalization_repairs_accumulated_drift() {
	let rotation = Mat4::try_from_quaternion(
		Quat::try_from_euler_degrees(
			Vec3 {
				x: 20.0_f32,
				y: -35.0,
				z: 55.0,
			},
			RotationOrder::Xyz,
		)
		.expect("valid angles"),
	)
	.expect("valid rotation")
	.linear_part();
	let mut drifted = rotation;
	for (row, factor) in [1.0 + 1.0e-4, 1.0 - 2.0e-4, 1.0 + 3.0e-4]
		.iter()
		.enumerate()
	{
		for value in &mut drifted.m[row] {
			*value *= factor;
		}
	}
	assert!(!drifted.is_orthonormal(1.0e-6));
	let repaired = drifted
		.try_orthonormalized(1.0e-5)
		.expect("repairable basis");
	assert!(repaired.is_orthonormal(1.0e-5));
	assert!(repaired.approximately_equal(rotation, 1.0e-3, 1.0e-3));
	assert!(
		Mat3 {
			m: [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
		}
		.try_orthonormalized(1.0e-5)
		.is_none()
	);
}

#[test]
fn matrix_accessors_and_products_follow_row_major_layout() {
	let matrix = Mat3 {
		m: [[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
	};
	assert_eq!(
		matrix.try_row(1),
		Some(Vec3 {
			x: 4.0,
			y: 5.0,
			z: 6.0
		})
	);
	assert_eq!(
		matrix.try_column(2),
		Some(Vec3 {
			x: 3.0,
			y: 6.0,
			z: 9.0
		})
	);
	assert!(matrix.try_row(3).is_none());
	let mut edited = matrix;
	assert!(edited.try_set_row(
		0,
		Vec3 {
			x: -1.0,
			y: -2.0,
			z: -3.0
		}
	));
	assert!(!edited.try_set_column(3, Vec3::default()));
	assert!(edited.try_set_column(
		1,
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 0.0
		}
	));
	assert_eq!(edited.try_column(1), Some(Vec3::default()));

	assert_eq!(matrix.component_mul(matrix).m[1][2], 36.0);
	let outer = Vec3 {
		x: 1.0_f32,
		y: 2.0,
		z: 3.0,
	}
	.outer_product(Vec3 {
		x: 4.0,
		y: 5.0,
		z: 6.0,
	});
	assert_eq!(
		outer,
		Mat3 {
			m: [[4.0, 5.0, 6.0], [8.0, 10.0, 12.0], [12.0, 15.0, 18.0]]
		}
	);
	assert_eq!(
		outer.transpose().try_row(0),
		Some(outer.try_column(0).unwrap())
	);

	let base = Mat4::translation(Vec3 {
		x: 2.0_f32,
		y: 0.0,
		z: 0.0,
	});
	let translated = base.translated(Vec3 {
		x: 1.0,
		y: 0.0,
		z: 0.0,
	});
	assert_eq!(
		translated.transform_point(Vec3::default()),
		Vec3 {
			x: 3.0,
			y: 0.0,
			z: 0.0
		}
	);
	let scaled = base.scaled(Vec3 {
		x: 3.0,
		y: 3.0,
		z: 3.0,
	});
	assert_eq!(
		scaled.transform_point(Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0
		}),
		Vec3 {
			x: 5.0,
			y: 0.0,
			z: 0.0
		}
	);
	let rotated = base
		.try_rotated(
			std::f32::consts::FRAC_PI_2,
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 1.0,
			},
		)
		.expect("valid rotation");
	assert!(vec3_close(
		rotated.transform_point(Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0
		}),
		Vec3 {
			x: 2.0,
			y: 1.0,
			z: 0.0
		}
	));
	assert!(base.try_rotated(1.0, Vec3::default()).is_none());
}

#[test]
fn double_precision_handles_large_world_inverse() {
	let transform = Mat4d::try_compose_trs(
		Vec3d {
			x: 1.0e12,
			y: -2.0e12,
			z: 3.0e12,
		},
		Quatd::try_from_axis_angle(
			Vec3d {
				x: 0.3,
				y: 0.5,
				z: 0.7,
			},
			0.9,
		)
		.expect("valid rotation"),
		Vec3d {
			x: 2.0,
			y: 3.0,
			z: 4.0,
		},
	)
	.expect("valid TRS");
	let inverse = transform
		.try_inverse(f64::EPSILON * 32.0)
		.expect("invertible transform");
	assert!((transform * inverse).is_identity(1.0e-3));
}

#[test]
fn dual_quat_transform_matches_trs_matrix() {
	let rotation = Quat::try_from_axis_angle(
		Vec3 {
			x: 0.3,
			y: 0.8,
			z: -0.5,
		},
		1.1,
	)
	.expect("valid rotation");
	let translation = Vec3 {
		x: 4.0,
		y: -2.0,
		z: 7.0,
	};
	let dual =
		DualQuat::try_from_rotation_translation(rotation, translation).expect("finite dual quaternion");
	let matrix = Mat4::try_compose_trs(
		translation,
		rotation,
		Vec3 {
			x: 1.0,
			y: 1.0,
			z: 1.0,
		},
	)
	.expect("valid TRS");
	for point in [
		Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0,
		},
		Vec3 {
			x: -2.5,
			y: 3.5,
			z: 0.75,
		},
	] {
		let via_dual = dual.try_transform_point(point).expect("finite transform");
		let via_matrix = matrix.transform_point(point);
		assert!(
			vec3_close(via_dual, via_matrix),
			"dual quat {via_dual:?} vs matrix {via_matrix:?}"
		);
	}
	let rebuilt = dual
		.try_to_mat4(f32::EPSILON)
		.expect("unit dual quaternion");
	for row in 0..4 {
		for column in 0..4 {
			assert!(close(rebuilt.m[row][column], matrix.m[row][column]));
		}
	}
}

#[test]
fn dual_quat_composition_and_inverse_match_matrices() {
	let make = |tx: f32, ty: f32, axis: Vec3, angle: f32| {
		let rotation = Quat::try_from_axis_angle(axis, angle).expect("valid rotation");
		(
			DualQuat::try_from_rotation_translation(
				rotation,
				Vec3 {
					x: tx,
					y: ty,
					z: 1.0,
				},
			)
			.expect("finite dual quaternion"),
			Mat4::try_compose_trs(
				Vec3 {
					x: tx,
					y: ty,
					z: 1.0,
				},
				rotation,
				Vec3 {
					x: 1.0,
					y: 1.0,
					z: 1.0,
				},
			)
			.expect("valid TRS"),
		)
	};
	let (dual_a, matrix_a) = make(
		1.0,
		2.0,
		Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		},
		0.7,
	);
	let (dual_b, matrix_b) = make(
		-3.0,
		0.5,
		Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0,
		},
		-1.2,
	);
	// Row-vector convention: `dual_b * dual_a` applies A first, matching
	// `matrix_a * matrix_b`.
	let composed = (dual_b * dual_a)
		.try_to_mat4(f32::EPSILON)
		.expect("unit dual quaternion");
	let expected = matrix_a * matrix_b;
	for row in 0..4 {
		for column in 0..4 {
			assert!(
				close(composed.m[row][column], expected.m[row][column]),
				"composed[{row}][{column}]={} expected={}",
				composed.m[row][column],
				expected.m[row][column]
			);
		}
	}
	let inverse = dual_a.try_inverse().expect("finite inverse");
	let identity = (dual_a * inverse)
		.try_to_mat4(f32::EPSILON)
		.expect("unit dual quaternion");
	assert!(identity.is_identity(1.0e-4));
}

#[test]
fn dual_quat_lerp_reaches_both_endpoints() {
	let a = DualQuat::try_from_rotation_translation(
		Quat::try_from_axis_angle(
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 1.0,
			},
			0.4,
		)
		.expect("valid rotation"),
		Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0,
		},
	)
	.expect("finite dual quaternion");
	let b = DualQuat::try_from_rotation_translation(
		Quat::try_from_axis_angle(
			Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0,
			},
			1.2,
		)
		.expect("valid rotation"),
		Vec3 {
			x: 0.0,
			y: 3.0,
			z: 0.0,
		},
	)
	.expect("finite dual quaternion");
	let point = Vec3 {
		x: 0.5,
		y: -1.0,
		z: 2.0,
	};
	let at_zero = a
		.lerp(b, 0.0)
		.try_normalized()
		.expect("unit blend")
		.try_transform_point(point)
		.expect("finite transform");
	assert!(vec3_close(
		at_zero,
		a.try_transform_point(point).expect("finite transform")
	));
	let at_one = a
		.lerp(b, 1.0)
		.try_normalized()
		.expect("unit blend")
		.try_transform_point(point)
		.expect("finite transform");
	assert!(vec3_close(
		at_one,
		b.try_transform_point(point).expect("finite transform")
	));
}

#[test]
fn qr_decompose_recovers_factors() {
	let matrix = Mat3 {
		m: [[2.0, 1.0, 3.0], [-1.0, 4.0, 0.5], [3.0, -2.0, 1.0]],
	};
	let (q, r) = matrix.try_qr_decompose().expect("full-rank columns");
	for row in 0..3 {
		for column in 0..3 {
			let mut product = 0.0;
			for inner in 0..3 {
				product += q.m[row][inner] * r.m[inner][column];
			}
			assert!(close(product, matrix.m[row][column]));
		}
	}
	for a in 0..3 {
		for b in 0..3 {
			let mut gram = 0.0;
			for row in 0..3 {
				gram += q.m[row][a] * q.m[row][b];
			}
			assert!(close(gram, if a == b { 1.0 } else { 0.0 }));
		}
	}
	for row in 1..3 {
		for column in 0..row {
			assert!(close(r.m[row][column], 0.0));
		}
	}
	assert!(
		Mat3 {
			m: [[1.0, 0.0, 2.0], [0.0, 0.0, 4.0], [3.0, 0.0, 1.0],],
		}
		.try_qr_decompose()
		.is_none()
	);
}

#[test]
fn rq_decompose_recovers_factors() {
	let matrix = Mat4 {
		m: [
			[1.0, 0.5, -2.0, 0.25],
			[3.0, 1.0, 0.0, -1.0],
			[0.0, 2.0, 1.5, 4.0],
			[-2.0, 0.0, 1.0, 2.0],
		],
	};
	let (r, q) = matrix.try_rq_decompose().expect("full-rank rows");
	for row in 0..4 {
		for column in 0..4 {
			let mut product = 0.0;
			for inner in 0..4 {
				product += r.m[row][inner] * q.m[inner][column];
			}
			assert!(close(product, matrix.m[row][column]));
		}
	}
	for a in 0..4 {
		for b in 0..4 {
			let mut gram = 0.0;
			for column in 0..4 {
				gram += q.m[a][column] * q.m[b][column];
			}
			assert!(close(gram, if a == b { 1.0 } else { 0.0 }));
		}
	}
	for row in 1..4 {
		for column in 0..row {
			assert!(close(r.m[row][column], 0.0));
		}
	}
}

#[test]
fn covariance_and_eigendecomposition_reconstruct_symmetric() {
	let seed = Mat3 {
		m: [[2.0, -1.0, 0.5], [0.0, 3.0, 1.0], [1.5, 0.25, -2.0]],
	};
	let symmetric = Mat3 {
		m: std::array::from_fn(|row| {
			std::array::from_fn(|column| {
				(0..3)
					.map(|inner| seed.m[inner][row] * seed.m[inner][column])
					.sum()
			})
		}),
	};
	let (mut values, mut vectors) = symmetric
		.try_eigendecomposition_symmetric()
		.expect("symmetric eigendecomposition");
	Mat3::sort_eigendecomposition(&mut values, &mut vectors);
	let diagonal = [values.x, values.y, values.z];
	assert!(diagonal[0] >= diagonal[1] && diagonal[1] >= diagonal[2]);
	for row in 0..3 {
		for column in 0..3 {
			let mut rebuilt = 0.0;
			for (k, value) in diagonal.iter().enumerate() {
				rebuilt += vectors.m[row][k] * value * vectors.m[column][k];
			}
			assert!(close(rebuilt, symmetric.m[row][column]));
		}
	}
}

#[test]
fn covariance_matches_hand_computed() {
	let points = [
		Vec3 {
			x: 1.0,
			y: 2.0,
			z: 3.0,
		},
		Vec3 {
			x: -1.0,
			y: 0.0,
			z: 2.0,
		},
		Vec3 {
			x: 0.0,
			y: -2.0,
			z: -1.0,
		},
	];
	let covariance = Mat3::covariance_relative(&points);
	for row in 0..3 {
		for column in 0..3 {
			let mut expected = 0.0;
			for point in &points {
				let p = [point.x, point.y, point.z];
				expected += p[row] * p[column];
			}
			assert!(close(covariance.m[row][column], expected / 3.0));
		}
	}
}

#[test]
fn fast_path_boundaries_preserve_fail_closed_contracts() {
	// Branchless finiteness preserves +/-MAX while rejecting +/-Inf and NaN.
	let max_v3 = Vec3 {
		x: f32::MAX,
		y: -f32::MAX,
		z: f32::MAX,
	};
	assert!(max_v3.is_finite());
	assert!(
		!Vec3 {
			x: f32::MAX,
			y: f32::INFINITY,
			z: 0.0
		}
		.is_finite()
	);
	assert!(
		!Vec3 {
			x: 0.0,
			y: f32::NAN,
			z: 0.0
		}
		.is_finite()
	);

	let mut max_m4 = Mat4::identity();
	max_m4.m[0][0] = f32::MAX;
	max_m4.m[3][2] = -f32::MAX;
	assert!(max_m4.is_finite());
	max_m4.m[2][1] = f32::NEG_INFINITY;
	assert!(!max_m4.is_finite());
	max_m4.m[2][1] = f32::NAN;
	assert!(!max_m4.is_finite());

	let mut max_dm4 = Mat4d::identity();
	max_dm4.m[1][3] = f64::MAX;
	max_dm4.m[2][0] = -f64::MAX;
	assert!(max_dm4.is_finite());
	max_dm4.m[3][3] = f64::INFINITY;
	assert!(!max_dm4.is_finite());

	// Non-unit and extreme quaternions route through scaled cold paths cleanly.
	let non_unit = Quat {
		x: 0.0_f32,
		y: 0.0,
		z: 2.0,
		w: 2.0,
	};
	let unit_rot = non_unit.try_normalized().expect("non-unit norm");
	let v = Vec3 {
		x: 1.0,
		y: 0.0,
		z: 0.0,
	};
	assert!(vec3_close(
		non_unit.try_rotate(v).expect("non-unit rotate"),
		unit_rot.try_rotate(v).expect("unit rotate")
	));
	let q_inv = non_unit
		.try_inverse(f32::EPSILON * 32.0)
		.expect("non-unit inverse");
	assert!((non_unit * q_inv).approximately_equal(Quat::identity(), 1.0e-5, 1.0e-5));
	assert!(
		Quat::<f32> {
			x: 0.0,
			y: 0.0,
			z: 0.0,
			w: 0.0
		}
		.try_inverse(0.0)
		.is_none()
	);
	assert!(non_unit.try_inverse(-1.0).is_none());
	assert!(non_unit.try_slerp(Quat::identity(), f32::NAN).is_none());
	assert!(
		non_unit
			.try_nlerp(Quat::identity(), f32::INFINITY)
			.is_none()
	);

	// General (non-affine) perspective inverse & Mat3 scaled inverse boundaries.
	let proj = Mat4::try_perspective(67.0_f32, 16.0 / 9.0, 0.125, 4096.0).expect("valid proj");
	let proj_inv = proj
		.try_inverse(f32::EPSILON * 32.0)
		.expect("invertible projection");
	assert!((proj * proj_inv).is_identity(1.0e-3));

	let huge_m3 = Mat3 {
		m: [
			[1.0e20_f32, 0.0, 0.0],
			[0.0, 2.0e20, 0.0],
			[0.0, 0.0, 4.0e20],
		],
	};
	let huge_inv = huge_m3
		.try_inverse(f32::EPSILON * 32.0)
		.expect("scaled huge mat3 inverse");
	assert!((huge_m3 * huge_inv).is_identity(1.0e-5));

	// Angle and look-at extreme-scale and invalid rejection.
	let huge_x = Vec3 {
		x: 1.0e25_f32,
		y: 0.0,
		z: 0.0,
	};
	let huge_y = Vec3 {
		x: 0.0,
		y: 1.0e25_f32,
		z: 0.0,
	};
	assert!(close(
		huge_x
			.try_angle_between(huge_y, 1.0e-5)
			.expect("scaled angle"),
		std::f32::consts::FRAC_PI_2
	));
	assert!(huge_x.try_angle_between(huge_y, -1.0).is_none());
	assert!(
		Mat4::try_look_at(
			Vec3 {
				x: f32::NAN,
				y: 0.0,
				z: 0.0
			},
			Vec3::default(),
			Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0
			},
			1.0e-5
		)
		.is_none()
	);
	assert!(Mat4::try_perspective(0.0_f32, 1.0, 0.1, 100.0).is_none());
	assert!(Mat4::try_perspective(180.0_f32, 1.0, 0.1, 100.0).is_none());
}
