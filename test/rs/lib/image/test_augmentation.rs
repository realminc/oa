//! Deterministic image augmentation contracts.

use oa::{Image, ImageFormat, ImageLayout, Matrix, audio::NoiseDistribution};

fn gradient(runtime: &oa::Runtime, width: usize, height: usize) -> oa::Result<Image> {
	let values = (0..width * height)
		.map(|value| value as f32 / (width * height) as f32)
		.collect::<Vec<_>>();
	Image::new(
		Matrix::new_from_f32_on(runtime, [1, 1, height, width], &values)?,
		ImageLayout::Nchw,
		ImageFormat::Gray,
	)
}

test_vk!(
	augmentation_noise_like_is_deterministic_and_bounded,
	runtime,
	{
		let image = gradient(&runtime, 8, 8)?;
		let first = oa::image::noise_like(&image, NoiseDistribution::Gaussian, 0.1, 42)?;
		let repeat = oa::image::noise_like(&image, NoiseDistribution::Gaussian, 0.1, 42)?;
		let other = oa::image::noise_like(&image, NoiseDistribution::Gaussian, 0.1, 43)?;
		assert_eq!(
			first.as_matrix().read_f32()?,
			repeat.as_matrix().read_f32()?
		);
		assert_ne!(first.as_matrix().read_f32()?, other.as_matrix().read_f32()?);
		let uniform = oa::image::noise_like(&image, NoiseDistribution::Uniform, 0.5, 42)?;
		assert!(
			uniform
				.as_matrix()
				.read_f32()?
				.iter()
				.all(|value| value.abs() <= 0.5 + 1e-6)
		);
		assert!(oa::image::noise_like(&image, NoiseDistribution::Gaussian, -1.0, 42).is_err());
		assert!(oa::image::noise_like(&image, NoiseDistribution::Gaussian, f32::NAN, 42).is_err());
		Ok(())
	}
);

test_vk!(
	augmentation_recipes_are_deterministic_and_validated,
	runtime,
	{
		let image = gradient(&runtime, 8, 8)?;

		let flip_a = oa::image::random_flip(&image, 1.0, 0.0, 7)?;
		let flip_b = oa::image::random_flip(&image, 1.0, 0.0, 7)?;
		assert_eq!(
			flip_a.as_matrix().read_f32()?,
			flip_b.as_matrix().read_f32()?
		);
		// p_horizontal = 1 forces a horizontal mirror for every seed.
		let source = image.as_matrix().read_f32()?;
		let flipped = flip_a.as_matrix().read_f32()?;
		for row in 0..8 {
			for column in 0..8 {
				assert_eq!(flipped[row * 8 + column], source[row * 8 + (7 - column)]);
			}
		}
		assert!(oa::image::random_flip(&image, 1.5, 0.0, 7).is_err());
		assert!(oa::image::random_flip(&image, 0.0, f32::NAN, 7).is_err());

		let crop_a = oa::image::random_crop(&image, 4, 4, 9)?;
		let crop_b = oa::image::random_crop(&image, 4, 4, 9)?;
		assert_eq!(
			crop_a.as_matrix().read_f32()?,
			crop_b.as_matrix().read_f32()?
		);
		assert_eq!(crop_a.as_matrix().shape(), [1, 1, 4, 4]);
		// The crop window must be a valid 4x4 contiguous window of the source.
		let cropped = crop_a.as_matrix().read_f32()?;
		let (mut offset_x, mut offset_y) = (usize::MAX, usize::MAX);
		for y in 0..=4 {
			for x in 0..=4 {
				if (0..16).all(|index| cropped[index] == source[(y + index / 4) * 8 + (x + index % 4)]) {
					(offset_x, offset_y) = (x, y);
				}
			}
		}
		assert!(offset_x <= 4 && offset_y <= 4);
		assert!(oa::image::random_crop(&image, 0, 4, 9).is_err());
		assert!(oa::image::random_crop(&image, 9, 4, 9).is_err());

		let rotate_a = oa::image::random_rotate(&image, 5)?;
		let rotate_b = oa::image::random_rotate(&image, 5)?;
		assert_eq!(
			rotate_a.as_matrix().read_f32()?,
			rotate_b.as_matrix().read_f32()?
		);
		// Every quarter-turn is a permutation of the source pixels.
		let mut sorted_a = rotate_a.as_matrix().read_f32()?;
		let mut sorted_s = source.clone();
		sorted_a.sort_by(f32::total_cmp);
		sorted_s.sort_by(f32::total_cmp);
		assert_eq!(sorted_a, sorted_s);
		Ok(())
	}
);

test_vk!(
	augmentation_pipeline_is_stable_across_order_and_batching,
	runtime,
	{
		use oa::image::{AugmentationConfig, NormalizationConfig};

		let shape = [1, 1, 5, 7];
		let values: Vec<_> = (0..35).map(|i| i as f32 / 35.).collect();
		let other_values: Vec<_> = values.iter().map(|value| 1. - value).collect();
		let first = Matrix::new_from_f32_on(&runtime, shape, &values)?;
		let second = Matrix::new_from_f32_on(&runtime, shape, &other_values)?;
		let image = |data| Image::new(data, ImageLayout::Nchw, ImageFormat::Gray);
		let input = image(oa::matrix::concat(&[first.clone(), second.clone()], 0)?)?;
		let reordered = image(oa::matrix::concat(&[second, first.clone()], 0)?)?;
		let config = AugmentationConfig {
			width: 6,
			height: 4,
			normalization: NormalizationConfig {
				mean: [0.25; 3],
				std: [0.5; 3],
			},
			horizontal_flip_probability: 0.5,
			vertical_flip_probability: 0.5,
			rotation_turns: 0.2,
		};
		assert!(config.prepare_training(&input, &[2], 42, 0).is_err());
		assert!(
			AugmentationConfig {
				rotation_turns: f32::NAN,
				..config
			}
			.prepare_evaluation(&input)
			.is_err()
		);
		assert!(
			AugmentationConfig { width: 0, ..config }
				.prepare_evaluation(&input)
				.is_err()
		);
		assert!(
			AugmentationConfig {
				width: u32::MAX,
				..config
			}
			.prepare_evaluation(&input)
			.is_err()
		);

		let result = config.prepare_training(&input, &[2, 9], 42, 0)?;
		assert_eq!(result.as_matrix().shape(), [2, 1, 4, 6]);
		let rows = result.as_matrix().read_f32()?;
		let reverse = config
			.prepare_training(&reordered, &[9, 2], 42, 0)?
			.as_matrix()
			.read_f32()?;
		let single = config
			.prepare_training(&image(first.clone())?, &[2], 42, 0)?
			.as_matrix()
			.read_f32()?;
		assert_eq!(&rows[..24], &reverse[24..]);
		assert_eq!(&rows[24..], &reverse[..24]);
		assert_eq!(&rows[..24], &single);
		assert_ne!(
			rows,
			config
				.prepare_training(&input, &[2, 9], 42, 1)?
				.as_matrix()
				.read_f32()?,
		);

		// For equal extents, eval applies only the affine normalization. This
		// independently checks pixel order, and a forced training flip checks
		// that the preprocessing mode gates geometry.
		let config = AugmentationConfig {
			width: 7,
			height: 5,
			horizontal_flip_probability: 1.,
			vertical_flip_probability: 0.,
			rotation_turns: 0.,
			..config
		};
		let single = Image::new(
			first.reshape([1, 5, 7])?,
			ImageLayout::Chw,
			ImageFormat::Gray,
		)?;
		let evaluation = config.prepare_evaluation(&single)?;
		let training = config.prepare_training(&single, &[2], 42, 0)?;
		assert_eq!(training.layout(), ImageLayout::Chw);
		assert_eq!(evaluation.layout(), ImageLayout::Chw);
		let evaluation = evaluation.as_matrix().read_f32()?;
		let training = training.as_matrix().read_f32()?;
		for y in 0..5 {
			for x in 0..7 {
				let expected = (values[y * 7 + x] - 0.25) / 0.5;
				assert!((evaluation[y * 7 + x] - expected).abs() < 1e-6);
				assert!((training[y * 7 + 6 - x] - expected).abs() < 1e-6);
			}
		}
		Ok(())
	}
);

#[test]
fn sampled_boxes_clip_and_keep_metadata() -> oa::Result<()> {
	use oa::image::{AugmentationPipeline, AugmentationTransform};
	use oa::vision::Detection;
	let recipe = AugmentationPipeline::new([AugmentationTransform::RandomCrop {
		width: 4,
		height: 4,
	}])?;
	assert!(recipe.sample(3, 4, None).is_err());
	let sample = recipe.sample(8, 4, None)?;
	assert_eq!(sample.output_extent(), [4, 4]);
	let object = Detection {
		center_x: 0.25,
		center_y: 0.5,
		width: 0.25,
		height: 0.5,
		class_id: 7,
		confidence: 0.9,
		track_id: 41,
		color_rgba: 0x112233ff,
	};
	let dropped = Detection {
		center_x: 0.125,
		width: 0.25,
		..object
	};
	assert_eq!(
		sample.apply_boxes(&[dropped, object])?,
		[Detection {
			center_x: 0.125,
			width: 0.25,
			..object
		}]
	);
	assert!(
		sample
			.apply_boxes(&[Detection {
				width: f32::NAN,
				..object
			}])
			.is_err()
	);
	Ok(())
}

test_vk!(sampled_flip_keeps_image_and_boxes_aligned, runtime, {
	use oa::image::{
		AugmentationPipeline, AugmentationSample, AugmentationTransform, InterpolationMode,
	};
	use oa::vision::Detection;

	let image = Image::new(
		Matrix::new_from_f32_on(&runtime, [1, 1, 2, 4], &[1., 1., 0., 0., 1., 1., 0., 0.])?,
		ImageLayout::Nchw,
		ImageFormat::Gray,
	)?;
	let object = Detection {
		center_x: 0.25,
		center_y: 0.5,
		width: 0.5,
		height: 1.,
		class_id: 3,
		..Detection::default()
	};
	let pipeline = AugmentationPipeline::new([
		AugmentationTransform::Resize {
			width: 8,
			height: 2,
			interpolation: InterpolationMode::Nearest,
		},
		AugmentationTransform::RandomFlip {
			horizontal: 1.,
			vertical: 0.,
		},
	])?;
	let training = pipeline.sample(
		4,
		2,
		Some(AugmentationSample {
			seed: 3,
			epoch: 5,
			id: 8,
		}),
	)?;
	let evaluation = pipeline.sample(4, 2, None)?;
	let left = [1., 1., 1., 1., 0., 0., 0., 0.];
	let right = [0., 0., 0., 0., 1., 1., 1., 1.];
	assert_eq!(
		training.apply_image(&image)?.as_matrix().read_f32()?,
		[right, right].concat()
	);
	assert_eq!(
		evaluation.apply_image(&image)?.as_matrix().read_f32()?,
		[left, left].concat()
	);
	assert_eq!(
		training.apply_boxes(&[object])?,
		[Detection {
			center_x: 0.75,
			..object
		}]
	);
	assert_eq!(evaluation.apply_boxes(&[object])?, [object]);
	assert!(
		training
			.apply_image(&training.apply_image(&image)?)
			.is_err()
	);
	Ok(())
});

test_vk!(
	sampled_rotation_preserves_mask_labels_and_aligns_boxes,
	runtime,
	{
		use oa::image::{
			AugmentationPipeline, AugmentationSample, AugmentationTransform, NormalizationConfig,
		};
		use oa::vision::Detection;
		let recipe = AugmentationPipeline::new([
			AugmentationTransform::RandomRotation { turns: 0.2 },
			AugmentationTransform::Normalize(NormalizationConfig {
				mean: [1.; 3],
				std: [2.; 3],
			}),
		])?;
		let resize = AugmentationPipeline::new([AugmentationTransform::Resize {
			width: 2,
			height: 1,
			interpolation: oa::image::InterpolationMode::Bilinear,
		}])?
		.sample(3, 1, None)?;
		let row = Image::new(
			Matrix::new_from_f32_on(&runtime, [1, 1, 1, 3], &[4., 7., 9.])?,
			ImageLayout::Nchw,
			ImageFormat::Gray,
		)?;
		assert_eq!(
			resize.apply_mask(&row, 255.)?.as_matrix().read_f32()?,
			[4., 9.]
		);
		let shape = [1, 1, 32, 32];
		let mask: Vec<_> = (0..1024)
			.map(|i| {
				if (5..15).contains(&(i % 32)) && (10..20).contains(&(i / 32)) {
					7.
				} else {
					0.
				}
			})
			.collect();
		let mask = Image::new(
			Matrix::new_from_f32_on(&runtime, shape, &mask)?,
			ImageLayout::Nchw,
			ImageFormat::Gray,
		)?;
		let sample = recipe.sample(
			32,
			32,
			Some(AugmentationSample {
				seed: 42,
				epoch: 0,
				id: 2,
			}),
		)?;
		let warped = sample.apply_mask(&mask, 255.)?.as_matrix().read_f32()?;
		assert!(warped.contains(&255.));
		assert!(warped.iter().all(|value| matches!(*value, 0. | 7. | 255.)));
		let detection = Detection {
			center_x: 10. / 32.,
			center_y: 15. / 32.,
			width: 10. / 32.,
			height: 10. / 32.,
			..Detection::default()
		};
		let boxes = sample.apply_boxes(&[detection])?;
		assert_eq!(boxes.len(), 1);
		let b = boxes[0];
		let mut object_pixels = 0;
		for (index, label) in warped.iter().enumerate() {
			if *label == 7. {
				object_pixels += 1;
				let x = (index % 32) as f32 + 0.5;
				let y = (index / 32) as f32 + 0.5;
				assert!((x - b.center_x * 32.).abs() <= b.width * 16. + 1e-4);
				assert!((y - b.center_y * 32.).abs() <= b.height * 16. + 1e-4);
			}
		}
		assert!((90..=110).contains(&object_pixels));
		assert_ne!(b.center_x, detection.center_x);
		Ok(())
	}
);

test_vk!(
	ordered_augmentation_batches_match_independent_rows,
	runtime,
	{
		use oa::image::{AugmentationPipeline, AugmentationSample, AugmentationTransform as Transform};
		let source = gradient(&runtime, 11, 9)?;
		let batch = Image::new(
			oa::matrix::concat(&[source.as_matrix().clone(), source.as_matrix().clone()], 0)?,
			ImageLayout::Nchw,
			ImageFormat::Gray,
		)?;
		let recipe = AugmentationPipeline::new([
			Transform::RandomCrop {
				width: 9,
				height: 7,
			},
			Transform::RandomFlip {
				horizontal: 0.5,
				vertical: 0.5,
			},
			Transform::RandomRotation { turns: 0.2 },
		])?;
		let keys = [
			AugmentationSample {
				seed: 42,
				epoch: 5,
				id: 8,
			},
			AugmentationSample {
				seed: 42,
				epoch: 5,
				id: 101,
			},
		];
		runtime.checkpoint()?.wait()?;
		let (plan, batched) = runtime.capture(|| recipe.prepare_batch(&batch, Some(&keys)))?;
		assert!(plan.semantic_graph().operations().len() <= 3);
		runtime.submit(&plan)?.wait()?;
		let values = batched.as_matrix().read_f32()?;
		let (rows, remainder) = values.as_chunks::<63>();
		assert!(remainder.is_empty());
		for (key, actual) in keys.into_iter().zip(rows) {
			let expected = recipe
				.sample(11, 9, Some(key))?
				.apply_image(&source)?
				.as_matrix()
				.read_f32()?;
			assert!(
				actual
					.iter()
					.zip(expected)
					.all(|(a, b)| (a - b).abs() < 1e-6)
			);
		}
		let reversed = recipe
			.prepare_batch(&batch, Some(&[keys[1], keys[0]]))?
			.as_matrix()
			.read_f32()?;
		assert_eq!(&values[..63], &reversed[63..]);
		assert_eq!(&values[63..], &reversed[..63]);
		Ok(())
	}
);
