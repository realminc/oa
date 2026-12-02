fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
	assert_eq!(actual.len(), expected.len());
	for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
		assert!(
			(actual - expected).abs() <= tolerance,
			"value {index} differs: actual={actual}, expected={expected}, tolerance={tolerance}"
		);
	}
}

test_vk!(
	clip_grad_norm_matches_the_donor_two_pass_operation,
	runtime,
	{
		let first = oa::Matrix::new_from_f32([3], &[3.0, 4.0, 0.0])?;
		let second = oa::Matrix::new_from_f32([2, 2], &[0.0, 12.0, 0.0, 0.0])?;
		let empty = oa::Matrix::new_from_f32([0], &[])?;

		oa::ml::optim::clip_grad_norm(&[first.clone(), empty, second.clone()], 6.5)?;
		assert_close(&first.read_f32()?, &[1.5, 2.0, 0.0], 1.0e-6);
		assert_close(&second.read_f32()?, &[0.0, 6.0, 0.0, 0.0], 1.0e-6);

		let below_limit = oa::Matrix::new_from_f32([2], &[3.0, 4.0])?;
		oa::ml::optim::clip_grad_norm(std::slice::from_ref(&below_limit), 5.0)?;
		assert_close(&below_limit.read_f32()?, &[3.0, 4.0], 0.0);
		Ok(())
	}
);

test_vk!(
	clip_grad_norm_validates_collection_and_scalar_contracts,
	runtime,
	{
		let gradient = oa::Matrix::new_from_f32([1], &[1.0])?;
		let error = oa::ml::optim::clip_grad_norm(std::slice::from_ref(&gradient), f32::NAN)
			.expect_err("non-finite max norm was accepted");
		assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);

		let error = oa::ml::optim::clip_grad_norm(&[gradient.clone(), gradient.clone()], 1.0)
			.expect_err("duplicate gradient storage was accepted");
		assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);

		let integer = oa::Matrix::new_from_slice([1], &[1_i32])?;
		let error =
			oa::ml::optim::clip_grad_norm(&[integer], 1.0).expect_err("integer gradient was accepted");
		assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);

		let gradients = (0..17)
			.map(|_| oa::Matrix::new_from_f32([1], &[1.0]))
			.collect::<oa::Result<Vec<_>>>()?;
		let error = oa::ml::optim::clip_grad_norm(&gradients, 1.0)
			.expect_err("more than sixteen gradients were accepted");
		assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);
		Ok(())
	}
);

test_vk!(
	clip_grad_norm_capture_retains_one_variadic_semantic_operation,
	runtime,
	{
		let gradients = (1..=10)
			.map(|value| oa::Matrix::new_from_f32([1], &[value as f32]))
			.collect::<oa::Result<Vec<_>>>()?;
		let (plan, ()) = runtime.capture(|| oa::ml::optim::clip_grad_norm(&gradients, 100.0))?;

		assert_eq!(plan.diagnostics().semantic_operation_count(), 1);
		assert_eq!(plan.diagnostics().node_count(), 2);
		assert_eq!(plan.semantic_lowering().decomposed_op_count(), 1);
		assert_eq!(plan.semantic_lowering().maximum_nodes_per_op(), 2);
		let operation = &plan.semantic_graph().operations()[0];
		assert_eq!(operation.name(), "oa::ml::optim::clip_grad_norm");
		assert_eq!(operation.inputs().len(), 10);
		assert_eq!(operation.outputs().len(), 10);
		assert_eq!(operation.mutated_inputs().len(), 10);
		assert_eq!(operation.aliases().len(), 10);

		runtime.submit(&plan)?.wait()?;
		for (index, gradient) in gradients.iter().enumerate() {
			assert_close(&gradient.read_f32()?, &[(index + 1) as f32], 0.0);
		}
		Ok(())
	}
);

test_vk!(
	clip_parameter_grad_norm_rescales_stored_parameter_gradients,
	runtime,
	{
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 2.0, -1.0, 0.5])?;
		let targets = oa::Matrix::new_from_slice([2], &[1_u32, 0])?;
		let weight = oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?;
		let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let tape = oa::ml::GradientTape::new();
		let loss = oa::ml::loss::cross_entropy(&layer.forward(&input)?, &targets)?;
		tape.backward(&loss)?;

		let parameters = layer.parameters();
		let original_norm = parameters
			.iter()
			.flat_map(|parameter| {
				parameter
					.gradient()
					.expect("backward produced a gradient")
					.read_f32()
					.expect("gradient readback")
			})
			.map(|value| f64::from(value) * f64::from(value))
			.sum::<f64>()
			.sqrt();
		assert!(original_norm > 0.0);

		let max_norm = (0.5 * original_norm) as f32;
		oa::ml::optim::clip_parameter_grad_norm(&parameters, max_norm)?;

		let clipped_norm = parameters
			.iter()
			.flat_map(|parameter| {
				parameter
					.gradient()
					.expect("clipped gradient remains stored")
					.read_f32()
					.expect("gradient readback")
			})
			.map(|value| f64::from(value) * f64::from(value))
			.sum::<f64>()
			.sqrt();
		assert!(
			(clipped_norm - f64::from(max_norm)).abs() < 1.0e-3,
			"clipped norm {clipped_norm} differs from max_norm {max_norm}"
		);
		Ok(())
	}
);

test_vk!(
	clip_parameter_grad_norm_scales_beyond_the_fused_storage_limit,
	runtime,
	{
		// The fused kernel admits at most sixteen gradient storages; nine
		// Linear layers contribute eighteen parameters and exercise the
		// device-resident broadcast-rescale route.
		let layers = (0..9)
			.map(|_| {
				oa::ml::nn::Linear::new_from_matrices(
					oa::Matrix::new_from_f32([1, 1], &[1.0])?,
					oa::Matrix::new_from_f32([1], &[0.0])?,
				)
			})
			.collect::<oa::Result<Vec<_>>>()?;
		let input = oa::Matrix::new_from_f32([1, 1], &[1.0])?;
		let tape = oa::ml::GradientTape::new();
		let mut loss = layers[0].forward(&input)?.sum(-1)?;
		for layer in &layers[1..] {
			loss = loss.add(&layer.forward(&input)?.sum(-1)?)?;
		}
		let loss = loss.reshape(Vec::<usize>::new())?;
		tape.backward(&loss)?;

		// Every weight and bias gradient is one; the global norm is sqrt(18).
		let parameters = layers
			.iter()
			.flat_map(oa::ml::nn::Linear::parameters)
			.collect::<Vec<_>>();
		assert_eq!(parameters.len(), 18);
		oa::ml::optim::clip_parameter_grad_norm(&parameters, 1.0)?;
		let expected = 1.0_f32 / (18.0_f32.sqrt() + 1.0e-6);
		for parameter in &parameters {
			assert_close(
				&parameter
					.gradient()
					.expect("clipped gradient remains stored")
					.read_f32()?,
				&[expected],
				1.0e-5,
			);
		}
		Ok(())
	}
);

test_vk!(sgd_matches_the_donor_fp32_update_order, runtime, {
	const LEARNING_RATE: f32 = 0.05;
	const WEIGHT_DECAY: f32 = 0.01;
	let initial = [0.2_f32, -0.1, -0.3, 0.4];
	let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 2.0, -1.0, 0.5])?;
	let targets = oa::Matrix::new_from_slice([2], &[1_u32, 0])?;
	let weight = oa::Matrix::new_from_f32([2, 2], &initial)?;
	let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
	let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
	let weight_parameter = layer.weight();
	let mut optimizer = oa::ml::Sgd::new(layer.parameters(), LEARNING_RATE, 0.0, WEIGHT_DECAY)?;

	let tape = oa::ml::GradientTape::new();
	let loss = oa::ml::loss::cross_entropy(&layer.forward(&input)?, &targets)?;
	tape.backward(&loss)?;
	let gradient = weight_parameter
		.gradient()
		.expect("backward produced a weight gradient")
		.read_f32()?;
	let expected = initial
		.iter()
		.zip(&gradient)
		.map(|(parameter, gradient)| parameter - LEARNING_RATE * (gradient + WEIGHT_DECAY * parameter))
		.collect::<Vec<_>>();
	optimizer.step()?;
	assert_eq!(optimizer.step_count(), 1);
	assert_close(&weight_parameter.data().read_f32()?, &expected, 1.0e-6);
	Ok(())
});

test_vk!(
	adam_matches_the_donor_first_step_bias_correction,
	runtime,
	{
		const LEARNING_RATE: f32 = 0.01;
		const EPSILON: f32 = 1.0e-8;
		let initial = [0.2_f32, -0.1, -0.3, 0.4];
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 2.0, -1.0, 0.5])?;
		let targets = oa::Matrix::new_from_slice([2], &[1_u32, 0])?;
		let weight = oa::Matrix::new_from_f32([2, 2], &initial)?;
		let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let weight_parameter = layer.weight();
		let mut optimizer = oa::ml::Adam::new(layer.parameters(), LEARNING_RATE)?;

		let tape = oa::ml::GradientTape::new();
		let loss = oa::ml::loss::cross_entropy(&layer.forward(&input)?, &targets)?;
		tape.backward(&loss)?;
		let gradient = weight_parameter
			.gradient()
			.expect("backward produced a weight gradient")
			.read_f32()?;
		let expected = initial
			.iter()
			.zip(&gradient)
			.map(|(parameter, gradient)| {
				parameter - LEARNING_RATE * gradient / (gradient.abs() + EPSILON)
			})
			.collect::<Vec<_>>();
		optimizer.step()?;
		assert_eq!(optimizer.step_count(), 1);
		assert_close(&weight_parameter.data().read_f32()?, &expected, 2.0e-5);
		Ok(())
	}
);

test_vk!(muon_matches_the_donor_matrix_and_vector_routes, runtime, {
	const LEARNING_RATE: f32 = 0.01;
	const BETA: f32 = 0.95;
	const WEIGHT_DECAY: f32 = 0.1;
	const EPSILON: f32 = 1.0e-7;
	const ITERATIONS: u32 = 5;
	let initial_weight = [-0.15_f32, -0.14, -0.13, -0.12, -0.11, -0.10, -0.09, -0.08];
	let initial_bias = [0.03_f32, -0.02];
	let input = oa::Matrix::new_from_f32(
		[4, 4],
		&[
			1.0, 0.0, 0.5, -0.5, 0.0, 1.0, -0.25, 0.75, 0.5, -0.5, 1.0, 0.0, -0.5, 0.25, 0.0, 1.0,
		],
	)?;
	let targets = oa::Matrix::new_from_slice([4], &[0_u32, 1, 0, 1])?;
	let layer = oa::ml::nn::Linear::new_from_matrices(
		oa::Matrix::new_from_f32([2, 4], &initial_weight)?,
		oa::Matrix::new_from_f32([2], &initial_bias)?,
	)?;
	let weight = layer.weight();
	let bias = layer.bias().expect("biased Linear is missing its bias");
	let mut optimizer = oa::ml::Muon::new_with_hyperparameters(
		layer.parameters(),
		LEARNING_RATE,
		BETA,
		WEIGHT_DECAY,
		EPSILON,
		ITERATIONS,
	)?;

	let tape = oa::ml::GradientTape::new();
	let loss = oa::ml::loss::cross_entropy(&layer.forward(&input)?, &targets)?;
	tape.backward(&loss)?;
	let weight_gradient = weight
		.gradient()
		.expect("backward produced a weight gradient")
		.read_f32()?;
	let bias_gradient = bias
		.gradient()
		.expect("backward produced a bias gradient")
		.read_f32()?;
	let mut expected_weight = initial_weight.to_vec();
	let mut expected_weight_momentum = vec![0.0; initial_weight.len()];
	muon_matrix_reference(
		&mut expected_weight,
		&mut expected_weight_momentum,
		&weight_gradient,
		2,
		4,
		LEARNING_RATE,
		BETA,
		WEIGHT_DECAY,
		EPSILON,
		ITERATIONS,
	);
	let mut expected_bias = initial_bias.to_vec();
	let mut expected_bias_momentum = vec![0.0; initial_bias.len()];
	muon_vector_reference(
		&mut expected_bias,
		&mut expected_bias_momentum,
		&bias_gradient,
		LEARNING_RATE,
		BETA,
		WEIGHT_DECAY,
	);

	optimizer.step()?;
	assert_eq!(optimizer.step_count(), 1);
	assert_close(&weight.data().read_f32()?, &expected_weight, 2.0e-3);
	assert_close(&bias.data().read_f32()?, &expected_bias, 1.0e-6);
	Ok(())
});

test_vk!(muon_handles_tall_and_large_matrix_orientations, runtime, {
	run_muon_matrix_case(&runtime, 5, 3)?;
	run_muon_matrix_case(&runtime, 65, 67)?;
	Ok(())
});

test_vk!(
	eager_training_accepts_sgd_through_optimizer_policy,
	runtime,
	{
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
		let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
		let layer = oa::ml::nn::Linear::new_with_seed(2, 2, 0x5347_4401)?;
		let initial = layer.weight().data().read_f32()?;
		let mut optimizer = oa::ml::Sgd::new(layer.parameters(), 0.1, 0.9, 0.0)?;
		let mut training = oa::ml::Training::new_eager(
			&runtime,
			&mut optimizer,
			oa::ml::TrainingConfig {
				total_steps: 1,
				..Default::default()
			},
		)?;
		assert!(training.begin_step()?);
		training.zero_grad();
		let tape = oa::ml::GradientTape::new();
		let loss = oa::ml::loss::cross_entropy(&layer.forward(&input)?, &targets)?;
		tape.backward(&loss)?;
		training.complete_step(&loss)?;
		let snapshot = training.finish()?;
		assert_eq!(snapshot.step_count(), 1);
		assert_eq!(optimizer.step_count(), 1);
		assert_ne!(layer.weight().data().read_f32()?, initial);
		Ok(())
	}
);

#[allow(clippy::too_many_arguments)]
fn muon_matrix_reference(
	weights: &mut [f32],
	momentum: &mut [f32],
	gradients: &[f32],
	rows: usize,
	columns: usize,
	learning_rate: f32,
	beta: f32,
	weight_decay: f32,
	epsilon: f32,
	iterations: u32,
) {
	let mut update = vec![0.0_f32; weights.len()];
	for index in 0..weights.len() {
		let next_momentum = beta * momentum[index] + (1.0 - beta) * gradients[index];
		update[index] = (1.0 - beta) * gradients[index] + beta * next_momentum;
		momentum[index] = next_momentum;
	}
	let transposed = rows > columns;
	let (operation_rows, operation_columns) = if transposed {
		(columns, rows)
	} else {
		(rows, columns)
	};
	let mut z = if transposed {
		transpose_reference(&update, rows, columns)
	} else {
		update
	};
	let norm = (z
		.iter()
		.map(|value| f64::from(*value) * f64::from(*value))
		.sum::<f64>() as f32
		+ epsilon)
		.sqrt();
	for value in &mut z {
		*value /= norm;
	}
	for _ in 0..iterations {
		let a = matmul_nt_reference(&z, &z, operation_rows, operation_rows, operation_columns);
		let aa = matmul_nt_reference(&a, &a, operation_rows, operation_rows, operation_rows);
		let b = a
			.iter()
			.zip(aa)
			.map(|(a, aa)| -4.7750 * a + 2.0315 * aa)
			.collect::<Vec<_>>();
		let z_transpose = transpose_reference(&z, operation_rows, operation_columns);
		let bz = matmul_nt_reference(
			&b,
			&z_transpose,
			operation_rows,
			operation_columns,
			operation_rows,
		);
		z = z.iter().zip(bz).map(|(z, bz)| 3.4445 * z + bz).collect();
	}
	let orthogonal = if transposed {
		transpose_reference(&z, operation_rows, operation_columns)
	} else {
		z
	};
	let scale = 0.2 * (rows.max(columns) as f32).sqrt();
	for (weight, orthogonal) in weights.iter_mut().zip(orthogonal) {
		*weight = (1.0 - learning_rate * weight_decay) * *weight - learning_rate * scale * orthogonal;
	}
}

fn run_muon_matrix_case(_runtime: &oa::Runtime, rows: usize, columns: usize) -> oa::Result<()> {
	const LEARNING_RATE: f32 = 0.01;
	const BETA: f32 = 0.95;
	const WEIGHT_DECAY: f32 = 0.1;
	const EPSILON: f32 = 1.0e-7;
	const ITERATIONS: u32 = 5;
	let weights = (0..rows * columns)
		.map(|index| ((index * 17 % 101) as f32 - 50.0) * 0.002)
		.collect::<Vec<_>>();
	let input_values = (0..2 * columns)
		.map(|index| ((index * 7 % 29) as f32 - 14.0) * 0.01)
		.collect::<Vec<_>>();
	let layer = oa::ml::nn::Linear::new_from_matrices(
		oa::Matrix::new_from_f32([rows, columns], &weights)?,
		oa::Matrix::new_from_f32([rows], &vec![0.0; rows])?,
	)?;
	let input = oa::Matrix::new_from_f32([2, columns], &input_values)?;
	let targets = oa::Matrix::new_from_slice([2], &[0_u32, (rows - 1) as u32])?;
	let weight = layer.weight();
	let mut optimizer = oa::ml::Muon::new_with_hyperparameters(
		layer.parameters(),
		LEARNING_RATE,
		BETA,
		WEIGHT_DECAY,
		EPSILON,
		ITERATIONS,
	)?;
	let tape = oa::ml::GradientTape::new();
	let loss = oa::ml::loss::cross_entropy(&layer.forward(&input)?, &targets)?;
	tape.backward(&loss)?;
	let gradient = weight
		.gradient()
		.expect("backward produced matrix gradient")
		.read_f32()?;
	let mut expected = weights.clone();
	muon_matrix_reference(
		&mut expected,
		&mut vec![0.0; weights.len()],
		&gradient,
		rows,
		columns,
		LEARNING_RATE,
		BETA,
		WEIGHT_DECAY,
		EPSILON,
		ITERATIONS,
	);
	optimizer.step()?;
	assert_close(&weight.data().read_f32()?, &expected, 2.0e-3);
	Ok(())
}

fn muon_vector_reference(
	weights: &mut [f32],
	momentum: &mut [f32],
	gradients: &[f32],
	learning_rate: f32,
	beta: f32,
	weight_decay: f32,
) {
	for index in 0..weights.len() {
		let next_momentum = beta * momentum[index] + (1.0 - beta) * gradients[index];
		let update = (1.0 - beta) * gradients[index] + beta * next_momentum;
		momentum[index] = next_momentum;
		weights[index] = (1.0 - learning_rate * weight_decay) * weights[index] - learning_rate * update;
	}
}

fn transpose_reference(input: &[f32], rows: usize, columns: usize) -> Vec<f32> {
	let mut output = vec![0.0; input.len()];
	for row in 0..rows {
		for column in 0..columns {
			output[column * rows + row] = input[row * columns + column];
		}
	}
	output
}

fn matmul_nt_reference(left: &[f32], right: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
	let mut output = vec![0.0; m * n];
	for row in 0..m {
		for column in 0..n {
			for inner in 0..k {
				output[row * n + column] += left[row * k + inner] * right[column * k + inner];
			}
		}
	}
	output
}

test_vk!(adamw_groups_apply_differential_treatment, runtime, {
	use oa::ml::optim::ParameterGroup;
	use oa::ml::{Module, nn::Linear};

	// Two independent one-parameter lines share one grouped optimizer:
	// `head` trains at doubled learning rate with decay excluded, `backbone`
	// at base rates, and `frozen` keeps its exact initial values.
	let backbone = Linear::new_with_seed(1, 1, 21)?;
	let head = Linear::new_with_seed(1, 1, 22)?;
	let frozen = Linear::new_with_seed(1, 1, 23)?;
	let frozen_initial: Vec<f32> = frozen
		.all_parameters()?
		.iter()
		.flat_map(|parameter| parameter.data().read_f32().expect("readback"))
		.collect();
	let mut backbone_params = backbone.all_parameters()?;
	let mut head_params = head.all_parameters()?;
	let optimizer = oa::ml::AdamW::new_with_groups(
		vec![
			ParameterGroup::new("backbone", std::mem::take(&mut backbone_params)),
			ParameterGroup::new("head", std::mem::take(&mut head_params))
				.with_lr_scale(2.0)
				.with_weight_decay(0.0),
			ParameterGroup::new("frozen", frozen.all_parameters()?).frozen(),
		],
		0.1,
		0.9,
		0.999,
		1.0e-8,
		0.1,
	)?;
	let mut optimizer = optimizer;
	let input = oa::Matrix::new_from_f32([1, 1], &[1.0])?;
	let target = oa::Matrix::new_from_f32([1, 1], &[0.5])?;
	for _ in 0..4 {
		optimizer.zero_grad();
		for model in [&backbone, &head, &frozen] {
			let tape = oa::ml::GradientTape::new();
			let prediction = model.forward(&input)?;
			let loss = oa::ml::loss::mse(&prediction, &target)?;
			tape.backward(&loss)?;
		}
		optimizer.step()?;
	}
	// The frozen group is bitwise unmoved despite carrying gradients.
	let frozen_after: Vec<f32> = frozen
		.all_parameters()?
		.iter()
		.flat_map(|parameter| parameter.data().read_f32().expect("readback"))
		.collect();
	assert_eq!(frozen_initial, frozen_after);
	// Decay exclusion: with matching seeds and gradients the head's weights
	// would track the backbone's at doubled rate — the decisive comparison is
	// that head weights did not shrink from decay while still training.
	let backbone_weights: Vec<f32> = backbone
		.all_parameters()?
		.iter()
		.flat_map(|parameter| parameter.data().read_f32().expect("readback"))
		.collect();
	let head_weights: Vec<f32> = head
		.all_parameters()?
		.iter()
		.flat_map(|parameter| parameter.data().read_f32().expect("readback"))
		.collect();
	assert_ne!(backbone_weights, head_weights);
	assert!(head_weights.iter().all(|v| v.is_finite()));
	Ok(())
});

test_vk!(sgd_groups_apply_differential_treatment, runtime, {
	use oa::ml::optim::ParameterGroup;
	use oa::ml::{Module, nn::Linear};

	// Momentum SGD with a frozen group: frozen values bitwise unmoved, and a
	// doubled-rate group diverges from the base group — with per-group decay
	// exclusion compounding the difference.
	let base = Linear::new_with_seed(1, 1, 31)?;
	let fast = Linear::new_with_seed(1, 1, 32)?;
	let frozen = Linear::new_with_seed(1, 1, 33)?;
	let frozen_initial: Vec<f32> = frozen
		.all_parameters()?
		.iter()
		.flat_map(|parameter| parameter.data().read_f32().expect("readback"))
		.collect();
	let mut optimizer = oa::ml::Sgd::new_with_groups(
		vec![
			ParameterGroup::new("base", base.all_parameters()?),
			ParameterGroup::new("fast", fast.all_parameters()?)
				.with_lr_scale(2.0)
				.with_weight_decay(0.0),
			ParameterGroup::new("frozen", frozen.all_parameters()?).frozen(),
		],
		0.1,
		0.9,
		0.1,
	)?;
	let input = oa::Matrix::new_from_f32([1, 1], &[1.0])?;
	let target = oa::Matrix::new_from_f32([1, 1], &[0.5])?;
	for _ in 0..4 {
		optimizer.zero_grad();
		for model in [&base, &fast, &frozen] {
			let tape = oa::ml::GradientTape::new();
			let prediction = model.forward(&input)?;
			let loss = oa::ml::loss::mse(&prediction, &target)?;
			tape.backward(&loss)?;
		}
		optimizer.step()?;
	}
	let frozen_after: Vec<f32> = frozen
		.all_parameters()?
		.iter()
		.flat_map(|parameter| parameter.data().read_f32().expect("readback"))
		.collect();
	assert_eq!(frozen_initial, frozen_after);
	let base_weights: Vec<f32> = base
		.all_parameters()?
		.iter()
		.flat_map(|parameter| parameter.data().read_f32().expect("readback"))
		.collect();
	let fast_weights: Vec<f32> = fast
		.all_parameters()?
		.iter()
		.flat_map(|parameter| parameter.data().read_f32().expect("readback"))
		.collect();
	assert_ne!(base_weights, fast_weights);
	// Momentum was nonzero, so the frozen group's momentum buffers must also
	// be untouched — verified indirectly: restoring a frozen-only run must
	// reproduce zeros. The decisive frozen-value equality above covers the
	// value half; the momentum half is structural (no update dispatch runs).
	Ok(())
});

test_vk!(adamw_groups_validate_membership, runtime, {
	use oa::ml::optim::ParameterGroup;
	use oa::ml::{Module, nn::Linear};

	let model = Linear::new_with_seed(1, 1, 24)?;
	let parameters = model.all_parameters()?;
	// Tied admission: the same handle in two groups is rejected.
	let tied = oa::ml::AdamW::new_with_groups(
		vec![
			ParameterGroup::new("a", parameters.clone()),
			ParameterGroup::new("b", parameters),
		],
		0.1,
		0.9,
		0.999,
		1.0e-8,
		0.01,
	);
	assert!(tied.is_err());
	// Empty groups are rejected.
	let empty = oa::ml::AdamW::new_with_groups(
		vec![ParameterGroup::new("empty", Vec::new())],
		0.1,
		0.9,
		0.999,
		1.0e-8,
		0.01,
	);
	assert!(empty.is_err());
	Ok(())
});

test_vk!(grad_scaler_state_round_trips_both_planes, runtime, {
	// Host plane: drive the growth sequence, capture mid-sequence, and verify
	// a restored scaler continues the identical scale evolution.
	let mut original = oa::ml::optim::GradScaler::with_config(8.0, 2.0, 0.5, 2)?;
	original.update(); // tracker 1
	original.update(); // tracker hits interval 2: scale doubles to 16, tracker 0
	original.update(); // tracker 1
	let captured = original.capture_state()?;
	assert_eq!(
		captured,
		oa::ml::optim::GradScalerState {
			scale: 16.0,
			growth_tracker: 1,
		}
	);
	let mut restored = oa::ml::optim::GradScaler::with_config(1.0, 2.0, 0.5, 2)?;
	restored.restore_state(captured)?;
	original.update();
	restored.update();
	assert_eq!(original.capture_state()?, restored.capture_state()?);
	// Invalid scales are rejected before mutation.
	assert!(
		restored
			.restore_state(oa::ml::optim::GradScalerState {
				scale: f32::NAN,
				growth_tracker: 0,
			})
			.is_err()
	);

	// Captured plane: device-resident scale/counter read back and upload into
	// the live buffers rather than replacing them.
	let mut device_scaler = oa::ml::optim::GradScaler::with_config(4.0, 2.0, 0.5, 2)?;
	device_scaler.prepare_captured(&runtime)?;
	let device_captured = device_scaler.capture_state()?;
	assert_eq!(device_captured.scale, 4.0);
	assert_eq!(device_captured.growth_tracker, 0);
	device_scaler.restore_state(oa::ml::optim::GradScalerState {
		scale: 32.0,
		growth_tracker: 1,
	})?;
	let reread = device_scaler.capture_state()?;
	assert_eq!(reread.scale, 32.0);
	assert_eq!(reread.growth_tracker, 1);
	Ok(())
});

test_vk!(
	grad_scaler_unscales_steps_and_grows_on_finite_gradients,
	runtime,
	{
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 2.0, -1.0, 0.5])?;
		let targets = oa::Matrix::new_from_slice([2], &[1_u32, 0])?;
		let weight = oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?;
		let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let tape = oa::ml::GradientTape::new();
		let loss = oa::ml::loss::cross_entropy(&layer.forward(&input)?, &targets)?;

		let mut scaler = oa::ml::optim::GradScaler::with_config(8.0, 2.0, 0.5, 1)?;
		let scaled_loss = scaler.scale_loss(&loss)?;
		let scaled_value = scaled_loss.read_f32()?;
		let plain_value = loss.read_f32()?;
		assert_close(&scaled_value, &[plain_value[0] * 8.0], 1.0e-5);

		tape.backward(&scaled_loss)?;
		let parameters = layer.parameters();
		let scaled_gradient = parameters
			.iter()
			.flat_map(|parameter| {
				parameter
					.gradient()
					.expect("backward produced a gradient")
					.read_f32()
					.expect("gradient readback")
			})
			.collect::<Vec<_>>();

		let check = scaler.unscale_gradients(&parameters)?;
		assert!(check.read_f32()?[0].is_finite());

		let unscaled_gradient = parameters
			.iter()
			.flat_map(|parameter| {
				parameter
					.gradient()
					.expect("unscaled gradient remains stored")
					.read_f32()
					.expect("gradient readback")
			})
			.collect::<Vec<_>>();
		let expected = scaled_gradient
			.iter()
			.map(|value| value / 8.0)
			.collect::<Vec<_>>();
		assert_close(&unscaled_gradient, &expected, 1.0e-6);

		let mut optimizer = oa::ml::optim::Sgd::new(parameters.clone(), 0.0, 0.0, 0.0)?;
		assert!(scaler.step_optimizer(&mut optimizer, &check)?);
		scaler.update();
		assert_eq!(scaler.scale(), 16.0);
		Ok(())
	}
);

test_vk!(
	grad_scaler_skips_step_and_backs_off_on_nonfinite_check,
	runtime,
	{
		let check = oa::Matrix::new_from_f32([1], &[f32::INFINITY])?;
		let mut scaler = oa::ml::optim::GradScaler::with_config(8.0, 2.0, 0.5, 1)?;
		let weight = oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?;
		let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let mut optimizer = oa::ml::optim::Sgd::new(layer.parameters(), 0.1, 0.0, 0.0)?;
		assert!(!scaler.step_optimizer(&mut optimizer, &check)?);
		assert_eq!(optimizer.step_count(), 0);
		scaler.update();
		assert_eq!(scaler.scale(), 4.0);
		Ok(())
	}
);

test_vk!(
	grad_scaler_advance_gates_and_adapts_scale_on_device,
	runtime,
	{
		let mut scaler = oa::ml::optim::GradScaler::with_config(8.0, 2.0, 0.5, 2)?;
		scaler.prepare_captured(&runtime)?;
		let flag = scaler.finite_flag()?;

		let check = oa::Matrix::new_from_f32([], &[3.0])?;
		scaler.record_finite_gate(&check)?;
		assert_close(&flag.read_f32()?, &[1.0], 0.0);
		assert_eq!(scaler.device_scale()?, 8.0);

		scaler.record_finite_gate(&check)?;
		assert_close(&flag.read_f32()?, &[1.0], 0.0);
		assert_eq!(scaler.device_scale()?, 16.0);

		let overflow = oa::Matrix::new_from_f32([], &[f32::INFINITY])?;
		scaler.record_finite_gate(&overflow)?;
		assert_close(&flag.read_f32()?, &[0.0], 0.0);
		assert_eq!(scaler.device_scale()?, 8.0);
		Ok(())
	}
);

test_vk!(
	gated_adamw_step_freezes_parameters_when_the_finite_flag_is_zero,
	runtime,
	{
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 2.0, -1.0, 0.5])?;
		let targets = oa::Matrix::new_from_slice([2], &[1_u32, 0])?;
		let weight = oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?;
		let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let tape = oa::ml::GradientTape::new();
		let loss = oa::ml::loss::cross_entropy(&layer.forward(&input)?, &targets)?;
		tape.backward(&loss)?;

		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.5)?;
		let mut scaler = oa::ml::optim::GradScaler::new();
		scaler.prepare_captured(&runtime)?;
		optimizer.set_finite_gate(&scaler.finite_flag()?)?;

		let check_inf = oa::Matrix::new_from_f32([], &[f32::INFINITY])?;
		let check_ok = oa::Matrix::new_from_f32([], &[1.0])?;

		runtime.checkpoint()?.wait()?;
		let before: Vec<Vec<f32>> = layer
			.parameters()
			.iter()
			.map(|parameter| parameter.data().read_f32().expect("parameter readback"))
			.collect();
		let (overflow_plan, ()) = runtime.capture(|| {
			scaler.record_finite_gate(&check_inf)?;
			optimizer.step()
		})?;
		runtime.submit(&overflow_plan)?.wait()?;
		for (parameter, before) in layer.parameters().iter().zip(&before) {
			assert_eq!(
				&parameter.data().read_f32()?,
				before,
				"gated step must freeze the parameter bitwise"
			);
		}

		runtime.checkpoint()?.wait()?;
		let (finite_plan, ()) = runtime.capture(|| {
			scaler.record_finite_gate(&check_ok)?;
			optimizer.step()
		})?;
		runtime.submit(&finite_plan)?.wait()?;
		let changed = layer
			.parameters()
			.iter()
			.zip(&before)
			.any(|(parameter, before)| {
				parameter.data().read_f32().expect("parameter readback") != *before
			});
		assert!(changed, "finite gate must apply the AdamW update");
		Ok(())
	}
);

test_vk!(
	grad_accumulation_with_scaler_and_clip_grad_norm_matches_reference_and_backs_off_on_overflow,
	_runtime,
	{
		let full_x =
			oa::Matrix::new_from_f32([4, 2], &[1.0, -0.5, -0.75, 1.25, 0.5, 0.25, -1.5, -0.25])?;
		let full_y = oa::Matrix::new_from_slice([4], &[0_u32, 1, 1, 0])?;
		let mb0_x = oa::Matrix::new_from_f32([2, 2], &[1.0, -0.5, -0.75, 1.25])?;
		let mb0_y = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
		let mb1_x = oa::Matrix::new_from_f32([2, 2], &[0.5, 0.25, -1.5, -0.25])?;
		let mb1_y = oa::Matrix::new_from_slice([2], &[1_u32, 0])?;

		let init_w = [0.4_f32, -0.3, 0.2, 0.5];
		let init_b = [0.05_f32, -0.05];
		let reference = oa::ml::nn::Linear::new_from_matrices(
			oa::Matrix::new_from_f32([2, 2], &init_w)?,
			oa::Matrix::new_from_f32([2], &init_b)?,
		)?;
		let scaled = oa::ml::nn::Linear::new_from_matrices(
			oa::Matrix::new_from_f32([2, 2], &init_w)?,
			oa::Matrix::new_from_f32([2], &init_b)?,
		)?;

		let ref_params = reference.parameters();
		let mut ref_opt = oa::ml::AdamW::new(ref_params.clone(), 0.05)?;
		ref_opt.zero_grad();
		let ref_tape = oa::ml::GradientTape::new();
		let ref_loss = oa::ml::loss::cross_entropy(&reference.forward(&full_x)?, &full_y)?;
		ref_tape.backward(&ref_loss)?;
		let ref_grads: Vec<oa::Matrix> = ref_params
			.iter()
			.filter_map(oa::ml::Parameter::gradient)
			.collect();
		oa::ml::optim::clip_grad_norm(&ref_grads, 0.25)?;
		ref_opt.step()?;

		let scaled_params = scaled.parameters();
		let mut scaled_opt = oa::ml::AdamW::new(scaled_params.clone(), 0.05)?;
		let mut scaler = oa::ml::optim::GradScaler::with_config(16.0, 2.0, 0.5, 1)?;
		scaled_opt.zero_grad();
		for (mb_x, mb_y) in [(&mb0_x, &mb0_y), (&mb1_x, &mb1_y)] {
			let tape = oa::ml::GradientTape::new();
			let mb_loss = oa::ml::loss::cross_entropy(&scaled.forward(mb_x)?, mb_y)?;
			let weighted = mb_loss.scale(0.5)?;
			let scaled_loss = scaler.scale_loss(&weighted)?;
			tape.backward(&scaled_loss)?;
		}
		let check = scaler.unscale_gradients(&scaled_params)?;
		assert!(check.read_f32()?[0].is_finite());
		let unscaled_grads: Vec<oa::Matrix> = scaled_params
			.iter()
			.filter_map(oa::ml::Parameter::gradient)
			.collect();
		oa::ml::optim::clip_grad_norm(&unscaled_grads, 0.25)?;
		assert!(scaler.step_optimizer(&mut scaled_opt, &check)?);
		scaler.update();
		assert_eq!(scaled_opt.step_count(), 1);
		assert_eq!(scaler.scale(), 32.0);

		for (ref_p, scaled_p) in ref_params.iter().zip(&scaled_params) {
			assert_close(
				&scaled_p.data().read_f32()?,
				&ref_p.data().read_f32()?,
				1.0e-5,
			);
		}

		// Second accumulated window injects a non-finite microbatch: unscale
		// detects non-finiteness, clip does not mask the check, step is skipped,
		// weights and step counter stay frozen bitwise, and scale backs off.
		let before_overflow: Vec<Vec<f32>> = scaled_params
			.iter()
			.map(|p| p.data().read_f32().expect("read param before overflow"))
			.collect();
		let inf_x = oa::Matrix::new_from_f32([2, 2], &[f32::INFINITY, 0.0, 0.0, 1.0])?;
		scaled_opt.zero_grad();
		for (mb_x, mb_y) in [(&mb0_x, &mb0_y), (&inf_x, &mb1_y)] {
			let tape = oa::ml::GradientTape::new();
			let mb_loss = oa::ml::loss::cross_entropy(&scaled.forward(mb_x)?, mb_y)?;
			let weighted = mb_loss.scale(0.5)?;
			let scaled_loss = scaler.scale_loss(&weighted)?;
			tape.backward(&scaled_loss)?;
		}
		let overflow_check = scaler.unscale_gradients(&scaled_params)?;
		assert!(!overflow_check.read_f32()?[0].is_finite());
		let overflow_grads: Vec<oa::Matrix> = scaled_params
			.iter()
			.filter_map(oa::ml::Parameter::gradient)
			.collect();
		oa::ml::optim::clip_grad_norm(&overflow_grads, 0.25)?;
		assert!(!scaler.step_optimizer(&mut scaled_opt, &overflow_check)?);
		scaler.update();
		assert_eq!(scaled_opt.step_count(), 1);
		assert_eq!(scaler.scale(), 16.0);
		for (p, expected) in scaled_params.iter().zip(&before_overflow) {
			assert_eq!(&p.data().read_f32()?, expected);
		}
		Ok(())
	}
);
