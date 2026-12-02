fn cpu_linear(
	input: &[f32],
	weight: &[f32],
	bias: &[f32],
	batch: usize,
	input_features: usize,
	output_features: usize,
) -> Vec<f32> {
	let mut output = vec![0.0; batch * output_features];
	for row in 0..batch {
		for column in 0..output_features {
			let mut value = bias[column];
			for inner in 0..input_features {
				value += input[row * input_features + inner] * weight[column * input_features + inner];
			}
			output[row * output_features + column] = value;
		}
	}
	output
}

fn cpu_cross_entropy(logits: &[f32], targets: &[u32], classes: usize) -> f32 {
	let mut total = 0.0_f64;
	for (row, target) in targets.iter().copied().enumerate() {
		let begin = row * classes;
		let row_logits = &logits[begin..begin + classes];
		let maximum = row_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
		let exponential_sum = row_logits
			.iter()
			.map(|value| f64::from(*value - maximum).exp())
			.sum::<f64>();
		total += f64::from(maximum) + exponential_sum.ln() - f64::from(row_logits[target as usize]);
	}
	(total / targets.len() as f64) as f32
}

fn cpu_loss(
	input: &[f32],
	weight: &[f32],
	bias: &[f32],
	targets: &[u32],
	input_features: usize,
	output_features: usize,
) -> f32 {
	let logits = cpu_linear(
		input,
		weight,
		bias,
		targets.len(),
		input_features,
		output_features,
	);
	cpu_cross_entropy(&logits, targets, output_features)
}

fn numerical_gradients(
	input: &[f32],
	weight: &[f32],
	bias: &[f32],
	targets: &[u32],
	input_features: usize,
	output_features: usize,
) -> (Vec<f32>, Vec<f32>) {
	const EPSILON: f32 = 1.0e-3;
	let mut weight_gradient = vec![0.0; weight.len()];
	for index in 0..weight.len() {
		let mut below = weight.to_vec();
		let mut above = weight.to_vec();
		below[index] -= EPSILON;
		above[index] += EPSILON;
		weight_gradient[index] = (cpu_loss(
			input,
			&above,
			bias,
			targets,
			input_features,
			output_features,
		) - cpu_loss(
			input,
			&below,
			bias,
			targets,
			input_features,
			output_features,
		)) / (2.0 * EPSILON);
	}
	let mut bias_gradient = vec![0.0; bias.len()];
	for index in 0..bias.len() {
		let mut below = bias.to_vec();
		let mut above = bias.to_vec();
		below[index] -= EPSILON;
		above[index] += EPSILON;
		bias_gradient[index] = (cpu_loss(
			input,
			weight,
			&above,
			targets,
			input_features,
			output_features,
		) - cpu_loss(
			input,
			weight,
			&below,
			targets,
			input_features,
			output_features,
		)) / (2.0 * EPSILON);
	}
	(weight_gradient, bias_gradient)
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
	assert_eq!(actual.len(), expected.len());
	for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
		let difference = (actual - expected).abs();
		assert!(
			difference <= tolerance,
			"element {index}: expected {expected}, found {actual}, difference {difference} exceeds {tolerance}"
		);
	}
}

fn cpu_first_adamw(parameter: &[f32], gradient: &[f32], learning_rate: f32) -> Vec<f32> {
	parameter
		.iter()
		.zip(gradient)
		.map(|(parameter, gradient)| {
			parameter - learning_rate * (gradient / (gradient.abs() + 1.0e-8) + 0.01 * parameter)
		})
		.collect()
}

fn cpu_embedding(weight: &[f32], indices: &[u32], embedding_dim: usize) -> Vec<f32> {
	let mut output = Vec::with_capacity(indices.len() * embedding_dim);
	for index in indices {
		let begin = *index as usize * embedding_dim;
		output.extend_from_slice(&weight[begin..begin + embedding_dim]);
	}
	output
}

fn cpu_embedding_linear_loss(
	embedding_weight: &[f32],
	indices: &[u32],
	linear_weight: &[f32],
	linear_bias: &[f32],
	targets: &[u32],
	embedding_dim: usize,
	classes: usize,
) -> f32 {
	let embedded = cpu_embedding(embedding_weight, indices, embedding_dim);
	let logits = cpu_linear(
		&embedded,
		linear_weight,
		linear_bias,
		indices.len(),
		embedding_dim,
		classes,
	);
	cpu_cross_entropy(&logits, targets, classes)
}

fn numerical_embedding_gradient(
	embedding_weight: &[f32],
	indices: &[u32],
	linear_weight: &[f32],
	linear_bias: &[f32],
	targets: &[u32],
	embedding_dim: usize,
	classes: usize,
) -> Vec<f32> {
	const EPSILON: f32 = 1.0e-3;
	let mut gradient = vec![0.0; embedding_weight.len()];
	for index in 0..embedding_weight.len() {
		let mut below = embedding_weight.to_vec();
		let mut above = embedding_weight.to_vec();
		below[index] -= EPSILON;
		above[index] += EPSILON;
		gradient[index] = (cpu_embedding_linear_loss(
			&above,
			indices,
			linear_weight,
			linear_bias,
			targets,
			embedding_dim,
			classes,
		) - cpu_embedding_linear_loss(
			&below,
			indices,
			linear_weight,
			linear_bias,
			targets,
			embedding_dim,
			classes,
		)) / (2.0 * EPSILON);
	}
	gradient
}

#[derive(Clone, Copy)]
struct CpuRnnCase<'a> {
	input: &'a [f32],
	weight_ih: &'a [f32],
	weight_hh: &'a [f32],
	bias_ih: &'a [f32],
	bias_hh: &'a [f32],
	batch: usize,
	sequence_length: usize,
	input_size: usize,
	hidden_size: usize,
}

fn cpu_rnn(case: CpuRnnCase<'_>) -> Vec<f32> {
	let mut output = vec![0.0; case.batch * case.sequence_length * case.hidden_size];
	for batch in 0..case.batch {
		let mut hidden = vec![0.0_f32; case.hidden_size];
		for time in 0..case.sequence_length {
			let mut next = vec![0.0_f32; case.hidden_size];
			for feature in 0..case.hidden_size {
				let mut value = case.bias_ih[feature] + case.bias_hh[feature];
				for input_feature in 0..case.input_size {
					value += case.input
						[(batch * case.sequence_length + time) * case.input_size + input_feature]
						* case.weight_ih[feature * case.input_size + input_feature];
				}
				for (hidden_feature, hidden_value) in hidden.iter().enumerate() {
					value += hidden_value * case.weight_hh[feature * case.hidden_size + hidden_feature];
				}
				next[feature] = value.tanh();
				output[(batch * case.sequence_length + time) * case.hidden_size + feature] = next[feature];
			}
			hidden = next;
		}
	}
	output
}

#[derive(Clone, Copy)]
struct CpuCharRnnCase<'a> {
	embedding: &'a [f32],
	indices: &'a [u32],
	weight_ih: &'a [f32],
	weight_hh: &'a [f32],
	bias_ih: &'a [f32],
	bias_hh: &'a [f32],
	head_weight: &'a [f32],
	head_bias: &'a [f32],
	targets: &'a [u32],
	embedding_dim: usize,
	hidden_size: usize,
	classes: usize,
}

fn cpu_char_rnn_loss(case: CpuCharRnnCase<'_>) -> (Vec<f32>, f32) {
	let embedded = cpu_embedding(case.embedding, case.indices, case.embedding_dim);
	let recurrent = cpu_rnn(CpuRnnCase {
		input: &embedded,
		weight_ih: case.weight_ih,
		weight_hh: case.weight_hh,
		bias_ih: case.bias_ih,
		bias_hh: case.bias_hh,
		batch: 1,
		sequence_length: case.indices.len(),
		input_size: case.embedding_dim,
		hidden_size: case.hidden_size,
	});
	let logits = cpu_linear(
		&recurrent,
		case.head_weight,
		case.head_bias,
		case.indices.len(),
		case.hidden_size,
		case.classes,
	);
	let loss = cpu_cross_entropy(&logits, case.targets, case.classes);
	(recurrent, loss)
}

fn numerical_vector_gradient(values: &[f32], mut evaluate: impl FnMut(&[f32]) -> f32) -> Vec<f32> {
	const EPSILON: f32 = 1.0e-3;
	let mut gradient = vec![0.0; values.len()];
	for index in 0..values.len() {
		let mut below = values.to_vec();
		let mut above = values.to_vec();
		below[index] -= EPSILON;
		above[index] += EPSILON;
		gradient[index] = (evaluate(&above) - evaluate(&below)) / (2.0 * EPSILON);
	}
	gradient
}

test_vk!(
	linear_cross_entropy_backward_and_adamw_match_independent_oracles,
	runtime,
	{
		const BATCH: usize = 2;
		const INPUT_FEATURES: usize = 2;
		const OUTPUT_FEATURES: usize = 3;
		const LEARNING_RATE: f32 = 0.01;
		let input_values = [1.0_f32, 2.0, -1.0, 0.5];
		let weight_values = [0.2_f32, -0.1, -0.3, 0.4, 0.1, 0.2];
		let bias_values = [0.01_f32, -0.02, 0.03];
		let target_values = [2_u32, 0];
		let expected_logits = cpu_linear(
			&input_values,
			&weight_values,
			&bias_values,
			BATCH,
			INPUT_FEATURES,
			OUTPUT_FEATURES,
		);
		let expected_loss = cpu_cross_entropy(&expected_logits, &target_values, OUTPUT_FEATURES);
		let (expected_weight_gradient, expected_bias_gradient) = numerical_gradients(
			&input_values,
			&weight_values,
			&bias_values,
			&target_values,
			INPUT_FEATURES,
			OUTPUT_FEATURES,
		);

		let input = oa::Matrix::new_from_f32([BATCH, INPUT_FEATURES], &input_values)?;
		let weight = oa::Matrix::new_from_f32([OUTPUT_FEATURES, INPUT_FEATURES], &weight_values)?;
		let bias = oa::Matrix::new_from_f32([OUTPUT_FEATURES], &bias_values)?;
		let targets = oa::Matrix::new_from_slice([BATCH], &target_values)?;
		assert_eq!(targets.read::<u32>()?, target_values);
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let weight_parameter = layer.weight();
		let bias_parameter = layer.bias().expect("biased Linear is missing its bias");
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), LEARNING_RATE)?;

		let tape = oa::ml::GradientTape::new();
		let logits = layer.forward(&input)?;
		let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
		tape.backward(&loss)?;
		assert_close(&logits.read_f32()?, &expected_logits, 1.0e-5);
		assert_close(&loss.read_f32()?, &[expected_loss], 1.0e-5);
		let weight_gradient = weight_parameter
			.gradient()
			.expect("backward did not produce a weight gradient")
			.read_f32()?;
		let bias_gradient = bias_parameter
			.gradient()
			.expect("backward did not produce a bias gradient")
			.read_f32()?;
		assert_close(&weight_gradient, &expected_weight_gradient, 2.0e-4);
		assert_close(&bias_gradient, &expected_bias_gradient, 2.0e-4);
		assert_eq!(
			tape.backward(&loss).unwrap_err().kind(),
			oa::ErrorKind::FailedPrecondition
		);

		let expected_weight = cpu_first_adamw(&weight_values, &weight_gradient, LEARNING_RATE);
		let expected_bias = cpu_first_adamw(&bias_values, &bias_gradient, LEARNING_RATE);
		let zero = oa::matrix::full([OUTPUT_FEATURES, INPUT_FEATURES], 0.0)?;
		let (stable_weight_plan, stable_weight) =
			runtime.capture(|| oa::matrix::add(&weight_parameter.data(), &zero))?;
		optimizer.step()?;
		assert_eq!(optimizer.step_count(), 1);
		runtime.submit(&stable_weight_plan)?.wait()?;
		assert_close(&stable_weight.read_f32()?, &expected_weight, 2.0e-5);
		assert_close(
			&weight_parameter.data().read_f32()?,
			&expected_weight,
			2.0e-5,
		);
		assert_close(&bias_parameter.data().read_f32()?, &expected_bias, 2.0e-5);
		optimizer.zero_grad();
		assert!(weight_parameter.gradient().is_none());
		assert!(bias_parameter.gradient().is_none());
		Ok(())
	}
);

test_vk!(
	linear_preserves_arbitrary_leading_dimensions_and_adjoint,
	runtime,
	{
		const ROWS: usize = 4;
		const INPUT_FEATURES: usize = 3;
		const OUTPUT_FEATURES: usize = 2;
		let input_values = [
			0.2_f32, -0.4, 0.8, 1.1, -0.7, 0.3, 0.5, -0.2, 0.9, -1.0, 0.1, 0.6,
		];
		let weight_values = [0.4_f32, -0.3, 0.7, -0.6, 0.9, 0.2];
		let bias_values = [0.1_f32, -0.2];
		let target_values = [0.0_f32, -0.4, 0.7, 0.2, -0.5, 0.8, 0.3, -0.1];
		let expected_output = cpu_linear(
			&input_values,
			&weight_values,
			&bias_values,
			ROWS,
			INPUT_FEATURES,
			OUTPUT_FEATURES,
		);
		let output_gradient = expected_output
			.iter()
			.zip(target_values)
			.map(|(output, target)| 2.0 * (output - target) / expected_output.len() as f32)
			.collect::<Vec<_>>();
		let mut expected_input_gradient = vec![0.0_f32; input_values.len()];
		let mut expected_weight_gradient = vec![0.0_f32; weight_values.len()];
		let mut expected_bias_gradient = vec![0.0_f32; bias_values.len()];
		for row in 0..ROWS {
			for output_feature in 0..OUTPUT_FEATURES {
				let gradient = output_gradient[row * OUTPUT_FEATURES + output_feature];
				expected_bias_gradient[output_feature] += gradient;
				for input_feature in 0..INPUT_FEATURES {
					expected_input_gradient[row * INPUT_FEATURES + input_feature] +=
						gradient * weight_values[output_feature * INPUT_FEATURES + input_feature];
					expected_weight_gradient[output_feature * INPUT_FEATURES + input_feature] +=
						gradient * input_values[row * INPUT_FEATURES + input_feature];
				}
			}
		}

		let embedding = oa::ml::nn::Embedding::new_from_matrix(oa::Matrix::new_from_f32(
			[ROWS, INPUT_FEATURES],
			&input_values,
		)?)?;
		let indices = oa::Matrix::new_from_slice([2, 2], &[0_u32, 1, 2, 3])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(
			oa::Matrix::new_from_f32([OUTPUT_FEATURES, INPUT_FEATURES], &weight_values)?,
			oa::Matrix::new_from_f32([OUTPUT_FEATURES], &bias_values)?,
		)?;
		let target = oa::Matrix::new_from_f32([2, 2, OUTPUT_FEATURES], &target_values)?;
		let tape = oa::ml::GradientTape::new();
		let output = layer.forward(&embedding.forward(&indices)?)?;
		assert_eq!(output.shape(), [2, 2, OUTPUT_FEATURES]);
		let loss = oa::ml::loss::mse(&output, &target)?;
		tape.backward(&loss)?;

		assert_close(&output.read_f32()?, &expected_output, 1.0e-5);
		assert_close(
			&embedding
				.weight()
				.gradient()
				.expect("rank-three Linear input adjoint is missing")
				.read_f32()?,
			&expected_input_gradient,
			2.0e-5,
		);
		assert_close(
			&layer
				.weight()
				.gradient()
				.expect("rank-three Linear weight adjoint is missing")
				.read_f32()?,
			&expected_weight_gradient,
			2.0e-5,
		);
		assert_close(
			&layer
				.bias()
				.expect("biased Linear is missing its bias")
				.gradient()
				.expect("rank-three Linear bias adjoint is missing")
				.read_f32()?,
			&expected_bias_gradient,
			2.0e-5,
		);
		Ok(())
	}
);

test_vk!(
	cross_entropy_capture_retains_one_semantic_operation_with_two_executable_nodes,
	runtime,
	{
		let logits = oa::Matrix::new_from_f32([2, 3], &[1.0, 2.0, 3.0, -1.0, 0.5, 0.25])?;
		let targets = oa::Matrix::new_from_slice([2], &[2_u32, 1])?;
		let (plan, loss) = runtime.capture(|| oa::ml::loss::cross_entropy(&logits, &targets))?;
		let diagnostics = plan.diagnostics();
		let lowering = plan.semantic_lowering();

		assert_eq!(diagnostics.semantic_operation_count(), 1);
		assert_eq!(diagnostics.node_count(), 2);
		assert_eq!(lowering.schema_owned_node_count(), 2);
		assert_eq!(lowering.compatibility_node_count(), 0);
		assert_eq!(lowering.direct_op_count(), 0);
		assert_eq!(lowering.decomposed_op_count(), 1);
		assert_eq!(lowering.maximum_nodes_per_op(), 2);
		let operation = plan.semantic_graph().operations()[0].id();
		assert_eq!(lowering.executable_node_count(operation), 2);

		runtime.submit(&plan)?.wait()?;
		let expected = cpu_cross_entropy(&[1.0, 2.0, 3.0, -1.0, 0.5, 0.25], &[2, 1], 3);
		assert!((loss.read_f32()?[0] - expected).abs() <= 1.0e-5);
		Ok(())
	}
);

test_vk!(
	dropout_backward_reuses_the_exact_forward_philox_mask,
	runtime,
	{
		const BATCH: usize = 2;
		const FEATURES: usize = 2;
		let input_values = [1.0_f32, 0.25, -0.5, 1.5];
		let weight_values = [0.8_f32, -0.3, 0.4, 0.9];
		let bias_values = [0.2_f32, -0.1];
		let target_values = [0_u32, 1];
		let input = oa::Matrix::new_from_f32([BATCH, FEATURES], &input_values)?;
		let weight = oa::Matrix::new_from_f32([FEATURES, FEATURES], &weight_values)?;
		let bias = oa::Matrix::new_from_f32([FEATURES], &bias_values)?;
		let targets = oa::Matrix::new_from_slice([BATCH], &target_values)?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;

		let tape = oa::ml::GradientTape::new();
		let logits = layer.forward(&input)?;
		let dropped = oa::matrix::dropout(&logits, 0.5, 0x4452_4f50_5554)?;
		let loss = oa::ml::loss::cross_entropy(&dropped, &targets)?;
		tape.backward(&loss)?;

		let logits = logits.read_f32()?;
		let dropped = dropped.read_f32()?;
		let mut logits_gradient = [0.0_f32; BATCH * FEATURES];
		for batch in 0..BATCH {
			let row = &dropped[batch * FEATURES..(batch + 1) * FEATURES];
			let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
			let denominator = row
				.iter()
				.map(|value| (*value - maximum).exp())
				.sum::<f32>();
			for feature in 0..FEATURES {
				let index = batch * FEATURES + feature;
				let probability = (dropped[index] - maximum).exp() / denominator;
				let target = feature == target_values[batch] as usize;
				let dropout_scale = if dropped[index] == 0.0 {
					0.0
				} else {
					dropped[index] / logits[index]
				};
				logits_gradient[index] =
					(probability - if target { 1.0 } else { 0.0 }) * dropout_scale / BATCH as f32;
			}
		}
		let mut expected_weight = [0.0_f32; FEATURES * FEATURES];
		let mut expected_bias = [0.0_f32; FEATURES];
		for batch in 0..BATCH {
			for output in 0..FEATURES {
				let gradient = logits_gradient[batch * FEATURES + output];
				expected_bias[output] += gradient;
				for input_feature in 0..FEATURES {
					expected_weight[output * FEATURES + input_feature] +=
						gradient * input_values[batch * FEATURES + input_feature];
				}
			}
		}
		assert_close(
			&layer
				.weight()
				.gradient()
				.expect("Dropout backward did not reach the weight")
				.read_f32()?,
			&expected_weight,
			2.0e-5,
		);
		assert_close(
			&layer
				.bias()
				.expect("biased Linear is missing its bias")
				.gradient()
				.expect("Dropout backward did not reach the bias")
				.read_f32()?,
			&expected_bias,
			2.0e-5,
		);
		Ok(())
	}
);

test_vk!(
	linear_training_reduces_a_fixed_classification_loss,
	runtime,
	{
		let input = oa::Matrix::new_from_f32([4, 2], &[1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0])?;
		let targets = oa::Matrix::new_from_slice([4], &[0_u32, 1, 1, 0])?;
		let layer = oa::ml::nn::Linear::new_with_seed(2, 2, 0x4f41)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.05)?;
		let mut initial_loss = 0.0;
		let mut final_loss = 0.0;

		for step in 0..24 {
			optimizer.zero_grad();
			let tape = oa::ml::GradientTape::new();
			let logits = layer.forward(&input)?;
			let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
			tape.backward(&loss)?;
			let value = loss.read_f32()?[0];
			if step == 0 {
				initial_loss = value;
			}
			final_loss = value;
			optimizer.step()?;
		}
		assert!(
			final_loss < initial_loss * 0.7,
			"expected training loss to decrease materially; initial={initial_loss}, final={final_loss}"
		);
		Ok(())
	}
);

test_vk!(
	captured_training_program_matches_eager_adamw_and_reuses_one_command,
	runtime,
	{
		const INPUTS: [[f32; 4]; 4] = [
			[1.0, 0.0, 0.0, 1.0],
			[-1.0, 0.5, 0.25, -0.75],
			[0.5, 1.0, -0.5, -1.0],
			[0.25, -0.5, 1.0, 0.75],
		];
		const TARGETS: [[u32; 2]; 4] = [[0, 1], [1, 0], [0, 1], [1, 0]];
		let captured_input = oa::Matrix::new_from_f32([2, 2], &INPUTS[0])?;
		let captured_target = oa::Matrix::new_from_slice([2], &TARGETS[0])?;
		let captured_layer = oa::ml::nn::Linear::new_with_seed(2, 2, 0x5447)?;
		let eager_layer = oa::ml::nn::Linear::new_with_seed(2, 2, 0x5447)?;
		let mut captured_optimizer = oa::ml::AdamW::new(captured_layer.parameters(), 0.01)?;
		let mut eager_optimizer = oa::ml::AdamW::new(eager_layer.parameters(), 0.01)?;
		let mut program = oa::ml::TrainingProgram::capture(&runtime, &mut captured_optimizer, || {
			let tape = oa::ml::GradientTape::new();
			let logits = captured_layer.forward(&captured_input)?;
			let loss = oa::ml::loss::cross_entropy(&logits, &captured_target)?;
			tape.backward(&loss)?;
			Ok(loss)
		})?;
		assert_eq!(captured_optimizer.step_count(), 0);

		for step in 0..INPUTS.len() {
			if step != 0 {
				program.upload_input(&captured_input, &INPUTS[step])?;
				program.upload_input(&captured_target, &TARGETS[step])?;
			}
			let captured_loss = program.replay_and_wait(&runtime, &mut captured_optimizer)?;

			let input = oa::Matrix::new_from_f32([2, 2], &INPUTS[step])?;
			let target = oa::Matrix::new_from_slice([2], &TARGETS[step])?;
			eager_optimizer.zero_grad();
			let tape = oa::ml::GradientTape::new();
			let logits = eager_layer.forward(&input)?;
			let loss = oa::ml::loss::cross_entropy(&logits, &target)?;
			tape.backward(&loss)?;
			let eager_loss = loss.read_f32()?[0];
			eager_optimizer.step()?;
			assert!((captured_loss - eager_loss).abs() <= 1.0e-6);
		}

		assert_eq!(captured_optimizer.step_count(), 4);
		assert_eq!(eager_optimizer.step_count(), 4);
		for (captured, eager) in captured_layer
			.parameters()
			.iter()
			.zip(eager_layer.parameters().iter())
		{
			assert_close(
				&captured.data().read_f32()?,
				&eager.data().read_f32()?,
				1.0e-6,
			);
		}
		let diagnostics = program.diagnostics();
		assert_eq!(
			diagnostics.schema_owned_node_count() + diagnostics.compatibility_node_count(),
			diagnostics.node_count()
		);
		assert_eq!(diagnostics.compatibility_node_count(), 0);
		assert_eq!(
			diagnostics.schema_owned_node_count(),
			diagnostics.node_count()
		);
		let semantic = program.semantic_graph();
		let advance = semantic
			.operations()
			.iter()
			.find(|operation| operation.name() == "oa::ml::optim::adamw_graph_advance")
			.expect("captured optimizer state advance must retain semantic ownership");
		assert_eq!(advance.mutated_inputs().len(), 1);
		assert_eq!(advance.aliases().len(), 1);
		assert_ne!(advance.inputs()[0], Some(advance.outputs()[0]));
		assert_eq!(advance.aliases()[0].input(), advance.inputs()[0].unwrap());
		assert_eq!(advance.aliases()[0].output(), advance.outputs()[0]);
		let updates = semantic
			.operations()
			.iter()
			.filter(|operation| operation.name() == "oa::ml::optim::adamw_graph")
			.collect::<Vec<_>>();
		assert_eq!(updates.len(), captured_layer.parameters().len());
		for update in updates {
			assert_eq!(update.mutated_inputs().len(), 3);
			assert_eq!(update.aliases().len(), 3);
			for alias in update.aliases() {
				assert_ne!(alias.input(), alias.output());
			}
		}
		assert!(diagnostics.semantic_autograd_attachment_count() > 0);
		assert_eq!(
			diagnostics.semantic_autograd_expanded_count(),
			diagnostics.semantic_autograd_attachment_count()
		);
		assert!(diagnostics.semantic_backward_operation_count() > 0);
		assert!(
			program
				.semantic_graph()
				.operations()
				.iter()
				.any(|operation| operation.backward_of().is_some())
		);
		assert!(diagnostics.dnn_captured_operation_count() > 0);
		assert!(diagnostics.dnn_recognized_partition_count() > 0);
		assert_eq!(diagnostics.observed_output_count(), 1);
		assert_eq!(
			diagnostics.semantic_binding_count(),
			program.semantic_graph().values().len()
		);
		assert_eq!(diagnostics.command_recording_count(), 3);
		assert_eq!(diagnostics.command_cache_hit_count(), 1);
		assert_eq!(diagnostics.submission_count(), 4);
		assert_eq!(diagnostics.input_upload_count(), 6);
		assert_eq!(program.replay_count(), 4);

		captured_optimizer.zero_grad();
		assert_eq!(
			program
				.replay(&runtime, &mut captured_optimizer)
				.unwrap_err()
				.kind(),
			oa::ErrorKind::FailedPrecondition
		);
		Ok(())
	}
);

test_vk!(
	captured_scaled_program_matches_eager_through_overflow_and_recapture,
	runtime,
	{
		// §3 exit gate, scaled half: an eager host-gated scaler run and a
		// captured device-gated program run the same twin models over the same
		// inputs, with one overflow step in the middle. Parameters must agree
		// within cross-kernel tolerance at every step and the scale
		// trajectories must match exactly — growth, backoff on overflow, and
		// post-overflow recovery alike.
		const STEPS: usize = 6;
		const OVERFLOW_STEP: usize = 3;
		let normal = [1.0_f32, 0.0, 0.0, 1.0];
		let overflow = [f32::MAX; 4];

		let captured_input = oa::Matrix::new_from_f32([2, 2], &normal)?;
		let target = oa::Matrix::new_from_f32([2, 2], &[0.5, -0.5, 0.25, -0.25])?;
		let captured_layer = oa::ml::nn::Linear::new_with_seed(2, 2, 0x5447)?;
		let eager_layer = oa::ml::nn::Linear::new_with_seed(2, 2, 0x5447)?;
		let mut captured_optimizer = oa::ml::AdamW::new(captured_layer.parameters(), 0.01)?;
		let mut eager_optimizer = oa::ml::AdamW::new(eager_layer.parameters(), 0.01)?;
		// growth interval 2: adaptation is exercised inside six steps.
		let mut captured_scaler = oa::ml::optim::GradScaler::with_config(8.0, 2.0, 0.5, 2)?;
		let mut eager_scaler = oa::ml::optim::GradScaler::with_config(8.0, 2.0, 0.5, 2)?;

		let capture = |optimizer: &mut oa::ml::AdamW, scaler: &mut oa::ml::optim::GradScaler| {
			oa::ml::TrainingProgram::capture_scaled(&runtime, optimizer, scaler, |scaler| {
				let tape = oa::ml::GradientTape::new();
				let prediction = captured_layer.forward(&captured_input)?;
				let loss = oa::ml::loss::mse(&prediction, &target)?;
				let scaled = scaler.scale_loss(&loss)?;
				tape.backward(&scaled)?;
				Ok(loss)
			})
		};
		let mut program = capture(&mut captured_optimizer, &mut captured_scaler)?;

		for step in 0..STEPS {
			let values = if step == OVERFLOW_STEP {
				&overflow
			} else {
				&normal
			};
			if step == OVERFLOW_STEP + 2 {
				captured_optimizer.set_learning_rate(0.005)?;
				eager_optimizer.set_learning_rate(0.005)?;
			}
			if step == OVERFLOW_STEP + 1 || step == OVERFLOW_STEP + 2 {
				program = capture(&mut captured_optimizer, &mut captured_scaler)?;
			}
			if step != 0 {
				program.upload_input(&captured_input, values)?;
			}
			program.replay_and_wait(&runtime, &mut captured_optimizer)?;

			let input = oa::Matrix::new_from_f32([2, 2], values)?;
			eager_optimizer.zero_grad();
			let check = {
				let tape = oa::ml::GradientTape::new();
				let prediction = eager_layer.forward(&input)?;
				let loss = oa::ml::loss::mse(&prediction, &target)?;
				let scaled = eager_scaler.scale_loss(&loss)?;
				tape.backward(&scaled)?;
				eager_scaler.unscale_gradients(&eager_layer.parameters())?
			};
			let applied = eager_scaler.step_optimizer(&mut eager_optimizer, &check)?;
			eager_scaler.update();
			assert_eq!(applied, step != OVERFLOW_STEP, "step {step}: eager gate");

			for (captured, eager) in captured_layer
				.parameters()
				.iter()
				.zip(eager_layer.parameters().iter())
			{
				assert_close(
					&captured.data().read_f32()?,
					&eager.data().read_f32()?,
					1.0e-5,
				);
			}
			assert_eq!(
				captured_scaler.device_scale()?,
				eager_scaler.scale(),
				"step {step}: scale trajectories diverged"
			);
		}

		// The overflow genuinely gated the middle step: backoff halved the
		// post-growth scale and finite steps afterwards resumed growth.
		// Counter semantics differ deliberately across the two planes: the
		// eager host counter counts *applied* updates (torch's skip semantics,
		// so the overflow step is absent), while the captured host counter
		// counts logical replays. The bias-correction counter that actually
		// shapes the updates lives on-device in the captured path and is
		// itself gated — the per-step parameter agreement above is the proof
		// that the two planes stayed synchronized through the overflow.
		assert_eq!(captured_optimizer.step_count() as usize, STEPS);
		assert_eq!(eager_optimizer.step_count() as usize, STEPS - 1);
		Ok(())
	}
);

test_vk!(
	captured_training_program_advances_dropout_forward_and_backward,
	runtime,
	{
		let input = oa::Matrix::new_from_f32([4, 2], &[1.0, 0.0, 0.0, 1.0, -1.0, 0.5, 0.25, -0.75])?;
		let targets = oa::Matrix::new_from_slice([4], &[0_u32, 1, 1, 0])?;
		let layer = oa::ml::nn::Linear::new_with_seed(2, 2, 0x4452_4f50)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
		let mut program = oa::ml::TrainingProgram::capture(&runtime, &mut optimizer, || {
			let tape = oa::ml::GradientTape::new();
			let logits = layer.forward(&input)?;
			let dropped = oa::matrix::dropout(&logits, 0.25, 0x5245_504c_4159)?;
			let loss = oa::ml::loss::cross_entropy(&dropped, &targets)?;
			tape.backward(&loss)?;
			Ok(loss)
		})?;
		let operations = program
			.semantic_graph()
			.operations()
			.iter()
			.map(|operation| operation.name())
			.collect::<Vec<_>>();
		assert_eq!(
			operations
				.iter()
				.filter(|name| **name == "oa::FnMatrix::dropout")
				.count(),
			1
		);
		assert_eq!(
			operations
				.iter()
				.filter(|name| **name == "oa::matrix::dropout_backward")
				.count(),
			1
		);
		assert_eq!(
			operations
				.iter()
				.filter(|name| **name == "oa::matrix::philox_replay_advance")
				.count(),
			2
		);
		assert_eq!(program.diagnostics().compatibility_node_count(), 0);

		let first_loss = program.replay_and_wait(&runtime, &mut optimizer)?;
		let second_loss = program.replay_and_wait(&runtime, &mut optimizer)?;
		assert!(first_loss.is_finite());
		assert!(second_loss.is_finite());
		assert_eq!(optimizer.step_count(), 2);
		assert_eq!(program.diagnostics().command_recording_count(), 1);
		assert_eq!(program.diagnostics().command_cache_hit_count(), 1);
		for parameter in layer.parameters() {
			assert!(
				parameter
					.data()
					.read_f32()?
					.iter()
					.all(|value| value.is_finite())
			);
		}
		Ok(())
	}
);

test_vk!(
	embedding_reshape_and_scatter_add_backward_match_independent_oracles,
	runtime,
	{
		const VOCABULARY: usize = 4;
		const EMBEDDING_DIM: usize = 3;
		const CLASSES: usize = 2;
		let embedding_values = [
			0.1_f32, -0.2, 0.3, 0.4, 0.5, -0.6, -0.7, 0.8, 0.9, 0.2, -0.4, 0.6,
		];
		let index_values = [2_u32, 1, 2, 0];
		let linear_values = [0.3_f32, -0.1, 0.2, -0.4, 0.5, 0.1];
		let bias_values = [0.02_f32, -0.03];
		let target_values = [1_u32, 0, 1, 0];
		let expected_embedded = cpu_embedding(&embedding_values, &index_values, EMBEDDING_DIM);
		let expected_gradient = numerical_embedding_gradient(
			&embedding_values,
			&index_values,
			&linear_values,
			&bias_values,
			&target_values,
			EMBEDDING_DIM,
			CLASSES,
		);

		let embedding_weight =
			oa::Matrix::new_from_f32([VOCABULARY, EMBEDDING_DIM], &embedding_values)?;
		let indices = oa::Matrix::new_from_slice([2, 2], &index_values)?;
		let linear_weight = oa::Matrix::new_from_f32([CLASSES, EMBEDDING_DIM], &linear_values)?;
		let linear_bias = oa::Matrix::new_from_f32([CLASSES], &bias_values)?;
		let targets = oa::Matrix::new_from_slice([4], &target_values)?;
		let embedding = oa::ml::nn::Embedding::new_from_matrix(embedding_weight)?;
		let projection = oa::ml::nn::Linear::new_from_matrices(linear_weight, linear_bias)?;

		let tape = oa::ml::GradientTape::new();
		let embedded = embedding.forward(&indices)?;
		assert_eq!(embedded.shape(), [2, 2, EMBEDDING_DIM]);
		let flattened = embedded.reshape([4, EMBEDDING_DIM])?;
		let logits = projection.forward(&flattened)?;
		let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
		tape.backward(&loss)?;

		assert_close(&embedded.read_f32()?, &expected_embedded, 1.0e-6);
		assert_close(&flattened.read_f32()?, &expected_embedded, 1.0e-6);
		let actual_gradient = embedding
			.weight()
			.gradient()
			.expect("embedding backward did not reach the table")
			.read_f32()?;
		assert_close(&actual_gradient, &expected_gradient, 3.0e-4);
		assert_close(
			&actual_gradient[3 * EMBEDDING_DIM..4 * EMBEDDING_DIM],
			&[0.0; EMBEDDING_DIM],
			1.0e-7,
		);
		Ok(())
	}
);

test_vk!(
	character_rnn_forward_and_complete_bptt_match_independent_oracles,
	runtime,
	{
		const VOCABULARY: usize = 3;
		const EMBEDDING_DIM: usize = 2;
		const HIDDEN_SIZE: usize = 2;
		const CLASSES: usize = 3;
		let embedding_values = [0.1_f32, -0.2, 0.3, 0.4, -0.5, 0.6];
		let indices_values = [0_u32, 1, 0];
		let weight_ih_values = [0.2_f32, -0.1, 0.3, 0.25];
		let weight_hh_values = [0.15_f32, -0.2, 0.05, 0.1];
		let bias_ih_values = [0.01_f32, -0.02];
		let bias_hh_values = [-0.03_f32, 0.04];
		let head_weight_values = [0.2_f32, -0.1, -0.3, 0.25, 0.1, 0.35];
		let head_bias_values = [0.01_f32, -0.02, 0.03];
		let target_values = [1_u32, 2, 0];
		let cpu_case = CpuCharRnnCase {
			embedding: &embedding_values,
			indices: &indices_values,
			weight_ih: &weight_ih_values,
			weight_hh: &weight_hh_values,
			bias_ih: &bias_ih_values,
			bias_hh: &bias_hh_values,
			head_weight: &head_weight_values,
			head_bias: &head_bias_values,
			targets: &target_values,
			embedding_dim: EMBEDDING_DIM,
			hidden_size: HIDDEN_SIZE,
			classes: CLASSES,
		};
		let (expected_recurrent, _) = cpu_char_rnn_loss(cpu_case);
		let expected_embedding_gradient = numerical_vector_gradient(&embedding_values, |values| {
			cpu_char_rnn_loss(CpuCharRnnCase {
				embedding: values,
				..cpu_case
			})
			.1
		});
		let expected_weight_ih_gradient = numerical_vector_gradient(&weight_ih_values, |values| {
			cpu_char_rnn_loss(CpuCharRnnCase {
				weight_ih: values,
				..cpu_case
			})
			.1
		});
		let expected_weight_hh_gradient = numerical_vector_gradient(&weight_hh_values, |values| {
			cpu_char_rnn_loss(CpuCharRnnCase {
				weight_hh: values,
				..cpu_case
			})
			.1
		});
		let expected_bias_ih_gradient = numerical_vector_gradient(&bias_ih_values, |values| {
			cpu_char_rnn_loss(CpuCharRnnCase {
				bias_ih: values,
				..cpu_case
			})
			.1
		});
		let expected_bias_hh_gradient = numerical_vector_gradient(&bias_hh_values, |values| {
			cpu_char_rnn_loss(CpuCharRnnCase {
				bias_hh: values,
				..cpu_case
			})
			.1
		});

		let embedding_weight =
			oa::Matrix::new_from_f32([VOCABULARY, EMBEDDING_DIM], &embedding_values)?;
		let indices = oa::Matrix::new_from_slice([1, 3], &indices_values)?;
		let weight_ih = oa::Matrix::new_from_f32([HIDDEN_SIZE, EMBEDDING_DIM], &weight_ih_values)?;
		let weight_hh = oa::Matrix::new_from_f32([HIDDEN_SIZE, HIDDEN_SIZE], &weight_hh_values)?;
		let bias_ih = oa::Matrix::new_from_f32([HIDDEN_SIZE], &bias_ih_values)?;
		let bias_hh = oa::Matrix::new_from_f32([HIDDEN_SIZE], &bias_hh_values)?;
		let head_weight = oa::Matrix::new_from_f32([CLASSES, HIDDEN_SIZE], &head_weight_values)?;
		let head_bias = oa::Matrix::new_from_f32([CLASSES], &head_bias_values)?;
		let targets = oa::Matrix::new_from_slice([3], &target_values)?;
		let embedding = oa::ml::nn::Embedding::new_from_matrix(embedding_weight)?;
		let rnn = oa::ml::nn::Rnn::new_from_matrices(weight_ih, weight_hh, bias_ih, bias_hh)?;
		let head = oa::ml::nn::Linear::new_from_matrices(head_weight, head_bias)?;

		let tape = oa::ml::GradientTape::new();
		let embedded = embedding.forward(&indices)?;
		let recurrent = rnn.forward(&embedded)?;
		let logits = head.forward(&recurrent.reshape([3, HIDDEN_SIZE])?)?;
		let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
		tape.backward(&loss)?;

		assert_eq!(recurrent.shape(), [1, 3, HIDDEN_SIZE]);
		assert_close(&recurrent.read_f32()?, &expected_recurrent, 2.0e-5);
		assert_close(
			&embedding
				.weight()
				.gradient()
				.expect("RNN backward did not reach embedding")
				.read_f32()?,
			&expected_embedding_gradient,
			7.0e-4,
		);
		let recurrent_parameters = rnn.layer_parameters(0).expect("missing RNN layer");
		for (parameter, expected) in recurrent_parameters.iter().zip([
			&expected_weight_ih_gradient,
			&expected_weight_hh_gradient,
			&expected_bias_ih_gradient,
			&expected_bias_hh_gradient,
		]) {
			assert_close(
				&parameter
					.gradient()
					.expect("RNN parameter gradient is missing")
					.read_f32()?,
				expected,
				7.0e-4,
			);
		}
		Ok(())
	}
);

test_vk!(
	stacked_rnn_preserves_batch_sequence_and_parameter_order,
	runtime,
	{
		let rnn = oa::ml::nn::Rnn::new_with_seed(2, 3, 2, 0x0052_4e4e)?;
		assert_eq!(rnn.input_size(), 2);
		assert_eq!(rnn.hidden_size(), 3);
		assert_eq!(rnn.num_layers(), 2);
		assert!(rnn.has_bias());
		assert_eq!(rnn.all_parameters()?.len(), 8);
		let input = oa::Matrix::new_from_f32([2, 3, 2], &[0.1; 12])?;
		let output = rnn.forward(&input)?;
		assert_eq!(output.shape(), [2, 3, 3]);
		assert!(output.read_f32()?.iter().all(|value| value.is_finite()));

		let bias_free = oa::ml::nn::Rnn::new_with_seed_and_bias(2, 3, 2, false, 0x0052_4e4e)?;
		assert!(!bias_free.has_bias());
		assert_eq!(bias_free.all_parameters()?.len(), 4);
		assert_eq!(
			bias_free
				.layer_parameters(0)
				.expect("missing RNN layer")
				.len(),
			2
		);
		let bias_free_output = bias_free.forward(&input)?;
		assert_eq!(bias_free_output.shape(), [2, 3, 3]);
		assert!(
			bias_free_output
				.read_f32()?
				.iter()
				.all(|value| value.is_finite())
		);

		assert_eq!(
			oa::ml::nn::Rnn::new_with_seed(2, 1025, 1, 7)
				.err()
				.expect("oversized hidden state was accepted")
				.kind(),
			oa::ErrorKind::InvalidArgument
		);
		let wrong_width = oa::Matrix::new_from_f32([1, 2, 4], &[0.0; 8])?;
		assert_eq!(
			rnn
				.forward(&wrong_width)
				.err()
				.expect("wrong RNN input width was accepted")
				.kind(),
			oa::ErrorKind::InvalidArgument
		);
		Ok(())
	}
);

test_vk!(embedding_and_reshape_reject_invalid_contracts, runtime, {
	let weight = oa::Matrix::new_from_f32([3, 2], &[0.0; 6])?;
	let embedding = oa::ml::nn::Embedding::new_from_matrix(weight)?;
	let floats = oa::Matrix::new_from_f32([2], &[0.0, 1.0])?;
	assert_eq!(
		embedding
			.forward(&floats)
			.err()
			.expect("floating-point embedding indices were accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);

	let values = oa::Matrix::new_from_f32([2, 3], &[0.0; 6])?;
	assert_eq!(
		values
			.reshape([5])
			.err()
			.expect("element-changing reshape was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	let scalar = values.reshape([]);
	assert_eq!(
		scalar
			.err()
			.expect("non-scalar matrix was reshaped to scalar")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	Ok(())
});

test_vk!(
	out_of_range_embedding_index_produces_nan_without_oob_access,
	runtime,
	{
		let weight = oa::Matrix::new_from_f32([2, 2], &[1.0, 2.0, 3.0, 4.0])?;
		let indices = oa::Matrix::new_from_slice([2], &[1_u32, 2])?;
		let embedding = oa::ml::nn::Embedding::new_from_matrix(weight)?;
		let values = embedding.forward(&indices)?.read_f32()?;
		assert_eq!(&values[..2], &[3.0, 4.0]);
		assert!(values[2..].iter().all(|value| value.is_nan()));
		Ok(())
	}
);

test_vk!(
	ml_training_contracts_reject_invalid_shapes_and_dtypes,
	runtime,
	{
		let input = oa::Matrix::new_from_f32([2, 2], &[0.0; 4])?;
		let weight = oa::Matrix::new_from_f32([3, 2], &[0.0; 6])?;
		let wrong_bias = oa::Matrix::new_from_f32([2], &[0.0; 2])?;
		assert_eq!(
			oa::ml::nn::Linear::new_from_matrices(weight, wrong_bias)
				.err()
				.expect("invalid linear contract was accepted")
				.kind(),
			oa::ErrorKind::InvalidArgument
		);

		let logits = oa::Matrix::new_from_f32([2, 3], &[0.0; 6])?;
		let floating_targets = oa::Matrix::new_from_f32([2], &[0.0; 2])?;
		let error = oa::ml::loss::cross_entropy(&logits, &floating_targets)
			.err()
			.expect("floating targets were accepted");
		assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);
		let wrong_targets = oa::Matrix::new_from_slice([1], &[0_u32])?;
		let error = oa::ml::loss::cross_entropy(&logits, &wrong_targets)
			.err()
			.expect("shape-mismatched targets were accepted");
		assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);

		let targets = oa::Matrix::new_from_slice([2], &[0_u32, 2])?;
		let layer = oa::ml::nn::Linear::new_with_seed(2, 3, 7)?;
		let output = layer.forward(&input)?;
		let foreign_runtime = oa::Runtime::new()?;
		let foreign_targets = oa::Matrix::new_from_slice_on(&foreign_runtime, [2], &[0_u32, 2])?;
		let error = oa::ml::loss::cross_entropy(&output, &foreign_targets)
			.err()
			.expect("foreign targets were accepted");
		assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);
		let valid_loss = oa::ml::loss::cross_entropy(&output, &targets)?;
		assert!(valid_loss.shape().is_empty());
		Ok(())
	}
);

test_vk!(cross_entropy_accepts_donor_32bit_target_dtypes, runtime, {
	let logits = oa::Matrix::new_from_f32([2, 3], &[1.0, 2.0, 3.0, -1.0, 0.5, 0.25])?;
	let unsigned_targets = oa::Matrix::new_from_slice([2], &[2_u32, 1])?;
	let signed_targets = oa::Matrix::new_from_slice([2], &[2_i32, 1])?;
	let unsigned_loss = oa::ml::loss::cross_entropy(&logits, &unsigned_targets)?.read_f32()?[0];
	let signed_loss = oa::ml::loss::cross_entropy(&logits, &signed_targets)?.read_f32()?[0];
	assert_eq!(unsigned_loss.to_bits(), signed_loss.to_bits());

	let tape = oa::ml::GradientTape::new();
	let signed_loss = oa::ml::loss::cross_entropy(&logits, &signed_targets)?;
	tape.backward(&signed_loss)?;
	let negative_targets = oa::Matrix::new_from_slice([2], &[-1_i32, 1])?;
	let invalid_loss = oa::ml::loss::cross_entropy(&logits, &negative_targets)?;
	assert!(invalid_loss.read_f32()?[0].is_nan());
	Ok(())
});

test_vk!(
	out_of_range_cross_entropy_target_produces_nan_without_oob_access,
	runtime,
	{
		let logits = oa::Matrix::new_from_f32([1, 3], &[1.0, 2.0, 3.0])?;
		let targets = oa::Matrix::new_from_slice([1], &[3_u32])?;
		let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
		assert!(loss.read_f32()?[0].is_nan());
		Ok(())
	}
);

test_vk!(
	backward_rejects_a_parameter_changed_after_forward,
	runtime,
	{
		let input = oa::Matrix::new_from_f32([1, 2], &[1.0, -1.0])?;
		let targets = oa::Matrix::new_from_slice([1], &[0_u32])?;
		let layer = oa::ml::nn::Linear::new_with_seed(2, 2, 99)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;

		let first_tape = oa::ml::GradientTape::new();
		let first_logits = layer.forward(&input)?;
		let first_loss = oa::ml::loss::cross_entropy(&first_logits, &targets)?;
		first_tape.backward(&first_loss)?;
		let _ = first_loss.read_f32()?;

		let stale_tape = oa::ml::GradientTape::new();
		let stale_logits = layer.forward(&input)?;
		let stale_loss = oa::ml::loss::cross_entropy(&stale_logits, &targets)?;
		optimizer.step()?;
		let error = stale_tape
			.backward(&stale_loss)
			.expect_err("backward accepted a changed saved parameter");
		assert_eq!(error.kind(), oa::ErrorKind::FailedPrecondition);
		assert!(error.message().contains("changed after"));
		Ok(())
	}
);

test_vk!(
	backward_rejects_an_embedding_changed_after_forward,
	runtime,
	{
		let embedding_weight = oa::Matrix::new_from_f32([3, 2], &[0.1, 0.2, -0.3, 0.4, 0.5, -0.6])?;
		let linear_weight = oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, 0.3, 0.4])?;
		let linear_bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		let indices = oa::Matrix::new_from_slice([2], &[0_u32, 2])?;
		let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
		let embedding = oa::ml::nn::Embedding::new_from_matrix(embedding_weight)?;
		let projection = oa::ml::nn::Linear::new_from_matrices(linear_weight, linear_bias)?;
		let mut optimizer = oa::ml::AdamW::new(embedding.parameters(), 0.01)?;

		let first_tape = oa::ml::GradientTape::new();
		let first_embedded = embedding.forward(&indices)?;
		let first_logits = projection.forward(&first_embedded)?;
		let first_loss = oa::ml::loss::cross_entropy(&first_logits, &targets)?;
		first_tape.backward(&first_loss)?;
		let _ = first_loss.read_f32()?;

		let stale_tape = oa::ml::GradientTape::new();
		let stale_embedded = embedding.forward(&indices)?;
		let stale_logits = projection.forward(&stale_embedded)?;
		let stale_loss = oa::ml::loss::cross_entropy(&stale_logits, &targets)?;
		optimizer.step()?;
		let error = stale_tape
			.backward(&stale_loss)
			.expect_err("backward accepted a changed saved embedding");
		assert_eq!(error.kind(), oa::ErrorKind::FailedPrecondition);
		assert!(error.message().contains("changed after"));
		Ok(())
	}
);

test_vk!(
	captured_amp_checkpoint_resumes_bitwise_in_fresh_process,
	runtime,
	{
		use oa::ml::{
			AdamW, CheckpointManager, CheckpointManagerConfig, Module, RunState, TrainingProgram,
			load_run_state, nn::Linear, optim::GradScaler, save_checkpoint, save_run_state,
		};

		const NORMAL: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
		const OVERFLOW: [f32; 4] = [f32::MAX; 4];
		let child_directory = std::env::var_os("OA_AMP_RESUME_CHILD_DIR");
		let directory = child_directory
			.as_ref()
			.map(std::path::PathBuf::from)
			.unwrap_or_else(|| {
				std::env::temp_dir().join(format!("oa-captured-amp-resume-{}", std::process::id()))
			});
		let manager_config = CheckpointManagerConfig {
			directory: directory.clone(),
			model_name: "scaled".into(),
			..CheckpointManagerConfig::new()
		};
		let run = |model: &Linear,
		           optimizer: &mut AdamW,
		           scaler: &mut GradScaler,
		           batches: &[[f32; 4]]|
		 -> oa::Result<()> {
			let input = oa::Matrix::new_from_f32([2, 2], &NORMAL)?;
			let target = oa::Matrix::new_from_f32([2, 2], &[0.5, -0.5, 0.25, -0.25])?;
			let mut program = TrainingProgram::capture_scaled(&runtime, optimizer, scaler, |scaler| {
				let tape = oa::ml::GradientTape::new();
				let prediction = model.forward(&input)?;
				let loss = oa::ml::loss::mse(&prediction, &target)?;
				tape.backward(&scaler.scale_loss(&loss)?)?;
				Ok(loss)
			})?;
			for batch in batches {
				program.upload_input(&input, batch)?;
				program.replay_and_wait(&runtime, optimizer)?;
			}
			Ok(())
		};
		let save_result = |stem: &str, model: &Linear, optimizer: &AdamW, scaler: &GradScaler| {
			save_checkpoint(directory.join(format!("{stem}.oam")), model, optimizer)?;
			save_run_state(
				&directory.join(format!("{stem}.runstate")),
				&RunState {
					scaler: Some(scaler.capture_state()?),
					..RunState::new(0, i64::from(optimizer.step_count()))
				},
			)
		};
		let prefix = [NORMAL, OVERFLOW, NORMAL];
		let suffix = [NORMAL, NORMAL, OVERFLOW, NORMAL, NORMAL, NORMAL];

		if child_directory.is_some() {
			let model = Linear::new_with_seed(2, 2, 31)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.5)?;
			let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 2)?;
			let manager = CheckpointManager::new(&runtime, manager_config)?;
			let state = manager.load_latest_run_state()?;
			manager.load_latest_into(&model, &mut optimizer)?;
			assert_eq!(optimizer.step_count(), 3);
			assert_eq!(state.loader_cursor, 3);
			let scaler_state = state.scaler.expect("saved scaler state");
			assert_eq!(scaler_state.growth_tracker, 1);
			scaler.restore_state(scaler_state)?;
			run(&model, &mut optimizer, &mut scaler, &suffix)?;
			save_result("resumed", &model, &optimizer, &scaler)?;
			return Ok(());
		}

		{
			let model = Linear::new_with_seed(2, 2, 17)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.01)?;
			let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 2)?;
			let mut manager = CheckpointManager::new(&runtime, manager_config)?;
			run(&model, &mut optimizer, &mut scaler, &prefix)?;
			let state = RunState {
				scaler: Some(scaler.capture_state()?),
				..RunState::new(0, 3)
			};
			let path =
				manager.save_incremental_with_run_state(&model, &optimizer, 3, 1.0, None, Some(&state))?;
			assert_eq!(
				std::fs::read(path).expect("checkpoint file")[4..8],
				4_u32.to_le_bytes()
			);

			let model = Linear::new_with_seed(2, 2, 17)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.01)?;
			let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 2)?;
			run(
				&model,
				&mut optimizer,
				&mut scaler,
				&[prefix.as_slice(), suffix.as_slice()].concat(),
			)?;
			save_result("reference", &model, &optimizer, &scaler)?;
		}

		let status = std::process::Command::new(std::env::current_exe().expect("test binary"))
			.args([
				"training::captured_amp_checkpoint_resumes_bitwise_in_fresh_process",
				"--exact",
				"--ignored",
				"--nocapture",
			])
			.env("OA_AMP_RESUME_CHILD_DIR", &directory)
			.status()
			.expect("spawn captured AMP resume child");
		assert!(status.success(), "captured AMP resume child failed");
		assert_eq!(
			std::fs::read(directory.join("resumed.oam")).expect("resumed model and moments"),
			std::fs::read(directory.join("reference.oam")).expect("reference model and moments"),
		);
		assert_eq!(
			load_run_state(&directory.join("resumed.runstate"))?,
			load_run_state(&directory.join("reference.runstate"))?,
		);
		std::fs::remove_dir_all(&directory).expect("remove AMP checkpoints");
		Ok(())
	}
);

test_vk!(
	captured_dropout_recapture_and_fresh_process_resume_match_uninterrupted,
	runtime,
	{
		use std::rc::Rc;

		use oa::Matrix;
		use oa::ml::{
			AdamW, CheckpointManager, CheckpointManagerConfig, Module, ModuleRegistry, RngStreamPosition,
			RunState, TrainingProgram, capture_rng_states, load_run_state,
			nn::{Dropout, Linear},
			restore_rng_states, save_checkpoint, save_run_state,
		};

		struct DropoutMlp {
			fc1: Rc<Linear>,
			drop: Rc<Dropout>,
			fc2: Rc<Linear>,
			registry: ModuleRegistry,
		}

		impl DropoutMlp {
			fn new(seed: u64) -> oa::Result<Self> {
				let fc1 = Rc::new(Linear::new_with_seed(4, 8, seed)?);
				let drop = Rc::new(Dropout::new_with_seed(0.5, 1337)?);
				let fc2 = Rc::new(Linear::new_with_seed(8, 2, seed.wrapping_add(1))?);
				let mut registry = ModuleRegistry::new();
				registry.register_module("fc1", Rc::clone(&fc1) as Rc<dyn Module>)?;
				registry.register_module("drop", Rc::clone(&drop) as Rc<dyn Module>)?;
				registry.register_module("fc2", Rc::clone(&fc2) as Rc<dyn Module>)?;
				Ok(Self {
					fc1,
					drop,
					fc2,
					registry,
				})
			}
		}

		impl Module for DropoutMlp {
			fn forward(&self, input: &Matrix) -> oa::Result<Matrix> {
				let hidden = self.fc1.forward(input)?;
				let hidden = self.drop.forward(&hidden)?;
				self.fc2.forward(&hidden)
			}

			fn registry(&self) -> &ModuleRegistry {
				&self.registry
			}
		}

		let child_directory = std::env::var_os("OA_DROPOUT_CAPTURED_CHILD_DIR");
		let directory = child_directory
			.as_ref()
			.map(std::path::PathBuf::from)
			.unwrap_or_else(|| {
				std::env::temp_dir().join(format!("oa-captured-dropout-resume-{}", std::process::id()))
			});
		let manager_config = CheckpointManagerConfig {
			directory: directory.clone(),
			model_name: "captured_dropout".into(),
			..CheckpointManagerConfig::new()
		};
		let batches: [[f32; 8]; 6] = [
			[1.0, -0.5, 0.25, 0.75, -0.25, 0.5, -1.0, 0.125],
			[0.5, 0.25, -0.75, 1.0, 0.75, -0.5, 0.25, -0.125],
			[-0.5, 1.0, 0.5, -0.25, 0.125, -0.75, 0.5, 0.25],
			[0.25, -1.0, 0.75, 0.5, -0.5, 0.25, 1.0, -0.75],
			[-0.75, 0.5, -0.25, 0.125, 1.0, -0.25, -0.5, 0.75],
			[0.125, 0.75, 1.0, -0.5, -0.75, 0.5, 0.25, -1.0],
		];
		let run = |model: &DropoutMlp, optimizer: &mut AdamW, slice: &[[f32; 8]]| -> oa::Result<()> {
			let input = Matrix::new_from_f32([2, 4], &batches[0])?;
			let target = Matrix::new_from_f32([2, 2], &[0.5, -0.5, 0.25, -0.25])?;
			let mut program = TrainingProgram::capture(&runtime, optimizer, || {
				let tape = oa::ml::GradientTape::new();
				let prediction = model.forward(&input)?;
				let loss = oa::ml::loss::mse(&prediction, &target)?;
				tape.backward(&loss)?;
				Ok(loss)
			})?;
			for batch in slice {
				program.upload_input(&input, batch)?;
				program.replay_and_wait(&runtime, optimizer)?;
			}
			Ok(())
		};
		let save_result = |stem: &str, model: &DropoutMlp, optimizer: &AdamW| -> oa::Result<()> {
			save_checkpoint(directory.join(format!("{stem}.oam")), model, optimizer)?;
			save_run_state(
				&directory.join(format!("{stem}.runstate")),
				&RunState {
					rng_states: capture_rng_states(model)?,
					..RunState::new(0, i64::from(optimizer.step_count()))
				},
			)
		};

		if child_directory.is_some() {
			let model = DropoutMlp::new(0xffff)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.5)?;
			let manager = CheckpointManager::new(&runtime, manager_config)?;
			let run_state = manager.load_latest_run_state()?;
			manager.load_latest_into(&model, &mut optimizer)?;
			assert_eq!(optimizer.step_count(), 2);
			assert_eq!(
				run_state.rng_states,
				vec![RngStreamPosition {
					path: "drop.draw".to_owned(),
					draw: 2,
				}]
			);
			restore_rng_states(&model, &run_state.rng_states)?;
			run(&model, &mut optimizer, &batches[2..])?;
			save_result("resumed", &model, &optimizer)?;
			return Ok(());
		}

		{
			// 1) Uninterrupted 6-replay captured reference.
			let reference_model = DropoutMlp::new(17)?;
			let mut reference_optimizer = AdamW::new(reference_model.all_parameters()?, 0.01)?;
			run(&reference_model, &mut reference_optimizer, &batches)?;
			save_result("reference", &reference_model, &reference_optimizer)?;

			// 2) In-process recapture after 2 replays must preserve the device RNG
			// counter pair and match the uninterrupted 6-replay run bitwise.
			let recaptured_model = DropoutMlp::new(17)?;
			let mut recaptured_optimizer = AdamW::new(recaptured_model.all_parameters()?, 0.01)?;
			run(&recaptured_model, &mut recaptured_optimizer, &batches[..2])?;
			run(&recaptured_model, &mut recaptured_optimizer, &batches[2..])?;
			save_result("recaptured", &recaptured_model, &recaptured_optimizer)?;
			assert_eq!(
				std::fs::read(directory.join("recaptured.oam")).expect("recaptured .oam"),
				std::fs::read(directory.join("reference.oam")).expect("reference .oam"),
			);
			assert_eq!(
				load_run_state(&directory.join("recaptured.runstate"))?,
				load_run_state(&directory.join("reference.runstate"))?,
			);

			// 3) Interrupted 2-replay captured run committed for fresh-process resume.
			let model = DropoutMlp::new(17)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.01)?;
			let mut manager = CheckpointManager::new(&runtime, manager_config)?;
			run(&model, &mut optimizer, &batches[..2])?;
			let state = RunState {
				rng_states: capture_rng_states(&model)?,
				..RunState::new(0, 2)
			};
			manager.save_incremental_with_run_state(&model, &optimizer, 2, 1.0, None, Some(&state))?;
		}

		let mut command = std::process::Command::new(std::env::current_exe().expect("test binary"));
		command
			.args([
				"training::captured_dropout_recapture_and_fresh_process_resume_match_uninterrupted",
				"--exact",
				"--ignored",
				"--nocapture",
			])
			.env("OA_DROPOUT_CAPTURED_CHILD_DIR", &directory);
		if let Ok(index) = std::env::var("OA_TEST_DEVICE_INDEX") {
			command.env("OA_TEST_DEVICE_INDEX", index);
		}
		let status = command
			.status()
			.expect("spawn captured dropout resume child");
		assert!(status.success(), "captured dropout resume child failed");
		assert_eq!(
			std::fs::read(directory.join("resumed.oam")).expect("resumed .oam"),
			std::fs::read(directory.join("reference.oam")).expect("reference .oam"),
		);
		assert_eq!(
			load_run_state(&directory.join("resumed.runstate"))?,
			load_run_state(&directory.join("reference.runstate"))?,
		);
		std::fs::remove_dir_all(&directory).expect("remove captured dropout resume directory");
		Ok(())
	}
);

test_vk!(
	attention_and_dropout_variants_stream_and_restore_rng_state,
	runtime,
	{
		use oa::Matrix;
		use oa::ml::{
			capture_rng_states,
			nn::{AlphaDropout, Dropout2d, MultiHeadAttention},
			restore_rng_states,
		};

		// Non-dropout MultiHeadAttention registers zero RNG streams.
		let plain_attn = MultiHeadAttention::new_with_seed_and_options(8, 2, 4, 0.0, true, 11)?;
		assert!(capture_rng_states(&plain_attn)?.is_empty());

		// Dropout-bearing MultiHeadAttention streams and restores bitwise.
		let attn_a = MultiHeadAttention::new_with_seed_and_options(8, 2, 4, 0.4, true, 11)?;
		let attn_b = MultiHeadAttention::new_with_seed_and_options(8, 2, 4, 0.4, true, 11)?;
		let seq = Matrix::new_from_f32(
			[4, 8],
			&(0..32).map(|i| (i as f32 - 16.0) * 0.1).collect::<Vec<_>>(),
		)?;
		let _ = attn_a.forward(&seq)?;
		let _ = attn_a.forward(&seq)?;
		let saved_attn_rng = capture_rng_states(&attn_a)?;
		assert_eq!(saved_attn_rng.len(), 1);
		assert_eq!(saved_attn_rng[0].path, "dropout_draw");
		assert_eq!(saved_attn_rng[0].draw, 2);
		restore_rng_states(&attn_b, &saved_attn_rng)?;
		assert_eq!(
			attn_a.forward(&seq)?.read_f32()?,
			attn_b.forward(&seq)?.read_f32()?
		);

		// Dropout2d and AlphaDropout register and restore their RNG streams bitwise.
		let d2_a = Dropout2d::new_with_seed(0.5, 77)?;
		let d2_b = Dropout2d::new_with_seed(0.5, 77)?;
		let img = Matrix::new_from_f32([2, 8, 2, 2], &vec![1.0_f32; 64])?;
		let _ = d2_a.forward(&img)?;
		let saved_d2 = capture_rng_states(&d2_a)?;
		assert_eq!(saved_d2[0].draw, 1);
		restore_rng_states(&d2_b, &saved_d2)?;
		assert_eq!(
			d2_a.forward(&img)?.read_f32()?,
			d2_b.forward(&img)?.read_f32()?
		);

		let alpha_a = AlphaDropout::new_with_seed(0.5, 88)?;
		let alpha_b = AlphaDropout::new_with_seed(0.5, 88)?;
		let vec_in = Matrix::new_from_f32([4, 8], &[0.5_f32; 32])?;
		let _ = alpha_a.forward(&vec_in)?;
		let _ = alpha_a.forward(&vec_in)?;
		let saved_alpha = capture_rng_states(&alpha_a)?;
		assert_eq!(saved_alpha[0].draw, 2);
		restore_rng_states(&alpha_b, &saved_alpha)?;
		assert_eq!(
			alpha_a.forward(&vec_in)?.read_f32()?,
			alpha_b.forward(&vec_in)?.read_f32()?
		);
		Ok(())
	}
);
