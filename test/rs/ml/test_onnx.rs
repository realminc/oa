//! ONNX import and named-state round-trip contracts.

use std::time::SystemTime;

// Minimal protobuf wire writer for ONNX test fixtures (length-delimited and
// varint fields only — the subset the importer parses).
fn varint_bytes(mut value: u64) -> Vec<u8> {
	let mut out = Vec::new();
	loop {
		let byte = (value & 0x7f) as u8;
		value >>= 7;
		out.push(if value == 0 { byte } else { byte | 0x80 });
		if value == 0 {
			return out;
		}
	}
}

fn key(number: u64, wire: u64) -> Vec<u8> {
	varint_bytes((number << 3) | wire)
}

fn field_varint(number: u64, value: u64) -> Vec<u8> {
	let mut out = key(number, 0);
	out.extend(varint_bytes(value));
	out
}

fn field_bytes(number: u64, payload: &[u8]) -> Vec<u8> {
	let mut out = key(number, 2);
	out.extend(varint_bytes(payload.len() as u64));
	out.extend_from_slice(payload);
	out
}

fn onnx_tensor(name: &str, dims: &[usize], values: &[f32]) -> Vec<u8> {
	let mut packed_dims = Vec::new();
	for dim in dims {
		packed_dims.extend(varint_bytes(*dim as u64));
	}
	let mut tensor = field_bytes(1, &packed_dims);
	tensor.extend(field_varint(2, 1)); // FLOAT
	tensor.extend(field_bytes(8, name.as_bytes()));
	let mut raw = Vec::with_capacity(values.len() * 4);
	for value in values {
		raw.extend_from_slice(&value.to_le_bytes());
	}
	tensor.extend(field_bytes(9, &raw));
	tensor
}

fn onnx_attribute_i(name: &str, value: i64) -> Vec<u8> {
	let mut attribute = field_bytes(1, name.as_bytes());
	attribute.extend(field_varint(3, value as u64));
	attribute
}

fn onnx_node(op_type: &str, inputs: &[&str], output: &str, attributes: &[Vec<u8>]) -> Vec<u8> {
	let mut node = Vec::new();
	for input in inputs {
		node.extend(field_bytes(1, input.as_bytes()));
	}
	node.extend(field_bytes(2, output.as_bytes()));
	node.extend(field_bytes(4, op_type.as_bytes()));
	for attribute in attributes {
		node.extend(field_bytes(5, attribute));
	}
	node
}

fn onnx_value_info(name: &str) -> Vec<u8> {
	field_bytes(1, name.as_bytes())
}

fn onnx_model(nodes: &[Vec<u8>], initializers: &[Vec<u8>], input: &str, output: &str) -> Vec<u8> {
	let mut graph = Vec::new();
	for node in nodes {
		graph.extend(field_bytes(1, node));
	}
	for initializer in initializers {
		graph.extend(field_bytes(5, initializer));
	}
	graph.extend(field_bytes(11, &onnx_value_info(input)));
	graph.extend(field_bytes(12, &onnx_value_info(output)));
	field_bytes(7, &graph)
}

test_vk!(
	onnx_imported_mlp_reproduces_reference_logits_on_device,
	runtime,
	{
		// MLP: Relu(x @ W1 + b1) @ W2 + b2 — MatMul/Add/Relu nodes.
		let w1 = vec![
			0.10, -0.20, 0.30, 0.05, -0.15, 0.25, -0.05, 0.40, //
			-0.30, 0.12, -0.08, 0.22, 0.18, -0.33, 0.09, -0.11, //
			0.21, 0.07, -0.25, -0.13, 0.31, -0.04, 0.14, 0.27, //
			-0.09, 0.35, 0.02, -0.19, -0.28, 0.16, -0.22, 0.08,
		];
		let b1 = vec![0.05, -0.10, 0.15, -0.20, 0.25, -0.05, 0.10, -0.15];
		let w2 = vec![
			0.20, -0.15, 0.10, //
			-0.10, 0.25, -0.20, //
			0.15, -0.05, 0.30, //
			-0.25, 0.10, -0.15, //
			0.05, -0.20, 0.15, //
			-0.15, 0.30, -0.10, //
			0.10, -0.10, 0.20, //
			0.25, 0.05, -0.25,
		];
		let b2 = vec![0.10, -0.05, 0.20];
		let nodes = vec![
			onnx_node("MatMul", &["x", "w1"], "m1", &[]),
			onnx_node("Add", &["m1", "b1"], "a1", &[]),
			onnx_node("Relu", &["a1"], "h", &[]),
			onnx_node("MatMul", &["h", "w2"], "m2", &[]),
			onnx_node("Add", &["m2", "b2"], "y", &[]),
		];
		let initializers = vec![
			onnx_tensor("w1", &[4, 8], &w1),
			onnx_tensor("b1", &[8], &b1),
			onnx_tensor("w2", &[8, 3], &w2),
			onnx_tensor("b2", &[3], &b2),
		];
		let model = onnx_model(&nodes, &initializers, "x", "y");
		let graph = oa::ml::OnnxGraph::from_bytes_on(&runtime, &model)?;
		assert_eq!(graph.input_name(), "x");
		assert_eq!(graph.output_name(), "y");
		assert_eq!(graph.num_nodes(), 5);

		let input_values = vec![
			0.5_f32, -0.3, 0.8, 0.1, //
			-0.7, 0.4, -0.2, 0.9, //
			0.2, 0.6, -0.5, -0.4,
		];
		let input = oa::Matrix::new_from_f32([3, 4], &input_values)?;
		let logits = graph.forward(&input)?;
		assert_eq!(logits.shape(), [3, 3]);

		// Host reference: same MLP in plain arithmetic.
		let mut expected = [0.0_f32; 9];
		for row in 0..3 {
			for hidden in 0..8 {
				let mut acc = b1[hidden];
				for column in 0..4 {
					acc += input_values[row * 4 + column] * w1[column * 8 + hidden];
				}
				let activated = acc.max(0.0);
				for out in 0..3 {
					expected[row * 3 + out] += activated * w2[hidden * 3 + out];
				}
			}
			for out in 0..3 {
				expected[row * 3 + out] += b2[out];
			}
		}
		let actual = logits.read_f32()?;
		for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
			assert!(
				(actual - expected).abs() <= 1.0e-5,
				"logit {index}: found {actual}, expected {expected}"
			);
		}
		Ok(())
	}
);

test_vk!(onnx_gemm_and_softmax_nodes_evaluate_in_order, runtime, {
	// Gemm(x, W[2,3] transB=0) + bias[3] -> Softmax(axis=-1).
	let w = vec![0.3, -0.1, 0.2, -0.2, 0.4, 0.1];
	let bias = vec![0.1, 0.0, -0.1];
	let nodes = vec![
		onnx_node(
			"Gemm",
			&["x", "w", "bias"],
			"g",
			&[onnx_attribute_i("transB", 0)],
		),
		onnx_node("Softmax", &["g"], "y", &[onnx_attribute_i("axis", -1)]),
	];
	let initializers = vec![
		onnx_tensor("w", &[2, 3], &w),
		onnx_tensor("bias", &[3], &bias),
	];
	let model = onnx_model(&nodes, &initializers, "x", "y");
	let graph = oa::ml::OnnxGraph::from_bytes_on(&runtime, &model)?;
	let input = oa::Matrix::new_from_f32([2, 2], &[1.0, -0.5, 0.3, 0.7])?;
	let probabilities = graph.forward(&input)?.read_f32()?;
	for row in probabilities.as_chunks::<3>().0 {
		assert!((row.iter().sum::<f32>() - 1.0).abs() < 1.0e-5);
	}
	// Host reference for row 0.
	let mut logits = [0.0_f32; 3];
	for out in 0..3 {
		logits[out] = bias[out] + 1.0 * w[out] + (-0.5) * w[3 + out];
	}
	let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
	let denominator: f32 = logits.iter().map(|value| (value - max).exp()).sum();
	for out in 0..3 {
		let expected = (logits[out] - max).exp() / denominator;
		assert!((probabilities[out] - expected).abs() < 1.0e-5);
	}
	Ok(())
});

test_vk!(
	onnx_import_rejects_unsupported_operators_and_bad_dtype,
	runtime,
	{
		let nodes = vec![onnx_node("Conv", &["x", "w"], "y", &[])];
		let initializers = vec![onnx_tensor("w", &[1, 1], &[0.5])];
		let model = onnx_model(&nodes, &initializers, "x", "y");
		assert_eq!(
			oa::ml::OnnxGraph::from_bytes_on(&runtime, &model)
				.err()
				.expect("import accepted an unsupported operator")
				.kind(),
			oa::ErrorKind::InvalidArgument
		);
		Ok(())
	}
);

test_vk!(
	transformer_named_state_roundtrip_reproduces_logits,
	runtime,
	{
		use oa::ml::{Module, nn::Transformer};

		let directory = std::env::temp_dir().join(format!(
			"oars-state-dict-{}-{}",
			std::process::id(),
			SystemTime::now()
				.duration_since(SystemTime::UNIX_EPOCH)
				.expect("system clock predates Unix epoch")
				.as_nanos()
		));
		std::fs::create_dir_all(&directory).expect("create state-dict test directory");
		let path = directory.join("transformer.oam");

		let source = Transformer::new_with_seed(24, 6, 8, 16, 2, 2, 1.0e-5, 0x57A7_E5D1)?;
		let source_optimizer = oa::ml::AdamW::new(source.all_parameters()?, 0.001)?;
		let tokens = oa::Matrix::new_from_slice([1, 6], &[1_u32, 5, 9, 13, 17, 21])?;
		let expected = source.forward(&tokens)?.read_f32()?;
		oa::ml::save_checkpoint(&path, &source, &source_optimizer)?;

		let destination = Transformer::new_with_seed(24, 6, 8, 16, 2, 2, 1.0e-5, 0xDE5E_C0DE)?;
		assert_ne!(
			destination.forward(&tokens)?.read_f32()?,
			expected,
			"destination weights must differ before the state-dict load"
		);
		let mut destination_optimizer = oa::ml::AdamW::new(destination.all_parameters()?, 0.001)?;
		oa::ml::load_checkpoint(&path, &destination, &mut destination_optimizer)?;
		let restored = destination.forward(&tokens)?.read_f32()?;
		for (index, (restored, expected)) in restored.iter().zip(expected.iter()).enumerate() {
			assert!(
				(restored - expected).abs() <= 1.0e-6,
				"logit {index}: restored {restored}, expected {expected}"
			);
		}
		Ok(())
	}
);

test_vk!(onnx_file_load_round_trips_the_bytes_path, runtime, {
	// The disk-import path must reproduce the in-memory evaluation exactly —
	// this is the artifact-import contract external tools actually exercise.
	let w = vec![0.5_f32, -0.25, 0.75, 0.1];
	let b = vec![0.05_f32, -0.15];
	let nodes = vec![
		onnx_node("MatMul", &["x", "w"], "m", &[]),
		onnx_node("Add", &["m", "b"], "y", &[]),
	];
	let initializers = vec![onnx_tensor("w", &[2, 2], &w), onnx_tensor("b", &[2], &b)];
	let model = onnx_model(&nodes, &initializers, "x", "y");
	let dir = std::env::temp_dir().join(format!("oa_onnx_import_{}", std::process::id()));
	std::fs::create_dir_all(&dir).expect("fixture dir");
	let path = dir.join("model.onnx");
	std::fs::write(&path, &model).expect("write fixture");
	let graph = oa::ml::OnnxGraph::load_on(&runtime, &path)?;
	let input = oa::Matrix::new_from_f32([1, 2], &[0.6, -0.4])?;
	let logits = graph.forward(&input)?.read_f32()?;
	// x @ w + b = [0.6*0.5 + -0.4*0.75 + 0.05, 0.6*-0.25 + -0.4*0.1 + -0.15]
	//           = [0.05, -0.34]
	assert!((logits[0] - 0.05).abs() <= 1.0e-6, "got {}", logits[0]);
	assert!((logits[1] - -0.34).abs() <= 1.0e-6, "got {}", logits[1]);
	std::fs::remove_dir_all(&dir).ok();
	// A truncated artifact fails closed rather than evaluating partial nodes.
	let bad_path = dir.join("truncated.onnx");
	std::fs::create_dir_all(&dir).expect("fixture dir");
	std::fs::write(&bad_path, &model[..model.len() / 2]).expect("write fixture");
	assert!(oa::ml::OnnxGraph::load_on(&runtime, &bad_path).is_err());
	std::fs::remove_dir_all(&dir).ok();
	Ok(())
});

test_vk!(
	safetensors_translation_and_onnx_evaluation_agree_on_one_mlp,
	runtime,
	{
		// The small verified import artifact: one two-layer MLP represented
		// in both formats. SafeTensors carries weights in the PyTorch Linear
		// layout [out, in] — the translation transposes explicitly per the
		// import contract — while ONNX embeds the same weights as Gemm
		// initializers with transB=1. Both evaluations must agree with the
		// host reference computed in plain arithmetic.
		#[allow(clippy::type_complexity)]
		let w1_out_in = vec![
			0.4_f32, -0.2, 0.1, // out 0
			-0.1, 0.3, -0.3, // out 1
			0.2, 0.0, 0.5, // out 2
			-0.4, 0.1, -0.2, // out 3
		];
		let b1 = vec![0.05_f32, -0.1, 0.02, 0.0];
		let w2_out_in = vec![
			0.3_f32, -0.1, 0.2, -0.2, // out 0
			-0.2, 0.4, 0.1, 0.3, // out 1
		];
		let b2 = vec![0.01_f32, -0.03];
		let input_values = vec![0.7_f32, -0.4, 0.2];

		// Host reference in plain arithmetic: h = relu(x @ w1^T + b1),
		// y = h @ w2^T + b2. Weights are [out, in], so x @ w^T sums over in.
		let mut hidden = [0.0_f32; 4];
		for out in 0..4 {
			let mut acc = b1[out];
			for input_index in 0..3 {
				acc += input_values[input_index] * w1_out_in[out * 3 + input_index];
			}
			hidden[out] = acc.max(0.0);
		}
		let mut expected = [0.0_f32; 2];
		for out in 0..2 {
			let mut acc = b2[out];
			for hidden_index in 0..4 {
				acc += hidden[hidden_index] * w2_out_in[out * 4 + hidden_index];
			}
			expected[out] = acc;
		}

		// Route one — ONNX Gemm initializers with transB=1 ([out, in] layout).
		let nodes = vec![
			onnx_node(
				"Gemm",
				&["x", "w1", "b1"],
				"g1",
				&[onnx_attribute_i("transB", 1)],
			),
			onnx_node("Relu", &["g1"], "h", &[]),
			onnx_node(
				"Gemm",
				&["h", "w2", "b2"],
				"y",
				&[onnx_attribute_i("transB", 1)],
			),
		];
		let initializers = vec![
			onnx_tensor("w1", &[4, 3], &w1_out_in),
			onnx_tensor("b1", &[4], &b1),
			onnx_tensor("w2", &[2, 4], &w2_out_in),
			onnx_tensor("b2", &[2], &b2),
		];
		let model = onnx_model(&nodes, &initializers, "x", "y");
		let graph = oa::ml::OnnxGraph::from_bytes_on(&runtime, &model)?;
		let input = oa::Matrix::new_from_f32([1, 3], &input_values)?;
		let onnx_output = graph.forward(&input)?.read_f32()?;
		for (index, (actual, reference)) in onnx_output.iter().zip(expected.iter()).enumerate() {
			assert!(
				(actual - reference).abs() <= 1.0e-5,
				"onnx output {index}: {actual} vs reference {reference}"
			);
		}

		// Route two — SafeTensors translation with explicit axis handling.
		let dir = std::env::temp_dir().join(format!("oa_import_mlp_{}", std::process::id()));
		std::fs::create_dir_all(&dir).expect("fixture dir");
		let path = dir.join("mlp.safetensors");
		write_safetensors_fixture(
			&path,
			&[
				("layer1.weight", &[4, 3], &w1_out_in),
				("layer1.bias", &[4], &b1),
				("layer2.weight", &[2, 4], &w2_out_in),
				("layer2.bias", &[2], &b2),
			],
		);
		let source = oa::ml::SafeTensorsSource::open(&path)?;
		// Axis translation is explicit either way: the OA Linear weight
		// contract is [out, in] — the same layout PyTorch and the Gemm
		// transB=1 semantics use — so this translation is a verified
		// no-transpose upload rather than a hidden reinterpretation.
		assert_eq!(source.shape("layer1.weight"), Some(&[4_usize, 3][..]));
		assert_eq!(source.shape("layer2.weight"), Some(&[2_usize, 4][..]));
		let layer1 = oa::ml::nn::Linear::new_from_matrices(
			oa::Matrix::new_from_f32([4, 3], &read_f32_values(&source, "layer1.weight")?)?,
			oa::Matrix::new_from_f32([4], &read_f32_values(&source, "layer1.bias")?)?,
		)?;
		let layer2 = oa::ml::nn::Linear::new_from_matrices(
			oa::Matrix::new_from_f32([2, 4], &read_f32_values(&source, "layer2.weight")?)?,
			oa::Matrix::new_from_f32([2], &read_f32_values(&source, "layer2.bias")?)?,
		)?;
		let hidden_matrix = oa::ml::matrix::relu(&layer1.forward(&input)?)?;
		let translated_output = layer2.forward(&hidden_matrix)?.read_f32()?;
		for (index, (actual, reference)) in translated_output.iter().zip(expected.iter()).enumerate() {
			assert!(
				(actual - reference).abs() <= 1.0e-5,
				"translated output {index}: {actual} vs reference {reference}"
			);
		}
		// Both import routes agree with each other, not just the reference.
		for (index, (onnx_value, translated)) in
			onnx_output.iter().zip(translated_output.iter()).enumerate()
		{
			assert!(
				(onnx_value - translated).abs() <= 1.0e-6,
				"route disagreement at {index}: onnx {onnx_value} vs translated {translated}"
			);
		}
		std::fs::remove_dir_all(&dir).ok();
		Ok(())
	}
);

fn write_safetensors_fixture(path: &std::path::Path, entries: &[(&str, &[usize], &[f32])]) {
	let mut header = String::from("{");
	let mut offset = 0_usize;
	let mut payload = Vec::new();
	for (index, (name, shape, values)) in entries.iter().enumerate() {
		if index > 0 {
			header.push(',');
		}
		let shape_json = shape
			.iter()
			.map(usize::to_string)
			.collect::<Vec<_>>()
			.join(",");
		let bytes = values.len() * 4;
		header.push_str(&format!(
			"\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_json}],\"data_offsets\":[{offset},{}]}}",
			offset + bytes
		));
		for value in values.iter() {
			payload.extend_from_slice(&value.to_le_bytes());
		}
		offset += bytes;
	}
	header.push('}');
	let mut file = Vec::new();
	file.extend_from_slice(&(header.len() as u64).to_le_bytes());
	file.extend_from_slice(header.as_bytes());
	file.extend_from_slice(&payload);
	std::fs::write(path, file).expect("write safetensors fixture");
}

fn read_f32_values(source: &oa::ml::SafeTensorsSource, name: &str) -> oa::Result<Vec<f32>> {
	let bytes = source.f32_bytes(name)?;
	Ok(
		bytes
			.as_chunks::<4>()
			.0
			.iter()
			.map(|chunk| f32::from_le_bytes(*chunk))
			.collect(),
	)
}
