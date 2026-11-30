use oa::ml::Module;

test_vk!(
	encoder_decoder_constructs_and_enumerates_its_tree,
	runtime,
	{
		let model =
			oa::ml::nn::EncoderDecoder::new_with_seed(11, 13, 4, 3, 8, 16, 2, 2, 1.0e-5, 0x4543_4f44)?;
		assert_eq!(model.source_vocab_size(), 11);
		assert_eq!(model.target_vocab_size(), 13);
		assert_eq!(model.source_context_length(), 4);
		assert_eq!(model.target_context_length(), 3);
		assert_eq!(model.model_width(), 8);
		assert_eq!(model.hidden_width(), 16);
		assert_eq!(model.num_layers(), 2);
		assert_eq!(model.num_heads(), 2);
		assert!(model.encoder_block(0).is_some());
		assert!(model.decoder_block(1).is_some());
		assert!(model.encoder_block(2).is_none());
		let named = model.all_named_parameters()?;
		let paths = named.iter().map(|entry| entry.path()).collect::<Vec<_>>();
		assert_eq!(paths[0], "src_token_embedding.weight");
		assert_eq!(paths[1], "src_position_embedding.weight");
		assert_eq!(paths[2], "tgt_token_embedding.weight");
		assert_eq!(paths[3], "tgt_position_embedding.weight");
		assert!(paths.contains(&"encoder_0.ln_attn.weight"));
		assert!(paths.contains(&"encoder_1.ffn2.bias"));
		assert!(paths.contains(&"decoder_0.self_attn.q_proj.weight"));
		assert!(paths.contains(&"decoder_0.cross_attn.out_proj.weight"));
		assert!(paths.contains(&"decoder_1.ffn2.bias"));
		assert!(paths.contains(&"encoder_norm.weight"));
		assert!(paths.contains(&"decoder_norm.weight"));
		assert_eq!(paths.last().copied(), Some("head.bias"));
		Ok(())
	}
);

test_vk!(
	encoder_decoder_forward_flows_gradients_into_the_encoder,
	runtime,
	{
		let model =
			oa::ml::nn::EncoderDecoder::new_with_seed(7, 9, 4, 3, 8, 16, 1, 2, 1.0e-5, 0x5351_3251)?;
		let source = oa::Matrix::new_from_slice([2, 4], &[1_u32, 2, 3, 4, 5, 6, 0, 1])?;
		let target = oa::Matrix::new_from_slice([2, 3], &[0_u32, 1, 2, 3, 4, 5])?;
		let labels = oa::Matrix::new_from_slice([6], &[1_u32, 2, 3, 4, 5, 6])?;
		let tape = oa::ml::GradientTape::new();
		let logits = model.forward(&source, &target)?;
		assert_eq!(logits.shape(), [6, 9]);
		let loss = oa::ml::loss::cross_entropy(&logits, &labels)?;
		tape.backward(&loss)?;
		for parameter in model.all_parameters()? {
			let gradient = parameter
				.gradient()
				.expect("EncoderDecoder parameter gradient is missing");
			assert!(
				gradient.read_f32()?.iter().all(|value| value.is_finite()),
				"non-finite gradient in EncoderDecoder parameter",
			);
		}
		// Cross-attention must carry loss back through the encoder: source
		// embeddings and encoder block parameters cannot receive nonzero
		// gradients unless the decoder's forward_kv stage differentiates.
		for parameter in model.all_named_parameters()? {
			if !parameter.path().starts_with("src_") && !parameter.path().starts_with("encoder_0") {
				continue;
			}
			let gradient = parameter
				.parameter()
				.gradient()
				.expect("encoder-side parameter gradient is missing");
			assert!(
				gradient.read_f32()?.iter().any(|value| *value != 0.0),
				"{} received an all-zero gradient; cross-attention did not differentiate",
				parameter.path(),
			);
		}
		Ok(())
	}
);

test_vk!(
	multi_head_attention_forward_kv_matches_self_attention_identity,
	runtime,
	{
		// With an identical key/value source and bidirectional visibility,
		// forward_kv reduces to bidirectional self-attention over the same
		// weights; the composed score/softmax/context route must agree with
		// the fused provider within float tolerance.
		let attention = oa::ml::nn::MultiHeadAttention::new_with_seed(8, 2, 3, 0x4b56_4d41)?;
		attention.set_mode(oa::ml::nn::AttentionMode::Bidirectional);
		attention.eval();
		let values = (0..48)
			.map(|index| ((index * 37 % 97) as f32 - 48.0) / 53.0)
			.collect::<Vec<_>>();
		let input = oa::Matrix::new_from_f32([6, 8], &values)?;
		let expected = attention.forward(&input)?;
		let actual = attention.forward_kv(&input, &input)?;
		assert_eq!(actual.shape(), expected.shape());
		let expected = expected.read_f32()?;
		let actual = actual.read_f32()?;
		for (index, (left, right)) in expected.iter().zip(actual.iter()).enumerate() {
			assert!(
				(left - right).abs() <= 1.0e-5,
				"forward_kv diverged from bidirectional self-attention at {index}: {left} vs {right}",
			);
		}
		Ok(())
	}
);

test_vk!(encoder_decoder_rejects_invalid_contracts, runtime, {
	let model = oa::ml::nn::EncoderDecoder::new_with_seed(7, 9, 4, 3, 8, 16, 1, 2, 1.0e-5, 1)?;
	let source = oa::Matrix::new_from_slice([1, 4], &[0_u32, 1, 2, 3])?;
	let target = oa::Matrix::new_from_slice([1, 3], &[0_u32, 1, 2])?;
	let short_source = oa::Matrix::new_from_slice([1, 3], &[0_u32, 1, 2])?;
	assert_eq!(
		model
			.forward(&short_source, &target)
			.err()
			.expect("short source was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	let f32_source = oa::Matrix::new_from_f32([1, 4], &[0.0, 1.0, 2.0, 3.0])?;
	assert_eq!(
		model
			.forward(&f32_source, &target)
			.err()
			.expect("F32 source tokens were accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	let encoder_output = model.encode(&source)?;
	let wrong_batch = oa::Matrix::new_from_slice([2, 3], &[0_u32; 6])?;
	assert_eq!(
		model
			.decode(&wrong_batch, &encoder_output)
			.err()
			.expect("mismatched decode batch was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	let wrong_width = oa::Matrix::new_from_f32([4, 7], &[0.0; 28])?;
	assert_eq!(
		model
			.decode(&target, &wrong_width)
			.err()
			.expect("wrong-width encoder output was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	Ok(())
});

fn key_padding_mask(
	batch: usize,
	heads: usize,
	queries: usize,
	keys: usize,
	valid: usize,
) -> oa::Result<oa::Matrix> {
	// Additive [B*H*S_q, S_k] mask: 0 at visible key positions, -1e9 at
	// padding — identical across query rows since padding is key-side only.
	let mut values = vec![0.0_f32; batch * heads * queries * keys];
	for row in 0..batch * heads * queries {
		for key in valid..keys {
			values[row * keys + key] = -1.0e9;
		}
	}
	oa::Matrix::new_from_f32([batch * heads * queries, keys], &values)
}

test_vk!(
	masked_forward_is_invariant_to_padding_token_content,
	runtime,
	{
		// The decisive padding-mask oracle: positions beyond the valid length
		// are invisible, so changing their token content cannot alter any
		// output. Without masks the same change must alter the output — the
		// control proves the masks actually engage.
		let model =
			oa::ml::nn::EncoderDecoder::new_with_seed(11, 13, 6, 5, 8, 16, 1, 2, 1.0e-5, 0x4d41_534b)?;
		let valid_source = 4_usize;
		let valid_target = 3_usize;
		let source_mask = key_padding_mask(1, 2, 6, 6, valid_source)?;
		let cross_mask = key_padding_mask(1, 2, 5, 6, valid_source)?;
		let target = oa::Matrix::new_from_slice([1, 5], &[1_u32, 2, 3, 0, 0])?;
		let _ = valid_target;

		let source_a = oa::Matrix::new_from_slice([1, 6], &[1_u32, 2, 3, 4, 0, 0])?;
		let source_b = oa::Matrix::new_from_slice([1, 6], &[1_u32, 2, 3, 4, 7, 9])?;
		let logits_a = model
			.forward_masked(&source_a, &target, &source_mask, &cross_mask)?
			.read_f32()?;
		let logits_b = model
			.forward_masked(&source_b, &target, &source_mask, &cross_mask)?
			.read_f32()?;
		assert_eq!(logits_a.len(), logits_b.len());
		for (index, (a, b)) in logits_a.iter().zip(logits_b.iter()).enumerate() {
			assert!(
				(a - b).abs() <= 1.0e-5,
				"masked logit {index} moved with padding content: {a} vs {b}"
			);
		}

		// Control: unmasked forward must be sensitive to the same change.
		let plain_a = model.forward(&source_a, &target)?.read_f32()?;
		let plain_b = model.forward(&source_b, &target)?.read_f32()?;
		let moved = plain_a
			.iter()
			.zip(plain_b.iter())
			.filter(|(a, b)| (*a - *b).abs() > 1.0e-5)
			.count();
		assert!(
			moved > 0,
			"unmasked forward ignored padding content; the control cannot prove masks engage"
		);
		Ok(())
	}
);

test_vk!(masked_forward_still_flows_encoder_gradients, runtime, {
	// Masking must not sever the adjoint path: cross-attention still carries
	// loss into encoder parameters through the masked route.
	let model =
		oa::ml::nn::EncoderDecoder::new_with_seed(7, 9, 4, 3, 8, 16, 1, 1, 1.0e-5, 0x4744_4144)?;
	let source = oa::Matrix::new_from_slice([1, 4], &[1_u32, 2, 3, 0])?;
	let target = oa::Matrix::new_from_slice([1, 3], &[1_u32, 2, 0])?;
	let labels = oa::Matrix::new_from_slice([3], &[2_u32, 3, 1])?;
	let source_mask = key_padding_mask(1, 1, 4, 4, 3)?;
	let cross_mask = key_padding_mask(1, 1, 3, 4, 3)?;
	let tape = oa::ml::GradientTape::new();
	let logits = model.forward_masked(&source, &target, &source_mask, &cross_mask)?;
	let loss = oa::ml::loss::cross_entropy(&logits, &labels)?;
	tape.backward(&loss)?;
	for parameter in model.all_named_parameters()? {
		if !parameter.path().starts_with("src_") && !parameter.path().starts_with("encoder_0") {
			continue;
		}
		let gradient = parameter
			.parameter()
			.gradient()
			.expect("masked encoder-side parameter gradient is missing");
		assert!(
			gradient.read_f32()?.iter().any(|value| *value != 0.0),
			"{} received an all-zero gradient through the masked route",
			parameter.path(),
		);
	}
	Ok(())
});
