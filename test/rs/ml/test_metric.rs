test_vk!(
	metric_host_observations_match_the_device_scalars,
	runtime,
	{
		let loss = oa::Matrix::new_from_f32([1], &[0.375])?;
		assert_eq!(oa::ml::metric::scalar_loss(&loss)?, 0.375);

		let logits = oa::Matrix::new_from_f32(
			[4, 3],
			&[4.0, 4.0, 1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 3.0, 3.0, 1.0, 0.0],
		)?;
		let labels = oa::Matrix::new_from_slice([4], &[0_u32, 1, 0, 0])?;
		assert_eq!(oa::ml::metric::accuracy(&logits, &labels)?, 0.75);
		Ok(())
	}
);

test_vk!(metric_rejects_non_scalar_loss, runtime, {
	let loss = oa::Matrix::new_from_f32([2], &[0.25, 0.5])?;
	let error = oa::ml::metric::scalar_loss(&loss).expect_err("vector loss was accepted");
	assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);
	Ok(())
});

test_vk!(
	precision_recall_f1_and_macro_f1_match_hand_computed_counts,
	runtime,
	{
		// 4 samples, 3 classes. Predictions: argmax rows = [2,1,0,0].
		let logits = oa::Matrix::new_from_f32(
			[4, 3],
			&[1.0, 2.0, 4.0, 0.5, 3.0, 1.0, 2.0, 1.0, 0.5, 4.0, 0.0, 1.0],
		)?;
		let labels = oa::Matrix::new_from_slice([4], &[2_u32, 0, 0, 1])?;
		// class 0: TP=1 (row2), FP=1 (row3), FN=1 (row1) → P=1/2 R=1/2 F1=1/2
		let counts = oa::ml::metric::precision_recall_f1(&logits, &labels, 0)?;
		assert_eq!(counts.true_positives, 1);
		assert_eq!(counts.false_positives, 1);
		assert_eq!(counts.false_negatives, 1);
		assert!((counts.precision() - 0.5).abs() < 1.0e-6);
		assert!((counts.recall() - 0.5).abs() < 1.0e-6);
		assert!((counts.f1() - 0.5).abs() < 1.0e-6);
		// class 2: TP=1, FP=0, FN=0 → F1=1; class 1: TP=0,FN=... absent → 0
		let macro_f1 = oa::ml::metric::macro_f1(&logits, &labels, 3)?;
		assert!((macro_f1 - 0.5).abs() < 1.0e-6, "macro f1 {macro_f1}");
		assert!(oa::ml::metric::precision_recall_f1(&logits, &labels, 3).is_err());
		Ok(())
	}
);

test_vk!(roc_auc_matches_the_rank_sum_oracle_with_ties, runtime, {
	// Perfect separation → 1.0; reversed → 0.0; ties → 0.5 partial credit.
	let perfect = oa::Matrix::new_from_f32([4], &[0.1, 0.2, 0.8, 0.9])?;
	let labels = oa::Matrix::new_from_slice([4], &[0_u32, 0, 1, 1])?;
	assert_eq!(oa::ml::metric::roc_auc(&perfect, &labels)?, 1.0);
	let reversed = oa::Matrix::new_from_f32([4], &[0.9, 0.8, 0.2, 0.1])?;
	assert_eq!(oa::ml::metric::roc_auc(&reversed, &labels)?, 0.0);
	// One tie pair across classes: p(0.9) wins twice, p(0.5) ties n(0.5)
	// and wins over n(0.2) → 3.5/4 pairs.
	let tied = oa::Matrix::new_from_f32([4], &[0.5, 0.2, 0.9, 0.5])?;
	let tied_labels = oa::Matrix::new_from_slice([4], &[0_u32, 0, 1, 1])?;
	let auc = oa::ml::metric::roc_auc(&tied, &tied_labels)?;
	assert!((auc - 0.875).abs() < 1.0e-6, "tied auc {auc}");
	assert!(
		oa::ml::metric::roc_auc(&perfect, &oa::Matrix::new_from_slice([4], &[1_u32; 4])?).is_err()
	);
	Ok(())
});

#[test]
fn bleu_matches_nltk_style_corpus_oracle() -> oa::Result<()> {
	// Perfect single-sentence hypothesis → 1.0.
	let references = vec![vec![1_u32, 2, 3, 4]];
	let hypotheses = vec![vec![1_u32, 2, 3, 4]];
	assert_eq!(oa::ml::metric::bleu(&references, &hypotheses, 4)?, 1.0);
	// Short hypothesis: unigram/bigram/trigram/4-gram precision 1.0 but
	// brevity penalty exp(1 - 4/2) = e^-1.
	let short_hyp = vec![vec![1_u32, 2]];
	assert!((oa::ml::metric::bleu(&references, &short_hyp, 2)? - (-1.0_f32).exp()).abs() < 1.0e-6);
	// No overlap → 0.
	let no_match = vec![vec![9_u32, 9, 9, 9]];
	assert_eq!(oa::ml::metric::bleu(&references, &no_match, 4)?, 0.0);
	assert!(oa::ml::metric::bleu(&references, &hypotheses, 0).is_err());
	assert!(oa::ml::metric::bleu(&references, &[vec![1, 2], vec![3]], 2).is_err());
	Ok(())
}

#[test]
fn weighted_mean_partitioned_aggregation_agrees_with_whole() -> oa::Result<()> {
	// Uneven batches: mean-of-means is wrong by construction; the additive form is exact.
	let batches = [(2.0, 4.0), (1.0, 1.0)]; // (batch mean loss, weight)
	let mean_of_means = (batches[0].0 + batches[1].0) / 2.0;
	let mut whole = oa::ml::metric::WeightedMean::new();
	let mut merged = oa::ml::metric::WeightedMean::new();
	for &(mean, weight) in &batches {
		whole.update(mean * weight, weight)?;
		let mut part = oa::ml::metric::WeightedMean::new();
		part.update(mean * weight, weight)?;
		merged.merge(&part);
	}
	assert!((whole.result() - 1.8).abs() < 1.0e-12);
	assert_eq!(whole, merged);
	assert!(
		(mean_of_means - whole.result()).abs() > 0.1,
		"the oracle must distinguish weighted means from mean-of-means"
	);
	Ok(())
}

#[test]
fn weighted_mean_empty_denominator_is_nan_and_merge_noop() -> oa::Result<()> {
	let empty = oa::ml::metric::WeightedMean::new();
	assert!(empty.result().is_nan());
	let mut nonempty = oa::ml::metric::WeightedMean::new();
	nonempty.update(3.0, 2.0)?;
	let before = nonempty;
	nonempty.merge(&empty);
	assert_eq!(nonempty, before, "merging empty state changed the metric");
	nonempty.reset();
	assert!(nonempty.result().is_nan());
	Ok(())
}

#[test]
fn weighted_mean_rejects_invalid_weights() -> oa::Result<()> {
	let mut metric = oa::ml::metric::WeightedMean::new();
	for weight in [-1.0, f64::NAN, f64::INFINITY] {
		let error = metric
			.update(1.0, weight)
			.expect_err("invalid weight was accepted");
		assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);
	}
	assert!(
		metric.result().is_nan(),
		"rejected updates accumulated state"
	);
	Ok(())
}

test_vk!(
	accuracy_count_partitioned_resolution_agrees_with_whole,
	runtime,
	{
		// 6 samples, 3 classes; predictions [0,1,0, 0,1,2] vs labels [0,0,0, 1,1,2] → correct 1+3=4.
		let logits = oa::Matrix::new_from_f32(
			[6, 3],
			&[
				3.0, 1.0, 0.0, 1.0, 4.0, 0.0, 2.0, 1.0, 0.0, //
				5.0, 1.0, 0.0, 0.0, 3.0, 1.0, 1.0, 2.0, 4.0,
			],
		)?;
		let labels = oa::Matrix::new_from_slice([6], &[0_u32, 0, 0, 1, 1, 2])?;

		let mut whole = oa::ml::metric::AccuracyCount::new();
		whole.record(oa::matrix::categorical_accuracy_count(&logits, &labels)?, 6);

		// Arbitrary uneven partition 4+2 of the same rows.
		let mut merged = oa::ml::metric::AccuracyCount::new();
		let first_logits = oa::Matrix::new_from_f32(
			[4, 3],
			&[3.0, 1.0, 0.0, 1.0, 4.0, 0.0, 2.0, 1.0, 0.0, 5.0, 1.0, 0.0],
		)?;
		let first_labels = oa::Matrix::new_from_slice([4], &[0_u32, 0, 0, 1])?;
		let second_logits = oa::Matrix::new_from_f32([2, 3], &[0.0, 3.0, 1.0, 1.0, 2.0, 4.0])?;
		let second_labels = oa::Matrix::new_from_slice([2], &[1_u32, 2])?;
		for (l, y, n) in [
			(&first_logits, &first_labels, 4),
			(&second_logits, &second_labels, 2),
		] {
			let mut part = oa::ml::metric::AccuracyCount::new();
			part.record(oa::matrix::categorical_accuracy_count(l, y)?, n);
			merged.merge(&mut part);
		}

		assert!(merged.has_pending());
		let whole_result = whole.result()?;
		let merged_result = merged.result()?;
		assert!(
			(whole_result - 4.0 / 6.0).abs() < 1.0e-12,
			"whole {whole_result}"
		);
		assert_eq!(whole_result, merged_result);
		assert!(!merged.has_pending());
		assert_eq!(merged.counts(), (4, 6));

		merged.reset();
		assert!(merged.result()?.is_nan());
		Ok(())
	}
);

test_vk!(
	confusion_counts_match_the_host_oracle_and_merge_exactly,
	runtime,
	{
		// Same fixture as the precision_recall_f1 oracle: predictions [2,1,0,0], labels [2,0,0,1].
		let logits = oa::Matrix::new_from_f32(
			[4, 3],
			&[1.0, 2.0, 4.0, 0.5, 3.0, 1.0, 2.0, 1.0, 0.5, 4.0, 0.0, 1.0],
		)?;
		let labels = oa::Matrix::new_from_slice([4], &[2_u32, 0, 0, 1])?;

		let mut confusion = oa::ml::metric::ConfusionCounts::new(3);
		confusion.update_device(&logits, &labels)?;

		// Class 0: TP=1, FP=1, FN=1 — the same counts the host oracle reports.
		assert_eq!(confusion.class_counts(0), (1, 1, 1));
		let (precision, recall, _) = confusion.micro();
		assert!((confusion.macro_f1() - 0.5).abs() < 1.0e-12);
		assert!(
			(confusion.macro_f1() - f64::from(oa::ml::metric::macro_f1(&logits, &labels, 3)?)).abs()
				< 1.0e-6,
			"mergeable and host-oracle macro F1 disagree"
		);
		assert!(
			(precision - recall).abs() < 1.0e-12,
			"single-label micro P/R must coincide"
		);
		assert!((confusion.accuracy() - 0.5).abs() < 1.0e-12);

		// Uneven partition 3+1 of the same batch merges to identical counts.
		let mut merged = oa::ml::metric::ConfusionCounts::new(3);
		let first_logits =
			oa::Matrix::new_from_f32([3, 3], &[1.0, 2.0, 4.0, 0.5, 3.0, 1.0, 2.0, 1.0, 0.5])?;
		let first_labels = oa::Matrix::new_from_slice([3], &[2_u32, 0, 0])?;
		let second_logits = oa::Matrix::new_from_f32([1, 3], &[4.0, 0.0, 1.0])?;
		let second_labels = oa::Matrix::new_from_slice([1], &[1_u32])?;
		for (l, y) in [
			(&first_logits, &first_labels),
			(&second_logits, &second_labels),
		] {
			let mut part = oa::ml::metric::ConfusionCounts::new(3);
			part.update_device(l, y)?;
			merged.merge(&part)?;
		}
		assert_eq!(
			merged, confusion,
			"partitioned merge disagrees with whole evaluation"
		);

		// Diagonal sum equals the device accuracy count over the same batch.
		let correct = oa::matrix::categorical_accuracy_count(&logits, &labels)?.read::<u32>()?[0];
		let diagonal: u64 = (0..3).map(|c| merged.table()[c * 3 + c]).sum();
		assert_eq!(diagonal, u64::from(correct));

		// Empty state: NaN accuracy, zeroed table after reset.
		let mut empty = oa::ml::metric::ConfusionCounts::new(3);
		assert!(empty.accuracy().is_nan());
		empty.merge(&confusion)?;
		assert_eq!(
			empty.table(),
			confusion.table(),
			"merging into empty state is not identity"
		);
		empty.reset();
		assert!(empty.table().iter().all(|&count| count == 0));
		Ok(())
	}
);

#[test]
fn confusion_counts_reject_mismatched_geometry() -> oa::Result<()> {
	let mut confusion = oa::ml::metric::ConfusionCounts::new(2);
	assert_eq!(
		confusion
			.update(&[0], &[0, 1])
			.expect_err("unpaired input was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	assert_eq!(
		confusion
			.update(&[2], &[0])
			.expect_err("out-of-range class was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	let mut other = oa::ml::metric::ConfusionCounts::new(3);
	assert_eq!(
		confusion
			.merge(&other)
			.expect_err("mismatched merge was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	other.reset();
	Ok(())
}

test_vk!(
	regression_errors_match_hand_computed_moments_and_merge_exactly,
	runtime,
	{
		// errors: [-1, 0.5, 2, -0.5] → |e| sum 4, e² sum 5.5, 4 samples.
		let prediction = oa::Matrix::new_from_f32([2, 2], &[1.0, 2.5, 4.0, 1.5])?;
		let target = oa::Matrix::new_from_f32([2, 2], &[2.0, 2.0, 2.0, 2.0])?;
		let mut errors = oa::ml::metric::RegressionErrors::new();
		errors.update_device(&prediction, &target)?;
		assert!((errors.mae() - 1.0).abs() < 1.0e-5, "mae {}", errors.mae());
		assert!(
			(errors.rmse() - (5.5_f64 / 4.0).sqrt()).abs() < 1.0e-5,
			"rmse {}",
			errors.rmse()
		);
		assert_eq!(errors.samples(), 4);

		// A disjoint second batch merges to exactly the whole-batch answer.
		let half_a = oa::Matrix::new_from_f32([1, 2], &[1.0, 2.5])?;
		let half_b = oa::Matrix::new_from_f32([1, 2], &[4.0, 1.5])?;
		let target_a = oa::Matrix::new_from_f32([1, 2], &[2.0, 2.0])?;
		let target_b = oa::Matrix::new_from_f32([1, 2], &[2.0, 2.0])?;
		let mut partitioned = oa::ml::metric::RegressionErrors::new();
		partitioned.update_device(&half_a, &target_a)?;
		let mut rest = oa::ml::metric::RegressionErrors::new();
		rest.update_device(&half_b, &target_b)?;
		partitioned.merge(&rest);
		assert_eq!(partitioned.samples(), errors.samples());
		assert!(
			(partitioned.mae() - errors.mae()).abs() < 1.0e-12,
			"partitioned mae diverged"
		);
		assert!(
			(partitioned.rmse() - errors.rmse()).abs() < 1.0e-12,
			"partitioned rmse diverged"
		);
		Ok(())
	}
);

test_vk!(regression_errors_empty_is_nan_and_reset_clears, runtime, {
	let errors = oa::ml::metric::RegressionErrors::new();
	assert!(errors.mae().is_nan());
	assert!(errors.rmse().is_nan());
	assert_eq!(errors.samples(), 0);
	let mut accumulated = oa::ml::metric::RegressionErrors::new();
	let prediction = oa::Matrix::new_from_f32([1], &[3.0])?;
	let target = oa::Matrix::new_from_f32([1], &[1.0])?;
	accumulated.update_device(&prediction, &target)?;
	accumulated.reset();
	assert!(accumulated.mae().is_nan());
	assert_eq!(accumulated.samples(), 0);
	Ok(())
});

test_vk!(regression_errors_reject_mismatched_inputs, runtime, {
	let mut errors = oa::ml::metric::RegressionErrors::new();
	let prediction = oa::Matrix::new_from_f32([2], &[1.0, 2.0])?;
	let wrong_shape = oa::Matrix::new_from_f32([3], &[1.0, 2.0, 3.0])?;
	assert_eq!(
		errors
			.update_device(&prediction, &wrong_shape)
			.expect_err("shape mismatch was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	assert_eq!(errors.samples(), 0, "rejected update accumulated state");
	Ok(())
});

test_vk!(
	perplexity_is_token_weighted_not_mean_of_batch_perplexities,
	runtime,
	{
		// Batch A: mean NLL ln(2) over 3 tokens → per-batch perplexity 2.
		// Batch B: mean NLL ln(8) over 1 token → per-batch perplexity 8.
		// Corpus: exp((3 ln2 + ln8) / 4) = exp(ln(2³·8)/4) = exp(ln(64)/4) = 64^0.25.
		let ln2 = 2.0_f64.ln();
		let ln8 = 8.0_f64.ln();
		let mut corpus = oa::ml::metric::Perplexity::new();
		corpus.update(ln2, 3)?;
		corpus.update(ln8, 1)?;
		let expected = 64.0_f64.powf(0.25);
		assert!(
			(corpus.result() - expected).abs() < 1.0e-10,
			"corpus perplexity {} expected {expected}",
			corpus.result()
		);
		let naive_mean_of_batch_perplexities = (2.0 + 8.0) / 2.0;
		assert!(
			(corpus.result() - naive_mean_of_batch_perplexities).abs() > 0.5,
			"token weighting did not diverge from the incorrect batch-mean"
		);
		assert_eq!(corpus.tokens(), 4.0);

		// Partitioned evaluation merges to exactly the whole-corpus answer.
		let mut whole = oa::ml::metric::Perplexity::new();
		whole.update((3.0 * ln2 + ln8) / 4.0, 4)?;
		assert!((whole.result() - corpus.result()).abs() < 1.0e-10);

		// Device scalar observations take the same evaluation plane.
		let nll = oa::Matrix::new_from_f32([1], &[ln2 as f32])?;
		let mut device_observed = oa::ml::metric::Perplexity::new();
		device_observed.update_device(&nll, 3)?;
		device_observed.update(ln8, 1)?;
		assert!(
			(device_observed.result() - corpus.result()).abs() < 1.0e-4,
			"device observation diverged"
		);

		// Empty is NaN; reset clears; non-finite input is rejected.
		assert!(oa::ml::metric::Perplexity::new().result().is_nan());
		assert!(corpus.update(f64::NAN, 1).is_err());
		assert_eq!(corpus.tokens(), 4.0, "rejected update accumulated");
		corpus.reset();
		assert!(corpus.result().is_nan());
		Ok(())
	}
);

test_vk!(topk_accuracy_counts_inclusive_threshold_ties, runtime, {
	// Row 0 [4,4,1]: top-1 correct — ties at the maximum count inclusively.
	// Row 1 [2,3,1] label 2: two strictly above → top-2 wrong, top-3 right.
	// Row 2 [0,1,3] label 1: one strictly above → top-2 correct.
	let logits = oa::Matrix::new_from_f32([3, 3], &[4.0, 4.0, 1.0, 2.0, 3.0, 1.0, 0.0, 1.0, 3.0])?;
	let labels = oa::Matrix::new_from_slice([3], &[0_u32, 2, 1])?;

	let mut top1 = oa::ml::metric::TopKAccuracy::new(1);
	top1.update_device(&logits, &labels)?;
	assert!(
		(top1.result()? - 1.0 / 3.0).abs() < 1.0e-12,
		"top1 {}",
		top1.result()?
	);

	let mut top2 = oa::ml::metric::TopKAccuracy::new(2);
	top2.update_device(&logits, &labels)?;
	assert!(
		(top2.result()? - 2.0 / 3.0).abs() < 1.0e-12,
		"top2 {}",
		top2.result()?
	);

	// k ≥ classes is trivially perfect.
	let mut top3 = oa::ml::metric::TopKAccuracy::new(3);
	top3.update_device(&logits, &labels)?;
	assert_eq!(top3.result()?, 1.0);

	// Partitioned evaluation merges exactly.
	let mut partitioned = oa::ml::metric::TopKAccuracy::new(1);
	partitioned.update_device(&logits, &labels)?;
	let mut first = oa::ml::metric::TopKAccuracy::new(1);
	let row0 = oa::Matrix::new_from_f32([1, 3], &[4.0, 4.0, 1.0])?;
	let label0 = oa::Matrix::new_from_slice([1], &[0_u32])?;
	first.update_device(&row0, &label0)?;
	let mut rest = oa::ml::metric::TopKAccuracy::new(1);
	let rows12 = oa::Matrix::new_from_f32([2, 3], &[2.0, 3.0, 1.0, 0.0, 1.0, 3.0])?;
	let labels12 = oa::Matrix::new_from_slice([2], &[2_u32, 1])?;
	rest.update_device(&rows12, &labels12)?;
	first.merge(&mut rest)?;
	assert_eq!(first.result()?, partitioned.result()?);

	// Rank mismatch and label overflow are rejected; empty is NaN.
	let mut wrong_rank = oa::ml::metric::TopKAccuracy::new(2);
	assert!(first.merge(&mut wrong_rank).is_err());
	assert!(oa::ml::metric::TopKAccuracy::new(1).result()?.is_nan());
	let overflow_label = oa::Matrix::new_from_slice([1], &[3_u32])?;
	assert_eq!(
		oa::ml::metric::TopKAccuracy::new(1)
			.update_device(&row0, &overflow_label)
			.expect_err("out-of-range label was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	Ok(())
});

test_vk!(
	captured_metric_accumulation_counts_across_replays_without_per_step_readback,
	runtime,
	{
		const INPUTS: [[f32; 4]; 4] = [
			[1.0, 0.0, 0.0, 1.0],
			[-1.0, 0.5, 0.25, -0.75],
			[0.5, 1.0, -0.5, -1.0],
			[0.25, -0.5, 1.0, 0.75],
		];
		const TARGETS: [[u32; 2]; 4] = [[0, 1], [1, 0], [0, 1], [1, 0]];
		let input = oa::Matrix::new_from_f32([2, 2], &INPUTS[0])?;
		let target = oa::Matrix::new_from_slice([2], &TARGETS[0])?;
		let layer = oa::ml::nn::Linear::new_with_seed(2, 2, 0x5447)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
		// Mirrored eager layer: same seed and optimizer advance identically, so
		// its per-step pre-update logits mirror the captured forward exactly.
		let eager_layer = oa::ml::nn::Linear::new_with_seed(2, 2, 0x5447)?;
		let mut eager_optimizer = oa::ml::AdamW::new(eager_layer.parameters(), 0.01)?;
		// Run-scoped metric state: persistent accumulator, constant cursors.
		let accumulator = oa::Matrix::new_from_f32([1], &[0.0])?;
		let accumulate_cursor = oa::Matrix::new_from_slice([2], &[0_u32, 0])?;
		let mut expected_correct = 0_u64;
		let mut nonzero_steps = 0_u32;
		let mut program = oa::ml::TrainingProgram::capture(&runtime, &mut optimizer, || {
			let tape = oa::ml::GradientTape::new();
			let logits = layer.forward(&input)?;
			let loss = oa::ml::loss::cross_entropy(&logits, &target)?;
			tape.backward(&loss)?;
			let count = oa::matrix::categorical_accuracy_count(&logits, &target)?;
			let count_f32 = oa::matrix::cast_i32_f32(&count)?;
			oa::ml::matrix::training_accumulate(&accumulator, &count_f32, &accumulate_cursor, 1.0)?;
			Ok(loss)
		})?;
		// The accumulation retains semantic ownership with aliased mutation.
		let semantic = program.semantic_graph();
		let accumulate = semantic
			.operations()
			.iter()
			.find(|operation| operation.name() == "oa::ml::matrix::training_accumulate")
			.expect("captured accumulation must retain semantic ownership");
		assert_eq!(accumulate.mutated_inputs().len(), 1);
		assert_eq!(accumulate.aliases().len(), 1);

		for step in 0..INPUTS.len() {
			if step != 0 {
				program.upload_input(&input, &INPUTS[step])?;
				program.upload_input(&target, &TARGETS[step])?;
			}
			program.replay_and_wait(&runtime, &mut optimizer)?;
			// Mirrored eager oracle: forward the pre-update weights, count
			// correct host-side, then advance the mirror identically.
			let oracle_input = oa::Matrix::new_from_f32([2, 2], &INPUTS[step])?;
			let oracle_target = oa::Matrix::new_from_slice([2], &TARGETS[step])?;
			eager_optimizer.zero_grad();
			let tape = oa::ml::GradientTape::new();
			let oracle_logits = eager_layer.forward(&oracle_input)?;
			let oracle_loss = oa::ml::loss::cross_entropy(&oracle_logits, &oracle_target)?;
			let step_correct = oa::matrix::categorical_accuracy_count(&oracle_logits, &oracle_target)?
				.read::<u32>()?[0] as u64;
			if step_correct > 0 {
				nonzero_steps += 1;
			}
			expected_correct += step_correct;
			tape.backward(&oracle_loss)?;
			drop(oracle_loss);
			eager_optimizer.step()?;
		}
		// One readback at the boundary — never per step. The accumulated count
		// must equal the mirrored oracle exactly, proving both that replay
		// executes the accumulation and that counts compound across replays
		// rather than overwriting.
		let accumulated = accumulator.read_f32()?[0];
		assert_eq!(
			accumulated, expected_correct as f32,
			"accumulated count {accumulated} != mirrored oracle {expected_correct}"
		);
		assert!(expected_correct > 0, "oracle fixture is degenerate");
		assert!(
			nonzero_steps >= 2,
			"fixture must have at least two nonzero-count steps to exclude overwrite coincidence"
		);

		// Reset executes as a device operation in overwrite mode: no host
		// write touches the accumulator after allocation.
		let zeros = oa::Matrix::new_from_f32([1], &[0.0])?;
		let overwrite_cursor = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
		oa::ml::matrix::training_accumulate(&accumulator, &zeros, &overwrite_cursor, 1.0)?;
		let reset_value = accumulator.read_f32()?[0];
		assert_eq!(
			reset_value, 0.0,
			"overwrite-mode reset did not zero the accumulator"
		);
		Ok(())
	}
);

test_vk!(
	topk_accuracy_record_device_and_captured_counter_match_exact_oracle,
	runtime,
	{
		// Exact inclusive host oracle: a sample is top-k correct when fewer than k
		// classes have a logit strictly greater than the target class logit.
		let host_topk_correct = |logits: &[f32], labels: &[i64], classes: usize, k: usize| -> u64 {
			let mut correct = 0_u64;
			for (row, &label) in labels.iter().enumerate() {
				let row_slice = &logits[row * classes..(row + 1) * classes];
				let target = row_slice[label as usize];
				let strictly_above = row_slice.iter().filter(|&&v| v > target).count();
				if strictly_above < k {
					correct += 1;
				}
			}
			correct
		};

		// Two uneven odd-shape batches covering ties, negative logits, and all 3 label dtypes.
		const CLASSES: usize = 7;
		let logits_a: [f32; 5 * CLASSES] = [
			1.0, 2.0, 2.0, -1.0, 0.5, -3.0, 0.0, // label 1 -> tie at top (strictly_above=0)
			-5.0, -2.0, -1.0, -3.0, -4.0, -6.0, -7.0, // label 3 -> 3rd (-1,-2 strictly above => 2)
			0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, // all tied (strictly_above=0)
			9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, // label 6 -> 7th (strictly_above=6)
			-0.1, 3.5, 3.4, 3.4, 1.0, 0.0, -2.0, // label 2 -> tie for 2nd (strictly_above=1)
		];
		let labels_a_i64: [i64; 5] = [1, 3, 4, 6, 2];
		let logits_b: [f32; 3 * CLASSES] = [
			4.0, 1.0, 4.0, 2.0, 0.0, -1.0, 3.0, // label 6 -> 3rd (4.0, 4.0 strictly above => 2)
			0.0, 5.0, 1.0, 2.0, 3.0, 4.0, -1.0, // label 5 -> 2nd (5.0 strictly above => 1)
			-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -0.5, // label 6 -> 1st (strictly_above=0)
		];
		let labels_b_i64: [i64; 3] = [6, 5, 6];

		let mat_logits_a = oa::Matrix::new_from_f32([5, CLASSES], &logits_a)?;
		let mat_logits_b = oa::Matrix::new_from_f32([3, CLASSES], &logits_b)?;
		let mat_labels_a_u8 = oa::Matrix::new_from_slice([5], &[1_u8, 3, 4, 6, 2])?;
		let mat_labels_b_u32 = oa::Matrix::new_from_slice([3], &[6_u32, 5, 6])?;
		let mat_labels_b_i32 = oa::Matrix::new_from_slice([3], &[6_i32, 5, 6])?;

		for k in [1_usize, 2, 3, 7] {
			let expected_a = host_topk_correct(&logits_a, &labels_a_i64, CLASSES, k);
			let expected_b = host_topk_correct(&logits_b, &labels_b_i64, CLASSES, k);
			let expected_ratio = (expected_a + expected_b) as f64 / 8.0;

			// Direct device counters across U8, U32, and I32 label dtypes.
			let (c_a, inv_a) =
				oa::ml::matrix::topk_accuracy_count_checked(&mat_logits_a, &mat_labels_a_u8, k)?;
			assert_eq!(c_a.read::<u32>()?[0] as u64, expected_a);
			assert_eq!(inv_a.read::<u32>()?[0], 0);
			let c_b_u32 = oa::ml::matrix::topk_accuracy_count(&mat_logits_b, &mat_labels_b_u32, k)?;
			let c_b_i32 = oa::ml::matrix::topk_accuracy_count(&mat_logits_b, &mat_labels_b_i32, k)?;
			assert_eq!(c_b_u32.read::<u32>()?[0] as u64, expected_b);
			assert_eq!(c_b_i32.read::<u32>()?[0] as u64, expected_b);

			// Deferred grouped device recording + merge with zero per-batch readback.
			let mut acc_a = oa::ml::metric::TopKAccuracy::new(k);
			acc_a.record_device(&mat_logits_a, &mat_labels_a_u8)?;
			assert!(acc_a.has_pending());
			let mut acc_b = oa::ml::metric::TopKAccuracy::new(k);
			acc_b.record_device(&mat_logits_b, &mat_labels_b_i32)?;
			assert!(acc_b.has_pending());
			acc_a.merge(&mut acc_b)?;
			assert!(acc_a.has_pending());
			assert_eq!(acc_a.samples(), 8);
			let actual = acc_a.result()?;
			assert!(!acc_a.has_pending());
			assert!(
				(actual - expected_ratio).abs() < 1.0e-12,
				"top-{k}: actual {actual} != expected {expected_ratio}"
			);
		}

		// Negative I32 and out-of-range labels fail on resolve() / result().
		let negative_i32 = oa::Matrix::new_from_slice([3], &[0_i32, -1, 2])?;
		let mut bad = oa::ml::metric::TopKAccuracy::new(2);
		bad.record_device(&mat_logits_b, &negative_i32)?;
		assert_eq!(
			bad
				.resolve()
				.expect_err("negative I32 label must fail on resolve")
				.kind(),
			oa::ErrorKind::InvalidArgument
		);

		// Captured TrainingProgram composes topk_accuracy_count with training_accumulate
		// across replays without per-step host readback.
		let input = oa::Matrix::new_from_f32([2, 3], &[1.0, 0.0, -1.0, -1.0, 0.5, 1.0])?;
		let target = oa::Matrix::new_from_slice([2], &[0_u32, 2])?;
		let layer = oa::ml::nn::Linear::new_with_seed(3, 4, 0x7091)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
		let mirror = oa::ml::nn::Linear::new_with_seed(3, 4, 0x7091)?;
		let mut mirror_opt = oa::ml::AdamW::new(mirror.parameters(), 0.01)?;
		let accumulator = oa::Matrix::new_from_f32([1], &[0.0])?;
		let cursor = oa::Matrix::new_from_slice([2], &[0_u32, 0])?;
		let mut program = oa::ml::TrainingProgram::capture(&runtime, &mut optimizer, || {
			let tape = oa::ml::GradientTape::new();
			let logits = layer.forward(&input)?;
			let loss = oa::ml::loss::cross_entropy(&logits, &target)?;
			tape.backward(&loss)?;
			let count = oa::ml::matrix::topk_accuracy_count(&logits, &target, 2)?;
			let count_f32 = oa::matrix::cast_i32_f32(&count)?;
			oa::ml::matrix::training_accumulate(&accumulator, &count_f32, &cursor, 1.0)?;
			Ok(loss)
		})?;
		let mut expected_total = 0_u64;
		for _ in 0..3 {
			program.replay_and_wait(&runtime, &mut optimizer)?;
			mirror_opt.zero_grad();
			let tape = oa::ml::GradientTape::new();
			let logits = mirror.forward(&input)?;
			let loss = oa::ml::loss::cross_entropy(&logits, &target)?;
			expected_total +=
				oa::ml::matrix::topk_accuracy_count(&logits, &target, 2)?.read::<u32>()?[0] as u64;
			tape.backward(&loss)?;
			drop(loss);
			mirror_opt.step()?;
		}
		assert_eq!(accumulator.read_f32()?[0], expected_total as f32);
		Ok(())
	}
);

test_vk!(
	streaming_binary_curves_matches_exact_host_roc_and_pr_auc_and_merges_identically,
	runtime,
	{
		let _ = &runtime;
		let scores: [f32; 20] = [
			0.95, 0.90, 0.85, 0.85, 0.78, 0.72, 0.65, 0.60, 0.55, 0.55, 0.50, 0.44, 0.40, 0.35, 0.30,
			0.25, 0.20, 0.15, 0.10, 0.05,
		];
		let labels: [u32; 20] = [1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0];

		// Exact-host ROC-AUC and PR-AUC with ties.
		let scores_mat = oa::Matrix::new_from_f32([20], &scores)?;
		let labels_mat = oa::Matrix::new_from_slice([20], &labels)?;
		let exact_roc = oa::ml::metric::roc_auc(&scores_mat, &labels_mat)? as f64;
		let exact_pr = oa::ml::metric::pr_auc(&scores_mat, &labels_mat)? as f64;
		// Independent tie-grouped step-wise average precision reference:
		// sorted scores have 8 positives; distinct tie groups in descending score order.
		let mut order: Vec<usize> = (0..scores.len()).collect();
		order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
		let total_pos = labels.iter().filter(|&&l| l == 1).count() as f64;
		let mut tp = 0.0_f64;
		let mut fp = 0.0_f64;
		let mut prev_recall = 0.0_f64;
		let mut ref_pr = 0.0_f64;
		let mut idx = 0;
		while idx < order.len() {
			let s = scores[order[idx]];
			while idx < order.len() && scores[order[idx]] == s {
				if labels[order[idx]] == 1 {
					tp += 1.0;
				} else {
					fp += 1.0;
				}
				idx += 1;
			}
			let recall = tp / total_pos;
			let precision = tp / (tp + fp);
			ref_pr += (recall - prev_recall) * precision;
			prev_recall = recall;
		}
		assert!(
			(exact_pr - ref_pr).abs() < 1.0e-6,
			"exact pr_auc {exact_pr} != reference {ref_pr}"
		);

		// Streaming approximate curves with explicit threshold reporting.
		let mut whole = oa::ml::metric::StreamingBinaryCurves::new(1024)?;
		let thresholds = whole.thresholds();
		assert_eq!(thresholds.len(), 1025);
		assert_eq!(thresholds[0], 0.0);
		assert_eq!(thresholds[1024], 1.0);
		assert!(thresholds.windows(2).all(|w| w[0] < w[1]));

		whole.update(&scores, &labels)?;
		assert_eq!(whole.positives(), 8);
		assert_eq!(whole.negatives(), 12);
		assert_eq!(whole.samples(), 20);
		assert!(
			(whole.roc_auc() - exact_roc).abs() < 1.0e-3,
			"streaming roc {} vs exact {}",
			whole.roc_auc(),
			exact_roc
		);
		assert!(
			(whole.pr_auc() - exact_pr).abs() < 1.0e-3,
			"streaming pr {} vs exact {}",
			whole.pr_auc(),
			exact_pr
		);

		// Unevenly partitioned device updates (U8, U32, I32) merge bitwise identically.
		let mut p0 = oa::ml::metric::StreamingBinaryCurves::new(1024)?;
		let mut p1 = oa::ml::metric::StreamingBinaryCurves::new(1024)?;
		let mut p2 = oa::ml::metric::StreamingBinaryCurves::new(1024)?;
		p0.update_device(
			&oa::Matrix::new_from_f32([7], &scores[..7])?,
			&oa::Matrix::new_from_slice([7], &[1_u8, 1, 1, 0, 1, 0, 1])?,
		)?;
		p1.update_device(
			&oa::Matrix::new_from_f32([6], &scores[7..13])?,
			&oa::Matrix::new_from_slice([6], &labels[7..13])?,
		)?;
		p2.update_device(
			&oa::Matrix::new_from_f32([7], &scores[13..])?,
			&oa::Matrix::new_from_slice([7], &[0_i32, 1, 0, 0, 0, 0, 0])?,
		)?;
		p0.merge(&p1)?;
		p0.merge(&p2)?;
		assert_eq!(p0.roc_auc().to_bits(), whole.roc_auc().to_bits());
		assert_eq!(p0.pr_auc().to_bits(), whole.pr_auc().to_bits());

		// Custom range clamping, empty/single-class NaN, and invalid input rejections.
		let mut ranged = oa::ml::metric::StreamingBinaryCurves::with_range(64, -2.0, 2.0)?;
		ranged.update(&[-5.0, 5.0], &[0, 1])?;
		assert_eq!(ranged.roc_auc(), 1.0);
		assert_eq!(ranged.pr_auc(), 1.0);
		ranged.reset();
		assert!(ranged.roc_auc().is_nan());
		assert!(ranged.pr_auc().is_nan());
		ranged.update(&[0.5, 0.8], &[1, 1])?;
		assert!(ranged.roc_auc().is_nan());
		assert_eq!(ranged.pr_auc(), 1.0);

		let other_bins = oa::ml::metric::StreamingBinaryCurves::new(32)?;
		assert!(whole.merge(&other_bins).is_err());
		assert!(whole.update(&[f32::NAN], &[1]).is_err());
		assert!(whole.update(&[0.5], &[2]).is_err());
		let two_scores = oa::Matrix::new_from_f32([2], &[0.5, 0.2])?;
		let two_zeros = oa::Matrix::new_from_slice([2], &[0_u32, 0])?;
		assert!(oa::ml::metric::pr_auc(&two_scores, &two_zeros).is_err());
		Ok(())
	}
);

test_vk!(
	si_sdr_is_scale_and_dc_invariant_and_matches_an_oracle,
	runtime,
	{
		// ref has zero mean; perturb it with the orthogonal zero-mean vector
		// [1,1,-1,-1] so the projection is computable by hand.
		let reference = oa::Matrix::new_from_f32([4], &[1.0, -1.0, 1.0, -1.0])?;
		let estimate = oa::Matrix::new_from_f32([4], &[1.2, -0.8, 0.8, -0.8])?;
		// de-meaned est = [1.1,-0.9,0.7,-0.9]; scale = 3.6/4 = 0.9;
		// target energy 3.24, residual [0.2,0,-0.2,0] energy 0.08 -> 16.07 dB.
		let value = oa::ml::metric::si_sdr(&estimate, &reference)?;
		assert!((value - 16.0748).abs() < 0.01, "si_sdr {value}");

		// Rescale plus a DC offset: SI-SDR is invariant to both.
		let transformed = oa::Matrix::new_from_f32([4], &[6.5, -3.5, 4.5, -3.5])?;
		let invariant = oa::ml::metric::si_sdr(&transformed, &reference)?;
		assert!((invariant - value).abs() < 0.01, "invariant {invariant}");

		// Exact reconstruction diverges to +inf.
		let exact = oa::ml::metric::si_sdr(&reference, &reference)?;
		assert!(exact.is_infinite() && exact > 0.0, "exact {exact}");

		// Contract errors: shape mismatch, empty, non-F32, silent reference.
		let mismatched = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		assert!(oa::ml::metric::si_sdr(&mismatched, &reference).is_err());
		let silent = oa::Matrix::new_from_f32([4], &[0.25; 4])?;
		assert!(oa::ml::metric::si_sdr(&estimate, &silent).is_err());
		let integral = oa::Matrix::new_from_slice([4], &[1_i32, -1, 1, -1])?;
		assert!(oa::ml::metric::si_sdr(&integral, &reference).is_err());
		Ok(())
	}
);

fn splitmix(index: usize, seed: u64) -> f64 {
	let mut z = seed.wrapping_add((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
	z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
	z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
	z ^= z >> 31;
	(z >> 40) as f64 / (1u64 << 24) as f64 * 2.0 - 1.0
}

fn speech_like(count: usize, rate: u32, base: f64, phase: f64) -> Vec<f32> {
	(0..count)
		.map(|i| {
			let t = i as f64;
			let env = 0.6 + 0.4 * (2.0 * std::f64::consts::PI * 3.7 * t / rate as f64 + phase).sin();
			let sig = (2.0 * std::f64::consts::PI * base * t / rate as f64 + phase).sin()
				+ 0.5 * (2.0 * std::f64::consts::PI * 2.3 * base * t / rate as f64).sin()
				+ 0.25 * (2.0 * std::f64::consts::PI * 3.7 * base * t / rate as f64).sin();
			(0.2 * env * sig) as f32
		})
		.collect()
}

test_vk!(
	stoi_matches_pystoi_oracle_and_rejects_contract_violations,
	runtime,
	{
		// Oracle values computed with pystoi 0.4.1 (MIT) on this exact
		// deterministic recipe: stoi(x, x+n) at each sample rate.
		for (rate, expected) in [
			(16_000u32, 0.518_994_f32),
			(10_000, 0.522_383),
			(48_000, 0.563_441),
		] {
			let count = rate as usize;
			let clean = speech_like(count, rate, 220.0, 0.3);
			let degraded: Vec<f32> = clean
				.iter()
				.enumerate()
				.map(|(i, &v)| (f64::from(v) + 0.05 * splitmix(i, u64::from(rate))) as f32)
				.collect();
			let reference = oa::Matrix::new_from_f32([count], &clean)?;
			let estimate = oa::Matrix::new_from_f32([count], &degraded)?;
			let value = oa::ml::metric::stoi(&estimate, &reference, rate)?;
			assert!(
				(value - expected).abs() < 0.005,
				"stoi {value} vs pystoi {expected} at {rate} Hz"
			);
			let identity = oa::ml::metric::stoi(&reference, &reference, rate)?;
			assert!(
				(identity - 1.0).abs() < 0.005,
				"stoi(x, x) {identity} at {rate} Hz"
			);
		}

		// Contract errors: shape mismatch, empty, non-F32, zero rate.
		let reference = oa::Matrix::new_from_f32([16_000], &speech_like(16_000, 16_000, 220.0, 0.3))?;
		let estimate = oa::Matrix::new_from_f32([16_000], &speech_like(16_000, 16_000, 260.0, 1.1))?;
		let mismatched = oa::Matrix::new_from_f32([8], &[0.0; 8])?;
		assert!(oa::ml::metric::stoi(&mismatched, &reference, 16_000).is_err());
		assert!(oa::ml::metric::stoi(&estimate, &reference, 0).is_err());
		let integral = oa::Matrix::new_from_slice([16_000], &[1_i32; 16_000])?;
		assert!(oa::ml::metric::stoi(&integral, &reference, 16_000).is_err());
		let silent = oa::Matrix::new_from_f32([16_000], &[0.0; 16_000])?;
		assert!(oa::ml::metric::stoi(&estimate, &silent, 16_000).is_err());
		Ok(())
	}
);
