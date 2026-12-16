//! ANILM prior training lifecycle.

use std::{cell::Cell, path::PathBuf, rc::Rc};

use oa::{
	Error, Matrix, Result, Runtime, matrix,
	ml::{
		AdamW, CheckpointCallback, CheckpointManager, CheckpointManagerConfig, GradientTape,
		JsonlLoggerCallback, LinearWarmupCosineScheduler, LossAggregation, LossMetric, LrScheduler,
		Module, ProgressBarCallback, StepScalar, SummaryCallback, Training, TrainingConfig,
		ValidationCallback, loss,
	},
};

use super::{
	PriorSpecialTokens, PriorValidationConfig, PriorValidationReport, StageCheckpointConfig,
	build_prior_windows, epoch_window_order, evaluate_prior, gather_prior_batch_into, splitmix64,
};
use crate::anilm::AnilmPrior;

/// Frozen text features associated with each motion-token sequence.
///
/// Each entry of `by_sequence` is a row-major collection of one or more
/// `feature_dim` caption embeddings. Training selects captions with the donor's
/// deterministic `(seed + epoch + sequence) % caption_count` rule.
#[derive(Clone, Copy, Debug)]
pub struct PriorConditioning<'data> {
	/// Flattened caption-feature rows for every token sequence.
	pub by_sequence: &'data [Vec<f32>],
	/// Scalar width of one caption feature.
	pub feature_dim: usize,
	/// Base caption-selection seed.
	pub seed: u64,
}

/// Complete optimizer and iteration policy for [`train_prior`].
#[derive(Clone, Debug, PartialEq)]
pub struct PriorTrainingConfig {
	/// Number of complete passes through the true-boundary window inventory.
	pub epochs: u64,
	/// Cap on optimizer steps per epoch; `0` uses the full window inventory.
	pub steps_per_epoch: u64,
	/// Fixed rows per optimizer step. The final logical batch wraps cyclically,
	/// matching the donor application.
	pub batch_size: usize,
	/// Number of next-token pairs in each row.
	pub window_len: usize,
	/// Peak AdamW learning rate.
	pub learning_rate: f32,
	/// Final cosine learning rate.
	pub minimum_learning_rate: f32,
	/// Number of optimizer steps in the linear warmup.
	pub warmup_steps: u64,
	/// Decoupled AdamW weight decay.
	pub weight_decay: f32,
	/// Collect exact Vulkan timestamp evidence for every step.
	pub enable_gpu_timing: bool,
	/// Print the standard OA progress bar and final training summary.
	pub show_progress: bool,
	/// Deterministic per-epoch window-shuffle seed; zero preserves sequential order.
	pub shuffle_seed: u64,
	/// Classifier-free guidance conditioning dropout probability in `[0, 1)`.
	pub cfg_dropout: f32,
	/// Residual/embedding dropout probability in `[0, 1)` applied while training.
	pub residual_dropout: f32,
	/// Optional native model/optimizer/progress checkpoint policy.
	pub checkpoint: Option<StageCheckpointConfig>,
	/// Optional JSONL metrics sink appended per step under `var/metrics`.
	pub metrics_path: Option<PathBuf>,
}

impl Default for PriorTrainingConfig {
	fn default() -> Self {
		Self {
			epochs: 100,
			steps_per_epoch: 0,
			batch_size: 32,
			window_len: 129,
			learning_rate: 1.0e-4,
			minimum_learning_rate: 1.0e-6,
			warmup_steps: 100,
			weight_decay: 0.01,
			enable_gpu_timing: true,
			show_progress: true,
			shuffle_seed: 42,
			cfg_dropout: 0.0,
			residual_dropout: 0.0,
			checkpoint: None,
			metrics_path: None,
		}
	}
}

/// Final evidence from one ANILM prior training run.
#[derive(Clone, Debug, PartialEq)]
pub struct PriorTrainingReport {
	/// Completed optimizer steps.
	pub steps: u64,
	/// Number of logical steps in each epoch.
	pub steps_per_epoch: u64,
	/// First completed loss.
	pub initial_loss: f32,
	/// Last completed loss.
	pub final_loss: f32,
	/// Arithmetic mean of all completed step losses.
	pub mean_loss: f64,
	/// Total measured wall time in seconds.
	pub wall_seconds: f64,
	/// Mean measured device milliseconds per step, or zero when disabled.
	pub gpu_mean_ms: f64,
	/// Median measured device milliseconds per step, or zero when disabled.
	pub gpu_median_ms: f64,
	/// 95th-percentile device milliseconds per step, or zero when disabled.
	pub gpu_p95_ms: f64,
	/// Completed step restored before this process began, or zero for a fresh run.
	pub resumed_from_step: u64,
	/// Number of whole-program capture fallbacks during this stage (expected 0).
	pub capture_fallbacks: u64,
	/// Most recent held-out result, when validation was configured.
	pub validation: Option<PriorValidationReport>,
}

/// Borrowed held-out corpus evaluated at every completed prior epoch.
#[derive(Clone, Copy)]
pub struct PriorValidation<'data> {
	/// Held-out motion-token sequences.
	pub sequences: &'data [Vec<i32>],
	/// Optional held-out frozen text features.
	pub conditioning: Option<PriorConditioning<'data>>,
	/// Validation batching policy.
	pub config: PriorValidationConfig,
}

/// Train an ANILM prior with true-boundary token windows and compiled replay
/// through the shared OA iterator/callback lifecycle.
///
/// Masked cross-entropy uses the fixed `batch_tokens` push-constant denominator
/// multiplied by a per-step device scalar `batch_tokens / valid_count`, giving
/// exact valid-token normalization and exact logits gradients under compiled
/// Vulkan graph replay.
///
/// # Errors
///
/// Returns an error for invalid configuration, token or conditioning data,
/// model/configuration mismatch, allocation, autograd, optimizer, runtime,
/// timing, metric, or callback failure. A non-finite completed loss is rejected.
pub fn train_prior(
	runtime: &Runtime,
	prior: &AnilmPrior,
	sequences: &[Vec<i32>],
	conditioning: Option<PriorConditioning<'_>>,
	config: PriorTrainingConfig,
) -> Result<PriorTrainingReport> {
	train_prior_with_validation(runtime, prior, sequences, conditioning, None, config)
}

/// Train the prior and evaluate one held-out corpus at every epoch end.
///
/// This is the same training implementation as [`train_prior`]; the extra
/// argument only attaches OA's shared [`ValidationCallback`] callback.
///
/// # Errors
///
/// Returns the same errors as [`train_prior`], plus held-out evaluation or
/// callback failures.
pub fn train_prior_with_validation(
	runtime: &Runtime,
	prior: &AnilmPrior,
	sequences: &[Vec<i32>],
	conditioning: Option<PriorConditioning<'_>>,
	validation: Option<PriorValidation<'_>>,
	config: PriorTrainingConfig,
) -> Result<PriorTrainingReport> {
	validate_training_config(prior, sequences, conditioning, &config)?;
	let windows = build_prior_windows(sequences, config.window_len)?;
	if windows.is_empty() {
		return Err(Error::invalid_argument(
			"ANILM prior training requires at least one token sequence",
		));
	}
	let full_steps_per_epoch = u64::try_from(windows.len().div_ceil(config.batch_size))
		.map_err(|_| Error::resource_exhausted("ANILM prior steps per epoch exceed u64"))?;
	let steps_per_epoch = if config.steps_per_epoch == 0 {
		full_steps_per_epoch
	} else {
		config.steps_per_epoch.min(full_steps_per_epoch)
	};
	let total_steps = config
		.epochs
		.checked_mul(steps_per_epoch)
		.ok_or_else(|| Error::resource_exhausted("ANILM prior total step count exceeds u64"))?;
	if config.warmup_steps >= total_steps {
		return Err(Error::invalid_argument(
			"ANILM prior warmup must be shorter than the training run",
		));
	}
	let special = PriorSpecialTokens {
		som: prior.config().som_token,
		eom: prior.config().eom_token,
		pad: prior.config().pad_token,
	};
	let batch_tokens = config
		.batch_size
		.checked_mul(config.window_len)
		.ok_or_else(|| Error::resource_exhausted("ANILM prior batch token count overflows usize"))?;
	let model_sequence = config
		.window_len
		.checked_add(usize::from(conditioning.is_some()))
		.ok_or_else(|| Error::resource_exhausted("ANILM prior sequence length overflows usize"))?;
	prior.prewarm_position_cache(config.batch_size, model_sequence)?;
	let mut optimizer = AdamW::new_with_hyperparameters(
		prior.all_parameters()?,
		config.learning_rate,
		0.9,
		0.99,
		1.0e-8,
		config.weight_decay,
	)?;
	let mut checkpoint_manager = config
		.checkpoint
		.as_ref()
		.map(|checkpoint| {
			CheckpointManager::new(
				runtime,
				CheckpointManagerConfig {
					directory: checkpoint.directory.clone(),
					model_name: checkpoint.model_name.clone(),
					context: checkpoint.context.clone(),
					max_keep: checkpoint.max_keep,
					save_best: true,
					metric_name: if validation.is_some() {
						"val_loss".to_owned()
					} else {
						"cross_entropy".to_owned()
					},
					lower_is_better: true,
				},
			)
		})
		.transpose()?;
	let resumed_from_step = match (config.checkpoint.as_ref(), checkpoint_manager.as_mut()) {
		(Some(checkpoint), Some(manager)) if checkpoint.resume => {
			manager.resume_latest_into(prior, &mut optimizer)?
		}
		_ => 0,
	};
	let schedule = LinearWarmupCosineScheduler::new(
		config.warmup_steps,
		total_steps,
		config.learning_rate,
		config.minimum_learning_rate,
	)?;
	optimizer.set_learning_rate(schedule.learning_rate(resumed_from_step.saturating_add(1)))?;
	let mut schedule_callback = oa::ml::LearningRateCallback::new(&schedule);
	let mut loss_metric = LossMetric::new("cross_entropy", LossAggregation::Mean);
	let mut progress = ProgressBarCallback::default();
	let mut summary = SummaryCallback::new();
	let latest_validation = Rc::new(Cell::new(None));
	let mut validation_callback = validation
		.map(|specification| {
			let latest_validation = Rc::clone(&latest_validation);
			ValidationCallback::new(
				move |_| {
					let report = evaluate_prior(
						runtime,
						prior,
						specification.sequences,
						specification.conditioning,
						specification.config,
					)?;
					latest_validation.set(Some(report));
					Ok(report.callback_result())
				},
				"val_loss",
				0,
			)
		})
		.transpose()?;
	let validation_metric = validation_callback.as_ref().map(ValidationCallback::metric);
	let mut checkpoint_callback = match (config.checkpoint.as_ref(), checkpoint_manager.as_mut()) {
		(Some(checkpoint), Some(manager)) => {
			let mut callback = CheckpointCallback::new(manager, prior);
			callback.set_save_every(checkpoint.save_every);
			callback.set_restore_best(checkpoint.restore_best);
			callback.set_verbose(checkpoint.verbose);
			if let Some(metric) = validation_metric {
				callback.set_validation_metric(metric);
			}
			Some(callback)
		}
		_ => None,
	};
	let mut metrics_logger = config.metrics_path.as_ref().map(JsonlLoggerCallback::new);
	let mut training = Training::new(
		runtime,
		&mut optimizer,
		TrainingConfig {
			initial_step: resumed_from_step,
			total_steps,
			steps_per_epoch,
			batch_size: config.batch_size as u64,
			sequence_length: config.window_len as u64,
			sequence_unit: "token".into(),
			timer_name: "anilm_prior_step".into(),
			enable_gpu_timing: config.enable_gpu_timing,
			..TrainingConfig::default()
		},
	)?;
	training.add_metric(&mut loss_metric);
	if let Some(callback) = validation_callback.as_mut() {
		training.add_callback(callback);
	}
	if let Some(callback) = checkpoint_callback.as_mut() {
		training.add_callback(callback);
	}
	training.add_callback(&mut schedule_callback);
	if let Some(logger) = metrics_logger.as_mut() {
		training.add_callback(logger);
	}
	if config.show_progress {
		training.add_callback(&mut progress);
		training.add_callback(&mut summary);
	}

	let mut completed_steps = resumed_from_step;
	let mut initial_loss = None;
	let mut current_epoch = u64::MAX;
	let mut order = Vec::new();
	let mut input_buf = vec![special.pad; batch_tokens];
	let mut target_buf = vec![special.pad; batch_tokens];
	let mut mask_buf = vec![0.0_f32; batch_tokens];
	let mut text_buf = conditioning
		.map(|source| vec![0.0_f32; config.batch_size * source.feature_dim])
		.unwrap_or_default();
	let vocab_size = prior.config().vocab_size;

	while completed_steps < total_steps {
		let epoch = completed_steps / steps_per_epoch;
		if epoch != current_epoch {
			order = epoch_window_order(windows.len(), epoch, config.shuffle_seed);
			current_epoch = epoch;
		}
		let step_in_epoch = usize::try_from(completed_steps % steps_per_epoch)
			.map_err(|_| Error::resource_exhausted("ANILM prior step index exceeds usize"))?;
		let cursor = step_in_epoch
			.checked_mul(config.batch_size)
			.ok_or_else(|| Error::resource_exhausted("ANILM prior batch cursor overflows usize"))?
			% windows.len();
		let valid_count = gather_prior_batch_into(
			sequences,
			&windows,
			Some(&order),
			cursor,
			config.batch_size,
			config.window_len,
			special,
			&mut input_buf,
			&mut target_buf,
			&mut mask_buf,
		)?;
		let valid_scale = (batch_tokens as f32) / (valid_count.max(1) as f32);
		if let Some(source) = conditioning {
			gather_text_features_into(
				source,
				&windows,
				Some(&order),
				cursor,
				config.batch_size,
				epoch + 1,
				completed_steps,
				config.cfg_dropout,
				&mut text_buf,
			)?;
		}
		let continued = training.step_scalars(
			|| {
				let input_ids =
					Matrix::new_from_slice_on(runtime, [config.batch_size, config.window_len], &input_buf)?;
				let target_ids = Matrix::new_from_slice_on(runtime, [batch_tokens], &target_buf)?;
				let loss_mask = Matrix::new_from_slice_on(runtime, [batch_tokens], &mask_buf)?;
				let inv_valid_scale = Matrix::new_from_slice_on(runtime, [], &[valid_scale])?;
				let text_features = conditioning
					.map(|source| {
						Matrix::new_from_slice_on(runtime, [config.batch_size, source.feature_dim], &text_buf)
					})
					.transpose()?;
				Ok((
					input_ids,
					target_ids,
					loss_mask,
					inv_valid_scale,
					text_features,
				))
			},
			|(input_ids, target_ids, loss_mask, inv_valid_scale, text_features)| {
				let tape = GradientTape::new();
				let logits = match text_features.as_ref() {
					Some(text) => prior.forward_conditioned(&input_ids, text)?,
					None => prior.forward(&input_ids)?,
				};
				let logits = matrix::reshape(&logits, [batch_tokens, vocab_size])?;
				let raw_ce = loss::cross_entropy_masked(&logits, &target_ids, &loss_mask, batch_tokens)?;
				let cross_entropy = matrix::mul(&raw_ce, &inv_valid_scale)?;
				let auxiliary_loss = prior.moe_aux_loss()?;
				let objective = match &auxiliary_loss {
					Some(auxiliary) => matrix::add(&cross_entropy, auxiliary)?,
					None => cross_entropy.clone(),
				};
				tape.backward(&objective)?;
				prior.update_moe_routing_bias()?;
				let scalars = auxiliary_loss
					.map(|auxiliary| {
						vec![StepScalar {
							name: "aux_loss".to_owned(),
							value: auxiliary,
						}]
					})
					.unwrap_or_default();
				Ok((cross_entropy, scalars))
			},
		)?;
		if !continued {
			break;
		}
		completed_steps += 1;
		let latest = training
			.snapshot()
			.last_loss()
			.ok_or_else(|| Error::internal("ANILM prior training completed a step without a loss"))?;
		if !latest.is_finite() {
			return Err(Error::data_loss(format!(
				"ANILM prior loss became non-finite at step {completed_steps}"
			)));
		}
		initial_loss.get_or_insert(latest);
	}
	let capture_fallbacks = training.program_capture_fallback_count();
	let snapshot = training.finish()?;
	let restored_best_epoch = checkpoint_callback
		.as_ref()
		.map(CheckpointCallback::best_epoch)
		.unwrap_or(0);
	let completed_epochs = snapshot.step_count() / steps_per_epoch;
	if restored_best_epoch > 0 && restored_best_epoch < completed_epochs {
		// restore_best put an earlier epoch's weights into the model: re-evaluate
		// so the reported held-out result describes the saved product, not the
		// last epoch's pre-restore weights.
		if let Some(specification) = validation {
			latest_validation.set(Some(evaluate_prior(
				runtime,
				prior,
				specification.sequences,
				specification.conditioning,
				specification.config,
			)?));
		}
	}
	let gpu = snapshot.gpu_timing_stats();
	Ok(PriorTrainingReport {
		steps: snapshot.step_count(),
		steps_per_epoch,
		initial_loss: initial_loss.unwrap_or_default(),
		final_loss: snapshot.last_loss().unwrap_or_default(),
		mean_loss: snapshot.training_mean_loss(),
		wall_seconds: snapshot.elapsed().as_secs_f64(),
		gpu_mean_ms: gpu.mean_ms,
		gpu_median_ms: gpu.median_ms,
		gpu_p95_ms: gpu.p95_ms,
		resumed_from_step,
		capture_fallbacks,
		validation: latest_validation.get(),
	})
}

fn validate_training_config(
	prior: &AnilmPrior,
	sequences: &[Vec<i32>],
	conditioning: Option<PriorConditioning<'_>>,
	config: &PriorTrainingConfig,
) -> Result<()> {
	if config.epochs == 0 || config.batch_size == 0 || config.window_len == 0 {
		return Err(Error::invalid_argument(
			"ANILM prior epochs, batch size, and window length must be positive",
		));
	}
	let model_sequence = config
		.window_len
		.checked_add(usize::from(conditioning.is_some()))
		.ok_or_else(|| Error::resource_exhausted("ANILM prior sequence length overflows usize"))?;
	if model_sequence > prior.config().max_sequence_length {
		return Err(Error::invalid_argument(
			"ANILM prior training sequence exceeds the model position table",
		));
	}
	if !config.learning_rate.is_finite()
		|| config.learning_rate <= 0.0
		|| !config.minimum_learning_rate.is_finite()
		|| config.minimum_learning_rate < 0.0
		|| config.minimum_learning_rate > config.learning_rate
		|| !config.weight_decay.is_finite()
		|| config.weight_decay < 0.0
	{
		return Err(Error::invalid_argument(
			"ANILM prior learning rates and weight decay are invalid",
		));
	}
	if !config.cfg_dropout.is_finite()
		|| !(0.0..1.0).contains(&config.cfg_dropout)
		|| !config.residual_dropout.is_finite()
		|| !(0.0..1.0).contains(&config.residual_dropout)
	{
		return Err(Error::invalid_argument(
			"ANILM prior CFG dropout must be in [0, 1)",
		));
	}
	if sequences.is_empty() {
		return Err(Error::invalid_argument(
			"ANILM prior training requires token sequences",
		));
	}
	let som = prior.config().som_token;
	for (seq_idx, codes) in sequences.iter().enumerate() {
		for (offset, &token) in codes.iter().enumerate() {
			if token < 0 || token >= som {
				return Err(Error::invalid_argument(format!(
					"ANILM motion token {token} in sequence {seq_idx} at offset {offset} is outside [0, SOM)"
				)));
			}
		}
	}
	match conditioning {
		Some(source) => {
			if prior.config().text_feature_dim == 0
				|| source.feature_dim != prior.config().text_feature_dim
				|| source.by_sequence.len() != sequences.len()
				|| source.feature_dim == 0
			{
				return Err(Error::invalid_argument(
					"ANILM prior conditioning does not match the model or token corpus",
				));
			}
			if source.by_sequence.iter().any(|features| {
				features.is_empty()
					|| !features.len().is_multiple_of(source.feature_dim)
					|| features.iter().any(|value| !value.is_finite())
			}) {
				return Err(Error::invalid_argument(
					"every ANILM sequence requires finite complete caption-feature rows",
				));
			}
		}
		None if prior.config().text_feature_dim != 0 => {
			return Err(Error::invalid_argument(
				"conditioned ANILM prior training requires text features",
			));
		}
		None => {}
	}
	Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gather_text_features_into(
	source: PriorConditioning<'_>,
	windows: &[super::PriorWindow],
	order: Option<&[usize]>,
	cursor: usize,
	batch_size: usize,
	epoch: u64,
	step: u64,
	cfg_dropout: f32,
	batch: &mut [f32],
) -> Result<()> {
	let dim = source.feature_dim;
	let drop_threshold = if cfg_dropout > 0.0 {
		(f64::from(cfg_dropout) * (u64::MAX as f64)) as u64
	} else {
		0
	};
	for row in 0..batch_size {
		let dst = &mut batch[row * dim..(row + 1) * dim];
		if drop_threshold > 0 {
			let draw = splitmix64(
				source.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
					^ step.wrapping_mul(0xBF58_476D_1CE4_E5B9)
					^ (row as u64),
			);
			if draw < drop_threshold {
				dst.fill(0.0);
				continue;
			}
		}
		let slot = (cursor + row) % windows.len();
		let window_index = order.map_or(slot, |perm| perm[slot]);
		let window = windows[window_index];
		let features = &source.by_sequence[window.sequence];
		let captions = features.len() / dim;
		let selector = source
			.seed
			.wrapping_add(epoch)
			.wrapping_add(window.sequence as u64);
		let caption = usize::try_from(selector % captions as u64)
			.map_err(|_| Error::resource_exhausted("ANILM caption index exceeds usize"))?;
		let start = caption * dim;
		dst.copy_from_slice(&features[start..start + dim]);
	}
	Ok(())
}
