//! Synchronous data-parallel training and evaluation over [`ProcessGroup`].

use crate::{
	Error, Matrix, Result,
	data::{DataLoader, DistributedShard, ShardedBatch},
	ml::{
		CheckpointCriteriaState, GradientTape, Module, PrecisionPolicy, capture_rng_states,
		distributed::{
			ProcessGroup, ReduceOp, all_reduce_evaluation_report, broadcast_model, synchronize_gradients,
		},
		metric,
		optim::GradScaler,
		restore_rng_states,
	},
};

use super::{
	EvaluationReport, ExecutionMode, Training, TrainingEpoch, TrainingFitOptions, TrainingHistory,
	fit::{
		batch_samples, checkpoint_optimizer, count_correct, supervised_step, validate_loss,
		without_active_tape,
	},
};

impl Training<'_, '_> {
	/// Train a supervised model across all ranks in `group` using synchronous
	/// data parallelism.
	///
	/// When `group.world_size() > 1`, `loader` must already be sharded for this
	/// rank via [`DataLoader::with_shard`]. Rank 0 broadcasts initial model
	/// parameters, persistent buffers, and `u32` state before step 0, and owns
	/// any [`TrainingFitOptions::checkpoint`] writes; non-zero ranks must leave
	/// `options.checkpoint` as `None`.
	///
	/// # Errors
	///
	/// Returns schedule, shard, loader, model, loss, collective, optimizer, or
	/// checkpoint errors. On any error after entering the distributed boundary,
	/// `group.abort(...)` is signalled so sibling ranks do not deadlock.
	pub fn fit_distributed(
		self,
		group: &dyn ProcessGroup,
		model: &dyn Module,
		loader: &mut DataLoader<'_>,
		epochs: u64,
		loss: impl FnMut(&Matrix, &Matrix) -> Result<Matrix>,
		options: TrainingFitOptions<'_, '_>,
	) -> Result<TrainingHistory> {
		if group.world_size() > 1 {
			let expected = DistributedShard::new(group.rank(), group.world_size())?;
			if loader.shard() != Some(expected) {
				let error = Error::invalid_argument(format!(
					"fit_distributed requires loader.with_shard({expected:?}) for rank {}",
					group.rank()
				));
				group.abort(&error.to_string());
				return Err(error);
			}
		}
		model.train(true);
		if let Some(resume) = &options.resume
			&& let Err(error) = loader
				.seek(resume.epoch, resume.loader_cursor)
				.and_then(|()| restore_rng_states(model, &resume.rng_states))
		{
			group.abort(&error.to_string());
			return Err(error);
		}
		let steps_per_epoch = loader.num_batches() as u64;
		self.fit_distributed_batches(
			group,
			model,
			epochs,
			steps_per_epoch,
			|epoch, index| {
				if index == 0 {
					loader.reset_epoch(epoch)?;
				}
				loader.next_sharded_batch()?.ok_or_else(|| {
					Error::failed_precondition("distributed training loader ran out of batches")
				})
			},
			loss,
			options,
		)
	}

	/// Train a supervised model across all ranks in `group` from a caller-driven
	/// sharded step source.
	///
	/// Every rank must return the exact same `steps_per_epoch` and emit one
	/// [`ShardedBatch`] per step (using [`ShardedBatch::EmptyTail`] when a
	/// partial final global batch has zero samples for this rank).
	///
	/// # Errors
	///
	/// Returns errors from validation, step execution, collectives, or rank-0
	/// checkpointing, signalling `group.abort(...)` on failure.
	#[allow(clippy::too_many_arguments)]
	pub fn fit_distributed_batches(
		mut self,
		group: &dyn ProcessGroup,
		model: &dyn Module,
		epochs: u64,
		steps_per_epoch: u64,
		mut batch_at: impl FnMut(u64, u64) -> Result<ShardedBatch>,
		mut loss: impl FnMut(&Matrix, &Matrix) -> Result<Matrix>,
		mut options: TrainingFitOptions<'_, '_>,
	) -> Result<TrainingHistory> {
		let rank = group.rank();
		let precheck = (|| -> Result<()> {
			if rank != 0 && options.checkpoint.is_some() {
				return Err(Error::invalid_argument(
					"distributed checkpoint manager must be owned by rank 0 only",
				));
			}
			if let Some((manager, _)) = &options.checkpoint {
				if options.validation.is_none() {
					return Err(Error::invalid_argument(
						"fit checkpoint selection requires validation",
					));
				}
				if !manager.saves_best_loss() {
					return Err(Error::invalid_argument(
						"fit checkpointing requires a manager that saves the lowest validation loss",
					));
				}
				checkpoint_optimizer(&mut self.optimizer)?;
			}
			if self.started
				|| self.config.initial_step != 0
				|| self.config.total_steps != 0
				|| self.config.steps_per_epoch != 0
				|| !self.config.epoch_steps.is_empty()
			{
				return Err(Error::failed_precondition(
					"fit requires a fresh training run without a manual step schedule",
				));
			}
			if epochs == 0 || steps_per_epoch == 0 {
				return Err(Error::invalid_argument(
					"fit requires at least one epoch and step",
				));
			}
			let start_epoch = options.resume.as_ref().map_or(0, |resume| resume.epoch);
			let start_cursor = options
				.resume
				.as_ref()
				.map_or(0, |resume| resume.loader_cursor);
			if start_epoch >= epochs {
				return Err(Error::invalid_argument(
					"fit resume epoch is outside the total epoch budget",
				));
			}
			if start_cursor < 0 || start_cursor as u64 >= steps_per_epoch {
				return Err(Error::invalid_argument(
					"fit resume cursor is outside the epoch",
				));
			}
			Ok(())
		})();
		if let Err(error) = precheck {
			group.abort(&error.to_string());
			return Err(error);
		}

		let start_epoch = options.resume.as_ref().map_or(0, |resume| resume.epoch);
		let start_cursor = options
			.resume
			.as_ref()
			.map_or(0, |resume| resume.loader_cursor);
		let mut best_epoch = None;
		if let (Some((manager, _)), Some(criteria)) = (
			options.checkpoint.as_mut(),
			options.resume.as_ref().and_then(|resume| resume.checkpoint),
		) {
			let restore_criteria = (|| -> Result<()> {
				if let Some(epoch) = criteria.best_epoch {
					if epoch == 0 {
						return Err(Error::invalid_argument(
							"fit resume best epoch must be one-based",
						));
					}
					if !criteria.best_metric.is_finite() {
						return Err(Error::invalid_argument(
							"fit resume best epoch requires a finite best metric",
						));
					}
				}
				manager.restore_best_metric(criteria.best_metric)?;
				Ok(())
			})();
			if let Err(error) = restore_criteria {
				group.abort(&error.to_string());
				return Err(error);
			}
			best_epoch = criteria.best_epoch;
		}

		let _precision_scope = match options
			.precision
			.map(|policy| policy.enter(self.runtime))
			.transpose()
		{
			Ok(scope) => scope,
			Err(error) => {
				group.abort(&error.to_string());
				return Err(error);
			}
		};
		let effective_precision = PrecisionPolicy::current(self.runtime);
		let window = options.accumulation_steps.max(1);
		let runtime_check = (|| -> Result<Vec<crate::ml::Parameter>> {
			if effective_precision.scaler_required && options.scaler.is_none() {
				return Err(Error::failed_precondition(
					"effective precision policy requires a GradScaler in TrainingFitOptions",
				));
			}
			if let (Some(scaler), Some(scaler_state)) = (
				options.scaler.as_deref_mut(),
				options.resume.as_ref().and_then(|resume| resume.scaler),
			) {
				scaler.restore_state(scaler_state)?;
			}
			without_active_tape()?;
			model.all_parameters()
		})();
		let parameters = match runtime_check {
			Ok(parameters) => parameters,
			Err(error) => {
				group.abort(&error.to_string());
				return Err(error);
			}
		};

		let sync_setup = (|| -> Result<bool> {
			let mut setup_sig = Vec::with_capacity(56);
			for value in [
				epochs,
				steps_per_epoch,
				window,
				start_epoch,
				start_cursor as u64,
				u64::from(options.resume.is_some()),
				self.optimizer.behavior().step_count(),
			] {
				setup_sig.extend_from_slice(&value.to_le_bytes());
			}
			let gathered = group.all_gather_bytes(&setup_sig)?;
			for (peer_rank, sig) in gathered.iter().enumerate() {
				if sig != &gathered[0] {
					return Err(Error::invalid_argument(format!(
						"distributed setup mismatch between rank 0 and rank {peer_rank}"
					)));
				}
			}
			let mut has_checkpoint = [u8::from(options.checkpoint.is_some())];
			group.broadcast_bytes(0, &mut has_checkpoint)?;
			broadcast_model(group, 0, model)?;
			Ok(has_checkpoint[0] != 0)
		})();
		let has_checkpoint = match sync_setup {
			Ok(flag) => flag,
			Err(error) => {
				group.abort(&error.to_string());
				return Err(error);
			}
		};

		let updates_per_epoch = steps_per_epoch.div_ceil(window);
		let total_steps = match epochs
			.checked_mul(updates_per_epoch)
			.ok_or_else(|| Error::resource_exhausted("fit step budget overflows u64"))
		{
			Ok(total) => total,
			Err(error) => {
				group.abort(&error.to_string());
				return Err(error);
			}
		};
		self.config.total_steps = total_steps;
		self.config.steps_per_epoch = updates_per_epoch;
		self.sample_weighted_loss = true;
		self.disable_eager_resource_reuse();
		if let Err(error) = self.select_execution_mode(ExecutionMode::Eager) {
			group.abort(&error.to_string());
			return Err(error);
		}
		if self.runtime.has_pending_work()
			&& let Err(error) = self.runtime.checkpoint().and_then(|event| event.wait())
		{
			group.abort(&error.to_string());
			return Err(error);
		}

		let mut history = Vec::new();
		for epoch in start_epoch..epochs {
			let before = self.snapshot();
			let mut counts = Vec::new();
			let first_index = if epoch == start_epoch {
				start_cursor as u64
			} else {
				0
			};
			let mut index = first_index;
			while index < steps_per_epoch {
				let window_end = index.saturating_add(window).min(steps_per_epoch);
				let previous_step = self.step_count;
				let begin = match self.wait_begin_step() {
					Ok(flag) => flag,
					Err(error) => {
						group.abort(&error.to_string());
						return Err(error);
					}
				};
				let mut stop_buf = [u64::from(!begin)];
				if let Err(error) = group.all_reduce_u64(&mut stop_buf, ReduceOp::Max) {
					group.abort(&error.to_string());
					return self.fail(error);
				}
				if stop_buf[0] != 0 {
					self.step_count = previous_step;
					break;
				}

				let result = (|| {
					self.zero_grad();
					let mut local_samples = 0_u64;
					let mut local_weighted_loss = 0.0_f64;
					for microbatch in index..window_end {
						match batch_at(epoch, microbatch)? {
							ShardedBatch::EmptyTail => {}
							ShardedBatch::Samples(batch) => {
								let samples = batch_samples(&batch)?;
								if !self.runtime.owns_matrix(&batch.x) {
									return Err(Error::invalid_argument("batch belongs to another Runtime"));
								}
								let tape = GradientTape::new();
								let step = supervised_step(
									&batch,
									|x| model.forward(x),
									&mut loss,
									options.categorical_accuracy,
								)?;
								validate_loss(&batch, &step.loss)?;
								// Always scale local backward loss by local samples so
								// rank-summed gradients normalize by global_samples
								// even on uneven tail steps and EmptyTail ranks.
								#[allow(clippy::cast_precision_loss)]
								let factor = Matrix::new_from_slice_on(self.runtime, vec![], &[samples as f32])?;
								let unscaled_backward_loss = step.loss.mul(&factor)?;
								let backward_loss = if let Some(scaler) = options.scaler.as_deref() {
									scaler.scale_loss(&unscaled_backward_loss)?
								} else {
									unscaled_backward_loss
								};
								tape.backward(&backward_loss)?;
								if let (Some(prediction), Some(target)) = (&step.prediction, batch.y.as_ref()) {
									for metric in &mut self.metrics {
										metric.observe_batch(prediction, target)?;
									}
								}
								let batch_loss = f64::from(metric::scalar_loss(&step.loss)?);
								#[allow(clippy::cast_precision_loss)]
								{
									local_weighted_loss += batch_loss * samples as f64;
								}
								local_samples = local_samples
									.checked_add(samples)
									.ok_or_else(|| Error::resource_exhausted("accumulated samples overflow u64"))?;
								counts.extend(step.correct);
							}
						}
					}

					let global_samples =
						synchronize_gradients(group, self.runtime, &parameters, local_samples)?;
					let mut loss_sum = [local_weighted_loss];
					group.all_reduce_f64(&mut loss_sum, ReduceOp::Sum)?;
					#[allow(clippy::cast_precision_loss)]
					let global_mean_loss = (loss_sum[0] / global_samples as f64) as f32;
					let completion_loss =
						Matrix::new_from_slice_on(self.runtime, vec![], &[global_mean_loss])?;

					self.config.batch_size = self.config.batch_size.max(global_samples);
					self.pending_step_samples = Some(global_samples);
					if let Some(scaler) = options.scaler.as_deref_mut() {
						let check = scaler.unscale_gradients(&parameters)?;
						self.complete_step_scaled(&completion_loss, &check, scaler)?;
					} else {
						self.complete_step(&completion_loss)?;
					}
					Ok(())
				})();
				if let Err(error) = result {
					self.runtime.abort_pending_work();
					group.abort(&error.to_string());
					return self.fail(error);
				}
				index = window_end;
			}

			let after = self.snapshot();
			let batches = after.step_count() - before.step_count();
			let samples = after.total_samples() - before.total_samples();
			if batches > 0 {
				let start = std::time::Instant::now();
				let observation = (|| -> Result<_> {
					let mut metrics: Vec<_> = self
						.metrics
						.iter()
						.map(|metric| (metric.name().to_owned(), metric.result()))
						.collect();
					if options.categorical_accuracy {
						let mut correct_buf = [count_correct(&counts)?];
						group.all_reduce_u64(&mut correct_buf, ReduceOp::Sum)?;
						#[allow(clippy::cast_precision_loss)]
						metrics.push((
							"accuracy".to_owned(),
							correct_buf[0] as f64 / samples as f64,
						));
					}
					let expected_updates = (steps_per_epoch - first_index).div_ceil(window);
					let validation = if batches == expected_updates {
						options
							.validation
							.as_mut()
							.map(|evaluate| evaluate())
							.transpose()?
					} else {
						None
					};
					if has_checkpoint && batches == expected_updates {
						if rank == 0 {
							let validation = validation.ok_or_else(|| {
								Error::failed_precondition("rank 0 checkpoint requires validation report")
							})?;
							let (manager, ckpt_model) = options
								.checkpoint
								.as_mut()
								.ok_or_else(|| Error::internal("rank 0 missing checkpoint manager"))?;
							let optimizer = checkpoint_optimizer(&mut self.optimizer)?;
							let improved = manager.is_better(validation.summary.loss);
							let next_best_metric = if improved {
								validation.summary.loss
							} else {
								manager.best_metric()
							};
							let next_best_epoch = if improved {
								Some(epoch + 1)
							} else {
								best_epoch
							};
							let scaler_state = options
								.scaler
								.as_deref()
								.map(GradScaler::capture_state)
								.transpose()?;
							let run_state = crate::ml::RunState {
								epoch: epoch + 1,
								loader_cursor: 0,
								scaler: scaler_state,
								rng_states: capture_rng_states(*ckpt_model)?,
								checkpoint: Some(CheckpointCriteriaState {
									best_metric: next_best_metric,
									best_epoch: next_best_epoch,
								}),
								early_stopping: None,
							};
							if manager.maybe_save_with_run_state(
								*ckpt_model,
								optimizer,
								optimizer.step_count(),
								validation.summary.loss,
								true,
								&run_state,
							)? {
								best_epoch = Some(epoch + 1);
							}
						}
						let mut best_wire = [0_u8; 9];
						if rank == 0
							&& let Some(best) = best_epoch
						{
							best_wire[0] = 1;
							best_wire[1..9].copy_from_slice(&best.to_le_bytes());
						}
						group.broadcast_bytes(0, &mut best_wire)?;
						best_epoch = if best_wire[0] != 0 {
							Some(u64::from_le_bytes(
								best_wire[1..9].try_into().expect("8 bytes"),
							))
						} else {
							None
						};
					}
					Ok((metrics, validation))
				})();
				self.exclude_wall_time(start.elapsed());
				let (metrics, validation) = match observation {
					Ok(observation) => observation,
					Err(error) => {
						group.abort(&error.to_string());
						return self.fail(error);
					}
				};
				history.push(TrainingEpoch {
					epoch: epoch + 1,
					batches,
					samples,
					loss: after.epoch_mean_loss(),
					metrics,
					validation,
				});
			}

			let mut stop_flag = [u64::from(
				batches < (steps_per_epoch - first_index).div_ceil(window) || self.stop_requested(),
			)];
			if let Err(error) = group.all_reduce_u64(&mut stop_flag, ReduceOp::Max) {
				group.abort(&error.to_string());
				return self.fail(error);
			}
			if stop_flag[0] != 0 {
				break;
			}
		}

		if has_checkpoint
			&& let Some(best) = best_epoch
			&& history.last().is_some_and(|epoch| epoch.epoch != best)
		{
			let start = std::time::Instant::now();
			let restore = (|| -> Result<()> {
				if rank == 0
					&& let Some((manager, ckpt_model)) = options.checkpoint
				{
					let optimizer = checkpoint_optimizer(&mut self.optimizer)?;
					manager.load_best_into(ckpt_model, optimizer)?;
				}
				broadcast_model(group, 0, model)?;
				Ok(())
			})();
			self.exclude_wall_time(start.elapsed());
			if let Err(error) = restore {
				group.abort(&error.to_string());
				return self.fail(error);
			}
		}

		let capture_eligibility = self.capture_eligibility();
		let snapshot = match self.finish() {
			Ok(snapshot) => snapshot,
			Err(error) => {
				group.abort(&error.to_string());
				return Err(error);
			}
		};
		Ok(TrainingHistory {
			epochs: history,
			snapshot,
			best_epoch,
			precision: effective_precision,
			capture_eligibility,
		})
	}

	/// Evaluate a supervised model across all ranks in `group`, reducing exact
	/// sample-weighted loss and counts into one global [`EvaluationReport`].
	///
	/// # Errors
	///
	/// Returns shard, loader, model, loss, metric, or collective errors.
	pub fn evaluate_distributed(
		group: &dyn ProcessGroup,
		model: &dyn Module,
		loader: &mut DataLoader<'_>,
		mut loss: impl FnMut(&Matrix, &Matrix) -> Result<Matrix>,
		categorical_accuracy: bool,
	) -> Result<EvaluationReport> {
		if group.world_size() > 1 {
			let expected = DistributedShard::new(group.rank(), group.world_size())?;
			if loader.shard() != Some(expected) {
				let error = Error::invalid_argument(format!(
					"evaluate_distributed requires loader.with_shard({expected:?}) for rank {}",
					group.rank()
				));
				group.abort(&error.to_string());
				return Err(error);
			}
		}
		let _mode = model.scoped_eval();
		if let Err(error) = loader.reset() {
			group.abort(&error.to_string());
			return Err(error);
		}
		let local_report = Self::evaluate_predictions(
			std::iter::from_fn(|| {
				loop {
					match loader.next_sharded_batch() {
						Ok(None) => return None,
						Ok(Some(ShardedBatch::EmptyTail)) => continue,
						Ok(Some(ShardedBatch::Samples(batch))) => return Some(Ok(batch)),
						Err(error) => return Some(Err(error)),
					}
				}
			}),
			|x| model.forward(x),
			&mut loss,
			categorical_accuracy,
		);
		let local_report = match local_report {
			Ok(report) => report,
			Err(error) => {
				group.abort(&error.to_string());
				return Err(error);
			}
		};
		all_reduce_evaluation_report(group, local_report)
	}
}
