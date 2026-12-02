//! Native `.oam` checkpoint callback.
//!
//! Port provenance: `oa/ml/callbacks.h` (`CbCheckpoint`).

use std::time::Instant;

use crate::{
	Error, Result,
	ml::{CheckpointCriteriaState, CheckpointManager, Module, RunState},
};

use super::super::{TrainingCallback, TrainingCallbackContext, TrainingControl, TrainingSnapshot};
use super::{ValidationMetric, write_stdout};

type RunStateProvider<'owner> = Box<dyn FnMut(TrainingSnapshot) -> Result<RunState> + 'owner>;

/// Epoch, interval, best-model, and restore-best checkpoint policy.
pub struct CheckpointCallback<'owner, 'runtime> {
	manager: &'owner mut CheckpointManager<'runtime>,
	model: &'owner dyn Module,
	save_every: u64,
	validation_metric: Option<ValidationMetric>,
	committed_monitor: Option<(String, String)>,
	run_state_provider: Option<RunStateProvider<'owner>>,
	restore_best: bool,
	verbose: bool,
	have_best: bool,
	best_epoch: u64,
	last_epoch: u64,
}

impl<'owner, 'runtime> CheckpointCallback<'owner, 'runtime> {
	/// Borrow the checkpoint manager and model for one training lifecycle.
	pub fn new(manager: &'owner mut CheckpointManager<'runtime>, model: &'owner dyn Module) -> Self {
		Self {
			manager,
			model,
			save_every: 0,
			validation_metric: None,
			committed_monitor: None,
			run_state_provider: None,
			restore_best: true,
			verbose: true,
			have_best: false,
			best_epoch: 0,
			last_epoch: 0,
		}
	}

	/// Add a resumable mid-epoch checkpoint every `steps` completed steps.
	///
	/// Zero disables interval checkpoints.
	pub fn set_save_every(&mut self, steps: u64) {
		self.save_every = steps;
	}

	/// Select a preceding validation callback's completed metric.
	pub fn set_validation_metric(&mut self, metric: ValidationMetric) {
		self.validation_metric = Some(metric);
	}

	/// Monitor the latest value committed to the shared history bus under
	/// `split`/`name` for best-epoch selection.
	///
	/// The committing callback must register before the checkpoint callback so
	/// the value exists at the boundary; a missing committed value reads as
	/// not-a-number and never improves the best epoch.
	pub fn set_committed_monitor(&mut self, split: impl Into<String>, name: impl Into<String>) {
		self.committed_monitor = Some((split.into(), name.into()));
	}

	/// Supply a `.runstate` provider committed atomically beside every
	/// mid-epoch and epoch-boundary incremental checkpoint.
	///
	/// When the returned [`RunState`] leaves `checkpoint` as `None`, the
	/// callback populates it with the post-comparison [`CheckpointCriteriaState`]
	/// before writing the companion file.
	pub fn set_run_state_provider(
		&mut self,
		provider: impl FnMut(TrainingSnapshot) -> Result<RunState> + 'owner,
	) {
		self.run_state_provider = Some(Box::new(provider));
	}

	/// Enable or disable restoring the best epoch at training end.
	pub fn set_restore_best(&mut self, restore: bool) {
		self.restore_best = restore;
	}

	/// Enable or suppress checkpoint status output.
	pub fn set_verbose(&mut self, verbose: bool) {
		self.verbose = verbose;
	}

	/// Return the one-based best epoch observed by this callback.
	pub const fn best_epoch(&self) -> u64 {
		self.best_epoch
	}

	/// Capture best-metric and best-epoch criteria for `.runstate` persistence.
	pub const fn capture_state(&self) -> CheckpointCriteriaState {
		CheckpointCriteriaState {
			best_metric: self.manager.best_metric(),
			best_epoch: if self.have_best {
				Some(self.best_epoch)
			} else {
				None
			},
		}
	}

	/// Restore best-metric and best-epoch criteria from a `.runstate` companion.
	///
	/// # Errors
	///
	/// Returns an error when `best_epoch` is `Some(0)`, `best_epoch` is set
	/// alongside a non-finite `best_metric`, or `best_metric` disagrees with
	/// the manager's improvement direction.
	pub fn restore_state(&mut self, state: CheckpointCriteriaState) -> Result<()> {
		if let Some(best_epoch) = state.best_epoch {
			if best_epoch == 0 {
				return Err(Error::invalid_argument(
					"restored checkpoint best epoch must be one-based",
				));
			}
			if !state.best_metric.is_finite() {
				return Err(Error::invalid_argument(
					"restored checkpoint best epoch requires a finite best metric",
				));
			}
		}
		self.manager.restore_best_metric(state.best_metric)?;
		match state.best_epoch {
			Some(best_epoch) => {
				self.have_best = true;
				self.best_epoch = best_epoch;
			}
			None => {
				self.have_best = false;
				self.best_epoch = 0;
			}
		}
		Ok(())
	}

	fn metric(&self, context: &TrainingCallbackContext<'_>) -> f64 {
		if let Some((split, name)) = &self.committed_monitor {
			return context.latest_committed(split, name).unwrap_or(f64::NAN);
		}
		let snapshot = context.snapshot();
		self.validation_metric.as_ref().map_or_else(
			|| {
				if snapshot.total_epochs() > 0 {
					snapshot.epoch_mean_loss()
				} else {
					snapshot.training_mean_loss()
				}
			},
			ValidationMetric::result,
		)
	}

	fn metric_name(&self) -> &str {
		self
			.validation_metric
			.as_ref()
			.map_or_else(|| self.manager.metric_name(), ValidationMetric::name)
	}
}

impl TrainingCallback for CheckpointCallback<'_, '_> {
	fn on_step_end(&mut self, context: &mut TrainingCallbackContext<'_>) -> Result<TrainingControl> {
		let snapshot = context.snapshot();
		if self.save_every == 0
			|| snapshot.is_epoch_boundary()
			|| !snapshot.step_count().is_multiple_of(self.save_every)
		{
			return Ok(TrainingControl::Continue);
		}
		let metric = f64::from(snapshot.last_loss().unwrap_or(f32::NAN));
		if self.verbose {
			write_stdout(&format!(
				"\nStep {}: loss = {metric:.6} — saving resumable checkpoint\n",
				snapshot.step_count()
			))?;
		}
		let criteria = self.capture_state();
		let run_state = match self.run_state_provider.as_mut() {
			Some(provider) => {
				let mut state = provider(snapshot)?;
				if state.checkpoint.is_none() {
					state.checkpoint = Some(criteria);
				}
				Some(state)
			}
			None => None,
		};
		let start = Instant::now();
		let result = self.manager.save_incremental_with_run_state(
			self.model,
			context.checkpoint_optimizer()?,
			snapshot.step_count(),
			metric,
			Some("loss"),
			run_state.as_ref(),
		);
		context.exclude_wall_time(start.elapsed());
		result?;
		Ok(TrainingControl::Continue)
	}

	fn on_epoch_end(&mut self, context: &mut TrainingCallbackContext<'_>) -> Result<TrainingControl> {
		let snapshot = context.snapshot();
		let metric = self.metric(context);
		let metric_name = self.metric_name().to_owned();
		let improved = self.manager.is_better(metric);
		let previous = self.manager.best_metric();
		if self.verbose {
			let message = if improved && !self.have_best {
				format!(
					"\nEpoch {}: {metric_name} = {metric:.6} — saving model\n",
					snapshot.epoch()
				)
			} else if improved {
				format!(
					"\nEpoch {}: {metric_name} improved from {previous:.6} to {metric:.6} — saving model\n",
					snapshot.epoch()
				)
			} else {
				format!(
					"\nEpoch {}: {metric_name} did not improve from {previous:.6}\n",
					snapshot.epoch()
				)
			};
			write_stdout(&message)?;
		}
		self.last_epoch = snapshot.epoch();
		let next_criteria = if improved {
			CheckpointCriteriaState {
				best_metric: metric,
				best_epoch: Some(snapshot.epoch().max(1)),
			}
		} else {
			self.capture_state()
		};
		let run_state = match self.run_state_provider.as_mut() {
			Some(provider) => {
				let mut state = provider(snapshot)?;
				if state.checkpoint.is_none() {
					state.checkpoint = Some(next_criteria);
				}
				Some(state)
			}
			None => None,
		};
		let start = Instant::now();
		let result = if let Some(run_state) = run_state.as_ref() {
			self.manager.maybe_save_with_run_state(
				self.model,
				context.checkpoint_optimizer()?,
				snapshot.step_count(),
				metric,
				true,
				run_state,
			)
		} else {
			self.manager.maybe_save(
				self.model,
				context.checkpoint_optimizer()?,
				snapshot.step_count(),
				metric,
				true,
			)
		};
		context.exclude_wall_time(start.elapsed());
		if result? {
			self.have_best = true;
			self.best_epoch = snapshot.epoch();
		}
		Ok(TrainingControl::Continue)
	}

	fn on_train_end(&mut self, context: &mut TrainingCallbackContext<'_>) -> Result<TrainingControl> {
		let snapshot = context.snapshot();
		if snapshot.total_epochs() == 0 {
			let metric = self.metric(context);
			let start = Instant::now();
			let result = self.manager.maybe_save(
				self.model,
				context.checkpoint_optimizer()?,
				snapshot.step_count(),
				metric,
				false,
			);
			context.exclude_wall_time(start.elapsed());
			result?;
			return Ok(TrainingControl::Continue);
		}
		if !self.restore_best {
			if !snapshot.is_epoch_boundary() {
				let metric = self.metric(context);
				let improved = self.manager.is_better(metric);
				let next_criteria = if improved {
					CheckpointCriteriaState {
						best_metric: metric,
						best_epoch: Some(snapshot.epoch().max(1)),
					}
				} else {
					self.capture_state()
				};
				let run_state = match self.run_state_provider.as_mut() {
					Some(provider) => {
						let mut state = provider(snapshot)?;
						if state.checkpoint.is_none() {
							state.checkpoint = Some(next_criteria);
						}
						Some(state)
					}
					None => None,
				};
				let start = Instant::now();
				let result = if let Some(run_state) = run_state.as_ref() {
					self.manager.maybe_save_with_run_state(
						self.model,
						context.checkpoint_optimizer()?,
						snapshot.step_count(),
						metric,
						true,
						run_state,
					)
				} else {
					self.manager.maybe_save(
						self.model,
						context.checkpoint_optimizer()?,
						snapshot.step_count(),
						metric,
						true,
					)
				};
				context.exclude_wall_time(start.elapsed());
				result?;
			}
			return Ok(TrainingControl::Continue);
		}
		if !self.have_best || (snapshot.is_epoch_boundary() && self.best_epoch == self.last_epoch) {
			return Ok(TrainingControl::Continue);
		}
		let start = Instant::now();
		let result = self
			.manager
			.load_best_into(self.model, context.checkpoint_optimizer()?);
		context.exclude_wall_time(start.elapsed());
		result?;
		if self.verbose {
			write_stdout(&format!(
				"Restoring model weights from the end of the best epoch: {} ({} {:.6})\n",
				self.best_epoch,
				self.metric_name(),
				self.manager.best_metric()
			))?;
		}
		Ok(TrainingControl::Continue)
	}
}
