//! Environment-neutral DQN update coordinator.
//!
//! Port provenance: OA C++ `oa/ml/dqnTrainer.{h,cpp}`. The trainer composes
//! replay, modules, reverse mode, an optimizer, and [`Training`]; it owns no
//! second scheduler or execution runtime.

use crate::{DType, Error, Result, Runtime, matrix};

use super::{Optimizer, Training, TrainingCallback, TrainingConfig, TrainingMetric, target};
pub use crate::ml::types::DqnTrainerConfig;
use crate::ml::{GradientTape, Module, ReplayBuffer, loss};

impl Default for DqnTrainerConfig {
	fn default() -> Self {
		Self {
			updates: 0,
			batch_size: 0,
			target_update_interval: 100,
			observation_shape: Vec::new(),
			seed: 0,
			loss: loss::DqnLossConfig::default(),
		}
	}
}

/// Last completed DQN update and its synchronized scalar loss.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DqnTrainerMetrics {
	/// One-based completed update count.
	pub update: u64,
	/// Last mean Smooth-L1 Bellman loss.
	pub loss: f32,
	/// Last mean absolute temporal-difference error across the update batch
	/// — the DQN learning-progress signal. Zero before the first update.
	pub mean_abs_td_error: f32,
}

impl DqnTrainerMetrics {
	/// Construct metrics for zero completed updates.
	#[inline]
	#[must_use]
	pub fn new() -> Self {
		Self::default()
	}
}

/// Stateful DQN training coordinator over caller-owned components.
///
/// The online module, target module, optimizer, replay storage, and runtime
/// remain caller-owned and must outlive this coordinator. Dropping the trainer
/// does not submit, wait, synchronize targets, or fire terminal callbacks; use
/// [`DqnTrainer::finish`] for the explicit terminal boundary.
#[must_use]
pub struct DqnTrainer<'runtime, 'hooks> {
	runtime: &'runtime Runtime,
	online: &'runtime dyn Module,
	target: &'runtime dyn Module,
	replay: &'runtime ReplayBuffer,
	config: DqnTrainerConfig,
	observation_elements: usize,
	training: Training<'runtime, 'hooks>,
	metrics: DqnTrainerMetrics,
	last_mean_abs_td_error: f32,
}

impl<'runtime, 'hooks> DqnTrainer<'runtime, 'hooks> {
	/// Validate and construct a trainer, then deep-copy the online model into the target.
	///
	/// # Errors
	///
	/// Returns an error for invalid update settings, a replay contract mismatch,
	/// incompatible module schemas, optimizer ownership failure, overflow, or
	/// device-copy failure.
	pub fn new(
		runtime: &'runtime Runtime,
		online: &'runtime dyn Module,
		target: &'runtime dyn Module,
		optimizer: &'runtime mut dyn Optimizer,
		replay: &'runtime ReplayBuffer,
		config: DqnTrainerConfig,
	) -> Result<Self> {
		Self::build(runtime, online, target, optimizer, replay, config, 0, true)
	}

	/// Construct a resumed DQN trainer at `completed_updates` without overwriting
	/// restored target-network weights.
	///
	/// Validates that `online` and `target` have matching schemas and belong to
	/// `runtime`, ensures target parameters do not require gradients, and sets
	/// the replay sampling and target-sync cadence to continue from
	/// `completed_updates`.
	///
	/// # Errors
	///
	/// Returns an error when `completed_updates > config.updates` or any
	/// precondition checked by [`DqnTrainer::new`] fails.
	pub fn new_resumed(
		runtime: &'runtime Runtime,
		online: &'runtime dyn Module,
		target: &'runtime dyn Module,
		optimizer: &'runtime mut dyn Optimizer,
		replay: &'runtime ReplayBuffer,
		config: DqnTrainerConfig,
		completed_updates: u64,
	) -> Result<Self> {
		Self::build(
			runtime,
			online,
			target,
			optimizer,
			replay,
			config,
			completed_updates,
			false,
		)
	}

	#[allow(
		clippy::too_many_arguments,
		reason = "shared constructor keeps online/target/optimizer/replay and resume state explicit"
	)]
	fn build(
		runtime: &'runtime Runtime,
		online: &'runtime dyn Module,
		target: &'runtime dyn Module,
		optimizer: &'runtime mut dyn Optimizer,
		replay: &'runtime ReplayBuffer,
		config: DqnTrainerConfig,
		completed_updates: u64,
		sync_target_initially: bool,
	) -> Result<Self> {
		validate_config(replay, &config)?;
		if completed_updates > config.updates {
			return Err(Error::invalid_argument(
				"DQN completed_updates exceeds configured update budget",
			));
		}
		let observation_elements = observation_elements(&config.observation_shape)?;
		if sync_target_initially {
			target::sync_exact(runtime, &[(online, target)], "DQN")?;
		} else {
			target::validate_exact_schema(runtime, &[(online, target)], "DQN")?;
		}
		let batch_size = u64::try_from(config.batch_size)
			.map_err(|_| Error::resource_exhausted("DQN batch size exceeds u64"))?;
		let training = Training::new_eager(
			runtime,
			optimizer,
			TrainingConfig {
				total_steps: config.updates,
				initial_step: completed_updates,
				batch_size,
				timer_name: "dqn_update".into(),
				..TrainingConfig::default()
			},
		)?;
		Ok(Self {
			runtime,
			online,
			target,
			replay,
			config,
			observation_elements,
			training,
			metrics: DqnTrainerMetrics {
				update: completed_updates,
				..DqnTrainerMetrics::default()
			},
			last_mean_abs_td_error: 0.0,
		})
	}

	/// Return the cumulative number of completed updates (including any resumed offset).
	pub fn completed_updates(&self) -> u64 {
		self.training.snapshot().step_count()
	}

	/// Register one borrowed metric on the composed training lifecycle.
	pub fn add_metric(&mut self, metric: &'hooks mut dyn TrainingMetric) {
		self.training.add_metric(metric);
	}

	/// Register one borrowed callback on the composed training lifecycle.
	pub fn add_callback(&mut self, callback: &'hooks mut dyn TrainingCallback) {
		self.training.add_callback(callback);
	}

	/// Complete one DQN replay update.
	///
	/// Returns `false` without doing work after the update budget or a callback
	/// stop decision. Target inference is authored before the tape is opened, so
	/// Bellman targets remain detached without a second no-grad mechanism.
	///
	/// # Errors
	///
	/// Returns an error when replay has less than one batch or any replay,
	/// module, loss, reverse-mode, optimizer, callback, or runtime step fails.
	pub fn update(&mut self) -> Result<bool> {
		if self.is_done() {
			return Ok(false);
		}
		if self.replay.len() < self.config.batch_size {
			return Err(Error::failed_precondition(
				"DQN replay does not contain one complete batch",
			));
		}
		if !self.training.begin_step()? {
			return Ok(false);
		}

		let result = self.record_update();
		if let Err(error) = result {
			self.runtime.abort_pending_work();
			return self.training.fail_composed_step(error);
		}

		let update = self.training.snapshot().step_count();
		self.metrics = DqnTrainerMetrics {
			update,
			loss: self.training.snapshot().last_loss().unwrap_or(0.0),
			mean_abs_td_error: self.last_mean_abs_td_error,
		};
		if update.is_multiple_of(self.config.target_update_interval) {
			self.sync_target()?;
		}
		Ok(true)
	}

	fn record_update(&mut self) -> Result<()> {
		let step = self.training.snapshot().step_count();
		let seed = self
			.config
			.seed
			.checked_add(step - 1)
			.ok_or_else(|| Error::resource_exhausted("DQN replay seed exhausted"))?;
		let sampled = self.replay.sample(self.config.batch_size, seed)?;
		let shape = vec![self.config.batch_size, self.observation_elements];
		let observation = matrix::reshape(sampled.observation(), shape.clone())?;
		let next_observation = matrix::reshape(sampled.next_observation(), shape)?;
		let next_q = self.target.forward(&next_observation)?;

		self.training.zero_grad();
		let tape = GradientTape::new();
		let q = self.online.forward(&observation)?;
		let result = loss::dqn(
			&q,
			sampled.action(),
			sampled.reward(),
			&next_q,
			sampled.terminated(),
			sampled.truncated(),
			self.config.loss,
		)?;
		// Mean absolute TD error across the batch — composed from the loss
		// result's exposed selected/target Q values before backward. The
		// readback waits for complete_step's synchronization boundary; host
		// synchronization inside the open step frame is not admitted.
		let td_error = result.selected_q.sub(&result.target_q)?.abs()?.mean(-1)?;
		tape.backward(&result.loss)?;
		self.training.complete_step(&result.loss)?;
		let td_scalar = td_error.read_f32()?[0];
		if !td_scalar.is_finite() {
			return Err(Error::failed_precondition(
				"DQN TD-error metric is not finite",
			));
		}
		self.last_mean_abs_td_error = td_scalar;
		Ok(())
	}

	/// Deep-copy every online parameter into its matching target parameter.
	///
	/// # Errors
	///
	/// Returns an error for schema drift, copy submission, or completion failure.
	pub fn sync_target(&self) -> Result<()> {
		target::sync_exact(self.runtime, &[(self.online, self.target)], "DQN")
	}

	/// Return whether the configured budget or a callback stop has been reached.
	pub fn is_done(&self) -> bool {
		let snapshot = self.training.snapshot();
		self.training.stop_requested() || snapshot.step_count() >= self.config.updates
	}

	/// Return the last completed update metrics.
	pub const fn metrics(&self) -> DqnTrainerMetrics {
		self.metrics
	}

	/// Borrow the composed lifecycle for callbacks, sessions, and diagnostics.
	pub const fn training_loop(&self) -> &Training<'runtime, 'hooks> {
		&self.training
	}

	/// Mutably borrow the composed lifecycle before or between steps.
	pub fn training_loop_mut(&mut self) -> &mut Training<'runtime, 'hooks> {
		&mut self.training
	}

	/// Fire the explicit terminal callback boundary and return its final snapshot.
	///
	/// # Errors
	///
	/// Returns an error for an incomplete step or terminal callback failure.
	pub fn finish(self) -> Result<super::TrainingSnapshot> {
		self.training.finish()
	}
}

fn validate_config(replay: &ReplayBuffer, config: &DqnTrainerConfig) -> Result<()> {
	let replay_config = replay.config();
	if config.updates == 0
		|| config.batch_size == 0
		|| config.target_update_interval == 0
		|| config.observation_shape != replay_config.observation_shape
		|| !replay_config.action_shape.is_empty()
		|| replay_config.action_dtype != DType::I32
	{
		return Err(Error::invalid_argument(
			"DQN trainer expects positive update settings and scalar I32 replay actions",
		));
	}
	Ok(())
}

fn observation_elements(shape: &[usize]) -> Result<usize> {
	shape.iter().try_fold(1_usize, |count, extent| {
		count
			.checked_mul(*extent)
			.ok_or_else(|| Error::resource_exhausted("DQN observation size overflows usize"))
	})
}
