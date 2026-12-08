//! Environment-neutral categorical Proximal Policy Optimization coordinator.
//!
//! Port provenance: OA C++ `oa/ml/ppoTrainer.{h,cpp}`. Environment stepping
//! remains caller-owned; this trainer composes one retained rollout, the
//! Actor-Critic behavior contract, reverse mode, and [`RolloutTraining`].

use crate::{DType, Error, Matrix, Result, Runtime, matrix};

use super::{
	Optimizer, RolloutTraining, RolloutTrainingConfig, RolloutTrainingPhase, TrainingCallback,
	TrainingMetric, TrainingSnapshot,
};
pub use crate::ml::types::PpoTrainerConfig;
use crate::ml::{
	ActorCritic, GradientTape, PolicyResult, RolloutBatch, RolloutBuffer, RolloutConfig,
	RolloutTransition, advantage, loss, policy,
};

/// Scalar results from the last completed PPO update epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PpoTrainerMetrics {
	/// One-based count of fully updated rollouts.
	pub rollout: u64,
	/// One-based update epoch within the current/final rollout.
	pub update_epoch: u64,
	/// Last synchronized composite loss.
	pub total_loss: f32,
	/// Last synchronized clipped policy loss.
	pub policy_loss: f32,
	/// Last synchronized critic MSE.
	pub value_loss: f32,
	/// Last synchronized mean categorical entropy.
	pub entropy: f32,
	/// Last synchronized K3-estimator approximate KL divergence between the
	/// sampling policy and the current policy — the standard PPO
	/// early-stopping signal. Weighted across minibatches exactly like the
	/// loss metrics.
	pub approx_kl: f32,
	/// Last synchronized fraction of samples whose probability ratio left
	/// the clip range `±clip_epsilon` — the PPO clipping activity signal.
	///
	/// The compiled capture/update route does not yet compose
	/// ratio-dependent signals in-graph and reports NaN for both
	/// `approx_kl` and `clip_fraction`.
	pub clip_fraction: f32,
}

impl PpoTrainerMetrics {
	/// Construct metrics for zero completed rollouts.
	#[inline]
	#[must_use]
	pub fn new() -> Self {
		Self::default()
	}
}

/// Complete caller-driven categorical PPO lifecycle.
///
/// The Runtime, model, and optimizer remain caller-owned. The trainer owns only
/// its fixed-capacity rollout and lifecycle state. Drop performs no submission,
/// waiting, or terminal callbacks; call [`PpoTrainer::finish`] explicitly.
#[must_use]
pub struct PpoTrainer<'runtime, 'hooks> {
	runtime: &'runtime Runtime,
	model: &'runtime dyn ActorCritic,
	config: PpoTrainerConfig,
	observation_elements: usize,
	rollout: RolloutBuffer,
	training: RolloutTraining<'runtime, 'hooks>,
	metrics: PpoTrainerMetrics,
	action_index: u64,
	collection_action_index: u64,
	collecting: bool,
	collection_abortable: bool,
	compiled: Option<&'hooks mut super::PpoUpdateProgram>,
	// Present only when the model declares row-independent evaluation; other
	// models evaluate each successor batch in observe.
	deferred_bootstrap: Option<DeferredBootstrap>,
}

/// Per-step successor observations retained for the batched next-value
/// evaluation recorded at end_collection. The cursor's second word keeps
/// training_accumulate in overwrite mode and its first word stays zero so
/// next_observation_append rows come from the host step index alone.
struct DeferredBootstrap {
	observations: Matrix,
	cursor: Matrix,
}

impl<'runtime, 'hooks> PpoTrainer<'runtime, 'hooks> {
	/// Construct a checked PPO trainer and its retained rollout storage.
	///
	/// # Errors
	///
	/// Returns an error for invalid schedule/observation/loss policy, model
	/// ownership mismatch, rollout allocation, or optimizer ownership failure.
	pub fn new(
		runtime: &'runtime Runtime,
		model: &'runtime dyn ActorCritic,
		optimizer: &'runtime mut dyn Optimizer,
		config: PpoTrainerConfig,
	) -> Result<Self> {
		let training = RolloutTraining::new(runtime, optimizer, rollout_training_config(&config))?;
		Self::new_with_training(runtime, model, config, training, None)
	}

	/// Construct PPO with a reusable bounded AdamW update program.
	/// Keep `program` across rollout/checkpoint boundaries; compilation happens
	/// once per fixed topology/geometry, not once per minibatch or rollout.
	/// # Errors
	/// Returns the errors of `new`; update capture failures are reported by `update`.
	pub fn new_compiled(
		runtime: &'runtime Runtime,
		model: &'runtime dyn ActorCritic,
		optimizer: &'runtime mut super::AdamW,
		program: &'hooks mut super::PpoUpdateProgram,
		config: PpoTrainerConfig,
	) -> Result<Self> {
		let training =
			RolloutTraining::new_compiled(runtime, optimizer, rollout_training_config(&config))?;
		Self::new_with_training(runtime, model, config, training, Some(program))
	}

	fn new_with_training(
		runtime: &'runtime Runtime,
		model: &'runtime dyn ActorCritic,
		config: PpoTrainerConfig,
		mut training: RolloutTraining<'runtime, 'hooks>,
		mut compiled: Option<&'hooks mut super::PpoUpdateProgram>,
	) -> Result<Self> {
		let observation_elements = validate_config(&config)?;
		for parameter in model.all_parameters()? {
			if !runtime.owns_matrix(&parameter.data()) {
				return Err(Error::invalid_argument(
					"PPO model must belong to selected runtime",
				));
			}
		}
		let expected = RolloutConfig {
			time: config.horizon,
			environments: config.environments,
			observation_shape: config.observation_shape.clone(),
		};
		let rollout = match compiled.as_deref_mut() {
			Some(program) => match program.rollout.take() {
				Some(rollout) if rollout.config() == &expected => rollout,
				Some(rollout) => {
					program.rollout = Some(rollout);
					return Err(Error::failed_precondition(
						"compiled PPO rollout geometry changed",
					));
				}
				None if program.is_compiled() => {
					return Err(Error::failed_precondition(
						"compiled PPO trainer must finish before reuse",
					));
				}
				None => RolloutBuffer::new(runtime, expected)?,
			},
			None => RolloutBuffer::new(runtime, expected)?,
		};
		if compiled.is_some()
			|| (config.update_minibatch_size != 0
				&& config.update_minibatch_size < config.horizon * config.environments)
		{
			training.update_loop_mut().disable_eager_resource_reuse();
		}
		let deferred_bootstrap = if model.evaluates_rows_independently() {
			let rows = config
				.horizon
				.checked_mul(config.environments)
				.ok_or_else(|| Error::resource_exhausted("PPO next_observation rows overflow usize"))?;
			let count = rows
				.checked_mul(observation_elements)
				.ok_or_else(|| Error::resource_exhausted("PPO next_observation storage overflows usize"))?;
			Some(DeferredBootstrap {
				observations: Matrix::allocate(
					&runtime.handle(),
					vec![rows, observation_elements],
					count,
					DType::F32,
				)?,
				cursor: Matrix::new_from_slice_on(runtime, [2], &[0_u32, 1])?,
			})
		} else {
			None
		};
		Ok(Self {
			runtime,
			model,
			config,
			observation_elements,
			rollout,
			training,
			metrics: PpoTrainerMetrics::default(),
			action_index: 0,
			collection_action_index: 0,
			collecting: false,
			collection_abortable: false,
			compiled,
			deferred_bootstrap,
		})
	}

	/// Register one borrowed metric on the optimizer-update lifecycle.
	pub fn add_metric(&mut self, metric: &'hooks mut dyn TrainingMetric) {
		self.training.update_loop_mut().add_metric(metric);
	}

	/// Register one borrowed callback on the optimizer-update lifecycle.
	pub fn add_callback(&mut self, callback: &'hooks mut dyn TrainingCallback) {
		self.training.update_loop_mut().add_callback(callback);
	}

	/// Reset and begin the next collection cycle.
	///
	/// # Errors
	///
	/// Returns an error unless the trainer needs collection or reset recording
	/// fails.
	pub fn begin_collection(&mut self) -> Result<()> {
		if self.collecting || self.training.phase() != RolloutTrainingPhase::Collect {
			return Err(Error::failed_precondition(
				"PPO begin_collection requires an idle Collect phase",
			));
		}
		self.training.begin_rollout(&mut self.rollout)?;
		self.collection_action_index = self.action_index;
		self.collecting = true;
		self.collection_abortable = true;
		Ok(())
	}

	/// Collect a complete trading rollout through fixed reset/step/GAE programs.
	/// The final decision closes every lane exactly as `step_terminal` does.
	/// # Errors
	/// Rejects changed owners/geometry, stale execution, unhealthy lanes or any
	/// replay failure. Submitted collection is not rollbackable; resume from the
	/// last completed checkpoint after failure.
	#[cfg(feature = "crypto")]
	pub fn collect_trading(
		&mut self,
		environment: &mut crate::ml::environment::TradingEnvironment<'_>,
		program: &mut super::TradingRolloutProgram,
		reset_seed: u64,
		check_every: u32,
		reward_offset: f32,
	) -> Result<std::time::Duration> {
		self.collect_trading_impl(
			environment,
			program,
			super::trading_rollout::CollectionOptions {
				seed: reset_seed,
				check_every,
				shaping: reward_offset,
				continuing: false,
			},
		)
	}

	/// Collect a bounded PPO chunk while retaining positions, pending execution,
	/// account state and episode cursor across chunks. Only actual environment
	/// episode boundaries reset lanes; GAE bootstraps the final nonterminal value.
	/// # Errors
	/// Same ownership/geometry/completion gates as `collect_trading`.
	#[cfg(feature = "crypto")]
	pub fn collect_trading_continuing(
		&mut self,
		environment: &mut crate::ml::environment::TradingEnvironment<'_>,
		program: &mut super::TradingRolloutProgram,
		reset_seed: u64,
		check_every: u32,
		reward_offset: f32,
	) -> Result<std::time::Duration> {
		self.collect_trading_impl(
			environment,
			program,
			super::trading_rollout::CollectionOptions {
				seed: reset_seed,
				check_every,
				shaping: reward_offset,
				continuing: true,
			},
		)
	}

	/// Collect a bounded PPO chunk from any [`CompiledEnvironment`](crate::ml::environment::CompiledEnvironment),
	/// resetting all lanes at the chunk boundary.
	///
	/// Replays the captured reset/step/GAE plans owned by `program` instead of
	/// recording host commands per step (OA-CC-20).
	///
	/// # Errors
	/// Rejects changed owners/geometry, stale execution, unhealthy lanes or any
	/// replay failure. Submitted collection is not rollbackable; resume from the
	/// last completed checkpoint after failure.
	pub fn collect_compiled<E: crate::ml::environment::CompiledEnvironment>(
		&mut self,
		environment: &mut E,
		program: &mut super::CompiledRollout,
		reset_seed: u64,
		check_every: u32,
		reward_offset: f32,
	) -> Result<std::time::Duration> {
		self.collect_compiled_impl(
			environment,
			program,
			super::CompiledCollectionOptions {
				seed: reset_seed,
				check_every,
				shaping: reward_offset,
				continuing: false,
			},
		)
	}

	/// Collect a bounded PPO chunk while retaining episode state across
	/// chunks. Only actual environment episode boundaries reset lanes; GAE
	/// bootstraps the final nonterminal value.
	///
	/// # Errors
	/// Same ownership/geometry/completion gates as `collect_compiled`.
	pub fn collect_compiled_continuing<E: crate::ml::environment::CompiledEnvironment>(
		&mut self,
		environment: &mut E,
		program: &mut super::CompiledRollout,
		reset_seed: u64,
		check_every: u32,
		reward_offset: f32,
	) -> Result<std::time::Duration> {
		self.collect_compiled_impl(
			environment,
			program,
			super::CompiledCollectionOptions {
				seed: reset_seed,
				check_every,
				shaping: reward_offset,
				continuing: true,
			},
		)
	}

	fn collect_compiled_impl<E: crate::ml::environment::CompiledEnvironment>(
		&mut self,
		environment: &mut E,
		program: &mut super::CompiledRollout,
		options: super::CompiledCollectionOptions,
	) -> Result<std::time::Duration> {
		if self.collecting || self.training.phase() != RolloutTrainingPhase::Collect {
			return Err(Error::failed_precondition(
				"compiled collection requires idle Collect phase",
			));
		}
		self.training.begin_replayed_rollout(&mut self.rollout)?;
		self.collection_action_index = self.action_index;
		self.collecting = true;
		self.collection_abortable = false;
		let mut config = self.config.clone();
		config.seed = config
			.seed
			.checked_add(self.action_index)
			.ok_or_else(|| Error::resource_exhausted("PPO action seed exhausted"))?;
		let elapsed = program.collect(
			self.runtime,
			self.model,
			environment,
			&mut self.rollout,
			&config,
			options,
		)?;
		self.action_index = self
			.action_index
			.checked_add(self.config.horizon as u64)
			.ok_or_else(|| Error::resource_exhausted("PPO action cursor exhausted"))?;
		self
			.training
			.finalize_rollout(&mut self.rollout, self.config.gae)?;
		self.collecting = false;
		Ok(elapsed)
	}

	#[cfg(feature = "crypto")]
	fn collect_trading_impl(
		&mut self,
		environment: &mut crate::ml::environment::TradingEnvironment<'_>,
		program: &mut super::TradingRolloutProgram,
		options: super::trading_rollout::CollectionOptions,
	) -> Result<std::time::Duration> {
		if self.collecting || self.training.phase() != RolloutTrainingPhase::Collect {
			return Err(Error::failed_precondition(
				"compiled trading collection requires idle Collect phase",
			));
		}
		self.training.begin_replayed_rollout(&mut self.rollout)?;
		self.collection_action_index = self.action_index;
		self.collecting = true;
		self.collection_abortable = false;
		let mut config = self.config.clone();
		config.seed = config
			.seed
			.checked_add(self.action_index)
			.ok_or_else(|| Error::resource_exhausted("PPO action seed exhausted"))?;
		let elapsed = program.collect(
			self.runtime,
			self.model,
			environment,
			&mut self.rollout,
			&config,
			options,
		)?;
		self.action_index = self
			.action_index
			.checked_add(self.config.horizon as u64)
			.ok_or_else(|| Error::resource_exhausted("PPO action cursor exhausted"))?;
		self
			.training
			.finalize_rollout(&mut self.rollout, self.config.gae)?;
		self.collecting = false;
		Ok(elapsed)
	}

	/// Number of vector decisions consumed by this trainer's policy RNG stream.
	pub const fn action_index(&self) -> u64 {
		self.action_index
	}

	/// Restore a persisted policy cursor before collecting the next chunk.
	/// # Errors
	/// Requires idle Collect phase and an unexhausted checked seed range.
	pub fn restore_action_index(&mut self, index: u64) -> Result<()> {
		if self.collecting || self.training.phase() != RolloutTrainingPhase::Collect {
			return Err(Error::failed_precondition(
				"PPO cursor restore requires idle Collect phase",
			));
		}
		self
			.config
			.seed
			.checked_add(index)
			.and_then(|v| v.checked_add(self.config.horizon as u64))
			.ok_or_else(|| Error::resource_exhausted("PPO restored seed exhausted"))?;
		self.action_index = index;
		self.collection_action_index = index;
		Ok(())
	}

	/// Sample one action and its stored policy statistics for a vector observation.
	///
	/// # Errors
	///
	/// Returns an error outside active collection, on seed overflow, or from
	/// observation reshape, model evaluation, or categorical sampling.
	pub fn act(&mut self, observation: &Matrix) -> Result<PolicyResult> {
		if !self.collecting {
			return Err(Error::failed_precondition(
				"PPO act requires active collection",
			));
		}
		let flat = matrix::reshape(
			observation,
			[self.config.environments, self.observation_elements],
		)?;
		let network = self.model.evaluate(&flat)?;
		self.action_index = self
			.action_index
			.checked_add(1)
			.ok_or_else(|| Error::resource_exhausted("PPO action seed index exhausted"))?;
		let seed = self
			.config
			.seed
			.checked_add(self.action_index)
			.ok_or_else(|| Error::resource_exhausted("PPO action seed exhausted"))?;
		policy::sample_categorical(&network.logits, &network.value, seed)
	}

	/// Append one environment step using statistics returned by [`Self::act`].
	///
	/// The next critic evaluation remains outside a gradient tape. When the
	/// model reports [`ActorCritic::evaluates_rows_independently`], the
	/// successor observation is instead retained for one batched critic
	/// evaluation recorded by [`Self::end_collection`]; the appended
	/// next-value slot carries `policy_result.value` as a placeholder that
	/// the batched pass overwrites before GAE consumes it.
	///
	/// # Errors
	///
	/// Returns an error outside collection, at rollout capacity, or for
	/// invalid observation, policy, transition, model, or device-recording
	/// contracts.
	#[allow(
		clippy::too_many_arguments,
		reason = "the PPO transition boundary keeps observation, reward, and both terminal meanings explicit"
	)]
	pub fn observe(
		&mut self,
		observation: &Matrix,
		next_observation: &Matrix,
		reward: &Matrix,
		terminated: &Matrix,
		truncated: &Matrix,
		policy_result: &PolicyResult,
	) -> Result<()> {
		if !self.collecting {
			return Err(Error::failed_precondition(
				"PPO observe requires active collection",
			));
		}
		if self.rollout.len() == self.rollout.capacity() {
			return Err(Error::resource_exhausted(
				"PPO observe exceeds rollout capacity",
			));
		}
		let next_flat = matrix::reshape(
			next_observation,
			[self.config.environments, self.observation_elements],
		)?;
		let next_value = match &self.deferred_bootstrap {
			Some(deferred) => {
				crate::ml::rollout::next_observation_append(
					&next_flat,
					&deferred.observations,
					&deferred.cursor,
					self.rollout.len(),
					self
						.config
						.environments
						.checked_mul(self.observation_elements)
						.ok_or_else(|| Error::resource_exhausted("PPO observation count overflows usize"))?,
				)?;
				policy_result.value.clone()
			}
			None => self.model.evaluate(&next_flat)?.value,
		};
		self.rollout.append(&RolloutTransition::new(
			observation.clone(),
			policy_result.action.clone(),
			reward.clone(),
			policy_result.value.clone(),
			next_value,
			policy_result.log_probability.clone(),
			terminated.clone(),
			truncated.clone(),
		))
	}

	/// Finalize a full collection with GAE and enter Update.
	///
	/// For row-independent models, one batched critic evaluation over every
	/// retained successor observation replaces the per-step evaluation in
	/// [`Self::observe`], which would record under the same unchanged model
	/// parameters; done lanes keep their pre-reset successor state because
	/// retention happens before the environment reset overwrites it.
	///
	/// # Errors
	///
	/// Returns an error outside collection, before the rollout is full, or when
	/// GAE recording fails.
	pub fn end_collection(&mut self) -> Result<()> {
		if !self.collecting {
			return Err(Error::failed_precondition(
				"PPO end_collection requires active collection",
			));
		}
		if self.rollout.len() != self.rollout.capacity() {
			return Err(Error::failed_precondition(
				"PPO end_collection requires a complete rollout",
			));
		}
		if let Some(deferred) = &self.deferred_bootstrap {
			let network = self.model.evaluate(&deferred.observations)?;
			crate::ml::matrix::training_accumulate(
				self.rollout.batch().next_value(),
				&network
					.value
					.reshape_view(vec![self.config.horizon, self.config.environments])?,
				&deferred.cursor,
				1.0,
			)?;
		}
		self
			.training
			.finalize_rollout(&mut self.rollout, self.config.gae)?;
		self.collecting = false;
		Ok(())
	}

	/// Rewind collection state after the enclosing Runtime transaction rejects.
	///
	/// This remains valid after finalization until the first update begins.
	///
	/// # Errors
	///
	/// Returns an error when there is no abortable collection or the underlying
	/// rollout lifecycle has already begun updating.
	pub fn abort_collection(&mut self) -> Result<()> {
		if !self.collection_abortable {
			return Err(Error::failed_precondition(
				"PPO has no unsubmitted collection to abort",
			));
		}
		self.training.abort_rollout(&mut self.rollout)?;
		self.action_index = self.collection_action_index;
		self.collecting = false;
		self.collection_abortable = false;
		Ok(())
	}

	/// Perform one PPO epoch with sample-weighted gradient accumulation.
	///
	/// Returns `false` when paused, stopped, or complete without authoring an
	/// update. The caller repeats this until collection is needed or training is
	/// done.
	///
	/// # Errors
	///
	/// Returns an error outside Update or from model evaluation, advantage
	/// normalization, loss, reverse mode, optimizer, runtime, metrics, or callbacks.
	pub fn update(&mut self) -> Result<bool> {
		if self.training.phase() != RolloutTrainingPhase::Update {
			return Err(Error::failed_precondition(
				"PPO update requires the Update phase",
			));
		}
		// Collection is caller-owned. Flush its pending reset/GAE work before
		// begin_update opens the next stable resource frame. This keeps it out
		// of update timestamps without submitting an unsealed training frame.
		if self.config.enable_gpu_timing
			&& self.runtime.has_pending_work()
			&& let Err(error) = self.runtime.checkpoint().and_then(|event| event.wait())
		{
			self.runtime.abort_pending_work();
			return self.training.fail_update(error);
		}
		if !self.training.begin_update()? {
			return Ok(false);
		}
		self.collection_abortable = false;
		let result = self.record_update();
		if let Err(error) = result {
			self.runtime.abort_pending_work();
			return self.training.fail_update(error);
		}
		Ok(true)
	}

	fn record_update(&mut self) -> Result<()> {
		if let Some(program) = self.compiled.as_deref_mut() {
			self.metrics = program.update(
				self.runtime,
				self.model,
				&self.config,
				self.rollout.batch(),
				&mut self.training,
			)?;
			return Ok(());
		}
		let batch = self
			.config
			.horizon
			.checked_mul(self.config.environments)
			.ok_or_else(|| Error::resource_exhausted("PPO batch size overflows usize"))?;
		let rollout = self.rollout.batch();
		let observation = matrix::reshape(rollout.observation(), [batch, self.observation_elements])?;
		let action = matrix::reshape(rollout.action(), [batch])?;
		let old_log_probability = matrix::reshape(rollout.old_log_probability(), [batch])?;
		let advantage = matrix::reshape(rollout.advantage(), [batch])?;
		let target_return = matrix::reshape(rollout.returns(), [batch])?;

		let normalized_advantage = advantage::normalize(&advantage, 1.0e-8)?;
		let minibatch = if self.config.update_minibatch_size == 0 {
			batch
		} else {
			self.config.update_minibatch_size
		};
		self.training.update_loop().zero_grad();
		let mut metrics = [0.0_f64; 6];
		let mut device_prefix = std::time::Duration::ZERO;
		for start in (0..batch).step_by(minibatch) {
			let end = start.saturating_add(minibatch).min(batch);
			let count = end - start;
			let [observations, actions, old_logs, advantages, returns] = if count == batch {
				[
					observation.clone(),
					action.clone(),
					old_log_probability.clone(),
					normalized_advantage.clone(),
					target_return.clone(),
				]
			} else {
				crate::ml::rollout::minibatch(
					[
						&observation,
						&action,
						&old_log_probability,
						&normalized_advantage,
						&target_return,
					],
					start,
					count,
				)?
			};
			let tape = GradientTape::new();
			let network = self.model.evaluate(&observations)?;
			let policy = policy::evaluate_categorical(&network.logits, &actions, &network.value)?;
			let loss = loss::ppo(
				&policy.log_probability,
				&old_logs,
				&advantages,
				&policy.value,
				&returns,
				&policy.entropy,
				self.config.loss,
			)?;
			let total_loss = self.model.auxiliary_loss(&loss.total_loss)?;
			let weight = count as f64 / batch as f64;
			let weighted = matrix::scale(&total_loss, weight as f32)?;
			tape.backward(&weighted)?;
			// Exact completion releases the preceding tape's transient storage.
			// Without this boundary Runtime would retain every minibatch at once.
			if minibatch == batch {
				self.training.complete_update(&total_loss)?;
			} else if self.config.enable_gpu_timing {
				let elapsed = self.runtime.checkpoint_timed()?.device_duration()?;
				device_prefix = device_prefix
					.checked_add(elapsed)
					.ok_or_else(|| Error::resource_exhausted("PPO minibatch device time overflow"))?;
			} else {
				self.runtime.checkpoint()?.wait()?;
			}
			// Algorithm signals: the K3 KL estimate composes on-device
			// (mean(exp(r) − 1 − r) over the log-ratio), while the clip
			// fraction counts ratio excursions host-side from the same small
			// vector — the update loop is already host-gated per minibatch,
			// so the bounded readback adds no new synchronization class.
			let log_ratio = policy.log_probability.sub(&old_logs)?;
			let ratio = log_ratio.exp()?;
			let kl = ratio.sub_scalar(1.0)?.sub(&log_ratio)?.mean(-1)?;
			let kl_scalar = kl.read_f32()?[0];
			if !kl_scalar.is_finite() {
				return Err(Error::failed_precondition(
					"PPO update metric is not finite",
				));
			}
			metrics[4] += weight * f64::from(kl_scalar);
			let ratio_host = ratio.read_f32()?;
			let epsilon = f64::from(self.config.loss.clip_epsilon);
			let clipped = ratio_host
				.iter()
				.filter(|value| (f64::from(**value) - 1.0).abs() > epsilon)
				.count();
			metrics[5] += weight * clipped as f64 / ratio_host.len().max(1) as f64;
			for (sum, value) in metrics.iter_mut().take(4).zip([
				&total_loss,
				&loss.policy_loss,
				&loss.value_loss,
				&loss.entropy,
			]) {
				let scalar = value.read_f32()?[0];
				if !scalar.is_finite() {
					return Err(Error::failed_precondition(
						"PPO update metric is not finite",
					));
				}
				*sum += weight * f64::from(scalar);
			}
		}
		if minibatch < batch {
			let total_loss = Matrix::new_from_f32_on(self.runtime, [], &[metrics[0] as f32])?;
			self
				.training
				.complete_update_with_device_prefix(&total_loss, device_prefix)?;
		}
		self.metrics = PpoTrainerMetrics {
			rollout: self.training.rollout_index(),
			update_epoch: self.training.update_epoch(),
			total_loss: metrics[0] as f32,
			policy_loss: metrics[1] as f32,
			value_loss: metrics[2] as f32,
			entropy: metrics[3] as f32,
			approx_kl: metrics[4] as f32,
			clip_fraction: metrics[5] as f32,
		};
		Ok(())
	}

	/// Return whether another collection must begin before an update.
	pub fn needs_collection(&self) -> bool {
		!self.collecting && self.training.phase() == RolloutTrainingPhase::Collect
	}

	/// Return whether every configured rollout/update cycle has completed.
	pub fn is_done(&self) -> bool {
		self.training.is_done()
	}

	/// Return the current Collect/Update/Complete phase.
	pub const fn phase(&self) -> RolloutTrainingPhase {
		self.training.phase()
	}

	/// Return the immutable PPO policy.
	pub const fn config(&self) -> &PpoTrainerConfig {
		&self.config
	}

	/// Return the last synchronized update metrics.
	pub const fn metrics(&self) -> PpoTrainerMetrics {
		self.metrics
	}

	/// Return the retained rollout matrices.
	pub const fn batch(&self) -> &RolloutBatch {
		self.rollout.batch()
	}

	/// Borrow the shared optimizer/update lifecycle.
	pub const fn training_loop(&self) -> &super::Training<'runtime, 'hooks> {
		self.training.update_loop()
	}

	/// Finish a complete/stopped PPO lifecycle and fire terminal callbacks.
	///
	/// # Errors
	///
	/// Returns an error before completion or from terminal callbacks.
	pub fn finish(self) -> Result<TrainingSnapshot> {
		let snapshot = self.training.finish()?;
		if let Some(program) = self.compiled {
			program.rollout = Some(self.rollout);
		}
		Ok(snapshot)
	}
}

fn validate_config(config: &PpoTrainerConfig) -> Result<usize> {
	if config.rollouts == 0
		|| config.horizon == 0
		|| config.environments == 0
		|| config.update_epochs == 0
		|| config.observation_shape.is_empty()
	{
		return Err(Error::invalid_argument(
			"PPO requires nonzero rollout dimensions and a nonempty observation shape",
		));
	}
	let elements = config
		.observation_shape
		.iter()
		.try_fold(1_usize, |count, extent| count.checked_mul(*extent))
		.ok_or_else(|| Error::resource_exhausted("PPO observation size overflows usize"))?;
	if elements == 0 {
		return Err(Error::invalid_argument(
			"PPO observation shape must contain elements",
		));
	}
	config
		.horizon
		.checked_mul(config.environments)
		.ok_or_else(|| Error::resource_exhausted("PPO batch size overflows usize"))?;
	let batch = config.horizon * config.environments;
	if config.update_minibatch_size > batch {
		return Err(Error::invalid_argument(
			"PPO update minibatch size exceeds rollout batch",
		));
	}
	if !config.gae.gamma.is_finite()
		|| !(0.0..=1.0).contains(&config.gae.gamma)
		|| !config.gae.lambda.is_finite()
		|| !(0.0..=1.0).contains(&config.gae.lambda)
		|| !config.loss.clip_epsilon.is_finite()
		|| !(0.0..1.0).contains(&config.loss.clip_epsilon)
		|| !config.loss.value_coefficient.is_finite()
		|| config.loss.value_coefficient < 0.0
		|| !config.loss.entropy_coefficient.is_finite()
		|| config.loss.entropy_coefficient < 0.0
	{
		return Err(Error::invalid_argument("PPO GAE/loss policy is invalid"));
	}
	Ok(elements)
}

fn rollout_training_config(config: &PpoTrainerConfig) -> RolloutTrainingConfig {
	RolloutTrainingConfig {
		rollouts: config.rollouts,
		horizon: config.horizon,
		environments: config.environments,
		update_epochs: config.update_epochs,
		timer_name: "ppo_update".into(),
		enable_gpu_timing: config.enable_gpu_timing,
	}
}
