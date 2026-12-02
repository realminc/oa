//! Bounded PPO update replay. Donor objective/schedule: oa/ml/ppoTrainer.cpp.
//! Reuses OA capture, GradientTape and TrainingProgram; never owns execution.
use super::{PpoTrainerConfig, PpoTrainerMetrics, RolloutTraining, TrainingProgram};
use crate::ml::{ActorCritic, GradientTape, Parameter, RolloutBatch, advantage, loss, policy};
use crate::{Error, Event, ExecutionPlan, Matrix, Result, Runtime, matrix};
use std::time::Duration;

/// Reusable fixed-geometry PPO backward and AdamW programs.
///
/// Retain this value across trainers when checkpointing between rollouts. Each
/// minibatch reuses one bounded tape's storage, accumulating sample-weighted
/// gradients before exactly one AdamW step per epoch. Tail shapes compile once.
/// Drop never submits or waits. Different models/configurations are rejected.
#[derive(Default)]
pub struct PpoUpdateProgram {
	state: Option<State>,
	pub(super) rollout: Option<crate::ml::RolloutBuffer>,
}
struct State {
	config: PpoTrainerConfig,
	parameters: Vec<Parameter>,
	ids: Vec<u64>,
	accumulators: Vec<Matrix>,
	inputs: [Matrix; 5],
	normalize: ExecutionPlan,
	cursor: Matrix,
	metrics: [Matrix; 6],
	batches: Vec<(usize, ExecutionPlan)>,
	optimizer: TrainingProgram,
	epochs: u64,
}
impl PpoUpdateProgram {
	/// Construct an uncompiled PPO update program.
	#[inline]
	#[must_use]
	pub fn new() -> Self {
		Self::default()
	}

	/// Discard captured update graphs while retaining the reusable rollout storage.
	///
	/// Call between completed trainers when loss parameters change. The next update
	/// captures its new configuration; collection plans retain their buffer identities.
	/// Model parameters and optimizer state remain owned by their existing owners.
	pub fn invalidate_updates(&mut self) {
		self.state = None;
	}

	/// Number of complete epochs submitted through the compiled program.
	pub fn replay_count(&self) -> u64 {
		self.state.as_ref().map_or(0, |s| s.epochs)
	}
	/// Full graph-command recordings, excluding timestamp bracket commands.
	pub fn command_recording_count(&self) -> u64 {
		self.state.as_ref().map_or(0, |s| {
			s.normalize.diagnostics().command_recording_count()
				+ s.optimizer.diagnostics().command_recording_count()
				+ s
					.batches
					.iter()
					.map(|(_, p)| p.diagnostics().command_recording_count())
					.sum::<u64>()
		})
	}

	/// Whether the fixed update programs have been compiled.
	pub fn is_compiled(&self) -> bool {
		self.state.is_some()
	}
	pub(super) fn update(
		&mut self,
		runtime: &Runtime,
		model: &dyn ActorCritic,
		config: &PpoTrainerConfig,
		rollout: &RolloutBatch,
		training: &mut RolloutTraining<'_, '_>,
	) -> Result<PpoTrainerMetrics> {
		let batch = config
			.horizon
			.checked_mul(config.environments)
			.ok_or_else(|| Error::resource_exhausted("PPO batch overflow"))?;
		let width = config.observation_shape.iter().product::<usize>();
		let inputs = [
			matrix::reshape(rollout.observation(), [batch, width])?,
			matrix::reshape(rollout.action(), [batch])?,
			matrix::reshape(rollout.old_log_probability(), [batch])?,
			matrix::reshape(rollout.advantage(), [batch])?,
			matrix::reshape(rollout.returns(), [batch])?,
		];
		runtime.checkpoint()?.wait()?;
		if self.state.is_none() {
			self.state = Some(State::capture(
				runtime,
				model,
				config,
				inputs.clone(),
				training,
			)?);
		}
		let s = self.state.as_mut().expect("captured state");
		let ids = model
			.all_parameters()?
			.iter()
			.map(|p| p.data().value_id())
			.collect::<Vec<_>>();
		if ids != s.ids
			|| config.horizon != s.config.horizon
			|| config.environments != s.config.environments
			|| config.observation_shape != s.config.observation_shape
			|| config.update_minibatch_size != s.config.update_minibatch_size
			|| config.loss != s.config.loss
		{
			return Err(Error::failed_precondition(
				"compiled PPO model/geometry/loss changed",
			));
		}
		for (old, new) in s.inputs.iter().zip(&inputs) {
			if old.same_value_as(new) {
				continue;
			}
			if old.same_value_as(&s.inputs[3]) {
				s.normalize.bind_matrix_input(old, new)?;
			} else {
				for (_, plan) in &mut s.batches {
					plan.bind_matrix_input(old, new)?;
				}
			}
		}
		// Whole-rollout advantages are normalized once, before any microbatch.
		// Minibatch replays submit back-to-back and wait only for completion:
		// queue order preserves the accumulator writes, and cursor uploads
		// stage through the bounded input ring, so each in-flight submission
		// always reads a distinct staged slot. No observations or gradients
		// cross the host boundary.
		let mut events = vec![submit(runtime, &s.normalize, config.enable_gpu_timing)?];
		let mini = if config.update_minibatch_size == 0 {
			batch
		} else {
			config.update_minibatch_size
		};
		for start in (0..batch).step_by(mini) {
			let count = mini.min(batch - start);
			let (_, plan) = s
				.batches
				.iter_mut()
				.find(|(n, _)| *n == count)
				.expect("compiled tail");
			plan.upload_matrix_input(
				&s.cursor,
				&[
					u32::try_from(start).map_err(|_| Error::resource_exhausted("PPO cursor overflow"))?,
					u32::from(start == 0),
				],
			)?;
			events.push(submit(runtime, plan, config.enable_gpu_timing)?);
		}
		let mut elapsed = Duration::ZERO;
		if config.enable_gpu_timing {
			for event in &events {
				elapsed = elapsed
					.checked_add(event.device_duration()?)
					.ok_or_else(|| Error::resource_exhausted("PPO timing overflow"))?;
			}
		} else if let Some(event) = events.last() {
			// Every plan uses the same queue. Completion of the last exact
			// event covers all preceding submissions; retain their owners here.
			event.wait()?;
		}
		let mut metrics = [0.0; 6];
		for (out, value) in metrics.iter_mut().zip(&s.metrics) {
			*out = value.read_f32()?[0];
			if !out.is_finite() {
				return Err(Error::failed_precondition("compiled PPO metric not finite"));
			}
		}
		for (p, g) in s.parameters.iter().zip(&s.accumulators) {
			p.restore_gradient(g.clone());
		}
		training.complete_compiled_update(&mut s.optimizer, elapsed)?;
		s.epochs = s
			.epochs
			.checked_add(1)
			.ok_or_else(|| Error::resource_exhausted("PPO replay count overflow"))?;
		Ok(PpoTrainerMetrics {
			rollout: training.rollout_index(),
			update_epoch: training.update_epoch(),
			total_loss: metrics[0],
			policy_loss: metrics[1],
			value_loss: metrics[2],
			entropy: metrics[3],
			approx_kl: metrics[4],
			clip_fraction: metrics[5],
		})
	}
}
impl State {
	fn capture(
		runtime: &Runtime,
		model: &dyn ActorCritic,
		config: &PpoTrainerConfig,
		inputs: [Matrix; 5],
		training: &mut RolloutTraining<'_, '_>,
	) -> Result<Self> {
		let parameters = model.all_parameters()?;
		let ids = parameters.iter().map(|p| p.data().value_id()).collect();
		let accumulators = parameters
			.iter()
			.map(|p| {
				let d = p.data();
				Matrix::new_from_f32_on(runtime, d.shape().to_vec(), &vec![0.; d.num_elements()])
			})
			.collect::<Result<Vec<_>>>()?;
		let metrics: [Result<Matrix>; 6] =
			std::array::from_fn(|_| Matrix::new_from_f32_on(runtime, [], &[0.]));
		let metrics: [Matrix; 6] = metrics
			.into_iter()
			.collect::<Result<Vec<_>>>()?
			.try_into()
			.map_err(|_| Error::internal("PPO metric count"))?;
		let cursor = Matrix::new_from_slice_on(runtime, [2], &[0_u32, 1])?;
		runtime.checkpoint()?.wait()?;
		let normalized = Matrix::new_from_f32_on(
			runtime,
			inputs[3].shape().to_vec(),
			&vec![0.; inputs[3].num_elements()],
		)?;
		let copy_cursor = Matrix::new_from_slice_on(runtime, [2], &[0_u32, 1])?;
		let (normalize, ()) = runtime.capture_with_initialized_state(&[&normalized], || {
			crate::ml::matrix::training_accumulate(
				&normalized,
				&advantage::normalize(&inputs[3], 1e-8)?,
				&copy_cursor,
				1.,
			)
		})?;
		let batch = config.horizon * config.environments;
		let mini = if config.update_minibatch_size == 0 {
			batch
		} else {
			config.update_minibatch_size
		};
		let mut counts = vec![mini];
		if !batch.is_multiple_of(mini) {
			counts.push(batch % mini);
		}
		let mut batches = Vec::new();
		for count in counts {
			for p in &parameters {
				p.clear_gradient();
			}
			let mutable = accumulators
				.iter()
				.chain(metrics.iter())
				.collect::<Vec<_>>();
			let (plan, ()) = runtime.capture_with_initialized_state(&mutable, || {
				let [obs, actions, logs, adv, ret] = crate::ml::rollout::minibatch_cursor(
					[&inputs[0], &inputs[1], &inputs[2], &normalized, &inputs[4]],
					&cursor,
					count,
				)?;
				let tape = GradientTape::new();
				let net = model.evaluate(&obs)?;
				let p = policy::evaluate_categorical(&net.logits, &actions, &net.value)?;
				let l = loss::ppo(
					&p.log_probability,
					&logs,
					&adv,
					&p.value,
					&ret,
					&p.entropy,
					config.loss,
				)?;
				let total = model.auxiliary_loss(&l.total_loss)?;
				let weight = count as f32 / batch as f32;
				tape.backward(&matrix::scale(&total, weight)?)?;
				for (p, target) in parameters.iter().zip(&accumulators) {
					let g = p
						.gradient()
						.ok_or_else(|| Error::failed_precondition("compiled PPO missing gradient"))?;
					crate::ml::matrix::training_accumulate(target, &g, &cursor, 1.)?;
				}
				// Algorithm signals compose in-graph after the tape is consumed:
				// K3 KL matches eager PPO (`mean(exp(r) - 1 - r)`), and strict-`>`
				// clip fraction subtracts `== eps` from `>= eps` over `|ratio - 1|`.
				let log_ratio = p.log_probability.sub(&logs)?;
				let ratio = log_ratio.exp()?;
				let approx_kl = matrix::reshape(&ratio.sub_scalar(1.0)?.sub(&log_ratio)?.mean(-1)?, [])?;
				let deviation = ratio.sub_scalar(1.0)?.abs()?;
				let eps = config.loss.clip_epsilon;
				let clip_mask =
					matrix::greater_equal(&deviation, eps)?.sub(&matrix::equal(&deviation, eps)?)?;
				let clip_fraction = matrix::reshape(&clip_mask.mean(-1)?, [])?;
				for (target, value) in metrics.iter().zip([
					&total,
					&l.policy_loss,
					&l.value_loss,
					&l.entropy,
					&approx_kl,
					&clip_fraction,
				]) {
					crate::ml::matrix::training_accumulate(target, value, &cursor, weight)?;
				}
				Ok(())
			})?;
			batches.push((count, plan));
		}
		let optimizer =
			TrainingProgram::capture(runtime, training.update_loop_mut().adamw_mut()?, || {
				for (p, g) in parameters.iter().zip(&accumulators) {
					p.restore_gradient(g.clone());
				}
				matrix::scale(&metrics[0], 1.)
			})?;
		Ok(Self {
			config: config.clone(),
			parameters,
			ids,
			accumulators,
			inputs,
			normalize,
			cursor,
			metrics,
			batches,
			optimizer,
			epochs: 0,
		})
	}
}
fn submit(runtime: &Runtime, plan: &ExecutionPlan, timed: bool) -> Result<Event> {
	if timed {
		runtime.submit_timed(plan)
	} else {
		runtime.submit(plan)
	}
}
