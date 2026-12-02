//! Explicit policy-evaluation telemetry boundaries.

use crate::{Error, Result, matrix};

use super::{
	ActorCritic, EnvironmentSpaceKind,
	environment::Environment,
	policy,
	rollout::{RolloutBuffer, RolloutConfig, RolloutTransition},
};
pub use crate::ml::types::PolicyEvaluationConfig;

impl Default for PolicyEvaluationConfig {
	fn default() -> Self {
		Self {
			horizon: 1000,
			seed: 1,
		}
	}
}

/// Completed categorical evaluation telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PolicyEvaluationMetrics {
	/// Vector-environment steps evaluated.
	pub environment_steps: u64,
	/// Individual lane transitions evaluated.
	pub transitions: u64,
	/// Terminated or truncated episodes completed inside the horizon.
	pub completed_episodes: u64,
	/// Mean return across completed episodes, or zero when none completed.
	pub mean_completed_return: f32,
	/// Minimum completed return, or zero when none completed.
	pub minimum_completed_return: f32,
	/// Maximum completed return, or zero when none completed.
	pub maximum_completed_return: f32,
	/// Completed episodes ended by true termination.
	pub terminated_episodes: u64,
	/// Completed episodes ended by external truncation (time limit).
	pub truncated_episodes: u64,
	/// Mean length in steps across completed episodes, or zero when none
	/// completed.
	pub mean_completed_length: f32,
	/// Maximum length in steps across completed episodes, or zero when none
	/// completed.
	pub maximum_completed_length: u64,
}

/// Deterministically evaluate a categorical policy and return compact telemetry.
///
/// Bounded recording batches share one rollout buffer and carry the lane state
/// across submissions. Greedy action selection uses the donor temperature-zero
/// route. The environment remains open and idle after the final readbacks.
///
/// # Errors
///
/// Returns an error for zero horizon/lanes, a non-discrete environment, model
/// ownership mismatch, environment/model/policy/rollout recording failure,
/// submission/wait failure, readback failure, or counter overflow.
pub fn evaluate_categorical(
	environment: &mut dyn Environment,
	model: &dyn ActorCritic,
	config: PolicyEvaluationConfig,
) -> Result<PolicyEvaluationMetrics> {
	if config.horizon == 0 || environment.environments() == 0 {
		return Err(Error::invalid_argument(
			"categorical evaluation requires a nonempty horizon and vector environment",
		));
	}
	if environment.spec().action().kind() != EnvironmentSpaceKind::Discrete {
		return Err(Error::invalid_argument(
			"categorical evaluation requires a discrete action space",
		));
	}
	for parameter in model.all_parameters()? {
		if !environment.runtime().owns_matrix(&parameter.data()) {
			return Err(Error::invalid_argument(
				"evaluation model must belong to the environment Runtime",
			));
		}
	}
	let environments = environment.environments() as usize;
	let observation_shape = environment.spec().observation().shape().to_vec();
	let observation_elements = environment.spec().observation().elements_per_environment();
	let mut rollout = RolloutBuffer::new(
		environment.runtime(),
		RolloutConfig {
			time: config.horizon,
			environments,
			observation_shape,
		},
	)?;

	// Bound the number of transient policy and append commands retained by
	// a single recording while preserving the original episode sequence.
	const RECORDING_STEPS: usize = 32;
	for start in (0..config.horizon).step_by(RECORDING_STEPS) {
		let steps = (config.horizon - start).min(RECORDING_STEPS);
		let recorded = (|| {
			if start == 0 {
				environment.reset(config.seed)?;
				rollout.reset()?;
			} else {
				environment.begin()?;
			}
			record_categorical_evaluation(
				environment,
				model,
				steps,
				config.seed,
				environments,
				observation_elements,
				&mut rollout,
			)
		})();
		if let Err(error) = recorded {
			let _ = environment.cancel();
			rollout.abort_unsubmitted();
			return Err(error);
		}
		let event = environment.submit()?;
		environment.wait(&event)?;
	}
	let reward = rollout.batch().reward().read_f32()?;
	let terminated = rollout.batch().terminated().read::<u8>()?;
	let truncated = rollout.batch().truncated().read::<u8>()?;
	summarize(
		config.horizon,
		environments,
		&reward,
		&terminated,
		&truncated,
	)
}

fn record_categorical_evaluation(
	environment: &mut dyn Environment,
	model: &dyn ActorCritic,
	steps: usize,
	seed: u64,
	environments: usize,
	observation_elements: usize,
	rollout: &mut RolloutBuffer,
) -> Result<()> {
	for _ in 0..steps {
		let observation = environment.observation().clone();
		let flat = matrix::reshape(&observation, [environments, observation_elements])?;
		let network = model.evaluate(&flat)?;
		let action = matrix::sample_logits(&network.logits, 0.0, 0, 1.0, seed)?;
		let selected = policy::evaluate_categorical(&network.logits, &action, &network.value)?;
		let transition = environment.step(&action)?;
		rollout.append(&RolloutTransition::new(
			transition.observation().clone(),
			action,
			transition.reward().clone(),
			network.value.clone(),
			network.value,
			selected.log_probability,
			transition.terminated().clone(),
			transition.truncated().clone(),
		))?;
		environment.reset_completed()?;
	}
	Ok(())
}

fn summarize(
	horizon: usize,
	environments: usize,
	reward: &[f32],
	terminated: &[u8],
	truncated: &[u8],
) -> Result<PolicyEvaluationMetrics> {
	let transitions = horizon
		.checked_mul(environments)
		.ok_or_else(|| Error::resource_exhausted("evaluation transition count overflows"))?;
	if reward.len() != transitions
		|| terminated.len() != transitions
		|| truncated.len() != transitions
	{
		return Err(Error::failed_precondition(
			"evaluation rollout readback length is inconsistent",
		));
	}
	let mut episode_return = vec![0.0_f32; environments];
	let mut episode_length = vec![0_u64; environments];
	let mut sum = 0.0_f64;
	let mut minimum = f32::INFINITY;
	let mut maximum = f32::NEG_INFINITY;
	let mut completed = 0_u64;
	let mut terminated_episodes = 0_u64;
	let mut truncated_episodes = 0_u64;
	let mut length_sum = 0_u64;
	let mut maximum_length = 0_u64;
	for step in 0..horizon {
		for (lane, lane_return) in episode_return.iter_mut().enumerate() {
			let index = step * environments + lane;
			*lane_return += reward[index];
			episode_length[lane] += 1;
			if terminated[index] != 0 || truncated[index] != 0 {
				sum += f64::from(*lane_return);
				minimum = minimum.min(*lane_return);
				maximum = maximum.max(*lane_return);
				*lane_return = 0.0;
				length_sum = length_sum
					.checked_add(episode_length[lane])
					.ok_or_else(|| Error::resource_exhausted("episode length sum exhausted"))?;
				maximum_length = maximum_length.max(episode_length[lane]);
				episode_length[lane] = 0;
				if terminated[index] != 0 {
					terminated_episodes += 1;
				}
				if truncated[index] != 0 {
					truncated_episodes += 1;
				}
				completed = completed
					.checked_add(1)
					.ok_or_else(|| Error::resource_exhausted("completed episode count exhausted"))?;
			}
		}
	}
	Ok(PolicyEvaluationMetrics {
		environment_steps: u64::try_from(horizon)
			.map_err(|_| Error::resource_exhausted("evaluation horizon exceeds u64"))?,
		transitions: u64::try_from(transitions)
			.map_err(|_| Error::resource_exhausted("evaluation transitions exceed u64"))?,
		completed_episodes: completed,
		mean_completed_return: if completed == 0 {
			0.0
		} else {
			(sum / completed as f64) as f32
		},
		minimum_completed_return: if completed == 0 { 0.0 } else { minimum },
		maximum_completed_return: if completed == 0 { 0.0 } else { maximum },
		terminated_episodes,
		truncated_episodes,
		mean_completed_length: if completed == 0 {
			0.0
		} else {
			(length_sum as f64 / completed as f64) as f32
		},
		maximum_completed_length: if completed == 0 { 0 } else { maximum_length },
	})
}
