use oa::ml::{
	CategoricalActorCritic, CategoricalActorCriticConfig, EnvironmentSpace, EnvironmentSpaceKind,
	EnvironmentSpec, EnvironmentTransition, RolloutBuffer, RolloutCollector, RolloutCollectorConfig,
	RolloutConfig,
	environment::{Environment, EnvironmentExecution},
	evaluation::{PolicyEvaluationConfig, evaluate_categorical},
};

test_vk!(
	environment_timed_submission_preserves_exact_pending_and_rollback,
	runtime,
	{
		let mut environment = TestEnvironment::new(&runtime, 2)?;
		runtime.checkpoint()?.wait()?;
		assert!(environment.submit_timed().is_err());
		for seed in [1, 2] {
			environment.reset(seed)?;
			let event = environment.submit_timed()?;
			assert!(environment.execution().has_pending_event());
			assert!(environment.begin().is_err());
			assert!(environment.cancel().is_err());
			assert!(!event.device_duration()?.is_zero());
			// Reading timestamps doesn't consume the environment's exact wait contract.
			assert!(environment.execution().has_pending_event());
			let foreign = runtime.checkpoint()?;
			assert!(environment.wait(&foreign).is_err());
			environment.wait(&event)?;
			assert!(environment.wait(&event).is_err());
		}
		let committed = environment.observation().read_f32()?;
		environment.reset(100)?;
		environment.cancel()?;
		assert_eq!(environment.observation().read_f32()?, committed);
		environment.begin()?; // Empty transaction fails before submission, rolling back.
		assert!(environment.submit_timed().is_err());
		assert_eq!(environment.observation().read_f32()?, committed);
		environment.reset(4)?;
		let event = environment.submit()?;
		assert!(event.device_duration().is_err());
		environment.wait(&event)?;
		assert_eq!(environment.execution().submission_count(), 3);
		environment.close()?;
		assert!(environment.submit_timed().is_err());
		Ok(())
	}
);

struct TestEnvironment<'runtime> {
	runtime: &'runtime oa::Runtime,
	execution: EnvironmentExecution,
	spec: EnvironmentSpec,
	environments: u32,
	observation: oa::Matrix,
	committed_observation: oa::Matrix,
	reward: oa::Matrix,
	boundary: oa::Matrix,
}

impl<'runtime> TestEnvironment<'runtime> {
	fn new(runtime: &'runtime oa::Runtime, environments: u32) -> oa::Result<Self> {
		let spec = cart_pole_spec()?;
		let observation = oa::Matrix::new_from_f32(
			[environments as usize, 4],
			&vec![0.0; environments as usize * 4],
		)?;
		Ok(Self {
			runtime,
			execution: EnvironmentExecution::new(runtime),
			spec,
			environments,
			committed_observation: observation.clone(),
			observation,
			reward: oa::Matrix::new_from_f32([environments as usize], &vec![1.0; environments as usize])?,
			boundary: oa::Matrix::new_from_slice(
				[environments as usize],
				&vec![0_u8; environments as usize],
			)?,
		})
	}
}

impl Environment for TestEnvironment<'_> {
	fn runtime(&self) -> &oa::Runtime {
		self.runtime
	}

	fn spec(&self) -> &EnvironmentSpec {
		&self.spec
	}

	fn environments(&self) -> u32 {
		self.environments
	}

	fn observation(&self) -> &oa::Matrix {
		&self.observation
	}

	fn execution(&self) -> &EnvironmentExecution {
		&self.execution
	}

	fn execution_mut(&mut self) -> &mut EnvironmentExecution {
		&mut self.execution
	}

	fn record_reset(&mut self, seed: u64) -> oa::Result<()> {
		self.observation = oa::matrix::add_scalar(&self.observation, seed as f32)?;
		Ok(())
	}

	fn record_step(&mut self, _action: &oa::Matrix) -> oa::Result<EnvironmentTransition> {
		let observation = self.observation.clone();
		self.observation = oa::matrix::add_scalar(&self.observation, 1.0)?;
		Ok(EnvironmentTransition::new(
			observation,
			self.observation.clone(),
			self.reward.clone(),
			self.boundary.clone(),
			self.boundary.clone(),
		))
	}

	fn record_reset_completed(&mut self) -> oa::Result<()> {
		self.observation = oa::matrix::add_scalar(&self.observation, 0.0)?;
		Ok(())
	}

	fn commit_recorded_state(&mut self) {
		self.committed_observation = self.observation.clone();
	}

	fn rollback_recorded_state(&mut self) {
		self.observation = self.committed_observation.clone();
	}
}

fn cart_pole_spec() -> oa::Result<EnvironmentSpec> {
	EnvironmentSpec::new(
		EnvironmentSpace::continuous(
			"observation",
			[4],
			oa::DType::F32,
			f64::NEG_INFINITY,
			f64::INFINITY,
		)?,
		EnvironmentSpace::discrete("action", 2, oa::DType::I32)?,
		EnvironmentSpace::continuous(
			"reward",
			[],
			oa::DType::F32,
			f64::NEG_INFINITY,
			f64::INFINITY,
		)?,
		EnvironmentSpace::binary("terminated", [])?,
		EnvironmentSpace::binary("truncated", [])?,
	)
}

test_vk!(
	driven_categorical_ppo_completes_budget_with_independent_evaluation,
	runtime,
	{
		use oa::ml::training::{PpoDriverConfig, PpoTrainer, PpoTrainerConfig, drive_categorical_ppo};
		use oa::ml::{Adam, Module};

		let model = CategoricalActorCritic::new(CategoricalActorCriticConfig {
			observation_size: 4,
			action_count: 2,
			hidden_size: 8,
			seed: 17,
		})?;
		let mut optimizer = Adam::new(model.all_parameters()?, 1.0e-3)?;
		let mut trainer = PpoTrainer::new(
			&runtime,
			&model,
			&mut optimizer,
			PpoTrainerConfig {
				rollouts: 3,
				horizon: 4,
				environments: 2,
				update_epochs: 1,
				observation_shape: vec![4],
				seed: 123,
				..PpoTrainerConfig::default()
			},
		)?;
		let mut environment = TestEnvironment::new(&runtime, 2)?;
		let report = drive_categorical_ppo(
			&mut trainer,
			&model,
			&mut environment,
			|| TestEnvironment::new(&runtime, 2),
			&PpoDriverConfig {
				evaluation_interval: 2,
				evaluation_horizon: 8,
				training_seed: 7,
				evaluation_seed: 99,
			},
		)?;
		assert_eq!(report.rollouts_completed, 3);
		assert_eq!(report.transitions_collected, 3 * 4 * 2);
		// Cadence evaluation after rollout 2 plus the final one after rollout 3.
		assert_eq!(report.evaluations.len(), 2);
		assert_eq!(report.evaluations[0].after_rollout, 2);
		assert_eq!(report.evaluations[1].after_rollout, 3);
		for record in &report.evaluations {
			assert!(record.metrics.transitions > 0);
		}
		assert!(report.training_seconds > 0.0);
		// Algorithm signals from the eager update path: finite, KL
		// non-negative (K3 estimator), clip fraction inside [0, 1].
		let metrics = trainer.metrics();
		assert!(metrics.approx_kl.is_finite() && metrics.approx_kl >= 0.0);
		assert!(metrics.clip_fraction.is_finite());
		assert!((0.0..=1.0).contains(&metrics.clip_fraction));
		environment.close()?;
		Ok(())
	}
);

#[test]
fn environment_spaces_preserve_donor_shape_and_dtype_contracts() -> oa::Result<()> {
	let observation = EnvironmentSpace::continuous("observation", [4], oa::DType::F32, -10.0, 10.0)?;
	assert_eq!(observation.kind(), EnvironmentSpaceKind::Box);
	assert_eq!(observation.name(), "observation");
	assert_eq!(observation.shape(), [4]);
	assert_eq!(observation.elements_per_environment(), 4);
	assert_eq!(observation.batched_shape(8)?, [8, 4]);
	let action = EnvironmentSpace::discrete("action", 3, oa::DType::U32)?;
	assert_eq!(action.kind(), EnvironmentSpaceKind::Discrete);
	assert!(action.shape().is_empty());
	assert_eq!(action.minimum(), 0.0);
	assert_eq!(action.maximum(), 2.0);
	assert_eq!(action.cardinality(), 3);
	let terminated = EnvironmentSpace::binary("terminated", [])?;
	assert_eq!(terminated.dtype(), oa::DType::U8);
	assert_eq!(terminated.batched_shape(8)?, [8]);

	for invalid in [
		EnvironmentSpace::continuous("", [4], oa::DType::F32, -1.0, 1.0),
		EnvironmentSpace::continuous("box", [0], oa::DType::F32, -1.0, 1.0),
		EnvironmentSpace::continuous("box", [4], oa::DType::I32, -1.0, 1.0),
		EnvironmentSpace::continuous("box", [4], oa::DType::F32, f64::NAN, 1.0),
		EnvironmentSpace::continuous("box", [4], oa::DType::F32, 2.0, 1.0),
		EnvironmentSpace::discrete("action", 0, oa::DType::I32),
		EnvironmentSpace::discrete("action", 2, oa::DType::F32),
	] {
		assert_eq!(
			invalid
				.expect_err("invalid environment space was accepted")
				.kind(),
			oa::ErrorKind::InvalidArgument
		);
	}
	assert_eq!(
		observation
			.batched_shape(0)
			.expect_err("zero environment count was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	let shaped_reward = EnvironmentSpace::continuous(
		"reward",
		[1],
		oa::DType::F32,
		f64::NEG_INFINITY,
		f64::INFINITY,
	)?;
	assert_eq!(
		EnvironmentSpec::new(
			observation,
			action,
			shaped_reward,
			terminated.clone(),
			terminated,
		)
		.expect_err("vector reward was accepted")
		.kind(),
		oa::ErrorKind::InvalidArgument
	);
	Ok(())
}

test_vk!(
	environment_spec_validates_complete_batched_transition,
	runtime,
	{
		let spec = cart_pole_spec()?;
		let observation = oa::Matrix::new_from_f32([3, 4], &[0.0; 12])?;
		let next_observation = oa::Matrix::new_from_f32([3, 4], &[0.1; 12])?;
		let action = oa::Matrix::new_from_slice([3], &[0_i32, 1, 0])?;
		let reward = oa::Matrix::new_from_f32([3], &[1.0; 3])?;
		let terminated = oa::Matrix::new_from_slice([3], &[0_u8, 1, 0])?;
		let truncated = oa::Matrix::new_from_slice([3], &[0_u8, 0, 1])?;
		let transition = EnvironmentTransition::new(
			observation.clone(),
			next_observation,
			reward,
			terminated,
			truncated,
		);
		spec.validate_reset(&observation, 3)?;
		spec.validate_action(&action, 3)?;
		spec.validate_transition(&action, &transition, 3)?;
		assert_eq!(transition.observation().shape(), [3, 4]);
		assert_eq!(transition.next_observation().shape(), [3, 4]);
		assert_eq!(transition.reward().shape(), [3]);
		assert_eq!(transition.terminated().read::<u8>()?, [0, 1, 0]);
		assert_eq!(transition.truncated().read::<u8>()?, [0, 0, 1]);

		let wrong_action = oa::Matrix::new_from_slice([3], &[0_u32, 1, 0])?;
		assert_eq!(
			spec
				.validate_action(&wrong_action, 3)
				.expect_err("wrong action dtype was accepted")
				.kind(),
			oa::ErrorKind::InvalidArgument
		);
		let wrong_observation = oa::Matrix::new_from_f32([2, 4], &[0.0; 8])?;
		assert_eq!(
			spec
				.validate_reset(&wrong_observation, 3)
				.expect_err("wrong observation batch was accepted")
				.kind(),
			oa::ErrorKind::InvalidArgument
		);
		Ok(())
	}
);

test_vk!(environment_transforms_match_donor_values, runtime, {
	let observation = oa::Matrix::new_from_f32([2, 2], &[1.0, 4.0, 5.0, -8.0])?;
	let mean = oa::Matrix::new_from_f32([2], &[1.0, 0.0])?;
	let stddev = oa::Matrix::new_from_f32([2], &[2.0, 2.0])?;
	let normalized =
		oa::ml::environment::normalize_observation(&observation, &mean, &stddev, 1.0e-6, 3.0)?;
	let action = oa::Matrix::new_from_f32([3], &[-2.0, 0.0, 2.0])?;
	let scaled = oa::ml::environment::scale_action(&action, -1.0, 1.0, 0.0, 10.0, true)?;
	let reward = oa::Matrix::new_from_f32([3], &[-3.0, 0.25, 4.0])?;
	let clipped = oa::ml::environment::clip_reward(&reward, -1.0, 1.0)?;
	for (actual, expected) in normalized
		.read_f32()?
		.into_iter()
		.zip([0.0, 2.0, 2.0, -3.0])
	{
		assert!((actual - expected).abs() < 1.0e-5, "{actual} != {expected}");
	}
	assert_eq!(scaled.read_f32()?, [0.0, 5.0, 10.0]);
	assert_eq!(clipped.read_f32()?, [-1.0, 0.25, 1.0]);
	Ok(())
});

test_vk!(environment_transforms_reject_invalid_policy, runtime, {
	let value = oa::Matrix::new_from_f32([2], &[0.0, 1.0])?;
	assert!(oa::ml::environment::normalize_observation(&value, &value, &value, 0.0, 1.0).is_err());
	assert!(oa::ml::environment::scale_action(&value, 1.0, 1.0, 0.0, 1.0, true).is_err());
	assert!(oa::ml::environment::clip_reward(&value, 1.0, -1.0).is_err());
	Ok(())
});

test_vk!(
	environment_execution_owns_exact_transaction_lifecycle,
	runtime,
	{
		let mut environment = TestEnvironment::new(&runtime, 2)?;
		assert!(environment.execution().is_open());
		assert_eq!(environment.execution().submission_count(), 0);
		environment.reset(7)?;
		assert!(environment.execution().has_active_recording());
		let action = oa::Matrix::new_from_slice([2], &[0_i32, 1])?;
		let transition = environment.step(&action)?;
		assert_eq!(transition.next_observation().shape(), [2, 4]);
		environment.reset_completed()?;
		let event = environment.submit()?;
		assert!(environment.execution().has_pending_event());
		assert_eq!(environment.execution().submission_count(), 1);
		assert!(environment.begin().is_err());
		environment.wait(&event)?;
		assert!(!environment.execution().has_pending_event());
		assert_eq!(environment.observation().read_f32()?, vec![8.0; 8]);

		environment.reset(3)?;
		assert!(environment.execution().has_active_recording());
		environment.cancel()?;
		assert!(!environment.execution().has_active_recording());
		assert_eq!(environment.observation().read_f32()?, vec![8.0; 8]);
		environment.close()?;
		environment.close()?;
		assert!(!environment.execution().is_open());
		assert!(environment.begin().is_err());
		Ok(())
	}
);

test_vk!(
	rollout_collector_submits_one_complete_environment_transaction,
	runtime,
	{
		let mut environment = TestEnvironment::new(&runtime, 2)?;
		let model = CategoricalActorCritic::new(CategoricalActorCriticConfig {
			observation_size: 4,
			action_count: 2,
			hidden_size: 8,
			seed: 19,
		})?;
		let mut rollout = RolloutBuffer::new(
			&runtime,
			RolloutConfig {
				time: 2,
				environments: 2,
				observation_shape: vec![4],
			},
		)?;
		let (event, metrics) = {
			let mut collector = RolloutCollector::new(
				&mut environment,
				&model,
				RolloutCollectorConfig {
					horizon: 2,
					seed: 5,
					..RolloutCollectorConfig::default()
				},
			)?;
			let event = collector.collect(&mut rollout)?;
			(event, collector.metrics())
		};
		assert_eq!(metrics.collections, 1);
		assert_eq!(metrics.environment_steps, 2);
		assert_eq!(metrics.transitions, 4);
		assert!(environment.execution().has_pending_event());
		environment.wait(&event)?;
		assert_eq!(rollout.batch().reward().read_f32()?, [1.0; 4]);
		assert_eq!(
			rollout.batch().observation().read_f32()?,
			[vec![5.0; 8], vec![6.0; 8]].concat()
		);
		assert_eq!(environment.observation().read_f32()?, vec![7.0; 8]);
		assert!(rollout.is_finalized());
		environment.close()?;
		Ok(())
	}
);

test_vk!(
	policy_evaluator_uses_one_exact_environment_completion,
	runtime,
	{
		let mut environment = TestEnvironment::new(&runtime, 2)?;
		let model = CategoricalActorCritic::new(CategoricalActorCriticConfig {
			observation_size: 4,
			action_count: 2,
			hidden_size: 8,
			seed: 23,
		})?;
		let metrics = evaluate_categorical(
			&mut environment,
			&model,
			PolicyEvaluationConfig {
				horizon: 2,
				seed: 7,
			},
		)?;
		assert_eq!(metrics.environment_steps, 2);
		assert_eq!(metrics.transitions, 4);
		assert_eq!(metrics.completed_episodes, 0);
		assert_eq!(metrics.mean_completed_return, 0.0);
		assert_eq!(environment.execution().submission_count(), 1);
		assert!(!environment.execution().has_pending_event());
		environment.close()?;
		Ok(())
	}
);

/// Scripted vector environment with staggered lane termination/truncation.
///
/// Lane counters increment one per step. Lane 0 terminates four steps from
/// the end and lane 1 truncates on the following step.
/// `reset_completed` zeroes only the lanes whose boundary fired at
/// the step just recorded, and the step transition's next observation is
/// always the pre-reset state — the contract truncation bootstrap relies on.
struct ScriptedBoundaryEnvironment<'runtime> {
	runtime: &'runtime oa::Runtime,
	execution: EnvironmentExecution,
	spec: EnvironmentSpec,
	observation: oa::Matrix,
	committed_observation: oa::Matrix,
	reward: oa::Matrix,
	terminated: Vec<oa::Matrix>,
	truncated: Vec<oa::Matrix>,
	keep: Vec<oa::Matrix>,
	step: core::cell::Cell<usize>,
}

impl<'runtime> ScriptedBoundaryEnvironment<'runtime> {
	fn new(runtime: &'runtime oa::Runtime, horizon: usize) -> oa::Result<Self> {
		let spec = EnvironmentSpec::new(
			EnvironmentSpace::continuous("observation", [1], oa::DType::F32, -1.0e6, 1.0e6)?,
			EnvironmentSpace::discrete("action", 2, oa::DType::I32)?,
			EnvironmentSpace::continuous("reward", [], oa::DType::F32, -1.0e6, 1.0e6)?,
			EnvironmentSpace::binary("terminated", [])?,
			EnvironmentSpace::binary("truncated", [])?,
		)?;
		let mut terminated = Vec::new();
		let mut truncated = Vec::new();
		let mut keep = Vec::new();
		for time in 0..horizon {
			let term = [u8::from(time == horizon - 4), 0];
			let trunc = [0, u8::from(time == horizon - 3)];
			terminated.push(oa::Matrix::new_from_slice([2], &term)?);
			truncated.push(oa::Matrix::new_from_slice([2], &trunc)?);
			keep.push(oa::Matrix::new_from_f32(
				[2],
				&[
					if term[0] == 1 || trunc[0] == 1 {
						0.0
					} else {
						1.0
					},
					if term[1] == 1 || trunc[1] == 1 {
						0.0
					} else {
						1.0
					},
				],
			)?);
		}
		let observation = oa::Matrix::new_from_f32([2, 1], &[0.0, 0.0])?;
		Ok(Self {
			runtime,
			execution: EnvironmentExecution::new(runtime),
			spec,
			committed_observation: observation.clone(),
			observation,
			reward: oa::Matrix::new_from_f32([2], &[1.0, 1.0])?,
			terminated,
			truncated,
			keep,
			step: core::cell::Cell::new(0),
		})
	}
}

impl Environment for ScriptedBoundaryEnvironment<'_> {
	fn runtime(&self) -> &oa::Runtime {
		self.runtime
	}

	fn spec(&self) -> &EnvironmentSpec {
		&self.spec
	}

	fn environments(&self) -> u32 {
		2
	}

	fn observation(&self) -> &oa::Matrix {
		&self.observation
	}

	fn execution(&self) -> &EnvironmentExecution {
		&self.execution
	}

	fn execution_mut(&mut self) -> &mut EnvironmentExecution {
		&mut self.execution
	}

	fn record_reset(&mut self, _seed: u64) -> oa::Result<()> {
		self.observation = oa::matrix::scale(&self.observation, 0.0)?;
		self.step.set(0);
		Ok(())
	}

	fn record_step(&mut self, _action: &oa::Matrix) -> oa::Result<EnvironmentTransition> {
		let time = self.step.get();
		let observation = self.observation.clone();
		self.observation = oa::matrix::add_scalar(&self.observation, 1.0)?;
		Ok(EnvironmentTransition::new(
			observation,
			self.observation.clone(),
			self.reward.clone(),
			self.terminated[time].clone(),
			self.truncated[time].clone(),
		))
	}

	fn record_reset_completed(&mut self) -> oa::Result<()> {
		let time = self.step.get();
		let lanes = self.keep[time].clone();
		let flat = oa::matrix::reshape(&self.observation, [2])?;
		self.observation = oa::matrix::reshape(&oa::matrix::mul(&flat, &lanes)?, [2, 1])?;
		self.step.set(time + 1);
		Ok(())
	}

	fn commit_recorded_state(&mut self) {
		self.committed_observation = self.observation.clone();
	}

	fn rollback_recorded_state(&mut self) {
		self.observation = self.committed_observation.clone();
	}
}

test_vk!(
	scripted_boundary_environment_exposes_prereset_truncation_observation,
	runtime,
	{
		let mut environment = ScriptedBoundaryEnvironment::new(&runtime, 6)?;
		environment.reset(7)?;
		let mut transitions = Vec::new();
		for _ in 0..4 {
			environment.begin()?;
			let action = oa::Matrix::new_from_slice([2], &[0_i32, 0])?;
			let transition = environment.step(&action)?;
			transitions.push((
				transition.terminated().clone(),
				transition.truncated().clone(),
				transition.next_observation().clone(),
			));
			environment.reset_completed()?;
			let event = environment.submit()?;
			environment.wait(&event)?;
		}
		// Reads happen only after the owning transactions close.
		assert_eq!(transitions[2].0.read::<u8>()?, vec![1, 0]);
		// The terminated lane's next observation is the pre-reset final state
		// 3.0, never the reset zero.
		assert_eq!(transitions[2].2.read_f32()?, vec![3.0, 3.0]);
		assert_eq!(transitions[3].1.read::<u8>()?, vec![0, 1]);
		// Lane 0 restarted at zero after its termination, so it reads 1.0
		// here; the truncated lane exposes its pre-reset final observation
		// 4.0 — the value truncation bootstrap must use.
		assert_eq!(transitions[3].2.read_f32()?, vec![1.0, 4.0]);
		// After the truncation reset: lane 0 is one step into its second
		// episode, lane 1 has just been reset to zero for its next episode.
		assert_eq!(environment.observation().read_f32()?, vec![1.0, 0.0]);
		environment.close()?;
		Ok(())
	}
);

test_vk!(
	collector_records_staggered_boundaries_matching_the_episode_script,
	runtime,
	{
		let mut environment = ScriptedBoundaryEnvironment::new(&runtime, 6)?;
		let model = CategoricalActorCritic::new(CategoricalActorCriticConfig {
			observation_size: 1,
			action_count: 2,
			hidden_size: 8,
			seed: 19,
		})?;
		let mut rollout = RolloutBuffer::new(
			&runtime,
			RolloutConfig {
				time: 6,
				environments: 2,
				observation_shape: vec![1],
			},
		)?;
		let event = {
			let mut collector = RolloutCollector::new(
				&mut environment,
				&model,
				RolloutCollectorConfig {
					horizon: 6,
					seed: 5,
					..RolloutCollectorConfig::default()
				},
			)?;
			collector.collect(&mut rollout)?
		};
		environment.wait(&event)?;

		// Time-major [6, 2] boundary flags match the script exactly: lane 0
		// terminates at t=2, lane 1 truncates at t=3, nothing else fires.
		let mut expected_terminated = vec![0_u8; 12];
		expected_terminated[2 * 2] = 1;
		let mut expected_truncated = vec![0_u8; 12];
		expected_truncated[3 * 2 + 1] = 1;
		assert_eq!(
			rollout.batch().terminated().read::<u8>()?,
			expected_terminated
		);
		assert_eq!(
			rollout.batch().truncated().read::<u8>()?,
			expected_truncated
		);

		// Observation sequences prove the reset ordering end-to-end: lane 0
		// counts 0,1,2 then restarts 0,1,2 after termination; lane 1 counts
		// 0,1,2,3 then restarts 0,1 after truncation.
		let lane0 = [0.0_f32, 1.0, 2.0, 0.0, 1.0, 2.0];
		let lane1 = [0.0_f32, 1.0, 2.0, 3.0, 0.0, 1.0];
		let observations = rollout.batch().observation().read_f32()?;
		for time in 0..6 {
			assert_eq!(observations[time * 2], lane0[time], "lane 0 at t={time}");
			assert_eq!(
				observations[time * 2 + 1],
				lane1[time],
				"lane 1 at t={time}"
			);
		}
		assert!(rollout.is_finalized());
		assert_eq!(rollout.batch().advantage().shape(), &[6, 2]);
		assert_eq!(rollout.batch().returns().shape(), &[6, 2]);
		environment.close()?;
		Ok(())
	}
);

test_vk!(
	evaluation_reports_termination_truncation_and_length_surfaces,
	runtime,
	{
		let mut environment = ScriptedBoundaryEnvironment::new(&runtime, 35)?;
		let model = CategoricalActorCritic::new(CategoricalActorCriticConfig {
			observation_size: 1,
			action_count: 2,
			hidden_size: 8,
			seed: 19,
		})?;
		let metrics = evaluate_categorical(
			&mut environment,
			&model,
			PolicyEvaluationConfig {
				horizon: 35,
				seed: 5,
			},
		)?;
		// Lane 0 ends in the first recording and lane 1 crosses the
		// submission boundary before truncating in the second recording.
		assert_eq!(metrics.environment_steps, 35);
		assert_eq!(metrics.transitions, 70);
		assert_eq!(environment.execution().submission_count(), 2);
		assert_eq!(metrics.completed_episodes, 2);
		assert_eq!(metrics.terminated_episodes, 1);
		assert_eq!(metrics.truncated_episodes, 1);
		assert!((metrics.mean_completed_return - 32.5).abs() < 1.0e-6);
		assert!((metrics.mean_completed_length - 32.5).abs() < 1.0e-6);
		assert_eq!(metrics.maximum_completed_length, 33);
		environment.close()?;
		Ok(())
	}
);
