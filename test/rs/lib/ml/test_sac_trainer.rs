use oa::ml::{
	Module, ReplayBuffer, ReplayConfig, ReplayTransition, Sgd,
	training::{SacTrainer, SacTrainerConfig},
};

fn linear(
	_runtime: &oa::Runtime,
	input: usize,
	output: usize,
	weights: &[f32],
) -> oa::Result<oa::ml::nn::Linear> {
	oa::ml::nn::Linear::new_from_matrices(
		oa::Matrix::new_from_f32([output, input], weights)?,
		oa::Matrix::new_from_f32([output], &vec![0.0; output])?,
	)
}

test_vk!(sac_trainer_runs_donor_actor_twin_critic_update, runtime, {
	let replay = ReplayBuffer::new(
		&runtime,
		ReplayConfig {
			capacity: 8,
			observation_shape: vec![2],
			action_shape: vec![1],
			action_dtype: oa::DType::F32,
		},
	)?;
	replay.append(&ReplayTransition::new(
		oa::Matrix::new_from_f32([4, 2], &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])?,
		oa::Matrix::new_from_f32([4, 1], &[-0.5, 0.25, 0.75, -0.25])?,
		oa::Matrix::new_from_f32([4, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0])?,
		oa::Matrix::new_from_f32([4], &[0.0, 1.0, 1.0, 0.0])?,
		oa::Matrix::new_from_slice([4], &[0_u8, 0, 1, 0])?,
		oa::Matrix::new_from_slice([4], &[0_u8, 0, 0, 1])?,
	))?;

	let actor = linear(&runtime, 2, 2, &[0.1, -0.2, 0.05, 0.1])?;
	let critic1 = linear(&runtime, 3, 1, &[0.2, -0.1, 0.3])?;
	let critic2 = linear(&runtime, 3, 1, &[-0.1, 0.25, 0.15])?;
	let target_critic1 = linear(&runtime, 3, 1, &[9.0; 3])?;
	let target_critic2 = linear(&runtime, 3, 1, &[8.0; 3])?;
	let critic1_weight = critic1.weight();
	let critic2_weight = critic2.weight();
	let target1_weight = target_critic1.weight();
	let target2_weight = target_critic2.weight();
	let mut actor_optimizer = Sgd::new(actor.all_parameters()?, 1.0e-3, 0.0, 0.0)?;
	let mut critic_parameters = critic1.all_parameters()?;
	critic_parameters.extend(critic2.all_parameters()?);
	let mut critic_optimizer = Sgd::new(critic_parameters, 1.0e-3, 0.0, 0.0)?;

	let mut trainer = SacTrainer::new(
		&runtime,
		&actor,
		&critic1,
		&critic2,
		&target_critic1,
		&target_critic2,
		&mut actor_optimizer,
		&mut critic_optimizer,
		&replay,
		SacTrainerConfig {
			updates: 3,
			batch_size: 4,
			action_dimensions: 1,
			target_update_interval: 1,
			observation_shape: vec![2],
			action_minimum: -1.0,
			action_maximum: 1.0,
			seed: 123,
			loss: oa::ml::loss::SacLossConfig::default(),
		},
	)?;
	assert_eq!(
		target1_weight.data().read_f32()?,
		critic1_weight.data().read_f32()?
	);
	assert_eq!(
		target2_weight.data().read_f32()?,
		critic2_weight.data().read_f32()?
	);
	assert!(!target1_weight.requires_grad());
	assert!(!target2_weight.requires_grad());

	for step in 0..3 {
		let result = trainer.update()?;
		eprintln!("update {step}: {result}");
		assert!(result, "update {step} returned false");
	}
	assert!(trainer.is_done());
	assert!(!trainer.update()?);
	let metrics = trainer.metrics();
	assert_eq!(metrics.update, 3);
	assert!(metrics.actor_loss.is_finite());
	assert!(metrics.critic_loss.is_finite());
	assert_eq!(
		target1_weight.data().read_f32()?,
		critic1_weight.data().read_f32()?
	);
	assert_eq!(
		target2_weight.data().read_f32()?,
		critic2_weight.data().read_f32()?
	);
	let (critic_summary, actor_summary) = trainer.finish()?;
	assert_eq!(critic_summary.step_count(), 3);
	assert_eq!(actor_summary.step_count(), 3);
	assert_eq!(actor_optimizer.step_count(), 3);
	assert_eq!(critic_optimizer.step_count(), 3);
	Ok(())
});

test_vk!(sac_trainer_rejects_categorical_replay, runtime, {
	let replay = ReplayBuffer::new(
		&runtime,
		ReplayConfig {
			capacity: 4,
			observation_shape: vec![2],
			action_shape: vec![],
			action_dtype: oa::DType::I32,
		},
	)?;
	let actor = linear(&runtime, 2, 2, &[0.0; 4])?;
	let critic1 = linear(&runtime, 3, 1, &[0.0; 3])?;
	let critic2 = linear(&runtime, 3, 1, &[0.0; 3])?;
	let target1 = linear(&runtime, 3, 1, &[0.0; 3])?;
	let target2 = linear(&runtime, 3, 1, &[0.0; 3])?;
	let mut actor_optimizer = Sgd::new(actor.all_parameters()?, 1.0e-3, 0.0, 0.0)?;
	let mut critic_parameters = critic1.all_parameters()?;
	critic_parameters.extend(critic2.all_parameters()?);
	let mut critic_optimizer = Sgd::new(critic_parameters, 1.0e-3, 0.0, 0.0)?;
	let error = match SacTrainer::new(
		&runtime,
		&actor,
		&critic1,
		&critic2,
		&target1,
		&target2,
		&mut actor_optimizer,
		&mut critic_optimizer,
		&replay,
		SacTrainerConfig {
			updates: 1,
			batch_size: 1,
			action_dimensions: 1,
			target_update_interval: 1,
			observation_shape: vec![2],
			action_minimum: -1.0,
			action_maximum: 1.0,
			seed: 0,
			loss: oa::ml::loss::SacLossConfig::default(),
		},
	) {
		Ok(_) => panic!("categorical replay was accepted by SAC"),
		Err(error) => error,
	};
	assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);
	Ok(())
});

struct TwinCritics {
	critic1: oa::ml::nn::Linear,
	critic2: oa::ml::nn::Linear,
	registry: oa::ml::ModuleRegistry,
}

impl TwinCritics {
	fn new(critic1: oa::ml::nn::Linear, critic2: oa::ml::nn::Linear) -> oa::Result<Self> {
		let mut registry = oa::ml::ModuleRegistry::new();
		for entry in critic1.all_named_parameters()? {
			registry.register_parameter(format!("c1_{}", entry.path()), entry.parameter())?;
		}
		for entry in critic2.all_named_parameters()? {
			registry.register_parameter(format!("c2_{}", entry.path()), entry.parameter())?;
		}
		Ok(Self {
			critic1,
			critic2,
			registry,
		})
	}
}

impl Module for TwinCritics {
	fn forward(&self, _input: &oa::Matrix) -> oa::Result<oa::Matrix> {
		Err(oa::Error::invalid_argument(
			"TwinCritics is a checkpoint container",
		))
	}

	fn registry(&self) -> &oa::ml::ModuleRegistry {
		&self.registry
	}
}

fn sac_linear_on(
	runtime: &oa::Runtime,
	input: usize,
	output: usize,
	weights: &[f32],
	bias: &[f32],
) -> oa::Result<oa::ml::nn::Linear> {
	oa::ml::nn::Linear::new_from_matrices(
		oa::Matrix::new_from_f32_on(runtime, [output, input], weights)?,
		oa::Matrix::new_from_f32_on(runtime, [output], bias)?,
	)
}

fn sac_batch_on(
	runtime: &oa::Runtime,
	obs: &[f32],
	act: &[f32],
	next_obs: &[f32],
	rew: &[f32],
	term: &[u8],
	trunc: &[u8],
) -> oa::Result<ReplayTransition> {
	let n = rew.len();
	Ok(ReplayTransition::new(
		oa::Matrix::new_from_f32_on(runtime, [n, 2], obs)?,
		oa::Matrix::new_from_f32_on(runtime, [n, 1], act)?,
		oa::Matrix::new_from_f32_on(runtime, [n, 2], next_obs)?,
		oa::Matrix::new_from_f32_on(runtime, [n], rew)?,
		oa::Matrix::new_from_slice_on(runtime, [n], term)?,
		oa::Matrix::new_from_slice_on(runtime, [n], trunc)?,
	))
}

test_vk!(
	sac_fresh_owner_exact_resume_matches_uninterrupted_bitwise,
	runtime,
	{
		let dir = std::env::temp_dir().join(format!(
			"oa_sac_resume_{}_{}",
			std::process::id(),
			std::time::SystemTime::now()
				.duration_since(std::time::UNIX_EPOCH)
				.expect("clock")
				.as_nanos()
		));
		std::fs::create_dir_all(&dir).expect("create temp dir");

		let replay_cfg = ReplayConfig {
			capacity: 6,
			observation_shape: vec![2],
			action_shape: vec![1],
			action_dtype: oa::DType::F32,
		};
		let trainer_cfg = SacTrainerConfig {
			updates: 6,
			batch_size: 4,
			action_dimensions: 1,
			target_update_interval: 4,
			observation_shape: vec![2],
			action_minimum: -1.0,
			action_maximum: 1.0,
			seed: 123,
			loss: oa::ml::loss::SacLossConfig::default(),
		};
		let actor_w = [0.1, -0.2, 0.05, 0.1];
		let actor_b = [0.02, -0.03];
		let c1_w = [0.2, -0.1, 0.3];
		let c1_b = [0.01];
		let c2_w = [-0.1, 0.25, 0.15];
		let c2_b = [-0.02];

		let fill_initial = |replay: &ReplayBuffer| -> oa::Result<()> {
			replay.append(&sac_batch_on(
				&runtime,
				&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
				&[-0.5, 0.25, 0.75, -0.25],
				&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
				&[0.0, 1.0, 1.0, 0.0],
				&[0, 0, 1, 0],
				&[0, 0, 0, 1],
			)?)?;
			// Wrap past capacity=6 => len=6, cursor=2.
			replay.append(&sac_batch_on(
				&runtime,
				&[0.4, -0.3, -0.6, 0.2, 0.8, 0.1, -0.5, -0.7],
				&[0.15, -0.65, 0.45, -0.35],
				&[-0.3, 0.4, 0.2, -0.6, 0.1, 0.8, -0.7, -0.5],
				&[0.5, -0.4, 1.1, 0.2],
				&[0, 1, 0, 0],
				&[0, 0, 1, 0],
			)?)?;
			Ok(())
		};
		let mid_transitions = || {
			sac_batch_on(
				&runtime,
				&[0.7, -0.8, -0.2, 0.6],
				&[0.8, -0.9],
				&[-0.8, 0.7, 0.6, -0.2],
				&[1.5, -0.75],
				&[1, 0],
				&[0, 1],
			)
		};

		// Arm A: uninterrupted 6 updates (target sync fires at update 4).
		let replay_a = ReplayBuffer::new(&runtime, replay_cfg.clone())?;
		fill_initial(&replay_a)?;
		let actor_a = sac_linear_on(&runtime, 2, 2, &actor_w, &actor_b)?;
		let twin_a = TwinCritics::new(
			sac_linear_on(&runtime, 3, 1, &c1_w, &c1_b)?,
			sac_linear_on(&runtime, 3, 1, &c2_w, &c2_b)?,
		)?;
		let target1_a = sac_linear_on(&runtime, 3, 1, &[9.0; 3], &[9.0])?;
		let target2_a = sac_linear_on(&runtime, 3, 1, &[8.0; 3], &[8.0])?;
		let mut aopt_a = oa::ml::AdamW::new(actor_a.all_parameters()?, 3.0e-3)?;
		let mut copt_a = oa::ml::AdamW::new(twin_a.all_parameters()?, 3.0e-3)?;
		let mut trainer_a = SacTrainer::new(
			&runtime,
			&actor_a,
			&twin_a.critic1,
			&twin_a.critic2,
			&target1_a,
			&target2_a,
			&mut aopt_a,
			&mut copt_a,
			&replay_a,
			trainer_cfg.clone(),
		)?;
		for _ in 0..3 {
			assert!(trainer_a.update()?);
		}
		replay_a.append(&mid_transitions()?)?;
		for _ in 0..3 {
			assert!(trainer_a.update()?);
		}
		assert!(trainer_a.is_done());
		let metrics_a = trainer_a.metrics();
		let _ = trainer_a.finish()?;
		let expected_tensors = vec![
			actor_a.weight().data().read_f32()?,
			actor_a.bias().expect("bias").data().read_f32()?,
			twin_a.critic1.weight().data().read_f32()?,
			twin_a.critic1.bias().expect("bias").data().read_f32()?,
			twin_a.critic2.weight().data().read_f32()?,
			twin_a.critic2.bias().expect("bias").data().read_f32()?,
			target1_a.weight().data().read_f32()?,
			target1_a.bias().expect("bias").data().read_f32()?,
			target2_a.weight().data().read_f32()?,
			target2_a.bias().expect("bias").data().read_f32()?,
		];

		// Arm B: interrupt at update 3 (off target-sync boundary), persist all 5 networks +
		// both optimizers + wrapped replay + completed_updates, rebuild fresh, resume.
		let actor_ckpt = dir.join("sac_actor.oam");
		let critic_ckpt = dir.join("sac_critics.oam");
		let target1_ckpt = dir.join("sac_target1.oam");
		let target2_ckpt = dir.join("sac_target2.oam");
		let replay_ckpt = dir.join("sac.replay");
		let completed: u64;
		let mid_target1_w: Vec<f32>;
		let mid_target2_w: Vec<f32>;
		{
			let replay_b1 = ReplayBuffer::new(&runtime, replay_cfg.clone())?;
			fill_initial(&replay_b1)?;
			let actor_b1 = sac_linear_on(&runtime, 2, 2, &actor_w, &actor_b)?;
			let twin_b1 = TwinCritics::new(
				sac_linear_on(&runtime, 3, 1, &c1_w, &c1_b)?,
				sac_linear_on(&runtime, 3, 1, &c2_w, &c2_b)?,
			)?;
			let target1_b1 = sac_linear_on(&runtime, 3, 1, &[9.0; 3], &[9.0])?;
			let target2_b1 = sac_linear_on(&runtime, 3, 1, &[8.0; 3], &[8.0])?;
			let mut aopt_b1 = oa::ml::AdamW::new(actor_b1.all_parameters()?, 3.0e-3)?;
			let mut copt_b1 = oa::ml::AdamW::new(twin_b1.all_parameters()?, 3.0e-3)?;
			let mut trainer_b1 = SacTrainer::new(
				&runtime,
				&actor_b1,
				&twin_b1.critic1,
				&twin_b1.critic2,
				&target1_b1,
				&target2_b1,
				&mut aopt_b1,
				&mut copt_b1,
				&replay_b1,
				trainer_cfg.clone(),
			)?;
			for _ in 0..3 {
				assert!(trainer_b1.update()?);
			}
			completed = trainer_b1.completed_updates();
			assert_eq!(completed, 3);
			mid_target1_w = target1_b1.weight().data().read_f32()?;
			mid_target2_w = target2_b1.weight().data().read_f32()?;
			assert_ne!(twin_b1.critic1.weight().data().read_f32()?, mid_target1_w);
			assert_ne!(twin_b1.critic2.weight().data().read_f32()?, mid_target2_w);
			let _ = trainer_b1.finish()?;
			oa::ml::save_checkpoint(&actor_ckpt, &actor_b1, &aopt_b1)?;
			oa::ml::save_checkpoint(&critic_ckpt, &twin_b1, &copt_b1)?;
			oa::ml::save_weights(&target1_ckpt, &target1_b1)?;
			oa::ml::save_weights(&target2_ckpt, &target2_b1)?;
			replay_b1.save(&replay_ckpt)?;
		}

		// Fresh-owner resume.
		let replay_b2 = ReplayBuffer::new(&runtime, replay_cfg)?;
		replay_b2.load_into(&replay_ckpt)?;
		let actor_b2 = sac_linear_on(&runtime, 2, 2, &[99.0; 4], &[99.0; 2])?;
		let twin_b2 = TwinCritics::new(
			sac_linear_on(&runtime, 3, 1, &[77.0; 3], &[77.0])?,
			sac_linear_on(&runtime, 3, 1, &[66.0; 3], &[66.0])?,
		)?;
		let target1_b2 = sac_linear_on(&runtime, 3, 1, &[-55.0; 3], &[-55.0])?;
		let target2_b2 = sac_linear_on(&runtime, 3, 1, &[-44.0; 3], &[-44.0])?;
		let mut aopt_b2 = oa::ml::AdamW::new(actor_b2.all_parameters()?, 3.0e-3)?;
		let mut copt_b2 = oa::ml::AdamW::new(twin_b2.all_parameters()?, 3.0e-3)?;
		oa::ml::load_checkpoint_on(&runtime, &actor_ckpt, &actor_b2, &mut aopt_b2)?;
		oa::ml::load_checkpoint_on(&runtime, &critic_ckpt, &twin_b2, &mut copt_b2)?;
		oa::ml::load_weights_on(&runtime, &target1_ckpt, &target1_b2)?;
		oa::ml::load_weights_on(&runtime, &target2_ckpt, &target2_b2)?;

		let err = match SacTrainer::new_resumed(
			&runtime,
			&actor_b2,
			&twin_b2.critic1,
			&twin_b2.critic2,
			&target1_b2,
			&target2_b2,
			&mut aopt_b2,
			&mut copt_b2,
			&replay_b2,
			trainer_cfg.clone(),
			trainer_cfg.updates + 1,
		) {
			Ok(_) => panic!("completed_updates > updates was accepted"),
			Err(err) => err,
		};
		assert_eq!(err.kind(), oa::ErrorKind::InvalidArgument);

		let mut trainer_b2 = SacTrainer::new_resumed(
			&runtime,
			&actor_b2,
			&twin_b2.critic1,
			&twin_b2.critic2,
			&target1_b2,
			&target2_b2,
			&mut aopt_b2,
			&mut copt_b2,
			&replay_b2,
			trainer_cfg,
			completed,
		)?;
		assert_eq!(target1_b2.weight().data().read_f32()?, mid_target1_w);
		assert_eq!(target2_b2.weight().data().read_f32()?, mid_target2_w);
		assert!(!target1_b2.weight().requires_grad());
		assert!(!target2_b2.weight().requires_grad());

		replay_b2.append(&mid_transitions()?)?;
		for _ in 0..3 {
			assert!(trainer_b2.update()?);
		}
		assert!(trainer_b2.is_done());
		assert!(!trainer_b2.update()?);
		let metrics_b = trainer_b2.metrics();
		let _ = trainer_b2.finish()?;

		let actual_tensors = vec![
			actor_b2.weight().data().read_f32()?,
			actor_b2.bias().expect("bias").data().read_f32()?,
			twin_b2.critic1.weight().data().read_f32()?,
			twin_b2.critic1.bias().expect("bias").data().read_f32()?,
			twin_b2.critic2.weight().data().read_f32()?,
			twin_b2.critic2.bias().expect("bias").data().read_f32()?,
			target1_b2.weight().data().read_f32()?,
			target1_b2.bias().expect("bias").data().read_f32()?,
			target2_b2.weight().data().read_f32()?,
			target2_b2.bias().expect("bias").data().read_f32()?,
		];
		for (idx, (actual, expected)) in actual_tensors.iter().zip(&expected_tensors).enumerate() {
			assert_eq!(
				actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
				expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
				"SAC tensor {idx} diverged after exact resume"
			);
		}
		assert_eq!(aopt_b2.step_count(), aopt_a.step_count());
		assert_eq!(copt_b2.step_count(), copt_a.step_count());
		assert_eq!(metrics_b.update, metrics_a.update);
		assert_eq!(
			metrics_b.actor_loss.to_bits(),
			metrics_a.actor_loss.to_bits()
		);
		assert_eq!(
			metrics_b.critic_loss.to_bits(),
			metrics_a.critic_loss.to_bits()
		);

		let _ = std::fs::remove_dir_all(&dir);
		Ok(())
	}
);
