use oa::ml::{
	Module, ReplayBuffer, ReplayConfig, ReplayTransition, Sgd,
	training::{DqnTrainer, DqnTrainerConfig},
};

fn linear(
	_runtime: &oa::Runtime,
	weight: [f32; 4],
	bias: [f32; 2],
) -> oa::Result<oa::ml::nn::Linear> {
	oa::ml::nn::Linear::new_from_matrices(
		oa::Matrix::new_from_f32([2, 2], &weight)?,
		oa::Matrix::new_from_f32([2], &bias)?,
	)
}

test_vk!(
	dqn_trainer_matches_donor_update_and_target_cadence,
	runtime,
	{
		let replay = ReplayBuffer::new(
			&runtime,
			ReplayConfig {
				capacity: 8,
				observation_shape: vec![2],
				action_shape: vec![],
				action_dtype: oa::DType::I32,
			},
		)?;
		replay.append(&ReplayTransition::new(
			oa::Matrix::new_from_f32([4, 2], &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])?,
			oa::Matrix::new_from_slice([4], &[0_i32, 1, 0, 1])?,
			oa::Matrix::new_from_f32([4, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0])?,
			oa::Matrix::new_from_f32([4], &[0.0, 1.0, 1.0, 0.0])?,
			oa::Matrix::new_from_slice([4], &[0_u8, 0, 1, 0])?,
			oa::Matrix::new_from_slice([4], &[0_u8, 0, 0, 1])?,
		))?;

		let online = linear(&runtime, [0.2, -0.1, -0.3, 0.4], [0.0, 0.0])?;
		let target = linear(&runtime, [9.0; 4], [7.0; 2])?;
		let online_weight = online.weight();
		let target_weight = target.weight();
		let mut optimizer = Sgd::new(online.all_parameters()?, 1.0e-3, 0.0, 0.0)?;
		let mut trainer = DqnTrainer::new(
			&runtime,
			&online,
			&target,
			&mut optimizer,
			&replay,
			DqnTrainerConfig {
				updates: 2,
				batch_size: 4,
				target_update_interval: 1,
				observation_shape: vec![2],
				seed: 77,
				loss: oa::ml::loss::DqnLossConfig { discount: 0.95 },
			},
		)?;
		assert_eq!(
			target_weight.data().read_f32()?,
			online_weight.data().read_f32()?
		);
		assert!(!target_weight.requires_grad());

		assert!(trainer.update()?);
		assert_eq!(trainer.metrics().update, 1);
		assert!(trainer.metrics().loss.is_finite());
		assert!(trainer.update()?);
		assert!(trainer.is_done());
		assert!(!trainer.update()?);
		assert_eq!(trainer.metrics().update, 2);
		assert!(trainer.metrics().loss.is_finite());
		assert_eq!(
			target_weight.data().read_f32()?,
			online_weight.data().read_f32()?
		);
		let summary = trainer.finish()?;
		assert_eq!(summary.step_count(), 2);
		assert_eq!(optimizer.step_count(), 2);
		Ok(())
	}
);

test_vk!(
	dqn_trainer_rejects_replay_and_module_contract_drift,
	runtime,
	{
		let replay = ReplayBuffer::new(
			&runtime,
			ReplayConfig {
				capacity: 4,
				observation_shape: vec![2],
				action_shape: vec![1],
				action_dtype: oa::DType::F32,
			},
		)?;
		let online = linear(&runtime, [0.0; 4], [0.0; 2])?;
		let target = linear(&runtime, [0.0; 4], [0.0; 2])?;
		let mut optimizer = Sgd::new(online.all_parameters()?, 1.0e-3, 0.0, 0.0)?;
		let error = match DqnTrainer::new(
			&runtime,
			&online,
			&target,
			&mut optimizer,
			&replay,
			DqnTrainerConfig {
				updates: 1,
				batch_size: 1,
				target_update_interval: 1,
				observation_shape: vec![2],
				seed: 0,
				loss: oa::ml::loss::DqnLossConfig::default(),
			},
		) {
			Ok(_) => panic!("invalid DQN replay contract was accepted"),
			Err(error) => error,
		};
		assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);
		Ok(())
	}
);

fn dqn_linear_on(
	runtime: &oa::Runtime,
	weight: [f32; 4],
	bias: [f32; 2],
) -> oa::Result<oa::ml::nn::Linear> {
	oa::ml::nn::Linear::new_from_matrices(
		oa::Matrix::new_from_f32_on(runtime, [2, 2], &weight)?,
		oa::Matrix::new_from_f32_on(runtime, [2], &bias)?,
	)
}

fn dqn_batch_on(
	runtime: &oa::Runtime,
	obs: &[f32],
	act: &[i32],
	next_obs: &[f32],
	rew: &[f32],
	term: &[u8],
	trunc: &[u8],
) -> oa::Result<ReplayTransition> {
	let n = act.len();
	Ok(ReplayTransition::new(
		oa::Matrix::new_from_f32_on(runtime, [n, 2], obs)?,
		oa::Matrix::new_from_slice_on(runtime, [n], act)?,
		oa::Matrix::new_from_f32_on(runtime, [n, 2], next_obs)?,
		oa::Matrix::new_from_f32_on(runtime, [n], rew)?,
		oa::Matrix::new_from_slice_on(runtime, [n], term)?,
		oa::Matrix::new_from_slice_on(runtime, [n], trunc)?,
	))
}

test_vk!(
	dqn_fresh_owner_exact_resume_matches_uninterrupted_bitwise,
	runtime,
	{
		let dir = std::env::temp_dir().join(format!(
			"oa_dqn_resume_{}_{}",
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
			action_shape: vec![],
			action_dtype: oa::DType::I32,
		};
		let trainer_cfg = DqnTrainerConfig {
			updates: 6,
			batch_size: 4,
			target_update_interval: 4,
			observation_shape: vec![2],
			seed: 77,
			loss: oa::ml::loss::DqnLossConfig { discount: 0.95 },
		};
		let init_w = [0.2, -0.1, -0.3, 0.4];
		let init_b = [0.05, -0.05];

		let fill_initial = |replay: &ReplayBuffer| -> oa::Result<()> {
			replay.append(&dqn_batch_on(
				&runtime,
				&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
				&[0, 1, 0, 1],
				&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
				&[0.0, 1.0, 1.0, 0.0],
				&[0, 0, 1, 0],
				&[0, 0, 0, 1],
			)?)?;
			// Wrap past capacity=6 => len=6, cursor=2.
			replay.append(&dqn_batch_on(
				&runtime,
				&[0.5, -0.2, -0.4, 0.8, 0.3, 0.7, -0.9, 0.1],
				&[1, 0, 1, 0],
				&[-0.2, 0.5, 0.8, -0.4, 0.7, 0.3, 0.1, -0.9],
				&[0.5, -0.25, 1.25, 0.75],
				&[0, 1, 0, 0],
				&[0, 0, 1, 0],
			)?)?;
			Ok(())
		};
		let mid_transitions = || {
			dqn_batch_on(
				&runtime,
				&[0.9, -0.6, -0.1, 0.4],
				&[0, 1],
				&[-0.6, 0.9, 0.4, -0.1],
				&[2.0, -1.0],
				&[1, 0],
				&[0, 1],
			)
		};

		// Arm A: uninterrupted 6 updates (target sync fires at update 4).
		let replay_a = ReplayBuffer::new(&runtime, replay_cfg.clone())?;
		fill_initial(&replay_a)?;
		let online_a = dqn_linear_on(&runtime, init_w, init_b)?;
		let target_a = dqn_linear_on(&runtime, [9.0; 4], [7.0; 2])?;
		let mut opt_a = oa::ml::AdamW::new(online_a.all_parameters()?, 5.0e-3)?;
		let mut trainer_a = DqnTrainer::new(
			&runtime,
			&online_a,
			&target_a,
			&mut opt_a,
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
		let a_on_w = online_a.weight().data().read_f32()?;
		let a_on_b = online_a.bias().expect("bias").data().read_f32()?;
		let a_tgt_w = target_a.weight().data().read_f32()?;
		let a_tgt_b = target_a.bias().expect("bias").data().read_f32()?;

		// Arm B: stop at update 3 (off target-sync boundary: target != online!), persist,
		// rebuild all owners fresh, resume, cross target-sync boundary at update 4.
		let online_ckpt = dir.join("dqn_online.oam");
		let target_ckpt = dir.join("dqn_target.oam");
		let replay_ckpt = dir.join("dqn.replay");
		let completed: u64;
		let mid_target_w: Vec<f32>;
		{
			let replay_b1 = ReplayBuffer::new(&runtime, replay_cfg.clone())?;
			fill_initial(&replay_b1)?;
			let online_b1 = dqn_linear_on(&runtime, init_w, init_b)?;
			let target_b1 = dqn_linear_on(&runtime, [9.0; 4], [7.0; 2])?;
			let mut opt_b1 = oa::ml::AdamW::new(online_b1.all_parameters()?, 5.0e-3)?;
			let mut trainer_b1 = DqnTrainer::new(
				&runtime,
				&online_b1,
				&target_b1,
				&mut opt_b1,
				&replay_b1,
				trainer_cfg.clone(),
			)?;
			for _ in 0..3 {
				assert!(trainer_b1.update()?);
			}
			completed = trainer_b1.completed_updates();
			assert_eq!(completed, 3);
			mid_target_w = target_b1.weight().data().read_f32()?;
			assert_ne!(
				online_b1.weight().data().read_f32()?,
				mid_target_w,
				"online and target should diverge before target_update_interval"
			);
			let _ = trainer_b1.finish()?;
			oa::ml::save_checkpoint(&online_ckpt, &online_b1, &opt_b1)?;
			oa::ml::save_weights(&target_ckpt, &target_b1)?;
			replay_b1.save(&replay_ckpt)?;
		}

		// Policy-only reload check from the full online checkpoint.
		let policy_only = dqn_linear_on(&runtime, [99.0; 4], [99.0; 2])?;
		oa::ml::load_weights_on(&runtime, &online_ckpt, &policy_only)?;
		assert_ne!(policy_only.weight().data().read_f32()?, [99.0; 4]);

		// Fresh-owner resume.
		let replay_b2 = ReplayBuffer::new(&runtime, replay_cfg)?;
		replay_b2.load_into(&replay_ckpt)?;
		let online_b2 = dqn_linear_on(&runtime, [99.0; 4], [99.0; 2])?;
		let target_b2 = dqn_linear_on(&runtime, [-88.0; 4], [-88.0; 2])?;
		let mut opt_b2 = oa::ml::AdamW::new(online_b2.all_parameters()?, 5.0e-3)?;
		oa::ml::load_checkpoint_on(&runtime, &online_ckpt, &online_b2, &mut opt_b2)?;
		oa::ml::load_weights_on(&runtime, &target_ckpt, &target_b2)?;

		// Reject completed_updates > config.updates fail-closed.
		let err = match DqnTrainer::new_resumed(
			&runtime,
			&online_b2,
			&target_b2,
			&mut opt_b2,
			&replay_b2,
			trainer_cfg.clone(),
			trainer_cfg.updates + 1,
		) {
			Ok(_) => panic!("completed_updates > updates was accepted"),
			Err(err) => err,
		};
		assert_eq!(err.kind(), oa::ErrorKind::InvalidArgument);

		let mut trainer_b2 = DqnTrainer::new_resumed(
			&runtime,
			&online_b2,
			&target_b2,
			&mut opt_b2,
			&replay_b2,
			trainer_cfg,
			completed,
		)?;
		// Restored target weights must NOT be overwritten by online weights on resume.
		assert_eq!(target_b2.weight().data().read_f32()?, mid_target_w);
		assert!(!target_b2.weight().requires_grad());

		replay_b2.append(&mid_transitions()?)?;
		for _ in 0..3 {
			assert!(trainer_b2.update()?);
		}
		assert!(trainer_b2.is_done());
		assert!(!trainer_b2.update()?);
		let metrics_b = trainer_b2.metrics();
		let _ = trainer_b2.finish()?;

		let b_on_w = online_b2.weight().data().read_f32()?;
		let b_on_b = online_b2.bias().expect("bias").data().read_f32()?;
		let b_tgt_w = target_b2.weight().data().read_f32()?;
		let b_tgt_b = target_b2.bias().expect("bias").data().read_f32()?;

		assert_eq!(
			b_on_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
			a_on_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
		);
		assert_eq!(
			b_on_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
			a_on_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
		);
		assert_eq!(
			b_tgt_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
			a_tgt_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
		);
		assert_eq!(
			b_tgt_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
			a_tgt_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
		);
		assert_eq!(opt_b2.step_count(), opt_a.step_count());
		assert_eq!(metrics_b.update, metrics_a.update);
		assert_eq!(metrics_b.loss.to_bits(), metrics_a.loss.to_bits());
		assert_eq!(
			metrics_b.mean_abs_td_error.to_bits(),
			metrics_a.mean_abs_td_error.to_bits()
		);

		let _ = std::fs::remove_dir_all(&dir);
		Ok(())
	}
);
