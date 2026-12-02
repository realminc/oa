use std::{
	cell::{Cell, RefCell},
	rc::Rc,
	time::SystemTime,
};

struct EpochEndRecorder {
	count: u64,
}

impl oa::ml::TrainingCallback for EpochEndRecorder {
	fn on_epoch_end(
		&mut self,
		_context: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		self.count += 1;
		Ok(oa::ml::TrainingControl::Continue)
	}
}

#[test]
fn phase_contract_rejects_invalid_descriptions() {
	assert!(oa::ml::TrainingPhase::new("", 1, 1).is_err());
	assert!(oa::ml::TrainingPhase::new("warmup", 0, 1).is_err());
	assert!(oa::ml::TrainingPhase::new("warmup", 2, 1).is_err());
}

#[test]
fn phase_lookup_resolves_restored_global_progress_without_entering_a_phase() -> oa::Result<()> {
	let mut schedule = oa::ml::PhaseCallback::new();
	schedule.add_phase("warmup", 1, 1)?;
	schedule.add_phase("training", 98, 98)?;
	schedule.add_phase("finetune", 1, 1)?;
	for (epoch, expected) in [
		(1, (0, 1)),
		(2, (1, 1)),
		(50, (1, 49)),
		(99, (1, 98)),
		(100, (2, 1)),
	] {
		assert_eq!(schedule.phase_for_epoch(epoch)?, expected);
	}
	assert_eq!(schedule.current_phase(), None);
	assert!(schedule.phase_for_epoch(0).is_err());
	assert!(schedule.phase_for_epoch(101).is_err());
	assert!(oa::ml::PhaseCallback::new().phase_for_epoch(1).is_err());
	Ok(())
}

test_vk!(
	validation_feeds_early_stop_and_does_not_suppress_later_callbacks,
	runtime,
	{
		let weight = oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?;
		let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
		let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
		let evaluations = Rc::new(Cell::new(0_u64));
		let evaluator_count = Rc::clone(&evaluations);
		let mut validation = oa::ml::ValidationCallback::new(
			move |_| {
				let index = evaluator_count.get();
				evaluator_count.set(index + 1);
				Ok(oa::ml::ValidationResult {
					loss: if index == 0 { 0.5 } else { 0.6 },
					batches: 1,
					samples: 2,
				})
			},
			"val_loss",
			0,
		)?;
		let validation_metric = validation.metric();
		let mut early_stop = oa::ml::EarlyStoppingCallback::new_with_validation_metric(
			1,
			0.0,
			oa::ml::EarlyStopMode::Min,
			validation_metric.clone(),
		)?;
		let mut trailing = EpochEndRecorder { count: 0 };
		let mut summary_callback = oa::ml::SummaryCallback::new_with_initial_loss(false);
		summary_callback.set_validation_metric(validation_metric.clone());

		let final_snapshot = {
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					total_steps: 3,
					steps_per_epoch: 1,
					batch_size: 2,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_callback(&mut validation);
			training.add_callback(&mut early_stop);
			training.add_callback(&mut trailing);
			training.add_callback(&mut summary_callback);
			while training.begin_step()? {
				training.seal_replay_inputs()?;
				training.zero_grad();
				let tape = oa::ml::GradientTape::new();
				let logits = layer.forward(&input)?;
				let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
				tape.backward(&loss)?;
				training.complete_step(&loss)?;
			}
			training.finish()?
		};

		assert_eq!(final_snapshot.step_count(), 2);
		assert_eq!(evaluations.get(), 2);
		assert!(early_stop.should_stop());
		assert_eq!(early_stop.best(), 0.5);
		assert_eq!(trailing.count, 2);
		assert_eq!(validation_metric.value(), Some(0.6));
		assert_eq!(
			validation.last_result(),
			oa::ml::ValidationResult {
				loss: 0.6,
				batches: 1,
				samples: 2,
			}
		);
		let report = summary_callback.render_report(
			final_snapshot,
			&oa::ml::TrainingConfig {
				batch_size: 2,
				..oa::ml::TrainingConfig::default()
			},
		);
		assert!(report.contains("Validation: val_loss 0.600000"));
		Ok(())
	}
);

test_vk!(
	step_only_validation_runs_at_interval_without_duplicate_final_evaluation,
	runtime,
	{
		let weight = oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?;
		let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
		let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
		let evaluations = Rc::new(Cell::new(0_u64));
		let evaluator_count = Rc::clone(&evaluations);
		let mut validation = oa::ml::ValidationCallback::new(
			move |_| {
				evaluator_count.set(evaluator_count.get() + 1);
				Ok(oa::ml::ValidationResult {
					loss: 0.25,
					batches: 1,
					samples: 2,
				})
			},
			"val_loss",
			2,
		)?;
		{
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					total_steps: 4,
					batch_size: 2,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_callback(&mut validation);
			while training.begin_step()? {
				training.seal_replay_inputs()?;
				training.zero_grad();
				let tape = oa::ml::GradientTape::new();
				let logits = layer.forward(&input)?;
				let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
				tape.backward(&loss)?;
				training.complete_step(&loss)?;
			}
			training.finish()?;
		}
		assert_eq!(evaluations.get(), 2);
		Ok(())
	}
);

test_vk!(
	phase_schedule_uses_the_existing_optimizer_and_epoch_map,
	runtime,
	{
		let weight = oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?;
		let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
		let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
		let transitions = Rc::new(RefCell::new(Vec::<(usize, String)>::new()));
		let recorded = Rc::clone(&transitions);
		let mut phases = oa::ml::PhaseCallback::new();
		phases.add_phase("warmup", 1, 1)?;
		phases.add_phase("main", 2, 2)?;
		phases.set_on_phase_begin(move |index, phase, optimizer| {
			recorded.borrow_mut().push((index, phase.id().to_owned()));
			optimizer.set_learning_rate(if index == 0 { 0.02 } else { 0.01 })
		});

		{
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					epoch_steps: vec![1, 1, 1],
					batch_size: 2,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_callback(&mut phases);
			while training.begin_step()? {
				training.seal_replay_inputs()?;
				training.zero_grad();
				let tape = oa::ml::GradientTape::new();
				let logits = layer.forward(&input)?;
				let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
				tape.backward(&loss)?;
				training.complete_step(&loss)?;
			}
			training.finish()?;
		}

		assert_eq!(phases.current_phase(), Some(1));
		assert_eq!(
			*transitions.borrow(),
			[(0, "warmup".to_owned()), (1, "main".to_owned())]
		);
		assert_eq!(optimizer.learning_rate(), 0.01);

		let mut mismatched = oa::ml::PhaseCallback::new();
		mismatched.add_phase("wrong", 1, 2)?;
		let error = {
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					total_steps: 1,
					steps_per_epoch: 1,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_callback(&mut mismatched);
			training.begin_step().unwrap_err()
		};
		assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);
		assert!(error.message().contains("defines 2 steps"));
		Ok(())
	}
);

test_vk!(
	checkpoint_callback_saves_each_epoch_and_restores_the_best_state,
	runtime,
	{
		let directory = std::env::temp_dir().join(format!(
			"oars-callback-checkpoint-{}-{}",
			std::process::id(),
			SystemTime::now()
				.duration_since(SystemTime::UNIX_EPOCH)
				.expect("system clock predates Unix epoch")
				.as_nanos()
		));
		let weight = oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?;
		let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
		let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
		let validation_losses = [3.0, 2.0, 2.5];
		let mut validation = oa::ml::ValidationCallback::new(
			move |snapshot| {
				Ok(oa::ml::ValidationResult {
					loss: validation_losses[(snapshot.epoch() - 1) as usize],
					batches: 1,
					samples: 2,
				})
			},
			"val_loss",
			0,
		)?;
		let metric = validation.metric();
		let mut manager = oa::ml::CheckpointManager::new(
			&runtime,
			oa::ml::CheckpointManagerConfig {
				directory: directory.clone(),
				model_name: "Linear".to_owned(),
				max_keep: 2,
				metric_name: "val_loss".to_owned(),
				..oa::ml::CheckpointManagerConfig::default()
			},
		)?;
		let mut checkpoint = oa::ml::CheckpointCallback::new(&mut manager, &layer);
		checkpoint.set_validation_metric(metric);
		checkpoint.set_verbose(false);
		let mut best_weight = None;
		let mut last_weight_before_restore = None;

		let final_snapshot = {
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					epoch_steps: vec![1, 1, 1],
					batch_size: 2,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_callback(&mut validation);
			training.add_callback(&mut checkpoint);
			let mut completed_steps = 0_u64;
			while training.begin_step()? {
				training.seal_replay_inputs()?;
				training.zero_grad();
				let tape = oa::ml::GradientTape::new();
				let logits = layer.forward(&input)?;
				let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
				tape.backward(&loss)?;
				training.complete_step(&loss)?;
				completed_steps += 1;
				match completed_steps {
					2 => best_weight = Some(layer.weight().data().read_f32()?),
					3 => last_weight_before_restore = Some(layer.weight().data().read_f32()?),
					_ => {}
				}
			}
			training.finish()?
		};

		let best_epoch = checkpoint.best_epoch();
		drop(checkpoint);
		assert_eq!(final_snapshot.step_count(), 3);
		assert_eq!(best_epoch, 2);
		assert_eq!(manager.best_metric(), 2.0);
		assert_eq!(optimizer.step_count(), 2);
		let best_weight = best_weight.expect("captured epoch-two weight");
		assert_ne!(
			last_weight_before_restore.expect("captured epoch-three weight"),
			best_weight
		);
		assert_eq!(layer.weight().data().read_f32()?, best_weight);
		assert!(manager.master_path().is_file());
		assert_eq!(
			std::fs::read_dir(manager.incremental_directory())
				.expect("read incremental checkpoints")
				.count(),
			2
		);

		std::fs::remove_dir_all(&directory).expect("remove callback checkpoint directory");
		Ok(())
	}
);

#[test]
fn early_stopping_capture_and_restore_preserves_wait_counter_and_rejects_invalid_state()
-> oa::Result<()> {
	let mut min_cb = oa::ml::EarlyStoppingCallback::new(3, 0.01, oa::ml::EarlyStopMode::Min)?;
	assert_eq!(
		min_cb.capture_state(),
		oa::ml::EarlyStoppingState {
			best: f64::INFINITY,
			bad_epochs: 0,
		}
	);
	// Reject NaN and wrong-sign infinity for Min mode.
	assert!(
		min_cb
			.restore_state(oa::ml::EarlyStoppingState {
				best: f64::NAN,
				bad_epochs: 0,
			})
			.is_err()
	);
	assert!(
		min_cb
			.restore_state(oa::ml::EarlyStoppingState {
				best: f64::NEG_INFINITY,
				bad_epochs: 0,
			})
			.is_err()
	);
	// Valid restore preserves best, wait counter, and stop flag.
	min_cb.restore_state(oa::ml::EarlyStoppingState {
		best: 1.25,
		bad_epochs: 2,
	})?;
	assert_eq!(min_cb.best(), 1.25);
	assert_eq!(min_cb.bad_epochs(), 2);
	assert!(!min_cb.should_stop());
	min_cb.restore_state(oa::ml::EarlyStoppingState {
		best: 1.25,
		bad_epochs: 3,
	})?;
	assert!(min_cb.should_stop());

	let mut max_cb = oa::ml::EarlyStoppingCallback::new(2, 0.0, oa::ml::EarlyStopMode::Max)?;
	assert!(
		max_cb
			.restore_state(oa::ml::EarlyStoppingState {
				best: f64::INFINITY,
				bad_epochs: 0,
			})
			.is_err()
	);
	max_cb.restore_state(oa::ml::EarlyStoppingState {
		best: 0.9,
		bad_epochs: 1,
	})?;
	assert_eq!(
		max_cb.capture_state(),
		oa::ml::EarlyStoppingState {
			best: 0.9,
			bad_epochs: 1,
		}
	);
	assert!(!max_cb.should_stop());
	Ok(())
}

test_vk!(
	checkpoint_callback_mid_epoch_run_state_and_criteria_resume,
	runtime,
	{
		let directory = std::env::temp_dir().join(format!(
			"oars-callback-criteria-resume-{}-{}",
			std::process::id(),
			SystemTime::now()
				.duration_since(SystemTime::UNIX_EPOCH)
				.expect("system clock predates Unix epoch")
				.as_nanos()
		));
		let manager_config = oa::ml::CheckpointManagerConfig {
			directory: directory.clone(),
			model_name: "Linear".to_owned(),
			max_keep: 4,
			metric_name: "val_loss".to_owned(),
			..oa::ml::CheckpointManagerConfig::default()
		};
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
		let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;

		// Phase 1: run epoch 1 (2 steps, val_loss = 2.0 -> best) and step 1 of epoch 2
		// with mid-epoch save_every = 1 and a .runstate provider, then stop mid-epoch.
		let epoch1_weight = {
			let weight = oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?;
			let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
			let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
			let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
			let mut validation = oa::ml::ValidationCallback::new(
				|_| {
					Ok(oa::ml::ValidationResult {
						loss: 2.0,
						batches: 1,
						samples: 2,
					})
				},
				"val_loss",
				0,
			)?;
			let metric = validation.metric();
			let mut early_stop = oa::ml::EarlyStoppingCallback::new_with_validation_metric(
				2,
				0.0,
				oa::ml::EarlyStopMode::Min,
				metric.clone(),
			)?;
			let mut manager = oa::ml::CheckpointManager::new(&runtime, manager_config.clone())?;
			let mut checkpoint = oa::ml::CheckpointCallback::new(&mut manager, &layer);
			checkpoint.set_validation_metric(metric);
			checkpoint.set_save_every(1);
			checkpoint.set_restore_best(false);
			checkpoint.set_verbose(false);
			let es_state = Rc::new(Cell::new(oa::ml::EarlyStoppingState {
				best: f64::INFINITY,
				bad_epochs: 0,
			}));
			let es_state_for_provider = Rc::clone(&es_state);
			checkpoint.set_run_state_provider(move |snapshot| {
				let (epoch, cursor) = if snapshot.is_epoch_boundary() {
					(snapshot.epoch(), 0)
				} else {
					(
						snapshot.epoch().saturating_sub(1),
						snapshot.step_in_epoch() as i64,
					)
				};
				Ok(oa::ml::RunState {
					epoch,
					loader_cursor: cursor,
					scaler: None,
					rng_states: Vec::new(),
					checkpoint: None,
					early_stopping: Some(es_state_for_provider.get()),
				})
			});

			let mut epoch1_weight = None;
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					epoch_steps: vec![2, 2],
					batch_size: 2,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_callback(&mut validation);
			training.add_callback(&mut early_stop);
			training.add_callback(&mut checkpoint);
			let mut step_index = 0_u64;
			while training.begin_step()? {
				training.seal_replay_inputs()?;
				training.zero_grad();
				let tape = oa::ml::GradientTape::new();
				let logits = layer.forward(&input)?;
				let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
				tape.backward(&loss)?;
				training.complete_step(&loss)?;
				step_index += 1;
				if step_index == 2 {
					epoch1_weight = Some(layer.weight().data().read_f32()?);
					es_state.set(oa::ml::EarlyStoppingState {
						best: 2.0,
						bad_epochs: 0,
					});
				}
				if step_index == 3 {
					// Mid-epoch interrupt after step 1 of epoch 2.
					training.request_stop();
				}
			}
			training.finish()?;
			epoch1_weight.expect("captured epoch-1 best weight")
		};

		// Phase 2: fresh owners load the mid-epoch checkpoint + .runstate, restore
		// CheckpointCallback and EarlyStoppingCallback criteria, and run two
		// non-improving epochs (2.5, 2.6). Early stopping must fire after the
		// second non-improving epoch (patience=2) and CheckpointCallback must
		// restore epoch 1's master weights.
		let weight = oa::Matrix::new_from_f32([2, 2], &[9.0, 9.0, 9.0, 9.0])?;
		let bias = oa::Matrix::new_from_f32([2], &[9.0, 9.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.5)?;
		let mut manager = oa::ml::CheckpointManager::new(&runtime, manager_config)?;
		let restored_step = manager.load_latest_into(&layer, &mut optimizer)?;
		let run_state = manager.load_latest_run_state()?;
		assert_eq!(restored_step, 3);
		assert_eq!(run_state.epoch, 1);
		assert_eq!(run_state.loader_cursor, 1);
		assert_eq!(
			run_state.checkpoint,
			Some(oa::ml::CheckpointCriteriaState {
				best_metric: 2.0,
				best_epoch: Some(1),
			})
		);
		assert_eq!(
			run_state.early_stopping,
			Some(oa::ml::EarlyStoppingState {
				best: 2.0,
				bad_epochs: 0,
			})
		);

		let losses = [2.5, 2.6, 2.7];
		let eval_index = Rc::new(Cell::new(0_usize));
		let eval_counter = Rc::clone(&eval_index);
		let mut validation = oa::ml::ValidationCallback::new(
			move |_| {
				let idx = eval_counter.get();
				eval_counter.set(idx + 1);
				Ok(oa::ml::ValidationResult {
					loss: losses[idx],
					batches: 1,
					samples: 2,
				})
			},
			"val_loss",
			0,
		)?;
		let metric = validation.metric();
		let mut early_stop = oa::ml::EarlyStoppingCallback::new_with_validation_metric(
			2,
			0.0,
			oa::ml::EarlyStopMode::Min,
			metric.clone(),
		)?;
		early_stop.restore_state(run_state.early_stopping.expect("early stopping state"))?;

		let mut checkpoint = oa::ml::CheckpointCallback::new(&mut manager, &layer);
		checkpoint.set_validation_metric(metric);
		checkpoint.set_verbose(false);
		// Reject invalid best_epoch = 0 before restoring valid criteria.
		assert!(
			checkpoint
				.restore_state(oa::ml::CheckpointCriteriaState {
					best_metric: 2.0,
					best_epoch: Some(0),
				})
				.is_err()
		);
		checkpoint.restore_state(run_state.checkpoint.expect("checkpoint criteria"))?;

		let final_snapshot = {
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					initial_step: restored_step,
					epoch_steps: vec![2, 2, 2, 2],
					batch_size: 2,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_callback(&mut validation);
			training.add_callback(&mut early_stop);
			training.add_callback(&mut checkpoint);
			while training.begin_step()? {
				training.seal_replay_inputs()?;
				training.zero_grad();
				let tape = oa::ml::GradientTape::new();
				let logits = layer.forward(&input)?;
				let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
				tape.backward(&loss)?;
				training.complete_step(&loss)?;
			}
			training.finish()?
		};

		assert!(early_stop.should_stop());
		assert_eq!(early_stop.best(), 2.0);
		assert_eq!(early_stop.bad_epochs(), 2);
		assert_eq!(eval_index.get(), 2);
		assert_eq!(final_snapshot.step_count(), 6);
		assert_eq!(checkpoint.best_epoch(), 1);
		drop(checkpoint);
		assert_eq!(manager.best_metric(), 2.0);
		assert_eq!(layer.weight().data().read_f32()?, epoch1_weight);
		std::fs::remove_dir_all(&directory).expect("remove callback criteria resume directory");
		Ok(())
	}
);
