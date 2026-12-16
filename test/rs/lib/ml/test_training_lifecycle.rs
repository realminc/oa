struct LifecycleRecorder {
	train_begin: u32,
	epoch_begin: u32,
	step_end: u32,
	epoch_end: u32,
	train_end: u32,
	steps: Vec<(u64, u64)>,
}

impl LifecycleRecorder {
	fn new() -> Self {
		Self {
			train_begin: 0,
			epoch_begin: 0,
			step_end: 0,
			epoch_end: 0,
			train_end: 0,
			steps: Vec::new(),
		}
	}
}

impl oa::ml::TrainingCallback for LifecycleRecorder {
	fn on_train_begin(
		&mut self,
		_context: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		self.train_begin += 1;
		Ok(oa::ml::TrainingControl::Continue)
	}

	fn on_epoch_begin(
		&mut self,
		_context: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		self.epoch_begin += 1;
		Ok(oa::ml::TrainingControl::Continue)
	}

	fn on_step_end(
		&mut self,
		context: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		let state = context.snapshot();
		self.step_end += 1;
		self.steps.push((state.epoch(), state.step_in_epoch()));
		Ok(oa::ml::TrainingControl::Continue)
	}

	fn on_epoch_end(
		&mut self,
		_context: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		self.epoch_end += 1;
		Ok(oa::ml::TrainingControl::Continue)
	}

	fn on_train_end(
		&mut self,
		_context: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		self.train_end += 1;
		Ok(oa::ml::TrainingControl::Continue)
	}
}

struct FailingCallback;

impl oa::ml::TrainingCallback for FailingCallback {
	fn on_train_begin(
		&mut self,
		_context: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		Err(oa::Error::callback("intentional callback failure"))
	}
}

test_vk!(
	training_session_applies_revisioned_commands_at_safe_points,
	runtime,
	{
		use oa::ml::Optimizer as _;
		use std::{
			sync::{
				Arc,
				atomic::{AtomicU32, Ordering},
			},
			thread,
			time::Duration,
		};

		let checkpoint_count = Arc::new(AtomicU32::new(0));
		let evaluate_count = Arc::new(AtomicU32::new(0));
		let rebuild_count = Arc::new(AtomicU32::new(0));
		let checkpoint_counter = Arc::clone(&checkpoint_count);
		let evaluate_counter = Arc::clone(&evaluate_count);
		let rebuild_counter = Arc::clone(&rebuild_count);
		let handlers = oa::ml::TrainingSessionHandlers::default()
			.checkpoint(move || {
				checkpoint_counter.fetch_add(1, Ordering::Relaxed);
				Ok(())
			})
			.evaluate(move || {
				evaluate_counter.fetch_add(1, Ordering::Relaxed);
				Ok(())
			})
			.rebuild(move |_| {
				rebuild_counter.fetch_add(1, Ordering::Relaxed);
				Ok(())
			});
		let session = oa::ml::TrainingSession::new(oa::ml::TrainingSessionConfig {
			command_capacity: 16,
			result_capacity: 16,
			snapshot_capacity: 2,
		});
		let observer = session.clone();
		let mut optimizer = oa::ml::NoOpOptimizer::new(0.25)?;
		let loss = oa::Matrix::new_from_f32([], &[0.5])?;
		let summary = {
			let mut training = oa::ml::Training::new_eager(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					total_steps: 2,
					steps_per_epoch: 1,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.attach_session(&session, handlers)?;
			assert_eq!(session.revision(), 1);
			assert_eq!(
				session.parameter("learning_rate"),
				Some(oa::ml::TrainingValue::Float(0.25))
			);

			session.pause(0)?;
			assert!(!training.begin_step()?);
			assert_eq!(session.state(), oa::ml::TrainingState::Paused);
			let paused_revision = session.revision();

			let producer = thread::spawn(move || -> oa::Result<()> {
				thread::sleep(Duration::from_millis(20));
				observer.set_parameter(
					"learning_rate",
					oa::ml::TrainingValue::Float(0.125),
					paused_revision,
				)?;
				observer.checkpoint(0)?;
				observer.evaluate(0)?;
				observer.request_rebuild(oa::ml::TrainingValue::String("same-shape".into()), 0)?;
				observer.resume(0)?;
				Ok(())
			});
			assert!(training.wait_begin_step()?);
			producer.join().expect("command producer panicked")?;
			assert_eq!(session.state(), oa::ml::TrainingState::Running);
			assert_eq!(
				session.parameter("learning_rate"),
				Some(oa::ml::TrainingValue::Float(0.125))
			);
			session.publish_metric("accuracy", 0.75);
			training.complete_step(&loss)?;

			session.set_parameter(
				"learning_rate",
				oa::ml::TrainingValue::Float(0.5),
				paused_revision,
			)?;
			session.request_recapture(0)?;
			session.stop(0)?;
			assert!(!training.begin_step()?);
			assert_eq!(session.state(), oa::ml::TrainingState::Stopping);
			training.finish()?
		};

		assert_eq!(summary.step_count(), 1);
		assert_eq!(session.state(), oa::ml::TrainingState::Completed);
		assert_eq!(checkpoint_count.load(Ordering::Relaxed), 1);
		assert_eq!(evaluate_count.load(Ordering::Relaxed), 1);
		assert_eq!(rebuild_count.load(Ordering::Relaxed), 1);
		assert_eq!(optimizer.learning_rate(), 0.125);
		let results = session.results_after(0);
		assert_eq!(results.len(), 9);
		assert_eq!(
			results[0].disposition,
			oa::ml::TrainingCommandDisposition::Applied
		);
		assert_eq!(
			results[6].disposition,
			oa::ml::TrainingCommandDisposition::Rejected
		);
		assert_eq!(
			results[6].error.as_ref().map(|error| error.kind()),
			Some(oa::ErrorKind::Aborted)
		);
		assert_eq!(
			results[7].disposition,
			oa::ml::TrainingCommandDisposition::Rejected
		);
		assert_eq!(
			results[7].error.as_ref().map(|error| error.kind()),
			Some(oa::ErrorKind::FailedPrecondition)
		);
		assert_eq!(session.take_results(), results);
		assert!(session.take_results().is_empty());
		assert_eq!(session.results_after(0), results);
		let snapshot = session.latest_snapshot().expect("terminal snapshot");
		assert_eq!(snapshot.state, oa::ml::TrainingState::Completed);
		assert_eq!(snapshot.step, 1);
		assert_eq!(snapshot.loss, 0.5);
		assert_eq!(snapshot.metrics.len(), 1);
		assert_eq!(snapshot.metrics[0].name, "accuracy");
		assert_eq!(snapshot.metrics[0].value, 0.75);
		Ok(())
	}
);

test_vk!(
	eager_it_training_owns_exact_completion_metrics_and_callbacks,
	runtime,
	{
		let weight = oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?;
		let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
		let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
		let config = oa::ml::TrainingConfig {
			total_steps: 4,
			steps_per_epoch: 2,
			batch_size: 2,
			sequence_length: 3,
			source_units_per_sample: 4.0,
			enable_gpu_timing: true,
			..oa::ml::TrainingConfig::default()
		};
		let report_config = config.clone();
		let mut callback = LifecycleRecorder::new();
		let mut loss_metric = oa::ml::LossMetric::default();
		let summary = {
			let mut training = oa::ml::Training::new(&runtime, &mut optimizer, config)?;
			training.add_callback(&mut callback);
			training.add_metric(&mut loss_metric);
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

		assert_eq!(optimizer.step_count(), 4);
		assert_eq!(callback.train_begin, 1);
		assert_eq!(callback.epoch_begin, 2);
		assert_eq!(callback.step_end, 4);
		assert_eq!(callback.epoch_end, 2);
		assert_eq!(callback.train_end, 1);
		assert_eq!(callback.steps, [(1, 1), (1, 2), (2, 1), (2, 2)]);
		assert_eq!(loss_metric.count(), 2);
		assert_eq!(summary.step_count(), 4);
		assert_eq!(summary.total_samples(), 8);
		assert_eq!(summary.total_units(), 24);
		assert_eq!(summary.total_source_units(), 32);
		assert!(summary.last_loss().is_some_and(f32::is_finite));
		assert!(summary.last_gpu_time().is_some_and(|time| !time.is_zero()));
		let gpu = summary.gpu_timing_stats();
		assert_eq!(gpu.count, 4);
		assert!(gpu.min_ms > 0.0);
		assert!(gpu.min_ms <= gpu.median_ms);
		assert!(gpu.median_ms <= gpu.max_ms);
		assert!(gpu.p95_ms <= gpu.max_ms);
		assert!(summary.gpu_samples_per_second() > 0.0);
		assert!(summary.gpu_units_per_second() > 0.0);
		assert!(summary.gpu_source_units_per_second() > 0.0);
		let progress = oa::ml::ProgressBarCallback::default().render_line(summary, &report_config);
		assert!(progress.contains("2/2 |██████████|"));
		assert!(progress.contains("sample/s"));
		assert!(progress.contains("loss:"));
		let report =
			oa::ml::SummaryCallback::new_with_initial_loss(false).render_report(summary, &report_config);
		assert!(report.contains("Summary:"));
		assert!(report.contains("Wall:"));
		assert!(report.contains("GPU (training_step): mean"));
		assert!(report.contains("p50"));
		assert!(report.contains("p95"));
		assert!(report.contains("wall-GPU gap"));

		let mut failing = FailingCallback;
		let error = {
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					total_steps: 1,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_callback(&mut failing);
			training.begin_step().unwrap_err()
		};
		assert_eq!(error.kind(), oa::ErrorKind::CallbackFailure);
		assert_eq!(error.message(), "intentional callback failure");
		Ok(())
	}
);

test_vk!(
	captured_it_training_replays_one_program_without_reauthoring_the_graph,
	runtime,
	{
		let weight = oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?;
		let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
		let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
		let mut program = oa::ml::TrainingProgram::capture(&runtime, &mut optimizer, || {
			let tape = oa::ml::GradientTape::new();
			let logits = layer.forward(&input)?;
			let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
			tape.backward(&loss)?;
			Ok(loss)
		})?;
		assert_eq!(program.compilation_stages().len(), 11);
		assert_eq!(
			program.compilation_stages()[1].stage(),
			oa::ml::TrainingCompilationStage::ReplaySafety
		);
		assert_eq!(
			program.compilation_stages()[1].state(),
			oa::ml::TrainingCompilationState::Applied
		);
		assert_eq!(
			program.compilation_stages()[10].stage(),
			oa::ml::TrainingCompilationStage::CommandRecording
		);
		assert_eq!(
			program.compilation_stages()[10].state(),
			oa::ml::TrainingCompilationState::NotRun
		);
		let mut metric = oa::ml::LossMetric::default();
		let summary = {
			let config = oa::ml::TrainingConfig {
				total_steps: 3,
				batch_size: 2,
				enable_gpu_timing: true,
				..oa::ml::TrainingConfig::default()
			};
			let mut training = oa::ml::Training::new(&runtime, &mut optimizer, config)?;
			training.add_metric(&mut metric);
			while training.begin_step()? {
				training.complete_program_step(&mut program)?;
			}
			training.finish()?
		};

		assert_eq!(program.replay_count(), 3);
		assert_eq!(program.diagnostics().command_recording_count(), 1);
		assert_eq!(program.diagnostics().command_cache_hit_count(), 2);
		assert_eq!(optimizer.step_count(), 3);
		assert_eq!(metric.count(), 3);
		assert_eq!(summary.step_count(), 3);
		assert!(summary.last_gpu_time().is_some_and(|time| !time.is_zero()));
		program.wait()?;
		assert!(program.is_complete()?);
		program.reset()?;
		Ok(())
	}
);

test_vk!(
	automatic_it_training_prepares_every_step_and_records_only_capture_boundaries,
	runtime,
	{
		let weight = oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?;
		let bias = oa::Matrix::new_from_f32([2], &[0.0, 0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
		let config = oa::ml::TrainingConfig {
			total_steps: 4,
			batch_size: 2,
			..oa::ml::TrainingConfig::default()
		};
		let mut prepare_count = 0_u32;
		let mut record_count = 0_u32;
		let summary = {
			let mut training = oa::ml::Training::new(&runtime, &mut optimizer, config)?;
			loop {
				let ran = training.step(
					|| {
						prepare_count += 1;
						let scale = prepare_count as f32;
						let input = oa::Matrix::new_from_f32([2, 2], &[scale, 0.0, 0.0, scale])?;
						let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
						Ok((input, targets))
					},
					|(input, targets)| {
						record_count += 1;
						let tape = oa::ml::GradientTape::new();
						let logits = layer.forward(&input)?;
						let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
						tape.backward(&loss)?;
						Ok(loss)
					},
				)?;
				if !ran {
					break;
				}
				if training.snapshot().step_count() == 2 {
					let first = training
						.training_program()
						.expect("step two must capture the first program");
					assert_eq!(first.replay_count(), 1);
					training.request_program_recapture()?;
				}
			}
			let program = training
				.training_program()
				.expect("recapture must leave an owned program");
			assert_eq!(program.replay_count(), 2);
			assert_eq!(program.diagnostics().command_recording_count(), 1);
			assert_eq!(program.diagnostics().command_cache_hit_count(), 2);
			assert_eq!(program.compilation_stages().len(), 11);
			assert_eq!(
				program.compilation_stages()[1].state(),
				oa::ml::TrainingCompilationState::Applied
			);
			assert_eq!(
				program.compilation_stages()[10].stage(),
				oa::ml::TrainingCompilationStage::CommandRecording
			);
			assert_eq!(
				program.compilation_stages()[10].state(),
				oa::ml::TrainingCompilationState::Applied
			);
			let report = program.compilation_debug_report_json("Training\n\"Step");
			let report: serde_json::Value =
				serde_json::from_str(&report).expect("compilation report must be valid JSON");
			assert_eq!(report["schema"], "oa.training_compilation.v2");
			assert_eq!(report["name"], "Training\n\"Step");
			assert_eq!(report["captured"], true);
			assert_eq!(
				report["stages"]
					.as_array()
					.expect("stages must be an array")
					.len(),
				11
			);
			assert_eq!(report["stages"][10]["state"], "applied");
			assert_eq!(report["dnn_plan"]["applied_partition_count"], 0);
			assert_eq!(
				report["dnn_plan"]["inherited_partition_count"],
				program.diagnostics().dnn_inherited_partition_count()
			);
			assert_eq!(
				report["dnn_plan"]["fallback_partition_count"],
				program.diagnostics().dnn_fallback_partition_count()
			);
			assert_eq!(
				report["dnn_plan"]["unexpected_fallback_count"],
				program.diagnostics().dnn_unexpected_fallback_count()
			);
			assert_eq!(
				report["dnn_plan"]["fallback_reasons"]
					.as_array()
					.expect("DNN fallback reasons must be an array")
					.len(),
				program.diagnostics().dnn_fallback_partition_count() as usize
			);
			assert_eq!(
				report["memory_analysis"]["resource_count"],
				program.diagnostics().captured_resource_count()
			);
			let semantic: serde_json::Value =
				serde_json::from_str(&program.semantic_debug_report_json("TrainingStep"))
					.expect("training semantic report must be valid JSON");
			assert_eq!(semantic["schema"], "oa.semantic_graph.v2");
			assert_eq!(
				semantic["operations"]
					.as_array()
					.expect("semantic operations must be an array")
					.len(),
				program.semantic_graph().operations().len()
			);
			let executable: serde_json::Value =
				serde_json::from_str(&program.debug_report_json("TrainingStep"))
					.expect("training executable report must be valid JSON");
			assert_eq!(executable["schema"], "oa.execution_graph.v3");
			assert_eq!(executable["name"], "TrainingStep");
			assert_eq!(executable["compiled"], true);
			assert!(
				executable["stats"]["war_barriers"]
					.as_u64()
					.is_some_and(|count| count != 0)
			);
			assert!(
				executable["barriers"]
					.as_array()
					.expect("executable barriers must be an array")
					.iter()
					.any(|barrier| barrier["reason"] == "write_after_read")
			);
			assert_eq!(
				executable["nodes"]
					.as_array()
					.expect("executable nodes must be an array")
					.len(),
				program.diagnostics().node_count()
			);
			training.finish()?
		};

		assert_eq!(prepare_count, 4);
		assert_eq!(record_count, 3);
		assert_eq!(optimizer.step_count(), 4);
		assert_eq!(summary.step_count(), 4);
		assert!(summary.last_loss().is_some_and(f32::is_finite));
		Ok(())
	}
);

test_vk!(
	automatic_it_training_rejects_executable_work_during_preparation,
	runtime,
	{
		let weight = oa::Matrix::new_from_f32([1, 1], &[1.0])?;
		let bias = oa::Matrix::new_from_f32([1], &[0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
		let error = {
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					total_steps: 1,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training
				.step(
					|| {
						let left = oa::matrix::ones([1])?;
						let right = oa::matrix::ones([1])?;
						let _unexpected = oa::matrix::add(&left, &right)?;
						Ok(())
					},
					|()| Err(oa::Error::callback("record must not run")),
				)
				.unwrap_err()
		};
		assert_eq!(error.kind(), oa::ErrorKind::FailedPrecondition);
		assert_eq!(
			error.message(),
			"automatic training preparation may only allocate or refresh inputs"
		);

		let left = oa::matrix::ones([1])?;
		let right = oa::matrix::ones([1])?;
		assert_eq!(oa::matrix::add(&left, &right)?.read_f32()?, [2.0]);
		Ok(())
	}
);

test_vk!(
	learning_rate_and_early_stop_callbacks_share_the_one_training_lifecycle,
	runtime,
	{
		use oa::ml::LrScheduler as _;

		let weight = oa::Matrix::new_from_f32([1, 1], &[1.0])?;
		let bias = oa::Matrix::new_from_f32([1], &[0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.25)?;
		let schedule = oa::ml::CosineScheduler::new(0.25, 0.05, 4)?;
		let mut scheduler = oa::ml::LearningRateCallback::new(&schedule);
		let mut early_stop = oa::ml::EarlyStoppingCallback::new(1, 0.0, oa::ml::EarlyStopMode::Min)?;
		let loss = oa::Matrix::new_from_f32([], &[1.0])?;
		let summary = {
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					total_steps: 5,
					steps_per_epoch: 1,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_callback(&mut scheduler);
			training.add_callback(&mut early_stop);
			while training.begin_step()? {
				training.complete_step(&loss)?;
			}
			training.finish()?
		};

		assert_eq!(summary.step_count(), 2);
		assert_eq!(optimizer.step_count(), 2);
		assert!(early_stop.should_stop());
		assert_eq!(early_stop.bad_epochs(), 1);
		assert_eq!(early_stop.best(), 1.0);
		assert_eq!(
			optimizer.learning_rate(),
			schedule.learning_rate(summary.step_count() + 1)
		);
		optimizer.set_learning_rate(0.0)?;
		assert_eq!(optimizer.learning_rate(), 0.0);
		assert!(optimizer.set_learning_rate(-0.1).is_err());
		Ok(())
	}
);

test_vk!(
	captured_learning_rate_schedule_matches_eager_parameter_updates,
	runtime,
	{
		fn assert_close(left: &[f32], right: &[f32]) {
			assert_eq!(left.len(), right.len());
			for (index, (left, right)) in left.iter().zip(right).enumerate() {
				assert!(
					(left - right).abs() <= 2.0e-5,
					"parameter {index}: eager {left}, captured {right}"
				);
			}
		}

		let eager_layer = oa::ml::nn::Linear::new_from_matrices(
			oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?,
			oa::Matrix::new_from_f32([2], &[0.0, 0.0])?,
		)?;
		let eager_weight = eager_layer.weight();
		let eager_bias = eager_layer
			.bias()
			.expect("biased Linear is missing its bias");
		let mut eager_optimizer = oa::ml::AdamW::new(eager_layer.parameters(), 0.25)?;
		let eager_schedule = oa::ml::CosineScheduler::new(0.25, 0.05, 4)?;
		let mut eager_scheduler = oa::ml::LearningRateCallback::new(&eager_schedule);
		{
			let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
			let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut eager_optimizer,
				oa::ml::TrainingConfig {
					total_steps: 4,
					batch_size: 2,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_callback(&mut eager_scheduler);
			while training.begin_step()? {
				training.zero_grad();
				let tape = oa::ml::GradientTape::new();
				let logits = eager_layer.forward(&input)?;
				let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
				tape.backward(&loss)?;
				training.complete_step(&loss)?;
			}
			training.finish()?;
		}

		let captured_layer = oa::ml::nn::Linear::new_from_matrices(
			oa::Matrix::new_from_f32([2, 2], &[0.2, -0.1, -0.3, 0.4])?,
			oa::Matrix::new_from_f32([2], &[0.0, 0.0])?,
		)?;
		let captured_weight = captured_layer.weight();
		let captured_bias = captured_layer
			.bias()
			.expect("biased Linear is missing its bias");
		let mut captured_optimizer = oa::ml::AdamW::new(captured_layer.parameters(), 0.25)?;
		let captured_schedule = oa::ml::CosineScheduler::new(0.25, 0.05, 4)?;
		let mut captured_scheduler = oa::ml::LearningRateCallback::new(&captured_schedule);
		{
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut captured_optimizer,
				oa::ml::TrainingConfig {
					total_steps: 4,
					batch_size: 2,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_callback(&mut captured_scheduler);
			loop {
				let ran = training.step(
					|| {
						Ok((
							oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?,
							oa::Matrix::new_from_slice([2], &[0_u32, 1])?,
						))
					},
					|(input, targets)| {
						let tape = oa::ml::GradientTape::new();
						let logits = captured_layer.forward(&input)?;
						let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
						tape.backward(&loss)?;
						Ok(loss)
					},
				)?;
				if !ran {
					break;
				}
			}
			assert!(training.training_program().is_some());
			training.finish()?;
		}

		assert_eq!(eager_optimizer.step_count(), 4);
		assert_eq!(captured_optimizer.step_count(), 4);
		assert_eq!(
			eager_optimizer.learning_rate(),
			captured_optimizer.learning_rate()
		);
		assert_close(
			&eager_weight.data().read_f32()?,
			&captured_weight.data().read_f32()?,
		);
		assert_close(
			&eager_bias.data().read_f32()?,
			&captured_bias.data().read_f32()?,
		);
		Ok(())
	}
);

test_vk!(
	csv_callback_writes_one_exact_row_per_completed_step,
	runtime,
	{
		use std::time::{SystemTime, UNIX_EPOCH};

		let unique = SystemTime::now()
			.duration_since(UNIX_EPOCH)
			.expect("system clock precedes Unix epoch")
			.as_nanos();
		let path =
			std::env::temp_dir().join(format!("oars-training-{}-{unique}.csv", std::process::id()));
		let weight = oa::Matrix::new_from_f32([1, 1], &[1.0])?;
		let bias = oa::Matrix::new_from_f32([1], &[0.0])?;
		let layer = oa::ml::nn::Linear::new_from_matrices(weight, bias)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.1)?;
		let mut logger = oa::ml::CsvLoggerCallback::new(&path);
		assert_eq!(logger.path(), path);
		let loss = oa::Matrix::new_from_f32([], &[0.5])?;
		{
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					total_steps: 2,
					steps_per_epoch: 1,
					batch_size: 4,
					sequence_length: 8,
					sequence_unit: "token,utf8".into(),
					source_unit: "byte\"raw".into(),
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_callback(&mut logger);
			while training.begin_step()? {
				training.complete_step(&loss)?;
			}
			training.finish()?;
		}
		let text = std::fs::read_to_string(&path).expect("training CSV must be readable");
		std::fs::remove_file(&path).expect("training CSV cleanup must succeed");
		let lines = text.lines().collect::<Vec<_>>();
		assert_eq!(lines.len(), 3);
		assert!(lines[0].starts_with("epoch,step,batch_size,sequence_length"));
		assert!(lines[1].starts_with("1,1,4,8,"));
		assert!(lines[2].starts_with("2,2,4,8,"));
		assert!(lines[1].contains("\"token,utf8\""));
		assert!(lines[1].contains("\"byte\"\"raw\""));
		Ok(())
	}
);

test_vk!(
	training_fit_counts_partial_batches_and_preserves_callbacks,
	runtime,
	{
		use oa::Matrix;
		use oa::data::{DataLoader, DataLoaderConfig, MatrixDataset};
		use oa::ml::{
			Module, Sgd, Training, TrainingConfig, ValidationCallback, loss, metric, nn::Linear,
		};

		let model = Linear::new_with_seed(1, 1, 0)?;
		let input = Matrix::new_from_slice([5, 1], &[-2.0_f32, -1.0, 0.0, 1.0, 2.0])?;
		let target = Matrix::new_from_slice([5], &[-3.0_f32, -1.0, 1.0, 3.0, 5.0])?;
		let dataset = MatrixDataset::new(input, target)?;
		let mut loader = DataLoader::new(
			&dataset,
			DataLoaderConfig {
				batch_size: 2,
				shuffle: false,
				..Default::default()
			},
		)?;

		let evaluated = Training::evaluate(&model, &mut loader, loss::mse)?;
		let whole_batch = loss::mse(&model.forward(dataset.x())?, &dataset.y().reshape([5, 1])?)?;
		assert_eq!((evaluated.batches, evaluated.samples), (3, 5));
		assert!((evaluated.loss - f64::from(metric::scalar_loss(&whole_batch)?)).abs() < 1e-6);

		let mut optimizer = Sgd::new(model.all_parameters()?, 0.05, 0.0, 0.0)?;
		let mut callbacks = LifecycleRecorder::new();
		let mut eval_loader = DataLoader::new(
			&dataset,
			DataLoaderConfig {
				batch_size: 2,
				shuffle: false,
				..Default::default()
			},
		)?;
		let mut validation = ValidationCallback::new(
			|_| Training::evaluate(&model, &mut eval_loader, loss::mse),
			"validation loss",
			0,
		)?;
		let validation_loss = validation.metric();
		let mut training = Training::new_eager(&runtime, &mut optimizer, TrainingConfig::default())?;
		training.add_callback(&mut callbacks);
		training.add_callback(&mut validation);
		let history = training.fit(&model, &mut loader, 2, loss::mse)?;
		assert_eq!(
			(
				history.snapshot.step_count(),
				history.snapshot.total_samples()
			),
			(6, 10)
		);
		assert_eq!(history.epochs.len(), 2);
		assert!(
			history
				.epochs
				.iter()
				.all(|epoch| (epoch.batches, epoch.samples) == (3, 5))
		);
		assert_eq!((callbacks.train_begin, callbacks.train_end), (1, 1));
		assert_eq!(
			(
				callbacks.epoch_begin,
				callbacks.step_end,
				callbacks.epoch_end
			),
			(2, 6, 2)
		);
		assert!(validation_loss.result() < evaluated.loss);
		assert_eq!(validation.last_result().samples, 5);

		let custom_model = Linear::new_with_seed(1, 1, 0)?;
		let mut custom_optimizer = Sgd::new(custom_model.all_parameters()?, 0.05, 0.0, 0.0)?;
		let mut batch_order = Vec::new();
		let custom_history =
			Training::new_eager(&runtime, &mut custom_optimizer, TrainingConfig::default())?.fit_with(
				2,
				3,
				|epoch, index| {
					batch_order.push((epoch, index));
					if index == 0 {
						loader.reset_epoch(epoch)?;
					}
					loader
						.next_batch()?
						.ok_or_else(|| oa::Error::internal("missing regression batch"))
				},
				|batch| {
					let target = batch
						.y
						.as_ref()
						.ok_or_else(|| oa::Error::internal("missing regression target"))?;
					loss::mse(&custom_model.forward(&batch.x)?, target)
				},
			)?;
		assert_eq!(
			batch_order,
			[(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
		);
		assert_eq!(
			custom_history.snapshot.step_count(),
			history.snapshot.step_count()
		);
		assert_eq!(
			custom_history.snapshot.total_samples(),
			history.snapshot.total_samples()
		);
		assert_eq!(
			custom_model.forward(dataset.x())?.read_f32()?,
			model.forward(dataset.x())?.read_f32()?
		);
		Ok(())
	}
);

test_vk!(
	fit_gradient_accumulation_matches_large_batch_reference,
	runtime,
	{
		use oa::Matrix;
		use oa::data::{DataLoader, DataLoaderConfig};
		use oa::ml::{AdamW, Module, Training, TrainingFitOptions, loss, nn::Linear};

		let x = Matrix::new_from_slice(
			[12, 1],
			&[
				-6.0_f32, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
			],
		)?;
		let labels = vec![0_u32, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
		let weights_of = |model: &Linear| -> oa::Result<Vec<f32>> {
			Ok(
				model
					.all_parameters()?
					.iter()
					.flat_map(|parameter| parameter.data().read_f32().expect("weight readback"))
					.collect(),
			)
		};

		// Reference: one update per six samples, two batches per epoch.
		let reference = {
			let model = Linear::new_with_seed(1, 2, 17)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.02)?;
			let mut train = DataLoader::classification(
				&runtime,
				x.clone(),
				labels.clone(),
				DataLoaderConfig {
					batch_size: 6,
					shuffle: false,
					..DataLoaderConfig::default()
				},
			)?;
			Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?.fit(
				&model,
				&mut train,
				3,
				loss::cross_entropy,
			)?;
			weights_of(&model)?
		};

		// Accumulated: microbatches of two grouped three per update cover the
		// identical sample groups in the identical order.
		let accumulated = {
			let model = Linear::new_with_seed(1, 2, 17)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.02)?;
			let mut train = DataLoader::classification(
				&runtime,
				x.clone(),
				labels.clone(),
				DataLoaderConfig {
					batch_size: 2,
					shuffle: false,
					..DataLoaderConfig::default()
				},
			)?;
			let history = Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?
				.fit_with_options(
					&model,
					&mut train,
					3,
					loss::cross_entropy,
					TrainingFitOptions {
						accumulation_steps: 3,
						..TrainingFitOptions::new()
					},
				)?;
			// Six microbatches per epoch group into exactly two updates.
			assert_eq!(history.epochs[0].batches, 2);
			assert_eq!(history.epochs[0].samples, 12);
			weights_of(&model)?
		};
		assert_eq!(reference.len(), accumulated.len());
		for (expected, actual) in reference.iter().zip(&accumulated) {
			assert!(
				(expected - actual).abs() <= 1.0e-5,
				"accumulated {actual} diverges from large-batch reference {expected}"
			);
		}
		Ok(())
	}
);

test_vk!(
	fit_gradient_accumulation_tail_windows_stay_exact,
	runtime,
	{
		use oa::Matrix;
		use oa::data::{DataLoader, DataLoaderConfig};
		use oa::ml::{AdamW, Module, Training, TrainingFitOptions, loss, nn::Linear};

		// Thirteen samples in microbatches of four: batch tails and window tails
		// coincide, exercising the exact-denominator correction on the ragged end.
		let x = Matrix::new_from_slice(
			[13, 1],
			&[
				-6.0_f32, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
			],
		)?;
		let labels = vec![0_u32, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1];
		let model = Linear::new_with_seed(1, 2, 17)?;
		let mut optimizer = AdamW::new(model.all_parameters()?, 0.02)?;
		let mut train = DataLoader::classification(
			&runtime,
			x,
			labels,
			DataLoaderConfig {
				batch_size: 4,
				shuffle: false,
				..DataLoaderConfig::default()
			},
		)?;
		let history = Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?
			.fit_with_options(
				&model,
				&mut train,
				2,
				loss::cross_entropy,
				TrainingFitOptions {
					accumulation_steps: 2,
					..TrainingFitOptions::new()
				},
			)?;
		// Four microbatches per epoch (4+4+4+1) group into two updates; every
		// sample including the ragged tail lands in sample accounting.
		assert_eq!(history.epochs[0].batches, 2);
		assert_eq!(history.epochs[0].samples, 13);
		assert!(history.epochs.iter().all(|epoch| epoch.loss.is_finite()));
		assert!(model.all_parameters()?.iter().all(|parameter| {
			parameter
				.data()
				.read_f32()
				.expect("readback")
				.iter()
				.all(|v| v.is_finite())
		}));
		Ok(())
	}
);

test_vk!(
	classification_fit_exact_resume_matches_uninterrupted_run,
	runtime,
	{
		use oa::Matrix;
		use oa::data::{DataLoader, DataLoaderConfig};
		use oa::ml::{
			AdamW, CheckpointManager, CheckpointManagerConfig, Module, Training, TrainingFitOptions,
			loss, nn::Linear,
		};

		let x = Matrix::new_from_slice([8, 1], &[-4.0_f32, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])?;
		let labels = vec![0_u32, 0, 0, 0, 1, 1, 1, 1];
		let config = DataLoaderConfig {
			batch_size: 2,
			shuffle: true,
			seed: 42,
			..DataLoaderConfig::default()
		};
		let final_weights = |model: &Linear| -> oa::Result<Vec<f32>> {
			Ok(
				model
					.all_parameters()?
					.iter()
					.flat_map(|parameter| parameter.data().read_f32().expect("weight readback"))
					.collect(),
			)
		};

		// Uninterrupted reference: four epochs in one run.
		let reference = {
			let model = Linear::new_with_seed(1, 2, 17)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.02)?;
			let mut train = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
			Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?.fit(
				&model,
				&mut train,
				4,
				loss::cross_entropy,
			)?;
			final_weights(&model)?
		};

		// Interrupted run: two epochs committed through the manager, then a fresh
		// process-shaped resume — new model, new optimizer, state restored from
		// the checkpoint pair, fitting the remaining budget.
		let directory = std::env::temp_dir().join(format!("oa-exact-resume-{}", std::process::id()));
		let manager_config = CheckpointManagerConfig {
			directory: directory.clone(),
			model_name: "resume".into(),
			..CheckpointManagerConfig::new()
		};
		{
			let model = Linear::new_with_seed(1, 2, 17)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.02)?;
			let mut manager = CheckpointManager::new(&runtime, manager_config.clone())?;
			let mut train = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
			let mut valid = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
			let mut calls = 0_u64;
			let mut validate = || {
				calls += 1;
				let mut report =
					Training::evaluate_supervised(&model, &mut valid, loss::cross_entropy, false)?;
				// Monotone improvement so every epoch-boundary commit writes.
				report.summary.loss = 10.0 - calls as f64;
				Ok(report)
			};
			Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?.fit_with_options(
				&model,
				&mut train,
				2,
				loss::cross_entropy,
				TrainingFitOptions {
					validation: Some(&mut validate),
					checkpoint: Some((&mut manager, &model)),
					..TrainingFitOptions::new()
				},
			)?;
		}
		let resumed = {
			let model = Linear::new_with_seed(1, 2, 0xffff)?; // overwritten by the restore
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.5)?; // overwritten
			let manager = CheckpointManager::new(&runtime, manager_config)?;
			let restored_step = manager.load_latest_into(&model, &mut optimizer)?;
			let run_state = manager.load_latest_run_state()?;
			assert_eq!(run_state.epoch, 2);
			assert_eq!(run_state.loader_cursor, 0);
			assert_eq!(restored_step, 8); // 2 epochs × 4 batches
			let mut train = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
			let history = Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?
				.fit_with_options(
					&model,
					&mut train,
					4,
					loss::cross_entropy,
					TrainingFitOptions {
						resume: Some(run_state),
						..TrainingFitOptions::new()
					},
				)?;
			// Only the remaining two epochs ran, numbered by their true epoch.
			assert_eq!(history.epochs.len(), 2);
			assert_eq!(history.epochs[0].epoch, 3);
			assert_eq!(history.epochs[1].epoch, 4);
			final_weights(&model)?
		};
		assert_eq!(resumed, reference);
		std::fs::remove_dir_all(&directory).expect("remove resume checkpoint directory");
		Ok(())
	}
);

test_vk!(
	classification_fit_reports_partial_batches_and_restores_best_epoch,
	runtime,
	{
		use oa::Matrix;
		use oa::data::{DataLoader, DataLoaderConfig};
		use oa::ml::{
			AdamW, CheckpointManager, CheckpointManagerConfig, Module, Training, TrainingConfig,
			TrainingFitOptions, loss, nn::Linear,
		};

		let x = Matrix::new_from_slice([5, 1], &[-2.0_f32, -1.0, 0.0, 1.0, 2.0])?;
		let labels = vec![0_u32, 0, 0, 1, 1];
		let config = DataLoaderConfig {
			batch_size: 2,
			shuffle: false,
			..DataLoaderConfig::default()
		};
		let mut train = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
		let mut valid = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
		let mut subset =
			DataLoader::classification_subset(&runtime, x.clone(), 2, labels[2..].to_vec(), config)?;
		let batch = subset.next_batch()?.expect("first subset batch");
		assert_eq!(batch.x.read_f32()?, [0.0, 1.0]);
		assert_eq!(batch.y.expect("subset labels").read::<u32>()?, [0, 1]);
		let tail = subset.next_batch()?.expect("partial subset batch");
		assert_eq!(tail.x.read_f32()?, [2.0]);
		assert!(subset.next_batch()?.is_none());
		let target = Matrix::new_from_slice([5], &labels)?;
		let model = Linear::new_with_seed(1, 2, 17)?;
		let mut optimizer = AdamW::new(model.all_parameters()?, 0.02)?;
		let mut manager = CheckpointManager::new(
			&runtime,
			CheckpointManagerConfig {
				directory: std::env::temp_dir().join(format!("oa-classifier-fit-{}", std::process::id())),
				model_name: "classifier".into(),
				..CheckpointManagerConfig::new()
			},
		)?;
		let mut best_prediction = None;
		let mut calls = 0;
		let mut validate = || {
			let mut report =
				Training::evaluate_supervised(&model, &mut valid, loss::cross_entropy, true)?;
			let logits = model.forward(&x)?;
			let expected = logits.categorical_accuracy_count(&target)?.read::<u32>()?[0];
			assert_eq!(
				(
					report.summary.samples,
					report.summary.batches,
					report.correct
				),
				(5, 3, Some(u64::from(expected)))
			);
			calls += 1;
			// Force the first validation epoch to win to test restoration.
			report.summary.loss = f64::from(calls);
			if calls == 1 {
				best_prediction = Some(logits.read_f32()?);
			}
			Ok(report)
		};
		let run = Training::new(&runtime, &mut optimizer, TrainingConfig::new())?.fit_with_options(
			&model,
			&mut train,
			2,
			loss::cross_entropy,
			TrainingFitOptions {
				categorical_accuracy: true,
				validation: Some(&mut validate),
				checkpoint: Some((&mut manager, &model)),
				..TrainingFitOptions::new()
			},
		)?;
		assert_eq!(run.best_epoch, Some(1));
		assert_eq!(run.snapshot.step_count(), 6);
		assert_eq!(optimizer.step_count(), 3);
		assert_eq!(run.epochs[0].samples, 5);
		assert!(
			run.epochs[0]
				.metrics
				.iter()
				.any(|(name, accuracy)| name == "accuracy" && (0.0..=1.0).contains(accuracy))
		);
		assert_eq!(
			run.epochs[1]
				.validation
				.expect("validation report")
				.summary
				.loss,
			2.0
		);
		assert_eq!(
			model.forward(&x)?.read_f32()?,
			best_prediction.expect("best checkpoint predictions")
		);
		let directory = manager.model_directory();
		assert!(manager.master_path().is_file());
		std::fs::remove_dir_all(directory).expect("remove test checkpoints");
		Ok(())
	}
);

struct CommitRecorder {
	observations: Vec<(String, String, f64)>,
	train_loss_visible_at_epoch_end: Vec<bool>,
}

impl oa::ml::TrainingCallback for CommitRecorder {
	fn on_epoch_end(
		&mut self,
		context: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		// The lifecycle-committed training loss must already be visible.
		self
			.train_loss_visible_at_epoch_end
			.push(context.latest_committed("train", "loss").is_some());
		// Callback commits land in registration order after lifecycle commits.
		context.commit_metric("validation", "loss", 0.5);
		context.commit_metric("train", "accuracy", 0.75);
		for entry in context.committed_metrics() {
			self
				.observations
				.push((entry.split.clone(), entry.name.clone(), entry.value));
		}
		Ok(oa::ml::TrainingControl::Continue)
	}
}

test_vk!(
	committed_metric_bus_orders_lifecycle_before_callback_commits,
	runtime,
	{
		let layer = oa::ml::nn::Linear::new_with_seed(2, 2, 0x5447)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
		let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
		let mut recorder = CommitRecorder {
			observations: Vec::new(),
			train_loss_visible_at_epoch_end: Vec::new(),
		};
		let committed = {
			let mut training = oa::ml::Training::new_eager(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					total_steps: 4,
					steps_per_epoch: 2,
					batch_size: 2,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_callback(&mut recorder);
			while training.begin_step()? {
				training.seal_replay_inputs()?;
				training.zero_grad();
				let tape = oa::ml::GradientTape::new();
				let logits = layer.forward(&input)?;
				let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
				tape.backward(&loss)?;
				training.complete_step(&loss)?;
			}
			let committed: Vec<_> = training.committed_metrics().to_vec();
			training.finish()?;
			committed
		};

		// Two epoch boundaries → two train/loss lifecycle commits, each before
		// the callback's validation/train commits at the same boundary.
		let train_loss_positions: Vec<usize> = committed
			.iter()
			.enumerate()
			.filter(|(_, entry)| entry.split == "train" && entry.name == "loss")
			.map(|(index, _)| index)
			.collect();
		assert_eq!(train_loss_positions.len(), 2);
		assert_eq!(
			train_loss_positions[0], 0,
			"first commit is the lifecycle train loss"
		);
		assert!(committed.iter().all(|entry| entry.epoch >= 1));
		assert_eq!(
			recorder.train_loss_visible_at_epoch_end,
			[true, true],
			"lifecycle train loss must be visible before callbacks fire"
		);
		// Commit order within each boundary: lifecycle commits first — train/loss
		// then the epoch-cadence diagnostics — then validation/loss and
		// train/accuracy in registration order, matching the bus's
		// lifecycle-before-callback contract.
		let first_boundary: Vec<_> = committed
			.iter()
			.filter(|entry| entry.epoch == 1)
			.map(|entry| (entry.split.as_str(), entry.name.as_str()))
			.collect();
		assert_eq!(
			first_boundary,
			[
				("train", "loss"),
				("train", "learning_rate"),
				("train", "capture_fallbacks"),
				("validation", "loss"),
				("train", "accuracy")
			]
		);
		// Epoch isolation: entries carry their own epoch; latest reads hit the
		// final boundary.
		let epoch_two_loss = committed
			.iter()
			.filter(|entry| entry.epoch == 2 && entry.split == "train" && entry.name == "loss")
			.map(|entry| entry.value)
			.collect::<Vec<_>>();
		assert_eq!(epoch_two_loss.len(), 1);
		assert!(epoch_two_loss[0].is_finite());
		Ok(())
	}
);

// ── Bus-native early stopping consumes committed values ─────────────────────

struct StagnantMetricCommit;

impl oa::ml::TrainingCallback for StagnantMetricCommit {
	fn on_epoch_end(
		&mut self,
		context: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		// Never improving: the bus-native monitor must observe exactly this.
		context.commit_metric("validation", "val_loss", 1.0);
		Ok(oa::ml::TrainingControl::Continue)
	}
}

test_vk!(early_stopping_consumes_committed_metric_values, runtime, {
	let layer = oa::ml::nn::Linear::new_with_seed(2, 2, 0x5448)?;
	let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
	let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
	let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
	let mut commit = StagnantMetricCommit;
	let mut early_stop = oa::ml::EarlyStoppingCallback::new_with_committed(
		2,
		0.0,
		oa::ml::EarlyStopMode::Min,
		"validation",
		"val_loss",
	)?;
	let steps = {
		let mut training = oa::ml::Training::new(
			&runtime,
			&mut optimizer,
			oa::ml::TrainingConfig {
				total_steps: 10,
				steps_per_epoch: 1,
				batch_size: 2,
				..oa::ml::TrainingConfig::default()
			},
		)?;
		training.add_callback(&mut commit);
		training.add_callback(&mut early_stop);
		let mut completed = 0_u64;
		loop {
			let input = input.clone();
			let targets = targets.clone();
			let advanced = training.step(
				|| Ok((input.clone(), targets.clone())),
				|(input, targets)| {
					let tape = oa::ml::GradientTape::new();
					let logits = layer.forward(&input)?;
					let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
					tape.backward(&loss)?;
					Ok(loss)
				},
			)?;
			if !advanced {
				break;
			}
			completed = completed.saturating_add(1);
			if completed >= 10 {
				break;
			}
		}
		training.finish()?;
		completed
	};
	// Stagnant at 1.0: first epoch sets the best, two bad epochs follow, so
	// the run stops at epoch 3 rather than running the configured ten.
	assert_eq!(
		steps, 3,
		"bus-native early stopping must consume the committed values"
	);
	assert!(early_stop.should_stop());
	Ok(())
});

// ── AccuracyMetric commits device-counted epoch accuracy ────────────────────

test_vk!(
	accuracy_metric_commits_device_counted_epoch_accuracy,
	runtime,
	{
		let layer = oa::ml::nn::Linear::new_with_seed(2, 2, 0x5449)?;
		let mut optimizer = oa::ml::AdamW::new(layer.parameters(), 0.01)?;
		let mut accuracy = oa::ml::AccuracyMetric::new("accuracy")?;
		let observer = accuracy.observer();
		let committed = {
			let mut training = oa::ml::Training::new(
				&runtime,
				&mut optimizer,
				oa::ml::TrainingConfig {
					total_steps: 4,
					steps_per_epoch: 2,
					batch_size: 2,
					..oa::ml::TrainingConfig::default()
				},
			)?;
			training.add_metric(&mut accuracy);
			for _ in 0..4 {
				let observer = observer.clone();
				let layer = &layer;
				let advanced = training.step(
					|| {
						let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
						let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;
						Ok((input, targets))
					},
					move |(input, targets)| {
						let tape = oa::ml::GradientTape::new();
						let logits = layer.forward(&input)?;
						let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
						tape.backward(&loss)?;
						observer.observe(&logits, &targets)?;
						Ok(loss)
					},
				)?;
				if !advanced {
					break;
				}
			}
			let entries = training.committed_metrics().to_vec();
			training.finish()?;
			entries
		};
		let accuracy_entries: Vec<_> = committed
			.iter()
			.filter(|entry| entry.name == "accuracy")
			.collect();
		assert_eq!(
			accuracy_entries.len(),
			2,
			"one accuracy commit per epoch boundary"
		);
		assert!(accuracy_entries.iter().all(|entry| entry.split == "train"));
		assert!(accuracy_entries.iter().all(|entry| entry.value.is_finite()));
		assert!(
			accuracy_entries
				.iter()
				.all(|entry| (0.0..=1.0).contains(&entry.value)),
			"accuracy is a ratio: {:?}",
			accuracy_entries
		);
		// Loss commits land before accuracy commits at each boundary.
		for epoch in 1..=2_u64 {
			let names: Vec<_> = committed
				.iter()
				.filter(|entry| entry.epoch == epoch)
				.map(|entry| entry.name.as_str())
				.collect();
			let loss_at = names.iter().position(|name| *name == "loss");
			let accuracy_at = names.iter().position(|name| *name == "accuracy");
			assert!(
				loss_at < accuracy_at,
				"epoch {epoch}: loss must commit before accuracy: {names:?}"
			);
		}
		Ok(())
	}
);

// ── Managed fit supplies metric inputs automatically ────────────────────────

struct CommittedAccuracyReader {
	epochs: Vec<Option<f64>>,
}

impl oa::ml::TrainingCallback for CommittedAccuracyReader {
	fn on_epoch_end(
		&mut self,
		context: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		self
			.epochs
			.push(context.latest_committed("train", "accuracy"));
		Ok(oa::ml::TrainingControl::Continue)
	}
}

test_vk!(
	managed_fit_feeds_accuracy_metric_without_user_wiring,
	runtime,
	{
		use oa::data::{DataLoader, DataLoaderConfig};

		let model = oa::ml::nn::Linear::new_with_seed(2, 2, 0x5450)?;
		// Inputs whose correct class is the largest coordinate: an untrained
		// linear layer still produces deterministic, nonzero correctness.
		let input = oa::Matrix::new_from_slice([4, 2], &[3.0_f32, 1.0, 1.0, 3.0, 2.5, 0.5, 0.5, 2.5])?;
		let mut loader = DataLoader::classification(
			&runtime,
			input,
			vec![0_u32, 1, 0, 1],
			DataLoaderConfig {
				batch_size: 2,
				shuffle: false,
				..Default::default()
			},
		)?;
		let mut optimizer = oa::ml::AdamW::new(model.parameters(), 0.01)?;
		let mut accuracy = oa::ml::AccuracyMetric::new("accuracy")?;
		let mut reader = CommittedAccuracyReader { epochs: Vec::new() };
		let mut training =
			oa::ml::Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::default())?;
		training.add_metric(&mut accuracy);
		training.add_callback(&mut reader);
		let _history = training.fit(&model, &mut loader, 2, oa::ml::loss::cross_entropy)?;

		assert_eq!(reader.epochs.len(), 2, "one observation per epoch");
		for (index, value) in reader.epochs.iter().enumerate() {
			let value = value.unwrap_or(f64::NAN);
			assert!(
				value.is_finite() && (0.0..=1.0).contains(&value),
				"epoch {}: managed fit must feed the metric automatically, got {value}",
				index + 1,
			);
		}
		// With these inputs the untrained-argmax correctness is deterministic:
		// rows [3,1]→0 and [1,3]→1 are trivially right even before learning,
		// so a fed metric observes well above zero.
		assert!(
			reader.epochs[0].unwrap_or(0.0) > 0.0,
			"epoch 1 accuracy must reflect fed batches: {:?}",
			reader.epochs,
		);
		Ok(())
	}
);

test_vk!(
	classification_fit_exact_resume_survives_a_fresh_process_owner,
	runtime,
	{
		use oa::Matrix;
		use oa::data::{DataLoader, DataLoaderConfig};
		use oa::ml::{
			AdamW, CheckpointManager, CheckpointManagerConfig, Module, Training, TrainingFitOptions,
			loss, nn::Linear,
		};

		// §3 exit gate, process-boundary half: the interrupted half of the run
		// commits through the manager in this process; a *fresh child process*
		// re-invoking this same test with OA_RESUME_CHILD set performs the
		// restore and the remaining epochs, proving the serialized artifact
		// pair carries sufficient state with no reliance on the interrupting
		// process's live objects. The child writes its final weights beside
		// the checkpoints; the parent compares them against the uninterrupted
		// reference bitwise.
		// The directory is pinned by the parent and handed to the child
		// through the environment — the child cannot derive it from its own
		// process id.
		let directory = std::env::var_os("OA_RESUME_DIR")
			.map(std::path::PathBuf::from)
			.unwrap_or_else(|| {
				std::env::temp_dir().join(format!("oa-fresh-resume-{}", std::process::id()))
			});
		let x = Matrix::new_from_slice([8, 1], &[-4.0_f32, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])?;
		let labels = vec![0_u32, 0, 0, 0, 1, 1, 1, 1];
		let config = DataLoaderConfig {
			batch_size: 2,
			shuffle: true,
			seed: 42,
			..DataLoaderConfig::default()
		};
		let final_weights = |model: &Linear| -> oa::Result<Vec<f32>> {
			Ok(
				model
					.all_parameters()?
					.iter()
					.flat_map(|parameter| parameter.data().read_f32().expect("weight readback"))
					.collect(),
			)
		};

		if std::env::var_os("OA_RESUME_CHILD").is_some() {
			// Child phase: restore purely from the serialized pair and finish
			// the budget, then persist the outcome for the parent.
			let manager_config = CheckpointManagerConfig {
				directory: directory.clone(),
				model_name: "resume".into(),
				..CheckpointManagerConfig::new()
			};
			let model = Linear::new_with_seed(1, 2, 0xffff)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.5)?;
			let manager = CheckpointManager::new(&runtime, manager_config)?;
			manager.load_latest_into(&model, &mut optimizer)?;
			let run_state = manager.load_latest_run_state()?;
			let mut train = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
			Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?.fit_with_options(
				&model,
				&mut train,
				4,
				loss::cross_entropy,
				TrainingFitOptions {
					resume: Some(run_state),
					..TrainingFitOptions::new()
				},
			)?;
			let bytes: Vec<u8> = final_weights(&model)?
				.iter()
				.flat_map(|value| value.to_le_bytes())
				.collect();
			std::fs::write(directory.join("child-final.bin"), bytes).expect("write child final weights");
			return Ok(());
		}

		// Parent phase: uninterrupted reference plus the interrupted half.
		let reference = {
			let model = Linear::new_with_seed(1, 2, 17)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.02)?;
			let mut train = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
			Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?.fit(
				&model,
				&mut train,
				4,
				loss::cross_entropy,
			)?;
			final_weights(&model)?
		};
		let manager_config = CheckpointManagerConfig {
			directory: directory.clone(),
			model_name: "resume".into(),
			..CheckpointManagerConfig::new()
		};
		{
			let model = Linear::new_with_seed(1, 2, 17)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.02)?;
			let mut manager = CheckpointManager::new(&runtime, manager_config)?;
			let mut train = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
			let mut valid = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
			let mut calls = 0_u64;
			let mut validate = || {
				calls += 1;
				let mut report =
					Training::evaluate_supervised(&model, &mut valid, loss::cross_entropy, false)?;
				report.summary.loss = 10.0 - calls as f64;
				Ok(report)
			};
			Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?.fit_with_options(
				&model,
				&mut train,
				2,
				loss::cross_entropy,
				TrainingFitOptions {
					validation: Some(&mut validate),
					checkpoint: Some((&mut manager, &model)),
					..TrainingFitOptions::new()
				},
			)?;
		}

		// Fresh process owner: re-invoke this exact test in a child.
		let executable = std::env::current_exe().expect("test binary path");
		let mut command = std::process::Command::new(executable);
		command
			.arg("training_lifecycle::classification_fit_exact_resume_survives_a_fresh_process_owner")
			.arg("--exact")
			.arg("--ignored")
			.arg("--nocapture")
			.env("OA_RESUME_CHILD", "1")
			.env("OA_RESUME_DIR", &directory);
		if let Ok(index) = std::env::var("OA_TEST_DEVICE_INDEX") {
			command.env("OA_TEST_DEVICE_INDEX", index);
		}
		let status = command.status().expect("spawn resume child");
		assert!(status.success(), "fresh-process resume child failed");
		let bytes = std::fs::read(directory.join("child-final.bin")).expect("read child weights");
		let (chunks, _) = bytes.as_chunks::<4>();
		let child: Vec<f32> = chunks
			.iter()
			.map(|chunk| f32::from_le_bytes(*chunk))
			.collect();
		assert_eq!(
			child, reference,
			"fresh-process resumed weights must bitwise match the uninterrupted run"
		);
		std::fs::remove_dir_all(&directory).expect("remove resume checkpoint directory");
		Ok(())
	}
);

test_vk!(
	dropout_fit_exact_resume_and_criteria_survive_fresh_process,
	runtime,
	{
		use std::rc::Rc;

		use oa::Matrix;
		use oa::data::{DataLoader, DataLoaderConfig};
		use oa::ml::{
			AdamW, CheckpointCriteriaState, CheckpointManager, CheckpointManagerConfig, Module,
			ModuleRegistry, RngStreamPosition, Training, TrainingFitOptions, loss,
			nn::{Dropout, Linear},
			restore_rng_states,
		};

		struct DropoutClassifier {
			fc1: Rc<Linear>,
			drop: Rc<Dropout>,
			fc2: Rc<Linear>,
			registry: ModuleRegistry,
		}

		impl DropoutClassifier {
			fn new(seed: u64) -> oa::Result<Self> {
				let fc1 = Rc::new(Linear::new_with_seed(2, 6, seed)?);
				let drop = Rc::new(Dropout::new_with_seed(0.5, 99)?);
				let fc2 = Rc::new(Linear::new_with_seed(6, 2, seed.wrapping_add(1))?);
				let mut registry = ModuleRegistry::new();
				registry.register_module("fc1", Rc::clone(&fc1) as Rc<dyn Module>)?;
				registry.register_module("drop", Rc::clone(&drop) as Rc<dyn Module>)?;
				registry.register_module("fc2", Rc::clone(&fc2) as Rc<dyn Module>)?;
				Ok(Self {
					fc1,
					drop,
					fc2,
					registry,
				})
			}
		}

		impl Module for DropoutClassifier {
			fn forward(&self, input: &Matrix) -> oa::Result<Matrix> {
				let hidden = self.fc1.forward(input)?;
				let hidden = self.drop.forward(&hidden)?;
				self.fc2.forward(&hidden)
			}

			fn registry(&self) -> &ModuleRegistry {
				&self.registry
			}
		}

		let directory = std::env::var_os("OA_DROPOUT_RESUME_DIR")
			.map(std::path::PathBuf::from)
			.unwrap_or_else(|| {
				std::env::temp_dir().join(format!("oa-dropout-fresh-resume-{}", std::process::id()))
			});
		let x = Matrix::new_from_slice(
			[8, 2],
			&[
				-2.0_f32, 0.5, -1.5, 0.25, -1.0, -0.5, -0.5, 0.75, 0.5, -0.75, 1.0, 0.5, 1.5, -0.25, 2.0,
				-0.5,
			],
		)?;
		let labels = vec![0_u32, 0, 0, 0, 1, 1, 1, 1];
		let config = DataLoaderConfig {
			batch_size: 2,
			shuffle: true,
			seed: 42,
			..DataLoaderConfig::default()
		};
		let weights_of = |model: &DropoutClassifier| -> oa::Result<Vec<f32>> {
			Ok(
				model
					.all_parameters()?
					.iter()
					.flat_map(|parameter| parameter.data().read_f32().expect("weight readback"))
					.collect(),
			)
		};
		let manager_config = CheckpointManagerConfig {
			directory: directory.clone(),
			model_name: "dropout_resume".into(),
			..CheckpointManagerConfig::new()
		};

		if std::env::var_os("OA_DROPOUT_RESUME_CHILD").is_some() {
			// 1) Resume epochs 3..=4 without restore-best to prove every Dropout
			// mask in epochs 3 and 4 matches the uninterrupted run bitwise.
			{
				let model = DropoutClassifier::new(0xffff)?;
				let mut optimizer = AdamW::new(model.all_parameters()?, 0.5)?;
				let manager = CheckpointManager::new(&runtime, manager_config.clone())?;
				let step = manager.load_latest_into(&model, &mut optimizer)?;
				let run_state = manager.load_latest_run_state()?;
				assert_eq!(step, 8);
				assert_eq!(run_state.epoch, 2);
				assert_eq!(run_state.loader_cursor, 0);
				assert_eq!(
					run_state.rng_states,
					vec![RngStreamPosition {
						path: "drop.draw".to_owned(),
						draw: 8,
					}]
				);
				assert_eq!(
					run_state.checkpoint,
					Some(CheckpointCriteriaState {
						best_metric: 1.5,
						best_epoch: Some(1),
					})
				);
				// Fail closed when RNG stream paths do not match the model.
				assert!(
					restore_rng_states(
						&model,
						&[RngStreamPosition {
							path: "wrong.draw".to_owned(),
							draw: 8,
						}],
					)
					.is_err()
				);
				let mut train = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
				Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?.fit_with_options(
					&model,
					&mut train,
					4,
					loss::cross_entropy,
					TrainingFitOptions {
						resume: Some(run_state),
						..TrainingFitOptions::new()
					},
				)?;
				let bytes: Vec<u8> = weights_of(&model)?
					.iter()
					.flat_map(|value| value.to_le_bytes())
					.collect();
				std::fs::write(directory.join("child-epoch4.bin"), bytes)
					.expect("write child epoch4 weights");
			}

			// 2) Resume epochs 3..=4 WITH checkpoint + validation where epochs 3 and 4
			// never beat epoch 1's 1.5; fit must retain best_epoch == Some(1) and
			// restore epoch 1's master weights at train end.
			{
				let model = DropoutClassifier::new(0xeeee)?;
				let mut optimizer = AdamW::new(model.all_parameters()?, 0.5)?;
				let mut manager = CheckpointManager::new(&runtime, manager_config)?;
				manager.load_latest_into(&model, &mut optimizer)?;
				let run_state = manager.load_latest_run_state()?;
				let mut train = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
				let mut valid = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
				let losses = [2.4, 2.6];
				let mut calls = 0_usize;
				let mut validate = || {
					let mut report =
						Training::evaluate_supervised(&model, &mut valid, loss::cross_entropy, false)?;
					report.summary.loss = losses[calls];
					calls += 1;
					Ok(report)
				};
				let history = Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?
					.fit_with_options(
						&model,
						&mut train,
						4,
						loss::cross_entropy,
						TrainingFitOptions {
							validation: Some(&mut validate),
							checkpoint: Some((&mut manager, &model)),
							resume: Some(run_state),
							..TrainingFitOptions::new()
						},
					)?;
				assert_eq!(history.best_epoch, Some(1));
				assert_eq!(manager.best_metric(), 1.5);
				let bytes: Vec<u8> = weights_of(&model)?
					.iter()
					.flat_map(|value| value.to_le_bytes())
					.collect();
				std::fs::write(directory.join("child-best.bin"), bytes)
					.expect("write child restored best weights");
			}
			return Ok(());
		}

		// Reference uninterrupted 4-epoch run (no restore-best): final epoch-4 weights.
		let reference_epoch4 = {
			let model = DropoutClassifier::new(17)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.02)?;
			let mut train = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
			Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?.fit(
				&model,
				&mut train,
				4,
				loss::cross_entropy,
			)?;
			weights_of(&model)?
		};

		// Reference epoch-1 best weights.
		let reference_epoch1 = {
			let model = DropoutClassifier::new(17)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.02)?;
			let mut train = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
			Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?.fit(
				&model,
				&mut train,
				1,
				loss::cross_entropy,
			)?;
			weights_of(&model)?
		};

		// Interrupted first half: epoch 1 improves (1.5), epoch 2 does NOT improve (2.5).
		// Managed fit still commits epoch 2's incremental + .runstate while keeping
		// epoch 1 as master and recording best_epoch == Some(1), best_metric == 1.5.
		{
			let model = DropoutClassifier::new(17)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.02)?;
			let mut manager = CheckpointManager::new(&runtime, manager_config)?;
			let mut train = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
			let mut valid = DataLoader::classification(&runtime, x.clone(), labels.clone(), config)?;
			let losses = [1.5, 2.5];
			let mut calls = 0_usize;
			let mut validate = || {
				let mut report =
					Training::evaluate_supervised(&model, &mut valid, loss::cross_entropy, false)?;
				report.summary.loss = losses[calls];
				calls += 1;
				Ok(report)
			};
			let history = Training::new(&runtime, &mut optimizer, oa::ml::TrainingConfig::new())?
				.fit_with_options(
					&model,
					&mut train,
					2,
					loss::cross_entropy,
					TrainingFitOptions {
						validation: Some(&mut validate),
						checkpoint: Some((&mut manager, &model)),
						..TrainingFitOptions::new()
					},
				)?;
			assert_eq!(history.best_epoch, Some(1));
		}

		let executable = std::env::current_exe().expect("test binary path");
		let mut command = std::process::Command::new(executable);
		command
			.arg("training_lifecycle::dropout_fit_exact_resume_and_criteria_survive_fresh_process")
			.arg("--exact")
			.arg("--ignored")
			.arg("--nocapture")
			.env("OA_DROPOUT_RESUME_CHILD", "1")
			.env("OA_DROPOUT_RESUME_DIR", &directory);
		if let Ok(index) = std::env::var("OA_TEST_DEVICE_INDEX") {
			command.env("OA_TEST_DEVICE_INDEX", index);
		}
		let status = command.status().expect("spawn dropout resume child");
		assert!(
			status.success(),
			"fresh-process dropout resume child failed"
		);

		let read_f32s = |name: &str| -> Vec<f32> {
			let bytes = std::fs::read(directory.join(name)).expect("read child weights");
			let (chunks, _) = bytes.as_chunks::<4>();
			chunks
				.iter()
				.map(|chunk| f32::from_le_bytes(*chunk))
				.collect()
		};
		assert_eq!(
			read_f32s("child-epoch4.bin"),
			reference_epoch4,
			"resumed Dropout fit weights must bitwise match uninterrupted 4-epoch run"
		);
		assert_eq!(
			read_f32s("child-best.bin"),
			reference_epoch1,
			"resumed fit must restore epoch-1 best weights when later epochs do not improve"
		);
		std::fs::remove_dir_all(&directory).expect("remove dropout resume directory");
		Ok(())
	}
);

// ── Shared history bus feeds CSV & Summary sinks + separated update clocks ──

struct ValidationAccuracyCommit;

impl oa::ml::TrainingCallback for ValidationAccuracyCommit {
	fn on_epoch_end(
		&mut self,
		context: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		let value = 0.5 + 0.25 * context.snapshot().epoch() as f64;
		context.commit_metric("validation", "accuracy", value);
		Ok(oa::ml::TrainingControl::Continue)
	}
}

test_vk!(
	shared_history_bus_feeds_csv_and_summary_sinks_and_separates_update_clocks,
	runtime,
	{
		use oa::Matrix;
		use oa::ml::{
			AdamW, CsvLoggerCallback, GradientTape, Module, SummaryCallback, Training, TrainingConfig,
			loss, nn::Linear, optim::GradScaler,
		};

		let directory = std::env::temp_dir().join(format!("oa-slice-c-sinks-{}", std::process::id()));
		std::fs::create_dir_all(&directory).expect("create temp sink directory");
		let step_csv = directory.join("steps.csv");
		let metrics_csv = directory.join("metrics.csv");

		let model = Linear::new_with_seed(2, 2, 0x5451)?;
		let params = model.all_parameters()?;
		let mut optimizer = AdamW::new(params.clone(), 0.01)?;
		let mut scaler = GradScaler::with_config(16.0, 2.0, 0.5, 2)?;

		let mut val_commit = ValidationAccuracyCommit;
		let mut csv = CsvLoggerCallback::new(&step_csv).with_metrics_path(&metrics_csv);
		let mut summary = SummaryCallback::new();
		assert_eq!(csv.metrics_path(), Some(metrics_csv.as_path()));

		let input = Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
		let targets = Matrix::new_from_slice([2], &[0_u32, 1])?;

		let config = TrainingConfig {
			total_steps: 4,
			steps_per_epoch: 2,
			batch_size: 2,
			..TrainingConfig::default()
		};
		let (terminal, committed) = {
			let mut training = Training::new(&runtime, &mut optimizer, config.clone())?;
			// Register validation commit before sinks so both sinks observe it on
			// the shared history bus at the same epoch boundary.
			training.add_callback(&mut val_commit);
			training.add_callback(&mut csv);
			training.add_callback(&mut summary);

			let mut stepped_flags = Vec::new();
			for step_idx in 0..4_usize {
				assert!(training.begin_step()?);
				training.zero_grad();
				let tape = GradientTape::new();
				let logits = model.forward(&input)?;
				let loss_val = loss::cross_entropy(&logits, &targets)?;
				let scaled = if step_idx == 2 {
					// Step 3 (first step of epoch 2): induce an authentic non-finite
					// gradient so GradScaler detects overflow on device and skips the update.
					scaler.scale_loss(&loss_val)?.scale(1.0e38_f32)?
				} else {
					scaler.scale_loss(&loss_val)?
				};
				tape.backward(&scaled)?;
				let check = scaler.unscale_gradients(&params)?;
				let stepped = training.complete_step_scaled(&loss_val, &check, &mut scaler)?;
				stepped_flags.push(stepped);
			}
			assert_eq!(stepped_flags, vec![true, true, false, true]);
			let committed = training.committed_metrics().to_vec();
			let terminal = training.finish()?;
			(terminal, committed)
		};

		// Separated clocks: 4 data steps / attempted updates, 3 applied, 1 skipped.
		assert_eq!(terminal.step_count(), 4);
		assert_eq!(terminal.attempted_updates(), 4);
		assert_eq!(terminal.applied_updates(), 3);
		assert_eq!(terminal.skipped_updates(), 1);
		assert_eq!(optimizer.step_count(), 3);

		// Epoch 1 had 0 skips so skipped_updates was not emitted; epoch 2 had 1 skip.
		assert!(
			!committed
				.iter()
				.any(|m| m.epoch == 1 && m.split == "train" && m.name == "skipped_updates")
		);
		let skipped_entry = committed
			.iter()
			.find(|m| m.epoch == 2 && m.split == "train" && m.name == "skipped_updates")
			.expect("epoch 2 must commit train/skipped_updates on the shared bus");
		assert_eq!(skipped_entry.value, 1.0);

		// Companion metrics CSV streams committed_metrics() verbatim without re-deriving.
		let step_text = std::fs::read_to_string(&step_csv).expect("read step CSV");
		assert_eq!(step_text.lines().count(), 5, "header + 4 completed steps");
		let metrics_text = std::fs::read_to_string(&metrics_csv).expect("read metrics CSV");
		let lines: Vec<&str> = metrics_text.lines().collect();
		assert_eq!(lines[0], "epoch,step,split,name,value");
		assert_eq!(lines.len(), committed.len() + 1);
		for (line, entry) in lines[1..].iter().zip(&committed) {
			let expected = format!(
				"{},{},{},{},{}",
				entry.epoch, entry.step, entry.split, entry.name, entry.value
			);
			assert_eq!(*line, expected);
		}

		// SummaryCallback reads the shared history bus and reports separated update clocks.
		let summary_metrics = summary.committed_metrics();
		assert!(summary_metrics.iter().any(|m| {
			m.split == "validation" && m.name == "accuracy" && (m.value - 1.0).abs() < 1.0e-12
		}));
		assert!(
			summary_metrics
				.iter()
				.any(|m| m.split == "train" && m.name == "skipped_updates" && m.value == 1.0)
		);
		let report = summary.render_report(terminal, &config);
		assert!(
			report.contains("3 applied / 1 skipped updates"),
			"summary report missing separated update clock:
{report}"
		);
		assert!(
			report.contains("Metrics:") && report.contains("validation/accuracy"),
			"summary report missing committed bus metrics:
{report}"
		);

		std::fs::remove_dir_all(&directory).expect("remove temp sink directory");
		Ok(())
	}
);

test_vk!(
	automatic_step_after_nonzero_initial_step_rebinds_varying_inputs,
	runtime,
	{
		use oa::Matrix;
		use oa::ml::{AdamW, GradientTape, Module, Training, TrainingConfig, loss, nn::Linear};

		let batches: [([f32; 4], [f32; 4]); 6] = [
			([1.0, 0.2, -0.5, 0.8], [0.5, -0.3, 0.2, 0.9]),
			([-0.7, 1.3, 0.4, -0.2], [-0.8, 0.6, -0.4, 0.1]),
			([0.3, -0.9, 1.1, 0.5], [1.2, 0.4, -0.7, -0.5]),
			([-1.2, -0.4, 0.9, 1.0], [-0.2, -1.1, 0.8, 0.3]),
			([0.6, 0.8, -1.3, 0.1], [0.9, -0.6, 0.5, -1.0]),
			([-0.2, 0.5, 0.7, -1.4], [-0.5, 1.0, -0.9, 0.7]),
		];

		// Reference eager run over the exact same 6 varying batches.
		let eager_model = Linear::new_with_seed(2, 2, 0x7E57_u64)?;
		let mut eager_opt = AdamW::new(eager_model.all_parameters()?, 0.05)?;
		let mut eager_losses = Vec::with_capacity(batches.len());
		for (x_data, y_data) in &batches {
			eager_opt.zero_grad();
			let x = Matrix::new_from_slice_on(&runtime, [2, 2], x_data)?;
			let y = Matrix::new_from_slice_on(&runtime, [2, 2], y_data)?;
			let tape = GradientTape::new();
			let pred = eager_model.forward(&x)?;
			let l = loss::mse(&pred, &y)?;
			tape.backward(&l)?;
			eager_opt.step()?;
			eager_losses.push(l.read_f32()?[0]);
		}
		let eager_weight = eager_model.weight().data().read_f32()?;

		// Resumed automatic captured Training (`initial_step = 4`) must run one
		// local eager warm-up step before sealing stable-resource replay inputs,
		// then capture and rebind fresh inputs on every subsequent replayed step.
		let resumed_model = Linear::new_with_seed(2, 2, 0x7E57_u64)?;
		let mut resumed_opt = AdamW::new(resumed_model.all_parameters()?, 0.05)?;
		let mut training = Training::new(
			&runtime,
			&mut resumed_opt,
			TrainingConfig {
				initial_step: 4,
				total_steps: 10,
				batch_size: 2,
				..TrainingConfig::default()
			},
		)?;
		let mut resumed_losses = Vec::with_capacity(batches.len());
		for (x_data, y_data) in &batches {
			let continued = training.step(
				|| {
					Ok((
						Matrix::new_from_slice_on(&runtime, [2, 2], x_data)?,
						Matrix::new_from_slice_on(&runtime, [2, 2], y_data)?,
					))
				},
				|(x, y)| {
					let tape = GradientTape::new();
					let pred = resumed_model.forward(&x)?;
					let l = loss::mse(&pred, &y)?;
					tape.backward(&l)?;
					Ok(l)
				},
			)?;
			assert!(continued);
			resumed_losses.push(
				training
					.snapshot()
					.last_loss()
					.expect("completed step records loss"),
			);
		}
		assert_eq!(training.program_capture_fallback_count(), 0);
		let diagnostics = training
			.training_program()
			.expect("resumed automatic training captures a program")
			.diagnostics();
		assert_eq!(diagnostics.command_cache_hit_count(), 5);
		let terminal = training.finish()?;
		assert_eq!(terminal.step_count(), 10);

		for (step, (got, want)) in resumed_losses.iter().zip(&eager_losses).enumerate() {
			assert!(
				(got - want).abs() < 1.0e-5,
				"resumed step {step} loss mismatch: got {got}, want {want}"
			);
		}
		let resumed_weight = resumed_model.weight().data().read_f32()?;
		for (i, (got, want)) in resumed_weight.iter().zip(&eager_weight).enumerate() {
			assert!(
				(got - want).abs() < 1.0e-5,
				"resumed weight[{i}] mismatch: got {got}, want {want}"
			);
		}
		Ok(())
	}
);
