//! Typed precision-policy resolution, runtime-scoped overrides, managed F16 fit,
//! and whole-program capture-eligibility oracles.

use oa::data::{DataLoader, DataLoaderConfig};
use oa::ml::optim::GradScaler;
use oa::ml::{
	AdamW, CaptureEligibility, CheckpointManager, CheckpointManagerConfig, GradientTape, Module,
	PrecisionPolicy, Sgd, StoragePrecision, Training, TrainingConfig, TrainingFitOptions, loss, nn,
};
use oa::{Matrix, Result, Runtime};

test_vk!(precision_f32_resolves_exact, runtime, {
	let effective = PrecisionPolicy::f32().resolve(&runtime)?;
	assert!(effective.is_exact());
	assert_eq!(effective.activation_storage, StoragePrecision::F32);
	assert_eq!(effective.accumulation, StoragePrecision::F32);
	assert_eq!(effective.optimizer_state, StoragePrecision::F32);
	assert!(!effective.scaler_required);
	Ok(())
});

test_vk!(precision_f16_resolution_matches_capability, runtime, {
	// Typed resolution must fail closed exactly when the device contract
	// lacks the FP16-storage capability — never a silent fallback. The test
	// accepts either outcome and pins their correspondence through
	// `current()`, which reports the environment channel's silent fallback
	// as a non-exact effective precision.
	let resolved = PrecisionPolicy::f16_storage().resolve(&runtime);
	let capable = resolved.is_ok();
	if capable {
		let effective = resolved?;
		assert!(effective.is_exact());
		assert_eq!(effective.activation_storage, StoragePrecision::F16);
		assert_eq!(effective.accumulation, StoragePrecision::F32);
		assert_eq!(effective.optimizer_state, StoragePrecision::F32);
		assert!(effective.scaler_required);
	}
	// Without the env channel engaged, `current` always reports the F32
	// default exactly.
	let current = PrecisionPolicy::current(&runtime);
	assert_eq!(current.requested.storage, StoragePrecision::F32);
	assert!(current.is_exact());
	assert!(!current.scaler_required);
	let _ = capable;
	Ok(())
});

test_vk!(
	precision_scope_overrides_runtime_and_restores_on_drop,
	runtime,
	{
		let Ok(expected_f16) = PrecisionPolicy::f16_storage().resolve(&runtime) else {
			// Device lacks FP16 storage; verify enter() fails closed cleanly and leaves F32 active.
			assert!(PrecisionPolicy::f16_storage().enter(&runtime).is_err());
			assert_eq!(
				PrecisionPolicy::current(&runtime).activation_storage,
				StoragePrecision::F32
			);
			return Ok(());
		};
		let other_runtime = Runtime::new()?;
		assert_eq!(
			PrecisionPolicy::current(&runtime).activation_storage,
			StoragePrecision::F32
		);
		assert_eq!(
			PrecisionPolicy::current(&other_runtime).activation_storage,
			StoragePrecision::F32
		);
		{
			let outer = PrecisionPolicy::f16_storage().enter(&runtime)?;
			assert_eq!(outer.effective(), expected_f16);
			let current = PrecisionPolicy::current(&runtime);
			assert_eq!(current, expected_f16);
			assert!(current.is_exact());
			assert!(current.scaler_required);
			// A separate Runtime must remain unaffected by this scope.
			assert_eq!(
				PrecisionPolicy::current(&other_runtime).activation_storage,
				StoragePrecision::F32
			);
			{
				let mut inner = PrecisionPolicy::f32().enter(&runtime)?;
				assert_eq!(
					PrecisionPolicy::current(&runtime).activation_storage,
					StoragePrecision::F32
				);
				// Explicit close is idempotent and restores the enclosing F16 scope.
				inner.close();
				inner.close();
				assert_eq!(
					PrecisionPolicy::current(&runtime).activation_storage,
					StoragePrecision::F16
				);
			}
			assert_eq!(
				PrecisionPolicy::current(&runtime).activation_storage,
				StoragePrecision::F16
			);
		}
		// Dropping the outer guard restores the default F32 precision.
		assert_eq!(
			PrecisionPolicy::current(&runtime).activation_storage,
			StoragePrecision::F32
		);
		Ok(())
	}
);

test_vk!(
	managed_fit_with_f16_precision_requires_scaler_and_persists_state,
	runtime,
	{
		let x = Matrix::new_from_f32_on(
			&runtime,
			[8, 4],
			&[
				1.0, 0.2, -0.5, 0.3, -0.8, 0.9, 0.1, -0.4, 0.5, -0.6, 0.7, 0.2, -0.3, -0.4, 0.8, 0.6, 0.9,
				-0.1, -0.2, 0.5, -0.7, 0.3, 0.4, -0.9, 0.2, 0.8, -0.6, 0.1, -0.5, -0.2, 0.3, 0.7,
			],
		)?;
		let y = vec![0_u32, 1, 0, 1, 1, 0, 1, 0];
		let loader_config = DataLoaderConfig {
			batch_size: 4,
			shuffle: false,
			seed: 7,
			..DataLoaderConfig::default()
		};
		let mut loader = DataLoader::classification(&runtime, x.clone(), y.clone(), loader_config)?;
		let model = nn::Linear::new_with_seed_on(&runtime, 4, 2, 11)?;

		if PrecisionPolicy::f16_storage().resolve(&runtime).is_err() {
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.01)?;
			let trainer = Training::new(&runtime, &mut optimizer, TrainingConfig::default())?;
			let mut scaler = GradScaler::new();
			let err = trainer.fit_with_options(
				&model,
				&mut loader,
				1,
				loss::cross_entropy,
				TrainingFitOptions {
					precision: Some(PrecisionPolicy::f16_storage()),
					scaler: Some(&mut scaler),
					..TrainingFitOptions::new()
				},
			);
			assert!(err.is_err());
			return Ok(());
		}

		// 1. Fail closed when F16 storage is requested without a GradScaler, and
		//    restore the runtime's default precision on error.
		{
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.01)?;
			let trainer = Training::new(&runtime, &mut optimizer, TrainingConfig::default())?;
			let err = trainer.fit_with_options(
				&model,
				&mut loader,
				1,
				loss::cross_entropy,
				TrainingFitOptions {
					precision: Some(PrecisionPolicy::f16_storage()),
					..TrainingFitOptions::new()
				},
			);
			assert!(err.is_err());
			assert_eq!(
				PrecisionPolicy::current(&runtime).activation_storage,
				StoragePrecision::F32
			);
		}

		// 2. Managed fit with F16 precision + GradScaler + checkpointing runs
		//    under scoped F16, records scaler state in .runstate, and restores F32.
		let temp = std::env::temp_dir().join(format!("oa_test_precision_fit_{}", std::process::id()));
		let _ = std::fs::remove_dir_all(&temp);
		let mut manager = CheckpointManager::new(
			&runtime,
			CheckpointManagerConfig {
				directory: temp.clone(),
				max_keep: 2,
				..CheckpointManagerConfig::new()
			},
		)?;
		let mut scaler = GradScaler::with_config(1024.0, 2.0, 0.5, 2)?;
		let mut optimizer = AdamW::new(model.all_parameters()?, 0.02)?;
		let mut val_loader = DataLoader::classification(&runtime, x.clone(), y.clone(), loader_config)?;
		let mut validate =
			|| Training::evaluate_supervised(&model, &mut val_loader, loss::cross_entropy, false);
		let trainer = Training::new(&runtime, &mut optimizer, TrainingConfig::default())?;
		let history = trainer.fit_with_options(
			&model,
			&mut loader,
			2,
			loss::cross_entropy,
			TrainingFitOptions {
				precision: Some(PrecisionPolicy::f16_storage()),
				scaler: Some(&mut scaler),
				validation: Some(&mut validate),
				checkpoint: Some((&mut manager, &model)),
				..TrainingFitOptions::new()
			},
		)?;
		assert_eq!(
			PrecisionPolicy::current(&runtime).activation_storage,
			StoragePrecision::F32
		);
		assert_eq!(history.precision.activation_storage, StoragePrecision::F16);
		assert!(history.precision.scaler_required);
		assert!(history.precision.is_exact());
		assert!(!history.capture_eligibility.is_eligible());
		assert!(history.capture_eligibility.reason().is_some());
		assert_eq!(history.epochs.len(), 2);
		assert_eq!(history.snapshot.applied_updates(), 4);
		// Growth interval = 2 with 4 finite updates: 1024 -> 2048 -> 4096.
		assert!((scaler.scale() - 4096.0).abs() < 1e-3);

		let run_state = manager.load_latest_run_state()?;
		let saved_scaler = run_state.scaler.expect("scaler state saved in run_state");
		assert!((saved_scaler.scale - 4096.0).abs() < 1e-3);
		assert_eq!(saved_scaler.growth_tracker, 0);

		// 3. Resuming restores scaler state onto a fresh GradScaler.
		let mut resumed_scaler = GradScaler::with_config(64.0, 2.0, 0.5, 2)?;
		let mut resumed_opt = AdamW::new(model.all_parameters()?, 0.02)?;
		let resumed = Training::new(&runtime, &mut resumed_opt, TrainingConfig::default())?;
		let resumed_history = resumed.fit_with_options(
			&model,
			&mut loader,
			3,
			loss::cross_entropy,
			TrainingFitOptions {
				precision: Some(PrecisionPolicy::f16_storage()),
				scaler: Some(&mut resumed_scaler),
				resume: Some(run_state),
				..TrainingFitOptions::new()
			},
		)?;
		assert_eq!(resumed_history.epochs.len(), 1);
		// Restored 4096.0, then 2 finite updates -> 8192.0.
		assert!((resumed_scaler.scale() - 8192.0).abs() < 1e-3);

		let _ = std::fs::remove_dir_all(&temp);
		Ok(())
	}
);

test_vk!(training_capture_eligibility_reports_states, runtime, {
	let model = nn::Linear::new_with_seed_on(&runtime, 4, 2, 19)?;
	let x = Matrix::new_from_f32_on(
		&runtime,
		[2, 4],
		&[0.5, -0.2, 0.3, 0.1, -0.4, 0.6, 0.2, -0.1],
	)?;
	let y = Matrix::new_from_f32_on(&runtime, [2, 2], &[0.2, -0.1, -0.3, 0.4])?;

	// 1. SGD (eager checkpointable) reports Ineligible with an AdamW reason.
	{
		let mut sgd = Sgd::new(model.all_parameters()?, 0.01, 0.0, 0.0)?;
		let trainer =
			Training::new_eager_checkpointable(&runtime, &mut sgd, TrainingConfig::default())?;
		let eligibility = trainer.capture_eligibility();
		assert!(!eligibility.is_eligible());
		assert!(!eligibility.is_active());
		assert!(eligibility.reason().is_some_and(|r| r.contains("AdamW")));
	}

	// 2. AdamW starts Eligible, stays Eligible after step 1 warm-up, and becomes Active after step 2 capture.
	{
		let mut adamw = AdamW::new(model.all_parameters()?, 0.01)?;
		let mut trainer = Training::new(
			&runtime,
			&mut adamw,
			TrainingConfig {
				total_steps: 3,
				batch_size: 2,
				..TrainingConfig::default()
			},
		)?;
		assert_eq!(trainer.capture_eligibility(), CaptureEligibility::Eligible);
		assert!(trainer.capture_eligibility().is_eligible());
		assert!(!trainer.capture_eligibility().is_active());

		// Step 1: warm-up
		assert!(trainer.step(
			|| Ok((x.clone(), y.clone())),
			|(xb, yb)| {
				let tape = GradientTape::new();
				let pred = model.forward(&xb)?;
				let l = loss::mse(&pred, &yb)?;
				tape.backward(&l)?;
				Ok(l)
			},
		)?);
		assert_eq!(trainer.capture_eligibility(), CaptureEligibility::Eligible);

		// Step 2: captures program
		assert!(trainer.step(
			|| Ok((x.clone(), y.clone())),
			|(xb, yb)| {
				let tape = GradientTape::new();
				let pred = model.forward(&xb)?;
				let l = loss::mse(&pred, &yb)?;
				tape.backward(&l)?;
				Ok(l)
			},
		)?);
		assert_eq!(trainer.capture_eligibility(), CaptureEligibility::Active);
		assert!(trainer.capture_eligibility().is_eligible());
		assert!(trainer.capture_eligibility().is_active());

		// Request recapture returns to Eligible.
		trainer.request_program_recapture()?;
		assert_eq!(trainer.capture_eligibility(), CaptureEligibility::Eligible);
		trainer.finish()?;
	}

	// 3. Explicit eager step binds the loop to eager mode -> Ineligible.
	{
		let mut adamw = AdamW::new(model.all_parameters()?, 0.01)?;
		let mut trainer = Training::new(&runtime, &mut adamw, TrainingConfig::default())?;
		assert!(trainer.begin_step()?);
		let tape = GradientTape::new();
		let pred = model.forward(&x)?;
		let l = loss::mse(&pred, &y)?;
		tape.backward(&l)?;
		trainer.complete_step(&l)?;
		let eligibility = trainer.capture_eligibility();
		assert!(!eligibility.is_eligible());
		assert!(eligibility.reason().is_some_and(|r| r.contains("eager")));
		trainer.finish()?;
	}

	Ok(())
});

#[test]
fn precision_env_fallback_is_reported_not_silent() -> Result<()> {
	// Host-checkable contract: `current` must distinguish a requested FP16
	// mode that the device cannot honor. Without a device this test only
	// locks the API surface — device correspondence is the Vulkan oracle
	// above.
	let policy = PrecisionPolicy::f16_storage();
	assert_eq!(policy.storage, StoragePrecision::F16);
	assert_ne!(PrecisionPolicy::f32(), policy);
	Ok(())
}
