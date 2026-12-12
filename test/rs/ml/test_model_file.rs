use std::time::SystemTime;

use oa::ml::{Adam, AdamW, Module, ModuleRegistry, Muon, Optimizer, Parameter, Sgd};

struct CheckpointModule {
	registry: ModuleRegistry,
	parameter: Parameter,
}

impl CheckpointModule {
	fn new(_runtime: &oa::Runtime, weight: f32, persistent: u32, scratch: i32) -> oa::Result<Self> {
		let parameter = Parameter::new(
			"value",
			oa::Matrix::new_from_f32([1, 2], &[weight, weight + 1.0])?,
		)?;
		let mut registry = ModuleRegistry::new();
		registry.register_parameter("value", parameter.clone())?;
		registry.register_buffer(
			"alphabet",
			oa::Matrix::new_from_slice([1], &[persistent])?,
			true,
		)?;
		registry.register_buffer(
			"scratch",
			oa::Matrix::new_from_slice([1], &[scratch])?,
			false,
		)?;
		Ok(Self {
			registry,
			parameter,
		})
	}
}

impl Module for CheckpointModule {
	fn forward(&self, input: &oa::Matrix) -> oa::Result<oa::Matrix> {
		Ok(input.clone())
	}

	fn registry(&self) -> &ModuleRegistry {
		&self.registry
	}
}

#[test]
fn run_state_round_trips_and_rejects_corruption() {
	let directory = std::env::temp_dir().join(format!("oars-runstate-{}", std::process::id()));
	std::fs::create_dir_all(&directory).expect("create run state directory");
	let path = directory.join("run.state");
	let state = oa::ml::RunState {
		scaler: Some(oa::ml::optim::GradScalerState {
			scale: 1024.0,
			growth_tracker: 41,
		}),
		..oa::ml::RunState::new(7, 13)
	};
	oa::ml::save_run_state(&path, &state).expect("save run state");
	let loaded = oa::ml::load_run_state(&path).expect("load run state");
	assert_eq!(loaded, state);
	// Scaler-free runs round-trip the absent state, not a zeroed one.
	let bare = oa::ml::RunState {
		scaler: None,
		..state
	};
	oa::ml::save_run_state(&path, &bare).expect("save bare");
	assert_eq!(oa::ml::load_run_state(&path).expect("load bare"), bare);
	// Corruption fails closed: magic, truncation, and trailing bytes all reject.
	let good = std::fs::read(&path).expect("read committed bytes");
	let mut bad_magic = good.clone();
	bad_magic[0] ^= 0xff;
	std::fs::write(&path, &bad_magic).expect("write bad magic");
	assert!(oa::ml::load_run_state(&path).is_err());
	std::fs::write(&path, &good[..good.len() - 1]).expect("write truncated");
	assert!(oa::ml::load_run_state(&path).is_err());
	let mut extended = good.clone();
	extended.push(0);
	std::fs::write(&path, &extended).expect("write extended");
	assert!(oa::ml::load_run_state(&path).is_err());
	std::fs::remove_dir_all(&directory).expect("remove run state directory");
}

#[test]
fn run_state_commit_leaves_no_temporary_file() {
	let directory = std::env::temp_dir().join(format!("oars-runstate-atomic-{}", std::process::id()));
	std::fs::create_dir_all(&directory).expect("create directory");
	let path = directory.join("run.state");
	let state = oa::ml::RunState::new(0, 0);
	oa::ml::save_run_state(&path, &state).expect("save");
	let entries = std::fs::read_dir(&directory)
		.expect("read dir")
		.collect::<std::result::Result<Vec<_>, _>>()
		.expect("collect");
	assert_eq!(entries.len(), 1);
	assert_eq!(entries[0].file_name(), "run.state");
	std::fs::remove_dir_all(&directory).expect("remove directory");
}

#[test]
fn run_state_v2_round_trips_rng_and_callback_criteria_and_keeps_v1_legacy_read() {
	let directory = std::env::temp_dir().join(format!("oars-runstate-v2-{}", std::process::id()));
	std::fs::create_dir_all(&directory).expect("create run state v2 directory");
	let path = directory.join("run.runstate");

	// Bare/scaler-only RunState keeps the exact 37-byte v1 wire encoding.
	let bare = oa::ml::RunState {
		scaler: Some(oa::ml::optim::GradScalerState {
			scale: 256.0,
			growth_tracker: 9,
		}),
		..oa::ml::RunState::new(3, 4)
	};
	oa::ml::save_run_state(&path, &bare).expect("save v1-compatible state");
	let v1_bytes = std::fs::read(&path).expect("read v1 bytes");
	assert_eq!(v1_bytes.len(), 37);
	assert_eq!(&v1_bytes[4..8], &1_u32.to_le_bytes());
	assert_eq!(oa::ml::load_run_state(&path).expect("load v1"), bare);

	// Full v2 RunState round-trips scaler, RNG streams, checkpoint, and early stopping.
	let full = oa::ml::RunState {
		epoch: 5,
		loader_cursor: 11,
		scaler: Some(oa::ml::optim::GradScalerState {
			scale: 512.0,
			growth_tracker: 17,
		}),
		rng_states: vec![
			oa::ml::RngStreamPosition {
				path: "drop.draw".to_owned(),
				draw: 42,
			},
			oa::ml::RngStreamPosition {
				path: "attn.dropout_draw".to_owned(),
				draw: 99,
			},
		],
		checkpoint: Some(oa::ml::CheckpointCriteriaState {
			best_metric: 0.3125,
			best_epoch: Some(2),
		}),
		early_stopping: Some(oa::ml::EarlyStoppingState {
			best: 0.3125,
			bad_epochs: 3,
		}),
	};
	oa::ml::save_run_state(&path, &full).expect("save v2 state");
	let v2_bytes = std::fs::read(&path).expect("read v2 bytes");
	assert_eq!(&v2_bytes[4..8], &2_u32.to_le_bytes());
	assert_eq!(oa::ml::load_run_state(&path).expect("load v2"), full);

	// Absent best_epoch with sentinel infinity metric is valid before any best epoch.
	let pre_best = oa::ml::RunState {
		checkpoint: Some(oa::ml::CheckpointCriteriaState {
			best_metric: f64::INFINITY,
			best_epoch: None,
		}),
		..oa::ml::RunState::new(1, 0)
	};
	oa::ml::save_run_state(&path, &pre_best).expect("save pre-best state");
	assert_eq!(
		oa::ml::load_run_state(&path).expect("load pre-best"),
		pre_best
	);

	// Fail-closed encode checks: NaN, zero best_epoch, infinite metric with best_epoch,
	// empty or duplicate RNG stream paths.
	let bad_nan_ckpt = oa::ml::RunState {
		checkpoint: Some(oa::ml::CheckpointCriteriaState {
			best_metric: f64::NAN,
			best_epoch: None,
		}),
		..oa::ml::RunState::new(1, 0)
	};
	assert!(oa::ml::save_run_state(&path, &bad_nan_ckpt).is_err());

	let bad_zero_epoch = oa::ml::RunState {
		checkpoint: Some(oa::ml::CheckpointCriteriaState {
			best_metric: 1.0,
			best_epoch: Some(0),
		}),
		..oa::ml::RunState::new(1, 0)
	};
	assert!(oa::ml::save_run_state(&path, &bad_zero_epoch).is_err());

	let bad_inf_with_epoch = oa::ml::RunState {
		checkpoint: Some(oa::ml::CheckpointCriteriaState {
			best_metric: f64::INFINITY,
			best_epoch: Some(1),
		}),
		..oa::ml::RunState::new(1, 0)
	};
	assert!(oa::ml::save_run_state(&path, &bad_inf_with_epoch).is_err());

	let bad_nan_es = oa::ml::RunState {
		early_stopping: Some(oa::ml::EarlyStoppingState {
			best: f64::NAN,
			bad_epochs: 1,
		}),
		..oa::ml::RunState::new(1, 0)
	};
	assert!(oa::ml::save_run_state(&path, &bad_nan_es).is_err());

	let bad_empty_path = oa::ml::RunState {
		rng_states: vec![oa::ml::RngStreamPosition {
			path: String::new(),
			draw: 1,
		}],
		..oa::ml::RunState::new(1, 0)
	};
	assert!(oa::ml::save_run_state(&path, &bad_empty_path).is_err());

	let bad_dup_path = oa::ml::RunState {
		rng_states: vec![
			oa::ml::RngStreamPosition {
				path: "drop.draw".to_owned(),
				draw: 1,
			},
			oa::ml::RngStreamPosition {
				path: "drop.draw".to_owned(),
				draw: 2,
			},
		],
		..oa::ml::RunState::new(1, 0)
	};
	assert!(oa::ml::save_run_state(&path, &bad_dup_path).is_err());

	// Fail-closed decode checks on v2 bytes: bad flag, truncation, trailing bytes, bad UTF-8.
	let mut bad_flag = v2_bytes.clone();
	bad_flag[24] = 2; // has_scaler flag
	std::fs::write(&path, &bad_flag).expect("write bad flag");
	assert!(oa::ml::load_run_state(&path).is_err());

	std::fs::write(&path, &v2_bytes[..v2_bytes.len() - 1]).expect("write truncated v2");
	assert!(oa::ml::load_run_state(&path).is_err());

	let mut trailing = v2_bytes.clone();
	trailing.push(0);
	std::fs::write(&path, &trailing).expect("write trailing v2");
	assert!(oa::ml::load_run_state(&path).is_err());

	let mut bad_utf8 = v2_bytes.clone();
	let drop_pos = bad_utf8
		.windows(4)
		.position(|window| window == b"drop")
		.expect("find rng path bytes");
	bad_utf8[drop_pos] = 0xff;
	std::fs::write(&path, &bad_utf8).expect("write invalid utf8");
	assert!(oa::ml::load_run_state(&path).is_err());

	std::fs::remove_dir_all(&directory).expect("remove run state v2 directory");
}

test_vk!(
	native_oam_roundtrip_integrity_and_legacy_checksums,
	runtime,
	{
		let directory = std::env::temp_dir().join(format!(
			"oars-oam-{}-{}",
			std::process::id(),
			SystemTime::now()
				.duration_since(SystemTime::UNIX_EPOCH)
				.expect("system clock predates Unix epoch")
				.as_nanos()
		));
		std::fs::create_dir_all(&directory).expect("create .oam test directory");
		let path = directory.join("model.oam");

		let source = CheckpointModule::new(&runtime, 3.0, 97, -7)?;
		let source_optimizer = AdamW::new(source.all_parameters()?, 0.025)?;
		oa::ml::save_checkpoint(&path, &source, &source_optimizer)?;
		let first = std::fs::read(&path).expect("read native .oam");
		assert_eq!(&first[..4], b"OAM\0");
		assert_eq!(u32_at(&first, 4), 3);
		assert_eq!(u64_at(&first, 16), first.len() as u64);
		assert_eq!(u64_at(&first, 16) % 4, 0);
		let section_count = u32_at(&first, 8) as usize;
		assert_eq!(section_count, 5);
		assert_eq!(u64_at(&first, 64 + 12), 4096);
		for index in 0..section_count {
			let base = 64 + index * 64;
			let kind = u32_at(&first, base);
			let offset = u64_at(&first, base + 12);
			let size = u64_at(&first, base + 20);
			if matches!(kind, 2 | 3) && index + 1 < section_count {
				let next_offset = u64_at(&first, 64 + (index + 1) * 64 + 12);
				assert_eq!(next_offset, offset + size.div_ceil(4096) * 4096);
			}
		}

		// Saving a second complete artifact to the same path exercises atomic
		// replacement rather than in-place mutation.
		let replacement = CheckpointModule::new(&runtime, 9.0, 98, -8)?;
		let replacement_optimizer = AdamW::new(replacement.all_parameters()?, 0.05)?;
		oa::ml::save_checkpoint(&path, &replacement, &replacement_optimizer)?;
		let valid = std::fs::read(&path).expect("read replaced .oam");
		assert_ne!(first, valid);

		let destination = CheckpointModule::new(&runtime, -1.0, 1, 123)?;
		let mut destination_optimizer = AdamW::new(destination.all_parameters()?, 1.0e-3)?;
		oa::ml::load_checkpoint(&path, &destination, &mut destination_optimizer)?;
		assert_eq!(destination.parameter.data().read_f32()?, [9.0, 10.0]);
		let buffers = destination.all_named_buffers()?;
		assert_eq!(buffers[0].path(), "alphabet");
		assert_eq!(buffers[0].data().read::<u32>()?, [98]);
		assert_eq!(buffers[1].path(), "scratch");
		assert_eq!(buffers[1].data().read::<i32>()?, [123]);
		assert_eq!(destination_optimizer.step_count(), 0);

		if let Ok(modelctl) = std::env::var("OA_CPP_MODELCTL") {
			let status = std::process::Command::new(&modelctl)
				.args(["verify", path.to_str().expect("UTF-8 temporary path")])
				.status()
				.expect("run OA C++ modelctl");
			assert!(status.success(), "OA C++ rejected Rust-written .oam");

			let cpp_path = directory.join("cpp-rewritten.oam");
			let status = std::process::Command::new(modelctl)
				.args([
					"quantize",
					path.to_str().expect("UTF-8 temporary path"),
					"--out",
					cpp_path.to_str().expect("UTF-8 temporary path"),
					"--dtype",
					"q4",
				])
				.status()
				.expect("run OA C++ modelctl quantize");
			assert!(status.success(), "OA C++ could not rewrite Rust .oam");
			let cpp_destination = CheckpointModule::new(&runtime, 0.0, 0, 0)?;
			let mut cpp_optimizer = AdamW::new(cpp_destination.all_parameters()?, 0.01)?;
			let error = oa::ml::load_checkpoint(&cpp_path, &cpp_destination, &mut cpp_optimizer)
				.expect_err("inference-only C++ artifact retained optimizer state");
			assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);
			assert_eq!(
				error.message(),
				"checkpoint restore requires dense tensor value"
			);
		}

		let weights = section(&valid, 2);
		let mut corrupt = valid.clone();
		corrupt[weights.end - 1] ^= 1;
		let corrupt_path = directory.join("corrupt.oam");
		std::fs::write(&corrupt_path, corrupt).expect("write corrupt .oam");
		assert_corrupt(&runtime, &corrupt_path)?;

		let mut metadata_corrupt = valid.clone();
		metadata_corrupt[64 + 8] ^= 1;
		let metadata_path = directory.join("metadata-corrupt.oam");
		std::fs::write(&metadata_path, metadata_corrupt).expect("write metadata-corrupt .oam");
		assert_corrupt(&runtime, &metadata_path)?;

		let truncated_path = directory.join("truncated.oam");
		std::fs::write(&truncated_path, &valid[..valid.len() - 7]).expect("write truncated .oam");
		assert_corrupt(&runtime, &truncated_path)?;

		for version in [1_u32, 2] {
			let mut legacy = valid.clone();
			legacy[4..8].copy_from_slice(&version.to_le_bytes());
			legacy[24..32].fill(0);
			let checksum = if version == 1 {
				(0..section_count).fold(0_u64, |checksum, index| {
					checksum ^ u64_at(&legacy, 64 + index * 64 + 36)
				})
			} else {
				hash(&legacy[..64 + section_count * 64])
			};
			legacy[24..32].copy_from_slice(&checksum.to_le_bytes());
			let legacy_path = directory.join(format!("model-v{version}.oam"));
			std::fs::write(&legacy_path, legacy).expect("write legacy .oam");
			let legacy_destination = CheckpointModule::new(&runtime, 0.0, 0, 0)?;
			let mut legacy_optimizer = AdamW::new(legacy_destination.all_parameters()?, 0.01)?;
			oa::ml::load_checkpoint(&legacy_path, &legacy_destination, &mut legacy_optimizer)?;
			assert_eq!(legacy_destination.parameter.data().read_f32()?, [9.0, 10.0]);
		}

		std::fs::remove_dir_all(directory).expect("remove .oam test directory");
		Ok(())
	}
);

test_vk!(
	native_oam_roundtrips_sgd_adam_and_muon_optimizer_state,
	runtime,
	{
		let directory = std::env::temp_dir().join(format!(
			"oars-optimizer-oam-{}-{}",
			std::process::id(),
			SystemTime::now()
				.duration_since(SystemTime::UNIX_EPOCH)
				.expect("system clock predates Unix epoch")
				.as_nanos()
		));
		std::fs::create_dir_all(&directory).expect("create optimizer checkpoint directory");
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, 0.0, 0.0, 1.0])?;
		let targets = oa::Matrix::new_from_slice([2], &[0_u32, 1])?;

		let adam_source = oa::ml::nn::Linear::new_with_seed(2, 2, 0x4144_414d)?;
		let mut adam = Adam::new(adam_source.all_parameters()?, 0.025)?;
		train_linear_once(&adam_source, &input, &targets, &mut adam)?;
		let adam_path = directory.join("adam.oam");
		oa::ml::save_checkpoint(&adam_path, &adam_source, &adam)?;
		let adam_destination = oa::ml::nn::Linear::new_with_seed(2, 2, 7)?;
		let mut restored_adam = Adam::new(adam_destination.all_parameters()?, 0.5)?;
		oa::ml::load_checkpoint(&adam_path, &adam_destination, &mut restored_adam)?;
		assert_eq!(restored_adam.step_count(), 1);
		assert_eq!(restored_adam.learning_rate(), 0.025);
		assert_module_parameters_equal(&adam_source, &adam_destination)?;

		let sgd_source = oa::ml::nn::Linear::new_with_seed(2, 2, 0x5347_4400)?;
		let mut sgd = Sgd::new(sgd_source.all_parameters()?, 0.05, 0.0, 0.01)?;
		train_linear_once(&sgd_source, &input, &targets, &mut sgd)?;
		let sgd_path = directory.join("sgd.oam");
		oa::ml::save_checkpoint(&sgd_path, &sgd_source, &sgd)?;
		let sgd_destination = oa::ml::nn::Linear::new_with_seed(2, 2, 11)?;
		let mut restored_sgd = Sgd::new(sgd_destination.all_parameters()?, 0.5, 0.0, 0.0)?;
		oa::ml::load_checkpoint(&sgd_path, &sgd_destination, &mut restored_sgd)?;
		assert_eq!(restored_sgd.step_count(), 1);
		assert_eq!(restored_sgd.learning_rate(), 0.05);
		assert_module_parameters_equal(&sgd_source, &sgd_destination)?;

		let muon_source = oa::ml::nn::Linear::new_with_seed(2, 2, 0x4d55_4f4e)?;
		let mut muon = Muon::new(muon_source.all_parameters()?, 0.02)?;
		train_linear_once(&muon_source, &input, &targets, &mut muon)?;
		let muon_path = directory.join("muon.oam");
		oa::ml::save_checkpoint(&muon_path, &muon_source, &muon)?;
		let muon_destination = oa::ml::nn::Linear::new_with_seed(2, 2, 13)?;
		let mut restored_muon = Muon::new(muon_destination.all_parameters()?, 0.5)?;
		oa::ml::load_checkpoint(&muon_path, &muon_destination, &mut restored_muon)?;
		assert_eq!(restored_muon.step_count(), 1);
		assert_eq!(restored_muon.learning_rate(), 0.02);
		assert_module_parameters_equal(&muon_source, &muon_destination)?;
		train_linear_once(&muon_source, &input, &targets, &mut muon)?;
		train_linear_once(&muon_destination, &input, &targets, &mut restored_muon)?;
		assert_module_parameters_equal(&muon_source, &muon_destination)?;

		// Momentum SGD round-trips its live momentum buffers: after restore,
		// continuation training must reproduce the uninterrupted run exactly.
		let momentum_model = oa::ml::nn::Linear::new_with_seed(2, 2, 0x4d4f_4d45)?;
		let mut momentum = Sgd::new(momentum_model.all_parameters()?, 0.05, 0.9, 0.0)?;
		train_linear_once(&momentum_model, &input, &targets, &mut momentum)?;
		let momentum_path = directory.join("momentum.oam");
		oa::ml::save_checkpoint(&momentum_path, &momentum_model, &momentum)?;
		let momentum_destination = oa::ml::nn::Linear::new_with_seed(2, 2, 17)?;
		let mut restored_momentum = Sgd::new(momentum_destination.all_parameters()?, 0.5, 0.9, 0.0)?;
		oa::ml::load_checkpoint(
			&momentum_path,
			&momentum_destination,
			&mut restored_momentum,
		)?;
		assert_eq!(restored_momentum.step_count(), 1);
		assert_eq!(restored_momentum.learning_rate(), 0.05);
		assert_module_parameters_equal(&momentum_model, &momentum_destination)?;
		// The continuation step is momentum-dominated: with coefficient 0.9 the
		// carried velocity drives most of the update, so equal post-restore
		// parameters prove the momentum buffers themselves round-tripped.
		train_linear_once(&momentum_model, &input, &targets, &mut momentum)?;
		train_linear_once(
			&momentum_destination,
			&input,
			&targets,
			&mut restored_momentum,
		)?;
		assert_module_parameters_equal(&momentum_model, &momentum_destination)?;

		// Grouped AdamW: differential construction does not change the wire
		// contract — moments and step round-trip and continuation agrees.
		let grouped_model = oa::ml::nn::Linear::new_with_seed(2, 2, 0x4752_5050)?;
		let mut grouped_parameters = grouped_model.all_parameters()?;
		let second = grouped_parameters.split_off(1);
		let mut grouped = AdamW::new_with_groups(
			vec![
				oa::ml::optim::ParameterGroup::new("first", grouped_parameters),
				oa::ml::optim::ParameterGroup::new("second", second).with_lr_scale(2.0),
			],
			0.02,
			0.9,
			0.999,
			1.0e-8,
			0.01,
		)?;
		train_linear_once(&grouped_model, &input, &targets, &mut grouped)?;
		let grouped_path = directory.join("grouped.oam");
		oa::ml::save_checkpoint(&grouped_path, &grouped_model, &grouped)?;
		let grouped_destination = oa::ml::nn::Linear::new_with_seed(2, 2, 29)?;
		let mut dest_parameters = grouped_destination.all_parameters()?;
		let dest_second = dest_parameters.split_off(1);
		let mut restored_grouped = AdamW::new_with_groups(
			vec![
				oa::ml::optim::ParameterGroup::new("first", dest_parameters),
				oa::ml::optim::ParameterGroup::new("second", dest_second).with_lr_scale(2.0),
			],
			0.5,
			0.9,
			0.999,
			1.0e-8,
			0.01,
		)?;
		oa::ml::load_checkpoint(&grouped_path, &grouped_destination, &mut restored_grouped)?;
		assert_eq!(restored_grouped.step_count(), 1);
		assert_eq!(restored_grouped.learning_rate(), 0.02);
		train_linear_once(&grouped_model, &input, &targets, &mut grouped)?;
		train_linear_once(
			&grouped_destination,
			&input,
			&targets,
			&mut restored_grouped,
		)?;
		assert_module_parameters_equal(&grouped_model, &grouped_destination)?;

		std::fs::remove_dir_all(directory).expect("remove optimizer checkpoint directory");
		Ok(())
	}
);

test_vk!(
	checkpoint_manager_commits_and_rotates_run_state_pairs,
	runtime,
	{
		let directory = std::env::temp_dir().join(format!(
			"oars-checkpoint-runstate-{}-{}",
			std::process::id(),
			SystemTime::now()
				.duration_since(SystemTime::UNIX_EPOCH)
				.expect("system clock predates Unix epoch")
				.as_nanos()
		));
		let config = oa::ml::CheckpointManagerConfig {
			directory: directory.clone(),
			model_name: "Tiny".to_owned(),
			context: "train".to_owned(),
			max_keep: 1,
			save_best: false,
			metric_name: "loss".to_owned(),
			lower_is_better: true,
		};
		let source = CheckpointModule::new(&runtime, 4.0, 9, 0)?;
		let mut optimizer = AdamW::new(source.all_parameters()?, 0.01)?;
		let mut manager = oa::ml::CheckpointManager::new(&runtime, config)?;
		// Two commits: retention keeps one, so the first pair must rotate away.
		for epoch in 0..2_u64 {
			optimizer.step()?;
			let state = oa::ml::RunState::new(epoch, 3 + epoch as i64);
			manager.save_incremental_with_run_state(
				&source,
				&optimizer,
				u64::from(optimizer.step_count()),
				1.0,
				None,
				Some(&state),
			)?;
		}
		// The latest commit's sibling round-trips through the manager.
		let latest = manager.load_latest_run_state()?;
		assert_eq!(latest.epoch, 1);
		assert_eq!(latest.loader_cursor, 4);
		// Rotation removed the evicted pair together: exactly one .oam and one
		// .runstate survive, with matching stems.
		let entries = std::fs::read_dir(manager.incremental_directory())
			.expect("read incremental directory")
			.collect::<std::io::Result<Vec<_>>>()
			.expect("collect entries");
		let mut stems: Vec<_> = entries
			.iter()
			.map(|entry| {
				entry
					.path()
					.file_stem()
					.expect("stem")
					.to_string_lossy()
					.into_owned()
			})
			.collect();
		stems.sort_unstable();
		assert_eq!(entries.len(), 2);
		assert_eq!(stems[0], stems[1]);
		let mut extensions: Vec<_> = entries
			.iter()
			.map(|entry| {
				entry
					.path()
					.extension()
					.expect("extension")
					.to_string_lossy()
					.into_owned()
			})
			.collect();
		extensions.sort_unstable();
		assert_eq!(extensions, ["oam", "runstate"]);
		std::fs::remove_dir_all(&directory).expect("remove checkpoint directory");
		Ok(())
	}
);

test_vk!(
	checkpoint_manager_rotation_tolerates_external_removal,
	runtime,
	{
		let directory = std::env::temp_dir().join(format!(
			"oars-checkpoint-external-{}-{}",
			std::process::id(),
			SystemTime::now()
				.duration_since(SystemTime::UNIX_EPOCH)
				.expect("system clock predates Unix epoch")
				.as_nanos()
		));
		let config = oa::ml::CheckpointManagerConfig {
			directory: directory.clone(),
			model_name: "Tiny".to_owned(),
			context: "train".to_owned(),
			max_keep: 1,
			save_best: false,
			metric_name: "loss".to_owned(),
			lower_is_better: true,
		};
		let source = CheckpointModule::new(&runtime, 4.0, 9, 0)?;
		let mut optimizer = AdamW::new(source.all_parameters()?, 0.01)?;
		let mut manager = oa::ml::CheckpointManager::new(&runtime, config)?;
		optimizer.step()?;
		let first = manager.save_incremental(
			&source,
			&optimizer,
			u64::from(optimizer.step_count()),
			1.0,
			None,
		)?;
		// An outside actor (manual cleanup, another tool) evicts the retained
		// checkpoint before the next commit triggers rotation.
		std::fs::remove_file(&first).expect("evict first checkpoint externally");
		optimizer.step()?;
		// Rotation must treat an already-absent path as satisfied, not fatal.
		manager.save_incremental(
			&source,
			&optimizer,
			u64::from(optimizer.step_count()),
			0.5,
			None,
		)?;
		std::fs::remove_dir_all(&directory).expect("remove checkpoint directory");
		Ok(())
	}
);

test_vk!(
	checkpoint_manager_tracks_best_latest_and_rotation,
	runtime,
	{
		let directory = std::env::temp_dir().join(format!(
			"oars-checkpoint-manager-{}-{}",
			std::process::id(),
			SystemTime::now()
				.duration_since(SystemTime::UNIX_EPOCH)
				.expect("system clock predates Unix epoch")
				.as_nanos()
		));
		let config = oa::ml::CheckpointManagerConfig {
			directory: directory.clone(),
			model_name: "Tiny".to_owned(),
			context: "train".to_owned(),
			max_keep: 2,
			save_best: true,
			metric_name: "loss".to_owned(),
			lower_is_better: true,
		};
		let source = CheckpointModule::new(&runtime, 4.0, 9, 0)?;
		let mut optimizer = AdamW::new(source.all_parameters()?, 0.01)?;
		let mut manager = oa::ml::CheckpointManager::new(&runtime, config.clone())?;
		for (metric, expected_improvement) in [(3.0, true), (2.0, true), (2.5, false)] {
			optimizer.step()?;
			assert_eq!(
				manager.maybe_save(
					&source,
					&optimizer,
					u64::from(optimizer.step_count()),
					metric,
					true,
				)?,
				expected_improvement
			);
		}
		assert_eq!(manager.best_metric(), 2.0);
		assert!(manager.master_path().is_file());
		let incrementals = std::fs::read_dir(manager.incremental_directory())
			.expect("read incremental checkpoint directory")
			.collect::<std::io::Result<Vec<_>>>()
			.expect("read incremental checkpoint entries");
		assert_eq!(incrementals.len(), 2);

		let latest_model = CheckpointModule::new(&runtime, -1.0, 0, 0)?;
		let mut latest_optimizer = AdamW::new(latest_model.all_parameters()?, 0.5)?;
		let scanning_manager = oa::ml::CheckpointManager::new(&runtime, config.clone())?;
		scanning_manager.load_latest_into(&latest_model, &mut latest_optimizer)?;
		assert_eq!(latest_optimizer.step_count(), 3);
		let latest_path = incrementals
			.iter()
			.map(std::fs::DirEntry::path)
			.find(|path| {
				path
					.file_name()
					.and_then(|name| name.to_str())
					.is_some_and(|name| name.contains("_step3_"))
			})
			.expect("step-three checkpoint exists");
		let mismatched_path = latest_path.with_file_name("Tiny_train_step99_loss2.50.oam");
		std::fs::rename(&latest_path, &mismatched_path).expect("rename checkpoint step segment");
		let mismatched_manager = oa::ml::CheckpointManager::new(&runtime, config.clone())?;
		let error = mismatched_manager
			.load_latest_into(&latest_model, &mut latest_optimizer)
			.expect_err("filename/progress step mismatch was accepted");
		assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);
		assert!(error.message().contains("filename step"));
		assert!(
			manager
				.maybe_save(
					&source,
					&optimizer,
					u64::from(optimizer.step_count()),
					f64::MAX,
					true,
				)
				.is_err()
		);

		let best_model = CheckpointModule::new(&runtime, -2.0, 0, 0)?;
		let mut best_optimizer = AdamW::new(best_model.all_parameters()?, 0.5)?;
		manager.load_best_into(&best_model, &mut best_optimizer)?;
		assert_eq!(best_optimizer.step_count(), 2);
		assert_eq!(best_model.parameter.data().read_f32()?, [4.0, 5.0]);

		let invalid = oa::ml::CheckpointManagerConfig {
			model_name: "../escape".to_owned(),
			..Default::default()
		};
		assert!(oa::ml::CheckpointManager::new(&runtime, invalid).is_err());
		std::fs::remove_dir_all(directory).expect("remove checkpoint manager directory");
		Ok(())
	}
);

fn train_linear_once(
	model: &oa::ml::nn::Linear,
	input: &oa::Matrix,
	targets: &oa::Matrix,
	optimizer: &mut dyn Optimizer,
) -> oa::Result<()> {
	optimizer.zero_grad();
	let tape = oa::ml::GradientTape::new();
	let loss = oa::ml::loss::cross_entropy(&model.forward(input)?, targets)?;
	tape.backward(&loss)?;
	optimizer.step()?;
	Ok(())
}

fn assert_module_parameters_equal(left: &dyn Module, right: &dyn Module) -> oa::Result<()> {
	let left = left.all_named_parameters()?;
	let right = right.all_named_parameters()?;
	assert_eq!(left.len(), right.len());
	for (left, right) in left.iter().zip(&right) {
		assert_eq!(left.path(), right.path());
		assert_eq!(
			left.parameter().data().read_f32()?,
			right.parameter().data().read_f32()?
		);
	}
	Ok(())
}

fn section(bytes: &[u8], requested: u32) -> std::ops::Range<usize> {
	let count = u32_at(bytes, 8) as usize;
	for index in 0..count {
		let base = 64 + index * 64;
		if u32_at(bytes, base) == requested {
			let start = u64_at(bytes, base + 12) as usize;
			let size = u64_at(bytes, base + 20) as usize;
			return start..start + size;
		}
	}
	panic!("missing .oam section {requested}")
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
	u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("u32 field"))
}

fn u64_at(bytes: &[u8], offset: usize) -> u64 {
	u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("u64 field"))
}

fn hash(bytes: &[u8]) -> u64 {
	bytes.iter().fold(0xcbf2_9ce4_8422_2325, |value, byte| {
		(value ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
	})
}

fn assert_corrupt(runtime: &oa::Runtime, path: &std::path::Path) -> oa::Result<()> {
	let destination = CheckpointModule::new(runtime, 0.0, 0, 0)?;
	let mut optimizer = AdamW::new(destination.all_parameters()?, 0.01)?;
	assert_eq!(
		oa::ml::load_checkpoint(path, &destination, &mut optimizer)
			.expect_err("corrupt .oam was accepted")
			.kind(),
		oa::ErrorKind::CheckpointCorrupt
	);
	Ok(())
}

struct TwoLayerModule {
	first: std::rc::Rc<oa::ml::nn::Linear>,
	second: std::rc::Rc<oa::ml::nn::Linear>,
	registry: oa::ml::ModuleRegistry,
}

impl TwoLayerModule {
	fn new(seed: u64) -> oa::Result<Self> {
		let first = std::rc::Rc::new(oa::ml::nn::Linear::new_with_seed(2, 2, seed)?);
		let second = std::rc::Rc::new(oa::ml::nn::Linear::new_with_seed(2, 2, seed ^ 0x55AA)?);
		let mut registry = oa::ml::ModuleRegistry::new();
		registry.register_module("first", first.clone())?;
		registry.register_module("second", second.clone())?;
		Ok(Self {
			first,
			second,
			registry,
		})
	}
}

impl Module for TwoLayerModule {
	fn forward(&self, input: &oa::Matrix) -> oa::Result<oa::Matrix> {
		let hidden = self.first.forward(input)?;
		self.second.forward(&hidden)
	}

	fn registry(&self) -> &oa::ml::ModuleRegistry {
		&self.registry
	}
}

/// Explicit single-owner tied projection: one `Linear` registered once under
/// `"shared"` and applied twice in `forward`, accumulating gradients from both
/// uses into the single parameter set.
struct TiedLinearModule {
	shared: std::rc::Rc<oa::ml::nn::Linear>,
	registry: oa::ml::ModuleRegistry,
}

impl TiedLinearModule {
	fn new(seed: u64) -> oa::Result<Self> {
		let shared = std::rc::Rc::new(oa::ml::nn::Linear::new_with_seed(2, 2, seed)?);
		let mut registry = oa::ml::ModuleRegistry::new();
		registry.register_module("shared", shared.clone())?;
		Ok(Self { shared, registry })
	}
}

impl Module for TiedLinearModule {
	fn forward(&self, input: &oa::Matrix) -> oa::Result<oa::Matrix> {
		let first = self.shared.forward(input)?;
		self.shared.forward(&first)
	}

	fn registry(&self) -> &oa::ml::ModuleRegistry {
		&self.registry
	}
}

fn train_module_once(
	model: &dyn Module,
	input: &oa::Matrix,
	targets: &oa::Matrix,
	optimizer: &mut dyn Optimizer,
) -> oa::Result<()> {
	optimizer.zero_grad();
	let tape = oa::ml::GradientTape::new();
	let loss = oa::ml::loss::cross_entropy(&model.forward(input)?, targets)?;
	tape.backward(&loss)?;
	optimizer.step()?;
	Ok(())
}

test_vk!(
	grouped_sgd_grouped_adam_and_tied_parameter_checkpoints_continue_exactly,
	_runtime,
	{
		let directory = std::env::temp_dir().join(format!(
			"oars-grouped-tied-checkpoint-{}-{}",
			std::process::id(),
			SystemTime::now()
				.duration_since(SystemTime::UNIX_EPOCH)
				.expect("system clock predates Unix epoch")
				.as_nanos()
		));
		std::fs::create_dir_all(&directory).expect("create checkpoint directory");
		let input = oa::Matrix::new_from_f32([2, 2], &[1.0, -0.5, -0.25, 0.75])?;
		let targets = oa::Matrix::new_from_slice([2], &[1_u32, 0])?;

		// 1. Grouped momentum SGD with an active group and a frozen group.
		let sgd_src = TwoLayerModule::new(0x5347_4401)?;
		let sgd_frozen_before: Vec<Vec<f32>> = sgd_src
			.second
			.all_parameters()?
			.iter()
			.map(|p| p.data().read_f32().expect("read frozen sgd param"))
			.collect();
		let mut sgd_opt = oa::ml::optim::Sgd::new_with_groups(
			vec![
				oa::ml::optim::ParameterGroup::new("first", sgd_src.first.all_parameters()?)
					.with_lr_scale(1.5),
				oa::ml::optim::ParameterGroup::new("second", sgd_src.second.all_parameters()?).frozen(),
			],
			0.04,
			0.9,
			0.01,
		)?;
		train_module_once(&sgd_src, &input, &targets, &mut sgd_opt)?;
		for (param, expected) in sgd_src
			.second
			.all_parameters()?
			.iter()
			.zip(&sgd_frozen_before)
		{
			assert_eq!(
				&param.data().read_f32()?,
				expected,
				"frozen SGD group must not change"
			);
		}
		let sgd_path = directory.join("grouped_sgd.oam");
		oa::ml::save_checkpoint(&sgd_path, &sgd_src, &sgd_opt)?;

		let sgd_dst = TwoLayerModule::new(0x5347_4499)?;
		let mut sgd_restored = oa::ml::optim::Sgd::new_with_groups(
			vec![
				oa::ml::optim::ParameterGroup::new("first", sgd_dst.first.all_parameters()?)
					.with_lr_scale(1.5),
				oa::ml::optim::ParameterGroup::new("second", sgd_dst.second.all_parameters()?).frozen(),
			],
			0.5,
			0.9,
			0.01,
		)?;
		oa::ml::load_checkpoint(&sgd_path, &sgd_dst, &mut sgd_restored)?;
		assert_eq!(sgd_restored.step_count(), 1);
		assert_eq!(sgd_restored.learning_rate(), 0.04);
		assert_module_parameters_equal(&sgd_src, &sgd_dst)?;
		train_module_once(&sgd_src, &input, &targets, &mut sgd_opt)?;
		train_module_once(&sgd_dst, &input, &targets, &mut sgd_restored)?;
		assert_module_parameters_equal(&sgd_src, &sgd_dst)?;
		for (param, expected) in sgd_dst
			.second
			.all_parameters()?
			.iter()
			.zip(&sgd_frozen_before)
		{
			assert_eq!(
				&param.data().read_f32()?,
				expected,
				"frozen SGD group stayed frozen after restore"
			);
		}

		// 2. Grouped Adam with an active group and a frozen group.
		let adam_src = TwoLayerModule::new(0x4144_4101)?;
		let adam_frozen_before: Vec<Vec<f32>> = adam_src
			.second
			.all_parameters()?
			.iter()
			.map(|p| p.data().read_f32().expect("read frozen adam param"))
			.collect();
		let mut adam_opt = oa::ml::optim::Adam::new_with_groups(
			vec![
				oa::ml::optim::ParameterGroup::new("first", adam_src.first.all_parameters()?)
					.with_lr_scale(2.0),
				oa::ml::optim::ParameterGroup::new("second", adam_src.second.all_parameters()?).frozen(),
			],
			0.02,
			0.9,
			0.999,
			1.0e-8,
		)?;
		train_module_once(&adam_src, &input, &targets, &mut adam_opt)?;
		for (param, expected) in adam_src
			.second
			.all_parameters()?
			.iter()
			.zip(&adam_frozen_before)
		{
			assert_eq!(
				&param.data().read_f32()?,
				expected,
				"frozen Adam group must not change"
			);
		}
		let adam_path = directory.join("grouped_adam.oam");
		oa::ml::save_checkpoint(&adam_path, &adam_src, &adam_opt)?;

		let adam_dst = TwoLayerModule::new(0x4144_4199)?;
		let mut adam_restored = oa::ml::optim::Adam::new_with_groups(
			vec![
				oa::ml::optim::ParameterGroup::new("first", adam_dst.first.all_parameters()?)
					.with_lr_scale(2.0),
				oa::ml::optim::ParameterGroup::new("second", adam_dst.second.all_parameters()?).frozen(),
			],
			0.5,
			0.9,
			0.999,
			1.0e-8,
		)?;
		oa::ml::load_checkpoint(&adam_path, &adam_dst, &mut adam_restored)?;
		assert_eq!(adam_restored.step_count(), 1);
		assert_eq!(adam_restored.learning_rate(), 0.02);
		assert_module_parameters_equal(&adam_src, &adam_dst)?;
		train_module_once(&adam_src, &input, &targets, &mut adam_opt)?;
		train_module_once(&adam_dst, &input, &targets, &mut adam_restored)?;
		assert_module_parameters_equal(&adam_src, &adam_dst)?;
		for (param, expected) in adam_dst
			.second
			.all_parameters()?
			.iter()
			.zip(&adam_frozen_before)
		{
			assert_eq!(
				&param.data().read_f32()?,
				expected,
				"frozen Adam group stayed frozen after restore"
			);
		}

		// 3. Explicit single-owner tied parameters: duplicate registration fails
		// closed, shared forward accumulates gradients from both uses, and
		// checkpoint save/restore continues bitwise identically.
		let tied_src = TiedLinearModule::new(0x5449_4544)?;
		let mut duplicate_registry = oa::ml::ModuleRegistry::new();
		duplicate_registry.register_module("a", tied_src.shared.clone())?;
		assert!(
			duplicate_registry
				.register_module("b", tied_src.shared.clone())
				.is_err(),
			"registering the same child handle twice must fail closed"
		);
		// Compare single-use vs tied double-use gradient on identical weights.
		let single_use = oa::ml::nn::Linear::new_with_seed(2, 2, 0x5449_4544)?;
		{
			let tape = oa::ml::GradientTape::new();
			let loss = oa::ml::loss::cross_entropy(&single_use.forward(&input)?, &targets)?;
			tape.backward(&loss)?;
		}
		{
			let tape = oa::ml::GradientTape::new();
			let loss = oa::ml::loss::cross_entropy(&tied_src.forward(&input)?, &targets)?;
			tape.backward(&loss)?;
		}
		let single_grad = single_use.all_parameters()?[0]
			.gradient()
			.expect("single-use grad")
			.read_f32()?;
		let tied_grad = tied_src.all_parameters()?[0]
			.gradient()
			.expect("tied grad")
			.read_f32()?;
		assert_ne!(
			single_grad, tied_grad,
			"tied double-use must accumulate both applications"
		);

		let mut tied_opt = AdamW::new(tied_src.all_parameters()?, 0.03)?;
		train_module_once(&tied_src, &input, &targets, &mut tied_opt)?;
		let tied_path = directory.join("tied.oam");
		oa::ml::save_checkpoint(&tied_path, &tied_src, &tied_opt)?;

		let tied_dst = TiedLinearModule::new(0x5449_9999)?;
		let mut tied_restored = AdamW::new(tied_dst.all_parameters()?, 0.5)?;
		oa::ml::load_checkpoint(&tied_path, &tied_dst, &mut tied_restored)?;
		assert_eq!(tied_restored.step_count(), 1);
		assert_eq!(tied_restored.learning_rate(), 0.03);
		assert_module_parameters_equal(&tied_src, &tied_dst)?;
		train_module_once(&tied_src, &input, &targets, &mut tied_opt)?;
		train_module_once(&tied_dst, &input, &targets, &mut tied_restored)?;
		assert_module_parameters_equal(&tied_src, &tied_dst)?;

		std::fs::remove_dir_all(directory).expect("remove grouped/tied checkpoint directory");
		Ok(())
	}
);
