use oa::ml::{ReplayBuffer, ReplayConfig, ReplayTransition};

fn transition(
	_runtime: &oa::Runtime,
	observations: &[[f32; 2]],
	actions: &[i32],
	rewards: &[f32],
	terminated: &[u8],
	truncated: &[u8],
) -> oa::Result<ReplayTransition> {
	let batch = rewards.len();
	let observations = observations.iter().flatten().copied().collect::<Vec<_>>();
	let next_observations = observations
		.iter()
		.map(|value| value + 100.0)
		.collect::<Vec<_>>();
	Ok(ReplayTransition::new(
		oa::Matrix::new_from_f32([batch, 2], &observations)?,
		oa::Matrix::new_from_slice([batch], actions)?,
		oa::Matrix::new_from_f32([batch, 2], &next_observations)?,
		oa::Matrix::new_from_f32([batch], rewards)?,
		oa::Matrix::new_from_slice([batch], terminated)?,
		oa::Matrix::new_from_slice([batch], truncated)?,
	))
}

fn hash32(mut value: u32) -> u32 {
	value ^= value >> 16;
	value = value.wrapping_mul(0x7feb_352d);
	value ^= value >> 15;
	value = value.wrapping_mul(0x846c_a68b);
	value ^ (value >> 16)
}

fn source_index(seed: u64, lane: u32, size: u32) -> u32 {
	let low = seed as u32;
	let high = (seed >> 32) as u32;
	hash32(low ^ hash32(high.wrapping_add(lane.wrapping_mul(0x9e37_79b9)))) % size
}

test_vk!(
	replay_buffer_wraparound_and_seeded_sampling_match_donor_oracle,
	runtime,
	{
		let replay = ReplayBuffer::new(
			&runtime,
			ReplayConfig {
				capacity: 5,
				observation_shape: vec![2],
				action_shape: vec![],
				action_dtype: oa::DType::I32,
			},
		)?;
		let first = transition(
			&runtime,
			&[[0.0, 0.5], [1.0, 1.5], [2.0, 2.5]],
			&[0, 1, 2],
			&[10.0, 11.0, 12.0],
			&[0, 0, 1],
			&[0, 1, 0],
		)?;
		let second = transition(
			&runtime,
			&[[3.0, 3.5], [4.0, 4.5], [5.0, 5.5], [6.0, 6.5]],
			&[3, 4, 5, 6],
			&[13.0, 14.0, 15.0, 16.0],
			&[0, 1, 0, 1],
			&[1, 0, 1, 0],
		)?;
		let seed = 0x0123_4567_89ab_cdef;
		let (plan, sample) = runtime.capture(|| {
			replay.append(&first)?;
			replay.append(&second)?;
			replay.sample(7, seed)
		})?;
		assert!(replay.is_full());
		assert_eq!(replay.len(), 5);
		assert_eq!(replay.cursor(), 2);
		assert_eq!(plan.semantic_graph().operations().len(), 3);
		for operation in &plan.semantic_graph().operations()[..2] {
			assert_eq!(operation.name(), "oa::ml::replay::append_batch");
			assert_eq!(operation.inputs().len(), 12);
			assert_eq!(operation.outputs().len(), 6);
			assert_eq!(operation.mutated_inputs().len(), 6);
			assert_eq!(operation.aliases().len(), 6);
		}
		assert_eq!(
			plan.semantic_graph().operations()[2].name(),
			"oa::ml::replay::sample"
		);
		runtime.submit(&plan)?.wait()?;

		let physical_observation = [[5.0, 5.5], [6.0, 6.5], [2.0, 2.5], [3.0, 3.5], [4.0, 4.5]];
		let physical_action = [5_i32, 6, 2, 3, 4];
		let physical_reward = [15.0_f32, 16.0, 12.0, 13.0, 14.0];
		let physical_terminated = [0_u8, 1, 1, 0, 1];
		let physical_truncated = [1_u8, 0, 0, 1, 0];
		let indices = (0..7)
			.map(|lane| source_index(seed, lane, 5))
			.collect::<Vec<_>>();
		assert_eq!(sample.index().read::<u32>()?, indices);
		let expected_observation = indices
			.iter()
			.flat_map(|index| physical_observation[*index as usize])
			.collect::<Vec<_>>();
		let expected_next = expected_observation
			.iter()
			.map(|value| value + 100.0)
			.collect::<Vec<_>>();
		assert_eq!(sample.observation().read_f32()?, expected_observation);
		assert_eq!(sample.next_observation().read_f32()?, expected_next);
		assert_eq!(
			sample.action().read::<i32>()?,
			indices
				.iter()
				.map(|index| physical_action[*index as usize])
				.collect::<Vec<_>>()
		);
		assert_eq!(
			sample.reward().read_f32()?,
			indices
				.iter()
				.map(|index| physical_reward[*index as usize])
				.collect::<Vec<_>>()
		);
		assert_eq!(
			sample.terminated().read::<u8>()?,
			indices
				.iter()
				.map(|index| physical_terminated[*index as usize])
				.collect::<Vec<_>>()
		);
		assert_eq!(
			sample.truncated().read::<u8>()?,
			indices
				.iter()
				.map(|index| physical_truncated[*index as usize])
				.collect::<Vec<_>>()
		);
		Ok(())
	}
);

test_vk!(
	replay_buffer_reset_and_contract_failures_are_explicit,
	runtime,
	{
		let replay = ReplayBuffer::new(
			&runtime,
			ReplayConfig {
				capacity: 3,
				observation_shape: vec![2],
				action_shape: vec![],
				action_dtype: oa::DType::I32,
			},
		)?;
		assert_eq!(
			replay
				.sample(1, 1)
				.err()
				.expect("empty replay sampling was accepted")
				.kind(),
			oa::ErrorKind::FailedPrecondition
		);
		let valid = transition(&runtime, &[[1.0, 2.0]], &[1], &[1.0], &[0], &[0])?;
		replay.append(&valid)?;
		assert_eq!(replay.len(), 1);
		assert_eq!(replay.cursor(), 1);
		replay.reset();
		assert!(replay.is_empty());
		assert_eq!(replay.cursor(), 0);
		assert_eq!(
			replay
				.sample(0, 1)
				.err()
				.expect("zero replay sample was accepted")
				.kind(),
			oa::ErrorKind::FailedPrecondition
		);

		let invalid = ReplayTransition::new(
			oa::Matrix::new_from_f32([1, 3], &[0.0; 3])?,
			valid.action().clone(),
			valid.next_observation().clone(),
			valid.reward().clone(),
			valid.terminated().clone(),
			valid.truncated().clone(),
		);
		assert_eq!(
			replay
				.append(&invalid)
				.expect_err("invalid replay transition was accepted")
				.kind(),
			oa::ErrorKind::InvalidArgument
		);
		assert!(replay.is_empty());
		Ok(())
	}
);

test_vk!(replay_buffer_rejects_invalid_configuration, runtime, {
	for config in [
		ReplayConfig {
			capacity: 0,
			observation_shape: vec![2],
			action_shape: vec![],
			action_dtype: oa::DType::I32,
		},
		ReplayConfig {
			capacity: 2,
			observation_shape: vec![],
			action_shape: vec![],
			action_dtype: oa::DType::I32,
		},
		ReplayConfig {
			capacity: 2,
			observation_shape: vec![2, 0],
			action_shape: vec![],
			action_dtype: oa::DType::I32,
		},
		ReplayConfig {
			capacity: 2,
			observation_shape: vec![2],
			action_shape: vec![],
			action_dtype: oa::DType::U32,
		},
	] {
		assert_eq!(
			ReplayBuffer::new(&runtime, config)
				.err()
				.expect("invalid replay configuration was accepted")
				.kind(),
			oa::ErrorKind::InvalidArgument
		);
	}
	Ok(())
});

test_vk!(
	replay_buffer_save_and_load_preserves_wraparound_cursor_and_rejects_corrupt_or_mismatched_files,
	runtime,
	{
		let dir = std::env::temp_dir().join(format!(
			"oa_replay_persist_{}_{}",
			std::process::id(),
			std::time::SystemTime::now()
				.duration_since(std::time::UNIX_EPOCH)
				.expect("clock")
				.as_nanos()
		));
		std::fs::create_dir_all(&dir).expect("create temp dir");

		// Discrete I32 replay wrapped past capacity (capacity=6, append 4 + 5 => len=6, cursor=3).
		let cfg_i32 = ReplayConfig {
			capacity: 6,
			observation_shape: vec![2],
			action_shape: vec![],
			action_dtype: oa::DType::I32,
		};
		let original = ReplayBuffer::new(&runtime, cfg_i32.clone())?;
		original.append(&transition(
			&runtime,
			&[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]],
			&[0, 1, 0, 1],
			&[1.0, -0.5, 0.25, 2.0],
			&[0, 0, 1, 0],
			&[0, 1, 0, 0],
		)?)?;
		original.append(&transition(
			&runtime,
			&[[1.1, 1.2], [1.3, 1.4], [1.5, 1.6], [1.7, 1.8], [1.9, 2.0]],
			&[1, 0, 1, 0, 1],
			&[3.0, 4.0, 5.0, 6.0, 7.0],
			&[0, 1, 0, 0, 1],
			&[1, 0, 0, 1, 0],
		)?)?;
		assert_eq!(original.len(), 6);
		assert_eq!(original.cursor(), 3);

		let replay_path = dir.join("wrapped.replay");
		original.save(&replay_path)?;

		let restored = ReplayBuffer::new(&runtime, cfg_i32.clone())?;
		restored.load_into(&replay_path)?;
		assert_eq!(restored.len(), 6);
		assert_eq!(restored.cursor(), 3);

		let s_orig = original.sample(5, 9001)?;
		let s_rest = restored.sample(5, 9001)?;
		assert_eq!(
			s_orig.observation().read_f32()?,
			s_rest.observation().read_f32()?
		);
		assert_eq!(
			s_orig.action().read::<i32>()?,
			s_rest.action().read::<i32>()?
		);
		assert_eq!(
			s_orig.next_observation().read_f32()?,
			s_rest.next_observation().read_f32()?
		);
		assert_eq!(s_orig.reward().read_f32()?, s_rest.reward().read_f32()?);
		assert_eq!(
			s_orig.terminated().read::<u8>()?,
			s_rest.terminated().read::<u8>()?
		);
		assert_eq!(
			s_orig.truncated().read::<u8>()?,
			s_rest.truncated().read::<u8>()?
		);

		// Post-restore append must overwrite the exact same wrapped physical slots (3, 4).
		let extra = transition(
			&runtime,
			&[[9.1, 9.2], [9.3, 9.4]],
			&[1, 0],
			&[-9.0, 9.0],
			&[1, 0],
			&[0, 1],
		)?;
		original.append(&extra)?;
		restored.append(&extra)?;
		assert_eq!(original.cursor(), 5);
		assert_eq!(restored.cursor(), 5);
		let s_orig2 = original.sample(6, 4242)?;
		let s_rest2 = restored.sample(6, 4242)?;
		assert_eq!(
			s_orig2.observation().read_f32()?,
			s_rest2.observation().read_f32()?
		);
		assert_eq!(
			s_orig2.action().read::<i32>()?,
			s_rest2.action().read::<i32>()?
		);
		assert_eq!(s_orig2.reward().read_f32()?, s_rest2.reward().read_f32()?);

		// Fail-closed: schema mismatch must reject without mutating destination state.
		let mismatched = ReplayBuffer::new(
			&runtime,
			ReplayConfig {
				capacity: 8,
				..cfg_i32.clone()
			},
		)?;
		mismatched.append(&transition(
			&runtime,
			&[[1.0, 2.0]],
			&[1],
			&[0.5],
			&[0],
			&[0],
		)?)?;
		let err = mismatched
			.load_into(&replay_path)
			.expect_err("mismatched replay capacity was accepted");
		assert_eq!(err.kind(), oa::ErrorKind::InvalidArgument);
		assert_eq!(mismatched.len(), 1);
		assert_eq!(mismatched.cursor(), 1);

		// Fail-closed: corrupt byte must fail checksum with CheckpointCorrupt.
		let mut raw = std::fs::read(&replay_path).expect("read replay");
		raw[16] ^= 0xff;
		let corrupt_path = dir.join("corrupt.replay");
		std::fs::write(&corrupt_path, &raw).expect("write corrupt");
		let err = restored
			.load_into(&corrupt_path)
			.expect_err("corrupt replay file was accepted");
		assert_eq!(err.kind(), oa::ErrorKind::CheckpointCorrupt);

		// Continuous F32 replay round-trip.
		let cfg_f32 = ReplayConfig {
			capacity: 4,
			observation_shape: vec![2],
			action_shape: vec![2],
			action_dtype: oa::DType::F32,
		};
		let cont = ReplayBuffer::new(&runtime, cfg_f32.clone())?;
		cont.append(&ReplayTransition::new(
			oa::Matrix::new_from_f32_on(&runtime, [3, 2], &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])?,
			oa::Matrix::new_from_f32_on(&runtime, [3, 2], &[-0.5, 0.5, 0.25, -0.25, 0.75, -0.75])?,
			oa::Matrix::new_from_f32_on(&runtime, [3, 2], &[0.2, 0.3, 0.4, 0.5, 0.6, 0.7])?,
			oa::Matrix::new_from_f32_on(&runtime, [3], &[1.0, -1.0, 0.5])?,
			oa::Matrix::new_from_slice_on(&runtime, [3], &[0_u8, 1, 0])?,
			oa::Matrix::new_from_slice_on(&runtime, [3], &[0_u8, 0, 1])?,
		))?;
		let cont_path = dir.join("cont.replay");
		cont.save(&cont_path)?;
		let cont_restored = ReplayBuffer::new(&runtime, cfg_f32)?;
		cont_restored.load_into(&cont_path)?;
		assert_eq!(cont_restored.len(), 3);
		assert_eq!(cont_restored.cursor(), 3);
		let c1 = cont.sample(4, 1234)?;
		let c2 = cont_restored.sample(4, 1234)?;
		assert_eq!(c1.action().read_f32()?, c2.action().read_f32()?);

		let _ = std::fs::remove_dir_all(&dir);
		Ok(())
	}
);
