//! Dataset, DataLoader, Subset, and stateless operation contracts.

#[macro_use]
#[path = "../support/test_vk.rs"]
mod test_vk_fixture;

// ---- shuffle ----------------------------------------------------------------

#[test]
fn shuffle_is_deterministic_for_nonzero_seed() {
	let mut a: Vec<i64> = (0..8).collect();
	let mut b: Vec<i64> = (0..8).collect();
	oa::data::shuffle(&mut a, 42).expect("shuffle");
	oa::data::shuffle(&mut b, 42).expect("shuffle");
	assert_eq!(a, b);
	assert_ne!(a, (0..8_i64).collect::<Vec<_>>());
}

#[test]
fn shuffle_produces_a_permutation() {
	let mut indices: Vec<i64> = (0..16).collect();
	oa::data::shuffle(&mut indices, 7).expect("shuffle");
	let mut sorted = indices.clone();
	sorted.sort_unstable();
	assert_eq!(sorted, (0..16_i64).collect::<Vec<_>>());
}

// ---- random_split -----------------------------------------------------------

#[test]
fn random_split_sizes_match_ratios() {
	let split = oa::data::random_split(100, 0.8, 0.1, 42).expect("split");
	// Donor implementation floors train and val; the remainder goes to test.
	assert_eq!(split.val.len(), 10);
	assert_eq!(split.train.len() + split.val.len() + split.test.len(), 100);
	assert_eq!(split.train.len(), 80);
	assert_eq!(split.test.len(), 10);
}

#[test]
fn random_split_all_indices_accounted_for() {
	let split = oa::data::random_split(50, 0.7, 0.15, 1).expect("split");
	let mut all: Vec<i64> = split
		.train
		.iter()
		.chain(&split.val)
		.chain(&split.test)
		.copied()
		.collect();
	all.sort_unstable();
	assert_eq!(all, (0..50_i64).collect::<Vec<_>>());
}

#[test]
fn random_split_empty_input_returns_empty() {
	let split = oa::data::random_split(0, 0.8, 0.1, 42).expect("split");
	assert!(split.train.is_empty());
	assert!(split.val.is_empty());
	assert!(split.test.is_empty());
}

// ---- Sample -----------------------------------------------------------------

test_vk!(sample_has_label_reflects_constructor, runtime, {
	let x = oa::Matrix::new_from_f32([2], &[1.0, 2.0])?;
	let y = oa::Matrix::new_from_f32([2], &[0.0, 1.0])?;
	let unlabeled = oa::Sample::new(x.clone());
	assert!(!unlabeled.has_label());
	let labeled = oa::Sample::new_with_label(x, y);
	assert!(labeled.has_label());
	Ok(())
});

// ---- Dataset::subset --------------------------------------------------------

struct VecDataset<'e> {
	data: Vec<Vec<f32>>,
	runtime: &'e oa::Runtime,
}

impl oa::Dataset for VecDataset<'_> {
	fn len(&self) -> i64 {
		self.data.len() as i64
	}

	fn get_item(&self, index: i64) -> oa::Result<oa::Matrix> {
		let row = &self.data[index as usize];
		oa::Matrix::new_from_f32_on(self.runtime, [row.len()], row)
	}
}

test_vk!(ds_subset_wraps_parent_correctly, runtime, {
	use oa::Dataset;
	let parent = VecDataset {
		data: vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0]],
		runtime: &runtime,
	};
	let subset = parent.subset(vec![3, 1])?;
	assert_eq!(subset.len(), 2);
	assert_eq!(subset.get_item(0)?.read_f32()?, vec![4.0]);
	assert_eq!(subset.get_item(1)?.read_f32()?, vec![2.0]);
	Ok(())
});

test_vk!(ds_shuffled_subset_is_deterministic_permutation, runtime, {
	use oa::Dataset;
	let parent = VecDataset {
		data: (0..16).map(|i| vec![i as f32]).collect(),
		runtime: &runtime,
	};
	let view = parent.shuffled_subset(7)?;
	assert_eq!(view.len(), 16);
	let mut seen: Vec<i64> = (0..16)
		.map(|index| {
			view
				.get_item(index)
				.and_then(|item| item.read_f32())
				.map(|row| row[0] as i64)
		})
		.collect::<oa::Result<_>>()?;
	seen.sort_unstable();
	assert_eq!(seen, (0..16_i64).collect::<Vec<_>>());
	let again = parent.shuffled_subset(7)?;
	assert_eq!(view.indices(), again.indices());
	Ok(())
});

// ---- DataLoader -------------------------------------------------------------

test_vk!(data_loader_exhausts_epoch_and_resets, runtime, {
	let parent = VecDataset {
		data: (0..10).map(|i| vec![i as f32]).collect(),
		runtime: &runtime,
	};
	let config = oa::DataLoaderConfig {
		batch_size: 3,
		shuffle: false,
		seed: 0,
		drop_last: false,
	};
	let mut loader = oa::DataLoader::new(&parent, config)?;
	assert_eq!(loader.num_batches(), 4); // ceil(10 / 3)
	let mut count = 0;
	while loader.next_batch()?.is_some() {
		count += 1;
	}
	assert_eq!(count, 4);
	assert!(loader.next_batch()?.is_none());
	loader.reset()?;
	assert_eq!(loader.current_batch(), 0);
	let batch = loader.next_batch()?;
	assert!(batch.is_some());
	assert!(batch.unwrap().is_valid());
	Ok(())
});

test_vk!(
	data_loader_reset_epoch_varies_order_deterministically,
	runtime,
	{
		let parent = VecDataset {
			data: (0..16).map(|i| vec![i as f32]).collect(),
			runtime: &runtime,
		};
		let config = oa::DataLoaderConfig {
			batch_size: 4,
			shuffle: true,
			seed: 11,
			drop_last: false,
		};
		let mut loader = oa::DataLoader::new(&parent, config)?;
		let drain = |loader: &mut oa::DataLoader| -> oa::Result<Vec<i64>> {
			let mut order = Vec::new();
			while let Some(batch) = loader.next_batch()? {
				order.extend(batch.x.read_f32()?.iter().map(|&value| value as i64));
			}
			Ok(order)
		};
		loader.reset_epoch(0)?;
		let epoch0 = drain(&mut loader)?;
		loader.reset_epoch(0)?;
		assert_eq!(drain(&mut loader)?, epoch0);
		loader.reset_epoch(1)?;
		let epoch1 = drain(&mut loader)?;
		assert_ne!(epoch1, epoch0);
		let mut sorted = epoch1;
		sorted.sort_unstable();
		assert_eq!(sorted, (0..16_i64).collect::<Vec<_>>());
		Ok(())
	}
);

test_vk!(data_loader_seek_restores_exact_batch_sequence, runtime, {
	let parent = VecDataset {
		data: (0..16).map(|i| vec![i as f32]).collect(),
		runtime: &runtime,
	};
	let config = oa::DataLoaderConfig {
		batch_size: 4,
		shuffle: true,
		seed: 11,
		drop_last: false,
	};
	let mut original = oa::DataLoader::new(&parent, config)?;
	// A checkpoint mid-epoch-1 records (epoch, cursor); the resume path seeks a
	// fresh loader to that position and must continue the identical sequence.
	original.reset_epoch(1)?;
	original.next_batch()?;
	original.next_batch()?;
	let cursor = original.current_batch();
	let mut restored = oa::DataLoader::new(&parent, config)?;
	restored.seek(1, cursor)?;
	assert_eq!(restored.current_batch(), cursor);
	let drain = |loader: &mut oa::DataLoader| -> oa::Result<Vec<i64>> {
		let mut order = Vec::new();
		while let Some(batch) = loader.next_batch()? {
			order.extend(batch.x.read_f32()?.iter().map(|&value| value as i64));
		}
		Ok(order)
	};
	let continued = drain(&mut restored)?;
	let remaining = drain(&mut original)?;
	assert_eq!(continued, remaining);
	assert_eq!(continued.len(), 8);
	assert!(restored.seek(1, 5).is_err());
	assert!(restored.seek(1, -1).is_err());
	// Epoch zero seeks reproduce the base reset order exactly.
	let mut base = oa::DataLoader::new(&parent, config)?;
	let base_order = drain(&mut base)?;
	let mut replayed = oa::DataLoader::new(&parent, config)?;
	replayed.seek(0, 0)?;
	assert_eq!(drain(&mut replayed)?, base_order);
	Ok(())
});

test_vk!(data_loader_drop_last_drops_incomplete_batch, runtime, {
	let parent = VecDataset {
		data: (0..10).map(|i| vec![i as f32]).collect(),
		runtime: &runtime,
	};
	let config = oa::DataLoaderConfig {
		batch_size: 3,
		shuffle: false,
		seed: 0,
		drop_last: true,
	};
	let loader = oa::DataLoader::new(&parent, config)?;
	assert_eq!(loader.num_batches(), 3); // floor(10 / 3)
	Ok(())
});

// ---- collate ----------------------------------------------------------------

test_vk!(collate_stacks_x_along_batch_dim, runtime, {
	let samples: Vec<oa::Sample> = (0..4_i64)
		.map(|i| {
			let x = oa::Matrix::new_from_f32([3], &[i as f32; 3]).expect("from_f32 in collate test");
			oa::Sample::new(x)
		})
		.collect();
	let batch = oa::data::collate(&samples)?;
	assert!(batch.is_valid());
	assert_eq!(batch.x.shape(), [4, 3]);
	assert!(batch.y.is_none());
	Ok(())
});

test_vk!(collate_stacks_y_when_all_labeled, runtime, {
	let samples: Vec<oa::Sample> = (0..3_i64)
		.map(|i| {
			let x = oa::Matrix::new_from_f32([2], &[i as f32; 2]).expect("from_f32 x in labeled collate");
			let y = oa::Matrix::new_from_f32([1], &[i as f32]).expect("from_f32 y in labeled collate");
			oa::Sample::new_with_label(x, y)
		})
		.collect();
	let batch = oa::data::collate(&samples)?;
	assert!(batch.is_valid());
	assert_eq!(batch.x.shape(), [3, 2]);
	assert!(batch.y.is_some());
	assert_eq!(batch.y.unwrap().shape(), [3, 1]);
	Ok(())
});

test_vk!(collate_stacks_integer_labels_and_byte_samples, runtime, {
	let first = oa::Sample::new_with_label(
		oa::Matrix::new_from_slice([3], &[1_u8, 2, 3])?,
		oa::Matrix::new_from_slice([], &[-4_i32])?,
	);
	let second = oa::Sample::new_with_label(
		oa::Matrix::new_from_slice([3], &[4_u8, 5, 6])?,
		oa::Matrix::new_from_slice([], &[7_i32])?,
	);
	let batch = oa::data::collate(&[first, second])?;
	assert_eq!(batch.x.shape(), [2, 3]);
	assert_eq!(batch.x.read::<u8>()?, vec![1, 2, 3, 4, 5, 6]);
	let labels = batch.y.expect("both samples have labels");
	assert_eq!(labels.shape(), [2]);
	assert_eq!(labels.read::<i32>()?, vec![-4, 7]);
	Ok(())
});

// These regressions are host-only: invalid data must not initialize Vulkan.
struct FailingDataset {
	length: i64,
	calls: std::cell::Cell<usize>,
}

impl oa::Dataset for FailingDataset {
	fn len(&self) -> i64 {
		self.length
	}
	fn get_item(&self, _: i64) -> oa::Result<oa::Matrix> {
		self.calls.set(self.calls.get() + 1);
		Err(oa::Error::callback("sample decode failed"))
	}
}

#[test]
fn invalid_loader_and_subset_inputs_fail_without_gpu() -> oa::Result<()> {
	use oa::Dataset;
	let dataset = FailingDataset {
		length: 2,
		calls: Default::default(),
	};
	for batch_size in [0, -1, i32::MIN] {
		let error = oa::DataLoader::new(
			&dataset,
			oa::DataLoaderConfig {
				batch_size,
				..Default::default()
			},
		)
		.err()
		.expect("invalid size");
		assert_eq!(error.kind(), oa::ErrorKind::InvalidArgument);
	}
	for indices in [vec![-1], vec![2], vec![i64::MAX]] {
		assert_eq!(
			dataset.subset(indices).err().expect("invalid index").kind(),
			oa::ErrorKind::OutOfRange
		);
	}
	let subset = dataset.subset(vec![1])?;
	for index in [-1, 1, i64::MAX] {
		assert_eq!(
			subset.get_item(index).err().expect("invalid index").kind(),
			oa::ErrorKind::OutOfRange
		);
		assert_eq!(
			subset
				.get_sample(index)
				.err()
				.expect("invalid index")
				.kind(),
			oa::ErrorKind::OutOfRange
		);
	}
	assert_eq!(dataset.calls.get(), 0);
	let invalid = FailingDataset {
		length: -1,
		calls: Default::default(),
	};
	assert!(oa::DataLoader::new(&invalid, Default::default()).is_err());
	assert!(invalid.subset(vec![]).is_err());
	assert_eq!(
		oa::data::collate(&[]).err().expect("empty batch").kind(),
		oa::ErrorKind::InvalidArgument
	);
	Ok(())
}

#[test]
fn loader_preserves_sample_errors_and_cursor() -> oa::Result<()> {
	let dataset = FailingDataset {
		length: 5,
		calls: Default::default(),
	};
	let mut loader = oa::DataLoader::new(
		&dataset,
		oa::DataLoaderConfig {
			batch_size: 2,
			shuffle: false,
			..Default::default()
		},
	)?;
	assert_eq!(loader.num_batches(), 3);
	for attempt in 1..=2 {
		let error = loader
			.next_batch()
			.err()
			.expect("sample failure must propagate");
		assert_eq!(error.kind(), oa::ErrorKind::CallbackFailure);
		assert_eq!(error.message(), "sample decode failed");
		assert_eq!(loader.current_batch(), 0);
		assert_eq!(dataset.calls.get(), attempt);
	}
	Ok(())
}

#[test]
fn empty_loader_is_exhausted_without_gpu() -> oa::Result<()> {
	let dataset = FailingDataset {
		length: 0,
		calls: Default::default(),
	};
	let mut loader = oa::DataLoader::new(&dataset, Default::default())?;
	assert_eq!(loader.num_batches(), 0);
	assert!(loader.next_batch()?.is_none());
	loader.reset()?;
	assert!(loader.next_batch()?.is_none());
	assert_eq!(dataset.calls.get(), 0);
	Ok(())
}

#[test]
fn split_clamps_validation_after_train_and_rejects_nonfinite_ratios() -> oa::Result<()> {
	let split = oa::data::random_split(10, 0.8, 0.8, 42)?;
	assert_eq!(split.train.len(), 8);
	// FP32 donor multiplication truncates 10 * (1 - 0.8) to one.
	assert_eq!(split.val.len(), 1);
	assert_eq!(split.test.len(), 1);
	let split = oa::data::random_split(3, 0.5, 0.0, 42)?;
	assert_eq!(
		(split.train.len(), split.val.len(), split.test.len()),
		(1, 0, 2)
	);
	for ratio in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
		assert!(oa::data::random_split(10, ratio, 0.1, 42).is_err());
		assert!(oa::data::random_split(10, 0.8, ratio, 42).is_err());
	}
	assert!(oa::data::random_split(-1, 0.8, 0.1, 42).is_err());
	assert_eq!(
		oa::data::random_split(i64::MAX, 0.8, 0.1, 42)
			.err()
			.expect("allocation bound")
			.kind(),
		oa::ErrorKind::ResourceExhausted
	);
	Ok(())
}

test_vk!(
	collate_rejects_inconsistent_labels_shapes_and_dtypes,
	runtime,
	{
		let x = oa::Matrix::new_from_f32([2], &[1.0, 2.0])?;
		let y = oa::Matrix::new_from_f32([1], &[1.0])?;
		assert!(
			oa::data::collate(&[
				oa::Sample::new(x.clone()),
				oa::Sample::new_with_label(x.clone(), y.clone())
			])
			.is_err()
		);
		assert!(oa::data::collate(&[oa::Sample::new(x.clone()), oa::Sample::new(y)]).is_err());
		// Integer dtypes are admitted; the rank ceiling is the remaining limit.
		let integers = oa::Matrix::new_from_slice([2], &[1_i32, 2])?;
		assert_eq!(
			oa::data::collate(&[oa::Sample::new(integers)])?
				.x
				.read::<i32>()?,
			vec![1, 2]
		);
		let batch = oa::data::collate(&[oa::Sample::new(x.clone()), oa::Sample::new(x)])?;
		assert_eq!(batch.x.read_f32()?, [1.0, 2.0, 1.0, 2.0]);
		Ok(())
	}
);

#[test]
fn shuffle_matches_compiled_donor_random_header() -> oa::Result<()> {
	// Oracle: compiled oa/core/std/random.h from oacpp with Random(seed).shuffle.
	for (seed, expected) in [
		(1, [7, 15, 3, 5, 0, 2, 10, 14, 1, 13, 6, 11, 8, 9, 12, 4]),
		(7, [8, 6, 4, 15, 10, 1, 3, 7, 5, 9, 2, 0, 12, 11, 13, 14]),
		(42, [15, 11, 1, 7, 13, 4, 10, 5, 14, 9, 0, 8, 6, 12, 3, 2]),
		(
			u64::MAX,
			[8, 12, 9, 15, 13, 2, 7, 14, 0, 3, 5, 10, 4, 11, 1, 6],
		),
	] {
		let mut indices: Vec<i64> = (0..16).collect();
		oa::data::shuffle(&mut indices, seed)?;
		assert_eq!(indices, expected, "seed {seed}");
	}
	Ok(())
}

test_vk!(
	single_sample_collation_preserves_values_and_metadata,
	runtime,
	{
		let x = oa::Matrix::new_from_f32([2], &[3.0, 4.0])?;
		let y = oa::Matrix::new_from_f32([1], &[1.0])?;
		let batch = oa::data::collate(&[oa::Sample::new_with_label(x, y)])?;
		assert_eq!(batch.x.shape(), [1, 2]);
		assert_eq!(batch.x.read_f32()?, [3.0, 4.0]);
		let label = batch.y.expect("labeled batch");
		assert_eq!(label.shape(), [1, 1]);
		assert_eq!(label.read_f32()?, [1.0]);
		Ok(())
	}
);

#[path = "data/test_ohlcv.rs"]
mod test_ohlcv;

// ---- PrefetchDataLoader ------------------------------------------------------

fn host_dataset(count: usize) -> oa::data::HostTensorDataset {
	let features = (0..count)
		.flat_map(|index| [index as f32, index as f32 + 0.5, index as f32 + 0.25])
		.collect::<Vec<_>>();
	let labels = (0..count).map(|index| index as u32).collect::<Vec<_>>();
	oa::data::HostTensorDataset::new(
		oa::data::HostTensor::new([count, 3], oa::data::HostValues::F32(features))
			.expect("feature tensor"),
		oa::data::HostTensor::new([count], oa::data::HostValues::U32(labels)).expect("label tensor"),
	)
	.expect("host dataset")
}

fn prefetch_config(batch_size: i32, shuffle: bool, drop_last: bool) -> oa::DataLoaderConfig {
	oa::DataLoaderConfig {
		batch_size,
		shuffle,
		seed: 11,
		drop_last,
	}
}

fn host_first_column(batch: &oa::data::HostBatch) -> Vec<f32> {
	let oa::data::HostValues::F32(values) = &batch.x.values else {
		panic!("f32 batch");
	};
	values.iter().step_by(3).copied().collect()
}

#[test]
fn prefetch_loader_iterates_the_epoch_in_order() -> oa::Result<()> {
	let dataset = std::sync::Arc::new(host_dataset(10));
	let mut loader = oa::data::PrefetchDataLoader::new(dataset, prefetch_config(3, false, false), 2)?;
	assert_eq!(loader.num_batches(), 4);
	let mut order = Vec::new();
	while let Some(batch) = loader.next_batch()? {
		order.extend(host_first_column(&batch));
	}
	assert_eq!(order, (0..10).map(|i| i as f32).collect::<Vec<_>>());
	assert!(loader.next_batch()?.is_none());
	Ok(())
}

#[test]
fn prefetch_loader_reset_epoch_reproduces_and_varies_shuffle() -> oa::Result<()> {
	let dataset = std::sync::Arc::new(host_dataset(16));
	let config = prefetch_config(4, true, false);
	let drain = |loader: &mut oa::data::PrefetchDataLoader| -> oa::Result<Vec<i64>> {
		let mut order = Vec::new();
		while let Some(batch) = loader.next_batch()? {
			order.extend(host_first_column(&batch).iter().map(|&v| v as i64));
		}
		Ok(order)
	};
	let mut loader = oa::data::PrefetchDataLoader::new(dataset.clone(), config, 2)?;
	loader.reset_epoch(0)?;
	let epoch0 = drain(&mut loader)?;
	let mut second = oa::data::PrefetchDataLoader::new(dataset, config, 2)?;
	second.reset_epoch(0)?;
	assert_eq!(drain(&mut second)?, epoch0);
	loader.reset_epoch(1)?;
	let epoch1 = drain(&mut loader)?;
	assert_ne!(epoch1, epoch0);
	let mut sorted = epoch1;
	sorted.sort_unstable();
	assert_eq!(sorted, (0..16_i64).collect::<Vec<_>>());
	Ok(())
}

#[test]
fn prefetch_loader_drop_last_drops_the_incomplete_batch() -> oa::Result<()> {
	let dataset = std::sync::Arc::new(host_dataset(10));
	let mut loader = oa::data::PrefetchDataLoader::new(dataset, prefetch_config(3, false, true), 2)?;
	assert_eq!(loader.num_batches(), 3);
	let mut count = 0;
	while loader.next_batch()?.is_some() {
		count += 1;
	}
	assert_eq!(count, 3);
	Ok(())
}

#[test]
fn prefetch_loader_delivers_worker_errors() -> oa::Result<()> {
	struct Failing;
	impl oa::data::HostDataset for Failing {
		fn len(&self) -> i64 {
			4
		}
		fn get_host_sample(&self, index: i64) -> oa::Result<oa::data::HostSample> {
			if index >= 2 {
				return Err(oa::Error::invalid_argument("synthetic read failure"));
			}
			Ok(oa::data::HostSample {
				x: oa::data::HostTensor::new([1], oa::data::HostValues::F32(vec![index as f32]))?,
				y: None,
			})
		}
	}
	let mut loader = oa::data::PrefetchDataLoader::new(
		std::sync::Arc::new(Failing),
		prefetch_config(2, false, false),
		2,
	)?;
	let first = loader.next_batch()?;
	assert!(first.is_some());
	assert!(loader.next_batch().is_err());
	assert!(loader.next_batch()?.is_none());
	Ok(())
}

#[test]
fn collate_host_rejects_mismatched_components() -> oa::Result<()> {
	let sample = |shape: &[usize]| -> oa::Result<oa::data::HostSample> {
		Ok(oa::data::HostSample {
			x: oa::data::HostTensor::new(
				shape.to_vec(),
				oa::data::HostValues::F32(vec![1.0; shape.iter().product()]),
			)?,
			y: Some(oa::data::HostTensor::new(
				vec![1],
				oa::data::HostValues::F32(vec![0.0]),
			)?),
		})
	};
	assert!(oa::data::collate_host(&[sample(&[3])?, sample(&[4])?]).is_err());
	let unlabeled = oa::data::HostSample {
		x: oa::data::HostTensor::new([3], oa::data::HostValues::F32(vec![1.0; 3]))?,
		y: None,
	};
	assert!(oa::data::collate_host(&[sample(&[3])?, unlabeled]).is_err());
	Ok(())
}

test_vk!(prefetch_loader_uploads_collated_batches, runtime, {
	let dataset = std::sync::Arc::new(host_dataset(8));
	let mut loader = oa::data::PrefetchDataLoader::new(dataset, prefetch_config(4, false, false), 2)?;
	let first = loader.next_batch_on(&runtime)?.expect("first batch");
	assert_eq!(first.x.shape(), [4, 3]);
	assert_eq!(
		first.x.read_f32()?,
		[
			0.0, 0.5, 0.25, 1.0, 1.5, 1.25, 2.0, 2.5, 2.25, 3.0, 3.5, 3.25
		]
	);
	let labels = first.y.expect("labeled batch");
	assert_eq!(labels.shape(), [4, 1]);
	let second = loader.next_batch_on(&runtime)?.expect("second batch");
	assert_eq!(second.x.shape(), [4, 3]);
	assert!(loader.next_batch_on(&runtime)?.is_none());
	Ok(())
});

#[test]
fn prefetch_loader_seek_restores_exact_batch_sequence() -> oa::Result<()> {
	let dataset = std::sync::Arc::new(host_dataset(16));
	let config = prefetch_config(4, true, false);
	let drain = |loader: &mut oa::data::PrefetchDataLoader| -> oa::Result<Vec<i64>> {
		let mut order = Vec::new();
		while let Some(batch) = loader.next_batch()? {
			order.extend(host_first_column(&batch).iter().map(|&v| v as i64));
		}
		Ok(order)
	};
	let mut original = oa::data::PrefetchDataLoader::new(dataset.clone(), config, 2)?;
	assert_eq!(original.current_batch(), 0);
	original.reset_epoch(1)?;
	assert_eq!(original.current_batch(), 0);
	assert!(original.next_batch()?.is_some());
	assert_eq!(original.current_batch(), 1);
	assert!(original.next_batch()?.is_some());
	let cursor = original.current_batch();
	assert_eq!(cursor, 2);

	let mut restored = oa::data::PrefetchDataLoader::new(dataset.clone(), config, 2)?;
	restored.seek(1, cursor)?;
	assert_eq!(restored.current_batch(), cursor);
	let continued = drain(&mut restored)?;
	let remaining = drain(&mut original)?;
	assert_eq!(continued, remaining);
	assert_eq!(continued.len(), 8);
	assert_eq!(restored.current_batch(), restored.num_batches());
	assert!(restored.next_batch()?.is_none());
	assert_eq!(restored.current_batch(), restored.num_batches());

	// Out-of-range seeks must fail without corrupting the active cursor.
	assert!(restored.seek(1, -1).is_err());
	assert!(restored.seek(1, restored.num_batches() + 1).is_err());
	assert_eq!(restored.current_batch(), restored.num_batches());

	// Seeking to epoch 0 cursor 0 reproduces the initial epoch order exactly.
	let mut base = oa::data::PrefetchDataLoader::new(dataset.clone(), config, 2)?;
	let base_order = drain(&mut base)?;
	let mut replayed = oa::data::PrefetchDataLoader::new(dataset, config, 2)?;
	replayed.seek(0, 0)?;
	assert_eq!(replayed.current_batch(), 0);
	assert_eq!(drain(&mut replayed)?, base_order);
	Ok(())
}
