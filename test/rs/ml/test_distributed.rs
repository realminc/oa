//! Tests for balanced-tail sharding, collectives, cross-runtime transfer,
//! synchronous multi-device DDP, and multi-process TCP DDP with fresh resume.

use std::{
	collections::BTreeSet,
	path::PathBuf,
	rc::Rc,
	sync::{
		Arc,
		atomic::{AtomicUsize, Ordering},
	},
	time::Duration,
};

use oa::{
	DType, DeviceSelection, Error, ErrorKind, Matrix, Result, Runtime,
	core::F16,
	data::{
		DataLoader, DataLoaderConfig, DistributedShard, HostDataset, HostSample, HostTensor,
		HostValues, PrefetchDataLoader, ShardedHostBatch, shard_step_indices,
	},
	ml::{
		AdamW, CheckpointManager, CheckpointManagerConfig, EvaluationReport, Module, ModuleRegistry,
		Training, TrainingConfig, TrainingFitOptions, ValidationResult,
		distributed::{
			InProcessGroup, ProcessGroup, ReduceOp, TcpProcessGroup, TcpRendezvous,
			all_reduce_accuracy_count, all_reduce_confusion_counts, all_reduce_evaluation_report,
			all_reduce_matrix, all_reduce_weighted_mean, broadcast_matrix, launch_local,
		},
		loss, matrix as ml_matrix,
		metric::{AccuracyCount, ConfusionCounts, WeightedMean},
		nn::Linear,
	},
};

struct TestMlp {
	fc1: Rc<Linear>,
	fc2: Rc<Linear>,
	registry: ModuleRegistry,
}

impl TestMlp {
	fn new_on(runtime: &Runtime, seed: u64) -> Result<Self> {
		let fc1 = Rc::new(Linear::new_with_seed_on(runtime, 4, 6, seed)?);
		let fc2 = Rc::new(Linear::new_with_seed_on(runtime, 6, 3, seed + 100)?);
		let mut registry = ModuleRegistry::new();
		registry.register_module("fc1", fc1.clone())?;
		registry.register_module("fc2", fc2.clone())?;
		Ok(Self { fc1, fc2, registry })
	}
}

impl Module for TestMlp {
	fn forward(&self, input: &Matrix) -> Result<Matrix> {
		let hidden = ml_matrix::relu(&self.fc1.forward(input)?)?;
		self.fc2.forward(&hidden)
	}

	fn registry(&self) -> &ModuleRegistry {
		&self.registry
	}
}

fn synthetic_dataset(n: usize) -> (Vec<f32>, Vec<u32>) {
	let mut x = Vec::with_capacity(n * 4);
	let mut y = Vec::with_capacity(n);
	for row in 0..n {
		let class = (row % 3) as u32;
		for col in 0..4 {
			let base = match class {
				0 => {
					if col == 0 {
						1.4
					} else {
						-0.3
					}
				}
				1 => {
					if col == 1 {
						1.4
					} else {
						-0.3
					}
				}
				_ => {
					if col >= 2 {
						1.1
					} else {
						-0.4
					}
				}
			};
			let jitter = ((row * 7 + col * 13) % 11) as f32 * 0.03 - 0.15;
			x.push(base + jitter);
		}
		y.push(class);
	}
	(x, y)
}

fn read_all_weights(model: &dyn Module) -> Result<Vec<f32>> {
	let mut out = Vec::new();
	for param in model.all_parameters()? {
		out.extend_from_slice(&param.data().read_f32()?);
	}
	Ok(out)
}

fn assert_close_slices(actual: &[f32], expected: &[f32], tol: f32, context: &str) {
	assert_eq!(
		actual.len(),
		expected.len(),
		"{context}: length mismatch {} vs {}",
		actual.len(),
		expected.len()
	);
	let mut max_diff = 0.0_f32;
	for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
		let diff = (a - e).abs();
		max_diff = max_diff.max(diff);
		assert!(
			diff <= tol,
			"{context}[{idx}]: actual {a} vs expected {e} (diff {diff} > tol {tol})"
		);
	}
	let _ = max_diff;
}

type SingleDeviceReference = (Vec<f32>, Vec<f64>, u64, u64, EvaluationReport);

fn train_single_device_reference(
	runtime: &Runtime,
	n: usize,
	local_batch_size: i32,
	world_size: usize,
	epochs: u64,
	seed: u64,
) -> Result<SingleDeviceReference> {
	Runtime::set_default(runtime.clone());
	let (x_host, y_host) = synthetic_dataset(n);
	let x = Matrix::new_from_f32_on(runtime, [n, 4], &x_host)?;
	let model = TestMlp::new_on(runtime, 42)?;
	let mut optimizer = AdamW::new(model.all_parameters()?, 0.03)?;
	let config = DataLoaderConfig {
		batch_size: local_batch_size * world_size as i32,
		shuffle: true,
		seed,
		drop_last: false,
	};
	let mut train = DataLoader::classification(runtime, x.clone(), y_host.clone(), config)?;
	let mut valid = DataLoader::classification(runtime, x, y_host, config)?;
	let history = Training::new(runtime, &mut optimizer, TrainingConfig::new())?.fit(
		&model,
		&mut train,
		epochs,
		loss::cross_entropy,
	)?;
	let eval = Training::evaluate_supervised(&model, &mut valid, loss::cross_entropy, true)?;
	let epoch_losses: Vec<f64> = history.epochs.iter().map(|e| e.loss).collect();
	Ok((
		read_all_weights(&model)?,
		epoch_losses,
		history.snapshot.step_count(),
		history.snapshot.total_samples(),
		eval,
	))
}

fn temp_test_dir(prefix: &str) -> PathBuf {
	static COUNTER: AtomicUsize = AtomicUsize::new(0);
	let id = COUNTER.fetch_add(1, Ordering::Relaxed);
	std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()))
}

#[test]
fn distributed_shard_partitions_full_uneven_and_empty_tail_steps() -> Result<()> {
	assert!(DistributedShard::new(0, 0).is_err());
	assert!(DistributedShard::new(2, 2).is_err());

	let indices: Vec<i64> = (0..27).collect();
	let s0 = DistributedShard::new(0, 2)?;
	let s1 = DistributedShard::new(1, 2)?;
	let mut seen = BTreeSet::new();
	let mut counts = Vec::new();
	for step in 0..4 {
		let a = shard_step_indices(&indices, 4, false, s0, step).expect("rank 0 step");
		let b = shard_step_indices(&indices, 4, false, s1, step).expect("rank 1 step");
		counts.push((a.len(), b.len()));
		for &idx in a.iter().chain(b.iter()) {
			assert!(seen.insert(idx), "duplicate index {idx}");
		}
	}
	assert!(shard_step_indices(&indices, 4, false, s0, 4).is_none());
	assert!(shard_step_indices(&indices, 4, false, s1, 4).is_none());
	assert_eq!(counts, vec![(4, 4), (4, 4), (4, 4), (2, 1)]);
	assert_eq!(seen.len(), 27);

	// N = 25 -> global_batch = 8 -> final step has 1 sample: rank 0 gets 1, rank 1 gets EmptyTail.
	let indices_25: Vec<i64> = (0..25).collect();
	let tail_0 = shard_step_indices(&indices_25, 4, false, s0, 3).expect("tail 0");
	let tail_1 = shard_step_indices(&indices_25, 4, false, s1, 3).expect("tail 1");
	assert_eq!(tail_0, &[24]);
	assert!(tail_1.is_empty());

	// drop_last = true drops the partial step identically on both ranks.
	assert!(shard_step_indices(&indices, 4, true, s0, 3).is_none());
	assert!(shard_step_indices(&indices, 4, true, s1, 3).is_none());

	// PrefetchDataLoader sharded with EmptyTail matches HostDataset partitioning.
	struct SeqHost(usize);
	impl HostDataset for SeqHost {
		fn len(&self) -> i64 {
			self.0 as i64
		}
		fn get_host_sample(&self, index: i64) -> Result<HostSample> {
			Ok(HostSample {
				x: HostTensor::new(vec![1], HostValues::F32(vec![index as f32]))?,
				y: None,
			})
		}
	}
	let ds = Arc::new(SeqHost(5)); // batch_size=2, world=2 -> step 0 (2,2), step 1 (1, 0 EmptyTail)
	let cfg = DataLoaderConfig {
		batch_size: 2,
		shuffle: false,
		seed: 1,
		drop_last: false,
	};
	let mut p0 = PrefetchDataLoader::new_sharded(ds.clone(), cfg, 2, s0)?;
	let mut p1 = PrefetchDataLoader::new_sharded(ds, cfg, 2, s1)?;
	assert_eq!(p0.num_batches(), 2);
	assert_eq!(p1.num_batches(), 2);
	assert!(matches!(
		p0.next_sharded_batch()?,
		Some(ShardedHostBatch::Samples(_))
	));
	assert!(matches!(
		p1.next_sharded_batch()?,
		Some(ShardedHostBatch::Samples(_))
	));
	assert!(matches!(
		p0.next_sharded_batch()?,
		Some(ShardedHostBatch::Samples(_))
	));
	assert!(matches!(
		p1.next_sharded_batch()?,
		Some(ShardedHostBatch::EmptyTail)
	));
	assert!(p0.next_sharded_batch()?.is_none());
	assert!(p1.next_sharded_batch()?.is_none());
	Ok(())
}

#[test]
fn in_process_group_collectives_reduce_broadcast_and_gather() -> Result<()> {
	let results = launch_local(3, |group| {
		let rank = group.rank();
		group.barrier()?;

		let mut bcast = if rank == 1 {
			vec![11_u8, 22, 33, 44]
		} else {
			vec![0_u8; 4]
		};
		group.broadcast_bytes(1, &mut bcast)?;
		assert_eq!(bcast, vec![11_u8, 22, 33, 44]);

		let mut f32_sum = vec![rank as f32 + 1.0, (rank as f32 + 1.0) * 2.0];
		group.all_reduce_f32(&mut f32_sum, ReduceOp::Sum)?;
		assert_eq!(f32_sum, vec![6.0, 12.0]);

		let mut f32_mean = [1.0_f32, 4.0, 7.0];
		let mut f32_mean_in = vec![f32_mean[rank]];
		group.all_reduce_f32(&mut f32_mean_in, ReduceOp::Mean)?;
		assert_eq!(f32_mean_in, vec![4.0]);

		let mut f32_max = vec![
			if rank == 2 { f32::NAN } else { rank as f32 },
			10.0 - rank as f32,
		];
		group.all_reduce_f32(&mut f32_max, ReduceOp::Max)?;
		assert!(f32_max[0].is_nan());
		assert_eq!(f32_max[1], 10.0);

		let mut f64_min = vec![(rank as f64 + 1.0) * 1.5];
		group.all_reduce_f64(&mut f64_min, ReduceOp::Min)?;
		assert_eq!(f64_min, vec![1.5]);

		let mut u64_sum = vec![rank as u64 + 10];
		group.all_reduce_u64(&mut u64_sum, ReduceOp::Sum)?;
		assert_eq!(u64_sum, vec![33]);

		let gathered = group.all_gather_bytes(format!("r{rank}").as_bytes())?;
		assert_eq!(
			gathered,
			vec![b"r0".to_vec(), b"r1".to_vec(), b"r2".to_vec()]
		);
		f32_mean[0] = f32_mean_in[0];
		Ok(f32_mean[0])
	})?;
	assert_eq!(results, vec![4.0, 4.0, 4.0]);
	Ok(())
}

#[test]
fn in_process_group_propagates_abort_mismatch_and_early_drop() -> Result<()> {
	// 1. Explicit abort / error propagation unblocks peer promptly.
	let err = launch_local(2, |group| {
		if group.rank() == 1 {
			return Err(Error::invalid_argument("injected worker failure"));
		}
		group.barrier()?;
		Ok(())
	})
	.expect_err("worker failure must abort sibling rank");
	assert!(
		err.kind() == ErrorKind::Aborted || err.kind() == ErrorKind::InvalidArgument,
		"unexpected error kind: {err:?}"
	);

	// 2. Collective op mismatch fails closed without hanging.
	let mut groups = InProcessGroup::new_world(2)?.into_iter();
	let g0 = groups.next().expect("rank 0");
	let g1 = groups.next().expect("rank 1");
	let (r0, r1) = std::thread::scope(|s| {
		let h0 = s.spawn(move || g0.barrier());
		let h1 = s.spawn(move || {
			let mut buf = [1_u8; 4];
			g1.broadcast_bytes(0, &mut buf)
		});
		(h0.join().unwrap(), h1.join().unwrap())
	});
	assert!(r0.is_err() && r1.is_err());

	// 3. Dropping one handle wakes peer waiting in barrier.
	let mut groups = InProcessGroup::new_world(2)?.into_iter();
	let g0 = groups.next().expect("rank 0");
	let g1 = groups.next().expect("rank 1");
	let wait_err = std::thread::scope(|s| {
		let h0 = s.spawn(move || g0.barrier());
		let h1 = s.spawn(move || {
			std::thread::sleep(Duration::from_millis(15));
			drop(g1);
		});
		h1.join().unwrap();
		h0.join().unwrap()
	});
	assert_eq!(wait_err.unwrap_err().kind(), ErrorKind::Aborted);
	Ok(())
}

#[test]
fn tcp_process_group_collectives_chunked_payload_and_abort_over_loopback() -> Result<()> {
	let rendezvous = TcpRendezvous::bind("127.0.0.1", 0, 2, Duration::from_secs(5))?;
	let port = rendezvous.port();

	let (r0, r1) = std::thread::scope(|scope| {
		let h1 = scope.spawn(move || -> Result<Vec<Vec<u8>>> {
			let group = TcpProcessGroup::connect(1, 2, "127.0.0.1", port, Duration::from_secs(5))?;
			group.barrier()?;

			// 10 MiB payload exceeds 8 MiB CHUNK_BYTES to prove multi-chunk framing.
			let mut large = vec![0_u8; 10 * 1024 * 1024 + 17];
			group.broadcast_bytes(0, &mut large)?;
			assert_eq!(large[0], 0x5a);
			assert_eq!(large[large.len() - 1], 0xa5);

			let mut f32s = vec![2.5_f32, -1.0];
			group.all_reduce_f32(&mut f32s, ReduceOp::Mean)?;
			assert_eq!(f32s, vec![1.5, 1.0]);

			let mut f64s = vec![3.0_f64, 9.0];
			group.all_reduce_f64(&mut f64s, ReduceOp::Sum)?;
			assert_eq!(f64s, vec![5.0, 10.0]);

			let mut u64s = vec![7_u64, 2];
			group.all_reduce_u64(&mut u64s, ReduceOp::Max)?;
			assert_eq!(u64s, vec![7, 8]);

			group.all_gather_bytes(b"worker-1")
		});

		let group0 = rendezvous.accept_rank0()?;
		group0.barrier()?;

		let mut large = vec![0x33_u8; 10 * 1024 * 1024 + 17];
		large[0] = 0x5a;
		let last = large.len() - 1;
		large[last] = 0xa5;
		group0.broadcast_bytes(0, &mut large)?;

		let mut f32s = vec![0.5_f32, 3.0];
		group0.all_reduce_f32(&mut f32s, ReduceOp::Mean)?;
		assert_eq!(f32s, vec![1.5, 1.0]);

		let mut f64s = vec![2.0_f64, 1.0];
		group0.all_reduce_f64(&mut f64s, ReduceOp::Sum)?;
		assert_eq!(f64s, vec![5.0, 10.0]);

		let mut u64s = vec![4_u64, 8];
		group0.all_reduce_u64(&mut u64s, ReduceOp::Max)?;
		assert_eq!(u64s, vec![7, 8]);

		let gathered = group0.all_gather_bytes(b"rank-0")?;
		let r1 = h1.join().expect("worker join")?;
		Ok::<_, Error>((gathered, r1))
	})?;
	assert_eq!(r0, vec![b"rank-0".to_vec(), b"worker-1".to_vec()]);
	assert_eq!(r1, r0);

	// Abort propagation over TCP: rank 1 aborts and closes, unblocking rank 0.
	let rendezvous = TcpRendezvous::bind("127.0.0.1", 0, 2, Duration::from_secs(5))?;
	let port = rendezvous.port();
	let err = std::thread::scope(|scope| {
		let h1 = scope.spawn(move || -> Result<()> {
			let group = TcpProcessGroup::connect(1, 2, "127.0.0.1", port, Duration::from_secs(5))?;
			std::thread::sleep(Duration::from_millis(20));
			group.abort("simulated rank 1 failure");
			drop(group);
			Ok(())
		});
		let group0 = rendezvous.accept_rank0()?;
		let res = group0.barrier();
		h1.join().unwrap()?;
		res
	});
	assert!(err.is_err());
	Ok(())
}

#[test]
fn distributed_metric_reductions_match_unpartitioned_oracles() -> Result<()> {
	// Unpartitioned baseline over 9 samples.
	let mut full_mean = WeightedMean::new();
	full_mean.update(10.0, 4.0)?;
	full_mean.update(7.0, 5.0)?;

	let mut full_acc = AccuracyCount::new();
	full_acc.update(3, 4);
	full_acc.update(4, 5);

	let mut full_conf = ConfusionCounts::new(3);
	full_conf.update(&[0, 1, 2, 1], &[0, 1, 1, 1])?;
	full_conf.update(&[2, 0, 2, 2, 1], &[2, 0, 0, 2, 1])?;

	let outputs = launch_local(3, |group| {
		let rank = group.rank();
		let mut wm = WeightedMean::new();
		let mut ac = AccuracyCount::new();
		let mut cc = ConfusionCounts::new(3);
		match rank {
			0 => {
				wm.update(10.0, 4.0)?;
				ac.update(3, 4);
				cc.update(&[0, 1, 2, 1], &[0, 1, 1, 1])?;
			}
			1 => {
				wm.update(7.0, 5.0)?;
				ac.update(4, 5);
				cc.update(&[2, 0, 2, 2], &[2, 0, 0, 2])?;
			}
			_ => {
				// Empty rank contributes zero without poisoning reduction.
				cc.update(&[1], &[1])?;
			}
		}
		let mut reduced_acc = all_reduce_accuracy_count(group.as_ref(), &mut ac)?;
		let reduced_wm = all_reduce_weighted_mean(group.as_ref(), wm)?;
		let reduced_cc = all_reduce_confusion_counts(group.as_ref(), &cc)?;

		let local_report = EvaluationReport {
			summary: ValidationResult {
				loss: match rank {
					0 => 2.5,
					1 => 1.4,
					_ => 0.0,
				},
				samples: match rank {
					0 => 4,
					1 => 5,
					_ => 0,
				},
				batches: u64::from(rank != 2),
			},
			correct: Some(match rank {
				0 => 3,
				1 => 4,
				_ => 0,
			}),
		};
		let reduced_eval = all_reduce_evaluation_report(group.as_ref(), local_report)?;
		Ok((
			reduced_wm.result(),
			reduced_acc.result()?,
			reduced_cc.macro_f1(),
			reduced_eval.summary.loss,
			reduced_eval.summary.samples,
			reduced_eval.accuracy().unwrap(),
		))
	})?;

	for (wm, acc, mf1, eval_loss, eval_samples, eval_acc) in outputs {
		assert!((wm - full_mean.result()).abs() < 1e-12);
		assert!((acc - 7.0 / 9.0).abs() < 1e-12);
		assert!((mf1 - full_conf.macro_f1()).abs() < 1e-12);
		assert!((eval_loss - 17.0 / 9.0).abs() < 1e-12);
		assert_eq!(eval_samples, 9);
		assert!((eval_acc - 7.0 / 9.0).abs() < 1e-12);
	}
	Ok(())
}

test_vk!(
	matrix_to_runtime_transfers_all_dtypes_and_zero_copies_same_runtime,
	rt0,
	{
		// Same-runtime transfer is a zero-copy clone sharing value_id.
		let src_same = Matrix::new_from_f32_on(&rt0, [2, 2], &[1.0, 2.0, 3.0, 4.0])?;
		let same_dst = src_same.to_runtime(&rt0)?;
		assert_eq!(same_dst.value_id(), src_same.value_id());
		assert!(same_dst.same_runtime(&src_same));

		// Cross-runtime transfer: use device 1 if present, else a second logical device on 0.
		let second_selection = if Runtime::available_devices()?.len() >= 2 {
			DeviceSelection::Index(1)
		} else {
			DeviceSelection::Index(0)
		};
		let rt1 = Runtime::builder().devices(second_selection).build()?;

		// Pending eager compute on rt0 must flush and complete before readback/copy.
		let pending = oa::matrix::add_scalar(&src_same, 10.0)?;
		let dst_f32 = pending.to_runtime(&rt1)?;
		assert!(!dst_f32.same_runtime(&pending));
		assert_eq!(dst_f32.dtype(), DType::F32);
		assert_eq!(dst_f32.shape(), &[2, 2]);
		assert_eq!(dst_f32.read_f32()?, vec![11.0, 12.0, 13.0, 14.0]);

		// Odd-length U8 (5 bytes) tests padded storage read/write parity.
		let u8_vals = vec![3_u8, 17, 42, 99, 251];
		let src_u8 = Matrix::new_from_slice_on(&rt0, [5], &u8_vals)?;
		let dst_u8 = src_u8.to_runtime(&rt1)?;
		assert_eq!(dst_u8.dtype(), DType::U8);
		assert_eq!(dst_u8.read::<u8>()?, u8_vals);

		let i32_vals = vec![-7_i32, 0, 19, -1024];
		let src_i32 = Matrix::new_from_slice_on(&rt0, [2, 2], &i32_vals)?;
		let dst_i32 = src_i32.to_runtime(&rt1)?;
		assert_eq!(dst_i32.dtype(), DType::I32);
		assert_eq!(dst_i32.read::<i32>()?, i32_vals);

		let u32_vals = vec![1_u32, 2, 3, 4];
		let src_u32 = Matrix::new_from_slice_on(&rt0, [4], &u32_vals)?;
		let dst_u32 = src_u32.to_runtime(&rt1)?;
		assert_eq!(dst_u32.dtype(), DType::U32);
		assert_eq!(dst_u32.read::<u32>()?, u32_vals);

		// Odd-length F16 (3 elements = 6 bytes -> padded 8) round-trips bit-identically.
		let f16_vals = vec![
			F16::from_bits(0x3c00),
			F16::from_bits(0xc000),
			F16::from_bits(0x3555),
		];
		let src_f16 = Matrix::new_from_slice_on(&rt0, [3], &f16_vals)?;
		let dst_f16 = src_f16.to_runtime(&rt1)?;
		assert_eq!(dst_f16.dtype(), DType::F16);
		let got_bits: Vec<u16> = dst_f16
			.read::<F16>()?
			.into_iter()
			.map(F16::to_bits)
			.collect();
		assert_eq!(got_bits, vec![0x3c00, 0xc000, 0x3555]);
		Ok(())
	}
);

test_vk!(
	distributed_matrix_collectives_preserve_runtime_and_sync_values,
	_rt,
	{
		let outputs = launch_local(2, |group| {
			let rank = group.rank();
			let rt = Runtime::builder()
				.devices(DeviceSelection::Index(0))
				.build()?;
			let src = if rank == 0 {
				Matrix::new_from_f32_on(&rt, [2, 2], &[2.0, 4.0, 6.0, 8.0])?
			} else {
				Matrix::new_from_f32_on(&rt, [2, 2], &[0.0, 0.0, 0.0, 0.0])?
			};
			let bcast = broadcast_matrix(group.as_ref(), 0, &src)?;
			assert!(bcast.same_runtime(&src));
			let reduced = all_reduce_matrix(group.as_ref(), &bcast, ReduceOp::Sum)?;
			assert!(reduced.same_runtime(&src));
			Ok((bcast.read_f32()?, reduced.read_f32()?))
		})?;
		for (bcast, reduced) in outputs {
			assert_eq!(bcast, vec![2.0, 4.0, 6.0, 8.0]);
			assert_eq!(reduced, vec![4.0, 8.0, 12.0, 16.0]);
		}
		Ok(())
	}
);

test_vk!(
	two_worker_in_process_ddp_matches_single_device_with_uneven_and_empty_tails,
	ref_rt,
	{
		for n in [27_usize, 25_usize] {
			let (ref_weights, ref_losses, ref_steps, ref_samples, ref_eval) =
				train_single_device_reference(&ref_rt, n, 4, 2, 2, 77)?;
			let (x_host, y_host) = synthetic_dataset(n);

			let worker_outputs = launch_local(2, |group| {
				let rank = group.rank();
				let rt = Runtime::builder()
					.devices(DeviceSelection::Index(0))
					.build()?;
				Runtime::set_default(rt.clone());
				let x = Matrix::new_from_f32_on(&rt, [n, 4], &x_host)?;
				// Deliberately give rank 1 a different seed to prove broadcast_model syncs it.
				let model = TestMlp::new_on(&rt, if rank == 0 { 42 } else { 999 })?;
				let mut optimizer = AdamW::new(model.all_parameters()?, 0.03)?;
				let cfg = DataLoaderConfig {
					batch_size: 4,
					shuffle: true,
					seed: 77,
					drop_last: false,
				};
				let shard = DistributedShard::new(rank, 2)?;
				let mut train =
					DataLoader::classification(&rt, x.clone(), y_host.clone(), cfg)?.with_shard(shard)?;
				let mut valid =
					DataLoader::classification(&rt, x, y_host.clone(), cfg)?.with_shard(shard)?;
				let history = Training::new(&rt, &mut optimizer, TrainingConfig::new())?.fit_distributed(
					group.as_ref(),
					&model,
					&mut train,
					2,
					loss::cross_entropy,
					TrainingFitOptions::new(),
				)?;
				let eval = Training::evaluate_distributed(
					group.as_ref(),
					&model,
					&mut valid,
					loss::cross_entropy,
					true,
				)?;
				let losses: Vec<f64> = history.epochs.iter().map(|e| e.loss).collect();
				Ok((
					read_all_weights(&model)?,
					losses,
					history.snapshot.step_count(),
					history.snapshot.total_samples(),
					eval,
				))
			})?;

			assert_eq!(worker_outputs[0].0, worker_outputs[1].0);
			for (rank, (weights, losses, steps, samples, eval)) in worker_outputs.iter().enumerate() {
				assert_close_slices(
					weights,
					&ref_weights,
					1e-4,
					&format!("N={n} rank {rank} weights"),
				);
				assert_eq!(*steps, ref_steps, "N={n} rank {rank} step_count");
				assert_eq!(*samples, ref_samples, "N={n} rank {rank} total_samples");
				for (ep, (&actual_l, &ref_l)) in losses.iter().zip(ref_losses.iter()).enumerate() {
					assert!(
						(actual_l - ref_l).abs() < 1e-4,
						"N={n} rank {rank} epoch {ep} loss {actual_l} vs {ref_l}"
					);
				}
				assert!(
					(eval.summary.loss - ref_eval.summary.loss).abs() < 1e-4,
					"N={n} rank {rank} eval loss {} vs {}",
					eval.summary.loss,
					ref_eval.summary.loss
				);
				assert_eq!(eval.summary.samples, ref_eval.summary.samples);
				assert_eq!(eval.correct, ref_eval.correct);
			}
		}
		Ok(())
	}
);

test_vk!(
	heterogeneous_two_device_ddp_matches_single_device,
	ref_rt,
	"requires at least two enumerated Vulkan devices (e.g. hardware GPU + llvmpipe)",
	{
		let devices = Runtime::available_devices()?;
		if devices.len() < 2 {
			eprintln!("heterogeneous_two_device_ddp_matches_single_device: skipped (<2 Vulkan devices)");
			return Ok(());
		}

		let n = 27_usize;
		let (ref_weights, _, ref_steps, ref_samples, ref_eval) =
			train_single_device_reference(&ref_rt, n, 4, 2, 2, 19)?;
		let (x_host, y_host) = synthetic_dataset(n);

		let outputs = launch_local(2, |group| {
			let rank = group.rank();
			let rt = Runtime::builder()
				.devices(DeviceSelection::Index(rank))
				.build()?;
			Runtime::set_default(rt.clone());
			let x = Matrix::new_from_f32_on(&rt, [n, 4], &x_host)?;
			let model = TestMlp::new_on(&rt, if rank == 0 { 42 } else { 555 })?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.03)?;
			let cfg = DataLoaderConfig {
				batch_size: 4,
				shuffle: true,
				seed: 19,
				drop_last: false,
			};
			let shard = DistributedShard::new(rank, 2)?;
			let mut train =
				DataLoader::classification(&rt, x.clone(), y_host.clone(), cfg)?.with_shard(shard)?;
			let mut valid = DataLoader::classification(&rt, x, y_host.clone(), cfg)?.with_shard(shard)?;
			let history = Training::new(&rt, &mut optimizer, TrainingConfig::new())?.fit_distributed(
				group.as_ref(),
				&model,
				&mut train,
				2,
				loss::cross_entropy,
				TrainingFitOptions::new(),
			)?;
			let eval = Training::evaluate_distributed(
				group.as_ref(),
				&model,
				&mut valid,
				loss::cross_entropy,
				true,
			)?;
			Ok((
				read_all_weights(&model)?,
				history.snapshot.step_count(),
				history.snapshot.total_samples(),
				eval,
			))
		})?;

		assert_close_slices(
			&outputs[0].0,
			&outputs[1].0,
			1e-4,
			"heterogeneous rank 0 vs rank 1 weights",
		);
		for (rank, (weights, steps, samples, eval)) in outputs.iter().enumerate() {
			assert_close_slices(weights, &ref_weights, 1e-4, &format!("hetero rank {rank}"));
			assert_eq!(*steps, ref_steps);
			assert_eq!(*samples, ref_samples);
			assert_eq!(eval.summary.samples, ref_eval.summary.samples);
			assert!((eval.summary.loss - ref_eval.summary.loss).abs() < 1e-4);
		}
		Ok(())
	}
);

test_vk!(
	two_worker_ddp_propagates_worker_error_without_deadlock,
	_rt,
	{
		let (x_host, y_host) = synthetic_dataset(16);
		let err = launch_local(2, |group| {
			let rank = group.rank();
			let rt = Runtime::builder()
				.devices(DeviceSelection::Index(0))
				.build()?;
			Runtime::set_default(rt.clone());
			let x = Matrix::new_from_f32_on(&rt, [16, 4], &x_host)?;
			let model = TestMlp::new_on(&rt, 42)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.03)?;
			let cfg = DataLoaderConfig {
				batch_size: 4,
				shuffle: false,
				seed: 1,
				drop_last: false,
			};
			let mut train = DataLoader::classification(&rt, x, y_host.clone(), cfg)?
				.with_shard(DistributedShard::new(rank, 2)?)?;
			let mut local_calls = 0_usize;
			Training::new(&rt, &mut optimizer, TrainingConfig::new())?.fit_distributed(
				group.as_ref(),
				&model,
				&mut train,
				2,
				|pred, target| {
					local_calls += 1;
					if rank == 1 && local_calls == 2 {
						return Err(Error::invalid_argument("injected rank-1 loss failure"));
					}
					loss::cross_entropy(pred, target)
				},
				TrainingFitOptions::new(),
			)
		})
		.expect_err("rank-1 failure must abort rank 0 cleanly");
		assert!(
			err.kind() == ErrorKind::Aborted || err.kind() == ErrorKind::InvalidArgument,
			"unexpected error: {err:?}"
		);
		Ok(())
	}
);

test_vk!(
	two_worker_ddp_rank0_checkpoint_and_synchronized_resume_match_uninterrupted,
	_rt,
	{
		let n = 27_usize;
		let (x_host, y_host) = synthetic_dataset(n);
		let dir = temp_test_dir("oa-ddp-resume");
		let _cleanup = scopeguard(dir.clone());

		let manager_cfg = CheckpointManagerConfig {
			directory: dir.clone(),
			model_name: "ddp".into(),
			..CheckpointManagerConfig::new()
		};

		// Uninterrupted 2-epoch DDP baseline.
		let uninterrupted = launch_local(2, |group| {
			let rank = group.rank();
			let rt = Runtime::builder()
				.devices(DeviceSelection::Index(0))
				.build()?;
			Runtime::set_default(rt.clone());
			let x = Matrix::new_from_f32_on(&rt, [n, 4], &x_host)?;
			let model = TestMlp::new_on(&rt, if rank == 0 { 42 } else { 777 })?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.03)?;
			let cfg = DataLoaderConfig {
				batch_size: 4,
				shuffle: true,
				seed: 55,
				drop_last: false,
			};
			let shard = DistributedShard::new(rank, 2)?;
			let mut train =
				DataLoader::classification(&rt, x.clone(), y_host.clone(), cfg)?.with_shard(shard)?;
			let mut valid = DataLoader::classification(&rt, x, y_host.clone(), cfg)?.with_shard(shard)?;
			let mut validate = || {
				Training::evaluate_distributed(
					group.as_ref(),
					&model,
					&mut valid,
					loss::cross_entropy,
					true,
				)
			};
			let history = Training::new(&rt, &mut optimizer, TrainingConfig::new())?.fit_distributed(
				group.as_ref(),
				&model,
				&mut train,
				2,
				loss::cross_entropy,
				TrainingFitOptions {
					categorical_accuracy: true,
					validation: Some(&mut validate),
					..TrainingFitOptions::new()
				},
			)?;
			Ok((
				read_all_weights(&model)?,
				history.epochs.iter().map(|e| e.loss).collect::<Vec<_>>(),
			))
		})?;

		// Phase 1: run 1 epoch with rank-0 CheckpointManager.
		launch_local(2, |group| {
			let rank = group.rank();
			let rt = Runtime::builder()
				.devices(DeviceSelection::Index(0))
				.build()?;
			Runtime::set_default(rt.clone());
			let x = Matrix::new_from_f32_on(&rt, [n, 4], &x_host)?;
			let model = TestMlp::new_on(&rt, if rank == 0 { 42 } else { 777 })?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.03)?;
			let cfg = DataLoaderConfig {
				batch_size: 4,
				shuffle: true,
				seed: 55,
				drop_last: false,
			};
			let shard = DistributedShard::new(rank, 2)?;
			let mut train =
				DataLoader::classification(&rt, x.clone(), y_host.clone(), cfg)?.with_shard(shard)?;
			let mut valid = DataLoader::classification(&rt, x, y_host.clone(), cfg)?.with_shard(shard)?;
			let mut manager = if rank == 0 {
				Some(CheckpointManager::new(&rt, manager_cfg.clone())?)
			} else {
				None
			};
			let mut validate = || {
				Training::evaluate_distributed(
					group.as_ref(),
					&model,
					&mut valid,
					loss::cross_entropy,
					true,
				)
			};
			let checkpoint = manager.as_mut().map(|mgr| (mgr, &model as &dyn Module));
			Training::new(&rt, &mut optimizer, TrainingConfig::new())?.fit_distributed(
				group.as_ref(),
				&model,
				&mut train,
				1,
				loss::cross_entropy,
				TrainingFitOptions {
					categorical_accuracy: true,
					validation: Some(&mut validate),
					checkpoint,
					..TrainingFitOptions::new()
				},
			)?;
			Ok(())
		})?;

		// Phase 2: fresh models, optimizers, and sharded loaders resume epoch 2.
		let resumed = launch_local(2, |group| {
			let rank = group.rank();
			let rt = Runtime::builder()
				.devices(DeviceSelection::Index(0))
				.build()?;
			Runtime::set_default(rt.clone());
			let x = Matrix::new_from_f32_on(&rt, [n, 4], &x_host)?;
			let model = TestMlp::new_on(&rt, 0xffff)?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.03)?;
			let mut manager = CheckpointManager::new(&rt, manager_cfg.clone())?;
			manager.load_latest_into(&model, &mut optimizer)?;
			let run_state = manager.load_latest_run_state()?;
			assert_eq!(run_state.epoch, 1);

			let cfg = DataLoaderConfig {
				batch_size: 4,
				shuffle: true,
				seed: 55,
				drop_last: false,
			};
			let shard = DistributedShard::new(rank, 2)?;
			let mut train =
				DataLoader::classification(&rt, x.clone(), y_host.clone(), cfg)?.with_shard(shard)?;
			let mut valid = DataLoader::classification(&rt, x, y_host.clone(), cfg)?.with_shard(shard)?;
			let mut validate = || {
				Training::evaluate_distributed(
					group.as_ref(),
					&model,
					&mut valid,
					loss::cross_entropy,
					true,
				)
			};
			let checkpoint = if rank == 0 {
				Some((&mut manager, &model as &dyn Module))
			} else {
				None
			};
			let history = Training::new(&rt, &mut optimizer, TrainingConfig::new())?.fit_distributed(
				group.as_ref(),
				&model,
				&mut train,
				2,
				loss::cross_entropy,
				TrainingFitOptions {
					categorical_accuracy: true,
					validation: Some(&mut validate),
					checkpoint,
					resume: Some(run_state),
					..TrainingFitOptions::new()
				},
			)?;
			Ok((read_all_weights(&model)?, history.epochs[0].loss))
		})?;

		assert_eq!(resumed[0].0, uninterrupted[0].0);
		assert_eq!(resumed[1].0, uninterrupted[1].0);
		assert!((resumed[0].1 - uninterrupted[0].1[1]).abs() < 1e-12);
		Ok(())
	}
);

test_vk!(
	two_process_tcp_ddp_and_fresh_process_resume_match_single_device,
	ref_rt,
	{
		let n = 27_usize;
		let (x_host, y_host) = synthetic_dataset(n);
		let loader_cfg = DataLoaderConfig {
			batch_size: 4,
			shuffle: true,
			seed: 88,
			drop_last: false,
		};

		let run_worker =
			|group: Arc<TcpProcessGroup>, rt: &Runtime, phase: u64, dir: &PathBuf| -> Result<Vec<f32>> {
				Runtime::set_default(rt.clone());
				let rank = group.rank();
				let x = Matrix::new_from_f32_on(rt, [n, 4], &x_host)?;
				let model = TestMlp::new_on(rt, if rank == 0 && phase == 1 { 42 } else { 1234 })?;
				let mut optimizer = AdamW::new(model.all_parameters()?, 0.03)?;
				let manager_cfg = CheckpointManagerConfig {
					directory: dir.clone(),
					model_name: "tcp_ddp".into(),
					..CheckpointManagerConfig::new()
				};
				let mut manager = CheckpointManager::new(rt, manager_cfg)?;
				let resume = if phase == 2 {
					manager.load_latest_into(&model, &mut optimizer)?;
					Some(manager.load_latest_run_state()?)
				} else {
					None
				};

				let shard = DistributedShard::new(rank, 2)?;
				let mut train = DataLoader::classification(rt, x.clone(), y_host.clone(), loader_cfg)?
					.with_shard(shard)?;
				let mut valid =
					DataLoader::classification(rt, x, y_host.clone(), loader_cfg)?.with_shard(shard)?;
				let mut validate = || {
					Training::evaluate_distributed(
						group.as_ref(),
						&model,
						&mut valid,
						loss::cross_entropy,
						true,
					)
				};
				let checkpoint = if rank == 0 {
					Some((&mut manager, &model as &dyn Module))
				} else {
					None
				};
				Training::new(rt, &mut optimizer, TrainingConfig::new())?.fit_distributed(
					group.as_ref(),
					&model,
					&mut train,
					phase,
					loss::cross_entropy,
					TrainingFitOptions {
						categorical_accuracy: true,
						validation: Some(&mut validate),
						checkpoint,
						resume,
						..TrainingFitOptions::new()
					},
				)?;
				read_all_weights(&model)
			};

		if let Ok(phase_str) = std::env::var("OA_TCP_DDP_CHILD_PHASE") {
			let phase: u64 = phase_str.parse().expect("valid phase");
			let port: u16 = std::env::var("OA_TCP_DDP_PORT")
				.expect("OA_TCP_DDP_PORT")
				.parse()
				.expect("valid port");
			let dir = PathBuf::from(std::env::var_os("OA_TCP_DDP_DIR").expect("OA_TCP_DDP_DIR"));
			let group = TcpProcessGroup::connect(1, 2, "127.0.0.1", port, Duration::from_secs(10))?;
			let weights = run_worker(group, &ref_rt, phase, &dir)?;
			if phase == 2 {
				let bytes: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
				std::fs::write(dir.join("rank1-final.bin"), bytes).expect("write rank1 final");
			}
			return Ok(());
		}

		// Parent phase: single-device 2-epoch reference, then 2-process TCP DDP across
		// phase 1 (epoch 1 + checkpoint) and phase 2 (fresh OS processes resuming epoch 2).
		let (ref_weights, _, _, _, _) = train_single_device_reference(&ref_rt, n, 4, 2, 2, 88)?;
		let dir = temp_test_dir("oa-tcp-ddp-resume");
		let _cleanup = scopeguard(dir.clone());
		std::fs::create_dir_all(&dir).expect("create temp tcp ddp dir");

		let spawn_phase = |phase: u64, dir: &PathBuf| -> Result<Vec<f32>> {
			let rendezvous = TcpRendezvous::bind("127.0.0.1", 0, 2, Duration::from_secs(10))?;
			let port = rendezvous.port();
			let exe = std::env::current_exe().expect("test executable");
			let mut cmd = std::process::Command::new(exe);
			cmd
				.arg("distributed::two_process_tcp_ddp_and_fresh_process_resume_match_single_device")
				.arg("--exact")
				.arg("--ignored")
				.arg("--nocapture")
				.env("OA_TCP_DDP_CHILD_PHASE", phase.to_string())
				.env("OA_TCP_DDP_PORT", port.to_string())
				.env("OA_TCP_DDP_DIR", dir);
			if let Ok(idx) = std::env::var("OA_TEST_DEVICE_INDEX") {
				cmd.env("OA_TEST_DEVICE_INDEX", idx);
			}
			let mut child = cmd.spawn().expect("spawn tcp ddp child");
			let res = (|| -> Result<Vec<f32>> {
				let group0 = rendezvous.accept_rank0()?;
				run_worker(group0, &ref_rt, phase, dir)
			})();
			let status = child.wait().expect("wait tcp ddp child");
			let w0 = res?;
			assert!(status.success(), "tcp ddp child phase {phase} failed");
			Ok(w0)
		};

		let _ = spawn_phase(1, &dir)?;
		let rank0_final = spawn_phase(2, &dir)?;
		let bytes = std::fs::read(dir.join("rank1-final.bin")).expect("read rank1 final weights");
		let (chunks, _) = bytes.as_chunks::<4>();
		let rank1_final: Vec<f32> = chunks
			.iter()
			.map(|chunk| f32::from_le_bytes(*chunk))
			.collect();

		assert_eq!(rank0_final, rank1_final);
		assert_close_slices(
			&rank0_final,
			&ref_weights,
			1e-4,
			"2-process TCP DDP vs single-device",
		);
		Ok(())
	}
);

fn scopeguard(path: PathBuf) -> impl Drop {
	struct Guard(PathBuf);
	impl Drop for Guard {
		fn drop(&mut self) {
			let _ = std::fs::remove_dir_all(&self.0);
		}
	}
	Guard(path)
}
