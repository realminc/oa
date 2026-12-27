//! Unit and concurrency stress tests for OA's Phase 5 topology-aware
//! work-stealing scheduler, Chase-Lev deques, Pipes, task retraction,
//! oversubscription, QoS gate, and multi-worker E-core Slang JIT pool.

use super::scheduler::{
	CoreClass, HostTopology, TaskClass, TaskScheduler,
	deque::WorkDeque,
	topology::{CpuInfo, parse_cpu_list},
};
use std::sync::{
	Arc, Barrier, Mutex,
	atomic::{AtomicBool, AtomicUsize, Ordering},
};

#[test]
fn host_topology_probe_and_hierarchical_steal_order() {
	let parsed: Vec<u32> = parse_cpu_list("0-3, 8, 10-11").into_iter().collect();
	assert_eq!(parsed, vec![0, 1, 2, 3, 8, 10, 11]);

	let live = HostTopology::probe();
	assert!(!live.cpus.is_empty());
	assert!(!live.default_foreground_cpus().is_empty());
	assert!(!live.default_background_cpus().is_empty());
	assert!(live.recommended_jit_workers() >= 1);
	assert!(!live.summary().is_empty());

	// Synthetic dual-socket / 4-CCD topology:
	//   NUMA 0: L3 0 = CPUs 0,1 ; L3 1 = CPUs 2,3
	//   NUMA 1: L3 2 = CPUs 4,5 ; L3 3 = CPUs 6,7
	let cpus: Vec<CpuInfo> = (0..8u32)
		.map(|id| CpuInfo {
			cpu_id: id,
			core_id: id,
			package_id: id / 4,
			l3_domain: id / 2,
			numa_node: id / 4,
			max_khz: 4_500_000,
			class: CoreClass::Performance,
		})
		.collect();
	let synth = HostTopology {
		cpus,
		performance_cpus: (0..8).collect(),
		efficiency_cpus: Vec::new(),
		numa_node_count: 2,
		l3_domain_count: 4,
		is_hybrid: false,
	};
	let orders = synth.build_steal_orders(&[0, 1, 2, 3, 4, 5, 6, 7]);
	assert_eq!(orders.len(), 8);
	// Worker 0 (NUMA 0, L3 0):
	//   1st victim must be worker 1 (same L3 0),
	//   next 2 must be workers 2,3 (same NUMA 0, different L3 1),
	//   last 4 must be workers 4..7 (remote NUMA 1).
	assert_eq!(orders[0][0], 1);
	assert!(orders[0][1..3].iter().all(|&w| w == 2 || w == 3));
	assert!(orders[0][3..7].iter().all(|&w| (4..8).contains(&w)));
}

#[test]
fn chase_lev_deque_multithreaded_steal_stress_zero_loss_or_duplication() {
	const TOTAL: usize = 40_000;
	let (deque, stealer) = WorkDeque::<usize>::new(1024);
	let seen: Arc<Vec<AtomicUsize>> = Arc::new((0..TOTAL).map(|_| AtomicUsize::new(0)).collect());
	let done = Arc::new(AtomicBool::new(false));
	let remaining = Arc::new(AtomicUsize::new(TOTAL));

	let mut steal_threads = Vec::new();
	for _ in 0..4 {
		let s = stealer.clone();
		let seen_c = Arc::clone(&seen);
		let done_c = Arc::clone(&done);
		let rem_c = Arc::clone(&remaining);
		steal_threads.push(std::thread::spawn(move || {
			loop {
				if let Some(v) = s.steal_or_empty() {
					let prev = seen_c[v].fetch_add(1, Ordering::Relaxed);
					assert_eq!(prev, 0, "duplicate steal of item {v}");
					rem_c.fetch_sub(1, Ordering::Release);
				} else if done_c.load(Ordering::Acquire) && rem_c.load(Ordering::Acquire) == 0 {
					return;
				} else {
					std::thread::yield_now();
				}
			}
		}));
	}

	for i in 0..TOTAL {
		let mut item = i;
		loop {
			match deque.push(item) {
				Ok(()) => break,
				Err(returned) => {
					item = returned;
					if let Some(v) = deque.pop() {
						let prev = seen[v].fetch_add(1, Ordering::Relaxed);
						assert_eq!(prev, 0, "duplicate local pop of item {v}");
						remaining.fetch_sub(1, Ordering::Release);
					}
				}
			}
		}
		if i % 5 == 0
			&& let Some(v) = deque.pop()
		{
			let prev = seen[v].fetch_add(1, Ordering::Relaxed);
			assert_eq!(prev, 0, "duplicate local pop of item {v}");
			remaining.fetch_sub(1, Ordering::Release);
		}
	}
	done.store(true, Ordering::Release);
	while let Some(v) = deque.pop() {
		let prev = seen[v].fetch_add(1, Ordering::Relaxed);
		assert_eq!(prev, 0, "duplicate drain pop of item {v}");
		remaining.fetch_sub(1, Ordering::Release);
	}
	for t in steal_threads {
		t.join().expect("stealer thread panicked");
	}
	assert_eq!(remaining.load(Ordering::Acquire), 0);
	for (i, slot) in seen.iter().enumerate() {
		assert_eq!(slot.load(Ordering::Relaxed), 1, "item {i} count mismatch");
	}
}

#[test]
fn scheduler_nested_fork_join_task_retraction_never_deadlocks() {
	// Deliberately use 1 foreground worker to prove deep recursive waiting
	// cannot deadlock thanks to active task retraction.
	let sched = TaskScheduler::from_topology(HostTopology::fallback_homogeneous(2), Some(1), Some(1));
	fn fib(sched: &TaskScheduler, n: u32) -> u64 {
		if n <= 2 {
			return 1;
		}
		let s1 = sched.clone();
		let left = sched.spawn(TaskClass::Foreground, move || fib(&s1, n - 1));
		let right = fib(sched, n - 2);
		left.wait() + right
	}
	let s = sched.clone();
	let root = sched.spawn(TaskClass::Foreground, move || fib(&s, 11));
	assert_eq!(root.wait(), 89);
}

#[test]
fn scheduler_pipe_preserves_strict_fifo_and_mutual_exclusion() {
	let sched = TaskScheduler::from_topology(HostTopology::fallback_homogeneous(4), Some(2), Some(2));
	let pipe = sched.pipe(TaskClass::Background);
	let active = Arc::new(AtomicUsize::new(0));
	let log = Arc::new(Mutex::new(Vec::<usize>::new()));
	let mut handles = Vec::with_capacity(200);
	for i in 0..200usize {
		let active_c = Arc::clone(&active);
		let log_c = Arc::clone(&log);
		handles.push(pipe.enqueue(move || {
			let prev = active_c.fetch_add(1, Ordering::SeqCst);
			assert_eq!(prev, 0, "Pipe executed two tasks concurrently!");
			if i % 13 == 0 {
				std::thread::yield_now();
			}
			log_c.lock().expect("log lock").push(i);
			active_c.fetch_sub(1, Ordering::SeqCst);
			i * 2
		}));
	}
	for (i, handle) in handles.into_iter().enumerate() {
		assert_eq!(handle.wait(), i * 2);
	}
	let recorded = log.lock().expect("log lock");
	let expected: Vec<usize> = (0..200).collect();
	assert_eq!(*recorded, expected);
}

#[test]
fn scheduler_parallel_for_and_slice_mut_exact_coverage() {
	let sched = TaskScheduler::from_topology(HostTopology::fallback_homogeneous(4), Some(3), Some(2));
	const N: usize = 16_384;
	let hits: Vec<AtomicUsize> = (0..N).map(|_| AtomicUsize::new(0)).collect();
	sched.parallel_for(TaskClass::Foreground, N, 64, |i| {
		hits[i].fetch_add(1, Ordering::Relaxed);
	});
	for (i, h) in hits.iter().enumerate() {
		assert_eq!(h.load(Ordering::Relaxed), 1, "index {i} hit count mismatch");
	}

	let mut data = vec![0u32; 4096];
	sched.parallel_for_slice_mut(TaskClass::Background, &mut data, 32, |i, slot| {
		*slot = (i as u32).wrapping_mul(3).wrapping_add(7);
	});
	for (i, &val) in data.iter().enumerate() {
		assert_eq!(val, (i as u32).wrapping_mul(3).wrapping_add(7));
	}
}

#[test]
fn scheduler_qos_gate_and_oversubscription_standby_worker() {
	let sched = TaskScheduler::from_topology(HostTopology::fallback_homogeneous(4), Some(1), Some(1));
	assert!(!sched.is_frame_deadline_active());
	{
		let _guard = sched.enter_frame_deadline();
		assert!(sched.is_frame_deadline_active());
	}
	assert!(!sched.is_frame_deadline_active());

	// Block the lone Foreground worker inside an oversubscription scope and
	// prove a second Foreground task still completes via the woken standby
	// worker before the first unblocks.
	let blocked = Arc::new(Barrier::new(2));
	let second_done = Arc::new(AtomicBool::new(false));
	let s_clone = sched.clone();
	let b_clone = Arc::clone(&blocked);
	let done_clone = Arc::clone(&second_done);
	let first = sched.spawn(TaskClass::Foreground, move || {
		let _over = s_clone.oversubscription_scope();
		b_clone.wait();
		// Wait until the standby worker completes the second task.
		while !done_clone.load(Ordering::Acquire) {
			std::thread::yield_now();
		}
		42usize
	});
	blocked.wait();
	let second = sched.spawn(TaskClass::Foreground, move || {
		second_done.store(true, Ordering::Release);
		99usize
	});
	assert_eq!(second.wait(), 99);
	assert_eq!(first.wait(), 42);
}

#[test]
fn compile_worker_multi_session_parallel_jit_on_background_cores() {
	use crate::runtime::dna::compiler::{
		SlangCompiler, SlangStage,
		worker::{CompileArtifact, CompileRequest, CompileTask, CompileWorker},
	};
	let Ok(compiler) = SlangCompiler::open_default() else {
		// Slang runtime library is optional in minimal environments.
		return;
	};
	let bg_cpus = HostTopology::cached().default_background_cpus();
	let pool = CompileWorker::spawn_with_workers(compiler, 2, &bg_cpus)
		.expect("spawn 2-worker E-core CompileWorker pool");
	for i in 0..4u32 {
		let source = format!(
			"[[vk::binding(0, 0)]] RWStructuredBuffer<float> buf;\n\
			 [shader(\"compute\")] [numthreads(64, 1, 1)]\n\
			 void main(uint3 tid : SV_DispatchThreadID) {{ buf[tid.x] = float({i}u) + 1.0; }}\n"
		);
		pool
			.requests
			.send(CompileRequest {
				task: CompileTask::ShaderStage {
					key: format!("sched.jit.test.{i}").into_bytes(),
					source,
					entry: "main",
					stage: SlangStage::Compute,
				},
				bounded: true,
			})
			.expect("send compile request");
	}
	drop(pool.requests);
	let mut ok_count = 0usize;
	while let Ok(res) = pool.results.recv() {
		match res.result {
			Ok(CompileArtifact::StageWords { words, .. }) => {
				assert!(!words.is_empty());
				ok_count += 1;
			}
			other => panic!("unexpected compile worker outcome: {}", other.is_ok()),
		}
	}
	assert_eq!(ok_count, 4);
}

#[test]
#[ignore = "requires an admitted Vulkan device (validated on Intel Iris Xe with VK_LAYER_KHRONOS_validation)"]
fn phase5_parallel_vulkan_command_recording_and_submit_lane() {
	use crate::runtime::{
		CommandPoolKind, DeviceSelection, MeshBuffer, RuntimeBuilder, TimelineWait,
		device::logical::submit::SubmitLane,
	};

	let selection = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.and_then(|v| v.parse::<usize>().ok())
		.map_or(DeviceSelection::Automatic, DeviceSelection::Index);
	let runtime = RuntimeBuilder::new()
		.devices(selection)
		.build()
		.expect("build runtime");
	let handle = runtime.handle();
	let device = handle.device();

	const COUNT: usize = 4;
	const BYTES: usize = 4096;
	let usage = vk::BufferUsageFlags::from_raw(
		vk::BufferUsageFlagBits::TRANSFER_DST_BIT.as_raw()
			| vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT.as_raw(),
	);
	let buffers: Vec<MeshBuffer> = (0..COUNT)
		.map(|_| MeshBuffer::new(&device, BYTES, usage).expect("alloc host-visible buffer"))
		.collect();

	// Record 4 independent primary command buffers CONCURRENTLY across Foreground
	// workers using exclusive per-worker VkCommandPools (zero pool contention).
	let recorded = device
		.record_parallel_custom(CommandPoolKind::Compute, COUNT, |idx, cmd| {
			let pattern = 0x1111_0000u32 + idx as u32;
			unsafe {
				device
					.raw()
					.cmd_fill_buffer(cmd, buffers[idx].raw(), 0, BYTES as u64, pattern)
			}
			.map_err(crate::Error::from)
		})
		.expect("parallel primary command buffer recording");
	assert_eq!(recorded.len(), COUNT);

	// Submit all 4 primary command buffers in ONE atomic vkQueueSubmit2 batch
	// via the dedicated async GPU SubmitLane.
	let submit_lane = SubmitLane::spawn(Arc::clone(&device)).expect("spawn GPU SubmitLane");
	let epoch = device.host_timeline_value().expect("query timeline") + 1;
	let wrapped: Vec<Arc<_>> = recorded.into_iter().map(Arc::new).collect();
	let receipt = submit_lane
		.enqueue_batch(wrapped.clone(), epoch, Vec::<TimelineWait>::new())
		.expect("enqueue parallel batch");
	receipt.wait_submitted().expect("vkQueueSubmit2 succeeded");
	device
		.wait_host_timeline(epoch)
		.expect("GPU batch complete");

	// Verify every buffer's 1024 words match its parallel worker's fill pattern.
	let mut scratch = vec![0u8; BYTES];
	for (idx, buf) in buffers.iter().enumerate() {
		buf
			.read_prefix(&mut scratch)
			.expect("read back filled buffer");
		let expected = 0x1111_0000u32 + idx as u32;
		for chunk in scratch.as_chunks::<4>().0 {
			assert_eq!(u32::from_le_bytes(*chunk), expected);
		}
	}

	// Cleanly free all parallel-recorded command buffers on their originating
	// worker VkCommandPools before dropping Device.
	drop(submit_lane);
	for cmd_arc in wrapped {
		let cmd = Arc::try_unwrap(cmd_arc)
			.ok()
			.expect("sole command owner after submit lane drain");
		device.free(cmd);
	}
}

#[test]
#[ignore = "requires an admitted Vulkan device (validated on Intel Iris Xe with VK_LAYER_KHRONOS_validation)"]
fn phase5_heterogeneous_cpu_gpu_timeline_dag() {
	use crate::runtime::{
		CommandPoolKind, DeviceSelection, MeshBuffer, RuntimeBuilder, TimelineWait,
		scheduler::dag::HeterogeneousDag,
	};

	let selection = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.and_then(|v| v.parse::<usize>().ok())
		.map_or(DeviceSelection::Automatic, DeviceSelection::Index);
	let runtime = RuntimeBuilder::new()
		.devices(selection)
		.build()
		.expect("build runtime");
	let handle = runtime.handle();
	let device = handle.device();

	const BYTES: usize = 2048;
	let src_usage =
		vk::BufferUsageFlags::from_raw(vk::BufferUsageFlagBits::TRANSFER_SRC_BIT.as_raw());
	let dst_usage =
		vk::BufferUsageFlags::from_raw(vk::BufferUsageFlagBits::TRANSFER_DST_BIT.as_raw());
	let src = Arc::new(MeshBuffer::new(&device, BYTES, src_usage).expect("alloc src buffer"));
	let dst = Arc::new(MeshBuffer::new(&device, BYTES, dst_usage).expect("alloc dst buffer"));

	// Pre-record GPU transfer copying src -> dst.
	let mut cmds = device
		.record_parallel_custom(CommandPoolKind::Compute, 1, |_, cmd| {
			let region = vk::BufferCopy::new().set_size(BYTES as u64);
			unsafe {
				device
					.raw()
					.cmd_copy_buffer(cmd, src.raw(), dst.raw(), &[region])
			}
			.map_err(crate::Error::from)
		})
		.expect("record copy command");
	let copy_cmd = Arc::new(cmds.pop().expect("recorded copy cmd"));

	let base = device.host_timeline_value().expect("query timeline");
	let host_signal_epoch = base + 1;
	let gpu_done_epoch = base + 2;

	// Build a 3-node heterogeneous CPU -> GPU -> CPU DAG over ONE shared Vulkan
	// TimelineSemaphore:
	//   Node 0 (CPU Background): fills `src` with 0xCAFE_BABE, then calls
	//                            vkSignalSemaphore(host_signal_epoch).
	//   Node 1 (GPU Submit, concurrent root!): submits `copy_cmd` IMMEDIATELY
	//                            waiting on `host_signal_epoch` (TRANSFER_BIT),
	//                            signaling `gpu_done_epoch`.
	//   Node 2 (CPU Foreground): waits directly on `gpu_done_epoch` via
	//                            vkWaitSemaphores inside oversubscription_scope
	//                            and verifies every copied word in `dst`.
	let mut dag = HeterogeneousDag::new(Arc::clone(&device), TaskScheduler::shared().clone());
	let src_for_cpu = Arc::clone(&src);
	let _cpu_prep = dag.add_cpu(
		TaskClass::Background,
		None,
		Some(host_signal_epoch),
		move || {
			let mut payload = vec![0u8; BYTES];
			for chunk in payload.as_chunks_mut::<4>().0 {
				*chunk = 0xCAFE_BABEu32.to_le_bytes();
			}
			src_for_cpu.write_and_flush(&payload)
		},
	);
	let gpu_copy = dag.add_gpu_submit(
		vec![Arc::clone(&copy_cmd)],
		gpu_done_epoch,
		vec![TimelineWait {
			epoch: host_signal_epoch,
			stage_mask: vk::PipelineStageFlags2::from_raw(
				vk::PipelineStageFlagBits2::TRANSFER_BIT.as_raw(),
			),
		}],
	);
	let dst_for_verify = Arc::clone(&dst);
	let verified = Arc::new(AtomicBool::new(false));
	let verified_c = Arc::clone(&verified);
	let cpu_verify = dag.add_cpu(
		TaskClass::Foreground,
		Some(gpu_done_epoch),
		None,
		move || {
			let mut out = vec![0u8; BYTES];
			dst_for_verify.read_prefix(&mut out)?;
			for chunk in out.as_chunks::<4>().0 {
				assert_eq!(u32::from_le_bytes(*chunk), 0xCAFE_BABEu32);
			}
			verified_c.store(true, Ordering::Release);
			Ok(())
		},
	);
	dag.depends_on(cpu_verify, gpu_copy);

	dag.execute().expect("execute heterogeneous CPU-GPU DAG");
	assert!(verified.load(Ordering::Acquire));

	let raw_cmd = Arc::try_unwrap(copy_cmd)
		.ok()
		.expect("sole copy cmd owner after DAG");
	device.free(raw_cmd);
}

#[test]
fn spsc_async_dispatch_ring_coalesces_ops_and_preserves_order_and_errors() {
	use crate::runtime::scheduler::dispatch_ring::{AsyncDispatchQueue, spsc_ring};

	// Raw SPSC ring throughput + exact FIFO order stress across producer/consumer threads.
	const ITEMS: usize = 50_000;
	let (prod, cons) = spsc_ring::<usize>(1024);
	let consumer_thread = std::thread::spawn(move || {
		let mut expected = 0usize;
		let mut buf = Vec::with_capacity(64);
		while expected < ITEMS {
			buf.clear();
			let n = cons.drain_into(&mut buf, 64);
			if n == 0 {
				std::thread::yield_now();
				continue;
			}
			for &val in &buf {
				assert_eq!(val, expected);
				expected += 1;
			}
		}
	});
	for i in 0..ITEMS {
		let mut v = i;
		loop {
			match prod.try_push(v) {
				Ok(()) => break,
				Err(ret) => {
					v = ret;
					std::thread::yield_now();
				}
			}
		}
	}
	consumer_thread.join().expect("spsc consumer joined");

	// Coalescing AsyncDispatchQueue: enqueue 2,000 op tokens, flush, verify exact
	// FIFO order, batch coalescing (>1 op per batch), and error delivery.
	let received = Arc::new(Mutex::new(Vec::<usize>::new()));
	let batch_count = Arc::new(AtomicUsize::new(0));
	let rec_c = Arc::clone(&received);
	let bc_c = Arc::clone(&batch_count);
	let queue = AsyncDispatchQueue::<usize>::spawn("oa-test-dispatch", 256, 64, None, move |batch| {
		bc_c.fetch_add(1, Ordering::Relaxed);
		let mut guard = rec_c.lock().expect("rec lock");
		for &op in batch.iter() {
			if op == usize::MAX {
				return Err(crate::Error::invalid_argument("synthetic dispatch fault"));
			}
			guard.push(op);
		}
		Ok(())
	})
	.expect("spawn AsyncDispatchQueue");

	for i in 0..2000usize {
		queue.enqueue(i);
	}
	queue.flush().expect("flush 2000 ops cleanly");
	{
		let guard = received.lock().expect("rec lock");
		let expected: Vec<usize> = (0..2000).collect();
		assert_eq!(*guard, expected);
	}
	assert!(
		batch_count.load(Ordering::Relaxed) < 2000,
		"expected op coalescing into multi-op batches"
	);

	// Verify fence surfaces first consumer error and resets cleanly.
	queue.enqueue(usize::MAX);
	let err = queue.flush().expect_err("expected synthetic fault");
	assert_eq!(err.kind(), crate::ErrorKind::InvalidArgument);
	queue.enqueue(9999);
	queue
		.flush()
		.expect("subsequent flush succeeds after fault");
	assert_eq!(*received.lock().expect("rec lock").last().unwrap(), 9999);
}

#[test]
#[ignore = "requires an admitted Vulkan device (validated on Intel Iris Xe with VK_LAYER_KHRONOS_validation)"]
fn phase5_dna_cpu_gpu_grain_autotuner_promotes_and_demotes_with_hysteresis() {
	use crate::runtime::{
		DeviceSelection, RuntimeBuilder,
		dna::tuning::{ExecutionRoute, host_placement_signature},
	};

	let selection = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.and_then(|v| v.parse::<usize>().ok())
		.map_or(DeviceSelection::Automatic, DeviceSelection::Index);
	let runtime = RuntimeBuilder::new()
		.devices(selection)
		.build()
		.expect("build runtime");
	let handle = runtime.handle();
	let device = handle.device();

	// Unique op names so prior `.vkcache` runs cannot skew synthetic timings.
	let nonce = std::time::SystemTime::now()
		.duration_since(std::time::UNIX_EPOCH)
		.map_or(0, |d| d.as_nanos());
	let fast_accel_op = format!("test_grain_accel_wins_{nonce}");
	let fast_inline_op = format!("test_grain_inline_wins_{nonce}");

	// Case 1: Parallel/GPU is 5x faster than InlineCpu -> autotuner promotes ParallelOrGpu.
	let sig_a = host_placement_signature(&fast_accel_op, 16_384);
	for _ in 0..8 {
		device.record_grain_timing(sig_a, ExecutionRoute::InlineCpu, 500_000);
		device.record_grain_timing(sig_a, ExecutionRoute::ParallelOrGpu, 100_000);
	}
	let mut accel_picks = 0usize;
	for _ in 0..16 {
		let d = device.choose_grain_route(&fast_accel_op, 16_384);
		assert_eq!(d.signature, sig_a);
		if d.route == ExecutionRoute::ParallelOrGpu {
			accel_picks += 1;
		}
	}
	assert!(
		accel_picks >= 14,
		"expected ParallelOrGpu promotion (got {accel_picks}/16)"
	);

	// Case 2: InlineCpu is 5x faster than Parallel/GPU -> autotuner keeps InlineCpu.
	let sig_b = host_placement_signature(&fast_inline_op, 32);
	for _ in 0..8 {
		device.record_grain_timing(sig_b, ExecutionRoute::InlineCpu, 5_000);
		device.record_grain_timing(sig_b, ExecutionRoute::ParallelOrGpu, 25_000);
	}
	let mut inline_picks = 0usize;
	for _ in 0..16 {
		let d = device.choose_grain_route(&fast_inline_op, 32);
		assert_eq!(d.signature, sig_b);
		if d.route == ExecutionRoute::InlineCpu {
			inline_picks += 1;
		}
	}
	assert!(
		inline_picks >= 14,
		"expected InlineCpu selection (got {inline_picks}/16)"
	);

	// Exercise `run_autotuned_grain` end-to-end wrapper.
	let (_route, sum) =
		device.run_autotuned_grain(&fast_inline_op, 32, || 123u32 + 456u32, || 123u32 + 456u32);
	assert_eq!(sum, 579);
}
