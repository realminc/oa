//! Topology-aware work-stealing task scheduler for OA's unified Graphics and
//! HPC/AI-ML runtime.
//!
//! Combines:
//! - Hybrid P-core / E-core + L3/CCD + NUMA hardware topology discovery
//! - Lock-free Chase-Lev per-worker deques with topology-hierarchical stealing
//! - Isolated `Foreground` (P-core latency) vs `Background` (E-core throughput)
//!   pools with lazy standby oversubscription
//! - Task retraction on `TaskHandle::wait()` (zero nested fork-join deadlocks)
//! - Lightweight serialized `Pipe` lanes (zero extra OS threads)
//! - Frame-deadline `QosGate` cooperation for concurrent rendering + ML.

pub(crate) mod dag;
pub(crate) mod deque;
pub(crate) mod dispatch_ring;
pub(crate) mod pipe;
pub(crate) mod pool;
pub(crate) mod topology;

pub(crate) use pipe::Pipe;
pub(crate) use pool::TaskClass;
#[allow(unused_imports)]
pub(crate) use topology::CoreClass;
pub(crate) use topology::{HostTopology, lower_current_thread_priority, pin_current_thread};

use pool::{ClassPool, Runnable, SchedulerCore};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

struct TaskSlot<T> {
	result: Mutex<Option<T>>,
	ready: Condvar,
}

/// Handle to a scheduled task supporting zero-deadlock task retraction on
/// [`TaskHandle::wait`].
pub(crate) struct TaskHandle<T> {
	slot: Arc<TaskSlot<T>>,
	pool: Arc<ClassPool>,
}

impl<T: Send + 'static> TaskHandle<T> {
	pub(crate) fn pair<F>(pool: Arc<ClassPool>, work: F) -> (Self, Runnable)
	where
		F: FnOnce() -> T + Send + 'static,
	{
		let slot = Arc::new(TaskSlot {
			result: Mutex::new(None),
			ready: Condvar::new(),
		});
		let producer = Arc::clone(&slot);
		let runnable: Runnable = Box::new(move || {
			let value = work();
			if let Ok(mut guard) = producer.result.lock() {
				*guard = Some(value);
				producer.ready.notify_all();
			}
		});
		(Self { slot, pool }, runnable)
	}

	/// Non-blocking completion poll.
	#[allow(dead_code)]
	pub(crate) fn is_done(&self) -> bool {
		self.slot.result.lock().is_ok_and(|g| g.is_some())
	}

	/// Wait for the task result, actively helping execute ready tasks from the
	/// same pool (task retraction) instead of blocking a worker thread.
	pub(crate) fn wait(self) -> T {
		loop {
			if let Ok(mut guard) = self.slot.result.lock()
				&& let Some(value) = guard.take()
			{
				return value;
			}
			// Help drain ready work while waiting so nested fork-join graphs
			// never deadlock even with 1 worker.
			if self.pool.try_help_one() {
				continue;
			}
			let mut guard = self.slot.result.lock().expect("task slot mutex poisoned");
			if let Some(value) = guard.take() {
				return value;
			}
			let (mut guard, _) = self
				.slot
				.ready
				.wait_timeout(guard, std::time::Duration::from_micros(250))
				.expect("task slot condvar poisoned");
			if let Some(value) = guard.take() {
				return value;
			}
		}
	}
}

/// RAII guard marking an active frame rendering deadline in [`QosGate`].
#[allow(dead_code)]
pub(crate) struct QosFrameGuard {
	core: Arc<SchedulerCore>,
}

impl Drop for QosFrameGuard {
	fn drop(&mut self) {
		self.core.qos.exit();
	}
}

/// RAII guard for UE 5.9-style standby oversubscription while a Foreground
/// worker performs a blocking syscall or external wait.
#[allow(dead_code)]
pub(crate) struct OversubscriptionGuard {
	pool: Arc<ClassPool>,
	active: bool,
}

impl Drop for OversubscriptionGuard {
	fn drop(&mut self) {
		if self.active {
			self.pool.exit_oversubscription();
		}
	}
}

/// Handle to OA's topology-aware multi-class work-stealing scheduler.
#[derive(Clone)]
pub(crate) struct TaskScheduler {
	core: Arc<SchedulerCore>,
}

impl TaskScheduler {
	/// Process-wide shared default scheduler lazily initialized from the probed
	/// host topology so independent runtimes and asset loaders share one bounded
	/// set of P-core / E-core workers without oversubscribing the machine.
	pub(crate) fn shared() -> &'static Self {
		static SHARED: OnceLock<TaskScheduler> = OnceLock::new();
		SHARED.get_or_init(|| Self::from_topology(HostTopology::cached().clone(), None, None))
	}

	/// Build an isolated scheduler with explicit worker counts (used by tests
	/// and dedicated runtime domains).
	pub(crate) fn from_topology(
		topology: HostTopology,
		foreground_workers: Option<usize>,
		background_workers: Option<usize>,
	) -> Self {
		Self {
			core: SchedulerCore::new(topology, foreground_workers, background_workers),
		}
	}

	pub(crate) fn topology(&self) -> &HostTopology {
		&self.core.topology
	}

	pub(crate) fn worker_count(&self, class: TaskClass) -> usize {
		self.core.pool(class).worker_count()
	}

	#[cfg_attr(not(test), allow(dead_code))]
	pub(crate) fn core_pool(&self, class: TaskClass) -> Arc<ClassPool> {
		Arc::clone(self.core.pool(class))
	}

	/// Spawn a fire-and-forget task on `class`.
	#[cfg_attr(not(test), allow(dead_code))]
	pub(crate) fn spawn_detached<F>(&self, class: TaskClass, work: F)
	where
		F: FnOnce() + Send + 'static,
	{
		self.core.pool(class).submit(Box::new(work));
	}

	/// Spawn a task returning `T` and a retraction-capable [`TaskHandle`].
	pub(crate) fn spawn<F, T>(&self, class: TaskClass, work: F) -> TaskHandle<T>
	where
		F: FnOnce() -> T + Send + 'static,
		T: Send + 'static,
	{
		let pool = Arc::clone(self.core.pool(class));
		let (handle, runnable) = TaskHandle::pair(Arc::clone(&pool), work);
		pool.submit(runnable);
		handle
	}

	/// Create a lightweight serialized FIFO [`Pipe`] multiplexed onto `class`.
	#[allow(dead_code)]
	pub(crate) fn pipe(&self, class: TaskClass) -> Pipe {
		Pipe::new(self, class)
	}

	/// Signal an active viewport/frame rendering deadline for QoS cooperation.
	#[allow(dead_code)]
	pub(crate) fn enter_frame_deadline(&self) -> QosFrameGuard {
		self.core.qos.enter();
		QosFrameGuard {
			core: Arc::clone(&self.core),
		}
	}

	/// Query whether a frame deadline is currently active.
	#[allow(dead_code)]
	pub(crate) fn is_frame_deadline_active(&self) -> bool {
		self.core.qos.is_deadline_active()
	}

	/// Enter a standby oversubscription scope while the current Foreground
	/// worker performs a blocking wait.
	#[allow(dead_code)]
	pub(crate) fn oversubscription_scope(&self) -> OversubscriptionGuard {
		let pool = Arc::clone(&self.core.foreground);
		let active = pool.enter_oversubscription();
		OversubscriptionGuard { pool, active }
	}

	/// Execute `body(index)` for `index in 0..count` in parallel chunks across
	/// `class` workers, using the calling thread as an active participant and
	/// falling back to zero-overhead inline execution when `count <= grain`.
	pub(crate) fn parallel_for<F>(&self, class: TaskClass, count: usize, grain: usize, body: F)
	where
		F: Fn(usize) + Sync,
	{
		if count == 0 {
			return;
		}
		let grain = grain.max(1);
		let workers = self.worker_count(class).max(1);
		if count <= grain || workers == 1 {
			for i in 0..count {
				body(i);
			}
			return;
		}
		let chunk = (count / (workers * 2)).max(grain);
		let next = std::sync::atomic::AtomicUsize::new(0);
		let body_ref: &F = &body;
		let next_ref: &std::sync::atomic::AtomicUsize = &next;
		let tasks = workers.min(count.div_ceil(chunk));

		// RAII guard ensures every spawned worker finishes before this stack
		// frame exits—even if `body` panics on the calling thread.
		struct JoinOnDrop(Vec<TaskHandle<Option<Box<dyn std::any::Any + Send + 'static>>>>);
		impl Drop for JoinOnDrop {
			fn drop(&mut self) {
				for handle in self.0.drain(..) {
					let _ = handle.wait();
				}
			}
		}

		// SAFETY: `JoinOnDrop` guarantees every spawned task completes before
		// `parallel_for` returns or unwinds, so `&body` and `&next` outlive all
		// worker closures.
		let body_addr = body_ref as *const F as usize;
		let next_addr = next_ref as *const std::sync::atomic::AtomicUsize as usize;
		let mut handles = JoinOnDrop(Vec::with_capacity(tasks.saturating_sub(1)));
		for _ in 0..tasks.saturating_sub(1) {
			handles.0.push(self.spawn(class, move || {
				// SAFETY: Synchronized by `JoinOnDrop` before stack frame exit;
				// `F: Sync` and `AtomicUsize: Sync`.
				let body = unsafe { &*(body_addr as *const F) };
				let next = unsafe { &*(next_addr as *const std::sync::atomic::AtomicUsize) };
				std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
					loop {
						let start = next.fetch_add(chunk, std::sync::atomic::Ordering::Relaxed);
						if start >= count {
							break;
						}
						let end = (start + chunk).min(count);
						for i in start..end {
							body(i);
						}
					}
				}))
				.err()
			}));
		}
		loop {
			let start = next.fetch_add(chunk, std::sync::atomic::Ordering::Relaxed);
			if start >= count {
				break;
			}
			let end = (start + chunk).min(count);
			for i in start..end {
				body(i);
			}
		}
		let mut first_panic = None;
		for handle in handles.0.drain(..) {
			if let Some(payload) = handle.wait()
				&& first_panic.is_none()
			{
				first_panic = Some(payload);
			}
		}
		if let Some(payload) = first_panic {
			std::panic::resume_unwind(payload);
		}
	}

	/// Execute `body(index, item)` in parallel over `&mut [T]` with disjoint
	/// per-element mutable access and zero unsafe at call sites.
	#[allow(dead_code)]
	pub(crate) fn parallel_for_slice_mut<T, F>(
		&self,
		class: TaskClass,
		slice: &mut [T],
		grain: usize,
		body: F,
	) where
		T: Send,
		F: Fn(usize, &mut T) + Sync,
	{
		let len = slice.len();
		if len == 0 {
			return;
		}
		let base_addr = slice.as_mut_ptr() as usize;
		self.parallel_for(class, len, grain, |i| {
			// SAFETY: `parallel_for` visits every index `i in 0..len` at most
			// once across all workers, guaranteeing unique `&mut T` per index.
			let item = unsafe { &mut *(base_addr as *mut T).add(i) };
			body(i, item);
		});
	}
}
