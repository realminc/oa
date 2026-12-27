//! Topology-aware dual-class work-stealing pool engine with task retraction,
//! standby oversubscription, and frame-deadline QoS cooperation.

use super::deque::{Stealer, WorkDeque};
use super::topology::{HostTopology, lower_current_thread_priority, pin_current_thread};
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Capacity of each worker's local Chase-Lev deque (power of two).
const LOCAL_DEQUE_CAPACITY: usize = 512;
/// Short spin count before parking on the class condvar (matches UE 5.9's
/// `WorkerSpinCycles` latency-vs-power sweet spot).
const FOREGROUND_SPIN_ITERS: u32 = 48;
const BACKGROUND_SPIN_ITERS: u32 = 8;

/// Scheduling priority / latency class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TaskClass {
	/// Latency-critical work pinned to physical Performance (P) cores. Never
	/// stolen onto Efficiency (E) cores.
	Foreground,
	/// High-throughput non-frame-blocking work (JIT compile, asset decode,
	/// dataset prefetch) pinned to Efficiency (E) cores / lower OS priority.
	Background,
}

pub(crate) type Runnable = Box<dyn FnOnce() + Send + 'static>;

/// Frame-deadline QoS gate coordinating concurrent real-time rendering and
/// background ML/compile workloads.
pub(crate) struct QosGate {
	active_deadlines: AtomicU32,
	/// On hybrid CPUs where Background runs on physically separate E-cores,
	/// background workers do not contend with Foreground P-cores for CPU cycles.
	background_isolated: bool,
}

impl QosGate {
	pub(crate) fn new(background_isolated: bool) -> Self {
		Self {
			active_deadlines: AtomicU32::new(0),
			background_isolated,
		}
	}

	pub(crate) fn enter(&self) {
		self.active_deadlines.fetch_add(1, Ordering::Release);
	}

	pub(crate) fn exit(&self) {
		self.active_deadlines.fetch_sub(1, Ordering::Release);
	}

	pub(crate) fn is_deadline_active(&self) -> bool {
		self.active_deadlines.load(Ordering::Acquire) > 0
	}

	#[inline]
	fn should_yield_background(&self) -> bool {
		!self.background_isolated && self.is_deadline_active()
	}
}

/// Shared state for one worker class (`Foreground` or `Background`).
pub(crate) struct ClassPool {
	class: TaskClass,
	injector: Mutex<VecDeque<Runnable>>,
	stealers: Vec<Stealer<Runnable>>,
	steal_orders: Vec<Vec<usize>>,
	park_lock: Mutex<()>,
	park_cv: Condvar,
	sleeping: AtomicUsize,
	shutdown: AtomicBool,
	/// Oversubscription support (Foreground only).
	standby_needed: AtomicUsize,
	standby_spawned: AtomicUsize,
	standby_max: usize,
	standby_lock: Mutex<()>,
	standby_cv: Condvar,
	standby_handles: Mutex<Vec<std::thread::JoinHandle<()>>>,
	foreground_cpus: Vec<u32>,
	qos: Arc<QosGate>,
}

/// Thread-local context installed on every scheduler worker thread so nested
/// `spawn`, `parallel_for`, and `TaskHandle::wait` (task retraction) run with
/// zero mutex contention.
#[derive(Clone, Copy)]
struct WorkerTls {
	pool_ptr: *const ClassPool,
	worker_index: usize,
	deque_ptr: *const WorkDeque<Runnable>,
	class: TaskClass,
}

thread_local! {
	static WORKER_TLS: Cell<Option<WorkerTls>> = const { Cell::new(None) };
}

struct WorkerTlsGuard;
impl Drop for WorkerTlsGuard {
	fn drop(&mut self) {
		WORKER_TLS.with(|cell| cell.set(None));
	}
}

/// Shared backing store for [`super::TaskScheduler`].
pub(crate) struct SchedulerCore {
	pub(crate) topology: HostTopology,
	pub(crate) foreground: Arc<ClassPool>,
	pub(crate) background: Arc<ClassPool>,
	pub(crate) qos: Arc<QosGate>,
	fg_threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
	bg_threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl SchedulerCore {
	pub(crate) fn new(
		topology: HostTopology,
		fg_count: Option<usize>,
		bg_count: Option<usize>,
	) -> Arc<Self> {
		let mut fg_cpus = topology.default_foreground_cpus();
		if let Some(n) = fg_count {
			let n = n.max(1);
			if fg_cpus.is_empty() {
				fg_cpus = vec![0; n];
			} else {
				fg_cpus = (0..n).map(|i| fg_cpus[i % fg_cpus.len()]).collect();
			}
		}
		let mut bg_cpus = topology.default_background_cpus();
		if let Some(n) = bg_count {
			let n = n.max(1);
			if bg_cpus.is_empty() {
				bg_cpus = vec![0; n];
			} else {
				bg_cpus = (0..n).map(|i| bg_cpus[i % bg_cpus.len()]).collect();
			}
		} else if bg_cpus.len() > 8 {
			bg_cpus.truncate(8);
		}
		if fg_cpus.is_empty() {
			fg_cpus.push(0);
		}
		if bg_cpus.is_empty() {
			bg_cpus.push(fg_cpus[0]);
		}

		let qos = Arc::new(QosGate::new(topology.is_hybrid));
		let (foreground, fg_deques) = ClassPool::build(
			TaskClass::Foreground,
			&topology,
			&fg_cpus,
			fg_cpus.len().min(4),
			Arc::clone(&qos),
		);
		let (background, bg_deques) = ClassPool::build(
			TaskClass::Background,
			&topology,
			&bg_cpus,
			0,
			Arc::clone(&qos),
		);

		let fg_threads = spawn_pool_workers(&foreground, fg_deques, &fg_cpus, "oa-fg");
		let bg_threads = spawn_pool_workers(&background, bg_deques, &bg_cpus, "oa-bg");

		Arc::new(Self {
			topology,
			foreground,
			background,
			qos,
			fg_threads: Mutex::new(fg_threads),
			bg_threads: Mutex::new(bg_threads),
		})
	}

	pub(crate) fn pool(&self, class: TaskClass) -> &Arc<ClassPool> {
		match class {
			TaskClass::Foreground => &self.foreground,
			TaskClass::Background => &self.background,
		}
	}

	pub(crate) fn shutdown(&self) {
		self.foreground.signal_shutdown();
		self.background.signal_shutdown();
		if let Ok(mut threads) = self.fg_threads.lock() {
			for handle in threads.drain(..) {
				let _ = handle.join();
			}
		}
		if let Ok(mut threads) = self.bg_threads.lock() {
			for handle in threads.drain(..) {
				let _ = handle.join();
			}
		}
		self.foreground.join_standby();
	}
}

impl Drop for SchedulerCore {
	fn drop(&mut self) {
		self.shutdown();
	}
}

impl ClassPool {
	fn build(
		class: TaskClass,
		topology: &HostTopology,
		worker_cpus: &[u32],
		standby_max: usize,
		qos: Arc<QosGate>,
	) -> (Arc<Self>, Vec<WorkDeque<Runnable>>) {
		let mut deques = Vec::with_capacity(worker_cpus.len());
		let mut stealers = Vec::with_capacity(worker_cpus.len());
		for _ in 0..worker_cpus.len() {
			let (d, s) = WorkDeque::new(LOCAL_DEQUE_CAPACITY);
			deques.push(d);
			stealers.push(s);
		}
		let steal_orders = topology.build_steal_orders(worker_cpus);
		let pool = Arc::new(Self {
			class,
			injector: Mutex::new(VecDeque::new()),
			stealers,
			steal_orders,
			park_lock: Mutex::new(()),
			park_cv: Condvar::new(),
			sleeping: AtomicUsize::new(0),
			shutdown: AtomicBool::new(false),
			standby_needed: AtomicUsize::new(0),
			standby_spawned: AtomicUsize::new(0),
			standby_max,
			standby_lock: Mutex::new(()),
			standby_cv: Condvar::new(),
			standby_handles: Mutex::new(Vec::new()),
			foreground_cpus: worker_cpus.to_vec(),
			qos,
		});
		(pool, deques)
	}

	pub(crate) fn worker_count(&self) -> usize {
		self.stealers.len()
	}

	/// Submit a runnable task to this class pool. If called from a worker
	/// belonging to this exact pool, pushes lock-free to its local Chase-Lev
	/// deque; otherwise pushes to the global injector queue.
	pub(crate) fn submit(&self, task: Runnable) {
		let pushed_locally = WORKER_TLS.with(|cell| {
			if let Some(ctx) = cell.get()
				&& std::ptr::eq(ctx.pool_ptr, self as *const ClassPool)
			{
				// SAFETY: `ctx.deque_ptr` lives on the worker's own stack frame
				// and is cleared on exit by `WorkerTlsGuard`.
				let deque = unsafe { &*ctx.deque_ptr };
				return match deque.push(task) {
					Ok(()) => Ok(()),
					Err(overflow) => Err(overflow),
				};
			}
			Err(task)
		});
		if let Err(task) = pushed_locally
			&& let Ok(mut queue) = self.injector.lock()
		{
			queue.push_back(task);
		}
		self.wake_one();
	}

	/// Wake one sleeping worker if any are parked.
	///
	/// Uses a `SeqCst` fence after enqueueing work paired with the worker's
	/// `SeqCst` `sleeping.fetch_add(1)` *before* its final `find_work()` check
	/// under `park_lock` (Dekker pattern), eliminating lost wakeups while
	/// keeping the active fast path completely lock-free.
	#[inline]
	fn wake_one(&self) {
		std::sync::atomic::fence(Ordering::SeqCst);
		if self.sleeping.load(Ordering::SeqCst) > 0 {
			let _guard = self.park_lock.lock();
			self.park_cv.notify_one();
		}
		if self.standby_needed.load(Ordering::Acquire) > 0 {
			let _guard = self.standby_lock.lock();
			self.standby_cv.notify_one();
		}
	}

	fn signal_shutdown(&self) {
		self.shutdown.store(true, Ordering::SeqCst);
		{
			let _guard = self.park_lock.lock();
			self.park_cv.notify_all();
		}
		{
			let _guard = self.standby_lock.lock();
			self.standby_cv.notify_all();
		}
	}

	fn join_standby(&self) {
		if let Ok(mut handles) = self.standby_handles.lock() {
			for handle in handles.drain(..) {
				let _ = handle.join();
			}
		}
	}

	/// Enter a blocking oversubscription scope on a Foreground worker, waking or
	/// lazily spawning a standby worker so P-cores remain saturated while the
	/// caller blocks on I/O or an external wait.
	pub(crate) fn enter_oversubscription(self: &Arc<Self>) -> bool {
		if self.class != TaskClass::Foreground || self.standby_max == 0 {
			return false;
		}
		let needed = self.standby_needed.fetch_add(1, Ordering::AcqRel) + 1;
		if needed <= self.standby_max {
			let spawned = self.standby_spawned.load(Ordering::Acquire);
			if spawned < needed
				&& self
					.standby_spawned
					.compare_exchange(spawned, spawned + 1, Ordering::AcqRel, Ordering::Acquire)
					.is_ok()
			{
				let pool = Arc::clone(self);
				let cpus = self.foreground_cpus.clone();
				let idx = spawned;
				if let Ok(handle) = std::thread::Builder::new()
					.name(format!("oa-fg-standby-{idx}"))
					.spawn(move || standby_worker_loop(pool, &cpus, idx))
					&& let Ok(mut guard) = self.standby_handles.lock()
				{
					guard.push(handle);
				}
			}
		}
		let _guard = self.standby_lock.lock();
		self.standby_cv.notify_one();
		true
	}

	#[cfg_attr(not(test), allow(dead_code))]
	pub(crate) fn exit_oversubscription(&self) {
		self.standby_needed.fetch_sub(1, Ordering::AcqRel);
	}

	/// Pop one task from the global injector queue.
	fn pop_injector(&self) -> Option<Runnable> {
		let mut queue = self.injector.lock().ok()?;
		queue.pop_front()
	}

	/// Attempt to find work for worker `worker_index`:
	/// 1. Local LIFO pop
	/// 2. Global injector FIFO pop
	/// 3. Topology-hierarchical steal (same L3/CCD → same NUMA → remote NUMA)
	fn find_work(&self, worker_index: usize, local: &WorkDeque<Runnable>) -> Option<Runnable> {
		if let Some(task) = local.pop() {
			return Some(task);
		}
		if let Some(task) = self.pop_injector() {
			return Some(task);
		}
		if let Some(order) = self.steal_orders.get(worker_index) {
			for &victim in order {
				if let Some(task) = self.stealers[victim].steal_or_empty() {
					return Some(task);
				}
			}
		}
		None
	}

	/// Try to help execute ONE ready task on the calling thread (task retraction
	/// during `TaskHandle::wait()`). Prevents recursive fork-join deadlocks and
	/// eliminates thread wakeup latency when waiting inside the pool.
	pub(crate) fn try_help_one(&self) -> bool {
		let task = WORKER_TLS.with(|cell| {
			if let Some(ctx) = cell.get()
				&& std::ptr::eq(ctx.pool_ptr, self as *const ClassPool)
			{
				// SAFETY: Owned by the calling worker's stack frame.
				let deque = unsafe { &*ctx.deque_ptr };
				return self.find_work(ctx.worker_index, deque);
			}
			// External thread (or cross-class thread): only pop injector or
			// steal from this pool so Foreground tasks never cross onto Background.
			let can_help = cell
				.get()
				.is_none_or(|ctx| ctx.class == self.class || ctx.class == TaskClass::Foreground);
			if !can_help {
				return None;
			}
			if let Some(task) = self.pop_injector() {
				return Some(task);
			}
			for stealer in &self.stealers {
				if let Some(task) = stealer.steal_or_empty() {
					return Some(task);
				}
			}
			None
		});
		if let Some(runnable) = task {
			runnable();
			true
		} else {
			false
		}
	}
}

fn spawn_pool_workers(
	pool: &Arc<ClassPool>,
	deques: Vec<WorkDeque<Runnable>>,
	cpus: &[u32],
	prefix: &str,
) -> Vec<std::thread::JoinHandle<()>> {
	let mut handles = Vec::with_capacity(deques.len());
	for (idx, deque) in deques.into_iter().enumerate() {
		let pool = Arc::clone(pool);
		let pin_cpu = cpus[idx % cpus.len()];
		let name = format!("{prefix}-{idx}");
		if let Ok(handle) = std::thread::Builder::new()
			.name(name)
			.spawn(move || worker_loop(pool, idx, deque, pin_cpu))
		{
			handles.push(handle);
		}
	}
	handles
}

fn worker_loop(
	pool: Arc<ClassPool>,
	worker_index: usize,
	local: WorkDeque<Runnable>,
	pin_cpu: u32,
) {
	pin_current_thread(&[pin_cpu]);
	if pool.class == TaskClass::Background {
		lower_current_thread_priority();
	}
	WORKER_TLS.with(|cell| {
		cell.set(Some(WorkerTls {
			pool_ptr: Arc::as_ptr(&pool),
			worker_index,
			deque_ptr: &local as *const WorkDeque<Runnable>,
			class: pool.class,
		}));
	});
	let _tls_guard = WorkerTlsGuard;

	let spin_iters = match pool.class {
		TaskClass::Foreground => FOREGROUND_SPIN_ITERS,
		TaskClass::Background => BACKGROUND_SPIN_ITERS,
	};

	loop {
		if pool.class == TaskClass::Background && pool.qos.should_yield_background() {
			std::thread::yield_now();
		}
		if let Some(task) = pool.find_work(worker_index, &local) {
			task();
			continue;
		}
		// Adaptive short spin before parking on the condvar.
		let mut found = None;
		for _ in 0..spin_iters {
			std::hint::spin_loop();
			if let Some(task) = pool.find_work(worker_index, &local) {
				found = Some(task);
				break;
			}
			if pool.shutdown.load(Ordering::Acquire) {
				break;
			}
		}
		if let Some(task) = found {
			task();
			continue;
		}
		if pool.shutdown.load(Ordering::Acquire) {
			// Drain any remaining local or injected work before exiting.
			while let Some(task) = pool.find_work(worker_index, &local) {
				task();
			}
			return;
		}
		let guard = match pool.park_lock.lock() {
			Ok(g) => g,
			Err(_) => return,
		};
		// Announce sleeping *before* re-checking queues (Dekker SeqCst pair
		// with `wake_one`) so a concurrent submitter cannot observe
		// `sleeping == 0` after we observed empty queues.
		pool.sleeping.fetch_add(1, Ordering::SeqCst);
		if pool.shutdown.load(Ordering::SeqCst) {
			pool.sleeping.fetch_sub(1, Ordering::AcqRel);
			drop(guard);
			continue;
		}
		if let Some(task) = pool.find_work(worker_index, &local) {
			pool.sleeping.fetch_sub(1, Ordering::AcqRel);
			drop(guard);
			task();
			continue;
		}
		let _guard = pool.park_cv.wait(guard);
		pool.sleeping.fetch_sub(1, Ordering::AcqRel);
	}
}

fn standby_worker_loop(pool: Arc<ClassPool>, cpus: &[u32], idx: usize) {
	if !cpus.is_empty() {
		pin_current_thread(cpus);
	}
	loop {
		if pool.standby_needed.load(Ordering::Acquire) > idx
			&& let Some(task) = pool.pop_injector().or_else(|| {
				for s in &pool.stealers {
					if let Some(t) = s.steal_or_empty() {
						return Some(t);
					}
				}
				None
			}) {
			task();
			continue;
		}
		if pool.shutdown.load(Ordering::SeqCst) {
			return;
		}
		let guard = match pool.standby_lock.lock() {
			Ok(g) => g,
			Err(_) => return,
		};
		if pool.shutdown.load(Ordering::SeqCst) {
			return;
		}
		if pool.standby_needed.load(Ordering::Acquire) > idx {
			let has_work = pool.injector.lock().is_ok_and(|q| !q.is_empty());
			if has_work {
				drop(guard);
				continue;
			}
		}
		let _guard = pool.standby_cv.wait(guard);
	}
}
