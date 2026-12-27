#![cfg_attr(not(test), allow(dead_code))]
//! Unified CPU + GPU + Vulkan `TimelineSemaphore` Heterogeneous DAG Scheduler.
//!
//! Allows CPU tasks (`Foreground` / `Background` workers) and GPU submissions
//! (`Device::submit_with_waits` / `submit_batch_with_waits`) to live in one
//! acyclic execution graph with **direct CPU↔GPU timeline edges**:
//! - A CPU node can `vkSignalSemaphore` immediately on completion, launching a
//!   waiting GPU batch without round-tripping through the main thread.
//! - A CPU node can wait directly on a GPU timeline value via `vkWaitSemaphores`
//!   inside an oversubscription scope, waking the instant the GPU pass completes.

use super::{TaskClass, TaskScheduler};
use crate::runtime::{Device, RecordedCommandBuffer, TimelineWait};
use crate::{Error, Result};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Opaque handle identifying a node in a [`HeterogeneousDag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::runtime) struct DagNodeId(usize);

enum DagAction {
	/// Host CPU closure running on `class`, optionally waiting on a Vulkan
	/// timeline value before running and/or signaling a Vulkan timeline value
	/// immediately on completion (`vkSignalSemaphore`).
	Cpu {
		class: TaskClass,
		wait_gpu_timeline: Option<u64>,
		signal_gpu_timeline: Option<u64>,
		work: Option<Box<dyn FnOnce() -> Result<()> + Send + 'static>>,
	},
	/// Vulkan GPU submission of one or more primary command buffers waiting on
	/// exact `TimelineWait` values and signaling `epoch`.
	GpuSubmit {
		commands: Vec<Arc<RecordedCommandBuffer>>,
		epoch: u64,
		waits: Vec<TimelineWait>,
	},
}

struct DagNode {
	action: DagAction,
	dependents: Vec<usize>,
	indegree: usize,
}

/// Acyclic heterogeneous execution graph unifying CPU worker tasks and Vulkan
/// GPU submissions over one shared `TimelineSemaphore`.
pub(in crate::runtime) struct HeterogeneousDag {
	device: Arc<Device>,
	scheduler: TaskScheduler,
	nodes: Vec<DagNode>,
}

impl HeterogeneousDag {
	pub(in crate::runtime) fn new(device: Arc<Device>, scheduler: TaskScheduler) -> Self {
		Self {
			device,
			scheduler,
			nodes: Vec::new(),
		}
	}

	/// Add a CPU task node on `class`.
	///
	/// - `wait_gpu_timeline`: if `Some(val)`, blocks on `device.wait_host_timeline(val)`
	///   inside a Foreground oversubscription scope before running `work`.
	/// - `signal_gpu_timeline`: if `Some(val)`, calls `device.signal_host_timeline(val)`
	///   immediately after `work` succeeds to unblock waiting GPU queues directly.
	pub(in crate::runtime) fn add_cpu<F>(
		&mut self,
		class: TaskClass,
		wait_gpu_timeline: Option<u64>,
		signal_gpu_timeline: Option<u64>,
		work: F,
	) -> DagNodeId
	where
		F: FnOnce() -> Result<()> + Send + 'static,
	{
		let id = self.nodes.len();
		self.nodes.push(DagNode {
			action: DagAction::Cpu {
				class,
				wait_gpu_timeline,
				signal_gpu_timeline,
				work: Some(Box::new(work)),
			},
			dependents: Vec::new(),
			indegree: 0,
		});
		DagNodeId(id)
	}

	/// Add a Vulkan GPU submission node signaling `epoch` after `waits`.
	pub(in crate::runtime) fn add_gpu_submit(
		&mut self,
		commands: Vec<Arc<RecordedCommandBuffer>>,
		epoch: u64,
		waits: Vec<TimelineWait>,
	) -> DagNodeId {
		let id = self.nodes.len();
		self.nodes.push(DagNode {
			action: DagAction::GpuSubmit {
				commands,
				epoch,
				waits,
			},
			dependents: Vec::new(),
			indegree: 0,
		});
		DagNodeId(id)
	}

	/// Declare a host execution edge: `consumer` starts only after `producer`
	/// completes (or finishes submission for `GpuSubmit` nodes; GPU-side
	/// execution ordering is expressed via `waits` / `wait_gpu_timeline`).
	pub(in crate::runtime) fn depends_on(&mut self, consumer: DagNodeId, producer: DagNodeId) {
		if consumer.0 < self.nodes.len() && producer.0 < self.nodes.len() && consumer != producer {
			self.nodes[producer.0].dependents.push(consumer.0);
			self.nodes[consumer.0].indegree += 1;
		}
	}

	/// Execute the entire heterogeneous DAG concurrently across OA's worker
	/// pools and Vulkan queues, returning the first error if any node fails.
	pub(in crate::runtime) fn execute(self) -> Result<()> {
		let total = self.nodes.len();
		if total == 0 {
			return Ok(());
		}

		struct Shared {
			device: Arc<Device>,
			scheduler: TaskScheduler,
			actions: Vec<Mutex<Option<DagAction>>>,
			dependents: Vec<Vec<usize>>,
			remaining_deps: Vec<AtomicUsize>,
			remaining_nodes: AtomicUsize,
			first_error: Mutex<Option<Error>>,
			done_lock: Mutex<bool>,
			done_cv: Condvar,
		}

		let mut actions = Vec::with_capacity(total);
		let mut dependents = Vec::with_capacity(total);
		let mut remaining_deps = Vec::with_capacity(total);
		let mut roots = Vec::new();
		for (i, node) in self.nodes.into_iter().enumerate() {
			if node.indegree == 0 {
				roots.push(i);
			}
			actions.push(Mutex::new(Some(node.action)));
			dependents.push(node.dependents);
			remaining_deps.push(AtomicUsize::new(node.indegree));
		}
		if roots.is_empty() {
			return Err(Error::invalid_argument(
				"HeterogeneousDag contains a dependency cycle",
			));
		}

		let shared = Arc::new(Shared {
			device: self.device,
			scheduler: self.scheduler,
			actions,
			dependents,
			remaining_deps,
			remaining_nodes: AtomicUsize::new(total),
			first_error: Mutex::new(None),
			done_lock: Mutex::new(false),
			done_cv: Condvar::new(),
		});

		fn dispatch_node(shared: Arc<Shared>, idx: usize) {
			let class = match shared.actions[idx].lock().ok().and_then(|g| {
				g.as_ref().map(|a| match a {
					DagAction::Cpu { class, .. } => *class,
					DagAction::GpuSubmit { .. } => TaskClass::Foreground,
				})
			}) {
				Some(c) => c,
				None => return,
			};
			let s = Arc::clone(&shared);
			shared.scheduler.spawn_detached(class, move || {
				let failed_already = s.first_error.lock().is_ok_and(|g| g.is_some());
				let outcome = if failed_already {
					Ok(())
				} else {
					let action = s.actions[idx].lock().ok().and_then(|mut g| g.take());
					match action {
						Some(DagAction::Cpu {
							wait_gpu_timeline,
							signal_gpu_timeline,
							mut work,
							..
						}) => (|| {
							if let Some(wait_val) = wait_gpu_timeline {
								s.device.wait_host_timeline(wait_val)?;
							}
							if let Some(f) = work.take() {
								f()?;
							}
							if let Some(sig_val) = signal_gpu_timeline {
								s.device.signal_host_timeline(sig_val)?;
							}
							Ok(())
						})(),
						Some(DagAction::GpuSubmit {
							commands,
							epoch,
							waits,
						}) => {
							let refs: Vec<&RecordedCommandBuffer> = commands.iter().map(Arc::as_ref).collect();
							if refs.len() == 1 {
								s.device.submit_with_waits(refs[0], epoch, &waits)
							} else {
								s.device.submit_batch_with_waits(&refs, epoch, &waits)
							}
						}
						None => Ok(()),
					}
				};
				if let Err(err) = outcome
					&& let Ok(mut guard) = s.first_error.lock()
					&& guard.is_none()
				{
					*guard = Some(err);
				}
				for &dep in &s.dependents[idx] {
					if s.remaining_deps[dep].fetch_sub(1, Ordering::AcqRel) == 1 {
						dispatch_node(Arc::clone(&s), dep);
					}
				}
				if s.remaining_nodes.fetch_sub(1, Ordering::AcqRel) == 1
					&& let Ok(mut done) = s.done_lock.lock()
				{
					*done = true;
					s.done_cv.notify_all();
				}
			});
		}

		for root in roots {
			dispatch_node(Arc::clone(&shared), root);
		}
		let mut guard = shared
			.done_lock
			.lock()
			.map_err(|_| Error::internal("HeterogeneousDag done lock poisoned"))?;
		while !*guard {
			guard = shared
				.done_cv
				.wait(guard)
				.map_err(|_| Error::internal("HeterogeneousDag done condvar poisoned"))?;
		}
		if let Ok(mut err) = shared.first_error.lock()
			&& let Some(e) = err.take()
		{
			return Err(e);
		}
		Ok(())
	}
}
