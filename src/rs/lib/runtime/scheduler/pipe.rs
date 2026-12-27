#![cfg_attr(not(test), allow(dead_code))]
//! Lightweight serialized FIFO execution lanes (`Pipe`) multiplexed onto OA's
//! work-stealing scheduler with zero dedicated OS threads (modeled on UE 5.9's
//! `UE::Tasks::FPipe`).

use super::{TaskClass, TaskHandle, TaskScheduler, pool::Runnable};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

struct PipeState {
	queue: VecDeque<Runnable>,
	active: bool,
}

/// Serialized FIFO task lane multiplexed over [`TaskScheduler`].
///
/// Tasks submitted to one `Pipe` execute strictly one-at-a-time in submission
/// order without dedicating an OS thread, allowing hundreds of independent
/// stateful subsystems (asset caches, USD layers, streaming slots) to serialize
/// mutations with zero thread bloat.
#[derive(Clone)]
pub(crate) struct Pipe {
	scheduler: TaskScheduler,
	class: TaskClass,
	state: Arc<Mutex<PipeState>>,
}

impl Pipe {
	pub(crate) fn new(scheduler: &TaskScheduler, class: TaskClass) -> Self {
		Self {
			scheduler: scheduler.clone(),
			class,
			state: Arc::new(Mutex::new(PipeState {
				queue: VecDeque::new(),
				active: false,
			})),
		}
	}

	/// Enqueue `work` onto this pipe's strict FIFO chain and return a handle to
	/// observe completion or retrieve its result.
	pub(crate) fn enqueue<F, T>(&self, work: F) -> TaskHandle<T>
	where
		F: FnOnce() -> T + Send + 'static,
		T: Send + 'static,
	{
		let (handle, runnable) = TaskHandle::pair(self.scheduler.core_pool(self.class), work);
		let start_pump = {
			let mut guard = self.state.lock().expect("pipe mutex poisoned");
			guard.queue.push_back(runnable);
			if guard.active {
				false
			} else {
				guard.active = true;
				true
			}
		};
		if start_pump {
			self.schedule_next();
		}
		handle
	}

	fn schedule_next(&self) {
		let pipe = self.clone();
		self.scheduler.spawn_detached(self.class, move || {
			loop {
				let next = {
					let mut guard = pipe.state.lock().expect("pipe mutex poisoned");
					match guard.queue.pop_front() {
						Some(task) => Some(task),
						None => {
							guard.active = false;
							None
						}
					}
				};
				let Some(task) = next else {
					return;
				};
				task();
			}
		});
	}
}
