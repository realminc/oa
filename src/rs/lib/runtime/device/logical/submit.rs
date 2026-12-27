//! Dedicated asynchronous GPU submission lane (`SubmitLane`).
//!
//! Decouples `vkQueueSubmit2` kernel/driver overhead from CPU frame prep and
//! scene/ML recording by feeding recorded command batches over a channel to a
//! single submission thread pinned to a P-core on the GPU's PCIe NUMA node.

use crate::runtime::{Device, RecordedCommandBuffer, TimelineWait};
use crate::{Error, Result};
use std::sync::{Arc, Condvar, Mutex, mpsc};

/// Completion receipt for an asynchronously queued `vkQueueSubmit2` batch.
///
/// Waiting on a receipt waits ONLY for `vkQueueSubmit2` to return to the OS
/// driver (NOT for GPU execution to complete); GPU completion remains tracked
/// by the exact `TimelineSemaphore` epoch.
#[allow(dead_code)]
pub(in crate::runtime) struct SubmitReceipt {
	state: Arc<(Mutex<Option<Result<()>>>, Condvar)>,
}

#[allow(dead_code)]
impl SubmitReceipt {
	/// Block until the submit worker finishes calling `vkQueueSubmit2` and
	/// return its Vulkan submission result.
	pub(in crate::runtime) fn wait_submitted(self) -> Result<()> {
		let (lock, cv) = &*self.state;
		let mut guard = lock
			.lock()
			.map_err(|_| Error::internal("submit receipt lock poisoned"))?;
		while guard.is_none() {
			guard = cv
				.wait(guard)
				.map_err(|_| Error::internal("submit receipt condvar poisoned"))?;
		}
		guard
			.take()
			.unwrap_or_else(|| Err(Error::internal("submit receipt result missing")))
	}
}

struct SubmitJob {
	commands: Vec<Arc<RecordedCommandBuffer>>,
	epoch: u64,
	waits: Vec<TimelineWait>,
	receipt: Arc<(Mutex<Option<Result<()>>>, Condvar)>,
}

/// Dedicated per-device asynchronous `vkQueueSubmit2` thread pinned to a P-core
/// on the GPU's PCIe NUMA node.
///
/// `Drop` closes the channel and joins the idle host thread cleanly without
/// ever issuing a GPU wait.
#[allow(dead_code)]
pub(in crate::runtime) struct SubmitLane {
	sender: Option<mpsc::Sender<SubmitJob>>,
	worker: Option<std::thread::JoinHandle<()>>,
}

#[allow(dead_code)]
impl SubmitLane {
	pub(in crate::runtime) fn spawn(device: Arc<Device>) -> Result<Self> {
		let (sender, receiver) = mpsc::channel::<SubmitJob>();
		let worker = std::thread::Builder::new()
			.name("oa-vk-submit".to_owned())
			.spawn(move || submit_lane_main(device, receiver))
			.map_err(|source| Error::backend_failure("Vulkan", "submit-lane creation", source))?;
		Ok(Self {
			sender: Some(sender),
			worker: Some(worker),
		})
	}

	/// Queue one or more primary command buffers for asynchronous `vkQueueSubmit2`
	/// signaling `epoch` after `waits` complete.
	pub(in crate::runtime) fn enqueue_batch(
		&self,
		commands: Vec<Arc<RecordedCommandBuffer>>,
		epoch: u64,
		waits: Vec<TimelineWait>,
	) -> Result<SubmitReceipt> {
		let sender = self
			.sender
			.as_ref()
			.ok_or_else(|| Error::failed_precondition("GPU submit lane is shut down"))?;
		let receipt_state = Arc::new((Mutex::new(None), Condvar::new()));
		sender
			.send(SubmitJob {
				commands,
				epoch,
				waits,
				receipt: Arc::clone(&receipt_state),
			})
			.map_err(|_| Error::failed_precondition("GPU submit lane worker disconnected"))?;
		Ok(SubmitReceipt {
			state: receipt_state,
		})
	}
}

impl Drop for SubmitLane {
	fn drop(&mut self) {
		self.sender.take();
		if let Some(handle) = self.worker.take() {
			let _ = handle.join();
		}
	}
}

fn submit_lane_main(device: Arc<Device>, receiver: mpsc::Receiver<SubmitJob>) {
	// Pin the submit lane to a Performance core on the GPU's PCIe NUMA node.
	let topo = crate::runtime::scheduler::HostTopology::cached();
	let target_numa = device.pcie_numa_node();
	let preferred: Vec<u32> = topo
		.cpus
		.iter()
		.filter(|c| {
			c.class == crate::runtime::scheduler::topology::CoreClass::Performance
				&& target_numa.is_none_or(|n| c.numa_node == n)
		})
		.map(|c| c.cpu_id)
		.collect();
	if !preferred.is_empty() {
		crate::runtime::scheduler::pin_current_thread(&preferred);
	}

	while let Ok(job) = receiver.recv() {
		let refs: Vec<&RecordedCommandBuffer> = job.commands.iter().map(Arc::as_ref).collect();
		let outcome = if refs.len() == 1 {
			device.submit_with_waits(refs[0], job.epoch, &job.waits)
		} else {
			device.submit_batch_with_waits(&refs, job.epoch, &job.waits)
		};
		let (lock, cv) = &*job.receipt;
		if let Ok(mut guard) = lock.lock() {
			*guard = Some(outcome);
			cv.notify_all();
		}
	}
}
