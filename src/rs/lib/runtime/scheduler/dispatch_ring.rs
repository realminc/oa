#![cfg_attr(not(test), allow(dead_code))]
//! Lock-free bounded SPSC ring buffer and coalescing asynchronous dispatch
//! queue (`AsyncDispatchQueue`).
//!
//! Enables sub-microsecond non-blocking submission of lightweight `SemanticOp`
//! / command tokens from the caller thread to a dedicated lowering/fusion/submit
//! worker pinned to a P-core on the target GPU's PCIe NUMA node, automatically
//! coalescing back-to-back eager ops into larger executable batches before
//! lowering or Vulkan submission.

use super::topology::{CoreClass, HostTopology, pin_current_thread};
use crate::{Error, Result};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

#[repr(align(64))]
struct CachePadded<T>(T);

struct RingInner<T> {
	head: CachePadded<AtomicUsize>,
	tail: CachePadded<AtomicUsize>,
	mask: usize,
	slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

// SAFETY: Strict Single-Producer / Single-Consumer protocol:
// - Producer is the sole writer to `tail` and `slots[tail & mask]`, releasing
//   `tail + 1` after writing the slot.
// - Consumer is the sole writer to `head` and reader of `slots[head & mask]`,
//   acquiring `tail` before reading and releasing `head + 1` after taking.
unsafe impl<T: Send> Sync for RingInner<T> {}
unsafe impl<T: Send> Send for RingInner<T> {}

impl<T> Drop for RingInner<T> {
	fn drop(&mut self) {
		let head = *self.head.0.get_mut();
		let tail = *self.tail.0.get_mut();
		let mut idx = head;
		while idx != tail {
			let slot = idx & self.mask;
			// SAFETY: Unique `&mut self` drop; slots in `head..tail` are live.
			unsafe {
				(*self.slots[slot].get()).assume_init_drop();
			}
			idx = idx.wrapping_add(1);
		}
	}
}

/// Lock-free producer endpoint of a bounded SPSC ring.
pub(in crate::runtime) struct SpscProducer<T> {
	inner: Arc<RingInner<T>>,
}

/// Lock-free consumer endpoint of a bounded SPSC ring.
pub(in crate::runtime) struct SpscConsumer<T> {
	inner: Arc<RingInner<T>>,
}

/// Create a cache-line-padded lock-free bounded SPSC ring with power-of-two
/// `capacity`.
pub(in crate::runtime) fn spsc_ring<T>(capacity: usize) -> (SpscProducer<T>, SpscConsumer<T>) {
	let cap = capacity.max(16).next_power_of_two();
	let slots = (0..cap)
		.map(|_| UnsafeCell::new(MaybeUninit::uninit()))
		.collect::<Vec<_>>()
		.into_boxed_slice();
	let inner = Arc::new(RingInner {
		head: CachePadded(AtomicUsize::new(0)),
		tail: CachePadded(AtomicUsize::new(0)),
		mask: cap - 1,
		slots,
	});
	(
		SpscProducer {
			inner: Arc::clone(&inner),
		},
		SpscConsumer { inner },
	)
}

impl<T> SpscProducer<T> {
	pub(in crate::runtime) fn try_push(&self, item: T) -> std::result::Result<(), T> {
		let tail = self.inner.tail.0.load(Ordering::Relaxed);
		let head = self.inner.head.0.load(Ordering::Acquire);
		let cap = self.inner.mask + 1;
		if tail.wrapping_sub(head) >= cap {
			return Err(item);
		}
		let slot = tail & self.inner.mask;
		// SAFETY: `tail - head < cap`, so the consumer cannot read `slot` until
		// `tail` is released below.
		unsafe {
			(*self.inner.slots[slot].get()).write(item);
		}
		self
			.inner
			.tail
			.0
			.store(tail.wrapping_add(1), Ordering::Release);
		Ok(())
	}
}

impl<T> SpscConsumer<T> {
	pub(in crate::runtime) fn try_pop(&self) -> Option<T> {
		let head = self.inner.head.0.load(Ordering::Relaxed);
		let tail = self.inner.tail.0.load(Ordering::Acquire);
		if head == tail {
			return None;
		}
		let slot = head & self.inner.mask;
		// SAFETY: `head != tail` after acquiring `tail` guarantees `slot` was
		// initialized by the producer and will not be touched again until
		// `head + 1` is released.
		let item = unsafe { (*self.inner.slots[slot].get()).assume_init_read() };
		self
			.inner
			.head
			.0
			.store(head.wrapping_add(1), Ordering::Release);
		Some(item)
	}

	/// Drain up to `max_items` contiguous available items into `out` without
	/// blocking, returning how many items were popped.
	pub(in crate::runtime) fn drain_into(&self, out: &mut Vec<T>, max_items: usize) -> usize {
		let mut count = 0;
		while count < max_items {
			let Some(item) = self.try_pop() else {
				break;
			};
			out.push(item);
			count += 1;
		}
		count
	}
}

enum DispatchEnvelope<T> {
	Op(T),
	Fence(Arc<(Mutex<Option<Result<()>>>, Condvar)>),
	Shutdown,
}

struct WakeState {
	sleeping: AtomicBool,
	lock: Mutex<()>,
	cv: Condvar,
}

impl WakeState {
	fn new() -> Self {
		Self {
			sleeping: AtomicBool::new(false),
			lock: Mutex::new(()),
			cv: Condvar::new(),
		}
	}

	#[inline]
	fn wake(&self) {
		if self.sleeping.load(Ordering::Acquire) {
			let _g = self.lock.lock();
			self.cv.notify_one();
		}
	}
}

/// Coalescing asynchronous SPSC dispatch queue feeding a dedicated P-core
/// consumer thread (e.g. eager `SemanticOp` lowering / batching / submission).
pub(in crate::runtime) struct AsyncDispatchQueue<T: Send + 'static> {
	producer: SpscProducer<DispatchEnvelope<T>>,
	wake: Arc<WakeState>,
	worker: Option<std::thread::JoinHandle<()>>,
}

impl<T: Send + 'static> AsyncDispatchQueue<T> {
	/// Spawn a dedicated P-core consumer thread (optionally pinned to `numa_node`)
	/// that drains coalesced batches up to `max_batch` from a lock-free SPSC
	/// ring of `ring_capacity` and passes each batch to `on_batch`.
	pub(in crate::runtime) fn spawn<F>(
		name: &str,
		ring_capacity: usize,
		max_batch: usize,
		numa_node: Option<u32>,
		mut on_batch: F,
	) -> Result<Self>
	where
		F: FnMut(&mut Vec<T>) -> Result<()> + Send + 'static,
	{
		let max_batch = max_batch.max(1);
		let (producer, consumer) = spsc_ring::<DispatchEnvelope<T>>(ring_capacity);
		let wake = Arc::new(WakeState::new());
		let wake_c = Arc::clone(&wake);
		let worker = std::thread::Builder::new()
			.name(name.to_owned())
			.spawn(move || {
				let topo = HostTopology::cached();
				let cpus: Vec<u32> = topo
					.cpus
					.iter()
					.filter(|c| {
						c.class == CoreClass::Performance && numa_node.is_none_or(|n| c.numa_node == n)
					})
					.map(|c| c.cpu_id)
					.collect();
				if !cpus.is_empty() {
					pin_current_thread(&cpus);
				}

				let mut batch = Vec::with_capacity(max_batch);
				let mut latched_error: Option<Error> = None;

				let flush_batch = |batch: &mut Vec<T>, err_slot: &mut Option<Error>, cb: &mut F| {
					if batch.is_empty() {
						return;
					}
					if err_slot.is_none()
						&& let Err(e) = cb(batch)
					{
						*err_slot = Some(e);
					}
					batch.clear();
				};

				loop {
					let mut progress = false;
					while batch.len() < max_batch {
						let Some(env) = consumer.try_pop() else {
							break;
						};
						progress = true;
						match env {
							DispatchEnvelope::Op(op) => batch.push(op),
							DispatchEnvelope::Fence(signal) => {
								flush_batch(&mut batch, &mut latched_error, &mut on_batch);
								let outcome = match latched_error.take() {
									Some(err) => Err(err),
									None => Ok(()),
								};
								let (lock, cv) = &*signal;
								if let Ok(mut guard) = lock.lock() {
									*guard = Some(outcome);
									cv.notify_all();
								}
							}
							DispatchEnvelope::Shutdown => {
								flush_batch(&mut batch, &mut latched_error, &mut on_batch);
								return;
							}
						}
					}
					if !batch.is_empty() {
						flush_batch(&mut batch, &mut latched_error, &mut on_batch);
						continue;
					}
					if progress {
						continue;
					}
					// Short spin for low-latency op bursts before parking.
					let mut woke_early = false;
					for _ in 0..32 {
						std::hint::spin_loop();
						if let Some(env) = consumer.try_pop() {
							match env {
								DispatchEnvelope::Op(op) => batch.push(op),
								DispatchEnvelope::Fence(signal) => {
									let outcome = match latched_error.take() {
										Some(err) => Err(err),
										None => Ok(()),
									};
									let (lock, cv) = &*signal;
									if let Ok(mut guard) = lock.lock() {
										*guard = Some(outcome);
										cv.notify_all();
									}
								}
								DispatchEnvelope::Shutdown => return,
							}
							woke_early = true;
							break;
						}
					}
					if woke_early {
						continue;
					}
					let guard = match wake_c.lock.lock() {
						Ok(g) => g,
						Err(_) => return,
					};
					wake_c.sleeping.store(true, Ordering::Release);
					// Re-check after publishing `sleeping = true` to prevent lost wakeups.
					if let Some(env) = consumer.try_pop() {
						wake_c.sleeping.store(false, Ordering::Relaxed);
						drop(guard);
						match env {
							DispatchEnvelope::Op(op) => batch.push(op),
							DispatchEnvelope::Fence(signal) => {
								let outcome = match latched_error.take() {
									Some(err) => Err(err),
									None => Ok(()),
								};
								let (lock, cv) = &*signal;
								if let Ok(mut guard) = lock.lock() {
									*guard = Some(outcome);
									cv.notify_all();
								}
							}
							DispatchEnvelope::Shutdown => return,
						}
						continue;
					}
					let _guard = wake_c.cv.wait(guard);
					wake_c.sleeping.store(false, Ordering::Relaxed);
				}
			})
			.map_err(|source| {
				Error::backend_failure("Runtime", "async dispatch queue creation", source)
			})?;

		Ok(Self {
			producer,
			wake,
			worker: Some(worker),
		})
	}

	fn push_blocking(&self, mut item: DispatchEnvelope<T>) {
		let mut spins = 0u32;
		loop {
			match self.producer.try_push(item) {
				Ok(()) => {
					self.wake.wake();
					return;
				}
				Err(returned) => {
					item = returned;
					self.wake.wake();
					if spins < 32 {
						std::hint::spin_loop();
						spins += 1;
					} else {
						std::thread::yield_now();
					}
				}
			}
		}
	}

	/// Enqueue a lightweight op token via lock-free SPSC push.
	pub(in crate::runtime) fn enqueue(&self, op: T) {
		self.push_blocking(DispatchEnvelope::Op(op));
	}

	/// Synchronize with the consumer thread: drains all previously enqueued
	/// ops in coalesced batches and returns the first recorded batch error.
	pub(in crate::runtime) fn flush(&self) -> Result<()> {
		let signal = Arc::new((Mutex::new(None), Condvar::new()));
		self.push_blocking(DispatchEnvelope::Fence(Arc::clone(&signal)));
		let (lock, cv) = &*signal;
		let mut guard = lock
			.lock()
			.map_err(|_| Error::internal("async dispatch fence lock poisoned"))?;
		while guard.is_none() {
			guard = cv
				.wait(guard)
				.map_err(|_| Error::internal("async dispatch fence condvar poisoned"))?;
		}
		guard
			.take()
			.unwrap_or_else(|| Err(Error::internal("async dispatch fence result missing")))
	}
}

impl<T: Send + 'static> Drop for AsyncDispatchQueue<T> {
	fn drop(&mut self) {
		self.push_blocking(DispatchEnvelope::Shutdown);
		if let Some(handle) = self.worker.take() {
			let _ = handle.join();
		}
	}
}
