//! Lock-free bounded Chase-Lev work-stealing deque.
//!
//! Single-producer (`push` / `pop` LIFO for cache warmth) with concurrent
//! multi-consumer (`steal` FIFO for coarsest-grain stealing). Zero heap
//! allocations on push/pop/steal; callers spill to the global injector queue
//! when `push` returns `Err(item)`.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicIsize, Ordering, fence};

/// Result of a non-blocking steal attempt.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Steal<T> {
	Empty,
	Success(T),
	Retry,
}

struct DequeInner<T> {
	top: CachePadded<AtomicIsize>,
	bottom: CachePadded<AtomicIsize>,
	mask: usize,
	slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

/// 64-byte cache-line padding to eliminate false sharing between `top` (hot
/// for stealers) and `bottom` (hot for the owning worker).
#[repr(align(64))]
struct CachePadded<T>(T);

// SAFETY: Access to `slots[idx]` is synchronized by the Chase-Lev protocol:
// the owner writes `slots[b & mask]` before releasing `bottom`, and only reads
// `slots[(b - 1) & mask]` while winning the `top` CAS on the last element;
// stealers read `slots[t & mask]` after acquiring `bottom` and only take
// ownership if they win the `top` `compare_exchange` from `t` to `t + 1`.
unsafe impl<T: Send> Sync for DequeInner<T> {}
unsafe impl<T: Send> Send for DequeInner<T> {}

impl<T> Drop for DequeInner<T> {
	fn drop(&mut self) {
		let top = *self.top.0.get_mut();
		let bottom = *self.bottom.0.get_mut();
		for idx in top..bottom {
			let slot = (idx as usize) & self.mask;
			// SAFETY: Unique `&mut self` drop; indices in `top..bottom` were
			// initialized by `push` and never popped or stolen.
			unsafe {
				(*self.slots[slot].get()).assume_init_drop();
			}
		}
	}
}

/// Owner end of a bounded Chase-Lev deque (not `Sync`; owned by one worker).
pub(crate) struct WorkDeque<T> {
	inner: Arc<DequeInner<T>>,
}

/// Cloneable stealer handle shared across peer workers.
pub(crate) struct Stealer<T> {
	inner: Arc<DequeInner<T>>,
}

impl<T> Clone for Stealer<T> {
	fn clone(&self) -> Self {
		Self {
			inner: Arc::clone(&self.inner),
		}
	}
}

impl<T> WorkDeque<T> {
	/// Create a bounded work-stealing deque with power-of-two `capacity`.
	pub(crate) fn new(capacity: usize) -> (Self, Stealer<T>) {
		let cap = capacity.max(16).next_power_of_two();
		let slots = (0..cap)
			.map(|_| UnsafeCell::new(MaybeUninit::uninit()))
			.collect::<Vec<_>>()
			.into_boxed_slice();
		let inner = Arc::new(DequeInner {
			top: CachePadded(AtomicIsize::new(0)),
			bottom: CachePadded(AtomicIsize::new(0)),
			mask: cap - 1,
			slots,
		});
		(
			Self {
				inner: Arc::clone(&inner),
			},
			Stealer { inner },
		)
	}

	/// Push `item` onto the local bottom (LIFO). Returns `Err(item)` when full.
	pub(crate) fn push(&self, item: T) -> Result<(), T> {
		let b = self.inner.bottom.0.load(Ordering::Relaxed);
		let t = self.inner.top.0.load(Ordering::Acquire);
		let cap = (self.inner.mask + 1) as isize;
		if b.wrapping_sub(t) >= cap {
			return Err(item);
		}
		let slot = (b as usize) & self.inner.mask;
		// SAFETY: `b - t < cap`, so no stealer can concurrently read or own
		// slot `b & mask`; this thread is the sole writer to `bottom`.
		unsafe {
			(*self.inner.slots[slot].get()).write(item);
		}
		self
			.inner
			.bottom
			.0
			.store(b.wrapping_add(1), Ordering::Release);
		Ok(())
	}

	/// Pop the most recently pushed item (LIFO) from the local bottom.
	pub(crate) fn pop(&self) -> Option<T> {
		let b = self.inner.bottom.0.load(Ordering::Relaxed).wrapping_sub(1);
		self.inner.bottom.0.store(b, Ordering::Relaxed);
		fence(Ordering::SeqCst);
		let t = self.inner.top.0.load(Ordering::Relaxed);
		if t <= b {
			let slot = (b as usize) & self.inner.mask;
			if t == b {
				// Last element: race with stealers via CAS on `top`.
				if self
					.inner
					.top
					.0
					.compare_exchange(t, t.wrapping_add(1), Ordering::SeqCst, Ordering::Relaxed)
					.is_err()
				{
					self
						.inner
						.bottom
						.0
						.store(b.wrapping_add(1), Ordering::Relaxed);
					return None;
				}
				self
					.inner
					.bottom
					.0
					.store(b.wrapping_add(1), Ordering::Relaxed);
			}
			// SAFETY: Either `t < b` (no stealer can reach `b`) or we won the
			// `top` CAS for `t == b`, giving us exclusive ownership of `slot`.
			let item = unsafe { (*self.inner.slots[slot].get()).assume_init_read() };
			Some(item)
		} else {
			self
				.inner
				.bottom
				.0
				.store(b.wrapping_add(1), Ordering::Relaxed);
			None
		}
	}
}

impl<T> Stealer<T> {
	/// Attempt to steal the oldest item (FIFO) from the top of the peer deque.
	pub(crate) fn steal(&self) -> Steal<T> {
		let t = self.inner.top.0.load(Ordering::Acquire);
		fence(Ordering::SeqCst);
		let b = self.inner.bottom.0.load(Ordering::Acquire);
		if t >= b {
			return Steal::Empty;
		}
		let slot = (t as usize) & self.inner.mask;
		// SAFETY: Read speculatively before CAS; if the CAS fails, `MaybeUninit`
		// is discarded without dropping `T`. If the CAS succeeds, we own the
		// initialized value and no other consumer or owner will read/drop it.
		let candidate = unsafe { std::ptr::read(self.inner.slots[slot].get()) };
		if self
			.inner
			.top
			.0
			.compare_exchange(t, t.wrapping_add(1), Ordering::SeqCst, Ordering::Relaxed)
			.is_ok()
		{
			Steal::Success(unsafe { candidate.assume_init() })
		} else {
			Steal::Retry
		}
	}

	/// Steal, spinning past transient CAS contention until either an item is
	/// stolen or the deque is observed empty.
	pub(crate) fn steal_or_empty(&self) -> Option<T> {
		loop {
			match self.steal() {
				Steal::Success(item) => return Some(item),
				Steal::Empty => return None,
				Steal::Retry => std::hint::spin_loop(),
			}
		}
	}
}
