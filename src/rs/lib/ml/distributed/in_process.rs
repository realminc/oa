use std::{
	collections::BTreeMap,
	sync::{
		Arc, Condvar, Mutex,
		atomic::{AtomicU64, Ordering},
	},
};

use crate::{Error, Result};

use super::{ProcessGroup, ReduceOp, reduce_f32_slices, reduce_f64_slices, reduce_u64_slices};

#[derive(Clone, Copy, PartialEq, Eq)]
enum CollectiveKind {
	Barrier,
	Broadcast { root: usize, len: usize },
	AllReduceF32 { len: usize, op: ReduceOp },
	AllReduceF64 { len: usize, op: ReduceOp },
	AllReduceU64 { len: usize, op: ReduceOp },
	AllGather,
}

enum SlotPayload {
	Barrier,
	Bytes(Vec<u8>),
	F32(Vec<f32>),
	F64(Vec<f64>),
	U64(Vec<u64>),
}

enum SlotResult {
	Barrier,
	Bytes(Vec<u8>),
	F32(Vec<f32>),
	F64(Vec<f64>),
	U64(Vec<u64>),
	AllGather(Vec<Vec<u8>>),
}

struct GenerationSlot {
	kind: CollectiveKind,
	arrived: usize,
	remaining_readers: usize,
	payloads: Vec<Option<SlotPayload>>,
	result: Option<SlotResult>,
}

struct SharedState {
	world_size: usize,
	active_handles: usize,
	aborted: Option<String>,
	slots: BTreeMap<u64, GenerationSlot>,
}

/// Thread-safe in-process collective backend backed by a `Mutex` + `Condvar`.
///
/// Each rank thread owns its own `Arc<InProcessGroup>` handle and its own
/// thread-affine [`crate::Runtime`].
pub struct InProcessGroup {
	rank: usize,
	world_size: usize,
	seq: AtomicU64,
	shared: Arc<(Mutex<SharedState>, Condvar)>,
}

impl InProcessGroup {
	/// Create a synchronized world of `world_size` handles for ranks
	/// `0..world_size`.
	///
	/// # Errors
	///
	/// Returns `InvalidArgument` when `world_size == 0`.
	pub fn new_world(world_size: usize) -> Result<Vec<Arc<Self>>> {
		if world_size == 0 {
			return Err(Error::invalid_argument(
				"in-process group requires world_size > 0",
			));
		}
		let shared = Arc::new((
			Mutex::new(SharedState {
				world_size,
				active_handles: world_size,
				aborted: None,
				slots: BTreeMap::new(),
			}),
			Condvar::new(),
		));
		Ok(
			(0..world_size)
				.map(|rank| {
					Arc::new(Self {
						rank,
						world_size,
						seq: AtomicU64::new(0),
						shared: Arc::clone(&shared),
					})
				})
				.collect(),
		)
	}

	fn execute_slot(
		&self,
		kind: CollectiveKind,
		payload: SlotPayload,
		consume: impl FnOnce(&SlotResult) -> Result<()>,
	) -> Result<()> {
		if self.world_size == 1 {
			let single = match (kind, payload) {
				(CollectiveKind::Barrier, SlotPayload::Barrier) => SlotResult::Barrier,
				(CollectiveKind::Broadcast { .. }, SlotPayload::Bytes(bytes)) => SlotResult::Bytes(bytes),
				(CollectiveKind::AllReduceF32 { op, .. }, SlotPayload::F32(values)) => {
					SlotResult::F32(reduce_f32_slices(&[values], op))
				}
				(CollectiveKind::AllReduceF64 { op, .. }, SlotPayload::F64(values)) => {
					SlotResult::F64(reduce_f64_slices(&[values], op))
				}
				(CollectiveKind::AllReduceU64 { op, .. }, SlotPayload::U64(values)) => {
					SlotResult::U64(reduce_u64_slices(&[values], op))
				}
				(CollectiveKind::AllGather, SlotPayload::Bytes(bytes)) => {
					SlotResult::AllGather(vec![bytes])
				}
				_ => {
					return Err(Error::internal(
						"in-process single-rank collective mismatch",
					));
				}
			};
			return consume(&single);
		}

		let seq = self.seq.fetch_add(1, Ordering::AcqRel);
		let (lock, cvar) = &*self.shared;
		let mut guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
		if let Some(reason) = &guard.aborted {
			return Err(Error::aborted(reason.clone()));
		}

		let world_size = guard.world_size;
		let slot = guard.slots.entry(seq).or_insert_with(|| GenerationSlot {
			kind,
			arrived: 0,
			remaining_readers: world_size,
			payloads: (0..world_size).map(|_| None).collect(),
			result: None,
		});

		if slot.kind != kind {
			let msg = format!(
				"collective mismatch on rank {} at sequence {seq}",
				self.rank
			);
			guard.aborted = Some(msg.clone());
			cvar.notify_all();
			return Err(Error::invalid_argument(msg));
		}

		slot.payloads[self.rank] = Some(payload);
		slot.arrived += 1;

		if slot.arrived == world_size {
			let computed = compute_slot_result(slot.kind, &mut slot.payloads)?;
			slot.result = Some(computed);
			cvar.notify_all();
		} else if guard.active_handles < world_size {
			let msg = "peer rank dropped before completing collective".to_owned();
			guard.aborted = Some(msg.clone());
			cvar.notify_all();
			return Err(Error::aborted(msg));
		}

		loop {
			if let Some(reason) = &guard.aborted {
				return Err(Error::aborted(reason.clone()));
			}
			if guard
				.slots
				.get(&seq)
				.is_some_and(|entry| entry.result.is_some())
			{
				break;
			}
			if guard.active_handles < world_size {
				let msg = "peer rank dropped while waiting on collective".to_owned();
				guard.aborted = Some(msg.clone());
				cvar.notify_all();
				return Err(Error::aborted(msg));
			}
			guard = cvar
				.wait(guard)
				.unwrap_or_else(|poisoned| poisoned.into_inner());
		}

		let remove = {
			let slot = guard
				.slots
				.get_mut(&seq)
				.ok_or_else(|| Error::internal("missing completed collective slot"))?;
			let result = slot
				.result
				.as_ref()
				.ok_or_else(|| Error::internal("collective slot completed without result"))?;
			consume(result)?;
			slot.remaining_readers = slot.remaining_readers.saturating_sub(1);
			slot.remaining_readers == 0
		};
		if remove {
			guard.slots.remove(&seq);
		}
		Ok(())
	}
}

impl Drop for InProcessGroup {
	fn drop(&mut self) {
		let (lock, cvar) = &*self.shared;
		let mut guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
		guard.active_handles = guard.active_handles.saturating_sub(1);
		if guard.aborted.is_none() && guard.slots.values().any(|slot| slot.result.is_none()) {
			guard.aborted = Some(format!(
				"rank {} dropped while collective was pending",
				self.rank
			));
		}
		cvar.notify_all();
	}
}

impl ProcessGroup for InProcessGroup {
	fn rank(&self) -> usize {
		self.rank
	}

	fn world_size(&self) -> usize {
		self.world_size
	}

	fn barrier(&self) -> Result<()> {
		self.execute_slot(CollectiveKind::Barrier, SlotPayload::Barrier, |_| Ok(()))
	}

	fn broadcast_bytes(&self, root: usize, data: &mut [u8]) -> Result<()> {
		if root >= self.world_size {
			return Err(Error::invalid_argument(format!(
				"broadcast root {root} exceeds world_size {}",
				self.world_size
			)));
		}
		let payload = if self.rank == root {
			SlotPayload::Bytes(data.to_vec())
		} else {
			SlotPayload::Bytes(Vec::new())
		};
		self.execute_slot(
			CollectiveKind::Broadcast {
				root,
				len: data.len(),
			},
			payload,
			|result| match result {
				SlotResult::Bytes(bytes) => {
					if bytes.len() != data.len() {
						return Err(Error::invalid_argument(
							"broadcast_bytes length mismatch across ranks",
						));
					}
					data.copy_from_slice(bytes);
					Ok(())
				}
				_ => Err(Error::internal("unexpected broadcast result")),
			},
		)
	}

	fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<()> {
		self.execute_slot(
			CollectiveKind::AllReduceF32 {
				len: data.len(),
				op,
			},
			SlotPayload::F32(data.to_vec()),
			|result| match result {
				SlotResult::F32(reduced) => {
					data.copy_from_slice(reduced);
					Ok(())
				}
				_ => Err(Error::internal("unexpected f32 all-reduce result")),
			},
		)
	}

	fn all_reduce_f64(&self, data: &mut [f64], op: ReduceOp) -> Result<()> {
		self.execute_slot(
			CollectiveKind::AllReduceF64 {
				len: data.len(),
				op,
			},
			SlotPayload::F64(data.to_vec()),
			|result| match result {
				SlotResult::F64(reduced) => {
					data.copy_from_slice(reduced);
					Ok(())
				}
				_ => Err(Error::internal("unexpected f64 all-reduce result")),
			},
		)
	}

	fn all_reduce_u64(&self, data: &mut [u64], op: ReduceOp) -> Result<()> {
		self.execute_slot(
			CollectiveKind::AllReduceU64 {
				len: data.len(),
				op,
			},
			SlotPayload::U64(data.to_vec()),
			|result| match result {
				SlotResult::U64(reduced) => {
					data.copy_from_slice(reduced);
					Ok(())
				}
				_ => Err(Error::internal("unexpected u64 all-reduce result")),
			},
		)
	}

	fn all_gather_bytes(&self, send: &[u8]) -> Result<Vec<Vec<u8>>> {
		let mut out = Vec::new();
		self.execute_slot(
			CollectiveKind::AllGather,
			SlotPayload::Bytes(send.to_vec()),
			|result| match result {
				SlotResult::AllGather(gathered) => {
					out = gathered.clone();
					Ok(())
				}
				_ => Err(Error::internal("unexpected all-gather result")),
			},
		)?;
		Ok(out)
	}

	fn abort(&self, reason: &str) {
		let (lock, cvar) = &*self.shared;
		let mut guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
		if guard.aborted.is_none() {
			guard.aborted = Some(reason.to_owned());
		}
		cvar.notify_all();
	}
}

fn compute_slot_result(
	kind: CollectiveKind,
	payloads: &mut [Option<SlotPayload>],
) -> Result<SlotResult> {
	match kind {
		CollectiveKind::Barrier => {
			for slot in payloads.iter_mut() {
				slot.take();
			}
			Ok(SlotResult::Barrier)
		}
		CollectiveKind::Broadcast { root, .. } => {
			let root_bytes = match payloads[root].take() {
				Some(SlotPayload::Bytes(bytes)) => bytes,
				_ => return Err(Error::internal("missing broadcast root payload")),
			};
			for slot in payloads.iter_mut() {
				slot.take();
			}
			Ok(SlotResult::Bytes(root_bytes))
		}
		CollectiveKind::AllReduceF32 { op, .. } => {
			let mut rows = Vec::with_capacity(payloads.len());
			for slot in payloads.iter_mut() {
				match slot.take() {
					Some(SlotPayload::F32(values)) => rows.push(values),
					_ => return Err(Error::internal("missing f32 all-reduce payload")),
				}
			}
			Ok(SlotResult::F32(reduce_f32_slices(&rows, op)))
		}
		CollectiveKind::AllReduceF64 { op, .. } => {
			let mut rows = Vec::with_capacity(payloads.len());
			for slot in payloads.iter_mut() {
				match slot.take() {
					Some(SlotPayload::F64(values)) => rows.push(values),
					_ => return Err(Error::internal("missing f64 all-reduce payload")),
				}
			}
			Ok(SlotResult::F64(reduce_f64_slices(&rows, op)))
		}
		CollectiveKind::AllReduceU64 { op, .. } => {
			let mut rows = Vec::with_capacity(payloads.len());
			for slot in payloads.iter_mut() {
				match slot.take() {
					Some(SlotPayload::U64(values)) => rows.push(values),
					_ => return Err(Error::internal("missing u64 all-reduce payload")),
				}
			}
			Ok(SlotResult::U64(reduce_u64_slices(&rows, op)))
		}
		CollectiveKind::AllGather => {
			let mut gathered = Vec::with_capacity(payloads.len());
			for slot in payloads.iter_mut() {
				match slot.take() {
					Some(SlotPayload::Bytes(bytes)) => gathered.push(bytes),
					_ => return Err(Error::internal("missing all-gather payload")),
				}
			}
			Ok(SlotResult::AllGather(gathered))
		}
	}
}
