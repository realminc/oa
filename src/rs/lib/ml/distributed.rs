//! Multi-device and distributed training collectives over thread-affine runtimes.
//!
//! Each rank thread or OS process owns one thread-affine [`Runtime`] (via
//! [`crate::DeviceSelection::Index`] or automatic selection) and exchanges
//! serialized parameters, gradients, and mergeable metrics through a
//! [`ProcessGroup`].

use std::{
	panic::{AssertUnwindSafe, catch_unwind},
	sync::Arc,
};

use crate::{
	DType, Error, Matrix, Result, Runtime,
	ml::{
		EvaluationReport, Module, Parameter,
		metric::{AccuracyCount, ConfusionCounts, WeightedMean},
	},
};

mod in_process;
#[cfg(feature = "net")]
mod tcp;

pub use in_process::InProcessGroup;
#[cfg(feature = "net")]
pub use tcp::{TcpProcessGroup, TcpRendezvous};

/// Elementwise collective reduction operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
	/// Sum across all ranks in deterministic rank order `0..world_size`.
	Sum,
	/// Arithmetic mean across all ranks (`Sum / world_size`).
	Mean,
	/// Elementwise maximum across all ranks (propagates NaN).
	Max,
	/// Elementwise minimum across all ranks (propagates NaN).
	Min,
}

/// Backend-neutral collective communication group.
///
/// Implementations are `Send + Sync` so multi-thread launchers can distribute
/// rank handles across worker threads while keeping each [`Runtime`] and
/// [`Matrix`] thread-affine.
pub trait ProcessGroup: Send + Sync {
	/// Zero-based rank of this member (`0..world_size`).
	fn rank(&self) -> usize;

	/// Total number of ranks in the group.
	fn world_size(&self) -> usize;

	/// Block until every rank reaches the barrier.
	///
	/// # Errors
	///
	/// Returns an error if the group has been aborted, a peer disconnects, or
	/// collective sequence/operation invariants fail.
	fn barrier(&self) -> Result<()>;

	/// Broadcast `data` from `root` to all ranks in place.
	///
	/// # Errors
	///
	/// Returns an error for an invalid `root`, length mismatch across ranks,
	/// abort, or transport failure.
	fn broadcast_bytes(&self, root: usize, data: &mut [u8]) -> Result<()>;

	/// Reduce `data` elementwise across all ranks and write the result back to
	/// every rank.
	///
	/// # Errors
	///
	/// Returns an error for length/op mismatch across ranks, abort, or
	/// transport failure.
	fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<()>;

	/// Reduce `f64` `data` elementwise across all ranks in place.
	///
	/// # Errors
	///
	/// Returns an error for length/op mismatch across ranks, abort, or
	/// transport failure.
	fn all_reduce_f64(&self, data: &mut [f64], op: ReduceOp) -> Result<()>;

	/// Reduce `u64` `data` elementwise across all ranks in place.
	///
	/// # Errors
	///
	/// Returns an error for length/op mismatch across ranks, abort, or
	/// transport failure.
	fn all_reduce_u64(&self, data: &mut [u64], op: ReduceOp) -> Result<()>;

	/// Gather variable-length byte payloads from all ranks in rank order.
	///
	/// # Errors
	///
	/// Returns an error for group abort or transport failure.
	fn all_gather_bytes(&self, send: &[u8]) -> Result<Vec<Vec<u8>>>;

	/// Abort the group and unblock any peers waiting in a collective.
	fn abort(&self, reason: &str);
}

/// Launch `world_size` local worker threads on `InProcessGroup` ranks
/// `0..world_size`, aborting sibling ranks if any worker errors or panics.
///
/// # Errors
///
/// Returns `InvalidArgument` when `world_size == 0`, or the first worker error
/// (converting panics into `Error::aborted`).
pub fn launch_local<T, F>(world_size: usize, worker: F) -> Result<Vec<T>>
where
	T: Send,
	F: Fn(Arc<InProcessGroup>) -> Result<T> + Send + Sync,
{
	let groups = InProcessGroup::new_world(world_size)?;
	let worker_ref = &worker;
	let results: Vec<Result<T>> = std::thread::scope(|scope| {
		let handles: Vec<_> = groups
			.into_iter()
			.map(|group| {
				scope.spawn(move || {
					let rank = group.rank();
					match catch_unwind(AssertUnwindSafe(|| worker_ref(group.clone()))) {
						Ok(Ok(value)) => Ok(value),
						Ok(Err(error)) => {
							group.abort(&format!("rank {rank} failed: {error}"));
							Err(error)
						}
						Err(payload) => {
							let detail = if let Some(msg) = payload.downcast_ref::<&str>() {
								(*msg).to_owned()
							} else if let Some(msg) = payload.downcast_ref::<String>() {
								msg.clone()
							} else {
								"worker thread panicked".to_owned()
							};
							group.abort(&format!("rank {rank} panicked: {detail}"));
							Err(Error::aborted(format!("rank {rank} panicked: {detail}")))
						}
					}
				})
			})
			.collect();
		handles
			.into_iter()
			.map(|handle| {
				handle
					.join()
					.unwrap_or_else(|_| Err(Error::aborted("worker thread join failed")))
			})
			.collect()
	});
	results.into_iter().collect()
}

/// Broadcast a [`Matrix`] from `root` to every rank on `group`, verifying
/// identical shape and dtype across all ranks and preserving each rank's
/// originating [`Runtime`] ownership.
///
/// # Errors
///
/// Returns an error for an out-of-range `root`, shape/dtype mismatch across
/// ranks, collective failure, or device transfer/upload failure.
pub fn broadcast_matrix(group: &dyn ProcessGroup, root: usize, matrix: &Matrix) -> Result<Matrix> {
	if root >= group.world_size() {
		return Err(Error::invalid_argument(format!(
			"broadcast root {root} exceeds world_size {}",
			group.world_size()
		)));
	}
	let meta = encode_matrix_meta(matrix)?;
	let all_meta = group.all_gather_bytes(&meta)?;
	let root_meta = &all_meta[root];
	for (rank, peer_meta) in all_meta.iter().enumerate() {
		if peer_meta != root_meta {
			let msg = format!("broadcast_matrix metadata mismatch between root {root} and rank {rank}");
			group.abort(&msg);
			return Err(Error::shape_mismatch(msg));
		}
	}
	let byte_len = matrix
		.num_elements()
		.checked_mul(matrix.dtype().size_bytes())
		.ok_or_else(|| Error::invalid_argument("matrix byte size overflows usize"))?;
	let mut bytes = if group.rank() == root {
		matrix.read_logical_bytes()?
	} else {
		vec![0_u8; byte_len]
	};
	group.broadcast_bytes(root, &mut bytes)?;
	if group.rank() == root {
		Ok(matrix.clone())
	} else {
		Matrix::from_logical_bytes_handle(
			matrix.runtime(),
			matrix.shape().to_vec(),
			matrix.dtype(),
			&bytes,
		)
	}
}

/// All-reduce an FP32 [`Matrix`] across all ranks using `op`, returning a new
/// matrix owned by `matrix.runtime()`.
///
/// # Errors
///
/// Returns `DTypeMismatch` for non-F32 matrices, `ShapeMismatch` when shapes
/// differ across ranks, or collective/upload errors.
pub fn all_reduce_matrix(
	group: &dyn ProcessGroup,
	matrix: &Matrix,
	op: ReduceOp,
) -> Result<Matrix> {
	if matrix.dtype() != DType::F32 {
		return Err(Error::dtype_mismatch(format!(
			"all_reduce_matrix requires F32; found {}",
			matrix.dtype().token()
		)));
	}
	let meta = encode_matrix_meta(matrix)?;
	let all_meta = group.all_gather_bytes(&meta)?;
	for (rank, peer_meta) in all_meta.iter().enumerate() {
		if peer_meta != &all_meta[0] {
			let msg = format!("all_reduce_matrix shape/dtype mismatch between rank 0 and rank {rank}");
			group.abort(&msg);
			return Err(Error::shape_mismatch(msg));
		}
	}
	let mut values = matrix.read_f32()?;
	group.all_reduce_f32(&mut values, op)?;
	Matrix::new_from_slice_handle(matrix.runtime(), matrix.shape().to_vec(), &values)
}

/// Broadcast all registered parameters, buffers, and `u32` scalar states of
/// `model` from `root` to every rank in `group`, verifying identical module
/// topology across all ranks.
///
/// # Errors
///
/// Returns an error for an invalid `root`, model topology mismatch across
/// ranks, collective failure, or device replacement failure.
pub fn broadcast_model(group: &dyn ProcessGroup, root: usize, model: &dyn Module) -> Result<()> {
	if root >= group.world_size() {
		return Err(Error::invalid_argument(format!(
			"broadcast_model root {root} exceeds world_size {}",
			group.world_size()
		)));
	}
	let params = model.all_named_parameters()?;
	let buffers = model.all_named_buffers()?;
	let states = model.all_named_state_u32()?;

	let topology = encode_model_topology(&params, &buffers, &states)?;
	let topologies = group.all_gather_bytes(&topology)?;
	for (rank, peer) in topologies.iter().enumerate() {
		if peer != &topologies[root] {
			let msg = format!("broadcast_model topology mismatch between root {root} and rank {rank}");
			group.abort(&msg);
			return Err(Error::invalid_argument(msg));
		}
	}

	let total_param_bytes = params
		.iter()
		.try_fold(0_usize, |acc, entry| {
			let bytes = entry
				.parameter()
				.data()
				.num_elements()
				.checked_mul(DType::F32.size_bytes())?;
			acc.checked_add(bytes)
		})
		.ok_or_else(|| Error::out_of_range("model parameter byte count overflows usize"))?;

	let mut flat_params = vec![0_u8; total_param_bytes];
	if group.rank() == root {
		let mut offset = 0_usize;
		for entry in &params {
			let bytes = entry.parameter().data().read_logical_bytes()?;
			flat_params[offset..offset + bytes.len()].copy_from_slice(&bytes);
			offset += bytes.len();
		}
	}
	group.broadcast_bytes(root, &mut flat_params)?;
	if group.rank() != root {
		let mut offset = 0_usize;
		for entry in &params {
			let parameter = entry.parameter();
			let current = parameter.data();
			let byte_len = current.num_elements() * DType::F32.size_bytes();
			let replacement = Matrix::from_logical_bytes_handle(
				current.runtime(),
				current.shape().to_vec(),
				DType::F32,
				&flat_params[offset..offset + byte_len],
			)?;
			parameter.replace_data(replacement)?;
			parameter.clear_gradient();
			offset += byte_len;
		}
	}

	for buffer in &buffers {
		let synced = broadcast_matrix(group, root, &buffer.data())?;
		if group.rank() != root {
			buffer.replace_data(synced)?;
		}
	}

	if !states.is_empty() {
		let mut state_bytes = vec![0_u8; states.len() * 4];
		if group.rank() == root {
			for (idx, state) in states.iter().enumerate() {
				state_bytes[idx * 4..(idx + 1) * 4].copy_from_slice(&state.value().to_le_bytes());
			}
		}
		group.broadcast_bytes(root, &mut state_bytes)?;
		if group.rank() != root {
			for (idx, state) in states.iter().enumerate() {
				let mut raw = [0_u8; 4];
				raw.copy_from_slice(&state_bytes[idx * 4..(idx + 1) * 4]);
				state.replace_value(u32::from_le_bytes(raw));
			}
		}
	}
	Ok(())
}

/// Sum sample-weighted gradients across all ranks and normalize by the global
/// sample count, returning `global_samples`.
///
/// Each rank's local parameter gradients must already be scaled by its local
/// sample count (or left unset when `local_samples == 0`, as in
/// `ShardedBatch::EmptyTail`). Unset gradients contribute zero so every rank
/// participates identically in the flattened all-reduce.
///
/// # Errors
///
/// Returns an error when `global_samples == 0`, parameter counts or shapes
/// disagree across ranks, a parameter belongs to another runtime, or a
/// collective/device transfer fails.
pub fn synchronize_gradients(
	group: &dyn ProcessGroup,
	runtime: &Runtime,
	parameters: &[Parameter],
	local_samples: u64,
) -> Result<u64> {
	let owner = runtime.handle();
	for parameter in parameters {
		if !parameter.data().runtime().same_as(&owner) {
			return Err(Error::invalid_argument(format!(
				"parameter {} belongs to another Runtime",
				parameter.name()
			)));
		}
	}

	let mut sample_buf = [local_samples];
	group.all_reduce_u64(&mut sample_buf, ReduceOp::Sum)?;
	let global_samples = sample_buf[0];
	if global_samples == 0 {
		return Err(Error::invalid_argument(
			"distributed synchronization requires at least one global sample",
		));
	}

	let trainable: Vec<&Parameter> = parameters
		.iter()
		.filter(|parameter| parameter.requires_grad())
		.collect();
	let total_elements = trainable
		.iter()
		.try_fold(0_usize, |acc, p| acc.checked_add(p.data().num_elements()))
		.ok_or_else(|| Error::out_of_range("trainable parameter element count overflows usize"))?;

	let mut shape_sig = Vec::with_capacity(16);
	shape_sig.extend_from_slice(&(trainable.len() as u64).to_le_bytes());
	shape_sig.extend_from_slice(&(total_elements as u64).to_le_bytes());
	let signatures = group.all_gather_bytes(&shape_sig)?;
	for (rank, sig) in signatures.iter().enumerate() {
		if sig != &signatures[0] {
			let msg = format!("trainable parameter signature mismatch between rank 0 and rank {rank}");
			group.abort(&msg);
			return Err(Error::invalid_argument(msg));
		}
	}

	if total_elements == 0 {
		return Ok(global_samples);
	}

	let mut flat = Vec::with_capacity(total_elements);
	for parameter in &trainable {
		let data = parameter.data();
		if let Some(gradient) = parameter.gradient() {
			if gradient.dtype() != DType::F32 || gradient.shape() != data.shape() {
				return Err(Error::invalid_argument(format!(
					"gradient for parameter {} does not match F32 shape {:?}",
					parameter.name(),
					data.shape()
				)));
			}
			flat.extend_from_slice(&gradient.read_f32()?);
		} else {
			flat.resize(flat.len() + data.num_elements(), 0.0_f32);
		}
	}

	group.all_reduce_f32(&mut flat, ReduceOp::Sum)?;

	#[allow(clippy::cast_precision_loss)]
	let denom = global_samples as f64;
	for value in &mut flat {
		*value = (f64::from(*value) / denom) as f32;
	}

	let mut offset = 0_usize;
	for parameter in trainable {
		let shape = parameter.data().shape().to_vec();
		let count = parameter.data().num_elements();
		let synced = Matrix::new_from_slice_on(runtime, shape, &flat[offset..offset + count])?;
		parameter.set_gradient(synced);
		offset += count;
	}
	Ok(global_samples)
}

/// Resolve and combine an [`AccuracyCount`] across all ranks in `group`.
///
/// # Errors
///
/// Returns device resolution or collective errors.
pub fn all_reduce_accuracy_count(
	group: &dyn ProcessGroup,
	count: &mut AccuracyCount,
) -> Result<AccuracyCount> {
	count.resolve()?;
	let (correct, samples) = count.counts();
	let mut pair = [correct, samples];
	group.all_reduce_u64(&mut pair, ReduceOp::Sum)?;
	let mut reduced = AccuracyCount::new();
	reduced.update(pair[0], pair[1]);
	Ok(reduced)
}

/// Combine a mergeable [`WeightedMean`] across all ranks in `group`.
///
/// # Errors
///
/// Returns collective or weight-validation errors.
pub fn all_reduce_weighted_mean(
	group: &dyn ProcessGroup,
	mean: WeightedMean,
) -> Result<WeightedMean> {
	let mut pair = [mean.sum(), mean.weight()];
	group.all_reduce_f64(&mut pair, ReduceOp::Sum)?;
	let mut reduced = WeightedMean::new();
	if pair[1] > 0.0 || !pair[1].is_finite() {
		reduced.update(pair[0], pair[1])?;
	}
	Ok(reduced)
}

/// Combine [`ConfusionCounts`] across all ranks in `group`.
///
/// # Errors
///
/// Returns `InvalidArgument` if class counts differ across ranks, or
/// collective errors.
pub fn all_reduce_confusion_counts(
	group: &dyn ProcessGroup,
	counts: &ConfusionCounts,
) -> Result<ConfusionCounts> {
	let classes_bytes = (counts.classes() as u64).to_le_bytes();
	let all_classes = group.all_gather_bytes(&classes_bytes)?;
	for (rank, peer) in all_classes.iter().enumerate() {
		if peer != &all_classes[0] {
			let msg = format!("confusion count class count mismatch between rank 0 and rank {rank}");
			group.abort(&msg);
			return Err(Error::invalid_argument(msg));
		}
	}
	let mut table = counts.table().to_vec();
	group.all_reduce_u64(&mut table, ReduceOp::Sum)?;
	ConfusionCounts::from_table(counts.classes(), table)
}

/// Combine [`EvaluationReport`] totals across all ranks in `group` using exact
/// sample-weighted loss and summed sample/batch/correct counts.
///
/// # Errors
///
/// Returns `InvalidArgument` if `categorical_accuracy` presence differs across
/// ranks, or collective errors.
pub fn all_reduce_evaluation_report(
	group: &dyn ProcessGroup,
	report: EvaluationReport,
) -> Result<EvaluationReport> {
	let has_correct = [u8::from(report.correct.is_some())];
	let peers = group.all_gather_bytes(&has_correct)?;
	for (rank, peer) in peers.iter().enumerate() {
		if peer != &peers[0] {
			let msg = format!(
				"evaluation report categorical_accuracy flag mismatch between rank 0 and rank {rank}"
			);
			group.abort(&msg);
			return Err(Error::invalid_argument(msg));
		}
	}
	#[allow(clippy::cast_precision_loss)]
	let local_weighted_loss = if report.summary.samples == 0 {
		0.0
	} else {
		report.summary.loss * report.summary.samples as f64
	};
	let mut loss_sum = [local_weighted_loss];
	group.all_reduce_f64(&mut loss_sum, ReduceOp::Sum)?;

	let mut counts = [
		report.summary.samples,
		report.summary.batches,
		report.correct.unwrap_or(0),
	];
	group.all_reduce_u64(&mut counts, ReduceOp::Sum)?;

	let samples = counts[0];
	#[allow(clippy::cast_precision_loss)]
	let loss = if samples == 0 {
		0.0
	} else {
		loss_sum[0] / samples as f64
	};
	let mut summary = report.summary;
	summary.loss = loss;
	summary.samples = samples;
	summary.batches = counts[1];
	Ok(EvaluationReport {
		summary,
		correct: report.correct.map(|_| counts[2]),
	})
}

pub(crate) fn reduce_f32_slices(inputs: &[Vec<f32>], op: ReduceOp) -> Vec<f32> {
	let world = inputs.len();
	let len = inputs.first().map_or(0, Vec::len);
	let mut out = vec![0.0_f32; len];
	for idx in 0..len {
		out[idx] = match op {
			ReduceOp::Sum => {
				let mut acc = 0.0_f32;
				for row in inputs {
					acc += row[idx];
				}
				acc
			}
			ReduceOp::Mean => {
				let mut acc = 0.0_f32;
				for row in inputs {
					acc += row[idx];
				}
				#[allow(clippy::cast_precision_loss)]
				{
					acc / world as f32
				}
			}
			ReduceOp::Max => {
				let mut acc = inputs[0][idx];
				for row in &inputs[1..] {
					let value = row[idx];
					acc = if acc.is_nan() || value.is_nan() {
						f32::NAN
					} else {
						acc.max(value)
					};
				}
				acc
			}
			ReduceOp::Min => {
				let mut acc = inputs[0][idx];
				for row in &inputs[1..] {
					let value = row[idx];
					acc = if acc.is_nan() || value.is_nan() {
						f32::NAN
					} else {
						acc.min(value)
					};
				}
				acc
			}
		};
	}
	out
}

pub(crate) fn reduce_f64_slices(inputs: &[Vec<f64>], op: ReduceOp) -> Vec<f64> {
	let world = inputs.len();
	let len = inputs.first().map_or(0, Vec::len);
	let mut out = vec![0.0_f64; len];
	for idx in 0..len {
		out[idx] = match op {
			ReduceOp::Sum => {
				let mut acc = 0.0_f64;
				for row in inputs {
					acc += row[idx];
				}
				acc
			}
			ReduceOp::Mean => {
				let mut acc = 0.0_f64;
				for row in inputs {
					acc += row[idx];
				}
				#[allow(clippy::cast_precision_loss)]
				{
					acc / world as f64
				}
			}
			ReduceOp::Max => {
				let mut acc = inputs[0][idx];
				for row in &inputs[1..] {
					let value = row[idx];
					acc = if acc.is_nan() || value.is_nan() {
						f64::NAN
					} else {
						acc.max(value)
					};
				}
				acc
			}
			ReduceOp::Min => {
				let mut acc = inputs[0][idx];
				for row in &inputs[1..] {
					let value = row[idx];
					acc = if acc.is_nan() || value.is_nan() {
						f64::NAN
					} else {
						acc.min(value)
					};
				}
				acc
			}
		};
	}
	out
}

pub(crate) fn reduce_u64_slices(inputs: &[Vec<u64>], op: ReduceOp) -> Vec<u64> {
	let world = inputs.len() as u128;
	let len = inputs.first().map_or(0, Vec::len);
	let mut out = vec![0_u64; len];
	for idx in 0..len {
		out[idx] = match op {
			ReduceOp::Sum => {
				let mut acc = 0_u64;
				for row in inputs {
					acc = acc.saturating_add(row[idx]);
				}
				acc
			}
			ReduceOp::Mean => {
				let mut acc = 0_u128;
				for row in inputs {
					acc += u128::from(row[idx]);
				}
				(acc / world) as u64
			}
			ReduceOp::Max => {
				let mut acc = inputs[0][idx];
				for row in &inputs[1..] {
					acc = acc.max(row[idx]);
				}
				acc
			}
			ReduceOp::Min => {
				let mut acc = inputs[0][idx];
				for row in &inputs[1..] {
					acc = acc.min(row[idx]);
				}
				acc
			}
		};
	}
	out
}

const fn dtype_tag(dtype: DType) -> u8 {
	match dtype {
		DType::U8 => 1,
		DType::F16 => 2,
		DType::F32 => 3,
		DType::I32 => 4,
		DType::U32 => 5,
	}
}

fn encode_matrix_meta(matrix: &Matrix) -> Result<Vec<u8>> {
	let rank = u32::try_from(matrix.shape().len())
		.map_err(|_| Error::out_of_range("matrix rank exceeds u32"))?;
	let mut out = Vec::with_capacity(5 + matrix.shape().len() * 8);
	out.push(dtype_tag(matrix.dtype()));
	out.extend_from_slice(&rank.to_le_bytes());
	for &dim in matrix.shape() {
		out.extend_from_slice(&(dim as u64).to_le_bytes());
	}
	Ok(out)
}

fn encode_model_topology(
	params: &[crate::ml::NamedParameter],
	buffers: &[crate::ml::NamedBuffer],
	states: &[crate::ml::NamedStateU32],
) -> Result<Vec<u8>> {
	let mut out = Vec::new();
	out.extend_from_slice(&(params.len() as u64).to_le_bytes());
	for entry in params {
		let path_bytes = entry.path().as_bytes();
		out.extend_from_slice(&(path_bytes.len() as u32).to_le_bytes());
		out.extend_from_slice(path_bytes);
		out.extend_from_slice(&encode_matrix_meta(&entry.parameter().data())?);
	}
	out.extend_from_slice(&(buffers.len() as u64).to_le_bytes());
	for entry in buffers {
		let path_bytes = entry.path().as_bytes();
		out.extend_from_slice(&(path_bytes.len() as u32).to_le_bytes());
		out.extend_from_slice(path_bytes);
		out.push(u8::from(entry.persistent()));
		out.extend_from_slice(&encode_matrix_meta(&entry.data())?);
	}
	out.extend_from_slice(&(states.len() as u64).to_le_bytes());
	for entry in states {
		let path_bytes = entry.path().as_bytes();
		out.extend_from_slice(&(path_bytes.len() as u32).to_le_bytes());
		out.extend_from_slice(path_bytes);
	}
	Ok(out)
}
