use std::{cell::Cell, time::SystemTime};

use crate::{
	DType, Error, Matrix, OpAttribute, OperationContract, Result,
	matrix::autograd,
	runtime::{BufferBinding, ComputeDispatch, KernelId, PushConstant, SemanticDispatch},
};

thread_local! {
	static RNG_STATE: Cell<u64> = Cell::new(initial_seed());
}

/// Replace the current thread's implicit random seed source.
///
/// Explicit nonzero operation seeds bypass this state. Passing zero to a Philox
/// operation consumes one value from this deterministic thread-local sequence.
pub fn set_rng_seed(seed: u64) {
	RNG_STATE.set(seed);
}

/// Generate uniformly distributed FP32 values with `input`'s shape.
///
/// `input` supplies shape, dtype, runtime, and semantic lineage; its values are
/// not read. A nonzero `seed` is exact. Zero consumes the thread-local seed
/// sequence controlled by [`set_rng_seed`].
///
/// # Errors
///
/// Returns an error unless `input` is FP32, `low < high`, both bounds are
/// finite, or runtime allocation/recording fails.
pub fn philox_uniform(input: &Matrix, low: f32, high: f32, seed: u64) -> Result<Matrix> {
	if input.dtype() != DType::F32 {
		return Err(Error::invalid_argument(
			"oa::FnMatrix::philoxUniform requires an F32 input",
		));
	}
	if !low.is_finite() || !high.is_finite() || low >= high {
		return Err(Error::invalid_argument(
			"oa::FnMatrix::philoxUniform requires finite low < high",
		));
	}
	let seed = resolve_seed(seed);
	let contract = crate::core::operation::matrix::PHILOX_UNIFORM;
	let eager_kernel = KernelId::MatrixPhiloxUniformF32;
	let replay_kernel = KernelId::MatrixPhiloxUniformReplayF32;
	let runtime = input.runtime();
	let element_count = u32::try_from(input.num_elements()).map_err(|_| {
		Error::invalid_argument(format!("{} element count exceeds u32", contract.name()))
	})?;
	let output = Matrix::allocate_output(
		runtime,
		input.shape().to_vec(),
		input.num_elements(),
		DType::F32,
	)?;
	if element_count == 0 {
		return Ok(output);
	}
	let payload = [
		PushConstant::U32(element_count),
		PushConstant::U32(seed as u32),
		PushConstant::U32((seed >> 32) as u32),
		PushConstant::U32(0),
		PushConstant::F32(low),
		PushConstant::F32(high),
	];
	let attributes = [
		OpAttribute::Float {
			name: contract.attribute_specs()[0].name().into(),
			value: f64::from(low),
		},
		OpAttribute::Float {
			name: contract.attribute_specs()[1].name().into(),
			value: f64::from(high),
		},
		OpAttribute::UnsignedInteger {
			name: "seed".into(),
			value: seed,
		},
	];
	let inputs = [input];
	let outputs = [&output];
	if runtime.capture_active() {
		let state = Matrix::new_from_slice_handle(runtime, vec![1], &[0_u32])?;
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::write(output.storage()),
			BufferBinding::read(state.storage()),
		];
		runtime.record_semantic(
			ComputeDispatch {
				kernel: replay_kernel,
				buffers: &buffers,
				push_constants: &payload,
				workgroups: replay_kernel.linear_workgroups(element_count),
				indirect: None,
			},
			SemanticDispatch {
				contract,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
		advance_replay_state(&state)?;
	} else {
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::write(output.storage()),
		];
		runtime.record_semantic(
			ComputeDispatch {
				kernel: eager_kernel,
				buffers: &buffers,
				push_constants: &payload,
				workgroups: eager_kernel.linear_workgroups(element_count),
				indirect: None,
			},
			SemanticDispatch {
				contract,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	Ok(output)
}

/// Generate normally distributed FP32 values with `input`'s shape.
///
/// # Errors
///
/// Returns an error unless `input` is FP32, `mean` and `stddev` are finite,
/// `stddev` is nonnegative, or runtime allocation/recording fails.
pub fn philox_normal(input: &Matrix, mean: f32, stddev: f32, seed: u64) -> Result<Matrix> {
	if input.dtype() != DType::F32 {
		return Err(Error::invalid_argument(
			"oa::FnMatrix::philoxNormal requires an F32 input",
		));
	}
	if !mean.is_finite() || !stddev.is_finite() || stddev < 0.0 {
		return Err(Error::invalid_argument(
			"oa::FnMatrix::philoxNormal requires a finite mean and nonnegative finite stddev",
		));
	}
	let seed = resolve_seed(seed);
	let contract = crate::core::operation::matrix::PHILOX_NORMAL;
	let eager_kernel = KernelId::MatrixPhiloxNormalF32;
	let replay_kernel = KernelId::MatrixPhiloxNormalReplayF32;
	let runtime = input.runtime();
	let element_count = u32::try_from(input.num_elements()).map_err(|_| {
		Error::invalid_argument(format!("{} element count exceeds u32", contract.name()))
	})?;
	let output = Matrix::allocate_output(
		runtime,
		input.shape().to_vec(),
		input.num_elements(),
		DType::F32,
	)?;
	if element_count == 0 {
		return Ok(output);
	}
	let payload = [
		PushConstant::U32(element_count),
		PushConstant::U32(seed as u32),
		PushConstant::U32((seed >> 32) as u32),
		PushConstant::U32(0),
		PushConstant::F32(mean),
		PushConstant::F32(stddev),
	];
	let attributes = [
		OpAttribute::Float {
			name: contract.attribute_specs()[0].name().into(),
			value: f64::from(mean),
		},
		OpAttribute::Float {
			name: contract.attribute_specs()[1].name().into(),
			value: f64::from(stddev),
		},
		OpAttribute::UnsignedInteger {
			name: "seed".into(),
			value: seed,
		},
	];
	let inputs = [input];
	let outputs = [&output];
	if runtime.capture_active() {
		let state = Matrix::new_from_slice_handle(runtime, vec![1], &[0_u32])?;
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::write(output.storage()),
			BufferBinding::read(state.storage()),
		];
		runtime.record_semantic(
			ComputeDispatch {
				kernel: replay_kernel,
				buffers: &buffers,
				push_constants: &payload,
				workgroups: replay_kernel.linear_workgroups(element_count),
				indirect: None,
			},
			SemanticDispatch {
				contract,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
		advance_replay_state(&state)?;
	} else {
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::write(output.storage()),
		];
		runtime.record_semantic(
			ComputeDispatch {
				kernel: eager_kernel,
				buffers: &buffers,
				push_constants: &payload,
				workgroups: eager_kernel.linear_workgroups(element_count),
				indirect: None,
			},
			SemanticDispatch {
				contract,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	Ok(output)
}

/// Sample one I32 class index from each final-axis row of FP32 logits.
///
/// Nonpositive temperature selects the first maximum deterministically.
/// Positive temperature uses the donor Philox categorical route; positive
/// `top_k` restricts candidates and `top_p` applies nucleus truncation after
/// descending TopK. Rank-one input is treated as one row.
///
/// # Errors
///
/// Returns an error when logits are not nonempty rank-one or rank-two FP32,
/// a sorted candidate count exceeds 1024, sizes do not fit the shader ABI,
/// allocation fails, or runtime recording fails.
pub fn sample_logits(
	logits: &Matrix,
	temperature: f32,
	top_k: i32,
	top_p: f32,
	seed: u64,
) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::SAMPLE_LOGITS;
	let operation = CONTRACT.name();
	if logits.dtype() != DType::F32 || !(1..=2).contains(&logits.shape().len()) {
		return Err(Error::invalid_argument(format!(
			"{operation} requires rank-one or rank-two F32 logits"
		)));
	}
	let vocabulary = *logits.shape().last().expect("validated logits rank");
	let rows = if logits.shape().len() == 1 {
		1
	} else {
		logits.shape()[0]
	};
	if rows == 0 || vocabulary == 0 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires positive row and vocabulary extents"
		)));
	}
	let rows_u32 = u32::try_from(rows)
		.map_err(|_| Error::invalid_argument(format!("{operation} row count exceeds u32")))?;
	let vocabulary_u32 = u32::try_from(vocabulary)
		.map_err(|_| Error::invalid_argument(format!("{operation} vocabulary extent exceeds u32")))?;
	let candidates = if top_k > 0 {
		usize::try_from(top_k)
			.expect("positive i32 fits usize")
			.min(vocabulary)
	} else {
		vocabulary
	};
	let normalized_top_p = top_p.clamp(1.0e-7, 1.0);
	let sorted_route = top_k > 0 || normalized_top_p < 1.0;
	let effective_seed = if temperature > 0.0 {
		resolve_seed(seed)
	} else {
		seed
	};
	let output = Matrix::allocate(logits.runtime(), vec![rows], rows, DType::I32)?;
	let attributes = [
		OpAttribute::Float {
			name: "temperature".into(),
			value: f64::from(temperature),
		},
		OpAttribute::SignedInteger {
			name: "topK".into(),
			value: i64::from(top_k),
		},
		OpAttribute::Float {
			name: "topP".into(),
			value: f64::from(normalized_top_p),
		},
		OpAttribute::UnsignedInteger {
			name: "seed".into(),
			value: effective_seed,
		},
	];
	let inputs = [logits];
	let outputs = [&output];
	let semantic = SemanticDispatch {
		contract: CONTRACT,
		inputs: &inputs,
		outputs: &outputs,
		attributes: &attributes,
	};
	if temperature <= 0.0 {
		let buffers = [
			BufferBinding::read(logits.storage()),
			BufferBinding::write(output.storage()),
		];
		let push_constants = [
			PushConstant::U32(rows_u32),
			PushConstant::U32(vocabulary_u32),
		];
		logits.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixSampleLogitsGreedyF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixSampleLogitsGreedyF32.linear_workgroups(rows_u32),
				indirect: None,
			},
			semantic,
		)?;
		return Ok(output);
	}

	if sorted_route && candidates > 1024 {
		return Err(Error::invalid_argument(format!(
			"{operation} top-k/top-p candidate count exceeds 1024"
		)));
	}
	let random = Matrix::allocate(logits.runtime(), vec![rows], rows, DType::F32)?;
	let random_payload = [
		PushConstant::U32(rows_u32),
		PushConstant::U32(effective_seed as u32),
		PushConstant::U32((effective_seed >> 32) as u32),
		PushConstant::U32(0),
		PushConstant::F32(0.0),
		PushConstant::F32(1.0),
	];
	if !sorted_route {
		let random_buffers_eager = [
			BufferBinding::read(logits.storage()),
			BufferBinding::write(random.storage()),
		];
		let sample_buffers = [
			BufferBinding::read(logits.storage()),
			BufferBinding::read(random.storage()),
			BufferBinding::write(output.storage()),
		];
		let sample_payload = [
			PushConstant::U32(rows_u32),
			PushConstant::U32(vocabulary_u32),
			PushConstant::F32(temperature),
		];
		let runtime = logits.runtime();
		if runtime.capture_active() {
			let state = Matrix::new_from_slice_handle(runtime, vec![1], &[0_u32])?;
			let random_buffers = [
				BufferBinding::read(logits.storage()),
				BufferBinding::write(random.storage()),
				BufferBinding::read(state.storage()),
			];
			let advance_buffers = [BufferBinding::read_write(state.storage())];
			let dispatches = [
				ComputeDispatch {
					kernel: KernelId::MatrixPhiloxUniformReplayF32,
					buffers: &random_buffers,
					push_constants: &random_payload,
					workgroups: KernelId::MatrixPhiloxUniformReplayF32.linear_workgroups(rows_u32),
					indirect: None,
				},
				ComputeDispatch {
					kernel: KernelId::MatrixPhiloxReplayAdvanceU32,
					buffers: &advance_buffers,
					push_constants: &[],
					workgroups: [1, 1, 1],
					indirect: None,
				},
				ComputeDispatch {
					kernel: KernelId::MatrixSampleLogitsDenseF32,
					buffers: &sample_buffers,
					push_constants: &sample_payload,
					workgroups: KernelId::MatrixSampleLogitsDenseF32.linear_workgroups(rows_u32),
					indirect: None,
				},
			];
			runtime.record_split_semantic(&dispatches, semantic)
		} else {
			let dispatches = [
				ComputeDispatch {
					kernel: KernelId::MatrixPhiloxUniformF32,
					buffers: &random_buffers_eager,
					push_constants: &random_payload,
					workgroups: KernelId::MatrixPhiloxUniformF32.linear_workgroups(rows_u32),
					indirect: None,
				},
				ComputeDispatch {
					kernel: KernelId::MatrixSampleLogitsDenseF32,
					buffers: &sample_buffers,
					push_constants: &sample_payload,
					workgroups: KernelId::MatrixSampleLogitsDenseF32.linear_workgroups(rows_u32),
					indirect: None,
				},
			];
			runtime.record_split_semantic(&dispatches, semantic)
		}?;
	} else {
		let operation = semantic.contract.name();
		let candidates_u32 = u32::try_from(candidates)
			.map_err(|_| Error::invalid_argument(format!("{operation} candidate count exceeds u32")))?;
		let candidate_count = usize::try_from(rows_u32)
			.expect("u32 fits usize")
			.checked_mul(candidates)
			.ok_or_else(|| Error::invalid_argument(format!("{operation} candidate size overflows")))?;
		let values = Matrix::allocate(
			logits.runtime(),
			vec![rows_u32 as usize, candidates],
			candidate_count,
			DType::F32,
		)?;
		let indices = Matrix::allocate(
			logits.runtime(),
			vec![rows_u32 as usize, candidates],
			candidate_count,
			DType::I32,
		)?;
		let top_k_buffers = [
			BufferBinding::read(logits.storage()),
			BufferBinding::write(values.storage()),
			BufferBinding::write(indices.storage()),
		];
		let top_k_payload = [
			PushConstant::U32(rows_u32),
			PushConstant::U32(vocabulary_u32),
			PushConstant::U32(candidates_u32),
		];
		let random_buffers_eager = [
			BufferBinding::read(logits.storage()),
			BufferBinding::write(random.storage()),
		];
		let sample_buffers = [
			BufferBinding::read(values.storage()),
			BufferBinding::read(indices.storage()),
			BufferBinding::read(random.storage()),
			BufferBinding::write(output.storage()),
		];
		let sample_payload = [
			PushConstant::U32(rows_u32),
			PushConstant::U32(candidates_u32),
			PushConstant::F32(temperature),
			PushConstant::F32(normalized_top_p),
		];
		let runtime = logits.runtime();
		if runtime.capture_active() {
			let state = Matrix::new_from_slice_handle(runtime, vec![1], &[0_u32])?;
			let random_buffers = [
				BufferBinding::read(logits.storage()),
				BufferBinding::write(random.storage()),
				BufferBinding::read(state.storage()),
			];
			let advance_buffers = [BufferBinding::read_write(state.storage())];
			let dispatches = [
				ComputeDispatch {
					kernel: KernelId::MatrixTopKF32,
					buffers: &top_k_buffers,
					push_constants: &top_k_payload,
					workgroups: [rows_u32, 1, 1],
					indirect: None,
				},
				ComputeDispatch {
					kernel: KernelId::MatrixPhiloxUniformReplayF32,
					buffers: &random_buffers,
					push_constants: &random_payload,
					workgroups: KernelId::MatrixPhiloxUniformReplayF32.linear_workgroups(rows_u32),
					indirect: None,
				},
				ComputeDispatch {
					kernel: KernelId::MatrixPhiloxReplayAdvanceU32,
					buffers: &advance_buffers,
					push_constants: &[],
					workgroups: [1, 1, 1],
					indirect: None,
				},
				ComputeDispatch {
					kernel: KernelId::MatrixSampleLogitsSortedF32,
					buffers: &sample_buffers,
					push_constants: &sample_payload,
					workgroups: KernelId::MatrixSampleLogitsSortedF32.linear_workgroups(rows_u32),
					indirect: None,
				},
			];
			runtime.record_split_semantic(&dispatches, semantic)
		} else {
			let dispatches = [
				ComputeDispatch {
					kernel: KernelId::MatrixTopKF32,
					buffers: &top_k_buffers,
					push_constants: &top_k_payload,
					workgroups: [rows_u32, 1, 1],
					indirect: None,
				},
				ComputeDispatch {
					kernel: KernelId::MatrixPhiloxUniformF32,
					buffers: &random_buffers_eager,
					push_constants: &random_payload,
					workgroups: KernelId::MatrixPhiloxUniformF32.linear_workgroups(rows_u32),
					indirect: None,
				},
				ComputeDispatch {
					kernel: KernelId::MatrixSampleLogitsSortedF32,
					buffers: &sample_buffers,
					push_constants: &sample_payload,
					workgroups: KernelId::MatrixSampleLogitsSortedF32.linear_workgroups(rows_u32),
					indirect: None,
				},
			];
			runtime.record_split_semantic(&dispatches, semantic)
		}?;
	}
	Ok(output)
}

/// Apply inverted Dropout with a Philox-generated mask.
///
/// Kept values are scaled by `1 / (1 - probability)`. The effective seed is
/// retained for the reverse pass, and captured execution advances its random
/// counter once per replay without rebuilding the graph.
///
/// # Errors
///
/// Returns an error unless `input` is FP32, `probability` is finite and in
/// `[0, 1)`, or runtime allocation/recording fails.
pub fn dropout(input: &Matrix, probability: f32, seed: u64) -> Result<Matrix> {
	dropout_impl(input, probability, seed, None)
}

#[cfg(feature = "ml")]
pub(crate) fn dropout_streamed(
	input: &Matrix,
	probability: f32,
	seed: u64,
	rng: &crate::ml::NamedRngState,
) -> Result<Matrix> {
	if input.dtype() != DType::F32 {
		return Err(Error::invalid_argument(
			"oa::FnMatrix::dropout requires an F32 input",
		));
	}
	if !probability.is_finite() || !(0.0..1.0).contains(&probability) {
		return Err(Error::invalid_argument(
			"oa::FnMatrix::dropout probability must be finite and in [0, 1)",
		));
	}
	if probability == 0.0 {
		return Ok(input.clone());
	}
	if let Some(generation) = input.runtime().capture_generation() {
		let (slot_index, forward_state, backward_state) =
			rng.captured_slot(input.runtime(), generation)?;
		let anchor_seed = if seed != 0 {
			seed.wrapping_add(slot_index as u64)
		} else {
			0
		};
		return dropout_impl(
			input,
			probability,
			anchor_seed,
			Some((forward_state, backward_state)),
		);
	}
	let draw = rng.next_eager_draw()?;
	dropout_impl(input, probability, seed.wrapping_add(draw), None)
}

fn dropout_impl(
	input: &Matrix,
	probability: f32,
	seed: u64,
	captured_pair: Option<(Matrix, Matrix)>,
) -> Result<Matrix> {
	if input.dtype() != DType::F32 {
		return Err(Error::invalid_argument(
			"oa::FnMatrix::dropout requires an F32 input",
		));
	}
	if !probability.is_finite() || !(0.0..1.0).contains(&probability) {
		return Err(Error::invalid_argument(
			"oa::FnMatrix::dropout probability must be finite and in [0, 1)",
		));
	}
	if probability == 0.0 {
		return Ok(input.clone());
	}
	let seed = resolve_seed(seed);
	let contract = crate::core::operation::matrix::DROPOUT;
	let eager_kernel = KernelId::MatrixDropoutF32;
	let replay_kernel = KernelId::MatrixDropoutReplayF32;
	let runtime = input.runtime();
	let element_count = u32::try_from(input.num_elements()).map_err(|_| {
		Error::invalid_argument(format!("{} element count exceeds u32", contract.name()))
	})?;
	let output = Matrix::allocate(
		runtime,
		input.shape().to_vec(),
		input.num_elements(),
		DType::F32,
	)?;

	let mut backward_replay_state = None;
	if element_count != 0 {
		let payload = [
			PushConstant::U32(element_count),
			PushConstant::U32(seed as u32),
			PushConstant::U32((seed >> 32) as u32),
			PushConstant::U32(0),
			PushConstant::F32(probability),
		];
		let attributes = [
			OpAttribute::Float {
				name: "probability".into(),
				value: f64::from(probability),
			},
			OpAttribute::UnsignedInteger {
				name: "seed".into(),
				value: seed,
			},
		];
		let inputs = [input];
		let outputs = [&output];
		if runtime.capture_active() {
			let state = match captured_pair {
				Some((forward_state, backward_state)) => {
					backward_replay_state = Some(backward_state);
					forward_state
				}
				None => Matrix::new_from_slice_handle(runtime, vec![1], &[0_u32])?,
			};
			let buffers = [
				BufferBinding::read(input.storage()),
				BufferBinding::write(output.storage()),
				BufferBinding::read(state.storage()),
			];
			runtime.record_semantic(
				ComputeDispatch {
					kernel: replay_kernel,
					buffers: &buffers,
					push_constants: &payload,
					workgroups: replay_kernel.linear_workgroups(element_count),
					indirect: None,
				},
				SemanticDispatch {
					contract,
					inputs: &inputs,
					outputs: &outputs,
					attributes: &attributes,
				},
			)?;
			advance_replay_state(&state)?;
		} else {
			let buffers = [
				BufferBinding::read(input.storage()),
				BufferBinding::write(output.storage()),
			];
			runtime.record_semantic(
				ComputeDispatch {
					kernel: eager_kernel,
					buffers: &buffers,
					push_constants: &payload,
					workgroups: eager_kernel.linear_workgroups(element_count),
					indirect: None,
				},
				SemanticDispatch {
					contract,
					inputs: &inputs,
					outputs: &outputs,
					attributes: &attributes,
				},
			)?;
		}
	}

	autograd::record_dropout(
		input,
		&output,
		probability,
		seed,
		backward_replay_state.as_ref(),
	)?;
	Ok(output)
}

pub(crate) fn dropout_backward(
	gradient: &Matrix,
	probability: f32,
	seed: u64,
	replay_state: Option<&Matrix>,
) -> Result<Matrix> {
	let contract = crate::core::operation::matrix::DROPOUT_BACKWARD;
	let eager_kernel = KernelId::MatrixDropoutBackwardF32;
	let replay_kernel = KernelId::MatrixDropoutBackwardReplayF32;
	let runtime = gradient.runtime();
	let element_count = u32::try_from(gradient.num_elements()).map_err(|_| {
		Error::invalid_argument(format!("{} element count exceeds u32", contract.name()))
	})?;
	let output = Matrix::allocate(
		runtime,
		gradient.shape().to_vec(),
		gradient.num_elements(),
		DType::F32,
	)?;
	if element_count == 0 {
		return Ok(output);
	}
	let payload = [
		PushConstant::U32(element_count),
		PushConstant::U32(seed as u32),
		PushConstant::U32((seed >> 32) as u32),
		PushConstant::U32(0),
		PushConstant::F32(probability),
	];
	let attributes = [
		OpAttribute::Float {
			name: "probability".into(),
			value: f64::from(probability),
		},
		OpAttribute::UnsignedInteger {
			name: "seed".into(),
			value: seed,
		},
	];
	let inputs = [gradient];
	let outputs = [&output];
	if runtime.capture_active() {
		let state = match replay_state {
			Some(state) => state.clone(),
			None => Matrix::new_from_slice_handle(runtime, vec![1], &[0_u32])?,
		};
		let buffers = [
			BufferBinding::read(gradient.storage()),
			BufferBinding::write(output.storage()),
			BufferBinding::read(state.storage()),
		];
		runtime.record_semantic(
			ComputeDispatch {
				kernel: replay_kernel,
				buffers: &buffers,
				push_constants: &payload,
				workgroups: replay_kernel.linear_workgroups(element_count),
				indirect: None,
			},
			SemanticDispatch {
				contract,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
		advance_replay_state(&state)?;
	} else {
		let buffers = [
			BufferBinding::read(gradient.storage()),
			BufferBinding::write(output.storage()),
		];
		runtime.record_semantic(
			ComputeDispatch {
				kernel: eager_kernel,
				buffers: &buffers,
				push_constants: &payload,
				workgroups: eager_kernel.linear_workgroups(element_count),
				indirect: None,
			},
			SemanticDispatch {
				contract,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	Ok(output)
}

fn advance_replay_state(state: &Matrix) -> Result<()> {
	let buffers = [BufferBinding::read_write(state.storage())];
	let inputs = [state];
	let outputs = [state];
	state.runtime().record_semantic(
		ComputeDispatch {
			kernel: KernelId::MatrixPhiloxReplayAdvanceU32,
			buffers: &buffers,
			push_constants: &[],
			workgroups: [1, 1, 1],
			indirect: None,
		},
		SemanticDispatch {
			contract: crate::core::operation::matrix::PHILOX_REPLAY_ADVANCE,
			inputs: &inputs,
			outputs: &outputs,
			attributes: &[],
		},
	)
}

fn resolve_seed(seed: u64) -> u64 {
	if seed != 0 {
		return seed;
	}
	let state = RNG_STATE.get().wrapping_add(0x9e37_79b9_7f4a_7c15);
	RNG_STATE.set(state);
	let mut value = state;
	value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
	value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
	value ^ (value >> 31)
}

fn initial_seed() -> u64 {
	SystemTime::UNIX_EPOCH
		.elapsed()
		.map_or(0x243f_6a88_85a3_08d3, |duration| duration.as_nanos() as u64)
}
