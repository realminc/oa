//! Matrix selection and sparse-routing operations.

use crate::{
	DType, Error, Matrix, OpAttribute, OperationContract, Result,
	matrix::autograd,
	runtime::{
		BufferBinding, ComputeDispatch, IndirectDispatch, KernelId, OptionalSemanticDispatch,
		PushConstant, RuntimeHandle, SemanticDispatch,
	},
};

const TOP_K_LIMIT: usize = 1024;
const EXPERT_LIMIT: usize = 256;

/// Gather rows from an FP32 table using arbitrary-shape integer indices.
///
/// The table must be `[rows,width]`; indices are flattened and output is
/// `[num_indices,width]`, matching OA C++ `FnMatrix::gather`. U8, U32, and I32
/// indices use one bounded kernel. Invalid rows produce NaN without reading
/// outside the table.
///
/// # Errors
///
/// Returns an error for incompatible rank, dtype, Runtime ownership, shader ABI,
/// allocation, or recording.
pub fn gather(input: &Matrix, indices: &Matrix) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::GATHER;
	let operation = CONTRACT.name();
	let [rows, width] = input.shape() else {
		return Err(Error::invalid_argument(format!(
			"{operation} input must have shape [rows,width]"
		)));
	};
	if *rows == 0
		|| *width == 0
		|| input.dtype() != DType::F32
		|| indices.shape().is_empty()
		|| !matches!(indices.dtype(), DType::U8 | DType::U32 | DType::I32)
		|| !input.runtime().same_as(indices.runtime())
	{
		return Err(Error::invalid_argument(format!(
			"{operation} requires a nonempty FP32 [rows,width] table and same-runtime U8/U32/I32 indices"
		)));
	}
	let count = indices.num_elements();
	let output_count = count
		.checked_mul(*width)
		.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))?;
	let output = Matrix::allocate(
		input.runtime(),
		vec![count, *width],
		output_count,
		DType::F32,
	)?;
	let output_count_u32 = as_u32(output_count, operation, "output element count")?;
	if output_count_u32 != 0 {
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::read(indices.storage()),
			BufferBinding::write(output.storage()),
		];
		let push_constants = [
			PushConstant::U32(as_u32(count, operation, "index count")?),
			PushConstant::U32(as_u32(*rows, operation, "table row count")?),
			PushConstant::U32(as_u32(*width, operation, "table row width")?),
			PushConstant::U32(u32::from(indices.dtype() != DType::U8)),
		];
		input.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixGatherF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixGatherF32.linear_workgroups(output_count_u32),
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &[input, indices],
				outputs: &[&output],
				attributes: &[],
			},
		)?;
	}
	autograd::record_gather(input, indices, &output)?;
	Ok(output)
}

pub(crate) fn gather_backward(
	input_shape: &[usize],
	indices: &Matrix,
	output_gradient: &Matrix,
) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::GATHER_BACKWARD;
	let operation = CONTRACT.name();
	let [rows, width] = input_shape else {
		return Err(Error::invalid_argument(format!(
			"{operation} input shape must be [rows,width]"
		)));
	};
	let count = indices.num_elements();
	if *rows == 0
		|| *width == 0
		|| indices.shape().is_empty()
		|| !matches!(indices.dtype(), DType::U8 | DType::U32 | DType::I32)
		|| output_gradient.dtype() != DType::F32
		|| output_gradient.shape() != [count, *width]
		|| !indices.runtime().same_as(output_gradient.runtime())
	{
		return Err(Error::invalid_argument(format!(
			"{operation} requires integer indices and matching FP32 [num_indices,width] gradient"
		)));
	}
	let gradient = Matrix::allocate(
		output_gradient.runtime(),
		input_shape.to_vec(),
		rows
			.checked_mul(*width)
			.ok_or_else(|| Error::invalid_argument(format!("{operation} size overflows usize")))?,
		DType::F32,
	)?;
	let rows_u32 = as_u32(*rows, operation, "table row count")?;
	let buffers = [
		BufferBinding::read(indices.storage()),
		BufferBinding::read(output_gradient.storage()),
		BufferBinding::write(gradient.storage()),
	];
	let push_constants = [
		PushConstant::U32(as_u32(count, operation, "index count")?),
		PushConstant::U32(rows_u32),
		PushConstant::U32(as_u32(*width, operation, "table row width")?),
		PushConstant::U32(u32::from(indices.dtype() != DType::U8)),
	];
	let attributes = [OpAttribute::Shape {
		name: "input_shape".into(),
		value: input_shape.to_vec(),
	}];
	output_gradient.runtime().record_semantic(
		ComputeDispatch {
			kernel: KernelId::MatrixGatherBackwardF32,
			buffers: &buffers,
			push_constants: &push_constants,
			workgroups: [rows_u32, 1, 1],
			indirect: None,
		},
		SemanticDispatch {
			contract: CONTRACT,
			inputs: &[indices, output_gradient],
			outputs: &[&gradient],
			attributes: &attributes,
		},
	)?;
	Ok(gradient)
}

/// Largest values and exact I32 source indices returned by [`top_k`].
#[must_use]
pub struct TopKResult {
	/// Values in descending order along the selected last axis.
	pub values: Matrix,
	/// I32 source indices. Equal values select the lower source index first.
	pub indices: Matrix,
}

/// Device-resident stable dropless route plan returned by [`moe_expert_plan`].
#[must_use]
pub struct MoeExpertPlan {
	/// U32 route count for each expert, shaped `[E]`.
	pub counts: Matrix,
	/// U32 exclusive expert offsets, shaped `[E + 1]`.
	pub offsets: Matrix,
	/// U32 source-token index for each expert-major packed route.
	pub packed_token: Matrix,
	/// U32 expert index for each expert-major packed route.
	pub packed_expert: Matrix,
	/// U32 original token-major flat route index for each packed route.
	pub packed_slot: Matrix,
	/// U32 packed position for each original token-major route.
	pub inverse: Matrix,
}

/// Device-resident row-compaction plan returned by [`compact_rows`].
///
/// `row_map`, `count`, and `dispatch_args` are auxiliary device values; only
/// `values` participates in differentiation. `dispatch_args` is consumed by
/// the indirect-dispatch variants [`scatter_rows_indirect`],
/// `crate::matrix::compact_rows_backward`, and
/// `crate::matrix::scatter_rows_backward`.
#[must_use]
pub struct CompactRowsResult {
	/// FP32 packed selected rows, shaped `[T, D]` with unselected slots zeroed.
	pub values: Matrix,
	/// U32 source row for each packed slot, shaped `[T]`.
	pub row_map: Matrix,
	/// U32 selected-row count, shaped `[1]`.
	pub count: Matrix,
	/// U32 indirect-dispatch extents `[(count * D + 255) / 256, 1, 1]`.
	pub dispatch_args: Matrix,
}

/// Compare every FP32 element with one scalar and return an FP32 zero/one mask.
///
/// Equality follows the device's ordinary IEEE comparison: NaN never compares
/// equal, while positive and negative zero compare equal. The result is
/// intentionally detached because a discrete mask has no admitted adjoint.
///
/// # Errors
///
/// Returns an error when `input` is not FP32, its element count exceeds the
/// shader ABI, allocation fails, or runtime recording fails.
pub fn equal(input: &Matrix, value: f32) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::EQUAL;
	let operation = CONTRACT.name();
	if input.dtype() != DType::F32 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires an F32 input"
		)));
	}
	let element_count = u32::try_from(input.element_count())
		.map_err(|_| Error::invalid_argument(format!("{operation} element count exceeds u32")))?;
	let output = Matrix::allocate(
		input.runtime(),
		input.shape().to_vec(),
		input.element_count(),
		DType::F32,
	)?;
	if element_count != 0 {
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::write(output.storage()),
		];
		let push_constants = [PushConstant::U32(element_count), PushConstant::F32(value)];
		let inputs = [input];
		let outputs = [&output];
		let attributes = [OpAttribute::Float {
			name: "value".into(),
			value: f64::from(value),
		}];
		input.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixEqualF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixEqualF32.linear_workgroups(element_count),
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	Ok(output)
}

/// Apply the additive causal mask to the final two score dimensions.
///
/// Every `[.., Tq, Tk]` plane keeps positions `k <= q` and writes `-1e9` above
/// the diagonal, matching OA C++ `FnMatrix::causalMask`. Inputs require at
/// least two axes; earlier axes are treated as a flattened batch.
///
/// # Errors
///
/// Returns an error when `input` is not FP32, has fewer than two axes or an
/// empty extent, its element count exceeds the shader ABI, allocation fails,
/// or runtime recording fails.
pub fn causal_mask(input: &Matrix) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::CAUSAL_MASK;
	let operation = CONTRACT.name();
	let (tq, tk) = causal_mask_axes(input, operation)?;
	let element_count = u32::try_from(input.element_count())
		.map_err(|_| Error::invalid_argument(format!("{operation} element count exceeds u32")))?;
	let output = Matrix::allocate(
		input.runtime(),
		input.shape().to_vec(),
		input.element_count(),
		DType::F32,
	)?;
	let buffers = [
		BufferBinding::read(input.storage()),
		BufferBinding::write(output.storage()),
	];
	let push_constants = [
		PushConstant::U32(element_count),
		PushConstant::U32(tq),
		PushConstant::U32(tk),
	];
	let inputs = [input];
	let outputs = [&output];
	input.runtime().record_semantic(
		ComputeDispatch {
			kernel: KernelId::MatrixCausalMaskF32,
			buffers: &buffers,
			push_constants: &push_constants,
			workgroups: KernelId::MatrixCausalMaskF32.linear_workgroups(element_count),
			indirect: None,
		},
		SemanticDispatch {
			contract: CONTRACT,
			inputs: &inputs,
			outputs: &outputs,
			attributes: &[],
		},
	)?;
	autograd::record_causal_mask(input, &output)?;
	Ok(output)
}

/// Zero the causal-mask adjoint above the diagonal of the final two axes.
///
/// This numerical provider performs Matrix/device operations only; it does not
/// inspect or mutate a gradient tape.
///
/// # Errors
///
/// Returns an error under the same contract as [`causal_mask`].
pub(crate) fn causal_mask_backward(output_gradient: &Matrix) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::CAUSAL_MASK_BACKWARD;
	let operation = CONTRACT.name();
	let (tq, tk) = causal_mask_axes(output_gradient, operation)?;
	let element_count = u32::try_from(output_gradient.element_count())
		.map_err(|_| Error::invalid_argument(format!("{operation} element count exceeds u32")))?;
	let input_gradient = Matrix::allocate(
		output_gradient.runtime(),
		output_gradient.shape().to_vec(),
		output_gradient.element_count(),
		DType::F32,
	)?;
	let buffers = [
		BufferBinding::read(output_gradient.storage()),
		BufferBinding::write(input_gradient.storage()),
	];
	let push_constants = [
		PushConstant::U32(element_count),
		PushConstant::U32(tq),
		PushConstant::U32(tk),
	];
	let inputs = [output_gradient];
	let outputs = [&input_gradient];
	output_gradient.runtime().record_semantic(
		ComputeDispatch {
			kernel: KernelId::MatrixCausalMaskBackwardF32,
			buffers: &buffers,
			push_constants: &push_constants,
			workgroups: KernelId::MatrixCausalMaskBackwardF32.linear_workgroups(element_count),
			indirect: None,
		},
		SemanticDispatch {
			contract: CONTRACT,
			inputs: &inputs,
			outputs: &outputs,
			attributes: &[],
		},
	)?;
	Ok(input_gradient)
}

/// Compare every FP32 element with one scalar and return an FP32 zero/one mask
/// for `input >= value`.
///
/// Ordering follows the device's ordinary IEEE comparison: NaN always produces
/// zero. The result is intentionally detached because a discrete mask has no
/// admitted adjoint.
///
/// # Errors
///
/// Returns an error under the same contract as [`equal`].
pub fn greater_equal(input: &Matrix, value: f32) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::GREATER_EQUAL;
	let operation = CONTRACT.name();
	if input.dtype() != DType::F32 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires an F32 input"
		)));
	}
	let element_count = u32::try_from(input.element_count())
		.map_err(|_| Error::invalid_argument(format!("{operation} element count exceeds u32")))?;
	let output = Matrix::allocate(
		input.runtime(),
		input.shape().to_vec(),
		input.element_count(),
		DType::F32,
	)?;
	if element_count != 0 {
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::write(output.storage()),
		];
		let push_constants = [PushConstant::U32(element_count), PushConstant::F32(value)];
		let inputs = [input];
		let outputs = [&output];
		let attributes = [OpAttribute::Float {
			name: "value".into(),
			value: f64::from(value),
		}];
		input.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixGreaterEqualF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixGreaterEqualF32.linear_workgroups(element_count),
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	Ok(output)
}

/// Convert an FP32 matrix to I32, truncating each element toward zero.
///
/// The result is intentionally detached because a discrete cast has no
/// admitted adjoint.
///
/// # Errors
///
/// Returns an error when `input` is not FP32, its element count exceeds the
/// shader ABI, allocation fails, or runtime recording fails.
pub fn cast_f32_i32(input: &Matrix) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::CAST_F32_I32;
	let operation = CONTRACT.name();
	if input.dtype() != DType::F32 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires an F32 input"
		)));
	}
	let element_count = u32::try_from(input.element_count())
		.map_err(|_| Error::invalid_argument(format!("{operation} element count exceeds u32")))?;
	let output = Matrix::allocate(
		input.runtime(),
		input.shape().to_vec(),
		input.element_count(),
		DType::I32,
	)?;
	if element_count != 0 {
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::write(output.storage()),
		];
		let push_constants = [PushConstant::U32(element_count)];
		let inputs = [input];
		let outputs = [&output];
		input.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixCastF32I32F32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixCastF32I32F32.linear_workgroups(element_count),
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &[],
			},
		)?;
	}
	Ok(output)
}

/// Convert an I32 or U32 matrix to FP32.
///
/// The result is intentionally detached because a discrete cast has no
/// admitted adjoint.
///
/// # Errors
///
/// Returns an error when `input` is not I32 or U32, its element count exceeds
/// the shader ABI, allocation fails, or runtime recording fails.
pub fn cast_i32_f32(input: &Matrix) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::CAST_I32_F32;
	let operation = CONTRACT.name();
	if !matches!(input.dtype(), DType::I32 | DType::U32) {
		return Err(Error::invalid_argument(format!(
			"{operation} requires an I32 or U32 input"
		)));
	}
	let element_count = u32::try_from(input.element_count())
		.map_err(|_| Error::invalid_argument(format!("{operation} element count exceeds u32")))?;
	let output = Matrix::allocate(
		input.runtime(),
		input.shape().to_vec(),
		input.element_count(),
		DType::F32,
	)?;
	if element_count != 0 {
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::write(output.storage()),
		];
		let source_dtype = if input.dtype() == DType::I32 { 0 } else { 1 };
		let push_constants = [
			PushConstant::U32(element_count),
			PushConstant::U32(source_dtype),
		];
		let inputs = [input];
		let outputs = [&output];
		input.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixCastI32F32F32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixCastI32F32F32.linear_workgroups(element_count),
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &[],
			},
		)?;
	}
	Ok(output)
}

fn causal_mask_axes(input: &Matrix, operation: &'static str) -> Result<(u32, u32)> {
	if input.dtype() != DType::F32 || input.shape().len() < 2 || input.element_count() == 0 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a nonempty FP32 matrix with at least two axes"
		)));
	}
	let tq = as_u32(
		input.shape()[input.shape().len() - 2],
		operation,
		"query extent",
	)?;
	let tk = as_u32(
		input.shape()[input.shape().len() - 1],
		operation,
		"key extent",
	)?;
	Ok((tq, tk))
}

/// Return the largest `k` FP32 values and their I32 indices on the last axis.
///
/// Rank-one and rank-two inputs are admitted. `dim` may be `-1` or the exact
/// last-axis index. Values are sorted descending; ties select lower indices.
/// `k` is clamped to the last-axis extent, matching OA C++.
///
/// # Errors
///
/// Returns an error for an unsupported rank, dtype, axis, negative `k`, a
/// request above the admitted 1024-entry GPU limit, an empty last axis, size
/// overflow, allocation failure, or runtime recording failure.
pub fn top_k(input: &Matrix, k: i32, dim: i32) -> Result<TopKResult> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::TOP_K;
	let operation = CONTRACT.name();
	if input.dtype() != DType::F32 || !(1..=2).contains(&input.shape().len()) {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a rank-one or rank-two F32 matrix"
		)));
	}
	let last_dim = i32::try_from(input.shape().len() - 1)
		.map_err(|_| Error::invalid_argument(format!("{operation} rank exceeds i32")))?;
	if dim != -1 && dim != last_dim {
		return Err(Error::invalid_argument(format!(
			"{operation} supports only the last axis; found dim {dim}"
		)));
	}
	let requested = usize::try_from(k)
		.map_err(|_| Error::invalid_argument(format!("{operation} k must be nonnegative")))?;
	let row_width = *input.shape().last().expect("validated nonempty rank");
	if row_width == 0 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a nonempty last axis"
		)));
	}
	let selected = requested.min(row_width);
	if selected > TOP_K_LIMIT {
		return Err(Error::invalid_argument(format!(
			"{operation} supports at most {TOP_K_LIMIT} selected values"
		)));
	}
	let rows = if input.shape().len() == 1 {
		1
	} else {
		input.shape()[0]
	};
	let output_count = rows
		.checked_mul(selected)
		.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))?;
	let mut output_shape = input.shape().to_vec();
	*output_shape.last_mut().expect("validated nonempty rank") = selected;
	let values = Matrix::allocate(
		input.runtime(),
		output_shape.clone(),
		output_count,
		DType::F32,
	)?;
	let indices = Matrix::allocate(input.runtime(), output_shape, output_count, DType::I32)?;
	if selected != 0 && rows != 0 {
		let rows = as_u32(rows, operation, "row count")?;
		let row_width = as_u32(row_width, operation, "last-axis extent")?;
		let selected = as_u32(selected, operation, "k")?;
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::write(values.storage()),
			BufferBinding::write(indices.storage()),
		];
		let push_constants = [
			PushConstant::U32(rows),
			PushConstant::U32(row_width),
			PushConstant::U32(selected),
		];
		let inputs = [input];
		let outputs = [&values, &indices];
		let attributes = [
			OpAttribute::SignedInteger {
				name: "k".into(),
				value: i64::from(k),
			},
			OpAttribute::SignedInteger {
				name: "dim".into(),
				value: i64::from(dim),
			},
		];
		input.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixTopKF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: [rows, 1, 1],
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	Ok(TopKResult { values, indices })
}

/// Expand I32 `[T, K]` expert indices into an exact FP32 `[T, E]` mask.
///
/// # Errors
///
/// Returns an error unless the input is nonempty rank-two I32, `num_experts`
/// is positive, all sizes fit the shader ABI, or runtime recording fails.
pub fn top_k_mask(indices: &Matrix, num_experts: usize) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::TOP_K_MASK;
	let operation = CONTRACT.name();
	let [tokens, routes_per_token] = indices.shape() else {
		return Err(Error::invalid_argument(format!(
			"{operation} requires rank-two I32 indices"
		)));
	};
	if indices.dtype() != DType::I32 || *tokens == 0 || *routes_per_token == 0 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires nonempty rank-two I32 indices"
		)));
	}
	if num_experts == 0 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires at least one expert"
		)));
	}
	let output_count = tokens
		.checked_mul(num_experts)
		.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))?;
	let tokens_u32 = as_u32(*tokens, operation, "token count")?;
	let experts_u32 = as_u32(num_experts, operation, "expert count")?;
	let routes_u32 = as_u32(*routes_per_token, operation, "routes per token")?;
	let output_count_u32 = as_u32(output_count, operation, "output element count")?;
	let output = Matrix::allocate(
		indices.runtime(),
		vec![*tokens, num_experts],
		output_count,
		DType::F32,
	)?;
	let buffers = [
		BufferBinding::read(indices.storage()),
		BufferBinding::write(output.storage()),
	];
	let push_constants = [
		PushConstant::U32(tokens_u32),
		PushConstant::U32(experts_u32),
		PushConstant::U32(routes_u32),
	];
	let inputs = [indices];
	let outputs = [&output];
	let attributes = [OpAttribute::SignedInteger {
		name: "numExperts".into(),
		value: i64::try_from(num_experts)
			.map_err(|_| Error::invalid_argument(format!("{operation} expert count exceeds i64")))?,
	}];
	indices.runtime().record_semantic(
		ComputeDispatch {
			kernel: KernelId::MatrixTopKMaskF32,
			buffers: &buffers,
			push_constants: &push_constants,
			workgroups: KernelId::MatrixTopKMaskF32.linear_workgroups(output_count_u32),
			indirect: None,
		},
		SemanticDispatch {
			contract: CONTRACT,
			inputs: &inputs,
			outputs: &outputs,
			attributes: &attributes,
		},
	)?;
	Ok(output)
}

/// Build a stable dropless expert-major plan from I32 `[T, K]` indices.
///
/// Within every expert, routes preserve their original token-major order. The
/// operation accepts at most 256 experts, matching the shader's shared state.
///
/// # Errors
///
/// Returns an error unless indices are nonempty rank-two I32, the expert count
/// is in `1..=256`, sizes fit the admitted ABI, allocation succeeds, or runtime
/// recording succeeds.
pub fn moe_expert_plan(indices: &Matrix, num_experts: usize) -> Result<MoeExpertPlan> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::MOE_EXPERT_PLAN;
	let operation = CONTRACT.name();
	let [tokens, routes_per_token] = indices.shape() else {
		return Err(Error::invalid_argument(format!(
			"{operation} requires rank-two I32 indices"
		)));
	};
	if indices.dtype() != DType::I32 || *tokens == 0 || *routes_per_token == 0 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires nonempty rank-two I32 indices"
		)));
	}
	if !(1..=EXPERT_LIMIT).contains(&num_experts) {
		return Err(Error::invalid_argument(format!(
			"{operation} expert count must be in 1..={EXPERT_LIMIT}"
		)));
	}
	let route_count = tokens
		.checked_mul(*routes_per_token)
		.ok_or_else(|| Error::invalid_argument(format!("{operation} route count overflows usize")))?;
	let offsets_count = num_experts
		.checked_add(1)
		.ok_or_else(|| Error::invalid_argument(format!("{operation} offset count overflows usize")))?;
	let tokens_u32 = as_u32(*tokens, operation, "token count")?;
	let routes_per_token_u32 = as_u32(*routes_per_token, operation, "routes per token")?;
	let experts_u32 = as_u32(num_experts, operation, "expert count")?;
	let route_count_u32 = as_u32(route_count, operation, "route count")?;
	let runtime = indices.runtime();
	let counts = Matrix::allocate(runtime, vec![num_experts], num_experts, DType::U32)?;
	let offsets = Matrix::allocate(runtime, vec![offsets_count], offsets_count, DType::U32)?;
	let packed_token = Matrix::allocate(runtime, vec![route_count], route_count, DType::U32)?;
	let packed_expert = Matrix::allocate(runtime, vec![route_count], route_count, DType::U32)?;
	let packed_slot = Matrix::allocate(runtime, vec![route_count], route_count, DType::U32)?;
	let inverse = Matrix::allocate(runtime, vec![route_count], route_count, DType::U32)?;
	let buffers = [
		BufferBinding::read(indices.storage()),
		BufferBinding::write(counts.storage()),
		BufferBinding::write(offsets.storage()),
		BufferBinding::write(packed_token.storage()),
		BufferBinding::write(packed_expert.storage()),
		BufferBinding::write(packed_slot.storage()),
		BufferBinding::write(inverse.storage()),
	];
	let push_constants = [
		PushConstant::U32(tokens_u32),
		PushConstant::U32(routes_per_token_u32),
		PushConstant::U32(experts_u32),
		PushConstant::U32(route_count_u32),
	];
	let inputs = [indices];
	let outputs = [
		&counts,
		&offsets,
		&packed_token,
		&packed_expert,
		&packed_slot,
		&inverse,
	];
	let attributes = [OpAttribute::SignedInteger {
		name: "numExperts".into(),
		value: i64::try_from(num_experts).expect("expert limit fits i64"),
	}];
	runtime.record_semantic(
		ComputeDispatch {
			kernel: KernelId::MatrixMoeExpertPlanU32,
			buffers: &buffers,
			push_constants: &push_constants,
			workgroups: [1, 1, 1],
			indirect: None,
		},
		SemanticDispatch {
			contract: CONTRACT,
			inputs: &inputs,
			outputs: &outputs,
			attributes: &attributes,
		},
	)?;
	Ok(MoeExpertPlan {
		counts,
		offsets,
		packed_token,
		packed_expert,
		packed_slot,
		inverse,
	})
}

/// Update an FP32 expert-routing bias from a dense FP32 selection mask.
///
/// `selection_mask` is `[T, E]`; `bias` may be `[E]` or `[1, E]`. Each expert
/// receives `-gamma`, `+gamma`, or no update when its observed route count is
/// above, below, or equal to the balanced target `T * K / E`. The update stays
/// device-resident and mutates `bias` through its existing value identity.
///
/// # Errors
///
/// Returns an error unless both matrices are FP32 on the same runtime, the mask
/// and bias shapes agree, `experts_per_token` is in `1..=E`, `gamma` is finite
/// and positive, dimensions fit the shader ABI, or runtime recording fails.
pub fn moe_routing_bias_update(
	selection_mask: &Matrix,
	bias: &Matrix,
	experts_per_token: usize,
	gamma: f32,
) -> Result<()> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::MOE_ROUTING_BIAS_UPDATE;
	let operation = CONTRACT.name();
	let [tokens, experts] = selection_mask.shape() else {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a rank-two selection mask"
		)));
	};
	if selection_mask.dtype() != DType::F32 || bias.dtype() != DType::F32 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires an F32 selection mask and bias"
		)));
	}
	if *tokens == 0 || *experts == 0 || bias.num_elements() != *experts {
		return Err(Error::invalid_argument(format!(
			"{operation} requires nonempty [T, E] mask and E-element bias"
		)));
	}
	if !matches!(bias.shape(), [bias_experts] if bias_experts == experts)
		&& !matches!(bias.shape(), [one, bias_experts] if *one == 1 && bias_experts == experts)
	{
		return Err(Error::invalid_argument(format!(
			"{operation} bias must have shape [E] or [1, E]"
		)));
	}
	if !(1..=*experts).contains(&experts_per_token) {
		return Err(Error::invalid_argument(format!(
			"{operation} experts_per_token must be in 1..=E"
		)));
	}
	if !gamma.is_finite() || gamma <= 0.0 {
		return Err(Error::invalid_argument(format!(
			"{operation} gamma must be finite and positive"
		)));
	}
	let runtime = selection_mask.runtime();
	if !runtime.same_as(bias.runtime()) {
		return Err(Error::invalid_argument(format!(
			"{operation} inputs must belong to the same runtime"
		)));
	}
	let tokens_u32 = as_u32(*tokens, operation, "token count")?;
	let experts_u32 = as_u32(*experts, operation, "expert count")?;
	let experts_per_token_u32 = as_u32(experts_per_token, operation, "experts per token")?;
	let buffers = [
		BufferBinding::read(selection_mask.storage()),
		BufferBinding::read_write(bias.storage()),
	];
	let push_constants = [
		PushConstant::U32(tokens_u32),
		PushConstant::U32(experts_u32),
		PushConstant::U32(experts_per_token_u32),
		PushConstant::F32(gamma),
	];
	let inputs = [selection_mask, bias];
	let outputs = [bias];
	let attributes = [
		OpAttribute::SignedInteger {
			name: "experts_per_token".into(),
			value: i64::try_from(experts_per_token).map_err(|_| {
				Error::invalid_argument(format!("{operation} experts_per_token exceeds i64"))
			})?,
		},
		OpAttribute::Float {
			name: "gamma".into(),
			value: f64::from(gamma),
		},
	];
	runtime.record_semantic(
		ComputeDispatch {
			kernel: KernelId::MatrixMoeRoutingBiasUpdateF32,
			buffers: &buffers,
			push_constants: &push_constants,
			workgroups: KernelId::MatrixMoeRoutingBiasUpdateF32.linear_workgroups(experts_u32),
			indirect: None,
		},
		SemanticDispatch {
			contract: CONTRACT,
			inputs: &inputs,
			outputs: &outputs,
			attributes: &attributes,
		},
	)
}

/// Repeat every FP32 element along one matrix axis.
///
/// This is the direct Rust spelling of OA C++ `FnMatrix::repeatInterleave`.
/// Rank-one through rank-four matrices are currently admitted.
///
/// # Errors
///
/// Returns an error for an unsupported rank or dtype, non-positive repeat
/// count, invalid axis, shape/ABI overflow, allocation failure, or recording
/// failure.
pub fn repeat_interleave(input: &Matrix, repeats: usize, dim: i32) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::REPEAT_INTERLEAVE;
	let operation = CONTRACT.name();
	let rank = input.shape().len();
	if input.dtype() != DType::F32 || !(1..=4).contains(&rank) {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a rank-one through rank-four F32 matrix"
		)));
	}
	if repeats == 0 {
		return Err(Error::invalid_argument(format!(
			"{operation} repeats must be positive"
		)));
	}
	let repeats_u32 = as_u32(repeats, operation, "repeat count")?;
	let dim = usize::try_from(dim)
		.map_err(|_| Error::invalid_argument(format!("{operation} dim must be nonnegative")))?;
	if dim >= rank {
		return Err(Error::invalid_argument(format!(
			"{operation} dim {dim} is outside rank {rank}"
		)));
	}
	let mut output_shape = input.shape().to_vec();
	output_shape[dim] = output_shape[dim]
		.checked_mul(repeats)
		.ok_or_else(|| Error::invalid_argument(format!("{operation} shape overflows usize")))?;
	let output_count = output_shape.iter().try_fold(1_usize, |count, extent| {
		count
			.checked_mul(*extent)
			.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))
	})?;
	let count = as_u32(output_count, operation, "output element count")?;
	let output = Matrix::allocate(input.runtime(), output_shape, output_count, DType::F32)?;
	if count != 0 {
		let input_dims = shape_u32(input.shape(), operation)?;
		let input_strides = row_major_strides_u32(input.shape(), operation)?;
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::write(output.storage()),
		];
		let mut push_constants = vec![
			PushConstant::U32(count),
			PushConstant::U32(repeats_u32),
			PushConstant::U32(dim as u32),
			PushConstant::U32(rank as u32),
		];
		push_constants.extend(input_dims.map(PushConstant::U32));
		push_constants.extend(input_strides.map(PushConstant::U32));
		let inputs = [input];
		let outputs = [&output];
		let attributes = [
			OpAttribute::SignedInteger {
				name: "repeats".into(),
				value: i64::from(repeats_u32),
			},
			OpAttribute::SignedInteger {
				name: "dim".into(),
				value: dim as i64,
			},
		];
		input.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixRepeatInterleaveF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixRepeatInterleaveF32.linear_workgroups(count),
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	autograd::record_repeat_interleave(input, &output, repeats, dim)?;
	Ok(output)
}

pub(crate) fn repeat_interleave_backward(
	input_shape: &[usize],
	repeats: usize,
	dim: usize,
	output_gradient: &Matrix,
) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::REPEAT_INTERLEAVE_BACKWARD;
	let operation = CONTRACT.name();
	let rank = input_shape.len();
	if output_gradient.dtype() != DType::F32
		|| !(1..=4).contains(&rank)
		|| repeats == 0
		|| dim >= rank
	{
		return Err(Error::invalid_argument(format!(
			"{operation} received invalid saved repeat geometry"
		)));
	}
	let repeats_u32 = as_u32(repeats, operation, "repeat count")?;
	let mut expanded_shape = input_shape.to_vec();
	expanded_shape[dim] = expanded_shape[dim]
		.checked_mul(repeats)
		.ok_or_else(|| Error::invalid_argument(format!("{operation} shape overflows usize")))?;
	if output_gradient.shape() != expanded_shape {
		return Err(Error::invalid_argument(format!(
			"{operation} output gradient shape does not match the saved repeat"
		)));
	}
	let input_count = input_shape.iter().try_fold(1_usize, |count, extent| {
		count
			.checked_mul(*extent)
			.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))
	})?;
	let count = as_u32(input_count, operation, "input element count")?;
	let output = Matrix::allocate(
		output_gradient.runtime(),
		input_shape.to_vec(),
		input_count,
		DType::F32,
	)?;
	if count != 0 {
		let input_dims = shape_u32(input_shape, operation)?;
		let output_strides = row_major_strides_u32(&expanded_shape, operation)?;
		let buffers = [
			BufferBinding::read(output_gradient.storage()),
			BufferBinding::write(output.storage()),
		];
		let mut push_constants = vec![
			PushConstant::U32(count),
			PushConstant::U32(repeats_u32),
			PushConstant::U32(dim as u32),
			PushConstant::U32(rank as u32),
		];
		push_constants.extend(input_dims.map(PushConstant::U32));
		push_constants.extend(output_strides.map(PushConstant::U32));
		let inputs = [output_gradient];
		let outputs = [&output];
		let attributes = [
			OpAttribute::Shape {
				name: "input_shape".into(),
				value: input_shape.to_vec(),
			},
			OpAttribute::SignedInteger {
				name: "repeats".into(),
				value: i64::from(repeats_u32),
			},
			OpAttribute::SignedInteger {
				name: "dim".into(),
				value: dim as i64,
			},
		];
		output_gradient.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixRepeatInterleaveBackwardF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixRepeatInterleaveBackwardF32.linear_workgroups(count),
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	Ok(output)
}

/// Gather I32-selected elements from every row's final axis.
///
/// `input` is FP32 `[R, C]` and `indices` is I32 `[R, K]`; the result is FP32
/// `[R, K]`. Out-of-range indices produce zero, matching OA C++. Repeated
/// indices accumulate deterministically in the reverse pass.
///
/// # Errors
///
/// Returns an error unless both inputs are rank two on the same runtime, row
/// counts agree, dtypes match the contract, the input width is positive, sizes
/// fit the shader ABI, allocation fails, or runtime recording fails.
pub fn gather_last_dim(input: &Matrix, indices: &Matrix) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::GATHER_LAST_DIM;
	let operation = CONTRACT.name();
	let [rows, input_width] = input.shape() else {
		return Err(Error::invalid_argument(format!(
			"{operation} requires rank-two F32 input"
		)));
	};
	let [index_rows, selected_width] = indices.shape() else {
		return Err(Error::invalid_argument(format!(
			"{operation} requires rank-two I32 indices"
		)));
	};
	if input.dtype() != DType::F32
		|| indices.dtype() != DType::I32
		|| rows != index_rows
		|| *input_width == 0
		|| !input.runtime().same_as(indices.runtime())
	{
		return Err(Error::invalid_argument(format!(
			"{operation} requires same-runtime F32 [R,C] and I32 [R,K] with C > 0"
		)));
	}
	let output_count = rows
		.checked_mul(*selected_width)
		.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))?;
	let rows_u32 = as_u32(*rows, operation, "row count")?;
	let input_width_u32 = as_u32(*input_width, operation, "input width")?;
	let selected_width_u32 = as_u32(*selected_width, operation, "selected width")?;
	let output_count_u32 = as_u32(output_count, operation, "output element count")?;
	let output = Matrix::allocate(
		input.runtime(),
		vec![*rows, *selected_width],
		output_count,
		DType::F32,
	)?;
	if output_count_u32 != 0 {
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::read(indices.storage()),
			BufferBinding::write(output.storage()),
		];
		let push_constants = [
			PushConstant::U32(rows_u32),
			PushConstant::U32(input_width_u32),
			PushConstant::U32(selected_width_u32),
		];
		let inputs = [input, indices];
		let outputs = [&output];
		input.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixGatherLastDimF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixGatherLastDimF32.linear_workgroups(output_count_u32),
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &[],
			},
		)?;
	}
	autograd::record_gather_last_dim(input, indices, &output, *input_width)?;
	Ok(output)
}

pub(crate) fn gather_last_dim_backward(
	output_gradient: &Matrix,
	indices: &Matrix,
	input_width: usize,
) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::GATHER_LAST_DIM_BACKWARD;
	let operation = CONTRACT.name();
	let [rows, selected_width] = output_gradient.shape() else {
		return Err(Error::invalid_argument(format!(
			"{operation} requires rank-two F32 output gradient"
		)));
	};
	if output_gradient.dtype() != DType::F32
		|| indices.dtype() != DType::I32
		|| indices.shape() != output_gradient.shape()
		|| input_width == 0
		|| !output_gradient.runtime().same_as(indices.runtime())
	{
		return Err(Error::invalid_argument(format!(
			"{operation} received invalid saved gather geometry"
		)));
	}
	let output_count = rows
		.checked_mul(input_width)
		.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))?;
	let rows_u32 = as_u32(*rows, operation, "row count")?;
	let input_width_u32 = as_u32(input_width, operation, "input width")?;
	let selected_width_u32 = as_u32(*selected_width, operation, "selected width")?;
	let output_count_u32 = as_u32(output_count, operation, "output element count")?;
	let output = Matrix::allocate(
		output_gradient.runtime(),
		vec![*rows, input_width],
		output_count,
		DType::F32,
	)?;
	if output_count_u32 != 0 {
		let buffers = [
			BufferBinding::read(output_gradient.storage()),
			BufferBinding::read(indices.storage()),
			BufferBinding::write(output.storage()),
		];
		let push_constants = [
			PushConstant::U32(rows_u32),
			PushConstant::U32(input_width_u32),
			PushConstant::U32(selected_width_u32),
		];
		let inputs = [output_gradient, indices];
		let outputs = [&output];
		let attributes = [OpAttribute::SignedInteger {
			name: "input_width".into(),
			value: i64::from(input_width_u32),
		}];
		output_gradient.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixGatherLastDimBackwardF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixGatherLastDimBackwardF32.linear_workgroups(output_count_u32),
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	Ok(output)
}

/// Concatenate one or more same-dtype matrices along one axis.
///
/// This is the direct Rust spelling of OA C++ `FnMatrix::concat`. One semantic
/// operation lowers to one copy-region dispatch per nonempty input.
///
/// # Errors
///
/// Returns an error when there are no inputs, rank is outside one through four,
/// dtype, runtime, rank, or non-concatenated extents differ, the axis is invalid,
/// shape or shader-ABI arithmetic overflows, allocation fails, or recording
/// fails.
pub fn concat(inputs: &[Matrix], dim: i32) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::CONCAT;
	let operation = CONTRACT.name();
	let Some(first) = inputs.first() else {
		return Err(Error::invalid_argument(format!(
			"{operation} requires at least one input"
		)));
	};
	let rank = first.shape().len();
	if !(1..=4).contains(&rank) || !matches!(first.dtype().size_bytes(), 1 | 4) {
		return Err(Error::invalid_argument(format!(
			"{operation} requires rank-one through rank-four inputs of one- or four-byte dtypes"
		)));
	}
	let dim = usize::try_from(dim)
		.map_err(|_| Error::invalid_argument(format!("{operation} dim must be nonnegative")))?;
	if dim >= rank {
		return Err(Error::invalid_argument(format!(
			"{operation} dim {dim} is outside rank {rank}"
		)));
	}
	let runtime = first.runtime();
	let mut total_extent = 0_usize;
	let mut sizes = Vec::with_capacity(inputs.len());
	for input in inputs {
		if input.dtype() != first.dtype()
			|| input.shape().len() != rank
			|| !runtime.same_as(input.runtime())
			|| input
				.shape()
				.iter()
				.zip(first.shape())
				.enumerate()
				.any(|(axis, (actual, expected))| axis != dim && actual != expected)
		{
			return Err(Error::invalid_argument(format!(
				"{operation} requires same-runtime, same-dtype inputs with matching non-concatenated extents"
			)));
		}
		let extent = input.shape()[dim];
		total_extent = total_extent
			.checked_add(extent)
			.ok_or_else(|| Error::invalid_argument(format!("{operation} shape overflows usize")))?;
		sizes.push(extent);
	}
	let mut output_shape = first.shape().to_vec();
	output_shape[dim] = total_extent;
	let output_count = output_shape.iter().try_fold(1_usize, |count, extent| {
		count
			.checked_mul(*extent)
			.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))
	})?;
	as_u32(output_count, operation, "output element count")?;
	i64::try_from(total_extent)
		.map_err(|_| Error::invalid_argument(format!("{operation} axis extent exceeds i64")))?;
	let output = Matrix::allocate_output(runtime, output_shape.clone(), output_count, first.dtype())?;

	let mut bindings = Vec::with_capacity(inputs.len());
	let mut payloads = Vec::with_capacity(inputs.len());
	let mut workgroups = Vec::with_capacity(inputs.len());
	let mut destination_start = 0_usize;
	for input in inputs {
		let count = as_u32(input.num_elements(), operation, "input element count")?;
		if count != 0 {
			bindings.push([
				BufferBinding::read(input.storage()),
				BufferBinding::write(output.storage()),
			]);
			let mut payload = region_push_constants(
				count,
				rank,
				dim,
				0,
				destination_start,
				input.shape(),
				&output_shape,
				input.shape(),
				operation,
			)?;
			payload.insert(5, PushConstant::U32(first.dtype().size_bytes() as u32));
			payloads.push(payload);
			workgroups.push(KernelId::MatrixConcatF32.linear_workgroups(count));
		}
		destination_start = destination_start
			.checked_add(input.shape()[dim])
			.ok_or_else(|| Error::internal("validated Concat extent overflowed"))?;
	}
	if !bindings.is_empty() {
		let dispatches = bindings
			.iter()
			.zip(&payloads)
			.zip(&workgroups)
			.map(|((buffers, push_constants), workgroups)| ComputeDispatch {
				kernel: KernelId::MatrixConcatF32,
				buffers,
				push_constants,
				workgroups: *workgroups,
				indirect: None,
			})
			.collect::<Vec<_>>();
		let semantic_inputs = inputs.iter().collect::<Vec<_>>();
		let semantic_outputs = [&output];
		let attributes = [OpAttribute::SignedInteger {
			name: "dim".into(),
			value: dim as i64,
		}];
		let semantic = SemanticDispatch {
			contract: CONTRACT,
			inputs: &semantic_inputs,
			outputs: &semantic_outputs,
			attributes: &attributes,
		};
		if dispatches.len() == 1 {
			runtime.record_semantic(
				dispatches.into_iter().next().expect("one dispatch"),
				semantic,
			)?;
		} else {
			runtime.record_split_semantic(&dispatches, semantic)?;
		}
	}
	if first.dtype() == DType::F32 {
		autograd::record_concat(inputs, &output, dim, sizes)?;
	}
	Ok(output)
}

/// Materialize a swap of the last two axes of a rank-two or rank-three Matrix.
///
/// `dim0` and `dim1` accept positive or negative axes, but the current donor
/// contract only admits the final two axes in either order. The result owns new
/// storage and preserves the input dtype and batch order.
///
/// # Errors
///
/// Returns an error unless the input is rank-two or rank-three F32, the axes
/// select the distinct final two dimensions, all geometry fits the shader ABI,
/// allocation succeeds, and runtime recording succeeds.
pub fn transpose(input: &Matrix, dim0: i32, dim1: i32) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::TRANSPOSE;
	let operation = CONTRACT.name();
	let rank = input.shape().len();
	if input.dtype() != DType::F32 || !(2..=3).contains(&rank) {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a rank-two or rank-three F32 matrix"
		)));
	}
	let resolve = |dim: i32| -> Result<usize> {
		let rank_i32 = i32::try_from(rank)
			.map_err(|_| Error::invalid_argument(format!("{operation} rank exceeds i32")))?;
		let resolved = if dim < 0 {
			dim.checked_add(rank_i32).ok_or_else(|| {
				Error::invalid_argument(format!("{operation} axis normalization overflows i32"))
			})?
		} else {
			dim
		};
		usize::try_from(resolved)
			.ok()
			.filter(|axis| *axis < rank)
			.ok_or_else(|| {
				Error::invalid_argument(format!("{operation} axis {dim} is outside rank {rank}"))
			})
	};
	let dim0 = resolve(dim0)?;
	let dim1 = resolve(dim1)?;
	let final_axes = [rank - 2, rank - 1];
	if dim0 == dim1 || !final_axes.contains(&dim0) || !final_axes.contains(&dim1) {
		return Err(Error::invalid_argument(format!(
			"{operation} supports only a swap of the final two axes"
		)));
	}

	let rows = input.shape()[rank - 2];
	let columns = input.shape()[rank - 1];
	let batch_size = if rank == 3 { input.shape()[0] } else { 1 };
	let mut output_shape = input.shape().to_vec();
	output_shape.swap(rank - 2, rank - 1);
	let output = Matrix::allocate(
		input.runtime(),
		output_shape,
		input.element_count(),
		DType::F32,
	)?;
	if batch_size != 0 && rows != 0 && columns != 0 {
		let batch_size = as_u32(batch_size, operation, "batch size")?;
		let rows = as_u32(rows, operation, "row count")?;
		let columns = as_u32(columns, operation, "column count")?;
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::write(output.storage()),
		];
		let push_constants = [
			PushConstant::U32(batch_size),
			PushConstant::U32(rows),
			PushConstant::U32(columns),
		];
		let inputs = [input];
		let outputs = [&output];
		let attributes = [
			OpAttribute::SignedInteger {
				name: "dim0".into(),
				value: i64::try_from(dim0)
					.map_err(|_| Error::invalid_argument("transpose dim0 exceeds i64"))?,
			},
			OpAttribute::SignedInteger {
				name: "dim1".into(),
				value: i64::try_from(dim1)
					.map_err(|_| Error::invalid_argument("transpose dim1 exceeds i64"))?,
			},
		];
		input.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixTransposeF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: [columns.div_ceil(32), rows.div_ceil(32), batch_size],
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	autograd::record_transpose(input, &output, dim0, dim1)?;
	Ok(output)
}

/// Materialize a half-open interval along one matrix axis.
///
/// This is the direct Rust spelling of OA C++ `FnMatrix::slice`. The current
/// checkpoint admits rank-one through rank-four FP32 matrices.
///
/// # Errors
///
/// Returns an error when the rank, dtype, axis, range, shader ABI, allocation,
/// or runtime recording contract is invalid.
pub fn slice(input: &Matrix, dim: i32, start: i64, end: i64) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::SLICE;
	let operation = CONTRACT.name();
	let rank = input.shape().len();
	if input.dtype() != DType::F32 || !(1..=4).contains(&rank) {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a rank-one through rank-four F32 matrix"
		)));
	}
	let dim = usize::try_from(dim)
		.map_err(|_| Error::invalid_argument(format!("{operation} dim must be nonnegative")))?;
	if dim >= rank {
		return Err(Error::invalid_argument(format!(
			"{operation} dim {dim} is outside rank {rank}"
		)));
	}
	let start = usize::try_from(start)
		.map_err(|_| Error::invalid_argument(format!("{operation} start must be nonnegative")))?;
	let end = usize::try_from(end)
		.map_err(|_| Error::invalid_argument(format!("{operation} end must be nonnegative")))?;
	if start >= end || end > input.shape()[dim] {
		return Err(Error::invalid_argument(format!(
			"{operation} requires 0 <= start < end <= axis extent"
		)));
	}
	let mut output_shape = input.shape().to_vec();
	output_shape[dim] = end - start;
	let output_count = output_shape.iter().try_fold(1_usize, |count, extent| {
		count
			.checked_mul(*extent)
			.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))
	})?;
	let count = as_u32(output_count, operation, "output element count")?;
	let output = Matrix::allocate(
		input.runtime(),
		output_shape.clone(),
		output_count,
		DType::F32,
	)?;
	if count != 0 {
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::write(output.storage()),
		];
		let push_constants = region_push_constants(
			count,
			rank,
			dim,
			start,
			0,
			input.shape(),
			&output_shape,
			&output_shape,
			operation,
		)?;
		let inputs = [input];
		let outputs = [&output];
		let attributes = [
			OpAttribute::SignedInteger {
				name: "dim".into(),
				value: dim as i64,
			},
			OpAttribute::SignedInteger {
				name: "start".into(),
				value: start as i64,
			},
			OpAttribute::SignedInteger {
				name: "end".into(),
				value: end as i64,
			},
		];
		input.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixSliceF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixSliceF32.linear_workgroups(count),
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	autograd::record_slice(input, &output, dim, start, end)?;
	Ok(output)
}

pub(crate) fn slice_backward(
	input_shape: &[usize],
	dim: usize,
	start: usize,
	end: usize,
	output_gradient: &Matrix,
) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::SLICE_BACKWARD;
	let operation = CONTRACT.name();
	let rank = input_shape.len();
	if output_gradient.dtype() != DType::F32 || !(1..=4).contains(&rank) || dim >= rank {
		return Err(Error::invalid_argument(format!(
			"{operation} requires rank-one through rank-four F32 geometry"
		)));
	}
	if start >= end || end > input_shape[dim] {
		return Err(Error::invalid_argument(format!(
			"{operation} received an invalid saved slice range"
		)));
	}
	let mut slice_shape = input_shape.to_vec();
	slice_shape[dim] = end - start;
	if output_gradient.shape() != slice_shape {
		return Err(Error::invalid_argument(format!(
			"{operation} output gradient shape does not match the saved slice"
		)));
	}
	let output_count = input_shape.iter().try_fold(1_usize, |count, extent| {
		count
			.checked_mul(*extent)
			.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))
	})?;
	let copy_count = as_u32(
		output_gradient.num_elements(),
		operation,
		"copy element count",
	)?;
	let output = Matrix::allocate(
		output_gradient.runtime(),
		input_shape.to_vec(),
		output_count,
		DType::F32,
	)?;
	if copy_count != 0 {
		let buffers = [
			BufferBinding::read(output_gradient.storage()),
			// The donor region copy leaves the initialized padding untouched.
			BufferBinding::read_write(output.storage()),
		];
		let push_constants = region_push_constants(
			copy_count,
			rank,
			dim,
			0,
			start,
			output_gradient.shape(),
			input_shape,
			output_gradient.shape(),
			operation,
		)?;
		let inputs = [output_gradient];
		let outputs = [&output];
		let attributes = [
			OpAttribute::Shape {
				name: "input_shape".into(),
				value: input_shape.to_vec(),
			},
			OpAttribute::SignedInteger {
				name: "dim".into(),
				value: dim as i64,
			},
			OpAttribute::SignedInteger {
				name: "start".into(),
				value: start as i64,
			},
			OpAttribute::SignedInteger {
				name: "end".into(),
				value: end as i64,
			},
		];
		output_gradient.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixSliceBackwardF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixSliceBackwardF32.linear_workgroups(copy_count),
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	Ok(output)
}

/// Border contract for [`pad`].
///
/// Constant fills padded elements with `fill`; the remaining modes source
/// padded elements from the input border. The numeric discriminants are the
/// kernel push-constant mode values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PadMode {
	/// Fill padded elements with a constant value.
	#[default]
	Constant = 0,
	/// Clamp each padded coordinate to the nearest edge element.
	Replicate = 1,
	/// Mirror the border without repeating the edge element.
	Reflect = 2,
	/// Wrap padded coordinates around the axis extent.
	Circular = 3,
}

/// Pad a rank-one through rank-five FP32 matrix per dimension.
///
/// `pads` holds one `[before, after]` pair per axis in input order;
/// `output[i] = input[i] + before_i + after_i` per axis. `fill` applies only
/// to [`PadMode::Constant`]. Reflect mode requires each pad amount to be
/// smaller than the axis extent.
///
/// # Errors
///
/// Returns an error when the rank, dtype, pad arity, reflect bound, shader
/// ABI, allocation, or runtime recording contract is invalid.
pub fn pad(input: &Matrix, pads: &[usize], mode: PadMode, fill: f32) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::PAD;
	let operation = CONTRACT.name();
	let shape = input.shape();
	let rank = shape.len();
	if input.dtype() != DType::F32 || !(1..=5).contains(&rank) {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a rank-one through rank-five F32 matrix"
		)));
	}
	if pads.len() != 2 * rank {
		return Err(Error::invalid_argument(format!(
			"{operation} requires one [before, after] pad pair per axis"
		)));
	}
	let mut output_shape = shape.to_vec();
	for (axis, extent) in output_shape.iter_mut().enumerate() {
		let before = pads[2 * axis];
		let after = pads[2 * axis + 1];
		if mode == PadMode::Reflect && (before >= *extent || after >= *extent) {
			return Err(Error::invalid_argument(format!(
				"{operation} reflect pads must be smaller than the axis extent"
			)));
		}
		*extent = extent
			.checked_add(before)
			.and_then(|extent| extent.checked_add(after))
			.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))?;
	}
	let output_count = output_shape.iter().try_fold(1_usize, |count, extent| {
		count
			.checked_mul(*extent)
			.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))
	})?;
	let count = as_u32(output_count, operation, "output element count")?;
	let output = Matrix::allocate(
		input.runtime(),
		output_shape.clone(),
		output_count,
		DType::F32,
	)?;
	if count != 0 {
		let buffers = [
			BufferBinding::read(input.storage()),
			BufferBinding::write(output.storage()),
		];
		let push_constants = pad_push_constants(
			count,
			rank,
			mode,
			fill,
			&PadExtents {
				input: shape,
				output: &output_shape,
				pads,
			},
			true,
			operation,
		)?;
		let inputs = [input];
		let outputs = [&output];
		let attributes = [
			OpAttribute::Shape {
				name: "pads".into(),
				value: pads.to_vec(),
			},
			OpAttribute::UnsignedInteger {
				name: "mode".into(),
				value: mode as u64,
			},
			OpAttribute::Float {
				name: "fill".into(),
				value: fill as f64,
			},
		];
		input.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixPadF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixPadF32.linear_workgroups(count),
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	autograd::record_pad(input, &output, pads.to_vec(), mode as usize)?;
	Ok(output)
}

pub(crate) fn pad_backward(
	input_shape: &[usize],
	pads: &[usize],
	mode: usize,
	output_gradient: &Matrix,
) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::PAD_BACKWARD;
	let operation = CONTRACT.name();
	let rank = input_shape.len();
	if output_gradient.dtype() != DType::F32 || !(1..=5).contains(&rank) || pads.len() != 2 * rank {
		return Err(Error::invalid_argument(format!(
			"{operation} requires rank-one through rank-five F32 geometry"
		)));
	}
	let mut expected = input_shape.to_vec();
	for (axis, extent) in expected.iter_mut().enumerate() {
		*extent += pads[2 * axis] + pads[2 * axis + 1];
	}
	if output_gradient.shape() != expected {
		return Err(Error::invalid_argument(format!(
			"{operation} output gradient shape does not match the saved pad"
		)));
	}
	let output_count = input_shape.iter().try_fold(1_usize, |count, extent| {
		count
			.checked_mul(*extent)
			.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))
	})?;
	let count = as_u32(output_count, operation, "output element count")?;
	let output = Matrix::allocate(
		output_gradient.runtime(),
		input_shape.to_vec(),
		output_count,
		DType::F32,
	)?;
	if count != 0 {
		let pad_mode = match mode {
			1 => PadMode::Replicate,
			2 => PadMode::Reflect,
			3 => PadMode::Circular,
			_ => PadMode::Constant,
		};
		let buffers = [
			BufferBinding::read(output_gradient.storage()),
			BufferBinding::write(output.storage()),
		];
		let push_constants = pad_push_constants(
			count,
			rank,
			pad_mode,
			0.0,
			&PadExtents {
				input: input_shape,
				output: output_gradient.shape(),
				pads,
			},
			false,
			operation,
		)?;
		let inputs = [output_gradient];
		let outputs = [&output];
		let attributes = [
			OpAttribute::Shape {
				name: "input_shape".into(),
				value: input_shape.to_vec(),
			},
			OpAttribute::Shape {
				name: "pads".into(),
				value: pads.to_vec(),
			},
			OpAttribute::UnsignedInteger {
				name: "mode".into(),
				value: mode as u64,
			},
		];
		output_gradient.runtime().record_semantic(
			ComputeDispatch {
				kernel: KernelId::MatrixPadBackwardF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixPadBackwardF32.linear_workgroups(count),
				indirect: None,
			},
			SemanticDispatch {
				contract: CONTRACT,
				inputs: &inputs,
				outputs: &outputs,
				attributes: &attributes,
			},
		)?;
	}
	Ok(output)
}

/// Shapes shared by the pad kernel push layout.
struct PadExtents<'a> {
	input: &'a [usize],
	output: &'a [usize],
	pads: &'a [usize],
}

/// Pack the shared pad kernel push layout: count, rank, mode, optional fill
/// bits, five in/out extents, and five pad-before values. Resource indices
/// are prepended by runtime recording.
fn pad_push_constants(
	count: u32,
	rank: usize,
	mode: PadMode,
	fill: f32,
	extents: &PadExtents<'_>,
	forward: bool,
	operation: &'static str,
) -> Result<Vec<PushConstant>> {
	let mut push_constants = Vec::with_capacity(if forward { 19 } else { 18 });
	push_constants.push(PushConstant::U32(count));
	push_constants.push(PushConstant::U32(rank as u32));
	push_constants.push(PushConstant::U32(mode as u32));
	if forward {
		push_constants.push(PushConstant::U32(fill.to_bits()));
	}
	for shape in [extents.input, extents.output] {
		for axis in 0..5 {
			push_constants.push(PushConstant::U32(if axis < shape.len() {
				as_u32(shape[axis], operation, "pad extent")?
			} else {
				0
			}));
		}
	}
	for axis in 0..5 {
		push_constants.push(PushConstant::U32(if axis < rank {
			as_u32(extents.pads[2 * axis], operation, "pad before")?
		} else {
			0
		}));
	}
	Ok(push_constants)
}

/// Split `input` along `dim` into one device-resident matrix per `sizes` entry.
///
/// Every output owns an independent copy of its `[offset, offset + size)` slice
/// along `dim`, matching OA C++ `FnMatrix::split`. The family records as one
/// variadic semantic operation whose physical lowering is one slice dispatch
/// per output; each output also carries a `Slice` adjoint, so reverse
/// differentiation flows only through the segments used downstream.
///
/// # Errors
///
/// Returns an error when `input` is not FP32 or has rank outside 1..=4, `dim`
/// is outside the rank, `sizes` is empty, contains a non-positive extent, or
/// does not sum to the `dim` extent, an output size exceeds the shader ABI,
/// allocation fails, or runtime recording fails.
pub fn split(input: &Matrix, sizes: &[i64], dim: i32) -> Result<Vec<Matrix>> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::SPLIT;
	let operation = CONTRACT.name();
	let rank = input.shape().len();
	if input.dtype() != DType::F32 || !(1..=4).contains(&rank) {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a rank-one through rank-four F32 matrix"
		)));
	}
	let dim = usize::try_from(dim)
		.map_err(|_| Error::invalid_argument(format!("{operation} dim must be nonnegative")))?;
	if dim >= rank {
		return Err(Error::invalid_argument(format!(
			"{operation} dim {dim} is outside rank {rank}"
		)));
	}
	if sizes.is_empty() {
		return Err(Error::invalid_argument(format!(
			"{operation} requires at least one size"
		)));
	}
	let mut extents = Vec::with_capacity(sizes.len());
	let mut total = 0usize;
	for &size in sizes {
		let extent = usize::try_from(size)
			.map_err(|_| Error::invalid_argument(format!("{operation} sizes must be nonnegative")))?;
		if extent == 0 {
			return Err(Error::invalid_argument(format!(
				"{operation} sizes must be positive"
			)));
		}
		total = total
			.checked_add(extent)
			.ok_or_else(|| Error::invalid_argument(format!("{operation} sizes overflow usize")))?;
		extents.push(extent);
	}
	if total != input.shape()[dim] {
		return Err(Error::invalid_argument(format!(
			"{operation} sizes must sum to the dim extent"
		)));
	}
	let runtime = input.runtime();
	let lowering = runtime.begin_semantic_lowering()?;
	let mut outputs = Vec::with_capacity(extents.len());
	let mut offset = 0usize;
	for &extent in &extents {
		let mut output_shape = input.shape().to_vec();
		output_shape[dim] = extent;
		let output_count = output_shape.iter().try_fold(1_usize, |count, axis| {
			count
				.checked_mul(*axis)
				.ok_or_else(|| Error::invalid_argument(format!("{operation} output size overflows usize")))
		})?;
		let count = as_u32(output_count, operation, "output element count")?;
		let output = Matrix::allocate(runtime, output_shape.clone(), output_count, DType::F32)?;
		if count != 0 {
			let buffers = [
				BufferBinding::read(input.storage()),
				BufferBinding::write(output.storage()),
			];
			let push_constants = region_push_constants(
				count,
				rank,
				dim,
				offset,
				0,
				input.shape(),
				&output_shape,
				&output_shape,
				operation,
			)?;
			lowering.record_physical(ComputeDispatch {
				kernel: KernelId::MatrixSliceF32,
				buffers: &buffers,
				push_constants: &push_constants,
				workgroups: KernelId::MatrixSliceF32.linear_workgroups(count),
				indirect: None,
			})?;
		}
		outputs.push(output);
		offset += extent;
	}
	let inputs = [input];
	let output_refs: Vec<&Matrix> = outputs.iter().collect();
	let attributes = [OpAttribute::SignedInteger {
		name: "dim".into(),
		value: dim as i64,
	}];
	lowering.commit(SemanticDispatch {
		contract: CONTRACT,
		inputs: &inputs,
		outputs: &output_refs,
		attributes: &attributes,
	})?;
	let mut start = 0usize;
	for (output, &extent) in outputs.iter().zip(&extents) {
		autograd::record_slice(input, output, dim, start, start + extent)?;
		start += extent;
	}
	Ok(outputs)
}

/// Compact the selected rows of `input` on device without host readback.
///
/// `input` is `[T, D]` FP32 and `mask` is `[T]` FP32; one workgroup runs the
/// donor chunked prefix scan so `row_map`, `count`, and `dispatch_args` stay
/// device-resident, matching OA C++ `FnMatrix::compactRows`. `values` keeps
/// fixed `[T, D]` capacity with unselected slots zeroed.
///
/// # Errors
///
/// Returns an error when `input` is not rank-two FP32, `mask` is not FP32 with
/// `T` elements, an extent exceeds the shader ABI, allocation fails, or
/// runtime recording fails.
pub fn compact_rows(input: &Matrix, mask: &Matrix) -> Result<CompactRowsResult> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::COMPACT_ROWS;
	let operation = CONTRACT.name();
	let [t, d] = input.shape() else {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a rank-two [T,D] input"
		)));
	};
	if input.dtype() != DType::F32
		|| mask.dtype() != DType::F32
		|| mask.num_elements() != *t
		|| !input.runtime().same_as(mask.runtime())
	{
		return Err(Error::invalid_argument(format!(
			"{operation} requires an FP32 [T,D] input and same-runtime FP32 [T] mask"
		)));
	}
	let element_count = t
		.checked_mul(*d)
		.ok_or_else(|| Error::invalid_argument(format!("{operation} element count overflows usize")))?;
	let runtime = input.runtime();
	let values = Matrix::allocate(runtime, input.shape().to_vec(), element_count, DType::F32)?;
	let row_map = Matrix::allocate(runtime, vec![*t], *t, DType::U32)?;
	let t = as_u32(*t, operation, "row count")?;
	let d = as_u32(*d, operation, "row width")?;
	// Producer-side bound proof: the emitted X group count cannot be inspected
	// by later indirect consumers, so it must fit the device limit here.
	let emitted_groups = KernelId::MatrixCompactRowsF32.linear_workgroups(as_u32(
		element_count,
		operation,
		"element count",
	)?)[0];
	if emitted_groups > runtime.max_compute_work_group_count()[0] {
		return Err(Error::invalid_argument(format!(
			"{operation} indirect group count {emitted_groups} exceeds the device limit"
		)));
	}
	let count = Matrix::allocate(runtime, vec![1], 1, DType::U32)?;
	let dispatch_args = Matrix::allocate(runtime, vec![3], 3, DType::U32)?;
	let buffers = [
		BufferBinding::read(input.storage()),
		BufferBinding::read(mask.storage()),
		BufferBinding::write(values.storage()),
		BufferBinding::write(row_map.storage()),
		BufferBinding::write(count.storage()),
		BufferBinding::write(dispatch_args.storage()),
	];
	let push_constants = [PushConstant::U32(t), PushConstant::U32(d)];
	let inputs = [input, mask];
	let outputs = [&values, &row_map, &count, &dispatch_args];
	input.runtime().record_semantic(
		ComputeDispatch {
			kernel: KernelId::MatrixCompactRowsF32,
			buffers: &buffers,
			push_constants: &push_constants,
			workgroups: [1, 1, 1],
			indirect: None,
		},
		SemanticDispatch {
			contract: CONTRACT,
			inputs: &inputs,
			outputs: &outputs,
			attributes: &[],
		},
	)?;
	autograd::record_compact_rows(input, &values, &row_map, &count, &dispatch_args)?;
	Ok(CompactRowsResult {
		values,
		row_map,
		count,
		dispatch_args,
	})
}

/// Expand a packed compact-rows gradient back to the saved `[T,D]` geometry.
///
/// With `dispatch_args` the GPU-authored group count drives a
/// `vkCmdDispatchIndirect` launch and selected packed rows store into their
/// mapped source rows; without it the direct-dispatch variant covers the full
/// `[T,D]` extent. Both match OA C++ `FnMatrix::compactRowsBwd`. This
/// numerical provider does not inspect a tape.
///
/// # Errors
///
/// Returns an error when the auxiliary inputs are not U32, shapes disagree, or
/// recording fails.
pub(crate) fn compact_rows_backward(
	output_gradient: &Matrix,
	row_map: &Matrix,
	count: &Matrix,
	dispatch_args: Option<&Matrix>,
	input_shape: &[usize],
) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::COMPACT_ROWS_BACKWARD;
	let operation = CONTRACT.name();
	let [t, d] = input_shape else {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a rank-two [T,D] input shape"
		)));
	};
	if output_gradient.dtype() != DType::F32 || output_gradient.shape() != input_shape {
		return Err(Error::invalid_argument(format!(
			"{operation} requires an FP32 [T,D] output gradient"
		)));
	}
	if row_map.dtype() != DType::U32 || row_map.num_elements() < *t {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a U32 row map with at least T entries"
		)));
	}
	if count.dtype() != DType::U32 || count.num_elements() != 1 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a U32 [1] count"
		)));
	}
	let t = as_u32(*t, operation, "row count")?;
	let d = as_u32(*d, operation, "row width")?;
	let element_count = output_gradient.num_elements();
	let element_count_u32 = as_u32(element_count, operation, "element count")?;
	let runtime = output_gradient.runtime();
	let indirect = indirect_plan(
		dispatch_args,
		runtime,
		element_count_u32,
		KernelId::MatrixCompactRowsBackwardIndirectF32,
		operation,
	)?;
	let input_gradient = Matrix::allocate(runtime, input_shape.to_vec(), element_count, DType::F32)?;
	let direct_buffers = [
		BufferBinding::read(output_gradient.storage()),
		BufferBinding::read(row_map.storage()),
		BufferBinding::read(count.storage()),
		BufferBinding::read_write(input_gradient.storage()),
	];
	let indirect_buffers = dispatch_args.map(|dispatch_args| {
		[
			BufferBinding::read(output_gradient.storage()),
			BufferBinding::read(row_map.storage()),
			BufferBinding::read(count.storage()),
			BufferBinding::read(dispatch_args.storage()),
			BufferBinding::read_write(input_gradient.storage()),
		]
	});
	let (kernel, workgroups, buffers) = if let Some(indirect_buffers) = &indirect_buffers {
		(
			KernelId::MatrixCompactRowsBackwardIndirectF32,
			[0, 0, 0],
			indirect_buffers.as_slice(),
		)
	} else {
		(
			KernelId::MatrixCompactRowsBackwardF32,
			KernelId::MatrixCompactRowsBackwardF32.linear_workgroups(element_count_u32),
			direct_buffers.as_slice(),
		)
	};
	let push_constants = [PushConstant::U32(t), PushConstant::U32(d)];
	// The backward kernel scatter-adds atomically into input_gradient; re-zero
	// it inside the graph so captured replays do not reuse stale sums.
	let zero_buffers = [
		BufferBinding::read(output_gradient.storage()),
		BufferBinding::write(input_gradient.storage()),
	];
	let zero_push = [PushConstant::U32(element_count_u32), PushConstant::F32(0.0)];
	let inputs = [
		Some(output_gradient),
		Some(row_map),
		Some(count),
		dispatch_args,
	];
	let outputs = [&input_gradient];
	let attributes = [OpAttribute::Shape {
		name: "inputShape".into(),
		value: input_shape.to_vec(),
	}];
	let dispatches = [
		ComputeDispatch {
			kernel: KernelId::MatrixScaleF32,
			buffers: &zero_buffers,
			push_constants: &zero_push,
			workgroups: KernelId::MatrixScaleF32.linear_workgroups(element_count_u32),
			indirect: None,
		},
		ComputeDispatch {
			kernel,
			buffers,
			push_constants: &push_constants,
			workgroups,
			indirect,
		},
	];
	runtime.record_split_optional_semantic(
		&dispatches,
		OptionalSemanticDispatch {
			contract: CONTRACT,
			inputs: &inputs,
			outputs: &outputs,
			attributes: &attributes,
		},
	)?;
	Ok(input_gradient)
}

/// Add the compacted `source` rows into `input` at their saved positions.
///
/// Both matrices are matching `[T, D]` FP32; `row_map` and `count` are the U32
/// device plan from [`compact_rows`]. Each output element is `input[i]`
/// plus `source[packed_row, d]` when the row is selected, matching OA C++
/// `FnMatrix::scatterRows` in its direct-dispatch form.
///
/// # Errors
///
/// Returns an error when shapes or dtypes disagree, the auxiliary inputs are
/// not U32, an extent exceeds the shader ABI, or recording fails.
pub fn scatter_rows(
	input: &Matrix,
	source: &Matrix,
	row_map: &Matrix,
	count: &Matrix,
) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::SCATTER_ROWS;
	let operation = CONTRACT.name();
	let [t, d] = input.shape() else {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a rank-two [T,D] input"
		)));
	};
	if input.dtype() != DType::F32 || source.shape() != input.shape() || source.dtype() != DType::F32
	{
		return Err(Error::invalid_argument(format!(
			"{operation} requires matching FP32 [T,D] input and source"
		)));
	}
	if row_map.dtype() != DType::U32 || row_map.num_elements() < *t {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a U32 row map with at least T entries"
		)));
	}
	if count.dtype() != DType::U32 || count.num_elements() != 1 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a U32 [1] count"
		)));
	}
	for auxiliary in [source, row_map, count] {
		if !auxiliary.runtime().same_as(input.runtime()) {
			return Err(Error::invalid_argument(format!(
				"{operation} inputs must share one runtime"
			)));
		}
	}
	let t = as_u32(*t, operation, "row count")?;
	let d = as_u32(*d, operation, "row width")?;
	let element_count = input.num_elements();
	let output = Matrix::allocate(
		input.runtime(),
		input.shape().to_vec(),
		element_count,
		DType::F32,
	)?;
	let buffers = [
		BufferBinding::read(input.storage()),
		BufferBinding::read(source.storage()),
		BufferBinding::read(row_map.storage()),
		BufferBinding::read(count.storage()),
		BufferBinding::write(output.storage()),
	];
	let push_constants = [PushConstant::U32(t), PushConstant::U32(d)];
	let inputs = [Some(input), Some(source), Some(row_map), Some(count), None];
	let outputs = [&output];
	input.runtime().record_optional_semantic(
		ComputeDispatch {
			kernel: KernelId::MatrixScatterRowsF32,
			buffers: &buffers,
			push_constants: &push_constants,
			workgroups: KernelId::MatrixScatterRowsF32.linear_workgroups(as_u32(
				element_count,
				operation,
				"element count",
			)?),
			indirect: None,
		},
		OptionalSemanticDispatch {
			contract: CONTRACT,
			inputs: &inputs,
			outputs: &outputs,
			attributes: &[],
		},
	)?;
	autograd::record_scatter_rows(input, source, &output, row_map, count, None)?;
	Ok(output)
}

/// Add the compacted `source` rows into a copy of `input` through a
/// GPU-authored indirect dispatch.
///
/// `plan` is the [`CompactRowsResult`] produced by [`compact_rows`]. Every
/// unselected row is preserved by the initial copy and only `count * D`
/// selected values are touched, matching OA C++ `FnMatrix::scatterRows` in its
/// indirect plan-taking form.
///
/// # Errors
///
/// Returns an error when shapes or dtypes disagree, the plan does not hold a
/// valid U32 `[T]`/`[1]`/`[3]` triple, an extent exceeds the shader ABI or
/// device dispatch limit, or recording fails.
pub fn scatter_rows_indirect(
	input: &Matrix,
	source: &Matrix,
	plan: &CompactRowsResult,
) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::SCATTER_ROWS;
	let operation = CONTRACT.name();
	let [t, d] = input.shape() else {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a rank-two [T,D] input"
		)));
	};
	if input.dtype() != DType::F32 || source.shape() != input.shape() || source.dtype() != DType::F32
	{
		return Err(Error::invalid_argument(format!(
			"{operation} requires matching FP32 [T,D] input and source"
		)));
	}
	let CompactRowsResult {
		row_map,
		count,
		dispatch_args,
		..
	} = plan;
	if row_map.dtype() != DType::U32 || row_map.num_elements() < *t {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a U32 row map with at least T entries"
		)));
	}
	if count.dtype() != DType::U32 || count.num_elements() != 1 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a U32 [1] count"
		)));
	}
	let runtime = input.runtime();
	for auxiliary in [source, row_map, count, dispatch_args] {
		if !auxiliary.runtime().same_as(runtime) {
			return Err(Error::invalid_argument(format!(
				"{operation} inputs must share one runtime"
			)));
		}
	}
	let t = as_u32(*t, operation, "row count")?;
	let d = as_u32(*d, operation, "row width")?;
	let element_count_u32 = as_u32(input.num_elements(), operation, "element count")?;
	let indirect = indirect_plan(
		Some(dispatch_args),
		runtime,
		element_count_u32,
		KernelId::MatrixScatterRowsIndirectF32,
		operation,
	)?;
	let scope = runtime.begin_semantic_lowering()?;
	// Preserve every unselected row first, then touch only count*D selected
	// values through the GPU-authored indirect launch dimensions.
	let output = input.copy()?;
	let buffers = [
		BufferBinding::read(source.storage()),
		BufferBinding::read(row_map.storage()),
		BufferBinding::read(count.storage()),
		BufferBinding::read(dispatch_args.storage()),
		BufferBinding::read_write(output.storage()),
	];
	let push_constants = [PushConstant::U32(t), PushConstant::U32(d)];
	let inputs = [
		Some(input),
		Some(source),
		Some(row_map),
		Some(count),
		Some(dispatch_args),
	];
	let outputs = [&output];
	let semantic = OptionalSemanticDispatch {
		contract: CONTRACT,
		inputs: &inputs,
		outputs: &outputs,
		attributes: &[],
	};
	semantic.validate_kernel(KernelId::MatrixScatterRowsIndirectF32)?;
	scope.record_physical(ComputeDispatch {
		kernel: KernelId::MatrixScatterRowsIndirectF32,
		buffers: &buffers,
		push_constants: &push_constants,
		workgroups: [0, 0, 0],
		indirect,
	})?;
	scope.commit_optional(semantic)?;
	autograd::record_scatter_rows(input, source, &output, row_map, count, Some(dispatch_args))?;
	Ok(output)
}

/// Gather the scatter-rows output gradient into packed source geometry.
///
/// With `dispatch_args` the GPU-authored group count drives a
/// `vkCmdDispatchIndirect` launch; without it the direct-dispatch variant
/// covers the full `[T,D]` extent. Each packed row copies its mapped output
/// row into the zero-initialized result, matching OA C++
/// `FnMatrix::scatterRowsBwdSource`. This numerical provider does not inspect
/// a tape.
///
/// # Errors
///
/// Returns an error when the auxiliary inputs are not U32, shapes disagree, or
/// recording fails.
pub(crate) fn scatter_rows_backward_source(
	output_gradient: &Matrix,
	row_map: &Matrix,
	count: &Matrix,
	dispatch_args: Option<&Matrix>,
) -> Result<Matrix> {
	const CONTRACT: OperationContract = crate::core::operation::matrix::SCATTER_ROWS_BACKWARD_SOURCE;
	let operation = CONTRACT.name();
	let [t, d] = output_gradient.shape() else {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a rank-two [T,D] output gradient"
		)));
	};
	if output_gradient.dtype() != DType::F32 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires an FP32 output gradient"
		)));
	}
	if row_map.dtype() != DType::U32 || row_map.num_elements() < *t {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a U32 row map with at least T entries"
		)));
	}
	if count.dtype() != DType::U32 || count.num_elements() != 1 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a U32 [1] count"
		)));
	}
	let t = as_u32(*t, operation, "row count")?;
	let d = as_u32(*d, operation, "row width")?;
	let element_count = output_gradient.num_elements();
	let element_count_u32 = as_u32(element_count, operation, "element count")?;
	let runtime = output_gradient.runtime();
	let indirect = indirect_plan(
		dispatch_args,
		runtime,
		element_count_u32,
		KernelId::MatrixScatterRowsBackwardSourceIndirectF32,
		operation,
	)?;
	let source_gradient = Matrix::allocate(
		runtime,
		output_gradient.shape().to_vec(),
		element_count,
		DType::F32,
	)?;
	let direct_buffers = [
		BufferBinding::read(output_gradient.storage()),
		BufferBinding::read(row_map.storage()),
		BufferBinding::read(count.storage()),
		BufferBinding::write(source_gradient.storage()),
	];
	let indirect_buffers = dispatch_args.map(|dispatch_args| {
		[
			BufferBinding::read(output_gradient.storage()),
			BufferBinding::read(row_map.storage()),
			BufferBinding::read(count.storage()),
			BufferBinding::read(dispatch_args.storage()),
			BufferBinding::write(source_gradient.storage()),
		]
	});
	let (kernel, workgroups, buffers) = if let Some(indirect_buffers) = &indirect_buffers {
		(
			KernelId::MatrixScatterRowsBackwardSourceIndirectF32,
			[0, 0, 0],
			indirect_buffers.as_slice(),
		)
	} else {
		(
			KernelId::MatrixScatterRowsBackwardSourceF32,
			KernelId::MatrixScatterRowsBackwardSourceF32.linear_workgroups(element_count_u32),
			direct_buffers.as_slice(),
		)
	};
	let push_constants = [PushConstant::U32(t), PushConstant::U32(d)];
	let inputs = [
		Some(output_gradient),
		Some(row_map),
		Some(count),
		dispatch_args,
	];
	let outputs = [&source_gradient];
	runtime.record_optional_semantic(
		ComputeDispatch {
			kernel,
			buffers,
			push_constants: &push_constants,
			workgroups,
			indirect,
		},
		OptionalSemanticDispatch {
			contract: CONTRACT,
			inputs: &inputs,
			outputs: &outputs,
			attributes: &[],
		},
	)?;
	Ok(source_gradient)
}

/// Reverse numerical provider for `scatter_rows` returning `(input, source)`
/// gradients. The base input flows through unchanged, so its gradient is the
/// output gradient itself rather than a redundant device copy.
pub(crate) fn scatter_rows_backward(
	output_gradient: Matrix,
	row_map: &Matrix,
	count: &Matrix,
	dispatch_args: Option<&Matrix>,
) -> Result<(Matrix, Matrix)> {
	let source_gradient =
		scatter_rows_backward_source(&output_gradient, row_map, count, dispatch_args)?;
	Ok((output_gradient, source_gradient))
}

#[allow(
	clippy::too_many_arguments,
	reason = "the arguments preserve the donor MatrixCopyRegion ABI"
)]
fn region_push_constants(
	count: u32,
	rank: usize,
	dim: usize,
	source_start: usize,
	destination_start: usize,
	source_shape: &[usize],
	destination_shape: &[usize],
	copy_shape: &[usize],
	operation: &'static str,
) -> Result<Vec<PushConstant>> {
	let mut push_constants = Vec::with_capacity(17);
	for value in [rank, dim, source_start, destination_start] {
		as_u32(value, operation, "region field")?;
	}
	push_constants.push(PushConstant::U32(count));
	push_constants.push(PushConstant::U32(rank as u32));
	push_constants.push(PushConstant::U32(dim as u32));
	push_constants.push(PushConstant::U32(source_start as u32));
	push_constants.push(PushConstant::U32(destination_start as u32));
	for shape in [source_shape, destination_shape, copy_shape] {
		for axis in 0..4 {
			push_constants.push(PushConstant::U32(if axis < shape.len() {
				as_u32(shape[axis], operation, "region extent")?
			} else {
				0
			}));
		}
	}
	Ok(push_constants)
}

/// Validate an optional compact-rows indirect plan and return its dispatch
/// descriptor.
///
/// `element_count` bounds the X group count the producer could have emitted;
/// the host cannot inspect the GPU-authored values, so the producer-side
/// limit proof is re-asserted here from the admitted `[T,D]` extent.
fn indirect_plan<'a>(
	dispatch_args: Option<&'a Matrix>,
	runtime: &RuntimeHandle,
	element_count: u32,
	kernel: KernelId,
	operation: &'static str,
) -> Result<Option<IndirectDispatch<'a>>> {
	let Some(dispatch_args) = dispatch_args else {
		return Ok(None);
	};
	if dispatch_args.dtype() != DType::U32 || dispatch_args.num_elements() != 3 {
		return Err(Error::invalid_argument(format!(
			"{operation} requires a U32 [3] dispatch-args plan"
		)));
	}
	if !dispatch_args.runtime().same_as(runtime) {
		return Err(Error::invalid_argument(format!(
			"{operation} inputs must share one runtime"
		)));
	}
	let emitted_groups = kernel.linear_workgroups(element_count)[0];
	if emitted_groups > runtime.max_compute_work_group_count()[0] {
		return Err(Error::invalid_argument(format!(
			"{operation} indirect group count {emitted_groups} exceeds the device limit"
		)));
	}
	Ok(Some(IndirectDispatch {
		storage: dispatch_args.storage(),
		offset: 0,
	}))
}

fn as_u32(value: usize, operation: &'static str, label: &str) -> Result<u32> {
	u32::try_from(value)
		.map_err(|_| Error::invalid_argument(format!("{operation} {label} exceeds u32")))
}

fn shape_u32(shape: &[usize], operation: &'static str) -> Result<[u32; 4]> {
	let mut dimensions = [0_u32; 4];
	for (axis, extent) in shape.iter().copied().enumerate() {
		dimensions[axis] = as_u32(extent, operation, "shape extent")?;
	}
	Ok(dimensions)
}

fn row_major_strides_u32(shape: &[usize], operation: &'static str) -> Result<[u32; 4]> {
	let mut strides = [0_u32; 4];
	let mut stride = 1_usize;
	for axis in (0..shape.len()).rev() {
		strides[axis] = as_u32(stride, operation, "row-major stride")?;
		stride = stride.checked_mul(shape[axis]).ok_or_else(|| {
			Error::invalid_argument(format!("{operation} row-major stride overflows usize"))
		})?;
	}
	Ok(strides)
}

/// Split a concat adjoint; empty source intervals produce no device work.
pub(crate) fn concat_backward(
	output_gradient: &Matrix,
	dim: usize,
	sizes: &[usize],
) -> Result<Vec<Option<Matrix>>> {
	let mut input_gradients = Vec::with_capacity(sizes.len());
	let mut start = 0_usize;
	for size in sizes {
		let end = start
			.checked_add(*size)
			.ok_or_else(|| Error::internal("saved Concat interval overflows usize"))?;
		if *size != 0 {
			let dim = i32::try_from(dim).map_err(|_| Error::internal("saved Concat axis exceeds i32"))?;
			let start_i64 =
				i64::try_from(start).map_err(|_| Error::internal("saved Concat interval exceeds i64"))?;
			let end_i64 =
				i64::try_from(end).map_err(|_| Error::internal("saved Concat interval exceeds i64"))?;
			let input_gradient = slice(output_gradient, dim, start_i64, end_i64)?;
			input_gradients.push(Some(input_gradient));
		} else {
			input_gradients.push(None);
		}
		start = end;
	}
	Ok(input_gradients)
}

/// Invert the forward axis exchange for the incoming adjoint.
pub(crate) fn transpose_backward(
	output_gradient: &Matrix,
	dim0: usize,
	dim1: usize,
) -> Result<Matrix> {
	let dim0 =
		i32::try_from(dim0).map_err(|_| Error::internal("saved Transpose dim0 exceeds i32"))?;
	let dim1 =
		i32::try_from(dim1).map_err(|_| Error::internal("saved Transpose dim1 exceeds i32"))?;
	transpose(output_gradient, dim0, dim1)
}

#[cfg(test)]
#[path = "../../../../test/rs/lib/matrix/index_replay_unit.rs"]
mod index_replay_unit_tests;
