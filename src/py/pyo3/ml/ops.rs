use pyo3::prelude::*;

use crate::{error::python_error, matrix::PythonMatrix, runtime::PythonRuntime};

// ── LossReduction ─────────────────────────────────────────────────────────────

/// Reduction mode for composable loss options (`Unreduced`, `Sum`, `Mean`).
#[pyclass(name = "LossReduction", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PythonLossReduction {
	Unreduced = 0,
	Sum = 1,
	Mean = 2,
}

impl From<PythonLossReduction> for oa::ml::loss::LossReduction {
	fn from(value: PythonLossReduction) -> Self {
		match value {
			PythonLossReduction::Unreduced => oa::ml::loss::LossReduction::None,
			PythonLossReduction::Sum => oa::ml::loss::LossReduction::Sum,
			PythonLossReduction::Mean => oa::ml::loss::LossReduction::Mean,
		}
	}
}

fn extract_loss_reduction(
	value: Option<&Bound<'_, PyAny>>,
) -> PyResult<oa::ml::loss::LossReduction> {
	let Some(value) = value else {
		return Ok(oa::ml::loss::LossReduction::Mean);
	};
	if let Ok(mode) = value.extract::<PythonLossReduction>() {
		return Ok(mode.into());
	}
	if let Ok(text) = value.extract::<String>() {
		return match text.as_str() {
			"none" | "unreduced" => Ok(oa::ml::loss::LossReduction::None),
			"sum" => Ok(oa::ml::loss::LossReduction::Sum),
			"mean" => Ok(oa::ml::loss::LossReduction::Mean),
			other => Err(pyo3::exceptions::PyValueError::new_err(format!(
				"unknown loss reduction {other:?}; expected 'none', 'sum', 'mean', or LossReduction"
			))),
		};
	}
	Err(pyo3::exceptions::PyTypeError::new_err(
		"reduction must be 'none', 'sum', 'mean', or a LossReduction enum value",
	))
}

// ── FlowMatchBatch ────────────────────────────────────────────────────────────

/// Interpolated state and constant path velocity from one linear-match step.
#[pyclass(name = "FlowMatchBatch", unsendable)]
pub(crate) struct PythonFlowMatchBatch {
	inner: oa::ml::flow::FlowMatchBatch,
}

#[pymethods]
impl PythonFlowMatchBatch {
	/// Interpolated state `x(t)`.
	#[getter]
	pub fn state(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.state.clone())
	}

	/// Constant linear-path velocity `noise - clean`.
	#[getter]
	pub fn velocity(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.velocity.clone())
	}

	pub fn __repr__(&self) -> &str {
		"FlowMatchBatch"
	}
}

macro_rules! unary_matrix {
	($binding:ident, $operation:path) => {
		#[pyfunction]
		pub(crate) fn $binding(input: &PythonMatrix) -> PyResult<PythonMatrix> {
			$operation(&input.inner)
				.map(PythonMatrix::wrap)
				.map_err(python_error)
		}
	};
}

macro_rules! binary_matrix {
	($binding:ident, $operation:path) => {
		#[pyfunction]
		pub(crate) fn $binding(left: &PythonMatrix, right: &PythonMatrix) -> PyResult<PythonMatrix> {
			$operation(&left.inner, &right.inner)
				.map(PythonMatrix::wrap)
				.map_err(python_error)
		}
	};
}

unary_matrix!(ml_gelu, oa::ml::matrix::gelu);
unary_matrix!(ml_silu, oa::ml::matrix::silu);
unary_matrix!(ml_relu, oa::ml::matrix::relu);
unary_matrix!(ml_tanh, oa::ml::matrix::tanh);
unary_matrix!(ml_sigmoid, oa::ml::matrix::sigmoid);
unary_matrix!(ml_mish, oa::ml::matrix::mish);
unary_matrix!(ml_softplus, oa::ml::matrix::softplus);
unary_matrix!(ml_detach, oa::ml::matrix::detach);

binary_matrix!(ml_swiglu, oa::ml::matrix::swiglu);
binary_matrix!(ml_loss_smooth_l1, oa::ml::loss::smooth_l1);
binary_matrix!(ml_loss_mse, oa::ml::loss::mse);
binary_matrix!(ml_loss_l1, oa::ml::loss::l1);
binary_matrix!(ml_loss_bce, oa::ml::loss::bce);
binary_matrix!(ml_loss_bce_with_logits, oa::ml::loss::bce_with_logits);
binary_matrix!(ml_loss_cross_entropy, oa::ml::loss::cross_entropy);
binary_matrix!(ml_loss_kl_div, oa::ml::loss::kl_div);
binary_matrix!(ml_loss_nll, oa::ml::loss::nll);
binary_matrix!(ml_loss_poisson_nll, oa::ml::loss::poisson_nll);
binary_matrix!(ml_loss_soft_margin, oa::ml::loss::soft_margin);

#[pyfunction]
#[pyo3(signature = (per_item, sample_weight=None, reduction=None))]
pub(crate) fn ml_loss_reduce(
	per_item: &PythonMatrix,
	sample_weight: Option<&PythonMatrix>,
	reduction: Option<&Bound<'_, PyAny>>,
) -> PyResult<PythonMatrix> {
	let reduction = extract_loss_reduction(reduction)?;
	oa::ml::loss::reduce_loss(&per_item.inner, sample_weight.map(|w| &w.inner), reduction)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
#[pyo3(signature = (prediction, target, sample_weight=None, reduction=None))]
pub(crate) fn ml_loss_mse_with_options(
	prediction: &PythonMatrix,
	target: &PythonMatrix,
	sample_weight: Option<&PythonMatrix>,
	reduction: Option<&Bound<'_, PyAny>>,
) -> PyResult<PythonMatrix> {
	let reduction = extract_loss_reduction(reduction)?;
	oa::ml::loss::mse_with_options(
		&prediction.inner,
		&target.inner,
		sample_weight.map(|w| &w.inner),
		reduction,
	)
	.map(PythonMatrix::wrap)
	.map_err(python_error)
}

#[pyfunction]
#[pyo3(signature = (prediction, target, sample_weight=None, reduction=None))]
pub(crate) fn ml_loss_l1_with_options(
	prediction: &PythonMatrix,
	target: &PythonMatrix,
	sample_weight: Option<&PythonMatrix>,
	reduction: Option<&Bound<'_, PyAny>>,
) -> PyResult<PythonMatrix> {
	let reduction = extract_loss_reduction(reduction)?;
	oa::ml::loss::l1_with_options(
		&prediction.inner,
		&target.inner,
		sample_weight.map(|w| &w.inner),
		reduction,
	)
	.map(PythonMatrix::wrap)
	.map_err(python_error)
}

#[pyfunction]
#[pyo3(signature = (prediction, target, beta=1.0, sample_weight=None, reduction=None))]
pub(crate) fn ml_loss_smooth_l1_with_options(
	prediction: &PythonMatrix,
	target: &PythonMatrix,
	beta: f32,
	sample_weight: Option<&PythonMatrix>,
	reduction: Option<&Bound<'_, PyAny>>,
) -> PyResult<PythonMatrix> {
	let reduction = extract_loss_reduction(reduction)?;
	oa::ml::loss::smooth_l1_with_options(
		&prediction.inner,
		&target.inner,
		beta,
		sample_weight.map(|w| &w.inner),
		reduction,
	)
	.map(PythonMatrix::wrap)
	.map_err(python_error)
}

#[pyfunction]
#[pyo3(signature = (prediction, target, sample_weight=None, reduction=None))]
pub(crate) fn ml_loss_bce_with_options(
	prediction: &PythonMatrix,
	target: &PythonMatrix,
	sample_weight: Option<&PythonMatrix>,
	reduction: Option<&Bound<'_, PyAny>>,
) -> PyResult<PythonMatrix> {
	let reduction = extract_loss_reduction(reduction)?;
	oa::ml::loss::bce_with_options(
		&prediction.inner,
		&target.inner,
		sample_weight.map(|w| &w.inner),
		reduction,
	)
	.map(PythonMatrix::wrap)
	.map_err(python_error)
}

#[pyfunction]
#[pyo3(signature = (logits, target, sample_weight=None, pos_weight=None, reduction=None))]
pub(crate) fn ml_loss_bce_with_logits_with_options(
	logits: &PythonMatrix,
	target: &PythonMatrix,
	sample_weight: Option<&PythonMatrix>,
	pos_weight: Option<&PythonMatrix>,
	reduction: Option<&Bound<'_, PyAny>>,
) -> PyResult<PythonMatrix> {
	let reduction = extract_loss_reduction(reduction)?;
	oa::ml::loss::bce_with_logits_with_options(
		&logits.inner,
		&target.inner,
		sample_weight.map(|w| &w.inner),
		pos_weight.map(|w| &w.inner),
		reduction,
	)
	.map(PythonMatrix::wrap)
	.map_err(python_error)
}

#[pyfunction]
#[pyo3(signature = (logits, targets, class_weight=None, sample_weight=None, ignore_index=None, reduction=None))]
pub(crate) fn ml_loss_cross_entropy_with_options(
	logits: &PythonMatrix,
	targets: &PythonMatrix,
	class_weight: Option<&PythonMatrix>,
	sample_weight: Option<&PythonMatrix>,
	ignore_index: Option<i32>,
	reduction: Option<&Bound<'_, PyAny>>,
) -> PyResult<PythonMatrix> {
	let reduction = extract_loss_reduction(reduction)?;
	oa::ml::loss::cross_entropy_with_options(
		&logits.inner,
		&targets.inner,
		class_weight.map(|w| &w.inner),
		sample_weight.map(|w| &w.inner),
		ignore_index,
		reduction,
	)
	.map(PythonMatrix::wrap)
	.map_err(python_error)
}

#[pyfunction]
#[pyo3(signature = (terms, normalize=false))]
pub(crate) fn ml_loss_combine_losses(
	terms: Vec<(PyRef<'_, PythonMatrix>, f32)>,
	normalize: bool,
) -> PyResult<PythonMatrix> {
	let refs: Vec<(&oa::Matrix, f32)> = terms.iter().map(|(m, w)| (&m.inner, *w)).collect();
	oa::ml::loss::combine_losses(&refs, normalize)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_loss_gaussian_nll(
	prediction: &PythonMatrix,
	target: &PythonMatrix,
	variance: &PythonMatrix,
	eps: f32,
	full: bool,
) -> PyResult<PythonMatrix> {
	oa::ml::loss::gaussian_nll(&prediction.inner, &target.inner, &variance.inner, eps, full)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_loss_multi_label_soft_margin(
	input: &PythonMatrix,
	target: &PythonMatrix,
	weight: Option<&PythonMatrix>,
) -> PyResult<PythonMatrix> {
	oa::ml::loss::multi_label_soft_margin(&input.inner, &target.inner, weight.map(|w| &w.inner))
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_loss_margin_ranking(
	input1: &PythonMatrix,
	input2: &PythonMatrix,
	target: &PythonMatrix,
	margin: f32,
) -> PyResult<PythonMatrix> {
	oa::ml::loss::margin_ranking(&input1.inner, &input2.inner, &target.inner, margin)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_loss_multi_margin(
	input: &PythonMatrix,
	target: &PythonMatrix,
	margin: f32,
) -> PyResult<PythonMatrix> {
	oa::ml::loss::multi_margin(&input.inner, &target.inner, margin)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_loss_triplet_margin(
	anchor: &PythonMatrix,
	positive: &PythonMatrix,
	negative: &PythonMatrix,
	margin: f32,
) -> PyResult<PythonMatrix> {
	oa::ml::loss::triplet_margin(&anchor.inner, &positive.inner, &negative.inner, margin)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_loss_cosine_embedding(
	input1: &PythonMatrix,
	input2: &PythonMatrix,
	target: &PythonMatrix,
	margin: f32,
) -> PyResult<PythonMatrix> {
	oa::ml::loss::cosine_embedding(&input1.inner, &input2.inner, &target.inner, margin)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_leaky_relu(input: &PythonMatrix, alpha: f32) -> PyResult<PythonMatrix> {
	oa::ml::matrix::leaky_relu(&input.inner, alpha)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_elu(input: &PythonMatrix, alpha: f32) -> PyResult<PythonMatrix> {
	oa::ml::matrix::elu(&input.inner, alpha)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_silu_mul(
	input: &PythonMatrix,
	intermediate_size: usize,
) -> PyResult<PythonMatrix> {
	oa::ml::matrix::silu_mul(&input.inner, intermediate_size)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_loss_masked_cross_entropy(
	logits: &PythonMatrix,
	targets: &PythonMatrix,
	mask: &PythonMatrix,
	valid_count: usize,
) -> PyResult<PythonMatrix> {
	oa::ml::loss::cross_entropy_masked(&logits.inner, &targets.inner, &mask.inner, valid_count)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_loss_ctc(
	log_probs: &PythonMatrix,
	targets: &PythonMatrix,
	input_lengths: &PythonMatrix,
	target_lengths: &PythonMatrix,
	blank: usize,
) -> PyResult<PythonMatrix> {
	oa::ml::loss::ctc(
		&log_probs.inner,
		&targets.inner,
		&input_lengths.inner,
		&target_lengths.inner,
		blank,
	)
	.map(PythonMatrix::wrap)
	.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_training_accumulate(
	target: &PythonMatrix,
	value: &PythonMatrix,
	cursor: &PythonMatrix,
	scale: f32,
) -> PyResult<()> {
	oa::ml::matrix::training_accumulate(&target.inner, &value.inner, &cursor.inner, scale)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_metric_scalar_loss(loss: &PythonMatrix) -> PyResult<f32> {
	oa::ml::metric::scalar_loss(&loss.inner).map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_metric_accuracy(logits: &PythonMatrix, labels: &PythonMatrix) -> PyResult<f32> {
	oa::ml::metric::accuracy(&logits.inner, &labels.inner).map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_metric_roc_auc(scores: &PythonMatrix, labels: &PythonMatrix) -> PyResult<f32> {
	oa::ml::metric::roc_auc(&scores.inner, &labels.inner).map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_metric_pr_auc(scores: &PythonMatrix, labels: &PythonMatrix) -> PyResult<f32> {
	oa::ml::metric::pr_auc(&scores.inner, &labels.inner).map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_metric_si_sdr(estimate: &PythonMatrix, reference: &PythonMatrix) -> PyResult<f32> {
	oa::ml::metric::si_sdr(&estimate.inner, &reference.inner).map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_metric_stoi(
	estimate: &PythonMatrix,
	reference: &PythonMatrix,
	sample_rate: u32,
) -> PyResult<f32> {
	oa::ml::metric::stoi(&estimate.inner, &reference.inner, sample_rate).map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_byte_encode(
	bytes: Vec<u8>,
	runtime: Option<&PythonRuntime>,
) -> PyResult<PythonMatrix> {
	let runtime = PythonRuntime::resolve(runtime)?;
	oa::ml::byte::encode_on(&runtime, &bytes)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_byte_encode_batched(
	bytes: Vec<u8>,
	runtime: Option<&PythonRuntime>,
) -> PyResult<PythonMatrix> {
	let runtime = PythonRuntime::resolve(runtime)?;
	oa::ml::byte::encode_batched_on(&runtime, &bytes)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_byte_encode_text(
	text: &str,
	runtime: Option<&PythonRuntime>,
) -> PyResult<PythonMatrix> {
	let runtime = PythonRuntime::resolve(runtime)?;
	oa::ml::byte::encode_text_on(&runtime, text)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_byte_decode(logits: &PythonMatrix) -> PyResult<Vec<u8>> {
	oa::ml::byte::decode(&logits.inner).map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_byte_decode_text(logits: &PythonMatrix) -> PyResult<String> {
	oa::ml::byte::decode_text(&logits.inner).map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_byte_sample(
	logits: &PythonMatrix,
	temperature: f32,
	top_k: i32,
	top_p: f32,
	seed: u64,
) -> PyResult<Vec<u8>> {
	oa::ml::byte::sample(&logits.inner, temperature, top_k, top_p, seed).map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_flow_linear_match(
	clean: &PythonMatrix,
	noise: &PythonMatrix,
	time: &PythonMatrix,
) -> PyResult<PythonFlowMatchBatch> {
	oa::ml::flow::linear_match(&clean.inner, &noise.inner, &time.inner)
		.map(|inner| PythonFlowMatchBatch { inner })
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_flow_euler_step(
	state: &PythonMatrix,
	velocity: &PythonMatrix,
	delta_time: f32,
) -> PyResult<PythonMatrix> {
	oa::ml::flow::euler_step(&state.inner, &velocity.inner, delta_time)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_flow_masked_mse(
	prediction: &PythonMatrix,
	target: &PythonMatrix,
	mask: &PythonMatrix,
) -> PyResult<PythonMatrix> {
	oa::ml::flow::masked_mse(&prediction.inner, &target.inner, &mask.inner)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonLossReduction>()?;
	module.add_class::<PythonFlowMatchBatch>()?;
	macro_rules! add_functions {
		($($function:ident),+ $(,)?) => { $(module.add_function(wrap_pyfunction!($function, module)?)?;)+ };
	}
	add_functions!(
		ml_gelu,
		ml_silu,
		ml_relu,
		ml_tanh,
		ml_sigmoid,
		ml_leaky_relu,
		ml_elu,
		ml_mish,
		ml_softplus,
		ml_swiglu,
		ml_silu_mul,
		ml_detach,
		ml_loss_reduce,
		ml_loss_smooth_l1,
		ml_loss_smooth_l1_with_options,
		ml_loss_mse,
		ml_loss_mse_with_options,
		ml_loss_l1,
		ml_loss_l1_with_options,
		ml_loss_bce,
		ml_loss_bce_with_options,
		ml_loss_bce_with_logits,
		ml_loss_bce_with_logits_with_options,
		ml_loss_cross_entropy,
		ml_loss_cross_entropy_with_options,
		ml_loss_combine_losses,
		ml_loss_kl_div,
		ml_loss_nll,
		ml_loss_poisson_nll,
		ml_loss_soft_margin,
		ml_loss_gaussian_nll,
		ml_loss_multi_label_soft_margin,
		ml_loss_margin_ranking,
		ml_loss_multi_margin,
		ml_loss_triplet_margin,
		ml_loss_cosine_embedding,
		ml_loss_masked_cross_entropy,
		ml_loss_ctc,
		ml_training_accumulate,
		ml_metric_scalar_loss,
		ml_metric_accuracy,
		ml_metric_roc_auc,
		ml_metric_pr_auc,
		ml_metric_si_sdr,
		ml_metric_stoi,
		ml_byte_encode,
		ml_byte_encode_batched,
		ml_byte_encode_text,
		ml_byte_decode,
		ml_byte_decode_text,
		ml_byte_sample,
		ml_flow_linear_match,
		ml_flow_euler_step,
		ml_flow_masked_mse,
	);
	Ok(())
}
