use pyo3::prelude::*;

use crate::{error::python_error, matrix::PythonMatrix};

// ── PolicyResult ──────────────────────────────────────────────────────────────

/// Categorical action and differentiable policy statistics.
#[pyclass(name = "PolicyResult", unsendable)]
pub(crate) struct PythonPolicyResult {
	pub(crate) inner: oa::ml::PolicyResult,
}

#[pymethods]
impl PythonPolicyResult {
	/// I32 action index per environment.
	#[getter]
	pub fn action(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.action.clone())
	}

	/// Log probability of each selected action.
	#[getter]
	pub fn log_probability(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.log_probability.clone())
	}

	/// Categorical entropy per environment.
	#[getter]
	pub fn entropy(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.entropy.clone())
	}

	/// Critic value passed through without storage copy.
	#[getter]
	pub fn value(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.value.clone())
	}

	pub fn __repr__(&self) -> &str {
		"PolicyResult"
	}
}

// ── ContinuousPolicyResult ────────────────────────────────────────────────────

/// Bounded continuous action and differentiable policy statistics.
#[pyclass(name = "ContinuousPolicyResult", unsendable)]
pub(crate) struct PythonContinuousPolicyResult {
	inner: oa::ml::ContinuousPolicyResult,
}

#[pymethods]
impl PythonContinuousPolicyResult {
	/// Action after tanh squashing and affine mapping to the range.
	#[getter]
	pub fn action(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.action.clone())
	}

	/// Unsquashed normal sample retained for exact policy reevaluation.
	#[getter]
	pub fn raw_action(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.raw_action.clone())
	}

	/// Summed corrected log probability per environment.
	#[getter]
	pub fn log_probability(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.log_probability.clone())
	}

	/// Summed base-normal entropy per environment.
	#[getter]
	pub fn entropy(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.entropy.clone())
	}

	/// Critic value passed through without storage copy.
	#[getter]
	pub fn value(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.value.clone())
	}

	pub fn __repr__(&self) -> &str {
		"ContinuousPolicyResult"
	}
}

// ── Policy functions ──────────────────────────────────────────────────────────

#[pyfunction]
pub(crate) fn ml_policy_evaluate_categorical(
	logits: &PythonMatrix,
	action: &PythonMatrix,
	value: &PythonMatrix,
) -> PyResult<PythonPolicyResult> {
	oa::ml::policy::evaluate_categorical(&logits.inner, &action.inner, &value.inner)
		.map(|inner| PythonPolicyResult { inner })
		.map_err(python_error)
}

#[pyfunction]
pub(crate) fn ml_policy_sample_categorical(
	logits: &PythonMatrix,
	value: &PythonMatrix,
	seed: u64,
) -> PyResult<PythonPolicyResult> {
	oa::ml::policy::sample_categorical(&logits.inner, &value.inner, seed)
		.map(|inner| PythonPolicyResult { inner })
		.map_err(python_error)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ml_policy_evaluate_tanh_normal(
	mean: &PythonMatrix,
	log_stddev: &PythonMatrix,
	raw_action: &PythonMatrix,
	value: &PythonMatrix,
	minimum: f32,
	maximum: f32,
	epsilon: f32,
) -> PyResult<PythonContinuousPolicyResult> {
	oa::ml::policy::evaluate_tanh_normal(
		&mean.inner,
		&log_stddev.inner,
		&raw_action.inner,
		&value.inner,
		minimum,
		maximum,
		epsilon,
	)
	.map(|inner| PythonContinuousPolicyResult { inner })
	.map_err(python_error)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ml_policy_sample_tanh_normal(
	mean: &PythonMatrix,
	log_stddev: &PythonMatrix,
	value: &PythonMatrix,
	minimum: f32,
	maximum: f32,
	seed: u64,
	epsilon: f32,
) -> PyResult<PythonContinuousPolicyResult> {
	oa::ml::policy::sample_tanh_normal(
		&mean.inner,
		&log_stddev.inner,
		&value.inner,
		minimum,
		maximum,
		seed,
		epsilon,
	)
	.map(|inner| PythonContinuousPolicyResult { inner })
	.map_err(python_error)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonPolicyResult>()?;
	module.add_class::<PythonContinuousPolicyResult>()?;
	module.add_function(wrap_pyfunction!(ml_policy_evaluate_categorical, module)?)?;
	module.add_function(wrap_pyfunction!(ml_policy_sample_categorical, module)?)?;
	module.add_function(wrap_pyfunction!(ml_policy_evaluate_tanh_normal, module)?)?;
	module.add_function(wrap_pyfunction!(ml_policy_sample_tanh_normal, module)?)?;
	Ok(())
}
