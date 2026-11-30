use pyo3::prelude::*;

use crate::{error::python_error, matrix::PythonMatrix};

// ── GaeConfig ────────────────────────────────────────────────────────────────

/// Discount parameters for generalized advantage estimation.
#[pyclass(name = "GaeConfig")]
#[derive(Clone)]
pub(crate) struct PythonGaeConfig {
	pub(crate) inner: oa::ml::advantage::GaeConfig,
}

#[pymethods]
impl PythonGaeConfig {
	#[new]
	#[pyo3(signature = (gamma = 0.99, lambda = 0.95))]
	pub fn new(gamma: f32, lambda: f32) -> Self {
		Self {
			inner: oa::ml::advantage::GaeConfig { gamma, lambda },
		}
	}

	#[getter]
	pub fn gamma(&self) -> f32 {
		self.inner.gamma
	}

	#[getter]
	pub fn lambda(&self) -> f32 {
		self.inner.lambda
	}

	pub fn __repr__(&self) -> String {
		format!(
			"GaeConfig(gamma={}, lambda={})",
			self.inner.gamma, self.inner.lambda,
		)
	}
}

// ── GaeResult ─────────────────────────────────────────────────────────────────

/// Generalized advantages and matching value targets.
#[pyclass(name = "GaeResult", unsendable)]
pub(crate) struct PythonGaeResult {
	inner: oa::ml::advantage::GaeResult,
}

#[pymethods]
impl PythonGaeResult {
	/// Advantage estimates with the same `[time, environments]` shape as reward.
	#[getter]
	pub fn advantage(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.advantage.clone())
	}

	/// Returns computed as `advantage + value`.
	#[getter]
	pub fn returns(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.returns.clone())
	}

	pub fn __repr__(&self) -> &str {
		"GaeResult"
	}
}

// ── Advantage functions ───────────────────────────────────────────────────────

#[pyfunction]
pub(crate) fn ml_advantage_normalize(
	advantage: &PythonMatrix,
	epsilon: f32,
) -> PyResult<PythonMatrix> {
	oa::ml::advantage::normalize(&advantage.inner, epsilon)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ml_advantage_gae(
	reward: &PythonMatrix,
	value: &PythonMatrix,
	next_value: &PythonMatrix,
	terminated: &PythonMatrix,
	truncated: &PythonMatrix,
	config: &PythonGaeConfig,
) -> PyResult<PythonGaeResult> {
	oa::ml::advantage::gae(
		&reward.inner,
		&value.inner,
		&next_value.inner,
		&terminated.inner,
		&truncated.inner,
		config.inner,
	)
	.map(|inner| PythonGaeResult { inner })
	.map_err(python_error)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonGaeConfig>()?;
	module.add_class::<PythonGaeResult>()?;
	module.add_function(wrap_pyfunction!(ml_advantage_normalize, module)?)?;
	module.add_function(wrap_pyfunction!(ml_advantage_gae, module)?)?;
	Ok(())
}
