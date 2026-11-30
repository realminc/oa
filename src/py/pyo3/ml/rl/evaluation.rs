use pyo3::prelude::*;

// ── PolicyEvaluationConfig ────────────────────────────────────────────────────

/// Fixed deterministic categorical evaluation horizon.
#[pyclass(name = "PolicyEvaluationConfig")]
#[derive(Clone, Copy)]
pub(crate) struct PythonPolicyEvaluationConfig {
	pub(crate) inner: oa::ml::evaluation::PolicyEvaluationConfig,
}

#[pymethods]
impl PythonPolicyEvaluationConfig {
	#[new]
	#[pyo3(signature = (horizon = 1000, seed = 1))]
	pub fn new(horizon: usize, seed: u64) -> Self {
		Self {
			inner: oa::ml::evaluation::PolicyEvaluationConfig { horizon, seed },
		}
	}

	#[getter]
	pub fn horizon(&self) -> usize {
		self.inner.horizon
	}

	#[getter]
	pub fn seed(&self) -> u64 {
		self.inner.seed
	}

	pub fn __repr__(&self) -> String {
		format!(
			"PolicyEvaluationConfig(horizon={}, seed={})",
			self.inner.horizon, self.inner.seed,
		)
	}
}

// ── PolicyEvaluationMetrics ───────────────────────────────────────────────────

/// Completed categorical evaluation telemetry.
#[pyclass(name = "PolicyEvaluationMetrics")]
#[derive(Clone, Copy, Default)]
pub(crate) struct PythonPolicyEvaluationMetrics {
	pub(crate) inner: oa::ml::evaluation::PolicyEvaluationMetrics,
}

#[pymethods]
impl PythonPolicyEvaluationMetrics {
	#[getter]
	pub fn environment_steps(&self) -> u64 {
		self.inner.environment_steps
	}

	#[getter]
	pub fn transitions(&self) -> u64 {
		self.inner.transitions
	}

	#[getter]
	pub fn completed_episodes(&self) -> u64 {
		self.inner.completed_episodes
	}

	#[getter]
	pub fn mean_completed_return(&self) -> f32 {
		self.inner.mean_completed_return
	}

	#[getter]
	pub fn minimum_completed_return(&self) -> f32 {
		self.inner.minimum_completed_return
	}

	#[getter]
	pub fn maximum_completed_return(&self) -> f32 {
		self.inner.maximum_completed_return
	}

	#[getter]
	pub fn terminated_episodes(&self) -> u64 {
		self.inner.terminated_episodes
	}

	#[getter]
	pub fn truncated_episodes(&self) -> u64 {
		self.inner.truncated_episodes
	}

	#[getter]
	pub fn mean_completed_length(&self) -> f32 {
		self.inner.mean_completed_length
	}

	#[getter]
	pub fn maximum_completed_length(&self) -> u64 {
		self.inner.maximum_completed_length
	}

	pub fn __repr__(&self) -> String {
		format!(
			"PolicyEvaluationMetrics(episodes={}, mean_return={:.4})",
			self.inner.completed_episodes, self.inner.mean_completed_return,
		)
	}
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonPolicyEvaluationConfig>()?;
	module.add_class::<PythonPolicyEvaluationMetrics>()?;
	Ok(())
}
