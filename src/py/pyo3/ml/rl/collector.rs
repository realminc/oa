use pyo3::prelude::*;

use super::advantage::PythonGaeConfig;

// ── RolloutCollectorConfig ────────────────────────────────────────────────────

/// Fixed categorical collection horizon and sampling policy.
#[pyclass(name = "RolloutCollectorConfig")]
#[derive(Clone, Copy, Default)]
pub(crate) struct PythonRolloutCollectorConfig {
	pub(crate) inner: oa::ml::RolloutCollectorConfig,
}

#[pymethods]
impl PythonRolloutCollectorConfig {
	#[new]
	#[pyo3(signature = (horizon, seed = 0, gae = None))]
	pub fn new(horizon: usize, seed: u64, gae: Option<&PythonGaeConfig>) -> Self {
		Self {
			inner: oa::ml::RolloutCollectorConfig {
				horizon,
				seed,
				gae: gae.map(|g| g.inner).unwrap_or_default(),
			},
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
			"RolloutCollectorConfig(horizon={}, seed={})",
			self.inner.horizon, self.inner.seed,
		)
	}
}

// ── RolloutCollectorMetrics ───────────────────────────────────────────────────

/// Accepted rollout and transition counts.
#[pyclass(name = "RolloutCollectorMetrics")]
#[derive(Clone, Copy, Default)]
pub(crate) struct PythonRolloutCollectorMetrics {
	pub(crate) inner: oa::ml::RolloutCollectorMetrics,
}

#[pymethods]
impl PythonRolloutCollectorMetrics {
	#[getter]
	pub fn collections(&self) -> u64 {
		self.inner.collections
	}

	#[getter]
	pub fn environment_steps(&self) -> u64 {
		self.inner.environment_steps
	}

	#[getter]
	pub fn transitions(&self) -> u64 {
		self.inner.transitions
	}

	pub fn __repr__(&self) -> String {
		format!(
			"RolloutCollectorMetrics(collections={}, env_steps={}, transitions={})",
			self.inner.collections, self.inner.environment_steps, self.inner.transitions,
		)
	}
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonRolloutCollectorConfig>()?;
	module.add_class::<PythonRolloutCollectorMetrics>()?;
	Ok(())
}
