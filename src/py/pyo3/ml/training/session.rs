use pyo3::{
	exceptions::{PyTypeError, PyValueError},
	prelude::*,
	types::{PyBool, PyFloat, PyInt, PyString},
};

use crate::error::python_error;

// ── Value conversions ─────────────────────────────────────────────────────────

pub(crate) fn py_to_training_value(value: &Bound<'_, PyAny>) -> PyResult<oa::ml::TrainingValue> {
	if value.is_none() {
		return Ok(oa::ml::TrainingValue::Empty);
	}
	if value.is_instance_of::<PyBool>() {
		return Ok(oa::ml::TrainingValue::Boolean(value.extract::<bool>()?));
	}
	if value.is_instance_of::<PyInt>() {
		return Ok(oa::ml::TrainingValue::Integer(value.extract::<i64>()?));
	}
	if value.is_instance_of::<PyFloat>() {
		return Ok(oa::ml::TrainingValue::Float(value.extract::<f64>()?));
	}
	if value.is_instance_of::<PyString>() {
		return Ok(oa::ml::TrainingValue::String(value.extract::<String>()?));
	}
	Err(PyTypeError::new_err(
		"training session value must be None, bool, int, float, or str",
	))
}

pub(crate) fn training_value_to_py(
	py: Python<'_>,
	value: &oa::ml::TrainingValue,
) -> PyResult<Py<PyAny>> {
	Ok(match value {
		oa::ml::TrainingValue::Empty => py.None(),
		oa::ml::TrainingValue::Boolean(v) => v.into_pyobject(py)?.to_owned().into_any().unbind(),
		oa::ml::TrainingValue::Integer(v) => v.into_pyobject(py)?.into_any().unbind(),
		oa::ml::TrainingValue::Float(v) => v.into_pyobject(py)?.into_any().unbind(),
		oa::ml::TrainingValue::String(v) => v.into_pyobject(py)?.into_any().unbind(),
	})
}

pub(crate) fn parse_value_kind(kind: &str) -> PyResult<oa::ml::TrainingValueKind> {
	match kind.to_ascii_lowercase().as_str() {
		"empty" | "none" => Ok(oa::ml::TrainingValueKind::Empty),
		"bool" | "boolean" => Ok(oa::ml::TrainingValueKind::Boolean),
		"int" | "integer" => Ok(oa::ml::TrainingValueKind::Integer),
		"float" => Ok(oa::ml::TrainingValueKind::Float),
		"str" | "string" => Ok(oa::ml::TrainingValueKind::String),
		_ => Err(PyValueError::new_err(format!(
			"unknown training value kind {kind:?}; expected 'empty', 'bool', 'int', 'float', or 'str'"
		))),
	}
}

pub(crate) fn parse_parameter_class(cls: &str) -> PyResult<oa::ml::TrainingParameterClass> {
	match cls.to_ascii_lowercase().as_str() {
		"hot" | "safe_point" => Ok(oa::ml::TrainingParameterClass::Hot),
		"recapture" => Ok(oa::ml::TrainingParameterClass::Recapture),
		"rebuild" => Ok(oa::ml::TrainingParameterClass::Rebuild),
		"immutable" => Ok(oa::ml::TrainingParameterClass::Immutable),
		_ => Err(PyValueError::new_err(format!(
			"unknown training parameter class {cls:?}; expected 'hot', 'recapture', 'rebuild', or 'immutable'"
		))),
	}
}

// ── TrainingState ─────────────────────────────────────────────────────────────

/// Live state of an attached training lifecycle.
#[pyclass(name = "TrainingState", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PythonTrainingState {
	Running = 0,
	Paused = 1,
	Stopping = 2,
	Completed = 3,
	Failed = 4,
}

impl From<oa::ml::TrainingState> for PythonTrainingState {
	fn from(value: oa::ml::TrainingState) -> Self {
		match value {
			oa::ml::TrainingState::Running => PythonTrainingState::Running,
			oa::ml::TrainingState::Paused => PythonTrainingState::Paused,
			oa::ml::TrainingState::Stopping => PythonTrainingState::Stopping,
			oa::ml::TrainingState::Completed => PythonTrainingState::Completed,
			oa::ml::TrainingState::Failed => PythonTrainingState::Failed,
		}
	}
}

// ── TrainingCommandDisposition & TrainingCommandResult ────────────────────────

/// Whether a processed session command mutated the training lifecycle.
#[pyclass(name = "TrainingCommandDisposition", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PythonTrainingCommandDisposition {
	Applied = 0,
	Rejected = 1,
}

impl From<oa::ml::TrainingCommandDisposition> for PythonTrainingCommandDisposition {
	fn from(value: oa::ml::TrainingCommandDisposition) -> Self {
		match value {
			oa::ml::TrainingCommandDisposition::Applied => Self::Applied,
			oa::ml::TrainingCommandDisposition::Rejected => Self::Rejected,
		}
	}
}

/// Outcome recorded when one session command is evaluated at a safe point.
#[pyclass(name = "TrainingCommandResult")]
#[derive(Clone)]
pub(crate) struct PythonTrainingCommandResult {
	inner: oa::ml::TrainingCommandResult,
}

#[pymethods]
impl PythonTrainingCommandResult {
	#[getter]
	pub fn sequence(&self) -> u64 {
		self.inner.sequence
	}

	#[getter]
	pub fn revision(&self) -> u64 {
		self.inner.revision
	}

	#[getter]
	pub fn disposition(&self) -> PythonTrainingCommandDisposition {
		self.inner.disposition.into()
	}

	#[getter]
	pub fn applied(&self) -> bool {
		self.inner.disposition == oa::ml::TrainingCommandDisposition::Applied
	}

	#[getter]
	pub fn rejected(&self) -> bool {
		self.inner.disposition == oa::ml::TrainingCommandDisposition::Rejected
	}

	#[getter]
	pub fn state(&self) -> PythonTrainingState {
		self.inner.state.into()
	}

	#[getter]
	pub fn error_message(&self) -> Option<String> {
		self
			.inner
			.error
			.as_ref()
			.map(|error| error.message().to_owned())
	}

	pub fn __repr__(&self) -> String {
		format!(
			"TrainingCommandResult(seq={}, rev={}, disposition={:?}, state={:?})",
			self.inner.sequence, self.inner.revision, self.inner.disposition, self.inner.state,
		)
	}
}

// ── TrainingSessionSnapshot ───────────────────────────────────────────────────

/// Point-in-time evidence published by one training step.
#[pyclass(name = "TrainingSessionSnapshot")]
#[derive(Clone)]
pub(crate) struct PythonTrainingSessionSnapshot {
	inner: oa::ml::TrainingSessionSnapshot,
}

#[pymethods]
impl PythonTrainingSessionSnapshot {
	#[getter]
	pub fn revision(&self) -> u64 {
		self.inner.revision
	}

	#[getter]
	pub fn state(&self) -> PythonTrainingState {
		self.inner.state.into()
	}

	#[getter]
	pub fn step(&self) -> u64 {
		self.inner.step
	}

	#[getter]
	pub fn epoch(&self) -> u64 {
		self.inner.epoch
	}

	#[getter]
	pub fn learning_rate(&self) -> f32 {
		self.inner.learning_rate
	}

	#[getter]
	pub fn loss(&self) -> f32 {
		self.inner.loss
	}

	#[getter]
	pub fn gpu_ms(&self) -> f64 {
		self.inner.gpu_ms
	}

	#[getter]
	pub fn wall_ms(&self) -> f64 {
		self.inner.wall_ms
	}

	/// Additional named scalar metrics as a list of (name, value) pairs.
	pub fn metrics(&self) -> Vec<(String, f64)> {
		self
			.inner
			.metrics
			.iter()
			.map(|m| (m.name.clone(), m.value))
			.collect()
	}

	pub fn __repr__(&self) -> String {
		format!(
			"TrainingSessionSnapshot(step={}, epoch={}, loss={:.4}, lr={:.2e})",
			self.inner.step, self.inner.epoch, self.inner.loss, self.inner.learning_rate,
		)
	}
}

// ── TrainingSessionConfig ─────────────────────────────────────────────────────

/// Configuration for one training session handle.
#[pyclass(name = "TrainingSessionConfig")]
#[derive(Clone)]
pub(crate) struct PythonTrainingSessionConfig {
	pub(crate) inner: oa::ml::TrainingSessionConfig,
}

#[pymethods]
impl PythonTrainingSessionConfig {
	#[new]
	#[pyo3(signature = (command_capacity = 64, result_capacity = 128, snapshot_capacity = 32))]
	pub fn new(command_capacity: usize, result_capacity: usize, snapshot_capacity: usize) -> Self {
		Self {
			inner: oa::ml::TrainingSessionConfig {
				command_capacity,
				result_capacity,
				snapshot_capacity,
			},
		}
	}

	#[getter]
	pub fn command_capacity(&self) -> usize {
		self.inner.command_capacity
	}

	#[getter]
	pub fn result_capacity(&self) -> usize {
		self.inner.result_capacity
	}

	#[getter]
	pub fn snapshot_capacity(&self) -> usize {
		self.inner.snapshot_capacity
	}

	pub fn __repr__(&self) -> String {
		format!(
			"TrainingSessionConfig(cmd={}, result={}, snapshot={})",
			self.inner.command_capacity, self.inner.result_capacity, self.inner.snapshot_capacity,
		)
	}
}

// ── TrainingSession ───────────────────────────────────────────────────────────

/// Cloneable, thread-safe command and observation handle for one training loop.
#[pyclass(name = "TrainingSession")]
#[derive(Clone)]
pub(crate) struct PythonTrainingSession {
	pub(crate) inner: oa::ml::TrainingSession,
}

#[pymethods]
impl PythonTrainingSession {
	/// Construct an unattached live-control handle.
	#[new]
	#[pyo3(signature = (config = None))]
	pub fn new(config: Option<&PythonTrainingSessionConfig>) -> Self {
		let cfg = config.map(|c| c.inner).unwrap_or_default();
		Self {
			inner: oa::ml::TrainingSession::new(cfg),
		}
	}

	/// Enqueue a pause request.
	#[pyo3(signature = (expected_revision = 0))]
	pub fn pause(&self, expected_revision: u64) -> PyResult<u64> {
		self.inner.pause(expected_revision).map_err(python_error)
	}

	/// Enqueue a resume request.
	#[pyo3(signature = (expected_revision = 0))]
	pub fn resume(&self, expected_revision: u64) -> PyResult<u64> {
		self.inner.resume(expected_revision).map_err(python_error)
	}

	/// Enqueue a stop request.
	#[pyo3(signature = (expected_revision = 0))]
	pub fn stop(&self, expected_revision: u64) -> PyResult<u64> {
		self.inner.stop(expected_revision).map_err(python_error)
	}

	/// Enqueue a checkpoint request.
	#[pyo3(signature = (expected_revision = 0))]
	pub fn checkpoint(&self, expected_revision: u64) -> PyResult<u64> {
		self
			.inner
			.checkpoint(expected_revision)
			.map_err(python_error)
	}

	/// Enqueue an evaluation request.
	#[pyo3(signature = (expected_revision = 0))]
	pub fn evaluate(&self, expected_revision: u64) -> PyResult<u64> {
		self.inner.evaluate(expected_revision).map_err(python_error)
	}

	/// Enqueue a parameter recapture request.
	#[pyo3(signature = (expected_revision = 0))]
	pub fn request_recapture(&self, expected_revision: u64) -> PyResult<u64> {
		self
			.inner
			.request_recapture(expected_revision)
			.map_err(python_error)
	}

	/// Enqueue an application-owned rebuild request (applied only while paused).
	#[pyo3(signature = (value = None, expected_revision = 0))]
	pub fn request_rebuild(
		&self,
		value: Option<&Bound<'_, PyAny>>,
		expected_revision: u64,
	) -> PyResult<u64> {
		let payload = match value {
			Some(v) => py_to_training_value(v)?,
			None => oa::ml::TrainingValue::Empty,
		};
		self
			.inner
			.request_rebuild(payload, expected_revision)
			.map_err(python_error)
	}

	/// Enqueue a typed parameter update (built-in `"learning_rate"` or registered parameter).
	#[pyo3(signature = (name, value, expected_revision = 0))]
	pub fn set_parameter(
		&self,
		name: &str,
		value: &Bound<'_, PyAny>,
		expected_revision: u64,
	) -> PyResult<u64> {
		let typed = py_to_training_value(value)?;
		self
			.inner
			.set_parameter(name, typed, expected_revision)
			.map_err(python_error)
	}

	/// Return the most recently cached value of a registered parameter, or `None` if unknown.
	pub fn parameter(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyAny>>> {
		self
			.inner
			.parameter(name)
			.map(|value| training_value_to_py(py, &value))
			.transpose()
	}

	/// Publish or replace a named finite scalar for subsequent snapshots.
	pub fn publish_metric(&self, name: &str, value: f64) {
		self.inner.publish_metric(name, value);
	}

	/// Return the current live state.
	pub fn state(&self) -> PythonTrainingState {
		self.inner.state().into()
	}

	/// Return the current optimistic-concurrency revision.
	pub fn revision(&self) -> u64 {
		self.inner.revision()
	}

	/// Return the combined current state snapshot.
	pub fn current_snapshot(&self) -> PythonTrainingSessionSnapshot {
		PythonTrainingSessionSnapshot {
			inner: self.inner.current_snapshot(),
		}
	}

	/// Return the latest published lifecycle snapshot, or None.
	pub fn latest_snapshot(&self) -> Option<PythonTrainingSessionSnapshot> {
		self
			.inner
			.latest_snapshot()
			.map(|inner| PythonTrainingSessionSnapshot { inner })
	}

	/// Return retained command results with sequence strictly greater than `sequence`.
	#[pyo3(signature = (sequence = 0))]
	pub fn results_after(&self, sequence: u64) -> Vec<PythonTrainingCommandResult> {
		self
			.inner
			.results_after(sequence)
			.into_iter()
			.map(|inner| PythonTrainingCommandResult { inner })
			.collect()
	}

	/// Return command results not previously consumed through this convenience cursor.
	pub fn take_results(&self) -> Vec<PythonTrainingCommandResult> {
		self
			.inner
			.take_results()
			.into_iter()
			.map(|inner| PythonTrainingCommandResult { inner })
			.collect()
	}

	pub fn __repr__(&self) -> String {
		format!(
			"TrainingSession(state={:?}, revision={})",
			self.inner.state(),
			self.inner.revision(),
		)
	}
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonTrainingState>()?;
	module.add_class::<PythonTrainingCommandDisposition>()?;
	module.add_class::<PythonTrainingCommandResult>()?;
	module.add_class::<PythonTrainingSessionSnapshot>()?;
	module.add_class::<PythonTrainingSessionConfig>()?;
	module.add_class::<PythonTrainingSession>()?;
	Ok(())
}
