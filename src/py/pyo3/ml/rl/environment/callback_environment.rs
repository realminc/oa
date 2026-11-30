//! Python-caller environment adapter: the recorded-composition bridge.
//!
//! Implements `oa::ml::environment::Environment` by delegating lifecycle
//! recording to a Python object with four methods — `record_reset(seed)`,
//! `record_step(action)`, `record_reset_completed()`, and `observation()` —
//! inside native transactions. Python methods compose
//! dynamics through the matrix operation surface inside the driver-owned
//! transaction; host-mediated stepping is not admitted. The bridge owns
//! transaction discipline through `EnvironmentExecution`, spec validation
//! through the trait's default methods, and observation caching: after every
//! lifecycle callback the current observation handle is re-read from the
//! Python object, so replacement and in-place update patterns both compose.

use pyo3::prelude::*;

use oa::ml::environment::{Environment, EnvironmentExecution};
use oa::ml::{EnvironmentSpec, EnvironmentTransition};
use oa::{Matrix, Result, Runtime};

use crate::error::python_error;
use crate::matrix::PythonMatrix;

/// Rust-side environment session delegating recording to Python callbacks.
pub(crate) struct CallbackEnvironmentCore {
	object: Py<PyAny>,
	runtime: Runtime,
	execution: EnvironmentExecution,
	spec: EnvironmentSpec,
	lanes: u32,
	observation: Matrix,
}

impl CallbackEnvironmentCore {
	/// Construct the bridge around a Python environment object.
	///
	/// The object must expose `observation()` immediately: the initial
	/// observation handle is fetched eagerly so trait reads never cross the
	/// language boundary.
	pub(crate) fn new(
		py: Python<'_>,
		object: Py<PyAny>,
		runtime: Runtime,
		spec: EnvironmentSpec,
		lanes: u32,
	) -> PyResult<Self> {
		if lanes == 0 {
			return Err(python_error(oa::Error::invalid_argument(
				"callback environment requires at least one lane",
			)));
		}
		let execution = EnvironmentExecution::new(&runtime);
		let observation = fetch_observation(py, &object).map_err(python_error)?;
		spec
			.validate_reset(&observation, lanes)
			.map_err(python_error)?;
		check_owner(&runtime, &observation, "observation").map_err(python_error)?;
		Ok(Self {
			object,
			runtime,
			execution,
			spec,
			lanes,
			observation,
		})
	}

	/// Re-read the current observation handle after a lifecycle callback.
	fn refresh_observation(&mut self) -> Result<()> {
		let observation = Python::attach(|py| fetch_observation(py, &self.object))?;
		self.spec.validate_reset(&observation, self.lanes)?;
		check_owner(&self.runtime, &observation, "observation")?;
		self.observation = observation;
		Ok(())
	}
}

fn check_owner(runtime: &Runtime, matrix: &Matrix, field: &str) -> Result<()> {
	if !runtime.owns_matrix(matrix) {
		return Err(oa::Error::invalid_argument(format!(
			"callback environment {field} belongs to a different Runtime"
		)));
	}
	Ok(())
}

/// Call the Python object's `observation()` and unwrap the matrix handle.
fn fetch_observation(py: Python<'_>, object: &Py<PyAny>) -> Result<Matrix> {
	let result = object.call_method0(py, "observation").map_err(|error| {
		oa::Error::invalid_argument(format!("callback observation() failed: {error}"))
	})?;
	let matrix = result
		.extract::<PyRef<'_, PythonMatrix>>(py)
		.map_err(|_| oa::Error::invalid_argument("callback observation() must return an oa.Matrix"))?;
	Ok(matrix.inner.clone())
}

/// Extract one matrix field from a Python step-return tuple by index.
fn tuple_matrix(
	tuple: &Bound<'_, pyo3::types::PyTuple>,
	index: usize,
	field: &str,
) -> Result<Matrix> {
	let item = tuple.get_item(index).map_err(|error| {
		oa::Error::invalid_argument(format!("callback step tuple missing {field}: {error}"))
	})?;
	let matrix = item.extract::<PyRef<'_, PythonMatrix>>().map_err(|_| {
		oa::Error::invalid_argument(format!("callback step {field} must be an oa.Matrix"))
	})?;
	Ok(matrix.inner.clone())
}

impl Environment for CallbackEnvironmentCore {
	fn runtime(&self) -> &Runtime {
		&self.runtime
	}

	fn spec(&self) -> &EnvironmentSpec {
		&self.spec
	}

	fn environments(&self) -> u32 {
		self.lanes
	}

	fn observation(&self) -> &Matrix {
		&self.observation
	}

	fn execution(&self) -> &EnvironmentExecution {
		&self.execution
	}

	fn execution_mut(&mut self) -> &mut EnvironmentExecution {
		&mut self.execution
	}

	fn record_reset(&mut self, seed: u64) -> Result<()> {
		Python::attach(|py| {
			self
				.object
				.call_method1(py, "record_reset", (seed,))
				.map_err(|error| {
					oa::Error::invalid_argument(format!("callback record_reset failed: {error}"))
				})?;
			Ok::<(), oa::Error>(())
		})?;
		self.refresh_observation()
	}

	fn record_step(&mut self, action: &Matrix) -> Result<EnvironmentTransition> {
		check_owner(&self.runtime, action, "action")?;
		let transition = Python::attach(|py| {
			let action_object = Py::new(
				py,
				PythonMatrix {
					inner: action.clone(),
				},
			)
			.map_err(|error| {
				oa::Error::invalid_argument(format!("cannot wrap action matrix: {error}"))
			})?;
			let result = self
				.object
				.call_method1(py, "record_step", (action_object,))
				.map_err(|error| {
					oa::Error::invalid_argument(format!("callback record_step failed: {error}"))
				})?;
			let tuple = result.into_bound(py);
			let tuple = tuple.cast::<pyo3::types::PyTuple>().map_err(|_| {
				oa::Error::invalid_argument("callback record_step must return a five-matrix tuple")
			})?;
			if tuple.len() != 5 {
				return Err(oa::Error::invalid_argument(
					"callback record_step must return a five-matrix tuple",
				));
			}
			let transition_observation = tuple_matrix(tuple, 0, "transition_observation")?;
			let next_observation = tuple_matrix(tuple, 1, "next_observation")?;
			let reward = tuple_matrix(tuple, 2, "reward")?;
			let terminated = tuple_matrix(tuple, 3, "terminated")?;
			let truncated = tuple_matrix(tuple, 4, "truncated")?;
			Ok::<_, oa::Error>((
				transition_observation,
				next_observation,
				reward,
				terminated,
				truncated,
			))
		})?;
		for (matrix, field) in [
			(&transition.0, "transition_observation"),
			(&transition.1, "next_observation"),
			(&transition.2, "reward"),
			(&transition.3, "terminated"),
			(&transition.4, "truncated"),
		] {
			check_owner(&self.runtime, matrix, field)?;
		}
		self.refresh_observation()?;
		Ok(EnvironmentTransition::new(
			transition.0,
			transition.1,
			transition.2,
			transition.3,
			transition.4,
		))
	}

	fn record_reset_completed(&mut self) -> Result<()> {
		Python::attach(|py| {
			self
				.object
				.call_method0(py, "record_reset_completed")
				.map_err(|error| {
					oa::Error::invalid_argument(format!("callback record_reset_completed failed: {error}"))
				})?;
			Ok::<(), oa::Error>(())
		})?;
		self.refresh_observation()
	}
}

// ── pyclass surface ───────────────────────────────────────────────────────────

/// Python-caller environment adapter.
///
/// Wrap a Python object implementing the four callback methods into the
/// native environment session contract, so Python-authored vectorized
/// dynamics compose with the native training drivers.
#[pyclass(name = "CallbackEnvironment", unsendable)]
pub(crate) struct PythonCallbackEnvironment {
	pub(crate) core: CallbackEnvironmentCore,
}

#[pymethods]
impl PythonCallbackEnvironment {
	/// Construct the adapter.
	///
	/// `obj` must implement `record_reset(seed)`, `record_step(action)`,
	/// `record_reset_completed()`, and `observation()` over batch-shaped
	/// device matrices.
	#[new]
	pub fn new(
		py: Python<'_>,
		obj: Py<PyAny>,
		runtime: &crate::runtime::PythonRuntime,
		spec: &crate::ml::rl::environment::PythonEnvironmentSpec,
		lanes: u32,
	) -> PyResult<Self> {
		let core =
			CallbackEnvironmentCore::new(py, obj, runtime.inner.clone(), spec.inner.clone(), lanes)?;
		Ok(Self { core })
	}

	/// Record a full environment reset and submit it, blocking for
	/// completion. Convenience parity with the native lifecycle for direct
	/// use; drivers own transaction discipline during training.
	pub fn reset(&mut self, seed: u64) -> PyResult<()> {
		let core = &mut self.core;
		core.reset(seed).map_err(python_error)?;
		let event = core.submit().map_err(python_error)?;
		core.wait(&event).map_err(python_error)
	}

	/// Record one step and submit it, blocking for completion, returning the
	/// transition as a tuple of five matrices.
	pub fn step<'py>(
		&mut self,
		py: Python<'py>,
		action: &PythonMatrix,
	) -> PyResult<Bound<'py, PyAny>> {
		let transition = {
			let core = &mut self.core;
			let transition = core.step(&action.inner).map_err(python_error)?;
			let event = core.submit().map_err(python_error)?;
			core.wait(&event).map_err(python_error)?;
			transition
		};
		let wrap = |matrix: Matrix| -> PyResult<Py<PyAny>> {
			Ok(
				Py::new(py, PythonMatrix { inner: matrix })?
					.into_pyobject(py)?
					.unbind()
					.into(),
			)
		};
		Ok(
			(
				wrap(transition.observation().clone())?,
				wrap(transition.next_observation().clone())?,
				wrap(transition.reward().clone())?,
				wrap(transition.terminated().clone())?,
				wrap(transition.truncated().clone())?,
			)
				.into_pyobject(py)?
				.into_any(),
		)
	}

	/// Record the completed-lane reset without submitting; the next step or
	/// reset submission carries it.
	pub fn reset_completed(&mut self) -> PyResult<()> {
		let core = &mut self.core;
		core.reset_completed().map_err(python_error)
	}

	/// Read the current observation matrix.
	pub fn observation(&self) -> PythonMatrix {
		PythonMatrix {
			inner: self.core.observation().clone(),
		}
	}

	/// Close the environment session, waiting for pending completion.
	pub fn close(&mut self) -> PyResult<()> {
		let core = &mut self.core;
		core.close().map_err(python_error)
	}
}
