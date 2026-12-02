use pyo3::prelude::*;

use crate::{error::python_error, matrix::PythonMatrix, runtime::PythonRuntime};

use super::autograd::PythonParameter;

fn extract_parameters(params: Vec<PyRef<'_, PythonParameter>>) -> Vec<oa::ml::Parameter> {
	params.iter().map(|p| p.inner.clone()).collect()
}

fn extract_groups(
	groups: Vec<PyRef<'_, PythonParameterGroup>>,
) -> Vec<oa::ml::optim::ParameterGroup> {
	groups.iter().map(|g| g.inner.clone()).collect()
}

// ── ParameterGroup ───────────────────────────────────────────────────────────

/// Named parameter group for differential optimizer treatment.
#[pyclass(name = "ParameterGroup", unsendable)]
pub(crate) struct PythonParameterGroup {
	pub(crate) inner: oa::ml::optim::ParameterGroup,
}

#[pymethods]
impl PythonParameterGroup {
	/// Construct a parameter group with optional `lr_scale`, `weight_decay`, and `frozen`.
	#[new]
	#[pyo3(signature = (name, parameters, lr_scale=1.0, weight_decay=None, frozen=false))]
	pub fn new(
		name: String,
		parameters: Vec<PyRef<'_, PythonParameter>>,
		lr_scale: f32,
		weight_decay: Option<f32>,
		frozen: bool,
	) -> Self {
		let mut group = oa::ml::optim::ParameterGroup::new(name, extract_parameters(parameters))
			.with_lr_scale(lr_scale);
		if let Some(decay) = weight_decay {
			group = group.with_weight_decay(decay);
		}
		if frozen {
			group = group.frozen();
		}
		Self { inner: group }
	}

	#[getter]
	pub fn name(&self) -> &str {
		&self.inner.name
	}

	#[getter]
	pub fn lr_scale(&self) -> f32 {
		self.inner.lr_scale
	}

	#[getter]
	pub fn weight_decay(&self) -> Option<f32> {
		self.inner.weight_decay
	}

	#[getter]
	pub fn frozen(&self) -> bool {
		self.inner.frozen
	}

	pub fn __len__(&self) -> usize {
		self.inner.parameters.len()
	}

	pub fn __repr__(&self) -> String {
		format!(
			"ParameterGroup(name={:?}, count={}, lr_scale={}, weight_decay={:?}, frozen={})",
			self.inner.name,
			self.inner.parameters.len(),
			self.inner.lr_scale,
			self.inner.weight_decay,
			self.inner.frozen
		)
	}
}

/// Clip the combined L2 norm of accumulated `Parameter` gradients in place
/// (supports arbitrary parameter counts beyond the 16-tensor fused kernel limit).
#[pyfunction]
pub(crate) fn ml_clip_parameter_grad_norm(
	parameters: Vec<PyRef<'_, PythonParameter>>,
	max_norm: f32,
) -> PyResult<()> {
	oa::ml::optim::clip_parameter_grad_norm(&extract_parameters(parameters), max_norm)
		.map_err(python_error)
}

// ── Sgd ──────────────────────────────────────────────────────────────────────

/// Stochastic gradient descent over a stable parameter set.
#[pyclass(name = "Sgd", unsendable)]
pub(crate) struct PythonSgd {
	pub(crate) inner: oa::ml::Sgd,
}

#[pymethods]
impl PythonSgd {
	/// Bind SGD to the given parameters.
	#[new]
	#[pyo3(signature = (parameters, learning_rate, momentum=0.0, weight_decay=0.0))]
	pub fn new(
		parameters: Vec<PyRef<'_, PythonParameter>>,
		learning_rate: f32,
		momentum: f32,
		weight_decay: f32,
	) -> PyResult<Self> {
		oa::ml::Sgd::new(
			extract_parameters(parameters),
			learning_rate,
			momentum,
			weight_decay,
		)
		.map(|inner| Self { inner })
		.map_err(python_error)
	}

	/// Bind SGD over named parameter groups with differential lr_scale/weight_decay/frozen settings.
	#[staticmethod]
	#[pyo3(signature = (groups, learning_rate, momentum=0.0, weight_decay=0.0))]
	pub fn new_with_groups(
		groups: Vec<PyRef<'_, PythonParameterGroup>>,
		learning_rate: f32,
		momentum: f32,
		weight_decay: f32,
	) -> PyResult<Self> {
		oa::ml::Sgd::new_with_groups(
			extract_groups(groups),
			learning_rate,
			momentum,
			weight_decay,
		)
		.map(|inner| Self { inner })
		.map_err(python_error)
	}

	/// Discard every accumulated gradient.
	pub fn zero_grad(&self) {
		self.inner.zero_grad();
	}

	/// Record one SGD update step.
	pub fn step(&mut self) -> PyResult<()> {
		self.inner.step().map_err(python_error)
	}

	#[getter]
	pub fn learning_rate(&self) -> f32 {
		self.inner.learning_rate()
	}

	pub fn set_learning_rate(&mut self, lr: f32) -> PyResult<()> {
		self.inner.set_learning_rate(lr).map_err(python_error)
	}

	#[getter]
	pub fn step_count(&self) -> u64 {
		self.inner.step_count()
	}

	pub fn __repr__(&self) -> String {
		format!(
			"Sgd(lr={}, step={})",
			self.inner.learning_rate(),
			self.inner.step_count()
		)
	}
}

// ── Adam ─────────────────────────────────────────────────────────────────────

/// Adam optimizer over a stable parameter set.
#[pyclass(name = "Adam", unsendable)]
pub(crate) struct PythonAdam {
	pub(crate) inner: oa::ml::Adam,
}

#[pymethods]
impl PythonAdam {
	/// Bind Adam with default beta1=0.9, beta2=0.999, epsilon=1e-8.
	#[new]
	#[pyo3(signature = (parameters, learning_rate, beta1=0.9, beta2=0.999, epsilon=1e-8))]
	pub fn new(
		parameters: Vec<PyRef<'_, PythonParameter>>,
		learning_rate: f32,
		beta1: f32,
		beta2: f32,
		epsilon: f32,
	) -> PyResult<Self> {
		oa::ml::Adam::new_with_hyperparameters(
			extract_parameters(parameters),
			learning_rate,
			beta1,
			beta2,
			epsilon,
		)
		.map(|inner| Self { inner })
		.map_err(python_error)
	}

	/// Bind Adam over named parameter groups with differential lr_scale/frozen settings.
	#[staticmethod]
	#[pyo3(signature = (groups, learning_rate, beta1=0.9, beta2=0.999, epsilon=1e-8))]
	pub fn new_with_groups(
		groups: Vec<PyRef<'_, PythonParameterGroup>>,
		learning_rate: f32,
		beta1: f32,
		beta2: f32,
		epsilon: f32,
	) -> PyResult<Self> {
		oa::ml::Adam::new_with_groups(extract_groups(groups), learning_rate, beta1, beta2, epsilon)
			.map(|inner| Self { inner })
			.map_err(python_error)
	}

	/// Discard every accumulated gradient.
	pub fn zero_grad(&self) {
		self.inner.zero_grad();
	}

	/// Record one Adam update step.
	pub fn step(&mut self) -> PyResult<()> {
		self.inner.step().map_err(python_error)
	}

	#[getter]
	pub fn learning_rate(&self) -> f32 {
		self.inner.learning_rate()
	}

	pub fn set_learning_rate(&mut self, lr: f32) -> PyResult<()> {
		self.inner.set_learning_rate(lr).map_err(python_error)
	}

	#[getter]
	pub fn step_count(&self) -> u32 {
		self.inner.step_count()
	}

	pub fn __repr__(&self) -> String {
		format!(
			"Adam(lr={}, step={})",
			self.inner.learning_rate(),
			self.inner.step_count()
		)
	}
}

// ── AdamW ────────────────────────────────────────────────────────────────────

/// AdamW optimizer over a stable parameter set.
#[pyclass(name = "AdamW", unsendable)]
pub(crate) struct PythonAdamW {
	pub(crate) inner: oa::ml::AdamW,
}

#[pymethods]
impl PythonAdamW {
	/// Bind AdamW with default hyperparameters.
	#[new]
	#[pyo3(signature = (parameters, learning_rate, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01))]
	pub fn new(
		parameters: Vec<PyRef<'_, PythonParameter>>,
		learning_rate: f32,
		beta1: f32,
		beta2: f32,
		epsilon: f32,
		weight_decay: f32,
	) -> PyResult<Self> {
		oa::ml::AdamW::new_with_hyperparameters(
			extract_parameters(parameters),
			learning_rate,
			beta1,
			beta2,
			epsilon,
			weight_decay,
		)
		.map(|inner| Self { inner })
		.map_err(python_error)
	}

	/// Bind AdamW over named parameter groups with differential lr_scale/weight_decay/frozen settings.
	#[staticmethod]
	#[pyo3(signature = (groups, learning_rate, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01))]
	pub fn new_with_groups(
		groups: Vec<PyRef<'_, PythonParameterGroup>>,
		learning_rate: f32,
		beta1: f32,
		beta2: f32,
		epsilon: f32,
		weight_decay: f32,
	) -> PyResult<Self> {
		oa::ml::AdamW::new_with_groups(
			extract_groups(groups),
			learning_rate,
			beta1,
			beta2,
			epsilon,
			weight_decay,
		)
		.map(|inner| Self { inner })
		.map_err(python_error)
	}

	/// Discard every accumulated gradient.
	pub fn zero_grad(&self) {
		self.inner.zero_grad();
	}

	/// Record one AdamW update step.
	pub fn step(&mut self) -> PyResult<()> {
		self.inner.step().map_err(python_error)
	}

	/// Bind a device-resident finite flag from `GradScaler.finite_flag()`.
	pub fn set_finite_gate(&mut self, flag: &PythonMatrix) -> PyResult<()> {
		self
			.inner
			.set_finite_gate(&flag.inner)
			.map_err(python_error)
	}

	#[getter]
	pub fn learning_rate(&self) -> f32 {
		self.inner.learning_rate()
	}

	pub fn set_learning_rate(&mut self, lr: f32) -> PyResult<()> {
		self.inner.set_learning_rate(lr).map_err(python_error)
	}

	#[getter]
	pub fn step_count(&self) -> u32 {
		self.inner.step_count()
	}

	pub fn __repr__(&self) -> String {
		format!(
			"AdamW(lr={}, step={})",
			self.inner.learning_rate(),
			self.inner.step_count()
		)
	}
}

// ── Muon ─────────────────────────────────────────────────────────────────────

/// Muon optimizer over a stable parameter set.
#[pyclass(name = "Muon", unsendable)]
pub(crate) struct PythonMuon {
	pub(crate) inner: oa::ml::Muon,
}

#[pymethods]
impl PythonMuon {
	/// Bind Muon with default beta=0.95, weight_decay=0.1, epsilon=1e-7, ns5_iterations=5.
	#[new]
	#[pyo3(signature = (parameters, learning_rate, beta=0.95, weight_decay=0.1, epsilon=1e-7, ns5_iterations=5))]
	pub fn new(
		parameters: Vec<PyRef<'_, PythonParameter>>,
		learning_rate: f32,
		beta: f32,
		weight_decay: f32,
		epsilon: f32,
		ns5_iterations: u32,
	) -> PyResult<Self> {
		oa::ml::Muon::new_with_hyperparameters(
			extract_parameters(parameters),
			learning_rate,
			beta,
			weight_decay,
			epsilon,
			ns5_iterations,
		)
		.map(|inner| Self { inner })
		.map_err(python_error)
	}

	/// Discard every accumulated gradient.
	pub fn zero_grad(&self) {
		self.inner.zero_grad();
	}

	/// Record one Muon update step.
	pub fn step(&mut self) -> PyResult<()> {
		self.inner.step().map_err(python_error)
	}

	#[getter]
	pub fn learning_rate(&self) -> f32 {
		self.inner.learning_rate()
	}

	pub fn set_learning_rate(&mut self, lr: f32) -> PyResult<()> {
		self.inner.set_learning_rate(lr).map_err(python_error)
	}

	#[getter]
	pub fn step_count(&self) -> u64 {
		self.inner.step_count()
	}

	pub fn __repr__(&self) -> String {
		format!(
			"Muon(lr={}, step={})",
			self.inner.learning_rate(),
			self.inner.step_count()
		)
	}
}

// ── GradScaler ───────────────────────────────────────────────────────────────

/// Dynamic gradient scaler for mixed-precision eager and captured training.
#[pyclass(name = "GradScaler", unsendable)]
pub(crate) struct PythonGradScaler {
	pub(crate) inner: oa::ml::optim::GradScaler,
}

#[pymethods]
impl PythonGradScaler {
	/// Construct a dynamic loss scaler (defaults match PyTorch `GradScaler`).
	#[new]
	#[pyo3(signature = (init_scale=65536.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000))]
	pub fn new(
		init_scale: f32,
		growth_factor: f32,
		backoff_factor: f32,
		growth_interval: u64,
	) -> PyResult<Self> {
		oa::ml::optim::GradScaler::with_config(
			init_scale,
			growth_factor,
			backoff_factor,
			growth_interval,
		)
		.map(|inner| Self { inner })
		.map_err(python_error)
	}

	/// Current host-mode loss scale.
	#[getter]
	pub fn scale(&self) -> f32 {
		self.inner.scale()
	}

	/// Multiply `loss` by the current scale on-device.
	pub fn scale_loss(&self, loss: &PythonMatrix) -> PyResult<PythonMatrix> {
		self
			.inner
			.scale_loss(&loss.inner)
			.map(PythonMatrix::wrap)
			.map_err(python_error)
	}

	/// Divide every nonempty parameter gradient by the current scale in place
	/// and return a `[1]` finite-check `Matrix`.
	pub fn unscale_gradients(
		&self,
		parameters: Vec<PyRef<'_, PythonParameter>>,
	) -> PyResult<PythonMatrix> {
		self
			.inner
			.unscale_gradients(&extract_parameters(parameters))
			.map(PythonMatrix::wrap)
			.map_err(python_error)
	}

	/// Apply `optimizer.step()` when `check` is finite; skip and flag backoff otherwise.
	pub fn step_optimizer(
		&mut self,
		optimizer: &Bound<'_, PyAny>,
		check: &PythonMatrix,
	) -> PyResult<bool> {
		if let Ok(mut opt) = optimizer.extract::<PyRefMut<PythonAdamW>>() {
			return self
				.inner
				.step_optimizer(&mut opt.inner, &check.inner)
				.map_err(python_error);
		}
		if let Ok(mut opt) = optimizer.extract::<PyRefMut<PythonSgd>>() {
			return self
				.inner
				.step_optimizer(&mut opt.inner, &check.inner)
				.map_err(python_error);
		}
		if let Ok(mut opt) = optimizer.extract::<PyRefMut<PythonAdam>>() {
			return self
				.inner
				.step_optimizer(&mut opt.inner, &check.inner)
				.map_err(python_error);
		}
		if let Ok(mut opt) = optimizer.extract::<PyRefMut<PythonMuon>>() {
			return self
				.inner
				.step_optimizer(&mut opt.inner, &check.inner)
				.map_err(python_error);
		}
		Err(pyo3::exceptions::PyTypeError::new_err(
			"optimizer must be one of Sgd, Adam, AdamW, or Muon",
		))
	}

	/// Advance host-mode scale growth/backoff after `step_optimizer`.
	pub fn update(&mut self) {
		self.inner.update();
	}

	/// Allocate device-resident scaler state for captured replay.
	#[pyo3(signature = (runtime=None))]
	pub fn prepare_captured(&mut self, runtime: Option<&PythonRuntime>) -> PyResult<()> {
		let runtime = PythonRuntime::resolve(runtime)?;
		self.inner.prepare_captured(&runtime).map_err(python_error)
	}

	/// Return the device-resident finite flag `Matrix` after `prepare_captured`.
	pub fn finite_flag(&self) -> PyResult<PythonMatrix> {
		self
			.inner
			.finite_flag()
			.map(PythonMatrix::wrap)
			.map_err(python_error)
	}

	/// Record the device-side finite gate and scale advance for a captured step.
	pub fn record_finite_gate(&mut self, check: &PythonMatrix) -> PyResult<()> {
		self
			.inner
			.record_finite_gate(&check.inner)
			.map_err(python_error)
	}

	/// Read back the current device-resident scale after `prepare_captured`.
	pub fn device_scale(&self) -> PyResult<f32> {
		self.inner.device_scale().map_err(python_error)
	}

	/// Capture `(scale, growth_tracker)` for `.runstate` persistence.
	pub fn capture_state(&self) -> PyResult<(f32, u64)> {
		self
			.inner
			.capture_state()
			.map(|state| (state.scale, state.growth_tracker))
			.map_err(python_error)
	}

	/// Restore `(scale, growth_tracker)` into host and (when prepared) device state.
	pub fn restore_state(&mut self, scale: f32, growth_tracker: u64) -> PyResult<()> {
		self
			.inner
			.restore_state(oa::ml::optim::GradScalerState {
				scale,
				growth_tracker,
			})
			.map_err(python_error)
	}

	pub fn __repr__(&self) -> String {
		format!("GradScaler(scale={})", self.inner.scale())
	}
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonParameterGroup>()?;
	module.add_class::<PythonSgd>()?;
	module.add_class::<PythonAdam>()?;
	module.add_class::<PythonAdamW>()?;
	module.add_class::<PythonMuon>()?;
	module.add_class::<PythonGradScaler>()?;
	module.add_function(wrap_pyfunction!(ml_clip_parameter_grad_norm, module)?)?;
	// clip_grad_norm is registered by autograd::register (accepts Matrix or Parameter lists).
	Ok(())
}
