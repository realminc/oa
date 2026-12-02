use pyo3::prelude::*;

use crate::{error::python_error, runtime::PythonRuntime};

/// Exact-resume training-loop position committed beside an incremental
/// checkpoint.
#[pyclass(name = "RunState")]
#[derive(Clone)]
pub(crate) struct PythonRunState {
	pub(crate) inner: oa::ml::RunState,
}

#[pymethods]
impl PythonRunState {
	#[new]
	#[pyo3(signature = (
		epoch,
		loader_cursor,
		scale = None,
		growth_tracker = None,
		*,
		rng_states = None,
		best_metric = None,
		best_epoch = None,
		early_stopping_best = None,
		early_stopping_bad_epochs = None
	))]
	#[allow(clippy::too_many_arguments)]
	pub fn new(
		epoch: u64,
		loader_cursor: i64,
		scale: Option<f32>,
		growth_tracker: Option<u64>,
		rng_states: Option<Vec<(String, u64)>>,
		best_metric: Option<f64>,
		best_epoch: Option<u64>,
		early_stopping_best: Option<f64>,
		early_stopping_bad_epochs: Option<u64>,
	) -> PyResult<Self> {
		let scaler = scale.map(|scale| oa::ml::optim::GradScalerState {
			scale,
			growth_tracker: growth_tracker.unwrap_or(0),
		});
		let checkpoint = match (best_metric, best_epoch) {
			(Some(best_metric), best_epoch) => Some(oa::ml::CheckpointCriteriaState {
				best_metric,
				best_epoch,
			}),
			(None, Some(_)) => {
				return Err(pyo3::exceptions::PyValueError::new_err(
					"best_epoch requires best_metric",
				));
			}
			(None, None) => None,
		};
		let early_stopping = match (early_stopping_best, early_stopping_bad_epochs) {
			(Some(best), bad_epochs) => Some(oa::ml::EarlyStoppingState {
				best,
				bad_epochs: bad_epochs.unwrap_or(0),
			}),
			(None, Some(_)) => {
				return Err(pyo3::exceptions::PyValueError::new_err(
					"early_stopping_bad_epochs requires early_stopping_best",
				));
			}
			(None, None) => None,
		};
		let rng_states = rng_states
			.unwrap_or_default()
			.into_iter()
			.map(|(path, draw)| oa::ml::RngStreamPosition { path, draw })
			.collect();
		Ok(Self {
			inner: oa::ml::RunState {
				epoch,
				loader_cursor,
				scaler,
				rng_states,
				checkpoint,
				early_stopping,
			},
		})
	}

	#[getter]
	pub fn epoch(&self) -> u64 {
		self.inner.epoch
	}

	#[getter]
	pub fn loader_cursor(&self) -> i64 {
		self.inner.loader_cursor
	}

	#[getter]
	pub fn scale(&self) -> Option<f32> {
		self.inner.scaler.map(|scaler| scaler.scale)
	}

	#[getter]
	pub fn growth_tracker(&self) -> Option<u64> {
		self.inner.scaler.map(|scaler| scaler.growth_tracker)
	}

	#[getter]
	pub fn rng_states(&self) -> Vec<(String, u64)> {
		self
			.inner
			.rng_states
			.iter()
			.map(|entry| (entry.path.clone(), entry.draw))
			.collect()
	}

	#[getter]
	pub fn best_metric(&self) -> Option<f64> {
		self.inner.checkpoint.map(|criteria| criteria.best_metric)
	}

	#[getter]
	pub fn best_epoch(&self) -> Option<u64> {
		self
			.inner
			.checkpoint
			.and_then(|criteria| criteria.best_epoch)
	}

	#[getter]
	pub fn early_stopping_best(&self) -> Option<f64> {
		self.inner.early_stopping.map(|state| state.best)
	}

	#[getter]
	pub fn early_stopping_bad_epochs(&self) -> Option<u64> {
		self.inner.early_stopping.map(|state| state.bad_epochs)
	}

	pub fn __repr__(&self) -> String {
		format!(
			"RunState(epoch={}, cursor={}, scaler={:?}, rng_streams={}, checkpoint={:?}, early_stopping={:?})",
			self.inner.epoch,
			self.inner.loader_cursor,
			self.inner.scaler,
			self.inner.rng_states.len(),
			self.inner.checkpoint,
			self.inner.early_stopping,
		)
	}
}

/// Filesystem and metric policy for checkpointing.
#[pyclass(name = "CheckpointManagerConfig")]
#[derive(Clone)]
pub(crate) struct PythonCheckpointManagerConfig {
	pub(crate) inner: oa::ml::CheckpointManagerConfig,
}

#[pymethods]
impl PythonCheckpointManagerConfig {
	/// Construct with the OA defaults.
	#[new]
	#[pyo3(
		signature = (
			directory = "var/model/dev",
			model_name = "Module",
			context = "",
			max_keep = 5,
			save_best = true,
			metric_name = "loss",
			lower_is_better = true,
		)
	)]
	pub fn new(
		directory: &str,
		model_name: &str,
		context: &str,
		max_keep: usize,
		save_best: bool,
		metric_name: &str,
		lower_is_better: bool,
	) -> Self {
		Self {
			inner: oa::ml::CheckpointManagerConfig {
				directory: directory.into(),
				model_name: model_name.to_owned(),
				context: context.to_owned(),
				max_keep,
				save_best,
				metric_name: metric_name.to_owned(),
				lower_is_better,
			},
		}
	}

	#[getter]
	pub fn directory(&self) -> String {
		self.inner.directory.to_string_lossy().into_owned()
	}

	#[getter]
	pub fn model_name(&self) -> &str {
		&self.inner.model_name
	}

	#[getter]
	pub fn context(&self) -> &str {
		&self.inner.context
	}

	#[getter]
	pub fn max_keep(&self) -> usize {
		self.inner.max_keep
	}

	#[getter]
	pub fn save_best(&self) -> bool {
		self.inner.save_best
	}

	#[getter]
	pub fn metric_name(&self) -> &str {
		&self.inner.metric_name
	}

	#[getter]
	pub fn lower_is_better(&self) -> bool {
		self.inner.lower_is_better
	}

	pub fn __repr__(&self) -> String {
		format!(
			"CheckpointManagerConfig(model={:?}, metric={:?}, max_keep={})",
			self.inner.model_name, self.inner.metric_name, self.inner.max_keep,
		)
	}
}

// ── CheckpointManager ─────────────────────────────────────────────────────────

/// Stateful checkpoint selection and bounded incremental-retention policy.
///
/// The runtime is kept alive via a `Py<PythonRuntime>` handle; an internal raw
/// pointer satisfies `CheckpointManager<'runtime>`.  The runtime object must not
/// be dropped while this manager is alive — normal Python reference counting
/// ensures this when you keep it as a local or attribute.
#[pyclass(name = "CheckpointManager", unsendable)]
pub(crate) struct PythonCheckpointManager {
	// Keep the runtime allocation alive.
	_runtime: Py<PythonRuntime>,
	// 'static is sound because _runtime pins the allocation.
	pub(crate) inner: oa::ml::CheckpointManager<'static>,
}

#[pymethods]
impl PythonCheckpointManager {
	/// Construct and validate the manager.
	#[new]
	#[pyo3(signature = (config, runtime=None))]
	pub fn new(
		py: Python<'_>,
		config: &PythonCheckpointManagerConfig,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<Self> {
		let runtime = PythonRuntime::resolve_owned(py, runtime)?;
		let cfg = config.inner.clone();
		let eng = runtime.bind(py).borrow();
		// SAFETY: _runtime keeps the allocation alive for the lifetime of this struct.
		let runtime_ref: &'static oa::Runtime = unsafe { &*(&eng.inner as *const oa::Runtime) };
		let inner = oa::ml::CheckpointManager::new(runtime_ref, cfg).map_err(python_error)?;
		drop(eng);
		Ok(Self {
			_runtime: runtime,
			inner,
		})
	}

	/// Return the directory containing master and incremental checkpoints.
	pub fn model_directory(&self) -> String {
		self.inner.model_directory().to_string_lossy().into_owned()
	}

	/// Return the incremental checkpoint directory.
	pub fn incremental_directory(&self) -> String {
		self
			.inner
			.incremental_directory()
			.to_string_lossy()
			.into_owned()
	}

	/// Return the master/best checkpoint path.
	pub fn master_path(&self) -> String {
		self.inner.master_path().to_string_lossy().into_owned()
	}

	/// Return whether `metric` improves the currently retained best value.
	pub fn is_better(&self, metric: f64) -> bool {
		self.inner.is_better(metric)
	}

	/// Return the best metric admitted in this manager session.
	#[getter]
	pub fn best_metric(&self) -> f64 {
		self.inner.best_metric()
	}

	/// Restore historical best-metric selection state from a `.runstate` companion.
	pub fn restore_best_metric(&mut self, best_metric: f64) -> PyResult<()> {
		self
			.inner
			.restore_best_metric(best_metric)
			.map_err(python_error)
	}

	/// Return the configured metric name.
	#[getter]
	pub fn metric_name(&self) -> &str {
		self.inner.metric_name()
	}

	/// Save an incremental checkpoint and update the master file on improvement.
	///
	/// `model` may be any recognized `Module` type.
	/// `optimizer` may be `Sgd`, `Adam`, `AdamW`, or `Muon`.
	/// Returns `True` when the metric improved and the master was updated.
	pub fn maybe_save(
		&mut self,
		py: Python<'_>,
		model: &Bound<'_, PyAny>,
		optimizer: &Bound<'_, PyAny>,
		step: u64,
		metric: f64,
		force: bool,
	) -> PyResult<bool> {
		with_module_shared_opt(model, optimizer, py, |m, opt| {
			self.inner.maybe_save(m, opt, step, metric, force)
		})
	}

	/// Save a resumable incremental checkpoint without changing best selection.
	///
	/// Returns the path of the written checkpoint file.
	pub fn save_incremental(
		&mut self,
		py: Python<'_>,
		model: &Bound<'_, PyAny>,
		optimizer: &Bound<'_, PyAny>,
		step: u64,
		metric: f64,
		metric_name: Option<&str>,
	) -> PyResult<String> {
		with_module_shared_opt(model, optimizer, py, |m, opt| {
			self
				.inner
				.save_incremental(m, opt, step, metric, metric_name)
				.map(|p| p.to_string_lossy().into_owned())
		})
	}

	/// Restore the master/best checkpoint into existing owners.
	pub fn load_best_into(
		&self,
		py: Python<'_>,
		model: &Bound<'_, PyAny>,
		optimizer: &Bound<'_, PyAny>,
	) -> PyResult<()> {
		with_module_mut_opt(model, optimizer, py, |m, opt| {
			self.inner.load_best_into(m, opt)
		})
	}

	/// Restore the highest-step incremental checkpoint. Returns the restored step.
	pub fn load_latest_into(
		&self,
		py: Python<'_>,
		model: &Bound<'_, PyAny>,
		optimizer: &Bound<'_, PyAny>,
	) -> PyResult<u64> {
		with_module_mut_opt(model, optimizer, py, |m, opt| {
			self.inner.load_latest_into(m, opt)
		})
	}

	/// Load the run state committed beside the latest incremental checkpoint.
	pub fn load_latest_run_state(&self) -> PyResult<PythonRunState> {
		self
			.inner
			.load_latest_run_state()
			.map(|inner| PythonRunState { inner })
			.map_err(python_error)
	}

	/// Restore the latest incremental state and recover best-metric history.
	/// Returns the restored step.
	pub fn resume_latest_into(
		&mut self,
		py: Python<'_>,
		model: &Bound<'_, PyAny>,
		optimizer: &Bound<'_, PyAny>,
	) -> PyResult<u64> {
		with_module_mut_opt(model, optimizer, py, |m, opt| {
			self.inner.resume_latest_into(m, opt)
		})
	}

	pub fn __repr__(&self) -> String {
		format!(
			"CheckpointManager(metric={:?}, best={:.6})",
			self.inner.metric_name(),
			self.inner.best_metric(),
		)
	}
}

// ── Combined module + shared-optimizer dispatch ───────────────────────────────

fn dispatch_shared_opt<R>(
	m_ref: &dyn oa::ml::Module,
	optimizer: &Bound<'_, PyAny>,
	f: impl FnOnce(&dyn oa::ml::Module, &dyn oa::ml::CheckpointOptimizer) -> oa::Result<R>,
) -> PyResult<R> {
	use super::optim::{PythonAdam, PythonAdamW, PythonMuon, PythonSgd};
	if let Ok(o) = optimizer.extract::<PyRef<PythonAdamW>>() {
		return f(m_ref, &o.inner).map_err(python_error);
	}
	if let Ok(o) = optimizer.extract::<PyRef<PythonAdam>>() {
		return f(m_ref, &o.inner).map_err(python_error);
	}
	if let Ok(o) = optimizer.extract::<PyRef<PythonSgd>>() {
		return f(m_ref, &o.inner).map_err(python_error);
	}
	if let Ok(o) = optimizer.extract::<PyRef<PythonMuon>>() {
		return f(m_ref, &o.inner).map_err(python_error);
	}
	Err(pyo3::exceptions::PyTypeError::new_err(
		"optimizer must be one of Sgd, Adam, AdamW, or Muon",
	))
}

fn dispatch_mut_opt<R>(
	m_ref: &dyn oa::ml::Module,
	optimizer: &Bound<'_, PyAny>,
	f: impl FnOnce(&dyn oa::ml::Module, &mut dyn oa::ml::CheckpointOptimizer) -> oa::Result<R>,
) -> PyResult<R> {
	use super::optim::{PythonAdam, PythonAdamW, PythonMuon, PythonSgd};
	if let Ok(mut o) = optimizer.extract::<PyRefMut<PythonAdamW>>() {
		return f(m_ref, &mut o.inner).map_err(python_error);
	}
	if let Ok(mut o) = optimizer.extract::<PyRefMut<PythonAdam>>() {
		return f(m_ref, &mut o.inner).map_err(python_error);
	}
	if let Ok(mut o) = optimizer.extract::<PyRefMut<PythonSgd>>() {
		return f(m_ref, &mut o.inner).map_err(python_error);
	}
	if let Ok(mut o) = optimizer.extract::<PyRefMut<PythonMuon>>() {
		return f(m_ref, &mut o.inner).map_err(python_error);
	}
	Err(pyo3::exceptions::PyTypeError::new_err(
		"optimizer must be one of Sgd, Adam, AdamW, or Muon",
	))
}

fn with_module_shared_opt<R>(
	model: &Bound<'_, PyAny>,
	optimizer: &Bound<'_, PyAny>,
	py: Python<'_>,
	f: impl FnOnce(&dyn oa::ml::Module, &dyn oa::ml::CheckpointOptimizer) -> oa::Result<R>,
) -> PyResult<R> {
	use super::{
		checkpoint_fns::build_module_bridge, rl::actor_critic::PythonCategoricalActorCritic,
	};
	let _ = py;
	if let Ok(m) = model.extract::<PyRef<PythonCategoricalActorCritic>>() {
		return dispatch_shared_opt(&m.inner, optimizer, f);
	}
	if let Some(bridge) = build_module_bridge(model)? {
		return dispatch_shared_opt(&bridge, optimizer, f);
	}
	Err(pyo3::exceptions::PyTypeError::new_err(
		"model must be a recognized Module, an object with all_parameters(), or a list of Parameters",
	))
}

// ── Combined module + mut-optimizer dispatch ─────────────────────────────────

fn with_module_mut_opt<R>(
	model: &Bound<'_, PyAny>,
	optimizer: &Bound<'_, PyAny>,
	py: Python<'_>,
	f: impl FnOnce(&dyn oa::ml::Module, &mut dyn oa::ml::CheckpointOptimizer) -> oa::Result<R>,
) -> PyResult<R> {
	use super::{
		checkpoint_fns::build_module_bridge, rl::actor_critic::PythonCategoricalActorCritic,
	};
	if let Ok(m) = model.extract::<PyRef<PythonCategoricalActorCritic>>() {
		return dispatch_mut_opt(&m.inner, optimizer, f);
	}
	if let Some(bridge) = build_module_bridge(model)? {
		let result = dispatch_mut_opt(&bridge, optimizer, f)?;
		bridge.sync_loaded_buffers(py)?;
		return Ok(result);
	}
	Err(pyo3::exceptions::PyTypeError::new_err(
		"model must be a recognized Module, an object with all_parameters(), or a list of Parameters",
	))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonRunState>()?;
	module.add_class::<PythonCheckpointManagerConfig>()?;
	module.add_class::<PythonCheckpointManager>()?;
	Ok(())
}
