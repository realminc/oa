use pyo3::prelude::*;

use crate::ml::{
	autograd::PythonParameter,
	training::{callback::box_callback, metric::box_metric},
};
use crate::{error::python_error, matrix::PythonMatrix, runtime::PythonRuntime};

use super::{
	advantage::PythonGaeConfig,
	loss::{PythonDqnLossConfig, PythonPpoLossConfig, PythonSacLossConfig},
	policy::PythonPolicyResult,
	replay::PythonReplayBuffer,
};

// ── Optimizer dispatch ────────────────────────────────────────────────────────

fn with_optimizer_mut<R>(
	optimizer: &Bound<'_, PyAny>,
	f: impl FnOnce(&mut dyn oa::ml::Optimizer) -> oa::Result<R>,
) -> PyResult<R> {
	use crate::ml::optim::{PythonAdam, PythonAdamW, PythonMuon, PythonSgd};
	if let Ok(mut o) = optimizer.extract::<PyRefMut<PythonAdamW>>() {
		return f(&mut o.inner).map_err(python_error);
	}
	if let Ok(mut o) = optimizer.extract::<PyRefMut<PythonAdam>>() {
		return f(&mut o.inner).map_err(python_error);
	}
	if let Ok(mut o) = optimizer.extract::<PyRefMut<PythonSgd>>() {
		return f(&mut o.inner).map_err(python_error);
	}
	if let Ok(mut o) = optimizer.extract::<PyRefMut<PythonMuon>>() {
		return f(&mut o.inner).map_err(python_error);
	}
	Err(pyo3::exceptions::PyTypeError::new_err(
		"optimizer must be one of Sgd, Adam, AdamW, or Muon",
	))
}

// Hold the PyO3 borrow flag across a driver call that invokes Python. The
// trainer already retains the native optimizer reference, so the guard
// must not dereference the optimizer to obtain another Rust reference.
enum OptimizerBorrow<'py> {
	AdamW {
		_guard: PyRefMut<'py, crate::ml::optim::PythonAdamW>,
	},
	Adam {
		_guard: PyRefMut<'py, crate::ml::optim::PythonAdam>,
	},
	Sgd {
		_guard: PyRefMut<'py, crate::ml::optim::PythonSgd>,
	},
	Muon {
		_guard: PyRefMut<'py, crate::ml::optim::PythonMuon>,
	},
}

impl<'py> OptimizerBorrow<'py> {
	fn acquire(optimizer: &Bound<'py, PyAny>) -> PyResult<Self> {
		use crate::ml::optim::{PythonAdam, PythonAdamW, PythonMuon, PythonSgd};
		if let Ok(optimizer) = optimizer.cast::<PythonAdamW>() {
			return Ok(Self::AdamW {
				_guard: optimizer.try_borrow_mut()?,
			});
		}
		if let Ok(optimizer) = optimizer.cast::<PythonAdam>() {
			return Ok(Self::Adam {
				_guard: optimizer.try_borrow_mut()?,
			});
		}
		if let Ok(optimizer) = optimizer.cast::<PythonSgd>() {
			return Ok(Self::Sgd {
				_guard: optimizer.try_borrow_mut()?,
			});
		}
		Ok(Self::Muon {
			_guard: optimizer.cast::<PythonMuon>()?.try_borrow_mut()?,
		})
	}
}

// ── ActorCritic dispatch ──────────────────────────────────────────────────────

fn with_actor_critic<R>(
	model: &Bound<'_, PyAny>,
	f: impl FnOnce(&dyn oa::ml::ActorCritic) -> oa::Result<R>,
) -> PyResult<R> {
	use super::actor_critic::PythonCategoricalActorCritic;
	if let Ok(m) = model.extract::<PyRef<PythonCategoricalActorCritic>>() {
		return f(&m.inner).map_err(python_error);
	}
	Err(pyo3::exceptions::PyTypeError::new_err(
		"model must be a CategoricalActorCritic",
	))
}

/// Bridges any Python module with `forward(x)`/`__call__(x)` and
/// `all_parameters()`/`parameters()` into an owned `oa::ml::Module`.
struct PyModuleAdapter {
	py_obj: Py<PyAny>,
	registry: oa::ml::ModuleRegistry,
}

impl PyModuleAdapter {
	fn from_py(model: &Bound<'_, PyAny>) -> PyResult<Self> {
		if !model.hasattr("forward")? && !model.is_callable() {
			return Err(pyo3::exceptions::PyTypeError::new_err(
				"model must be a recognized Module type or provide forward(x) and all_parameters()/parameters()",
			));
		}
		let params_obj = if model.hasattr("all_parameters")? {
			model.call_method0("all_parameters")?
		} else if model.hasattr("parameters")? {
			model.call_method0("parameters")?
		} else {
			return Err(pyo3::exceptions::PyTypeError::new_err(
				"model must expose all_parameters() or parameters()",
			));
		};
		let mut registry = oa::ml::ModuleRegistry::new();
		for (idx, item) in params_obj.try_iter()?.enumerate() {
			let item = item?;
			let param = item.extract::<PyRef<'_, PythonParameter>>().map_err(|_| {
				pyo3::exceptions::PyTypeError::new_err(
					"all_parameters() / parameters() must yield Parameter objects",
				)
			})?;
			registry
				.register_parameter(format!("p{idx}"), param.inner.clone())
				.map_err(python_error)?;
		}
		Ok(Self {
			py_obj: model.clone().unbind(),
			registry,
		})
	}
}

impl oa::ml::Module for PyModuleAdapter {
	fn forward(&self, input: &oa::Matrix) -> oa::Result<oa::Matrix> {
		Python::attach(|py| {
			let obj = self.py_obj.bind(py);
			let mat = PythonMatrix::wrap(input.clone());
			let out = if obj.hasattr("forward").unwrap_or(false) {
				obj.call_method1("forward", (mat,))
			} else {
				obj.call1((mat,))
			}
			.map_err(|e| oa::Error::callback(e.to_string()))?;
			let out_mat = out
				.extract::<PyRef<'_, PythonMatrix>>()
				.map_err(|e| oa::Error::callback(format!("module forward must return a Matrix: {e}")))?;
			Ok(out_mat.inner.clone())
		})
	}

	fn registry(&self) -> &oa::ml::ModuleRegistry {
		&self.registry
	}
}

/// Native module borrow or heap-pinned Python module adapter.
enum ModuleBorrow<'py> {
	Actor(PyRef<'py, super::actor_critic::PythonCategoricalActorCritic>),
	Linear(PyRef<'py, crate::ml::nn::PythonLinear>),
	Adapter(Box<PyModuleAdapter>),
}

impl<'py> ModuleBorrow<'py> {
	fn into_module_ptr(
		self,
		adapters: &mut Vec<Box<dyn oa::ml::Module>>,
	) -> *const dyn oa::ml::Module {
		match self {
			Self::Actor(m) => &m.inner as *const dyn oa::ml::Module,
			Self::Linear(m) => &m.inner as *const dyn oa::ml::Module,
			Self::Adapter(boxed) => {
				let dyn_box: Box<dyn oa::ml::Module> = boxed;
				let ptr: *const dyn oa::ml::Module = &*dyn_box as *const dyn oa::ml::Module;
				adapters.push(dyn_box);
				ptr
			}
		}
	}
}

fn extract_module_borrow<'py>(model: &Bound<'py, PyAny>) -> PyResult<ModuleBorrow<'py>> {
	use super::actor_critic::PythonCategoricalActorCritic;
	use crate::ml::nn::PythonLinear;
	if let Ok(b) = model.extract::<PyRef<PythonCategoricalActorCritic>>() {
		return Ok(ModuleBorrow::Actor(b));
	}
	if let Ok(b) = model.extract::<PyRef<PythonLinear>>() {
		return Ok(ModuleBorrow::Linear(b));
	}
	Ok(ModuleBorrow::Adapter(Box::new(PyModuleAdapter::from_py(
		model,
	)?)))
}

// ── PpoTrainer ────────────────────────────────────────────────────────────────

/// Complete caller-driven categorical PPO lifecycle.
///
/// The runtime, model, and optimizer remain Python-owned; the trainer borrows
/// them through raw pointers pinned by the struct's field storage. All three
/// must outlive the `PpoTrainer` instance (i.e. not be garbage-collected while
/// this object is alive — normal Python reference counting ensures this when
/// you keep them as locals or attributes).
#[pyclass(name = "PpoTrainer", unsendable)]
pub(crate) struct PythonPpoTrainer {
	// Python-owned objects keep the underlying Rust values alive.
	_runtime: Py<PythonRuntime>,
	_model: Py<PyAny>,
	_optimizer: Py<PyAny>,
	// Boxed hook adapters — MUST be before `inner` in field order so they drop
	// after the trainer (Rust drops fields in declaration order).
	_callbacks: Vec<Box<dyn oa::ml::TrainingCallback>>,
	_metrics: Vec<Box<dyn oa::ml::TrainingMetric>>,
	// The trainer itself holds 'static borrows into the owned fields above.
	inner: Option<oa::ml::PpoTrainer<'static, 'static>>,
	config: oa::ml::PpoTrainerConfig,
}

#[pymethods]
impl PythonPpoTrainer {
	/// Construct and validate the PPO trainer.
	///
	/// `model` must be a `CategoricalActorCritic`.
	/// `optimizer` must be `Sgd`, `Adam`, `AdamW`, or `Muon`.
	#[new]
	#[pyo3(signature = (model, optimizer, config, runtime=None))]
	pub fn new(
		py: Python<'_>,
		model: Py<PyAny>,
		optimizer: Py<PyAny>,
		config: &PythonPpoTrainerConfig,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<Self> {
		let runtime = PythonRuntime::resolve_owned(py, runtime)?;
		let cfg = config.inner.clone();
		// Build the trainer while we hold borrows on the Python objects.
		// The raw pointers remain valid as long as the Py<T> handles are alive,
		// which they are — they live in the returned struct.
		let inner = {
			let eng = runtime.bind(py).borrow();
			// SAFETY: &eng.inner lives as long as the Python object pointed to by
			// `runtime`. We store `runtime` in the returned struct, so it lives at
			// least as long as `inner`.
			let runtime_ptr: *const oa::Runtime = &eng.inner as *const oa::Runtime;
			// Use a type-erased closure return to let Rust unify the 'runtime lifetime
			// with the raw-pointer based 'static. The trainer's invariant lifetimes
			// are satisfied by the Py<T> handles stored in the returned struct.
			let result: oa::ml::PpoTrainer<'static, 'static> = {
				let ac_borrow;
				let m_ptr: *const dyn oa::ml::ActorCritic = {
					use super::actor_critic::PythonCategoricalActorCritic;
					if let Ok(m) = model
						.bind(py)
						.extract::<PyRef<PythonCategoricalActorCritic>>()
					{
						ac_borrow = m;
						&ac_borrow.inner as *const dyn oa::ml::ActorCritic
					} else {
						return Err(pyo3::exceptions::PyTypeError::new_err(
							"model must be a CategoricalActorCritic",
						));
					}
				};

				with_optimizer_mut(optimizer.bind(py), |opt| {
					let opt_ptr: *mut dyn oa::ml::Optimizer = opt as *mut dyn oa::ml::Optimizer;
					// SAFETY: runtime_ptr, m_ptr, opt_ptr are valid for the lifetime of
					// the returned struct (Py<T> handles keep them alive).
					unsafe {
						std::mem::transmute::<
							oa::Result<oa::ml::PpoTrainer<'_, '_>>,
							oa::Result<oa::ml::PpoTrainer<'static, 'static>>,
						>(oa::ml::PpoTrainer::new(
							&*runtime_ptr,
							&*m_ptr,
							&mut *opt_ptr,
							cfg.clone(),
						))
					}
				})?
			};
			result
		};
		Ok(Self {
			_runtime: runtime,
			_model: model,
			_optimizer: optimizer,
			_callbacks: Vec::new(),
			_metrics: Vec::new(),
			inner: Some(inner),
			config: cfg,
		})
	}

	/// Add a Python callback object. Its hook methods are called at each
	/// training lifecycle boundary. Return `True` from a hook to stop training.
	pub fn add_callback(&mut self, callback: &Bound<'_, PyAny>) {
		let mut boxed = box_callback(callback);
		if let Some(trainer) = self.inner.as_mut() {
			// SAFETY: the Box lives in _callbacks which is in the same struct
			// and therefore outlives `inner` (fields drop in order).
			let cb_ref: &'static mut dyn oa::ml::TrainingCallback =
				unsafe { &mut *(&mut *boxed as *mut dyn oa::ml::TrainingCallback) };
			trainer.add_callback(cb_ref);
		}
		self._callbacks.push(boxed);
	}

	/// Add a Python metric object (`name`, `reset`, `update_step`, `result`).
	pub fn add_metric(&mut self, metric: &Bound<'_, PyAny>) {
		let mut boxed = box_metric(metric);
		if let Some(trainer) = self.inner.as_mut() {
			let m_ref: &'static mut dyn oa::ml::TrainingMetric =
				unsafe { &mut *(&mut *boxed as *mut dyn oa::ml::TrainingMetric) };
			trainer.add_metric(m_ref);
		}
		self._metrics.push(boxed);
	}

	#[allow(clippy::too_many_arguments)]
	/// Train through the native eager driver and evaluate with fresh callbacks.
	///
	/// The evaluation factory returns a new callback object with the same
	/// environment specification and lane count as the training environment.
	#[pyo3(signature = (environment, make_evaluation_environment, *, evaluation_horizon=500, evaluation_interval=0, training_seed=0, evaluation_seed=0x0e7a1))]
	pub fn drive<'py>(
		&mut self,
		py: Python<'py>,
		mut environment: PyRefMut<
			'py,
			super::environment::callback_environment::PythonCallbackEnvironment,
		>,
		make_evaluation_environment: &Bound<'py, PyAny>,
		evaluation_horizon: usize,
		evaluation_interval: u64,
		training_seed: u64,
		evaluation_seed: u64,
	) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
		use super::{
			actor_critic::PythonCategoricalActorCritic,
			environment::callback_environment::CallbackEnvironmentCore,
			evaluation::PythonPolicyEvaluationMetrics,
		};
		use oa::ml::{
			environment::Environment,
			training::{PpoDriverConfig, drive_categorical_ppo},
		};

		let optimizer = self._optimizer.clone_ref(py);
		let _optimizer = OptimizerBorrow::acquire(optimizer.bind(py))?;
		let model = self._model.clone_ref(py);
		let model = model
			.bind(py)
			.extract::<PyRef<PythonCategoricalActorCritic>>()?;
		let core = &mut environment.core;
		let runtime = core.runtime().clone();
		let spec = core.spec().clone();
		let lanes = core.environments();
		let mut factory_error = None;
		let report = drive_categorical_ppo(
			self.trainer_mut()?,
			&model.inner,
			core,
			|| {
				let environment = make_evaluation_environment.call0().and_then(|object| {
					CallbackEnvironmentCore::new(py, object.unbind(), runtime.clone(), spec.clone(), lanes)
				});
				environment.map_err(|error| {
					factory_error = Some(error);
					oa::Error::invalid_argument("Python evaluation environment factory failed")
				})
			},
			&PpoDriverConfig {
				evaluation_horizon,
				evaluation_interval,
				training_seed,
				evaluation_seed,
			},
		);
		if let Some(error) = factory_error {
			return Err(error);
		}
		let report = report.map_err(python_error)?;
		let evaluations = report
			.evaluations
			.into_iter()
			.map(|record| {
				Py::new(
					py,
					PythonPolicyEvaluationMetrics {
						inner: record.metrics,
					},
				)
				.map(|metrics| (record.after_rollout, metrics))
			})
			.collect::<PyResult<Vec<_>>>()?;
		let result = pyo3::types::PyDict::new(py);
		result.set_item("rollouts_completed", report.rollouts_completed)?;
		result.set_item("transitions_collected", report.transitions_collected)?;
		result.set_item("evaluations", evaluations)?;
		result.set_item("rollout_losses", report.rollout_losses)?;
		result.set_item("training_seconds", report.training_seconds)?;
		result.set_item("evaluation_seconds", report.evaluation_seconds)?;
		Ok(result)
	}

	/// Reset and open the next collection cycle.
	pub fn begin_collection(&mut self) -> PyResult<()> {
		self.trainer_mut()?.begin_collection().map_err(python_error)
	}

	/// Sample one categorical action for the given observation.
	pub fn act(&mut self, observation: &PythonMatrix) -> PyResult<PythonPolicyResult> {
		self
			.trainer_mut()?
			.act(&observation.inner)
			.map(|inner| PythonPolicyResult { inner })
			.map_err(python_error)
	}

	/// Append one step using the `PolicyResult` returned by `act`.
	pub fn observe(
		&mut self,
		observation: &PythonMatrix,
		next_observation: &PythonMatrix,
		reward: &PythonMatrix,
		terminated: &PythonMatrix,
		truncated: &PythonMatrix,
		policy_result: &PythonPolicyResult,
	) -> PyResult<()> {
		self
			.trainer_mut()?
			.observe(
				&observation.inner,
				&next_observation.inner,
				&reward.inner,
				&terminated.inner,
				&truncated.inner,
				&policy_result.inner,
			)
			.map_err(python_error)
	}

	/// Finalize the full collection with GAE and enter the Update phase.
	pub fn end_collection(&mut self) -> PyResult<()> {
		self.trainer_mut()?.end_collection().map_err(python_error)
	}

	/// Rewind collection state after a rejected runtime transaction.
	pub fn abort_collection(&mut self) -> PyResult<()> {
		self.trainer_mut()?.abort_collection().map_err(python_error)
	}

	/// Perform one full-batch PPO update epoch.
	/// Returns `False` when paused, stopped, or all rollouts are complete.
	pub fn update(&mut self) -> PyResult<bool> {
		self.trainer_mut()?.update().map_err(python_error)
	}

	/// Return whether another collection must begin before the next update.
	pub fn needs_collection(&self) -> PyResult<bool> {
		Ok(self.trainer()?.needs_collection())
	}

	/// Return whether every configured rollout/update cycle has completed.
	pub fn is_done(&self) -> PyResult<bool> {
		Ok(self.trainer()?.is_done())
	}

	/// Return the current `Collect`/`Update`/`Complete` phase.
	pub fn phase(&self) -> PyResult<PythonRolloutTrainingPhase> {
		Ok(self.trainer()?.phase().into())
	}

	/// Return the last synchronized update metrics.
	pub fn metrics(&self) -> PyResult<PythonPpoTrainerMetrics> {
		Ok(PythonPpoTrainerMetrics {
			inner: self.trainer()?.metrics(),
		})
	}

	/// Return all trainable parameters.
	pub fn all_parameters(&self, py: Python<'_>) -> PyResult<Vec<PythonParameter>> {
		with_actor_critic(self._model.bind(py), |ac| ac.all_parameters()).map(|params| {
			params
				.into_iter()
				.map(|inner| PythonParameter { inner })
				.collect()
		})
	}

	pub fn __repr__(&self) -> String {
		format!(
			"PpoTrainer(rollouts={}, horizon={}, envs={})",
			self.config.rollouts, self.config.horizon, self.config.environments,
		)
	}
}

impl PythonPpoTrainer {
	fn trainer(&self) -> PyResult<&oa::ml::PpoTrainer<'static, 'static>> {
		self
			.inner
			.as_ref()
			.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("PpoTrainer already consumed"))
	}

	fn trainer_mut(&mut self) -> PyResult<&mut oa::ml::PpoTrainer<'static, 'static>> {
		self
			.inner
			.as_mut()
			.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("PpoTrainer already consumed"))
	}
}

// ── DqnTrainer ────────────────────────────────────────────────────────────────

/// Stateful DQN training coordinator.
#[pyclass(name = "DqnTrainer", unsendable)]
pub(crate) struct PythonDqnTrainer {
	// `inner` MUST be declared before owned handles and adapters so it drops first.
	inner: Option<oa::ml::DqnTrainer<'static, 'static>>,
	_adapters: Vec<Box<dyn oa::ml::Module>>,
	_callbacks: Vec<Box<dyn oa::ml::TrainingCallback>>,
	_metrics: Vec<Box<dyn oa::ml::TrainingMetric>>,
	_runtime: Py<PythonRuntime>,
	_online: Py<PyAny>,
	_target: Py<PyAny>,
	_optimizer: Py<PyAny>,
	_replay: Py<PythonReplayBuffer>,
	config: oa::ml::DqnTrainerConfig,
}

#[pymethods]
impl PythonDqnTrainer {
	/// Construct and validate the DQN trainer, copying the online model into the target.
	///
	/// Both `online` and `target` must be recognized Module types.
	#[new]
	#[pyo3(signature = (online, target, optimizer, replay, config, runtime=None))]
	pub fn new(
		py: Python<'_>,
		online: Py<PyAny>,
		target: Py<PyAny>,
		optimizer: Py<PyAny>,
		replay: Py<PythonReplayBuffer>,
		config: &PythonDqnTrainerConfig,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<Self> {
		let runtime = PythonRuntime::resolve_owned(py, runtime)?;
		let cfg = config.inner.clone();
		let mut adapters: Vec<Box<dyn oa::ml::Module>> = Vec::new();
		let inner = {
			let eng = runtime.bind(py).borrow();
			let runtime_ptr: *const oa::Runtime = &eng.inner as *const oa::Runtime;
			let replay_ref = replay.bind(py).borrow();
			let replay_ptr: *const oa::ml::ReplayBuffer =
				&replay_ref.inner as *const oa::ml::ReplayBuffer;
			let result: oa::ml::DqnTrainer<'static, 'static> = {
				let on_ptr = extract_module_borrow(online.bind(py))?.into_module_ptr(&mut adapters);
				let tgt_ptr = extract_module_borrow(target.bind(py))?.into_module_ptr(&mut adapters);
				with_optimizer_mut(optimizer.bind(py), |opt| {
					let opt_ptr: *mut dyn oa::ml::Optimizer = opt as *mut dyn oa::ml::Optimizer;
					unsafe {
						std::mem::transmute::<
							oa::Result<oa::ml::DqnTrainer<'_, '_>>,
							oa::Result<oa::ml::DqnTrainer<'static, 'static>>,
						>(oa::ml::DqnTrainer::new(
							&*runtime_ptr,
							&*on_ptr,
							&*tgt_ptr,
							&mut *opt_ptr,
							&*replay_ptr,
							cfg.clone(),
						))
					}
				})?
			};
			result
		};
		Ok(Self {
			inner: Some(inner),
			_adapters: adapters,
			_callbacks: Vec::new(),
			_metrics: Vec::new(),
			_runtime: runtime,
			_online: online,
			_target: target,
			_optimizer: optimizer,
			_replay: replay,
			config: cfg,
		})
	}

	/// Add a training callback.
	pub fn add_callback(&mut self, callback: &Bound<'_, PyAny>) {
		let mut boxed = box_callback(callback);
		if let Some(trainer) = self.inner.as_mut() {
			let cb_ref: &'static mut dyn oa::ml::TrainingCallback =
				unsafe { &mut *(&mut *boxed as *mut dyn oa::ml::TrainingCallback) };
			trainer.add_callback(cb_ref);
		}
		self._callbacks.push(boxed);
	}

	/// Add a training metric.
	pub fn add_metric(&mut self, metric: &Bound<'_, PyAny>) {
		let mut boxed = box_metric(metric);
		if let Some(trainer) = self.inner.as_mut() {
			let m_ref: &'static mut dyn oa::ml::TrainingMetric =
				unsafe { &mut *(&mut *boxed as *mut dyn oa::ml::TrainingMetric) };
			trainer.add_metric(m_ref);
		}
		self._metrics.push(boxed);
	}

	/// Complete one DQN replay update. Returns `False` after the budget or a stop.
	pub fn update(&mut self) -> PyResult<bool> {
		self.trainer_mut()?.update().map_err(python_error)
	}

	/// Deep-copy every online parameter into the target module.
	pub fn sync_target(&self) -> PyResult<()> {
		self.trainer()?.sync_target().map_err(python_error)
	}

	/// Construct a resumed DQN trainer at `completed_updates` without overwriting
	/// restored target-network weights.
	#[staticmethod]
	#[allow(clippy::too_many_arguments)]
	#[pyo3(signature = (online, target, optimizer, replay, config, completed_updates, runtime=None))]
	pub fn new_resumed(
		py: Python<'_>,
		online: Py<PyAny>,
		target: Py<PyAny>,
		optimizer: Py<PyAny>,
		replay: Py<PythonReplayBuffer>,
		config: &PythonDqnTrainerConfig,
		completed_updates: u64,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<Self> {
		let runtime = PythonRuntime::resolve_owned(py, runtime)?;
		let cfg = config.inner.clone();
		let mut adapters: Vec<Box<dyn oa::ml::Module>> = Vec::new();
		let inner = {
			let eng = runtime.bind(py).borrow();
			let runtime_ptr: *const oa::Runtime = &eng.inner as *const oa::Runtime;
			let replay_ref = replay.bind(py).borrow();
			let replay_ptr: *const oa::ml::ReplayBuffer =
				&replay_ref.inner as *const oa::ml::ReplayBuffer;
			let result: oa::ml::DqnTrainer<'static, 'static> = {
				let on_ptr = extract_module_borrow(online.bind(py))?.into_module_ptr(&mut adapters);
				let tgt_ptr = extract_module_borrow(target.bind(py))?.into_module_ptr(&mut adapters);
				with_optimizer_mut(optimizer.bind(py), |opt| {
					let opt_ptr: *mut dyn oa::ml::Optimizer = opt as *mut dyn oa::ml::Optimizer;
					unsafe {
						std::mem::transmute::<
							oa::Result<oa::ml::DqnTrainer<'_, '_>>,
							oa::Result<oa::ml::DqnTrainer<'static, 'static>>,
						>(oa::ml::DqnTrainer::new_resumed(
							&*runtime_ptr,
							&*on_ptr,
							&*tgt_ptr,
							&mut *opt_ptr,
							&*replay_ptr,
							cfg.clone(),
							completed_updates,
						))
					}
				})?
			};
			result
		};
		Ok(Self {
			inner: Some(inner),
			_adapters: adapters,
			_callbacks: Vec::new(),
			_metrics: Vec::new(),
			_runtime: runtime,
			_online: online,
			_target: target,
			_optimizer: optimizer,
			_replay: replay,
			config: cfg,
		})
	}

	/// Return the cumulative number of completed updates (including any resumed offset).
	pub fn completed_updates(&self) -> PyResult<u64> {
		Ok(self.trainer()?.completed_updates())
	}

	/// Return whether the update budget or a callback stop has been reached.
	pub fn is_done(&self) -> PyResult<bool> {
		Ok(self.trainer()?.is_done())
	}

	/// Return the last completed update metrics.
	pub fn metrics(&self) -> PyResult<PythonDqnTrainerMetrics> {
		Ok(PythonDqnTrainerMetrics {
			inner: self.trainer()?.metrics(),
		})
	}

	pub fn __repr__(&self) -> String {
		format!(
			"DqnTrainer(updates={}, batch_size={})",
			self.config.updates, self.config.batch_size,
		)
	}
}

impl PythonDqnTrainer {
	fn trainer(&self) -> PyResult<&oa::ml::DqnTrainer<'static, 'static>> {
		self
			.inner
			.as_ref()
			.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("DqnTrainer already consumed"))
	}

	fn trainer_mut(&mut self) -> PyResult<&mut oa::ml::DqnTrainer<'static, 'static>> {
		self
			.inner
			.as_mut()
			.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("DqnTrainer already consumed"))
	}
}

// ── SacTrainer ────────────────────────────────────────────────────────────────

/// Stateful fixed-temperature SAC coordinator.
#[pyclass(name = "SacTrainer", unsendable)]
pub(crate) struct PythonSacTrainer {
	// `inner` MUST be declared before owned handles and adapters so it drops first.
	inner: Option<oa::ml::SacTrainer<'static, 'static>>,
	_adapters: Vec<Box<dyn oa::ml::Module>>,
	_callbacks: Vec<Box<dyn oa::ml::TrainingCallback>>,
	_metrics: Vec<Box<dyn oa::ml::TrainingMetric>>,
	_runtime: Py<PythonRuntime>,
	_actor: Py<PyAny>,
	_critic1: Py<PyAny>,
	_critic2: Py<PyAny>,
	_target_critic1: Py<PyAny>,
	_target_critic2: Py<PyAny>,
	_actor_optimizer: Py<PyAny>,
	_critic_optimizer: Py<PyAny>,
	_replay: Py<PythonReplayBuffer>,
	config: oa::ml::SacTrainerConfig,
}

#[pymethods]
impl PythonSacTrainer {
	/// Construct and validate the SAC trainer, synchronizing targets immediately.
	///
	/// All module arguments must be recognized Module types.
	/// Both `actor_optimizer` and `critic_optimizer` must be standard optimizer types.
	#[new]
	#[allow(clippy::too_many_arguments)]
	#[pyo3(signature = (actor, critic1, critic2, target_critic1, target_critic2, actor_optimizer, critic_optimizer, replay, config, runtime=None))]
	pub fn new(
		py: Python<'_>,
		actor: Py<PyAny>,
		critic1: Py<PyAny>,
		critic2: Py<PyAny>,
		target_critic1: Py<PyAny>,
		target_critic2: Py<PyAny>,
		actor_optimizer: Py<PyAny>,
		critic_optimizer: Py<PyAny>,
		replay: Py<PythonReplayBuffer>,
		config: &PythonSacTrainerConfig,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<Self> {
		let runtime = PythonRuntime::resolve_owned(py, runtime)?;
		let cfg = config.inner.clone();
		let mut adapters: Vec<Box<dyn oa::ml::Module>> = Vec::new();
		let inner = {
			let eng = runtime.bind(py).borrow();
			let runtime_ptr: *const oa::Runtime = &eng.inner as *const oa::Runtime;
			let replay_ref = replay.bind(py).borrow();
			let replay_ptr: *const oa::ml::ReplayBuffer =
				&replay_ref.inner as *const oa::ml::ReplayBuffer;
			let result: oa::ml::SacTrainer<'static, 'static> = {
				let a_ptr = extract_module_borrow(actor.bind(py))?.into_module_ptr(&mut adapters);
				let c1_ptr = extract_module_borrow(critic1.bind(py))?.into_module_ptr(&mut adapters);
				let c2_ptr = extract_module_borrow(critic2.bind(py))?.into_module_ptr(&mut adapters);
				let tc1_ptr =
					extract_module_borrow(target_critic1.bind(py))?.into_module_ptr(&mut adapters);
				let tc2_ptr =
					extract_module_borrow(target_critic2.bind(py))?.into_module_ptr(&mut adapters);
				with_optimizer_mut(actor_optimizer.bind(py), |aopt| {
					let aopt_ptr: *mut dyn oa::ml::Optimizer = aopt;
					let cfg2 = cfg.clone();
					with_optimizer_mut(critic_optimizer.bind(py), move |copt| {
						let copt_ptr: *mut dyn oa::ml::Optimizer = copt;
						unsafe {
							std::mem::transmute::<
								oa::Result<oa::ml::SacTrainer<'_, '_>>,
								oa::Result<oa::ml::SacTrainer<'static, 'static>>,
							>(oa::ml::SacTrainer::new(
								&*runtime_ptr,
								&*a_ptr,
								&*c1_ptr,
								&*c2_ptr,
								&*tc1_ptr,
								&*tc2_ptr,
								&mut *aopt_ptr,
								&mut *copt_ptr,
								&*replay_ptr,
								cfg2,
							))
						}
					})
					.map_err(|e| oa::Error::callback(e.to_string()))
				})?
			};
			result
		};
		Ok(Self {
			inner: Some(inner),
			_adapters: adapters,
			_callbacks: Vec::new(),
			_metrics: Vec::new(),
			_runtime: runtime,
			_actor: actor,
			_critic1: critic1,
			_critic2: critic2,
			_target_critic1: target_critic1,
			_target_critic2: target_critic2,
			_actor_optimizer: actor_optimizer,
			_critic_optimizer: critic_optimizer,
			_replay: replay,
			config: cfg,
		})
	}

	/// Add a callback to the critic training lifecycle.
	pub fn add_callback(&mut self, callback: &Bound<'_, PyAny>) {
		let mut boxed = box_callback(callback);
		if let Some(trainer) = self.inner.as_mut() {
			let cb_ref: &'static mut dyn oa::ml::TrainingCallback =
				unsafe { &mut *(&mut *boxed as *mut dyn oa::ml::TrainingCallback) };
			trainer.training_loop_mut().add_callback(cb_ref);
		}
		self._callbacks.push(boxed);
	}

	/// Add a metric to the critic training lifecycle.
	pub fn add_metric(&mut self, metric: &Bound<'_, PyAny>) {
		let mut boxed = box_metric(metric);
		if let Some(trainer) = self.inner.as_mut() {
			let m_ref: &'static mut dyn oa::ml::TrainingMetric =
				unsafe { &mut *(&mut *boxed as *mut dyn oa::ml::TrainingMetric) };
			trainer.training_loop_mut().add_metric(m_ref);
		}
		self._metrics.push(boxed);
	}

	/// Complete one critic update followed by one actor update.
	/// Returns `False` when either loop stops or reaches its budget.
	pub fn update(&mut self) -> PyResult<bool> {
		self.trainer_mut()?.update().map_err(python_error)
	}

	/// Exactly synchronize both online critics into their target peers.
	pub fn sync_targets(&self) -> PyResult<()> {
		self.trainer()?.sync_targets().map_err(python_error)
	}

	/// Construct a resumed SAC trainer at `completed_updates` without
	/// overwriting restored target-critic weights.
	#[staticmethod]
	#[allow(clippy::too_many_arguments)]
	#[pyo3(signature = (actor, critic1, critic2, target_critic1, target_critic2, actor_optimizer, critic_optimizer, replay, config, completed_updates, runtime=None))]
	pub fn new_resumed(
		py: Python<'_>,
		actor: Py<PyAny>,
		critic1: Py<PyAny>,
		critic2: Py<PyAny>,
		target_critic1: Py<PyAny>,
		target_critic2: Py<PyAny>,
		actor_optimizer: Py<PyAny>,
		critic_optimizer: Py<PyAny>,
		replay: Py<PythonReplayBuffer>,
		config: &PythonSacTrainerConfig,
		completed_updates: u64,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<Self> {
		let runtime = PythonRuntime::resolve_owned(py, runtime)?;
		let cfg = config.inner.clone();
		let mut adapters: Vec<Box<dyn oa::ml::Module>> = Vec::new();
		let inner = {
			let eng = runtime.bind(py).borrow();
			let runtime_ptr: *const oa::Runtime = &eng.inner as *const oa::Runtime;
			let replay_ref = replay.bind(py).borrow();
			let replay_ptr: *const oa::ml::ReplayBuffer =
				&replay_ref.inner as *const oa::ml::ReplayBuffer;
			let result: oa::ml::SacTrainer<'static, 'static> = {
				let a_ptr = extract_module_borrow(actor.bind(py))?.into_module_ptr(&mut adapters);
				let c1_ptr = extract_module_borrow(critic1.bind(py))?.into_module_ptr(&mut adapters);
				let c2_ptr = extract_module_borrow(critic2.bind(py))?.into_module_ptr(&mut adapters);
				let tc1_ptr =
					extract_module_borrow(target_critic1.bind(py))?.into_module_ptr(&mut adapters);
				let tc2_ptr =
					extract_module_borrow(target_critic2.bind(py))?.into_module_ptr(&mut adapters);
				with_optimizer_mut(actor_optimizer.bind(py), |aopt| {
					let aopt_ptr: *mut dyn oa::ml::Optimizer = aopt;
					let cfg2 = cfg.clone();
					with_optimizer_mut(critic_optimizer.bind(py), move |copt| {
						let copt_ptr: *mut dyn oa::ml::Optimizer = copt;
						unsafe {
							std::mem::transmute::<
								oa::Result<oa::ml::SacTrainer<'_, '_>>,
								oa::Result<oa::ml::SacTrainer<'static, 'static>>,
							>(oa::ml::SacTrainer::new_resumed(
								&*runtime_ptr,
								&*a_ptr,
								&*c1_ptr,
								&*c2_ptr,
								&*tc1_ptr,
								&*tc2_ptr,
								&mut *aopt_ptr,
								&mut *copt_ptr,
								&*replay_ptr,
								cfg2,
								completed_updates,
							))
						}
					})
					.map_err(|e| oa::Error::callback(e.to_string()))
				})?
			};
			result
		};
		Ok(Self {
			inner: Some(inner),
			_adapters: adapters,
			_callbacks: Vec::new(),
			_metrics: Vec::new(),
			_runtime: runtime,
			_actor: actor,
			_critic1: critic1,
			_critic2: critic2,
			_target_critic1: target_critic1,
			_target_critic2: target_critic2,
			_actor_optimizer: actor_optimizer,
			_critic_optimizer: critic_optimizer,
			_replay: replay,
			config: cfg,
		})
	}

	/// Return the cumulative number of completed update pairs (including any resumed offset).
	pub fn completed_updates(&self) -> PyResult<u64> {
		Ok(self.trainer()?.completed_updates())
	}

	/// Return whether either coordinated loop has stopped or reached its budget.
	pub fn is_done(&self) -> PyResult<bool> {
		Ok(self.trainer()?.is_done())
	}

	/// Return the last completed update-pair metrics.
	pub fn metrics(&self) -> PyResult<PythonSacTrainerMetrics> {
		Ok(PythonSacTrainerMetrics {
			inner: self.trainer()?.metrics(),
		})
	}

	pub fn __repr__(&self) -> String {
		format!(
			"SacTrainer(updates={}, batch_size={}, action_dims={})",
			self.config.updates, self.config.batch_size, self.config.action_dimensions,
		)
	}
}

impl PythonSacTrainer {
	fn trainer(&self) -> PyResult<&oa::ml::SacTrainer<'static, 'static>> {
		self
			.inner
			.as_ref()
			.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("SacTrainer already consumed"))
	}

	fn trainer_mut(&mut self) -> PyResult<&mut oa::ml::SacTrainer<'static, 'static>> {
		self
			.inner
			.as_mut()
			.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("SacTrainer already consumed"))
	}
}

// ── RolloutTrainingPhase ──────────────────────────────────────────────────────

/// Current phase of one synchronous on-policy schedule.
#[pyclass(name = "RolloutTrainingPhase", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PythonRolloutTrainingPhase {
	Collect = 0,
	Update = 1,
	Complete = 2,
}

impl From<oa::ml::RolloutTrainingPhase> for PythonRolloutTrainingPhase {
	fn from(value: oa::ml::RolloutTrainingPhase) -> Self {
		match value {
			oa::ml::RolloutTrainingPhase::Collect => PythonRolloutTrainingPhase::Collect,
			oa::ml::RolloutTrainingPhase::Update => PythonRolloutTrainingPhase::Update,
			oa::ml::RolloutTrainingPhase::Complete => PythonRolloutTrainingPhase::Complete,
		}
	}
}

// ── PpoTrainerConfig ──────────────────────────────────────────────────────────

/// Complete categorical PPO collection and update policy.
#[pyclass(name = "PpoTrainerConfig")]
#[derive(Clone)]
pub(crate) struct PythonPpoTrainerConfig {
	pub(crate) inner: oa::ml::PpoTrainerConfig,
}

#[pymethods]
impl PythonPpoTrainerConfig {
	#[new]
	#[pyo3(signature = (
		rollouts,
		horizon,
		environments,
		update_epochs,
		observation_shape,
		seed = 0,
		enable_gpu_timing = false,
		gae = None,
		loss = None,
		update_minibatch_size = 0,
	))]
	#[allow(clippy::too_many_arguments)]
	pub fn new(
		rollouts: u64,
		horizon: usize,
		environments: usize,
		update_epochs: u64,
		observation_shape: Vec<usize>,
		seed: u64,
		enable_gpu_timing: bool,
		gae: Option<&PythonGaeConfig>,
		loss: Option<&PythonPpoLossConfig>,
		update_minibatch_size: usize,
	) -> Self {
		Self {
			inner: oa::ml::PpoTrainerConfig {
				rollouts,
				horizon,
				environments,
				update_epochs,
				update_minibatch_size,
				observation_shape,
				seed,
				enable_gpu_timing,
				gae: gae.map(|g| g.inner).unwrap_or_default(),
				loss: loss.map(|l| l.inner).unwrap_or_default(),
			},
		}
	}

	#[getter]
	pub fn rollouts(&self) -> u64 {
		self.inner.rollouts
	}

	#[getter]
	pub fn horizon(&self) -> usize {
		self.inner.horizon
	}

	#[getter]
	pub fn environments(&self) -> usize {
		self.inner.environments
	}

	#[getter]
	pub fn update_epochs(&self) -> u64 {
		self.inner.update_epochs
	}

	#[getter]
	pub fn update_minibatch_size(&self) -> usize {
		self.inner.update_minibatch_size
	}

	#[getter]
	pub fn observation_shape(&self) -> Vec<usize> {
		self.inner.observation_shape.clone()
	}

	#[getter]
	pub fn seed(&self) -> u64 {
		self.inner.seed
	}

	#[getter]
	pub fn enable_gpu_timing(&self) -> bool {
		self.inner.enable_gpu_timing
	}

	pub fn __repr__(&self) -> String {
		format!(
			"PpoTrainerConfig(rollouts={}, horizon={}, envs={}, update_epochs={})",
			self.inner.rollouts, self.inner.horizon, self.inner.environments, self.inner.update_epochs,
		)
	}
}

// ── PpoTrainerMetrics ─────────────────────────────────────────────────────────

/// Scalar results from the last completed PPO update epoch.
#[pyclass(name = "PpoTrainerMetrics")]
#[derive(Clone, Copy, Default)]
pub(crate) struct PythonPpoTrainerMetrics {
	pub(crate) inner: oa::ml::PpoTrainerMetrics,
}

#[pymethods]
impl PythonPpoTrainerMetrics {
	#[getter]
	pub fn rollout(&self) -> u64 {
		self.inner.rollout
	}

	#[getter]
	pub fn update_epoch(&self) -> u64 {
		self.inner.update_epoch
	}

	#[getter]
	pub fn total_loss(&self) -> f32 {
		self.inner.total_loss
	}

	#[getter]
	pub fn policy_loss(&self) -> f32 {
		self.inner.policy_loss
	}

	#[getter]
	pub fn value_loss(&self) -> f32 {
		self.inner.value_loss
	}

	#[getter]
	pub fn entropy(&self) -> f32 {
		self.inner.entropy
	}

	pub fn __repr__(&self) -> String {
		format!(
			"PpoTrainerMetrics(rollout={}, epoch={}, total_loss={:.4})",
			self.inner.rollout, self.inner.update_epoch, self.inner.total_loss,
		)
	}
}

// ── DqnTrainerConfig ──────────────────────────────────────────────────────────

/// Fixed update budget, replay batch, target cadence, and Bellman policy.
#[pyclass(name = "DqnTrainerConfig")]
#[derive(Clone)]
pub(crate) struct PythonDqnTrainerConfig {
	pub(crate) inner: oa::ml::DqnTrainerConfig,
}

#[pymethods]
impl PythonDqnTrainerConfig {
	#[new]
	#[pyo3(signature = (
		updates,
		batch_size,
		observation_shape,
		target_update_interval = 100,
		seed = 0,
		loss = None,
	))]
	pub fn new(
		updates: u64,
		batch_size: usize,
		observation_shape: Vec<usize>,
		target_update_interval: u64,
		seed: u64,
		loss: Option<&PythonDqnLossConfig>,
	) -> Self {
		Self {
			inner: oa::ml::DqnTrainerConfig {
				updates,
				batch_size,
				observation_shape,
				target_update_interval,
				seed,
				loss: loss.map(|l| l.inner).unwrap_or_default(),
			},
		}
	}

	#[getter]
	pub fn updates(&self) -> u64 {
		self.inner.updates
	}

	#[getter]
	pub fn batch_size(&self) -> usize {
		self.inner.batch_size
	}

	#[getter]
	pub fn observation_shape(&self) -> Vec<usize> {
		self.inner.observation_shape.clone()
	}

	#[getter]
	pub fn target_update_interval(&self) -> u64 {
		self.inner.target_update_interval
	}

	#[getter]
	pub fn seed(&self) -> u64 {
		self.inner.seed
	}

	pub fn __repr__(&self) -> String {
		format!(
			"DqnTrainerConfig(updates={}, batch_size={}, target_interval={})",
			self.inner.updates, self.inner.batch_size, self.inner.target_update_interval,
		)
	}
}

// ── DqnTrainerMetrics ─────────────────────────────────────────────────────────

/// Last completed DQN update and its synchronized scalar loss.
#[pyclass(name = "DqnTrainerMetrics")]
#[derive(Clone, Copy, Default)]
pub(crate) struct PythonDqnTrainerMetrics {
	pub(crate) inner: oa::ml::DqnTrainerMetrics,
}

#[pymethods]
impl PythonDqnTrainerMetrics {
	#[getter]
	pub fn update(&self) -> u64 {
		self.inner.update
	}

	#[getter]
	pub fn loss(&self) -> f32 {
		self.inner.loss
	}

	pub fn __repr__(&self) -> String {
		format!(
			"DqnTrainerMetrics(update={}, loss={:.4})",
			self.inner.update, self.inner.loss,
		)
	}
}

// ── SacTrainerConfig ──────────────────────────────────────────────────────────

/// Fixed SAC update, shape, action-range, target, and loss policy.
#[pyclass(name = "SacTrainerConfig")]
#[derive(Clone)]
pub(crate) struct PythonSacTrainerConfig {
	pub(crate) inner: oa::ml::SacTrainerConfig,
}

#[pymethods]
impl PythonSacTrainerConfig {
	#[new]
	#[pyo3(signature = (
		updates,
		batch_size,
		action_dimensions,
		observation_shape,
		target_update_interval = 1,
		action_minimum = -1.0,
		action_maximum = 1.0,
		seed = 0,
		loss = None,
	))]
	#[allow(clippy::too_many_arguments)]
	pub fn new(
		updates: u64,
		batch_size: usize,
		action_dimensions: usize,
		observation_shape: Vec<usize>,
		target_update_interval: u64,
		action_minimum: f32,
		action_maximum: f32,
		seed: u64,
		loss: Option<&PythonSacLossConfig>,
	) -> Self {
		Self {
			inner: oa::ml::SacTrainerConfig {
				updates,
				batch_size,
				action_dimensions,
				observation_shape,
				target_update_interval,
				action_minimum,
				action_maximum,
				seed,
				loss: loss.map(|l| l.inner).unwrap_or_default(),
			},
		}
	}

	#[getter]
	pub fn updates(&self) -> u64 {
		self.inner.updates
	}

	#[getter]
	pub fn batch_size(&self) -> usize {
		self.inner.batch_size
	}

	#[getter]
	pub fn action_dimensions(&self) -> usize {
		self.inner.action_dimensions
	}

	#[getter]
	pub fn observation_shape(&self) -> Vec<usize> {
		self.inner.observation_shape.clone()
	}

	#[getter]
	pub fn target_update_interval(&self) -> u64 {
		self.inner.target_update_interval
	}

	#[getter]
	pub fn action_minimum(&self) -> f32 {
		self.inner.action_minimum
	}

	#[getter]
	pub fn action_maximum(&self) -> f32 {
		self.inner.action_maximum
	}

	#[getter]
	pub fn seed(&self) -> u64 {
		self.inner.seed
	}

	pub fn __repr__(&self) -> String {
		format!(
			"SacTrainerConfig(updates={}, batch_size={}, action_dims={})",
			self.inner.updates, self.inner.batch_size, self.inner.action_dimensions,
		)
	}
}

// ── SacTrainerMetrics ─────────────────────────────────────────────────────────

/// Last completed SAC actor/critic update pair.
#[pyclass(name = "SacTrainerMetrics")]
#[derive(Clone, Copy, Default)]
pub(crate) struct PythonSacTrainerMetrics {
	pub(crate) inner: oa::ml::SacTrainerMetrics,
}

#[pymethods]
impl PythonSacTrainerMetrics {
	#[getter]
	pub fn update(&self) -> u64 {
		self.inner.update
	}

	#[getter]
	pub fn actor_loss(&self) -> f32 {
		self.inner.actor_loss
	}

	#[getter]
	pub fn critic_loss(&self) -> f32 {
		self.inner.critic_loss
	}

	pub fn __repr__(&self) -> String {
		format!(
			"SacTrainerMetrics(update={}, actor_loss={:.4}, critic_loss={:.4})",
			self.inner.update, self.inner.actor_loss, self.inner.critic_loss,
		)
	}
}

// ── RolloutTrainingConfig ───────────────────────────────────────────────────

/// Fixed rollout and update schedule.
#[pyclass(name = "RolloutTrainingConfig")]
#[derive(Clone)]
pub(crate) struct PythonRolloutTrainingConfig {
	pub(crate) inner: oa::ml::RolloutTrainingConfig,
}

#[pymethods]
impl PythonRolloutTrainingConfig {
	#[new]
	#[pyo3(signature = (
		rollouts = 0,
		horizon = 0,
		environments = 0,
		update_epochs = 0,
		timer_name = "rl_update",
		enable_gpu_timing = false,
	))]
	pub fn new(
		rollouts: u64,
		horizon: usize,
		environments: usize,
		update_epochs: u64,
		timer_name: &str,
		enable_gpu_timing: bool,
	) -> Self {
		Self {
			inner: oa::ml::RolloutTrainingConfig {
				rollouts,
				horizon,
				environments,
				update_epochs,
				timer_name: timer_name.into(),
				enable_gpu_timing,
			},
		}
	}

	#[getter]
	pub fn rollouts(&self) -> u64 {
		self.inner.rollouts
	}

	#[getter]
	pub fn horizon(&self) -> usize {
		self.inner.horizon
	}

	#[getter]
	pub fn environments(&self) -> usize {
		self.inner.environments
	}

	#[getter]
	pub fn update_epochs(&self) -> u64 {
		self.inner.update_epochs
	}

	#[getter]
	pub fn timer_name(&self) -> &str {
		&self.inner.timer_name
	}

	#[getter]
	pub fn enable_gpu_timing(&self) -> bool {
		self.inner.enable_gpu_timing
	}

	pub fn __repr__(&self) -> String {
		format!(
			"RolloutTrainingConfig(rollouts={}, horizon={}, envs={}, update_epochs={})",
			self.inner.rollouts, self.inner.horizon, self.inner.environments, self.inner.update_epochs,
		)
	}
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonRolloutTrainingPhase>()?;
	module.add_class::<PythonPpoTrainerConfig>()?;
	module.add_class::<PythonPpoTrainerMetrics>()?;
	module.add_class::<PythonDqnTrainerConfig>()?;
	module.add_class::<PythonDqnTrainerMetrics>()?;
	module.add_class::<PythonSacTrainerConfig>()?;
	module.add_class::<PythonSacTrainerMetrics>()?;
	module.add_class::<PythonRolloutTrainingConfig>()?;
	module.add_class::<PythonPpoTrainer>()?;
	module.add_class::<PythonDqnTrainer>()?;
	module.add_class::<PythonSacTrainer>()?;
	Ok(())
}
