//! `Training` stepwise training driver binding.
//!
//! `Training<'runtime, 'hooks>` borrows the runtime, optimizer, metrics, and
//! callbacks. PyO3 cannot express those borrows directly, so this module uses
//! the same lifetime adapter as `trainer.rs`: the returned pyclass stores the
//! `Py` handles it borrows from, and hook installs either borrow the `inner`
//! Rust object of a native wrapper pyclass or box a `Py` adapter that
//! re-enters Python when a lifecycle hook fires.

use pyo3::{exceptions::PyValueError, prelude::*, types::PyAnyMethods};

use crate::{
	data::{PythonDataLoader, PythonPrefetchDataLoader},
	error::python_error,
	matrix::PythonMatrix,
	runtime::PythonRuntime,
};

use oa::ml::Module as _;

use crate::ml::{
	checkpoint::PythonCheckpointManager,
	checkpoint_fns::{ParamListModule, build_module_bridge, collect_python_rng_states},
	optim::{PythonAdam, PythonAdamW, PythonGradScaler, PythonMuon, PythonSgd},
	precision::{PythonCaptureEligibility, PythonEffectivePrecision, PythonPrecisionPolicy},
};

use super::{
	callback::{
		PythonCsvLoggerCallback, PythonEarlyStoppingCallback, PythonLearningRateCallback,
		PythonPhaseCallback, PythonProgressBarCallback, PythonSummaryCallback,
		PythonValidationCallback, PythonValidationResult, box_callback,
	},
	metric::{PythonAccuracyMetric, PythonLossMetric, box_metric},
	program::PythonExecutionPlanDiagnostics,
	session::{
		PythonTrainingSession, parse_parameter_class, parse_value_kind, py_to_training_value,
		training_value_to_py,
	},
};

/// Exact eager or captured training-step lifecycle.
///
/// `Training::new` accepts any native optimizer. Whole-program capture is
/// implemented for AdamW only; `Sgd`, `Adam`, and `Muon` run the same eager
/// lifecycle with native checkpoint capability.
///
/// The runtime and optimizer must outlive this object — keep them as locals or
/// attributes so Python reference counting keeps them alive.
#[pyclass(name = "Training", unsendable)]
pub(crate) struct PythonTraining {
	_runtime: Py<PythonRuntime>,
	_optimizer: Py<PyAny>,
	// Native wrapper objects whose `inner` fields `inner` borrows mutably.
	_keep_alive: Vec<Py<PyAny>>,
	// Boxed Python adapters. `Training::drop` only closes the stable-resource
	// frame — it never dereferences hooks — so the `'static` borrows below are
	// dead by field-drop time and never observed.
	_callbacks: Vec<Box<dyn oa::ml::TrainingCallback>>,
	_metrics: Vec<Box<dyn oa::ml::TrainingMetric>>,
	// The trainer holds 'static borrows into the owned fields above.
	inner: Option<oa::ml::Training<'static, 'static>>,
	config: oa::ml::TrainingConfig,
	// Committed-metrics log captured at `finish`: the native finish consumes
	// the iterator, but the Python object and its read surface persist.
	finished_committed: Vec<oa::ml::CommittedMetric>,
}

/// Held mutable borrow on a native optimizer pyclass. Kept alive across fit
/// calls so re-entrant Python access fails instead of aliasing the `&mut`
/// the Rust training owner holds. The fields are never read — dropping the
/// guard releases the borrow, which is its entire purpose.
#[allow(dead_code)]
enum OptimizerBorrow<'py> {
	Sgd(PyRefMut<'py, PythonSgd>),
	Adam(PyRefMut<'py, PythonAdam>),
	AdamW(PyRefMut<'py, PythonAdamW>),
	Muon(PyRefMut<'py, PythonMuon>),
}

fn borrow_optimizer_mut<'py>(optimizer: &'py Bound<'py, PyAny>) -> PyResult<OptimizerBorrow<'py>> {
	if let Ok(borrow) = optimizer.extract::<PyRefMut<'py, PythonAdamW>>() {
		return Ok(OptimizerBorrow::AdamW(borrow));
	}
	if let Ok(borrow) = optimizer.extract::<PyRefMut<'py, PythonSgd>>() {
		return Ok(OptimizerBorrow::Sgd(borrow));
	}
	if let Ok(borrow) = optimizer.extract::<PyRefMut<'py, PythonAdam>>() {
		return Ok(OptimizerBorrow::Adam(borrow));
	}
	if let Ok(borrow) = optimizer.extract::<PyRefMut<'py, PythonMuon>>() {
		return Ok(OptimizerBorrow::Muon(borrow));
	}
	Err(pyo3::exceptions::PyTypeError::new_err(
		"training optimizer is not a native Sgd, Adam, AdamW, or Muon",
	))
}

/// Find the Rust callback inside a native callback wrapper.
fn native_callback(object: &Bound<'_, PyAny>) -> Option<*mut dyn oa::ml::TrainingCallback> {
	macro_rules! borrow_inner {
		($($ty:ty),+ $(,)?) => {
			$(
				if let Ok(mut wrapped) = object.extract::<PyRefMut<$ty>>() {
					return Some(&mut wrapped.inner as *mut dyn oa::ml::TrainingCallback);
				}
			)+
		};
	}
	borrow_inner!(
		PythonProgressBarCallback,
		PythonSummaryCallback,
		PythonCsvLoggerCallback,
		PythonEarlyStoppingCallback,
		PythonValidationCallback,
		PythonLearningRateCallback,
		PythonPhaseCallback,
	);
	None
}

fn call_prepare(prepare: &Py<PyAny>) -> oa::Result<Py<PyAny>> {
	Python::attach(|py| {
		prepare
			.bind(py)
			.call0()
			.map(|result| result.unbind())
			.map_err(|e| oa::Error::callback(format!("training prepare raised: {e}")))
	})
}

fn call_record(record: &Py<PyAny>, prepared: Py<PyAny>) -> oa::Result<oa::Matrix> {
	Python::attach(|py| {
		let result = record
			.bind(py)
			.call1((prepared,))
			.map_err(|e| oa::Error::callback(format!("training record raised: {e}")))?;
		let matrix = result.extract::<PyRef<PythonMatrix>>().map_err(|e| {
			oa::Error::callback(format!("training record must return a Matrix loss: {e}"))
		})?;
		Ok(matrix.inner.clone())
	})
}

#[pymethods]
impl PythonTraining {
	/// Construct a training lifecycle around one runtime and optimizer.
	/// AdamW admits whole-program capture; Sgd, Adam, and Muon run the same
	/// eager lifecycle with native checkpoint capability.
	#[new]
	#[pyo3(signature = (optimizer, config=None, runtime=None))]
	pub fn new(
		py: Python<'_>,
		optimizer: Py<PyAny>,
		config: Option<&PythonTrainingConfig>,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<Self> {
		let runtime = PythonRuntime::resolve_owned(py, runtime)?;
		let cfg = config
			.map(|config| config.inner.clone())
			.unwrap_or_default();
		let inner = {
			let eng = runtime.bind(py).borrow();
			// SAFETY: `runtime` and `optimizer` are stored in the returned struct,
			// so the pointees outlive `inner`.
			let runtime_ptr: *const oa::Runtime = &eng.inner;
			let bound = optimizer.bind(py);
			let constructed = if let Ok(mut opt) = bound.extract::<PyRefMut<PythonAdamW>>() {
				let opt_ptr: *mut oa::ml::AdamW = &mut opt.inner;
				unsafe { oa::ml::Training::new(&*runtime_ptr, &mut *opt_ptr, cfg.clone()) }
			} else if let Ok(mut opt) = bound.extract::<PyRefMut<PythonSgd>>() {
				let opt_ptr: *mut oa::ml::Sgd = &mut opt.inner;
				unsafe {
					oa::ml::Training::new_eager_checkpointable(&*runtime_ptr, &mut *opt_ptr, cfg.clone())
				}
			} else if let Ok(mut opt) = bound.extract::<PyRefMut<PythonAdam>>() {
				let opt_ptr: *mut oa::ml::Adam = &mut opt.inner;
				unsafe {
					oa::ml::Training::new_eager_checkpointable(&*runtime_ptr, &mut *opt_ptr, cfg.clone())
				}
			} else if let Ok(mut opt) = bound.extract::<PyRefMut<PythonMuon>>() {
				let opt_ptr: *mut oa::ml::Muon = &mut opt.inner;
				unsafe {
					oa::ml::Training::new_eager_checkpointable(&*runtime_ptr, &mut *opt_ptr, cfg.clone())
				}
			} else {
				return Err(pyo3::exceptions::PyTypeError::new_err(
					"Training requires an Sgd, Adam, AdamW, or Muon optimizer",
				));
			};
			unsafe {
				std::mem::transmute::<
					oa::Result<oa::ml::Training<'_, '_>>,
					oa::Result<oa::ml::Training<'static, 'static>>,
				>(constructed)
			}
			.map_err(python_error)?
		};
		Ok(Self {
			_runtime: runtime,
			_optimizer: optimizer,
			_keep_alive: Vec::new(),
			_callbacks: Vec::new(),
			_metrics: Vec::new(),
			inner: Some(inner),
			finished_committed: Vec::new(),
			config: cfg,
		})
	}

	/// Install a native training callback or a Python object with `on_*` hooks.
	/// A Python hook can return `True` to stop training.
	pub fn add_callback(&mut self, callback: &Bound<'_, PyAny>) -> PyResult<()> {
		if let Some(ptr) = native_callback(callback) {
			// SAFETY: `callback` is kept alive in `_keep_alive` for as long as
			// `inner` may dereference the borrow; the pyclass is single-threaded.
			let reference = unsafe { &mut *ptr };
			self.training_mut()?.add_callback(reference);
			self._keep_alive.push(callback.clone().unbind());
			return Ok(());
		}
		let mut boxed = box_callback(callback);
		let reference: &'static mut dyn oa::ml::TrainingCallback =
			unsafe { &mut *(&mut *boxed as *mut dyn oa::ml::TrainingCallback) };
		self.training_mut()?.add_callback(reference);
		self._callbacks.push(boxed);
		Ok(())
	}

	/// Install a training metric. Accepts the native `LossMetric` object
	/// directly; any other Python object is adapted through `name`, `reset`,
	/// `update_step`, and `result`.
	pub fn add_metric(&mut self, metric: &Bound<'_, PyAny>) -> PyResult<()> {
		macro_rules! native_metric {
			($($ty:ty),+ $(,)?) => {
				$(
					if let Ok(mut wrapped) = metric.extract::<PyRefMut<$ty>>() {
						let reference: &'static mut dyn oa::ml::TrainingMetric =
							unsafe { &mut *(&mut wrapped.inner as *mut dyn oa::ml::TrainingMetric) };
						self.training_mut()?.add_metric(reference);
						self._keep_alive.push(metric.clone().unbind());
						return Ok(());
					}
				)+
			};
		}
		native_metric!(PythonLossMetric, PythonAccuracyMetric);
		let mut boxed = box_metric(metric);
		let reference: &'static mut dyn oa::ml::TrainingMetric =
			unsafe { &mut *(&mut *boxed as *mut dyn oa::ml::TrainingMetric) };
		self.training_mut()?.add_metric(reference);
		self._metrics.push(boxed);
		Ok(())
	}

	/// Attach one thread-safe live-control `TrainingSession` before training starts.
	///
	/// Optional `checkpoint`, `evaluate`, and `rebuild` callables run on the
	/// training loop thread at explicit safe points.
	#[pyo3(signature = (session, *, checkpoint=None, evaluate=None, rebuild=None))]
	pub fn attach_session(
		&mut self,
		session: &PythonTrainingSession,
		checkpoint: Option<Py<PyAny>>,
		evaluate: Option<Py<PyAny>>,
		rebuild: Option<Py<PyAny>>,
	) -> PyResult<()> {
		let mut handlers = oa::ml::TrainingSessionHandlers::new();
		if let Some(cb) = checkpoint {
			handlers = handlers.checkpoint(move || {
				Python::attach(|py| {
					cb.bind(py)
						.call0()
						.map(|_| ())
						.map_err(|e| oa::Error::callback(format!("session checkpoint handler raised: {e}")))
				})
			});
		}
		if let Some(cb) = evaluate {
			handlers = handlers.evaluate(move || {
				Python::attach(|py| {
					cb.bind(py)
						.call0()
						.map(|_| ())
						.map_err(|e| oa::Error::callback(format!("session evaluate handler raised: {e}")))
				})
			});
		}
		if let Some(cb) = rebuild {
			handlers = handlers.rebuild(move |command| {
				Python::attach(|py| {
					let payload = training_value_to_py(py, &command.value).map_err(|e| {
						oa::Error::callback(format!("session rebuild value conversion failed: {e}"))
					})?;
					cb.bind(py)
						.call1((payload,))
						.map(|_| ())
						.map_err(|e| oa::Error::callback(format!("session rebuild handler raised: {e}")))
				})
			});
		}
		self
			.training_mut()?
			.attach_session(&session.inner, handlers)
			.map_err(python_error)
	}

	/// Register an application-owned parameter on the attached control session.
	///
	/// `kind` is one of `'empty'`, `'bool'`, `'int'`, `'float'`, or `'str'`.
	/// `parameter_class` defaults to `'hot'` when `setter` is given and
	/// `'immutable'` otherwise; valid values are `'hot'`, `'recapture'`,
	/// `'rebuild'`, and `'immutable'`.
	#[pyo3(signature = (name, getter, *, setter=None, kind="float", parameter_class=None, minimum=None, maximum=None))]
	#[allow(clippy::too_many_arguments)]
	pub fn register_session_parameter(
		&mut self,
		name: &str,
		getter: Py<PyAny>,
		setter: Option<Py<PyAny>>,
		kind: &str,
		parameter_class: Option<&str>,
		minimum: Option<f64>,
		maximum: Option<f64>,
	) -> PyResult<()> {
		let value_kind = parse_value_kind(kind)?;
		let cls = match parameter_class {
			Some(raw) => parse_parameter_class(raw)?,
			None => {
				if setter.is_some() {
					oa::ml::TrainingParameterClass::Hot
				} else {
					oa::ml::TrainingParameterClass::Immutable
				}
			}
		};
		let get = move || {
			Python::attach(|py| {
				getter
					.bind(py)
					.call0()
					.and_then(|value| py_to_training_value(&value))
					.unwrap_or(oa::ml::TrainingValue::Empty)
			})
		};
		let mut desc = match (cls, setter) {
			(oa::ml::TrainingParameterClass::Immutable, _) => {
				oa::ml::TrainingParameterDesc::immutable(name, value_kind, get)
			}
			(mutable_class, Some(setter_fn)) => {
				let set = move |value: &oa::ml::TrainingValue| -> oa::Result<()> {
					Python::attach(|py| {
						let py_value = training_value_to_py(py, value).map_err(|e| {
							oa::Error::callback(format!("session parameter value conversion failed: {e}"))
						})?;
						setter_fn
							.bind(py)
							.call1((py_value,))
							.map(|_| ())
							.map_err(|e| oa::Error::callback(format!("session parameter setter raised: {e}")))
					})
				};
				oa::ml::TrainingParameterDesc::mutable(name, mutable_class, value_kind, get, set)
			}
			(_, None) => {
				return Err(PyValueError::new_err(
					"mutable training session parameter requires a setter",
				));
			}
		};
		match (minimum, maximum) {
			(Some(min), Some(max)) => {
				desc = desc.numeric_range(min, max);
			}
			(None, None) => {}
			_ => {
				return Err(PyValueError::new_err(
					"register_session_parameter requires both minimum and maximum when setting numeric_range",
				));
			}
		}
		self
			.training_mut()?
			.register_session_parameter(desc)
			.map_err(python_error)
	}

	/// Run one automatic training step: `prepare` returns the step's inputs
	/// (e.g. a `(input, target)` Matrix pair) and `record` maps them to the
	/// scalar `Matrix` loss; backward runs inside `record`. Returns `False`
	/// when the step budget is already exhausted.
	pub fn step(&mut self, prepare: Py<PyAny>, record: Py<PyAny>) -> PyResult<bool> {
		self
			.training_mut()?
			.step(
				move || call_prepare(&prepare),
				move |prepared| call_record(&record, prepared),
			)
			.map_err(python_error)
	}

	/// Begin one manual training step, firing lazy train/epoch begin hooks.
	pub fn begin_step(&mut self) -> PyResult<bool> {
		self.training_mut()?.begin_step().map_err(python_error)
	}

	/// Complete one manually authored eager step against an FP32 scalar loss.
	pub fn complete_step(&mut self, loss: &PythonMatrix) -> PyResult<()> {
		self
			.training_mut()?
			.complete_step(&loss.inner)
			.map_err(python_error)
	}

	/// Complete one manually authored eager AMP step under `GradScaler`.
	/// Returns whether the optimizer update applied (`False` on overflow skip).
	pub fn complete_step_scaled(
		&mut self,
		loss: &PythonMatrix,
		check: &PythonMatrix,
		scaler: &mut PythonGradScaler,
	) -> PyResult<bool> {
		self
			.training_mut()?
			.complete_step_scaled(&loss.inner, &check.inner, &mut scaler.inner)
			.map_err(python_error)
	}

	/// Fit supervised batches, optionally tracking accuracy and validating each epoch.
	/// Use a native DataLoader, PrefetchDataLoader, or a sized sequence of (input, target) pairs.
	/// The optional validation callable returns a ValidationResult.
	#[pyo3(signature = (model, batches, loss, *, epochs=1, categorical_accuracy=false, validation=None, checkpoint=None, resume=None, accumulation_steps=1, precision=None, scaler=None))]
	#[allow(clippy::too_many_arguments)]
	pub fn fit(
		&mut self,
		model: &Bound<'_, PyAny>,
		batches: &Bound<'_, PyAny>,
		loss: &Bound<'_, PyAny>,
		epochs: u64,
		categorical_accuracy: bool,
		validation: Option<&Bound<'_, PyAny>>,
		mut checkpoint: Option<PyRefMut<'_, PythonCheckpointManager>>,
		resume: Option<&crate::ml::checkpoint::PythonRunState>,
		accumulation_steps: u64,
		precision: Option<&PythonPrecisionPolicy>,
		mut scaler: Option<PyRefMut<'_, PythonGradScaler>>,
	) -> PyResult<PythonTrainingHistory> {
		let py = batches.py();
		let forward = model.getattr("forward")?;
		if model.hasattr("train")? {
			model.call_method0("train")?;
		}
		let needs_bridge = checkpoint.is_some() || scaler.is_some() || accumulation_steps > 1;
		let module_bridge = if needs_bridge {
			Some(build_module_bridge(model)?.ok_or_else(|| {
				pyo3::exceptions::PyTypeError::new_err(
					"checkpointed, accumulated, or scaled model must be a Module or expose all_parameters()",
				)
			})?)
		} else {
			None
		};
		let managed_parameters = if scaler.is_some() || accumulation_steps > 1 {
			Some(
				module_bridge
					.as_ref()
					.expect("module bridge required for scaled or accumulated fit")
					.all_parameters()
					.map_err(python_error)?,
			)
		} else {
			None
		};
		if let Some(state) = resume {
			if let Some(bridge) = module_bridge.as_ref() {
				oa::ml::restore_rng_states(bridge, &state.inner.rng_states).map_err(python_error)?;
			} else {
				let rng_states = collect_python_rng_states(model)?;
				let bridge = ParamListModule::from_params_and_rng_states(Vec::new(), rng_states)
					.map_err(python_error)?;
				oa::ml::restore_rng_states(&bridge, &state.inner.rng_states).map_err(python_error)?;
			}
		}
		let mut evaluate = validation.map(|evaluate| {
			move || {
				let result = evaluate.call0().map_err(callback_error)?;
				let result = result
					.extract::<PyRef<'_, PythonValidationResult>>()
					.map_err(|error| callback_error(error.into()))?;
				Ok(result.evaluation())
			}
		});
		let options = oa::ml::TrainingFitOptions {
			categorical_accuracy,
			validation: evaluate
				.as_mut()
				.map(|evaluate| evaluate as &mut dyn FnMut() -> _),
			checkpoint: checkpoint
				.as_mut()
				.zip(module_bridge.as_ref())
				.map(|(manager, model)| (&mut manager.inner, model as &dyn oa::ml::Module)),
			accumulation_steps,
			resume: resume.map(|state| state.inner.clone()),
			precision: precision.map(|policy| policy.inner),
			scaler: scaler.as_deref_mut().map(|scaler| &mut scaler.inner),
		};
		// Keep the Python borrow checked while user-defined model, loss, and
		// callback code can run. The Rust training owner already has the optimizer.
		let _borrow = borrow_optimizer_mut(self._optimizer.bind(py))?;
		let inner = self
			.inner
			.take()
			.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("training already finished"))?;
		let mut batch_source = PythonBatches::new(batches)?;
		if let Some(state) = resume {
			match &mut batch_source {
				PythonBatches::Loader(loader) => {
					loader
						.inner
						.seek(state.inner.epoch, state.inner.loader_cursor)
						.map_err(python_error)?;
				}
				PythonBatches::Prefetch(loader) => {
					loader
						.inner
						.seek(state.inner.epoch, state.inner.loader_cursor)
						.map_err(python_error)?;
				}
				PythonBatches::Sequence(_) => {}
			}
		}
		let result = if let Some(parameters) = managed_parameters.as_deref() {
			inner.fit_supervised_batches_with_parameters(
				epochs,
				batch_source.len()?,
				|epoch, index| batch_source.get(py, epoch, index),
				|inputs| call_prediction(&forward, inputs),
				|prediction, target| call_supervised_loss(loss, prediction, target),
				parameters,
				options,
			)
		} else {
			inner.fit_supervised_batches(
				epochs,
				batch_source.len()?,
				|epoch, index| batch_source.get(py, epoch, index),
				|inputs| call_prediction(&forward, inputs),
				|prediction, target| call_supervised_loss(loss, prediction, target),
				options,
			)
		};
		result
			.map(|inner| PythonTrainingHistory { inner })
			.map_err(python_error)
	}

	/// Fit using a custom forward/loss callable taking (input, target).
	/// Training owns backward and the optimizer update.
	#[pyo3(signature = (batches, step, *, epochs=1))]
	pub fn fit_with(
		&mut self,
		batches: &Bound<'_, PyAny>,
		step: &Bound<'_, PyAny>,
		epochs: u64,
	) -> PyResult<PythonTrainingHistory> {
		self.run_fit(batches, epochs, |batch| call_loss(step, batch))
	}

	/// Evaluate a prediction callable on a loader or (input, target) batches.
	/// Set the model to evaluation mode before passing its forward method.
	#[staticmethod]
	#[pyo3(signature = (predict, batches, loss, *, categorical_accuracy=false))]
	pub fn evaluate(
		predict: &Bound<'_, PyAny>,
		batches: &Bound<'_, PyAny>,
		loss: &Bound<'_, PyAny>,
		categorical_accuracy: bool,
	) -> PyResult<PythonValidationResult> {
		let py = batches.py();
		let forward = |input: &oa::Matrix| call_prediction(predict, input);
		let objective =
			|prediction: &oa::Matrix, target: &oa::Matrix| call_supervised_loss(loss, prediction, target);
		let result = if batches.is_instance_of::<PythonDataLoader>() {
			let mut loader = batches.cast::<PythonDataLoader>()?.try_borrow_mut()?;
			oa::ml::Training::evaluate_prediction_batches(
				&mut loader.inner,
				forward,
				objective,
				categorical_accuracy,
			)
		} else if batches.is_instance_of::<PythonPrefetchDataLoader>() {
			let mut loader = batches
				.cast::<PythonPrefetchDataLoader>()?
				.try_borrow_mut()?;
			loader.inner.reset_epoch(0).map_err(python_error)?;
			let iter = std::iter::from_fn(|| match loader.next_native_batch(py) {
				Ok(Some(batch)) => Some(Ok(batch)),
				Ok(None) => None,
				Err(error) => Some(Err(error)),
			});
			oa::ml::Training::evaluate_predictions(iter, forward, objective, categorical_accuracy)
		} else {
			let batches = batches.try_iter()?.map(|item| {
				item
					.and_then(|batch| extract_batch(&batch))
					.map_err(callback_error)
			});
			oa::ml::Training::evaluate_predictions(batches, forward, objective, categorical_accuracy)
		};
		result
			.map(PythonValidationResult::from_evaluation)
			.map_err(python_error)
	}

	/// Record non-finite-exempt source-unit accounting for the next step.
	pub fn record_source_units(&mut self, units: u64) -> PyResult<()> {
		self.training_mut()?.record_source_units(units);
		Ok(())
	}

	/// Request the loop to stop at the next lifecycle boundary.
	pub fn request_stop(&mut self) -> PyResult<()> {
		self.training_mut()?.request_stop();
		Ok(())
	}

	/// Return the immutable state snapshot.
	pub fn snapshot(&self) -> PyResult<PythonTrainingSnapshot> {
		Ok(PythonTrainingSnapshot::from_inner(
			self.training()?.snapshot(),
		))
	}

	/// Every metric committed to the shared history so far, in commit order.
	/// Remains readable after `finish`, which consumes the native iterator.
	pub fn committed_metrics(&self) -> Vec<PythonCommittedMetric> {
		let entries = match self.inner.as_ref() {
			Some(training) => training.committed_metrics(),
			None => &self.finished_committed,
		};
		entries
			.iter()
			.map(PythonCommittedMetric::from_inner)
			.collect()
	}

	/// The most recent committed value for `split`/`name`, when present.
	pub fn committed_metric(&self, split: &str, name: &str) -> Option<f64> {
		let entries = match self.inner.as_ref() {
			Some(training) => training.committed_metrics(),
			None => &self.finished_committed,
		};
		entries
			.iter()
			.rev()
			.find(|entry| entry.split == split && entry.name == name)
			.map(|entry| entry.value)
	}

	/// Return the captured program's execution-plan diagnostics, or `None`
	/// when the automatic step contract did not produce a captured program.
	pub fn program_diagnostics(&self) -> Option<PythonExecutionPlanDiagnostics> {
		self
			.inner
			.as_ref()?
			.training_program()
			.map(|program| PythonExecutionPlanDiagnostics {
				inner: program.diagnostics(),
			})
	}

	/// Return how many whole-program capture rejections continued eagerly.
	pub fn program_capture_fallback_count(&self) -> u64 {
		self
			.inner
			.as_ref()
			.map(|training| training.program_capture_fallback_count())
			.unwrap_or_default()
	}

	/// Report whole-program capture eligibility for this training run.
	pub fn capture_eligibility(&self) -> PyResult<PythonCaptureEligibility> {
		Ok(PythonCaptureEligibility {
			inner: self.training()?.capture_eligibility(),
		})
	}

	/// Consume the trainer and report the terminal snapshot.
	pub fn finish(&mut self) -> PyResult<PythonTrainingSnapshot> {
		let inner = self
			.inner
			.take()
			.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("training already finished"))?;
		self.finished_committed = inner.committed_metrics().to_vec();
		inner
			.finish()
			.map(PythonTrainingSnapshot::from_inner)
			.map_err(python_error)
	}

	pub fn __repr__(&self) -> String {
		format!(
			"Training(total_steps={}, batch_size={})",
			self.config.total_steps, self.config.batch_size,
		)
	}
}

impl PythonTraining {
	fn run_fit(
		&mut self,
		batches: &Bound<'_, PyAny>,
		epochs: u64,
		step: impl FnMut(&oa::data::Batch) -> oa::Result<oa::Matrix>,
	) -> PyResult<PythonTrainingHistory> {
		let py = batches.py();
		// Keep the Python borrow checked while user-defined model, loss, and
		// callback code can run. The Rust training owner already has the optimizer.
		let _borrow = borrow_optimizer_mut(self._optimizer.bind(py))?;
		let mut batches = PythonBatches::new(batches)?;
		let batches_per_epoch = batches.len()?;
		let inner = self
			.inner
			.take()
			.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("training already finished"))?;
		inner
			.fit_with(
				epochs,
				batches_per_epoch,
				|epoch, index| batches.get(py, epoch, index),
				step,
			)
			.map(|inner| PythonTrainingHistory { inner })
			.map_err(python_error)
	}

	fn training(&self) -> PyResult<&oa::ml::Training<'static, 'static>> {
		self
			.inner
			.as_ref()
			.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("training already finished"))
	}

	fn training_mut(&mut self) -> PyResult<&mut oa::ml::Training<'static, 'static>> {
		self
			.inner
			.as_mut()
			.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("training already finished"))
	}
}

fn extract_batch(batch: &Bound<'_, PyAny>) -> PyResult<oa::data::Batch> {
	let (input, target) =
		batch.extract::<(PyRef<'_, PythonMatrix>, Option<PyRef<'_, PythonMatrix>>)>()?;
	Ok(oa::data::Batch {
		x: input.inner.clone(),
		y: target.map(|target| target.inner.clone()),
	})
}

enum PythonBatches<'a, 'py> {
	Loader(PyRefMut<'py, PythonDataLoader>),
	Prefetch(PyRefMut<'py, PythonPrefetchDataLoader>),
	Sequence(&'a Bound<'py, PyAny>),
}

impl<'a, 'py> PythonBatches<'a, 'py> {
	fn new(value: &'a Bound<'py, PyAny>) -> PyResult<Self> {
		if value.is_instance_of::<PythonDataLoader>() {
			Ok(Self::Loader(
				value.cast::<PythonDataLoader>()?.try_borrow_mut()?,
			))
		} else if value.is_instance_of::<PythonPrefetchDataLoader>() {
			Ok(Self::Prefetch(
				value.cast::<PythonPrefetchDataLoader>()?.try_borrow_mut()?,
			))
		} else {
			Ok(Self::Sequence(value))
		}
	}

	fn len(&self) -> PyResult<u64> {
		match self {
			Self::Loader(loader) => Ok(loader.inner.num_batches() as u64),
			Self::Prefetch(loader) => Ok(loader.inner.num_batches() as u64),
			Self::Sequence(sequence) => Ok(sequence.len()? as u64),
		}
	}

	fn get(&mut self, py: Python<'_>, epoch: u64, index: u64) -> oa::Result<oa::data::Batch> {
		match self {
			Self::Loader(loader) => {
				if index == 0 {
					loader.inner.reset_epoch(epoch)?;
				}
				loader
					.inner
					.next_batch()?
					.ok_or_else(|| oa::Error::failed_precondition("training loader ran out of batches"))
			}
			Self::Prefetch(loader) => {
				if index == 0 {
					loader.inner.reset_epoch(epoch)?;
				}
				loader.next_native_batch(py)?.ok_or_else(|| {
					oa::Error::failed_precondition("training prefetch loader ran out of batches")
				})
			}
			Self::Sequence(sequence) => sequence
				.get_item(index)
				.and_then(|value| extract_batch(&value))
				.map_err(callback_error),
		}
	}
}

fn call_prediction(forward: &Bound<'_, PyAny>, input: &oa::Matrix) -> oa::Result<oa::Matrix> {
	let output = forward
		.call1((PythonMatrix::wrap(input.clone()),))
		.map_err(callback_error)?;
	extract_loss(&output)
}

fn call_supervised_loss(
	loss: &Bound<'_, PyAny>,
	prediction: &oa::Matrix,
	target: &oa::Matrix,
) -> oa::Result<oa::Matrix> {
	let output = loss
		.call1((
			PythonMatrix::wrap(prediction.clone()),
			PythonMatrix::wrap(target.clone()),
		))
		.map_err(callback_error)?;
	extract_loss(&output)
}

fn call_loss(step: &Bound<'_, PyAny>, batch: &oa::data::Batch) -> oa::Result<oa::Matrix> {
	let target = batch.y.clone().map(PythonMatrix::wrap);
	let result = step
		.call1((PythonMatrix::wrap(batch.x.clone()), target))
		.map_err(callback_error)?;
	extract_loss(&result)
}

fn extract_loss(result: &Bound<'_, PyAny>) -> oa::Result<oa::Matrix> {
	result
		.extract::<PyRef<'_, PythonMatrix>>()
		.map(|matrix| matrix.inner.clone())
		.map_err(|error| callback_error(error.into()))
}

fn callback_error(error: PyErr) -> oa::Error {
	oa::Error::callback(format!("training batch or objective raised: {error}"))
}

#[pyclass(name = "TrainingEpoch")]
#[derive(Clone)]
struct PythonTrainingEpoch {
	#[pyo3(get)]
	epoch: u64,
	#[pyo3(get)]
	batches: u64,
	#[pyo3(get)]
	samples: u64,
	#[pyo3(get)]
	loss: f64,
	#[pyo3(get)]
	metrics: Vec<(String, f64)>,
	#[pyo3(get)]
	validation: Option<PythonValidationResult>,
}

#[pyclass(name = "TrainingHistory")]
pub(crate) struct PythonTrainingHistory {
	inner: oa::ml::TrainingHistory,
}

#[pymethods]
impl PythonTrainingHistory {
	#[getter]
	fn epochs(&self) -> Vec<PythonTrainingEpoch> {
		self
			.inner
			.epochs
			.iter()
			.map(|epoch| PythonTrainingEpoch {
				epoch: epoch.epoch,
				batches: epoch.batches,
				samples: epoch.samples,
				loss: epoch.loss,
				metrics: epoch.metrics.clone(),
				validation: epoch
					.validation
					.map(PythonValidationResult::from_evaluation),
			})
			.collect()
	}

	#[getter]
	fn best_epoch(&self) -> Option<u64> {
		self.inner.best_epoch
	}

	#[getter]
	fn snapshot(&self) -> PythonTrainingSnapshot {
		PythonTrainingSnapshot::from_inner(self.inner.snapshot)
	}

	#[getter]
	fn precision(&self) -> PythonEffectivePrecision {
		PythonEffectivePrecision {
			inner: self.inner.precision,
		}
	}

	#[getter]
	fn capture_eligibility(&self) -> PythonCaptureEligibility {
		PythonCaptureEligibility {
			inner: self.inner.capture_eligibility.clone(),
		}
	}
}

// ── GpuTimingStats ────────────────────────────────────────────────────────────

/// Aggregate device time for completed, timestamped training steps.
#[pyclass(name = "GpuTimingStats")]
#[derive(Clone, Copy, Default)]
pub(crate) struct PythonGpuTimingStats {
	inner: oa::ml::GpuTimingStats,
}

#[pymethods]
impl PythonGpuTimingStats {
	#[getter]
	pub fn count(&self) -> u64 {
		self.inner.count
	}

	#[getter]
	pub fn mean_ms(&self) -> f64 {
		self.inner.mean_ms
	}

	#[getter]
	pub fn min_ms(&self) -> f64 {
		self.inner.min_ms
	}

	#[getter]
	pub fn max_ms(&self) -> f64 {
		self.inner.max_ms
	}

	#[getter]
	pub fn median_ms(&self) -> f64 {
		self.inner.median_ms
	}

	#[getter]
	pub fn p95_ms(&self) -> f64 {
		self.inner.p95_ms
	}

	#[getter]
	pub fn last_ms(&self) -> f64 {
		self.inner.last_ms
	}

	pub fn __repr__(&self) -> String {
		format!(
			"GpuTimingStats(count={}, mean_ms={:.3}, p95_ms={:.3})",
			self.inner.count, self.inner.mean_ms, self.inner.p95_ms,
		)
	}
}

// ── TrainingSnapshot ──────────────────────────────────────────────────────────

/// One metric value committed to the shared training history.
#[pyclass(name = "CommittedMetric")]
#[derive(Clone)]
pub(crate) struct PythonCommittedMetric {
	inner: oa::ml::CommittedMetric,
}

impl PythonCommittedMetric {
	pub(crate) fn from_inner(inner: &oa::ml::CommittedMetric) -> Self {
		Self {
			inner: inner.clone(),
		}
	}
}

#[pymethods]
impl PythonCommittedMetric {
	/// Epoch at commitment, one-based within the run's epoch schedule.
	#[getter]
	pub fn epoch(&self) -> u64 {
		self.inner.epoch
	}

	/// Completed step at commitment.
	#[getter]
	pub fn step(&self) -> u64 {
		self.inner.step
	}

	/// `train`, `validation`, `test`, or a caller-named evaluation split.
	#[getter]
	pub fn split(&self) -> &str {
		&self.inner.split
	}

	/// Stable snake_case metric identifier.
	#[getter]
	pub fn name(&self) -> &str {
		&self.inner.name
	}

	/// Committed value; units belong to the metric definition.
	#[getter]
	pub fn value(&self) -> f64 {
		self.inner.value
	}

	pub fn __repr__(&self) -> String {
		format!(
			"CommittedMetric(epoch={}, step={}, split={:?}, name={:?}, value={:.6})",
			self.inner.epoch, self.inner.step, self.inner.split, self.inner.name, self.inner.value,
		)
	}
}

/// Immutable state supplied to metrics and callbacks.
#[pyclass(name = "TrainingSnapshot")]
#[derive(Clone, Copy)]
pub(crate) struct PythonTrainingSnapshot {
	inner: oa::ml::TrainingSnapshot,
}

#[pymethods]
impl PythonTrainingSnapshot {
	#[getter]
	pub fn step_count(&self) -> u64 {
		self.inner.step_count()
	}

	#[getter]
	pub fn total_steps(&self) -> u64 {
		self.inner.total_steps()
	}

	#[getter]
	pub fn epoch(&self) -> u64 {
		self.inner.epoch()
	}

	#[getter]
	pub fn total_epochs(&self) -> u64 {
		self.inner.total_epochs()
	}

	#[getter]
	pub fn step_in_epoch(&self) -> u64 {
		self.inner.step_in_epoch()
	}

	#[getter]
	pub fn steps_in_epoch(&self) -> u64 {
		self.inner.steps_in_epoch()
	}

	#[getter]
	pub fn is_epoch_boundary(&self) -> bool {
		self.inner.is_epoch_boundary()
	}

	#[getter]
	pub fn is_last_step(&self) -> bool {
		self.inner.is_last_step()
	}

	#[getter]
	pub fn last_loss(&self) -> Option<f32> {
		self.inner.last_loss()
	}

	#[getter]
	pub fn total_samples(&self) -> u64 {
		self.inner.total_samples()
	}

	#[getter]
	pub fn total_units(&self) -> u64 {
		self.inner.total_units()
	}

	#[getter]
	pub fn total_source_units(&self) -> u64 {
		self.inner.total_source_units()
	}

	#[getter]
	pub fn elapsed_secs(&self) -> f64 {
		self.inner.elapsed().as_secs_f64()
	}

	#[getter]
	pub fn epoch_elapsed_secs(&self) -> f64 {
		self.inner.epoch_elapsed().as_secs_f64()
	}

	#[getter]
	pub fn training_mean_loss(&self) -> f64 {
		self.inner.training_mean_loss()
	}

	#[getter]
	pub fn epoch_mean_loss(&self) -> f64 {
		self.inner.epoch_mean_loss()
	}

	#[getter]
	pub fn attempted_updates(&self) -> u64 {
		self.inner.attempted_updates()
	}

	#[getter]
	pub fn applied_updates(&self) -> u64 {
		self.inner.applied_updates()
	}

	#[getter]
	pub fn skipped_updates(&self) -> u64 {
		self.inner.skipped_updates()
	}

	pub fn wall_ms_per_step(&self) -> f64 {
		self.inner.wall_ms_per_step()
	}

	pub fn wall_samples_per_second(&self) -> f64 {
		self.inner.wall_samples_per_second()
	}

	pub fn gpu_timing_stats(&self) -> PythonGpuTimingStats {
		PythonGpuTimingStats {
			inner: self.inner.gpu_timing_stats(),
		}
	}

	pub fn __repr__(&self) -> String {
		format!(
			"TrainingSnapshot(step={}, epoch={}, loss={:?})",
			self.inner.step_count(),
			self.inner.epoch(),
			self.inner.last_loss(),
		)
	}
}

impl PythonTrainingSnapshot {
	pub(crate) fn from_inner(inner: oa::ml::TrainingSnapshot) -> Self {
		Self { inner }
	}

	pub(crate) fn inner(&self) -> oa::ml::TrainingSnapshot {
		self.inner
	}
}

// ── TrainingConfig ──────────────────────────────────────────────────────────

/// Configuration for one explicit training loop.
#[pyclass(name = "TrainingConfig")]
#[derive(Clone)]
pub(crate) struct PythonTrainingConfig {
	pub(crate) inner: oa::ml::TrainingConfig,
}

#[pymethods]
impl PythonTrainingConfig {
	#[new]
	#[pyo3(signature = (
		total_steps = 0,
		initial_step = 0,
		steps_per_epoch = 0,
		batch_size = 1,
		sequence_length = 0,
		sequence_unit = "token",
		source_units_per_sample = 0.0,
		source_unit = "byte",
		timer_name = "training_step",
		enable_gpu_timing = false,
	))]
	#[allow(clippy::too_many_arguments)]
	pub fn new(
		total_steps: u64,
		initial_step: u64,
		steps_per_epoch: u64,
		batch_size: u64,
		sequence_length: u64,
		sequence_unit: &str,
		source_units_per_sample: f64,
		source_unit: &str,
		timer_name: &str,
		enable_gpu_timing: bool,
	) -> Self {
		Self {
			inner: oa::ml::TrainingConfig {
				total_steps,
				initial_step,
				steps_per_epoch,
				batch_size,
				sequence_length,
				sequence_unit: sequence_unit.into(),
				source_units_per_sample,
				source_unit: source_unit.into(),
				timer_name: timer_name.into(),
				enable_gpu_timing,
				..oa::ml::TrainingConfig::default()
			},
		}
	}

	#[getter]
	pub fn total_steps(&self) -> u64 {
		self.inner.total_steps
	}

	#[getter]
	pub fn initial_step(&self) -> u64 {
		self.inner.initial_step
	}

	#[getter]
	pub fn steps_per_epoch(&self) -> u64 {
		self.inner.steps_per_epoch
	}

	#[getter]
	pub fn batch_size(&self) -> u64 {
		self.inner.batch_size
	}

	#[getter]
	pub fn sequence_length(&self) -> u64 {
		self.inner.sequence_length
	}

	#[getter]
	pub fn sequence_unit(&self) -> &str {
		&self.inner.sequence_unit
	}

	#[getter]
	pub fn source_units_per_sample(&self) -> f64 {
		self.inner.source_units_per_sample
	}

	#[getter]
	pub fn source_unit(&self) -> &str {
		&self.inner.source_unit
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
			"TrainingConfig(total_steps={}, batch={}, epochs={})",
			self.inner.total_steps, self.inner.batch_size, self.inner.steps_per_epoch,
		)
	}
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonTraining>()?;
	module.add_class::<PythonTrainingEpoch>()?;
	module.add_class::<PythonTrainingHistory>()?;
	module.add_class::<PythonGpuTimingStats>()?;
	module.add_class::<PythonTrainingSnapshot>()?;
	module.add_class::<PythonCommittedMetric>()?;
	module.add_class::<PythonTrainingConfig>()?;
	Ok(())
}
