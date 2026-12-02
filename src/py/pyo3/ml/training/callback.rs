use std::sync::{
	Arc,
	atomic::{AtomicBool, Ordering},
};

use pyo3::prelude::*;

use crate::error::python_error;

use super::iterator::{PythonCommittedMetric, PythonTrainingConfig, PythonTrainingSnapshot};

// ── Transient callback context ───────────────────────────────────────────────

/// Mutable lifecycle surface passed to Python callback hooks.
///
/// The context is valid only for the duration of the hook invocation; calling
/// it afterwards raises. It mirrors the native `TrainingCallbackContext`
/// commit surface so Python callbacks participate in the committed-metrics
/// history bus exactly like native ones.
#[pyclass(name = "TrainingCallbackContext", unsendable)]
pub(crate) struct PythonCallbackContext {
	ctx: *mut oa::ml::TrainingCallbackContext<'static>,
	alive: Arc<AtomicBool>,
}

impl PythonCallbackContext {
	/// Wrap the borrowed native context for one synchronous hook invocation.
	///
	/// The caller must clear `alive` when the invocation returns; every method
	/// re-checks the flag before dereferencing, so a context object the Python
	/// callee stashed away fails closed instead of touching dead memory.
	pub(crate) fn wrap<'a, 'b>(
		ctx: &'a mut oa::ml::TrainingCallbackContext<'b>,
		alive: Arc<AtomicBool>,
	) -> Self {
		// SAFETY: the pointer is dereferenced only while `alive` is set, and
		// the caller clears `alive` before the borrow ends. Python is confined
		// to the calling thread by the GIL acquisition in `call_hook`, so no
		// concurrent access exists.
		// Lifetimes are erased in the raw pointer; the `alive` guard bounds the
		// dereference window (see `live`).
		let ctx = ctx as *mut oa::ml::TrainingCallbackContext<'b> as _;
		Self { ctx, alive }
	}

	// The mutable reborrow is sound because `alive` certifies the original
	// borrow is active on this thread and the GIL confines access to it.
	#[allow(clippy::mut_from_ref)]
	fn live(&self) -> PyResult<&mut oa::ml::TrainingCallbackContext<'static>> {
		if !self.alive.load(Ordering::Acquire) {
			return Err(python_error(oa::Error::failed_precondition(
				"training callback context is only valid during the hook invocation",
			)));
		}
		// SAFETY: `alive` is set, so the borrow this pointer was derived from is
		// still active on this thread (see `wrap`).
		Ok(unsafe { &mut *self.ctx })
	}
}

#[pymethods]
impl PythonCallbackContext {
	/// Immutable state at this lifecycle boundary.
	pub fn snapshot(&self) -> PyResult<PythonTrainingSnapshot> {
		Ok(PythonTrainingSnapshot::from_inner(self.live()?.snapshot()))
	}

	/// Commit one metric value to the shared training history.
	pub fn commit_metric(&mut self, split: &str, name: &str, value: f64) -> PyResult<()> {
		self.live()?.commit_metric(split, name, value);
		Ok(())
	}

	/// Every metric committed so far, in commit order.
	pub fn committed_metrics(&self) -> PyResult<Vec<PythonCommittedMetric>> {
		Ok(
			self
				.live()?
				.committed_metrics()
				.iter()
				.map(PythonCommittedMetric::from_inner)
				.collect(),
		)
	}

	/// The most recent committed value for `split`/`name`, when present.
	pub fn latest_committed(&self, split: &str, name: &str) -> PyResult<Option<f64>> {
		Ok(self.live()?.latest_committed(split, name))
	}
}

// ── Python → dyn TrainingCallback adapter ────────────────────────────────────

/// Calls one Python object's lifecycle hook methods.
///
/// Only hooks the Python object has are called; all others return `Continue`.
/// The return value of each hook is interpreted as: `True` → `Stop`,
/// anything else (including `None`) → `Continue`.
struct PyCallbackAdapter {
	obj: Py<PyAny>,
}

impl oa::ml::TrainingCallback for PyCallbackAdapter {
	fn on_train_begin(
		&mut self,
		ctx: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		call_hook(&self.obj, "on_train_begin", ctx)
	}

	fn on_epoch_begin(
		&mut self,
		ctx: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		call_hook(&self.obj, "on_epoch_begin", ctx)
	}

	fn on_step_end(
		&mut self,
		ctx: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		call_hook(&self.obj, "on_step_end", ctx)
	}

	fn on_epoch_end(
		&mut self,
		ctx: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		call_hook(&self.obj, "on_epoch_end", ctx)
	}

	fn on_train_end(
		&mut self,
		ctx: &mut oa::ml::TrainingCallbackContext<'_>,
	) -> oa::Result<oa::ml::TrainingControl> {
		call_hook(&self.obj, "on_train_end", ctx)
	}
}

fn call_hook(
	obj: &Py<PyAny>,
	method: &str,
	ctx: &mut oa::ml::TrainingCallbackContext<'_>,
) -> oa::Result<oa::ml::TrainingControl> {
	Python::attach(|py| {
		let bound = obj.bind(py);
		if bound.hasattr(method).unwrap_or(false) {
			let snap = PythonTrainingSnapshot::from_inner(ctx.snapshot());
			let alive = Arc::new(AtomicBool::new(true));
			let context = Py::new(py, PythonCallbackContext::wrap(ctx, Arc::clone(&alive)))
				.map_err(|e| oa::Error::callback(format!("callback context allocation failed: {e}")))?;
			let result = bound.call_method1(method, (snap, &context));
			alive.store(false, Ordering::Release);
			let result = result.map_err(|e| oa::Error::callback(format!("{method} raised: {e}")))?;
			let stop = result.extract::<bool>().unwrap_or(false);
			if stop {
				return Ok(oa::ml::TrainingControl::Stop);
			}
		}
		Ok(oa::ml::TrainingControl::Continue)
	})
}
// ── Helper: box a Python object as a static callback/metric ──────────────────

pub(crate) fn box_callback(obj: &Bound<'_, PyAny>) -> Box<dyn oa::ml::TrainingCallback> {
	Box::new(PyCallbackAdapter {
		obj: obj.clone().unbind(),
	})
}

// ── EarlyStopMode ─────────────────────────────────────────────────────────────

/// Improvement direction for `EarlyStoppingCallback`.
#[pyclass(name = "EarlyStopMode", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PythonEarlyStopMode {
	Min = 0,
	Max = 1,
}

impl From<PythonEarlyStopMode> for oa::ml::EarlyStopMode {
	fn from(value: PythonEarlyStopMode) -> Self {
		match value {
			PythonEarlyStopMode::Min => oa::ml::EarlyStopMode::Min,
			PythonEarlyStopMode::Max => oa::ml::EarlyStopMode::Max,
		}
	}
}

// ── ProgressBarCallback ───────────────────────────────────────────────────────────────

/// Throttled Keras/tqdm-style wall-throughput progress display.
#[pyclass(name = "ProgressBarCallback", unsendable)]
pub(crate) struct PythonProgressBarCallback {
	pub(crate) inner: oa::ml::ProgressBarCallback,
}

#[pymethods]
impl PythonProgressBarCallback {
	/// Construct with the given bar cell width.
	#[new]
	#[pyo3(signature = (width = 10))]
	pub fn new(width: usize) -> Self {
		Self {
			inner: oa::ml::ProgressBarCallback::new(width),
		}
	}

	/// Enable or suppress the `epoch N/M` header line.
	pub fn set_show_epoch_header(&mut self, show: bool) {
		self.inner.set_show_epoch_header(show);
	}

	/// Format one progress line without writing it.
	pub fn render_line(
		&self,
		snapshot: &PythonTrainingSnapshot,
		config: &PythonTrainingConfig,
	) -> String {
		self.inner.render_line(snapshot.inner(), &config.inner)
	}

	pub fn __repr__(&self) -> &str {
		"ProgressBarCallback"
	}
}

// ── SummaryCallback ───────────────────────────────────────────────────────────

/// Final loss, wall-time, device-time, throughput, and run summary.
#[pyclass(name = "SummaryCallback", unsendable)]
pub(crate) struct PythonSummaryCallback {
	pub(crate) inner: oa::ml::SummaryCallback,
}

#[pymethods]
impl PythonSummaryCallback {
	#[new]
	#[pyo3(signature = (track_initial_loss = true))]
	pub fn new(track_initial_loss: bool) -> Self {
		Self {
			inner: oa::ml::SummaryCallback::new_with_initial_loss(track_initial_loss),
		}
	}

	/// Return the latest committed metrics observed from the shared bus.
	pub fn committed_metrics(&self) -> Vec<PythonCommittedMetric> {
		self
			.inner
			.committed_metrics()
			.iter()
			.map(PythonCommittedMetric::from_inner)
			.collect()
	}

	/// Format the complete summary without writing it.
	pub fn render_report(
		&self,
		snapshot: &PythonTrainingSnapshot,
		config: &PythonTrainingConfig,
	) -> String {
		self.inner.render_report(snapshot.inner(), &config.inner)
	}

	pub fn __repr__(&self) -> &str {
		"SummaryCallback"
	}
}

// ── EarlyStoppingCallback ─────────────────────────────────────────────────────────────

/// Cooperative epoch-boundary early stopping.
#[pyclass(name = "EarlyStoppingCallback", unsendable)]
pub(crate) struct PythonEarlyStoppingCallback {
	pub(crate) inner: oa::ml::EarlyStoppingCallback,
}

#[pymethods]
impl PythonEarlyStoppingCallback {
	/// Monitor the completed epoch's mean training loss.
	#[new]
	#[pyo3(signature = (patience = 5, min_delta = 1e-4, mode = PythonEarlyStopMode::Min))]
	pub fn new(patience: u64, min_delta: f64, mode: PythonEarlyStopMode) -> PyResult<Self> {
		if patience == 0 {
			return Err(pyo3::exceptions::PyValueError::new_err(
				"patience must be at least 1",
			));
		}
		oa::ml::EarlyStoppingCallback::new(patience, min_delta, mode.into())
			.map(|inner| Self { inner })
			.map_err(python_error)
	}

	/// Monitor a validation metric shared with a `ValidationCallback`.
	///
	/// Register validation before this callback. A missing or non-finite
	/// validation result fails the lifecycle instead of silently counting a
	/// non-improving epoch.
	#[classmethod]
	pub fn with_validation_metric(
		_cls: &Bound<'_, pyo3::types::PyType>,
		patience: u64,
		min_delta: f64,
		mode: PythonEarlyStopMode,
		metric: &PythonValidationMetric,
	) -> PyResult<Self> {
		if patience == 0 {
			return Err(pyo3::exceptions::PyValueError::new_err(
				"patience must be at least 1",
			));
		}
		oa::ml::EarlyStoppingCallback::new_with_validation_metric(
			patience,
			min_delta,
			mode.into(),
			metric.inner.clone(),
		)
		.map(|inner| Self { inner })
		.map_err(python_error)
	}

	/// Monitor the latest value committed to the shared history bus under
	/// `split`/`name`.
	///
	/// The committing callback must register before early stopping so the
	/// value exists at the boundary; a missing committed value is a
	/// configuration error.
	#[classmethod]
	pub fn with_committed(
		_cls: &Bound<'_, pyo3::types::PyType>,
		patience: u64,
		min_delta: f64,
		mode: PythonEarlyStopMode,
		split: &str,
		name: &str,
	) -> PyResult<Self> {
		oa::ml::EarlyStoppingCallback::new_with_committed(patience, min_delta, mode.into(), split, name)
			.map(|inner| Self { inner })
			.map_err(python_error)
	}

	#[getter]
	pub fn should_stop(&self) -> bool {
		self.inner.should_stop()
	}

	#[getter]
	pub fn best(&self) -> f64 {
		self.inner.best()
	}

	#[getter]
	pub fn bad_epochs(&self) -> u64 {
		self.inner.bad_epochs()
	}

	/// Capture `(best, bad_epochs)` criteria for `.runstate` persistence.
	pub fn capture_state(&self) -> (f64, u64) {
		let state = self.inner.capture_state();
		(state.best, state.bad_epochs)
	}

	/// Restore `(best, bad_epochs)` criteria from a `.runstate` companion.
	pub fn restore_state(&mut self, best: f64, bad_epochs: u64) -> PyResult<()> {
		self
			.inner
			.restore_state(oa::ml::EarlyStoppingState { best, bad_epochs })
			.map_err(python_error)
	}

	pub fn __repr__(&self) -> String {
		format!(
			"EarlyStoppingCallback(best={:.6}, bad_epochs={})",
			self.inner.best(),
			self.inner.bad_epochs(),
		)
	}
}

// ── CsvLoggerCallback ─────────────────────────────────────────────────────────────────

/// Buffered one-row-per-completed-step CSV training logger.
///
/// Pass to `add_callback` on any trainer. The file is created when training
/// begins and flushed/closed at `on_train_end`.
#[pyclass(name = "CsvLoggerCallback", unsendable)]
pub(crate) struct PythonCsvLoggerCallback {
	pub(crate) inner: oa::ml::CsvLoggerCallback,
}

#[pymethods]
impl PythonCsvLoggerCallback {
	/// Construct a logger that will write (and truncate) `path` on training begin,
	/// optionally streaming committed epoch/bus metrics into `metrics_path`.
	#[new]
	#[pyo3(signature = (path, metrics_path = None))]
	pub fn new(path: &str, metrics_path: Option<&str>) -> Self {
		let mut inner = oa::ml::CsvLoggerCallback::new(path);
		if let Some(mp) = metrics_path {
			inner = inner.with_metrics_path(mp);
		}
		Self { inner }
	}

	/// Return the configured output path.
	pub fn path(&self) -> String {
		self.inner.path().to_string_lossy().into_owned()
	}

	/// Return the optional committed-metrics companion CSV path.
	pub fn metrics_path(&self) -> Option<String> {
		self
			.inner
			.metrics_path()
			.map(|path| path.to_string_lossy().into_owned())
	}

	pub fn __repr__(&self) -> String {
		format!("CsvLoggerCallback(path={:?})", self.inner.path())
	}
}

// ── ValidationResult ──────────────────────────────────────────────────────────

/// Aggregate returned by one application-owned validation pass.
#[pyclass(name = "ValidationResult")]
#[derive(Clone, Copy, Default)]
pub(crate) struct PythonValidationResult {
	pub(crate) inner: oa::ml::ValidationResult,
	pub(crate) correct: Option<u64>,
}

#[pymethods]
impl PythonValidationResult {
	/// Construct from raw validation aggregates.
	#[new]
	#[pyo3(signature = (loss = f64::NAN, batches = 0, samples = 0, *, correct=None))]
	pub fn new(loss: f64, batches: u64, samples: u64, correct: Option<u64>) -> Self {
		Self {
			inner: oa::ml::ValidationResult {
				loss,
				batches,
				samples,
			},
			correct,
		}
	}

	#[getter]
	pub fn loss(&self) -> f64 {
		self.inner.loss
	}

	#[getter]
	pub fn batches(&self) -> u64 {
		self.inner.batches
	}

	#[getter]
	pub fn samples(&self) -> u64 {
		self.inner.samples
	}

	#[getter]
	pub fn correct(&self) -> Option<u64> {
		self.correct
	}

	#[getter]
	pub fn accuracy(&self) -> Option<f64> {
		self.evaluation().accuracy()
	}

	pub fn __repr__(&self) -> String {
		format!(
			"ValidationResult(loss={:.6}, batches={}, samples={})",
			self.inner.loss, self.inner.batches, self.inner.samples,
		)
	}
}

impl PythonValidationResult {
	pub(crate) fn from_evaluation(report: oa::ml::EvaluationReport) -> Self {
		Self {
			inner: report.summary,
			correct: report.correct,
		}
	}

	pub(crate) fn evaluation(self) -> oa::ml::EvaluationReport {
		oa::ml::EvaluationReport {
			summary: self.inner,
			correct: self.correct,
		}
	}
}

// ── ValidationMetric ──────────────────────────────────────────────────────────

/// Cloneable observation handle for the latest completed validation loss.
///
/// Clone this before passing it to `EarlyStoppingCallback` so
/// they share the same live value without running validation again.
#[pyclass(name = "ValidationMetric", unsendable)]
#[derive(Clone)]
pub(crate) struct PythonValidationMetric {
	pub(crate) inner: oa::ml::ValidationMetric,
}

#[pymethods]
impl PythonValidationMetric {
	/// Return the stable display name.
	#[getter]
	pub fn name(&self) -> &str {
		self.inner.name()
	}

	/// Return the latest finite validation loss, or `None` before a valid result.
	pub fn value(&self) -> Option<f64> {
		self.inner.value()
	}

	/// Return the latest validation loss, or `NaN` before a valid result.
	pub fn result(&self) -> f64 {
		self.inner.result()
	}

	pub fn __repr__(&self) -> String {
		format!(
			"ValidationMetric(name={:?}, value={:?})",
			self.inner.name(),
			self.inner.value(),
		)
	}
}

// ── ValidationCallback ────────────────────────────────────────────────────────────────

/// Runs application-owned inference validation at completed lifecycle boundaries.
///
/// The `evaluate` callable receives a `TrainingSnapshot` and must return a
/// `ValidationResult`. Pass the `.metric()` handle to `EarlyStoppingCallback`
/// before adding the callbacks.
#[pyclass(name = "ValidationCallback", unsendable)]
pub(crate) struct PythonValidationCallback {
	// ValidationCallback<'eval> takes Box<dyn FnMut(...) + 'eval>.
	// We satisfy 'eval = 'static by storing a Py<PyAny> and acquiring the GIL.
	pub(crate) inner: oa::ml::ValidationCallback<'static>,
}

#[pymethods]
impl PythonValidationCallback {
	/// Construct with a Python callable `evaluate(snapshot) -> ValidationResult`.
	///
	/// `metric_name` is the name used in logs and downstream callbacks.
	/// `step_interval` controls how often the callable is invoked for step-only
	/// training (0 = only at train end).
	#[new]
	#[pyo3(signature = (evaluate, metric_name = "val_loss", step_interval = 0))]
	pub fn new(
		py: Python<'_>,
		evaluate: Py<PyAny>,
		metric_name: &str,
		step_interval: u64,
	) -> PyResult<Self> {
		// Validate that evaluate is callable before handing it to Rust.
		if !evaluate.bind(py).is_callable() {
			return Err(pyo3::exceptions::PyTypeError::new_err(
				"evaluate must be a callable (got non-callable object)",
			));
		}
		let inner = oa::ml::ValidationCallback::new(
			move |snapshot: oa::ml::TrainingSnapshot| {
				Python::attach(|py| {
					let snap = PythonTrainingSnapshot::from_inner(snapshot);
					let result = evaluate
						.bind(py)
						.call1((snap,))
						.map_err(|e| oa::Error::callback(format!("validation callable raised: {e}")))?;
					let vr = result
						.extract::<PyRef<PythonValidationResult>>()
						.map_err(|e| {
							oa::Error::callback(format!("validation must return ValidationResult: {e}"))
						})?;
					Ok(vr.inner)
				})
			},
			metric_name,
			step_interval,
		)
		.map_err(python_error)?;
		Ok(Self { inner })
	}

	/// Clone the shared metric observation handle.
	pub fn metric(&self) -> PythonValidationMetric {
		PythonValidationMetric {
			inner: self.inner.metric(),
		}
	}

	/// Return the most recent raw evaluation result.
	pub fn last_result(&self) -> PythonValidationResult {
		PythonValidationResult {
			inner: self.inner.last_result(),
			correct: None,
		}
	}

	pub fn __repr__(&self) -> &str {
		"ValidationCallback"
	}
}

// ── LearningRateCallback ─────────────────────────────────────────────────────

/// Applies a learning-rate schedule after every completed optimizer step.
///
/// The schedule is borrowed via raw pointer (same pin contract as the trainers).
/// Pass the same scheduler Python object you constructed — it must outlive this
/// `LearningRateCallback` object.
#[pyclass(name = "LearningRateCallback", unsendable)]
pub(crate) struct PythonLearningRateCallback {
	// Owns the schedule as a Py<PyAny> to keep it alive, and holds a static
	// borrow through a Box<dyn LrScheduler> adapter.
	_schedule: Py<PyAny>,
	_boxed: Box<PyLrSchedulerAdapter>,
	// Stored to keep the `LrScheduler` alive; not read directly.
	#[allow(dead_code)]
	pub(crate) inner: oa::ml::LearningRateCallback<'static>,
}

pub(crate) struct PyLrSchedulerAdapter {
	pub(crate) obj: Py<PyAny>,
}

impl oa::ml::LrScheduler for PyLrSchedulerAdapter {
	fn learning_rate(&self, step: u64) -> f32 {
		Python::attach(|py| {
			self
				.obj
				.bind(py)
				.call_method1("learning_rate", (step,))
				.and_then(|v| v.extract::<f32>())
				.unwrap_or(0.0)
		})
	}
}

#[pymethods]
impl PythonLearningRateCallback {
	/// Wrap any scheduler object that has a `learning_rate(step) -> float` method.
	#[new]
	pub fn new(py: Python<'_>, schedule: Py<PyAny>) -> Self {
		let boxed = Box::new(PyLrSchedulerAdapter {
			obj: schedule.clone_ref(py),
		});
		// SAFETY: boxed lives in _boxed which is in the same struct, dropped after inner.
		let sched_ref: &'static dyn oa::ml::LrScheduler =
			unsafe { &*(&*boxed as *const dyn oa::ml::LrScheduler) };
		let inner = oa::ml::LearningRateCallback::new(sched_ref);
		Self {
			_schedule: schedule,
			_boxed: boxed,
			inner,
		}
	}

	pub fn __repr__(&self) -> &str {
		"LearningRateCallback"
	}
}

// ── TrainingPhase ─────────────────────────────────────────────────────────────

/// One consecutive epoch range in a `PhaseCallback`.
#[pyclass(name = "TrainingPhase")]
#[derive(Clone)]
pub(crate) struct PythonTrainingPhase {
	pub(crate) inner: oa::ml::TrainingPhase,
}

#[pymethods]
impl PythonTrainingPhase {
	/// Construct a named phase with aggregate epoch and step counts.
	#[new]
	pub fn new(id: &str, epochs: u64, steps: u64) -> PyResult<Self> {
		oa::ml::TrainingPhase::new(id, epochs, steps)
			.map(|inner| Self { inner })
			.map_err(python_error)
	}

	#[getter]
	pub fn id(&self) -> &str {
		self.inner.id()
	}

	#[getter]
	pub fn epochs(&self) -> u64 {
		self.inner.epochs()
	}

	#[getter]
	pub fn steps(&self) -> u64 {
		self.inner.steps()
	}

	pub fn __repr__(&self) -> String {
		format!(
			"TrainingPhase(id={:?}, epochs={}, steps={})",
			self.inner.id(),
			self.inner.epochs(),
			self.inner.steps(),
		)
	}
}

// ── PhaseCallback ─────────────────────────────────────────────────────────────

/// Consecutive phase policy over one `Training` lifecycle.
///
/// The optional `on_phase_begin` callable receives `(phase_index: int,
/// phase: TrainingPhase)` and may update the optimizer's learning rate etc.
/// The Python hook receives no optimizer borrow. Use `ReduceOnPlateauScheduler` or
/// `LearningRateCallback` for programmatic LR changes.
#[pyclass(name = "PhaseCallback", unsendable)]
pub(crate) struct PythonPhaseCallback {
	// PhaseCallback<'hook> can hold a mutable FnMut hook with 'hook lifetime.
	// We satisfy 'hook = 'static via a Py<PyAny>-based closure.
	pub(crate) inner: oa::ml::PhaseCallback<'static>,
}

#[pymethods]
impl PythonPhaseCallback {
	/// Construct an empty phase schedule.
	#[new]
	pub fn new() -> Self {
		Self {
			inner: oa::ml::PhaseCallback::new(),
		}
	}

	/// Append a consecutive phase by id, epoch count, and aggregate step count.
	pub fn add_phase(&mut self, id: &str, epochs: u64, steps: u64) -> PyResult<()> {
		self
			.inner
			.add_phase(id, epochs, steps)
			.map_err(python_error)
	}

	/// Install a hook called once at the start of each phase.
	///
	/// The callable receives `(phase_index: int, phase: TrainingPhase)`.
	pub fn set_on_phase_begin(&mut self, hook: Py<PyAny>) {
		self
			.inner
			.set_on_phase_begin(move |index, phase, _optimizer| {
				Python::attach(|py| {
					let py_phase = PythonTrainingPhase {
						inner: phase.clone(),
					};
					hook
						.bind(py)
						.call1((index, py_phase))
						.map(|_| ())
						.map_err(|e| oa::Error::callback(format!("on_phase_begin raised: {e}")))
				})
			});
	}

	/// Return all configured phases in execution order.
	pub fn phases(&self) -> Vec<PythonTrainingPhase> {
		self
			.inner
			.phases()
			.iter()
			.map(|p| PythonTrainingPhase { inner: p.clone() })
			.collect()
	}

	/// Return the currently entered phase index, or `None`.
	pub fn current_phase(&self) -> Option<usize> {
		self.inner.current_phase()
	}

	/// Return the aggregate epoch count.
	pub fn total_epochs(&self) -> u64 {
		self.inner.total_epochs()
	}

	/// Return the aggregate step count.
	pub fn total_steps(&self) -> u64 {
		self.inner.total_steps()
	}

	pub fn __repr__(&self) -> String {
		format!("PhaseCallback(phases={})", self.inner.phases().len())
	}
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonEarlyStopMode>()?;
	module.add_class::<PythonCallbackContext>()?;
	module.add_class::<PythonProgressBarCallback>()?;
	module.add_class::<PythonSummaryCallback>()?;
	module.add_class::<PythonEarlyStoppingCallback>()?;
	module.add_class::<PythonCsvLoggerCallback>()?;
	module.add_class::<PythonValidationResult>()?;
	module.add_class::<PythonValidationMetric>()?;
	module.add_class::<PythonValidationCallback>()?;
	module.add_class::<PythonLearningRateCallback>()?;
	module.add_class::<PythonTrainingPhase>()?;
	module.add_class::<PythonPhaseCallback>()?;
	Ok(())
}
