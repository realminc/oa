use std::sync::{
	Arc,
	atomic::{AtomicBool, Ordering},
};

use pyo3::prelude::*;

use crate::error::python_error;

use super::{callback::PythonCallbackContext, iterator::PythonTrainingSnapshot};

// ── Python → dyn TrainingMetric adapter ──────────────────────────────────────

struct PyMetricAdapter {
	obj: Py<PyAny>,
	name_cache: String,
	result_cache: f64,
}

impl PyMetricAdapter {
	fn new(obj: Py<PyAny>) -> Self {
		let name = Python::attach(|py| {
			obj
				.bind(py)
				.getattr("name")
				.and_then(|n| n.extract::<String>())
				.unwrap_or_else(|_| "metric".into())
		});
		Self {
			obj,
			name_cache: name,
			result_cache: 0.0,
		}
	}
}

impl oa::ml::TrainingMetric for PyMetricAdapter {
	fn name(&self) -> &str {
		&self.name_cache
	}

	fn reset(&mut self) {
		Python::attach(|py| {
			let bound = self.obj.bind(py);
			if bound.hasattr("reset").unwrap_or(false) {
				let _ = bound.call_method0("reset");
			}
		});
		self.result_cache = 0.0;
	}

	fn update_step(&mut self, state: oa::ml::TrainingSnapshot) {
		let snap = PythonTrainingSnapshot::from_inner(state);
		self.result_cache = Python::attach(|py| {
			let bound = self.obj.bind(py);
			if bound.hasattr("update_step").unwrap_or(false) {
				let _ = bound.call_method1("update_step", (snap,));
			}
			bound
				.call_method0("result")
				.and_then(|v| v.extract::<f64>())
				.unwrap_or(self.result_cache)
		});
	}

	fn result(&self) -> f64 {
		self.result_cache
	}

	fn observe_batch(&mut self, prediction: &oa::Matrix, target: &oa::Matrix) -> oa::Result<()> {
		use crate::matrix::PythonMatrix;
		Python::attach(|py| {
			let bound = self.obj.bind(py);
			if !bound.hasattr("observe_batch").unwrap_or(false) {
				return Ok(());
			}
			let prediction = Py::new(
				py,
				PythonMatrix {
					inner: prediction.clone(),
				},
			)
			.map_err(|e| oa::Error::callback(format!("prediction wrapper allocation failed: {e}")))?;
			let target = Py::new(
				py,
				PythonMatrix {
					inner: target.clone(),
				},
			)
			.map_err(|e| oa::Error::callback(format!("target wrapper allocation failed: {e}")))?;
			bound
				.call_method1("observe_batch", (prediction, target))
				.map_err(|e| oa::Error::callback(format!("observe_batch raised: {e}")))?;
			Ok(())
		})
	}

	fn commit_epoch(&mut self, ctx: &mut oa::ml::TrainingCallbackContext<'_>) -> oa::Result<()> {
		Python::attach(|py| {
			let bound = self.obj.bind(py);
			if bound.hasattr("commit_epoch").unwrap_or(false) {
				let snap = PythonTrainingSnapshot::from_inner(ctx.snapshot());
				let alive = Arc::new(AtomicBool::new(true));
				let context = Py::new(py, PythonCallbackContext::wrap(ctx, Arc::clone(&alive)))
					.map_err(|e| oa::Error::callback(format!("metric context allocation failed: {e}")))?;
				let result = bound.call_method1("commit_epoch", (snap, &context));
				alive.store(false, Ordering::Release);
				result.map_err(|e| oa::Error::callback(format!("commit_epoch raised: {e}")))?;
			}
			Ok(())
		})
	}
}

/// Box a Python object as a static training metric for the lifecycle owner.
pub(crate) fn box_metric(obj: &Bound<'_, PyAny>) -> Box<dyn oa::ml::TrainingMetric> {
	Box::new(PyMetricAdapter::new(obj.clone().unbind()))
}

// ── LossAggregation ───────────────────────────────────────────────────────────

/// Aggregation policy for `LossMetric`.
#[pyclass(name = "LossAggregation", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PythonLossAggregation {
	Mean = 0,
	Last = 1,
}

impl From<PythonLossAggregation> for oa::ml::LossAggregation {
	fn from(value: PythonLossAggregation) -> Self {
		match value {
			PythonLossAggregation::Mean => oa::ml::LossAggregation::Mean,
			PythonLossAggregation::Last => oa::ml::LossAggregation::Last,
		}
	}
}

// ── LossMetric ────────────────────────────────────────────────────────────────

/// Running completed-step loss metric.
#[pyclass(name = "LossMetric", unsendable)]
pub(crate) struct PythonLossMetric {
	pub(crate) inner: oa::ml::LossMetric,
}

#[pymethods]
impl PythonLossMetric {
	#[new]
	#[pyo3(signature = (name = "loss", aggregation = PythonLossAggregation::Mean))]
	pub fn new(name: &str, aggregation: PythonLossAggregation) -> Self {
		Self {
			inner: oa::ml::LossMetric::new(name, aggregation.into()),
		}
	}

	pub fn count(&self) -> u64 {
		self.inner.count()
	}

	pub fn mean(&self) -> f64 {
		self.inner.mean()
	}

	pub fn last(&self) -> f64 {
		self.inner.last()
	}

	pub fn result(&self) -> f64 {
		use oa::ml::TrainingMetric as _;
		self.inner.result()
	}

	pub fn __repr__(&self) -> String {
		format!(
			"LossMetric(count={}, mean={:.6})",
			self.inner.count(),
			self.inner.mean()
		)
	}
}

// ── AccuracyMetric ───────────────────────────────────────────────────────────

/// Device-resident training accuracy for classification steps.
///
/// Observation flows through the cloneable `observer()` handle inside the
/// step's record closure: the counting, cast, and accumulation operations
/// capture into the training program and execute on every replay, so no
/// per-step accuracy readback exists. The single observation is one readback
/// per epoch boundary, committed to the shared history bus as
/// `train`/`<name>`.
#[pyclass(name = "AccuracyMetric", unsendable)]
pub(crate) struct PythonAccuracyMetric {
	pub(crate) inner: oa::ml::AccuracyMetric,
}

#[pymethods]
impl PythonAccuracyMetric {
	#[new]
	#[pyo3(signature = (name, runtime=None))]
	pub fn new(name: &str, runtime: Option<&crate::runtime::PythonRuntime>) -> PyResult<Self> {
		let result = match runtime {
			Some(runtime) => oa::ml::AccuracyMetric::new_with_runtime(&runtime.inner, name),
			None => oa::ml::AccuracyMetric::new(name),
		};
		result.map(|inner| Self { inner }).map_err(python_error)
	}

	/// The recording handle for the step's record closure.
	pub fn observer(&self) -> PythonAccuracyObserver {
		PythonAccuracyObserver {
			inner: self.inner.observer(),
		}
	}

	pub fn result(&self) -> f64 {
		oa::ml::TrainingMetric::result(&self.inner)
	}

	pub fn __repr__(&self) -> String {
		format!(
			"AccuracyMetric(name={:?})",
			oa::ml::TrainingMetric::name(&self.inner)
		)
	}
}

/// Cloneable recording handle for one `AccuracyMetric`.
#[pyclass(name = "AccuracyObserver", unsendable)]
pub(crate) struct PythonAccuracyObserver {
	inner: oa::ml::AccuracyObserver,
}

#[pymethods]
impl PythonAccuracyObserver {
	/// Record the batch's correctness count into the device accumulator.
	/// Call exactly once per step inside the record closure.
	pub fn observe(
		&self,
		logits: &crate::matrix::PythonMatrix,
		targets: &crate::matrix::PythonMatrix,
	) -> PyResult<()> {
		self
			.inner
			.observe(&logits.inner, &targets.inner)
			.map_err(python_error)
	}
}

/// Device-reduced inclusive top-k accuracy counter.
#[pyclass(name = "TopKAccuracy", unsendable)]
pub(crate) struct PythonTopKAccuracy {
	inner: oa::ml::metric::TopKAccuracy,
}

#[pymethods]
impl PythonTopKAccuracy {
	#[new]
	pub fn new(k: usize) -> Self {
		Self {
			inner: oa::ml::metric::TopKAccuracy::new(k),
		}
	}

	#[getter]
	pub fn k(&self) -> usize {
		self.inner.k()
	}

	pub fn update_device(
		&mut self,
		logits: &crate::matrix::PythonMatrix,
		labels: &crate::matrix::PythonMatrix,
	) -> PyResult<()> {
		self
			.inner
			.update_device(&logits.inner, &labels.inner)
			.map_err(python_error)
	}

	pub fn record_device(
		&mut self,
		logits: &crate::matrix::PythonMatrix,
		labels: &crate::matrix::PythonMatrix,
	) -> PyResult<()> {
		self
			.inner
			.record_device(&logits.inner, &labels.inner)
			.map_err(python_error)
	}

	pub fn resolve(&mut self) -> PyResult<()> {
		self.inner.resolve().map_err(python_error)
	}

	pub fn has_pending(&self) -> bool {
		self.inner.has_pending()
	}

	pub fn merge(&mut self, other: &mut PythonTopKAccuracy) -> PyResult<()> {
		self.inner.merge(&mut other.inner).map_err(python_error)
	}

	pub fn result(&mut self) -> PyResult<f64> {
		self.inner.result().map_err(python_error)
	}

	pub fn samples(&self) -> u64 {
		self.inner.samples()
	}

	pub fn reset(&mut self) {
		self.inner.reset();
	}
}

/// Mergeable fixed-bin streaming approximation for binary ROC-AUC and PR-AUC.
#[pyclass(name = "StreamingBinaryCurves", unsendable)]
pub(crate) struct PythonStreamingBinaryCurves {
	inner: oa::ml::metric::StreamingBinaryCurves,
}

#[pymethods]
impl PythonStreamingBinaryCurves {
	#[new]
	#[pyo3(signature = (num_bins = 1024, min_score = 0.0, max_score = 1.0))]
	pub fn new(num_bins: usize, min_score: f64, max_score: f64) -> PyResult<Self> {
		oa::ml::metric::StreamingBinaryCurves::with_range(num_bins, min_score, max_score)
			.map(|inner| Self { inner })
			.map_err(python_error)
	}

	#[getter]
	pub fn num_bins(&self) -> usize {
		self.inner.num_bins()
	}

	#[getter]
	pub fn min_score(&self) -> f64 {
		self.inner.min_score()
	}

	#[getter]
	pub fn max_score(&self) -> f64 {
		self.inner.max_score()
	}

	pub fn thresholds(&self) -> Vec<f64> {
		self.inner.thresholds()
	}

	pub fn positives(&self) -> u64 {
		self.inner.positives()
	}

	pub fn negatives(&self) -> u64 {
		self.inner.negatives()
	}

	pub fn samples(&self) -> u64 {
		self.inner.samples()
	}

	pub fn update(&mut self, scores: Vec<f32>, labels: Vec<u32>) -> PyResult<()> {
		self.inner.update(&scores, &labels).map_err(python_error)
	}

	pub fn update_device(
		&mut self,
		scores: &crate::matrix::PythonMatrix,
		labels: &crate::matrix::PythonMatrix,
	) -> PyResult<()> {
		self
			.inner
			.update_device(&scores.inner, &labels.inner)
			.map_err(python_error)
	}

	pub fn merge(&mut self, other: &PythonStreamingBinaryCurves) -> PyResult<()> {
		self.inner.merge(&other.inner).map_err(python_error)
	}

	pub fn roc_auc(&self) -> f64 {
		self.inner.roc_auc()
	}

	pub fn pr_auc(&self) -> f64 {
		self.inner.pr_auc()
	}

	pub fn reset(&mut self) {
		self.inner.reset();
	}
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonLossAggregation>()?;
	module.add_class::<PythonLossMetric>()?;
	module.add_class::<PythonAccuracyMetric>()?;
	module.add_class::<PythonAccuracyObserver>()?;
	module.add_class::<PythonTopKAccuracy>()?;
	module.add_class::<PythonStreamingBinaryCurves>()?;
	Ok(())
}
