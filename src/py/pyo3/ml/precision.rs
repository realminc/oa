//! Typed precision policy, runtime-scoped precision guards, and capture eligibility bindings.

use pyo3::prelude::*;

use crate::{error::python_error, runtime::PythonRuntime};

/// Admitted element storage precision plane.
#[pyclass(name = "StoragePrecision", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PythonStoragePrecision {
	F32 = 0,
	F16 = 1,
}

impl From<oa::ml::StoragePrecision> for PythonStoragePrecision {
	fn from(value: oa::ml::StoragePrecision) -> Self {
		match value {
			oa::ml::StoragePrecision::F32 => Self::F32,
			oa::ml::StoragePrecision::F16 => Self::F16,
		}
	}
}

impl From<PythonStoragePrecision> for oa::ml::StoragePrecision {
	fn from(value: PythonStoragePrecision) -> Self {
		match value {
			PythonStoragePrecision::F32 => Self::F32,
			PythonStoragePrecision::F16 => Self::F16,
		}
	}
}

/// Requested precision policy validated fail-closed against one Runtime's capabilities.
#[pyclass(name = "PrecisionPolicy", eq)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct PythonPrecisionPolicy {
	pub(crate) inner: oa::ml::PrecisionPolicy,
}

#[pymethods]
impl PythonPrecisionPolicy {
	/// Default exact FP32 policy across all planes.
	#[staticmethod]
	pub fn f32() -> Self {
		Self {
			inner: oa::ml::PrecisionPolicy::f32(),
		}
	}

	/// FP16 activation storage with FP32 accumulation and FP32 optimizer state.
	#[staticmethod]
	pub fn f16_storage() -> Self {
		Self {
			inner: oa::ml::PrecisionPolicy::f16_storage(),
		}
	}

	#[getter]
	pub fn storage(&self) -> PythonStoragePrecision {
		self.inner.storage.into()
	}

	/// Resolve this policy fail-closed against `runtime` (or the default runtime).
	#[pyo3(signature = (runtime=None))]
	pub fn resolve(
		&self,
		py: Python<'_>,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<PythonEffectivePrecision> {
		let runtime = PythonRuntime::resolve_owned(py, runtime)?;
		let eng = runtime.bind(py).borrow();
		let effective = self.inner.resolve(&eng.inner).map_err(python_error)?;
		Ok(PythonEffectivePrecision { inner: effective })
	}

	/// Validate and enter this policy on `runtime`, returning a context-managed scope guard.
	#[pyo3(signature = (runtime=None))]
	pub fn enter(
		&self,
		py: Python<'_>,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<PythonPrecisionScope> {
		let runtime = PythonRuntime::resolve_owned(py, runtime)?;
		let scope = {
			let eng = runtime.bind(py).borrow();
			self.inner.enter(&eng.inner).map_err(python_error)?
		};
		let effective = scope.effective();
		Ok(PythonPrecisionScope {
			_runtime: runtime,
			inner: Some(scope),
			effective,
		})
	}

	/// Report the currently effective precision planes on `runtime` (or the default runtime).
	#[staticmethod]
	#[pyo3(signature = (runtime=None))]
	pub fn current(
		py: Python<'_>,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<PythonEffectivePrecision> {
		let runtime = PythonRuntime::resolve_owned(py, runtime)?;
		let eng = runtime.bind(py).borrow();
		let effective = oa::ml::PrecisionPolicy::current(&eng.inner);
		Ok(PythonEffectivePrecision { inner: effective })
	}

	pub fn __repr__(&self) -> String {
		format!("PrecisionPolicy(storage={:?})", self.inner.storage)
	}
}

/// Resolved precision planes and loss-scaling requirement for one Runtime.
#[pyclass(name = "EffectivePrecision", eq)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct PythonEffectivePrecision {
	pub(crate) inner: oa::ml::EffectivePrecision,
}

#[pymethods]
impl PythonEffectivePrecision {
	#[getter]
	pub fn requested(&self) -> PythonPrecisionPolicy {
		PythonPrecisionPolicy {
			inner: self.inner.requested,
		}
	}

	#[getter]
	pub fn activation_storage(&self) -> PythonStoragePrecision {
		self.inner.activation_storage.into()
	}

	#[getter]
	pub fn accumulation(&self) -> PythonStoragePrecision {
		self.inner.accumulation.into()
	}

	#[getter]
	pub fn optimizer_state(&self) -> PythonStoragePrecision {
		self.inner.optimizer_state.into()
	}

	#[getter]
	pub fn scaler_required(&self) -> bool {
		self.inner.scaler_required
	}

	#[getter]
	pub fn is_exact(&self) -> bool {
		self.inner.is_exact()
	}

	pub fn __repr__(&self) -> String {
		format!(
			"EffectivePrecision(requested={:?}, activation_storage={:?}, accumulation={:?}, optimizer_state={:?}, scaler_required={}, is_exact={})",
			self.inner.requested.storage,
			self.inner.activation_storage,
			self.inner.accumulation,
			self.inner.optimizer_state,
			self.inner.scaler_required,
			self.inner.is_exact(),
		)
	}
}

/// RAII / context-manager guard holding a runtime-scoped precision override.
#[pyclass(name = "PrecisionScope", unsendable)]
pub(crate) struct PythonPrecisionScope {
	_runtime: Py<PythonRuntime>,
	inner: Option<oa::ml::PrecisionScope>,
	effective: oa::ml::EffectivePrecision,
}

#[pymethods]
impl PythonPrecisionScope {
	/// Effective precision planes admitted while this scope is active.
	#[getter]
	pub fn effective(&self) -> PythonEffectivePrecision {
		PythonEffectivePrecision {
			inner: self.effective,
		}
	}

	/// Restore the previous precision override immediately (idempotent).
	pub fn close(&mut self) {
		if let Some(mut scope) = self.inner.take() {
			scope.close();
		}
	}

	pub fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
		slf
	}

	pub fn __exit__(
		&mut self,
		_exc_type: Option<&Bound<'_, PyAny>>,
		_exc_val: Option<&Bound<'_, PyAny>>,
		_exc_tb: Option<&Bound<'_, PyAny>>,
	) -> bool {
		self.close();
		false
	}

	pub fn __repr__(&self) -> String {
		format!(
			"PrecisionScope(active={}, storage={:?})",
			self.inner.is_some(),
			self.effective.activation_storage,
		)
	}
}

/// User-visible whole-program capture eligibility for a `Training` run.
#[pyclass(name = "CaptureEligibility", eq)]
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct PythonCaptureEligibility {
	pub(crate) inner: oa::ml::CaptureEligibility,
}

#[pymethods]
impl PythonCaptureEligibility {
	/// Whether whole-program capture is eligible or already active.
	#[getter]
	pub fn is_eligible(&self) -> bool {
		self.inner.is_eligible()
	}

	/// Whether a captured training program is currently active.
	#[getter]
	pub fn is_active(&self) -> bool {
		self.inner.is_active()
	}

	/// Lifecycle state string: `'eligible'`, `'active'`, or `'ineligible'`.
	#[getter]
	pub fn state(&self) -> &'static str {
		match &self.inner {
			oa::ml::CaptureEligibility::Eligible => "eligible",
			oa::ml::CaptureEligibility::Active => "active",
			oa::ml::CaptureEligibility::Ineligible { .. } => "ineligible",
		}
	}

	/// Restriction or fallback reason when capture is ineligible, or `None`.
	#[getter]
	pub fn reason(&self) -> Option<&str> {
		self.inner.reason()
	}

	pub fn __repr__(&self) -> String {
		match &self.inner {
			oa::ml::CaptureEligibility::Eligible => "CaptureEligibility(state='eligible')".into(),
			oa::ml::CaptureEligibility::Active => "CaptureEligibility(state='active')".into(),
			oa::ml::CaptureEligibility::Ineligible { reason } => {
				format!("CaptureEligibility(state='ineligible', reason={reason:?})")
			}
		}
	}
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonStoragePrecision>()?;
	module.add_class::<PythonPrecisionPolicy>()?;
	module.add_class::<PythonEffectivePrecision>()?;
	module.add_class::<PythonPrecisionScope>()?;
	module.add_class::<PythonCaptureEligibility>()?;
	Ok(())
}
