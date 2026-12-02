//! Python ownership adapters for native columnar values. Immutable snapshots
//! retain Rust buffers; Python list conversion and device packing are explicit.

use std::sync::Arc;

use oa::data::{Dataset, HostDataset, HostSample, HostTensor, HostValues};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::{error::python_error, matrix::PythonMatrix, runtime::PythonRuntime};

#[pyclass(name = "UnixTimeUnit", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PythonUnixTimeUnit {
	Seconds,
	Milliseconds,
	Microseconds,
	Nanoseconds,
}

impl From<PythonUnixTimeUnit> for oa::UnixTimeUnit {
	fn from(value: PythonUnixTimeUnit) -> Self {
		match value {
			PythonUnixTimeUnit::Seconds => Self::Seconds,
			PythonUnixTimeUnit::Milliseconds => Self::Milliseconds,
			PythonUnixTimeUnit::Microseconds => Self::Microseconds,
			PythonUnixTimeUnit::Nanoseconds => Self::Nanoseconds,
		}
	}
}

/// Ordered host columns. Edits copy shared snapshots only when necessary.
#[pyclass(name = "DataFrame")]
#[derive(Default)]
pub(crate) struct PythonDataFrame {
	inner: Arc<oa::DataFrame>,
}

#[pymethods]
impl PythonDataFrame {
	#[new]
	fn new() -> Self {
		Self::default()
	}

	/// Copy Python integer values once into exact native I64 storage.
	fn set_i64(&mut self, name: String, values: Vec<i64>) -> PyResult<()> {
		Arc::make_mut(&mut self.inner)
			.set_column(name, oa::Series::I64(values))
			.map_err(python_error)
	}

	/// Copy Python numbers once into native F32 storage.
	fn set_f32(&mut self, name: String, values: Vec<f32>) -> PyResult<()> {
		Arc::make_mut(&mut self.inner)
			.set_column(name, oa::Series::F32(values))
			.map_err(python_error)
	}

	fn set_f64(&mut self, name: String, values: Vec<f64>) -> PyResult<()> {
		Arc::make_mut(&mut self.inner)
			.set_column(name, oa::Series::F64(values))
			.map_err(python_error)
	}

	fn __len__(&self) -> usize {
		self.inner.len()
	}

	fn column_names(&self) -> Vec<String> {
		self.inner.column_names().map(str::to_owned).collect()
	}

	fn column(&self, name: &str, py: Python<'_>) -> PyResult<Py<PyAny>> {
		column_list(py, self.inner.column(name).map_err(python_error)?)
	}

	/// Retain a zero-copy immutable snapshot of a checked row interval.
	fn slice(&self, start: usize, end: usize) -> PyResult<PythonDataFrameView> {
		self.inner.slice(start..end).map_err(python_error)?;
		Ok(PythonDataFrameView {
			frame: Arc::clone(&self.inner),
			start,
			end,
		})
	}
}

/// Immutable snapshot: source deletion or edits cannot invalidate its buffers.
#[pyclass(name = "DataFrameView", frozen)]
#[derive(Clone)]
pub(crate) struct PythonDataFrameView {
	frame: Arc<oa::DataFrame>,
	start: usize,
	end: usize,
}

#[pymethods]
impl PythonDataFrameView {
	fn __len__(&self) -> usize {
		self.end - self.start
	}

	fn column(&self, name: &str, py: Python<'_>) -> PyResult<Py<PyAny>> {
		let view = self
			.frame
			.slice(self.start..self.end)
			.map_err(python_error)?;
		column_list(py, view.column(name).map_err(python_error)?)
	}

	fn slice(&self, start: usize, end: usize) -> PyResult<Self> {
		if start > end || end > self.__len__() {
			return Err(PyValueError::new_err("frame view range outside source"));
		}
		Ok(Self {
			frame: Arc::clone(&self.frame),
			start: self.start + start,
			end: self.start + end,
		})
	}
}

fn column_list(py: Python<'_>, column: oa::SeriesView<'_>) -> PyResult<Py<PyAny>> {
	Ok(match column {
		oa::SeriesView::I64(values) => values.into_pyobject(py)?.into_any().unbind(),
		oa::SeriesView::F32(values) => values.into_pyobject(py)?.into_any().unbind(),
		oa::SeriesView::F64(values) => values.into_pyobject(py)?.into_any().unbind(),
	})
}

/// Host-only windows retaining their immutable frame snapshot.
#[pyclass(name = "OhlcvWindows", frozen)]
#[derive(Clone)]
pub(crate) struct PythonOhlcvWindows {
	view: PythonDataFrameView,
	unit: PythonUnixTimeUnit,
	config: oa::OhlcvWindowConfig,
	count: usize,
}

impl PythonOhlcvWindows {
	fn native(&self) -> oa::Result<oa::OhlcvWindows<'_>> {
		let source = oa::OhlcvView::new_from_frame_view(
			self.view.frame.slice(self.view.start..self.view.end)?,
			self.unit.into(),
		)?;
		oa::OhlcvWindows::new(source, self.config)
	}

	fn bounds(&self, index: i64) -> PyResult<(usize, usize, usize)> {
		let index =
			usize::try_from(index).map_err(|_| PyValueError::new_err("negative OHLCV window index"))?;
		if index >= self.count {
			return Err(PyValueError::new_err("OHLCV window index outside dataset"));
		}
		// The native constructor already checked the source span and count.
		let start = self.view.start + index * self.config.stride;
		let middle = start + self.config.lookback;
		Ok((start, middle, middle + self.config.horizon))
	}

	fn native_window(&self, index: i64) -> PyResult<oa::OhlcvWindows<'_>> {
		let (start, _, end) = self.bounds(index)?;
		let source = oa::OhlcvView::new_from_frame_view(
			self.view.frame.slice(start..end).map_err(python_error)?,
			self.unit.into(),
		)
		.map_err(python_error)?;
		oa::OhlcvWindows::new(source, self.config).map_err(python_error)
	}

	fn build(
		view: PythonDataFrameView,
		unit: PythonUnixTimeUnit,
		lookback: usize,
		horizon: usize,
		stride: usize,
	) -> PyResult<Self> {
		let mut value = Self {
			view,
			unit,
			config: oa::OhlcvWindowConfig {
				lookback,
				horizon,
				stride,
			},
			count: 0,
		};
		value.count = usize::try_from(value.native().map_err(python_error)?.len())
			.map_err(|_| PyValueError::new_err("window count exceeds usize"))?;
		Ok(value)
	}
}

#[pymethods]
impl PythonOhlcvWindows {
	#[new]
	#[pyo3(signature = (frame, time_unit, lookback, horizon, stride=1))]
	fn new(
		frame: &PythonDataFrame,
		time_unit: PythonUnixTimeUnit,
		lookback: usize,
		horizon: usize,
		stride: usize,
	) -> PyResult<Self> {
		Self::build(
			PythonDataFrameView {
				frame: Arc::clone(&frame.inner),
				start: 0,
				end: frame.inner.len(),
			},
			time_unit,
			lookback,
			horizon,
			stride,
		)
	}

	/// Create windows inside an already separated chronological row partition.
	#[staticmethod]
	#[pyo3(signature = (view, time_unit, lookback, horizon, stride=1))]
	fn new_from_view(
		view: &PythonDataFrameView,
		time_unit: PythonUnixTimeUnit,
		lookback: usize,
		horizon: usize,
		stride: usize,
	) -> PyResult<Self> {
		Self::build(view.clone(), time_unit, lookback, horizon, stride)
	}

	fn __len__(&self) -> usize {
		self.count
	}

	#[getter]
	fn time_unit(&self) -> PythonUnixTimeUnit {
		self.unit
	}

	fn window(&self, index: i64) -> PyResult<(PythonDataFrameView, PythonDataFrameView)> {
		let (start, middle, end) = self.bounds(index)?;
		Ok((
			PythonDataFrameView {
				frame: Arc::clone(&self.view.frame),
				start,
				end: middle,
			},
			PythonDataFrameView {
				frame: Arc::clone(&self.view.frame),
				start: middle,
				end,
			},
		))
	}
}

/// Device adapter retaining the existing Runtime, never a second runtime owner.
#[pyclass(name = "OhlcvDataset", unsendable)]
pub(crate) struct PythonOhlcvDataset {
	runtime: Py<PythonRuntime>,
	windows: PythonOhlcvWindows,
}

#[pymethods]
impl PythonOhlcvDataset {
	#[new]
	#[pyo3(signature = (windows, runtime=None))]
	fn new(
		py: Python<'_>,
		windows: &PythonOhlcvWindows,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<Self> {
		Ok(Self {
			runtime: PythonRuntime::resolve_owned(py, runtime)?,
			windows: windows.clone(),
		})
	}

	fn __len__(&self) -> usize {
		self.windows.count
	}

	fn get_item(&self, py: Python<'_>, index: i64) -> PyResult<PythonMatrix> {
		let runtime = self.runtime.borrow(py);
		let windows = self.windows.native_window(index)?;
		oa::OhlcvDataset::new(&runtime.inner, windows)
			.get_item(0)
			.map(PythonMatrix::wrap)
			.map_err(python_error)
	}

	fn get_sample(
		&self,
		py: Python<'_>,
		index: i64,
	) -> PyResult<(PythonMatrix, Option<PythonMatrix>)> {
		let runtime = self.runtime.borrow(py);
		let windows = self.windows.native_window(index)?;
		let sample = oa::OhlcvDataset::new(&runtime.inner, windows)
			.get_sample(0)
			.map_err(python_error)?;
		Ok((
			PythonMatrix::wrap(sample.x),
			sample.y.map(PythonMatrix::wrap),
		))
	}
}

/// Dense labeled feature/label pair implementing the `oa.data` dataset
/// contract. Subclassable: dataset packs add fetch/decode `load` paths.
#[pyclass(name = "MatrixDataset", unsendable, subclass)]
pub(crate) struct PythonMatrixDataset {
	inner: oa::data::MatrixDataset,
}

#[pymethods]
impl PythonMatrixDataset {
	#[new]
	fn new(x: &PythonMatrix, y: &PythonMatrix) -> PyResult<Self> {
		oa::data::MatrixDataset::new(x.inner.clone(), y.inner.clone())
			.map(|inner| Self { inner })
			.map_err(python_error)
	}

	fn __len__(&self) -> usize {
		usize::try_from(self.inner.len()).unwrap_or(usize::MAX)
	}

	/// Full `[N, ...]` feature matrix on the owning runtime.
	#[getter]
	fn x(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.x().clone())
	}

	/// Full `[N]` label matrix on the owning runtime.
	#[getter]
	fn y(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.y().clone())
	}

	fn get_item(&self, index: i64) -> PyResult<PythonMatrix> {
		self
			.inner
			.get_item(index)
			.map(PythonMatrix::wrap)
			.map_err(python_error)
	}

	fn get_sample(&self, index: i64) -> PyResult<(PythonMatrix, Option<PythonMatrix>)> {
		let sample = self.inner.get_sample(index).map_err(python_error)?;
		Ok((
			PythonMatrix::wrap(sample.x),
			sample.y.map(PythonMatrix::wrap),
		))
	}
}

/// Permute an index list with the native deterministic PCG32 generator.
/// A nonzero seed reproduces the Rust `oa::data::shuffle` permutation.
#[pyfunction]
fn shuffle(indices: Vec<i64>, seed: u64) -> PyResult<Vec<i64>> {
	let mut indices = indices;
	oa::data::shuffle(&mut indices, seed).map_err(python_error)?;
	Ok(indices)
}

/// Reusable dense classification loader with native epoch shuffling.
#[pyclass(name = "DataLoader", unsendable)]
pub(crate) struct PythonDataLoader {
	pub(crate) inner: oa::data::DataLoader<'static>,
}

#[pymethods]
impl PythonDataLoader {
	/// Build a loader yielding (inputs, U32 class indices).
	#[staticmethod]
	#[pyo3(signature = (inputs, labels, *, batch_size=32, shuffle=false, seed=0, drop_last=false, start=None, runtime=None))]
	#[allow(clippy::too_many_arguments)]
	fn classification(
		inputs: &PythonMatrix,
		labels: Vec<u32>,
		batch_size: i32,
		shuffle: bool,
		seed: u64,
		drop_last: bool,
		start: Option<usize>,
		runtime: Option<&PythonRuntime>,
	) -> PyResult<Self> {
		let runtime = PythonRuntime::resolve(runtime)?;
		let config = oa::data::DataLoaderConfig {
			batch_size,
			shuffle,
			seed,
			drop_last,
		};
		match start {
			Some(start) => oa::data::DataLoader::classification_subset(
				&runtime,
				inputs.inner.clone(),
				start,
				labels,
				config,
			),
			None => oa::data::DataLoader::classification(&runtime, inputs.inner.clone(), labels, config),
		}
		.map(|inner| Self { inner })
		.map_err(python_error)
	}

	fn __len__(&self) -> usize {
		self.inner.num_batches() as usize
	}

	#[pyo3(signature = (epoch=0))]
	fn reset_epoch(&mut self, epoch: u64) -> PyResult<()> {
		self.inner.reset_epoch(epoch).map_err(python_error)
	}

	fn current_batch(&self) -> i64 {
		self.inner.current_batch()
	}

	fn seek(&mut self, epoch: u64, cursor: i64) -> PyResult<()> {
		self.inner.seek(epoch, cursor).map_err(python_error)
	}

	fn next_batch(&mut self) -> PyResult<Option<(PythonMatrix, Option<PythonMatrix>)>> {
		self
			.inner
			.next_batch()
			.map(|batch| {
				batch.map(|batch| (PythonMatrix::wrap(batch.x), batch.y.map(PythonMatrix::wrap)))
			})
			.map_err(python_error)
	}
}

// ── Async PrefetchDataLoader ──────────────────────────────────────────────────

struct DenseHostDataset {
	x: HostTensor,
	y: Option<HostTensor>,
}

impl DenseHostDataset {
	fn new(x: HostTensor, y: Option<HostTensor>) -> oa::Result<Self> {
		if x.shape.is_empty() || x.shape[0] == 0 {
			return Err(oa::Error::invalid_argument(
				"prefetch dataset requires a nonempty [N, ...] feature tensor",
			));
		}
		if let Some(target) = &y
			&& (target.shape.is_empty() || target.shape[0] != x.shape[0])
		{
			return Err(oa::Error::invalid_argument(
				"prefetch dataset targets must have leading dimension matching inputs",
			));
		}
		Ok(Self { x, y })
	}

	fn slice_tensor(tensor: &HostTensor, index: usize) -> oa::Result<HostTensor> {
		let stride: usize = tensor.shape[1..].iter().product();
		let start = index
			.checked_mul(stride)
			.ok_or_else(|| oa::Error::invalid_argument("host dataset sample offset overflow"))?;
		let values = match &tensor.values {
			HostValues::F32(v) => HostValues::F32(v[start..start + stride].to_vec()),
			HostValues::U32(v) => HostValues::U32(v[start..start + stride].to_vec()),
			HostValues::I32(v) => HostValues::I32(v[start..start + stride].to_vec()),
			HostValues::U8(v) => HostValues::U8(v[start..start + stride].to_vec()),
		};
		HostTensor::new(tensor.shape[1..].to_vec(), values)
	}
}

impl HostDataset for DenseHostDataset {
	fn len(&self) -> i64 {
		i64::try_from(self.x.shape[0]).unwrap_or(i64::MAX)
	}

	fn get_host_sample(&self, index: i64) -> oa::Result<HostSample> {
		let count = self.len();
		if index < 0 || index >= count {
			return Err(oa::Error::invalid_argument(
				"prefetch dataset index out of range",
			));
		}
		let index = usize::try_from(index)
			.map_err(|_| oa::Error::invalid_argument("prefetch dataset index out of range"))?;
		Ok(HostSample {
			x: Self::slice_tensor(&self.x, index)?,
			y: self
				.y
				.as_ref()
				.map(|target| Self::slice_tensor(target, index))
				.transpose()?,
		})
	}
}

fn matrix_to_host_tensor(matrix: &oa::Matrix) -> oa::Result<HostTensor> {
	let shape = matrix.shape().to_vec();
	let values = match matrix.dtype() {
		oa::DType::F32 => HostValues::F32(matrix.read_f32()?),
		oa::DType::U32 => HostValues::U32(matrix.read::<u32>()?),
		oa::DType::I32 => HostValues::I32(matrix.read::<i32>()?),
		oa::DType::U8 => HostValues::U8(matrix.read::<u8>()?),
		_ => {
			return Err(oa::Error::invalid_argument(
				"prefetch data loader supports F32, U32, I32, and U8 matrices",
			));
		}
	};
	HostTensor::new(shape, values)
}

fn slice_leading_rows(tensor: HostTensor, start: usize, count: usize) -> oa::Result<HostTensor> {
	let total = tensor.shape.first().copied().unwrap_or(0);
	let end = start
		.checked_add(count)
		.ok_or_else(|| oa::Error::invalid_argument("prefetch subset range overflow"))?;
	if count == 0 || end > total {
		return Err(oa::Error::invalid_argument(
			"prefetch subset range outside input rows",
		));
	}
	let stride: usize = tensor.shape[1..].iter().product();
	let elem_start = start * stride;
	let elem_end = end * stride;
	let mut shape = tensor.shape;
	shape[0] = count;
	let values = match tensor.values {
		HostValues::F32(v) => HostValues::F32(v[elem_start..elem_end].to_vec()),
		HostValues::U32(v) => HostValues::U32(v[elem_start..elem_end].to_vec()),
		HostValues::I32(v) => HostValues::I32(v[elem_start..elem_end].to_vec()),
		HostValues::U8(v) => HostValues::U8(v[elem_start..elem_end].to_vec()),
	};
	HostTensor::new(shape, values)
}

fn extract_host_values(values: &Bound<'_, PyAny>, dtype: Option<&str>) -> PyResult<HostValues> {
	match dtype {
		Some("f32") => Ok(HostValues::F32(values.extract::<Vec<f32>>()?)),
		Some("u32") => Ok(HostValues::U32(values.extract::<Vec<u32>>()?)),
		Some("i32") => Ok(HostValues::I32(values.extract::<Vec<i32>>()?)),
		Some("u8") => Ok(HostValues::U8(values.extract::<Vec<u8>>()?)),
		Some(other) => Err(PyValueError::new_err(format!(
			"unsupported host dtype {other:?}; expected 'f32', 'u32', 'i32', or 'u8'"
		))),
		None => {
			if let Ok(v) = values.extract::<Vec<u32>>() {
				return Ok(HostValues::U32(v));
			}
			if let Ok(v) = values.extract::<Vec<i32>>() {
				return Ok(HostValues::I32(v));
			}
			Ok(HostValues::F32(values.extract::<Vec<f32>>()?))
		}
	}
}

/// Asynchronous host-prefetching batch loader with native deterministic shuffle
/// and bounded background queue depth.
#[pyclass(name = "PrefetchDataLoader", unsendable)]
pub(crate) struct PythonPrefetchDataLoader {
	pub(crate) inner: oa::data::PrefetchDataLoader,
	runtime: Py<PythonRuntime>,
}

impl PythonPrefetchDataLoader {
	pub(crate) fn next_native_batch(
		&mut self,
		py: Python<'_>,
	) -> oa::Result<Option<oa::data::Batch>> {
		let host_batch = py.detach(|| self.inner.next_batch())?;
		let Some(batch) = host_batch else {
			return Ok(None);
		};
		let runtime = self.runtime.borrow(py);
		batch.upload_on(&runtime.inner).map(Some)
	}
}

#[pymethods]
impl PythonPrefetchDataLoader {
	/// Build an async prefetching classification loader yielding `(inputs, U32 class indices)`.
	#[staticmethod]
	#[pyo3(signature = (inputs, labels, *, batch_size=32, shuffle=false, seed=0, drop_last=false, prefetch_batches=2, start=None, runtime=None))]
	#[allow(clippy::too_many_arguments)]
	fn classification(
		py: Python<'_>,
		inputs: &PythonMatrix,
		labels: Vec<u32>,
		batch_size: i32,
		shuffle: bool,
		seed: u64,
		drop_last: bool,
		prefetch_batches: usize,
		start: Option<usize>,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<Self> {
		let runtime = PythonRuntime::resolve_owned(py, runtime)?;
		if labels.is_empty() {
			return Err(PyValueError::new_err(
				"classification prefetch loader requires nonempty labels",
			));
		}
		if inputs.inner.dtype() != oa::DType::F32 {
			return Err(PyValueError::new_err(
				"classification prefetch loader requires FP32 inputs",
			));
		}
		let x_full = matrix_to_host_tensor(&inputs.inner).map_err(python_error)?;
		let x = match start {
			Some(offset) => slice_leading_rows(x_full, offset, labels.len()).map_err(python_error)?,
			None => {
				if x_full.shape.first() != Some(&labels.len()) {
					return Err(PyValueError::new_err(
						"classification inputs and labels must have the same sample count",
					));
				}
				x_full
			}
		};
		let y = HostTensor::new(vec![labels.len()], HostValues::U32(labels)).map_err(python_error)?;
		let dataset = Arc::new(DenseHostDataset::new(x, Some(y)).map_err(python_error)?);
		let config = oa::data::DataLoaderConfig {
			batch_size,
			shuffle,
			seed,
			drop_last,
		};
		let inner =
			oa::data::PrefetchDataLoader::new(dataset, config, prefetch_batches).map_err(python_error)?;
		Ok(Self { inner, runtime })
	}

	/// Build an async prefetching loader from device matrices (reads back once into host storage).
	#[staticmethod]
	#[pyo3(signature = (inputs, targets=None, *, batch_size=32, shuffle=false, seed=0, drop_last=false, prefetch_batches=2, runtime=None))]
	#[allow(clippy::too_many_arguments)]
	fn from_matrices(
		py: Python<'_>,
		inputs: &PythonMatrix,
		targets: Option<&PythonMatrix>,
		batch_size: i32,
		shuffle: bool,
		seed: u64,
		drop_last: bool,
		prefetch_batches: usize,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<Self> {
		let runtime = PythonRuntime::resolve_owned(py, runtime)?;
		let x = matrix_to_host_tensor(&inputs.inner).map_err(python_error)?;
		let y = targets
			.map(|target| matrix_to_host_tensor(&target.inner))
			.transpose()
			.map_err(python_error)?;
		let dataset = Arc::new(DenseHostDataset::new(x, y).map_err(python_error)?);
		let config = oa::data::DataLoaderConfig {
			batch_size,
			shuffle,
			seed,
			drop_last,
		};
		let inner =
			oa::data::PrefetchDataLoader::new(dataset, config, prefetch_batches).map_err(python_error)?;
		Ok(Self { inner, runtime })
	}

	/// Build an async prefetching loader directly from host Python sequences without staging through GPU memory.
	#[staticmethod]
	#[pyo3(signature = (x_shape, x_values, y_values=None, *, y_shape=None, x_dtype=None, y_dtype=None, batch_size=32, shuffle=false, seed=0, drop_last=false, prefetch_batches=2, runtime=None))]
	#[allow(clippy::too_many_arguments)]
	fn from_host(
		py: Python<'_>,
		x_shape: Vec<usize>,
		x_values: &Bound<'_, PyAny>,
		y_values: Option<&Bound<'_, PyAny>>,
		y_shape: Option<Vec<usize>>,
		x_dtype: Option<&str>,
		y_dtype: Option<&str>,
		batch_size: i32,
		shuffle: bool,
		seed: u64,
		drop_last: bool,
		prefetch_batches: usize,
		runtime: Option<Py<PythonRuntime>>,
	) -> PyResult<Self> {
		let runtime = PythonRuntime::resolve_owned(py, runtime)?;
		let x_vals = match x_dtype {
			Some(dtype) => extract_host_values(x_values, Some(dtype))?,
			None => HostValues::F32(x_values.extract::<Vec<f32>>()?),
		};
		let x = HostTensor::new(x_shape.clone(), x_vals).map_err(python_error)?;
		let y = match y_values {
			Some(raw_y) => {
				let target_shape = match y_shape {
					Some(shape) => shape,
					None => {
						let n = *x_shape
							.first()
							.ok_or_else(|| PyValueError::new_err("x_shape must be non-empty"))?;
						vec![n]
					}
				};
				let y_vals = extract_host_values(raw_y, y_dtype)?;
				Some(HostTensor::new(target_shape, y_vals).map_err(python_error)?)
			}
			None => None,
		};
		let dataset = Arc::new(DenseHostDataset::new(x, y).map_err(python_error)?);
		let config = oa::data::DataLoaderConfig {
			batch_size,
			shuffle,
			seed,
			drop_last,
		};
		let inner =
			oa::data::PrefetchDataLoader::new(dataset, config, prefetch_batches).map_err(python_error)?;
		Ok(Self { inner, runtime })
	}

	fn __len__(&self) -> usize {
		self.inner.num_batches() as usize
	}

	#[pyo3(signature = (epoch=0))]
	fn reset_epoch(&mut self, epoch: u64) -> PyResult<()> {
		self.inner.reset_epoch(epoch).map_err(python_error)
	}

	fn current_batch(&self) -> i64 {
		self.inner.current_batch()
	}

	fn seek(&mut self, epoch: u64, cursor: i64) -> PyResult<()> {
		self.inner.seek(epoch, cursor).map_err(python_error)
	}

	fn next_batch(
		&mut self,
		py: Python<'_>,
	) -> PyResult<Option<(PythonMatrix, Option<PythonMatrix>)>> {
		self
			.next_native_batch(py)
			.map(|batch| {
				batch.map(|batch| (PythonMatrix::wrap(batch.x), batch.y.map(PythonMatrix::wrap)))
			})
			.map_err(python_error)
	}

	fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
		slf
	}

	fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(PythonMatrix, Option<PythonMatrix>)>> {
		self.next_batch(py)
	}
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_function(wrap_pyfunction!(shuffle, module)?)?;
	module.add_class::<PythonDataFrame>()?;
	module.add_class::<PythonDataFrameView>()?;
	module.add_class::<PythonUnixTimeUnit>()?;
	module.add_class::<PythonOhlcvWindows>()?;
	module.add_class::<PythonOhlcvDataset>()?;
	module.add_class::<PythonMatrixDataset>()?;
	module.add_class::<PythonDataLoader>()?;
	module.add_class::<PythonPrefetchDataLoader>()?;
	Ok(())
}
