use std::collections::HashSet;

use pyo3::{
	prelude::*,
	types::{PyDict, PyList, PyTuple},
};

use oa::{
	Matrix, Result as OaResult,
	ml::{self, Module as _},
};

use crate::{
	error::python_error,
	matrix::PythonMatrix,
	ml::{
		PythonAdam, PythonAdamW, PythonMuon, PythonSgd,
		autograd::PythonParameter,
		nn::{
			PythonBatchNorm2d, PythonByteEmbedding, PythonByteHead, PythonConv1d, PythonConv2d,
			PythonConvTranspose1d, PythonConvTranspose2d, PythonDropout, PythonEmbedding,
			PythonEmpyrealm, PythonFfn, PythonFlowDenoiser, PythonFlowTimeEmbedding,
			PythonFlowTransformer, PythonGru, PythonGruCell, PythonLayerNorm, PythonLinear, PythonMamba3,
			PythonMoe, PythonMultiHeadAttention, PythonResidualVectorQuantizer, PythonRmsNorm, PythonRnn,
			PythonRnnCell, PythonSequential, PythonSwiglu, PythonTransformer, PythonTransformerBlock,
			PythonVectorQuantizer,
		},
	},
	runtime::PythonRuntime,
};

// ── Native module dispatch helper ─────────────────────────────────────────────

macro_rules! try_native_module_types {
	($obj:expr, $m:ident => $body:expr; $($ty:ty),+ $(,)?) => {{
		$(
			if let Ok(wrapped) = $obj.extract::<PyRef<'_, $ty>>() {
				let $m: &dyn ml::Module = &wrapped.inner;
				return $body;
			}
		)+
	}};
}

/// Invoke `$body` with `let $m: &dyn oa::ml::Module` when `$obj` is a native
/// Rust `Module` pyclass (excluding Python-list `Sequential`, which callers
/// traverse through `py_layers`).
macro_rules! try_native_module {
	($obj:expr, $m:ident => $body:expr) => {
		try_native_module_types!(
			$obj, $m => $body;
			PythonLinear,
			PythonEmbedding,
			PythonLayerNorm,
			PythonRmsNorm,
			PythonBatchNorm2d,
			PythonDropout,
			PythonConv1d,
			PythonConv2d,
			PythonConvTranspose1d,
			PythonConvTranspose2d,
			PythonFfn,
			PythonSwiglu,
			PythonRnnCell,
			PythonRnn,
			PythonGruCell,
			PythonGru,
			PythonMultiHeadAttention,
			PythonTransformerBlock,
			PythonTransformer,
			PythonMamba3,
			PythonMoe,
			PythonByteEmbedding,
			PythonByteHead,
			PythonEmpyrealm,
			PythonVectorQuantizer,
			PythonResidualVectorQuantizer,
			PythonFlowTimeEmbedding,
			PythonFlowDenoiser,
			PythonFlowTransformer,
		)
	};
}

// ── ParamListModule & PythonModuleBridge ──────────────────────────────────────
// A minimal `oa::ml::Module` that wraps either:
// 1. A flat ordered `Parameter` list (`p0`, `p1`, ...) + optional RNG states
//    for plain Python classes and parameter lists, OR
// 2. A validated `oa.ml.nn.Module` tree with exact dotted parameter paths,
//    live native buffers, Python-owned persistent buffers, and RNG streams.

pub(crate) struct ParamListModule {
	registry: ml::ModuleRegistry,
	py_buffers: Vec<(Py<PyAny>, String, ml::NamedBuffer)>,
}

impl ParamListModule {
	pub(crate) fn from_params(params: Vec<ml::Parameter>) -> OaResult<Self> {
		Self::from_params_and_rng_states(params, Vec::new())
	}

	pub(crate) fn from_params_and_rng_states(
		params: Vec<ml::Parameter>,
		rng_states: Vec<(String, ml::NamedRngState)>,
	) -> OaResult<Self> {
		let mut registry = ml::ModuleRegistry::new();
		for (i, param) in params.into_iter().enumerate() {
			registry.register_parameter(format!("p{i}"), param)?;
		}
		for (path, state) in rng_states {
			registry.attach_rng_state(path, state)?;
		}
		Ok(Self {
			registry,
			py_buffers: Vec::new(),
		})
	}

	/// Build a bridge for an `oa.ml.nn.Module` instance, preserving exact dotted
	/// parameter paths, live native child buffers, Python-owned buffers, and RNG streams.
	pub(crate) fn from_python_module(model: &Bound<'_, PyAny>) -> PyResult<Self> {
		let mut registry = ml::ModuleRegistry::new();
		let mut py_buffers = Vec::new();
		let mut visited = HashSet::new();
		collect_python_module_tree(model, "", &mut visited, &mut registry, &mut py_buffers)?;
		let rng_states = collect_python_rng_states(model)?;
		for (path, state) in rng_states {
			registry
				.attach_rng_state(path, state)
				.map_err(python_error)?;
		}
		Ok(Self {
			registry,
			py_buffers,
		})
	}

	/// Write any loaded persistent Python-owned buffers back onto their owning
	/// `oa.ml.nn.Module` instances so Python attributes match loaded storage.
	pub(crate) fn sync_loaded_buffers(&self, py: Python<'_>) -> PyResult<()> {
		for (owner, local_name, handle) in &self.py_buffers {
			if handle.persistent() {
				owner.bind(py).call_method1(
					"replace_buffer",
					(local_name.as_str(), PythonMatrix::wrap(handle.data())),
				)?;
			}
		}
		Ok(())
	}
}

impl ml::Module for ParamListModule {
	fn forward(&self, _input: &Matrix) -> OaResult<Matrix> {
		Err(oa::Error::callback(
			"ParamListModule::forward is not supported",
		))
	}

	fn registry(&self) -> &ml::ModuleRegistry {
		&self.registry
	}
}

pub(crate) fn is_python_module(obj: &Bound<'_, PyAny>) -> bool {
	obj
		.getattr("_oa_is_module")
		.and_then(|flag| flag.is_truthy())
		.unwrap_or(false)
}

fn attach_native_module_entries(
	module: &dyn ml::Module,
	prefix: &str,
	registry: &mut ml::ModuleRegistry,
) -> PyResult<()> {
	let params = module.all_named_parameters().map_err(python_error)?;
	for entry in params {
		let path = join_path(prefix, entry.path());
		registry
			.attach_parameter(path, entry.parameter())
			.map_err(python_error)?;
	}
	let buffers = module.all_named_buffers().map_err(python_error)?;
	for entry in buffers {
		let path = join_path(prefix, entry.path());
		registry.attach_buffer(path, entry).map_err(python_error)?;
	}
	Ok(())
}

fn collect_python_module_tree(
	obj: &Bound<'_, PyAny>,
	prefix: &str,
	visited: &mut HashSet<usize>,
	registry: &mut ml::ModuleRegistry,
	py_buffers: &mut Vec<(Py<PyAny>, String, ml::NamedBuffer)>,
) -> PyResult<()> {
	let ptr = obj.as_ptr() as usize;
	if !visited.insert(ptr) {
		let label = if prefix.is_empty() { "<root>" } else { prefix };
		return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
			"module registered through multiple tree paths, including {label}"
		)));
	}

	if is_python_module(obj) {
		let params_dict = obj.getattr("_oa_parameters")?;
		let params_dict = params_dict.cast::<PyDict>()?;
		for (key, value) in params_dict.iter() {
			let name = key.extract::<String>()?;
			let param = value.extract::<PyRef<'_, PythonParameter>>()?;
			let path = join_path(prefix, &name);
			registry
				.attach_parameter(path, param.inner.clone())
				.map_err(python_error)?;
		}
		let buffers_dict = obj.getattr("_oa_buffers")?;
		let buffers_dict = buffers_dict.cast::<PyDict>()?;
		for (key, value) in buffers_dict.iter() {
			let name = key.extract::<String>()?;
			let (mat, persistent) = value.extract::<(PyRef<'_, PythonMatrix>, bool)>()?;
			let path = join_path(prefix, &name);
			let handle = registry
				.attach_buffer_matrix(path, mat.inner.clone(), persistent)
				.map_err(python_error)?;
			py_buffers.push((obj.clone().unbind(), name, handle));
		}
		let children_dict = obj.getattr("_oa_children")?;
		let children_dict = children_dict.cast::<PyDict>()?;
		for (key, child) in children_dict.iter() {
			let name = key.extract::<String>()?;
			let child_prefix = join_path(prefix, &name);
			collect_python_module_tree(&child, &child_prefix, visited, registry, py_buffers)?;
		}
		return Ok(());
	}

	if let Ok(seq) = obj.extract::<PyRef<'_, PythonSequential>>() {
		if !seq.py_layers.is_empty() {
			let py = obj.py();
			for (idx, layer) in seq.py_layers.iter().enumerate() {
				let child_prefix = join_path(prefix, &idx.to_string());
				collect_python_module_tree(layer.bind(py), &child_prefix, visited, registry, py_buffers)?;
			}
			return Ok(());
		}
		return attach_native_module_entries(&seq.inner, prefix, registry);
	}

	try_native_module!(obj, m => attach_native_module_entries(m, prefix, registry));

	// Fallback for custom non-Module child objects exposing all_parameters().
	if obj.hasattr("all_parameters")? {
		let raw = obj.call_method0("all_parameters")?;
		let params = raw.extract::<Vec<PyRef<'_, PythonParameter>>>()?;
		for (idx, param) in params.iter().enumerate() {
			let path = join_path(prefix, &format!("p{idx}"));
			registry
				.attach_parameter(path, param.inner.clone())
				.map_err(python_error)?;
		}
	}
	Ok(())
}

/// Build the appropriate checkpoint/weights bridge for a Python module, plain
/// class exposing `all_parameters()`, or flat list of `Parameter`.
pub(crate) fn build_module_bridge(target: &Bound<'_, PyAny>) -> PyResult<Option<ParamListModule>> {
	if is_python_module(target) {
		return ParamListModule::from_python_module(target).map(Some);
	}
	if let Ok(params) = target.extract::<Vec<PyRef<'_, PythonParameter>>>() {
		let rust_params = params.iter().map(|p| p.inner.clone()).collect();
		return ParamListModule::from_params(rust_params)
			.map(Some)
			.map_err(python_error);
	}
	if target.hasattr("all_parameters")? {
		let raw = target.call_method0("all_parameters")?;
		let params = raw.extract::<Vec<PyRef<'_, PythonParameter>>>()?;
		let rust_params = params.iter().map(|p| p.inner.clone()).collect();
		let rng_states = collect_python_rng_states(target)?;
		return ParamListModule::from_params_and_rng_states(rust_params, rng_states)
			.map(Some)
			.map_err(python_error);
	}
	Ok(None)
}

// ── Native module inspection for Python `oa.ml.nn.Module` ─────────────────────

/// Inspect a native OA layer and return its `(path, Parameter)` pairs, or `None`
/// if `obj` is not a recognized native `Module`.
#[pyfunction]
pub(crate) fn ml_native_named_parameters(
	obj: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<(String, PythonParameter)>>> {
	if let Ok(seq) = obj.extract::<PyRef<'_, PythonSequential>>() {
		if !seq.py_layers.is_empty() {
			return Ok(None);
		}
		let params = seq
			.inner
			.all_named_parameters()
			.map_err(python_error)?
			.into_iter()
			.map(|entry| {
				(
					entry.path().to_owned(),
					PythonParameter {
						inner: entry.parameter(),
					},
				)
			})
			.collect();
		return Ok(Some(params));
	}
	try_native_module!(obj, m => {
		let params = m
			.all_named_parameters()
			.map_err(python_error)?
			.into_iter()
			.map(|entry| {
				(
					entry.path().to_owned(),
					PythonParameter {
						inner: entry.parameter(),
					},
				)
			})
			.collect();
		Ok(Some(params))
	});
	Ok(None)
}

/// Inspect a native OA layer and return its `(path, Matrix, persistent)` buffer
/// tuples, or `None` if `obj` is not a recognized native `Module`.
#[pyfunction]
pub(crate) fn ml_native_named_buffers(
	obj: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<(String, PythonMatrix, bool)>>> {
	if let Ok(seq) = obj.extract::<PyRef<'_, PythonSequential>>() {
		if !seq.py_layers.is_empty() {
			return Ok(None);
		}
		let buffers = seq
			.inner
			.all_named_buffers()
			.map_err(python_error)?
			.into_iter()
			.map(|entry| {
				(
					entry.path().to_owned(),
					PythonMatrix::wrap(entry.data()),
					entry.persistent(),
				)
			})
			.collect();
		return Ok(Some(buffers));
	}
	try_native_module!(obj, m => {
		let buffers = m
			.all_named_buffers()
			.map_err(python_error)?
			.into_iter()
			.map(|entry| {
				(
					entry.path().to_owned(),
					PythonMatrix::wrap(entry.data()),
					entry.persistent(),
				)
			})
			.collect();
		Ok(Some(buffers))
	});
	Ok(None)
}

// ── Python model-tree RNG traversal ───────────────────────────────────────────

fn join_path(prefix: &str, suffix: &str) -> String {
	if prefix.is_empty() {
		suffix.to_owned()
	} else {
		format!("{prefix}.{suffix}")
	}
}

fn push_module_rng_states(
	module: &dyn ml::Module,
	prefix: &str,
	out: &mut Vec<(String, ml::NamedRngState)>,
) -> PyResult<()> {
	let states = module.all_named_rng_states().map_err(python_error)?;
	for state in states {
		let path = join_path(prefix, state.path());
		out.push((path, state));
	}
	Ok(())
}

fn collect_python_rng_states_inner(
	obj: &Bound<'_, PyAny>,
	prefix: &str,
	visited: &mut HashSet<usize>,
	out: &mut Vec<(String, ml::NamedRngState)>,
) -> PyResult<()> {
	let ptr = obj.as_ptr() as usize;
	if !visited.insert(ptr) {
		return Ok(());
	}

	if let Ok(seq) = obj.extract::<PyRef<'_, PythonSequential>>() {
		if !seq.py_layers.is_empty() {
			let py = obj.py();
			for (idx, layer) in seq.py_layers.iter().enumerate() {
				let child_prefix = join_path(prefix, &idx.to_string());
				collect_python_rng_states_inner(layer.bind(py), &child_prefix, visited, out)?;
			}
			return Ok(());
		}
		return push_module_rng_states(&seq.inner, prefix, out);
	}

	try_native_module!(obj, m => push_module_rng_states(m, prefix, out));

	if is_python_module(obj) {
		let children_dict = obj.getattr("_oa_children")?;
		let children_dict = children_dict.cast::<PyDict>()?;
		for (key, value) in children_dict.iter() {
			if let Ok(name) = key.extract::<String>() {
				let child_prefix = join_path(prefix, &name);
				collect_python_rng_states_inner(&value, &child_prefix, visited, out)?;
			}
		}
		return Ok(());
	}

	if let Ok(list) = obj.cast::<PyList>() {
		for (idx, item) in list.iter().enumerate() {
			let child_prefix = join_path(prefix, &idx.to_string());
			collect_python_rng_states_inner(&item, &child_prefix, visited, out)?;
		}
		return Ok(());
	}
	if let Ok(tuple) = obj.cast::<PyTuple>() {
		for (idx, item) in tuple.iter().enumerate() {
			let child_prefix = join_path(prefix, &idx.to_string());
			collect_python_rng_states_inner(&item, &child_prefix, visited, out)?;
		}
		return Ok(());
	}

	if let Ok(dict_any) = obj.getattr("__dict__")
		&& let Ok(dict) = dict_any.cast::<PyDict>()
	{
		let mut entries = Vec::new();
		for (key, value) in dict.iter() {
			if let Ok(name) = key.extract::<String>() {
				if name.is_empty()
					|| name.starts_with("__")
					|| !name
						.bytes()
						.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
				{
					continue;
				}
				entries.push((name, value));
			}
		}
		entries.sort_by(|a, b| a.0.cmp(&b.0));
		for (name, value) in entries {
			let child_prefix = join_path(prefix, &name);
			collect_python_rng_states_inner(&value, &child_prefix, visited, out)?;
		}
	}

	Ok(())
}

/// Collect live stochastic RNG streams from a Python model in deterministic order.
pub(crate) fn collect_python_rng_states(
	model: &Bound<'_, PyAny>,
) -> PyResult<Vec<(String, ml::NamedRngState)>> {
	let mut visited = HashSet::new();
	let mut out = Vec::new();
	collect_python_rng_states_inner(model, "", &mut visited, &mut out)?;
	Ok(out)
}

/// Capture per-module stochastic RNG stream positions from a Python model.
///
/// Returns a deterministic list of `(path, draw)` pairs suitable for passing to
/// `RunState(..., rng_states=...)` or `restore_rng_states(model, states)`.
#[pyfunction]
pub(crate) fn ml_capture_rng_states(model: &Bound<'_, PyAny>) -> PyResult<Vec<(String, u64)>> {
	let rng_states = collect_python_rng_states(model)?;
	let bridge =
		ParamListModule::from_params_and_rng_states(Vec::new(), rng_states).map_err(python_error)?;
	let positions = ml::capture_rng_states(&bridge).map_err(python_error)?;
	Ok(
		positions
			.into_iter()
			.map(|pos| (pos.path, pos.draw))
			.collect(),
	)
}

/// Restore per-module stochastic RNG stream positions onto a Python model.
///
/// Validation is exact and atomic: duplicate paths, missing streams, or unknown
/// paths fail before any live stream changes.
#[pyfunction]
pub(crate) fn ml_restore_rng_states(
	model: &Bound<'_, PyAny>,
	states: Vec<(String, u64)>,
) -> PyResult<()> {
	let rng_states = collect_python_rng_states(model)?;
	let bridge =
		ParamListModule::from_params_and_rng_states(Vec::new(), rng_states).map_err(python_error)?;
	let positions: Vec<ml::RngStreamPosition> = states
		.into_iter()
		.map(|(path, draw)| ml::RngStreamPosition { path, draw })
		.collect();
	ml::restore_rng_states(&bridge, &positions).map_err(python_error)
}

// ── save_checkpoint ───────────────────────────────────────────────────────────

/// Save an OA `.oam` checkpoint from a `Module`, an object exposing
/// `all_parameters()`, or a flat ordered parameter list, plus an optimizer.
#[pyfunction]
pub(crate) fn ml_save_checkpoint(
	path: &str,
	model_or_params: &Bound<'_, PyAny>,
	optimizer: &Bound<'_, PyAny>,
) -> PyResult<()> {
	let bridge = build_module_bridge(model_or_params)?.ok_or_else(|| {
		pyo3::exceptions::PyTypeError::new_err(
			"expected a Module, an object exposing all_parameters(), or a list of Parameter",
		)
	})?;
	dispatch_save(path, &bridge, optimizer)
}

/// Load an OA `.oam` checkpoint into a `Module`, an object exposing
/// `all_parameters()`, or a flat ordered parameter list, plus an optimizer.
#[pyfunction]
#[pyo3(signature = (path, model_or_params, optimizer, runtime=None))]
pub(crate) fn ml_load_checkpoint(
	py: Python<'_>,
	path: &str,
	model_or_params: &Bound<'_, PyAny>,
	optimizer: &Bound<'_, PyAny>,
	runtime: Option<&PythonRuntime>,
) -> PyResult<()> {
	let runtime = PythonRuntime::resolve(runtime)?;
	let bridge = build_module_bridge(model_or_params)?.ok_or_else(|| {
		pyo3::exceptions::PyTypeError::new_err(
			"expected a Module, an object exposing all_parameters(), or a list of Parameter",
		)
	})?;
	dispatch_load(&runtime, path, &bridge, optimizer)?;
	bridge.sync_loaded_buffers(py)
}

fn dispatch_save(
	path: &str,
	model: &ParamListModule,
	optimizer: &Bound<'_, PyAny>,
) -> PyResult<()> {
	if let Ok(opt) = optimizer.extract::<PyRef<PythonSgd>>() {
		return ml::save_checkpoint(path, model, &opt.inner).map_err(python_error);
	}
	if let Ok(opt) = optimizer.extract::<PyRef<PythonAdam>>() {
		return ml::save_checkpoint(path, model, &opt.inner).map_err(python_error);
	}
	if let Ok(opt) = optimizer.extract::<PyRef<PythonAdamW>>() {
		return ml::save_checkpoint(path, model, &opt.inner).map_err(python_error);
	}
	if let Ok(opt) = optimizer.extract::<PyRef<PythonMuon>>() {
		return ml::save_checkpoint(path, model, &opt.inner).map_err(python_error);
	}
	Err(pyo3::exceptions::PyTypeError::new_err(
		"optimizer must be one of Sgd, Adam, AdamW, or Muon",
	))
}

fn dispatch_load(
	runtime: &oa::Runtime,
	path: &str,
	model: &ParamListModule,
	optimizer: &Bound<'_, PyAny>,
) -> PyResult<()> {
	if let Ok(mut opt) = optimizer.extract::<PyRefMut<PythonSgd>>() {
		return ml::load_checkpoint_on(runtime, path, model, &mut opt.inner).map_err(python_error);
	}
	if let Ok(mut opt) = optimizer.extract::<PyRefMut<PythonAdam>>() {
		return ml::load_checkpoint_on(runtime, path, model, &mut opt.inner).map_err(python_error);
	}
	if let Ok(mut opt) = optimizer.extract::<PyRefMut<PythonAdamW>>() {
		return ml::load_checkpoint_on(runtime, path, model, &mut opt.inner).map_err(python_error);
	}
	if let Ok(mut opt) = optimizer.extract::<PyRefMut<PythonMuon>>() {
		return ml::load_checkpoint_on(runtime, path, model, &mut opt.inner).map_err(python_error);
	}
	Err(pyo3::exceptions::PyTypeError::new_err(
		"optimizer must be one of Sgd, Adam, AdamW, or Muon",
	))
}

/// Save module or parameter-list weights in native `.oam` format without optimizer state.
#[pyfunction]
pub(crate) fn ml_save_weights(path: &str, model_or_params: &Bound<'_, PyAny>) -> PyResult<()> {
	let bridge = build_module_bridge(model_or_params)?.ok_or_else(|| {
		pyo3::exceptions::PyTypeError::new_err(
			"expected a list of Parameter or a module exposing all_parameters()",
		)
	})?;
	ml::save_weights(path, &bridge).map_err(python_error)
}

/// Load weights from an `.oam` file (weights-only or full checkpoint) into a module or parameter list.
#[pyfunction]
#[pyo3(signature = (path, model_or_params, runtime=None))]
pub(crate) fn ml_load_weights(
	py: Python<'_>,
	path: &str,
	model_or_params: &Bound<'_, PyAny>,
	runtime: Option<&PythonRuntime>,
) -> PyResult<()> {
	let runtime = PythonRuntime::resolve(runtime)?;
	let bridge = build_module_bridge(model_or_params)?.ok_or_else(|| {
		pyo3::exceptions::PyTypeError::new_err(
			"expected a list of Parameter or a module exposing all_parameters()",
		)
	})?;
	ml::load_weights_on(&runtime, path, &bridge).map_err(python_error)?;
	bridge.sync_loaded_buffers(py)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_function(wrap_pyfunction!(ml_save_checkpoint, module)?)?;
	module.add_function(wrap_pyfunction!(ml_load_checkpoint, module)?)?;
	module.add_function(wrap_pyfunction!(ml_save_weights, module)?)?;
	module.add_function(wrap_pyfunction!(ml_load_weights, module)?)?;
	module.add_function(wrap_pyfunction!(ml_capture_rng_states, module)?)?;
	module.add_function(wrap_pyfunction!(ml_restore_rng_states, module)?)?;
	module.add_function(wrap_pyfunction!(ml_native_named_parameters, module)?)?;
	module.add_function(wrap_pyfunction!(ml_native_named_buffers, module)?)?;
	Ok(())
}
