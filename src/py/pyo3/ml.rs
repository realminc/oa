use pyo3::prelude::*;

mod autograd;
mod checkpoint;
mod checkpoint_fns;
mod nn;
mod ops;
mod optim;
pub(crate) mod precision;
pub(crate) mod rl;
mod tokenizer;
pub(crate) mod training;

pub(crate) use optim::{PythonAdam, PythonAdamW, PythonMuon, PythonSgd};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	ops::register(module)?;
	tokenizer::register(module)?;
	autograd::register(module)?;
	optim::register(module)?;
	precision::register(module)?;
	checkpoint::register(module)?;
	checkpoint_fns::register(module)?;
	training::register(module)?;
	nn::register(module)?;
	rl::register(module)?;
	Ok(())
}
