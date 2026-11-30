//! Supervised training bindings as a group.
//!
//! Mirrors the Rust `ml/training/` ownership one-to-one: the `Training`
//! lifecycle wrapper, config, and snapshots live in `iterator`, native
//! callback wrappers and the Python hook bridge in `callback`, running
//! metrics in `metric`, learning-rate schedules in `scheduler`, captured
//! programs in `program`, and live session control in `session`.

use pyo3::prelude::*;

pub(crate) mod callback;
pub(crate) mod iterator;
pub(crate) mod metric;
mod program;
pub(crate) mod scheduler;
mod session;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	iterator::register(module)?;
	callback::register(module)?;
	metric::register(module)?;
	scheduler::register(module)?;
	program::register(module)?;
	session::register(module)?;
	Ok(())
}
