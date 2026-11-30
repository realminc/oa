//! Reinforcement-learning bindings as a group.
//!
//! Mirrors the Rust `ml/rl/` ownership: environments, rollout and replay
//! storage, advantage estimation, policy evaluation, collection, and the
//! algorithm trainer wrappers with their configuration and telemetry
//! records.

use pyo3::prelude::*;

pub(crate) mod actor_critic;
pub(crate) mod advantage;
pub(crate) mod collector;
pub(crate) mod environment;
pub(crate) mod evaluation;
pub(crate) mod loss;
pub(crate) mod policy;
pub(crate) mod replay;
pub(crate) mod rollout;
pub(crate) mod trainer;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	loss::register(module)?;
	advantage::register(module)?;
	policy::register(module)?;
	trainer::register(module)?;
	collector::register(module)?;
	evaluation::register(module)?;
	environment::register(module)?;
	replay::register(module)?;
	rollout::register(module)?;
	actor_critic::register(module)?;
	Ok(())
}
