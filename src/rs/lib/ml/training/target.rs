//! Exact target-network synchronization shared by off-policy trainers.

use crate::{Error, Matrix, Result, Runtime, matrix};

use crate::ml::{Module, Parameter};

fn collect_routes(
	runtime: &Runtime,
	pairs: &[(&dyn Module, &dyn Module)],
	algorithm: &'static str,
) -> Result<Vec<(Matrix, Parameter)>> {
	let mut routes = Vec::new();
	for (source_module, destination_module) in pairs {
		let source = source_module.all_named_parameters()?;
		let destination = destination_module.all_named_parameters()?;
		if source.len() != destination.len() {
			return Err(Error::invalid_argument(format!(
				"{algorithm} source and target modules have different parameter counts"
			)));
		}
		for (source, destination) in source.iter().zip(&destination) {
			let source_parameter = source.parameter();
			let destination_parameter = destination.parameter();
			let source_data = source_parameter.data();
			let destination_data = destination_parameter.data();
			if source.path() != destination.path()
				|| source_parameter.same_as(&destination_parameter)
				|| source_data.shape() != destination_data.shape()
				|| source_data.dtype() != destination_data.dtype()
				|| !runtime.owns_matrix(&source_data)
				|| !runtime.owns_matrix(&destination_data)
			{
				return Err(Error::invalid_argument(format!(
					"{algorithm} source and target module schemas do not match"
				)));
			}
			destination_parameter.validate_can_update()?;
			routes.push((source_data, destination_parameter));
		}
	}
	Ok(routes)
}

pub(super) fn validate_exact_schema(
	runtime: &Runtime,
	pairs: &[(&dyn Module, &dyn Module)],
	algorithm: &'static str,
) -> Result<()> {
	let routes = collect_routes(runtime, pairs, algorithm)?;
	for (_, destination) in routes {
		destination.set_requires_grad(false);
	}
	Ok(())
}

pub(super) fn sync_exact(
	runtime: &Runtime,
	pairs: &[(&dyn Module, &dyn Module)],
	algorithm: &'static str,
) -> Result<()> {
	let routes = collect_routes(runtime, pairs, algorithm)?;
	let copies = routes
		.iter()
		.map(|(source, _)| matrix::copy(source))
		.collect::<Result<Vec<_>>>()?;
	for ((_, destination), copied) in routes.into_iter().zip(copies) {
		destination.replace_data(copied)?;
		destination.set_requires_grad(false);
	}
	runtime.checkpoint()?.wait()
}
