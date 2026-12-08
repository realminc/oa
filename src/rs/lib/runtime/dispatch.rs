#[cfg(feature = "audio")]
use crate::Audio;
#[cfg(feature = "image")]
use crate::Image;
#[cfg(feature = "ml")]
use crate::ml::QuantMatrix;
use crate::{Error, Matrix, OpAttribute, OperationContract, Result};

use super::dna::kernel::KernelId;

/// Borrowed semantic inputs and outputs for one executable lowering.
pub(crate) struct SemanticDispatch<'a> {
	pub(crate) contract: OperationContract,
	pub(crate) inputs: &'a [&'a Matrix],
	pub(crate) outputs: &'a [&'a Matrix],
	pub(crate) attributes: &'a [OpAttribute],
}

/// Borrowed semantic values for a contract with explicitly absent inputs.
pub(crate) struct OptionalSemanticDispatch<'a> {
	pub(crate) contract: OperationContract,
	pub(crate) inputs: &'a [Option<&'a Matrix>],
	pub(crate) outputs: &'a [&'a Matrix],
	pub(crate) attributes: &'a [OpAttribute],
}

impl OptionalSemanticDispatch<'_> {
	pub(crate) fn validate_kernel(&self, kernel: KernelId) -> Result<()> {
		let registered = kernel.semantic_contract().ok_or_else(|| {
			Error::internal(format!(
				"lowering-only kernel {} cannot record a direct semantic operation",
				kernel.report_name()
			))
		})?;
		if registered.name() != self.contract.name() || registered.hash() != self.contract.hash() {
			return Err(Error::internal(format!(
				"kernel {} is registered for {}, not {}",
				kernel.report_name(),
				registered.name(),
				self.contract.name()
			)));
		}
		Ok(())
	}
}

impl SemanticDispatch<'_> {
	pub(crate) fn validate_kernel(&self, kernel: KernelId) -> Result<()> {
		let registered = kernel.semantic_contract().ok_or_else(|| {
			Error::internal(format!(
				"lowering-only kernel {} cannot record a direct semantic operation",
				kernel.report_name()
			))
		})?;
		if registered.name() != self.contract.name() || registered.hash() != self.contract.hash() {
			return Err(Error::internal(format!(
				"kernel {} is registered for {}, not {}",
				kernel.report_name(),
				registered.name(),
				self.contract.name()
			)));
		}
		Ok(())
	}
}

/// Semantic input whose public value kind can be Audio or its spectral Matrix form.
#[cfg(feature = "audio")]
pub(crate) enum AudioSemanticInput<'a> {
	Audio(&'a Audio),
	Matrix(&'a Matrix),
}

/// Semantic output whose public value kind can differ from its Audio input.
#[cfg(feature = "audio")]
pub(crate) enum AudioSemanticOutput<'a> {
	Audio(&'a Audio),
	Matrix(&'a Matrix),
}

/// Borrowed Audio-valued semantic operation for one or more executable nodes.
#[cfg(feature = "audio")]
pub(crate) struct AudioSemanticDispatch<'a> {
	pub(crate) contract: OperationContract,
	pub(crate) inputs: &'a [AudioSemanticInput<'a>],
	pub(crate) outputs: &'a [AudioSemanticOutput<'a>],
	pub(crate) attributes: &'a [OpAttribute],
}

#[cfg(feature = "audio")]
impl AudioSemanticDispatch<'_> {
	pub(crate) fn validate_kernel(&self, kernel: KernelId) -> Result<()> {
		let registered = kernel.semantic_contract().ok_or_else(|| {
			Error::internal(format!(
				"lowering-only kernel {} cannot record a direct Audio operation",
				kernel.report_name()
			))
		})?;
		if registered.name() != self.contract.name() || registered.hash() != self.contract.hash() {
			return Err(Error::internal(format!(
				"kernel {} is registered for {}, not {}",
				kernel.report_name(),
				registered.name(),
				self.contract.name()
			)));
		}
		Ok(())
	}
}

/// Semantic input accepted by a quantized-weight operation.
#[cfg(feature = "ml")]
pub(crate) enum QuantSemanticInput<'a> {
	Matrix(&'a Matrix),
	QuantMatrix(&'a QuantMatrix),
}

/// Semantic output produced by a quantized-weight operation.
#[cfg(feature = "ml")]
pub(crate) enum QuantSemanticOutput<'a> {
	Matrix(&'a Matrix),
	QuantMatrix(&'a QuantMatrix),
}

/// Borrowed quantized-weight semantic operation for one composite lowering.
///
/// The executable nodes always bind ordinary [`Matrix`] storage; only the
/// committed parent contract carries the [`QuantMatrix`] value kind.
#[cfg(feature = "ml")]
pub(crate) struct QuantSemanticDispatch<'a> {
	pub(crate) contract: OperationContract,
	pub(crate) inputs: &'a [QuantSemanticInput<'a>],
	pub(crate) outputs: &'a [QuantSemanticOutput<'a>],
	pub(crate) attributes: &'a [OpAttribute],
}

/// Semantic input accepted by an Image operation.
///
/// Spatial transforms keep pixels as an [`Image`] while maps and transform
/// coefficients remain ordinary [`Matrix`] values in the semantic graph.
#[cfg(feature = "image")]
pub(crate) enum ImageSemanticInput<'a> {
	Image(&'a Image),
	Matrix(&'a Matrix),
}

/// Semantic output produced by an Image operation.
///
/// Pixel transformations keep their [`Image`] result; statistic and
/// interpretation operations produce ordinary [`Matrix`] values instead.
#[cfg(feature = "image")]
pub(crate) enum ImageSemanticOutput<'a> {
	Image(&'a Image),
	Matrix(&'a Matrix),
}

/// Borrowed Image-valued semantic operation for one executable lowering.
#[cfg(feature = "image")]
pub(crate) struct ImageSemanticDispatch<'a> {
	pub(crate) contract: OperationContract,
	pub(crate) inputs: &'a [ImageSemanticInput<'a>],
	pub(crate) outputs: &'a [ImageSemanticOutput<'a>],
	pub(crate) attributes: &'a [OpAttribute],
}

#[cfg(feature = "image")]
impl ImageSemanticDispatch<'_> {
	pub(crate) fn validate_kernel(&self, kernel: KernelId) -> Result<()> {
		let registered = kernel.semantic_contract().ok_or_else(|| {
			Error::internal(format!(
				"lowering-only kernel {} cannot record a direct Image operation",
				kernel.report_name()
			))
		})?;
		if registered.name() != self.contract.name() || registered.hash() != self.contract.hash() {
			return Err(Error::internal(format!(
				"kernel {} is registered for {}, not {}",
				kernel.report_name(),
				registered.name(),
				self.contract.name()
			)));
		}
		Ok(())
	}
}
