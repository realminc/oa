//! Scale-invariant signal-to-distortion ratio for waveform comparisons.

use crate::{DType, Error, Matrix, Result};

/// Compute the scale-invariant signal-to-distortion ratio of `estimate`
/// against `reference`, in decibels.
///
/// Both waveforms are de-meaned before the optimal projection `s_target =
/// <ŝ, s> / ||s||² · s` removes any residual scaling or DC offset, so the
/// metric reflects distortion rather than gain differences. The two inputs are
/// read back explicitly — the same once-per-evaluation host-observation
/// boundary the other ML metrics use — and the projection runs on the host.
/// Exact reconstructions return `f32::INFINITY`; SI-SDR is unbounded below.
///
/// # Errors
///
/// Returns an error when the inputs are not same-shape FP32 vectors, are
/// empty, have different Runtime owners, readback fails, or `reference` has no
/// energy after de-meaning.
pub fn si_sdr(estimate: &Matrix, reference: &Matrix) -> Result<f32> {
	if estimate.dtype() != DType::F32
		|| reference.dtype() != DType::F32
		|| estimate.shape() != reference.shape()
		|| estimate.num_elements() == 0
	{
		return Err(Error::invalid_argument(
			"ml si_sdr requires nonempty same-shape FP32 vectors",
		));
	}
	if !estimate.runtime().same_as(reference.runtime()) {
		return Err(Error::invalid_argument(
			"ml si_sdr requires same-runtime inputs",
		));
	}
	let estimate = estimate.read_f32()?;
	let reference = reference.read_f32()?;
	let n = estimate.len() as f64;
	let mean_est = estimate.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
	let mean_ref = reference.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
	let mut dot = 0.0f64;
	let mut ref_energy = 0.0f64;
	for (&e, &r) in estimate.iter().zip(reference.iter()) {
		let r = f64::from(r) - mean_ref;
		dot += (f64::from(e) - mean_est) * r;
		ref_energy += r * r;
	}
	if ref_energy <= f64::from(f32::EPSILON) {
		return Err(Error::invalid_argument(
			"ml si_sdr requires a reference with nonzero de-meaned energy",
		));
	}
	let scale = dot / ref_energy;
	let mut target_energy = 0.0f64;
	let mut residual_energy = 0.0f64;
	for (&e, &r) in estimate.iter().zip(reference.iter()) {
		let target = scale * (f64::from(r) - mean_ref);
		target_energy += target * target;
		let residual = f64::from(e) - mean_est - target;
		residual_energy += residual * residual;
	}
	Ok((10.0 * (target_energy / residual_energy.max(f64::MIN_POSITIVE)).log10()) as f32)
}

/// Record the mean per-element scale-invariant SDR of `estimate` against
/// `reference`, in decibels, as a scalar F32 matrix.
///
/// Unlike [`si_sdr`], no host readback or de-meaning happens: the optimal
/// projection and ratio are recorded as device operations, so the result can
/// be captured as a training-program observed output (for example through
/// [`crate::ml::training::Training::step_scalars`]) or evaluated inside a
/// recorded step. Leading (batch) elements project independently and the
/// batch mean is returned; a rank-1 input is treated as a single element.
/// A `1.0e-12` energy floor keeps exact reconstructions finite.
///
/// # Errors
///
/// Returns an error when the inputs are not same-shape FP32 tensors, are
/// empty, have different Runtime owners, or an operation fails to record.
pub fn si_sdr_matrix(estimate: &Matrix, reference: &Matrix) -> Result<Matrix> {
	if estimate.dtype() != DType::F32
		|| reference.dtype() != DType::F32
		|| estimate.shape() != reference.shape()
		|| estimate.num_elements() == 0
	{
		return Err(Error::invalid_argument(
			"ml si_sdr_matrix requires nonempty same-shape FP32 tensors",
		));
	}
	if !estimate.runtime().same_as(reference.runtime()) {
		return Err(Error::invalid_argument(
			"ml si_sdr_matrix requires same-runtime inputs",
		));
	}
	let rank = estimate.shape().len();
	// Energy summed over every trailing axis, rank kept, so the scale factor
	// broadcasts back: [B,T,F,C] -> [B,1,1,1]. Rank-1 input reduces to [1].
	let energy = |input: &Matrix| -> Result<Matrix> {
		let mut out = input.clone();
		for dim in (if rank <= 1 { 0 } else { 1 })..rank.max(1) {
			out = crate::matrix::sum(&out, dim as i32)?;
		}
		Ok(out)
	};
	let dot = energy(&crate::matrix::mul(estimate, reference)?)?;
	let ref2 = energy(&crate::matrix::mul(reference, reference)?)?;
	let scale = crate::matrix::div(&dot, &crate::matrix::add_scalar(&ref2, 1.0e-12)?)?;
	let target = crate::matrix::mul(&scale, reference)?;
	let residual = crate::matrix::sub(estimate, &target)?;
	let target2 = energy(&crate::matrix::mul(&target, &target)?)?;
	let residual2 = energy(&crate::matrix::mul(&residual, &residual)?)?;
	let ratio = crate::matrix::div(
		&crate::matrix::add_scalar(&target2, 1.0e-12)?,
		&crate::matrix::add_scalar(&residual2, 1.0e-12)?,
	)?;
	// 10·log10(x) = ln(x) / (ln 10 / 10)
	let db = crate::matrix::div_scalar(&crate::matrix::log(&ratio)?, std::f32::consts::LN_10 / 10.0)?;
	crate::matrix::mean(&db, -1)?.reshape([])
}
