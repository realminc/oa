//! Deterministic on-device augmentation composed from existing OA operations.
//!
//! These helpers keep every intermediate on the device: noise generation,
//! level measurement, scaling, and mixing all record ordinary semantic
//! operations, so an augmentation chain can be captured into one execution
//! plan like any other OA graph.

use crate::{Audio, Error, Result, matrix};

pub use crate::core::augmentation::AugmentationSample;
use crate::core::augmentation::{next_u64, sample_state};

use super::{NormalizeAudioConfig, clip, gain, normalize};

/// Noise distribution used by [`noise_like`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NoiseDistribution {
	/// Uniform samples in `[-amplitude, amplitude]`.
	Uniform,
	/// Zero-mean Gaussian samples with `amplitude` standard deviation.
	#[default]
	Gaussian,
}

/// Generate deterministic Philox noise matching `input`'s shape, rate, and layout.
///
/// The same `(seed, distribution, amplitude)` triple always produces the same
/// samples, which keeps augmentation recipes replayable across runs and
/// languages.
///
/// # Errors
///
/// Returns an error when `amplitude` is negative or non-finite, or noise
/// generation/allocation fails.
pub fn noise_like(
	input: &Audio,
	distribution: NoiseDistribution,
	amplitude: f32,
	seed: u64,
) -> Result<Audio> {
	if !(amplitude.is_finite() && amplitude >= 0.0) {
		return Err(Error::invalid_argument(
			"audio::noise_like amplitude must be finite and nonnegative",
		));
	}
	let matrix = match distribution {
		NoiseDistribution::Uniform => {
			matrix::philox_uniform(input.as_matrix(), -amplitude, amplitude, seed)?
		}
		NoiseDistribution::Gaussian => matrix::philox_normal(input.as_matrix(), 0.0, amplitude, seed)?,
	};
	Audio::new(matrix, input.sample_rate(), input.layout())
}

/// Mix `noise` into `signal` at `snr_db` decibels signal-to-noise ratio.
///
/// `noise` is scaled so its RMS sits `snr_db` below `signal`'s RMS before the
/// two are summed. A `1e-8` floor on the noise RMS keeps zero-valued noise
/// inputs finite. Both inputs must share channel count, sample count, sample
/// rate, and layout.
///
/// # Errors
///
/// Returns an error when `snr_db` is non-finite, the inputs' audio contract
/// differs, or an intermediate operation fails.
pub fn mix_snr(signal: &Audio, noise: &Audio, snr_db: f32) -> Result<Audio> {
	if !snr_db.is_finite() || !10.0_f32.powf(-snr_db / 20.0).is_finite() {
		return Err(Error::invalid_argument(
			"audio::mix_snr snr_db must yield a finite gain",
		));
	}
	if signal.channels() != noise.channels()
		|| signal.samples() != noise.samples()
		|| signal.sample_rate() != noise.sample_rate()
		|| signal.layout() != noise.layout()
	{
		return Err(Error::invalid_argument(
			"audio::mix_snr inputs must share channels, samples, rate, and layout",
		));
	}
	let signal_matrix = signal.as_matrix();
	let noise_matrix = noise.as_matrix();
	let signal_power = matrix::mean(&matrix::mul(signal_matrix, signal_matrix)?, -1)?;
	let noise_power = matrix::mean(&matrix::mul(noise_matrix, noise_matrix)?, -1)?;
	// RMS floor keeps zero-valued noise finite instead of producing inf/NaN.
	let gain = matrix::scale(
		&matrix::div(
			&matrix::sqrt(&signal_power)?,
			&matrix::sqrt(&matrix::add_scalar(&noise_power, 1.0e-16)?)?,
		)?,
		10.0_f32.powf(-snr_db / 20.0),
	)?;
	let mixed = matrix::add(signal_matrix, &matrix::mul(noise_matrix, &gain)?)?;
	Audio::new(mixed, signal.sample_rate(), signal.layout())
}

/// One stage of an ordered audio preprocessing pipeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AugmentationTransform {
	Gain {
		db: f32,
	},
	Normalize(NormalizeAudioConfig),
	Clip {
		minimum: f32,
		maximum: f32,
	},
	RandomGain {
		min_db: f32,
		max_db: f32,
	},
	/// Add device-generated noise at a sampled signal-to-noise ratio.
	RandomNoise {
		distribution: NoiseDistribution,
		min_snr_db: f32,
		max_snr_db: f32,
	},
}

/// Composable preprocessing for a device-resident clip.
#[derive(Clone, Debug)]
pub struct AugmentationPipeline {
	transforms: Vec<AugmentationTransform>,
}

impl AugmentationPipeline {
	/// Validate every stage before accepting the pipeline.
	pub fn new(transforms: impl Into<Vec<AugmentationTransform>>) -> Result<Self> {
		use AugmentationTransform::*;
		let transforms = transforms.into();
		for transform in &transforms {
			let valid = match *transform {
				Gain { db } | Normalize(NormalizeAudioConfig { target_db: db, .. }) => {
					(-300. ..=100.).contains(&db)
				}
				Clip { minimum, maximum } => {
					minimum.is_finite() && maximum.is_finite() && minimum <= maximum
				}
				RandomGain { min_db, max_db } => {
					(-300. ..=100.).contains(&min_db) && (-300. ..=100.).contains(&max_db) && min_db <= max_db
				}
				RandomNoise {
					min_snr_db,
					max_snr_db,
					..
				} => {
					min_snr_db.is_finite()
						&& max_snr_db.is_finite()
						&& min_snr_db <= max_snr_db
						&& 10.0_f32.powf(-min_snr_db / 20.).is_finite()
				}
			};
			if !valid {
				return Err(Error::invalid_argument(format!(
					"invalid audio augmentation transform {transform:?}"
				)));
			}
		}
		Ok(Self { transforms })
	}

	/// Apply the stages in order. Pass None for evaluation, which skips random stages.
	///
	/// A training key identifies a clip independently of dataset iteration order.
	/// Level and SNR controls are sampled on the host. Noise and sample processing
	/// run on the device. Captured noise uses OA's Philox replay counter.
	pub fn prepare(&self, input: &Audio, training: Option<AugmentationSample>) -> Result<Audio> {
		use AugmentationTransform::*;
		let mut state = training.map(sample_state);
		let mut audio = input.clone();
		for &stage in &self.transforms {
			audio = match stage {
				Gain { db } => gain(&audio, db)?,
				Normalize(config) => normalize(&audio, config)?,
				Clip { minimum, maximum } => clip(&audio, minimum, maximum)?,
				RandomGain { min_db, max_db } => {
					let Some(state) = state.as_mut() else {
						continue;
					};
					gain(&audio, draw_db(state, min_db, max_db))?
				}
				RandomNoise {
					distribution,
					min_snr_db,
					max_snr_db,
				} => {
					let Some(state) = state.as_mut() else {
						continue;
					};
					let snr = draw_db(state, min_snr_db, max_snr_db);
					// Seed zero requests entropy in the Matrix RNG API.
					let seed = next_u64(state).max(1);
					let noise = noise_like(&audio, distribution, 1., seed)?;
					mix_snr(&audio, &noise, snr)?
				}
			};
		}
		Ok(audio)
	}
}

fn draw_db(state: &mut u64, min: f32, max: f32) -> f32 {
	let fraction = (next_u64(state) >> 40) as f64 / (1 << 24) as f64;
	(f64::from(min) + fraction * (f64::from(max) - f64::from(min))) as f32
}
