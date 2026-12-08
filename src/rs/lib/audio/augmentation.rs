//! Deterministic on-device augmentation composed from existing OA operations.
//!
//! These helpers keep every intermediate on the device: noise generation,
//! level measurement, scaling, and mixing all record ordinary semantic
//! operations, so an augmentation chain can be captured into one execution
//! plan like any other OA graph.

use crate::{Audio, Error, Result, matrix};

pub use crate::core::augmentation::{AugmentationSample, NoiseDistribution};
use crate::core::augmentation::{next_u64, sample_state};

use super::batch::crop_to;
use super::{BiquadCoefficients, NormalizeAudioConfig, biquad, clip, gain, normalize, reverb};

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
	/// Circular temporal shift by `offset` samples, preserving length.
	Shift {
		offset: i64,
	},
	/// Crop the `samples`-long window starting at `offset`.
	Crop {
		offset: u64,
		samples: u64,
	},
	/// Schroeder reverb tail, cropped back to the input length.
	Reverb {
		decay_seconds: f32,
		wet: f32,
	},
	/// RBJ biquad lowpass at `hz` cutoff.
	Lowpass {
		hz: f32,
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
	/// Sampled circular temporal shift in `±max_samples`.
	RandomShift {
		max_samples: u64,
	},
	/// Sampled-offset crop of `samples`. Clips prepared with the same
	/// [`AugmentationSample`] key receive the same window, which makes this
	/// the matched-cropping stage for clean/noise pairs.
	RandomCrop {
		samples: u64,
	},
	/// Sampled Schroeder reverb, cropped back to the input length.
	RandomReverb {
		min_decay_seconds: f32,
		max_decay_seconds: f32,
		min_wet: f32,
		max_wet: f32,
	},
	/// Sampled RBJ lowpass cutoff — bandwidth degradation.
	RandomLowpass {
		min_hz: f32,
		max_hz: f32,
	},
	/// Device-generated noise lowpassed at a sampled cutoff and mixed at a
	/// sampled signal-to-noise ratio — colored noise.
	RandomColoredNoise {
		distribution: NoiseDistribution,
		min_snr_db: f32,
		max_snr_db: f32,
		min_hz: f32,
		max_hz: f32,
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
			let snr_range = |min_snr_db: f32, max_snr_db: f32| {
				min_snr_db.is_finite()
					&& max_snr_db.is_finite()
					&& min_snr_db <= max_snr_db
					&& 10.0_f32.powf(-min_snr_db / 20.).is_finite()
			};
			let hz_range = |min_hz: f32, max_hz: f32| {
				min_hz.is_finite() && max_hz.is_finite() && 0. < min_hz && min_hz <= max_hz
			};
			let valid = match *transform {
				Gain { db } | Normalize(NormalizeAudioConfig { target_db: db, .. }) => {
					(-300. ..=100.).contains(&db)
				}
				Clip { minimum, maximum } => {
					minimum.is_finite() && maximum.is_finite() && minimum <= maximum
				}
				Shift { .. } => true,
				Crop { samples, .. } | RandomCrop { samples } => samples > 0,
				Reverb { decay_seconds, wet } => {
					(0.1..=10.).contains(&decay_seconds) && (0. ..=1.).contains(&wet)
				}
				Lowpass { hz } => hz.is_finite() && hz > 0.,
				RandomGain { min_db, max_db } => {
					(-300. ..=100.).contains(&min_db) && (-300. ..=100.).contains(&max_db) && min_db <= max_db
				}
				RandomNoise {
					min_snr_db,
					max_snr_db,
					..
				} => snr_range(min_snr_db, max_snr_db),
				RandomShift { .. } => true,
				RandomReverb {
					min_decay_seconds,
					max_decay_seconds,
					min_wet,
					max_wet,
				} => {
					(0.1..=10.).contains(&min_decay_seconds)
						&& (0.1..=10.).contains(&max_decay_seconds)
						&& min_decay_seconds <= max_decay_seconds
						&& (0. ..=1.).contains(&min_wet)
						&& (0. ..=1.).contains(&max_wet)
						&& min_wet <= max_wet
				}
				RandomLowpass { min_hz, max_hz } => hz_range(min_hz, max_hz),
				RandomColoredNoise {
					min_snr_db,
					max_snr_db,
					min_hz,
					max_hz,
					..
				} => snr_range(min_snr_db, max_snr_db) && hz_range(min_hz, max_hz),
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
				Shift { offset } => circular_shift(&audio, offset)?,
				Crop { offset, samples } => crop_window(&audio, offset, samples)?,
				Reverb { decay_seconds, wet } => reverb_crop(&audio, decay_seconds, wet)?,
				Lowpass { hz } => lowpass(&audio, hz)?,
				RandomGain { min_db, max_db } => {
					let Some(state) = state.as_mut() else {
						continue;
					};
					gain(&audio, draw_range(state, min_db, max_db))?
				}
				RandomNoise {
					distribution,
					min_snr_db,
					max_snr_db,
				} => {
					let Some(state) = state.as_mut() else {
						continue;
					};
					let snr = draw_range(state, min_snr_db, max_snr_db);
					// Seed zero requests entropy in the Matrix RNG API.
					let seed = next_u64(state).max(1);
					let noise = noise_like(&audio, distribution, 1., seed)?;
					mix_snr(&audio, &noise, snr)?
				}
				RandomShift { max_samples } => {
					let Some(state) = state.as_mut() else {
						continue;
					};
					// Offsets beyond the clip length wrap anyway; cap the draw.
					let max = max_samples
						.min(audio.samples() as u64)
						.min(i64::MAX as u64 / 2);
					let offset = draw_index(state, max * 2 + 1) as i64 - max as i64;
					circular_shift(&audio, offset)?
				}
				RandomCrop { samples } => {
					let Some(state) = state.as_mut() else {
						continue;
					};
					let length = audio.samples() as u64;
					if samples > length {
						return Err(Error::invalid_argument(format!(
							"audio::prepare RandomCrop samples {samples} exceeds input length {length}"
						)));
					}
					let offset = draw_index(state, length - samples + 1);
					crop_window(&audio, offset, samples)?
				}
				RandomReverb {
					min_decay_seconds,
					max_decay_seconds,
					min_wet,
					max_wet,
				} => {
					let Some(state) = state.as_mut() else {
						continue;
					};
					let decay = draw_range(state, min_decay_seconds, max_decay_seconds);
					let wet = draw_range(state, min_wet, max_wet);
					reverb_crop(&audio, decay, wet)?
				}
				RandomLowpass { min_hz, max_hz } => {
					let Some(state) = state.as_mut() else {
						continue;
					};
					lowpass(&audio, draw_range(state, min_hz, max_hz))?
				}
				RandomColoredNoise {
					distribution,
					min_snr_db,
					max_snr_db,
					min_hz,
					max_hz,
				} => {
					let Some(state) = state.as_mut() else {
						continue;
					};
					let snr = draw_range(state, min_snr_db, max_snr_db);
					let hz = draw_range(state, min_hz, max_hz);
					let seed = next_u64(state).max(1);
					let noise = noise_like(&audio, distribution, 1., seed)?;
					let noise = lowpass(&noise, hz)?;
					mix_snr(&audio, &noise, snr)?
				}
			};
		}
		Ok(audio)
	}
}

fn draw_range(state: &mut u64, min: f32, max: f32) -> f32 {
	let fraction = (next_u64(state) >> 40) as f64 / (1 << 24) as f64;
	(f64::from(min) + fraction * (f64::from(max) - f64::from(min))) as f32
}

/// Uniform index in `0..range`; `range` must be nonzero.
fn draw_index(state: &mut u64, range: u64) -> u64 {
	let fraction = (next_u64(state) >> 40) as f64 / (1 << 24) as f64;
	(fraction * range as f64) as u64
}

/// Roll the clip by `offset` samples, wrapping the tail around to the front.
fn circular_shift(input: &Audio, offset: i64) -> Result<Audio> {
	let length = i64::try_from(input.samples())
		.map_err(|_| Error::out_of_range("audio augmentation input length exceeds i64"))?;
	let wrapped = offset.rem_euclid(length);
	if wrapped == 0 {
		return Ok(input.clone());
	}
	let matrix = input.as_matrix();
	let tail = matrix::slice(matrix, 1, length - wrapped, length)?;
	let head = matrix::slice(matrix, 1, 0, length - wrapped)?;
	Audio::new(
		matrix::concat(&[tail, head], 1)?,
		input.sample_rate(),
		input.layout(),
	)
}

/// Crop the `samples`-long window at `offset`.
fn crop_window(input: &Audio, offset: u64, samples: u64) -> Result<Audio> {
	let length = input.samples() as u64;
	let end = offset
		.checked_add(samples)
		.filter(|&end| samples > 0 && end <= length)
		.ok_or_else(|| {
			Error::invalid_argument(format!(
				"audio augmentation crop [{offset}, {offset} + {samples}) exceeds input length {length}"
			))
		})?;
	let window = matrix::slice(input.as_matrix(), 1, offset as i64, end as i64)?;
	Audio::new(window, input.sample_rate(), input.layout())
}

/// Render a reverb tail, then crop back to the input length so the stage
/// preserves clip duration for matched clean/noise recipes.
fn reverb_crop(input: &Audio, decay_seconds: f32, wet: f32) -> Result<Audio> {
	let reverberated = reverb(input, decay_seconds, wet)?;
	crop_to(&reverberated, input.samples())
}

/// RBJ biquad lowpass (Butterworth Q) at `hz` — bandwidth shaping.
fn lowpass(input: &Audio, hz: f32) -> Result<Audio> {
	let nyquist = f64::from(input.sample_rate()) / 2.0;
	if !(hz.is_finite() && f64::from(hz) > 0.0 && f64::from(hz) < nyquist) {
		return Err(Error::invalid_argument(format!(
			"audio augmentation lowpass cutoff {hz} must be within (0, {nyquist})"
		)));
	}
	let w0 = 2.0 * std::f64::consts::PI * f64::from(hz) / f64::from(input.sample_rate());
	let (sin, cos) = w0.sin_cos();
	let alpha = sin / std::f64::consts::SQRT_2;
	let a0 = 1.0 + alpha;
	biquad(
		input,
		BiquadCoefficients {
			b0: ((1.0 - cos) / 2.0 / a0) as f32,
			b1: ((1.0 - cos) / a0) as f32,
			b2: ((1.0 - cos) / 2.0 / a0) as f32,
			a1: (-2.0 * cos / a0) as f32,
			a2: ((1.0 - alpha) / a0) as f32,
		},
	)
}
