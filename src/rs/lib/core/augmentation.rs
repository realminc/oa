//! Shared deterministic sample keys for image and audio preprocessing.

/// Key for the independent random stream of one training sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AugmentationSample {
	pub seed: u64,
	pub epoch: u64,
	pub id: u64,
}

/// Noise distribution used by audio and image augmentation helpers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NoiseDistribution {
	/// Uniform samples in `[-amplitude, amplitude]`.
	Uniform,
	/// Zero-mean Gaussian samples with `amplitude` standard deviation.
	#[default]
	Gaussian,
}

pub(crate) fn sample_state(key: AugmentationSample) -> u64 {
	let mut seed = key.seed;
	let mut epoch = next_u64(&mut seed) ^ key.epoch;
	next_u64(&mut epoch) ^ key.id
}

/// SplitMix64 recipe generator: host-side, deterministic, no device readback.
pub(crate) fn next_u64(state: &mut u64) -> u64 {
	*state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
	let mut z = *state;
	z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
	z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
	z ^ (z >> 31)
}
