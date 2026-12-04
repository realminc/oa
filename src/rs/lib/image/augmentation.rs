//! Deterministic on-device image augmentation composed from existing OA
//! operations.
//!
//! Mirrors `audio::augmentation`: every helper composes ordinary semantic
//! operations on the device, so an augmentation chain can be captured into
//! one execution plan like any other OA graph. Recipe decisions — the flip
//! coin, crop offsets, and rotation selection — are derived from `seed` on
//! the host so the pixel work stays a pure device-side composition that
//! replays the same decisions. Prepare a new training batch to draw fresh
//! geometry for a different epoch. Prepared graphs retain the sampled
//! geometry when replayed.

use crate::audio::NoiseDistribution;
use crate::core::augmentation::next_u64;
use crate::image::{self, BorderMode, Image, ImageLayout, InterpolationMode, NormalizationConfig};
use crate::{DType, Error, Matrix, Result, matrix};

mod pipeline;

pub use pipeline::{
	AugmentationPipeline, AugmentationSample, AugmentationTransform, SampledAugmentation,
};

/// Fixed-size image preprocessing shared by training and evaluation.
///
/// Uses OA's existing image operations, following the resize, normalization,
/// and training-only augmentation sequence in the TensorFlow walkthrough.
/// The C++ donor's FnImagePipeline.cpp leaves multi-stage augmentation open.
/// This Rust composition introduces no kernels or execution owner.
///
/// ```no_run
/// # fn prepare(images: &oa::Image, ids: &[u64], epoch: u64) -> oa::Result<()> {
/// use oa::image::{AugmentationConfig, NormalizationConfig};
///
/// let recipe = AugmentationConfig {
///     width: 180,
///     height: 180,
///     normalization: NormalizationConfig::default(),
///     horizontal_flip_probability: 0.5,
///     vertical_flip_probability: 0.0,
///     rotation_turns: 0.2,
/// };
/// let training = recipe.prepare_training(images, ids, 42, epoch)?;
/// let evaluation = recipe.prepare_evaluation(images)?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AugmentationConfig {
	pub width: u32,
	pub height: u32,
	pub normalization: NormalizationConfig,
	pub horizontal_flip_probability: f32,
	pub vertical_flip_probability: f32,
	/// Maximum absolute rotation as a fraction of a full turn, in [0, 0.5].
	pub rotation_turns: f32,
}

impl AugmentationConfig {
	/// Resize and normalize a device image batch for validation or inference.
	///
	/// Accepts FP32 NCHW or CHW images with up to three channels. Preserves input
	/// format, layout and row order. No random transform is applied.
	pub fn prepare_evaluation(&self, input: &Image) -> Result<Image> {
		self.validate(input)?;
		input.resize_normalize(self.width, self.height, self.normalization)
	}

	/// Resize, independently augment, and normalize a device image batch.
	///
	/// Supply one stable dataset ID per image, in input order. For fixed
	/// configuration and input pixels, a sample's geometry depends only on its
	/// ID, the epoch, and the seed. Reordering or rebatching does not change it.
	/// Duplicate IDs intentionally share the same augmentation. Keep labels in
	/// input order. Spatial labels such as masks and boxes need a separate
	/// transform and are outside this image-only preprocessing contract.
	///
	/// Returns an error before recording on invalid config, input metadata, or
	/// an ID count mismatch. Pixel transforms execute on the device.
	pub fn prepare_training(
		&self,
		input: &Image,
		sample_ids: &[u64],
		seed: u64,
		epoch: u64,
	) -> Result<Image> {
		self.validate(input)?;
		if sample_ids.len() != input.batch_size() {
			return Err(Error::invalid_argument(
				"image augmentation requires one sample ID per image",
			));
		}
		if self.horizontal_flip_probability == 0.
			&& self.vertical_flip_probability == 0.
			&& self.rotation_turns == 0.
		{
			return input.resize_normalize(self.width, self.height, self.normalization);
		}

		let resized = input.resize(self.width, self.height, InterpolationMode::Bilinear)?;
		let mut seed_state = seed;
		let mut epoch_state = next_u64(&mut seed_state) ^ epoch;
		let epoch_key = next_u64(&mut epoch_state);
		if let [id] = sample_ids {
			return self
				.augment(&resized, epoch_key ^ id)?
				.normalize(self.normalization);
		}

		let mut rows = Vec::with_capacity(sample_ids.len());
		for (index, id) in sample_ids.iter().enumerate() {
			let row = matrix::slice(resized.as_matrix(), 0, index as i64, index as i64 + 1)?;
			let row = Image::new(row, ImageLayout::Nchw, input.format())?;
			rows.push(self.augment(&row, epoch_key ^ id)?.into_matrix());
		}
		let batch = Image::new(matrix::concat(&rows, 0)?, ImageLayout::Nchw, input.format())?;
		batch.normalize(self.normalization)
	}

	fn validate(&self, input: &Image) -> Result<()> {
		if input.dtype() != DType::F32
			|| !matches!(input.layout(), ImageLayout::Nchw | ImageLayout::Chw)
			|| input.channels() > 3
			|| input.batch_size() == 0
			|| input.width() == 0
			|| input.height() == 0
		{
			return Err(Error::invalid_argument(
				"image augmentation requires nonempty FP32 NCHW or CHW images with up to three channels",
			));
		}
		if self.width == 0 || self.height == 0 {
			return Err(Error::invalid_argument(
				"image augmentation output dimensions must be nonzero",
			));
		}
		let elements = input
			.batch_size()
			.checked_mul(input.channels())
			.and_then(|count| count.checked_mul(self.width as usize))
			.and_then(|count| count.checked_mul(self.height as usize));
		if !elements.is_some_and(|count| u32::try_from(count).is_ok()) {
			return Err(Error::out_of_range(
				"image augmentation output exceeds the device element index range",
			));
		}
		if !probability(self.horizontal_flip_probability)
			|| !probability(self.vertical_flip_probability)
			|| !(0.0..=0.5).contains(&self.rotation_turns)
		{
			return Err(Error::invalid_argument(
				"image augmentation requires probabilities in [0, 1] and rotation turns in [0, 0.5]",
			));
		}
		for channel in 0..input.channels() {
			let mean = self.normalization.mean[channel];
			let std = self.normalization.std[channel];
			if !mean.is_finite() || !(std.is_finite() && std > 0.0) {
				return Err(Error::invalid_argument(
					"image augmentation requires finite means and positive finite standard deviations",
				));
			}
		}
		Ok(())
	}

	fn augment(&self, input: &Image, seed: u64) -> Result<Image> {
		let flipped = random_flip(
			input,
			self.horizontal_flip_probability,
			self.vertical_flip_probability,
			seed,
		)?;
		if self.rotation_turns == 0. {
			return Ok(flipped);
		}
		let mut state = seed;
		// Reserve separate draws for the two flip decisions.
		next_u64(&mut state);
		next_u64(&mut state);
		let angle = (2. * next_f32(&mut state) - 1.) * self.rotation_turns * std::f32::consts::TAU;
		let (sin, cos) = angle.sin_cos();
		rotate_canvas(
			&flipped,
			[self.width, self.height],
			sin,
			cos,
			BorderMode::Reflect,
			InterpolationMode::Bilinear,
			0.,
		)
	}
}

fn rotate_canvas(
	input: &Image,
	[width, height]: [u32; 2],
	sin: f32,
	cos: f32,
	border: BorderMode,
	interpolation: InterpolationMode,
	fill: f32,
) -> Result<Image> {
	let transform = Matrix::new_from_slice_on_same_runtime(
		input.as_matrix(),
		[2, 3],
		&rotation_coefficients([width, height], sin, cos),
	)?;
	input.warp_affine(&transform, width, height, interpolation, border, fill)
}

fn rotation_coefficients([width, height]: [u32; 2], sin: f32, cos: f32) -> [f32; 6] {
	let cx = (width - 1) as f32 * 0.5;
	let cy = (height - 1) as f32 * 0.5;
	[
		cos,
		sin,
		cx - cos * cx - sin * cy,
		-sin,
		cos,
		cy + sin * cx - cos * cy,
	]
}

/// Generate deterministic Philox noise matching `input`'s shape and layout.
///
/// The same `(seed, distribution, amplitude)` triple always produces the same
/// noise tensor. The result carries `input`'s layout and format so it can be
/// mixed back into the image or an augmentation chain.
///
/// # Errors
///
/// Returns an error when `amplitude` is negative or non-finite, or noise
/// generation/allocation fails.
pub fn noise_like(
	input: &Image,
	distribution: NoiseDistribution,
	amplitude: f32,
	seed: u64,
) -> Result<Image> {
	if !(amplitude.is_finite() && amplitude >= 0.0) {
		return Err(Error::invalid_argument(
			"image::noise_like amplitude must be finite and nonnegative",
		));
	}
	let noise = match distribution {
		NoiseDistribution::Uniform => {
			matrix::philox_uniform(input.as_matrix(), -amplitude, amplitude, seed)?
		}
		NoiseDistribution::Gaussian => matrix::philox_normal(input.as_matrix(), 0.0, amplitude, seed)?,
	};
	Image::new(noise, input.layout(), input.format())
}

/// Randomly mirror `input` horizontally and/or vertically.
///
/// `p_horizontal` and `p_vertical` are independent probabilities in `[0, 1]`.
/// Both coin draws are derived from `seed`, so the same recipe flips the same
/// way on every run.
///
/// # Errors
///
/// Returns an error when either probability is outside `[0, 1]` or
/// non-finite, or the flip fails.
pub fn random_flip(input: &Image, p_horizontal: f32, p_vertical: f32, seed: u64) -> Result<Image> {
	if !probability(p_horizontal) || !probability(p_vertical) {
		return Err(Error::invalid_argument(
			"image::random_flip probabilities must be finite and within [0, 1]",
		));
	}
	let mut state = seed;
	let horizontal = next_f32(&mut state) < p_horizontal;
	let vertical = next_f32(&mut state) < p_vertical;
	if !horizontal && !vertical {
		return Ok(input.clone());
	}
	image::flip(input, horizontal, vertical)
}

/// Crop a `width`×`height` window at a seed-derived uniform offset.
///
/// The offset is drawn uniformly over the valid top-left range from `seed`,
/// keeping the crop itself a single recorded device operation.
///
/// # Errors
///
/// Returns an error when the window is zero-sized or exceeds `input`, or the
/// crop fails.
pub fn random_crop(input: &Image, width: u32, height: u32, seed: u64) -> Result<Image> {
	if width == 0 || height == 0 {
		return Err(Error::invalid_argument(
			"image::random_crop window must be nonzero",
		));
	}
	let (input_width, input_height) = (input.width(), input.height());
	if width as usize > input_width || height as usize > input_height {
		return Err(Error::invalid_argument(
			"image::random_crop window exceeds the input extent",
		));
	}
	let max_x = u32::try_from(input_width - width as usize)
		.map_err(|_| Error::out_of_range("image::random_crop x offset exceeds u32"))?;
	let max_y = u32::try_from(input_height - height as usize)
		.map_err(|_| Error::out_of_range("image::random_crop y offset exceeds u32"))?;
	let mut state = seed;
	let x = next_bounded(&mut state, u64::from(max_x) + 1) as u32;
	let y = next_bounded(&mut state, u64::from(max_y) + 1) as u32;
	image::crop(input, x, y, width, height)
}

/// Rotate `input` by a seed-derived quarter-turn: 0°, 90°, 180°, or 270°.
///
/// # Errors
///
/// Returns the rotation error when dispatch fails.
pub fn random_rotate(input: &Image, seed: u64) -> Result<Image> {
	let mut state = seed;
	let degrees = (next_bounded(&mut state, 4) * 90) as u32;
	image::rotate(input, degrees)
}

fn probability(value: f32) -> bool {
	value.is_finite() && (0.0..=1.0).contains(&value)
}

fn next_bounded(state: &mut u64, bound: u64) -> u64 {
	let threshold = bound.wrapping_neg() % bound;
	loop {
		let value = next_u64(state);
		if value >= threshold {
			return value % bound;
		}
	}
}

fn next_f32(state: &mut u64) -> f32 {
	(next_u64(state) >> 40) as f32 / (1 << 24) as f32
}
