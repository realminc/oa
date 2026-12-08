//! Ordered, sampled preprocessing over the existing OA image operators.

use super::{next_bounded, next_f32, probability, rotate_canvas, rotation_coefficients};
pub use crate::core::augmentation::AugmentationSample;
use crate::core::augmentation::sample_state;
use crate::image::{BorderMode, Image, ImageLayout, InterpolationMode, NormalizationConfig};
#[cfg(feature = "vision")]
use crate::vision::Detection;
use crate::{DType, Error, Matrix, Result};

/// One stage of a preprocessing pipeline, executed in declaration order.
///
/// The C++ FnImagePipeline donor leaves multi-stage augmentation open.
/// These stages compose the existing OA resize, normalize, flip, crop,
/// and affine warp operators.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AugmentationTransform {
	Resize {
		width: u32,
		height: u32,
		interpolation: InterpolationMode,
	},
	Normalize(NormalizationConfig),
	RandomFlip {
		horizontal: f32,
		vertical: f32,
	},
	/// Choose a bounded crop in training, and a centered crop in evaluation.
	RandomCrop {
		width: u32,
		height: u32,
	},
	/// Rotate around the canvas center by up to this fraction of a turn in
	/// either direction. Training fills newly exposed pixels with zero.
	RandomRotation {
		turns: f32,
	},
}

/// Checked, ordered stages for image preprocessing.
#[derive(Clone, Debug)]
pub struct AugmentationPipeline {
	transforms: Vec<AugmentationTransform>,
}

#[derive(Clone, Copy, Debug)]
enum Stage {
	Resize([u32; 2], InterpolationMode),
	Normalize(NormalizationConfig),
	Flip([u32; 2], bool, bool),
	Crop([u32; 2], [u32; 2]),
	Rotate([u32; 2], f32, f32),
}

/// Fixed choices for one input geometry, reusable across images and labels.
#[derive(Clone, Debug)]
pub struct SampledAugmentation {
	input: [u32; 2],
	output: [u32; 2],
	stages: Vec<Stage>,
}

impl AugmentationPipeline {
	/// Validate every transform before accepting the pipeline.
	pub fn new(transforms: impl Into<Vec<AugmentationTransform>>) -> Result<Self> {
		use AugmentationTransform::*;
		let transforms = transforms.into();
		for transform in &transforms {
			let valid = match *transform {
				Resize { width, height, .. } | RandomCrop { width, height } => width > 0 && height > 0,
				Normalize(config) => {
					config.mean.iter().all(|v| v.is_finite())
						&& config.std.iter().all(|v| v.is_finite() && *v > 0.)
				}
				RandomFlip {
					horizontal,
					vertical,
				} => probability(horizontal) && probability(vertical),
				RandomRotation { turns } => (0.0..=0.5).contains(&turns),
			};
			if !valid {
				return Err(Error::invalid_argument(format!(
					"invalid augmentation transform {transform:?}"
				)));
			}
		}
		Ok(Self { transforms })
	}

	/// Apply independently sampled transforms to a dense, ordered image batch.
	///
	/// Training keys travel in row order, one per image. Passing None applies
	/// one deterministic evaluation recipe to the entire batch. Training
	/// uploads only six affine coefficients per image per geometric stage.
	/// The image batch stays device-resident throughout preprocessing.
	pub fn prepare_batch(
		&self,
		input: &Image,
		training: Option<&[AugmentationSample]>,
	) -> Result<Image> {
		let width = u32::try_from(input.width())
			.map_err(|_| Error::out_of_range("augmentation input width exceeds u32"))?;
		let height = u32::try_from(input.height())
			.map_err(|_| Error::out_of_range("augmentation input height exceeds u32"))?;
		let Some(keys) = training else {
			return self.sample(width, height, None)?.apply_pixels(input, None);
		};
		let batch = input.batch_size();
		if keys.len() != batch || batch == 0 {
			return Err(Error::invalid_argument(
				"augmentation requires one training key per image",
			));
		}
		self
			.sample(width, height, None)?
			.validate_pixels(input, false)?;
		let mut states: Vec<_> = keys
			.iter()
			.copied()
			.map(|key| Some(sample_state(key)))
			.collect();
		let mut image = input.clone();
		let mut extent = [width, height];
		for &transform in &self.transforms {
			use AugmentationTransform::*;
			let next = output_extent(transform, extent);
			image = match transform {
				Resize { interpolation, .. } => image.resize(next[0], next[1], interpolation)?,
				Normalize(config) => image.normalize(config)?,
				_ => {
					let mut coefficients = Vec::with_capacity(batch * 6);
					let mut needs_warp = false;
					for state in &mut states {
						let (matrix, changed) = affine_for_stage(sample_stage(transform, extent, state)?);
						coefficients.extend_from_slice(&matrix);
						needs_warp |= changed;
					}
					if needs_warp {
						let matrices = Matrix::new_from_slice_on_same_runtime(
							image.as_matrix(),
							[batch, 2, 3],
							&coefficients,
						)?;
						let interpolation = if matches!(transform, RandomRotation { .. }) {
							InterpolationMode::Bilinear
						} else {
							InterpolationMode::Nearest
						};
						image.warp_affine(
							&matrices,
							next[0],
							next[1],
							interpolation,
							BorderMode::Constant,
							0.,
						)?
					} else {
						image
					}
				}
			};
			extent = next;
		}
		Ok(image)
	}

	/// Sample training geometry or pass None for deterministic evaluation.
	/// Flip and rotation are bypassed during evaluation. No device is needed.
	pub fn sample(
		&self,
		width: u32,
		height: u32,
		training: Option<AugmentationSample>,
	) -> Result<SampledAugmentation> {
		if width == 0 || height == 0 {
			return Err(Error::invalid_argument(
				"augmentation input dimensions must be nonzero",
			));
		}
		let mut state = training.map(sample_state);
		let mut extent = [width, height];
		let mut stages = Vec::with_capacity(self.transforms.len());
		for &transform in &self.transforms {
			stages.extend(sample_stage(transform, extent, &mut state)?);
			extent = output_extent(transform, extent);
		}
		Ok(SampledAugmentation {
			input: [width, height],
			output: extent,
			stages,
		})
	}
}

fn output_extent(transform: AugmentationTransform, input: [u32; 2]) -> [u32; 2] {
	match transform {
		AugmentationTransform::Resize { width, height, .. }
		| AugmentationTransform::RandomCrop { width, height } => [width, height],
		_ => input,
	}
}

fn sample_stage(
	transform: AugmentationTransform,
	extent: [u32; 2],
	state: &mut Option<u64>,
) -> Result<Option<Stage>> {
	use AugmentationTransform::*;
	Ok(match transform {
		Resize {
			width,
			height,
			interpolation,
		} => Some(Stage::Resize([width, height], interpolation)),
		Normalize(config) => Some(Stage::Normalize(config)),
		RandomFlip {
			horizontal,
			vertical,
		} => state.as_mut().and_then(|state| {
			let horizontal = next_f32(state) < horizontal;
			let vertical = next_f32(state) < vertical;
			(horizontal || vertical).then_some(Stage::Flip(extent, horizontal, vertical))
		}),
		RandomCrop { width, height } => {
			let (Some(x), Some(y)) = (extent[0].checked_sub(width), extent[1].checked_sub(height)) else {
				return Err(Error::invalid_argument(
					"augmentation crop exceeds its stage input",
				));
			};
			let offset = match state.as_mut() {
				Some(state) => [
					next_bounded(state, u64::from(x) + 1) as u32,
					next_bounded(state, u64::from(y) + 1) as u32,
				],
				None => [x / 2, y / 2],
			};
			Some(Stage::Crop(offset, [width, height]))
		}
		RandomRotation { turns } => state.as_mut().and_then(|state| {
			let angle = (2. * next_f32(state) - 1.) * turns * std::f32::consts::TAU;
			(angle != 0.).then(|| {
				let (sin, cos) = angle.sin_cos();
				Stage::Rotate(extent, sin, cos)
			})
		}),
	})
}

fn affine_for_stage(stage: Option<Stage>) -> ([f32; 6], bool) {
	let matrix = match stage {
		Some(Stage::Flip([width, height], horizontal, vertical)) => {
			let (sx, tx) = if horizontal {
				(-1., (width - 1) as f32)
			} else {
				(1., 0.)
			};
			let (sy, ty) = if vertical {
				(-1., (height - 1) as f32)
			} else {
				(1., 0.)
			};
			[sx, 0., tx, 0., sy, ty]
		}
		Some(Stage::Crop([x, y], _)) => [1., 0., x as f32, 0., 1., y as f32],
		Some(Stage::Rotate(extent, sin, cos)) => rotation_coefficients(extent, sin, cos),
		None => return ([1., 0., 0., 0., 1., 0.], false),
		_ => unreachable!("only geometric stages use batched affine matrices"),
	};
	(matrix, true)
}

impl SampledAugmentation {
	/// Output width and height in pixels.
	pub const fn output_extent(&self) -> [u32; 2] {
		self.output
	}

	/// Apply the sampled stages to one FP32 CHW or one-row NCHW image.
	pub fn apply_image(&self, input: &Image) -> Result<Image> {
		if input.batch_size() != 1 {
			return Err(Error::invalid_argument(
				"expected one image for sampled augmentation",
			));
		}
		self.apply_pixels(input, None)
	}

	/// Apply only the sampled geometry to a one-channel FP32 label mask.
	///
	/// Nearest sampling preserves class IDs. Rotation fills exposed pixels
	/// with the supplied finite label, such as a background or ignore ID.
	pub fn apply_mask(&self, input: &Image, fill: f32) -> Result<Image> {
		if input.channels() != 1 || input.batch_size() != 1 || !fill.is_finite() {
			return Err(Error::invalid_argument(
				"augmentation expects one mask channel and a finite fill",
			));
		}
		self.apply_pixels(input, Some(fill))
	}

	fn apply_pixels(&self, input: &Image, mask_fill: Option<f32>) -> Result<Image> {
		self.validate_pixels(input, mask_fill.is_some())?;
		let mut image = input.clone();
		for stage in &self.stages {
			image = match *stage {
				Stage::Resize(extent, interpolation) => {
					resize(&image, extent, interpolation, mask_fill.is_some())?
				}
				Stage::Normalize(config) if mask_fill.is_none() => image.normalize(config)?,
				Stage::Normalize(_) => continue,
				Stage::Flip(_, horizontal, vertical) => image.flip(horizontal, vertical)?,
				Stage::Crop([x, y], [width, height]) => image.crop(x, y, width, height)?,
				Stage::Rotate(extent, sin, cos) => {
					let interpolation =
						mask_fill.map_or(InterpolationMode::Bilinear, |_| InterpolationMode::Nearest);
					rotate_canvas(
						&image,
						extent,
						sin,
						cos,
						BorderMode::Constant,
						interpolation,
						mask_fill.unwrap_or(0.),
					)?
				}
			};
		}
		Ok(image)
	}

	fn validate_pixels(&self, input: &Image, mask: bool) -> Result<()> {
		if input.dtype() != DType::F32
			|| !matches!(input.layout(), ImageLayout::Chw | ImageLayout::Nchw)
			|| input.batch_size() == 0
			|| [input.width(), input.height()] != self.input.map(|size| size as usize)
		{
			return Err(Error::invalid_argument(
				"sampled augmentation requires matching FP32 CHW or NCHW images",
			));
		}
		if !mask
			&& input.channels() > 3
			&& self
				.stages
				.iter()
				.any(|stage| matches!(stage, Stage::Normalize(_)))
		{
			return Err(Error::invalid_argument(
				"augmentation normalization supports up to three channels",
			));
		}
		if self.stages.iter().any(|stage| match *stage {
			Stage::Resize([width, height], _) => {
				u64::from(width) * u64::from(height)
					> u64::from(u32::MAX) / input.channels() as u64 / input.batch_size() as u64
			}
			_ => false,
		}) {
			return Err(Error::out_of_range(
				"augmentation resize exceeds the device element index range",
			));
		}
		Ok(())
	}

	/// Apply the sampled geometry to normalized center-format detection boxes.
	///
	/// Fully clipped boxes are removed. A retained box encloses the visible
	/// polygon, and keeps its metadata and relative input order. Boxes must be
	/// finite, have positive area and start inside the source image, with
	/// tolerance for rounding at the normalized edges. No device readback is
	/// needed because the labels and transform choices are host data.
	#[cfg(feature = "vision")]
	pub fn apply_boxes(&self, boxes: &[Detection]) -> Result<Vec<Detection>> {
		let mut output = Vec::with_capacity(boxes.len());
		let [input_width, input_height] = self.input.map(f64::from);
		let [output_width, output_height] = self.output.map(f64::from);
		for &detection in boxes {
			let x = f64::from(detection.center_x);
			let y = f64::from(detection.center_y);
			let half_w = f64::from(detection.width) * 0.5;
			let half_h = f64::from(detection.height) * 0.5;
			let low = [x - half_w, y - half_h];
			let high = [x + half_w, y + half_h];
			let tolerance = f64::from(f32::EPSILON) * 2.;
			if !(half_w > 0. && half_h > 0.)
				|| low.into_iter().any(|v| !v.is_finite() || v < -tolerance)
				|| high
					.into_iter()
					.any(|v| !v.is_finite() || v > 1. + tolerance)
			{
				return Err(Error::invalid_argument(
					"augmentation expects finite positive boxes inside the source image",
				));
			}
			let [x0, y0] = low.map(|v| v.clamp(0., 1.));
			let [x1, y1] = high.map(|v| v.clamp(0., 1.));
			let mut polygon = vec![
				[x0 * input_width, y0 * input_height],
				[x1 * input_width, y0 * input_height],
				[x1 * input_width, y1 * input_height],
				[x0 * input_width, y1 * input_height],
			];
			let mut extent = self.input;
			for &stage in &self.stages {
				transform_polygon(&mut polygon, &mut extent, stage);
				if polygon.is_empty() {
					break;
				}
			}
			if let Some([x0, y0, x1, y1]) = polygon_bounds(&polygon) {
				output.push(Detection {
					center_x: ((x0 + x1) / (2. * output_width)) as f32,
					center_y: ((y0 + y1) / (2. * output_height)) as f32,
					width: ((x1 - x0) / output_width) as f32,
					height: ((y1 - y0) / output_height) as f32,
					..detection
				});
			}
		}
		Ok(output)
	}
}

// OA nearest resize uses floor coordinates. For the other resize modes,
// nearest mask sampling must follow the image's half-pixel-center geometry.
fn resize(
	image: &Image,
	[width, height]: [u32; 2],
	interpolation: InterpolationMode,
	mask: bool,
) -> Result<Image> {
	if !mask || interpolation == InterpolationMode::Nearest {
		return image.resize(width, height, interpolation);
	}
	let sx = image.width() as f32 / width as f32;
	let sy = image.height() as f32 / height as f32;
	let transform = Matrix::new_from_slice_on_same_runtime(
		image.as_matrix(),
		[2, 3],
		&[sx, 0., (sx - 1.) * 0.5, 0., sy, (sy - 1.) * 0.5],
	)?;
	image.warp_affine(
		&transform,
		width,
		height,
		InterpolationMode::Nearest,
		BorderMode::Replicate,
		0.,
	)
}

#[cfg(feature = "vision")]
fn transform_polygon(polygon: &mut Vec<[f64; 2]>, extent: &mut [u32; 2], stage: Stage) {
	match stage {
		Stage::Resize(next, _) => {
			for point in polygon {
				for axis in 0..2 {
					point[axis] *= f64::from(next[axis]) / f64::from(extent[axis]);
				}
			}
			*extent = next;
		}
		Stage::Normalize(_) => {}
		Stage::Flip([width, height], horizontal, vertical) => {
			for [x, y] in polygon {
				if horizontal {
					*x = f64::from(width) - *x;
				}
				if vertical {
					*y = f64::from(height) - *y;
				}
			}
		}
		Stage::Crop([left, top], next) => {
			for [x, y] in polygon.iter_mut() {
				*x -= f64::from(left);
				*y -= f64::from(top);
			}
			*extent = next;
			clip_canvas(polygon, next);
		}
		Stage::Rotate([width, height], sin, cos) => {
			let cx = f64::from(width) * 0.5;
			let cy = f64::from(height) * 0.5;
			let (sin, cos) = (f64::from(sin), f64::from(cos));
			let norm = sin * sin + cos * cos;
			for point in polygon.iter_mut() {
				let x = point[0] - cx;
				let y = point[1] - cy;
				*point = [
					cx + (cos * x - sin * y) / norm,
					cy + (sin * x + cos * y) / norm,
				];
			}
			clip_canvas(polygon, *extent);
		}
	}
}

// Clip the actual polygon at each canvas edge before deriving a final box.
#[cfg(feature = "vision")]
fn clip_canvas(polygon: &mut Vec<[f64; 2]>, extent: [u32; 2]) {
	for (axis, limit) in extent.into_iter().enumerate() {
		for (boundary, lower) in [(0., true), (f64::from(limit), false)] {
			let input = std::mem::take(polygon);
			let Some(mut previous) = input.last().copied() else {
				return;
			};
			let inside = |point: [f64; 2]| {
				if lower {
					point[axis] >= boundary
				} else {
					point[axis] <= boundary
				}
			};
			for point in input {
				if inside(previous) != inside(point) {
					let other = 1 - axis;
					let fraction = (boundary - previous[axis]) / (point[axis] - previous[axis]);
					let mut crossing = point;
					crossing[axis] = boundary;
					crossing[other] = previous[other] + fraction * (point[other] - previous[other]);
					polygon.push(crossing);
				}
				if inside(point) {
					polygon.push(point);
				}
				previous = point;
			}
		}
	}
}

#[cfg(feature = "vision")]
fn polygon_bounds(polygon: &[[f64; 2]]) -> Option<[f64; 4]> {
	let &[first_x, first_y] = polygon.first()?;
	let mut bounds = [first_x, first_y, first_x, first_y];
	let mut twice_area = 0.;
	let mut previous = *polygon.last()?;
	for &[x, y] in polygon {
		bounds = [
			bounds[0].min(x),
			bounds[1].min(y),
			bounds[2].max(x),
			bounds[3].max(y),
		];
		twice_area += (previous[0] - first_x) * (y - first_y) - (previous[1] - first_y) * (x - first_x);
		previous = [x, y];
	}
	(twice_area != 0. && bounds[2] > bounds[0] && bounds[3] > bounds[1]).then_some(bounds)
}
