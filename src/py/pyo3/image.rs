use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

use crate::{error::python_error, matrix::PythonMatrix, runtime::PythonRuntime};

#[path = "image/image.gen.rs"]
mod generated;

fn layout(token: &str) -> PyResult<oa::ImageLayout> {
	match token {
		"nchw" => Ok(oa::ImageLayout::Nchw),
		"nhwc" => Ok(oa::ImageLayout::Nhwc),
		"chw" => Ok(oa::ImageLayout::Chw),
		"hwc" => Ok(oa::ImageLayout::Hwc),
		"hw" => Ok(oa::ImageLayout::Hw),
		_ => Err(PyValueError::new_err(format!(
			"unknown image layout: {token}"
		))),
	}
}

fn layout_token(value: oa::ImageLayout) -> &'static str {
	match value {
		oa::ImageLayout::Nchw => "nchw",
		oa::ImageLayout::Nhwc => "nhwc",
		oa::ImageLayout::Chw => "chw",
		oa::ImageLayout::Hwc => "hwc",
		oa::ImageLayout::Hw => "hw",
	}
}

fn format(token: &str) -> PyResult<oa::ImageFormat> {
	match token {
		"gray" => Ok(oa::ImageFormat::Gray),
		"gray_alpha" => Ok(oa::ImageFormat::GrayAlpha),
		"rgb" => Ok(oa::ImageFormat::Rgb),
		"rgba" => Ok(oa::ImageFormat::Rgba),
		"bgr" => Ok(oa::ImageFormat::Bgr),
		"bgra" => Ok(oa::ImageFormat::Bgra),
		_ => Err(PyValueError::new_err(format!(
			"unknown image format: {token}"
		))),
	}
}

fn format_token(value: oa::ImageFormat) -> &'static str {
	match value {
		oa::ImageFormat::Gray => "gray",
		oa::ImageFormat::GrayAlpha => "gray_alpha",
		oa::ImageFormat::Rgb => "rgb",
		oa::ImageFormat::Rgba => "rgba",
		oa::ImageFormat::Bgr => "bgr",
		oa::ImageFormat::Bgra => "bgra",
	}
}

fn codec(token: &str) -> PyResult<oa::image::ImageCodec> {
	match token {
		"auto" => Ok(oa::image::ImageCodec::Auto),
		"jpeg" | "jpg" => Ok(oa::image::ImageCodec::Jpeg),
		"png" => Ok(oa::image::ImageCodec::Png),
		"webp" => Ok(oa::image::ImageCodec::Webp),
		"bmp" => Ok(oa::image::ImageCodec::Bmp),
		"tga" => Ok(oa::image::ImageCodec::Tga),
		"tif" | "tiff" => Ok(oa::image::ImageCodec::Tiff),
		_ => Err(PyValueError::new_err(format!(
			"unknown image codec: {token}"
		))),
	}
}

fn interpolation(token: &str) -> PyResult<oa::image::InterpolationMode> {
	match token {
		"nearest" => Ok(oa::image::InterpolationMode::Nearest),
		"bilinear" => Ok(oa::image::InterpolationMode::Bilinear),
		"area" => Ok(oa::image::InterpolationMode::Area),
		"cubic" => Ok(oa::image::InterpolationMode::Cubic),
		"lanczos" => Ok(oa::image::InterpolationMode::Lanczos),
		_ => Err(PyValueError::new_err(format!(
			"unknown interpolation mode: {token}"
		))),
	}
}

fn border(token: &str) -> PyResult<oa::image::BorderMode> {
	match token {
		"constant" => Ok(oa::image::BorderMode::Constant),
		"replicate" => Ok(oa::image::BorderMode::Replicate),
		"reflect" => Ok(oa::image::BorderMode::Reflect),
		"reflect_101" => Ok(oa::image::BorderMode::Reflect101),
		"wrap" => Ok(oa::image::BorderMode::Wrap),
		_ => Err(PyValueError::new_err(format!(
			"unknown border mode: {token}"
		))),
	}
}

fn histogram_comparison(token: &str) -> PyResult<oa::image::HistogramComparison> {
	match token {
		"correlation" => Ok(oa::image::HistogramComparison::Correlation),
		"chi_square" => Ok(oa::image::HistogramComparison::ChiSquare),
		"intersection" => Ok(oa::image::HistogramComparison::Intersection),
		"bhattacharyya" => Ok(oa::image::HistogramComparison::Bhattacharyya),
		_ => Err(PyValueError::new_err(format!(
			"unknown histogram comparison: {token}"
		))),
	}
}

fn corner_score(token: &str) -> PyResult<oa::image::CornerScore> {
	match token {
		"harris" => Ok(oa::image::CornerScore::Harris),
		"min_eigen" => Ok(oa::image::CornerScore::MinEigen),
		_ => Err(PyValueError::new_err(format!(
			"unknown corner score: {token}"
		))),
	}
}

fn auto_threshold(token: &str) -> PyResult<oa::image::AutoThreshold> {
	match token {
		"otsu" => Ok(oa::image::AutoThreshold::Otsu),
		"triangle" => Ok(oa::image::AutoThreshold::Triangle),
		_ => Err(PyValueError::new_err(format!(
			"unknown auto threshold: {token}"
		))),
	}
}

fn color_conversion(token: &str) -> PyResult<oa::image::ColorConversion> {
	match token {
		"rgb_to_gray" => Ok(oa::image::ColorConversion::RgbToGray),
		"bgr_to_gray" => Ok(oa::image::ColorConversion::BgrToGray),
		"gray_to_rgb" => Ok(oa::image::ColorConversion::GrayToRgb),
		"rgb_to_hsv" => Ok(oa::image::ColorConversion::RgbToHsv),
		"bgr_to_hsv" => Ok(oa::image::ColorConversion::BgrToHsv),
		"hsv_to_rgb" => Ok(oa::image::ColorConversion::HsvToRgb),
		"hsv_to_bgr" => Ok(oa::image::ColorConversion::HsvToBgr),
		"rgb_to_lab" => Ok(oa::image::ColorConversion::RgbToLab),
		"bgr_to_lab" => Ok(oa::image::ColorConversion::BgrToLab),
		"lab_to_rgb" => Ok(oa::image::ColorConversion::LabToRgb),
		"lab_to_bgr" => Ok(oa::image::ColorConversion::LabToBgr),
		"rgb_to_ycrcb" => Ok(oa::image::ColorConversion::RgbToYcrcb),
		"bgr_to_ycrcb" => Ok(oa::image::ColorConversion::BgrToYcrcb),
		"ycrcb_to_rgb" => Ok(oa::image::ColorConversion::YcrcbToRgb),
		"ycrcb_to_bgr" => Ok(oa::image::ColorConversion::YcrcbToBgr),
		_ => Err(PyValueError::new_err(format!(
			"unknown color conversion: {token}"
		))),
	}
}

fn polar_mode(token: &str) -> PyResult<oa::image::PolarMode> {
	match token {
		"linear" => Ok(oa::image::PolarMode::Linear),
		"semi_log" => Ok(oa::image::PolarMode::SemiLog),
		_ => Err(PyValueError::new_err(format!(
			"unknown polar mode: {token}"
		))),
	}
}

fn connectivity(token: &str) -> PyResult<oa::image::Connectivity> {
	match token {
		"four" => Ok(oa::image::Connectivity::Four),
		"eight" => Ok(oa::image::Connectivity::Eight),
		_ => Err(PyValueError::new_err(format!(
			"unknown connectivity: {token}"
		))),
	}
}

fn distance_type(token: &str) -> PyResult<oa::image::DistanceType> {
	match token {
		"l1" => Ok(oa::image::DistanceType::L1),
		"l2" => Ok(oa::image::DistanceType::L2),
		_ => Err(PyValueError::new_err(format!(
			"unknown distance type: {token}"
		))),
	}
}

fn match_template(token: &str) -> PyResult<oa::image::MatchTemplate> {
	match token {
		"sqdiff" => Ok(oa::image::MatchTemplate::Sqdiff),
		"sqdiff_normed" => Ok(oa::image::MatchTemplate::SqdiffNormed),
		"ccorr" => Ok(oa::image::MatchTemplate::Ccorr),
		"ccorr_normed" => Ok(oa::image::MatchTemplate::CcorrNormed),
		"ccoeff" => Ok(oa::image::MatchTemplate::Ccoeff),
		"ccoeff_normed" => Ok(oa::image::MatchTemplate::CcoeffNormed),
		_ => Err(PyValueError::new_err(format!(
			"unknown match template method: {token}"
		))),
	}
}

fn color_map(token: &str) -> PyResult<oa::image::ColorMap> {
	match token {
		"jet" => Ok(oa::image::ColorMap::Jet),
		"hot" => Ok(oa::image::ColorMap::Hot),
		"hsv" => Ok(oa::image::ColorMap::Hsv),
		"rainbow" => Ok(oa::image::ColorMap::Rainbow),
		_ => Err(PyValueError::new_err(format!("unknown colormap: {token}"))),
	}
}

#[pyclass(name = "Image", unsendable)]
pub(crate) struct PythonImage {
	pub(crate) inner: oa::Image,
}

impl PythonImage {
	pub(crate) fn wrap(inner: oa::Image) -> Self {
		Self { inner }
	}
}

#[pymethods]
impl PythonImage {
	#[staticmethod]
	fn new_from_matrix(
		matrix: &PythonMatrix,
		layout_name: &str,
		format_name: &str,
	) -> PyResult<Self> {
		oa::Image::new(
			matrix.inner.clone(),
			layout(layout_name)?,
			format(format_name)?,
		)
		.map(Self::wrap)
		.map_err(python_error)
	}

	#[getter]
	fn width(&self) -> usize {
		self.inner.width()
	}
	#[getter]
	fn height(&self) -> usize {
		self.inner.height()
	}
	#[getter]
	fn channels(&self) -> usize {
		self.inner.channels()
	}
	#[getter]
	fn batch_size(&self) -> usize {
		self.inner.batch_size()
	}
	#[getter]
	fn layout(&self) -> &'static str {
		layout_token(self.inner.layout())
	}
	#[getter]
	fn format(&self) -> &'static str {
		format_token(self.inner.format())
	}
	#[getter]
	fn dtype(&self) -> &'static str {
		self.inner.dtype().token()
	}

	fn as_matrix(&self) -> PythonMatrix {
		PythonMatrix::wrap(self.inner.as_matrix().clone())
	}

	fn __repr__(&self) -> String {
		format!(
			"Image(width={}, height={}, channels={}, layout='{}', format='{}', dtype='{}')",
			self.inner.width(),
			self.inner.height(),
			self.inner.channels(),
			layout_token(self.inner.layout()),
			format_token(self.inner.format()),
			self.inner.dtype().token(),
		)
	}
}

#[pyfunction]
fn image_decode_file(
	path: &str,
	format_name: &str,
	runtime: Option<&PythonRuntime>,
) -> PyResult<PythonImage> {
	let runtime = PythonRuntime::resolve(runtime)?;
	oa::image::decode_file_on(&runtime, path, format(format_name)?)
		.map(PythonImage::wrap)
		.map_err(python_error)
}

#[pyfunction]
fn image_decode_memory(
	encoded: Vec<u8>,
	format_name: &str,
	runtime: Option<&PythonRuntime>,
) -> PyResult<PythonImage> {
	let runtime = PythonRuntime::resolve(runtime)?;
	oa::image::decode_memory_on(&runtime, &encoded, format(format_name)?)
		.map(PythonImage::wrap)
		.map_err(python_error)
}

#[pyfunction]
#[pyo3(signature = (input, codec_name, quality=90))]
fn image_encode(
	py: Python<'_>,
	input: &PythonImage,
	codec_name: &str,
	quality: u32,
) -> PyResult<Py<PyBytes>> {
	let encoded =
		oa::image::encode(&input.inner, codec(codec_name)?, quality).map_err(python_error)?;
	Ok(PyBytes::new(py, &encoded).unbind())
}

#[pyfunction]
#[pyo3(signature = (path, input, quality=90))]
fn image_save_file(path: &str, input: &PythonImage, quality: u32) -> PyResult<()> {
	oa::image::save_file(path, &input.inner, quality).map_err(python_error)
}

#[pyfunction]
#[pyo3(signature = (path, rgba, width, height, quality=90))]
fn image_save_rgba_file(
	path: &str,
	rgba: Vec<u8>,
	width: u32,
	height: u32,
	quality: u32,
) -> PyResult<()> {
	oa::image::save_rgba_file(&rgba, width, height, path, quality).map_err(python_error)
}

#[pyfunction]
fn image_can_decode(codec_name: &str) -> PyResult<bool> {
	Ok(oa::image::can_decode(codec(codec_name)?))
}

fn noise_distribution(token: &str) -> PyResult<oa::audio::NoiseDistribution> {
	match token {
		"uniform" => Ok(oa::audio::NoiseDistribution::Uniform),
		"gaussian" => Ok(oa::audio::NoiseDistribution::Gaussian),
		_ => Err(python_error(oa::Error::invalid_argument(format!(
			"unknown noise distribution: {token}"
		)))),
	}
}

#[pyfunction]
fn image_noise_like(
	input: &PythonImage,
	distribution: &str,
	amplitude: f32,
	seed: u64,
) -> PyResult<PythonImage> {
	oa::image::noise_like(
		&input.inner,
		noise_distribution(distribution)?,
		amplitude,
		seed,
	)
	.map(PythonImage::wrap)
	.map_err(python_error)
}

#[pyfunction]
fn image_random_flip(
	input: &PythonImage,
	p_horizontal: f32,
	p_vertical: f32,
	seed: u64,
) -> PyResult<PythonImage> {
	oa::image::random_flip(&input.inner, p_horizontal, p_vertical, seed)
		.map(PythonImage::wrap)
		.map_err(python_error)
}

#[pyfunction]
fn image_random_crop(
	input: &PythonImage,
	width: u32,
	height: u32,
	seed: u64,
) -> PyResult<PythonImage> {
	oa::image::random_crop(&input.inner, width, height, seed)
		.map(PythonImage::wrap)
		.map_err(python_error)
}

#[pyfunction]
fn image_random_rotate(input: &PythonImage, seed: u64) -> PyResult<PythonImage> {
	oa::image::random_rotate(&input.inner, seed)
		.map(PythonImage::wrap)
		.map_err(python_error)
}

#[pyfunction]
fn image_can_encode(codec_name: &str) -> PyResult<bool> {
	Ok(oa::image::can_encode(codec(codec_name)?))
}

#[pyclass(name = "AugmentationTransform", frozen)]
struct PythonAugmentationTransform {
	inner: oa::image::AugmentationTransform,
}

#[pymethods]
impl PythonAugmentationTransform {
	#[staticmethod]
	#[pyo3(signature = (width, height, interpolation_name = "bilinear"))]
	fn resize(width: u32, height: u32, interpolation_name: &str) -> PyResult<Self> {
		Ok(Self {
			inner: oa::image::AugmentationTransform::Resize {
				width,
				height,
				interpolation: interpolation(interpolation_name)?,
			},
		})
	}

	#[staticmethod]
	fn normalize(mean: [f32; 3], std: [f32; 3]) -> Self {
		Self {
			inner: oa::image::AugmentationTransform::Normalize(oa::image::NormalizationConfig {
				mean,
				std,
			}),
		}
	}

	#[staticmethod]
	fn random_flip(horizontal: f32, vertical: f32) -> Self {
		Self {
			inner: oa::image::AugmentationTransform::RandomFlip {
				horizontal,
				vertical,
			},
		}
	}

	#[staticmethod]
	fn random_crop(width: u32, height: u32) -> Self {
		Self {
			inner: oa::image::AugmentationTransform::RandomCrop { width, height },
		}
	}

	#[staticmethod]
	fn random_rotation(turns: f32) -> Self {
		Self {
			inner: oa::image::AugmentationTransform::RandomRotation { turns },
		}
	}
}

#[pyclass(name = "AugmentationPipeline")]
struct PythonAugmentationPipeline {
	inner: oa::image::AugmentationPipeline,
}

#[pymethods]
impl PythonAugmentationPipeline {
	#[new]
	fn new(transforms: Vec<PyRef<'_, PythonAugmentationTransform>>) -> PyResult<Self> {
		let stages = transforms
			.iter()
			.map(|stage| stage.inner)
			.collect::<Vec<_>>();
		let inner = oa::image::AugmentationPipeline::new(stages).map_err(python_error)?;
		Ok(Self { inner })
	}

	#[pyo3(signature = (input, *, keys = None))]
	fn __call__(
		&self,
		input: &PythonImage,
		keys: Option<Vec<(u64, u64, u64)>>,
	) -> PyResult<PythonImage> {
		let keys = keys.map(|keys| {
			keys
				.into_iter()
				.map(|(seed, epoch, id)| oa::image::AugmentationSample { seed, epoch, id })
				.collect::<Vec<_>>()
		});
		self
			.inner
			.prepare_batch(&input.inner, keys.as_deref())
			.map(PythonImage::wrap)
			.map_err(python_error)
	}
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<PythonImage>()?;
	module.add_class::<PythonAugmentationTransform>()?;
	module.add_class::<PythonAugmentationPipeline>()?;
	macro_rules! add_functions {
		($($function:ident),+ $(,)?) => { $(module.add_function(wrap_pyfunction!($function, module)?)?;)+ };
	}
	generated::register(module)?;
	add_functions!(
		// augmentation
		image_noise_like,
		image_random_crop,
		image_random_flip,
		image_random_rotate,
		// codec
		image_decode_file,
		image_decode_memory,
		image_encode,
		image_save_file,
		image_save_rgba_file,
		image_can_decode,
		image_can_encode,
		// transform helpers
		image_rotation_matrix_2d,
		image_invert_affine,
		image_perspective_transform,
		image_estimate_affine_2d,
	);
	Ok(())
}

#[pyfunction]
fn image_rotation_matrix_2d(
	center_x: f32,
	center_y: f32,
	angle: f32,
	scale: f32,
) -> PyResult<PythonMatrix> {
	oa::image::rotation_matrix_2d(center_x, center_y, angle, scale)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
fn image_invert_affine(matrix: &PythonMatrix) -> PyResult<PythonMatrix> {
	oa::image::invert_affine(&matrix.inner)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
fn image_perspective_transform(
	source: &PythonMatrix,
	destination: &PythonMatrix,
) -> PyResult<PythonMatrix> {
	oa::image::perspective_transform(&source.inner, &destination.inner)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}

#[pyfunction]
fn image_estimate_affine_2d(
	source: &PythonMatrix,
	destination: &PythonMatrix,
) -> PyResult<PythonMatrix> {
	oa::image::estimate_affine_2d(&source.inner, &destination.inner)
		.map(PythonMatrix::wrap)
		.map_err(python_error)
}
