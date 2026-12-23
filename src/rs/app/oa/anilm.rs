//! `oa anilm` — ANILM motion-tokenizer workload.
//!
//! Owns the ANILM network (temporal VQ-VAE tokenizer, autoregressive motion
//! prior, optional frozen CLIP text tower), the HumanML3D corpus intake, and
//! the `oa anilm train` / `oa anilm generate` subcommand bodies.

// `#[allow(dead_code)]`/`unused_imports` keep the ported ANILM library surface
// intact inside the `oa` binary; the editor pane consumes it in a later step.
#[allow(dead_code)]
pub mod corpus;

#[allow(dead_code)]
mod bundle;
#[allow(dead_code)]
mod clip;
mod generate;
#[allow(dead_code)]
mod model;
#[allow(dead_code)]
mod prior;
#[allow(dead_code)]
mod tokenizer;
mod train;

#[allow(dead_code)]
pub mod training;

#[allow(unused_imports)]
pub use clip::{ClipImportReport, ClipText, ClipTextConfig};
pub(crate) use generate::usdz::{
	CmpMotionFrames, build_cmp_clip_for_skeleton, build_cmp_skeleton_and_clip, recover_cmp_frames,
};
#[allow(unused_imports)]
pub use model::{Anilm, AnilmConfig};
pub use prior::{AnilmFfnType, AnilmGenerationOptions, AnilmPrior, AnilmPriorConfig};
#[allow(unused_imports)]
pub use tokenizer::{ClipTokenBatch, ClipTokenizer};

use std::rc::Rc;

use oa::ml::{
	Module, ModuleRegistry, NamedBuffer, matrix as ml_matrix,
	nn::{
		Conv1d, ConvTranspose1d, LayerNorm, ResidualVectorQuantizer, ResidualVqResult,
		VectorQuantizerConfig,
	},
};
use oa::{DType, Error, Matrix, Result, Runtime, matrix};

const NORMALIZATION_EPSILON: f32 = 1e-5;
const DEFAULT_INITIALIZER_SEED: u64 = 0xC0FFEE;

/// Architecture and quantization policy for the ANILM temporal VQ-VAE tokenizer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnilmTokenizerConfig {
	/// Motion feature width per input frame.
	pub input_dim: usize,
	/// Hidden Conv1d channel width.
	pub width: usize,
	/// Latent and codebook-vector width.
	pub code_dim: usize,
	/// Number of discrete codes in the single EMA codebook.
	pub num_codes: usize,
	/// Number of stride-two temporal downsampling stages.
	pub downsample_stages: usize,
	/// Number of dilated residual blocks per stage.
	pub depth: usize,
	/// Commitment-loss multiplier.
	pub commitment_beta: f32,
	/// Codebook exponential moving-average decay.
	pub ema_decay: f32,
	/// Positive EMA numerical floor.
	pub ema_epsilon: f32,
	/// Population threshold below which a code is revived.
	pub dead_threshold: f32,
}

impl Default for AnilmTokenizerConfig {
	fn default() -> Self {
		Self {
			input_dim: 263,
			width: 512,
			code_dim: 512,
			num_codes: 512,
			downsample_stages: 2,
			depth: 3,
			commitment_beta: 0.25,
			ema_decay: 0.99,
			ema_epsilon: 1e-5,
			dead_threshold: 2.0,
		}
	}
}

/// Temporal Conv1d VQ-VAE used by ANILM to map motion frames to discrete tokens.
///
/// The model accepts `[batch, frames, input_dim]`, downsamples time by
/// `2^downsample_stages`, performs one level of normalized EMA vector
/// quantization, and reconstructs the original rank-three shape.
pub struct AnilmTokenizer {
	config: AnilmTokenizerConfig,
	downsample_factor: usize,
	enc_in: Rc<Conv1d>,
	enc_down: Vec<Rc<Conv1d>>,
	enc_res: Vec<Rc<Conv1d>>,
	enc_out: Rc<Conv1d>,
	dec_in: Rc<Conv1d>,
	dec_res: Vec<Rc<Conv1d>>,
	dec_up: Vec<Rc<ConvTranspose1d>>,
	dec_mid: Rc<Conv1d>,
	dec_out: Rc<Conv1d>,
	enc_norms: Vec<Rc<LayerNorm>>,
	dec_norms: Vec<Rc<LayerNorm>>,
	latent_rms_weight: NamedBuffer,
	rvq: Rc<ResidualVectorQuantizer>,
	registry: ModuleRegistry,
}

impl AnilmTokenizer {
	#[allow(dead_code)]
	pub fn new(config: AnilmTokenizerConfig) -> Result<Self> {
		Self::new_on(&Runtime::current()?, config)
	}

	/// Construct the tokenizer with the donor's deterministic `0xC0FFEE`
	/// continuous Glorot stream.
	///
	/// # Errors
	///
	/// Returns an error for invalid geometry or quantizer policy, arithmetic
	/// overflow, failed allocation/upload, or module-registration failure.
	pub fn new_on(runtime: &Runtime, config: AnilmTokenizerConfig) -> Result<Self> {
		Self::new_with_seed_on(runtime, config, DEFAULT_INITIALIZER_SEED)
	}

	/// Construct the tokenizer with an explicit deterministic initializer seed.
	///
	/// Every convolution consumes one continuous donor-compatible LCG stream;
	/// changing the seed does not change parameter names or topology.
	///
	/// # Errors
	///
	/// Returns the same errors as [`Self::new`].
	pub fn new_with_seed(config: AnilmTokenizerConfig, seed: u64) -> Result<Self> {
		Self::new_with_seed_on(&Runtime::current()?, config, seed)
	}

	pub fn new_with_seed_on(
		runtime: &Runtime,
		config: AnilmTokenizerConfig,
		seed: u64,
	) -> Result<Self> {
		validate_config(config)?;
		let downsample_factor = 1_usize
			.checked_shl(
				u32::try_from(config.downsample_stages)
					.map_err(|_| Error::invalid_argument("ANILM downsample stage count exceeds u32"))?,
			)
			.ok_or_else(|| Error::invalid_argument("ANILM downsample factor overflows usize"))?;
		let mut rng = seed;
		let mut registry = ModuleRegistry::new();

		let enc_in = make_conv(
			runtime,
			config.input_dim,
			config.width,
			3,
			1,
			1,
			1,
			&mut rng,
		)?;
		registry.register_module("enc_in", enc_in.clone())?;

		let mut enc_down = Vec::with_capacity(config.downsample_stages);
		let mut enc_res = Vec::with_capacity(
			config
				.downsample_stages
				.checked_mul(config.depth)
				.and_then(|count| count.checked_mul(2))
				.ok_or_else(|| Error::invalid_argument("ANILM encoder depth overflows usize"))?,
		);
		for stage in 0..config.downsample_stages {
			let down = make_conv(runtime, config.width, config.width, 4, 2, 1, 1, &mut rng)?;
			registry.register_module(format!("enc_down{stage}"), down.clone())?;
			enc_down.push(down);
			for block in 0..config.depth {
				let first = make_conv(runtime, config.width, config.width, 3, 1, 3, 3, &mut rng)?;
				registry.register_module(format!("enc_res{stage}_{block}_a"), first.clone())?;
				enc_res.push(first);
				let second = make_conv(runtime, config.width, config.width, 1, 1, 0, 1, &mut rng)?;
				registry.register_module(format!("enc_res{stage}_{block}_b"), second.clone())?;
				enc_res.push(second);
			}
		}
		let enc_out = make_conv(runtime, config.width, config.code_dim, 3, 1, 1, 1, &mut rng)?;
		registry.register_module("enc_out", enc_out.clone())?;

		let vq_config = VectorQuantizerConfig {
			num_codes: config.num_codes,
			code_dim: config.code_dim,
			commitment_beta: config.commitment_beta,
			ema_decay: config.ema_decay,
			ema_epsilon: config.ema_epsilon,
			dead_threshold: config.dead_threshold,
			normalize_codes: true,
		};
		let rvq = Rc::new(ResidualVectorQuantizer::new_with_seed_on(
			runtime, vq_config, 1, rng,
		)?);
		registry.register_module("rvq", rvq.clone())?;

		let dec_in = make_conv(runtime, config.code_dim, config.width, 3, 1, 1, 1, &mut rng)?;
		registry.register_module("dec_in", dec_in.clone())?;

		let mut dec_res = Vec::with_capacity(enc_res.capacity());
		let mut dec_up = Vec::with_capacity(config.downsample_stages);
		for stage in 0..config.downsample_stages {
			for block in 0..config.depth {
				let first = make_conv(runtime, config.width, config.width, 3, 1, 3, 3, &mut rng)?;
				registry.register_module(format!("dec_res{stage}_{block}_a"), first.clone())?;
				dec_res.push(first);
				let second = make_conv(runtime, config.width, config.width, 1, 1, 0, 1, &mut rng)?;
				registry.register_module(format!("dec_res{stage}_{block}_b"), second.clone())?;
				dec_res.push(second);
			}
			let up = make_conv_transpose(runtime, config.width, config.width, 4, 2, 1, &mut rng)?;
			registry.register_module(format!("dec_up{stage}"), up.clone())?;
			dec_up.push(up);
		}
		let dec_mid = make_conv(runtime, config.width, config.width, 3, 1, 1, 1, &mut rng)?;
		registry.register_module("dec_mid", dec_mid.clone())?;
		let dec_out = make_conv(
			runtime,
			config.width,
			config.input_dim,
			3,
			1,
			1,
			1,
			&mut rng,
		)?;
		registry.register_module("dec_out", dec_out.clone())?;

		let encoder_norm_count = 1_usize
			.checked_add(
				config
					.downsample_stages
					.checked_mul(
						1_usize
							.checked_add(config.depth)
							.ok_or_else(|| Error::invalid_argument("ANILM encoder norm count overflows usize"))?,
					)
					.ok_or_else(|| Error::invalid_argument("ANILM encoder norm count overflows usize"))?,
			)
			.ok_or_else(|| Error::invalid_argument("ANILM encoder norm count overflows usize"))?;
		let decoder_norm_count = 2_usize
			.checked_add(
				config
					.downsample_stages
					.checked_mul(
						1_usize
							.checked_add(config.depth)
							.ok_or_else(|| Error::invalid_argument("ANILM decoder norm count overflows usize"))?,
					)
					.ok_or_else(|| Error::invalid_argument("ANILM decoder norm count overflows usize"))?,
			)
			.ok_or_else(|| Error::invalid_argument("ANILM decoder norm count overflows usize"))?;
		let mut enc_norms = Vec::with_capacity(encoder_norm_count);
		for index in 0..encoder_norm_count {
			let norm = Rc::new(LayerNorm::new_on(
				runtime,
				config.width,
				NORMALIZATION_EPSILON,
			)?);
			registry.register_module(format!("enc_ln{index}"), norm.clone())?;
			enc_norms.push(norm);
		}
		let mut dec_norms = Vec::with_capacity(decoder_norm_count);
		for index in 0..decoder_norm_count {
			let norm = Rc::new(LayerNorm::new_on(
				runtime,
				config.width,
				NORMALIZATION_EPSILON,
			)?);
			registry.register_module(format!("dec_ln{index}"), norm.clone())?;
			dec_norms.push(norm);
		}
		registry.register_buffer(
			"latent_rms_weight",
			matrix::ones_on(runtime, [config.code_dim])?,
			false,
		)?;
		let latent_rms_weight = registry
			.buffer_handle("latent_rms_weight")
			.ok_or_else(|| Error::internal("ANILM latent RMS weight registration was lost"))?;

		Ok(Self {
			config,
			downsample_factor,
			enc_in,
			enc_down,
			enc_res,
			enc_out,
			dec_in,
			dec_res,
			dec_up,
			dec_mid,
			dec_out,
			enc_norms,
			dec_norms,
			latent_rms_weight,
			rvq,
			registry,
		})
	}

	/// Encode `[batch, frames, input_dim]` motion into unit-RMS
	/// `[batch * tokens, code_dim]` latent rows.
	///
	/// # Errors
	///
	/// Returns an error unless the input is nonempty rank-three F32, its feature
	/// width matches the configuration, and it contains at least one complete
	/// downsample interval, or a recorded operation fails. A non-divisible tail is
	/// omitted by the strided encoder, matching the donor tokenizer.
	pub fn encode(&self, input: &Matrix) -> Result<Matrix> {
		let [batch, frames, input_dim] = input.shape() else {
			return Err(Error::invalid_argument(
				"ANILM tokenizer input must have shape [batch,frames,input_dim]",
			));
		};
		if *batch == 0
			|| *frames < self.downsample_factor
			|| *input_dim != self.config.input_dim
			|| input.dtype() != DType::F32
		{
			return Err(Error::invalid_argument(
				"ANILM tokenizer input must be nonempty F32 with configured feature width and enough frames for one downsample interval",
			));
		}
		let channels_first = matrix::transpose(input, 1, 2)?;
		let mut norm_cursor = 0;
		let mut hidden = self.enc_in.forward(&channels_first)?;
		hidden = self.channel_norm_relu(&self.enc_norms[norm_cursor], &hidden)?;
		norm_cursor += 1;
		let mut residual_cursor = 0;
		for stage in 0..self.config.downsample_stages {
			hidden = self.enc_down[stage].forward(&hidden)?;
			hidden = self.channel_norm_relu(&self.enc_norms[norm_cursor], &hidden)?;
			norm_cursor += 1;
			hidden = self.residual_stack(
				&self.enc_res,
				&mut residual_cursor,
				&self.enc_norms,
				&mut norm_cursor,
				hidden,
			)?;
		}
		let latent = self.enc_out.forward(&hidden)?;
		let latent = matrix::transpose(&latent, 1, 2)?;
		let token_count = batch
			.checked_mul(frames / self.downsample_factor)
			.ok_or_else(|| Error::invalid_argument("ANILM token count overflows usize"))?;
		let latent = matrix::reshape(&latent, [token_count, self.config.code_dim])?;
		ml_matrix::rms_norm(
			&latent,
			&self.latent_rms_weight.data(),
			NORMALIZATION_EPSILON,
		)
	}

	/// Quantize encoded latent rows with one straight-through EMA codebook level.
	///
	/// # Errors
	///
	/// Returns an error for incompatible latent geometry or failed recording.
	pub fn quantize(&self, latent: &Matrix) -> Result<ResidualVqResult> {
		self.rvq.quantize(latent)
	}

	/// Decode `[batch * tokens, code_dim]` latent rows into
	/// `[batch, tokens * downsample_factor, input_dim]` motion.
	///
	/// # Errors
	///
	/// Returns an error for zero batch size, incompatible latent geometry, count
	/// overflow, or a failed recorded operation.
	pub fn decode(&self, latent: &Matrix, batch: usize) -> Result<Matrix> {
		let [rows, code_dim] = latent.shape() else {
			return Err(Error::invalid_argument(
				"ANILM decoder latent must have shape [batch*tokens,code_dim]",
			));
		};
		if batch == 0
			|| *rows == 0
			|| rows % batch != 0
			|| *code_dim != self.config.code_dim
			|| latent.dtype() != DType::F32
		{
			return Err(Error::invalid_argument(
				"ANILM decoder requires nonempty F32 latent rows divisible by batch with configured code width",
			));
		}
		let tokens = rows / batch;
		let latent = matrix::reshape(latent, [batch, tokens, self.config.code_dim])?;
		let channels_first = matrix::transpose(&latent, 1, 2)?;
		let mut norm_cursor = 0;
		let mut hidden = self.dec_in.forward(&channels_first)?;
		hidden = self.channel_norm_relu(&self.dec_norms[norm_cursor], &hidden)?;
		norm_cursor += 1;
		let mut residual_cursor = 0;
		for stage in 0..self.config.downsample_stages {
			hidden = self.residual_stack(
				&self.dec_res,
				&mut residual_cursor,
				&self.dec_norms,
				&mut norm_cursor,
				hidden,
			)?;
			hidden = self.dec_up[stage].forward(&hidden)?;
			hidden = self.channel_norm(&self.dec_norms[norm_cursor], &hidden)?;
			norm_cursor += 1;
		}
		hidden = self.dec_mid.forward(&hidden)?;
		hidden = self.channel_norm_relu(&self.dec_norms[norm_cursor], &hidden)?;
		let output = self.dec_out.forward(&hidden)?;
		matrix::transpose(&output, 1, 2)
	}

	/// Encode motion and return its one-level I32 token stream.
	///
	/// # Errors
	///
	/// Returns an error from encoding or quantization.
	pub fn tokenize(&self, input: &Matrix) -> Result<Vec<Matrix>> {
		Ok(self.quantize(&self.encode(input)?)?.indices)
	}

	/// Look up one-level tokens and decode them into rank-three motion.
	///
	/// # Errors
	///
	/// Returns an error for invalid token levels, batch geometry, or failed
	/// lookup/decoding.
	pub fn detokenize(&self, indices: &[Matrix], batch: usize) -> Result<Matrix> {
		self.decode(&self.rvq.lookup(indices)?, batch)
	}

	/// Advance all codebook EMA state from this step's quantization result.
	///
	/// # Errors
	///
	/// Returns an error for a mismatched result or failed runtime operation.
	#[allow(dead_code)]
	pub fn ema_update(&self, result: &ResidualVqResult) -> Result<()> {
		self.rvq.ema_update(result)
	}

	/// Advance all codebook EMA state in place using a device-resident U32 revival seed.
	///
	/// Replay-safe counterpart to [`Self::ema_update`] for captured training programs.
	///
	/// # Errors
	///
	/// Returns an error for a mismatched result or failed runtime operation.
	pub fn ema_update_inplace(&self, result: &ResidualVqResult, seed: &Matrix) -> Result<()> {
		self.rvq.ema_update_inplace(result, seed)
	}

	/// Advance every level's host checkpoint EMA counter and return level 0's previous step.
	pub fn advance_ema_step(&self) -> u32 {
		self.rvq.advance_ema_step()
	}

	/// Seed the codebook from a warm encoded batch.
	///
	/// # Errors
	///
	/// Returns an error unless enough compatible latent rows are supplied or a
	/// runtime operation fails.
	pub fn seed(&self, latent: &Matrix) -> Result<()> {
		self.rvq.seed(latent)
	}

	/// Return the temporal reduction/expansion factor.
	pub const fn downsample_factor(&self) -> usize {
		self.downsample_factor
	}

	/// Return the immutable tokenizer configuration.
	pub const fn config(&self) -> &AnilmTokenizerConfig {
		&self.config
	}

	/// Return the single-level residual quantizer.
	pub fn rvq(&self) -> &ResidualVectorQuantizer {
		&self.rvq
	}

	fn channel_norm(&self, norm: &LayerNorm, input: &Matrix) -> Result<Matrix> {
		norm.forward_channel(input)
	}

	fn channel_norm_relu(&self, norm: &LayerNorm, input: &Matrix) -> Result<Matrix> {
		norm.forward_channel_relu(input)
	}

	fn residual_stack(
		&self,
		convolutions: &[Rc<Conv1d>],
		convolution_cursor: &mut usize,
		norms: &[Rc<LayerNorm>],
		norm_cursor: &mut usize,
		mut hidden: Matrix,
	) -> Result<Matrix> {
		for _ in 0..self.config.depth {
			let mut branch = self.channel_norm_relu(&norms[*norm_cursor], &hidden)?;
			*norm_cursor += 1;
			branch = convolutions[*convolution_cursor].forward(&branch)?;
			*convolution_cursor += 1;
			branch = ml_matrix::relu(&branch)?;
			branch = convolutions[*convolution_cursor].forward(&branch)?;
			*convolution_cursor += 1;
			branch = ml_matrix::relu(&branch)?;
			hidden = matrix::add(&hidden, &branch)?;
		}
		Ok(hidden)
	}
}

impl Module for AnilmTokenizer {
	fn forward(&self, input: &Matrix) -> Result<Matrix> {
		let [batch, ..] = input.shape() else {
			return Err(Error::invalid_argument(
				"ANILM tokenizer forward requires rank-three input",
			));
		};
		let quantized = self.quantize(&self.encode(input)?)?;
		self.decode(&quantized.quantized, *batch)
	}

	fn registry(&self) -> &ModuleRegistry {
		&self.registry
	}
}

#[allow(
	clippy::too_many_arguments,
	reason = "Conv1d donor geometry and one shared initializer stream are explicit"
)]
fn make_conv(
	runtime: &Runtime,
	input_channels: usize,
	output_channels: usize,
	kernel_size: usize,
	stride: usize,
	padding: usize,
	dilation: usize,
	rng: &mut u64,
) -> Result<Rc<Conv1d>> {
	let values = glorot_values(input_channels, output_channels, kernel_size, rng)?;
	let weight = Matrix::new_from_f32_on(
		runtime,
		[output_channels, input_channels, kernel_size],
		&values,
	)?;
	let bias = Matrix::new_from_f32_on(runtime, [output_channels], &vec![0.0; output_channels])?;
	Ok(Rc::new(Conv1d::new_from_matrices(
		weight, bias, stride, padding, dilation,
	)?))
}

fn make_conv_transpose(
	runtime: &Runtime,
	input_channels: usize,
	output_channels: usize,
	kernel_size: usize,
	stride: usize,
	padding: usize,
	rng: &mut u64,
) -> Result<Rc<ConvTranspose1d>> {
	let values = glorot_values(output_channels, input_channels, kernel_size, rng)?;
	let weight = Matrix::new_from_f32_on(
		runtime,
		[input_channels, output_channels, kernel_size],
		&values,
	)?;
	Ok(Rc::new(ConvTranspose1d::new_from_matrix(
		weight, stride, padding,
	)?))
}

fn glorot_values(
	input_channels: usize,
	output_channels: usize,
	kernel_size: usize,
	rng: &mut u64,
) -> Result<Vec<f32>> {
	let count = input_channels
		.checked_mul(output_channels)
		.and_then(|value| value.checked_mul(kernel_size))
		.ok_or_else(|| Error::invalid_argument("ANILM convolution weight count overflows usize"))?;
	let denominator = input_channels
		.checked_add(output_channels)
		.and_then(|value| value.checked_mul(kernel_size))
		.ok_or_else(|| Error::invalid_argument("ANILM Glorot extent overflows usize"))?;
	let bound = (6.0_f32 / denominator as f32).sqrt();
	let divisor = (u32::MAX >> 1) as f32;
	Ok(
		(0..count)
			.map(|_| {
				*rng = rng
					.wrapping_mul(6_364_136_223_846_793_005)
					.wrapping_add(1_442_695_040_888_963_407);
				let uniform = ((*rng >> 33) as u32) as f32 / divisor;
				((uniform * 2.0) - 1.0) * bound
			})
			.collect(),
	)
}

fn validate_config(config: AnilmTokenizerConfig) -> Result<()> {
	if config.input_dim == 0
		|| config.width == 0
		|| config.code_dim == 0
		|| config.num_codes == 0
		|| config.downsample_stages == 0
		|| config.depth == 0
		|| !config.commitment_beta.is_finite()
		|| config.commitment_beta < 0.0
		|| !config.ema_decay.is_finite()
		|| !(0.0..=1.0).contains(&config.ema_decay)
		|| !config.ema_epsilon.is_finite()
		|| config.ema_epsilon <= 0.0
		|| !config.dead_threshold.is_finite()
		|| config.dead_threshold < 0.0
	{
		return Err(Error::invalid_argument(
			"invalid ANILM tokenizer configuration",
		));
	}
	Ok(())
}

// ─── `oa anilm` subcommand ───────────────────────────────────────────────────

/// Parsed `oa anilm <op>` command line.
///
/// `op` selects the operation; shared fields feed `generate` and `train` and
/// op-specific fields are ignored by the other operation.
pub(crate) struct AnilmArgs {
	/// Operation: `generate`, `train`, or `import-clip`.
	pub op: String,
	/// Named architecture/training preset (`tiny`, `small`/`cmp-4m`, `medium`/`medium-8m`, `large`).
	pub preset: String,
	/// Optional JSON config file whose fields override preset defaults.
	pub config: String,
	/// `train`: stage to execute — `all`, `tokenizer`, or `prior`.
	pub stage: String,
	/// `train`: pre-trained tokenizer checkpoint or bundle when running `--stage prior`.
	pub tokenizer_checkpoint: String,
	/// `bundle`: pre-trained prior checkpoint to package.
	pub prior_checkpoint: String,
	/// `train`: disk directory for caching baked CLIP caption embeddings (empty disables cache).
	pub text_cache: String,
	/// `train`: probability of dropping text conditioning per sample for CFG (`[0, 1)`).
	pub cfg_dropout: f32,
	/// `train`: residual/embedding dropout probability in the prior while training (`[0, 1)`).
	pub prior_dropout: f32,
	/// `train`: directory for per-step JSONL metrics files.
	pub metrics_dir: String,
	/// `generate`: classifier-free guidance scale (`1.0` disables CFG).
	pub cfg_scale: f32,
	/// `import-clip`: source SafeTensors file path.
	pub safetensors: String,
	/// Shared corpus directory.
	pub dataset: String,
	/// Shared corpus split name.
	pub split: String,
	/// Shared random seed.
	pub seed: u64,
	/// `generate`: ANILM bundle path (required).
	pub model: String,
	/// `generate`: output directory for generated `.npy`/`.usdz` clips.
	pub out_dir: String,
	/// `generate`: number of sequences.
	pub count: usize,
	/// `generate`: sampling temperature.
	pub temperature: f32,
	/// `generate`: maximum generated motion tokens.
	pub max_len: usize,
	/// `generate`: conditioning clip index.
	pub conditioning_clip: usize,
	/// `generate`: caption index within the conditioning clip.
	pub caption_index: usize,
	/// `generate`: free-text prompt (requires native CLIP).
	pub prompt: String,
	/// `generate`: also save a CMP-skeleton USDZ preview per clip.
	pub usdz: bool,
	/// `train`: validation split name.
	pub validation_split: String,
	/// `train`: maximum validation batches (0 = all).
	pub validation_batches: usize,
	/// `train`: output `.oam` model bundle path.
	pub output: String,
	/// `train`: maximum clips to load (0 = all).
	pub max_clips: usize,
	pub tokenizer_epochs: u64,
	pub prior_epochs: u64,
	/// `train`: cap on optimizer steps per epoch (`None`/`0` = full corpus pass).
	pub steps_per_epoch: Option<u64>,
	pub batch_size: usize,
	pub sequence_len: usize,
	pub prior_sequence_len: usize,
	pub num_codes: usize,
	pub tokenizer_width: usize,
	pub code_dim: usize,
	pub downsample_stages: usize,
	pub depth: usize,
	pub commitment_beta: f32,
	pub ema_decay: f32,
	pub ema_epsilon: f32,
	pub dead_threshold: f32,
	pub model_width: usize,
	pub num_heads: usize,
	pub num_layers: usize,
	pub hidden_width: usize,
	pub max_sequence_len: usize,
	/// `train`: prior FFN type — `dense`, `moe`, or `hybrid`.
	pub ffn_type: String,
	pub moe_num_experts: usize,
	pub moe_experts_per_token: usize,
	pub moe_every: usize,
	pub moe_balance_rate: f32,
	pub moe_aux_loss_alpha: f32,
	pub moe_router_z_loss_beta: f32,
	/// `train`: text conditioning — `clip` or `none`.
	pub text_conditioning: String,
	pub clip_text_model: String,
	pub clip_merges: String,
	pub tokenizer_learning_rate: f32,
	pub tokenizer_minimum_learning_rate: f32,
	pub tokenizer_warmup_steps: u64,
	pub tokenizer_weight_decay: f32,
	pub prior_learning_rate: f32,
	pub prior_minimum_learning_rate: f32,
	pub prior_warmup_steps: u64,
	pub prior_weight_decay: f32,
	pub checkpoint_directory: String,
	pub checkpoint_save_every: u64,
	pub checkpoint_keep: usize,
	pub no_checkpoint: bool,
	pub resume: bool,
	pub restore_best: bool,
}

impl Default for AnilmArgs {
	fn default() -> Self {
		Self {
			op: String::new(),
			preset: String::new(),
			config: String::new(),
			stage: "all".into(),
			tokenizer_checkpoint: String::new(),
			prior_checkpoint: String::new(),
			text_cache: "var/cache/anilm/clip_feats".into(),
			cfg_dropout: 0.10,
			prior_dropout: 0.0,
			metrics_dir: "var/metrics/anilm".into(),
			cfg_scale: 1.0,
			safetensors: String::new(),
			dataset: "var/data/anilm/cmp".into(),
			split: "train".into(),
			seed: 42,
			model: String::new(),
			out_dir: "var/anilm".into(),
			count: 3,
			temperature: 1.0,
			max_len: 64,
			conditioning_clip: 0,
			caption_index: 0,
			prompt: String::new(),
			usdz: false,
			validation_split: "val".into(),
			validation_batches: 0,
			output: "var/model/dev/Anilm/Anilm.oam".into(),
			max_clips: 0,
			tokenizer_epochs: 50,
			prior_epochs: 50,
			steps_per_epoch: None,
			batch_size: 32,
			sequence_len: 64,
			prior_sequence_len: 64,
			num_codes: 512,
			tokenizer_width: 384,
			code_dim: 256,
			downsample_stages: 2,
			depth: 3,
			commitment_beta: 0.25,
			ema_decay: 0.99,
			ema_epsilon: 1.0e-5,
			dead_threshold: 2.0,
			model_width: 384,
			num_heads: 6,
			num_layers: 6,
			hidden_width: 1536,
			max_sequence_len: 260,
			ffn_type: "dense".into(),
			moe_num_experts: 4,
			moe_experts_per_token: 2,
			moe_every: 2,
			moe_balance_rate: 1.0e-3,
			moe_aux_loss_alpha: 0.01,
			moe_router_z_loss_beta: 1.0e-3,
			text_conditioning: "clip".into(),
			clip_text_model: "var/model/ref/ClipText/ClipText.oam".into(),
			clip_merges: "var/model/ref/ClipText/merges.txt".into(),
			tokenizer_learning_rate: 2.0e-4,
			tokenizer_minimum_learning_rate: 2.0e-5,
			tokenizer_warmup_steps: 500,
			tokenizer_weight_decay: 0.0,
			prior_learning_rate: 1.0e-4,
			prior_minimum_learning_rate: 1.0e-5,
			prior_warmup_steps: 300,
			prior_weight_decay: 0.01,
			checkpoint_directory: "var/model/dev".into(),
			checkpoint_save_every: 0,
			checkpoint_keep: 5,
			no_checkpoint: false,
			resume: false,
			restore_best: false,
		}
	}
}

/// Dispatch the parsed `oa anilm` operation.
pub(super) fn run(args: &AnilmArgs) -> std::result::Result<(), Box<dyn std::error::Error>> {
	match args.op.as_str() {
		"generate" => generate::run(args),
		"train" => train::run(args),
		"bundle" => bundle::run(args),
		"import-clip" => {
			if args.safetensors.is_empty() {
				return Err(Error::invalid_argument("--safetensors is required for import-clip").into());
			}
			let output = if args.output.is_empty() || args.output == "var/model/dev/Anilm/Anilm.oam" {
				&args.clip_text_model
			} else {
				&args.output
			};
			if let Some(parent) = std::path::Path::new(output).parent()
				&& !parent.as_os_str().is_empty()
			{
				std::fs::create_dir_all(parent)?;
			}
			let report = ClipText::import_safetensors(&args.safetensors, output)?;
			println!(
				"imported CLIP text tower → {output} ({} tensors, {:.1} MiB; skipped {} unused tensors)",
				report.output_tensors,
				report.output_bytes as f64 / (1024.0 * 1024.0),
				report.unused_source_tensors,
			);
			Ok(())
		}
		other => Err(
			Error::invalid_argument(format!(
				"unknown anilm operation {other:?}; expected \"generate\", \"train\", \"bundle\", or \"import-clip\""
			))
			.into(),
		),
	}
}

#[cfg(test)]
#[path = "../../../../test/rs/app/oa/anilm/test_anilm.rs"]
mod test_anilm;
#[cfg(test)]
#[path = "../../../../test/rs/app/oa/anilm/test_execution_plan.rs"]
mod test_execution_plan;
#[cfg(test)]
#[path = "../../../../test/rs/app/oa/anilm/test_fp16.rs"]
mod test_fp16;
