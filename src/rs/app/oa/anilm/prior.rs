use std::{
	cell::RefCell,
	collections::HashMap,
	rc::Rc,
	sync::atomic::{AtomicBool, Ordering},
};

use oa::ml::{
	Module, ModuleRegistry,
	nn::{Dropout, Embedding, Linear, MoeRouteStats, RmsNorm, TransformerBlock},
};
use oa::{DType, Error, Matrix, Result, Runtime, matrix};

use super::AnilmTokenizer;

const NORMALIZATION_EPSILON: f32 = 1e-5;

/// Feed-forward policy used by ANILM Transformer layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AnilmFfnType {
	/// Every layer uses a dense GELU feed-forward network.
	#[default]
	Dense,
	/// Every layer uses sparse routed experts.
	Moe,
	/// Every `moe_every` layer uses sparse experts; other layers remain dense.
	Hybrid,
}

/// Architecture, routing, training, and default-generation policy for ANILM.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnilmPriorConfig {
	/// Complete vocabulary size, including the three special tokens.
	pub vocab_size: usize,
	/// Number of motion codes produced by the tokenizer.
	pub num_codes: usize,
	/// Start-of-motion token.
	pub som_token: i32,
	/// End-of-motion token.
	pub eom_token: i32,
	/// Padding token.
	pub pad_token: i32,
	/// Transformer feature width.
	pub model_width: usize,
	/// Number of causal attention heads.
	pub num_heads: usize,
	/// Number of decoder blocks.
	pub num_layers: usize,
	/// Dense or expert feed-forward hidden width.
	pub hidden_width: usize,
	/// Frozen text-feature width; zero selects an unconditional prior.
	pub text_feature_dim: usize,
	/// Dense, MoE, or hybrid feed-forward policy.
	pub ffn_type: AnilmFfnType,
	/// Number of routed experts in each MoE layer.
	pub moe_num_experts: usize,
	/// Number of experts selected per token.
	pub moe_experts_per_token: usize,
	/// Hybrid cadence in one-based layer numbering.
	pub moe_every: usize,
	/// Auxiliary-loss-free routing-bias update rate.
	pub moe_balance_rate: f32,
	/// Switch/GShard auxiliary-loss coefficient.
	pub moe_aux_loss_alpha: f32,
	/// Router z-loss coefficient.
	pub moe_router_z_loss_beta: f32,
	/// Workload training batch size.
	pub batch_size: usize,
	/// Default training sequence length.
	pub sequence_length: usize,
	/// Learned-position table and runtime sequence limit.
	pub max_sequence_length: usize,
	/// Workload optimizer learning rate.
	pub learning_rate: f32,
	/// Workload training epoch count.
	pub num_epochs: usize,
	/// Default sampling temperature.
	pub temperature: f32,
	/// Default top-k restriction; zero disables it.
	pub top_k: i32,
	/// Default nucleus probability.
	pub top_p: f32,
	/// Default maximum number of generation steps after SOM.
	pub max_generation_length: usize,
}

impl Default for AnilmPriorConfig {
	fn default() -> Self {
		Self {
			vocab_size: 515,
			num_codes: 512,
			som_token: 512,
			eom_token: 513,
			pad_token: 514,
			model_width: 384,
			num_heads: 1,
			num_layers: 6,
			hidden_width: 1536,
			text_feature_dim: 0,
			ffn_type: AnilmFfnType::Dense,
			moe_num_experts: 4,
			moe_experts_per_token: 2,
			moe_every: 2,
			moe_balance_rate: 0.0,
			moe_aux_loss_alpha: 0.0,
			moe_router_z_loss_beta: 0.0,
			batch_size: 32,
			sequence_length: 128,
			max_sequence_length: 260,
			learning_rate: 1e-4,
			num_epochs: 100,
			temperature: 1.0,
			top_k: 0,
			top_p: 0.9,
			max_generation_length: 256,
		}
	}
}

impl AnilmPriorConfig {
	/// Synchronize vocabulary and special-token values with a tokenizer code count.
	///
	/// # Errors
	///
	/// Returns an error when `num_codes + 3` exceeds the I32 token representation.
	pub fn sync_vocab(&mut self, num_codes: usize) -> Result<()> {
		let eom = num_codes
			.checked_add(1)
			.ok_or_else(|| Error::invalid_argument("ANILM vocabulary overflows usize"))?;
		let pad = num_codes
			.checked_add(2)
			.ok_or_else(|| Error::invalid_argument("ANILM vocabulary overflows usize"))?;
		let vocab = num_codes
			.checked_add(3)
			.ok_or_else(|| Error::invalid_argument("ANILM vocabulary overflows usize"))?;
		self.num_codes = num_codes;
		self.som_token = i32::try_from(num_codes)
			.map_err(|_| Error::invalid_argument("ANILM code count exceeds I32"))?;
		self.eom_token =
			i32::try_from(eom).map_err(|_| Error::invalid_argument("ANILM EOM exceeds I32"))?;
		self.pad_token =
			i32::try_from(pad).map_err(|_| Error::invalid_argument("ANILM PAD exceeds I32"))?;
		self.vocab_size = vocab;
		Ok(())
	}

	/// Return whether the requested zero-based layer uses routed experts.
	pub fn uses_moe(&self, layer: usize) -> bool {
		match self.ffn_type {
			AnilmFfnType::Dense => false,
			AnilmFfnType::Moe => true,
			AnilmFfnType::Hybrid => self.moe_every != 0 && (layer + 1).is_multiple_of(self.moe_every),
		}
	}
}

/// Explicit autoregressive sampling policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnilmGenerationOptions {
	/// Sampling temperature; nonpositive values select greedy argmax.
	pub temperature: f32,
	/// Top-k candidate count; zero disables top-k restriction.
	pub top_k: i32,
	/// Nucleus probability in `(0, 1]` after clamping by the sampler.
	pub top_p: f32,
	/// Maximum generation steps after the initial SOM token.
	pub max_length: usize,
	/// Exact base seed; each generation step adds its zero-based index.
	pub seed: u64,
	/// Reserved request for the not-yet-admitted KV-cache path.
	pub use_cache: bool,
	/// Classifier-free guidance scale (`1.0` disables CFG; `> 1.0` amplifies text conditioning).
	pub cfg_scale: f32,
}

impl AnilmGenerationOptions {
	fn from_config(config: &AnilmPriorConfig) -> Self {
		Self {
			temperature: config.temperature,
			top_k: config.top_k,
			top_p: config.top_p,
			max_length: config.max_generation_length,
			seed: 0,
			use_cache: true,
			cfg_scale: 1.0,
		}
	}
}

/// Decoder-only ANILM motion-token prior.
///
/// The permanent backbone is causal attention. Its feed-forward policy may be
/// dense, MoE, or hybrid without changing tokenization, conditioning,
/// generation, or the registered persistence tree.
pub struct AnilmPrior {
	config: AnilmPriorConfig,
	token_embedding: Rc<Embedding>,
	position_embedding: Rc<Embedding>,
	text_projection: Option<Rc<Linear>>,
	layers: Vec<Rc<TransformerBlock>>,
	residual_dropout: Option<Rc<Dropout>>,
	final_norm: Rc<RmsNorm>,
	output_head: Rc<Linear>,
	position_cache: RefCell<HashMap<(usize, usize), Matrix>>,
	registry: ModuleRegistry,
}

impl AnilmPrior {
	/// Construct a deterministic ANILM prior.
	///
	/// # Errors
	///
	/// Returns an error for inconsistent vocabulary, dimensions, routing policy,
	/// generation policy, failed allocation, or child registration.
	pub fn new_with_seed(config: AnilmPriorConfig, seed: u64) -> Result<Self> {
		Self::new_with_seed_on(&Runtime::current()?, config, seed)
	}

	pub fn new_with_seed_on(runtime: &Runtime, config: AnilmPriorConfig, seed: u64) -> Result<Self> {
		Self::new_with_seed_and_dropout_on(runtime, config, seed, 0.0)
	}

	/// Construct a deterministic ANILM prior with residual dropout applied after
	/// the input embedding and every decoder block while the model is training.
	///
	/// Dropout is a training policy: it is registered in the module tree only
	/// when `dropout_probability` is positive, it carries no product tensors,
	/// and its stream position persists through `.runstate` checkpoints.
	///
	/// # Errors
	///
	/// Returns the same errors as [`Self::new_with_seed_on`] or an error for a
	/// non-finite or out-of-range probability.
	pub fn new_with_seed_and_dropout_on(
		runtime: &Runtime,
		config: AnilmPriorConfig,
		seed: u64,
		dropout_probability: f32,
	) -> Result<Self> {
		validate_config(config)?;
		let residual_dropout = if dropout_probability > 0.0 {
			Some(Rc::new(Dropout::new_with_seed(
				dropout_probability,
				seed.wrapping_add(0xD00),
			)?))
		} else {
			None
		};
		let token_embedding = Rc::new(Embedding::new_with_seed_on(
			runtime,
			config.vocab_size,
			config.model_width,
			seed,
		)?);
		let position_embedding = Rc::new(Embedding::new_with_seed_on(
			runtime,
			config.max_sequence_length,
			config.model_width,
			seed.wrapping_add(1),
		)?);
		let text_projection = if config.text_feature_dim == 0 {
			None
		} else {
			Some(Rc::new(Linear::new_with_seed_on(
				runtime,
				config.text_feature_dim,
				config.model_width,
				seed.wrapping_add(2),
			)?))
		};
		let mut registry = ModuleRegistry::new();
		if let Some(projection) = &text_projection {
			registry.register_module("text_projection", projection.clone())?;
		}
		let mut layers = Vec::with_capacity(config.num_layers);
		for index in 0..config.num_layers {
			let layer_seed = seed
				.wrapping_add(3)
				.wrapping_add((index as u64).wrapping_mul(8));
			let block = if config.uses_moe(index) {
				let block = Rc::new(TransformerBlock::new_with_seed_moe_on(
					runtime,
					config.model_width,
					config.hidden_width,
					config.sequence_length,
					config.num_heads,
					config.moe_num_experts,
					config.moe_experts_per_token,
					NORMALIZATION_EPSILON,
					layer_seed,
				)?);
				let moe = block
					.moe()
					.expect("MoE constructor always creates an MoE block");
				moe.set_balance_rate(config.moe_balance_rate);
				moe.set_aux_loss_alpha(config.moe_aux_loss_alpha);
				moe.set_router_z_loss_beta(config.moe_router_z_loss_beta);
				block
			} else {
				Rc::new(TransformerBlock::new_with_seed_on(
					runtime,
					config.model_width,
					config.hidden_width,
					config.sequence_length,
					config.num_heads,
					NORMALIZATION_EPSILON,
					layer_seed,
				)?)
			};
			registry.register_module(format!("layer{index}"), block.clone())?;
			layers.push(block);
		}
		let final_norm = Rc::new(RmsNorm::new_on(
			runtime,
			config.model_width,
			NORMALIZATION_EPSILON,
		)?);
		let output_head = Rc::new(Linear::new_with_seed_and_bias_on(
			runtime,
			config.model_width,
			config.vocab_size,
			false,
			seed.wrapping_add(3 + (config.num_layers as u64).wrapping_mul(8)),
		)?);
		registry.register_module("token_embed", token_embedding.clone())?;
		registry.register_module("pos_embed", position_embedding.clone())?;
		registry.register_module("final_norm", final_norm.clone())?;
		registry.register_module("output_head", output_head.clone())?;
		if let Some(dropout) = &residual_dropout {
			registry.register_module("residual_dropout", dropout.clone())?;
		}
		Ok(Self {
			config,
			token_embedding,
			position_embedding,
			text_projection,
			layers,
			residual_dropout,
			final_norm,
			output_head,
			position_cache: RefCell::new(HashMap::new()),
			registry,
		})
	}

	pub fn new(config: AnilmPriorConfig) -> Result<Self> {
		Self::new_on(&Runtime::current()?, config)
	}

	/// Construct a prior with deterministic seed zero.
	///
	/// # Errors
	///
	/// Returns the same errors as [`Self::new_with_seed`].
	pub fn new_on(runtime: &Runtime, config: AnilmPriorConfig) -> Result<Self> {
		Self::new_with_seed_on(runtime, config, 0)
	}

	/// Evaluate unconditional `[batch, time, vocab]` next-token logits.
	///
	/// # Errors
	///
	/// Returns `FailedPrecondition` when this prior requires text features, or an
	/// input/recording error from the common forward path.
	pub fn forward(&self, token_ids: &Matrix) -> Result<Matrix> {
		if self.config.text_feature_dim != 0 {
			return Err(Error::failed_precondition(
				"conditioned ANILM prior requires forward_conditioned",
			));
		}
		self.forward_impl(token_ids, None)
	}

	/// Evaluate motion-token logits with one projected frozen-text prefix token.
	///
	/// Returned logits correspond only to motion positions, never the prefix.
	///
	/// # Errors
	///
	/// Returns `FailedPrecondition` for an unconditional prior, or an
	/// input/recording error from the common forward path.
	pub fn forward_conditioned(&self, token_ids: &Matrix, text_features: &Matrix) -> Result<Matrix> {
		if self.config.text_feature_dim == 0 {
			return Err(Error::failed_precondition(
				"unconditional ANILM prior has no text projection",
			));
		}
		self.forward_impl(token_ids, Some(text_features))
	}

	fn forward_impl(&self, token_ids: &Matrix, text_features: Option<&Matrix>) -> Result<Matrix> {
		let [batch, sequence] = token_ids.shape() else {
			return Err(Error::invalid_argument(
				"ANILM prior token ids must have shape [batch,time]",
			));
		};
		let prefix = usize::from(text_features.is_some());
		let total_sequence = sequence
			.checked_add(prefix)
			.ok_or_else(|| Error::invalid_argument("ANILM prior sequence length overflows usize"))?;
		if *batch == 0
			|| *sequence == 0
			|| total_sequence > self.config.max_sequence_length
			|| !matches!(token_ids.dtype(), DType::U8 | DType::U32 | DType::I32)
		{
			return Err(Error::invalid_argument(
				"ANILM prior requires nonempty U8/U32/I32 [batch,time] tokens within max_sequence_length",
			));
		}
		let token_values = self.token_embedding.forward(token_ids)?;
		let embeddings = if let Some(text_features) = text_features {
			if text_features.shape() != [*batch, self.config.text_feature_dim]
				|| text_features.dtype() != DType::F32
				|| !token_ids.same_runtime(text_features)
			{
				return Err(Error::invalid_argument(
					"ANILM text features must be same-runtime F32 [batch,text_feature_dim]",
				));
			}
			let projection = self
				.text_projection
				.as_ref()
				.expect("conditioned configuration constructs text projection");
			let text = matrix::reshape(
				&projection.forward(text_features)?,
				[*batch, 1, self.config.model_width],
			)?;
			matrix::concat(&[text, token_values], 1)?
		} else {
			token_values
		};
		let positions = self.position_ids(token_ids, *batch, total_sequence)?;
		let position_values = self.position_embedding.forward(&positions)?;
		let rows = batch
			.checked_mul(total_sequence)
			.ok_or_else(|| Error::invalid_argument("ANILM prior row count overflows usize"))?;
		let mut hidden = matrix::reshape(
			&matrix::add(&embeddings, &position_values)?,
			[rows, self.config.model_width],
		)?;
		if let Some(dropout) = &self.residual_dropout {
			hidden = dropout.forward(&hidden)?;
		}
		for layer in &self.layers {
			layer.set_sequence_length(total_sequence)?;
			hidden = layer.forward(&hidden)?;
			if let Some(dropout) = &self.residual_dropout {
				hidden = dropout.forward(&hidden)?;
			}
		}
		hidden = self.final_norm.forward(&hidden)?;
		if prefix != 0 {
			hidden = matrix::reshape(&hidden, [*batch, total_sequence, self.config.model_width])?;
			hidden = matrix::slice(
				&hidden,
				1,
				1,
				i64::try_from(total_sequence)
					.map_err(|_| Error::invalid_argument("ANILM sequence exceeds i64"))?,
			)?;
			hidden = matrix::reshape(&hidden, [batch * sequence, self.config.model_width])?;
		}
		let logits = self.output_head.forward(&hidden)?;
		matrix::reshape(&logits, [*batch, *sequence, self.config.vocab_size])
	}

	/// Pre-populate the cached position-index matrix for `(batch, total_sequence)`
	/// before entering a captured training program so replay never allocates inside `record`.
	pub fn prewarm_position_cache(&self, batch: usize, total_sequence: usize) -> Result<()> {
		let reference = self.token_embedding.weight().data();
		let _ = self.position_ids(&reference, batch, total_sequence)?;
		Ok(())
	}

	fn position_ids(&self, token_ids: &Matrix, batch: usize, sequence: usize) -> Result<Matrix> {
		let mut cache = self.position_cache.borrow_mut();
		if let Some(existing) = cache.get(&(batch, sequence))
			&& existing.same_runtime(token_ids)
		{
			return Ok(existing.clone());
		}
		let count = batch
			.checked_mul(sequence)
			.ok_or_else(|| Error::invalid_argument("ANILM position count overflows usize"))?;
		let values = (0..count)
			.map(|index| {
				u32::try_from(index % sequence)
					.map_err(|_| Error::invalid_argument("ANILM position exceeds u32"))
			})
			.collect::<Result<Vec<_>>>()?;
		let indices = token_ids.new_from_slice_on_same_runtime(vec![batch, sequence], &values)?;
		cache.insert((batch, sequence), indices.clone());
		Ok(indices)
	}

	/// Return the sum of the latest MoE auxiliary losses, or `None` for a dense prior.
	///
	/// # Errors
	///
	/// Returns an error if scalar addition cannot be recorded.
	pub fn moe_aux_loss(&self) -> Result<Option<Matrix>> {
		let mut total = None;
		for layer in &self.layers {
			if let Some(moe) = layer.moe() {
				total = Some(match total {
					Some(previous) => matrix::add(&previous, &moe.aux_loss())?,
					None => moe.aux_loss(),
				});
			}
		}
		Ok(total)
	}

	/// Queue auxiliary-loss-free routing-bias updates for all MoE layers.
	///
	/// # Errors
	///
	/// Returns an error when a device-resident update cannot be recorded.
	pub fn update_moe_routing_bias(&self) -> Result<()> {
		for layer in &self.layers {
			if let Some(moe) = layer.moe() {
				moe.update_routing_bias()?;
			}
		}
		Ok(())
	}

	/// Read reduced routing telemetry for each MoE layer.
	///
	/// # Errors
	///
	/// This is an explicit host boundary and returns an error if reduction or
	/// readback fails.
	pub fn moe_route_stats(&self) -> Result<Vec<MoeRouteStats>> {
		self
			.layers
			.iter()
			.filter_map(|layer| layer.moe())
			.map(|moe| moe.route_stats())
			.collect()
	}

	/// Return the generation policy stored in this prior's configuration.
	pub fn default_generation_options(&self) -> AnilmGenerationOptions {
		AnilmGenerationOptions::from_config(&self.config)
	}

	/// Generate unconditional token sequences beginning with SOM.
	///
	/// `use_cache` is accepted for donor API compatibility, but the current
	/// implementation deliberately replays the growing prefix because no KV-cache
	/// path has been admitted yet.
	///
	/// # Errors
	///
	/// Returns an error for invalid generation geometry/policy or failed forward,
	/// sampling, submission, or readback.
	pub fn generate(&self, batch: usize, options: AnilmGenerationOptions) -> Result<Matrix> {
		if self.config.text_feature_dim != 0 {
			return Err(Error::failed_precondition(
				"conditioned ANILM prior requires generate_conditioned",
			));
		}
		self.generate_impl(None, batch, options, None)
	}

	/// Generate token sequences from frozen caption features.
	///
	/// # Errors
	///
	/// Returns an error for an unconditional prior, invalid text geometry/policy,
	/// or failed forward/sampling/readback.
	pub fn generate_conditioned(
		&self,
		text_features: &Matrix,
		options: AnilmGenerationOptions,
	) -> Result<Matrix> {
		self.generate_conditioned_impl(text_features, options, None)
	}

	/// Generate token sequences from frozen caption features, aborting cleanly
	/// between autoregressive steps if `cancel` is set.
	pub fn generate_conditioned_cancellable(
		&self,
		text_features: &Matrix,
		options: AnilmGenerationOptions,
		cancel: &AtomicBool,
	) -> Result<Matrix> {
		self.generate_conditioned_impl(text_features, options, Some(cancel))
	}

	fn generate_conditioned_impl(
		&self,
		text_features: &Matrix,
		options: AnilmGenerationOptions,
		cancel: Option<&AtomicBool>,
	) -> Result<Matrix> {
		if self.config.text_feature_dim == 0 {
			return Err(Error::failed_precondition(
				"unconditional ANILM prior cannot generate from text features",
			));
		}
		let [batch, width] = text_features.shape() else {
			return Err(Error::invalid_argument(
				"ANILM generation text features must have shape [batch,text_feature_dim]",
			));
		};
		if *batch == 0 || *width != self.config.text_feature_dim {
			return Err(Error::invalid_argument(
				"ANILM generation text features have incompatible geometry",
			));
		}
		self.generate_impl(Some(text_features), *batch, options, cancel)
	}

	fn generate_impl(
		&self,
		text_features: Option<&Matrix>,
		batch: usize,
		options: AnilmGenerationOptions,
		cancel: Option<&AtomicBool>,
	) -> Result<Matrix> {
		let prefix = usize::from(text_features.is_some());
		if batch == 0
			|| options.max_length == 0
			|| options
				.max_length
				.checked_add(prefix)
				.is_none_or(|length| length > self.config.max_sequence_length)
			|| !options.temperature.is_finite()
			|| options.top_k < 0
			|| !options.top_p.is_finite()
			|| !options.cfg_scale.is_finite()
			|| options.cfg_scale <= 0.0
		{
			return Err(Error::invalid_argument(
				"invalid ANILM generation batch, length, temperature, top-p, or CFG policy",
			));
		}
		let _cache_requested = options.use_cache;
		let use_cfg = text_features.is_some() && (options.cfg_scale - 1.0).abs() > 1e-6;
		let cfg_features = if use_cfg {
			let cond = text_features.expect("checked above");
			let zeros = cond.new_from_slice_on_same_runtime(
				vec![batch, self.config.text_feature_dim],
				&vec![0.0_f32; batch * self.config.text_feature_dim],
			)?;
			Some(matrix::concat(&[cond.clone(), zeros], 0)?)
		} else {
			None
		};
		let mut rows = vec![vec![self.config.som_token]; batch];
		let mut done = vec![false; batch];
		for step in 0..options.max_length {
			if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
				return Err(Error::cancelled("ANILM generation cancelled"));
			}
			let current_length = step + 1;
			let count = batch
				.checked_mul(current_length)
				.ok_or_else(|| Error::invalid_argument("ANILM generation size overflows usize"))?;
			let mut dense = vec![self.config.pad_token; count];
			for (batch_index, row) in rows.iter().enumerate() {
				for (time, token) in row.iter().enumerate() {
					dense[batch_index * current_length + time] = *token;
				}
			}
			let last = if let Some(paired_features) = cfg_features.as_ref() {
				let mut doubled = Vec::with_capacity(count * 2);
				doubled.extend_from_slice(&dense);
				doubled.extend_from_slice(&dense);
				let token_ids = self
					.token_embedding
					.weight()
					.data()
					.new_from_slice_on_same_runtime(vec![batch * 2, current_length], &doubled)?;
				let logits = self.forward_conditioned(&token_ids, paired_features)?;
				let last_all = matrix::slice(
					&logits,
					1,
					i64::try_from(step)
						.map_err(|_| Error::invalid_argument("ANILM generation step exceeds i64"))?,
					i64::try_from(current_length)
						.map_err(|_| Error::invalid_argument("ANILM generation length exceeds i64"))?,
				)?;
				let last_all = matrix::reshape(&last_all, [batch * 2, self.config.vocab_size])?;
				let b =
					i64::try_from(batch).map_err(|_| Error::invalid_argument("ANILM batch exceeds i64"))?;
				let cond_logits = matrix::slice(&last_all, 0, 0, b)?;
				let uncond_logits = matrix::slice(&last_all, 0, b, b * 2)?;
				let diff = matrix::sub(&cond_logits, &uncond_logits)?;
				matrix::add(&uncond_logits, &matrix::scale(&diff, options.cfg_scale)?)?
			} else {
				let token_ids = self
					.token_embedding
					.weight()
					.data()
					.new_from_slice_on_same_runtime(vec![batch, current_length], &dense)?;
				let logits = match text_features {
					Some(features) => self.forward_conditioned(&token_ids, features)?,
					None => self.forward(&token_ids)?,
				};
				let last = matrix::slice(
					&logits,
					1,
					i64::try_from(step)
						.map_err(|_| Error::invalid_argument("ANILM generation step exceeds i64"))?,
					i64::try_from(current_length)
						.map_err(|_| Error::invalid_argument("ANILM generation length exceeds i64"))?,
				)?;
				matrix::reshape(&last, [batch, self.config.vocab_size])?
			};
			let sampled = matrix::sample_logits(
				&last,
				options.temperature,
				options.top_k,
				options.top_p,
				options.seed.wrapping_add(step as u64),
			)?
			.read::<i32>()?;
			let mut all_done = true;
			for batch_index in 0..batch {
				if done[batch_index] {
					continue;
				}
				let next = sampled[batch_index];
				rows[batch_index].push(next);
				if next == self.config.eom_token {
					done[batch_index] = true;
				} else {
					all_done = false;
				}
			}
			if all_done {
				break;
			}
		}
		let output_length = rows.iter().map(Vec::len).max().unwrap_or(0);
		let mut output = vec![self.config.pad_token; batch * output_length];
		for (batch_index, row) in rows.iter().enumerate() {
			let offset = batch_index * output_length;
			output[offset..offset + row.len()].copy_from_slice(row);
		}
		self
			.token_embedding
			.weight()
			.data()
			.new_from_slice_on_same_runtime(vec![batch, output_length], &output)
	}

	/// Decode generated `[batch,time]` sequences through the ANILM tokenizer.
	///
	/// The common prefix ending before the earliest EOM is used, SOM is removed,
	/// and `None` is returned when no motion-code position remains.
	///
	/// # Errors
	///
	/// Returns an error for incompatible token dtype/geometry or failed tokenizer
	/// lookup/decoding.
	pub fn decode_to_motion(
		&self,
		token_ids: &Matrix,
		tokenizer: &AnilmTokenizer,
	) -> Result<Option<Matrix>> {
		let [batch, sequence] = token_ids.shape() else {
			return Err(Error::invalid_argument(
				"ANILM generated tokens must have shape [batch,time]",
			));
		};
		if *batch == 0 || *sequence == 0 || !matches!(token_ids.dtype(), DType::I32 | DType::U32) {
			return Err(Error::invalid_argument(
				"ANILM generated tokens must be nonempty I32 or U32 [batch,time]",
			));
		}
		let ids = match token_ids.dtype() {
			DType::I32 => token_ids.read::<i32>()?,
			DType::U32 => token_ids
				.read::<u32>()?
				.into_iter()
				.map(|value| {
					i32::try_from(value).map_err(|_| Error::invalid_argument("ANILM U32 token exceeds I32"))
				})
				.collect::<Result<Vec<_>>>()?,
			_ => unreachable!("validated ANILM generated-token dtype"),
		};
		let minimum_end = (0..*batch)
			.map(|batch_index| {
				let row = &ids[batch_index * sequence..(batch_index + 1) * sequence];
				row
					.iter()
					.position(|token| *token == self.config.eom_token)
					.unwrap_or(*sequence)
			})
			.min()
			.expect("validated nonempty batch");
		let token_length = minimum_end.saturating_sub(1);
		if token_length == 0 {
			return Ok(None);
		}
		let mut flat = Vec::with_capacity(batch * token_length);
		for batch_index in 0..*batch {
			let start = batch_index * sequence + 1;
			flat.extend_from_slice(&ids[start..start + token_length]);
		}
		let indices = token_ids.new_from_slice_on_same_runtime(vec![batch * token_length], &flat)?;
		Ok(Some(tokenizer.detokenize(&[indices], *batch)?))
	}

	/// Return this prior's immutable complete configuration.
	pub const fn config(&self) -> &AnilmPriorConfig {
		&self.config
	}

	/// Return one Transformer block by index.
	pub fn layer(&self, index: usize) -> Option<&TransformerBlock> {
		self.layers.get(index).map(Rc::as_ref)
	}
}

impl Module for AnilmPrior {
	fn forward(&self, input: &Matrix) -> Result<Matrix> {
		AnilmPrior::forward(self, input)
	}

	fn registry(&self) -> &ModuleRegistry {
		&self.registry
	}
}

fn validate_config(config: AnilmPriorConfig) -> Result<()> {
	let expected_vocab = config.num_codes.checked_add(3);
	let expected_som = i32::try_from(config.num_codes).ok();
	let expected_eom = config
		.num_codes
		.checked_add(1)
		.and_then(|value| i32::try_from(value).ok());
	let expected_pad = config
		.num_codes
		.checked_add(2)
		.and_then(|value| i32::try_from(value).ok());
	if config.num_codes == 0
		|| expected_vocab != Some(config.vocab_size)
		|| expected_som != Some(config.som_token)
		|| expected_eom != Some(config.eom_token)
		|| expected_pad != Some(config.pad_token)
		|| config.model_width == 0
		|| config.num_heads == 0
		|| !config.model_width.is_multiple_of(config.num_heads)
		|| config.num_layers == 0
		|| config.hidden_width == 0
		|| config.sequence_length == 0
		|| config.max_sequence_length == 0
		|| config.sequence_length > config.max_sequence_length
		|| (config.ffn_type != AnilmFfnType::Dense
			&& (config.moe_num_experts == 0 || config.moe_experts_per_token == 0))
		|| (config.ffn_type == AnilmFfnType::Hybrid && config.moe_every == 0)
		|| !config.moe_balance_rate.is_finite()
		|| !config.moe_aux_loss_alpha.is_finite()
		|| !config.moe_router_z_loss_beta.is_finite()
		|| !config.learning_rate.is_finite()
		|| config.learning_rate < 0.0
		|| config.batch_size == 0
		|| config.num_epochs == 0
		|| !config.temperature.is_finite()
		|| !config.top_p.is_finite()
		|| config.max_generation_length == 0
	{
		return Err(Error::invalid_argument("invalid ANILM prior configuration"));
	}
	Ok(())
}
