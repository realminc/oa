//! `oa anilm bundle`: assemble a deployable `Anilm.oam` product bundle from
//! trained stage checkpoints without running a training pipeline.
//!
//! Checkpoint files are loaded through the weights path so optimizer and
//! runstate blocks are ignored; the bundle records only module weights, the
//! pinned CLIP tower, and the architecture payload [`Anilm::load_bundle`]
//! validates.

use std::{error::Error, path::PathBuf, rc::Rc};

use oa::{Runtime, ml::load_weights_on};

use super::{
	Anilm, AnilmArgs, AnilmFfnType, AnilmPrior, AnilmPriorConfig, AnilmTokenizer,
	AnilmTokenizerConfig,
	clip::{ClipText, ClipTextConfig},
};

fn argument_error(message: &str) -> Box<dyn Error> {
	oa::Error::invalid_argument(message).into()
}

pub(super) fn run(args: &AnilmArgs) -> Result<(), Box<dyn Error>> {
	let cfg = super::train::resolve_args(args)?;
	if cfg.tokenizer_checkpoint.is_empty() {
		return Err(argument_error("bundle requires --tokenizer-ckpt"));
	}
	if cfg.prior_checkpoint.is_empty() {
		return Err(argument_error("bundle requires --prior-ckpt"));
	}
	let use_text = match cfg.text_conditioning.as_str() {
		"clip" => true,
		"none" | "unconditional" => false,
		other => {
			return Err(argument_error(&format!(
				"--text must be clip, none, or unconditional; got {other:?}"
			)));
		}
	};
	let ffn_type = match cfg.ffn_type.as_str() {
		"dense" => AnilmFfnType::Dense,
		"moe" => AnilmFfnType::Moe,
		"hybrid" => AnilmFfnType::Hybrid,
		other => {
			return Err(argument_error(&format!(
				"--lm-ffn-type must be dense, moe, or hybrid; got {other:?}"
			)));
		}
	};
	let runtime = Runtime::new()?;
	Runtime::set_default(runtime.clone());

	let tokenizer = Rc::new(AnilmTokenizer::new_with_seed(
		AnilmTokenizerConfig {
			input_dim: AnilmTokenizerConfig::default().input_dim,
			width: cfg.tokenizer_width,
			code_dim: cfg.code_dim,
			num_codes: cfg.num_codes,
			downsample_stages: cfg.downsample_stages,
			depth: cfg.depth,
			commitment_beta: cfg.commitment_beta,
			ema_decay: cfg.ema_decay,
			ema_epsilon: cfg.ema_epsilon,
			dead_threshold: cfg.dead_threshold,
		},
		cfg.seed,
	)?);
	load_weights_on(
		&runtime,
		PathBuf::from(&cfg.tokenizer_checkpoint).as_path(),
		tokenizer.as_ref(),
	)?;

	let text_feature_dim = if use_text {
		ClipTextConfig::default().projection_dim
	} else {
		0
	};
	let mut prior_config = AnilmPriorConfig {
		model_width: cfg.model_width,
		num_heads: cfg.num_heads,
		num_layers: cfg.num_layers,
		hidden_width: cfg.hidden_width,
		text_feature_dim,
		ffn_type,
		moe_num_experts: cfg.moe_num_experts,
		moe_experts_per_token: cfg.moe_experts_per_token,
		moe_every: cfg.moe_every,
		moe_balance_rate: cfg.moe_balance_rate,
		moe_aux_loss_alpha: cfg.moe_aux_loss_alpha,
		moe_router_z_loss_beta: cfg.moe_router_z_loss_beta,
		batch_size: cfg.batch_size,
		sequence_length: cfg
			.prior_sequence_len
			.checked_add(1 + usize::from(text_feature_dim > 0))
			.ok_or_else(|| argument_error("prior sequence length overflows usize"))?,
		max_sequence_length: cfg.max_sequence_len,
		learning_rate: cfg.prior_learning_rate,
		num_epochs: usize::try_from(cfg.prior_epochs)
			.map_err(|_| argument_error("prior epoch count exceeds usize"))?,
		..AnilmPriorConfig::default()
	};
	prior_config.sync_vocab(cfg.num_codes)?;
	let prior = Rc::new(AnilmPrior::new_with_seed_and_dropout_on(
		&runtime,
		prior_config,
		cfg.seed.wrapping_add(1),
		0.0,
	)?);
	load_weights_on(
		&runtime,
		PathBuf::from(&cfg.prior_checkpoint).as_path(),
		prior.as_ref(),
	)?;

	let model = if use_text {
		let clip_model = PathBuf::from(&cfg.clip_text_model);
		let clip_merges = PathBuf::from(&cfg.clip_merges);
		if !clip_model.is_file() {
			return Err(argument_error(&format!(
				"CLIP text model not found at {} (run `python3 tool/anilm_stage.py --clip` or pass --unconditional)",
				clip_model.display()
			)));
		}
		let merges = std::fs::read(&clip_merges).map_err(|err| {
			argument_error(&format!(
				"CLIP merges not found at {} ({err})",
				clip_merges.display()
			))
		})?;
		let clip_text = Rc::new(ClipText::load_model_on(&runtime, &clip_model)?);
		Anilm::new_from_native_text_parts(tokenizer, prior, clip_text, &merges)?
	} else {
		Anilm::new_from_parts(tokenizer, prior)?
	};

	let output_path = PathBuf::from(&cfg.output);
	if let Some(parent) = output_path.parent() {
		std::fs::create_dir_all(parent)?;
	}
	model.save_bundle(&output_path)?;
	let bytes = std::fs::metadata(&output_path)
		.map(|m| m.len())
		.unwrap_or(0);
	println!(
		"anilmbundle — wrote {} ({:.1} MiB) from {} + {}",
		output_path.display(),
		bytes as f64 / (1024.0 * 1024.0),
		cfg.tokenizer_checkpoint,
		cfg.prior_checkpoint,
	);
	Ok(())
}
