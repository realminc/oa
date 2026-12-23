//! `oa anilm train` — OARS tokenizer + Transformer prior training.

use std::{error::Error, path::PathBuf, rc::Rc};

use oa::ml::{Module, load_weights_on};
use serde_json::Value;

use super::{
	AnilmArgs, AnilmFfnType, AnilmPrior, AnilmPriorConfig, AnilmTokenizer, AnilmTokenizerConfig,
	ClipTextConfig,
	corpus::HumanMl3dDataset,
	training::{
		AnilmStage, AnilmTrainingConfig, AnilmValidation, PriorTrainingConfig, PriorValidationConfig,
		StageCheckpointConfig, TokenizerTrainingConfig, TokenizerValidationConfig, train_anilm,
		train_anilm_with_native_text_paths, train_anilm_with_validation,
	},
};

// ─── preset & JSON config resolution ─────────────────────────────────────────

pub(super) fn resolve_args(raw: &AnilmArgs) -> Result<AnilmArgs, Box<dyn Error>> {
	let defaults = AnilmArgs::default();
	let mut cfg = AnilmArgs::default();
	if !raw.preset.is_empty() {
		apply_preset(&mut cfg, &raw.preset)?;
	}
	if !raw.config.is_empty() {
		let bytes = std::fs::read(&raw.config)?;
		let json: Value = serde_json::from_slice(&bytes)?;
		apply_json_config(&mut cfg, &json)?;
	}
	overlay_cli_overrides(&mut cfg, raw, &defaults);
	Ok(cfg)
}

fn apply_preset(cfg: &mut AnilmArgs, name: &str) -> Result<(), Box<dyn Error>> {
	match name {
		"tiny" | "tiny-2m" => {
			cfg.tokenizer_width = 128;
			cfg.code_dim = 128;
			cfg.num_codes = 256;
			cfg.downsample_stages = 2;
			cfg.depth = 2;
			cfg.model_width = 128;
			cfg.num_heads = 4;
			cfg.num_layers = 4;
			cfg.hidden_width = 512;
			cfg.batch_size = 32;
			cfg.sequence_len = 64;
			cfg.prior_sequence_len = 64;
			cfg.tokenizer_epochs = 40;
			cfg.prior_epochs = 40;
			cfg.tokenizer_learning_rate = 3.0e-4;
			cfg.tokenizer_minimum_learning_rate = 3.0e-5;
			cfg.tokenizer_warmup_steps = 200;
			cfg.prior_learning_rate = 3.0e-4;
			cfg.prior_minimum_learning_rate = 3.0e-5;
			cfg.prior_warmup_steps = 200;
			cfg.cfg_dropout = 0.10;
			cfg.output = "var/model/dev/anilm/tiny_2m/tiny_2m.oam".into();
			cfg.checkpoint_directory = "var/model/dev/anilm/tiny_2m".into();
		}
		"small" | "demo-4m" | "cmp-4m" => {
			cfg.tokenizer_width = 192;
			cfg.code_dim = 192;
			cfg.num_codes = 256;
			cfg.downsample_stages = 2;
			cfg.depth = 2;
			cfg.model_width = 192;
			cfg.num_heads = 6;
			cfg.num_layers = 4;
			cfg.hidden_width = 768;
			cfg.batch_size = 32;
			cfg.sequence_len = 64;
			cfg.prior_sequence_len = 64;
			cfg.tokenizer_epochs = 185;
			cfg.prior_epochs = 138;
			cfg.steps_per_epoch = Some(100);
			cfg.tokenizer_learning_rate = 3.0e-4;
			cfg.tokenizer_minimum_learning_rate = 2.0e-5;
			cfg.tokenizer_warmup_steps = 300;
			cfg.prior_learning_rate = 2.0e-4;
			cfg.prior_minimum_learning_rate = 1.0e-5;
			cfg.prior_warmup_steps = 250;
			cfg.prior_weight_decay = 0.05;
			cfg.cfg_dropout = 0.10;
			cfg.prior_dropout = 0.10;
			cfg.output = "var/model/dev/anilm/cmp_anilm_4m/cmp_anilm_4m.oam".into();
			cfg.checkpoint_directory = "var/model/dev/anilm/cmp_anilm_4m".into();
		}
		"medium" | "medium-9m" | "medium-8m" => {
			cfg.tokenizer_width = 256;
			cfg.code_dim = 256;
			cfg.num_codes = 512;
			cfg.downsample_stages = 2;
			cfg.depth = 2;
			cfg.model_width = 256;
			cfg.num_heads = 8;
			cfg.num_layers = 6;
			cfg.hidden_width = 1024;
			cfg.batch_size = 32;
			cfg.sequence_len = 64;
			cfg.prior_sequence_len = 64;
			cfg.tokenizer_epochs = 40;
			cfg.prior_epochs = 40;
			cfg.tokenizer_learning_rate = 2.0e-4;
			cfg.tokenizer_minimum_learning_rate = 1.0e-5;
			cfg.tokenizer_warmup_steps = 500;
			cfg.prior_learning_rate = 1.5e-4;
			cfg.prior_minimum_learning_rate = 1.0e-5;
			cfg.prior_warmup_steps = 400;
			cfg.cfg_dropout = 0.10;
			cfg.output = "var/model/dev/anilm/medium_8m/medium_8m.oam".into();
			cfg.checkpoint_directory = "var/model/dev/anilm/medium_8m".into();
		}
		"large" | "default" => {}
		other => {
			return Err(argument_error(&format!(
				"unknown --preset {other:?}; expected tiny|small|cmp-4m|medium|medium-8m|large"
			)));
		}
	}
	cfg.preset = name.to_owned();
	Ok(())
}

fn apply_json_config(cfg: &mut AnilmArgs, json: &Value) -> Result<(), Box<dyn Error>> {
	let obj = json
		.as_object()
		.ok_or_else(|| argument_error("ANILM JSON config must be a JSON object"))?;
	if let Some(v) = obj.get("preset").and_then(Value::as_str) {
		apply_preset(cfg, v)?;
	}
	macro_rules! opt_str {
		($key:literal, $field:ident) => {
			if let Some(v) = obj.get($key).and_then(Value::as_str) {
				cfg.$field = v.to_owned();
			}
		};
	}
	macro_rules! opt_usize {
		($key:literal, $field:ident) => {
			if let Some(v) = obj.get($key).and_then(Value::as_u64) {
				cfg.$field = usize::try_from(v)?;
			}
		};
	}
	macro_rules! opt_u64 {
		($key:literal, $field:ident) => {
			if let Some(v) = obj.get($key).and_then(Value::as_u64) {
				cfg.$field = v;
			}
		};
	}
	macro_rules! opt_f32 {
		($key:literal, $field:ident) => {
			if let Some(v) = obj.get($key).and_then(Value::as_f64) {
				cfg.$field = v as f32;
			}
		};
	}
	macro_rules! opt_bool {
		($key:literal, $field:ident) => {
			if let Some(v) = obj.get($key).and_then(Value::as_bool) {
				cfg.$field = v;
			}
		};
	}
	opt_str!("dataset", dataset);
	opt_str!("split", split);
	opt_str!("val_split", validation_split);
	opt_str!("output", output);
	opt_str!("stage", stage);
	opt_str!("tokenizer_checkpoint", tokenizer_checkpoint);
	opt_str!("prior_checkpoint", prior_checkpoint);
	opt_str!("text_cache", text_cache);
	opt_str!("text_conditioning", text_conditioning);
	opt_str!("clip_text_model", clip_text_model);
	opt_str!("clip_merges", clip_merges);
	opt_str!("ffn_type", ffn_type);
	opt_str!("checkpoint_directory", checkpoint_directory);
	opt_u64!("seed", seed);
	opt_usize!("max_clips", max_clips);
	opt_usize!("val_batches", validation_batches);
	opt_u64!("tokenizer_epochs", tokenizer_epochs);
	opt_u64!("prior_epochs", prior_epochs);
	if let Some(v) = obj.get("steps_per_epoch").and_then(Value::as_u64) {
		cfg.steps_per_epoch = Some(v);
	}
	opt_usize!("batch_size", batch_size);
	opt_usize!("sequence_len", sequence_len);
	opt_usize!("prior_sequence_len", prior_sequence_len);
	opt_usize!("num_codes", num_codes);
	opt_usize!("tokenizer_width", tokenizer_width);
	opt_usize!("code_dim", code_dim);
	opt_usize!("downsample_stages", downsample_stages);
	opt_usize!("depth", depth);
	opt_f32!("commitment_beta", commitment_beta);
	opt_f32!("ema_decay", ema_decay);
	opt_f32!("ema_epsilon", ema_epsilon);
	opt_f32!("dead_threshold", dead_threshold);
	opt_usize!("model_width", model_width);
	opt_usize!("num_heads", num_heads);
	opt_usize!("num_layers", num_layers);
	opt_usize!("hidden_width", hidden_width);
	opt_usize!("max_sequence_len", max_sequence_len);
	opt_usize!("moe_num_experts", moe_num_experts);
	opt_usize!("moe_experts_per_token", moe_experts_per_token);
	opt_usize!("moe_every", moe_every);
	opt_f32!("moe_balance_rate", moe_balance_rate);
	opt_f32!("moe_aux_loss_alpha", moe_aux_loss_alpha);
	opt_f32!("moe_router_z_loss_beta", moe_router_z_loss_beta);
	opt_f32!("tokenizer_learning_rate", tokenizer_learning_rate);
	opt_f32!(
		"tokenizer_minimum_learning_rate",
		tokenizer_minimum_learning_rate
	);
	opt_u64!("tokenizer_warmup_steps", tokenizer_warmup_steps);
	opt_f32!("tokenizer_weight_decay", tokenizer_weight_decay);
	opt_f32!("prior_learning_rate", prior_learning_rate);
	opt_f32!("prior_minimum_learning_rate", prior_minimum_learning_rate);
	opt_u64!("prior_warmup_steps", prior_warmup_steps);
	opt_f32!("prior_weight_decay", prior_weight_decay);
	opt_f32!("cfg_dropout", cfg_dropout);
	opt_f32!("prior_dropout", prior_dropout);
	opt_str!("metrics_dir", metrics_dir);
	opt_u64!("checkpoint_save_every", checkpoint_save_every);
	opt_usize!("checkpoint_keep", checkpoint_keep);
	opt_bool!("no_checkpoint", no_checkpoint);
	opt_bool!("resume", resume);
	opt_bool!("restore_best", restore_best);
	Ok(())
}

fn overlay_cli_overrides(cfg: &mut AnilmArgs, raw: &AnilmArgs, defaults: &AnilmArgs) {
	macro_rules! override_if_changed {
		($($field:ident),* $(,)?) => {
			$(
				if raw.$field != defaults.$field {
					cfg.$field = raw.$field.clone();
				}
			)*
		};
	}
	override_if_changed!(
		op,
		stage,
		tokenizer_checkpoint,
		prior_checkpoint,
		text_cache,
		cfg_dropout,
		prior_dropout,
		metrics_dir,
		dataset,
		split,
		seed,
		validation_split,
		validation_batches,
		output,
		max_clips,
		tokenizer_epochs,
		prior_epochs,
		steps_per_epoch,
		batch_size,
		sequence_len,
		prior_sequence_len,
		num_codes,
		tokenizer_width,
		code_dim,
		downsample_stages,
		depth,
		commitment_beta,
		ema_decay,
		ema_epsilon,
		dead_threshold,
		model_width,
		num_heads,
		num_layers,
		hidden_width,
		max_sequence_len,
		ffn_type,
		moe_num_experts,
		moe_experts_per_token,
		moe_every,
		moe_balance_rate,
		moe_aux_loss_alpha,
		moe_router_z_loss_beta,
		text_conditioning,
		clip_text_model,
		clip_merges,
		tokenizer_learning_rate,
		tokenizer_minimum_learning_rate,
		tokenizer_warmup_steps,
		tokenizer_weight_decay,
		prior_learning_rate,
		prior_minimum_learning_rate,
		prior_warmup_steps,
		prior_weight_decay,
		checkpoint_directory,
		checkpoint_save_every,
		checkpoint_keep,
		no_checkpoint,
		resume,
		restore_best,
	);
}

// ─── train op ────────────────────────────────────────────────────────────────

pub(super) fn run(args: &AnilmArgs) -> Result<(), Box<dyn Error>> {
	let cfg = resolve_args(args)?;

	let stage = match cfg.stage.as_str() {
		"all" => AnilmStage::All,
		"tokenizer" => AnilmStage::TokenizerOnly,
		"prior" => AnilmStage::PriorOnly,
		other => {
			return Err(argument_error(&format!(
				"--stage must be all, tokenizer, or prior; got {other:?}"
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
	let use_text = match cfg.text_conditioning.as_str() {
		"clip" => true,
		"none" => false,
		other => {
			return Err(argument_error(&format!(
				"--text-conditioning must be clip or none; got {other:?}"
			)));
		}
	};
	if cfg.resume && cfg.no_checkpoint {
		return Err(argument_error("--resume conflicts with --no-checkpoint"));
	}
	let checkpoint_enabled = !cfg.no_checkpoint;

	let dataset_path = PathBuf::from(&cfg.dataset);
	let output_path = PathBuf::from(&cfg.output);
	let ckpt_dir = PathBuf::from(&cfg.checkpoint_directory);
	let clip_model = PathBuf::from(&cfg.clip_text_model);
	let clip_merges = PathBuf::from(&cfg.clip_merges);
	let text_cache_dir = (!cfg.text_cache.is_empty()).then(|| PathBuf::from(&cfg.text_cache));

	let dataset = HumanMl3dDataset::open_cmp(&dataset_path, &cfg.split, cfg.max_clips)?;
	let validation =
		match HumanMl3dDataset::open_cmp(&dataset_path, &cfg.validation_split, cfg.max_clips) {
			Ok(dataset) => Some(dataset),
			Err(error) => {
				eprintln!(
					"validation split '{}' unavailable; validation disabled: {error}",
					cfg.validation_split
				);
				None
			}
		};
	let runtime = oa::Runtime::new()?;
	oa::Runtime::set_default(runtime.clone());
	let native_text_assets = if use_text {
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
		Some((clip_model.clone(), merges))
	} else {
		None
	};
	let tokenizer = Rc::new(AnilmTokenizer::new_with_seed(
		AnilmTokenizerConfig {
			input_dim: dataset.feature_dim(),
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
	if !cfg.tokenizer_checkpoint.is_empty() {
		load_weights_on(
			&runtime,
			PathBuf::from(&cfg.tokenizer_checkpoint).as_path(),
			tokenizer.as_ref(),
		)?;
		println!(
			"  loaded pre-trained tokenizer weights from {}",
			cfg.tokenizer_checkpoint
		);
	}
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
		cfg.prior_dropout,
	)?);

	let tok_params: usize = tokenizer
		.all_parameters()?
		.iter()
		.map(|p| p.data().num_elements())
		.sum();
	let prior_params: usize = prior
		.all_parameters()?
		.iter()
		.map(|p| p.data().num_elements())
		.sum();
	let codebook_elems = cfg.num_codes * cfg.code_dim;

	println!("\ntrainanilm — OARS compiled-replay tokenizer + Transformer prior");
	if !cfg.preset.is_empty() {
		println!("  preset: {} · stage: {}", cfg.preset, cfg.stage);
	}
	println!(
		"  params: tokenizer {:.2}M (+{:.1}K codebook) · prior {:.2}M · total {:.2}M",
		tok_params as f64 / 1e6,
		codebook_elems as f64 / 1e3,
		prior_params as f64 / 1e6,
		(tok_params + codebook_elems + prior_params) as f64 / 1e6,
	);
	println!(
		"  data: {} · {} clips · {} frames · feature dim {}",
		dataset_path.display(),
		dataset.len(),
		dataset.total_frames(),
		dataset.feature_dim()
	);
	if let Some(validation) = validation.as_ref() {
		println!(
			"  validation: {} · {} clips · {} frames · max batches {}",
			cfg.validation_split,
			validation.len(),
			validation.total_frames(),
			if cfg.validation_batches == 0 {
				"all".to_owned()
			} else {
				cfg.validation_batches.to_string()
			}
		);
	}
	println!(
		"  tokenizer: {} epochs{} · batch {} · {} frames · {} codes · w={} d={}",
		cfg.tokenizer_epochs,
		if cfg.steps_per_epoch.unwrap_or(0) == 0 {
			String::new()
		} else {
			format!(" ({} steps cap)", cfg.steps_per_epoch.unwrap_or(0))
		},
		cfg.batch_size,
		cfg.sequence_len,
		cfg.num_codes,
		cfg.tokenizer_width,
		cfg.depth
	);
	println!(
		"    AdamW: lr {:.3e} → {:.3e} · warmup {} · weight decay {:.3e}",
		cfg.tokenizer_learning_rate,
		cfg.tokenizer_minimum_learning_rate,
		cfg.tokenizer_warmup_steps,
		cfg.tokenizer_weight_decay
	);
	println!(
		"  prior: {} epochs{} · batch {} · {} token pairs · d={} L={} H={} · text {} · cfg_drop {:.2}",
		cfg.prior_epochs,
		if cfg.steps_per_epoch.unwrap_or(0) == 0 {
			String::new()
		} else {
			format!(" ({} steps cap)", cfg.steps_per_epoch.unwrap_or(0))
		},
		cfg.batch_size,
		cfg
			.prior_sequence_len
			.checked_add(1)
			.ok_or_else(|| argument_error("prior sequence length overflows usize"))?,
		cfg.model_width,
		cfg.num_layers,
		cfg.num_heads,
		if text_feature_dim == 0 {
			"none"
		} else {
			"native CLIP"
		},
		if text_feature_dim == 0 {
			0.0
		} else {
			cfg.cfg_dropout
		}
	);
	println!(
		"    AdamW: lr {:.3e} → {:.3e} · warmup {} · weight decay {:.3e}",
		cfg.prior_learning_rate,
		cfg.prior_minimum_learning_rate,
		cfg.prior_warmup_steps,
		cfg.prior_weight_decay
	);
	if native_text_assets.is_some() {
		println!(
			"  CLIP: {} · merges {} · cache {}",
			clip_model.display(),
			clip_merges.display(),
			text_cache_dir
				.as_ref()
				.map_or_else(|| "disabled".to_owned(), |p| p.display().to_string())
		);
	}

	let run_stem = ckpt_dir
		.file_name()
		.map(|name| name.to_string_lossy().into_owned())
		.filter(|name| !name.is_empty())
		.unwrap_or_else(|| "anilm".to_owned());
	let stage_checkpoint = |model_name: &str| {
		checkpoint_enabled.then(|| StageCheckpointConfig {
			directory: ckpt_dir.clone(),
			model_name: model_name.to_owned(),
			context: String::new(),
			max_keep: cfg.checkpoint_keep,
			save_every: cfg.checkpoint_save_every,
			resume: cfg.resume,
			restore_best: cfg.restore_best,
			verbose: true,
		})
	};
	let prior_window_len = cfg
		.prior_sequence_len
		.checked_add(1)
		.ok_or_else(|| argument_error("prior window length overflows usize"))?;
	let metrics_dir = if cfg.metrics_dir.is_empty() {
		None
	} else {
		Some(PathBuf::from(&cfg.metrics_dir))
	};
	let training_config = AnilmTrainingConfig {
		tokenizer: TokenizerTrainingConfig {
			epochs: cfg.tokenizer_epochs,
			steps_per_epoch: cfg.steps_per_epoch.unwrap_or(0),
			batch_size: cfg.batch_size,
			sequence_len: cfg.sequence_len,
			learning_rate: cfg.tokenizer_learning_rate,
			minimum_learning_rate: cfg.tokenizer_minimum_learning_rate,
			warmup_steps: cfg.tokenizer_warmup_steps,
			weight_decay: cfg.tokenizer_weight_decay,
			shuffle_seed: cfg.seed,
			checkpoint: stage_checkpoint(&format!("{run_stem}_tokenizer")),
			metrics_path: metrics_dir.as_ref().map(|dir| dir.join("tokenizer.jsonl")),
			..TokenizerTrainingConfig::default()
		},
		prior: PriorTrainingConfig {
			epochs: cfg.prior_epochs,
			steps_per_epoch: cfg.steps_per_epoch.unwrap_or(0),
			batch_size: cfg.batch_size,
			window_len: prior_window_len,
			learning_rate: cfg.prior_learning_rate,
			minimum_learning_rate: cfg.prior_minimum_learning_rate,
			warmup_steps: cfg.prior_warmup_steps,
			weight_decay: cfg.prior_weight_decay,
			shuffle_seed: cfg.seed.wrapping_add(1),
			cfg_dropout: if text_feature_dim > 0 {
				cfg.cfg_dropout
			} else {
				0.0
			},
			residual_dropout: cfg.prior_dropout,
			checkpoint: stage_checkpoint(&format!("{run_stem}_prior")),
			metrics_path: metrics_dir.as_ref().map(|dir| dir.join("prior.jsonl")),
			..PriorTrainingConfig::default()
		},
		text_seed: cfg.seed,
		stage,
		text_cache_dir,
	};
	let validation_policy = validation.as_ref().map(|validation| AnilmValidation {
		dataset: validation,
		tokenizer: TokenizerValidationConfig {
			sequence_len: cfg.sequence_len,
			batch_size: cfg.batch_size,
			max_batches: cfg.validation_batches,
		},
		prior: PriorValidationConfig {
			window_len: prior_window_len,
			batch_size: cfg.batch_size,
			max_batches: cfg.validation_batches,
		},
	});
	let report = if let Some((clip_model_path, clip_merges_bytes)) = native_text_assets {
		train_anilm_with_native_text_paths(
			&runtime,
			&dataset,
			validation_policy,
			tokenizer,
			prior,
			&clip_model_path,
			&clip_merges_bytes,
			training_config,
		)?
	} else {
		match validation_policy {
			Some(validation) => train_anilm_with_validation(
				&runtime,
				&dataset,
				validation,
				tokenizer,
				prior,
				training_config,
			)?,
			None => train_anilm(&runtime, &dataset, tokenizer, prior, training_config)?,
		}
	};
	if stage != AnilmStage::TokenizerOnly {
		if let Some(parent) = output_path.parent() {
			std::fs::create_dir_all(parent)?;
		}
		report.model.save_bundle(&output_path)?;
	}
	println!(
		"\nANILM complete: {} tokens · tokenizer {:.6} → {:.6} · prior {:.6} → {:.6}",
		report.corpus_tokens,
		report.tokenizer.initial_reconstruction_loss,
		report.tokenizer.final_reconstruction_loss,
		report.prior.initial_loss,
		report.prior.final_loss
	);
	if report.tokenizer.resumed_from_step > 0 || report.prior.resumed_from_step > 0 {
		println!(
			"  resumed: tokenizer step {} · prior step {}",
			report.tokenizer.resumed_from_step, report.prior.resumed_from_step
		);
	}
	if let Some(validation) = report.tokenizer.validation {
		println!(
			"  tokenizer validation: loss {:.6} · velocity {:.6} · MPJPE {:.3} cm · contact {:.2}% · foot skate {:.3} cm/frame · codes {}/{} · perplexity {:.2}",
			validation.reconstruction_loss,
			validation.velocity_loss,
			validation.mpjpe_cm,
			validation.contact_accuracy * 100.0,
			validation.foot_skate_cm_per_frame,
			validation.live_codes,
			cfg.num_codes,
			validation.codebook_perplexity,
		);
	}
	if let Some(validation) = report.prior.validation {
		println!(
			"  prior validation: loss {:.6} · perplexity {:.3} · token accuracy {:.2}% · EOS accuracy {:.2}%",
			validation.loss,
			validation.perplexity,
			validation.token_accuracy * 100.0,
			validation.eos_accuracy * 100.0,
		);
	}
	if stage != AnilmStage::TokenizerOnly {
		println!("saved {}", output_path.display());
	}
	Ok(())
}

fn argument_error(message: &str) -> Box<dyn Error> {
	std::io::Error::new(std::io::ErrorKind::InvalidInput, message).into()
}
