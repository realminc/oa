//! End-to-end HumanML3D ANILM training orchestration.

use std::{
	collections::BTreeMap,
	fs,
	path::{Path, PathBuf},
	rc::Rc,
};

use crate::anilm::corpus::HumanMl3dDataset;
use oa::{Error, Matrix, Result, Runtime};

use super::{
	PriorConditioning, PriorTrainingConfig, PriorTrainingReport, PriorValidation,
	PriorValidationConfig, TokenizerTrainingConfig, TokenizerTrainingReport, TokenizerValidation,
	TokenizerValidationConfig, train_prior_with_validation, train_tokenizer_with_validation,
};
use crate::anilm::{Anilm, AnilmPrior, AnilmTokenizer, ClipText, ClipTextConfig, ClipTokenizer};

/// Which stage(s) of the two-stage ANILM pipeline to run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AnilmStage {
	/// Train tokenizer, tokenize corpus, train prior, and compose the bundle.
	#[default]
	All,
	/// Train and checkpoint only the temporal VQ-VAE tokenizer.
	TokenizerOnly,
	/// Skip tokenizer training (using the provided or resumed tokenizer) and train the prior.
	PriorOnly,
}

/// Stage policies for one complete tokenizer-then-prior ANILM run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnilmTrainingConfig {
	/// Temporal VQ-VAE stage policy.
	pub tokenizer: TokenizerTrainingConfig,
	/// Autoregressive prior stage policy.
	pub prior: PriorTrainingConfig,
	/// Caption selection seed for cached text features.
	pub text_seed: u64,
	/// Pipeline stage(s) to execute.
	pub stage: AnilmStage,
	/// Optional directory for caching baked native CLIP caption embeddings on disk.
	pub text_cache_dir: Option<PathBuf>,
}

/// Evidence and resulting product model from one complete ANILM run.
pub struct AnilmTrainingReport {
	/// Trained composed model. Save this with [`Anilm::save_bundle`].
	pub model: Anilm,
	/// Tokenizer-stage timing and loss evidence.
	pub tokenizer: TokenizerTrainingReport,
	/// Prior-stage timing and loss evidence.
	pub prior: PriorTrainingReport,
	/// Number of motion tokens used to construct prior windows.
	pub corpus_tokens: usize,
}

/// Borrowed held-out dataset and per-stage evaluation policy.
#[derive(Clone, Copy)]
pub struct AnilmValidation<'data> {
	/// HumanML3D validation split.
	pub dataset: &'data HumanMl3dDataset,
	/// Tokenizer validation geometry and batch limit.
	pub tokenizer: TokenizerValidationConfig,
	/// Prior validation geometry and batch limit.
	pub prior: PriorValidationConfig,
}

/// Tokenize every eligible normalized dataset clip with one trained tokenizer.
///
/// Clips are grouped by exact frame length and executed in batches of up to 32
/// without zero-padding, preserving bit-exact equivalence to single-clip
/// tokenization while eliminating thousands of CPU↔GPU roundtrips.
///
/// Clips shorter than one downsample interval are rejected because silently
/// dropping a dataset row here would break caption/conditioning alignment.
/// Callers with mixed corpora should filter short clips before calling this
/// function (see [`tokenize_eligible_clips`]).
///
/// # Errors
///
/// Returns an error for feature-width mismatch, a short/malformed clip,
/// allocation, tokenizer execution, synchronization, or readback failure.
pub fn tokenize_corpus(
	runtime: &Runtime,
	tokenizer: &AnilmTokenizer,
	dataset: &HumanMl3dDataset,
) -> Result<Vec<Vec<i32>>> {
	if dataset.feature_dim() != tokenizer.config().input_dim {
		return Err(Error::invalid_argument(
			"HumanML3D feature width does not match the ANILM tokenizer",
		));
	}
	let indices: Vec<usize> = (0..dataset.len()).collect();
	tokenize_dataset_indices(runtime, tokenizer, dataset, &indices)
}

fn tokenize_dataset_indices(
	runtime: &Runtime,
	tokenizer: &AnilmTokenizer,
	dataset: &HumanMl3dDataset,
	indices: &[usize],
) -> Result<Vec<Vec<i32>>> {
	let factor = tokenizer.downsample_factor();
	let feature_dim = tokenizer.config().input_dim;
	let mut by_length: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
	for (out_pos, &clip_index) in indices.iter().enumerate() {
		let frames = dataset
			.clip_frames(clip_index)
			.ok_or_else(|| Error::internal("HumanML3D dataset lost a clip frame count"))?;
		if frames < factor {
			return Err(Error::invalid_argument(format!(
				"HumanML3D clip {clip_index} is shorter than one tokenizer downsample interval"
			)));
		}
		by_length
			.entry(frames)
			.or_default()
			.push((out_pos, clip_index));
	}
	let mut sequences = vec![Vec::new(); indices.len()];
	const MAX_BATCH: usize = 32;
	for (frames, bucket) in by_length {
		let tokens_per_clip = frames / factor;
		let clip_values = frames
			.checked_mul(feature_dim)
			.ok_or_else(|| Error::resource_exhausted("ANILM tokenization clip size overflows usize"))?;
		for chunk in bucket.chunks(MAX_BATCH) {
			let batch = chunk.len();
			let mut host = Vec::with_capacity(batch * clip_values);
			for &(_, clip_index) in chunk {
				let features = dataset
					.clip_data(clip_index)
					.ok_or_else(|| Error::internal("HumanML3D dataset lost a clip value buffer"))?;
				host.extend_from_slice(features);
			}
			let input = Matrix::new_from_slice_on(runtime, [batch, frames, feature_dim], &host)?;
			let mut levels = tokenizer.tokenize(&input)?;
			let tokens = levels
				.pop()
				.ok_or_else(|| Error::internal("ANILM tokenizer returned no code level"))?;
			if !levels.is_empty() {
				return Err(Error::failed_precondition(
					"ANILM workflow currently requires the donor single-level tokenizer",
				));
			}
			let all_tokens = tokens.read::<i32>()?;
			let expected = batch * tokens_per_clip;
			if all_tokens.len() != expected {
				return Err(Error::internal(
					"ANILM batched tokenization returned an unexpected token count",
				));
			}
			for (row, &(out_pos, _)) in chunk.iter().enumerate() {
				let start = row * tokens_per_clip;
				sequences[out_pos] = all_tokens[start..start + tokens_per_clip].to_vec();
			}
		}
	}
	Ok(sequences)
}

/// Train tokenizer and prior stages over one HumanML3D dataset, then compose
/// the independently trainable children into one product-level ANILM model.
///
/// A prior with `text_feature_dim == 0` is unconditional. A conditioned prior
/// requires the dataset's validated `oa_clip_text_v1` rows and preserves the
/// manifest model identity in the resulting bundle.
///
/// # Errors
///
/// Returns an error from either stage, token-corpus construction, cached text
/// contract validation, product ownership composition, or count overflow.
pub fn train_anilm(
	runtime: &Runtime,
	dataset: &HumanMl3dDataset,
	tokenizer: Rc<AnilmTokenizer>,
	prior: Rc<AnilmPrior>,
	config: AnilmTrainingConfig,
) -> Result<AnilmTrainingReport> {
	train_anilm_impl(runtime, dataset, tokenizer, prior, None, None, config)
}

/// Train both ANILM stages while evaluating a held-out HumanML3D split at every
/// completed stage epoch.
///
/// Tokenizer validation observes motion reconstruction directly. After that
/// stage is complete, the same frozen tokenizer creates both train and held-out
/// token corpora so prior validation cannot drift to a different vocabulary.
///
/// # Errors
///
/// Returns the same errors as [`train_anilm`], plus held-out split, tokenization,
/// conditioning, evaluation, or callback failures.
pub fn train_anilm_with_validation(
	runtime: &Runtime,
	dataset: &HumanMl3dDataset,
	validation: AnilmValidation<'_>,
	tokenizer: Rc<AnilmTokenizer>,
	prior: Rc<AnilmPrior>,
	config: AnilmTrainingConfig,
) -> Result<AnilmTrainingReport> {
	train_anilm_impl(
		runtime,
		dataset,
		tokenizer,
		prior,
		Some(validation),
		None,
		config,
	)
}

/// Train both ANILM stages with native frozen CLIP caption features and embed
/// the text tower plus exact BPE merge asset in the resulting product bundle.
///
/// Caption features are baked in memory in deterministic dataset/caption order,
/// so this route does not require a pre-existing `text_feats` cache. Optional
/// held-out data uses the identical frozen encoder and tokenizer asset.
///
/// # Errors
///
/// Returns the same errors as [`train_anilm_with_validation`], plus CLIP model,
/// merge-table, caption tokenization/encoding, projection-width, or native
/// product-composition failures.
#[allow(
	clippy::too_many_arguments,
	reason = "the stage owners, frozen text owner, data, and policy stay explicit"
)]
pub fn train_anilm_with_native_text(
	runtime: &Runtime,
	dataset: &HumanMl3dDataset,
	validation: Option<AnilmValidation<'_>>,
	tokenizer: Rc<AnilmTokenizer>,
	prior: Rc<AnilmPrior>,
	clip_text: Rc<ClipText>,
	clip_merges: &[u8],
	config: AnilmTrainingConfig,
) -> Result<AnilmTrainingReport> {
	train_anilm_impl(
		runtime,
		dataset,
		tokenizer,
		prior,
		validation,
		Some(NativeText::Loaded {
			model: clip_text,
			merges: clip_merges,
		}),
		config,
	)
}

/// Train both ANILM stages with native frozen CLIP caption features loaded on
/// demand from disk paths, caching baked embeddings and unloading CLIP during
/// training so GPU VRAM is freed for tokenizer and prior replay.
#[allow(
	clippy::too_many_arguments,
	reason = "the stage owners, native asset paths, data, and policy stay explicit"
)]
pub fn train_anilm_with_native_text_paths(
	runtime: &Runtime,
	dataset: &HumanMl3dDataset,
	validation: Option<AnilmValidation<'_>>,
	tokenizer: Rc<AnilmTokenizer>,
	prior: Rc<AnilmPrior>,
	clip_model_path: &Path,
	clip_merges: &[u8],
	config: AnilmTrainingConfig,
) -> Result<AnilmTrainingReport> {
	train_anilm_impl(
		runtime,
		dataset,
		tokenizer,
		prior,
		validation,
		Some(NativeText::Paths {
			model_path: clip_model_path,
			merges: clip_merges,
		}),
		config,
	)
}

enum NativeText<'asset> {
	Loaded {
		model: Rc<ClipText>,
		merges: &'asset [u8],
	},
	Paths {
		model_path: &'asset Path,
		merges: &'asset [u8],
	},
}

impl<'asset> NativeText<'asset> {
	fn merges(&self) -> &'asset [u8] {
		match self {
			Self::Loaded { merges, .. } | Self::Paths { merges, .. } => merges,
		}
	}
}

fn train_anilm_impl(
	runtime: &Runtime,
	dataset: &HumanMl3dDataset,
	tokenizer: Rc<AnilmTokenizer>,
	prior: Rc<AnilmPrior>,
	validation: Option<AnilmValidation<'_>>,
	native_text: Option<NativeText<'_>>,
	config: AnilmTrainingConfig,
) -> Result<AnilmTrainingReport> {
	if dataset.feature_dim() != tokenizer.config().input_dim {
		return Err(Error::invalid_argument(
			"HumanML3D feature width does not match the ANILM tokenizer",
		));
	}
	if tokenizer.config().num_codes != prior.config().num_codes {
		return Err(Error::invalid_argument(
			"ANILM tokenizer and prior code counts do not match",
		));
	}
	if prior.config().text_feature_dim == 0 && native_text.is_some() {
		return Err(Error::invalid_argument(
			"native CLIP training requires a conditioned ANILM prior",
		));
	}
	if let Some(NativeText::Loaded { model, .. }) = native_text.as_ref() {
		if model.config().projection_dim != prior.config().text_feature_dim {
			return Err(Error::invalid_argument(
				"native CLIP projection width does not match the ANILM prior",
			));
		}
		if *model.config() != ClipTextConfig::default() {
			return Err(Error::invalid_argument(
				"native ANILM training requires the pinned CLIP ViT-L/14 configuration",
			));
		}
	}
	let native_tokenizer = native_text
		.as_ref()
		.map(|native| {
			let mut tokenizer = ClipTokenizer::new();
			tokenizer.load_merges(native.merges())?;
			Ok::<_, Error>(tokenizer)
		})
		.transpose()?;

	// Filter clips shorter than one tokenizer downsample interval once up front
	// so motion tensors, token sequences, and captions remain 100% aligned.
	let factor = tokenizer.downsample_factor();
	let eligible_train: Vec<usize> = (0..dataset.len())
		.filter(|&index| {
			dataset
				.clip_frames(index)
				.is_some_and(|frames| frames >= factor)
		})
		.collect();
	if eligible_train.is_empty() {
		return Err(Error::invalid_argument(
			"HumanML3D training split has no clips at least one downsample interval long",
		));
	}
	let skipped_train = dataset.len() - eligible_train.len();
	if skipped_train > 0 {
		eprintln!(
			"  filtered {skipped_train} short train clip(s) (< {factor} frames); {} clips retained",
			eligible_train.len()
		);
	}
	let eligible_val: Option<Vec<usize>> = validation.map(|spec| {
		let indices: Vec<usize> = (0..spec.dataset.len())
			.filter(|&index| {
				spec
					.dataset
					.clip_frames(index)
					.is_some_and(|frames| frames >= factor)
			})
			.collect();
		let skipped = spec.dataset.len() - indices.len();
		if skipped > 0 {
			eprintln!(
				"  filtered {skipped} short val clip(s) (< {factor} frames); {} clips retained",
				indices.len()
			);
		}
		indices
	});

	let clips = eligible_train
		.iter()
		.map(|&index| {
			dataset.clip_data(index).ok_or_else(|| {
				Error::internal("HumanML3D dataset lost a clip inside its advertised length")
			})
		})
		.collect::<Result<Vec<_>>>()?;

	let (text_features, validation_text_features) =
		if config.stage == AnilmStage::TokenizerOnly || prior.config().text_feature_dim == 0 {
			(None, None)
		} else if let Some(native) = native_text.as_ref() {
			let clip_tok = native_tokenizer
				.as_ref()
				.ok_or_else(|| Error::internal("native CLIP tokenizer was not constructed"))?;
			let cache_dir = config.text_cache_dir.as_deref();
			let train_feats = load_or_bake_captions(
				runtime,
				dataset,
				&eligible_train,
				native,
				clip_tok,
				cache_dir,
				"train",
				prior.config().text_feature_dim,
			)?;
			let val_feats = match (validation, eligible_val.as_deref()) {
				(Some(spec), Some(val_indices)) if !val_indices.is_empty() => Some(load_or_bake_captions(
					runtime,
					spec.dataset,
					val_indices,
					native,
					clip_tok,
					cache_dir,
					"val",
					prior.config().text_feature_dim,
				)?),
				_ => None,
			};
			(Some(train_feats), val_feats)
		} else {
			let train_feats = cached_conditioning_rows(dataset, &eligible_train, &prior)?;
			let val_feats = match (validation, eligible_val.as_deref()) {
				(Some(spec), Some(val_indices)) if !val_indices.is_empty() => {
					if spec.dataset.text_feature_model() != dataset.text_feature_model() {
						return Err(Error::invalid_argument(
							"training and validation text encoder identities differ",
						));
					}
					Some(cached_conditioning_rows(spec.dataset, val_indices, &prior)?)
				}
				_ => None,
			};
			(Some(train_feats), val_feats)
		};

	let tokenizer_report = if config.stage == AnilmStage::PriorOnly {
		TokenizerTrainingReport {
			steps: 0,
			steps_per_epoch: 0,
			initial_reconstruction_loss: 0.0,
			final_reconstruction_loss: 0.0,
			mean_reconstruction_loss: 0.0,
			wall_seconds: 0.0,
			gpu_mean_ms: 0.0,
			gpu_median_ms: 0.0,
			gpu_p95_ms: 0.0,
			ema_steps: tokenizer.rvq().level(0).map_or(0, |level| level.ema_step()),
			resumed_from_step: 0,
			capture_fallbacks: 0,
			validation: None,
		}
	} else {
		train_tokenizer_with_validation(
			runtime,
			&tokenizer,
			&clips,
			validation.map(|specification| TokenizerValidation {
				dataset: specification.dataset,
				config: specification.tokenizer,
			}),
			config.tokenizer,
		)?
	};

	let (corpus_tokens, prior_report) = if config.stage == AnilmStage::TokenizerOnly {
		(
			0,
			PriorTrainingReport {
				steps: 0,
				steps_per_epoch: 0,
				initial_loss: 0.0,
				final_loss: 0.0,
				mean_loss: 0.0,
				wall_seconds: 0.0,
				gpu_mean_ms: 0.0,
				gpu_median_ms: 0.0,
				gpu_p95_ms: 0.0,
				resumed_from_step: 0,
				capture_fallbacks: 0,
				validation: None,
			},
		)
	} else {
		let sequences = tokenize_dataset_indices(runtime, &tokenizer, dataset, &eligible_train)?;
		let validation_sequences = match (validation, eligible_val.as_deref()) {
			(Some(specification), Some(val_indices)) if !val_indices.is_empty() => Some(
				tokenize_dataset_indices(runtime, &tokenizer, specification.dataset, val_indices)?,
			),
			_ => None,
		};
		let corpus_tokens = sequences.iter().try_fold(0_usize, |total, sequence| {
			total
				.checked_add(sequence.len())
				.ok_or_else(|| Error::resource_exhausted("ANILM token corpus size overflows usize"))
		})?;
		let conditioning = text_features.as_deref().map(|rows| PriorConditioning {
			by_sequence: rows,
			feature_dim: prior.config().text_feature_dim,
			seed: config.text_seed,
		});
		let prior_validation = match (validation, validation_sequences.as_deref()) {
			(Some(specification), Some(validation_sequences)) => Some(PriorValidation {
				sequences: validation_sequences,
				conditioning: validation_text_features
					.as_deref()
					.map(|rows| PriorConditioning {
						by_sequence: rows,
						feature_dim: prior.config().text_feature_dim,
						seed: config.text_seed,
					}),
				config: specification.prior,
			}),
			_ => None,
		};
		let report = train_prior_with_validation(
			runtime,
			&prior,
			&sequences,
			conditioning,
			prior_validation,
			config.prior,
		)?;
		(corpus_tokens, report)
	};

	let model = if prior.config().text_feature_dim == 0 {
		Anilm::new_from_parts(tokenizer, prior)?
	} else if let Some(native) = native_text {
		let (clip_model, merges) = match native {
			NativeText::Loaded { model, merges } => (model, merges),
			NativeText::Paths { model_path, merges } => (
				Rc::new(ClipText::load_model_on(runtime, model_path)?),
				merges,
			),
		};
		Anilm::new_from_native_text_parts(tokenizer, prior, clip_model, merges)?
	} else {
		Anilm::new_from_external_text_parts(
			tokenizer,
			prior,
			dataset
				.text_feature_model()
				.ok_or_else(|| Error::internal("validated text model identity was lost"))?,
		)?
	};
	Ok(AnilmTrainingReport {
		model,
		tokenizer: tokenizer_report,
		prior: prior_report,
		corpus_tokens,
	})
}

const CLIP_CACHE_MAGIC: &[u8; 8] = b"OACLIPC1";

#[allow(clippy::too_many_arguments)]
fn load_or_bake_captions(
	runtime: &Runtime,
	dataset: &HumanMl3dDataset,
	indices: &[usize],
	native: &NativeText<'_>,
	tokenizer: &ClipTokenizer,
	cache_dir: Option<&Path>,
	split_tag: &str,
	expected_dim: usize,
) -> Result<Vec<Vec<f32>>> {
	let signature = caption_corpus_signature(dataset, indices, expected_dim)?;
	let cache_path = cache_dir.map(|dir| {
		dir.join(format!(
			"clip_{split_tag}_{}_{:016x}.bin",
			indices.len(),
			signature
		))
	});
	if let Some(path) = cache_path.as_deref()
		&& path.is_file()
		&& let Ok(Some(cached)) = read_clip_cache(path, signature, indices.len(), expected_dim)
	{
		println!(
			"  CLIP cache hit ({split_tag}): {} clips loaded from {}",
			indices.len(),
			path.display()
		);
		return Ok(cached);
	}
	let loaded_temp;
	let clip_model: &ClipText = match native {
		NativeText::Loaded { model, .. } => model,
		NativeText::Paths { model_path, .. } => {
			loaded_temp = ClipText::load_model_on(runtime, model_path)?;
			if loaded_temp.config().projection_dim != expected_dim
				|| *loaded_temp.config() != ClipTextConfig::default()
			{
				return Err(Error::invalid_argument(
					"native CLIP model does not match the pinned ViT-L/14 prior contract",
				));
			}
			&loaded_temp
		}
	};
	println!(
		"  baking native CLIP captions ({split_tag}, {} clips)...",
		indices.len()
	);
	let rows = encode_caption_rows(dataset, indices, clip_model, tokenizer)?;
	if let Some(path) = cache_path.as_deref() {
		if let Some(parent) = path.parent() {
			let _ = fs::create_dir_all(parent);
		}
		write_clip_cache(path, signature, expected_dim, &rows)?;
		println!("  saved CLIP caption cache → {}", path.display());
	}
	Ok(rows)
}

fn caption_corpus_signature(
	dataset: &HumanMl3dDataset,
	indices: &[usize],
	feature_dim: usize,
) -> Result<u64> {
	let mut hash = 0xcbf2_9ce4_8422_2325_u64;
	let mix = |h: &mut u64, bytes: &[u8]| {
		for &b in bytes {
			*h ^= u64::from(b);
			*h = h.wrapping_mul(0x0100_0000_01b3);
		}
	};
	mix(&mut hash, &(feature_dim as u64).to_le_bytes());
	mix(&mut hash, &(indices.len() as u64).to_le_bytes());
	for &index in indices {
		let id = dataset
			.clip_id(index)
			.ok_or_else(|| Error::internal("HumanML3D dataset lost clip id"))?;
		let captions = dataset
			.clip_captions(index)
			.ok_or_else(|| Error::internal("HumanML3D dataset lost clip captions"))?;
		mix(&mut hash, id.as_bytes());
		mix(&mut hash, b"\0");
		mix(&mut hash, &(captions.len() as u64).to_le_bytes());
		for cap in captions {
			mix(&mut hash, cap.text.as_bytes());
			mix(&mut hash, b"\0");
		}
	}
	Ok(hash)
}

fn write_clip_cache(
	path: &Path,
	signature: u64,
	feature_dim: usize,
	rows: &[Vec<f32>],
) -> Result<()> {
	let total_floats: usize = rows.iter().map(Vec::len).sum();
	let mut bytes = Vec::with_capacity(8 + 8 + 8 + 8 + rows.len() * 4 + total_floats * 4);
	bytes.extend_from_slice(CLIP_CACHE_MAGIC);
	bytes.extend_from_slice(&signature.to_le_bytes());
	bytes.extend_from_slice(&(feature_dim as u64).to_le_bytes());
	bytes.extend_from_slice(&(rows.len() as u64).to_le_bytes());
	for row in rows {
		let captions = u32::try_from(row.len() / feature_dim)
			.map_err(|_| Error::resource_exhausted("caption count exceeds u32"))?;
		bytes.extend_from_slice(&captions.to_le_bytes());
	}
	for row in rows {
		for &v in row {
			bytes.extend_from_slice(&v.to_le_bytes());
		}
	}
	let tmp = path.with_extension("bin.tmp");
	fs::write(&tmp, &bytes).map_err(|source| Error::io("write CLIP caption cache", source))?;
	fs::rename(&tmp, path).map_err(|source| Error::io("commit CLIP caption cache", source))?;
	Ok(())
}

fn read_clip_cache(
	path: &Path,
	expected_signature: u64,
	expected_clips: usize,
	expected_dim: usize,
) -> Result<Option<Vec<Vec<f32>>>> {
	let bytes = fs::read(path).map_err(|source| Error::io("read CLIP caption cache", source))?;
	if bytes.len() < 32 || &bytes[..8] != CLIP_CACHE_MAGIC {
		return Ok(None);
	}
	let sig = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
	let dim = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
	let clip_count = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
	if sig != expected_signature || dim != expected_dim || clip_count != expected_clips {
		return Ok(None);
	}
	let counts_end = 32 + clip_count * 4;
	if bytes.len() < counts_end {
		return Ok(None);
	}
	let mut counts = Vec::with_capacity(clip_count);
	let mut total_floats = 0_usize;
	let (count_words, _) = bytes[32..counts_end].as_chunks::<4>();
	for &chunk in count_words {
		let c = u32::from_le_bytes(chunk) as usize;
		counts.push(c);
		total_floats = total_floats
			.checked_add(c * dim)
			.ok_or_else(|| Error::data_loss("CLIP cache float count overflow"))?;
	}
	if bytes.len() != counts_end + total_floats * 4 {
		return Ok(None);
	}
	let mut offset = counts_end;
	let mut rows = Vec::with_capacity(clip_count);
	for c in counts {
		let count = c * dim;
		let end = offset + count * 4;
		let mut values = Vec::with_capacity(count);
		let (value_words, _) = bytes[offset..end].as_chunks::<4>();
		for &word in value_words {
			values.push(f32::from_le_bytes(word));
		}
		rows.push(values);
		offset = end;
	}
	Ok(Some(rows))
}

fn encode_caption_rows(
	dataset: &HumanMl3dDataset,
	indices: &[usize],
	clip_text: &ClipText,
	tokenizer: &ClipTokenizer,
) -> Result<Vec<Vec<f32>>> {
	let mut counts = Vec::with_capacity(indices.len());
	let mut prompts = Vec::new();
	for &index in indices {
		let captions = dataset
			.clip_captions(index)
			.ok_or_else(|| Error::internal("HumanML3D dataset lost clip captions"))?;
		if captions.is_empty() {
			return Err(Error::invalid_argument(format!(
				"HumanML3D clip {index} has no caption for native CLIP conditioning"
			)));
		}
		counts.push(captions.len());
		prompts.extend(captions.iter().map(|caption| caption.text.as_str()));
	}
	let feature_dim = clip_text.config().projection_dim;
	let capacity = prompts
		.len()
		.checked_mul(feature_dim)
		.ok_or_else(|| Error::resource_exhausted("native CLIP feature corpus exceeds usize"))?;
	let mut flat = Vec::with_capacity(capacity);
	for batch in prompts.chunks(32) {
		flat.extend(
			clip_text
				.forward_prompts(tokenizer, batch, true)?
				.read_f32()?,
		);
	}
	if flat.len() != capacity {
		return Err(Error::internal(
			"native CLIP returned an invalid feature corpus shape",
		));
	}
	let mut offset = 0_usize;
	counts
		.into_iter()
		.map(|count| {
			let value_count = count
				.checked_mul(feature_dim)
				.ok_or_else(|| Error::resource_exhausted("native CLIP clip feature size exceeds usize"))?;
			let end = offset
				.checked_add(value_count)
				.ok_or_else(|| Error::resource_exhausted("native CLIP offset exceeds usize"))?;
			let values = flat[offset..end].to_vec();
			offset = end;
			Ok(values)
		})
		.collect()
}

fn cached_conditioning_rows(
	dataset: &HumanMl3dDataset,
	indices: &[usize],
	prior: &AnilmPrior,
) -> Result<Vec<Vec<f32>>> {
	if dataset.text_feature_dim() != prior.config().text_feature_dim
		|| dataset.text_feature_format() != Some("oa_clip_text_v1")
		|| dataset.text_feature_model().is_none_or(str::is_empty)
	{
		return Err(Error::invalid_argument(
			"HumanML3D cached text contract does not match the conditioned ANILM prior",
		));
	}
	indices
		.iter()
		.map(|&index| {
			let features = dataset
				.clip_text_features(index)
				.ok_or_else(|| Error::internal("HumanML3D dataset lost cached text features"))?;
			let captions = dataset
				.clip_captions(index)
				.ok_or_else(|| Error::internal("HumanML3D dataset lost clip captions"))?;
			let expected = captions
				.len()
				.checked_mul(prior.config().text_feature_dim)
				.ok_or_else(|| Error::resource_exhausted("ANILM caption feature size overflows"))?;
			if captions.is_empty() || features.len() != expected {
				return Err(Error::invalid_argument(format!(
					"HumanML3D clip {index} lacks one cached feature per caption"
				)));
			}
			Ok(features.to_vec())
		})
		.collect()
}
