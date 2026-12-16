//! FP16-storage training-parity evidence for the ANILM tokenizer.
//!
//! The ANILM temporal-convolution VQ tokenizer runs identical seeded training
//! under the default F32 math mode and under `OA_FORCE_PRECISION=FP16`. The
//! FP16 run first proves the lowered kernels execute inside the workload
//! through the execution-plan census, then the loss trajectory is compared
//! against the F32 run and every master weight is asserted to remain F32.

use crate::test_vk;
use oa::ml::Module;

static PRECISION_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Scoped `OA_FORCE_PRECISION` override; serialized so concurrent ignored
/// tests never observe a torn mode.
struct PrecisionMode {
	previous: Option<std::ffi::OsString>,
	_guard: std::sync::MutexGuard<'static, ()>,
}

impl PrecisionMode {
	fn set(value: &str) -> Self {
		let guard = PRECISION_LOCK
			.lock()
			.unwrap_or_else(|poisoned| poisoned.into_inner());
		let previous = std::env::var_os("OA_FORCE_PRECISION");
		// SAFETY: every mode-sensitive test serializes on PRECISION_LOCK.
		unsafe { std::env::set_var("OA_FORCE_PRECISION", value) };
		Self {
			previous,
			_guard: guard,
		}
	}
}

impl Drop for PrecisionMode {
	fn drop(&mut self) {
		// SAFETY: same serialized scope as `set`.
		unsafe {
			match &self.previous {
				Some(value) => std::env::set_var("OA_FORCE_PRECISION", value),
				None => std::env::remove_var("OA_FORCE_PRECISION"),
			}
		}
	}
}

fn plan_kernel_names(plan: &oa::ExecutionPlan, label: &str) -> Vec<String> {
	let report: serde_json::Value = serde_json::from_str(&plan.debug_report_json(label))
		.expect("execution report must be valid JSON");
	report["nodes"]
		.as_array()
		.expect("execution nodes must be an array")
		.iter()
		.map(|node| node["kernel"].as_str().unwrap_or_default().to_owned())
		.collect()
}

fn assert_f16_kernels_recorded(kernels: &[String], context: &str) {
	assert!(
		kernels.iter().any(|name| name == "matrix.cast_f32_f16.f16"),
		"{context}: FP16 mode must record F32->F16 storage casts, found {kernels:?}"
	);
	assert!(
		kernels.iter().any(|name| name.contains("_f16.")),
		"{context}: FP16 mode must record an FP16-storage kernel, found {kernels:?}"
	);
}

/// `train_tokenizer` over the fixed tiny clip set.
/// Returns (initial, final) reconstruction losses and asserts every master
/// weight remains F32 after the run.
fn train_anilm_tokenizer(runtime: &oa::Runtime) -> oa::Result<(f32, f32, bool)> {
	use crate::anilm::{AnilmTokenizer, AnilmTokenizerConfig};
	let config = AnilmTokenizerConfig {
		input_dim: 3,
		width: 4,
		code_dim: 4,
		num_codes: 2,
		downsample_stages: 1,
		depth: 1,
		commitment_beta: 0.25,
		ema_decay: 0.9,
		ema_epsilon: 1.0e-5,
		dead_threshold: 0.0,
	};
	let tokenizer = AnilmTokenizer::new_with_seed(config, 11)?;
	let clips = vec![
		vec![0.0, 0.1, 0.2, 0.2, 0.3, 0.4, 0.4, 0.5, 0.6, 0.6, 0.7, 0.8],
		vec![0.8, 0.7, 0.6, 0.6, 0.5, 0.4, 0.4, 0.3, 0.2, 0.2, 0.1, 0.0],
	];
	let report = crate::anilm::training::train_tokenizer(
		runtime,
		&tokenizer,
		&clips,
		crate::anilm::training::TokenizerTrainingConfig {
			epochs: 3,
			batch_size: 2,
			sequence_len: 4,
			learning_rate: 1.0e-3,
			minimum_learning_rate: 1.0e-4,
			warmup_steps: 1,
			weight_decay: 0.0,
			seed_codebook: true,
			enable_gpu_timing: false,
			show_progress: false,
			..crate::anilm::training::TokenizerTrainingConfig::default()
		},
	)?;
	let master_weights_f32 = tokenizer
		.all_parameters()?
		.iter()
		.all(|parameter| parameter.data().dtype() == oa::DType::F32);
	Ok((
		report.initial_reconstruction_loss,
		report.final_reconstruction_loss,
		master_weights_f32,
	))
}

test_vk!(
	fp16_storage_anilm_tokenizer_loss_parity_and_f32_master_weights,
	runtime,
	{
		use crate::anilm::{AnilmTokenizer, AnilmTokenizerConfig};
		let (f32_initial, f32_final, f32_master_weights) = train_anilm_tokenizer(&runtime)?;
		assert!(f32_master_weights, "F32 run must keep F32 master weights");
		let _mode = PrecisionMode::set("FP16");
		// Census: the workload's codebook/quantization reductions must lower to
		// FP16 storage where the math mode is admitted.
		let probe = AnilmTokenizer::new_with_seed(
			AnilmTokenizerConfig {
				input_dim: 3,
				width: 4,
				code_dim: 4,
				num_codes: 2,
				downsample_stages: 1,
				depth: 1,
				commitment_beta: 0.25,
				ema_decay: 0.9,
				ema_epsilon: 1.0e-5,
				dead_threshold: 0.0,
			},
			11,
		)?;
		let probe_input = oa::Matrix::new_from_f32(
			[2, 4, 3],
			&[
				0.0, 0.1, 0.2, 0.2, 0.3, 0.4, 0.4, 0.5, 0.6, 0.6, 0.7, 0.8, 0.8, 0.7, 0.6, 0.6, 0.5, 0.4,
				0.4, 0.3, 0.2, 0.2, 0.1, 0.0,
			],
		)?;
		let latent = probe.encode(&probe_input)?;
		runtime.checkpoint()?.wait()?;
		let (plan, _result) = runtime.capture(|| probe.quantize(&latent))?;
		assert_f16_kernels_recorded(
			&plan_kernel_names(&plan, "anilm_tokenizer_quantize"),
			"anilm tokenizer quantize",
		);
		let (f16_initial, f16_final, f16_master_weights) = train_anilm_tokenizer(&runtime)?;
		assert!(
			f16_master_weights,
			"FP16-storage run must keep F32 master weights"
		);
		println!(
			"anilm tokenizer fp16 parity: initial f32={f32_initial:.6} f16={f16_initial:.6} \
		 final f32={f32_final:.6} f16={f16_final:.6}"
		);
		assert!(
			(f16_initial - f32_initial).abs() <= 0.05,
			"initial reconstruction loss must match: f32={f32_initial} f16={f16_initial}"
		);
		assert!(
			(f16_final - f32_final).abs() <= 0.05,
			"final reconstruction loss must stay close: f32={f32_final} f16={f16_final}"
		);
		Ok(())
	}
);
