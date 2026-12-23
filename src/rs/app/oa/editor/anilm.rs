//! Non-UI background AniLM generation client for `oa edit`.
//!
//! Owns a single persistent worker thread with its own compute [`oa::Runtime`]
//! and cached [`Anilm`] bundle so only the first generation pays bundle load
//! cost while every subsequent prompt runs warm in VRAM without blocking the
//! viewport or UI thread.

use std::{
	path::{Path, PathBuf},
	sync::{
		Arc,
		atomic::{AtomicBool, Ordering},
		mpsc::{self, Receiver, Sender, TryRecvError},
	},
	thread::{self, JoinHandle},
	time::Instant,
};

use oa::{Error, ErrorKind, Runtime};

use crate::anilm::{
	Anilm, AnilmGenerationOptions, CmpMotionFrames,
	corpus::{denormalize_features, load_human_ml3d_stats},
	recover_cmp_frames,
};

const DEFAULT_MODEL_CANDIDATES: &[&str] = &[
	"var/model/prod/anilm/anilm_4m.oam",
	"var/model/dev/anilm/cmp_anilm_4m/cmp_anilm_4m.oam",
	"var/model/dev/anilm/medium_8m/medium_8m.oam",
	"var/model/dev/anilm/Anilm.oam",
];

const DEFAULT_STATS_CANDIDATES: &[&str] = &["var/data/anilm/cmp"];

/// Generation parameters submitted by the AniLM Editor pane.
#[derive(Clone, Debug)]
pub(in crate::editor) struct AnilmJobRequest {
	pub(in crate::editor) prompt: String,
	pub(in crate::editor) new_skeleton: bool,
	pub(in crate::editor) seed: u64,
	pub(in crate::editor) temperature: f32,
	pub(in crate::editor) cfg_scale: f32,
	pub(in crate::editor) max_length: usize,
}

/// Checked motion artifact returned to the Editor UI thread.
pub(in crate::editor) struct AnilmArtifact {
	pub(in crate::editor) prompt: String,
	pub(in crate::editor) new_skeleton: bool,
	pub(in crate::editor) frames: CmpMotionFrames,
	pub(in crate::editor) elapsed_secs: f32,
}

#[derive(Clone, Debug)]
struct ResolvedAssets {
	model_path: PathBuf,
	stats_dir: PathBuf,
	label: String,
}

impl ResolvedAssets {
	fn discover() -> Result<Self, String> {
		let model_path = resolve_model_path().ok_or_else(|| {
			"No AniLM bundle found (set OA_ANILM_MODEL or train var/model/dev/anilm/cmp_anilm_4m/cmp_anilm_4m.oam)"
				.to_owned()
		})?;
		let stats_dir = resolve_stats_dir(&model_path).ok_or_else(|| {
			"Mean.npy / Std.npy not found (set OA_ANILM_DATASET or stage var/data/anilm/cmp)".to_owned()
		})?;
		let label = short_model_label(&model_path);
		Ok(Self {
			model_path,
			stats_dir,
			label,
		})
	}
}

fn resolve_model_path() -> Option<PathBuf> {
	if let Ok(env_path) = std::env::var("OA_ANILM_MODEL")
		&& !env_path.trim().is_empty()
	{
		let candidate = PathBuf::from(env_path.trim());
		if candidate.is_file() {
			return Some(candidate);
		}
	}
	for rel in DEFAULT_MODEL_CANDIDATES {
		let candidate = PathBuf::from(rel);
		if candidate.is_file() {
			return Some(candidate);
		}
	}
	None
}

fn resolve_stats_dir(model_path: &Path) -> Option<PathBuf> {
	if let Ok(env_dir) = std::env::var("OA_ANILM_DATASET")
		&& !env_dir.trim().is_empty()
	{
		let candidate = PathBuf::from(env_dir.trim());
		if has_stats(&candidate) {
			return Some(candidate);
		}
	}
	if let Some(parent) = model_path.parent()
		&& has_stats(parent)
	{
		return Some(parent.to_path_buf());
	}
	for rel in DEFAULT_STATS_CANDIDATES {
		let candidate = PathBuf::from(rel);
		if has_stats(&candidate) {
			return Some(candidate);
		}
	}
	None
}

fn has_stats(dir: &Path) -> bool {
	dir.join("Mean.npy").is_file() && dir.join("Std.npy").is_file()
}

fn short_model_label(path: &Path) -> String {
	let file = path
		.file_name()
		.and_then(|s| s.to_str())
		.unwrap_or("Anilm.oam");
	if let Some(parent) = path
		.parent()
		.and_then(|p| p.file_name())
		.and_then(|s| s.to_str())
	{
		format!("{parent}/{file}")
	} else {
		file.to_owned()
	}
}

struct WorkerCommand {
	job_id: u64,
	assets: ResolvedAssets,
	request: AnilmJobRequest,
	cancel: Arc<AtomicBool>,
}

enum WorkerEvent {
	Phase {
		job_id: u64,
		phase: &'static str,
	},
	Done {
		job_id: u64,
		result: Result<AnilmArtifact, String>,
	},
}

struct ActiveJob {
	id: u64,
	started_at: Instant,
	phase: &'static str,
	cancel: Arc<AtomicBool>,
}

struct WorkerHandle {
	tx: Sender<WorkerCommand>,
	rx: Receiver<WorkerEvent>,
	_thread: JoinHandle<()>,
}

/// Editor-owned client driving off-thread AniLM prompt generation.
pub(in crate::editor) struct AnilmClient {
	worker: Option<WorkerHandle>,
	active: Option<ActiveJob>,
	next_job_id: u64,
	cached_label: Option<String>,
}

impl AnilmClient {
	pub(in crate::editor) fn new() -> Self {
		let cached_label = ResolvedAssets::discover().ok().map(|a| a.label);
		Self {
			worker: None,
			active: None,
			next_job_id: 1,
			cached_label,
		}
	}

	pub(in crate::editor) fn is_running(&self) -> bool {
		self.active.is_some()
	}

	pub(in crate::editor) fn active_phase(&self) -> Option<(&'static str, f32)> {
		self
			.active
			.as_ref()
			.map(|job| (job.phase, job.started_at.elapsed().as_secs_f32()))
	}

	pub(in crate::editor) fn model_label(&self) -> Option<&str> {
		self.cached_label.as_deref()
	}

	/// Start a new prompt-to-motion job on the persistent worker thread.
	pub(in crate::editor) fn submit(&mut self, request: AnilmJobRequest) -> Result<u64, String> {
		let prompt = request.prompt.trim();
		if prompt.is_empty() {
			return Err("Enter a motion prompt first.".to_owned());
		}
		let assets = ResolvedAssets::discover()?;
		self.cached_label = Some(assets.label.clone());
		self.cancel();

		let job_id = self.next_job_id;
		self.next_job_id = self.next_job_id.wrapping_add(1).max(1);
		let cancel = Arc::new(AtomicBool::new(false));
		let cmd = WorkerCommand {
			job_id,
			assets,
			request: AnilmJobRequest {
				prompt: prompt.to_owned(),
				..request
			},
			cancel: Arc::clone(&cancel),
		};

		let worker = self.ensure_worker()?;
		if worker.tx.send(cmd).is_err() {
			self.worker = None;
			let worker = self.ensure_worker()?;
			let assets = ResolvedAssets::discover()?;
			worker
				.tx
				.send(WorkerCommand {
					job_id,
					assets,
					request: AnilmJobRequest {
						prompt: prompt.to_owned(),
						..request
					},
					cancel: Arc::clone(&cancel),
				})
				.map_err(|_| "AniLM worker thread stopped unexpectedly".to_owned())?;
		}
		self.active = Some(ActiveJob {
			id: job_id,
			started_at: Instant::now(),
			phase: "Starting…",
			cancel,
		});
		Ok(job_id)
	}

	/// Immediately cancel any active job and discard its eventual output.
	pub(in crate::editor) fn cancel(&mut self) {
		if let Some(job) = self.active.take() {
			job.cancel.store(true, Ordering::Relaxed);
		}
	}

	/// Drain worker events without blocking; returns a completed result for the
	/// active job only (stale or cancelled job outputs are dropped).
	pub(in crate::editor) fn poll(&mut self) -> Option<Result<AnilmArtifact, String>> {
		let worker = self.worker.as_ref()?;
		let mut disconnected = false;
		let mut completed = None;
		loop {
			match worker.rx.try_recv() {
				Ok(WorkerEvent::Phase { job_id, phase }) => {
					if let Some(active) = self.active.as_mut()
						&& active.id == job_id
					{
						active.phase = phase;
					}
				}
				Ok(WorkerEvent::Done { job_id, result }) => {
					if self.active.as_ref().is_some_and(|job| job.id == job_id) {
						self.active = None;
						completed = Some(result);
						break;
					}
				}
				Err(TryRecvError::Empty) => break,
				Err(TryRecvError::Disconnected) => {
					disconnected = true;
					break;
				}
			}
		}
		if disconnected {
			self.worker = None;
			if self.active.take().is_some() && completed.is_none() {
				return Some(Err("AniLM worker exited unexpectedly".to_owned()));
			}
		}
		completed
	}

	fn ensure_worker(&mut self) -> Result<&WorkerHandle, String> {
		if self.worker.is_none() {
			let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
			let (evt_tx, evt_rx) = mpsc::channel::<WorkerEvent>();
			let thread = thread::Builder::new()
				.name("oa-anilm-worker".to_owned())
				.spawn(move || worker_loop(cmd_rx, evt_tx))
				.map_err(|error| format!("Failed to spawn AniLM worker: {error}"))?;
			self.worker = Some(WorkerHandle {
				tx: cmd_tx,
				rx: evt_rx,
				_thread: thread,
			});
		}
		Ok(self.worker.as_ref().expect("worker initialized"))
	}
}

impl Drop for AnilmClient {
	fn drop(&mut self) {
		self.cancel();
		self.worker = None;
	}
}

struct LoadedModel {
	runtime: Runtime,
	model_path: PathBuf,
	stats_dir: PathBuf,
	model: Anilm,
	mean: Vec<f32>,
	std: Vec<f32>,
}

fn worker_loop(cmd_rx: Receiver<WorkerCommand>, evt_tx: Sender<WorkerEvent>) {
	let mut loaded: Option<LoadedModel> = None;
	while let Ok(cmd) = cmd_rx.recv() {
		if cmd.cancel.load(Ordering::Relaxed) {
			continue;
		}
		let started = Instant::now();
		let result = run_job(&mut loaded, &cmd, &evt_tx, started);
		let _ = evt_tx.send(WorkerEvent::Done {
			job_id: cmd.job_id,
			result,
		});
	}
}

fn run_job(
	loaded: &mut Option<LoadedModel>,
	cmd: &WorkerCommand,
	evt_tx: &Sender<WorkerEvent>,
	started: Instant,
) -> Result<AnilmArtifact, String> {
	let needs_load = loaded.as_ref().is_none_or(|state| {
		state.model_path != cmd.assets.model_path || state.stats_dir != cmd.assets.stats_dir
	});
	if needs_load {
		let _ = evt_tx.send(WorkerEvent::Phase {
			job_id: cmd.job_id,
			phase: "Loading model…",
		});
		let runtime = match loaded.as_ref() {
			Some(state) => state.runtime.clone(),
			None => {
				let rt = Runtime::new().map_err(|e| format!("Compute runtime failed: {e}"))?;
				Runtime::set_default(rt.clone());
				rt
			}
		};
		if cmd.cancel.load(Ordering::Relaxed) {
			return Err("Cancelled".to_owned());
		}
		let model = Anilm::load_bundle_on(&runtime, &cmd.assets.model_path)
			.map_err(|e| format!("Failed to load {}: {e}", cmd.assets.label))?;
		if !model.has_native_text_encoder() {
			return Err("Bundle has no embedded CLIP text encoder".to_owned());
		}
		let feature_dim = model.config().tokenizer.input_dim;
		let (mean, std) = load_human_ml3d_stats(&cmd.assets.stats_dir, feature_dim)
			.map_err(|e| format!("Failed to load Mean/Std: {e}"))?;
		*loaded = Some(LoadedModel {
			runtime,
			model_path: cmd.assets.model_path.clone(),
			stats_dir: cmd.assets.stats_dir.clone(),
			model,
			mean,
			std,
		});
	}

	if cmd.cancel.load(Ordering::Relaxed) {
		return Err("Cancelled".to_owned());
	}
	let _ = evt_tx.send(WorkerEvent::Phase {
		job_id: cmd.job_id,
		phase: "Generating…",
	});

	let state = loaded.as_ref().expect("model loaded above");
	let model_max_tokens = state
		.model
		.config()
		.prior
		.max_sequence_length
		.saturating_sub(1)
		.max(1);
	let max_length = cmd.request.max_length.clamp(1, model_max_tokens);
	let normalized_prompt = cmd
		.request
		.prompt
		.split_whitespace()
		.collect::<Vec<_>>()
		.join(" ");
	let options = AnilmGenerationOptions {
		temperature: cmd.request.temperature,
		top_k: 0,
		top_p: 0.9,
		max_length,
		seed: cmd.request.seed,
		use_cache: true,
		cfg_scale: cmd.request.cfg_scale,
	};
	let motion = state
		.model
		.generate_motion_prompt_cancellable(&normalized_prompt, options, &cmd.cancel)
		.map_err(format_worker_error)?;
	let Some(motion) = motion else {
		return Err("Model ended immediately (try generating again)".to_owned());
	};
	let [batch, frame_count, feature_dim] = motion.shape() else {
		return Err("Generated motion tensor is not rank 3".to_owned());
	};
	if *batch != 1 || *feature_dim != state.mean.len() {
		return Err("Generated motion geometry does not match rig".to_owned());
	}
	let mut values = motion
		.read_f32()
		.map_err(|e| format!("Failed to read generated motion: {e}"))?;
	denormalize_features(&mut values, &state.mean, &state.std)
		.map_err(|e| format!("Failed to denormalize motion: {e}"))?;
	let frames = recover_cmp_frames(&values, *frame_count)
		.map_err(|e| format!("Failed to recover skeleton pose: {e}"))?;

	Ok(AnilmArtifact {
		prompt: cmd.request.prompt.clone(),
		new_skeleton: cmd.request.new_skeleton,
		frames,
		elapsed_secs: started.elapsed().as_secs_f32(),
	})
}

fn format_worker_error(error: Error) -> String {
	if error.kind() == ErrorKind::Cancelled {
		"Cancelled".to_owned()
	} else {
		format!("{error}")
	}
}
