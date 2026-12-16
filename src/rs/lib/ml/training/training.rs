//! Donor-backed training lifecycle, metrics, and callbacks.
//!
//! Port provenance: `oa/ml/itTraining.h`, `oa/ml/itTraining.cpp`, and
//! `oa/ml/metric.{h,cpp}`. Rust callbacks return control explicitly and are
//! borrowed by the loop instead of inheriting from the C++ callback root.

use std::time::{Duration, Instant};

use crate::{DType, Error, Matrix, Result, Runtime, ml::optim::AdamWProgramSignature};

use super::{
	AdamW, CheckpointOptimizer, Optimizer, TrainingCallback, TrainingMetric, TrainingParameterDesc,
	TrainingProgram, TrainingSession, TrainingSessionAttachment, TrainingSessionHandlers,
	TrainingSessionSnapshot, TrainingState, program::TrainingProgramCapture,
};
pub use crate::ml::types::TrainingConfig;

#[path = "distributed_fit.rs"]
mod distributed_fit;
#[path = "fit.rs"]
mod fit;
pub use fit::{EvaluationReport, TrainingEpoch, TrainingFitOptions, TrainingHistory};

impl Default for TrainingConfig {
	fn default() -> Self {
		Self {
			initial_step: 0,
			total_steps: 0,
			steps_per_epoch: 0,
			epoch_steps: Vec::new(),
			batch_size: 1,
			sequence_length: 0,
			sequence_unit: "token".into(),
			source_units_per_sample: 0.0,
			source_unit: "byte".into(),
			timer_name: "training_step".into(),
			enable_gpu_timing: false,
		}
	}
}

/// Explicit callback decision at a lifecycle boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TrainingControl {
	/// Continue the configured lifecycle.
	#[default]
	Continue,
	/// Stop before admitting another step.
	Stop,
}

/// User-visible whole-program capture eligibility for a [`Training`] run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaptureEligibility {
	/// The run may capture a whole-program replay graph on its next automatic step.
	Eligible,
	/// Whole-program capture is currently active and replaying a captured program.
	Active,
	/// Whole-program capture is unavailable; execution remains eager for the reported reason.
	Ineligible { reason: String },
}

impl CaptureEligibility {
	/// Whether whole-program capture is currently eligible or already active.
	#[must_use]
	pub const fn is_eligible(&self) -> bool {
		matches!(self, Self::Eligible | Self::Active)
	}

	/// Whether a captured training program is currently active.
	#[must_use]
	pub const fn is_active(&self) -> bool {
		matches!(self, Self::Active)
	}

	/// Human-readable reason when capture is ineligible, or `None` otherwise.
	#[must_use]
	pub fn reason(&self) -> Option<&str> {
		match self {
			Self::Ineligible { reason } => Some(reason.as_str()),
			Self::Eligible | Self::Active => None,
		}
	}
}

/// A named scalar a step's record closure emits for per-step observability.
///
/// `value` must be a scalar F32 matrix produced inside the step's recorded
/// region. During whole-program capture it becomes an additional observed
/// output of the program, so every replay refreshes it and the lifecycle
/// reads it back once per completed step alongside the loss. Names should be
/// stable snake_case identifiers; the progress bar prints them after `loss`.
pub struct StepScalar {
	/// Stable snake_case identifier shown by the progress bar.
	pub name: String,
	/// Scalar F32 value recorded inside the step.
	pub value: Matrix,
}

/// Immutable state supplied to metrics and callbacks.
#[derive(Clone, Copy, Debug)]
pub struct TrainingSnapshot {
	step_count: u64,
	total_steps: u64,
	epoch: u64,
	total_epochs: u64,
	step_in_epoch: u64,
	steps_in_epoch: u64,
	epoch_boundary: bool,
	last_step: bool,
	last_loss: Option<f32>,
	last_gpu_time: Option<Duration>,
	gpu_timing: GpuTimingStats,
	gpu_timed_samples: u64,
	gpu_timed_units: u64,
	gpu_timed_source_units: u64,
	total_samples: u64,
	total_units: u64,
	total_source_units: u64,
	epoch_source_units: u64,
	elapsed: Duration,
	epoch_elapsed: Duration,
	training_mean_loss: f64,
	epoch_mean_loss: f64,
	attempted_updates: u64,
	applied_updates: u64,
	skipped_updates: u64,
}

/// One metric value committed to the shared training history.
///
/// Entries are append-only and ordered: the lifecycle commits training epoch
/// metrics before any epoch-end callback fires, so validation, checkpoint
/// monitors, and early stopping read committed training values in the same
/// boundary. Sinks never re-derive a number another sink read — they query
/// the log.
#[derive(Clone, Debug, PartialEq)]
pub struct CommittedMetric {
	/// Epoch at commitment, one-based within the run's epoch schedule.
	pub epoch: u64,
	/// Completed step at commitment.
	pub step: u64,
	/// `train`, `validation`, `test`, or a caller-named evaluation split.
	pub split: String,
	/// Stable snake_case metric identifier.
	pub name: String,
	/// Committed value; units belong to the metric definition.
	pub value: f64,
}

/// Aggregate device time for completed, timestamped training steps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuTimingStats {
	/// Number of device-timed steps.
	pub count: u64,
	/// Arithmetic mean device milliseconds per step.
	pub mean_ms: f64,
	/// Minimum device milliseconds per step.
	pub min_ms: f64,
	/// Maximum device milliseconds per step.
	pub max_ms: f64,
	/// Median device milliseconds per step.
	pub median_ms: f64,
	/// Nearest-rank 95th-percentile device milliseconds per step.
	pub p95_ms: f64,
	/// Most recent device milliseconds per step.
	pub last_ms: f64,
}

impl GpuTimingStats {
	/// Construct an empty timing report.
	#[inline]
	#[must_use]
	pub fn new() -> Self {
		Self::default()
	}
}

impl TrainingSnapshot {
	pub const fn step_count(self) -> u64 {
		self.step_count
	}

	pub const fn total_steps(self) -> u64 {
		self.total_steps
	}

	pub const fn epoch(self) -> u64 {
		self.epoch
	}

	pub const fn total_epochs(self) -> u64 {
		self.total_epochs
	}

	pub const fn step_in_epoch(self) -> u64 {
		self.step_in_epoch
	}

	pub const fn steps_in_epoch(self) -> u64 {
		self.steps_in_epoch
	}

	pub const fn is_epoch_boundary(self) -> bool {
		self.epoch_boundary
	}

	pub const fn is_last_step(self) -> bool {
		self.last_step
	}

	pub const fn last_loss(self) -> Option<f32> {
		self.last_loss
	}

	pub const fn last_gpu_time(self) -> Option<Duration> {
		self.last_gpu_time
	}

	pub const fn gpu_timing_stats(self) -> GpuTimingStats {
		self.gpu_timing
	}

	pub const fn total_samples(self) -> u64 {
		self.total_samples
	}

	pub const fn total_units(self) -> u64 {
		self.total_units
	}

	pub const fn total_source_units(self) -> u64 {
		self.total_source_units
	}

	pub const fn elapsed(self) -> Duration {
		self.elapsed
	}

	pub const fn epoch_elapsed(self) -> Duration {
		self.epoch_elapsed
	}

	pub const fn training_mean_loss(self) -> f64 {
		self.training_mean_loss
	}

	pub const fn epoch_mean_loss(self) -> f64 {
		self.epoch_mean_loss
	}

	/// Total optimizer updates attempted across completed steps (including skipped AMP updates).
	pub const fn attempted_updates(self) -> u64 {
		self.attempted_updates
	}

	/// Total optimizer updates actually applied (excluding skipped AMP overflow updates).
	pub const fn applied_updates(self) -> u64 {
		self.applied_updates
	}

	/// Total optimizer updates skipped due to non-finite gradients or AMP overflow.
	pub const fn skipped_updates(self) -> u64 {
		self.skipped_updates
	}

	/// Return completed samples per wall-clock second.
	pub fn wall_samples_per_second(self) -> f64 {
		let seconds = self.elapsed.as_secs_f64();
		if seconds > 0.0 {
			self.total_samples as f64 / seconds
		} else {
			0.0
		}
	}

	/// Return completed sequence units per wall-clock second.
	pub fn wall_units_per_second(self) -> f64 {
		let seconds = self.elapsed.as_secs_f64();
		if seconds > 0.0 {
			self.total_units as f64 / seconds
		} else {
			0.0
		}
	}

	/// Return completed source units per wall-clock second.
	pub fn wall_source_units_per_second(self) -> f64 {
		let seconds = self.elapsed.as_secs_f64();
		if seconds > 0.0 {
			self.total_source_units as f64 / seconds
		} else {
			0.0
		}
	}

	/// Return completed epoch source units per wall-clock second.
	pub fn epoch_source_units_per_second(self) -> f64 {
		let seconds = self.epoch_elapsed.as_secs_f64();
		if seconds > 0.0 {
			self.epoch_source_units as f64 / seconds
		} else {
			0.0
		}
	}

	/// Return timestamped samples per device second.
	pub fn gpu_samples_per_second(self) -> f64 {
		let seconds = self.gpu_timing.mean_ms / 1000.0;
		if seconds > 0.0 && self.gpu_timing.count > 0 {
			self.gpu_timed_samples as f64 / self.gpu_timing.count as f64 / seconds
		} else {
			0.0
		}
	}

	/// Return timestamped sequence units per device second.
	pub fn gpu_units_per_second(self) -> f64 {
		let seconds = self.gpu_timing.mean_ms / 1000.0;
		if seconds > 0.0 && self.gpu_timing.count > 0 {
			self.gpu_timed_units as f64 / self.gpu_timing.count as f64 / seconds
		} else {
			0.0
		}
	}

	/// Return timestamped source units per device second.
	pub fn gpu_source_units_per_second(self) -> f64 {
		let seconds = self.gpu_timing.mean_ms / 1000.0;
		if seconds > 0.0 && self.gpu_timing.count > 0 {
			self.gpu_timed_source_units as f64 / self.gpu_timing.count as f64 / seconds
		} else {
			0.0
		}
	}

	/// Return mean wall-clock milliseconds per completed step.
	pub fn wall_ms_per_step(self) -> f64 {
		if self.step_count > 0 {
			self.elapsed.as_secs_f64() * 1000.0 / self.step_count as f64
		} else {
			0.0
		}
	}
}

enum CallbackOptimizer<'a> {
	AdamW(&'a mut AdamW),
	Eager(&'a mut dyn Optimizer),
	Checkpointable(&'a mut dyn CheckpointOptimizer),
}

impl CallbackOptimizer<'_> {
	fn behavior_mut(&mut self) -> &mut dyn Optimizer {
		match self {
			Self::AdamW(optimizer) => *optimizer,
			Self::Eager(optimizer) => *optimizer,
			Self::Checkpointable(optimizer) => *optimizer,
		}
	}

	fn checkpoint_mut(&mut self) -> Option<&mut dyn CheckpointOptimizer> {
		match self {
			Self::AdamW(optimizer) => Some(*optimizer),
			Self::Eager(_) => None,
			Self::Checkpointable(optimizer) => Some(*optimizer),
		}
	}
}

/// Restricted mutable services available to one callback invocation.
pub struct TrainingCallbackContext<'a> {
	snapshot: TrainingSnapshot,
	optimizer: CallbackOptimizer<'a>,
	config: &'a TrainingConfig,
	committed_metrics: &'a mut Vec<CommittedMetric>,
	step_scalars: &'a [(String, f32)],
	excluded_wall_time: Duration,
}

impl TrainingCallbackContext<'_> {
	/// Return the immutable state at this lifecycle boundary.
	pub const fn snapshot(&self) -> TrainingSnapshot {
		self.snapshot
	}

	/// Return the named scalars the most recent completed step emitted.
	///
	/// Values come from [`Training::step_scalars`] record closures and refresh
	/// on every completed step alongside the loss; at epoch boundaries they
	/// hold the epoch's final step. Empty when the record closure emits none.
	pub fn step_scalars(&self) -> &[(String, f32)] {
		self.step_scalars
	}

	/// Borrow the training optimizer for scheduling or checkpoint policy.
	pub fn optimizer(&mut self) -> &mut dyn Optimizer {
		self.optimizer.behavior_mut()
	}

	/// Borrow native checkpoint persistence when the optimizer admits it.
	///
	/// # Errors
	///
	/// Returns an error when the iterator was constructed through the open
	/// eager-only optimizer route.
	pub fn checkpoint_optimizer(&mut self) -> Result<&mut dyn CheckpointOptimizer> {
		self.optimizer.checkpoint_mut().ok_or_else(|| {
			Error::failed_precondition("training optimizer does not support native checkpoints")
		})
	}

	/// Commit one metric value to the shared training history.
	///
	/// Entries order by commit time at this lifecycle boundary: training
	/// metrics the lifecycle itself commits come first, then values committed
	/// by callbacks in registration order. Later callbacks and every sink read
	/// the committed value rather than re-deriving it.
	pub fn commit_metric(&mut self, split: &str, name: &str, value: f64) {
		self.committed_metrics.push(CommittedMetric {
			epoch: self.snapshot.epoch(),
			step: self.snapshot.step_count(),
			split: split.to_owned(),
			name: name.to_owned(),
			value,
		});
	}

	/// Return every metric committed so far, in commit order.
	pub fn committed_metrics(&self) -> &[CommittedMetric] {
		self.committed_metrics
	}

	/// Return the most recent committed value for `split`/`name`, when present.
	pub fn latest_committed(&self, split: &str, name: &str) -> Option<f64> {
		self
			.committed_metrics
			.iter()
			.rev()
			.find(|entry| entry.split == split && entry.name == name)
			.map(|entry| entry.value)
	}

	/// Return the immutable iterator configuration.
	pub const fn config(&self) -> &TrainingConfig {
		self.config
	}

	/// Exclude callback-owned work such as validation from throughput timing.
	pub fn exclude_wall_time(&mut self, duration: Duration) {
		self.excluded_wall_time = self.excluded_wall_time.saturating_add(duration);
	}
}

#[derive(Clone, Copy)]
enum CallbackPhase {
	TrainBegin,
	EpochBegin,
	StepEnd,
	EpochEnd,
	TrainEnd,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExecutionMode {
	Eager,
	Captured,
	Automatic,
}

enum TrainingOptimizer<'optimizer> {
	AdamW(&'optimizer mut AdamW),
	Eager(&'optimizer mut dyn Optimizer),
	Checkpointable(&'optimizer mut dyn CheckpointOptimizer),
}

impl TrainingOptimizer<'_> {
	fn behavior(&self) -> &dyn Optimizer {
		match self {
			Self::AdamW(optimizer) => *optimizer,
			Self::Eager(optimizer) => *optimizer,
			Self::Checkpointable(optimizer) => *optimizer,
		}
	}

	fn behavior_mut(&mut self) -> &mut dyn Optimizer {
		match self {
			Self::AdamW(optimizer) => *optimizer,
			Self::Eager(optimizer) => *optimizer,
			Self::Checkpointable(optimizer) => *optimizer,
		}
	}

	const fn supports_capture(&self) -> bool {
		matches!(self, Self::AdamW(_))
	}

	fn adamw_mut(&mut self) -> Result<&mut AdamW> {
		match self {
			Self::AdamW(optimizer) => Ok(*optimizer),
			Self::Eager(_) | Self::Checkpointable(_) => Err(Error::failed_precondition(
				"captured training currently requires AdamW",
			)),
		}
	}

	fn callback(&mut self) -> CallbackOptimizer<'_> {
		match self {
			Self::AdamW(optimizer) => CallbackOptimizer::AdamW(optimizer),
			Self::Eager(optimizer) => CallbackOptimizer::Eager(*optimizer),
			Self::Checkpointable(optimizer) => CallbackOptimizer::Checkpointable(*optimizer),
		}
	}
}

/// Exact eager or captured training-step lifecycle.
///
/// The loop borrows the runtime, optimizer, metrics, and callbacks. Call
/// [`Training::begin_step`] before authoring each body, then finish it with
/// [`Training::complete_step`] or [`Training::complete_program_step`].
/// [`Training::finish`] is the explicit fallible terminal boundary.
#[must_use]
pub struct Training<'runtime, 'hooks> {
	runtime: &'runtime Runtime,
	optimizer: TrainingOptimizer<'runtime>,
	config: TrainingConfig,
	epoch_offsets: Vec<u64>,
	metrics: Vec<&'hooks mut dyn TrainingMetric>,
	callbacks: Vec<&'hooks mut dyn TrainingCallback>,
	session: Option<TrainingSessionAttachment<'hooks>>,
	started: bool,
	body_pending: bool,
	stop_requested: bool,
	execution_mode: Option<ExecutionMode>,
	program: Option<TrainingProgram>,
	program_capture_disabled: bool,
	program_capture_fallback_count: u64,
	last_program_capture_fallback: Option<String>,
	stable_resource_frame_open: bool,
	retain_eager_resources: bool,
	sample_weighted_loss: bool,
	stable_resource_inputs_sealed: bool,
	step_count: u64,
	attempted_updates: u64,
	applied_updates: u64,
	skipped_updates: u64,
	last_epoch_started: u64,
	pending_source_units: Option<u64>,
	pending_step_samples: Option<u64>,
	last_loss: Option<f32>,
	step_scalars: Vec<(String, f32)>,
	last_gpu_time: Option<Duration>,
	gpu_timing_samples: Vec<Duration>,
	gpu_timing_sum: Duration,
	gpu_timed_samples: u64,
	gpu_timed_units: u64,
	gpu_timed_source_units: u64,
	total_samples: u64,
	total_units: u64,
	total_source_units: u64,
	epoch_source_units: u64,
	committed_metrics: Vec<CommittedMetric>,
	epoch_loss_sum: f64,
	epoch_loss_count: u64,
	training_loss_sum: f64,
	training_loss_count: u64,
	start: Instant,
	epoch_start: Instant,
	excluded_wall: Duration,
	excluded_epoch: Duration,
}

impl<'runtime, 'hooks> Training<'runtime, 'hooks> {
	/// Construct a training lifecycle around one runtime and optimizer.
	///
	/// # Errors
	///
	/// Returns an error when source-unit accounting is non-finite or overflows,
	/// or the variable epoch schedule overflows.
	pub fn new(
		runtime: &'runtime Runtime,
		optimizer: &'runtime mut AdamW,
		config: TrainingConfig,
	) -> Result<Self> {
		Self::new_with_optimizer(runtime, TrainingOptimizer::AdamW(optimizer), config)
	}

	/// Construct an eager-only training lifecycle around any optimizer.
	///
	/// This route provides the ordinary step, metric, and callback lifecycle.
	/// Whole-program capture remains optimizer-specific and currently admits
	/// [`AdamW`] through [`Training::new`].
	///
	/// # Errors
	///
	/// Returns an error when the optimizer does not belong to `runtime`, source-unit
	/// accounting is non-finite or overflows, or the epoch schedule overflows.
	pub fn new_eager(
		runtime: &'runtime Runtime,
		optimizer: &'runtime mut dyn Optimizer,
		config: TrainingConfig,
	) -> Result<Self> {
		Self::new_with_optimizer(runtime, TrainingOptimizer::Eager(optimizer), config)
	}

	/// Construct an eager lifecycle with native checkpoint capability.
	///
	/// Built-in checkpoint callbacks can borrow this optimizer through their
	/// restricted callback context. Whole-program capture remains exclusive to
	/// the AdamW [`Training::new`] route.
	///
	/// # Errors
	///
	/// Returns the same configuration or ownership errors as [`Training::new_eager`].
	pub fn new_eager_checkpointable(
		runtime: &'runtime Runtime,
		optimizer: &'runtime mut dyn CheckpointOptimizer,
		config: TrainingConfig,
	) -> Result<Self> {
		Self::new_with_optimizer(
			runtime,
			TrainingOptimizer::Checkpointable(optimizer),
			config,
		)
	}

	fn new_with_optimizer(
		runtime: &'runtime Runtime,
		optimizer: TrainingOptimizer<'runtime>,
		mut config: TrainingConfig,
	) -> Result<Self> {
		if !optimizer.behavior().belongs_to(runtime) {
			return Err(Error::invalid_argument(
				"training optimizer must belong to the selected runtime",
			));
		}
		if !config.source_units_per_sample.is_finite() || config.source_units_per_sample < 0.0 {
			return Err(Error::invalid_argument(
				"source units per sample must be finite and non-negative",
			));
		}
		config.batch_size = config.batch_size.max(1);
		let epoch_offsets = normalize_epoch_schedule(&mut config)?;
		if config.total_steps > 0 && config.initial_step > config.total_steps {
			return Err(Error::invalid_argument(
				"training initial step exceeds the absolute step budget",
			));
		}
		let initial_step = config.initial_step;
		let now = Instant::now();
		Ok(Self {
			runtime,
			optimizer,
			config,
			epoch_offsets,
			metrics: Vec::new(),
			callbacks: Vec::new(),
			session: None,
			started: false,
			body_pending: false,
			stop_requested: false,
			execution_mode: None,
			program: None,
			program_capture_disabled: false,
			program_capture_fallback_count: 0,
			last_program_capture_fallback: None,
			stable_resource_frame_open: false,
			retain_eager_resources: true,
			sample_weighted_loss: false,
			stable_resource_inputs_sealed: false,
			step_count: initial_step,
			attempted_updates: initial_step,
			applied_updates: initial_step,
			skipped_updates: 0,
			last_epoch_started: 0,
			pending_source_units: None,
			pending_step_samples: None,
			last_loss: None,
			step_scalars: Vec::new(),
			last_gpu_time: None,
			gpu_timing_samples: Vec::new(),
			gpu_timing_sum: Duration::ZERO,
			gpu_timed_samples: 0,
			gpu_timed_units: 0,
			gpu_timed_source_units: 0,
			total_samples: 0,
			total_units: 0,
			total_source_units: 0,
			epoch_source_units: 0,
			committed_metrics: Vec::new(),
			epoch_loss_sum: 0.0,
			epoch_loss_count: 0,
			training_loss_sum: 0.0,
			training_loss_count: 0,
			start: now,
			epoch_start: now,
			excluded_wall: Duration::ZERO,
			excluded_epoch: Duration::ZERO,
		})
	}

	pub fn add_metric(&mut self, metric: &'hooks mut dyn TrainingMetric) {
		self.metrics.push(metric);
	}

	pub fn add_callback(&mut self, callback: &'hooks mut dyn TrainingCallback) {
		self.callbacks.push(callback);
	}

	/// Attach one thread-safe live-control session before training starts.
	///
	/// Handler closures remain on this iterator's runtime thread. Clones of
	/// `session` contain only bounded commands and immutable observation data.
	///
	/// # Errors
	///
	/// Returns an error after training has started, while a step is pending, or
	/// when the session is already attached.
	pub fn attach_session(
		&mut self,
		session: &TrainingSession,
		handlers: TrainingSessionHandlers<'hooks>,
	) -> Result<()> {
		if self.started || self.body_pending || self.session.is_some() {
			return Err(Error::failed_precondition(
				"training session attachment must occur once before training starts",
			));
		}
		let snapshot = self.snapshot();
		let learning_rate = self.optimizer.behavior().learning_rate();
		session.attach(TrainingSessionSnapshot {
			revision: 0,
			state: TrainingState::Running,
			step: snapshot.step_count(),
			epoch: snapshot.epoch(),
			learning_rate,
			loss: snapshot.last_loss().unwrap_or(0.0),
			gpu_ms: snapshot
				.last_gpu_time()
				.unwrap_or(Duration::ZERO)
				.as_secs_f64()
				* 1000.0,
			wall_ms: snapshot.wall_ms_per_step(),
			metrics: Vec::new(),
		})?;
		session.cache_parameter(
			"learning_rate".into(),
			super::TrainingValue::Float(f64::from(learning_rate)),
		)?;
		self.session = Some(TrainingSessionAttachment::new(session.clone(), handlers));
		Ok(())
	}

	/// Register an application-owned parameter on the attached control session.
	///
	/// # Errors
	///
	/// Returns an error without an attached session, during a pending step, or
	/// for an invalid or duplicate descriptor.
	pub fn register_session_parameter(&mut self, desc: TrainingParameterDesc<'hooks>) -> Result<()> {
		if self.body_pending {
			return Err(Error::failed_precondition(
				"training parameters may only be registered at a safe point",
			));
		}
		self
			.session
			.as_mut()
			.ok_or_else(|| Error::failed_precondition("no training session is attached"))?
			.register_parameter(desc)
	}

	pub fn zero_grad(&self) {
		self.optimizer.behavior().zero_grad();
	}

	pub fn request_stop(&mut self) {
		self.stop_requested = true;
	}

	pub const fn stop_requested(&self) -> bool {
		self.stop_requested
	}

	/// Begin the next step, firing lazy train/epoch begin hooks.
	///
	/// Returns `false` after the configured budget or a callback stop decision.
	///
	/// # Errors
	///
	/// Returns a callback failure or counter exhaustion.
	pub fn begin_step(&mut self) -> Result<bool> {
		if self.body_pending {
			return Ok(true);
		}
		self.poll_session_commands();
		if self.stop_requested
			|| self
				.session
				.as_ref()
				.is_some_and(|session| session.session.state() != TrainingState::Running)
		{
			return Ok(false);
		}
		if !self.started {
			self.started = true;
			let now = Instant::now();
			self.start = now;
			self.epoch_start = now;
			for metric in &mut self.metrics {
				metric.reset();
			}
			if self.fire_checked(CallbackPhase::TrainBegin)? == TrainingControl::Stop {
				return Ok(false);
			}
		}
		if self.config.total_steps > 0 && self.step_count >= self.config.total_steps {
			return Ok(false);
		}
		self.step_count = self
			.step_count
			.checked_add(1)
			.ok_or_else(|| Error::resource_exhausted("training step counter exhausted"))?;
		self.body_pending = true;
		let epoch = self.epoch();
		if self.has_epochs() && epoch != self.last_epoch_started {
			self.last_epoch_started = epoch;
			self.epoch_loss_sum = 0.0;
			self.epoch_loss_count = 0;
			self.epoch_source_units = 0;
			self.epoch_start = Instant::now();
			self.excluded_epoch = Duration::ZERO;
			for metric in &mut self.metrics {
				metric.reset();
			}
			if self.fire_checked(CallbackPhase::EpochBegin)? == TrainingControl::Stop {
				self.body_pending = false;
				return Ok(false);
			}
		}
		// A restored absolute step does not replace this process's eager warm-up.
		// Stable-resource allocation ordinals are learned locally, so the first
		// post-restore step must establish them before reuse begins.
		if self.retain_eager_resources
			&& self.training_loss_count > 0
			&& matches!(
				self.execution_mode,
				Some(ExecutionMode::Eager | ExecutionMode::Automatic)
			) {
			if let Err(error) = self.runtime.begin_stable_resource_frame() {
				return self.fail(error);
			}
			self.stable_resource_frame_open = true;
		}
		Ok(true)
	}

	/// Block at the next safe point while an attached session is paused.
	///
	/// A session clone may enqueue resume or stop from another thread. Without an
	/// attached session this is equivalent to [`Training::begin_step`].
	///
	/// # Errors
	///
	/// Returns the same lifecycle or callback errors as [`Training::begin_step`].
	pub fn wait_begin_step(&mut self) -> Result<bool> {
		loop {
			if self.begin_step()? {
				return Ok(true);
			}
			if self.stop_requested
				|| (self.config.total_steps > 0 && self.step_count >= self.config.total_steps)
			{
				return Ok(false);
			}
			let Some(session) = self.session.as_ref() else {
				return Ok(false);
			};
			match session.session.state() {
				TrainingState::Paused => session.session.wait_while_paused(),
				TrainingState::Running => continue,
				TrainingState::Stopping | TrainingState::Completed | TrainingState::Failed => {
					return Ok(false);
				}
			}
		}
	}

	// Split PPO epochs submit and release several tapes within one optimizer
	// step. Allocation-ordinal retention across that entire step defeats the
	// minibatch memory bound; other eager/captured consumers keep their policy.
	pub(super) fn disable_eager_resource_reuse(&mut self) {
		self.retain_eager_resources = false;
	}

	/// Complete one eagerly authored forward/backward step.
	///
	/// This records AdamW, submits the complete eager batch, waits for its exact
	/// event, reads the scalar loss, updates metrics, and fires end hooks.
	///
	/// # Errors
	///
	/// Returns an error for an unmatched begin, invalid loss, optimizer/runtime
	/// failure, timestamp failure, metric accounting overflow, or callback failure.
	pub fn complete_step(&mut self, loss: &Matrix) -> Result<()> {
		self.complete_step_with_device_prefix(loss, Duration::ZERO)
	}

	/// Internal composition of disjoint, already-completed device submissions
	/// with this step's final optimizer submission. Never a host wall duration.
	pub(super) fn complete_step_with_device_prefix(
		&mut self,
		loss: &Matrix,
		device_prefix: Duration,
	) -> Result<()> {
		self.require_pending()?;
		if let Err(error) = self.select_execution_mode(ExecutionMode::Eager) {
			return self.fail(error);
		}
		self.complete_eager_step(loss, &[], device_prefix)
	}

	/// Complete one eagerly authored scaled-loss step under a `GradScaler`.
	///
	/// The caller runs forward and backward against `scaler.scale_loss(&loss)`
	/// and unscales parameter gradients through
	/// `GradScaler::unscale_gradients`, then hands the unscaled loss and the
	/// scaler's finite check to this method. The optimizer step applies only
	/// when every unscaled gradient is finite; `scaler.update()` adjusts the
	/// scale either way. Returns whether the optimizer step ran.
	///
	/// This is the eager AMP contract: the finite gate reads one scalar back
	/// at the step boundary, where torch performs the equivalent CPU-side
	/// check. The automatically captured `step` path instead replays the
	/// device-resident gate produced by `GradScaler::record_finite_gate`
	/// through `Optimizer::set_finite_gate`, freezing the update inside the
	/// program when gradients are not finite.
	///
	/// # Errors
	///
	/// Returns an error for an unmatched begin, invalid loss, scaler or
	/// optimizer failure, timestamp failure, metric accounting overflow, or
	/// callback failure.
	pub fn complete_step_scaled(
		&mut self,
		loss: &Matrix,
		check: &Matrix,
		scaler: &mut crate::ml::optim::GradScaler,
	) -> Result<bool> {
		self.require_pending()?;
		if let Err(error) = self.select_execution_mode(ExecutionMode::Eager) {
			return self.fail(error);
		}
		if let Err(error) = self.seal_stable_resources() {
			return self.fail(error);
		}
		if !loss.shape().is_empty() || loss.dtype() != DType::F32 {
			return self.fail(Error::invalid_argument(
				"training loss must be an FP32 scalar",
			));
		}
		if !self.runtime.owns_matrix(loss) {
			return self.fail(Error::invalid_argument(
				"training loss must belong to the selected runtime",
			));
		}
		let stepped = match scaler.step_optimizer(self.optimizer.behavior_mut(), check) {
			Ok(stepped) => stepped,
			Err(error) => return self.fail(error),
		};
		scaler.update();
		let event = if self.config.enable_gpu_timing {
			self.runtime.checkpoint_timed()
		} else {
			self.runtime.checkpoint()
		};
		let event = match event {
			Ok(event) => event,
			Err(error) => return self.fail(error),
		};
		let gpu_time = if self.config.enable_gpu_timing {
			match event.device_duration() {
				Ok(value) => Some(value),
				Err(error) => return self.fail(error),
			}
		} else {
			if let Err(error) = event.wait() {
				return self.fail(error);
			}
			None
		};
		let values = match loss.read_f32() {
			Ok(values) => values,
			Err(error) => return self.fail(error),
		};
		self.complete_with_update(values[0], gpu_time, stepped)?;
		Ok(stepped)
	}

	fn complete_eager_step(
		&mut self,
		loss: &Matrix,
		scalars: &[StepScalar],
		device_prefix: Duration,
	) -> Result<()> {
		if let Err(error) = self.seal_stable_resources() {
			return self.fail(error);
		}
		if !loss.shape().is_empty() || loss.dtype() != DType::F32 {
			return self.fail(Error::invalid_argument(
				"training loss must be an FP32 scalar",
			));
		}
		if !self.runtime.owns_matrix(loss) {
			return self.fail(Error::invalid_argument(
				"training loss must belong to the selected runtime",
			));
		}
		if let Err(error) = self.optimizer.behavior_mut().step() {
			return self.fail(error);
		}
		let event = if self.config.enable_gpu_timing {
			self.runtime.checkpoint_timed()
		} else {
			self.runtime.checkpoint()
		};
		let event = match event {
			Ok(event) => event,
			Err(error) => return self.fail(error),
		};
		let gpu_time = if self.config.enable_gpu_timing {
			match event.device_duration() {
				Ok(value) => match value.checked_add(device_prefix) {
					Some(total) => Some(total),
					None => return self.fail(Error::resource_exhausted("training device time overflow")),
				},
				Err(error) => return self.fail(error),
			}
		} else {
			if let Err(error) = event.wait() {
				return self.fail(error);
			}
			None
		};
		let values = match loss.read_f32() {
			Ok(values) => values,
			Err(error) => return self.fail(error),
		};
		match Self::read_step_scalars(scalars) {
			Ok(observed) => self.step_scalars = observed,
			Err(error) => return self.fail(error),
		}
		self.complete(values[0], gpu_time)
	}

	/// Execute one automatically captured fixed-shape training step.
	///
	/// `prepare` runs on every admitted step and should allocate or refresh the
	/// fixed-shape input batch. `record` runs for the eager warm-up and once more
	/// to capture forward, backward, and AdamW work; later steps replay the owned
	/// program without rebuilding that graph. The returned boolean is `false`
	/// after the configured budget or a cooperative stop decision.
	///
	/// # Errors
	///
	/// Returns lifecycle, preparation, recording, capture, replay, completion,
	/// metric-accounting, timestamp, or callback errors. A whole-program compile
	/// rejection is an observable optimization fallback: the recorded source step
	/// runs eagerly and later steps remain eager until recapture is requested.
	pub fn step<P>(
		&mut self,
		prepare: impl FnOnce() -> Result<P>,
		record: impl FnOnce(P) -> Result<Matrix>,
	) -> Result<bool> {
		self.step_scalars(prepare, |prepared| {
			record(prepared).map(|loss| (loss, Vec::new()))
		})
	}

	/// Execute one training step like [`Self::step`], with the record closure
	/// additionally returning named scalar outputs observed per step.
	///
	/// Each [`StepScalar`] becomes an extra observed output of the captured
	/// program: every replay refreshes it and the lifecycle reads it back on
	/// the same boundary as the loss, making it visible to callbacks (and the
	/// progress bar) through `TrainingCallbackContext::step_scalars`.
	///
	/// # Errors
	///
	/// Returns the same error kinds as [`Self::step`], or an invalid-argument
	/// error when a step scalar is not a scalar F32 matrix.
	pub fn step_scalars<P>(
		&mut self,
		prepare: impl FnOnce() -> Result<P>,
		record: impl FnOnce(P) -> Result<(Matrix, Vec<StepScalar>)>,
	) -> Result<bool> {
		if let Err(error) = self.select_execution_mode(ExecutionMode::Automatic) {
			return self.fail(error);
		}
		if !self.begin_step()? {
			return Ok(false);
		}
		if self.runtime.has_pending_work() {
			return self.fail(Error::failed_precondition(
				"automatic training step requires an empty execution session",
			));
		}
		let prepared = match prepare() {
			Ok(prepared) => prepared,
			Err(error) => return self.fail(error),
		};
		if self.runtime.has_pending_work() {
			self.runtime.abort_pending_work();
			return self.fail(Error::failed_precondition(
				"automatic training preparation may only allocate or refresh inputs",
			));
		}

		// A resumed run (`initial_step > 0`) still requires one local eager warm-up
		// step so stable-resource allocation ordinals exist before sealing inputs
		// and capturing the replay program.
		if self.training_loss_count == 0 {
			self.optimizer.behavior().zero_grad();
			let (loss, scalars) = match record(prepared) {
				Ok(output) => output,
				Err(error) => return self.fail(error),
			};
			self.complete_eager_step(&loss, &scalars, Duration::ZERO)?;
			return Ok(true);
		}

		self.seal_replay_inputs()?;
		if self.program_capture_disabled {
			self.optimizer.behavior().zero_grad();
			let (loss, scalars) = match record(prepared) {
				Ok(output) => output,
				Err(error) => return self.fail(error),
			};
			self.complete_eager_step(&loss, &scalars, Duration::ZERO)?;
			return Ok(true);
		}
		if self.program.is_none() {
			let optimizer = self.optimizer.adamw_mut();
			let optimizer = match optimizer {
				Ok(optimizer) => optimizer,
				Err(error) => return self.fail(error),
			};
			let capture =
				TrainingProgram::capture_preserving_recording(self.runtime, optimizer, || record(prepared));
			match capture {
				Ok(TrainingProgramCapture::Captured(program)) => self.program = Some(*program),
				Ok(TrainingProgramCapture::Rejected {
					error,
					loss,
					scalars,
					optimizer,
				}) => {
					self.complete_capture_fallback(error, loss, scalars, &optimizer)?;
					return Ok(true);
				}
				Err(error) => return self.fail(error),
			}
		} else {
			drop(prepared);
		}
		self.complete_automatic_program_step()?;
		Ok(true)
	}

	fn complete_capture_fallback(
		&mut self,
		error: Error,
		loss: Matrix,
		scalars: Vec<StepScalar>,
		optimizer: &AdamWProgramSignature,
	) -> Result<()> {
		self.program_capture_disabled = true;
		self.program_capture_fallback_count = self.program_capture_fallback_count.saturating_add(1);
		self.last_program_capture_fallback = Some(error.to_string());
		crate::log_warn!(
			crate::LogComponent::ML,
			"training program capture unavailable at step {} ({}); continuing eagerly",
			self.step_count,
			error
		);
		let event = if self.config.enable_gpu_timing {
			self.runtime.checkpoint_timed()
		} else {
			self.runtime.checkpoint()
		};
		let event = match event {
			Ok(event) => event,
			Err(error) => return self.fail(error),
		};
		let gpu_time = if self.config.enable_gpu_timing {
			match event.device_duration() {
				Ok(duration) => Some(duration),
				Err(error) => return self.fail(error),
			}
		} else {
			if let Err(error) = event.wait() {
				return self.fail(error);
			}
			None
		};
		let adamw = self.optimizer.adamw_mut();
		let adamw = match adamw {
			Ok(adamw) => adamw,
			Err(error) => return self.fail(error),
		};
		if let Err(error) = adamw.complete_capture_fallback(optimizer) {
			return self.fail(error);
		}
		let values = match loss.read_f32() {
			Ok(values) => values,
			Err(error) => return self.fail(error),
		};
		match Self::read_step_scalars(&scalars) {
			Ok(observed) => self.step_scalars = observed,
			Err(error) => return self.fail(error),
		}
		self.complete(values[0], gpu_time)
	}

	/// Read back the named step scalars for `self.step_scalars`.
	///
	/// Each value is an observed program output refreshed by the step that
	/// just completed; the readback rides the same per-step boundary as the
	/// loss scalar.
	fn read_step_scalars(scalars: &[StepScalar]) -> Result<Vec<(String, f32)>> {
		let mut observed = Vec::with_capacity(scalars.len());
		for scalar in scalars {
			if !scalar.value.shape().is_empty() || scalar.value.dtype() != DType::F32 {
				return Err(Error::invalid_argument(
					"training step scalars require scalar F32 values",
				));
			}
			let values = scalar.value.read_f32()?;
			observed.push((scalar.name.clone(), values[0]));
		}
		Ok(observed)
	}

	fn complete_automatic_program_step(&mut self) -> Result<()> {
		let program = self
			.program
			.as_mut()
			.ok_or_else(|| Error::internal("automatic training program is missing"));
		let program = match program {
			Ok(program) => program,
			Err(error) => return self.fail(error),
		};
		let optimizer = self.optimizer.adamw_mut();
		let optimizer = match optimizer {
			Ok(optimizer) => optimizer,
			Err(error) => return self.fail(error),
		};
		let completed = if self.config.enable_gpu_timing {
			program
				.replay_timed_and_wait(self.runtime, optimizer)
				.map(|(loss, time)| (loss, Some(time)))
		} else {
			program
				.replay_and_wait(self.runtime, optimizer)
				.map(|loss| (loss, None))
		};
		match completed {
			Ok((loss, time)) => {
				match Self::read_step_scalars(program.step_scalars()) {
					Ok(observed) => self.step_scalars = observed,
					Err(error) => return self.fail(error),
				}
				self.complete(loss, time)
			}
			Err(error) => self.fail(error),
		}
	}

	/// Return the automatically owned program after its capture step.
	pub const fn training_program(&self) -> Option<&TrainingProgram> {
		self.program.as_ref()
	}

	/// Return how many whole-program capture rejections continued eagerly.
	pub const fn program_capture_fallback_count(&self) -> u64 {
		self.program_capture_fallback_count
	}

	/// Return the most recent whole-program capture rejection message.
	pub fn last_program_capture_fallback(&self) -> Option<&str> {
		self.last_program_capture_fallback.as_deref()
	}

	/// Report whether whole-program capture is eligible, active, or ineligible
	/// for this training run, together with the restriction or fallback reason.
	#[must_use]
	pub fn capture_eligibility(&self) -> CaptureEligibility {
		if self.program.is_some() || self.execution_mode == Some(ExecutionMode::Captured) {
			return CaptureEligibility::Active;
		}
		if self.program_capture_disabled {
			let reason = self
				.last_program_capture_fallback
				.clone()
				.unwrap_or_else(|| {
					"whole-program capture rejected and fell back to eager execution".to_owned()
				});
			return CaptureEligibility::Ineligible { reason };
		}
		if !self.optimizer.supports_capture() {
			return CaptureEligibility::Ineligible {
				reason: "captured training currently requires AdamW".to_owned(),
			};
		}
		if self.execution_mode == Some(ExecutionMode::Eager) {
			return CaptureEligibility::Ineligible {
				reason: "training loop is bound to eager execution".to_owned(),
			};
		}
		CaptureEligibility::Eligible
	}

	/// Discard the automatically captured program, or re-enable capture after a
	/// prior rejection, so the next step records a new fixed-shape program after
	/// preparation.
	///
	/// # Errors
	///
	/// Returns an error while a step body is pending or when this loop does not use
	/// [`Training::step`].
	pub fn request_program_recapture(&mut self) -> Result<()> {
		if self.body_pending {
			return Err(Error::failed_precondition(
				"training program recapture requires a completed step",
			));
		}
		if self.execution_mode != Some(ExecutionMode::Automatic) {
			return Err(Error::failed_precondition(
				"training program recapture requires automatic capture",
			));
		}
		self.program = None;
		self.program_capture_disabled = false;
		Ok(())
	}

	/// Seal allocations authored during preparation as stable replay inputs.
	///
	/// On eager steps after the first warm-up, Matrix storage allocated after
	/// `begin_step` and before this call forms the externally retained input
	/// prefix. Later allocations in the same step are classified as stable
	/// capture-local temporaries with exact executable-graph lifetimes. Calling
	/// this on the warm-up step is a no-op so one loop body can be used unchanged.
	/// If this boundary is omitted, `complete_step` conservatively classifies every
	/// allocation in the frame as external.
	///
	/// # Errors
	///
	/// Returns an error without a pending step or when the boundary is repeated.
	pub fn seal_replay_inputs(&mut self) -> Result<()> {
		self.require_pending()?;
		if self.stable_resource_inputs_sealed {
			return self.fail(Error::failed_precondition(
				"training replay inputs may only be sealed once per step",
			));
		}
		if self.stable_resource_frame_open
			&& let Err(error) = self.runtime.seal_stable_resource_inputs()
		{
			return self.fail(error);
		}
		self.stable_resource_inputs_sealed = true;
		Ok(())
	}

	/// Complete one replay of an already captured fixed-shape training program.
	///
	/// # Errors
	///
	/// Returns an unmatched-begin, replay, completion, accounting, or callback error.
	pub fn complete_program_step(&mut self, program: &mut TrainingProgram) -> Result<()> {
		self.complete_program_step_with_device_prefix(program, Duration::ZERO)
	}

	pub(super) fn adamw_mut(&mut self) -> Result<&mut AdamW> {
		self.optimizer.adamw_mut()
	}

	pub(super) fn complete_program_step_with_device_prefix(
		&mut self,
		program: &mut TrainingProgram,
		prefix: Duration,
	) -> Result<()> {
		self.require_pending()?;
		if let Err(error) = self.select_execution_mode(ExecutionMode::Captured) {
			return self.fail(error);
		}
		if let Err(error) = self.seal_stable_resources() {
			return self.fail(error);
		}
		let optimizer = self.optimizer.adamw_mut();
		let optimizer = match optimizer {
			Ok(optimizer) => optimizer,
			Err(error) => return self.fail(error),
		};
		let completed = if self.config.enable_gpu_timing {
			program
				.replay_timed_and_wait(self.runtime, optimizer)
				.map(|(loss, time)| (loss, Some(time)))
		} else {
			program
				.replay_and_wait(self.runtime, optimizer)
				.map(|loss| (loss, None))
		};
		match completed {
			Ok((loss, time)) => {
				let time = time
					.map(|t| {
						t.checked_add(prefix)
							.ok_or_else(|| Error::resource_exhausted("compiled update timing overflow"))
					})
					.transpose()?;
				self.complete(loss, time)
			}
			Err(error) => self.fail(error),
		}
	}

	pub fn record_source_units(&mut self, units: u64) {
		self.pending_source_units = Some(units);
	}

	/// Exclude application work such as validation from wall-rate denominators.
	pub fn exclude_wall_time(&mut self, duration: Duration) {
		self.excluded_wall = self.excluded_wall.saturating_add(duration);
		self.excluded_epoch = self.excluded_epoch.saturating_add(duration);
	}

	pub fn snapshot(&self) -> TrainingSnapshot {
		let epoch_loss = if self.epoch_loss_count == 0 {
			0.0
		} else {
			self.epoch_loss_sum / self.epoch_loss_count as f64
		};
		let training_loss = if self.training_loss_count == 0 {
			0.0
		} else {
			self.training_loss_sum / self.training_loss_count as f64
		};
		TrainingSnapshot {
			step_count: self.step_count,
			total_steps: self.config.total_steps,
			epoch: self.epoch(),
			total_epochs: self.total_epochs(),
			step_in_epoch: self.step_in_epoch(),
			steps_in_epoch: self.steps_in_current_epoch(),
			epoch_boundary: self.is_epoch_boundary(),
			last_step: self.is_last_step(),
			last_loss: self.last_loss,
			last_gpu_time: self.last_gpu_time,
			gpu_timing: self.gpu_timing_stats(),
			gpu_timed_samples: self.gpu_timed_samples,
			gpu_timed_units: self.gpu_timed_units,
			gpu_timed_source_units: self.gpu_timed_source_units,
			total_samples: self.total_samples,
			total_units: self.total_units,
			total_source_units: self.total_source_units,
			epoch_source_units: self.epoch_source_units,
			elapsed: self.start.elapsed().saturating_sub(self.excluded_wall),
			epoch_elapsed: self
				.epoch_start
				.elapsed()
				.saturating_sub(self.excluded_epoch),
			training_mean_loss: training_loss,
			epoch_mean_loss: epoch_loss,
			attempted_updates: self.attempted_updates,
			applied_updates: self.applied_updates,
			skipped_updates: self.skipped_updates,
		}
	}

	/// Return aggregate device timing without submitting or synchronizing work.
	pub fn gpu_timing_stats(&self) -> GpuTimingStats {
		let Some(last) = self.gpu_timing_samples.last().copied() else {
			return GpuTimingStats::default();
		};
		let mut milliseconds = self
			.gpu_timing_samples
			.iter()
			.map(|duration| duration.as_secs_f64() * 1000.0)
			.collect::<Vec<_>>();
		milliseconds.sort_by(f64::total_cmp);
		let count = milliseconds.len();
		let percentile = |probability: f64| {
			let position = probability * (count - 1) as f64;
			let lower = position.floor() as usize;
			let upper = (lower + 1).min(count - 1);
			let fraction = position - lower as f64;
			milliseconds[lower] * (1.0 - fraction) + milliseconds[upper] * fraction
		};
		GpuTimingStats {
			count: count as u64,
			mean_ms: self.gpu_timing_sum.as_secs_f64() * 1000.0 / count as f64,
			min_ms: milliseconds[0],
			max_ms: milliseconds[count - 1],
			median_ms: percentile(0.50),
			p95_ms: percentile(0.95),
			last_ms: last.as_secs_f64() * 1000.0,
		}
	}

	/// Close the lifecycle and fire `on_train_end` exactly once.
	///
	/// # Errors
	///
	/// Returns an error when a begun body was not completed or a callback fails.
	/// Return every metric committed to the shared history, in commit order.
	///
	/// Training epoch metrics are committed by the lifecycle itself before
	/// epoch-end callbacks; validation, caller metrics, and callback-committed
	/// values follow in registration order at each boundary.
	pub fn committed_metrics(&self) -> &[CommittedMetric] {
		&self.committed_metrics
	}

	pub fn finish(mut self) -> Result<TrainingSnapshot> {
		if self.body_pending {
			return self.fail(Error::failed_precondition(
				"cannot finish with an incomplete training step",
			));
		}
		if let Err(error) = self.fire(CallbackPhase::TrainEnd) {
			return self.fail(error);
		}
		let snapshot = self.snapshot();
		self.publish_session_snapshot(Some(TrainingState::Completed));
		Ok(snapshot)
	}

	fn complete(&mut self, loss: f32, gpu_time: Option<Duration>) -> Result<()> {
		self.complete_with_update(loss, gpu_time, true)
	}

	fn complete_with_update(
		&mut self,
		loss: f32,
		gpu_time: Option<Duration>,
		applied: bool,
	) -> Result<()> {
		let batch_size = self
			.pending_step_samples
			.take()
			.unwrap_or(self.config.batch_size);
		let counts = (|| {
			let total_samples = checked_add(self.total_samples, batch_size, "training sample")?;
			let units = batch_size
				.checked_mul(self.config.sequence_length)
				.ok_or_else(|| Error::resource_exhausted("training sequence-unit count overflows u64"))?;
			let total_units = checked_add(self.total_units, units, "training sequence-unit")?;
			let source = match self.pending_source_units {
				Some(value) => value,
				None => fixed_source_units(batch_size, self.config.source_units_per_sample)?,
			};
			let total_source_units =
				checked_add(self.total_source_units, source, "training source-unit")?;
			let epoch_source_units = checked_add(self.epoch_source_units, source, "epoch source unit")?;
			let (gpu_timed_samples, gpu_timed_units, gpu_timed_source_units) = if gpu_time.is_some() {
				(
					checked_add(self.gpu_timed_samples, batch_size, "GPU-timed sample")?,
					checked_add(self.gpu_timed_units, units, "GPU-timed unit")?,
					checked_add(self.gpu_timed_source_units, source, "GPU-timed source unit")?,
				)
			} else {
				(
					self.gpu_timed_samples,
					self.gpu_timed_units,
					self.gpu_timed_source_units,
				)
			};
			Ok((
				total_samples,
				total_units,
				total_source_units,
				epoch_source_units,
				gpu_timed_samples,
				gpu_timed_units,
				gpu_timed_source_units,
			))
		})();
		let (
			total_samples,
			total_units,
			total_source_units,
			epoch_source_units,
			gpu_timed_samples,
			gpu_timed_units,
			gpu_timed_source_units,
		) = match counts {
			Ok(counts) => counts,
			Err(error) => return self.fail(error),
		};
		self.pending_source_units = None;
		self.last_loss = Some(loss);
		self.last_gpu_time = gpu_time;
		if let Some(duration) = gpu_time {
			self.gpu_timing_samples.push(duration);
			self.gpu_timing_sum = self.gpu_timing_sum.saturating_add(duration);
		}
		self.gpu_timed_samples = gpu_timed_samples;
		self.gpu_timed_units = gpu_timed_units;
		self.gpu_timed_source_units = gpu_timed_source_units;
		let loss_weight = if self.sample_weighted_loss {
			batch_size
		} else {
			1
		};
		let weighted_loss = f64::from(loss) * loss_weight as f64;
		self.epoch_loss_sum += weighted_loss;
		self.epoch_loss_count = self.epoch_loss_count.saturating_add(loss_weight);
		self.training_loss_sum += weighted_loss;
		self.training_loss_count = self.training_loss_count.saturating_add(loss_weight);
		self.total_samples = total_samples;
		self.total_units = total_units;
		self.total_source_units = total_source_units;
		self.epoch_source_units = epoch_source_units;
		self.attempted_updates = self.attempted_updates.saturating_add(1);
		if applied {
			self.applied_updates = self.applied_updates.saturating_add(1);
		} else {
			self.skipped_updates = self.skipped_updates.saturating_add(1);
		}
		self.close_stable_resource_frame();
		let snapshot = self.snapshot();
		for metric in &mut self.metrics {
			metric.update_step(snapshot);
		}
		if self.fire_checked(CallbackPhase::StepEnd)? == TrainingControl::Stop {
			self.stop_requested = true;
		}
		if self.is_epoch_boundary() {
			// The lifecycle commits the training epoch metrics before any
			// epoch-end callback fires, so validation, checkpoint monitors,
			// and early stopping read them in commit order at this boundary.
			let epoch_mean_loss = if self.epoch_loss_count == 0 {
				f64::NAN
			} else {
				self.epoch_loss_sum / self.epoch_loss_count as f64
			};
			self.committed_metrics.push(CommittedMetric {
				epoch: self.epoch(),
				step: self.step_count,
				split: "train".to_owned(),
				name: "loss".to_owned(),
				value: epoch_mean_loss,
			});
			// Metric commits follow the lifecycle's own training-loss commit
			// and precede every epoch-end callback, so validation results and
			// monitor decisions read them in commit order at this boundary.
			let snapshot = self.snapshot();
			let committed_metrics = &mut self.committed_metrics;
			let optimizer = &mut self.optimizer;
			let config = &self.config;
			for metric in &mut self.metrics {
				let step_scalars = &self.step_scalars;
				let mut context = TrainingCallbackContext {
					snapshot,
					optimizer: optimizer.callback(),
					config,
					committed_metrics,
					step_scalars,
					excluded_wall_time: Duration::ZERO,
				};
				if let Err(error) = metric.commit_epoch(&mut context) {
					self.stop_requested = true;
					self.body_pending = false;
					return Err(error);
				}
			}
			// Training diagnostics record at epoch cadence on the same bus:
			// the learning rate the completed epoch's updates actually applied
			// and the cumulative whole-program capture fallback count.
			let learning_rate = f64::from(self.optimizer.behavior().learning_rate());
			let fallbacks = self.program_capture_fallback_count;
			let epoch = self.epoch();
			let step = self.step_count;
			self.committed_metrics.push(CommittedMetric {
				epoch,
				step,
				split: "train".to_owned(),
				name: "learning_rate".to_owned(),
				value: learning_rate,
			});
			self.committed_metrics.push(CommittedMetric {
				epoch,
				step,
				split: "train".to_owned(),
				name: "capture_fallbacks".to_owned(),
				value: fallbacks as f64,
			});
			if self.skipped_updates > 0 {
				self.committed_metrics.push(CommittedMetric {
					epoch,
					step,
					split: "train".to_owned(),
					name: "skipped_updates".to_owned(),
					value: self.skipped_updates as f64,
				});
			}
			if self.fire_checked(CallbackPhase::EpochEnd)? == TrainingControl::Stop {
				self.stop_requested = true;
			}
		}
		self.body_pending = false;
		self.publish_session_snapshot(None);
		Ok(())
	}

	fn poll_session_commands(&mut self) {
		let Some(mut session) = self.session.take() else {
			return;
		};
		let can_recapture = self.execution_mode == Some(ExecutionMode::Automatic);
		let actions = session.poll(self.optimizer.behavior_mut(), can_recapture);
		if actions.stop {
			self.stop_requested = true;
		}
		if actions.recapture {
			self.program = None;
			self.program_capture_disabled = false;
		}
		self.session = Some(session);
	}

	fn publish_session_snapshot(&self, terminal: Option<TrainingState>) {
		if let Some(session) = self.session.as_ref() {
			session.session.publish(
				self.snapshot(),
				self.optimizer.behavior().learning_rate(),
				terminal,
			);
		}
	}

	fn fire_checked(&mut self, phase: CallbackPhase) -> Result<TrainingControl> {
		match self.fire(phase) {
			Ok(control) => Ok(control),
			Err(error) => self.fail(error),
		}
	}

	fn fire(&mut self, phase: CallbackPhase) -> Result<TrainingControl> {
		let snapshot = self.snapshot();
		let mut requested = TrainingControl::Continue;
		let committed_metrics = &mut self.committed_metrics;
		let optimizer = &mut self.optimizer;
		let config = &self.config;
		let step_scalars = &self.step_scalars;
		let mut excluded = Duration::ZERO;
		for callback in &mut self.callbacks {
			let mut context = TrainingCallbackContext {
				snapshot,
				optimizer: optimizer.callback(),
				config,
				committed_metrics,
				step_scalars,
				excluded_wall_time: Duration::ZERO,
			};
			let result = match phase {
				CallbackPhase::TrainBegin => callback.on_train_begin(&mut context),
				CallbackPhase::EpochBegin => callback.on_epoch_begin(&mut context),
				CallbackPhase::StepEnd => callback.on_step_end(&mut context),
				CallbackPhase::EpochEnd => callback.on_epoch_end(&mut context),
				CallbackPhase::TrainEnd => callback.on_train_end(&mut context),
			};
			excluded = excluded.saturating_add(context.excluded_wall_time);
			let control = match result {
				Ok(control) => control,
				Err(error) => {
					self.stop_requested = true;
					self.body_pending = false;
					return Err(error);
				}
			};
			if control == TrainingControl::Stop {
				self.stop_requested = true;
				requested = TrainingControl::Stop;
			}
		}
		self.excluded_wall = self.excluded_wall.saturating_add(excluded);
		self.excluded_epoch = self.excluded_epoch.saturating_add(excluded);
		Ok(requested)
	}

	fn require_pending(&mut self) -> Result<()> {
		if self.body_pending {
			Ok(())
		} else {
			self.fail(Error::failed_precondition(
				"training step completion requires begin_step",
			))
		}
	}

	fn fail<T>(&mut self, error: Error) -> Result<T> {
		self.close_stable_resource_frame();
		self.stop_requested = true;
		self.body_pending = false;
		self.publish_session_snapshot(Some(TrainingState::Failed));
		Err(error)
	}

	pub(super) fn fail_composed_step<T>(&mut self, error: Error) -> Result<T> {
		self.fail(error)
	}

	fn seal_stable_resources(&self) -> Result<()> {
		if self.stable_resource_frame_open && !self.stable_resource_inputs_sealed {
			self.runtime.seal_all_stable_resources_external()?;
		}
		Ok(())
	}

	fn select_execution_mode(&mut self, mode: ExecutionMode) -> Result<()> {
		match self.execution_mode {
			Some(existing) if existing != mode => Err(Error::failed_precondition(
				"training loop cannot mix eager and captured step completion",
			)),
			Some(_) => Ok(()),
			None => {
				self.execution_mode = Some(mode);
				Ok(())
			}
		}
	}

	fn close_stable_resource_frame(&mut self) {
		if self.stable_resource_frame_open {
			self.runtime.end_stable_resource_frame();
			self.stable_resource_frame_open = false;
		}
		self.stable_resource_inputs_sealed = false;
	}

	fn has_epochs(&self) -> bool {
		self.config.steps_per_epoch > 0 || !self.epoch_offsets.is_empty()
	}

	fn epoch(&self) -> u64 {
		if self.step_count == 0 || !self.has_epochs() {
			return 0;
		}
		if !self.epoch_offsets.is_empty() {
			return self
				.epoch_offsets
				.partition_point(|end| *end < self.step_count) as u64
				+ 1;
		}
		(self.step_count - 1) / self.config.steps_per_epoch + 1
	}

	fn total_epochs(&self) -> u64 {
		if !self.epoch_offsets.is_empty() {
			return self.epoch_offsets.len() as u64;
		}
		if self.config.steps_per_epoch == 0 || self.config.total_steps == 0 {
			return 0;
		}
		self
			.config
			.total_steps
			.div_ceil(self.config.steps_per_epoch)
	}

	fn step_in_epoch(&self) -> u64 {
		if self.step_count == 0 {
			return 0;
		}
		if !self.epoch_offsets.is_empty() {
			let index = self
				.epoch_offsets
				.partition_point(|end| *end < self.step_count);
			let begin = if index == 0 {
				0
			} else {
				self.epoch_offsets[index - 1]
			};
			return self.step_count - begin;
		}
		if self.config.steps_per_epoch == 0 {
			return self.step_count;
		}
		(self.step_count - 1) % self.config.steps_per_epoch + 1
	}

	fn steps_in_current_epoch(&self) -> u64 {
		if !self.config.epoch_steps.is_empty() {
			let index = self
				.epoch_offsets
				.partition_point(|end| *end < self.step_count.max(1));
			return self.config.epoch_steps[index.min(self.config.epoch_steps.len() - 1)];
		}
		if self.config.steps_per_epoch == 0 {
			return self.config.total_steps;
		}
		if self.config.total_steps > 0 && self.epoch() == self.total_epochs() {
			return self.config.total_steps - (self.epoch() - 1) * self.config.steps_per_epoch;
		}
		self.config.steps_per_epoch
	}

	fn is_last_step(&self) -> bool {
		self.config.total_steps > 0 && self.step_count == self.config.total_steps
	}

	fn is_epoch_boundary(&self) -> bool {
		if self.step_count == 0 || !self.has_epochs() {
			return false;
		}
		if self.is_last_step() {
			return true;
		}
		if !self.epoch_offsets.is_empty() {
			return self.epoch_offsets.binary_search(&self.step_count).is_ok();
		}
		self.step_count.is_multiple_of(self.config.steps_per_epoch)
	}
}

impl Drop for Training<'_, '_> {
	fn drop(&mut self) {
		self.close_stable_resource_frame();
	}
}

fn checked_add(left: u64, right: u64, name: &'static str) -> Result<u64> {
	left
		.checked_add(right)
		.ok_or_else(|| Error::resource_exhausted(format!("{name} count overflows u64")))
}

fn fixed_source_units(batch_size: u64, source_units_per_sample: f64) -> Result<u64> {
	let value = batch_size as f64 * source_units_per_sample;
	if !value.is_finite() || value > u64::MAX as f64 {
		return Err(Error::resource_exhausted(
			"training source-unit count overflows u64",
		));
	}
	Ok(value.round() as u64)
}

fn normalize_epoch_schedule(config: &mut TrainingConfig) -> Result<Vec<u64>> {
	let mut offsets = Vec::with_capacity(config.epoch_steps.len());
	if config.epoch_steps.is_empty() {
		return Ok(offsets);
	}
	let mut sum = 0_u64;
	for steps in &mut config.epoch_steps {
		*steps = (*steps).max(1);
		sum = sum
			.checked_add(*steps)
			.ok_or_else(|| Error::resource_exhausted("training epoch schedule overflows u64"))?;
		offsets.push(sum);
	}
	config.total_steps = sum;
	Ok(offsets)
}

#[cfg(test)]
#[path = "../../../../../test/rs/lib/ml/training_timing_unit.rs"]
mod timing_tests;
