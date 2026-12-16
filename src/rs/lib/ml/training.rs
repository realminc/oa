//! Training lifecycle, captured programs, metrics, and callbacks.
//!
//! `Training` owns the mutable step lifecycle. `TrainingProgram` is the
//! immutable captured executable it may create and replay; they deliberately
//! remain separate types under one subsystem authority.

pub(super) use super::{AdamW, CheckpointOptimizer, Optimizer};

mod callback;
mod compiled_rollout;
mod dqn;
mod metric;
mod ppo;
mod ppo_driver;
mod ppo_program;
mod program;
mod rollout;
mod sac;
mod scheduler;
mod session;
mod target;
#[cfg(feature = "crypto")]
mod trading_rollout;
#[allow(clippy::module_inception)]
mod training;

pub use program::{
	TrainingCompilationStage, TrainingCompilationStageRecord, TrainingCompilationState,
	TrainingProgram,
};
pub use training::{
	CaptureEligibility, CommittedMetric, EvaluationReport, GpuTimingStats, StepScalar, Training,
	TrainingCallbackContext, TrainingConfig, TrainingControl, TrainingEpoch, TrainingFitOptions,
	TrainingHistory, TrainingSnapshot,
};

pub use callback::{
	CheckpointCallback, CsvLoggerCallback, EarlyStopMode, EarlyStoppingCallback, JsonlLoggerCallback,
	LearningRateCallback, PhaseCallback, ProgressBarCallback, SummaryCallback, TrainingCallback,
	TrainingPhase, ValidationCallback, ValidationMetric, ValidationResult,
};
pub use metric::{AccuracyMetric, AccuracyObserver, LossAggregation, LossMetric, TrainingMetric};
pub use scheduler::{
	CosineScheduler, CosineWarmRestartsScheduler, CyclicMode, CyclicScheduler, ExponentialScheduler,
	LinearWarmupCosineScheduler, LrScheduler, MultiStepScheduler, OneCycleScheduler, PlateauMode,
	ReduceOnPlateauScheduler, SequentialScheduler, StepScheduler, WarmupScheduler,
};

pub use super::types::{DqnTrainerConfig, PpoTrainerConfig, SacTrainerConfig};
pub use compiled_rollout::{CompiledCollectionOptions, CompiledRollout};
pub use dqn::{DqnTrainer, DqnTrainerMetrics};
pub use ppo::{PpoTrainer, PpoTrainerMetrics};
pub use ppo_driver::{
	PpoDriverConfig, PpoDriverReport, PpoEvaluationRecord, drive_categorical_ppo,
};
pub use ppo_program::PpoUpdateProgram;
pub use rollout::{RolloutTraining, RolloutTrainingConfig, RolloutTrainingPhase};
pub use sac::{SacTrainer, SacTrainerMetrics};
#[cfg(feature = "crypto")]
pub use trading_rollout::TradingRolloutProgram;

pub use super::types::{TrainingCommandResult, TrainingSessionConfig};
pub use session::{
	TrainingCommand, TrainingCommandDisposition, TrainingCommandError, TrainingCommandKind,
	TrainingMetricSample, TrainingParameterClass, TrainingParameterDesc, TrainingSession,
	TrainingSessionHandlers, TrainingSessionSnapshot, TrainingState, TrainingValue,
	TrainingValueKind,
};

pub(crate) use session::TrainingSessionAttachment;
