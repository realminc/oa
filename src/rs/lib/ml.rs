//! Machine-learning operations, differentiation, layers, and optimizers.

mod autograd;
pub mod byte;
mod checkpoint;
pub mod distributed;
pub mod flow;
pub mod loss;
pub mod matrix;
#[cfg(feature = "net")]
#[path = "ml/training/mcp.rs"]
pub mod mcp_training;
pub mod metric;
mod model_file;
mod module;
pub mod nn;
pub mod onnx;
pub mod optim;
mod parameter;
pub mod precision;
mod random;
mod rl;
pub mod tokenizer;
pub mod training;
mod validation;
mod weights;

pub use autograd::GradientTape;
pub use checkpoint::run_state::{
	CheckpointCriteriaState, EarlyStoppingState, RngStreamPosition, RunState, capture_rng_states,
	load_run_state, restore_rng_states, save_run_state,
};
pub use checkpoint::{
	CheckpointManager, PartialLoadResult, load_checkpoint, load_checkpoint_on, load_weights,
	load_weights_on, load_weights_partial_on, save_checkpoint, save_weights,
};
pub use checkpoint::{
	DenseArtifactTensor, ModuleArtifact, ModuleArtifactMetadata, save_dense_artifact,
	save_module_artifact,
};
pub use distributed::{InProcessGroup, ProcessGroup, ReduceOp};
#[cfg(feature = "net")]
pub use distributed::{TcpProcessGroup, TcpRendezvous};
pub use matrix::{QuantMatrix, Quantization, UpsampleMode};
#[cfg(feature = "net")]
pub use mcp_training::{McpTraining, McpTrainingConfig};
pub use module::{
	Module, ModuleRegistry, NamedBuffer, NamedParameter, NamedRngState, NamedStateU32, ScopedEval,
};
pub use onnx::OnnxGraph;
pub use optim::{Adam, AdamW, CheckpointOptimizer, Muon, NoOpOptimizer, Optimizer, Sgd};
pub use parameter::Parameter;
pub use precision::{EffectivePrecision, PrecisionPolicy, PrecisionScope, StoragePrecision};
pub use rl::environment::{
	CompiledEnvironment, EnvironmentSpace, EnvironmentSpaceKind, EnvironmentSpec,
	EnvironmentTransition,
};
pub use rl::policy::{ContinuousPolicyResult, PolicyResult};
pub use rl::replay::{
	ReplayBatch, ReplayBuffer, ReplayBufferState, ReplayConfig, ReplayTransition,
};
pub use rl::rollout::{RolloutBatch, RolloutBuffer, RolloutConfig, RolloutTransition};
pub use rl::{
	ActorCritic, ActorCriticOutput, CategoricalActorCritic, RolloutCollector, RolloutCollectorMetrics,
};
pub use rl::{advantage, environment, evaluation, policy, replay, rollout};
pub use tokenizer::{BpeMerge, BpeTokenizer};
#[cfg(feature = "crypto")]
pub use training::TradingRolloutProgram;
pub use training::{
	AccuracyMetric, AccuracyObserver, CaptureEligibility, CheckpointCallback, CommittedMetric,
	CompiledCollectionOptions, CompiledRollout, CosineScheduler, CosineWarmRestartsScheduler,
	CsvLoggerCallback, CyclicMode, CyclicScheduler, DqnTrainer, DqnTrainerConfig, DqnTrainerMetrics,
	EarlyStopMode, EarlyStoppingCallback, EvaluationReport, ExponentialScheduler, GpuTimingStats,
	JsonlLoggerCallback, LearningRateCallback, LinearWarmupCosineScheduler, LossAggregation,
	LossMetric, LrScheduler, MultiStepScheduler, OneCycleScheduler, PhaseCallback, PlateauMode,
	PpoTrainer, PpoTrainerConfig, PpoTrainerMetrics, PpoUpdateProgram, ProgressBarCallback,
	ReduceOnPlateauScheduler, RolloutTraining, RolloutTrainingConfig, RolloutTrainingPhase,
	SacTrainer, SacTrainerConfig, SacTrainerMetrics, SequentialScheduler, StepScalar, StepScheduler,
	SummaryCallback, Training, TrainingCallback, TrainingCallbackContext, TrainingCommand,
	TrainingCommandDisposition, TrainingCommandError, TrainingCommandKind, TrainingCommandResult,
	TrainingCompilationStage, TrainingCompilationStageRecord, TrainingCompilationState,
	TrainingConfig, TrainingControl, TrainingEpoch, TrainingFitOptions, TrainingHistory,
	TrainingMetric, TrainingMetricSample, TrainingParameterClass, TrainingParameterDesc,
	TrainingPhase, TrainingProgram, TrainingSession, TrainingSessionConfig, TrainingSessionHandlers,
	TrainingSessionSnapshot, TrainingSnapshot, TrainingState, TrainingValue, TrainingValueKind,
	ValidationCallback, ValidationMetric, ValidationResult, WarmupScheduler,
};
pub use types::{CategoricalActorCriticConfig, CheckpointManagerConfig, RolloutCollectorConfig};
pub use weights::SafeTensorsSource;

#[cfg(feature = "crypto")]
#[path = "ml/parity.gen.rs"]
mod parity;
#[path = "ml/type.gen.rs"]
mod types;

impl Default for types::McpTrainingConfig {
	fn default() -> Self {
		Self {
			enable_commands: true,
			enable_pause_resume: true,
			enable_checkpoint: true,
			enable_evaluate: true,
			enable_set_parameter: true,
			enable_recapture: true,
			enable_stop: false,
		}
	}
}
