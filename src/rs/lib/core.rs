//! Foundational OA values, metadata, and failure contracts.

pub(crate) mod augmentation;
pub mod callback;
pub mod cli;
mod clip;
mod color;
pub mod config;
pub mod constant;
mod curve;
mod dtype;
mod duration;
pub mod env_flag;
mod error;
pub mod filesystem;
mod joint;
mod json;
mod keyframe;
pub mod log_metrics;
pub mod mapped_file;
pub mod memory;
pub mod operation;
pub mod path;
pub mod perf_stat;
mod pose;
mod skeleton;
mod skin;
pub mod time;
mod track;
pub mod transform;
#[path = "core/type.gen.rs"]
mod types;
pub mod validation;

pub use callback::{Callback, CallbackSet, IteratorContext};
pub use cli::Cli;
pub use clip::{AnimClip, AnimWrapMode};
pub use color::Color;
pub use config::{CheckpointConfig, LogConfig};
pub use constant::{COMPACT_BANNER, REALM_BANNER, VIEWPORT_TITLE, brand_viewport};
pub use curve::AnimCurve;
pub use dtype::{DType, Element, F16};
pub use duration::Duration;
pub use env_flag::{EnvFlag, NumericMode, apply_numeric_mode};
pub use error::{Error, ErrorKind, Result};
pub use filesystem::Filesystem;
pub use joint::{Joint, JointDegreesOfFreedom, JointRotationLimits};
pub(crate) use json::{push_format, push_json_string};
pub use keyframe::{AnimCurveValue, AnimInterpolation, Keyframe};
pub use log_metrics::LogMetrics;
pub use mapped_file::MappedFile;
// Preserve the published foundation path while `matrix` owns the value.
pub use crate::matrix::Matrix;
pub use operation::contract::{
	BufferAccess, OpAttribute, OpAttributeKind, OpAttributeSpec, OpControlFlow, OpDTypeRule,
	OpDifferentiation, OpEffect, OpFusionClass, OpLowering, OpShapeRule, OpValueKind,
	OperationContract,
};
pub use path::Path;
pub use perf_stat::PerfStat;
pub use pose::SkeletonPose;
pub use skeleton::{BoneEdge, Skeleton, SkeletonJoint};
pub use skin::{SkinBinding, SkinInfluence};
pub use time::{Datetime, ScopedTimer, Stopwatch, Timestamp};
pub use track::{
	AnimationClip, AnimationClipData, ClipEvalCursor, DenseSkeletalClip, TrackSamples, TransformTrack,
};
pub use transform::{Transform, quaternion_from_six_d, quaternion_to_six_d};
pub use validation::{Validation, ValidationSeverity};
