//! oa - GPU-first architecture with explicit Vulkan
//!
//! [Realm](https://realm.ws/) · [Developer guide](https://dev.realm.ws/oa/)
//!
//! Experimental Rust port / successor prototype for OA.
//!
//! The target API is organized as a language-like semantic surface:
//! - Semantic value types are re-exported at the root.
//! - Runtime and, once admitted, Device and Event are runtime types.
//! - Stateless operations live in matrix, image, audio, video, vision, render,
//!   ml, and crypto modules.
//!
//! Foundational contracts live under `core`; common types are also re-exported
//! from the crate root. Runtime machinery lives under `runtime`.

#![cfg_attr(not(feature = "full"), allow(dead_code, unused_imports))]

pub mod runtime;

#[path = "../port/vlm/lib.rs"]
pub mod vlm;

#[cfg(feature = "ui")]
#[path = "../port/imgui/lib.rs"]
mod imgui;

mod linalg;

#[cfg(feature = "anim")]
pub mod anim;
#[cfg(feature = "audio")]
pub mod audio;
pub mod compute;
pub mod core;
#[cfg(feature = "crypto")]
pub mod crypto;
#[cfg(feature = "data")]
pub mod data;
#[cfg(feature = "image")]
pub mod image;
#[cfg(feature = "window")]
pub mod input;
pub mod matrix;
#[cfg(feature = "media")]
pub mod media;
#[cfg(feature = "ml")]
pub mod ml;
#[cfg(feature = "net")]
pub mod net;
#[cfg(feature = "plot")]
pub mod plot;
#[cfg(feature = "render")]
pub mod render;
#[cfg(feature = "ui")]
pub mod ui;
#[cfg(feature = "render")]
pub mod usd;
#[cfg(feature = "video")]
pub mod video;
#[cfg(feature = "viewer")]
pub mod viewer;
#[cfg(feature = "vision")]
pub mod vision;

// Re-export the common public vocabulary.
#[cfg(feature = "anim")]
pub use anim::{PlaybackLoopMode, PlaybackState};
#[cfg(feature = "audio")]
pub use audio::{Audio, AudioChannelLayout, AudioEncoder};
#[cfg(feature = "audio-io")]
pub use audio::{AudioCapture, AudioPlayer};
pub use core::transform::Transform;
pub use core::{
	AnimClip, AnimCurve, AnimationClip, BufferAccess, COMPACT_BANNER, Callback, CallbackSet,
	CheckpointConfig, Cli, Color, DType, Datetime, EnvFlag, Error, ErrorKind, F16, Filesystem,
	IteratorContext, Joint, JointDegreesOfFreedom, JointRotationLimits, Keyframe, LogConfig,
	LogMetrics, MappedFile, NumericMode, OpAttribute, OpAttributeKind, OpAttributeSpec,
	OpControlFlow, OpDTypeRule, OpDifferentiation, OpEffect, OpFusionClass, OpLowering, OpShapeRule,
	OpValueKind, OperationContract, Path, PerfStat, REALM_BANNER, Result, ScopedTimer, Skeleton,
	SkeletonJoint, SkeletonPose, SkinBinding, SkinInfluence, Stopwatch, Timestamp, VIEWPORT_TITLE,
	Validation, ValidationSeverity, apply_numeric_mode, brand_viewport,
};
#[cfg(feature = "crypto")]
pub use crypto::pqc::{Keypair, PublicKey, SecretKey, Signature};
#[cfg(feature = "crypto")]
pub use crypto::{Hash, Hasher, MerkleProof, MerkleTree, SecureBuffer, Shake128, Shake256};
#[cfg(feature = "data")]
pub use data::{
	Batch, DataFrame, DataFrameView, DataLoader, DataLoaderConfig, Dataset, OhlcvDataset, OhlcvView,
	OhlcvWindowConfig, OhlcvWindows, Sample, Series, SeriesView, SeriesViewMut, SplitResult, Subset,
	UnixTimeUnit,
};
#[cfg(feature = "image")]
pub use image::{Image, ImageFormat, ImageLayout};
pub use matrix::Matrix;
#[cfg(feature = "media")]
pub use media::MediaPlayer;
#[cfg(feature = "net")]
pub use net::{
	MCP_LATEST_PROTOCOL_VERSION, McpArguments, McpCacheScope, McpServer, McpServerConfig,
	McpTextResource, McpTool, McpToolResult, TcpFramed, TcpListener, TcpStream,
};
#[cfg(feature = "render")]
pub use render::{
	Aabb, AlphaMode, Camera, CameraProjection, EnvironmentLight, EnvironmentLightType,
	FlatColorMaterial, Material, MaterialId, PhysicalSkyLight, SceneMaterial, StudioSkyLight,
	SurfaceMaterial, Texture, TextureHandle, UnlitMaterial,
};
#[cfg(feature = "video")]
pub use video::{
	VideoDecoder, VideoDemuxer, VideoEncoder, VideoFrame, VideoMuxer, VideoPlayer, VideoRecorder,
};

#[cfg(feature = "window")]
pub use input::{
	INPUT_MOD_ALT, INPUT_MOD_CTRL, INPUT_MOD_NONE, INPUT_MOD_SHIFT, INPUT_MOD_SUPER, InputEvent,
	InputEventKind, InputModifiers, InputState, Key, MotionSpeed, PinchPhase, ScrollGesture,
};
pub use runtime::{
	CapturedResourceDesc, ClockCalibration, DeviceHardwareInfo, DeviceInfo, DeviceKind,
	DeviceSelection, DeviceSoftwareInfo, DeviceSummary, Event, ExecutionBindingDesc,
	ExecutionBindingRole, ExecutionPlan, ExecutionPlanDiagnostics, FusionStats, HostClockDomain,
	LogComponent, LogLevel, LogOptions, Runtime, RuntimeBuilder, RuntimeRequirements,
	SemanticAccessMode, SemanticAliasDesc, SemanticAutogradDesc, SemanticGraph,
	SemanticLoweringAnalysis, SemanticOpDesc, SemanticOpId, SemanticStorageBinding,
	SemanticValueAccess, SemanticValueDesc, SemanticValueId, Timer, TimerDomain,
};
#[cfg(feature = "window")]
pub use runtime::{Presenter, SdlWindow};
#[cfg(feature = "ui")]
pub use ui::{
	FontId, GlyphInfo, NodeCanvas, NodeCanvasGrid, NodeCanvasHit, NodeCanvasHitItem, NodeCanvasState,
	PixelRect, PositionedGlyph, TextAtlas, TextLayout, TextLayoutConfig, Ui, UiAlign, UiDirection,
	UiEdge, UiLayout, UiSizing, UiStyle, UiTabBarResult, UiTabBarState, UiTabItem, UiTreeRowConfig,
	UiTreeRowResult, WorldAabb,
};
#[cfg(feature = "viewer")]
pub use viewer::{
	SharedItem, TrainingPreviewFrame, TrainingViewerConfig, TrainingViewerSource, Viewer,
	ViewerAudioView, ViewerCanvasBackground, ViewerConfig, ViewerLiveCapabilities, ViewerLiveSource,
	ViewerMode, Workspace, WorkspaceItem, WorkspaceNode,
};
