//! Runtime construction, execution ownership, storage, and completion.

mod clock_calibration;
mod device;
mod dispatch;
mod dna;
#[doc(hidden)]
pub use dna::fusion::{EpilogueFusionDisabled, SingleHeadSdpaFusionEnabled};
mod event;
mod graph;
mod instance;
mod log;
mod plan;
#[cfg(feature = "window")]
mod presentation;
#[cfg(feature = "window")]
mod presenter;
#[allow(clippy::module_inception)]
mod runtime;
mod session;
mod storage;
mod timer;
#[cfg(feature = "window")]
mod window;

pub use clock_calibration::{ClockCalibration, HostClockDomain};
pub(crate) use device::logical::commands::{RenderingCommands, SyncCommands};
pub(crate) use device::logical::dispatch::{
	BufferAccess, BufferBinding, ComputeDispatch, IndirectDispatch, PushConstant,
};
pub use device::{DeviceKind, DeviceSummary};
#[cfg(feature = "audio")]
pub(crate) use dispatch::{AudioSemanticDispatch, AudioSemanticInput, AudioSemanticOutput};
#[cfg(feature = "image")]
pub(crate) use dispatch::{ImageSemanticDispatch, ImageSemanticInput, ImageSemanticOutput};
pub(crate) use dispatch::{OptionalSemanticDispatch, SemanticDispatch};
#[cfg(feature = "ml")]
pub(crate) use dispatch::{QuantSemanticDispatch, QuantSemanticInput, QuantSemanticOutput};
pub(crate) use dna::kernel::KernelId;
pub(in crate::runtime) use dna::provider::blas::{
	GemmEpilogue, MatmulPreference, MatmulProblem, lower_matmul_nt_plan, plan_matmul_nt_problem,
};
#[allow(unused_imports)]
pub(crate) use dna::provider::blas::{lower_matmul_nt, plan_matmul_nt, plan_matmul_nt_lowered};
#[allow(unused_imports)]
pub(crate) use dna::provider::precision::{
	record_linear_f16, record_matmul_nt_f16, record_sum_f16,
};
pub use event::Event;
pub use graph::semantic::{
	SemanticAccessMode, SemanticAliasDesc, SemanticAutogradDesc, SemanticGraph,
	SemanticLoweringAnalysis, SemanticOpDesc, SemanticOpId, SemanticValueAccess, SemanticValueDesc,
	SemanticValueId,
};
#[doc(hidden)]
pub use log::{__log_should_write, __log_write};
pub use log::{LogComponent, LogLevel, LogOptions};
pub use plan::{
	CapturedResourceDesc, ExecutionBindingDesc, ExecutionBindingRole, ExecutionPlan,
	ExecutionPlanDiagnostics, SemanticStorageBinding,
};
#[cfg(feature = "window")]
pub use presenter::Presenter;
#[allow(unused_imports)]
pub(crate) use runtime::{
	CaptureAttempt, RecordingTransaction, RuntimeHandle, SecretLoweringScope, SemanticLoweringScope,
};
pub use runtime::{DeviceSelection, Runtime, RuntimeBuilder};
#[cfg(feature = "crypto")]
pub(crate) use runtime::{MlDsaDeviceKey, MlKemDeviceKey, MlKemSharedSecret};
#[cfg(feature = "video")]
pub(crate) use runtime::{VideoDecoderBackend, VideoEncoderBackend};
pub(crate) use storage::Storage;
pub use timer::{Timer, TimerDomain};
pub use types::{
	DeviceHardwareInfo, DeviceInfo, DeviceSoftwareInfo, FusionStats, PresentationCapabilities,
	RuntimeRequirements,
};

#[cfg(feature = "window")]
pub use window::SdlWindow;
#[cfg(feature = "window")]
pub(crate) use window::decoration as window_decoration;

pub(crate) use device::Device;
pub(in crate::runtime) use device::DevicePhysical;
pub(in crate::runtime) use device::logical::buffer::Buffer;
pub(crate) use device::logical::buffer::MeshBuffer;
pub(in crate::runtime) use device::logical::command::{
	RecordedCommandBuffer, ReusableCommandBuffer,
};
pub(in crate::runtime) use device::logical::retirement::{
	DeferredRetirement, RetirementService, RetirementTicket,
};
#[allow(unused_imports)]
pub(crate) use device::logical::secret_buffer::SecretErasure;
#[allow(unused_imports)]
pub(in crate::runtime) use device::logical::secret_buffer::{SecretBinding, SecretBuffer};
#[cfg(feature = "window")]
pub(in crate::runtime) use device::logical::swapchain::PresentationSwapchain;
pub(in crate::runtime) use device::logical::timestamp::TimestampPair;
#[cfg(feature = "video")]
pub(crate) use device::logical::video::NativeDecodedFrame;
#[cfg(feature = "video")]
pub(in crate::runtime) use device::logical::video::{DecodeSession, EncodeSession};
pub(crate) use device::logical::{
	SceneDrawCmd, SceneGridDraw, ScenePostDraw, SceneSelectionMaskDraw, SceneShadowDraw,
};
pub(in crate::runtime) use instance::Instance;
#[cfg(feature = "window")]
pub use presentation::PresentationSurface;

pub(crate) use device::logical::pipeline::render::{
	MaterialMipFilter, SurfaceDescriptorArena, SurfaceDescriptorLayouts, UnlitDescriptorArena,
	UnlitDescriptorLayouts,
};
#[allow(unused_imports)]
pub(crate) use device::logical::pipeline::ui::{UiLayouts, UiPipelines};
pub(crate) use device::logical::pipeline::{GraphicsPipeline, decode_spirv_bytes};

pub(crate) use device::logical::image::{NativeRgbaImage, RenderTarget};
pub(crate) use device::logical::transparency::SceneTransparency;

#[cfg(test)]
#[path = "../../../test/rs/lib/runtime/bounded_add_unit.rs"]
mod bounded_add_unit;

#[cfg(test)]
#[path = "../../../test/rs/lib/runtime/compatibility_runtime_unit.rs"]
mod compatibility_runtime_unit;

#[cfg(feature = "window")]
#[path = "runtime/parity.gen.rs"]
mod parity;
#[path = "runtime/type.gen.rs"]
mod types;
