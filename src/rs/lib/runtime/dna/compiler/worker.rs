//! Bounded compiler worker; owns its Slang session and no Device or GPU resource.
//! Donor: device/jit.rs; channel bounds and detached-owner lifecycle unchanged.
use super::{CompiledChain, SlangCompiler, SlangStage, validate_with_spirv_tools};
use crate::runtime::dna::{fusion::census::JitOutcome, ir::elementwise::Program};

/// Compilations waiting on the single background worker; together with the
/// admission bound this caps total compile work per device lifetime.
const MAX_QUEUED_COMPILATIONS: usize = 16;

/// Payload submitted to the background Slang compiler worker.
pub(in crate::runtime) enum CompileTask {
	Elementwise(Program),
	ShaderStage {
		key: Vec<u8>,
		source: String,
		entry: &'static str,
		stage: SlangStage,
	},
}

/// One queued specialization: everything the worker needs to compile the
/// program or shader stage for the device's descriptor profile.
pub(in crate::runtime) struct CompileRequest {
	pub(in crate::runtime) task: CompileTask,
	pub(in crate::runtime) bounded: bool,
}

/// Validated SPIR-V output returned by the background compiler worker.
pub(in crate::runtime) enum CompileArtifact {
	Chain(CompiledChain),
	StageWords {
		words: Vec<u32>,
		compile_time: std::time::Duration,
	},
}

/// Folded back under the jit lock by the next admission, record lookup or
/// persistence snapshot. A failed outcome becomes a negative admission.
pub(in crate::runtime) struct CompileResult {
	pub(in crate::runtime) key: Vec<u8>,
	pub(in crate::runtime) compiler_version: String,
	pub(in crate::runtime) result: Result<CompileArtifact, JitOutcome>,
}

/// Bounded background compiler: Slang compilation, `spirv-val` and ABI
/// reflection run off the admission path on one worker that owns the compiler
/// session. The worker never borrows the thread-affine Runtime and never
/// touches command recording, device state or GPU resources.
pub(in crate::runtime) struct CompileWorker {
	pub(in crate::runtime) requests: std::sync::mpsc::SyncSender<CompileRequest>,
	pub(in crate::runtime) results: std::sync::mpsc::Receiver<CompileResult>,
	/// The detached worker exits once the request channel closes; joining is
	/// never required because it owns every resource it touches.
	_thread: std::thread::JoinHandle<()>,
}

impl CompileWorker {
	pub(in crate::runtime) fn spawn(compiler: SlangCompiler) -> std::io::Result<Self> {
		let (requests, inbox) = std::sync::mpsc::sync_channel(MAX_QUEUED_COMPILATIONS);
		let (results, outbox) = std::sync::mpsc::channel();
		let thread = std::thread::Builder::new()
			.name("oa-jit-compile".into())
			.spawn(move || compile_worker_main(compiler, inbox, results))?;
		Ok(Self {
			requests,
			results: outbox,
			_thread: thread,
		})
	}
}

fn compile_worker_main(
	compiler: SlangCompiler,
	inbox: std::sync::mpsc::Receiver<CompileRequest>,
	outbox: std::sync::mpsc::Sender<CompileResult>,
) {
	while let Ok(request) = inbox.recv() {
		let (key, result) = match request.task {
			CompileTask::Elementwise(program) => {
				let key = program.artifact_key();
				let compiled = compiler
					.compile_program(&program, request.bounded)
					.map(CompileArtifact::Chain)
					.map_err(|error| {
						crate::log_warn!(
							crate::LogComponent::RUNTIME,
							"JIT specialization admission rejected: {error:?}"
						);
						JitOutcome::CompileRejected
					});
				(key, compiled)
			}
			CompileTask::ShaderStage {
				key,
				source,
				entry,
				stage,
			} => {
				let started = std::time::Instant::now();
				let compiled = compiler
					.compile_stage_source(&source, entry, stage, request.bounded)
					.and_then(|words| {
						validate_with_spirv_tools(&words, request.bounded)?;
						Ok(CompileArtifact::StageWords {
							words,
							compile_time: started.elapsed(),
						})
					})
					.map_err(|error| {
						crate::log_warn!(
							crate::LogComponent::RUNTIME,
							"JIT shader-stage specialization rejected: {error:?}"
						);
						JitOutcome::CompileRejected
					});
				(key, compiled)
			}
		};
		let result = CompileResult {
			key,
			compiler_version: compiler.version.clone(),
			result,
		};
		if outbox.send(result).is_err() {
			return;
		}
	}
}
