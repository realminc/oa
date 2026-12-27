//! Bounded multi-worker E-core background Slang compiler pool; each worker owns
//! its own independent Slang session and no Device or GPU resource.
use super::{CompiledChain, SlangCompiler, SlangStage, validate_with_spirv_tools};
use crate::runtime::{
	dna::{fusion::census::JitOutcome, ir::elementwise::Program},
	scheduler::{HostTopology, lower_current_thread_priority, pin_current_thread},
};
use std::sync::{Arc, Mutex};

/// Compilations waiting on the background compiler pool; together with the
/// admission bound this caps total compile work per device lifetime.
const MAX_QUEUED_COMPILATIONS: usize = 32;

/// Payload submitted to the background Slang compiler pool.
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

/// Validated SPIR-V output returned by the background compiler pool.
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

/// Bounded background compiler pool: Slang compilation, `spirv-val` and ABI
/// reflection run off the admission path across N topology-pinned background
/// workers (E-cores on hybrid CPUs) where each worker owns an independent Slang
/// session and never touches command recording, device state or GPU resources.
pub(in crate::runtime) struct CompileWorker {
	pub(in crate::runtime) requests: std::sync::mpsc::SyncSender<CompileRequest>,
	pub(in crate::runtime) results: std::sync::mpsc::Receiver<CompileResult>,
	/// Detached workers exit once the request channel closes; joining is never
	/// required because each worker owns every resource it touches.
	_threads: Vec<std::thread::JoinHandle<()>>,
}

impl CompileWorker {
	pub(in crate::runtime) fn spawn(compiler: SlangCompiler) -> std::io::Result<Self> {
		let topology = HostTopology::cached();
		let target_workers = topology.recommended_jit_workers();
		let bg_cpus = topology.default_background_cpus();
		Self::spawn_with_workers(compiler, target_workers, &bg_cpus)
	}

	pub(in crate::runtime) fn spawn_with_workers(
		compiler: SlangCompiler,
		target_workers: usize,
		pin_cpus: &[u32],
	) -> std::io::Result<Self> {
		let target_workers = target_workers.max(1);
		let mut sessions = Vec::with_capacity(target_workers);
		for _ in 1..target_workers {
			match compiler.clone_session() {
				Ok(cloned) => sessions.push(cloned),
				Err(_) => break,
			}
		}
		sessions.push(compiler);

		let (requests, inbox) = std::sync::mpsc::sync_channel(MAX_QUEUED_COMPILATIONS);
		let (results, outbox) = std::sync::mpsc::channel();
		let shared_inbox = Arc::new(Mutex::new(inbox));
		let mut threads = Vec::with_capacity(sessions.len());
		for (idx, session) in sessions.into_iter().enumerate() {
			let inbox_clone = Arc::clone(&shared_inbox);
			let outbox_clone = results.clone();
			let pin_cpu = pin_cpus.get(idx % pin_cpus.len().max(1)).copied();
			let thread = std::thread::Builder::new()
				.name(format!("oa-jit-compile-{idx}"))
				.spawn(move || compile_worker_main(session, inbox_clone, outbox_clone, pin_cpu))?;
			threads.push(thread);
		}
		Ok(Self {
			requests,
			results: outbox,
			_threads: threads,
		})
	}
}

fn compile_worker_main(
	compiler: SlangCompiler,
	inbox: Arc<Mutex<std::sync::mpsc::Receiver<CompileRequest>>>,
	outbox: std::sync::mpsc::Sender<CompileResult>,
	pin_cpu: Option<u32>,
) {
	if let Some(cpu) = pin_cpu {
		pin_current_thread(&[cpu]);
	}
	lower_current_thread_priority();

	loop {
		let request = match inbox.lock() {
			Ok(rx) => match rx.recv() {
				Ok(req) => req,
				Err(_) => return,
			},
			Err(_) => return,
		};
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
