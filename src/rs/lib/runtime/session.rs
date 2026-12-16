use std::sync::Arc;

use std::collections::BTreeMap;

#[cfg(feature = "audio")]
use crate::Audio;
#[cfg(feature = "image")]
use crate::Image;
#[cfg(feature = "ml")]
use crate::ml::QuantMatrix;
use crate::{Error, Matrix, OpValueKind, Result, matrix::MatrixSemantic};

#[cfg(feature = "audio")]
use super::{AudioSemanticDispatch, AudioSemanticInput, AudioSemanticOutput};
use super::{
	Buffer, BufferAccess, BufferBinding, ComputeDispatch, Device, OptionalSemanticDispatch,
	PushConstant, SemanticDispatch, SemanticGraph, SemanticValueDesc, SemanticValueId, Storage,
	dna::fusion, graph::executable::ExecutableGraph, storage::ReadinessSnapshot,
};
#[cfg(feature = "image")]
use super::{ImageSemanticDispatch, ImageSemanticInput, ImageSemanticOutput};
#[cfg(feature = "ml")]
use super::{QuantSemanticDispatch, QuantSemanticInput, QuantSemanticOutput};

#[cfg(feature = "video")]
use super::{
	device::logical::video::{
		DecodeSession, DecodedPlaneCopy, EncodePlaneCopy, EncodeSession, PreparedDecode,
		PreparedEncode, RetainedDecode, RetainedEncode,
	},
	graph::executable::{GraphNode, QueueFamilies},
};

#[cfg(feature = "video")]
pub(super) enum RecordedDecodeStep {
	Picture(PreparedDecode),
	Planes(Arc<DecodedPlaneCopy>, crate::video::DevicePlanar),
}

/// One captured encode frame: `input`/`planes` stage plane buffers into the
/// slot's input image (skipped when the input already came from conversion),
/// and `picture` freezes the session's encode position.
#[cfg(feature = "video")]
pub(super) struct RecordedEncodeStep {
	pub(super) input: Option<Arc<EncodePlaneCopy>>,
	pub(super) planes: Vec<crate::runtime::Storage>,
	pub(super) picture: PreparedEncode,
}

/// Private mutable eager-recording owner for one runtime.
pub(super) struct ExecutionSession {
	graphs: Vec<ExecutableGraph>,
	outputs: Vec<Storage>,
	capture_output_readiness: Option<Vec<(Storage, ReadinessSnapshot)>>,
	capture_created_storage: Vec<Storage>,
	semantic: SemanticGraph,
	semantic_values: BTreeMap<SemanticValueKey, SemanticValueBinding>,
	semantic_storage: BTreeMap<SemanticValueId, Storage>,
	stable_resources: Vec<Storage>,
	stable_resource_cursor: usize,
	stable_resource_count: usize,
	stable_external_resource_count: usize,
	stable_resource_frame_active: bool,
	stable_resource_inputs_sealed: bool,
	semantic_lowering: Option<SemanticLoweringState>,
}

pub(super) struct PendingExecution {
	pub(super) graph: ExecutableGraph,
	outputs: Vec<Storage>,
	pub(super) semantic: SemanticGraph,
	stable_resources: Vec<StableResourceSnapshot>,
	semantic_bindings: Vec<SemanticStorageSnapshot>,
	observed_outputs: Vec<Storage>,
}

#[derive(Clone)]
pub(super) struct StableResourceSnapshot {
	pub(super) storage: Storage,
	pub(super) replay_input: bool,
	pub(super) transient: bool,
}

#[derive(Clone)]
struct SemanticValueBinding {
	value: SemanticValueId,
	storage: Storage,
}

struct SemanticLoweringState {
	depth: usize,
	first_graph: usize,
	first_output: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SemanticValueKey {
	Matrix(u64),
	#[cfg(feature = "audio")]
	Audio(u64),
	#[cfg(feature = "image")]
	Image(u64),
	#[cfg(feature = "ml")]
	QuantMatrix(u64),
}

#[derive(Clone)]
pub(super) struct SemanticStorageSnapshot {
	pub(super) value: SemanticValueId,
	pub(super) storage: Storage,
}

impl ExecutionSession {
	pub(super) fn new() -> Self {
		Self {
			graphs: Vec::new(),
			outputs: Vec::new(),
			capture_output_readiness: None,
			capture_created_storage: Vec::new(),
			semantic: SemanticGraph::new(),
			semantic_values: BTreeMap::new(),
			semantic_storage: BTreeMap::new(),
			stable_resources: Vec::new(),
			stable_resource_cursor: 0,
			stable_resource_count: 0,
			stable_external_resource_count: 0,
			stable_resource_frame_active: false,
			stable_resource_inputs_sealed: false,
			semantic_lowering: None,
		}
	}

	pub(super) fn begin_capture(&mut self) -> Result<()> {
		if self.capture_output_readiness.is_some() {
			return Err(Error::failed_precondition(
				"nested execution capture is not supported",
			));
		}
		self.capture_output_readiness = Some(Vec::new());
		self.capture_created_storage.clear();
		Ok(())
	}

	pub(super) fn end_capture(&mut self) {
		self.capture_output_readiness = None;
		self.capture_created_storage.clear();
	}

	pub(super) fn begin_semantic_lowering(&mut self) -> Result<()> {
		if let Some(lowering) = &mut self.semantic_lowering {
			lowering.depth = lowering
				.depth
				.checked_add(1)
				.ok_or_else(|| Error::resource_exhausted("semantic lowering depth exhausted"))?;
			return Ok(());
		}
		self.semantic_lowering = Some(SemanticLoweringState {
			depth: 1,
			first_graph: self.graphs.len(),
			first_output: self.outputs.len(),
		});
		Ok(())
	}

	pub(super) fn finish_semantic_lowering(
		&mut self,
		semantic: SemanticDispatch<'_>,
	) -> Result<Option<super::SemanticOpId>> {
		let contract = semantic.contract;
		self.finish_lowering_with(contract, |candidate, values, storage| {
			admit_semantic_dispatch(candidate, values, storage, &semantic)
		})
	}

	pub(super) fn finish_optional_semantic_lowering(
		&mut self,
		semantic: OptionalSemanticDispatch<'_>,
	) -> Result<Option<super::SemanticOpId>> {
		let contract = semantic.contract;
		self.finish_lowering_with(contract, |candidate, values, storage| {
			admit_optional_semantic_dispatch(candidate, values, storage, &semantic)
		})
	}

	#[cfg(feature = "ml")]
	pub(super) fn finish_quant_semantic_lowering(
		&mut self,
		semantic: QuantSemanticDispatch<'_>,
	) -> Result<Option<super::SemanticOpId>> {
		let contract = semantic.contract;
		self.finish_lowering_with(contract, |candidate, values, storage| {
			admit_quant_semantic_dispatch(candidate, values, storage, &semantic)
		})
	}

	fn finish_lowering_with(
		&mut self,
		contract: crate::OperationContract,
		admit: impl FnOnce(
			&mut SemanticGraph,
			&mut BTreeMap<SemanticValueKey, SemanticValueBinding>,
			&mut BTreeMap<SemanticValueId, Storage>,
		) -> Result<super::SemanticOpId>,
	) -> Result<Option<super::SemanticOpId>> {
		let lowering = self.semantic_lowering.as_mut().ok_or_else(|| {
			Error::failed_precondition("semantic lowering commit has no matching begin")
		})?;
		if lowering.depth > 1 {
			lowering.depth -= 1;
			return Ok(None);
		}
		let lowering = self
			.semantic_lowering
			.take()
			.expect("validated semantic lowering state");
		if lowering.first_graph == self.graphs.len() {
			return Ok(None);
		}

		let mut candidate = self.semantic.clone();
		let mut values = self.semantic_values.clone();
		let mut storage = self.semantic_storage.clone();
		let operation = match admit(&mut candidate, &mut values, &mut storage) {
			Ok(operation) => operation,
			Err(error) => {
				self.rollback_semantic_lowering(lowering);
				return Err(error);
			}
		};
		if let Err(error) = candidate.validate() {
			self.rollback_semantic_lowering(lowering);
			return Err(error);
		}
		for graph in &mut self.graphs[lowering.first_graph..] {
			graph.attach_composite_semantic(operation, contract.name(), contract.hash())?;
		}
		self.semantic = candidate;
		self.semantic_values = values;
		self.semantic_storage = storage;
		Ok(Some(operation))
	}

	pub(super) fn cancel_semantic_lowering(&mut self) {
		let Some(lowering) = &mut self.semantic_lowering else {
			return;
		};
		if lowering.depth > 1 {
			lowering.depth -= 1;
			return;
		}
		let lowering = self
			.semantic_lowering
			.take()
			.expect("validated semantic lowering state");
		self.rollback_semantic_lowering(lowering);
	}

	fn rollback_semantic_lowering(&mut self, lowering: SemanticLoweringState) {
		self.graphs.truncate(lowering.first_graph);
		self.rollback_outputs_from(lowering.first_output);
	}

	pub(super) fn create_storage(&mut self, device: &Arc<Device>, bytes: &[u8]) -> Result<Storage> {
		if !self.stable_resource_frame_active || bytes.is_empty() {
			let storage = Storage::new_from_bytes(device, bytes)?;
			self.track_capture_created(&storage);
			return Ok(storage);
		}
		let slot = self.stable_resource_cursor;
		self.stable_resource_cursor = self
			.stable_resource_cursor
			.checked_add(1)
			.ok_or_else(|| Error::resource_exhausted("stable resource cursor exhausted"))?;
		if let Some(existing) = self.stable_resources.get(slot)
			&& existing.byte_len() == bytes.len()
		{
			existing.prepare_reuse(bytes)?;
			return Ok(existing.clone());
		}
		let storage = Storage::new_from_bytes(device, bytes)?;
		self.track_capture_created(&storage);
		if slot < self.stable_resources.len() {
			self.stable_resources[slot] = storage.clone();
		} else {
			self.stable_resources.push(storage.clone());
		}
		Ok(storage)
	}

	/// Allocate storage for a full GPU write without uploading placeholder bytes.
	pub(super) fn create_output_storage(
		&mut self,
		device: &Arc<Device>,
		byte_len: usize,
	) -> Result<Storage> {
		if !self.stable_resource_frame_active || byte_len == 0 {
			let storage = Storage::uninitialized(device, byte_len)?;
			self.track_capture_created(&storage);
			return Ok(storage);
		}
		let slot = self.stable_resource_cursor;
		self.stable_resource_cursor = self
			.stable_resource_cursor
			.checked_add(1)
			.ok_or_else(|| Error::resource_exhausted("stable resource cursor exhausted"))?;
		if let Some(existing) = self.stable_resources.get(slot)
			&& existing.byte_len() == byte_len
		{
			existing.prepare_reuse_uninitialized(byte_len)?;
			return Ok(existing.clone());
		}
		let storage = Storage::uninitialized(device, byte_len)?;
		self.track_capture_created(&storage);
		if slot < self.stable_resources.len() {
			self.stable_resources[slot] = storage.clone();
		} else {
			self.stable_resources.push(storage.clone());
		}
		Ok(storage)
	}

	fn track_capture_created(&mut self, storage: &Storage) {
		if self.capture_output_readiness.is_some() {
			self.capture_created_storage.push(storage.clone());
		}
	}

	pub(super) fn begin_stable_resource_frame(&mut self) -> Result<()> {
		if self.stable_resource_frame_active {
			return Err(Error::failed_precondition(
				"stable resource frames cannot be nested",
			));
		}
		self.stable_resource_cursor = 0;
		self.stable_resource_frame_active = true;
		self.stable_resource_inputs_sealed = false;
		Ok(())
	}

	pub(super) fn seal_all_stable_resources_external(&mut self) -> Result<()> {
		self.seal_stable_resource_inputs()
	}

	pub(super) fn seal_stable_resource_inputs(&mut self) -> Result<()> {
		if !self.stable_resource_frame_active || self.stable_resource_inputs_sealed {
			return Err(Error::failed_precondition(
				"stable resource inputs require one active unsealed frame",
			));
		}
		self.stable_external_resource_count = self.stable_resource_cursor;
		self.stable_resource_inputs_sealed = true;
		Ok(())
	}

	pub(super) fn end_stable_resource_frame(&mut self) {
		if !self.stable_resource_frame_active {
			return;
		}
		if self.stable_resource_inputs_sealed {
			self.stable_resource_count = self.stable_resource_cursor;
			self.stable_resources.truncate(self.stable_resource_count);
		}
		self.stable_resource_cursor = 0;
		self.stable_resource_frame_active = false;
		self.stable_resource_inputs_sealed = false;
	}

	pub(super) fn release_stable_transient_resources(&mut self, retired: &[Buffer]) {
		let used = if self.stable_resource_frame_active {
			self.stable_resource_cursor
		} else {
			self.stable_resource_count
		};
		for storage in self
			.stable_resources
			.iter()
			.take(used)
			.skip(self.stable_external_resource_count)
		{
			if let Some(buffer) = storage.buffer()
				&& retired.iter().any(|candidate| candidate.same_as(buffer))
			{
				buffer.disable_recycling();
			}
		}
		self
			.stable_resources
			.truncate(self.stable_external_resource_count);
		self.stable_resource_count = self.stable_external_resource_count;
		if self.stable_resource_frame_active {
			self.stable_resource_cursor = self.stable_external_resource_count;
		}
	}

	pub(super) fn record_physical_lowering(
		&mut self,
		device: &Arc<Device>,
		dispatch: ComputeDispatch<'_>,
	) -> Result<()> {
		if self.semantic_lowering.is_none() {
			return Err(Error::failed_precondition(
				"physical lowering dispatch requires an active semantic lowering",
			));
		}
		self.record_impl(device, dispatch, &[])
	}

	pub(super) fn record_semantic(
		&mut self,
		device: &Arc<Device>,
		dispatch: ComputeDispatch<'_>,
		semantic: SemanticDispatch<'_>,
	) -> Result<()> {
		self.record_impl(device, dispatch, std::slice::from_ref(&semantic))
	}

	/// Record one extension-kernel dispatch through the normal graph path.
	///
	/// Extension nodes carry no semantic operations; they participate in
	/// batching, barriers, capture, and output-readiness tracking exactly like
	/// physical lowering dispatches, inside or outside an active lowering.
	pub(super) fn record_extension(
		&mut self,
		device: &Arc<Device>,
		kernel: &crate::compute::Kernel,
		buffers: &[BufferBinding<'_>],
		push_constants: &[PushConstant],
		workgroups: [u32; 3],
	) -> Result<()> {
		for binding in buffers {
			binding.storage.validate_recording_access(binding.access)?;
		}
		let outputs = buffers
			.iter()
			.filter(|binding| binding.access != BufferAccess::Read)
			.map(|binding| binding.storage.clone())
			.collect::<Vec<_>>();
		let graph = ExecutableGraph::from_extension(
			device,
			kernel.name(),
			kernel.key(),
			buffers,
			push_constants,
			workgroups,
		)?;
		self.push_graph(graph, outputs);
		Ok(())
	}

	#[cfg(feature = "video")]
	pub(super) fn record_video_planes(
		&mut self,
		device: &Arc<Device>,
		copy: Arc<super::device::logical::video::DecodedPlaneCopy>,
		planes: &[Matrix],
	) -> Result<()> {
		let bindings = planes
			.iter()
			.map(|plane| BufferBinding::write(plane.storage()))
			.collect::<Vec<_>>();
		for binding in &bindings {
			binding.storage.validate_recording_access(binding.access)?;
		}
		let graph = ExecutableGraph::from_video_planes(device, copy, &bindings)?;
		let outputs = planes.iter().map(|plane| plane.storage().clone()).collect();
		self.push_graph(graph, outputs);
		Ok(())
	}

	#[cfg(feature = "video")]
	pub(super) fn record_video_decode(
		&mut self,
		device: &Arc<Device>,
		session: &Arc<DecodeSession>,
		steps: Vec<RecordedDecodeStep>,
	) -> Result<()> {
		let mut outputs = Vec::new();
		let mut nodes = Vec::new();
		for step in steps {
			match step {
				RecordedDecodeStep::Picture(picture) => {
					nodes.push(GraphNode::VideoDecode(Arc::new(RetainedDecode::new(
						session, picture,
					))));
				}
				RecordedDecodeStep::Planes(copy, frame) => {
					let mut bindings = Vec::with_capacity(frame.planes.len());
					for plane in frame.planes.iter() {
						let storage = plane.storage();
						storage.validate_recording_access(BufferAccess::Write)?;
						bindings.push(BufferBinding::write(storage));
						outputs.push(storage.clone());
					}
					ExecutableGraph::append_video_planes(&mut nodes, device, copy, &bindings)?;
				}
			}
		}
		let graph =
			ExecutableGraph::from_nodes(nodes, QueueFamilies::from_physical(device.physical()))?;
		self.push_graph(graph, outputs);
		Ok(())
	}

	/// Append one captured encode batch. Each step stages its input planes on
	/// the compute family (the input image is CONCURRENT across compute and
	/// encode families) then records the retained `vkCmdEncodeVideoKHR`
	/// picture; resolved queue runs and the runtime timeline order the two.
	#[cfg(feature = "video")]
	pub(super) fn record_video_encode(
		&mut self,
		device: &Arc<Device>,
		session: &Arc<EncodeSession>,
		steps: Vec<RecordedEncodeStep>,
	) -> Result<()> {
		session.validate_ownership()?;
		let mut nodes = Vec::new();
		let last = steps.len().saturating_sub(1);
		for (index, mut step) in steps.into_iter().enumerate() {
			if let Some(copy) = step.input {
				let bindings = step
					.planes
					.iter()
					.map(|plane| {
						plane.validate_recording_access(BufferAccess::Read)?;
						Ok(BufferBinding::read(plane))
					})
					.collect::<Result<Vec<_>>>()?;
				ExecutableGraph::append_encode_input(&mut nodes, device, copy, &bindings)?;
			}
			if index == last {
				step.picture.mark_replay_boundary();
			}
			nodes.push(GraphNode::VideoEncode(Arc::new(RetainedEncode::new(
				session,
				step.picture,
			))));
		}
		let graph =
			ExecutableGraph::from_nodes(nodes, QueueFamilies::from_physical(device.physical()))?;
		self.push_graph(graph, Vec::new());
		Ok(())
	}

	pub(super) fn record_optional_semantic(
		&mut self,
		device: &Arc<Device>,
		dispatch: ComputeDispatch<'_>,
		semantic: OptionalSemanticDispatch<'_>,
	) -> Result<()> {
		semantic.validate_kernel(dispatch.kernel)?;
		for binding in dispatch.buffers {
			binding.storage.validate_recording_access(binding.access)?;
		}
		let outputs = dispatch
			.buffers
			.iter()
			.filter(|binding| binding.access != BufferAccess::Read)
			.map(|binding| binding.storage.clone())
			.collect::<Vec<_>>();
		let mut graph = ExecutableGraph::from_dispatches(device, std::slice::from_ref(&dispatch))?;
		if self.semantic_lowering.is_some() {
			self.push_graph(graph, outputs);
			return Ok(());
		}
		let mut candidate = self.semantic.clone();
		let mut values = self.semantic_values.clone();
		let mut storage = self.semantic_storage.clone();
		let operation =
			admit_optional_semantic_dispatch(&mut candidate, &mut values, &mut storage, &semantic)?;
		candidate.validate()?;
		graph.attach_direct_semantic(
			operation,
			semantic.contract.name(),
			semantic.contract.hash(),
		)?;
		self.semantic = candidate;
		self.semantic_values = values;
		self.semantic_storage = storage;
		self.graphs.push(graph);
		self.record_outputs(outputs);
		Ok(())
	}

	pub(super) fn record_fused_semantic(
		&mut self,
		device: &Arc<Device>,
		dispatch: ComputeDispatch<'_>,
		semantics: &[SemanticDispatch<'_>],
	) -> Result<()> {
		if semantics.len() < 2 {
			return Err(Error::invalid_argument(
				"fused semantic recording requires at least two operations",
			));
		}
		self.record_impl(device, dispatch, semantics)
	}

	pub(super) fn record_split_semantic(
		&mut self,
		device: &Arc<Device>,
		dispatches: &[ComputeDispatch<'_>],
		semantic: SemanticDispatch<'_>,
	) -> Result<()> {
		if dispatches.len() < 2 {
			return Err(Error::invalid_argument(
				"split semantic recording requires multiple executable dispatches",
			));
		}
		if !dispatches.iter().any(|dispatch| {
			dispatch.kernel.semantic_contract().is_some_and(|contract| {
				contract.name() == semantic.contract.name() && contract.hash() == semantic.contract.hash()
			}) || dispatch.kernel.semantic_contracts().iter().any(|contract| {
				contract.name() == semantic.contract.name() && contract.hash() == semantic.contract.hash()
			})
		}) {
			return Err(Error::internal(format!(
				"split lowering has no physical kernel registered for {}",
				semantic.contract.name()
			)));
		}
		validate_split_recording_access(dispatches)?;
		let outputs = dispatches
			.iter()
			.flat_map(|dispatch| dispatch.buffers)
			.filter(|binding| binding.access != BufferAccess::Read)
			.map(|binding| binding.storage.clone())
			.collect::<Vec<_>>();
		let mut graph = ExecutableGraph::from_dispatches(device, dispatches)?;
		if self.semantic_lowering.is_some() {
			self.push_graph(graph, outputs);
			return Ok(());
		}
		let mut candidate = self.semantic.clone();
		let mut values = self.semantic_values.clone();
		let mut storage = self.semantic_storage.clone();
		let operation = admit_semantic_dispatch(&mut candidate, &mut values, &mut storage, &semantic)?;
		candidate.validate()?;
		graph.attach_split_semantic(
			operation,
			semantic.contract.name(),
			semantic.contract.hash(),
		)?;
		self.semantic = candidate;
		self.semantic_values = values;
		self.semantic_storage = storage;
		self.graphs.push(graph);
		self.record_outputs(outputs);
		Ok(())
	}

	pub(super) fn record_split_optional_semantic(
		&mut self,
		device: &Arc<Device>,
		dispatches: &[ComputeDispatch<'_>],
		semantic: OptionalSemanticDispatch<'_>,
	) -> Result<()> {
		if dispatches.len() < 2 {
			return Err(Error::invalid_argument(
				"split optional semantic recording requires multiple executable dispatches",
			));
		}
		let owner = dispatches.iter().find(|dispatch| {
			dispatch.kernel.semantic_contract().is_some_and(|contract| {
				contract.name() == semantic.contract.name() && contract.hash() == semantic.contract.hash()
			})
		});
		let Some(owner) = owner else {
			return Err(Error::internal(format!(
				"split lowering has no physical kernel registered for {}",
				semantic.contract.name()
			)));
		};
		semantic.validate_kernel(owner.kernel)?;
		validate_split_recording_access(dispatches)?;
		let outputs = dispatches
			.iter()
			.flat_map(|dispatch| dispatch.buffers)
			.filter(|binding| binding.access != BufferAccess::Read)
			.map(|binding| binding.storage.clone())
			.collect::<Vec<_>>();
		let mut graph = ExecutableGraph::from_dispatches(device, dispatches)?;
		if self.semantic_lowering.is_some() {
			self.push_graph(graph, outputs);
			return Ok(());
		}
		let mut candidate = self.semantic.clone();
		let mut values = self.semantic_values.clone();
		let mut storage = self.semantic_storage.clone();
		let operation =
			admit_optional_semantic_dispatch(&mut candidate, &mut values, &mut storage, &semantic)?;
		candidate.validate()?;
		graph.attach_split_semantic(
			operation,
			semantic.contract.name(),
			semantic.contract.hash(),
		)?;
		self.semantic = candidate;
		self.semantic_values = values;
		self.semantic_storage = storage;
		self.graphs.push(graph);
		self.record_outputs(outputs);
		Ok(())
	}

	#[cfg(feature = "audio")]
	pub(super) fn record_audio_semantic(
		&mut self,
		device: &Arc<Device>,
		dispatch: ComputeDispatch<'_>,
		semantic: AudioSemanticDispatch<'_>,
	) -> Result<()> {
		semantic.validate_kernel(dispatch.kernel)?;
		for binding in dispatch.buffers {
			binding.storage.validate_recording_access(binding.access)?;
		}
		let outputs = dispatch
			.buffers
			.iter()
			.filter(|binding| binding.access != BufferAccess::Read)
			.map(|binding| binding.storage.clone())
			.collect::<Vec<_>>();
		let mut graph = ExecutableGraph::from_dispatches(device, std::slice::from_ref(&dispatch))?;
		if self.semantic_lowering.is_some() {
			self.push_graph(graph, outputs);
			return Ok(());
		}
		let mut candidate = self.semantic.clone();
		let mut values = self.semantic_values.clone();
		let mut storage = self.semantic_storage.clone();
		let operation =
			admit_audio_semantic_dispatch(&mut candidate, &mut values, &mut storage, &semantic)?;
		candidate.validate()?;
		graph.attach_direct_semantic(
			operation,
			semantic.contract.name(),
			semantic.contract.hash(),
		)?;
		self.semantic = candidate;
		self.semantic_values = values;
		self.semantic_storage = storage;
		self.graphs.push(graph);
		self.record_outputs(outputs);
		Ok(())
	}

	#[cfg(feature = "image")]
	pub(super) fn record_image_semantic(
		&mut self,
		device: &Arc<Device>,
		dispatch: ComputeDispatch<'_>,
		semantic: ImageSemanticDispatch<'_>,
	) -> Result<()> {
		semantic.validate_kernel(dispatch.kernel)?;
		for binding in dispatch.buffers {
			binding.storage.validate_recording_access(binding.access)?;
		}
		let outputs = dispatch
			.buffers
			.iter()
			.filter(|binding| binding.access != BufferAccess::Read)
			.map(|binding| binding.storage.clone())
			.collect::<Vec<_>>();
		let mut graph = ExecutableGraph::from_dispatches(device, std::slice::from_ref(&dispatch))?;
		if self.semantic_lowering.is_some() {
			self.push_graph(graph, outputs);
			return Ok(());
		}
		let mut candidate = self.semantic.clone();
		let mut values = self.semantic_values.clone();
		let mut storage = self.semantic_storage.clone();
		let operation =
			admit_image_semantic_dispatch(&mut candidate, &mut values, &mut storage, &semantic)?;
		candidate.validate()?;
		graph.attach_direct_semantic(
			operation,
			semantic.contract.name(),
			semantic.contract.hash(),
		)?;
		self.semantic = candidate;
		self.semantic_values = values;
		self.semantic_storage = storage;
		self.graphs.push(graph);
		self.record_outputs(outputs);
		Ok(())
	}

	#[cfg(feature = "audio")]
	pub(super) fn record_audio_split_semantic(
		&mut self,
		device: &Arc<Device>,
		dispatches: &[ComputeDispatch<'_>],
		semantic: AudioSemanticDispatch<'_>,
	) -> Result<()> {
		if dispatches.len() < 2 {
			return Err(Error::invalid_argument(
				"split Audio semantic recording requires multiple executable dispatches",
			));
		}
		validate_split_recording_access(dispatches)?;
		let outputs = dispatches
			.iter()
			.flat_map(|dispatch| dispatch.buffers)
			.filter(|binding| binding.access != BufferAccess::Read)
			.map(|binding| binding.storage.clone())
			.collect::<Vec<_>>();
		let mut graph = ExecutableGraph::from_dispatches(device, dispatches)?;
		if self.semantic_lowering.is_some() {
			self.push_graph(graph, outputs);
			return Ok(());
		}
		let mut candidate = self.semantic.clone();
		let mut values = self.semantic_values.clone();
		let mut storage = self.semantic_storage.clone();
		let operation =
			admit_audio_semantic_dispatch(&mut candidate, &mut values, &mut storage, &semantic)?;
		candidate.validate()?;
		graph.attach_split_semantic(
			operation,
			semantic.contract.name(),
			semantic.contract.hash(),
		)?;
		self.semantic = candidate;
		self.semantic_values = values;
		self.semantic_storage = storage;
		self.graphs.push(graph);
		self.record_outputs(outputs);
		Ok(())
	}

	#[cfg(feature = "image")]
	pub(super) fn record_image_split_semantic(
		&mut self,
		device: &Arc<Device>,
		dispatches: &[ComputeDispatch<'_>],
		semantic: ImageSemanticDispatch<'_>,
	) -> Result<()> {
		if dispatches.len() < 2 {
			return Err(Error::invalid_argument(
				"split Image semantic recording requires multiple executable dispatches",
			));
		}
		if !dispatches.iter().any(|dispatch| {
			dispatch.kernel.semantic_contract().is_some_and(|contract| {
				contract.name() == semantic.contract.name() && contract.hash() == semantic.contract.hash()
			}) || dispatch.kernel.semantic_contracts().iter().any(|contract| {
				contract.name() == semantic.contract.name() && contract.hash() == semantic.contract.hash()
			})
		}) {
			return Err(Error::internal(format!(
				"split lowering has no physical kernel registered for {}",
				semantic.contract.name()
			)));
		}
		validate_split_recording_access(dispatches)?;
		let outputs = dispatches
			.iter()
			.flat_map(|dispatch| dispatch.buffers)
			.filter(|binding| binding.access != BufferAccess::Read)
			.map(|binding| binding.storage.clone())
			.collect::<Vec<_>>();
		let mut graph = ExecutableGraph::from_dispatches(device, dispatches)?;
		if self.semantic_lowering.is_some() {
			self.push_graph(graph, outputs);
			return Ok(());
		}
		let mut candidate = self.semantic.clone();
		let mut values = self.semantic_values.clone();
		let mut storage = self.semantic_storage.clone();
		let operation =
			admit_image_semantic_dispatch(&mut candidate, &mut values, &mut storage, &semantic)?;
		candidate.validate()?;
		graph.attach_split_semantic(
			operation,
			semantic.contract.name(),
			semantic.contract.hash(),
		)?;
		self.semantic = candidate;
		self.semantic_values = values;
		self.semantic_storage = storage;
		self.graphs.push(graph);
		self.record_outputs(outputs);
		Ok(())
	}

	fn record_impl(
		&mut self,
		device: &Arc<Device>,
		dispatch: ComputeDispatch<'_>,
		semantics: &[SemanticDispatch<'_>],
	) -> Result<()> {
		if semantics.len() == 1 {
			semantics[0].validate_kernel(dispatch.kernel)?;
		} else if !semantics.is_empty() && dispatch.kernel.semantic_contract().is_some() {
			return Err(Error::internal(format!(
				"direct kernel {} cannot own fused semantic operations",
				dispatch.kernel.report_name()
			)));
		}
		for binding in dispatch.buffers {
			binding.storage.validate_recording_access(binding.access)?;
		}
		let outputs = dispatch
			.buffers
			.iter()
			.filter(|binding| binding.access != BufferAccess::Read)
			.map(|binding| binding.storage.clone())
			.collect::<Vec<_>>();
		let mut graph = ExecutableGraph::from_dispatches(device, std::slice::from_ref(&dispatch))?;
		if self.semantic_lowering.is_some() {
			self.push_graph(graph, outputs);
			return Ok(());
		}
		if !semantics.is_empty() {
			let mut candidate = self.semantic.clone();
			let mut values = self.semantic_values.clone();
			let mut storage = self.semantic_storage.clone();
			let mut operations = Vec::with_capacity(semantics.len());
			for semantic in semantics {
				operations.push(admit_semantic_dispatch(
					&mut candidate,
					&mut values,
					&mut storage,
					semantic,
				)?);
			}
			candidate.validate()?;
			if let [operation] = operations.as_slice() {
				graph.attach_direct_semantic(
					*operation,
					semantics[0].contract.name(),
					semantics[0].contract.hash(),
				)?;
			} else {
				graph.attach_fused_semantic(&operations)?;
			}
			self.semantic = candidate;
			self.semantic_values = values;
			self.semantic_storage = storage;
		}

		self.graphs.push(graph);
		self.record_outputs(outputs);
		Ok(())
	}

	fn push_graph(&mut self, graph: ExecutableGraph, outputs: Vec<Storage>) {
		self.graphs.push(graph);
		self.record_outputs(outputs);
	}

	fn record_outputs(&mut self, outputs: Vec<Storage>) {
		for output in &outputs {
			let readiness = output.mark_recorded();
			if let Some(capture) = &mut self.capture_output_readiness {
				capture.push((output.clone(), readiness));
			}
		}
		self.outputs.extend(outputs);
	}

	pub(super) fn is_empty(&self) -> bool {
		self.graphs.is_empty()
	}

	pub(super) fn abort(&mut self) {
		self.semantic_lowering = None;
		self.graphs.clear();
		self.semantic.reset();
		self.semantic_values.clear();
		self.semantic_storage.clear();
		for output in self.outputs.drain(..) {
			output.mark_failed();
		}
		self.end_capture();
	}

	pub(super) fn abort_capture(&mut self) {
		self.semantic_lowering = None;
		self.graphs.clear();
		self.semantic.reset();
		self.semantic_values.clear();
		self.semantic_storage.clear();
		self.rollback_outputs_from(0);
		self.end_capture();
	}

	fn rollback_outputs_from(&mut self, first: usize) {
		let outputs = self.outputs.drain(first..).collect::<Vec<_>>();
		let Some(readiness) = &mut self.capture_output_readiness else {
			for output in outputs {
				output.mark_failed();
			}
			return;
		};
		let snapshots = readiness.drain(first..).collect::<Vec<_>>();
		debug_assert_eq!(outputs.len(), snapshots.len());
		self.restore_capture_snapshots(snapshots);
	}

	fn restore_capture_snapshots(&self, snapshots: Vec<(Storage, ReadinessSnapshot)>) {
		for (output, previous) in snapshots.into_iter().rev() {
			if self
				.capture_created_storage
				.iter()
				.any(|created| created.same_as(&output))
			{
				output.mark_failed();
			} else {
				output.restore_readiness(previous);
			}
		}
	}

	pub(super) fn take(
		&mut self,
		device: &Arc<Device>,
		observed_outputs: &[&Matrix],
	) -> Result<Option<PendingExecution>> {
		if self.semantic_lowering.is_some() {
			return Err(Error::failed_precondition(
				"cannot submit an incomplete semantic lowering",
			));
		}
		if self.graphs.is_empty() {
			return Ok(None);
		}
		if self.semantic_storage.len() != self.semantic.values().len() {
			return Err(Error::failed_precondition(
				"semantic storage snapshot requires one binding per value",
			));
		}

		let mut stable_resources = self.snapshot_stable_resources()?;
		let graphs = std::mem::take(&mut self.graphs);
		let outputs = std::mem::take(&mut self.outputs);
		let semantic = self.semantic.take_recording()?;
		self.semantic_values.clear();
		let semantic_storage = std::mem::take(&mut self.semantic_storage);
		let semantic_bindings = semantic_storage
			.into_iter()
			.map(|(value, storage)| SemanticStorageSnapshot { value, storage })
			.collect::<Vec<_>>();
		let observed_outputs: Vec<Storage> = observed_outputs
			.iter()
			.map(|matrix| matrix.storage().clone())
			.collect();
		match ExecutableGraph::join(graphs) {
			Ok(mut graph) => {
				let refs = self.pending_storage_refs(
					&outputs,
					&stable_resources,
					&semantic_bindings,
					&observed_outputs,
				);
				let tapes = fuse_compute_graph(device, &mut graph, &refs);
				stable_resources.extend(tapes);
				Ok(Some(PendingExecution {
					graph,
					outputs,
					semantic,
					stable_resources,
					semantic_bindings,
					observed_outputs,
				}))
			}
			Err(error) => {
				if let Some(readiness) = &mut self.capture_output_readiness {
					let snapshots = std::mem::take(readiness);
					self.restore_capture_snapshots(snapshots);
				} else {
					for output in outputs {
						output.mark_failed();
					}
				}
				Err(error)
			}
		}
	}

	pub(super) fn snapshot(
		&self,
		device: &Arc<Device>,
		observed_outputs: &[&Matrix],
	) -> Result<Option<PendingExecution>> {
		if self.semantic_lowering.is_some() {
			return Err(Error::failed_precondition(
				"cannot capture an incomplete semantic lowering",
			));
		}
		if self.graphs.is_empty() {
			return Ok(None);
		}
		if self.semantic_storage.len() != self.semantic.values().len() {
			return Err(Error::failed_precondition(
				"semantic storage snapshot requires one binding per value",
			));
		}

		let mut stable_resources = self.snapshot_stable_resources()?;
		let mut graph = ExecutableGraph::join(self.graphs.clone())?;
		let outputs = self.outputs.clone();
		let semantic = self.semantic.clone();
		let semantic_bindings = self
			.semantic_storage
			.iter()
			.map(|(value, storage)| SemanticStorageSnapshot {
				value: *value,
				storage: storage.clone(),
			})
			.collect::<Vec<_>>();
		let observed_outputs: Vec<Storage> = observed_outputs
			.iter()
			.map(|matrix| matrix.storage().clone())
			.collect();
		let refs = self.pending_storage_refs(
			&outputs,
			&stable_resources,
			&semantic_bindings,
			&observed_outputs,
		);
		let tapes = fuse_compute_graph(device, &mut graph, &refs);
		stable_resources.extend(tapes);
		Ok(Some(PendingExecution {
			graph,
			outputs,
			semantic,
			stable_resources,
			semantic_bindings,
			observed_outputs,
		}))
	}

	/// Every `Storage` reference the pending execution and live session state
	/// hold. Fusion compares this multiset with `Storage::owner_count`: an
	/// intermediate referenced only here cannot be observed by any caller.
	fn pending_storage_refs<'a>(
		&'a self,
		outputs: &'a [Storage],
		stable_resources: &'a [StableResourceSnapshot],
		semantic_bindings: &'a [SemanticStorageSnapshot],
		observed_outputs: &'a [Storage],
	) -> Vec<&'a Storage> {
		outputs
			.iter()
			.chain(stable_resources.iter().map(|snapshot| &snapshot.storage))
			.chain(semantic_bindings.iter().map(|binding| &binding.storage))
			.chain(observed_outputs.iter())
			.chain(self.stable_resources.iter())
			.chain(self.capture_created_storage.iter())
			.chain(
				self
					.capture_output_readiness
					.iter()
					.flatten()
					.map(|(storage, _)| storage),
			)
			.chain(
				self
					.semantic_values
					.values()
					.map(|binding| &binding.storage),
			)
			.chain(self.semantic_storage.values())
			.collect()
	}

	pub(super) fn commit_captured_snapshot(&mut self) -> Result<()> {
		if self.graphs.is_empty() {
			return Err(Error::failed_precondition(
				"execution capture recorded no executable work",
			));
		}
		let _ = self.semantic.take_recording()?;
		self.graphs.clear();
		self.semantic_values.clear();
		self.semantic_storage.clear();
		for output in self.outputs.drain(..) {
			output.mark_captured();
		}
		self.end_capture();
		Ok(())
	}

	fn snapshot_stable_resources(&self) -> Result<Vec<StableResourceSnapshot>> {
		if self.stable_resource_frame_active && !self.stable_resource_inputs_sealed {
			return Err(Error::failed_precondition(
				"execution capture inside a stable resource frame requires sealed replay inputs",
			));
		}
		let used = if self.stable_resource_frame_active {
			self.stable_resource_cursor
		} else {
			self.stable_resource_count
		};
		if self.stable_external_resource_count > used || used > self.stable_resources.len() {
			return Err(Error::internal(
				"stable resource frame contains an invalid replay-input prefix",
			));
		}
		Ok(
			self
				.stable_resources
				.iter()
				.take(used)
				.enumerate()
				.map(|(index, storage)| StableResourceSnapshot {
					storage: storage.clone(),
					replay_input: index < self.stable_external_resource_count,
					transient: index >= self.stable_external_resource_count,
				})
				.collect(),
		)
	}

	pub(super) fn attach_autograd(
		&mut self,
		matrix_value: u64,
		sequence: u64,
	) -> Result<Option<(super::SemanticOpId, u64)>> {
		let Some(value) = self
			.semantic_values
			.get(&SemanticValueKey::Matrix(matrix_value))
			.map(|binding| binding.value)
		else {
			return Ok(None);
		};
		let Some(forward) = self.semantic.values()[value.index() as usize].producer() else {
			return Ok(None);
		};
		let output_index = self.semantic.operations()[forward.index() as usize]
			.outputs()
			.iter()
			.position(|output| *output == value)
			.ok_or_else(|| Error::internal("semantic producer omitted its output value"))?;
		self
			.semantic
			.attach_autograd(forward, output_index, sequence)?;
		Ok(Some((forward, self.semantic.generation())))
	}

	pub(super) fn semantic_operation_count(&self) -> usize {
		self.semantic.operations().len()
	}

	pub(super) fn complete_autograd(
		&mut self,
		forward: super::SemanticOpId,
		sequence: u64,
		generation: u64,
		backward_first: usize,
	) -> Result<()> {
		if self.semantic.generation() != generation {
			return Ok(());
		}
		let first = u32::try_from(backward_first)
			.map_err(|_| Error::resource_exhausted("semantic backward start exceeds u32"))?;
		let end = self.semantic.operations().len();
		let count = end
			.checked_sub(backward_first)
			.ok_or_else(|| Error::internal("semantic backward range moved backwards"))?;
		self.semantic.complete_autograd(
			forward,
			sequence,
			super::SemanticOpId::from_index(first),
			count,
		)
	}
}

fn admit_semantic_dispatch(
	graph: &mut SemanticGraph,
	values: &mut BTreeMap<SemanticValueKey, SemanticValueBinding>,
	storage: &mut BTreeMap<SemanticValueId, Storage>,
	semantic: &SemanticDispatch<'_>,
) -> Result<super::SemanticOpId> {
	let inputs = semantic
		.inputs
		.iter()
		.map(|matrix| admit_matrix(graph, values, storage, matrix, true).map(Some))
		.collect::<Result<Vec<_>>>()?;
	let outputs = semantic
		.outputs
		.iter()
		.enumerate()
		.map(|(output_index, matrix)| {
			let Some(input_index) = semantic.contract.alias_input(output_index) else {
				return admit_matrix(graph, values, storage, matrix, false);
			};
			let input = semantic
				.inputs
				.get(input_index)
				.ok_or_else(|| Error::internal("semantic alias input is outside the dispatch"))?;
			if !matrix.storage().same_as(input.storage()) {
				return Err(Error::invalid_argument(
					"semantic alias output must retain its input storage",
				));
			}
			if matrix.same_value_as(input) {
				return admit_matrix_alias_version(
					graph,
					values,
					storage,
					matrix,
					inputs[input_index]
						.ok_or_else(|| Error::internal("semantic alias references an absent input"))?,
				);
			}
			admit_matrix(graph, values, storage, matrix, false)
		})
		.collect::<Result<Vec<_>>>()?;
	graph.add_operation(
		semantic.contract,
		&inputs,
		&outputs,
		&[],
		semantic.attributes,
	)
}

fn admit_optional_semantic_dispatch(
	graph: &mut SemanticGraph,
	values: &mut BTreeMap<SemanticValueKey, SemanticValueBinding>,
	storage: &mut BTreeMap<SemanticValueId, Storage>,
	semantic: &OptionalSemanticDispatch<'_>,
) -> Result<super::SemanticOpId> {
	if !semantic.contract.accepts_input_count(semantic.inputs.len()) {
		return Err(Error::invalid_argument(
			"optional semantic input count does not match its contract",
		));
	}
	let inputs = semantic
		.inputs
		.iter()
		.enumerate()
		.map(|(index, matrix)| match matrix {
			Some(matrix) => admit_matrix(graph, values, storage, matrix, true).map(Some),
			None if semantic.contract.input_is_optional(index) => Ok(None),
			None => Err(Error::invalid_argument(
				"absent semantic input is not optional in its contract",
			)),
		})
		.collect::<Result<Vec<_>>>()?;
	let outputs = semantic
		.outputs
		.iter()
		.enumerate()
		.map(|(output_index, matrix)| {
			if semantic.contract.alias_input(output_index).is_some() {
				return Err(Error::failed_precondition(
					"optional semantic output aliasing is not admitted",
				));
			}
			admit_matrix(graph, values, storage, matrix, false)
		})
		.collect::<Result<Vec<_>>>()?;
	graph.add_operation(
		semantic.contract,
		&inputs,
		&outputs,
		&[],
		semantic.attributes,
	)
}

#[cfg(feature = "audio")]
fn admit_audio_semantic_dispatch(
	graph: &mut SemanticGraph,
	values: &mut BTreeMap<SemanticValueKey, SemanticValueBinding>,
	storage: &mut BTreeMap<SemanticValueId, Storage>,
	semantic: &AudioSemanticDispatch<'_>,
) -> Result<super::SemanticOpId> {
	if semantic
		.outputs
		.iter()
		.enumerate()
		.any(|(index, _)| semantic.contract.alias_input(index).is_some())
	{
		return Err(Error::failed_precondition(
			"Audio semantic output aliasing is not admitted",
		));
	}
	let inputs = semantic
		.inputs
		.iter()
		.map(|input| {
			match input {
				AudioSemanticInput::Audio(audio) => admit_audio(graph, values, storage, audio, true),
				AudioSemanticInput::Matrix(matrix) => admit_matrix(graph, values, storage, matrix, true),
			}
			.map(Some)
		})
		.collect::<Result<Vec<_>>>()?;
	let outputs = semantic
		.outputs
		.iter()
		.map(|output| match output {
			AudioSemanticOutput::Audio(audio) => admit_audio(graph, values, storage, audio, false),
			AudioSemanticOutput::Matrix(matrix) => admit_matrix(graph, values, storage, matrix, false),
		})
		.collect::<Result<Vec<_>>>()?;
	graph.add_operation(
		semantic.contract,
		&inputs,
		&outputs,
		&[],
		semantic.attributes,
	)
}

#[cfg(feature = "ml")]
fn admit_quant_semantic_dispatch(
	graph: &mut SemanticGraph,
	values: &mut BTreeMap<SemanticValueKey, SemanticValueBinding>,
	storage: &mut BTreeMap<SemanticValueId, Storage>,
	semantic: &QuantSemanticDispatch<'_>,
) -> Result<super::SemanticOpId> {
	if semantic
		.outputs
		.iter()
		.enumerate()
		.any(|(index, _)| semantic.contract.alias_input(index).is_some())
	{
		return Err(Error::failed_precondition(
			"quantized semantic output aliasing is not admitted",
		));
	}
	let inputs = semantic
		.inputs
		.iter()
		.map(|input| match input {
			QuantSemanticInput::Matrix(matrix) => {
				admit_matrix(graph, values, storage, matrix, true).map(Some)
			}
			QuantSemanticInput::QuantMatrix(quantized) => {
				admit_quant_matrix(graph, values, storage, quantized, true).map(Some)
			}
		})
		.collect::<Result<Vec<_>>>()?;
	let outputs = semantic
		.outputs
		.iter()
		.map(|output| match output {
			QuantSemanticOutput::Matrix(matrix) => admit_matrix(graph, values, storage, matrix, false),
			QuantSemanticOutput::QuantMatrix(quantized) => {
				admit_quant_matrix(graph, values, storage, quantized, false)
			}
		})
		.collect::<Result<Vec<_>>>()?;
	graph.add_operation(
		semantic.contract,
		&inputs,
		&outputs,
		&[],
		semantic.attributes,
	)
}

#[cfg(feature = "image")]
fn admit_image_semantic_dispatch(
	graph: &mut SemanticGraph,
	values: &mut BTreeMap<SemanticValueKey, SemanticValueBinding>,
	storage: &mut BTreeMap<SemanticValueId, Storage>,
	semantic: &ImageSemanticDispatch<'_>,
) -> Result<super::SemanticOpId> {
	if semantic
		.outputs
		.iter()
		.enumerate()
		.any(|(index, _)| semantic.contract.alias_input(index).is_some())
	{
		return Err(Error::failed_precondition(
			"Image semantic output aliasing is not admitted",
		));
	}
	let inputs = semantic
		.inputs
		.iter()
		.map(|input| match input {
			ImageSemanticInput::Image(image) => {
				admit_image(graph, values, storage, image, true).map(Some)
			}
			ImageSemanticInput::Matrix(matrix) => {
				admit_matrix(graph, values, storage, matrix, true).map(Some)
			}
		})
		.collect::<Result<Vec<_>>>()?;
	let outputs = semantic
		.outputs
		.iter()
		.map(|output| match output {
			ImageSemanticOutput::Image(image) => admit_image(graph, values, storage, image, false),
			ImageSemanticOutput::Matrix(matrix) => admit_matrix(graph, values, storage, matrix, false),
		})
		.collect::<Result<Vec<_>>>()?;
	graph.add_operation(
		semantic.contract,
		&inputs,
		&outputs,
		&[],
		semantic.attributes,
	)
}

impl PendingExecution {
	pub(super) fn mark_submitted(&self, event: &super::Event) {
		for output in &self.outputs {
			output.mark_submitted(event.clone());
		}
	}

	pub(super) fn mark_failed(&self) {
		for output in &self.outputs {
			output.mark_failed();
		}
	}

	pub(super) fn mark_captured(&self) {
		for output in &self.outputs {
			output.mark_captured();
		}
	}

	pub(super) fn into_parts(
		self,
	) -> (
		ExecutableGraph,
		Vec<Storage>,
		SemanticGraph,
		Vec<StableResourceSnapshot>,
		Vec<SemanticStorageSnapshot>,
		Vec<Storage>,
	) {
		(
			self.graph,
			self.outputs,
			self.semantic,
			self.stable_resources,
			self.semantic_bindings,
			self.observed_outputs,
		)
	}
}

fn admit_matrix(
	graph: &mut SemanticGraph,
	values: &mut BTreeMap<SemanticValueKey, SemanticValueBinding>,
	storage_bindings: &mut BTreeMap<SemanticValueId, Storage>,
	matrix: &Matrix,
	external: bool,
) -> Result<SemanticValueId> {
	admit_matrix_semantic(
		graph,
		values,
		storage_bindings,
		matrix.semantic(),
		matrix.storage(),
		external,
	)
}

fn admit_matrix_semantic(
	graph: &mut SemanticGraph,
	values: &mut BTreeMap<SemanticValueKey, SemanticValueBinding>,
	storage_bindings: &mut BTreeMap<SemanticValueId, Storage>,
	matrix: &std::rc::Rc<MatrixSemantic>,
	storage: &Storage,
	external: bool,
) -> Result<SemanticValueId> {
	let key = SemanticValueKey::Matrix(matrix.id());
	if let Some(id) = values.get(&key) {
		if !id.storage.same_as(storage) {
			return Err(Error::internal(
				"one semantic matrix value was recorded with multiple storage identities",
			));
		}
		return Ok(id.value);
	}
	let source = matrix
		.view_source()
		.map(|source| admit_matrix_semantic(graph, values, storage_bindings, source, storage, true))
		.transpose()?;
	let value = graph.add_value(
		SemanticValueDesc::new(
			format!("matrix.{}", matrix.id()),
			OpValueKind::Matrix,
			matrix.shape(),
			matrix.dtype(),
		)?
		.external(external && source.is_none()),
	)?;
	values.insert(
		key,
		SemanticValueBinding {
			value,
			storage: storage.clone(),
		},
	);
	storage_bindings.insert(value, storage.clone());
	if let Some(source) = source {
		graph.add_view(source, value, matrix.view_byte_offset())?;
	}
	Ok(value)
}

fn admit_matrix_alias_version(
	graph: &mut SemanticGraph,
	values: &mut BTreeMap<SemanticValueKey, SemanticValueBinding>,
	storage_bindings: &mut BTreeMap<SemanticValueId, Storage>,
	matrix: &Matrix,
	expected_input: SemanticValueId,
) -> Result<SemanticValueId> {
	let key = SemanticValueKey::Matrix(matrix.value_id());
	let current = values
		.get(&key)
		.ok_or_else(|| Error::internal("semantic alias input was not admitted before its output"))?;
	if current.value != expected_input || !current.storage.same_as(matrix.storage()) {
		return Err(Error::internal(
			"semantic alias does not target the current value and storage version",
		));
	}
	let value = graph.add_value(SemanticValueDesc::new(
		format!("matrix.{}", matrix.value_id()),
		OpValueKind::Matrix,
		matrix.shape(),
		matrix.dtype(),
	)?)?;
	values.insert(
		key,
		SemanticValueBinding {
			value,
			storage: matrix.storage().clone(),
		},
	);
	storage_bindings.insert(value, matrix.storage().clone());
	Ok(value)
}

#[cfg(feature = "audio")]
fn admit_audio(
	graph: &mut SemanticGraph,
	values: &mut BTreeMap<SemanticValueKey, SemanticValueBinding>,
	storage_bindings: &mut BTreeMap<SemanticValueId, Storage>,
	audio: &Audio,
	external: bool,
) -> Result<SemanticValueId> {
	let key = SemanticValueKey::Audio(audio.value_id());
	if let Some(binding) = values.get(&key) {
		if !binding.storage.same_as(audio.storage()) {
			return Err(Error::internal(
				"one semantic Audio value was recorded with multiple storage identities",
			));
		}
		return Ok(binding.value);
	}
	let value = graph.add_value(
		SemanticValueDesc::new(
			format!("audio.{}", audio.value_id()),
			OpValueKind::Audio,
			audio.as_matrix().shape(),
			audio.as_matrix().dtype(),
		)?
		.external(external),
	)?;
	values.insert(
		key,
		SemanticValueBinding {
			value,
			storage: audio.storage().clone(),
		},
	);
	storage_bindings.insert(value, audio.storage().clone());
	Ok(value)
}

#[cfg(feature = "image")]
fn admit_image(
	graph: &mut SemanticGraph,
	values: &mut BTreeMap<SemanticValueKey, SemanticValueBinding>,
	storage_bindings: &mut BTreeMap<SemanticValueId, Storage>,
	image: &Image,
	external: bool,
) -> Result<SemanticValueId> {
	let key = SemanticValueKey::Image(image.value_id());
	if let Some(binding) = values.get(&key) {
		if !binding.storage.same_as(image.storage()) {
			return Err(Error::internal(
				"one semantic Image value was recorded with multiple storage identities",
			));
		}
		return Ok(binding.value);
	}
	let value = graph.add_value(
		SemanticValueDesc::new(
			format!("image.{}", image.value_id()),
			OpValueKind::Image,
			image.as_matrix().shape(),
			image.as_matrix().dtype(),
		)?
		.external(external),
	)?;
	values.insert(
		key,
		SemanticValueBinding {
			value,
			storage: image.storage().clone(),
		},
	);
	storage_bindings.insert(value, image.storage().clone());
	Ok(value)
}

// The semantic graph binds one primary storage resource per value. A quantized
// weight owns two physical planes, so its payload is the stable primary
// identity while the logical Float32 shape and dtype are recorded. The scale
// plane stays owned by the executable nodes' buffer inventory and is never
// exposed as a second semantic value.
#[cfg(feature = "ml")]
fn admit_quant_matrix(
	graph: &mut SemanticGraph,
	values: &mut BTreeMap<SemanticValueKey, SemanticValueBinding>,
	storage_bindings: &mut BTreeMap<SemanticValueId, Storage>,
	quantized: &QuantMatrix,
	external: bool,
) -> Result<SemanticValueId> {
	let key = SemanticValueKey::QuantMatrix(quantized.value_id());
	if let Some(binding) = values.get(&key) {
		if !binding.storage.same_as(quantized.payload().storage()) {
			return Err(Error::internal(
				"one semantic QuantMatrix value was recorded with multiple storage identities",
			));
		}
		return Ok(binding.value);
	}
	let value = graph.add_value(
		SemanticValueDesc::new(
			format!("quant_matrix.{}", quantized.value_id()),
			OpValueKind::QuantMatrix,
			quantized.shape().to_vec(),
			crate::DType::F32,
		)?
		.external(external),
	)?;
	values.insert(
		key,
		SemanticValueBinding {
			value,
			storage: quantized.payload().storage().clone(),
		},
	);
	storage_bindings.insert(value, quantized.payload().storage().clone());
	Ok(value)
}

/// Prove intermediate readiness in dispatch order without mutating storage.
/// Only an exhaustive Write in an earlier node establishes a local producer;
/// a ReadWrite binding or another binding in the same node does not.
fn validate_split_recording_access(dispatches: &[ComputeDispatch<'_>]) -> Result<()> {
	let mut produced: Vec<&Storage> = Vec::new();
	for dispatch in dispatches {
		for binding in dispatch.buffers {
			if !produced
				.iter()
				.any(|storage| storage.same_as(binding.storage))
			{
				binding.storage.validate_recording_access(binding.access)?;
			}
		}
		produced.extend(
			dispatch
				.buffers
				.iter()
				.filter(|binding| binding.access == BufferAccess::Write)
				.map(|binding| binding.storage),
		);
	}
	Ok(())
}

#[cfg(test)]
#[path = "../../../../test/rs/lib/runtime/session_readiness_unit.rs"]
mod split_readiness_tests;

fn fuse_compute_graph(
	device: &Arc<Device>,
	graph: &mut ExecutableGraph,
	refs: &[&Storage],
) -> Vec<StableResourceSnapshot> {
	// Ordered non-compute accesses must be visible to any fusion pass.
	if graph.nodes().iter().any(|node| node.compute().is_none()) {
		return Vec::new();
	}
	let fusion_start = std::time::Instant::now();
	// Tile producers claim scalar tails while the ops are still
	// discrete nodes (OA-CC-33), ahead of the incumbent pair matchers
	// and the elementwise tape.
	let claimed =
		fusion::fuse_tile_scalar_epilogues(device, graph.compute_nodes().cloned().collect(), refs);
	let joined = fusion::fuse_epilogue_pairs(device, claimed, refs);
	let (nodes, tapes) = fusion::fuse_elementwise_nodes(device, joined, refs);
	let fusion_elapsed = fusion_start.elapsed();
	device.fusion_census().fusion_pass(fusion_elapsed);
	if crate::EnvFlag::is_set("OA_JIT_TRACE") {
		crate::log_info!(
			crate::LogComponent::COMPUTE,
			"fusion host_ns={}",
			fusion_elapsed.as_nanos(),
		);
	}
	let mut retained = Vec::new();
	if nodes.len() != graph.nodes().len()
		&& let Ok(fused) = ExecutableGraph::from_compute_nodes(nodes, graph.queue_families())
	{
		*graph = fused;
		retained.extend(tapes.into_iter().map(|storage| StableResourceSnapshot {
			storage,
			replay_input: false,
			transient: true,
		}));
	}
	// Failure to prepare the physical route preserves the proved source graph.
	if let Err(error) = super::dna::lower_buffer_copies(graph) {
		crate::log_warn!(
			crate::LogComponent::COMPUTE,
			"buffer-copy lowering: {error}"
		);
	}
	retained
}
