//! Private target-independent kernel artifacts and metadata.

use crate::{Error, Result};

const SPIRV_MAGIC: u32 = 0x0723_0203;

bitflags::bitflags! {
	/// Schema-owned physical effects used by DNA region admission.
	/// Empty means explicitly audited, not inferred from replay safety or writes.
	#[derive(Clone, Copy, Debug, PartialEq, Eq)]
	pub(crate) struct KernelEffects: u8 {
		const UNKNOWN = 1 << 0;
		const RANDOM = 1 << 1;
		const STATE_MUTATION = 1 << 2;
		const ATOMIC = 1 << 3;
		const HOST = 1 << 4;
		const EXECUTION_BOUNDARY = 1 << 5;
	}
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ShaderRequirements {
	pub(crate) shader_float16: bool,
	pub(crate) storage_buffer_16_bit_access: bool,
	pub(crate) uniform_and_storage_buffer_16_bit_access: bool,
	pub(crate) shader_int64: bool,
	pub(crate) shader_int8: bool,
	pub(crate) uniform_and_storage_buffer_8_bit_access: bool,
	pub(crate) subgroup_basic: bool,
	pub(crate) subgroup_arithmetic: bool,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LogicalWriteDomain {
	AxisSlices,
	Blocks,
	OutputElements,
	PayloadWords,
	Rows,
	Scalar,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WritePartition {
	ExclusivePerInvocation,
	ExclusivePerWorkgroup,
	SharedAtomicContributors,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WriteExtent {
	AxisSlice,
	OneElement,
	OneScalar,
	OneWord,
	RowWidth,
	Tile16x16,
	Tile32x32,
	UpToTwoElements,
	UpToFourElements,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CollisionPolicy {
	Exclusive,
	AtomicU32,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TailPolicy {
	BoundsChecked,
}

/// The kernel's declared input read pattern under region formation
/// (OA-CC-34 read/write metadata): `Elementwise` reads exactly one
/// input element per output element, `Gather` samples positions that a
/// pointwise prologue cannot commute through, and `Bordered` reads
/// window taps whose fold ordering must not absorb a prologue.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelRegionRead {
	Elementwise,
	Gather,
	Bordered,
}

/// The scalar-epilogue fold a kernel decodes into a tile store tail
/// (OA-CC-34 read/write metadata). `Add`..`Min` consume the donor's
/// trailing `F32` scalar push; `Neg`..`Relu` are operand-free. Kernels
/// without a declaration emit `None` and keep the incumbent node.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelScalarTail {
	Add,
	Sub,
	Mul,
	Div,
	Max,
	Min,
	Neg,
	Abs,
	Log,
	Exp,
	Sqrt,
	Recip,
	Relu,
}

/// The buffer/immediate shape a kernel presents to the fused elementwise
/// tape (OA-CC-34 rule-table metadata). `Binary` is `[read, read,
/// write]`, `Unary` is `[read, write]`, `Scalar` adds one `f32`
/// immediate, `ScalarFirst` makes the immediate the left operand,
/// `ScalarPair` adds two immediates, `Broadcast` carries rank/strides,
/// `Gather` carries gather geometry, and `BinaryScalar` pairs a second
/// read with an `f32` immediate.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelTapeShape {
	Binary,
	Unary,
	Scalar,
	ScalarFirst,
	ScalarPair,
	Broadcast,
	Gather,
	BinaryScalar,
}

impl KernelTapeShape {
	pub(crate) const fn read_count(self) -> usize {
		match self {
			Self::Binary | Self::Broadcast | Self::Gather | Self::BinaryScalar => 2,
			_ => 1,
		}
	}
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkspacePartition {
	None,
	ExclusivePerWorkgroup,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PhysicalWrite {
	pub(crate) binding: u8,
	pub(crate) domain: LogicalWriteDomain,
	pub(crate) partition: WritePartition,
	pub(crate) extent: WriteExtent,
	pub(crate) collision: CollisionPolicy,
	pub(crate) tail: TailPolicy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UniformStoreProof {
	pub(crate) domain: LogicalWriteDomain,
	pub(crate) partition: WritePartition,
	pub(crate) extent: WriteExtent,
	pub(crate) collision: CollisionPolicy,
	pub(crate) tail: TailPolicy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PhysicalWriteContract {
	pub(crate) writes: &'static [PhysicalWrite],
	pub(crate) uniform_store: Option<UniformStoreProof>,
	pub(crate) workspace: WorkspacePartition,
}

impl LogicalWriteDomain {
	pub(crate) const fn token(self) -> &'static str {
		match self {
			Self::AxisSlices => "axis_slices",
			Self::Blocks => "blocks",
			Self::OutputElements => "output_elements",
			Self::PayloadWords => "payload_words",
			Self::Rows => "rows",
			Self::Scalar => "scalar",
		}
	}
}

impl WritePartition {
	pub(crate) const fn token(self) -> &'static str {
		match self {
			Self::ExclusivePerInvocation => "exclusive_per_invocation",
			Self::ExclusivePerWorkgroup => "exclusive_per_workgroup",
			Self::SharedAtomicContributors => "shared_atomic_contributors",
		}
	}
}

impl WriteExtent {
	pub(crate) const fn token(self) -> &'static str {
		match self {
			Self::AxisSlice => "axis_slice",
			Self::OneElement => "one_element",
			Self::OneScalar => "one_scalar",
			Self::OneWord => "one_word",
			Self::RowWidth => "row_width",
			Self::Tile16x16 => "tile_16x16",
			Self::Tile32x32 => "tile_32x32",
			Self::UpToTwoElements => "up_to_two_elements",
			Self::UpToFourElements => "up_to_four_elements",
		}
	}
}

impl CollisionPolicy {
	pub(crate) const fn token(self) -> &'static str {
		match self {
			Self::Exclusive => "exclusive",
			Self::AtomicU32 => "atomic_u32",
		}
	}
}

impl TailPolicy {
	pub(crate) const fn token(self) -> &'static str {
		match self {
			Self::BoundsChecked => "bounds_checked",
		}
	}
}

impl WorkspacePartition {
	pub(crate) const fn token(self) -> &'static str {
		match self {
			Self::None => "none",
			Self::ExclusivePerWorkgroup => "exclusive_per_workgroup",
		}
	}
}

/// A build-validated shader artifact embedded into the OA library.
pub struct ShaderArtifact {
	bytes: &'static [u8],
	pub workgroup_size: [u32; 3],
	pub dispatch_tile_size: [u32; 3],
	pub(crate) physical_write: Option<PhysicalWriteContract>,
	content_id: u64,
}

impl ShaderArtifact {
	/// Embed a build artifact produced outside the generated kernel manifest.
	///
	/// Reserved for ad-hoc kernels with no semantic-dispatch identity, such as
	/// the video encoder's RGBA→NV12 conversion.
	#[cfg(oa_profile = "core")]
	pub(in crate::runtime) const fn embedded(
		bytes: &'static [u8],
		workgroup_size: [u32; 3],
		content_id: u64,
	) -> Self {
		Self {
			bytes,
			workgroup_size,
			dispatch_tile_size: [1, 1, 1],
			physical_write: None,
			content_id,
		}
	}

	/// Decode the embedded little-endian SPIR-V bytes for Vulkan module creation.
	pub fn spirv_words(&self) -> Result<Vec<u32>> {
		decode_spirv(self.bytes)
	}

	/// Reflect the exact push-constant block size from the embedded SPIR-V.
	pub fn push_constant_size(&self) -> Result<u32> {
		reflect_push_constant_size(&self.spirv_words()?)
	}

	/// Derive the optional Vulkan feature contract from SPIR-V capabilities.
	pub(crate) fn requirements(&self) -> Result<ShaderRequirements> {
		reflect_shader_requirements(&self.spirv_words()?)
	}

	/// Size of statically declared workgroup storage in the embedded artifact.
	pub(crate) fn workgroup_memory_size(&self) -> Result<u32> {
		reflect_workgroup_memory_size(&self.spirv_words()?)
	}

	pub(crate) const fn content_id(&self) -> u64 {
		self.content_id
	}

	/// True when `build.rs` emitted the 5-word placeholder SPIR-V header for a
	/// Cargo feature that was disabled at compile time (or under `DOCS_RS`).
	pub(crate) const fn is_stub(&self) -> bool {
		self.bytes.len() == 5 * size_of::<u32>()
	}
}

/// FNV-1a content identities emitted by `build.rs` for every `.spv` in
/// the selected profile output directory, keyed by upper-snake artifact stem.
#[allow(dead_code)]
pub(crate) mod content_ids {
	include!(concat!(env!("OA_SHADER_DIR"), "/shader_content_ids.rs"));
}

#[allow(clippy::module_inception)]
#[path = "kernel/kernel.gen.rs"]
mod kernel;

pub(crate) use kernel::{KernelId, MAX_BOUNDED_STORAGE_BUFFERS, TrainingReplayRole};

pub(in crate::runtime::dna) fn decode_spirv(bytes: &[u8]) -> Result<Vec<u32>> {
	if bytes.len() < size_of::<u32>() || !bytes.len().is_multiple_of(size_of::<u32>()) {
		return Err(invalid_artifact(
			"SPIR-V byte length is not a non-empty word sequence",
		));
	}
	let (word_bytes, remainder) = bytes.as_chunks::<4>();
	debug_assert!(remainder.is_empty());
	let words = word_bytes
		.iter()
		.map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
		.collect::<Vec<_>>();
	if words[0] != SPIRV_MAGIC {
		return Err(invalid_artifact("SPIR-V magic number is invalid"));
	}
	Ok(words)
}

fn reflect_shader_requirements(words: &[u32]) -> Result<ShaderRequirements> {
	const OP_CAPABILITY: u16 = 17;
	const CAPABILITY_SHADER: u32 = 1;
	const CAPABILITY_FLOAT16: u32 = 9;
	const CAPABILITY_INT64: u32 = 11;
	const CAPABILITY_INT8: u32 = 39;
	const CAPABILITY_STORAGE_BUFFER_16_BIT_ACCESS: u32 = 4433;
	const CAPABILITY_UNIFORM_AND_STORAGE_BUFFER_16_BIT_ACCESS: u32 = 4434;
	const CAPABILITY_GROUP_NON_UNIFORM: u32 = 61;
	const CAPABILITY_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
	const CAPABILITY_UNIFORM_AND_STORAGE_BUFFER_8_BIT_ACCESS: u32 = 4449;
	const CAPABILITY_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;

	if words.len() < 5 || words[0] != SPIRV_MAGIC {
		return Err(invalid_artifact("SPIR-V header is invalid"));
	}
	let mut requirements = ShaderRequirements::default();
	let mut cursor = 5_usize;
	while cursor < words.len() {
		let instruction = words[cursor];
		let word_count = usize::from((instruction >> 16) as u16);
		let opcode = instruction as u16;
		if word_count == 0 {
			return Err(invalid_artifact("SPIR-V instruction has zero words"));
		}
		let end = cursor
			.checked_add(word_count)
			.ok_or_else(|| invalid_artifact("SPIR-V instruction range overflows usize"))?;
		if end > words.len() {
			return Err(invalid_artifact("SPIR-V instruction exceeds module bounds"));
		}
		if opcode == OP_CAPABILITY {
			if word_count != 2 {
				return Err(invalid_artifact(
					"SPIR-V OpCapability has an invalid word count",
				));
			}
			match words[cursor + 1] {
				CAPABILITY_SHADER | CAPABILITY_RUNTIME_DESCRIPTOR_ARRAY => {}
				CAPABILITY_FLOAT16 => requirements.shader_float16 = true,
				CAPABILITY_INT64 => requirements.shader_int64 = true,
				CAPABILITY_INT8 => requirements.shader_int8 = true,
				CAPABILITY_UNIFORM_AND_STORAGE_BUFFER_8_BIT_ACCESS => {
					requirements.uniform_and_storage_buffer_8_bit_access = true;
				}
				CAPABILITY_STORAGE_BUFFER_16_BIT_ACCESS => {
					requirements.storage_buffer_16_bit_access = true;
				}
				CAPABILITY_UNIFORM_AND_STORAGE_BUFFER_16_BIT_ACCESS => {
					requirements.uniform_and_storage_buffer_16_bit_access = true;
				}
				CAPABILITY_GROUP_NON_UNIFORM => requirements.subgroup_basic = true,
				CAPABILITY_GROUP_NON_UNIFORM_ARITHMETIC => {
					requirements.subgroup_basic = true;
					requirements.subgroup_arithmetic = true;
				}
				capability => {
					return Err(invalid_artifact(format!(
						"SPIR-V capability {capability} has no Vulkan admission rule"
					)));
				}
			}
		}
		cursor = end;
	}
	Ok(requirements)
}

#[derive(Clone, Default)]
enum SpirvType {
	#[default]
	Unknown,
	Scalar(u32),
	Vector {
		component: u32,
		count: u32,
	},
	Struct(Vec<u32>),
}

pub(in crate::runtime) fn reflect_push_constant_size(words: &[u32]) -> Result<u32> {
	const OP_TYPE_INT: u16 = 21;
	const OP_TYPE_FLOAT: u16 = 22;
	const OP_TYPE_VECTOR: u16 = 23;
	const OP_TYPE_MATRIX: u16 = 24;
	const OP_TYPE_STRUCT: u16 = 30;
	const OP_TYPE_POINTER: u16 = 32;
	const OP_MEMBER_DECORATE: u16 = 72;
	const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;
	const DECORATION_OFFSET: u32 = 35;
	const MAX_ID_BOUND: usize = 1 << 22;

	if words.len() < 5 || words[0] != SPIRV_MAGIC {
		return Err(invalid_artifact("SPIR-V header is invalid"));
	}
	let bound =
		usize::try_from(words[3]).map_err(|_| invalid_artifact("SPIR-V ID bound exceeds usize"))?;
	if bound == 0 || bound > MAX_ID_BOUND {
		return Err(invalid_artifact("SPIR-V ID bound is invalid"));
	}

	let mut types = vec![SpirvType::Unknown; bound];
	let mut member_offsets = vec![Vec::<Option<u32>>::new(); bound];
	let mut push_pointees = Vec::new();
	let mut cursor = 5_usize;
	while cursor < words.len() {
		let instruction = words[cursor];
		let word_count = usize::from((instruction >> 16) as u16);
		let opcode = (instruction & 0xffff) as u16;
		if word_count == 0 {
			return Err(invalid_artifact("SPIR-V instruction has zero words"));
		}
		let end = cursor
			.checked_add(word_count)
			.ok_or_else(|| invalid_artifact("SPIR-V instruction range overflows"))?;
		if end > words.len() {
			return Err(invalid_artifact("SPIR-V instruction exceeds module length"));
		}
		let operands = &words[cursor + 1..end];
		match opcode {
			OP_TYPE_INT | OP_TYPE_FLOAT if operands.len() >= 2 => {
				let id = checked_spirv_id(operands[0], bound)?;
				let width = operands[1];
				if width == 0 || !width.is_multiple_of(8) {
					return Err(invalid_artifact("SPIR-V scalar width is not byte-sized"));
				}
				types[id] = SpirvType::Scalar(width / 8);
			}
			OP_TYPE_VECTOR | OP_TYPE_MATRIX if operands.len() >= 3 => {
				let id = checked_spirv_id(operands[0], bound)?;
				checked_spirv_id(operands[1], bound)?;
				types[id] = SpirvType::Vector {
					component: operands[1],
					count: operands[2],
				};
			}
			OP_TYPE_STRUCT if !operands.is_empty() => {
				let id = checked_spirv_id(operands[0], bound)?;
				for member in &operands[1..] {
					checked_spirv_id(*member, bound)?;
				}
				types[id] = SpirvType::Struct(operands[1..].to_vec());
			}
			OP_TYPE_POINTER if operands.len() >= 3 => {
				checked_spirv_id(operands[0], bound)?;
				let pointee = checked_spirv_id(operands[2], bound)?;
				if operands[1] == STORAGE_CLASS_PUSH_CONSTANT {
					push_pointees.push(pointee);
				}
			}
			OP_MEMBER_DECORATE if operands.len() >= 4 && operands[2] == DECORATION_OFFSET => {
				let structure = checked_spirv_id(operands[0], bound)?;
				let member = usize::try_from(operands[1])
					.map_err(|_| invalid_artifact("SPIR-V member index exceeds usize"))?;
				let required = member
					.checked_add(1)
					.ok_or_else(|| invalid_artifact("SPIR-V member index overflows"))?;
				member_offsets[structure].resize(required, None);
				member_offsets[structure][member] = Some(operands[3]);
			}
			_ => {}
		}
		cursor = end;
	}

	let push_struct = push_pointees
		.into_iter()
		.find(|id| matches!(types[*id], SpirvType::Struct(_)))
		.ok_or_else(|| invalid_artifact("SPIR-V has no directly reflected push-constant block"))?;
	let SpirvType::Struct(members) = &types[push_struct] else {
		return Err(invalid_artifact(
			"SPIR-V push-constant type is not a struct",
		));
	};
	let offsets = &member_offsets[push_struct];
	if members.is_empty() || offsets.len() != members.len() {
		return Err(invalid_artifact(
			"SPIR-V push-constant member offsets are incomplete",
		));
	}
	let mut size = 0_u32;
	for (member, offset) in members.iter().zip(offsets) {
		let member_size = spirv_type_size(&types, *member)?;
		let offset = offset
			.ok_or_else(|| invalid_artifact("SPIR-V push-constant member is missing its byte offset"))?;
		let end = offset
			.checked_add(member_size)
			.ok_or_else(|| invalid_artifact("SPIR-V push-constant size overflows u32"))?;
		size = size.max(end);
	}
	if size == 0 || !size.is_multiple_of(4) {
		return Err(invalid_artifact(
			"SPIR-V push-constant block size is not a nonzero four-byte multiple",
		));
	}
	Ok(size)
}

fn checked_spirv_id(id: u32, bound: usize) -> Result<usize> {
	let id = usize::try_from(id).map_err(|_| invalid_artifact("SPIR-V ID exceeds usize"))?;
	if id == 0 || id >= bound {
		return Err(invalid_artifact("SPIR-V ID exceeds the module bound"));
	}
	Ok(id)
}

fn spirv_type_size(types: &[SpirvType], id: u32) -> Result<u32> {
	let index = checked_spirv_id(id, types.len())?;
	match types[index] {
		SpirvType::Scalar(size) => Ok(size),
		SpirvType::Vector { component, count } => spirv_type_size(types, component)?
			.checked_mul(count)
			.ok_or_else(|| invalid_artifact("SPIR-V vector byte size overflows u32")),
		SpirvType::Unknown | SpirvType::Struct(_) => Err(invalid_artifact(
			"SPIR-V push-constant member type cannot be sized exactly",
		)),
	}
}

fn invalid_artifact(message: impl Into<String>) -> Error {
	Error::backend_failure(
		"Slang",
		"shader-artifact validation",
		std::io::Error::other(message.into()),
	)
}

// Current shader ABI uses scalar/vector/fixed-array workgroup storage only.
// Parse the compiled artifact, not source names or vendor-specific thresholds.
fn reflect_workgroup_memory_size(words: &[u32]) -> Result<u32> {
	use std::collections::BTreeMap;
	const OP_TYPE_INT: u16 = 21;
	const OP_TYPE_FLOAT: u16 = 22;
	const OP_TYPE_VECTOR: u16 = 23;
	const OP_TYPE_ARRAY: u16 = 28;
	const OP_TYPE_POINTER: u16 = 32;
	const OP_CONSTANT: u16 = 43;
	const OP_VARIABLE: u16 = 59;
	const WORKGROUP: u32 = 4;
	if words.len() < 5 || words[0] != SPIRV_MAGIC {
		return Err(invalid_artifact("SPIR-V header is invalid"));
	}
	let bound =
		usize::try_from(words[3]).map_err(|_| invalid_artifact("SPIR-V ID bound exceeds usize"))?;
	if bound == 0 || bound > 1 << 22 {
		return Err(invalid_artifact("SPIR-V ID bound is invalid"));
	}
	let mut types = BTreeMap::<u32, (u16, Vec<u32>)>::new();
	let mut constants = BTreeMap::<u32, u32>::new();
	let mut pointees = Vec::new();
	let mut cursor = 5;
	while cursor < words.len() {
		let count = (words[cursor] >> 16) as usize;
		let opcode = words[cursor] as u16;
		let end = cursor
			.checked_add(count)
			.filter(|end| count > 0 && *end <= words.len())
			.ok_or_else(|| invalid_artifact("SPIR-V instruction exceeds module bounds"))?;
		let operands = &words[cursor + 1..end];
		match opcode {
			OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR | OP_TYPE_ARRAY | OP_TYPE_POINTER
				if operands.len() >= 2 =>
			{
				checked_spirv_id(operands[0], bound)?;
				types.insert(operands[0], (opcode, operands[1..].to_vec()));
			}
			OP_CONSTANT if operands.len() == 3 => {
				checked_spirv_id(operands[1], bound)?;
				constants.insert(operands[1], operands[2]);
			}
			OP_VARIABLE if operands.len() >= 3 && operands[2] == WORKGROUP => {
				checked_spirv_id(operands[0], bound)?;
				pointees.push(operands[0]);
			}
			_ => {}
		}
		cursor = end;
	}
	fn size(
		id: u32,
		types: &BTreeMap<u32, (u16, Vec<u32>)>,
		constants: &BTreeMap<u32, u32>,
		depth: u32,
	) -> Result<u32> {
		if depth > 64 {
			return Err(invalid_artifact("recursive workgroup type"));
		}
		let (opcode, operands) = types
			.get(&id)
			.ok_or_else(|| invalid_artifact("unknown workgroup type"))?;
		match (*opcode, operands.as_slice()) {
			(OP_TYPE_INT | OP_TYPE_FLOAT, [bits, ..]) if *bits > 0 && bits.is_multiple_of(8) => {
				Ok(bits / 8)
			}
			(OP_TYPE_VECTOR, [component, count]) if matches!(*count, 2 | 4) => {
				size(*component, types, constants, depth + 1)?
					.checked_mul(*count)
					.ok_or_else(|| invalid_artifact("workgroup vector size overflows"))
			}
			(OP_TYPE_ARRAY, [element, length]) => {
				let count = constants
					.get(length)
					.ok_or_else(|| invalid_artifact("workgroup array has no fixed length"))?;
				size(*element, types, constants, depth + 1)?
					.checked_mul(*count)
					.ok_or_else(|| invalid_artifact("workgroup array size overflows"))
			}
			(OP_TYPE_POINTER, [WORKGROUP, pointee]) => size(*pointee, types, constants, depth + 1),
			_ => Err(invalid_artifact("unsupported static workgroup type")),
		}
	}
	pointees.into_iter().try_fold(0_u32, |total, id| {
		total
			.checked_add(size(id, &types, &constants, 0)?)
			.ok_or_else(|| invalid_artifact("workgroup memory size overflows"))
	})
}

#[cfg(test)]
#[path = "../../../../../test/rs/lib/runtime/workgroup_memory_unit.rs"]
mod workgroup_memory_tests;
