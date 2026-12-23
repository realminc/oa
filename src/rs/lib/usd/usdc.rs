//! Pure-Rust OpenUSD Crate (`PXR-USDC` v0.4–v0.10) binary layer reader.

use std::collections::HashMap;

use crate::{Error, Result};

use super::model::{UsdLayer, UsdListOp, UsdReference, UsdSpec, UsdSpecType, UsdValue, f16_to_f32};

const USDC_MAGIC: &[u8; 8] = b"PXR-USDC";
const MAX_DECOMPRESSED_BYTES: usize = 4 * 1024 * 1024 * 1024;
const MAX_ARRAY_ELEMENTS: usize = 64_000_000;

/// Decode a `PXR-USDC` binary buffer into a [`UsdLayer`].
///
/// # Errors
///
/// Returns an error on bad magic, unsupported crate version, malformed
/// sections, or decompressed sizes exceeding the 4 GiB / 64M-element budgets.
pub fn parse_usdc(bytes: &[u8]) -> Result<UsdLayer> {
	if bytes.len() < 88 || &bytes[..8] != USDC_MAGIC {
		return Err(err("invalid PXR-USDC header"));
	}
	let major = bytes[8];
	let minor = bytes[9];
	if major != 0 || !(4..=10).contains(&minor) {
		return Err(err(&format!(
			"unsupported USDC crate version {major}.{minor}.{}",
			bytes[10]
		)));
	}
	let is_v07 = minor >= 7;
	let toc_offset = read_u64(bytes, 16)? as usize;
	let section_count = read_u64(bytes, toc_offset)? as usize;
	if section_count > 64 {
		return Err(err("USDC table of contents section count exceeds limit"));
	}
	let mut sections: HashMap<String, (usize, usize)> = HashMap::with_capacity(section_count);
	let mut off = toc_offset + 8;
	for _ in 0..section_count {
		let name_bytes = slice(bytes, off, 16)?;
		let end = name_bytes.iter().position(|&b| b == 0).unwrap_or(16);
		let name = std::str::from_utf8(&name_bytes[..end])
			.map_err(|_| err("USDC section name is not ASCII"))?
			.to_owned();
		let start = read_u64(bytes, off + 16)? as usize;
		let size = read_u64(bytes, off + 24)? as usize;
		if start.checked_add(size).is_none_or(|e| e > bytes.len()) {
			return Err(err(&format!("USDC section '{name}' exceeds file bounds")));
		}
		sections.insert(name, (start, size));
		off += 32;
	}

	let tokens = read_tokens(bytes, sections.get("TOKENS").copied(), is_v07)?;
	let strings = read_strings(bytes, sections.get("STRINGS").copied(), &tokens)?;
	let fields = read_fields(bytes, sections.get("FIELDS").copied(), is_v07)?;
	let fieldsets = read_fieldsets(bytes, sections.get("FIELDSETS").copied(), is_v07)?;
	let paths = read_paths(bytes, sections.get("PATHS").copied(), &tokens, is_v07)?;
	let specs = read_specs(bytes, sections.get("SPECS").copied(), is_v07)?;

	let ctx = CrateCtx {
		bytes,
		is_v07,
		tokens: &tokens,
		strings: &strings,
		paths: &paths,
	};

	let mut layer = UsdLayer::default();
	for (path_idx, fs_idx, spec_type_raw) in specs {
		let Some(path) = paths.get(path_idx) else {
			return Err(err("USDC spec references missing path index"));
		};
		let mut spec = UsdSpec::new(UsdSpecType::from_u32(spec_type_raw));
		let mut cursor = fs_idx;
		while let Some(&field_idx) = fieldsets.get(cursor) {
			if field_idx == u32::MAX {
				break;
			}
			let Some(&(tok_idx, rep)) = fields.get(field_idx as usize) else {
				return Err(err("USDC fieldset references missing field index"));
			};
			let Some(name) = tokens.get(tok_idx as usize) else {
				return Err(err("USDC field references missing token index"));
			};
			if let Some(value) = ctx.decode_rep(rep, 0)? {
				spec.fields.insert(name.clone(), value);
			}
			cursor += 1;
		}
		layer.specs.insert(path.clone(), spec);
	}
	Ok(layer)
}

struct CrateCtx<'a> {
	bytes: &'a [u8],
	is_v07: bool,
	tokens: &'a [String],
	strings: &'a [String],
	paths: &'a [String],
}

impl<'a> CrateCtx<'a> {
	fn read_count(&self, pos: &mut usize) -> Result<usize> {
		let count = if self.is_v07 {
			let v = read_u64(self.bytes, *pos)?;
			*pos += 8;
			usize::try_from(v).map_err(|_| err("USDC array count overflow"))?
		} else {
			let v = read_u32(self.bytes, *pos)?;
			*pos += 4;
			v as usize
		};
		if count > MAX_ARRAY_ELEMENTS {
			return Err(err("USDC array element count exceeds limit"));
		}
		Ok(count)
	}

	fn decode_rep(&self, rep: u64, depth: u32) -> Result<Option<UsdValue>> {
		if depth > 8 {
			return Err(err("USDC value nesting depth exceeded"));
		}
		let is_array = (rep >> 63) & 1 != 0;
		let is_inlined = (rep >> 62) & 1 != 0;
		let is_compressed = (rep >> 61) & 1 != 0;
		let type_id = ((rep >> 48) & 0xff) as u8;
		let payload = rep & ((1_u64 << 48) - 1);

		if is_array {
			return self.decode_array(type_id, payload as usize, is_compressed);
		}
		if is_inlined {
			return Ok(Some(self.decode_inline(type_id, payload)?));
		}
		self.decode_out_of_line(type_id, payload as usize, depth)
	}

	fn decode_inline(&self, type_id: u8, payload: u64) -> Result<UsdValue> {
		let low32 = payload as u32;
		Ok(match type_id {
			1 => UsdValue::Bool(low32 != 0),
			2 => UsdValue::UInt(u32::from(low32 as u8)),
			3 => UsdValue::Int(low32 as i32),
			4 => UsdValue::UInt(low32),
			5 => UsdValue::Int64(i64::from(low32 as i32)),
			6 => UsdValue::Int64(i64::from(low32)),
			7 => UsdValue::Float(f16_to_f32(low32 as u16)),
			8 => UsdValue::Float(f32::from_bits(low32)),
			9 => UsdValue::Double(f64::from(f32::from_bits(low32))),
			10 => UsdValue::String(
				self
					.strings
					.get(low32 as usize)
					.cloned()
					.ok_or_else(|| err("USDC inline string index out of bounds"))?,
			),
			11 => UsdValue::Token(
				self
					.tokens
					.get(low32 as usize)
					.cloned()
					.ok_or_else(|| err("USDC inline token index out of bounds"))?,
			),
			12 => UsdValue::AssetPath(
				self
					.tokens
					.get(low32 as usize)
					.cloned()
					.ok_or_else(|| err("USDC inline asset path token index out of bounds"))?,
			),
			15 => {
				let d = low32.to_le_bytes().map(|b| f64::from(b as i8));
				UsdValue::Matrix4d([
					[d[0], 0.0, 0.0, 0.0],
					[0.0, d[1], 0.0, 0.0],
					[0.0, 0.0, d[2], 0.0],
					[0.0, 0.0, 0.0, d[3]],
				])
			}
			19 => {
				let b = low32.to_le_bytes();
				UsdValue::Vec2d([f64::from(b[0] as i8), f64::from(b[1] as i8)])
			}
			20 | 21 => {
				let b = low32.to_le_bytes();
				UsdValue::Vec2f([f32::from(b[0] as i8), f32::from(b[1] as i8)])
			}
			23 => {
				let b = low32.to_le_bytes();
				UsdValue::Vec3d([
					f64::from(b[0] as i8),
					f64::from(b[1] as i8),
					f64::from(b[2] as i8),
				])
			}
			24 | 25 => {
				let b = low32.to_le_bytes();
				UsdValue::Vec3f([
					f32::from(b[0] as i8),
					f32::from(b[1] as i8),
					f32::from(b[2] as i8),
				])
			}
			27 => {
				let b = low32.to_le_bytes();
				UsdValue::Vec4d(b.map(|v| f64::from(v as i8)))
			}
			28 | 29 => {
				let b = low32.to_le_bytes();
				UsdValue::Vec4f(b.map(|v| f32::from(v as i8)))
			}
			42 => match low32 {
				0 => UsdValue::Token("def".to_owned()),
				1 => UsdValue::Token("over".to_owned()),
				2 => UsdValue::Token("class".to_owned()),
				_ => UsdValue::UInt(low32),
			},
			44 => match low32 {
				0 => UsdValue::Token("varying".to_owned()),
				1 => UsdValue::Token("uniform".to_owned()),
				_ => UsdValue::UInt(low32),
			},
			51 => UsdValue::None,
			_ => UsdValue::Other,
		})
	}

	fn decode_out_of_line(&self, type_id: u8, offset: usize, depth: u32) -> Result<Option<UsdValue>> {
		let b = self.bytes;
		Ok(Some(match type_id {
			5 => UsdValue::Int64(read_i64(b, offset)?),
			6 => UsdValue::Int64(read_u64(b, offset)? as i64),
			9 => UsdValue::Double(read_f64(b, offset)?),
			15 => {
				let mut m = [[0.0_f64; 4]; 4];
				for (r, row) in m.iter_mut().enumerate() {
					for (c, cell) in row.iter_mut().enumerate() {
						*cell = read_f64(b, offset + (r * 4 + c) * 8)?;
					}
				}
				UsdValue::Matrix4d(m)
			}
			16 => {
				// OpenUSD GfQuatd layout: (real, i, j, k)
				let w = read_f64(b, offset)? as f32;
				let x = read_f64(b, offset + 8)? as f32;
				let y = read_f64(b, offset + 16)? as f32;
				let z = read_f64(b, offset + 24)? as f32;
				UsdValue::Quatf([x, y, z, w])
			}
			17 => {
				let w = read_f32(b, offset)?;
				let x = read_f32(b, offset + 4)?;
				let y = read_f32(b, offset + 8)?;
				let z = read_f32(b, offset + 12)?;
				UsdValue::Quatf([x, y, z, w])
			}
			18 => {
				let w = f16_to_f32(read_u16(b, offset)?);
				let x = f16_to_f32(read_u16(b, offset + 2)?);
				let y = f16_to_f32(read_u16(b, offset + 4)?);
				let z = f16_to_f32(read_u16(b, offset + 6)?);
				UsdValue::Quatf([x, y, z, w])
			}
			19 => UsdValue::Vec2d([read_f64(b, offset)?, read_f64(b, offset + 8)?]),
			20 => UsdValue::Vec2f([read_f32(b, offset)?, read_f32(b, offset + 4)?]),
			21 => UsdValue::Vec2f([
				f16_to_f32(read_u16(b, offset)?),
				f16_to_f32(read_u16(b, offset + 2)?),
			]),
			23 => UsdValue::Vec3d([
				read_f64(b, offset)?,
				read_f64(b, offset + 8)?,
				read_f64(b, offset + 16)?,
			]),
			24 => UsdValue::Vec3f([
				read_f32(b, offset)?,
				read_f32(b, offset + 4)?,
				read_f32(b, offset + 8)?,
			]),
			25 => UsdValue::Vec3f([
				f16_to_f32(read_u16(b, offset)?),
				f16_to_f32(read_u16(b, offset + 2)?),
				f16_to_f32(read_u16(b, offset + 4)?),
			]),
			27 => UsdValue::Vec4d([
				read_f64(b, offset)?,
				read_f64(b, offset + 8)?,
				read_f64(b, offset + 16)?,
				read_f64(b, offset + 24)?,
			]),
			28 => UsdValue::Vec4f([
				read_f32(b, offset)?,
				read_f32(b, offset + 4)?,
				read_f32(b, offset + 8)?,
				read_f32(b, offset + 12)?,
			]),
			29 => UsdValue::Vec4f([
				f16_to_f32(read_u16(b, offset)?),
				f16_to_f32(read_u16(b, offset + 2)?),
				f16_to_f32(read_u16(b, offset + 4)?),
				f16_to_f32(read_u16(b, offset + 6)?),
			]),
			32 => {
				let tokens = self.read_u32_list_op(offset, self.tokens)?;
				UsdValue::TokenArray(tokens)
			}
			33 => {
				let strings = self.read_u32_list_op(offset, self.strings)?;
				UsdValue::StringArray(strings)
			}
			34 => {
				let paths = self.read_u32_list_op(offset, self.paths)?;
				UsdValue::PathList(paths)
			}
			35 | 55 => return self.read_arc_list_op(offset, type_id == 55, depth),
			40 => {
				let mut pos = offset;
				let count = read_u64(b, pos)? as usize;
				pos += 8;
				if count > MAX_ARRAY_ELEMENTS {
					return Err(err("USDC PathVector exceeds limit"));
				}
				let mut out = Vec::with_capacity(count);
				for _ in 0..count {
					let idx = read_u32(b, pos)? as usize;
					pos += 4;
					out.push(
						self
							.paths
							.get(idx)
							.cloned()
							.ok_or_else(|| err("USDC PathVector index out of bounds"))?,
					);
				}
				UsdValue::PathList(out)
			}
			41 => {
				let mut pos = offset;
				let count = read_u64(b, pos)? as usize;
				pos += 8;
				if count > MAX_ARRAY_ELEMENTS {
					return Err(err("USDC TokenVector exceeds limit"));
				}
				let mut out = Vec::with_capacity(count);
				for _ in 0..count {
					let idx = read_u32(b, pos)? as usize;
					pos += 4;
					out.push(
						self
							.tokens
							.get(idx)
							.cloned()
							.ok_or_else(|| err("USDC TokenVector index out of bounds"))?,
					);
				}
				UsdValue::TokenArray(out)
			}
			46 => {
				// TimeSamples: relative offset to deduplicated times ValueRep, then
				// relative offset to (u64 count, ValueRep[count]).
				let times_rel = read_i64(b, offset)?;
				let times_pos = add_rel(offset, times_rel)?;
				let times_rep = read_u64(b, times_pos)?;
				let times = match self.decode_rep(times_rep, depth + 1)? {
					Some(UsdValue::DoubleArray(v)) => v,
					Some(UsdValue::FloatArray(v)) => v.into_iter().map(f64::from).collect(),
					_ => return Err(err("USDC TimeSamples times payload is not a numeric array")),
				};
				let vals_rel_pos = times_pos + 8;
				let vals_rel = read_i64(b, vals_rel_pos)?;
				let mut vals_pos = add_rel(vals_rel_pos, vals_rel)?;
				let val_count = read_u64(b, vals_pos)? as usize;
				vals_pos += 8;
				if val_count != times.len() || val_count > MAX_ARRAY_ELEMENTS {
					return Err(err("USDC TimeSamples count mismatch"));
				}
				// Decode time samples (bounded) so animated SkelAnimation / xform tracks play back.
				let limit = val_count.min(65_536);
				let mut samples = Vec::with_capacity(limit);
				for &time in times.iter().take(limit) {
					let rep = read_u64(b, vals_pos)?;
					vals_pos += 8;
					if let Some(v) = self.decode_rep(rep, depth + 1)? {
						samples.push((time, v));
					}
				}
				UsdValue::TimeSamples(samples)
			}
			48 => {
				let mut pos = offset;
				let count = read_u64(b, pos)? as usize;
				pos += 8;
				if count > MAX_ARRAY_ELEMENTS {
					return Err(err("USDC DoubleVector exceeds limit"));
				}
				let mut out = Vec::with_capacity(count);
				for _ in 0..count {
					out.push(read_f64(b, pos)?);
					pos += 8;
				}
				UsdValue::DoubleArray(out)
			}
			31 | 45 => {
				// Map layouts: u64 count + pairs. Dictionary (31) pairs are
				// (u32 stringIdx + VtValue); VariantSelectionMap (45) pairs are
				// (u32 stringIdx + u32 stringIdx).
				let mut pos = offset;
				let count = read_u64(b, pos)? as usize;
				pos += 8;
				if count > MAX_ARRAY_ELEMENTS {
					return Err(err("USDC map entry count exceeds limit"));
				}
				let mut entries = Vec::with_capacity(count.min(65_536));
				for _ in 0..count {
					let kidx = read_u32(b, pos)? as usize;
					pos += 4;
					let key = self
						.strings
						.get(kidx)
						.cloned()
						.ok_or_else(|| err("USDC map key index out of bounds"))?;
					if type_id == 45 {
						let vidx = read_u32(b, pos)? as usize;
						pos += 4;
						let val = self
							.strings
							.get(vidx)
							.cloned()
							.ok_or_else(|| err("USDC map value index out of bounds"))?;
						entries.push((key, UsdValue::String(val)));
					} else {
						// VtValue: i64 forward offset → rep position, then rep.
						let rel = read_i64(b, pos)?;
						let rep_pos = add_rel(pos, rel)?;
						let rep = read_u64(b, rep_pos)?;
						pos = rep_pos + 8;
						if let Some(v) = self.decode_rep(rep, depth + 1)? {
							entries.push((key, v));
						}
					}
				}
				UsdValue::Dictionary(entries)
			}
			47 => {
				// SdfPayload: u32 stringIdx + u32 pathIdx (+ layerOffset ≥0.8).
				let sidx = read_u32(b, offset)? as usize;
				let pidx = read_u32(b, offset + 4)? as usize;
				UsdValue::Reference(UsdReference {
					asset_path: self
						.strings
						.get(sidx)
						.cloned()
						.ok_or_else(|| err("USDC payload string index out of bounds"))?,
					prim_path: self
						.paths
						.get(pidx)
						.cloned()
						.ok_or_else(|| err("USDC payload path index out of bounds"))?,
				})
			}
			50 => {
				let mut pos = offset;
				let count = read_u64(b, pos)? as usize;
				pos += 8;
				if count > MAX_ARRAY_ELEMENTS {
					return Err(err("USDC StringVector exceeds limit"));
				}
				let mut out = Vec::with_capacity(count);
				for _ in 0..count {
					let idx = read_u32(b, pos)? as usize;
					pos += 4;
					out.push(
						self
							.strings
							.get(idx)
							.cloned()
							.ok_or_else(|| err("USDC StringVector index out of bounds"))?,
					);
				}
				UsdValue::StringArray(out)
			}
			_ => return Ok(None),
		}))
	}

	/// `SdfReferenceListOp` (35) / `SdfPayloadListOp` (55): header byte then
	/// per-slot vectors in wire order (explicit, added, prepended, appended,
	/// deleted, ordered). Payload elements are `stringIdx + pathIdx +
	/// layerOffset`; references append a deferred-layout `VtValue` customData.
	fn read_arc_list_op(
		&self,
		offset: usize,
		is_payload: bool,
		_depth: u32,
	) -> Result<Option<UsdValue>> {
		let b = self.bytes;
		let header = *b
			.get(offset)
			.ok_or_else(|| err("USDC arc ListOp truncated"))?;
		let mut pos = offset + 1;
		let mut op = UsdListOp::default();
		for (flag, items) in [
			(0x02_u8, &mut op.explicit_items),
			(0x04, &mut op.added_items),
			(0x20, &mut op.prepended_items),
			(0x40, &mut op.appended_items),
			(0x08, &mut op.deleted_items),
			(0x10, &mut op.ordered_items),
		] {
			if header & flag == 0 {
				continue;
			}
			let count = read_u64(b, pos)? as usize;
			pos += 8;
			if count > MAX_ARRAY_ELEMENTS {
				return Err(err("USDC arc ListOp list exceeds limit"));
			}
			for _ in 0..count {
				let sidx = read_u32(b, pos)? as usize;
				let pidx = read_u32(b, pos + 4)? as usize;
				pos += 8;
				pos += 16; // SdfLayerOffset (offset, scale) — always written.
				if !is_payload {
					// customData VtDictionary: u64 count + (u32 key +
					// VtValue)* — VtValue = i64 rel→rep + rep.
					let n = read_u64(b, pos)? as usize;
					pos += 8;
					if n > MAX_ARRAY_ELEMENTS {
						return Err(err("USDC arc customData exceeds limit"));
					}
					for _ in 0..n {
						pos += 4; // key string index
						let rel = read_i64(b, pos)?;
						let rep_pos = add_rel(pos, rel)?;
						let _ = read_u64(b, rep_pos)?;
						pos = rep_pos + 8;
					}
				}
				items.push(UsdValue::Reference(UsdReference {
					asset_path: self
						.strings
						.get(sidx)
						.cloned()
						.ok_or_else(|| err("USDC arc string index out of bounds"))?,
					prim_path: self
						.paths
						.get(pidx)
						.cloned()
						.ok_or_else(|| err("USDC arc path index out of bounds"))?,
				}));
			}
		}
		Ok(Some(UsdValue::ListOp(op)))
	}

	fn read_u32_list_op(&self, offset: usize, table: &[String]) -> Result<Vec<String>> {
		let b = self.bytes;
		let header = *b.get(offset).ok_or_else(|| err("USDC ListOp truncated"))?;
		let mut pos = offset + 1;
		let read_list = |pos: &mut usize| -> Result<Vec<String>> {
			let count = read_u64(b, *pos)? as usize;
			*pos += 8;
			if count > MAX_ARRAY_ELEMENTS {
				return Err(err("USDC ListOp list exceeds limit"));
			}
			let mut out = Vec::with_capacity(count);
			for _ in 0..count {
				let idx = read_u32(b, *pos)? as usize;
				*pos += 4;
				out.push(
					table
						.get(idx)
						.cloned()
						.ok_or_else(|| err("USDC ListOp index out of bounds"))?,
				);
			}
			Ok(out)
		};
		let mut result = Vec::new();
		// OpenUSD ListOp serialization order: explicit (0x02), added (0x04),
		// prepended (0x20), appended (0x40), deleted (0x08), ordered (0x10).
		if header & 0x02 != 0 {
			result.extend(read_list(&mut pos)?);
		}
		if header & 0x04 != 0 {
			result.extend(read_list(&mut pos)?);
		}
		if header & 0x20 != 0 {
			let mut pre = read_list(&mut pos)?;
			pre.extend(result);
			result = pre;
		}
		if header & 0x40 != 0 {
			result.extend(read_list(&mut pos)?);
		}
		// Skip deleted/ordered lists if present.
		if header & 0x08 != 0 {
			let _ = read_list(&mut pos)?;
		}
		if header & 0x10 != 0 {
			let _ = read_list(&mut pos)?;
		}
		Ok(result)
	}

	fn decode_array(
		&self,
		type_id: u8,
		offset: usize,
		is_compressed: bool,
	) -> Result<Option<UsdValue>> {
		let b = self.bytes;
		let mut pos = offset;
		let count = self.read_count(&mut pos)?;
		Ok(Some(match type_id {
			3 => {
				let values = if is_compressed {
					let comp_len = read_u64(b, pos)? as usize;
					pos += 8;
					decode_ints_32(slice(b, pos, comp_len)?, count)?
				} else {
					let raw = slice(b, pos, count * 4)?;
					raw
						.as_chunks::<4>()
						.0
						.iter()
						.copied()
						.map(i32::from_le_bytes)
						.collect()
				};
				UsdValue::IntArray(values)
			}
			4 => {
				let values: Vec<i32> = if is_compressed {
					let comp_len = read_u64(b, pos)? as usize;
					pos += 8;
					decode_ints_32(slice(b, pos, comp_len)?, count)?
				} else {
					let raw = slice(b, pos, count * 4)?;
					raw
						.as_chunks::<4>()
						.0
						.iter()
						.copied()
						.map(i32::from_le_bytes)
						.collect()
				};
				UsdValue::IntArray(values)
			}
			7 => {
				let values = if is_compressed {
					decode_compressed_floats(b, pos, count, FloatKind::Half)?
				} else {
					let raw = slice(b, pos, count * 2)?;
					raw
						.as_chunks::<2>()
						.0
						.iter()
						.copied()
						.map(|c| f16_to_f32(u16::from_le_bytes(c)))
						.collect()
				};
				UsdValue::FloatArray(values)
			}
			8 => {
				let values = if is_compressed {
					decode_compressed_floats(b, pos, count, FloatKind::F32)?
				} else {
					let raw = slice(b, pos, count * 4)?;
					raw
						.as_chunks::<4>()
						.0
						.iter()
						.copied()
						.map(f32::from_le_bytes)
						.collect()
				};
				UsdValue::FloatArray(values)
			}
			9 => {
				let values = if is_compressed {
					decode_compressed_doubles(b, pos, count)?
				} else {
					let raw = slice(b, pos, count * 8)?;
					raw
						.as_chunks::<8>()
						.0
						.iter()
						.copied()
						.map(f64::from_le_bytes)
						.collect()
				};
				UsdValue::DoubleArray(values)
			}
			10 => {
				let raw = slice(b, pos, count * 4)?;
				let mut out = Vec::with_capacity(count);
				for chunk in raw.as_chunks::<4>().0 {
					let idx = u32::from_le_bytes(*chunk) as usize;
					out.push(
						self
							.strings
							.get(idx)
							.cloned()
							.ok_or_else(|| err("USDC String[] index out of bounds"))?,
					);
				}
				UsdValue::StringArray(out)
			}
			12 => {
				let raw = slice(b, pos, count * 4)?;
				let mut out = Vec::with_capacity(count);
				for chunk in raw.as_chunks::<4>().0 {
					let idx = u32::from_le_bytes(*chunk) as usize;
					out.push(
						self
							.strings
							.get(idx)
							.cloned()
							.ok_or_else(|| err("USDC AssetPath[] index out of bounds"))?,
					);
				}
				UsdValue::AssetPathArray(out)
			}
			11 => {
				let indices: Vec<u32> = if is_compressed {
					let comp_len = read_u64(b, pos)? as usize;
					pos += 8;
					decode_ints_32(slice(b, pos, comp_len)?, count)?
						.into_iter()
						.map(|v| v as u32)
						.collect()
				} else {
					let raw = slice(b, pos, count * 4)?;
					raw
						.as_chunks::<4>()
						.0
						.iter()
						.copied()
						.map(u32::from_le_bytes)
						.collect()
				};
				let mut out = Vec::with_capacity(count);
				for idx in indices {
					out.push(
						self
							.tokens
							.get(idx as usize)
							.cloned()
							.ok_or_else(|| err("USDC Token[] index out of bounds"))?,
					);
				}
				UsdValue::TokenArray(out)
			}
			15 => {
				let raw = slice(b, pos, count * 128)?;
				let out = raw
					.as_chunks::<128>()
					.0
					.iter()
					.map(|c| {
						let mut m = [[0.0_f64; 4]; 4];
						for (r, row) in m.iter_mut().enumerate() {
							for (col, cell) in row.iter_mut().enumerate() {
								let off = (r * 4 + col) * 8;
								*cell = f64::from_le_bytes(c[off..off + 8].try_into().unwrap());
							}
						}
						m
					})
					.collect();
				UsdValue::Matrix4dArray(out)
			}
			16 => {
				// GfQuatd[] -> OA [x, y, z, w]
				let raw = slice(b, pos, count * 32)?;
				let out = raw
					.as_chunks::<32>()
					.0
					.iter()
					.map(|c| {
						let w = f64::from_le_bytes(c[0..8].try_into().unwrap()) as f32;
						let x = f64::from_le_bytes(c[8..16].try_into().unwrap()) as f32;
						let y = f64::from_le_bytes(c[16..24].try_into().unwrap()) as f32;
						let z = f64::from_le_bytes(c[24..32].try_into().unwrap()) as f32;
						[x, y, z, w]
					})
					.collect();
				UsdValue::QuatfArray(out)
			}
			17 => {
				// GfQuatf[] -> OA [x, y, z, w]
				let raw = slice(b, pos, count * 16)?;
				let out = raw
					.as_chunks::<16>()
					.0
					.iter()
					.map(|c| {
						let w = f32::from_le_bytes(c[0..4].try_into().unwrap());
						let x = f32::from_le_bytes(c[4..8].try_into().unwrap());
						let y = f32::from_le_bytes(c[8..12].try_into().unwrap());
						let z = f32::from_le_bytes(c[12..16].try_into().unwrap());
						[x, y, z, w]
					})
					.collect();
				UsdValue::QuatfArray(out)
			}
			18 => {
				// GfQuath[] -> OA [x, y, z, w]
				let raw = slice(b, pos, count * 8)?;
				let out = raw
					.as_chunks::<8>()
					.0
					.iter()
					.map(|c| {
						let w = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
						let x = f16_to_f32(u16::from_le_bytes([c[2], c[3]]));
						let y = f16_to_f32(u16::from_le_bytes([c[4], c[5]]));
						let z = f16_to_f32(u16::from_le_bytes([c[6], c[7]]));
						[x, y, z, w]
					})
					.collect();
				UsdValue::QuatfArray(out)
			}
			19 => {
				let raw = slice(b, pos, count * 16)?;
				let out = raw
					.as_chunks::<16>()
					.0
					.iter()
					.map(|c| {
						[
							f64::from_le_bytes(c[0..8].try_into().unwrap()) as f32,
							f64::from_le_bytes(c[8..16].try_into().unwrap()) as f32,
						]
					})
					.collect();
				UsdValue::Vec2fArray(out)
			}
			20 => {
				let raw = slice(b, pos, count * 8)?;
				let out = raw
					.as_chunks::<8>()
					.0
					.iter()
					.map(|c| {
						[
							f32::from_le_bytes(c[0..4].try_into().unwrap()),
							f32::from_le_bytes(c[4..8].try_into().unwrap()),
						]
					})
					.collect();
				UsdValue::Vec2fArray(out)
			}
			21 => {
				let raw = slice(b, pos, count * 4)?;
				let out = raw
					.as_chunks::<4>()
					.0
					.iter()
					.map(|c| {
						[
							f16_to_f32(u16::from_le_bytes([c[0], c[1]])),
							f16_to_f32(u16::from_le_bytes([c[2], c[3]])),
						]
					})
					.collect();
				UsdValue::Vec2fArray(out)
			}
			23 => {
				let raw = slice(b, pos, count * 24)?;
				let out = raw
					.as_chunks::<24>()
					.0
					.iter()
					.map(|c| {
						[
							f64::from_le_bytes(c[0..8].try_into().unwrap()) as f32,
							f64::from_le_bytes(c[8..16].try_into().unwrap()) as f32,
							f64::from_le_bytes(c[16..24].try_into().unwrap()) as f32,
						]
					})
					.collect();
				UsdValue::Vec3fArray(out)
			}
			24 => {
				let raw = slice(b, pos, count * 12)?;
				let out = raw
					.as_chunks::<12>()
					.0
					.iter()
					.map(|c| {
						[
							f32::from_le_bytes(c[0..4].try_into().unwrap()),
							f32::from_le_bytes(c[4..8].try_into().unwrap()),
							f32::from_le_bytes(c[8..12].try_into().unwrap()),
						]
					})
					.collect();
				UsdValue::Vec3fArray(out)
			}
			25 => {
				let raw = slice(b, pos, count * 6)?;
				let out = raw
					.as_chunks::<6>()
					.0
					.iter()
					.map(|c| {
						[
							f16_to_f32(u16::from_le_bytes([c[0], c[1]])),
							f16_to_f32(u16::from_le_bytes([c[2], c[3]])),
							f16_to_f32(u16::from_le_bytes([c[4], c[5]])),
						]
					})
					.collect();
				UsdValue::Vec3fArray(out)
			}
			27 | 28 => return Ok(None),
			_ => return Ok(None),
		}))
	}
}

#[derive(Clone, Copy)]
enum FloatKind {
	Half,
	F32,
}

fn decode_compressed_floats(
	bytes: &[u8],
	mut pos: usize,
	count: usize,
	kind: FloatKind,
) -> Result<Vec<f32>> {
	let code = *bytes
		.get(pos)
		.ok_or_else(|| err("USDC compressed float array missing code byte"))?;
	pos += 1;
	match code {
		b'i' => {
			let comp_len = read_u64(bytes, pos)? as usize;
			pos += 8;
			Ok(
				decode_ints_32(slice(bytes, pos, comp_len)?, count)?
					.into_iter()
					.map(|v| v as f32)
					.collect(),
			)
		}
		b't' => {
			let lut_len = read_u32(bytes, pos)? as usize;
			pos += 4;
			if lut_len > MAX_ARRAY_ELEMENTS {
				return Err(err("USDC float LUT exceeds limit"));
			}
			let lut: Vec<f32> = match kind {
				FloatKind::Half => {
					let raw = slice(bytes, pos, lut_len * 2)?;
					pos += lut_len * 2;
					raw
						.as_chunks::<2>()
						.0
						.iter()
						.copied()
						.map(|c| f16_to_f32(u16::from_le_bytes(c)))
						.collect()
				}
				FloatKind::F32 => {
					let raw = slice(bytes, pos, lut_len * 4)?;
					pos += lut_len * 4;
					raw
						.as_chunks::<4>()
						.0
						.iter()
						.copied()
						.map(f32::from_le_bytes)
						.collect()
				}
			};
			let comp_len = read_u64(bytes, pos)? as usize;
			pos += 8;
			let indices = decode_ints_32(slice(bytes, pos, comp_len)?, count)?;
			indices
				.into_iter()
				.map(|i| {
					lut
						.get(i as u32 as usize)
						.copied()
						.ok_or_else(|| err("USDC float LUT index out of bounds"))
				})
				.collect()
		}
		_ => Err(err("USDC unknown compressed float encoding")),
	}
}

fn decode_compressed_doubles(bytes: &[u8], mut pos: usize, count: usize) -> Result<Vec<f64>> {
	let code = *bytes
		.get(pos)
		.ok_or_else(|| err("USDC compressed double array missing code byte"))?;
	pos += 1;
	match code {
		b'i' => {
			let comp_len = read_u64(bytes, pos)? as usize;
			pos += 8;
			Ok(
				decode_ints_32(slice(bytes, pos, comp_len)?, count)?
					.into_iter()
					.map(f64::from)
					.collect(),
			)
		}
		b't' => {
			let lut_len = read_u32(bytes, pos)? as usize;
			pos += 4;
			if lut_len > MAX_ARRAY_ELEMENTS {
				return Err(err("USDC double LUT exceeds limit"));
			}
			let raw = slice(bytes, pos, lut_len * 8)?;
			pos += lut_len * 8;
			let lut: Vec<f64> = raw
				.as_chunks::<8>()
				.0
				.iter()
				.copied()
				.map(f64::from_le_bytes)
				.collect();
			let comp_len = read_u64(bytes, pos)? as usize;
			pos += 8;
			let indices = decode_ints_32(slice(bytes, pos, comp_len)?, count)?;
			indices
				.into_iter()
				.map(|i| {
					lut
						.get(i as u32 as usize)
						.copied()
						.ok_or_else(|| err("USDC double LUT index out of bounds"))
				})
				.collect()
		}
		_ => Err(err("USDC unknown compressed double encoding")),
	}
}

// ── Section readers ──────────────────────────────────────────────────────────

fn read_tokens(bytes: &[u8], section: Option<(usize, usize)>, is_v07: bool) -> Result<Vec<String>> {
	let Some((start, _)) = section else {
		return Ok(Vec::new());
	};
	let count = read_u64(bytes, start)? as usize;
	let uncomp_len = read_u64(bytes, start + 8)? as usize;
	if uncomp_len > MAX_DECOMPRESSED_BYTES || count > MAX_ARRAY_ELEMENTS {
		return Err(err("USDC TOKENS section exceeds budget"));
	}
	let raw = if is_v07 {
		let comp_len = read_u64(bytes, start + 16)? as usize;
		tf_decompress(slice(bytes, start + 24, comp_len)?, uncomp_len)?
	} else {
		slice(bytes, start + 16, uncomp_len)?.to_vec()
	};
	let mut tokens = Vec::with_capacity(count);
	for part in raw.split(|&b| b == 0).take(count) {
		tokens.push(
			std::str::from_utf8(part)
				.map_err(|_| err("USDC token is not valid UTF-8"))?
				.to_owned(),
		);
	}
	if tokens.len() != count {
		return Err(err("USDC TOKENS count mismatch"));
	}
	Ok(tokens)
}

fn read_strings(
	bytes: &[u8],
	section: Option<(usize, usize)>,
	tokens: &[String],
) -> Result<Vec<String>> {
	let Some((start, _)) = section else {
		return Ok(Vec::new());
	};
	let count = read_u64(bytes, start)? as usize;
	if count > MAX_ARRAY_ELEMENTS {
		return Err(err("USDC STRINGS count exceeds limit"));
	}
	let raw = slice(bytes, start + 8, count * 4)?;
	let mut out = Vec::with_capacity(count);
	for chunk in raw.as_chunks::<4>().0 {
		let idx = u32::from_le_bytes(*chunk) as usize;
		out.push(
			tokens
				.get(idx)
				.cloned()
				.ok_or_else(|| err("USDC STRINGS token index out of bounds"))?,
		);
	}
	Ok(out)
}

fn read_fields(
	bytes: &[u8],
	section: Option<(usize, usize)>,
	is_v07: bool,
) -> Result<Vec<(u32, u64)>> {
	let Some((start, _)) = section else {
		return Ok(Vec::new());
	};
	let mut pos = start;
	let count = read_u64(bytes, pos)? as usize;
	pos += 8;
	if count > MAX_ARRAY_ELEMENTS {
		return Err(err("USDC FIELDS count exceeds limit"));
	}
	if !is_v07 {
		let mut out = Vec::with_capacity(count);
		for _ in 0..count {
			let tok = read_u32(bytes, pos)?;
			let rep = read_u64(bytes, pos + 4)?;
			pos += 12;
			out.push((tok, rep));
		}
		return Ok(out);
	}
	let comp_tok = read_u64(bytes, pos)? as usize;
	pos += 8;
	let tok_indices = decode_ints_32(slice(bytes, pos, comp_tok)?, count)?;
	pos += comp_tok;
	let comp_reps = read_u64(bytes, pos)? as usize;
	pos += 8;
	let reps_raw = tf_decompress(slice(bytes, pos, comp_reps)?, count * 8)?;
	if reps_raw.len() < count * 8 {
		return Err(err("USDC FIELDS reps truncated"));
	}
	let mut out = Vec::with_capacity(count);
	for (tok, chunk) in tok_indices.into_iter().zip(reps_raw.as_chunks::<8>().0) {
		out.push((tok as u32, u64::from_le_bytes(*chunk)));
	}
	Ok(out)
}

fn read_fieldsets(bytes: &[u8], section: Option<(usize, usize)>, is_v07: bool) -> Result<Vec<u32>> {
	let Some((start, _)) = section else {
		return Ok(Vec::new());
	};
	let count = read_u64(bytes, start)? as usize;
	if count > MAX_ARRAY_ELEMENTS {
		return Err(err("USDC FIELDSETS count exceeds limit"));
	}
	if !is_v07 {
		let raw = slice(bytes, start + 8, count * 4)?;
		return Ok(
			raw
				.as_chunks::<4>()
				.0
				.iter()
				.copied()
				.map(u32::from_le_bytes)
				.collect(),
		);
	}
	let comp_len = read_u64(bytes, start + 8)? as usize;
	Ok(
		decode_ints_32(slice(bytes, start + 16, comp_len)?, count)?
			.into_iter()
			.map(|v| v as u32)
			.collect(),
	)
}

fn read_paths(
	bytes: &[u8],
	section: Option<(usize, usize)>,
	tokens: &[String],
	is_v07: bool,
) -> Result<Vec<String>> {
	let Some((start, _)) = section else {
		return Ok(Vec::new());
	};
	let mut pos = start;
	let num_paths = read_u64(bytes, pos)? as usize;
	pos += 8;
	if num_paths > MAX_ARRAY_ELEMENTS {
		return Err(err("USDC PATHS count exceeds limit"));
	}
	if !is_v07 {
		return Err(err("USDC pre-0.7 uncompressed path tree is not supported"));
	}
	let num_encoded = read_u64(bytes, pos)? as usize;
	pos += 8;
	if num_encoded > MAX_ARRAY_ELEMENTS {
		return Err(err("USDC encoded path count exceeds limit"));
	}
	let c1 = read_u64(bytes, pos)? as usize;
	pos += 8;
	let path_indices = decode_ints_32(slice(bytes, pos, c1)?, num_encoded)?;
	pos += c1;
	let c2 = read_u64(bytes, pos)? as usize;
	pos += 8;
	let elem_tokens = decode_ints_32(slice(bytes, pos, c2)?, num_encoded)?;
	pos += c2;
	let c3 = read_u64(bytes, pos)? as usize;
	pos += 8;
	let jumps = decode_ints_32(slice(bytes, pos, c3)?, num_encoded)?;

	let mut paths = vec![String::new(); num_paths];
	if num_encoded == 0 {
		return Ok(paths);
	}
	// Iterative pre-order walk of the compressed path tree.
	let mut stack: Vec<(usize, String)> = vec![(0, String::new())];
	while let Some((idx, parent)) = stack.pop() {
		if idx >= num_encoded {
			return Err(err("USDC path tree jump out of bounds"));
		}
		let elem = elem_tokens[idx];
		let tok_idx = elem.unsigned_abs() as usize;
		let tok = tokens
			.get(tok_idx)
			.ok_or_else(|| err("USDC path token index out of bounds"))?;
		let current = if parent.is_empty() && tok.is_empty() {
			"/".to_owned()
		} else if elem < 0 {
			if parent == "/" {
				format!("/.{tok}")
			} else {
				format!("{parent}.{tok}")
			}
		} else if parent == "/" || parent.is_empty() {
			format!("/{tok}")
		} else {
			format!("{parent}/{tok}")
		};
		let pidx = path_indices[idx] as u32 as usize;
		if pidx >= num_paths {
			return Err(err("USDC path index out of bounds"));
		}
		paths[pidx] = current.clone();

		let jump = jumps[idx];
		// jump: -2 = leaf/end, -1 = only child (idx+1), 0 = only sibling (idx+1), >0 = child (idx+1) & sibling (idx+jump).
		let has_child = jump == -1 || jump > 0;
		let has_sibling = jump >= 0;
		if has_sibling {
			let sib_idx = if jump == 0 {
				idx + 1
			} else {
				idx + jump as usize
			};
			stack.push((sib_idx, parent));
		}
		if has_child {
			stack.push((idx + 1, current));
		}
	}
	Ok(paths)
}

fn read_specs(
	bytes: &[u8],
	section: Option<(usize, usize)>,
	is_v07: bool,
) -> Result<Vec<(usize, usize, u32)>> {
	let Some((start, _)) = section else {
		return Ok(Vec::new());
	};
	let mut pos = start;
	let count = read_u64(bytes, pos)? as usize;
	pos += 8;
	if count > MAX_ARRAY_ELEMENTS {
		return Err(err("USDC SPECS count exceeds limit"));
	}
	if !is_v07 {
		let mut out = Vec::with_capacity(count);
		for _ in 0..count {
			let p = read_u32(bytes, pos)? as usize;
			let f = read_u32(bytes, pos + 4)? as usize;
			let t = read_u32(bytes, pos + 8)?;
			pos += 12;
			out.push((p, f, t));
		}
		return Ok(out);
	}
	let c1 = read_u64(bytes, pos)? as usize;
	pos += 8;
	let path_indices = decode_ints_32(slice(bytes, pos, c1)?, count)?;
	pos += c1;
	let c2 = read_u64(bytes, pos)? as usize;
	pos += 8;
	let fs_indices = decode_ints_32(slice(bytes, pos, c2)?, count)?;
	pos += c2;
	let c3 = read_u64(bytes, pos)? as usize;
	pos += 8;
	let spec_types = decode_ints_32(slice(bytes, pos, c3)?, count)?;

	Ok(
		path_indices
			.into_iter()
			.zip(fs_indices)
			.zip(spec_types)
			.map(|((p, f), t)| (p as u32 as usize, f as u32 as usize, t as u32))
			.collect(),
	)
}

// ── Compression primitives (OpenUSD TfFastCompression / LZ4 + IntegerCoding) ─

fn decode_ints_32(compressed: &[u8], count: usize) -> Result<Vec<i32>> {
	if count == 0 {
		return Ok(Vec::new());
	}
	let code_bytes = count.div_ceil(4);
	let max_encoded = 4 + code_bytes + count * 4;
	let buf = tf_decompress(compressed, max_encoded)?;
	if buf.len() < 4 + code_bytes {
		return Err(err("USDC integer stream truncated"));
	}
	let common = i32::from_le_bytes(buf[0..4].try_into().unwrap());
	let codes = &buf[4..4 + code_bytes];
	let mut p = 4 + code_bytes;
	let mut out = Vec::with_capacity(count);
	let mut prev: i32 = 0;
	for i in 0..count {
		let code = (codes[i >> 2] >> ((i & 3) * 2)) & 0x3;
		let delta = match code {
			0 => common,
			1 => {
				let v = *buf.get(p).ok_or_else(|| err("USDC int8 delta truncated"))? as i8;
				p += 1;
				i32::from(v)
			}
			2 => {
				let s = slice(&buf, p, 2)?;
				p += 2;
				i32::from(i16::from_le_bytes([s[0], s[1]]))
			}
			_ => {
				let s = slice(&buf, p, 4)?;
				p += 4;
				i32::from_le_bytes([s[0], s[1], s[2], s[3]])
			}
		};
		prev = prev.wrapping_add(delta);
		out.push(prev);
	}
	Ok(out)
}

fn tf_decompress(src: &[u8], max_out: usize) -> Result<Vec<u8>> {
	let Some(&chunks) = src.first() else {
		return Err(err("empty USDC compressed block"));
	};
	let limit = max_out.min(MAX_DECOMPRESSED_BYTES);
	if chunks == 0 {
		return lz4_decompress(&src[1..], limit);
	}
	let mut out = Vec::with_capacity(limit.min(65536));
	let mut pos = 1;
	for _ in 0..chunks {
		let clen = read_i32(src, pos)?;
		if clen < 0 {
			return Err(err("negative USDC LZ4 chunk length"));
		}
		pos += 4;
		let chunk = slice(src, pos, clen as usize)?;
		pos += clen as usize;
		let remaining = limit.saturating_sub(out.len());
		let part = lz4_decompress(chunk, remaining)?;
		out.extend_from_slice(&part);
	}
	Ok(out)
}

fn lz4_decompress(src: &[u8], max_out: usize) -> Result<Vec<u8>> {
	let mut out = Vec::with_capacity(max_out.min(65536));
	let mut i = 0;
	let n = src.len();
	while i < n {
		let tok = src[i];
		i += 1;
		let mut lit_len = usize::from(tok >> 4);
		if lit_len == 15 {
			loop {
				let b = *src.get(i).ok_or_else(|| err("LZ4 literal length EOF"))?;
				i += 1;
				lit_len += usize::from(b);
				if b != 255 {
					break;
				}
			}
		}
		if i + lit_len > n || out.len() + lit_len > max_out {
			return Err(err("LZ4 literal copy exceeds bounds"));
		}
		out.extend_from_slice(&src[i..i + lit_len]);
		i += lit_len;
		if i >= n {
			break;
		}
		if i + 2 > n {
			return Err(err("LZ4 match offset EOF"));
		}
		let offset = usize::from(u16::from_le_bytes([src[i], src[i + 1]]));
		i += 2;
		if offset == 0 || offset > out.len() {
			return Err(err("LZ4 match offset out of range"));
		}
		let mut match_len = usize::from(tok & 0x0f) + 4;
		if (tok & 0x0f) == 15 {
			loop {
				let b = *src.get(i).ok_or_else(|| err("LZ4 match length EOF"))?;
				i += 1;
				match_len += usize::from(b);
				if b != 255 {
					break;
				}
			}
		}
		if out.len() + match_len > max_out {
			return Err(err("LZ4 match copy exceeds output budget"));
		}
		let start = out.len() - offset;
		for k in 0..match_len {
			let byte = out[start + k];
			out.push(byte);
		}
	}
	Ok(out)
}

// ── Byte helpers ─────────────────────────────────────────────────────────────

fn slice(bytes: &[u8], start: usize, len: usize) -> Result<&[u8]> {
	let end = start
		.checked_add(len)
		.ok_or_else(|| err("USDC offset overflow"))?;
	bytes
		.get(start..end)
		.ok_or_else(|| err("USDC unexpected EOF"))
}

fn read_u16(bytes: &[u8], off: usize) -> Result<u16> {
	let s = slice(bytes, off, 2)?;
	Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32> {
	let s = slice(bytes, off, 4)?;
	Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_i32(bytes: &[u8], off: usize) -> Result<i32> {
	let s = slice(bytes, off, 4)?;
	Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64(bytes: &[u8], off: usize) -> Result<u64> {
	let s = slice(bytes, off, 8)?;
	Ok(u64::from_le_bytes(s.try_into().unwrap()))
}

fn read_i64(bytes: &[u8], off: usize) -> Result<i64> {
	let s = slice(bytes, off, 8)?;
	Ok(i64::from_le_bytes(s.try_into().unwrap()))
}

fn read_f32(bytes: &[u8], off: usize) -> Result<f32> {
	let s = slice(bytes, off, 4)?;
	Ok(f32::from_le_bytes(s.try_into().unwrap()))
}

fn read_f64(bytes: &[u8], off: usize) -> Result<f64> {
	let s = slice(bytes, off, 8)?;
	Ok(f64::from_le_bytes(s.try_into().unwrap()))
}

fn add_rel(base: usize, rel: i64) -> Result<usize> {
	let sum = base as i128 + i128::from(rel);
	usize::try_from(sum).map_err(|_| err("USDC relative offset out of range"))
}

// ── Layer → crate emission ───────────────────────────────────────────────────

/// Serialize a [`UsdLayer`] to a `PXR-USDC` v0.8.0 binary buffer.
///
/// Integer streams use the crate integer-coding scheme wrapped in a
/// literal-only LZ4 frame, and arrays are stored uncompressed — both are legal
/// encodings every `>= 0.4` crate reader (including ours and `usdcat`)
/// decodes. Out-of-line value payloads live in a data region right after the
/// 88-byte bootstrap, matching pxr's own file layout.
///
/// # Errors
///
/// Returns an error on spec paths or field values the crate format cannot
/// encode, or on token/field counts exceeding `u32` limits.
pub fn write_usdc(layer: &UsdLayer) -> Result<Vec<u8>> {
	let mut w = UsdcWriter::new();
	w.collect(layer);
	w.finish()
}

/// Absolute file offset where streamed rep payloads begin (right after the
/// 88-byte bootstrap).
const DATA_START: usize = 88;

struct UsdcWriter {
	tokens: Vec<String>,
	token_index: HashMap<String, u32>,
	/// STRINGS entries are indices into TOKENS.
	strings: Vec<u32>,
	string_index: HashMap<String, u32>,
	paths: Vec<String>,
	path_index: HashMap<String, u32>,
	fields: Vec<(u32, u64)>,
	field_index: HashMap<(u32, u64), u32>,
	fieldsets: Vec<u32>,
	fieldset_index: HashMap<Vec<u32>, u32>,
	/// Out-of-line rep payloads (absolute file offset = DATA_START + len).
	data: Vec<u8>,
	/// (path index, fieldset index, spec type) in emission order.
	specs: Vec<(u32, u32, u32)>,
}

impl UsdcWriter {
	fn new() -> Self {
		let mut w = Self {
			tokens: Vec::new(),
			token_index: HashMap::new(),
			strings: Vec::new(),
			string_index: HashMap::new(),
			paths: Vec::new(),
			path_index: HashMap::new(),
			fields: Vec::new(),
			field_index: HashMap::new(),
			fieldsets: Vec::new(),
			fieldset_index: HashMap::new(),
			data: Vec::new(),
			specs: Vec::new(),
		};
		// The root path element uses the empty token.
		w.token("");
		w
	}

	fn token(&mut self, t: &str) -> u32 {
		if let Some(&i) = self.token_index.get(t) {
			return i;
		}
		let i = self.tokens.len() as u32;
		self.tokens.push(t.to_owned());
		self.token_index.insert(t.to_owned(), i);
		i
	}

	fn string(&mut self, s: &str) -> u32 {
		if let Some(&i) = self.string_index.get(s) {
			return i;
		}
		let tok = self.token(s);
		let i = self.strings.len() as u32;
		self.strings.push(tok);
		self.string_index.insert(s.to_owned(), i);
		i
	}

	/// Register `path` plus all its ancestors; returns the path index of `path`.
	fn path(&mut self, path: &str) -> u32 {
		if let Some(&i) = self.path_index.get(path) {
			return i;
		}
		let normalized = if path.is_empty() { "/" } else { path };
		if normalized != "/" {
			// Register each ancestor path and every element token
			// (`/A/B.prop` → paths /A, /A/B, /A/B.prop; tokens A, B, prop).
			let mut ancestor = String::new();
			for seg in normalized.trim_start_matches('/').split('/') {
				if seg.is_empty() {
					continue;
				}
				if !ancestor.is_empty() {
					ancestor.push('/');
				}
				if let Some((prim, prop)) = seg.split_once('.') {
					ancestor.push_str(prim);
					self.token(prim);
					self.register_path(&format!("/{ancestor}"));
					self.token(prop);
					ancestor.push('.');
					ancestor.push_str(prop);
				} else {
					ancestor.push_str(seg);
					self.token(seg);
				}
				self.register_path(&format!("/{ancestor}"));
			}
		}
		self.register_path(normalized)
	}

	fn register_path(&mut self, p: &str) -> u32 {
		if let Some(&i) = self.path_index.get(p) {
			return i;
		}
		let i = self.paths.len() as u32;
		self.paths.push(p.to_owned());
		self.path_index.insert(p.to_owned(), i);
		i
	}

	fn field(&mut self, tok: u32, rep: u64) -> u32 {
		if let Some(&i) = self.field_index.get(&(tok, rep)) {
			return i;
		}
		let i = self.fields.len() as u32;
		self.fields.push((tok, rep));
		self.field_index.insert((tok, rep), i);
		i
	}

	fn fieldset(&mut self, indices: &[u32]) -> u32 {
		if let Some(&i) = self.fieldset_index.get(indices) {
			return i;
		}
		let i = self.fieldsets.len() as u32;
		self.fieldsets.extend_from_slice(indices);
		self.fieldsets.push(u32::MAX);
		self.fieldset_index.insert(indices.to_vec(), i);
		i
	}

	fn tell(&self) -> u64 {
		(DATA_START + self.data.len()) as u64
	}

	fn align_data(&mut self, align: usize) {
		while !(DATA_START + self.data.len()).is_multiple_of(align) {
			self.data.push(0);
		}
	}

	fn patch_i64(&mut self, file_pos: u64, v: i64) {
		let at = (file_pos as usize) - DATA_START;
		self.data[at..at + 8].copy_from_slice(&v.to_le_bytes());
	}

	// ── Spec traversal ────────────────────────────────────────────────────

	/// Canonical spec order: pseudo-root, then each prim's specs in authored
	/// `properties`/`primChildren` order with variant sets (and the variants'
	/// contents) visited before sibling prims; leftover paths appended sorted.
	fn collect(&mut self, layer: &UsdLayer) {
		let mut order: Vec<String> = Vec::new();
		fn visit(layer: &UsdLayer, path: &str, order: &mut Vec<String>) {
			if layer.spec(path).is_none() {
				return;
			}
			order.push(path.to_owned());
			for prop in layer.properties(path) {
				let ppath = format!("{path}.{prop}");
				if layer.spec(&ppath).is_some() {
					order.push(ppath);
				}
			}
			// Variant sets in authored order, then each variant's contents.
			if let Some(UsdValue::TokenArray(sets)) =
				layer.spec(path).and_then(|s| s.field("variantSetChildren"))
			{
				for set in sets {
					let set_path = format!("{path}/{{{set}=}}");
					if layer.spec(&set_path).is_none() {
						continue;
					}
					order.push(set_path.clone());
					if let Some(UsdValue::TokenArray(sels)) = layer
						.spec(&set_path)
						.and_then(|s| s.field("variantChildren"))
					{
						for sel in sels {
							visit(layer, &format!("{path}/{{{set}={sel}}}"), order);
						}
					}
				}
			}
			for child in layer.prim_children(path) {
				visit(layer, &format!("{path}/{child}"), order);
			}
		}
		if layer.spec("/").is_some() {
			order.push("/".to_owned());
		}
		for child in layer.prim_children("/") {
			visit(layer, &format!("/{child}"), &mut order);
		}
		let mut orphans: Vec<String> = layer
			.specs
			.keys()
			.filter(|p| !order.contains(p))
			.cloned()
			.collect();
		orphans.sort();
		order.extend(orphans);

		for path in order {
			let Some(spec) = layer.spec(&path) else {
				continue;
			};
			let path_idx = self.path(&path);
			let mut keys: Vec<&String> = spec.fields.keys().collect();
			keys.sort();
			let mut field_ids = Vec::with_capacity(keys.len());
			for key in keys {
				let value = spec.fields.get(key).expect("key from fields");
				let Ok(rep) = self.pack_value(key, value) else {
					continue;
				};
				let tok = self.token(key);
				field_ids.push(self.field(tok, rep));
			}
			// pxr writes a `subLayerOffsets` vector alongside `subLayers` —
			// one identity offset per sublayer — and its own metadata writer
			// indexes into it unconditionally.
			if spec.spec_type == UsdSpecType::PseudoRoot && !spec.fields.contains_key("subLayerOffsets") {
				let n = spec
					.field("subLayers")
					.and_then(UsdValue::as_string_list)
					.map_or(0, |v| v.len());
				if n > 0 {
					let mut elems = Vec::with_capacity(n * 16);
					for _ in 0..n {
						elems.extend_from_slice(&0.0_f64.to_le_bytes());
						elems.extend_from_slice(&1.0_f64.to_le_bytes());
					}
					let rep = self.push_vector(49, &elems);
					let tok = self.token("subLayerOffsets");
					field_ids.push(self.field(tok, rep));
				}
			}
			// pxr synthesizes `variantSetChildren` (vector<TfToken>) on prims
			// that own variant sets — emit it for parity.
			if matches!(spec.spec_type, UsdSpecType::Prim | UsdSpecType::Variant)
				&& !spec.fields.contains_key("variantSetChildren")
			{
				let prefix = format!("{path}/{{");
				let mut sets: Vec<&String> = layer
					.specs
					.keys()
					.filter(|p| p.starts_with(&prefix) && p.ends_with("=}"))
					.collect();
				sets.sort();
				if !sets.is_empty() {
					let names: Vec<String> = sets
						.iter()
						.map(|p| p[prefix.len()..p.len() - 2].to_owned())
						.collect();
					let indices: Vec<u32> = names.iter().map(|s| self.token(s)).collect();
					let elems: Vec<u8> = indices.iter().flat_map(|e| e.to_le_bytes()).collect();
					let rep = self.push_vector(41, &elems);
					let tok = self.token("variantSetChildren");
					field_ids.push(self.field(tok, rep));
				}
			}
			let fs_idx = self.fieldset(&field_ids);
			self
				.specs
				.push((path_idx, fs_idx, spec_type_u32(spec.spec_type)));
		}
	}

	// ── Value packing ─────────────────────────────────────────────────────

	fn pack_value(&mut self, field_name: &str, v: &UsdValue) -> Result<u64> {
		// Enum-typed spec fields are stored as Token values in the model but
		// pack to their crate enumerants.
		if field_name == "specifier" {
			return Ok(match v.as_str() {
				Some("def") => inline_rep(42, 0),
				Some("over") => inline_rep(42, 1),
				Some("class") => inline_rep(42, 2),
				_ => return Err(err("USDC invalid specifier value")),
			});
		}
		if field_name == "variability" {
			return Ok(match v.as_str() {
				Some("varying") => inline_rep(44, 0),
				Some("uniform") => inline_rep(44, 1),
				_ => return Err(err("USDC invalid variability value")),
			});
		}
		Ok(match v {
			UsdValue::None => inline_rep(51, 0),
			UsdValue::Other => return Err(err("USDC cannot write opaque field values")),
			UsdValue::Bool(b) => inline_rep(1, *b as u64),
			UsdValue::Int(n) => inline_rep(3, (*n as u32) as u64),
			UsdValue::UInt(n) => inline_rep(4, *n as u64),
			UsdValue::Int64(n) => {
				if let Ok(v) = i32::try_from(*n) {
					inline_rep(5, (v as u32) as u64)
				} else {
					self.align_data(8);
					self.push(&n.to_le_bytes())
				}
			}
			UsdValue::Float(n) => inline_rep(8, n.to_bits() as u64),
			UsdValue::Double(n) => {
				let as_f32 = *n as f32;
				if f64::from(as_f32) == *n {
					inline_rep(9, as_f32.to_bits() as u64)
				} else {
					self.align_data(8);
					let off = self.tell();
					self.data.extend_from_slice(&n.to_le_bytes());
					out_rep(9, off)
				}
			}
			UsdValue::String(s) => {
				if field_name == "variantSetNames" {
					// pxr types this field as SdfStringListOp — a scalar
					// `variantSets = "lod"` coerces to a single-item op.
					self.pack_list_op(
						&UsdListOp {
							explicit_items: vec![UsdValue::String(s.clone())],
							..UsdListOp::default()
						},
						33,
					)?
				} else {
					inline_rep(10, self.string(s) as u64)
				}
			}
			UsdValue::Token(t) => {
				if field_name == "variantSetNames" {
					self.pack_list_op(
						&UsdListOp {
							explicit_items: vec![UsdValue::Token(t.clone())],
							..UsdListOp::default()
						},
						33,
					)?
				} else {
					inline_rep(11, self.token(t) as u64)
				}
			}
			UsdValue::AssetPath(p) => inline_rep(12, self.token(p) as u64),
			UsdValue::Vec2f(v) => self.push_bytes(20, &flat_f32(v)),
			UsdValue::Vec3f(v) => self.push_bytes(24, &flat_f32(v)),
			UsdValue::Vec4f(v) => self.push_bytes(28, &flat_f32(v)),
			UsdValue::Vec2d(v) => self.push_bytes(19, &flat_f64(v)),
			UsdValue::Vec3d(v) => self.push_bytes(23, &flat_f64(v)),
			UsdValue::Vec4d(v) => self.push_bytes(27, &flat_f64(v)),
			UsdValue::Quatf([x, y, z, w]) => {
				// OA [x,y,z,w] → USD GfQuatf (real, i, j, k).
				self.push_bytes(17, &flat_f32(&[*w, *x, *y, *z]))
			}
			UsdValue::Matrix4d(m) => {
				let mut buf = Vec::with_capacity(128);
				for row in m {
					for c in row {
						buf.extend_from_slice(&c.to_le_bytes());
					}
				}
				self.push_bytes(15, &buf)
			}
			UsdValue::IntArray(v) => {
				let elems: Vec<u8> = v.iter().flat_map(|e| e.to_le_bytes()).collect();
				self.push_array(3, &elems)
			}
			UsdValue::FloatArray(v) => {
				let elems: Vec<u8> = v.iter().flat_map(|e| e.to_le_bytes()).collect();
				self.push_array(8, &elems)
			}
			UsdValue::DoubleArray(v) => {
				let elems: Vec<u8> = v.iter().flat_map(|e| e.to_le_bytes()).collect();
				self.push_array(9, &elems)
			}
			UsdValue::TokenArray(v) => self.pack_tokenish(field_name, v)?,
			UsdValue::StringArray(v) => self.pack_stringish(field_name, v)?,
			UsdValue::AssetPathArray(v) => {
				// `subLayers` is a vector<string> field; `asset[]` attributes
				// store SdfAssetPath vectors (string-index elements).
				let indices: Vec<u32> = v.iter().map(|s| self.string(s)).collect();
				let elems: Vec<u8> = indices.iter().flat_map(|e| e.to_le_bytes()).collect();
				if field_name == "subLayers" {
					self.push_vector(50, &elems)
				} else {
					self.push_array(12, &elems)
				}
			}
			UsdValue::Vec2fArray(v) => {
				let elems: Vec<u8> = v.iter().flat_map(flat_f32).collect();
				self.push_array(20, &elems)
			}
			UsdValue::Vec3fArray(v) => {
				let elems: Vec<u8> = v.iter().flat_map(flat_f32).collect();
				self.push_array(24, &elems)
			}
			UsdValue::QuatfArray(v) => {
				let mut elems = Vec::with_capacity(v.len() * 16);
				for [x, y, z, w] in v {
					for c in [*w, *x, *y, *z] {
						elems.extend_from_slice(&c.to_le_bytes());
					}
				}
				self.push_array(17, &elems)
			}
			UsdValue::Matrix4dArray(v) => {
				let mut elems = Vec::with_capacity(v.len() * 128);
				for m in v {
					for row in m {
						for c in row {
							elems.extend_from_slice(&c.to_le_bytes());
						}
					}
				}
				self.push_array(15, &elems)
			}
			UsdValue::PathList(paths) => {
				if matches!(field_name, "targetPaths" | "connectionPaths") {
					let op = UsdListOp {
						explicit_items: paths.iter().map(|p| UsdValue::Path(p.clone())).collect(),
						..UsdListOp::default()
					};
					self.pack_list_op(&op, 34)?
				} else {
					let indices: Vec<u32> = paths.iter().map(|p| self.path(p)).collect();
					let elems: Vec<u8> = indices.iter().flat_map(|e| e.to_le_bytes()).collect();
					self.push_vector(40, &elems)
				}
			}
			UsdValue::Path(_) => {
				return Err(err("USDC bare SdfPath values are unsupported"));
			}
			UsdValue::ReferenceArray(refs) => self.pack_arc_list(field_name, refs)?,
			UsdValue::Reference(r) => self.pack_arc_list(field_name, std::slice::from_ref(r))?,
			UsdValue::ListOp(op) => {
				let type_id = list_op_type_id(field_name, op);
				self.pack_list_op(op, type_id)?
			}
			UsdValue::Dictionary(entries) => {
				if field_name == "variantSelection" {
					self.pack_varsel_map(entries)?
				} else {
					self.pack_dictionary(entries)?
				}
			}
			UsdValue::TimeSamples(samples) => self.pack_time_samples(samples)?,
		})
	}

	fn push(&mut self, bytes: &[u8]) -> u64 {
		let off = self.tell();
		self.data.extend_from_slice(bytes);
		off
	}

	/// Out-of-line scalar payload → rep.
	fn push_bytes(&mut self, type_id: u8, bytes: &[u8]) -> u64 {
		self.align_data(8);
		out_rep(type_id, self.push(bytes))
	}

	/// `u64 count + element bytes` with array flag → rep.
	fn push_array(&mut self, type_id: u8, elems: &[u8]) -> u64 {
		self.align_data(8);
		let off = self.tell();
		self
			.data
			.extend_from_slice(&(elems.len() as u64 / elem_size(type_id)).to_le_bytes());
		self.data.extend_from_slice(elems);
		array_rep(type_id, off)
	}

	/// Same contiguous layout as arrays but without the array flag — the
	/// `vector<T>` non-array types (PathVector, TokenVector, …).
	fn push_vector(&mut self, type_id: u8, elems: &[u8]) -> u64 {
		self.align_data(8);
		let off = self.tell();
		self
			.data
			.extend_from_slice(&(elems.len() as u64 / elem_size(type_id)).to_le_bytes());
		self.data.extend_from_slice(elems);
		out_rep(type_id, off)
	}

	fn pack_tokenish(&mut self, field_name: &str, v: &[String]) -> Result<u64> {
		// Children keys and order fields are `vector<TfToken>` (41);
		// `variantSetNames` is a SdfStringListOp (33); everything else is a
		// VtArray<TfToken> attribute value (array type 11).
		if field_name == "variantSetNames" {
			let op = UsdListOp {
				explicit_items: v.iter().map(|t| UsdValue::String(t.clone())).collect(),
				..UsdListOp::default()
			};
			return self.pack_list_op(&op, 33);
		}
		let indices: Vec<u32> = v.iter().map(|t| self.token(t)).collect();
		let elems: Vec<u8> = indices.iter().flat_map(|e| e.to_le_bytes()).collect();
		Ok(if is_token_vector_field(field_name) {
			self.push_vector(41, &elems)
		} else {
			self.push_array(11, &elems)
		})
	}

	fn pack_stringish(&mut self, field_name: &str, v: &[String]) -> Result<u64> {
		if matches!(field_name, "variantSetNames" | "clipSets") {
			let op = UsdListOp {
				explicit_items: v.iter().map(|s| UsdValue::String(s.clone())).collect(),
				..UsdListOp::default()
			};
			return self.pack_list_op(&op, 33);
		}
		let indices: Vec<u32> = v.iter().map(|s| self.string(s)).collect();
		let elems: Vec<u8> = indices.iter().flat_map(|e| e.to_le_bytes()).collect();
		Ok(if field_name == "subLayers" {
			self.push_vector(50, &elems)
		} else {
			self.push_array(10, &elems)
		})
	}

	/// Reference/payload list-op (`references`, `payload`, or an authored
	/// `ListOp` of arcs).
	fn pack_arc_list(&mut self, field_name: &str, refs: &[UsdReference]) -> Result<u64> {
		let is_payload = field_name == "payload";
		let op = UsdListOp {
			explicit_items: refs
				.iter()
				.map(|r| UsdValue::Reference(r.clone()))
				.collect(),
			..UsdListOp::default()
		};
		self.pack_list_op(&op, if is_payload { 55 } else { 35 })
	}

	/// `u8 header | per-slot (u64 count + elems)` in wire order:
	/// explicit, added, prepended, appended, deleted, ordered.
	fn pack_list_op(&mut self, op: &UsdListOp, type_id: u8) -> Result<u64> {
		let mut header = 0_u8;
		let slots: [(u8, &Vec<UsdValue>); 6] = [
			(0x02, &op.explicit_items),
			(0x04, &op.added_items),
			(0x20, &op.prepended_items),
			(0x40, &op.appended_items),
			(0x08, &op.deleted_items),
			(0x10, &op.ordered_items),
		];
		for (flag, items) in &slots {
			if !items.is_empty() {
				header |= flag;
			}
		}
		if !op.explicit_items.is_empty() {
			header |= 0x01; // IsExplicitBit
		}
		self.align_data(8);
		let off = self.tell();
		self.data.push(header);
		for (flag, items) in slots {
			if header & flag == 0 {
				continue;
			}
			// Path list-ops (34): one path index per target — expand any
			// `PathList` items the text parser grouped into a single element.
			let flat: Vec<UsdValue> = if type_id == 34 {
				items
					.iter()
					.flat_map(|item| {
						item
							.as_path_list()
							.unwrap_or_default()
							.into_iter()
							.map(UsdValue::Path)
							.collect::<Vec<_>>()
					})
					.collect()
			} else {
				items.clone()
			};
			self
				.data
				.extend_from_slice(&(flat.len() as u64).to_le_bytes());
			for item in &flat {
				self.pack_list_op_item(type_id, item)?;
			}
		}
		Ok(out_rep(type_id, off))
	}

	/// One list-op element, encoded per the op's element type.
	fn pack_list_op_item(&mut self, type_id: u8, item: &UsdValue) -> Result<()> {
		match (type_id, item) {
			(35 | 55, UsdValue::Reference(r)) => self.pack_arc(type_id == 55, r),
			(36, UsdValue::Int(n)) => {
				self.data.extend_from_slice(&n.to_le_bytes());
				Ok(())
			}
			(33, UsdValue::String(s) | UsdValue::Token(s) | UsdValue::AssetPath(s)) => {
				let idx = self.string(s);
				self.data.extend_from_slice(&idx.to_le_bytes());
				Ok(())
			}
			(34, UsdValue::Path(p)) => {
				let idx = self.path(p);
				self.data.extend_from_slice(&idx.to_le_bytes());
				Ok(())
			}
			(34, UsdValue::PathList(p)) => {
				let idx = self.path(p.first().map(String::as_str).unwrap_or("/"));
				self.data.extend_from_slice(&idx.to_le_bytes());
				Ok(())
			}
			(_, UsdValue::Token(t) | UsdValue::String(t) | UsdValue::AssetPath(t)) => {
				let idx = self.token(t);
				self.data.extend_from_slice(&idx.to_le_bytes());
				Ok(())
			}
			(_, UsdValue::Int(n)) => {
				self.data.extend_from_slice(&n.to_le_bytes());
				Ok(())
			}
			_ => Err(err("USDC ListOp element type cannot be encoded")),
		}
	}

	/// `SdfPayload` (no customData) or `SdfReference` (layerOffset + the
	/// deferred-layout VtValue customData, here always an empty dictionary).
	fn pack_arc(&mut self, is_payload: bool, r: &UsdReference) -> Result<()> {
		let sidx = self.string(&r.asset_path);
		let pidx = self.path(&r.prim_path);
		self.data.extend_from_slice(&sidx.to_le_bytes());
		self.data.extend_from_slice(&pidx.to_le_bytes());
		self.data.extend_from_slice(&0.0_f64.to_le_bytes()); // layer offset
		self.data.extend_from_slice(&1.0_f64.to_le_bytes()); // layer scale
		if is_payload {
			return Ok(());
		}
		// customData is a raw VtDictionary (not a deferred VtValue):
		// u64 count + pairs — empty here.
		self.data.extend_from_slice(&0_u64.to_le_bytes());
		Ok(())
	}

	/// `u64 count + (u32 stringIdx + VtValue)*`; VtValue is `i64 rel→rep + rep`.
	fn pack_dictionary(&mut self, entries: &[(String, UsdValue)]) -> Result<u64> {
		self.align_data(8);
		let off = self.tell();
		self
			.data
			.extend_from_slice(&(entries.len() as u64).to_le_bytes());
		for (k, val) in entries {
			let kidx = self.string(k);
			self.data.extend_from_slice(&kidx.to_le_bytes());
			let slot = self.tell();
			self.data.extend_from_slice(&0_i64.to_le_bytes());
			let rep = self.pack_value(k, val)?;
			let rep_pos = self.tell();
			self.data.extend_from_slice(&rep.to_le_bytes());
			self.patch_i64(slot, (rep_pos as i64) - (slot as i64));
		}
		Ok(out_rep(31, off))
	}

	/// `map<string,string>`: `u64 count + (u32 keyIdx + u32 valIdx)*`.
	fn pack_varsel_map(&mut self, entries: &[(String, UsdValue)]) -> Result<u64> {
		self.align_data(8);
		let off = self.tell();
		self
			.data
			.extend_from_slice(&(entries.len() as u64).to_le_bytes());
		for (k, val) in entries {
			let kidx = self.string(k);
			self.data.extend_from_slice(&kidx.to_le_bytes());
			let vidx = match val {
				UsdValue::Token(t) | UsdValue::String(t) => self.string(t),
				_ => return Err(err("USDC variant selection value is not a string")),
			};
			self.data.extend_from_slice(&vidx.to_le_bytes());
		}
		Ok(out_rep(45, off))
	}

	/// Deferred block: `i64 → timesRep | timesRep | i64 → vals | u64 n + reps`.
	fn pack_time_samples(&mut self, samples: &[(f64, UsdValue)]) -> Result<u64> {
		self.align_data(8);
		let slot = self.tell();
		self.data.extend_from_slice(&0_i64.to_le_bytes());
		// Times array (DoubleVector payload): u64 count + f64s.
		let times_off = self.tell();
		self
			.data
			.extend_from_slice(&(samples.len() as u64).to_le_bytes());
		for (t, _) in samples {
			self.data.extend_from_slice(&t.to_le_bytes());
		}
		let times_rep_pos = self.tell();
		self
			.data
			.extend_from_slice(&out_rep(48, times_off).to_le_bytes());
		let slot2 = self.tell();
		self.data.extend_from_slice(&0_i64.to_le_bytes());
		// Pack each sample value (out-of-line payloads stream here).
		let mut reps = Vec::with_capacity(samples.len());
		for (_, v) in samples {
			reps.push(self.pack_value("timeSamples", v)?);
		}
		let vals_pos = self.tell();
		self
			.data
			.extend_from_slice(&(reps.len() as u64).to_le_bytes());
		for rep in reps {
			self.data.extend_from_slice(&rep.to_le_bytes());
		}
		self.patch_i64(slot, (times_rep_pos as i64) - (slot as i64));
		self.patch_i64(slot2, (vals_pos as i64) - (slot2 as i64));
		Ok(out_rep(46, slot))
	}

	// ── Sections + file layout ────────────────────────────────────────────

	/// Build the compressed path tree and emit the three element columns.
	/// Returns (num_paths, (path_indices, elem_tokens, jumps)).
	fn build_path_tree(&self) -> (usize, PathTreeColumns) {
		#[derive(Default)]
		struct Node {
			prim_children: std::collections::BTreeMap<String, Node>,
			prop_children: std::collections::BTreeMap<String, Node>,
		}
		let mut root = Node::default();
		for path in &self.paths {
			if path == "/" {
				continue;
			}
			let mut node = &mut root;
			for seg in path.trim_start_matches('/').split('/') {
				if seg.is_empty() {
					continue;
				}
				if let Some((prim, prop)) = seg.split_once('.') {
					node = node.prim_children.entry(prim.to_owned()).or_default();
					node = node.prop_children.entry(prop.to_owned()).or_default();
				} else {
					node = node.prim_children.entry(seg.to_owned()).or_default();
				}
			}
		}
		let mut out: (Vec<i32>, Vec<i32>, Vec<i32>) = (Vec::new(), Vec::new(), Vec::new());
		// Element 0: the root path "" token.
		out.0.push(self.path_index["/"] as i32);
		out.1.push(self.token_index[""] as i32);
		out.2.push(0); // jump patched after children serialize

		fn serialize(
			node: &Node,
			parent_path: &str,
			out: &mut (Vec<i32>, Vec<i32>, Vec<i32>),
			token_index: &HashMap<String, u32>,
			path_index: &HashMap<String, u32>,
		) {
			let mut group: Vec<(&String, bool, &Node)> = node
				.prim_children
				.iter()
				.map(|(k, n)| (k, false, n))
				.collect();
			group.extend(node.prop_children.iter().map(|(k, n)| (k, true, n)));
			let count = group.len();
			for (i, (name, is_prop, child)) in group.into_iter().enumerate() {
				let idx = out.0.len();
				let full = if parent_path == "/" {
					if is_prop {
						format!("/.{name}")
					} else {
						format!("/{name}")
					}
				} else if is_prop {
					format!("{parent_path}.{name}")
				} else {
					format!("{parent_path}/{name}")
				};
				let mut tok = *token_index
					.get(name.as_str())
					.unwrap_or_else(|| panic!("unregistered token {name}")) as i32;
				if is_prop {
					tok = -tok;
				}
				out.0.push(
					*path_index
						.get(full.as_str())
						.unwrap_or_else(|| panic!("unregistered path {full}")) as i32,
				);
				out.1.push(tok);
				out.2.push(0); // jump placeholder
				let has_child = !child.prim_children.is_empty() || !child.prop_children.is_empty();
				serialize(child, &full, out, token_index, path_index);
				let has_sib = i + 1 < count;
				out.2[idx] = match (has_child, has_sib) {
					(true, true) => (out.0.len() - idx) as i32,
					(true, false) => -1,
					(false, true) => 0,
					(false, false) => -2,
				};
			}
		}
		serialize(&root, "/", &mut out, &self.token_index, &self.path_index);
		// Root: children serialized starting at idx+1; no siblings.
		out.2[0] = if out.0.len() > 1 { -1 } else { -2 };
		(self.paths.len(), out)
	}

	fn finish(self) -> Result<Vec<u8>> {
		let mut out = Vec::new();
		out.extend_from_slice(b"PXR-USDC");
		out.extend_from_slice(&[0, 8, 0, 0, 0, 0, 0, 0]); // version 0.8.0
		out.extend_from_slice(&[0u8; 8]); // toc offset (patched)
		out.extend_from_slice(&[0u8; 64]); // reserved
		out.extend_from_slice(&self.data);

		let mut toc: Vec<([u8; 16], u64, u64)> = Vec::new();
		let mut section = |out: &mut Vec<u8>, name: &[u8; 16], body: &[u8]| {
			toc.push((*name, out.len() as u64, body.len() as u64));
			out.extend_from_slice(body);
		};

		// TOKENS: u64 count | u64 uncompLen | u64 compLen | lz4(nul-joined).
		let token_bytes: Vec<u8> = {
			let mut b = Vec::new();
			for t in &self.tokens {
				b.extend_from_slice(t.as_bytes());
				b.push(0);
			}
			b
		};
		let comp = tf_compress(&token_bytes);
		let mut body = Vec::new();
		body.extend_from_slice(&(self.tokens.len() as u64).to_le_bytes());
		body.extend_from_slice(&(token_bytes.len() as u64).to_le_bytes());
		body.extend_from_slice(&(comp.len() as u64).to_le_bytes());
		body.extend_from_slice(&comp);
		section(&mut out, b"TOKENS\0\0\0\0\0\0\0\0\0\0", &body);

		// STRINGS: u64 count + u32 token indices.
		let mut body = Vec::new();
		body.extend_from_slice(&(self.strings.len() as u64).to_le_bytes());
		for idx in &self.strings {
			body.extend_from_slice(&idx.to_le_bytes());
		}
		section(&mut out, b"STRINGS\0\0\0\0\0\0\0\0\0", &body);

		// FIELDS: u64 count + ints32(tokenIdx) + lz4(u64 reps).
		let mut body = Vec::new();
		body.extend_from_slice(&(self.fields.len() as u64).to_le_bytes());
		let c = encode_ints_32(&self.fields.iter().map(|f| f.0 as i32).collect::<Vec<_>>());
		body.extend_from_slice(&(c.len() as u64).to_le_bytes());
		body.extend_from_slice(&c);
		let reps: Vec<u8> = self.fields.iter().flat_map(|f| f.1.to_le_bytes()).collect();
		let c = tf_compress(&reps);
		body.extend_from_slice(&(c.len() as u64).to_le_bytes());
		body.extend_from_slice(&c);
		section(&mut out, b"FIELDS\0\0\0\0\0\0\0\0\0\0", &body);

		// FIELDSETS: u64 total + ints32.
		let mut body = Vec::new();
		body.extend_from_slice(&(self.fieldsets.len() as u64).to_le_bytes());
		let c = encode_ints_32(&self.fieldsets.iter().map(|v| *v as i32).collect::<Vec<_>>());
		body.extend_from_slice(&(c.len() as u64).to_le_bytes());
		body.extend_from_slice(&c);
		section(&mut out, b"FIELDSETS\0\0\0\0\0\0\0", &body);

		// PATHS: u64 numPaths | u64 numEncoded | three ints32 columns.
		let (num_paths, cols) = self.build_path_tree();
		let mut body = Vec::new();
		body.extend_from_slice(&(num_paths as u64).to_le_bytes());
		body.extend_from_slice(&(cols.0.len() as u64).to_le_bytes());
		for col in [&cols.0, &cols.1, &cols.2] {
			let c = encode_ints_32(col);
			body.extend_from_slice(&(c.len() as u64).to_le_bytes());
			body.extend_from_slice(&c);
		}
		section(&mut out, b"PATHS\0\0\0\0\0\0\0\0\0\0\0", &body);

		// SPECS: u64 count + three ints32 columns.
		let mut body = Vec::new();
		body.extend_from_slice(&(self.specs.len() as u64).to_le_bytes());
		for i in 0..3 {
			let col: Vec<i32> = self
				.specs
				.iter()
				.map(|s| match i {
					0 => s.0 as i32,
					1 => s.1 as i32,
					_ => s.2 as i32,
				})
				.collect();
			let c = encode_ints_32(&col);
			body.extend_from_slice(&(c.len() as u64).to_le_bytes());
			body.extend_from_slice(&c);
		}
		section(&mut out, b"SPECS\0\0\0\0\0\0\0\0\0\0\0", &body);

		// TOC; patch bootstrap's tocOffset.
		let toc_off = out.len() as u64;
		out.extend_from_slice(&(toc.len() as u64).to_le_bytes());
		for (name, start, size) in &toc {
			out.extend_from_slice(name);
			out.extend_from_slice(&start.to_le_bytes());
			out.extend_from_slice(&size.to_le_bytes());
		}
		out[16..24].copy_from_slice(&toc_off.to_le_bytes());
		Ok(out)
	}
}

/// `type<<48 | payload` rep for an out-of-line value.
fn out_rep(type_id: u8, payload: u64) -> u64 {
	((type_id as u64) << 48) | (payload & ((1 << 48) - 1))
}

/// `type<<48 | 1<<62 | payload` rep for an inline value.
fn inline_rep(type_id: u8, payload: u64) -> u64 {
	out_rep(type_id, payload) | (1 << 62)
}

/// `type<<48 | 1<<63 | payload` rep for an array value.
fn array_rep(type_id: u8, payload: u64) -> u64 {
	out_rep(type_id, payload) | (1 << 63)
}

/// Element byte size for the counted-array types we emit.
fn elem_size(type_id: u8) -> u64 {
	match type_id {
		9 | 20 | 48 => 8,
		15 => 128,
		16 | 27 => 32,
		17 | 28 | 49 => 16,
		19 => 16,
		23 => 24,
		24 => 12,
		_ => 4,
	}
}

/// pxr children-key and order fields that store `vector<TfToken>` (41).
fn is_token_vector_field(field_name: &str) -> bool {
	matches!(
		field_name,
		"primChildren"
			| "properties"
			| "variantSetChildren"
			| "variantChildren"
			| "targetChildren"
			| "mapperChildren"
			| "mapperArgChildren"
			| "expressionChildren"
			| "connectionChildren"
			| "primOrder"
			| "propertyOrder"
	)
}

/// Pick the list-op wire type for a `UsdValue::ListOp` by element kind.
fn list_op_type_id(field_name: &str, op: &UsdListOp) -> u8 {
	if field_name == "payload" {
		return 55;
	}
	for items in [
		&op.explicit_items,
		&op.added_items,
		&op.prepended_items,
		&op.appended_items,
		&op.deleted_items,
		&op.ordered_items,
	] {
		if let Some(item) = items.first() {
			return match item {
				UsdValue::Reference(_) => 35,
				UsdValue::Path(_) | UsdValue::PathList(_) => 34,
				UsdValue::Int(_) => 36,
				UsdValue::String(_) => 33,
				_ => 32,
			};
		}
	}
	32
}

/// `(path_indices, elem_tokens, jumps)` columns for the PATHS section.
type PathTreeColumns = (Vec<i32>, Vec<i32>, Vec<i32>);

fn spec_type_u32(t: UsdSpecType) -> u32 {
	match t {
		UsdSpecType::Attribute => 1,
		UsdSpecType::Connection => 2,
		UsdSpecType::Expression => 3,
		UsdSpecType::Mapper => 4,
		UsdSpecType::MapperArg => 5,
		UsdSpecType::Prim => 6,
		UsdSpecType::PseudoRoot => 7,
		UsdSpecType::Relationship => 8,
		UsdSpecType::RelationshipTarget => 9,
		UsdSpecType::Variant => 10,
		UsdSpecType::VariantSet => 11,
		UsdSpecType::Unknown => 0,
	}
}

fn flat_f32<const N: usize>(v: &[f32; N]) -> Vec<u8> {
	v.iter().flat_map(|c| c.to_le_bytes()).collect()
}

fn flat_f64<const N: usize>(v: &[f64; N]) -> Vec<u8> {
	v.iter().flat_map(|c| c.to_le_bytes()).collect()
}

/// Crate integer coding: `common i32 | ceil(n/4) 2-bit codes | delta data`,
/// wrapped in a TfFastCompression LZ4 frame. Emits every value as a literal
/// i32 delta (code 3) — simple and universally decodable.
fn encode_ints_32(vals: &[i32]) -> Vec<u8> {
	let code_bytes = vals.len().div_ceil(4);
	let mut raw = Vec::with_capacity(4 + code_bytes + vals.len() * 4);
	raw.extend_from_slice(&0_i32.to_le_bytes()); // common
	raw.extend(std::iter::repeat_n(0xFF, code_bytes)); // every slot = code 3 (i32 literal delta)
	let mut prev = 0_i32;
	for &v in vals {
		raw.extend_from_slice(&v.wrapping_sub(prev).to_le_bytes());
		prev = v;
	}
	tf_compress(&raw)
}

/// `TfFastCompression` output: a leading chunk-count byte; `0` means the rest
/// of the stream is a single LZ4 block. Emits one literal-only LZ4 sequence —
/// a legal LZ4 frame with no matches.
fn tf_compress(data: &[u8]) -> Vec<u8> {
	let mut out = vec![0u8];
	let mut lit_len = data.len();
	if lit_len < 15 {
		out.push((lit_len as u8) << 4);
	} else {
		out.push(0xF0);
		lit_len -= 15;
		while lit_len >= 255 {
			out.push(255);
			lit_len -= 255;
		}
		out.push(lit_len as u8);
	}
	out.extend_from_slice(data);
	out
}

fn err(msg: &str) -> Error {
	Error::invalid_argument(format!("USD: {msg}"))
}
