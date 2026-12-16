//! Pure-Rust OpenUSD Crate (`PXR-USDC` v0.4–v0.10) binary layer reader.

use std::collections::HashMap;

use crate::{Error, Result};

use super::model::{UsdLayer, UsdSpec, UsdSpecType, UsdValue, f16_to_f32};

const USDC_MAGIC: &[u8; 8] = b"PXR-USDC";
const MAX_DECOMPRESSED_BYTES: usize = 256 * 1024 * 1024;
const MAX_ARRAY_ELEMENTS: usize = 16_000_000;

/// Decode a `PXR-USDC` binary buffer into a [`UsdLayer`].
pub(super) fn parse_usdc(bytes: &[u8]) -> Result<UsdLayer> {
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
			42..=44 => UsdValue::UInt(low32),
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

fn err(msg: &str) -> Error {
	Error::invalid_argument(format!("USD: {msg}"))
}
