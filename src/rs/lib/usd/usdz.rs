//! Pure-Rust USDZ package (uncompressed 64-byte-aligned ZIP) reader and
//! writer.

use std::collections::HashMap;

use crate::{Error, Result};

const ZIP_LOCAL_HEADER_SIG: u32 = 0x0403_4b50;
const ZIP_CENTRAL_HEADER_SIG: u32 = 0x0201_4b50;
const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP_METHOD_STORE: u16 = 0;
/// APPNOTE 4.6.11 alignment extra-field record ID (matching the `zip` crate
/// and Pixar `usdzip`): body is the required alignment as `u16` followed by
/// zero padding.
const ZIP_ALIGN_EXTRA_ID: u16 = 0xa11e;
const USDZ_ENTRY_ALIGNMENT: u64 = 64;

/// Indexed zero-copy view over a USDZ archive's entries.
pub struct UsdzPackage<'a> {
	bytes: &'a [u8],
	/// Entry name (normalized forward-slash, no leading `./`) -> `(data_start, data_len)`.
	entries: HashMap<String, (usize, usize)>,
	/// First USD layer entry in archive order (root layer per Apple/Pixar USDZ spec).
	root_entry: String,
}

impl<'a> UsdzPackage<'a> {
	pub fn parse(bytes: &'a [u8]) -> Result<Self> {
		if bytes.len() < 22 {
			return Err(usd_err("USDZ archive is too small"));
		}
		// Scan backwards for End of Central Directory (max comment length = 65535).
		let min_eocd = bytes.len().saturating_sub(22 + 65535);
		let mut eocd_pos = None;
		let mut pos = bytes.len() - 22;
		loop {
			if read_u32(bytes, pos)? == ZIP_EOCD_SIG {
				let comment_len = usize::from(read_u16(bytes, pos + 20)?);
				if pos + 22 + comment_len == bytes.len() {
					eocd_pos = Some(pos);
					break;
				}
			}
			if pos == min_eocd {
				break;
			}
			pos -= 1;
		}
		let eocd = eocd_pos.ok_or_else(|| usd_err("USDZ missing ZIP End of Central Directory"))?;
		let total_entries = usize::from(read_u16(bytes, eocd + 10)?);
		let cd_size = read_u32(bytes, eocd + 12)? as usize;
		let cd_offset = read_u32(bytes, eocd + 16)? as usize;
		let cd_end = cd_offset
			.checked_add(cd_size)
			.filter(|&end| end <= bytes.len())
			.ok_or_else(|| usd_err("USDZ central directory exceeds archive bounds"))?;

		let mut entries = HashMap::with_capacity(total_entries);
		let mut root_entry = None;
		let mut cursor = cd_offset;
		for _ in 0..total_entries {
			if cursor + 46 > cd_end || read_u32(bytes, cursor)? != ZIP_CENTRAL_HEADER_SIG {
				return Err(usd_err("USDZ malformed central directory entry"));
			}
			let method = read_u16(bytes, cursor + 10)?;
			let comp_size = read_u32(bytes, cursor + 20)? as usize;
			let uncomp_size = read_u32(bytes, cursor + 24)? as usize;
			let name_len = usize::from(read_u16(bytes, cursor + 28)?);
			let extra_len = usize::from(read_u16(bytes, cursor + 30)?);
			let comment_len = usize::from(read_u16(bytes, cursor + 32)?);
			let local_offset = read_u32(bytes, cursor + 42)? as usize;

			let name_end = cursor + 46 + name_len;
			if name_end + extra_len + comment_len > cd_end {
				return Err(usd_err("USDZ central directory entry exceeds bounds"));
			}
			let raw_name = std::str::from_utf8(&bytes[cursor + 46..name_end])
				.map_err(|_| usd_err("USDZ entry name is not valid UTF-8"))?;
			cursor = name_end + extra_len + comment_len;

			if raw_name.ends_with('/') {
				continue;
			}
			if method != ZIP_METHOD_STORE || comp_size != uncomp_size {
				return Err(usd_err(&format!(
					"USDZ entry '{raw_name}' uses unsupported ZIP compression method {method} (USDZ requires uncompressed entries)"
				)));
			}
			// Verify local file header to find exact payload offset.
			if local_offset + 30 > bytes.len() || read_u32(bytes, local_offset)? != ZIP_LOCAL_HEADER_SIG {
				return Err(usd_err("USDZ malformed local file header"));
			}
			let lh_name_len = usize::from(read_u16(bytes, local_offset + 26)?);
			let lh_extra_len = usize::from(read_u16(bytes, local_offset + 28)?);
			let data_start = local_offset
				.checked_add(30)
				.and_then(|v| v.checked_add(lh_name_len))
				.and_then(|v| v.checked_add(lh_extra_len))
				.ok_or_else(|| usd_err("USDZ local header offset overflow"))?;
			let data_end = data_start
				.checked_add(uncomp_size)
				.filter(|&end| end <= bytes.len())
				.ok_or_else(|| usd_err("USDZ entry payload exceeds archive bounds"))?;

			let norm = normalize_entry_path(raw_name);
			if root_entry.is_none() && is_usd_layer_name(&norm) {
				root_entry = Some(norm.clone());
			}
			entries.insert(norm, (data_start, data_end - data_start));
		}

		let root_entry =
			root_entry.ok_or_else(|| usd_err("USDZ archive contains no .usd/.usdc/.usda root layer"))?;
		Ok(Self {
			bytes,
			entries,
			root_entry,
		})
	}

	pub fn root_bytes(&self) -> &'a [u8] {
		let &(start, len) = &self.entries[&self.root_entry];
		&self.bytes[start..start + len]
	}

	pub fn root_dir(&self) -> &str {
		self.root_entry.rsplit_once('/').map_or("", |(dir, _)| dir)
	}

	pub fn get(&self, asset_path: &str) -> Option<&'a [u8]> {
		let norm = normalize_entry_path(asset_path);
		if let Some(&(start, len)) = self.entries.get(&norm) {
			return Some(&self.bytes[start..start + len]);
		}
		let dir = self.root_dir();
		if !dir.is_empty() {
			let joined = normalize_entry_path(&format!("{dir}/{norm}"));
			if let Some(&(start, len)) = self.entries.get(&joined) {
				return Some(&self.bytes[start..start + len]);
			}
		}
		None
	}
}

pub(crate) fn normalize_entry_path(raw: &str) -> String {
	let trimmed = raw.trim().replace('\\', "/");
	let mut parts: Vec<&str> = Vec::new();
	for part in trimmed.split('/') {
		match part {
			"" | "." => {}
			".." => {
				parts.pop();
			}
			other => parts.push(other),
		}
	}
	parts.join("/")
}

fn is_usd_layer_name(name: &str) -> bool {
	let lower = name.to_ascii_lowercase();
	lower.ends_with(".usdc") || lower.ends_with(".usda") || lower.ends_with(".usd")
}

fn read_u16(bytes: &[u8], off: usize) -> Result<u16> {
	let slice = bytes
		.get(off..off + 2)
		.ok_or_else(|| usd_err("unexpected EOF in USDZ header"))?;
	Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32> {
	let slice = bytes
		.get(off..off + 4)
		.ok_or_else(|| usd_err("unexpected EOF in USDZ header"))?;
	Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn usd_err(msg: &str) -> Error {
	Error::invalid_argument(format!("USD: {msg}"))
}

// ── Writer ───────────────────────────────────────────────────────────────────

/// Serialize `entries` as a USDZ package: a stored (uncompressed) ZIP with
/// each entry's payload starting on a 64-byte boundary via an APPNOTE 4.6.11
/// alignment extra field. Entry order is preserved — callers must place the
/// root USD layer first.
///
/// # Errors
///
/// Returns an error on invalid entry names, more than `u16::MAX` entries, or
/// payloads/offsets exceeding the non-Zip64 `u32` limits.
pub fn write_usdz(entries: &[(String, Vec<u8>)]) -> Result<Vec<u8>> {
	if entries.is_empty() {
		return Err(usd_err("USDZ package must contain at least one entry"));
	}
	if entries.len() > usize::from(u16::MAX) {
		return Err(usd_err("USDZ entry count exceeds ZIP limit"));
	}
	let mut out = Vec::new();
	let mut central = Vec::new();
	for (name, data) in entries {
		let name = normalize_entry_path(name);
		if name.is_empty() || name.len() > usize::from(u16::MAX) {
			return Err(usd_err(&format!(
				"USDZ entry name '{name}' is empty or too long"
			)));
		}
		let name_len = u16::try_from(name.len()).map_err(|_| usd_err("USDZ name too long"))?;
		let data_len =
			u32::try_from(data.len()).map_err(|_| usd_err("USDZ entry exceeds 4 GiB ZIP limit"))?;
		let crc = crc32(data);
		let local_offset =
			u32::try_from(out.len()).map_err(|_| usd_err("USDZ archive exceeds 4 GiB ZIP limit"))?;

		// Alignment padding: extra-field record so `data_start % 64 == 0`.
		let header_end = out.len() + 30 + name.len();
		let unaligned = header_end as u64 % USDZ_ENTRY_ALIGNMENT;
		let mut extra = Vec::new();
		if unaligned != 0 {
			let mut pad = (USDZ_ENTRY_ALIGNMENT - unaligned) as usize;
			while pad < 6 {
				pad += USDZ_ENTRY_ALIGNMENT as usize;
			}
			let body_len = u16::try_from(pad - 4).map_err(|_| usd_err("USDZ pad overflow"))?;
			extra.extend_from_slice(&ZIP_ALIGN_EXTRA_ID.to_le_bytes());
			extra.extend_from_slice(&body_len.to_le_bytes());
			extra.extend_from_slice(&(USDZ_ENTRY_ALIGNMENT as u16).to_le_bytes());
			extra.resize(4 + usize::from(body_len), 0);
		}
		let extra_len = u16::try_from(extra.len()).map_err(|_| usd_err("USDZ extra overflow"))?;

		// Local file header.
		out.extend_from_slice(&ZIP_LOCAL_HEADER_SIG.to_le_bytes());
		out.extend_from_slice(&20u16.to_le_bytes()); // version needed
		out.extend_from_slice(&0u16.to_le_bytes()); // flags
		out.extend_from_slice(&ZIP_METHOD_STORE.to_le_bytes());
		out.extend_from_slice(&0u16.to_le_bytes()); // mod time
		out.extend_from_slice(&0u16.to_le_bytes()); // mod date
		out.extend_from_slice(&crc.to_le_bytes());
		out.extend_from_slice(&data_len.to_le_bytes());
		out.extend_from_slice(&data_len.to_le_bytes());
		out.extend_from_slice(&name_len.to_le_bytes());
		out.extend_from_slice(&extra_len.to_le_bytes());
		out.extend_from_slice(name.as_bytes());
		out.extend_from_slice(&extra);
		out.extend_from_slice(data);

		// Central directory record.
		central.extend_from_slice(&ZIP_CENTRAL_HEADER_SIG.to_le_bytes());
		central.extend_from_slice(&20u16.to_le_bytes()); // version made by
		central.extend_from_slice(&20u16.to_le_bytes()); // version needed
		central.extend_from_slice(&0u16.to_le_bytes()); // flags
		central.extend_from_slice(&ZIP_METHOD_STORE.to_le_bytes());
		central.extend_from_slice(&0u16.to_le_bytes()); // mod time
		central.extend_from_slice(&0u16.to_le_bytes()); // mod date
		central.extend_from_slice(&crc.to_le_bytes());
		central.extend_from_slice(&data_len.to_le_bytes());
		central.extend_from_slice(&data_len.to_le_bytes());
		central.extend_from_slice(&name_len.to_le_bytes());
		central.extend_from_slice(&0u16.to_le_bytes()); // extra len
		central.extend_from_slice(&0u16.to_le_bytes()); // comment len
		central.extend_from_slice(&0u16.to_le_bytes()); // disk start
		central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
		central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
		central.extend_from_slice(&local_offset.to_le_bytes());
		central.extend_from_slice(name.as_bytes());
	}

	let cd_offset =
		u32::try_from(out.len()).map_err(|_| usd_err("USDZ archive exceeds 4 GiB ZIP limit"))?;
	let cd_size =
		u32::try_from(central.len()).map_err(|_| usd_err("USDZ directory exceeds ZIP limit"))?;
	let count = u16::try_from(entries.len()).map_err(|_| usd_err("USDZ entry count overflow"))?;
	out.extend_from_slice(&central);
	out.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
	out.extend_from_slice(&0u16.to_le_bytes()); // disk
	out.extend_from_slice(&0u16.to_le_bytes()); // cd disk
	out.extend_from_slice(&count.to_le_bytes());
	out.extend_from_slice(&count.to_le_bytes());
	out.extend_from_slice(&cd_size.to_le_bytes());
	out.extend_from_slice(&cd_offset.to_le_bytes());
	out.extend_from_slice(&0u16.to_le_bytes()); // comment len
	Ok(out)
}

/// IEEE CRC-32 (same polynomial `0xEDB88320` as PNG/ZIP).
fn crc32(data: &[u8]) -> u32 {
	const TABLE: [u32; 256] = {
		let mut table = [0u32; 256];
		let mut i = 0;
		while i < 256 {
			let mut c = i as u32;
			let mut k = 0;
			while k < 8 {
				c = if c & 1 != 0 {
					0xEDB8_8320 ^ (c >> 1)
				} else {
					c >> 1
				};
				k += 1;
			}
			table[i] = c;
			i += 1;
		}
		table
	};
	let mut crc = 0xFFFF_FFFF_u32;
	for &byte in data {
		crc = TABLE[((crc ^ u32::from(byte)) & 0xFF) as usize] ^ (crc >> 8);
	}
	crc ^ 0xFFFF_FFFF
}
