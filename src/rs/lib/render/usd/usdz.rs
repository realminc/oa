//! Pure-Rust USDZ package (uncompressed 64-byte-aligned ZIP) reader.

use std::collections::HashMap;

use crate::{Error, Result};

const ZIP_LOCAL_HEADER_SIG: u32 = 0x0403_4b50;
const ZIP_CENTRAL_HEADER_SIG: u32 = 0x0201_4b50;
const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP_METHOD_STORE: u16 = 0;

/// Indexed zero-copy view over a USDZ archive's entries.
pub(super) struct UsdzPackage<'a> {
	bytes: &'a [u8],
	/// Entry name (normalized forward-slash, no leading `./`) -> `(data_start, data_len)`.
	entries: HashMap<String, (usize, usize)>,
	/// First USD layer entry in archive order (root layer per Apple/Pixar USDZ spec).
	root_entry: String,
}

impl<'a> UsdzPackage<'a> {
	pub(super) fn parse(bytes: &'a [u8]) -> Result<Self> {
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

	pub(super) fn root_bytes(&self) -> &'a [u8] {
		let &(start, len) = &self.entries[&self.root_entry];
		&self.bytes[start..start + len]
	}

	pub(super) fn root_dir(&self) -> &str {
		self.root_entry.rsplit_once('/').map_or("", |(dir, _)| dir)
	}

	pub(super) fn get(&self, asset_path: &str) -> Option<&'a [u8]> {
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

pub(super) fn normalize_entry_path(raw: &str) -> String {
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
