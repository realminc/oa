//! In-process OpenEXR & Radiance HDR import for the model viewport's
//! equirectangular environment dome (with `oiiotool` fallback for exotic
//! tiled/multi-part/DWAA/PIZ EXR variants).

use std::{
	fs::{self, File},
	io::{BufRead, BufReader, Cursor, Read},
	path::Path,
	process::Command,
	rc::Rc,
};

use crate::{
	Error, Result,
	runtime::{NativeRgbaImage, RuntimeHandle},
};

/// Downsampled CPU dome map kept beside the GPU image for legacy/test consumers.
pub(super) const CPU_DOME_WIDTH: usize = 256;
pub(super) const CPU_DOME_HEIGHT: usize = 128;

/// Maximum admitted environment file size on disk (64 MiB).
const MAX_ENV_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Decode an `.exr` or `.hdr` into the HDR dome image and its median luminance —
/// `Image` domes carry real radiance, so the median drives auto-exposure
/// metering directly (cd/m² when physically authored).
///
/// Decodes Radiance `.hdr` and standard single-part scanline `.exr` (NONE, RLE,
/// ZIPS, ZIP; HALF or FLOAT RGB) completely in-process without spawning
/// external tools or writing intermediate files to disk. Exotic EXR variants
/// (tiled, multi-part, PIZ, DWAA/DWAB) fall back to `oiiotool` when installed.
pub(super) fn load(
	runtime: &RuntimeHandle,
	path: &Path,
) -> Result<(
	Rc<NativeRgbaImage>,
	f32,
	Rc<crate::render::renderer::gi::GiDomeMap>,
)> {
	let input = fs::canonicalize(path).map_err(|error| Error::io("open environment HDRI", error))?;
	let metadata =
		fs::metadata(&input).map_err(|error| Error::io("inspect environment HDRI", error))?;
	let ext = input
		.extension()
		.and_then(|e| e.to_str())
		.map(str::to_ascii_lowercase);
	if !metadata.is_file() || !matches!(ext.as_deref(), Some("exr" | "hdr")) {
		return Err(Error::invalid_argument(
			"Environment requires an EXR or HDR file",
		));
	}
	if metadata.len() > MAX_ENV_FILE_BYTES {
		return Err(Error::resource_exhausted("Environment HDRI exceeds 64 MiB"));
	}

	let bytes = fs::read(&input).map_err(|error| Error::io("read environment HDRI", error))?;
	let (width, height, rgba, cpu_dome, median_luminance) = match ext.as_deref() {
		Some("hdr") => decode_radiance_hdr(&bytes)?,
		Some("exr") => match decode_exr_in_process(&bytes) {
			Ok(decoded) => decoded,
			Err(ExrFallback::UnsupportedVariant) => decode_exr_via_oiiotool(&input)?,
			Err(ExrFallback::Fatal(err)) => return Err(err),
		},
		_ => unreachable!(),
	};

	let storage = runtime.create_storage(&rgba)?;
	let image = runtime.upload_native_hdr_image(&storage, width, height)?;
	Ok((image, median_luminance, Rc::new(cpu_dome)))
}

// ── Shared HDR packing & median luminance ────────────────────────────────────

/// Pack top-down linear RGB f32 pixels into RGBA16F GPU bytes, a downsampled
/// CPU dome map, and the median luminance (cd/m²).
#[allow(clippy::type_complexity)]
fn pack_hdr_rgb_top_down(
	width: u32,
	height: u32,
	rgb: &[f32],
) -> Result<(
	u32,
	u32,
	Vec<u8>,
	crate::render::renderer::gi::GiDomeMap,
	f32,
)> {
	if !(1..=2048).contains(&height) || width != height * 2 {
		return Err(Error::invalid_argument(
			"Use a 2:1 dome EXR/HDR up to 4096 × 2048",
		));
	}
	let pixel_count = (width as usize) * (height as usize);
	if rgb.len() != pixel_count * 3 {
		return Err(Error::invalid_argument("Invalid linear RGB dome buffer"));
	}
	let mut rgba = vec![0u8; pixel_count * 8];
	let mut luminances = Vec::with_capacity(pixel_count);
	let ds_w = (width as usize).min(CPU_DOME_WIDTH);
	let ds_h = (height as usize).min(CPU_DOME_HEIGHT);
	let mut cpu = vec![0.0f32; ds_w * ds_h * 3];
	let mut cpu_counts = vec![0u32; ds_w * ds_h];

	for y in 0..height as usize {
		let bin_y = y * ds_h / height as usize;
		let row_px = y * width as usize;
		for x in 0..width as usize {
			let i = row_px + x;
			let r = rgb[i * 3];
			let g = rgb[i * 3 + 1];
			let b = rgb[i * 3 + 2];
			if !r.is_finite() || !g.is_finite() || !b.is_finite() {
				return Err(Error::invalid_argument(
					"Environment HDRI contains non-finite pixel values",
				));
			}
			let r_clamped = r.clamp(0.0, 65_504.0);
			let g_clamped = g.clamp(0.0, 65_504.0);
			let b_clamped = b.clamp(0.0, 65_504.0);
			let dst = &mut rgba[i * 8..i * 8 + 8];
			dst[0..2].copy_from_slice(
				&crate::core::F16::from_f32(r_clamped)
					.to_bits()
					.to_le_bytes(),
			);
			dst[2..4].copy_from_slice(
				&crate::core::F16::from_f32(g_clamped)
					.to_bits()
					.to_le_bytes(),
			);
			dst[4..6].copy_from_slice(
				&crate::core::F16::from_f32(b_clamped)
					.to_bits()
					.to_le_bytes(),
			);
			dst[6..8].copy_from_slice(&0x3c00_u16.to_le_bytes());

			luminances.push(0.2126 * r.max(0.0) + 0.7152 * g.max(0.0) + 0.0722 * b.max(0.0));
			let bin = bin_y * ds_w + (x * ds_w / width as usize);
			cpu_counts[bin] += 1;
			cpu[bin * 3] += r.max(0.0);
			cpu[bin * 3 + 1] += g.max(0.0);
			cpu[bin * 3 + 2] += b.max(0.0);
		}
	}
	for (bin, px) in cpu.as_chunks_mut::<3>().0.iter_mut().enumerate() {
		let count = cpu_counts[bin].max(1) as f32;
		for ch in px.iter_mut() {
			*ch /= count;
		}
	}
	let middle = luminances.len() / 2;
	let median_luminance = *luminances.select_nth_unstable_by(middle, f32::total_cmp).1;
	let cpu_dome =
		crate::render::renderer::gi::GiDomeMap::from_pixels(cpu, ds_w as u32, ds_h as u32, 0.0);
	Ok((width, height, rgba, cpu_dome, median_luminance.max(1.0e-3)))
}

// ── In-process Radiance HDR decoder ──────────────────────────────────────────

#[allow(clippy::type_complexity)]
fn decode_radiance_hdr(
	bytes: &[u8],
) -> Result<(
	u32,
	u32,
	Vec<u8>,
	crate::render::renderer::gi::GiDomeMap,
	f32,
)> {
	use image_codec::{ImageDecoder, codecs::hdr::HdrDecoder};
	let decoder = HdrDecoder::new(Cursor::new(bytes))
		.map_err(|e| Error::invalid_argument(format!("Invalid Radiance HDR: {e}")))?;
	let (width, height) = decoder.dimensions();
	if !(1..=2048).contains(&height) || width != height * 2 {
		return Err(Error::invalid_argument(
			"Use a 2:1 dome EXR/HDR up to 4096 × 2048",
		));
	}
	let total = decoder.total_bytes() as usize;
	let mut raw = vec![0u8; total];
	decoder
		.read_image(&mut raw)
		.map_err(|e| Error::invalid_argument(format!("Failed to decode Radiance HDR: {e}")))?;
	let expected = (width as usize) * (height as usize) * 12;
	if raw.len() != expected {
		return Err(Error::invalid_argument(
			"Unexpected Radiance HDR pixel payload size",
		));
	}
	let rgb: Vec<f32> = raw
		.as_chunks::<4>()
		.0
		.iter()
		.map(|b| f32::from_le_bytes(*b))
		.collect();
	pack_hdr_rgb_top_down(width, height, &rgb)
}

// ── In-process OpenEXR 2.0 single-part scanline decoder ──────────────────────

enum ExrFallback {
	UnsupportedVariant,
	Fatal(Error),
}

#[derive(Clone, Copy)]
struct ExrChannel {
	pixel_type: u32,  // 0 = UINT, 1 = HALF, 2 = FLOAT
	role: Option<u8>, // 0 = R, 1 = G, 2 = B
}

impl ExrChannel {
	fn byte_size(self) -> usize {
		match self.pixel_type {
			1 => 2,
			_ => 4,
		}
	}
}

#[allow(clippy::type_complexity)]
fn decode_exr_in_process(
	bytes: &[u8],
) -> std::result::Result<
	(
		u32,
		u32,
		Vec<u8>,
		crate::render::renderer::gi::GiDomeMap,
		f32,
	),
	ExrFallback,
> {
	if bytes.len() < 8 || bytes[0..4] != [0x76, 0x2f, 0x31, 0x01] {
		return Err(ExrFallback::Fatal(Error::invalid_argument(
			"Invalid OpenEXR magic header",
		)));
	}
	let version = bytes[4];
	let flags = bytes[5];
	// Single-part scanline EXR: version 2, no tiled (0x02), deep (0x08), or multipart (0x10).
	if version != 2 || (flags & 0x1a) != 0 {
		return Err(ExrFallback::UnsupportedVariant);
	}
	let mut pos = 8usize;
	let mut channels: Vec<ExrChannel> = Vec::new();
	let mut compression: Option<u8> = None;
	let mut data_window: Option<(i32, i32, i32, i32)> = None;

	// Parse header attribute list terminated by a single 0x00 byte.
	while pos < bytes.len() {
		if bytes[pos] == 0 {
			pos += 1;
			break;
		}
		let name = read_cstr(bytes, &mut pos).ok_or_else(|| {
			ExrFallback::Fatal(Error::invalid_argument("Truncated OpenEXR attribute name"))
		})?;
		let attr_type = read_cstr(bytes, &mut pos).ok_or_else(|| {
			ExrFallback::Fatal(Error::invalid_argument("Truncated OpenEXR attribute type"))
		})?;
		let size = read_u32_le(bytes, &mut pos).ok_or_else(|| {
			ExrFallback::Fatal(Error::invalid_argument("Truncated OpenEXR attribute size"))
		})? as usize;
		let end = pos.checked_add(size).ok_or_else(|| {
			ExrFallback::Fatal(Error::invalid_argument("OpenEXR attribute overflows file"))
		})?;
		if end > bytes.len() {
			return Err(ExrFallback::Fatal(Error::invalid_argument(
				"OpenEXR attribute extends past EOF",
			)));
		}
		let payload = &bytes[pos..end];
		pos = end;

		match (name, attr_type) {
			("channels", "chlist") => {
				let mut cp = 0usize;
				while cp < payload.len() && payload[cp] != 0 {
					let cname = read_cstr(payload, &mut cp).ok_or_else(|| {
						ExrFallback::Fatal(Error::invalid_argument("Malformed OpenEXR channel name"))
					})?;
					if cp + 16 > payload.len() {
						return Err(ExrFallback::Fatal(Error::invalid_argument(
							"Truncated OpenEXR channel record",
						)));
					}
					let pixel_type = u32::from_le_bytes(payload[cp..cp + 4].try_into().unwrap());
					let x_sampling = i32::from_le_bytes(payload[cp + 8..cp + 12].try_into().unwrap());
					let y_sampling = i32::from_le_bytes(payload[cp + 12..cp + 16].try_into().unwrap());
					cp += 16;
					if x_sampling != 1 || y_sampling != 1 {
						return Err(ExrFallback::UnsupportedVariant);
					}
					let role = match cname {
						"R" => Some(0),
						"G" => Some(1),
						"B" => Some(2),
						_ => None,
					};
					channels.push(ExrChannel { pixel_type, role });
				}
			}
			("compression", "compression") if payload.len() == 1 => {
				compression = Some(payload[0]);
			}
			("dataWindow", "box2i") if payload.len() == 16 => {
				let x_min = i32::from_le_bytes(payload[0..4].try_into().unwrap());
				let y_min = i32::from_le_bytes(payload[4..8].try_into().unwrap());
				let x_max = i32::from_le_bytes(payload[8..12].try_into().unwrap());
				let y_max = i32::from_le_bytes(payload[12..16].try_into().unwrap());
				data_window = Some((x_min, y_min, x_max, y_max));
			}
			_ => {}
		}
	}

	let comp = compression.ok_or(ExrFallback::UnsupportedVariant)?;
	// 0 = NONE, 1 = RLE, 2 = ZIPS (1 line), 3 = ZIP (16 lines).
	let lines_per_block: usize = match comp {
		0..=2 => 1,
		3 => 16,
		_ => return Err(ExrFallback::UnsupportedVariant),
	};
	let (x_min, y_min, x_max, y_max) = data_window
		.ok_or_else(|| ExrFallback::Fatal(Error::invalid_argument("OpenEXR missing dataWindow")))?;
	if x_max < x_min || y_max < y_min {
		return Err(ExrFallback::Fatal(Error::invalid_argument(
			"Invalid OpenEXR dataWindow",
		)));
	}
	let width = (i64::from(x_max) - i64::from(x_min) + 1) as u32;
	let height = (i64::from(y_max) - i64::from(y_min) + 1) as u32;
	if !(1..=2048).contains(&height) || width != height * 2 {
		return Err(ExrFallback::Fatal(Error::invalid_argument(
			"Use a 2:1 dome EXR/HDR up to 4096 × 2048",
		)));
	}
	let has_rgb = [0u8, 1, 2].iter().all(|&r| {
		channels
			.iter()
			.any(|c| c.role == Some(r) && matches!(c.pixel_type, 1 | 2))
	});
	if !has_rgb {
		return Err(ExrFallback::UnsupportedVariant);
	}

	let chunk_count = (height as usize).div_ceil(lines_per_block);
	let table_bytes = chunk_count * 8;
	if pos + table_bytes > bytes.len() {
		return Err(ExrFallback::Fatal(Error::invalid_argument(
			"Truncated OpenEXR offset table",
		)));
	}
	let mut offsets = Vec::with_capacity(chunk_count);
	for i in 0..chunk_count {
		let off = u64::from_le_bytes(bytes[pos + i * 8..pos + i * 8 + 8].try_into().unwrap()) as usize;
		offsets.push(off);
	}

	let row_bytes: usize = channels
		.iter()
		.map(|c| c.byte_size() * width as usize)
		.sum();
	let mut rgb = vec![0.0f32; (width as usize) * (height as usize) * 3];
	let mut scratch = Vec::new();
	let mut ordered = Vec::new();

	for &chunk_off in &offsets {
		if chunk_off + 8 > bytes.len() {
			return Err(ExrFallback::Fatal(Error::invalid_argument(
				"OpenEXR scanline chunk offset out of bounds",
			)));
		}
		let chunk_y = i32::from_le_bytes(bytes[chunk_off..chunk_off + 4].try_into().unwrap());
		let packed_len =
			u32::from_le_bytes(bytes[chunk_off + 4..chunk_off + 8].try_into().unwrap()) as usize;
		let data_start = chunk_off + 8;
		let data_end = data_start
			.checked_add(packed_len)
			.ok_or_else(|| ExrFallback::Fatal(Error::invalid_argument("OpenEXR chunk size overflow")))?;
		if data_end > bytes.len() {
			return Err(ExrFallback::Fatal(Error::invalid_argument(
				"OpenEXR scanline chunk extends past EOF",
			)));
		}
		let row_start = chunk_y - y_min;
		if row_start < 0 || row_start as u32 >= height {
			return Err(ExrFallback::Fatal(Error::invalid_argument(
				"OpenEXR scanline y out of dataWindow",
			)));
		}
		let rows_in_chunk = lines_per_block.min(height as usize - row_start as usize);
		let expected_len = rows_in_chunk * row_bytes;
		let packed = &bytes[data_start..data_end];

		let scanlines: &[u8] = if comp == 0 || packed_len == expected_len {
			if packed.len() != expected_len {
				return Err(ExrFallback::Fatal(Error::invalid_argument(
					"OpenEXR uncompressed chunk size mismatch",
				)));
			}
			packed
		} else {
			scratch.clear();
			match comp {
				1 => decode_exr_rle(packed, expected_len, &mut scratch).map_err(ExrFallback::Fatal)?,
				2 | 3 => {
					scratch.reserve(expected_len);
					let mut dec = flate2::read::ZlibDecoder::new(packed);
					dec.read_to_end(&mut scratch).map_err(|e| {
						ExrFallback::Fatal(Error::invalid_argument(format!(
							"OpenEXR zlib decompression failed: {e}"
						)))
					})?;
					if scratch.len() != expected_len {
						return Err(ExrFallback::Fatal(Error::invalid_argument(
							"OpenEXR zlib decompressed length mismatch",
						)));
					}
				}
				_ => return Err(ExrFallback::UnsupportedVariant),
			}
			// Undo OpenEXR horizontal byte predictor + split-half interleaving.
			for i in 1..scratch.len() {
				let d = i32::from(scratch[i - 1]) + i32::from(scratch[i]) - 128;
				scratch[i] = d as u8;
			}
			ordered.resize(scratch.len(), 0);
			let half = scratch.len().div_ceil(2);
			for (i, dst) in ordered.iter_mut().enumerate() {
				*dst = if i & 1 == 0 {
					scratch[i / 2]
				} else {
					scratch[half + i / 2]
				};
			}
			&ordered
		};

		for local_row in 0..rows_in_chunk {
			let y = row_start as usize + local_row;
			let row_slice = &scanlines[local_row * row_bytes..(local_row + 1) * row_bytes];
			let dst_row = &mut rgb[y * width as usize * 3..(y + 1) * width as usize * 3];
			let mut ch_off = 0usize;
			for ch in &channels {
				let ch_bytes = ch.byte_size() * width as usize;
				if let Some(role) = ch.role {
					let src = &row_slice[ch_off..ch_off + ch_bytes];
					let role_idx = role as usize;
					match ch.pixel_type {
						1 => {
							for (x, pair) in src.as_chunks::<2>().0.iter().enumerate() {
								dst_row[x * 3 + role_idx] =
									crate::core::F16::from_bits(u16::from_le_bytes(*pair)).to_f32();
							}
						}
						2 => {
							for (x, quad) in src.as_chunks::<4>().0.iter().enumerate() {
								dst_row[x * 3 + role_idx] = f32::from_le_bytes(*quad);
							}
						}
						_ => {}
					}
				}
				ch_off += ch_bytes;
			}
		}
	}

	pack_hdr_rgb_top_down(width, height, &rgb).map_err(ExrFallback::Fatal)
}

fn decode_exr_rle(src: &[u8], expected: usize, dst: &mut Vec<u8>) -> Result<()> {
	dst.reserve(expected);
	let mut i = 0usize;
	while i < src.len() {
		let count = src[i] as i8;
		i += 1;
		if count < 0 {
			let n = (-i32::from(count)) as usize;
			if i + n > src.len() || dst.len() + n > expected {
				return Err(Error::invalid_argument("Malformed OpenEXR RLE literal run"));
			}
			dst.extend_from_slice(&src[i..i + n]);
			i += n;
		} else {
			let n = (count as usize) + 1;
			if i >= src.len() || dst.len() + n > expected {
				return Err(Error::invalid_argument("Malformed OpenEXR RLE repeat run"));
			}
			let val = src[i];
			i += 1;
			dst.resize(dst.len() + n, val);
		}
	}
	if dst.len() != expected {
		return Err(Error::invalid_argument("OpenEXR RLE length mismatch"));
	}
	Ok(())
}

fn read_cstr<'a>(bytes: &'a [u8], pos: &mut usize) -> Option<&'a str> {
	let start = *pos;
	let rel_end = bytes.get(start..)?.iter().position(|&b| b == 0)?;
	let end = start + rel_end;
	*pos = end + 1;
	std::str::from_utf8(&bytes[start..end]).ok()
}

fn read_u32_le(bytes: &[u8], pos: &mut usize) -> Option<u32> {
	let slice = bytes.get(*pos..*pos + 4)?;
	*pos += 4;
	Some(u32::from_le_bytes(slice.try_into().ok()?))
}

// ── External `oiiotool` fallback for exotic EXR variants ─────────────────────

#[allow(clippy::type_complexity)]
fn decode_exr_via_oiiotool(
	input: &Path,
) -> Result<(
	u32,
	u32,
	Vec<u8>,
	crate::render::renderer::gi::GiDomeMap,
	f32,
)> {
	let directory = create_decode_tempdir()?;
	let decoded = directory.path().join("environment.pfm");
	let output = Command::new("oiiotool")
		.args(["--wildcardoff", "--noautocc", "--no-autopremult", "-i"])
		.arg(input)
		.args(["-ch", "R,G,B", "-o"])
		.arg(&decoded)
		.output()
		.map_err(|error| {
			if error.kind() == std::io::ErrorKind::NotFound {
				Error::missing_capability("Install OpenImageIO (oiiotool) to load this EXR variant")
			} else {
				Error::io("run OpenImageIO for environment EXR", error)
			}
		})?;
	if !output.status.success() {
		let detail = String::from_utf8_lossy(&output.stderr);
		let detail = detail.lines().next().unwrap_or("").trim();
		let message = if detail.is_empty() {
			"OpenImageIO could not decode environment EXR".to_owned()
		} else {
			format!("OpenImageIO could not decode environment EXR: {detail}")
		};
		return Err(Error::invalid_argument(message));
	}
	let file = File::open(decoded).map_err(|error| Error::io("open decoded environment", error))?;
	decode_pfm(BufReader::new(file))
}

#[allow(clippy::type_complexity)]
fn decode_pfm(
	mut file: impl BufRead,
) -> Result<(
	u32,
	u32,
	Vec<u8>,
	crate::render::renderer::gi::GiDomeMap,
	f32,
)> {
	let invalid = || Error::invalid_argument("Invalid linear RGB data from OpenImageIO");

	if read_header(&mut file)?.trim() != "PF" {
		return Err(invalid());
	}
	let dimensions = read_header(&mut file)?;
	let mut dimensions = dimensions.split_whitespace();
	let width = dimensions
		.next()
		.and_then(|part| part.parse::<u32>().ok())
		.ok_or_else(invalid)?;
	let height = dimensions
		.next()
		.and_then(|part| part.parse::<u32>().ok())
		.ok_or_else(invalid)?;
	if !(1..=2048).contains(&height) || width != height * 2 {
		return Err(Error::invalid_argument(
			"Use a 2:1 dome EXR/HDR up to 4096 × 2048",
		));
	}
	if read_header(&mut file)?.trim().parse::<f32>().ok() != Some(-1.0) {
		return Err(invalid());
	}

	let mut row = vec![0; width as usize * 12];
	let mut rgb = vec![0.0f32; width as usize * height as usize * 3];
	// PFM scanlines run bottom to top, while the dome's v=0 is the north pole.
	for y in (0..height as usize).rev() {
		file
			.read_exact(&mut row)
			.map_err(|error| Error::io("read environment pixels", error))?;
		let dst = &mut rgb[y * width as usize * 3..(y + 1) * width as usize * 3];
		for (out, chunk) in dst.iter_mut().zip(row.as_chunks::<4>().0) {
			*out = f32::from_le_bytes(*chunk);
		}
	}
	pack_hdr_rgb_top_down(width, height, &rgb)
}

fn create_decode_tempdir() -> Result<tempfile::TempDir> {
	let cache_base = std::env::var_os("XDG_CACHE_HOME")
		.filter(|val| !val.is_empty())
		.map(std::path::PathBuf::from)
		.or_else(|| {
			std::env::var_os("HOME")
				.filter(|val| !val.is_empty())
				.map(|home| std::path::PathBuf::from(home).join(".cache"))
		});
	if let Some(base) = cache_base {
		let dir = base.join("oa");
		if fs::create_dir_all(&dir).is_ok()
			&& let Ok(temp) = tempfile::tempdir_in(&dir)
		{
			return Ok(temp);
		}
	}
	tempfile::tempdir().map_err(|error| Error::io("create EXR decode directory", error))
}

fn read_header(file: &mut impl BufRead) -> Result<String> {
	let mut line = String::new();
	file
		.take(128)
		.read_line(&mut line)
		.map_err(|error| Error::io("read environment header", error))?;
	Ok(line)
}

#[cfg(test)]
#[path = "../../../../test/rs/lib/render/environment_unit.rs"]
mod tests;
