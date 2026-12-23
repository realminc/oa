//! Pure-Rust KTX2 compressed & pre-mipped texture parser.
//!
//! Admits direct GPU block-compressed uploads (`BC7`, `BC5`, `BC4`, `BC3`,
//! `BC1`) and pre-mipped `RGBA8` KTX2 containers with exact per-mip block-size
//! validation, cutting texture VRAM and sampling bandwidth by 4–8× without
//! intermediate CPU RGBA8 decompression.

use crate::{Error, Result};

/// Standard 12-byte KTX2 file magic identifier (`«KTX 20»\r\n\x1A\n`).
pub const KTX2_MAGIC: [u8; 12] = [
	0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

/// Minimum KTX2 header length in bytes (12-byte identifier + 68-byte header).
const KTX2_HEADER_BYTES: usize = 80;

/// Maximum admitted KTX2 texture edge (16K).
const KTX2_MAX_EDGE: u32 = 16_384;

/// GPU texture formats admitted for direct KTX2 upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ktx2Format {
	/// 8-bit 4-channel linear RGBA (`VK_FORMAT_R8G8B8A8_UNORM`).
	Rgba8Unorm,
	/// 8-bit 4-channel sRGB RGBA (`VK_FORMAT_R8G8B8A8_SRGB`).
	Rgba8Srgb,
	/// BC1 (DXT1) 4×4 block linear RGBA (`8 B / block`, 4:1 compression).
	Bc1RgbaUnorm,
	/// BC1 (DXT1) 4×4 block sRGB RGBA (`8 B / block`, 4:1 compression).
	Bc1RgbaSrgb,
	/// BC3 (DXT5) 4×4 block linear RGBA (`16 B / block`, 4:1 compression).
	Bc3Unorm,
	/// BC3 (DXT5) 4×4 block sRGB RGBA (`16 B / block`, 4:1 compression).
	Bc3Srgb,
	/// BC4 4×4 single-channel linear (`8 B / block`, AO/roughness/metalness).
	Bc4Unorm,
	/// BC5 4×4 two-channel linear (`16 B / block`, tangent-space normal maps).
	Bc5Unorm,
	/// BC7 4×4 high-quality linear RGBA (`16 B / block`, ORM/linear color).
	Bc7Unorm,
	/// BC7 4×4 high-quality sRGB RGBA (`16 B / block`, albedo/emission).
	Bc7Srgb,
}

impl Ktx2Format {
	/// Map a raw Khronos `VkFormat` integer from a KTX2 header.
	pub const fn from_vk_format_raw(raw: u32) -> Option<Self> {
		match raw {
			37 => Some(Self::Rgba8Unorm),
			43 => Some(Self::Rgba8Srgb),
			133 => Some(Self::Bc1RgbaUnorm),
			134 => Some(Self::Bc1RgbaSrgb),
			137 => Some(Self::Bc3Unorm),
			138 => Some(Self::Bc3Srgb),
			139 => Some(Self::Bc4Unorm),
			141 => Some(Self::Bc5Unorm),
			145 => Some(Self::Bc7Unorm),
			146 => Some(Self::Bc7Srgb),
			_ => None,
		}
	}

	/// Corresponding Vulkan format handle.
	pub(crate) const fn vk_format(self) -> vk::Format {
		match self {
			Self::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
			Self::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
			Self::Bc1RgbaUnorm => vk::Format::BC1_RGBA_UNORM_BLOCK,
			Self::Bc1RgbaSrgb => vk::Format::BC1_RGBA_SRGB_BLOCK,
			Self::Bc3Unorm => vk::Format::BC3_UNORM_BLOCK,
			Self::Bc3Srgb => vk::Format::BC3_SRGB_BLOCK,
			Self::Bc4Unorm => vk::Format::BC4_UNORM_BLOCK,
			Self::Bc5Unorm => vk::Format::BC5_UNORM_BLOCK,
			Self::Bc7Unorm => vk::Format::BC7_UNORM_BLOCK,
			Self::Bc7Srgb => vk::Format::BC7_SRGB_BLOCK,
		}
	}

	/// Texel block width/height (`1` for RGBA8, `4` for BC1–BC7).
	pub const fn block_edge(self) -> u32 {
		match self {
			Self::Rgba8Unorm | Self::Rgba8Srgb => 1,
			Self::Bc1RgbaUnorm
			| Self::Bc1RgbaSrgb
			| Self::Bc3Unorm
			| Self::Bc3Srgb
			| Self::Bc4Unorm
			| Self::Bc5Unorm
			| Self::Bc7Unorm
			| Self::Bc7Srgb => 4,
		}
	}

	/// Bytes per texel (RGBA8) or per 4×4 block (BC1–BC7).
	pub const fn block_bytes(self) -> usize {
		match self {
			Self::Rgba8Unorm | Self::Rgba8Srgb => 4,
			Self::Bc1RgbaUnorm | Self::Bc1RgbaSrgb | Self::Bc4Unorm => 8,
			Self::Bc3Unorm | Self::Bc3Srgb | Self::Bc5Unorm | Self::Bc7Unorm | Self::Bc7Srgb => 16,
		}
	}

	/// True for hardware block-compressed formats (BC1–BC7).
	pub const fn is_compressed(self) -> bool {
		self.block_edge() == 4
	}

	/// Exact byte length of one 2D mip level of dimensions `(width, height)`.
	pub fn mip_byte_len(self, width: u32, height: u32) -> Option<usize> {
		let edge = self.block_edge();
		let bx = usize::try_from(width.max(1).div_ceil(edge)).ok()?;
		let by = usize::try_from(height.max(1).div_ceil(edge)).ok()?;
		bx.checked_mul(by)?.checked_mul(self.block_bytes())
	}
}

/// Parsed 2D KTX2 texture with validated mip-level payloads (mip 0 = finest).
#[derive(Clone, Debug)]
pub struct Ktx2Image {
	pub width: u32,
	pub height: u32,
	pub format: Ktx2Format,
	pub mips: Vec<Vec<u8>>,
}

impl Ktx2Image {
	/// Return `true` when `bytes` starts with the 12-byte KTX2 file magic.
	pub fn is_ktx2(bytes: &[u8]) -> bool {
		bytes.len() >= KTX2_MAGIC.len() && bytes[..KTX2_MAGIC.len()] == KTX2_MAGIC
	}

	/// Parse and validate a 2D KTX2 container from memory.
	///
	/// Supports `supercompressionScheme == 0` (None) and `2` (Zlib when the
	/// `viewer` feature is enabled). Rejects 3D textures, cubemaps, array
	/// textures, unsupported formats, or truncated/mismatched mip payloads.
	///
	/// # Errors
	///
	/// Returns an error for malformed headers, unsupported formats or
	/// supercompression schemes, or out-of-bounds mip payloads.
	pub fn parse(bytes: &[u8]) -> Result<Self> {
		if bytes.len() < KTX2_HEADER_BYTES || !Self::is_ktx2(bytes) {
			return Err(Error::invalid_argument("invalid KTX2 header or magic"));
		}
		let read_u32 =
			|off: usize| -> u32 { u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) };
		let read_u64 =
			|off: usize| -> u64 { u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) };

		let vk_format_raw = read_u32(12);
		let width = read_u32(20);
		let height = read_u32(24);
		let depth = read_u32(28);
		let layer_count = read_u32(32);
		let face_count = read_u32(36);
		let level_count = read_u32(40).max(1);
		let supercompression = read_u32(44);

		let format = Ktx2Format::from_vk_format_raw(vk_format_raw).ok_or_else(|| {
			Error::invalid_argument(format!(
				"unsupported KTX2 vkFormat {vk_format_raw} (expected BC1/BC3/BC4/BC5/BC7 or RGBA8)"
			))
		})?;
		if width == 0 || height == 0 || width > KTX2_MAX_EDGE || height > KTX2_MAX_EDGE {
			return Err(Error::invalid_argument(
				"KTX2 dimensions must be in 1..=16384",
			));
		}
		if depth > 1 || layer_count > 1 || face_count != 1 {
			return Err(Error::invalid_argument(
				"only single-layer 2D KTX2 textures are admitted",
			));
		}
		let max_mips = width.max(height).ilog2() + 1;
		if level_count > max_mips {
			return Err(Error::invalid_argument(
				"KTX2 levelCount exceeds full mip chain for image dimensions",
			));
		}
		if supercompression != 0 && supercompression != 2 {
			return Err(Error::invalid_argument(format!(
				"unsupported KTX2 supercompressionScheme {supercompression} (expected 0=None or 2=Zlib)"
			)));
		}

		let index_bytes = (level_count as usize)
			.checked_mul(24)
			.and_then(|n| KTX2_HEADER_BYTES.checked_add(n))
			.ok_or_else(|| Error::out_of_range("KTX2 level index overflows usize"))?;
		if bytes.len() < index_bytes {
			return Err(Error::invalid_argument("truncated KTX2 level index"));
		}

		let mut mips = Vec::with_capacity(level_count as usize);
		for level in 0..level_count {
			let entry = KTX2_HEADER_BYTES + (level as usize) * 24;
			let byte_offset = usize::try_from(read_u64(entry))
				.map_err(|_| Error::out_of_range("KTX2 mip offset overflows usize"))?;
			let byte_length = usize::try_from(read_u64(entry + 8))
				.map_err(|_| Error::out_of_range("KTX2 mip length overflows usize"))?;
			let uncompressed_length = usize::try_from(read_u64(entry + 16))
				.map_err(|_| Error::out_of_range("KTX2 mip uncompressed length overflows usize"))?;
			let end = byte_offset
				.checked_add(byte_length)
				.ok_or_else(|| Error::out_of_range("KTX2 mip span overflows usize"))?;
			if end > bytes.len() {
				return Err(Error::invalid_argument("KTX2 mip payload extends past EOF"));
			}
			let mip_w = (width >> level).max(1);
			let mip_h = (height >> level).max(1);
			let expected = format
				.mip_byte_len(mip_w, mip_h)
				.ok_or_else(|| Error::out_of_range("KTX2 mip byte length overflow"))?;
			let payload = &bytes[byte_offset..end];
			let decoded = match supercompression {
				0 => {
					if payload.len() != expected {
						return Err(Error::invalid_argument(format!(
							"KTX2 mip {level} byte length {} does not match expected {expected}",
							payload.len()
						)));
					}
					payload.to_vec()
				}
				2 => {
					#[cfg(feature = "viewer")]
					{
						use std::io::Read;
						if uncompressed_length != expected {
							return Err(Error::invalid_argument(
								"KTX2 zlib uncompressedByteLength mismatch",
							));
						}
						let mut dec = flate2::read::ZlibDecoder::new(payload);
						let mut out = Vec::with_capacity(expected);
						dec.read_to_end(&mut out).map_err(|e| {
							Error::invalid_argument(format!("KTX2 zlib decompression failed: {e}"))
						})?;
						if out.len() != expected {
							return Err(Error::invalid_argument(
								"KTX2 zlib decompressed payload size mismatch",
							));
						}
						out
					}
					#[cfg(not(feature = "viewer"))]
					{
						let _ = uncompressed_length;
						return Err(Error::missing_capability(
							"KTX2 zlib supercompression requires the viewer feature",
						));
					}
				}
				_ => unreachable!(),
			};
			mips.push(decoded);
		}
		Ok(Self {
			width,
			height,
			format,
			mips,
		})
	}
}
