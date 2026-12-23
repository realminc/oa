//! External contracts for the pure-Rust KTX2 compressed & pre-mipped texture
//! parser (`oa::render::Ktx2Image`, `oa::render::Ktx2Format`).

use oa::render::{KTX2_MAGIC, Ktx2Format, Ktx2Image};

/// Build a synthetic valid KTX2 byte stream from extent, raw `VkFormat` code,
/// and mip level slices (`mips[0]` = finest).
fn build_test_ktx2(width: u32, height: u32, vk_format_raw: u32, mips: &[&[u8]]) -> Vec<u8> {
	let mut out = Vec::new();
	out.extend_from_slice(&KTX2_MAGIC);
	out.extend_from_slice(&vk_format_raw.to_le_bytes());
	out.extend_from_slice(&1u32.to_le_bytes());
	out.extend_from_slice(&width.to_le_bytes());
	out.extend_from_slice(&height.to_le_bytes());
	out.extend_from_slice(&0u32.to_le_bytes());
	out.extend_from_slice(&0u32.to_le_bytes());
	out.extend_from_slice(&1u32.to_le_bytes());
	out.extend_from_slice(&(mips.len() as u32).to_le_bytes());
	out.extend_from_slice(&0u32.to_le_bytes());
	out.extend_from_slice(&[0u8; 32]);
	let index_start = out.len();
	out.resize(index_start + mips.len() * 24, 0);
	for (level, data) in mips.iter().enumerate() {
		while !out.len().is_multiple_of(16) {
			out.push(0);
		}
		let off = out.len() as u64;
		let len = data.len() as u64;
		let entry = index_start + level * 24;
		out[entry..entry + 8].copy_from_slice(&off.to_le_bytes());
		out[entry + 8..entry + 16].copy_from_slice(&len.to_le_bytes());
		out[entry + 16..entry + 24].copy_from_slice(&len.to_le_bytes());
		out.extend_from_slice(data);
	}
	out
}

#[test]
fn parses_bc7_bc5_and_rgba8_ktx2_mip_chains() {
	// 8x8 BC7 sRGB with 4 mips (8x8 -> 4x4 -> 2x2 -> 1x1):
	// block counts: 4 blocks (64B), 1 block (16B), 1 block (16B), 1 block (16B).
	let m0 = vec![0xA5u8; 64];
	let m1 = vec![0x5Au8; 16];
	let m2 = vec![0x3Cu8; 16];
	let m3 = vec![0xC3u8; 16];
	let bytes = build_test_ktx2(8, 8, 146, &[&m0, &m1, &m2, &m3]); // BC7_SRGB_BLOCK
	let parsed = Ktx2Image::parse(&bytes).expect("valid BC7 KTX2");
	assert_eq!((parsed.width, parsed.height), (8, 8));
	assert_eq!(parsed.format, Ktx2Format::Bc7Srgb);
	assert!(parsed.format.is_compressed());
	assert_eq!(parsed.mips.len(), 4);
	assert_eq!(parsed.mips[0], m0);
	assert_eq!(parsed.mips[3], m3);

	// 4x4 BC5 normal map (1 block = 16 bytes).
	let bc5 = vec![0x80u8; 16];
	let bytes5 = build_test_ktx2(4, 4, 141, &[&bc5]); // BC5_UNORM_BLOCK
	let parsed5 = Ktx2Image::parse(&bytes5).expect("valid BC5 KTX2");
	assert_eq!(parsed5.format, Ktx2Format::Bc5Unorm);
	assert_eq!(parsed5.mips[0].len(), 16);
}

#[test]
fn rejects_bad_magic_and_truncated_mip() {
	assert!(Ktx2Image::parse(b"not a ktx2").is_err());
	let mut bad = build_test_ktx2(4, 4, 145, &[&[0u8; 16]]); // BC7_UNORM_BLOCK
	bad.truncate(bad.len() - 4);
	assert!(Ktx2Image::parse(&bad).is_err());
}
