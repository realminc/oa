//! SafeTensors host-reader contracts: valid files parse exactly, malformed
//! files fail closed. No GPU work — the reader is a host-side import surface.

use std::path::PathBuf;

fn fixture_dir(tag: &str) -> PathBuf {
	let dir = std::env::temp_dir().join(format!(
		"oa_safetensors_test_{}_{}",
		std::process::id(),
		tag
	));
	std::fs::create_dir_all(&dir).expect("fixture dir");
	dir
}

/// Serialize tensors as a minimal valid SafeTensors file: 8-byte LE header
/// size, JSON header, then concatenated little-endian F32 payloads.
fn write_file(path: &PathBuf, entries: &[(&str, &[usize], &[f32])], metadata: Option<&str>) {
	let mut header = String::from("{");
	let mut first = true;
	if let Some(meta) = metadata {
		header.push_str(&format!("\"__metadata__\":{{{meta}}}"));
		first = false;
	}
	let mut offset = 0_usize;
	let mut payload = Vec::new();
	for (name, shape, values) in entries {
		if !first {
			header.push(',');
		}
		first = false;
		let shape_json = shape
			.iter()
			.map(usize::to_string)
			.collect::<Vec<_>>()
			.join(",");
		let bytes = values.len() * 4;
		header.push_str(&format!(
			"\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_json}],\"data_offsets\":[{offset},{}]}}",
			offset + bytes
		));
		for value in values.iter() {
			payload.extend_from_slice(&value.to_le_bytes());
		}
		offset += bytes;
	}
	header.push('}');
	let header_bytes = header.as_bytes();
	let mut file = Vec::new();
	file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
	file.extend_from_slice(header_bytes);
	file.extend_from_slice(&payload);
	std::fs::write(path, file).expect("write fixture");
}

#[test]
fn valid_file_parses_names_shapes_and_bytes() {
	let dir = fixture_dir("valid");
	let path = dir.join("model.safetensors");
	write_file(
		&path,
		&[
			("weight", &[2, 2], &[1.0, 2.0, 3.0, 4.0]),
			("bias", &[2], &[0.5, -0.5]),
		],
		Some("\"format\":\"pt\""),
	);
	let source = oa::ml::SafeTensorsSource::open(&path).expect("valid file must parse");
	let mut names = source.names().collect::<Vec<_>>();
	names.sort();
	assert_eq!(names, ["bias", "weight"]);
	assert_eq!(source.shape("weight"), Some(&[2_usize, 2][..]));
	assert_eq!(source.shape("bias"), Some(&[2_usize][..]));
	assert_eq!(
		source.metadata().get("format").map(String::as_str),
		Some("pt")
	);
	let bytes = source.f32_bytes("weight").expect("weight bytes");
	let expected = [1.0_f32, 2.0, 3.0, 4.0]
		.iter()
		.flat_map(|value| value.to_le_bytes())
		.collect::<Vec<_>>();
	assert_eq!(bytes, expected.as_slice());
	std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn overlapping_ranges_fail_closed() {
	let dir = fixture_dir("overlap");
	let path = dir.join("overlap.safetensors");
	// Both tensors claim the same payload range.
	let header = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
	let mut file = Vec::new();
	file.extend_from_slice(&(header.len() as u64).to_le_bytes());
	file.extend_from_slice(header.as_bytes());
	file.extend_from_slice(&1.0_f32.to_le_bytes());
	std::fs::write(&path, file).expect("write fixture");
	let error = oa::ml::SafeTensorsSource::open(&path);
	assert!(error.is_err(), "overlapping ranges must be rejected");
	std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn byte_count_mismatch_fails_closed() {
	let dir = fixture_dir("mismatch");
	let path = dir.join("mismatch.safetensors");
	// Shape [2] demands 8 bytes but the range supplies only 4.
	let header = "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}}";
	let mut file = Vec::new();
	file.extend_from_slice(&(header.len() as u64).to_le_bytes());
	file.extend_from_slice(header.as_bytes());
	file.extend_from_slice(&1.0_f32.to_le_bytes());
	std::fs::write(&path, file).expect("write fixture");
	assert!(oa::ml::SafeTensorsSource::open(&path).is_err());
	std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn truncated_header_fails_closed() {
	let dir = fixture_dir("truncated");
	let path = dir.join("truncated.safetensors");
	// Declared header size exceeds the file contents.
	let mut file = Vec::new();
	file.extend_from_slice(&(4096_u64).to_le_bytes());
	file.extend_from_slice(b"{}");
	std::fs::write(&path, file).expect("write fixture");
	assert!(oa::ml::SafeTensorsSource::open(&path).is_err());
	std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn unsupported_dtype_fails_closed() {
	let dir = fixture_dir("dtype");
	let path = dir.join("dtype.safetensors");
	let header = "{\"a\":{\"dtype\":\"F8E4M3\",\"shape\":[1],\"data_offsets\":[0,1]}}";
	let mut file = Vec::new();
	file.extend_from_slice(&(header.len() as u64).to_le_bytes());
	file.extend_from_slice(header.as_bytes());
	file.push(0);
	std::fs::write(&path, file).expect("write fixture");
	assert!(oa::ml::SafeTensorsSource::open(&path).is_err());
	std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn non_f32_tensor_rejects_f32_bytes() {
	let dir = fixture_dir("f64");
	let path = dir.join("f64.safetensors");
	let header = "{\"a\":{\"dtype\":\"F64\",\"shape\":[1],\"data_offsets\":[0,8]}}";
	let mut file = Vec::new();
	file.extend_from_slice(&(header.len() as u64).to_le_bytes());
	file.extend_from_slice(header.as_bytes());
	file.extend_from_slice(&1.0_f64.to_le_bytes());
	std::fs::write(&path, file).expect("write fixture");
	let source = oa::ml::SafeTensorsSource::open(&path).expect("valid f64 file parses");
	assert!(
		source.f32_bytes("a").is_err(),
		"f32_bytes on an F64 tensor must fail rather than reinterpret"
	);
	std::fs::remove_dir_all(&dir).ok();
}
