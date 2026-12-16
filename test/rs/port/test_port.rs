//! External contracts for independently portable OA-owned libraries.

#[path = "test_vlm.rs"]
mod vlm;

#[test]
fn vlm_source_has_no_oa_dependencies() {
	let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/rs/port/vlm");
	for entry in std::fs::read_dir(&root).expect("vlm port directory must exist") {
		let path = entry.expect("vlm port entry must be readable").path();
		if path.extension() != Some(std::ffi::OsStr::new("rs")) {
			continue;
		}
		let source = std::fs::read_to_string(&path).expect("vlm port source must be readable");
		assert!(
			!source.contains("crate::"),
			"{} must remain independent of the enclosing oa crate",
			path.display()
		);
	}
}
