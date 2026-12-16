//! OpenImageIO EXR import for the model viewport's equirectangular dome.

use std::{
	fs::{self, File},
	io::{BufRead, BufReader, Read},
	path::Path,
	process::Command,
	rc::Rc,
};

use crate::{
	Error, Result,
	runtime::{NativeRgbaImage, RuntimeHandle},
};

pub(super) fn load(runtime: &RuntimeHandle, path: &Path) -> Result<Rc<NativeRgbaImage>> {
	let input = fs::canonicalize(path).map_err(|error| Error::io("open environment EXR", error))?;
	let metadata =
		fs::metadata(&input).map_err(|error| Error::io("inspect environment EXR", error))?;
	if !metadata.is_file()
		|| !input
			.extension()
			.is_some_and(|ext| ext.eq_ignore_ascii_case("exr"))
	{
		return Err(Error::invalid_argument("Environment requires an EXR file"));
	}
	if metadata.len() > 64 * 1024 * 1024 {
		return Err(Error::resource_exhausted("Environment EXR exceeds 64 MiB"));
	}
	let directory = create_decode_tempdir()?;
	let decoded = directory.path().join("environment.pfm");
	let output = Command::new("oiiotool")
		.args(["--wildcardoff", "--noautocc", "--no-autopremult", "-i"])
		.arg(&input)
		.args(["-ch", "R,G,B", "-o"])
		.arg(&decoded)
		.output()
		.map_err(|error| {
			if error.kind() == std::io::ErrorKind::NotFound {
				Error::missing_capability("Install OpenImageIO (oiiotool) to load EXR")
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
	let (width, height, rgba) = decode_pfm(BufReader::new(file))?;
	let storage = runtime.create_storage(&rgba)?;
	runtime.upload_native_hdr_image(&storage, width, height)
}

fn decode_pfm(mut file: impl BufRead) -> Result<(u32, u32, Vec<u8>)> {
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
			"Use a 2:1 dome EXR up to 4096 × 2048",
		));
	}
	if read_header(&mut file)?.trim().parse::<f32>().ok() != Some(-1.0) {
		return Err(invalid());
	}

	let mut row = vec![0; width as usize * 12];
	let mut rgba = vec![0; width as usize * height as usize * 8];
	// PFM scanlines run bottom to top, while the dome's v=0 is the north pole.
	for target in rgba.chunks_exact_mut(width as usize * 8).rev() {
		file
			.read_exact(&mut row)
			.map_err(|error| Error::io("read environment pixels", error))?;
		for (pixel, rgb) in target
			.as_chunks_mut::<8>()
			.0
			.iter_mut()
			.zip(row.as_chunks::<12>().0)
		{
			for (out, channel) in pixel
				.as_chunks_mut::<2>()
				.0
				.iter_mut()
				.zip(rgb.as_chunks::<4>().0)
			{
				let value = f32::from_le_bytes(*channel);
				if !value.is_finite() {
					return Err(invalid());
				}
				out.copy_from_slice(
					&crate::core::F16::from_f32(value.clamp(0.0, 65_504.0))
						.to_bits()
						.to_le_bytes(),
				);
			}
			pixel[6..8].copy_from_slice(&0x3c00_u16.to_le_bytes());
		}
	}
	Ok((width, height, rgba))
}

/// Prefer a disk-backed cache directory for intermediate PFM decode so large
/// uncompressed HDRIs do not fail on small RAM-backed `/tmp` tmpfs mounts.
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
