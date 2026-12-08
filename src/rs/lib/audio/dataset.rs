//! Staged `denoise-v1` dataset pack loading.
//!
//! Corpora are
//! fetched explicitly under `$OA_DATA_DIR/denoise/v1/`, `manifest.json`
//! inventories every staged file with a byte count and content digest, and
//! `splits/*.json` enumerate clip-level membership by identity. Nothing here
//! fetches data; loading resolves only what is already staged.

use std::{
	fs,
	path::{Path, PathBuf},
};

use serde_json::Value;

#[cfg(feature = "crypto")]
use crate::crypto::hash;
use crate::{Error, Result};

/// Content-digest algorithm recorded by pack manifests staged through OA tooling.
pub const PACK_DIGEST_ALGORITHM: &str = "shake256";

/// One staged file's inventory record in `manifest.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenoisePackEntry {
	/// Pack-relative path.
	pub path: String,
	/// Byte count of the staged file.
	pub bytes: u64,
	/// Digest algorithm token (currently `shake256`).
	pub algorithm: String,
	/// Lowercase hex digest of the staged bytes.
	pub digest: String,
}

/// `denoise/v1/manifest.json`: dataset version plus the staged-file inventory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenoisePackManifest {
	/// Dataset version token, for example `denoise-v1`.
	pub version: String,
	/// Every file the pack is expected to contain.
	pub files: Vec<DenoisePackEntry>,
}

/// Clip role inside a split manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenoiseClipKind {
	/// Clean speech target.
	Clean,
	/// Noise material mixed into training/eval pairs.
	Noise,
	/// Room impulse response.
	Rir,
}

/// One enumerated clip in a split manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenoiseClip {
	/// Stable clip id; feeds `AugmentationSample::id`.
	pub id: u64,
	/// Clip role.
	pub kind: DenoiseClipKind,
	/// Pack-relative audio path.
	pub path: String,
	/// Speaker identity for clean clips, when the corpus records one.
	pub speaker: Option<String>,
	/// DEMAND environment for noise clips, when recorded.
	pub environment: Option<String>,
}

/// `splits/<name>.json`: enumerated clip membership for one partition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenoiseSplit {
	/// Split name (`train`, `dev`, `test`, `heldout-noise`).
	pub name: String,
	/// Enumerated members in manifest order.
	pub clips: Vec<DenoiseClip>,
}

/// Resolve the staged `denoise/v1` pack root under `OA_DATA_DIR`.
///
/// # Errors
///
/// Returns an error when `OA_DATA_DIR` is unset or empty.
pub fn pack_root() -> Result<PathBuf> {
	let data_dir = std::env::var_os("OA_DATA_DIR").filter(|value| !value.is_empty());
	data_dir
		.map(|root| PathBuf::from(root).join("denoise").join("v1"))
		.ok_or_else(|| {
			Error::invalid_argument(
				"audio::dataset requires OA_DATA_DIR with an explicitly staged denoise/v1 pack",
			)
		})
}

/// Parse `pack_root/manifest.json` into a [`DenoisePackManifest`].
///
/// # Errors
///
/// Returns an error when the manifest is missing, unreadable, or malformed.
pub fn load_pack_manifest(pack_root: &Path) -> Result<DenoisePackManifest> {
	let json = read_json(&pack_root.join("manifest.json"), "manifest")?;
	let version = json["version"]
		.as_str()
		.ok_or_else(|| malformed("manifest", "version"))?
		.to_owned();
	let files = json["files"]
		.as_array()
		.ok_or_else(|| malformed("manifest", "files"))?
		.iter()
		.map(|entry| {
			Ok(DenoisePackEntry {
				path: entry["path"]
					.as_str()
					.ok_or_else(|| malformed("file", "path"))?
					.to_owned(),
				bytes: entry["bytes"]
					.as_u64()
					.ok_or_else(|| malformed("file", "bytes"))?,
				algorithm: entry["algorithm"]
					.as_str()
					.ok_or_else(|| malformed("file", "algorithm"))?
					.to_owned(),
				digest: entry["digest"]
					.as_str()
					.ok_or_else(|| malformed("file", "digest"))?
					.to_owned(),
			})
		})
		.collect::<Result<Vec<_>>>()?;
	Ok(DenoisePackManifest { version, files })
}

/// Parse `pack_root/splits/<name>.json` into a [`DenoiseSplit`].
///
/// # Errors
///
/// Returns an error when the split file is missing, unreadable, malformed, or
/// records an unrecognized clip kind.
pub fn load_split(pack_root: &Path, name: &str) -> Result<DenoiseSplit> {
	let json = read_json(
		&pack_root.join("splits").join(format!("{name}.json")),
		"split",
	)?;
	let declared = json["split"]
		.as_str()
		.ok_or_else(|| malformed("split", "split"))?;
	if declared != name {
		return Err(Error::invalid_argument(format!(
			"split file {name}.json declares split {declared}"
		)));
	}
	let clips = json["clips"]
		.as_array()
		.ok_or_else(|| malformed("split", "clips"))?
		.iter()
		.map(|clip| {
			let kind = match clip["kind"]
				.as_str()
				.ok_or_else(|| malformed("clip", "kind"))?
			{
				"clean" => DenoiseClipKind::Clean,
				"noise" => DenoiseClipKind::Noise,
				"rir" => DenoiseClipKind::Rir,
				other => {
					return Err(Error::invalid_argument(format!(
						"unrecognized denoise clip kind {other}"
					)));
				}
			};
			Ok(DenoiseClip {
				id: clip["id"].as_u64().ok_or_else(|| malformed("clip", "id"))?,
				kind,
				path: clip["path"]
					.as_str()
					.ok_or_else(|| malformed("clip", "path"))?
					.to_owned(),
				speaker: clip["speaker"].as_str().map(str::to_owned),
				environment: clip["environment"].as_str().map(str::to_owned),
			})
		})
		.collect::<Result<Vec<_>>>()?;
	Ok(DenoiseSplit {
		name: name.to_owned(),
		clips,
	})
}

/// Verify every manifest entry against the staged bytes on disk.
///
/// A pack is rejected on the first missing file, byte-count mismatch,
/// unsupported digest algorithm, or digest mismatch — partial trees are never
/// silently accepted.
///
/// # Errors
///
/// Returns an error describing the first rejected entry.
#[cfg(feature = "crypto")]
pub fn verify_pack(pack_root: &Path, manifest: &DenoisePackManifest) -> Result<()> {
	for entry in &manifest.files {
		if entry.algorithm != PACK_DIGEST_ALGORITHM {
			return Err(Error::invalid_argument(format!(
				"{}: unsupported digest algorithm {}; expected {PACK_DIGEST_ALGORITHM}",
				entry.path, entry.algorithm
			)));
		}
		let bytes = fs::read(pack_root.join(&entry.path)).map_err(|source| {
			if source.kind() == std::io::ErrorKind::NotFound {
				Error::not_found(format!("{}: staged file missing from pack", entry.path))
			} else {
				Error::io("denoise pack file read", source)
			}
		})?;
		if bytes.len() as u64 != entry.bytes {
			return Err(Error::invalid_argument(format!(
				"{}: byte count {} does not match manifest {}",
				entry.path,
				bytes.len(),
				entry.bytes
			)));
		}
		let actual = hash(&bytes).to_hex();
		if actual != entry.digest {
			return Err(Error::invalid_argument(format!(
				"{}: {PACK_DIGEST_ALGORITHM} digest mismatch",
				entry.path
			)));
		}
	}
	Ok(())
}

fn read_json(path: &Path, what: &str) -> Result<Value> {
	let text =
		fs::read_to_string(path).map_err(|error| Error::io("denoise pack manifest read", error))?;
	serde_json::from_str(&text).map_err(|error| {
		Error::invalid_argument(format!("{what} file {} malformed: {error}", path.display()))
	})
}

fn malformed(what: &str, field: &str) -> Error {
	Error::invalid_argument(format!("denoise pack {what} is missing field {field}"))
}
