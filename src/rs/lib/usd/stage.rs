//! `Stage` — the public USD facade over a composed [`UsdLayer`].
//!
//! `Stage` is the editing and inspection surface: open a layer from disk or
//! bytes, walk prims and attributes, edit specs, and save back to `.usda`,
//! `.usdc`, or `.usdz`. It composes arcs the same way the render adapter
//! does (sublayers, references, payloads, variant selection) via a
//! filesystem resolver rooted at the layer's directory, so a `Stage` sees
//! the same scene the viewer would.
//!
//! Saving writes the *composed* layer: arcs are flattened (pxr
//! `usdcat -f` semantics), not preserved back onto their source layers.

use std::path::{Component, Path, PathBuf};

use crate::{Error, Result};

use super::{
	UsdLayer, UsdSpec, UsdSpecType, UsdValue,
	compose::{compose_layer, rebase_disk_layer_assets},
	emit_usda, parse_usda, parse_usdc,
	usdc::write_usdc,
	usdz::{UsdzPackage, normalize_entry_path, write_usdz},
};

/// A loaded USD stage: the composed [`UsdLayer`] plus the directory used to
/// resolve sibling assets.
pub struct Stage {
	layer: UsdLayer,
	/// Directory of the layer's own file, if it came from disk.
	base_dir: Option<PathBuf>,
}

impl Stage {
	/// Open a `.usda`, `.usdc`, `.usd`, or `.usdz` file and compose its arcs.
	///
	/// Sibling layers and payloads referenced by `subLayers`, `references`,
	/// and `payload` resolve relative to the file's directory; paths must be
	/// plain relative paths that stay inside that directory (matching the
	/// render adapter's asset policy).
	///
	/// # Errors
	///
	/// Returns an error on I/O failure, unsupported or malformed content, an
	/// escaping asset path, or a composition cycle.
	pub fn open(path: impl AsRef<Path>) -> Result<Self> {
		let path = path.as_ref();
		let bytes = std::fs::read(path).map_err(|error| Error::io("read USD layer", error))?;
		let base = path.parent().unwrap_or_else(|| Path::new("."));
		let root = base
			.canonicalize()
			.map_err(|error| Error::io("USD directory resolve", error))?;
		if bytes.starts_with(b"PK\x03\x04") {
			let pkg = UsdzPackage::parse(&bytes)?;
			let layer = parse_layer(pkg.root_bytes())?;
			let composed = compose_layer(&layer, &mut |asset_path| {
				pkg
					.get(asset_path)
					.map_or(Ok(None), |b| parse_layer(b).map(Some))
			})?;
			return Ok(Self {
				layer: composed,
				base_dir: Some(root),
			});
		}
		let layer = parse_layer(&bytes)?;
		let composed = compose_layer(&layer, &mut |asset_path| {
			resolve_disk_layer(&root, asset_path)
		})?;
		Ok(Self {
			layer: composed,
			base_dir: Some(root),
		})
	}

	/// Open a self-contained layer from bytes (`.usda`, `.usdc`, or `.usdz`
	/// archives; external arcs resolve only inside a package).
	///
	/// # Errors
	///
	/// Returns an error on unsupported or malformed content.
	pub fn open_bytes(bytes: &[u8]) -> Result<Self> {
		if bytes.starts_with(b"PK\x03\x04") {
			let pkg = UsdzPackage::parse(bytes)?;
			let layer = parse_layer(pkg.root_bytes())?;
			let composed = compose_layer(&layer, &mut |asset_path| {
				pkg
					.get(asset_path)
					.map_or(Ok(None), |b| parse_layer(b).map(Some))
			})?;
			return Ok(Self {
				layer: composed,
				base_dir: None,
			});
		}
		let layer = parse_layer(bytes)?;
		let composed = compose_layer(&layer, &mut |_| Ok(None))?;
		Ok(Self {
			layer: composed,
			base_dir: None,
		})
	}

	/// Create an empty stage for authoring (pseudo-root only).
	pub fn new() -> Self {
		Self {
			layer: UsdLayer::default(),
			base_dir: None,
		}
	}

	/// Serialize the stage back to a file. `.usda`/`.usd` write text,
	/// `.usdc`/`.usdb` write `PXR-USDC` crate binary, and `.usdz` writes a
	/// stored, 64-byte-aligned archive with `scene.usdc` as the root entry.
	///
	/// # Errors
	///
	/// Returns an error on serialization or filesystem failure.
	pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
		let path = path.as_ref();
		if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
			std::fs::create_dir_all(parent)
				.map_err(|error| Error::io("create USD save directory", error))?;
		}
		let bytes = self.save_bytes(path.extension().and_then(|e| e.to_str()).unwrap_or("usda"))?;
		std::fs::write(path, bytes).map_err(|error| Error::io("write USD file", error))
	}

	/// Serialize to in-memory bytes for the given format extension
	/// (`"usdz"`, `"usdc"`/`"usdb"`, or usda text for anything else).
	///
	/// # Errors
	///
	/// Returns an error on serialization failure.
	pub fn save_bytes(&self, format: &str) -> Result<Vec<u8>> {
		match format.to_ascii_lowercase().as_str() {
			"usdz" => {
				let entries = vec![("scene.usdc".to_owned(), write_usdc(&self.layer)?)];
				write_usdz(&entries)
			}
			"usdc" | "usdb" => write_usdc(&self.layer),
			_ => Ok(emit_usda(&self.layer)?.into_bytes()),
		}
	}

	/// The prim at `path` (`"/World/Chair"`), if present.
	pub fn prim(&self, path: &str) -> Option<Prim<'_>> {
		let spec = self.layer.spec(path)?;
		if spec.spec_type != UsdSpecType::Prim {
			return None;
		}
		Some(Prim {
			layer: &self.layer,
			path: path.to_owned(),
		})
	}

	/// All prim paths in composed order (root children first, depth-first).
	pub fn prim_paths(&self) -> Vec<String> {
		let mut out = Vec::new();
		let mut stack: Vec<String> = self
			.layer
			.prim_children("/")
			.iter()
			.map(|c| format!("/{c}"))
			.collect();
		stack.reverse();
		while let Some(path) = stack.pop() {
			out.push(path.clone());
			let mut kids: Vec<String> = self
				.layer
				.prim_children(&path)
				.iter()
				.map(|c| format!("{path}/{c}"))
				.collect();
			kids.reverse();
			stack.extend(kids);
		}
		out
	}

	/// Mutable access to a prim's spec for authoring (fields map 1:1 onto
	/// usda metadata; children/property order comes from `primChildren` /
	/// `properties` token lists on the spec).
	pub fn prim_mut(&mut self, path: &str) -> Option<&mut UsdSpec> {
		self.layer.specs.get_mut(path)
	}

	/// The pseudo-root spec (layer metadata: `defaultPrim`, `upAxis`, ...).
	pub fn root(&self) -> Option<&UsdSpec> {
		self.layer.pseudo_root()
	}

	/// Layer directory used for asset resolution on `open`, if any.
	pub fn base_dir(&self) -> Option<&Path> {
		self.base_dir.as_deref()
	}

	/// Underlying composed layer (spec-level access for tools that already
	/// speak `UsdSpec`/`UsdValue`).
	pub fn layer(&self) -> &UsdLayer {
		&self.layer
	}

	/// Mutable composed layer for tools performing structural edits.
	pub fn layer_mut(&mut self) -> &mut UsdLayer {
		&mut self.layer
	}
}

impl Default for Stage {
	fn default() -> Self {
		Self::new()
	}
}

/// Read-only view of a prim on a [`Stage`].
pub struct Prim<'a> {
	layer: &'a UsdLayer,
	path: String,
}

impl<'a> Prim<'a> {
	/// Full namespaced path (`/World/Chair`).
	pub fn path(&self) -> &str {
		&self.path
	}

	/// The prim's leaf name (`"Chair"`).
	pub fn name(&self) -> &str {
		self.path.rsplit('/').next().unwrap_or(self.path.as_str())
	}

	/// Prim type (`"Mesh"`, `"Xform"`, ...) or empty when untyped.
	pub fn type_name(&self) -> &str {
		self
			.spec()
			.and_then(|s| s.field("typeName"))
			.and_then(UsdValue::as_str)
			.unwrap_or("")
	}

	/// `def` | `over` | `class` (default `def` when unspecified).
	pub fn specifier(&self) -> &str {
		self
			.spec()
			.and_then(|s| s.field("specifier"))
			.and_then(UsdValue::as_str)
			.unwrap_or("def")
	}

	/// Child prim names in authored order.
	pub fn children(&self) -> &[String] {
		self.layer.prim_children(&self.path)
	}

	/// Property names in authored order.
	pub fn properties(&self) -> &[String] {
		self.layer.properties(&self.path)
	}

	/// An attribute's static value by name (`default`, falling back to the
	/// first time sample). Returns `None` for relationships — use
	/// [`Prim::targets`] — or when the property is absent.
	pub fn attribute(&self, name: &str) -> Option<&'a UsdValue> {
		self
			.layer
			.property(&self.path, name)
			.and_then(UsdSpec::static_value)
	}

	/// A relationship's target prim paths by name (`targetPaths`).
	pub fn targets(&self, name: &str) -> Option<Vec<String>> {
		self
			.layer
			.property(&self.path, name)
			.and_then(|s| s.field("targetPaths"))
			.and_then(UsdValue::as_path_list)
	}

	fn spec(&self) -> Option<&'a UsdSpec> {
		self.layer.spec(&self.path)
	}
}

fn parse_layer(bytes: &[u8]) -> Result<UsdLayer> {
	if bytes.starts_with(b"PXR-USDC") {
		parse_usdc(bytes)
	} else {
		parse_usda(bytes)
	}
}

fn resolve_disk_layer(root: &Path, asset_path: &str) -> Result<Option<UsdLayer>> {
	let rel = PathBuf::from(normalize_entry_path(asset_path));
	if rel.as_os_str().is_empty() || rel.components().any(|c| !matches!(c, Component::Normal(_))) {
		return Err(Error::invalid_argument(
			"USD: asset path must be a plain relative path",
		));
	}
	let resolved = root.join(rel);
	let Ok(canonical) = resolved.canonicalize() else {
		return Ok(None);
	};
	if !canonical.starts_with(root) {
		return Err(Error::invalid_argument(
			"USD: asset path escapes the layer directory",
		));
	}
	let bytes = std::fs::read(&canonical).map_err(|error| Error::io("read USD asset", error))?;
	Ok(Some(rebase_disk_layer_assets(
		parse_layer(&bytes)?,
		asset_path,
	)))
}
