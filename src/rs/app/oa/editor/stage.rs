//! Authored level document. The viewport consumes its evaluated snapshot.

#[cfg(test)]
#[path = "../../../../../test/rs/app/oa/editor/test_stage.rs"]
mod tests;

use std::{
	fs::{self, File},
	io::{Read, Write},
	path::{Component, Path, PathBuf},
};

use oa::{
	Error, Result, Transform,
	render::{SceneAsset, SceneModel, evaluate_usd_layer, load_usd_preview_stage},
	usd::{
		Stage, UsdLayer, UsdListOp, UsdReference, UsdSpecType, UsdValue, UsdzPackage, emit_usda,
		parse_usda, parse_usdc, unique_prim_name,
	},
	vlm::RotationOrder,
};

const ROOT_LIMIT: u64 = 2 * 1024 * 1024;
const INSPECTION_LIMIT: u64 = 1024 * 1024 * 1024;
const USD_EXTENSIONS: [&str; 4] = ["usd", "usda", "usdc", "usdz"];
const HISTORY_LIMIT: usize = 24;
const PLACEMENT: &str = "oa:levelPlacement";
const TRANSLATE: &str = "xformOp:translate";

pub(super) struct LevelStage {
	path: PathBuf,
	source: RootSource,
	pub(super) layer: UsdLayer,
	revision: u64,
	next_revision: u64,
	saved_revision: Option<u64>,
	undo: Vec<(u64, UsdLayer)>,
	redo: Vec<(u64, UsdLayer)>,
}

enum RootSource {
	Text(Option<String>),
	ReadOnlyLayer,
	Package,
}

pub(super) enum SublayerEdit<'a> {
	Load(&'a str),
	Move { from: usize, to: usize },
	Remove(usize),
}

impl LevelStage {
	pub(super) fn open(path: &Path, create: bool) -> Result<Self> {
		let directory_root;
		let path = if !create && path.is_dir() {
			let stem = path
				.file_name()
				.ok_or_else(|| Error::invalid_argument("Enter the path to a USD root file"))?;
			let mut candidates = USD_EXTENSIONS
				.map(|ext| path.join(stem).with_added_extension(ext))
				.into_iter()
				.filter(|path| path.is_file());
			directory_root = candidates
				.next()
				.filter(|_| candidates.next().is_none())
				.ok_or_else(|| {
					Error::invalid_argument("Enter the path to the USD root file inside the directory")
				})?;
			directory_root.as_path()
		} else {
			path
		};
		if !path.extension().is_some_and(|ext| {
			if create {
				ext.eq_ignore_ascii_case("usda")
			} else {
				USD_EXTENSIONS
					.iter()
					.any(|candidate| ext.eq_ignore_ascii_case(candidate))
			}
		}) {
			return Err(Error::invalid_argument(
				"Create a .usda level or open a .usd, .usda, .usdc, or .usdz file",
			));
		}
		let directory = path
			.parent()
			.filter(|path| !path.as_os_str().is_empty())
			.unwrap_or_else(|| Path::new("."));
		let directory = directory
			.canonicalize()
			.map_err(|error| Error::io("resolve level directory", error))?;
		let path = directory.join(
			path
				.file_name()
				.ok_or_else(|| Error::invalid_argument("Missing level filename"))?,
		);
		let (layer, source) = if create {
			if path.exists() {
				return Err(Error::invalid_argument(
					"Level already exists; use Open Level",
				));
			}
			let mut layer = UsdLayer::new();
			layer
				.pseudo_root_mut()
				.fields
				.insert("defaultPrim".into(), UsdValue::Token("World".into()));
			layer.define_prim("/World", "Xform");
			(layer, RootSource::Text(None))
		} else {
			let bytes = read_bounded(&path, INSPECTION_LIMIT)?;
			if bytes.starts_with(b"PK\x03\x04") {
				let package = UsdzPackage::parse(&bytes)?;
				let root = package.root_bytes();
				let layer = if root.starts_with(b"PXR-USDC") {
					parse_usdc(root)?
				} else {
					parse_usda(root)?
				};
				(layer, RootSource::Package)
			} else if bytes.starts_with(b"PXR-USDC") {
				(parse_usdc(&bytes)?, RootSource::ReadOnlyLayer)
			} else {
				let layer = parse_usda(&bytes)?;
				let source = if bytes.len() as u64 <= ROOT_LIMIT {
					let text = String::from_utf8(bytes)
						.map_err(|_| Error::invalid_argument("USDA text is not UTF-8"))?;
					RootSource::Text(Some(text))
				} else {
					RootSource::ReadOnlyLayer
				};
				(layer, source)
			}
		};
		Ok(Self {
			path,
			source,
			layer,
			revision: 0,
			next_revision: 1,
			saved_revision: (!create).then_some(0),
			undo: Vec::new(),
			redo: Vec::new(),
		})
	}

	pub(super) fn path(&self) -> &Path {
		&self.path
	}

	pub(super) fn is_writable(&self) -> bool {
		matches!(self.source, RootSource::Text(_))
	}

	/// Unpersisted layer edits. Read-only roots count too — their edits only
	/// survive through `save_as` or a flattened export.
	pub(super) fn is_dirty(&self) -> bool {
		self.saved_revision != Some(self.revision)
	}

	/// Whether the root came from a `.usdz` package — only a flattened copy
	/// preserves its content; `save_as` covers text and binary roots.
	pub(super) fn is_package(&self) -> bool {
		matches!(self.source, RootSource::Package)
	}

	/// Save the in-memory layer to a new `.usda` path — the read-only
	/// binary root's route to an editable level, and a plain Save As for
	/// text roots. Overwrites `path`.
	pub(super) fn save_as(&self, path: &Path) -> Result<()> {
		if matches!(self.source, RootSource::Package) {
			return Err(Error::failed_precondition(
				"Package roots can't be saved as a layer — export a flattened copy",
			));
		}
		let Some(dir) = path.parent() else {
			return Err(Error::invalid_argument("Expected a .usda file path"));
		};
		let text = emit_usda(&self.layer)?;
		if text.len() as u64 > ROOT_LIMIT {
			return Err(Error::invalid_argument("Level root exceeds 2 MiB"));
		}
		let mut temp = tempfile::NamedTempFile::new_in(dir)
			.map_err(|error| Error::io("create level temporary file", error))?;
		temp
			.write_all(text.as_bytes())
			.map_err(|error| Error::io("write level", error))?;
		temp
			.persist(path)
			.map_err(|error| Error::io("save level", error.error))?;
		Ok(())
	}

	pub(super) fn sublayers(&self) -> Vec<String> {
		self
			.layer
			.spec("/")
			.and_then(|root| root.field("subLayers"))
			.and_then(UsdValue::as_string_list)
			.unwrap_or_default()
	}

	pub(super) fn can_edit_sublayers(&self) -> bool {
		self.is_writable()
			&& self.layer.spec("/").is_none_or(|root| {
				root.field("subLayerOffsets").is_none()
					&& root
						.field("subLayers")
						.is_none_or(|field| matches!(field, UsdValue::AssetPathArray(_)))
			})
	}

	pub(super) fn edit_sublayers(&self, edit: SublayerEdit<'_>) -> Result<UsdLayer> {
		if !self.can_edit_sublayers() {
			return Err(Error::failed_precondition("This layer stack is read only"));
		}
		let mut paths = self.sublayers();
		match edit {
			SublayerEdit::Load(path) => {
				let file = self.asset_file(path)?;
				if paths
					.iter()
					.any(|other| other == path || self.asset_file(other).is_ok_and(|p| p == file))
				{
					return Err(Error::invalid_argument(
						"This sublayer is already in the stack",
					));
				}
				paths.insert(0, path.to_owned());
			}
			SublayerEdit::Move { from, to } if from < paths.len() && to < paths.len() => {
				let path = paths.remove(from);
				paths.insert(to, path);
			}
			SublayerEdit::Remove(index) if index < paths.len() => {
				paths.remove(index);
			}
			_ => return Err(Error::invalid_argument("No such sublayer")),
		}
		let mut next = self.layer.clone();
		let root = next.pseudo_root_mut();
		if paths.is_empty() {
			root.fields.remove("subLayers");
		} else {
			root
				.fields
				.insert("subLayers".into(), UsdValue::AssetPathArray(paths));
		}
		Ok(next)
	}

	pub(super) fn evaluate(&self, layer: &UsdLayer) -> Result<SceneAsset> {
		if matches!(self.source, RootSource::Package) {
			return load_usd_preview_stage(&self.path);
		}
		for spec in layer.specs.values() {
			if let Some(UsdValue::ListOp(op)) = spec.field("references") {
				for value in op.effective_items() {
					if let UsdValue::Reference(arc) = value
						&& !arc.asset_path.is_empty()
					{
						self.asset_file(&arc.asset_path)?;
					}
				}
			}
		}
		evaluate_usd_layer(layer, &self.path)
	}

	fn directory(&self) -> &Path {
		self
			.path
			.parent()
			.expect("level path has a canonical parent")
	}

	pub(super) fn save(&mut self) -> Result<()> {
		let dirty = self.is_dirty();
		let RootSource::Text(saved) = &mut self.source else {
			return Err(Error::failed_precondition(
				"This USD root is open for inspection only — use Save As or Export",
			));
		};
		if !dirty {
			if let Some(saved) = saved.as_ref()
				&& read_bounded(&self.path, ROOT_LIMIT)? != saved.as_bytes()
			{
				return Err(Error::invalid_argument(
					"The level changed on disk; refusing to overwrite it",
				));
			}
			return Ok(());
		}
		let text = emit_usda(&self.layer)?;
		if text.len() as u64 > ROOT_LIMIT {
			return Err(Error::invalid_argument("Level root exceeds 2 MiB"));
		}
		let mut temp =
			tempfile::NamedTempFile::new_in(self.path.parent().expect("canonical level directory"))
				.map_err(|error| Error::io("create level temporary file", error))?;
		temp
			.write_all(text.as_bytes())
			.map_err(|error| Error::io("write level", error))?;
		if let Some(saved) = saved.as_ref() {
			if read_bounded(&self.path, ROOT_LIMIT)? != saved.as_bytes() {
				return Err(Error::invalid_argument(
					"The level changed on disk; refusing to overwrite it",
				));
			}
			temp.persist(&self.path)
		} else {
			temp.persist_noclobber(&self.path)
		}
		.map_err(|error| Error::io("save level", error.error))?;
		*saved = Some(text);
		self.saved_revision = Some(self.revision);
		Ok(())
	}

	pub(super) fn export_flattened(preview: &SceneModel, path: &Path) -> Result<()> {
		if !path
			.extension()
			.is_some_and(|ext| ext.eq_ignore_ascii_case("usdz"))
		{
			return Err(Error::invalid_argument(
				"Flattened export requires a new .usdz file",
			));
		}
		let parent = path
			.parent()
			.filter(|path| !path.as_os_str().is_empty())
			.unwrap_or_else(|| Path::new("."));
		let temp = tempfile::tempdir_in(parent)
			.map_err(|error| Error::io("create flattened export staging directory", error))?;
		let archive = temp.path().join("flattened.usdz");
		// Export only the stage subtree — the scene may hold other imported
		// content alongside it.
		let scene = preview.scene();
		let stage_root = scene
			.nodes
			.iter()
			.position(|node| scene.stage_root == Some(node.id));
		match stage_root {
			Some(index) => preview.export_usd_selection(&archive, &[index])?,
			None => preview.export_usd(&archive)?,
		}
		fs::hard_link(&archive, path)
			.map_err(|error| Error::io("publish flattened export without overwriting", error))
	}

	pub(super) fn add(
		&self,
		parent: &str,
		name: &str,
		source: Option<(&str, &str)>,
	) -> Result<(UsdLayer, String)> {
		if !self.is_writable() {
			return Err(Error::failed_precondition(
				"This USD root is open for inspection only — use Save As to make it editable",
			));
		}
		let root = parent.is_empty() || parent == "/";
		if !root
			&& !self.layer.spec(parent).is_some_and(|spec| {
				spec.spec_type == UsdSpecType::Prim
					&& spec.field("references").is_none()
					&& spec.field("payload").is_none()
			}) {
			return Err(Error::invalid_argument(
				"Select an authored group as the parent",
			));
		}
		let mut names = self
			.layer
			.prim_children(if root { "/" } else { parent })
			.iter()
			.cloned()
			.collect();
		let name = unique_prim_name(
			name,
			if source.is_some() {
				"Placement"
			} else {
				"Group"
			},
			&mut names,
		);
		let path = format!("{}/{name}", if root { "" } else { parent });
		let mut next = self.layer.clone();
		next.define_prim(&path, "Xform");
		if let Some((asset, target)) = source {
			let arc = self.reference(asset, target)?;
			// Keep placement transforms above the referenced root's own xform ops.
			let reference = next.define_prim(&format!("{path}/Asset"), "");
			reference.fields.remove("typeName");
			reference.fields.insert(
				"references".into(),
				UsdValue::ListOp(UsdListOp {
					prepended_items: vec![UsdValue::Reference(arc)],
					..Default::default()
				}),
			);
			next.create_custom_attribute(&path, PLACEMENT, "bool", UsdValue::Bool(true));
			Self::set_translation(&mut next, &path, [0.0; 3])?;
		}
		Ok((next, path))
	}

	fn reference(&self, asset: &str, target: &str) -> Result<UsdReference> {
		let stage = Stage::open(self.asset_file(asset)?)?;
		let target = if target.is_empty() {
			let name = stage
				.root()
				.and_then(|root| root.field("defaultPrim"))
				.and_then(UsdValue::as_str)
				.ok_or_else(|| {
					Error::invalid_argument("Asset has no defaultPrim; enter a source prim path")
				})?;
			format!("/{}", name.trim_start_matches('/'))
		} else {
			target.to_owned()
		};
		if stage.prim(&target).is_none() {
			return Err(Error::invalid_argument(format!(
				"Asset has no prim at {target}"
			)));
		}
		Ok(UsdReference {
			asset_path: asset.to_owned(),
			prim_path: target,
		})
	}

	fn asset_file(&self, asset: &str) -> Result<PathBuf> {
		let relative = Path::new(asset);
		let relative = relative.strip_prefix(".").unwrap_or(relative);
		if asset.is_empty()
			|| asset.contains(['\\', '@', '\n', '\r'])
			|| relative
				.components()
				.any(|part| !matches!(part, Component::Normal(_)))
			|| !relative
				.extension()
				.and_then(|ext| ext.to_str())
				.is_some_and(|ext| {
					["usd", "usda", "usdc"]
						.iter()
						.any(|candidate| ext.eq_ignore_ascii_case(candidate))
				}) {
			return Err(Error::invalid_argument(
				"Use a USD asset path relative to the level directory",
			));
		}
		let full = self
			.directory()
			.join(relative)
			.canonicalize()
			.map_err(|error| Error::io("resolve referenced USD asset", error))?;
		if !full.starts_with(self.directory()) || full == self.path || !full.is_file() {
			return Err(Error::invalid_argument(
				"Reference must be a different file inside the level directory",
			));
		}
		Ok(full)
	}

	/// Set the placement translation of a root-layer prim. The translate op
	/// composes outermost in parent space — it is prepended to the authored
	/// `xformOpOrder` when missing, updated in place when present.
	pub(super) fn set_translation(layer: &mut UsdLayer, path: &str, value: [f32; 3]) -> Result<()> {
		if layer.spec(path).is_none() || !value.into_iter().all(f32::is_finite) {
			return Err(Error::invalid_argument(
				"Expected a root-layer prim and finite translation",
			));
		}
		layer.create_attribute(
			path,
			TRANSLATE,
			"double3",
			UsdValue::Vec3d(value.map(f64::from)),
		);
		let mut order = layer
			.attr_value(path, "xformOpOrder")
			.and_then(|v| v.as_tokens().map(<[String]>::to_vec))
			.unwrap_or_default();
		if !order.iter().any(|op| op == TRANSLATE) {
			order.insert(0, TRANSLATE.to_owned());
			layer.create_attribute(path, "xformOpOrder", "token[]", UsdValue::TokenArray(order));
		}
		Ok(())
	}

	/// Write the prim's full local transform into the level layer. Stacks
	/// already limited to our translate/rotateXYZ/scale ops update in place;
	/// any other authored stack collapses to a single `xformOp:transform`
	/// matrix carrying the exact composed result.
	pub(super) fn set_transform(layer: &mut UsdLayer, path: &str, t: &Transform) -> Result<()> {
		if layer.spec(path).is_none() || !t.is_finite() {
			return Err(Error::invalid_argument(
				"Expected a root-layer prim and finite transform",
			));
		}
		const OPS: [&str; 3] = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"];
		let order = layer
			.attr_value(path, "xformOpOrder")
			.and_then(|v| v.as_tokens().map(<[String]>::to_vec))
			.unwrap_or_default();
		if order.iter().all(|op| OPS.contains(&op.as_str())) {
			let pos = t.position();
			let rot = t.rotation_degrees(RotationOrder::Xyz);
			let scale = t.scale();
			layer.create_attribute(
				path,
				OPS[0],
				"double3",
				UsdValue::Vec3d([f64::from(pos.x), f64::from(pos.y), f64::from(pos.z)]),
			);
			layer.create_attribute(
				path,
				OPS[1],
				"float3",
				UsdValue::Vec3f([rot.x, rot.y, rot.z]),
			);
			layer.create_attribute(
				path,
				OPS[2],
				"float3",
				UsdValue::Vec3f([scale.x, scale.y, scale.z]),
			);
			layer.create_attribute(
				path,
				"xformOpOrder",
				"token[]",
				UsdValue::TokenArray(OPS.iter().map(|op| (*op).to_owned()).collect()),
			);
		} else {
			let m = t.get_matrix();
			layer.create_attribute(
				path,
				"xformOp:transform",
				"matrix4d",
				UsdValue::Matrix4d(m.m.map(|row| row.map(f64::from))),
			);
			layer.create_attribute(
				path,
				"xformOpOrder",
				"token[]",
				UsdValue::TokenArray(vec!["xformOp:transform".to_owned()]),
			);
		}
		Ok(())
	}

	pub(super) fn commit(&mut self, layer: UsdLayer) {
		self
			.undo
			.push((self.revision, std::mem::replace(&mut self.layer, layer)));
		self.revision = self.next_revision;
		self.next_revision += 1;
		if self.undo.len() > HISTORY_LIMIT {
			self.undo.remove(0);
		}
		self.redo.clear();
	}

	pub(super) fn history_target(&self, redo: bool) -> Option<&UsdLayer> {
		(if redo { &self.redo } else { &self.undo })
			.last()
			.map(|(_, layer)| layer)
	}

	pub(super) fn apply_history(&mut self, redo: bool) {
		let (source, target) = if redo {
			(&mut self.redo, &mut self.undo)
		} else {
			(&mut self.undo, &mut self.redo)
		};
		if let Some((revision, layer)) = source.pop() {
			target.push((self.revision, std::mem::replace(&mut self.layer, layer)));
			self.revision = revision;
		}
	}
}

fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
	let metadata =
		fs::symlink_metadata(path).map_err(|error| Error::io("inspect level root", error))?;
	if !metadata.is_file() || metadata.len() > limit {
		return Err(Error::invalid_argument(format!(
			"Expected a regular level root no larger than {} MiB",
			limit / (1024 * 1024)
		)));
	}
	let mut bytes = Vec::new();
	File::open(path)
		.and_then(|file| file.take(limit + 1).read_to_end(&mut bytes))
		.map_err(|error| Error::io("read level root", error))?;
	if bytes.len() as u64 > limit {
		return Err(Error::invalid_argument(
			"Level root exceeds the file size limit",
		));
	}
	Ok(bytes)
}
