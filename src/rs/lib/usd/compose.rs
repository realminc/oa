//! Layer composition — the arcs that turn one flat `UsdLayer` into the
//! composed layer the evaluator actually sees.
//!
//! `compose_layer` implements a practical subset of USD strength ordering:
//! sublayers merge weakest→strongest under the root layer, then each prim's
//! `references`/`payload` arcs graft the referenced layer's prim subtree in
//! as the weakest opinion, and `variantSelection` grafts the chosen
//! `variantSet` variant's fields and children into the prim. The result is
//! a single composed layer — references, payloads, sublayers and variant
//! alternates are consumed; the evaluator walks it exactly like a flat file.
//!
//! Asset pulls go through a caller-supplied resolver so the format layer
//! stays filesystem-free: `load_usd` resolves relative paths on disk,
//! `decode_usdz` resolves package entries, and the byte decoders pass an
//! empty resolver (unresolved arcs are left in place, not fabricated).

use std::collections::{HashMap, HashSet, VecDeque};

use crate::{Error, Result};

use super::model::{UsdLayer, UsdListOp, UsdReference, UsdSpec, UsdValue};

/// Resolves an asset path to a parsed (uncomposed) layer. `Ok(None)` means
/// the asset is unreachable in this decode context — arcs that fail to
/// resolve are left on the prim rather than silently composed away.
pub type LayerResolver<'a> = dyn FnMut(&str) -> Result<Option<UsdLayer>> + 'a;

/// Bound on nested arc pulls (reference inside reference inside ...).
const MAX_COMPOSE_DEPTH: usize = 64;

struct Composer<'r, 'a> {
	resolve: &'r mut LayerResolver<'a>,
	/// Asset paths currently being composed (cycle detection).
	loading: HashSet<String>,
	depth: usize,
}

/// Compose `layer` into a flat layer: sublayer merge, then per-prim
/// reference/payload grafting and variant selection.
///
/// # Errors
///
/// Returns an error on reference/payload cycles, nesting deeper than 64
/// levels, or a resolver failure.
pub fn compose_layer(layer: &UsdLayer, resolve: &mut LayerResolver<'_>) -> Result<UsdLayer> {
	let mut c = Composer {
		resolve,
		loading: HashSet::new(),
		depth: 0,
	};
	c.compose(layer)
}

impl<'r, 'a> Composer<'r, 'a> {
	fn compose(&mut self, layer: &UsdLayer) -> Result<UsdLayer> {
		if self.depth >= MAX_COMPOSE_DEPTH {
			return Err(Error::invalid_argument("USD composition depth exceeded"));
		}
		self.depth += 1;
		let result = self.compose_inner(layer);
		self.depth -= 1;
		result
	}

	fn compose_inner(&mut self, layer: &UsdLayer) -> Result<UsdLayer> {
		// 1. Sublayer merge — USD lists subLayers strongest-first.
		let mut specs = layer.specs.clone();
		for sub_path in sublayer_paths(&specs) {
			if !self.loading.insert(sub_path.clone()) {
				return Err(Error::invalid_argument(format!(
					"USD composition cycle on '{sub_path}'"
				)));
			}
			let sub = (self.resolve)(&sub_path)?;
			if let Some(sub_layer) = sub {
				let sub_composed = self.compose(&sub_layer)?;
				merge_specs(&mut specs, &sub_composed.specs);
			}
			self.loading.remove(&sub_path);
		}

		// 2. Per-prim arcs. New grafted prims queue for their own arcs.
		let mut pending: VecDeque<String> = specs
			.keys()
			.filter(|p| !p.contains('.') && !p.contains('{') && **p != "/")
			.cloned()
			.collect();
		let mut visited: HashSet<String> = HashSet::new();
		while let Some(path) = pending.pop_front() {
			if !visited.insert(path.clone()) {
				continue;
			}
			self.graft_arcs(&mut specs, &path)?;
			self.select_variants(&mut specs, &path);
			// Any spec grafted under `path` queues for arc processing.
			let prefix = format!("{path}/");
			let mut added: Vec<String> = specs
				.keys()
				.filter(|p| {
					!p.contains('.') && !p.contains('{') && !visited.contains(*p) && (p.starts_with(&prefix))
				})
				.cloned()
				.collect();
			added.sort();
			for a in added {
				pending.push_back(a);
			}
		}

		// 3. Drop unselected variant scaffolding (`/Prim/{set=sel}` specs).
		specs.retain(|path, _| !path.contains('{'));
		Ok(UsdLayer { specs })
	}

	/// Graft `references` and `payload` arcs at `prim_path` — each arc pulls
	/// the target layer, grafts its prim subtree as the weakest opinion, and
	/// consumes the arc field.
	fn graft_arcs(&mut self, specs: &mut HashMap<String, UsdSpec>, prim_path: &str) -> Result<()> {
		for field in ["references", "payload"] {
			let arcs = spec_arcs(specs.get(prim_path), field);
			if arcs.is_empty() {
				continue;
			}
			let mut resolved_any = false;
			for arc in &arcs {
				let asset = arc.asset_path.clone();
				if asset.is_empty() {
					// Internal reference: `@</Other/Prim>@` — same layer.
					if arc.prim_path.is_empty() {
						continue;
					}
					let src_root = arc.prim_path.clone();
					graft_subtree(specs, &src_root, prim_path, &src_root);
					resolved_any = true;
					continue;
				}
				if !self.loading.insert(asset.clone()) {
					return Err(Error::invalid_argument(format!(
						"USD composition cycle on '{asset}'"
					)));
				}
				let pulled = (self.resolve)(&asset)?;
				if let Some(target_layer) = pulled {
					let target = self.compose(&target_layer)?;
					let src_root = if arc.prim_path.is_empty() {
						default_prim_path(&target)
					} else {
						arc.prim_path.clone()
					};
					if specs_has(&target.specs, &src_root) {
						graft_subtree_owned(specs, &target.specs, &src_root, prim_path);
					}
					resolved_any = true;
				}
				self.loading.remove(&asset);
			}
			if resolved_any && let Some(spec) = specs.get_mut(prim_path) {
				spec.fields.remove(field);
			}
		}
		Ok(())
	}

	/// Apply `variantSelection` at `prim_path`: each set's chosen variant
	/// merges its fields and grafts its children onto the prim (local fields
	/// stay strongest — LIVRPS puts variants above references but below local).
	fn select_variants(&self, specs: &mut HashMap<String, UsdSpec>, prim_path: &str) {
		let Some(spec) = specs.get(prim_path).cloned() else {
			return;
		};
		let sets = set_names(&spec);
		if sets.is_empty() {
			return;
		}
		let selection = spec
			.field("variantSelection")
			.and_then(|v| match v {
				UsdValue::Dictionary(entries) => Some(entries.clone()),
				_ => None,
			})
			.unwrap_or_default();
		for set in &sets {
			let set_spec_path = format!("{prim_path}/{{{set}=}}");
			let sels = specs
				.get(&set_spec_path)
				.and_then(|s| s.field("variantChildren"))
				.and_then(UsdValue::as_string_list)
				.unwrap_or_default();
			let chosen = selection
				.iter()
				.find(|(k, _)| k == set)
				.and_then(|(_, v)| match v {
					UsdValue::String(s) | UsdValue::Token(s) => Some(s.clone()),
					_ => None,
				})
				.or_else(|| sels.first().cloned());
			let Some(sel) = chosen else { continue };
			if sel.is_empty() || !sels.contains(&sel) {
				continue;
			}
			let variant_path = format!("{prim_path}/{{{set}={sel}}}");
			if !specs.contains_key(&variant_path) {
				continue;
			}
			let snapshot = specs_snapshot(specs, &variant_path);
			graft_subtree_owned(specs, &snapshot, &variant_path, prim_path);
		}
		if let Some(spec) = specs.get_mut(prim_path) {
			for f in [
				"variantSetNames",
				"variantSelection",
				"variantSetChildren",
				"variantSets",
				"variants",
			] {
				spec.fields.remove(f);
			}
		}
	}
}

/// `subLayers` on the pseudo-root: list of asset paths, strongest first.
fn sublayer_paths(specs: &HashMap<String, UsdSpec>) -> Vec<String> {
	specs
		.get("/")
		.and_then(|s| s.field("subLayers"))
		.and_then(|v| match v {
			UsdValue::ListOp(op) => Some(
				op.effective_items()
					.into_iter()
					.filter_map(|i| match i {
						UsdValue::String(s) | UsdValue::Token(s) | UsdValue::AssetPath(s) => Some(s.clone()),
						_ => None,
					})
					.collect(),
			),
			_ => v.as_string_list(),
		})
		.unwrap_or_default()
}

/// Reference arcs stored on a spec field — `ListOp` effective items, a
/// `ReferenceArray`, or a single `Reference`.
fn spec_arcs(spec: Option<&UsdSpec>, field: &str) -> Vec<UsdReference> {
	let Some(spec) = spec else { return Vec::new() };
	// A bare `</path>` in an arc field is an internal reference.
	let to_arc = |v: &UsdValue| -> Vec<UsdReference> {
		match v {
			UsdValue::Reference(r) => vec![r.clone()],
			UsdValue::ReferenceArray(rs) => rs.clone(),
			UsdValue::Path(p) => vec![UsdReference {
				asset_path: String::new(),
				prim_path: p.clone(),
			}],
			UsdValue::PathList(ps) => ps
				.iter()
				.map(|p| UsdReference {
					asset_path: String::new(),
					prim_path: p.clone(),
				})
				.collect(),
			_ => Vec::new(),
		}
	};
	match spec.field(field) {
		Some(UsdValue::ListOp(op)) => op.effective_items().into_iter().flat_map(to_arc).collect(),
		Some(other) => to_arc(other),
		None => Vec::new(),
	}
}

/// `variantSetNames` effective list (StringListOp or plain string list).
fn set_names(spec: &UsdSpec) -> Vec<String> {
	match spec.field("variantSetNames") {
		Some(UsdValue::ListOp(op)) => op
			.effective_items()
			.into_iter()
			.filter_map(|v| match v {
				UsdValue::String(s) | UsdValue::Token(s) => Some(s.clone()),
				_ => None,
			})
			.collect(),
		Some(other) => other.as_string_list().unwrap_or_default(),
		None => Vec::new(),
	}
}

/// `defaultPrim` metadata → `/{name}`.
fn default_prim_path(layer: &UsdLayer) -> String {
	layer
		.pseudo_root()
		.and_then(|s| s.field("defaultPrim"))
		.and_then(|v| match v {
			UsdValue::Token(t) | UsdValue::String(t) => Some(t.clone()),
			_ => None,
		})
		.map_or_else(|| "/".to_owned(), |n| format!("/{n}"))
}

fn specs_has(specs: &HashMap<String, UsdSpec>, path: &str) -> bool {
	specs.contains_key(path)
}

fn specs_snapshot(specs: &HashMap<String, UsdSpec>, prefix: &str) -> HashMap<String, UsdSpec> {
	let dotted = format!("{prefix}.");
	let slashed = format!("{prefix}/");
	specs
		.iter()
		.filter(|(p, _)| *p == prefix || p.starts_with(&dotted) || p.starts_with(&slashed))
		.map(|(p, s)| (p.clone(), s.clone()))
		.collect()
}

/// Graft every spec under `src_root` inside `specs` (same map) onto
/// `dest_path` — internal-reference path.
fn graft_subtree(
	specs: &mut HashMap<String, UsdSpec>,
	src_root: &str,
	dest_path: &str,
	src_prefix: &str,
) {
	let snapshot: Vec<(String, UsdSpec)> = specs
		.iter()
		.filter(|(p, _)| {
			**p == src_prefix
				|| p.starts_with(&format!("{src_prefix}."))
				|| p.starts_with(&format!("{src_prefix}/"))
		})
		.map(|(p, s)| (p.clone(), s.clone()))
		.collect();
	graft_specs(specs, &snapshot, src_root, dest_path);
}

/// Graft every spec under `src_root` from a different spec map.
fn graft_subtree_owned(
	dest: &mut HashMap<String, UsdSpec>,
	src: &HashMap<String, UsdSpec>,
	src_root: &str,
	dest_path: &str,
) {
	let dotted = format!("{src_root}.");
	let slashed = format!("{src_root}/");
	let snapshot: Vec<(String, UsdSpec)> = src
		.iter()
		.filter(|(p, _)| **p == src_root || p.starts_with(&dotted) || p.starts_with(&slashed))
		.map(|(p, s)| (p.clone(), s.clone()))
		.collect();
	graft_specs(dest, &snapshot, src_root, dest_path);
}

/// Insert each grafted spec as the weakest opinion: fields a dest spec
/// already holds win; grafted fields only fill gaps. Children/property
/// order lists union, keeping the strongest layer's order first.
fn graft_specs(
	dest: &mut HashMap<String, UsdSpec>,
	grafted: &[(String, UsdSpec)],
	src_root: &str,
	dest_path: &str,
) {
	for (src_path, src_spec) in grafted {
		let suffix = src_path.strip_prefix(src_root).unwrap_or(src_path);
		let dest_spec_path = format!("{dest_path}{suffix}");
		let mut spec = src_spec.clone();
		for name in ["targetPaths", "connectionPaths"] {
			if let Some(value) = spec.fields.get_mut(name) {
				retarget_paths(value, src_root, dest_path);
			}
		}
		match dest.get_mut(&dest_spec_path) {
			Some(existing) => merge_spec(existing, &spec),
			None => {
				dest.insert(dest_spec_path, spec);
			}
		}
	}
}

fn retarget_paths(value: &mut UsdValue, source: &str, destination: &str) {
	let retarget = |path: &mut String| {
		if let Some(suffix) = path.strip_prefix(source)
			&& (suffix.is_empty() || suffix.starts_with(['/', '.']))
		{
			*path = format!("{destination}{suffix}");
		}
	};
	match value {
		UsdValue::Path(path) => retarget(path),
		UsdValue::PathList(paths) => paths.iter_mut().for_each(retarget),
		UsdValue::ListOp(op) => {
			for items in [
				&mut op.explicit_items,
				&mut op.prepended_items,
				&mut op.appended_items,
				&mut op.added_items,
				&mut op.deleted_items,
				&mut op.ordered_items,
			] {
				for item in items {
					if let UsdValue::Path(path) = item {
						retarget(path);
					}
				}
			}
		}
		_ => {}
	}
}

/// Adapt authored asset paths to the disk resolver's stage-root namespace.
pub(crate) fn rebase_disk_layer_assets(mut layer: UsdLayer, asset_path: &str) -> UsdLayer {
	let path = super::usdz::normalize_entry_path(asset_path);
	if let Some((directory, _)) = path.rsplit_once('/')
		&& !directory.is_empty()
	{
		for spec in layer.specs.values_mut() {
			for value in spec.fields.values_mut() {
				rebase_assets(value, directory);
			}
		}
	}
	layer
}

fn rebase_assets(value: &mut UsdValue, directory: &str) {
	let rebase = |path: &mut String| {
		if !path.is_empty() && std::path::Path::new(path).is_relative() {
			*path = format!("{directory}/{path}");
		}
	};
	match value {
		UsdValue::AssetPath(path) => rebase(path),
		UsdValue::AssetPathArray(paths) => paths.iter_mut().for_each(rebase),
		UsdValue::Reference(arc) => rebase(&mut arc.asset_path),
		UsdValue::ReferenceArray(arcs) => {
			for arc in arcs {
				rebase(&mut arc.asset_path);
			}
		}
		UsdValue::ListOp(op) => {
			for items in [
				&mut op.explicit_items,
				&mut op.prepended_items,
				&mut op.appended_items,
				&mut op.added_items,
				&mut op.deleted_items,
				&mut op.ordered_items,
			] {
				for item in items {
					rebase_assets(item, directory);
				}
			}
		}
		UsdValue::Dictionary(entries) => {
			for (_, value) in entries {
				rebase_assets(value, directory);
			}
		}
		UsdValue::TimeSamples(samples) => {
			for (_, value) in samples {
				rebase_assets(value, directory);
			}
		}
		_ => {}
	}
}

/// Merge `weak` under `strong`: `strong`'s fields win per key; list fields
/// (token/string/path lists, listOps, dictionaries) union with strongest
/// order preserved.
fn merge_spec(strong: &mut UsdSpec, weak: &UsdSpec) {
	for (key, weak_val) in &weak.fields {
		match strong.fields.entry(key.clone()) {
			std::collections::hash_map::Entry::Vacant(e) => {
				e.insert(weak_val.clone());
			}
			std::collections::hash_map::Entry::Occupied(mut e) => {
				let merged = merge_field(e.get(), weak_val);
				e.insert(merged);
			}
		}
	}
}

fn merge_field(strong: &UsdValue, weak: &UsdValue) -> UsdValue {
	match (strong, weak) {
		(UsdValue::ListOp(s), UsdValue::ListOp(w)) => {
			// Effective strong items first, then weak items not already listed.
			let s_items: Vec<UsdValue> = s.effective_items().into_iter().cloned().collect();
			let mut out = s_items.clone();
			for v in w.effective_items() {
				if !out.contains(v) {
					out.push(v.clone());
				}
			}
			UsdValue::ListOp(UsdListOp {
				explicit_items: out,
				..UsdListOp::default()
			})
		}
		(
			UsdValue::TokenArray(s) | UsdValue::StringArray(s),
			UsdValue::TokenArray(w) | UsdValue::StringArray(w),
		) => {
			let mut out = s.clone();
			for v in w {
				if !out.contains(v) {
					out.push(v.clone());
				}
			}
			match strong {
				UsdValue::TokenArray(_) => UsdValue::TokenArray(out),
				_ => UsdValue::StringArray(out),
			}
		}
		(UsdValue::PathList(s), UsdValue::PathList(w)) => {
			let mut out = s.clone();
			for v in w {
				if !out.contains(v) {
					out.push(v.clone());
				}
			}
			UsdValue::PathList(out)
		}
		(UsdValue::Dictionary(s), UsdValue::Dictionary(w)) => {
			let mut out = s.clone();
			for (k, v) in w {
				if !out.iter().any(|(ek, _)| ek == k) {
					out.push((k.clone(), v.clone()));
				}
			}
			UsdValue::Dictionary(out)
		}
		_ => strong.clone(),
	}
}

/// Merge a whole spec map under `dest` (sublayer merge).
fn merge_specs(dest: &mut HashMap<String, UsdSpec>, weak: &HashMap<String, UsdSpec>) {
	for (path, wspec) in weak {
		match dest.get_mut(path) {
			Some(existing) => merge_spec(existing, wspec),
			None => {
				dest.insert(path.clone(), wspec.clone());
			}
		}
	}
}
