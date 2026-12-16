//! Maya-style scene namespace paths, registry, and rename/merge helpers.
//!
//! Conventions follow Autodesk Maya:
//! - The root namespace is `""` (displayed as `":"`).
//! - Child namespaces are separated by `:` (e.g. `"anim1"`, `"crowd:char1"`).
//! - DAG node names embed their owning namespace as `"<namespace>:<short_name>"`
//!   (e.g. `"anim1:rig"`, `"anim1:pelvis"`, `"crowd:char1:rig"`), while nodes
//!   in the root namespace carry no prefix (`"rig"`).
//! - Explicit empty namespaces created in the Namespace Editor persist in
//!   [`SceneNamespaces`] alongside the active current namespace.

use std::collections::{BTreeSet, HashSet};

use crate::{Error, Result};

use super::Scene;

/// Canonical empty string representing Maya's root namespace (`:`).
pub const ROOT_NAMESPACE: &str = "";

/// Disposition of nodes when deleting a non-root namespace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NamespaceDeleteMode {
	/// Strip the namespace and move contained nodes into the root namespace (`:`).
	MergeWithRoot,
	/// Move contained nodes into the deleted namespace's immediate parent namespace.
	MergeWithParent,
	/// Permanently delete all nodes (and owned skeletons/clips) inside the namespace.
	DeleteContents,
}

/// Split a Maya-style DAG name into `(namespace, short_name)`.
///
/// Examples:
/// - `"anim1:rig"` -> `("anim1", "rig")`
/// - `"crowd:char1:pelvis"` -> `("crowd:char1", "pelvis")`
/// - `"rig"` -> `("", "rig")`
/// - `":rig"` -> `("", "rig")`
pub fn split_namespace(name: &str) -> (&str, &str) {
	let trimmed = name.strip_prefix(':').unwrap_or(name);
	match trimmed.rsplit_once(':') {
		Some((ns, short)) => (ns.trim_matches(':'), short),
		None => (ROOT_NAMESPACE, trimmed),
	}
}

/// Join a normalized namespace path and a local/short name into a DAG node name.
pub fn join_namespace(namespace: &str, local_name: &str) -> String {
	let ns = namespace.trim_matches(':');
	let (_, short) = split_namespace(local_name);
	if ns.is_empty() {
		short.to_owned()
	} else {
		format!("{ns}:{short}")
	}
}

/// Immediate parent namespace of `namespace` (`"a:b"` -> `"a"`, `"a"` -> `""`).
pub fn parent_namespace(namespace: &str) -> &str {
	let ns = namespace.trim_matches(':');
	match ns.rsplit_once(':') {
		Some((parent, _)) => parent,
		None => ROOT_NAMESPACE,
	}
}

/// Leaf segment of `namespace` (`"a:b"` -> `"b"`, `""` -> `":"`).
pub fn short_namespace(namespace: &str) -> &str {
	let ns = namespace.trim_matches(':');
	if ns.is_empty() {
		":"
	} else {
		ns.rsplit_once(':').map_or(ns, |(_, leaf)| leaf)
	}
}

/// Display label with Maya's leading root colon (`""` -> `":"`, `"anim1"` -> `":anim1"`).
pub fn display_namespace(namespace: &str) -> String {
	let ns = namespace.trim_matches(':');
	if ns.is_empty() {
		":".to_owned()
	} else {
		format!(":{ns}")
	}
}

/// Depth of a namespace relative to root (`""` -> `0`, `"anim1"` -> `1`, `"a:b"` -> `2`).
pub fn namespace_depth(namespace: &str) -> usize {
	let ns = namespace.trim_matches(':');
	if ns.is_empty() {
		0
	} else {
		ns.split(':').count()
	}
}

/// True when `namespace` equals `ancestor` or is a nested child of `ancestor`.
pub fn namespace_is_same_or_descendant(namespace: &str, ancestor: &str) -> bool {
	let ns = namespace.trim_matches(':');
	let anc = ancestor.trim_matches(':');
	if anc.is_empty() {
		return true;
	}
	ns == anc || (ns.starts_with(anc) && ns.as_bytes().get(anc.len()) == Some(&b':'))
}

/// Validate and normalize one Maya namespace segment (no `:` allowed).
///
/// # Errors
///
/// Returns an invalid-argument error if the segment is empty or contains
/// characters outside `[A-Za-z0-9_]` or starts with a digit.
pub fn validate_namespace_segment(raw: &str) -> Result<String> {
	let seg = raw.trim();
	if seg.is_empty() {
		return Err(Error::invalid_argument("Namespace name must not be empty"));
	}
	let first = seg.as_bytes()[0];
	if !(first.is_ascii_alphabetic() || first == b'_') {
		return Err(Error::invalid_argument(format!(
			"Namespace '{seg}' must start with a letter or underscore"
		)));
	}
	if !seg.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
		return Err(Error::invalid_argument(format!(
			"Namespace '{seg}' may only contain ASCII letters, digits, and underscores"
		)));
	}
	Ok(seg.to_owned())
}

/// Validate and normalize a full namespace path (empty string or `":"` for root).
///
/// # Errors
///
/// Returns an invalid-argument error if any `:`-separated segment is invalid.
pub fn normalize_namespace(raw: &str) -> Result<String> {
	let trimmed = raw.trim().trim_matches(':');
	if trimmed.is_empty() {
		return Ok(String::new());
	}
	let mut parts = Vec::new();
	for seg in trimmed.split(':') {
		parts.push(validate_namespace_segment(seg)?);
	}
	Ok(parts.join(":"))
}

/// Rewrite a namespace path when `old_prefix` is renamed/moved to `new_prefix`.
/// Returns `None` when `ns` is outside `old_prefix`.
pub fn rewrite_namespace_prefix(ns: &str, old_prefix: &str, new_prefix: &str) -> Option<String> {
	let ns = ns.trim_matches(':');
	let old = old_prefix.trim_matches(':');
	let new = new_prefix.trim_matches(':');
	if old.is_empty() {
		return None;
	}
	if ns == old {
		return Some(new.to_owned());
	}
	let rest = ns.strip_prefix(old)?.strip_prefix(':')?;
	if new.is_empty() {
		Some(rest.to_owned())
	} else {
		Some(format!("{new}:{rest}"))
	}
}

/// Rewrite a DAG node name whose namespace matches `old_prefix` (or a child of it).
pub(crate) fn rewrite_dag_name_namespace(
	name: &str,
	old_prefix: &str,
	new_prefix: &str,
) -> Option<String> {
	let (ns, short) = split_namespace(name);
	let updated_ns = rewrite_namespace_prefix(ns, old_prefix, new_prefix)?;
	Some(join_namespace(&updated_ns, short))
}

/// Pick a unique short name within a namespace without colliding with `existing_shorts`.
pub(crate) fn unique_local_name(existing_shorts: &HashSet<String>, desired: &str) -> String {
	if !existing_shorts.contains(desired) {
		return desired.to_owned();
	}
	// Strip trailing digits so `rig` -> `rig2`, `rig1` -> `rig2`, `group1` -> `group2`.
	let stem = desired.trim_end_matches(|c: char| c.is_ascii_digit());
	let stem = if stem.is_empty() { desired } else { stem };
	for n in 1usize.. {
		let candidate = format!("{stem}{n}");
		if !existing_shorts.contains(&candidate) {
			return candidate;
		}
	}
	format!("{desired}_1")
}

/// Scene-level Maya namespace registry (explicit namespaces + active current namespace).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SceneNamespaces {
	/// Explicitly created or preserved namespaces (excluding root `""`).
	pub explicit: BTreeSet<String>,
	/// Active current namespace (`""` means root `:`).
	pub current: String,
}

impl SceneNamespaces {
	/// Register `ns` and every ancestor namespace (no-op for root `""`).
	pub fn register(&mut self, ns: &str) {
		let mut cur = ns.trim_matches(':');
		while !cur.is_empty() {
			self.explicit.insert(cur.to_owned());
			cur = parent_namespace(cur);
		}
	}

	/// Return all namespaces in hierarchical Maya tree order, starting with root `""`.
	pub fn all_namespaces(&self, scene: &Scene) -> Vec<String> {
		let mut set: BTreeSet<String> = self.explicit.clone();
		if !self.current.is_empty() {
			let mut cur = self.current.as_str();
			while !cur.is_empty() {
				set.insert(cur.to_owned());
				cur = parent_namespace(cur);
			}
		}
		for node in &scene.nodes {
			let (mut ns, _) = split_namespace(&node.name);
			while !ns.is_empty() {
				set.insert(ns.to_owned());
				ns = parent_namespace(ns);
			}
		}
		let mut ordered = Vec::with_capacity(set.len() + 1);
		ordered.push(String::new());
		// Sort hierarchically by namespace segments so children always follow parents.
		let mut rest: Vec<String> = set.into_iter().collect();
		rest.sort_by(|a, b| {
			let sa: Vec<&str> = a.split(':').collect();
			let sb: Vec<&str> = b.split(':').collect();
			for (pa, pb) in sa.iter().zip(sb.iter()) {
				let ord = pa
					.to_lowercase()
					.cmp(&pb.to_lowercase())
					.then_with(|| pa.cmp(pb));
				if ord != std::cmp::Ordering::Equal {
					return ord;
				}
			}
			sa.len().cmp(&sb.len())
		});
		ordered.extend(rest);
		ordered
	}

	/// Whether `ns` exists in this scene (root `""` always exists).
	pub fn contains(&self, scene: &Scene, ns: &str) -> bool {
		let ns = ns.trim_matches(':');
		if ns.is_empty() {
			return true;
		}
		if self.explicit.contains(ns) || self.current == ns {
			return true;
		}
		scene
			.nodes
			.iter()
			.any(|n| namespace_is_same_or_descendant(split_namespace(&n.name).0, ns))
	}

	/// Count scene nodes residing in `ns` (exact match, or including descendant namespaces when `recursive`).
	pub fn node_count(&self, scene: &Scene, ns: &str, recursive: bool) -> usize {
		let target = ns.trim_matches(':');
		scene
			.nodes
			.iter()
			.filter(|n| {
				let node_ns = split_namespace(&n.name).0;
				if recursive {
					namespace_is_same_or_descendant(node_ns, target)
				} else {
					node_ns == target
				}
			})
			.count()
	}

	/// Return the next unused namespace starting from `base` (e.g. `anim1`, `anim2`, …)
	/// under `parent_ns` (`""` for root).
	pub fn next_available(&self, scene: &Scene, parent_ns: &str, base: &str) -> String {
		let parent = parent_ns.trim_matches(':');
		for n in 1usize.. {
			let candidate = if parent.is_empty() {
				format!("{base}{n}")
			} else {
				format!("{parent}:{base}{n}")
			};
			if !self.contains(scene, &candidate) {
				return candidate;
			}
		}
		format!("{base}1")
	}
}
