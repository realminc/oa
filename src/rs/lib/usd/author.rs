//! `UsdLayer` authoring surface — prim/property spec construction with
//! `primChildren`/`properties` order maintenance.
//!
//! These methods are the write-side counterpart to [`parse_usda`] /
//! [`parse_usdc`]: they keep the spec's field map *and* the parent ordering
//! lists consistent so [`emit_usda`] / [`write_usdc`] reproduce authored
//! structure.
//!
//! [`parse_usda`]: crate::usd::parse_usda
//! [`parse_usdc`]: crate::usd::parse_usdc
//! [`emit_usda`]: crate::usd::emit_usda
//! [`write_usdc`]: crate::usd::write_usdc

use std::collections::HashSet;

use super::{UsdLayer, UsdListOp, UsdSpec, UsdSpecType, UsdValue};

impl UsdLayer {
	/// Create (or fetch) a `def` prim spec at `path`, registering its leaf
	/// name in the parent's `primChildren` order list.
	pub fn define_prim(&mut self, path: &str, type_name: &str) -> &mut UsdSpec {
		if let Some((parent, name)) = path.rsplit_once('/') {
			let parent = if parent.is_empty() { "/" } else { parent };
			self.push_token_list(parent, "primChildren", name);
		}
		let spec = self
			.specs
			.entry(path.to_owned())
			.or_insert_with(|| UsdSpec::new(UsdSpecType::Prim));
		spec
			.fields
			.insert("specifier".to_owned(), UsdValue::Token("def".to_owned()));
		spec
			.fields
			.insert("typeName".to_owned(), UsdValue::Token(type_name.to_owned()));
		spec
	}

	/// Create an attribute spec `{prim}.{name}` with `typeName` + `default`
	/// and register it in the prim's `properties` order list.
	pub fn create_attribute(
		&mut self,
		prim_path: &str,
		name: &str,
		type_name: &str,
		default: UsdValue,
	) -> &mut UsdSpec {
		self.push_token_list(prim_path, "properties", name);
		let path = format!("{prim_path}.{name}");
		let spec = self
			.specs
			.entry(path)
			.or_insert_with(|| UsdSpec::new(UsdSpecType::Attribute));
		spec
			.fields
			.insert("typeName".to_owned(), UsdValue::Token(type_name.to_owned()));
		spec.fields.insert("default".to_owned(), default);
		spec
	}

	/// Create a `custom` attribute.
	pub fn create_custom_attribute(
		&mut self,
		prim_path: &str,
		name: &str,
		type_name: &str,
		default: UsdValue,
	) -> &mut UsdSpec {
		let spec = self.create_attribute(prim_path, name, type_name, default);
		spec
			.fields
			.insert("custom".to_owned(), UsdValue::Bool(true));
		spec
	}

	/// Create a relationship spec `{prim}.{name}` with `targetPaths`.
	pub fn create_relationship(
		&mut self,
		prim_path: &str,
		name: &str,
		targets: Vec<String>,
	) -> &mut UsdSpec {
		self.push_token_list(prim_path, "properties", name);
		let path = format!("{prim_path}.{name}");
		let spec = self
			.specs
			.entry(path)
			.or_insert_with(|| UsdSpec::new(UsdSpecType::Relationship));
		spec
			.fields
			.insert("targetPaths".to_owned(), UsdValue::PathList(targets));
		spec
	}

	/// Attribute with `connectionPaths` instead of a value
	/// (`type name.connect`).
	pub fn connect_attribute(
		&mut self,
		prim_path: &str,
		name: &str,
		type_name: &str,
		target: &str,
	) -> &mut UsdSpec {
		self.push_token_list(prim_path, "properties", name);
		let path = format!("{prim_path}.{name}");
		let spec = self
			.specs
			.entry(path)
			.or_insert_with(|| UsdSpec::new(UsdSpecType::Attribute));
		spec
			.fields
			.insert("typeName".to_owned(), UsdValue::Token(type_name.to_owned()));
		spec.fields.insert(
			"connectionPaths".to_owned(),
			UsdValue::PathList(vec![target.to_owned()]),
		);
		spec
	}

	/// Append `name` to a spec's token list field (creating it if absent).
	fn push_token_list(&mut self, prim_path: &str, field: &str, name: &str) {
		let spec = self
			.specs
			.entry(prim_path.to_owned())
			.or_insert_with(|| UsdSpec::new(UsdSpecType::Prim));
		if let UsdValue::TokenArray(list) = spec
			.fields
			.entry(field.to_owned())
			.or_insert_with(|| UsdValue::TokenArray(Vec::new()))
			&& !list.iter().any(|n| n == name)
		{
			list.push(name.to_owned());
		}
	}
}

impl UsdListOp {
	/// `prepend` ListOp with the given items.
	pub fn prepended(items: Vec<UsdValue>) -> Self {
		Self {
			prepended_items: items,
			..Self::default()
		}
	}
}

/// Sanitize `raw` into a valid USD identifier (alphanumeric + underscore,
/// never leading digit), deduplicating against `used` with `_2`, `_3`, ...
/// suffixes. Empty results fall back to `fallback`.
pub fn unique_prim_name(raw: &str, fallback: &str, used: &mut HashSet<String>) -> String {
	let mut base = String::with_capacity(raw.len().max(fallback.len()));
	for ch in raw.chars() {
		if ch.is_ascii_alphanumeric() || ch == '_' {
			base.push(ch);
		} else {
			base.push('_');
		}
	}
	let base = base.trim_matches('_');
	let mut candidate = if base.is_empty() {
		fallback.to_owned()
	} else if base.as_bytes()[0].is_ascii_digit() {
		format!("_{base}")
	} else {
		base.to_owned()
	};
	if used.insert(candidate.clone()) {
		return candidate;
	}
	for suffix in 2usize.. {
		let next = format!("{candidate}_{suffix}");
		if used.insert(next.clone()) {
			candidate = next;
			break;
		}
	}
	candidate
}
