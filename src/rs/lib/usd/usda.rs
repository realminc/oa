//! Pure-Rust OpenUSD ASCII (`#usda 1.0`) layer parser.

use crate::{Error, Result};

use super::model::{ListOpKind, UsdLayer, UsdListOp, UsdReference, UsdSpec, UsdSpecType, UsdValue};

/// Expand a parsed list value into per-element `ListOp` items.
fn list_items(val: UsdValue) -> Vec<UsdValue> {
	let wrap = |v: Vec<String>, f: fn(String) -> UsdValue| v.into_iter().map(f).collect();
	match val {
		UsdValue::TokenArray(v) => wrap(v, UsdValue::Token),
		UsdValue::StringArray(v) => wrap(v, UsdValue::String),
		UsdValue::AssetPathArray(v) => wrap(v, UsdValue::AssetPath),
		UsdValue::PathList(v) => wrap(v, UsdValue::Path),
		UsdValue::IntArray(v) => v.into_iter().map(UsdValue::Int).collect(),
		UsdValue::FloatArray(v) => v.into_iter().map(UsdValue::Float).collect(),
		UsdValue::ReferenceArray(v) => v.into_iter().map(UsdValue::Reference).collect(),
		other => vec![other],
	}
}

/// Wrap an unqualified authored list into an explicit `ListOp`.
fn list_op_from(val: UsdValue) -> UsdListOp {
	UsdListOp {
		explicit_items: list_items(val),
		..UsdListOp::default()
	}
}

/// Parse a UTF-8 `#usda 1.0` text layer into a [`UsdLayer`].
///
/// # Errors
///
/// Returns an error on non-UTF-8 input, malformed syntax, or unbalanced
/// delimiters.
pub fn parse_usda(bytes: &[u8]) -> Result<UsdLayer> {
	let text = std::str::from_utf8(bytes).map_err(|_| err("USDA file is not valid UTF-8"))?;
	let parser = Parser::new(text);
	parser.parse_layer()
}

struct Parser<'a> {
	src: &'a str,
	pos: usize,
	layer: UsdLayer,
}

impl<'a> Parser<'a> {
	fn new(src: &'a str) -> Self {
		let mut layer = UsdLayer::default();
		layer
			.specs
			.insert("/".to_owned(), UsdSpec::new(UsdSpecType::PseudoRoot));
		Self { src, pos: 0, layer }
	}

	fn rest(&self) -> &'a str {
		&self.src[self.pos..]
	}

	fn peek(&self) -> Option<u8> {
		self.src.as_bytes().get(self.pos).copied()
	}

	fn skip_ws(&mut self) {
		let bytes = self.src.as_bytes();
		while self.pos < bytes.len() {
			match bytes[self.pos] {
				b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
				b'#' => {
					while self.pos < bytes.len() && bytes[self.pos] != b'\n' {
						self.pos += 1;
					}
				}
				b'/' if bytes.get(self.pos + 1) == Some(&b'/') => {
					while self.pos < bytes.len() && bytes[self.pos] != b'\n' {
						self.pos += 1;
					}
				}
				b'/' if bytes.get(self.pos + 1) == Some(&b'*') => {
					self.pos += 2;
					while self.pos + 1 < bytes.len()
						&& !(bytes[self.pos] == b'*' && bytes[self.pos + 1] == b'/')
					{
						self.pos += 1;
					}
					self.pos = (self.pos + 2).min(bytes.len());
				}
				_ => break,
			}
		}
	}

	fn consume(&mut self, ch: u8) -> bool {
		self.skip_ws();
		if self.peek() == Some(ch) {
			self.pos += 1;
			true
		} else {
			false
		}
	}

	fn expect(&mut self, ch: u8) -> Result<()> {
		if self.consume(ch) {
			Ok(())
		} else {
			Err(err(&format!(
				"USDA expected '{}' near byte {}",
				ch as char, self.pos
			)))
		}
	}

	fn parse_ident(&mut self) -> Result<String> {
		self.skip_ws();
		let start = self.pos;
		let bytes = self.src.as_bytes();
		while self.pos < bytes.len() {
			let b = bytes[self.pos];
			if b.is_ascii_alphanumeric() || matches!(b, b'_' | b':' | b'.' | b'-') {
				self.pos += 1;
			} else {
				break;
			}
		}
		if self.pos == start {
			return Err(err(&format!("USDA expected identifier at byte {start}")));
		}
		Ok(self.src[start..self.pos].to_owned())
	}

	fn parse_string(&mut self) -> Result<String> {
		self.skip_ws();
		let bytes = self.src.as_bytes();
		let Some(&quote) = bytes.get(self.pos) else {
			return Err(err("USDA unexpected EOF in string"));
		};
		if quote != b'"' && quote != b'\'' {
			return Err(err("USDA expected quoted string"));
		}
		// Handle triple-quoted multiline strings.
		if bytes.get(self.pos + 1) == Some(&quote) && bytes.get(self.pos + 2) == Some(&quote) {
			self.pos += 3;
			let start = self.pos;
			while self.pos + 2 < bytes.len() {
				if bytes[self.pos] == quote && bytes[self.pos + 1] == quote && bytes[self.pos + 2] == quote
				{
					let out = self.src[start..self.pos].to_owned();
					self.pos += 3;
					return Ok(out);
				}
				self.pos += 1;
			}
			return Err(err("USDA unterminated triple-quoted string"));
		}
		self.pos += 1;
		let mut out = String::new();
		while self.pos < bytes.len() {
			let b = bytes[self.pos];
			self.pos += 1;
			if b == quote {
				return Ok(out);
			}
			if b == b'\\' {
				let esc = *bytes
					.get(self.pos)
					.ok_or_else(|| err("USDA EOF in escape"))?;
				self.pos += 1;
				match esc {
					b'n' => out.push('\n'),
					b't' => out.push('\t'),
					b'r' => out.push('\r'),
					other => out.push(other as char),
				}
			} else {
				out.push(b as char);
			}
		}
		Err(err("USDA unterminated string"))
	}

	fn parse_asset_path(&mut self) -> Result<String> {
		self.skip_ws();
		let bytes = self.src.as_bytes();
		let triple = bytes.get(self.pos..self.pos + 3) == Some(b"@@@");
		if triple {
			self.pos += 3;
			let start = self.pos;
			while self.pos + 2 < bytes.len() {
				if &bytes[self.pos..self.pos + 3] == b"@@@" {
					let out = self.src[start..self.pos].to_owned();
					self.pos += 3;
					return Ok(out);
				}
				self.pos += 1;
			}
			return Err(err("USDA unterminated @@@ asset path"));
		}
		self.expect(b'@')?;
		let start = self.pos;
		while self.pos < bytes.len() && bytes[self.pos] != b'@' {
			self.pos += 1;
		}
		if self.pos >= bytes.len() {
			return Err(err("USDA unterminated @ asset path"));
		}
		let out = self.src[start..self.pos].to_owned();
		self.pos += 1;
		Ok(out)
	}

	fn parse_sdf_path(&mut self) -> Result<String> {
		self.expect(b'<')?;
		let start = self.pos;
		let bytes = self.src.as_bytes();
		while self.pos < bytes.len() && bytes[self.pos] != b'>' {
			self.pos += 1;
		}
		if self.pos >= bytes.len() {
			return Err(err("USDA unterminated <SdfPath>"));
		}
		let out = self.src[start..self.pos].trim().to_owned();
		self.pos += 1;
		Ok(out)
	}

	fn parse_number(&mut self) -> Result<f64> {
		self.skip_ws();
		let start = self.pos;
		let bytes = self.src.as_bytes();
		while self.pos < bytes.len() {
			let b = bytes[self.pos];
			if b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'e' | b'E') {
				self.pos += 1;
			} else {
				break;
			}
		}
		let token = &self.src[start..self.pos];
		token
			.parse::<f64>()
			.map_err(|_| err(&format!("USDA invalid number '{token}'")))
	}

	fn parse_layer(mut self) -> Result<UsdLayer> {
		self.skip_ws();
		// Optional layer metadata block `( ... )`
		if self.peek() == Some(b'(') {
			self.parse_metadata_block("/")?;
		}
		let mut root_children = Vec::new();
		loop {
			self.skip_ws();
			if self.pos >= self.src.len() {
				break;
			}
			if let Some(child) = self.parse_prim("/")? {
				root_children.push(child);
			}
		}
		if let Some(root) = self.layer.specs.get_mut("/") {
			root.fields.insert(
				"primChildren".to_owned(),
				UsdValue::TokenArray(root_children),
			);
		}
		Ok(self.layer)
	}

	fn parse_metadata_block(&mut self, spec_path: &str) -> Result<()> {
		self.expect(b'(')?;
		loop {
			self.skip_ws();
			if self.consume(b')') {
				break;
			}
			// Bare doc strings become the `documentation` field.
			if matches!(self.peek(), Some(b'"' | b'\'')) {
				let doc = self.parse_string()?;
				if let Some(spec) = self.layer.specs.get_mut(spec_path) {
					spec
						.fields
						.insert("documentation".to_owned(), UsdValue::String(doc));
				}
				continue;
			}
			// Optional list-op and `custom` prefixes
			// (`prepend`, `append`, `add`, `delete`, `ordered`, `custom`).
			let mut tok = self.parse_ident()?;
			let mut op = ListOpKind::None;
			let mut is_custom = false;
			loop {
				match tok.as_str() {
					"custom" => is_custom = true,
					"prepend" => op = ListOpKind::Prepend,
					"append" => op = ListOpKind::Append,
					"add" => op = ListOpKind::Add,
					"delete" => op = ListOpKind::Delete,
					"ordered" => op = ListOpKind::Ordered,
					_ => break,
				}
				tok = self.parse_ident()?;
			}
			// `custom` entries carry a type before the key
			// (`custom double slider = 1.0`); bare `key = value` does not.
			self.skip_ws();
			let (type_hint, key) = if self.peek() == Some(b'=') {
				(None, tok)
			} else {
				(Some(tok), self.parse_ident()?)
			};
			if !self.consume(b'=') {
				// Skip stray tokens/metadata flags.
				let _ = self.consume(b';');
				continue;
			}
			let val = self.parse_generic_value(type_hint.as_deref())?;
			self.insert_metadata_field(spec_path, &key, val, op, is_custom);
			let _ = self.consume(b';');
		}
		Ok(())
	}

	fn insert_metadata_field(
		&mut self,
		spec_path: &str,
		key: &str,
		val: UsdValue,
		op: ListOpKind,
		is_custom: bool,
	) {
		// Canonical pxr field names for variant metadata.
		let key = match key {
			"variants" => "variantSelection",
			"variantSets" => "variantSetNames",
			other => other,
		};
		let Some(spec) = self.layer.specs.get_mut(spec_path) else {
			return;
		};
		let val = if matches!(key, "references" | "payload") {
			match val {
				UsdValue::AssetPath(asset_path) => UsdValue::Reference(UsdReference {
					asset_path,
					prim_path: String::new(),
				}),
				UsdValue::AssetPathArray(paths) => UsdValue::ReferenceArray(
					paths
						.into_iter()
						.map(|asset_path| UsdReference {
							asset_path,
							prim_path: String::new(),
						})
						.collect(),
				),
				val => val,
			}
		} else {
			val
		};
		if is_custom {
			let entry = spec
				.fields
				.entry("customData".to_owned())
				.or_insert_with(|| UsdValue::Dictionary(Vec::new()));
			if let UsdValue::Dictionary(entries) = entry {
				entries.retain(|(k, _)| k != key);
				entries.push((key.to_owned(), val));
			}
			return;
		}
		if matches!(op, ListOpKind::None) {
			// Reference arcs normalize to a ListOp so `payload`/`references`
			// keep their list-edit shape for later composition work.
			if matches!(val, UsdValue::Reference(_) | UsdValue::ReferenceArray(_)) {
				spec
					.fields
					.insert(key.to_owned(), UsdValue::ListOp(list_op_from(val)));
				return;
			}
			spec.fields.insert(key.to_owned(), val);
			return;
		}
		let entry = spec
			.fields
			.entry(key.to_owned())
			.or_insert_with(|| UsdValue::ListOp(UsdListOp::default()));
		if let UsdValue::ListOp(list) = entry {
			list.slot_mut(op).extend(list_items(val));
		}
	}

	fn parse_prim(&mut self, parent_path: &str) -> Result<Option<String>> {
		let specifier = self.parse_ident()?;
		if !matches!(specifier.as_str(), "def" | "over" | "class") {
			return Err(err(&format!(
				"USDA unexpected token '{specifier}' at prim level"
			)));
		}
		self.skip_ws();
		let (type_name, name) = if matches!(self.peek(), Some(b'"' | b'\'')) {
			(String::new(), self.parse_string()?)
		} else {
			let t = self.parse_ident()?;
			let n = self.parse_string()?;
			(t, n)
		};
		let prim_path = if parent_path == "/" {
			format!("/{name}")
		} else {
			format!("{parent_path}/{name}")
		};
		let mut spec = UsdSpec::new(UsdSpecType::Prim);
		spec
			.fields
			.insert("specifier".to_owned(), UsdValue::Token(specifier));
		if !type_name.is_empty() {
			spec
				.fields
				.insert("typeName".to_owned(), UsdValue::Token(type_name));
		}
		self.layer.specs.insert(prim_path.clone(), spec);

		self.skip_ws();
		if self.peek() == Some(b'(') {
			self.parse_metadata_block(&prim_path)?;
		}
		self.expect(b'{')?;
		self.parse_prim_body(&prim_path)?;
		Ok(Some(name))
	}

	/// Parse prim-body statements — nested prims, properties, and
	/// `variantSet` blocks — under `prim_path`, recording `primChildren` and
	/// `properties` order fields on that spec. Shared by prim bodies and
	/// variant contents.
	fn parse_prim_body(&mut self, prim_path: &str) -> Result<()> {
		let mut children = Vec::new();
		let mut props = Vec::new();
		loop {
			self.skip_ws();
			if self.consume(b'}') {
				break;
			}
			if self.pos >= self.src.len() {
				return Err(err("USDA unterminated prim block"));
			}
			if self.starts_with_keyword("variantSet") {
				self.parse_variant_set(prim_path)?;
				continue;
			}
			// Check for nested prim (`def`/`over`/`class`).
			if self.starts_with_keyword("def")
				|| self.starts_with_keyword("over")
				|| self.starts_with_keyword("class")
			{
				if let Some(child) = self.parse_prim(prim_path)? {
					children.push(child);
				}
				continue;
			}
			if let Some(prop) = self.parse_property(prim_path)?
				&& !props.contains(&prop)
			{
				props.push(prop);
			}
		}
		if let Some(prim) = self.layer.specs.get_mut(prim_path) {
			if !children.is_empty() {
				prim
					.fields
					.insert("primChildren".to_owned(), UsdValue::TokenArray(children));
			}
			if !props.is_empty() {
				prim
					.fields
					.insert("properties".to_owned(), UsdValue::TokenArray(props));
			}
		}
		Ok(())
	}

	/// Parse `variantSet "set" = { "sel" { ... } }` inside a prim body.
	/// Variant contents become specs at canonical selection paths
	/// (`/Prim{set=sel}/Child`); each variant also gets a `Variant` spec at
	/// `/Prim{set=sel}` and the set a `VariantSet` spec at `/Prim{set}`.
	fn parse_variant_set(&mut self, prim_path: &str) -> Result<()> {
		let _ = self.parse_ident()?; // `variantSet`
		let set_name = self.parse_string()?;
		self.expect(b'=')?;
		self.expect(b'{')?;
		let vset_path = format!("{prim_path}/{{{set_name}=}}");
		self
			.layer
			.specs
			.entry(vset_path.clone())
			.or_insert_with(|| UsdSpec::new(UsdSpecType::VariantSet));
		let mut variants = Vec::new();
		loop {
			self.skip_ws();
			if self.consume(b'}') {
				break;
			}
			if self.pos >= self.src.len() {
				return Err(err("USDA unterminated variantSet block"));
			}
			let sel = self.parse_string()?;
			variants.push(sel.clone());
			let vpath = format!("{prim_path}/{{{set_name}={sel}}}");
			self
				.layer
				.specs
				.insert(vpath.clone(), UsdSpec::new(UsdSpecType::Variant));
			self.expect(b'{')?;
			self.parse_prim_body(&vpath)?;
		}
		if let Some(spec) = self.layer.specs.get_mut(&vset_path) {
			spec
				.fields
				.insert("variantChildren".to_owned(), UsdValue::TokenArray(variants));
		}
		Ok(())
	}

	fn starts_with_keyword(&self, kw: &str) -> bool {
		let r = self.rest();
		r.starts_with(kw)
			&& r
				.as_bytes()
				.get(kw.len())
				.is_some_and(|b| b.is_ascii_whitespace())
	}

	fn parse_property(&mut self, prim_path: &str) -> Result<Option<String>> {
		// Optional qualifiers: `custom`, `uniform`, `varying`, and list-edit
		// ops (`prepend`, `append`, `add`, `delete`, `ordered`).
		let mut is_rel = false;
		let mut is_custom = false;
		let mut variability: Option<String> = None;
		let mut op = ListOpKind::None;
		let mut type_name = String::new();
		loop {
			let tok = self.parse_ident()?;
			match tok.as_str() {
				"custom" => is_custom = true,
				"uniform" => variability = Some("uniform".to_owned()),
				"varying" => variability = Some("varying".to_owned()),
				"prepend" => op = ListOpKind::Prepend,
				"append" => op = ListOpKind::Append,
				"add" => op = ListOpKind::Add,
				"delete" => op = ListOpKind::Delete,
				"ordered" => op = ListOpKind::Ordered,
				"rel" => {
					is_rel = true;
					break;
				}
				_ => {
					type_name = tok;
					// Handle `[]` array suffix on type name.
					self.skip_ws();
					if self.rest().starts_with("[]") {
						self.pos += 2;
						type_name.push_str("[]");
					}
					break;
				}
			}
		}
		let raw_name = self.parse_ident()?;
		// Split optional `.connect` or `.timeSamples` suffix.
		let (prop_name, suffix) = if let Some(base) = raw_name.strip_suffix(".connect") {
			(base.to_owned(), Some("connect"))
		} else if let Some(base) = raw_name.strip_suffix(".timeSamples") {
			(base.to_owned(), Some("timeSamples"))
		} else {
			(raw_name, None)
		};
		let prop_path = format!("{prim_path}.{prop_name}");
		let spec = self
			.layer
			.specs
			.entry(prop_path.clone())
			.or_insert_with(|| {
				UsdSpec::new(if is_rel {
					UsdSpecType::Relationship
				} else {
					UsdSpecType::Attribute
				})
			});
		if !type_name.is_empty() {
			spec
				.fields
				.insert("typeName".to_owned(), UsdValue::Token(type_name.clone()));
		}
		if is_custom {
			spec
				.fields
				.insert("custom".to_owned(), UsdValue::Bool(true));
		}
		if let Some(var) = variability {
			spec
				.fields
				.insert("variability".to_owned(), UsdValue::Token(var));
		}

		if self.consume(b'=') {
			let (field, val) = match suffix {
				Some("connect") => (
					"connectionPaths",
					UsdValue::PathList(self.parse_path_list()?),
				),
				Some("timeSamples") => (
					"timeSamples",
					UsdValue::TimeSamples(self.parse_time_samples(&type_name)?),
				),
				_ if is_rel => ("targetPaths", UsdValue::PathList(self.parse_path_list()?)),
				_ => ("default", self.parse_generic_value(Some(&type_name))?),
			};
			if let Some(spec) = self.layer.specs.get_mut(&prop_path) {
				if matches!(op, ListOpKind::None) {
					spec.fields.insert(field.to_owned(), val);
				} else {
					let entry = spec
						.fields
						.entry(field.to_owned())
						.or_insert_with(|| UsdValue::ListOp(UsdListOp::default()));
					if let UsdValue::ListOp(list) = entry {
						list.slot_mut(op).extend(list_items(val));
					}
				}
			}
		} else {
			// `rel foo` / `rel foo = </p>` can also take a single target
			// without `=`? No — a rel without `=` declares an empty spec.
		}

		// Optional trailing property metadata `( interpolation = "vertex" )`.
		self.skip_ws();
		if self.peek() == Some(b'(') {
			self.parse_metadata_block(&prop_path)?;
		}
		let _ = self.consume(b';');
		Ok(Some(prop_name))
	}

	fn parse_path_list(&mut self) -> Result<Vec<String>> {
		self.skip_ws();
		if self.consume(b'[') {
			let mut paths = Vec::new();
			loop {
				self.skip_ws();
				if self.consume(b']') {
					break;
				}
				paths.push(self.parse_sdf_path()?);
				let _ = self.consume(b',');
			}
			Ok(paths)
		} else {
			Ok(vec![self.parse_sdf_path()?])
		}
	}

	fn parse_time_samples(&mut self, type_name: &str) -> Result<Vec<(f64, UsdValue)>> {
		self.expect(b'{')?;
		let mut out = Vec::new();
		loop {
			self.skip_ws();
			if self.consume(b'}') {
				break;
			}
			let t = self.parse_number()?;
			self.expect(b':')?;
			let v = self.parse_generic_value(Some(type_name))?;
			out.push((t, v));
			let _ = self.consume(b',');
		}
		Ok(out)
	}

	fn parse_generic_value(&mut self, type_hint: Option<&str>) -> Result<UsdValue> {
		self.skip_ws();
		if self.rest().starts_with("None")
			&& !self
				.rest()
				.as_bytes()
				.get(4)
				.is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
		{
			self.pos += 4;
			return Ok(UsdValue::None);
		}
		match self.peek() {
			Some(b'"' | b'\'') => {
				let s = self.parse_string()?;
				Ok(if type_hint == Some("string") {
					UsdValue::String(s)
				} else {
					UsdValue::Token(s)
				})
			}
			Some(b'@') => {
				let asset = self.parse_asset_path()?;
				// A trailing `</prim>` makes this a reference/payload arc.
				if self.peek() == Some(b'<') {
					Ok(UsdValue::Reference(UsdReference {
						asset_path: asset,
						prim_path: self.parse_sdf_path()?,
					}))
				} else {
					Ok(UsdValue::AssetPath(asset))
				}
			}
			Some(b'<') => Ok(UsdValue::PathList(vec![self.parse_sdf_path()?])),
			Some(b'{') => self.parse_dictionary(),
			Some(b'(') => self.parse_tuple_value(type_hint),
			Some(b'[') => self.parse_array_value(type_hint),
			Some(b't') if self.rest().starts_with("true") => {
				self.pos += 4;
				Ok(UsdValue::Bool(true))
			}
			Some(b'f') if self.rest().starts_with("false") => {
				self.pos += 5;
				Ok(UsdValue::Bool(false))
			}
			Some(b) if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.') => {
				let n = self.parse_number()?;
				Ok(match type_hint {
					Some("bool") => UsdValue::Bool(n != 0.0),
					Some("int") => UsdValue::Int(n as i32),
					Some("uint") => UsdValue::UInt(n as u32),
					Some("int64" | "uint64") => UsdValue::Int64(n as i64),
					Some("double" | "timecode") => UsdValue::Double(n),
					_ => UsdValue::Float(n as f32),
				})
			}
			_ => {
				let tok = self.parse_ident()?;
				Ok(UsdValue::Token(tok))
			}
		}
	}

	/// Parse a metadata dictionary `{ type name = value, ... }`. Entry names
	/// may be bare identifiers or quoted strings; the declared value type is
	/// inferred from the parsed value on re-emission.
	fn parse_dictionary(&mut self) -> Result<UsdValue> {
		self.expect(b'{')?;
		let mut entries = Vec::new();
		loop {
			self.skip_ws();
			if self.consume(b'}') {
				break;
			}
			if self.pos >= self.src.len() {
				return Err(err("USDA unterminated dictionary"));
			}
			// Entry key: `type name`, `type "name"`, `name`, or `"name"`.
			let (type_hint, name) = if matches!(self.peek(), Some(b'"' | b'\'')) {
				(None, self.parse_string()?)
			} else {
				let first = self.parse_ident()?;
				self.skip_ws();
				match self.peek() {
					Some(b'=') => (None, first),
					Some(b'"' | b'\'') => (Some(first), self.parse_string()?),
					_ => (Some(first), self.parse_ident()?),
				}
			};
			if !self.consume(b'=') {
				continue;
			}
			let val = self.parse_generic_value(type_hint.as_deref())?;
			entries.retain(|(k, _): &(String, UsdValue)| k != &name);
			entries.push((name, val));
			let _ = self.consume(b',');
		}
		Ok(UsdValue::Dictionary(entries))
	}

	fn parse_tuple_value(&mut self, type_hint: Option<&str>) -> Result<UsdValue> {
		self.expect(b'(')?;
		self.skip_ws();
		// Matrix4d: `( (a,b,c,d), (e,f,g,h), (i,j,k,l), (m,n,o,p) )`
		if self.peek() == Some(b'(') {
			let mut rows = [[0.0_f64; 4]; 4];
			for row in &mut rows {
				self.expect(b'(')?;
				for val in row.iter_mut() {
					*val = self.parse_number()?;
					let _ = self.consume(b',');
				}
				self.expect(b')')?;
				let _ = self.consume(b',');
			}
			self.expect(b')')?;
			return Ok(UsdValue::Matrix4d(rows));
		}
		let mut nums = Vec::new();
		loop {
			self.skip_ws();
			if self.consume(b')') {
				break;
			}
			nums.push(self.parse_number()?);
			let _ = self.consume(b',');
		}
		Ok(match (nums.as_slice(), type_hint) {
			(&[w, x, y, z], Some("quatf" | "quatd" | "quath")) => {
				UsdValue::Quatf([x as f32, y as f32, z as f32, w as f32])
			}
			(&[a, b], Some("double2")) => UsdValue::Vec2d([a, b]),
			(&[a, b], _) => UsdValue::Vec2f([a as f32, b as f32]),
			(&[a, b, c], Some("double3")) => UsdValue::Vec3d([a, b, c]),
			(&[a, b, c], _) => UsdValue::Vec3f([a as f32, b as f32, c as f32]),
			(&[a, b, c, d], Some("double4")) => UsdValue::Vec4d([a, b, c, d]),
			(&[a, b, c, d], _) => UsdValue::Vec4f([a as f32, b as f32, c as f32, d as f32]),
			_ => UsdValue::Other,
		})
	}

	fn parse_array_value(&mut self, type_hint: Option<&str>) -> Result<UsdValue> {
		self.expect(b'[')?;
		self.skip_ws();
		if self.consume(b']') {
			return Ok(match type_hint {
				Some("int[]" | "uint[]") => UsdValue::IntArray(Vec::new()),
				Some("token[]") => UsdValue::TokenArray(Vec::new()),
				Some("string[]") => UsdValue::StringArray(Vec::new()),
				Some("texCoord2f[]" | "float2[]" | "double2[]" | "half2[]") => {
					UsdValue::Vec2fArray(Vec::new())
				}
				Some("point3f[]" | "normal3f[]" | "color3f[]" | "float3[]" | "double3[]" | "half3[]") => {
					UsdValue::Vec3fArray(Vec::new())
				}
				Some("quatf[]" | "quatd[]" | "quath[]") => UsdValue::QuatfArray(Vec::new()),
				Some("matrix4d[]") => UsdValue::Matrix4dArray(Vec::new()),
				_ => UsdValue::FloatArray(Vec::new()),
			});
		}
		match self.peek() {
			Some(b'"' | b'\'') => {
				let mut out = Vec::new();
				loop {
					self.skip_ws();
					if self.consume(b']') {
						break;
					}
					out.push(self.parse_string()?);
					let _ = self.consume(b',');
				}
				Ok(if type_hint == Some("string[]") {
					UsdValue::StringArray(out)
				} else {
					UsdValue::TokenArray(out)
				})
			}
			Some(b'<') => {
				let mut out = Vec::new();
				loop {
					self.skip_ws();
					if self.consume(b']') {
						break;
					}
					out.push(self.parse_sdf_path()?);
					let _ = self.consume(b',');
				}
				Ok(UsdValue::PathList(out))
			}
			Some(b'@') => {
				// `[@a@, @b@]` asset-path lists (`subLayers`, plain `asset[]`)
				// or `[@a@</p>, @b@]` reference arcs.
				let mut paths = Vec::new();
				let mut refs = Vec::new();
				let mut saw_ref = false;
				loop {
					self.skip_ws();
					if self.consume(b']') {
						break;
					}
					let asset = self.parse_asset_path()?;
					let prim_path = if self.peek() == Some(b'<') {
						saw_ref = true;
						self.parse_sdf_path()?
					} else {
						String::new()
					};
					refs.push(UsdReference {
						asset_path: asset.clone(),
						prim_path,
					});
					paths.push(asset);
					let _ = self.consume(b',');
				}
				Ok(if saw_ref {
					UsdValue::ReferenceArray(refs)
				} else {
					UsdValue::AssetPathArray(paths)
				})
			}
			Some(b'(') => {
				// Peek past the opening '(' to distinguish matrix4d[] `( (..), (..), (..), (..) )`
				// from flat tuple arrays `(x, y, z)` / `(w, x, y, z)`.
				let save = self.pos;
				self.expect(b'(')?;
				self.skip_ws();
				let is_matrix = self.peek() == Some(b'(');
				self.pos = save;
				if is_matrix {
					let mut matrices = Vec::new();
					loop {
						self.skip_ws();
						if self.consume(b']') {
							break;
						}
						self.expect(b'(')?;
						let mut rows = [[0.0_f64; 4]; 4];
						for row in &mut rows {
							self.expect(b'(')?;
							for val in row.iter_mut() {
								*val = self.parse_number()?;
								let _ = self.consume(b',');
							}
							self.expect(b')')?;
							let _ = self.consume(b',');
						}
						self.expect(b')')?;
						matrices.push(rows);
						let _ = self.consume(b',');
					}
					return Ok(UsdValue::Matrix4dArray(matrices));
				}

				let is_quat = matches!(type_hint, Some("quatf[]" | "quatd[]" | "quath[]"));
				let mut v2 = Vec::new();
				let mut v3 = Vec::new();
				let mut v4 = Vec::new();
				let mut dim = 0usize;
				loop {
					self.skip_ws();
					if self.consume(b']') {
						break;
					}
					self.expect(b'(')?;
					let mut nums = [0.0_f32; 4];
					let mut count = 0;
					loop {
						self.skip_ws();
						if self.consume(b')') {
							break;
						}
						let n = self.parse_number()? as f32;
						if count < 4 {
							nums[count] = n;
						}
						count += 1;
						let _ = self.consume(b',');
					}
					if dim == 0 {
						dim = count;
					}
					match dim {
						2 => v2.push([nums[0], nums[1]]),
						3 => v3.push([nums[0], nums[1], nums[2]]),
						4 if is_quat => {
							// USD quat layout is (real/w, i/x, j/y, k/z) -> OA [x, y, z, w].
							v4.push([nums[1], nums[2], nums[3], nums[0]]);
						}
						4 => v4.push(nums),
						_ => {}
					}
					let _ = self.consume(b',');
				}
				Ok(match dim {
					2 => UsdValue::Vec2fArray(v2),
					3 => UsdValue::Vec3fArray(v3),
					4 if is_quat => UsdValue::QuatfArray(v4),
					_ => UsdValue::Other,
				})
			}
			_ => {
				if matches!(type_hint, Some("int[]" | "uint[]")) {
					let mut out = Vec::new();
					loop {
						self.skip_ws();
						if self.consume(b']') {
							break;
						}
						out.push(self.parse_number()? as i32);
						let _ = self.consume(b',');
					}
					Ok(UsdValue::IntArray(out))
				} else {
					let mut out = Vec::new();
					loop {
						self.skip_ws();
						if self.consume(b']') {
							break;
						}
						out.push(self.parse_number()? as f32);
						let _ = self.consume(b',');
					}
					Ok(UsdValue::FloatArray(out))
				}
			}
		}
	}
}

// ── Layer → text emission ────────────────────────────────────────────────────

/// Serialize a [`UsdLayer`] back to `#usda 1.0` text. Emits prims in declared
/// `primChildren` order, properties in `properties` order, and reconstructs
/// `variantSet` blocks from `/Prim{set=sel}` spec paths.
///
/// # Errors
///
/// Returns an error on spec paths that cannot be represented in usda text.
pub fn emit_usda(layer: &UsdLayer) -> Result<String> {
	let mut out = String::from("#usda 1.0\n\n");
	let mut emitted = Vec::new();
	if let Some(root) = layer.pseudo_root() {
		let lines = metadata_lines(root, &["primChildren"]);
		if !lines.is_empty() {
			out.push_str("(\n");
			for line in &lines {
				out.push_str(&indent(1));
				out.push_str(line);
				out.push('\n');
			}
			out.push_str(")\n\n");
		}
	}
	for child in layer.prim_children("/") {
		emit_prim(layer, &format!("/{child}"), 0, &mut out, &mut emitted);
	}
	// Orphaned specs not reachable from the root tree still emit, sorted so
	// parents precede children.
	let mut orphans: Vec<&String> = layer
		.specs
		.keys()
		.filter(|p| !emitted.contains(p) && **p != "/" && !p.contains('.') && !p.contains('{'))
		.collect();
	orphans.sort();
	for path in orphans {
		emit_prim(layer, path, 0, &mut out, &mut emitted);
	}
	Ok(out)
}

fn emit_prim(
	layer: &UsdLayer,
	path: &str,
	depth: usize,
	out: &mut String,
	emitted: &mut Vec<String>,
) {
	emitted.push(path.to_owned());
	let Some(spec) = layer.spec(path) else {
		return;
	};
	let ind = indent(depth);
	let inner = indent(depth + 1);
	let specifier = token_field(spec, "specifier").unwrap_or("def");
	let type_name = token_field(spec, "typeName").unwrap_or("");
	let name = path.rsplit('/').next().unwrap_or(path);
	if type_name.is_empty() {
		out.push_str(&format!("{ind}{specifier} \"{}\"\n", escape_string(name)));
	} else {
		out.push_str(&format!(
			"{ind}{specifier} {type_name} \"{}\"\n",
			escape_string(name)
		));
	}
	let meta = metadata_lines(
		spec,
		&["primChildren", "properties", "specifier", "typeName"],
	);
	if !meta.is_empty() {
		out.push_str(&format!("{ind}(\n"));
		for line in &meta {
			out.push_str(&inner);
			out.push_str(line);
			out.push('\n');
		}
		out.push_str(&format!("{ind})\n"));
	}
	out.push_str(&format!("{ind}{{\n"));
	for prop in layer.properties(path) {
		emit_property(layer, path, prop, depth + 1, out, emitted);
	}
	for (set, sels) in variant_sets(layer, path) {
		out.push_str(&format!("{inner}variantSet \"{set}\" = {{\n"));
		for sel in sels {
			let vpath = format!("{path}/{{{set}={sel}}}");
			out.push_str(&format!("{}\"{sel}\" {{\n", indent(depth + 2)));
			emit_body(layer, &vpath, depth + 3, out, emitted);
			out.push_str(&format!("{}}}\n", indent(depth + 2)));
		}
		out.push_str(&format!("{inner}}}\n"));
	}
	for child in layer.prim_children(path) {
		emit_prim(layer, &format!("{path}/{child}"), depth + 1, out, emitted);
	}
	out.push_str(&format!("{ind}}}\n\n"));
}

/// Emit the contents shared by prim bodies and variant contents: properties
/// then nested prims.
fn emit_body(
	layer: &UsdLayer,
	path: &str,
	depth: usize,
	out: &mut String,
	emitted: &mut Vec<String>,
) {
	emitted.push(path.to_owned());
	for prop in layer.properties(path) {
		emit_property(layer, path, prop, depth, out, emitted);
	}
	for child in layer.prim_children(path) {
		emit_prim(layer, &format!("{path}/{child}"), depth, out, emitted);
	}
}

fn emit_property(
	layer: &UsdLayer,
	prim_path: &str,
	name: &str,
	depth: usize,
	out: &mut String,
	emitted: &mut Vec<String>,
) {
	let prop_path = format!("{prim_path}.{name}");
	emitted.push(prop_path.clone());
	let Some(spec) = layer.spec(&prop_path) else {
		return;
	};
	let ind = indent(depth);
	let mut quals = String::new();
	if bool_field(spec, "custom") {
		quals.push_str("custom ");
	}
	if let Some(v) = token_field(spec, "variability") {
		quals.push_str(v);
		quals.push(' ');
	}
	if spec.spec_type == UsdSpecType::Relationship {
		let meta = metadata_lines(
			spec,
			&[
				"typeName",
				"custom",
				"variability",
				"default",
				"timeSamples",
				"connectionPaths",
				"targetPaths",
			],
		);
		let meta_suffix = |out: &mut String| {
			if !meta.is_empty() {
				out.push_str(" (\n");
				for line in &meta {
					out.push_str(&indent(depth + 1));
					out.push_str(line);
					out.push('\n');
				}
				out.push_str(&format!("{ind})\n"));
			} else {
				out.push('\n');
			}
		};
		match spec.field("targetPaths") {
			Some(UsdValue::PathList(paths)) if paths.len() == 1 => {
				out.push_str(&format!("{ind}{quals}rel {name} = <{}>", paths[0]));
				meta_suffix(out);
			}
			Some(val) => {
				emit_list_field(out, &ind, &format!("{quals}rel {name}"), val);
				if !meta.is_empty() {
					out.push_str(&format!("{ind}(\n"));
					for line in &meta {
						out.push_str(&indent(depth + 1));
						out.push_str(line);
						out.push('\n');
					}
					out.push_str(&format!("{ind})\n"));
				}
			}
			None => {
				out.push_str(&format!("{ind}{quals}rel {name}"));
				meta_suffix(out);
			}
		}
		return;
	}
	{
		let type_name = token_field(spec, "typeName").unwrap_or("float");
		let meta = metadata_lines(
			spec,
			&[
				"typeName",
				"custom",
				"variability",
				"default",
				"timeSamples",
				"connectionPaths",
				"targetPaths",
			],
		);
		// Property metadata parens attach to the property's own line (pxr does
		// not accept a bare `(...)` block in prim-body position).
		let meta_suffix = |out: &mut String| {
			if !meta.is_empty() {
				out.push_str(" (\n");
				for line in &meta {
					out.push_str(&indent(depth + 1));
					out.push_str(line);
					out.push('\n');
				}
				out.push_str(&format!("{ind})\n"));
			} else {
				out.push('\n');
			}
		};
		if let Some(val) = spec.field("default") {
			out.push_str(&format!(
				"{ind}{quals}{type_name} {name} = {}",
				value_text(val)
			));
			meta_suffix(out);
		} else {
			out.push_str(&format!("{ind}{quals}{type_name} {name}"));
			meta_suffix(out);
		}
		if let Some(val) = spec.field("connectionPaths") {
			emit_list_field(out, &ind, &format!("{type_name} {name}.connect"), val);
		}
		if let Some(UsdValue::TimeSamples(samples)) = spec.field("timeSamples") {
			out.push_str(&format!("{ind}{type_name} {name}.timeSamples = {{\n"));
			for (t, v) in samples {
				out.push_str(&format!(
					"{}{}: {},\n",
					indent(depth + 1),
					fmt_num(*t),
					value_text(v)
				));
			}
			out.push_str(&format!("{ind}}}\n"));
		}
	}
}

/// Emit `lhs = items` statements — plain lists unqualified (`lhs = <p>` /
/// `lhs = [..]`), `ListOp` fields as one `op lhs = [..]` line per slot.
fn emit_list_field(out: &mut String, ind: &str, lhs: &str, val: &UsdValue) {
	match val {
		UsdValue::ListOp(op) => {
			for (kw, items) in [
				("", &op.explicit_items),
				("prepend ", &op.prepended_items),
				("append ", &op.appended_items),
				("add ", &op.added_items),
				("delete ", &op.deleted_items),
				("ordered ", &op.ordered_items),
			] {
				if items.is_empty() {
					continue;
				}
				out.push_str(&format!("{ind}{kw}{lhs} = {}\n", items_text(items)));
			}
		}
		UsdValue::PathList(paths) => {
			if paths.len() == 1 {
				out.push_str(&format!("{ind}{lhs} = <{}>\n", paths[0]));
			} else {
				let inner: Vec<String> = paths.iter().map(|p| format!("<{p}>")).collect();
				out.push_str(&format!("{ind}{lhs} = [{}]\n", inner.join(", ")));
			}
		}
		other => {
			out.push_str(&format!("{ind}{lhs} = {}\n", value_text(other)));
		}
	}
}

/// `ListOp` fields expand to one metadata line per authored op.
fn metadata_lines(spec: &UsdSpec, exclude: &[&str]) -> Vec<String> {
	let mut lines = Vec::new();
	if let Some(UsdValue::String(doc)) = spec.field("documentation") {
		lines.push(format!("\"\"\"{doc}\"\"\""));
	}
	let mut keys: Vec<&String> = spec
		.fields
		.keys()
		// `variantSetChildren` is a derived children key with no usda syntax.
		.filter(|k| {
			!exclude.contains(&k.as_str()) && **k != "documentation" && **k != "variantSetChildren"
		})
		.collect();
	keys.sort_by_key(|k| metadata_rank(k));
	for key in keys {
		let val = spec.field(key).expect("key from fields");
		// Canonical pxr field names map back to usda keywords.
		let key = match key.as_str() {
			"variantSelection" => "variants",
			"variantSetNames" => "variantSets",
			other => other,
		};
		match val {
			UsdValue::Other => {}
			UsdValue::Dictionary(entries) => {
				if key == "customData" {
					for (name, v) in entries {
						lines.push(format!(
							"custom {} {name} = {}",
							dict_type(v),
							value_text(v)
						));
					}
				} else {
					lines.push(format!("{key} = {}", value_text(val)));
				}
			}
			UsdValue::ListOp(op) => {
				for (kw, items) in [
					("", &op.explicit_items),
					("prepend ", &op.prepended_items),
					("append ", &op.appended_items),
					("add ", &op.added_items),
					("delete ", &op.deleted_items),
					("ordered ", &op.ordered_items),
				] {
					if items.is_empty() {
						continue;
					}
					let text = items_text(items);
					lines.push(format!("{kw}{key} = {text}"));
				}
			}
			_ => lines.push(format!("{key} = {}", value_text(val))),
		}
	}
	lines
}

/// Canonical metadata ordering: doc strings first, then pxr-style field
/// priority, then alphabetical.
fn metadata_rank(key: &str) -> (u8, &str) {
	(
		match key {
			"subLayers" => 0,
			"defaultPrim" => 1,
			"startTimeCode" | "endTimeCode" => 2,
			"timeCodesPerSecond" | "framesPerSecond" => 3,
			"upAxis" | "metersPerUnit" | "kilogramsPerUnit" => 4,
			"variants" | "variantSets" | "variantSelection" | "variantSetNames" => 5,
			"active" | "kind" | "apiSchemas" => 6,
			"instanceable" => 7,
			"references" | "payload" | "inherits" | "specializes" => 8,
			_ => 20,
		},
		key,
	)
}

/// Find `VariantSet` specs under a prim: `/Prim/{set=}` → ordered selections
/// from its `variantChildren` field.
fn variant_sets(layer: &UsdLayer, prim_path: &str) -> Vec<(String, Vec<String>)> {
	let prefix = format!("{prim_path}/{{");
	let mut sets: Vec<(String, Vec<String>)> = layer
		.specs
		.iter()
		.filter(|(path, spec)| {
			spec.spec_type == UsdSpecType::VariantSet && path.starts_with(&prefix) && path.ends_with("=}")
		})
		.map(|(path, spec)| {
			let inner = &path[prefix.len()..path.len() - 2];
			let sels = spec
				.field("variantChildren")
				.and_then(UsdValue::as_string_list)
				.unwrap_or_default();
			(inner.to_owned(), sels)
		})
		.collect();
	sets.sort_by(|a, b| a.0.cmp(&b.0));
	sets
}

fn token_field<'a>(spec: &'a UsdSpec, name: &str) -> Option<&'a str> {
	spec.field(name).and_then(UsdValue::as_str)
}

fn bool_field(spec: &UsdSpec, name: &str) -> bool {
	spec
		.field(name)
		.and_then(UsdValue::as_bool)
		.unwrap_or(false)
}

fn items_text(items: &[UsdValue]) -> String {
	let inner: Vec<String> = items.iter().map(list_item_text).collect();
	if items.len() == 1 {
		inner[0].clone()
	} else {
		format!("[{}]", inner.join(", "))
	}
}

fn list_item_text(v: &UsdValue) -> String {
	match v {
		UsdValue::Path(p) => format!("<{p}>"),
		UsdValue::Token(t) | UsdValue::String(t) => format!("\"{}\"", escape_string(t)),
		UsdValue::AssetPath(p) => format!("@{p}@"),
		UsdValue::Reference(r) => reference_text(r),
		_ => value_text(v),
	}
}

fn reference_text(r: &UsdReference) -> String {
	if r.prim_path.is_empty() {
		format!("@{}@", r.asset_path)
	} else {
		format!("@{}@<{}>", r.asset_path, r.prim_path)
	}
}

/// Render a `UsdValue` in usda syntax. `Other`/`None` emit `None`; the
/// caller skips `Other` fields entirely.
fn value_text(v: &UsdValue) -> String {
	match v {
		UsdValue::None | UsdValue::Other => "None".to_owned(),
		UsdValue::Bool(b) => b.to_string(),
		UsdValue::Int(n) => n.to_string(),
		UsdValue::UInt(n) => n.to_string(),
		UsdValue::Int64(n) => n.to_string(),
		UsdValue::Float(n) => fmt_num(f64::from(*n)),
		UsdValue::Double(n) => fmt_num(*n),
		UsdValue::String(s) | UsdValue::Token(s) => format!("\"{}\"", escape_string(s)),
		UsdValue::AssetPath(p) => format!("@{p}@"),
		UsdValue::Reference(r) => reference_text(r),
		UsdValue::ReferenceArray(refs) => {
			let inner: Vec<String> = refs.iter().map(reference_text).collect();
			format!("[{}]", inner.join(", "))
		}
		UsdValue::Dictionary(entries) => {
			let inner: Vec<String> = entries
				.iter()
				.map(|(k, v)| format!("{} {k} = {}", dict_type(v), value_text(v)))
				.collect();
			format!("{{ {} }}", inner.join(", "))
		}
		UsdValue::ListOp(op) => items_text(&op.explicit_items),
		UsdValue::Vec2f(v) => fmt_tuple_f32(v),
		UsdValue::Vec3f(v) => fmt_tuple_f32(v),
		UsdValue::Vec4f(v) => fmt_tuple_f32(v),
		UsdValue::Vec2d(v) => fmt_tuple_f64(v),
		UsdValue::Vec3d(v) => fmt_tuple_f64(v),
		UsdValue::Vec4d(v) => fmt_tuple_f64(v),
		UsdValue::Quatf([x, y, z, w]) => format!(
			"({}, {}, {}, {})",
			fmt_num(f64::from(*w)),
			fmt_num(f64::from(*x)),
			fmt_num(f64::from(*y)),
			fmt_num(f64::from(*z))
		),
		UsdValue::Matrix4d(m) => {
			let rows: Vec<String> = m
				.iter()
				.map(|row| {
					let cells: Vec<String> = row.iter().map(|n| fmt_num(*n)).collect();
					format!("({})", cells.join(", "))
				})
				.collect();
			format!("( {} )", rows.join(", "))
		}
		UsdValue::IntArray(v) => fmt_num_list(v.iter().map(|n| n.to_string())),
		UsdValue::FloatArray(v) => fmt_num_list(v.iter().map(|n| fmt_num(f64::from(*n)))),
		UsdValue::DoubleArray(v) => fmt_num_list(v.iter().map(|n| fmt_num(*n))),
		UsdValue::TokenArray(v) | UsdValue::StringArray(v) => {
			let inner: Vec<String> = v.iter().map(|s| format!("\"{s}\"")).collect();
			format!("[{}]", inner.join(", "))
		}
		UsdValue::AssetPathArray(v) => {
			let inner: Vec<String> = v.iter().map(|s| format!("@{s}@")).collect();
			format!("[{}]", inner.join(", "))
		}
		UsdValue::Vec2fArray(v) => fmt_tuple_list(v.iter()),
		UsdValue::Vec3fArray(v) => fmt_tuple_list(v.iter()),
		UsdValue::QuatfArray(v) => {
			let inner: Vec<String> = v
				.iter()
				.map(|[x, y, z, w]| {
					format!(
						"({}, {}, {}, {})",
						fmt_num(f64::from(*w)),
						fmt_num(f64::from(*x)),
						fmt_num(f64::from(*y)),
						fmt_num(f64::from(*z))
					)
				})
				.collect();
			format!("[{}]", inner.join(", "))
		}
		UsdValue::Matrix4dArray(v) => {
			let inner: Vec<String> = v
				.iter()
				.map(|m| {
					let rows: Vec<String> = m
						.iter()
						.map(|row| {
							let cells: Vec<String> = row.iter().map(|n| fmt_num(*n)).collect();
							format!("({})", cells.join(", "))
						})
						.collect();
					format!("( {} )", rows.join(", "))
				})
				.collect();
			format!("[{}]", inner.join(", "))
		}
		UsdValue::PathList(paths) => {
			let inner: Vec<String> = paths.iter().map(|p| format!("<{p}>")).collect();
			format!("[{}]", inner.join(", "))
		}
		UsdValue::Path(p) => format!("<{p}>"),
		UsdValue::TimeSamples(samples) => {
			let inner: Vec<String> = samples
				.iter()
				.map(|(t, v)| format!("{}: {}", fmt_num(*t), value_text(v)))
				.collect();
			format!("{{ {} }}", inner.join(", "))
		}
	}
}

fn fmt_tuple_f64(v: &[f64]) -> String {
	let inner: Vec<String> = v.iter().map(|n| fmt_num(*n)).collect();
	format!("({})", inner.join(", "))
}

fn fmt_tuple_f32(v: &[f32]) -> String {
	let inner: Vec<String> = v.iter().map(|n| fmt_num(f64::from(*n))).collect();
	format!("({})", inner.join(", "))
}

fn fmt_tuple_list<const N: usize>(it: std::slice::Iter<'_, [f32; N]>) -> String {
	let inner: Vec<String> = it.map(|v| fmt_tuple_f32(v)).collect();
	format!("[{}]", inner.join(", "))
}

fn fmt_num_list<I: Iterator<Item = String>>(it: I) -> String {
	format!("[{}]", it.collect::<Vec<_>>().join(", "))
}

/// Format a scalar the way `#usda` accepts it: shortest round-trip decimal,
/// `inf`/`-inf`/`nan` for non-finite.
fn fmt_num(v: f64) -> String {
	if v.is_nan() {
		"nan".to_owned()
	} else if v.is_infinite() {
		if v > 0.0 {
			"inf".to_owned()
		} else {
			"-inf".to_owned()
		}
	} else {
		format!("{v}")
	}
}

/// `std`-only escape for `"…"` string literals.
fn escape_string(s: &str) -> String {
	let mut out = String::with_capacity(s.len());
	for c in s.chars() {
		match c {
			'"' => out.push_str("\\\""),
			'\\' => out.push_str("\\\\"),
			'\n' => out.push_str("\\n"),
			'\t' => out.push_str("\\t"),
			'\r' => out.push_str("\\r"),
			c => out.push(c),
		}
	}
	out
}

/// Infer a dictionary entry type name from the value (`{ string k = v }`).
fn dict_type(v: &UsdValue) -> &'static str {
	match v {
		UsdValue::String(_) => "string",
		UsdValue::Token(_) => "token",
		UsdValue::Bool(_) => "bool",
		UsdValue::Int(_) => "int",
		UsdValue::UInt(_) => "uint",
		UsdValue::Int64(_) => "int64",
		UsdValue::Float(_) => "float",
		UsdValue::Double(_) => "double",
		UsdValue::AssetPath(_) => "asset",
		UsdValue::Vec2f(_) => "float2",
		UsdValue::Vec3f(_) => "float3",
		UsdValue::Vec4f(_) => "float4",
		UsdValue::Vec2d(_) => "double2",
		UsdValue::Vec3d(_) => "double3",
		UsdValue::Vec4d(_) => "double4",
		_ => "string",
	}
}

fn indent(depth: usize) -> String {
	"    ".repeat(depth)
}

fn err(msg: &str) -> Error {
	Error::invalid_argument(format!("USD: {msg}"))
}
