//! Pure-Rust OpenUSD ASCII (`#usda 1.0`) layer parser.

use crate::{Error, Result};

use super::model::{UsdLayer, UsdSpec, UsdSpecType, UsdValue};

/// Parse a UTF-8 `#usda 1.0` text layer into a [`UsdLayer`].
pub(super) fn parse_usda(bytes: &[u8]) -> Result<UsdLayer> {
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
			// Skip bare doc strings in metadata blocks.
			if matches!(self.peek(), Some(b'"' | b'\'')) {
				let _ = self.parse_string()?;
				continue;
			}
			// Optional list-op prefix (`prepend`, `append`, `add`, `delete`).
			let mut key = self.parse_ident()?;
			if matches!(
				key.as_str(),
				"prepend" | "append" | "add" | "delete" | "custom"
			) {
				key = self.parse_ident()?;
			}
			if !self.consume(b'=') {
				// Skip stray tokens/metadata flags.
				let _ = self.consume(b';');
				continue;
			}
			let val = self.parse_generic_value(None)?;
			if let Some(spec) = self.layer.specs.get_mut(spec_path) {
				spec.fields.insert(key, val);
			}
			let _ = self.consume(b';');
		}
		Ok(())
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
			// Check for nested prim (`def`/`over`/`class`).
			if self.starts_with_keyword("def")
				|| self.starts_with_keyword("over")
				|| self.starts_with_keyword("class")
			{
				if let Some(child) = self.parse_prim(&prim_path)? {
					children.push(child);
				}
				continue;
			}
			if let Some(prop) = self.parse_property(&prim_path)?
				&& !props.contains(&prop)
			{
				props.push(prop);
			}
		}
		if let Some(prim) = self.layer.specs.get_mut(&prim_path) {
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
		Ok(Some(name))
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
		// Skip optional qualifiers (`custom`, `uniform`, `varying`, `prepend`, `append`, `add`, `delete`).
		let mut is_rel = false;
		let mut type_name = String::new();
		loop {
			let tok = self.parse_ident()?;
			match tok.as_str() {
				"custom" | "uniform" | "varying" | "prepend" | "append" | "add" | "delete" => {
					continue;
				}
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
		self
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

		if self.consume(b'=') {
			match suffix {
				Some("connect") => {
					let paths = self.parse_path_list()?;
					if let Some(spec) = self.layer.specs.get_mut(&prop_path) {
						spec
							.fields
							.insert("connectionPaths".to_owned(), UsdValue::PathList(paths));
					}
				}
				Some("timeSamples") => {
					let samples = self.parse_time_samples(&type_name)?;
					if let Some(spec) = self.layer.specs.get_mut(&prop_path) {
						spec
							.fields
							.insert("timeSamples".to_owned(), UsdValue::TimeSamples(samples));
					}
				}
				_ if is_rel => {
					let paths = self.parse_path_list()?;
					if let Some(spec) = self.layer.specs.get_mut(&prop_path) {
						spec
							.fields
							.insert("targetPaths".to_owned(), UsdValue::PathList(paths));
					}
				}
				_ => {
					let val = self.parse_generic_value(Some(&type_name))?;
					if let Some(spec) = self.layer.specs.get_mut(&prop_path) {
						spec.fields.insert("default".to_owned(), val);
					}
				}
			}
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
			return Ok(UsdValue::Other);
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
			Some(b'@') => Ok(UsdValue::AssetPath(self.parse_asset_path()?)),
			Some(b'<') => Ok(UsdValue::PathList(vec![self.parse_sdf_path()?])),
			Some(b'{') => {
				self.skip_balanced(b'{', b'}')?;
				Ok(UsdValue::Other)
			}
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
					Some("double") => UsdValue::Double(n),
					_ => UsdValue::Float(n as f32),
				})
			}
			_ => {
				let tok = self.parse_ident()?;
				Ok(UsdValue::Token(tok))
			}
		}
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

	fn skip_balanced(&mut self, open: u8, close: u8) -> Result<()> {
		self.expect(open)?;
		let mut depth = 1_u32;
		let bytes = self.src.as_bytes();
		while self.pos < bytes.len() && depth > 0 {
			let b = bytes[self.pos];
			if b == b'"' || b == b'\'' {
				let _ = self.parse_string()?;
				continue;
			}
			if b == b'@' {
				let _ = self.parse_asset_path()?;
				continue;
			}
			self.pos += 1;
			if b == open {
				depth += 1;
			} else if b == close {
				depth -= 1;
			}
		}
		if depth != 0 {
			return Err(err("USDA unbalanced delimiter"));
		}
		Ok(())
	}
}

fn err(msg: &str) -> Error {
	Error::invalid_argument(format!("USD: {msg}"))
}
