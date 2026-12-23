use super::*;

use crate::usd::model::UsdSpec;

fn assert_layers_equal(a: &UsdLayer, b: &UsdLayer) {
	assert_eq!(a.specs.len(), b.specs.len(), "spec count mismatch");
	for (path, spec_a) in &a.specs {
		let spec_b = b
			.specs
			.get(path)
			.unwrap_or_else(|| panic!("missing spec {path}"));
		assert_eq!(spec_a.spec_type, spec_b.spec_type, "spec type at {path}");
		assert_eq!(
			spec_a.fields.len(),
			spec_b.fields.len(),
			"field count at {path}"
		);
		for (key, va) in &spec_a.fields {
			let vb = spec_b
				.fields
				.get(key)
				.unwrap_or_else(|| panic!("missing field {key} at {path}"));
			assert_eq!(va, vb, "field {key} at {path}");
		}
	}
}

/// Field-level stability: parse → emit → parse must produce an identical layer.
fn assert_round_trip(usda: &str) {
	let first = parse_usda(usda.as_bytes()).expect("first parse");
	let text = emit_usda(&first).expect("emit");
	let second =
		parse_usda(text.as_bytes()).unwrap_or_else(|e| panic!("re-parse failed: {e}\n{text}"));
	assert_layers_equal(&first, &second);
}

#[test]
fn usda_layer_round_trips_metadata_and_docs() {
	assert_round_trip(
		r#"#usda 1.0
(
	"""Layer docs.
Second line."""
	subLayers = [@./models.usd@, @./textures.usd@]
	defaultPrim = "World"
	upAxis = "Y"
	metersPerUnit = 1
	custom double slider = 1.5
	custom string note = "hello"
)

def Xform "World" (
	"""Prim docs."""
	kind = "component"
	active = false
	customData = {
		string owner = "level"
		int version = 3
	}
)
{
	def "Child" ()
	{
	}
}
"#,
	);
}

#[test]
fn usda_layer_round_trips_properties_and_qualifiers() {
	assert_round_trip(
		r#"#usda 1.0
def "Root" ()
{
	custom float3 primvars:displayColor = (0.5, 0.25, 0.75)
	uniform token myToken = "abc"
	int[] counts = [1, 2, 3]
	point3f[] points = [(0, 0, 0), (1, 1, 1)]
	quatf[] rotations = [(1, 0, 0, 0), (0, 1, 0, 0)]
	matrix4d xformOp:transform = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
	double[] weights = [0.125, 2.5]
	string[] names = ["a", "b"]
	rel material:binding = </Root/Mat>
}
"#,
	);
}

#[test]
fn usda_layer_round_trips_connections_and_time_samples() {
	assert_round_trip(
		r#"#usda 1.0
def "Root" ()
{
	token outputs:surface.connect = [</Root/Shader.outputs:surface>]
	matrix4d xformOp:transform = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
	matrix4d xformOp:transform.timeSamples = {
		0: ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
		24: ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 2, 3, 1)),
	}
	prepend rel targets = </a>
}
"#,
	);
}

#[test]
fn usda_layer_round_trips_arcs_and_listops() {
	assert_round_trip(
		r#"#usda 1.0
def "Ref" (
	references = @./chair.usdz@</Chair>
	prepend payload = @./props.usdz@
	inherits = </Class>
	prepend apiSchemas = ["SkelBindingAPI"]
	delete assetInfo = [@./stale.usd@]
)
{
}
"#,
	);
}

#[test]
fn usda_layer_round_trips_variant_sets() {
	assert_round_trip(
		r#"#usda 1.0
def "Model" (
	variants = {
		string lod = "high"
	}
	prepend variantSets = "lod"
)
{
	variantSet "lod" = {
		"high" {
			float3 extent = (1, 2, 3)
			def Sphere "Geom"
			{
				double radius = 1
			}
		}
		"low" {
			def Cube "Geom"
			{
			}
		}
	}
}
"#,
	);
}

/// The emitted text must load under the real OpenUSD tooling when present.
#[test]
fn usda_emit_loads_in_pxr_usdcat() {
	if std::process::Command::new("usdcat")
		.arg("--help")
		.output()
		.is_err()
	{
		return;
	}
	let layer = parse_usda(
		br#"#usda 1.0
(
	defaultPrim = "World"
	subLayers = [@./models.usd@]
)

def Xform "World" (
	"""A scene root."""
	kind = "assembly"
)
{
	def "Model" (
		variants = {
			string lod = "high"
		}
		prepend variantSets = "lod"
		payload = @./model_payload.usdz@
	)
	{
		variantSet "lod" = {
			"high" {
				def Sphere "Geom"
				{
					double radius = 1.5
				}
			}
			"low" {
				def Cube "Geom"
				{
				}
			}
		}
		custom float3 primvars:displayColor = (0.5, 0.25, 0.75)
		prepend rel targets = </a>
	}
}
"#,
	)
	.expect("parse");
	let text = emit_usda(&layer).expect("emit");
	let dir = std::env::temp_dir().join("oa_usd_usdcat_check");
	std::fs::create_dir_all(&dir).expect("temp dir");
	let file = dir.join("emitted.usda");
	std::fs::write(&file, &text).expect("write");
	let status = std::process::Command::new("usdcat")
		.arg("--loadOnly")
		.arg(&file)
		.status()
		.expect("usdcat");
	assert!(status.success(), "usdcat rejected:\n{text}");
}

/// Value equality tolerant of known representation coercions across a crate
/// round-trip: list-ops flatten to plain arrays, `subLayers` asset paths come
/// back as strings, and map values arrive as tokens.
fn usdc_values_equiv(a: &UsdValue, b: &UsdValue) -> bool {
	if a == b {
		return true;
	}
	if let (Some(x), Some(y)) = (a.as_string_list(), b.as_string_list()) {
		return x == y;
	}
	if let (Some(x), Some(y)) = (a.as_path_list(), b.as_path_list()) {
		return x == y;
	}
	if let (UsdValue::Dictionary(x), UsdValue::Dictionary(y)) = (a, b) {
		return x.len() == y.len()
			&& x
				.iter()
				.zip(y.iter())
				.all(|((ka, va), (kb, vb))| ka == kb && usdc_values_equiv(va, vb));
	}
	if let (Some(x), Some(y)) = (arc_list(a), arc_list(b)) {
		return x == y;
	}
	if let (UsdValue::TimeSamples(x), UsdValue::TimeSamples(y)) = (a, b) {
		return x.len() == y.len()
			&& x
				.iter()
				.zip(y.iter())
				.all(|((ta, va), (tb, vb))| ta == tb && usdc_values_equiv(va, vb));
	}
	false
}

#[test]
#[ignore]
fn probe_pxr_paths() {
	let data = std::fs::read("/tmp/sub_pxr.usdc").unwrap();
	let layer = crate::usd::parse_usdc(&data).unwrap();
	let mut paths: Vec<&String> = layer.specs.keys().collect();
	paths.sort();
	for p in paths {
		let s = &layer.specs[p];
		println!("{p}  type={:?}", s.spec_type);
		for (k, v) in &s.fields {
			println!("    {k} = {v:?}");
		}
	}
	let text = crate::usd::emit_usda(&layer).unwrap();
	println!("{text}");
	panic!("show");
}

#[test]
#[ignore]
fn probe_minimal_usdc() {
	for (name, usda) in [
		(
			"refs",
			r#"#usda 1.0

def "R" (prepend references = @c.usdz@</Chair>)
{
}
"#,
		),
		(
			"payload",
			r#"#usda 1.0

def "R" (prepend payload = @p.usdz@</Props>)
{
}
"#,
		),
		(
			"sublayers",
			r#"#usda 1.0
(
	subLayers = [@./models.usd@]
)

def "R" ()
{
}
"#,
		),
	] {
		let layer = parse_usda(usda.as_bytes()).unwrap();
		let bytes = crate::usd::write_usdc(&layer).unwrap();
		std::fs::write(format!("/tmp/min_{name}.usdc"), &bytes).unwrap();
	}
}

fn arc_list(v: &UsdValue) -> Option<Vec<crate::usd::model::UsdReference>> {
	match v {
		UsdValue::Reference(r) => Some(vec![r.clone()]),
		UsdValue::ReferenceArray(rs) => Some(rs.clone()),
		UsdValue::ListOp(op) => Some(
			op.effective_items()
				.into_iter()
				.filter_map(|i| match i {
					UsdValue::Reference(r) => Some(r.clone()),
					_ => None,
				})
				.collect(),
		),
		_ => None,
	}
}

/// `usda → layer → crate → layer` must preserve every spec field.
fn assert_usdc_round_trip(usda: &str) {
	let layer = parse_usda(usda.as_bytes()).expect("usda parse");
	let bytes = crate::usd::write_usdc(&layer).expect("crate write");
	let back =
		crate::usd::parse_usdc(&bytes).unwrap_or_else(|e| panic!("crate re-parse failed: {e}"));
	assert_eq!(
		layer.specs.len(),
		back.specs.len(),
		"spec count mismatch after crate round-trip"
	);
	for (path, spec_a) in &layer.specs {
		let spec_b = back
			.specs
			.get(path)
			.unwrap_or_else(|| panic!("missing spec {path} after crate round-trip"));
		assert_eq!(spec_a.spec_type, spec_b.spec_type, "spec type at {path}");
		for (key, va) in &spec_a.fields {
			let vb = spec_b
				.fields
				.get(key)
				.unwrap_or_else(|| panic!("missing field {key} at {path}"));
			assert!(
				usdc_values_equiv(va, vb),
				"field {key} at {path}: {va:?} != {vb:?}"
			);
		}
	}
}

const ROUND_TRIP_SCENE: &str = r#"#usda 1.0
(
	defaultPrim = "World"
	subLayers = [@./models.usd@]
	upAxis = "Y"
	customData = {
		string build = "abc123"
	}
)

def Xform "World" (
	kind = "assembly"
)
{
	def "Model" (
		variants = {
			string lod = "high"
		}
		prepend variantSets = "lod"
		prepend references = @./chair.usdz@</Chair>
		prepend payload = @./props.usdz@</Props>
		prepend apiSchemas = ["SkelBindingAPI"]
	)
	{
		variantSet "lod" = {
			"high" {
				def Sphere "Geom"
				{
					double radius = 1.5
				}
			}
			"low" {
				def Cube "Geom"
				{
				}
			}
		}
		custom float3 primvars:displayColor = (0.5, 0.25, 0.75)
		uniform token mode = "abc"
		int[] counts = [1, 2, 3]
		float[] weights = [0.5, 1.25]
		double[] dvals = [0.125, 2.5]
		string[] names = ["a", "b"]
		point3f[] points = [(0, 0, 0), (1, 1, 1)]
		quatf[] rotations = [(1, 0, 0, 0), (0, 1, 0, 0)]
		matrix4d xformOp:transform = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
		matrix4d xformOp:transform.timeSamples = {
			0: ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
			24: ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 2, 3, 1)),
		}
		token outputs:surface.connect = [</Model/Shader.outputs:surface>]
		prepend rel targets = </World/Model>
	}
}
"#;

#[test]
fn usdc_layer_round_trips_full_scene() {
	assert_usdc_round_trip(ROUND_TRIP_SCENE);
}

/// The emitted crate must load under the real OpenUSD tooling when present.
#[test]
fn usdc_write_loads_in_pxr_usdcat() {
	if std::process::Command::new("usdcat")
		.arg("--help")
		.output()
		.is_err()
	{
		return;
	}
	let layer = parse_usda(ROUND_TRIP_SCENE.as_bytes()).expect("usda parse");
	let bytes = crate::usd::write_usdc(&layer).expect("crate write");
	let dir = std::env::temp_dir().join("oa_usd_usdcat_check");
	std::fs::create_dir_all(&dir).expect("temp dir");
	let file = dir.join("written.usdc");
	std::fs::write(&file, &bytes).expect("write");
	let status = std::process::Command::new("usdcat")
		.arg("--loadOnly")
		.arg(&file)
		.status()
		.expect("usdcat");
	assert!(status.success(), "usdcat rejected our crate");
}

#[test]
fn usda_parses_over_and_class_specifiers() {
	let layer = parse_usda(
		br#"#usda 1.0
class "Base" ()
{
}
over "Inst" ()
{
}
"#,
	)
	.expect("parse");
	let class = layer.spec("/Base").expect("class spec");
	assert_eq!(class.spec_type, crate::usd::model::UsdSpecType::Prim);
	assert_eq!(
		class.field("specifier").and_then(UsdValue::as_str),
		Some("class")
	);
	assert_eq!(
		layer
			.spec("/Inst")
			.and_then(|s: &UsdSpec| s.field("specifier"))
			.and_then(UsdValue::as_str),
		Some("over")
	);
}
