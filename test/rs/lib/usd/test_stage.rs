//! External-style tests for the public `oa::usd` surface: authoring,
//! codecs, `UsdzPackage`, `Stage`, and the `skel` adapter. These exercise
//! `oa::usd::*` exactly as a consumer would (no `crate::` internals).

use oa::usd::{
	SkelClipChannels, Stage, UsdLayer, UsdValue, UsdzPackage, emit_usda, parse_usda, parse_usdc,
	skel, unique_prim_name, write_usdc, write_usdz,
};

fn demo_layer() -> UsdLayer {
	let mut layer = UsdLayer::new();
	{
		let root = layer.pseudo_root_mut();
		root.fields.insert(
			"defaultPrim".to_owned(),
			UsdValue::Token("World".to_owned()),
		);
		root
			.fields
			.insert("upAxis".to_owned(), UsdValue::Token("Y".to_owned()));
		root
			.fields
			.insert("metersPerUnit".to_owned(), UsdValue::Double(1.0));
	}
	layer.define_prim("/World", "Xform");
	layer.define_prim("/World/Cube", "Mesh");
	layer.create_attribute(
		"/World/Cube",
		"points",
		"point3f[]",
		UsdValue::Vec3fArray(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
	);
	layer.create_attribute(
		"/World/Cube",
		"faceVertexCounts",
		"int[]",
		UsdValue::IntArray(vec![3]),
	);
	layer
}

#[test]
fn authored_layer_round_trips_usda_and_usdc() {
	let layer = demo_layer();

	let text = emit_usda(&layer).expect("emit usda");
	assert!(text.starts_with("#usda 1.0"));
	let reparsed = parse_usda(text.as_bytes()).expect("parse emitted usda");
	let points = reparsed.attr_value("/World/Cube", "points");
	assert!(matches!(points, Some(UsdValue::Vec3fArray(v)) if v.len() == 3));

	let crate_bytes = write_usdc(&layer).expect("write usdc");
	assert!(crate_bytes.starts_with(b"PXR-USDC"));
	let reparsed = parse_usdc(&crate_bytes).expect("parse emitted usdc");
	assert!(matches!(
		reparsed.attr_value("/World/Cube", "faceVertexCounts"),
		Some(UsdValue::IntArray(v)) if v == &[3]
	));
}

#[test]
fn write_usdz_produces_parseable_package() {
	let layer = demo_layer();
	let crate_bytes = write_usdc(&layer).expect("write usdc");
	let archive = write_usdz(&[
		("scene.usdc".to_owned(), crate_bytes.clone()),
		("textures/0.png".to_owned(), vec![0x89, 0x50, 0x4e, 0x47]),
	])
	.expect("write usdz");

	let pkg = UsdzPackage::parse(&archive).expect("parse usdz");
	assert_eq!(pkg.root_bytes(), crate_bytes.as_slice());
	assert_eq!(pkg.get("textures/0.png").map(|b| b.len()), Some(4));
}

#[test]
fn stage_open_bytes_inspects_and_edits() {
	let mut stage =
		Stage::open_bytes(emit_usda(&demo_layer()).unwrap().as_bytes()).expect("open stage");

	let prim = stage.prim("/World/Cube").expect("cube prim");
	assert_eq!(prim.name(), "Cube");
	assert_eq!(prim.type_name(), "Mesh");
	assert_eq!(prim.specifier(), "def");
	assert_eq!(prim.children(), &[] as &[String]);
	assert!(matches!(
		prim.attribute("points"),
		Some(UsdValue::Vec3fArray(v)) if v.len() == 3
	));

	assert_eq!(stage.prim_paths(), vec!["/World", "/World/Cube"]);

	// Edit through the facade, then re-save and re-open.
	stage
		.layer_mut()
		.create_attribute("/World/Cube", "doubleSided", "bool", UsdValue::Bool(true));
	let saved = stage.save_bytes("usdc").expect("save usdc");
	let reopened = Stage::open_bytes(&saved).expect("reopen stage");
	assert!(matches!(
		reopened
			.prim("/World/Cube")
			.and_then(|p| p.attribute("doubleSided")),
		Some(UsdValue::Bool(true))
	));
}

#[test]
fn skel_adapter_authors_skeleton_and_clip() {
	let paths = vec!["root".to_owned(), "root/child".to_owned()];
	let identity = [[0.0_f64; 4]; 4];
	let bind = {
		let mut m = identity;
		m[0][0] = 1.0;
		m[1][1] = 1.0;
		m[2][2] = 1.0;
		m[3][3] = 1.0;
		vec![m, m]
	};
	let rest = bind.clone();

	let mut layer = UsdLayer::new();
	layer.define_prim("/Rig", "SkelRoot");
	skel::add_skeleton(
		&mut layer,
		"/Rig/Skeleton",
		&paths,
		&bind,
		&rest,
		Some("/Rig/Animation"),
	)
	.expect("add skeleton");

	let translations: Vec<[f32; 3]> = vec![
		[0.0, 0.0, 0.0],
		[0.0, 1.0, 0.0],
		[0.1, 0.0, 0.0],
		[0.1, 1.0, 0.0],
	];
	let rotations = vec![[0.0, 0.0, 0.0, 1.0]; 2];
	let scales = vec![[1.0, 1.0, 1.0]; 2];
	skel::add_skel_animation(
		&mut layer,
		"/Rig/Animation",
		&SkelClipChannels {
			joint_paths: &paths,
			time_codes: &[0.0, 1.0],
			translations: &translations,
			rotations: &rotations,
			scales: &scales,
		},
	)
	.expect("add clip");

	let text = emit_usda(&layer).expect("emit");
	assert!(text.contains("def Skeleton"));
	assert!(text.contains("SkelBindingAPI"));
	assert!(text.contains("skel:animationSource"));
	assert!(text.contains("translations.timeSamples"));

	// The emitted rig parses back through the codec.
	let reparsed = parse_usda(text.as_bytes()).expect("reparse");
	let spec = reparsed
		.property("/Rig/Animation", "translations")
		.expect("translations attr");
	assert!(spec.time_samples().is_some_and(|s| s.len() == 2));
}

#[test]
fn unique_prim_name_sanitizes_and_dedupes() {
	let mut used = std::collections::HashSet::new();
	assert_eq!(
		unique_prim_name("my node!", "Fallback", &mut used),
		"my_node"
	);
	assert_eq!(
		unique_prim_name("my node!", "Fallback", &mut used),
		"my_node_2"
	);
	assert_eq!(unique_prim_name("9lives", "Fallback", &mut used), "_9lives");
	assert_eq!(unique_prim_name("///", "Fallback", &mut used), "Fallback");
}
