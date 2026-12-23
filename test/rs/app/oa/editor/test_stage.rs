use super::*;
use oa::{render::evaluate_xform, vlm::Vec3};

/// Position of a prim's local transform in `layer`.
fn stage_position(layer: &UsdLayer, path: &str) -> Option<[f32; 3]> {
	layer.spec(path)?;
	let (t, _) = evaluate_xform(layer, path).ok()?;
	let p = t.position();
	Some([p.x, p.y, p.z])
}

const SOURCE: &str = r#"#usda 1.0
(
    defaultPrim = "Prop"
)
def Xform "Prop" {
    double3 xformOp:translate = (0, 2, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Material "Finish" {}
    def "Detail" (
        prepend references = @./detail.usda@
    ) {}
    def Mesh "Triangle" {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        rel material:binding = </Prop/Finish>
    }
}
"#;

#[test]
fn stage_assembly_saves_arcs_and_preserves_placements_on_refresh() -> Result<()> {
	let dir = tempfile::tempdir().unwrap();
	let assets = dir.path().join("assets");
	fs::create_dir(&assets).unwrap();
	fs::write(
		assets.join("detail.usda"),
		"#usda 1.0\n(defaultPrim = \"Detail\")\ndef Xform \"Detail\" {}\n",
	)
	.unwrap();
	let source = assets.join("prop.usda");
	let level = dir.path().join("level.usda");
	fs::write(&source, SOURCE).unwrap();
	let mut stage = LevelStage::open(&level, true)?;
	assert!(stage.evaluate(&stage.layer)?.scene().meshes.is_empty());
	for group in ["Left", "Right"] {
		let (next, parent) = stage.add("/World", group, None)?;
		stage.commit(next);
		let (next, _) = stage.add(&parent, "Prop", Some(("./assets/prop.usda", "")))?;
		stage.commit(next);
	}
	let left = "/World/Left/Prop";
	let right = "/World/Right/Prop";
	let mut moved = stage.layer.clone();
	LevelStage::set_translation(&mut moved, left, [3.0, 0.0, 0.0])?;
	stage.commit(moved);
	stage.apply_history(false);
	assert_eq!(stage_position(&stage.layer, left), Some([0.0; 3]));
	stage.apply_history(true);
	assert_eq!(stage_position(&stage.layer, left), Some([3.0, 0.0, 0.0]));
	assert_eq!(stage_position(&stage.layer, right), Some([0.0; 3]));

	assert!(
		stage
			.add(
				"/World",
				"Missing",
				Some(("assets/prop.usda", "/NoSuchPrim"))
			)
			.is_err()
	);
	assert!(
		stage
			.add("/World", "Missing", Some(("../prop.usda", "")))
			.is_err()
	);
	stage.save()?;
	assert_eq!(fs::read_to_string(&source).unwrap(), SOURCE);
	let text = fs::read_to_string(&level).unwrap();
	assert_eq!(text.matches("@./assets/prop.usda@</Prop>").count(), 2);
	assert!(!text.contains("faceVertexIndices"));

	let reopened = LevelStage::open(&level, false)?;
	let asset = reopened.evaluate(&reopened.layer)?;
	assert_eq!(asset.scene().meshes.len(), 2);
	assert_eq!(
		asset
			.scene()
			.nodes
			.iter()
			.filter(|node| node.mesh.0 != 0 && node.material.is_some())
			.count(),
		2
	);
	let world = Stage::open(&level)?;
	assert!(world.prim(&format!("{left}/Asset/Triangle")).is_some());
	assert_eq!(
		world
			.prim(&format!("{left}/Asset/Detail"))
			.unwrap()
			.type_name(),
		"Xform"
	);
	assert_eq!(
		world
			.prim(&format!("{left}/Asset/Triangle"))
			.unwrap()
			.targets("material:binding"),
		Some(vec![format!("{left}/Asset/Finish")])
	);

	if let Ok(output) = std::process::Command::new("usdcat")
		.arg("--flatten")
		.arg(&level)
		.output()
	{
		assert!(
			output.status.success(),
			"{}",
			String::from_utf8_lossy(&output.stderr)
		);
		let oracle = Stage::open_bytes(&output.stdout)?;
		for placement in [left, right] {
			let mesh = format!("{placement}/Asset/Triangle");
			let detail = format!("{placement}/Asset/Detail");
			assert_eq!(
				oracle.prim(&detail).unwrap().type_name(),
				world.prim(&detail).unwrap().type_name()
			);
			assert_eq!(
				oracle.prim(&mesh).unwrap().type_name(),
				world.prim(&mesh).unwrap().type_name()
			);
			assert_eq!(
				oracle.prim(&mesh).unwrap().targets("material:binding"),
				world.prim(&mesh).unwrap().targets("material:binding")
			);
			assert_eq!(
				oracle.layer().attr_value(placement, TRANSLATE),
				world.layer().attr_value(placement, TRANSLATE)
			);
		}
	}

	fs::write(&source, SOURCE.replace("(0, 2, 0)", "(0, 4, 0)")).unwrap();
	let refreshed = reopened.evaluate(&reopened.layer)?;
	assert_eq!(
		refreshed
			.scene()
			.nodes
			.iter()
			.filter(|node| node.name == "Asset" && node.local_transform.position().y == 4.0)
			.count(),
		2
	);
	assert_eq!(stage_position(&reopened.layer, left), Some([3.0, 0.0, 0.0]));
	fs::rename(&source, assets.join("moved.usda")).unwrap();
	assert!(reopened.evaluate(&reopened.layer).is_err());
	Ok(())
}

#[test]
fn stage_save_refuses_new_collision_and_external_changes() -> Result<()> {
	let dir = tempfile::tempdir().unwrap();
	let level = dir.path().join("level.usda");
	let mut stage = LevelStage::open(&level, true)?;
	fs::write(&level, SOURCE).unwrap();
	assert!(stage.save().is_err());
	assert_eq!(fs::read_to_string(&level).unwrap(), SOURCE);
	let mut stage = LevelStage::open(&level, false)?;
	fs::write(&level, "#usda 1.0\n").unwrap();
	assert!(stage.save().is_err());
	assert_eq!(fs::read_to_string(&level).unwrap(), "#usda 1.0\n");
	Ok(())
}

#[test]
fn stage_sublayer_edits_compose_in_order_and_preserve_source_files() -> Result<()> {
	let dir = tempfile::tempdir().unwrap();
	let root = dir.path().join("level.usda");
	let weak = r#"#usda 1.0
def Xform "Shared" {
    double3 xformOp:translate = (2, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
"#;
	let strong = weak.replace("(2, 0, 0)", "(5, 0, 0)");
	fs::write(dir.path().join("weak.usda"), weak).unwrap();
	fs::write(dir.path().join("strong.usda"), &strong).unwrap();
	let mut stage = LevelStage::open(&root, true)?;
	assert!(stage.is_dirty());
	stage.save()?;
	assert!(!stage.is_dirty());
	for path in ["weak.usda", "./strong.usda"] {
		let next = stage.edit_sublayers(SublayerEdit::Load(path))?;
		stage.evaluate(&next)?;
		stage.commit(next);
	}
	let shared_x = |stage: &LevelStage| -> Result<f32> {
		let evaluated = stage.evaluate(&stage.layer)?;
		let node = evaluated
			.scene()
			.nodes
			.iter()
			.find(|n| n.name == "Shared")
			.expect("composed prim");
		Ok(node.local_transform.position().x)
	};
	assert_eq!(stage.sublayers(), ["./strong.usda", "weak.usda"]);
	assert_eq!(shared_x(&stage)?, 5.0);
	for rejected in ["strong.usda", "missing.usda", "../weak.usda", "level.usda"] {
		assert!(stage.edit_sublayers(SublayerEdit::Load(rejected)).is_err());
	}
	fs::write(
		dir.path().join("cycle.usda"),
		"#usda 1.0\n(subLayers = [@./level.usda@])\n",
	)
	.unwrap();
	let cycle = stage.edit_sublayers(SublayerEdit::Load("cycle.usda"))?;
	assert!(stage.evaluate(&cycle).is_err());
	assert_eq!(stage.sublayers(), ["./strong.usda", "weak.usda"]);

	let next = stage.edit_sublayers(SublayerEdit::Move { from: 0, to: 1 })?;
	stage.commit(next);
	assert_eq!(shared_x(&stage)?, 2.0);
	stage.save()?;
	assert!(!stage.is_dirty());
	stage.apply_history(false);
	assert!(stage.is_dirty());
	assert_eq!(shared_x(&stage)?, 5.0);
	stage.apply_history(true);
	assert!(!stage.is_dirty());
	assert_eq!(shared_x(&stage)?, 2.0);
	let next = stage.edit_sublayers(SublayerEdit::Remove(0))?;
	stage.commit(next);
	assert_eq!(shared_x(&stage)?, 5.0);
	assert!(stage.is_dirty());

	let reopened = LevelStage::open(&root, false)?;
	assert_eq!(reopened.sublayers(), ["weak.usda", "./strong.usda"]);
	assert_eq!(shared_x(&reopened)?, 2.0);
	assert_eq!(
		fs::read_to_string(dir.path().join("weak.usda")).unwrap(),
		weak
	);
	assert_eq!(
		fs::read_to_string(dir.path().join("strong.usda")).unwrap(),
		strong
	);
	let text = fs::read_to_string(&root).unwrap();
	assert!(text.contains("subLayers") && !text.contains("def Xform \"Shared\""));
	Ok(())
}

#[test]
fn stage_opens_ascii_usd_by_file_or_same_named_directory() -> Result<()> {
	let temp = tempfile::tempdir().unwrap();
	let folder = temp.path().join("Kitchen_set");
	fs::create_dir(&folder).unwrap();
	let path = folder.join("Kitchen_set.usd");
	fs::write(&path, SOURCE).unwrap();
	fs::write(folder.join("Kitchen_set_instanced.usd"), SOURCE).unwrap();
	assert_eq!(
		LevelStage::open(&path, false)?.path(),
		path.canonicalize().unwrap()
	);
	assert_eq!(
		LevelStage::open(&folder, false)?.path(),
		path.canonicalize().unwrap()
	);
	Ok(())
}

#[test]
fn stage_reads_crate_and_package_roots_without_rewriting_them() -> Result<()> {
	let temp = tempfile::tempdir().unwrap();
	let crate_bytes = oa::usd::write_usdc(&parse_usda(b"#usda 1.0\ndef Xform \"World\" {}\n")?)?;
	let package = oa::usd::write_usdz(&[("scene.usdc".into(), crate_bytes.clone())])?;
	for (name, bytes) in [
		("scene.usdc", &crate_bytes),
		("binary.usd", &crate_bytes),
		("scene.usdz", &package),
	] {
		let path = temp.path().join(name);
		fs::write(&path, bytes).unwrap();
		let mut stage = LevelStage::open(&path, false)?;
		assert!(stage.layer.spec("/World").is_some());
		assert!(
			stage
				.evaluate(&stage.layer)?
				.scene()
				.nodes
				.iter()
				.any(|node| node.name == "World")
		);
		assert!(!stage.is_writable());
		assert!(stage.save().is_err());
		assert_eq!(fs::read(&path).unwrap(), *bytes);
	}
	Ok(())
}

#[test]
fn stage_transform_writes_canonical_ops_and_collapses_matrix_stacks() -> Result<()> {
	let dir = tempfile::tempdir().unwrap();
	let level = dir.path().join("level.usda");
	let mut stage = LevelStage::open(&level, true)?;
	let (next, group) = stage.add("/World", "Group", None)?;
	stage.commit(next);
	let (next, prim) = stage.add(&group, "Prop", None)?;
	stage.commit(next);

	let mut t = Transform::new();
	t.set_position(Vec3 {
		x: 1.0,
		y: 2.0,
		z: 3.0,
	});
	t.set_rotation_degrees(
		Vec3 {
			x: 0.0,
			y: 90.0,
			z: 0.0,
		},
		RotationOrder::Xyz,
	);
	t.set_scale(Vec3 {
		x: 2.0,
		y: 2.0,
		z: 2.0,
	});
	assert!(LevelStage::set_transform(&mut stage.layer.clone(), "/World/Missing", &t).is_err());

	// The placement stack stays in translate/rotateXYZ/scale form.
	let mut layer = stage.layer.clone();
	LevelStage::set_transform(&mut layer, &prim, &t)?;
	let order = layer
		.attr_value(&prim, "xformOpOrder")
		.and_then(|v| v.as_tokens().map(<[String]>::to_vec))
		.unwrap_or_default();
	assert_eq!(
		order,
		["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]
	);
	let (back, _) = evaluate_xform(&layer, &prim)?;
	assert_eq!(back.position(), t.position());
	let back_rot = back.rotation_degrees(RotationOrder::Xyz);
	for (a, b) in [
		(back_rot.x, 0.0),
		(back_rot.y, 90.0),
		(back_rot.z, 0.0),
		(back.scale().x, 2.0),
		(back.scale().y, 2.0),
		(back.scale().z, 2.0),
	] {
		assert!((a - b).abs() < 0.01, "{a} != {b}");
	}

	// An authored matrix stack collapses to a single exact xformOp:transform.
	let mut layer = stage.layer.clone();
	layer.create_attribute(
		&prim,
		"xformOp:transform",
		"matrix4d",
		UsdValue::Matrix4d([[0.0; 4]; 4]),
	);
	layer.create_attribute(
		&prim,
		"xformOpOrder",
		"token[]",
		UsdValue::TokenArray(vec!["xformOp:transform".to_owned()]),
	);
	LevelStage::set_transform(&mut layer, &prim, &t)?;
	let order = layer
		.attr_value(&prim, "xformOpOrder")
		.and_then(|v| v.as_tokens().map(<[String]>::to_vec))
		.unwrap_or_default();
	assert_eq!(order, ["xformOp:transform"]);
	let m = layer
		.attr_value(&prim, "xformOp:transform")
		.and_then(|v| v.as_mat4())
		.unwrap();
	assert_eq!([m.m[3][0], m.m[3][1], m.m[3][2]], [1.0, 2.0, 3.0]);
	Ok(())
}

#[test]
fn stage_save_as_writes_edited_layer_and_reopens_writable() -> Result<()> {
	let dir = tempfile::tempdir().unwrap();
	let assets = dir.path().join("assets");
	fs::create_dir(&assets).unwrap();
	fs::write(
		assets.join("detail.usda"),
		"#usda 1.0\n(defaultPrim = \"Detail\")\ndef Xform \"Detail\" {}\n",
	)
	.unwrap();
	fs::write(assets.join("prop.usda"), SOURCE).unwrap();
	let level = dir.path().join("level.usda");
	let mut stage = LevelStage::open(&level, true)?;
	let (next, prim) = stage.add("/", "Prop", Some(("./assets/prop.usda", "")))?;
	stage.commit(next);
	let mut layer = stage.layer.clone();
	let mut t = Transform::default();
	t.set_position(Vec3 {
		x: 4.0,
		y: 5.0,
		z: 6.0,
	});
	LevelStage::set_transform(&mut layer, &prim, &t)?;
	stage.commit(layer);
	assert!(stage.is_dirty());

	// Save As emits the committed layer; the copy reopens editable.
	let copy = dir.path().join("copy.usda");
	stage.save_as(&copy)?;
	let copy_stage = LevelStage::open(&copy, false)?;
	assert!(copy_stage.is_writable());
	assert!(!copy_stage.is_dirty());
	assert_eq!(
		stage_position(&copy_stage.layer, &prim),
		Some([4.0, 5.0, 6.0])
	);

	// The original session keeps its dirty state — nothing wrote its source.
	assert!(stage.is_dirty());
	Ok(())
}
