use oa::{
	AlphaMode, ErrorKind, SurfaceMaterial, TextureHandle,
	render::{decode_materialx, encode_materialx},
};

fn document(inputs: &str) -> String {
	format!(
		r#"<?xml version="1.0"?>
<materialx version="1.39">
  <surfacematerial name="Coated" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="OpenPBR" />
  </surfacematerial>
  <open_pbr_surface name="OpenPBR" type="surfaceshader">
    {inputs}
  </open_pbr_surface>
</materialx>"#
	)
}

#[test]
fn materialx_openpbr_defaults_apply_to_unconnected_inputs() -> oa::Result<()> {
	let material = decode_materialx(document("").as_bytes())?;
	assert_eq!(
		material,
		SurfaceMaterial {
			base_color: [0.8; 3],
			metalness: 0.0,
			roughness: 0.3,
			diffuse_roughness: 0.0,
			specular_ior: 1.5,
			specular_anisotropy: 0.0,
			specular_color: [1.0; 3],
			transmission_weight: 0.0,
			transmission_color: [1.0; 3],
			emission_color: [1.0; 3],
			emission_scale: 0.0,
			coat_weight: 0.0,
			coat_roughness: 0.0,
			coat_ior: 1.6,
			coat_color: [1.0; 3],
			sheen_weight: 0.0,
			sheen_color: [1.0; 3],
			sheen_roughness: 0.5,
			subsurface_weight: 0.0,
			subsurface_color: [0.8; 3],
			subsurface_radius: [1.0, 0.5, 0.25],
			opacity: 1.0,
			..SurfaceMaterial::default()
		}
	);
	Ok(())
}

#[test]
fn materialx_authored_surface_maps_into_oa_and_round_trips() -> oa::Result<()> {
	let xml = document(
		r#"
	<input name="base_weight" type="float" value="1.0" />
	<input name="base_color" type="color3" value="0.12, .4, 7e-1" />
	<input name="base_metalness" type="float" value="0.6" />
	<input name="base_diffuse_roughness" type="float" value="0.14" />
	<input name="specular_color" type="color3" value="0.1, 0.2, 0.3" />
	<input name="specular_roughness" type="float" value="0.28" />
	<input name="specular_ior" type="float" value="1.4" />
	<input name="specular_roughness_anisotropy" type="float" value="0.3" />
	<input name="coat_weight" type="float" value="0.41" />
	<input name="coat_color" type="color3" value="0.93, 0.92, 0.91" />
	<input name="coat_roughness" type="float" value="0.25" />
	<input name="coat_ior" type="float" value="1.55" />
	<input name="fuzz_weight" type="float" value="0.15" />
	<input name="fuzz_color" type="color3" value="0.2, 0.3, 0.4" />
	<input name="fuzz_roughness" type="float" value="0.85" />
	<input name="subsurface_weight" type="float" value="0.63" />
	<input name="subsurface_color" type="color3" value="0.2, 0.4, 0.6" />
	<input name="subsurface_radius" type="float" value="4" />
	<input name="subsurface_radius_scale" type="color3" value=".5, .25, 1" />
	<input name="emission_luminance" type="float" value="12" />
	<input name="emission_color" type="color3" value=".5, .2, .25" />
	<input name="geometry_opacity" type="float" value=".8" />
"#,
	);
	let expected = SurfaceMaterial {
		base_color: [0.12, 0.4, 0.7],
		metalness: 0.6,
		diffuse_roughness: 0.14,
		specular_color: [0.1, 0.2, 0.3],
		roughness: 0.28,
		specular_ior: 1.4,
		specular_anisotropy: 0.3,
		coat_weight: 0.41,
		coat_color: [0.93, 0.92, 0.91],
		coat_roughness: 0.25,
		coat_ior: 1.55,
		sheen_weight: 0.15,
		sheen_color: [0.2, 0.3, 0.4],
		sheen_roughness: 0.85,
		subsurface_weight: 0.63,
		subsurface_color: [0.2, 0.4, 0.6],
		subsurface_radius: [2.0, 1.0, 4.0],
		emission_scale: 12.0,
		emission_color: [0.5, 0.2, 0.25],
		opacity: 0.8,
		alpha_mode: AlphaMode::Blend,
		..SurfaceMaterial::default()
	};
	assert_eq!(decode_materialx(xml.as_bytes())?, expected);
	let encoded = encode_materialx("Coated", &expected)?;
	assert_eq!(decode_materialx(encoded.as_bytes())?, expected);
	Ok(())
}

#[test]
fn materialx_only_admits_thin_walled_transmission() -> oa::Result<()> {
	let xml = document(
		r#"<input name="geometry_thin_walled" type="boolean" value="true" />
	<input name="transmission_weight" type="float" value="0.65" />
	<input name="transmission_color" type="color3" value="0.5, 0.75, 1" />"#,
	);
	let material = decode_materialx(xml.as_bytes())?;
	assert_eq!(material.transmission_weight, 0.65);
	assert_eq!(material.transmission_color, [0.5, 0.75, 1.0]);
	assert_eq!(material.transmission_thickness, 0.0);
	assert_eq!(material.transmission_depth, 0.0);
	let encoded = encode_materialx("Thin", &material)?;
	assert_eq!(decode_materialx(encoded.as_bytes())?, material);
	let solid = xml.replace(r#"value="true""#, r#"value="false""#);
	assert!(decode_materialx(solid.as_bytes()).is_err());
	Ok(())
}

#[test]
fn materialx_rejects_unsupported_or_malformed_documents() {
	for input in [
		r#"<input name="base_color" type="color3" nodename="texture" />"#,
		r#"<input name="base_color" type="color3" value="1, 0, 0, 1" />"#,
		r#"<input name="base_color" type="color3" value="1 0 0" />"#,
		r#"<input name="base_color" type="color3" value="1, 0, 0" colorspace="acescg" />"#,
		r#"<input name="base_color" type="color3" value="1, 0, 0" unit="meter" />"#,
		r#"<input name="base_weight" type="float" value="0.2" />"#,
		r#"<input name="specular_roughness" type="float" value="NaN" />"#,
		r#"<input name="base_metalness" type="float" value="1.1" />"#,
		r#"<input name="subsurface_radius" type="float" value="-1" />"#,
		r#"<input name="geometry_thin_walled" type="boolean" value="true" />
		    <input name="subsurface_weight" type="float" value="0.4" />"#,
		r#"<input name="geometry_opacity" type="float" value="1" />
		    <input name="geometry_opacity" type="float" value="0.5" />"#,
		r#"<input name="geometry_opacity" type="float" value="1"></broken>"#,
	] {
		let error = decode_materialx(document(input).as_bytes()).expect_err(input);
		assert_eq!(error.kind(), ErrorKind::InvalidArgument, "{error}");
	}
	let empty = document("");
	for invalid in [
		empty.replace(r#"nodename="OpenPBR""#, r#"nodename="Missing""#),
		empty.replace(r#"version="1.39""#, r#"version="1.38""#),
		empty.replace("<open_pbr_surface", r#"<open_pbr_surface version="1.1.1""#),
		empty.replace("<materialx", r#"<materialx colorspace="srgb_rec709_scene""#),
		empty.replace("</materialx>", r#"<nodegraph name="Extra" /></materialx>"#),
		empty.replace(
			"</materialx>",
			r#"<xi:include xmlns:xi="http://www.w3.org/2001/XInclude" href="other.mtlx" /></materialx>"#,
		),
		empty.replace(
			"<materialx",
			r#"<!DOCTYPE materialx [<!ENTITY external SYSTEM "file:///no-read">]><materialx"#,
		),
		empty.replace(
			"</materialx>",
			&format!("{}</materialx>", "<!--x-->".repeat(256)),
		),
	] {
		assert!(decode_materialx(invalid.as_bytes()).is_err(), "{invalid}");
	}
	assert!(decode_materialx(&[0xff]).is_err());
	assert!(decode_materialx(&vec![b' '; 65_537]).is_err());
}

#[test]
fn materialx_rejects_lossy_export_and_preserves_oa_defaults() -> oa::Result<()> {
	let defaults = SurfaceMaterial::default();
	let xml = encode_materialx("_Defaults", &defaults)?;
	assert_eq!(decode_materialx(xml.as_bytes())?, defaults);
	for name in ["", "1coat", "other:coat", "quote\"", "two words"] {
		assert!(encode_materialx(name, &defaults).is_err());
	}
	for surface in [
		SurfaceMaterial {
			base_color_texture: Some(TextureHandle(1)),
			..defaults.clone()
		},
		SurfaceMaterial {
			alpha_mode: AlphaMode::AlphaTest,
			..defaults.clone()
		},
		SurfaceMaterial {
			transmission_weight: 0.5,
			transmission_thickness: 1.0,
			..defaults.clone()
		},
		SurfaceMaterial {
			uv_rotation: 0.1,
			..defaults.clone()
		},
		SurfaceMaterial {
			specular_anisotropy_rotation: 0.1,
			..defaults.clone()
		},
		SurfaceMaterial {
			emission_color: [2.0, 0.5, 0.5],
			..defaults
		},
	] {
		assert!(
			encode_materialx("Unsupported", &surface).is_err(),
			"{surface:?}"
		);
	}
	Ok(())
}

#[test]
fn materialx_graph_decodes_connections_and_positions() -> oa::Result<()> {
	use oa::render::{MaterialXInputValue, decode_materialx_graph};
	let xml = r#"<?xml version="1.0"?>
<materialx version="1.39">
  <nodegraph name="ng">
    <constant name="c1" type="color3" xpos="10" ypos="20">
      <input name="value" type="color3" value="0.2, 0.4, 0.6" />
    </constant>
    <image name="img" type="color3">
      <input name="file" type="filename" value="albedo.png" />
    </image>
    <multiply name="mul" type="color3">
      <input name="in1" type="color3" nodename="c1" />
      <input name="in2" type="color3" nodename="img" output="out" />
    </multiply>
    <output name="o1" type="color3" nodename="mul" />
  </nodegraph>
  <open_pbr_surface name="Shader" type="surfaceshader">
    <input name="base_color" type="color3" nodegraph="ng" output="o1" />
    <input name="base_metalness" type="float" value="0.5" />
  </open_pbr_surface>
  <surfacematerial name="Mat" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="Shader" />
  </surfacematerial>
</materialx>"#;
	let graph = decode_materialx_graph(xml.as_bytes())?;
	assert_eq!(graph.material_name, "Mat");
	assert_eq!(graph.nodes.len(), 3);
	assert_eq!(graph.nodes[0].pos, Some([10.0, 20.0]));
	let base = &graph.shader_inputs[0];
	assert_eq!(
		base.value,
		MaterialXInputValue::Node {
			node: "mul".to_owned(),
			output: String::new()
		}
	);
	assert_eq!(
		graph.shader_inputs[1].value,
		MaterialXInputValue::Literal("0.5".to_owned())
	);
	let mul_in2 = &graph.nodes[2].inputs[1];
	assert_eq!(
		mul_in2.value,
		MaterialXInputValue::Node {
			node: "img".to_owned(),
			output: "out".to_owned()
		}
	);
	// Encode and decode again — structure survives.
	let xml2 = oa::render::encode_materialx_graph("Mat", &graph)?;
	let graph2 = decode_materialx_graph(xml2.as_bytes())?;
	assert_eq!(graph2.nodes.len(), 3);
	assert_eq!(graph2.shader_inputs.len(), 2);
	assert!(matches!(
		graph2.shader_inputs[0].value,
		MaterialXInputValue::Node { .. }
	));
	Ok(())
}

#[test]
fn materialx_graph_rejects_dangling_and_unknown_nodes() {
	use oa::render::decode_materialx_graph;
	let base = |inner: &str| {
		format!(
			r#"<materialx version="1.39">{inner}<open_pbr_surface name="S" type="surfaceshader" />
<surfacematerial name="M" type="material"><input name="surfaceshader" type="surfaceshader" nodename="S" /></surfacematerial></materialx>"#
		)
	};
	for bad in [
		base(r#"<swizzle name="x" type="float" />"#),
		base(r#"<constant name="c" type="float" /><constant name="c" type="float" />"#),
		base(r#"<open_pbr_surface_dup />"#),
	] {
		assert!(decode_materialx_graph(bad.as_bytes()).is_err(), "{bad}");
	}
	// Dangling connection: shader input references a missing node.
	let dangling = r#"<materialx version="1.39">
<open_pbr_surface name="S" type="surfaceshader"><input name="base_color" type="color3" nodename="ghost" /></open_pbr_surface>
<surfacematerial name="M" type="material"><input name="surfaceshader" type="surfaceshader" nodename="S" /></surfacematerial>
</materialx>"#;
	assert!(decode_materialx_graph(dangling.as_bytes()).is_err());
}
