use oa::input::{INPUT_MOD_CTRL, INPUT_MOD_SHIFT, InputEvent, InputEventKind, Key};

use super::*;
use crate::editor::graph::{doc::GraphCommand, material::MaterialDomain};

fn ev(kind: InputEventKind, x: f32, y: f32, button: i32) -> InputEvent {
	InputEvent {
		kind,
		mouse_x: x,
		mouse_y: y,
		button,
		..Default::default()
	}
}

fn doc_with_seed() -> NodeDocument {
	let mut doc = NodeDocument::new();
	let _ = doc.execute(GraphCommand::AddNode {
		type_name: "surfacematerial".to_owned(),
		display_name: "Surface Material".to_owned(),
		pos: [0.0; 2],
		attrs: Vec::new(),
	});
	doc
}

/// Drive the pane's click path headlessly — hit-test, marquee, drag, and
/// palette/shortcut dispatch must all complete bounded work (regression
/// for the reported click hang).
#[test]
fn click_cycle_is_bounded() {
	let mut canvas = NodeCanvas::new();
	let domain = MaterialDomain::new();
	let mut doc = doc_with_seed();
	canvas.rect = Rect::new([100.0, 100.0], [500.0, 500.0]);
	// LMB drag across the canvas (marquee) then release.
	for e in [
		ev(InputEventKind::MouseMove, 300.0, 300.0, 0),
		ev(InputEventKind::MouseDown, 300.0, 300.0, 1),
		ev(InputEventKind::MouseMove, 320.0, 320.0, 0),
		ev(InputEventKind::MouseMove, 340.0, 340.0, 0),
		ev(InputEventKind::MouseUp, 340.0, 340.0, 1),
	] {
		canvas.pointer(&e, true, 1.0, &domain, &mut doc);
	}
	// Scissors stroke (Ctrl+Shift+LMB) across the canvas.
	let mut e = ev(InputEventKind::MouseDown, 200.0, 200.0, 1);
	e.modifiers = INPUT_MOD_CTRL | INPUT_MOD_SHIFT;
	canvas.pointer(&e, true, 1.0, &domain, &mut doc);
	for x in [220.0, 260.0, 300.0] {
		canvas.pointer(
			&ev(InputEventKind::MouseMove, x, x, 0),
			true,
			1.0,
			&domain,
			&mut doc,
		);
	}
	canvas.pointer(
		&ev(InputEventKind::MouseUp, 300.0, 300.0, 1),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	// RMB drag dollies (viewport convention) and must not open the palette.
	let zoom0 = canvas.zoom;
	canvas.pointer(
		&ev(InputEventKind::MouseDown, 300.0, 300.0, 3),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	for x in [310.0, 330.0, 360.0] {
		canvas.pointer(
			&ev(InputEventKind::MouseMove, x, 300.0, 0),
			true,
			1.0,
			&domain,
			&mut doc,
		);
	}
	canvas.pointer(
		&ev(InputEventKind::MouseUp, 360.0, 300.0, 3),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	assert!(canvas.zoom > zoom0);
	assert!(canvas.palette.is_none());
	// MMB drag pans.
	let pan0 = canvas.pan;
	canvas.pointer(
		&ev(InputEventKind::MouseDown, 300.0, 300.0, 2),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	canvas.pointer(
		&ev(InputEventKind::MouseMove, 340.0, 330.0, 0),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	canvas.pointer(
		&ev(InputEventKind::MouseUp, 340.0, 330.0, 2),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	assert_ne!(canvas.pan, pan0);
	// RMB click (no drag) on empty canvas opens the palette; Escape closes it.
	canvas.pointer(
		&ev(InputEventKind::MouseDown, 300.0, 300.0, 3),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	canvas.pointer(
		&ev(InputEventKind::MouseUp, 300.0, 300.0, 3),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	assert!(canvas.palette.is_some());
	let mut clip = || None;
	let key = |k: Key| InputEvent {
		kind: InputEventKind::KeyDown,
		key: k,
		..Default::default()
	};
	assert!(canvas.route_key(&key(Key::Escape), &mut clip, &domain, &mut doc));
	// Shortcut sweep: select-all, frame, view modes, copy/paste, undo.
	for k in [Key::A, Key::F, Key::Num1, Key::Num2, Key::Num3, Key::Num0] {
		canvas.route_key(&key(k), &mut clip, &domain, &mut doc);
	}
	let mut ctrl = key(Key::C);
	ctrl.modifiers = INPUT_MOD_CTRL;
	canvas.route_key(&ctrl, &mut clip, &domain, &mut doc);
	let mut v = key(Key::V);
	v.modifiers = INPUT_MOD_CTRL;
	let mut clip2 = || Some("OAGRAPH1:N 1 surfacematerial Surface_Material 0 0 0 S".to_owned());
	canvas.route_key(&v, &mut clip2, &domain, &mut doc);
}

#[test]
fn escape_mid_node_drag_restores_origin() {
	let mut canvas = NodeCanvas::new();
	let domain = MaterialDomain::new();
	let mut doc = doc_with_seed();
	let id = doc.nodes[0].id;
	let origin = doc.nodes[0].pos;
	canvas.rect = Rect::new([0.0, 0.0], [800.0, 600.0]);
	canvas.pan = [-100.0, -100.0];
	// Click inside the node body (`pos = [0, 0]`, screen = [100, 100]).
	canvas.pointer(
		&ev(InputEventKind::MouseDown, 120.0, 116.0, 1),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	canvas.pointer(
		&ev(InputEventKind::MouseMove, 220.0, 196.0, 0),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	assert_ne!(doc.find_node(id).unwrap().pos, origin);
	let mut clip = || None;
	let esc = InputEvent {
		kind: InputEventKind::KeyDown,
		key: Key::Escape,
		..Default::default()
	};
	assert!(canvas.route_key(&esc, &mut clip, &domain, &mut doc));
	assert_eq!(doc.find_node(id).unwrap().pos, origin);
}

#[test]
fn duplicate_strips_colliding_material_id() {
	let mut doc = NodeDocument::new();
	let Ok(GraphOutcome::Created(first)) = doc.execute(GraphCommand::AddNode {
		type_name: "surfacematerial".to_owned(),
		display_name: "MatA".to_owned(),
		pos: [0.0; 2],
		attrs: vec![("material_id".to_owned(), AttrValue::I(7))],
	}) else {
		panic!("expected node");
	};
	let text = doc.clipboard_copy(&[first]);
	let pasted = doc.clipboard_paste(&text, [40.0, 40.0]).unwrap();
	strip_duplicate_material_ids(&mut doc, &pasted);
	assert_eq!(
		doc.find_node(first).unwrap().attrs.get("material_id"),
		Some(&AttrValue::I(7))
	);
	assert!(
		!doc
			.find_node(pasted[0])
			.unwrap()
			.attrs
			.contains_key("material_id")
	);
}

#[test]
fn link_compatible_allows_numeric_coercion_and_blocks_cycles() {
	let domain = MaterialDomain::new();
	let mut doc = NodeDocument::new();
	let Ok(GraphOutcome::Created(a)) = doc.execute(GraphCommand::AddNode {
		type_name: "add".to_owned(),
		display_name: "Add".to_owned(),
		pos: [0.0; 2],
		attrs: Vec::new(),
	}) else {
		panic!();
	};
	let Ok(GraphOutcome::Created(b)) = doc.execute(GraphCommand::AddNode {
		type_name: "multiply".to_owned(),
		display_name: "Mul".to_owned(),
		pos: [200.0, 0.0],
		attrs: Vec::new(),
	}) else {
		panic!();
	};
	doc
		.execute(GraphCommand::Connect {
			wire: GraphWire {
				src_node: a,
				src_pin: "out".to_owned(),
				dst_node: b,
				dst_pin: "a".to_owned(),
			},
		})
		.unwrap();
	let from_b_out = DragPin {
		node: b,
		pin: "out".to_owned(),
		dir: PlugDir::Output,
		dtype: PlugType::Float,
	};
	let a_in = PlugDef {
		name: "a",
		dir: PlugDir::Input,
		dtype: PlugType::Float,
	};
	assert!(!link_compatible(&from_b_out, a, &a_in, &domain, Some(&doc)));
	// Color3 output (`image.out`) can connect to Float input (`specular_roughness`).
	let roughness_in = DragPin {
		node: a,
		pin: "specular_roughness".to_owned(),
		dir: PlugDir::Input,
		dtype: PlugType::Float,
	};
	let img_out = PlugDef {
		name: "out",
		dir: PlugDir::Output,
		dtype: PlugType::Color3,
	};
	assert!(link_compatible(
		&roughness_in,
		u64::MAX,
		&img_out,
		&domain,
		None
	));
}

#[test]
fn color_expander_toggles_rgb_channel_pins_on_input_and_output() {
	let mut canvas = NodeCanvas::new();
	let domain = MaterialDomain::new();
	let mut doc = NodeDocument::new();
	let Ok(GraphOutcome::Created(img)) = doc.execute(GraphCommand::AddNode {
		type_name: "image".to_owned(),
		display_name: "ORM".to_owned(),
		pos: [0.0, 0.0],
		attrs: Vec::new(),
	}) else {
		panic!();
	};
	let Ok(GraphOutcome::Created(surf)) = doc.execute(GraphCommand::AddNode {
		type_name: "surfacematerial".to_owned(),
		display_name: "Mat".to_owned(),
		pos: [320.0, 0.0],
		attrs: Vec::new(),
	}) else {
		panic!();
	};
	doc
		.execute(GraphCommand::SetViewMode {
			ids: vec![img, surf],
			mode: ViewMode::Full,
		})
		.unwrap();
	canvas.rect = Rect::new([0.0, 0.0], [1000.0, 1000.0]);
	canvas.pan = [0.0, 0.0];

	let h_img_before = canvas.node_rect(&doc, &domain, img).unwrap().height();
	let h_surf_before = canvas.node_rect(&doc, &domain, surf).unwrap().height();

	// Click `[+]` on `ORM.out` (right side, row 0).
	let out_exp = expander_rect_canvas([0.0, 0.0], ViewMode::Full, 0, PlugDir::Output).center();
	canvas.pointer(
		&ev(InputEventKind::MouseDown, out_exp[0], out_exp[1], 1),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	canvas.pointer(
		&ev(InputEventKind::MouseUp, out_exp[0], out_exp[1], 1),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	assert!(canvas.expanded_plugs.contains(&(img, "out")));
	let h_img_after = canvas.node_rect(&doc, &domain, img).unwrap().height();
	assert!(
		(h_img_after - h_img_before - 3.0 * ROW_H).abs() < 1e-3,
		"expanding output Color3 should add 3 RGB rows"
	);

	// Click `[+]` on `Mat.base_color` (left side, row 0).
	let in_exp = expander_rect_canvas([320.0, 0.0], ViewMode::Full, 0, PlugDir::Input).center();
	canvas.pointer(
		&ev(InputEventKind::MouseDown, in_exp[0], in_exp[1], 1),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	canvas.pointer(
		&ev(InputEventKind::MouseUp, in_exp[0], in_exp[1], 1),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	assert!(canvas.expanded_plugs.contains(&(surf, "base_color")));
	let h_surf_after = canvas.node_rect(&doc, &domain, surf).unwrap().height();
	assert!(
		(h_surf_after - h_surf_before - 3.0 * ROW_H).abs() < 1e-3,
		"expanding input Color3 should add 3 RGB rows"
	);

	// Drag a wire from `ORM.out.g` (row 2 output) to `Mat.specular_roughness` (now row 5 input).
	let src_pt = canvas.pin_pos(&doc, &domain, img, "out.g").unwrap();
	let dst_pt = canvas
		.pin_pos(&doc, &domain, surf, "specular_roughness")
		.unwrap();
	canvas.pointer(
		&ev(InputEventKind::MouseDown, src_pt[0], src_pt[1], 1),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	canvas.pointer(
		&ev(InputEventKind::MouseMove, dst_pt[0], dst_pt[1], 0),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	canvas.pointer(
		&ev(InputEventKind::MouseUp, dst_pt[0], dst_pt[1], 1),
		true,
		1.0,
		&domain,
		&mut doc,
	);
	assert_eq!(doc.wires.len(), 1);
	assert_eq!(doc.wires[0].src_node, img);
	assert_eq!(doc.wires[0].src_pin, "out.g");
	assert_eq!(doc.wires[0].dst_node, surf);
	assert_eq!(doc.wires[0].dst_pin, "specular_roughness");
}
