//! Docked Node Editor pane: owns the material [`NodeDocument`] and hosts
//! the domain-agnostic [`NodeCanvas`] widget. First consumer of the
//! node-graph document model.

use std::collections::{HashMap, HashSet};

use oa::{
	Error, InputEvent, InputEventKind, Result,
	ui::{
		PixelRect, Ui,
		imgui::{
			BakedFont, Context, Display, MouseButton, Rect, Style, WidgetTextInput, hex_rgba,
			mouse_button,
		},
	},
};

use oa::render::{Material, MaterialId};

use crate::editor::{
	controller::EditorState,
	graph::{
		doc::{GraphCommand, GraphOutcome, GraphWire, NodeDocument},
		emit::emit_node_shader,
		material::{MaterialDomain, eval_material_node, seed_material_network},
		types::{AttrValue, NodeDomain},
	},
	ui::widget::node_canvas::NodeCanvas,
};

/// Node Editor pane (materials first): document + domain + canvas.
pub(in crate::editor) struct ImguiNodeEditor {
	context: Context,
	canvas: NodeCanvas,
	domain: MaterialDomain,
	doc: NodeDocument,
	rect: PixelRect,
	font: Option<BakedFont>,
	icons: Option<BakedFont>,
	scale: f32,
	/// `doc.version()` at the last CPU fold into the scene materials.
	fold_version: u64,
	/// Force a refold on the next frame (e.g. after resolving an async/disk
	/// texture handle without bumping the undo journal).
	force_fold: bool,
	/// `OAGRAPH1` text this doc last wrote onto each `material_id` — the
	/// staleness baseline `sync_materials` compares `surface.graph`
	/// against. A snapshot (not a live `clipboard_copy`) is required:
	/// unjournaled doc edits like mid-drag node positions must not read
	/// as external changes.
	persisted_graphs: HashMap<i64, String>,
	/// Per-texture-node resolved file path (distinguishes file-backed textures
	/// from embedded GLB/USDZ textures so clearing `file` clears `texture`).
	loaded_files: HashMap<u64, String>,
	/// Paths that failed to decode/upload so we don't retry disk I/O every
	/// frame until the user edits the path.
	failed_files: HashSet<String>,
	/// Whether the camera has framed the document once (first visible draw).
	framed_once: bool,
	/// Floating toolbar button rects from the last draw — clicks landing on
	/// them must not reach the canvas (viewport `toolbar.contains` pattern).
	bar_rects: Vec<Rect>,
	/// OS-event adapter for the palette filter field (outliner pattern).
	text_input: WidgetTextInput,
}

impl ImguiNodeEditor {
	pub(in crate::editor) fn new() -> Self {
		Self {
			context: Context::new("NodeEditor"),
			canvas: NodeCanvas::new(),
			domain: MaterialDomain::new(),
			// Empty scene → empty work area. The doc seeds itself from the
			// first material added via the A button (sync_materials prunes
			// subgraphs whose scene material is gone).
			doc: NodeDocument::new(),
			rect: PixelRect::default(),
			font: None,
			icons: None,
			scale: 1.0,
			fold_version: 0,
			force_fold: false,
			persisted_graphs: HashMap::new(),
			loaded_files: HashMap::new(),
			failed_files: HashSet::new(),
			framed_once: false,
			bar_rects: Vec::new(),
			text_input: WidgetTextInput::default(),
		}
	}

	pub(in crate::editor) fn owns_press(&self) -> bool {
		self.canvas.owns_press() || self.context.has_open_popup()
	}

	pub(in crate::editor) fn has_open_popup(&self) -> bool {
		self.context.has_open_popup()
	}

	pub(in crate::editor) fn blur(&mut self) {
		self.canvas.blur(&mut self.doc);
		self.text_input.blur(&mut self.context);
	}

	pub(in crate::editor) fn pointer(&mut self, event: &InputEvent, permit_start: bool) {
		let pos = [event.mouse_x, event.mouse_y];
		let in_pane = self.rect.contains(pos[0], pos[1]) || self.context.has_open_popup();
		match event.kind {
			InputEventKind::MouseMove | InputEventKind::MouseLeave => {
				if in_pane || self.owns_press() {
					self.context.pointer_position(pos);
				} else {
					self.context.pointer_position([f32::NEG_INFINITY; 2]);
				}
				self.text_input.sync_modifiers(&mut self.context, event);
			}
			InputEventKind::MouseDown if permit_start && in_pane => {
				self.context.pointer_position(pos);
				match mouse_button(event.button) {
					// `press` feeds the click itself and arms field focus.
					Some(MouseButton::Left) => {
						self.text_input.press(&mut self.context, event);
					}
					Some(btn) => self.context.mouse_button(btn, true),
					None => {}
				}
			}
			InputEventKind::MouseUp => {
				self.text_input.sync_modifiers(&mut self.context, event);
				if let Some(btn) = mouse_button(event.button) {
					self.context.mouse_button(btn, false);
				}
			}
			InputEventKind::MouseScroll if in_pane => {
				self.context.pointer_position(pos);
				self.text_input.sync_modifiers(&mut self.context, event);
			}
			InputEventKind::WindowBlur => self.blur(),
			_ => {}
		}
		// Clicks inside the palette popup or on a floating toolbar button
		// belong to imgui, not the canvas: without this guard a press on an
		// item/button starts a marquee underneath.
		let ui_click = event.kind == InputEventKind::MouseDown
			&& (self.context.popup_contains(pos) || self.bar_rects.iter().any(|r| r.contains(pos)));
		if !ui_click {
			self
				.canvas
				.pointer(event, permit_start, self.scale, &self.domain, &mut self.doc);
		}
	}

	/// Canvas shortcuts + palette text. Called from shared `route_input`
	/// before the scene-level shortcut table so graph keys win while the
	/// pane is focused.
	pub(in crate::editor) fn route_key(
		&mut self,
		event: &InputEvent,
		clipboard: &mut dyn FnMut() -> Option<String>,
	) -> bool {
		// The filter field wins while editing or while the palette popup is
		// open; canvas shortcuts only see what's left (outliner pattern).
		if self
			.text_input
			.handle(&mut self.context, event, true, &mut *clipboard)
		{
			return true;
		}
		let handled = self
			.canvas
			.route_key(event, clipboard, &self.domain, &mut self.doc);
		if handled {
			self.canvas.prune_selection(&self.doc);
		}
		handled
	}

	pub(in crate::editor) fn take_clipboard_write(&mut self) -> Option<String> {
		self
			.canvas
			.take_clipboard_write()
			.or_else(|| self.context.take_clipboard_write())
	}

	pub(in crate::editor) fn draw(
		&mut self,
		ui: &mut Ui<'_>,
		rect: PixelRect,
		state: &mut EditorState,
	) -> Result<()> {
		self.rect = rect;
		let [width, height] = ui
			.compose_extent()
			.ok_or_else(|| Error::failed_precondition("Ui is closed"))?;
		let scale = ui.content_scale().max(0.5);
		self.scale = scale;
		if rect.w < 48 || rect.h < 48 {
			self.blur();
			return Ok(());
		}
		// Keep selection, dead materials, and file-backed textures in sync
		// before evaluating toolbar enable states and drawing.
		self.sync_materials(state);
		self.canvas.prune_selection(&self.doc);

		let font_size = (13.0 * scale).round().max(9.0);
		let icon_size = (13.0 * scale).round().max(10.0);
		let font_owner = ui.imgui_font(&mut self.font, font_size)?;
		let _icon_owner = ui.imgui_icons(&mut self.icons, icon_size)?;
		let font = font_owner.font();

		let display = Display {
			origin: [0.0; 2],
			size: [width as f32, height as f32],
			framebuffer_scale: [1.0; 2],
		};
		let mut style = Style::dark_modern().scaled(scale);
		// Palette popup reads like the viewport's toolbar dropdown, not a window.
		style.colors.popup_bg = style.colors.button;
		// Neutral hovers, lifted to the grab greys so they read on the
		// button-colored popup background.
		style.colors.header_hovered = hex_rgba(0x4F4F_4FFF);
		style.colors.header_active = hex_rgba(0x5A5A_5AFF);
		self.context.set_font_size(font_size);
		self.context.set_style(style.clone());

		// Same inner margin every pane keeps (outliner: 4 * scale).
		let pad = (4.0 * scale).round();
		let panel_rect = Rect::new(
			[rect.x as f32 + pad, rect.y as f32 + pad],
			[
				rect.x as f32 + rect.w as f32 - pad,
				rect.y as f32 + rect.h as f32 - pad,
			],
		);
		// Floating top-row buttons (viewport toolbar vocabulary): I/IO/O
		// connection focus, separator, C clear, A add, R remove, separator,
		// S assign material — drawn over the canvas with no bar background.
		let btn_h = (20.0 * scale).round();
		let inset = (4.0 * scale).round();
		let gap = inset;
		let mut frame = self.context.frame(display, panel_rect);
		self.canvas.draw(
			&mut frame,
			panel_rect,
			&self.domain,
			&mut self.doc,
			font,
			font_size,
			scale,
			&style,
		);

		let white = font.white_texel();
		let colors = [
			style.colors.button,
			style.colors.button_hovered,
			style.colors.button_active,
		];
		let on_colors = [
			style.colors.button_active,
			style.colors.slider_grab_active,
			style.colors.button_active,
		];
		self.canvas.prune_selection(&self.doc);
		let selected = self.canvas.selected_ids();
		self.bar_rects.clear();
		let bx = std::cell::Cell::new(panel_rect.min()[0] + inset);
		let by = panel_rect.min()[1] + inset;
		let button = |frame: &mut oa::ui::imgui::Frame<'_>,
		              bar_rects: &mut Vec<Rect>,
		              label: &str,
		              w: f32,
		              tip: &str,
		              on: bool,
		              enabled: bool| {
			let bounds = Rect::new([bx.get(), by], [bx.get() + w, by + btn_h]);
			bx.set(bx.get() + w + gap);
			bar_rects.push(bounds);
			if !enabled {
				frame.filled_rect(bounds, white, colors[0]);
				frame.label(
					label,
					font,
					font_size,
					bounds,
					[0.5; 2],
					style.colors.text_disabled,
				);
				return false;
			}
			let id = format!("{label}##node-bar");
			let pressed = frame.button(&id, bounds, white, if on { on_colors } else { colors });
			frame.label(label, font, font_size, bounds, [0.5; 2], style.colors.text);
			frame.set_item_tooltip(tip, font, font_size);
			pressed
		};
		// I/IO/O focus the work area on the selection's input/output
		// connection cones — the cone shows, everything else hides (nodes stay
		// in the material). Preserves the user's current selection so toggling
		// between I / IO / O keeps the same anchor nodes and Properties tab.
		if button(
			&mut frame,
			&mut self.bar_rects,
			"I",
			btn_h,
			"Display all input nodes of selected node(s)",
			false,
			!selected.is_empty(),
		) {
			let ids = self.doc.connected_nodes(&selected, true, false);
			Self::focus_nodes(&mut self.doc, &mut self.canvas, &self.domain, &ids, scale);
		}
		if button(
			&mut frame,
			&mut self.bar_rects,
			"IO",
			btn_h + font_size,
			"Display input and output nodes of selected node(s)",
			false,
			!selected.is_empty(),
		) {
			let ids = self.doc.connected_nodes(&selected, true, true);
			Self::focus_nodes(&mut self.doc, &mut self.canvas, &self.domain, &ids, scale);
		}
		if button(
			&mut frame,
			&mut self.bar_rects,
			"O",
			btn_h,
			"Display all output nodes of selected node(s)",
			false,
			!selected.is_empty(),
		) {
			let ids = self.doc.connected_nodes(&selected, false, true);
			Self::focus_nodes(&mut self.doc, &mut self.canvas, &self.domain, &ids, scale);
		}
		// Separator — the viewport's button-cell + inset thin line,
		// then the normal gap before the next button.
		let sep_rect = Rect::new([bx.get(), by], [bx.get() + gap * 2.0, by + btn_h]);
		bx.set(bx.get() + gap * 3.0);
		self.bar_rects.push(sep_rect);
		frame.filled_rect(sep_rect, white, colors[0]);
		let sep_x = ((sep_rect.min()[0] + sep_rect.max()[0]) * 0.5).round();
		frame.line(
			[sep_x, sep_rect.min()[1] + 5.0 * scale],
			[sep_x, sep_rect.max()[1] - 5.0 * scale],
			style.colors.text_disabled,
			(2.0 * scale).round().max(2.0),
			white,
		);
		let has_visible = self.doc.nodes.iter().any(|n| !n.hidden);
		if button(
			&mut frame,
			&mut self.bar_rects,
			"C",
			btn_h,
			"Clear the graph display (nodes stay in the material)",
			false,
			has_visible,
		) {
			let ids: Vec<u64> = self
				.doc
				.nodes
				.iter()
				.filter(|n| !n.hidden)
				.map(|n| n.id)
				.collect();
			let _ = self
				.doc
				.execute(GraphCommand::SetHidden { ids, hidden: true });
			self.canvas.clear_selection();
		}
		let sel_materials = Self::selected_surface_materials(state);
		if button(
			&mut frame,
			&mut self.bar_rects,
			"A",
			btn_h,
			"Add selected nodes' materials to the graph",
			false,
			!sel_materials.is_empty(),
		) {
			Self::add_selected_materials(
				&mut self.doc,
				&mut self.canvas,
				&self.domain,
				state,
				&sel_materials,
				scale,
			);
		}
		if button(
			&mut frame,
			&mut self.bar_rects,
			"R",
			btn_h,
			"Remove selected nodes from the graph display",
			false,
			!selected.is_empty(),
		) {
			let _ = self.doc.execute(GraphCommand::SetHidden {
				ids: selected.clone(),
				hidden: true,
			});
			self.canvas.clear_selection();
		}
		// Separator + assign (Maya's "Assign Material To Selection"):
		// applies the selected `surfacematerial` node onto every selected
		// scene node and its subtree.
		let sep_rect = Rect::new([bx.get(), by], [bx.get() + gap * 2.0, by + btn_h]);
		bx.set(bx.get() + gap * 3.0);
		self.bar_rects.push(sep_rect);
		frame.filled_rect(sep_rect, white, colors[0]);
		let sep_x = ((sep_rect.min()[0] + sep_rect.max()[0]) * 0.5).round();
		frame.line(
			[sep_x, sep_rect.min()[1] + 5.0 * scale],
			[sep_x, sep_rect.max()[1] - 5.0 * scale],
			style.colors.text_disabled,
			(2.0 * scale).round().max(2.0),
			white,
		);
		let selected_surf = selected.iter().copied().find(|&id| {
			self
				.doc
				.find_node(id)
				.is_some_and(|n| n.type_name == "surfacematerial")
		});
		let assign_targets = Self::selected_scene_subtree(state);
		if button(
			&mut frame,
			&mut self.bar_rects,
			"S",
			btn_h,
			"Apply selected material to viewport selection",
			false,
			selected_surf.is_some() && !assign_targets.is_empty(),
		) && let Some(surf_id) = selected_surf
		{
			let existing_mat = self
				.doc
				.find_node(surf_id)
				.and_then(|n| n.attrs.get("material_id"))
				.and_then(|v| match v {
					AttrValue::I(mid) if *mid > 0 => Some(MaterialId(*mid as u64)),
					_ => None,
				})
				.filter(|&mid| {
					state
						.view
						.asset
						.scene()
						.materials
						.iter()
						.any(|m| m.id == mid)
				});
			let mat_id = match existing_mat {
				Some(mid) => mid,
				None => {
					// Brand-new or duplicated `surfacematerial` node: mint a
					// scene material, bind this node to it, and fold immediately.
					let name = self
						.doc
						.find_node(surf_id)
						.map(|n| n.display_name.clone())
						.unwrap_or_else(|| "Surface Material".to_owned());
					let surface = eval_material_node(&self.doc, &self.domain, surf_id);
					let mid = state.view.asset.add_surface_material(&name, surface);
					if let Some(n) = self.doc.find_node_mut(surf_id) {
						n.attrs
							.insert("material_id".to_owned(), AttrValue::I(mid.0 as i64));
						n.attrs.insert("material".to_owned(), AttrValue::S(name));
					}
					self.force_fold = true;
					mid
				}
			};
			for idx in assign_targets {
				if let Some(n) = state.view.asset.node_mut(idx) {
					n.material = Some(mat_id);
				}
			}
			state.view.dirty = true;
		}
		ui.draw_imgui(frame, |id| font_owner.resolve(id))?;
		// Publish the filter field's text-input area so SDL key/text events
		// flow while the palette field is focused (outliner pattern).
		self.text_input.finish_frame(&self.context, ui, scale);
		if !self.framed_once {
			self.canvas.frame_selection(&self.doc, &self.domain);
			self.framed_once = true;
		}
		self.sync_node_textures(state);
		self.apply_fold(state);
		Ok(())
	}

	/// Graph-document selection + editing surface for the Properties pane
	/// (Maya's attribute editor follows the last-selected node).
	pub(in crate::editor) fn graph_selection(&self) -> Vec<u64> {
		self.canvas.selected_ids()
	}

	pub(in crate::editor) fn doc(&self) -> &NodeDocument {
		&self.doc
	}

	pub(in crate::editor) fn node_desc(
		&self,
		type_name: &str,
	) -> Option<crate::editor::graph::types::NodeTypeDesc> {
		self.domain.type_desc(type_name).cloned()
	}

	pub(in crate::editor) fn set_node_attr(
		&mut self,
		node: u64,
		name: String,
		value: crate::editor::graph::types::AttrValue,
	) {
		if name == "file"
			&& let AttrValue::S(path) = &value
		{
			self.failed_files.remove(path.trim());
			if path.trim().is_empty()
				&& self
					.doc
					.find_node(node)
					.and_then(|n| n.attrs.get("file"))
					.is_some_and(|v| matches!(v, AttrValue::S(s) if !s.is_empty()))
			{
				// Clearing a file-backed texture drops its cached handle so
				// the row does not falsely flip into "Embedded texture".
				self.loaded_files.remove(&node);
				if let Some(n) = self.doc.find_node_mut(node) {
					n.attrs.remove("texture");
				}
				self.force_fold = true;
			}
		}
		let _ = self
			.doc
			.execute(GraphCommand::SetAttr { node, name, value });
	}

	/// `[T]` row affix on texture-capable pins: unplug the feed when wired,
	/// or spawn an `image` (or `normalmap` for `"normal"`) node left of `node`
	/// and wire `out` into `pin` (Unreal's texture-sample toggle — the pin
	/// attr stays the blend factor).
	pub(in crate::editor) fn toggle_texture_feed(&mut self, node: u64, pin: &str) {
		let tex_type = if pin == "normal" {
			"normalmap"
		} else {
			"image"
		};
		if let Some(wire) = self.doc.input_wire(node, pin).cloned() {
			// Only unplug a direct texture feed — never cut a math network.
			let is_tex = self
				.doc
				.find_node(wire.src_node)
				.is_some_and(|n| n.type_name == tex_type);
			if !is_tex {
				return;
			}
			let _ = self
				.doc
				.execute(GraphCommand::DisconnectMany { wires: vec![wire] });
			return;
		}
		let base_pos = self
			.doc
			.find_node(node)
			.map(|n| [n.pos[0] - 280.0, n.pos[1]])
			.unwrap_or([0.0; 2]);
		// Stagger vertically past existing nodes near the spawn column so
		// toggling several `[T]` slots never stacks nodes on top of each other.
		let mut pos = base_pos;
		while self
			.doc
			.nodes
			.iter()
			.any(|n| !n.hidden && (n.pos[0] - pos[0]).abs() < 120.0 && (n.pos[1] - pos[1]).abs() < 64.0)
		{
			pos[1] += 128.0;
		}
		// When attaching a fresh texture feed to a zero/default-attenuated lobe
		// (e.g. roughness 0.5, metalness 0.0, base_color 0.8, emission [0,0,0]),
		// lift the factor to neutral 1.0 so the plugged texture evaluates 1:1
		// immediately while staying editable as a multiplier.
		if tex_type == "image"
			&& let Some(surf) = self.doc.find_node(node)
			&& let Some(desc) = self.domain.type_desc(&surf.type_name)
			&& let Some(ad) = desc.attrs.iter().find(|a| a.name == pin)
		{
			let cur = surf.attrs.get(pin).unwrap_or(&ad.default);
			let neutral = match cur {
				AttrValue::F(v) if *v == 0.0 || cur == &ad.default && (*v - 1.0).abs() > 1e-6 => {
					Some(AttrValue::F(1.0))
				}
				AttrValue::V3(c)
					if (*c == [0.0, 0.0, 0.0]) || (cur == &ad.default && *c != [1.0, 1.0, 1.0]) =>
				{
					Some(AttrValue::V3([1.0, 1.0, 1.0]))
				}
				_ => None,
			};
			if let Some(value) = neutral {
				let _ = self.doc.execute(GraphCommand::SetAttr {
					node,
					name: pin.to_owned(),
					value,
				});
			}
			if pin == "emission_color"
				&& self
					.doc
					.find_node(node)
					.and_then(|n| n.attrs.get("emission"))
					.is_none_or(|v| v.as_f64() == 0.0)
			{
				let _ = self.doc.execute(GraphCommand::SetAttr {
					node,
					name: "emission".to_owned(),
					value: AttrValue::F(1.0),
				});
			}
		}
		let display_name = if tex_type == "normalmap" {
			"Normal Map".to_owned()
		} else {
			"Image".to_owned()
		};
		let Ok(GraphOutcome::Created(id)) = self.doc.execute(GraphCommand::AddNode {
			type_name: tex_type.to_owned(),
			display_name,
			pos,
			attrs: Vec::new(),
		}) else {
			return;
		};
		let _ = self.doc.execute(GraphCommand::Connect {
			wire: GraphWire {
				src_node: id,
				src_pin: "out".to_owned(),
				dst_node: node,
				dst_pin: pin.to_owned(),
			},
		});
	}

	/// Focus the work area on `ids` — they show, every other node hides
	/// (`ShowOnly`, one undoable step), framing the focused set while keeping
	/// the user's current selection intact (so clicking `I`/`IO`/`O` in turn
	/// stays anchored on the same node(s)).
	fn focus_nodes(
		doc: &mut NodeDocument,
		canvas: &mut NodeCanvas,
		domain: &dyn NodeDomain,
		ids: &[u64],
		scale: f32,
	) {
		if ids.is_empty() {
			return;
		}
		let _ = doc.execute(GraphCommand::ShowOnly { ids: ids.to_vec() });
		canvas.frame_nodes(doc, domain, ids, scale);
	}

	/// All selected scene node indices plus their descendants (Maya subtree
	/// semantics so selecting a parent group hits its child shape nodes).
	fn selected_scene_subtree(state: &EditorState) -> Vec<usize> {
		let scene = state.view.asset.scene();
		let mut targets = Vec::new();
		let mut seen = HashSet::new();
		let mut stack: Vec<usize> = state.selected.nodes.clone();
		while let Some(idx) = stack.pop() {
			if !seen.insert(idx) {
				continue;
			}
			targets.push(idx);
			if let Some(n) = scene.nodes.get(idx) {
				stack.extend(
					scene
						.nodes
						.iter()
						.enumerate()
						.filter(|(_, c)| c.parent == n.id)
						.map(|(i, _)| i),
				);
			}
		}
		targets
	}

	/// Unique `Surface` material ids referenced by the viewport selection (or
	/// any descendant of a selected group node), in deterministic order.
	fn selected_surface_materials(state: &EditorState) -> Vec<MaterialId> {
		let scene = state.view.asset.scene();
		let mut out = Vec::new();
		for idx in Self::selected_scene_subtree(state) {
			let Some(mat_id) = scene.nodes.get(idx).and_then(|n| n.material) else {
				continue;
			};
			if out.contains(&mat_id) {
				continue;
			}
			if scene
				.materials
				.iter()
				.any(|m| m.id == mat_id && matches!(m.data, Material::Surface(_)))
			{
				out.push(mat_id);
			}
		}
		out
	}

	/// Toolbar `A`: pull every selected scene node's SurfaceMaterial (including
	/// descendants of selected groups) into the graph as a `surfacematerial`
	/// network, deduplicating by `material_id` and placing new networks below
	/// existing visible nodes without overlapping them.
	fn add_selected_materials(
		doc: &mut NodeDocument,
		canvas: &mut NodeCanvas,
		domain: &dyn NodeDomain,
		state: &EditorState,
		mat_ids: &[MaterialId],
		scale: f32,
	) {
		let scene = state.view.asset.scene();
		let mut next_y = doc
			.nodes
			.iter()
			.filter(|n| !n.hidden)
			.map(|n| n.pos[1] + 220.0)
			.fold(0.0_f32, f32::max);
		let mut shown: Vec<u64> = Vec::new();
		for &mat_id in mat_ids {
			let Some(material) = scene.materials.iter().find(|m| m.id == mat_id) else {
				continue;
			};
			// The material's network is already in the doc — re-show its
			// connected nodes in the work area.
			let existing = doc
				.nodes
				.iter()
				.find(|n| {
					n.type_name == "surfacematerial"
						&& matches!(n.attrs.get("material_id"), Some(AttrValue::I(mid)) if *mid == material.id.0 as i64)
				})
				.map(|n| n.id);
			if let Some(id) = existing {
				let show = doc.connected_nodes(&[id], true, true);
				let _ = doc.execute(GraphCommand::SetHidden {
					ids: show.clone(),
					hidden: false,
				});
				shown.extend(show);
				continue;
			}
			let Material::Surface(surface) = &material.data else {
				continue;
			};
			if let Some(text) = &surface.graph {
				// Persisted network — merge it and stamp the live `material_id`
				// so imported/shifted material IDs bind cleanly.
				if let Ok(ids) = doc.clipboard_paste(text, [40.0, next_y]) {
					crate::editor::graph::material::migrate_doc(doc);
					for &id in &ids {
						if let Some(n) = doc.find_node_mut(id)
							&& n.type_name == "surfacematerial"
						{
							n.attrs
								.insert("material_id".to_owned(), AttrValue::I(material.id.0 as i64));
							n.attrs
								.insert("material".to_owned(), AttrValue::S(material.name.clone()));
						}
					}
					shown.extend(ids);
					next_y += 220.0;
					continue;
				}
			}
			let ids = seed_material_network(
				doc,
				surface,
				&material.name,
				material.id,
				&scene.texture_paths,
				[-280.0, next_y],
			);
			let step = (ids.len().max(1) as f32) * 140.0 + 80.0;
			shown.extend(ids);
			next_y += step;
		}
		if !shown.is_empty() {
			canvas.expand_wired_channels(doc, domain);
			canvas.set_selection(&shown);
			canvas.frame_nodes(doc, domain, &shown, scale);
		}
	}

	/// Resolve `file` attributes on `image` and `normalmap` nodes into live
	/// GPU [`TextureHandle`]s in `state.view.asset`, and clear handles when a
	/// file-backed path is cleared.
	fn sync_node_textures(&mut self, state: &mut EditorState) {
		let candidates: Vec<(u64, String, String, bool)> = self
			.doc
			.nodes
			.iter()
			.filter(|n| matches!(n.type_name.as_str(), "image" | "normalmap"))
			.map(|n| {
				let file = match n.attrs.get("file") {
					Some(AttrValue::S(s)) => s.trim().to_owned(),
					_ => String::new(),
				};
				let has_tex = matches!(n.attrs.get("texture"), Some(AttrValue::I(h)) if *h > 0);
				(n.id, n.type_name.clone(), file, has_tex)
			})
			.collect();
		for (id, type_name, file, has_tex) in candidates {
			if file.is_empty() {
				if self.loaded_files.remove(&id).is_some() && has_tex {
					if let Some(n) = self.doc.find_node_mut(id) {
						n.attrs.remove("texture");
					}
					self.force_fold = true;
				}
				continue;
			}
			let already_loaded = has_tex && self.loaded_files.get(&id).is_some_and(|prev| prev == &file);
			if already_loaded || self.failed_files.contains(&file) {
				continue;
			}
			// Imported GLB/USD textures arrive with both `file` provenance and a
			// valid `texture` handle already in the scene pool: record them as
			// loaded without re-reading disk if the path matches `texture_paths`.
			if has_tex
				&& let Some(AttrValue::I(h)) = self.doc.find_node(id).and_then(|n| n.attrs.get("texture"))
				&& let Some(idx) = (*h as u64).checked_sub(1)
				&& state
					.view
					.asset
					.scene()
					.texture_paths
					.get(idx as usize)
					.is_some_and(|p| p == &file)
			{
				self.loaded_files.insert(id, file);
				continue;
			}
			match state.view.asset.load_texture_file(&file) {
				Ok(handle) => {
					if let Some(n) = self.doc.find_node_mut(id) {
						n.attrs
							.insert("texture".to_owned(), AttrValue::I(handle.0 as i64));
						if (n.display_name == "Image" || n.display_name == "Normal Map")
							&& let Some(base) = file.rsplit(['/', '\\']).next().filter(|s| !s.is_empty())
						{
							n.display_name = base.to_owned();
						}
					}
					self.loaded_files.insert(id, file);
					self.force_fold = true;
				}
				Err(err) => {
					oa::log_warn!(
						oa::LogComponent::APP,
						"node editor: failed to load {type_name} texture `{file}`: {err}"
					);
					if let Some(n) = self.doc.find_node_mut(id) {
						n.attrs.remove("texture");
					}
					self.loaded_files.remove(&id);
					self.failed_files.insert(file);
					self.force_fold = true;
				}
			}
		}
	}

	/// Drop material subgraphs whose scene material vanished (asset swap)
	/// or whose persisted `graph` no longer matches the text this doc last
	/// wrote — undo and external edits invalidate that network's nodes.
	/// Runs only on a stable doc: a pending fold legitimately lags `graph`
	/// text, and unjournaled edits never read as external.
	fn sync_materials(&mut self, state: &EditorState) {
		if self.doc.version() != self.fold_version || self.force_fold {
			return;
		}
		let scene = state.view.asset.scene();
		let mut dead_mats: Vec<i64> = Vec::new();
		for n in &self.doc.nodes {
			if n.type_name != "surfacematerial" {
				continue;
			}
			let Some(&AttrValue::I(mid)) = n.attrs.get("material_id") else {
				continue;
			};
			if mid <= 0 {
				continue;
			}
			let material = scene
				.materials
				.iter()
				.find(|m| m.id == MaterialId(mid as u64));
			let stale = match material.map(|m| &m.data) {
				Some(Material::Surface(s)) => {
					s.graph.as_deref() != self.persisted_graphs.get(&mid).map(String::as_str)
				}
				_ => true,
			};
			if stale {
				dead_mats.push(mid);
			}
		}
		if !dead_mats.is_empty() {
			let mut dead: Vec<u64> = Vec::new();
			for &mid in &dead_mats {
				self.persisted_graphs.remove(&mid);
				for n in &self.doc.nodes {
					if n.type_name == "surfacematerial"
						&& matches!(n.attrs.get("material_id"), Some(AttrValue::I(m)) if *m == mid)
					{
						dead.extend(self.doc.connected_nodes(&[n.id], true, true));
					}
				}
			}
			dead.sort_unstable();
			dead.dedup();
			for &id in &dead {
				self.loaded_files.remove(&id);
			}
			self.doc.remove_nodes_unjournaled(&dead);
			self.fold_version = self.doc.version();
			if self.doc.nodes.is_empty() {
				self.doc.clear_journal();
			}
		}
	}

	/// CPU-fold every scene-bound material node in the doc into its
	/// material whenever the document changes (pre-JIT fallback view of
	/// the graph). The doc is a multi-material workspace: each tagged
	/// `surfacematerial` node's connected subgraph owns the material
	/// named by its `material_id` attr.
	fn apply_fold(&mut self, state: &mut EditorState) {
		if self.doc.version() == self.fold_version && !self.force_fold {
			return;
		}
		self.fold_version = self.doc.version();
		self.force_fold = false;
		let mut seen_mats: HashSet<i64> = HashSet::new();
		for n in &self.doc.nodes {
			if n.type_name != "surfacematerial" {
				continue;
			}
			let Some(&AttrValue::I(mid)) = n.attrs.get("material_id") else {
				continue;
			};
			if mid <= 0 || !seen_mats.insert(mid) {
				continue;
			}
			let mut folded = eval_material_node(&self.doc, &self.domain, n.id);
			folded.shader = emit_node_shader(&self.doc, &self.domain, n.id);
			let sub = self.doc.connected_nodes(&[n.id], true, true);
			let text = self.doc.clipboard_copy(&sub);
			self.persisted_graphs.insert(mid, text.clone());
			folded.graph = Some(text.into());
			let Some(material) = state.view.asset.material_mut(MaterialId(mid as u64)) else {
				continue;
			};
			if let Material::Surface(surface) = &mut material.data {
				// The graph now owns all wired PBR texture slots (including
				// ORM/roughness/metalness/occlusion/transmission/coat/opacity);
				// preserve only slots without a graph pin yet (`coat_normal`).
				folded.coat_normal_texture = surface.coat_normal_texture;
				if *surface != folded {
					*surface = folded;
					state.view.dirty = true;
				}
			}
		}
	}
}
