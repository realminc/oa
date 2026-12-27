//! Maya-style node graph canvas: camera, node/link drawing, selection,
//! pin-drag connections, scissors cuts, and the Tab creation palette.
//!
//! Domain-agnostic: drawing and interaction resolve through the
//! [`NodeDomain`] registry + [`NodeDocument`] commands in `crate::editor::graph`.
//! Ported from `NodeEditor{Layout,Drawing,Interactions}.cpp` in the C++
//! editor — see `Docs/OaEditorNode.md` there for the interaction contract.

use std::collections::{HashMap, HashSet};

use oa::{
	input::{INPUT_MOD_CTRL, INPUT_MOD_SHIFT, InputEvent, InputEventKind, Key},
	ui::imgui::{Font, Frame, Rect, RoundCorners, Style, Texel, TextFieldStyle, hex_rgba, mul_alpha},
};

use crate::editor::graph::{
	doc::{GraphCommand, GraphOutcome, GraphWire, NodeDocument},
	types::{
		AttrValue, NodeDomain, NodeTypeDesc, PinRef, PlugDef, PlugDir, PlugType, RGB_CHANNELS,
		ViewMode, channel_pin_name, plug_label, resolve_plug, split_channel_pin,
	},
};

// Layout constants ported from `NodeEditorInternal.h`.
const GRID: f32 = 32.0;
const BODY_W: f32 = 5.0 * GRID;
const LANE_W: f32 = BODY_W - 2.0 * 4.0;
const LABEL_ABOVE_GAP: f32 = 4.0;
const PIN_LABEL_GAP: f32 = 6.0;
const PIN_R: f32 = 8.0;
const PIN_OUTSIDE_GAP: f32 = 2.0;
/// Micro-outliner disclosure chrome inside node pin lanes (matches `outliner.rs`).
const EXP_BOX: f32 = 9.0;
const EXP_COL: f32 = 14.0;
const EXP_DOT_R: f32 = 2.0;
/// Node width — every view mode spans exactly 5 grid cells.
const NODE_W: f32 = BODY_W;
/// Pin row height — 3/4 of a grid cell, tighter than the header cell.
const ROW_H: f32 = GRID * 0.75;
const LINK_STRENGTH: f32 = 100.0;

const ZOOM_MIN: f32 = 0.25;
const ZOOM_MAX: f32 = 2.5;

/// Selection/hover accents — the viewport's selection-outline palette
/// (scene_post.frag.slang): blue preselection, gold primary selection.
const HOVER_COL: u32 = hex_rgba(0x52a8_ffff);
const SELECT_COL: u32 = hex_rgba(0xffb4_44ff);

/// One visible pin entry on either the input or output side of a node row.
#[derive(Clone, Copy)]
struct PinSlot {
	/// Declared plug name on `NodeTypeDesc`.
	base: &'static str,
	/// `None` for the plug itself; `Some(0|1|2)` for expanded `R`/`G`/`B`.
	channel: Option<u8>,
	dir: PlugDir,
	dtype: PlugType,
	/// True for a `Color3` parent plug (shows `[+]`/`[-]` in Connected/Full modes).
	expandable: bool,
	/// True when this `Color3` plug is currently expanded into `R`/`G`/`B` rows.
	expanded: bool,
}

impl PinSlot {
	fn pin_name(self) -> String {
		match self.channel {
			Some(ch) => channel_pin_name(self.base, ch as usize),
			None => self.base.to_owned(),
		}
	}

	fn matches_pin(self, pin: &str) -> bool {
		match self.channel {
			Some(ch) => split_channel_pin(pin) == Some((self.base, ch as usize)),
			None => pin == self.base,
		}
	}
}

/// One pin-row pairing (donor `NodeEditorPinRowPair`): the visible input and
/// output slot for one body row, in descriptor order (including expanded RGB
/// sub-channel rows).
type PinRow = (Option<PinSlot>, Option<PinSlot>);

/// Expand one side (`inputs` or `outputs`) into visible [`PinSlot`] entries
/// under `mode`, honoring per-plug RGB expansion state.
fn build_side_slots(
	plugs: &[&'static PlugDef],
	mode: ViewMode,
	linked: &impl Fn(&str) -> bool,
	is_expanded: &impl Fn(&'static str) -> bool,
) -> Vec<PinSlot> {
	if mode == ViewMode::Simple {
		return plugs
			.first()
			.map(|p| PinSlot {
				base: p.name,
				channel: None,
				dir: p.dir,
				dtype: p.dtype,
				expandable: false,
				expanded: false,
			})
			.into_iter()
			.collect();
	}
	let mut out = Vec::with_capacity(plugs.len());
	for (i, p) in plugs.iter().enumerate() {
		let is_color = p.dtype == PlugType::Color3;
		let any_channel_linked = is_color
			&& (0..3).any(|ch| {
				let ch_pin = channel_pin_name(p.name, ch);
				linked(&ch_pin)
			});
		let show_parent = match mode {
			ViewMode::Full => true,
			ViewMode::Connected => i == 0 || linked(p.name) || any_channel_linked,
			ViewMode::Simple => i == 0,
		};
		if !show_parent {
			continue;
		}
		let expanded = is_color && is_expanded(p.name);
		out.push(PinSlot {
			base: p.name,
			channel: None,
			dir: p.dir,
			dtype: p.dtype,
			expandable: is_color,
			expanded,
		});
		if expanded {
			for ch in 0..3u8 {
				out.push(PinSlot {
					base: p.name,
					channel: Some(ch),
					dir: p.dir,
					dtype: PlugType::Float,
					expandable: false,
					expanded: false,
				});
			}
		}
	}
	out
}

/// Fill the visible pin rows for `node` under its view mode (donor
/// `NodeEditorFillPinRowPairs`), expanding any toggled `Color3` plugs into
/// `R`/`G`/`B` child rows.
fn pin_row_pairs(
	inputs: &[&'static PlugDef],
	outputs: &[&'static PlugDef],
	mode: ViewMode,
	linked: impl Fn(&str) -> bool,
	is_expanded: impl Fn(&'static str) -> bool,
) -> Vec<PinRow> {
	let in_slots = build_side_slots(inputs, mode, &linked, &is_expanded);
	let out_slots = build_side_slots(outputs, mode, &linked, &is_expanded);
	let rows = in_slots.len().max(out_slots.len()).max(1);
	(0..rows)
		.map(|i| (in_slots.get(i).copied(), out_slots.get(i).copied()))
		.collect()
}

/// The input/output plug lists visible under `filter` (toolbar I/IO/O).
fn plugs_by_dir(desc: &NodeTypeDesc) -> (Vec<&'static PlugDef>, Vec<&'static PlugDef>) {
	let split = |dir: PlugDir| desc.plugs.iter().filter(move |p| p.dir == dir).collect();
	(split(PlugDir::Input), split(PlugDir::Output))
}

/// Expander hit-box in canvas units for a `Color3` parent slot on `row`.
fn expander_rect_canvas(node_pos: [f32; 2], mode: ViewMode, row: usize, dir: PlugDir) -> Rect {
	let cy = pin_row_center_y(node_pos, mode, row);
	let cx = if dir == PlugDir::Input {
		node_pos[0] + 4.0 + EXP_COL * 0.5
	} else {
		node_pos[0] + NODE_W - 4.0 - EXP_COL * 0.5
	};
	Rect::new(
		[cx - EXP_COL * 0.5, cy - ROW_H * 0.5],
		[cx + EXP_COL * 0.5, cy + ROW_H * 0.5],
	)
}

/// Whether a link dragged `from` could land on `(node, pin_name, dir, dtype)`
/// — dims incompatible sockets (and cycle-forming targets when `doc` is
/// supplied) mid-drag so connection rules are immediately visible.
fn link_compatible_pin(
	from: &DragPin,
	node: u64,
	pin_name: &str,
	dir: PlugDir,
	dtype: PlugType,
	domain: &dyn NodeDomain,
	doc: Option<&NodeDocument>,
) -> bool {
	if dir == from.dir || node == from.node {
		return false;
	}
	let this = PinRef {
		node,
		name: pin_name,
		dir,
		dtype,
	};
	let src = PinRef {
		node: from.node,
		name: from.pin.as_str(),
		dir: from.dir,
		dtype: from.dtype,
	};
	let (src, dst) = if from.dir == PlugDir::Output {
		(src, this)
	} else {
		(this, src)
	};
	if !domain.can_connect(src, dst) {
		return false;
	}
	if let Some(doc) = doc
		&& doc.would_create_cycle(src.node, dst.node)
	{
		return false;
	}
	true
}

fn link_compatible(
	from: &DragPin,
	node: u64,
	plug: &PlugDef,
	domain: &dyn NodeDomain,
	doc: Option<&NodeDocument>,
) -> bool {
	link_compatible_pin(from, node, plug.name, plug.dir, plug.dtype, domain, doc)
}

/// Precomputed set of `(node_id, pin_name)` endpoints touched by any wire in
/// `doc` — turns per-plug `pin_linked` queries from O(W) into O(1).
fn linked_pin_set(doc: &NodeDocument) -> HashSet<(u64, &str)> {
	let mut set = HashSet::with_capacity(doc.wires.len() * 2);
	for w in &doc.wires {
		set.insert((w.src_node, w.src_pin.as_str()));
		set.insert((w.dst_node, w.dst_pin.as_str()));
	}
	set
}

/// Write a tessellated cubic bezier into `out` (reusing the buffer across wires).
fn bezier_polyline_screen(
	c: &[[f32; 2]; 4],
	steps: usize,
	to_screen: impl Fn([f32; 2]) -> [f32; 2],
	out: &mut Vec<[f32; 2]>,
) {
	out.clear();
	out.reserve(steps + 1);
	for i in 0..=steps {
		out.push(to_screen(bezier_sample(c, i as f32 / steps as f32)));
	}
}

/// Socket/wire color by source plug dtype (or RGB channel tint for `.r`/`.g`/`.b`).
fn slot_color(dtype: PlugType, channel: Option<u8>) -> u32 {
	match channel {
		Some(0) => hex_rgba(0xd858_58ff),
		Some(1) => hex_rgba(0x58c0_68ff),
		Some(2) => hex_rgba(0x5888_e0ff),
		_ => plug_color(dtype),
	}
}

/// The source plug's color — drives the link curve and midpoint chevron.
fn wire_color(doc: &NodeDocument, domain: &dyn NodeDomain, w: &GraphWire) -> u32 {
	if let Some((_, ch)) = split_channel_pin(&w.src_pin) {
		return slot_color(PlugType::Float, Some(ch as u8));
	}
	let dtype = doc
		.find_node(w.src_node)
		.and_then(|n| domain.type_desc(&n.type_name))
		.and_then(|d| resolve_plug(d, &w.src_pin))
		.map(|(_, t)| t)
		.unwrap_or(PlugType::Float);
	plug_color(dtype)
}

/// Direction chevron at a link curve's midpoint — the donor editor's link
/// arrow: a small filled triangle oriented along the curve tangent.
/// `z` is `zoom * scale` — canvas-anchored, so it resizes with zoom.
fn link_arrow(
	frame: &mut Frame<'_>,
	curve: &[[f32; 2]; 4],
	to_screen: impl Fn([f32; 2]) -> [f32; 2],
	z: f32,
	color: u32,
	white: Texel,
) {
	// Skip the chevron on sub-cell links — it would cover the curve.
	let dx = curve[3][0] - curve[0][0];
	let dy = curve[3][1] - curve[0][1];
	if (dx * dx + dy * dy).sqrt() < GRID {
		return;
	}
	let mid = to_screen(bezier_sample(curve, 0.5));
	let ta = to_screen(bezier_sample(curve, 0.46));
	let tb = to_screen(bezier_sample(curve, 0.54));
	let dx = tb[0] - ta[0];
	let dy = tb[1] - ta[1];
	let len = (dx * dx + dy * dy).sqrt();
	if len < 1e-3 {
		return;
	}
	let dir = [dx / len, dy / len];
	let perp = [-dir[1], dir[0]];
	let tip = [mid[0] + dir[0] * 9.75 * z, mid[1] + dir[1] * 9.75 * z];
	let back = [mid[0] - dir[0] * 6.75 * z, mid[1] - dir[1] * 6.75 * z];
	let hw = 6.75 * z;
	frame.convex_poly_filled(
		&[
			tip,
			[back[0] + perp[0] * hw, back[1] + perp[1] * hw],
			[back[0] - perp[0] * hw, back[1] - perp[1] * hw],
		],
		color,
		white,
	);
}

/// A wire hides together with a filtered-out endpoint plug.
fn wire_visible(doc: &NodeDocument, w: &GraphWire) -> bool {
	matches!(doc.find_node(w.src_node), Some(n) if !n.hidden)
		&& matches!(doc.find_node(w.dst_node), Some(n) if !n.hidden)
}

/// Node height in canvas units — compact = 1 grid cell; Connected/Full =
/// 1 header cell + a tight pin row each.
fn node_h(rows: usize, mode: ViewMode) -> f32 {
	if mode == ViewMode::Simple {
		GRID
	} else {
		GRID + rows.max(1) as f32 * ROW_H
	}
}

/// Center y (canvas) of pin `row`'s circle — below the header cell
/// (donor `NodeEditorPinRowCenterYCanvas`).
fn pin_row_center_y(node_min: [f32; 2], mode: ViewMode, row: usize) -> f32 {
	if mode == ViewMode::Simple {
		node_min[1] + GRID * 0.5
	} else {
		node_min[1] + GRID + row as f32 * ROW_H + ROW_H * 0.5
	}
}

/// Cubic bezier for a link (donor `NodeEditorLinkBezierApproxCanvas`):
/// control points ease along ±x by `EaseLinkStrength`.
fn link_bezier(a: [f32; 2], b: [f32; 2]) -> [[f32; 2]; 4] {
	let ease = |strength: f32| {
		let dx = b[0] - a[0];
		let dy = b[1] - a[1];
		let half = (dx * dx + dy * dy).sqrt() * 0.5;
		if half < strength {
			strength * (std::f32::consts::PI * 0.5 * half / strength).sin()
		} else {
			strength
		}
	};
	let s = ease(LINK_STRENGTH);
	[a, [a[0] + s, a[1]], [b[0] - s, b[1]], b]
}

fn bezier_sample(c: &[[f32; 2]; 4], t: f32) -> [f32; 2] {
	let u = 1.0 - t;
	let (b0, b1, b2, b3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
	[
		b0 * c[0][0] + b1 * c[1][0] + b2 * c[2][0] + b3 * c[3][0],
		b0 * c[0][1] + b1 * c[1][1] + b2 * c[2][1] + b3 * c[3][1],
	]
}

/// 2D segment intersection (donor `NodeEditorSegSeg2DIntersect`).
fn seg_seg(a0: [f32; 2], a1: [f32; 2], b0: [f32; 2], b1: [f32; 2]) -> bool {
	let (dax, day) = (a1[0] - a0[0], a1[1] - a0[1]);
	let (dbx, dby) = (b1[0] - b0[0], b1[1] - b0[1]);
	let denom = dax * dby - day * dbx;
	if denom.abs() < 1e-7 {
		return false;
	}
	let (wx, wy) = (b0[0] - a0[0], b0[1] - a0[1]);
	let t = (wx * dby - wy * dbx) / denom;
	let u = (wx * day - wy * dax) / denom;
	(0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u)
}

/// Whether segment `a→b` crosses the link curve (donor
/// `NodeEditorScissorHitsApproxBezierPolyline` over a 40-step tessellation).
fn scissor_hits(curve: &[[f32; 2]; 4], a: [f32; 2], b: [f32; 2]) -> bool {
	let mut prev = curve[0];
	for step in 1..=40 {
		let cur = bezier_sample(curve, step as f32 / 40.0);
		if seg_seg(prev, cur, a, b) {
			return true;
		}
		prev = cur;
	}
	false
}

/// Socket color by plug dtype — semantic palette (not style-derived).
fn plug_color(dtype: PlugType) -> u32 {
	use oa::ui::imgui::hex_rgba;
	match dtype {
		PlugType::Float => hex_rgba(0xa0a0a0ff),
		PlugType::Int => hex_rgba(0x40b4a0ff),
		PlugType::Bool => hex_rgba(0xb45050ff),
		PlugType::Color3 => hex_rgba(0xd0b43cff),
		PlugType::Vector3 => hex_rgba(0x5080dcff),
	}
}

/// Where a pin drag originated (a document pin, including `.r`/`.g`/`.b`
/// sub-channels of `Color3` plugs).
#[derive(Clone, PartialEq)]
struct DragPin {
	node: u64,
	pin: String,
	dir: PlugDir,
	dtype: PlugType,
}

/// In-progress interaction.
enum Drag {
	None,
	Pan {
		last: [f32; 2],
	},
	Nodes {
		last_canvas: [f32; 2],
		origins: Vec<(u64, [f32; 2])>,
		moved: bool,
	},
	Backdrop {
		index: usize,
		last_canvas: [f32; 2],
	},
	Marquee {
		start_canvas: [f32; 2],
		additive: bool,
	},
	Link {
		from: DragPin,
		cur_canvas: [f32; 2],
	},
	/// RMB press: horizontal drag dollies (viewport convention); a release
	/// without motion opens the creation palette on empty canvas.
	Zoom {
		press: [f32; 2],
		last: [f32; 2],
		anchor: [f32; 2],
		palette: bool,
		moved: bool,
	},
	Scissors {
		points: Vec<[f32; 2]>,
	},
}

/// The Tab/RMB creation palette state.
struct Palette {
	canvas_pos: [f32; 2],
	filter: String,
	/// Pin that initiated a drag-to-empty-canvas drop; the created node
	/// auto-connects its first compatible plug (spec §8.3).
	autoconnect: Option<DragPin>,
}

/// Domain-agnostic node graph canvas. The pane feeds it raw input events and
/// draws it into a `Frame`; all edits go through [`NodeDocument::execute`].
pub(in crate::editor) struct NodeCanvas {
	/// Camera position in canvas units (top-left of the view).
	pan: [f32; 2],
	/// Pixels per canvas unit at UI scale 1.
	zoom: f32,
	rect: Rect,
	hovered: bool,
	owns_press: bool,
	selection: HashSet<u64>,
	selected_wires: Vec<GraphWire>,
	drag: Drag,
	palette: Option<Palette>,
	/// Requested palette open (applied inside `draw` where `Frame` exists).
	open_palette: bool,
	/// Force-activate the palette filter field on the next popup layout.
	palette_focus: bool,
	/// Enter pressed while the palette is open — instantiate the first match.
	palette_confirm: bool,
	/// Last UI content scale observed in `draw`/`pointer` (used by `F`/`A`).
	last_scale: f32,
	space_down: bool,
	mouse_canvas: [f32; 2],
	clipboard_write: Option<String>,
	/// Hover feedback: pin under the pointer, wire under the pointer,
	/// node body under the pointer.
	hover_pin: Option<DragPin>,
	hover_wire: Option<GraphWire>,
	hover_node: Option<u64>,
	/// Expanded `Color3` plugs showing `R`/`G`/`B` sub-channel rows (session
	/// micro-outliner state keyed by `(node_id, base_plug_name)`).
	expanded_plugs: HashSet<(u64, &'static str)>,
}

impl NodeCanvas {
	pub(in crate::editor) fn new() -> Self {
		Self {
			pan: [-320.0, -180.0],
			zoom: 1.0,
			rect: Rect::new([0.0; 2], [0.0; 2]),
			hovered: false,
			owns_press: false,
			selection: HashSet::new(),
			selected_wires: Vec::new(),
			drag: Drag::None,
			palette: None,
			open_palette: false,
			palette_focus: false,
			palette_confirm: false,
			last_scale: 1.0,
			space_down: false,
			mouse_canvas: [0.0; 2],
			clipboard_write: None,
			hover_pin: None,
			hover_wire: None,
			hover_node: None,
			expanded_plugs: HashSet::new(),
		}
	}

	pub(in crate::editor) fn owns_press(&self) -> bool {
		self.owns_press || !matches!(self.drag, Drag::None) || self.palette.is_some()
	}

	pub(in crate::editor) fn take_clipboard_write(&mut self) -> Option<String> {
		self.clipboard_write.take()
	}

	/// Cancel any in-progress drag, restoring displaced nodes to their
	/// pre-drag origins so cancelled drags never leave unjournaled edits.
	fn cancel_drag(&mut self, doc: &mut NodeDocument) {
		let drag = std::mem::replace(&mut self.drag, Drag::None);
		self.owns_press = false;
		if let Drag::Nodes { origins, moved, .. } = drag
			&& moved
		{
			for (id, pos) in origins {
				if let Some(n) = doc.find_node_mut(id) {
					n.pos = pos;
				}
			}
		}
	}

	pub(in crate::editor) fn blur(&mut self, doc: &mut NodeDocument) {
		self.hovered = false;
		self.cancel_drag(doc);
		self.palette = None;
		self.palette_confirm = false;
		self.space_down = false;
		self.hover_pin = None;
		self.hover_wire = None;
		self.hover_node = None;
	}

	/// Drop deleted or hidden nodes and wires from selection (and prune
	/// expander entries for deleted nodes).
	pub(in crate::editor) fn prune_selection(&mut self, doc: &NodeDocument) {
		self
			.selection
			.retain(|&id| doc.find_node(id).is_some_and(|n| !n.hidden));
		self
			.selected_wires
			.retain(|w| doc.wires.contains(w) && wire_visible(doc, w));
		self
			.expanded_plugs
			.retain(|&(id, _)| doc.find_node(id).is_some());
	}

	/// Auto-expand any `Color3` plug that already has wired `.r`/`.g`/`.b`
	/// sub-channels (e.g. after loading or pasting a channel-wired network).
	pub(in crate::editor) fn expand_wired_channels(
		&mut self,
		doc: &NodeDocument,
		domain: &dyn NodeDomain,
	) {
		for w in &doc.wires {
			for (node_id, pin) in [(w.src_node, &w.src_pin), (w.dst_node, &w.dst_pin)] {
				if let Some((base, _)) = split_channel_pin(pin)
					&& let Some(node) = doc.find_node(node_id)
					&& let Some(desc) = domain.type_desc(&node.type_name)
					&& let Some(plug) = desc
						.plugs
						.iter()
						.find(|p| p.name == base && p.dtype == PlugType::Color3)
				{
					self.expanded_plugs.insert((node_id, plug.name));
				}
			}
		}
	}

	// ── Coordinates ───────────────────────────────────────────────────

	fn to_canvas(&self, screen: [f32; 2], scale: f32) -> [f32; 2] {
		let z = self.zoom * scale;
		[
			self.pan[0] + (screen[0] - self.rect.min()[0]) / z,
			self.pan[1] + (screen[1] - self.rect.min()[1]) / z,
		]
	}

	fn to_screen(&self, canvas: [f32; 2], scale: f32) -> [f32; 2] {
		let z = self.zoom * scale;
		[
			self.rect.min()[0] + (canvas[0] - self.pan[0]) * z,
			self.rect.min()[1] + (canvas[1] - self.pan[1]) * z,
		]
	}

	// ── Layout helpers ────────────────────────────────────────────────

	/// Outer node rect in canvas units.
	fn node_rect(&self, doc: &NodeDocument, domain: &dyn NodeDomain, node_id: u64) -> Option<Rect> {
		let node = doc.find_node(node_id)?;
		if node.hidden {
			return None;
		}
		let desc = domain.type_desc(&node.type_name)?;
		let (inputs, outputs) = plugs_by_dir(desc);
		let rows = pin_row_pairs(
			&inputs,
			&outputs,
			node.view_mode,
			|pin| doc.pin_linked(node_id, pin),
			|pin| self.expanded_plugs.contains(&(node_id, pin)),
		);
		let h = node_h(rows.len(), node.view_mode);
		Some(Rect::new(node.pos, [node.pos[0] + NODE_W, node.pos[1] + h]))
	}

	/// Pin circle center in canvas units (donor `NodeEditorPinCanvasApprox`),
	/// folding `.r`/`.g`/`.b` channels onto their parent `Color3` socket when
	/// collapsed or in `Simple` mode.
	fn pin_pos(
		&self,
		doc: &NodeDocument,
		domain: &dyn NodeDomain,
		node_id: u64,
		pin: &str,
	) -> Option<[f32; 2]> {
		let node = doc.find_node(node_id)?;
		if node.hidden {
			return None;
		}
		let desc = domain.type_desc(&node.type_name)?;
		let (dir, _) = resolve_plug(desc, pin)?;
		let (inputs, outputs) = plugs_by_dir(desc);
		let rows = pin_row_pairs(
			&inputs,
			&outputs,
			node.view_mode,
			|p| doc.pin_linked(node_id, p),
			|p| self.expanded_plugs.contains(&(node_id, p)),
		);
		let row = if node.view_mode == ViewMode::Simple {
			0
		} else {
			let base_pin = split_channel_pin(pin).map_or(pin, |(b, _)| b);
			rows
				.iter()
				.position(|(ip, op)| {
					ip.is_some_and(|s| s.matches_pin(pin)) || op.is_some_and(|s| s.matches_pin(pin))
				})
				.or_else(|| {
					rows.iter().position(|(ip, op)| {
						ip.is_some_and(|s| s.channel.is_none() && s.base == base_pin)
							|| op.is_some_and(|s| s.channel.is_none() && s.base == base_pin)
					})
				})
				.unwrap_or(0)
		};
		let y = pin_row_center_y(node.pos, node.view_mode, row);
		let node_right = node.pos[0] + NODE_W;
		let x = if dir == PlugDir::Input {
			node.pos[0] - PIN_OUTSIDE_GAP - PIN_R
		} else {
			node_right + PIN_OUTSIDE_GAP + PIN_R
		};
		Some([x, y])
	}

	/// Hit-test visible pins, then micro-outliner `[+]`/`[-]` expanders, then
	/// node bodies, then backdrop rects, then wires.
	fn hit_test(&self, doc: &NodeDocument, domain: &dyn NodeDomain, canvas: [f32; 2]) -> Hit {
		let linked = linked_pin_set(doc);
		// Visible pins first (outside the node rect, so they need priority).
		let hit_r2 = (PIN_R * 1.5) * (PIN_R * 1.5);
		for node in doc.nodes.iter().rev() {
			if node.hidden {
				continue;
			}
			let Some(desc) = domain.type_desc(&node.type_name) else {
				continue;
			};
			let (inputs, outputs) = plugs_by_dir(desc);
			let rows = pin_row_pairs(
				&inputs,
				&outputs,
				node.view_mode,
				|p| linked.contains(&(node.id, p)),
				|p| self.expanded_plugs.contains(&(node.id, p)),
			);
			let node_right = node.pos[0] + NODE_W;
			for (row, (ip, op)) in rows.iter().enumerate() {
				let cy = pin_row_center_y(node.pos, node.view_mode, row);
				for slot in [ip, op].into_iter().flatten() {
					let cx = if slot.dir == PlugDir::Input {
						node.pos[0] - PIN_OUTSIDE_GAP - PIN_R
					} else {
						node_right + PIN_OUTSIDE_GAP + PIN_R
					};
					let dx = canvas[0] - cx;
					let dy = canvas[1] - cy;
					if dx * dx + dy * dy <= hit_r2 {
						return Hit::Pin(DragPin {
							node: node.id,
							pin: slot.pin_name(),
							dir: slot.dir,
							dtype: slot.dtype,
						});
					}
				}
			}
		}
		// Micro-outliner `[+]`/`[-]` expanders and node bodies, topmost first.
		for node in doc.nodes.iter().rev() {
			if node.hidden {
				continue;
			}
			let Some(desc) = domain.type_desc(&node.type_name) else {
				continue;
			};
			let (inputs, outputs) = plugs_by_dir(desc);
			let rows = pin_row_pairs(
				&inputs,
				&outputs,
				node.view_mode,
				|p| linked.contains(&(node.id, p)),
				|p| self.expanded_plugs.contains(&(node.id, p)),
			);
			let h = node_h(rows.len(), node.view_mode);
			let r = Rect::new(node.pos, [node.pos[0] + NODE_W, node.pos[1] + h]);
			if !r.contains(canvas) {
				continue;
			}
			if node.view_mode != ViewMode::Simple {
				for (row, (ip, op)) in rows.iter().enumerate() {
					for slot in [ip, op].into_iter().flatten() {
						if slot.expandable
							&& expander_rect_canvas(node.pos, node.view_mode, row, slot.dir).contains(canvas)
						{
							return Hit::Expander {
								node: node.id,
								pin: slot.base,
							};
						}
					}
				}
			}
			return Hit::Node(node.id);
		}
		// Backdrop interiors.
		for (i, b) in doc.backdrops.iter().enumerate().rev() {
			let r = Rect::new(b.rect[0], b.rect[1]);
			if r.contains(canvas) {
				return Hit::Backdrop(i);
			}
		}
		// Wires: distance to tessellated curve.
		for w in &doc.wires {
			if !wire_visible(doc, w) {
				continue;
			}
			let (Some(a), Some(b)) = (
				self.pin_pos(doc, domain, w.src_node, &w.src_pin),
				self.pin_pos(doc, domain, w.dst_node, &w.dst_pin),
			) else {
				continue;
			};
			let curve = link_bezier(a, b);
			let mut prev = curve[0];
			for step in 1..=24 {
				let cur = bezier_sample(&curve, step as f32 / 24.0);
				if dist_seg(canvas, prev, cur) <= 4.0 {
					return Hit::Wire(w.clone());
				}
				prev = cur;
			}
		}
		Hit::Empty
	}

	// ── Input ─────────────────────────────────────────────────────────

	/// Raw pointer/scroll/key event while docked. `scale` is the UI content
	/// scale so canvas-space math stays in unscaled units.
	pub(in crate::editor) fn pointer(
		&mut self,
		event: &InputEvent,
		permit_start: bool,
		scale: f32,
		domain: &dyn NodeDomain,
		doc: &mut NodeDocument,
	) {
		self.last_scale = scale.max(0.5);
		let pos = [event.mouse_x, event.mouse_y];
		let canvas = self.to_canvas(pos, scale);
		self.mouse_canvas = canvas;
		match event.kind {
			InputEventKind::MouseMove => {
				self.hovered = self.rect.contains(pos);
				match &mut self.drag {
					Drag::Pan { last } => {
						let z = self.zoom * scale;
						self.pan[0] -= (pos[0] - last[0]) / z;
						self.pan[1] -= (pos[1] - last[1]) / z;
						*last = pos;
					}
					Drag::Nodes {
						last_canvas, moved, ..
					} => {
						let d = [canvas[0] - last_canvas[0], canvas[1] - last_canvas[1]];
						if d[0] != 0.0 || d[1] != 0.0 {
							*moved = true;
							for id in self.selection.clone() {
								if let Some(n) = doc.find_node_mut(id)
									&& !n.locked
								{
									n.pos[0] += d[0];
									n.pos[1] += d[1];
								}
							}
							*last_canvas = canvas;
						}
					}
					Drag::Backdrop { index, last_canvas } => {
						let d = [canvas[0] - last_canvas[0], canvas[1] - last_canvas[1]];
						if let Some(b) = doc.backdrops.get_mut(*index) {
							b.rect[0][0] += d[0];
							b.rect[0][1] += d[1];
							b.rect[1][0] += d[0];
							b.rect[1][1] += d[1];
							// Drag moves every node whose center is inside (spec §9.4).
							let r = Rect::new(b.rect[0], b.rect[1]);
							for n in doc.nodes.iter_mut() {
								if !n.locked && r.contains(n.pos) {
									n.pos[0] += d[0];
									n.pos[1] += d[1];
								}
							}
						}
						*last_canvas = canvas;
					}
					Drag::Zoom {
						press,
						last,
						anchor,
						moved,
						..
					} => {
						let dx = pos[0] - last[0];
						if !*moved && (pos[0] - press[0]).abs() + (pos[1] - press[1]).abs() > 4.0 {
							*moved = true;
						}
						if *moved {
							// Horizontal RMB drag dollies (viewport
							// convention): right zooms in, left zooms out,
							// anchored at the press point.
							self.zoom = (self.zoom * 1.01_f32.powf(dx)).clamp(ZOOM_MIN, ZOOM_MAX);
							let z = self.zoom * scale;
							self.pan[0] = anchor[0] - (press[0] - self.rect.min()[0]) / z;
							self.pan[1] = anchor[1] - (press[1] - self.rect.min()[1]) / z;
						}
						*last = pos;
					}
					Drag::Link { cur_canvas, .. } => *cur_canvas = canvas,
					Drag::Scissors { points }
						if points
							.last()
							.is_none_or(|p| (p[0] - canvas[0]).abs() + (p[1] - canvas[1]).abs() > 0.5) =>
					{
						points.push(canvas);
					}
					_ => {}
				}
				// Refresh hover feedback while idle or hovering drop targets mid-link.
				if matches!(self.drag, Drag::None) && self.hovered {
					match self.hit_test(doc, domain, canvas) {
						Hit::Pin(p) => {
							self.hover_pin = Some(p);
							self.hover_wire = None;
							self.hover_node = None;
						}
						Hit::Node(id) => {
							self.hover_pin = None;
							self.hover_wire = None;
							self.hover_node = Some(id);
						}
						Hit::Wire(w) => {
							self.hover_pin = None;
							self.hover_wire = Some(w);
							self.hover_node = None;
						}
						_ => {
							self.hover_pin = None;
							self.hover_wire = None;
							self.hover_node = None;
						}
					}
				} else if let Drag::Link { from, .. } = &self.drag {
					let from = from.clone();
					self.hover_wire = None;
					self.hover_node = None;
					self.hover_pin = match self.hit_test(doc, domain, canvas) {
						Hit::Pin(p)
							if link_compatible_pin(&from, p.node, &p.pin, p.dir, p.dtype, domain, Some(doc)) =>
						{
							Some(p)
						}
						_ => None,
					};
				}
			}
			InputEventKind::MouseLeave => {
				self.hovered = false;
				if !self.owns_press() {
					self.hover_pin = None;
					self.hover_wire = None;
					self.hover_node = None;
				}
			}
			InputEventKind::MouseDown if permit_start && self.rect.contains(pos) => {
				self.owns_press = true;
				let mods = event.modifiers;
				match event.button {
					// Scissors: Ctrl+Shift+LMB.
					1 if mods & INPUT_MOD_CTRL != 0 && mods & INPUT_MOD_SHIFT != 0 => {
						self.drag = Drag::Scissors {
							points: vec![canvas],
						};
					}
					// Pan: MMB, or Space+LMB.
					2 | 1 if event.button == 2 || self.space_down => {
						self.drag = Drag::Pan { last: pos };
					}
					1 => match self.hit_test(doc, domain, canvas) {
						Hit::Expander { node, pin } => {
							if !self.expanded_plugs.insert((node, pin)) {
								self.expanded_plugs.remove(&(node, pin));
							}
						}
						Hit::Pin(pin) => {
							// Dragging an already-wired input picks up the
							// wire's source end (Maya behavior).
							let mut from = pin.clone();
							if pin.dir == PlugDir::Input
								&& let Some(w) = doc.input_wire(pin.node, &pin.pin).cloned()
							{
								if let Some(desc) = doc
									.find_node(w.src_node)
									.and_then(|n| domain.type_desc(&n.type_name))
									&& let Some((_, dtype)) = resolve_plug(desc, &w.src_pin)
								{
									from = DragPin {
										node: w.src_node,
										pin: w.src_pin.clone(),
										dir: PlugDir::Output,
										dtype,
									};
								}
								let _ = doc.execute(GraphCommand::DisconnectMany { wires: vec![w] });
							}
							self.drag = Drag::Link {
								from,
								cur_canvas: canvas,
							};
						}
						Hit::Node(id) => {
							// View-mode cycle button region?
							if self.view_button_hit(doc, domain, id, canvas) {
								if let Some(n) = doc.find_node(id) {
									let next = n.view_mode.next();
									let _ = doc.execute(GraphCommand::SetViewMode {
										ids: vec![id],
										mode: next,
									});
								}
								return;
							}
							if mods & INPUT_MOD_SHIFT != 0 || mods & INPUT_MOD_CTRL != 0 {
								if !self.selection.insert(id) {
									self.selection.remove(&id);
								}
							} else if !self.selection.contains(&id) {
								self.selection.clear();
								self.selection.insert(id);
							}
							self.selected_wires.clear();
							let origins = self
								.selection
								.iter()
								.filter_map(|&nid| doc.find_node(nid).map(|n| (nid, n.pos)))
								.collect();
							self.drag = Drag::Nodes {
								last_canvas: canvas,
								origins,
								moved: false,
							};
						}
						Hit::Backdrop(index) => {
							self.drag = Drag::Backdrop {
								index,
								last_canvas: canvas,
							};
						}
						Hit::Wire(w) => {
							if mods & (INPUT_MOD_SHIFT | INPUT_MOD_CTRL) == 0 {
								self.selection.clear();
								self.selected_wires.clear();
							}
							if !self.selected_wires.contains(&w) {
								self.selected_wires.push(w);
							}
						}
						Hit::Empty => {
							let additive = mods & INPUT_MOD_SHIFT != 0;
							self.drag = Drag::Marquee {
								start_canvas: canvas,
								additive,
							};
						}
					},
					3 => {
						// RMB: becomes a dolly drag; a clean click on empty
						// canvas opens the creation palette (viewport nav).
						self.drag = Drag::Zoom {
							press: pos,
							last: pos,
							anchor: canvas,
							palette: matches!(self.hit_test(doc, domain, canvas), Hit::Empty),
							moved: false,
						};
					}
					_ => {}
				}
			}
			InputEventKind::MouseUp if self.owns_press => {
				self.owns_press = false;
				let drag = std::mem::replace(&mut self.drag, Drag::None);
				match drag {
					Drag::Nodes { origins, moved, .. } => {
						if moved {
							// Restore then commit as one undoable command.
							let finals: Vec<(u64, [f32; 2])> = origins
								.iter()
								.filter_map(|&(id, _)| doc.find_node(id).map(|n| (id, n.pos)))
								.collect();
							for (id, pos) in &origins {
								if let Some(n) = doc.find_node_mut(*id) {
									n.pos = *pos;
								}
							}
							let _ = doc.execute(GraphCommand::MoveNodes { moves: finals });
						}
					}
					Drag::Link { from, cur_canvas } => {
						match self.hit_test(doc, domain, cur_canvas) {
							Hit::Pin(dst) => self.finish_link(from, dst, domain, doc),
							// Drop on empty canvas: open the palette; the created
							// node auto-connects (spec §8.3).
							Hit::Empty | Hit::Backdrop(_) => {
								self.palette = Some(Palette {
									canvas_pos: cur_canvas,
									filter: String::new(),
									autoconnect: Some(from),
								});
								self.open_palette = true;
							}
							_ => {}
						}
					}
					Drag::Zoom {
						anchor,
						palette,
						moved,
						..
					} => {
						if !moved && palette {
							self.palette = Some(Palette {
								canvas_pos: anchor,
								filter: String::new(),
								autoconnect: None,
							});
							self.open_palette = true;
						}
					}
					Drag::Marquee {
						start_canvas,
						additive,
					} => {
						let r = Rect::new(
							[
								start_canvas[0].min(canvas[0]),
								start_canvas[1].min(canvas[1]),
							],
							[
								start_canvas[0].max(canvas[0]),
								start_canvas[1].max(canvas[1]),
							],
						);
						let tiny = r.width() < 3.0 && r.height() < 3.0;
						if !additive {
							self.selection.clear();
							self.selected_wires.clear();
						}
						if !tiny {
							for n in &doc.nodes {
								if let Some(nr) = self.node_rect(doc, domain, n.id)
									&& (0..2).all(|a| nr.min()[a] < r.max()[a] && nr.max()[a] > r.min()[a])
								{
									self.selection.insert(n.id);
								}
							}
						}
					}
					Drag::Scissors { points } => {
						let mut cuts = Vec::new();
						for w in &doc.wires {
							if !wire_visible(doc, w) {
								continue;
							}
							let (Some(a), Some(b)) = (
								self.pin_pos(doc, domain, w.src_node, &w.src_pin),
								self.pin_pos(doc, domain, w.dst_node, &w.dst_pin),
							) else {
								continue;
							};
							let curve = link_bezier(a, b);
							let hit = points
								.windows(2)
								.any(|seg| scissor_hits(&curve, seg[0], seg[1]));
							if hit {
								cuts.push(w.clone());
							}
						}
						if !cuts.is_empty() {
							let _ = doc.execute(GraphCommand::DisconnectMany { wires: cuts });
						}
					}
					_ => {}
				}
			}
			InputEventKind::MouseScroll if self.hovered => {
				// Zoom toward the cursor (spec §8.1).
				let delta = if event.scroll_y.abs() > 0.01 {
					event.scroll_y
				} else {
					event.scroll_x
				};
				if delta.abs() > 0.01 {
					let anchor = canvas;
					let factor = if delta > 0.0 { 1.1 } else { 1.0 / 1.1 };
					self.zoom = (self.zoom * factor).clamp(ZOOM_MIN, ZOOM_MAX);
					// Keep `anchor` under the cursor after the zoom change.
					let z = self.zoom * scale;
					self.pan[0] = anchor[0] - (pos[0] - self.rect.min()[0]) / z;
					self.pan[1] = anchor[1] - (pos[1] - self.rect.min()[1]) / z;
				}
			}
			InputEventKind::KeyDown if event.key == Key::Space => self.space_down = true,
			InputEventKind::KeyUp if event.key == Key::Space => self.space_down = false,
			InputEventKind::WindowBlur => self.blur(doc),
			_ => {}
		}
	}

	/// Finish a link drag dropped on `dst` (either direction normalized).
	fn finish_link(
		&mut self,
		from: DragPin,
		dst: DragPin,
		domain: &dyn NodeDomain,
		doc: &mut NodeDocument,
	) {
		let (src, dst) = match (from.dir, dst.dir) {
			(PlugDir::Output, PlugDir::Input) => (from, dst),
			(PlugDir::Input, PlugDir::Output) => (dst, from),
			_ => return,
		};
		let can = domain.can_connect(
			PinRef {
				node: src.node,
				name: src.pin.as_str(),
				dir: src.dir,
				dtype: src.dtype,
			},
			PinRef {
				node: dst.node,
				name: dst.pin.as_str(),
				dir: dst.dir,
				dtype: dst.dtype,
			},
		);
		if can {
			let _ = doc.execute(GraphCommand::Connect {
				wire: GraphWire {
					src_node: src.node,
					src_pin: src.pin,
					dst_node: dst.node,
					dst_pin: dst.pin,
				},
			});
		}
	}

	/// The small S/C/F cycle button rect inside `node` (canvas units).
	fn view_button_hit(
		&self,
		doc: &NodeDocument,
		domain: &dyn NodeDomain,
		node_id: u64,
		canvas: [f32; 2],
	) -> bool {
		let Some(r) = self.node_rect(doc, domain, node_id) else {
			return false;
		};
		// The S/C/F letter centers on the top-right grid cell in every mode.
		let cx = r.max()[0] - GRID * 0.5;
		let cy = r.min()[1] + GRID * 0.5;
		// One grid cell of hit area around the S/C/F button.
		let half = GRID * 0.5;
		(canvas[0] - cx).abs() <= half && (canvas[1] - cy).abs() <= half
	}

	// ── Keys ──────────────────────────────────────────────────────────

	/// Shortcut handling while the pane is hovered or owns the press.
	/// Returns `true` when the event was consumed. `clipboard` yields the
	/// system clipboard text for paste.
	pub(in crate::editor) fn route_key(
		&mut self,
		event: &InputEvent,
		clipboard: &mut dyn FnMut() -> Option<String>,
		domain: &dyn NodeDomain,
		doc: &mut NodeDocument,
	) -> bool {
		let focused = self.hovered || self.owns_press() || self.palette.is_some();
		if !focused {
			return false;
		}
		if event.kind != InputEventKind::KeyDown || event.key_repeat {
			// Pointer events must fall through to `handle_event` → `pointer()`;
			// swallowing them here starves the palette popup of clicks. Text
			// entry is owned by the filter field's `input_text`/`WidgetTextInput`.
			return false;
		}
		let ctrl = event.modifiers & INPUT_MOD_CTRL != 0;
		let shift = event.modifiers & INPUT_MOD_SHIFT != 0;
		// Palette navigation first.
		if self.palette.is_some() {
			match event.key {
				Key::Escape => {
					self.palette = None;
					self.palette_confirm = false;
					return true;
				}
				Key::Backspace => {
					if let Some(p) = &mut self.palette {
						p.filter.pop();
					}
					return true;
				}
				Key::Return | Key::KpEnter => {
					self.palette_confirm = true;
					return true;
				}
				_ => return true,
			}
		}
		match event.key {
			Key::Tab => {
				self.palette = Some(Palette {
					canvas_pos: self.mouse_canvas,
					filter: String::new(),
					autoconnect: None,
				});
				self.open_palette = true;
				true
			}
			Key::Escape => {
				if !matches!(self.drag, Drag::None) {
					self.cancel_drag(doc);
				} else {
					self.selection.clear();
					self.selected_wires.clear();
				}
				true
			}
			Key::Delete | Key::Backspace => {
				if !self.selected_wires.is_empty() {
					let _ = doc.execute(GraphCommand::DisconnectMany {
						wires: self.selected_wires.clone(),
					});
					self.selected_wires.clear();
				}
				if !self.selection.is_empty() {
					let _ = doc.execute(GraphCommand::RemoveNodes {
						ids: self.selection.iter().copied().collect(),
					});
					self.selection.clear();
				}
				true
			}
			Key::A if ctrl => {
				self.selection = doc
					.nodes
					.iter()
					.filter(|n| !n.hidden)
					.map(|n| n.id)
					.collect();
				true
			}
			Key::A => {
				self.reset_view();
				true
			}
			Key::F => {
				self.frame_selection(doc, domain);
				true
			}
			Key::Num1 | Key::Kp1 => self.set_view_mode(doc, ViewMode::Simple),
			Key::Num2 | Key::Kp2 => self.set_view_mode(doc, ViewMode::Connected),
			Key::Num3 | Key::Kp3 => self.set_view_mode(doc, ViewMode::Full),
			Key::Num0 | Key::Kp0 => {
				let ids: Vec<u64> = self.selection.iter().copied().collect();
				if ids.is_empty() {
					return false;
				}
				let _ = doc.execute(GraphCommand::CycleViewMode { ids });
				true
			}
			Key::C if ctrl => {
				if !self.selection.is_empty() {
					let ids: Vec<u64> = self.selection.iter().copied().collect();
					self.clipboard_write = Some(doc.clipboard_copy(&ids));
				}
				true
			}
			Key::V if ctrl => {
				let Some(text) = clipboard() else {
					return true;
				};
				let offset = if shift {
					// Paste at cursor: anchor the pasted bounds at the mouse.
					[0.0, 0.0]
				} else {
					[40.0, 40.0]
				};
				let target = if shift {
					// Compute the fragment's min corner, then shift to cursor.
					match paste_offset_to(&text, self.mouse_canvas) {
						Some(off) => off,
						None => offset,
					}
				} else {
					offset
				};
				if let Ok(ids) = doc.clipboard_paste(&text, target) {
					strip_duplicate_material_ids(doc, &ids);
					self.selection = ids.into_iter().collect();
					self.selected_wires.clear();
				}
				true
			}
			Key::D if ctrl => {
				if !self.selection.is_empty() {
					let ids: Vec<u64> = self.selection.iter().copied().collect();
					let text = doc.clipboard_copy(&ids);
					if let Ok(ids) = doc.clipboard_paste(&text, [40.0, 40.0]) {
						strip_duplicate_material_ids(doc, &ids);
						self.selection = ids.into_iter().collect();
						self.selected_wires.clear();
					}
				}
				true
			}
			Key::Z if ctrl && shift => {
				doc.redo();
				true
			}
			Key::Z if ctrl => {
				doc.undo();
				true
			}
			Key::Y if ctrl => {
				doc.redo();
				true
			}
			_ => false,
		}
	}

	fn set_view_mode(&mut self, doc: &mut NodeDocument, mode: ViewMode) -> bool {
		if self.selection.is_empty() {
			return false;
		}
		let _ = doc.execute(GraphCommand::SetViewMode {
			ids: self.selection.iter().copied().collect(),
			mode,
		});
		true
	}

	/// `A`: reset to 100% zoom with canvas origin centered.
	fn reset_view(&mut self) {
		self.zoom = 1.0;
		let zpx = self.zoom * self.last_scale;
		self.pan = [
			-self.rect.width() / (2.0 * zpx),
			-self.rect.height() / (2.0 * zpx),
		];
	}

	/// `F`: frame the selection (or everything visible) in view.
	pub(in crate::editor) fn frame_selection(&mut self, doc: &NodeDocument, domain: &dyn NodeDomain) {
		let ids: Vec<u64> = if self.selection.is_empty() {
			doc
				.nodes
				.iter()
				.filter(|n| !n.hidden)
				.map(|n| n.id)
				.collect()
		} else {
			self.selection.iter().copied().collect()
		};
		self.frame_nodes(doc, domain, &ids, self.last_scale);
	}

	/// Frame a specific set of node ids cleanly in view using their exact
	/// layout rects and the active UI content scale.
	pub(in crate::editor) fn frame_nodes(
		&mut self,
		doc: &NodeDocument,
		domain: &dyn NodeDomain,
		ids: &[u64],
		scale: f32,
	) {
		if ids.is_empty() || self.rect.width() <= 1.0 || self.rect.height() <= 1.0 {
			return;
		}
		let scale = scale.max(0.5);
		let mut min = [f32::MAX; 2];
		let mut max = [f32::MIN; 2];
		for &id in ids {
			if let Some(r) = self.node_rect(doc, domain, id) {
				min[0] = min[0].min(r.min()[0] - PIN_R * 2.0);
				min[1] = min[1].min(r.min()[1] - 24.0);
				max[0] = max[0].max(r.max()[0] + PIN_R * 2.0);
				max[1] = max[1].max(r.max()[1] + 8.0);
			}
		}
		if min[0] > max[0] {
			return;
		}
		let w = (max[0] - min[0]).max(GRID);
		let h = (max[1] - min[1]).max(GRID);
		let z = (self.rect.width() / (w * scale)).min(self.rect.height() / (h * scale)) * 0.85;
		self.zoom = z.clamp(ZOOM_MIN, ZOOM_MAX);
		let zpx = self.zoom * scale;
		self.pan[0] = (min[0] + max[0]) * 0.5 - self.rect.width() / (2.0 * zpx);
		self.pan[1] = (min[1] + max[1]) * 0.5 - self.rect.height() / (2.0 * zpx);
	}

	/// Currently selected graph-node ids (toolbar R + I/IO/O targets).
	pub(in crate::editor) fn selected_ids(&self) -> Vec<u64> {
		self.selection.iter().copied().collect()
	}

	/// Drop the node selection (after a bulk remove from outside).
	pub(in crate::editor) fn clear_selection(&mut self) {
		self.selection.clear();
		self.selected_wires.clear();
	}

	/// Replace the node selection (toolbar import paths select what they add).
	pub(in crate::editor) fn set_selection(&mut self, ids: &[u64]) {
		self.selection.clear();
		self.selection.extend(ids.iter().copied());
	}

	// ── Draw ──────────────────────────────────────────────────────────

	/// Draw the canvas into `rect` inside `frame`. Mutates `doc` for
	/// palette-created nodes and view-mode button clicks.
	#[allow(clippy::too_many_arguments)]
	pub(in crate::editor) fn draw(
		&mut self,
		frame: &mut Frame<'_>,
		rect: Rect,
		domain: &dyn NodeDomain,
		doc: &mut NodeDocument,
		font: &Font,
		font_size: f32,
		scale: f32,
		style: &Style,
	) {
		self.rect = rect;
		self.last_scale = scale.max(0.5);
		let white = font.white_texel();
		let zpx = self.zoom * scale;
		// Canvas-anchored text rasterizes with the geometry: zoom scales
		// the pane font size, so labels shrink/grow with the nodes. The
		// palette popup stays screen-space.
		let zfs = font_size * self.zoom;

		// ── Background + grid ────────────────────────────────────────
		frame.filled_rect(rect, white, style.colors.window_bg);
		// Viewport-style tiers (scene_grid.frag.slang): minor every cell,
		// major every 10 cells, emphasized axes through the origin. Each
		// tier fades out as its projected spacing shrinks toward a few
		// pixels instead of popping or aliasing. Palette matches the
		// viewport's DARK_GRID_* constants: white minors at 4.5%, light
		// grey majors at 16%, black axes at 82%.
		let fade = |spacing_px: f32| ((spacing_px - 2.0) / 4.0).clamp(0.0, 1.0);
		let minor_a = fade(GRID * zpx);
		let major_a = fade(GRID * 10.0 * zpx);
		let grid_col = mul_alpha(hex_rgba(0xffff_ff0b), minor_a);
		let grid_major = mul_alpha(hex_rgba(0xc7cc_d129), major_a);
		let axis_col = hex_rgba(0x0000_00d1);
		if minor_a > 0.0 {
			let step = GRID * zpx;
			let start_x = rect.min()[0] - ((self.pan[0] * zpx) % step + step) % step;
			let start_y = rect.min()[1] - ((self.pan[1] * zpx) % step + step) % step;
			let mut x = start_x;
			while x < rect.max()[0] {
				frame.line([x, rect.min()[1]], [x, rect.max()[1]], grid_col, 1.0, white);
				x += step;
			}
			let mut y = start_y;
			while y < rect.max()[1] {
				frame.line([rect.min()[0], y], [rect.max()[0], y], grid_col, 1.0, white);
				y += step;
			}
		}
		if major_a > 0.0 {
			let step = GRID * 10.0 * zpx;
			let start_x = rect.min()[0] - ((self.pan[0] * zpx) % step + step) % step;
			let start_y = rect.min()[1] - ((self.pan[1] * zpx) % step + step) % step;
			let mut x = start_x;
			while x < rect.max()[0] {
				frame.line(
					[x, rect.min()[1]],
					[x, rect.max()[1]],
					grid_major,
					1.0,
					white,
				);
				x += step;
			}
			let mut y = start_y;
			while y < rect.max()[1] {
				frame.line(
					[rect.min()[0], y],
					[rect.max()[0], y],
					grid_major,
					1.0,
					white,
				);
				y += step;
			}
			// Origin axes — the canvas counterpart of the viewport's X/Z
			// axis lines: thicker, brighter strokes through (0,0).
			let o = self.to_screen([0.0, 0.0], scale);
			if o[0] >= rect.min()[0] && o[0] <= rect.max()[0] {
				frame.line(
					[o[0], rect.min()[1]],
					[o[0], rect.max()[1]],
					axis_col,
					1.5,
					white,
				);
			}
			if o[1] >= rect.min()[1] && o[1] <= rect.max()[1] {
				frame.line(
					[rect.min()[0], o[1]],
					[rect.max()[0], o[1]],
					axis_col,
					1.5,
					white,
				);
			}
		}

		// ── Backdrops ────────────────────────────────────────────────
		for b in &doc.backdrops {
			let r = Rect::new(
				self.to_screen(b.rect[0], scale),
				self.to_screen(b.rect[1], scale),
			);
			let fill = (b.color & 0x00ff_ffff) | (0x30 << 24);
			frame.rect_filled_rounded(r, fill, 8.0 * zpx, RoundCorners::ALL, white);
			frame.rect_stroke(
				r,
				b.color | 0x8000_0000,
				8.0 * zpx,
				RoundCorners::ALL,
				1.5 * scale,
				white,
			);
			frame.label(
				&b.label,
				font,
				zfs,
				Rect::new(
					[r.min()[0] + 6.0 * zpx, r.min()[1] - zfs - 2.0 * zpx],
					[r.max()[0] - 6.0 * zpx, r.min()[1] - 2.0 * zpx],
				),
				[0.0, 0.0],
				style.colors.text_disabled,
			);
		}

		// ── Precompute visible node layouts + pin positions once ─────
		let linked = linked_pin_set(doc);
		struct CachedNode<'a> {
			index: usize,
			desc: &'a NodeTypeDesc,
			r_canvas: Rect,
			rows: Vec<PinRow>,
		}
		let mut cached_nodes: Vec<CachedNode<'_>> = Vec::with_capacity(doc.nodes.len());
		let mut pin_coords: HashMap<(u64, String), [f32; 2]> =
			HashMap::with_capacity(doc.nodes.len() * 4);
		let mut pin_fallback_row0: HashMap<(u64, bool), [f32; 2]> =
			HashMap::with_capacity(doc.nodes.len() * 2);
		for (index, node) in doc.nodes.iter().enumerate() {
			if node.hidden {
				continue;
			}
			let Some(desc) = domain.type_desc(&node.type_name) else {
				continue;
			};
			let (inputs, outputs) = plugs_by_dir(desc);
			let rows = pin_row_pairs(
				&inputs,
				&outputs,
				node.view_mode,
				|p| linked.contains(&(node.id, p)),
				|p| self.expanded_plugs.contains(&(node.id, p)),
			);
			let h = node_h(rows.len(), node.view_mode);
			let r_canvas = Rect::new(node.pos, [node.pos[0] + NODE_W, node.pos[1] + h]);
			let y0 = pin_row_center_y(node.pos, node.view_mode, 0);
			let x_in = node.pos[0] - PIN_OUTSIDE_GAP - PIN_R;
			let x_out = node.pos[0] + NODE_W + PIN_OUTSIDE_GAP + PIN_R;
			pin_fallback_row0.insert((node.id, true), [x_in, y0]);
			pin_fallback_row0.insert((node.id, false), [x_out, y0]);
			for (row, (ip, op)) in rows.iter().enumerate() {
				let cy = pin_row_center_y(node.pos, node.view_mode, row);
				if let Some(s) = ip {
					pin_coords.insert((node.id, s.pin_name()), [x_in, cy]);
				}
				if let Some(s) = op {
					pin_coords.insert((node.id, s.pin_name()), [x_out, cy]);
				}
			}
			cached_nodes.push(CachedNode {
				index,
				desc,
				r_canvas,
				rows,
			});
		}
		let resolve_pin = |node_id: u64, pin: &str, is_input: bool| -> Option<[f32; 2]> {
			pin_coords
				.get(&(node_id, pin.to_owned()))
				.copied()
				.or_else(|| {
					split_channel_pin(pin)
						.and_then(|(base, _)| pin_coords.get(&(node_id, base.to_owned())).copied())
				})
				.or_else(|| pin_fallback_row0.get(&(node_id, is_input)).copied())
		};

		// ── Wires (under nodes) ──────────────────────────────────────
		let link_sel = style.colors.button_active;
		let mut pts_buf: Vec<[f32; 2]> = Vec::with_capacity(25);
		for w in &doc.wires {
			let (Some(a), Some(b)) = (
				resolve_pin(w.src_node, &w.src_pin, false),
				resolve_pin(w.dst_node, &w.dst_pin, true),
			) else {
				continue;
			};
			let curve = link_bezier(a, b);
			// Cull wires whose bounding box is completely outside the pane.
			let sa = self.to_screen(a, scale);
			let sb = self.to_screen(b, scale);
			let margin = LINK_STRENGTH * zpx + 16.0 * scale;
			if sa[0].max(sb[0]) + margin < rect.min()[0]
				|| sa[0].min(sb[0]) - margin > rect.max()[0]
				|| sa[1].max(sb[1]) + margin < rect.min()[1]
				|| sa[1].min(sb[1]) - margin > rect.max()[1]
			{
				continue;
			}
			bezier_polyline_screen(&curve, 24, |p| self.to_screen(p, scale), &mut pts_buf);
			// Links take the source plug's dtype/channel color so a wire reads
			// the same type (or RGB channel) as the circles it joins.
			let base = wire_color(doc, domain, w);
			let hovered = self.hover_wire.as_ref() == Some(w);
			let selected = self.selected_wires.contains(w);
			let col = if selected {
				link_sel
			} else if hovered {
				blend(base, style.colors.text, 0.4)
			} else {
				base
			};
			frame.polyline(&pts_buf, col, false, 3.0 * zpx, white);
			link_arrow(frame, &curve, |p| self.to_screen(p, scale), zpx, col, white);
		}

		// ── Nodes ────────────────────────────────────────────────────
		for cn in &cached_nodes {
			let node = &doc.nodes[cn.index];
			let desc = cn.desc;
			let r_canvas = cn.r_canvas;
			let r = Rect::new(
				self.to_screen(r_canvas.min(), scale),
				self.to_screen(r_canvas.max(), scale),
			);
			// Cull nodes (including label above + pins on sides) outside the pane.
			let pad_x = (PIN_R * 2.0 + 200.0) * zpx;
			let pad_y = (zfs + 16.0 * zpx).max(32.0);
			if r.max()[0] + pad_x < rect.min()[0]
				|| r.min()[0] - pad_x > rect.max()[0]
				|| r.max()[1] + pad_y < rect.min()[1]
				|| r.min()[1] - pad_y > rect.max()[1]
			{
				continue;
			}
			let selected = self.selection.contains(&node.id);
			let hovered = self.hover_node == Some(node.id);
			// Viewport selection vocabulary (scene_post.frag.slang): a
			// 14% blue interior tint on hover plus a blue edge ring; the
			// primary-selection ring is gold.
			let bg = if hovered {
				blend(style.colors.button, HOVER_COL, 0.14)
			} else {
				style.colors.button
			};
			frame.rect_filled_rounded(r, bg, 8.0 * zpx, RoundCorners::ALL, white);

			// The header cell keeps the body color — the node reads as one
			// continuous piece; only the S/C/F letter marks it.
			if hovered {
				frame.rect_stroke(
					r,
					HOVER_COL,
					8.0 * zpx,
					RoundCorners::ALL,
					1.5 * scale,
					white,
				);
			}
			if selected {
				frame.rect_stroke(
					r,
					SELECT_COL,
					8.0 * zpx,
					RoundCorners::ALL,
					2.0 * scale,
					white,
				);
			} else if !hovered {
				frame.rect_stroke(
					r,
					style.colors.border,
					8.0 * zpx,
					RoundCorners::ALL,
					scale,
					white,
				);
			}
			let letter = match node.view_mode {
				ViewMode::Simple => "S",
				ViewMode::Connected => "C",
				ViewMode::Full => "F",
			};
			// The letter centers on the top-right grid cell so node
			// drags can grab the center of the header/body.
			let cy_canvas = r_canvas.min()[1] + GRID * 0.5;
			let bc = self.to_screen([r_canvas.max()[0] - GRID * 0.5, cy_canvas], scale);
			frame.label(
				letter,
				font,
				zfs * 0.85,
				Rect::new(
					[bc[0] - 10.0 * zpx, bc[1] - 8.0 * zpx],
					[bc[0] + 10.0 * zpx, bc[1] + 8.0 * zpx],
				),
				[0.5, 0.5],
				style.colors.text_disabled,
			);

			// Pins, micro-outliner RGB expanders (`[+]`/`[-]` + `| L ●`), and labels.
			let show_names = node.view_mode != ViewMode::Simple;
			let guide = style.colors.text;
			let dot_col = mul_rgb(guide, 0.7);
			let stroke_w = (1.0 * zpx).max(1.0);
			for (row, (ip, op)) in cn.rows.iter().enumerate() {
				for slot in [ip, op].into_iter().flatten() {
					let pin_name = slot.pin_name();
					let Some(&c) = pin_coords.get(&(node.id, pin_name.clone())) else {
						continue;
					};
					let sc = self.to_screen(c, scale);
					let child_linked = slot.channel.is_none()
						&& !slot.expanded
						&& slot.dtype == PlugType::Color3
						&& (0..3).any(|ch| {
							let ch_name = channel_pin_name(slot.base, ch);
							linked.contains(&(node.id, ch_name.as_str()))
						});
					let is_linked = linked.contains(&(node.id, pin_name.as_str())) || child_linked;
					let hover = self
						.hover_pin
						.as_ref()
						.is_some_and(|p| p.node == node.id && p.pin == pin_name);
					let base = slot_color(slot.dtype, slot.channel);
					// Mid link-drag: dim sockets the drag cannot land on.
					let dimmed = matches!(&self.drag, Drag::Link { from, .. }
						if !link_compatible_pin(from, node.id, &pin_name, slot.dir, slot.dtype, domain, Some(doc)));
					let fill = if dimmed {
						blend(base, style.colors.window_bg, 0.80)
					} else if is_linked || hover {
						base
					} else {
						blend(base, style.colors.window_bg, 0.35)
					};
					frame.circle_filled(sc, PIN_R * zpx, fill, 20, white);
					// Unlinked sockets ring in the full dtype/channel color — the fill
					// alone dims too much to keep the types distinguishable.
					if !is_linked && !dimmed {
						frame.circle_stroke(sc, PIN_R * zpx - 0.5, base, 20, (1.5 * zpx).max(1.0), white);
					}
					if hover {
						frame.circle_filled(sc, (PIN_R + 2.0) * zpx, 0xffff_ffff, 20, white);
						frame.circle_filled(sc, PIN_R * zpx, fill, 20, white);
					}
					if show_names {
						let row_cy_c = pin_row_center_y(r_canvas.min(), node.view_mode, row);
						let row_cy = self.to_screen([0.0, row_cy_c], scale)[1];
						let row_top = row_cy - ROW_H * 0.5 * zpx;
						let row_bot = row_cy + ROW_H * 0.5 * zpx;
						let is_in = slot.dir == PlugDir::Input;
						let lane_edge = if is_in {
							sc[0] + (PIN_R + PIN_LABEL_GAP) * zpx
						} else {
							sc[0] - (PIN_R + PIN_LABEL_GAP) * zpx
						};
						let rail_x = if is_in {
							lane_edge + EXP_COL * 0.5 * zpx
						} else {
							lane_edge - EXP_COL * 0.5 * zpx
						};
						if slot.expandable {
							// Outliner-style square `[+]`/`[-]` disclosure box.
							let half = EXP_BOX * 0.5 * zpx;
							let box_rect = Rect::new(
								[rail_x - half, row_cy - half],
								[rail_x + half, row_cy + half],
							);
							if slot.expanded {
								// Join expanded `[-]` box to the first child's rail.
								frame.line(
									[rail_x, box_rect.max()[1]],
									[rail_x, row_bot],
									guide,
									stroke_w,
									white,
								);
							}
							frame.rect_stroke(box_rect, guide, 0.0, RoundCorners::NONE, stroke_w, white);
							let arm = ((EXP_BOX * 0.5 - 2.0).max(1.0)) * zpx;
							frame.line(
								[rail_x - arm, row_cy],
								[rail_x + arm, row_cy],
								guide,
								stroke_w,
								white,
							);
							if !slot.expanded {
								frame.line(
									[rail_x, row_cy - arm],
									[rail_x, row_cy + arm],
									guide,
									stroke_w,
									white,
								);
							}
						} else if let Some(ch) = slot.channel {
							// Outliner-style vertical rail + elbow + filled leaf circle (`| L ●`).
							frame.line([rail_x, row_top], [rail_x, row_cy], guide, stroke_w, white);
							if ch < 2 {
								frame.line([rail_x, row_cy], [rail_x, row_bot], guide, stroke_w, white);
							}
							let stub_end = if is_in {
								lane_edge + EXP_COL * 1.15 * zpx
							} else {
								lane_edge - EXP_COL * 1.15 * zpx
							};
							frame.line([rail_x, row_cy], [stub_end, row_cy], guide, stroke_w, white);
							let dot_r = (EXP_DOT_R * zpx).max(1.0);
							frame.circle_filled([stub_end, row_cy], dot_r, dot_col, 12, white);
						}
						let text_offset = if slot.expandable {
							EXP_COL * zpx
						} else if slot.channel.is_some() {
							(EXP_COL * 1.15 + 5.0) * zpx
						} else {
							0.0
						};
						let lx = if is_in {
							lane_edge + text_offset
						} else {
							lane_edge - text_offset
						};
						let text_w = (LANE_W * zpx - text_offset).max(12.0 * zpx);
						let bounds = if is_in {
							Rect::new([lx, row_cy - zfs * 0.7], [lx + text_w, row_cy + zfs * 0.7])
						} else {
							Rect::new([lx - text_w, row_cy - zfs * 0.7], [lx, row_cy + zfs * 0.7])
						};
						let label_text = match slot.channel {
							Some(ch) => RGB_CHANNELS[ch as usize].1.to_owned(),
							None => plug_label(slot.base),
						};
						frame.label(
							&label_text,
							font,
							zfs * 0.9,
							bounds,
							[if is_in { 0.0 } else { 1.0 }, 0.5],
							style.colors.text,
						);
					}
				}
			}

			// Display name above the node (donor: shadow + alpha ramp).
			let name = if node.display_name.is_empty() {
				desc.display
			} else {
				&node.display_name
			};
			let label_col = mul_alpha(style.colors.text, if selected { 0.95 } else { 0.70 });
			let lc = self.to_screen(
				[r_canvas.center()[0], r_canvas.min()[1] - LABEL_ABOVE_GAP],
				scale,
			);
			frame.label(
				name,
				font,
				zfs,
				Rect::new(
					[lc[0] - 200.0 * zpx, lc[1] - zfs - 2.0 * zpx],
					[lc[0] + 200.0 * zpx, lc[1] - 2.0 * zpx],
				),
				[0.5, 0.0],
				label_col,
			);
		}

		// ── Stickies ─────────────────────────────────────────────────
		for s in &doc.stickies {
			let p = self.to_screen(s.pos, scale);
			frame.label(
				&s.text,
				font,
				zfs * 0.9,
				Rect::new([p[0], p[1]], [p[0] + 240.0 * zpx, p[1] + zfs * 1.6]),
				[0.0, 0.5],
				style.colors.text_disabled,
			);
		}

		// ── In-progress link ─────────────────────────────────────────
		if let Drag::Link { from, cur_canvas } = &self.drag
			&& let Some(a) = resolve_pin(from.node, &from.pin, from.dir == PlugDir::Input)
		{
			let (p0, p1) = if from.dir == PlugDir::Output {
				(a, *cur_canvas)
			} else {
				(*cur_canvas, a)
			};
			let curve = link_bezier(p0, p1);
			bezier_polyline_screen(&curve, 24, |p| self.to_screen(p, scale), &mut pts_buf);
			let ch = split_channel_pin(&from.pin).map(|(_, c)| c as u8);
			let col = slot_color(from.dtype, ch);
			frame.polyline(&pts_buf, col, false, 3.0 * zpx, white);
			link_arrow(frame, &curve, |p| self.to_screen(p, scale), zpx, col, white);
		}

		// ── Marquee ──────────────────────────────────────────────────
		if let Drag::Marquee { start_canvas, .. } = &self.drag {
			let a = self.to_screen(*start_canvas, scale);
			let b = self.to_screen(self.mouse_canvas, scale);
			let r = Rect::new(
				[a[0].min(b[0]), a[1].min(b[1])],
				[a[0].max(b[0]), a[1].max(b[1])],
			);
			let fill = mul_alpha(style.colors.button_active, 0.15);
			frame.filled_rect(r, white, fill);
			frame.rect_stroke(
				r,
				style.colors.button_active,
				0.0,
				RoundCorners::ALL,
				1.0,
				white,
			);
		}

		// ── Scissors stroke ──────────────────────────────────────────
		if let Drag::Scissors { points } = &self.drag {
			let pts: Vec<[f32; 2]> = points.iter().map(|&p| self.to_screen(p, scale)).collect();
			frame.polyline(&pts, 0xff5040ff_u32, false, 2.0 * scale, white);
		}

		// ── Palette popup ────────────────────────────────────────────
		if self.open_palette {
			self.open_palette = false;
			self.palette_focus = true;
			frame.open_popup("##node-palette");
		}
		if self.palette.is_some() {
			let mut create: Option<&'static str> = None;
			let mut first_match: Option<&'static str> = None;
			let confirm = std::mem::take(&mut self.palette_confirm);
			let filter_lc = self
				.palette
				.as_ref()
				.map(|p| p.filter.to_lowercase())
				.unwrap_or_default();
			frame.with_popup("##node-palette", [240.0 * scale, 20.0], font, |frame| {
				let Some(palette) = self.palette.as_mut() else {
					return;
				};
				// Real filter field — same vocabulary as the outliner filter.
				let pad_y = (3.0 * scale).round().max(1.0);
				let fr = frame.item_rect([frame.content_region_avail()[0], font_size + 2.0 * pad_y]);
				let id = frame.id("##palette_filter");
				frame.input_text_in_rect(
					id,
					fr,
					"Type to filter…",
					&mut palette.filter,
					font,
					&TextFieldStyle {
						size: font_size,
						padding: [6.0 * scale, pad_y],
						background: hex_rgba(0x1818_18FF),
						text: style.colors.text,
						hint: style.colors.text_disabled,
						selection: style.colors.text_selected_bg,
						auto_select_all: false,
					},
					self.palette_focus,
				);
				self.palette_focus = false;
				// A link-drag drop restricts the list to types carrying a
				// plug the pending wire can connect to (honoring numeric
				// coercion via `domain.can_connect`).
				let autoconnect = palette.autoconnect.as_ref();
				let mut last_cat = "";
				for ty in domain.types() {
					if let Some(from) = autoconnect
						&& !ty
							.plugs
							.iter()
							.any(|p| link_compatible(from, u64::MAX, p, domain, None))
					{
						continue;
					}
					if !filter_lc.is_empty()
						&& !ty.display.to_lowercase().contains(&filter_lc)
						&& !ty.type_name.to_lowercase().contains(&filter_lc)
					{
						continue;
					}
					if first_match.is_none() {
						first_match = Some(ty.type_name);
					}
					if ty.category != last_cat {
						last_cat = ty.category;
						frame.separator(font);
					}
					if frame.menu_item(ty.display, ty.category, false, true, font, font_size) {
						create = Some(ty.type_name);
					}
				}
			});
			if create.is_none() && confirm {
				create = first_match;
			}
			// `menu_item` already closed the popup on press — consume `create`
			// before the open check or the pick is lost with the popup.
			if let Some(type_name) = create {
				self.create_node(doc, domain, type_name);
				frame.close_current_popup();
				self.palette = None;
			} else if !frame.is_popup_open("##node-palette") {
				self.palette = None;
			}
		}
	}

	/// Instantiate `type_name` at the palette position, then auto-connect a
	/// pending link-drag pin to the first compatible plug (spec §8.3).
	fn create_node(
		&mut self,
		doc: &mut NodeDocument,
		domain: &dyn NodeDomain,
		type_name: &'static str,
	) {
		let Some(palette) = self.palette.take() else {
			return;
		};
		let Some(desc) = domain.type_desc(type_name) else {
			return;
		};
		if desc.singleton
			&& let Some(existing) = doc
				.nodes
				.iter()
				.find(|n| n.type_name == desc.type_name)
				.map(|n| n.id)
		{
			self.selection.clear();
			self.selection.insert(existing);
			return;
		}
		let pos = [
			((palette.canvas_pos[0] / GRID).round()) * GRID,
			((palette.canvas_pos[1] / GRID).round()) * GRID,
		];
		let Ok(outcome) = doc.execute(GraphCommand::AddNode {
			type_name: type_name.to_owned(),
			display_name: desc.display.to_owned(),
			pos,
			attrs: Vec::new(),
		}) else {
			return;
		};
		let GraphOutcome::Created(id) = outcome else {
			return;
		};
		self.selection.clear();
		self.selection.insert(id);
		if let Some(from) = palette.autoconnect {
			// Prefer an exact dtype match first, then the first plug admitted
			// by `domain.can_connect` (e.g. Color3 `image.out` -> Float roughness).
			let plug = desc
				.plugs
				.iter()
				.find(|p| p.dtype == from.dtype && link_compatible(&from, id, p, domain, Some(doc)))
				.or_else(|| {
					desc
						.plugs
						.iter()
						.find(|p| link_compatible(&from, id, p, domain, Some(doc)))
				});
			if let Some(plug) = plug {
				let dst = DragPin {
					node: id,
					pin: plug.name.to_owned(),
					dir: plug.dir,
					dtype: plug.dtype,
				};
				self.finish_link(from, dst, domain, doc);
			}
		}
	}
}

/// Prevent pasted/duplicated `surfacematerial` nodes from colliding with an
/// existing node's `material_id` ownership — duplicates start unbound until
/// explicitly assigned via toolbar `S`.
fn strip_duplicate_material_ids(doc: &mut NodeDocument, pasted_ids: &[u64]) {
	let pasted: HashSet<u64> = pasted_ids.iter().copied().collect();
	let owned: HashSet<i64> = doc
		.nodes
		.iter()
		.filter(|n| !pasted.contains(&n.id) && n.type_name == "surfacematerial")
		.filter_map(|n| match n.attrs.get("material_id") {
			Some(AttrValue::I(mid)) if *mid > 0 => Some(*mid),
			_ => None,
		})
		.collect();
	for &id in pasted_ids {
		if let Some(n) = doc.find_node_mut(id)
			&& n.type_name == "surfacematerial"
			&& matches!(n.attrs.get("material_id"), Some(AttrValue::I(mid)) if owned.contains(mid))
		{
			n.attrs.remove("material_id");
		}
	}
}

enum Hit {
	Expander { node: u64, pin: &'static str },
	Pin(DragPin),
	Node(u64),
	Backdrop(usize),
	Wire(GraphWire),
	Empty,
}

/// Scale RGB channels by `factor` while preserving alpha (matches `outliner.rs`).
fn mul_rgb(col: u32, factor: f32) -> u32 {
	let ch = |shift: u32| -> u32 {
		((((col >> shift) & 0xff) as f32) * factor)
			.round()
			.clamp(0.0, 255.0) as u32
	};
	ch(0) | (ch(8) << 8) | (ch(16) << 16) | (col & 0xff00_0000)
}

/// Point-to-segment distance for wire hover testing.
fn dist_seg(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
	let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
	let len_sq = dx * dx + dy * dy;
	let t = if len_sq < 1e-8 {
		0.0
	} else {
		(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len_sq).clamp(0.0, 1.0)
	};
	let (px, py) = (a[0] + t * dx - p[0], a[1] + t * dy - p[1]);
	(px * px + py * py).sqrt()
}

/// sRGB blend `a` toward `b` by `t` (packed RGBA).
fn blend(a: u32, b: u32, t: f32) -> u32 {
	let ch = |shift: u32| {
		let ca = ((a >> shift) & 0xff) as f32;
		let cb = ((b >> shift) & 0xff) as f32;
		(ca + (cb - ca) * t).round().clamp(0.0, 255.0) as u32
	};
	ch(0) | ch(8) << 8 | ch(16) << 16 | ch(24) << 24
}

/// Paste offset for Ctrl+Shift+V: shift the fragment's min corner to the
/// cursor position (donor "paste at cursor" anchoring).
fn paste_offset_to(text: &str, cursor: [f32; 2]) -> Option<[f32; 2]> {
	let body = text.strip_prefix("OAGRAPH1:")?;
	let mut min = [f32::MAX; 2];
	for line in body.lines() {
		let mut parts = line.splitn(6, ' ');
		if parts.next() != Some("N") {
			continue;
		}
		parts.next();
		parts.next();
		parts.next();
		let x: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
		let y: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
		min[0] = min[0].min(x);
		min[1] = min[1].min(y);
	}
	if min[0] == f32::MAX {
		None
	} else {
		Some([cursor[0] - min[0], cursor[1] - min[1]])
	}
}

#[cfg(test)]
#[path = "../../../../../../../test/rs/app/oa/editor/ui/widget/test_node_canvas.rs"]
mod tests;
