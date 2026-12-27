//! Editor-owned node-graph document: nodes, wires, backdrops, stickies,
//! command-based mutation with journal undo, and `OAGRAPH1:` clipboard
//! serialization. Ported from the C++ `Editor/Backend/DocumentModel` +
//! `OaEdCommandEntry` contract; see `Docs/OaEditorNode.md` in the editor
//! repository for the interaction contract this document serves.

use std::collections::HashMap;

use oa::{Error, Result};

use super::types::{AttrValue, PinRef, PlugDef, ViewMode, split_channel_pin};

/// Clipboard payload prefix, matching the C++ editor's `OAGRAPH1:` block so
/// fragments can be pasted between applications.
const CLIP_PREFIX: &str = "OAGRAPH1:";

const JOURNAL_DEPTH: usize = 64;

/// One node instance in the document.
#[derive(Clone, Debug)]
pub(crate) struct GraphNode {
	pub id: u64,
	pub type_name: String,
	pub display_name: String,
	pub pos: [f32; 2],
	pub view_mode: ViewMode,
	pub attrs: HashMap<String, AttrValue>,
	pub bypass: bool,
	pub locked: bool,
	/// Work-area visibility — hidden nodes stay in the document (they are
	/// still part of the material network: fold/emit evaluate them) but the
	/// canvas neither draws nor hit-tests them. Toolbar I/IO/O/C/R manage
	/// this flag; it is session state and is not serialized.
	pub hidden: bool,
}

/// One directed wire between two named plugs.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GraphWire {
	pub src_node: u64,
	pub src_pin: String,
	pub dst_node: u64,
	pub dst_pin: String,
}

/// A colored grouping rectangle drawn behind nodes.
#[derive(Clone, Debug)]
pub(crate) struct GraphBackdrop {
	pub label: String,
	pub color: u32,
	pub rect: [[f32; 2]; 2],
}

/// A free-floating canvas note.
#[derive(Clone, Debug)]
pub(crate) struct GraphSticky {
	pub text: String,
	pub pos: [f32; 2],
}

/// Mutating command applied to a [`NodeDocument`]. The full edit surface is
/// declared; attr/rename/bypass/lock arrive with properties-pane editing.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) enum GraphCommand {
	AddNode {
		type_name: String,
		display_name: String,
		pos: [f32; 2],
		/// Attr overrides applied at creation (material import seeds lobes).
		attrs: Vec<(String, AttrValue)>,
	},
	RemoveNodes {
		ids: Vec<u64>,
	},
	Connect {
		wire: GraphWire,
	},
	DisconnectMany {
		wires: Vec<GraphWire>,
	},
	MoveNodes {
		moves: Vec<(u64, [f32; 2])>,
	},
	SetAttr {
		node: u64,
		name: String,
		value: AttrValue,
	},
	SetViewMode {
		ids: Vec<u64>,
		mode: ViewMode,
	},
	CycleViewMode {
		ids: Vec<u64>,
	},
	SetDisplayName {
		id: u64,
		name: String,
	},
	SetBypass {
		id: u64,
		bypass: bool,
	},
	SetLocked {
		id: u64,
		locked: bool,
	},
	/// Show/hide nodes in the work area without touching the network —
	/// the display-side counterpart of [`GraphCommand::RemoveNodes`]
	/// (which actually deletes).
	SetHidden {
		ids: Vec<u64>,
		hidden: bool,
	},
	/// Show exactly `ids` in the work area and hide everything else —
	/// Maya's "graph input/output connections" focus op as one undoable
	/// step.
	ShowOnly {
		ids: Vec<u64>,
	},
}

/// Outcome of a mutating command.
#[derive(Clone, Debug)]
pub(crate) enum GraphOutcome {
	/// `AddNode` produced this node id.
	Created(u64),
	Changed,
}

#[derive(Clone)]
struct Snapshot {
	nodes: Vec<GraphNode>,
	wires: Vec<GraphWire>,
}

/// The node-graph document: the editor-side source of truth that the canvas
/// renders and the domain evaluator consumes.
#[derive(Default)]
pub(crate) struct NodeDocument {
	pub nodes: Vec<GraphNode>,
	pub wires: Vec<GraphWire>,
	pub backdrops: Vec<GraphBackdrop>,
	pub stickies: Vec<GraphSticky>,
	next_id: u64,
	undo: Vec<Snapshot>,
	redo: Vec<Snapshot>,
	/// Monotonic edit counter — consumers fold/apply on change.
	version: u64,
}

impl NodeDocument {
	pub(crate) fn new() -> Self {
		Self {
			next_id: 1,
			..Self::default()
		}
	}

	/// Edit counter; increments on every journaled mutation.
	pub(crate) fn version(&self) -> u64 {
		self.version
	}

	pub(crate) fn find_node(&self, id: u64) -> Option<&GraphNode> {
		self.nodes.iter().find(|n| n.id == id)
	}

	pub(crate) fn find_node_mut(&mut self, id: u64) -> Option<&mut GraphNode> {
		self.nodes.iter_mut().find(|n| n.id == id)
	}

	/// Resolve a plug instance for `node`+`pin` using `plugs` from the type
	/// descriptor (the document does not own descriptors).
	#[allow(dead_code)]
	pub(crate) fn pin(
		&self,
		node: u64,
		pin: &str,
		plugs: &'static [PlugDef],
	) -> Option<PinRef<'static>> {
		let def = plugs.iter().find(|p| p.name == pin)?;
		Some(PinRef {
			node,
			name: def.name,
			dir: def.dir,
			dtype: def.dtype,
		})
	}

	/// All wires touching `pin` on `node`.
	pub(crate) fn pin_linked(&self, node: u64, pin: &str) -> bool {
		self
			.wires
			.iter()
			.any(|w| (w.src_node == node && w.src_pin == pin) || (w.dst_node == node && w.dst_pin == pin))
	}

	/// Wires feeding a specific input pin (an input accepts at most one wire).
	pub(crate) fn input_wire(&self, node: u64, pin: &str) -> Option<&GraphWire> {
		self
			.wires
			.iter()
			.find(|w| w.dst_node == node && w.dst_pin == pin)
	}

	/// True when any `.r`/`.g`/`.b` sub-channel of input `pin` on `node` is wired.
	pub(crate) fn has_input_channel_wires(&self, node: u64, pin: &str) -> bool {
		self.wires.iter().any(|w| {
			w.dst_node == node && split_channel_pin(&w.dst_pin).is_some_and(|(base, _)| base == pin)
		})
	}

	/// Node ids reachable from `seeds` along wires — `upstream` walks inputs
	/// back toward sources, `downstream` walks outputs toward sinks; the
	/// seeds are included. Returned in document order so the selection set
	/// is stable (toolbar I/IO/O traversal).
	pub(crate) fn connected_nodes(
		&self,
		seeds: &[u64],
		upstream: bool,
		downstream: bool,
	) -> Vec<u64> {
		let mut seen: std::collections::HashSet<u64> = seeds.iter().copied().collect();
		let mut stack: Vec<u64> = seeds.to_vec();
		while let Some(id) = stack.pop() {
			for w in &self.wires {
				let next = if upstream && w.dst_node == id {
					Some(w.src_node)
				} else if downstream && w.src_node == id {
					Some(w.dst_node)
				} else {
					None
				};
				if let Some(next) = next
					&& seen.insert(next)
				{
					stack.push(next);
				}
			}
		}
		self
			.nodes
			.iter()
			.map(|n| n.id)
			.filter(|id| seen.contains(id))
			.collect()
	}

	fn snapshot(&self) -> Snapshot {
		Snapshot {
			nodes: self.nodes.clone(),
			wires: self.wires.clone(),
		}
	}

	fn restore(&mut self, snap: Snapshot) {
		self.nodes = snap.nodes;
		self.wires = snap.wires;
		self.next_id = self
			.nodes
			.iter()
			.map(|n| n.id)
			.max()
			.unwrap_or(0)
			.saturating_add(1);
	}

	/// Whether adding a wire `src_node -> dst_node` would form a cycle.
	pub(crate) fn would_create_cycle(&self, src_node: u64, dst_node: u64) -> bool {
		if src_node == dst_node {
			return true;
		}
		self
			.connected_nodes(&[dst_node], false, true)
			.contains(&src_node)
	}

	/// Remove `ids` (and touching wires) without pushing an undo snapshot —
	/// used when pruning subgraphs whose scene material vanished on asset swap.
	pub(crate) fn remove_nodes_unjournaled(&mut self, ids: &[u64]) {
		if ids.is_empty() {
			return;
		}
		let before_nodes = self.nodes.len();
		let before_wires = self.wires.len();
		self.nodes.retain(|n| !ids.contains(&n.id));
		self
			.wires
			.retain(|w| !ids.contains(&w.src_node) && !ids.contains(&w.dst_node));
		if self.nodes.len() != before_nodes || self.wires.len() != before_wires {
			self.version += 1;
		}
	}

	/// Apply `cmd`, recording an undo snapshot. No-op when the command does
	/// not change the document (e.g. moving to the same position).
	pub(crate) fn execute(&mut self, cmd: GraphCommand) -> Result<GraphOutcome> {
		match &cmd {
			GraphCommand::MoveNodes { moves } => {
				let mut applied = Vec::new();
				for &(id, pos) in moves {
					match self.find_node(id) {
						Some(n) if (n.pos[0] - pos[0]).abs() > 0.5 || (n.pos[1] - pos[1]).abs() > 0.5 => {
							applied.push((id, pos));
						}
						_ => {}
					}
				}
				if applied.is_empty() {
					return Ok(GraphOutcome::Changed);
				}
				let snap = self.snapshot();
				for (id, pos) in applied {
					if let Some(n) = self.find_node_mut(id) {
						n.pos = pos;
					}
				}
				return self.commit(snap, GraphOutcome::Changed);
			}
			GraphCommand::RemoveNodes { ids } => {
				if !self.nodes.iter().any(|n| ids.contains(&n.id)) {
					return Ok(GraphOutcome::Changed);
				}
			}
			GraphCommand::DisconnectMany { wires } => {
				if !self.wires.iter().any(|w| wires.contains(w)) {
					return Ok(GraphOutcome::Changed);
				}
			}
			GraphCommand::SetAttr { node, name, value } => {
				if let Some(n) = self.find_node(*node)
					&& n.attrs.get(name) == Some(value)
				{
					return Ok(GraphOutcome::Changed);
				}
			}
			GraphCommand::SetViewMode { ids, mode } => {
				if !ids
					.iter()
					.any(|&id| self.find_node(id).is_some_and(|n| n.view_mode != *mode))
				{
					return Ok(GraphOutcome::Changed);
				}
			}
			GraphCommand::CycleViewMode { ids } => {
				if !ids.iter().any(|&id| self.find_node(id).is_some()) {
					return Ok(GraphOutcome::Changed);
				}
			}
			GraphCommand::SetDisplayName { id, name } => {
				if let Some(n) = self.find_node(*id)
					&& &n.display_name == name
				{
					return Ok(GraphOutcome::Changed);
				}
			}
			GraphCommand::SetHidden { ids, hidden } => {
				if !ids
					.iter()
					.any(|&id| self.find_node(id).is_some_and(|n| n.hidden != *hidden))
				{
					return Ok(GraphOutcome::Changed);
				}
			}
			GraphCommand::ShowOnly { ids } => {
				let shown: std::collections::HashSet<u64> = ids.iter().copied().collect();
				if self
					.nodes
					.iter()
					.all(|n| n.hidden == !shown.contains(&n.id))
				{
					return Ok(GraphOutcome::Changed);
				}
			}
			_ => {}
		}
		let snap = self.snapshot();
		let outcome = self.apply(cmd)?;
		self.commit(snap, outcome)
	}

	fn commit(&mut self, snap: Snapshot, outcome: GraphOutcome) -> Result<GraphOutcome> {
		if self.undo.len() >= JOURNAL_DEPTH {
			self.undo.remove(0);
		}
		self.undo.push(snap);
		self.redo.clear();
		self.version += 1;
		Ok(outcome)
	}

	fn apply(&mut self, cmd: GraphCommand) -> Result<GraphOutcome> {
		match cmd {
			GraphCommand::AddNode {
				type_name,
				display_name,
				pos,
				attrs,
			} => {
				let id = self.next_id;
				self.next_id += 1;
				self.nodes.push(GraphNode {
					id,
					type_name,
					display_name: if display_name.is_empty() {
						format!("node{id}")
					} else {
						display_name
					},
					pos,
					view_mode: ViewMode::Simple,
					attrs: attrs.into_iter().collect(),
					bypass: false,
					locked: false,
					hidden: false,
				});
				Ok(GraphOutcome::Created(id))
			}
			GraphCommand::RemoveNodes { ids } => {
				self.nodes.retain(|n| !ids.contains(&n.id));
				self
					.wires
					.retain(|w| !ids.contains(&w.src_node) && !ids.contains(&w.dst_node));
				Ok(GraphOutcome::Changed)
			}
			GraphCommand::Connect { wire } => {
				if self.find_node(wire.src_node).is_none() || self.find_node(wire.dst_node).is_none() {
					return Err(Error::invalid_argument("connect between missing nodes"));
				}
				if self.would_create_cycle(wire.src_node, wire.dst_node) {
					return Err(Error::invalid_argument(
						"connect would introduce a cycle in the graph",
					));
				}
				// One wire per input: replace the existing connection, plus
				// keep parent `Color3` and its `.r`/`.g`/`.b` sub-channels
				// mutually exclusive (Maya compound-plug semantics).
				let dst_channel_parent = split_channel_pin(&wire.dst_pin).map(|(b, _)| b.to_owned());
				self.wires.retain(|w| {
					if w.dst_node != wire.dst_node {
						return true;
					}
					if w.dst_pin == wire.dst_pin {
						return false;
					}
					if let Some(parent) = dst_channel_parent.as_deref() {
						// Connecting a sub-channel replaces a whole-parent wire.
						w.dst_pin != parent
					} else {
						// Connecting a whole parent replaces any sub-channel wires.
						!split_channel_pin(&w.dst_pin).is_some_and(|(base, _)| base == wire.dst_pin)
					}
				});
				if !self.wires.contains(&wire) {
					self.wires.push(wire);
				}
				Ok(GraphOutcome::Changed)
			}
			GraphCommand::DisconnectMany { wires } => {
				self.wires.retain(|w| !wires.contains(w));
				Ok(GraphOutcome::Changed)
			}
			GraphCommand::MoveNodes { .. } => unreachable!("handled above"),
			GraphCommand::SetAttr { node, name, value } => {
				let n = self
					.find_node_mut(node)
					.ok_or_else(|| Error::invalid_argument("set-attr on missing node"))?;
				n.attrs.insert(name, value);
				Ok(GraphOutcome::Changed)
			}
			GraphCommand::SetViewMode { ids, mode } => {
				for id in ids {
					if let Some(n) = self.find_node_mut(id) {
						n.view_mode = mode;
					}
				}
				Ok(GraphOutcome::Changed)
			}
			GraphCommand::CycleViewMode { ids } => {
				for id in ids {
					if let Some(n) = self.find_node_mut(id) {
						n.view_mode = n.view_mode.next();
					}
				}
				Ok(GraphOutcome::Changed)
			}
			GraphCommand::SetDisplayName { id, name } => {
				let n = self
					.find_node_mut(id)
					.ok_or_else(|| Error::invalid_argument("rename on missing node"))?;
				n.display_name = name;
				Ok(GraphOutcome::Changed)
			}
			GraphCommand::SetBypass { id, bypass } => {
				let n = self
					.find_node_mut(id)
					.ok_or_else(|| Error::invalid_argument("bypass on missing node"))?;
				n.bypass = bypass;
				Ok(GraphOutcome::Changed)
			}
			GraphCommand::SetLocked { id, locked } => {
				let n = self
					.find_node_mut(id)
					.ok_or_else(|| Error::invalid_argument("lock on missing node"))?;
				n.locked = locked;
				Ok(GraphOutcome::Changed)
			}
			GraphCommand::SetHidden { ids, hidden } => {
				for id in ids {
					if let Some(n) = self.find_node_mut(id) {
						n.hidden = hidden;
					}
				}
				Ok(GraphOutcome::Changed)
			}
			GraphCommand::ShowOnly { ids } => {
				let shown: std::collections::HashSet<u64> = ids.iter().copied().collect();
				for n in &mut self.nodes {
					n.hidden = !shown.contains(&n.id);
				}
				Ok(GraphOutcome::Changed)
			}
		}
	}

	pub(crate) fn undo(&mut self) -> bool {
		match self.undo.pop() {
			Some(snap) => {
				self.redo.push(self.snapshot());
				self.restore(snap);
				self.version += 1;
				true
			}
			None => false,
		}
	}

	pub(crate) fn redo(&mut self) -> bool {
		match self.redo.pop() {
			Some(snap) => {
				self.undo.push(self.snapshot());
				self.restore(snap);
				self.version += 1;
				true
			}
			None => false,
		}
	}

	/// Serialize `ids` (with their interconnecting wires) into an
	/// `OAGRAPH1:` clipboard block.
	pub(crate) fn clipboard_copy(&self, ids: &[u64]) -> String {
		let mut out = String::from(CLIP_PREFIX);
		out.push('\n');
		let set: std::collections::HashSet<u64> = ids.iter().copied().collect();
		for n in &self.nodes {
			if !set.contains(&n.id) {
				continue;
			}
			let mode = match n.view_mode {
				ViewMode::Simple => "s",
				ViewMode::Connected => "c",
				ViewMode::Full => "f",
			};
			out.push_str(&format!(
				"N {} {} {} {} {} {}\n",
				n.id,
				n.type_name,
				n.display_name.replace(' ', "_"),
				n.pos[0],
				n.pos[1],
				mode
			));
			// Sorted key order: persisted output must not depend on HashMap
			// iteration order.
			let mut attrs: Vec<(&String, &AttrValue)> = n.attrs.iter().collect();
			attrs.sort_by(|a, b| a.0.cmp(b.0));
			for (k, v) in attrs {
				let (tag, val) = match v {
					AttrValue::F(f) => ("f", format!("{f}")),
					AttrValue::I(i) => ("i", format!("{i}")),
					AttrValue::V3(v) => ("v", format!("{} {} {}", v[0], v[1], v[2])),
					AttrValue::B(b) => ("b", format!("{}", *b as u8)),
					AttrValue::S(s) => ("s", s.clone()),
				};
				out.push_str(&format!("A {} {} {} {}\n", n.id, k, tag, val));
			}
		}
		for w in &self.wires {
			if set.contains(&w.src_node) && set.contains(&w.dst_node) {
				out.push_str(&format!(
					"W {} {} {} {}\n",
					w.src_node, w.src_pin, w.dst_node, w.dst_pin
				));
			}
		}
		out
	}

	/// Serialize the whole document — nodes, attrs, view modes and wires —
	/// into the `OAGRAPH1:` block persisted on `SurfaceMaterial.graph`.
	#[allow(dead_code)] // per-material persistence uses `clipboard_copy`.
	pub(crate) fn serialize(&self) -> String {
		let ids: Vec<u64> = self.nodes.iter().map(|n| n.id).collect();
		self.clipboard_copy(&ids)
	}

	/// Rebuild a document from a serialized `OAGRAPH1:` block. Node ids are
	/// remapped (on-disk ids are not trusted); positions and view modes are
	/// preserved. Returns an error-free empty document only for an empty
	/// block — malformed content fails like `clipboard_paste`.
	#[allow(dead_code)] // merging uses `clipboard_paste`; tests use this.
	pub(crate) fn deserialize(text: &str) -> Result<NodeDocument> {
		let mut doc = NodeDocument::new();
		doc.clipboard_paste(text, [0.0, 0.0])?;
		doc.clear_journal();
		Ok(doc)
	}

	/// Drop the undo/redo journal (after bulk construction such as import).
	pub(crate) fn clear_journal(&mut self) {
		self.undo.clear();
		self.redo.clear();
	}

	/// Paste an `OAGRAPH1:` block, remapping node ids and offsetting positions
	/// by `offset` (paste-at-cursor semantics). Returns the new node ids.
	pub(crate) fn clipboard_paste(&mut self, text: &str, offset: [f32; 2]) -> Result<Vec<u64>> {
		let body = text
			.strip_prefix(CLIP_PREFIX)
			.ok_or_else(|| Error::invalid_argument("not an OAGRAPH1 clipboard block"))?;
		let snap = self.snapshot();
		let mut remap: HashMap<u64, u64> = HashMap::new();
		let mut pending_wires: Vec<GraphWire> = Vec::new();
		for line in body.lines() {
			// Field counts differ per record: `N` has up to 8 tokens (id,
			// type, name, x, y, mode, retired plug filter), `A`/`W` need
			// the remainder bound to the last field (`A` keeps spaced
			// string values whole). Older blocks lack the filter token.
			let tag = line.split(' ').next().unwrap_or("");
			let limit = if tag == "N" { 8 } else { 5 };
			let mut parts = line.splitn(limit, ' ');
			let mut next = || parts.next().unwrap_or("");
			match next() {
				"N" => {
					let old: u64 = next().parse().unwrap_or(0);
					let ty = next();
					let name = next();
					let x: f32 = next().parse().unwrap_or(0.0);
					let y: f32 = next().parse().unwrap_or(0.0);
					let mode = match next() {
						"c" => ViewMode::Connected,
						"f" => ViewMode::Full,
						_ => ViewMode::Simple,
					};
					// Retired plug-filter token (older blocks may carry it).
					let _filter = next();
					let id = self.next_id;
					self.next_id += 1;
					remap.insert(old, id);
					self.nodes.push(GraphNode {
						id,
						type_name: ty.to_owned(),
						display_name: name.replace('_', " "),
						pos: [x + offset[0], y + offset[1]],
						view_mode: mode,
						attrs: HashMap::new(),
						bypass: false,
						locked: false,
						hidden: false,
					});
				}
				"A" => {
					let node: u64 = next().parse().unwrap_or(0);
					let key = next();
					let tag = next();
					let val = next();
					let v = match tag {
						"f" => AttrValue::F(val.parse().unwrap_or(0.0)),
						"i" => AttrValue::I(val.parse().unwrap_or(0)),
						"b" => AttrValue::B(val == "1"),
						"v" => {
							let mut p = val
								.split_whitespace()
								.map(|s| s.parse::<f64>().unwrap_or(0.0));
							AttrValue::V3([
								p.next().unwrap_or(0.0),
								p.next().unwrap_or(0.0),
								p.next().unwrap_or(0.0),
							])
						}
						_ => AttrValue::S(val.to_owned()),
					};
					if let Some(&id) = remap.get(&node)
						&& let Some(n) = self.find_node_mut(id)
					{
						n.attrs.insert(key.to_owned(), v);
					}
				}
				"W" => {
					let sn: u64 = next().parse().unwrap_or(0);
					let sp = next();
					let dn: u64 = next().parse().unwrap_or(0);
					let dp = next();
					pending_wires.push(GraphWire {
						src_node: sn,
						src_pin: sp.to_owned(),
						dst_node: dn,
						dst_pin: dp.to_owned(),
					});
				}
				_ => {}
			}
		}
		for mut w in pending_wires {
			if let (Some(&s), Some(&d)) = (remap.get(&w.src_node), remap.get(&w.dst_node)) {
				w.src_node = s;
				w.dst_node = d;
				self.wires.push(w);
			}
		}
		if remap.is_empty() {
			return Ok(Vec::new());
		}
		self.commit(snap, GraphOutcome::Changed)?;
		Ok(remap.values().copied().collect())
	}
}

#[cfg(test)]
#[path = "../../../../../../test/rs/app/oa/editor/graph/test_doc.rs"]
mod tests;
