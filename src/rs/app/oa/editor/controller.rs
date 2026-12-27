//! Scene editing state, input routing, and workspace composition.
#[cfg(test)]
#[path = "../../../../../test/rs/app/oa/editor/test_controller.rs"]
mod tests;
use super::{
	anilm::{AnilmArtifact, AnilmClient},
	stage::LevelStage,
	tool::{self, DofPickerTool, ModelToolView, ModelTransformTool, ViewportTool},
	ui::{
		pane::{
			anilm::{ImguiAnilm, StatusTone},
			namespace::ImguiNamespaceEditor,
			node_editor::ImguiNodeEditor,
			outliner::ImguiOutliner,
			properties::ImguiProperties,
			shelf::{ImguiShelf, ShelfCommand, ShelfStatus},
			stage::StagePane,
			timeline::ImguiTimeline,
			viewport::ImguiViewport,
		},
		widget::about_modal::AboutModal,
	},
};
use crate::anilm::{build_cmp_clip_for_skeleton, build_cmp_skeleton_and_clip};
use oa::{
	InputEvent, InputEventKind, Key, Result, Transform, Ui, UiDirection, Workspace, WorkspaceItem,
	WorkspaceNode,
	input::{INPUT_MOD_ALT, INPUT_MOD_CTRL, INPUT_MOD_SHIFT, InputModifiers},
	render::{
		Aabb, Camera, DepthOfFieldFocusMode, Material, MaterialId, NamespaceDeleteMode, Scene,
		SceneAsset, SceneCamera, SceneDisplayMode, SceneLight, SceneModel, SceneNode, SceneNodeId,
		ScenePostConfig, SceneProjection, create_cone, create_cylinder, create_plane, create_poly_cube,
		create_sphere, create_torus, join_namespace, namespace_is_same_or_descendant, pick_node,
		split_namespace,
	},
	ui::{PixelRect, UiIcon, imgui},
	viewer::viewport_mode::{
		DetachedPanelRequest, ModelView, ModelWorkspace, SCREEN_PERCENTAGE_MAX, SCREEN_PERCENTAGE_MIN,
		SkeletonDisplayOptions, StudioLighting, VIEWPORT_BLOOM_STRENGTH, ViewportHighlights,
		WorkspaceMenuActions, pick_skeleton_joint, scene_node_info,
	},
	vlm::{Mat4, RotationOrder, Vec3},
};
use std::{
	cell::{RefCell, RefMut},
	collections::{HashMap, HashSet},
	rc::Rc,
	time::Instant,
};

const PANEL_SHELF: &str = "model-shelf";
const PANEL_VIEWPORT: &str = "model-viewport";
const PANEL_TIMELINE: &str = "model-timeline";
const PANEL_OUTLINER: &str = "model-outliner";
const PANEL_STAGE: &str = "model-stage";
const PANEL_NAMESPACES: &str = "model-namespaces";
const PANEL_PROPERTIES: &str = "model-properties";
const PANEL_ANILM: &str = "model-anilm";
const PANEL_NODE_EDITOR: &str = "model-node-editor";
const PANEL_ABOUT: &str = "editor-about";
/// Locator for a journaled edit — where the snapshot applies.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum JournalKind {
	Material(MaterialId),
	Transform(SceneNodeId),
	Visible(SceneNodeId),
	MultiTransform,
	MultiVisible,
	MultiMaterial,
	Hierarchy(SceneNodeId),
	Rename(SceneNodeId),
	CameraOptics,
	Post,
	Studio,
	SceneAnimation,
}

/// Value snapshot for one side of a journaled edit.
#[derive(Clone)]
pub(super) enum JournalValue {
	Material(Box<Material>),
	Transform(Box<Transform>),
	Bool(bool),
	MultiTransform(Vec<(SceneNodeId, Transform)>),
	MultiVisible(Vec<(SceneNodeId, bool)>),
	MultiMaterial(Vec<(MaterialId, Material)>),
	Hierarchy(SceneNodeId, usize),
	Text(String),
	CameraOptics([f32; 5]),
	Post(ScenePostConfig),
	Studio(Box<StudioLighting>),
	SceneAnimation(Box<(oa::render::SceneUndoSnapshot, Option<usize>)>),
}

struct JournalEntry {
	/// Human label of the edit — kept for journal inspection/status.
	#[allow(dead_code)]
	label: String,
	kind: JournalKind,
	undo: JournalValue,
	redo: JournalValue,
}

/// Bounded multi-level undo journal — Ctrl+Z / Ctrl+Shift+Z per model.
#[derive(Default)]
struct EditJournal {
	undo: Vec<JournalEntry>,
	redo: Vec<JournalEntry>,
	/// Label of the mergeable top entry while its gesture is held —
	/// a held scrub replaces the top's `redo` instead of pushing.
	merge: Option<String>,
}

/// Journal capacity — oldest entries drop past this depth.
const JOURNAL_DEPTH: usize = 128;

impl EditJournal {
	/// Push one reversible edit.  `merging` (the pointer is held)
	/// coalesces repeat edits under the same label into the top entry.
	fn record(
		&mut self,
		label: &str,
		merging: bool,
		kind: JournalKind,
		undo: JournalValue,
		redo: JournalValue,
	) {
		if merging
			&& self.merge.as_deref() == Some(label)
			&& let Some(top) = self.undo.last_mut()
			&& top.kind == kind
		{
			top.redo = redo;
			return;
		}
		self.merge = merging.then(|| label.to_owned());
		if self.undo.len() >= JOURNAL_DEPTH {
			self.undo.remove(0);
		}
		self.undo.push(JournalEntry {
			label: label.to_owned(),
			kind,
			undo,
			redo,
		});
		self.redo.clear();
	}

	/// End the merge boundary — call each frame while the pointer is up.
	fn end_merge(&mut self) {
		self.merge = None;
	}

	/// Pop the top undo entry, or `None` when the journal is empty.
	fn pop_undo(&mut self) -> Option<JournalEntry> {
		self.undo.pop()
	}

	/// Push an entry onto the redo stack.
	fn push_redo(&mut self, entry: JournalEntry) {
		self.redo.push(entry);
	}

	/// Pop the top redo entry.
	fn pop_redo(&mut self) -> Option<JournalEntry> {
		self.redo.pop()
	}

	/// Re-push an entry onto the undo stack (used after a redo applies).
	fn push_undo(&mut self, entry: JournalEntry) {
		self.undo.push(entry);
	}

	fn can_undo(&self) -> bool {
		!self.undo.is_empty()
	}

	fn can_redo(&self) -> bool {
		!self.redo.is_empty()
	}
}

/// Modifier-driven selection combination rule:
/// - Plain click/box: `Replace`
/// - `Ctrl + Shift`: `Add`
/// - `Ctrl`: `Remove`
/// - `Shift`: `Toggle`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SelectionOp {
	Replace,
	Add,
	Remove,
	Toggle,
}

impl SelectionOp {
	pub(super) const fn from_modifiers(ctrl: bool, shift: bool) -> Self {
		match (ctrl, shift) {
			(true, true) => Self::Add,
			(true, false) => Self::Remove,
			(false, true) => Self::Toggle,
			(false, false) => Self::Replace,
		}
	}

	pub(super) const fn from_bits(modifiers: InputModifiers) -> Self {
		Self::from_modifiers(
			modifiers & INPUT_MOD_CTRL != 0,
			modifiers & INPUT_MOD_SHIFT != 0,
		)
	}
}

#[derive(Clone, Copy, Debug)]
pub(super) struct MarqueeDrag {
	pub(super) start: [f32; 2],
	pub(super) current: [f32; 2],
	pub(super) modifiers: InputModifiers,
	pub(super) dragged: bool,
}

impl MarqueeDrag {
	pub(super) fn rect(self) -> Option<imgui::Rect> {
		if !self.dragged {
			return None;
		}
		Some(imgui::Rect::new(
			[
				self.start[0].min(self.current[0]),
				self.start[1].min(self.current[1]),
			],
			[
				self.start[0].max(self.current[0]),
				self.start[1].max(self.current[1]),
			],
		))
	}
}

/// A viewport-level outliner entry — persp camera, environment, or renderer
/// settings. These co-select with scene nodes so one sweep can cover both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ViewportEntry {
	Camera,
	Studio,
	Renderer,
}

/// Which outliner entries are selected: viewport rows (in sweep order, last
/// is primary) and scene node indices (in selection order, last is the
/// primary/active node). Both lists may be non-empty after a sweep spanning
/// the two row kinds.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct ModelSelection {
	pub viewport: Vec<ViewportEntry>,
	pub nodes: Vec<usize>,
}

impl ModelSelection {
	pub(super) fn viewport_only(entry: ViewportEntry) -> Self {
		Self {
			viewport: vec![entry],
			nodes: Vec::new(),
		}
	}

	pub(super) fn node_list(nodes: Vec<usize>) -> Self {
		Self {
			viewport: Vec::new(),
			nodes,
		}
	}

	pub(super) fn is_empty(&self) -> bool {
		self.viewport.is_empty() && self.nodes.is_empty()
	}

	pub(super) fn nodes(&self) -> &[usize] {
		&self.nodes
	}

	pub(super) fn node(&self) -> Option<usize> {
		self.nodes.last().copied()
	}

	pub(super) fn contains_node(&self, index: usize) -> bool {
		self.nodes.contains(&index)
	}

	pub(super) fn includes(&self, entry: ViewportEntry) -> bool {
		self.viewport.contains(&entry)
	}

	/// Apply a covered span — viewport entries plus node indices — under one
	/// selection op. The last element of each list is its primary entry.
	pub(super) fn apply(&mut self, viewport: &[ViewportEntry], nodes: &[usize], op: SelectionOp) {
		let mut unique_vp = Vec::with_capacity(viewport.len());
		for &entry in viewport {
			if !unique_vp.contains(&entry) {
				unique_vp.push(entry);
			}
		}
		let mut unique_nodes = Vec::with_capacity(nodes.len());
		for &hit in nodes {
			if !unique_nodes.contains(&hit) {
				unique_nodes.push(hit);
			}
		}
		match op {
			SelectionOp::Replace => {
				self.viewport = unique_vp;
				self.nodes = unique_nodes;
			}
			SelectionOp::Add => {
				for entry in unique_vp {
					if !self.viewport.contains(&entry) {
						self.viewport.push(entry);
					}
				}
				for hit in unique_nodes {
					if !self.nodes.contains(&hit) {
						self.nodes.push(hit);
					}
				}
			}
			SelectionOp::Remove => {
				self.viewport.retain(|entry| !unique_vp.contains(entry));
				self.nodes.retain(|idx| !unique_nodes.contains(idx));
			}
			SelectionOp::Toggle => {
				for entry in unique_vp {
					if let Some(pos) = self.viewport.iter().position(|&e| e == entry) {
						self.viewport.remove(pos);
					} else {
						self.viewport.push(entry);
					}
				}
				for hit in unique_nodes {
					if let Some(pos) = self.nodes.iter().position(|&idx| idx == hit) {
						self.nodes.remove(pos);
					} else {
						self.nodes.push(hit);
					}
				}
			}
		}
	}

	pub(super) fn apply_nodes(&mut self, hits: &[usize], op: SelectionOp) {
		self.apply(&[], hits, op);
	}
}

pub(super) const VIEWPORT_ROWS: [(ViewportEntry, &str, &str, UiIcon); 3] = [
	(ViewportEntry::Camera, "persp", "camera", UiIcon::Camera),
	(ViewportEntry::Studio, "env", "light", UiIcon::Light),
	(
		ViewportEntry::Renderer,
		"renderer",
		"renderer",
		UiIcon::Settings,
	),
];

pub(super) struct NodeRow {
	pub(super) parent: Option<usize>,
	pub(super) depth: i32,
	pub(super) bounds: Option<Aabb>,
	pub(super) has_children: bool,
	pub(super) expanded: bool,
}

/// Maximum summed pointer distance for a press-release pair to count as a
/// selection click rather than the start of a camera drag.
const CLICK_DRAG_MAX: f32 = 4.0;

/// State shared between the model panes.
pub(super) struct EditorState {
	pub(super) view: ModelView,
	pub(super) rows: Vec<NodeRow>,
	pub(super) selected: ModelSelection,
	/// Node currently under the pointer for viewport pre-highlight.
	pub(super) hovered_node: Option<usize>,
	/// Nodes currently intersecting an active marquee rectangle drag.
	pub(super) marquee_hovered: Vec<usize>,
	/// Active marquee rectangle drag state, when dragging a selection box.
	pub(super) marquee: Option<MarqueeDrag>,
	/// Active viewport tool: Navigate (N), Select (Q), Translate (W), Rotate (E), or Scale (R).
	pub(super) active_tool: ViewportTool,
	pub(super) dof_picker: DofPickerTool,
	/// Interactive 3D Transform Gizmo state for `Translate` / `Rotate` / `Scale`.
	transform_tool: Option<Box<dyn ModelTransformTool>>,
	/// Timestamp of the last throttled viewport hover ray-cast.
	last_hover_pick: Option<Instant>,
	imgui: ImguiViewport,
	imgui_outliner: Rc<RefCell<ImguiOutliner>>,
	imgui_stage: Rc<RefCell<StagePane>>,
	pub(super) level_stage: Option<LevelStage>,
	stage_history_request: Option<bool>,
	imgui_namespaces: Rc<RefCell<ImguiNamespaceEditor>>,
	imgui_properties: Rc<RefCell<ImguiProperties>>,
	imgui_anilm: Rc<RefCell<ImguiAnilm>>,
	pub(super) imgui_node_editor: Rc<RefCell<ImguiNodeEditor>>,
	imgui_timeline: Rc<RefCell<ImguiTimeline>>,
	imgui_shelf: Rc<RefCell<ImguiShelf>>,
	pending_menu_actions: WorkspaceMenuActions,
	pending_focus_panel: Option<&'static str>,
	pub(super) anilm_client: AnilmClient,
	last_anilm_skeleton: Option<usize>,
	pub(super) environment_path: String,
	pub(super) environment_error: Option<String>,
	/// Whether Isolate Selection (`IS`) is active for the currently selected node(s).
	pub(super) isolate_selection: bool,
	/// Show upper-left FPS/frame-time badge in the viewport (`Ctrl+F`).
	pub(super) show_fps: bool,
	/// Whether pointer drags may start (viewer chrome owns the event otherwise).
	permit_start: bool,
	/// Multi-level undo journal for property and hierarchy edits.
	journal: EditJournal,
	/// Editor-local node clipboard (`Ctrl+C` / `Ctrl+V`): a subtree forest
	/// produced by `SceneModel::copy_nodes`.
	clipboard_nodes: Vec<SceneNode>,
}

pub(super) struct EditorWorkspace {
	shared: Rc<RefCell<EditorState>>,
	workspace: Workspace,
	about_window: AboutModal,
	open_about_requested: bool,
	detached: HashSet<String>,
	close_detached: Vec<String>,
}
impl EditorWorkspace {
	pub(super) fn new(mut view: ModelView, layout: WorkspaceNode) -> Self {
		view.set_display_mode(SceneDisplayMode::Textured);
		view.studio.shadows = true;
		view.set_msaa_enabled(false);
		view.post = ScenePostConfig {
			enabled: true,
			tone_mapping: true,
			ambient_occlusion: true,
			world_gi: false,
			indirect_lighting: false,
			ssr: false,
			depth_of_field: false,
			bloom: VIEWPORT_BLOOM_STRENGTH,
			sun_flare: true,
			..view.post
		};
		let rows = scene_rows(view.asset.scene());
		initialize_object_center_pivots(&mut view.asset, &rows);
		let shared = Rc::new(RefCell::new(EditorState {
			active_tool: ViewportTool::Navigate,
			dof_picker: DofPickerTool::default(),
			imgui: viewport_controls(&view),
			view,
			rows,
			selected: ModelSelection::default(),
			hovered_node: None,
			marquee_hovered: Vec::new(),
			marquee: None,
			transform_tool: Some(tool::transform_gizmo()),
			last_hover_pick: None,
			imgui_outliner: Rc::new(RefCell::new(ImguiOutliner::new())),
			imgui_stage: Rc::new(RefCell::new(StagePane::new())),
			level_stage: None,
			stage_history_request: None,
			imgui_namespaces: Rc::new(RefCell::new(ImguiNamespaceEditor::new())),
			imgui_properties: Rc::new(RefCell::new(ImguiProperties::new())),
			imgui_anilm: Rc::new(RefCell::new(ImguiAnilm::new())),
			imgui_node_editor: Rc::new(RefCell::new(ImguiNodeEditor::new())),
			imgui_timeline: Rc::new(RefCell::new(ImguiTimeline::new())),
			imgui_shelf: Rc::new(RefCell::new(ImguiShelf::new())),
			pending_menu_actions: WorkspaceMenuActions::default(),
			pending_focus_panel: None,
			anilm_client: AnilmClient::new(),
			last_anilm_skeleton: None,
			environment_path: String::new(),
			environment_error: None,
			isolate_selection: false,
			show_fps: false,
			permit_start: true,
			journal: EditJournal::default(),
			clipboard_nodes: Vec::new(),
		}));
		let rect = shared.borrow().view.viewport_rect;
		let mut workspace = Workspace::new(layout);
		workspace.set_detachable(true);
		workspace.add_item(Box::new(ShelfItem {
			shared: shared.clone(),
		}));
		workspace.add_item(Box::new(ViewportItem {
			shared: shared.clone(),
			rect,
		}));
		workspace.add_item(Box::new(TimelineItem {
			shared: shared.clone(),
		}));
		workspace.add_item(Box::new(OutlinerItem {
			shared: shared.clone(),
		}));
		workspace.add_item(Box::new(StageItem {
			shared: shared.clone(),
		}));
		workspace.add_item(Box::new(NamespaceItem {
			shared: shared.clone(),
		}));
		workspace.add_item(Box::new(PropertiesItem {
			shared: shared.clone(),
		}));
		workspace.add_item(Box::new(AnilmItem {
			shared: shared.clone(),
		}));
		workspace.add_item(Box::new(NodeEditorItem {
			shared: shared.clone(),
		}));
		workspace.focus(PANEL_VIEWPORT);
		Self {
			shared,
			workspace,
			about_window: AboutModal::new(),
			open_about_requested: false,
			detached: HashSet::new(),
			close_detached: Vec::new(),
		}
	}

	fn panel_is_open(&self, id: &str) -> bool {
		self.workspace.contains_tab(id) || self.detached.contains(id)
	}

	fn toggle_panel(&mut self, id: &str) {
		if self.detached.remove(id) {
			self.close_detached.push(id.to_owned());
			if id == PANEL_VIEWPORT {
				self.cancel_viewport_interaction();
			}
		} else if self.workspace.remove_tab(id) {
			if id == PANEL_VIEWPORT {
				self.cancel_viewport_interaction();
			}
		} else {
			self.dock_panel_smart(id);
		}
	}

	fn dock_panel_smart(&mut self, id: &str) {
		self.detached.remove(id);
		if self.workspace.contains_tab(id) {
			self.workspace.focus(id);
			return;
		}
		if self.workspace.is_empty() {
			*self.workspace.root_mut() = WorkspaceNode::tabs(&[id]);
			self.workspace.focus(id);
			return;
		}
		let inserted = match id {
			PANEL_OUTLINER | PANEL_STAGE | PANEL_NAMESPACES => {
				split_tab_node(
					self.workspace.root_mut(),
					PANEL_PROPERTIES,
					UiDirection::Column,
					0.48,
					id,
					true,
				) || split_tab_node(
					self.workspace.root_mut(),
					PANEL_VIEWPORT,
					UiDirection::Row,
					0.76,
					id,
					false,
				)
			}
			PANEL_PROPERTIES | PANEL_ANILM | PANEL_NODE_EDITOR => {
				split_tab_node(
					self.workspace.root_mut(),
					PANEL_OUTLINER,
					UiDirection::Column,
					0.48,
					id,
					false,
				) || split_tab_node(
					self.workspace.root_mut(),
					PANEL_VIEWPORT,
					UiDirection::Row,
					0.76,
					id,
					false,
				)
			}
			PANEL_SHELF => {
				let existing = std::mem::replace(self.workspace.root_mut(), WorkspaceNode::tabs(&[]));
				*self.workspace.root_mut() =
					WorkspaceNode::split_min_first(UiDirection::Column, WorkspaceNode::tabs(&[id]), existing);
				true
			}
			PANEL_TIMELINE => split_tab_node(
				self.workspace.root_mut(),
				PANEL_VIEWPORT,
				UiDirection::Column,
				-1.0,
				id,
				false,
			),
			_ => false,
		};
		if !inserted {
			let existing = std::mem::replace(self.workspace.root_mut(), WorkspaceNode::tabs(&[]));
			*self.workspace.root_mut() = if id == PANEL_VIEWPORT {
				WorkspaceNode::split(UiDirection::Row, 0.76, WorkspaceNode::tabs(&[id]), existing)
			} else {
				WorkspaceNode::split(UiDirection::Row, 0.76, existing, WorkspaceNode::tabs(&[id]))
			};
		}
		self.workspace.focus(id);
	}

	fn dock_all_panels(&mut self) {
		let ids: Vec<String> = self
			.detached
			.iter()
			.filter(|id| id.as_str() != PANEL_ABOUT)
			.cloned()
			.collect();
		for id in ids {
			self.detached.remove(&id);
			self.close_detached.push(id.clone());
			self.dock_panel_smart(&id);
		}
	}

	fn reset_layout(&mut self) {
		let ids: Vec<String> = self
			.detached
			.iter()
			.filter(|id| id.as_str() != PANEL_ABOUT)
			.cloned()
			.collect();
		for id in ids {
			self.detached.remove(&id);
			self.close_detached.push(id);
		}
		*self.workspace.root_mut() = crate::editor::default_layout();
		self.workspace.focus(PANEL_VIEWPORT);
	}

	fn cancel_viewport_interaction(&mut self) {
		let mut shared = self.shared.borrow_mut();
		shared.dof_picker.cancel();
		shared.imgui.cancel();
		shared.cancel_tool();
		shared.view.orbit.cancel_pointer();
		shared.marquee = None;
	}
}
fn viewport_controls(view: &ModelView) -> ImguiViewport {
	ImguiViewport::new(
		view.supported_msaa.iter().any(|&count| count > 1),
		Some(super::ui::widget::navigation_cube()),
	)
}

impl ModelWorkspace for EditorWorkspace {
	fn view(&self) -> RefMut<'_, ModelView> {
		RefMut::map(self.shared.borrow_mut(), |shared| &mut shared.view)
	}
	fn highlights(&self) -> ViewportHighlights {
		let shared = self.shared.borrow();
		let selected = shared.selected.nodes();
		let hovered = if shared.marquee.is_some_and(|m| m.dragged) {
			shared.marquee_hovered.clone()
		} else {
			shared.hovered_node.into_iter().collect()
		};
		ViewportHighlights {
			selected: selected.to_vec(),
			primary: shared.selected.node(),
			hovered,
			isolated: if shared.isolate_selection {
				selected.to_vec()
			} else {
				Vec::new()
			},
		}
	}
	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		{
			let mut shared = self.shared.borrow_mut();
			if let Some(redo) = shared.stage_history_request.take() {
				let stage = shared.imgui_stage.clone();
				stage.borrow_mut().history(&mut shared, ui.runtime(), redo);
			}
		}
		if self.shared.borrow().level_stage.is_none() {
			self.shared.borrow_mut().poll_anilm();
		}
		let result = self.workspace.render(ui, rect);
		if self.workspace.item_rect(PANEL_VIEWPORT).is_none() && !self.detached.contains(PANEL_VIEWPORT)
		{
			self.cancel_viewport_interaction();
		}
		let shared = self.shared.borrow();
		if self.workspace.item_rect(PANEL_OUTLINER).is_none() && !self.detached.contains(PANEL_OUTLINER)
		{
			shared.imgui_outliner.borrow_mut().blur();
		}
		if self.workspace.item_rect(PANEL_STAGE).is_none() && !self.detached.contains(PANEL_STAGE) {
			shared.imgui_stage.borrow_mut().blur();
		}
		if self.workspace.item_rect(PANEL_NAMESPACES).is_none()
			&& !self.detached.contains(PANEL_NAMESPACES)
		{
			shared.imgui_namespaces.borrow_mut().blur();
		}
		if self.workspace.item_rect(PANEL_PROPERTIES).is_none()
			&& !self.detached.contains(PANEL_PROPERTIES)
		{
			shared.imgui_properties.borrow_mut().blur();
		}
		if self.workspace.item_rect(PANEL_ANILM).is_none() && !self.detached.contains(PANEL_ANILM) {
			shared.imgui_anilm.borrow_mut().blur();
		}
		if self.workspace.item_rect(PANEL_NODE_EDITOR).is_none()
			&& !self.detached.contains(PANEL_NODE_EDITOR)
		{
			shared.imgui_node_editor.borrow_mut().blur();
		}
		if self.workspace.item_rect(PANEL_TIMELINE).is_none() && !self.detached.contains(PANEL_TIMELINE)
		{
			shared.imgui_timeline.borrow_mut().blur();
		}
		if self.workspace.item_rect(PANEL_SHELF).is_none() && !self.detached.contains(PANEL_SHELF) {
			shared.imgui_shelf.borrow_mut().blur();
		}
		result
	}
	fn reopened(&mut self) {
		self.shared.borrow_mut().reopened();
	}
	fn handle_event(&mut self, event: &InputEvent, permit_start: bool) -> Result<bool> {
		let workspace_laid_out = [
			PANEL_SHELF,
			PANEL_VIEWPORT,
			PANEL_TIMELINE,
			PANEL_PROPERTIES,
			PANEL_ANILM,
			PANEL_NODE_EDITOR,
			PANEL_OUTLINER,
			PANEL_STAGE,
			PANEL_NAMESPACES,
		]
		.iter()
		.any(|id| self.workspace.item_rect(id).is_some());
		let docked_visible = |id: &str| {
			!self.detached.contains(id) && (!workspace_laid_out || self.workspace.item_rect(id).is_some())
		};
		let shelf_docked = docked_visible(PANEL_SHELF);
		let viewport_docked = docked_visible(PANEL_VIEWPORT);
		let timeline_docked = docked_visible(PANEL_TIMELINE);
		let props_docked = docked_visible(PANEL_PROPERTIES);
		let anilm_docked = docked_visible(PANEL_ANILM);
		let node_editor_docked = docked_visible(PANEL_NODE_EDITOR);
		let outliner_docked = docked_visible(PANEL_OUTLINER);
		let stage_docked = docked_visible(PANEL_STAGE);
		let namespaces_docked = docked_visible(PANEL_NAMESPACES);
		let ws_popup_open = self.workspace.has_open_popup();
		let effective_permit = permit_start && !ws_popup_open;
		let owned_before;
		{
			let mut shared = self.shared.borrow_mut();
			let outliner_popup = outliner_docked && shared.imgui_outliner.borrow().has_open_popup();
			let timeline_popup = timeline_docked && shared.imgui_timeline.borrow().has_open_popup();
			let shelf_popup = shelf_docked && shared.imgui_shelf.borrow().has_open_popup();
			let node_editor_popup =
				node_editor_docked && shared.imgui_node_editor.borrow().has_open_popup();
			let panel_permit = effective_permit
				&& !outliner_popup
				&& !timeline_popup
				&& !shelf_popup
				&& !node_editor_popup;
			shared.permit_start = panel_permit;
			let camera_idle = !shared.view.orbit.is_dragging() && !shared.tool_is_dragging();
			owned_before = (viewport_docked && shared.imgui.owns_press())
				|| (shelf_docked && shared.imgui_shelf.borrow().owns_press())
				|| (timeline_docked && shared.imgui_timeline.borrow().owns_press())
				|| (outliner_docked && shared.imgui_outliner.borrow().owns_press())
				|| (stage_docked && shared.imgui_stage.borrow().owns_press())
				|| (namespaces_docked && shared.imgui_namespaces.borrow().owns_press())
				|| (props_docked && shared.imgui_properties.borrow().owns_press())
				|| (anilm_docked && shared.imgui_anilm.borrow().owns_press())
				|| (node_editor_docked && shared.imgui_node_editor.borrow().owns_press());
			if viewport_docked {
				shared
					.imgui
					.update_pointer(event, camera_idle && panel_permit);
				let nav_actions = shared.imgui.drain_camera_actions();
				if !nav_actions.is_empty() {
					let vh = shared.view.viewport_rect.h.max(1) as f32;
					for action in nav_actions {
						shared.view.orbit.apply_camera_action(action, vh);
					}
					shared.view.dirty = true;
				}
			}
			let imgui_owns = viewport_docked && shared.imgui.owns_press();
			if stage_docked {
				shared
					.imgui_stage
					.borrow_mut()
					.pointer(event, camera_idle && panel_permit && !imgui_owns);
			}
			if outliner_docked {
				let mut outliner = shared.imgui_outliner.borrow_mut();
				outliner.track_hover(event);
				outliner.pointer(event, camera_idle && effective_permit && !imgui_owns);
			}
			if namespaces_docked {
				shared
					.imgui_namespaces
					.borrow_mut()
					.pointer(event, camera_idle && panel_permit && !imgui_owns);
			}
			if props_docked {
				shared
					.imgui_properties
					.borrow_mut()
					.pointer(event, camera_idle && panel_permit && !imgui_owns);
			}
			if anilm_docked {
				shared
					.imgui_anilm
					.borrow_mut()
					.pointer(event, camera_idle && panel_permit && !imgui_owns);
			}
			if timeline_docked {
				shared
					.imgui_timeline
					.borrow_mut()
					.pointer(event, camera_idle && effective_permit && !imgui_owns);
			}
			if node_editor_docked {
				shared
					.imgui_node_editor
					.borrow_mut()
					.pointer(event, camera_idle && effective_permit && !imgui_owns);
			}
			if shelf_docked {
				shared
					.imgui_shelf
					.borrow_mut()
					.handle_pointer(event, camera_idle && effective_permit && !imgui_owns);
			}
			if event.kind == InputEventKind::WindowBlur {
				if viewport_docked {
					shared.dof_picker.cancel();
					shared.view.orbit.cancel_pointer();
					shared.marquee = None;
					shared.cancel_tool();
					if !shared.marquee_hovered.is_empty() || shared.hovered_node.take().is_some() {
						shared.marquee_hovered.clear();
						shared.view.dirty = true;
					}
				}
				if outliner_docked {
					shared.imgui_outliner.borrow_mut().blur();
				}
				if namespaces_docked {
					shared.imgui_namespaces.borrow_mut().blur();
				}
				if props_docked {
					shared.imgui_properties.borrow_mut().blur();
				}
				if anilm_docked {
					shared.imgui_anilm.borrow_mut().blur();
				}
				if timeline_docked {
					shared.imgui_timeline.borrow_mut().blur();
				}
				if shelf_docked {
					shared.imgui_shelf.borrow_mut().blur();
				}
			}
			if !ws_popup_open {
				shared.handle_shortcuts(event)?;
			}
		}
		self.workspace.route_event(event)?;
		let shared = self.shared.borrow();
		let filter_owns = outliner_docked && shared.imgui_outliner.borrow().owns_press();
		if outliner_docked
			&& event.kind == InputEventKind::MouseDown
			&& event.button == 1
			&& !filter_owns
		{
			shared.imgui_outliner.borrow_mut().finish_edit();
		}
		let ns_owns = namespaces_docked && shared.imgui_namespaces.borrow().owns_press();
		let props_owns = props_docked && shared.imgui_properties.borrow().owns_press();
		let anilm_owns = anilm_docked && shared.imgui_anilm.borrow().owns_press();
		if namespaces_docked && event.kind == InputEventKind::MouseDown && event.button == 1 && !ns_owns
		{
			shared.imgui_namespaces.borrow_mut().blur();
		}
		if props_docked && event.kind == InputEventKind::MouseDown && event.button == 1 && !props_owns {
			shared.imgui_properties.borrow_mut().blur();
		}
		if anilm_docked && event.kind == InputEventKind::MouseDown && event.button == 1 && !anilm_owns {
			shared.imgui_anilm.borrow_mut().blur();
		}
		let timeline_owns = timeline_docked && shared.imgui_timeline.borrow().owns_press();
		let node_editor_owns = node_editor_docked && shared.imgui_node_editor.borrow().owns_press();
		let shelf_owns = shelf_docked && shared.imgui_shelf.borrow().owns_press();
		let button_event = matches!(
			event.kind,
			InputEventKind::MouseDown | InputEventKind::MouseScroll
		) || (event.kind == InputEventKind::MouseUp
			&& matches!(event.button, 1 | 3));
		Ok(
			button_event
				&& (owned_before
					|| filter_owns
					|| ns_owns
					|| props_owns
					|| anilm_owns
					|| timeline_owns
					|| node_editor_owns
					|| shelf_owns
					|| (stage_docked && shared.imgui_stage.borrow().owns_press())
					|| (viewport_docked && shared.imgui.owns_press())
					|| ws_popup_open),
		)
	}

	fn route_input(
		&mut self,
		event: &InputEvent,
		text_active: bool,
		clipboard: &mut dyn FnMut() -> Option<String>,
	) -> bool {
		if self.workspace.route_popup_keyboard(event) {
			return true;
		}
		self
			.shared
			.borrow_mut()
			.route_input(event, text_active, clipboard)
	}

	fn take_clipboard_write(&mut self) -> Option<String> {
		let mut shared = self.shared.borrow_mut();
		shared
			.imgui
			.take_clipboard_write()
			.or_else(|| shared.imgui_outliner.borrow_mut().take_clipboard_write())
			.or_else(|| shared.imgui_stage.borrow_mut().take_clipboard_write())
			.or_else(|| shared.imgui_namespaces.borrow_mut().take_clipboard_write())
			.or_else(|| shared.imgui_properties.borrow_mut().take_clipboard_write())
			.or_else(|| shared.imgui_anilm.borrow_mut().take_clipboard_write())
			.or_else(|| shared.imgui_timeline.borrow_mut().take_clipboard_write())
			.or_else(|| shared.imgui_node_editor.borrow_mut().take_clipboard_write())
	}

	fn take_clipboard_read(&mut self) -> bool {
		self
			.shared
			.borrow()
			.imgui_properties
			.borrow_mut()
			.take_clipboard_read()
	}

	fn provide_clipboard(&mut self, text: String) {
		self
			.shared
			.borrow()
			.imgui_properties
			.borrow_mut()
			.provide_clipboard(text);
	}

	fn cancel_pointer(&mut self) {
		self.workspace.cancel_chrome();
		let mut shared = self.shared.borrow_mut();
		shared.imgui.cancel();
		shared.cancel_tool();
		shared.imgui_outliner.borrow_mut().blur();
		shared.imgui_stage.borrow_mut().blur();
		shared.imgui_namespaces.borrow_mut().blur();
		shared.imgui_properties.borrow_mut().blur();
		shared.imgui_anilm.borrow_mut().blur();
		shared.imgui_timeline.borrow_mut().blur();
		shared.imgui_node_editor.borrow_mut().blur();
		shared.imgui_shelf.borrow_mut().blur();
	}

	fn draw_menu(
		&mut self,
		frame: &mut imgui::Frame<'_>,
		font: &imgui::Font,
		font_size: f32,
	) -> Option<WorkspaceMenuActions> {
		let mut actions = WorkspaceMenuActions::default();
		let (can_undo, can_redo, can_delete, can_export_all, can_paste) = {
			let shared = self.shared.borrow();
			let history_can = |redo| {
				shared.level_stage.as_ref().map_or_else(
					|| {
						if redo {
							shared.journal.can_redo()
						} else {
							shared.journal.can_undo()
						}
					},
					|stage| stage.history_target(redo).is_some(),
				)
			};
			(
				history_can(false),
				history_can(true),
				!shared.selected.nodes().is_empty(),
				!shared.view.asset.scene().nodes.is_empty()
					|| shared.view.asset.animation().has_skeletons(),
				!shared.clipboard_nodes.is_empty(),
			)
		};
		let mut do_undo = false;
		let mut do_redo = false;
		let mut do_group = false;
		let mut do_delete = false;
		let mut do_copy = false;
		let mut do_paste = false;
		let mut do_duplicate = false;
		let mut toggle_id: Option<&'static str> = None;
		let mut do_dock_all = false;
		let mut do_reset_layout = false;
		let mut open_about = false;

		let outliner_open = self.panel_is_open(PANEL_OUTLINER);
		let stage_open = self.panel_is_open(PANEL_STAGE);
		let (level_active, can_save) = self
			.shared
			.borrow()
			.level_stage
			.as_ref()
			.map_or((false, true), |stage| (true, stage.is_writable()));
		let namespaces_open = self.panel_is_open(PANEL_NAMESPACES);
		let props_open = self.panel_is_open(PANEL_PROPERTIES);
		let anilm_open = self.panel_is_open(PANEL_ANILM);
		let node_editor_open = self.panel_is_open(PANEL_NODE_EDITOR);
		let vp_open = self.panel_is_open(PANEL_VIEWPORT);
		let timeline_open = self.panel_is_open(PANEL_TIMELINE);
		let shelf_open = self.panel_is_open(PANEL_SHELF);
		let any_detached = self.detached.iter().any(|id| id != PANEL_ABOUT);

		frame.with_menu("File", font, font_size, |frame| {
			if frame.menu_item("New", "Ctrl+N", false, true, font, font_size) {
				actions.new_scene = true;
			}
			if frame.menu_item("Open", "Ctrl+O", false, true, font, font_size) {
				actions.open_file = true;
			}
			if frame.menu_item("Import…", "Ctrl+I", false, true, font, font_size) {
				actions.import_file = true;
			}
			frame.separator(font);
			if frame.menu_item("Save", "Ctrl+S", false, can_save, font, font_size) {
				actions.save_scene = true;
			}
			if frame.menu_item(
				"Save As…",
				"Ctrl+Shift+S",
				false,
				!level_active,
				font,
				font_size,
			) {
				actions.save_scene_as = true;
			}
			frame.separator(font);
			if frame.menu_item(
				"Export All…",
				"",
				false,
				can_export_all && !level_active,
				font,
				font_size,
			) {
				actions.export_all = true;
			}
			if frame.menu_item(
				"Export Selection…",
				"",
				false,
				can_delete && !level_active,
				font,
				font_size,
			) {
				actions.export_selection = true;
			}
			frame.separator(font);
			if frame.menu_item("Exit", "", false, true, font, font_size) {
				actions.exit = true;
			}
		});
		frame.with_menu("Edit", font, font_size, |frame| {
			do_undo = frame.menu_item("Undo", "Ctrl+Z", false, can_undo, font, font_size);
			do_redo = frame.menu_item("Redo", "Ctrl+Shift+Z", false, can_redo, font, font_size);
			if level_active {
				return;
			}
			frame.separator(font);
			if frame.menu_item("Copy", "Ctrl+C", false, can_delete, font, font_size) {
				do_copy = true;
			}
			if frame.menu_item("Paste", "Ctrl+V", false, can_paste, font, font_size) {
				do_paste = true;
			}
			if frame.menu_item("Duplicate", "Ctrl+D", false, can_delete, font, font_size) {
				do_duplicate = true;
			}
			frame.separator(font);
			if frame.menu_item("Group", "Ctrl+G", false, true, font, font_size) {
				do_group = true;
			}
			if frame.menu_item("Delete", "Del", false, can_delete, font, font_size) {
				do_delete = true;
			}
		});
		frame.with_menu("Window", font, font_size, |frame| {
			if frame.menu_item("Outliner", "", outliner_open, true, font, font_size) {
				toggle_id = Some(PANEL_OUTLINER);
			}
			if frame.menu_item("Stage", "", stage_open, true, font, font_size) {
				toggle_id = Some(PANEL_STAGE);
			}
			if frame.menu_item(
				"Namespace Editor",
				"",
				namespaces_open,
				true,
				font,
				font_size,
			) {
				toggle_id = Some(PANEL_NAMESPACES);
			}
			if frame.menu_item("Properties", "", props_open, true, font, font_size) {
				toggle_id = Some(PANEL_PROPERTIES);
			}
			if frame.menu_item("AniLM", "", anilm_open, true, font, font_size) {
				toggle_id = Some(PANEL_ANILM);
			}
			if frame.menu_item("Node Editor", "", node_editor_open, true, font, font_size) {
				toggle_id = Some(PANEL_NODE_EDITOR);
			}
			if frame.menu_item("Viewport", "", vp_open, true, font, font_size) {
				toggle_id = Some(PANEL_VIEWPORT);
			}
			if frame.menu_item("Timeline", "", timeline_open, true, font, font_size) {
				toggle_id = Some(PANEL_TIMELINE);
			}
			if frame.menu_item("Shelf", "", shelf_open, true, font, font_size) {
				toggle_id = Some(PANEL_SHELF);
			}
			frame.separator(font);
			if frame.menu_item("Dock All Panels", "", false, any_detached, font, font_size) {
				do_dock_all = true;
			}
			if frame.menu_item("Reset Layout", "", false, true, font, font_size) {
				do_reset_layout = true;
			}
		});
		frame.with_menu("Help", font, font_size, |frame| {
			if frame.menu_item("About", "", false, true, font, font_size) {
				open_about = true;
			}
		});

		if level_active && (do_undo || do_redo) {
			self.shared.borrow_mut().stage_history_request = Some(do_redo);
		} else if do_undo {
			self.shared.borrow_mut().undo_edit();
		} else if do_redo {
			self.shared.borrow_mut().redo_edit();
		}
		if do_copy {
			self.shared.borrow_mut().copy_selected_nodes();
		}
		if do_paste {
			self.shared.borrow_mut().paste_clipboard_nodes();
		}
		if do_duplicate {
			self.shared.borrow_mut().duplicate_selected_nodes();
		}
		if do_group {
			self.shared.borrow_mut().group_selected_nodes();
		}
		if do_delete {
			self.shared.borrow_mut().delete_selected_nodes();
		}
		if let Some(id) = toggle_id {
			self.toggle_panel(id);
		}
		if do_dock_all {
			self.dock_all_panels();
		}
		if do_reset_layout {
			self.reset_layout();
		}
		if open_about {
			self.open_about_requested = true;
		}
		let (shelf_actions, shelf_focus) = {
			let mut shared = self.shared.borrow_mut();
			(
				std::mem::take(&mut shared.pending_menu_actions),
				shared.pending_focus_panel.take(),
			)
		};
		actions.new_scene |= shelf_actions.new_scene;
		actions.open_file |= shelf_actions.open_file;
		actions.import_file |= shelf_actions.import_file;
		actions.save_scene |= shelf_actions.save_scene;
		actions.save_scene_as |= shelf_actions.save_scene_as;
		if let Some(panel_id) = shelf_focus {
			self.dock_panel_smart(panel_id);
		}
		Some(actions)
	}

	fn take_detach_requests(&mut self) -> Vec<DetachedPanelRequest> {
		let mut requests: Vec<DetachedPanelRequest> = self
			.workspace
			.take_detach_requests()
			.into_iter()
			.map(|(id, rect)| {
				let title = self
					.workspace
					.item(&id)
					.map(|item| item.title().to_owned())
					.unwrap_or_else(|| id.clone());
				let (min_w, min_h) = match id.as_str() {
					PANEL_VIEWPORT => (640, 480),
					PANEL_SHELF => (560, 100),
					PANEL_TIMELINE => (560, 140),
					PANEL_PROPERTIES => (360, 480),
					PANEL_ANILM => (360, 240),
					PANEL_NODE_EDITOR => (640, 420),
					PANEL_NAMESPACES => (360, 420),
					_ => (340, 420),
				};
				DetachedPanelRequest {
					id,
					title,
					width: rect.w.max(min_w),
					height: rect.h.max(min_h),
					dockable: true,
				}
			})
			.collect();
		if std::mem::take(&mut self.open_about_requested) {
			self.about_window.reset();
			requests.push(DetachedPanelRequest {
				id: PANEL_ABOUT.to_owned(),
				title: "About".to_owned(),
				width: 320,
				height: 268,
				dockable: false,
			});
		}
		requests
	}

	fn set_panel_detached(&mut self, id: &str, detached: bool) {
		if detached {
			self.detached.insert(id.to_owned());
		} else {
			self.detached.remove(id);
		}
	}

	fn dock_panel(&mut self, id: &str) {
		if id == PANEL_ABOUT {
			self.detached.remove(id);
			return;
		}
		self.dock_panel_smart(id);
	}

	fn close_detached_panel(&mut self, id: &str) {
		self.detached.remove(id);
		if id == PANEL_ABOUT {
			self.about_window.reset();
		} else if id == PANEL_VIEWPORT {
			self.cancel_viewport_interaction();
		} else if id == PANEL_OUTLINER {
			self.shared.borrow().imgui_outliner.borrow_mut().blur();
		} else if id == PANEL_STAGE {
			self.shared.borrow().imgui_stage.borrow_mut().blur();
		} else if id == PANEL_NAMESPACES {
			self.shared.borrow().imgui_namespaces.borrow_mut().blur();
		} else if id == PANEL_PROPERTIES {
			self.shared.borrow().imgui_properties.borrow_mut().blur();
		} else if id == PANEL_ANILM {
			self.shared.borrow().imgui_anilm.borrow_mut().blur();
		} else if id == PANEL_TIMELINE {
			self.shared.borrow().imgui_timeline.borrow_mut().blur();
		} else if id == PANEL_NODE_EDITOR {
			self.shared.borrow().imgui_node_editor.borrow_mut().blur();
		} else if id == PANEL_SHELF {
			self.shared.borrow().imgui_shelf.borrow_mut().blur();
		}
	}

	fn take_close_detached_requests(&mut self) -> Vec<String> {
		if self.about_window.take_close_requested() {
			self.detached.remove(PANEL_ABOUT);
			self.close_detached.push(PANEL_ABOUT.to_owned());
		}
		std::mem::take(&mut self.close_detached)
	}

	fn render_detached_panel(&mut self, id: &str, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		if id == PANEL_ABOUT {
			self.about_window.draw(ui, rect)?;
			if self.about_window.take_close_requested() {
				self.detached.remove(PANEL_ABOUT);
				self.close_detached.push(PANEL_ABOUT.to_owned());
			}
			return Ok(());
		}
		self.workspace.render_item(id, ui, rect)
	}

	fn handle_detached_event(
		&mut self,
		id: &str,
		event: &InputEvent,
		permit_start: bool,
	) -> Result<bool> {
		if id == PANEL_ABOUT {
			let handled = self.about_window.handle_event(event, permit_start);
			if self.about_window.take_close_requested() {
				self.detached.remove(PANEL_ABOUT);
				self.close_detached.push(PANEL_ABOUT.to_owned());
			}
			return Ok(handled);
		}
		let owned_before;
		{
			let mut shared = self.shared.borrow_mut();
			shared.permit_start = permit_start;
			let camera_idle = !shared.view.orbit.is_dragging() && !shared.tool_is_dragging();
			owned_before = match id {
				PANEL_VIEWPORT => shared.imgui.owns_press(),
				PANEL_SHELF => shared.imgui_shelf.borrow().owns_press(),
				PANEL_TIMELINE => shared.imgui_timeline.borrow().owns_press(),
				PANEL_OUTLINER => shared.imgui_outliner.borrow().owns_press(),
				PANEL_STAGE => shared.imgui_stage.borrow().owns_press(),
				PANEL_NAMESPACES => shared.imgui_namespaces.borrow().owns_press(),
				PANEL_PROPERTIES => shared.imgui_properties.borrow().owns_press(),
				PANEL_ANILM => shared.imgui_anilm.borrow().owns_press(),
				PANEL_NODE_EDITOR => shared.imgui_node_editor.borrow().owns_press(),
				_ => false,
			};
			match id {
				PANEL_STAGE => shared.imgui_stage.borrow_mut().pointer(event, permit_start),
				PANEL_VIEWPORT => {
					shared
						.imgui
						.update_pointer(event, camera_idle && permit_start);
					let nav_actions = shared.imgui.drain_camera_actions();
					if !nav_actions.is_empty() {
						let vh = shared.view.viewport_rect.h.max(1) as f32;
						for action in nav_actions {
							shared.view.orbit.apply_camera_action(action, vh);
						}
						shared.view.dirty = true;
					}
					if event.kind == InputEventKind::WindowBlur {
						shared.dof_picker.cancel();
						shared.view.orbit.cancel_pointer();
						shared.marquee = None;
						shared.cancel_tool();
						if !shared.marquee_hovered.is_empty() || shared.hovered_node.take().is_some() {
							shared.marquee_hovered.clear();
							shared.view.dirty = true;
						}
					}
				}
				PANEL_NAMESPACES => {
					shared
						.imgui_namespaces
						.borrow_mut()
						.pointer(event, permit_start);
					if event.kind == InputEventKind::WindowBlur {
						shared.imgui_namespaces.borrow_mut().blur();
					}
				}
				PANEL_PROPERTIES => {
					shared
						.imgui_properties
						.borrow_mut()
						.pointer(event, permit_start);
					if event.kind == InputEventKind::WindowBlur {
						shared.imgui_properties.borrow_mut().blur();
					}
				}
				PANEL_ANILM => {
					shared.imgui_anilm.borrow_mut().pointer(event, permit_start);
					if event.kind == InputEventKind::WindowBlur {
						shared.imgui_anilm.borrow_mut().blur();
					}
				}
				PANEL_NODE_EDITOR => {
					shared
						.imgui_node_editor
						.borrow_mut()
						.pointer(event, permit_start);
					if event.kind == InputEventKind::WindowBlur {
						shared.imgui_node_editor.borrow_mut().blur();
					}
				}
				PANEL_OUTLINER => {
					{
						let mut outliner = shared.imgui_outliner.borrow_mut();
						outliner.track_hover(event);
						outliner.pointer(event, permit_start);
					}
					if event.kind == InputEventKind::WindowBlur {
						shared.imgui_outliner.borrow_mut().blur();
					}
				}
				PANEL_TIMELINE => {
					shared
						.imgui_timeline
						.borrow_mut()
						.pointer(event, permit_start);
					if event.kind == InputEventKind::WindowBlur {
						shared.imgui_timeline.borrow_mut().blur();
					}
				}
				PANEL_SHELF => {
					shared
						.imgui_shelf
						.borrow_mut()
						.handle_pointer(event, permit_start);
					if event.kind == InputEventKind::WindowBlur {
						shared.imgui_shelf.borrow_mut().blur();
					}
				}
				_ => {}
			}
			shared.handle_shortcuts(event)?;
		}
		if id == PANEL_VIEWPORT {
			self.workspace.route_item_event(id, event)?;
		}
		let shared = self.shared.borrow();
		let owned_after = match id {
			PANEL_STAGE => shared.imgui_stage.borrow().owns_press(),
			PANEL_VIEWPORT => shared.imgui.owns_press(),
			PANEL_OUTLINER => {
				let owns = shared.imgui_outliner.borrow().owns_press();
				if event.kind == InputEventKind::MouseDown && event.button == 1 && !owns {
					shared.imgui_outliner.borrow_mut().finish_edit();
				}
				owns
			}
			PANEL_NAMESPACES => shared.imgui_namespaces.borrow().owns_press(),
			PANEL_PROPERTIES => shared.imgui_properties.borrow().owns_press(),
			PANEL_ANILM => shared.imgui_anilm.borrow().owns_press(),
			PANEL_NODE_EDITOR => shared.imgui_node_editor.borrow().owns_press(),
			PANEL_TIMELINE => shared.imgui_timeline.borrow().owns_press(),
			PANEL_SHELF => shared.imgui_shelf.borrow().owns_press(),
			_ => false,
		};
		let button_event = matches!(
			event.kind,
			InputEventKind::MouseDown | InputEventKind::MouseScroll
		) || (event.kind == InputEventKind::MouseUp
			&& matches!(event.button, 1 | 3));
		Ok(button_event && (owned_before || owned_after))
	}

	fn export_scene(&mut self, path: &std::path::Path, selection_only: bool) -> Result<()> {
		let shared = self.shared.borrow();
		if selection_only {
			shared
				.view
				.asset
				.export_usd_selection(path, shared.selected.nodes())
		} else {
			shared.view.asset.export_usd(path)
		}
	}

	fn allows_model_import(&self) -> bool {
		true
	}

	fn authored_save_path(&self) -> Option<std::path::PathBuf> {
		self
			.shared
			.borrow()
			.level_stage
			.as_ref()
			.map(|stage| stage.path().to_owned())
	}

	fn save_authored_scene(&mut self) -> Result<Option<std::path::PathBuf>> {
		let mut shared = self.shared.borrow_mut();
		let Some(stage) = &mut shared.level_stage else {
			return Ok(None);
		};
		stage.save()?;
		Ok(Some(stage.path().to_owned()))
	}
}
struct ViewportItem {
	shared: Rc<RefCell<EditorState>>,
	rect: PixelRect,
}

struct StageItem {
	shared: Rc<RefCell<EditorState>>,
}

impl WorkspaceItem for StageItem {
	fn id(&self) -> &str {
		PANEL_STAGE
	}

	fn title(&self) -> &str {
		"Stage"
	}

	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		let mut shared = self.shared.borrow_mut();
		let stage = shared.imgui_stage.clone();
		stage.borrow_mut().draw(&mut shared, ui, rect)
	}
}

/// Scene hierarchy with editor-style column headings.
struct OutlinerItem {
	shared: Rc<RefCell<EditorState>>,
}

/// Maya-style hierarchical Namespace Editor.
struct NamespaceItem {
	shared: Rc<RefCell<EditorState>>,
}

/// Selected-node transform and material factor rows.
struct PropertiesItem {
	shared: Rc<RefCell<EditorState>>,
}

/// Prompt-to-animation generation controls powered by AniLM.
struct AnilmItem {
	shared: Rc<RefCell<EditorState>>,
}

/// Maya-style node graph editor (materials first).
struct NodeEditorItem {
	shared: Rc<RefCell<EditorState>>,
}

/// Interactive Maya-style animation timeline and playback range slider.
struct TimelineItem {
	shared: Rc<RefCell<EditorState>>,
}

impl EditorState {
	/// Reset per-scene application state after the view's asset was replaced
	/// or extended by an import. A surviving stage subtree keeps its layer
	/// session and pane state; a fresh scene retires them.
	pub(super) fn reopened(&mut self) {
		// Import merges preserve the stage marker; open/new replace the asset
		// wholesale, so a stage subtree that is still present means the session
		// should keep editing it.
		let stage_survives = self.view.asset.scene().stage_root.is_some();
		if !stage_survives {
			self.level_stage = None;
			self.stage_history_request = None;
			*self.imgui_stage.borrow_mut() = StagePane::new();
		}
		self.rows = scene_rows(self.view.asset.scene());
		self.selected = ModelSelection::default();
		self.hovered_node = None;
		self.marquee_hovered.clear();
		self.marquee = None;
		self.last_hover_pick = None;
		self.isolate_selection = false;
		self.dof_picker.cancel();
		self.journal = EditJournal::default();
		self.permit_start = true;
		self.imgui = viewport_controls(&self.view);
		*self.imgui_outliner.borrow_mut() = ImguiOutliner::new();
		*self.imgui_namespaces.borrow_mut() = ImguiNamespaceEditor::new();
		*self.imgui_properties.borrow_mut() = ImguiProperties::new();
		self.anilm_client.cancel();
		self.last_anilm_skeleton = None;
		self.imgui_anilm.borrow_mut().blur();
		if !self.view.studio.has_environment_file() {
			self.environment_path.clear();
			self.environment_error = None;
		}
		*self.imgui_timeline.borrow_mut() = ImguiTimeline::new();
		self.imgui_shelf.borrow_mut().blur();
		self.transform_tool = Some(tool::transform_gizmo());
	}

	/// Graft a freshly evaluated stage into the live scene: the previous
	/// stage subtree is retired, then the new evaluation merges under its
	/// stage container next to any imported content.
	pub(super) fn merge_stage_preview(&mut self, asset: SceneAsset, path: &str) -> Result<()> {
		self.cancel_tool();
		self.view.orbit.cancel_pointer();
		self.active_tool = ViewportTool::Navigate;
		self.marquee = None;
		self.marquee_hovered.clear();
		self.hovered_node = None;
		self.isolate_selection = false;
		self.anilm_client.cancel();
		self.merge_stage_evaluation(asset)?;
		self.select_stage_path(path);
		Ok(())
	}

	/// Merge a fresh stage evaluation into the live scene — retire the old
	/// staged subtree, import the new one beside other content, refresh rows,
	/// bounds, and renderer budgets. Tool and selection state is untouched;
	/// callers re-select via `select_stage_path`/`locate_stage_path`.
	fn merge_stage_evaluation(&mut self, asset: SceneAsset) -> Result<()> {
		if let Some(stage_root) = self.view.asset.scene().stage_root
			&& let Some(index) = self
				.view
				.asset
				.scene()
				.nodes
				.iter()
				.position(|node| node.id == stage_root)
		{
			self.view.asset.delete_nodes(&[index]);
		}
		self.view.asset.import(asset, "")?;
		self.rows = scene_rows(self.view.asset.scene());
		let mut bounds = None;
		for row in scene_node_info(self.view.asset.scene())
			.iter()
			.filter(|row| row.parent.is_none())
		{
			if let Some(part) = row.bounds {
				expand(&mut bounds, part);
			}
		}
		if let Some(part) = self.view.asset.animation().skeleton_bounds() {
			expand(&mut bounds, part);
		}
		if let Some(bounds) = bounds {
			self.view.bounds = bounds;
		}
		self.view.mark_preview_asset_changed();
		Ok(())
	}

	pub(super) fn select_stage_path(&mut self, path: &str) {
		let selected = self.locate_stage_path(path);
		self.selected = selected.map_or_else(ModelSelection::default, |idx| {
			ModelSelection::node_list(vec![idx])
		});
		self.view.dirty = true;
	}

	/// Scene index of the node addressed by USD prim `path`, or `None` when
	/// the path is not instantiated. Resolves inside the stage subtree first —
	/// imported content may share prim names with the level.
	fn locate_stage_path(&self, path: &str) -> Option<usize> {
		let scene = self.view.asset.scene();
		let locate = |mut parent| {
			let mut selected = None;
			for name in path.split('/').filter(|name| !name.is_empty()) {
				let index = scene
					.nodes
					.iter()
					.position(|node| node.name == name && node.parent == parent)?;
				selected = Some(index);
				parent = scene.nodes[index].id;
			}
			selected
		};
		scene
			.stage_root
			.and_then(&locate)
			.or_else(|| locate(SceneNodeId(0)))
	}

	pub(super) fn stage_path_for_node(&self, index: usize) -> Option<String> {
		let layer = &self.level_stage.as_ref()?.layer;
		let scene = self.view.asset.scene();
		let mut names = Vec::new();
		let mut current = Some(index);
		while let Some(index) = current {
			let node = scene.nodes.get(index)?;
			if scene.stage_root == Some(node.id) {
				// Under the stage container — its own name is not a prim, so
				// the collected names below it form the USD path. Works even
				// when the container was reparented under another node.
				names.reverse();
				let path = format!("/{}", names.join("/"));
				return layer.spec(&path).map(|_| path);
			}
			names.push(node.name.as_str());
			current = self.rows.get(index)?.parent;
		}
		names.reverse();
		let full = format!("/{}", names.join("/"));
		layer.spec(&full).map(|_| full)
	}

	/// Whether `index` is the stage container node — a display marker for
	/// the staged file, not an editable prim.
	pub(super) fn is_stage_container(&self, index: usize) -> bool {
		let scene = self.view.asset.scene();
		scene
			.nodes
			.get(index)
			.is_some_and(|node| scene.stage_root == Some(node.id))
	}

	/// Write local transforms into the level layer and commit them to the
	/// stage's undo history. Edits land in the live layer for every root
	/// kind — only in-place `save` is gated on a text source — so they
	/// persist through Save As and flattened export on read-only roots.
	/// The scene is not re-merged — callers either keep it in sync
	/// themselves or re-merge via `merge_stage_evaluation`.
	pub(super) fn write_stage_transforms(&mut self, edits: &[(String, Transform)]) -> Result<()> {
		let Some(stage) = &mut self.level_stage else {
			return Ok(());
		};
		let mut next = stage.layer.clone();
		for (path, t) in edits {
			LevelStage::set_transform(&mut next, path, t)?;
		}
		stage.commit(next);
		Ok(())
	}

	/// Write gizmo local transforms into the level layer for staged prims and
	/// apply them incrementally to the live scene without re-evaluating or
	/// re-uploading the entire USD stage. Falls back to full stage evaluation
	/// only if an edited prim path is not yet mapped in the live scene.
	pub(super) fn set_stage_transforms(&mut self, edits: &[(String, Transform)]) -> Result<()> {
		self.write_stage_transforms(edits)?;
		if self.level_stage.is_none() {
			return Ok(());
		}
		let mut mapped = Vec::with_capacity(edits.len());
		for (path, transform) in edits {
			let Some(index) = self.locate_stage_path(path) else {
				mapped.clear();
				break;
			};
			mapped.push((index, *transform));
		}
		if mapped.len() == edits.len() {
			let mut indices = Vec::with_capacity(mapped.len());
			for (index, transform) in mapped {
				if let Some(node) = self.view.asset.node_mut(index) {
					node.local_transform = transform;
				}
				indices.push(index);
			}
			self.view.asset.sync_skeletons_from_scene();
			self.refresh_row_bounds();
			if !indices.is_empty() {
				self.selected = ModelSelection::node_list(indices);
				self.view.dirty = true;
			}
			return Ok(());
		}
		let Some(stage) = &self.level_stage else {
			return Ok(());
		};
		let preview = stage.evaluate(&stage.layer)?;
		self.merge_stage_evaluation(preview)?;
		let indices: Vec<usize> = edits
			.iter()
			.filter_map(|(path, _)| self.locate_stage_path(path))
			.collect();
		if !indices.is_empty() {
			self.selected = ModelSelection::node_list(indices);
			self.view.dirty = true;
		}
		Ok(())
	}

	fn handle_shortcuts(&mut self, event: &InputEvent) -> Result<()> {
		if event.kind == InputEventKind::KeyDown && event.key == Key::Escape && self.dof_picker.cancel()
		{
			return Ok(());
		}
		let outliner = self.imgui_outliner.clone();
		if outliner.borrow().captures_keyboard() || outliner.borrow_mut().handle_key(event, self) {
			return Ok(());
		}
		self.view.handle_view_key(event)?;
		// Edit shortcuts work after selecting a node in the Outliner.
		if event.kind == InputEventKind::KeyDown && !event.key_repeat {
			match event.key {
				Key::N if !event.ctrl() && !event.alt() && !event.shift() => {
					self.toggle_tool(ViewportTool::Navigate);
				}
				Key::Q if !event.ctrl() && !event.alt() && !event.shift() => {
					self.toggle_tool(ViewportTool::Select);
				}
				Key::W if !event.ctrl() && !event.alt() && !event.shift() => {
					self.toggle_tool(ViewportTool::Translate);
				}
				Key::E if !event.ctrl() && !event.alt() && !event.shift() => {
					self.toggle_tool(ViewportTool::Rotate);
				}
				Key::R if !event.ctrl() && !event.alt() && !event.shift() => {
					self.toggle_tool(ViewportTool::Scale);
				}
				Key::F if event.ctrl() && !event.alt() && !event.shift() => {
					self.show_fps = !self.show_fps;
				}
				Key::F if !event.ctrl() => {
					let mut selection_bounds = None;
					for &idx in self.selected.nodes() {
						if let Some(part) = self.rows.get(idx).and_then(|row| row.bounds) {
							expand(&mut selection_bounds, part);
						}
					}
					let bounds = selection_bounds.unwrap_or(self.view.bounds);
					self.view.frame_bounds(bounds, false)?;
				}
				Key::H => {
					let nodes = self.selected.nodes().to_vec();
					if !nodes.is_empty() {
						self.toggle_visible_nodes(&nodes);
					}
				}
				Key::Delete if !event.ctrl() && !event.alt() && !event.shift() => {
					let _ = self.delete_selected_nodes();
				}
				Key::Space
					if !event.ctrl()
						&& !event.alt()
						&& !event.shift()
						&& self.view.asset.animation().has_clips() =>
				{
					self.view.playback.toggle_play();
					self.view.dirty = true;
				}
				_ => {}
			}
		}
		Ok(())
	}

	fn route_input(
		&mut self,
		event: &InputEvent,
		text_active: bool,
		clipboard: &mut dyn FnMut() -> Option<String>,
	) -> bool {
		if self.imgui.text_event(event, &mut *clipboard)
			|| self
				.imgui_stage
				.borrow_mut()
				.text_event(event, &mut *clipboard)
			|| self
				.imgui_outliner
				.borrow_mut()
				.text_event(event, &mut *clipboard)
			|| self
				.imgui_namespaces
				.borrow_mut()
				.text_event(event, &mut *clipboard)
			|| self
				.imgui_properties
				.borrow_mut()
				.text_event(event, &mut *clipboard)
			|| self
				.imgui_anilm
				.borrow_mut()
				.text_event(event, &mut *clipboard)
			|| self
				.imgui_timeline
				.borrow_mut()
				.text_event(event, &mut *clipboard)
		{
			return true;
		}
		if self
			.imgui_node_editor
			.borrow_mut()
			.route_key(event, &mut *clipboard)
		{
			return true;
		}
		if event.kind != InputEventKind::KeyDown || !event.ctrl() {
			return false;
		}
		if self.level_stage.is_some() && !text_active && !event.alt() && !event.key_repeat {
			match event.key {
				Key::Z => {
					self.stage_history_request = Some(event.shift());
					return true;
				}
				Key::Y => {
					self.stage_history_request = Some(true);
					return true;
				}
				_ => {}
			}
		}
		match event.key {
			Key::V if text_active => {
				let Some(path) = clipboard() else {
					return false;
				};
				if self.selected.includes(ViewportEntry::Studio) {
					self.environment_path = path.trim().to_owned();
				}
				true
			}
			Key::G if !text_active && !event.alt() && !event.shift() && !event.key_repeat => {
				self.group_selected_nodes()
			}
			Key::C if !text_active && !event.alt() && !event.shift() => self.copy_selected_nodes(),
			Key::V if !text_active && !event.alt() && !event.shift() && !event.key_repeat => {
				self.paste_clipboard_nodes()
			}
			Key::D if !text_active && !event.alt() && !event.shift() && !event.key_repeat => {
				self.duplicate_selected_nodes()
			}
			Key::Y if !text_active => self.redo_edit(),
			Key::Z if !text_active && event.shift() => self.redo_edit(),
			Key::Z if !text_active => self.undo_edit(),
			_ => false,
		}
	}

	fn tool_is_dragging(&self) -> bool {
		self
			.transform_tool
			.as_ref()
			.is_some_and(|tool| tool.is_dragging())
	}

	fn cancel_tool(&mut self) {
		if let Some(tool) = &mut self.transform_tool {
			tool.cancel();
		}
	}

	fn with_transform_tool<T>(
		&mut self,
		rect: PixelRect,
		scale: f32,
		f: impl FnOnce(&mut dyn ModelTransformTool, ModelToolView<'_>) -> T,
	) -> Option<T> {
		// The stage container is a display marker for the staged file, not a
		// movable prim — never let it become a transform-tool target.
		let selected: Vec<usize> = self
			.selected
			.nodes()
			.iter()
			.copied()
			.filter(|&index| !self.is_stage_container(index))
			.collect();
		let tool = self.transform_tool.as_deref_mut()?;
		let view = ModelToolView {
			mode: self.active_tool,
			scene: self.view.asset.scene(),
			selected: &selected,
			camera: &self.view.orbit.camera,
			rect,
			scale,
		};
		Some(f(tool, view))
	}

	fn toggle_tool(&mut self, tool: ViewportTool) {
		if self.tool_is_dragging() || self.view.orbit.is_dragging() || self.marquee.is_some() {
			return;
		}
		let tool = if self.active_tool == tool {
			ViewportTool::Navigate
		} else {
			tool
		};
		if self.active_tool != tool {
			self.active_tool = tool;
			self.cancel_tool();
			if tool == ViewportTool::Navigate && self.hovered_node.take().is_some() {
				self.view.dirty = true;
			}
		}
	}

	/// Recompute cached world-space node bounds after live transform edits.
	pub(super) fn refresh_row_bounds(&mut self) {
		let updated = scene_rows(self.view.asset.scene());
		for (row, fresh) in self.rows.iter_mut().zip(updated) {
			row.bounds = fresh.bounds;
		}
	}

	/// Node index for `id` in the current scene order.
	pub(super) fn node_index(&self, id: SceneNodeId) -> Option<usize> {
		self
			.view
			.asset
			.scene()
			.nodes
			.iter()
			.position(|node| node.id == id)
	}

	/// Rebuild `rows` after a hierarchy change, carrying `expanded` and
	/// the selection across by node id.  `expanded` and `selected_ids`
	/// must be captured BEFORE the move — `rows` is stale afterward.
	fn rebuild_rows(&mut self, expanded: &HashMap<SceneNodeId, bool>, selected_ids: &[SceneNodeId]) {
		let ids: Vec<SceneNodeId> = self
			.view
			.asset
			.scene()
			.nodes
			.iter()
			.map(|node| node.id)
			.collect();
		self.rows = scene_rows(self.view.asset.scene());
		for (i, row) in self.rows.iter_mut().enumerate() {
			row.expanded = expanded.get(&ids[i]).copied().unwrap_or(true);
		}
		if !selected_ids.is_empty() {
			let remapped: Vec<usize> = selected_ids
				.iter()
				.filter_map(|id| {
					self
						.view
						.asset
						.scene()
						.nodes
						.iter()
						.position(|node| node.id == *id)
				})
				.collect();
			self.selected = if remapped.is_empty() {
				ModelSelection::default()
			} else {
				ModelSelection::node_list(remapped)
			};
		}
		self.hovered_node = None;
		self.marquee_hovered.clear();
	}

	/// Expanded state keyed by node id — capture before mutating the
	/// hierarchy, then feed [`EditorState::rebuild_rows`].
	fn expanded_by_id(&self) -> HashMap<SceneNodeId, bool> {
		self
			.rows
			.iter()
			.enumerate()
			.filter_map(|(i, row)| {
				self
					.view
					.asset
					.scene()
					.nodes
					.get(i)
					.map(|node| (node.id, row.expanded))
			})
			.collect()
	}

	/// Selected node ids in selection order, empty when selection is not scene nodes.
	fn selected_node_ids(&self) -> Vec<SceneNodeId> {
		self
			.selected
			.nodes()
			.iter()
			.filter_map(|&i| self.view.asset.scene().nodes.get(i).map(|node| node.id))
			.collect()
	}

	/// Record one reversible edit — delegates to [`EditJournal::record`].
	pub(super) fn record_edit(
		&mut self,
		label: &str,
		merging: bool,
		kind: JournalKind,
		undo: JournalValue,
		redo: JournalValue,
	) {
		self.journal.record(label, merging, kind, undo, redo);
	}

	pub(super) fn record_studio_change(
		&mut self,
		label: &str,
		before: StudioLighting,
		merging: bool,
	) {
		self.view.dirty = true;
		self.record_edit(
			label,
			merging,
			JournalKind::Studio,
			JournalValue::Studio(Box::new(before)),
			JournalValue::Studio(Box::new(self.view.studio.clone())),
		);
	}

	fn pick_focus(&mut self, rect: PixelRect, pos: [f32; 2]) {
		let Some(depth) =
			self
				.dof_picker
				.pick(self.view.asset.scene(), &self.view.orbit.camera, rect, pos)
		else {
			return;
		};
		let before = self.view.post;
		self.view.post.dof_focus_mode = DepthOfFieldFocusMode::Manual;
		self.view.post.dof_focus_distance = depth;
		if self.view.post != before {
			self.view.dirty = true;
			self.record_edit(
				"Pick Focus Distance",
				false,
				JournalKind::Post,
				JournalValue::Post(before),
				JournalValue::Post(self.view.post),
			);
		}
	}

	/// End the merge boundary — call each frame while the pointer is up.
	pub(super) fn end_edit_merge(&mut self) {
		self.journal.end_merge();
	}

	pub(super) fn viewport_owns_press(&self) -> bool {
		self.imgui.owns_press()
	}

	/// Reorder or reparent `dragged` relative to `target` (`zone`: 0 = before,
	/// 1 = after, 2 = reparent as child) and push a reversible hierarchy entry.
	pub(super) fn move_outliner_node(
		&mut self,
		dragged: usize,
		target: usize,
		zone: i8,
	) -> Result<bool> {
		if dragged == target {
			return Ok(false);
		}
		let (new_parent, position) = match zone {
			0 | 1 => (
				self.rows[target].parent,
				sibling_position(&self.rows, target, dragged) + usize::from(zone == 1),
			),
			_ => (Some(target), usize::MAX),
		};
		let selected_ids = self.selected_node_ids();
		let expanded = self.expanded_by_id();
		let dragged_id = self.view.asset.scene().nodes[dragged].id;
		let before_parent = self.rows[dragged]
			.parent
			.map_or(SceneNodeId(0), |i| self.view.asset.scene().nodes[i].id);
		let before_pos = sibling_position(&self.rows, dragged, usize::MAX);
		let after_parent = new_parent.map_or(SceneNodeId(0), |i| self.view.asset.scene().nodes[i].id);
		if self.view.asset.move_node(dragged, new_parent, position)? {
			self.rebuild_rows(&expanded, &selected_ids);
			self.record_edit(
				"Move Node",
				false,
				JournalKind::Hierarchy(dragged_id),
				JournalValue::Hierarchy(before_parent, before_pos),
				JournalValue::Hierarchy(after_parent, position),
			);
			self.view.dirty = true;
			return Ok(true);
		}
		Ok(false)
	}

	/// Move `dragged` out of its parent group back to root level (undoable).
	pub(super) fn unparent_outliner_node(&mut self, dragged: usize) -> Result<bool> {
		if dragged >= self.rows.len() || self.rows[dragged].parent.is_none() {
			return Ok(false);
		}
		let selected_ids = self.selected_node_ids();
		let expanded = self.expanded_by_id();
		let dragged_id = self.view.asset.scene().nodes[dragged].id;
		let before_parent = self.rows[dragged]
			.parent
			.map_or(SceneNodeId(0), |i| self.view.asset.scene().nodes[i].id);
		let before_pos = sibling_position(&self.rows, dragged, usize::MAX);
		if self.view.asset.move_node(dragged, None, usize::MAX)? {
			self.rebuild_rows(&expanded, &selected_ids);
			self.record_edit(
				"Unparent Node",
				false,
				JournalKind::Hierarchy(dragged_id),
				JournalValue::Hierarchy(before_parent, before_pos),
				JournalValue::Hierarchy(SceneNodeId(0), usize::MAX),
			);
			self.view.dirty = true;
			return Ok(true);
		}
		Ok(false)
	}

	/// Move set for a drag drop: the whole selection when it covers the
	/// dragged row (node ids in selection order), otherwise the dragged node
	/// alone — an unselected row drag moves just that row.
	fn drag_move_ids(&self, dragged: usize) -> Vec<SceneNodeId> {
		let nodes = &self.view.asset.scene().nodes;
		let mut ids: Vec<SceneNodeId> = Vec::new();
		if self.selected.contains_node(dragged) {
			for &idx in self.selected.nodes() {
				if let Some(node) = nodes.get(idx) {
					ids.push(node.id);
				}
			}
		}
		if ids.is_empty()
			&& let Some(node) = nodes.get(dragged)
		{
			ids.push(node.id);
		}
		ids
	}

	/// Drop `dragged` with its selection onto `target` (zone 0 above, 1 below,
	/// 2 reparent onto). Every selected node moves; indices are re-resolved
	/// by node id after each move because `rows` is rebuilt.
	pub(super) fn move_outliner_selection(
		&mut self,
		dragged: usize,
		target: usize,
		zone: i8,
	) -> Result<bool> {
		if dragged == target || dragged >= self.rows.len() || target >= self.rows.len() {
			return Ok(false);
		}
		let target_id = self.view.asset.scene().nodes[target].id;
		let mut ids = self.drag_move_ids(dragged);
		if zone == 1 {
			// "Below target" inserts land between the target and earlier
			// drops — reverse so the selection order stays displayed order.
			ids.reverse();
		}
		let mut moved = false;
		for id in ids {
			let Some(src) = self.node_index(id) else {
				continue;
			};
			let Some(tgt) = self.node_index(target_id) else {
				break;
			};
			if src == tgt {
				continue; // dropping the selection onto one of its own rows
			}
			moved |= self.move_outliner_node(src, tgt, zone)?;
		}
		Ok(moved)
	}

	/// Unparent `dragged` with its selection back to root level (undoable).
	pub(super) fn unparent_outliner_selection(&mut self, dragged: usize) -> Result<bool> {
		let mut moved = false;
		for id in self.drag_move_ids(dragged) {
			let Some(src) = self.node_index(id) else {
				continue;
			};
			moved |= self.unparent_outliner_node(src)?;
		}
		Ok(moved)
	}

	/// Rename one scene node with Undo/Redo journaling.
	pub(super) fn rename_node(&mut self, index: usize, new_name: String) -> bool {
		let trimmed = new_name.trim().to_owned();
		if trimmed.is_empty() {
			return false;
		}
		let Some(node) = self.view.asset.scene().nodes.get(index) else {
			return false;
		};
		let id = node.id;
		let before = node.name.clone();
		if before == trimmed {
			return false;
		}
		if let Some(node_mut) = self.view.asset.node_mut(index) {
			node_mut.name = trimmed.clone();
			self.record_edit(
				"Rename Node",
				false,
				JournalKind::Rename(id),
				JournalValue::Text(before),
				JournalValue::Text(trimmed),
			);
			return true;
		}
		false
	}

	/// Collect `root` followed by all of its descendants in scene row order.
	pub(super) fn subtree_indices(&self, root: usize) -> Vec<usize> {
		let mut out = Vec::new();
		if root >= self.rows.len() {
			return out;
		}
		out.push(root);
		for i in 0..self.rows.len() {
			if i == root {
				continue;
			}
			let mut cur = self.rows[i].parent;
			while let Some(p) = cur {
				if p == root {
					out.push(i);
					break;
				}
				cur = self.rows[p].parent;
			}
		}
		out
	}

	/// Recursively expand or collapse `root` and all descendants with children.
	pub(super) fn set_subtree_expanded(&mut self, root: usize, expanded: bool) {
		for idx in self.subtree_indices(root) {
			if self.rows[idx].has_children {
				self.rows[idx].expanded = expanded;
			}
		}
	}

	/// Expand every ancestor of `index` so it is visible in the Outliner tree.
	pub(super) fn expand_ancestors(&mut self, index: usize) {
		if index >= self.rows.len() {
			return;
		}
		let mut cur = self.rows[index].parent;
		while let Some(p) = cur {
			self.rows[p].expanded = true;
			cur = self.rows[p].parent;
		}
	}

	/// Set visibility on one or more scene nodes with Undo/Redo journaling.
	pub(super) fn set_visible_nodes(&mut self, updates: &[(usize, bool)]) {
		let mut undo = Vec::new();
		let mut redo = Vec::new();
		for &(index, vis) in updates {
			if let Some(node) = self.view.asset.scene().nodes.get(index)
				&& node.visible != vis
			{
				undo.push((node.id, node.visible));
				redo.push((node.id, vis));
			}
		}
		if redo.is_empty() {
			return;
		}
		for &(index, vis) in updates {
			if index < self.view.asset.scene().nodes.len() {
				self.view.asset.set_visible(index, vis);
			}
		}
		if undo.len() == 1 {
			self.record_edit(
				"Visibility",
				false,
				JournalKind::Visible(undo[0].0),
				JournalValue::Bool(undo[0].1),
				JournalValue::Bool(redo[0].1),
			);
		} else {
			self.record_edit(
				"Visibility",
				false,
				JournalKind::MultiVisible,
				JournalValue::MultiVisible(undo),
				JournalValue::MultiVisible(redo),
			);
		}
		self.view.dirty = true;
	}

	/// Apply the oldest undo-able entry.  Returns `true` when an entry ran.
	fn undo_edit(&mut self) -> bool {
		let Some(entry) = self.journal.pop_undo() else {
			return false;
		};
		self.journal.end_merge();
		self.apply_edit(entry.kind, &entry.undo);
		self.journal.push_redo(entry);
		self.view.dirty = true;
		true
	}

	/// Re-apply the most recently undone entry.
	fn redo_edit(&mut self) -> bool {
		let Some(entry) = self.journal.pop_redo() else {
			return false;
		};
		self.journal.end_merge();
		self.apply_edit(entry.kind, &entry.redo);
		self.journal.push_undo(entry);
		self.view.dirty = true;
		true
	}

	/// Write one journaled snapshot back through the live state.
	fn apply_edit(&mut self, kind: JournalKind, value: &JournalValue) {
		match (kind, value) {
			(JournalKind::Material(id), JournalValue::Material(v)) => {
				if let Some(material) = self.view.asset.material_mut(id) {
					material.data = (**v).clone();
				}
			}
			(JournalKind::Transform(id), JournalValue::Transform(v)) => {
				if let Some(index) = self.node_index(id)
					&& let Some(node) = self.view.asset.node_mut(index)
				{
					node.local_transform = **v;
					self.view.asset.sync_skeletons_from_scene();
					self.refresh_row_bounds();
				}
			}
			(JournalKind::Visible(id), JournalValue::Bool(v)) => {
				if let Some(index) = self.node_index(id) {
					self.view.asset.set_visible(index, *v);
				}
			}
			(JournalKind::MultiTransform, JournalValue::MultiTransform(entries)) => {
				for (id, tr) in entries {
					if let Some(index) = self.node_index(*id)
						&& let Some(node) = self.view.asset.node_mut(index)
					{
						node.local_transform = *tr;
					}
				}
				self.view.asset.sync_skeletons_from_scene();
				self.refresh_row_bounds();
			}
			(JournalKind::MultiVisible, JournalValue::MultiVisible(entries)) => {
				for (id, vis) in entries {
					if let Some(index) = self.node_index(*id) {
						self.view.asset.set_visible(index, *vis);
					}
				}
			}
			(JournalKind::MultiMaterial, JournalValue::MultiMaterial(entries)) => {
				for (id, mat) in entries {
					if let Some(material) = self.view.asset.material_mut(*id) {
						material.data = mat.clone();
					}
				}
			}
			(JournalKind::Hierarchy(id), JournalValue::Hierarchy(parent_id, position)) => {
				if let Some(index) = self.node_index(id) {
					let expanded = self.expanded_by_id();
					let selected = self.selected_node_ids();
					let parent = if parent_id.0 == 0 {
						None
					} else {
						self.node_index(*parent_id)
					};
					if (parent_id.0 == 0 || parent.is_some())
						&& let Ok(true) = self.view.asset.move_node(index, parent, *position)
					{
						self.rebuild_rows(&expanded, &selected);
					}
				}
			}
			(JournalKind::Rename(id), JournalValue::Text(name)) => {
				if let Some(index) = self.node_index(id)
					&& let Some(node) = self.view.asset.node_mut(index)
				{
					node.name = name.clone();
				}
			}
			(
				JournalKind::CameraOptics,
				JournalValue::CameraOptics([fov, sensor_w, sensor_h, near, far]),
			) => {
				let orbit = &mut self.view.orbit;
				orbit.camera.set_sensor_size_mm(*sensor_w, *sensor_h);
				let aspect = orbit.camera.aspect();
				orbit.camera.set_perspective(*fov, aspect, *near, *far);
				orbit.set_clip_planes(*near, *far);
			}
			(JournalKind::Post, JournalValue::Post(v)) => self.view.post = *v,
			(JournalKind::Studio, JournalValue::Studio(v)) => self.view.studio = v.as_ref().clone(),
			(JournalKind::SceneAnimation, JournalValue::SceneAnimation(snapshot)) => {
				let (scene_snapshot, active_clip) = snapshot.as_ref().clone();
				self
					.view
					.asset
					.restore_skeleton_animation_snapshot(scene_snapshot);
				self.view.mark_asset_geometry_changed();
				self.rows = scene_rows(self.view.asset.scene());
				self.selected = ModelSelection::default();
				self.hovered_node = None;
				self.marquee_hovered.clear();
				self.imgui_timeline.borrow_mut().invalidate_keyframe_cache();
				if let Some(clip_idx) = active_clip
					&& clip_idx < self.view.asset.animation().clips.len()
				{
					self.view.sync_playback_range_from_scene(clip_idx);
					self.view.evaluate_current_animation();
				} else if self.view.asset.animation().has_clips() {
					self.view.sync_playback_range_from_scene(0);
					self.view.evaluate_current_animation();
				} else {
					self.view.playback.set_playing(false);
				}
				self.view.xray_joints = self.view.asset.animation().has_skeletons();
				self.view.dirty = true;
			}
			_ => {}
		}
	}

	pub(super) fn toggle_visible_nodes(&mut self, indices: &[usize]) {
		let any_visible = indices.iter().any(|&i| {
			self
				.view
				.asset
				.scene()
				.nodes
				.get(i)
				.is_some_and(|n| n.visible)
		});
		let target = !any_visible;
		let updates: Vec<(usize, bool)> = indices.iter().map(|&i| (i, target)).collect();
		self.set_visible_nodes(&updates);
	}

	/// Delete the currently selected scene node(s) (plus descendants and owned
	/// skeletons) with full Undo/Redo journaling.
	pub(super) fn delete_selected_nodes(&mut self) -> bool {
		let nodes = self.selected.nodes().to_vec();
		if nodes.is_empty() {
			return false;
		}
		let before_clip = self
			.view
			.asset
			.animation()
			.has_clips()
			.then(|| self.view.playback.active_clip());
		let before_snapshot = self.view.asset.skeleton_animation_snapshot();
		let expanded = self.expanded_by_id();
		if !self.view.asset.delete_nodes(&nodes) {
			return false;
		}
		self.cancel_tool();
		self.selected = ModelSelection::default();
		self.hovered_node = None;
		self.marquee_hovered.clear();
		self.last_anilm_skeleton = self
			.last_anilm_skeleton
			.filter(|&idx| idx < self.view.asset.animation().skeletons.len());
		self.rebuild_rows(&expanded, &[]);
		self.imgui_timeline.borrow_mut().invalidate_keyframe_cache();
		let after_clip = if self.view.asset.animation().has_clips() {
			let clamped = before_clip
				.unwrap_or(0)
				.min(self.view.asset.animation().clips.len().saturating_sub(1));
			self.view.sync_playback_range_from_scene(clamped);
			self.view.evaluate_current_animation();
			Some(clamped)
		} else {
			self.view.playback.set_playing(false);
			None
		};
		self.view.xray_joints = self.view.asset.animation().has_skeletons();
		self.view.dirty = true;

		let after_snapshot = self.view.asset.skeleton_animation_snapshot();
		self.record_edit(
			"Delete",
			false,
			JournalKind::SceneAnimation,
			JournalValue::SceneAnimation(Box::new((before_snapshot, before_clip))),
			JournalValue::SceneAnimation(Box::new((after_snapshot, after_clip))),
		);
		true
	}

	/// Snapshot the selected subtrees into the editor clipboard (`Ctrl+C`).
	/// Returns `false` when nothing is selected.
	pub(super) fn copy_selected_nodes(&mut self) -> bool {
		let nodes = self.selected.nodes();
		if nodes.is_empty() {
			return false;
		}
		self.clipboard_nodes = self.view.asset.copy_nodes(nodes);
		!self.clipboard_nodes.is_empty()
	}

	/// Paste the clipboard forest into the scene (`Ctrl+V`), selecting the
	/// new roots. Forest roots re-attach under their recorded parents while
	/// those still exist. Full Undo/Redo journaling.
	pub(super) fn paste_clipboard_nodes(&mut self) -> bool {
		if self.clipboard_nodes.is_empty() {
			return false;
		}
		let forest = self.clipboard_nodes.clone();
		self.paste_node_forest(&forest, "Paste")
	}

	/// Duplicate the selected subtrees in place (`Ctrl+D`), selecting the
	/// copies. Full Undo/Redo journaling.
	pub(super) fn duplicate_selected_nodes(&mut self) -> bool {
		let forest = self.view.asset.copy_nodes(self.selected.nodes());
		if forest.is_empty() {
			return false;
		}
		self.paste_node_forest(&forest, "Duplicate")
	}

	/// Shared paste/duplicate body: instantiate a `copy_nodes` forest, select
	/// the new roots, and journal the scene change.
	fn paste_node_forest(&mut self, forest: &[SceneNode], label: &'static str) -> bool {
		let before_clip = self
			.view
			.asset
			.animation()
			.has_clips()
			.then(|| self.view.playback.active_clip());
		let before_snapshot = self.view.asset.skeleton_animation_snapshot();
		let expanded = self.expanded_by_id();
		let roots = self.view.asset.paste_nodes(forest);
		if roots.is_empty() {
			return false;
		}
		let scene = self.view.asset.scene();
		let root_ids: Vec<SceneNodeId> = roots.iter().map(|&i| scene.nodes[i].id).collect();
		self.cancel_tool();
		self.hovered_node = None;
		self.marquee_hovered.clear();
		self.rebuild_rows(&expanded, &root_ids);
		self.imgui_timeline.borrow_mut().invalidate_keyframe_cache();
		self.view.dirty = true;

		let after_snapshot = self.view.asset.skeleton_animation_snapshot();
		self.record_edit(
			label,
			false,
			JournalKind::SceneAnimation,
			JournalValue::SceneAnimation(Box::new((before_snapshot, before_clip))),
			JournalValue::SceneAnimation(Box::new((after_snapshot, before_clip))),
		);
		true
	}

	/// Create a new root group (`group1`, `group2`, …). When nodes are selected,
	/// groups the top-level selected nodes under the new root while preserving
	/// their world transforms, with full Undo/Redo journaling (`Ctrl+G`).
	pub(super) fn group_selected_nodes(&mut self) -> bool {
		let before_clip = self
			.view
			.asset
			.animation()
			.has_clips()
			.then(|| self.view.playback.active_clip());
		let before_snapshot = self.view.asset.skeleton_animation_snapshot();
		let mut expanded = self.expanded_by_id();
		let selected = self.selected.nodes().to_vec();
		let group_name = self.next_group_name();
		let Ok(group_idx) = self.view.asset.group_nodes(&group_name, &selected) else {
			return false;
		};
		let Some(group_id) = self.view.asset.scene().nodes.get(group_idx).map(|n| n.id) else {
			return false;
		};
		expanded.insert(group_id, true);
		// The group lands at the selection's level — expand its ancestors so
		// it is not hidden under a collapsed parent.
		{
			let nodes = &self.view.asset.scene().nodes;
			let mut cursor = nodes[group_idx].parent;
			while cursor.0 != 0 {
				expanded.insert(cursor, true);
				cursor = nodes
					.iter()
					.find(|n| n.id == cursor)
					.map_or(SceneNodeId(0), |n| n.parent);
			}
		}
		self.cancel_tool();
		self.hovered_node = None;
		self.marquee_hovered.clear();
		self.rebuild_rows(&expanded, &[group_id]);
		self.imgui_timeline.borrow_mut().invalidate_keyframe_cache();
		self.view.dirty = true;

		let after_snapshot = self.view.asset.skeleton_animation_snapshot();
		self.record_edit(
			"Group",
			false,
			JournalKind::SceneAnimation,
			JournalValue::SceneAnimation(Box::new((before_snapshot, before_clip))),
			JournalValue::SceneAnimation(Box::new((after_snapshot, before_clip))),
		);
		true
	}

	fn next_group_name(&self) -> String {
		self.next_numbered_name("group")
	}

	fn next_numbered_name(&self, stem: &str) -> String {
		let cur_ns = self.view.asset.current_namespace();
		let existing: HashSet<&str> = self
			.view
			.asset
			.scene()
			.nodes
			.iter()
			.map(|n| n.name.as_str())
			.collect();
		for n in 1usize.. {
			let candidate = join_namespace(cur_ns, &format!("{stem}{n}"));
			if !existing.contains(candidate.as_str()) {
				return candidate;
			}
		}
		join_namespace(cur_ns, &format!("{stem}1"))
	}

	/// Build a live status snapshot for the Maya-style Shelf panel.
	pub(super) fn shelf_status(&self) -> ShelfStatus {
		let (level_active, can_save) = self
			.level_stage
			.as_ref()
			.map_or((false, true), |stage| (true, stage.is_writable()));
		ShelfStatus {
			has_selection: !self.selected.nodes().is_empty(),
			level_active,
			can_save,
			gi_on: self.view.post.world_gi || self.view.post.indirect_lighting,
			shadows_on: self.view.studio.shadows,
			ao_on: self.view.post.ambient_occlusion,
			post_fx_on: self.view.post.enabled,
			joints_on: self.view.xray_joints,
			joint_axes_on: self.view.show_joint_axes,
			playing: self.view.playback.is_playing(),
			has_clips: self.view.asset.animation().has_clips(),
			env_selected: self.selected.includes(ViewportEntry::Studio),
			renderer_selected: self.selected.includes(ViewportEntry::Renderer),
		}
	}

	/// Create a procedural polygon primitive mesh node at `transform` with full
	/// Undo/Redo journaling, Outliner selection, and lazy GPU upload.
	pub(super) fn create_mesh_primitive(
		&mut self,
		stem: &str,
		label: &str,
		mesh: oa::render::MeshData,
		transform: Transform,
	) -> bool {
		let before_clip = self
			.view
			.asset
			.animation()
			.has_clips()
			.then(|| self.view.playback.active_clip());
		let before_snapshot = self.view.asset.skeleton_animation_snapshot();
		let expanded = self.expanded_by_id();
		let name = self.next_numbered_name(stem);
		let node_idx = self.view.asset.add_mesh_node(&name, mesh, transform);
		let Some(node_id) = self.view.asset.scene().nodes.get(node_idx).map(|n| n.id) else {
			return false;
		};
		self.cancel_tool();
		self.hovered_node = None;
		self.marquee_hovered.clear();
		self.rebuild_rows(&expanded, &[node_id]);
		self.imgui_timeline.borrow_mut().invalidate_keyframe_cache();
		self.view.mark_asset_geometry_changed();
		let after_snapshot = self.view.asset.skeleton_animation_snapshot();
		self.record_edit(
			label,
			false,
			JournalKind::SceneAnimation,
			JournalValue::SceneAnimation(Box::new((before_snapshot, before_clip))),
			JournalValue::SceneAnimation(Box::new((after_snapshot, before_clip))),
		);
		true
	}

	/// Create a scene-authored light node (Directional, Point, or Spot) with full
	/// Undo/Redo journaling and Outliner selection.
	pub(super) fn create_scene_light(
		&mut self,
		stem: &str,
		label: &str,
		mut light: SceneLight,
		transform: Transform,
	) -> bool {
		let before_clip = self
			.view
			.asset
			.animation()
			.has_clips()
			.then(|| self.view.playback.active_clip());
		let before_snapshot = self.view.asset.skeleton_animation_snapshot();
		let expanded = self.expanded_by_id();
		let name = self.next_numbered_name(stem);
		match &mut light {
			SceneLight::Distant { name: l_name, .. }
			| SceneLight::Dome { name: l_name, .. }
			| SceneLight::Point { name: l_name, .. }
			| SceneLight::Spot { name: l_name, .. } => *l_name = name.clone(),
		}
		let node_idx = self.view.asset.add_light_node(&name, light, transform);
		let Some(node_id) = self.view.asset.scene().nodes.get(node_idx).map(|n| n.id) else {
			return false;
		};
		self.cancel_tool();
		self.hovered_node = None;
		self.marquee_hovered.clear();
		self.rebuild_rows(&expanded, &[node_id]);
		self.imgui_timeline.borrow_mut().invalidate_keyframe_cache();
		self.view.mark_asset_geometry_changed();
		let after_snapshot = self.view.asset.skeleton_animation_snapshot();
		self.record_edit(
			label,
			false,
			JournalKind::SceneAnimation,
			JournalValue::SceneAnimation(Box::new((before_snapshot, before_clip))),
			JournalValue::SceneAnimation(Box::new((after_snapshot, before_clip))),
		);
		true
	}

	/// Create a physical 35mm perspective scene camera node with full Undo/Redo
	/// journaling and Outliner selection.
	pub(super) fn create_scene_camera(&mut self) -> bool {
		let before_clip = self
			.view
			.asset
			.animation()
			.has_clips()
			.then(|| self.view.playback.active_clip());
		let before_snapshot = self.view.asset.skeleton_animation_snapshot();
		let expanded = self.expanded_by_id();
		let name = self.next_numbered_name("camera");
		let camera = SceneCamera {
			node: SceneNodeId(0),
			name: name.clone(),
			projection: SceneProjection::Perspective,
			focal_length_mm: 35.0,
			sensor_width_mm: 36.0,
			sensor_height_mm: 24.0,
			clip_near: 0.1,
			clip_far: 1000.0,
		};
		let mut tr = Transform::new();
		tr.set_position(Vec3 {
			x: 0.0,
			y: 1.5,
			z: 4.0,
		});
		let node_idx = self.view.asset.add_camera_node(&name, camera, tr);
		let Some(node_id) = self.view.asset.scene().nodes.get(node_idx).map(|n| n.id) else {
			return false;
		};
		self.cancel_tool();
		self.hovered_node = None;
		self.marquee_hovered.clear();
		self.rebuild_rows(&expanded, &[node_id]);
		self.imgui_timeline.borrow_mut().invalidate_keyframe_cache();
		self.view.mark_asset_geometry_changed();
		let after_snapshot = self.view.asset.skeleton_animation_snapshot();
		self.record_edit(
			"Create Camera",
			false,
			JournalKind::SceneAnimation,
			JournalValue::SceneAnimation(Box::new((before_snapshot, before_clip))),
			JournalValue::SceneAnimation(Box::new((after_snapshot, before_clip))),
		);
		true
	}

	/// Execute one action clicked from the Maya-style Shelf panel.
	pub(super) fn execute_shelf_command(&mut self, cmd: ShelfCommand) {
		match cmd {
			ShelfCommand::CreateSphere => {
				if let Ok(mesh) = create_sphere(0.5, 16, 24) {
					let mut tr = Transform::new();
					tr.set_position(Vec3 {
						x: 0.0,
						y: 0.5,
						z: 0.0,
					});
					self.create_mesh_primitive("pSphere", "Create Sphere", mesh, tr);
				}
			}
			ShelfCommand::CreateCube => {
				if let Ok(mesh) = create_poly_cube(1.0) {
					let mut tr = Transform::new();
					tr.set_position(Vec3 {
						x: 0.0,
						y: 0.5,
						z: 0.0,
					});
					self.create_mesh_primitive("pCube", "Create Cube", mesh, tr);
				}
			}
			ShelfCommand::CreateCylinder => {
				if let Ok(mesh) = create_cylinder(0.5, 1.0, 24) {
					let mut tr = Transform::new();
					tr.set_position(Vec3 {
						x: 0.0,
						y: 0.5,
						z: 0.0,
					});
					self.create_mesh_primitive("pCylinder", "Create Cylinder", mesh, tr);
				}
			}
			ShelfCommand::CreateCone => {
				if let Ok(mesh) = create_cone(0.5, 1.0, 24) {
					let mut tr = Transform::new();
					tr.set_position(Vec3 {
						x: 0.0,
						y: 0.5,
						z: 0.0,
					});
					self.create_mesh_primitive("pCone", "Create Cone", mesh, tr);
				}
			}
			ShelfCommand::CreateTorus => {
				if let Ok(mesh) = create_torus(0.5, 0.2, 24, 16) {
					let mut tr = Transform::new();
					tr.set_position(Vec3 {
						x: 0.0,
						y: 0.2,
						z: 0.0,
					});
					self.create_mesh_primitive("pTorus", "Create Torus", mesh, tr);
				}
			}
			ShelfCommand::CreatePlane => {
				if let Ok(mesh) = create_plane(2.0, 2.0, 4, 4) {
					self.create_mesh_primitive("pPlane", "Create Plane", mesh, Transform::new());
				}
			}
			ShelfCommand::Group => {
				self.group_selected_nodes();
			}
			ShelfCommand::Duplicate => {
				self.duplicate_selected_nodes();
			}
			ShelfCommand::Delete => {
				self.delete_selected_nodes();
			}
			ShelfCommand::CreateDirectionalLight => {
				let mut tr = Transform::new();
				tr.set_position(Vec3 {
					x: 0.0,
					y: 3.0,
					z: 0.0,
				});
				tr.set_rotation_degrees(
					Vec3 {
						x: -45.0,
						y: 30.0,
						z: 0.0,
					},
					RotationOrder::Xyz,
				);
				self.create_scene_light(
					"directionalLight",
					"Create Directional Light",
					SceneLight::Distant {
						node: SceneNodeId(0),
						name: String::new(),
						color: [1.0, 0.98, 0.95],
						intensity: 3.0,
					},
					tr,
				);
			}
			ShelfCommand::CreatePointLight => {
				let mut tr = Transform::new();
				tr.set_position(Vec3 {
					x: 0.0,
					y: 2.0,
					z: 0.0,
				});
				self.create_scene_light(
					"pointLight",
					"Create Point Light",
					SceneLight::Point {
						node: SceneNodeId(0),
						name: String::new(),
						color: [1.0, 0.96, 0.90],
						intensity: 10.0,
						radius: 0.0,
					},
					tr,
				);
			}
			ShelfCommand::CreateSpotLight => {
				let mut tr = Transform::new();
				tr.set_position(Vec3 {
					x: 0.0,
					y: 3.0,
					z: 2.0,
				});
				tr.set_rotation_degrees(
					Vec3 {
						x: -45.0,
						y: 0.0,
						z: 0.0,
					},
					RotationOrder::Xyz,
				);
				self.create_scene_light(
					"spotLight",
					"Create Spot Light",
					SceneLight::Spot {
						node: SceneNodeId(0),
						name: String::new(),
						color: [1.0, 0.97, 0.92],
						intensity: 25.0,
						radius: 0.0,
						cone_inner_rad: 25.0_f32.to_radians(),
						cone_outer_rad: 40.0_f32.to_radians(),
					},
					tr,
				);
			}
			ShelfCommand::CreateCamera => {
				self.create_scene_camera();
			}
			ShelfCommand::SelectEnvironment => {
				self.selected = ModelSelection::viewport_only(ViewportEntry::Studio);
				self.pending_focus_panel = Some(PANEL_PROPERTIES);
			}
			ShelfCommand::SelectRenderer => {
				self.selected = ModelSelection::viewport_only(ViewportEntry::Renderer);
				self.pending_focus_panel = Some(PANEL_PROPERTIES);
			}
			ShelfCommand::ToggleGlobalIllumination => {
				let before = self.view.post;
				let enable = !(self.view.post.world_gi || self.view.post.indirect_lighting);
				self.view.post.world_gi = enable;
				self.view.post.indirect_lighting = enable;
				self.view.dirty = true;
				self.record_edit(
					"Global Illumination",
					false,
					JournalKind::Post,
					JournalValue::Post(before),
					JournalValue::Post(self.view.post),
				);
			}
			ShelfCommand::ToggleShadows => {
				let before = Box::new(self.view.studio.clone());
				self.view.studio.shadows = !self.view.studio.shadows;
				self.view.dirty = true;
				self.record_edit(
					"Shadows",
					false,
					JournalKind::Studio,
					JournalValue::Studio(before),
					JournalValue::Studio(Box::new(self.view.studio.clone())),
				);
			}
			ShelfCommand::ToggleAmbientOcclusion => {
				let before = self.view.post;
				self.view.post.ambient_occlusion = !self.view.post.ambient_occlusion;
				self.view.dirty = true;
				self.record_edit(
					"Ambient Occlusion",
					false,
					JournalKind::Post,
					JournalValue::Post(before),
					JournalValue::Post(self.view.post),
				);
			}
			ShelfCommand::TogglePostFx => {
				let before = self.view.post;
				self.view.post.enabled = !self.view.post.enabled;
				self.view.dirty = true;
				self.record_edit(
					"Post FX",
					false,
					JournalKind::Post,
					JournalValue::Post(before),
					JournalValue::Post(self.view.post),
				);
			}
			ShelfCommand::ToggleJoints => {
				self.view.xray_joints = !self.view.xray_joints;
				self.view.dirty = true;
			}
			ShelfCommand::ToggleJointAxes => {
				self.view.show_joint_axes = !self.view.show_joint_axes;
				self.view.dirty = true;
			}
			ShelfCommand::TogglePlayback => {
				if self.view.asset.animation().has_clips() {
					self.view.playback.toggle_play();
					if !self.view.playback.is_playing() {
						self.view.evaluate_current_animation();
					}
					self.view.dirty = true;
				}
			}
			ShelfCommand::PrevFrame => {
				if self.view.asset.animation().has_clips() {
					self.view.playback.step_backward();
					self.view.evaluate_current_animation();
					self.view.dirty = true;
				}
			}
			ShelfCommand::NextFrame => {
				if self.view.asset.animation().has_clips() {
					self.view.playback.step_forward();
					self.view.evaluate_current_animation();
					self.view.dirty = true;
				}
			}
			ShelfCommand::FocusAnilm => self.pending_focus_panel = Some(PANEL_ANILM),
			ShelfCommand::FocusTimeline => self.pending_focus_panel = Some(PANEL_TIMELINE),
			ShelfCommand::FocusStage => self.pending_focus_panel = Some(PANEL_STAGE),
			ShelfCommand::FocusNamespaces => self.pending_focus_panel = Some(PANEL_NAMESPACES),
			ShelfCommand::NewScene => self.pending_menu_actions.new_scene = true,
			ShelfCommand::OpenFile => self.pending_menu_actions.open_file = true,
			ShelfCommand::ImportFile => self.pending_menu_actions.import_file = true,
			ShelfCommand::SaveScene => self.pending_menu_actions.save_scene = true,
		}
	}

	/// Create a new Maya namespace under `parent_ns` with Undo/Redo journaling.
	pub(super) fn create_namespace(&mut self, parent_ns: &str, name: &str) -> Result<String> {
		let before_clip = self
			.view
			.asset
			.animation()
			.has_clips()
			.then(|| self.view.playback.active_clip());
		let before_snapshot = self.view.asset.skeleton_animation_snapshot();
		let created = self.view.asset.create_namespace(parent_ns, name)?;
		let after_snapshot = self.view.asset.skeleton_animation_snapshot();
		self.record_edit(
			"New Namespace",
			false,
			JournalKind::SceneAnimation,
			JournalValue::SceneAnimation(Box::new((before_snapshot, before_clip))),
			JournalValue::SceneAnimation(Box::new((after_snapshot, before_clip))),
		);
		self.view.dirty = true;
		Ok(created)
	}

	/// Switch Maya's active current namespace (`""` for root `:`).
	pub(super) fn set_current_namespace(&mut self, ns: &str) -> Result<()> {
		self.view.asset.set_current_namespace(ns)?;
		self.view.dirty = true;
		Ok(())
	}

	/// Rename a non-root namespace across all nodes, skeletons, joints, and clips (undoable).
	pub(super) fn rename_namespace(&mut self, old_ns: &str, new_short_name: &str) -> Result<String> {
		let before_clip = self
			.view
			.asset
			.animation()
			.has_clips()
			.then(|| self.view.playback.active_clip());
		let before_snapshot = self.view.asset.skeleton_animation_snapshot();
		let renamed = self.view.asset.rename_namespace(old_ns, new_short_name)?;
		let after_snapshot = self.view.asset.skeleton_animation_snapshot();
		self.record_edit(
			"Rename Namespace",
			false,
			JournalKind::SceneAnimation,
			JournalValue::SceneAnimation(Box::new((before_snapshot, before_clip))),
			JournalValue::SceneAnimation(Box::new((after_snapshot, before_clip))),
		);
		self.view.dirty = true;
		Ok(renamed)
	}

	/// Move currently selected nodes (and owning skeleton rigs) into `target_ns` (undoable).
	pub(super) fn move_selected_to_namespace(&mut self, target_ns: &str) -> Result<usize> {
		let selected = self.selected.nodes().to_vec();
		if selected.is_empty() {
			return Ok(0);
		}
		let before_clip = self
			.view
			.asset
			.animation()
			.has_clips()
			.then(|| self.view.playback.active_clip());
		let before_snapshot = self.view.asset.skeleton_animation_snapshot();
		let moved = self
			.view
			.asset
			.move_nodes_to_namespace(&selected, target_ns)?;
		if moved > 0 {
			let after_snapshot = self.view.asset.skeleton_animation_snapshot();
			self.record_edit(
				"Move to Namespace",
				false,
				JournalKind::SceneAnimation,
				JournalValue::SceneAnimation(Box::new((before_snapshot, before_clip))),
				JournalValue::SceneAnimation(Box::new((after_snapshot, before_clip))),
			);
			self.view.dirty = true;
		}
		Ok(moved)
	}

	/// Delete a non-root namespace using Maya's MergeWithRoot / MergeWithParent / DeleteContents (undoable).
	pub(super) fn delete_namespace(&mut self, ns: &str, mode: NamespaceDeleteMode) -> Result<usize> {
		let before_clip = self
			.view
			.asset
			.animation()
			.has_clips()
			.then(|| self.view.playback.active_clip());
		let before_snapshot = self.view.asset.skeleton_animation_snapshot();
		let expanded = self.expanded_by_id();
		let selected_ids = self.selected_node_ids();
		let affected = self.view.asset.delete_namespace(ns, mode)?;
		self.cancel_tool();
		self.last_anilm_skeleton = self
			.last_anilm_skeleton
			.filter(|&idx| idx < self.view.asset.animation().skeletons.len());
		self.rebuild_rows(&expanded, &selected_ids);
		self.imgui_timeline.borrow_mut().invalidate_keyframe_cache();
		let after_clip = if self.view.asset.animation().has_clips() {
			let clamped = before_clip
				.unwrap_or(0)
				.min(self.view.asset.animation().clips.len().saturating_sub(1));
			self.view.sync_playback_range_from_scene(clamped);
			self.view.evaluate_current_animation();
			Some(clamped)
		} else {
			self.view.playback.set_playing(false);
			None
		};
		self.view.xray_joints = self.view.asset.animation().has_skeletons();
		self.view.dirty = true;

		let after_snapshot = self.view.asset.skeleton_animation_snapshot();
		self.record_edit(
			"Delete Namespace",
			false,
			JournalKind::SceneAnimation,
			JournalValue::SceneAnimation(Box::new((before_snapshot, before_clip))),
			JournalValue::SceneAnimation(Box::new((after_snapshot, after_clip))),
		);
		Ok(affected)
	}

	/// Select every scene node inside `ns` (recursively when `recursive` is true).
	pub(super) fn select_namespace_contents(&mut self, ns: &str, recursive: bool) -> usize {
		let target = ns.trim_matches(':');
		let hits: Vec<usize> = self
			.view
			.asset
			.scene()
			.nodes
			.iter()
			.enumerate()
			.filter(|(_, n)| {
				let node_ns = split_namespace(&n.name).0;
				if recursive {
					namespace_is_same_or_descendant(node_ns, target)
				} else {
					node_ns == target
				}
			})
			.map(|(i, _)| i)
			.collect();
		self.selected.apply_nodes(&hits, SelectionOp::Replace);
		if let Some(&first) = hits.first() {
			self.expand_ancestors(first);
		}
		self.view.dirty = true;
		hits.len()
	}

	/// Drain completed off-thread AniLM jobs and apply them to the live scene.
	pub(super) fn poll_anilm(&mut self) {
		let Some(outcome) = self.anilm_client.poll() else {
			return;
		};
		match outcome {
			Ok(artifact) => match self.apply_anilm_artifact(artifact) {
				Ok(summary) => {
					self
						.imgui_anilm
						.borrow_mut()
						.set_status(summary, StatusTone::Success);
				}
				Err(err) => {
					self
						.imgui_anilm
						.borrow_mut()
						.set_status(format!("Apply failed: {err}"), StatusTone::Error);
				}
			},
			Err(message) => {
				let tone = if message == "Cancelled" {
					StatusTone::Muted
				} else {
					StatusTone::Error
				};
				self.imgui_anilm.borrow_mut().set_status(message, tone);
			}
		}
	}

	/// Apply one generated AniLM motion clip onto either a new skeleton rig or
	/// the existing compatible skeleton, journaling an exact Undo/Redo entry.
	pub(super) fn apply_anilm_artifact(&mut self, artifact: AnilmArtifact) -> Result<String> {
		let frame_count = artifact.frames.local_frames.len();
		let before_clip = self
			.view
			.asset
			.animation()
			.has_clips()
			.then(|| self.view.playback.active_clip());
		let before_snapshot = self.view.asset.skeleton_animation_snapshot();
		let expanded = self.expanded_by_id();
		let short_clip_name = anilm_clip_name(&artifact.prompt);

		let target_existing = if artifact.new_skeleton {
			None
		} else {
			self.find_existing_cmp_skeleton(&artifact.frames, &short_clip_name)
		};

		let (rig_label, skel_idx, clip_idx, new_root_node) =
			if let Some((skel_idx, clip)) = target_existing {
				let clip_idx = self.view.asset.replace_skeleton_clip(skel_idx, clip)?;
				let label = self
					.view
					.asset
					.animation()
					.skeletons
					.get(skel_idx)
					.map(|s| s.skeleton.name().to_owned())
					.unwrap_or_else(|| format!("Skeleton_{skel_idx}"));
				(label, skel_idx, clip_idx, None)
			} else {
				let ns = self.next_anilm_namespace();
				let rig_name = join_namespace(&ns, "rig");
				let full_clip_name = join_namespace(&ns, &short_clip_name);
				let (skeleton, clip) =
					build_cmp_skeleton_and_clip(&rig_name, &full_clip_name, &artifact.frames)?;
				let (root_idx, skel_idx, clip_idx) = self
					.view
					.asset
					.append_skeleton_clip(&rig_name, skeleton, clip)?;
				(rig_name, skel_idx, clip_idx, Some(root_idx))
			};

		self.last_anilm_skeleton = Some(skel_idx);
		let selected_ids = if let Some(root_idx) = new_root_node {
			vec![self.view.asset.scene().nodes[root_idx].id]
		} else {
			self.selected_node_ids()
		};
		self.rebuild_rows(&expanded, &selected_ids);
		self.view.xray_joints = true;
		self.imgui_timeline.borrow_mut().invalidate_keyframe_cache();
		self.view.select_skeleton_clip(skel_idx, Some(clip_idx));
		self.view.playback.jump_to_start();
		self.view.evaluate_current_animation();
		self.view.playback.set_playing(true);
		if let Some(skel_bounds) = self.view.asset.animation().skeleton_bounds() {
			if self.view.asset.scene().meshes.is_empty() {
				self.view.bounds = skel_bounds;
			} else {
				self.view.bounds.expand(skel_bounds);
			}
		}
		self.view.dirty = true;

		let after_snapshot = self.view.asset.skeleton_animation_snapshot();
		self.record_edit(
			"AniLM Generate",
			false,
			JournalKind::SceneAnimation,
			JournalValue::SceneAnimation(Box::new((before_snapshot, before_clip))),
			JournalValue::SceneAnimation(Box::new((after_snapshot, Some(clip_idx)))),
		);

		Ok(format!(
			"{frame_count} frames · {:.2}s · {rig_label}",
			artifact.elapsed_secs
		))
	}

	fn find_existing_cmp_skeleton(
		&self,
		frames: &crate::anilm::CmpMotionFrames,
		short_clip_name: &str,
	) -> Option<(usize, oa::AnimationClip)> {
		let anim = self.view.asset.animation();
		let mut candidates = Vec::new();
		if let Some(node_idx) = self.selected.node()
			&& let Some(node) = self.view.asset.scene().nodes.get(node_idx)
		{
			if let Some((skel_idx, _)) = anim.joint_for_node(node.id) {
				candidates.push(skel_idx);
			} else if let Some(skel_idx) = anim
				.skeletons
				.iter()
				.position(|s| s.root_node == Some(node_idx))
			{
				candidates.push(skel_idx);
			}
		}
		if let Some(last) = self.last_anilm_skeleton
			&& !candidates.contains(&last)
		{
			candidates.push(last);
		}
		for idx in (0..anim.skeletons.len()).rev() {
			if !candidates.contains(&idx) {
				candidates.push(idx);
			}
		}
		for skel_idx in candidates {
			if let Some(entry) = anim.skeletons.get(skel_idx) {
				let (skel_ns, _) = split_namespace(entry.skeleton.name());
				let clip_name = join_namespace(skel_ns, short_clip_name);
				if let Some(clip) = build_cmp_clip_for_skeleton(&entry.skeleton, &clip_name, frames) {
					return Some((skel_idx, clip));
				}
			}
		}
		None
	}

	/// Pick the Maya namespace for a newly generated AniLM skeleton rig:
	/// reuses the active non-root current namespace if it does not yet contain
	/// a `rig` node, otherwise allocates `anim1`, `anim2`, … cleanly.
	fn next_anilm_namespace(&self) -> String {
		let cur_ns = self.view.asset.current_namespace();
		if !cur_ns.is_empty() {
			let candidate_rig = join_namespace(cur_ns, "rig");
			let rig_taken = self
				.view
				.asset
				.scene()
				.nodes
				.iter()
				.any(|n| n.name == candidate_rig);
			if !rig_taken {
				return cur_ns.to_owned();
			}
		}
		self.view.asset.next_available_namespace("", "anim")
	}
}

fn anilm_clip_name(prompt: &str) -> String {
	let trimmed = prompt.trim().replace(':', " ");
	let mut short: String = trimmed.chars().take(32).collect();
	if trimmed.chars().count() > 32 {
		short.push('…');
	}
	if short.is_empty() {
		"clip".to_owned()
	} else {
		short
	}
}

impl WorkspaceItem for ViewportItem {
	fn id(&self) -> &str {
		PANEL_VIEWPORT
	}

	fn title(&self) -> &str {
		"Viewport"
	}

	fn closable(&self) -> bool {
		true
	}

	fn render(&mut self, ui: &mut Ui<'_>, outer: PixelRect) -> Result<()> {
		ui.rect(outer, oa::Color::new_from_u32(0x1F1F_1FFF), 0.0)?;
		let pad = (4.0 * ui.content_scale().max(0.5)).round() as i32;
		let rect = if outer.w > (pad * 2) as u32 && outer.h > (pad * 2) as u32 {
			PixelRect::new(
				outer.x + pad,
				outer.y + pad,
				outer.w - (pad * 2) as u32,
				outer.h - (pad * 2) as u32,
			)
		} else {
			outer
		};
		self.rect = rect;
		let mut shared = self.shared.borrow_mut();
		shared.view.viewport_rect = rect;
		shared.view.draw_background(ui, rect)?;
		let shared = &mut *shared;
		let model = shared.view.image();
		let post = shared.view.post;
		let studio_before = shared.view.studio.clone();
		let camera_active = shared.selected.includes(ViewportEntry::Camera);
		let grid_on = shared.view.show_grid;
		let use_all_lights = shared
			.view
			.studio
			.use_all_lights
			.unwrap_or(shared.view.display_mode == SceneDisplayMode::Rendered);
		let shadows_on = shared.view.studio.shadows;
		let isolate_enabled = !shared.selected.nodes().is_empty() || shared.isolate_selection;
		let isolate_on = shared.isolate_selection && !shared.selected.nodes().is_empty();
		let has_skeletons = shared.view.asset.animation().has_skeletons();
		let joints_on = shared.view.xray_joints;
		let gpu_skeleton = shared
			.view
			.frame()
			.is_some_and(oa::render::RenderFrame::has_gpu_overlay);
		let skeleton_overlay = (has_skeletons && !gpu_skeleton).then(|| {
			let mut opts = skeleton_display_options(&shared.view);
			opts.selected_nodes = shared.selected.nodes();
			opts.primary_node = shared.selected.node();
			opts.hovered_node = shared.hovered_node;
			opts.show_joint_axes = shared.view.show_joint_axes;
			(shared.view.asset.animation(), opts)
		});
		let active_tool = shared.active_tool;
		let marquee_rect = shared.marquee.and_then(MarqueeDrag::rect);
		let screen_percentage = shared.view.screen_percentage;
		let show_fps = shared.show_fps;
		let camera = &shared.view.orbit.camera;
		let tool_overlay = shared.transform_tool.as_deref_mut().map(|tool| {
			(
				tool,
				ModelToolView {
					mode: active_tool,
					scene: shared.view.asset.scene(),
					selected: shared.selected.nodes(),
					camera,
					rect,
					scale: ui.content_scale(),
				},
			)
		});
		let action = shared.imgui.draw(
			ui,
			rect,
			model,
			shared.view.display_mode,
			&post,
			shared.view.resolved_exposure,
			camera_active,
			grid_on,
			use_all_lights,
			shadows_on,
			isolate_on,
			isolate_enabled,
			joints_on,
			shared.view.backface_culling,
			has_skeletons,
			skeleton_overlay,
			active_tool,
			&shared.dof_picker,
			marquee_rect,
			tool_overlay,
			screen_percentage,
			show_fps,
			shared.view.dirty,
			camera,
		)?;
		if action.joints && has_skeletons {
			shared.view.xray_joints = !shared.view.xray_joints;
			shared.view.dirty = true;
		}
		if action.backface_culling {
			shared.view.backface_culling = !shared.view.backface_culling;
			shared.view.dirty = true;
		}
		if action.camera {
			let had_nodes = !shared.selected.nodes().is_empty();
			shared.selected = ModelSelection::viewport_only(ViewportEntry::Camera);
			if had_nodes {
				shared.view.dirty = true;
			}
		}
		if let Some(tool) = action.tool {
			shared.toggle_tool(tool);
		}
		if action.grid {
			shared.view.show_grid = !shared.view.show_grid;
			shared.view.grid_toggle_pending = true;
			shared.view.dirty = true;
		}
		if action.use_all_lights {
			shared.view.studio.use_all_lights = Some(!use_all_lights);
			shared.record_studio_change("Use All Lights", studio_before.clone(), false);
		}
		if action.shadows {
			shared.view.studio.shadows = !shadows_on;
			shared.record_studio_change("Shadows", studio_before, false);
		}
		if action.isolate_selection {
			shared.isolate_selection = !shared.isolate_selection;
			shared.view.dirty = true;
		}
		if let Some(sp) = action.screen_percentage {
			let clamped = sp.clamp(SCREEN_PERCENTAGE_MIN, SCREEN_PERCENTAGE_MAX);
			if shared.view.screen_percentage != clamped {
				shared.view.screen_percentage = clamped;
				shared.view.dirty = true;
			}
		}
		if let Some(mode) = action.display_mode {
			shared.view.set_display_mode(mode);
		}
		if action.global_illumination {
			let next = !(post.world_gi || post.indirect_lighting);
			shared.view.post.world_gi = next;
			shared.view.post.indirect_lighting = next;
		}
		if action.anti_aliasing {
			shared.view.toggle_anti_aliasing();
		}
		if action.ambient_occlusion {
			shared.view.post.ambient_occlusion = !post.ambient_occlusion;
		}
		if action.depth_of_field {
			shared.view.post.depth_of_field = !post.depth_of_field;
		}
		if action.ssr {
			shared.view.post.ssr = !post.ssr;
		}
		if action.post_fx {
			shared.view.post.enabled = !post.enabled;
		}
		if action.tone_mapping {
			shared.view.post.tone_mapping = !post.tone_mapping;
		}
		if let Some(mode) = action.tone_mapping_mode {
			shared.view.post.tone_mapping_mode = mode;
		}
		if let Some(exposure) = action.exposure {
			shared.view.post.exposure = exposure;
		}
		if let Some(auto) = action.exposure_auto {
			shared.view.post.exposure_auto = auto;
		}
		if !shared.imgui.owns_press() && !shared.imgui_properties.borrow().owns_press() {
			shared.end_edit_merge();
		}
		if shared.view.post != post {
			shared.view.dirty = true;
			shared.record_edit(
				if action.exposure.is_some() {
					"Exposure"
				} else if action.global_illumination {
					"Global Illumination"
				} else if action.depth_of_field {
					"Depth of Field"
				} else if action.ssr {
					"Screen-Space Reflections"
				} else if action.tone_mapping_mode.is_some() {
					"Tone Mapping"
				} else {
					"Post"
				},
				action.exposure.is_some() && action.exposure_merging,
				JournalKind::Post,
				JournalValue::Post(post),
				JournalValue::Post(shared.view.post),
			);
		}
		Ok(())
	}

	fn on_event(&mut self, event: &InputEvent) -> Result<()> {
		let mut shared = self.shared.borrow_mut();
		let permit = shared.permit_start;
		let scale = shared.imgui.last_scale.max(0.5);
		let camera_idle =
			!shared.view.orbit.is_dragging() && shared.marquee.is_none() && !shared.tool_is_dragging();
		if shared.imgui.route_button(event, camera_idle && permit) {
			let nav_actions = shared.imgui.drain_camera_actions();
			if !nav_actions.is_empty() {
				let vh = self.rect.h.max(1) as f32;
				for action in nav_actions {
					shared.view.orbit.apply_camera_action(action, vh);
				}
				shared.view.dirty = true;
			}
			return Ok(());
		}

		let inside_viewport = self.rect.contains(event.mouse_x, event.mouse_y);
		let blocked_by_chrome = shared
			.imgui
			.blocks_viewport_pointer(event.mouse_x, event.mouse_y);
		let pos = [event.mouse_x, event.mouse_y];
		if permit
			&& inside_viewport
			&& !blocked_by_chrome
			&& camera_idle
			&& shared.dof_picker.wants_press(event)
		{
			shared.pick_focus(self.rect, pos);
			return Ok(());
		}

		// Active 3D Transform Gizmo drag handling (highest priority while dragging).
		if shared.tool_is_dragging() {
			match event.kind {
				InputEventKind::MouseMove => {
					let updates = shared
						.with_transform_tool(self.rect, scale, |tool, view| tool.update_drag(view, pos))
						.unwrap_or_default();
					let mut any_moved = false;
					for (id, transform) in updates {
						if let Some(index) = shared.node_index(id)
							&& let Some(node) = shared.view.asset.node_mut(index)
						{
							node.local_transform = transform;
							any_moved = true;
						}
					}
					if any_moved {
						shared.view.asset.sync_skeletons_from_scene();
						shared.view.dirty = true;
					}
					return Ok(());
				}
				InputEventKind::MouseUp if event.button == 1 => {
					let commit = shared
						.with_transform_tool(self.rect, scale, |tool, view| tool.end_drag(view.scene))
						.flatten();
					if let Some(commit) = commit {
						shared.refresh_row_bounds();
						// Staged nodes write their local transform back into
						// the level layer; plain nodes go to the edit journal.
						let has_stage = shared.level_stage.is_some();
						let mut staged = Vec::new();
						let mut journaled = Vec::new();
						for (id, before, after) in commit.changes {
							match has_stage
								.then(|| {
									shared
										.node_index(id)
										.and_then(|index| shared.stage_path_for_node(index))
								})
								.flatten()
							{
								Some(path) => staged.push((path, after)),
								None => journaled.push((id, before, after)),
							}
						}
						if !staged.is_empty() {
							shared.set_stage_transforms(&staged)?;
						}
						if let [(id, undo, redo)] = journaled.as_slice() {
							shared.record_edit(
								commit.label,
								false,
								JournalKind::Transform(*id),
								JournalValue::Transform(Box::new(*undo)),
								JournalValue::Transform(Box::new(*redo)),
							);
						} else if !journaled.is_empty() {
							let (undo, redo) = journaled
								.into_iter()
								.map(|(id, before, after)| ((id, before), (id, after)))
								.unzip();
							shared.record_edit(
								commit.label,
								false,
								JournalKind::MultiTransform,
								JournalValue::MultiTransform(undo),
								JournalValue::MultiTransform(redo),
							);
						}
						shared.view.dirty = true;
					}
					return Ok(());
				}
				InputEventKind::MouseDown | InputEventKind::MouseUp | InputEventKind::MouseScroll => {
					return Ok(());
				}
				_ => {}
			}
		}

		let navigating = shared.active_tool == ViewportTool::Navigate;
		let edit_press = event.kind == InputEventKind::MouseDown
			&& event.button == 1
			&& permit
			&& inside_viewport
			&& !blocked_by_chrome
			&& !navigating
			&& !event.alt()
			&& camera_idle;
		// Handles get first refusal, followed by direct Move on a joint or mesh.
		if edit_press && shared.active_tool.is_transform() {
			let mut captured = shared
				.with_transform_tool(self.rect, scale, |tool, view| {
					tool.begin_drag(view, pos, false)
				})
				.unwrap_or(false);
			if !captured
				&& shared.active_tool == ViewportTool::Translate
				&& !event.ctrl()
				&& !event.shift()
				&& let Some(node) = pick_viewport_node_or_joint(&shared, self.rect, scale, pos[0], pos[1])
			{
				if !shared.selected.nodes().contains(&node) {
					shared.selected = ModelSelection::node_list(vec![node]);
					shared.view.dirty = true;
				}
				captured = shared
					.with_transform_tool(self.rect, scale, |tool, view| {
						tool.begin_drag(view, pos, true)
					})
					.unwrap_or(false);
			}
			if captured {
				if shared.view.playback.is_playing() {
					shared.view.playback.set_playing(false);
					shared.view.dirty = true;
				}
				if shared.hovered_node.take().is_some() {
					shared.view.dirty = true;
				}
				return Ok(());
			}
		}

		// Plain left-drag in an edit mode gives the selection box the gesture.
		match event.kind {
			InputEventKind::MouseDown if edit_press => {
				shared.marquee = Some(MarqueeDrag {
					start: [event.mouse_x, event.mouse_y],
					current: [event.mouse_x, event.mouse_y],
					modifiers: event.modifiers,
					dragged: false,
				});
				shared.marquee_hovered.clear();
				return Ok(());
			}
			InputEventKind::MouseMove if shared.marquee.is_some() => {
				if let Some(mut drag) = shared.marquee {
					drag.current = [event.mouse_x, event.mouse_y];
					let dist =
						(drag.current[0] - drag.start[0]).abs() + (drag.current[1] - drag.start[1]).abs();
					if dist >= CLICK_DRAG_MAX {
						drag.dragged = true;
					}
					shared.marquee = Some(drag);
					if let Some(mrect) = drag.rect() {
						let hits = pick_nodes_and_joints_in_rect(&shared.view, &shared.rows, self.rect, mrect);
						if hits != shared.marquee_hovered {
							shared.marquee_hovered = hits;
							shared.view.dirty = true;
						}
					}
				}
				return Ok(());
			}
			InputEventKind::MouseUp if event.button == 1 && shared.marquee.is_some() => {
				let drag = shared.marquee.take().unwrap();
				let mods = drag.modifiers | event.modifiers;
				let op = SelectionOp::from_bits(mods);
				let prev = shared.selected.clone();
				if let Some(mrect) = drag.rect() {
					let hits = pick_nodes_and_joints_in_rect(&shared.view, &shared.rows, self.rect, mrect);
					shared.selected.apply_nodes(&hits, op);
				} else if inside_viewport {
					let hit =
						pick_viewport_node_or_joint(&shared, self.rect, scale, event.mouse_x, event.mouse_y);
					match hit {
						Some(node) => shared.selected.apply_nodes(&[node], op),
						None => shared.selected.apply_nodes(&[], op),
					}
				}
				let had_marquee_hover = !shared.marquee_hovered.is_empty();
				shared.marquee_hovered.clear();
				if shared.selected != prev || had_marquee_hover {
					shared.view.dirty = true;
				}
				return Ok(());
			}
			InputEventKind::MouseDown | InputEventKind::MouseUp | InputEventKind::MouseScroll
				if shared.marquee.is_some() =>
			{
				return Ok(());
			}
			InputEventKind::MouseLeave => {
				shared.with_transform_tool(self.rect, scale, |tool, view| tool.hover(view, None));
				if shared.hovered_node.take().is_some() {
					shared.view.dirty = true;
				}
			}
			_ => {}
		}

		// Navigation mode waives the Alt requirement while retaining the preset's buttons and axes.
		let gesture = if navigating || event.alt() {
			shared
				.view
				.orbit
				.navigation()
				.gesture(event.button, event.modifiers | INPUT_MOD_ALT)
		} else {
			None
		};
		if shared.view.orbit.handle_with_gesture(
			event,
			self.rect,
			permit && !blocked_by_chrome,
			gesture,
		) {
			shared.view.dirty = true;
			if shared.hovered_node.take().is_some() {
				shared.view.dirty = true;
			}
		}

		shared.view.orbit.take_click();

		// Live gizmo handle hover + viewport mesh pre-highlight on idle pointer move.
		if event.kind == InputEventKind::MouseMove
			&& !shared.view.orbit.is_dragging()
			&& shared.marquee.is_none()
		{
			let over_scene = inside_viewport
				&& !blocked_by_chrome
				&& permit
				&& !shared.dof_picker.is_armed()
				&& !navigating
				&& !event.alt();
			let tool_pos = (over_scene && shared.active_tool.is_transform()).then_some(pos);
			let tool_hovered = shared
				.with_transform_tool(self.rect, scale, |tool, view| tool.hover(view, tool_pos))
				.unwrap_or(false);
			if !over_scene || tool_hovered {
				if shared.hovered_node.take().is_some() {
					shared.view.dirty = true;
				}
			} else {
				let now = Instant::now();
				let due = shared
					.last_hover_pick
					.is_none_or(|t| now.saturating_duration_since(t).as_millis() >= 20);
				if due {
					shared.last_hover_pick = Some(now);
					let hit =
						pick_viewport_node_or_joint(&shared, self.rect, scale, event.mouse_x, event.mouse_y);
					if hit != shared.hovered_node {
						shared.hovered_node = hit;
						shared.view.dirty = true;
					}
				}
			}
		}

		Ok(())
	}
}

impl WorkspaceItem for OutlinerItem {
	fn id(&self) -> &str {
		PANEL_OUTLINER
	}

	fn title(&self) -> &str {
		"Outliner"
	}

	fn closable(&self) -> bool {
		true
	}

	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		let mut shared = self.shared.borrow_mut();
		let outliner = shared.imgui_outliner.clone();
		outliner.borrow_mut().draw(&mut shared, ui, rect)
	}
}

impl WorkspaceItem for PropertiesItem {
	fn id(&self) -> &str {
		PANEL_PROPERTIES
	}

	fn title(&self) -> &str {
		"Properties"
	}

	fn closable(&self) -> bool {
		true
	}

	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		let mut shared = self.shared.borrow_mut();
		let props = shared.imgui_properties.clone();
		props.borrow_mut().draw(&mut shared, ui, rect)
	}
}

impl WorkspaceItem for AnilmItem {
	fn id(&self) -> &str {
		PANEL_ANILM
	}

	fn title(&self) -> &str {
		"AniLM"
	}

	fn closable(&self) -> bool {
		true
	}

	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		let mut shared = self.shared.borrow_mut();
		let panel = shared.imgui_anilm.clone();
		panel.borrow_mut().draw(&mut shared, ui, rect)
	}
}

impl WorkspaceItem for NamespaceItem {
	fn id(&self) -> &str {
		PANEL_NAMESPACES
	}

	fn title(&self) -> &str {
		"Namespaces"
	}

	fn closable(&self) -> bool {
		true
	}

	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		let mut shared = self.shared.borrow_mut();
		let panel = shared.imgui_namespaces.clone();
		panel.borrow_mut().draw(&mut shared, ui, rect)
	}
}

struct ShelfItem {
	shared: Rc<RefCell<EditorState>>,
}

impl WorkspaceItem for NodeEditorItem {
	fn id(&self) -> &str {
		PANEL_NODE_EDITOR
	}

	fn title(&self) -> &str {
		"Node Editor"
	}

	fn closable(&self) -> bool {
		true
	}

	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		let mut shared = self.shared.borrow_mut();
		let pane = shared.imgui_node_editor.clone();
		pane.borrow_mut().draw(ui, rect, &mut shared)
	}
}

impl WorkspaceItem for ShelfItem {
	fn id(&self) -> &str {
		PANEL_SHELF
	}

	fn title(&self) -> &str {
		"Shelf"
	}

	fn closable(&self) -> bool {
		true
	}

	fn min_content_height(&self) -> f32 {
		self
			.shared
			.borrow()
			.imgui_shelf
			.borrow()
			.min_content_height()
	}

	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		let (shelf, status) = {
			let shared = self.shared.borrow();
			(shared.imgui_shelf.clone(), shared.shelf_status())
		};
		let triggered = shelf.borrow_mut().draw(ui, rect, status)?;
		if let Some(cmd) = triggered {
			self.shared.borrow_mut().execute_shelf_command(cmd);
		}
		Ok(())
	}
}

impl WorkspaceItem for TimelineItem {
	fn id(&self) -> &str {
		PANEL_TIMELINE
	}

	fn title(&self) -> &str {
		"Timeline"
	}

	fn closable(&self) -> bool {
		true
	}

	fn min_content_height(&self) -> f32 {
		// Transport (22) + gap (4) + Frame Ruler min (22) + gap (4) + Range Slider (22) + padding (12)
		// = 86px minimum content (92px with clean breathing room, so neither frames nor range bar ever contract).
		92.0
	}

	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		let mut shared = self.shared.borrow_mut();
		let timeline = shared.imgui_timeline.clone();
		timeline.borrow_mut().draw(ui, rect, &mut shared)
	}
}

/// Row icon and kind label for a scene node.
pub(super) fn node_icon(
	node: &SceneNode,
	has_children: bool,
	stage_root: bool,
) -> (UiIcon, &'static str) {
	if stage_root {
		(UiIcon::Stage, "stage")
	} else if node.mesh != Default::default() {
		(UiIcon::Mesh, "mesh")
	} else if has_children {
		(UiIcon::Group, "group")
	} else {
		(UiIcon::Node, "transform")
	}
}

/// Outliner row label — the node name or a positional fallback.
pub(super) fn node_label(node: &SceneNode, index: usize) -> String {
	if node.name.is_empty() {
		format!("node {}", index + 1)
	} else {
		node.name.clone()
	}
}

/// Row indices in depth-first order, honoring collapsed ancestors.
/// Rank of `target` within its parent's children once `dragged` is
/// removed — the insertion index for a drop before `target`.
fn sibling_position(rows: &[NodeRow], target: usize, dragged: usize) -> usize {
	let parent = rows[target].parent;
	rows[..target]
		.iter()
		.enumerate()
		.filter(|(i, row)| *i != dragged && row.parent == parent)
		.count()
}

pub(super) fn outliner_rows(rows: &[NodeRow]) -> Vec<usize> {
	// Build a linear children adjacency list once so tree flattening is O(N)
	// rather than scanning the entire scene for every expanded parent.
	let mut children: Vec<Vec<usize>> = vec![Vec::new(); rows.len()];
	let mut roots: Vec<usize> = Vec::new();
	for (index, row) in rows.iter().enumerate() {
		match row.parent {
			Some(parent) if parent < rows.len() => children[parent].push(index),
			_ => roots.push(index),
		}
	}
	let mut emitted = Vec::with_capacity(rows.len());
	let mut stack: Vec<usize> = roots.into_iter().rev().collect();
	while let Some(index) = stack.pop() {
		emitted.push(index);
		if rows[index].expanded && !children[index].is_empty() {
			stack.extend(children[index].iter().copied().rev());
		}
	}
	emitted
}

pub(super) fn scene_rows(scene: &Scene) -> Vec<NodeRow> {
	scene_node_info(scene)
		.into_iter()
		.map(|node| NodeRow {
			parent: node.parent,
			depth: node.depth,
			bounds: node.bounds,
			has_children: node.has_children,
			expanded: true,
		})
		.collect()
}
fn expand(bounds: &mut Option<Aabb>, other: Aabb) {
	bounds.get_or_insert(other).expand(other);
}

fn skeleton_display_options(view: &ModelView) -> SkeletonDisplayOptions<'_> {
	let mut opts = SkeletonDisplayOptions::new();
	opts.xray = view.xray_joints;
	opts
}

fn pick_viewport_node_or_joint(
	state: &EditorState,
	rect: PixelRect,
	scale: f32,
	x: f32,
	y: f32,
) -> Option<usize> {
	let view = &state.view;
	let mut opts = skeleton_display_options(view);
	opts.selected_nodes = state.selected.nodes();
	opts.hovered_node = state.hovered_node;
	if view.asset.animation().has_skeletons()
		&& let Some(joint_node) = pick_skeleton_joint(
			view.asset.animation(),
			&view.orbit.camera,
			rect,
			scale,
			[x, y],
			opts,
			|mut node| loop {
				if !view
					.asset
					.scene()
					.nodes
					.get(node)
					.is_some_and(|n| n.visible)
				{
					return false;
				}
				let Some(parent) = state.rows.get(node).and_then(|row| row.parent) else {
					return true;
				};
				node = parent;
			},
		) {
		return Some(joint_node);
	}
	if let Some(frame) = view.frame()
		&& rect.w > 0
		&& rect.h > 0
		&& rect.contains(x, y)
	{
		let u = (x - rect.x as f32) / rect.w as f32;
		let v = (y - rect.y as f32) / rect.h as f32;
		if let Ok(Some(hit)) = frame.try_pick_node_at(u, v) {
			return hit;
		}
	}
	pick_viewport_node(view.asset.scene(), &view.orbit.camera, rect, x, y)
}

fn pick_viewport_node(
	scene: &Scene,
	camera: &Camera,
	rect: PixelRect,
	x: f32,
	y: f32,
) -> Option<usize> {
	let ray = tool::viewport_ray(camera, rect, [x, y])?;
	pick_node(scene, ray, oa::vlm::INVERSE_TOLERANCE).map(|hit| hit.node)
}

/// Set each node's local transform pivot to its rest-pose object center while
/// preserving its initial world pose, so Rotate and Scale pivot around the
/// object's visual center without mutating `Translation`.
fn initialize_object_center_pivots(asset: &mut SceneModel, rows: &[NodeRow]) {
	let worlds: Vec<Mat4> = {
		let nodes = &asset.scene().nodes;
		let mut worlds = Vec::with_capacity(nodes.len());
		for (index, node) in nodes.iter().enumerate() {
			let parent_world = rows
				.get(index)
				.and_then(|row| row.parent)
				.map_or_else(Mat4::identity, |p| worlds[p]);
			worlds.push(node.local_transform.get_matrix() * parent_world);
		}
		worlds
	};
	for (index, row) in rows.iter().enumerate() {
		let Some(bounds) = row.bounds else {
			continue;
		};
		let Some(world_inv) = worlds[index].try_inverse(oa::vlm::INVERSE_TOLERANCE) else {
			continue;
		};
		let local_pivot = world_inv.transform_point(bounds.center());
		if local_pivot.is_finite()
			&& let Some(node) = asset.node_mut(index)
		{
			node
				.local_transform
				.set_pivot_preserving_matrix(local_pivot);
		}
	}
}

/// Project a point through `mvp` (row-vector convention) into viewport pixel coordinates.
fn project_to_viewport(p: Vec3, mvp: &Mat4, rect: PixelRect) -> Option<[f32; 2]> {
	let m = &mvp.m;
	let cx = p.x * m[0][0] + p.y * m[1][0] + p.z * m[2][0] + m[3][0];
	let cy = p.x * m[0][1] + p.y * m[1][1] + p.z * m[2][1] + m[3][1];
	let cz = p.x * m[0][2] + p.y * m[1][2] + p.z * m[2][2] + m[3][2];
	let cw = p.x * m[0][3] + p.y * m[1][3] + p.z * m[2][3] + m[3][3];
	if !cw.is_finite() || cw <= 1e-5 {
		return None;
	}
	let inv_w = 1.0 / cw;
	let ndc_x = cx * inv_w;
	let ndc_y = cy * inv_w;
	let ndc_z = cz * inv_w;
	if !ndc_x.is_finite() || !ndc_y.is_finite() || !(0.0..=1.0).contains(&ndc_z) {
		return None;
	}
	Some([
		rect.x as f32 + (ndc_x * 0.5 + 0.5) * rect.w as f32,
		rect.y as f32 + (ndc_y * 0.5 + 0.5) * rect.h as f32,
	])
}

/// Box-select meshes and joints in the full rig overlay. Without the overlay,
/// joints are still available for individual picks.
pub(super) fn pick_nodes_and_joints_in_rect(
	view: &ModelView,
	rows: &[NodeRow],
	rect: PixelRect,
	marquee: imgui::Rect,
) -> Vec<usize> {
	let scene = view.asset.scene();
	let mut hits = if let Some(frame) = view.frame()
		&& rect.w > 0
		&& rect.h > 0
		&& marquee.width() > 0.0
		&& marquee.height() > 0.0
		&& let Ok(Some(gpu_hits)) = frame.try_pick_nodes_in_rect(
			(marquee.min()[0] - rect.x as f32) / rect.w as f32,
			(marquee.min()[1] - rect.y as f32) / rect.h as f32,
			(marquee.max()[0] - rect.x as f32) / rect.w as f32,
			(marquee.max()[1] - rect.y as f32) / rect.h as f32,
		) {
		gpu_hits
	} else {
		pick_nodes_in_rect(scene, rows, &view.orbit.camera, rect, marquee)
	};
	if !view.asset.animation().has_skeletons()
		|| rect.w == 0
		|| rect.h == 0
		|| marquee.width() <= 0.0
		|| marquee.height() <= 0.0
	{
		return hits;
	}
	let mut inherited_visible = Vec::with_capacity(scene.nodes.len());
	for (index, node) in scene.nodes.iter().enumerate() {
		let parent = rows.get(index).and_then(|row| row.parent);
		let visible = node.visible && parent.is_none_or(|p| inherited_visible[p]);
		inherited_visible.push(visible);
	}
	let vp = view.orbit.camera.get_view_projection_matrix();
	let animation = view.asset.animation();
	for (skel_idx, skel_entry) in animation.skeletons.iter().enumerate() {
		let worlds = animation.skeleton_world_matrices(skel_idx);
		for (j_idx, &node_opt) in skel_entry.joint_nodes.iter().enumerate() {
			let Some(node_idx) = node_opt else {
				continue;
			};
			if !inherited_visible.get(node_idx).copied().unwrap_or(false) {
				continue;
			}
			let Some(world) = worlds.get(j_idx) else {
				continue;
			};
			if let Some(screen) = project_to_viewport(world.translation_part(), &vp, rect)
				&& marquee.contains(screen)
				&& !hits.contains(&node_idx)
			{
				hits.push(node_idx);
			}
		}
		// Bone diamonds count toward the driving parent joint's footprint: the
		// projected pyramid silhouette (base square + tip) must overlap the marquee.
		for edge in skel_entry.skeleton.bone_edges() {
			let (p_idx, c_idx) = (edge.parent as usize, edge.child as usize);
			let (Some(&p_world), Some(&c_world)) = (worlds.get(p_idx), worlds.get(c_idx)) else {
				continue;
			};
			let Some(parent_node) = skel_entry.joint_nodes.get(p_idx).copied().flatten() else {
				continue;
			};
			if !inherited_visible.get(parent_node).copied().unwrap_or(false)
				|| hits.contains(&parent_node)
			{
				continue;
			}
			let p_pos = p_world.translation_part();
			let c_pos = c_world.translation_part();
			let diff = c_pos - p_pos;
			let len = diff.length();
			let r_p = skel_entry
				.joint_display_radii
				.get(p_idx)
				.copied()
				.unwrap_or(0.015);
			let r_c = skel_entry
				.joint_display_radii
				.get(c_idx)
				.copied()
				.unwrap_or(0.015);
			if !len.is_finite() || len <= r_p + r_c + 1.0e-5 {
				continue;
			}
			let dir = diff * (1.0 / len);
			// Any perpendicular basis works — the pyramid base is a square of
			// half-width `r_p`, so its pick footprint is rotation-invariant.
			let ref_axis = if dir.y.abs() < 0.9 {
				Vec3 {
					x: 0.0,
					y: 1.0,
					z: 0.0,
				}
			} else {
				Vec3 {
					x: 1.0,
					y: 0.0,
					z: 0.0,
				}
			};
			let Some(u) = dir.cross(ref_axis).try_normalized() else {
				continue;
			};
			let Some(v) = dir.cross(u).try_normalized() else {
				continue;
			};
			let base = p_pos + dir * r_p;
			let tip = c_pos - dir * r_c;
			let pts_w = [
				tip,
				base + u * r_p,
				base + v * r_p,
				base - u * r_p,
				base - v * r_p,
			];
			let mut pts = [None; 5];
			for (slot, w) in pts.iter_mut().zip(pts_w) {
				*slot = project_to_viewport(w, &vp, rect);
			}
			if pts.iter().flatten().any(|&s| marquee.contains(s)) {
				hits.push(parent_node);
				continue;
			}
			// Side facets + base cap cover the whole projected silhouette.
			let tris = [
				(1, 2, 0),
				(2, 3, 0),
				(3, 4, 0),
				(4, 1, 0),
				(1, 3, 2),
				(1, 4, 3),
			];
			let hit = tris.iter().any(|&(a, b, c)| {
				matches!((pts[a], pts[b], pts[c]), (Some(p0), Some(p1), Some(p2))
					if triangle_intersects_rect(p0, p1, p2, marquee))
			});
			if hit {
				hits.push(parent_node);
			}
		}
	}
	hits
}

/// Return every visible mesh node whose projected geometry intersects `marquee`.
pub(super) fn pick_nodes_in_rect(
	scene: &Scene,
	rows: &[NodeRow],
	camera: &Camera,
	rect: PixelRect,
	marquee: imgui::Rect,
) -> Vec<usize> {
	if rect.w == 0 || rect.h == 0 || marquee.width() <= 0.0 || marquee.height() <= 0.0 {
		return Vec::new();
	}
	let vp = camera.get_view_projection_matrix();
	let mesh_by_id: HashMap<_, _> = scene
		.meshes
		.iter()
		.map(|mesh| (mesh.id, &mesh.data))
		.collect();
	let mut inherited_visible = Vec::with_capacity(scene.nodes.len());
	let mut worlds = Vec::with_capacity(scene.nodes.len());
	let mut hits = Vec::new();
	for (index, node) in scene.nodes.iter().enumerate() {
		let parent = rows.get(index).and_then(|row| row.parent);
		let visible = node.visible && parent.is_none_or(|p| inherited_visible[p]);
		inherited_visible.push(visible);
		let world =
			node.local_transform.get_matrix() * parent.map_or_else(Mat4::identity, |p| worlds[p]);
		worlds.push(world);
		if !visible || node.mesh.0 == 0 {
			continue;
		}
		let Some(mesh) = mesh_by_id.get(&node.mesh) else {
			continue;
		};
		// Broad-phase: project world AABB corners.
		let world_bounds = mesh.bounds.transformed(world);
		let corners = [
			Vec3 {
				x: world_bounds.min.x,
				y: world_bounds.min.y,
				z: world_bounds.min.z,
			},
			Vec3 {
				x: world_bounds.max.x,
				y: world_bounds.min.y,
				z: world_bounds.min.z,
			},
			Vec3 {
				x: world_bounds.min.x,
				y: world_bounds.max.y,
				z: world_bounds.min.z,
			},
			Vec3 {
				x: world_bounds.max.x,
				y: world_bounds.max.y,
				z: world_bounds.min.z,
			},
			Vec3 {
				x: world_bounds.min.x,
				y: world_bounds.min.y,
				z: world_bounds.max.z,
			},
			Vec3 {
				x: world_bounds.max.x,
				y: world_bounds.min.y,
				z: world_bounds.max.z,
			},
			Vec3 {
				x: world_bounds.min.x,
				y: world_bounds.max.y,
				z: world_bounds.max.z,
			},
			Vec3 {
				x: world_bounds.max.x,
				y: world_bounds.max.y,
				z: world_bounds.max.z,
			},
		];
		let mut min_x = f32::INFINITY;
		let mut min_y = f32::INFINITY;
		let mut max_x = f32::NEG_INFINITY;
		let mut max_y = f32::NEG_INFINITY;
		let mut in_front = 0usize;
		for corner in corners {
			if let Some([sx, sy]) = project_to_viewport(corner, &vp, rect) {
				in_front += 1;
				min_x = min_x.min(sx);
				min_y = min_y.min(sy);
				max_x = max_x.max(sx);
				max_y = max_y.max(sy);
			}
		}
		if in_front == 0 {
			continue;
		}
		if in_front == 8
			&& (max_x < marquee.min()[0]
				|| min_x > marquee.max()[0]
				|| max_y < marquee.min()[1]
				|| min_y > marquee.max()[1])
		{
			continue;
		}

		// Exact pass: vertex-in-rect first, then triangle-vs-rect intersection.
		let mvp = world * vp;
		let mut projected: Vec<Option<[f32; 2]>> = Vec::with_capacity(mesh.vertices.len());
		let mut matched = false;
		for vertex in &mesh.vertices {
			let p = project_to_viewport(vertex.position, &mvp, rect);
			if let Some(pt) = p
				&& marquee.contains(pt)
			{
				matched = true;
				break;
			}
			projected.push(p);
		}
		if !matched {
			for tri in mesh.indices.as_chunks::<3>().0 {
				let (Some(p0), Some(p1), Some(p2)) = (
					projected[tri[0] as usize],
					projected[tri[1] as usize],
					projected[tri[2] as usize],
				) else {
					continue;
				};
				if triangle_intersects_rect(p0, p1, p2, marquee) {
					matched = true;
					break;
				}
			}
		}
		if matched {
			hits.push(index);
		}
	}
	hits
}

fn triangle_intersects_rect(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], rect: imgui::Rect) -> bool {
	let min_x = p0[0].min(p1[0]).min(p2[0]);
	let max_x = p0[0].max(p1[0]).max(p2[0]);
	let min_y = p0[1].min(p1[1]).min(p2[1]);
	let max_y = p0[1].max(p1[1]).max(p2[1]);
	if max_x < rect.min()[0]
		|| min_x > rect.max()[0]
		|| max_y < rect.min()[1]
		|| min_y > rect.max()[1]
	{
		return false;
	}
	let corners = [
		[rect.min()[0], rect.min()[1]],
		[rect.max()[0], rect.min()[1]],
		[rect.max()[0], rect.max()[1]],
		[rect.min()[0], rect.max()[1]],
	];
	if corners.iter().any(|&c| point_in_triangle_2d(c, p0, p1, p2)) {
		return true;
	}
	let tri_edges = [(p0, p1), (p1, p2), (p2, p0)];
	let rect_edges = [
		(corners[0], corners[1]),
		(corners[1], corners[2]),
		(corners[2], corners[3]),
		(corners[3], corners[0]),
	];
	for (a, b) in tri_edges {
		for (c, d) in rect_edges {
			if segments_intersect_2d(a, b, c, d) {
				return true;
			}
		}
	}
	false
}

fn cross_2d(o: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
	(a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn point_in_triangle_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
	let d1 = cross_2d(p, a, b);
	let d2 = cross_2d(p, b, c);
	let d3 = cross_2d(p, c, a);
	let has_neg = (d1 < 0.0) || (d2 < 0.0) || (d3 < 0.0);
	let has_pos = (d1 > 0.0) || (d2 > 0.0) || (d3 > 0.0);
	!(has_neg && has_pos)
}

fn segments_intersect_2d(a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2]) -> bool {
	let d1 = cross_2d(c, d, a);
	let d2 = cross_2d(c, d, b);
	let d3 = cross_2d(a, b, c);
	let d4 = cross_2d(a, b, d);
	if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
		&& ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
	{
		return true;
	}
	let on_seg = |p: [f32; 2], q: [f32; 2], r: [f32; 2]| {
		r[0] >= p[0].min(q[0])
			&& r[0] <= p[0].max(q[0])
			&& r[1] >= p[1].min(q[1])
			&& r[1] <= p[1].max(q[1])
	};
	(d1 == 0.0 && on_seg(c, d, a))
		|| (d2 == 0.0 && on_seg(c, d, b))
		|| (d3 == 0.0 && on_seg(a, b, c))
		|| (d4 == 0.0 && on_seg(a, b, d))
}

/// Find the leaf containing `anchor_id` and split it along `direction` at `ratio`,
/// placing a new leaf with `new_id` either first (`new_first == true`) or second.
fn split_tab_node(
	node: &mut WorkspaceNode,
	anchor_id: &str,
	direction: UiDirection,
	ratio: f32,
	new_id: &str,
	new_first: bool,
) -> bool {
	match node {
		WorkspaceNode::Tabs { tabs, .. } => {
			if !tabs.iter().any(|t| t == anchor_id) {
				return false;
			}
			let existing = std::mem::replace(node, WorkspaceNode::tabs(&[]));
			let added = WorkspaceNode::tabs(&[new_id]);
			*node = if new_first {
				WorkspaceNode::split(direction, ratio, added, existing)
			} else {
				WorkspaceNode::split(direction, ratio, existing, added)
			};
			true
		}
		WorkspaceNode::Split { first, second, .. } => {
			split_tab_node(first, anchor_id, direction, ratio, new_id, new_first)
				|| split_tab_node(second, anchor_id, direction, ratio, new_id, new_first)
		}
	}
}
