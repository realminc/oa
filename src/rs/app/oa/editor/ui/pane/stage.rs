//! Docked authoring controls for the root USD layer.

use std::{
	collections::HashSet,
	path::{Path, PathBuf},
	sync::mpsc::{Receiver, TryRecvError},
};

use oa::{
	InputEvent, InputEventKind, Result,
	ui::{
		PixelRect, Ui,
		imgui::{
			BakedFont, Context, Display, Font, Frame, Rect, SelectableFlags, Style, TextFieldStyle,
			WidgetTextInput,
		},
	},
	usd::{UsdLayer, UsdValue},
};

use crate::editor::{
	controller::EditorState,
	stage::{LevelStage, SublayerEdit},
};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum View {
	#[default]
	Layers,
	Assembly,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
	New,
	Sublayer,
	Group,
	Reference,
	Export,
	SaveAs,
}

enum Action {
	Browse,
	Create,
	Save,
	SaveAs,
	Refresh,
	Export,
	Add(bool),
	LoadSublayer,
	MoveSublayer(usize, usize),
	RemoveSublayer(usize),
	Select(String),
	History(bool),
}

pub(in crate::editor) struct StagePane {
	context: Context,
	font: Option<BakedFont>,
	input: WidgetTextInput,
	rect: PixelRect,
	pressed: bool,
	controls: StageControls,
}

#[derive(Default)]
struct StageControls {
	new_file: String,
	open_picker: Option<Receiver<Result<Option<PathBuf>>>>,
	name: String,
	asset: String,
	target: String,
	path: String,
	status: String,
	export_file: String,
	save_file: String,
	view: View,
	form: Option<Form>,
	options: bool,
	sublayer: String,
	selected_layer: Option<String>,
	collapsed: HashSet<String>,
}

impl StagePane {
	pub(in crate::editor) fn new() -> Self {
		Self {
			context: Context::new("Stage"),
			font: None,
			input: WidgetTextInput::default(),
			rect: PixelRect::default(),
			pressed: false,
			controls: StageControls::default(),
		}
	}

	pub(in crate::editor) fn owns_press(&self) -> bool {
		self.pressed
	}

	pub(in crate::editor) fn blur(&mut self) {
		self.input.blur(&mut self.context);
		self.pressed = false;
	}

	pub(in crate::editor) fn pointer(&mut self, event: &InputEvent, permit: bool) {
		let pos = [event.mouse_x, event.mouse_y];
		let inside = self.rect.contains(pos[0], pos[1]);
		match event.kind {
			InputEventKind::MouseMove if inside || self.pressed => {
				self.input.sync_modifiers(&mut self.context, event);
				self.context.pointer_position(pos);
			}
			InputEventKind::MouseMove => self.context.pointer_position([f32::NEG_INFINITY; 2]),
			InputEventKind::MouseDown if event.button == 1 && inside && permit => {
				self.context.pointer_position(pos);
				self.input.press(&mut self.context, event);
				self.pressed = true;
			}
			InputEventKind::MouseDown if event.button == 1 && !inside => self.blur(),
			InputEventKind::MouseUp if event.button == 1 && self.pressed => {
				self.context.pointer_position(pos);
				self.context.left_button(false);
				self.pressed = false;
			}
			InputEventKind::MouseScroll if inside && permit => {
				self.context.pointer_position(pos);
				self.context.mouse_wheel([event.scroll_x, event.scroll_y]);
			}
			InputEventKind::WindowBlur => self.blur(),
			_ => {}
		}
	}

	pub(in crate::editor) fn text_event(
		&mut self,
		event: &InputEvent,
		clipboard: impl FnOnce() -> Option<String>,
	) -> bool {
		self.input.handle(&mut self.context, event, true, clipboard)
	}

	pub(in crate::editor) fn take_clipboard_write(&mut self) -> Option<String> {
		self.context.take_clipboard_write()
	}

	pub(in crate::editor) fn history(
		&mut self,
		shared: &mut EditorState,
		runtime: &oa::Runtime,
		redo: bool,
	) {
		if let Err(error) = self.controls.apply(shared, runtime, Action::History(redo)) {
			self.controls.status = error.to_string();
		}
	}

	pub(in crate::editor) fn draw(
		&mut self,
		shared: &mut EditorState,
		ui: &mut Ui<'_>,
		rect: PixelRect,
	) -> Result<()> {
		self.rect = rect;
		let Some([width, height]) = ui.compose_extent() else {
			return Ok(());
		};
		self.controls.poll_open_picker(shared, ui.runtime());
		let scale = ui.content_scale().max(0.5);
		let size = (13.0 * scale).round();
		let font_owner = ui.imgui_font(&mut self.font, size)?;
		let font = font_owner.font();
		let style = Style::dark_modern().scaled(scale);
		self.context.set_style(style.clone());
		self.context.set_font_size(size);
		self
			.context
			.set_scrollbar_style(Some(oa::ui::imgui::ScrollbarStyle {
				white: font.white_texel(),
				bg: style.colors.window_bg,
				grab: style.colors.frame_bg,
				grab_hovered: style.colors.button_hovered,
				grab_active: style.colors.button_active,
				size: 10.0 * scale,
				padding: 2.0 * scale,
				grab_min: 16.0 * scale,
				scroll_by_page: false,
				gap: 2.0 * scale,
				show_arrows: false,
				vertical_top_inset: 0.0,
			}));
		let display = Display {
			origin: [0.0; 2],
			size: [width as f32, height as f32],
			framebuffer_scale: [1.0; 2],
		};
		let clip = Rect::new(
			[rect.x as f32, rect.y as f32],
			[
				(rect.x as f32) + rect.w as f32,
				(rect.y as f32) + rect.h as f32,
			],
		);
		let mut frame = self.context.frame(display, clip);
		frame.filled_rect(clip, font.white_texel(), style.colors.window_bg);
		let action = self.controls.draw(
			&mut frame,
			shared.level_stage.as_ref(),
			font,
			size,
			clip,
			scale,
		);
		ui.draw_imgui(frame, |id| font_owner.resolve(id))?;
		self.input.finish_frame(&self.context, ui, scale);
		if let Some(action) = action {
			let result = if matches!(action, Action::Browse) {
				self.controls.request_open_picker(shared, ui)
			} else {
				self.controls.apply(shared, ui.runtime(), action)
			};
			if let Err(error) = result {
				self.controls.status = error.to_string();
			}
		}
		Ok(())
	}
}

impl StageControls {
	fn request_open_picker(&mut self, shared: &EditorState, ui: &mut Ui<'_>) -> Result<()> {
		Self::check_replace_stage(shared)?;
		let directory = shared
			.level_stage
			.as_ref()
			.and_then(|stage| stage.path().parent())
			.map(Path::to_path_buf);
		self.open_picker = Some(ui.request_open_file_picker(
			"USD files (*.usd, *.usda, *.usdc, *.usdz)",
			"usd;usda;usdc;usdz",
			directory,
		)?);
		self.form = None;
		self.status.clear();
		Ok(())
	}

	fn poll_open_picker(&mut self, shared: &mut EditorState, runtime: &oa::Runtime) {
		let Some(picker) = &self.open_picker else {
			return;
		};
		let result = match picker.try_recv() {
			Ok(result) => result,
			Err(TryRecvError::Empty) => return,
			Err(TryRecvError::Disconnected) => Err(oa::Error::failed_precondition(
				"The file picker did not return a result",
			)),
		};
		self.open_picker = None;
		if let Err(error) = result.and_then(|path| {
			if let Some(path) = path {
				let level = LevelStage::open(&path, false)?;
				self.replace_stage(shared, runtime, level)?;
			}
			Ok(())
		}) {
			self.status = error.to_string();
		}
	}

	fn draw(
		&mut self,
		frame: &mut Frame<'_>,
		stage: Option<&LevelStage>,
		font: &Font,
		size: f32,
		clip: Rect,
		scale: f32,
	) -> Option<Action> {
		let colors = frame.style().colors.clone();
		let pad = 6.0 * scale;
		let origin = [clip.min()[0] + pad, clip.min()[1] + pad];
		let mut action = None;
		frame.set_layout(origin, [pad / 2.0, pad / 2.0]);
		frame.set_cursor(origin);
		let dirty = stage.is_some_and(LevelStage::is_dirty);
		let writable = stage.is_some_and(LevelStage::is_writable);
		let (save_label, save_enabled) = match stage {
			None => ("Save", false),
			Some(_) if writable => (if dirty { "Save (1)" } else { "Save" }, dirty),
			Some(_) => ("Save As…", true),
		};
		match button_row(
			frame,
			font,
			size,
			[
				("New", true),
				("Open", self.open_picker.is_none()),
				(save_label, save_enabled),
				("Options", stage.is_some()),
			],
		) {
			Some(0) => self.toggle_form(Form::New),
			Some(1) => action = Some(Action::Browse),
			Some(2) => {
				if stage.is_some() && !writable {
					if stage.is_some_and(LevelStage::is_package) {
						self.toggle_form(Form::Export);
					} else {
						self.toggle_form(Form::SaveAs);
					}
				} else {
					action = Some(Action::Save);
				}
			}
			Some(3) => self.options = !self.options,
			_ => {}
		}
		if let Some(stage) = stage {
			let name = stage
				.path()
				.file_name()
				.unwrap_or(stage.path().as_os_str())
				.to_string_lossy();
			let marker = if stage.is_writable() {
				"Edit target:"
			} else {
				"Read only:"
			};
			line(frame, font, size, &format!("{marker}  {name}"), false);
			let [x, y] = frame.cursor();
			let tab_width = (frame.content_region_avail()[0] * 0.5 - pad * 0.5).max(1.0);
			for (i, (label, view)) in [("Layers", View::Layers), ("Assembly", View::Assembly)]
				.into_iter()
				.enumerate()
			{
				frame.set_cursor([x + i as f32 * tab_width, y]);
				if frame.selectable(
					label,
					self.view == view,
					SelectableFlags::NONE,
					[tab_width, size * 1.65],
					font,
					size,
				) {
					self.set_view(view);
				}
			}
		}
		let body_origin = frame.cursor();
		let footer = if self.status.is_empty() {
			0.0
		} else {
			size * 1.65 + pad
		};
		frame.with_child(
			if self.view == View::Layers {
				"##stage_layers"
			} else {
				"##stage_assembly"
			},
			[
				(clip.width() - 2.0 * pad).max(1.0),
				(clip.max()[1] - body_origin[1] - pad - footer).max(1.0),
			],
			|frame| {
				frame.set_layout(body_origin, [pad / 2.0, pad / 2.0]);
				if let Some(stage) = stage {
					if self.options {
						match button_row(
							frame,
							font,
							size,
							[
								("Refresh", true),
								("Undo", stage.history_target(false).is_some()),
								("Redo", stage.history_target(true).is_some()),
								("Export", true),
							],
						) {
							Some(0) => action = Some(Action::Refresh),
							Some(1) => action = Some(Action::History(false)),
							Some(2) => action = Some(Action::History(true)),
							Some(3) => self.toggle_form(Form::Export),
							_ => {}
						}
					}
					match self.view {
						View::Layers => self.layer_commands(frame, stage, font, size, &mut action),
						View::Assembly => {
							match button_row(
								frame,
								font,
								size,
								[
									("Add Group", stage.is_writable()),
									("Add Reference", stage.is_writable()),
								],
							) {
								Some(0) => self.toggle_form(Form::Group),
								Some(1) => self.toggle_form(Form::Reference),
								_ => {}
							}
						}
					}
				} else if self.form.is_none() {
					frame.text_wrapped(
						"No USD stage open. Create a level or open an existing USD file.",
						font,
						size,
						frame.content_region_avail()[0].max(1.0),
						colors.text_disabled,
					);
				}
				if let Some(form) = self.form {
					self.draw_form(frame, form, dirty, font, size, &mut action);
				}
				if let Some(stage) = stage {
					match self.view {
						View::Layers => self.draw_layers(frame, stage, font, size),
						View::Assembly => self.draw_assembly(frame, &stage.layer, font, size, &mut action),
					}
				}
			},
		);
		if footer > 0.0 {
			frame.set_cursor([origin[0], clip.max()[1] - footer]);
			// Keep operation errors visible even when the layer or prim list is scrolled.
			let bounds = frame.item_rect([(clip.width() - 2.0 * pad).max(1.0), size * 1.65]);
			frame.label_ellipsis(&self.status, font, size, bounds, [0.0, 0.5], colors.text);
			if bounds.contains(frame.mouse_pos()) {
				frame.with_tooltip(font, |frame| {
					frame.text_wrapped(&self.status, font, size, 320.0 * scale, colors.text);
				});
			}
		}
		action
	}

	fn toggle_form(&mut self, form: Form) {
		self.form = (self.form != Some(form)).then_some(form);
		self.status.clear();
	}

	fn set_view(&mut self, view: View) {
		self.view = view;
		if matches!(
			self.form,
			Some(Form::Sublayer | Form::Group | Form::Reference)
		) {
			self.form = None;
		}
	}

	fn layer_commands(
		&mut self,
		frame: &mut Frame<'_>,
		stage: &LevelStage,
		font: &Font,
		size: f32,
		action: &mut Option<Action>,
	) {
		let paths = stage.sublayers();
		let selected = self
			.selected_layer
			.as_ref()
			.and_then(|path| paths.iter().position(|p| p == path));
		let writable = stage.can_edit_sublayers();
		if button_row(frame, font, size, [("Load Sublayer", writable)]) == Some(0) {
			self.toggle_form(Form::Sublayer);
		}
		let Some(index) = selected else { return };
		match button_row(
			frame,
			font,
			size,
			[
				("Stronger", writable && index > 0),
				("Weaker", writable && index + 1 < paths.len()),
				("Remove", writable),
			],
		) {
			Some(0) => *action = Some(Action::MoveSublayer(index, index.saturating_sub(1))),
			Some(1) => *action = Some(Action::MoveSublayer(index, index + 1)),
			Some(2) => *action = Some(Action::RemoveSublayer(index)),
			_ => {}
		}
	}

	fn draw_layers(&mut self, frame: &mut Frame<'_>, stage: &LevelStage, font: &Font, size: f32) {
		let paths = stage.sublayers();
		if self
			.selected_layer
			.as_ref()
			.is_some_and(|path| !paths.contains(path))
		{
			self.selected_layer = None;
		}
		line(frame, font, size, "LOCAL LAYERS  /  STRONGEST FIRST", true);
		let root_label = if stage.is_writable() {
			if stage.is_dirty() {
				"[*]  Root   (unsaved)"
			} else {
				"[*]  Root"
			}
		} else {
			"[RO]  Root"
		};
		if frame.selectable(
			root_label,
			self.selected_layer.is_none(),
			SelectableFlags::NONE,
			[0.0; 2],
			font,
			size,
		) {
			self.selected_layer = None;
		}
		frame.set_item_tooltip(&stage.path().display().to_string(), font, size);
		for path in paths {
			let file = Path::new(&path)
				.file_name()
				.and_then(|name| name.to_str())
				.unwrap_or(&path);
			if frame.selectable(
				&format!("    [RO]  {file}##{path}"),
				self.selected_layer.as_ref() == Some(&path),
				SelectableFlags::NONE,
				[0.0; 2],
				font,
				size,
			) {
				self.selected_layer = Some(path.clone());
			}
			frame.set_item_tooltip(&path, font, size);
		}
	}

	fn draw_assembly(
		&mut self,
		frame: &mut Frame<'_>,
		layer: &UsdLayer,
		font: &Font,
		size: f32,
		action: &mut Option<Action>,
	) {
		line(frame, font, size, "AUTHORED PRIMS  /  ROOT LAYER", true);
		if frame.selectable(
			"Root (top level)",
			self.path.is_empty(),
			SelectableFlags::NONE,
			[0.0; 2],
			font,
			size,
		) {
			*action = Some(Action::Select(String::new()));
		}
		for (path, label, depth, branch) in stage_rows(layer, &self.collapsed) {
			let origin = frame.cursor();
			let width = frame.content_region_avail()[0];
			let offset = ((depth - 1) as f32 * size * 0.85).min(width.max(0.0) * 0.45);
			frame.set_cursor([origin[0] + offset, origin[1]]);
			if branch {
				let glyph = if self.collapsed.contains(&path) {
					"+"
				} else {
					"-"
				};
				let bounds = frame.item_rect([size, size * 1.55]);
				if frame.with_id(&path, |frame| button_at(frame, glyph, bounds, font, size))
					&& !self.collapsed.remove(&path)
				{
					self.collapsed.insert(path.clone());
				}
			}
			frame.set_cursor([origin[0] + offset + size * 1.25, origin[1]]);
			if frame.selectable(
				&format!("{label}##{path}"),
				self.path == path,
				SelectableFlags::NONE,
				[0.0, size * 1.55],
				font,
				size,
			) {
				*action = Some(Action::Select(path));
			}
		}
	}

	fn draw_form(
		&mut self,
		frame: &mut Frame<'_>,
		form: Form,
		dirty: bool,
		font: &Font,
		size: f32,
		action: &mut Option<Action>,
	) {
		let (label, command) = match form {
			Form::New => {
				if dirty {
					line(
						frame,
						font,
						size,
						"Save or undo the current edits first.",
						false,
					);
				}
				field(
					frame,
					"level_file",
					"New .usda file path",
					&mut self.new_file,
					font,
					size,
				);
				("New Level", Action::Create)
			}
			Form::Sublayer => {
				field(
					frame,
					"sublayer",
					"USD layer, relative to root",
					&mut self.sublayer,
					font,
					size,
				);
				("Load Strongest", Action::LoadSublayer)
			}
			Form::Group | Form::Reference => {
				let reference = form == Form::Reference;
				let parent = if self.path.is_empty() {
					"/"
				} else {
					&self.path
				};
				line(frame, font, size, &format!("Parent: {parent}"), true);
				field(
					frame,
					"prim_name",
					"Prim name (optional)",
					&mut self.name,
					font,
					size,
				);
				if reference {
					field(
						frame,
						"ref_asset",
						"USD asset, relative to level",
						&mut self.asset,
						font,
						size,
					);
					field(
						frame,
						"ref_target",
						"Source prim (optional)",
						&mut self.target,
						font,
						size,
					);
				}
				(
					if reference {
						"Place Reference"
					} else {
						"Create Group"
					},
					Action::Add(reference),
				)
			}
			Form::Export => {
				field(
					frame,
					"export_file",
					"New flattened .usdz path",
					&mut self.export_file,
					font,
					size,
				);
				("Export Flattened", Action::Export)
			}
			Form::SaveAs => {
				field(
					frame,
					"save_file",
					"New .usda path",
					&mut self.save_file,
					font,
					size,
				);
				("Save Level As", Action::SaveAs)
			}
		};
		match button_row(
			frame,
			font,
			size,
			[(label, form != Form::New || !dirty), ("Cancel", true)],
		) {
			Some(0) => *action = Some(command),
			Some(1) => self.form = None,
			_ => {}
		}
	}

	fn check_replace_stage(shared: &EditorState) -> Result<()> {
		if shared
			.level_stage
			.as_ref()
			.is_some_and(LevelStage::is_dirty)
		{
			return Err(oa::Error::failed_precondition(
				"Save or undo the current edits before opening another Stage",
			));
		}
		Ok(())
	}

	fn replace_stage(
		&mut self,
		shared: &mut EditorState,
		_runtime: &oa::Runtime,
		level: LevelStage,
	) -> Result<()> {
		Self::check_replace_stage(shared)?;
		let asset = level.evaluate(&level.layer)?;
		self.path = level
			.layer
			.prim_children("/")
			.first()
			.map(|name| format!("/{name}"))
			.unwrap_or_default();
		self.new_file.clear();
		self.form = None;
		self.view = View::Layers;
		self.selected_layer = None;
		self.collapsed.clear();
		shared.level_stage = Some(level);
		shared.merge_stage_preview(asset, &self.path)?;
		shared.view.frame_bounds(shared.view.bounds, true)
	}

	fn apply(
		&mut self,
		shared: &mut EditorState,
		runtime: &oa::Runtime,
		action: Action,
	) -> Result<()> {
		self.status.clear();
		if let Action::Create = action {
			Self::check_replace_stage(shared)?;
			let level = LevelStage::open(Path::new(self.new_file.trim()), true)?;
			return self.replace_stage(shared, runtime, level);
		}
		let Some(stage) = &mut shared.level_stage else {
			return Ok(());
		};
		let asset = match action {
			Action::Browse | Action::Create => return Ok(()),
			Action::Save => {
				stage.save()?;
				self.status = "Saved authored level.".into();
				return Ok(());
			}
			Action::SaveAs => {
				let target = PathBuf::from(self.save_file.trim());
				stage.save_as(&target)?;
				let level = LevelStage::open(&target, false)?;
				self.save_file.clear();
				self.status = "Saved level copy.".into();
				return self.replace_stage(shared, runtime, level);
			}
			Action::Export => {
				LevelStage::export_flattened(&shared.view.asset, Path::new(self.export_file.trim()))?;
				self.status = "Exported flattened USDZ.".into();
				self.form = None;
				return Ok(());
			}
			Action::Select(path) => {
				self.path = path;
				shared.select_stage_path(&self.path);
				return Ok(());
			}
			Action::Refresh => stage.evaluate(&stage.layer)?,
			Action::Add(reference) => {
				let source = reference.then_some((self.asset.trim(), self.target.trim()));
				let (next, path) = stage.add(&self.path, self.name.trim(), source)?;
				let asset = stage.evaluate(&next)?;
				stage.commit(next);
				self.collapsed.remove(&self.path);
				self.path = path;
				self.name.clear();
				self.form = None;
				asset
			}
			Action::LoadSublayer | Action::MoveSublayer(..) | Action::RemoveSublayer(_) => {
				let edit = match action {
					Action::LoadSublayer => SublayerEdit::Load(self.sublayer.trim()),
					Action::MoveSublayer(from, to) => SublayerEdit::Move { from, to },
					Action::RemoveSublayer(index) => SublayerEdit::Remove(index),
					_ => unreachable!(),
				};
				let next = stage.edit_sublayers(edit)?;
				let asset = stage.evaluate(&next)?;
				stage.commit(next);
				if matches!(action, Action::LoadSublayer) {
					self.selected_layer = Some(self.sublayer.trim().to_owned());
					self.sublayer.clear();
					self.form = None;
				}
				asset
			}
			Action::History(redo) => {
				let Some(next) = stage.history_target(redo) else {
					return Ok(());
				};
				let asset = stage.evaluate(next)?;
				stage.apply_history(redo);
				while !self.path.is_empty() && stage.layer.spec(&self.path).is_none() {
					self.path.truncate(self.path.rfind('/').unwrap_or(0));
				}
				asset
			}
		};
		shared.merge_stage_preview(asset, &self.path)
	}
}

fn stage_rows(layer: &UsdLayer, collapsed: &HashSet<String>) -> Vec<(String, String, usize, bool)> {
	let mut stack = vec![(String::new(), 0)];
	let mut rows = Vec::new();
	while let Some((path, depth)) = stack.pop() {
		let parent = if path.is_empty() { "/" } else { &path };
		let children = layer.prim_children(parent);
		if !path.is_empty() {
			let name = path.rsplit('/').next().unwrap_or(&path);
			let arc = layer
				.spec(&path)
				.and_then(|spec| spec.field("references"))
				.and_then(|value| match value {
					UsdValue::ListOp(op) => op
						.effective_items()
						.into_iter()
						.find_map(|item| match item {
							UsdValue::Reference(arc) => Some(arc.asset_path.as_str()),
							_ => None,
						}),
					_ => None,
				});
			let label = arc.map_or_else(|| name.to_owned(), |asset| format!("{name} -> {asset}"));
			rows.push((path.clone(), label, depth, !children.is_empty()));
		}
		if !collapsed.contains(&path) {
			for child in children.iter().rev() {
				stack.push((format!("{path}/{child}"), depth + 1));
			}
		}
	}
	rows
}

fn button_row<const N: usize>(
	frame: &mut Frame<'_>,
	font: &Font,
	size: f32,
	items: [(&str, bool); N],
) -> Option<usize> {
	let origin = frame.cursor();
	let gap = size * 0.2;
	let width = ((frame.content_region_avail()[0] - gap * N as f32) / N as f32).max(1.0);
	let mut clicked = None;
	for (i, (label, enabled)) in items.into_iter().enumerate() {
		frame.set_cursor([origin[0] + i as f32 * (width + gap), origin[1]]);
		let bounds = frame.item_rect([width, size * 1.65]);
		if frame.with_disabled(!enabled, |frame| {
			button_at(frame, label, bounds, font, size)
		}) {
			clicked = Some(i);
		}
	}
	clicked
}

fn line(frame: &mut Frame<'_>, font: &Font, size: f32, label: &str, muted: bool) {
	let width = frame.content_region_avail()[0].max(1.0);
	let bounds = frame.item_rect([width, size * 1.65]);
	let colors = &frame.style().colors;
	let color = if muted {
		colors.text_disabled
	} else {
		colors.text
	};
	frame.label_ellipsis(label, font, size, bounds, [0.0, 0.5], color);
}

fn button_at(frame: &mut Frame<'_>, label: &str, rect: Rect, font: &Font, size: f32) -> bool {
	let colors = frame.style().colors.clone();
	let pressed = frame.button(
		label,
		rect,
		font.white_texel(),
		[colors.button, colors.button_hovered, colors.button_active],
	);
	frame.label_ellipsis(label, font, size, rect, [0.5; 2], colors.text);
	pressed
}

fn field(frame: &mut Frame<'_>, id: &str, hint: &str, value: &mut String, font: &Font, size: f32) {
	let colors = frame.style().colors.clone();
	frame.input_text(
		id,
		hint,
		value,
		frame.content_region_avail()[0].max(1.0),
		font,
		&TextFieldStyle {
			size,
			padding: [4.0, 3.0],
			background: colors.frame_bg,
			text: colors.text,
			hint: colors.text_disabled,
			selection: colors.text_selected_bg,
			auto_select_all: false,
		},
	);
}
