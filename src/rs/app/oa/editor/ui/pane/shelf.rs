//! Maya-style tabbed Shelf panel with procedural vector icons, tooltips,
//! display-mode toggle (Icons + Labels / Icons Only), left-hand gear menu, and
//! a user-customizable `Custom` shelf tab.

use oa::{
	InputEvent, InputEventKind, Result,
	ui::{
		PixelRect, Ui,
		imgui::{
			BakedFont, Context, Display, Font, Frame, MouseButton, Rect, RoundCorners, Style, Texel,
			hex_rgba,
		},
	},
};

/// Maya-style Shelf category tabs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::editor) enum ShelfTab {
	PolyModeling,
	Rendering,
	Rigging,
	Usd,
	Custom,
}

impl ShelfTab {
	pub(in crate::editor) const ALL: [Self; 5] = [
		Self::PolyModeling,
		Self::Rendering,
		Self::Rigging,
		Self::Usd,
		Self::Custom,
	];

	pub(in crate::editor) const fn label(self) -> &'static str {
		match self {
			Self::PolyModeling => "Poly Modeling",
			Self::Rendering => "Rendering",
			Self::Rigging => "Rigging",
			Self::Usd => "USD",
			Self::Custom => "Custom",
		}
	}
}

/// Every concrete command available on the Shelf.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::editor) enum ShelfCommand {
	// Poly Modeling
	CreateSphere,
	CreateCube,
	CreateCylinder,
	CreateCone,
	CreateTorus,
	CreatePlane,
	Group,
	Duplicate,
	Delete,
	// Rendering / Lighting
	CreateDirectionalLight,
	CreatePointLight,
	CreateSpotLight,
	CreateCamera,
	SelectEnvironment,
	SelectRenderer,
	ToggleGlobalIllumination,
	ToggleShadows,
	ToggleAmbientOcclusion,
	TogglePostFx,
	// Rigging & Animation
	ToggleJoints,
	ToggleJointAxes,
	TogglePlayback,
	PrevFrame,
	NextFrame,
	FocusAnilm,
	FocusTimeline,
	// USD / Stage
	NewScene,
	OpenFile,
	ImportFile,
	SaveScene,
	FocusStage,
	FocusNamespaces,
}

/// Visual/metadata specification for one shelf button.
#[derive(Clone, Copy)]
struct ShelfItemSpec {
	short_label: &'static str,
	title: &'static str,
	shortcut: &'static str,
	description: &'static str,
}

impl ShelfCommand {
	fn spec(self) -> ShelfItemSpec {
		match self {
			Self::CreateSphere => ShelfItemSpec {
				short_label: "Sphere",
				title: "Polygon Sphere",
				shortcut: "",
				description: "Create a UV polygon sphere at the origin (pSphere).",
			},
			Self::CreateCube => ShelfItemSpec {
				short_label: "Cube",
				title: "Polygon Cube",
				shortcut: "",
				description: "Create a polygon cube at the origin (pCube).",
			},
			Self::CreateCylinder => ShelfItemSpec {
				short_label: "Cylinder",
				title: "Polygon Cylinder",
				shortcut: "",
				description: "Create a capped polygon cylinder at the origin (pCylinder).",
			},
			Self::CreateCone => ShelfItemSpec {
				short_label: "Cone",
				title: "Polygon Cone",
				shortcut: "",
				description: "Create a polygon cone at the origin (pCone).",
			},
			Self::CreateTorus => ShelfItemSpec {
				short_label: "Torus",
				title: "Polygon Torus",
				shortcut: "",
				description: "Create a polygon torus at the origin (pTorus).",
			},
			Self::CreatePlane => ShelfItemSpec {
				short_label: "Plane",
				title: "Polygon Plane",
				shortcut: "",
				description: "Create a subdivided XZ ground plane (pPlane).",
			},
			Self::Group => ShelfItemSpec {
				short_label: "Group",
				title: "Group Selection",
				shortcut: "Ctrl+G",
				description: "Group selected nodes under a new transform root.",
			},
			Self::Duplicate => ShelfItemSpec {
				short_label: "Duplicate",
				title: "Duplicate Selection",
				shortcut: "Ctrl+D",
				description: "Duplicate the selected nodes and their subtrees.",
			},
			Self::Delete => ShelfItemSpec {
				short_label: "Delete",
				title: "Delete Selection",
				shortcut: "Del",
				description: "Delete the selected scene nodes.",
			},
			Self::CreateDirectionalLight => ShelfItemSpec {
				short_label: "Dir Light",
				title: "Directional Light",
				shortcut: "",
				description: "Create an infinite directional light (USD DistantLight).",
			},
			Self::CreatePointLight => ShelfItemSpec {
				short_label: "Point",
				title: "Point Light",
				shortcut: "",
				description: "Create an omnidirectional point light (USD SphereLight).",
			},
			Self::CreateSpotLight => ShelfItemSpec {
				short_label: "Spot",
				title: "Spot Light",
				shortcut: "",
				description: "Create a cone spot light (USD SpotLight).",
			},
			Self::CreateCamera => ShelfItemSpec {
				short_label: "Camera",
				title: "Create Camera",
				shortcut: "",
				description: "Create a physical 35mm perspective camera in the scene.",
			},
			Self::SelectEnvironment => ShelfItemSpec {
				short_label: "Env",
				title: "Environment Light",
				shortcut: "",
				description: "Inspect sky, sun, and HDRI environment settings.",
			},
			Self::SelectRenderer => ShelfItemSpec {
				short_label: "Renderer",
				title: "Renderer & Post FX",
				shortcut: "",
				description: "Inspect GI, SSAO, SSR, bloom, and tone-mapping settings.",
			},
			Self::ToggleGlobalIllumination => ShelfItemSpec {
				short_label: "GI",
				title: "Global Illumination",
				shortcut: "",
				description: "Toggle World GI + Screen-Space GI in Rendered mode.",
			},
			Self::ToggleShadows => ShelfItemSpec {
				short_label: "Shadows",
				title: "Key Shadows",
				shortcut: "",
				description: "Toggle cascaded shadow maps.",
			},
			Self::ToggleAmbientOcclusion => ShelfItemSpec {
				short_label: "AO",
				title: "Ambient Occlusion",
				shortcut: "",
				description: "Toggle screen-space ambient occlusion.",
			},
			Self::TogglePostFx => ShelfItemSpec {
				short_label: "Post FX",
				title: "Post Processing",
				shortcut: "P",
				description: "Toggle post-processing stack (bloom, DoF, SSR, GI, tone map).",
			},
			Self::ToggleJoints => ShelfItemSpec {
				short_label: "Joints",
				title: "X-Ray Joints",
				shortcut: "J",
				description: "Toggle 3-ring wireframe-on-shaded skeletal joints overlay.",
			},
			Self::ToggleJointAxes => ShelfItemSpec {
				short_label: "Axes",
				title: "Local Rotation Axes",
				shortcut: "",
				description: "Toggle RGB Local Rotation Axes triads on all joints.",
			},
			Self::TogglePlayback => ShelfItemSpec {
				short_label: "Play",
				title: "Play / Pause",
				shortcut: "Space",
				description: "Start or pause timeline playback.",
			},
			Self::PrevFrame => ShelfItemSpec {
				short_label: "Prev",
				title: "Previous Frame",
				shortcut: "",
				description: "Step timeline backward by one frame.",
			},
			Self::NextFrame => ShelfItemSpec {
				short_label: "Next",
				title: "Next Frame",
				shortcut: "",
				description: "Step timeline forward by one frame.",
			},
			Self::FocusAnilm => ShelfItemSpec {
				short_label: "AniLM",
				title: "AniLM Motion",
				shortcut: "",
				description: "Open or focus the AniLM motion synthesis panel.",
			},
			Self::FocusTimeline => ShelfItemSpec {
				short_label: "Timeline",
				title: "Timeline",
				shortcut: "",
				description: "Open or focus the animation Timeline panel.",
			},
			Self::NewScene => ShelfItemSpec {
				short_label: "New",
				title: "New Scene",
				shortcut: "Ctrl+N",
				description: "Reset to an empty scene.",
			},
			Self::OpenFile => ShelfItemSpec {
				short_label: "Open",
				title: "Open Scene",
				shortcut: "Ctrl+O",
				description: "Open a GLB, glTF, or USD file.",
			},
			Self::ImportFile => ShelfItemSpec {
				short_label: "Import",
				title: "Import Asset",
				shortcut: "Ctrl+I",
				description: "Merge an asset into the current scene under a Maya namespace.",
			},
			Self::SaveScene => ShelfItemSpec {
				short_label: "Save",
				title: "Save Scene",
				shortcut: "Ctrl+S",
				description: "Save the current scene or USD stage.",
			},
			Self::FocusStage => ShelfItemSpec {
				short_label: "Stage",
				title: "USD Stage",
				shortcut: "",
				description: "Open or focus the USD Stage layering panel.",
			},
			Self::FocusNamespaces => ShelfItemSpec {
				short_label: "Names",
				title: "Namespace Editor",
				shortcut: "",
				description: "Open or focus the Maya Namespace Editor panel.",
			},
		}
	}
}

#[derive(Clone, Copy)]
enum ShelfSlot {
	Item(ShelfCommand),
	Separator,
}

const POLY_SLOTS: &[ShelfSlot] = &[
	ShelfSlot::Item(ShelfCommand::CreateSphere),
	ShelfSlot::Item(ShelfCommand::CreateCube),
	ShelfSlot::Item(ShelfCommand::CreateCylinder),
	ShelfSlot::Item(ShelfCommand::CreateCone),
	ShelfSlot::Item(ShelfCommand::CreateTorus),
	ShelfSlot::Item(ShelfCommand::CreatePlane),
	ShelfSlot::Separator,
	ShelfSlot::Item(ShelfCommand::Group),
	ShelfSlot::Item(ShelfCommand::Duplicate),
	ShelfSlot::Item(ShelfCommand::Delete),
];

const RENDERING_SLOTS: &[ShelfSlot] = &[
	ShelfSlot::Item(ShelfCommand::CreateDirectionalLight),
	ShelfSlot::Item(ShelfCommand::CreatePointLight),
	ShelfSlot::Item(ShelfCommand::CreateSpotLight),
	ShelfSlot::Item(ShelfCommand::CreateCamera),
	ShelfSlot::Separator,
	ShelfSlot::Item(ShelfCommand::SelectEnvironment),
	ShelfSlot::Item(ShelfCommand::SelectRenderer),
	ShelfSlot::Separator,
	ShelfSlot::Item(ShelfCommand::ToggleGlobalIllumination),
	ShelfSlot::Item(ShelfCommand::ToggleShadows),
	ShelfSlot::Item(ShelfCommand::ToggleAmbientOcclusion),
	ShelfSlot::Item(ShelfCommand::TogglePostFx),
];

const RIGGING_SLOTS: &[ShelfSlot] = &[
	ShelfSlot::Item(ShelfCommand::ToggleJoints),
	ShelfSlot::Item(ShelfCommand::ToggleJointAxes),
	ShelfSlot::Separator,
	ShelfSlot::Item(ShelfCommand::PrevFrame),
	ShelfSlot::Item(ShelfCommand::TogglePlayback),
	ShelfSlot::Item(ShelfCommand::NextFrame),
	ShelfSlot::Separator,
	ShelfSlot::Item(ShelfCommand::FocusAnilm),
	ShelfSlot::Item(ShelfCommand::FocusTimeline),
];

const USD_SLOTS: &[ShelfSlot] = &[
	ShelfSlot::Item(ShelfCommand::NewScene),
	ShelfSlot::Item(ShelfCommand::OpenFile),
	ShelfSlot::Item(ShelfCommand::ImportFile),
	ShelfSlot::Item(ShelfCommand::SaveScene),
	ShelfSlot::Separator,
	ShelfSlot::Item(ShelfCommand::FocusStage),
	ShelfSlot::Item(ShelfCommand::FocusNamespaces),
	ShelfSlot::Item(ShelfCommand::Group),
];

const DEFAULT_CUSTOM: &[ShelfCommand] = &[
	ShelfCommand::CreateSphere,
	ShelfCommand::CreateCube,
	ShelfCommand::CreatePlane,
	ShelfCommand::CreatePointLight,
	ShelfCommand::CreateDirectionalLight,
	ShelfCommand::ToggleJoints,
	ShelfCommand::TogglePlayback,
];

/// Live Editor state snapshot read by the Shelf to reflect active toggles and
/// enable/disable selection-dependent actions.
#[derive(Clone, Copy, Default)]
pub(in crate::editor) struct ShelfStatus {
	pub(in crate::editor) has_selection: bool,
	pub(in crate::editor) level_active: bool,
	pub(in crate::editor) can_save: bool,
	pub(in crate::editor) gi_on: bool,
	pub(in crate::editor) shadows_on: bool,
	pub(in crate::editor) ao_on: bool,
	pub(in crate::editor) post_fx_on: bool,
	pub(in crate::editor) joints_on: bool,
	pub(in crate::editor) joint_axes_on: bool,
	pub(in crate::editor) playing: bool,
	pub(in crate::editor) has_clips: bool,
	pub(in crate::editor) env_selected: bool,
	pub(in crate::editor) renderer_selected: bool,
}

impl ShelfStatus {
	fn is_active(self, cmd: ShelfCommand) -> bool {
		match cmd {
			ShelfCommand::ToggleGlobalIllumination => self.gi_on,
			ShelfCommand::ToggleShadows => self.shadows_on,
			ShelfCommand::ToggleAmbientOcclusion => self.ao_on,
			ShelfCommand::TogglePostFx => self.post_fx_on,
			ShelfCommand::ToggleJoints => self.joints_on,
			ShelfCommand::ToggleJointAxes => self.joint_axes_on,
			ShelfCommand::TogglePlayback => self.playing,
			ShelfCommand::SelectEnvironment => self.env_selected,
			ShelfCommand::SelectRenderer => self.renderer_selected,
			_ => false,
		}
	}

	fn is_enabled(self, cmd: ShelfCommand) -> bool {
		match cmd {
			ShelfCommand::Duplicate | ShelfCommand::Delete => self.has_selection && !self.level_active,
			ShelfCommand::CreateSphere
			| ShelfCommand::CreateCube
			| ShelfCommand::CreateCylinder
			| ShelfCommand::CreateCone
			| ShelfCommand::CreateTorus
			| ShelfCommand::CreatePlane
			| ShelfCommand::CreateDirectionalLight
			| ShelfCommand::CreatePointLight
			| ShelfCommand::CreateSpotLight
			| ShelfCommand::CreateCamera
			| ShelfCommand::Group => !self.level_active,
			ShelfCommand::SaveScene => self.can_save,
			ShelfCommand::TogglePlayback | ShelfCommand::PrevFrame | ShelfCommand::NextFrame => {
				self.has_clips
			}
			_ => true,
		}
	}
}

/// Interactive Maya-style Shelf panel.
pub(in crate::editor) struct ImguiShelf {
	context: Context,
	font: Option<BakedFont>,
	rect: PixelRect,
	active_tab: ShelfTab,
	show_labels: bool,
	custom_items: Vec<ShelfCommand>,
	scroll_x: f32,
	owns_press: bool,
	hovered_pane: bool,
}

impl ImguiShelf {
	pub(in crate::editor) fn new() -> Self {
		Self {
			context: Context::new("Shelf"),
			font: None,
			rect: PixelRect::default(),
			active_tab: ShelfTab::PolyModeling,
			show_labels: true,
			custom_items: DEFAULT_CUSTOM.to_vec(),
			scroll_x: 0.0,
			owns_press: false,
			hovered_pane: false,
		}
	}

	pub(in crate::editor) fn min_content_height(&self) -> f32 {
		if self.show_labels { 68.0 } else { 58.0 }
	}

	#[allow(dead_code)]
	pub(in crate::editor) fn active_tab(&self) -> ShelfTab {
		self.active_tab
	}

	pub(in crate::editor) fn set_active_tab(&mut self, tab: ShelfTab) {
		if self.active_tab != tab {
			self.active_tab = tab;
			self.scroll_x = 0.0;
		}
	}

	#[allow(dead_code)]
	pub(in crate::editor) fn show_labels(&self) -> bool {
		self.show_labels
	}

	#[allow(dead_code)]
	pub(in crate::editor) fn custom_items(&self) -> &[ShelfCommand] {
		&self.custom_items
	}

	pub(in crate::editor) fn pin_custom(&mut self, cmd: ShelfCommand) {
		if !self.custom_items.contains(&cmd) {
			self.custom_items.push(cmd);
		}
	}

	pub(in crate::editor) fn unpin_custom(&mut self, cmd: ShelfCommand) {
		self.custom_items.retain(|&c| c != cmd);
	}

	pub(in crate::editor) fn owns_press(&self) -> bool {
		self.owns_press || self.context.has_open_popup()
	}

	pub(in crate::editor) fn has_open_popup(&self) -> bool {
		self.context.has_open_popup()
	}

	pub(in crate::editor) fn blur(&mut self) {
		self.owns_press = false;
		self.hovered_pane = false;
	}

	pub(in crate::editor) fn handle_pointer(&mut self, event: &InputEvent, permit: bool) {
		let pos = [event.mouse_x, event.mouse_y];
		let in_pane = self.rect.contains(pos[0], pos[1]) || self.context.has_open_popup();
		let map_button = |button: i32| match button {
			1 => Some(MouseButton::Left),
			2 => Some(MouseButton::Middle),
			3 => Some(MouseButton::Right),
			_ => None,
		};
		match event.kind {
			InputEventKind::MouseMove => {
				self.hovered_pane = in_pane;
				if in_pane || self.owns_press {
					self.context.pointer_position(pos);
				} else {
					self.context.pointer_position([f32::NEG_INFINITY; 2]);
				}
			}
			InputEventKind::MouseLeave => {
				self.hovered_pane = false;
				if !self.owns_press && !self.context.has_open_popup() {
					self.context.pointer_position([f32::NEG_INFINITY; 2]);
				}
			}
			InputEventKind::MouseDown => {
				if let Some(btn) = map_button(event.button) {
					if permit && in_pane {
						self.context.pointer_position(pos);
						self.owns_press = true;
						self.context.mouse_button(btn, true);
					} else if self.context.has_open_popup() {
						self.context.pointer_position(pos);
						self.context.mouse_button(btn, true);
					}
				}
			}
			InputEventKind::MouseUp => {
				if let Some(btn) = map_button(event.button) {
					if self.owns_press || in_pane || self.context.has_open_popup() {
						self.context.pointer_position(pos);
						self.context.mouse_button(btn, false);
					}
					if btn == MouseButton::Left || !self.context.has_open_popup() {
						self.owns_press = false;
					}
				}
			}
			InputEventKind::MouseScroll if in_pane => {
				let delta = if event.scroll_x.abs() > 0.01 {
					-event.scroll_x * 28.0
				} else {
					-event.scroll_y * 28.0
				};
				self.scroll_x = (self.scroll_x + delta).max(0.0);
			}
			InputEventKind::WindowBlur => self.blur(),
			_ => {}
		}
	}

	pub(in crate::editor) fn draw(
		&mut self,
		ui: &mut Ui<'_>,
		rect: PixelRect,
		status: ShelfStatus,
	) -> Result<Option<ShelfCommand>> {
		self.rect = rect;
		let [width, height] = ui
			.compose_extent()
			.ok_or_else(|| oa::Error::failed_precondition("Ui is closed"))?;
		let scale = ui.content_scale().max(0.5);
		let tab_font_size = (11.5 * scale).round().max(9.0);
		let label_font_size = (9.5 * scale).round().max(8.0);
		let font_owner = ui.imgui_font(&mut self.font, tab_font_size)?;
		let white = font_owner.font().white_texel();

		let display = Display {
			origin: [0.0; 2],
			size: [width as f32, height as f32],
			framebuffer_scale: [1.0; 2],
		};
		let clip = Rect::new(
			[rect.x as f32, rect.y as f32],
			[rect.x as f32 + rect.w as f32, rect.y as f32 + rect.h as f32],
		);
		let mut style = Style::dark_modern().scaled(scale);
		style.colors.popup_bg = hex_rgba(0x1F1F_1FFF);
		style.colors.border = hex_rgba(0x3A3A_3AFF);
		self.context.set_font_size(tab_font_size);
		self.context.set_style(style);

		let mut triggered: Option<ShelfCommand> = None;
		let mut switch_tab: Option<ShelfTab> = None;
		let mut toggle_labels = false;
		let mut reset_custom = false;
		let mut pin_cmd: Option<ShelfCommand> = None;
		let mut unpin_cmd: Option<ShelfCommand> = None;
		let mut move_custom: Option<(usize, isize)> = None;

		let active_tab = self.active_tab;
		let show_labels = self.show_labels;
		let custom_snapshot = self.custom_items.clone();
		let scroll_x = self.scroll_x;

		let mut frame = self.context.frame(display, clip);
		let font = font_owner.font();

		// Neutral dark-grey chrome matching Style::dark_modern() (no blue tint).
		let bg = hex_rgba(0x1F1F_1FFF);
		let tab_bar_bg = hex_rgba(0x1818_18FF);
		let divider = hex_rgba(0x2B2B_2BFF);
		let tab_h = (22.0 * scale).round();
		let tab_bar_rect = Rect::new(
			[rect.x as f32, rect.y as f32],
			[rect.x as f32 + rect.w as f32, rect.y as f32 + tab_h],
		);
		let tray_rect = Rect::new(
			[rect.x as f32, rect.y as f32 + tab_h],
			[rect.x as f32 + rect.w as f32, rect.y as f32 + rect.h as f32],
		);
		frame.filled_rect(tab_bar_rect, white, tab_bar_bg);
		frame.filled_rect(tray_rect, white, bg);
		frame.line(
			[rect.x as f32, rect.y as f32 + tab_h],
			[rect.x as f32 + rect.w as f32, rect.y as f32 + tab_h],
			divider,
			1.0,
			white,
		);

		// ── Top Row: Maya left gear button + Shelf Category Tabs + Right Labels pill ──
		let mut cursor_x = rect.x as f32 + (4.0 * scale).round();
		let gear_w = (22.0 * scale).round();
		let gear_h = (tab_h - 4.0 * scale).max(14.0);
		let gear_rect = Rect::new(
			[cursor_x, rect.y as f32 + (2.0 * scale).round()],
			[
				cursor_x + gear_w,
				rect.y as f32 + (2.0 * scale).round() + gear_h,
			],
		);
		let gear_colors = [
			hex_rgba(0x0000_0000),
			hex_rgba(0x3232_32FF),
			hex_rgba(0x4444_44FF),
		];
		if frame.button("##shelf_gear", gear_rect, white, gear_colors) {
			frame.open_popup("##shelf_gear_popup");
		}
		draw_gear_icon(&mut frame, gear_rect, scale, white, hex_rgba(0xB8B8_B8FF));
		if frame.is_item_hovered() {
			show_shelf_tooltip(
				&mut frame,
				"Shelf Options",
				"",
				"Switch tabs, toggle labels, or reset Custom shelf.",
				font,
				tab_font_size,
				scale,
			);
		}
		cursor_x = gear_rect.max()[0] + (4.0 * scale).round();

		// Right-side quick Labels/Icons mode pill.
		let mode_text = if show_labels { "Labels" } else { "Icons" };
		let mode_w = font.line_width(mode_text, label_font_size) + (12.0 * scale).round();
		let mode_rect = Rect::new(
			[
				(rect.x as f32 + rect.w as f32 - mode_w - 4.0 * scale).max(cursor_x),
				rect.y as f32 + (2.0 * scale).round(),
			],
			[
				rect.x as f32 + rect.w as f32 - (4.0 * scale).round(),
				rect.y as f32 + tab_h - (2.0 * scale).round(),
			],
		);
		let tabs_max_x = mode_rect.min()[0] - (6.0 * scale).round();

		for tab in ShelfTab::ALL {
			let label = tab.label();
			let tw = font.line_width(label, tab_font_size) + (14.0 * scale).round();
			if cursor_x + tw > tabs_max_x && tab != active_tab {
				continue;
			}
			let tab_rect = Rect::new(
				[cursor_x, rect.y as f32 + (2.0 * scale).round()],
				[(cursor_x + tw).min(tabs_max_x), rect.y as f32 + tab_h],
			);
			let is_active = tab == active_tab;
			let colors = if is_active {
				[
					hex_rgba(0x1F1F_1FFF),
					hex_rgba(0x2626_26FF),
					hex_rgba(0x1F1F_1FFF),
				]
			} else {
				[
					hex_rgba(0x0000_0000),
					hex_rgba(0x2424_24FF),
					hex_rgba(0x2E2E_2EFF),
				]
			};
			if frame.button(&format!("##shelf_tab_{label}"), tab_rect, white, colors) {
				switch_tab = Some(tab);
			}
			if is_active {
				// Crisp minimal active-tab top indicator bar (neutral grey).
				let accent = Rect::new(
					[tab_rect.min()[0], tab_rect.min()[1]],
					[tab_rect.max()[0], tab_rect.min()[1] + (2.0 * scale).round()],
				);
				frame.filled_rect(accent, white, hex_rgba(0x9696_96FF));
			}
			let txt_col = if is_active {
				hex_rgba(0xE6E6_E6FF)
			} else {
				hex_rgba(0x9696_96FF)
			};
			frame.label_ellipsis(label, font, tab_font_size, tab_rect, [0.5, 0.5], txt_col);
			cursor_x = tab_rect.max()[0] + (2.0 * scale).round();
		}

		// Draw right-side Labels/Icons toggle button (sharp neutral grey).
		let pill_colors = [
			hex_rgba(0x2A2A_2AFF),
			hex_rgba(0x3838_38FF),
			hex_rgba(0x4646_46FF),
		];
		if mode_rect.width() >= 20.0 * scale
			&& frame.button("##shelf_mode_toggle", mode_rect, white, pill_colors)
		{
			toggle_labels = true;
		}
		if mode_rect.width() >= 20.0 * scale {
			frame.label_ellipsis(
				mode_text,
				font,
				label_font_size,
				mode_rect,
				[0.5, 0.5],
				hex_rgba(0xB8B8_B8FF),
			);
			if frame.is_item_hovered() {
				show_shelf_tooltip(
					&mut frame,
					"Shelf Display Mode",
					"",
					"Toggle between Icons + Labels and compact Icons Only.",
					font,
					tab_font_size,
					scale,
				);
			}
		}

		// ── Bottom Row: Shelf Icon Tiles ─────────────────────────────────────────
		let pad_x = (6.0 * scale).round();
		let pad_y = (3.0 * scale).round();
		let tile_w = if show_labels {
			(48.0 * scale).round()
		} else {
			(34.0 * scale).round()
		};
		let tile_h = (tray_rect.height() - pad_y * 2.0).clamp(26.0 * scale, 46.0 * scale);
		let tile_y = tray_rect.min()[1] + ((tray_rect.height() - tile_h) * 0.5).round();
		let gap = (3.0 * scale).round();
		let sep_w = (9.0 * scale).round();

		let slots_vec: Vec<ShelfSlot> = match active_tab {
			ShelfTab::PolyModeling => POLY_SLOTS.to_vec(),
			ShelfTab::Rendering => RENDERING_SLOTS.to_vec(),
			ShelfTab::Rigging => RIGGING_SLOTS.to_vec(),
			ShelfTab::Usd => USD_SLOTS.to_vec(),
			ShelfTab::Custom => custom_snapshot
				.iter()
				.copied()
				.map(ShelfSlot::Item)
				.collect(),
		};

		// Compute total strip width so horizontal wheel scroll clamps cleanly.
		let mut total_w = pad_x * 2.0;
		for slot in &slots_vec {
			total_w += match slot {
				ShelfSlot::Item(_) => tile_w + gap,
				ShelfSlot::Separator => sep_w,
			};
		}
		let max_scroll = (total_w - tray_rect.width()).max(0.0);
		let clamped_scroll = scroll_x.min(max_scroll);

		if slots_vec.is_empty() && active_tab == ShelfTab::Custom {
			let hint = "Right-click any shelf icon on another tab to pin it here.";
			frame.label_ellipsis(
				hint,
				font,
				tab_font_size,
				tray_rect,
				[0.5, 0.5],
				hex_rgba(0x7878_78FF),
			);
		} else {
			let mut x = tray_rect.min()[0] + pad_x - clamped_scroll;
			let mut custom_index = 0usize;
			for (slot_idx, slot) in slots_vec.iter().enumerate() {
				match *slot {
					ShelfSlot::Separator => {
						let sx = (x + sep_w * 0.5).round();
						frame.line(
							[sx, tile_y + (5.0 * scale).round()],
							[sx, tile_y + tile_h - (5.0 * scale).round()],
							hex_rgba(0x3434_34FF),
							1.0,
							white,
						);
						x += sep_w;
					}
					ShelfSlot::Item(cmd) => {
						let spec = cmd.spec();
						let enabled = status.is_enabled(cmd);
						let active = status.is_active(cmd);
						let tile_rect = Rect::new([x, tile_y], [x + tile_w, tile_y + tile_h]);
						let visible =
							tile_rect.max()[0] > tray_rect.min()[0] && tile_rect.min()[0] < tray_rect.max()[0];
						if visible {
							let bg_colors = if !enabled {
								[
									hex_rgba(0x1F1F_1F00),
									hex_rgba(0x1F1F_1F00),
									hex_rgba(0x1F1F_1F00),
								]
							} else if active {
								[
									hex_rgba(0x3E3E_3EFF),
									hex_rgba(0x4A4A_4AFF),
									hex_rgba(0x5656_56FF),
								]
							} else {
								[
									hex_rgba(0x2828_28FF),
									hex_rgba(0x3636_36FF),
									hex_rgba(0x4444_44FF),
								]
							};
							let id = format!("##shelf_btn_{slot_idx}_{}", spec.short_label);
							if frame.button(&id, tile_rect, white, bg_colors) && enabled {
								triggered = Some(cmd);
							}
							let border_col = if active && enabled {
								hex_rgba(0x9090_90FF)
							} else {
								hex_rgba(0x3333_33FF)
							};
							frame.rect_stroke(tile_rect, border_col, 0.0, RoundCorners::NONE, 1.0, white);

							let label_h = if show_labels {
								(12.0 * scale).round()
							} else {
								0.0
							};
							let icon_rect = Rect::new(
								[
									tile_rect.min()[0] + (3.0 * scale).round(),
									tile_rect.min()[1] + (2.0 * scale).round(),
								],
								[
									tile_rect.max()[0] - (3.0 * scale).round(),
									tile_rect.max()[1] - label_h - (2.0 * scale).round(),
								],
							);
							draw_shelf_icon(&mut frame, cmd, icon_rect, scale, white, enabled, active);

							if show_labels {
								let label_rect = Rect::new(
									[tile_rect.min()[0] + 1.0, tile_rect.max()[1] - label_h],
									[tile_rect.max()[0] - 1.0, tile_rect.max()[1] - 1.0],
								);
								let txt_col = if !enabled {
									hex_rgba(0x6464_64FF)
								} else if active {
									hex_rgba(0xECEC_ECFF)
								} else {
									hex_rgba(0xC2C2_C2FF)
								};
								let short = if cmd == ShelfCommand::TogglePlayback && status.playing {
									"Pause"
								} else {
									spec.short_label
								};
								frame.label_ellipsis(
									short,
									font,
									label_font_size,
									label_rect,
									[0.5, 0.5],
									txt_col,
								);
							}

							if frame.is_item_hovered() {
								show_shelf_tooltip(
									&mut frame,
									spec.title,
									spec.shortcut,
									spec.description,
									font,
									tab_font_size,
									scale,
								);
							}

							// Right-click context menu for Custom shelf pinning/reordering.
							let pinned = custom_snapshot.contains(&cmd);
							let is_custom = active_tab == ShelfTab::Custom;
							let popup_items = if is_custom { 3 } else { 1 };
							let row_h = (22.0 * scale).round();
							let popup_h = row_h * popup_items as f32 + (10.0 * scale).round();
							let popup_w = (176.0 * scale).round();
							frame.with_popup_context_rect(
								&format!("##shelf_ctx_{slot_idx}_{}", spec.short_label),
								tile_rect,
								[popup_w, popup_h],
								font,
								|frame| {
									if is_custom {
										if frame.menu_item("Remove from Custom", "", false, true, font, tab_font_size) {
											unpin_cmd = Some(cmd);
										}
										if frame.menu_item(
											"Move Left",
											"",
											false,
											custom_index > 0,
											font,
											tab_font_size,
										) {
											move_custom = Some((custom_index, -1));
										}
										if frame.menu_item(
											"Move Right",
											"",
											false,
											custom_index + 1 < custom_snapshot.len(),
											font,
											tab_font_size,
										) {
											move_custom = Some((custom_index, 1));
										}
									} else if pinned {
										if frame.menu_item("Remove from Custom", "", false, true, font, tab_font_size) {
											unpin_cmd = Some(cmd);
										}
									} else if frame.menu_item(
										"Add to Custom Shelf",
										"",
										false,
										true,
										font,
										tab_font_size,
									) {
										pin_cmd = Some(cmd);
									}
								},
							);
						}
						if active_tab == ShelfTab::Custom {
							custom_index += 1;
						}
						x += tile_w + gap;
					}
				}
			}
		}
		// Gear popup menu (Maya shelf options: switch tabs, display style, reset custom).
		let gear_popup_size = [(180.0 * scale).round(), (188.0 * scale).round()];
		frame.with_popup("##shelf_gear_popup", gear_popup_size, font, |frame| {
			for tab in ShelfTab::ALL {
				if frame.menu_item(
					tab.label(),
					"",
					tab == active_tab,
					true,
					font,
					tab_font_size,
				) {
					switch_tab = Some(tab);
				}
			}
			frame.separator(font);
			if frame.menu_item(
				"Show Icon Labels",
				"",
				show_labels,
				true,
				font,
				tab_font_size,
			) {
				toggle_labels = true;
			}
			if frame.menu_item("Reset Custom Shelf", "", false, true, font, tab_font_size) {
				reset_custom = true;
			}
		});

		ui.draw_imgui(frame, |id| font_owner.resolve(id))?;

		self.scroll_x = clamped_scroll;
		if let Some(tab) = switch_tab {
			self.set_active_tab(tab);
		}
		if toggle_labels {
			self.show_labels = !self.show_labels;
		}
		if reset_custom {
			self.custom_items = DEFAULT_CUSTOM.to_vec();
		}
		if let Some(cmd) = pin_cmd {
			self.pin_custom(cmd);
		}
		if let Some(cmd) = unpin_cmd {
			self.unpin_custom(cmd);
		}
		if let Some((idx, delta)) = move_custom {
			let next = (idx as isize + delta).clamp(0, self.custom_items.len().saturating_sub(1) as isize)
				as usize;
			if idx < self.custom_items.len() && next < self.custom_items.len() {
				self.custom_items.swap(idx, next);
			}
		}

		Ok(triggered)
	}
}

fn show_shelf_tooltip(
	frame: &mut Frame<'_>,
	title: &str,
	shortcut: &str,
	description: &str,
	font: &Font,
	font_size: f32,
	scale: f32,
) {
	let heading = if shortcut.is_empty() {
		title.to_owned()
	} else {
		format!("{title}  ({shortcut})")
	};
	let sub_size = (font_size * 0.92).max(8.5);
	frame.with_tooltip(font, |frame| {
		let w = font.line_width(&heading, font_size);
		let rect = frame.item_rect([w, font_size + (2.0 * scale).round()]);
		frame.label(
			&heading,
			font,
			font_size,
			rect,
			[0.0, 0.5],
			hex_rgba(0xE8E8_E8FF),
		);
		frame.text_wrapped(
			description,
			font,
			sub_size,
			(240.0 * scale).round(),
			hex_rgba(0xA4A4_A4FF),
		);
	});
}

fn dim_if_disabled(color: u32, enabled: bool) -> u32 {
	if enabled {
		color
	} else {
		// Drop alpha to ~38% for disabled shelf tiles.
		let a = ((color >> 24) * 96) / 255;
		(color & 0x00FF_FFFF) | (a << 24)
	}
}

fn draw_gear_icon(frame: &mut Frame<'_>, rect: Rect, scale: f32, white: Texel, color: u32) {
	let cx = (rect.min()[0] + rect.max()[0]) * 0.5;
	let cy = (rect.min()[1] + rect.max()[1]) * 0.5;
	let r_outer = (5.5 * scale).min(rect.height() * 0.34);
	let r_inner = r_outer * 0.48;
	let stroke = (1.4 * scale).max(1.0);
	for i in 0..8 {
		let a = std::f32::consts::TAU * (i as f32 / 8.0);
		let dx = a.cos();
		let dy = a.sin();
		frame.line(
			[cx + dx * (r_outer * 0.65), cy + dy * (r_outer * 0.65)],
			[cx + dx * r_outer, cy + dy * r_outer],
			color,
			stroke,
			white,
		);
	}
	draw_ellipse_ring(
		frame,
		[cx, cy],
		[r_inner, r_inner],
		12,
		color,
		stroke,
		white,
	);
}

fn draw_ellipse_ring(
	frame: &mut Frame<'_>,
	center: [f32; 2],
	radii: [f32; 2],
	segs: usize,
	color: u32,
	thickness: f32,
	white: Texel,
) {
	for i in 0..segs {
		let a0 = std::f32::consts::TAU * (i as f32 / segs as f32);
		let a1 = std::f32::consts::TAU * ((i + 1) as f32 / segs as f32);
		frame.line(
			[
				center[0] + radii[0] * a0.cos(),
				center[1] + radii[1] * a0.sin(),
			],
			[
				center[0] + radii[0] * a1.cos(),
				center[1] + radii[1] * a1.sin(),
			],
			color,
			thickness,
			white,
		);
	}
}

/// Draw crisp Maya-style procedural vector icons scaled to `rect`.
fn draw_shelf_icon(
	frame: &mut Frame<'_>,
	cmd: ShelfCommand,
	rect: Rect,
	scale: f32,
	white: Texel,
	enabled: bool,
	active: bool,
) {
	let cx = (rect.min()[0] + rect.max()[0]) * 0.5;
	let cy = (rect.min()[1] + rect.max()[1]) * 0.5;
	let r = (rect.width().min(rect.height()) * 0.44).max(5.0);
	let stroke = (1.25 * scale).max(1.0);
	let thin = (1.0 * scale).max(0.9);

	// Minimal neutral dark-grey/silver palette matching OA Editor chrome:
	// - Polygons & geometry: clean matte silver facets + charcoal wire lines
	// - Lights: warm muted gold
	// - Rigging/Axes/Playback: subtle functional accents only
	let poly_top = dim_if_disabled(hex_rgba(0xCECE_CEFF), enabled);
	let poly_left = dim_if_disabled(hex_rgba(0x9898_98FF), enabled);
	let poly_right = dim_if_disabled(hex_rgba(0x6C6C_6CFF), enabled);
	let poly_wire = dim_if_disabled(hex_rgba(0x1414_14FF), enabled);
	let light_gold = dim_if_disabled(hex_rgba(0xE8C2_58FF), enabled);
	let light_warm = dim_if_disabled(hex_rgba(0xC98D_34FF), enabled);
	let silver = dim_if_disabled(hex_rgba(0xCECE_CEFF), enabled);
	let dark_wire = dim_if_disabled(hex_rgba(0x1616_16FF), enabled);
	let accent = dim_if_disabled(
		if active {
			hex_rgba(0xE8E8_E8FF)
		} else {
			hex_rgba(0xB4B4_B4FF)
		},
		enabled,
	);
	let green = dim_if_disabled(hex_rgba(0x5CC4_7AFF), enabled);
	let red = dim_if_disabled(hex_rgba(0xD45A_5AFF), enabled);

	match cmd {
		ShelfCommand::CreateSphere => {
			frame.circle_filled([cx, cy], r, poly_left, 20, white);
			frame.circle_filled(
				[cx - r * 0.25, cy - r * 0.25],
				r * 0.42,
				poly_top,
				14,
				white,
			);
			draw_ellipse_ring(frame, [cx, cy], [r, r * 0.34], 16, poly_wire, thin, white);
			draw_ellipse_ring(frame, [cx, cy], [r * 0.38, r], 16, poly_wire, thin, white);
			draw_ellipse_ring(frame, [cx, cy], [r, r], 20, poly_wire, stroke, white);
		}
		ShelfCommand::CreateCube => {
			let dx = r * 0.88;
			let dy = r * 0.46;
			let top = [cx, cy - r * 0.94];
			let left_top = [cx - dx, cy - dy];
			let right_top = [cx + dx, cy - dy];
			let center = [cx, cy + r * 0.04];
			let left_bot = [cx - dx, cy + dy + r * 0.08];
			let right_bot = [cx + dx, cy + dy + r * 0.08];
			let bot = [cx, cy + r * 0.96];
			frame.convex_poly_filled_solid(&[top, right_top, center, left_top], poly_top, white);
			frame.convex_poly_filled_solid(&[left_top, center, bot, left_bot], poly_left, white);
			frame.convex_poly_filled_solid(&[right_top, right_bot, bot, center], poly_right, white);
			for (a, b) in [
				(top, left_top),
				(top, right_top),
				(left_top, left_bot),
				(right_top, right_bot),
				(left_bot, bot),
				(right_bot, bot),
				(left_top, center),
				(right_top, center),
				(center, bot),
			] {
				frame.line(a, b, poly_wire, thin, white);
			}
		}
		ShelfCommand::CreateCylinder => {
			let rx = r * 0.72;
			let ry = r * 0.28;
			let top_y = cy - r * 0.56;
			let bot_y = cy + r * 0.58;
			frame.filled_rect(
				Rect::new([cx - rx, top_y], [cx + rx, bot_y]),
				white,
				poly_left,
			);
			frame.filled_rect(
				Rect::new([cx + rx * 0.15, top_y], [cx + rx, bot_y]),
				white,
				poly_right,
			);
			// Bottom filled ellipse cap.
			let bot_pts: Vec<[f32; 2]> = (0..16)
				.map(|i| {
					let a = std::f32::consts::TAU * (i as f32 / 16.0);
					[cx + rx * a.cos(), bot_y + ry * a.sin()]
				})
				.collect();
			frame.convex_poly_filled_solid(&bot_pts, poly_left, white);
			let top_pts: Vec<[f32; 2]> = (0..16)
				.map(|i| {
					let a = std::f32::consts::TAU * (i as f32 / 16.0);
					[cx + rx * a.cos(), top_y + ry * a.sin()]
				})
				.collect();
			frame.convex_poly_filled_solid(&top_pts, poly_top, white);
			draw_ellipse_ring(frame, [cx, top_y], [rx, ry], 16, poly_wire, thin, white);
			frame.line([cx - rx, top_y], [cx - rx, bot_y], poly_wire, stroke, white);
			frame.line([cx + rx, top_y], [cx + rx, bot_y], poly_wire, stroke, white);
			for i in 0..8 {
				let a0 = std::f32::consts::PI * (i as f32 / 8.0);
				let a1 = std::f32::consts::PI * ((i + 1) as f32 / 8.0);
				frame.line(
					[cx + rx * a0.cos(), bot_y + ry * a0.sin()],
					[cx + rx * a1.cos(), bot_y + ry * a1.sin()],
					poly_wire,
					stroke,
					white,
				);
			}
		}
		ShelfCommand::CreateCone => {
			let rx = r * 0.80;
			let ry = r * 0.28;
			let apex = [cx, cy - r * 0.86];
			let base_y = cy + r * 0.56;
			let left = [cx - rx, base_y];
			let right = [cx + rx, base_y];
			let mid = [cx + rx * 0.12, base_y + ry * 0.92];
			frame.convex_poly_filled_solid(&[apex, left, mid], poly_top, white);
			frame.convex_poly_filled_solid(&[apex, mid, right], poly_right, white);
			frame.line(apex, left, poly_wire, stroke, white);
			frame.line(apex, right, poly_wire, stroke, white);
			frame.line(apex, mid, poly_wire, thin, white);
			draw_ellipse_ring(frame, [cx, base_y], [rx, ry], 16, poly_wire, thin, white);
		}
		ShelfCommand::CreateTorus => {
			let rx = r * 0.94;
			let ry = r * 0.62;
			let pts: Vec<[f32; 2]> = (0..20)
				.map(|i| {
					let a = std::f32::consts::TAU * (i as f32 / 20.0);
					[cx + rx * a.cos(), cy + ry * a.sin()]
				})
				.collect();
			frame.convex_poly_filled_solid(&pts, poly_left, white);
			let hole_pts: Vec<[f32; 2]> = (0..16)
				.map(|i| {
					let a = std::f32::consts::TAU * (i as f32 / 16.0);
					[cx + rx * 0.42 * a.cos(), cy + ry * 0.36 * a.sin()]
				})
				.collect();
			frame.convex_poly_filled_solid(&hole_pts, hex_rgba(0x2828_28FF), white);
			draw_ellipse_ring(frame, [cx, cy], [rx, ry], 20, poly_wire, stroke, white);
			draw_ellipse_ring(
				frame,
				[cx, cy],
				[rx * 0.42, ry * 0.36],
				16,
				poly_wire,
				thin,
				white,
			);
			draw_ellipse_ring(
				frame,
				[cx, cy - ry * 0.08],
				[rx * 0.72, ry * 0.62],
				16,
				poly_top,
				thin,
				white,
			);
		}
		ShelfCommand::CreatePlane => {
			let tl = [cx - r * 0.56, cy - r * 0.46];
			let tr = [cx + r * 0.88, cy - r * 0.46];
			let br = [cx + r * 0.56, cy + r * 0.52];
			let bl = [cx - r * 0.88, cy + r * 0.52];
			frame.convex_poly_filled_solid(&[tl, tr, br, bl], poly_top, white);
			for i in 0..=3 {
				let t = i as f32 / 3.0;
				let lerp2 =
					|a: [f32; 2], b: [f32; 2], u: f32| [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u];
				frame.line(lerp2(tl, tr, t), lerp2(bl, br, t), poly_wire, thin, white);
				frame.line(lerp2(tl, bl, t), lerp2(tr, br, t), poly_wire, thin, white);
			}
		}
		ShelfCommand::Group => {
			let box_r = Rect::new(
				[cx - r * 0.82, cy - r * 0.72],
				[cx + r * 0.82, cy + r * 0.78],
			);
			frame.rect_stroke(box_r, accent, 0.0, RoundCorners::NONE, stroke, white);
			let inner = Rect::new(
				[cx - r * 0.42, cy - r * 0.32],
				[cx + r * 0.42, cy + r * 0.42],
			);
			frame.filled_rect(inner, white, poly_top);
			frame.rect_stroke(inner, poly_wire, 0.0, RoundCorners::NONE, thin, white);
		}
		ShelfCommand::Duplicate => {
			let back = Rect::new(
				[cx - r * 0.78, cy - r * 0.72],
				[cx + r * 0.28, cy + r * 0.32],
			);
			let front = Rect::new(
				[cx - r * 0.24, cy - r * 0.22],
				[cx + r * 0.82, cy + r * 0.82],
			);
			frame.filled_rect(back, white, poly_right);
			frame.rect_stroke(back, poly_wire, 0.0, RoundCorners::NONE, thin, white);
			frame.filled_rect(front, white, poly_top);
			frame.rect_stroke(front, poly_wire, 0.0, RoundCorners::NONE, stroke, white);
		}
		ShelfCommand::Delete => {
			let d = r * 0.62;
			frame.line(
				[cx - d, cy - d],
				[cx + d, cy + d],
				red,
				(2.2 * scale).max(1.5),
				white,
			);
			frame.line(
				[cx + d, cy - d],
				[cx - d, cy + d],
				red,
				(2.2 * scale).max(1.5),
				white,
			);
		}
		ShelfCommand::CreateDirectionalLight => {
			// Parallel golden rays + arrowheads.
			for offset in [-0.46_f32, 0.0, 0.46] {
				let ox = offset * r;
				let a = [cx + ox - r * 0.36, cy - r * 0.62 + ox * 0.25];
				let b = [cx + ox + r * 0.36, cy + r * 0.56 + ox * 0.25];
				frame.line(a, b, light_gold, (1.6 * scale).max(1.1), white);
				frame.line(
					b,
					[b[0] - r * 0.24, b[1] - r * 0.06],
					light_warm,
					stroke,
					white,
				);
				frame.line(
					b,
					[b[0] - r * 0.02, b[1] - r * 0.26],
					light_warm,
					stroke,
					white,
				);
			}
		}
		ShelfCommand::CreatePointLight => {
			frame.circle_filled([cx, cy], r * 0.40, light_gold, 14, white);
			for i in 0..8 {
				let a = std::f32::consts::TAU * (i as f32 / 8.0);
				frame.line(
					[cx + a.cos() * r * 0.56, cy + a.sin() * r * 0.56],
					[cx + a.cos() * r * 0.94, cy + a.sin() * r * 0.94],
					light_warm,
					stroke,
					white,
				);
			}
		}
		ShelfCommand::CreateSpotLight => {
			let apex = [cx - r * 0.68, cy - r * 0.56];
			let p1 = [cx + r * 0.72, cy - r * 0.08];
			let p2 = [cx + r * 0.14, cy + r * 0.76];
			frame.convex_poly_filled_solid(
				&[apex, p1, p2],
				dim_if_disabled(hex_rgba(0xFFD2_5A66), enabled),
				white,
			);
			frame.line(apex, p1, light_gold, stroke, white);
			frame.line(apex, p2, light_gold, stroke, white);
			frame.line(p1, p2, light_warm, stroke, white);
			frame.circle_filled(apex, r * 0.24, light_gold, 12, white);
		}
		ShelfCommand::CreateCamera => {
			let body = Rect::new(
				[cx - r * 0.84, cy - r * 0.34],
				[cx + r * 0.26, cy + r * 0.56],
			);
			frame.filled_rect(body, white, silver);
			frame.rect_stroke(body, dark_wire, 0.0, RoundCorners::NONE, thin, white);
			frame.circle_filled([cx - r * 0.56, cy - r * 0.56], r * 0.26, silver, 12, white);
			frame.circle_filled([cx - r * 0.04, cy - r * 0.56], r * 0.26, silver, 12, white);
			let lens = [
				[cx + r * 0.26, cy - r * 0.12],
				[cx + r * 0.86, cy - r * 0.40],
				[cx + r * 0.86, cy + r * 0.44],
				[cx + r * 0.26, cy + r * 0.24],
			];
			frame.convex_poly_filled_solid(&lens, accent, white);
		}
		ShelfCommand::SelectEnvironment => {
			// Sky dome + sun + horizon.
			let sky_pts: Vec<[f32; 2]> = (0..=12)
				.map(|i| {
					let a = std::f32::consts::PI + std::f32::consts::PI * (i as f32 / 12.0);
					[cx + r * 0.88 * a.cos(), cy + r * 0.46 + r * 0.88 * a.sin()]
				})
				.collect();
			frame.convex_poly_filled_solid(&sky_pts, poly_left, white);
			frame.circle_filled(
				[cx + r * 0.30, cy - r * 0.14],
				r * 0.24,
				light_gold,
				12,
				white,
			);
			frame.line(
				[cx - r * 0.90, cy + r * 0.46],
				[cx + r * 0.90, cy + r * 0.46],
				silver,
				stroke,
				white,
			);
		}
		ShelfCommand::SelectRenderer => {
			// Three slider tracks with knobs.
			for (idx, pos_t) in [0.30_f32, 0.70, 0.45].into_iter().enumerate() {
				let y = cy + (idx as f32 - 1.0) * r * 0.56;
				frame.line(
					[cx - r * 0.82, y],
					[cx + r * 0.82, y],
					silver,
					stroke,
					white,
				);
				let kx = cx - r * 0.82 + (r * 1.64) * pos_t;
				frame.circle_filled([kx, y], r * 0.22, accent, 10, white);
			}
		}
		ShelfCommand::ToggleGlobalIllumination => {
			// Bounced indirect light ray inside corner.
			frame.line(
				[cx - r * 0.75, cy - r * 0.72],
				[cx - r * 0.75, cy + r * 0.68],
				silver,
				stroke,
				white,
			);
			frame.line(
				[cx - r * 0.75, cy + r * 0.68],
				[cx + r * 0.78, cy + r * 0.68],
				silver,
				stroke,
				white,
			);
			frame.line(
				[cx + r * 0.60, cy - r * 0.62],
				[cx - r * 0.10, cy + r * 0.64],
				light_gold,
				stroke,
				white,
			);
			frame.line(
				[cx - r * 0.10, cy + r * 0.64],
				[cx - r * 0.70, cy - r * 0.10],
				light_warm,
				stroke,
				white,
			);
			frame.circle_filled(
				[cx - r * 0.10, cy + r * 0.64],
				r * 0.18,
				light_gold,
				10,
				white,
			);
		}
		ShelfCommand::ToggleShadows => {
			// Cast ellipse shadow + lit sphere.
			let shadow_pts: Vec<[f32; 2]> = (0..14)
				.map(|i| {
					let a = std::f32::consts::TAU * (i as f32 / 14.0);
					[
						cx + r * 0.24 + r * 0.58 * a.cos(),
						cy + r * 0.54 + r * 0.20 * a.sin(),
					]
				})
				.collect();
			frame.convex_poly_filled_solid(&shadow_pts, dark_wire, white);
			frame.circle_filled([cx - r * 0.22, cy - r * 0.12], r * 0.52, silver, 16, white);
			draw_ellipse_ring(
				frame,
				[cx - r * 0.22, cy - r * 0.12],
				[r * 0.52, r * 0.52],
				16,
				dark_wire,
				thin,
				white,
			);
		}
		ShelfCommand::ToggleAmbientOcclusion => {
			// Crease AO sphere (darkened cavity ring + lit core).
			frame.circle_filled([cx, cy], r * 0.84, dark_wire, 16, white);
			frame.circle_filled([cx, cy], r * 0.60, silver, 16, white);
			frame.circle_filled(
				[cx - r * 0.16, cy - r * 0.16],
				r * 0.26,
				hex_rgba(0xECEC_ECFF),
				12,
				white,
			);
		}
		ShelfCommand::TogglePostFx => {
			// Starburst bloom + film frame.
			let f_rect = Rect::new(
				[cx - r * 0.82, cy - r * 0.64],
				[cx + r * 0.82, cy + r * 0.64],
			);
			frame.rect_stroke(f_rect, silver, 0.0, RoundCorners::NONE, thin, white);
			for i in 0..4 {
				let a = std::f32::consts::FRAC_PI_4 * i as f32;
				let len = if i % 2 == 0 { r * 0.54 } else { r * 0.34 };
				frame.line(
					[cx - a.cos() * len, cy - a.sin() * len],
					[cx + a.cos() * len, cy + a.sin() * len],
					light_gold,
					stroke,
					white,
				);
			}
		}
		ShelfCommand::ToggleJoints => {
			// Classic 3-ring joint sphere + tapered bone pyramid.
			let p0 = [cx - r * 0.52, cy + r * 0.42];
			let p1 = [cx + r * 0.66, cy - r * 0.58];
			let bone = [
				[p0[0] + r * 0.10, p0[1] - r * 0.28],
				p1,
				[p0[0] + r * 0.34, p0[1] + r * 0.04],
			];
			frame.convex_poly_filled_solid(&bone, silver, white);
			frame.line(bone[0], bone[1], dark_wire, thin, white);
			frame.line(bone[1], bone[2], dark_wire, thin, white);
			frame.circle_filled(p0, r * 0.42, silver, 14, white);
			draw_ellipse_ring(frame, p0, [r * 0.42, r * 0.16], 12, dark_wire, thin, white);
			draw_ellipse_ring(frame, p0, [r * 0.18, r * 0.42], 12, dark_wire, thin, white);
			draw_ellipse_ring(frame, p0, [r * 0.42, r * 0.42], 14, dark_wire, thin, white);
		}
		ShelfCommand::ToggleJointAxes => {
			// RGB X/Y/Z axis triad.
			let o = [cx - r * 0.26, cy + r * 0.32];
			frame.line(
				o,
				[o[0] + r * 0.96, o[1] + r * 0.10],
				red,
				(1.8 * scale).max(1.2),
				white,
			);
			frame.line(
				o,
				[o[0], o[1] - r * 0.98],
				green,
				(1.8 * scale).max(1.2),
				white,
			);
			let axis_blue = dim_if_disabled(hex_rgba(0x4C90_E8FF), enabled);
			frame.line(
				o,
				[o[0] - r * 0.48, o[1] + r * 0.48],
				axis_blue,
				(1.8 * scale).max(1.2),
				white,
			);
			frame.circle_filled(o, r * 0.16, silver, 10, white);
		}
		ShelfCommand::TogglePlayback => {
			if active {
				let w = r * 0.30;
				let h = r * 0.72;
				frame.filled_rect(
					Rect::new([cx - w * 1.45, cy - h], [cx - w * 0.45, cy + h]),
					white,
					light_gold,
				);
				frame.filled_rect(
					Rect::new([cx + w * 0.45, cy - h], [cx + w * 1.45, cy + h]),
					white,
					light_gold,
				);
			} else {
				let tri = [
					[cx - r * 0.44, cy - r * 0.68],
					[cx + r * 0.72, cy],
					[cx - r * 0.44, cy + r * 0.68],
				];
				frame.convex_poly_filled_solid(&tri, green, white);
			}
		}
		ShelfCommand::PrevFrame => {
			let bar = Rect::new(
				[cx - r * 0.66, cy - r * 0.62],
				[cx - r * 0.40, cy + r * 0.62],
			);
			frame.filled_rect(bar, white, silver);
			let tri = [
				[cx + r * 0.64, cy - r * 0.62],
				[cx - r * 0.28, cy],
				[cx + r * 0.64, cy + r * 0.62],
			];
			frame.convex_poly_filled_solid(&tri, silver, white);
		}
		ShelfCommand::NextFrame => {
			let bar = Rect::new(
				[cx + r * 0.40, cy - r * 0.62],
				[cx + r * 0.66, cy + r * 0.62],
			);
			frame.filled_rect(bar, white, silver);
			let tri = [
				[cx - r * 0.64, cy - r * 0.62],
				[cx + r * 0.28, cy],
				[cx - r * 0.64, cy + r * 0.62],
			];
			frame.convex_poly_filled_solid(&tri, silver, white);
		}
		ShelfCommand::FocusAnilm => {
			// Neural motion wave + nodes.
			let pts = [
				[cx - r * 0.80, cy + r * 0.28],
				[cx - r * 0.28, cy - r * 0.56],
				[cx + r * 0.28, cy + r * 0.48],
				[cx + r * 0.80, cy - r * 0.34],
			];
			for win in pts.windows(2) {
				frame.line(win[0], win[1], accent, (1.8 * scale).max(1.2), white);
			}
			for pt in pts {
				frame.circle_filled(pt, r * 0.18, light_gold, 10, white);
			}
		}
		ShelfCommand::FocusTimeline => {
			frame.line(
				[cx - r * 0.84, cy],
				[cx + r * 0.84, cy],
				silver,
				stroke,
				white,
			);
			let d = r * 0.44;
			let diamond = [[cx, cy - d], [cx + d, cy], [cx, cy + d], [cx - d, cy]];
			frame.convex_poly_filled_solid(&diamond, light_gold, white);
		}
		ShelfCommand::NewScene => {
			let page = Rect::new(
				[cx - r * 0.62, cy - r * 0.78],
				[cx + r * 0.62, cy + r * 0.78],
			);
			frame.rect_stroke(page, silver, 0.0, RoundCorners::NONE, stroke, white);
			frame.line(
				[cx, cy - r * 0.36],
				[cx, cy + r * 0.36],
				green,
				(1.6 * scale).max(1.2),
				white,
			);
			frame.line(
				[cx - r * 0.36, cy],
				[cx + r * 0.36, cy],
				green,
				(1.6 * scale).max(1.2),
				white,
			);
		}
		ShelfCommand::OpenFile => {
			let tab = Rect::new(
				[cx - r * 0.82, cy - r * 0.62],
				[cx - r * 0.10, cy - r * 0.24],
			);
			let folder = Rect::new(
				[cx - r * 0.82, cy - r * 0.30],
				[cx + r * 0.82, cy + r * 0.64],
			);
			frame.filled_rect(tab, white, light_warm);
			frame.filled_rect(folder, white, light_gold);
			frame.rect_stroke(folder, dark_wire, 0.0, RoundCorners::NONE, thin, white);
		}
		ShelfCommand::ImportFile => {
			let tray = Rect::new(
				[cx - r * 0.76, cy + r * 0.14],
				[cx + r * 0.76, cy + r * 0.72],
			);
			frame.rect_stroke(tray, silver, 0.0, RoundCorners::NONE, stroke, white);
			frame.line(
				[cx, cy - r * 0.76],
				[cx, cy + r * 0.34],
				accent,
				(1.8 * scale).max(1.2),
				white,
			);
			frame.line(
				[cx, cy + r * 0.34],
				[cx - r * 0.36, cy - r * 0.04],
				accent,
				stroke,
				white,
			);
			frame.line(
				[cx, cy + r * 0.34],
				[cx + r * 0.36, cy - r * 0.04],
				accent,
				stroke,
				white,
			);
		}
		ShelfCommand::SaveScene => {
			let disk = Rect::new(
				[cx - r * 0.74, cy - r * 0.74],
				[cx + r * 0.74, cy + r * 0.74],
			);
			frame.filled_rect(disk, white, poly_left);
			frame.rect_stroke(disk, poly_wire, 0.0, RoundCorners::NONE, thin, white);
			frame.filled_rect(
				Rect::new(
					[cx - r * 0.44, cy - r * 0.72],
					[cx + r * 0.36, cy - r * 0.14],
				),
				white,
				silver,
			);
			frame.filled_rect(
				Rect::new(
					[cx - r * 0.46, cy + r * 0.14],
					[cx + r * 0.46, cy + r * 0.70],
				),
				white,
				hex_rgba(0xE6E6_E6FF),
			);
		}
		ShelfCommand::FocusStage => {
			// Stacked USD layers.
			for (i, col) in [(0, poly_top), (1, poly_left), (2, accent)] {
				let y = cy + (i as f32 - 1.0) * r * 0.48;
				let quad = [
					[cx, y - r * 0.24],
					[cx + r * 0.82, y],
					[cx, y + r * 0.24],
					[cx - r * 0.82, y],
				];
				frame.convex_poly_filled_solid(&quad, col, white);
			}
		}
		ShelfCommand::FocusNamespaces => {
			// `ns:` bracket + nodes.
			frame.line(
				[cx - r * 0.62, cy - r * 0.68],
				[cx - r * 0.62, cy + r * 0.68],
				accent,
				stroke,
				white,
			);
			frame.line(
				[cx - r * 0.62, cy - r * 0.20],
				[cx + r * 0.04, cy - r * 0.20],
				accent,
				stroke,
				white,
			);
			frame.line(
				[cx - r * 0.62, cy + r * 0.44],
				[cx + r * 0.04, cy + r * 0.44],
				accent,
				stroke,
				white,
			);
			frame.circle_filled([cx + r * 0.36, cy - r * 0.20], r * 0.26, silver, 12, white);
			frame.circle_filled(
				[cx + r * 0.36, cy + r * 0.44],
				r * 0.26,
				poly_top,
				12,
				white,
			);
		}
	}
}
