//! Editor viewport toolbar and overlays over the shared model image.

use std::time::Instant;

use oa::{
	Error, InputEvent, InputEventKind, Key as InputKey, Result, Texture,
	render::{Camera, SceneAnimation, SceneDisplayMode, ScenePostConfig, ToneMappingMode},
	ui::imgui::{
		Context, Dir, Display, Font, Key as WidgetKey, MouseCursor, Rect, RoundCorners,
		SelectableFlags, SliderFlags, Style, TextFieldStyle, TextureId, hex_rgba,
	},
	ui::{PixelRect, Ui, UiCursor},
};

use crate::editor::tool::{
	DofPickerTool, ModelCameraOverlay, ModelOverlayView, ModelToolView, ModelTransformTool,
	ViewportTool,
};
use oa::{
	ui::imgui::{BakedFont, WidgetTextInput},
	viewer::viewport_mode::{
		DISPLAY_MODES, EXPOSURE_EV_MAX, EXPOSURE_EV_MIN, SCREEN_PERCENTAGE_MAX, SCREEN_PERCENTAGE_MIN,
		SCREEN_PERCENTAGE_PRESETS, SkeletonDisplayOptions, ViewportCameraAction, draw_skeleton_overlay,
	},
};

// The checked atlas ID allocator never issues u64::MAX.
const MODEL: TextureId = TextureId::new(u64::MAX);
const CAMERA_LABEL: &str = "C";
const DISPLAY_FIRST: usize = 2;
pub(in crate::editor) const LIGHT_FIRST: usize = DISPLAY_FIRST + DISPLAY_MODES.len();
pub(in crate::editor) const EFFECT_FIRST: usize = LIGHT_FIRST + 3;
pub(in crate::editor) const ISOLATE_INDEX: usize = EFFECT_FIRST + 5;
const BUTTON_COUNT: usize = ISOLATE_INDEX + 1;
const SEPARATOR_COUNT: usize = 9;
const TOOL_BUTTON_COUNT: usize = 5;

#[derive(Default)]
pub(in crate::editor) struct ImguiViewportAction {
	pub(in crate::editor) display_mode: Option<SceneDisplayMode>,
	pub(in crate::editor) camera: bool,
	pub(in crate::editor) grid: bool,
	pub(in crate::editor) use_all_lights: bool,
	pub(in crate::editor) global_illumination: bool,
	pub(in crate::editor) shadows: bool,
	pub(in crate::editor) anti_aliasing: bool,
	pub(in crate::editor) ambient_occlusion: bool,
	pub(in crate::editor) depth_of_field: bool,
	pub(in crate::editor) ssr: bool,
	pub(in crate::editor) post_fx: bool,
	pub(in crate::editor) tone_mapping: bool,
	pub(in crate::editor) tone_mapping_mode: Option<ToneMappingMode>,
	pub(in crate::editor) isolate_selection: bool,
	pub(in crate::editor) joints: bool,
	pub(in crate::editor) backface_culling: bool,
	pub(in crate::editor) tool: Option<ViewportTool>,
	pub(in crate::editor) exposure: Option<f32>,
	pub(in crate::editor) exposure_auto: Option<bool>,
	pub(in crate::editor) exposure_merging: bool,
	pub(in crate::editor) screen_percentage: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ToolbarField {
	Exposure,
	ScreenPercentage,
}

#[derive(Default, PartialEq, Eq)]
pub(in crate::editor) struct Toolbar {
	/// `Shading` button that opens the X-Ray Joints checkbox.
	pub(in crate::editor) shading: Option<PixelRect>,
	/// [C] [G] [W] [S] [T] [R] [L] [GI] [S] [AA] [AO] [DF] [SR] [PF] [IS] [J]
	pub(in crate::editor) buttons: [Option<PixelRect>; BUTTON_COUNT],
	pub(in crate::editor) separators: [Option<PixelRect>; SEPARATOR_COUNT],
	pub(in crate::editor) exposure_box: Option<PixelRect>,
	pub(in crate::editor) exposure_button: Option<PixelRect>,
	pub(in crate::editor) exposure: Option<PixelRect>,
	pub(in crate::editor) sp_box: Option<PixelRect>,
	pub(in crate::editor) sp_button: Option<PixelRect>,
	pub(in crate::editor) sp_field: Option<PixelRect>,
	/// [TM] [operator ▾] — tone-mapping toggle plus view-transform picker.
	pub(in crate::editor) tm_box: Option<PixelRect>,
	pub(in crate::editor) tm_button: Option<PixelRect>,
	pub(in crate::editor) tm_field: Option<PixelRect>,
	/// Left-side tool buttons in Navigate, Select, Translate, Rotate, Scale order.
	pub(in crate::editor) tool_buttons: [Option<PixelRect>; TOOL_BUTTON_COUNT],
	pub(in crate::editor) right_x: i32,
	pub(in crate::editor) bottom_y: i32,
}

impl Toolbar {
	fn layout(rect: PixelRect, scale: f32, font: &Font) -> Self {
		let px = |value: f32| (value * scale).round().max(1.0) as i32;
		let inset = px(4.0);
		let gap = px(4.0);
		let height = px(22.0);
		let separator = px(8.0);
		let exposure_button_w = px(22.0);
		let exposure_field_w = px(48.0);
		let field_inset = px(2.0);
		let exposure_box_w = exposure_button_w + exposure_field_w + field_inset;
		let sp_button_w = px(24.0);
		let sp_field_w = px(44.0);
		let sp_box_w = sp_button_w + sp_field_w + field_inset;
		let left = rect.x + inset;
		let right = rect.x + rect.w as i32 - inset;
		let bottom = rect.y + rect.h as i32 - inset;
		let mut x = left;
		let mut y = rect.y + inset;
		// Slot 0 is the "Shading" dropdown button (X-Ray Joints checkbox inside
		// its popup); the button strip shifts one slot right.
		let text_size = 12.0 * scale;
		let shading_w = font.line_width("Shading", text_size).ceil() as i32 + px(18.0);
		let tm_button_w = font.line_width("TM", text_size).ceil() as i32 + px(10.0);
		// Longest operator label plus room for the dropdown arrow.
		let tm_field_w = font.line_width("Neutral", text_size).ceil() as i32 + px(22.0);
		let tm_box_w = tm_button_w + tm_field_w + field_inset;
		let mut slots = [None; BUTTON_COUNT + 4];
		let mut separators = [None; SEPARATOR_COUNT];
		for (group, (start, widths)) in [
			(0, [shading_w].as_slice()),
			(1, [height].as_slice()),
			(2, [height].as_slice()),
			(DISPLAY_FIRST + 1, [height; DISPLAY_MODES.len()].as_slice()),
			(LIGHT_FIRST + 1, [height; 3].as_slice()),
			(EFFECT_FIRST + 1, [height; 5].as_slice()),
			(ISOLATE_INDEX + 1, [height].as_slice()),
			(BUTTON_COUNT + 1, [exposure_box_w].as_slice()),
			(BUTTON_COUNT + 2, [sp_box_w].as_slice()),
			(BUTTON_COUNT + 3, [tm_box_w].as_slice()),
		]
		.into_iter()
		.enumerate()
		{
			let group_width = widths.iter().sum::<i32>() + (widths.len() as i32 - 1) * gap;
			if group_width > right - left {
				break;
			}
			let separator_width = if x != left { separator + gap } else { 0 };
			if x + separator_width + group_width > right {
				x = left;
				y += height + gap;
			}
			if y + height > bottom {
				break;
			}
			if x != left {
				separators[group - 1] = Some(PixelRect::new(x, y, separator as u32, height as u32));
				x += separator_width;
			}
			for (slot, &width) in slots[start..].iter_mut().zip(widths) {
				*slot = Some(PixelRect::new(x, y, width as u32, height as u32));
				x += width + gap;
			}
		}
		let exposure_box = slots[BUTTON_COUNT + 1];
		let (exposure_button, exposure) = match exposure_box {
			Some(rect) => (
				Some(PixelRect::new(
					rect.x,
					rect.y,
					exposure_button_w as u32,
					rect.h,
				)),
				Some(PixelRect::new(
					rect.x + exposure_button_w,
					rect.y + field_inset,
					exposure_field_w as u32,
					(rect.h as i32 - 2 * field_inset).max(1) as u32,
				)),
			),
			None => (None, None),
		};
		let sp_box = slots[BUTTON_COUNT + 2];
		let (sp_button, sp_field) = match sp_box {
			Some(rect) => (
				Some(PixelRect::new(rect.x, rect.y, sp_button_w as u32, rect.h)),
				Some(PixelRect::new(
					rect.x + sp_button_w,
					rect.y + field_inset,
					sp_field_w as u32,
					(rect.h as i32 - 2 * field_inset).max(1) as u32,
				)),
			),
			None => (None, None),
		};
		let tm_box = slots[BUTTON_COUNT + 3];
		let (tm_button, tm_field) = match tm_box {
			Some(rect) => (
				Some(PixelRect::new(rect.x, rect.y, tm_button_w as u32, rect.h)),
				Some(PixelRect::new(
					rect.x + tm_button_w,
					rect.y + field_inset,
					tm_field_w as u32,
					(rect.h as i32 - 2 * field_inset).max(1) as u32,
				)),
			),
			None => (None, None),
		};
		let right_x = slots
			.iter()
			.flatten()
			.map(|r| r.x + r.w as i32)
			.max()
			.unwrap_or(rect.x + inset);
		let bottom_y = slots
			.iter()
			.flatten()
			.map(|r| r.y + r.h as i32)
			.max()
			.unwrap_or(rect.y + inset);
		let tool_size = height + gap + separator;
		let mut tool_buttons = [None; TOOL_BUTTON_COUNT];
		let count = tool_buttons.len() as i32;
		let stack_h = count * tool_size + (count - 1) * gap;
		let min_tool_y = bottom_y + px(12.0);
		let centered_y = rect.y + (rect.h as i32 - stack_h) / 2;
		let mut tool_y = centered_y.max(min_tool_y);
		for slot in &mut tool_buttons {
			if left + tool_size <= right && tool_y + tool_size <= bottom {
				*slot = Some(PixelRect::new(
					left,
					tool_y,
					tool_size as u32,
					tool_size as u32,
				));
				tool_y += tool_size + gap;
			}
		}
		Self {
			shading: slots[0],
			buttons: slots[1..BUTTON_COUNT + 1]
				.try_into()
				.expect("toolbar button count"),
			separators,
			exposure_box,
			exposure_button,
			exposure,
			sp_box,
			sp_button,
			sp_field,
			tm_box,
			tm_button,
			tm_field,
			tool_buttons,
			right_x,
			bottom_y,
		}
	}

	fn contains(&self, x: f32, y: f32) -> bool {
		self
			.buttons
			.iter()
			.chain(&self.separators)
			.chain(&self.tool_buttons)
			.chain([
				&self.shading,
				&self.exposure_box,
				&self.sp_box,
				&self.tm_box,
			])
			.flatten()
			.any(|rect| rect.contains(x, y))
	}
}

pub(in crate::editor) struct ImguiViewport {
	context: Context,
	font: Option<BakedFont>,
	pub(in crate::editor) toolbar: Toolbar,
	_msaa_available: bool,
	owns_press: bool,
	text_input: WidgetTextInput,
	sp_text: String,
	active_field: Option<ToolbarField>,
	field_blur: bool,
	exposure_enabled: bool,
	last_frame_at: Option<Instant>,
	smoothed_ms: f32,
	last_fps_update: Option<Instant>,
	fps_label: String,
	pub(in crate::editor) last_scale: f32,
	camera_overlay: Option<Box<dyn ModelCameraOverlay>>,
}

impl ImguiViewport {
	pub(in crate::editor) fn new(
		msaa_available: bool,
		camera_overlay: Option<Box<dyn ModelCameraOverlay>>,
	) -> Self {
		Self {
			context: Context::new("Viewport"),
			font: None,
			toolbar: Toolbar::default(),
			_msaa_available: msaa_available,
			owns_press: false,
			text_input: WidgetTextInput::default(),
			sp_text: String::from("100%"),
			active_field: None,
			field_blur: false,
			exposure_enabled: false,
			last_frame_at: None,
			smoothed_ms: 0.0,
			last_fps_update: None,
			fps_label: String::from("0.0 fps · 0.0 ms"),
			last_scale: 1.0,
			camera_overlay,
		}
	}

	pub(in crate::editor) fn owns_press(&self) -> bool {
		self.owns_press || self.overlay_owns_press()
	}

	fn overlay_owns_press(&self) -> bool {
		self
			.camera_overlay
			.as_ref()
			.is_some_and(|overlay| overlay.owns_press())
	}

	pub(in crate::editor) fn blocks_viewport_pointer(&self, x: f32, y: f32) -> bool {
		self.toolbar.contains(x, y)
			|| self.context.popup_contains([x, y])
			|| self
				.camera_overlay
				.as_ref()
				.is_some_and(|overlay| overlay.blocks_pointer([x, y]))
	}

	pub(in crate::editor) fn drain_camera_actions(&mut self) -> Vec<ViewportCameraAction> {
		self
			.camera_overlay
			.as_mut()
			.map_or_else(Vec::new, |overlay| overlay.drain_actions())
	}

	pub(in crate::editor) fn cancel(&mut self) {
		self.text_input.blur(&mut self.context);
		self.active_field = None;
		self.field_blur = false;
		self.owns_press = false;
		if let Some(overlay) = &mut self.camera_overlay {
			overlay.cancel();
		}
	}

	pub(in crate::editor) fn text_event(
		&mut self,
		event: &InputEvent,
		clipboard: impl FnOnce() -> Option<String>,
	) -> bool {
		self
			.text_input
			.handle(&mut self.context, event, !self.field_blur, clipboard)
	}

	pub(in crate::editor) fn take_clipboard_write(&mut self) -> Option<String> {
		self.context.take_clipboard_write()
	}

	fn field_at(&self, event: &InputEvent) -> Option<ToolbarField> {
		if self.exposure_enabled
			&& self
				.toolbar
				.exposure
				.is_some_and(|rect| rect.contains(event.mouse_x, event.mouse_y))
		{
			return Some(ToolbarField::Exposure);
		}
		if self
			.toolbar
			.sp_field
			.is_some_and(|rect| rect.contains(event.mouse_x, event.mouse_y))
		{
			return Some(ToolbarField::ScreenPercentage);
		}
		None
	}

	pub(in crate::editor) fn update_pointer(&mut self, event: &InputEvent, permit: bool) {
		if let Some(overlay) = &mut self.camera_overlay {
			overlay.update_pointer(event, permit && !self.owns_press);
		}
		match event.kind {
			InputEventKind::WindowBlur => self.cancel(),
			InputEventKind::MouseDown
				if event.button == 1
					&& (!permit || self.field_at(event) != self.active_field)
					&& self.text_input.editing(&self.context) =>
			{
				self.field_blur = true;
			}
			InputEventKind::MouseLeave => self.context.pointer_position([f32::NEG_INFINITY; 2]),
			InputEventKind::MouseMove => {
				self.text_input.sync_modifiers(&mut self.context, event);
				let pos = if (permit || self.owns_press) && !self.overlay_owns_press() {
					[event.mouse_x, event.mouse_y]
				} else {
					[f32::NEG_INFINITY; 2]
				};
				self.context.pointer_position(pos);
			}
			InputEventKind::KeyDown | InputEventKind::KeyUp => {
				self.text_input.sync_modifiers(&mut self.context, event);
				if self.owns_press && event.key == InputKey::Escape {
					self
						.context
						.key_event(WidgetKey::Escape, event.kind == InputEventKind::KeyDown);
				}
			}
			_ => {}
		}
	}

	/// Workspace supplies the captured leaf's button events, including the
	/// release outside the viewport. An existing camera drag gets priority.
	pub(in crate::editor) fn route_button(&mut self, event: &InputEvent, permit: bool) -> bool {
		if !self.owns_press
			&& let Some(overlay) = &mut self.camera_overlay
			&& overlay.route_button(
				event,
				permit && !self.toolbar.contains(event.mouse_x, event.mouse_y),
			) {
			return true;
		}
		let position = [event.mouse_x, event.mouse_y];
		match event.kind {
			InputEventKind::MouseDown | InputEventKind::MouseScroll if self.owns_press => true,
			InputEventKind::MouseScroll
				if permit && event.scroll_x.is_finite() && event.scroll_y.is_finite() =>
			{
				self.context.pointer_position(position);
				self.context.mouse_wheel([event.scroll_x, event.scroll_y])
			}
			// An open popup (e.g. the Shading dropdown) extends below the toolbar
			// into the viewport: route its clicks to imgui so items respond and
			// outside clicks dismiss it without reaching the camera.
			InputEventKind::MouseDown
				if event.button == 1
					&& permit
					&& (self.toolbar.contains(position[0], position[1]) || self.context.has_open_popup()) =>
			{
				self.context.pointer_position(position);
				let ctrl_on_exposure_box = self.exposure_enabled
					&& event.ctrl()
					&& self
						.toolbar
						.exposure_box
						.is_some_and(|rect| rect.contains(position[0], position[1]));
				if let Some(field) = self.field_at(event) {
					if self.active_field != Some(field) && self.text_input.editing(&self.context) {
						self.text_input.finish(&mut self.context);
					}
					self.active_field = Some(field);
					self.field_blur = false;
					self.text_input.press(&mut self.context, event);
				} else if ctrl_on_exposure_box {
					if self.text_input.editing(&self.context) {
						self.text_input.finish(&mut self.context);
					}
					self.active_field = None;
					self.field_blur = false;
					self.text_input.press(&mut self.context, event);
				} else {
					self.text_input.sync_modifiers(&mut self.context, event);
					self.context.left_button(true);
				}
				self.owns_press = true;
				true
			}
			InputEventKind::MouseUp if event.button == 1 && self.owns_press => {
				self.text_input.sync_modifiers(&mut self.context, event);
				self.context.pointer_position(position);
				self.context.left_button(false);
				self.owns_press = false;
				true
			}
			_ => false,
		}
	}

	#[allow(clippy::too_many_arguments)]
	pub(in crate::editor) fn draw(
		&mut self,
		ui: &mut Ui<'_>,
		rect: PixelRect,
		model: Option<&Texture>,
		mode: SceneDisplayMode,
		post: &ScenePostConfig,
		resolved_exposure: f32,
		camera_active: bool,
		grid_on: bool,
		use_all_lights: bool,
		shadows_on: bool,
		isolate_on: bool,
		isolate_enabled: bool,
		joints_on: bool,
		backface_culling: bool,
		has_skeletons: bool,
		skeleton_overlay: Option<(&SceneAnimation, SkeletonDisplayOptions<'_>)>,
		active_tool: ViewportTool,
		dof_picker: &DofPickerTool,
		marquee_rect: Option<Rect>,
		tool_overlay: Option<(&mut (dyn ModelTransformTool + 'static), ModelToolView<'_>)>,
		screen_percentage: u32,
		show_fps: bool,
		updating: bool,
		camera: &Camera,
	) -> Result<ImguiViewportAction> {
		let now = Instant::now();
		if let Some(prev) = self.last_frame_at {
			let dt_ms = (now.saturating_duration_since(prev).as_secs_f32() * 1000.0).clamp(0.1, 1000.0);
			self.smoothed_ms = if self.smoothed_ms <= 0.0 {
				dt_ms
			} else {
				self.smoothed_ms * 0.88 + dt_ms * 0.12
			};
			let should_refresh = self
				.last_fps_update
				.is_none_or(|last| now.saturating_duration_since(last).as_millis() >= 150);
			if should_refresh {
				let fps = 1000.0 / self.smoothed_ms.max(0.1);
				self.fps_label = format!("{fps:.1} fps · {:.1} ms", self.smoothed_ms);
				self.last_fps_update = Some(now);
			}
		}
		self.last_frame_at = Some(now);
		let [width, height] = ui
			.compose_extent()
			.ok_or_else(|| Error::failed_precondition("Ui is closed"))?;
		let scale = ui.content_scale();
		self.last_scale = scale;
		let display = Display {
			origin: [0.0; 2],
			size: [width as f32, height as f32],
			// SDL positions arrive in drawable pixels, as do Workspace bounds.
			framebuffer_scale: [1.0; 2],
		};
		let mut dark = Style::dark_modern().scaled(scale);
		// The Shading dropdown reads as part of the toolbar button, not a window.
		dark.colors.popup_bg = dark.colors.button;
		// Neutral hovers, lifted to the grab greys so they read on the
		// button-colored popup background.
		dark.colors.header_hovered = hex_rgba(0x4F4F_4FFF);
		dark.colors.header_active = hex_rgba(0x5A5A_5AFF);
		let size = 12.0 * scale;
		self.context.set_font_size(size);
		self.context.set_style(dark.clone());
		let font = ui.imgui_font(&mut self.font, size)?;
		let atlas = font.font();
		let toolbar = Toolbar::layout(rect, scale, atlas);
		let lit = mode.is_lit();
		if self.toolbar != toolbar {
			// A pressed widget can move when the dock wraps or changes scale.
			self.text_input.finish(&mut self.context);
			self.active_field = None;
			self.field_blur = false;
			self.toolbar = toolbar;
		}
		self.exposure_enabled = lit;
		let editing_before = self.context.text_input_area().is_some();
		if !editing_before || self.active_field != Some(ToolbarField::ScreenPercentage) {
			self.sp_text = format!("{screen_percentage}%");
		}
		let clip = to_bounds(rect);
		let colors = [
			dark.colors.button,
			dark.colors.button_hovered,
			dark.colors.button_active,
		];
		let on_colors = [
			dark.colors.button_active,
			dark.colors.slider_grab_active,
			dark.colors.button_active,
		];
		let text = dark.colors.text;
		let muted = dark.colors.text_disabled;
		let mut frame = self.context.frame(display, clip);
		frame.set_layout(clip.min(), [4.0 * scale; 2]);
		if model.is_some() {
			frame.image_sized([rect.w as f32, rect.h as f32], MODEL);
		}
		if let Some((animation, skel_opts)) = skeleton_overlay {
			draw_skeleton_overlay(
				&mut frame,
				atlas.white_texel(),
				animation,
				camera,
				rect,
				scale,
				skel_opts,
			);
		}
		if let Some(mrect) = marquee_rect
			&& mrect.width() >= 1.0
			&& mrect.height() >= 1.0
		{
			frame.filled_rect(mrect, atlas.white_texel(), hex_rgba(0x3A7F_E02A));
			frame.rect_stroke(
				mrect,
				hex_rgba(0x52A8_FFE0),
				0.0,
				RoundCorners::NONE,
				(1.5 * scale).max(1.0),
				atlas.white_texel(),
			);
		}
		if let Some((tool, view)) = tool_overlay {
			tool.draw(view, &mut frame, atlas, size);
		}
		let mut action = ImguiViewportAction::default();
		if let Some(shading) = self.toolbar.shading {
			let bounds = to_bounds(shading);
			frame.filled_rect(bounds, atlas.white_texel(), colors[0]);
			frame.with_menu_in_rect("Shading", bounds, atlas, size, |frame| {
				// menu_item rows (not bare checkboxes): full-row hover like the
				// node palette, checkmark in the trailing column.
				action.backface_culling =
					frame.menu_item("Backface Culling", "", backface_culling, true, atlas, size);
				frame.set_item_tooltip("Hide backfaces of single-sided opaque meshes.", atlas, size);
				if has_skeletons {
					action.joints = frame.menu_item("X-Ray Joints", "", joints_on, true, atlas, size);
					frame.set_item_tooltip(
						"Draw joints through scene geometry. When off, joints depth-sort like normal geometry.",
						atlas,
						size,
					);
				}
			});
		}
		let button = |frame: &mut oa::ui::imgui::Frame<'_>,
		              rect_opt: Option<PixelRect>,
		              label: &str,
		              tooltip: &str,
		              on: bool,
		              enabled: bool| {
			let Some(rect) = rect_opt else {
				return false;
			};
			let bounds = to_bounds(rect);
			if !enabled {
				frame.filled_rect(bounds, atlas.white_texel(), colors[0]);
				frame.label(label, atlas, size, bounds, [0.5; 2], muted);
				if bounds.contains(frame.mouse_pos()) {
					show_tooltip(frame, tooltip, atlas, size, dark.colors.text_disabled);
				}
				return false;
			}
			let extent = [rect.w as f32, rect.h as f32];
			frame.set_cursor(bounds.min());
			let pressed = frame.with_child(label, extent, |frame| {
				let pressed = frame.button_sized(
					label,
					extent,
					atlas.white_texel(),
					if on { on_colors } else { colors },
				);
				frame.label(label, atlas, size, bounds, [0.5; 2], text);
				pressed
			});
			if bounds.contains(frame.mouse_pos())
				&& !frame.is_mouse_down(oa::ui::imgui::MouseButton::Left)
			{
				show_tooltip(frame, tooltip, atlas, size, dark.colors.text);
			}
			pressed
		};
		action.camera = button(
			&mut frame,
			self.toolbar.buttons[0],
			CAMERA_LABEL,
			"Active Camera",
			camera_active,
			true,
		);
		action.grid = button(
			&mut frame,
			self.toolbar.buttons[1],
			"G##grid",
			"Toggle Grid (G)",
			grid_on,
			true,
		);
		for (index, (_, display_mode, name, tip)) in DISPLAY_MODES.iter().enumerate() {
			let label = format!("{}##{name}", &name[..1]);
			if button(
				&mut frame,
				self.toolbar.buttons[DISPLAY_FIRST + index],
				&label,
				tip,
				*display_mode == mode,
				true,
			) {
				action.display_mode = Some(*display_mode);
			}
		}
		let rendered = mode == SceneDisplayMode::Rendered;
		action.use_all_lights = button(
			&mut frame,
			self.toolbar.buttons[LIGHT_FIRST],
			"L##all-lights",
			"Use All Lights (Studio Rig & IBL)",
			use_all_lights && lit,
			lit,
		);
		action.global_illumination = button(
			&mut frame,
			self.toolbar.buttons[LIGHT_FIRST + 1],
			"GI",
			"Global Illumination (World Probe GI & SSGI)",
			(post.world_gi || post.indirect_lighting) && lit,
			lit,
		);
		action.shadows = button(
			&mut frame,
			self.toolbar.buttons[LIGHT_FIRST + 2],
			"S##shadows",
			"Toggle Shadows",
			shadows_on && lit,
			lit,
		);
		action.anti_aliasing = button(
			&mut frame,
			self.toolbar.buttons[EFFECT_FIRST],
			"AA",
			"Anti-Aliasing (TAA / MSAA)",
			post.taa || post.msaa_samples > 1,
			true,
		);
		action.ambient_occlusion = button(
			&mut frame,
			self.toolbar.buttons[EFFECT_FIRST + 1],
			"AO",
			"Ambient Occlusion",
			post.ambient_occlusion,
			lit,
		);
		action.depth_of_field = button(
			&mut frame,
			self.toolbar.buttons[EFFECT_FIRST + 2],
			"DF",
			"Depth of Field",
			post.depth_of_field && lit,
			lit,
		);
		action.ssr = button(
			&mut frame,
			self.toolbar.buttons[EFFECT_FIRST + 3],
			"SR",
			"Screen-Space Reflections",
			post.ssr && rendered,
			rendered,
		);
		action.post_fx = button(
			&mut frame,
			self.toolbar.buttons[EFFECT_FIRST + 4],
			"PF",
			"Post FX (Bloom, Vignette & Chroma)",
			post.enabled,
			lit,
		);
		action.isolate_selection = button(
			&mut frame,
			self.toolbar.buttons[ISOLATE_INDEX],
			"IS",
			"Isolate Selection",
			isolate_on,
			isolate_enabled,
		);

		for separator in self.toolbar.separators.into_iter().flatten() {
			let bounds = to_bounds(separator);
			let sep_x = ((bounds.min()[0] + bounds.max()[0]) * 0.5).round();
			frame.filled_rect(bounds, atlas.white_texel(), colors[0]);
			frame.line(
				[sep_x, bounds.min()[1] + 5.0 * scale],
				[sep_x, bounds.max()[1] - 5.0 * scale],
				muted,
				(2.0 * scale).round().max(2.0),
				atlas.white_texel(),
			);
		}
		if let Some(exposure_box) = self.toolbar.exposure_box {
			frame.filled_rect(to_bounds(exposure_box), atlas.white_texel(), colors[0]);
		}
		if let Some(exposure) = self.toolbar.exposure {
			let bounds = to_bounds(exposure);
			// The field reads the resolved exposure as EV stops (UE's EV100
			// convention: +1 = one stop darker). While `exposure_auto` the
			// resolved value is the live metered factor; Ctrl+Drag or typing
			// pins a fixed EV and drops metering (UE "Fixed Exposure").
			let ev_resolved = -resolved_exposure.log2();
			if lit {
				let exposure_id = frame.id("##viewport-exposure");
				let ctrl_drag_bounds = self.toolbar.exposure_box.map_or(bounds, to_bounds);
				let mut ev_val = ev_resolved;
				if frame.input_f32_ctrl_drag_in_box(
					exposure_id,
					bounds,
					ctrl_drag_bounds,
					&mut ev_val,
					0.0,
					EXPOSURE_EV_MIN,
					EXPOSURE_EV_MAX,
					1,
					SliderFlags::ALWAYS_CLAMP.or(SliderFlags::SHOW_SIGN),
					atlas,
					size,
				) || ev_val != ev_resolved
				{
					action.exposure = Some(ev_val.clamp(EXPOSURE_EV_MIN, EXPOSURE_EV_MAX));
					action.exposure_auto = Some(false);
					action.exposure_merging = self.owns_press;
				}
			} else {
				frame.rect_filled_rounded(
					bounds,
					dark.colors.frame_bg,
					dark.frame_rounding,
					RoundCorners::ALL,
					atlas.white_texel(),
				);
				frame.rect_stroke(
					bounds,
					dark.colors.border,
					dark.frame_rounding,
					RoundCorners::ALL,
					1.0,
					atlas.white_texel(),
				);
				let readout = format!("{ev_resolved:+.1}");
				let pad_x = 4.0 * scale;
				let inner = Rect::new(
					[bounds.min()[0] + pad_x, bounds.min()[1]],
					[bounds.max()[0] - pad_x, bounds.max()[1]],
				);
				frame.label(&readout, atlas, size, inner, [0.0, 0.5], muted);
			}
		}
		if button(
			&mut frame,
			self.toolbar.exposure_button,
			"E##exposure",
			"Auto Exposure (click to toggle metering · Ctrl+Drag the field for a fixed EV)",
			lit && post.exposure_auto,
			lit,
		) {
			// Toggling off freezes the fixed EV at the current adapted value —
			// `post.exposure` tracks the metered EV while auto runs.
			action.exposure_auto = Some(!post.exposure_auto);
			action.exposure_merging = false;
		}

		// SP [100%] — Screen Percentage control for high-DPI viewport scaling.
		if let Some(sp_box) = self.toolbar.sp_box {
			frame.filled_rect(to_bounds(sp_box), atlas.white_texel(), colors[0]);
		}
		if button(
			&mut frame,
			self.toolbar.sp_button,
			"SP##screen-pct",
			"Screen Percentage (Click to cycle 100 / 75 / 50 / 25%)",
			screen_percentage < SCREEN_PERCENTAGE_MAX,
			true,
		) {
			action.screen_percentage = Some(next_screen_percentage(screen_percentage));
		}
		if let Some(sp_field) = self.toolbar.sp_field {
			let bounds = to_bounds(sp_field);
			frame.set_cursor(bounds.min());
			frame.input_text(
				"##viewport-sp",
				"",
				&mut self.sp_text,
				sp_field.w as f32,
				atlas,
				&TextFieldStyle {
					size,
					padding: [4.0 * scale, ((sp_field.h as f32 - size) * 0.5).max(0.0)],
					background: dark.colors.frame_bg,
					text,
					hint: muted,
					selection: dark.colors.text_selected_bg,
					auto_select_all: true,
				},
			);
			frame.rect_stroke(
				bounds,
				dark.colors.border,
				dark.frame_rounding,
				RoundCorners::ALL,
				1.0,
				atlas.white_texel(),
			);
		}

		// TM [operator ▾] — tone-mapping toggle plus a view-transform picker,
		// Maya viewport style: the button toggles, the field picks the
		// operator the resolve applies while enabled.
		if let Some(tm_box) = self.toolbar.tm_box {
			frame.filled_rect(to_bounds(tm_box), atlas.white_texel(), colors[0]);
		}
		action.tone_mapping = button(
			&mut frame,
			self.toolbar.tm_button,
			"TM##tone-mapping",
			"Tone Mapping (click to toggle · field picks the operator)",
			post.tone_mapping,
			lit,
		);
		if let Some(tm_field) = self.toolbar.tm_field {
			const TONE_MODES: [(ToneMappingMode, &str); 3] = [
				(ToneMappingMode::Srgb, "sRGB"),
				(ToneMappingMode::Aces, "ACES"),
				(ToneMappingMode::KhronosNeutral, "Neutral"),
			];
			let mode_label = TONE_MODES
				.iter()
				.find(|(mode, _)| *mode == post.tone_mapping_mode)
				.map_or("?", |(_, label)| label);
			let bounds = to_bounds(tm_field);
			if lit {
				// Same frame + sharp filled arrow the properties combos draw.
				if let Some(picked) = frame
					.with_combo_in_rect(
						"##tone-mapping-mode",
						mode_label,
						bounds,
						atlas,
						size,
						|frame| {
							let mut picked = None;
							for (mode, label) in TONE_MODES {
								if frame.selectable(
									label,
									post.tone_mapping_mode == mode,
									SelectableFlags::NONE,
									[0.0; 2],
									atlas,
									size,
								) {
									picked = Some(mode);
								}
							}
							picked
						},
					)
					.flatten()
				{
					action.tone_mapping_mode = Some(picked);
				}
			} else {
				frame.rect_filled_rounded(
					bounds,
					dark.colors.frame_bg,
					dark.frame_rounding,
					RoundCorners::ALL,
					atlas.white_texel(),
				);
				frame.rect_stroke(
					bounds,
					dark.colors.border,
					dark.frame_rounding,
					RoundCorners::ALL,
					1.0,
					atlas.white_texel(),
				);
				if bounds.contains(frame.mouse_pos()) {
					show_tooltip(
						&mut frame,
						"Tone Mapping operator",
						atlas,
						size,
						dark.colors.text_disabled,
					);
				}
				let pad_x = 4.0 * scale;
				let inner = Rect::new(
					[bounds.min()[0] + pad_x, bounds.min()[1]],
					[bounds.max()[0] - pad_x, bounds.max()[1]],
				);
				frame.label(mode_label, atlas, size, inner, [0.0, 0.5], muted);
				let arrow_sz = size * 0.85;
				frame.arrow(
					[
						bounds.max()[0] - bounds.height() + (bounds.height() - arrow_sz) * 0.5,
						bounds.min()[1] + (bounds.height() - arrow_sz) * 0.5,
					],
					arrow_sz,
					muted,
					Dir::Down,
					atlas.white_texel(),
				);
			}
		}

		let tool_specs: [_; TOOL_BUTTON_COUNT] = [
			(
				ViewportTool::Navigate,
				"N##tool-navigate",
				"N",
				"Navigation Tool (N)",
				"Navigation Tool (N) — Active (Drag to navigate without Alt)",
			),
			(
				ViewportTool::Select,
				"S##tool-select",
				"S",
				"Select Tool (Q)",
				"Select Tool (Q) — Active (Drag to box-select, Alt+drag to navigate)",
			),
			(
				ViewportTool::Translate,
				"T##tool-translate",
				"T",
				"Translate Tool (W)",
				"Translate Tool (W) — Active (Drag a handle, joint, or mesh; Alt+drag to navigate)",
			),
			(
				ViewportTool::Rotate,
				"R##tool-rotate",
				"R",
				"Rotate Tool (E)",
				"Rotate Tool (E) — Active (Drag gizmo rings, Alt+drag to navigate)",
			),
			(
				ViewportTool::Scale,
				"S##tool-scale",
				"S",
				"Scale Tool (R)",
				"Scale Tool (R) — Active (Drag gizmo handles, Alt+drag to navigate)",
			),
		];
		let tool_rounding = 0.0;
		for (slot_rect, (tool, id, glyph, tip_idle, tip_active)) in
			self.toolbar.tool_buttons.into_iter().zip(tool_specs)
		{
			let Some(tool_rect) = slot_rect else {
				continue;
			};
			let is_on = active_tool == tool;
			let bounds = to_bounds(tool_rect);
			let extent = [tool_rect.w as f32, tool_rect.h as f32];
			let tool_colors = if is_on { on_colors } else { colors };
			frame.set_cursor(bounds.min());
			let pressed = frame.with_child(id, extent, |frame| {
				let pressed = frame.button_sized(id, extent, atlas.white_texel(), tool_colors);
				frame.rect_stroke(
					bounds,
					if is_on {
						hex_rgba(0x52A8_FFFF)
					} else {
						dark.colors.border
					},
					tool_rounding,
					RoundCorners::ALL,
					(1.0 * scale).max(1.0),
					atlas.white_texel(),
				);
				frame.label(glyph, atlas, size * 1.18, bounds, [0.5; 2], text);
				pressed
			});
			if bounds.contains(frame.mouse_pos())
				&& !frame.is_mouse_down(oa::ui::imgui::MouseButton::Left)
			{
				show_tooltip(
					&mut frame,
					if is_on { tip_active } else { tip_idle },
					atlas,
					size,
					dark.colors.text,
				);
			}
			if pressed {
				action.tool = Some(tool);
			}
		}

		if show_fps {
			let inset = (4.0 * scale).round();
			let gap = (6.0 * scale).round();
			let pad_x = (8.0 * scale).round();
			let badge_h = (20.0 * scale).round();
			let text_w = atlas.line_width(&self.fps_label, size);
			let badge_w = (text_w + pad_x * 2.0).ceil();
			let by = self.toolbar.bottom_y as f32 + gap;
			let overlaps_tools =
				self.toolbar.tool_buttons[0].is_some_and(|r| (r.y as f32) < by + badge_h + gap);
			let bx = if overlaps_tools {
				self.toolbar.tool_buttons[0]
					.map_or(clip.min()[0] + inset, |r| (r.x + r.w as i32) as f32 + gap)
			} else {
				clip.min()[0] + inset
			};
			if by + badge_h <= clip.max()[1] - inset {
				let badge = Rect::new(
					[bx, by],
					[(bx + badge_w).min(clip.max()[0] - inset), by + badge_h],
				);
				frame.rect_filled_rounded(
					badge,
					hex_rgba(0x0000_0080),
					0.0,
					RoundCorners::NONE,
					atlas.white_texel(),
				);
				frame.label(
					&self.fps_label,
					atlas,
					size,
					badge,
					[0.5; 2],
					hex_rgba(0xFFFF_FFFF),
				);
			}
		}

		if let Some(overlay) = &mut self.camera_overlay {
			overlay.draw(
				ModelOverlayView {
					camera,
					rect,
					toolbar_edge: [self.toolbar.right_x, self.toolbar.bottom_y],
					scale,
				},
				&mut frame,
				atlas,
				size,
			);
		}

		dof_picker.draw_hint(&mut frame, atlas, size, scale, clip);

		if updating {
			let status = "Updating…";
			let inset = (4.0 * scale).round();
			let bounds = Rect::new(
				[
					clip.min()[0] + inset,
					(clip.max()[1] - size - inset).max(clip.min()[1]),
				],
				[clip.max()[0] - inset, clip.max()[1] - inset],
			);
			frame.label(status, atlas, size, bounds, [0.0, 0.5], muted);
		}
		let requested_cursor = frame.mouse_cursor();
		ui.draw_imgui(frame, |id| {
			if id == MODEL {
				model.map(|texture| (texture, true))
			} else {
				font.resolve(id)
			}
		})?;
		if requested_cursor == MouseCursor::ResizeEW {
			ui.set_cursor(UiCursor::ResizeHorizontal);
		}

		let editing_after = self.context.text_input_area().is_some();
		let blur = self.field_blur && !self.context.has_pending_input();
		if blur {
			if self.active_field == Some(ToolbarField::Exposure) {
				if let Some(val) =
					self
						.context
						.finish_temp_input_f32(EXPOSURE_EV_MIN, EXPOSURE_EV_MAX, true)
					&& val != -resolved_exposure.log2()
				{
					action.exposure = Some(val);
					action.exposure_auto = Some(false);
					action.exposure_merging = false;
				}
				self.active_field = None;
			} else {
				self.context.end_text_input();
			}
			self.field_blur = false;
		}
		if (editing_before && !editing_after) || (blur && editing_after) {
			match self.active_field.take() {
				Some(ToolbarField::Exposure) => {}
				Some(ToolbarField::ScreenPercentage) => {
					let trimmed = self.sp_text.trim().trim_end_matches('%').trim();
					action.screen_percentage = trimmed
						.parse::<f32>()
						.ok()
						.filter(|value| value.is_finite())
						.map(|value| (value.round() as u32).clamp(SCREEN_PERCENTAGE_MIN, SCREEN_PERCENTAGE_MAX))
						.filter(|&value| value != screen_percentage);
				}
				None => {}
			}
		}
		self.text_input.finish_frame(&self.context, ui, scale);
		Ok(action)
	}
}

fn show_tooltip(
	frame: &mut oa::ui::imgui::Frame<'_>,
	text: &str,
	font: &oa::ui::imgui::Font,
	size: f32,
	color: u32,
) {
	frame.with_tooltip(font, |frame| {
		let w = font.line_width(text, size);
		let rect = frame.item_rect([w, size]);
		frame.label(text, font, size, rect, [0.0, 0.5], color);
	});
}

fn next_screen_percentage(current: u32) -> u32 {
	for &preset in &SCREEN_PERCENTAGE_PRESETS {
		if preset < current {
			return preset;
		}
	}
	SCREEN_PERCENTAGE_PRESETS[0]
}

fn to_bounds(rect: PixelRect) -> Rect {
	Rect::new(
		[rect.x as f32, rect.y as f32],
		[rect.x as f32 + rect.w as f32, rect.y as f32 + rect.h as f32],
	)
}
