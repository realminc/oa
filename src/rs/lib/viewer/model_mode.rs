//! Interactive model inspection over the OA indexed scene renderer.

use std::{
	cell::RefCell,
	collections::{HashMap, HashSet},
	path::Path,
	rc::Rc,
};

use crate::{
	Color, Error, Result, Runtime,
	input::{CameraGesture, CameraNavigationConfig, CameraPreset, InputEvent, InputEventKind, Key},
	render::{
		Aabb, Camera, GlbDisplayMode, GlbScene, Material, RenderFrame, Renderer, RendererConfig, Scene,
		SceneGridConfig, SceneNode, ScenePostConfig, compile_scene_packets, load_glb, load_gltf,
		renderer::StudioLighting,
	},
	runtime::RuntimeHandle,
	ui::{
		PixelRect, TextLayoutConfig, Ui, UiDirection, UiIcon, UiIconButtonStyle, UiPropertyRowConfig,
		UiScrollConfig, UiStyle, UiTreeRowConfig,
	},
	vlm::{Mat4, RotationOrder, Vec3},
};

use super::{
	ViewerConfig, environment, overlay,
	workspace::{Workspace, WorkspaceItem, WorkspaceNode},
};

#[cfg(test)]
#[path = "../../../../test/rs/render/model_mode_unit.rs"]
mod tests;

const OA_FOV: f32 = 35.0;
const OA_ANGLE: Vec3 = Vec3 {
	x: 0.32,
	y: 0.18,
	z: 1.0,
};
/// Transparent clear lets the media canvas gradient show through the scene.
const OA_CLEAR_COLOR: Color = Color {
	r: 0.0,
	g: 0.0,
	b: 0.0,
	a: 0.0,
};

pub(super) const DISPLAY_MODES: [(Key, GlbDisplayMode, &str, &str); 4] = [
	(
		Key::Num4,
		GlbDisplayMode::Wireframe,
		"Wireframe",
		"Wireframe (4)",
	),
	(Key::Num5, GlbDisplayMode::Shaded, "Shaded", "Shaded (5)"),
	(
		Key::Num6,
		GlbDisplayMode::Textured,
		"Textured",
		"Textured (6)",
	),
	(
		Key::Num7,
		GlbDisplayMode::Rendered,
		"Rendered",
		"Rendered (7)",
	),
];

/// Docked model-inspection workspace: the renderer stays on `ModelMode` while
/// the viewport, outliner and attribute panes share `Rc<RefCell<ModelShared>>`
/// and compose through `Workspace` so the dock serializes via
/// `Workspace::to_json`.
pub(super) struct ModelMode<'runtime> {
	runtime: &'runtime Runtime,
	renderer: Renderer<'runtime>,
	shared: Rc<RefCell<ModelShared>>,
	workspace: Workspace,
}

/// State shared between the model panes.
pub(super) struct ModelShared {
	asset: GlbScene,
	orbit: Orbit,
	bounds: Aabb,
	rows: Vec<NodeRow>,
	selected: ModelSelection,
	frame: Option<RenderFrame>,
	display_mode: GlbDisplayMode,
	config: ViewerConfig,
	/// Ground-grid pass parameters for the scene frame.
	grid: SceneGridConfig,
	/// HDR resolve parameters; the artistic stages apply in Rendered mode.
	post: ScenePostConfig,
	studio: StudioLighting,
	environment_path: String,
	environment_error: Option<String>,
	/// Viewport leaf rect recorded by the viewport pane's render; drives the
	/// renderer target size and frame-fit aspect on the next update.
	viewport_rect: PixelRect,
	dirty: bool,
	/// Whether pointer drags may start (viewer chrome owns the event otherwise).
	permit_start: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ModelSelection {
	Camera,
	Studio,
	Node(usize),
}

impl ModelSelection {
	fn node(self) -> Option<usize> {
		match self {
			Self::Node(index) => Some(index),
			_ => None,
		}
	}
}

pub(super) const VIEWPORT_ROWS: [(ModelSelection, &str, &str, UiIcon); 2] = [
	(ModelSelection::Camera, "persp", "camera", UiIcon::Camera),
	(ModelSelection::Studio, "Dome Light", "light", UiIcon::Light),
];

pub(super) struct NodeRow {
	pub(super) parent: Option<usize>,
	pub(super) depth: i32,
	pub(super) bounds: Option<Aabb>,
	pub(super) has_children: bool,
	pub(super) expanded: bool,
}

struct Orbit {
	camera: Camera,
	pivot: Vec3,
	radius: f32,
	/// Fixed depth span behind the orbit distance: far = distance + span.
	depth_span: f32,
	navigation: CameraNavigationConfig,
	drag_gesture: Option<CameraGesture>,
}

impl Orbit {
	fn fit(
		bounds: Aabb,
		aspect: f32,
		direction: Vec3,
		clip_bounds: Aabb,
		projection: (f32, CameraNavigationConfig),
	) -> Result<Self> {
		let (fov, navigation) = projection;
		let pivot = bounds.center();
		let radius = (bounds.extent().length() * 0.5).max(1.0e-4);
		let clip_radius = clip_bounds.extent().length() * 0.5;
		let half_y = (fov / 2.0).to_radians();
		let half_x = (half_y.tan() * aspect).atan();
		let distance = radius * 1.12 / half_x.min(half_y).sin();
		let near = (radius * 0.005).max(1.0e-6);
		let depth_span = (pivot - clip_bounds.center()).length() + clip_radius * 96.0 + radius * 96.0;
		let far = distance + depth_span;
		let unit = direction
			.try_normalized()
			.ok_or_else(|| Error::invalid_argument("invalid model camera direction"))?;
		let eye = pivot + unit * distance;
		let mut camera = Camera::new_perspective(eye, pivot, fov, aspect, near, far);
		camera.set_orbit_target(pivot);
		camera.validate()?;
		if !eye.is_finite() || !(eye - pivot).length().is_finite() || (eye - pivot).length() < near {
			return Err(Error::invalid_argument(
				"model bounds cannot be framed at FP32 camera precision",
			));
		}
		Ok(Self {
			camera,
			pivot,
			radius,
			depth_span,
			navigation,
			drag_gesture: None,
		})
	}

	fn handle(&mut self, event: &InputEvent, rect: PixelRect, permit_start: bool) -> bool {
		let inside = permit_start && rect.contains(event.mouse_x, event.mouse_y);
		let height = rect.h.max(1) as f32;
		match event.kind {
			InputEventKind::MouseDown if inside && matches!(event.button, 1..=3) => {
				self.drag_gesture = self.navigation.gesture(event.button, event.modifiers);
			}
			InputEventKind::MouseUp if matches!(event.button, 1..=3) => self.drag_gesture = None,
			InputEventKind::MouseMove if event.mouse_dx.is_finite() && event.mouse_dy.is_finite() => {
				match self.drag_gesture {
					Some(CameraGesture::Orbit) => {
						let degrees = self.navigation.orbit_degrees_per_viewport;
						let offset = self.camera.position() - self.pivot;
						let pitch = (offset.y / offset.length())
							.clamp(-1.0, 1.0)
							.asin()
							.to_degrees();
						let delta = degrees * event.mouse_dy / height;
						let yaw = -degrees * event.mouse_dx / height;
						self
							.camera
							.orbit_yaw_pitch(yaw, pitch - (pitch + delta).clamp(-88.0, 88.0));
					}
					Some(CameraGesture::Pan) => {
						let camera = &mut self.camera;
						let distance = (camera.position() - self.pivot).length();
						let units =
							2.0 * distance * (camera.effective_fov_y() * 0.5).to_radians().tan() / height;
						let delta = camera.transform().right() * (-event.mouse_dx * units)
							+ camera.transform().up() * (event.mouse_dy * units);
						let pivot = self.pivot + delta;
						let eye = camera.position() + delta;
						if !pivot.is_finite() || !eye.is_finite() {
							return false;
						}
						self.pivot = pivot;
						camera.set_position(eye);
						camera.set_orbit_target(pivot);
					}
					Some(CameraGesture::Dolly) => {
						let delta = self.navigation.dolly_log_delta(
							event.mouse_dx,
							event.mouse_dy,
							rect.w.max(1) as f32,
							height,
						);
						if delta == 0.0 {
							return false;
						}
						self.dolly(delta);
					}
					None => return false,
				}
				return true;
			}
			InputEventKind::MouseScroll if inside && event.scroll_y.is_finite() => {
				self.dolly(self.navigation.wheel_log_delta(event.scroll_y));
				return true;
			}
			_ => {}
		}
		false
	}

	fn dolly(&mut self, logarithmic_delta: f32) {
		let old = (self.camera.position() - self.pivot).length();
		// Scenes can be arbitrarily large: cap only one gesture's magnitude
		// and keep a nonzero orbit distance. Near/far track the distance so
		// far-out views keep the scene and close-ups keep depth precision.
		let distance = (old * logarithmic_delta.clamp(-4.0, 4.0).exp()).max(self.radius * 1.0e-6);
		self.camera.set_orbit_distance(distance);
		self.camera.set_perspective(
			OA_FOV,
			self.camera.aspect(),
			(distance * 0.001).max(1.0e-9),
			distance + self.depth_span,
		);
	}
}

impl<'runtime> ModelMode<'runtime> {
	pub(super) fn open(
		runtime: &'runtime Runtime,
		path: &Path,
		viewport: PixelRect,
		navigation: CameraNavigationConfig,
	) -> Result<Self> {
		Self::open_with_mode(
			runtime,
			path,
			viewport,
			navigation,
			GlbDisplayMode::Textured,
		)
	}

	fn open_with_mode(
		runtime: &'runtime Runtime,
		path: &Path,
		viewport: PixelRect,
		navigation: CameraNavigationConfig,
		display_mode: GlbDisplayMode,
	) -> Result<Self> {
		let host = match path.extension().and_then(|ext| ext.to_str()) {
			Some(ext) if ext.eq_ignore_ascii_case("gltf") => load_gltf(path)?,
			_ => load_glb(path)?,
		};
		let (reduced_images, omitted_lines) = host.preview_adjustments();
		if reduced_images != 0 || omitted_lines != 0 {
			runtime.log(
				crate::LogLevel::Warn,
				crate::LogComponent::UI,
				format!(
					"Viewer: {} uses {reduced_images} reduced textures and omits {omitted_lines} line-list primitives",
					path.display()
				),
			)?;
		}
		let rows = scene_rows(host.scene());
		let mut bounds = None;
		for row in rows.iter().filter(|row| row.parent.is_none()) {
			if let Some(part) = row.bounds {
				expand(&mut bounds, part);
			}
		}
		let bounds =
			bounds.ok_or_else(|| Error::invalid_argument("model contains no geometry to frame"))?;
		let (mesh, packets) = compile_scene_packets(host.scene())?;
		let material_count = packets
			.iter()
			.map(|packet| packet.material_id)
			.collect::<HashSet<_>>()
			.len();
		let renderer = Renderer::new(
			runtime,
			RendererConfig {
				width: viewport.w,
				height: viewport.h,
				target_slot_count: 4,
				max_vertex_count: mesh.vertices.len() as u32,
				max_index_count: u32::try_from(mesh.indices.len() * 2)
					.map_err(|_| Error::out_of_range("GLB wireframe exceeds u32 index capacity"))?,
				max_materials_per_scene: material_count as u32,
				clear_color: OA_CLEAR_COLOR,
				..Default::default()
			},
		)?;
		let orbit = Orbit::fit(
			bounds,
			aspect(viewport),
			OA_ANGLE,
			bounds,
			(OA_FOV, navigation),
		)?;
		let asset = host.upload(runtime)?;
		let shared = Rc::new(RefCell::new(ModelShared {
			asset,
			orbit,
			bounds,
			rows,
			selected: ModelSelection::Camera,
			frame: None,
			display_mode,
			config: ViewerConfig::default(),
			grid: SceneGridConfig::default(),
			post: ScenePostConfig {
				anti_aliasing: true,
				ambient_occlusion: 0.65,
				..ScenePostConfig::default()
			},
			studio: StudioLighting::default(),
			environment_path: String::new(),
			environment_error: None,
			viewport_rect: viewport,
			dirty: true,
			permit_start: true,
		}));
		let mut workspace = Workspace::new(WorkspaceNode::split(
			UiDirection::Row,
			0.76,
			WorkspaceNode::tabs(&["model-viewport"]),
			WorkspaceNode::split(
				UiDirection::Column,
				0.48,
				WorkspaceNode::tabs(&["model-outliner"]),
				WorkspaceNode::tabs(&["model-attributes"]),
			),
		));
		workspace.add_item(Box::new(ViewportItem {
			shared: shared.clone(),
			rect: viewport,
		}));
		workspace.add_item(Box::new(OutlinerItem {
			shared: shared.clone(),
		}));
		workspace.add_item(Box::new(AttributesItem {
			runtime: runtime.handle(),
			shared: shared.clone(),
			transform_open: true,
			material_open: true,
		}));
		workspace.focus("model-viewport");
		let mut model = Self {
			runtime,
			renderer,
			shared,
			workspace,
		};
		model.update_frame()?;
		Ok(model)
	}

	fn update_frame(&mut self) -> Result<()> {
		let viewport = self.shared.borrow().viewport_rect;
		let config = self.renderer.config();
		if (config.width, config.height) != (viewport.w, viewport.h) {
			let next = Renderer::new(
				self.runtime,
				RendererConfig {
					width: viewport.w.max(1),
					height: viewport.h.max(1),
					..config.clone()
				},
			)?;
			self.renderer.close()?;
			self.renderer = next;
			let mut shared = self.shared.borrow_mut();
			shared.frame = None;
			shared.orbit.camera.set_aspect(aspect(viewport));
			shared.dirty = true;
		}
		let mut shared = self.shared.borrow_mut();
		if !shared.dirty {
			return Ok(());
		}
		let has_geometry = shared.has_visible_geometry();
		let background_post = shared.display_mode == GlbDisplayMode::Rendered
			&& shared.post.enabled
			&& shared.post.vignette > 0.0;
		if !has_geometry && !background_post {
			shared.frame = None;
			shared.dirty = false;
			return Ok(());
		}
		// Keep the newest request pending while the current scene frame is
		// on the GPU. Rapid input must not queue stale views ahead of it.
		if let Some(frame) = &shared.frame
			&& !frame.producer().is_complete()?
		{
			return Ok(());
		}
		self.renderer.collect()?;
		if !self.renderer.has_free_target() {
			return Ok(());
		}
		// The viewer's Grid toggle drives the world-space ground quad.
		let grid = (has_geometry && shared.config.show_canvas_grid).then_some(&shared.grid);
		self.renderer.begin_model_viewport(
			&shared.asset,
			&shared.orbit.camera,
			shared.display_mode,
			grid,
			&shared.post,
			shared.studio.clone(),
		)?;
		shared.frame = Some(self.renderer.submit_frame()?);
		shared.dirty = false;
		Ok(())
	}

	pub(super) fn handle_event(&mut self, event: &InputEvent, permit_start: bool) -> Result<()> {
		{
			let mut shared = self.shared.borrow_mut();
			shared.permit_start = permit_start;
			if event.kind == InputEventKind::WindowBlur {
				shared.orbit.drag_gesture = None;
			}
			// Scene shortcuts work after selecting a node in the Outliner.
			if event.kind == InputEventKind::KeyDown && !event.key_repeat {
				if !event.alt()
					&& !event.ctrl()
					&& !event.shift()
					&& let Some((_, mode, _, _)) = DISPLAY_MODES.iter().find(|entry| entry.0 == event.key)
				{
					// Pressing 7 while already in Rendered mode toggles the
					// post FX chain, matching Sketchfab's shading toggle.
					if *mode == GlbDisplayMode::Rendered && shared.display_mode == GlbDisplayMode::Rendered {
						shared.post.enabled = !shared.post.enabled;
						shared.dirty = true;
					} else {
						shared.set_display_mode(*mode);
					}
				}
				match event.key {
					Key::Num0 => {
						let bounds = shared.bounds;
						shared.frame_bounds(bounds, event.shift())?;
					}
					Key::F => {
						let bounds = shared
							.selected
							.node()
							.and_then(|selected| shared.rows[selected].bounds)
							.unwrap_or(shared.bounds);
						shared.frame_bounds(bounds, false)?;
					}
					Key::H => {
						if let Some(index) = shared.selected.node() {
							shared.toggle_visible(index);
						}
					}
					Key::P => {
						shared.post.enabled = !shared.post.enabled;
						shared.dirty = true;
					}
					Key::Equals | Key::Minus => {
						shared.orbit.dolly(if event.key == Key::Equals {
							-0.15
						} else {
							0.15
						});
						shared.dirty = true;
					}
					_ => {}
				}
			}
		}
		self.workspace.route_event(event)
	}

	pub(super) fn display_mode(&self) -> GlbDisplayMode {
		self.shared.borrow().display_mode
	}

	pub(super) fn set_display_mode(&mut self, mode: GlbDisplayMode) {
		self.shared.borrow_mut().set_display_mode(mode);
	}

	pub(super) fn post_enabled(&self) -> bool {
		self.shared.borrow().post.enabled
	}

	pub(super) fn toggle_post(&mut self) {
		let mut shared = self.shared.borrow_mut();
		shared.post.enabled = !shared.post.enabled;
		shared.dirty = true;
	}

	pub(super) fn paste_environment_path(&mut self, path: &str) {
		let mut shared = self.shared.borrow_mut();
		if shared.selected == ModelSelection::Studio {
			shared.environment_path = path.trim().to_owned();
		}
	}

	pub(super) fn inherit_preview(&mut self, previous: &Self) {
		let previous = previous.shared.borrow();
		let mut shared = self.shared.borrow_mut();
		shared.display_mode = previous.display_mode;
		shared.post = previous.post;
		shared.studio = previous.studio.clone();
		shared
			.environment_path
			.clone_from(&previous.environment_path);
		shared
			.environment_error
			.clone_from(&previous.environment_error);
		shared.dirty = true;
	}

	pub(super) fn set_camera_preset(&mut self, preset: CameraPreset) {
		self.shared.borrow_mut().orbit.navigation = CameraNavigationConfig::preset(preset);
	}

	pub(super) fn render(
		&mut self,
		ui: &mut Ui<'_>,
		rect: PixelRect,
		scale: f32,
		config: &ViewerConfig,
	) -> Result<()> {
		{
			let mut shared = self.shared.borrow_mut();
			// The Grid toggle switches the world-space ground quad, which is
			// part of the raster frame — a flip forces re-render.
			if shared.config.show_canvas_grid != config.show_canvas_grid {
				shared.dirty = true;
			}
			shared.config = config.clone();
		}
		self.update_frame()?;
		// The 3-D workspace wears the editor application's Dark Modern panel
		// palette rather than the media viewer's rounded chrome.
		let mut style = UiStyle::editor_dark();
		style.padding = (3.0 * scale).max(0.0);
		style.font_size *= scale;
		ui.push_style(style);
		let result = self.workspace.render(ui, rect);
		ui.pop_style();
		result
	}

	pub(super) fn close(&mut self) -> Result<()> {
		self.shared.borrow_mut().frame = None;
		self.renderer.close()
	}
}

// ── Workspace panes ─────────────────────────────────────────────────────────

/// The 3-D viewport pane: canvas background, frame blit, mode label and
/// camera navigation input.
struct ViewportItem {
	shared: Rc<RefCell<ModelShared>>,
	rect: PixelRect,
}

/// Scene hierarchy with editor-style column headings.
struct OutlinerItem {
	shared: Rc<RefCell<ModelShared>>,
}

/// Selected-node transform and material factor rows.
struct AttributesItem {
	runtime: RuntimeHandle,
	shared: Rc<RefCell<ModelShared>>,
	transform_open: bool,
	material_open: bool,
}

impl ModelShared {
	fn set_display_mode(&mut self, mode: GlbDisplayMode) {
		if self.display_mode != mode {
			self.display_mode = mode;
			self.dirty = true;
		}
	}

	fn draw_viewport_canvas(&self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		// The media gradient sits beneath the transparent scene frame. The
		// ground grid is already part of that frame.
		ui.rect(rect, self.config.style.background, 0.0)?;
		overlay::draw_canvas_background(ui, rect, rect, 1.0, ui.content_scale(), false, &self.config)?;
		if let Some(frame) = &self.frame {
			ui.premultiplied_image_at(frame.color(), rect)?;
		}
		Ok(())
	}

	fn draw_viewport_attributes(
		&mut self,
		runtime: &RuntimeHandle,
		ui: &mut Ui<'_>,
		rect: PixelRect,
		row_height: u32,
	) {
		let mut fov = self.orbit.camera.fov_y();
		let camera_selected = self.selected == ModelSelection::Camera;
		let toggle_rows = if camera_selected { 3 } else { 0 };
		let sliders: &mut [(&str, &mut f32, f32, f32)] = if camera_selected {
			&mut [
				("Vertical FOV", &mut fov, 10.0, 100.0),
				("Exposure", &mut self.post.exposure, 0.1, 4.0),
				("Vignette", &mut self.post.vignette, 0.0, 1.0),
				("Chroma", &mut self.post.chromatic_aberration, 0.0, 0.15),
				("SSAO Strength", &mut self.post.ambient_occlusion, 0.0, 2.0),
				(
					"SSAO Radius",
					&mut self.post.ambient_occlusion_radius,
					0.25,
					4.0,
				),
			]
		} else {
			&mut [
				("Key", &mut self.studio.key, 0.0, 8.0),
				("Fill", &mut self.studio.fill, 0.0, 8.0),
				("Rim", &mut self.studio.rim, 0.0, 8.0),
				("Dome", &mut self.studio.dome, 0.0, 4.0),
			]
		};
		let scroll = ui.begin_scroll_panel(
			"viewport-attributes",
			rect,
			row_height as i32 * (sliders.len() as i32 + if camera_selected { toggle_rows } else { 6 }),
			UiScrollConfig::default(),
		);
		let mut y = scroll.content.y;
		let mut next_row = || {
			let row = PixelRect {
				y,
				h: row_height,
				..scroll.content
			};
			y += row_height as i32;
			(row.clip(&scroll.viewport) == row).then_some(row)
		};
		let properties = UiPropertyRowConfig {
			label_fraction: 0.58,
			..Default::default()
		};
		for (label, value, min, max) in sliders {
			if let Some(row) = next_row() {
				let field = ui
					.property_row(label, row, label, "", properties.clone())
					.value;
				self.dirty |= ui.slider_f32_field_range(label, field, value, *min, *max);
			}
		}
		if camera_selected {
			for (label, value) in [
				("Post Effects", &mut self.post.enabled),
				("MSAA", &mut self.post.anti_aliasing),
				("Tone Mapping", &mut self.post.tone_mapping),
			] {
				if let Some(row) = next_row() {
					let field = ui
						.property_row(label, row, label, "", properties.clone())
						.value;
					self.dirty |= ui.checkbox_field(label, field, value);
				}
			}
		}
		if !camera_selected {
			for (label, value) in [
				("Key Shadows", &mut self.studio.shadows),
				("Ground Shadows", &mut self.studio.ground_shadows),
			] {
				if let Some(row) = next_row() {
					let field = ui
						.property_row(label, row, label, "", properties.clone())
						.value;
					self.dirty |= ui.checkbox_field(label, field, value);
				}
			}
			if let Some(row) = next_row() {
				ui.property_row(
					"environment-label",
					row,
					"Environment EXR",
					"",
					UiPropertyRowConfig {
						label_fraction: 1.0,
						..Default::default()
					},
				);
			}
			if let Some(row) = next_row()
				&& ui.input_path_field("environment-path", row, &mut self.environment_path)
			{
				let path = self.environment_path.trim();
				let result = if path.is_empty() {
					Ok(None)
				} else {
					environment::load(runtime, Path::new(path)).map(Some)
				};
				match result {
					Ok(environment) => {
						self.studio.environment = environment;
						self.environment_error = None;
						self.dirty = true;
					}
					Err(error) => {
						self.environment_error = Some(error.to_string());
					}
				}
			}
			if let Some(row) = next_row() {
				let message = if let Some(error) = &self.environment_error {
					error
				} else if self.studio.environment.is_some() {
					"EXR active"
				} else {
					"Procedural dome"
				};
				ui.property_row(
					"environment-status",
					row,
					message,
					"",
					UiPropertyRowConfig {
						label_fraction: 1.0,
						..Default::default()
					},
				);
			}
			if let Some(row) = next_row() {
				ui.property_row(
					"environment-hint",
					row,
					"Enter to apply · empty to reset",
					"",
					UiPropertyRowConfig {
						label_fraction: 1.0,
						..Default::default()
					},
				);
			}
		}
		ui.end_scroll_panel();
		let camera = &mut self.orbit.camera;
		if fov != camera.fov_y() {
			camera.set_perspective(fov, camera.aspect(), camera.near(), camera.far());
		}
	}

	fn has_visible_geometry(&self) -> bool {
		let mut inherited = Vec::with_capacity(self.rows.len());
		for (node, row) in self.asset.scene().nodes.iter().zip(&self.rows) {
			let visible = node.visible && row.parent.is_none_or(|parent| inherited[parent]);
			if visible && node.mesh.0 != 0 {
				return true;
			}
			inherited.push(visible);
		}
		false
	}

	/// Refit the orbit camera to `bounds`; `reset` restores the initial
	/// direction, otherwise the current viewing direction is kept.
	fn frame_bounds(&mut self, bounds: Aabb, reset: bool) -> Result<()> {
		let direction = if reset {
			OA_ANGLE
		} else {
			self.orbit.camera.position() - self.orbit.pivot
		};
		self.orbit = Orbit::fit(
			bounds,
			aspect(self.viewport_rect),
			direction,
			self.bounds,
			(self.orbit.camera.fov_y(), self.orbit.navigation),
		)?;
		self.dirty = true;
		Ok(())
	}

	fn toggle_visible(&mut self, index: usize) {
		let visible = self.asset.scene().nodes[index].visible;
		self.asset.set_visible(index, !visible);
		self.dirty = true;
	}
}

impl WorkspaceItem for ViewportItem {
	fn id(&self) -> &str {
		"model-viewport"
	}

	fn title(&self) -> &str {
		"Viewport"
	}

	fn closable(&self) -> bool {
		false
	}

	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		self.rect = rect;
		let mut shared = self.shared.borrow_mut();
		shared.viewport_rect = rect;
		let scale = ui.content_scale();
		shared.draw_viewport_canvas(ui, rect)?;
		let px = |value: f32| (value * scale).round().max(1.0) as i32;
		let mode = DISPLAY_MODES
			.iter()
			.find(|entry| entry.1 == shared.display_mode)
			.map_or("Base color", |entry| entry.2);
		let pending;
		let label = if shared.dirty {
			pending = format!("{mode} (updating…)");
			&pending
		} else {
			mode
		};
		ui.text_at(
			label,
			[
				rect.x as f32 + px(12.0) as f32,
				(rect.y + rect.h as i32 - px(12.0)) as f32,
			],
			TextLayoutConfig {
				size: 12.0 * scale,
				..Default::default()
			},
			Color::new_from_u32(0xDBDFE7FF),
			rect,
		)?;
		Ok(())
	}

	fn on_event(&mut self, event: &InputEvent) -> Result<()> {
		let mut shared = self.shared.borrow_mut();
		let permit = shared.permit_start;
		if shared.orbit.handle(event, self.rect, permit) {
			shared.dirty = true;
		}

		Ok(())
	}
}

impl WorkspaceItem for OutlinerItem {
	fn id(&self) -> &str {
		"model-outliner"
	}

	fn title(&self) -> &str {
		"Outliner"
	}

	fn closable(&self) -> bool {
		false
	}

	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		let mut shared = self.shared.borrow_mut();
		let scale = ui.content_scale().max(0.01);
		let px = |value: f32| (value * scale).round().max(1.0) as i32;
		let row_height = px(21.0);
		let inset = px(6.0) as u32;
		let header = PixelRect::new(rect.x, rect.y, rect.w, (row_height as u32).min(rect.h));
		if rect.h <= header.h || rect.w <= 2 * inset {
			return Ok(());
		}
		let tree = PixelRect::new(
			rect.x + inset as i32,
			rect.y + header.h as i32,
			rect.w - 2 * inset,
			rect.h - header.h,
		);
		let emitted = outliner_rows(&shared.rows);
		let eye_w = row_height as u32;
		let scroll = ui.begin_scroll_panel(
			"model-hierarchy",
			tree,
			row_height * (emitted.len() + VIEWPORT_ROWS.len()) as i32,
			UiScrollConfig::default(),
		);
		let name_and_type_w = scroll.content.w.saturating_sub(eye_w);
		let type_w = if name_and_type_w >= px(105.0) as u32 {
			px(45.0) as u32
		} else {
			0
		};
		let name_w = name_and_type_w.saturating_sub(type_w);
		let style = ui.current_style();
		let text_layout = TextLayoutConfig {
			size: style.font_size - scale,
			..Default::default()
		};
		let baseline = |row: PixelRect| row.y as f32 + row.h as f32 * 0.5 + text_layout.size * 0.35;
		let type_x = tree.x + name_w as i32;
		let type_inset = px(4.0);
		let result: Result<()> = (|| {
			for (ordinal, (selection, label, kind, icon)) in VIEWPORT_ROWS.into_iter().enumerate() {
				let y = scroll.content.y + row_height * ordinal as i32;
				if y < tree.y || y + row_height > tree.y + tree.h as i32 {
					continue;
				}
				let row = PixelRect::new(tree.x, y, name_w, row_height as u32);
				let response = ui.tree_row(
					label,
					row,
					label,
					UiTreeRowConfig {
						icon,
						selected: shared.selected == selection,
						enabled: true,
						..Default::default()
					},
				);
				if response.activated {
					shared.selected = selection;
				}
				if type_w > 0 {
					let cell = PixelRect::new(type_x, y, type_w, row_height as u32);
					ui.text_at(
						kind,
						[(type_x + type_inset) as f32, baseline(cell)],
						text_layout,
						style.text_secondary,
						cell,
					)?;
				}
			}
			for (ordinal, &index) in emitted.iter().enumerate() {
				let row_y = scroll.content.y + row_height * (ordinal + VIEWPORT_ROWS.len()) as i32;
				if row_y < tree.y || row_y + row_height > tree.y + tree.h as i32 {
					continue;
				}
				let node = &shared.asset.scene().nodes[index];
				let id = node.id;
				let label = node_label(node, index);
				let visible = node.visible;
				let row = &shared.rows[index];
				let (icon, kind) = node_icon(node, row.has_children);
				let indent = px(13.0);
				let row_rect = PixelRect::new(tree.x, row_y, scroll.content.w, row_height as u32);
				if ordinal % 2 == 1 {
					ui.rect(row_rect, Color::new_from_u32(0xFFFFFF06), 0.0)?;
				}
				let response = ui.tree_row(
					&format!("model-node-{}", id.0),
					PixelRect {
						w: name_w,
						..row_rect
					},
					&label,
					UiTreeRowConfig {
						depth: row.depth.min((name_w as i32 / indent - 3).max(0)),
						indent,
						disclosure_width: indent,
						has_children: row.has_children,
						open: row.expanded,
						selected: shared.selected == ModelSelection::Node(index),
						enabled: true,
						icon,
					},
				);
				if response.open_changed {
					shared.rows[index].expanded = response.open;
				} else if response.activated {
					shared.selected = ModelSelection::Node(index);
				}
				if type_w > 0 {
					let cell = PixelRect::new(type_x, row_y, type_w, row_height as u32);
					ui.text_at(
						kind,
						[(type_x + type_inset) as f32, baseline(cell)],
						text_layout,
						style.text_secondary,
						cell,
					)?;
				}
				if ui.icon_button(
					&format!("model-node-eye-{}", id.0),
					PixelRect::new(
						tree.x + scroll.content.w.saturating_sub(eye_w) as i32,
						row_y,
						eye_w.min(scroll.content.w),
						row_height as u32,
					),
					if visible { UiIcon::Eye } else { UiIcon::EyeOff },
					true,
					UiIconButtonStyle::Header,
				) {
					shared.asset.set_visible(index, !visible);
					shared.dirty = true;
				}
			}
			Ok(())
		})();
		ui.end_scroll_panel();
		result?;
		ui.rect(header, Color::new_from_u32(0x202020FF), 0.0)?;
		ui.text_at(
			"Name",
			[tree.x as f32, baseline(header)],
			text_layout,
			style.text_secondary,
			header,
		)?;
		if type_w > 0 {
			ui.text_at(
				"Type",
				[(type_x + type_inset) as f32, baseline(header)],
				text_layout,
				style.text_secondary,
				header,
			)?;
		}
		Ok(())
	}
}

impl WorkspaceItem for AttributesItem {
	fn id(&self) -> &str {
		"model-attributes"
	}

	fn title(&self) -> &str {
		"Attributes"
	}

	fn closable(&self) -> bool {
		false
	}

	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		let mut shared = self.shared.borrow_mut();
		let row_height = (21.0 * ui.content_scale()).round().max(1.0) as u32;
		if rect.w == 0 || rect.h == 0 {
			return Ok(());
		}
		let ModelSelection::Node(index) = shared.selected else {
			shared.draw_viewport_attributes(&self.runtime, ui, rect, row_height);
			return Ok(());
		};
		let node = &shared.asset.scene().nodes[index];
		let name = node_label(node, index);
		let kind = node_icon(node, shared.rows[index].has_children).1;
		let transform = node.local_transform;
		let visible = if node.visible { "On" } else { "Off" };
		let material = node.material.and_then(|id| shared.asset.material_mut(id));
		let transform_rows = [
			("Translate", vec3_text(transform.position())),
			(
				"Rotate",
				vec3_text(transform.rotation_degrees(RotationOrder::Xyz)),
			),
			("Scale", vec3_text(transform.scale())),
			("Shear", vec3_text(transform.shear())),
			("Visible", visible.to_string()),
		];
		let rows = 3
			+ usize::from(self.transform_open) * transform_rows.len()
			+ material.as_ref().map_or(0, |material| {
				1 + usize::from(self.material_open)
					* if matches!(material.data, Material::Surface(_)) {
						3
					} else {
						1
					}
			});
		let scroll = ui.begin_scroll_panel(
			"model-properties",
			rect,
			row_height as i32 * rows as i32,
			UiScrollConfig::default(),
		);
		let mut y = scroll.content.y;
		let mut next_row = || {
			let row = PixelRect {
				y,
				h: row_height,
				..scroll.content
			};
			y += row_height as i32;
			(row.clip(&scroll.viewport) == row).then_some(row)
		};
		let properties = UiPropertyRowConfig {
			label_fraction: 0.42,
			..Default::default()
		};
		for (label, value) in [("Name", name.as_str()), ("Type", kind)] {
			if let Some(row) = next_row() {
				ui.property_row(label, row, label, value, properties.clone());
			}
		}
		if let Some(row) = next_row() {
			self.transform_open =
				ui.collapsing_header("model-transform", row, "Transform", self.transform_open);
		}
		if self.transform_open {
			for (label, value) in &transform_rows {
				if let Some(row) = next_row() {
					ui.property_row(label, row, label, value, properties.clone());
				}
			}
		}
		let mut changed = false;
		if let Some(material) = material {
			if let Some(row) = next_row() {
				self.material_open =
					ui.collapsing_header("model-material", row, "Material", self.material_open);
			}
			if self.material_open {
				if let Some(row) = next_row() {
					ui.property_row(
						"model-material-name",
						row,
						"Name",
						&material.name,
						properties.clone(),
					);
				}
				if let Material::Surface(surface) = &mut material.data {
					for (label, value) in [
						("Metalness", &mut surface.metalness),
						("Roughness", &mut surface.roughness),
					] {
						if let Some(row) = next_row() {
							let value_rect = ui
								.property_row(label, row, label, "", properties.clone())
								.value;
							changed |= ui.slider_f32_field(label, value_rect, value);
						}
					}
				}
			}
		}
		ui.end_scroll_panel();
		shared.dirty |= changed;
		Ok(())
	}
}

pub(super) fn is_glb(path: &Path) -> bool {
	path
		.extension()
		.is_some_and(|ext| ext.eq_ignore_ascii_case("glb") || ext.eq_ignore_ascii_case("gltf"))
}

/// The full rect the model workspace occupies below the window header.
pub(super) fn content_rect(width: u32, height: u32, scale: f32) -> PixelRect {
	let header = ((44.0 * scale).round() as u32).min(height.saturating_sub(1));
	PixelRect::new(
		0,
		header as i32,
		width.max(1),
		height.saturating_sub(header).max(1),
	)
}

pub(super) fn screenshot(
	runtime: &Runtime,
	path: &Path,
	output: &Path,
	width: u32,
	height: u32,
) -> Result<()> {
	if width == 0 || height == 0 {
		return Err(Error::invalid_argument(
			"GLB screenshot dimensions must be positive",
		));
	}
	let mut model = ModelMode::open_with_mode(
		runtime,
		path,
		PixelRect::new(0, 0, width, height),
		CameraNavigationConfig::default(),
		GlbDisplayMode::BaseColor,
	)?;
	let ui = Ui::init_with_style(runtime, width, height, UiStyle::viewer_dark());
	let pixels = ui.and_then(|mut ui| {
		let full = PixelRect::new(0, 0, width, height);
		ui.begin_frame(16.0);
		let composed = model.shared.borrow().draw_viewport_canvas(&mut ui, full);
		ui.end_frame();
		let pixels = composed.and_then(|()| ui.render_rgba8());
		let close = ui.close();
		let pixels = pixels?;
		close?;
		Ok(pixels)
	});
	let close = model.close();
	let pixels = pixels?;
	close?;
	crate::image::save_rgba_file(&pixels, width, height, output, 95)
}

fn aspect(rect: PixelRect) -> f32 {
	rect.w as f32 / rect.h as f32
}

/// Row icon and kind label for a scene node.
pub(super) fn node_icon(node: &SceneNode, has_children: bool) -> (UiIcon, &'static str) {
	if node.mesh != Default::default() {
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

/// `x y z` text for attribute rows.
fn vec3_text(v: Vec3) -> String {
	format!("{:.3}  {:.3}  {:.3}", v.x, v.y, v.z)
}

/// Row indices in depth-first order, honoring collapsed ancestors.
pub(super) fn outliner_rows(rows: &[NodeRow]) -> Vec<usize> {
	let mut emitted = Vec::with_capacity(rows.len());
	let mut stack: Vec<_> = rows
		.iter()
		.enumerate()
		.rev()
		.filter_map(|(index, row)| row.parent.is_none().then_some(index))
		.collect();
	while let Some(index) = stack.pop() {
		emitted.push(index);
		if rows[index].expanded && rows[index].has_children {
			stack.extend(
				rows
					.iter()
					.enumerate()
					.rev()
					.filter_map(|(child, row)| (row.parent == Some(index)).then_some(child)),
			);
		}
	}
	emitted
}

pub(super) fn scene_rows(scene: &Scene) -> Vec<NodeRow> {
	let meshes: HashMap<_, _> = scene
		.meshes
		.iter()
		.map(|mesh| (mesh.id, mesh.data.bounds))
		.collect();
	let mut indices = HashMap::new();
	let mut worlds = Vec::with_capacity(scene.nodes.len());
	let mut rows: Vec<NodeRow> = Vec::with_capacity(scene.nodes.len());
	// The importer emits parents before their descendants.
	for (index, node) in scene.nodes.iter().enumerate() {
		let parent = indices.get(&node.parent).copied();
		let world = node.local_transform.get_matrix()
			* parent.map_or_else(Mat4::identity, |parent: usize| worlds[parent]);
		let bounds = meshes
			.get(&node.mesh)
			.map(|bounds| transform_bounds(*bounds, world));
		let depth = parent.map_or(0, |parent| rows[parent].depth + 1);
		if let Some(parent) = parent {
			rows[parent].has_children = true;
		}
		rows.push(NodeRow {
			parent,
			depth,
			bounds,
			has_children: false,
			expanded: true,
		});
		worlds.push(world);
		indices.insert(node.id, index);
	}
	for index in (0..rows.len()).rev() {
		if let (Some(parent), Some(bounds)) = (rows[index].parent, rows[index].bounds) {
			expand(&mut rows[parent].bounds, bounds);
		}
	}
	rows
}

fn transform_bounds(bounds: Aabb, world: Mat4) -> Aabb {
	let mut result = None;
	for x in [bounds.min.x, bounds.max.x] {
		for y in [bounds.min.y, bounds.max.y] {
			for z in [bounds.min.z, bounds.max.z] {
				let point = world.transform_point(Vec3 { x, y, z });
				expand(
					&mut result,
					Aabb {
						min: point,
						max: point,
					},
				);
			}
		}
	}
	result.unwrap_or_default()
}

fn expand(bounds: &mut Option<Aabb>, other: Aabb) {
	let current = bounds.get_or_insert(other);
	current.min = Vec3 {
		x: current.min.x.min(other.min.x),
		y: current.min.y.min(other.min.y),
		z: current.min.z.min(other.min.z),
	};
	current.max = Vec3 {
		x: current.max.x.max(other.max.x),
		y: current.max.y.max(other.max.y),
		z: current.max.z.max(other.max.z),
	};
}
