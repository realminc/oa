//! `oa::Viewer` — in-process windowed and headless media inspection.
//!
//! Donor: `oa/ui/viewer.h`, `oa/ui/viewer.cpp`,
//!        `oa/ui/viewerApplication.cpp`, `oa/ui/viewerPresentation.cpp`
//!
//! The Viewer owns an SDL3 window, swapchain `Presenter`, `Ui` compositor,
//! `Navigation`, and optional media sources.  It borrows (or creates) one
//! `Runtime` and drives a per-frame compose → direct-present loop until the
//! user closes the window or calls `quit()`.
//!
//! Entry points:
//! ```rust,ignore
//! // Static file path (creates its own runtime):
//! Viewer::preview("path/to/image.png")?;
//!
//! // Borrowed runtime:
//! Viewer::preview_with_runtime(&runtime, "path/to/video.mp4")?;
//!
//! // Existing GPU texture:
//! Viewer::show(&runtime, &texture)?;
//!
//! // Custom live source:
//! let mut viewer = Viewer::new(ViewerConfig { mode: ViewerMode::Live, .. });
//! viewer.set_live_source(&mut my_source);
//! viewer.run(&runtime)?;
//! ```

mod audio_mode;
mod audio_view;
mod environment;
mod image_mode;
mod live_mode;
mod menu;
mod overlay;
#[doc(hidden)]
pub mod skeleton_overlay;
mod timeline;
mod training_source;
mod video_mode;
#[doc(hidden)]
pub mod viewport_mode;
mod widget_input;
mod workspace;

#[cfg(test)]
#[path = "../../../test/rs/lib/render/viewer_canvas_unit.rs"]
mod canvas_tests;

pub use config::{ViewerAudioView, ViewerCanvasBackground, ViewerMode};
pub use live_source::ViewerLiveSource;
pub use training_source::{TrainingPreviewFrame, TrainingViewerSource};
pub use types::{TrainingViewerConfig, ViewerConfig, ViewerLiveCapabilities};
pub use workspace::{SharedItem, Workspace, WorkspaceItem, WorkspaceNode};

mod config;
mod live_source;
#[path = "viewer/type.gen.rs"]
mod types;

use std::time::{Duration, Instant};

use crate::input::{
	InputEventKind, Key, Navigation,
	sdl_events::{convert_sdl_event, window_pixel_scale},
};
use crate::runtime::{Presenter, SdlWindow};
use crate::ui::{FileDialogKind, Ui, title_bar::TitleBar, types::PixelRect};
use crate::{Error, Result, Runtime, Texture, render::Renderer};
use viewport_mode::{ModelView, ModelWorkspace};

// ── Viewer ────────────────────────────────────────────────────────────────────

/// Windowed / headless media inspection session. Donor: `oa::Viewer`.
pub struct Viewer<'src> {
	config: ViewerConfig,
	live_source: Option<&'src mut dyn ViewerLiveSource>,
	model_workspace: Option<ModelWorkspaceConfig>,
}

type ModelWorkspaceConfig = fn(ModelView) -> Box<dyn ModelWorkspace>;

impl<'src> Viewer<'src> {
	pub fn new(config: ViewerConfig) -> Self {
		Self {
			config,
			live_source: None,
			model_workspace: None,
		}
	}

	pub fn new_with_path(path: impl Into<String>) -> Self {
		Self::new(ViewerConfig {
			path: path.into(),
			..ViewerConfig::default()
		})
	}

	pub fn set_live_source(&mut self, source: &'src mut dyn ViewerLiveSource) {
		self.live_source = Some(source);
		self.config.mode = ViewerMode::Live;
	}

	/// Attach a `Workspace` dock host; equivalent to `set_live_source` but
	/// selects `ViewerMode::Workspace` for the dock-window presentation.
	pub fn set_workspace(&mut self, workspace: &'src mut Workspace) {
		self.live_source = Some(workspace);
		self.config.mode = ViewerMode::Workspace;
	}

	// ── Blocking entry points ─────────────────────────────────────────────────

	/// Preview `path` without scene editing, creating a presentation-capable runtime.
	pub fn preview(path: &str) -> Result<()> {
		Self::preview_with_config(path, ViewerConfig::default())
	}

	/// Save a fixed-camera base-color screenshot of a static GLB without opening a window.
	///
	/// # Errors
	///
	/// Returns an error for an invalid asset or extent, rendering failure, or
	/// an unsupported output path or image encoding failure.
	pub fn save_model_screenshot(
		path: impl AsRef<std::path::Path>,
		output: impl AsRef<std::path::Path>,
		width: u32,
		height: u32,
	) -> Result<()> {
		let runtime = Runtime::current()?;
		viewport_mode::screenshot(&runtime, path.as_ref(), output.as_ref(), width, height)
	}

	pub fn preview_with_config(path: &str, config: ViewerConfig) -> Result<()> {
		if path.is_empty() {
			return Err(Error::invalid_argument(
				"Viewer::preview requires a non-empty path",
			));
		}
		let full_config = ViewerConfig {
			path: path.to_owned(),
			..config
		};
		Viewer::new(full_config).run_owned()
	}

	/// Open `path` borrowing `runtime`.
	pub fn preview_with_runtime(runtime: &Runtime, path: &str) -> Result<()> {
		Self::preview_with_runtime_and_config(runtime, path, ViewerConfig::default())
	}

	pub fn preview_with_runtime_and_config(
		runtime: &Runtime,
		path: &str,
		config: ViewerConfig,
	) -> Result<()> {
		if path.is_empty() {
			return Err(Error::invalid_argument(
				"Viewer::preview requires a non-empty path",
			));
		}
		let full_config = ViewerConfig {
			path: path.to_owned(),
			..config
		};
		Viewer::new(full_config).run_borrowed(runtime)
	}

	/// Display `texture` in a blocking window using `runtime`.
	pub fn show(runtime: &Runtime, texture: &Texture) -> Result<()> {
		Self::show_with_config(runtime, texture, ViewerConfig::default())
	}

	pub fn show_with_config(
		runtime: &Runtime,
		texture: &Texture,
		config: ViewerConfig,
	) -> Result<()> {
		if !texture.runtime().same_as(&runtime.handle()) {
			return Err(Error::invalid_argument(
				"Viewer::show: Texture does not belong to this Runtime",
			));
		}
		let app_config = ViewerConfig {
			mode: ViewerMode::Image,
			path: String::new(),
			..config
		};
		Viewer::new(app_config).run_with_texture(runtime, texture)
	}

	/// Display a headless `RenderFrame` in a blocking window.
	///
	/// Waits for the frame's producer event before presenting, then returns
	/// once the window is closed.  A second `begin_frame` / `cancel_frame`
	/// cycle is recordable immediately after this call returns, proving that
	/// the ring slot was released.
	///
	/// Donor: `oa::Viewer::show(*runtime, *renderer, *frame, cfg)`.
	pub fn show_render_frame(
		runtime: &Runtime,
		renderer: &Renderer<'_>,
		frame: crate::render::RenderFrame,
		config: ViewerConfig,
	) -> Result<()> {
		if !renderer.owns_frame(&frame) {
			return Err(Error::invalid_argument(
				"Viewer::show_render_frame requires a frame produced by the supplied Renderer and Runtime",
			));
		}
		// Wait for the GPU producer before any readback or blit.
		frame.producer().wait()?;
		let texture = frame.color().clone();
		let app_config = ViewerConfig {
			mode: ViewerMode::Image,
			path: String::new(),
			..config
		};
		// `frame` must stay alive until the Viewer exits so the ring slot
		// is not recycled before the present completes.
		let result = Viewer::new(app_config).run_with_texture(runtime, &texture);
		drop(texture);
		drop(frame);
		let collect_result = renderer.collect().map(|_| ());
		match (result, collect_result) {
			(Err(error), _) | (Ok(()), Err(error)) => Err(error),
			(Ok(()), Ok(())) => Ok(()),
		}
	}

	/// Run the viewer session borrowing `runtime`.
	pub fn run(self, runtime: &Runtime) -> Result<()> {
		self.run_borrowed(runtime)
	}

	// ── Private run ───────────────────────────────────────────────────────────

	/// Create a presentation-capable runtime and run.
	///
	/// Use this when `Viewer::new(config).run_standalone()` — the viewer
	/// owns its own runtime lifecycle.  Equivalent to the C++ `viewer.run()`
	/// one-liner when no runtime is passed.
	pub fn run_standalone(self) -> Result<()> {
		self.run_owned()
	}

	/// Run the OA application's editable model workspace.
	///
	/// The application supplies a workspace factory. The library owns model
	/// loading, rendering, and the window loop.
	///
	/// # Errors
	///
	/// Returns an error if the session is not configured for automatic file
	/// selection with a GLB or glTF path, or if opening the asset or window fails.
	#[doc(hidden)]
	pub fn run_model_workspace(
		mut self,
		create_workspace: fn(ModelView) -> Box<dyn ModelWorkspace>,
	) -> Result<()> {
		validate_model_workspace_source(&self.config)?;
		self.model_workspace = Some(create_workspace);
		self.run_owned()
	}

	fn create_window(&self, client_frame: bool) -> Result<SdlWindow> {
		// OA draws preedit text; the input method still owns the candidate list.
		sdl3::hint::set("SDL_IME_IMPLEMENTED_UI", "composition");
		SdlWindow::with_client_frame(
			&self.config.title,
			self.config.width,
			self.config.height,
			client_frame,
		)
	}

	fn run_owned(mut self) -> Result<()> {
		// The SDL window supplies the required Vulkan instance extensions.
		let window = self.create_window(true)?;
		let extensions = window.required_instance_extensions()?;
		let runtime = Runtime::builder()
			.requirements(crate::RuntimeRequirements::default().presentation())
			.instance_extensions(extensions)
			.build()?;
		self.application_loop(&runtime, window, None)
	}

	/// Run on a borrowed runtime (creates its own window).
	fn run_borrowed(mut self, runtime: &Runtime) -> Result<()> {
		let window = self.create_window(true)?;
		self.application_loop(runtime, window, None)
	}

	/// Run displaying a borrowed GPU texture.
	fn run_with_texture(mut self, runtime: &Runtime, texture: &Texture) -> Result<()> {
		let window = self.create_window(texture.render_target_image().is_none())?;
		self.application_loop(runtime, window, Some(texture))
	}

	/// Inner application loop. Donor: `oa::Viewer::runApplication`.
	fn application_loop(
		&mut self,
		runtime: &Runtime,
		window: SdlWindow,
		borrowed_texture: Option<&Texture>,
	) -> Result<()> {
		// Resolve initial drawable extent.
		let [w, h] = window.drawable_extent();
		if w == 0 || h == 0 {
			return Err(Error::invalid_argument(
				"Viewer window has zero drawable extent",
			));
		}

		// Build Presenter + swapchain.
		let mut presenter = Presenter::new(runtime, &window)?;
		if !presenter.supports_swapchain() {
			return Err(Error::missing_capability(
				"Viewer requires a swapchain-capable device (VK_KHR_swapchain)",
			));
		}
		if !presenter.has_present() {
			return Err(Error::missing_capability(
				"Viewer requires a queue family that can present to the window surface",
			));
		}
		presenter.init_swapchain(&window)?;

		// Open the UI compositor.
		let style = self.config.style.clone();
		let mut ui = Ui::init_with_style(runtime, w, h, style)?;

		// Open the media source.
		let initial_scale = window.content_scale();
		let mut media = MediaState::open(
			runtime,
			&self.config,
			borrowed_texture,
			viewport_mode::content_rect(w, h, initial_scale),
			self.model_workspace.as_ref(),
		)?;
		if self.config.show_help {
			let help = if media.is_model_editor() {
				"Editor: left-drag orbit, middle-drag or Shift+left-drag pan, wheel or horizontal right-drag dolly, Q select, W translate, E rotate, R scale, 0 frame all, F frame selection, Shift+0 reset, H visibility, B canvas, G grid, 4 wireframe, 5 shaded, 6 textured, 7 rendered (again toggles post FX, also P), camera presets in the window menu, Ctrl+O open, F11 fullscreen"
			} else if matches!(media, MediaState::Model(_)) {
				"Viewer: left-drag orbit, middle-drag or Shift+left-drag pan, wheel or horizontal right-drag dolly, 0 frame all, Shift+0 reset, B canvas, G grid, 4 wireframe, 5 shaded, 6 textured, 7 rendered (again toggles post FX, also P), camera presets in the window menu, Ctrl+O open, F11 fullscreen, Q/Esc close"
			} else {
				"Viewer: wheel/drag pan, Ctrl+wheel or right-drag zoom, +/- zoom, 0 fit, 9 actual size, 1–5 channels, B background, G grid, Ctrl+O open file, F11 fullscreen, Space play/pause, arrows seek, W/S/M audio views, Q/Esc close"
			};
			runtime.log(crate::LogLevel::Info, crate::LogComponent::UI, help)?;
		}

		// Navigation — fitted to content.
		let mut nav = Navigation::new();
		if let Some((cw, ch)) = media.content_size() {
			nav.set_content_size(cw as f32, ch as f32)?;
		}
		nav.set_viewport_size(w as f32, h as f32)?;
		nav.fit_to_window()?;

		let mut source_opened = false;
		let mut detached_windows: Vec<DetachedWindow<'_>> = Vec::new();
		let mut run_result = (|| -> Result<()> {
			if let Some(source) = self.live_source.as_deref_mut() {
				source.open(runtime)?;
				source_opened = true;
			}

			// Event pump.
			let mut event_pump = window
				.event_pump()
				.map_err(|e| Error::backend_failure("SDL3", "Viewer event pump", e))?;

			let mut running = true;
			let mut chrome = TitleBar::new();
			let mut timeline_state = timeline::TransportState::default();
			let mut hud_state = overlay::HudState::default();
			let (mut open_files, open_rx) = OpenFileRequest::new();
			let (mut import_files, import_rx) = OpenFileRequest::new();
			let (mut dialog_files, dialog_rx) = OpenFileRequest::new();
			let (mut save_usd, save_usd_rx) = SaveFileRequest::new();
			// Connected gamepads — handles stay alive until removal.
			let mut gamepads: Vec<sdl3::gamepad::Gamepad> = window
				.connected_gamepads()
				.into_iter()
				.filter_map(|id| window.open_gamepad(id).ok())
				.collect();
			let mut pointer_inside = true;
			let mut ime_active = false;
			let mut controls_idle_ms = 0.0_f32;
			let mut last_instant = Instant::now();
			let mut minimized = false;
			let mut idle_frames: u32 = 0;
			let mut queued_input = (self.model_workspace.is_some()
				&& crate::EnvFlag::is_set("OA_VIEW_QUEUED_INPUT"))
			.then(widget_input::WidgetInput::new);

			while running {
				// When the UI and scene have been completely idle for several
				// frames (no input, playback, live source, or queued test input),
				// sleep up to 16 ms waiting for an SDL event so static windows
				// stop spinning the CPU/GPU while still waking with 0 ms latency
				// on the first input event.
				let allow_idle_wait = idle_frames >= 8
					&& self.live_source.is_none()
					&& queued_input.is_none()
					&& !media.is_playing()
					&& !open_files.active
					&& !import_files.active
					&& !dialog_files.active
					&& !save_usd.active
					&& match &media {
						MediaState::Model(model) => model.is_idle(),
						_ => true,
					};
				let mut sdl_events: Vec<sdl3::event::Event> = Vec::new();
				if allow_idle_wait {
					if let Some(ev) = event_pump.wait_event_timeout(Duration::from_millis(16)) {
						sdl_events.push(ev);
					}
				} else {
					event_pump.pump_events();
				}
				sdl_events.extend(event_pump.poll_iter());
				if sdl_events.is_empty() {
					idle_frames = idle_frames.saturating_add(1);
				} else {
					idle_frames = 0;
				}

				let now = Instant::now();
				let delta_ms = now.duration_since(last_instant).as_secs_f32() * 1000.0;
				last_instant = now;
				controls_idle_ms += delta_ms;

				// SDL's display scale controls UI metrics. The pixel density alone
				// converts pointer coordinates and can stay unchanged on a DPI change.
				let mut content_scale = window.content_scale();
				let (mut sx, mut sy) = window_pixel_scale(&window.window);

				// Handle SDL events.
				let mut close_detached_ids: Vec<String> = Vec::new();
				for sdl_ev in sdl_events {
					if matches!(&sdl_ev, sdl3::event::Event::Quit { .. }) {
						running = false;
						continue;
					}
					if let Some(ev_win_id) = sdl_ev.get_window_id()
						&& let Some(det_idx) = detached_windows
							.iter()
							.position(|det| det.window_id() == ev_win_id)
					{
						match &sdl_ev {
							sdl3::event::Event::Window {
								win_event: sdl3::event::WindowEvent::CloseRequested,
								..
							} => {
								close_detached_ids.push(detached_windows[det_idx].panel_id.clone());
								continue;
							}
							sdl3::event::Event::Window {
								win_event: sdl3::event::WindowEvent::Minimized,
								..
							} => {
								detached_windows[det_idx].minimized = true;
								detached_windows[det_idx].chrome.cancel();
								continue;
							}
							sdl3::event::Event::Window {
								win_event: sdl3::event::WindowEvent::Restored | sdl3::event::WindowEvent::Shown,
								..
							} => {
								detached_windows[det_idx].minimized = false;
								continue;
							}
							sdl3::event::Event::Window {
								win_event: sdl3::event::WindowEvent::PixelSizeChanged(pw, ph),
								..
							} => {
								if *pw > 0 && *ph > 0 {
									let (pw, ph) = (*pw as u32, *ph as u32);
									detached_windows[det_idx]
										.presenter
										.notify_pixel_size_changed(pw, ph);
									detached_windows[det_idx].ui.resize(pw, ph)?;
								}
								continue;
							}
							_ => {}
						}
						let (dsx, dsy) = window_pixel_scale(&detached_windows[det_idx].window().window);
						let dscale = detached_windows[det_idx].window().content_scale();
						if let Some(ui_ev) = convert_sdl_event(&sdl_ev, dsx, dsy) {
							let det = &mut detached_windows[det_idx];
							if (det.window().client_frame || det.dockable)
								&& det.chrome.handle_event(&ui_ev, dscale)
							{
								continue;
							}
							let panel_id = detached_windows[det_idx].panel_id.clone();
							let wants_text = detached_windows[det_idx].ui.wants_text_input();
							if let MediaState::Model(model) = &mut media
								&& model.route_workspace_input(&ui_ev, wants_text, || {
									window.window.subsystem().clipboard().clipboard_text().ok()
								}) {
								continue;
							}
							if ui_ev.kind == InputEventKind::KeyDown
								&& ui_ev.ctrl()
								&& ui_ev.key == Key::V
								&& wants_text
								&& let Ok(text) = window.window.subsystem().clipboard().clipboard_text()
							{
								detached_windows[det_idx].ui.provide_clipboard(text);
							}
							if ui_ev.kind == InputEventKind::KeyDown && !ui_ev.key_repeat {
								if ui_ev.key == Key::F11 {
									detached_windows[det_idx].window().toggle_fullscreen()?;
									continue;
								}
								if ui_ev.key == Key::O && ui_ev.ctrl() && self.live_source.is_none() {
									open_files.request(&window, media.open_filters(), false)?;
									continue;
								}
								if ui_ev.key == Key::I && ui_ev.ctrl() && media.is_model_editor() {
									import_files.request(&window, MODEL_FILTERS, true)?;
									continue;
								}
							}
							let permit = !detached_windows[det_idx].minimized;
							if let MediaState::Model(model) = &mut media
								&& model.handle_detached_event(&panel_id, &ui_ev, permit)?
							{
								continue;
							}
							detached_windows[det_idx].ui.route_event(&ui_ev);
						}
						continue;
					}
					match &sdl_ev {
						sdl3::event::Event::Window {
							win_event: sdl3::event::WindowEvent::CloseRequested,
							window_id,
							..
						} if *window_id == window.window_id() => {
							running = false;
							continue;
						}
						sdl3::event::Event::Window {
							win_event: sdl3::event::WindowEvent::Minimized,
							..
						} => {
							minimized = true;
							if let MediaState::Model(model) = &mut media {
								model.cancel_imgui_pointer();
							}
							chrome.cancel();
							if let Some(queue) = &mut queued_input {
								queue.cancel(&mut ui);
							}
						}
						sdl3::event::Event::Window {
							win_event: sdl3::event::WindowEvent::Restored | sdl3::event::WindowEvent::Shown,
							..
						} => {
							minimized = false;
							content_scale = window.content_scale();
							(sx, sy) = window_pixel_scale(&window.window);
						}
						sdl3::event::Event::DropFile {
							filename,
							window_id,
							..
						} if *window_id == window.window.id() && self.live_source.is_none() => {
							if let Some(queue) = &mut queued_input {
								queue.cancel(&mut ui);
							}
							let [cw, ch] = ui.compose_extent().unwrap_or([w, h]);
							let viewport = viewport_mode::content_rect(cw, ch, content_scale);
							self.open_media_path(
								runtime,
								&mut media,
								&mut nav,
								&mut timeline_state,
								std::path::Path::new(filename),
								viewport,
							)?;
							continue;
						}
						sdl3::event::Event::Window {
							win_event: sdl3::event::WindowEvent::PixelSizeChanged(pw, ph),
							..
						} => {
							if *pw > 0 && *ph > 0 {
								let (pw, ph) = (*pw as u32, *ph as u32);
								presenter.notify_pixel_size_changed(pw, ph);
								ui.resize(pw, ph)?;
								nav.set_viewport_size(pw as f32, ph as f32)?;
								content_scale = window.content_scale();
								(sx, sy) = window_pixel_scale(&window.window);
							}
						}
						sdl3::event::Event::Window {
							win_event: sdl3::event::WindowEvent::MouseEnter,
							..
						} => {
							pointer_inside = true;
							controls_idle_ms = 0.0;
						}
						sdl3::event::Event::Window {
							win_event: sdl3::event::WindowEvent::MouseLeave,
							..
						} => {
							pointer_inside = false;
						}
						sdl3::event::Event::GamepadAdded { which, .. } => {
							if let Ok(pad) = window.open_gamepad(which.raw()) {
								gamepads.push(pad);
							}
						}
						sdl3::event::Event::GamepadRemoved { which, .. } => {
							gamepads.retain(|pad| pad.id().is_ok_and(|id| id != *which));
						}
						_ => {}
					}
					if let Some(ui_ev) = convert_sdl_event(&sdl_ev, sx, sy) {
						controls_idle_ms = 0.0;
						// A title-bar popup sits above both the dock and the content UI.
						if window.client_frame && chrome.handle_event(&ui_ev, content_scale) {
							continue;
						}
						let editor = media.is_model_editor();
						if let MediaState::Model(model) = &mut media
							&& model.route_workspace_input(&ui_ev, ui.wants_text_input(), || {
								window.window.subsystem().clipboard().clipboard_text().ok()
							}) {
							continue;
						}
						let editing_model_path = editor && ui.wants_text_input();
						// Feed OS clipboard text into the UI so any focused
						// text field can paste on Ctrl+V.
						if ui_ev.kind == InputEventKind::KeyDown
							&& ui_ev.ctrl()
							&& ui_ev.key == Key::V
							&& ui.wants_text_input()
							&& let Ok(text) = window.window.subsystem().clipboard().clipboard_text()
						{
							ui.provide_clipboard(text);
						}
						// Quit shortcut (disabled in the editor so Q / Ctrl+Q / Esc
						// never clash with selection tools or UI cancellation).
						if ui_ev.kind == InputEventKind::KeyDown
							&& !editor
							&& (ui_ev.key == self.config.key_quit || ui_ev.key == self.config.key_quit_q)
						{
							running = false;
							continue;
						}

						// Window shortcuts.
						if ui_ev.kind == InputEventKind::KeyDown && !ui_ev.key_repeat {
							if ui_ev.key == Key::F11 {
								window.toggle_fullscreen()?;
								continue;
							}
							if ui_ev.key == Key::O && ui_ev.ctrl() && self.live_source.is_none() {
								open_files.request(&window, media.open_filters(), false)?;
								continue;
							}
							if ui_ev.key == Key::I
								&& ui_ev.ctrl()
								&& !ui_ev.shift()
								&& !ui_ev.alt()
								&& !ui.wants_text_input()
								&& media.is_model_editor()
							{
								import_files.request(&window, MODEL_FILTERS, true)?;
								continue;
							}
							if ui_ev.key == Key::S
								&& ui_ev.ctrl()
								&& !ui_ev.alt()
								&& !ui.wants_text_input()
								&& let MediaState::Model(model) = &mut media
							{
								let authored = model.has_authored_save_path();
								if authored && ui_ev.shift() {
									continue;
								}
								if !authored && (ui_ev.shift() || model.scene_save_path().is_none()) {
									save_usd.request(&window, USD_EXPORT_FILTERS, UsdSaveKind::SaveAs)?;
								} else {
									report_scene_save(runtime, model.save_scene())?;
								}
								continue;
							}
							if ui_ev.key == Key::N
								&& ui_ev.ctrl()
								&& !ui_ev.shift()
								&& !ui_ev.alt()
								&& !ui.wants_text_input()
								&& media.is_model_editor()
							{
								if let Some(queue) = &mut queued_input {
									queue.cancel(&mut ui);
								}
								let [cw, ch] = ui.compose_extent().unwrap_or([w, h]);
								let viewport = viewport_mode::content_rect(cw, ch, content_scale);
								self.open_empty_editor_scene(
									runtime,
									&mut media,
									&mut nav,
									&mut timeline_state,
									viewport,
								)?;
								continue;
							}
						}

						// Donor temporal step shortcuts permit keyboard repeat.
						if ui_ev.kind == InputEventKind::KeyDown
							&& media.has_timeline()
							&& matches!(ui_ev.key, Key::Left | Key::Right | Key::Up | Key::Down)
						{
							let steps = match ui_ev.key {
								Key::Left => -1,
								Key::Right => 1,
								Key::Up => 5,
								_ => -5,
							};
							media.step_temporal(steps)?;
							continue;
						}

						if ui_ev.kind == InputEventKind::KeyDown && !ui_ev.key_repeat && !ui.wants_text_input()
						{
							if matches!(media, MediaState::Audio { .. }) {
								match ui_ev.key {
									Key::W => self.config.audio_view = ViewerAudioView::Waveform,
									Key::S => self.config.audio_view = ViewerAudioView::Spectrum,
									Key::M => self.config.audio_view = ViewerAudioView::Mel,
									_ => {}
								}
							}

							if ui_ev.key == Key::L && media.has_timeline() {
								self.config.loop_media = !self.config.loop_media;
								match &mut media {
									MediaState::Audio { player, .. } => {
										if let Some(player) = player.as_ref() {
											player.set_loop(self.config.loop_media);
										}
									}
									MediaState::Video { player } => {
										if let Some(player) = player.as_mut() {
											player.set_looping(self.config.loop_media);
										}
									}
									_ => {}
								}
								continue;
							}
							if ui_ev.key == self.config.key_canvas_background {
								self.config.canvas_background = match self.config.canvas_background {
									ViewerCanvasBackground::Dark => ViewerCanvasBackground::Gradient,
									ViewerCanvasBackground::Gradient => ViewerCanvasBackground::Dark,
								};
								continue;
							}
							if ui_ev.key == self.config.key_canvas_grid {
								self.config.show_canvas_grid = !self.config.show_canvas_grid;
								continue;
							}
						}

						// Live source raw events (before navigation).
						if let Some(source) = self.live_source.as_deref_mut()
							&& source.capabilities().receives_events
						{
							source.on_event(&ui_ev)?;
						}

						let timeline_consumed = if self.config.show_timeline && media.has_timeline() {
							let [cw, ch] = ui.compose_extent().unwrap_or([w, h]);
							timeline_state.handle_event(&ui_ev, PixelRect::new(0, 0, cw, ch), content_scale)
						} else {
							false
						};
						let pointer_event = matches!(
							ui_ev.kind,
							InputEventKind::MouseDown | InputEventKind::MouseScroll
						);
						let transport_pointer = timeline_consumed
							|| (pointer_event
								&& ((self.config.show_timeline && media.has_timeline() && {
									let [cw, ch] = ui.compose_extent().unwrap_or([w, h]);
									timeline::owns_pointer(PixelRect::new(0, 0, cw, ch), content_scale, ui_ev.mouse_y)
								}) || timeline_state.has_open_popup()));
						let waveform_rect = match &media {
							MediaState::Audio {
								analysis: Some(analysis),
								..
							} if self.config.audio_view == ViewerAudioView::Waveform
								&& analysis.envelope.is_some() =>
							{
								let [cw, ch] = ui.compose_extent().unwrap_or([w, h]);
								Some(audio_mode::visualization_rect(
									PixelRect::new(0, 0, cw, ch),
									content_scale,
									&self.config,
								))
							}
							_ => None,
						};
						let waveform_consumed =
							timeline_state
								.waveform
								.handle_event(&ui_ev, waveform_rect, transport_pointer);
						let source_controls = pointer_event
							&& self.live_source.as_deref().is_some_and(|source| {
								let [cw, ch] = ui.compose_extent().unwrap_or([w, h]);
								source
									.canvas_controls_rect(cw, ch, content_scale)
									.is_some_and(|rect| rect.contains(ui_ev.mouse_x, ui_ev.mouse_y))
							});
						if let MediaState::Model(model) = &mut media {
							if (ui_ev.kind != InputEventKind::KeyDown || !editing_model_path)
								&& model
									.handle_event(&ui_ev, !minimized && !transport_pointer && !source_controls)?
							{
								continue;
							}
							if model.camera_owns_secondary_press(&ui_ev) {
								continue;
							}
						} else {
							let nav_consumed = !transport_pointer
								&& !waveform_consumed
								&& !source_controls
								&& nav.handle_event(&ui_ev);
							if !nav_consumed {
								media.handle_event(&ui_ev, &self.config)?;
							}
						}

						if let Some(queue) = &mut queued_input {
							if !minimized || ui_ev.kind == InputEventKind::WindowBlur {
								queue.push(&mut ui, ui_ev);
							}
						} else {
							ui.route_event(&ui_ev);
						}
					}
				}

				for id in close_detached_ids {
					close_detached_window(&mut detached_windows, &id)?;
					if let MediaState::Model(model) = &mut media {
						model.close_detached_panel(&id);
					}
				}

				// Apply the file-dialog result from the previous frame.
				while let Ok(result) = open_rx.try_recv() {
					open_files.active = false;
					match result {
						Ok(paths) => {
							if let Some(path) = paths.into_iter().next() {
								if let Some(queue) = &mut queued_input {
									queue.cancel(&mut ui);
								}
								let [cw, ch] = ui.compose_extent().unwrap_or([w, h]);
								let viewport = viewport_mode::content_rect(cw, ch, content_scale);
								self.open_media_path(
									runtime,
									&mut media,
									&mut nav,
									&mut timeline_state,
									&path,
									viewport,
								)?;
							}
						}
						Err(sdl3::dialog::DialogError::Canceled) => {}
						Err(error) => {
							runtime.log(
								crate::LogLevel::Warn,
								crate::LogComponent::UI,
								format!("Viewer: open file dialog failed: {error}"),
							)?;
						}
					}
				}

				// Apply the import-dialog result (`File → Import`, multi-select):
				// every picked model is merged into the live scene.
				while let Ok(result) = import_rx.try_recv() {
					import_files.active = false;
					match result {
						Ok(paths) => {
							for path in paths {
								let imported = if let MediaState::Model(model) = &mut media {
									model.import_model(&path).map_err(|error| error.to_string())
								} else {
									Err("no model scene is open".to_owned())
								};
								if let Err(error) = imported {
									runtime.log(
										crate::LogLevel::Warn,
										crate::LogComponent::UI,
										format!("Viewer: could not import {}: {error}", path.display()),
									)?;
								}
							}
						}
						Err(sdl3::dialog::DialogError::Canceled) => {}
						Err(error) => {
							runtime.log(
								crate::LogLevel::Warn,
								crate::LogComponent::UI,
								format!("Viewer: import dialog failed: {error}"),
							)?;
						}
					}
				}

				// File-browse result — a properties `[…]` affix requested the
				// dialog; the row field picks the path up.
				while let Ok(result) = dialog_rx.try_recv() {
					dialog_files.active = false;
					match result {
						Ok(paths) => {
							if let Some(path) = paths.into_iter().next() {
								let text = path.to_string_lossy().into_owned();
								ui.set_file_dialog_result(text.clone());
								for det in &mut detached_windows {
									det.ui.set_file_dialog_result(text.clone());
								}
							}
						}
						Err(sdl3::dialog::DialogError::Canceled) => {}
						Err(error) => {
							runtime.log(
								crate::LogLevel::Warn,
								crate::LogComponent::UI,
								format!("Viewer: environment dialog failed: {error}"),
							)?;
						}
					}
				}

				// USD save-dialog result (File -> Save As / Export All / Export Selection).
				while let Ok((kind, result)) = save_usd_rx.try_recv() {
					save_usd.active = false;
					match result {
						Ok(paths) => {
							if let Some(mut path) = paths.into_iter().next() {
								if path.extension().is_none() {
									path.set_extension(if kind == UsdSaveKind::SaveAs {
										"usda"
									} else {
										"usdz"
									});
								}
								if let MediaState::Model(model) = &mut media {
									let selection_only = kind == UsdSaveKind::ExportSelection;
									match model.export_workspace_scene(&path, selection_only) {
										Ok(()) => {
											if kind == UsdSaveKind::SaveAs {
												model.set_scene_save_path(&path);
											}
											runtime.log(
												crate::LogLevel::Info,
												crate::LogComponent::UI,
												format!(
													"Editor: {} {} to {}",
													if kind == UsdSaveKind::SaveAs {
														"saved"
													} else {
														"exported"
													},
													if selection_only { "selection" } else { "scene" },
													path.display()
												),
											)?;
										}
										Err(error) => {
											runtime.log(
												crate::LogLevel::Warn,
												crate::LogComponent::UI,
												format!("Editor: USD export failed ({}): {error}", path.display()),
											)?;
										}
									}
								}
							}
						}
						Err(sdl3::dialog::DialogError::Canceled) => {}
						Err(error) => {
							runtime.log(
								crate::LogLevel::Warn,
								crate::LogComponent::UI,
								format!("Viewer: export file dialog failed: {error}"),
							)?;
						}
					}
				}

				if minimized && matches!(media, MediaState::Model(_)) {
					if !running {
						break;
					}
					std::thread::sleep(std::time::Duration::from_millis(16));
					continue;
				}

				// Recreate the swapchain after a resize.
				if presenter.needs_swapchain_recreate() {
					presenter.wait_presentation_idle()?;
					presenter.recreate_swapchain(&window)?;
				}

				// Per-frame update.
				nav.set_motion_speed(self.config.motion_speed);
				nav.update(delta_ms);
				media.update()?;
				if let Some(source) = self.live_source.as_deref_mut() {
					source.update(delta_ms)?;
					media.update_live_texture(source.canvas_texture(), &mut nav)?;
				}

				// Build frame.
				let [compose_w, compose_h] = ui.compose_extent().unwrap_or([w, h]);
				ui.set_content_scale(content_scale)?;
				ui.set_motion_speed(self.config.motion_speed)?;
				if let Some(queue) = &mut queued_input {
					queue.drain_frame(&mut ui);
				}
				ui.begin_frame(delta_ms);
				let chrome_visible = !media.has_timeline()
					|| !self.config.auto_hide_controls
					|| !media.is_playing()
					|| (pointer_inside && controls_idle_ms < self.config.controls_hide_delay_ms as f32)
					|| chrome.has_open_menu()
					|| timeline_state.has_open_popup()
					|| timeline_state.is_scrubbing();
				render_frame(
					&mut ui,
					&mut media,
					&mut nav,
					&mut self.config,
					compose_w,
					compose_h,
					content_scale,
					chrome_visible,
					&mut timeline_state,
					&mut hud_state,
				)?;
				if let MediaState::Model(model) = &mut media
					&& model.take_grid_toggle()
				{
					self.config.show_canvas_grid = !self.config.show_canvas_grid;
				}
				if matches!(media, MediaState::Live { .. } | MediaState::Workspace)
					&& let Some(source) = self.live_source.as_deref_mut()
				{
					source.render(&mut ui, compose_w, compose_h)?;
				}
				let mut request_new_scene = false;
				if chrome_visible {
					running &= chrome.render(
						&mut ui,
						&window,
						[compose_w, compose_h],
						[content_scale; 2],
						|frame, font, size| {
							if let MediaState::Model(model) = &mut media
								&& let Some(ws_actions) = model.draw_workspace_menu(frame, font, size)
							{
								if ws_actions.new_scene {
									request_new_scene = true;
								}
								if ws_actions.open_file {
									open_files.request(&window, media.open_filters(), false)?;
								}
								if ws_actions.import_file {
									import_files.request(&window, MODEL_FILTERS, true)?;
								}
								if (ws_actions.save_scene || ws_actions.save_scene_as)
									&& let MediaState::Model(model) = &mut media
								{
									if !model.has_authored_save_path()
										&& (ws_actions.save_scene_as || model.scene_save_path().is_none())
									{
										save_usd.request(&window, USD_EXPORT_FILTERS, UsdSaveKind::SaveAs)?;
									} else {
										report_scene_save(runtime, model.save_scene())?;
									}
								}
								if ws_actions.export_all {
									save_usd.request(&window, USD_EXPORT_FILTERS, UsdSaveKind::ExportAll)?;
								}
								if ws_actions.export_selection {
									save_usd.request(&window, USD_EXPORT_FILTERS, UsdSaveKind::ExportSelection)?;
								}
								return Ok(!ws_actions.exit);
							}
							let actions = menu::draw(frame, font, size, &mut media, &mut nav, &mut self.config);
							if actions.open_file {
								open_files.request(&window, media.open_filters(), false)?;
							}
							if actions.import_file {
								import_files.request(&window, MODEL_FILTERS, true)?;
							}
							if actions.fit_to_window {
								nav.fit_to_window_animated(true)?;
							}
							Ok(!actions.quit)
						},
					)?;
				}
				if window.client_frame
					&& presenter.has_transparent_composition()
					&& !window.window.is_maximized()
					&& window.window.fullscreen_state() == sdl3::video::FullscreenType::Off
				{
					// Compositors draw no frame for undecorated surfaces; the
					// client frame supplies its own GNOME-style edge outline
					// in the scrubber track's dark grey.
					ui.rect_outline_rounded_at(
						PixelRect::new(0, 0, compose_w, compose_h),
						crate::Color {
							a: 1.0,
							..self.config.style.surface
						},
						content_scale.round().max(1.0) as u32,
						PixelRect::new(0, 0, compose_w, compose_h),
						crate::runtime::window_decoration::CORNER_RADIUS * content_scale,
					);
					ui.mask_rounded_rect(
						PixelRect::new(0, 0, compose_w, compose_h),
						crate::runtime::window_decoration::CORNER_RADIUS * content_scale,
						crate::Color::new(0.0, 0.0, 0.0, 0.0),
					)?;
				}
				ui.end_frame();
				if request_new_scene && media.is_model_editor() {
					if let Some(queue) = &mut queued_input {
						queue.cancel(&mut ui);
					}
					let [cw, ch] = ui.compose_extent().unwrap_or([w, h]);
					let viewport = viewport_mode::content_rect(cw, ch, content_scale);
					self.open_empty_editor_scene(
						runtime,
						&mut media,
						&mut nav,
						&mut timeline_state,
						viewport,
					)?;
				}

				// Reflect the frame's widget cursor request on the OS
				// pointer (split-handle resize shapes).
				window.set_ui_cursor(ui.cursor())?;

				// Apply widget clipboard writes (Ctrl+C / Ctrl+X in text
				// fields) to the OS clipboard.
				let imgui_clipboard = match &mut media {
					MediaState::Model(model) if model.is_editor() => model.take_imgui_clipboard_write(),
					_ => None,
				};
				if let Some(text) = imgui_clipboard.or_else(|| ui.take_clipboard_write()) {
					let _ = window
						.window
						.subsystem()
						.clipboard()
						.set_clipboard_text(&text);
				}

				// A widget requested clipboard text (context-menu Paste
				// Value) — refill it so the paste applies next frame.
				let imgui_clip_read = match &mut media {
					MediaState::Model(model) if model.is_editor() => model.take_imgui_clipboard_read(),
					_ => false,
				};
				let ui_clip_read = ui.take_clipboard_read();
				if (imgui_clip_read || ui_clip_read)
					&& let Ok(text) = window.window.subsystem().clipboard().clipboard_text()
				{
					if imgui_clip_read && let MediaState::Model(model) = &mut media {
						model.provide_imgui_clipboard(text.clone());
					}
					if ui_clip_read {
						ui.provide_clipboard(text);
					}
				}

				// A widget requested an OS file dialog (a `[…]` browse affix).
				if let Some(kind) = ui.take_file_dialog_request() {
					let filters = match kind {
						FileDialogKind::Environment => ENV_FILTERS,
						FileDialogKind::Image => IMAGE_FILTERS,
					};
					dialog_files.request(&window, filters, false)?;
				}
				if let Some(picker) = ui.take_open_file_picker() {
					show_widget_open_file_picker(picker, &window);
				}

				// IME: enable platform text input and anchor the candidate
				// window while a text widget holds focus.
				match ui.text_input_rect() {
					Some(rect) => {
						if !ime_active {
							window.set_text_input_active(true);
							ime_active = true;
						}
						window.set_text_input_area(rect.x, rect.y, rect.w, rect.h, 0);
					}
					None if ime_active => {
						window.set_text_input_active(false);
						ime_active = false;
					}
					None => {}
				}

				// Renderer targets already contain the complete frame. Present them
				// directly so the image-backed target never takes a host detour.
				if presenter.has_swapchain() {
					let suboptimal = if let Some(texture) = borrowed_texture
						&& texture.render_target_image().is_some()
					{
						presenter.present_texture(texture)?
					} else {
						ui.present_to(&mut presenter)?
					};
					if suboptimal {
						let [dw, dh] = window.drawable_extent();
						presenter.notify_pixel_size_changed(dw, dh);
					}
				}

				// Sync detached panel OS windows (spawn newly undocked, close toggled-off).
				if let MediaState::Model(model) = &mut media {
					for id in model.take_close_detached_requests() {
						close_detached_window(&mut detached_windows, &id)?;
					}
					for req in model.take_detach_requests() {
						if let Some(existing) = detached_windows.iter().find(|d| d.panel_id == req.id) {
							existing.window().raise();
							model.set_panel_detached(&req.id, true);
							continue;
						}
						let panel_id = req.id.clone();
						let dockable = req.dockable;
						match DetachedWindow::spawn(runtime, &window, req, self.config.style.clone()) {
							Ok(det) => {
								model.set_panel_detached(&panel_id, true);
								detached_windows.push(det);
							}
							Err(error) => {
								runtime.log(
									crate::LogLevel::Warn,
									crate::LogComponent::UI,
									format!("Viewer: could not open detached window {panel_id}: {error}"),
								)?;
								if dockable {
									model.dock_panel(&panel_id);
								}
							}
						}
					}

					// Render and present each detached OS panel window.
					let mut to_dock: Vec<String> = Vec::new();
					let mut to_close: Vec<String> = Vec::new();
					for det in &mut detached_windows {
						if det.minimized {
							continue;
						}
						if det.presenter.needs_swapchain_recreate() {
							det.presenter.wait_presentation_idle()?;
							det.presenter.recreate_owned_swapchain()?;
						}
						let [dw, dh] = det
							.ui
							.compose_extent()
							.unwrap_or_else(|| det.window().drawable_extent());
						if dw == 0 || dh == 0 {
							continue;
						}
						let dscale = det.window().content_scale();
						det.ui.set_content_scale(dscale)?;
						det.ui.set_motion_speed(self.config.motion_speed)?;
						det.ui.begin_frame(delta_ms);
						let panel_rect = viewport_mode::content_rect(dw, dh, dscale);
						model.render_detached_panel(&det.panel_id, &mut det.ui, panel_rect)?;
						let det_window = det
							.presenter
							.owned_window()
							.expect("detached presenter owns window");
						let bar_action = det.chrome.render_panel(
							&mut det.ui,
							det_window,
							[dw, dh],
							[dscale; 2],
							&det.title,
							det.dockable,
						)?;
						if det.window().client_frame
							&& det.presenter.has_transparent_composition()
							&& !det.window().window.is_maximized()
							&& det.window().window.fullscreen_state() == sdl3::video::FullscreenType::Off
						{
							det.ui.rect_outline_rounded_at(
								PixelRect::new(0, 0, dw, dh),
								crate::Color {
									a: 1.0,
									..self.config.style.surface
								},
								dscale.round().max(1.0) as u32,
								PixelRect::new(0, 0, dw, dh),
								crate::runtime::window_decoration::CORNER_RADIUS * dscale,
							);
							det.ui.mask_rounded_rect(
								PixelRect::new(0, 0, dw, dh),
								crate::runtime::window_decoration::CORNER_RADIUS * dscale,
								crate::Color::new(0.0, 0.0, 0.0, 0.0),
							)?;
						}
						det.ui.end_frame();
						det.window().set_ui_cursor(det.ui.cursor())?;
						if let Some(text) = det.ui.take_clipboard_write() {
							let _ = window
								.window
								.subsystem()
								.clipboard()
								.set_clipboard_text(&text);
						}
						if det.ui.take_clipboard_read()
							&& let Ok(text) = window.window.subsystem().clipboard().clipboard_text()
						{
							det.ui.provide_clipboard(text);
						}
						if let Some(kind) = det.ui.take_file_dialog_request() {
							let filters = match kind {
								FileDialogKind::Environment => ENV_FILTERS,
								FileDialogKind::Image => IMAGE_FILTERS,
							};
							dialog_files.request(det.window(), filters, false)?;
						}
						if let Some(picker) = det.ui.take_open_file_picker() {
							show_widget_open_file_picker(picker, det.window());
						}
						match det.ui.text_input_rect() {
							Some(rect) => {
								if !det.ime_active {
									det.window().set_text_input_active(true);
									det.ime_active = true;
								}
								det
									.window()
									.set_text_input_area(rect.x, rect.y, rect.w, rect.h, 0);
							}
							None if det.ime_active => {
								det.window().set_text_input_active(false);
								det.ime_active = false;
							}
							None => {}
						}
						if det.presenter.has_swapchain() {
							let suboptimal = det.ui.present_to(&mut det.presenter)?;
							if suboptimal {
								let [pw, ph] = det.window().drawable_extent();
								det.presenter.notify_pixel_size_changed(pw, ph);
							}
						}
						if bar_action.dock {
							to_dock.push(det.panel_id.clone());
						} else if !bar_action.keep_open {
							to_close.push(det.panel_id.clone());
						}
					}
					for id in to_dock {
						close_detached_window(&mut detached_windows, &id)?;
						model.dock_panel(&id);
					}
					for id in to_close {
						close_detached_window(&mut detached_windows, &id)?;
						model.close_detached_panel(&id);
					}
					// Drain any close requests emitted during detached panel rendering
					// (e.g. clicking the OK button inside the About window).
					for id in model.take_close_detached_requests() {
						close_detached_window(&mut detached_windows, &id)?;
					}
				}
			}
			Ok(())
		})();

		// Close every initialized session even when rendering or event handling
		// fails. Preserve the first error while still attempting later cleanup.
		for det in detached_windows.drain(..) {
			preserve_first(&mut run_result, det.close());
		}
		preserve_first(&mut run_result, presenter.wait_presentation_idle());
		if source_opened && let Some(source) = self.live_source.as_deref_mut() {
			preserve_first(&mut run_result, source.close());
		}
		preserve_first(&mut run_result, media.close());
		preserve_first(&mut run_result, ui.close());
		run_result
	}

	/// Replace the open media with the file at `path`, keeping the window,
	/// runtime, and presenter alive. A failed open keeps the current media and
	/// is logged rather than propagated.
	fn open_media_path<'runtime>(
		&mut self,
		runtime: &'runtime Runtime,
		media: &mut MediaState<'runtime>,
		nav: &mut Navigation,
		timeline_state: &mut timeline::TransportState,
		path: &std::path::Path,
		model_viewport: PixelRect,
	) -> Result<()> {
		let config = ViewerConfig {
			path: path.to_string_lossy().into_owned(),
			..self.config.clone()
		};
		let mut new_media = match MediaState::open(
			runtime,
			&config,
			None,
			model_viewport,
			self.model_workspace.as_ref(),
		) {
			Ok(media) => media,
			Err(error) => {
				runtime.log(
					crate::LogLevel::Warn,
					crate::LogComponent::UI,
					format!("Viewer: could not open {}: {error}", path.display()),
				)?;
				return Ok(());
			}
		};
		if let (MediaState::Model(previous), MediaState::Model(next)) = (&mut *media, &mut new_media) {
			next.inherit_preview(previous);
		}
		let mut previous = std::mem::replace(media, new_media);
		previous.close()?;
		self.config = config;
		let (cw, ch) = media.content_size().unwrap_or((0, 0));
		nav.set_content_size(cw as f32, ch as f32)?;
		nav.fit_to_window()?;
		*timeline_state = timeline::TransportState::default();
		Ok(())
	}

	fn open_empty_editor_scene<'runtime>(
		&mut self,
		runtime: &'runtime Runtime,
		media: &mut MediaState<'runtime>,
		nav: &mut Navigation,
		timeline_state: &mut timeline::TransportState,
		model_viewport: PixelRect,
	) -> Result<()> {
		let config = ViewerConfig {
			path: String::new(),
			..self.config.clone()
		};
		let mut new_media = MediaState::open(
			runtime,
			&config,
			None,
			model_viewport,
			self.model_workspace.as_ref(),
		)?;
		if let (MediaState::Model(previous), MediaState::Model(next)) = (&mut *media, &mut new_media) {
			next.inherit_workspace_fresh(previous);
		}
		let mut previous = std::mem::replace(media, new_media);
		previous.close()?;
		self.config = config;
		let (cw, ch) = media.content_size().unwrap_or((0, 0));
		nav.set_content_size(cw as f32, ch as f32)?;
		nav.fit_to_window()?;
		*timeline_state = timeline::TransportState::default();
		Ok(())
	}
}

fn preserve_first(result: &mut Result<()>, next: Result<()>) {
	if result.is_ok() {
		*result = next;
	}
}

/// Secondary OS window hosting one undocked Editor panel or tool window.
struct DetachedWindow<'runtime> {
	panel_id: String,
	title: String,
	dockable: bool,
	presenter: Presenter<'static>,
	ui: Ui<'runtime>,
	chrome: TitleBar,
	minimized: bool,
	ime_active: bool,
}

impl<'runtime> DetachedWindow<'runtime> {
	fn spawn(
		runtime: &'runtime Runtime,
		parent: &SdlWindow,
		req: viewport_mode::DetachedPanelRequest,
		style: crate::UiStyle,
	) -> Result<Self> {
		let window_title = format!("{} — OA Editor", req.title);
		let child = parent.create_secondary(&window_title, req.width, req.height, true)?;
		let [pw, ph] = child.drawable_extent();
		let mut presenter = Presenter::new_owned(runtime, child)?;
		if !presenter.supports_swapchain() || !presenter.has_present() {
			return Err(Error::missing_capability(
				"Detached panel window requires swapchain presentation support",
			));
		}
		presenter.init_owned_swapchain()?;
		let ui = Ui::init_with_style(runtime, pw.max(1), ph.max(1), style)?;
		Ok(Self {
			panel_id: req.id,
			title: req.title,
			dockable: req.dockable,
			presenter,
			ui,
			chrome: TitleBar::new(),
			minimized: false,
			ime_active: false,
		})
	}

	fn window(&self) -> &SdlWindow {
		self
			.presenter
			.owned_window()
			.expect("detached window presenter owns its SdlWindow")
	}

	fn window_id(&self) -> u32 {
		self.window().window_id()
	}

	fn close(mut self) -> Result<()> {
		let mut result = Ok(());
		preserve_first(&mut result, self.presenter.wait_presentation_idle());
		preserve_first(&mut result, self.presenter.close_swapchain());
		preserve_first(&mut result, self.ui.close());
		drop(self.presenter);
		result
	}
}

fn close_detached_window(windows: &mut Vec<DetachedWindow<'_>>, panel_id: &str) -> Result<()> {
	if let Some(pos) = windows.iter().position(|w| w.panel_id == panel_id) {
		let det = windows.remove(pos);
		det.close()?;
	}
	Ok(())
}

// ── Open-file dialog ──────────────────────────────────────────────────────────

type OpenFileResult = std::result::Result<Vec<std::path::PathBuf>, sdl3::dialog::DialogError>;

fn show_widget_open_file_picker(picker: crate::ui::OpenFilePicker, window: &SdlWindow) {
	let filters = [sdl3::dialog::DialogFileFilter {
		name: picker.label,
		pattern: picker.extensions,
	}];
	let reply = picker.reply.clone();
	let directory = picker
		.directory
		.as_deref()
		.filter(|path| path.to_str().is_some_and(|path| !path.contains('\0')));
	let result = show_open_file_dialog(
		window,
		&filters,
		directory,
		false,
		Box::new(move |result, _| {
			let result = match result {
				// The SDL Zenity backend can report cancellation as a single empty path.
				Ok(paths) => Ok(paths.into_iter().find(|path| !path.as_os_str().is_empty())),
				Err(sdl3::dialog::DialogError::Canceled) => Ok(None),
				Err(error) => Err(open_dialog_error(error)),
			};
			let _ = reply.send(result);
		}),
	);
	if let Err(error) = result {
		let _ = picker.reply.send(Err(error));
	}
}

fn open_dialog_error(error: sdl3::dialog::DialogError) -> Error {
	Error::backend_failure(
		"SDL3",
		"open file dialog",
		std::io::Error::other(error.to_string()),
	)
}

fn show_open_file_dialog(
	window: &SdlWindow,
	filters: &[sdl3::dialog::DialogFileFilter<'_>],
	directory: Option<&std::path::Path>,
	many: bool,
	callback: sdl3::dialog::DialogCallback,
) -> Result<()> {
	sdl3::dialog::show_open_file_dialog(filters, directory, many, &window.window, callback)
		.map_err(open_dialog_error)
}

/// Filters for the File > Open media dialog.
const OPEN_FILTERS: &[sdl3::dialog::DialogFileFilter<'_>] = &[
	sdl3::dialog::DialogFileFilter {
		name: "Media",
		pattern: "glb;gltf;usd;usda;usdc;usdz;png;jpg;jpeg;bmp;tga;gif;webp;mp4;mkv;webm;avi;mov;mpg;mpeg;mp3;wav;flac;ogg;opus;m4a",
	},
	sdl3::dialog::DialogFileFilter {
		name: "All files",
		pattern: "*",
	},
];

const MODEL_FILTERS: &[sdl3::dialog::DialogFileFilter<'_>] = &[sdl3::dialog::DialogFileFilter {
	name: "3D models (glTF / USD)",
	pattern: "glb;gltf;usd;usda;usdc;usdz",
}];

fn validate_model_workspace_source(config: &ViewerConfig) -> Result<()> {
	if config.mode != ViewerMode::Auto
		|| (!config.path.is_empty()
			&& !viewport_mode::is_model_path(std::path::Path::new(&config.path)))
	{
		return Err(Error::invalid_argument(
			"OA Editor requires a GLB, glTF, USD, or USDZ file (or empty path for a new scene)",
		));
	}
	Ok(())
}

/// Filters for the OpenUSD export save dialog.
const USD_EXPORT_FILTERS: &[sdl3::dialog::DialogFileFilter<'_>] = &[
	sdl3::dialog::DialogFileFilter {
		name: "OpenUSD Package (*.usdz)",
		pattern: "usdz",
	},
	sdl3::dialog::DialogFileFilter {
		name: "OpenUSD ASCII (*.usda)",
		pattern: "usda",
	},
	sdl3::dialog::DialogFileFilter {
		name: "OpenUSD (*.usd)",
		pattern: "usd",
	},
];

/// Filters for the environment-map browse dialog.
const ENV_FILTERS: &[sdl3::dialog::DialogFileFilter<'_>] = &[
	sdl3::dialog::DialogFileFilter {
		name: "Environment",
		pattern: "exr;hdr",
	},
	sdl3::dialog::DialogFileFilter {
		name: "All files",
		pattern: "*",
	},
];

/// Filters for texture-node `file` browses — every format the image codec
/// layer decodes, `.exr`/`.hdr` included.
const IMAGE_FILTERS: &[sdl3::dialog::DialogFileFilter<'_>] = &[
	sdl3::dialog::DialogFileFilter {
		name: "Images",
		pattern: "png;jpg;jpeg;webp;bmp;tga;tif;tiff;exr;hdr",
	},
	sdl3::dialog::DialogFileFilter {
		name: "All files",
		pattern: "*",
	},
];

/// Pending OS file-dialog request. The SDL dialog completes asynchronously;
/// the chosen path arrives on the channel and is applied on the next frame.
pub(super) struct OpenFileRequest {
	tx: std::sync::mpsc::Sender<OpenFileResult>,
	active: bool,
}

impl OpenFileRequest {
	fn new() -> (Self, std::sync::mpsc::Receiver<OpenFileResult>) {
		let (tx, rx) = std::sync::mpsc::channel();
		(Self { tx, active: false }, rx)
	}

	/// Show the OS open-file dialog unless one is already pending. `many`
	/// enables multi-select (`File → Import`); the receiver gets every path.
	pub(super) fn request(
		&mut self,
		window: &SdlWindow,
		filters: &[sdl3::dialog::DialogFileFilter<'_>],
		many: bool,
	) -> Result<()> {
		if self.active {
			return Ok(());
		}
		let tx = self.tx.clone();
		show_open_file_dialog(
			window,
			filters,
			None,
			many,
			Box::new(move |result, _filter| {
				let _ = tx.send(result);
			}),
		)?;
		self.active = true;
		Ok(())
	}
}

/// Pending OS save-file dialog request for USD scene/selection export.
/// Why a USD save-file dialog was opened: a one-off export or `Save As`,
/// which also records the picked path as the scene's save target.
#[derive(Clone, Copy, PartialEq, Eq)]
enum UsdSaveKind {
	ExportAll,
	ExportSelection,
	SaveAs,
}

/// Log the outcome of a direct `Ctrl+S` scene save (no dialog involved).
fn report_scene_save(runtime: &Runtime, result: Result<std::path::PathBuf>) -> Result<()> {
	match result {
		Ok(path) => runtime.log(
			crate::LogLevel::Info,
			crate::LogComponent::UI,
			format!("Editor: saved scene to {}", path.display()),
		),
		Err(error) => runtime.log(
			crate::LogLevel::Warn,
			crate::LogComponent::UI,
			format!("Editor: save failed: {error}"),
		),
	}
}

struct SaveFileRequest {
	tx: std::sync::mpsc::Sender<(UsdSaveKind, OpenFileResult)>,
	active: bool,
}

impl SaveFileRequest {
	fn new() -> (
		Self,
		std::sync::mpsc::Receiver<(UsdSaveKind, OpenFileResult)>,
	) {
		let (tx, rx) = std::sync::mpsc::channel();
		(Self { tx, active: false }, rx)
	}

	fn request(
		&mut self,
		window: &SdlWindow,
		filters: &[sdl3::dialog::DialogFileFilter<'_>],
		kind: UsdSaveKind,
	) -> Result<()> {
		if self.active {
			return Ok(());
		}
		let tx = self.tx.clone();
		sdl3::dialog::show_save_file_dialog(
			filters,
			None::<&std::path::Path>,
			&window.window,
			Box::new(move |result, _filter| {
				let _ = tx.send((kind, result));
			}),
		)
		.map_err(|e| {
			Error::backend_failure(
				"SDL3",
				"save file dialog",
				std::io::Error::other(e.to_string()),
			)
		})?;
		self.active = true;
		Ok(())
	}
}

// ── Frame render ──────────────────────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
fn render_frame(
	ui: &mut Ui<'_>,
	media: &mut MediaState,
	nav: &mut Navigation,
	config: &mut ViewerConfig,
	w: u32,
	h: u32,
	content_scale: f32,
	chrome_visible: bool,
	timeline_state: &mut timeline::TransportState,
	hud_state: &mut overlay::HudState,
) -> Result<()> {
	let full_rect = PixelRect::new(0, 0, w, h);

	// Canvas background.
	if media.has_visual_content() || matches!(media, MediaState::Audio { .. }) {
		let (cw, ch) = media.content_size().unwrap_or((w, h));
		let destination = PixelRect::new(
			nav.pan_x() as i32,
			nav.pan_y() as i32,
			(cw as f32 * nav.zoom()).max(1.0) as u32,
			(ch as f32 * nav.zoom()).max(1.0) as u32,
		);
		overlay::draw_canvas_background(
			ui,
			full_rect,
			destination,
			nav.zoom(),
			content_scale,
			media.has_visual_content(),
			config,
		)?;
	}

	// Media content area.
	match media {
		MediaState::Image {
			texture,
			channel_mode,
		} => {
			let tex_ref: Option<&Texture> = texture.as_ref().as_ref();
			image_mode::render(ui, tex_ref, nav, channel_mode, full_rect, config)?;
		}
		MediaState::Model(model) => {
			model.render(ui, viewport_mode::content_rect(w, h, content_scale), config)?;
		}
		MediaState::Video { player } => {
			video_mode::render(ui, player.as_mut().as_mut(), nav)?;
		}
		MediaState::Audio { player, analysis } => {
			let p: Option<&mut crate::AudioPlayer> = player.as_mut().as_mut();
			let a: Option<&audio_view::AudioAnalysis> = analysis.as_ref();
			audio_mode::render(ui, p, a, full_rect, config, &mut timeline_state.waveform)?;
		}
		MediaState::Live {
			texture,
			channel_mode,
		} => {
			image_mode::render(
				ui,
				texture.as_ref().as_ref(),
				nav,
				channel_mode,
				full_rect,
				config,
			)?;
		}
		MediaState::Workspace => {}
		MediaState::Empty => {}
	}

	// Timeline (temporal modes).
	let mut hud_inset = 0.0;
	if chrome_visible && config.show_timeline && media.has_timeline() {
		timeline::render(ui, media, config, full_rect, timeline_state)?;
		// Transport block top = title row above the scrubber bar.
		let bar = timeline::geometry(full_rect, ui.content_scale());
		let title_top = bar.y - (34.0 * ui.content_scale()).round().max(1.0) as i32;
		hud_inset = (full_rect.h as i32 - title_top).max(0) as f32;
	}
	if !matches!(media, MediaState::Model(_)) {
		overlay::draw_hud(
			ui,
			full_rect,
			nav,
			media.mode_name(),
			hud_inset,
			config,
			hud_state,
		)?;
	}

	Ok(())
}

// ── Media state ───────────────────────────────────────────────────────────────

#[allow(dead_code)]
enum MediaState<'runtime> {
	Image {
		texture: Box<Option<Texture>>,
		channel_mode: image_mode::ChannelMode,
	},
	Model(Box<viewport_mode::ModelMode<'runtime>>),
	Video {
		player: Box<Option<crate::MediaPlayer>>,
	},
	Audio {
		player: Box<Option<crate::AudioPlayer>>,
		analysis: Option<audio_view::AudioAnalysis>,
	},
	Live {
		texture: Box<Option<Texture>>,
		channel_mode: image_mode::ChannelMode,
	},
	Workspace,
	Empty,
}

impl<'runtime> MediaState<'runtime> {
	fn open(
		runtime: &'runtime Runtime,
		config: &ViewerConfig,
		borrowed: Option<&Texture>,
		model_viewport: PixelRect,
		editor: Option<&ModelWorkspaceConfig>,
	) -> Result<Self> {
		if editor.is_some() {
			validate_model_workspace_source(config)?;
		}
		match config.mode {
			ViewerMode::Image => {
				let texture = if let Some(t) = borrowed {
					Some(t.clone())
				} else if !config.path.is_empty() {
					Some(image_mode::load_texture(runtime, &config.path)?)
				} else {
					None
				};
				Ok(Self::Image {
					texture: Box::new(texture),
					channel_mode: image_mode::ChannelMode::Rgb,
				})
			}
			ViewerMode::Video => {
				let player = if !config.path.is_empty() {
					Some(video_mode::open(runtime, config)?)
				} else {
					None
				};
				Ok(Self::Video {
					player: Box::new(player),
				})
			}
			ViewerMode::Audio => {
				let (player, analysis) = if !config.path.is_empty() {
					let a = audio_view::analyze(runtime, &config.path, config)?;
					let p = audio_mode::open(runtime, config)?;
					(Some(p), a)
				} else {
					(None, None)
				};
				Ok(Self::Audio {
					player: Box::new(player),
					analysis,
				})
			}
			ViewerMode::Live => Ok(Self::Live {
				texture: Box::new(None),
				channel_mode: image_mode::ChannelMode::Rgb,
			}),
			ViewerMode::Workspace => Ok(Self::Workspace),
			ViewerMode::Auto if editor.is_some() && config.path.is_empty() => {
				Ok(Self::Model(Box::new(viewport_mode::ModelMode::open_empty(
					runtime,
					model_viewport,
					crate::input::CameraNavigationConfig::preset(config.camera_preset),
					editor.map(|create| create as &dyn Fn(ModelView) -> Box<dyn ModelWorkspace>),
				)?)))
			}
			ViewerMode::Auto if viewport_mode::is_model_path(std::path::Path::new(&config.path)) => {
				Ok(Self::Model(Box::new(viewport_mode::ModelMode::open(
					runtime,
					std::path::Path::new(&config.path),
					model_viewport,
					crate::input::CameraNavigationConfig::preset(config.camera_preset),
					editor.map(|create| create as &dyn Fn(ModelView) -> Box<dyn ModelWorkspace>),
				)?)))
			}
			ViewerMode::Auto => {
				// Try image → video → audio in donor order.
				if let Ok(texture) = image_mode::load_texture(runtime, &config.path) {
					return Ok(Self::Image {
						texture: Box::new(Some(texture)),
						channel_mode: image_mode::ChannelMode::Rgb,
					});
				}
				let video_error = match video_mode::open(runtime, config) {
					Ok(player) => {
						return Ok(Self::Video {
							player: Box::new(Some(player)),
						});
					}
					Err(error) => error,
				};
				let audio_error = match audio_mode::open(runtime, config) {
					Ok(mut player) => {
						let analysis = match audio_view::analyze(runtime, &config.path, config) {
							Ok(analysis) => analysis,
							Err(error) => {
								let _ = player.close();
								return Err(error);
							}
						};
						return Ok(Self::Audio {
							player: Box::new(Some(player)),
							analysis,
						});
					}
					Err(error) => error,
				};
				Err(Error::with_kind(
					video_error.kind(),
					format!("Viewer could not open media (video: {video_error}, audio: {audio_error})"),
				))
			}
		}
	}

	fn is_model_editor(&self) -> bool {
		matches!(self, Self::Model(model) if model.is_editor())
	}

	fn open_filters(&self) -> &'static [sdl3::dialog::DialogFileFilter<'static>] {
		if self.is_model_editor() {
			MODEL_FILTERS
		} else {
			OPEN_FILTERS
		}
	}

	fn has_visual_content(&self) -> bool {
		matches!(
			self,
			Self::Image { .. } | Self::Video { .. } | Self::Live { .. } | Self::Workspace
		)
	}

	fn mode_name(&self) -> &'static str {
		match self {
			Self::Image { .. } => "Image",
			Self::Model(_) => "Model",
			Self::Video { .. } => "Video",
			Self::Audio { .. } => "Audio",
			Self::Live { .. } => "Live",
			Self::Workspace => "Workspace",
			Self::Empty => "Empty",
		}
	}

	fn has_timeline(&self) -> bool {
		matches!(self, Self::Video { .. } | Self::Audio { .. })
	}

	fn content_size(&self) -> Option<(u32, u32)> {
		match self {
			Self::Image { texture, .. } | Self::Live { texture, .. } => texture
				.as_ref()
				.as_ref()
				.map(|t| (t.width() as u32, t.height() as u32)),
			Self::Video { player } => player
				.as_ref()
				.as_ref()
				.and_then(|p| p.info().map(|info| (info.width(), info.height()))),
			_ => None,
		}
	}

	fn update(&mut self) -> Result<()> {
		match self {
			Self::Video { player } => {
				if let Some(player) = player.as_mut() {
					// Bound catch-up after seeks, window stalls, or resize.
					player.tick(4)?;
				}
			}
			Self::Audio { player, .. } => {
				if let Some(player) = player.as_ref() {
					player.check_playback()?;
				}
			}
			_ => {}
		}
		Ok(())
	}

	fn update_live_texture(&mut self, source: Option<&Texture>, nav: &mut Navigation) -> Result<()> {
		let previous = self.content_size();
		if let Self::Live { texture, .. } = self {
			**texture = source.cloned();
			if let Some((width, height)) = self.content_size()
				&& previous != Some((width, height))
			{
				nav.set_content_size(width as f32, height as f32)?;
				nav.fit_to_window()?;
			}
		}
		Ok(())
	}

	fn handle_event(
		&mut self,
		ev: &crate::input::types::InputEvent,
		config: &ViewerConfig,
	) -> Result<()> {
		if ev.kind != InputEventKind::KeyDown || ev.key_repeat {
			return Ok(());
		}
		match self {
			Self::Image { channel_mode, .. } | Self::Live { channel_mode, .. } => {
				image_mode::handle_event(ev, channel_mode, config);
			}
			Self::Video { .. } | Self::Audio { .. } if ev.key == Key::Space => {
				self.toggle_play()?;
			}
			_ => {}
		}
		Ok(())
	}

	fn close(&mut self) -> Result<()> {
		match self {
			Self::Model(model) => model.close(),
			Self::Video { player } => player
				.as_mut()
				.as_mut()
				.map_or(Ok(()), |player| player.close()),
			Self::Audio { player, .. } => {
				if let Some(player) = player.as_mut().as_mut() {
					player.close()?;
				}
				Ok(())
			}
			Self::Image { .. } | Self::Live { .. } | Self::Workspace | Self::Empty => Ok(()),
		}
	}

	fn audio_player(&self) -> Option<&crate::AudioPlayer> {
		match self {
			Self::Video { player } => player.as_ref().as_ref().and_then(|player| player.audio()),
			Self::Audio { player, .. } => player.as_ref().as_ref(),
			_ => None,
		}
	}

	fn pause_playback(&mut self) -> Result<()> {
		match self {
			Self::Video { player } => player
				.as_mut()
				.as_mut()
				.map_or(Ok(()), |player| player.pause()),
			Self::Audio { player, .. } => {
				if let Some(player) = player.as_ref() {
					player.pause();
				}
				Ok(())
			}
			_ => Ok(()),
		}
	}

	pub(crate) fn position_us(&self) -> u64 {
		match self {
			Self::Video { player } => player
				.as_ref()
				.as_ref()
				.and_then(|player| player.position_us().ok())
				.unwrap_or(0),
			Self::Audio { player, .. } => player.as_ref().as_ref().map_or(0, |p| p.position_us()),
			_ => 0,
		}
	}

	pub(crate) fn duration_us(&self) -> u64 {
		match self {
			Self::Video { player } => player.as_ref().as_ref().map_or(0, |p| p.duration_us()),
			Self::Audio { player, .. } => player.as_ref().as_ref().map_or(0, |p| p.duration_us()),
			_ => 0,
		}
	}

	#[allow(dead_code)]
	pub(crate) fn is_playing(&self) -> bool {
		match self {
			Self::Video { player } => player.as_ref().as_ref().is_some_and(|p| p.is_playing()),
			Self::Audio { player, .. } => player.as_ref().as_ref().is_some_and(|p| p.is_playing()),
			_ => false,
		}
	}

	#[allow(dead_code)]
	pub(crate) fn toggle_play(&mut self) -> Result<()> {
		match self {
			Self::Video { player } => {
				if let Some(p) = player.as_mut().as_mut() {
					if p.is_playing() { p.pause() } else { p.play() }
				} else {
					Ok(())
				}
			}
			Self::Audio { player, .. } => {
				if let Some(p) = player.as_mut().as_mut() {
					if p.is_playing() {
						p.pause();
						Ok(())
					} else {
						p.play()
					}
				} else {
					Ok(())
				}
			}
			_ => Ok(()),
		}
	}

	/// Donor temporal step: one video frame or five seconds of audio, paused.
	pub(crate) fn step_temporal(&mut self, steps: i32) -> Result<()> {
		match self {
			Self::Video { player } => {
				if let Some(player) = player.as_mut() {
					player.step_frames(steps)?;
				}
			}
			Self::Audio { player, .. } => {
				if let Some(player) = player.as_mut() {
					player.pause();
					let target = (i128::from(player.position_us()) + i128::from(steps) * 5_000_000)
						.clamp(0, i128::from(player.duration_us())) as u64;
					player.seek(target)?;
				}
			}
			_ => {}
		}
		Ok(())
	}

	pub(crate) fn seek_fraction(&mut self, fraction: f32) -> Result<()> {
		let fraction = fraction.clamp(0.0, 1.0);
		let dur = self.duration_us();
		if dur == 0 {
			return Ok(());
		}
		let target = (dur as f64 * fraction as f64) as u64;
		match self {
			Self::Video { player } => {
				player
					.as_mut()
					.as_mut()
					.map_or(Ok(()), |p| match p.seek_us(target) {
						Err(error) if p.current_frame().is_ok() => {
							crate::log_warn!(crate::LogComponent::VIDEO, "Viewer seek failed: {error}");
							Ok(())
						}
						result => result,
					})
			}
			Self::Audio { player, .. } => {
				if let Some(p) = player.as_mut().as_mut() {
					p.seek(target)
				} else {
					Ok(())
				}
			}
			_ => Ok(()),
		}
	}
}
