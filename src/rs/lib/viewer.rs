//! `oa::Viewer` — windowed and headless media inspection application.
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
mod decoration;
mod environment;
mod image_mode;
mod live_mode;
mod model_mode;
mod overlay;
mod timeline;
mod training_source;
mod video_mode;
mod workspace;

#[cfg(test)]
#[path = "../../../test/rs/render/viewer_canvas_unit.rs"]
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

use std::time::Instant;

use crate::input::{
	InputEventKind, Key, Navigation,
	sdl_events::{convert_sdl_event, window_pixel_scale},
};
use crate::runtime::{Presenter, SdlWindow};
use crate::ui::{Ui, types::PixelRect};
use crate::{Error, Result, Runtime, Texture, render::Renderer};

// ── Viewer ────────────────────────────────────────────────────────────────────

/// Windowed / headless media inspection session. Donor: `oa::Viewer`.
pub struct Viewer<'src> {
	config: ViewerConfig,
	live_source: Option<&'src mut dyn ViewerLiveSource>,
}

impl<'src> Viewer<'src> {
	pub fn new(config: ViewerConfig) -> Self {
		Self {
			config,
			live_source: None,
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

	/// Open `path` in a new window, creating a presentation-capable runtime.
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
		model_mode::screenshot(&runtime, path.as_ref(), output.as_ref(), width, height)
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

	fn run_owned(mut self) -> Result<()> {
		// Create the SDL3 window first — its extensions are required before
		// the Vulkan instance is created inside Runtime::builder().build().
		let window = SdlWindow::with_client_frame(
			&self.config.title,
			self.config.width,
			self.config.height,
			true,
		)?;
		let extensions = window.required_instance_extensions()?;
		let runtime = Runtime::builder()
			.requirements(crate::RuntimeRequirements::default().presentation())
			.instance_extensions(extensions)
			.build()?;
		self.application_loop(&runtime, window, None)
	}

	/// Run on a borrowed runtime (creates its own window).
	fn run_borrowed(mut self, runtime: &Runtime) -> Result<()> {
		let window = SdlWindow::with_client_frame(
			&self.config.title,
			self.config.width,
			self.config.height,
			true,
		)?;
		self.application_loop(runtime, window, None)
	}

	/// Run displaying a borrowed GPU texture.
	fn run_with_texture(mut self, runtime: &Runtime, texture: &Texture) -> Result<()> {
		let window = SdlWindow::with_client_frame(
			&self.config.title,
			self.config.width,
			self.config.height,
			texture.render_target_image().is_none(),
		)?;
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
		let initial_scale = window_pixel_scale(&window.window);
		let mut media = MediaState::open(
			runtime,
			&self.config,
			borrowed_texture,
			model_mode::content_rect(w, h, (initial_scale.0 + initial_scale.1) * 0.5),
		)?;
		if self.config.show_help {
			let help = if matches!(media, MediaState::Model(_)) {
				"Viewer: left-drag orbit, middle-drag or Shift+left-drag pan, wheel or horizontal right-drag dolly, 0 frame all, F frame selection, Shift+0 reset, H visibility, B canvas, G grid, 4 wireframe, 5 shaded, 6 textured, 7 rendered (again toggles post FX, also P), camera presets in the window menu, Ctrl+O open, F11 fullscreen, Q/Esc close"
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
			let mut timeline_state = timeline::TransportState::default();
			let (mut open_files, open_rx) = OpenFileRequest::new();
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
			let (mut sx, mut sy) = initial_scale;
			let mut minimized = false;

			while running {
				let now = Instant::now();
				let delta_ms = now.duration_since(last_instant).as_secs_f32() * 1000.0;
				last_instant = now;
				controls_idle_ms += delta_ms;

				// Handle SDL events.
				for sdl_ev in event_pump.poll_iter() {
					match &sdl_ev {
						sdl3::event::Event::Quit { .. } => {
							running = false;
						}
						sdl3::event::Event::Window {
							win_event: sdl3::event::WindowEvent::Minimized,
							..
						} => minimized = true,
						sdl3::event::Event::Window {
							win_event: sdl3::event::WindowEvent::Restored | sdl3::event::WindowEvent::Shown,
							..
						} => {
							minimized = false;
							(sx, sy) = window_pixel_scale(&window.window);
						}
						sdl3::event::Event::DropFile {
							filename,
							window_id,
							..
						} if *window_id == window.window.id() && self.live_source.is_none() => {
							let [cw, ch] = ui.compose_extent().unwrap_or([w, h]);
							let viewport = model_mode::content_rect(cw, ch, (sx + sy) * 0.5);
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
						let editing_model_path = matches!(media, MediaState::Model(_)) && ui.wants_text_input();
						if editing_model_path
							&& ui_ev.kind == InputEventKind::KeyDown
							&& ui_ev.ctrl()
							&& ui_ev.key == Key::V
							&& let MediaState::Model(model) = &mut media
							&& let Ok(path) = window.window.subsystem().clipboard().clipboard_text()
						{
							model.paste_environment_path(&path);
							continue;
						}
						// Quit shortcut.
						if ui_ev.kind == InputEventKind::KeyDown
							&& !editing_model_path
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
								open_files.request(&window)?;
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

						// Chrome owns gesture starts, not motion/releases from an
						// existing canvas drag crossing into the controls.
						let pointer_event = matches!(
							ui_ev.kind,
							InputEventKind::MouseDown | InputEventKind::MouseScroll
						);
						let chrome_pointer = pointer_event
							&& (ui_ev.mouse_y < 43.0 * sy
								|| (self.config.show_timeline && media.has_timeline() && {
									let [cw, ch] = ui.compose_extent().unwrap_or([w, h]);
									let scale = (sx + sy) * 0.5;
									timeline::owns_pointer(PixelRect::new(0, 0, cw, ch), scale, ui_ev.mouse_y)
								}) || ui.is_popup_open("viewer-window-menu"));
						let source_controls = pointer_event
							&& self.live_source.as_deref().is_some_and(|source| {
								let [cw, ch] = ui.compose_extent().unwrap_or([w, h]);
								source
									.canvas_controls_rect(cw, ch, (sx + sy) * 0.5)
									.is_some_and(|rect| rect.contains(ui_ev.mouse_x, ui_ev.mouse_y))
							});
						if let MediaState::Model(model) = &mut media {
							if ui_ev.kind != InputEventKind::KeyDown || !editing_model_path {
								model.handle_event(&ui_ev, !chrome_pointer && !source_controls)?;
							}
						} else {
							let nav_consumed = !chrome_pointer && !source_controls && nav.handle_event(&ui_ev);
							if !nav_consumed {
								media.handle_event(&ui_ev, &self.config)?;
							}
						}

						// Route to UI widgets.
						ui.route_event(&ui_ev);
					}
				}

				// Apply the file-dialog result from the previous frame.
				while let Ok(result) = open_rx.try_recv() {
					open_files.active = false;
					match result {
						Ok(paths) => {
							if let Some(path) = paths.into_iter().next() {
								let [cw, ch] = ui.compose_extent().unwrap_or([w, h]);
								let viewport = model_mode::content_rect(cw, ch, (sx + sy) * 0.5);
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
				ui.set_content_scale((sx + sy) * 0.5)?;
				ui.set_motion_speed(self.config.motion_speed)?;
				ui.begin_frame(delta_ms);
				let chrome_visible = !media.has_timeline()
					|| !self.config.auto_hide_controls
					|| !media.is_playing()
					|| (pointer_inside && controls_idle_ms < self.config.controls_hide_delay_ms as f32)
					|| ui.is_popup_open("viewer-window-menu");
				render_frame(
					&mut ui,
					&mut media,
					&mut nav,
					&self.config,
					compose_w,
					compose_h,
					(sx + sy) * 0.5,
					chrome_visible,
					&mut timeline_state,
				)?;
				if matches!(media, MediaState::Live { .. } | MediaState::Workspace)
					&& let Some(source) = self.live_source.as_deref_mut()
				{
					source.render(&mut ui, compose_w, compose_h)?;
				}
				if chrome_visible {
					running &= decoration::render(
						&mut ui,
						&window,
						&mut media,
						&mut nav,
						&mut self.config,
						[compose_w, compose_h],
						[sx, sy],
						&mut open_files,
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
						(1.0 * (sx + sy) * 0.5).round().max(1.0) as u32,
						PixelRect::new(0, 0, compose_w, compose_h),
						crate::runtime::window_decoration::CORNER_RADIUS * (sx + sy) * 0.5,
					);
					ui.mask_rounded_rect(
						PixelRect::new(0, 0, compose_w, compose_h),
						crate::runtime::window_decoration::CORNER_RADIUS * (sx + sy) * 0.5,
						crate::Color::new(0.0, 0.0, 0.0, 0.0),
					)?;
				}
				ui.end_frame();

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
			}
			Ok(())
		})();

		// Close every initialized session even when rendering or event handling
		// fails. Preserve the first error while still attempting later cleanup.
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
		let mut new_media = match MediaState::open(runtime, &config, None, model_viewport) {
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
		if let (MediaState::Model(previous), MediaState::Model(next)) = (&*media, &mut new_media) {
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
}

fn preserve_first(result: &mut Result<()>, next: Result<()>) {
	if result.is_ok() {
		*result = next;
	}
}

// ── Open-file dialog ──────────────────────────────────────────────────────────

type OpenFileResult = std::result::Result<Vec<std::path::PathBuf>, sdl3::dialog::DialogError>;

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

	/// Show the OS open-file dialog unless one is already pending.
	pub(super) fn request(&mut self, window: &SdlWindow) -> Result<()> {
		if self.active {
			return Ok(());
		}
		const FILTERS: &[sdl3::dialog::DialogFileFilter<'_>] = &[
			sdl3::dialog::DialogFileFilter {
				name: "Media",
				pattern: "glb;gltf;png;jpg;jpeg;bmp;tga;gif;webp;mp4;mkv;webm;avi;mov;mpg;mpeg;mp3;wav;flac;ogg;opus;m4a",
			},
			sdl3::dialog::DialogFileFilter {
				name: "All files",
				pattern: "*",
			},
		];
		let tx = self.tx.clone();
		sdl3::dialog::show_open_file_dialog(
			FILTERS,
			None::<&std::path::Path>,
			false,
			&window.window,
			Box::new(move |result, _filter| {
				let _ = tx.send(result);
			}),
		)
		.map_err(|e| {
			Error::backend_failure(
				"SDL3",
				"open file dialog",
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
	config: &ViewerConfig,
	w: u32,
	h: u32,
	content_scale: f32,
	chrome_visible: bool,
	timeline_state: &mut timeline::TransportState,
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
			model.render(
				ui,
				model_mode::content_rect(w, h, content_scale),
				content_scale,
				config,
			)?;
		}
		MediaState::Video { player } => {
			video_mode::render(ui, player.as_mut().as_mut(), nav)?;
		}
		MediaState::Audio { player, analysis } => {
			let p: Option<&mut crate::AudioPlayer> = player.as_mut().as_mut();
			let a: Option<&audio_view::AudioAnalysis> = analysis.as_ref();
			audio_mode::render(ui, p, a, full_rect, config)?;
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
		overlay::draw_hud(ui, full_rect, nav, media.mode_name(), hud_inset, config)?;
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
	Model(Box<model_mode::ModelMode<'runtime>>),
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
	) -> Result<Self> {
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
			ViewerMode::Auto if model_mode::is_glb(std::path::Path::new(&config.path)) => {
				Ok(Self::Model(Box::new(model_mode::ModelMode::open(
					runtime,
					std::path::Path::new(&config.path),
					model_viewport,
					crate::input::CameraNavigationConfig::preset(config.camera_preset),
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
