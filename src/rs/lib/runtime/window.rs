//! SDL3 platform window used by [`super::Presenter`].

use std::sync::atomic::{AtomicI32, Ordering};

use crate::{Error, Result};

pub(crate) mod decoration;

/// SDL3-owned Vulkan-capable window and input/event source.
pub struct SdlWindow {
	_sdl: sdl3::Sdl,
	_video: sdl3::VideoSubsystem,
	pub(crate) window: sdl3::video::Window,
	pub(crate) client_frame: bool,
	/// Logical-pixel right edge of the left-side title-bar controls (logo + menus)
	/// consulted by SDL's hit-test callback so menu clicks are never stolen as
	/// window drags. Kept behind a `Box` for a stable address; cleared in `Drop`.
	menu_end_x: Box<AtomicI32>,
	/// Lazily-created system cursors retained for reuse (`SDL_SetCursor`
	/// does not retain the cursor; dropping it restores the arrow).
	cursors: std::cell::RefCell<std::collections::HashMap<u32, sdl3::mouse::Cursor>>,
	/// System cursor currently applied — avoids a `SDL_SetCursor` call per frame.
	active_cursor: std::cell::Cell<sdl3::mouse::SystemCursor>,
}

impl Drop for SdlWindow {
	fn drop(&mut self) {
		if self.client_frame {
			// SAFETY: detach the hit-test callback before `menu_end_x` is freed.
			unsafe {
				let _ =
					sdl3::sys::video::SDL_SetWindowHitTest(self.window.raw(), None, std::ptr::null_mut());
			}
		}
	}
}

impl SdlWindow {
	/// Create a resizable Vulkan-capable SDL3 window.
	pub fn new(title: &str, width: u32, height: u32) -> Result<Self> {
		Self::create(title, width, height, false, false)
	}

	/// Create a hidden Vulkan-capable window for presentation setup.
	pub fn new_hidden(title: &str, width: u32, height: u32) -> Result<Self> {
		Self::create(title, width, height, false, true)
	}

	#[cfg(feature = "viewer")]
	pub(crate) fn content_scale(&self) -> f32 {
		let scale = self.window.display_scale();
		if scale.is_finite() && scale > 0.0 {
			scale
		} else {
			let (sx, sy) = crate::input::sdl_events::window_pixel_scale(&self.window);
			(sx + sy) * 0.5
		}
	}

	pub(crate) fn with_client_frame(
		title: &str,
		width: u32,
		height: u32,
		requested: bool,
	) -> Result<Self> {
		Self::create(title, width, height, requested, false)
	}

	/// Create a secondary Vulkan-capable SDL3 window sharing this window's SDL
	/// session (used for undocked editor panel windows).
	#[cfg(feature = "viewer")]
	pub(crate) fn create_secondary(
		&self,
		title: &str,
		width: u32,
		height: u32,
		requested_client_frame: bool,
	) -> Result<Self> {
		Self::create_on(
			self._sdl.clone(),
			self._video.clone(),
			title,
			width,
			height,
			requested_client_frame,
			false,
		)
	}

	/// SDL numeric window identifier for multi-window event routing.
	#[cfg(feature = "viewer")]
	pub(crate) fn window_id(&self) -> u32 {
		self.window.id()
	}

	/// Update the logical-pixel right edge of interactive title-bar menus so
	/// SDL's hit-test callback treats menu items as clickable (`Normal`) while
	/// keeping empty title-bar space `Draggable`.
	#[cfg(feature = "viewer")]
	pub(crate) fn set_menu_end_x(&self, logical_x: i32) {
		self.menu_end_x.store(logical_x.max(0), Ordering::Relaxed);
	}

	/// Raise and focus this window when the user re-opens an already visible
	/// detached window (e.g. `Help -> About`).
	#[cfg(feature = "viewer")]
	pub(crate) fn raise(&self) {
		// SAFETY: live owned SDL window on the event thread.
		unsafe {
			let _ = sdl3::sys::video::SDL_RaiseWindow(self.window.raw());
		}
	}

	fn create(title: &str, width: u32, height: u32, requested: bool, hidden: bool) -> Result<Self> {
		if width == 0 || height == 0 {
			return Err(Error::invalid_argument(
				"runtime::SdlWindow requires non-zero extent",
			));
		}
		let sdl =
			sdl3::init().map_err(|source| Error::backend_failure("SDL3", "initialization", source))?;
		#[cfg(target_os = "linux")]
		ignore_empty_sdl_locales();
		let video = sdl
			.video()
			.map_err(|source| Error::backend_failure("SDL3", "video initialization", source))?;
		Self::create_on(sdl, video, title, width, height, requested, hidden)
	}

	fn create_on(
		sdl: sdl3::Sdl,
		video: sdl3::VideoSubsystem,
		title: &str,
		width: u32,
		height: u32,
		requested: bool,
		hidden: bool,
	) -> Result<Self> {
		if width == 0 || height == 0 {
			return Err(Error::invalid_argument(
				"runtime::SdlWindow requires non-zero extent",
			));
		}
		let create = |borderless: bool, transparent: bool| {
			let mut builder = video.window(
				title,
				if requested { width.max(320) } else { width },
				if requested { height.max(240) } else { height },
			);
			builder.vulkan().resizable().high_pixel_density();
			if hidden {
				builder.hidden();
			}
			if borderless {
				builder.borderless();
			}
			if transparent {
				let flags = builder.flags() | sdl3::video::WindowFlags::TRANSPARENT;
				builder.set_flags(flags);
			}
			builder
				.build()
				.map_err(|source| Error::backend_failure("SDL3", "Vulkan-window creation", source))
		};
		let mut window = if requested {
			create(true, true).or_else(|_| create(true, false))?
		} else {
			create(false, false)?
		};
		let menu_end_x = Box::new(AtomicI32::new(0));
		let mut client_frame = false;
		if requested {
			let userdata: *const AtomicI32 = &*menu_end_x;
			// SAFETY: SDL invokes this callback only while this exact owned window
			// lives. `menu_end_x` is heap-allocated with a stable address and
			// `Drop` detaches the callback before freeing it.
			client_frame = unsafe {
				sdl3::sys::video::SDL_SetWindowHitTest(
					window.raw(),
					Some(client_frame_hit_test),
					userdata.cast_mut().cast(),
				)
			};
			if client_frame {
				window
					.set_minimum_size(320, 240)
					.map_err(|source| Error::backend_failure("SDL3", "viewer minimum extent", source))?;
			} else {
				window = create(false, false)?;
			}
		}
		Ok(Self {
			_sdl: sdl,
			_video: video,
			window,
			client_frame,
			menu_end_x,
			cursors: std::cell::RefCell::new(std::collections::HashMap::new()),
			active_cursor: std::cell::Cell::new(sdl3::mouse::SystemCursor::Arrow),
		})
	}

	/// Native requests mutate SDL's window, not the retained Rust owner. The
	/// shared surface borrow still prevents destruction while a Presenter exists.
	pub(crate) fn minimize(&self) -> Result<()> {
		// SAFETY: live owned SDL window on the event thread.
		if unsafe { sdl3::sys::video::SDL_MinimizeWindow(self.window.raw()) } {
			Ok(())
		} else {
			Err(Error::backend_failure(
				"SDL3",
				"window minimize",
				sdl3::get_error(),
			))
		}
	}

	pub(crate) fn toggle_maximized(&self) -> Result<()> {
		// SAFETY: live owned SDL window on the event thread; no Rust field is mutated.
		let success = unsafe {
			if self.window.is_maximized() {
				sdl3::sys::video::SDL_RestoreWindow(self.window.raw())
			} else {
				sdl3::sys::video::SDL_MaximizeWindow(self.window.raw())
			}
		};
		if success {
			Ok(())
		} else {
			Err(Error::backend_failure(
				"SDL3",
				"window maximize/restore",
				sdl3::get_error(),
			))
		}
	}

	pub(crate) fn toggle_fullscreen(&self) -> Result<()> {
		let fullscreen = self.window.fullscreen_state() != sdl3::video::FullscreenType::Off;
		// SAFETY: live owned SDL window on the event thread; compositor owns the transition.
		if unsafe { sdl3::sys::video::SDL_SetWindowFullscreen(self.window.raw(), !fullscreen) } {
			Ok(())
		} else {
			Err(Error::backend_failure(
				"SDL3",
				"window fullscreen",
				sdl3::get_error(),
			))
		}
	}

	/// Return the Vulkan instance extensions SDL requires for this window.
	pub fn required_instance_extensions(&self) -> Result<Vec<String>> {
		self
			.window
			.vulkan_instance_extensions()
			.map_err(|source| Error::backend_failure("SDL3", "Vulkan instance-extension query", source))
	}

	/// Return the drawable pixel extent used by Vulkan presentation.
	///
	/// This deliberately differs from SDL's logical window size on high-density
	/// displays. A zero extent means the window is minimized and must not cause
	/// swapchain allocation or acquisition.
	pub fn drawable_extent(&self) -> [u32; 2] {
		let (width, height) = self.window.size_in_pixels();
		[width, height]
	}

	/// Obtain SDL's process-wide event pump for Presenter/UI input.
	pub fn event_pump(&self) -> Result<sdl3::EventPump> {
		self
			._sdl
			.event_pump()
			.map_err(|source| Error::backend_failure("SDL3", "event-pump creation", source))
	}

	/// Enable or disable platform text input (`SDL_StartTextInput` /
	/// `SDL_StopTextInput`).  Keep it enabled only while a text widget holds
	/// focus so the OS does not steal key events or show stray IME UI.
	pub fn set_text_input_active(&self, active: bool) {
		let util = self._video.text_input();
		if active {
			util.start(&self.window);
		} else {
			util.stop(&self.window);
		}
	}

	/// Anchor the OS IME candidate window at a physical-pixel rect.
	///
	/// `cursor_offset` is the caret's pixel offset from the rect's left edge.
	/// SDL expects window-logical coordinates, so the rect is divided by the
	/// window's pixel scale before the call.
	pub fn set_text_input_area(&self, x: i32, y: i32, w: u32, h: u32, cursor_offset: i32) {
		let (sx, sy) = crate::input::sdl_events::window_pixel_scale(&self.window);
		let logical = sdl3::rect::Rect::new(
			(x as f32 / sx) as i32,
			(y as f32 / sy) as i32,
			(w as f32 / sx) as u32,
			(h as f32 / sy) as u32,
		);
		self
			._video
			.text_input()
			.set_rect(&self.window, logical, (cursor_offset as f32 / sx) as i32);
	}

	/// Reflect the UI frame's widget cursor request on the OS pointer.
	///
	/// Widgets record a [`UiCursor`] while hovered or dragging; the viewer
	/// applies it after `end_frame`. System cursors are created lazily and
	/// retained — `SDL_SetCursor` does not keep the cursor alive.
	pub(crate) fn set_ui_cursor(&self, cursor: crate::ui::UiCursor) -> Result<()> {
		use crate::ui::UiCursor;
		let system = match cursor {
			UiCursor::Default => sdl3::mouse::SystemCursor::Arrow,
			UiCursor::ResizeHorizontal => sdl3::mouse::SystemCursor::SizeWE,
			UiCursor::ResizeVertical => sdl3::mouse::SystemCursor::SizeNS,
		};
		if self.active_cursor.get() == system {
			return Ok(());
		}
		let mut cursors = self.cursors.borrow_mut();
		let created = match cursors.entry(system as u32) {
			std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
			std::collections::hash_map::Entry::Vacant(entry) => {
				let cursor = sdl3::mouse::Cursor::from_system(system)
					.map_err(|source| Error::backend_failure("SDL3", "system cursor create", source))?;
				entry.insert(cursor)
			}
		};
		created.set();
		self.active_cursor.set(system);
		Ok(())
	}

	/// Ids of standard-layout gamepads already connected — open each with
	/// [`SdlWindow::open_gamepad`] since already-present pads don't re-emit
	/// `GamepadAdded`.
	pub fn connected_gamepads(&self) -> Vec<u32> {
		self
			._sdl
			.gamepad()
			.and_then(|subsystem| subsystem.gamepads())
			.map(|ids| ids.iter().map(|id| id.raw()).collect())
			.unwrap_or_default()
	}

	/// Open a connected standard-layout gamepad.
	///
	/// Call with the instance id from a `GamepadAdded` event and keep the
	/// returned handle alive for as long as the pad stays connected — dropping
	/// it closes the device. Button/axis state arrives through the event pump
	/// as `Gamepad*` events.
	pub fn open_gamepad(&self, id: u32) -> Result<sdl3::gamepad::Gamepad> {
		let subsystem = self
			._sdl
			.gamepad()
			.map_err(|source| Error::backend_failure("SDL3", "gamepad subsystem", source))?;
		subsystem
			.open(sdl3::joystick::JoystickId::new(id))
			.map_err(|source| Error::backend_failure("SDL3", "gamepad open", source))
	}
}

// SDL supplies the current native dimensions/flags during interactive resizing,
// so no copied geometry, RefCell borrow, or captured pointer needs refreshing.
unsafe extern "C" fn client_frame_hit_test(
	window: *mut sdl3::sys::video::SDL_Window,
	point: *const sdl3::sys::rect::SDL_Point,
	userdata: *mut std::ffi::c_void,
) -> sdl3::sys::video::SDL_HitTestResult {
	use sdl3::sys::video::*;
	if window.is_null() || point.is_null() {
		return SDL_HITTEST_NORMAL;
	}
	let menu_end_x = if userdata.is_null() {
		0
	} else {
		// SAFETY: `userdata` points to the owning `SdlWindow`'s boxed `AtomicI32`
		// which remains alive until `Drop` detaches this callback.
		unsafe { (*(userdata as *const AtomicI32)).load(Ordering::Relaxed) }
	};
	let mut width = 0;
	let mut height = 0;
	// SAFETY: SDL owns the callback invocation and supplies live window/point pointers.
	unsafe {
		if !SDL_GetWindowSize(window, &mut width, &mut height) {
			return SDL_HITTEST_NORMAL;
		}
		let flags = SDL_GetWindowFlags(window);
		let scale = SDL_GetWindowDisplayScale(window) / SDL_GetWindowPixelDensity(window);
		let scale = if scale.is_finite() && scale > 0.0 {
			scale
		} else {
			1.0
		};
		let base = |coordinate: i32| coordinate as f32 / scale;
		decoration::hit_test_with_menu(
			base((*point).x).floor() as i32,
			base((*point).y).floor() as i32,
			base(width).ceil() as i32,
			base(height).ceil() as i32,
			flags.0 & SDL_WINDOW_RESIZABLE.0 != 0,
			flags.0 & SDL_WINDOW_MAXIMIZED.0 != 0,
			menu_end_x,
		)
		.to_ll()
	}
}

#[cfg(target_os = "linux")]
fn ignore_empty_sdl_locales() {
	use sdl3::sys::stdinc::{
		SDL_GetEnvironment, SDL_GetEnvironmentVariable, SDL_UnsetEnvironmentVariable,
	};

	// SDL Wayland skips absent locale variables but passes empty ones to XKB.
	// SAFETY: SDL owns the environment and these calls are thread-safe. Each
	// getter result is dereferenced only when non-null, before any mutation.
	unsafe {
		let env = SDL_GetEnvironment();
		if env.is_null() {
			return;
		}
		for name in [c"LC_ALL", c"LC_CTYPE", c"LANG"] {
			let value = SDL_GetEnvironmentVariable(env, name.as_ptr());
			if !value.is_null() && *value == 0 {
				SDL_UnsetEnvironmentVariable(env, name.as_ptr());
			}
		}
	}
}
