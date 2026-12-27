//! Shared model viewport rendering and camera navigation.
pub use super::skeleton_overlay::{
	SkeletonOverlayOptions as SkeletonDisplayOptions, draw_skeletons as draw_skeleton_overlay,
	pick_skeleton_joint,
};
use super::{
	ViewerConfig, overlay,
	skeleton_overlay::{SkeletonOverlayOptions, build_skeleton_overlay_payload, draw_skeletons},
};
pub use crate::render::renderer::{ShadowMapResolution, StudioLighting};
use crate::{
	Color, Error, Result, Runtime, Texture, Transform,
	anim::PlaybackState,
	core::AnimWrapMode,
	imgui::{Context as ImguiContext, Display as ImguiDisplay, Style as ImguiStyle},
	input::{
		CameraGesture, CameraNavigationConfig, CameraPreset, InputEvent, InputEventKind,
		InputModifiers, Key,
	},
	render::{
		Aabb, Camera, CameraProjection, EnvironmentLight, EnvironmentLightType, RenderFrame, Renderer,
		RendererConfig, Scene, SceneCamera, SceneDisplayMode, SceneGridConfig, SceneLight, SceneModel,
		ScenePostConfig, SceneProjection, load_glb, load_gltf, load_usd, load_usd_preview,
		renderer::SceneSelectionHighlight,
	},
	ui::{PixelRect, Ui, UiStyle, imgui::BakedFont},
	vlm::{Mat4, Quat, Vec3},
};
use std::{
	cell::{RefCell, RefMut},
	collections::HashMap,
	path::{Path, PathBuf},
	time::Instant,
};

impl StudioLighting {
	/// Load an equirectangular EXR as the `Image` dome, or clear it.
	///
	/// # Errors
	/// Returns a decode, upload, or capability error. Failed loads keep the current environment.
	pub fn set_environment_file(&mut self, runtime: &Runtime, path: Option<&Path>) -> Result<()> {
		match path {
			Some(path) => {
				let (image, mean, cpu_dome) = super::environment::load(&runtime.handle(), path)?;
				self.image_dome = Some((image, mean, cpu_dome));
				self.set_environment_kind(EnvironmentLightType::Image);
			}
			None => {
				self.image_dome = None;
				self.baked_dome = None;
				if self.env.kind == EnvironmentLightType::Image {
					self.set_environment_kind(EnvironmentLightType::Studio);
				}
			}
		}
		Ok(())
	}

	pub fn has_environment(&self) -> bool {
		self.environment_image().is_some()
	}

	/// Whether an EXR is loaded, regardless of the active source.
	pub fn has_environment_file(&self) -> bool {
		self.image_dome.is_some()
	}

	/// Refresh the procedural dome when its bake inputs change.
	/// `Image` domes load via [`Self::set_environment_file`]. `Physical` and
	/// `Studio` kinds are baked synchronously on the GPU. Intensity,
	/// rotation, blur, and the studio rig/lobe controls are sampling
	/// parameters and never trigger a bake.
	///
	/// # Errors
	/// Returns a capability, pipeline, or submission error from the bake.
	pub fn sync_environment(&mut self, runtime: &Runtime) -> Result<()> {
		let source = match self.env.kind {
			EnvironmentLightType::Image => return Ok(()),
			EnvironmentLightType::Physical => EnvironmentLight {
				kind: EnvironmentLightType::Physical,
				physical: self.env.physical,
				..EnvironmentLight::default()
			},
			EnvironmentLightType::Studio => EnvironmentLight {
				studio: crate::StudioSkyLight {
					sky_color: self.env.studio.sky_color,
					ground_color: self.env.studio.ground_color,
					..crate::StudioSkyLight::default()
				},
				..EnvironmentLight::default()
			},
		};
		if !self
			.baked_dome
			.as_ref()
			.is_some_and(|(baked, _)| *baked == source)
		{
			let image = runtime.handle().bake_environment_dome(&source)?;
			self.baked_dome = Some((source, image));
		}
		Ok(())
	}
}

#[cfg(test)]
#[path = "../../../../test/rs/lib/render/viewport_mode_unit.rs"]
mod tests;
pub const VIEWPORT_TONE_MAPPING_STRENGTH: f32 = 0.75;
pub const VIEWPORT_BLOOM_STRENGTH: f32 = 0.18;
pub const VIEWPORT_INDIRECT_STRENGTH: f32 = 0.65;
pub const VIEWPORT_WORLD_GI_STRENGTH: f32 = 1.0;
pub const VIEWPORT_SSR_STRENGTH: f32 = 1.0;
pub const DEFAULT_JOINT_RADIUS: f32 = 1.0;
/// Fixed-exposure bounds in EV stops — `ScenePostConfig::exposure` is a stop
/// value, and the resolve applies `2^-EV`. Daylight scenes meter around
/// EV 11–15 (UE's EV100 convention).
pub const EXPOSURE_EV_MIN: f32 = -10.0;
pub const EXPOSURE_EV_MAX: f32 = 30.0;
pub const SCREEN_PERCENTAGE_MIN: u32 = 25;
pub const SCREEN_PERCENTAGE_MAX: u32 = 100;
pub const SCREEN_PERCENTAGE_PRESETS: [u32; 4] = [100, 75, 50, 25];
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

pub const DISPLAY_MODES: [(Key, SceneDisplayMode, &str, &str); 4] = [
	(
		Key::Num4,
		SceneDisplayMode::Wireframe,
		"Wireframe",
		"Wireframe (4)",
	),
	(Key::Num5, SceneDisplayMode::Shaded, "Shaded", "Shaded (5)"),
	(
		Key::Num6,
		SceneDisplayMode::Textured,
		"Textured",
		"Textured (6)",
	),
	(
		Key::Num7,
		SceneDisplayMode::Rendered,
		"Rendered",
		"Rendered (7)",
	),
];

/// Camera requests sent by a viewport overlay to the presentation host.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ViewportCameraAction {
	Snap([i8; 3]),
	Home,
	Roll(f32),
	ToggleProjection,
	DragOrbit { dx: f32, dy: f32 },
	DragCompass(f32),
}

/// Actions emitted by a workspace-supplied title-bar menu.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceMenuActions {
	pub new_scene: bool,
	pub open_file: bool,
	pub import_file: bool,
	pub save_scene: bool,
	pub save_scene_as: bool,
	pub export_all: bool,
	pub export_selection: bool,
	pub exit: bool,
}

/// Request from a workspace to pop a panel or tool dialog out into a separate OS window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetachedPanelRequest {
	pub id: String,
	pub title: String,
	pub width: u32,
	pub height: u32,
	/// Whether the detached window offers a `Dock` button to snap back into the workspace.
	pub dockable: bool,
}

/// App-owned model workspace. The presentation host calls this to route its
/// events and render an application-supplied layout with the current model.
pub trait ModelWorkspace {
	fn view(&self) -> RefMut<'_, ModelView>;
	fn highlights(&self) -> ViewportHighlights;
	fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()>;
	fn handle_event(&mut self, event: &InputEvent, permit_start: bool) -> Result<bool>;
	/// Offer input before shared window shortcuts. Return true to consume it.
	fn route_input(
		&mut self,
		event: &InputEvent,
		text_active: bool,
		clipboard: &mut dyn FnMut() -> Option<String>,
	) -> bool;
	fn take_clipboard_write(&mut self) -> Option<String>;
	fn take_clipboard_read(&mut self) -> bool;
	fn provide_clipboard(&mut self, text: String);
	fn cancel_pointer(&mut self);
	/// Reset model-specific application state after receiving a replacement view.
	fn reopened(&mut self);
	#[doc(hidden)]
	fn allows_model_import(&self) -> bool {
		true
	}
	#[doc(hidden)]
	fn authored_save_path(&self) -> Option<PathBuf> {
		None
	}
	#[doc(hidden)]
	fn save_authored_scene(&mut self) -> Result<Option<PathBuf>> {
		Ok(None)
	}
	/// Draw workspace-owned title-bar menus. Returning `None` keeps the Viewer's default menus.
	fn draw_menu(
		&mut self,
		_frame: &mut crate::imgui::Frame<'_>,
		_font: &crate::imgui::Font,
		_font_size: f32,
	) -> Option<WorkspaceMenuActions> {
		None
	}
	/// Drain requests to open panels or tool dialogs in separate OS windows.
	fn take_detach_requests(&mut self) -> Vec<DetachedPanelRequest> {
		Vec::new()
	}
	/// Notify the workspace whether `id` is currently hosted in a detached OS window.
	fn set_panel_detached(&mut self, _id: &str, _detached: bool) {}
	/// Re-dock a detached panel back into the main workspace dock tree.
	fn dock_panel(&mut self, _id: &str) {}
	/// Record that the user closed a detached OS panel window.
	fn close_detached_panel(&mut self, _id: &str) {}
	/// Drain panel ids whose detached OS windows should be closed by the host
	/// (for example when toggled off in the Window menu or on Reset Layout).
	fn take_close_detached_requests(&mut self) -> Vec<String> {
		Vec::new()
	}
	/// Render one detached panel inside its secondary OS window's compositor.
	fn render_detached_panel(&mut self, _id: &str, _ui: &mut Ui<'_>, _rect: PixelRect) -> Result<()> {
		Ok(())
	}
	/// Handle an input event originating from a detached panel's OS window.
	fn handle_detached_event(
		&mut self,
		_id: &str,
		_event: &InputEvent,
		_permit_start: bool,
	) -> Result<bool> {
		Ok(false)
	}
	/// Export the live scene (or current selection when `selection_only` is true)
	/// to `path` (`.usdz`, `.usda`, or `.usd`).
	fn export_scene(&mut self, _path: &Path, _selection_only: bool) -> Result<()> {
		Ok(())
	}
}

/// Render filters given as subtree roots in the current model's node order.
#[derive(Default)]
pub struct ViewportHighlights {
	pub selected: Vec<usize>,
	pub primary: Option<usize>,
	pub hovered: Vec<usize>,
	pub isolated: Vec<usize>,
}

/// Uploaded model and the inputs needed to render and present it.
pub struct ModelView {
	pub asset: SceneModel,
	pub orbit: Orbit,
	pub bounds: Aabb,
	frame: Option<RenderFrame>,
	pub display_mode: SceneDisplayMode,
	config: ViewerConfig,
	grid: SceneGridConfig,
	pub post: ScenePostConfig,
	/// The pre-tonemap exposure multiplier applied by the most recent frame
	/// (metered while `post.exposure_auto`, else `2^-post.exposure`). Read
	/// back for the toolbar's live EV readout; `1.0` before the first frame.
	pub resolved_exposure: f32,
	default_msaa_samples: u32,
	last_aa_taa: bool,
	pub supported_msaa: Vec<u32>,
	/// Map sizes that fit a four-cascade atlas on the selected device.
	pub supported_shadow_map_resolutions: Vec<ShadowMapResolution>,
	pub studio: StudioLighting,
	pub viewport_rect: PixelRect,
	pub dirty: bool,
	/// Remaining Halton sub-pixel frames to converge after the last dirty edit
	/// when TAA is enabled, so idle viewports settle to 8× temporal supersampling
	/// before parking.
	taa_converge_remaining: u8,
	preview_asset_changed: bool,
	last_isolated_nodes: Vec<usize>,
	pub screen_percentage: u32,
	pub show_grid: bool,
	pub grid_toggle_pending: bool,
	last_config_grid: bool,
	/// Live animation transport and dual-range timeline state.
	pub playback: PlaybackState,
	/// Whether skeleton joints draw through scene geometry (x-ray). When
	/// off, joints render depth-sorted like normal geometry.
	pub xray_joints: bool,
	/// Whether single-sided opaque surfaces cull backfaces (Maya-style
	/// viewport shading override; defaults to enabled).
	pub backface_culling: bool,
	/// Whether Local Rotation Axes (LRA) are drawn on all skeleton joints.
	pub show_joint_axes: bool,
	last_playback_tick: Instant,
	preview_overlay_ctx: RefCell<ImguiContext>,
	preview_overlay_font: RefCell<Option<BakedFont>>,
}

impl ModelView {
	/// Mark that scene meshes or materials changed in-place (e.g. primitive
	/// creation from the Editor Shelf or Undo/Redo) so the viewport renderer
	/// expands vertex/index/material budgets before the next frame.
	#[doc(hidden)]
	pub fn mark_asset_geometry_changed(&mut self) {
		self.preview_asset_changed = true;
		self.dirty = true;
	}

	/// Replace the evaluated preview without changing the current camera.
	#[doc(hidden)]
	pub fn replace_preview_asset(&mut self, asset: SceneModel) {
		let mut bounds = None;
		for row in scene_node_info(asset.scene())
			.iter()
			.filter(|row| row.parent.is_none())
		{
			if let Some(part) = row.bounds {
				expand(&mut bounds, part);
			}
		}
		if let Some(part) = asset.animation().skeleton_bounds() {
			expand(&mut bounds, part);
		}
		if let Some(bounds) = bounds {
			self.bounds = bounds;
		}
		self.asset = asset;
		self.playback = PlaybackState::new();
		let animation = self.asset.animation();
		if !animation.clips.is_empty() {
			let clip = animation.default_clip.min(animation.clips.len() - 1);
			let active = animation.active_scene_clips(clip);
			let clips: Vec<_> = active
				.iter()
				.filter_map(|&index| animation.clips.get(index))
				.collect();
			self.playback.configure_from_clips(clip, &clips);
		}
		self.last_isolated_nodes.clear();
		self.preview_asset_changed = true;
		self.dirty = true;
	}

	/// Mark the preview scene as changed in place (merged or pruned content)
	/// so the next frame rebuilds the renderer with the scene's budgets.
	#[doc(hidden)]
	pub fn mark_preview_asset_changed(&mut self) {
		self.preview_asset_changed = true;
		self.dirty = true;
	}

	/// Latest submitted color image, with premultiplied alpha.
	pub fn image(&self) -> Option<&Texture> {
		self.frame.as_ref().map(RenderFrame::color)
	}

	/// Latest frame and its producer event.
	pub fn frame(&self) -> Option<&RenderFrame> {
		self.frame.as_ref()
	}

	pub fn handle_view_key(&mut self, event: &InputEvent) -> Result<()> {
		if event.kind != InputEventKind::KeyDown {
			return Ok(());
		}
		self.handle_playback_key(event);
		if event.key_repeat {
			return Ok(());
		}
		if !event.alt()
			&& !event.ctrl()
			&& !event.shift()
			&& let Some((_, mode, _, _)) = DISPLAY_MODES.iter().find(|entry| entry.0 == event.key)
		{
			if *mode == SceneDisplayMode::Rendered && self.display_mode == *mode {
				self.post.enabled = !self.post.enabled;
				self.dirty = true;
			} else {
				self.set_display_mode(*mode);
			}
		}
		match event.key {
			Key::Num0 => self.frame_bounds(self.bounds, event.shift())?,
			Key::P if self.display_mode.is_lit() => {
				self.post.enabled = !self.post.enabled;
				self.dirty = true;
			}
			Key::Equals | Key::Minus => {
				self.orbit.dolly(if event.key == Key::Equals {
					-0.15
				} else {
					0.15
				});
				self.dirty = true;
			}
			Key::J
				if !event.ctrl()
					&& !event.alt()
					&& !event.shift()
					&& self.asset.animation().has_skeletons() =>
			{
				self.xray_joints = !self.xray_joints;
				self.dirty = true;
			}
			_ => {}
		}
		Ok(())
	}

	fn handle_playback_key(&mut self, event: &InputEvent) {
		if event.ctrl() || event.alt() || !self.asset.animation().has_clips() {
			return;
		}
		match event.key {
			Key::Comma | Key::Left => self.playback.step_backward(),
			Key::Period | Key::Right => self.playback.step_forward(),
			Key::Home | Key::Up if !event.key_repeat => self.playback.jump_to_start(),
			Key::End | Key::Down if !event.key_repeat => self.playback.jump_to_end(),
			_ => return,
		}
		self.evaluate_current_animation();
	}

	/// Select animation clip `index` (assigning it to its owning skeleton without
	/// disturbing any other skeleton's active animation), configure timeline
	/// ranges over all concurrently active scene clips, and evaluate the scene pose.
	pub fn select_animation_clip(&mut self, index: usize) {
		if let Some(clip) = self.asset.animation().clips.get(index)
			&& let crate::core::AnimationClipData::DenseSkeletal(dense) = &clip.data
		{
			let skel_idx = dense.skeleton_index;
			let _ = self.asset.set_skeleton_active_clip(skel_idx, Some(index));
		}
		self.sync_playback_range_from_scene(index);
		self.evaluate_current_animation();
	}

	/// Assign `clip_index` to a single skeleton (`None` holds only that skeleton
	/// in bind/rest pose) while every other skeleton keeps playing its own clip.
	pub fn select_skeleton_clip(&mut self, skeleton_index: usize, clip_index: Option<usize>) {
		let _ = self
			.asset
			.set_skeleton_active_clip(skeleton_index, clip_index);
		let primary = clip_index.unwrap_or_else(|| self.playback.active_clip());
		self.sync_playback_range_from_scene(primary);
		self.evaluate_current_animation();
		self.dirty = true;
	}

	/// Recompute timeline bounds across all concurrently active scene clips.
	pub fn sync_playback_range_from_scene(&mut self, primary_hint: usize) {
		let active_indices = self.asset.animation().active_scene_clips(primary_hint);
		if active_indices.is_empty() {
			return;
		}
		let clips: Vec<_> = active_indices
			.iter()
			.filter_map(|&idx| self.asset.animation().clips.get(idx).cloned())
			.collect();
		let clip_refs: Vec<_> = clips.iter().collect();
		let primary = if active_indices.contains(&primary_hint) {
			primary_hint
		} else {
			active_indices[0]
		};
		self.playback.configure_from_clips(primary, &clip_refs);
	}

	/// Evaluate all concurrently active scene animations at the current timeline position.
	pub fn evaluate_current_animation(&mut self) {
		if !self.asset.animation().has_clips() {
			return;
		}
		let clip_idx = self
			.playback
			.active_clip()
			.min(self.asset.animation().clips.len().saturating_sub(1));
		let time = self.playback.evaluation_time_seconds();
		let mesh_dirty = self
			.asset
			.evaluate_scene_animation(clip_idx, time, AnimWrapMode::Clamp);
		if mesh_dirty || self.asset.animation().has_skeletons() {
			self.dirty = true;
		}
	}

	/// Reset all animated nodes, skeletons, and skinned meshes to rest/bind pose.
	pub fn reset_animation_to_rest(&mut self) {
		self.playback.set_playing(false);
		let _ = self.asset.reset_to_rest_pose();
		self.dirty = true;
	}

	/// Advance playback clock when playing and evaluate the new pose.
	pub fn step_animation_playback(&mut self) -> bool {
		let now = Instant::now();
		let dt = now
			.saturating_duration_since(self.last_playback_tick)
			.as_secs_f64();
		self.last_playback_tick = now;
		if !self.asset.animation().has_clips() {
			return false;
		}
		if self.playback.step(dt) {
			self.evaluate_current_animation();
			return true;
		}
		false
	}

	pub fn set_msaa_enabled(&mut self, enabled: bool) {
		self.set_msaa_samples(if enabled {
			self.default_msaa_samples
		} else {
			1
		});
	}

	pub fn set_msaa_samples(&mut self, count: u32) {
		let last_enabled = if count > 1 {
			count
		} else {
			self.post.msaa_samples
		};
		if last_enabled > 1 {
			self.default_msaa_samples = last_enabled;
		}
		self.post.msaa_samples = count;
		if count > 1 {
			self.post.taa = false;
			self.last_aa_taa = false;
		}
	}

	pub fn set_taa_enabled(&mut self, enabled: bool) {
		self.post.taa = enabled;
		if enabled {
			self.post.msaa_samples = 1;
			self.last_aa_taa = true;
		}
	}

	pub fn toggle_anti_aliasing(&mut self) {
		if self.post.taa || self.post.msaa_samples > 1 {
			self.last_aa_taa = self.post.taa;
			self.post.taa = false;
			self.set_msaa_samples(1);
		} else if self.last_aa_taa || self.default_msaa_samples <= 1 {
			self.set_taa_enabled(true);
		} else {
			self.set_msaa_samples(self.default_msaa_samples);
		}
	}

	pub fn set_display_mode(&mut self, mode: SceneDisplayMode) {
		if self.display_mode != mode {
			self.display_mode = mode;
			self.dirty = true;
		}
	}

	pub fn draw_background(&self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		// Dithered Dark Modern canvas gradient sits beneath the transparent
		// scene frame so 8-bit subtle tones stay free of precision banding.
		// The world-space ground grid is already part of the scene frame.
		ui.rect(rect, Color::new_from_u32(0x1818_18FF), 0.0)?;
		overlay::draw_canvas_background(ui, rect, rect, 1.0, ui.content_scale(), false, &self.config)
	}

	pub fn draw_viewport_canvas(&self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		self.draw_background(ui, rect)?;
		if let Some(frame) = &self.frame {
			ui.premultiplied_image_at(frame.color(), rect)?;
		}
		if self.asset.animation().has_skeletons()
			&& !self
				.frame
				.as_ref()
				.is_some_and(RenderFrame::has_gpu_overlay)
		{
			self.draw_preview_skeleton_overlay(ui, rect)?;
		}
		Ok(())
	}

	fn draw_preview_skeleton_overlay(&self, ui: &mut Ui<'_>, rect: PixelRect) -> Result<()> {
		let [width, height] = ui
			.compose_extent()
			.ok_or_else(|| Error::failed_precondition("Ui is closed"))?;
		let scale = ui.content_scale().max(0.5);
		let font_size = (12.0 * scale).round().max(9.0);
		let mut font_slot = self.preview_overlay_font.borrow_mut();
		let font_owner = ui.imgui_font(&mut font_slot, font_size)?;
		let white = font_owner.font().white_texel();
		let display = ImguiDisplay {
			origin: [0.0; 2],
			size: [width as f32, height as f32],
			framebuffer_scale: [1.0; 2],
		};
		let clip = crate::imgui::Rect::new(
			[rect.x as f32, rect.y as f32],
			[rect.x as f32 + rect.w as f32, rect.y as f32 + rect.h as f32],
		);
		let mut ctx = self.preview_overlay_ctx.borrow_mut();
		ctx.set_font_size(font_size);
		ctx.set_style(ImguiStyle::dark_modern().scaled(scale));
		let mut frame = ctx.frame(display, clip);
		let mut opts = SkeletonOverlayOptions::new();
		opts.show_joint_axes = self.show_joint_axes;
		draw_skeletons(
			&mut frame,
			white,
			self.asset.animation(),
			&self.orbit.camera,
			rect,
			scale,
			opts,
		);
		ui.draw_imgui(frame, |id| font_owner.resolve(id))
	}

	pub fn frame_bounds(&mut self, bounds: Aabb, reset: bool) -> Result<()> {
		let was_ortho = self.orbit.camera.projection() == CameraProjection::Orthographic;
		let home_pivot = self.orbit.home_pivot;
		let home_distance = self.orbit.home_distance;
		let home_rot = self.orbit.home_rot;
		let direction = if reset {
			OA_ANGLE
		} else {
			self.orbit.camera.position() - self.orbit.pivot
		};
		let mut next = Orbit::fit(
			bounds,
			aspect(self.viewport_rect),
			direction,
			self.bounds,
			(self.orbit.camera.fov_y(), self.orbit.navigation),
		)?;
		next.home_pivot = home_pivot;
		next.home_distance = home_distance;
		next.home_rot = home_rot;
		if was_ortho {
			next.toggle_projection();
		}
		self.orbit = next;
		self.dirty = true;
		Ok(())
	}
}
#[derive(Clone, Copy)]
struct OrbitAnim {
	start: Instant,
	duration: f32,
	from_rot: Quat,
	to_rot: Quat,
	from_pivot: Vec3,
	to_pivot: Vec3,
	from_dist: f32,
	to_dist: f32,
}

pub struct Orbit {
	pub camera: Camera,
	pivot: Vec3,
	radius: f32,
	/// Fixed depth span behind the orbit distance: far = distance + span.
	depth_span: f32,
	/// User-pinned clip planes (Properties panel). Once set, orbit distance no
	/// longer re-derives near/far; a fresh `fit` restores automatic tracking.
	user_clip: Option<(f32, f32)>,
	navigation: CameraNavigationConfig,
	drag_gesture: Option<(i32, CameraGesture)>,
	/// Held press `(button, x, y, modifiers)`; cleared once the pointer drags
	/// past `CLICK_DRAG_MAX` so only stationary clicks select.
	press: Option<(i32, f32, f32, InputModifiers)>,
	/// Accumulated |dx| + |dy| while `press` is held.
	press_drag: f32,
	/// Click position and modifiers pending consumption by `take_click`.
	click: Option<(f32, f32, InputModifiers)>,
	/// Initial fitted 3/4 view restored by the Navigation Cube Home button.
	home_pivot: Vec3,
	home_distance: f32,
	home_rot: Quat,
	/// Active smooth Navigation Cube camera transition.
	anim: Option<OrbitAnim>,
}

impl Orbit {
	pub fn is_dragging(&self) -> bool {
		self.drag_gesture.is_some()
	}
	pub fn cancel_pointer(&mut self) {
		self.drag_gesture = None;
		self.press = None;
	}
	pub fn navigation(&self) -> CameraNavigationConfig {
		self.navigation
	}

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
		let home_rot = camera.transform().rotation();
		Ok(Self {
			camera,
			pivot,
			radius,
			depth_span,
			user_clip: None,
			navigation,
			drag_gesture: None,
			press: None,
			press_drag: 0.0,
			click: None,
			home_pivot: pivot,
			home_distance: distance,
			home_rot,
			anim: None,
		})
	}

	/// Seed the view from a scene-authored camera (USD `Camera` prim / glTF
	/// `cameras`): the anchor node's world transform places and orients the
	/// camera (pxr looks down local −Z), `focalLength`/aperture give the
	/// lens, and `clippingRange` gives near/far. The orbit pivot sits one
	/// fit radius ahead along the view direction.
	///
	/// # Errors
	/// Returns an error when the camera's anchor node is missing, the view
	/// direction or lens parameters are degenerate, or the resulting camera
	/// fails validation.
	pub fn apply_scene_camera(&mut self, scene: &Scene, cam: &SceneCamera) -> Result<()> {
		let mut world = Mat4::identity();
		let mut id = cam.node;
		while id.0 != 0 {
			let Some(node) = scene.nodes.iter().find(|n| n.id == id) else {
				return Err(Error::invalid_argument(
					"scene camera references a missing node",
				));
			};
			world *= node.local_transform.get_matrix();
			id = node.parent;
		}
		let position = world.transform_point(Vec3::default());
		let forward = world
			.transform_direction(Vec3 {
				x: 0.0,
				y: 0.0,
				z: -1.0,
			})
			.try_normalized()
			.ok_or_else(|| Error::invalid_argument("scene camera view direction is degenerate"))?;
		let distance = self.radius.max(1.0e-4);
		let pivot = position + forward * distance;
		let aspect = self.camera.aspect().max(1.0e-4);
		let near = cam.clip_near.max(1.0e-6);
		let far = cam.clip_far.max(near + 1.0e-3);
		let mut camera = match cam.projection {
			SceneProjection::Perspective => {
				if !(cam.focal_length_mm > 0.0 && cam.sensor_height_mm > 0.0) {
					return Err(Error::invalid_argument(
						"scene camera lens parameters are degenerate",
					));
				}
				let fov_y: f32 =
					(2.0 * (cam.sensor_height_mm / (2.0 * cam.focal_length_mm)).atan()).to_degrees();
				Camera::new_perspective(position, pivot, fov_y, aspect, near, far)
			}
			SceneProjection::Orthographic => {
				let mut c = Camera::new_orthographic(
					cam.sensor_width_mm.max(1.0e-3),
					cam.sensor_height_mm.max(1.0e-3),
					near,
					far,
				);
				c.set_aspect(aspect);
				c
			}
		};
		// keep the authored orientation (including roll) rather than
		// re-aiming at the pivot.
		camera.transform_mut().set_matrix(world)?;
		camera.set_orbit_target(pivot);
		camera.validate()?;
		self.pivot = pivot;
		self.home_pivot = pivot;
		self.home_distance = distance;
		self.home_rot = camera.transform().rotation();
		self.camera = camera;
		Ok(())
	}

	fn clip_for(&self, distance: f32) -> (f32, f32) {
		self
			.user_clip
			.unwrap_or(((distance * 0.001).max(1.0e-9), distance + self.depth_span))
	}

	/// Pin near/far clip planes (camera Properties → Near/Far Clip Plane).
	/// Re-applies the projection extent at the current orbit distance.
	pub fn set_clip_planes(&mut self, near: f32, far: f32) {
		self.user_clip = Some((near, far));
		let distance = (self.camera.position() - self.pivot).length().max(1.0e-6);
		self.apply_projection_extent(distance);
	}

	fn apply_projection_extent(&mut self, distance: f32) {
		let (near, far) = self.clip_for(distance);
		let aspect = self.camera.aspect().max(1.0e-4);
		match self.camera.projection() {
			CameraProjection::Perspective => {
				self
					.camera
					.set_perspective(self.camera.fov_y(), aspect, near, far);
			}
			CameraProjection::Orthographic => {
				let half_y = (self.camera.effective_fov_y() * 0.5).to_radians().tan();
				let h = (2.0 * distance * half_y).max(1.0e-5);
				let w = (h * aspect).max(1.0e-5);
				self.camera.set_orthographic(w, h, near, far);
			}
		}
	}

	fn set_aspect(&mut self, aspect: f32) {
		self.camera.set_aspect(aspect);
		let distance = (self.camera.position() - self.pivot).length().max(1.0e-6);
		if self.camera.projection() == CameraProjection::Orthographic {
			self.apply_projection_extent(distance);
		}
	}

	fn apply_pose(&mut self, rot: Quat, pivot: Vec3, distance: f32) {
		let back = rot
			.try_rotate(Vec3 {
				x: 0.0,
				y: 0.0,
				z: 1.0,
			})
			.unwrap_or(Vec3 {
				x: 0.0,
				y: 0.0,
				z: 1.0,
			});
		let eye = pivot + back * distance;
		if !eye.is_finite() || !pivot.is_finite() {
			return;
		}
		self.pivot = pivot;
		self.camera.set_position(eye);
		self.camera.transform_mut().set_rotation(rot);
		self.camera.set_orbit_target(pivot);
		self.apply_projection_extent(distance);
	}

	fn start_animation(&mut self, to_rot: Quat, to_pivot: Vec3, to_dist: f32) {
		let from_rot = self.camera.transform().rotation();
		let to_rot = if from_rot.dot(to_rot) < 0.0 {
			Quat {
				x: -to_rot.x,
				y: -to_rot.y,
				z: -to_rot.z,
				w: -to_rot.w,
			}
		} else {
			to_rot
		};
		let from_dist = (self.camera.position() - self.pivot)
			.length()
			.max(self.radius * 1.0e-6);
		self.anim = Some(OrbitAnim {
			start: Instant::now(),
			duration: NAVIGATION_CUBE_ANIM_SECS,
			from_rot,
			to_rot,
			from_pivot: self.pivot,
			to_pivot,
			from_dist,
			to_dist,
		});
	}

	pub(crate) fn step_animation_at(&mut self, now: Instant) -> bool {
		let Some(anim) = self.anim else {
			return false;
		};
		let t =
			(now.saturating_duration_since(anim.start).as_secs_f32() / anim.duration).clamp(0.0, 1.0);
		// Smooth cubic ease-out.
		let e = 1.0 - (1.0 - t).powi(3);
		let rot = anim
			.from_rot
			.try_slerp(anim.to_rot, e)
			.unwrap_or(anim.to_rot);
		let pivot = anim.from_pivot + (anim.to_pivot - anim.from_pivot) * e;
		let dist = anim.from_dist + (anim.to_dist - anim.from_dist) * e;
		self.apply_pose(rot, pivot, dist);
		if t >= 1.0 {
			self.anim = None;
		}
		true
	}

	fn step_animation(&mut self) -> bool {
		self.step_animation_at(Instant::now())
	}

	pub(crate) fn animate_to_direction(&mut self, dir: [i8; 3]) {
		let Some(unit) = Vec3 {
			x: dir[0] as f32,
			y: dir[1] as f32,
			z: dir[2] as f32,
		}
		.try_normalized() else {
			return;
		};
		let distance = (self.camera.position() - self.pivot)
			.length()
			.max(self.radius * 1.0e-6);
		let up = if dir[0] == 0 && dir[2] == 0 {
			// For exact TOP/BOTTOM views, pick the closest horizontal cardinal axis
			// so transitioning from FRONT/RIGHT/BACK/LEFT preserves visual orientation.
			let tr = self.camera.transform();
			let cur_fwd = tr.forward();
			let cur_up = tr.up();
			let ref_horiz = if cur_up.x.abs().max(cur_up.z.abs()) > 0.4 {
				cur_up
			} else if dir[1] > 0 {
				cur_fwd
			} else {
				-cur_fwd
			};
			let cardinals = [
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: -1.0,
				},
				Vec3 {
					x: 1.0,
					y: 0.0,
					z: 0.0,
				},
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: 1.0,
				},
				Vec3 {
					x: -1.0,
					y: 0.0,
					z: 0.0,
				},
			];
			cardinals
				.into_iter()
				.max_by(|a, b| a.dot(ref_horiz).total_cmp(&b.dot(ref_horiz)))
				.unwrap_or(Vec3 {
					x: 0.0,
					y: 0.0,
					z: if dir[1] > 0 { -1.0 } else { 1.0 },
				})
		} else {
			Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0,
			}
		};
		let mut probe = Transform::new();
		probe.set_position(self.pivot + unit * distance);
		probe.look_at(self.pivot, up);
		self.start_animation(probe.rotation(), self.pivot, distance);
	}

	pub(crate) fn animate_home(&mut self) {
		self.start_animation(self.home_rot, self.home_pivot, self.home_distance);
	}

	pub(crate) fn animate_roll(&mut self, clockwise_degrees: f32) {
		let cur_rot = self.camera.transform().rotation();
		let back = -self.camera.transform().forward();
		let Some(delta) = Quat::try_from_axis_angle(back, clockwise_degrees.to_radians()) else {
			return;
		};
		let target_rot = (delta * cur_rot).try_normalized().unwrap_or(cur_rot);
		let distance = (self.camera.position() - self.pivot)
			.length()
			.max(self.radius * 1.0e-6);
		self.start_animation(target_rot, self.pivot, distance);
	}

	pub(crate) fn toggle_projection(&mut self) {
		let distance = (self.camera.position() - self.pivot)
			.length()
			.max(self.radius * 1.0e-6);
		let (near, far) = self.clip_for(distance);
		let aspect = self.camera.aspect().max(1.0e-4);
		match self.camera.projection() {
			CameraProjection::Perspective => {
				let half_y = (self.camera.effective_fov_y() * 0.5).to_radians().tan();
				let h = (2.0 * distance * half_y).max(1.0e-5);
				let w = (h * aspect).max(1.0e-5);
				self.camera.set_orthographic(w, h, near, far);
			}
			CameraProjection::Orthographic => {
				self
					.camera
					.set_perspective(self.camera.fov_y(), aspect, near, far);
			}
		}
	}

	fn orbit_by_delta(&mut self, dx: f32, dy: f32, viewport_height: f32) {
		self.anim = None;
		let degrees = self.navigation.orbit_degrees_per_viewport;
		let offset = self.camera.position() - self.pivot;
		let dist = offset.length().max(1.0e-6);
		let pitch = (offset.y / dist).clamp(-1.0, 1.0).asin().to_degrees();
		let delta_pitch = degrees * dy / viewport_height.max(1.0);
		let delta_yaw = -degrees * dx / viewport_height.max(1.0);
		let target_pitch = (pitch + delta_pitch).clamp(-88.0, 88.0);
		// Rotate around world Y, then around the local horizontal right axis
		// (falling back to camera right when starting at an exact ±90° pole).
		let offset_yawed = rotate_y_vec(offset, delta_yaw.to_radians());
		let right = Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		}
		.cross(offset_yawed)
		.try_normalized()
		.unwrap_or_else(|| self.camera.transform().right());
		let new_offset = rotate_axis_vec(offset_yawed, right, (pitch - target_pitch).to_radians());
		let new_pos = self.pivot + new_offset;
		if !new_pos.is_finite() {
			return;
		}
		self.camera.set_position(new_pos);
		self.camera.transform_mut().look_at(
			self.pivot,
			Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0,
			},
		);
		self.camera.set_orbit_target(self.pivot);
	}

	fn drag_compass_yaw(&mut self, delta_yaw_deg: f32) {
		self.anim = None;
		let rad = delta_yaw_deg.to_radians();
		let offset = rotate_y_vec(self.camera.position() - self.pivot, rad);
		let up = rotate_y_vec(self.camera.transform().up(), rad);
		let new_pos = self.pivot + offset;
		if !new_pos.is_finite() {
			return;
		}
		self.camera.set_position(new_pos);
		self.camera.transform_mut().look_at(self.pivot, up);
		self.camera.set_orbit_target(self.pivot);
	}

	pub fn apply_camera_action(&mut self, action: ViewportCameraAction, viewport_height: f32) {
		match action {
			ViewportCameraAction::Snap(dir) => self.animate_to_direction(dir),
			ViewportCameraAction::Home => self.animate_home(),
			ViewportCameraAction::Roll(deg) => self.animate_roll(deg),
			ViewportCameraAction::ToggleProjection => self.toggle_projection(),
			ViewportCameraAction::DragOrbit { dx, dy } => {
				self.orbit_by_delta(dx * 1.4, dy * 1.4, viewport_height.max(240.0));
			}
			ViewportCameraAction::DragCompass(yaw) => self.drag_compass_yaw(yaw),
		}
	}

	/// Return and clear the position and modifiers of the last stationary
	/// left-click, if any. Selection clicks are only emitted for button 1.
	pub fn take_click(&mut self) -> Option<(f32, f32, InputModifiers)> {
		self.click.take()
	}

	pub fn handle(&mut self, event: &InputEvent, rect: PixelRect, permit_start: bool) -> bool {
		let gesture = self.navigation.gesture(event.button, event.modifiers);
		self.handle_with_gesture(event, rect, permit_start, gesture)
	}

	/// Route an input event using the host's resolved camera gesture on a new press.
	pub fn handle_with_gesture(
		&mut self,
		event: &InputEvent,
		rect: PixelRect,
		permit_start: bool,
		gesture: Option<CameraGesture>,
	) -> bool {
		let inside = permit_start && rect.contains(event.mouse_x, event.mouse_y);
		let height = rect.h.max(1) as f32;
		match event.kind {
			InputEventKind::MouseDown
				if inside && self.drag_gesture.is_none() && matches!(event.button, 1..=3) =>
			{
				self.drag_gesture = gesture.map(|gesture| (event.button, gesture));
				self.press = Some((event.button, event.mouse_x, event.mouse_y, event.modifiers));
				self.press_drag = 0.0;
			}
			InputEventKind::MouseUp => {
				if self
					.drag_gesture
					.is_some_and(|(button, _)| button == event.button)
				{
					self.drag_gesture = None;
				}
				if let Some((button, _, _, press_mods)) = self.press.take()
					&& button == event.button
					&& button == 1
					&& self.press_drag < CLICK_DRAG_MAX
					&& rect.contains(event.mouse_x, event.mouse_y)
				{
					self.click = Some((event.mouse_x, event.mouse_y, press_mods | event.modifiers));
				}
			}
			InputEventKind::MouseMove if event.mouse_dx.is_finite() && event.mouse_dy.is_finite() => {
				if self.press.is_some() {
					self.press_drag += event.mouse_dx.abs() + event.mouse_dy.abs();
					if self.press_drag >= CLICK_DRAG_MAX {
						self.press = None;
					}
				}
				match self.drag_gesture.map(|(_, gesture)| gesture) {
					Some(CameraGesture::Orbit) => {
						self.orbit_by_delta(event.mouse_dx, event.mouse_dy, height);
					}
					Some(CameraGesture::Pan) => {
						self.anim = None;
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
						self.anim = None;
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
				self.anim = None;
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
		self.apply_projection_extent(distance);
	}
}

fn rotate_y_vec(v: Vec3, radians: f32) -> Vec3 {
	let (s, c) = radians.sin_cos();
	Vec3 {
		x: v.x * c + v.z * s,
		y: v.y,
		z: -v.x * s + v.z * c,
	}
}

fn rotate_axis_vec(v: Vec3, axis: Vec3, radians: f32) -> Vec3 {
	let (s, c) = radians.sin_cos();
	v * c + axis.cross(v) * s + axis * axis.dot(v) * (1.0 - c)
}

enum Content {
	Preview(Box<RefCell<ModelView>>),
	Workspace(Box<dyn ModelWorkspace>),
}

impl Content {
	fn view(&self) -> RefMut<'_, ModelView> {
		match self {
			Self::Preview(view) => view.borrow_mut(),
			Self::Workspace(workspace) => workspace.view(),
		}
	}
}

/// Model presentation session borrowing the host Runtime.
pub struct ModelMode<'runtime> {
	runtime: &'runtime Runtime,
	renderer: Renderer<'runtime>,
	content: Content,
	/// USD file the live scene persists to with `File → Save` (`Ctrl+S`);
	/// `None` for untitled scenes and sources we cannot write back (GLB/glTF).
	save_path: Option<std::path::PathBuf>,
}

impl<'runtime> ModelMode<'runtime> {
	/// Open a GLB/glTF/USD model and optionally hand its viewport to an app workspace.
	///
	/// # Errors
	/// Returns model import, upload, renderer setup, or first-frame errors.
	pub fn open(
		runtime: &'runtime Runtime,
		path: &Path,
		viewport: PixelRect,
		navigation: CameraNavigationConfig,
		create: Option<&dyn Fn(ModelView) -> Box<dyn ModelWorkspace>>,
	) -> Result<Self> {
		Self::open_with_mode(
			runtime,
			path,
			viewport,
			navigation,
			SceneDisplayMode::Textured,
			create,
		)
	}

	/// Open a fresh empty default scene (`persp` camera + default `env` studio
	/// lighting + world-origin ground grid) for `oa edit` / `File → New`.
	///
	/// # Errors
	/// Returns renderer setup or upload errors.
	pub fn open_empty(
		runtime: &'runtime Runtime,
		viewport: PixelRect,
		navigation: CameraNavigationConfig,
		create: Option<&dyn Fn(ModelView) -> Box<dyn ModelWorkspace>>,
	) -> Result<Self> {
		let default_bounds = Aabb {
			min: Vec3 {
				x: -0.75,
				y: 0.0,
				z: -0.75,
			},
			max: Vec3 {
				x: 0.75,
				y: 1.0,
				z: 0.75,
			},
		};
		Self::from_asset(
			runtime,
			crate::render::SceneAsset::empty(),
			default_bounds,
			viewport,
			navigation,
			SceneDisplayMode::Textured,
			create,
		)
	}

	fn open_with_mode(
		runtime: &'runtime Runtime,
		path: &Path,
		viewport: PixelRect,
		navigation: CameraNavigationConfig,
		display_mode: SceneDisplayMode,
		create: Option<&dyn Fn(ModelView) -> Box<dyn ModelWorkspace>>,
	) -> Result<Self> {
		let host = match path.extension().and_then(|ext| ext.to_str()) {
			Some(ext) if ext.eq_ignore_ascii_case("gltf") => load_gltf(path)?,
			Some(ext)
				if ext.eq_ignore_ascii_case("usdz")
					|| ext.eq_ignore_ascii_case("usdc")
					|| ext.eq_ignore_ascii_case("usda")
					|| ext.eq_ignore_ascii_case("usd") =>
			{
				if create.is_none() {
					load_usd_preview(path)?
				} else {
					load_usd(path)?
				}
			}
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
		let rows = scene_node_info(host.scene());
		let mut bounds = None;
		for row in rows.iter().filter(|row| row.parent.is_none()) {
			if let Some(part) = row.bounds {
				expand(&mut bounds, part);
			}
		}
		if let Some(skel_bounds) = host.animation().skeleton_bounds() {
			expand(&mut bounds, skel_bounds);
		}
		let bounds = bounds
			.ok_or_else(|| Error::invalid_argument("model contains no geometry or skeleton to frame"))?;
		let mut model = Self::from_asset(
			runtime,
			host,
			bounds,
			viewport,
			navigation,
			display_mode,
			create,
		)?;
		if is_usd_path(path) {
			model.save_path = Some(path.to_path_buf());
		}
		Ok(model)
	}

	fn from_asset(
		runtime: &'runtime Runtime,
		host: crate::render::SceneAsset,
		bounds: Aabb,
		viewport: PixelRect,
		navigation: CameraNavigationConfig,
		display_mode: SceneDisplayMode,
		create: Option<&dyn Fn(ModelView) -> Box<dyn ModelWorkspace>>,
	) -> Result<Self> {
		let scene = host.scene();
		// A scene-authored DomeLight (USD) seeds the environment dome.
		let dome = scene.lights.iter().find_map(|light| match light {
			SceneLight::Dome {
				texture: Some(texture),
				intensity,
				..
			} => Some((texture.clone(), *intensity)),
			_ => None,
		});
		let (vertices, indices) = scene
			.meshes
			.iter()
			.try_fold((0u32, 0u32), |(vertices, indices), mesh| {
				Some((
					vertices.checked_add(u32::try_from(mesh.data.vertices.len()).ok()?)?,
					indices.checked_add(u32::try_from(mesh.data.indices.len()).ok()?)?,
				))
			})
			.ok_or_else(|| Error::out_of_range("GLB exceeds u32 geometry capacity"))?;
		let max_vertex_count = vertices.max(64);
		let max_index_count = indices
			.checked_mul(2)
			.ok_or_else(|| Error::out_of_range("GLB wireframe exceeds u32 index capacity"))?
			.max(192);
		let material_count = scene.materials.len()
			+ usize::from(
				scene
					.nodes
					.iter()
					.any(|node| node.mesh.0 != 0 && node.material.is_none()),
			);
		let renderer = Renderer::new_viewport(
			runtime,
			RendererConfig {
				width: viewport.w,
				height: viewport.h,
				target_slot_count: 4,
				max_vertex_count,
				max_index_count,
				max_materials_per_scene: material_count.clamp(1, 1024) as u32,
				clear_color: OA_CLEAR_COLOR,
				..Default::default()
			},
		)?;
		// Enable the GPU R32_UINT Node-ID pick buffer in Editor mode for O(1)
		// viewport hover/click picking and O(rect) marquee selection (including
		// GPU-skinned meshes).
		renderer.set_pick_buffer_enabled(create.is_some());
		let mut orbit = Orbit::fit(
			bounds,
			aspect(viewport),
			OA_ANGLE,
			bounds,
			(OA_FOV, navigation),
		)?;
		// A scene-authored camera (USD `Camera` prim) seeds the initial view;
		// an authored `RenderSettings.camera` picks which one.
		if let Some(scene_cam) = scene
			.default_camera
			.and_then(|i| scene.cameras.get(i))
			.or_else(|| scene.cameras.first())
		{
			orbit.apply_scene_camera(scene, scene_cam)?;
		}
		let supported_msaa = renderer.supported_msaa_samples();
		let supported_shadow_map_resolutions = renderer.supported_shadow_map_resolutions();
		// Preserve the original four-sample default where it is supported.
		let default_msaa_samples = supported_msaa
			.iter()
			.rfind(|&&count| count <= 4)
			.or_else(|| supported_msaa.first())
			.copied()
			.unwrap_or(1);
		let grid = metric_grid();

		let mut uploaded = host.upload(runtime)?;
		let has_skeletons = uploaded.animation().has_skeletons();
		let mut playback = PlaybackState::new();
		if !uploaded.animation().clips.is_empty() {
			let default_clip = uploaded
				.animation()
				.default_clip
				.min(uploaded.animation().clips.len() - 1);
			let active_indices = uploaded.animation().active_scene_clips(default_clip);
			let clips: Vec<_> = active_indices
				.iter()
				.filter_map(|&idx| uploaded.animation().clips.get(idx).cloned())
				.collect();
			let clip_refs: Vec<_> = clips.iter().collect();
			playback.configure_from_clips(default_clip, &clip_refs);
			uploaded.evaluate_scene_animation(
				default_clip,
				playback.evaluation_time_seconds(),
				AnimWrapMode::Clamp,
			);
			// In standalone `oa view` preview, auto-play animations immediately.
			if create.is_none() {
				playback.set_playing(true);
			}
		}

		let mut studio = StudioLighting::for_model_viewport();
		if let Some((texture, usd_intensity)) = dome {
			match studio.set_environment_file(runtime, Some(Path::new(&texture))) {
				Ok(()) => {
					// `Image` intensity targets absolute luminance; USD
					// `intensity` scales the authored dome radiance —
					// median × usd_intensity yields authored × intensity
					// at sample time.
					if let Some((_, median, _)) = studio.image_dome.as_ref() {
						studio.env.intensity = *median * usd_intensity;
					}
				}
				Err(error) => {
					runtime.log(
						crate::LogLevel::Warn,
						crate::LogComponent::UI,
						format!("Viewer: scene dome light '{texture}' could not load: {error}"),
					)?;
				}
			}
		}

		let view = ModelView {
			asset: uploaded,
			orbit,
			bounds,
			frame: None,
			display_mode,
			config: ViewerConfig::default(),
			grid,
			post: ScenePostConfig {
				tone_mapping_strength: VIEWPORT_TONE_MAPPING_STRENGTH,
				msaa_samples: default_msaa_samples,
				ambient_occlusion: true,
				bloom: VIEWPORT_BLOOM_STRENGTH,
				sun_flare: true,
				indirect_lighting: true,
				indirect_strength: VIEWPORT_INDIRECT_STRENGTH,
				world_gi: true,
				world_gi_strength: VIEWPORT_WORLD_GI_STRENGTH,
				ssr: true,
				ssr_strength: VIEWPORT_SSR_STRENGTH,
				..ScenePostConfig::default()
			},
			resolved_exposure: 1.0,
			default_msaa_samples,
			last_aa_taa: false,
			supported_msaa,
			supported_shadow_map_resolutions,
			studio,
			viewport_rect: viewport,
			dirty: true,
			taa_converge_remaining: 0,
			preview_asset_changed: false,
			last_isolated_nodes: Vec::new(),
			screen_percentage: SCREEN_PERCENTAGE_MAX,
			show_grid: ViewerConfig::default().show_canvas_grid,
			grid_toggle_pending: false,
			last_config_grid: ViewerConfig::default().show_canvas_grid,
			playback,
			xray_joints: has_skeletons,
			backface_culling: true,
			show_joint_axes: false,
			last_playback_tick: Instant::now(),
			preview_overlay_ctx: RefCell::new(ImguiContext::new("ModelSkeletonOverlay")),
			preview_overlay_font: RefCell::new(None),
		};
		let content = match create {
			Some(make) => Content::Workspace(make(view)),
			None => Content::Preview(Box::new(RefCell::new(view))),
		};
		let mut model = Self {
			runtime,
			renderer,
			content,
			save_path: None,
		};
		model.update_frame()?;
		Ok(model)
	}
	fn update_frame(&mut self) -> Result<()> {
		let highlights = match &self.content {
			Content::Preview(_) => ViewportHighlights::default(),
			Content::Workspace(editor) => editor.highlights(),
		};
		let mut shared = self.content.view();
		let (viewport, sp) = (shared.viewport_rect, shared.screen_percentage);
		let scale = (sp.clamp(SCREEN_PERCENTAGE_MIN, SCREEN_PERCENTAGE_MAX) as f32) / 100.0;
		let render_w = ((viewport.w as f32 * scale).round() as u32).max(1);
		let render_h = ((viewport.h as f32 * scale).round() as u32).max(1);
		let config = self.renderer.config();
		let mut desired = config.clone();
		desired.width = render_w;
		desired.height = render_h;
		if shared.preview_asset_changed {
			let scene = shared.asset.scene();
			let (vertices, indices) = scene
				.meshes
				.iter()
				.try_fold((0u32, 0u32), |(vertices, indices), mesh| {
					Some((
						vertices.checked_add(u32::try_from(mesh.data.vertices.len()).ok()?)?,
						indices.checked_add(u32::try_from(mesh.data.indices.len()).ok()?)?,
					))
				})
				.ok_or_else(|| Error::out_of_range("preview exceeds u32 geometry capacity"))?;
			let indices = indices
				.checked_mul(2)
				.ok_or_else(|| Error::out_of_range("preview exceeds u32 wireframe capacity"))?;
			let materials = scene.materials.len()
				+ usize::from(
					scene
						.nodes
						.iter()
						.any(|node| node.mesh.0 != 0 && node.material.is_none()),
				);
			if vertices > desired.max_vertex_count {
				desired.max_vertex_count = vertices.saturating_mul(2).max(4096);
			}
			if indices > desired.max_index_count {
				desired.max_index_count = indices.saturating_mul(2).max(16_384);
			}
			let needed_mats = materials.clamp(1, 1024) as u32;
			if needed_mats > desired.max_materials_per_scene {
				desired.max_materials_per_scene = needed_mats.saturating_mul(2).clamp(1, 1024);
			}
		}
		let capacity_changed = config.max_vertex_count != desired.max_vertex_count
			|| config.max_index_count != desired.max_index_count
			|| config.max_materials_per_scene != desired.max_materials_per_scene;
		if capacity_changed {
			let next = Renderer::new_viewport(self.runtime, desired)?;
			self.renderer.close()?;
			self.renderer = next;
			shared.frame = None;
			shared.orbit.set_aspect(aspect(viewport));
			shared.dirty = true;
		} else if (config.width, config.height) != (render_w, render_h) {
			shared.frame = None;
			self.renderer.resize(render_w, render_h)?;
			shared.orbit.set_aspect(aspect(viewport));
			shared.dirty = true;
		}
		shared.preview_asset_changed = false;
		if shared.orbit.step_animation() {
			shared.dirty = true;
		}
		if shared.step_animation_playback() {
			shared.dirty = true;
		}
		let isolated_nodes = highlights.isolated;
		if isolated_nodes != shared.last_isolated_nodes {
			shared.last_isolated_nodes = isolated_nodes.clone();
			shared.dirty = true;
		}
		if self.runtime.has_ready_graphics_jit() {
			shared.dirty = true;
		}
		let converging_taa = !shared.dirty && shared.post.taa && shared.taa_converge_remaining > 0;
		if !shared.dirty && !converging_taa {
			return Ok(());
		}
		// Non-destructive Isolate Selection: compute a per-node visibility mask
		// without mutating `shared.asset` (which would invalidate cached geometry
		// on every camera orbit frame).
		let scene = shared.asset.scene();
		let indices: HashMap<_, _> = scene
			.nodes
			.iter()
			.enumerate()
			.map(|(i, node)| (node.id, i))
			.collect();
		let parents: Vec<_> = scene
			.nodes
			.iter()
			.map(|node| indices.get(&node.parent).copied())
			.collect();
		let isolated_visibility = (!isolated_nodes.is_empty()).then(|| {
			let count = scene.nodes.len();
			let mut selected_set = vec![false; count];
			for &target in &isolated_nodes {
				if target < count {
					selected_set[target] = true;
				}
			}
			let mut keep = vec![false; count];
			for (idx, slot) in keep.iter_mut().enumerate() {
				let mut cur = Some(idx);
				let mut visible = true;
				while let Some(n) = cur {
					if selected_set[n] {
						*slot = visible;
						break;
					}
					if !scene.nodes[n].visible {
						visible = false;
					}
					cur = parents[n];
				}
			}
			keep
		});
		let has_geometry = if let Some(keep) = isolated_visibility.as_deref() {
			scene
				.nodes
				.iter()
				.enumerate()
				.any(|(idx, node)| node.mesh.0 != 0 && keep[idx])
		} else {
			has_visible_geometry(scene, &parents)
		};
		let show_grid = shared.show_grid;
		let background_post =
			shared.display_mode.is_lit() && shared.post.enabled && shared.post.vignette > 0.0;
		let background_dome = shared.studio.shows_dome()
			&& (shared.studio.env.kind != EnvironmentLightType::Image || shared.studio.has_environment());
		let skeleton_overlay = if shared.asset.animation().has_skeletons() {
			let mut opts = SkeletonOverlayOptions::new();
			opts.selected_nodes = &highlights.selected;
			opts.primary_node = highlights.primary;
			opts.hovered_node = highlights.hovered.first().copied();
			opts.show_joint_axes = shared.show_joint_axes;
			opts.xray = shared.xray_joints;
			build_skeleton_overlay_payload(shared.asset.animation(), &shared.orbit.camera, 1.0, opts)
		} else {
			None
		};
		if !has_geometry
			&& !background_post
			&& !show_grid
			&& !background_dome
			&& skeleton_overlay.is_none()
		{
			shared.frame = None;
			shared.dirty = false;
			shared.taa_converge_remaining = 0;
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
		// Physical/Studio domes re-bake here on parameter change; sampling
		// params (intensity/rotation/blur) cost nothing per frame.
		shared.studio.sync_environment(self.runtime)?;
		// The world-origin ground grid stays visible even when every scene
		// node is hidden.
		let grid = show_grid.then_some(&shared.grid);
		let selected = highlight_subtrees(&parents, &highlights.selected);
		let primary = highlight_subtrees(&parents, highlights.primary.as_slice());
		let hovered = highlight_subtrees(&parents, &highlights.hovered);
		let selection_highlight = SceneSelectionHighlight {
			selected: &selected,
			primary: &primary,
			hovered: &hovered,
			visible_nodes: isolated_visibility.as_deref(),
		};
		self.renderer.set_backface_culling(shared.backface_culling);
		self.renderer.begin_model_viewport_with_overlay(
			&shared.asset,
			&shared.orbit.camera,
			shared.display_mode,
			grid,
			&shared.post,
			shared.studio.clone(),
			selection_highlight,
			skeleton_overlay,
		)?;
		shared.resolved_exposure = self.renderer.resolved_exposure();
		if shared.post.exposure_auto {
			// Mirror the metered EV into the fixed-exposure field so a
			// manual edit freezes at the current adapted exposure
			// (like UE's EV slider) instead of snapping to a stale value.
			shared.post.exposure =
				(-shared.resolved_exposure.log2()).clamp(EXPOSURE_EV_MIN, EXPOSURE_EV_MAX);
		}
		shared.frame = Some(self.renderer.submit_frame()?);
		if shared.dirty {
			shared.dirty = false;
			shared.taa_converge_remaining = if shared.post.taa { 7 } else { 0 };
		} else if shared.taa_converge_remaining > 0 {
			shared.taa_converge_remaining -= 1;
		}
		Ok(())
	}

	/// A secondary press stays with the active camera gesture.
	pub(super) fn camera_owns_secondary_press(&self, event: &InputEvent) -> bool {
		event.kind == InputEventKind::MouseDown
			&& self
				.content
				.view()
				.orbit
				.drag_gesture
				.is_some_and(|(button, _)| button != event.button)
	}

	pub(super) fn display_mode(&self) -> SceneDisplayMode {
		self.content.view().display_mode
	}

	pub(super) fn set_display_mode(&mut self, mode: SceneDisplayMode) {
		self.content.view().set_display_mode(mode);
	}

	pub(super) fn post_enabled(&self) -> bool {
		self.content.view().post.enabled
	}

	pub(super) fn toggle_post(&mut self) {
		let mut shared = self.content.view();
		shared.post.enabled = !shared.post.enabled;
		shared.dirty = true;
	}

	/// True when the viewport has no pending 3D redraw, active playback,
	/// camera animation, drag gesture, or in-flight GPU scene frame.
	pub(super) fn is_idle(&self) -> bool {
		let view = self.content.view();
		!view.dirty
			&& !(view.post.taa && view.taa_converge_remaining > 0)
			&& !self.runtime.has_pending_graphics_jit()
			&& !view.playback.is_playing()
			&& view.orbit.anim.is_none()
			&& view.orbit.drag_gesture.is_none()
			&& view
				.frame
				.as_ref()
				.is_none_or(|frame| frame.producer().is_complete().unwrap_or(false))
	}

	pub fn handle_event(&mut self, event: &InputEvent, permit_start: bool) -> Result<bool> {
		if let Some(editor) = self.workspace() {
			return editor.handle_event(event, permit_start);
		}
		let mut view = self.content.view();
		view.handle_view_key(event)?;
		if event.kind == InputEventKind::KeyDown
			&& event.key == Key::Space
			&& !event.key_repeat
			&& !event.ctrl()
			&& !event.alt()
			&& view.asset.animation().has_clips()
		{
			view.playback.toggle_play();
			view.dirty = true;
		}
		if event.kind == InputEventKind::WindowBlur {
			view.orbit.cancel_pointer();
		}
		let rect = view.viewport_rect;
		let handled = view.orbit.handle(event, rect, permit_start);
		view.orbit.take_click();
		view.dirty |= handled;
		Ok(handled)
	}

	fn workspace(&mut self) -> Option<&mut (dyn ModelWorkspace + 'static)> {
		match &mut self.content {
			Content::Workspace(editor) => Some(editor.as_mut()),
			Content::Preview(_) => None,
		}
	}

	pub(super) fn route_workspace_input(
		&mut self,
		event: &InputEvent,
		text_active: bool,
		mut clipboard: impl FnMut() -> Option<String>,
	) -> bool {
		self
			.workspace()
			.is_some_and(|editor| editor.route_input(event, text_active, &mut clipboard))
	}
	pub(super) fn take_imgui_clipboard_write(&mut self) -> Option<String> {
		self
			.workspace()
			.and_then(ModelWorkspace::take_clipboard_write)
	}
	pub(super) fn take_imgui_clipboard_read(&mut self) -> bool {
		self
			.workspace()
			.is_some_and(ModelWorkspace::take_clipboard_read)
	}
	pub(super) fn provide_imgui_clipboard(&mut self, text: String) {
		if let Some(editor) = self.workspace() {
			editor.provide_clipboard(text);
		}
	}
	pub(super) fn cancel_imgui_pointer(&mut self) {
		if let Some(editor) = self.workspace() {
			editor.cancel_pointer();
		} else {
			self.content.view().orbit.cancel_pointer();
		}
	}

	pub(super) fn draw_workspace_menu(
		&mut self,
		frame: &mut crate::imgui::Frame<'_>,
		font: &crate::imgui::Font,
		font_size: f32,
	) -> Option<WorkspaceMenuActions> {
		self
			.workspace()
			.and_then(|editor| editor.draw_menu(frame, font, font_size))
	}

	pub(super) fn take_detach_requests(&mut self) -> Vec<DetachedPanelRequest> {
		self
			.workspace()
			.map_or_else(Vec::new, ModelWorkspace::take_detach_requests)
	}

	pub(super) fn set_panel_detached(&mut self, id: &str, detached: bool) {
		if let Some(editor) = self.workspace() {
			editor.set_panel_detached(id, detached);
		}
	}

	pub(super) fn dock_panel(&mut self, id: &str) {
		if let Some(editor) = self.workspace() {
			editor.dock_panel(id);
		}
	}

	pub(super) fn close_detached_panel(&mut self, id: &str) {
		if let Some(editor) = self.workspace() {
			editor.close_detached_panel(id);
		}
	}

	pub(super) fn take_close_detached_requests(&mut self) -> Vec<String> {
		self
			.workspace()
			.map_or_else(Vec::new, ModelWorkspace::take_close_detached_requests)
	}

	pub(super) fn render_detached_panel(
		&mut self,
		id: &str,
		ui: &mut Ui<'_>,
		rect: PixelRect,
	) -> Result<()> {
		if let Some(editor) = self.workspace() {
			editor.render_detached_panel(id, ui, rect)?;
		}
		Ok(())
	}

	pub(super) fn handle_detached_event(
		&mut self,
		id: &str,
		event: &InputEvent,
		permit_start: bool,
	) -> Result<bool> {
		match self.workspace() {
			Some(editor) => editor.handle_detached_event(id, event, permit_start),
			None => Ok(false),
		}
	}

	pub(super) fn inherit_preview(&mut self, previous: &mut Self) {
		let keep_workspace = self.is_editor() && previous.is_editor();
		{
			let mut view = self.content.view();
			let mut old = previous.content.view();
			view.display_mode = old.display_mode;
			view.post = old.post;
			view.studio = old.studio.clone();
			view.screen_percentage = old.screen_percentage;
			view.dirty = true;
			if keep_workspace {
				std::mem::swap(&mut *view, &mut *old);
			}
		}
		if keep_workspace {
			std::mem::swap(&mut self.content, &mut previous.content);
			if let Some(editor) = self.workspace() {
				editor.reopened();
			}
		}
	}

	/// Swap the existing Editor workspace onto a fresh default `ModelView`
	/// (`File → New`), preserving dock layout while resetting camera, lighting,
	/// and post settings to clean defaults.
	pub(super) fn inherit_workspace_fresh(&mut self, previous: &mut Self) {
		if !(self.is_editor() && previous.is_editor()) {
			return;
		}
		{
			let mut view = self.content.view();
			let mut old = previous.content.view();
			view.dirty = true;
			std::mem::swap(&mut *view, &mut *old);
		}
		std::mem::swap(&mut self.content, &mut previous.content);
		if let Some(editor) = self.workspace() {
			editor.reopened();
		}
	}

	pub(super) fn export_workspace_scene(&mut self, path: &Path, selection_only: bool) -> Result<()> {
		if let Some(editor) = self.workspace() {
			editor.export_scene(path, selection_only)?;
		}
		Ok(())
	}

	/// USD file `File → Save` writes back to, if the scene has one.
	pub(super) fn scene_save_path(&self) -> Option<&Path> {
		self.save_path.as_deref()
	}

	pub(super) fn has_authored_save_path(&mut self) -> bool {
		self
			.workspace()
			.and_then(|editor| editor.authored_save_path())
			.is_some()
	}

	/// Record the path a successful `Save As` wrote, so `Ctrl+S` keeps
	/// updating the same file.
	pub(super) fn set_scene_save_path(&mut self, path: &Path) {
		if is_usd_path(path) {
			self.save_path = Some(path.to_path_buf());
		}
	}

	/// Persist the live scene to its recorded USD path (`File → Save`).
	///
	/// # Errors
	/// Returns an error when the scene has no save path yet (`Save As` picks
	/// one) or when the USD export fails.
	pub(super) fn save_scene(&mut self) -> Result<PathBuf> {
		if let Some(editor) = self.workspace()
			&& let Some(path) = editor.save_authored_scene()?
		{
			return Ok(path);
		}
		let Some(path) = self.save_path.clone() else {
			return Err(Error::invalid_argument(
				"scene has no save path yet — use Save As",
			));
		};
		self.export_workspace_scene(&path, false)?;
		Ok(path)
	}

	/// Merge another model file into the live scene (`File → Import`).
	///
	/// The loaded asset is appended under a namespace named after the file
	/// stem (suffixed when it collides), the workspace's outliner rows are
	/// rebuilt, and the renderer is recreated when the merged scene exceeds
	/// the geometry capacity it was created for.
	///
	/// # Errors
	/// Returns a model load, upload, merge, or renderer error.
	pub(super) fn import_model(&mut self, path: &Path) -> Result<()> {
		if self
			.workspace()
			.is_some_and(|editor| !editor.allows_model_import())
		{
			return Err(Error::failed_precondition(
				"Use Add Reference in the Stage tab",
			));
		}
		let host = match path.extension().and_then(|ext| ext.to_str()) {
			Some(ext) if ext.eq_ignore_ascii_case("gltf") => load_gltf(path)?,
			Some(ext)
				if ext.eq_ignore_ascii_case("usdz")
					|| ext.eq_ignore_ascii_case("usdc")
					|| ext.eq_ignore_ascii_case("usda")
					|| ext.eq_ignore_ascii_case("usd") =>
			{
				load_usd(path)?
			}
			_ => load_glb(path)?,
		};
		let mut added_bounds = None;
		for row in scene_node_info(host.scene())
			.iter()
			.filter(|row| row.parent.is_none())
		{
			if let Some(part) = row.bounds {
				expand(&mut added_bounds, part);
			}
		}
		if let Some(skel_bounds) = host.animation().skeleton_bounds() {
			expand(&mut added_bounds, skel_bounds);
		}
		let stem = import_namespace_stem(path);
		let mut view = self.content.view();
		let (mut ns_prefix, mut suffix) = (stem.clone(), 1);
		while view
			.asset
			.namespaces()
			.contains(view.asset.scene(), &ns_prefix)
		{
			suffix += 1;
			ns_prefix = format!("{stem}_{suffix}");
		}
		view.asset.import(host, &ns_prefix)?;
		if let Some(part) = added_bounds {
			let mut bounds = Some(view.bounds);
			expand(&mut bounds, part);
			view.bounds = bounds.unwrap_or(view.bounds);
		}
		let scene = view.asset.scene();
		let (vertices, indices) = scene
			.meshes
			.iter()
			.try_fold((0u32, 0u32), |(vertices, indices), mesh| {
				Some((
					vertices.checked_add(u32::try_from(mesh.data.vertices.len()).ok()?)?,
					indices.checked_add(u32::try_from(mesh.data.indices.len()).ok()?)?,
				))
			})
			.ok_or_else(|| Error::out_of_range("import exceeds u32 geometry capacity"))?;
		let material_count = scene.materials.len()
			+ usize::from(
				scene
					.nodes
					.iter()
					.any(|node| node.mesh.0 != 0 && node.material.is_none()),
			);
		let config = self.renderer.config();
		if vertices > config.max_vertex_count
			|| indices > config.max_index_count
			|| u32::try_from(material_count).unwrap_or(u32::MAX) > config.max_materials_per_scene
		{
			let next = Renderer::new(
				self.runtime,
				RendererConfig {
					max_vertex_count: vertices.max(64),
					max_index_count: indices
						.checked_mul(2)
						.ok_or_else(|| Error::out_of_range("import exceeds u32 wireframe capacity"))?
						.max(192),
					max_materials_per_scene: u32::try_from(material_count)
						.map_err(|_| Error::out_of_range("import exceeds u32 material capacity"))?
						.clamp(1, 1024),
					..config.clone()
				},
			)?;
			self.renderer.close()?;
			self.renderer = next;
			view.frame = None;
		}
		view.dirty = true;
		drop(view);
		if let Some(editor) = self.workspace() {
			editor.reopened();
		}
		Ok(())
	}

	pub(super) fn set_camera_preset(&mut self, preset: CameraPreset) {
		self.content.view().orbit.navigation = CameraNavigationConfig::preset(preset);
	}
	/// Menu labels for the scene's authored cameras (`Camera N` when unnamed).
	pub(super) fn scene_camera_labels(&self) -> Vec<String> {
		self
			.content
			.view()
			.asset
			.scene()
			.cameras
			.iter()
			.enumerate()
			.map(|(index, cam)| {
				if cam.name.is_empty() {
					format!("Camera {}", index + 1)
				} else {
					cam.name.clone()
				}
			})
			.collect()
	}
	/// Jump the viewport to the scene-authored camera at `index`. The camera's
	/// anchor node may carry animation — this applies the rest/current local
	/// transforms, not a sampled pose.
	pub(super) fn apply_scene_camera(&mut self, index: usize) {
		let view = &mut *self.content.view();
		let scene = view.asset.scene();
		let Some(cam) = scene.cameras.get(index) else {
			return;
		};
		match view.orbit.apply_scene_camera(scene, cam) {
			Ok(()) => view.dirty = true,
			Err(error) => {
				let _ = self.runtime.log(
					crate::LogLevel::Warn,
					crate::LogComponent::UI,
					format!(
						"Viewer: scene camera '{}' could not be applied: {error}",
						cam.name
					),
				);
			}
		}
	}
	pub(super) fn take_grid_toggle(&mut self) -> bool {
		std::mem::take(&mut self.content.view().grid_toggle_pending)
	}
	pub(super) fn is_editor(&self) -> bool {
		matches!(self.content, Content::Workspace(_))
	}

	/// Update the model frame and present it in the open compositor frame.
	///
	/// # Errors
	/// Returns a renderer, workspace, or compositor error.
	pub fn render(&mut self, ui: &mut Ui<'_>, rect: PixelRect, config: &ViewerConfig) -> Result<()> {
		{
			let mut view = self.content.view();
			if !self.is_editor() {
				view.viewport_rect = rect;
			}
			view.config = config.clone();
			if view.last_config_grid != config.show_canvas_grid {
				view.last_config_grid = config.show_canvas_grid;
				view.show_grid = config.show_canvas_grid;
				view.dirty = true;
			}
		}
		self.update_frame()?;
		match &mut self.content {
			Content::Preview(view) => view.borrow().draw_viewport_canvas(ui, rect),
			Content::Workspace(editor) => editor.render(ui, rect),
		}
	}

	/// Release this session's frame and close its renderer.
	///
	/// # Errors
	/// Returns an error if renderer work cannot be completed.
	pub fn close(&mut self) -> Result<()> {
		self.content.view().frame = None;
		self.renderer.close()
	}
}
pub(super) fn is_model_path(path: &Path) -> bool {
	is_usd_path(path)
		|| path
			.extension()
			.is_some_and(|ext| ext.eq_ignore_ascii_case("glb") || ext.eq_ignore_ascii_case("gltf"))
}

/// Whether a path names a USD-family file the editor can save back to.
fn is_usd_path(path: &Path) -> bool {
	path.extension().is_some_and(|ext| {
		ext.eq_ignore_ascii_case("usdz")
			|| ext.eq_ignore_ascii_case("usdc")
			|| ext.eq_ignore_ascii_case("usda")
			|| ext.eq_ignore_ascii_case("usd")
	})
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
		SceneDisplayMode::BaseColor,
		None,
	)?;
	model.content.view().playback.set_playing(false);
	let ui = Ui::init_with_style(runtime, width, height, UiStyle::viewer_dark());
	let pixels = ui.and_then(|mut ui| {
		let full = PixelRect::new(0, 0, width, height);
		ui.begin_frame(16.0);
		let composed = model.content.view().draw_viewport_canvas(&mut ui, full);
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

/// Metric grid minor spacing: one grid unit is 10 cm, majors land on meters.
pub(crate) const GRID_MINOR_METERS: f32 = 0.1;
/// Solid grid radius: 10 majors (1 m each) — 20 m of fully opaque grid.
pub(crate) const GRID_SOLID_METERS: f32 = 10.0;
/// The radial fade runs 5 majors past the solid region (10 m → 15 m).
pub(crate) const GRID_FADE_METERS: f32 = 5.0;
/// The quad extends 5 m beyond the fade so the gradient fully resolves
/// inside the sheet — no clipped tail at the geometry edge.
pub(crate) const GRID_MARGIN_METERS: f32 = 5.0;

/// The fixed metric ground grid: world-origin (`Y = 0`, `XZ = (0, 0)`),
/// 10 cm minors, 1 m majors, fully opaque across a 10 m radius and fading
/// to transparent over the next 5 m. The scale never moves with the scene
/// so the grid is a readable metric ruler regardless of model size.
fn metric_grid() -> SceneGridConfig {
	SceneGridConfig {
		plane_y: 0.0,
		extent: GRID_SOLID_METERS + GRID_FADE_METERS + GRID_MARGIN_METERS,
		spacing: GRID_MINOR_METERS,
		fade_inner: GRID_SOLID_METERS,
		fade_outer: GRID_SOLID_METERS + GRID_FADE_METERS,
		major_every: 10,
		..SceneGridConfig::default()
	}
}

pub struct SceneNodeInfo {
	pub parent: Option<usize>,
	pub depth: i32,
	pub bounds: Option<Aabb>,
	pub has_children: bool,
}

/// Maximum summed pointer distance for a press-release pair to count as a
/// selection click rather than the start of a camera drag.
const CLICK_DRAG_MAX: f32 = 4.0;

/// Duration in seconds for smooth Navigation Cube camera snap/home/roll animations.
const NAVIGATION_CUBE_ANIM_SECS: f32 = 0.22;

pub fn scene_node_info(scene: &Scene) -> Vec<SceneNodeInfo> {
	let meshes: HashMap<_, _> = scene
		.meshes
		.iter()
		.map(|mesh| (mesh.id, mesh.data.bounds))
		.collect();
	let mut indices = HashMap::new();
	let mut worlds = Vec::with_capacity(scene.nodes.len());
	let mut rows: Vec<SceneNodeInfo> = Vec::with_capacity(scene.nodes.len());
	// The importer emits parents before their descendants.
	for (index, node) in scene.nodes.iter().enumerate() {
		let parent = indices.get(&node.parent).copied();
		let world = node.local_transform.get_matrix()
			* parent.map_or_else(Mat4::identity, |parent: usize| worlds[parent]);
		let bounds = meshes
			.get(&node.mesh)
			.map(|bounds| bounds.transformed(world));
		let depth = parent.map_or(0, |parent| rows[parent].depth + 1);
		if let Some(parent) = parent {
			rows[parent].has_children = true;
		}
		rows.push(SceneNodeInfo {
			parent,
			depth,
			bounds,
			has_children: false,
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

fn expand(bounds: &mut Option<Aabb>, other: Aabb) {
	bounds.get_or_insert(other).expand(other);
}

/// Namespace prefix for an imported model file: the stem normalized to a
/// namespace path (`"import"` when the stem yields no valid segment).
fn import_namespace_stem(path: &Path) -> String {
	let cleaned: String = path
		.file_stem()
		.map(|s| s.to_string_lossy().into_owned())
		.unwrap_or_default()
		.chars()
		.map(|c| {
			if c.is_ascii_alphanumeric() || c == '_' {
				c
			} else {
				'_'
			}
		})
		.collect();
	match crate::render::normalize_namespace(&cleaned) {
		Ok(ns) if !ns.is_empty() => ns,
		_ => "import".to_owned(),
	}
}

fn has_visible_geometry(scene: &Scene, parents: &[Option<usize>]) -> bool {
	let mut inherited = Vec::with_capacity(parents.len());
	for (node, parent) in scene.nodes.iter().zip(parents) {
		let visible = node.visible && parent.is_none_or(|parent| inherited[parent]);
		if visible && node.mesh.0 != 0 {
			return true;
		}
		inherited.push(visible);
	}
	false
}

fn highlight_subtrees(parents: &[Option<usize>], roots: &[usize]) -> Vec<usize> {
	if roots.is_empty() {
		return Vec::new();
	}
	let mut marked = vec![false; parents.len()];
	for &root in roots {
		if let Some(entry) = marked.get_mut(root) {
			*entry = true;
		}
	}
	// Uploaded model scenes store parents before their descendants.
	for (index, parent) in parents.iter().enumerate() {
		let inherited = parent.is_some_and(|parent| marked[parent]);
		marked[index] |= inherited;
	}
	marked
		.into_iter()
		.enumerate()
		.filter_map(|(index, marked)| marked.then_some(index))
		.collect()
}
