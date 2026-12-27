//! Headless render-to-texture session with an explicit bounded target ring.
//!
//! Frame sources include:
//! - `begin_frame(texture)` — deep-copies a packed Texture (always available).
//! - `begin_frame_mesh(mesh, camera)` — vertex-color lit draw call.
//! - `begin_frame_flat_color(mesh, camera, material)` — solid-color draw call.
//! - `begin_frame_unlit(mesh, camera, material)` — textured unlit draw call.
//! - `begin_frame_scene(scene, camera)` — material-dispatched scene draw
//!   (Surface PBR; requires graphics path and non-empty scene).
//! - `begin_frame_glb(scene, camera)` — static GLB base-color inspection.
//!
//! `submit_frame` returns a [`RenderFrame`] carrying the color `Texture` and
//! exact producer `Event` for every path.
//!
//! Donor: `oa::Renderer` (`oacpp/source/cpp/include/oa/render/renderer.h`).

use std::{
	cell::RefCell,
	rc::{Rc, Weak},
};

use crate::{Error, Event, Result, Runtime};

use super::Texture;

#[cfg(feature = "viewer")]
#[cfg(test)]
#[path = "../../../../test/rs/lib/render/retained_scene_unit.rs"]
mod retained_scene_tests;

mod begin;
mod config;
mod frame;
pub(crate) mod gi;
mod lights;
mod packet;
mod push;
mod scene_frame;
mod shadow_cascade;
mod slots;
mod state;
mod submit;

pub use config::{
	CanvasGridFrame, DepthOfFieldFocusMode, RendererConfig, SceneGridConfig, ScenePostConfig,
	ShadowMapResolution, StudioLighting, ToneMappingMode,
};
pub(crate) use config::{DARK_GRID_AXIS, DARK_GRID_MAJOR, DARK_GRID_MINOR};
pub(crate) use packet::{SceneOverlayPayload, ScenePreview, SceneSelectionHighlight};
pub(crate) use push::build_scene_grid_push;

pub(crate) use lights::*;
pub(crate) use packet::*;
pub(crate) use push::*;
pub(crate) use slots::*;
pub(crate) use state::*;

// ── Public types ──────────────────────────────────────────────────────────────

/// Runtime-borrowing headless render-to-texture session.
///
/// Admits multiple frame sources through the same slot-ring lifecycle.
/// `submit_frame` returns a [`RenderFrame`] carrying the color `Texture` and
/// exact producer `Event`.
pub struct Renderer<'runtime> {
	runtime: &'runtime Runtime,
	config: RendererConfig,
	max_shadow_extent: u32,
	state: Rc<RefCell<RendererState>>,
}

/// Generation-safe lease for one submitted headless target.
#[must_use]
pub struct RenderFrame {
	slot: usize,
	generation: u64,
	texture: Texture,
	producer: Event,
	/// True when the slot has a graphics render target (not a buffer blit).
	is_graphics: bool,
	/// True when the GPU instanced 3D overlay pass rendered into this frame.
	has_gpu_overlay: bool,
	state: Weak<RefCell<RendererState>>,
	released: bool,
}

// ── Config validation ─────────────────────────────────────────────────────────

fn validate_config(config: &RendererConfig) -> Result<()> {
	if config.width == 0
		|| config.height == 0
		|| config.target_slot_count == 0
		|| config.target_slot_count > 4
	{
		return Err(Error::invalid_argument(
			"render::RendererConfig requires non-zero extent and 1–4 target slots",
		));
	}
	if !config
		.clear_color
		.to_array()
		.iter()
		.all(|v| v.is_finite() && (0.0..=1.0).contains(v))
	{
		return Err(Error::invalid_argument(
			"render::RendererConfig clear_color must be finite values in [0, 1]",
		));
	}
	if !config.light_direction.iter().all(|v| v.is_finite())
		|| !config.ambient.is_finite()
		|| !(0.0..=1.0).contains(&config.ambient)
	{
		return Err(Error::invalid_argument(
			"render::RendererConfig light_direction must be finite; ambient must be in [0, 1]",
		));
	}
	if config.max_materials_per_scene == 0 || config.max_materials_per_scene > 1024 {
		return Err(Error::invalid_argument(
			"render::RendererConfig max_materials_per_scene must be in [1, 1024]",
		));
	}
	Ok(())
}
