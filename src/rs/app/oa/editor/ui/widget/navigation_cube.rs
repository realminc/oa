//! 26-zone divided Navigation Cube viewport orientation gizmo.
//!
//! Geometry is an unbeveled sharp unit cube (`±0.5`) whose 6 square faces are
//! each subdivided into a 3×3 grid at `±0.34375` (56 unique vertices, 54 planar
//! quads; 25% wider corner/edge cut strips than `0.125` so divisions hug the
//! face typography and corners are effortless to click) grouped into 26
//! clickable orientation zones:
//! - 6 cardinal **Face** zones (1 center quad each)
//! - 12 **Edge** zones (2 adjacent border strip quads meeting at that edge)
//! - 8 **Corner** zones (3 mutually perpendicular corner square quads meeting at that corner)
//!
//! Drawn directly through the native ImGui `DrawList` in the top-right corner
//! of the 3D viewport with:
//! - Anti-aliased shaded polygons + unified multi-quad per-zone hover highlight
//! - 3D perspective-projected face labels (`FRONT`, `BACK`, `LEFT`, `RIGHT`, `TOP`, `BOTTOM`)
//! - Smooth idle-to-hover opacity fade
//! - Click-to-snap (26 orientations) and drag-to-orbit directly on the cube
//! - Projected `N / E / S / W` compass ring (drag-to-spin around world Y)
//! - Home button (smooth animated reset)
//! - 90° CCW/CW roll arrows when aligned with a cardinal face
//! - Perspective / Orthographic toggle pill (also triggered on right-click)

use std::time::Instant;

use crate::editor::tool::{ModelCameraOverlay, ModelOverlayView};
use oa::{
	InputEvent, InputEventKind,
	render::{Camera, CameraProjection},
	ui::{
		PixelRect,
		imgui::{Font, Frame, Rect, RoundCorners, hex_rgba},
	},
	viewer::viewport_mode::ViewportCameraAction,
	vlm::Vec3,
};

#[cfg(test)]
#[path = "../../../../../../../test/rs/app/oa/editor/ui/widget/test_navigation_cube.rs"]
mod tests;

/// Outer half-extent of the cube (`±0.5`).
const OUTER: f32 = 0.5;
/// Inner 3×3 cut coordinate on each face (`±0.34375`, i.e. `0.15625` border strips, +25% over `0.125`).
const INNER: f32 = 0.34375;
/// Subtle perspective camera distance for the gizmo foreshortening.
const GIZMO_PERSP_DIST: f32 = 3.8;
/// Idle opacity when cursor is away from the Navigation Cube.
const IDLE_ALPHA: f32 = 0.75;
/// Minimum drag movement in pixels before a press becomes a drag gesture.
const DRAG_THRESHOLD: f32 = 4.0;
/// Compass ring radius in cube-local units.
const COMPASS_RADIUS: f32 = 0.78;
/// Compass ring Y plane in cube-local units (just beneath the cube).
const COMPASS_Y: f32 = -0.66;

/// Classification of one of the 26 clickable Navigation Cube facets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ZoneKind {
	Face,
	Edge,
	Corner,
}

/// One planar quad sub-face on one of the 6 outer faces of the divided cube.
#[derive(Clone, Debug)]
pub(crate) struct CubeFacet {
	/// Unit outward face normal (`±X`, `±Y`, or `±Z`).
	pub(crate) normal: Vec3,
	/// 4 world-space vertices ordered CCW around `normal`.
	pub(crate) vertices: [Vec3; 4],
}

/// Static definition of one of the 26 Navigation Cube zones.
#[derive(Clone, Debug)]
pub(crate) struct CubeZone {
	/// Discrete orientation key `[nx, ny, nz]` with entries in `{-1, 0, 1}`.
	pub(crate) dir: [i8; 3],
	pub(crate) kind: ZoneKind,
	/// Unit direction vector of this zone (`normalize(dir)`).
	pub(crate) normal: Vec3,
	/// Constituent planar quad facets (1 for Face, 2 for Edge, 3 for Corner).
	pub(crate) facets: Vec<CubeFacet>,
	/// Optional face label and tangent basis `(right, up)` for the 6 main faces.
	pub(crate) label: Option<(&'static str, Vec3, Vec3)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PressTarget {
	Cube,
	Compass,
	Home,
	RollCcw,
	RollCw,
	Projection,
	RightClick,
}

#[derive(Clone, Copy, Debug)]
struct ActivePress {
	target: PressTarget,
	button: i32,
	start: [f32; 2],
	last: [f32; 2],
	dragged: bool,
}

/// Screen-space geometry of the Navigation Cube widget for the current frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NavigationCubeLayout {
	pub(crate) bounds: Rect,
	pub(crate) center: [f32; 2],
	/// Pixels per unit in cube-local space (at `z = 0`).
	pub(crate) px_per_unit: f32,
	pub(crate) home_rect: Rect,
	pub(crate) roll_ccw_rect: Rect,
	pub(crate) roll_cw_rect: Rect,
	pub(crate) proj_rect: Rect,
	pub(crate) scale: f32,
}

impl NavigationCubeLayout {
	pub(crate) fn compute(
		viewport: PixelRect,
		toolbar_right_x: i32,
		toolbar_bottom_y: i32,
		scale: f32,
	) -> Option<Self> {
		let min_w = (156.0 * scale).round() as u32;
		let min_h = (156.0 * scale).round() as u32;
		if viewport.w < min_w || viewport.h < min_h {
			return None;
		}
		let px_per_unit = 50.0 * scale;
		let margin = 4.0 * scale;
		let widget_w = 114.0 * scale;
		let widget_h = 122.0 * scale;
		let x1 = viewport.x as f32 + viewport.w as f32 - margin;
		let x0 = x1 - widget_w;
		// Keep top padding equal to right padding whenever the toolbar clears the
		// cube horizontally; drop cleanly below the toolbar only on narrow panes.
		let y0 = if toolbar_right_x as f32 + 6.0 * scale <= x0 {
			viewport.y as f32 + margin
		} else {
			(toolbar_bottom_y as f32 + margin).max(viewport.y as f32 + margin)
		};
		let y1 = y0 + widget_h;
		if x0 < viewport.x as f32 + margin || y1 > viewport.y as f32 + viewport.h as f32 - margin {
			return None;
		}
		let center = [x0 + widget_w * 0.5, y0 + 46.0 * scale];
		let btn = 18.0 * scale;
		let home_rect = Rect::new(
			[x0 + 4.0 * scale, y0 + 4.0 * scale],
			[x0 + 4.0 * scale + btn, y0 + 4.0 * scale + btn],
		);
		let roll_cw_rect = Rect::new(
			[x1 - 4.0 * scale - btn, y0 + 4.0 * scale],
			[x1 - 4.0 * scale, y0 + 4.0 * scale + btn],
		);
		let roll_ccw_rect = Rect::new(
			[roll_cw_rect.min()[0] - btn - 3.0 * scale, y0 + 4.0 * scale],
			[roll_cw_rect.min()[0] - 3.0 * scale, y0 + 4.0 * scale + btn],
		);
		let proj_w = 46.0 * scale;
		let proj_h = 16.0 * scale;
		let proj_rect = Rect::new(
			[center[0] - proj_w * 0.5, y1 - proj_h - 2.0 * scale],
			[center[0] + proj_w * 0.5, y1 - 2.0 * scale],
		);
		Some(Self {
			bounds: Rect::new([x0, y0], [x1, y1]),
			center,
			px_per_unit,
			home_rect,
			roll_ccw_rect,
			roll_cw_rect,
			proj_rect,
			scale,
		})
	}
}

/// Camera orientation snapshot used to project the Navigation Cube independently of
/// world translation or zoom.
#[derive(Clone, Copy, Debug)]
struct ViewBasis {
	right: Vec3,
	up: Vec3,
	/// Unit vector pointing from scene toward camera (`-camera.forward()`).
	back: Vec3,
	ortho: bool,
}

impl ViewBasis {
	fn from_camera(camera: &Camera) -> Self {
		let tr = camera.transform();
		Self {
			right: tr.right(),
			up: tr.up(),
			back: -tr.forward(),
			ortho: camera.projection() == CameraProjection::Orthographic,
		}
	}

	fn project(&self, p: Vec3, layout: &NavigationCubeLayout) -> ([f32; 2], f32) {
		let vx = p.dot(self.right);
		let vy = p.dot(self.up);
		let vz = p.dot(self.back);
		let factor = if self.ortho {
			1.0
		} else {
			GIZMO_PERSP_DIST / (GIZMO_PERSP_DIST - vz).max(0.5)
		};
		let sx = layout.center[0] + vx * factor * layout.px_per_unit;
		let sy = layout.center[1] - vy * factor * layout.px_per_unit;
		([sx, sy], vz)
	}

	/// True when the camera is nearly aligned (`~12°`) with any of the 6 cardinal
	/// faces, showing the 90° roll arrows.
	fn aligned_with_cardinal_face(&self) -> bool {
		self
			.back
			.x
			.abs()
			.max(self.back.y.abs())
			.max(self.back.z.abs())
			> 0.978
	}
}

/// Interactive state for the viewport's Navigation Cube gizmo.
pub(super) struct NavigationCube {
	zones: Vec<CubeZone>,
	layout: Option<NavigationCubeLayout>,
	last_basis: Option<ViewBasis>,
	pointer: [f32; 2],
	hover_alpha: f32,
	last_tick: Option<Instant>,
	press: Option<ActivePress>,
	pending_actions: Vec<ViewportCameraAction>,
}

impl NavigationCube {
	pub(super) fn new() -> Self {
		Self {
			zones: build_divided_cube_zones(),
			layout: None,
			last_basis: None,
			pointer: [f32::NEG_INFINITY; 2],
			hover_alpha: IDLE_ALPHA,
			last_tick: None,
			press: None,
			pending_actions: Vec::new(),
		}
	}
}

impl ModelCameraOverlay for NavigationCube {
	fn owns_press(&self) -> bool {
		self.press.is_some()
	}

	fn blocks_pointer(&self, position: [f32; 2]) -> bool {
		self
			.layout
			.is_some_and(|layout| layout.bounds.contains(position))
	}

	fn cancel(&mut self) {
		self.press = None;
		self.pointer = [f32::NEG_INFINITY; 2];
	}

	fn drain_actions(&mut self) -> Vec<ViewportCameraAction> {
		std::mem::take(&mut self.pending_actions)
	}

	/// Update pointer hover state and drive drag gestures when the Navigation Cube
	/// owns the active press.
	fn update_pointer(&mut self, event: &InputEvent, permit: bool) {
		match event.kind {
			InputEventKind::WindowBlur => self.cancel(),
			InputEventKind::MouseLeave => {
				self.pointer = [f32::NEG_INFINITY; 2];
			}
			InputEventKind::MouseMove => {
				let pos = if permit || self.press.is_some() {
					[event.mouse_x, event.mouse_y]
				} else {
					[f32::NEG_INFINITY; 2]
				};
				self.pointer = pos;
				if let Some(mut press) = self.press {
					let dx = pos[0] - press.last[0];
					let dy = pos[1] - press.last[1];
					press.last = pos;
					let total = (pos[0] - press.start[0]).hypot(pos[1] - press.start[1]);
					if total >= DRAG_THRESHOLD {
						press.dragged = true;
					}
					self.press = Some(press);
					if press.dragged && dx.is_finite() && dy.is_finite() {
						match press.target {
							PressTarget::Cube => {
								self
									.pending_actions
									.push(ViewportCameraAction::DragOrbit { dx, dy });
							}
							PressTarget::Compass => {
								if let (Some(layout), Some(basis)) = (self.layout, self.last_basis) {
									let delta_yaw =
										compass_drag_yaw_deg(&basis, &layout, [pos[0] - dx, pos[1] - dy], pos);
									if delta_yaw.abs() > 1e-4 {
										self
											.pending_actions
											.push(ViewportCameraAction::DragCompass(delta_yaw));
									}
								}
							}
							_ => {}
						}
					}
				}
			}
			_ => {}
		}
	}

	/// Claim button press/release events inside the Navigation Cube footprint.
	fn route_button(&mut self, event: &InputEvent, permit: bool) -> bool {
		let pos = [event.mouse_x, event.mouse_y];
		match event.kind {
			InputEventKind::MouseDown if self.press.is_some() => true,
			InputEventKind::MouseScroll if self.press.is_some() => true,
			InputEventKind::MouseDown if permit => {
				let Some(layout) = self.layout else {
					return false;
				};
				if !layout.bounds.contains(pos) {
					return false;
				}
				self.pointer = pos;
				if event.button == 3 {
					self.press = Some(ActivePress {
						target: PressTarget::RightClick,
						button: 3,
						start: pos,
						last: pos,
						dragged: false,
					});
					return true;
				}
				if event.button != 1 {
					return false;
				}
				let target = self.hit_target(pos, &layout);
				let Some(target) = target else {
					return false;
				};
				self.press = Some(ActivePress {
					target,
					button: 1,
					start: pos,
					last: pos,
					dragged: false,
				});
				true
			}
			InputEventKind::MouseUp => {
				let Some(press) = self.press else {
					return false;
				};
				if press.button != event.button {
					return true;
				}
				self.press = None;
				self.pointer = pos;
				if !press.dragged
					&& let Some(layout) = self.layout
				{
					match press.target {
						PressTarget::Home if layout.home_rect.contains(pos) => {
							self.pending_actions.push(ViewportCameraAction::Home);
						}
						PressTarget::RollCcw if layout.roll_ccw_rect.contains(pos) => {
							self.pending_actions.push(ViewportCameraAction::Roll(-90.0));
						}
						PressTarget::RollCw if layout.roll_cw_rect.contains(pos) => {
							self.pending_actions.push(ViewportCameraAction::Roll(90.0));
						}
						PressTarget::Projection if layout.proj_rect.contains(pos) => {
							self
								.pending_actions
								.push(ViewportCameraAction::ToggleProjection);
						}
						PressTarget::RightClick if layout.bounds.contains(pos) => {
							self
								.pending_actions
								.push(ViewportCameraAction::ToggleProjection);
						}
						PressTarget::Cube => {
							if let Some(basis) = self.last_basis
								&& let Some(zone_idx) = self.hit_cube_zone(pos, &basis, &layout)
							{
								self
									.pending_actions
									.push(ViewportCameraAction::Snap(self.zones[zone_idx].dir));
							}
						}
						PressTarget::Compass => {
							if let Some(basis) = self.last_basis
								&& let Some(dir) = hit_compass_cardinal(pos, &basis, &layout)
							{
								self.pending_actions.push(ViewportCameraAction::Snap(dir));
							}
						}
						_ => {}
					}
				}
				true
			}
			_ => false,
		}
	}

	/// Draw the Navigation Cube, compass ring, Home icon, roll arrows, and
	/// projection badge into the current ImGui `Frame`.
	fn draw(
		&mut self,
		view: ModelOverlayView<'_>,
		frame: &mut Frame<'_>,
		font: &Font,
		font_size: f32,
	) {
		let ModelOverlayView {
			camera,
			rect,
			toolbar_edge: [right, bottom],
			scale,
		} = view;
		let layout = NavigationCubeLayout::compute(rect, right, bottom, scale);
		self.layout = layout;
		let Some(layout) = layout else {
			return;
		};
		let basis = ViewBasis::from_camera(camera);
		self.last_basis = Some(basis);

		// Smooth hover opacity animation (~120 ms fade-in, ~240 ms fade-out).
		let now = Instant::now();
		let dt = self.last_tick.map_or(0.016, |prev| {
			now
				.saturating_duration_since(prev)
				.as_secs_f32()
				.clamp(0.0, 0.1)
		});
		self.last_tick = Some(now);
		let hovered_widget = self.press.is_some() || layout.bounds.contains(self.pointer);
		let target_alpha = if hovered_widget { 1.0 } else { IDLE_ALPHA };
		let rate = if hovered_widget { 9.0 } else { 4.5 };
		self.hover_alpha += (target_alpha - self.hover_alpha) * (1.0 - (-rate * dt).exp());
		if (self.hover_alpha - target_alpha).abs() < 0.005 {
			self.hover_alpha = target_alpha;
		}
		let alpha = self.hover_alpha;
		let aux_alpha = ((alpha - IDLE_ALPHA) / (1.0 - IDLE_ALPHA)).clamp(0.0, 1.0);

		let show_roll = basis.aligned_with_cardinal_face();
		let hovered_target = if self.press.is_some() {
			self.press.map(|p| p.target)
		} else if layout.bounds.contains(self.pointer) {
			self.hit_target(self.pointer, &layout)
		} else {
			None
		};
		let hovered_zone = if matches!(hovered_target, Some(PressTarget::Cube))
			&& !self.press.is_some_and(|p| p.dragged)
		{
			self.hit_cube_zone(self.pointer, &basis, &layout)
		} else {
			None
		};

		// 1. Compass ring underneath the cube (`N / E / S / W`).
		draw_compass(
			frame,
			&basis,
			&layout,
			font,
			font_size,
			alpha,
			matches!(hovered_target, Some(PressTarget::Compass)),
		);

		// 2. Project, cull, painter-sort, and draw all visible cube facets (54 quads -> 26 zones).
		struct VisibleFacet {
			zone_idx: usize,
			facet_idx: usize,
			depth: f32,
			pts: [[f32; 2]; 4],
		}
		let mut visible: Vec<VisibleFacet> = Vec::with_capacity(27);
		for (zone_idx, zone) in self.zones.iter().enumerate() {
			for (facet_idx, facet) in zone.facets.iter().enumerate() {
				let mut pts = [[0.0_f32; 2]; 4];
				let mut depth_sum = 0.0_f32;
				for (slot, &v) in pts.iter_mut().zip(&facet.vertices) {
					let (p2, vz) = basis.project(v, &layout);
					*slot = p2;
					depth_sum += vz;
				}
				// 3D CCW projects to 2D CCW in Y-down screen space (signed_area < 0)
				// when front-facing; reverse to 2D CW for ImGui's outward AA fringe.
				if signed_area_2d(&pts) < -0.25 {
					pts.reverse();
					visible.push(VisibleFacet {
						zone_idx,
						facet_idx,
						depth: depth_sum * 0.25,
						pts,
					});
				}
			}
		}
		// Back-to-front sort (smallest camera-space Z first).
		visible.sort_by(|a, b| a.depth.total_cmp(&b.depth));

		let light_dir = Vec3 {
			x: 0.26,
			y: 0.58,
			z: 0.77,
		}
		.try_normalized()
		.unwrap_or(Vec3 {
			x: 0.0,
			y: 0.0,
			z: 1.0,
		});
		let outer_border_col = with_alpha(hex_rgba(0x1417_1DFF), (alpha * 0.94).clamp(0.0, 1.0));
		let cut_seam_col = with_alpha(hex_rgba(0x181C_24FF), (alpha * 0.44).clamp(0.0, 1.0));
		let hover_border = with_alpha(hex_rgba(0x88BA_FFFF), alpha);
		let edge_thickness = (1.05 * scale).max(1.0);
		let seam_thickness = (0.85 * scale).max(0.85);

		// Pass A: filled quads + subtle internal 3×3 cut seams.
		for vf in &visible {
			let zone = &self.zones[vf.zone_idx];
			let facet = &zone.facets[vf.facet_idx];
			let is_hovered = hovered_zone == Some(vf.zone_idx);
			let cam_n = Vec3 {
				x: facet.normal.dot(basis.right),
				y: facet.normal.dot(basis.up),
				z: facet.normal.dot(basis.back),
			};
			let shade = (cam_n.dot(light_dir) * 0.5 + 0.5).clamp(0.0, 1.0);
			let fill = if is_hovered {
				// Preserve subtle directional shading across multi-face edge/corner zones
				// so the 3D corner crease stays legible while all sub-quads highlight together.
				let k = 0.78 + 0.24 * shade;
				let r = (58.0 * k).round().clamp(0.0, 255.0) as u8;
				let g = (127.0 * k).round().clamp(0.0, 255.0) as u8;
				let b = (224.0 * k).round().clamp(0.0, 255.0) as u8;
				rgba_u8(r, g, b, (alpha * 255.0).round() as u8)
			} else {
				let (lo, hi) = match zone.kind {
					ZoneKind::Face => (56.0_f32, 98.0_f32),
					ZoneKind::Edge => (48.0_f32, 84.0_f32),
					ZoneKind::Corner => (44.0_f32, 78.0_f32),
				};
				let v = (lo + (hi - lo) * shade).round() as u8;
				let r = v.saturating_sub(2);
				let g = v;
				let b = v.saturating_add(6);
				rgba_u8(r, g, b, (alpha * 244.0).round() as u8)
			};
			frame.convex_poly_filled(&vf.pts, fill, font.white_texel());
			if !is_hovered {
				frame.polyline(
					&vf.pts,
					cut_seam_col,
					true,
					seam_thickness,
					font.white_texel(),
				);
			}
		}

		// Pass B: crisp outer silhouette & crease edges of the sharp cube.
		for zone in self.zones.iter().filter(|z| z.kind == ZoneKind::Face) {
			let n = zone.normal;
			let Some((_, right, up)) = zone.label else {
				continue;
			};
			let mut corners = [
				basis
					.project(n * OUTER - right * OUTER - up * OUTER, &layout)
					.0,
				basis
					.project(n * OUTER + right * OUTER - up * OUTER, &layout)
					.0,
				basis
					.project(n * OUTER + right * OUTER + up * OUTER, &layout)
					.0,
				basis
					.project(n * OUTER - right * OUTER + up * OUTER, &layout)
					.0,
			];
			if signed_area_2d(&corners) < -0.25 {
				corners.reverse();
				frame.polyline(
					&corners,
					outer_border_col,
					true,
					edge_thickness,
					font.white_texel(),
				);
			}
		}

		// Pass C: hovered zone highlight border drawn cleanly on top of seams/creases.
		if let Some(hz) = hovered_zone {
			for vf in visible.iter().filter(|vf| vf.zone_idx == hz) {
				frame.polyline(
					&vf.pts,
					hover_border,
					true,
					edge_thickness * 1.25,
					font.white_texel(),
				);
			}
		}

		// Pass D: 3D perspective-projected text on the 6 cardinal faces.
		for (zone_idx, zone) in self.zones.iter().enumerate() {
			let Some((label, face_right, face_up)) = zone.label else {
				continue;
			};
			let view_dot = zone.normal.dot(basis.back);
			let text_fade = ((view_dot - 0.12) / 0.22).clamp(0.0, 1.0);
			if text_fade > 0.01 {
				let is_hovered = hovered_zone == Some(zone_idx);
				let text_alpha = (alpha * text_fade * 255.0).round() as u8;
				let text_col = if is_hovered {
					rgba_u8(255, 255, 255, text_alpha)
				} else {
					rgba_u8(226, 232, 240, text_alpha)
				};
				let face_center = zone.normal * OUTER;
				let text_w = font.line_width(label, font_size).max(1.0);
				let world_per_px = (0.60 / text_w).min(0.24 / font_size.max(1.0));
				frame.projected_label(label, font, font_size, text_col, |[x, y]| {
					let p3 = face_center + face_right * (x * world_per_px) - face_up * (y * world_per_px);
					basis.project(p3, &layout).0
				});
			}
		}

		// 3. Home button (upper-left, fades in smoothly on hover).
		if aux_alpha > 0.02 {
			draw_home_button(
				frame,
				layout.home_rect,
				font,
				aux_alpha,
				matches!(hovered_target, Some(PressTarget::Home)),
			);
		}

		// 4. 90° Roll arrows (upper-right, visible when aligned with a cardinal face).
		if show_roll && aux_alpha > 0.02 {
			draw_roll_button(
				frame,
				layout.roll_ccw_rect,
				scale,
				font,
				aux_alpha,
				false,
				matches!(hovered_target, Some(PressTarget::RollCcw)),
			);
			draw_roll_button(
				frame,
				layout.roll_cw_rect,
				scale,
				font,
				aux_alpha,
				true,
				matches!(hovered_target, Some(PressTarget::RollCw)),
			);
		}

		// 5. Perspective / Orthographic pill beneath the compass.
		// Keep subtly visible when Orthographic is active so projection mode is
		// always obvious; otherwise fade in cleanly on hover.
		let proj_alpha = if basis.ortho {
			alpha.max(0.75)
		} else {
			aux_alpha
		};
		if proj_alpha > 0.02 {
			let hovered = matches!(hovered_target, Some(PressTarget::Projection));
			let bg = if hovered {
				with_alpha(hex_rgba(0x3A7F_E0FF), proj_alpha)
			} else if basis.ortho {
				with_alpha(hex_rgba(0x2A4F_7EFF), proj_alpha * 0.90)
			} else {
				with_alpha(hex_rgba(0x1E23_2BFF), proj_alpha * 0.85)
			};
			let fg = with_alpha(hex_rgba(0xE8EE_F5FF), proj_alpha);
			frame.rect_filled_rounded(
				layout.proj_rect,
				bg,
				0.0,
				RoundCorners::NONE,
				font.white_texel(),
			);
			let label = if basis.ortho { "Ortho" } else { "Persp" };
			frame.label(
				label,
				font,
				font_size * 0.85,
				layout.proj_rect,
				[0.5; 2],
				fg,
			);
		}
	}
}

impl NavigationCube {
	fn hit_target(&self, pos: [f32; 2], layout: &NavigationCubeLayout) -> Option<PressTarget> {
		if layout.home_rect.contains(pos) {
			return Some(PressTarget::Home);
		}
		if self
			.last_basis
			.is_some_and(|b| b.aligned_with_cardinal_face())
		{
			if layout.roll_ccw_rect.contains(pos) {
				return Some(PressTarget::RollCcw);
			}
			if layout.roll_cw_rect.contains(pos) {
				return Some(PressTarget::RollCw);
			}
		}
		if layout.proj_rect.contains(pos) {
			return Some(PressTarget::Projection);
		}
		if let Some(basis) = self.last_basis {
			if self.hit_cube_zone(pos, &basis, layout).is_some() {
				return Some(PressTarget::Cube);
			}
			if hit_compass_ring(pos, &basis, layout) {
				return Some(PressTarget::Compass);
			}
		}
		None
	}

	fn hit_cube_zone(
		&self,
		pos: [f32; 2],
		basis: &ViewBasis,
		layout: &NavigationCubeLayout,
	) -> Option<usize> {
		let mut best: Option<(usize, f32)> = None;
		for (idx, zone) in self.zones.iter().enumerate() {
			for facet in &zone.facets {
				let mut pts = [[0.0_f32; 2]; 4];
				let mut depth_sum = 0.0_f32;
				for (slot, &v) in pts.iter_mut().zip(&facet.vertices) {
					let (p2, vz) = basis.project(v, layout);
					*slot = p2;
					depth_sum += vz;
				}
				if signed_area_2d(&pts) < -0.25 {
					pts.reverse();
					if point_in_convex_cw(pos, &pts) {
						let avg_z = depth_sum * 0.25;
						if best.is_none_or(|(_, prev_z)| avg_z > prev_z) {
							best = Some((idx, avg_z));
						}
					}
				}
			}
		}
		best.map(|(idx, _)| idx)
	}
}

// ── Geometry generation (56-vertex / 54-quad / 26-zone divided cube) ──────────

pub(crate) fn build_divided_cube_zones() -> Vec<CubeZone> {
	use std::collections::BTreeMap;

	type FaceSpec = ([i8; 3], &'static str, [i8; 3], [i8; 3]);
	let faces: [FaceSpec; 6] = [
		([0, 0, 1], "FRONT", [1, 0, 0], [0, 1, 0]),
		([0, 0, -1], "BACK", [-1, 0, 0], [0, 1, 0]),
		([1, 0, 0], "RIGHT", [0, 0, -1], [0, 1, 0]),
		([-1, 0, 0], "LEFT", [0, 0, 1], [0, 1, 0]),
		([0, 1, 0], "TOP", [1, 0, 0], [0, 0, -1]),
		([0, -1, 0], "BOTTOM", [1, 0, 0], [0, 0, 1]),
	];
	let to_vec3 = |d: [i8; 3]| Vec3 {
		x: d[0] as f32,
		y: d[1] as f32,
		z: d[2] as f32,
	};
	let bands: [(i8, f32, f32); 3] = [(-1, -OUTER, -INNER), (0, -INNER, INNER), (1, INNER, OUTER)];

	let mut facets_by_dir: BTreeMap<[i8; 3], Vec<CubeFacet>> = BTreeMap::new();
	let mut labels_by_dir: BTreeMap<[i8; 3], (&'static str, Vec3, Vec3)> = BTreeMap::new();

	for (face_dir, label, right_dir, up_dir) in faces {
		let normal = to_vec3(face_dir);
		let right = to_vec3(right_dir);
		let up = to_vec3(up_dir);
		labels_by_dir.insert(face_dir, (label, right, up));

		for &(su, u0, u1) in &bands {
			for &(sv, v0, v1) in &bands {
				let dir = [
					face_dir[0] + right_dir[0] * su + up_dir[0] * sv,
					face_dir[1] + right_dir[1] * su + up_dir[1] * sv,
					face_dir[2] + right_dir[2] * su + up_dir[2] * sv,
				];
				// `right × up == normal`, so `(u0,v0) -> (u1,v0) -> (u1,v1) -> (u0,v1)` is CCW around `normal`.
				let vertices = [
					normal * OUTER + right * u0 + up * v0,
					normal * OUTER + right * u1 + up * v0,
					normal * OUTER + right * u1 + up * v1,
					normal * OUTER + right * u0 + up * v1,
				];
				facets_by_dir
					.entry(dir)
					.or_default()
					.push(CubeFacet { normal, vertices });
			}
		}
	}

	let mut zones = Vec::with_capacity(26);
	for (dir, facets) in facets_by_dir {
		let non_zero = dir.iter().filter(|&&c| c != 0).count();
		let kind = match non_zero {
			1 => ZoneKind::Face,
			2 => ZoneKind::Edge,
			_ => ZoneKind::Corner,
		};
		let normal = to_vec3(dir).try_normalized().unwrap_or(Vec3 {
			x: 0.0,
			y: 0.0,
			z: 1.0,
		});
		let label = labels_by_dir.get(&dir).copied();
		zones.push(CubeZone {
			dir,
			kind,
			normal,
			facets,
			label,
		});
	}
	zones
}

// ── Compass ring & auxiliary HUD icons ────────────────────────────────────────

const COMPASS_CARDINALS: [(&str, [i8; 3], Vec3, bool); 4] = [
	(
		"N",
		[0, 0, -1],
		Vec3 {
			x: 0.0,
			y: COMPASS_Y,
			z: -COMPASS_RADIUS,
		},
		true,
	),
	(
		"E",
		[1, 0, 0],
		Vec3 {
			x: COMPASS_RADIUS,
			y: COMPASS_Y,
			z: 0.0,
		},
		false,
	),
	(
		"S",
		[0, 0, 1],
		Vec3 {
			x: 0.0,
			y: COMPASS_Y,
			z: COMPASS_RADIUS,
		},
		false,
	),
	(
		"W",
		[-1, 0, 0],
		Vec3 {
			x: -COMPASS_RADIUS,
			y: COMPASS_Y,
			z: 0.0,
		},
		false,
	),
];

fn draw_compass(
	frame: &mut Frame<'_>,
	basis: &ViewBasis,
	layout: &NavigationCubeLayout,
	font: &Font,
	font_size: f32,
	alpha: f32,
	hovered: bool,
) {
	const SEGMENTS: usize = 36;
	let mut ring = Vec::with_capacity(SEGMENTS);
	for i in 0..SEGMENTS {
		let angle = (i as f32) * std::f32::consts::TAU / (SEGMENTS as f32);
		let (s, c) = angle.sin_cos();
		let p = Vec3 {
			x: c * COMPASS_RADIUS,
			y: COMPASS_Y,
			z: s * COMPASS_RADIUS,
		};
		ring.push(basis.project(p, layout).0);
	}
	let ring_col = if hovered {
		with_alpha(hex_rgba(0x5A9B_F5FF), alpha * 0.90)
	} else {
		with_alpha(hex_rgba(0x9BA6_B5FF), alpha * 0.42)
	};
	frame.polyline(
		&ring,
		ring_col,
		true,
		(if hovered { 1.6 } else { 1.1 } * layout.scale).max(1.0),
		font.white_texel(),
	);

	let label_size = font_size * 0.78;
	let box_half = 8.0 * layout.scale;
	for &(text, _, pos3, is_north) in &COMPASS_CARDINALS {
		let p_outer = Vec3 {
			x: pos3.x * 1.16,
			y: COMPASS_Y,
			z: pos3.z * 1.16,
		};
		let (p2, vz) = basis.project(p_outer, layout);
		let depth_fade = (0.65 + 0.35 * (vz / COMPASS_RADIUS).clamp(-1.0, 1.0)).clamp(0.45, 1.0);
		let col = if is_north {
			with_alpha(hex_rgba(0xEB6B_6BFF), alpha * depth_fade)
		} else {
			with_alpha(hex_rgba(0xCBD4_E0FF), alpha * depth_fade * 0.90)
		};
		let rect = Rect::new(
			[p2[0] - box_half, p2[1] - box_half],
			[p2[0] + box_half, p2[1] + box_half],
		);
		frame.label(text, font, label_size, rect, [0.5; 2], col);
	}
}

fn hit_compass_ring(pos: [f32; 2], basis: &ViewBasis, layout: &NavigationCubeLayout) -> bool {
	if hit_compass_cardinal(pos, basis, layout).is_some() {
		return true;
	}
	const SEGMENTS: usize = 36;
	let tol = 7.0 * layout.scale;
	let tol_sq = tol * tol;
	for i in 0..SEGMENTS {
		let a0 = (i as f32) * std::f32::consts::TAU / (SEGMENTS as f32);
		let a1 = ((i + 1) as f32) * std::f32::consts::TAU / (SEGMENTS as f32);
		let p0 = basis
			.project(
				Vec3 {
					x: a0.cos() * COMPASS_RADIUS,
					y: COMPASS_Y,
					z: a0.sin() * COMPASS_RADIUS,
				},
				layout,
			)
			.0;
		let p1 = basis
			.project(
				Vec3 {
					x: a1.cos() * COMPASS_RADIUS,
					y: COMPASS_Y,
					z: a1.sin() * COMPASS_RADIUS,
				},
				layout,
			)
			.0;
		if dist_point_to_segment_sq(pos, p0, p1) <= tol_sq {
			return true;
		}
	}
	false
}

fn hit_compass_cardinal(
	pos: [f32; 2],
	basis: &ViewBasis,
	layout: &NavigationCubeLayout,
) -> Option<[i8; 3]> {
	let r = 9.0 * layout.scale;
	let r_sq = r * r;
	for &(_, dir, pos3, _) in &COMPASS_CARDINALS {
		let p_outer = Vec3 {
			x: pos3.x * 1.16,
			y: COMPASS_Y,
			z: pos3.z * 1.16,
		};
		let p2 = basis.project(p_outer, layout).0;
		let dx = pos[0] - p2[0];
		let dy = pos[1] - p2[1];
		if dx * dx + dy * dy <= r_sq {
			return Some(dir);
		}
	}
	None
}

fn compass_drag_yaw_deg(
	basis: &ViewBasis,
	layout: &NavigationCubeLayout,
	prev: [f32; 2],
	curr: [f32; 2],
) -> f32 {
	let center = basis
		.project(
			Vec3 {
				x: 0.0,
				y: COMPASS_Y,
				z: 0.0,
			},
			layout,
		)
		.0;
	let dx = curr[0] - prev[0];
	// When viewed nearly edge-on (small Y component), horizontal drag feels best.
	if basis.back.y.abs() < 0.25 {
		return -dx * (180.0 / (90.0 * layout.scale).max(1.0));
	}
	let a0 = (prev[1] - center[1]).atan2(prev[0] - center[0]);
	let a1 = (curr[1] - center[1]).atan2(curr[0] - center[0]);
	let mut delta = a1 - a0;
	if delta > std::f32::consts::PI {
		delta -= std::f32::consts::TAU;
	} else if delta < -std::f32::consts::PI {
		delta += std::f32::consts::TAU;
	}
	let sign = if basis.back.y >= 0.0 { 1.0 } else { -1.0 };
	delta.to_degrees() * sign
}

fn draw_home_button(frame: &mut Frame<'_>, rect: Rect, font: &Font, alpha: f32, hovered: bool) {
	let bg = if hovered {
		with_alpha(hex_rgba(0x3A7F_E0FF), alpha)
	} else {
		with_alpha(hex_rgba(0x1E23_2BFF), alpha * 0.85)
	};
	let fg = with_alpha(hex_rgba(0xEEF2_F7FF), alpha);
	frame.rect_filled_rounded(rect, bg, 0.0, RoundCorners::NONE, font.white_texel());
	let [cx, cy] = rect.center();
	let s = rect.width() * 0.28;
	// Roof triangle (CW in screen space).
	let roof = [
		[cx, cy - s * 1.05],
		[cx + s * 1.15, cy - s * 0.05],
		[cx - s * 1.15, cy - s * 0.05],
	];
	frame.convex_poly_filled(&roof, fg, font.white_texel());
	// House body quad.
	let body = [
		[cx - s * 0.72, cy - s * 0.12],
		[cx + s * 0.72, cy - s * 0.12],
		[cx + s * 0.72, cy + s * 0.95],
		[cx - s * 0.72, cy + s * 0.95],
	];
	frame.convex_poly_filled(&body, fg, font.white_texel());
}

fn draw_roll_button(
	frame: &mut Frame<'_>,
	rect: Rect,
	scale: f32,
	font: &Font,
	alpha: f32,
	clockwise: bool,
	hovered: bool,
) {
	let bg = if hovered {
		with_alpha(hex_rgba(0x3A7F_E0FF), alpha)
	} else {
		with_alpha(hex_rgba(0x1E23_2BFF), alpha * 0.85)
	};
	let fg = with_alpha(hex_rgba(0xEEF2_F7FF), alpha);
	frame.rect_filled_rounded(rect, bg, 0.0, RoundCorners::NONE, font.white_texel());
	let [cx, cy] = rect.center();
	let r = rect.width() * 0.28;
	let mut arc = Vec::with_capacity(9);
	// Draw a 230° circular arc + triangular arrowhead.
	let (start_deg, sweep_deg) = if clockwise {
		(-145.0_f32, 235.0_f32)
	} else {
		(-35.0_f32, -235.0_f32)
	};
	for i in 0..=8 {
		let a = (start_deg + sweep_deg * (i as f32 / 8.0)).to_radians();
		arc.push([cx + a.cos() * r, cy + a.sin() * r]);
	}
	frame.polyline(&arc, fg, false, (1.4 * scale).max(1.0), font.white_texel());
	let tip = *arc.last().unwrap();
	let prev = arc[arc.len() - 2];
	let dx = tip[0] - prev[0];
	let dy = tip[1] - prev[1];
	let len = dx.hypot(dy).max(1e-4);
	let (tx, ty) = (dx / len, dy / len);
	let (nx, ny) = (-ty, tx);
	let head = 3.2 * scale;
	let tri = [
		[tip[0] + tx * head * 0.6, tip[1] + ty * head * 0.6],
		[
			tip[0] - tx * head * 0.8 + nx * head * 0.7,
			tip[1] - ty * head * 0.8 + ny * head * 0.7,
		],
		[
			tip[0] - tx * head * 0.8 - nx * head * 0.7,
			tip[1] - ty * head * 0.8 - ny * head * 0.7,
		],
	];
	let mut tri_cw = tri;
	if signed_area_2d(&tri_cw) < 0.0 {
		tri_cw.swap(1, 2);
	}
	frame.convex_poly_filled(&tri_cw, fg, font.white_texel());
}

// ── 2D geometry & color helpers ───────────────────────────────────────────────

fn signed_area_2d(pts: &[[f32; 2]]) -> f32 {
	if pts.len() < 3 {
		return 0.0;
	}
	let mut sum = 0.0_f32;
	let p0 = pts[0];
	for i in 1..pts.len() - 1 {
		let a = [pts[i][0] - p0[0], pts[i][1] - p0[1]];
		let b = [pts[i + 1][0] - p0[0], pts[i + 1][1] - p0[1]];
		sum += a[0] * b[1] - a[1] * b[0];
	}
	sum * 0.5
}

fn point_in_convex_cw(p: [f32; 2], pts: &[[f32; 2]]) -> bool {
	for i in 0..pts.len() {
		let a = pts[i];
		let b = pts[(i + 1) % pts.len()];
		let cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
		if cross < -1e-4 {
			return false;
		}
	}
	true
}

fn dist_point_to_segment_sq(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
	let ab = [b[0] - a[0], b[1] - a[1]];
	let len_sq = ab[0] * ab[0] + ab[1] * ab[1];
	if len_sq <= 1e-6 {
		let d = [p[0] - a[0], p[1] - a[1]];
		return d[0] * d[0] + d[1] * d[1];
	}
	let t = (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / len_sq).clamp(0.0, 1.0);
	let proj = [a[0] + ab[0] * t, a[1] + ab[1] * t];
	let d = [p[0] - proj[0], p[1] - proj[1]];
	d[0] * d[0] + d[1] * d[1]
}

fn rgba_u8(r: u8, g: u8, b: u8, a: u8) -> u32 {
	u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16) | (u32::from(a) << 24)
}

fn with_alpha(color: u32, factor: f32) -> u32 {
	let a = ((color >> 24) as f32 * factor.clamp(0.0, 1.0)).round() as u32;
	(color & 0x00FF_FFFF) | (a.min(255) << 24)
}
