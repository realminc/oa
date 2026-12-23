//! Interactive 3D Transform Gizmos (Translate, Rotate, Scale) for `oa edit`.
//!
//! Architecture modeled after Maya's tool-context + manipulator container
//! pattern (`moveManip`, `rotateManip`, `squareScaleManip`):
//! - Constant screen-space size regardless of camera distance or projection
//! - Exact ray-axis closest-point and ray-plane intersection math (1:1 tracking)
//! - World-space pivot at the selected node(s)' visual center, converting
//!   deltas cleanly back into each top-level selected node's local transform
//! - Single-step undo/redo snapshot emission on drag completion

use std::collections::HashMap;

use super::{ModelToolEdit, ModelToolView, ModelTransformTool, ViewportTool, viewport_ray};
use oa::{
	Transform,
	render::{Camera, Scene, SceneNodeId},
	ui::{
		PixelRect,
		imgui::{Font, Frame, Rect, RoundCorners, Texel, hex_rgba},
	},
	vlm::{INVERSE_TOLERANCE, Mat4, Quat, Ray, Vec3},
};

#[cfg(test)]
#[path = "../../../../../../test/rs/app/oa/editor/tool/test_transform_gizmo.rs"]
mod tests;

/// Interactive handle on the active 3D gizmo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GizmoHandle {
	AxisX,
	AxisY,
	AxisZ,
	PlaneXY,
	PlaneYZ,
	PlaneXZ,
	/// Outer view-aligned roll ring (Rotate), free screen-plane move (Translate), or uniform scale (Scale).
	Center,
	/// Inner free 3-axis virtual trackball sphere (Rotate).
	Trackball,
}

impl GizmoHandle {
	const fn axis_index(self) -> Option<usize> {
		match self {
			Self::AxisX => Some(0),
			Self::AxisY => Some(1),
			Self::AxisZ => Some(2),
			_ => None,
		}
	}

	const fn plane_axes(self) -> Option<(usize, usize, usize)> {
		match self {
			Self::PlaneXY => Some((0, 1, 2)),
			Self::PlaneYZ => Some((1, 2, 0)),
			Self::PlaneXZ => Some((0, 2, 1)),
			_ => None,
		}
	}
}

/// Snapshot of one top-level selected node captured at drag start.
#[derive(Clone)]
struct GizmoNodeSnapshot {
	index: usize,
	id: SceneNodeId,
	start_local: Transform,
	start_world: Mat4,
	parent_inv: Mat4,
	parent_rot: Quat,
}

impl GizmoNodeSnapshot {
	fn current_transform(&self, scene: &Scene) -> Option<Transform> {
		scene
			.nodes
			.get(self.index)
			.filter(|node| node.id == self.id)
			.map(|node| node.local_transform)
	}
}

/// Computed world frame & screen-space scaling for rendering and hit-testing.
#[derive(Clone, Copy, Debug)]
struct GizmoFrame {
	pivot: Vec3,
	axes: [Vec3; 3],
	/// World-space length matching `GIZMO_SCREEN_RADIUS` logical pixels.
	radius: f32,
	/// Projected screen position of `pivot`.
	screen_pivot: [f32; 2],
	/// Camera-facing octant signs (`±1`) for planar handles so they stay accessible.
	plane_signs: [f32; 3],
}

#[derive(Clone)]
struct ActiveDrag {
	tool: ViewportTool,
	handle: GizmoHandle,
	frame: GizmoFrame,
	nodes: Vec<GizmoNodeSnapshot>,
	start_mouse: [f32; 2],
	last_mouse: [f32; 2],
	/// Initial closest-point parameter along an axis line.
	start_axis_t: f32,
	/// Initial intersection point on a plane (or screen plane).
	start_plane_hit: Vec3,
	/// Rotation tangent basis `(u, w)` perpendicular to rotation axis.
	rot_axis: Vec3,
	rot_u: Vec3,
	rot_w: Vec3,
	rot_last_angle: f32,
	rot_accum_angle: f32,
	rot_start_dir: Vec3,
	/// Accumulated world-space free-trackball rotation quaternion.
	trackball_quat: Quat,
	/// Projected screen radius (in pixels) of the inner rotate sphere.
	trackball_radius_px: f32,
	/// True when viewing a rotate ring nearly edge-on (use 2D tangent fallback).
	rot_edge_on: bool,
	rot_tangent_2d: [f32; 2],
	/// Current live feedback for visual display.
	cur_world_delta: Vec3,
	cur_scale_factors: [f32; 3],
	changed: bool,
}

/// Live state for the viewport's 3D Transform Gizmo.
#[derive(Default)]
pub(super) struct TransformGizmoTool {
	hovered: Option<GizmoHandle>,
	drag: Option<ActiveDrag>,
}

const GIZMO_SCREEN_RADIUS: f32 = 84.0;
const AXIS_HIT_PX: f32 = 10.0;
const RING_HIT_PX: f32 = 9.0;
const CENTER_HIT_PX: f32 = 13.0;

const COLOR_X: u32 = 0xE84C_3DFF;
const COLOR_Y: u32 = 0x44C7_67FF;
const COLOR_Z: u32 = 0x3B8E_EAFF;
const COLOR_HOVER: u32 = 0xFFE0_4AFF;
const COLOR_CENTER: u32 = 0xE8EE_F5FF;
const COLOR_SCREEN_RING: u32 = 0x9BD8_F5FF;

impl TransformGizmoTool {
	/// Compute the current gizmo frame for `tool` and `selected_nodes`, if any.
	fn compute_frame(view: ModelToolView<'_>, parents: &[Option<usize>]) -> Option<GizmoFrame> {
		let ModelToolView {
			mode: tool,
			scene,
			selected: selected_nodes,
			camera,
			rect,
			scale,
		} = view;
		if !tool.is_transform() || selected_nodes.is_empty() || rect.w == 0 || rect.h == 0 {
			return None;
		}
		let roots = top_level_selected(parents, selected_nodes);
		if roots.is_empty() {
			return None;
		}
		let mut pivot_sum = Vec3::default();
		let mut pivot_count = 0usize;
		let mut first_root_world = None;
		for &idx in &roots {
			let world = node_world_matrix(scene, parents, idx);
			if first_root_world.is_none() {
				first_root_world = Some(world);
			}
			let local_pivot = scene.nodes[idx].local_transform.pivot();
			let world_pivot = world.transform_point(local_pivot);
			if world_pivot.is_finite() {
				pivot_sum += world_pivot;
				pivot_count += 1;
			}
		}
		if pivot_count == 0 {
			return None;
		}
		let pivot = pivot_sum * (1.0 / pivot_count as f32);

		let axes = if tool == ViewportTool::Scale && roots.len() == 1 {
			orthonormal_world_axes(&first_root_world.expect("root world matrix computed"))
		} else {
			world_cardinal_axes()
		};

		let vp = camera.get_view_projection_matrix();
		let screen_pivot = project_point(pivot, &vp, rect)?;
		let radius = world_radius_for_pixels(
			pivot,
			camera,
			&vp,
			rect,
			GIZMO_SCREEN_RADIUS * scale.max(0.5),
		)?;

		let to_cam = (camera.position() - pivot)
			.try_normalized()
			.unwrap_or(Vec3 {
				x: 0.0,
				y: 0.0,
				z: 1.0,
			});
		let plane_signs = [
			if to_cam.dot(axes[0]) >= 0.0 {
				1.0
			} else {
				-1.0
			},
			if to_cam.dot(axes[1]) >= 0.0 {
				1.0
			} else {
				-1.0
			},
			if to_cam.dot(axes[2]) >= 0.0 {
				1.0
			} else {
				-1.0
			},
		];

		Some(GizmoFrame {
			pivot,
			axes,
			radius,
			screen_pivot,
			plane_signs,
		})
	}

	/// Hit-test the gizmo handles at viewport pixel `pos`.
	fn hit_test(
		tool: ViewportTool,
		gframe: &GizmoFrame,
		camera: &Camera,
		rect: PixelRect,
		pos: [f32; 2],
		scale: f32,
	) -> Option<GizmoHandle> {
		let vp = camera.get_view_projection_matrix();
		let axis_tol = AXIS_HIT_PX * scale.max(0.5);
		let ring_tol = RING_HIT_PX * scale.max(0.5);
		let center_tol = CENTER_HIT_PX * scale.max(0.5);

		match tool {
			ViewportTool::Translate | ViewportTool::Scale => {
				// 1. Center handle has highest priority near the pivot.
				if dist_2d(pos, gframe.screen_pivot) <= center_tol {
					return Some(GizmoHandle::Center);
				}
				// 2. Planar handles (XY, YZ, XZ squares) between axes.
				for (handle, a_idx, b_idx) in [
					(GizmoHandle::PlaneXY, 0, 1),
					(GizmoHandle::PlaneYZ, 1, 2),
					(GizmoHandle::PlaneXZ, 0, 2),
				] {
					if let Some(quad) = plane_quad_screen(gframe, a_idx, b_idx, &vp, rect)
						&& point_in_quad_2d(pos, &quad)
					{
						return Some(handle);
					}
				}
				// 3. Axis stems + tips (closest within `axis_tol`).
				let mut best: Option<(GizmoHandle, f32)> = None;
				for (handle, idx) in [
					(GizmoHandle::AxisX, 0),
					(GizmoHandle::AxisY, 1),
					(GizmoHandle::AxisZ, 2),
				] {
					let tip_world = gframe.pivot + gframe.axes[idx] * gframe.radius;
					if let Some(tip_2d) = project_point(tip_world, &vp, rect) {
						let d = dist_to_segment_2d(pos, gframe.screen_pivot, tip_2d);
						if d <= axis_tol && best.is_none_or(|(_, bd)| d < bd) {
							best = Some((handle, d));
						}
					}
				}
				best.map(|(h, _)| h)
			}
			ViewportTool::Rotate => {
				let to_cam = (camera.position() - gframe.pivot)
					.try_normalized()
					.unwrap_or(Vec3 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
					});
				let mut best: Option<(GizmoHandle, f32)> = None;
				// Check X, Y, Z great circles (front hemisphere prioritized).
				for (handle, idx) in [
					(GizmoHandle::AxisX, 0),
					(GizmoHandle::AxisY, 1),
					(GizmoHandle::AxisZ, 2),
				] {
					let (u, w) = ortho_tangent_basis(gframe.axes[idx]);
					let pts = sample_ring_3d(gframe.pivot, u, w, gframe.radius, 48);
					let mut min_d = f32::INFINITY;
					for i in 0..pts.len() {
						let p0 = pts[i];
						let p1 = pts[(i + 1) % pts.len()];
						let mid_dir = ((p0 + p1) * 0.5 - gframe.pivot)
							.try_normalized()
							.unwrap_or_default();
						if mid_dir.dot(to_cam) < -0.15 {
							continue;
						}
						if let (Some(s0), Some(s1)) =
							(project_point(p0, &vp, rect), project_point(p1, &vp, rect))
						{
							min_d = min_d.min(dist_to_segment_2d(pos, s0, s1));
						}
					}
					if min_d <= ring_tol && best.is_none_or(|(_, bd)| min_d < bd) {
						best = Some((handle, min_d));
					}
				}
				if best.is_some() {
					return best.map(|(h, _)| h);
				}
				// Outer view-aligned roll ring at `1.16 * radius`.
				let cam_r = camera.transform().right();
				let cam_u = camera.transform().up();
				let ring = sample_ring_3d(gframe.pivot, cam_r, cam_u, gframe.radius * 1.16, 48);
				let mut min_d = f32::INFINITY;
				for i in 0..ring.len() {
					if let (Some(s0), Some(s1)) = (
						project_point(ring[i], &vp, rect),
						project_point(ring[(i + 1) % ring.len()], &vp, rect),
					) {
						min_d = min_d.min(dist_to_segment_2d(pos, s0, s1));
					}
				}
				if min_d <= ring_tol {
					return Some(GizmoHandle::Center);
				}
				// Interior of the XYZ sphere radius triggers free 3-axis trackball rotation.
				let sphere_px = projected_sphere_radius_px(gframe, camera, &vp, rect, scale);
				if dist_2d(pos, gframe.screen_pivot) <= sphere_px {
					return Some(GizmoHandle::Trackball);
				}
				None
			}
			ViewportTool::Navigate | ViewportTool::Select => None,
		}
	}
}

impl ModelTransformTool for TransformGizmoTool {
	fn is_dragging(&self) -> bool {
		self.drag.is_some()
	}

	fn cancel(&mut self) {
		self.drag = None;
		self.hovered = None;
	}

	fn hover(&mut self, view: ModelToolView<'_>, pos: Option<[f32; 2]>) -> bool {
		let Some(pos) = pos else {
			self.hovered = None;
			return false;
		};
		if self.drag.is_none() {
			self.hovered = if view.selected.is_empty() {
				None
			} else {
				Self::compute_frame(view, &parent_indices(view.scene))
					.and_then(|gf| Self::hit_test(view.mode, &gf, view.camera, view.rect, pos, view.scale))
			};
		}
		self.hovered.is_some()
	}

	fn begin_drag(&mut self, view: ModelToolView<'_>, pos: [f32; 2], direct: bool) -> bool {
		let ModelToolView {
			mode: tool,
			scene,
			selected: selected_nodes,
			camera,
			rect,
			scale,
		} = view;
		let parents = parent_indices(scene);
		let Some(gframe) = Self::compute_frame(view, &parents) else {
			return false;
		};
		let handle = if direct {
			(tool == ViewportTool::Translate).then_some(GizmoHandle::Center)
		} else {
			Self::hit_test(tool, &gframe, camera, rect, pos, scale)
		};
		let Some(handle) = handle else {
			return false;
		};
		let Some(ray) = viewport_ray(camera, rect, pos) else {
			return false;
		};
		let roots = top_level_selected(&parents, selected_nodes);
		let worlds = compute_world_matrices(scene, &parents);
		let nodes: Vec<GizmoNodeSnapshot> = roots
			.into_iter()
			.map(|index| {
				let parent_world = parents[index].map_or_else(Mat4::identity, |p| worlds[p]);
				let parent_inv = parent_world
					.try_inverse(INVERSE_TOLERANCE)
					.unwrap_or_else(Mat4::identity);
				let parent_rot = parent_world
					.try_decompose_affine(INVERSE_TOLERANCE)
					.and_then(|d| d.rotation.try_normalized())
					.unwrap_or_else(Quat::identity);
				let node = &scene.nodes[index];
				GizmoNodeSnapshot {
					index,
					id: node.id,
					start_local: node.local_transform,
					start_world: worlds[index],
					parent_inv,
					parent_rot,
				}
			})
			.collect();

		let start_axis_t = handle
			.axis_index()
			.and_then(|idx| ray_axis_closest_t(ray, gframe.pivot, gframe.axes[idx]))
			.unwrap_or(0.0);

		let plane_normal = match handle.plane_axes() {
			Some((_, _, n_idx)) => gframe.axes[n_idx],
			None => -camera.transform().forward(),
		};
		let start_plane_hit =
			ray_plane_intersect(ray, gframe.pivot, plane_normal).unwrap_or(gframe.pivot);

		let rot_axis = match handle.axis_index() {
			Some(idx) => gframe.axes[idx],
			None => -camera.transform().forward(),
		};
		let (rot_u, rot_w) = ortho_tangent_basis(rot_axis);
		let rot_edge_on = ray.direction.dot(rot_axis).abs() < 0.16;
		let (rot_start_dir, rot_last_angle) = if !rot_edge_on
			&& let Some(hit) = ray_plane_intersect(ray, gframe.pivot, rot_axis)
			&& let Some(dir) = (hit - gframe.pivot).try_normalized()
		{
			(dir, dir.dot(rot_w).atan2(dir.dot(rot_u)))
		} else {
			(rot_u, 0.0)
		};
		let vp = camera.get_view_projection_matrix();
		let rot_tangent_2d = {
			let p0 = gframe.screen_pivot;
			let p1 = project_point(gframe.pivot + rot_axis * gframe.radius, &vp, rect).unwrap_or(p0);
			let dx = p1[0] - p0[0];
			let dy = p1[1] - p0[1];
			let len = (dx * dx + dy * dy).sqrt().max(1e-4);
			[-dy / len, dx / len]
		};

		let trackball_radius_px = projected_sphere_radius_px(&gframe, camera, &vp, rect, scale);

		self.hovered = Some(handle);
		self.drag = Some(ActiveDrag {
			tool,
			handle,
			frame: gframe,
			nodes,
			start_mouse: pos,
			last_mouse: pos,
			start_axis_t,
			start_plane_hit,
			rot_axis,
			rot_u,
			rot_w,
			rot_last_angle,
			rot_accum_angle: 0.0,
			rot_start_dir,
			trackball_quat: Quat::identity(),
			trackball_radius_px,
			rot_edge_on,
			rot_tangent_2d,
			cur_world_delta: Vec3::default(),
			cur_scale_factors: [1.0; 3],
			changed: false,
		});
		true
	}

	fn update_drag(
		&mut self,
		view: ModelToolView<'_>,
		pos: [f32; 2],
	) -> Vec<(SceneNodeId, Transform)> {
		let ModelToolView {
			scene,
			camera,
			rect,
			scale,
			..
		} = view;
		let Some(drag) = &mut self.drag else {
			return Vec::new();
		};
		let Some(ray) = viewport_ray(camera, rect, pos) else {
			return Vec::new();
		};
		let mut updates = Vec::with_capacity(drag.nodes.len());
		let gframe = drag.frame;
		match drag.tool {
			ViewportTool::Translate => {
				let world_delta = if let Some(idx) = drag.handle.axis_index() {
					let Some(t) = ray_axis_closest_t(ray, gframe.pivot, gframe.axes[idx]) else {
						return updates;
					};
					gframe.axes[idx] * (t - drag.start_axis_t)
				} else {
					let normal = match drag.handle.plane_axes() {
						Some((_, _, n_idx)) => gframe.axes[n_idx],
						None => -camera.transform().forward(),
					};
					let Some(hit) = ray_plane_intersect(ray, gframe.pivot, normal) else {
						return updates;
					};
					hit - drag.start_plane_hit
				};
				if !world_delta.is_finite() {
					return updates;
				}
				drag.cur_world_delta = world_delta;
				for snap in &drag.nodes {
					let local_delta = world_delta * snap.parent_inv.linear_part();
					if local_delta.is_finite()
						&& let Some(mut next) = snap.current_transform(scene)
					{
						next.set_position(snap.start_local.position() + local_delta);
						updates.push((snap.id, next));
					}
				}
			}
			ViewportTool::Rotate => {
				let q = if drag.handle == GizmoHandle::Trackball {
					let v0 = trackball_sphere_vec(
						drag.last_mouse,
						gframe.screen_pivot,
						drag.trackball_radius_px,
						camera,
					);
					let v1 = trackball_sphere_vec(pos, gframe.screen_pivot, drag.trackball_radius_px, camera);
					drag.last_mouse = pos;
					let cross = v0.cross(v1);
					let sin_a = cross.length();
					if sin_a <= 1e-6 {
						return updates;
					}
					let cos_a = v0.dot(v1).clamp(-1.0, 1.0);
					let step_angle = sin_a.atan2(cos_a) * 1.5;
					let Some(step_q) = Quat::try_from_axis_angle(cross, step_angle) else {
						return updates;
					};
					drag.trackball_quat = (step_q * drag.trackball_quat)
						.try_normalized()
						.unwrap_or(drag.trackball_quat);
					drag.rot_accum_angle = 2.0 * drag.trackball_quat.w.abs().clamp(0.0, 1.0).acos();
					drag.trackball_quat
				} else {
					let delta_angle = if !drag.rot_edge_on {
						let Some(hit) = ray_plane_intersect(ray, gframe.pivot, drag.rot_axis) else {
							return updates;
						};
						let Some(dir) = (hit - gframe.pivot).try_normalized() else {
							return updates;
						};
						let cur = dir.dot(drag.rot_w).atan2(dir.dot(drag.rot_u));
						let mut step = cur - drag.rot_last_angle;
						if step > std::f32::consts::PI {
							step -= std::f32::consts::TAU;
						} else if step < -std::f32::consts::PI {
							step += std::f32::consts::TAU;
						}
						drag.rot_last_angle = cur;
						drag.rot_accum_angle += step;
						drag.rot_accum_angle
					} else {
						let dx = pos[0] - drag.start_mouse[0];
						let dy = pos[1] - drag.start_mouse[1];
						let proj = dx * drag.rot_tangent_2d[0] + dy * drag.rot_tangent_2d[1];
						drag.rot_accum_angle = proj / (65.0 * scale.max(0.5));
						drag.rot_accum_angle
					};
					let Some(q) = Quat::try_from_axis_angle(drag.rot_axis, delta_angle) else {
						return updates;
					};
					q
				};
				for snap in &drag.nodes {
					let q_local = snap.parent_rot.conjugate() * q * snap.parent_rot;
					if let Some(next_rot) = (q_local * snap.start_local.rotation()).try_normalized()
						&& let Some(mut next) = snap.current_transform(scene)
					{
						next.set_rotation(next_rot);
						updates.push((snap.id, next));
					}
				}
			}
			ViewportTool::Scale => {
				let mut factors = [1.0_f32; 3];
				if let Some(idx) = drag.handle.axis_index() {
					let Some(t) = ray_axis_closest_t(ray, gframe.pivot, gframe.axes[idx]) else {
						return updates;
					};
					let f = (1.0 + (t - drag.start_axis_t) / gframe.radius.max(1e-5)).clamp(0.02, 100.0);
					factors[idx] = f;
				} else if let Some((a_idx, b_idx, n_idx)) = drag.handle.plane_axes() {
					let Some(hit) = ray_plane_intersect(ray, gframe.pivot, gframe.axes[n_idx]) else {
						return updates;
					};
					let diag = (gframe.axes[a_idx] * gframe.plane_signs[a_idx]
						+ gframe.axes[b_idx] * gframe.plane_signs[b_idx])
						.try_normalized()
						.unwrap_or(gframe.axes[a_idx]);
					let delta = (hit - drag.start_plane_hit).dot(diag);
					let f = (1.0 + delta / gframe.radius.max(1e-5)).clamp(0.02, 100.0);
					factors[a_idx] = f;
					factors[b_idx] = f;
				} else {
					let delta_px = (pos[0] - drag.start_mouse[0]) - (pos[1] - drag.start_mouse[1]) * 0.5;
					let f = (1.0 + delta_px / (90.0 * scale.max(0.5))).clamp(0.02, 100.0);
					factors = [f, f, f];
				}
				drag.cur_scale_factors = factors;
				if drag.nodes.len() == 1 {
					let snap = &drag.nodes[0];
					let s0 = snap.start_local.scale();
					let next_scale = Vec3 {
						x: (s0.x * factors[0]).clamp(1e-4, 1e4),
						y: (s0.y * factors[1]).clamp(1e-4, 1e4),
						z: (s0.z * factors[2]).clamp(1e-4, 1e4),
					};
					if let Some(mut next) = snap.current_transform(scene) {
						next.set_scale(next_scale);
						updates.push((snap.id, next));
					}
				} else {
					let basis = basis_rows_mat(gframe.axes);
					let basis_t = basis.transpose();
					let scale_mat = scale_diag_mat(factors);
					let delta_linear = basis_t * scale_mat * basis;
					let delta_world =
						translation_mat(-gframe.pivot) * delta_linear * translation_mat(gframe.pivot);
					for snap in &drag.nodes {
						let new_local_mat = snap.start_world * delta_world * snap.parent_inv;
						let mut next = snap.start_local;
						if next.set_matrix(new_local_mat).is_ok() {
							updates.push((snap.id, next));
						}
					}
				}
			}
			ViewportTool::Navigate | ViewportTool::Select => {}
		}
		drag.changed |= !updates.is_empty();
		updates
	}

	/// Finish an active drag and return the undo/redo commit if any transform changed.
	fn end_drag(&mut self, scene: &Scene) -> Option<ModelToolEdit> {
		let drag = self.drag.take()?;
		if !drag.changed {
			return None;
		}
		let label = match drag.tool {
			ViewportTool::Translate => "Translate",
			ViewportTool::Rotate => "Rotate",
			ViewportTool::Scale => "Scale",
			_ => return None,
		};
		let changes: Vec<_> = drag
			.nodes
			.into_iter()
			.filter_map(|snap| {
				let after = snap.current_transform(scene)?;
				(after != snap.start_local).then_some((snap.id, snap.start_local, after))
			})
			.collect();
		(!changes.is_empty()).then_some(ModelToolEdit { label, changes })
	}

	/// Draw the active 3D gizmo into the viewport ImGui `Frame`.
	fn draw(&mut self, view: ModelToolView<'_>, frame: &mut Frame<'_>, font: &Font, font_size: f32) {
		let ModelToolView {
			mode: tool,
			scene,
			selected: selected_nodes,
			camera,
			rect,
			scale,
		} = view;
		if !tool.is_transform() || selected_nodes.is_empty() {
			return;
		}
		let gframe = if let Some(drag) = &self.drag {
			let mut f = drag.frame;
			if drag.tool == ViewportTool::Translate {
				f.pivot += drag.cur_world_delta;
				let vp = camera.get_view_projection_matrix();
				if let Some(sp) = project_point(f.pivot, &vp, rect) {
					f.screen_pivot = sp;
				}
			}
			f
		} else {
			let Some(gf) = Self::compute_frame(view, &parent_indices(scene)) else {
				return;
			};
			gf
		};

		let vp = camera.get_view_projection_matrix();
		let active = self.drag.as_ref().map(|d| d.handle);
		let highlighted = active.or(self.hovered);
		let white = font.white_texel();

		match tool {
			ViewportTool::Translate => {
				draw_translate_gizmo(
					frame,
					&gframe,
					&vp,
					rect,
					highlighted,
					active,
					self.drag.as_ref(),
					font,
					font_size,
					scale,
					white,
				);
			}
			ViewportTool::Rotate => {
				draw_rotate_gizmo(
					frame,
					&gframe,
					camera,
					&vp,
					rect,
					highlighted,
					active,
					self.drag.as_ref(),
					font,
					font_size,
					scale,
					white,
				);
			}
			ViewportTool::Scale => {
				draw_scale_gizmo(
					frame,
					&gframe,
					&vp,
					rect,
					highlighted,
					active,
					self.drag.as_ref(),
					font,
					font_size,
					scale,
					white,
				);
			}
			ViewportTool::Navigate | ViewportTool::Select => {}
		}
	}
}

// ── Gizmo Drawing ─────────────────────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
fn draw_translate_gizmo(
	frame: &mut Frame<'_>,
	gframe: &GizmoFrame,
	vp: &Mat4,
	rect: PixelRect,
	highlighted: Option<GizmoHandle>,
	active: Option<GizmoHandle>,
	drag: Option<&ActiveDrag>,
	font: &Font,
	font_size: f32,
	scale: f32,
	white: Texel,
) {
	// Active axis extended guide line.
	if let Some(d) = drag
		&& let Some(idx) = d.handle.axis_index()
	{
		let axis = d.frame.axes[idx];
		let p0 = d.frame.pivot - axis * (d.frame.radius * 4.0);
		let p1 = d.frame.pivot + axis * (d.frame.radius * 4.0);
		if let (Some(s0), Some(s1)) = (project_point(p0, vp, rect), project_point(p1, vp, rect)) {
			frame.line(
				s0,
				s1,
				with_alpha(axis_color(idx), 0.45),
				(1.2 * scale).max(1.0),
				white,
			);
		}
	}

	// 1. Planar move squares (XY, YZ, XZ).
	for (handle, a_idx, b_idx, c_idx) in [
		(GizmoHandle::PlaneXY, 0, 1, 2),
		(GizmoHandle::PlaneYZ, 1, 2, 0),
		(GizmoHandle::PlaneXZ, 0, 2, 1),
	] {
		let Some(quad) = plane_quad_screen(gframe, a_idx, b_idx, vp, rect) else {
			continue;
		};
		let is_hi = highlighted == Some(handle);
		let dim = active.is_some() && active != Some(handle);
		let base = if is_hi {
			COLOR_HOVER
		} else {
			axis_color(c_idx)
		};
		let fill = with_alpha(
			base,
			if is_hi {
				0.48
			} else if dim {
				0.10
			} else {
				0.24
			},
		);
		let border = with_alpha(
			base,
			if is_hi {
				0.98
			} else if dim {
				0.25
			} else {
				0.80
			},
		);
		let cw = ensure_cw_quad(quad);
		frame.convex_poly_filled(&cw, fill, white);
		frame.polyline(&cw, border, true, (1.25 * scale).max(1.0), white);
	}

	// 2. Depth-sorted X/Y/Z arrows.
	let mut axes_order = [0usize, 1, 2];
	axes_order.sort_by(|&a, &b| {
		let da = clip_depth(gframe.pivot + gframe.axes[a] * gframe.radius, vp);
		let db = clip_depth(gframe.pivot + gframe.axes[b] * gframe.radius, vp);
		db.total_cmp(&da)
	});
	let line_w = (2.4 * scale).max(1.5);
	let head_len = (15.0 * scale).max(10.0);
	let head_half_w = (5.2 * scale).max(3.5);
	for idx in axes_order {
		let handle = axis_handle(idx);
		let tip_world = gframe.pivot + gframe.axes[idx] * gframe.radius;
		let Some(tip) = project_point(tip_world, vp, rect) else {
			continue;
		};
		let is_hi = highlighted == Some(handle);
		let dim = active.is_some() && active != Some(handle);
		let col = with_alpha(
			if is_hi { COLOR_HOVER } else { axis_color(idx) },
			if dim { 0.35 } else { 1.0 },
		);
		let dx = tip[0] - gframe.screen_pivot[0];
		let dy = tip[1] - gframe.screen_pivot[1];
		let len = (dx * dx + dy * dy).sqrt();
		if len < 3.0 {
			continue;
		}
		let ux = dx / len;
		let uy = dy / len;
		let px = -uy;
		let py = ux;
		let shaft_end = [
			tip[0] - ux * (head_len * 0.72).min(len),
			tip[1] - uy * (head_len * 0.72).min(len),
		];
		frame.line(
			gframe.screen_pivot,
			shaft_end,
			col,
			if is_hi { line_w * 1.25 } else { line_w },
			white,
		);
		let base_mid = [tip[0] - ux * head_len, tip[1] - uy * head_len];
		let tri = ensure_cw_tri([
			tip,
			[
				base_mid[0] + px * head_half_w,
				base_mid[1] + py * head_half_w,
			],
			[
				base_mid[0] - px * head_half_w,
				base_mid[1] - py * head_half_w,
			],
		]);
		frame.convex_poly_filled(&tri, col, white);
	}

	// 3. Center free-move ring.
	let center_hi = highlighted == Some(GizmoHandle::Center);
	let center_r = (6.0 * scale).max(4.0);
	let center_col = if center_hi {
		hex_rgba(COLOR_HOVER)
	} else {
		with_alpha(COLOR_CENTER, if active.is_some() { 0.45 } else { 0.92 })
	};
	frame.circle_filled(
		gframe.screen_pivot,
		center_r * 0.65,
		with_alpha(0x181C_22FF, 0.85),
		16,
		white,
	);
	let ring = circle_pts_2d(gframe.screen_pivot, center_r, 18);
	frame.polyline(&ring, center_col, true, (1.8 * scale).max(1.2), white);

	// 4. Live numeric readout during drag.
	if let Some(d) = drag {
		let mag = d.cur_world_delta.length();
		let text = if let Some(idx) = d.handle.axis_index() {
			let signed = d.cur_world_delta.dot(d.frame.axes[idx]);
			let tag = ["X", "Y", "Z"][idx];
			format!("{tag}: {signed:+.2}")
		} else {
			format!("Δ {mag:.2}")
		};
		draw_gizmo_badge(
			frame,
			gframe.screen_pivot,
			&text,
			font,
			font_size,
			scale,
			white,
		);
	}
}

#[allow(clippy::too_many_arguments)]
fn draw_rotate_gizmo(
	frame: &mut Frame<'_>,
	gframe: &GizmoFrame,
	camera: &Camera,
	vp: &Mat4,
	rect: PixelRect,
	highlighted: Option<GizmoHandle>,
	active: Option<GizmoHandle>,
	drag: Option<&ActiveDrag>,
	font: &Font,
	font_size: f32,
	scale: f32,
	white: Texel,
) {
	let to_cam = (camera.position() - gframe.pivot)
		.try_normalized()
		.unwrap_or(Vec3 {
			x: 0.0,
			y: 0.0,
			z: 1.0,
		});
	let cam_r = camera.transform().right();
	let cam_u = camera.transform().up();

	// 1. Subtle trackball sphere fill + silhouette backing ring (highlights on hover/drag).
	let trackball_hi = highlighted == Some(GizmoHandle::Trackball);
	let trackball_active = active == Some(GizmoHandle::Trackball);
	let sphere_px = projected_sphere_radius_px(gframe, camera, vp, rect, scale);
	let sphere_fill = if trackball_active {
		with_alpha(COLOR_HOVER, 0.14)
	} else if trackball_hi {
		with_alpha(COLOR_SCREEN_RING, 0.14)
	} else {
		with_alpha(0xFFFF_FFFF, 0.045)
	};
	frame.circle_filled(gframe.screen_pivot, sphere_px, sphere_fill, 48, white);

	let rim_3d = sample_ring_3d(gframe.pivot, cam_r, cam_u, gframe.radius, 48);
	let rim_2d: Vec<[f32; 2]> = rim_3d
		.iter()
		.filter_map(|&p| project_point(p, vp, rect))
		.collect();
	if rim_2d.len() >= 12 {
		let rim_col = if trackball_active {
			with_alpha(COLOR_HOVER, 0.92)
		} else if trackball_hi {
			with_alpha(COLOR_HOVER, 0.72)
		} else {
			with_alpha(0x9BA6_B5FF, 0.28)
		};
		frame.polyline(
			&rim_2d,
			rim_col,
			true,
			(if trackball_hi || trackball_active {
				1.8
			} else {
				1.1
			} * scale)
				.max(1.0),
			white,
		);
	}

	// 2. Active rotation angle wedge sector (single-axis and screen-roll drags).
	if let Some(d) = drag
		&& d.handle != GizmoHandle::Trackball
		&& d.rot_accum_angle.abs() > 1e-3
	{
		let steps = ((d.rot_accum_angle.abs().to_degrees() / 6.0).ceil() as usize).clamp(4, 48);
		let wedge_r = if d.handle == GizmoHandle::Center {
			d.frame.radius * 1.16
		} else {
			d.frame.radius
		};
		let wedge_col = with_alpha(COLOR_HOVER, 0.24);
		let mut prev = None;
		for i in 0..=steps {
			let a = d.rot_accum_angle * (i as f32 / steps as f32);
			let q = Quat::try_from_axis_angle(d.rot_axis, a).unwrap_or_else(Quat::identity);
			let dir = q.try_rotate(d.rot_start_dir).unwrap_or(d.rot_start_dir);
			if let Some(pt) = project_point(d.frame.pivot + dir * wedge_r, vp, rect) {
				if let Some(p_prev) = prev {
					let tri = ensure_cw_tri([gframe.screen_pivot, p_prev, pt]);
					frame.convex_poly_filled(&tri, wedge_col, white);
				}
				prev = Some(pt);
			}
		}
		if let Some(start_2d) = project_point(d.frame.pivot + d.rot_start_dir * wedge_r, vp, rect) {
			frame.line(
				gframe.screen_pivot,
				start_2d,
				with_alpha(COLOR_HOVER, 0.70),
				(1.4 * scale).max(1.0),
				white,
			);
		}
		if let Some(end_2d) = prev {
			frame.line(
				gframe.screen_pivot,
				end_2d,
				hex_rgba(COLOR_HOVER),
				(1.8 * scale).max(1.0),
				white,
			);
		}
	}

	// 3. X, Y, Z great circles (back half dimmed, front half crisp; tumble live during free trackball drag).
	let line_w = (2.4 * scale).max(1.5);
	for (handle, idx) in [
		(GizmoHandle::AxisX, 0),
		(GizmoHandle::AxisY, 1),
		(GizmoHandle::AxisZ, 2),
	] {
		let is_hi = highlighted == Some(handle);
		let dim = active.is_some() && active != Some(handle) && !trackball_active;
		let base = if is_hi { COLOR_HOVER } else { axis_color(idx) };
		let front_col = with_alpha(
			base,
			if dim {
				0.25
			} else if trackball_active {
				0.78
			} else {
				0.96
			},
		);
		let back_col = with_alpha(
			base,
			if dim {
				0.08
			} else if is_hi {
				0.42
			} else {
				0.22
			},
		);
		let axis_dir = if let Some(d) = drag
			&& d.handle == GizmoHandle::Trackball
		{
			d.trackball_quat
				.try_rotate(gframe.axes[idx])
				.unwrap_or(gframe.axes[idx])
		} else {
			gframe.axes[idx]
		};
		let (u, w) = ortho_tangent_basis(axis_dir);
		let pts = sample_ring_3d(gframe.pivot, u, w, gframe.radius, 48);
		for i in 0..pts.len() {
			let p0 = pts[i];
			let p1 = pts[(i + 1) % pts.len()];
			let mid_dir = ((p0 + p1) * 0.5 - gframe.pivot)
				.try_normalized()
				.unwrap_or_default();
			let front = mid_dir.dot(to_cam) >= -0.05;
			if let (Some(s0), Some(s1)) = (project_point(p0, vp, rect), project_point(p1, vp, rect)) {
				frame.line(
					s0,
					s1,
					if front { front_col } else { back_col },
					if front {
						if is_hi { line_w * 1.28 } else { line_w }
					} else {
						(1.2 * scale).max(1.0)
					},
					white,
				);
			}
		}
	}

	// 4. Outer view-aligned screen-roll ring.
	let screen_hi = highlighted == Some(GizmoHandle::Center);
	let screen_dim = active.is_some() && active != Some(GizmoHandle::Center);
	let outer_3d = sample_ring_3d(gframe.pivot, cam_r, cam_u, gframe.radius * 1.16, 48);
	let outer_2d: Vec<[f32; 2]> = outer_3d
		.iter()
		.filter_map(|&p| project_point(p, vp, rect))
		.collect();
	if outer_2d.len() >= 12 {
		let col = with_alpha(
			if screen_hi {
				COLOR_HOVER
			} else {
				COLOR_SCREEN_RING
			},
			if screen_dim {
				0.22
			} else if screen_hi {
				1.0
			} else {
				0.72
			},
		);
		frame.polyline(
			&outer_2d,
			col,
			true,
			(if screen_hi { 2.6 } else { 1.6 } * scale).max(1.2),
			white,
		);
	}

	// Center pivot dot.
	frame.circle_filled(
		gframe.screen_pivot,
		(3.0 * scale).max(2.0),
		with_alpha(COLOR_CENTER, 0.80),
		12,
		white,
	);

	// 5. Live degree readout during drag.
	if let Some(d) = drag {
		let deg = d.rot_accum_angle.to_degrees();
		let text = if d.handle == GizmoHandle::Trackball {
			format!("Free: {deg:.1}°")
		} else {
			let tag = match d.handle.axis_index() {
				Some(0) => "RX",
				Some(1) => "RY",
				Some(2) => "RZ",
				_ => "R",
			};
			format!("{tag}: {deg:+.1}°")
		};
		draw_gizmo_badge(
			frame,
			gframe.screen_pivot,
			&text,
			font,
			font_size,
			scale,
			white,
		);
	}
}

#[allow(clippy::too_many_arguments)]
fn draw_scale_gizmo(
	frame: &mut Frame<'_>,
	gframe: &GizmoFrame,
	vp: &Mat4,
	rect: PixelRect,
	highlighted: Option<GizmoHandle>,
	active: Option<GizmoHandle>,
	drag: Option<&ActiveDrag>,
	font: &Font,
	font_size: f32,
	scale: f32,
	white: Texel,
) {
	// 1. Planar 2-axis scale squares (XY, YZ, XZ).
	for (handle, a_idx, b_idx, c_idx) in [
		(GizmoHandle::PlaneXY, 0, 1, 2),
		(GizmoHandle::PlaneYZ, 1, 2, 0),
		(GizmoHandle::PlaneXZ, 0, 2, 1),
	] {
		let Some(quad) = plane_quad_screen(gframe, a_idx, b_idx, vp, rect) else {
			continue;
		};
		let is_hi = highlighted == Some(handle);
		let dim = active.is_some() && active != Some(handle);
		let base = if is_hi {
			COLOR_HOVER
		} else {
			axis_color(c_idx)
		};
		let fill = with_alpha(
			base,
			if is_hi {
				0.48
			} else if dim {
				0.10
			} else {
				0.24
			},
		);
		let border = with_alpha(
			base,
			if is_hi {
				0.98
			} else if dim {
				0.25
			} else {
				0.80
			},
		);
		let cw = ensure_cw_quad(quad);
		frame.convex_poly_filled(&cw, fill, white);
		frame.polyline(&cw, border, true, (1.25 * scale).max(1.0), white);
	}

	// 2. Depth-sorted X/Y/Z stems with cube tips (stretch live during drag).
	let factors = drag.map_or([1.0; 3], |d| d.cur_scale_factors);
	let mut axes_order = [0usize, 1, 2];
	axes_order.sort_by(|&a, &b| {
		let da = clip_depth(gframe.pivot + gframe.axes[a] * gframe.radius, vp);
		let db = clip_depth(gframe.pivot + gframe.axes[b] * gframe.radius, vp);
		db.total_cmp(&da)
	});
	let line_w = (2.4 * scale).max(1.5);
	let tip_half = (5.0 * scale).max(3.5);
	for idx in axes_order {
		let handle = axis_handle(idx);
		let visual_scale = factors[idx].clamp(0.25, 2.5);
		let tip_world = gframe.pivot + gframe.axes[idx] * (gframe.radius * visual_scale);
		let Some(tip) = project_point(tip_world, vp, rect) else {
			continue;
		};
		let is_hi = highlighted == Some(handle) || highlighted == Some(GizmoHandle::Center);
		let dim = active.is_some()
			&& active != Some(handle)
			&& active != Some(GizmoHandle::Center)
			&& active
				.and_then(GizmoHandle::plane_axes)
				.is_none_or(|(a, b, _)| a != idx && b != idx);
		let col = with_alpha(
			if is_hi { COLOR_HOVER } else { axis_color(idx) },
			if dim { 0.35 } else { 1.0 },
		);
		frame.line(
			gframe.screen_pivot,
			tip,
			col,
			if is_hi { line_w * 1.25 } else { line_w },
			white,
		);
		let cube_rect = Rect::new(
			[tip[0] - tip_half, tip[1] - tip_half],
			[tip[0] + tip_half, tip[1] + tip_half],
		);
		frame.rect_filled_rounded(cube_rect, col, 0.0, RoundCorners::NONE, white);
		frame.rect_stroke(
			cube_rect,
			with_alpha(0x1416_1AFF, if dim { 0.35 } else { 0.90 }),
			0.0,
			RoundCorners::NONE,
			(1.0 * scale).max(1.0),
			white,
		);
	}

	// 3. Center uniform-scale cube.
	let center_hi = highlighted == Some(GizmoHandle::Center);
	let ch = (6.5 * scale).max(4.5);
	let center_rect = Rect::new(
		[gframe.screen_pivot[0] - ch, gframe.screen_pivot[1] - ch],
		[gframe.screen_pivot[0] + ch, gframe.screen_pivot[1] + ch],
	);
	let center_col = if center_hi {
		hex_rgba(COLOR_HOVER)
	} else {
		with_alpha(
			COLOR_SCREEN_RING,
			if active.is_some() { 0.45 } else { 0.95 },
		)
	};
	frame.rect_filled_rounded(center_rect, center_col, 0.0, RoundCorners::NONE, white);
	frame.rect_stroke(
		center_rect,
		hex_rgba(0x1416_1AFF),
		0.0,
		RoundCorners::NONE,
		(1.2 * scale).max(1.0),
		white,
	);

	// 4. Live scale factor readout during drag.
	if let Some(d) = drag {
		let text = if let Some(idx) = d.handle.axis_index() {
			let tag = ["SX", "SY", "SZ"][idx];
			format!("{tag}: {:.2}×", d.cur_scale_factors[idx])
		} else if let Some((a, b, _)) = d.handle.plane_axes() {
			let tags = ["X", "Y", "Z"];
			format!("S{}{}: {:.2}×", tags[a], tags[b], d.cur_scale_factors[a])
		} else {
			format!("Scale: {:.2}×", d.cur_scale_factors[0])
		};
		draw_gizmo_badge(
			frame,
			gframe.screen_pivot,
			&text,
			font,
			font_size,
			scale,
			white,
		);
	}
}

fn draw_gizmo_badge(
	frame: &mut Frame<'_>,
	pivot_2d: [f32; 2],
	text: &str,
	font: &Font,
	font_size: f32,
	scale: f32,
	white: Texel,
) {
	let pad_x = (7.0 * scale).round();
	let badge_h = (20.0 * scale).round();
	let w = font.line_width(text, font_size) + pad_x * 2.0;
	let bx = (pivot_2d[0] + 14.0 * scale).round();
	let by = (pivot_2d[1] - badge_h - 14.0 * scale).round();
	let badge = Rect::new([bx, by], [bx + w, by + badge_h]);
	frame.rect_filled_rounded(badge, hex_rgba(0x1417_1CE6), 0.0, RoundCorners::NONE, white);
	frame.rect_stroke(
		badge,
		hex_rgba(0xFFE0_4AA0),
		0.0,
		RoundCorners::NONE,
		(1.0 * scale).max(1.0),
		white,
	);
	frame.label(
		text,
		font,
		font_size,
		badge,
		[0.5; 2],
		hex_rgba(0xFFFF_FFFF),
	);
}

// ── Math & Geometry Helpers ───────────────────────────────────────────────────

const fn axis_color(idx: usize) -> u32 {
	match idx {
		0 => COLOR_X,
		1 => COLOR_Y,
		_ => COLOR_Z,
	}
}

const fn axis_handle(idx: usize) -> GizmoHandle {
	match idx {
		0 => GizmoHandle::AxisX,
		1 => GizmoHandle::AxisY,
		_ => GizmoHandle::AxisZ,
	}
}

fn with_alpha(rgba: u32, factor: f32) -> u32 {
	let c = hex_rgba(rgba);
	let a = ((c >> 24) as f32 * factor.clamp(0.0, 1.0)).round() as u32;
	(c & 0x00FF_FFFF) | (a.min(255) << 24)
}

fn world_cardinal_axes() -> [Vec3; 3] {
	[
		Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0,
		},
		Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		},
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 1.0,
		},
	]
}

fn orthonormal_world_axes(world: &Mat4) -> [Vec3; 3] {
	let fallback = world_cardinal_axes();
	let r0 = Vec3 {
		x: world.m[0][0],
		y: world.m[0][1],
		z: world.m[0][2],
	};
	let r1 = Vec3 {
		x: world.m[1][0],
		y: world.m[1][1],
		z: world.m[1][2],
	};
	let r2 = Vec3 {
		x: world.m[2][0],
		y: world.m[2][1],
		z: world.m[2][2],
	};
	let Some(x) = r0.try_normalized() else {
		return fallback;
	};
	let y_orth = r1 - x * r1.dot(x);
	let Some(y) = y_orth.try_normalized() else {
		return fallback;
	};
	let z_raw = x.cross(y);
	let Some(mut z) = z_raw.try_normalized() else {
		return fallback;
	};
	if z.dot(r2) < 0.0 {
		z = -z;
	}
	[x, y, z]
}

/// Filter `selected` to top-level nodes whose ancestors are not also selected,
/// preventing double-transforms when both a parent and child are selected.
fn top_level_selected(parents: &[Option<usize>], selected: &[usize]) -> Vec<usize> {
	let mut out = Vec::with_capacity(selected.len());
	for &idx in selected {
		if idx >= parents.len() || out.contains(&idx) {
			continue;
		}
		let mut ancestor_selected = false;
		let mut cur = parents[idx];
		while let Some(p) = cur {
			if selected.contains(&p) {
				ancestor_selected = true;
				break;
			}
			cur = parents[p];
		}
		if !ancestor_selected {
			out.push(idx);
		}
	}
	out
}

fn parent_indices(scene: &Scene) -> Vec<Option<usize>> {
	let mut indices = HashMap::with_capacity(scene.nodes.len());
	scene
		.nodes
		.iter()
		.enumerate()
		.map(|(index, node)| {
			// Imported and reparented scenes store parents before their children.
			let parent = indices.get(&node.parent).copied();
			indices.insert(node.id, index);
			parent
		})
		.collect()
}

fn node_world_matrix(scene: &Scene, parents: &[Option<usize>], idx: usize) -> Mat4 {
	let mut world = scene.nodes[idx].local_transform.get_matrix();
	let mut cur = parents[idx];
	let mut guard = 0usize;
	while let Some(p) = cur
		&& guard < scene.nodes.len()
	{
		world *= scene.nodes[p].local_transform.get_matrix();
		cur = parents[p];
		guard += 1;
	}
	world
}

fn compute_world_matrices(scene: &Scene, parents: &[Option<usize>]) -> Vec<Mat4> {
	let mut worlds = Vec::with_capacity(scene.nodes.len());
	for (node, parent) in scene.nodes.iter().zip(parents.iter().copied()) {
		let world =
			node.local_transform.get_matrix() * parent.map_or_else(Mat4::identity, |p| worlds[p]);
		worlds.push(world);
	}
	worlds
}

fn translation_mat(t: Vec3) -> Mat4 {
	let mut m = Mat4::identity();
	m.m[3][0] = t.x;
	m.m[3][1] = t.y;
	m.m[3][2] = t.z;
	m
}

fn basis_rows_mat(axes: [Vec3; 3]) -> Mat4 {
	let mut m = Mat4::identity();
	for (row, ax) in axes.iter().enumerate() {
		m.m[row][0] = ax.x;
		m.m[row][1] = ax.y;
		m.m[row][2] = ax.z;
	}
	m
}

fn scale_diag_mat(factors: [f32; 3]) -> Mat4 {
	let mut m = Mat4::identity();
	m.m[0][0] = factors[0];
	m.m[1][1] = factors[1];
	m.m[2][2] = factors[2];
	m
}

fn project_point(p: Vec3, vp: &Mat4, rect: PixelRect) -> Option<[f32; 2]> {
	let m = &vp.m;
	let cx = p.x * m[0][0] + p.y * m[1][0] + p.z * m[2][0] + m[3][0];
	let cy = p.x * m[0][1] + p.y * m[1][1] + p.z * m[2][1] + m[3][1];
	let cw = p.x * m[0][3] + p.y * m[1][3] + p.z * m[2][3] + m[3][3];
	if !cw.is_finite() || cw <= 1e-5 {
		return None;
	}
	let inv_w = 1.0 / cw;
	let ndc_x = cx * inv_w;
	let ndc_y = cy * inv_w;
	if !ndc_x.is_finite() || !ndc_y.is_finite() {
		return None;
	}
	Some([
		rect.x as f32 + (ndc_x * 0.5 + 0.5) * rect.w as f32,
		rect.y as f32 + (ndc_y * 0.5 + 0.5) * rect.h as f32,
	])
}

fn clip_depth(p: Vec3, vp: &Mat4) -> f32 {
	let m = &vp.m;
	let cz = p.x * m[0][2] + p.y * m[1][2] + p.z * m[2][2] + m[3][2];
	let cw = p.x * m[0][3] + p.y * m[1][3] + p.z * m[2][3] + m[3][3];
	if cw.abs() <= 1e-6 { 1.0 } else { cz / cw }
}

fn world_radius_for_pixels(
	pivot: Vec3,
	camera: &Camera,
	vp: &Mat4,
	rect: PixelRect,
	target_px: f32,
) -> Option<f32> {
	let p0 = project_point(pivot, vp, rect)?;
	let dist = (pivot - camera.position()).length().max(1e-3);
	let eps = dist * 0.01;
	let p1 = project_point(pivot + camera.transform().right() * eps, vp, rect)
		.or_else(|| project_point(pivot + camera.transform().up() * eps, vp, rect))?;
	let px_len = dist_2d(p0, p1);
	if px_len <= 1e-5 {
		return None;
	}
	let radius = target_px * eps / px_len;
	(radius.is_finite() && radius > 0.0).then_some(radius)
}

fn plane_quad_screen(
	gframe: &GizmoFrame,
	a_idx: usize,
	b_idx: usize,
	vp: &Mat4,
	rect: PixelRect,
) -> Option<[[f32; 2]; 4]> {
	let lo = gframe.radius * 0.24;
	let hi = gframe.radius * 0.50;
	let a = gframe.axes[a_idx] * gframe.plane_signs[a_idx];
	let b = gframe.axes[b_idx] * gframe.plane_signs[b_idx];
	Some([
		project_point(gframe.pivot + a * lo + b * lo, vp, rect)?,
		project_point(gframe.pivot + a * hi + b * lo, vp, rect)?,
		project_point(gframe.pivot + a * hi + b * hi, vp, rect)?,
		project_point(gframe.pivot + a * lo + b * hi, vp, rect)?,
	])
}

fn ortho_tangent_basis(axis: Vec3) -> (Vec3, Vec3) {
	let seed = if axis.y.abs() < 0.9 {
		Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		}
	} else {
		Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0,
		}
	};
	let u = seed.cross(axis).try_normalized().unwrap_or(Vec3 {
		x: 1.0,
		y: 0.0,
		z: 0.0,
	});
	let w = axis.cross(u).try_normalized().unwrap_or(Vec3 {
		x: 0.0,
		y: 0.0,
		z: 1.0,
	});
	(u, w)
}

fn sample_ring_3d(center: Vec3, u: Vec3, w: Vec3, radius: f32, segments: usize) -> Vec<Vec3> {
	let mut pts = Vec::with_capacity(segments);
	for i in 0..segments {
		let a = (i as f32) * std::f32::consts::TAU / (segments as f32);
		let (s, c) = a.sin_cos();
		pts.push(center + (u * c + w * s) * radius);
	}
	pts
}

/// Closest-point parameter `t` on line `origin + axis * t` to camera `ray`.
fn ray_axis_closest_t(ray: Ray, origin: Vec3, axis: Vec3) -> Option<f32> {
	let w0 = origin - ray.origin;
	let a = axis.dot(axis);
	let b = axis.dot(ray.direction);
	let c = ray.direction.dot(ray.direction);
	let d = axis.dot(w0);
	let e = ray.direction.dot(w0);
	let denom = a * c - b * b;
	if !denom.is_finite() || denom.abs() < 1e-6 {
		return None;
	}
	let t = (b * e - c * d) / denom;
	t.is_finite().then_some(t)
}

/// Intersection of `ray` with the plane through `plane_point` with unit `plane_normal`.
fn ray_plane_intersect(ray: Ray, plane_point: Vec3, plane_normal: Vec3) -> Option<Vec3> {
	let denom = ray.direction.dot(plane_normal);
	if !denom.is_finite() || denom.abs() < 1e-5 {
		return None;
	}
	let t = (plane_point - ray.origin).dot(plane_normal) / denom;
	if !t.is_finite() || t < 0.0 {
		return None;
	}
	let hit = ray.origin + ray.direction * t;
	hit.is_finite().then_some(hit)
}

fn dist_2d(a: [f32; 2], b: [f32; 2]) -> f32 {
	let dx = a[0] - b[0];
	let dy = a[1] - b[1];
	(dx * dx + dy * dy).sqrt()
}

fn dist_to_segment_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
	let ab = [b[0] - a[0], b[1] - a[1]];
	let len_sq = ab[0] * ab[0] + ab[1] * ab[1];
	if len_sq <= 1e-6 {
		return dist_2d(p, a);
	}
	let t = (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / len_sq).clamp(0.0, 1.0);
	dist_2d(p, [a[0] + ab[0] * t, a[1] + ab[1] * t])
}

fn signed_area_2d(pts: &[[f32; 2]]) -> f32 {
	let mut area = 0.0;
	for i in 0..pts.len() {
		let a = pts[i];
		let b = pts[(i + 1) % pts.len()];
		area += a[0] * b[1] - b[0] * a[1];
	}
	area * 0.5
}

fn ensure_cw_tri(mut pts: [[f32; 2]; 3]) -> [[f32; 2]; 3] {
	// Screen Y-down: positive signed area is clockwise.
	if signed_area_2d(&pts) < 0.0 {
		pts.swap(1, 2);
	}
	pts
}

fn ensure_cw_quad(mut pts: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
	if signed_area_2d(&pts) < 0.0 {
		pts.reverse();
	}
	pts
}

fn point_in_quad_2d(p: [f32; 2], quad: &[[f32; 2]; 4]) -> bool {
	let mut pos = 0;
	let mut neg = 0;
	for i in 0..4 {
		let a = quad[i];
		let b = quad[(i + 1) % 4];
		let cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
		if cross > 0.0 {
			pos += 1;
		} else if cross < 0.0 {
			neg += 1;
		}
	}
	pos == 0 || neg == 0
}

fn circle_pts_2d(center: [f32; 2], radius: f32, segments: usize) -> Vec<[f32; 2]> {
	let mut pts = Vec::with_capacity(segments);
	for i in 0..segments {
		let a = (i as f32) * std::f32::consts::TAU / (segments as f32);
		let (s, c) = a.sin_cos();
		pts.push([center[0] + c * radius, center[1] + s * radius]);
	}
	pts
}

fn projected_sphere_radius_px(
	gframe: &GizmoFrame,
	camera: &Camera,
	vp: &Mat4,
	rect: PixelRect,
	scale: f32,
) -> f32 {
	let cam_r = camera.transform().right();
	project_point(gframe.pivot + cam_r * gframe.radius, vp, rect)
		.map(|edge| dist_2d(edge, gframe.screen_pivot))
		.filter(|r| r.is_finite() && *r > 4.0)
		.unwrap_or_else(|| GIZMO_SCREEN_RADIUS * scale.max(0.5))
}

/// Map a viewport pixel position onto a smooth Shoemake/Holroyd virtual trackball
/// unit vector in world space centered at `screen_pivot`.
fn trackball_sphere_vec(
	pos: [f32; 2],
	screen_pivot: [f32; 2],
	radius_px: f32,
	camera: &Camera,
) -> Vec3 {
	let r = radius_px.max(1.0);
	let nx = (pos[0] - screen_pivot[0]) / r;
	let ny = -(pos[1] - screen_pivot[1]) / r;
	let d2 = nx * nx + ny * ny;
	let nz = if d2 <= 0.5 {
		(1.0 - d2).sqrt()
	} else {
		0.5 / d2.sqrt()
	};
	let cam_r = camera.transform().right();
	let cam_u = camera.transform().up();
	let cam_b = -camera.transform().forward();
	(cam_r * nx + cam_u * ny + cam_b * nz)
		.try_normalized()
		.unwrap_or(cam_b)
}
