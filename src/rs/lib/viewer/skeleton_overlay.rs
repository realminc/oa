//! Skeletal bone & 3D joint display in the style of Unreal's Persona viewport.
//!
//! Matches Unreal Engine's `SkeletalDebugRendering` look:
//! - Smooth-shaded joint spheres with uniform or rest-pose proportional radii,
//!   perspective-scaled and depth-sorted in 3D
//! - Clean 4-sided tapered bone pyramids emerging tangentially from each parent
//!   joint sphere to the child joint, with solid shaded facets and ridge edges
//! - Selection highlights share the mesh selection schema (gold primary, amber
//!   multi-selection, blue hover) plus optional RGB Local Rotation Axes triads
//!
//! Shared by both `oa view` (read-only animation preview) and `oa edit`
//! (interactive joint picking, hierarchy highlight, and transform gizmo editing).

use std::sync::OnceLock;

use crate::{
	imgui::{Frame, Texel, col_from_f32, hex_rgba},
	render::{Camera, CameraProjection, SceneAnimation, SceneSkeleton},
	ui::PixelRect,
	vlm::{INVERSE_TOLERANCE, Mat4, Vec3, Viewport},
};

/// Visual styling and selection highlights for skeletal bone/joint rendering.
#[derive(Clone, Copy, Debug, Default)]
pub struct SkeletonOverlayOptions<'a> {
	/// Scene node indices currently selected (highlighted in amber/gold).
	pub selected_nodes: &'a [usize],
	/// Primary active selected scene node index (highlighted in bright gold).
	pub primary_node: Option<usize>,
	/// Hovered scene node index (blue pre-highlight).
	pub hovered_node: Option<usize>,
	/// Draw RGB Local Rotation Axes (LRA) on all joints (always drawn on primary selected joint).
	pub show_joint_axes: bool,
	/// Draw joints through scene geometry (x-ray). `false` depth-sorts them
	/// against the scene like normal geometry.
	pub xray: bool,
	/// Show only hovered and selected joint spheres instead of the full rig.
	pub highlighted_only: bool,
	/// Optional uniform bone scale multiplier (`1.0` default).
	pub bone_scale: f32,
	/// A positive multiplier gives all joints in a skeleton the same world-space
	/// radius. `None` uses per-joint proportions from the rest pose.
	pub uniform_radius: Option<f32>,
	/// Overall opacity (`0.0..=1.0`, `1.0` default).
	pub opacity: f32,
}

impl<'a> SkeletonOverlayOptions<'a> {
	pub fn new() -> Self {
		Self {
			selected_nodes: &[],
			primary_node: None,
			hovered_node: None,
			show_joint_axes: false,
			xray: true,
			highlighted_only: false,
			bone_scale: 1.0,
			uniform_radius: None,
			opacity: 1.0,
		}
	}
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JointHighlight {
	Normal,
	Hovered,
	Selected,
	Primary,
}

impl JointHighlight {
	// One selection schema shared with mesh/object picking: the hover and
	// selected colors mirror the `selection_mask` outline pass in
	// `scene_post.frag.slang` so all viewport selections read alike.
	fn base_rgb(self) -> [f32; 3] {
		match self {
			// Unselected joints: neutral light-silver matte (shared by sphere + bone).
			Self::Normal => [0.85, 0.87, 0.90],
			// Hover pre-highlight: same cool blue as the mesh selection mask.
			Self::Hovered => [0.45, 0.74, 1.0],
			// Selected (non-primary): same amber as secondary mesh selection.
			Self::Selected => [0.910, 0.490, 0.125],
			// Primary selected: same bright gold as the active mesh selection.
			Self::Primary => [1.0, 0.706, 0.267],
		}
	}

	fn edge_rgb(self) -> [f32; 3] {
		match self {
			// Edge rims are dark shades of the base hue, matching how Normal
			// pairs matte silver fill with a near-black charcoal rim.
			Self::Normal => [0.08, 0.08, 0.09],
			Self::Hovered => [0.14, 0.26, 0.40],
			Self::Selected => [0.36, 0.18, 0.05],
			Self::Primary => [0.40, 0.26, 0.09],
		}
	}

	fn edge_rgba(self, alpha: f32) -> u32 {
		let [r, g, b] = self.edge_rgb();
		col_from_f32([r, g, b, alpha])
	}
}

/// Smooth unit 3D UV sphere (6 latitude stacks × 12 longitude slices = 62 verts,
/// 120 triangles; `12` is a multiple of 4 so the `0°/90°/180°/270°` meridians
/// align 1:1 with the 4 corners of the bone pyramid base, while the north/south
/// poles align with the outgoing pyramid base center and incoming pyramid tip).
struct UnitSphereMesh {
	verts: Vec<[f32; 3]>,
	faces: Vec<[usize; 3]>,
}

fn unit_sphere_mesh() -> &'static UnitSphereMesh {
	static MESH: OnceLock<UnitSphereMesh> = OnceLock::new();
	MESH.get_or_init(|| {
		const STACKS: usize = 6;
		const SLICES: usize = 12;
		let mut verts = Vec::with_capacity(2 + (STACKS - 1) * SLICES);
		let mut faces = Vec::with_capacity(2 * SLICES + (STACKS - 2) * SLICES * 2);

		// North pole (index 0)
		verts.push([0.0, 1.0, 0.0]);
		// Intermediate latitude rings
		for s in 1..STACKS {
			let phi = std::f32::consts::PI * (s as f32 / STACKS as f32);
			let y = phi.cos();
			let r = phi.sin();
			for k in 0..SLICES {
				let theta = std::f32::consts::TAU * (k as f32 / SLICES as f32);
				verts.push([r * theta.cos(), y, r * theta.sin()]);
			}
		}
		// South pole
		let south = verts.len();
		verts.push([0.0, -1.0, 0.0]);

		// Top cap
		for k in 0..SLICES {
			let next = (k + 1) % SLICES;
			faces.push([0, 1 + next, 1 + k]);
		}
		// Middle quad bands
		for s in 0..(STACKS - 2) {
			let row0 = 1 + s * SLICES;
			let row1 = row0 + SLICES;
			for k in 0..SLICES {
				let next = (k + 1) % SLICES;
				faces.push([row0 + k, row0 + next, row1 + next]);
				faces.push([row0 + k, row1 + next, row1 + k]);
			}
		}
		// Bottom cap
		let last_row = 1 + (STACKS - 2) * SLICES;
		for k in 0..SLICES {
			let next = (k + 1) % SLICES;
			faces.push([south, last_row + k, last_row + next]);
		}

		UnitSphereMesh { verts, faces }
	})
}

enum DrawPrimitive {
	BoneFacet {
		pts: [[f32; 2]; 3],
		fill: u32,
		edge: Option<(u32, f32)>,
		depth: f32,
	},
	JointFacet {
		pts: [[f32; 2]; 3],
		colors: [u32; 3],
		depth: f32,
	},
	AxisLine {
		a: [f32; 2],
		b: [f32; 2],
		color: u32,
		thickness: f32,
		depth: f32,
	},
}

impl DrawPrimitive {
	#[inline]
	fn depth(&self) -> f32 {
		match *self {
			Self::BoneFacet { depth, .. }
			| Self::JointFacet { depth, .. }
			| Self::AxisLine { depth, .. } => depth,
		}
	}
}

#[inline]
fn project_point(p: Vec3, vp: &Mat4, rect: PixelRect) -> Option<([f32; 2], f32)> {
	let m = &vp.m;
	let cx = p.x * m[0][0] + p.y * m[1][0] + p.z * m[2][0] + m[3][0];
	let cy = p.x * m[0][1] + p.y * m[1][1] + p.z * m[2][1] + m[3][1];
	let cz = p.x * m[0][2] + p.y * m[1][2] + p.z * m[2][2] + m[3][2];
	let cw = p.x * m[0][3] + p.y * m[1][3] + p.z * m[2][3] + m[3][3];
	if !cw.is_finite() || cw <= 1.0e-5 {
		return None;
	}
	let inv_w = 1.0 / cw;
	let ndc_x = cx * inv_w;
	let ndc_y = cy * inv_w;
	let ndc_z = cz * inv_w;
	if !ndc_x.is_finite() || !ndc_y.is_finite() || !ndc_z.is_finite() {
		return None;
	}
	Some((
		[
			rect.x as f32 + (ndc_x * 0.5 + 0.5) * rect.w as f32,
			rect.y as f32 + (ndc_y * 0.5 + 0.5) * rect.h as f32,
		],
		ndc_z,
	))
}

#[inline]
fn world_pos(mat: &Mat4) -> Vec3 {
	Vec3 {
		x: mat.m[3][0],
		y: mat.m[3][1],
		z: mat.m[3][2],
	}
}

#[inline]
fn axis_from_row(mat: &Mat4, row: usize) -> Option<Vec3> {
	Vec3 {
		x: mat.m[row][0],
		y: mat.m[row][1],
		z: mat.m[row][2],
	}
	.try_normalized()
}

/// Transform a baked joint-local bind frame `[u_local, v_local, axis_local]`
/// into world space using the joint's live orthonormalized rotation rows.
fn world_bind_frame(world: &Mat4, local: Option<[Vec3; 3]>) -> (Vec3, Vec3, Vec3) {
	let rx = axis_from_row(world, 0).unwrap_or(Vec3 {
		x: 1.0,
		y: 0.0,
		z: 0.0,
	});
	let raw_y = Vec3 {
		x: world.m[1][0],
		y: world.m[1][1],
		z: world.m[1][2],
	};
	let ry = (raw_y - rx * raw_y.dot(rx))
		.try_normalized()
		.unwrap_or_else(|| {
			let fallback = if rx.y.abs() < 0.9 {
				Vec3 {
					x: 0.0,
					y: 1.0,
					z: 0.0,
				}
			} else {
				Vec3 {
					x: 0.0,
					y: 0.0,
					z: 1.0,
				}
			};
			fallback.cross(rx).try_normalized().unwrap_or(Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0,
			})
		});
	let rz = rx.cross(ry).try_normalized().unwrap_or(Vec3 {
		x: 0.0,
		y: 0.0,
		z: 1.0,
	});
	let Some([u_l, v_l, a_l]) = local else {
		return (rx, rz, ry);
	};
	let to_world = |l: Vec3| rx * l.x + ry * l.y + rz * l.z;
	let axis = to_world(a_l).try_normalized().unwrap_or(ry);
	let raw_u = to_world(u_l);
	let u = (raw_u - axis * raw_u.dot(axis))
		.try_normalized()
		.unwrap_or_else(|| {
			let (bu, _) = bone_cross_basis(world, axis);
			bu
		});
	let v = axis.cross(u).try_normalized().unwrap_or(to_world(v_l));
	(u, v, axis)
}

/// Build an orthonormal basis `(u, v)` perpendicular to `dir`, anchored to the
/// parent joint's world rotation so the octahedral pyramid twists naturally
/// with joint rotation (1:1 Unreal / Maya behavior).
fn bone_cross_basis(parent_world: &Mat4, dir: Vec3) -> (Vec3, Vec3) {
	let candidates = [
		axis_from_row(parent_world, 1),
		axis_from_row(parent_world, 2),
		axis_from_row(parent_world, 0),
		Some(Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		}),
		Some(Vec3 {
			x: 1.0,
			y: 0.0,
			z: 0.0,
		}),
	];
	let mut best = Vec3 {
		x: 0.0,
		y: 1.0,
		z: 0.0,
	};
	let mut best_dot = 2.0_f32;
	for cand in candidates.into_iter().flatten() {
		let d = cand.dot(dir).abs();
		if d < best_dot {
			best_dot = d;
			best = cand;
			if d < 0.75 {
				break;
			}
		}
	}
	let u = best.cross(dir).try_normalized().unwrap_or(Vec3 {
		x: 1.0,
		y: 0.0,
		z: 0.0,
	});
	let v = dir.cross(u).try_normalized().unwrap_or(Vec3 {
		x: 0.0,
		y: 0.0,
		z: 1.0,
	});
	(u, v)
}

#[inline]
fn screen_cross(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
	(b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn shade_normal(
	normal: Vec3,
	base_rgb: [f32; 3],
	key_dir: Vec3,
	fill_dir: Vec3,
	alpha: f32,
) -> u32 {
	let ndl_key = normal.dot(key_dir).max(0.0);
	let ndl_fill = normal.dot(fill_dir).max(0.0);
	// Soft Maya/Unreal hemisphere + directional specular-lift shading.
	let lum = (0.34 + 0.56 * ndl_key + 0.16 * ndl_fill).clamp(0.24, 1.18);
	col_from_f32([
		(base_rgb[0] * lum).clamp(0.0, 1.0),
		(base_rgb[1] * lum).clamp(0.0, 1.0),
		(base_rgb[2] * lum).clamp(0.0, 1.0),
		alpha,
	])
}

fn joint_highlight(node_opt: Option<usize>, opts: SkeletonOverlayOptions<'_>) -> JointHighlight {
	let Some(node_idx) = node_opt else {
		return JointHighlight::Normal;
	};
	if opts.primary_node == Some(node_idx) {
		return JointHighlight::Primary;
	}
	if opts.selected_nodes.contains(&node_idx) {
		return JointHighlight::Selected;
	}
	if opts.hovered_node == Some(node_idx) {
		return JointHighlight::Hovered;
	}
	JointHighlight::Normal
}

fn joint_world_radius(
	skeleton: &SceneSkeleton,
	index: usize,
	opts: SkeletonOverlayOptions<'_>,
) -> f32 {
	let radius = opts
		.uniform_radius
		.filter(|&radius| radius.is_finite() && radius > 0.0)
		.map_or_else(
			|| {
				skeleton
					.joint_display_radii
					.get(index)
					.copied()
					.unwrap_or(0.015)
			},
			|radius| radius * skeleton.rest_scale * 0.008,
		);
	radius
		* if opts.bone_scale > 0.0 {
			opts.bone_scale
		} else {
			1.0
		}
}

/// Draw all skeletons in `animation` using Unreal Engine / Autodesk Maya 1:1
/// shaded octahedral bone pyramids and joint spheres.
pub fn draw_skeletons(
	frame: &mut Frame<'_>,
	white: Texel,
	animation: &SceneAnimation,
	camera: &Camera,
	rect: PixelRect,
	scale: f32,
	opts: SkeletonOverlayOptions<'_>,
) {
	if !animation.has_skeletons() || rect.w == 0 || rect.h == 0 {
		return;
	}
	let vp = camera.get_view_projection_matrix();
	let cam_tr = camera.transform();
	let cam_pos = cam_tr.position();
	let cam_right = cam_tr.right();
	let cam_up = cam_tr.up();
	let cam_back = -cam_tr.forward();
	let perspective = camera.projection() == CameraProjection::Perspective;
	// Camera-relative key light (upper-right-front) + cool back-left fill.
	let key_dir = (cam_right * 0.45 + cam_up * 0.70 + cam_back * 0.55)
		.try_normalized()
		.unwrap_or(cam_back);
	let fill_dir = (cam_right * -0.60 + cam_up * -0.25 + cam_back * 0.40)
		.try_normalized()
		.unwrap_or(cam_back);

	let alpha = if opts.opacity > 0.0 {
		opts.opacity.clamp(0.05, 1.0)
	} else {
		1.0
	};
	let edge_width = (1.0 * scale).max(1.0);

	let sphere_mesh = unit_sphere_mesh();
	let mut sphere_w_verts = vec![Vec3::default(); sphere_mesh.verts.len()];
	let mut sphere_s_verts = vec![None; sphere_mesh.verts.len()];
	let mut primitives: Vec<DrawPrimitive> = Vec::new();

	for (skel_idx, skel_entry) in animation.skeletons.iter().enumerate() {
		let worlds = animation.skeleton_world_matrices(skel_idx);
		let joint_count = skel_entry.skeleton.joint_count().min(worlds.len());
		if joint_count == 0 {
			continue;
		}
		let joint_world_r = |idx| joint_world_radius(skel_entry, idx, opts);

		// 1. Emit Unreal Engine 4-sided tapered bone pyramids strictly between the
		//    start and end joint spheres (base tangent to start sphere edge, tip on
		//    end sphere edge, zero intersection; only the tip moves when joints move).
		let edges = if opts.highlighted_only {
			&[]
		} else {
			skel_entry.skeleton.bone_edges()
		};
		for edge in edges {
			let p_idx = edge.parent as usize;
			let c_idx = edge.child as usize;
			if p_idx >= joint_count || c_idx >= joint_count {
				continue;
			}
			let p_world = world_pos(&worlds[p_idx]);
			let c_world = world_pos(&worlds[c_idx]);
			let diff = c_world - p_world;
			let len = diff.length();
			let r_p = joint_world_r(p_idx);
			let r_c = joint_world_r(c_idx);
			// Skip pyramid if spheres touch or overlap (no gap between them).
			if !len.is_finite() || len <= r_p + r_c + 1.0e-5 {
				continue;
			}
			let dir = diff * (1.0 / len);
			// Lock pyramid base `(u, v)` to the parent joint's rotated bind-pose
			// frame so its 4 corners stay aligned with the sphere's 0°/90°/180°/270°
			// meridians.
			let (u_bind, _, _) = world_bind_frame(
				&worlds[p_idx],
				skel_entry.joint_bind_frames.get(p_idx).copied(),
			);
			let (u, v) = if let Some(u_proj) = (u_bind - dir * u_bind.dot(dir)).try_normalized() {
				let v_proj = dir.cross(u_proj).try_normalized().unwrap_or(Vec3 {
					x: 0.0,
					y: 0.0,
					z: 1.0,
				});
				(u_proj, v_proj)
			} else {
				bone_cross_basis(&worlds[p_idx], dir)
			};

			// Pyramid sits cleanly between the two spheres without intersecting either:
			// - Base plane tangent to start sphere at `p_world + dir * r_p`, half-width `r_p`
			// - Tip vertex on the near edge of the end sphere at `c_world - dir * r_c`
			let base_center = p_world + dir * r_p;
			let tip = c_world - dir * r_c;
			let interior = (base_center + tip) * 0.5;
			let c0 = base_center + u * r_p;
			let c1 = base_center + v * r_p;
			let c2 = base_center - u * r_p;
			let c3 = base_center - v * r_p;

			let Some((st, dt)) = project_point(tip, &vp, rect) else {
				continue;
			};
			let (Some((s0, d0)), Some((s1, d1)), Some((s2, d2)), Some((s3, d3))) = (
				project_point(c0, &vp, rect),
				project_point(c1, &vp, rect),
				project_point(c2, &vp, rect),
				project_point(c3, &vp, rect),
			) else {
				continue;
			};

			// Bone inherits its driving parent joint's highlight and uses the exact
			// same base color and opacity as the joint sphere.
			let hl = joint_highlight(skel_entry.joint_nodes.get(p_idx).copied().flatten(), opts);
			let base_rgb = hl.base_rgb();
			let edge_col = hl.edge_rgba(alpha);

			// 4 tapered shaft facets (with crisp ridge + base perimeter edges) plus
			// 2 solid base-cap triangles (no diagonal crease) closing the pyramid.
			let facets = [
				([c0, c1, tip], [s0, s1, st], [d0, d1, dt], true),
				([c1, c2, tip], [s1, s2, st], [d1, d2, dt], true),
				([c2, c3, tip], [s2, s3, st], [d2, d3, dt], true),
				([c3, c0, tip], [s3, s0, st], [d3, d0, dt], true),
				([c0, c2, c1], [s0, s2, s1], [d0, d2, d1], false),
				([c0, c3, c2], [s0, s3, s2], [d0, d3, d2], false),
			];

			for (w_tri, s_tri, depths, draw_edges) in facets {
				if screen_cross(s_tri[0], s_tri[1], s_tri[2]).abs() <= 0.05 {
					continue;
				}
				// True outward-facing 3D world normal (strictly pointing away from `interior`).
				let Some(mut normal) = (w_tri[1] - w_tri[0])
					.cross(w_tri[2] - w_tri[0])
					.try_normalized()
				else {
					continue;
				};
				let tri_center = (w_tri[0] + w_tri[1] + w_tri[2]) * (1.0 / 3.0);
				if normal.dot(tri_center - interior) < 0.0 {
					normal = -normal;
				}
				// True 3D back-face cull: keep only exterior facets facing the camera.
				if normal.dot(cam_pos - tri_center) <= 0.0 {
					continue;
				}
				let fill = shade_normal(normal, base_rgb, key_dir, fill_dir, alpha);
				let avg_depth = (depths[0] + depths[1] + depths[2]) * (1.0 / 3.0);
				let draw_pts = if screen_cross(s_tri[0], s_tri[1], s_tri[2]) < 0.0 {
					[s_tri[0], s_tri[2], s_tri[1]]
				} else {
					s_tri
				};
				primitives.push(DrawPrimitive::BoneFacet {
					pts: draw_pts,
					fill,
					edge: draw_edges.then_some((edge_col, edge_width)),
					depth: avg_depth,
				});
			}
		}

		// 2. Emit smooth true-3D Unreal joint spheres (fixed creation-time radius,
		//    oriented to the joint's rotated bind-pose bone axis so north/south
		//    poles meet the outgoing pyramid base and incoming pyramid tip) + LRA.
		for (j, world) in worlds.iter().enumerate().take(joint_count) {
			let pos = world_pos(world);
			let node_opt = skel_entry.joint_nodes.get(j).copied().flatten();
			let hl = joint_highlight(node_opt, opts);
			if opts.highlighted_only && hl == JointHighlight::Normal {
				continue;
			}
			let world_r = joint_world_r(j);
			let (u_s, v_s, axis_s) =
				world_bind_frame(world, skel_entry.joint_bind_frames.get(j).copied());
			let sphere_rgb = hl.base_rgb();
			let mut any_visible = false;
			for (k, v) in sphere_mesh.verts.iter().enumerate() {
				// Map sphere local `(x, y_pole, z)` -> `(u_s, axis_s, v_s)` so:
				// - north pole `(0, +1, 0)` aligns with `+axis_s` (outgoing pyramid base)
				// - south pole `(0, -1, 0)` aligns with `-axis_s` (incoming pyramid tip)
				// - 0°/90°/180°/270° meridians align with `±u_s, ±v_s` (pyramid corners)
				let normal = u_s * v[0] + axis_s * v[1] + v_s * v[2];
				let wp = pos + normal * world_r;
				sphere_w_verts[k] = wp;
				if let Some((screen, depth)) = project_point(wp, &vp, rect) {
					let color = shade_normal(normal, sphere_rgb, key_dir, fill_dir, alpha);
					sphere_s_verts[k] = Some((screen, depth, color));
					any_visible = true;
				} else {
					sphere_s_verts[k] = None;
				}
			}
			if !any_visible {
				continue;
			}

			for &[i0, i1, i2] in &sphere_mesh.faces {
				let (Some((s0, d0, c0)), Some((s1, d1, c1)), Some((s2, d2, c2))) =
					(sphere_s_verts[i0], sphere_s_verts[i1], sphere_s_verts[i2])
				else {
					continue;
				};
				let s_cross = screen_cross(s0, s1, s2);
				if s_cross.abs() <= 0.015 {
					continue;
				}
				let w0 = sphere_w_verts[i0];
				let w1 = sphere_w_verts[i1];
				let w2 = sphere_w_verts[i2];
				let tri_center = (w0 + w1 + w2) * (1.0 / 3.0);
				// Use the geometric face normal for culling, not the smooth lighting normals.
				let mut face_normal = (w1 - w0).cross(w2 - w0);
				if face_normal.dot(tri_center - pos) < 0.0 {
					face_normal = -face_normal;
				}
				let to_camera = if perspective {
					cam_pos - tri_center
				} else {
					cam_back
				};
				if face_normal.dot(to_camera) <= 0.0 {
					continue;
				}
				let (pts, colors) = if s_cross < 0.0 {
					([s0, s2, s1], [c0, c2, c1])
				} else {
					([s0, s1, s2], [c0, c1, c2])
				};
				primitives.push(DrawPrimitive::JointFacet {
					pts,
					colors,
					depth: (d0 + d1 + d2) * (1.0 / 3.0),
				});
			}

			// Emit the 3 orthogonal great-circle wireframe rings over the shaded
			// joint sphere (horizontal equatorial ring + two vertical front/side
			// meridian rings, matching the GPU instanced overlay).
			const RING_SEGS: usize = 12;
			let ring_col = hl.edge_rgba(alpha);
			let ring_axes = [(u_s, v_s), (u_s, axis_s), (v_s, axis_s)];
			for (axis_a, axis_b) in ring_axes {
				for seg in 0..RING_SEGS {
					let t0 = std::f32::consts::TAU * (seg as f32 / RING_SEGS as f32);
					let t1 = std::f32::consts::TAU * ((seg + 1) as f32 / RING_SEGS as f32);
					let n0 = axis_a * t0.cos() + axis_b * t0.sin();
					let n1 = axis_a * t1.cos() + axis_b * t1.sin();
					let n_mid = (n0 + n1) * 0.5;
					let w0 = pos + n0 * world_r;
					let w1 = pos + n1 * world_r;
					let w_mid = (w0 + w1) * 0.5;
					let to_camera = if perspective {
						cam_pos - w_mid
					} else {
						cam_back
					};
					if n_mid.dot(to_camera) < -0.05 {
						continue;
					}
					let (Some((s0, d0)), Some((s1, d1))) =
						(project_point(w0, &vp, rect), project_point(w1, &vp, rect))
					else {
						continue;
					};
					let dx = s1[0] - s0[0];
					let dy = s1[1] - s0[1];
					let seg_len = (dx * dx + dy * dy).sqrt();
					if seg_len <= 0.5 {
						continue;
					}
					let half_w = edge_width * 0.5;
					let nx = (-dy / seg_len) * half_w;
					let ny = (dx / seg_len) * half_w;
					let q0 = [s0[0] + nx, s0[1] + ny];
					let q1 = [s1[0] + nx, s1[1] + ny];
					let q2 = [s1[0] - nx, s1[1] - ny];
					let q3 = [s0[0] - nx, s0[1] - ny];
					let ring_depth = (d0 + d1) * 0.5 - 1.5e-5;
					let colors = [ring_col; 3];
					primitives.push(DrawPrimitive::JointFacet {
						pts: [q0, q1, q2],
						colors,
						depth: ring_depth,
					});
					primitives.push(DrawPrimitive::JointFacet {
						pts: [q0, q2, q3],
						colors,
						depth: ring_depth,
					});
				}
			}

			// Draw Local Rotation Axes (RGB triad) on the primary selected joint or all joints if enabled.
			if (opts.show_joint_axes || hl == JointHighlight::Primary)
				&& let Some((center, depth)) = project_point(pos, &vp, rect)
			{
				let axis_len = world_r * 4.2;
				let axis_colors = [
					hex_rgba(0xE84C_3DFF),
					hex_rgba(0x44C7_67FF),
					hex_rgba(0x3B8E_EAFF),
				];
				for (axis_idx, color) in axis_colors.into_iter().enumerate() {
					if let Some(dir) = axis_from_row(world, axis_idx)
						&& let Some((tip, tip_d)) = project_point(pos + dir * axis_len, &vp, rect)
					{
						primitives.push(DrawPrimitive::AxisLine {
							a: center,
							b: tip,
							color,
							thickness: (1.75 * scale).max(1.2),
							depth: depth.min(tip_d) - 2.0e-5,
						});
					}
				}
			}
		}
	}

	// 3. Sort far-to-near (larger Vulkan NDC depth first) for clean 3D occlusion.
	primitives.sort_unstable_by(|a, b| b.depth().total_cmp(&a.depth()));

	// Clip strictly inside the viewport rectangle.
	let clip_rect = crate::imgui::Rect::new(
		[rect.x as f32, rect.y as f32],
		[
			(rect.x + rect.w as i32) as f32,
			(rect.y + rect.h as i32) as f32,
		],
	);
	frame.push_clip_rect(clip_rect, true);
	for prim in &primitives {
		match *prim {
			DrawPrimitive::BoneFacet {
				pts, fill, edge, ..
			} => {
				frame.convex_poly_filled_solid(&pts, fill, white);
				if let Some((edge_col, width)) = edge {
					frame.line(pts[0], pts[1], edge_col, width, white);
					frame.line(pts[1], pts[2], edge_col, width, white);
					frame.line(pts[2], pts[0], edge_col, width, white);
				}
			}
			DrawPrimitive::JointFacet { pts, colors, .. } => {
				frame.triangle_filled_multicolor(pts, colors, white);
			}
			DrawPrimitive::AxisLine {
				a,
				b,
				color,
				thickness,
				..
			} => {
				frame.line(a, b, color, thickness, white);
			}
		}
	}
	frame.pop_clip_rect();
}

/// Build GPU instanced 3D skeleton overlay records (joint spheres, tapered
/// octahedral bone pyramids, and LRA line triads) matching [`draw_skeletons`]
/// 1:1 in geometry and Unreal Persona shading, without CPU triangle projection
/// or per-facet sorting.
pub(crate) fn build_skeleton_overlay_payload(
	animation: &SceneAnimation,
	camera: &Camera,
	scale: f32,
	opts: SkeletonOverlayOptions<'_>,
) -> Option<crate::render::renderer::SceneOverlayPayload> {
	if !animation.has_skeletons() {
		return None;
	}
	let cam_tr = camera.transform();
	let cam_right = cam_tr.right();
	let cam_up = cam_tr.up();
	let cam_back = -cam_tr.forward();
	let key_dir = (cam_right * 0.45 + cam_up * 0.70 + cam_back * 0.55)
		.try_normalized()
		.unwrap_or(cam_back);
	let fill_dir = (cam_right * -0.60 + cam_up * -0.25 + cam_back * 0.40)
		.try_normalized()
		.unwrap_or(cam_back);
	let alpha = if opts.opacity > 0.0 {
		opts.opacity.clamp(0.05, 1.0)
	} else {
		1.0
	};
	let edge_width_px = (1.25 * scale).max(1.0);

	let mut sphere_instances: Vec<[f32; 20]> = Vec::new();
	let mut bone_instances: Vec<[f32; 20]> = Vec::new();
	let mut line_vertices: Vec<[f32; 9]> = Vec::new();

	for (skel_idx, skel_entry) in animation.skeletons.iter().enumerate() {
		let worlds = animation.skeleton_world_matrices(skel_idx);
		let joint_count = skel_entry.skeleton.joint_count().min(worlds.len());
		if joint_count == 0 {
			continue;
		}
		let joint_world_r = |idx| joint_world_radius(skel_entry, idx, opts);

		let edges = if opts.highlighted_only {
			&[]
		} else {
			skel_entry.skeleton.bone_edges()
		};
		for edge in edges {
			let p_idx = edge.parent as usize;
			let c_idx = edge.child as usize;
			if p_idx >= joint_count || c_idx >= joint_count {
				continue;
			}
			let p_world = world_pos(&worlds[p_idx]);
			let c_world = world_pos(&worlds[c_idx]);
			let diff = c_world - p_world;
			let len = diff.length();
			let r_p = joint_world_r(p_idx);
			let r_c = joint_world_r(c_idx);
			if !len.is_finite() || len <= r_p + r_c + 1.0e-5 {
				continue;
			}
			let dir = diff * (1.0 / len);
			let (u_bind, _, _) = world_bind_frame(
				&worlds[p_idx],
				skel_entry.joint_bind_frames.get(p_idx).copied(),
			);
			let (u, v) = if let Some(u_proj) = (u_bind - dir * u_bind.dot(dir)).try_normalized() {
				let v_proj = dir.cross(u_proj).try_normalized().unwrap_or(Vec3 {
					x: 0.0,
					y: 0.0,
					z: 1.0,
				});
				(u_proj, v_proj)
			} else {
				bone_cross_basis(&worlds[p_idx], dir)
			};
			let base_center = p_world + dir * r_p;
			let tip = c_world - dir * r_c;
			let span = tip - base_center;
			let v_rh = if u.cross(span).dot(v) < 0.0 { -v } else { v };
			let hl = joint_highlight(skel_entry.joint_nodes.get(p_idx).copied().flatten(), opts);
			let base_rgb = hl.base_rgb();
			let edge_rgb = hl.edge_rgb();
			bone_instances.push([
				u.x * r_p,
				span.x,
				v_rh.x * r_p,
				base_center.x,
				u.y * r_p,
				span.y,
				v_rh.y * r_p,
				base_center.y,
				u.z * r_p,
				span.z,
				v_rh.z * r_p,
				base_center.z,
				base_rgb[0],
				base_rgb[1],
				base_rgb[2],
				alpha,
				edge_rgb[0],
				edge_rgb[1],
				edge_rgb[2],
				1.0,
			]);
		}

		for (j, world) in worlds.iter().enumerate().take(joint_count) {
			let pos = world_pos(world);
			let node_opt = skel_entry.joint_nodes.get(j).copied().flatten();
			let hl = joint_highlight(node_opt, opts);
			if opts.highlighted_only && hl == JointHighlight::Normal {
				continue;
			}
			let world_r = joint_world_r(j);
			if !world_r.is_finite() || world_r <= 0.0 {
				continue;
			}
			let (u_s, v_s, axis_s) =
				world_bind_frame(world, skel_entry.joint_bind_frames.get(j).copied());
			let v_rh = if u_s.cross(axis_s).dot(v_s) < 0.0 {
				-v_s
			} else {
				v_s
			};
			let base_rgb = hl.base_rgb();
			let edge_rgb = hl.edge_rgb();
			sphere_instances.push([
				u_s.x * world_r,
				axis_s.x * world_r,
				v_rh.x * world_r,
				pos.x,
				u_s.y * world_r,
				axis_s.y * world_r,
				v_rh.y * world_r,
				pos.y,
				u_s.z * world_r,
				axis_s.z * world_r,
				v_rh.z * world_r,
				pos.z,
				base_rgb[0],
				base_rgb[1],
				base_rgb[2],
				alpha,
				edge_rgb[0],
				edge_rgb[1],
				edge_rgb[2],
				1.0,
			]);
			if opts.show_joint_axes || hl == JointHighlight::Primary {
				let axis_len = world_r * 4.2;
				let axis_colors = [
					[
						0xE8 as f32 / 255.0,
						0x4C as f32 / 255.0,
						0x3D as f32 / 255.0,
					],
					[
						0x44 as f32 / 255.0,
						0xC7 as f32 / 255.0,
						0x67 as f32 / 255.0,
					],
					[
						0x3B as f32 / 255.0,
						0x8E as f32 / 255.0,
						0xEA as f32 / 255.0,
					],
				];
				for (axis_idx, rgb) in axis_colors.into_iter().enumerate() {
					if let Some(dir) = axis_from_row(world, axis_idx) {
						let tip = pos + dir * axis_len;
						line_vertices.push([pos.x, pos.y, pos.z, 1.0, 0.0, 0.0, rgb[0], rgb[1], rgb[2]]);
						line_vertices.push([tip.x, tip.y, tip.z, 1.0, 0.0, 0.0, rgb[0], rgb[1], rgb[2]]);
					}
				}
			}
		}
	}

	let payload = crate::render::renderer::SceneOverlayPayload {
		sphere_instances,
		bone_instances,
		line_vertices,
		key_dir: [key_dir.x, key_dir.y, key_dir.z],
		fill_dir: [fill_dir.x, fill_dir.y, fill_dir.z],
		edge_width_px,
		xray: opts.xray,
	};
	(!payload.is_empty()).then_some(payload)
}

/// Pick the closest skeleton joint or bone shaft under screen coordinate `mouse`.
///
/// Clicking a bone pyramid selects its driving parent joint (Unreal / Maya convention).
/// Returns the picked `Scene::nodes` index if a joint was hit.
pub fn pick_skeleton_joint(
	animation: &SceneAnimation,
	camera: &Camera,
	rect: PixelRect,
	scale: f32,
	mouse: [f32; 2],
	opts: SkeletonOverlayOptions<'_>,
	is_visible: impl Fn(usize) -> bool,
) -> Option<usize> {
	if !animation.has_skeletons() || !rect.contains(mouse[0], mouse[1]) {
		return None;
	}
	let vp = camera.get_view_projection_matrix();
	let hit_radius_px = (9.5 * scale).max(7.0);
	let bone_hit_px = (7.5 * scale).max(5.5);
	let ray = camera.try_view_ray(
		Viewport {
			x: rect.x as f32,
			y: rect.y as f32,
			width: rect.w as f32,
			height: rect.h as f32,
			min_depth: 0.0,
			max_depth: 1.0,
		},
		mouse[0],
		mouse[1],
		INVERSE_TOLERANCE,
	);

	let mut best_joint: Option<(usize, f32, f32)> = None; // (node_idx, depth, dist_px)

	for (skel_idx, skel_entry) in animation.skeletons.iter().enumerate() {
		let worlds = animation.skeleton_world_matrices(skel_idx);
		let joint_count = skel_entry.skeleton.joint_count().min(worlds.len());

		// 1. Direct joint ball hits take priority over bone shafts.
		for (j, world) in worlds.iter().enumerate().take(joint_count) {
			let Some(node_idx) = skel_entry.joint_nodes.get(j).copied().flatten() else {
				continue;
			};
			if !is_visible(node_idx) {
				continue;
			}
			let position = world_pos(world);
			let Some((center, depth)) = project_point(position, &vp, rect) else {
				continue;
			};
			let dx = mouse[0] - center[0];
			let dy = mouse[1] - center[1];
			let dist = (dx * dx + dy * dy).sqrt();
			let sphere_hit = (!opts.highlighted_only
				|| joint_highlight(Some(node_idx), opts) != JointHighlight::Normal)
				&& ray.as_ref().is_some_and(|ray| {
					let offset = position - ray.origin;
					let closest = offset.dot(ray.direction).max(0.0);
					(offset - ray.direction * closest).length() <= joint_world_radius(skel_entry, j, opts)
				});
			if (0.0..=1.0).contains(&depth) && (dist <= hit_radius_px || sphere_hit) {
				let better = best_joint.is_none_or(|(_, bd, bdist)| {
					depth < bd - 1.0e-3 || ((depth - bd).abs() <= 1.0e-3 && dist < bdist)
				});
				if better {
					best_joint = Some((node_idx, depth, dist));
				}
			}
		}
	}
	if best_joint.is_some() || opts.highlighted_only {
		return best_joint.map(|(node_idx, _, _)| node_idx);
	}

	// 2. Fallback: bone shaft segment hit selects the driving parent joint.
	for (skel_idx, skel_entry) in animation.skeletons.iter().enumerate() {
		let worlds = animation.skeleton_world_matrices(skel_idx);
		let joint_count = skel_entry.skeleton.joint_count().min(worlds.len());
		for edge in skel_entry.skeleton.bone_edges() {
			let p_idx = edge.parent as usize;
			let c_idx = edge.child as usize;
			if p_idx >= joint_count || c_idx >= joint_count {
				continue;
			}
			let Some(parent_node) = skel_entry.joint_nodes.get(p_idx).copied().flatten() else {
				continue;
			};
			if !is_visible(parent_node)
				|| skel_entry
					.joint_nodes
					.get(c_idx)
					.copied()
					.flatten()
					.is_some_and(|node| !is_visible(node))
			{
				continue;
			}
			let (Some((pa, da)), Some((pb, db))) = (
				project_point(world_pos(&worlds[p_idx]), &vp, rect),
				project_point(world_pos(&worlds[c_idx]), &vp, rect),
			) else {
				continue;
			};
			let (dist, t) = point_to_segment_dist(mouse, pa, pb);
			if dist <= bone_hit_px {
				let depth = da + (db - da) * t;
				let better = best_joint.is_none_or(|(_, bd, bdist)| {
					depth < bd - 1.0e-3 || ((depth - bd).abs() <= 1.0e-3 && dist < bdist)
				});
				if better {
					best_joint = Some((parent_node, depth, dist));
				}
			}
		}
	}
	best_joint.map(|(node_idx, _, _)| node_idx)
}

#[inline]
fn point_to_segment_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> (f32, f32) {
	let abx = b[0] - a[0];
	let aby = b[1] - a[1];
	let len_sq = abx * abx + aby * aby;
	if len_sq <= 1.0e-6 {
		let dx = p[0] - a[0];
		let dy = p[1] - a[1];
		return ((dx * dx + dy * dy).sqrt(), 0.0);
	}
	let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0);
	let qx = a[0] + abx * t;
	let qy = a[1] + aby * t;
	let dx = p[0] - qx;
	let dy = p[1] - qy;
	((dx * dx + dy * dy).sqrt(), t)
}
