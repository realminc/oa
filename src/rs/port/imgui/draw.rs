//! Indexed geometry and draw commands from Dear ImGui v1.93.1-docking (144727f).
//!
//! imgui_draw.cpp: PrimReserve, PrimRectUV, _OnChangedVtxOffset, PathRect,
//! AddRectFilled, AddRect, AddConvexPolyFilled, AddPolyline, AddCircleFilled,
//! RenderArrow, RenderCheckMark.
//! The caller supplies a clip and texture per primitive instead of mutating
//! the donor's command header stacks. Adjacent compatible draws coalesce.

use super::Texel;

/// Half-open rectangle in ImGui display coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
	pub(crate) min: [f32; 2],
	pub(crate) max: [f32; 2],
}

#[allow(dead_code)]
impl Rect {
	pub const fn new(min: [f32; 2], max: [f32; 2]) -> Self {
		Self { min, max }
	}

	/// Inclusive upper-left corner.
	pub const fn min(self) -> [f32; 2] {
		self.min
	}

	/// Exclusive lower-right corner.
	pub const fn max(self) -> [f32; 2] {
		self.max
	}

	pub fn width(self) -> f32 {
		self.max[0] - self.min[0]
	}

	pub fn height(self) -> f32 {
		self.max[1] - self.min[1]
	}

	/// Midpoint between the minimum and maximum corners.
	pub fn center(self) -> [f32; 2] {
		[
			(self.min[0] + self.max[0]) * 0.5,
			(self.min[1] + self.max[1]) * 0.5,
		]
	}

	pub fn contains(self, point: [f32; 2]) -> bool {
		(0..2).all(|axis| self.min[axis] <= point[axis] && point[axis] < self.max[axis])
	}

	pub(crate) fn intersects(self, other: Self) -> bool {
		(0..2).all(|axis| self.min[axis] < other.max[axis] && self.max[axis] > other.min[axis])
	}

	pub(crate) fn intersection(self, other: Self) -> Option<Self> {
		let min = std::array::from_fn(|axis| self.min[axis].max(other.min[axis]));
		let max = std::array::from_fn(|axis| self.max[axis].min(other.max[axis]));
		(0..2)
			.all(|axis| min[axis] < max[axis])
			.then_some(Self { min, max })
	}

	pub(crate) fn expand(self, delta: [f32; 2]) -> Self {
		Self {
			min: [self.min[0] - delta[0], self.min[1] - delta[1]],
			max: [self.max[0] + delta[0], self.max[1] + delta[1]],
		}
	}
}

/// Bitmask mirroring `ImDrawFlags_RoundCorners*` in Dear ImGui v1.93.1.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RoundCorners(pub(crate) u32);

impl RoundCorners {
	/// Leave all corners square.
	pub const NONE: Self = Self(0);
	pub(crate) const TOP_LEFT: Self = Self(1 << 4);
	pub(crate) const TOP_RIGHT: Self = Self(1 << 5);
	pub(crate) const BOTTOM_LEFT: Self = Self(1 << 6);
	pub(crate) const BOTTOM_RIGHT: Self = Self(1 << 7);
	pub(crate) const TOP: Self = Self(Self::TOP_LEFT.0 | Self::TOP_RIGHT.0);
	pub(crate) const BOTTOM: Self = Self(Self::BOTTOM_LEFT.0 | Self::BOTTOM_RIGHT.0);
	pub(crate) const LEFT: Self = Self(Self::TOP_LEFT.0 | Self::BOTTOM_LEFT.0);
	pub(crate) const RIGHT: Self = Self(Self::TOP_RIGHT.0 | Self::BOTTOM_RIGHT.0);
	pub const ALL: Self = Self(Self::TOP.0 | Self::BOTTOM.0);

	const fn has(self, mask: Self) -> bool {
		(self.0 & mask.0) == mask.0
	}
}

/// Cardinal direction mirroring `ImGuiDir`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Dir {
	Left,
	Right,
	Up,
	Down,
}

/// Opaque identity resolved by the renderer for the current submission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TextureId(pub(crate) u64);

impl TextureId {
	/// Construct a frame-local binding. Pick a value distinct from the atlas IDs
	/// and other images used in the same submission.
	pub const fn new(id: u64) -> Self {
		Self(id)
	}
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Vertex {
	pub(crate) position: [f32; 2],
	pub(crate) uv: [f32; 2],
	/// Dear ImGui IM_COL32 with red in the low byte.
	pub(crate) color: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DrawCmd {
	pub(crate) clip: Rect,
	pub(crate) texture: TextureId,
	pub(crate) first_index: u32,
	pub(crate) vertex_offset: u32,
	pub(crate) count: u32,
}

/// Display-space geometry and its scale to compositor pixels.
#[derive(Clone, Copy)]
pub struct Display {
	/// Display-space upper-left corner.
	pub origin: [f32; 2],
	/// Width and height in display units.
	pub size: [f32; 2],
	/// Framebuffer pixels per display unit on each axis.
	pub framebuffer_scale: [f32; 2],
}

#[derive(Default)]
pub(crate) struct DrawList {
	pub(crate) vertices: Vec<Vertex>,
	pub(crate) indices: Vec<u16>,
	pub(crate) commands: Vec<DrawCmd>,
	vertex_offset: u32,
}

impl DrawList {
	pub(crate) fn clear(&mut self) {
		self.vertices.clear();
		self.indices.clear();
		self.commands.clear();
		self.vertex_offset = 0;
	}

	#[allow(dead_code)]
	pub(crate) fn is_empty(&self) -> bool {
		self.commands.is_empty()
	}

	/// Reserve `vtx_count` vertices within one 16-bit vertex-offset chunk and
	/// return the local base index for `self.indices`.
	fn reserve_chunk(&mut self, vtx_count: usize) -> u16 {
		let mut base = self.vertices.len() - self.vertex_offset as usize;
		if base + vtx_count >= 1 << 16 {
			self.vertex_offset = self.vertices.len() as u32;
			base = 0;
		}
		base as u16
	}

	/// Record `idx_count` newly pushed indices under `(clip, texture)` using
	/// the current `self.vertex_offset`, coalescing adjacent compatible draws.
	fn commit_command(&mut self, first_index: u32, idx_count: u32, texture: TextureId, clip: Rect) {
		if idx_count == 0 {
			return;
		}
		if let Some(command) = self.commands.last_mut()
			&& command.clip == clip
			&& command.texture == texture
			&& command.vertex_offset == self.vertex_offset
		{
			command.count += idx_count;
		} else {
			self.commands.push(DrawCmd {
				clip,
				texture,
				first_index,
				vertex_offset: self.vertex_offset,
				count: idx_count,
			});
		}
	}

	/// Append all commands and geometry from `other` onto `self`, preserving
	/// draw order and 16-bit vertex offsets (for overlay / channel merging).
	pub(crate) fn append(&mut self, other: &Self) {
		if other.commands.is_empty() {
			return;
		}
		let vtx_base = self.vertices.len() as u32;
		let idx_base = self.indices.len() as u32;
		self.vertices.extend_from_slice(&other.vertices);
		self.indices.extend_from_slice(&other.indices);
		for cmd in &other.commands {
			let shifted_vtx_offset = vtx_base + cmd.vertex_offset;
			let shifted_first_index = idx_base + cmd.first_index;
			if let Some(last) = self.commands.last_mut()
				&& last.clip == cmd.clip
				&& last.texture == cmd.texture
				&& last.vertex_offset == shifted_vtx_offset
			{
				last.count += cmd.count;
			} else {
				self.commands.push(DrawCmd {
					clip: cmd.clip,
					texture: cmd.texture,
					first_index: shifted_first_index,
					vertex_offset: shifted_vtx_offset,
					count: cmd.count,
				});
			}
		}
		// Ensure subsequent local draws start a fresh chunk if needed.
		self.vertex_offset = vtx_base + other.vertex_offset;
	}

	pub(crate) fn quad(&mut self, rect: Rect, uv: Rect, color: u32, texture: TextureId, clip: Rect) {
		self.quad_multicolor(rect, uv, [color; 4], texture, clip);
	}

	/// Quad with distinct vertex colors `[top_left, top_right, bottom_right, bottom_left]`.
	pub(crate) fn quad_multicolor(
		&mut self,
		rect: Rect,
		uv: Rect,
		colors: [u32; 4],
		texture: TextureId,
		clip: Rect,
	) {
		if colors.iter().all(|&c| c >> 24 == 0) {
			return;
		}
		let index = self.reserve_chunk(4);
		let first_index = self.indices.len() as u32;
		self
			.indices
			.extend([index, index + 1, index + 2, index, index + 2, index + 3]);
		let corners = |r: Rect| [r.min, [r.max[0], r.min[1]], r.max, [r.min[0], r.max[1]]];
		for ((position, uv), color) in corners(rect).into_iter().zip(corners(uv)).zip(colors) {
			self.vertices.push(Vertex {
				position,
				uv,
				color,
			});
		}
		self.commit_command(first_index, 6, texture, clip);
	}

	pub(crate) fn triangle_filled_multicolor(
		&mut self,
		points: [[f32; 2]; 3],
		colors: [u32; 3],
		white: Texel,
		clip: Rect,
	) {
		if colors.iter().all(|&color| color >> 24 == 0) {
			return;
		}
		let base = self.reserve_chunk(3);
		let first_index = self.indices.len() as u32;
		self.indices.extend([base, base + 1, base + 2]);
		for (position, color) in points.into_iter().zip(colors) {
			self.vertices.push(Vertex {
				position,
				uv: white.uv,
				color,
			});
		}
		self.commit_command(first_index, 3, white.texture, clip);
	}

	/// Arbitrary 4-corner textured quad (`[top_left, top_right, bottom_right, bottom_left]`),
	/// used for perspective-projected 3D text labels on viewport gizmos.
	pub(crate) fn quad_textured_points(
		&mut self,
		positions: [[f32; 2]; 4],
		uv: Rect,
		color: u32,
		texture: TextureId,
		clip: Rect,
	) {
		if color >> 24 == 0 {
			return;
		}
		let index = self.reserve_chunk(4);
		let first_index = self.indices.len() as u32;
		self
			.indices
			.extend([index, index + 1, index + 2, index, index + 2, index + 3]);
		let uvs = [
			uv.min,
			[uv.max[0], uv.min[1]],
			uv.max,
			[uv.min[0], uv.max[1]],
		];
		for (position, uv) in positions.into_iter().zip(uvs) {
			self.vertices.push(Vertex {
				position,
				uv,
				color,
			});
		}
		self.commit_command(first_index, 6, texture, clip);
	}

	/// Convex polygon with clockwise winding and optional 1px AA fringe.
	/// Donor: `imgui_draw.cpp::ImDrawList::AddConvexPolyFilled`.
	pub(crate) fn convex_poly_filled(
		&mut self,
		points: &[[f32; 2]],
		color: u32,
		white: Texel,
		clip: Rect,
		anti_aliased: bool,
	) {
		let n = points.len();
		if n < 3 || color >> 24 == 0 {
			return;
		}
		if !anti_aliased {
			let base = self.reserve_chunk(n);
			let first_index = self.indices.len() as u32;
			for &position in points {
				self.vertices.push(Vertex {
					position,
					uv: white.uv,
					color,
				});
			}
			for i in 2..n {
				self
					.indices
					.extend([base, base + (i - 1) as u16, base + i as u16]);
			}
			self.commit_command(first_index, ((n - 2) * 3) as u32, white.texture, clip);
			return;
		}

		// Anti-aliased fill: inset inner polygon by 0.5px, expand outer fringe
		// by 0.5px with alpha = 0 (Dear ImGui 1px AA fringe convention).
		let col_trans = color & 0x00ff_ffff;
		let half_aa = 0.5_f32;
		let mut normals = Vec::with_capacity(n);
		for i0 in 0..n {
			let i1 = (i0 + 1) % n;
			let dx = points[i1][0] - points[i0][0];
			let dy = points[i1][1] - points[i0][1];
			let len = (dx * dx + dy * dy).sqrt();
			if len > 0.0 {
				normals.push([dy / len, -dx / len]);
			} else {
				normals.push([0.0, 0.0]);
			}
		}

		let base = self.reserve_chunk(n * 2);
		let first_index = self.indices.len() as u32;
		for i1 in 0..n {
			let i0 = if i1 == 0 { n - 1 } else { i1 - 1 };
			let n0 = normals[i0];
			let n1 = normals[i1];
			let mut dm_x = (n0[0] + n1[0]) * 0.5;
			let mut dm_y = (n0[1] + n1[1]) * 0.5;
			let d2 = dm_x * dm_x + dm_y * dm_y;
			if d2 > 0.000_001 {
				let inv_len2 = (1.0 / d2).min(100.0);
				dm_x *= inv_len2;
				dm_y *= inv_len2;
			}
			dm_x *= half_aa;
			dm_y *= half_aa;
			let p = points[i1];
			self.vertices.push(Vertex {
				position: [p[0] - dm_x, p[1] - dm_y],
				uv: white.uv,
				color,
			});
			self.vertices.push(Vertex {
				position: [p[0] + dm_x, p[1] + dm_y],
				uv: white.uv,
				color: col_trans,
			});
		}

		// Inner fan
		for i in 2..n {
			self
				.indices
				.extend([base, base + ((i - 1) * 2) as u16, base + (i * 2) as u16]);
		}
		// Outer AA fringe quads
		for i1 in 0..n {
			let i0 = if i1 == 0 { n - 1 } else { i1 - 1 };
			let in0 = base + (i0 * 2) as u16;
			let out0 = in0 + 1;
			let in1 = base + (i1 * 2) as u16;
			let out1 = in1 + 1;
			self.indices.extend([in1, in0, out0, out0, out1, in1]);
		}
		let idx_count = ((n - 2) * 3 + n * 6) as u32;
		self.commit_command(first_index, idx_count, white.texture, clip);
	}

	/// Stroked polyline with miter clamping and 1px AA fringe.
	/// Donor: `imgui_draw.cpp::ImDrawList::AddPolyline`.
	pub(crate) fn polyline(
		&mut self,
		points: &[[f32; 2]],
		color: u32,
		closed: bool,
		thickness: f32,
		white: Texel,
		clip: Rect,
	) {
		let n = points.len();
		if n < 2 || color >> 24 == 0 || thickness <= 0.0 {
			return;
		}
		let count = if closed { n } else { n - 1 };
		let mut normals = Vec::with_capacity(count);
		for i in 0..count {
			let p0 = points[i];
			let p1 = points[(i + 1) % n];
			let dx = p1[0] - p0[0];
			let dy = p1[1] - p0[1];
			let len = (dx * dx + dy * dy).sqrt();
			if len > 0.0 {
				normals.push([dy / len, -dx / len]);
			} else {
				normals.push([0.0, 0.0]);
			}
		}

		let col_trans = color & 0x00ff_ffff;
		let aa_size = 1.0_f32;
		let half_inner = ((thickness - aa_size) * 0.5).max(0.0);
		let half_outer = half_inner + aa_size;
		let thin = thickness <= aa_size;
		let inner_col = if thin {
			let alpha = (((color >> 24) as f32) * (thickness / aa_size).clamp(0.0, 1.0)) as u32;
			(color & 0x00ff_ffff) | (alpha << 24)
		} else {
			color
		};

		// Compute per-vertex miter offsets.
		let mut miters = Vec::with_capacity(n);
		for i in 0..n {
			let n0 = if i == 0 {
				if closed {
					normals[count - 1]
				} else {
					normals[0]
				}
			} else {
				normals[i - 1]
			};
			let n1 = if i == n - 1 {
				if closed {
					normals[n - 1]
				} else {
					normals[n - 2]
				}
			} else {
				normals[i]
			};
			let mut dm_x = (n0[0] + n1[0]) * 0.5;
			let mut dm_y = (n0[1] + n1[1]) * 0.5;
			let d2 = dm_x * dm_x + dm_y * dm_y;
			if d2 > 0.000_001 {
				// Clamp miter to avoid spikes at sharp angles (Dear ImGui IM_FIXNORMAL2F_MAX_INVLEN2).
				let inv_len2 = (1.0 / d2).min(4.0);
				dm_x *= inv_len2;
				dm_y *= inv_len2;
			}
			miters.push([dm_x, dm_y]);
		}

		// Emit 4 vertices per point: outer_left, inner_left, inner_right, outer_right.
		let base = self.reserve_chunk(n * 4);
		let first_index = self.indices.len() as u32;
		for i in 0..n {
			let p = points[i];
			let m = miters[i];
			let verts = [
				(
					[p[0] + m[0] * half_outer, p[1] + m[1] * half_outer],
					col_trans,
				),
				(
					[p[0] + m[0] * half_inner, p[1] + m[1] * half_inner],
					inner_col,
				),
				(
					[p[0] - m[0] * half_inner, p[1] - m[1] * half_inner],
					inner_col,
				),
				(
					[p[0] - m[0] * half_outer, p[1] - m[1] * half_outer],
					col_trans,
				),
			];
			for (position, c) in verts {
				self.vertices.push(Vertex {
					position,
					uv: white.uv,
					color: c,
				});
			}
		}

		for i in 0..count {
			let a = base + (i * 4) as u16;
			let b = base + (((i + 1) % n) * 4) as u16;
			// Left AA fringe, solid core, right AA fringe (3 quads = 18 indices).
			for strip in 0..3u16 {
				let a0 = a + strip;
				let a1 = a + strip + 1;
				let b0 = b + strip;
				let b1 = b + strip + 1;
				self.indices.extend([a0, b0, b1, a0, b1, a1]);
			}
		}
		self.commit_command(first_index, (count * 18) as u32, white.texture, clip);
	}

	/// Build a clockwise path for a rounded rectangle matching `ImDrawList::PathRect`.
	fn path_rect(rect: Rect, mut rounding: f32, mut corners: RoundCorners) -> Vec<[f32; 2]> {
		if rounding < 0.5 || corners == RoundCorners::NONE {
			return vec![
				rect.min,
				[rect.max[0], rect.min[1]],
				rect.max,
				[rect.min[0], rect.max[1]],
			];
		}
		if corners.0 == 0 {
			corners = RoundCorners::ALL;
		}
		let max_rx = rect.width().abs()
			* if corners.has(RoundCorners::TOP) || corners.has(RoundCorners::BOTTOM) {
				0.5
			} else {
				1.0
			};
		let max_ry = rect.height().abs()
			* if corners.has(RoundCorners::LEFT) || corners.has(RoundCorners::RIGHT) {
				0.5
			} else {
				1.0
			};
		rounding = rounding.min(max_rx).min(max_ry).max(0.0);
		if rounding < 0.5 {
			return vec![
				rect.min,
				[rect.max[0], rect.min[1]],
				rect.max,
				[rect.min[0], rect.max[1]],
			];
		}

		let r_tl = if corners.has(RoundCorners::TOP_LEFT) {
			rounding
		} else {
			0.0
		};
		let r_tr = if corners.has(RoundCorners::TOP_RIGHT) {
			rounding
		} else {
			0.0
		};
		let r_br = if corners.has(RoundCorners::BOTTOM_RIGHT) {
			rounding
		} else {
			0.0
		};
		let r_bl = if corners.has(RoundCorners::BOTTOM_LEFT) {
			rounding
		} else {
			0.0
		};
		let mut path = Vec::with_capacity(20);
		let mut push_arc = |center: [f32; 2], r: f32, a_min: f32, a_max: f32| {
			if r <= 0.0 {
				path.push(center);
				return;
			}
			let segments = arc_segments(r);
			for i in 0..=segments {
				let t = i as f32 / segments as f32;
				let a = a_min + (a_max - a_min) * t;
				path.push([center[0] + a.cos() * r, center[1] + a.sin() * r]);
			}
		};
		use std::f32::consts::{FRAC_PI_2, PI};
		push_arc(
			[rect.min[0] + r_tl, rect.min[1] + r_tl],
			r_tl,
			PI,
			PI + FRAC_PI_2,
		);
		push_arc(
			[rect.max[0] - r_tr, rect.min[1] + r_tr],
			r_tr,
			-FRAC_PI_2,
			0.0,
		);
		push_arc(
			[rect.max[0] - r_br, rect.max[1] - r_br],
			r_br,
			0.0,
			FRAC_PI_2,
		);
		push_arc(
			[rect.min[0] + r_bl, rect.max[1] - r_bl],
			r_bl,
			FRAC_PI_2,
			PI,
		);
		path
	}

	/// Filled rectangle with optional rounded corners.
	/// Donor: `imgui_draw.cpp::ImDrawList::AddRectFilled`.
	pub(crate) fn rect_filled_rounded(
		&mut self,
		rect: Rect,
		color: u32,
		rounding: f32,
		corners: RoundCorners,
		white: Texel,
		clip: Rect,
	) {
		if color >> 24 == 0 || rect.width() <= 0.0 || rect.height() <= 0.0 {
			return;
		}
		if rounding < 0.5 || corners == RoundCorners::NONE {
			let uv = Rect::new(white.uv, white.uv);
			self.quad(rect, uv, color, white.texture, clip);
			return;
		}
		let path = Self::path_rect(rect, rounding, corners);
		self.convex_poly_filled(&path, color, white, clip, true);
	}

	/// Border stroke around `rect` (sharp or rounded).
	/// Donor: `imgui_draw.cpp::ImDrawList::AddRect` (+0.5 / -0.5 pixel-center inset).
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn rect_stroke(
		&mut self,
		rect: Rect,
		color: u32,
		rounding: f32,
		corners: RoundCorners,
		thickness: f32,
		white: Texel,
		clip: Rect,
	) {
		if color >> 24 == 0 || thickness <= 0.0 || rect.width() <= 0.0 || rect.height() <= 0.0 {
			return;
		}
		let inset = Rect {
			min: [rect.min[0] + 0.5, rect.min[1] + 0.5],
			max: [rect.max[0] - 0.5, rect.max[1] - 0.5],
		};
		if inset.width() <= 0.0 || inset.height() <= 0.0 {
			return;
		}
		if rounding < 0.5 || corners == RoundCorners::NONE {
			// Crisp axis-aligned border via 4 exact quads (zero miter bleed).
			let t = thickness.min(rect.width() * 0.5).min(rect.height() * 0.5);
			let uv = Rect::new(white.uv, white.uv);
			let [x0, y0] = rect.min;
			let [x1, y1] = rect.max;
			self.quad(
				Rect::new([x0, y0], [x1, y0 + t]),
				uv,
				color,
				white.texture,
				clip,
			);
			self.quad(
				Rect::new([x0, y1 - t], [x1, y1]),
				uv,
				color,
				white.texture,
				clip,
			);
			if y1 - y0 > 2.0 * t {
				self.quad(
					Rect::new([x0, y0 + t], [x0 + t, y1 - t]),
					uv,
					color,
					white.texture,
					clip,
				);
				self.quad(
					Rect::new([x1 - t, y0 + t], [x1, y1 - t]),
					uv,
					color,
					white.texture,
					clip,
				);
			}
			return;
		}
		let path = Self::path_rect(inset, rounding, corners);
		self.polyline(&path, color, true, thickness, white, clip);
	}

	pub(crate) fn line(
		&mut self,
		a: [f32; 2],
		b: [f32; 2],
		color: u32,
		thickness: f32,
		white: Texel,
		clip: Rect,
	) {
		if color >> 24 == 0 || thickness <= 0.0 {
			return;
		}
		self.polyline(&[a, b], color, false, thickness, white, clip);
	}

	pub(crate) fn triangle_filled(
		&mut self,
		a: [f32; 2],
		b: [f32; 2],
		c: [f32; 2],
		color: u32,
		white: Texel,
		clip: Rect,
	) {
		// Ensure clockwise winding for AA fringe outward normal.
		let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
		let pts = if cross >= 0.0 { [a, b, c] } else { [a, c, b] };
		self.convex_poly_filled(&pts, color, white, clip, true);
	}

	pub(crate) fn circle_filled(
		&mut self,
		center: [f32; 2],
		radius: f32,
		color: u32,
		segments: usize,
		white: Texel,
		clip: Rect,
	) {
		if color >> 24 == 0 || radius <= 0.0 {
			return;
		}
		let segs = if segments == 0 {
			(arc_segments(radius) * 4).max(12)
		} else {
			segments.max(3)
		};
		let mut pts = Vec::with_capacity(segs);
		for i in 0..segs {
			let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
			pts.push([center[0] + a.cos() * radius, center[1] + a.sin() * radius]);
		}
		self.convex_poly_filled(&pts, color, white, clip, true);
	}

	#[allow(clippy::too_many_arguments)]
	pub(crate) fn circle_stroke(
		&mut self,
		center: [f32; 2],
		radius: f32,
		color: u32,
		segments: usize,
		thickness: f32,
		white: Texel,
		clip: Rect,
	) {
		if color >> 24 == 0 || radius <= 0.0 || thickness <= 0.0 {
			return;
		}
		let segs = if segments == 0 {
			(arc_segments(radius) * 4).max(12)
		} else {
			segments.max(3)
		};
		let mut pts = Vec::with_capacity(segs);
		for i in 0..segs {
			let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
			pts.push([center[0] + a.cos() * radius, center[1] + a.sin() * radius]);
		}
		self.polyline(&pts, color, true, thickness, white, clip);
	}

	/// Disclosure / combo / scrollbar arrow aligned with text height.
	/// Donor: `imgui_draw.cpp::ImGui::RenderArrow`.
	pub(crate) fn arrow(
		&mut self,
		pos: [f32; 2],
		size: f32,
		color: u32,
		dir: Dir,
		white: Texel,
		clip: Rect,
	) {
		let h = size;
		let r = h * 0.40;
		let center = [pos[0] + h * 0.5, pos[1] + h * 0.5];
		let (a, b, c) = match dir {
			Dir::Up => (
				[center[0], center[1] - r * 0.75],
				[center[0] + r * 0.866, center[1] + r * 0.75],
				[center[0] - r * 0.866, center[1] + r * 0.75],
			),
			Dir::Down => (
				[center[0] + r * 0.866, center[1] - r * 0.75],
				[center[0], center[1] + r * 0.75],
				[center[0] - r * 0.866, center[1] - r * 0.75],
			),
			Dir::Left => (
				[center[0] + r * 0.75, center[1] + r * 0.866],
				[center[0] - r * 0.75, center[1]],
				[center[0] + r * 0.75, center[1] - r * 0.866],
			),
			Dir::Right => (
				[center[0] - r * 0.75, center[1] - r * 0.866],
				[center[0] + r * 0.75, center[1]],
				[center[0] - r * 0.75, center[1] + r * 0.866],
			),
		};
		self.triangle_filled(a, b, c, color, white, clip);
	}

	/// Checkbox / menu-item checkmark polyline.
	/// Donor: `imgui_draw.cpp::ImGui::RenderCheckMark`.
	pub(crate) fn checkmark(
		&mut self,
		pos: [f32; 2],
		size: f32,
		color: u32,
		white: Texel,
		clip: Rect,
	) {
		let thickness = (size / 5.0).max(1.0);
		let sz = size - thickness * 0.5;
		let ox = pos[0] + thickness * 0.25;
		let oy = pos[1] + thickness * 0.25;
		let third = sz / 3.0;
		let bx = ox + third;
		let by = oy + sz - third * 0.5;
		let pts = [
			[bx - third, by - third],
			[bx, by],
			[bx + third * 2.0, by - third * 2.0],
		];
		self.polyline(&pts, color, false, thickness, white, clip);
	}
}

fn arc_segments(radius: f32) -> usize {
	if radius <= 2.0 {
		3
	} else if radius <= 6.0 {
		4
	} else if radius <= 16.0 {
		6
	} else {
		((radius * 0.4).ceil() as usize).clamp(8, 24)
	}
}

/// Multi-channel splitter mirroring `ImDrawListSplitter` (`imgui_draw.cpp`).
/// Lets callers emit background fills (channel 0) after measuring foreground
/// content (channel 1+) and merge them in strict channel order.
pub(crate) struct DrawChannels {
	pub(crate) channels: Vec<DrawList>,
	pub(crate) current: usize,
}

impl DrawChannels {
	pub(crate) fn new(count: usize) -> Self {
		let count = count.max(1);
		Self {
			channels: (0..count).map(|_| DrawList::default()).collect(),
			current: 0,
		}
	}

	pub(crate) fn set_current(&mut self, channel: usize) {
		self.current = channel.min(self.channels.len() - 1);
	}

	pub(crate) fn current_mut(&mut self) -> &mut DrawList {
		&mut self.channels[self.current]
	}
}
