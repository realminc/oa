//! Stateless mesh math and geometry generation.
//!
//! Operates on [`MeshData`] and [`MeshVertex`]. All construction functions
//! return new values; mutation operations take `&mut MeshData` and leave the
//! mesh unchanged on failure.
//!
//! Donor: `oacpp/source/cpp/include/oa/render/fnMesh.h` (`oa::FnMesh`).
//! Adaptation: C++ static namespace members become module functions;
//! trivial size/count queries (`getVertexCount` etc.) are omitted because
//! callers use `.vertices.len()` and `.indices.len()` directly.

use crate::{
	Error, Result,
	vlm::{Mat4, Ray, Vec3},
};

use super::scene::{MeshData, MeshVertex};

// ── Aabb ──────────────────────────────────────────────────────────────────────

/// Axis-aligned bounding box.
///
/// Donor: `oa::Aabb` in `oacpp/source/cpp/include/oa/render/fnMesh.h`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Aabb {
	/// Minimum corner (smallest X, Y, Z).
	pub min: Vec3,
	/// Maximum corner (largest X, Y, Z).
	pub max: Vec3,
}

impl Aabb {
	/// Return the center of the box.
	pub fn center(self) -> Vec3 {
		Vec3 {
			x: (self.min.x + self.max.x) * 0.5,
			y: (self.min.y + self.max.y) * 0.5,
			z: (self.min.z + self.max.z) * 0.5,
		}
	}

	/// Return the per-axis extent (max − min).
	pub fn extent(self) -> Vec3 {
		Vec3 {
			x: self.max.x - self.min.x,
			y: self.max.y - self.min.y,
			z: self.max.z - self.min.z,
		}
	}

	/// Return the signed volume of the box.
	pub fn volume(self) -> f32 {
		let e = self.extent();
		e.x * e.y * e.z
	}

	/// Return `true` when `point` is within or on the surface of the box.
	pub fn contains(self, point: Vec3) -> bool {
		point.x >= self.min.x
			&& point.x <= self.max.x
			&& point.y >= self.min.y
			&& point.y <= self.max.y
			&& point.z >= self.min.z
			&& point.z <= self.max.z
	}

	/// Expand this box corner-wise to include `other`.
	pub fn expand(&mut self, other: Self) {
		self.min = self.min.min(other.min);
		self.max = self.max.max(other.max);
	}

	/// Return the tight axis-aligned box enclosing `self` under `matrix`.
	///
	/// All eight corners are transformed. The result is conservative:
	/// rotations and shears widen the box.
	pub fn transformed(self, matrix: Mat4) -> Self {
		let first = matrix.transform_point(self.min);
		let mut result = Self {
			min: first,
			max: first,
		};
		for x in [self.min.x, self.max.x] {
			for y in [self.min.y, self.max.y] {
				for z in [self.min.z, self.max.z] {
					let point = matrix.transform_point(Vec3 { x, y, z });
					result.expand(Self {
						min: point,
						max: point,
					});
				}
			}
		}
		result
	}

	/// Return the distance along `ray` to the nearest box surface, or `None`
	/// for a miss. When the origin is inside the box the exit distance is
	/// returned. Delegates to [`Ray::try_intersect_aabb`].
	pub fn try_intersect_ray(self, ray: Ray) -> Option<f32> {
		ray.try_intersect_aabb(self.min, self.max)
	}
}

// ── Geometry generation ───────────────────────────────────────────────────────

/// Create a centered quad (2 triangles, 4 vertices) with top-origin image UVs.
///
/// UV V=0 is the source-image top and world +Y is the quad top.
/// For image/video viewing, pass the pixel dimensions (e.g. 1920, 1080).
///
/// `width` and `height` must be finite and positive.
///
/// Donor: `oa::FnMesh::createQuad`.
///
/// # Errors
///
/// Returns an error for non-finite or non-positive dimensions.
pub fn create_quad(width: f32, height: f32) -> Result<MeshData> {
	if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
		return Err(Error::invalid_argument(
			"render::create_quad requires finite positive width and height",
		));
	}
	let hx = width * 0.5;
	let hy = height * 0.5;
	let n = Vec3 {
		x: 0.0,
		y: 0.0,
		z: 1.0,
	};
	let c = crate::vlm::Vec4 {
		x: 1.0,
		y: 1.0,
		z: 1.0,
		w: 1.0,
	};
	let mut mesh = MeshData {
		vertices: vec![
			MeshVertex {
				position: Vec3 {
					x: -hx,
					y: hy,
					z: 0.0,
				},
				normal: n,
				uv: crate::vlm::Vec2 { x: 0.0, y: 0.0 },
				color: c,
			},
			MeshVertex {
				position: Vec3 {
					x: hx,
					y: hy,
					z: 0.0,
				},
				normal: n,
				uv: crate::vlm::Vec2 { x: 1.0, y: 0.0 },
				color: c,
			},
			MeshVertex {
				position: Vec3 {
					x: hx,
					y: -hy,
					z: 0.0,
				},
				normal: n,
				uv: crate::vlm::Vec2 { x: 1.0, y: 1.0 },
				color: c,
			},
			MeshVertex {
				position: Vec3 {
					x: -hx,
					y: -hy,
					z: 0.0,
				},
				normal: n,
				uv: crate::vlm::Vec2 { x: 0.0, y: 1.0 },
				color: c,
			},
		],
		indices: vec![0, 1, 2, 0, 2, 3],
		bounds: Aabb::default(),
		bounds_dirty: true,
	};
	compute_bounds(&mut mesh);
	Ok(mesh)
}

/// Create a fullscreen NDC quad (2 triangles, 4 vertices) in `[-1, 1]` XY
/// with top-origin image UVs. Used for post-processing passes.
///
/// Donor: `oa::FnMesh::createFullscreenQuad`.
pub fn create_fullscreen_quad() -> MeshData {
	let n = Vec3 {
		x: 0.0,
		y: 0.0,
		z: 1.0,
	};
	let c = crate::vlm::Vec4 {
		x: 1.0,
		y: 1.0,
		z: 1.0,
		w: 1.0,
	};
	let mut mesh = MeshData {
		vertices: vec![
			MeshVertex {
				position: Vec3 {
					x: -1.0,
					y: 1.0,
					z: 0.0,
				},
				normal: n,
				uv: crate::vlm::Vec2 { x: 0.0, y: 0.0 },
				color: c,
			},
			MeshVertex {
				position: Vec3 {
					x: 1.0,
					y: 1.0,
					z: 0.0,
				},
				normal: n,
				uv: crate::vlm::Vec2 { x: 1.0, y: 0.0 },
				color: c,
			},
			MeshVertex {
				position: Vec3 {
					x: 1.0,
					y: -1.0,
					z: 0.0,
				},
				normal: n,
				uv: crate::vlm::Vec2 { x: 1.0, y: 1.0 },
				color: c,
			},
			MeshVertex {
				position: Vec3 {
					x: -1.0,
					y: -1.0,
					z: 0.0,
				},
				normal: n,
				uv: crate::vlm::Vec2 { x: 0.0, y: 1.0 },
				color: c,
			},
		],
		indices: vec![0, 1, 2, 0, 2, 3],
		bounds: Aabb {
			min: Vec3 {
				x: -1.0,
				y: -1.0,
				z: 0.0,
			},
			max: Vec3 {
				x: 1.0,
				y: 1.0,
				z: 0.0,
			},
		},
		bounds_dirty: false,
	};
	compute_bounds(&mut mesh);
	mesh
}

/// Create a 3D axis-aligned cube (12 triangles, 24 vertices, size × size × size).
///
/// Each face has its own four vertices with an outward normal and per-face UVs.
/// `size` must be finite and positive.
///
/// Donor: `oa::FnMesh::createCube`.
///
/// # Errors
///
/// Returns an error for non-finite or non-positive size.
pub fn create_cube(size: f32) -> Result<MeshData> {
	if !size.is_finite() || size <= 0.0 {
		return Err(Error::invalid_argument(
			"render::create_cube requires a finite positive size",
		));
	}
	let h = size * 0.5;
	let c = crate::vlm::Vec4 {
		x: 1.0,
		y: 1.0,
		z: 1.0,
		w: 1.0,
	};
	// 6 faces × 4 vertices each, with explicit normals per face.
	// Winding: CCW when viewed from outside (front-face default).
	let face = |nx: f32, ny: f32, nz: f32, p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]| {
		let n = Vec3 {
			x: nx,
			y: ny,
			z: nz,
		};
		[
			MeshVertex {
				position: Vec3 {
					x: p0[0],
					y: p0[1],
					z: p0[2],
				},
				normal: n,
				uv: crate::vlm::Vec2 { x: 0.0, y: 0.0 },
				color: c,
			},
			MeshVertex {
				position: Vec3 {
					x: p1[0],
					y: p1[1],
					z: p1[2],
				},
				normal: n,
				uv: crate::vlm::Vec2 { x: 1.0, y: 0.0 },
				color: c,
			},
			MeshVertex {
				position: Vec3 {
					x: p2[0],
					y: p2[1],
					z: p2[2],
				},
				normal: n,
				uv: crate::vlm::Vec2 { x: 1.0, y: 1.0 },
				color: c,
			},
			MeshVertex {
				position: Vec3 {
					x: p3[0],
					y: p3[1],
					z: p3[2],
				},
				normal: n,
				uv: crate::vlm::Vec2 { x: 0.0, y: 1.0 },
				color: c,
			},
		]
	};
	let vertices: Vec<MeshVertex> = [
		// +Z front
		face(
			0.0,
			0.0,
			1.0,
			[-h, h, h],
			[h, h, h],
			[h, -h, h],
			[-h, -h, h],
		),
		// -Z back
		face(
			0.0,
			0.0,
			-1.0,
			[h, h, -h],
			[-h, h, -h],
			[-h, -h, -h],
			[h, -h, -h],
		),
		// +Y top
		face(
			0.0,
			1.0,
			0.0,
			[-h, h, -h],
			[h, h, -h],
			[h, h, h],
			[-h, h, h],
		),
		// -Y bottom
		face(
			0.0,
			-1.0,
			0.0,
			[-h, -h, h],
			[h, -h, h],
			[h, -h, -h],
			[-h, -h, -h],
		),
		// +X right
		face(
			1.0,
			0.0,
			0.0,
			[h, h, h],
			[h, h, -h],
			[h, -h, -h],
			[h, -h, h],
		),
		// -X left
		face(
			-1.0,
			0.0,
			0.0,
			[-h, h, -h],
			[-h, h, h],
			[-h, -h, h],
			[-h, -h, -h],
		),
	]
	.into_iter()
	.flatten()
	.collect();

	// 6 faces × 2 triangles × 3 indices, base-offset per face.
	let indices: Vec<u32> = (0u32..6)
		.flat_map(|face| {
			let b = face * 4;
			[b, b + 1, b + 2, b, b + 2, b + 3]
		})
		.collect();

	let mut mesh = MeshData {
		vertices,
		indices,
		bounds: Aabb {
			min: Vec3 {
				x: -h,
				y: -h,
				z: -h,
			},
			max: Vec3 { x: h, y: h, z: h },
		},
		bounds_dirty: false,
	};
	compute_bounds(&mut mesh);
	Ok(mesh)
}

// ── Bounds ────────────────────────────────────────────────────────────────────

/// Recompute and store the tight axis-aligned bounding box for `mesh`.
///
/// Clears `bounds_dirty`. Empty meshes produce an all-zero `Aabb`.
///
/// Donor: `oa::FnMesh::computeBounds`.
pub fn compute_bounds(mesh: &mut MeshData) {
	mesh.bounds_dirty = false;
	if mesh.vertices.is_empty() {
		mesh.bounds = Aabb::default();
		return;
	}
	let first = mesh.vertices[0].position;
	let mut mn = first;
	let mut mx = first;
	for v in &mesh.vertices {
		let p = v.position;
		if p.x < mn.x {
			mn.x = p.x;
		}
		if p.y < mn.y {
			mn.y = p.y;
		}
		if p.z < mn.z {
			mn.z = p.z;
		}
		if p.x > mx.x {
			mx.x = p.x;
		}
		if p.y > mx.y {
			mx.y = p.y;
		}
		if p.z > mx.z {
			mx.z = p.z;
		}
	}
	mesh.bounds = Aabb { min: mn, max: mx };
}

// ── Transforms ────────────────────────────────────────────────────────────────

/// Apply an affine matrix to all vertex positions and normals.
///
/// The mesh is left unchanged when `matrix` is non-finite, singular, or
/// produces non-finite vertex positions. On success, `bounds_dirty` is set.
///
/// Donor: `oa::FnMesh::transform`.
///
/// # Errors
///
/// Returns an error when `matrix` is non-finite, singular (no normal matrix),
/// or produces non-finite vertex positions.
pub fn transform(mesh: &mut MeshData, matrix: Mat4) -> Result<()> {
	if !matrix.is_finite() {
		return Err(Error::invalid_argument(
			"render::transform requires a finite transformation matrix",
		));
	}
	let normal_matrix = matrix
		.try_normal_matrix(crate::vlm::INVERSE_TOLERANCE)
		.ok_or_else(|| {
			Error::invalid_argument("render::transform requires a non-singular transformation matrix")
		})?;

	// Compute transformed positions first; verify before writing.
	let new_positions: Vec<Vec3> = mesh
		.vertices
		.iter()
		.map(|v| matrix.transform_point(v.position))
		.collect();

	if new_positions.iter().any(|p| !p.is_finite()) {
		return Err(Error::invalid_argument(
			"render::transform produced non-finite vertex positions",
		));
	}

	for (v, pos) in mesh.vertices.iter_mut().zip(new_positions) {
		v.position = pos;
		v.normal = v.normal * normal_matrix;
	}
	mesh.bounds_dirty = true;
	Ok(())
}

/// Translate all vertex positions in-place.
///
/// Always succeeds; bounds are marked dirty.
///
/// Donor: `oa::FnMesh::translate`.
pub fn translate(mesh: &mut MeshData, offset: Vec3) {
	for v in &mut mesh.vertices {
		v.position.x += offset.x;
		v.position.y += offset.y;
		v.position.z += offset.z;
	}
	// Shift the cached bounds when valid.
	if !mesh.bounds_dirty {
		mesh.bounds.min.x += offset.x;
		mesh.bounds.min.y += offset.y;
		mesh.bounds.min.z += offset.z;
		mesh.bounds.max.x += offset.x;
		mesh.bounds.max.y += offset.y;
		mesh.bounds.max.z += offset.z;
	}
}

/// Scale all vertex positions and normals.
///
/// Zero or non-finite scale components fail without modifying the mesh.
///
/// Donor: `oa::FnMesh::scale`.
///
/// # Errors
///
/// Returns an error when any scale component is zero or non-finite.
pub fn scale(mesh: &mut MeshData, s: Vec3) -> Result<()> {
	if !s.is_finite() || s.x == 0.0 || s.y == 0.0 || s.z == 0.0 {
		return Err(Error::invalid_argument(
			"render::scale requires finite non-zero scale components",
		));
	}
	// Inverse scale for normals (transpose-inverse of a diagonal = 1/s).
	let inv = Vec3 {
		x: 1.0 / s.x,
		y: 1.0 / s.y,
		z: 1.0 / s.z,
	};
	for v in &mut mesh.vertices {
		v.position.x *= s.x;
		v.position.y *= s.y;
		v.position.z *= s.z;
		// Renormalize after applying the inverse-transpose.
		let nx = v.normal.x * inv.x;
		let ny = v.normal.y * inv.y;
		let nz = v.normal.z * inv.z;
		let len = (nx * nx + ny * ny + nz * nz).sqrt();
		if len > f32::EPSILON {
			v.normal = Vec3 {
				x: nx / len,
				y: ny / len,
				z: nz / len,
			};
		}
	}
	mesh.bounds_dirty = true;
	Ok(())
}

/// Flip all vertex UVs vertically (V ← 1 − V).
///
/// Used to convert explicitly bottom-origin source content to top-origin.
/// Never fails.
///
/// Donor: `oa::FnMesh::flipUvsY`.
pub fn flip_uvs_y(mesh: &mut MeshData) {
	for v in &mut mesh.vertices {
		v.uv.y = 1.0 - v.uv.y;
	}
}

/// Create an outward-CCW 3D polygon cube (`size × size × size`, centered at
/// origin) suitable for backface-culled PBR rendering and USD export.
///
/// # Errors
///
/// Returns an error for non-finite or non-positive `size`.
pub fn create_poly_cube(size: f32) -> Result<MeshData> {
	if !size.is_finite() || size <= 0.0 {
		return Err(Error::invalid_argument(
			"render::create_poly_cube requires a finite positive size",
		));
	}
	let h = size * 0.5;
	let c = crate::vlm::Vec4 {
		x: 1.0,
		y: 1.0,
		z: 1.0,
		w: 1.0,
	};
	let face = |n: [f32; 3], p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]| {
		let normal = Vec3 {
			x: n[0],
			y: n[1],
			z: n[2],
		};
		[
			MeshVertex {
				position: Vec3 {
					x: p0[0],
					y: p0[1],
					z: p0[2],
				},
				normal,
				uv: crate::vlm::Vec2 { x: 0.0, y: 1.0 },
				color: c,
			},
			MeshVertex {
				position: Vec3 {
					x: p1[0],
					y: p1[1],
					z: p1[2],
				},
				normal,
				uv: crate::vlm::Vec2 { x: 1.0, y: 1.0 },
				color: c,
			},
			MeshVertex {
				position: Vec3 {
					x: p2[0],
					y: p2[1],
					z: p2[2],
				},
				normal,
				uv: crate::vlm::Vec2 { x: 1.0, y: 0.0 },
				color: c,
			},
			MeshVertex {
				position: Vec3 {
					x: p3[0],
					y: p3[1],
					z: p3[2],
				},
				normal,
				uv: crate::vlm::Vec2 { x: 0.0, y: 0.0 },
				color: c,
			},
		]
	};
	// Each face is ordered outward-CCW when viewed from outside (+X right, +Y up, +Z front).
	let vertices: Vec<MeshVertex> = [
		// +Z front
		face(
			[0.0, 0.0, 1.0],
			[-h, -h, h],
			[h, -h, h],
			[h, h, h],
			[-h, h, h],
		),
		// -Z back
		face(
			[0.0, 0.0, -1.0],
			[h, -h, -h],
			[-h, -h, -h],
			[-h, h, -h],
			[h, h, -h],
		),
		// +Y top
		face(
			[0.0, 1.0, 0.0],
			[-h, h, h],
			[h, h, h],
			[h, h, -h],
			[-h, h, -h],
		),
		// -Y bottom
		face(
			[0.0, -1.0, 0.0],
			[-h, -h, -h],
			[h, -h, -h],
			[h, -h, h],
			[-h, -h, h],
		),
		// +X right
		face(
			[1.0, 0.0, 0.0],
			[h, -h, h],
			[h, -h, -h],
			[h, h, -h],
			[h, h, h],
		),
		// -X left
		face(
			[-1.0, 0.0, 0.0],
			[-h, -h, -h],
			[-h, -h, h],
			[-h, h, h],
			[-h, h, -h],
		),
	]
	.into_iter()
	.flatten()
	.collect();
	let indices: Vec<u32> = (0u32..6)
		.flat_map(|f| {
			let b = f * 4;
			[b, b + 1, b + 2, b, b + 2, b + 3]
		})
		.collect();
	let mut mesh = MeshData {
		vertices,
		indices,
		bounds: Aabb::default(),
		bounds_dirty: true,
	};
	compute_bounds(&mut mesh);
	Ok(mesh)
}

/// Create a subdivided horizontal XZ ground plane (`width × depth`, facing `+Y`,
/// outward CCW) matching Maya's `polyPlane`.
///
/// # Errors
///
/// Returns an error for non-finite/non-positive dimensions or zero subdivisions.
pub fn create_plane(width: f32, depth: f32, subdiv_x: u32, subdiv_z: u32) -> Result<MeshData> {
	if !width.is_finite() || !depth.is_finite() || width <= 0.0 || depth <= 0.0 {
		return Err(Error::invalid_argument(
			"render::create_plane requires finite positive width and depth",
		));
	}
	if subdiv_x == 0 || subdiv_z == 0 {
		return Err(Error::invalid_argument(
			"render::create_plane requires non-zero subdivisions",
		));
	}
	let cols = subdiv_x + 1;
	let rows = subdiv_z + 1;
	let c = crate::vlm::Vec4 {
		x: 1.0,
		y: 1.0,
		z: 1.0,
		w: 1.0,
	};
	let n = Vec3 {
		x: 0.0,
		y: 1.0,
		z: 0.0,
	};
	let mut vertices = Vec::with_capacity((cols * rows) as usize);
	for iz in 0..rows {
		let vz = iz as f32 / subdiv_z as f32;
		let z = (vz - 0.5) * depth;
		for ix in 0..cols {
			let vx = ix as f32 / subdiv_x as f32;
			let x = (vx - 0.5) * width;
			vertices.push(MeshVertex {
				position: Vec3 { x, y: 0.0, z },
				normal: n,
				uv: crate::vlm::Vec2 { x: vx, y: vz },
				color: c,
			});
		}
	}
	let mut indices = Vec::with_capacity((subdiv_x * subdiv_z * 6) as usize);
	for iz in 0..subdiv_z {
		for ix in 0..subdiv_x {
			let v00 = iz * cols + ix;
			let v10 = v00 + 1;
			let v01 = (iz + 1) * cols + ix;
			let v11 = v01 + 1;
			indices.extend_from_slice(&[v00, v01, v11, v00, v11, v10]);
		}
	}
	let mut mesh = MeshData {
		vertices,
		indices,
		bounds: Aabb::default(),
		bounds_dirty: true,
	};
	compute_bounds(&mut mesh);
	Ok(mesh)
}

/// Create an outward-CCW UV sphere centered at origin.
///
/// # Errors
///
/// Returns an error for non-finite/non-positive `radius`, `stacks < 2`, or `slices < 3`.
pub fn create_sphere(radius: f32, stacks: u32, slices: u32) -> Result<MeshData> {
	if !radius.is_finite() || radius <= 0.0 {
		return Err(Error::invalid_argument(
			"render::create_sphere requires a finite positive radius",
		));
	}
	if stacks < 2 || slices < 3 {
		return Err(Error::invalid_argument(
			"render::create_sphere requires stacks >= 2 and slices >= 3",
		));
	}
	let c = crate::vlm::Vec4 {
		x: 1.0,
		y: 1.0,
		z: 1.0,
		w: 1.0,
	};
	let cols = slices + 1;
	let mut vertices = Vec::with_capacity(((stacks + 1) * cols) as usize);
	for s in 0..=stacks {
		let v = s as f32 / stacks as f32;
		let phi = std::f32::consts::PI * v;
		let y = phi.cos();
		let r = phi.sin();
		for k in 0..=slices {
			let u = k as f32 / slices as f32;
			let theta = std::f32::consts::TAU * u;
			let nx = r * theta.cos();
			let nz = r * theta.sin();
			vertices.push(MeshVertex {
				position: Vec3 {
					x: nx * radius,
					y: y * radius,
					z: nz * radius,
				},
				normal: Vec3 { x: nx, y, z: nz },
				uv: crate::vlm::Vec2 { x: u, y: v },
				color: c,
			});
		}
	}
	let mut indices = Vec::with_capacity((stacks * slices * 6) as usize);
	for s in 0..stacks {
		for k in 0..slices {
			let a = s * cols + k;
			let b = a + 1;
			let d = (s + 1) * cols + k;
			let e = d + 1;
			if s > 0 {
				indices.extend_from_slice(&[a, b, e]);
			}
			if s + 1 < stacks {
				indices.extend_from_slice(&[a, e, d]);
			}
		}
	}
	let mut mesh = MeshData {
		vertices,
		indices,
		bounds: Aabb::default(),
		bounds_dirty: true,
	};
	compute_bounds(&mut mesh);
	Ok(mesh)
}

/// Create an outward-CCW capped Y-up cylinder centered at origin.
///
/// # Errors
///
/// Returns an error for non-finite/non-positive dimensions or `segments < 3`.
pub fn create_cylinder(radius: f32, height: f32, segments: u32) -> Result<MeshData> {
	if !radius.is_finite() || !height.is_finite() || radius <= 0.0 || height <= 0.0 {
		return Err(Error::invalid_argument(
			"render::create_cylinder requires finite positive radius and height",
		));
	}
	if segments < 3 {
		return Err(Error::invalid_argument(
			"render::create_cylinder requires segments >= 3",
		));
	}
	let hh = height * 0.5;
	let c = crate::vlm::Vec4 {
		x: 1.0,
		y: 1.0,
		z: 1.0,
		w: 1.0,
	};
	let mut vertices = Vec::new();
	let mut indices = Vec::new();
	// Smooth side wall (top row then bottom row).
	let cols = segments + 1;
	for row in 0..2u32 {
		let y = if row == 0 { hh } else { -hh };
		let v = row as f32;
		for k in 0..=segments {
			let u = k as f32 / segments as f32;
			let theta = std::f32::consts::TAU * u;
			let nx = theta.cos();
			let nz = theta.sin();
			vertices.push(MeshVertex {
				position: Vec3 {
					x: nx * radius,
					y,
					z: nz * radius,
				},
				normal: Vec3 {
					x: nx,
					y: 0.0,
					z: nz,
				},
				uv: crate::vlm::Vec2 { x: u, y: v },
				color: c,
			});
		}
	}
	for k in 0..segments {
		let t0 = k;
		let t1 = k + 1;
		let b0 = cols + k;
		let b1 = b0 + 1;
		indices.extend_from_slice(&[t0, t1, b1, t0, b1, b0]);
	}
	// Top cap (+Y).
	let top_center = vertices.len() as u32;
	vertices.push(MeshVertex {
		position: Vec3 {
			x: 0.0,
			y: hh,
			z: 0.0,
		},
		normal: Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		},
		uv: crate::vlm::Vec2 { x: 0.5, y: 0.5 },
		color: c,
	});
	let top_ring = vertices.len() as u32;
	for k in 0..segments {
		let theta = std::f32::consts::TAU * (k as f32 / segments as f32);
		let cx = theta.cos();
		let sz = theta.sin();
		vertices.push(MeshVertex {
			position: Vec3 {
				x: cx * radius,
				y: hh,
				z: sz * radius,
			},
			normal: Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0,
			},
			uv: crate::vlm::Vec2 {
				x: 0.5 + cx * 0.5,
				y: 0.5 + sz * 0.5,
			},
			color: c,
		});
	}
	for k in 0..segments {
		let next = (k + 1) % segments;
		indices.extend_from_slice(&[top_center, top_ring + next, top_ring + k]);
	}
	// Bottom cap (-Y).
	let bot_center = vertices.len() as u32;
	vertices.push(MeshVertex {
		position: Vec3 {
			x: 0.0,
			y: -hh,
			z: 0.0,
		},
		normal: Vec3 {
			x: 0.0,
			y: -1.0,
			z: 0.0,
		},
		uv: crate::vlm::Vec2 { x: 0.5, y: 0.5 },
		color: c,
	});
	let bot_ring = vertices.len() as u32;
	for k in 0..segments {
		let theta = std::f32::consts::TAU * (k as f32 / segments as f32);
		let cx = theta.cos();
		let sz = theta.sin();
		vertices.push(MeshVertex {
			position: Vec3 {
				x: cx * radius,
				y: -hh,
				z: sz * radius,
			},
			normal: Vec3 {
				x: 0.0,
				y: -1.0,
				z: 0.0,
			},
			uv: crate::vlm::Vec2 {
				x: 0.5 + cx * 0.5,
				y: 0.5 - sz * 0.5,
			},
			color: c,
		});
	}
	for k in 0..segments {
		let next = (k + 1) % segments;
		indices.extend_from_slice(&[bot_center, bot_ring + k, bot_ring + next]);
	}
	let mut mesh = MeshData {
		vertices,
		indices,
		bounds: Aabb::default(),
		bounds_dirty: true,
	};
	compute_bounds(&mut mesh);
	Ok(mesh)
}

/// Create an outward-CCW capped Y-up cone centered at origin.
///
/// # Errors
///
/// Returns an error for non-finite/non-positive dimensions or `segments < 3`.
pub fn create_cone(radius: f32, height: f32, segments: u32) -> Result<MeshData> {
	if !radius.is_finite() || !height.is_finite() || radius <= 0.0 || height <= 0.0 {
		return Err(Error::invalid_argument(
			"render::create_cone requires finite positive radius and height",
		));
	}
	if segments < 3 {
		return Err(Error::invalid_argument(
			"render::create_cone requires segments >= 3",
		));
	}
	let hh = height * 0.5;
	let c = crate::vlm::Vec4 {
		x: 1.0,
		y: 1.0,
		z: 1.0,
		w: 1.0,
	};
	let slope_len = (radius * radius + height * height).sqrt();
	let ny = radius / slope_len;
	let nr = height / slope_len;
	let mut vertices = Vec::new();
	let mut indices = Vec::new();
	for k in 0..segments {
		let u0 = k as f32 / segments as f32;
		let u1 = (k + 1) as f32 / segments as f32;
		let um = (u0 + u1) * 0.5;
		let t0 = std::f32::consts::TAU * u0;
		let t1 = std::f32::consts::TAU * u1;
		let tm = std::f32::consts::TAU * um;
		let base = vertices.len() as u32;
		vertices.push(MeshVertex {
			position: Vec3 {
				x: 0.0,
				y: hh,
				z: 0.0,
			},
			normal: Vec3 {
				x: nr * tm.cos(),
				y: ny,
				z: nr * tm.sin(),
			},
			uv: crate::vlm::Vec2 { x: um, y: 0.0 },
			color: c,
		});
		vertices.push(MeshVertex {
			position: Vec3 {
				x: t1.cos() * radius,
				y: -hh,
				z: t1.sin() * radius,
			},
			normal: Vec3 {
				x: nr * t1.cos(),
				y: ny,
				z: nr * t1.sin(),
			},
			uv: crate::vlm::Vec2 { x: u1, y: 1.0 },
			color: c,
		});
		vertices.push(MeshVertex {
			position: Vec3 {
				x: t0.cos() * radius,
				y: -hh,
				z: t0.sin() * radius,
			},
			normal: Vec3 {
				x: nr * t0.cos(),
				y: ny,
				z: nr * t0.sin(),
			},
			uv: crate::vlm::Vec2 { x: u0, y: 1.0 },
			color: c,
		});
		indices.extend_from_slice(&[base, base + 1, base + 2]);
	}
	// Bottom cap (-Y).
	let bot_center = vertices.len() as u32;
	vertices.push(MeshVertex {
		position: Vec3 {
			x: 0.0,
			y: -hh,
			z: 0.0,
		},
		normal: Vec3 {
			x: 0.0,
			y: -1.0,
			z: 0.0,
		},
		uv: crate::vlm::Vec2 { x: 0.5, y: 0.5 },
		color: c,
	});
	let bot_ring = vertices.len() as u32;
	for k in 0..segments {
		let theta = std::f32::consts::TAU * (k as f32 / segments as f32);
		let cx = theta.cos();
		let sz = theta.sin();
		vertices.push(MeshVertex {
			position: Vec3 {
				x: cx * radius,
				y: -hh,
				z: sz * radius,
			},
			normal: Vec3 {
				x: 0.0,
				y: -1.0,
				z: 0.0,
			},
			uv: crate::vlm::Vec2 {
				x: 0.5 + cx * 0.5,
				y: 0.5 - sz * 0.5,
			},
			color: c,
		});
	}
	for k in 0..segments {
		let next = (k + 1) % segments;
		indices.extend_from_slice(&[bot_center, bot_ring + k, bot_ring + next]);
	}
	let mut mesh = MeshData {
		vertices,
		indices,
		bounds: Aabb::default(),
		bounds_dirty: true,
	};
	compute_bounds(&mut mesh);
	Ok(mesh)
}

/// Create an outward-CCW Y-up torus centered at origin.
///
/// # Errors
///
/// Returns an error for invalid radii or segment counts `< 3`.
pub fn create_torus(
	major_radius: f32,
	minor_radius: f32,
	major_segments: u32,
	minor_segments: u32,
) -> Result<MeshData> {
	if !major_radius.is_finite()
		|| !minor_radius.is_finite()
		|| major_radius <= 0.0
		|| minor_radius <= 0.0
	{
		return Err(Error::invalid_argument(
			"render::create_torus requires finite positive major and minor radii",
		));
	}
	if major_segments < 3 || minor_segments < 3 {
		return Err(Error::invalid_argument(
			"render::create_torus requires major_segments >= 3 and minor_segments >= 3",
		));
	}
	let c = crate::vlm::Vec4 {
		x: 1.0,
		y: 1.0,
		z: 1.0,
		w: 1.0,
	};
	let cols = minor_segments + 1;
	let mut vertices = Vec::with_capacity(((major_segments + 1) * cols) as usize);
	for i in 0..=major_segments {
		let u = i as f32 / major_segments as f32;
		let phi = std::f32::consts::TAU * u;
		let cp = phi.cos();
		let sp = phi.sin();
		for j in 0..=minor_segments {
			let v = j as f32 / minor_segments as f32;
			let theta = std::f32::consts::TAU * v;
			let ct = theta.cos();
			let st = theta.sin();
			let r = major_radius + minor_radius * ct;
			vertices.push(MeshVertex {
				position: Vec3 {
					x: r * cp,
					y: minor_radius * st,
					z: r * sp,
				},
				normal: Vec3 {
					x: ct * cp,
					y: st,
					z: ct * sp,
				},
				uv: crate::vlm::Vec2 { x: u, y: v },
				color: c,
			});
		}
	}
	let mut indices = Vec::with_capacity((major_segments * minor_segments * 6) as usize);
	for i in 0..major_segments {
		for j in 0..minor_segments {
			let a = i * cols + j;
			let b = a + 1;
			let d = (i + 1) * cols + j;
			let e = d + 1;
			indices.extend_from_slice(&[a, b, e, a, e, d]);
		}
	}
	let mut mesh = MeshData {
		vertices,
		indices,
		bounds: Aabb::default(),
		bounds_dirty: true,
	};
	compute_bounds(&mut mesh);
	Ok(mesh)
}
