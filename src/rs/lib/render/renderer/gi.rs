//! Tier 3 World-Space Global Illumination: flat BVH + 3D irradiance probe
//! grid (DDGI-style Ambient Cube irradiance with Chebyshev depth visibility),
//! baked asynchronously on GPU compute (`scene_gi_probes.comp.slang`) with a
//! CPU reference oracle retained for unit tests.

#![allow(dead_code)]

use std::f32::consts::PI;
use std::rc::Rc;

use super::super::{
	Aabb,
	light::{PhysicalSkyLight, StudioSkyLight},
};

#[cfg(test)]
#[path = "../../../../../test/rs/lib/render/gi_unit.rs"]
mod tests;

/// Maximum triangles indexed into the GI BVH (larger meshes are uniformly
/// strided so probe bakes remain interactive even on high-poly sculpts).
const MAX_BVH_TRIANGLES: usize = 16_384;

/// Maximum leaf size in the flat software BVH.
const BVH_LEAF_SIZE: usize = 4;

/// Number of Fibonacci-sphere rays traced per probe.
const RAYS_PER_PROBE: usize = 64;

/// Minimum and maximum probe count along each world axis.
const MIN_GRID_DIM: u32 = 3;
const MAX_GRID_DIM: u32 = 10;
/// Soft upper bound on total probe count (`7×7×7 = 343` on cubic scenes,
/// `10×6×4 = 240` on wide cliff/wall scenes).
const MAX_TOTAL_PROBES: u32 = 384;

/// One world-space opaque triangle consumed by the GI BVH.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GiTriangle {
	pub(crate) v0: [f32; 3],
	pub(crate) e1: [f32; 3],
	pub(crate) e2: [f32; 3],
	pub(crate) normal: [f32; 3],
	/// Linear diffuse reflectance (`base_color * (1 - metalness) * (1 - transmission)`).
	pub(crate) albedo: [f32; 3],
	/// Linear self-emitted radiance (`emission_color * emission_scale * tex_mean`).
	pub(crate) emission: [f32; 3],
	pub(crate) double_sided: bool,
	pub(crate) centroid: [f32; 3],
	pub(crate) min: [f32; 3],
	pub(crate) max: [f32; 3],
}

impl GiTriangle {
	/// Build a triangle from three world-space positions, diffuse albedo, and
	/// linear emission radiance. Returns `None` for degenerate / non-finite faces.
	pub(crate) fn new(
		v0: [f32; 3],
		v1: [f32; 3],
		v2: [f32; 3],
		albedo: [f32; 3],
		emission: [f32; 3],
	) -> Option<Self> {
		let e1 = sub3(v1, v0);
		let e2 = sub3(v2, v0);
		let cross = cross3(e1, e2);
		let len_sq = dot3(cross, cross);
		if !len_sq.is_finite() || len_sq <= 1e-12 {
			return None;
		}
		let inv_len = len_sq.sqrt().recip();
		let normal = scale3(cross, inv_len);
		let centroid = [
			(v0[0] + v1[0] + v2[0]) * (1.0 / 3.0),
			(v0[1] + v1[1] + v2[1]) * (1.0 / 3.0),
			(v0[2] + v1[2] + v2[2]) * (1.0 / 3.0),
		];
		let min = [
			v0[0].min(v1[0]).min(v2[0]),
			v0[1].min(v1[1]).min(v2[1]),
			v0[2].min(v1[2]).min(v2[2]),
		];
		let max = [
			v0[0].max(v1[0]).max(v2[0]),
			v0[1].max(v1[1]).max(v2[1]),
			v0[2].max(v1[2]).max(v2[2]),
		];
		if !min
			.iter()
			.chain(&max)
			.chain(&emission)
			.all(|v| v.is_finite())
		{
			return None;
		}
		Some(Self {
			v0,
			e1,
			e2,
			normal,
			albedo: [
				albedo[0].clamp(0.0, 1.0),
				albedo[1].clamp(0.0, 1.0),
				albedo[2].clamp(0.0, 1.0),
			],
			// Match the surface pass's HDR range, not the old unitless preview.
			emission: emission.map(|channel| channel.clamp(0.0, 60_000.0)),
			double_sided: false,
			centroid,
			min,
			max,
		})
	}

	/// Mark whether back-face hits shade with a flipped normal instead of
	/// counting as solid interior hits.
	pub(crate) const fn with_double_sided(mut self, double_sided: bool) -> Self {
		self.double_sided = double_sided;
		self
	}
}

/// Directional light description used during probe bounce evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GiDirectionalLight {
	/// Unit vector pointing FROM surface TOWARD light source.
	pub(crate) direction: [f32; 3],
	/// Linear RGB color.
	pub(crate) color: [f32; 3],
	/// Linear intensity (lux-equivalent).
	pub(crate) intensity: f32,
}

/// Punctual point light description used during probe bounce evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GiPointLight {
	pub(crate) position: [f32; 3],
	pub(crate) color: [f32; 3],
	/// Candela-equivalent intensity matching `lights.slang`.
	pub(crate) intensity: f32,
	/// Smooth falloff window radius (`0` = inverse-square without cutoff).
	pub(crate) radius: f32,
}

/// Punctual cone spot light description used during probe bounce evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GiSpotLight {
	pub(crate) position: [f32; 3],
	pub(crate) color: [f32; 3],
	/// Candela-equivalent intensity matching `lights.slang`.
	pub(crate) intensity: f32,
	/// Smooth falloff window radius (`0` = inverse-square without cutoff).
	pub(crate) radius: f32,
	/// Unit axis along which the cone emits.
	pub(crate) direction: [f32; 3],
	pub(crate) cone_inner_cos: f32,
	pub(crate) cone_outer_cos: f32,
}

/// Environment radiance source for probe rays that miss scene geometry.
///
/// `dome_sample`/`dome_lobe` read the GPU dome texture shader-side; the CPU
/// bake needs the same radiance on miss rays or probes contain no sky and
/// the probe field only adds punctual-light bounce on top of the dome
/// ambient — the Lumen property that sky is the dominant indirect source.
/// All variants return *normalized dome units*; `ambient_scale` (the same
/// `intensity · luminance_scale` the shader applies) converts to scene
/// luminance, so probe irradiance and `ambient_scale × dome_lobe` are
/// directly interchangeable.
#[derive(Clone, Debug)]
pub(crate) enum GiEnvironment {
	/// Flat hemisphere fill — the Scene path's ambient light and the
	/// fallback when no dome is bound.
	Hemisphere { sky: [f32; 3], ground: [f32; 3] },
	/// Equirectangular dome radiance in normalized dome units (matching the
	/// baked/loaded `dome_texture` content, minus mip prefiltering).
	Dome(Rc<GiDomeMap>),
}

/// CPU equirectangular dome radiance map (linear RGB, `v = 0` at the north
/// pole — the same texel layout `dome_sample` reads).
#[derive(Clone, Debug)]
pub(crate) struct GiDomeMap {
	pub(crate) pixels: Vec<f32>,
	pub(crate) width: u32,
	pub(crate) height: u32,
	/// Dome yaw rotation in degrees, applied as a longitude shift at sample
	/// time exactly like `env_params.x` does shader-side.
	pub(crate) rotation_degrees: f32,
}

/// CPU rasterization size for analytic domes — far past the angular detail
/// L1 SH probes can represent.
const GI_DOME_WIDTH: u32 = 128;
const GI_DOME_HEIGHT: u32 = 64;

impl GiDomeMap {
	/// Wrap a decoded equirect image (`Image` environment domes).
	pub(crate) fn from_pixels(
		pixels: Vec<f32>,
		width: u32,
		height: u32,
		rotation_degrees: f32,
	) -> Self {
		Self {
			pixels,
			width,
			height,
			rotation_degrees,
		}
	}

	/// Rasterize the analytic Physical sky (`physical_sky` port — the same
	/// normalized content `env_bake.comp.slang` writes, sun disk excluded).
	pub(crate) fn from_physical(light: &PhysicalSkyLight, rotation_degrees: f32) -> Self {
		Self::rasterize(rotation_degrees, |dir| light.dome_radiance(dir))
	}

	/// Rasterize the Studio gradient plus key/fill/rim lobes — matching
	/// `dome_sample`'s `studio_dome` + `studio_lobes_radiance` sum.
	pub(crate) fn from_studio(
		light: &StudioSkyLight,
		lobe_dirs: [[f32; 3]; 3],
		blur: f32,
		rotation_degrees: f32,
	) -> Self {
		Self::rasterize(rotation_degrees, |dir| {
			light.dome_radiance(dir, lobe_dirs, blur)
		})
	}

	/// Evaluate `eval` at every texel-center direction using the inverse of
	/// `dome_sample`'s equirect map (`u = atan2(z,x)/2π + ½, v = acos(y)/π`).
	fn rasterize(rotation_degrees: f32, eval: impl Fn([f32; 3]) -> [f32; 3]) -> Self {
		let (width, height) = (GI_DOME_WIDTH, GI_DOME_HEIGHT);
		let mut pixels = vec![0.0f32; (width * height * 3) as usize];
		for y in 0..height {
			let v = (y as f32 + 0.5) / height as f32;
			let theta = v * PI;
			let (sin_theta, cos_theta) = theta.sin_cos();
			for x in 0..width {
				let u = (x as f32 + 0.5) / width as f32;
				let phi = (u - 0.5) * 2.0 * PI;
				let dir = [sin_theta * phi.cos(), cos_theta, sin_theta * phi.sin()];
				let rgb = eval(dir);
				let base = ((y * width + x) * 3) as usize;
				pixels[base..base + 3].copy_from_slice(&rgb);
			}
		}
		Self {
			pixels,
			width,
			height,
			rotation_degrees,
		}
	}
}

/// Scene lighting environment passed to the probe baker.
#[derive(Clone, Debug)]
pub(crate) struct GiBakeSettings {
	pub(crate) directional: Vec<GiDirectionalLight>,
	pub(crate) point: Vec<GiPointLight>,
	pub(crate) spot: Vec<GiSpotLight>,
	/// Sky/dome radiance source used for secondary sky-bounce evaluation.
	pub(crate) environment: GiEnvironment,
	/// `intensity · luminance_scale` — converts the environment's normalized
	/// dome units to scene luminance (same as `dome_sample`'s multiplier).
	pub(crate) ambient_scale: f32,
	/// Number of diffuse bounces in `1..=4` (`1` = direct + emissive; `2` = + sky
	/// bounce & 2nd diffuse bounce; `3..=4` = iterative higher-order bounces).
	pub(crate) bounces: u32,
	/// Diffuse albedo multiplier for bounced light in `0.5..=4.0` (UE Lumen
	/// `DiffuseColorBoost`), clamped below `1.0` when boosted to preserve
	/// multi-bounce stability.
	pub(crate) diffuse_boost: f32,
	/// Interior sky-ambient occlusion strength in `0.0..=1.0` (`0` = no sky
	/// darkening / full sky leaking; `1` = full enclosed-interior occlusion).
	pub(crate) sky_occlusion: f32,
	/// Probe density & ray-count quality multiplier in `0.5..=2.0`.
	pub(crate) quality: f32,
}

impl Default for GiBakeSettings {
	fn default() -> Self {
		Self {
			directional: Vec::new(),
			point: Vec::new(),
			spot: Vec::new(),
			environment: GiEnvironment::Hemisphere {
				sky: [0.76, 0.87, 1.0],
				ground: [0.30, 0.23, 0.18],
			},
			ambient_scale: 0.0,
			bounces: 2,
			diffuse_boost: 1.0,
			sky_occlusion: 1.0,
			quality: 1.0,
		}
	}
}

/// Closest ray intersection against [`GiBvh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GiHit {
	pub(crate) t: f32,
	pub(crate) tri_index: u32,
	pub(crate) front_face: bool,
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
	min: [f32; 3],
	max: [f32; 3],
	/// For internal nodes (`count == 0`): index of left child (`right = left + 1`).
	/// For leaf nodes (`count > 0`): starting offset into `indices`.
	left_or_first: u32,
	count: u32,
}

/// Flat, cache-friendly software BVH for CPU probe ray tracing.
pub(crate) struct GiBvh {
	triangles: Vec<GiTriangle>,
	indices: Vec<u32>,
	nodes: Vec<BvhNode>,
}

impl GiBvh {
	/// Build a BVH over `triangles`. When the input exceeds [`MAX_BVH_TRIANGLES`],
	/// triangles are uniformly strided so build + trace stay bounded.
	pub(crate) fn build(mut triangles: Vec<GiTriangle>) -> Self {
		if triangles.len() > MAX_BVH_TRIANGLES {
			let stride = triangles.len() as f64 / MAX_BVH_TRIANGLES as f64;
			let mut sampled = Vec::with_capacity(MAX_BVH_TRIANGLES);
			for i in 0..MAX_BVH_TRIANGLES {
				let idx = ((i as f64) * stride) as usize;
				if let Some(tri) = triangles.get(idx).copied() {
					sampled.push(tri);
				}
			}
			triangles = sampled;
		}
		let count = triangles.len();
		if count == 0 {
			return Self {
				triangles,
				indices: Vec::new(),
				nodes: Vec::new(),
			};
		}
		let indices: Vec<u32> = (0..count as u32).collect();
		let mut nodes = Vec::with_capacity(count * 2);
		nodes.push(BvhNode {
			min: [0.0; 3],
			max: [0.0; 3],
			left_or_first: 0,
			count: count as u32,
		});
		let mut bvh = Self {
			triangles,
			indices,
			nodes,
		};
		bvh.update_bounds(0);
		bvh.subdivide(0, 0);
		bvh
	}

	pub(crate) fn is_empty(&self) -> bool {
		self.nodes.is_empty()
	}

	/// Serialize flat BVH nodes (32B), triangle indices (4B), and triangles (96B)
	/// for GPU compute probe tracing (`scene_gi_probes.comp.slang`).
	pub(crate) fn pack_gpu_buffers(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
		let mut nodes = Vec::with_capacity(self.nodes.len() * 32);
		for n in &self.nodes {
			for v in n.min {
				nodes.extend_from_slice(&v.to_le_bytes());
			}
			nodes.extend_from_slice(&n.left_or_first.to_le_bytes());
			for v in n.max {
				nodes.extend_from_slice(&v.to_le_bytes());
			}
			nodes.extend_from_slice(&n.count.to_le_bytes());
		}
		let mut indices = Vec::with_capacity(self.indices.len() * 4);
		for &idx in &self.indices {
			indices.extend_from_slice(&idx.to_le_bytes());
		}
		let mut tris = Vec::with_capacity(self.triangles.len() * 96);
		for t in &self.triangles {
			for v in [
				t.v0[0],
				t.v0[1],
				t.v0[2],
				if t.double_sided { 1.0_f32 } else { 0.0_f32 },
				t.e1[0],
				t.e1[1],
				t.e1[2],
				0.0_f32,
				t.e2[0],
				t.e2[1],
				t.e2[2],
				0.0_f32,
				t.normal[0],
				t.normal[1],
				t.normal[2],
				0.0_f32,
				t.albedo[0],
				t.albedo[1],
				t.albedo[2],
				0.0_f32,
				t.emission[0],
				t.emission[1],
				t.emission[2],
				0.0_f32,
			] {
				tris.extend_from_slice(&v.to_le_bytes());
			}
		}
		(nodes, indices, tris)
	}

	fn update_bounds(&mut self, node_idx: usize) {
		let node = self.nodes[node_idx];
		let first = node.left_or_first as usize;
		let end = first + node.count as usize;
		let mut min = [f32::INFINITY; 3];
		let mut max = [f32::NEG_INFINITY; 3];
		for &tri_idx in &self.indices[first..end] {
			let tri = &self.triangles[tri_idx as usize];
			for axis in 0..3 {
				min[axis] = min[axis].min(tri.min[axis]);
				max[axis] = max[axis].max(tri.max[axis]);
			}
		}
		self.nodes[node_idx].min = min;
		self.nodes[node_idx].max = max;
	}

	fn subdivide(&mut self, node_idx: usize, depth: usize) {
		let node = self.nodes[node_idx];
		if node.count as usize <= BVH_LEAF_SIZE || depth >= 28 {
			return;
		}
		let first = node.left_or_first as usize;
		let count = node.count as usize;
		let end = first + count;

		// Compute centroid bounds to choose longest split axis.
		let mut cmin = [f32::INFINITY; 3];
		let mut cmax = [f32::NEG_INFINITY; 3];
		for &tri_idx in &self.indices[first..end] {
			let c = self.triangles[tri_idx as usize].centroid;
			for axis in 0..3 {
				cmin[axis] = cmin[axis].min(c[axis]);
				cmax[axis] = cmax[axis].max(c[axis]);
			}
		}
		let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
		let mut axis = 0;
		if ext[1] > ext[axis] {
			axis = 1;
		}
		if ext[2] > ext[axis] {
			axis = 2;
		}
		let split_pos = 0.5 * (cmin[axis] + cmax[axis]);

		// Partition in place around centroid midpoint.
		let mut left = first;
		let mut right = end;
		while left < right {
			let tri_idx = self.indices[left] as usize;
			if self.triangles[tri_idx].centroid[axis] < split_pos {
				left += 1;
			} else {
				right -= 1;
				self.indices.swap(left, right);
			}
		}
		let mut left_count = left - first;
		if left_count == 0 || left_count == count {
			// Degenerate centroid distribution: fall back to median split.
			left_count = count / 2;
		}
		let left_child = self.nodes.len() as u32;
		self.nodes.push(BvhNode {
			min: [0.0; 3],
			max: [0.0; 3],
			left_or_first: first as u32,
			count: left_count as u32,
		});
		self.nodes.push(BvhNode {
			min: [0.0; 3],
			max: [0.0; 3],
			left_or_first: (first + left_count) as u32,
			count: (count - left_count) as u32,
		});
		self.nodes[node_idx].left_or_first = left_child;
		self.nodes[node_idx].count = 0;

		self.update_bounds(left_child as usize);
		self.update_bounds((left_child + 1) as usize);
		self.subdivide(left_child as usize, depth + 1);
		self.subdivide((left_child + 1) as usize, depth + 1);
	}

	/// Trace a ray and return the closest triangle intersection within `[t_min, t_max]`.
	pub(crate) fn intersect(
		&self,
		origin: [f32; 3],
		dir: [f32; 3],
		t_min: f32,
		t_max: f32,
	) -> Option<GiHit> {
		if self.nodes.is_empty() {
			return None;
		}
		let inv_dir = [
			if dir[0].abs() > 1e-12 {
				1.0 / dir[0]
			} else {
				f32::copysign(1e12, dir[0])
			},
			if dir[1].abs() > 1e-12 {
				1.0 / dir[1]
			} else {
				f32::copysign(1e12, dir[1])
			},
			if dir[2].abs() > 1e-12 {
				1.0 / dir[2]
			} else {
				f32::copysign(1e12, dir[2])
			},
		];
		let mut best_t = t_max;
		let mut best_hit: Option<GiHit> = None;
		aabb_intersect(
			&self.nodes[0].min,
			&self.nodes[0].max,
			origin,
			inv_dir,
			t_min,
			best_t,
		)?;
		let mut stack = [0u32; 64];
		let mut sp = 1usize;
		while sp > 0 {
			sp -= 1;
			let node = &self.nodes[stack[sp] as usize];
			if node.count > 0 {
				let first = node.left_or_first as usize;
				let end = first + node.count as usize;
				for &tri_idx in &self.indices[first..end] {
					let tri = &self.triangles[tri_idx as usize];
					if let Some((t, front_face)) = intersect_triangle(origin, dir, tri, t_min, best_t) {
						best_t = t;
						best_hit = Some(GiHit {
							t,
							tri_index: tri_idx,
							front_face,
						});
					}
				}
			} else {
				let left_idx = node.left_or_first;
				let right_idx = left_idx + 1;
				let left = &self.nodes[left_idx as usize];
				let right = &self.nodes[right_idx as usize];
				let t_left = aabb_intersect(&left.min, &left.max, origin, inv_dir, t_min, best_t);
				let t_right = aabb_intersect(&right.min, &right.max, origin, inv_dir, t_min, best_t);
				match (t_left, t_right) {
					(Some(tl), Some(tr)) => {
						// Visit closer child first to shrink `best_t` faster.
						let (near, far) = if tl <= tr {
							(left_idx, right_idx)
						} else {
							(right_idx, left_idx)
						};
						if sp + 2 <= stack.len() {
							stack[sp] = far;
							stack[sp + 1] = near;
							sp += 2;
						}
					}
					(Some(_), None) => {
						if sp < stack.len() {
							stack[sp] = left_idx;
							sp += 1;
						}
					}
					(None, Some(_)) => {
						if sp < stack.len() {
							stack[sp] = right_idx;
							sp += 1;
						}
					}
					(None, None) => {}
				}
			}
		}
		best_hit
	}

	/// Return `true` if any triangle blocks the ray segment `[t_min, t_max]`.
	pub(crate) fn occluded(&self, origin: [f32; 3], dir: [f32; 3], t_min: f32, t_max: f32) -> bool {
		if self.nodes.is_empty() {
			return false;
		}
		let inv_dir = [
			if dir[0].abs() > 1e-12 {
				1.0 / dir[0]
			} else {
				f32::copysign(1e12, dir[0])
			},
			if dir[1].abs() > 1e-12 {
				1.0 / dir[1]
			} else {
				f32::copysign(1e12, dir[1])
			},
			if dir[2].abs() > 1e-12 {
				1.0 / dir[2]
			} else {
				f32::copysign(1e12, dir[2])
			},
		];
		if aabb_intersect(
			&self.nodes[0].min,
			&self.nodes[0].max,
			origin,
			inv_dir,
			t_min,
			t_max,
		)
		.is_none()
		{
			return false;
		}
		let mut stack = [0u32; 64];
		let mut sp = 1usize;
		while sp > 0 {
			sp -= 1;
			let node = &self.nodes[stack[sp] as usize];
			if node.count > 0 {
				let first = node.left_or_first as usize;
				let end = first + node.count as usize;
				for &tri_idx in &self.indices[first..end] {
					let tri = &self.triangles[tri_idx as usize];
					if intersect_triangle(origin, dir, tri, t_min, t_max).is_some() {
						return true;
					}
				}
			} else {
				let left_idx = node.left_or_first;
				let right_idx = left_idx + 1;
				let left = &self.nodes[left_idx as usize];
				let right = &self.nodes[right_idx as usize];
				if aabb_intersect(&left.min, &left.max, origin, inv_dir, t_min, t_max).is_some()
					&& sp < stack.len()
				{
					stack[sp] = left_idx;
					sp += 1;
				}
				if aabb_intersect(&right.min, &right.max, origin, inv_dir, t_min, t_max).is_some()
					&& sp < stack.len()
				{
					stack[sp] = right_idx;
					sp += 1;
				}
			}
		}
		false
	}
}

/// Texels stored per probe in the GPU atlas:
/// 6 cosine-convolved Ambient Cube faces (`+X, -X, +Y, -Y, +Z, -Z`), each
/// storing `[bounce_r, bounce_g, bounce_b, sky_vis]`, followed by the
/// Chebyshev depth/validity texel.
const PROBE_TEXELS: u32 = 7;

/// Cardinal axis directions for the 6-face Ambient Cube (`+X, -X, +Y, -Y, +Z, -Z`).
const CUBE_AXES: [[f32; 3]; 6] = [
	[1.0, 0.0, 0.0],
	[-1.0, 0.0, 0.0],
	[0.0, 1.0, 0.0],
	[0.0, -1.0, 0.0],
	[0.0, 0.0, 1.0],
	[0.0, 0.0, -1.0],
];

/// Grid metadata shared between the GPU compute World GI probe baker and
/// `SceneLights` UBO serialization.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GiGridLayout {
	pub(crate) grid_min: [f32; 3],
	pub(crate) cell_size: [f32; 3],
	pub(crate) inv_cell_size: [f32; 3],
	pub(crate) dims: [u32; 3],
	pub(crate) rays_per_probe: u32,
	pub(crate) max_moment_dist: f32,
	pub(crate) shadow_eps: f32,
}

impl GiGridLayout {
	pub(crate) const fn probe_count(&self) -> u32 {
		self.dims[0] * self.dims[1] * self.dims[2]
	}

	pub(crate) const fn atlas_width(&self) -> u32 {
		self.dims[0] * PROBE_TEXELS
	}

	pub(crate) const fn atlas_height(&self) -> u32 {
		self.dims[1] * self.dims[2]
	}

	pub(crate) fn mean_cell_size(&self) -> f32 {
		(self.cell_size[0] + self.cell_size[1] + self.cell_size[2]) * (1.0 / 3.0)
	}
}

/// Compute the 3D World GI probe grid layout matching `bake_probe_volume`.
pub(crate) fn compute_probe_grid(bounds: Aabb, quality: f32) -> GiGridLayout {
	let quality = quality.clamp(0.5, 2.0);
	let rays_per_probe = (RAYS_PER_PROBE as f32 * quality).round().clamp(32.0, 128.0) as u32;
	let max_total_probes = (MAX_TOTAL_PROBES as f32 * quality)
		.round()
		.clamp(192.0, 768.0) as u32;
	let max_grid_dim = if quality > 1.25 { 12 } else { MAX_GRID_DIM };
	let raw_extent = [
		(bounds.max.x - bounds.min.x).max(0.0),
		(bounds.max.y - bounds.min.y).max(0.0),
		(bounds.max.z - bounds.min.z).max(0.0),
	];
	let diag =
		(raw_extent[0] * raw_extent[0] + raw_extent[1] * raw_extent[1] + raw_extent[2] * raw_extent[2])
			.sqrt()
			.max(0.1);
	let pad = [
		(raw_extent[0] * 0.08).max(diag * 0.02),
		(raw_extent[1] * 0.08).max(diag * 0.02),
		(raw_extent[2] * 0.08).max(diag * 0.02),
	];
	let grid_min = [
		bounds.min.x - pad[0],
		bounds.min.y - pad[1],
		bounds.min.z - pad[2],
	];
	let grid_max = [
		bounds.max.x + pad[0],
		bounds.max.y + pad[1],
		bounds.max.z + pad[2],
	];
	let padded_extent = [
		(grid_max[0] - grid_min[0]).max(0.05),
		(grid_max[1] - grid_min[1]).max(0.05),
		(grid_max[2] - grid_min[2]).max(0.05),
	];
	let dims = choose_grid_dims(padded_extent, max_total_probes, max_grid_dim);
	let cell_size = [
		padded_extent[0] / (dims[0] - 1) as f32,
		padded_extent[1] / (dims[1] - 1) as f32,
		padded_extent[2] / (dims[2] - 1) as f32,
	];
	let inv_cell_size = [
		cell_size[0].recip(),
		cell_size[1].recip(),
		cell_size[2].recip(),
	];
	let cell_diag =
		(cell_size[0] * cell_size[0] + cell_size[1] * cell_size[1] + cell_size[2] * cell_size[2])
			.sqrt();
	GiGridLayout {
		grid_min,
		cell_size,
		inv_cell_size,
		dims,
		rays_per_probe,
		max_moment_dist: cell_diag * 1.5,
		shadow_eps: (diag * 1e-4).max(1e-4),
	}
}

/// Baked 3D irradiance probe volume ready for GPU atlas upload (`R32G32B32A32_SFLOAT`).
///
/// Follows the Lumen radiance-cache separation with Valve-style 6-face
/// cosine-convolved Ambient Cubes: bounce radiance (`rgb`) and directional sky
/// visibility (`a`) are stored independently per cardinal hemisphere so
/// unoccluded surfaces keep crisp shader-side dome IBL, occluded regions
/// darken cleanly, flat sunlit surfaces have zero self-bleed, and opposing
/// walls bounce light independently without L1 SH cancellation.
///
/// Atlas layout: width = `dims[0] * 7`, height = `dims[1] * dims[2]`.
/// For probe `(ix, iy, iz)` at row `iz * dims[1] + iy` and column `ix * 7 + c`:
/// - `c = 0..6`: `+X, -X, +Y, -Y, +Z, -Z` hemisphere `[bounce_r, bounce_g, bounce_b, sky_vis]`
/// - `c = 6`: `[mean_dist, mean_dist_sq, validity, back_face_ratio]`
#[derive(Clone, Debug)]
pub(crate) struct GiProbeVolume {
	pub(crate) grid_min: [f32; 3],
	pub(crate) cell_size: [f32; 3],
	pub(crate) inv_cell_size: [f32; 3],
	pub(crate) dims: [u32; 3],
	pub(crate) texels: Vec<[f32; 4]>,
}

impl GiProbeVolume {
	pub(crate) const fn atlas_width(&self) -> u32 {
		self.dims[0] * PROBE_TEXELS
	}

	pub(crate) const fn atlas_height(&self) -> u32 {
		self.dims[1] * self.dims[2]
	}

	/// Mean spacing used for normal/view bias when sampling the volume.
	pub(crate) fn mean_cell_size(&self) -> f32 {
		(self.cell_size[0] + self.cell_size[1] + self.cell_size[2]) * (1.0 / 3.0)
	}

	/// Reinterpret texels as raw little-endian bytes for `R32G32B32A32_SFLOAT` upload.
	pub(crate) fn as_bytes(&self) -> Vec<u8> {
		let mut out = Vec::with_capacity(self.texels.len() * 16);
		for texel in &self.texels {
			for v in texel {
				out.extend_from_slice(&v.to_le_bytes());
			}
		}
		out
	}

	#[inline]
	fn probe_base(&self, ix: u32, iy: u32, iz: u32) -> usize {
		let row = iz * self.dims[1] + iy;
		((row * self.dims[0] + ix) * PROBE_TEXELS) as usize
	}

	#[inline]
	fn probe_position(&self, ix: u32, iy: u32, iz: u32) -> [f32; 3] {
		[
			self.grid_min[0] + ix as f32 * self.cell_size[0],
			self.grid_min[1] + iy as f32 * self.cell_size[1],
			self.grid_min[2] + iz as f32 * self.cell_size[2],
		]
	}

	/// CPU mirror of the fragment shader probe lookup (trilinear + smooth normal
	/// wrap + Chebyshev visibility + interior-probe validity weighting).
	/// Returns `(bounce_irradiance_div_pi, sky_visibility)`.
	pub(crate) fn sample_probe(&self, pos: [f32; 3], normal: [f32; 3]) -> ([f32; 3], f32) {
		if self.texels.is_empty() {
			return ([0.0; 3], 1.0);
		}
		let bias = self.mean_cell_size() * 0.22;
		let biased = add3(pos, scale3(normal, bias));
		let mut base = [0u32; 3];
		let mut frac = [0.0f32; 3];
		for axis in 0..3 {
			let max_idx = self.dims[axis].saturating_sub(1);
			let c = ((biased[axis] - self.grid_min[axis]) * self.inv_cell_size[axis])
				.clamp(0.0, max_idx as f32);
			let b = (c.floor() as u32).min(max_idx.saturating_sub(1));
			base[axis] = b;
			frac[axis] = (c - b as f32).clamp(0.0, 1.0);
		}
		let mut sum = [0.0f32; 3];
		let mut sky_sum = 0.0f32;
		let mut weight_sum = 0.0f32;

		for corner in 0..8u32 {
			let ox = corner & 1;
			let oy = (corner >> 1) & 1;
			let oz = (corner >> 2) & 1;
			let px = (base[0] + ox).min(self.dims[0] - 1);
			let py = (base[1] + oy).min(self.dims[1] - 1);
			let pz = (base[2] + oz).min(self.dims[2] - 1);

			let wx = if ox == 0 { 1.0 - frac[0] } else { frac[0] };
			let wy = if oy == 0 { 1.0 - frac[1] } else { frac[1] };
			let wz = if oz == 0 { 1.0 - frac[2] } else { frac[2] };
			let trilinear = wx * wy * wz;

			let idx = self.probe_base(px, py, pz);
			let vis = self.texels[idx + 6];
			let validity = vis[2];
			if validity <= 1e-4 {
				continue;
			}

			let probe_pos = self.probe_position(px, py, pz);
			let to_probe = sub3(probe_pos, pos);
			let to_probe_len = dot3(to_probe, to_probe).sqrt();
			let dir_to_probe = if to_probe_len > 1e-5 {
				scale3(to_probe, to_probe_len.recip())
			} else {
				normal
			};
			let wrap_dot = (dot3(dir_to_probe, normal) + 1.0) * 0.5;
			let wrap_w = wrap_dot * wrap_dot + 0.2;

			// Chebyshev visibility test from biased shading point to probe.
			let biased_delta = sub3(probe_pos, biased);
			let dist = dot3(biased_delta, biased_delta).sqrt();
			let mean_dist = vis[0];
			let mean_dist_sq = vis[1];
			let mut cheb = 1.0f32;
			if dist > mean_dist {
				let variance = (mean_dist_sq - mean_dist * mean_dist).abs();
				let diff = dist - mean_dist;
				let ratio = variance / (variance + diff * diff).max(1e-6);
				cheb = (ratio * ratio * ratio).clamp(0.0, 1.0);
			}

			let w = trilinear * wrap_w * cheb.max(0.05) * validity;
			if w <= 1e-6 {
				continue;
			}
			let sample = eval_ambient_cube(&self.texels[idx..idx + 6], normal);
			sum[0] += sample[0] * w;
			sum[1] += sample[1] * w;
			sum[2] += sample[2] * w;
			sky_sum += sample[3].clamp(0.0, 1.0) * w;
			weight_sum += w;
		}

		if weight_sum > 1e-5 {
			let inv = weight_sum.recip();
			(
				[sum[0] * inv, sum[1] * inv, sum[2] * inv],
				(sky_sum * inv).clamp(0.0, 1.0),
			)
		} else {
			([0.0; 3], 1.0)
		}
	}
}

#[derive(Clone, Copy)]
struct ProbeRayHit {
	dir: [f32; 3],
	/// `u32::MAX` indicates sky miss.
	tri_index: u32,
	t: f32,
	/// True if this ray hit a shadeable surface (front face or double-sided back face).
	shadeable: bool,
	/// True if the hit used the triangle's canonical front normal.
	front_face: bool,
}

/// Precomputed Lambertian diffuse irradiance (divided by PI) of the environment
/// dome, used during Pass 2 so dome-lit surfaces bounce colored light into
/// shadowed areas (including pure Image IBL where no punctual lights exist).
enum SkyIrradiance {
	Zero,
	Hemisphere {
		sky: [f32; 3],
		ground: [f32; 3],
		scale: f32,
	},
	ShL2 {
		/// Cosine-convolved L2 real SH coefficients per RGB channel (9 × 3).
		coeff: [[f32; 3]; 9],
		scale: f32,
	},
}

impl SkyIrradiance {
	fn build(env: &GiEnvironment, ambient_scale: f32) -> Self {
		if ambient_scale <= 0.0 || !ambient_scale.is_finite() {
			return Self::Zero;
		}
		match env {
			GiEnvironment::Hemisphere { sky, ground } => Self::Hemisphere {
				sky: *sky,
				ground: *ground,
				scale: ambient_scale,
			},
			GiEnvironment::Dome(map) => {
				if map.width == 0 || map.height == 0 || map.pixels.is_empty() {
					return Self::Zero;
				}
				// Project equirectangular radiance onto real L2 SH with sin(theta)
				// solid-angle weighting and pre-apply Lambertian convolution
				// factors (A0 = 1, A1 = 2/3, A2 = 1/4, already divided by PI).
				let rot_rad = map.rotation_degrees.to_radians();
				let mut accum = [[0.0f64; 3]; 9];
				let mut weight_sum = 0.0f64;
				for y in 0..map.height {
					let v = (y as f64 + 0.5) / map.height as f64;
					let theta = v * std::f64::consts::PI;
					let (sin_t, cos_t) = theta.sin_cos();
					if sin_t <= 1e-8 {
						continue;
					}
					for x in 0..map.width {
						let u = (x as f64 + 0.5) / map.width as f64;
						// Match dome_sample: u = (atan2(z,x) + rot) / 2π + 0.5, so
						// world azimuth phi_world = phi_texel - rot.
						let phi = (u - 0.5) * 2.0 * std::f64::consts::PI - rot_rad as f64;
						let (sin_p, cos_p) = phi.sin_cos();
						let dx = sin_t * cos_p;
						let dy = cos_t;
						let dz = sin_t * sin_p;
						let basis = sh_l2_basis_f64(dx, dy, dz);
						let base = ((y * map.width + x) * 3) as usize;
						let r = map.pixels[base].max(0.0) as f64;
						let g = map.pixels[base + 1].max(0.0) as f64;
						let b = map.pixels[base + 2].max(0.0) as f64;
						for k in 0..9 {
							let w = basis[k] * sin_t;
							accum[k][0] += r * w;
							accum[k][1] += g * w;
							accum[k][2] += b * w;
						}
						weight_sum += sin_t;
					}
				}
				if weight_sum <= 1e-12 {
					return Self::Zero;
				}
				// dw = 4π * (sin_t / weight_sum), times Lambertian band factors.
				const BAND: [f64; 9] = [
					1.0,
					2.0 / 3.0,
					2.0 / 3.0,
					2.0 / 3.0,
					0.25,
					0.25,
					0.25,
					0.25,
					0.25,
				];
				let norm = (4.0 * std::f64::consts::PI) / weight_sum;
				let mut coeff = [[0.0f32; 3]; 9];
				for k in 0..9 {
					let f = norm * BAND[k];
					coeff[k] = [
						(accum[k][0] * f) as f32,
						(accum[k][1] * f) as f32,
						(accum[k][2] * f) as f32,
					];
				}
				Self::ShL2 {
					coeff,
					scale: ambient_scale,
				}
			}
		}
	}

	fn eval(&self, normal: [f32; 3]) -> [f32; 3] {
		match self {
			Self::Zero => [0.0; 3],
			Self::Hemisphere { sky, ground, scale } => {
				// Cosine-weighted hemisphere integral of lerp(ground, sky, (dir.y + 1)/2):
				// int_{hemi(N)} dir.y cos(theta) d_omega / PI = (2/3) * N.y.
				let t = (0.5 + (1.0 / 3.0) * normal[1]).clamp(0.0, 1.0);
				[
					lerp(ground[0], sky[0], t) * *scale,
					lerp(ground[1], sky[1], t) * *scale,
					lerp(ground[2], sky[2], t) * *scale,
				]
			}
			Self::ShL2 { coeff, scale } => {
				let basis = sh_l2_basis_f64(normal[0] as f64, normal[1] as f64, normal[2] as f64);
				let mut out = [0.0f32; 3];
				for k in 0..9 {
					let b = basis[k] as f32;
					out[0] += coeff[k][0] * b;
					out[1] += coeff[k][1] * b;
					out[2] += coeff[k][2] * b;
				}
				[
					out[0].max(0.0) * *scale,
					out[1].max(0.0) * *scale,
					out[2].max(0.0) * *scale,
				]
			}
		}
	}
}

/// Real orthonormal spherical harmonics basis (bands 0..=2).
#[inline]
fn sh_l2_basis_f64(x: f64, y: f64, z: f64) -> [f64; 9] {
	[
		0.282_094_791_773_878_14,                       // Y00
		0.488_602_511_902_919_9 * y,                    // Y1,-1
		0.488_602_511_902_919_9 * z,                    // Y1,0
		0.488_602_511_902_919_9 * x,                    // Y1,1
		1.092_548_430_592_079_2 * x * y,                // Y2,-2
		1.092_548_430_592_079_2 * y * z,                // Y2,-1
		0.315_391_565_252_520_05 * (3.0 * z * z - 1.0), // Y2,0
		1.092_548_430_592_079_2 * x * z,                // Y2,1
		0.546_274_215_296_039_6 * (x * x - y * y),      // Y2,2
	]
}

/// Smooth distance attenuation matching `point_attenuation` in `lights.slang`.
#[inline]
fn point_attenuation(dist_sq: f32, radius: f32) -> f32 {
	if radius <= 0.0 {
		return 1.0 / (dist_sq + 1.0);
	}
	let r2 = radius * radius;
	let ratio = dist_sq / r2.max(1e-8);
	let w = (1.0 - ratio * ratio).clamp(0.0, 1.0);
	let soft_sq = (r2 * 0.015).max(1e-6);
	(w * w) / (dist_sq + soft_sq)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
	let denom = edge1 - edge0;
	if denom.abs() <= 1e-8 {
		return if x >= edge1 { 1.0 } else { 0.0 };
	}
	let t = ((x - edge0) / denom).clamp(0.0, 1.0);
	t * t * (3.0 - 2.0 * t)
}

#[inline]
fn boosted_albedo(albedo: [f32; 3], boost: f32) -> [f32; 3] {
	let max_albedo = if boost > 1.0 { 0.95 } else { 1.0 };
	[
		(albedo[0] * boost).clamp(0.0, max_albedo),
		(albedo[1] * boost).clamp(0.0, max_albedo),
		(albedo[2] * boost).clamp(0.0, max_albedo),
	]
}

/// Bake a world-space 3D irradiance probe volume from opaque triangles and
/// lighting settings using the software BVH.
pub(crate) fn bake_probe_volume(
	triangles: Vec<GiTriangle>,
	bounds: Aabb,
	settings: &GiBakeSettings,
) -> Option<GiProbeVolume> {
	let bvh = GiBvh::build(triangles);
	if bvh.is_empty() {
		return None;
	}
	let quality = settings.quality.clamp(0.5, 2.0);
	let diffuse_boost = settings.diffuse_boost.clamp(0.5, 4.0);
	let sky_occlusion = settings.sky_occlusion.clamp(0.0, 1.0);
	let bounces = settings.bounces.clamp(1, 4);
	let rays_per_probe = (RAYS_PER_PROBE as f32 * quality).round().clamp(32.0, 128.0) as usize;
	let max_total_probes = (MAX_TOTAL_PROBES as f32 * quality)
		.round()
		.clamp(192.0, 768.0) as u32;
	let max_grid_dim = if quality > 1.25 { 12 } else { MAX_GRID_DIM };

	let raw_extent = [
		(bounds.max.x - bounds.min.x).max(0.0),
		(bounds.max.y - bounds.min.y).max(0.0),
		(bounds.max.z - bounds.min.z).max(0.0),
	];
	let diag =
		(raw_extent[0] * raw_extent[0] + raw_extent[1] * raw_extent[1] + raw_extent[2] * raw_extent[2])
			.sqrt()
			.max(0.1);
	let pad = [
		(raw_extent[0] * 0.08).max(diag * 0.02),
		(raw_extent[1] * 0.08).max(diag * 0.02),
		(raw_extent[2] * 0.08).max(diag * 0.02),
	];
	let grid_min = [
		bounds.min.x - pad[0],
		bounds.min.y - pad[1],
		bounds.min.z - pad[2],
	];
	let grid_max = [
		bounds.max.x + pad[0],
		bounds.max.y + pad[1],
		bounds.max.z + pad[2],
	];
	let padded_extent = [
		(grid_max[0] - grid_min[0]).max(0.05),
		(grid_max[1] - grid_min[1]).max(0.05),
		(grid_max[2] - grid_min[2]).max(0.05),
	];
	let dims = choose_grid_dims(padded_extent, max_total_probes, max_grid_dim);
	let cell_size = [
		padded_extent[0] / (dims[0] - 1) as f32,
		padded_extent[1] / (dims[1] - 1) as f32,
		padded_extent[2] / (dims[2] - 1) as f32,
	];
	let inv_cell_size = [
		cell_size[0].recip(),
		cell_size[1].recip(),
		cell_size[2].recip(),
	];
	let cell_diag =
		(cell_size[0] * cell_size[0] + cell_size[1] * cell_size[1] + cell_size[2] * cell_size[2])
			.sqrt();
	let max_moment_dist = cell_diag * 1.5;
	let shadow_eps = (diag * 1e-4).max(1e-4);

	let probe_count = (dims[0] * dims[1] * dims[2]) as usize;
	let mut texels = vec![[0.0f32; 4]; probe_count * PROBE_TEXELS as usize];
	let mut probe_origins = Vec::with_capacity(probe_count);
	let mut probe_rays = Vec::with_capacity(probe_count * rays_per_probe);
	let mut probe_face_weights = vec![[0.0f32; 6]; probe_count];

	// ── Pass 1: Trace geometry rays + accumulate Bounce 1 (direct + emissive) and Sky Visibility ──
	let base_dirs = fibonacci_sphere_dirs(rays_per_probe);
	let inv_rays = 1.0 / rays_per_probe as f32;

	for iz in 0..dims[2] {
		for iy in 0..dims[1] {
			for ix in 0..dims[0] {
				let probe_idx = ((iz * dims[1] + iy) * dims[0] + ix) as usize;
				let origin = [
					grid_min[0] + ix as f32 * cell_size[0],
					grid_min[1] + iy as f32 * cell_size[1],
					grid_min[2] + iz as f32 * cell_size[2],
				];
				probe_origins.push(origin);

				// Deterministic per-probe rotation around Y so adjacent probes
				// decorrelate angularly without temporal shimmer.
				let hash = probe_hash(ix, iy, iz);
				let yaw = hash * (2.0 * PI);
				let (sin_y, cos_y) = yaw.sin_cos();

				let mut face_accum = [[0.0f32; 4]; 6];
				let mut face_w = [0.0f32; 6];
				let mut sum_dist = 0.0f32;
				let mut sum_dist_sq = 0.0f32;
				let mut back_hits = 0u32;

				for &base_d in &base_dirs {
					let dir = [
						base_d[0] * cos_y - base_d[2] * sin_y,
						base_d[1],
						base_d[0] * sin_y + base_d[2] * cos_y,
					];
					let hit = bvh.intersect(origin, dir, 1e-4, 1e6);
					let (radiance, sky_vis, moment_d, record) = match hit {
						Some(h) => {
							let tri = &bvh.triangles[h.tri_index as usize];
							if !h.front_face && !tri.double_sided {
								back_hits += 1;
								// Backface hits clamp depth moment to 0 so surfaces across
								// a thin wall fail the Chebyshev visibility test.
								(
									[0.0; 3],
									0.0,
									0.0,
									ProbeRayHit {
										dir,
										tri_index: h.tri_index,
										t: h.t,
										shadeable: false,
										front_face: false,
									},
								)
							} else {
								let shading_normal = if h.front_face {
									tri.normal
								} else {
									scale3(tri.normal, -1.0)
								};
								let hit_pos = add3(origin, scale3(dir, h.t));
								let albedo = boosted_albedo(tri.albedo, diffuse_boost);
								let mut rad = tri.emission;
								let shadow_origin = add3(hit_pos, scale3(shading_normal, shadow_eps));
								for dl in &settings.directional {
									let ndotl = dot3(shading_normal, dl.direction);
									if ndotl > 1e-4
										&& dl.intensity > 0.0
										&& !bvh.occluded(shadow_origin, dl.direction, shadow_eps, 1e6)
									{
										let scale = dl.intensity * ndotl * (1.0 / PI);
										rad[0] += albedo[0] * dl.color[0] * scale;
										rad[1] += albedo[1] * dl.color[1] * scale;
										rad[2] += albedo[2] * dl.color[2] * scale;
									}
								}
								for pl in &settings.point {
									if pl.intensity <= 0.0 {
										continue;
									}
									let delta = sub3(pl.position, hit_pos);
									let dist_sq = dot3(delta, delta);
									if dist_sq <= 1e-10 {
										continue;
									}
									let dist = dist_sq.sqrt();
									if pl.radius > 0.0 && dist >= pl.radius {
										continue;
									}
									let l = scale3(delta, dist.recip());
									let ndotl = dot3(shading_normal, l);
									if ndotl <= 1e-4 {
										continue;
									}
									let max_t = (dist - shadow_eps).max(shadow_eps);
									if !bvh.occluded(shadow_origin, l, shadow_eps, max_t) {
										let scale =
											pl.intensity * point_attenuation(dist_sq, pl.radius) * ndotl * (1.0 / PI);
										rad[0] += albedo[0] * pl.color[0] * scale;
										rad[1] += albedo[1] * pl.color[1] * scale;
										rad[2] += albedo[2] * pl.color[2] * scale;
									}
								}
								for sl in &settings.spot {
									if sl.intensity <= 0.0 {
										continue;
									}
									let delta = sub3(sl.position, hit_pos);
									let dist_sq = dot3(delta, delta);
									if dist_sq <= 1e-10 {
										continue;
									}
									let dist = dist_sq.sqrt();
									if sl.radius > 0.0 && dist >= sl.radius {
										continue;
									}
									let l = scale3(delta, dist.recip());
									let ndotl = dot3(shading_normal, l);
									if ndotl <= 1e-4 {
										continue;
									}
									let cos_off_axis = -dot3(sl.direction, l);
									let cone = smoothstep(sl.cone_outer_cos, sl.cone_inner_cos, cos_off_axis);
									if cone <= 0.0 {
										continue;
									}
									let max_t = (dist - shadow_eps).max(shadow_eps);
									if !bvh.occluded(shadow_origin, l, shadow_eps, max_t) {
										let scale = sl.intensity
											* point_attenuation(dist_sq, sl.radius)
											* cone * ndotl
											* (1.0 / PI);
										rad[0] += albedo[0] * sl.color[0] * scale;
										rad[1] += albedo[1] * sl.color[1] * scale;
										rad[2] += albedo[2] * sl.color[2] * scale;
									}
								}
								(
									rad,
									0.0,
									h.t.min(max_moment_dist),
									ProbeRayHit {
										dir,
										tri_index: h.tri_index,
										t: h.t,
										shadeable: true,
										front_face: h.front_face,
									},
								)
							}
						}
						None => (
							[0.0; 3],
							1.0,
							max_moment_dist,
							ProbeRayHit {
								dir,
								tri_index: u32::MAX,
								t: max_moment_dist,
								shadeable: false,
								front_face: true,
							},
						),
					};
					probe_rays.push(record);
					sum_dist += moment_d;
					sum_dist_sq += moment_d * moment_d;
					for (face, axis) in CUBE_AXES.iter().enumerate() {
						let cos_w = dot3(dir, *axis);
						if cos_w > 0.0 {
							face_accum[face][0] += radiance[0] * cos_w;
							face_accum[face][1] += radiance[1] * cos_w;
							face_accum[face][2] += radiance[2] * cos_w;
							face_accum[face][3] += sky_vis * cos_w;
							face_w[face] += cos_w;
						}
					}
				}

				probe_face_weights[probe_idx] = face_w;
				let back_ratio = back_hits as f32 * inv_rays;
				// Smoothly zero out probes deeply embedded inside closed meshes.
				let validity = (1.0 - ((back_ratio - 0.15) / 0.25).clamp(0.0, 1.0)).clamp(0.0, 1.0);
				let base = probe_idx * PROBE_TEXELS as usize;
				for face in 0..6 {
					let inv_w = if face_w[face] > 1e-6 {
						face_w[face].recip()
					} else {
						0.0
					};
					texels[base + face] = [
						face_accum[face][0] * inv_w,
						face_accum[face][1] * inv_w,
						face_accum[face][2] * inv_w,
						(face_accum[face][3] * inv_w).clamp(0.0, 1.0),
					];
				}
				texels[base + 6] = [
					sum_dist * inv_rays,
					sum_dist_sq * inv_rays,
					validity,
					back_ratio,
				];
			}
		}
	}

	let mut volume = GiProbeVolume {
		grid_min,
		cell_size,
		inv_cell_size,
		dims,
		texels,
	};

	// ── Passes 2..=bounces: Iterative multi-bounce + occluded sky bounce (0 extra BVH traces) ──
	// Pass 2 bounces Bounce 1 + occluded sky off diffuse surfaces; passes 3+
	// propagate only the previous pass's incremental bounce delta so neither
	// sky nor earlier bounces are ever double-counted.
	if bounces > 1 {
		const SECONDARY_BOUNCE_GAIN: f32 = 0.85;
		let sky_irrad = SkyIrradiance::build(&settings.environment, settings.ambient_scale);
		let mut prev_bounce = volume.clone();
		let mut bounce_delta = vec![[[0.0f32; 3]; 6]; probe_count];
		for pass in 2..=bounces {
			let include_sky = pass == 2;
			for probe_idx in 0..probe_count {
				let origin = probe_origins[probe_idx];
				let rays = &probe_rays[probe_idx * rays_per_probe..(probe_idx + 1) * rays_per_probe];
				let mut face_accum = [[0.0f32; 3]; 6];
				for ray in rays {
					if ray.tri_index == u32::MAX || !ray.shadeable {
						continue;
					}
					let tri = &bvh.triangles[ray.tri_index as usize];
					let albedo = boosted_albedo(tri.albedo, diffuse_boost);
					if albedo[0] + albedo[1] + albedo[2] <= 1e-4 {
						continue;
					}
					let shading_normal = if ray.front_face {
						tri.normal
					} else {
						scale3(tri.normal, -1.0)
					};
					let hit_pos = add3(origin, scale3(ray.dir, ray.t));
					let (incoming_bounce, incoming_sky_vis) =
						prev_bounce.sample_probe(hit_pos, shading_normal);
					let incoming = if include_sky {
						let incoming_sky = sky_irrad.eval(shading_normal);
						[
							incoming_bounce[0] + incoming_sky_vis * incoming_sky[0],
							incoming_bounce[1] + incoming_sky_vis * incoming_sky[1],
							incoming_bounce[2] + incoming_sky_vis * incoming_sky[2],
						]
					} else {
						incoming_bounce
					};
					let bounced = [
						albedo[0] * incoming[0],
						albedo[1] * incoming[1],
						albedo[2] * incoming[2],
					];
					for (face, axis) in CUBE_AXES.iter().enumerate() {
						let cos_w = dot3(ray.dir, *axis);
						if cos_w > 0.0 {
							face_accum[face][0] += bounced[0] * cos_w;
							face_accum[face][1] += bounced[1] * cos_w;
							face_accum[face][2] += bounced[2] * cos_w;
						}
					}
				}
				let face_w = probe_face_weights[probe_idx];
				for face in 0..6 {
					let inv_w = if face_w[face] > 1e-6 {
						face_w[face].recip() * SECONDARY_BOUNCE_GAIN
					} else {
						0.0
					};
					bounce_delta[probe_idx][face] = [
						face_accum[face][0] * inv_w,
						face_accum[face][1] * inv_w,
						face_accum[face][2] * inv_w,
					];
				}
			}
			for (probe_idx, delta_faces) in bounce_delta.iter().enumerate() {
				let base = probe_idx * PROBE_TEXELS as usize;
				for (face, delta) in delta_faces.iter().enumerate() {
					for (dst_val, &src_val) in volume.texels[base + face][..3].iter_mut().zip(delta) {
						*dst_val += src_val;
					}
					if pass < bounces {
						prev_bounce.texels[base + face][..3].copy_from_slice(delta);
					}
				}
			}
		}
	}

	// Apply user sky-occlusion strength after multi-bounce so sky bounce uses
	// physical visibility while interior sky-ambient darkening remains tunable.
	if sky_occlusion < 1.0 {
		for probe_idx in 0..probe_count {
			let base = probe_idx * PROBE_TEXELS as usize;
			for face in 0..6 {
				let raw_vis = volume.texels[base + face][3];
				volume.texels[base + face][3] = lerp(1.0, raw_vis, sky_occlusion).clamp(0.0, 1.0);
			}
		}
	}

	Some(volume)
}

fn choose_grid_dims(extent: [f32; 3], max_total_probes: u32, max_grid_dim: u32) -> [u32; 3] {
	let e = [
		extent[0].max(1e-4),
		extent[1].max(1e-4),
		extent[2].max(1e-4),
	];
	// Choose probe spacing so the volume uses the probe budget proportionally
	// across all three axes rather than under-allocating thin walls or cliffs.
	let volume = (e[0] * e[1] * e[2]).max(1e-12);
	let cell = (volume / max_total_probes as f32).cbrt().max(1e-4);
	let mut dims = [
		((e[0] / cell).round() as u32).clamp(MIN_GRID_DIM, max_grid_dim),
		((e[1] / cell).round() as u32).clamp(MIN_GRID_DIM, max_grid_dim),
		((e[2] / cell).round() as u32).clamp(MIN_GRID_DIM, max_grid_dim),
	];
	while dims[0] * dims[1] * dims[2] > max_total_probes {
		let mut largest = 0;
		if dims[1] > dims[largest] {
			largest = 1;
		}
		if dims[2] > dims[largest] {
			largest = 2;
		}
		if dims[largest] <= MIN_GRID_DIM {
			break;
		}
		dims[largest] -= 1;
	}
	dims
}

fn fibonacci_sphere_dirs(count: usize) -> Vec<[f32; 3]> {
	const GOLDEN_ANGLE: f32 = 2.399_963_1; // PI * (3 - sqrt(5))
	let inv = 1.0 / count as f32;
	(0..count)
		.map(|i| {
			let y = 1.0 - 2.0 * (i as f32 + 0.5) * inv;
			let r = (1.0 - y * y).max(0.0).sqrt();
			let theta = GOLDEN_ANGLE * i as f32;
			let (s, c) = theta.sin_cos();
			[c * r, y, s * r]
		})
		.collect()
}

fn probe_hash(ix: u32, iy: u32, iz: u32) -> f32 {
	let mut h = ix
		.wrapping_mul(374_761_393)
		.wrapping_add(iy.wrapping_mul(668_265_263))
		.wrapping_add(iz.wrapping_mul(2_147_483_647));
	h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
	h ^= h >> 16;
	(h & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn aabb_intersect(
	min: &[f32; 3],
	max: &[f32; 3],
	origin: [f32; 3],
	inv_dir: [f32; 3],
	t_min: f32,
	t_max: f32,
) -> Option<f32> {
	let mut lo = t_min;
	let mut hi = t_max;
	for axis in 0..3 {
		let t0 = (min[axis] - origin[axis]) * inv_dir[axis];
		let t1 = (max[axis] - origin[axis]) * inv_dir[axis];
		let (near, far) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
		lo = lo.max(near);
		hi = hi.min(far);
		if hi < lo {
			return None;
		}
	}
	Some(lo)
}

#[inline]
fn intersect_triangle(
	origin: [f32; 3],
	dir: [f32; 3],
	tri: &GiTriangle,
	t_min: f32,
	t_max: f32,
) -> Option<(f32, bool)> {
	// Möller-Trumbore ray-triangle intersection (both sides so backfaces are detected).
	let pvec = cross3(dir, tri.e2);
	let det = dot3(tri.e1, pvec);
	if det.abs() < 1e-8 {
		return None;
	}
	let inv_det = det.recip();
	let tvec = sub3(origin, tri.v0);
	let u = dot3(tvec, pvec) * inv_det;
	if !(0.0..=1.0).contains(&u) {
		return None;
	}
	let qvec = cross3(tvec, tri.e1);
	let v = dot3(dir, qvec) * inv_det;
	if v < 0.0 || u + v > 1.0 {
		return None;
	}
	let t = dot3(tri.e2, qvec) * inv_det;
	if t >= t_min && t <= t_max {
		Some((t, det > 0.0))
	} else {
		None
	}
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
	[a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
	a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Valve-style 6-face cosine-convolved Ambient Cube lookup (`+X, -X, +Y, -Y, +Z, -Z`).
/// Strictly non-negative, energy-conserving (`nx² + ny² + nz² = 1`), zero
/// opposing-hemisphere bleed, and returns `[bounce_r, bounce_g, bounce_b, sky_vis]`.
#[inline]
fn eval_ambient_cube(faces: &[[f32; 4]], normal: [f32; 3]) -> [f32; 4] {
	let n2 = [
		normal[0] * normal[0],
		normal[1] * normal[1],
		normal[2] * normal[2],
	];
	let fx = faces[usize::from(normal[0] < 0.0)];
	let fy = faces[2 + usize::from(normal[1] < 0.0)];
	let fz = faces[4 + usize::from(normal[2] < 0.0)];
	[
		(fx[0] * n2[0] + fy[0] * n2[1] + fz[0] * n2[2]).max(0.0),
		(fx[1] * n2[0] + fy[1] * n2[1] + fz[1] * n2[2]).max(0.0),
		(fx[2] * n2[0] + fy[2] * n2[1] + fz[2] * n2[2]).max(0.0),
		(fx[3] * n2[0] + fy[3] * n2[1] + fz[3] * n2[2]).clamp(0.0, 1.0),
	]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[
		a[1] * b[2] - a[2] * b[1],
		a[2] * b[0] - a[0] * b[2],
		a[0] * b[1] - a[1] * b[0],
	]
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
	a + (b - a) * t
}
