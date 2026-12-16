//! Tier 3 World-Space Global Illumination: software BVH + 3D irradiance probe
//! grid (DDGI-style L1 spherical harmonics with Chebyshev depth visibility).
//!
//! Runs purely on CPU/Vulkan 1.3 without hardware ray-tracing extensions
//! (`VK_KHR_ray_query` is not required). Probe baking is cached by a scene
//! geometry/material/lighting fingerprint so camera motion incurs zero re-bake
//! cost while material/emission or light edits update live.

use std::f32::consts::PI;

use super::Aabb;

#[cfg(test)]
#[path = "../../../../test/rs/lib/render/gi_unit.rs"]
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
const MAX_GRID_DIM: u32 = 8;
/// Soft upper bound on total probe count (`6×6×6 = 216` on cubic scenes,
/// `8×5×8 = 320` on wide scenes).
const MAX_TOTAL_PROBES: u32 = 256;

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
		if !min.iter().chain(&max).all(|v| v.is_finite()) {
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
			emission: [
				emission[0].clamp(0.0, 64.0),
				emission[1].clamp(0.0, 64.0),
				emission[2].clamp(0.0, 64.0),
			],
			centroid,
			min,
			max,
		})
	}
}

/// Directional light description used during probe bounce evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GiDirectionalLight {
	/// Unit vector pointing FROM surface TOWARD light source.
	pub(crate) direction: [f32; 3],
	/// Linear RGB color.
	pub(crate) color: [f32; 3],
	/// Linear intensity.
	pub(crate) intensity: f32,
}

/// Scene lighting environment passed to the probe baker.
#[derive(Clone, Debug)]
pub(crate) struct GiBakeSettings {
	pub(crate) directional: Vec<GiDirectionalLight>,
	/// Hemisphere sky radiance when a probe ray misses scene geometry.
	pub(crate) sky_color: [f32; 3],
	/// Hemisphere ground radiance when a probe ray misses scene geometry.
	pub(crate) ground_color: [f32; 3],
	/// Multiplier for sky/ground dome lighting on miss rays.
	pub(crate) ambient_scale: f32,
	/// Number of diffuse bounces (1 = direct + emissive + sky; 2 = + 1 indirect bounce).
	pub(crate) bounces: u32,
}

impl Default for GiBakeSettings {
	fn default() -> Self {
		Self {
			directional: Vec::new(),
			sky_color: [0.76, 0.87, 1.0],
			ground_color: [0.30, 0.23, 0.18],
			ambient_scale: 0.0,
			bounces: 2,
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

/// Baked 3D irradiance probe volume ready for GPU atlas upload (`R32G32B32A32_SFLOAT`).
///
/// Atlas layout: width = `dims[0] * 4`, height = `dims[1] * dims[2]`.
/// For probe `(ix, iy, iz)` at row `iz * dims[1] + iy` and column `ix * 4 + c`:
/// - `c = 0`: `sh_r` (`[L0_r, L1x_r, L1y_r, L1z_r]`, pre-convolved by cosine lobe / PI)
/// - `c = 1`: `sh_g` (`[L0_g, L1x_g, L1y_g, L1z_g]`)
/// - `c = 2`: `sh_b` (`[L0_b, L1x_b, L1y_b, L1z_b]`)
/// - `c = 3`: `[mean_dist, mean_dist_sq, validity, back_face_ratio]`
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
		self.dims[0] * 4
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
		((row * self.dims[0] + ix) * 4) as usize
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
	/// Returns diffuse indirect irradiance divided by PI (ready to multiply by albedo).
	pub(crate) fn sample_irradiance(&self, pos: [f32; 3], normal: [f32; 3]) -> [f32; 3] {
		if self.texels.is_empty() {
			return [0.0; 3];
		}
		let bias = self.mean_cell_size() * 0.22;
		let biased = add3(pos, scale3(normal, bias));
		let mut coord = [0.0f32; 3];
		let mut base = [0u32; 3];
		let mut frac = [0.0f32; 3];
		for axis in 0..3 {
			let max_idx = self.dims[axis].saturating_sub(1);
			let c = ((biased[axis] - self.grid_min[axis]) * self.inv_cell_size[axis])
				.clamp(0.0, max_idx as f32);
			let b = (c.floor() as u32).min(max_idx.saturating_sub(1));
			coord[axis] = c;
			base[axis] = b;
			frac[axis] = (c - b as f32).clamp(0.0, 1.0);
		}
		let mut sum = [0.0f32; 3];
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
			let vis = self.texels[idx + 3];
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
			let sh_r = self.texels[idx];
			let sh_g = self.texels[idx + 1];
			let sh_b = self.texels[idx + 2];
			let irrad = [
				eval_sh_l1_geomerics(sh_r, normal),
				eval_sh_l1_geomerics(sh_g, normal),
				eval_sh_l1_geomerics(sh_b, normal),
			];
			sum[0] += irrad[0] * w;
			sum[1] += irrad[1] * w;
			sum[2] += irrad[2] * w;
			weight_sum += w;
		}

		if weight_sum > 1e-5 {
			let inv = weight_sum.recip();
			[sum[0] * inv, sum[1] * inv, sum[2] * inv]
		} else {
			[0.0; 3]
		}
	}
}

#[derive(Clone, Copy)]
struct ProbeRayHit {
	dir: [f32; 3],
	/// `u32::MAX` indicates sky miss.
	tri_index: u32,
	t: f32,
	front_face: bool,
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
		(raw_extent[0] * 0.18).max(diag * 0.10),
		(raw_extent[1] * 0.18).max(diag * 0.10),
		(raw_extent[2] * 0.18).max(diag * 0.10),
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
	let dims = choose_grid_dims(padded_extent);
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
	let mut texels = vec![[0.0f32; 4]; probe_count * 4];
	let mut probe_origins = Vec::with_capacity(probe_count);
	let mut probe_rays = Vec::with_capacity(probe_count * RAYS_PER_PROBE);

	// ── Pass 1: Trace geometry rays + accumulate Bounce 1 (direct + emissive + sky) ──
	let base_dirs = fibonacci_sphere_dirs(RAYS_PER_PROBE);
	let inv_rays = 1.0 / RAYS_PER_PROBE as f32;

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

				let mut c0 = [0.0f32; 3];
				let mut c1x = [0.0f32; 3];
				let mut c1y = [0.0f32; 3];
				let mut c1z = [0.0f32; 3];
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
					let (radiance, moment_d, record) = match hit {
						Some(h) => {
							let tri = &bvh.triangles[h.tri_index as usize];
							if !h.front_face {
								back_hits += 1;
								// Backface hits clamp depth moment to 0 so surfaces across
								// a thin wall fail the Chebyshev visibility test.
								(
									[0.0; 3],
									0.0,
									ProbeRayHit {
										dir,
										tri_index: h.tri_index,
										t: h.t,
										front_face: false,
									},
								)
							} else {
								let hit_pos = add3(origin, scale3(dir, h.t));
								let mut rad = tri.emission;
								let shadow_origin = add3(hit_pos, scale3(tri.normal, shadow_eps));
								for dl in &settings.directional {
									let ndotl = dot3(tri.normal, dl.direction);
									if ndotl > 1e-4
										&& dl.intensity > 0.0
										&& !bvh.occluded(shadow_origin, dl.direction, shadow_eps, 1e6)
									{
										let scale = dl.intensity * ndotl * (1.0 / PI);
										rad[0] += tri.albedo[0] * dl.color[0] * scale;
										rad[1] += tri.albedo[1] * dl.color[1] * scale;
										rad[2] += tri.albedo[2] * dl.color[2] * scale;
									}
								}
								(
									rad,
									h.t.min(max_moment_dist),
									ProbeRayHit {
										dir,
										tri_index: h.tri_index,
										t: h.t,
										front_face: true,
									},
								)
							}
						}
						None => {
							let sky_t = (dir[1] * 0.5 + 0.5).clamp(0.0, 1.0);
							let rad = [
								lerp(settings.ground_color[0], settings.sky_color[0], sky_t)
									* settings.ambient_scale,
								lerp(settings.ground_color[1], settings.sky_color[1], sky_t)
									* settings.ambient_scale,
								lerp(settings.ground_color[2], settings.sky_color[2], sky_t)
									* settings.ambient_scale,
							];
							(
								rad,
								max_moment_dist,
								ProbeRayHit {
									dir,
									tri_index: u32::MAX,
									t: max_moment_dist,
									front_face: true,
								},
							)
						}
					};
					probe_rays.push(record);
					sum_dist += moment_d;
					sum_dist_sq += moment_d * moment_d;
					for ch in 0..3 {
						c0[ch] += radiance[ch];
						c1x[ch] += radiance[ch] * dir[0];
						c1y[ch] += radiance[ch] * dir[1];
						c1z[ch] += radiance[ch] * dir[2];
					}
				}

				let back_ratio = back_hits as f32 * inv_rays;
				// Smoothly zero out probes deeply embedded inside closed meshes.
				let validity = (1.0 - ((back_ratio - 0.15) / 0.25).clamp(0.0, 1.0)).clamp(0.0, 1.0);
				let base = probe_idx * 4;
				// Raw L1 SH moments for Geomerics non-linear irradiance reconstruction:
				//   L0 = (1/N) * sum(L), L1 = (1/N) * sum(L * d)  (|L1| <= L0).
				texels[base] = [
					c0[0] * inv_rays,
					c1x[0] * inv_rays,
					c1y[0] * inv_rays,
					c1z[0] * inv_rays,
				];
				texels[base + 1] = [
					c0[1] * inv_rays,
					c1x[1] * inv_rays,
					c1y[1] * inv_rays,
					c1z[1] * inv_rays,
				];
				texels[base + 2] = [
					c0[2] * inv_rays,
					c1x[2] * inv_rays,
					c1y[2] * inv_rays,
					c1z[2] * inv_rays,
				];
				texels[base + 3] = [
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

	// ── Pass 2: Secondary diffuse bounce using cached ray hits (0 extra BVH traces) ──
	if settings.bounces > 1 {
		let bounce1 = volume.clone();
		let mut bounce_delta = vec![[0.0f32; 4]; probe_count * 3];
		for probe_idx in 0..probe_count {
			let origin = probe_origins[probe_idx];
			let rays = &probe_rays[probe_idx * RAYS_PER_PROBE..(probe_idx + 1) * RAYS_PER_PROBE];
			let mut c0 = [0.0f32; 3];
			let mut c1x = [0.0f32; 3];
			let mut c1y = [0.0f32; 3];
			let mut c1z = [0.0f32; 3];
			for ray in rays {
				if ray.tri_index == u32::MAX || !ray.front_face {
					continue;
				}
				let tri = &bvh.triangles[ray.tri_index as usize];
				if tri.albedo[0] + tri.albedo[1] + tri.albedo[2] <= 1e-4 {
					continue;
				}
				let hit_pos = add3(origin, scale3(ray.dir, ray.t));
				let incoming = bounce1.sample_irradiance(hit_pos, tri.normal);
				let bounced = [
					tri.albedo[0] * incoming[0],
					tri.albedo[1] * incoming[1],
					tri.albedo[2] * incoming[2],
				];
				for ch in 0..3 {
					c0[ch] += bounced[ch];
					c1x[ch] += bounced[ch] * ray.dir[0];
					c1y[ch] += bounced[ch] * ray.dir[1];
					c1z[ch] += bounced[ch] * ray.dir[2];
				}
			}
			let dst = probe_idx * 3;
			bounce_delta[dst] = [
				c0[0] * inv_rays,
				c1x[0] * inv_rays,
				c1y[0] * inv_rays,
				c1z[0] * inv_rays,
			];
			bounce_delta[dst + 1] = [
				c0[1] * inv_rays,
				c1x[1] * inv_rays,
				c1y[1] * inv_rays,
				c1z[1] * inv_rays,
			];
			bounce_delta[dst + 2] = [
				c0[2] * inv_rays,
				c1x[2] * inv_rays,
				c1y[2] * inv_rays,
				c1z[2] * inv_rays,
			];
		}
		// Energy-conserving secondary bounce blend.
		const SECONDARY_BOUNCE_GAIN: f32 = 0.85;
		for probe_idx in 0..probe_count {
			let base = probe_idx * 4;
			let src = probe_idx * 3;
			for ch in 0..3 {
				for (dst_val, src_val) in volume.texels[base + ch]
					.iter_mut()
					.zip(&bounce_delta[src + ch])
				{
					*dst_val += *src_val * SECONDARY_BOUNCE_GAIN;
				}
			}
		}
	}

	Some(volume)
}

fn choose_grid_dims(extent: [f32; 3]) -> [u32; 3] {
	let max_e = extent[0].max(extent[1]).max(extent[2]).max(1e-4);
	// Scale initial counts proportionally to axis extent, then clamp to budget.
	let mut dims = [
		((extent[0] / max_e) * 6.0).round() as u32,
		((extent[1] / max_e) * 6.0).round() as u32,
		((extent[2] / max_e) * 6.0).round() as u32,
	];
	for d in &mut dims {
		*d = (*d).clamp(MIN_GRID_DIM, MAX_GRID_DIM);
	}
	while dims[0] * dims[1] * dims[2] > MAX_TOTAL_PROBES {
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

/// Geomerics non-linear L1 SH irradiance reconstruction (divided by PI).
/// Strictly non-negative and ringing-free even under high-contrast emissives.
#[inline]
fn eval_sh_l1_geomerics(sh: [f32; 4], normal: [f32; 3]) -> f32 {
	let r0 = sh[0].max(0.0);
	if r0 <= 1e-6 {
		return 0.0;
	}
	let l1 = [sh[1], sh[2], sh[3]];
	let r1 = dot3(l1, l1).sqrt();
	if r1 <= 1e-6 {
		return r0;
	}
	let r_ratio = (r1 / r0).min(1.0);
	let dir_l1 = scale3(l1, r1.recip());
	let q = (0.5 * (1.0 + dot3(dir_l1, normal))).clamp(0.0, 1.0);
	let p = 1.0 + 2.0 * r_ratio;
	let a = (1.0 - r_ratio) / (1.0 + r_ratio);
	let val = r0 * (a + (1.0 - a) * (p + 1.0) * q.powf(p));
	val.max(0.0)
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
