use super::scalar::Float;
use super::vector::{Vec2, Vec3};

/// A packed origin/direction ray with a normalized direction.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ray<T: Float = f32> {
	pub origin: Vec3<T>,
	pub direction: Vec3<T>,
}

/// Barycentric position and distance of a ray-triangle intersection.
///
/// `barycentric` carries the `(u, v)` weights of `v1` and `v2`; the `v0`
/// weight is `1 - u - v`. `distance` is the ray parameter at the hit.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TriangleIntersection<T: Float = f32> {
	pub barycentric: Vec2<T>,
	pub distance: T,
}

pub type DRay = Ray<f64>;
pub type DTriangleIntersection = TriangleIntersection<f64>;

impl<T: Float> Ray<T> {
	/// Normalizes `direction`, returning `None` for a degenerate or
	/// non-finite ray.
	#[inline]
	pub fn try_new(origin: Vec3<T>, direction: Vec3<T>) -> Option<Self> {
		if !origin.is_finite() {
			return None;
		}
		let direction = direction.try_normalized()?;
		Some(Self { origin, direction })
	}

	/// Returns the point `origin + direction * distance`.
	#[inline]
	pub fn point_at(&self, distance: T) -> Vec3<T> {
		self.origin + self.direction * distance
	}

	/// Returns the distance to the plane through `plane_origin` with normal
	/// `plane_normal`, or `None` when the ray is parallel to the plane, the
	/// intersection lies behind the origin, or an input is invalid.
	///
	/// `plane_normal` need not be normalized. Donor: GLM `intersectRayPlane`.
	#[inline]
	pub fn try_intersect_plane(&self, plane_origin: Vec3<T>, plane_normal: Vec3<T>) -> Option<T> {
		if !plane_origin.is_finite() || !plane_normal.is_finite() {
			return None;
		}
		let denominator = self.direction.dot(plane_normal);
		if denominator.abs() <= T::EPSILON {
			return None;
		}
		let distance = (plane_origin - self.origin).dot(plane_normal) / denominator;
		(distance > T::ZERO && distance.is_finite()).then_some(distance)
	}

	/// Returns the barycentric position and distance of the hit on the
	/// triangle `v0, v1, v2`, or `None` for a miss or degenerate triangle.
	///
	/// The test is double-sided and does not reject hits behind the origin;
	/// check `distance` against zero when ray direction matters.
	/// Donor: GLM `intersectRayTriangle` (Möller–Trumbore).
	#[inline]
	pub fn try_intersect_triangle(
		self,
		v0: Vec3<T>,
		v1: Vec3<T>,
		v2: Vec3<T>,
	) -> Option<TriangleIntersection<T>> {
		if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() {
			return None;
		}
		let edge1 = v1 - v0;
		let edge2 = v2 - v0;
		let p = self.direction.cross(edge2);
		let det = edge1.dot(p);
		let mut barycentric = Vec2::default();
		let perpendicular;
		if det > T::ZERO {
			let distance = self.origin - v0;
			barycentric.x = distance.dot(p);
			if barycentric.x < T::ZERO || barycentric.x > det {
				return None;
			}
			perpendicular = distance.cross(edge1);
			barycentric.y = self.direction.dot(perpendicular);
			if barycentric.y < T::ZERO || barycentric.x + barycentric.y > det {
				return None;
			}
		} else if det < T::ZERO {
			let distance = self.origin - v0;
			barycentric.x = distance.dot(p);
			if barycentric.x > T::ZERO || barycentric.x < det {
				return None;
			}
			perpendicular = distance.cross(edge1);
			barycentric.y = self.direction.dot(perpendicular);
			if barycentric.y > T::ZERO || barycentric.x + barycentric.y < det {
				return None;
			}
		} else {
			return None;
		}
		let inverse_det = T::ONE / det;
		let distance = edge2.dot(perpendicular) * inverse_det;
		let barycentric = barycentric * inverse_det;
		(distance.is_finite() && barycentric.is_finite()).then_some(TriangleIntersection {
			barycentric,
			distance,
		})
	}

	/// Returns the distance to the nearest surface hit on the sphere with
	/// `center` and `radius`, or `None` for a miss or invalid input.
	///
	/// When the origin is inside the sphere the distance to the far surface
	/// is returned. Donor: GLM `intersectRaySphere`.
	#[inline]
	pub fn try_intersect_sphere(&self, center: Vec3<T>, radius: T) -> Option<T> {
		if !center.is_finite() || !radius.is_finite() || radius < T::ZERO {
			return None;
		}
		let radius_squared = radius * radius;
		let diff = center - self.origin;
		let t0 = diff.dot(self.direction);
		let d_squared = diff.dot(diff) - t0 * t0;
		if d_squared > radius_squared {
			return None;
		}
		let t1 = (radius_squared - d_squared).sqrt();
		let distance = if t0 > t1 + T::EPSILON {
			t0 - t1
		} else {
			t0 + t1
		};
		(distance > T::EPSILON && distance.is_finite()).then_some(distance)
	}

	/// Returns the distance to the axis-aligned box `[minimum, maximum]`, or
	/// `None` for a miss or invalid input.
	///
	/// When the origin is inside the box the distance to the exit face is
	/// returned. The slab method is a VLM addition; GLM has no ray-AABB
	/// donor.
	#[inline]
	pub fn try_intersect_aabb(&self, minimum: Vec3<T>, maximum: Vec3<T>) -> Option<T> {
		if !minimum.is_finite() || !maximum.is_finite() {
			return None;
		}
		let negative_infinity = T::from_f64(f64::NEG_INFINITY);
		let mut nearest = negative_infinity;
		let mut farthest = T::from_f64(f64::INFINITY);
		let origins = [self.origin.x, self.origin.y, self.origin.z];
		let directions = [self.direction.x, self.direction.y, self.direction.z];
		let minima = [minimum.x, minimum.y, minimum.z];
		let maxima = [maximum.x, maximum.y, maximum.z];
		for axis in 0..3 {
			if minima[axis] > maxima[axis] {
				return None;
			}
			if directions[axis] == T::ZERO {
				if origins[axis] < minima[axis] || origins[axis] > maxima[axis] {
					return None;
				}
				continue;
			}
			let inverse = T::ONE / directions[axis];
			let mut t1 = (minima[axis] - origins[axis]) * inverse;
			let mut t2 = (maxima[axis] - origins[axis]) * inverse;
			if t1 > t2 {
				std::mem::swap(&mut t1, &mut t2);
			}
			nearest = nearest.max(t1);
			farthest = farthest.min(t2);
			if nearest > farthest {
				return None;
			}
		}
		if farthest < T::ZERO {
			return None;
		}
		let distance = if nearest >= T::ZERO {
			nearest
		} else {
			farthest
		};
		distance.is_finite().then_some(distance)
	}
}
