use std::ops::{Add, Div, Mul, Neg};

use super::matrix::Mat4;
use super::quaternion::Quat;
use super::scalar::Float;
use super::vector::Vec3;

/// A rigid-transform dual quaternion `(real + dual * e)` with `e^2 = 0`.
///
/// The real part carries rotation; the dual part carries translation.
/// A unit dual quaternion transforms a point without the volume loss of
/// linear TRS blending, which is why it is the skinning primitive.
///
/// Donor: `glm/gtx/dual_quaternion.hpp` (`tdualquat`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualQuat<T: Float = f32> {
	pub real: Quat<T>,
	pub dual: Quat<T>,
}

pub type DualQuatf = DualQuat<f32>;
pub type DualQuatd = DualQuat<f64>;

impl<T: Float> Default for DualQuat<T> {
	#[inline]
	fn default() -> Self {
		Self::identity()
	}
}

impl<T: Float> DualQuat<T> {
	#[inline]
	pub fn identity() -> Self {
		Self {
			real: Quat::identity(),
			dual: Quat {
				x: T::ZERO,
				y: T::ZERO,
				z: T::ZERO,
				w: T::ZERO,
			},
		}
	}

	#[inline]
	pub fn new(real: Quat<T>, dual: Quat<T>) -> Self {
		Self { real, dual }
	}

	/// Builds the rigid transform from a rotation and a translation.
	///
	/// `dual = 0.5 * (0, translation) * rotation`; `None` on non-finite input.
	#[inline]
	pub fn try_from_rotation_translation(rotation: Quat<T>, translation: Vec3<T>) -> Option<Self> {
		if !rotation.is_finite() || !translation.is_finite() {
			return None;
		}
		let t = Quat {
			x: translation.x,
			y: translation.y,
			z: translation.z,
			w: T::ZERO,
		};
		Some(Self {
			real: rotation,
			dual: (t * rotation) * T::HALF,
		})
	}

	/// Converts an affine matrix, dropping any non-rigid content through the
	/// rotation-matrix to quaternion route.
	#[inline]
	pub fn try_from_mat4(transform: Mat4<T>, tolerance: T) -> Option<Self> {
		let rotation = Quat::try_from_rotation_matrix(transform.linear_part(), tolerance)?;
		let result = Self::try_from_rotation_translation(rotation, transform.translation_part())?;
		result.is_finite().then_some(result)
	}

	#[inline]
	pub fn is_finite(&self) -> bool {
		self.real.is_finite() && self.dual.is_finite()
	}

	/// Returns `self / |real|`, or `None` when `real` is degenerate.
	#[inline]
	pub fn try_normalized(&self) -> Option<Self> {
		let norm = self.real.norm();
		if !norm.is_finite() || norm <= T::ZERO {
			return None;
		}
		let result = *self / norm;
		result.is_finite().then_some(result)
	}

	/// Dual-quaternion linear blend (DLB), defined for `amount` in `[0, 1]`.
	///
	/// Picks the shortest-arc sign like `Quat::try_slerp`. Caller normalizes
	/// the result, matching the donor contract.
	#[inline]
	pub fn lerp(&self, other: Self, amount: T) -> Self {
		let sign = if self.real.dot(other.real) < T::ZERO {
			-amount
		} else {
			amount
		};
		*self * (T::ONE - amount) + other * sign
	}

	/// Returns the inverse of a unit dual quaternion, or `None` on
	/// non-finite input. Donor: `glm::inverse(tdualquat)`.
	#[inline]
	pub fn try_inverse(&self) -> Option<Self> {
		let real = self.real.conjugate();
		let dual = self.dual.conjugate();
		let result = Self {
			real,
			dual: dual + real * (-T::TWO * real.dot(dual)),
		};
		result.is_finite().then_some(result)
	}

	/// Transforms a point by this (unit) dual quaternion.
	///
	/// Donor: `glm::operator*(tdualquat, vec3)`.
	#[inline]
	pub fn try_transform_point(&self, point: Vec3<T>) -> Option<Vec3<T>> {
		let real_v = Vec3 {
			x: self.real.x,
			y: self.real.y,
			z: self.real.z,
		};
		let dual_v = Vec3 {
			x: self.dual.x,
			y: self.dual.y,
			z: self.dual.z,
		};
		let result = (real_v.cross(real_v.cross(point) + point * self.real.w + dual_v)
			+ dual_v * self.real.w
			- real_v * self.dual.w)
			* T::TWO
			+ point;
		result.is_finite().then_some(result)
	}

	/// Returns the rigid transform as an affine matrix, or `None` when
	/// `real` is degenerate. Donor: `glm::mat3x4_cast` re-rooted on the
	/// row-major `Mat4` layout.
	#[inline]
	pub fn try_to_mat4(&self, tolerance: T) -> Option<Mat4<T>> {
		let norm_squared = self.real.norm_squared();
		if !norm_squared.is_finite() || norm_squared <= tolerance * tolerance {
			return None;
		}
		let r = self.real / norm_squared;
		let rr = Quat {
			x: r.x * self.real.x,
			y: r.y * self.real.y,
			z: r.z * self.real.z,
			w: r.w * self.real.w,
		};
		let r = r * T::TWO;

		let xy = r.x * self.real.y;
		let xz = r.x * self.real.z;
		let yz = r.y * self.real.z;
		let wx = r.w * self.real.x;
		let wy = r.w * self.real.y;
		let wz = r.w * self.real.z;
		let d = self.dual;

		let result = Mat4 {
			m: [
				[rr.w + rr.x - rr.y - rr.z, xy + wz, xz - wy, T::ZERO],
				[xy - wz, rr.w + rr.y - rr.x - rr.z, yz + wx, T::ZERO],
				[xz + wy, yz - wx, rr.w + rr.z - rr.x - rr.y, T::ZERO],
				[
					-(d.w * r.x - d.x * r.w + d.y * r.z - d.z * r.y),
					-(d.w * r.y - d.x * r.z - d.y * r.w + d.z * r.x),
					-(d.w * r.z + d.x * r.y - d.y * r.x - d.z * r.w),
					T::ONE,
				],
			],
		};
		result.is_finite().then_some(result)
	}
}

impl<T: Float> Add for DualQuat<T> {
	type Output = Self;
	#[inline]
	fn add(self, other: Self) -> Self {
		Self {
			real: self.real + other.real,
			dual: self.dual + other.dual,
		}
	}
}

impl<T: Float> Neg for DualQuat<T> {
	type Output = Self;
	#[inline]
	fn neg(self) -> Self {
		Self {
			real: -self.real,
			dual: -self.dual,
		}
	}
}

/// Dual-quaternion product: `(r1r2, r1d2 + d1r2)`.
impl<T: Float> Mul for DualQuat<T> {
	type Output = Self;
	#[inline]
	fn mul(self, other: Self) -> Self {
		Self {
			real: self.real * other.real,
			dual: self.real * other.dual + self.dual * other.real,
		}
	}
}

impl<T: Float> Mul<T> for DualQuat<T> {
	type Output = Self;
	#[inline]
	fn mul(self, scalar: T) -> Self {
		Self {
			real: self.real * scalar,
			dual: self.dual * scalar,
		}
	}
}

impl<T: Float> Div<T> for DualQuat<T> {
	type Output = Self;
	#[inline]
	fn div(self, scalar: T) -> Self {
		Self {
			real: self.real / scalar,
			dual: self.dual / scalar,
		}
	}
}
