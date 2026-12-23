use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::scalar::{Float, all_finite4, approx, degrees, radians, valid_tolerance};
use super::vector::Vec3;

/// Explicit Euler-axis application order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationOrder {
	Xyz,
	Xzy,
	Yxz,
	Yzx,
	Zxy,
	Zyx,
}

/// A packed vector-first quaternion `(x, y, z, w)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat<T: Float = f32> {
	pub x: T,
	pub y: T,
	pub z: T,
	pub w: T,
}

pub type Quatf = Quat<f32>;
pub type Quatd = Quat<f64>;

impl<T: Float> Default for Quat<T> {
	#[inline]
	fn default() -> Self {
		Self::identity()
	}
}

impl<T: Float> Quat<T> {
	#[inline]
	pub fn identity() -> Self {
		Self {
			x: T::ZERO,
			y: T::ZERO,
			z: T::ZERO,
			w: T::ONE,
		}
	}

	/// Constructs an axis-angle rotation, returning `None` for invalid input.
	#[inline]
	pub fn try_from_axis_angle(axis: Vec3<T>, angle_radians: T) -> Option<Self> {
		if !angle_radians.is_finite() {
			return None;
		}
		let axis = axis.try_normalized()?;
		let half_angle = angle_radians * T::HALF;
		let sine = half_angle.sin();
		let result = Self {
			x: axis.x * sine,
			y: axis.y * sine,
			z: axis.z * sine,
			w: half_angle.cos(),
		};
		result.is_finite().then_some(result)
	}

	#[inline(always)]
	pub fn is_finite(&self) -> bool {
		all_finite4(self.x, self.y, self.z, self.w)
	}

	#[inline(always)]
	pub fn norm_squared(&self) -> T {
		(self.x * self.x + self.y * self.y) + (self.z * self.z + self.w * self.w)
	}

	#[inline(always)]
	pub fn norm(&self) -> T {
		let squared = self.norm_squared();
		if squared > T::ZERO && squared < T::INFINITY {
			return squared.sqrt();
		}
		self.norm_scaled(squared)
	}

	#[cold]
	#[inline(never)]
	fn norm_scaled(&self, squared: T) -> T {
		if !self.is_finite() {
			return squared.sqrt();
		}
		let magnitude = self
			.x
			.abs()
			.max(self.y.abs())
			.max(self.z.abs())
			.max(self.w.abs());
		if magnitude == T::ZERO {
			return T::ZERO;
		}
		let scaled = *self / magnitude;
		magnitude * scaled.norm_squared().sqrt()
	}

	/// Returns a unit quaternion, or `None` for a zero or non-finite value.
	#[inline(always)]
	pub fn try_normalized(&self) -> Option<Self> {
		let squared = self.norm_squared();
		if squared > T::ZERO && squared < T::INFINITY {
			let inv = T::ONE / squared.sqrt();
			return Some(*self * inv);
		}
		self.try_normalized_scaled()
	}

	#[cold]
	#[inline(never)]
	fn try_normalized_scaled(&self) -> Option<Self> {
		if !self.is_finite() {
			return None;
		}
		let magnitude = self
			.x
			.abs()
			.max(self.y.abs())
			.max(self.z.abs())
			.max(self.w.abs());
		if magnitude <= T::ZERO {
			return None;
		}
		let scaled = *self / magnitude;
		let norm = scaled.norm();
		if !norm.is_finite() || norm <= T::ZERO {
			return None;
		}
		let result = scaled / norm;
		result.is_finite().then_some(result)
	}

	#[cold]
	#[inline(never)]
	fn try_normalized_cold(&self) -> Option<Self> {
		self.try_normalized()
	}

	#[inline(always)]
	pub fn conjugate(&self) -> Self {
		Self {
			x: -self.x,
			y: -self.y,
			z: -self.z,
			w: self.w,
		}
	}

	#[inline(always)]
	pub fn dot(&self, other: Self) -> T {
		(self.x * other.x + self.y * other.y) + (self.z * other.z + self.w * other.w)
	}

	#[inline(always)]
	pub fn try_inverse(&self, tolerance: T) -> Option<Self> {
		let squared = self.norm_squared();
		let two_tol = T::TWO * tolerance;
		let tol_sq4 = two_tol * two_tol;
		if tolerance >= T::ZERO
			&& squared > tol_sq4
			&& squared >= T::MIN_POSITIVE
			&& squared < T::INFINITY
		{
			return Some(self.conjugate() * (T::ONE / squared));
		}
		self.try_inverse_scaled(tolerance)
	}

	#[cold]
	#[inline(never)]
	fn try_inverse_scaled(&self, tolerance: T) -> Option<Self> {
		if !valid_tolerance(tolerance) || !self.is_finite() {
			return None;
		}
		let magnitude = self
			.x
			.abs()
			.max(self.y.abs())
			.max(self.z.abs())
			.max(self.w.abs());
		if magnitude <= tolerance {
			return None;
		}
		let scaled = *self / magnitude;
		let norm_squared = scaled.norm_squared();
		if !norm_squared.is_finite() || norm_squared <= T::ZERO {
			return None;
		}
		let result = (scaled.conjugate() / norm_squared) / magnitude;
		result.is_finite().then_some(result)
	}

	#[inline(always)]
	pub fn try_rotate(&self, vector: Vec3<T>) -> Option<Vec3<T>> {
		let squared = self.norm_squared();
		if (squared - T::ONE).abs() <= T::UNIT_TOLERANCE {
			let imaginary = Vec3 {
				x: self.x,
				y: self.y,
				z: self.z,
			};
			let twice_cross = imaginary.cross(vector) * T::TWO;
			return Some(vector + twice_cross * self.w + imaginary.cross(twice_cross));
		}
		self.try_rotate_slow(vector.x, vector.y, vector.z)
	}

	#[cold]
	#[inline(never)]
	fn try_rotate_slow(&self, vx: T, vy: T, vz: T) -> Option<Vec3<T>> {
		let unit = self.try_normalized()?;
		let vector = Vec3 {
			x: vx,
			y: vy,
			z: vz,
		};
		let imaginary = Vec3 {
			x: unit.x,
			y: unit.y,
			z: unit.z,
		};
		let twice_cross = imaginary.cross(vector) * T::TWO;
		Some(vector + twice_cross * unit.w + imaginary.cross(twice_cross))
	}

	#[inline]
	pub fn try_inverse_rotate(&self, vector: Vec3<T>) -> Option<Vec3<T>> {
		self.conjugate().try_rotate(vector)
	}

	/// Creates a rotation from finite Euler angles in radians.
	#[inline]
	pub fn try_from_euler_radians(angles: Vec3<T>, order: RotationOrder) -> Option<Self> {
		if !angles.is_finite() {
			return None;
		}
		let x = Self::try_from_axis_angle(
			Vec3 {
				x: T::ONE,
				y: T::ZERO,
				z: T::ZERO,
			},
			angles.x,
		)?;
		let y = Self::try_from_axis_angle(
			Vec3 {
				x: T::ZERO,
				y: T::ONE,
				z: T::ZERO,
			},
			angles.y,
		)?;
		let z = Self::try_from_axis_angle(
			Vec3 {
				x: T::ZERO,
				y: T::ZERO,
				z: T::ONE,
			},
			angles.z,
		)?;
		Some(match order {
			RotationOrder::Xyz => z * (y * x),
			RotationOrder::Xzy => y * (z * x),
			RotationOrder::Yxz => z * (x * y),
			RotationOrder::Yzx => x * (z * y),
			RotationOrder::Zxy => y * (x * z),
			RotationOrder::Zyx => x * (y * z),
		})
	}

	#[inline]
	pub fn try_from_euler_degrees(angles: Vec3<T>, order: RotationOrder) -> Option<Self> {
		Self::try_from_euler_radians(
			Vec3 {
				x: radians(angles.x),
				y: radians(angles.y),
				z: radians(angles.z),
			},
			order,
		)
	}

	#[inline]
	pub fn try_to_euler_radians(&self, order: RotationOrder) -> Option<Vec3<T>> {
		let q = self.try_normalized()?;
		let xx = q.x * q.x;
		let yy = q.y * q.y;
		let zz = q.z * q.z;
		let xy = q.x * q.y;
		let xz = q.x * q.z;
		let yz = q.y * q.z;
		let xw = q.x * q.w;
		let yw = q.y * q.w;
		let zw = q.z * q.w;
		let m11 = T::ONE - T::TWO * (yy + zz);
		let m12 = T::TWO * (xy - zw);
		let m13 = T::TWO * (xz + yw);
		let m21 = T::TWO * (xy + zw);
		let m22 = T::ONE - T::TWO * (xx + zz);
		let m23 = T::TWO * (yz - xw);
		let m31 = T::TWO * (xz - yw);
		let m32 = T::TWO * (yz + xw);
		let m33 = T::ONE - T::TWO * (xx + yy);
		let lock = T::ONE - T::EPSILON * T::from_f64(64.0);
		let mut result = Vec3::default();
		match order {
			RotationOrder::Zyx => {
				result.y = m13.max(-T::ONE).min(T::ONE).asin();
				if m13.abs() < lock {
					result.x = (-m23).atan2(m33);
					result.z = (-m12).atan2(m11);
				} else {
					result.x = m32.atan2(m22);
				}
			}
			RotationOrder::Zxy => {
				result.x = -m23.max(-T::ONE).min(T::ONE).asin();
				if m23.abs() < lock {
					result.y = m13.atan2(m33);
					result.z = m21.atan2(m22);
				} else {
					result.y = (-m31).atan2(m11);
				}
			}
			RotationOrder::Yxz => {
				result.x = m32.max(-T::ONE).min(T::ONE).asin();
				if m32.abs() < lock {
					result.y = (-m31).atan2(m33);
					result.z = (-m12).atan2(m22);
				} else {
					result.z = m21.atan2(m11);
				}
			}
			RotationOrder::Xyz => {
				result.y = -m31.max(-T::ONE).min(T::ONE).asin();
				if m31.abs() < lock {
					result.x = m32.atan2(m33);
					result.z = m21.atan2(m11);
				} else {
					result.z = (-m12).atan2(m22);
				}
			}
			RotationOrder::Xzy => {
				result.z = m21.max(-T::ONE).min(T::ONE).asin();
				if m21.abs() < lock {
					result.x = (-m23).atan2(m22);
					result.y = (-m31).atan2(m11);
				} else {
					result.y = m13.atan2(m33);
				}
			}
			RotationOrder::Yzx => {
				result.z = -m12.max(-T::ONE).min(T::ONE).asin();
				if m12.abs() < lock {
					result.x = m32.atan2(m22);
					result.y = m13.atan2(m11);
				} else {
					result.x = (-m23).atan2(m33);
				}
			}
		}
		Some(result)
	}

	#[inline]
	pub fn try_to_euler_degrees(&self, order: RotationOrder) -> Option<Vec3<T>> {
		let value = self.try_to_euler_radians(order)?;
		Some(Vec3 {
			x: degrees(value.x),
			y: degrees(value.y),
			z: degrees(value.z),
		})
	}

	/// Returns the component-wise linear blend without normalization or
	/// shortest-path sign correction.
	#[inline]
	pub fn lerp(&self, other: Self, amount: T) -> Self {
		*self * (T::ONE - amount) + other * amount
	}

	#[inline(always)]
	pub fn try_nlerp(&self, other: Self, amount: T) -> Option<Self> {
		let sa = self.norm_squared();
		let sb = other.norm_squared();
		if (sa - T::ONE).abs() + (sb - T::ONE).abs() <= T::UNIT_TOLERANCE {
			let mut b = other;
			if self.dot(b) < T::ZERO {
				b = -b;
			}
			let blended = *self + (b - *self) * amount;
			let rsq = blended.norm_squared();
			if rsq > T::ZERO && rsq <= T::MAX_FINITE {
				return Some(blended * (T::ONE / rsq.sqrt()));
			}
		}
		self.try_nlerp_slow(other.x, other.y, other.z, other.w, amount)
	}

	#[cold]
	#[inline(never)]
	fn try_nlerp_slow(&self, ox: T, oy: T, oz: T, ow: T, amount: T) -> Option<Self> {
		let other = Self {
			x: ox,
			y: oy,
			z: oz,
			w: ow,
		};
		let a = self.try_normalized()?;
		let mut b = other.try_normalized()?;
		if a.dot(b) < T::ZERO {
			b = -b;
		}
		(a + (b - a) * amount).try_normalized()
	}

	#[inline(always)]
	pub fn try_slerp(&self, other: Self, amount: T) -> Option<Self> {
		let sa = self.norm_squared();
		let sb = other.norm_squared();
		if (sa - T::ONE).abs() + (sb - T::ONE).abs() <= T::UNIT_TOLERANCE {
			let mut b = other;
			let mut cosine = self.dot(b);
			if cosine < T::ZERO {
				b = -b;
				cosine = -cosine;
			}
			if cosine > T::ONE - T::TOLERANCE {
				let blended = *self + (b - *self) * amount;
				let rsq = blended.norm_squared();
				if rsq > T::ZERO && rsq <= T::MAX_FINITE {
					return Some(blended * (T::ONE / rsq.sqrt()));
				}
				return self.try_slerp_slow(other.x, other.y, other.z, other.w, amount);
			}
			let angle = cosine.clamp_unit().acos();
			let sine = (T::ONE - cosine * cosine).sqrt();
			let (sin_t, cos_t) = (amount * angle).sin_cos_pair();
			let weight_b = sin_t / sine;
			let weight_a = cos_t - cosine * weight_b;
			let res = *self * weight_a + b * weight_b;
			let rsq = res.norm_squared();
			if (rsq - T::ONE).abs() <= T::UNIT_TOLERANCE {
				return Some(res);
			}
			return res.try_normalized_cold();
		}
		self.try_slerp_slow(other.x, other.y, other.z, other.w, amount)
	}

	#[cold]
	#[inline(never)]
	fn try_slerp_slow(&self, ox: T, oy: T, oz: T, ow: T, amount: T) -> Option<Self> {
		let other = Self {
			x: ox,
			y: oy,
			z: oz,
			w: ow,
		};
		let a = self.try_normalized()?;
		let mut b = other.try_normalized()?;
		let mut cosine = a.dot(b);
		if cosine < T::ZERO {
			b = -b;
			cosine = -cosine;
		}
		if cosine > T::ONE - T::TOLERANCE {
			return (a + (b - a) * amount).try_normalized();
		}
		cosine = cosine.clamp_unit();
		let angle = cosine.acos();
		let sine = (T::ONE - cosine * cosine).sqrt();
		let (sin_t, cos_t) = (amount * angle).sin_cos_pair();
		let weight_b = sin_t / sine;
		let weight_a = cos_t - cosine * weight_b;
		(a * weight_a + b * weight_b).try_normalized()
	}

	/// Returns the spherical spline interpolation between `self` and `other`
	/// with control quaternions `s1` and `s2`, or `None` for degenerate input.
	///
	/// `amount` is the parameter between `self` (at `0`) and `other` (at `1`).
	/// Inputs are normalized before the nested `mix` evaluation; the result is
	/// normalized as well.
	#[inline]
	pub fn try_squad(&self, other: Self, s1: Self, s2: Self, amount: T) -> Option<Self> {
		if !amount.is_finite() {
			return None;
		}
		let q1 = self.try_normalized()?;
		let q2 = other.try_normalized()?;
		let s1 = s1.try_normalized()?;
		let s2 = s2.try_normalized()?;
		let mix_a = q1.mix(q2, amount);
		let mix_b = s1.mix(s2, amount);
		mix_a
			.mix(mix_b, T::TWO * (T::ONE - amount) * amount)
			.try_normalized()
	}

	/// GLM `mix`: spherical interpolation without shortest-path sign
	/// correction. Falls back to linear interpolation near `cos(theta) == 1`.
	#[inline]
	fn mix(&self, other: Self, amount: T) -> Self {
		let cosine = self.dot(other);
		if cosine > T::ONE - T::EPSILON {
			return self.lerp(other, amount);
		}
		let angle = cosine.acos();
		(*self * ((T::ONE - amount) * angle).sin() + other * (amount * angle).sin()) / angle.sin()
	}

	#[inline]
	pub fn angle(&self) -> Option<T> {
		let q = self.try_normalized()?;
		Some(T::TWO * q.w.abs().max(-T::ONE).min(T::ONE).acos())
	}

	#[inline]
	pub fn axis(&self) -> Option<Vec3<T>> {
		let mut q = self.try_normalized()?;
		if q.w < T::ZERO {
			q = -q;
		}
		let sine_half = (T::ONE - q.w * q.w).max(T::ZERO).sqrt();
		if sine_half <= T::TOLERANCE {
			return Some(Vec3 {
				x: T::ONE,
				y: T::ZERO,
				z: T::ZERO,
			});
		}
		Some(Vec3 {
			x: q.x / sine_half,
			y: q.y / sine_half,
			z: q.z / sine_half,
		})
	}

	#[inline]
	pub fn approximately_equal(&self, other: Self, absolute: T, relative: T) -> bool {
		approx(self.x, other.x, absolute, relative)
			&& approx(self.y, other.y, absolute, relative)
			&& approx(self.z, other.z, absolute, relative)
			&& approx(self.w, other.w, absolute, relative)
	}
}

impl<T: Float> Add for Quat<T> {
	type Output = Self;

	#[inline]
	fn add(self, other: Self) -> Self {
		Self {
			x: self.x + other.x,
			y: self.y + other.y,
			z: self.z + other.z,
			w: self.w + other.w,
		}
	}
}

impl<T: Float> Sub for Quat<T> {
	type Output = Self;

	#[inline]
	fn sub(self, other: Self) -> Self {
		Self {
			x: self.x - other.x,
			y: self.y - other.y,
			z: self.z - other.z,
			w: self.w - other.w,
		}
	}
}

impl<T: Float> Mul<T> for Quat<T> {
	type Output = Self;

	#[inline]
	fn mul(self, scalar: T) -> Self {
		Self {
			x: self.x * scalar,
			y: self.y * scalar,
			z: self.z * scalar,
			w: self.w * scalar,
		}
	}
}

impl<T: Float> Mul for Quat<T> {
	type Output = Self;

	#[inline(always)]
	fn mul(self, other: Self) -> Self {
		let [x, y, z, w] = T::quat_mul(
			[self.x, self.y, self.z, self.w],
			[other.x, other.y, other.z, other.w],
		);
		Self { x, y, z, w }
	}
}

impl<T: Float> Div<T> for Quat<T> {
	type Output = Self;

	#[inline]
	fn div(self, scalar: T) -> Self {
		Self {
			x: self.x / scalar,
			y: self.y / scalar,
			z: self.z / scalar,
			w: self.w / scalar,
		}
	}
}

impl<T: Float> Neg for Quat<T> {
	type Output = Self;

	#[inline]
	fn neg(self) -> Self {
		Self {
			x: -self.x,
			y: -self.y,
			z: -self.z,
			w: -self.w,
		}
	}
}

impl<T: Float> AddAssign for Quat<T> {
	#[inline]
	fn add_assign(&mut self, other: Self) {
		*self = *self + other;
	}
}

impl<T: Float> SubAssign for Quat<T> {
	#[inline]
	fn sub_assign(&mut self, other: Self) {
		*self = *self - other;
	}
}

impl<T: Float> MulAssign<T> for Quat<T> {
	#[inline]
	fn mul_assign(&mut self, scalar: T) {
		*self = *self * scalar;
	}
}

impl<T: Float> MulAssign for Quat<T> {
	#[inline]
	fn mul_assign(&mut self, other: Self) {
		*self = *self * other;
	}
}

impl<T: Float> DivAssign<T> for Quat<T> {
	#[inline]
	fn div_assign(&mut self, scalar: T) {
		*self = *self / scalar;
	}
}

impl<T: Float> Vec3<T> {
	/// Rotates this vector around `axis` by `angle_radians`, or `None` for a
	/// degenerate axis or non-finite input.
	#[inline]
	pub fn try_rotated(&self, axis: Vec3<T>, angle_radians: T) -> Option<Self> {
		Quat::try_from_axis_angle(axis, angle_radians)?.try_rotate(*self)
	}
}

impl Mul<Quat<f32>> for f32 {
	type Output = Quat<f32>;

	#[inline]
	fn mul(self, quaternion: Quat<f32>) -> Self::Output {
		quaternion * self
	}
}

impl Mul<Quat<f64>> for f64 {
	type Output = Quat<f64>;

	#[inline]
	fn mul(self, quaternion: Quat<f64>) -> Self::Output {
		quaternion * self
	}
}
