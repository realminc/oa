use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::quaternion::Quat;
use super::scalar::{Float, all_finite3, approx, valid_tolerance};
use super::vector::{Vec3, Vec4};

/// A packed 3×3 row-major matrix.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mat3<T: Float = f32> {
	pub m: [[T; 3]; 3],
}

/// A packed 4×4 row-major matrix.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mat4<T: Float = f32> {
	pub m: [[T; 4]; 4],
}

pub type Mat3f = Mat3<f32>;
pub type Mat4f = Mat4<f32>;
pub type Mat3d = Mat3<f64>;
pub type Mat4d = Mat4<f64>;

impl<T: Float> Mat4<T> {
	/// Re-encode the elements at another precision.
	#[inline]
	pub fn cast<U: Float>(self) -> Mat4<U>
	where
		T: Into<f64>,
	{
		Mat4 {
			m: self.m.map(|row| row.map(|v| U::from_f64(v.into()))),
		}
	}
}

impl<T: Float> Mat3<T> {
	#[inline]
	pub fn identity() -> Self {
		Self {
			m: [
				[T::ONE, T::ZERO, T::ZERO],
				[T::ZERO, T::ONE, T::ZERO],
				[T::ZERO, T::ZERO, T::ONE],
			],
		}
	}

	#[inline(always)]
	pub fn is_finite(&self) -> bool {
		T::mat3_is_finite(&self.m)
	}

	#[inline(always)]
	pub fn transpose(&self) -> Self {
		let m = &self.m;
		Self {
			m: [
				[m[0][0], m[1][0], m[2][0]],
				[m[0][1], m[1][1], m[2][1]],
				[m[0][2], m[1][2], m[2][2]],
			],
		}
	}

	#[inline(always)]
	pub fn determinant(&self) -> T {
		let m = &self.m;
		m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
			- m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
			+ m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
	}

	/// Call-free fast path for `Mat3::try_inverse`, returning `None` on
	/// singular, extreme-scale, or ill-conditioned inputs so callers can
	/// hoist pure inverses out of loops.
	#[inline(always)]
	pub(crate) fn try_inverse_fast(&self, tolerance: T) -> Option<Self> {
		let m = &self.m;
		let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
		let c10 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
		let c20 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
		let det = m[0][0] * c00 + m[0][1] * c10 + m[0][2] * c20;
		let inv_det = T::ONE / det;

		let c01 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
		let c02 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
		let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
		let c12 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
		let c21 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
		let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];

		let r0 = m[0][0].abs() + m[0][1].abs() + m[0][2].abs();
		let r1 = m[1][0].abs() + m[1][1].abs() + m[1][2].abs();
		let r2 = m[2][0].abs() + m[2][1].abs() + m[2][2].abs();
		let matrix_norm = r0.fast_max(r1).fast_max(r2);

		let a0 = c00.abs() + c01.abs() + c02.abs();
		let a1 = c10.abs() + c11.abs() + c12.abs();
		let a2 = c20.abs() + c21.abs() + c22.abs();
		let adj_norm = a0.fast_max(a1).fast_max(a2);

		let abs_det = det.abs();
		let bound = (matrix_norm * matrix_norm).fast_max(adj_norm) * matrix_norm;
		if tolerance >= T::ZERO
			&& (r0 + r1 + r2) < T::SAFE_NORM_MAX
			&& abs_det >= T::SAFE_DET_MIN
			&& abs_det > tolerance * bound
		{
			return Some(Self {
				m: [
					[c00 * inv_det, c01 * inv_det, c02 * inv_det],
					[c10 * inv_det, c11 * inv_det, c12 * inv_det],
					[c20 * inv_det, c21 * inv_det, c22 * inv_det],
				],
			});
		}
		None
	}

	#[inline(always)]
	pub fn try_inverse(&self, tolerance: T) -> Option<Self> {
		if let Some(inverse) = self.try_inverse_fast(tolerance) {
			return Some(inverse);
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
			.m
			.iter()
			.flatten()
			.fold(T::ZERO, |largest, value| largest.max(value.abs()));
		if magnitude <= T::ZERO {
			return None;
		}
		let scaled = *self / magnitude;
		let determinant = scaled.determinant();
		if !determinant.is_finite() || determinant.abs() <= tolerance {
			return None;
		}
		let scale = (T::ONE / determinant) / magnitude;
		let m = scaled.m;
		let inverse = Self {
			m: [
				[
					(m[1][1] * m[2][2] - m[1][2] * m[2][1]) * scale,
					(m[0][2] * m[2][1] - m[0][1] * m[2][2]) * scale,
					(m[0][1] * m[1][2] - m[0][2] * m[1][1]) * scale,
				],
				[
					(m[1][2] * m[2][0] - m[1][0] * m[2][2]) * scale,
					(m[0][0] * m[2][2] - m[0][2] * m[2][0]) * scale,
					(m[0][2] * m[1][0] - m[0][0] * m[1][2]) * scale,
				],
				[
					(m[1][0] * m[2][1] - m[1][1] * m[2][0]) * scale,
					(m[0][1] * m[2][0] - m[0][0] * m[2][1]) * scale,
					(m[0][0] * m[1][1] - m[0][1] * m[1][0]) * scale,
				],
			],
		};
		if !inverse.is_finite() {
			return None;
		}
		let matrix_norm = row_norm3(*self);
		let inverse_norm = row_norm3(inverse);
		let condition = matrix_norm * inverse_norm;
		if !condition.is_finite() || condition <= T::ZERO || T::ONE / condition <= tolerance {
			return None;
		}
		Some(inverse)
	}

	#[inline]
	pub fn transform(&self, value: Vec3<T>) -> Vec3<T> {
		value * *self
	}

	/// Returns the component-wise product `m[i][j] * other[i][j]`.
	#[inline]
	pub fn component_mul(&self, other: Self) -> Self {
		let mut result = Self::default();
		for (row, values) in result.m.iter_mut().enumerate() {
			for (column, value) in values.iter_mut().enumerate() {
				*value = self.m[row][column] * other.m[row][column];
			}
		}
		result
	}

	/// Returns row `index`, or `None` when `index >= 3`.
	#[inline]
	pub fn try_row(&self, index: usize) -> Option<Vec3<T>> {
		if index >= 3 {
			return None;
		}
		Some(Vec3 {
			x: self.m[index][0],
			y: self.m[index][1],
			z: self.m[index][2],
		})
	}

	/// Returns column `index`, or `None` when `index >= 3`.
	#[inline]
	pub fn try_column(&self, index: usize) -> Option<Vec3<T>> {
		if index >= 3 {
			return None;
		}
		Some(Vec3 {
			x: self.m[0][index],
			y: self.m[1][index],
			z: self.m[2][index],
		})
	}

	/// Writes row `index`, returning `false` when `index >= 3`.
	#[inline]
	pub fn try_set_row(&mut self, index: usize, value: Vec3<T>) -> bool {
		if index >= 3 {
			return false;
		}
		self.m[index] = [value.x, value.y, value.z];
		true
	}

	/// Writes column `index`, returning `false` when `index >= 3`.
	#[inline]
	pub fn try_set_column(&mut self, index: usize, value: Vec3<T>) -> bool {
		if index >= 3 {
			return false;
		}
		self.m[0][index] = value.x;
		self.m[1][index] = value.y;
		self.m[2][index] = value.z;
		true
	}

	#[inline]
	pub fn approximately_equal(&self, other: Self, absolute: T, relative: T) -> bool {
		valid_tolerance(absolute)
			&& valid_tolerance(relative)
			&& self.m.iter().enumerate().all(|(row, values)| {
				values
					.iter()
					.enumerate()
					.all(|(column, value)| approx(*value, other.m[row][column], absolute, relative))
			})
	}
}

#[inline]
fn row_norm3<T: Float>(matrix: Mat3<T>) -> T {
	matrix.m.iter().fold(T::ZERO, |largest, row| {
		largest.max(row.iter().fold(T::ZERO, |sum, value| sum + value.abs()))
	})
}

impl<T: Float> Mat4<T> {
	#[inline]
	pub fn identity() -> Self {
		Self {
			m: [
				[T::ONE, T::ZERO, T::ZERO, T::ZERO],
				[T::ZERO, T::ONE, T::ZERO, T::ZERO],
				[T::ZERO, T::ZERO, T::ONE, T::ZERO],
				[T::ZERO, T::ZERO, T::ZERO, T::ONE],
			],
		}
	}

	#[inline(always)]
	pub fn is_finite(&self) -> bool {
		T::mat4_is_finite(&self.m)
	}

	#[inline(always)]
	pub fn transpose(&self) -> Self {
		Self {
			m: T::mat4_transpose(&self.m),
		}
	}

	/// Cofactor expansion matching GLM `detail::compute_inverse`'s sub-factor
	/// formulation; the determinant is transpose-invariant, so the donor's
	/// column-major expression evaluates identically on this row-major layout.
	#[inline(always)]
	pub fn determinant(&self) -> T {
		T::mat4_determinant(&self.m)
	}

	/// Call-free fast path for `Mat4::try_inverse`, enabling loop-invariant
	/// hoisting in `Viewport::try_unproject`.
	#[inline(always)]
	pub(crate) fn try_inverse_fast(&self, tolerance: T) -> Option<Self> {
		if !valid_tolerance(tolerance) {
			return None;
		}
		if self.m[0][3] == T::ZERO
			&& self.m[1][3] == T::ZERO
			&& self.m[2][3] == T::ZERO
			&& self.m[3][3] == T::ONE
		{
			let inverse_linear = self.linear_part().try_inverse_fast(tolerance)?;
			let translation = self.translation_part();
			if (translation.x.abs() + translation.y.abs() + translation.z.abs()) <= T::MAX_FINITE {
				let inverse_translation = (-translation) * inverse_linear;
				if (inverse_translation.x.abs() + inverse_translation.y.abs() + inverse_translation.z.abs())
					<= T::MAX_FINITE
				{
					return Some(Self::new_from_affine(inverse_linear, inverse_translation));
				}
			}
			return None;
		}
		if !self.is_finite() {
			return None;
		}
		let inv_m = T::mat4_cofactor_inverse(&self.m)?;
		let residual_tolerance =
			(T::TOLERANCE * T::RESIDUAL_FACTOR).fast_max(tolerance * T::RESIDUAL_FACTOR);
		Self::residual_ok(&self.m, &inv_m, residual_tolerance).then_some(Self { m: inv_m })
	}

	#[inline(always)]
	fn residual_ok(a: &[[T; 4]; 4], b: &[[T; 4]; 4], tolerance: T) -> bool {
		let mut ok = true;
		for (row, ar) in a.iter().enumerate() {
			#[allow(clippy::needless_range_loop)]
			for column in 0..4 {
				let dot =
					ar[0] * b[0][column] + ar[1] * b[1][column] + ar[2] * b[2][column] + ar[3] * b[3][column];
				let expected = if row == column { T::ONE } else { T::ZERO };
				ok &= (dot - expected).abs() <= tolerance;
			}
		}
		ok
	}

	#[inline(always)]
	pub fn try_inverse(&self, tolerance: T) -> Option<Self> {
		if !valid_tolerance(tolerance) {
			return None;
		}
		if self.m[0][3] == T::ZERO
			&& self.m[1][3] == T::ZERO
			&& self.m[2][3] == T::ZERO
			&& self.m[3][3] == T::ONE
		{
			return self.try_affine_inverse_unchecked_col3(tolerance);
		}
		if !self.is_finite() {
			return None;
		}
		if let Some(inv_m) = T::mat4_cofactor_inverse(&self.m) {
			let residual_tolerance =
				(T::TOLERANCE * T::RESIDUAL_FACTOR).fast_max(tolerance * T::RESIDUAL_FACTOR);
			if Self::residual_ok(&self.m, &inv_m, residual_tolerance) {
				return Some(Self { m: inv_m });
			}
		}
		self.try_inverse_gaussian(tolerance)
	}

	#[cold]
	#[inline(never)]
	fn try_inverse_gaussian(&self, tolerance: T) -> Option<Self> {
		let mut augmented = [[T::ZERO; 8]; 4];
		let mut row_scale = [T::ZERO; 4];
		for row in 0..4 {
			for (column, value) in self.m[row].iter().copied().enumerate() {
				augmented[row][column] = value;
				row_scale[row] = row_scale[row].max(value.abs());
			}
			if row_scale[row] <= T::ZERO {
				return None;
			}
			augmented[row][row + 4] = T::ONE;
		}
		for pivot_column in 0..4 {
			let mut pivot_row = pivot_column;
			let mut pivot_ratio = augmented[pivot_row][pivot_column].abs() / row_scale[pivot_row];
			for row in (pivot_column + 1)..4 {
				let ratio = augmented[row][pivot_column].abs() / row_scale[row];
				if ratio > pivot_ratio {
					pivot_ratio = ratio;
					pivot_row = row;
				}
			}
			if !pivot_ratio.is_finite() || pivot_ratio <= tolerance {
				return None;
			}
			if pivot_row != pivot_column {
				augmented.swap(pivot_row, pivot_column);
				row_scale.swap(pivot_row, pivot_column);
			}
			let inverse_pivot = T::ONE / augmented[pivot_column][pivot_column];
			for value in &mut augmented[pivot_column] {
				*value = *value * inverse_pivot;
			}
			for row in 0..4 {
				if row == pivot_column {
					continue;
				}
				let factor = augmented[row][pivot_column];
				let pivot_values = augmented[pivot_column];
				for (column, value) in augmented[row].iter_mut().enumerate() {
					*value = *value - factor * pivot_values[column];
				}
			}
		}
		let mut inverse = Self::default();
		for (row, values) in inverse.m.iter_mut().enumerate() {
			for (column, value) in values.iter_mut().enumerate() {
				*value = augmented[row][column + 4];
			}
		}
		if !inverse.is_finite() {
			return None;
		}
		let residual = *self * inverse;
		let residual_tolerance =
			(T::TOLERANCE * T::RESIDUAL_FACTOR).max(tolerance * T::RESIDUAL_FACTOR);
		for row in 0..4 {
			for column in 0..4 {
				let expected = if row == column { T::ONE } else { T::ZERO };
				if (residual.m[row][column] - expected).abs() > residual_tolerance {
					return None;
				}
			}
		}
		Some(inverse)
	}

	#[inline]
	pub fn linear_part(&self) -> Mat3<T> {
		Mat3 {
			m: [
				[self.m[0][0], self.m[0][1], self.m[0][2]],
				[self.m[1][0], self.m[1][1], self.m[1][2]],
				[self.m[2][0], self.m[2][1], self.m[2][2]],
			],
		}
	}

	#[inline]
	pub fn translation_part(&self) -> Vec3<T> {
		Vec3 {
			x: self.m[3][0],
			y: self.m[3][1],
			z: self.m[3][2],
		}
	}

	#[inline]
	pub fn new_from_affine(linear: Mat3<T>, translation: Vec3<T>) -> Self {
		Self {
			m: [
				[linear.m[0][0], linear.m[0][1], linear.m[0][2], T::ZERO],
				[linear.m[1][0], linear.m[1][1], linear.m[1][2], T::ZERO],
				[linear.m[2][0], linear.m[2][1], linear.m[2][2], T::ZERO],
				[translation.x, translation.y, translation.z, T::ONE],
			],
		}
	}

	#[inline(always)]
	pub fn is_affine(&self, tolerance: T) -> bool {
		valid_tolerance(tolerance)
			&& self.is_finite()
			&& (self.m[0][3].abs() <= tolerance)
			&& (self.m[1][3].abs() <= tolerance)
			&& (self.m[2][3].abs() <= tolerance)
			&& ((self.m[3][3] - T::ONE).abs() <= tolerance)
	}

	#[inline(always)]
	fn try_affine_inverse_unchecked_col3(&self, tolerance: T) -> Option<Self> {
		let inverse_linear = self.linear_part().try_inverse(tolerance)?;
		let translation = self.translation_part();
		if !((translation.x.abs() + translation.y.abs() + translation.z.abs()) < T::INFINITY
			|| translation.is_finite())
		{
			return None;
		}
		let inverse_translation = (-translation) * inverse_linear;
		if (inverse_translation.x.abs() + inverse_translation.y.abs() + inverse_translation.z.abs())
			< T::INFINITY
			|| inverse_translation.is_finite()
		{
			return Some(Self::new_from_affine(inverse_linear, inverse_translation));
		}
		None
	}

	#[inline(always)]
	pub fn try_affine_inverse(&self, tolerance: T) -> Option<Self> {
		if !(valid_tolerance(tolerance)
			&& (self.m[0][3].abs() <= tolerance)
			&& (self.m[1][3].abs() <= tolerance)
			&& (self.m[2][3].abs() <= tolerance)
			&& ((self.m[3][3] - T::ONE).abs() <= tolerance))
		{
			return None;
		}
		self.try_affine_inverse_unchecked_col3(tolerance)
	}

	#[inline(always)]
	pub fn try_normal_matrix(&self, tolerance: T) -> Option<Mat3<T>> {
		let translation = self.translation_part();
		if !(valid_tolerance(tolerance)
			&& (self.m[0][3].abs() <= tolerance)
			&& (self.m[1][3].abs() <= tolerance)
			&& (self.m[2][3].abs() <= tolerance)
			&& ((self.m[3][3] - T::ONE).abs() <= tolerance)
			&& ((translation.x.abs() + translation.y.abs() + translation.z.abs()) < T::INFINITY
				|| translation.is_finite()))
		{
			return None;
		}
		Some(self.linear_part().try_inverse(tolerance)?.transpose())
	}

	#[inline(always)]
	pub fn transform(&self, value: Vec4<T>) -> Vec4<T> {
		value * *self
	}

	#[inline(always)]
	pub fn transform_point(&self, point: Vec3<T>) -> Vec3<T> {
		let m = &self.m;
		Vec3 {
			x: point.x * m[0][0] + point.y * m[1][0] + point.z * m[2][0] + m[3][0],
			y: point.x * m[0][1] + point.y * m[1][1] + point.z * m[2][1] + m[3][1],
			z: point.x * m[0][2] + point.y * m[1][2] + point.z * m[2][2] + m[3][2],
		}
	}

	#[inline(always)]
	pub fn transform_direction(&self, direction: Vec3<T>) -> Vec3<T> {
		let m = &self.m;
		Vec3 {
			x: direction.x * m[0][0] + direction.y * m[1][0] + direction.z * m[2][0],
			y: direction.x * m[0][1] + direction.y * m[1][1] + direction.z * m[2][1],
			z: direction.x * m[0][2] + direction.y * m[1][2] + direction.z * m[2][2],
		}
	}

	#[inline(always)]
	pub fn try_project_point(&self, point: Vec3<T>, tolerance: T) -> Option<Vec3<T>> {
		let m = &self.m;
		let hx = point.x * m[0][0] + point.y * m[1][0] + point.z * m[2][0] + m[3][0];
		let hy = point.x * m[0][1] + point.y * m[1][1] + point.z * m[2][1] + m[3][1];
		let hz = point.x * m[0][2] + point.y * m[1][2] + point.z * m[2][2] + m[3][2];
		let hw = point.x * m[0][3] + point.y * m[1][3] + point.z * m[2][3] + m[3][3];
		if tolerance >= T::ZERO
			&& tolerance <= T::MAX_FINITE
			&& hw.abs() > tolerance
			&& hw.abs() <= T::MAX_FINITE
		{
			let px = hx / hw;
			let py = hy / hw;
			let pz = hz / hw;
			if all_finite3(px, py, pz) {
				return Some(Vec3 {
					x: px,
					y: py,
					z: pz,
				});
			}
		}
		None
	}

	#[inline]
	pub fn try_transform_normal(&self, normal: Vec3<T>, tolerance: T) -> Option<Vec3<T>> {
		let transformed = self
			.try_inverse(tolerance)?
			.transpose()
			.transform_direction(normal);
		if transformed.length() <= tolerance {
			return None;
		}
		transformed.try_normalized()
	}

	#[inline]
	pub fn translation(value: Vec3<T>) -> Self {
		let mut result = Self::identity();
		result.m[3][0] = value.x;
		result.m[3][1] = value.y;
		result.m[3][2] = value.z;
		result
	}

	#[inline]
	pub fn scaling(value: Vec3<T>) -> Self {
		let mut result = Self::identity();
		result.m[0][0] = value.x;
		result.m[1][1] = value.y;
		result.m[2][2] = value.z;
		result
	}

	#[inline(always)]
	pub fn try_from_quaternion(rotation: Quat<T>) -> Option<Self> {
		let squared = rotation.norm_squared();
		if (squared - T::ONE).abs() <= T::UNIT_TOLERANCE {
			let xs = rotation.x * T::TWO;
			let ys = rotation.y * T::TWO;
			let zs = rotation.z * T::TWO;
			let xx = rotation.x * xs;
			let yy = rotation.y * ys;
			let zz = rotation.z * zs;
			let xy = rotation.x * ys;
			let xz = rotation.x * zs;
			let yz = rotation.y * zs;
			let wx = rotation.w * xs;
			let wy = rotation.w * ys;
			let wz = rotation.w * zs;
			return Some(Self {
				m: [
					[T::ONE - (yy + zz), xy + wz, xz - wy, T::ZERO],
					[xy - wz, T::ONE - (xx + zz), yz + wx, T::ZERO],
					[xz + wy, yz - wx, T::ONE - (xx + yy), T::ZERO],
					[T::ZERO, T::ZERO, T::ZERO, T::ONE],
				],
			});
		}
		Self::try_from_quaternion_scaled(rotation)
	}

	#[cold]
	#[inline(never)]
	fn try_from_quaternion_scaled(rotation: Quat<T>) -> Option<Self> {
		let q = rotation.try_normalized()?;
		let xx = q.x * q.x;
		let yy = q.y * q.y;
		let zz = q.z * q.z;
		let xy = q.x * q.y;
		let xz = q.x * q.z;
		let yz = q.y * q.z;
		let xw = q.x * q.w;
		let yw = q.y * q.w;
		let zw = q.z * q.w;
		Some(Self {
			m: [
				[
					T::ONE - T::TWO * (yy + zz),
					T::TWO * (xy + zw),
					T::TWO * (xz - yw),
					T::ZERO,
				],
				[
					T::TWO * (xy - zw),
					T::ONE - T::TWO * (xx + zz),
					T::TWO * (yz + xw),
					T::ZERO,
				],
				[
					T::TWO * (xz + yw),
					T::TWO * (yz - xw),
					T::ONE - T::TWO * (xx + yy),
					T::ZERO,
				],
				[T::ZERO, T::ZERO, T::ZERO, T::ONE],
			],
		})
	}

	#[inline(always)]
	pub fn try_compose_trs(translation: Vec3<T>, rotation: Quat<T>, scale: Vec3<T>) -> Option<Self> {
		let squared = rotation.norm_squared();
		if (squared - T::ONE).abs() <= T::UNIT_TOLERANCE && translation.is_finite() && scale.is_finite()
		{
			let xs = rotation.x * T::TWO;
			let ys = rotation.y * T::TWO;
			let zs = rotation.z * T::TWO;
			let xx = rotation.x * xs;
			let yy = rotation.y * ys;
			let zz = rotation.z * zs;
			let xy = rotation.x * ys;
			let xz = rotation.x * zs;
			let yz = rotation.y * zs;
			let wx = rotation.w * xs;
			let wy = rotation.w * ys;
			let wz = rotation.w * zs;
			let sx = scale.x;
			let sy = scale.y;
			let sz = scale.z;
			return Some(Self {
				m: [
					[
						(T::ONE - (yy + zz)) * sx,
						(xy + wz) * sx,
						(xz - wy) * sx,
						T::ZERO,
					],
					[
						(xy - wz) * sy,
						(T::ONE - (xx + zz)) * sy,
						(yz + wx) * sy,
						T::ZERO,
					],
					[
						(xz + wy) * sz,
						(yz - wx) * sz,
						(T::ONE - (xx + yy)) * sz,
						T::ZERO,
					],
					[translation.x, translation.y, translation.z, T::ONE],
				],
			});
		}
		Self::try_compose_trs_scaled(translation, rotation, scale)
	}

	#[cold]
	#[inline(never)]
	fn try_compose_trs_scaled(
		translation: Vec3<T>,
		rotation: Quat<T>,
		scale: Vec3<T>,
	) -> Option<Self> {
		if !translation.is_finite() || !scale.is_finite() {
			return None;
		}
		let mut result = Self::try_from_quaternion_scaled(rotation)?;
		for column in 0..3 {
			result.m[0][column] = result.m[0][column] * scale.x;
			result.m[1][column] = result.m[1][column] * scale.y;
			result.m[2][column] = result.m[2][column] * scale.z;
		}
		result.m[3][0] = translation.x;
		result.m[3][1] = translation.y;
		result.m[3][2] = translation.z;
		Some(result)
	}

	/// Returns the component-wise product `m[i][j] * other[i][j]`.
	#[inline]
	pub fn component_mul(&self, other: Self) -> Self {
		let mut result = Self::default();
		for (row, values) in result.m.iter_mut().enumerate() {
			for (column, value) in values.iter_mut().enumerate() {
				*value = self.m[row][column] * other.m[row][column];
			}
		}
		result
	}

	/// Returns row `index`, or `None` when `index >= 4`.
	#[inline]
	pub fn try_row(&self, index: usize) -> Option<Vec4<T>> {
		if index >= 4 {
			return None;
		}
		Some(Vec4 {
			x: self.m[index][0],
			y: self.m[index][1],
			z: self.m[index][2],
			w: self.m[index][3],
		})
	}

	/// Returns column `index`, or `None` when `index >= 4`.
	#[inline]
	pub fn try_column(&self, index: usize) -> Option<Vec4<T>> {
		if index >= 4 {
			return None;
		}
		Some(Vec4 {
			x: self.m[0][index],
			y: self.m[1][index],
			z: self.m[2][index],
			w: self.m[3][index],
		})
	}

	/// Writes row `index`, returning `false` when `index >= 4`.
	#[inline]
	pub fn try_set_row(&mut self, index: usize, value: Vec4<T>) -> bool {
		if index >= 4 {
			return false;
		}
		self.m[index] = [value.x, value.y, value.z, value.w];
		true
	}

	/// Writes column `index`, returning `false` when `index >= 4`.
	#[inline]
	pub fn try_set_column(&mut self, index: usize, value: Vec4<T>) -> bool {
		if index >= 4 {
			return false;
		}
		self.m[0][index] = value.x;
		self.m[1][index] = value.y;
		self.m[2][index] = value.z;
		self.m[3][index] = value.w;
		true
	}

	/// Returns `translation(value) * self`.
	///
	/// Under the row-vector convention the translation is applied before this
	/// matrix, matching GLM `translate(m, v)`; rows zero through two are
	/// unchanged.
	#[inline]
	pub fn translated(&self, value: Vec3<T>) -> Self {
		let mut result = *self;
		for (column, entry) in result.m[3].iter_mut().enumerate() {
			*entry = value.x * self.m[0][column]
				+ value.y * self.m[1][column]
				+ value.z * self.m[2][column]
				+ self.m[3][column];
		}
		result
	}

	/// Returns `scaling(value) * self`.
	///
	/// Under the row-vector convention the scaling is applied before this
	/// matrix, matching GLM `scale(m, v)`; the last row is unchanged.
	#[inline]
	pub fn scaled(&self, value: Vec3<T>) -> Self {
		let mut result = *self;
		let factors = [value.x, value.y, value.z];
		for (row, factor) in factors.iter().enumerate() {
			for entry in result.m[row].iter_mut() {
				*entry = *entry * *factor;
			}
		}
		result
	}

	/// Returns `rotation(axis, angle) * self`, or `None` for a degenerate
	/// axis or non-finite angle.
	///
	/// Under the row-vector convention the rotation is applied before this
	/// matrix, matching GLM `rotate(m, angle, v)`.
	#[inline]
	pub fn try_rotated(&self, angle_radians: T, axis: Vec3<T>) -> Option<Self> {
		let rotation = Self::try_from_quaternion(Quat::try_from_axis_angle(axis, angle_radians)?)?;
		Some(rotation * *self)
	}

	#[inline]
	pub fn approximately_equal(&self, other: Self, absolute: T, relative: T) -> bool {
		valid_tolerance(absolute)
			&& valid_tolerance(relative)
			&& self.m.iter().enumerate().all(|(row, values)| {
				values
					.iter()
					.enumerate()
					.all(|(column, value)| approx(*value, other.m[row][column], absolute, relative))
			})
	}
}

impl<T: Float> Add for Mat3<T> {
	type Output = Self;

	#[inline(always)]
	fn add(self, other: Self) -> Self {
		let (a, b) = (&self.m, &other.m);
		Self {
			m: [
				[a[0][0] + b[0][0], a[0][1] + b[0][1], a[0][2] + b[0][2]],
				[a[1][0] + b[1][0], a[1][1] + b[1][1], a[1][2] + b[1][2]],
				[a[2][0] + b[2][0], a[2][1] + b[2][1], a[2][2] + b[2][2]],
			],
		}
	}
}

impl<T: Float> Sub for Mat3<T> {
	type Output = Self;

	#[inline(always)]
	fn sub(self, other: Self) -> Self {
		let (a, b) = (&self.m, &other.m);
		Self {
			m: [
				[a[0][0] - b[0][0], a[0][1] - b[0][1], a[0][2] - b[0][2]],
				[a[1][0] - b[1][0], a[1][1] - b[1][1], a[1][2] - b[1][2]],
				[a[2][0] - b[2][0], a[2][1] - b[2][1], a[2][2] - b[2][2]],
			],
		}
	}
}

impl<T: Float> Mul<T> for Mat3<T> {
	type Output = Self;

	#[inline(always)]
	fn mul(self, scalar: T) -> Self {
		let a = &self.m;
		Self {
			m: [
				[a[0][0] * scalar, a[0][1] * scalar, a[0][2] * scalar],
				[a[1][0] * scalar, a[1][1] * scalar, a[1][2] * scalar],
				[a[2][0] * scalar, a[2][1] * scalar, a[2][2] * scalar],
			],
		}
	}
}

impl<T: Float> Add for Mat4<T> {
	type Output = Self;

	#[inline(always)]
	fn add(self, other: Self) -> Self {
		Self {
			m: T::mat4_add(&self.m, &other.m),
		}
	}
}

impl<T: Float> Sub for Mat4<T> {
	type Output = Self;

	#[inline(always)]
	fn sub(self, other: Self) -> Self {
		Self {
			m: T::mat4_sub(&self.m, &other.m),
		}
	}
}

impl<T: Float> Mul<T> for Mat4<T> {
	type Output = Self;

	#[inline(always)]
	fn mul(self, scalar: T) -> Self {
		Self {
			m: T::mat4_mul_scalar(&self.m, scalar),
		}
	}
}

macro_rules! matrix_ops {
	($matrix:ident) => {
		impl<T: Float> Div<T> for $matrix<T> {
			type Output = Self;

			#[inline(always)]
			fn div(self, scalar: T) -> Self {
				self * (T::ONE / scalar)
			}
		}

		impl<T: Float> Neg for $matrix<T> {
			type Output = Self;

			#[inline(always)]
			fn neg(self) -> Self {
				self * -T::ONE
			}
		}

		impl<T: Float> AddAssign for $matrix<T> {
			#[inline(always)]
			fn add_assign(&mut self, other: Self) {
				*self = *self + other;
			}
		}

		impl<T: Float> SubAssign for $matrix<T> {
			#[inline(always)]
			fn sub_assign(&mut self, other: Self) {
				*self = *self - other;
			}
		}

		impl<T: Float> MulAssign<T> for $matrix<T> {
			#[inline(always)]
			fn mul_assign(&mut self, scalar: T) {
				*self = *self * scalar;
			}
		}

		impl<T: Float> MulAssign for $matrix<T> {
			#[inline(always)]
			fn mul_assign(&mut self, other: Self) {
				*self = *self * other;
			}
		}

		impl<T: Float> DivAssign<T> for $matrix<T> {
			#[inline(always)]
			fn div_assign(&mut self, scalar: T) {
				*self = *self / scalar;
			}
		}
	};
}

matrix_ops!(Mat3);
matrix_ops!(Mat4);

impl<T: Float> Mul<Mat3<T>> for Vec3<T> {
	type Output = Self;

	#[inline]
	fn mul(self, matrix: Mat3<T>) -> Self {
		Self {
			x: self.x * matrix.m[0][0] + self.y * matrix.m[1][0] + self.z * matrix.m[2][0],
			y: self.x * matrix.m[0][1] + self.y * matrix.m[1][1] + self.z * matrix.m[2][1],
			z: self.x * matrix.m[0][2] + self.y * matrix.m[1][2] + self.z * matrix.m[2][2],
		}
	}
}

impl<T: Float> Mul<Mat4<T>> for Vec4<T> {
	type Output = Self;

	#[inline]
	fn mul(self, matrix: Mat4<T>) -> Self {
		Self {
			x: self.x * matrix.m[0][0]
				+ self.y * matrix.m[1][0]
				+ self.z * matrix.m[2][0]
				+ self.w * matrix.m[3][0],
			y: self.x * matrix.m[0][1]
				+ self.y * matrix.m[1][1]
				+ self.z * matrix.m[2][1]
				+ self.w * matrix.m[3][1],
			z: self.x * matrix.m[0][2]
				+ self.y * matrix.m[1][2]
				+ self.z * matrix.m[2][2]
				+ self.w * matrix.m[3][2],
			w: self.x * matrix.m[0][3]
				+ self.y * matrix.m[1][3]
				+ self.z * matrix.m[2][3]
				+ self.w * matrix.m[3][3],
		}
	}
}

macro_rules! scalar_left_matrix {
	($scalar:ty, $matrix:ident) => {
		impl Mul<$matrix<$scalar>> for $scalar {
			type Output = $matrix<$scalar>;

			#[inline]
			fn mul(self, matrix: $matrix<$scalar>) -> Self::Output {
				matrix * self
			}
		}
	};
}

scalar_left_matrix!(f32, Mat3);
scalar_left_matrix!(f32, Mat4);
scalar_left_matrix!(f64, Mat3);
scalar_left_matrix!(f64, Mat4);

impl<T: Float> Vec3<T> {
	/// Returns the outer product `m[i][j] = self[i] * other[j]`.
	#[inline]
	pub fn outer_product(&self, other: Self) -> Mat3<T> {
		Mat3 {
			m: [
				[self.x * other.x, self.x * other.y, self.x * other.z],
				[self.y * other.x, self.y * other.y, self.y * other.z],
				[self.z * other.x, self.z * other.y, self.z * other.z],
			],
		}
	}
}

impl<T: Float> Vec4<T> {
	/// Returns the outer product `m[i][j] = self[i] * other[j]`.
	#[inline]
	pub fn outer_product(&self, other: Self) -> Mat4<T> {
		Mat4 {
			m: [
				[
					self.x * other.x,
					self.x * other.y,
					self.x * other.z,
					self.x * other.w,
				],
				[
					self.y * other.x,
					self.y * other.y,
					self.y * other.z,
					self.y * other.w,
				],
				[
					self.z * other.x,
					self.z * other.y,
					self.z * other.z,
					self.z * other.w,
				],
				[
					self.w * other.x,
					self.w * other.y,
					self.w * other.z,
					self.w * other.w,
				],
			],
		}
	}
}

// Unrolled matrix products. Each element keeps the left-associative
// `0 + a[r][0]*b[0][c] + a[r][1]*b[1][c] + ...` order pinned by the
// accumulation contract test; the explicit array expressions let LLVM keep
// operands in registers instead of streaming through a partial accumulator.

impl<T: Float> Mul for Mat3<T> {
	type Output = Self;

	#[inline]
	fn mul(self, other: Self) -> Self {
		let b = other.m;
		let mut result = Self::default();
		for (row, a) in self.m.iter().enumerate() {
			result.m[row] = [
				T::ZERO + a[0] * b[0][0] + a[1] * b[1][0] + a[2] * b[2][0],
				T::ZERO + a[0] * b[0][1] + a[1] * b[1][1] + a[2] * b[2][1],
				T::ZERO + a[0] * b[0][2] + a[1] * b[1][2] + a[2] * b[2][2],
			];
		}
		result
	}
}

impl<T: Float> Mul for Mat4<T> {
	type Output = Self;

	#[inline]
	fn mul(self, other: Self) -> Self {
		Self {
			m: T::mat4_mul(&self.m, &other.m),
		}
	}
}
