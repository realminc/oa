use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Neg, Sub};

use super::simd::FloatKernel;

mod sealed {
	pub trait Sealed: super::FloatKernel {}

	impl Sealed for f32 {}
	impl Sealed for f64 {}
}

/// A floating-point scalar admitted by VLM.
///
/// This sealed trait limits packed VLM values to `f32` and `f64` while allowing
/// their shared implementation to stay generic and dependency-free.
pub trait Float:
	sealed::Sealed
	+ Copy
	+ Debug
	+ Default
	+ PartialEq
	+ PartialOrd
	+ Add<Output = Self>
	+ Sub<Output = Self>
	+ Mul<Output = Self>
	+ Div<Output = Self>
	+ Neg<Output = Self>
{
	const ZERO: Self;
	const ONE: Self;
	const TWO: Self;
	const HALF: Self;
	const PI: Self;
	const EPSILON: Self;
	const TOLERANCE: Self;
	const INVERSE_TOLERANCE: Self;

	fn from_f64(value: f64) -> Self;
	fn abs(&self) -> Self;
	fn sqrt(&self) -> Self;
	fn sin(&self) -> Self;
	fn cos(&self) -> Self;
	fn tan(&self) -> Self;
	fn asin(&self) -> Self;
	fn acos(&self) -> Self;
	fn atan(&self) -> Self;
	fn atan2(&self, other: Self) -> Self;
	fn floor(&self) -> Self;
	fn ceil(&self) -> Self;
	fn round(&self) -> Self;
	fn trunc(&self) -> Self;
	fn signum(&self) -> Self;
	fn powf(&self, exponent: Self) -> Self;
	fn exp(&self) -> Self;
	fn ln(&self) -> Self;
	fn exp2(&self) -> Self;
	fn log2(&self) -> Self;
	fn is_finite(&self) -> bool;
	fn max(&self, other: Self) -> Self;
	fn min(&self, other: Self) -> Self;
}

macro_rules! impl_float {
	($scalar:ty, $pi:expr, $tolerance:expr) => {
		impl Float for $scalar {
			const ZERO: Self = 0.0;
			const ONE: Self = 1.0;
			const TWO: Self = 2.0;
			const HALF: Self = 0.5;
			const PI: Self = $pi;
			const EPSILON: Self = <$scalar>::EPSILON;
			const TOLERANCE: Self = $tolerance;
			const INVERSE_TOLERANCE: Self = <$scalar>::EPSILON * 32.0;

			#[inline]
			fn from_f64(value: f64) -> Self {
				value as Self
			}

			#[inline]
			fn abs(&self) -> Self {
				(*self).abs()
			}

			#[inline]
			fn sqrt(&self) -> Self {
				(*self).sqrt()
			}

			#[inline]
			fn sin(&self) -> Self {
				(*self).sin()
			}

			#[inline]
			fn cos(&self) -> Self {
				(*self).cos()
			}

			#[inline]
			fn tan(&self) -> Self {
				(*self).tan()
			}

			#[inline]
			fn asin(&self) -> Self {
				(*self).asin()
			}

			#[inline]
			fn acos(&self) -> Self {
				(*self).acos()
			}

			#[inline]
			fn atan(&self) -> Self {
				(*self).atan()
			}

			#[inline]
			fn atan2(&self, other: Self) -> Self {
				(*self).atan2(other)
			}

			#[inline]
			fn floor(&self) -> Self {
				(*self).floor()
			}

			#[inline]
			fn ceil(&self) -> Self {
				(*self).ceil()
			}

			#[inline]
			fn round(&self) -> Self {
				(*self).round()
			}

			#[inline]
			fn trunc(&self) -> Self {
				(*self).trunc()
			}

			#[inline]
			fn signum(&self) -> Self {
				(*self).signum()
			}

			#[inline]
			fn powf(&self, exponent: Self) -> Self {
				(*self).powf(exponent)
			}

			#[inline]
			fn exp(&self) -> Self {
				(*self).exp()
			}

			#[inline]
			fn ln(&self) -> Self {
				(*self).ln()
			}

			#[inline]
			fn exp2(&self) -> Self {
				(*self).exp2()
			}

			#[inline]
			fn log2(&self) -> Self {
				(*self).log2()
			}

			#[inline]
			fn is_finite(&self) -> bool {
				(*self).is_finite()
			}

			#[inline]
			fn max(&self, other: Self) -> Self {
				(*self).max(other)
			}

			#[inline]
			fn min(&self, other: Self) -> Self {
				(*self).min(other)
			}
		}
	};
}

impl_float!(f32, std::f32::consts::PI, 1.0e-5);
impl_float!(f64, std::f64::consts::PI, 1.0e-12);

#[inline(always)]
pub fn radians<T: Float>(degrees: T) -> T {
	degrees * T::DEG_TO_RAD
}

#[inline(always)]
pub fn degrees<T: Float>(radians: T) -> T {
	radians * T::RAD_TO_DEG
}

#[inline(always)]
pub(crate) fn valid_tolerance<T: Float>(tolerance: T) -> bool {
	tolerance >= T::ZERO && tolerance < T::INFINITY
}

/// Branchless IEEE-754 finiteness check for two scalars.
#[inline(always)]
#[allow(clippy::eq_op)]
pub(crate) fn all_finite2<T: Float>(a: T, b: T) -> bool {
	((a - a) + (b - b)) == T::ZERO
}

/// Branchless IEEE-754 finiteness check: `x - x` is `+0.0` iff `x` is finite
/// (including `±MAX`), and `NaN` for `±Inf` or `NaN`.
#[inline(always)]
#[allow(clippy::eq_op)]
pub(crate) fn all_finite3<T: Float>(a: T, b: T, c: T) -> bool {
	((a - a) + (b - b) + (c - c)) == T::ZERO
}

/// Branchless IEEE-754 finiteness check for four scalars.
#[inline(always)]
#[allow(clippy::eq_op)]
pub(crate) fn all_finite4<T: Float>(a: T, b: T, c: T, d: T) -> bool {
	(((a - a) + (b - b)) + ((c - c) + (d - d))) == T::ZERO
}

#[inline(always)]
pub(crate) fn approx<T: Float>(a: T, b: T, absolute: T, relative: T) -> bool {
	if !valid_tolerance(absolute) || !valid_tolerance(relative) {
		return false;
	}
	let difference = (a - b).abs();
	let scale = a.abs().max(b.abs());
	difference <= absolute || difference <= relative * scale
}
