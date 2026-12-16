use std::ops::{Add, Mul};

use super::scalar::Float;

/// Returns the Catmull-Rom spline point at `amount` between `v2` and `v3`.
///
/// `v1` and `v4` are the neighboring control points that shape the curve at
/// its ends. `amount` lies in `[0, 1]`. Works for scalars, vectors, and
/// quaternions (component-wise). Donor: GLM `gtx::spline::catmullRom`.
#[inline]
pub fn catmull_rom<T, V>(v1: V, v2: V, v3: V, v4: V, amount: T) -> V
where
	T: Float,
	V: Copy + Add<Output = V> + Mul<T, Output = V>,
{
	let squared = amount * amount;
	let cubed = squared * amount;
	let weight1 = -cubed + T::TWO * squared - amount;
	let weight2 = T::from_f64(3.0) * cubed - T::from_f64(5.0) * squared + T::TWO;
	let weight3 = T::from_f64(-3.0) * cubed + T::from_f64(4.0) * squared + amount;
	let weight4 = cubed - squared;
	(v1 * weight1 + v2 * weight2 + v3 * weight3 + v4 * weight4) * T::HALF
}

/// Returns the Hermite spline point at `amount` between `v1` and `v2`.
///
/// `t1` and `t2` are the tangents at `v1` and `v2` expressed per unit of
/// `amount`. `amount` lies in `[0, 1]`. Works for scalars, vectors, and
/// quaternions (component-wise). Donor: GLM `gtx::spline::hermite`.
#[inline]
pub fn hermite<T, V>(v1: V, t1: V, v2: V, t2: V, amount: T) -> V
where
	T: Float,
	V: Copy + Add<Output = V> + Mul<T, Output = V>,
{
	let squared = amount * amount;
	let cubed = squared * amount;
	let weight1 = T::TWO * cubed - T::from_f64(3.0) * squared + T::ONE;
	let weight2 = T::from_f64(-2.0) * cubed + T::from_f64(3.0) * squared;
	let weight_t1 = cubed - T::TWO * squared + amount;
	let weight_t2 = cubed - squared;
	v1 * weight1 + v2 * weight2 + t1 * weight_t1 + t2 * weight_t2
}

/// Returns the cubic Bézier-style point `((v1 * s + v2) * s + v3) * s + v4`.
///
/// Works for scalars, vectors, and quaternions (component-wise).
/// Donor: GLM `gtx::spline::cubic`.
#[inline]
pub fn cubic<T, V>(v1: V, v2: V, v3: V, v4: V, amount: T) -> V
where
	T: Float,
	V: Copy + Add<Output = V> + Mul<T, Output = V>,
{
	((v1 * amount + v2) * amount + v3) * amount + v4
}
