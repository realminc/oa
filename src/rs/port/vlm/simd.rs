//! Private SIMD and scalar specialization kernels for `f32` and `f64`.
//!
//! All SIMD paths preserve the exact VLM arithmetic contracts, including
//! exact IEEE-754 finiteness checks and fail-closed inversion guards.

use super::scalar::Float;

pub trait FloatKernel: Copy {
	const INFINITY: Self;
	const NEG_INFINITY: Self;
	const NAN: Self;
	const MIN_POSITIVE: Self;
	const MAX_FINITE: Self;
	const SAFE_NORM_MAX: Self;
	const SAFE_DET_MIN: Self;
	const DEG_TO_RAD: Self;
	const HALF_DEG_TO_RAD: Self;
	const RAD_TO_DEG: Self;
	const UNIT_TOLERANCE: Self;
	const RESIDUAL_FACTOR: Self;

	fn sin_cos_pair(self) -> (Self, Self);
	fn fast_max(self, other: Self) -> Self;
	fn fast_min(self, other: Self) -> Self;
	fn clamp_unit(self) -> Self;

	fn quat_mul(a: [Self; 4], b: [Self; 4]) -> [Self; 4];

	fn mat3_is_finite(m: &[[Self; 3]; 3]) -> bool;

	fn mat4_is_finite(m: &[[Self; 4]; 4]) -> bool;
	fn mat4_add(a: &[[Self; 4]; 4], b: &[[Self; 4]; 4]) -> [[Self; 4]; 4];
	fn mat4_sub(a: &[[Self; 4]; 4], b: &[[Self; 4]; 4]) -> [[Self; 4]; 4];
	fn mat4_mul_scalar(a: &[[Self; 4]; 4], s: Self) -> [[Self; 4]; 4];
	fn mat4_transpose(m: &[[Self; 4]; 4]) -> [[Self; 4]; 4];
	fn mat4_mul(a: &[[Self; 4]; 4], b: &[[Self; 4]; 4]) -> [[Self; 4]; 4];
	fn mat4_determinant(m: &[[Self; 4]; 4]) -> Self;
	fn mat4_cofactor_inverse(m: &[[Self; 4]; 4]) -> Option<[[Self; 4]; 4]>;
}

#[inline(always)]
fn mat4_cofactor_inverse_generic<T: Float + FloatKernel>(m: &[[T; 4]; 4]) -> Option<[[T; 4]; 4]> {
	// Block 2x2 sub-determinants (Laplace expansion, 12 multiplies for all 12 2x2 minors).
	let s0 = m[0][0] * m[1][1] - m[1][0] * m[0][1];
	let s1 = m[0][0] * m[1][2] - m[1][0] * m[0][2];
	let s2 = m[0][0] * m[1][3] - m[1][0] * m[0][3];
	let s3 = m[0][1] * m[1][2] - m[1][1] * m[0][2];
	let s4 = m[0][1] * m[1][3] - m[1][1] * m[0][3];
	let s5 = m[0][2] * m[1][3] - m[1][2] * m[0][3];

	let c5 = m[2][2] * m[3][3] - m[3][2] * m[2][3];
	let c4 = m[2][1] * m[3][3] - m[3][1] * m[2][3];
	let c3 = m[2][1] * m[3][2] - m[3][1] * m[2][2];
	let c2 = m[2][0] * m[3][3] - m[3][0] * m[2][3];
	let c1 = m[2][0] * m[3][2] - m[3][0] * m[2][2];
	let c0 = m[2][0] * m[3][1] - m[3][0] * m[2][1];

	let det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
	let abs_det = det.abs();
	if !(abs_det >= T::MIN_POSITIVE && abs_det < T::INFINITY) {
		return None;
	}
	let inv_det = T::ONE / det;
	if !inv_det.is_finite() {
		return None;
	}

	let inv = [
		[
			(m[1][1] * c5 - m[1][2] * c4 + m[1][3] * c3) * inv_det,
			(-m[0][1] * c5 + m[0][2] * c4 - m[0][3] * c3) * inv_det,
			(m[3][1] * s5 - m[3][2] * s4 + m[3][3] * s3) * inv_det,
			(-m[2][1] * s5 + m[2][2] * s4 - m[2][3] * s3) * inv_det,
		],
		[
			(-m[1][0] * c5 + m[1][2] * c2 - m[1][3] * c1) * inv_det,
			(m[0][0] * c5 - m[0][2] * c2 + m[0][3] * c1) * inv_det,
			(-m[3][0] * s5 + m[3][2] * s2 - m[3][3] * s1) * inv_det,
			(m[2][0] * s5 - m[2][2] * s2 + m[2][3] * s1) * inv_det,
		],
		[
			(m[1][0] * c4 - m[1][1] * c2 + m[1][3] * c0) * inv_det,
			(-m[0][0] * c4 + m[0][1] * c2 - m[0][3] * c0) * inv_det,
			(m[3][0] * s4 - m[3][1] * s2 + m[3][3] * s0) * inv_det,
			(-m[2][0] * s4 + m[2][1] * s2 - m[2][3] * s0) * inv_det,
		],
		[
			(-m[1][0] * c3 + m[1][1] * c1 - m[1][2] * c0) * inv_det,
			(m[0][0] * c3 - m[0][1] * c1 + m[0][2] * c0) * inv_det,
			(-m[3][0] * s3 + m[3][1] * s1 - m[3][2] * s0) * inv_det,
			(m[2][0] * s3 - m[2][1] * s1 + m[2][2] * s0) * inv_det,
		],
	];
	T::mat4_is_finite(&inv).then_some(inv)
}

impl FloatKernel for f32 {
	const INFINITY: Self = f32::INFINITY;
	const NEG_INFINITY: Self = f32::NEG_INFINITY;
	const NAN: Self = f32::NAN;
	const MIN_POSITIVE: Self = f32::MIN_POSITIVE;
	const MAX_FINITE: Self = f32::MAX;
	const SAFE_NORM_MAX: Self = 1.0e10;
	const SAFE_DET_MIN: Self = 1.0e-15;
	const DEG_TO_RAD: Self = std::f32::consts::PI / 180.0;
	const HALF_DEG_TO_RAD: Self = std::f32::consts::PI / 360.0;
	const RAD_TO_DEG: Self = 180.0 / std::f32::consts::PI;
	const UNIT_TOLERANCE: Self = f32::EPSILON * 8.0;
	const RESIDUAL_FACTOR: Self = 256.0;

	#[inline(always)]
	fn sin_cos_pair(self) -> (Self, Self) {
		self.sin_cos()
	}

	#[inline(always)]
	fn fast_max(self, other: Self) -> Self {
		if self > other { self } else { other }
	}

	#[inline(always)]
	fn fast_min(self, other: Self) -> Self {
		if self < other { self } else { other }
	}

	#[inline(always)]
	fn clamp_unit(self) -> Self {
		let lo = if self < -1.0 { -1.0 } else { self };
		if lo > 1.0 { 1.0 } else { lo }
	}

	#[inline(always)]
	fn quat_mul(a: [Self; 4], b: [Self; 4]) -> [Self; 4] {
		#[cfg(target_arch = "x86_64")]
		{
			use std::arch::x86_64::*;
			// SAFETY: x86_64 always guarantees SSE2; `a` and `b` are valid `[f32; 4]`.
			unsafe {
				let va = _mm_loadu_ps(a.as_ptr());
				let vb = _mm_loadu_ps(b.as_ptr());

				let aw = _mm_shuffle_ps::<0xFF>(va, va);
				let ax = _mm_shuffle_ps::<0x00>(va, va);
				let ay = _mm_shuffle_ps::<0x55>(va, va);
				let az = _mm_shuffle_ps::<0xAA>(va, va);

				// b_wzyx = [bw, bz, by, bx]
				let b_wzyx = _mm_shuffle_ps::<0x1B>(vb, vb);
				// b_zwxy = [bz, bw, bx, by]
				let b_zwxy = _mm_shuffle_ps::<0x4E>(vb, vb);
				// b_yxwz = [by, bx, bw, bz]
				let b_yxwz = _mm_shuffle_ps::<0xB1>(vb, vb);

				let sign_x = _mm_set_ps(-0.0, 0.0, -0.0, 0.0);
				let sign_y = _mm_set_ps(-0.0, -0.0, 0.0, 0.0);
				let sign_z = _mm_set_ps(-0.0, 0.0, 0.0, -0.0);

				let sx = _mm_xor_ps(ax, sign_x);
				let sy = _mm_xor_ps(ay, sign_y);
				let sz = _mm_xor_ps(az, sign_z);

				#[cfg(target_feature = "fma")]
				let res = {
					let t0 = _mm_mul_ps(aw, vb);
					let t1 = _mm_fmadd_ps(sx, b_wzyx, t0);
					let t2 = _mm_fmadd_ps(sy, b_zwxy, t1);
					_mm_fmadd_ps(sz, b_yxwz, t2)
				};
				#[cfg(not(target_feature = "fma"))]
				let res = {
					let t0 = _mm_mul_ps(aw, vb);
					let t1 = _mm_mul_ps(sx, b_wzyx);
					let t2 = _mm_mul_ps(sy, b_zwxy);
					let t3 = _mm_mul_ps(sz, b_yxwz);
					_mm_add_ps(_mm_add_ps(t0, t1), _mm_add_ps(t2, t3))
				};

				let mut out = [0.0f32; 4];
				_mm_storeu_ps(out.as_mut_ptr(), res);
				out
			}
		}
		#[cfg(not(target_arch = "x86_64"))]
		{
			[
				a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
				a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
				a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
				a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
			]
		}
	}

	#[inline(always)]
	fn mat3_is_finite(m: &[[Self; 3]; 3]) -> bool {
		#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
		{
			use std::arch::x86_64::*;
			// SAFETY: AVX is enabled; `m` has 9 contiguous f32s, so reading 8 from offset 0
			// and checking element [2][2] is strictly within bounds.
			unsafe {
				let ptr = m.as_ptr().cast::<f32>();
				let v = _mm256_loadu_ps(ptr);
				let d = _mm256_sub_ps(v, v);
				let ord = _mm256_cmp_ps::<_CMP_ORD_Q>(d, d);
				(_mm256_movemask_ps(ord) == 0xFF) & m[2][2].is_finite()
			}
		}
		#[cfg(not(all(target_arch = "x86_64", target_feature = "avx")))]
		{
			m[0][0].is_finite()
				& m[0][1].is_finite()
				& m[0][2].is_finite()
				& m[1][0].is_finite()
				& m[1][1].is_finite()
				& m[1][2].is_finite()
				& m[2][0].is_finite()
				& m[2][1].is_finite()
				& m[2][2].is_finite()
		}
	}

	#[inline(always)]
	fn mat4_is_finite(m: &[[Self; 4]; 4]) -> bool {
		#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
		{
			use std::arch::x86_64::*;
			// SAFETY: AVX is enabled; `m` has 16 contiguous f32s.
			// For any IEEE-754 float x, x - x is +0.0 iff x is finite, else NaN.
			unsafe {
				let ptr = m.as_ptr().cast::<f32>();
				let v0 = _mm256_loadu_ps(ptr);
				let v1 = _mm256_loadu_ps(ptr.add(8));
				let sum = _mm256_add_ps(_mm256_sub_ps(v0, v0), _mm256_sub_ps(v1, v1));
				let ord = _mm256_cmp_ps::<_CMP_ORD_Q>(sum, sum);
				_mm256_movemask_ps(ord) == 0xFF
			}
		}
		#[cfg(all(target_arch = "x86_64", not(target_feature = "avx")))]
		{
			use std::arch::x86_64::*;
			// SAFETY: x86_64 guarantees SSE2; `m` has 16 contiguous f32s.
			unsafe {
				let ptr = m.as_ptr().cast::<f32>();
				let r0 = _mm_loadu_ps(ptr);
				let r1 = _mm_loadu_ps(ptr.add(4));
				let r2 = _mm_loadu_ps(ptr.add(8));
				let r3 = _mm_loadu_ps(ptr.add(12));
				let s01 = _mm_add_ps(_mm_sub_ps(r0, r0), _mm_sub_ps(r1, r1));
				let s23 = _mm_add_ps(_mm_sub_ps(r2, r2), _mm_sub_ps(r3, r3));
				let sum = _mm_add_ps(s01, s23);
				_mm_movemask_ps(_mm_cmpord_ps(sum, sum)) == 0xF
			}
		}
		#[cfg(not(target_arch = "x86_64"))]
		{
			m[0][0].is_finite()
				& m[0][1].is_finite()
				& m[0][2].is_finite()
				& m[0][3].is_finite()
				& m[1][0].is_finite()
				& m[1][1].is_finite()
				& m[1][2].is_finite()
				& m[1][3].is_finite()
				& m[2][0].is_finite()
				& m[2][1].is_finite()
				& m[2][2].is_finite()
				& m[2][3].is_finite()
				& m[3][0].is_finite()
				& m[3][1].is_finite()
				& m[3][2].is_finite()
				& m[3][3].is_finite()
		}
	}

	#[inline(always)]
	fn mat4_add(a: &[[Self; 4]; 4], b: &[[Self; 4]; 4]) -> [[Self; 4]; 4] {
		#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
		{
			use std::arch::x86_64::*;
			// SAFETY: AVX is enabled; matrices have 16 contiguous f32s.
			unsafe {
				let ap = a.as_ptr().cast::<f32>();
				let bp = b.as_ptr().cast::<f32>();
				let mut out = [[0.0f32; 4]; 4];
				let op = out.as_mut_ptr().cast::<f32>();
				_mm256_storeu_ps(op, _mm256_add_ps(_mm256_loadu_ps(ap), _mm256_loadu_ps(bp)));
				_mm256_storeu_ps(
					op.add(8),
					_mm256_add_ps(_mm256_loadu_ps(ap.add(8)), _mm256_loadu_ps(bp.add(8))),
				);
				out
			}
		}
		#[cfg(not(all(target_arch = "x86_64", target_feature = "avx")))]
		{
			[
				[
					a[0][0] + b[0][0],
					a[0][1] + b[0][1],
					a[0][2] + b[0][2],
					a[0][3] + b[0][3],
				],
				[
					a[1][0] + b[1][0],
					a[1][1] + b[1][1],
					a[1][2] + b[1][2],
					a[1][3] + b[1][3],
				],
				[
					a[2][0] + b[2][0],
					a[2][1] + b[2][1],
					a[2][2] + b[2][2],
					a[2][3] + b[2][3],
				],
				[
					a[3][0] + b[3][0],
					a[3][1] + b[3][1],
					a[3][2] + b[3][2],
					a[3][3] + b[3][3],
				],
			]
		}
	}

	#[inline(always)]
	fn mat4_sub(a: &[[Self; 4]; 4], b: &[[Self; 4]; 4]) -> [[Self; 4]; 4] {
		#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
		{
			use std::arch::x86_64::*;
			// SAFETY: AVX is enabled; matrices have 16 contiguous f32s.
			unsafe {
				let ap = a.as_ptr().cast::<f32>();
				let bp = b.as_ptr().cast::<f32>();
				let mut out = [[0.0f32; 4]; 4];
				let op = out.as_mut_ptr().cast::<f32>();
				_mm256_storeu_ps(op, _mm256_sub_ps(_mm256_loadu_ps(ap), _mm256_loadu_ps(bp)));
				_mm256_storeu_ps(
					op.add(8),
					_mm256_sub_ps(_mm256_loadu_ps(ap.add(8)), _mm256_loadu_ps(bp.add(8))),
				);
				out
			}
		}
		#[cfg(not(all(target_arch = "x86_64", target_feature = "avx")))]
		{
			[
				[
					a[0][0] - b[0][0],
					a[0][1] - b[0][1],
					a[0][2] - b[0][2],
					a[0][3] - b[0][3],
				],
				[
					a[1][0] - b[1][0],
					a[1][1] - b[1][1],
					a[1][2] - b[1][2],
					a[1][3] - b[1][3],
				],
				[
					a[2][0] - b[2][0],
					a[2][1] - b[2][1],
					a[2][2] - b[2][2],
					a[2][3] - b[2][3],
				],
				[
					a[3][0] - b[3][0],
					a[3][1] - b[3][1],
					a[3][2] - b[3][2],
					a[3][3] - b[3][3],
				],
			]
		}
	}

	#[inline(always)]
	fn mat4_mul_scalar(a: &[[Self; 4]; 4], s: Self) -> [[Self; 4]; 4] {
		#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
		{
			use std::arch::x86_64::*;
			// SAFETY: AVX is enabled; matrices have 16 contiguous f32s.
			unsafe {
				let ap = a.as_ptr().cast::<f32>();
				let vs = _mm256_set1_ps(s);
				let mut out = [[0.0f32; 4]; 4];
				let op = out.as_mut_ptr().cast::<f32>();
				_mm256_storeu_ps(op, _mm256_mul_ps(_mm256_loadu_ps(ap), vs));
				_mm256_storeu_ps(op.add(8), _mm256_mul_ps(_mm256_loadu_ps(ap.add(8)), vs));
				out
			}
		}
		#[cfg(not(all(target_arch = "x86_64", target_feature = "avx")))]
		{
			[
				[a[0][0] * s, a[0][1] * s, a[0][2] * s, a[0][3] * s],
				[a[1][0] * s, a[1][1] * s, a[1][2] * s, a[1][3] * s],
				[a[2][0] * s, a[2][1] * s, a[2][2] * s, a[2][3] * s],
				[a[3][0] * s, a[3][1] * s, a[3][2] * s, a[3][3] * s],
			]
		}
	}

	#[inline(always)]
	fn mat4_transpose(m: &[[Self; 4]; 4]) -> [[Self; 4]; 4] {
		#[cfg(target_arch = "x86_64")]
		{
			use std::arch::x86_64::*;
			// SAFETY: x86_64 guarantees SSE2; `m` has 16 contiguous f32s.
			unsafe {
				let p = m.as_ptr().cast::<f32>();
				let r0 = _mm_loadu_ps(p);
				let r1 = _mm_loadu_ps(p.add(4));
				let r2 = _mm_loadu_ps(p.add(8));
				let r3 = _mm_loadu_ps(p.add(12));
				let t0 = _mm_unpacklo_ps(r0, r1);
				let t2 = _mm_unpackhi_ps(r0, r1);
				let t1 = _mm_unpacklo_ps(r2, r3);
				let t3 = _mm_unpackhi_ps(r2, r3);
				let mut out = [[0.0f32; 4]; 4];
				let op = out.as_mut_ptr().cast::<f32>();
				_mm_storeu_ps(op, _mm_movelh_ps(t0, t1));
				_mm_storeu_ps(op.add(4), _mm_movehl_ps(t1, t0));
				_mm_storeu_ps(op.add(8), _mm_movelh_ps(t2, t3));
				_mm_storeu_ps(op.add(12), _mm_movehl_ps(t3, t2));
				out
			}
		}
		#[cfg(not(target_arch = "x86_64"))]
		{
			[
				[m[0][0], m[1][0], m[2][0], m[3][0]],
				[m[0][1], m[1][1], m[2][1], m[3][1]],
				[m[0][2], m[1][2], m[2][2], m[3][2]],
				[m[0][3], m[1][3], m[2][3], m[3][3]],
			]
		}
	}

	#[inline(always)]
	fn mat4_mul(a: &[[Self; 4]; 4], b: &[[Self; 4]; 4]) -> [[Self; 4]; 4] {
		#[cfg(target_arch = "x86_64")]
		{
			use std::arch::x86_64::*;
			// SAFETY: x86_64 guarantees SSE2; matrices have 16 contiguous f32s.
			// Uses strictly non-FMA `_mm_mul_ps` + `_mm_add_ps` seeded with `+0.0`
			// so the left-associative accumulation contract is bit-exact and never
			// depends on fragile SLP auto-vectorization.
			unsafe {
				let bp = b.as_ptr().cast::<f32>();
				let b0 = _mm_loadu_ps(bp);
				let b1 = _mm_loadu_ps(bp.add(4));
				let b2 = _mm_loadu_ps(bp.add(8));
				let b3 = _mm_loadu_ps(bp.add(12));
				let zero = _mm_setzero_ps();
				let mut out = [[0.0f32; 4]; 4];
				let op = out.as_mut_ptr().cast::<f32>();
				for (r, row) in a.iter().enumerate() {
					let t = _mm_add_ps(zero, _mm_mul_ps(_mm_set1_ps(row[0]), b0));
					let t = _mm_add_ps(t, _mm_mul_ps(_mm_set1_ps(row[1]), b1));
					let t = _mm_add_ps(t, _mm_mul_ps(_mm_set1_ps(row[2]), b2));
					let t = _mm_add_ps(t, _mm_mul_ps(_mm_set1_ps(row[3]), b3));
					_mm_storeu_ps(op.add(r * 4), t);
				}
				out
			}
		}
		#[cfg(not(target_arch = "x86_64"))]
		{
			let mut result = [[0.0f32; 4]; 4];
			for (row, ar) in a.iter().enumerate() {
				result[row] = [
					0.0 + ar[0] * b[0][0] + ar[1] * b[1][0] + ar[2] * b[2][0] + ar[3] * b[3][0],
					0.0 + ar[0] * b[0][1] + ar[1] * b[1][1] + ar[2] * b[2][1] + ar[3] * b[3][1],
					0.0 + ar[0] * b[0][2] + ar[1] * b[1][2] + ar[2] * b[2][2] + ar[3] * b[3][2],
					0.0 + ar[0] * b[0][3] + ar[1] * b[1][3] + ar[2] * b[2][3] + ar[3] * b[3][3],
				];
			}
			result
		}
	}

	#[inline(always)]
	fn mat4_determinant(m: &[[Self; 4]; 4]) -> Self {
		let sub_factor_0 = m[2][2] * m[3][3] - m[3][2] * m[2][3];
		let sub_factor_1 = m[2][1] * m[3][3] - m[3][1] * m[2][3];
		let sub_factor_2 = m[2][1] * m[3][2] - m[3][1] * m[2][2];
		let sub_factor_3 = m[2][0] * m[3][3] - m[3][0] * m[2][3];
		let sub_factor_4 = m[2][0] * m[3][2] - m[3][0] * m[2][2];
		let sub_factor_5 = m[2][0] * m[3][1] - m[3][0] * m[2][1];
		let c0 = m[1][1] * sub_factor_0 - m[1][2] * sub_factor_1 + m[1][3] * sub_factor_2;
		let c1 = -(m[1][0] * sub_factor_0 - m[1][2] * sub_factor_3 + m[1][3] * sub_factor_4);
		let c2 = m[1][0] * sub_factor_1 - m[1][1] * sub_factor_3 + m[1][3] * sub_factor_5;
		let c3 = -(m[1][0] * sub_factor_2 - m[1][1] * sub_factor_4 + m[1][2] * sub_factor_5);
		m[0][0] * c0 + m[0][1] * c1 + m[0][2] * c2 + m[0][3] * c3
	}

	#[inline(always)]
	fn mat4_cofactor_inverse(m: &[[Self; 4]; 4]) -> Option<[[Self; 4]; 4]> {
		mat4_cofactor_inverse_generic(m)
	}
}

impl FloatKernel for f64 {
	const INFINITY: Self = f64::INFINITY;
	const NEG_INFINITY: Self = f64::NEG_INFINITY;
	const NAN: Self = f64::NAN;
	const MIN_POSITIVE: Self = f64::MIN_POSITIVE;
	const MAX_FINITE: Self = f64::MAX;
	const SAFE_NORM_MAX: Self = 1.0e75;
	const SAFE_DET_MIN: Self = 1.0e-100;
	const DEG_TO_RAD: Self = std::f64::consts::PI / 180.0;
	const HALF_DEG_TO_RAD: Self = std::f64::consts::PI / 360.0;
	const RAD_TO_DEG: Self = 180.0 / std::f64::consts::PI;
	const UNIT_TOLERANCE: Self = f64::EPSILON * 8.0;
	const RESIDUAL_FACTOR: Self = 65536.0;

	#[inline(always)]
	fn sin_cos_pair(self) -> (Self, Self) {
		self.sin_cos()
	}

	#[inline(always)]
	fn fast_max(self, other: Self) -> Self {
		if self > other { self } else { other }
	}

	#[inline(always)]
	fn fast_min(self, other: Self) -> Self {
		if self < other { self } else { other }
	}

	#[inline(always)]
	fn clamp_unit(self) -> Self {
		let lo = if self < -1.0 { -1.0 } else { self };
		if lo > 1.0 { 1.0 } else { lo }
	}

	#[inline(always)]
	fn quat_mul(a: [Self; 4], b: [Self; 4]) -> [Self; 4] {
		#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
		{
			use std::arch::x86_64::*;
			// SAFETY: AVX2 is enabled; `a` and `b` are valid `[f64; 4]`.
			unsafe {
				let va = _mm256_loadu_pd(a.as_ptr());
				let vb = _mm256_loadu_pd(b.as_ptr());

				let aw = _mm256_permute4x64_pd::<0xFF>(va);
				let ax = _mm256_permute4x64_pd::<0x00>(va);
				let ay = _mm256_permute4x64_pd::<0x55>(va);
				let az = _mm256_permute4x64_pd::<0xAA>(va);

				let b_wzyx = _mm256_permute4x64_pd::<0x1B>(vb);
				let b_zwxy = _mm256_permute4x64_pd::<0x4E>(vb);
				let b_yxwz = _mm256_permute4x64_pd::<0xB1>(vb);

				let sign_x = _mm256_set_pd(-0.0, 0.0, -0.0, 0.0);
				let sign_y = _mm256_set_pd(-0.0, -0.0, 0.0, 0.0);
				let sign_z = _mm256_set_pd(-0.0, 0.0, 0.0, -0.0);

				let sx = _mm256_xor_pd(ax, sign_x);
				let sy = _mm256_xor_pd(ay, sign_y);
				let sz = _mm256_xor_pd(az, sign_z);

				#[cfg(target_feature = "fma")]
				let res = {
					let t0 = _mm256_mul_pd(aw, vb);
					let t1 = _mm256_fmadd_pd(sx, b_wzyx, t0);
					let t2 = _mm256_fmadd_pd(sy, b_zwxy, t1);
					_mm256_fmadd_pd(sz, b_yxwz, t2)
				};
				#[cfg(not(target_feature = "fma"))]
				let res = {
					let t0 = _mm256_mul_pd(aw, vb);
					let t1 = _mm256_mul_pd(sx, b_wzyx);
					let t2 = _mm256_mul_pd(sy, b_zwxy);
					let t3 = _mm256_mul_pd(sz, b_yxwz);
					_mm256_add_pd(_mm256_add_pd(t0, t1), _mm256_add_pd(t2, t3))
				};

				let mut out = [0.0f64; 4];
				_mm256_storeu_pd(out.as_mut_ptr(), res);
				out
			}
		}
		#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
		{
			[
				a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
				a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
				a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
				a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
			]
		}
	}

	#[inline(always)]
	fn mat3_is_finite(m: &[[Self; 3]; 3]) -> bool {
		#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
		{
			use std::arch::x86_64::*;
			// SAFETY: AVX is enabled; `m` has 9 contiguous f64s, so reading 8 from offset 0
			// and checking [2][2] is strictly within bounds.
			unsafe {
				let ptr = m.as_ptr().cast::<f64>();
				let v0 = _mm256_loadu_pd(ptr);
				let v1 = _mm256_loadu_pd(ptr.add(4));
				let sum = _mm256_add_pd(_mm256_sub_pd(v0, v0), _mm256_sub_pd(v1, v1));
				let ord = _mm256_cmp_pd::<_CMP_ORD_Q>(sum, sum);
				(_mm256_movemask_pd(ord) == 0xF) & m[2][2].is_finite()
			}
		}
		#[cfg(not(all(target_arch = "x86_64", target_feature = "avx")))]
		{
			m[0][0].is_finite()
				& m[0][1].is_finite()
				& m[0][2].is_finite()
				& m[1][0].is_finite()
				& m[1][1].is_finite()
				& m[1][2].is_finite()
				& m[2][0].is_finite()
				& m[2][1].is_finite()
				& m[2][2].is_finite()
		}
	}

	#[inline(always)]
	fn mat4_is_finite(m: &[[Self; 4]; 4]) -> bool {
		#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
		{
			use std::arch::x86_64::*;
			// SAFETY: AVX is enabled; `m` has 16 contiguous f64s.
			unsafe {
				let ptr = m.as_ptr().cast::<f64>();
				let r0 = _mm256_loadu_pd(ptr);
				let r1 = _mm256_loadu_pd(ptr.add(4));
				let r2 = _mm256_loadu_pd(ptr.add(8));
				let r3 = _mm256_loadu_pd(ptr.add(12));
				let s01 = _mm256_add_pd(_mm256_sub_pd(r0, r0), _mm256_sub_pd(r1, r1));
				let s23 = _mm256_add_pd(_mm256_sub_pd(r2, r2), _mm256_sub_pd(r3, r3));
				let sum = _mm256_add_pd(s01, s23);
				let ord = _mm256_cmp_pd::<_CMP_ORD_Q>(sum, sum);
				_mm256_movemask_pd(ord) == 0xF
			}
		}
		#[cfg(not(all(target_arch = "x86_64", target_feature = "avx")))]
		{
			m[0][0].is_finite()
				& m[0][1].is_finite()
				& m[0][2].is_finite()
				& m[0][3].is_finite()
				& m[1][0].is_finite()
				& m[1][1].is_finite()
				& m[1][2].is_finite()
				& m[1][3].is_finite()
				& m[2][0].is_finite()
				& m[2][1].is_finite()
				& m[2][2].is_finite()
				& m[2][3].is_finite()
				& m[3][0].is_finite()
				& m[3][1].is_finite()
				& m[3][2].is_finite()
				& m[3][3].is_finite()
		}
	}

	#[inline(always)]
	fn mat4_add(a: &[[Self; 4]; 4], b: &[[Self; 4]; 4]) -> [[Self; 4]; 4] {
		#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
		{
			use std::arch::x86_64::*;
			// SAFETY: AVX is enabled; matrices have 16 contiguous f64s.
			unsafe {
				let ap = a.as_ptr().cast::<f64>();
				let bp = b.as_ptr().cast::<f64>();
				let mut out = [[0.0f64; 4]; 4];
				let op = out.as_mut_ptr().cast::<f64>();
				for i in 0..4 {
					let off = i * 4;
					_mm256_storeu_pd(
						op.add(off),
						_mm256_add_pd(_mm256_loadu_pd(ap.add(off)), _mm256_loadu_pd(bp.add(off))),
					);
				}
				out
			}
		}
		#[cfg(not(all(target_arch = "x86_64", target_feature = "avx")))]
		{
			[
				[
					a[0][0] + b[0][0],
					a[0][1] + b[0][1],
					a[0][2] + b[0][2],
					a[0][3] + b[0][3],
				],
				[
					a[1][0] + b[1][0],
					a[1][1] + b[1][1],
					a[1][2] + b[1][2],
					a[1][3] + b[1][3],
				],
				[
					a[2][0] + b[2][0],
					a[2][1] + b[2][1],
					a[2][2] + b[2][2],
					a[2][3] + b[2][3],
				],
				[
					a[3][0] + b[3][0],
					a[3][1] + b[3][1],
					a[3][2] + b[3][2],
					a[3][3] + b[3][3],
				],
			]
		}
	}

	#[inline(always)]
	fn mat4_sub(a: &[[Self; 4]; 4], b: &[[Self; 4]; 4]) -> [[Self; 4]; 4] {
		#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
		{
			use std::arch::x86_64::*;
			// SAFETY: AVX is enabled; matrices have 16 contiguous f64s.
			unsafe {
				let ap = a.as_ptr().cast::<f64>();
				let bp = b.as_ptr().cast::<f64>();
				let mut out = [[0.0f64; 4]; 4];
				let op = out.as_mut_ptr().cast::<f64>();
				for i in 0..4 {
					let off = i * 4;
					_mm256_storeu_pd(
						op.add(off),
						_mm256_sub_pd(_mm256_loadu_pd(ap.add(off)), _mm256_loadu_pd(bp.add(off))),
					);
				}
				out
			}
		}
		#[cfg(not(all(target_arch = "x86_64", target_feature = "avx")))]
		{
			[
				[
					a[0][0] - b[0][0],
					a[0][1] - b[0][1],
					a[0][2] - b[0][2],
					a[0][3] - b[0][3],
				],
				[
					a[1][0] - b[1][0],
					a[1][1] - b[1][1],
					a[1][2] - b[1][2],
					a[1][3] - b[1][3],
				],
				[
					a[2][0] - b[2][0],
					a[2][1] - b[2][1],
					a[2][2] - b[2][2],
					a[2][3] - b[2][3],
				],
				[
					a[3][0] - b[3][0],
					a[3][1] - b[3][1],
					a[3][2] - b[3][2],
					a[3][3] - b[3][3],
				],
			]
		}
	}

	#[inline(always)]
	fn mat4_mul_scalar(a: &[[Self; 4]; 4], s: Self) -> [[Self; 4]; 4] {
		#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
		{
			use std::arch::x86_64::*;
			// SAFETY: AVX is enabled; matrices have 16 contiguous f64s.
			unsafe {
				let ap = a.as_ptr().cast::<f64>();
				let vs = _mm256_set1_pd(s);
				let mut out = [[0.0f64; 4]; 4];
				let op = out.as_mut_ptr().cast::<f64>();
				for i in 0..4 {
					let off = i * 4;
					_mm256_storeu_pd(op.add(off), _mm256_mul_pd(_mm256_loadu_pd(ap.add(off)), vs));
				}
				out
			}
		}
		#[cfg(not(all(target_arch = "x86_64", target_feature = "avx")))]
		{
			[
				[a[0][0] * s, a[0][1] * s, a[0][2] * s, a[0][3] * s],
				[a[1][0] * s, a[1][1] * s, a[1][2] * s, a[1][3] * s],
				[a[2][0] * s, a[2][1] * s, a[2][2] * s, a[2][3] * s],
				[a[3][0] * s, a[3][1] * s, a[3][2] * s, a[3][3] * s],
			]
		}
	}

	#[inline(always)]
	fn mat4_transpose(m: &[[Self; 4]; 4]) -> [[Self; 4]; 4] {
		[
			[m[0][0], m[1][0], m[2][0], m[3][0]],
			[m[0][1], m[1][1], m[2][1], m[3][1]],
			[m[0][2], m[1][2], m[2][2], m[3][2]],
			[m[0][3], m[1][3], m[2][3], m[3][3]],
		]
	}

	#[inline(always)]
	fn mat4_mul(a: &[[Self; 4]; 4], b: &[[Self; 4]; 4]) -> [[Self; 4]; 4] {
		let mut result = [[0.0f64; 4]; 4];
		for (row, ar) in a.iter().enumerate() {
			result[row] = [
				0.0 + ar[0] * b[0][0] + ar[1] * b[1][0] + ar[2] * b[2][0] + ar[3] * b[3][0],
				0.0 + ar[0] * b[0][1] + ar[1] * b[1][1] + ar[2] * b[2][1] + ar[3] * b[3][1],
				0.0 + ar[0] * b[0][2] + ar[1] * b[1][2] + ar[2] * b[2][2] + ar[3] * b[3][2],
				0.0 + ar[0] * b[0][3] + ar[1] * b[1][3] + ar[2] * b[2][3] + ar[3] * b[3][3],
			];
		}
		result
	}

	#[inline(always)]
	fn mat4_determinant(m: &[[Self; 4]; 4]) -> Self {
		#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
		{
			use std::arch::x86_64::*;
			// SAFETY: AVX2 is enabled; `m` has 16 contiguous f64s.
			unsafe {
				let p = m.as_ptr().cast::<f64>();
				let r0 = _mm256_loadu_pd(p);
				let r1 = _mm256_loadu_pd(p.add(4));
				let r2 = _mm256_loadu_pd(p.add(8));
				let r3 = _mm256_loadu_pd(p.add(12));

				// sf0123 = [m22*m33 - m32*m23, m21*m33 - m31*m23, m21*m32 - m31*m22, m20*m33 - m30*m23]
				let a1 = _mm256_permute4x64_pd::<0x16>(r2);
				let b1 = _mm256_permute4x64_pd::<0xEF>(r3);
				let c1 = _mm256_permute4x64_pd::<0x16>(r3);
				let d1 = _mm256_permute4x64_pd::<0xEF>(r2);
				#[cfg(target_feature = "fma")]
				let sf0123 = _mm256_fmsub_pd(a1, b1, _mm256_mul_pd(c1, d1));
				#[cfg(not(target_feature = "fma"))]
				let sf0123 = _mm256_sub_pd(_mm256_mul_pd(a1, b1), _mm256_mul_pd(c1, d1));

				let sf4 = m[2][0] * m[3][2] - m[3][0] * m[2][2];
				let sf5 = m[2][0] * m[3][1] - m[3][0] * m[2][1];
				let sf45 = _mm256_set_pd(sf5, sf5, sf4, sf4);

				let r1_a = _mm256_permute4x64_pd::<0x01>(r1);
				let s_a = _mm256_permute4x64_pd::<0x90>(sf0123);
				let r1_b = _mm256_permute4x64_pd::<0x5A>(r1);
				let s_b =
					_mm256_blend_pd::<0x08>(_mm256_permute4x64_pd::<0xFD>(sf0123), _mm256_set1_pd(sf4));
				let r1_c = _mm256_permute4x64_pd::<0xBF>(r1);
				let s_c = _mm256_blend_pd::<0x01>(sf45, _mm256_permute4x64_pd::<0xAA>(sf0123));

				#[cfg(target_feature = "fma")]
				let cof = _mm256_fmadd_pd(
					r1_c,
					s_c,
					_mm256_fmsub_pd(r1_a, s_a, _mm256_mul_pd(r1_b, s_b)),
				);
				#[cfg(not(target_feature = "fma"))]
				let cof = _mm256_add_pd(
					_mm256_sub_pd(_mm256_mul_pd(r1_a, s_a), _mm256_mul_pd(r1_b, s_b)),
					_mm256_mul_pd(r1_c, s_c),
				);
				let signs = _mm256_set_pd(-0.0, 0.0, -0.0, 0.0);
				let prod = _mm256_mul_pd(r0, _mm256_xor_pd(cof, signs));
				let hi = _mm256_extractf128_pd::<1>(prod);
				let lo = _mm256_castpd256_pd128(prod);
				let s = _mm_add_pd(lo, hi);
				let s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
				_mm_cvtsd_f64(s)
			}
		}
		#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
		{
			let sub_factor_0 = m[2][2] * m[3][3] - m[3][2] * m[2][3];
			let sub_factor_1 = m[2][1] * m[3][3] - m[3][1] * m[2][3];
			let sub_factor_2 = m[2][1] * m[3][2] - m[3][1] * m[2][2];
			let sub_factor_3 = m[2][0] * m[3][3] - m[3][0] * m[2][3];
			let sub_factor_4 = m[2][0] * m[3][2] - m[3][0] * m[2][2];
			let sub_factor_5 = m[2][0] * m[3][1] - m[3][0] * m[2][1];
			let c0 = m[1][1] * sub_factor_0 - m[1][2] * sub_factor_1 + m[1][3] * sub_factor_2;
			let c1 = -(m[1][0] * sub_factor_0 - m[1][2] * sub_factor_3 + m[1][3] * sub_factor_4);
			let c2 = m[1][0] * sub_factor_1 - m[1][1] * sub_factor_3 + m[1][3] * sub_factor_5;
			let c3 = -(m[1][0] * sub_factor_2 - m[1][1] * sub_factor_4 + m[1][2] * sub_factor_5);
			m[0][0] * c0 + m[0][1] * c1 + m[0][2] * c2 + m[0][3] * c3
		}
	}

	#[inline(always)]
	fn mat4_cofactor_inverse(m: &[[Self; 4]; 4]) -> Option<[[Self; 4]; 4]> {
		mat4_cofactor_inverse_generic(m)
	}
}
