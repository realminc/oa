use super::matrix::{Mat3, Mat4};
use super::scalar::Float;

type Square<T, const D: usize> = [[T; D]; D];

/// Reverses the column order of a row-major square matrix.
///
/// Donor: `glm::fliplr`.
#[inline]
fn fliplr<T: Float, const D: usize>(input: Square<T, D>) -> Square<T, D> {
	let mut out = [[T::ZERO; D]; D];
	for row in 0..D {
		for column in 0..D {
			out[row][column] = input[row][D - 1 - column];
		}
	}
	out
}

#[inline]
fn transpose<T: Float, const D: usize>(input: Square<T, D>) -> Square<T, D> {
	let mut out = [[T::ZERO; D]; D];
	for row in 0..D {
		for column in 0..D {
			out[row][column] = input[column][row];
		}
	}
	out
}

#[inline]
fn dot<T: Float, const D: usize>(a: &[T; D], b: &[T; D]) -> T {
	let mut sum = T::ZERO;
	for index in 0..D {
		sum = sum + a[index] * b[index];
	}
	sum
}

/// Modified Gram-Schmidt QR on the columns of `input`, returning
/// `(q, r)` with `input = q * r`, orthonormal columns in `q`, and
/// upper-triangular `r`. `None` when a column becomes degenerate.
///
/// Donor: `glm::qr_decompose` re-rooted on the row-major layout.
#[inline]
fn qr_square<T: Float, const D: usize>(
	input: Square<T, D>,
) -> Option<(Square<T, D>, Square<T, D>)> {
	let mut column = [[T::ZERO; D]; D];
	for index in 0..D {
		for row in 0..D {
			column[index][row] = input[row][index];
		}
	}

	let mut qcolumn = [[T::ZERO; D]; D];
	let mut r = [[T::ZERO; D]; D];
	for i in 0..D {
		let mut qi = column[i];
		for qj in qcolumn.iter().take(i) {
			let projection = dot(&qi, qj);
			for row in 0..D {
				qi[row] = qi[row] - projection * qj[row];
			}
		}
		let norm = dot(&qi, &qi).sqrt();
		if !norm.is_finite() || norm <= T::ZERO {
			return None;
		}
		for element in qi.iter_mut().take(D) {
			*element = *element / norm;
		}
		qcolumn[i] = qi;
		for (j, source) in column.iter().enumerate().skip(i) {
			r[i][j] = dot(source, &qi);
		}
	}

	let mut q = [[T::ZERO; D]; D];
	for row in 0..D {
		for index in 0..D {
			q[row][index] = qcolumn[index][row];
		}
	}
	Some((q, r))
}

/// RQ decomposition `input = r * q` with upper-triangular `r` and
/// orthogonal `q`, built as Gram-Schmidt on the rows from the last.
///
/// Donor: `glm::rq_decompose` re-rooted on the row-major layout.
#[inline]
fn rq_square<T: Float, const D: usize>(
	input: Square<T, D>,
) -> Option<(Square<T, D>, Square<T, D>)> {
	let tin = fliplr(transpose(input));
	let (tq, tr) = qr_square(tin)?;
	let r = fliplr(transpose(fliplr(tr)));
	let q = transpose(fliplr(tq));
	Some((r, q))
}

impl<T: Float> Mat3<T> {
	/// Returns `(q, r)` with `self = q * r`, orthonormal columns in `q`,
	/// and upper-triangular `r`, or `None` on linearly dependent columns.
	#[inline]
	pub fn try_qr_decompose(&self) -> Option<(Self, Self)> {
		let (q, r) = qr_square(self.m)?;
		Some((Self { m: q }, Self { m: r }))
	}

	/// Returns `(r, q)` with `self = r * q`, upper-triangular `r`, and
	/// orthogonal rows in `q`, or `None` on linearly dependent rows.
	#[inline]
	pub fn try_rq_decompose(&self) -> Option<(Self, Self)> {
		let (r, q) = rq_square(self.m)?;
		Some((Self { m: r }, Self { m: q }))
	}
}

impl<T: Float> Mat4<T> {
	/// Returns `(q, r)` with `self = q * r`, orthonormal columns in `q`,
	/// and upper-triangular `r`, or `None` on linearly dependent columns.
	#[inline]
	pub fn try_qr_decompose(&self) -> Option<(Self, Self)> {
		let (q, r) = qr_square(self.m)?;
		Some((Self { m: q }, Self { m: r }))
	}

	/// Returns `(r, q)` with `self = r * q`, upper-triangular `r`, and
	/// orthogonal rows in `q`, or `None` on linearly dependent rows.
	#[inline]
	pub fn try_rq_decompose(&self) -> Option<(Self, Self)> {
		let (r, q) = rq_square(self.m)?;
		Some((Self { m: r }, Self { m: q }))
	}
}
