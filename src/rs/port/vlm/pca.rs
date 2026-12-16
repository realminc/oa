use super::matrix::{Mat3, Mat4};
use super::scalar::Float;
use super::vector::{Vec3, Vec4};

const PCA_EQUALITY: f64 = 0.0000001;
const QL_MAX_ITERATIONS: usize = 30;

#[inline]
fn transfer_sign<T: Float>(value: T, sign: T) -> T {
	if sign >= T::ZERO {
		value.abs()
	} else {
		-value.abs()
	}
}

#[inline]
fn equal_epsilon<T: Float>(a: T, b: T) -> bool {
	(a - b).abs() <= T::from_f64(PCA_EQUALITY)
}

#[inline]
fn pythag<T: Float>(a: T, b: T) -> T {
	let abs_a = a.abs();
	let abs_b = b.abs();
	if abs_a > abs_b {
		let ratio = abs_b / abs_a;
		return abs_a * (T::ONE + ratio * ratio).sqrt();
	}
	if equal_epsilon(abs_b, T::ZERO) {
		return T::ZERO;
	}
	let ratio = abs_a / abs_b;
	abs_b * (T::ONE + ratio * ratio).sqrt()
}

#[inline]
fn covariance<T: Float, const D: usize>(points: &[[T; D]], center: Option<[T; D]>) -> [[T; D]; D] {
	let mut m = [[T::ZERO; D]; D];
	for point in points {
		let mut v = *point;
		if let Some(c) = center {
			for index in 0..D {
				v[index] = v[index] - c[index];
			}
		}
		for x in 0..D {
			for y in 0..D {
				m[x][y] = m[x][y] + v[x] * v[y];
			}
		}
	}
	if !points.is_empty() {
		let count = T::from_f64(points.len() as f64);
		for row in &mut m {
			for element in row.iter_mut() {
				*element = *element / count;
			}
		}
	}
	m
}

/// Householder tridiagonalization followed by the implicit-shift QL
/// iteration on a symmetric matrix. Returns `(eigenvalues, a)` where
/// the columns of `a` are the eigenvectors, or `None` when the
/// iteration does not converge.
///
/// Donor: `glm::findEigenvaluesSymReal` (Numerical Recipes tred2/tqli).
#[inline]
fn eigen_symmetric<T: Float, const D: usize>(input: [[T; D]; D]) -> Option<([T; D], [[T; D]; D])> {
	let mut a = input;
	let mut d = [T::ZERO; D];
	let mut e = [T::ZERO; D];

	for i in (2..=D).rev() {
		let l = i - 1;
		let mut h = T::ZERO;
		let mut scale = T::ZERO;
		if l > 1 {
			for k in 1..=l {
				scale = scale + a[i - 1][k - 1].abs();
			}
			if equal_epsilon(scale, T::ZERO) {
				e[i - 1] = a[i - 1][l - 1];
			} else {
				for k in 1..=l {
					a[i - 1][k - 1] = a[i - 1][k - 1] / scale;
					h = h + a[i - 1][k - 1] * a[i - 1][k - 1];
				}
				let f = a[i - 1][l - 1];
				let g = if f >= T::ZERO { -h.sqrt() } else { h.sqrt() };
				e[i - 1] = scale * g;
				h = h - f * g;
				a[i - 1][l - 1] = f - g;
				let mut f_acc = T::ZERO;
				for j in 1..=l {
					a[j - 1][i - 1] = a[i - 1][j - 1] / h;
					let mut g_inner = T::ZERO;
					for k in 1..=j {
						g_inner = g_inner + a[j - 1][k - 1] * a[i - 1][k - 1];
					}
					for k in (j + 1)..=l {
						g_inner = g_inner + a[k - 1][j - 1] * a[i - 1][k - 1];
					}
					e[j - 1] = g_inner / h;
					f_acc = f_acc + e[j - 1] * a[i - 1][j - 1];
				}
				let hh = f_acc / (h + h);
				for j in 1..=l {
					let f = a[i - 1][j - 1];
					e[j - 1] = e[j - 1] - hh * f;
					let g = e[j - 1];
					for k in 1..=j {
						a[j - 1][k - 1] = a[j - 1][k - 1] - (f * e[k - 1] + g * a[i - 1][k - 1]);
					}
				}
			}
		} else {
			e[i - 1] = a[i - 1][l - 1];
		}
		d[i - 1] = h;
	}
	d[0] = T::ZERO;
	e[0] = T::ZERO;
	for i in 1..=D {
		let l = i - 1;
		if !equal_epsilon(d[i - 1], T::ZERO) {
			for j in 1..=l {
				let mut g = T::ZERO;
				for k in 1..=l {
					g = g + a[i - 1][k - 1] * a[k - 1][j - 1];
				}
				for k in 1..=l {
					a[k - 1][j - 1] = a[k - 1][j - 1] - g * a[k - 1][i - 1];
				}
			}
		}
		d[i - 1] = a[i - 1][i - 1];
		a[i - 1][i - 1] = T::ONE;
		for j in 1..=l {
			a[j - 1][i - 1] = T::ZERO;
			a[i - 1][j - 1] = T::ZERO;
		}
	}

	for i in 2..=D {
		e[i - 2] = e[i - 1];
	}
	e[D - 1] = T::ZERO;

	for l in 1..=D {
		let mut iter = 0;
		let mut m;
		loop {
			m = l;
			while m < D {
				let dd = d[m - 1].abs() + d[m].abs();
				if equal_epsilon(e[m - 1].abs() + dd, dd) {
					break;
				}
				m += 1;
			}
			if m == l {
				break;
			}
			if iter == QL_MAX_ITERATIONS {
				return None;
			}
			iter += 1;
			let mut g = (d[l] - d[l - 1]) / (e[l - 1] + e[l - 1]);
			let mut r = pythag(g, T::ONE);
			g = d[m - 1] - d[l - 1] + e[l - 1] / (g + transfer_sign(r, g));
			let mut s = T::ONE;
			let mut c = T::ONE;
			let mut p = T::ZERO;
			let mut i = m - 1;
			while i >= l {
				let f = s * e[i - 1];
				let b = c * e[i - 1];
				e[i] = pythag(f, g);
				r = e[i];
				if equal_epsilon(r, T::ZERO) {
					d[i] = d[i] - p;
					e[m - 1] = T::ZERO;
					break;
				}
				s = f / r;
				c = g / r;
				g = d[i] - p;
				r = (d[i - 1] - g) * s + c * b + c * b;
				p = s * r;
				d[i] = g + p;
				g = c * r - b;
				for k in 1..=D {
					let f = a[k - 1][i];
					a[k - 1][i] = s * a[k - 1][i - 1] + c * f;
					a[k - 1][i - 1] = c * a[k - 1][i - 1] - s * f;
				}
				if i == l {
					break;
				}
				i -= 1;
			}
			if equal_epsilon(r, T::ZERO) && i >= l {
				continue;
			}
			d[l - 1] = d[l - 1] - p;
			e[l - 1] = g;
			e[m - 1] = T::ZERO;
		}
	}

	Some((d, a))
}

/// Sorts eigenvalues into descending order and swaps the matching
/// eigenvector columns. Donor: `glm::sortEigenvalues`.
#[inline]
fn sort_eigen<T: Float, const D: usize>(eigenvalues: &mut [T; D], eigenvectors: &mut [[T; D]; D]) {
	for i in 0..D {
		for j in (i + 1)..D {
			if eigenvalues[i] < eigenvalues[j] {
				eigenvalues.swap(i, j);
				for row in eigenvectors.iter_mut() {
					row.swap(i, j);
				}
			}
		}
	}
}

#[inline]
fn vec3_to_array<T: Float>(v: Vec3<T>) -> [T; 3] {
	[v.x, v.y, v.z]
}

#[inline]
fn vec4_to_array<T: Float>(v: Vec4<T>) -> [T; 4] {
	[v.x, v.y, v.z, v.w]
}

impl<T: Float> Mat3<T> {
	/// Returns the covariance matrix of `points` already expressed
	/// relative to their center. Empty input yields the zero matrix.
	/// Donor: `glm::computeCovarianceMatrix`.
	#[inline]
	pub fn covariance_relative(points: &[Vec3<T>]) -> Self {
		let arrays: Vec<[T; 3]> = points.iter().copied().map(vec3_to_array).collect();
		Self {
			m: covariance(&arrays, None),
		}
	}

	/// Returns the covariance matrix of absolute `points` about `center`.
	#[inline]
	pub fn covariance_about(points: &[Vec3<T>], center: Vec3<T>) -> Self {
		let arrays: Vec<[T; 3]> = points.iter().copied().map(vec3_to_array).collect();
		Self {
			m: covariance(&arrays, Some(vec3_to_array(center))),
		}
	}

	/// Returns `(eigenvalues, eigenvectors)` for a symmetric matrix with
	/// eigenvectors as columns, or `None` when the QL iteration does not
	/// converge. Donor: `glm::findEigenvaluesSymReal`.
	#[inline]
	pub fn try_eigendecomposition_symmetric(&self) -> Option<(Vec3<T>, Self)> {
		let (values, vectors) = eigen_symmetric(self.m)?;
		Some((
			Vec3 {
				x: values[0],
				y: values[1],
				z: values[2],
			},
			Self { m: vectors },
		))
	}

	/// Sorts `eigenvalues` descending and swaps the matching eigenvector
	/// columns in place. Donor: `glm::sortEigenvalues`.
	#[inline]
	pub fn sort_eigendecomposition(eigenvalues: &mut Vec3<T>, eigenvectors: &mut Self) {
		let mut values = [eigenvalues.x, eigenvalues.y, eigenvalues.z];
		sort_eigen(&mut values, &mut eigenvectors.m);
		eigenvalues.x = values[0];
		eigenvalues.y = values[1];
		eigenvalues.z = values[2];
	}
}

impl<T: Float> Mat4<T> {
	/// Returns the covariance matrix of `points` already expressed
	/// relative to their center. Empty input yields the zero matrix.
	/// Donor: `glm::computeCovarianceMatrix`.
	#[inline]
	pub fn covariance_relative(points: &[Vec4<T>]) -> Self {
		let arrays: Vec<[T; 4]> = points.iter().copied().map(vec4_to_array).collect();
		Self {
			m: covariance(&arrays, None),
		}
	}

	/// Returns the covariance matrix of absolute `points` about `center`.
	#[inline]
	pub fn covariance_about(points: &[Vec4<T>], center: Vec4<T>) -> Self {
		let arrays: Vec<[T; 4]> = points.iter().copied().map(vec4_to_array).collect();
		Self {
			m: covariance(&arrays, Some(vec4_to_array(center))),
		}
	}

	/// Returns `(eigenvalues, eigenvectors)` for a symmetric matrix with
	/// eigenvectors as columns, or `None` when the QL iteration does not
	/// converge. Donor: `glm::findEigenvaluesSymReal`.
	#[inline]
	pub fn try_eigendecomposition_symmetric(&self) -> Option<(Vec4<T>, Self)> {
		let (values, vectors) = eigen_symmetric(self.m)?;
		Some((
			Vec4 {
				x: values[0],
				y: values[1],
				z: values[2],
				w: values[3],
			},
			Self { m: vectors },
		))
	}

	/// Sorts `eigenvalues` descending and swaps the matching eigenvector
	/// columns in place. Donor: `glm::sortEigenvalues`.
	#[inline]
	pub fn sort_eigendecomposition(eigenvalues: &mut Vec4<T>, eigenvectors: &mut Self) {
		let mut values = [eigenvalues.x, eigenvalues.y, eigenvalues.z, eigenvalues.w];
		sort_eigen(&mut values, &mut eigenvectors.m);
		eigenvalues.x = values[0];
		eigenvalues.y = values[1];
		eigenvalues.z = values[2];
		eigenvalues.w = values[3];
	}
}
