use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::scalar::{Float, all_finite2, all_finite3, all_finite4, approx, valid_tolerance};

macro_rules! vector_type {
    ($name:ident { $($field:ident),+ $(,)? }) => {
        #[repr(C)]
        #[derive(Clone, Copy, Debug, Default, PartialEq)]
        pub struct $name<T: Float = f32> {
            $(pub $field: T),+
        }

        impl<T: Float> $name<T> {
            #[inline(always)]
            pub fn length(&self) -> T {
                let squared = self.length_squared();
                if squared > T::ZERO && squared < T::INFINITY {
                    return squared.sqrt();
                }
                self.length_scaled(squared)
            }

            #[cold]
            #[inline(never)]
            fn length_scaled(&self, squared: T) -> T {
                if !self.is_finite() {
                    return squared.sqrt();
                }
                let magnitude = T::ZERO $(.max(self.$field.abs()))+;
                if magnitude == T::ZERO {
                    return T::ZERO;
                }
                let scaled_squared = T::ZERO $(+ (self.$field / magnitude) * (self.$field / magnitude))+;
                magnitude * scaled_squared.sqrt()
            }

            #[inline(always)]
            pub fn try_normalized(&self) -> Option<Self> {
                let squared = self.length_squared();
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
                let magnitude = T::ZERO $(.max(self.$field.abs()))+;
                if magnitude <= T::ZERO {
                    return None;
                }
                let scaled = *self / magnitude;
                let scaled_length = scaled.length();
                if !scaled_length.is_finite() || scaled_length <= T::ZERO {
                    return None;
                }
                let result = scaled / scaled_length;
                result.is_finite().then_some(result)
            }

            #[inline(always)]
            pub fn lerp(&self, other: Self, amount: T) -> Self {
                *self * (T::ONE - amount) + other * amount
            }

            #[inline(always)]
            pub fn distance_squared(&self, other: Self) -> T {
                (other - *self).length_squared()
            }

            #[inline(always)]
            pub fn distance(&self, other: Self) -> T {
                (other - *self).length()
            }

            #[inline]
            pub fn abs(&self) -> Self {
                Self { $($field: self.$field.abs()),+ }
            }

            #[inline]
            pub fn component_min(&self) -> T {
                let mut result = T::from_f64(f64::INFINITY);
                $(result = result.min(self.$field);)+
                result
            }

            #[inline]
            pub fn component_max(&self) -> T {
                let mut result = T::from_f64(f64::NEG_INFINITY);
                $(result = result.max(self.$field);)+
                result
            }

            #[inline]
            pub fn component_mul(&self, other: Self) -> Self {
                Self { $($field: self.$field * other.$field),+ }
            }

            /// Divides components with ordinary IEEE floating-point behavior.
            #[inline]
            pub fn component_div(&self, other: Self) -> Self {
                Self { $($field: self.$field / other.$field),+ }
            }

            #[inline]
            pub fn min(&self, other: Self) -> Self {
                Self { $($field: self.$field.min(other.$field)),+ }
            }

            #[inline]
            pub fn max(&self, other: Self) -> Self {
                Self { $($field: self.$field.max(other.$field)),+ }
            }

            #[inline]
            pub fn clamp(&self, minimum: Self, maximum: Self) -> Self {
                self.max(minimum).min(maximum)
            }

            #[inline]
            pub fn floor(&self) -> Self {
                Self { $($field: self.$field.floor()),+ }
            }

            #[inline]
            pub fn ceil(&self) -> Self {
                Self { $($field: self.$field.ceil()),+ }
            }

            #[inline]
            pub fn round(&self) -> Self {
                Self { $($field: self.$field.round()),+ }
            }

            #[inline]
            pub fn trunc(&self) -> Self {
                Self { $($field: self.$field.trunc()),+ }
            }

            /// Returns the fractional part `self - floor(self)` per component.
            #[inline]
            pub fn fract(&self) -> Self {
                *self - self.floor()
            }

            /// Returns `-1`, `0`, or `1` per component following `signum`.
            #[inline]
            pub fn sign(&self) -> Self {
                Self { $($field: self.$field.signum()),+ }
            }

            /// Returns `self - other * floor(self / other)` per component.
            ///
            /// This matches GLM `mod` and GLSL `mod`, not IEEE `fmod`.
            #[inline]
            pub fn modulo(&self, other: Self) -> Self {
                *self - other.component_mul(self.component_div(other).floor())
            }

            /// Returns `0` where a component is below `edge`, else `1`.
            ///
            /// `self.step(edge)` evaluates GLSL `step(edge, self)`.
            #[inline]
            pub fn step(&self, edge: Self) -> Self {
                Self {
                    $($field: if self.$field < edge.$field { T::ZERO } else { T::ONE }),+
                }
            }

            /// Returns the smooth Hermite ramp of `self` between `edge0` and `edge1`.
            ///
            /// `self.smoothstep(a, b)` evaluates GLSL `smoothstep(a, b, self)`.
            #[inline]
            pub fn smoothstep(&self, edge0: Self, edge1: Self) -> Self {
                Self {
                    $($field: {
                        let amount = ((self.$field - edge0.$field) / (edge1.$field - edge0.$field))
                            .max(T::ZERO)
                            .min(T::ONE);
                        amount * amount * (T::from_f64(3.0) - T::TWO * amount)
                    }),+
                }
            }

            #[inline]
            pub fn pow(&self, exponent: Self) -> Self {
                Self { $($field: self.$field.powf(exponent.$field)),+ }
            }

            #[inline]
            pub fn exp(&self) -> Self {
                Self { $($field: self.$field.exp()),+ }
            }

            #[inline]
            pub fn ln(&self) -> Self {
                Self { $($field: self.$field.ln()),+ }
            }

            #[inline]
            pub fn exp2(&self) -> Self {
                Self { $($field: self.$field.exp2()),+ }
            }

            #[inline]
            pub fn log2(&self) -> Self {
                Self { $($field: self.$field.log2()),+ }
            }

            /// Returns `1 / sqrt` per component with ordinary IEEE behavior.
            #[inline]
            pub fn inverse_sqrt(&self) -> Self {
                Self { $($field: T::ONE / self.$field.sqrt()),+ }
            }

            /// Wraps each component into `[0, 1)`; the GL_REPEAT alias of `fract`.
            #[inline]
            pub fn repeat(&self) -> Self {
                self.fract()
            }

            /// Returns `fract(abs(self))` per component.
            #[inline]
            pub fn mirror_clamp(&self) -> Self {
                self.abs().fract()
            }

            /// Wraps each component with GL_MIRRORED_REPEAT behavior.
            #[inline]
            pub fn mirror_repeat(&self) -> Self {
                Self {
                    $($field: {
                        let absolute = self.$field.abs();
                        let whole = absolute.floor();
                        let rest = absolute - whole;
                        let mirror = (whole - T::TWO * (whole / T::TWO).floor()) + rest;
                        if mirror >= T::ONE { T::ONE - rest } else { rest }
                    }),+
                }
            }

            /// Returns whether the vector has length at most `tolerance`.
            #[inline]
            pub fn is_null(&self, tolerance: T) -> bool {
                valid_tolerance(tolerance) && self.length() <= tolerance
            }

            /// Returns whether the two vectors are orthogonal within `tolerance`.
            #[inline]
            pub fn are_orthogonal(&self, other: Self, tolerance: T) -> bool {
                valid_tolerance(tolerance) && self.dot(other).abs() <= tolerance
            }

            #[inline]
            pub fn approximately_equal(&self, other: Self, absolute: T, relative: T) -> bool {
                valid_tolerance(absolute)
                    && valid_tolerance(relative)
                    $(&& approx(self.$field, other.$field, absolute, relative))+
            }
        }

        impl<T: Float> Add for $name<T> {
            type Output = Self;

            #[inline(always)]
            fn add(self, other: Self) -> Self {
                Self { $($field: self.$field + other.$field),+ }
            }
        }

        impl<T: Float> Sub for $name<T> {
            type Output = Self;

            #[inline(always)]
            fn sub(self, other: Self) -> Self {
                Self { $($field: self.$field - other.$field),+ }
            }
        }

        impl<T: Float> Mul<T> for $name<T> {
            type Output = Self;

            #[inline(always)]
            fn mul(self, scalar: T) -> Self {
                Self { $($field: self.$field * scalar),+ }
            }
        }

        impl<T: Float> Div<T> for $name<T> {
            type Output = Self;

            #[inline(always)]
            fn div(self, scalar: T) -> Self {
                Self { $($field: self.$field / scalar),+ }
            }
        }

        impl<T: Float> Neg for $name<T> {
            type Output = Self;

            #[inline(always)]
            fn neg(self) -> Self {
                Self { $($field: -self.$field),+ }
            }
        }

        impl<T: Float> AddAssign for $name<T> {
            #[inline]
            fn add_assign(&mut self, other: Self) {
                *self = *self + other;
            }
        }

        impl<T: Float> SubAssign for $name<T> {
            #[inline]
            fn sub_assign(&mut self, other: Self) {
                *self = *self - other;
            }
        }

        impl<T: Float> MulAssign<T> for $name<T> {
            #[inline]
            fn mul_assign(&mut self, scalar: T) {
                *self = *self * scalar;
            }
        }

        impl<T: Float> DivAssign<T> for $name<T> {
            #[inline]
            fn div_assign(&mut self, scalar: T) {
                *self = *self / scalar;
            }
        }
    };
}

vector_type!(Vec2 { x, y });
vector_type!(Vec3 { x, y, z });
vector_type!(Vec4 { x, y, z, w });

pub type Vec2f = Vec2<f32>;
pub type Vec3f = Vec3<f32>;
pub type Vec4f = Vec4<f32>;
pub type Vec2d = Vec2<f64>;
pub type Vec3d = Vec3<f64>;
pub type Vec4d = Vec4<f64>;

impl<T: Float> Vec2<T> {
	#[inline(always)]
	pub fn is_finite(&self) -> bool {
		all_finite2(self.x, self.y)
	}

	#[inline(always)]
	pub fn length_squared(&self) -> T {
		self.x * self.x + self.y * self.y
	}

	#[inline(always)]
	pub fn dot(&self, other: Self) -> T {
		self.x * other.x + self.y * other.y
	}
}

impl<T: Float> Vec3<T> {
	#[inline(always)]
	pub fn is_finite(&self) -> bool {
		all_finite3(self.x, self.y, self.z)
	}

	#[inline(always)]
	pub fn length_squared(&self) -> T {
		self.x * self.x + self.y * self.y + self.z * self.z
	}

	#[inline(always)]
	pub fn dot(&self, other: Self) -> T {
		self.x * other.x + self.y * other.y + self.z * other.z
	}
}

impl<T: Float> Vec4<T> {
	#[inline(always)]
	pub fn is_finite(&self) -> bool {
		all_finite4(self.x, self.y, self.z, self.w)
	}

	#[inline(always)]
	pub fn length_squared(&self) -> T {
		(self.x * self.x + self.y * self.y) + (self.z * self.z + self.w * self.w)
	}

	#[inline(always)]
	pub fn dot(&self, other: Self) -> T {
		(self.x * other.x + self.y * other.y) + (self.z * other.z + self.w * other.w)
	}
}

impl<T: Float> Vec2<T> {
	/// Returns the 2D exterior product `x1*y2 - y1*x2`.
	///
	/// The result is the signed z component of the 3D cross product of the
	/// vectors embedded in the XY plane.
	#[inline]
	pub fn cross(&self, other: Self) -> T {
		self.x * other.y - other.x * self.y
	}

	/// Returns the counterclockwise perpendicular `(-y, x)`.
	#[inline]
	pub fn perpendicular(&self) -> Self {
		Self {
			x: -self.y,
			y: self.x,
		}
	}

	/// Returns the signed angle from `self` to `other` in radians, or `None`
	/// for a degenerate or non-finite input.
	///
	/// A positive angle rotates `self` toward `other` counterclockwise.
	#[inline]
	pub fn try_oriented_angle(&self, other: Self, tolerance: T) -> Option<T> {
		if !valid_tolerance(tolerance) || self.length() <= tolerance || other.length() <= tolerance {
			return None;
		}
		let a = self.try_normalized()?;
		let b = other.try_normalized()?;
		let angle = a.cross(b).atan2(a.dot(b));
		angle.is_finite().then_some(angle)
	}
}

impl<T: Float> Vec3<T> {
	#[inline(always)]
	pub fn cross(&self, other: Self) -> Self {
		Self {
			x: self.y * other.z - self.z * other.y,
			y: self.z * other.x - self.x * other.z,
			z: self.x * other.y - self.y * other.x,
		}
	}

	#[inline(always)]
	pub fn reflect(&self, normal: Self) -> Self {
		*self - normal * (T::TWO * normal.dot(*self))
	}

	#[inline(always)]
	pub fn refract(&self, normal: Self, eta: T) -> Self {
		let normal_dot_incident = normal.dot(*self);
		let discriminant = T::ONE - eta * eta * (T::ONE - normal_dot_incident * normal_dot_incident);
		if discriminant < T::ZERO {
			return Self::default();
		}
		*self * eta - normal * (eta * normal_dot_incident + discriminant.sqrt())
	}

	#[inline]
	pub fn face_forward(&self, incident: Self, reference_normal: Self) -> Self {
		if reference_normal.dot(incident) < T::ZERO {
			*self
		} else {
			-*self
		}
	}

	#[inline(always)]
	pub fn try_project_onto(&self, onto: Self, tolerance: T) -> Option<Self> {
		let denominator = onto.length_squared();
		let squared_tolerance = tolerance * tolerance;
		let min_denom = squared_tolerance.fast_max(T::MIN_POSITIVE);
		if tolerance >= T::ZERO && denominator > min_denom && denominator <= T::MAX_FINITE {
			let factor = self.dot(onto) / denominator;
			let projection = onto * factor;
			if all_finite3(projection.x, projection.y, projection.z) {
				return Some(projection);
			}
		}
		self.project_onto_scaled(onto.x, onto.y, onto.z, tolerance)
	}

	#[cold]
	#[inline(never)]
	fn project_onto_scaled(&self, ox: T, oy: T, oz: T, tolerance: T) -> Option<Self> {
		if !valid_tolerance(tolerance) || !self.is_finite() {
			return None;
		}
		let onto = Self {
			x: ox,
			y: oy,
			z: oz,
		}
		.try_normalized()?;
		let magnitude = self.x.abs().max(self.y.abs()).max(self.z.abs());
		let projection = if magnitude > T::ZERO {
			onto * ((*self / magnitude).dot(onto) * magnitude)
		} else {
			Self::default()
		};
		projection.is_finite().then_some(projection)
	}

	#[inline]
	pub fn try_reject_from(&self, from: Self, tolerance: T) -> Option<Self> {
		let result = *self - self.try_project_onto(from, tolerance)?;
		result.is_finite().then_some(result)
	}

	#[inline(always)]
	pub fn try_angle_between(&self, other: Self, tolerance: T) -> Option<T> {
		let sa = self.length_squared();
		let sb = other.length_squared();
		let tol_sq = tolerance * tolerance;
		let prod = sa * sb;
		if tolerance >= T::ZERO
			&& sa > tol_sq
			&& sb > tol_sq
			&& (tolerance == T::ZERO || tol_sq >= T::MIN_POSITIVE)
			&& prod >= T::MIN_POSITIVE
			&& prod <= T::MAX_FINITE
		{
			let cosine = (self.dot(other) / prod.sqrt()).clamp_unit();
			return Some(cosine.acos());
		}
		self.angle_between_slow(other.x, other.y, other.z, tolerance)
	}

	#[cold]
	#[inline(never)]
	fn angle_between_slow(&self, ox: T, oy: T, oz: T, tolerance: T) -> Option<T> {
		if !valid_tolerance(tolerance) {
			return None;
		}
		let other = Self {
			x: ox,
			y: oy,
			z: oz,
		};
		let a = self.try_normalized()?;
		let b = other.try_normalized()?;
		if self.length() <= tolerance || other.length() <= tolerance {
			return None;
		}
		let angle = a.dot(b).max(-T::ONE).min(T::ONE).acos();
		angle.is_finite().then_some(angle)
	}

	#[inline]
	pub fn try_perpendicular(&self, tolerance: T) -> Option<Self> {
		if !valid_tolerance(tolerance) || self.length() <= tolerance {
			return None;
		}
		let direction = self.try_normalized()?;
		let candidate =
			if direction.x.abs() <= direction.y.abs() && direction.x.abs() <= direction.z.abs() {
				Self {
					x: T::ONE,
					y: T::ZERO,
					z: T::ZERO,
				}
			} else if direction.y.abs() <= direction.z.abs() {
				Self {
					x: T::ZERO,
					y: T::ONE,
					z: T::ZERO,
				}
			} else {
				Self {
					x: T::ZERO,
					y: T::ZERO,
					z: T::ONE,
				}
			};
		direction.cross(candidate).try_normalized()
	}

	#[inline]
	pub fn try_signed_angle_between(&self, other: Self, axis: Self, tolerance: T) -> Option<T> {
		if !valid_tolerance(tolerance)
			|| self.length() <= tolerance
			|| other.length() <= tolerance
			|| axis.length() <= tolerance
		{
			return None;
		}
		let a = self.try_normalized()?;
		let b = other.try_normalized()?;
		let axis = axis.try_normalized()?;
		let sine = axis.dot(a.cross(b));
		let cosine = a.dot(b).max(-T::ONE).min(T::ONE);
		let angle = sine.atan2(cosine);
		angle.is_finite().then_some(angle)
	}

	/// Returns the scalar triple product `dot(cross(self, second), third)`.
	#[inline]
	pub fn mixed_product(&self, second: Self, third: Self) -> T {
		self.cross(second).dot(third)
	}

	/// Returns whether the two vectors are parallel within `tolerance`.
	#[inline]
	pub fn are_collinear(&self, other: Self, tolerance: T) -> bool {
		valid_tolerance(tolerance) && self.cross(other).length() <= tolerance
	}

	/// Returns the closest point to `self` on the segment `[start, end]`, or
	/// `None` for a degenerate or non-finite segment.
	#[inline]
	pub fn try_closest_point_on_segment(&self, start: Self, end: Self, tolerance: T) -> Option<Self> {
		if !valid_tolerance(tolerance) || !self.is_finite() || !start.is_finite() {
			return None;
		}
		let length = start.distance(end);
		if !length.is_finite() || length <= tolerance {
			return None;
		}
		let direction = (end - start) / length;
		let distance = (*self - start).dot(direction);
		if distance <= T::ZERO {
			return Some(start);
		}
		if distance >= length {
			return Some(end);
		}
		let point = start + direction * distance;
		point.is_finite().then_some(point)
	}

	/// Returns the unit normal of the triangle `p1, p2, p3`, or `None` for a
	/// degenerate or non-finite triangle.
	///
	/// The winding is right-handed: `p1, p2, p3` counterclockwise about the
	/// returned normal.
	#[inline]
	pub fn try_triangle_normal(p1: Self, p2: Self, p3: Self) -> Option<Self> {
		if !p1.is_finite() || !p2.is_finite() || !p3.is_finite() {
			return None;
		}
		(p1 - p2).cross(p1 - p3).try_normalized()
	}
}

macro_rules! scalar_left_mul {
	($scalar:ty, $vector:ident) => {
		impl Mul<$vector<$scalar>> for $scalar {
			type Output = $vector<$scalar>;

			#[inline]
			fn mul(self, vector: $vector<$scalar>) -> Self::Output {
				vector * self
			}
		}
	};
}

scalar_left_mul!(f32, Vec2);
scalar_left_mul!(f32, Vec3);
scalar_left_mul!(f32, Vec4);
scalar_left_mul!(f64, Vec2);
scalar_left_mul!(f64, Vec3);
scalar_left_mul!(f64, Vec4);
