//! Compact host-side Vulkan linear math.
//!
//! VLM is independent of the GPU `Matrix` value. It owns packed scalar vectors,
//! quaternions, matrices, affine transforms, camera projections, viewport
//! conversion, spline evaluation, and ray intersection under one fixed
//! convention: right-handed coordinates, `+X` right, `+Y` up, camera-forward
//! `-Z`, row-major storage, row-vector multiplication, and Vulkan `[0, 1]`
//! clip depth.

mod affine;
mod dual_quaternion;
mod factorisation;
mod matrix;
mod pca;
mod projection;
mod quaternion;
mod ray;
mod scalar;
mod simd;
mod spline;
mod vector;

pub use affine::{AffineDecomposition, AffineDecompositiond, TrsDecomposition, TrsDecompositiond};
pub use dual_quaternion::{DualQuat, DualQuatd, DualQuatf};
pub use matrix::{Mat3, Mat3d, Mat3f, Mat4, Mat4d, Mat4f};
pub use projection::{Viewport, Viewportd};
pub use quaternion::{Quat, Quatd, Quatf, RotationOrder};
pub use ray::{Ray, Rayd, TriangleIntersection, TriangleIntersectiond};
pub use scalar::{Float, degrees, radians};
pub use spline::{catmull_rom, cubic, hermite};
pub use vector::{Vec2, Vec2d, Vec2f, Vec3, Vec3d, Vec3f, Vec4, Vec4d, Vec4f};

pub const PI: f32 = std::f32::consts::PI;
pub const TOLERANCE: f32 = 1.0e-5;
pub const INVERSE_TOLERANCE: f32 = f32::EPSILON * 32.0;

/// Converts spherical `(yaw, pitch, radius)` coordinates to Cartesian space.
pub fn spherical_to_cartesian<T: Float>(yaw_radians: T, pitch_radians: T, radius: T) -> Vec3<T> {
	let cosine_yaw = yaw_radians.cos();
	let sine_yaw = yaw_radians.sin();
	let cosine_pitch = pitch_radians.cos();
	let sine_pitch = pitch_radians.sin();
	Vec3 {
		x: radius * sine_yaw * cosine_pitch,
		y: radius * sine_pitch,
		z: radius * cosine_yaw * cosine_pitch,
	}
}

/// Converts Cartesian coordinates to `(yaw, pitch, radius)`.
pub fn cartesian_to_spherical<T: Float>(value: Vec3<T>) -> Vec3<T> {
	let radius = value.length();
	if radius < T::TOLERANCE {
		return Vec3::default();
	}
	Vec3 {
		x: value.x.atan2(value.z),
		y: (value.y / radius).asin(),
		z: radius,
	}
}
