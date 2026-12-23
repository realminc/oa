//! Four-influence linear-blend skinning (LBS) data.
//!
//! The host-side evaluator lives in `crate::anim::skin_vertices`.

use crate::vlm::Mat4;

/// Per-vertex skeletal skinning weights (up to 4 joint influences).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinInfluence {
	/// Joint indices into the bound [`super::Skeleton::joints`].
	pub joints: [u16; 4],
	/// Normalized non-negative influence weights summing to `1.0` (or all zero for rigid fallback).
	pub weights: [f32; 4],
}

impl Default for SkinInfluence {
	fn default() -> Self {
		Self {
			joints: [0; 4],
			weights: [1.0, 0.0, 0.0, 0.0],
		}
	}
}

impl SkinInfluence {
	/// Rigid single-joint influence.
	#[inline]
	#[must_use]
	pub fn new() -> Self {
		Self::default()
	}

	/// Construct a normalized influence record, clamping negative or non-finite
	/// weights to zero and normalizing positive totals to sum to `1.0`.
	pub fn normalized(joints: [u16; 4], mut weights: [f32; 4]) -> Self {
		let mut sum = 0.0_f32;
		for w in &mut weights {
			if !w.is_finite() || *w < 0.0 {
				*w = 0.0;
			}
			sum += *w;
		}
		if sum > 1.0e-7 {
			let inv = 1.0 / sum;
			for w in &mut weights {
				*w *= inv;
			}
		} else {
			weights = [1.0, 0.0, 0.0, 0.0];
		}
		Self { joints, weights }
	}
}

/// Binding between one mesh's vertices and a [`super::Skeleton`].
#[derive(Clone, Debug, PartialEq)]
pub struct SkinBinding {
	/// Index of the driving skeleton in the asset's skeleton list.
	pub skeleton_index: usize,
	/// Optional geometry-bind transform (identity for glTF, `primvars:skel:geomBindTransform` for USD).
	pub geom_bind_transform: Mat4,
	/// One [`SkinInfluence`] per vertex in the mesh.
	pub influences: Vec<SkinInfluence>,
}
