//! Four-influence linear-blend skinning (LBS) evaluator over
//! [`crate::core::SkinInfluence`] weights.

use crate::{
	core::SkinInfluence,
	vlm::{Mat4, Vec3, Vec4},
};

/// Evaluate 4-influence linear blend skinning (LBS) for positions, normals, and
/// optional tangents.
///
/// Uses OA's row-vector convention (`p' = p * M_skin`) and skips zero-weight
/// influences for maximum throughput.
#[allow(clippy::too_many_arguments)]
pub fn skin_vertices(
	bind_positions: &[Vec3],
	bind_normals: &[Vec3],
	bind_tangents: Option<&[Vec4]>,
	influences: &[SkinInfluence],
	palette: &[Mat4],
	out_positions: &mut [Vec3],
	out_normals: &mut [Vec3],
	mut out_tangents: Option<&mut [Vec4]>,
) {
	let count = bind_positions
		.len()
		.min(bind_normals.len())
		.min(influences.len())
		.min(out_positions.len())
		.min(out_normals.len());
	let palette_len = palette.len();
	if count == 0 || palette_len == 0 {
		return;
	}

	let has_tangents = bind_tangents.is_some() && out_tangents.is_some();

	for i in 0..count {
		let inf = influences[i];
		let mut m = [[0.0_f32; 4]; 4];
		let mut applied = false;
		for lane in 0..4 {
			let w = inf.weights[lane];
			if w <= 0.0 {
				continue;
			}
			let j = inf.joints[lane] as usize;
			if j >= palette_len {
				continue;
			}
			let pj = &palette[j].m;
			for r in 0..4 {
				m[r][0] += pj[r][0] * w;
				m[r][1] += pj[r][1] * w;
				m[r][2] += pj[r][2] * w;
				m[r][3] += pj[r][3] * w;
			}
			applied = true;
		}
		if !applied {
			out_positions[i] = bind_positions[i];
			out_normals[i] = bind_normals[i];
			if let (Some(bt), Some(ot)) = (bind_tangents, out_tangents.as_deref_mut())
				&& i < bt.len()
				&& i < ot.len()
			{
				ot[i] = bt[i];
			}
			continue;
		}

		// Row-vector position transform: p * M
		let p = bind_positions[i];
		out_positions[i] = Vec3 {
			x: p.x * m[0][0] + p.y * m[1][0] + p.z * m[2][0] + m[3][0],
			y: p.x * m[0][1] + p.y * m[1][1] + p.z * m[2][1] + m[3][1],
			z: p.x * m[0][2] + p.y * m[1][2] + p.z * m[2][2] + m[3][2],
		};

		// Direction transform for normal (upper 3x3) + safe renormalization.
		let n = bind_normals[i];
		let nx = n.x * m[0][0] + n.y * m[1][0] + n.z * m[2][0];
		let ny = n.x * m[0][1] + n.y * m[1][1] + n.z * m[2][1];
		let nz = n.x * m[0][2] + n.y * m[1][2] + n.z * m[2][2];
		let n_len_sq = nx * nx + ny * ny + nz * nz;
		out_normals[i] = if n_len_sq > 1.0e-12 {
			let inv = n_len_sq.sqrt().recip();
			Vec3 {
				x: nx * inv,
				y: ny * inv,
				z: nz * inv,
			}
		} else {
			n
		};

		if has_tangents
			&& let (Some(bt), Some(ot)) = (bind_tangents, out_tangents.as_deref_mut())
			&& i < bt.len()
			&& i < ot.len()
		{
			let t = bt[i];
			let tx = t.x * m[0][0] + t.y * m[1][0] + t.z * m[2][0];
			let ty = t.x * m[0][1] + t.y * m[1][1] + t.z * m[2][1];
			let tz = t.x * m[0][2] + t.y * m[1][2] + t.z * m[2][2];
			let t_len_sq = tx * tx + ty * ty + tz * tz;
			ot[i] = if t_len_sq > 1.0e-12 {
				let inv = t_len_sq.sqrt().recip();
				Vec4 {
					x: tx * inv,
					y: ty * inv,
					z: tz * inv,
					w: t.w,
				}
			} else {
				t
			};
		}
	}
}
