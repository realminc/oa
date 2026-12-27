use crate::{
	runtime::SCENE_SHADOW_CASCADES,
	vlm::{Mat4, Vec3},
};

use super::super::{Aabb, Camera, CameraProjection};

#[cfg(test)]
#[path = "../../../../../test/rs/lib/render/shadow_cascade_unit.rs"]
mod tests;

pub(super) struct ShadowCascades {
	pub projections: [Mat4; SCENE_SHADOW_CASCADES],
	pub fade_starts: [f32; SCENE_SHADOW_CASCADES],
	pub fade_ends: [f32; SCENE_SHADOW_CASCADES],
	pub depth_per_texel: [f32; SCENE_SHADOW_CASCADES],
	pub count: usize,
}

pub(super) fn fit(
	camera: &Camera,
	bounds: Aabb,
	direction: Vec3,
	tile_size: u32,
) -> Option<ShadowCascades> {
	let light_z = direction.try_normalized()?;
	let center = bounds.center();
	let half_extent = bounds.extent() * 0.5;
	let scene_radius = (half_extent.length() * 1.1).max(0.0001);
	let eye = camera.position();
	let forward = camera.transform().forward();
	let center_depth = (center - eye).dot(forward);
	let depth_extent = half_extent.dot(forward.abs());
	let near = camera.near().max(center_depth - depth_extent);
	let far = camera.far().min(center_depth + depth_extent);
	let mut cascades = ShadowCascades {
		projections: [Mat4::identity(); SCENE_SHADOW_CASCADES],
		fade_starts: [0.0; SCENE_SHADOW_CASCADES],
		fade_ends: [0.0; SCENE_SHADOW_CASCADES],
		depth_per_texel: [0.0; SCENE_SHADOW_CASCADES],
		count: 1,
	};
	if !scene_radius.is_finite() {
		return None;
	}
	if camera.projection() == CameraProjection::Orthographic || far - near <= f32::EPSILON {
		let mut light = Camera::new_orthographic(
			scene_radius * 2.0,
			scene_radius * 2.0,
			scene_radius * 0.5,
			scene_radius * 3.5,
		);
		light.set_position(center + light_z * (scene_radius * 2.0));
		light
			.transform_mut()
			.look_at(center, camera.transform().up());
		cascades.projections[0] = light.get_view_projection_matrix();
		cascades.depth_per_texel[0] = 1.0 / tile_size as f32;
	} else {
		cascades.count = SCENE_SHADOW_CASCADES;
		let up = if light_z.y.abs() > 0.99 {
			Vec3 {
				x: 1.0,
				y: 0.0,
				z: 0.0,
			}
		} else {
			Vec3 {
				x: 0.0,
				y: 1.0,
				z: 0.0,
			}
		};
		let light_x = up.cross(light_z).try_normalized()?;
		let light_y = light_z.cross(light_x);

		// Off-camera geometry can still cast into any cascade.
		let depth_center = center.dot(light_z);
		let depth_radius = (half_extent.dot(light_z.abs()) + scene_radius * 0.01).max(0.0001);
		let inv_depth = 0.5 / depth_radius;
		let depth_axis = -light_z * inv_depth;
		let depth_offset = depth_center * inv_depth + 0.5;
		let tan_y = (camera.effective_fov_y().to_radians() * 0.5).tan();
		let tan_x = tan_y * camera.aspect();
		let diagonal_sq = tan_x * tan_x + tan_y * tan_y;
		let mut start = near;
		for i in 0..SCENE_SHADOW_CASCADES {
			let t = (i + 1) as f32 / SCENE_SHADOW_CASCADES as f32;
			let split = near + (far - near) * t * t;
			// Extend the tighter map into the next split. Fade the last
			// map out beyond the scene where camera range permits.
			let end = (split + (split - start) * 0.1).min(camera.far());
			cascades.fade_starts[i] = if split < end {
				split
			} else {
				split - (split - start) * 0.1
			};
			cascades.fade_ends[i] = end;

			// Bounding sphere of the overlap-extended frustum slice (as in
			// Unreal's traditional CSM). Its radius is independent of view roll.
			let center_z = ((start + end) * 0.5 * (1.0 + diagonal_sq)).min(end);
			let radius = ((start - center_z).powi(2) + diagonal_sq * start * start)
				.max((end - center_z).powi(2) + diagonal_sq * end * end)
				.sqrt();
			let (focus, radius) = if radius < scene_radius {
				(eye + forward * center_z, radius)
			} else {
				(center, scene_radius)
			};
			// Leave room for snapping and the ground filter at tile edges.
			let radius = radius.max(0.0001) * 1.02;
			let texel = (2.0 * radius) / tile_size as f32;
			let snap = |value: f32| (value / texel).round() * texel;
			let x = light_x / radius;
			let y = -light_y / radius;
			cascades.projections[i] = Mat4 {
				m: [
					[x.x, y.x, depth_axis.x, 0.0],
					[x.y, y.y, depth_axis.y, 0.0],
					[x.z, y.z, depth_axis.z, 0.0],
					[
						-snap(focus.dot(light_x)) / radius,
						snap(focus.dot(light_y)) / radius,
						depth_offset,
						1.0,
					],
				],
			};
			cascades.depth_per_texel[i] = texel * inv_depth;
			start = split;
		}
	}
	cascades
		.projections
		.iter()
		.flat_map(|matrix| matrix.m.iter().flatten())
		.chain(&cascades.fade_ends)
		.chain(&cascades.depth_per_texel)
		.all(|value| value.is_finite())
		.then_some(cascades)
}
