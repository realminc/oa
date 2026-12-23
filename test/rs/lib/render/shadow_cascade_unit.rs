use super::*;

const TILE_SIZE: u32 = 1024;

fn vec3(x: f32, y: f32, z: f32) -> Vec3 {
	Vec3 { x, y, z }
}

fn camera(x: f32) -> Camera {
	Camera::new_perspective(vec3(x, 0.0, 0.0), vec3(x, 0.0, -1.0), 60.0, 1.5, 1.0, 120.0)
}

fn bounds() -> Aabb {
	Aabb {
		min: vec3(-100.0, -100.0, -100.0),
		max: vec3(100.0, 100.0, -1.0),
	}
}

#[test]
fn perspective_shadow_cascades_cover_slice_corners_and_overlap() {
	let direction = vec3(0.2, 0.9, 0.5);
	let cascades = fit(&camera(0.0), bounds(), direction, TILE_SIZE).unwrap();
	assert_eq!(cascades.count, 4);
	assert!(cascades.depth_per_texel[0] < cascades.depth_per_texel[3] * 0.25);
	for i in 0..cascades.count {
		let start = if i == 0 {
			1.0
		} else {
			cascades.fade_starts[i - 1]
		};
		let split = cascades.fade_starts[i];
		let end = cascades.fade_ends[i];
		assert!(start < split && split < end);
		if i + 1 < cascades.count {
			assert!(end < cascades.fade_starts[i + 1]);
		}
		for d in [start, end.min(100.0)] {
			for x in [-1.0, 1.0] {
				for y in [-1.0, 1.0] {
					let half_height = d / 3.0_f32.sqrt();
					let p = vec3(x * half_height * 1.5, y * half_height, -d);
					let clip = cascades.projections[i].transform_point(p);
					assert!(
						clip.x.abs() < 1.0 && clip.y.abs() < 1.0,
						"cascade {i}: {clip:?}"
					);
					assert!((0.0..1.0).contains(&clip.z));
				}
			}
		}
	}
}

#[test]
fn perspective_shadow_projection_snaps_subtexel_camera_motion() {
	let direction = vec3(0.0, 0.0, 1.0);
	let baseline = fit(&camera(0.0), bounds(), direction, TILE_SIZE).unwrap();
	for scale in [1, 2, 4] {
		let size = TILE_SIZE * scale;
		let initial = fit(&camera(0.0), bounds(), direction, size).unwrap();
		let texel = 2.0 / (initial.projections[0].m[0][0] * size as f32);
		let subtexel = fit(&camera(0.25 * texel), bounds(), direction, size).unwrap();
		let next_texel = fit(&camera(texel), bounds(), direction, size).unwrap();
		assert_eq!(initial.projections[0], subtexel.projections[0]);
		assert!((next_texel.projections[0].m[3][0] + 2.0 / size as f32).abs() < 1.0e-7);
		assert_eq!(
			initial.depth_per_texel[0] * scale as f32,
			baseline.depth_per_texel[0]
		);
	}
}

#[test]
fn orthographic_and_flat_depth_bounds_use_a_single_map() {
	let direction = vec3(0.0, 1.0, 0.0);
	let orthographic = Camera::new_orthographic(5.0, 5.0, 0.1, 200.0);
	assert_eq!(
		fit(&orthographic, bounds(), direction, TILE_SIZE)
			.unwrap()
			.count,
		1
	);
	let mut flat = bounds();
	flat.min.z = flat.max.z;
	assert_eq!(
		fit(&camera(0.0), flat, direction, TILE_SIZE).unwrap().count,
		1
	);
}
