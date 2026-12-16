use super::*;
use crate::vlm::Vec3;

fn make_quad(
	p0: [f32; 3],
	p1: [f32; 3],
	p2: [f32; 3],
	p3: [f32; 3],
	albedo: [f32; 3],
	emission: [f32; 3],
) -> [GiTriangle; 2] {
	[
		GiTriangle::new(p0, p1, p2, albedo, emission).expect("valid tri 0"),
		GiTriangle::new(p0, p2, p3, albedo, emission).expect("valid tri 1"),
	]
}

#[test]
fn bvh_intersects_closest_front_and_back_face() {
	// Two parallel quads facing +Z at z = 0 and z = 2.
	let mut tris = Vec::new();
	tris.extend(make_quad(
		[-1.0, -1.0, 0.0],
		[1.0, -1.0, 0.0],
		[1.0, 1.0, 0.0],
		[-1.0, 1.0, 0.0],
		[0.5; 3],
		[0.0; 3],
	));
	tris.extend(make_quad(
		[-1.0, -1.0, 2.0],
		[1.0, -1.0, 2.0],
		[1.0, 1.0, 2.0],
		[-1.0, 1.0, 2.0],
		[0.5; 3],
		[0.0; 3],
	));
	let bvh = GiBvh::build(tris);

	// Ray from z = 5 looking toward -Z hits z = 2 front face first (t = 3).
	let hit = bvh
		.intersect([0.0, 0.0, 5.0], [0.0, 0.0, -1.0], 1e-4, 100.0)
		.expect("hit front quad");
	assert!((hit.t - 3.0).abs() < 1e-4, "got t={}", hit.t);
	assert!(hit.front_face);

	// Ray from z = -2 looking toward +Z hits z = 0 back face (t = 2).
	let back = bvh
		.intersect([0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 1e-4, 100.0)
		.expect("hit back quad");
	assert!((back.t - 2.0).abs() < 1e-4, "got t={}", back.t);
	assert!(!back.front_face);

	// Shadow occlusion ray.
	assert!(bvh.occluded([0.0, 0.0, 5.0], [0.0, 0.0, -1.0], 1e-4, 10.0));
	assert!(!bvh.occluded([5.0, 0.0, 5.0], [0.0, 0.0, -1.0], 1e-4, 10.0));
}

#[test]
fn probe_volume_captures_offscreen_emissive_and_second_bounce() {
	// Emissive warm-orange panel at x = -2 facing +X, plus a diffuse white floor
	// and a diffuse wall at x = +2 facing -X.
	let mut tris = Vec::new();
	// Emissive panel at x = -2, CCW normal = +X (Y × Z = +X).
	tris.extend(make_quad(
		[-2.0, -1.5, 1.5],
		[-2.0, -1.5, -1.5],
		[-2.0, 1.5, -1.5],
		[-2.0, 1.5, 1.5],
		[0.0; 3],
		[12.0, 4.0, 0.5],
	));
	// White receiver wall at x = +2, CCW normal = -X (Z × Y = -X).
	tris.extend(make_quad(
		[2.0, -1.5, -1.5],
		[2.0, -1.5, 1.5],
		[2.0, 1.5, 1.5],
		[2.0, 1.5, -1.5],
		[0.85, 0.85, 0.85],
		[0.0; 3],
	));
	let bounds = Aabb {
		min: Vec3 {
			x: -2.0,
			y: -1.5,
			z: -1.5,
		},
		max: Vec3 {
			x: 2.0,
			y: 1.5,
			z: 1.5,
		},
	};
	let settings_1 = GiBakeSettings {
		bounces: 1,
		ambient_scale: 0.0,
		..GiBakeSettings::default()
	};
	let settings_2 = GiBakeSettings {
		bounces: 2,
		ambient_scale: 0.0,
		..GiBakeSettings::default()
	};
	let vol1 = bake_probe_volume(tris.clone(), bounds, &settings_1).expect("vol1");
	let vol2 = bake_probe_volume(tris, bounds, &settings_2).expect("vol2");

	// Sample on the white receiver wall facing the emissive panel (-X).
	let irrad1 = vol1.sample_irradiance([1.95, 0.0, 0.0], [-1.0, 0.0, 0.0]);
	assert!(
		irrad1[0] > 0.25 && irrad1[0] > irrad1[1] * 2.0 && irrad1[1] > irrad1[2] * 3.0,
		"expected warm emissive irradiance, got {irrad1:?}"
	);

	// Sample facing back toward the white wall (+X): 2nd bounce should add bounced energy.
	let back1 = vol1.sample_irradiance([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
	let back2 = vol2.sample_irradiance([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
	assert!(
		back2[0] > back1[0] + 1e-3,
		"2nd bounce should reflect light off white wall: back1={back1:?}, back2={back2:?}"
	);
}

#[test]
fn probe_volume_chebyshev_attenuates_wall_bleeding() {
	// Emissive green panel at x = -2 facing +X, opaque blocker wall at x = 0
	// (two-sided slab from x = -0.1 to +0.1), test points at x = -0.5 (lit side)
	// vs x = +0.5 (shadowed side behind wall).
	let mut tris = Vec::new();
	// Emissive green panel at x = -2, CCW normal = +X.
	tris.extend(make_quad(
		[-2.0, -2.0, 2.0],
		[-2.0, -2.0, -2.0],
		[-2.0, 2.0, -2.0],
		[-2.0, 2.0, 2.0],
		[0.0; 3],
		[0.0, 10.0, 0.0],
	));
	// Blocker wall face at x = -0.1 (CCW normal = -X) and x = +0.1 (CCW normal = +X).
	tris.extend(make_quad(
		[-0.1, -2.5, -2.5],
		[-0.1, -2.5, 2.5],
		[-0.1, 2.5, 2.5],
		[-0.1, 2.5, -2.5],
		[0.05; 3],
		[0.0; 3],
	));
	tris.extend(make_quad(
		[0.1, -2.5, 2.5],
		[0.1, -2.5, -2.5],
		[0.1, 2.5, -2.5],
		[0.1, 2.5, 2.5],
		[0.05; 3],
		[0.0; 3],
	));
	let bounds = Aabb {
		min: Vec3 {
			x: -2.0,
			y: -2.5,
			z: -2.5,
		},
		max: Vec3 {
			x: 2.0,
			y: 2.5,
			z: 2.5,
		},
	};
	let settings = GiBakeSettings {
		bounces: 1,
		ambient_scale: 0.0,
		..GiBakeSettings::default()
	};
	let vol = bake_probe_volume(tris, bounds, &settings).expect("volume");
	let lit_side = vol.sample_irradiance([-0.5, 0.0, 0.0], [-1.0, 0.0, 0.0]);
	let blocked_side = vol.sample_irradiance([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]);
	assert!(
		lit_side[1] > blocked_side[1] * 2.5,
		"blocker wall should strongly attenuate emissive GI: lit={lit_side:?}, blocked={blocked_side:?}"
	);
}
