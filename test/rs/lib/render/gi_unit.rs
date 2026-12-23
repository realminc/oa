use super::*;
use crate::vlm::Vec3;

impl GiDomeMap {
	/// Bilinear equirect sample of the dome at `dir` (unit length expected) —
	/// `dome_sample`'s longitude wrap, pole clamp, and yaw rotation.
	fn radiance(&self, dir: [f32; 3]) -> [f32; 3] {
		let inv_pi = 1.0 / PI;
		let u = (dir[2].atan2(dir[0]) * (0.5 * inv_pi)
			+ 0.5
			+ self.rotation_degrees.to_radians() * (0.5 * inv_pi))
			.rem_euclid(1.0);
		let v = (dir[1].clamp(-1.0, 1.0).acos() * inv_pi)
			.clamp(0.5 / self.height as f32, 1.0 - 0.5 / self.height as f32);
		let fx = u * self.width as f32 - 0.5;
		let fy = v * self.height as f32 - 0.5;
		let x0 = fx.floor() as i64;
		let y0 = (fy.floor() as i64).clamp(0, self.height as i64 - 2);
		let tx = fx - x0 as f32;
		let ty = fy - y0 as f32;
		let w = self.width as i64;
		let mut rgb = [0.0f32; 3];
		for (dy, wy) in [(0_i64, 1.0 - ty), (1, ty)] {
			for (dx, wx) in [(0_i64, 1.0 - tx), (1, tx)] {
				let xi = (x0 + dx).rem_euclid(w) as usize;
				let base = (((y0 + dy) as usize) * self.width as usize + xi) * 3;
				for (ch, slot) in rgb.iter_mut().enumerate() {
					*slot += self.pixels[base + ch] * wx * wy;
				}
			}
		}
		rgb
	}
}

impl GiProbeVolume {
	/// Convenience accessor returning bounced diffuse irradiance divided by PI.
	fn sample_irradiance(&self, pos: [f32; 3], normal: [f32; 3]) -> [f32; 3] {
		self.sample_probe(pos, normal).0
	}
}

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
fn physical_daylight_bounces_color_onto_a_surface_facing_away_from_the_sun() {
	let sun = PhysicalSkyLight {
		sun_azimuth_degrees: 270.0,
		..PhysicalSkyLight::default()
	};
	let bounds = Aabb {
		min: Vec3 {
			x: -2.0,
			y: -2.0,
			z: -2.0,
		},
		max: Vec3 {
			x: 2.0,
			y: 2.0,
			z: 1.0,
		},
	};
	let settings = GiBakeSettings {
		directional: vec![GiDirectionalLight {
			direction: sun.sun_direction(),
			color: [1.0, 0.96, 0.88],
			intensity: sun.sun_intensity,
		}],
		environment: GiEnvironment::Dome(Rc::new(GiDomeMap::from_physical(&sun, 0.0))),
		ambient_scale: sun.zenith_luminance() * 1000.0,
		..GiBakeSettings::default()
	};
	let probe = |albedo| {
		let wall = make_quad(
			[2.0, -2.0, 0.0],
			[-2.0, -2.0, 0.0],
			[-2.0, 2.0, 0.0],
			[2.0, 2.0, 0.0],
			albedo,
			[0.0; 3],
		);
		bake_probe_volume(wall.to_vec(), bounds, &settings)
			.expect("daylight probe volume")
			.sample_probe([0.0, 0.0, -1.0], [0.0, 0.0, 1.0])
	};
	let (black_wall, black_sky_vis) = probe([0.0; 3]);
	let (red_wall, red_sky_vis) = probe([0.8, 0.02, 0.02]);
	assert!(
		black_wall.iter().all(|&c| c < 1e-3),
		"black wall must produce zero bounce (no unoccluded sky baked into bounce): {black_wall:?}",
	);
	assert!(
		black_sky_vis < 0.7 && (black_sky_vis - red_sky_vis).abs() < 1e-4,
		"wall must occlude sky visibility independent of albedo: black={black_sky_vis}, red={red_sky_vis}",
	);
	assert!(
		red_wall[0] > 1000.0 && red_wall[0] > red_wall[2] * 8.0,
		"colored reflection must stand out cleanly as pure bounce: {red_wall:?}",
	);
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

#[test]
fn dome_environment_separates_sky_visibility_and_bounces_sky_light() {
	// A white floor quad (CCW normal = +Y) under a red-sky / blue-ground dome
	// with zero punctual lights (the pure Image IBL regime).
	let tris = make_quad(
		[-2.0, -1.0, 2.0],
		[2.0, -1.0, 2.0],
		[2.0, -1.0, -2.0],
		[-2.0, -1.0, -2.0],
		[0.85; 3],
		[0.0; 3],
	)
	.to_vec();
	let (w, h) = (16usize, 8usize);
	let mut pixels = vec![0.0f32; w * h * 3];
	for y in 0..h {
		for x in 0..w {
			let base = (y * w + x) * 3;
			if y < h / 2 {
				pixels[base] = 2.0;
			} else {
				pixels[base + 2] = 0.2;
			}
		}
	}
	let dome = std::rc::Rc::new(GiDomeMap::from_pixels(pixels, w as u32, h as u32, 0.0));
	let bounds = Aabb {
		min: Vec3 {
			x: -2.0,
			y: -1.0,
			z: -2.0,
		},
		max: Vec3 {
			x: 2.0,
			y: 2.0,
			z: 2.0,
		},
	};
	let settings_1 = GiBakeSettings {
		bounces: 1,
		ambient_scale: 100.0,
		environment: GiEnvironment::Dome(dome.clone()),
		..GiBakeSettings::default()
	};
	let vol1 = bake_probe_volume(tris.clone(), bounds, &settings_1).expect("vol1");

	// Pass 1 keeps direct sky out of bounce_sh and records directional sky visibility.
	let (up_bounce_1, up_sky_vis) = vol1.sample_probe([0.0, -0.5, 0.0], [0.0, 1.0, 0.0]);
	let (down_bounce_1, down_sky_vis) = vol1.sample_probe([0.0, -0.5, 0.0], [0.0, -1.0, 0.0]);
	assert!(
		up_bounce_1.iter().all(|&c| c < 1e-4) && down_bounce_1.iter().all(|&c| c < 1e-4),
		"Pass 1 bounce must not contain unoccluded sky wash: up={up_bounce_1:?}, down={down_bounce_1:?}"
	);
	assert!(
		up_sky_vis > 0.85 && down_sky_vis < 0.45 && up_sky_vis > down_sky_vis + 0.4,
		"sky visibility must be open upward and occluded toward the floor: up={up_sky_vis}, down={down_sky_vis}"
	);

	// Pass 2 bounces the red sky off the white floor onto downward-facing surfaces.
	let settings_2 = GiBakeSettings {
		bounces: 2,
		ambient_scale: 100.0,
		environment: GiEnvironment::Dome(dome),
		..GiBakeSettings::default()
	};
	let vol2 = bake_probe_volume(tris, bounds, &settings_2).expect("vol2");
	let (down_bounce_2, _) = vol2.sample_probe([0.0, -0.5, 0.0], [0.0, -1.0, 0.0]);
	let (up_bounce_2, _) = vol2.sample_probe([0.0, -0.5, 0.0], [0.0, 1.0, 0.0]);
	assert!(
		down_bounce_2[0] > 30.0 && down_bounce_2[0] > down_bounce_2[2] * 6.0,
		"Pass 2 must bounce red dome light off the floor onto downward-facing receivers: {down_bounce_2:?}"
	);
	assert!(
		up_bounce_2[0] < down_bounce_2[0] * 0.02,
		"floor sky-bounce must stay directional and not wash upward-facing surfaces: up={up_bounce_2:?}, down={down_bounce_2:?}"
	);
}

#[test]
fn point_and_spot_lights_bounce_colored_light_with_shadows() {
	// Red floor at y = 0 facing +Y, lit from above by a point or spot light.
	let floor = make_quad(
		[-2.0, 0.0, 2.0],
		[2.0, 0.0, 2.0],
		[2.0, 0.0, -2.0],
		[-2.0, 0.0, -2.0],
		[0.9, 0.1, 0.05],
		[0.0; 3],
	)
	.to_vec();
	let bounds = Aabb {
		min: Vec3 {
			x: -2.0,
			y: 0.0,
			z: -2.0,
		},
		max: Vec3 {
			x: 2.0,
			y: 2.5,
			z: 2.0,
		},
	};
	let point_settings = GiBakeSettings {
		bounces: 1,
		point: vec![GiPointLight {
			position: [0.0, 1.5, 0.0],
			color: [1.0, 1.0, 1.0],
			intensity: 5000.0,
			radius: 8.0,
		}],
		..GiBakeSettings::default()
	};
	let point_vol = bake_probe_volume(floor.clone(), bounds, &point_settings).expect("point vol");
	let point_bounce = point_vol.sample_irradiance([0.0, 0.6, 0.0], [0.0, -1.0, 0.0]);
	assert!(
		point_bounce[0] > 50.0 && point_bounce[0] > point_bounce[2] * 8.0,
		"point light must bounce red floor color onto downward-facing receivers: {point_bounce:?}"
	);

	let spot_settings = GiBakeSettings {
		bounces: 1,
		spot: vec![GiSpotLight {
			position: [0.0, 2.0, 0.0],
			color: [1.0, 1.0, 1.0],
			intensity: 8000.0,
			radius: 8.0,
			direction: [0.0, -1.0, 0.0],
			cone_inner_cos: 30.0_f32.to_radians().cos(),
			cone_outer_cos: 55.0_f32.to_radians().cos(),
		}],
		..GiBakeSettings::default()
	};
	let spot_vol = bake_probe_volume(floor, bounds, &spot_settings).expect("spot vol");
	let spot_bounce = spot_vol.sample_irradiance([0.0, 0.6, 0.0], [0.0, -1.0, 0.0]);
	assert!(
		spot_bounce[0] > 50.0 && spot_bounce[0] > spot_bounce[2] * 8.0,
		"spot light must bounce red floor color onto downward-facing receivers: {spot_bounce:?}"
	);
}

#[test]
fn flat_sunlit_floor_does_not_self_bleed_upward() {
	// Sunlit white floor at y = 0 facing +Y.
	let floor = make_quad(
		[-3.0, 0.0, 3.0],
		[3.0, 0.0, 3.0],
		[3.0, 0.0, -3.0],
		[-3.0, 0.0, -3.0],
		[0.85; 3],
		[0.0; 3],
	)
	.to_vec();
	let bounds = Aabb {
		min: Vec3 {
			x: -3.0,
			y: 0.0,
			z: -3.0,
		},
		max: Vec3 {
			x: 3.0,
			y: 3.0,
			z: 3.0,
		},
	};
	let settings = GiBakeSettings {
		bounces: 1,
		directional: vec![GiDirectionalLight {
			direction: [0.0, 1.0, 0.0],
			color: [1.0, 1.0, 1.0],
			intensity: 100_000.0,
		}],
		..GiBakeSettings::default()
	};
	let vol = bake_probe_volume(floor, bounds, &settings).expect("floor vol");
	let downward = vol.sample_irradiance([0.0, 0.5, 0.0], [0.0, -1.0, 0.0]);
	let upward = vol.sample_irradiance([0.0, 0.5, 0.0], [0.0, 1.0, 0.0]);
	assert!(
		downward[0] > 5000.0,
		"downward receiver above sunlit floor must receive strong bounce: {downward:?}"
	);
	assert!(
		upward[0] < downward[0] * 0.01,
		"upward-facing floor must not self-bleed its own bounce: upward={upward:?}, downward={downward:?}"
	);
}

#[test]
fn dome_map_sampler_wraps_longitude_and_rotates() {
	// Single-column-gradient map: red at u in [0, 0.5), green elsewhere.
	// atan2(z, x) = 0 on +X maps to u = 0.5.
	let (w, h) = (8usize, 4usize);
	let mut pixels = vec![0.0f32; w * h * 3];
	for y in 0..h {
		for x in 0..w {
			pixels[(y * w + x) * 3] = if x < w / 2 { 1.0 } else { 0.0 };
			pixels[(y * w + x) * 3 + 1] = if x < w / 2 { 0.0 } else { 1.0 };
		}
	}
	let map = GiDomeMap::from_pixels(pixels, w as u32, h as u32, 0.0);
	// +Z -> u = 0.75 -> green; -Z -> u = 0.25 -> red.
	assert_eq!(map.radiance([0.0, 0.0, 1.0]), [0.0, 1.0, 0.0]);
	assert_eq!(map.radiance([0.0, 0.0, -1.0]), [1.0, 0.0, 0.0]);

	// Both +180 and -180 degree dome yaw shift the sample identically.
	for yaw in [180.0, -180.0] {
		let rotated = GiDomeMap::from_pixels(map.pixels.clone(), map.width, map.height, yaw);
		assert_eq!(rotated.radiance([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0]);
		assert_eq!(rotated.radiance([0.0, 0.0, -1.0]), [0.0, 1.0, 0.0]);
	}
}

#[test]
fn multi_bounce_diffuse_boost_sky_occlusion_and_quality_controls() {
	// Facing diffuse walls at x = -2 (+X) and x = +2 (-X) with an emissive
	// orange patch on the -X wall so bounces ping-pong back and forth.
	let mut tris = Vec::new();
	// Emissive + diffuse wall at x = -2, CCW normal = +X.
	tris.extend(make_quad(
		[-2.0, -1.5, 1.5],
		[-2.0, -1.5, -1.5],
		[-2.0, 1.5, -1.5],
		[-2.0, 1.5, 1.5],
		[0.45, 0.45, 0.45],
		[10.0, 4.0, 1.0],
	));
	// Opposite diffuse wall at x = +2, CCW normal = -X.
	tris.extend(make_quad(
		[2.0, -1.5, -1.5],
		[2.0, -1.5, 1.5],
		[2.0, 1.5, 1.5],
		[2.0, 1.5, -1.5],
		[0.45, 0.45, 0.45],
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
	let bake = |settings: GiBakeSettings| {
		bake_probe_volume(tris.clone(), bounds, &settings).expect("gi volume")
	};

	let vol1 = bake(GiBakeSettings {
		bounces: 1,
		..GiBakeSettings::default()
	});
	let vol2 = bake(GiBakeSettings {
		bounces: 2,
		..GiBakeSettings::default()
	});
	let vol3 = bake(GiBakeSettings {
		bounces: 3,
		..GiBakeSettings::default()
	});
	let vol4 = bake(GiBakeSettings {
		bounces: 4,
		..GiBakeSettings::default()
	});

	// Facing -X receives bounce 1 (emissive) + bounce 3 (wall +X -> wall -X -> receiver).
	let f1 = vol1.sample_irradiance([1.5, 0.0, 0.0], [-1.0, 0.0, 0.0])[0];
	let f2 = vol2.sample_irradiance([1.5, 0.0, 0.0], [-1.0, 0.0, 0.0])[0];
	let f3 = vol3.sample_irradiance([1.5, 0.0, 0.0], [-1.0, 0.0, 0.0])[0];
	let f4 = vol4.sample_irradiance([1.5, 0.0, 0.0], [-1.0, 0.0, 0.0])[0];
	assert!(
		f3 > f2 + 1e-3 && f4 >= f3 && (f4 - f3) < (f3 - f2),
		"3rd/4th bounces should add converging energy without double-counting: f1={f1}, f2={f2}, f3={f3}, f4={f4}"
	);

	// Diffuse boost scales bounced radiance off the diffuse +X wall while remaining finite.
	let boosted = bake(GiBakeSettings {
		bounces: 2,
		diffuse_boost: 2.0,
		..GiBakeSettings::default()
	});
	let back_base = vol2.sample_irradiance([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])[0];
	let back_boost = boosted.sample_irradiance([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])[0];
	assert!(
		back_boost > back_base * 1.7 && back_boost < back_base * 2.2,
		"diffuse_boost=2.0 should roughly double 0.45-albedo bounce: base={back_base}, boosted={back_boost}"
	);

	// Sky occlusion = 0 disables interior sky darkening (`sky_vis == 1.0`).
	let (_, occluded_vis) = vol2.sample_probe([0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]);
	let leaked = bake(GiBakeSettings {
		bounces: 2,
		sky_occlusion: 0.0,
		..GiBakeSettings::default()
	});
	let (_, leaked_vis) = leaked.sample_probe([0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]);
	assert!(
		occluded_vis < 0.75 && (leaked_vis - 1.0).abs() < 1e-4,
		"sky_occlusion=0 must keep full sky visibility: occluded={occluded_vis}, leaked={leaked_vis}"
	);

	// Quality scales total probe count upward cleanly.
	let low_q = bake(GiBakeSettings {
		quality: 0.5,
		..GiBakeSettings::default()
	});
	let high_q = bake(GiBakeSettings {
		quality: 2.0,
		..GiBakeSettings::default()
	});
	let count = |v: &GiProbeVolume| v.dims[0] * v.dims[1] * v.dims[2];
	assert!(
		count(&low_q) < count(&vol2) && count(&vol2) < count(&high_q),
		"probe quality should scale grid resolution: low={}, mid={}, high={}",
		count(&low_q),
		count(&vol2),
		count(&high_q),
	);
}
