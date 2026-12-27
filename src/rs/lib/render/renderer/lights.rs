use super::*;

use std::collections::HashMap;

use crate::{
	Error, Result,
	core::F16,
	vlm::{Mat4, Vec3, Vec4},
};

use super::super::{Camera, Scene, SceneDisplayMode, SceneLight, SceneNodeId};

pub(crate) fn sun_flare_parameters(
	studio: &StudioLighting,
	camera: &Camera,
	view_projection: &Mat4,
) -> Option<[f32; 4]> {
	let dome = &studio.env;
	let mut sun = dome.physical;
	let energy = sun.sun_intensity.max(0.0) * dome.intensity.max(0.0);
	if dome.kind != super::super::EnvironmentLightType::Physical
		|| camera.projection() != super::super::CameraProjection::Perspective
		|| sun.sun_elevation_degrees <= 0.0
		|| !energy.is_finite()
		|| energy <= 0.0
	{
		return None;
	}
	// The resolve adds the dome yaw to its sample longitude. Project the
	// inverse shift to keep the flare on the disk visible in the backdrop.
	sun.sun_azimuth_degrees -= dome.rotation_degrees;
	let [x, y, z] = sun.sun_direction();
	let clip = view_projection.transform(Vec4 { x, y, z, w: 0.0 });
	if clip.w <= 0.0 || !clip.is_finite() {
		return None;
	}
	let uv = [0.5 + 0.5 * (clip.x / clip.w), 0.5 + 0.5 * (clip.y / clip.w)];
	if !uv.iter().all(|coordinate| (0.0..=1.0).contains(coordinate)) {
		return None;
	}
	let half_angle = 0.5
		* sun
			.sun_angular_diameter_degrees
			.clamp(0.1, 5.0)
			.to_radians();
	let vertical_scale = camera.get_projection_matrix().m[1][1].abs();
	let radius = 0.5 * half_angle.tan() * vertical_scale / clip.w;
	radius
		.is_finite()
		.then_some([uv[0], uv[1], radius.min(0.12), (energy * 2.0e-5).min(2.0)])
}

pub(crate) fn effective_use_all_lights(mode: SceneDisplayMode, lighting: &StudioLighting) -> bool {
	lighting
		.use_all_lights
		.unwrap_or(mode == SceneDisplayMode::Rendered)
}

/// Canonical studio rig directions in the camera frame (+x right, +y up,
/// +z toward the viewer): key upper-left, fill frontal, rim back-right.
/// `StudioSkyLight::follow_camera` anchors them to the camera or to the world;
/// the punctual slots and the sample-time IBL lobes share these vectors,
/// so light and lobe positions always match.
pub(crate) const STUDIO_KEY_DIR: [f32; 3] = [-0.4525, 0.5569, 0.6962];
pub(crate) const STUDIO_FILL_DIR: [f32; 3] = [0.6648, 0.1108, 0.7387];
pub(crate) const STUDIO_RIM_DIR: [f32; 3] = [0.2439, 0.5285, -0.8131];

pub(crate) fn studio_rig_directions(camera: &Camera, follow_camera: bool) -> [crate::vlm::Vec3; 3] {
	if !follow_camera {
		return [STUDIO_KEY_DIR, STUDIO_FILL_DIR, STUDIO_RIM_DIR].map(|d| crate::vlm::Vec3 {
			x: d[0],
			y: d[1],
			z: d[2],
		});
	}
	let orientation = camera.transform();
	[STUDIO_KEY_DIR, STUDIO_FILL_DIR, STUDIO_RIM_DIR]
		.map(|d| orientation.right() * d[0] + orientation.up() * d[1] - orientation.forward() * d[2])
}

pub(crate) fn headlight_direction(camera: &Camera) -> crate::vlm::Vec3 {
	let orientation = camera.transform();
	-orientation.forward() + (orientation.up() - orientation.right()) * 0.36
}

/// Direction toward the light that owns the shadow map and the ground-shadow
/// projection: the camera headlight unless full scene lighting is active,
/// where the environment kind picks the world-anchored sun (Physical) or the
/// camera-relative studio key.
pub(crate) fn shadow_key_direction(
	camera: &Camera,
	lighting: &StudioLighting,
	use_all_lights: bool,
) -> crate::vlm::Vec3 {
	if !use_all_lights {
		return headlight_direction(camera);
	}
	match lighting.env.kind {
		super::super::EnvironmentLightType::Physical => {
			let sun = lighting.env.physical.sun_direction();
			crate::vlm::Vec3 {
				x: sun[0],
				y: sun[1],
				z: sun[2],
			}
		}
		super::super::EnvironmentLightType::Studio => {
			studio_rig_directions(camera, lighting.env.studio.follow_camera)[0]
		}
		// Pure IBL: the ground shadow follows the headlight branch the shader
		// takes when `directional_count == 0`.
		super::super::EnvironmentLightType::Image => headlight_direction(camera),
	}
}

/// Mean luminance (cd/m²) from the deepest HDR mip. Filtered RGB already
/// includes coverage. Fill uncovered pixels with a visible dome's luminance,
/// or normalize by subject coverage when only the transparent canvas shows.
pub(crate) fn meter_mean_luminance(texels: &[u8], dome_fill: f32) -> Option<f32> {
	let mut sum = 0.0_f64;
	let mut coverage = 0.0_f64;
	let mut count = 0_usize;
	for px in texels.as_chunks::<8>().0 {
		let r = F16::from_bits(u16::from_le_bytes([px[0], px[1]])).to_f32();
		let g = F16::from_bits(u16::from_le_bytes([px[2], px[3]])).to_f32();
		let b = F16::from_bits(u16::from_le_bytes([px[4], px[5]])).to_f32();
		let a = F16::from_bits(u16::from_le_bytes([px[6], px[7]])).to_f32();
		if r.is_finite() && g.is_finite() && b.is_finite() && a.is_finite() {
			count += 1;
			if a > 0.0 {
				coverage += f64::from(a.min(1.0));
				sum += f64::from(0.2126 * r + 0.7152 * g + 0.0722 * b);
			}
		}
	}
	let weight = if dome_fill.is_finite() && dome_fill > 0.0 {
		let count = count as f64;
		sum += (count - coverage) * f64::from(dome_fill);
		count
	} else {
		coverage
	};
	(weight > 0.0 && sum > 0.0).then(|| (sum / weight) as f32)
}

/// Reference reflectance for the auto-exposure meter — the mid-albedo the
/// exposure solver exposes to `AUTO_EXPOSURE_TARGET`.
pub(crate) const METER_ALBEDO: f32 = 0.35;
/// Rough mean of `N·L/π` over a lit model hemisphere (sun-key coverage).
pub(crate) const METER_DIRECT_SPREAD: f32 = 0.175;

/// Resolve scene-authored `DistantLight`s into GI directional entries.
/// The direction toward the light is the anchor node's +Z world axis —
/// pxr `UsdLux` lights emit along their local −Z (camera convention).
/// A resolved punctual point light ready for `SceneLights` slot packing.
pub(crate) struct ScenePointLight {
	pub(crate) position: [f32; 3],
	pub(crate) color: [f32; 3],
	/// Punctual intensity in candela-equivalent units.
	pub(crate) intensity: f32,
	pub(crate) radius: f32,
}

/// A resolved cone spot light ready for `SceneLights` slot packing.
pub(crate) struct SceneSpotLight {
	pub(crate) position: [f32; 3],
	pub(crate) color: [f32; 3],
	pub(crate) intensity: f32,
	pub(crate) radius: f32,
	/// World-space unit axis the cone emits along.
	pub(crate) direction: [f32; 3],
	pub(crate) cone_inner_cos: f32,
	pub(crate) cone_outer_cos: f32,
}

/// Scene-authored lights resolved to world-space punctual/directional
/// entries, collected once per `begin_scene`.
#[derive(Default)]
pub(crate) struct CollectedSceneLights {
	pub(crate) dir: Vec<super::gi::GiDirectionalLight>,
	pub(crate) point: Vec<ScenePointLight>,
	pub(crate) spot: Vec<SceneSpotLight>,
}

/// Resolve every scene-authored light into world-space packing records.
/// Lights anchored to a dangling node id drop out rather than guess.
pub(crate) fn collect_scene_lights(scene: &Scene) -> CollectedSceneLights {
	if scene.lights.is_empty() {
		return CollectedSceneLights::default();
	}
	let worlds = super::super::anim_scene::compute_scene_node_worlds(scene);
	let idx_by_id: HashMap<SceneNodeId, usize> = scene
		.nodes
		.iter()
		.enumerate()
		.map(|(i, node)| (node.id, i))
		.collect();
	let world_of = |node: &SceneNodeId| idx_by_id.get(node).map(|&i| worlds[i]);
	let mut collected = CollectedSceneLights::default();
	for light in &scene.lights {
		match light {
			SceneLight::Distant {
				node,
				color,
				intensity,
				..
			} => {
				let Some(direction) = world_of(node).and_then(|world| {
					world
						.transform_direction(Vec3 {
							x: 0.0,
							y: 0.0,
							z: 1.0,
						})
						.try_normalized()
				}) else {
					continue;
				};
				collected.dir.push(super::gi::GiDirectionalLight {
					direction: [direction.x, direction.y, direction.z],
					color: *color,
					intensity: *intensity,
				});
			}
			SceneLight::Point {
				node,
				color,
				intensity,
				radius,
				..
			} => {
				let Some(position) = world_of(node).map(|world| world.transform_point(Vec3::default()))
				else {
					continue;
				};
				collected.point.push(ScenePointLight {
					position: [position.x, position.y, position.z],
					color: *color,
					intensity: *intensity,
					radius: *radius,
				});
			}
			SceneLight::Spot {
				node,
				color,
				intensity,
				radius,
				cone_inner_rad,
				cone_outer_rad,
				..
			} => {
				let Some(world) = world_of(node) else {
					continue;
				};
				let position = world.transform_point(Vec3::default());
				let Some(axis) = world
					.transform_direction(Vec3 {
						x: 0.0,
						y: 0.0,
						z: -1.0,
					})
					.try_normalized()
				else {
					continue;
				};
				collected.spot.push(SceneSpotLight {
					position: [position.x, position.y, position.z],
					color: *color,
					intensity: *intensity,
					radius: *radius,
					direction: [axis.x, axis.y, axis.z],
					cone_inner_cos: cone_inner_rad.cos(),
					cone_outer_cos: cone_outer_rad.cos(),
				});
			}
			SceneLight::Dome { .. } => {}
		}
	}
	collected
}

pub(crate) fn build_glb_lights(
	config: &RendererConfig,
	camera: &Camera,
	bounds: super::super::Aabb,
	mode: SceneDisplayMode,
	lighting: &StudioLighting,
	scene_lights: &CollectedSceneLights,
) -> Result<([u8; SCENE_LIGHTS_SIZE], f32)> {
	let mut data = build_scene_lights(config);
	let eye = camera.position();
	let orientation = camera.transform();
	let right = orientation.right();
	let up = orientation.up();
	let front = -orientation.forward();
	let use_all = mode.is_lit() && effective_use_all_lights(mode, lighting);
	let studio_rig = lighting.env.kind == super::super::EnvironmentLightType::Studio
		&& (use_all || lighting.env.show_dome);
	let image_median = lighting.image_dome.as_ref().map(|(_, median, _)| *median);
	let lum_scale = lighting.env.luminance_scale(image_median);
	// Estimated mean output luminance (cd/m²) driving auto-exposure; 0 for
	// display-space preview paths (Shaded clay, unlit inspection modes).
	let mut mean_luminance = 0.0_f32;
	let mut write = |offset: usize, values: &[f32]| {
		for (index, value) in values.iter().enumerate() {
			let offset = offset + index * 4;
			data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
		}
	};
	if studio_rig {
		let rig = &lighting.env.studio;
		let [key_dir, fill_dir, rim_dir] = studio_rig_directions(camera, rig.follow_camera);
		let lights = [
			(key_dir, rig.key, rig.key_color),
			(fill_dir, rig.fill, rig.fill_color),
			(rim_dir, rig.rim, rig.rim_color),
		];
		// Slots 5–7 retain lobe directions and colors when the surface uses the headlight.
		for (index, (direction, intensity, rgb)) in lights.into_iter().enumerate() {
			if !rgb.iter().all(|channel| (0.0..=1.0).contains(channel)) {
				return Err(Error::invalid_argument(
					"studio light RGB components must lie in 0..=1",
				));
			}
			let lobe_offset = (5 + index) * 32;
			write(lobe_offset, &[direction.x, direction.y, direction.z]);
			write(lobe_offset + 16, &rgb);
			if use_all {
				// Studio rig intensities are authored in lux, the same
				// directional-illuminance unit as the Physical sun.
				let offset = index * 32;
				write(offset, &[direction.x, direction.y, direction.z, intensity]);
				write(offset + 16, &rgb);
				mean_luminance += METER_ALBEDO * METER_DIRECT_SPREAD * intensity;
			}
		}
		// Lobe radiance is authored in cd/m²; the shader adds it inside
		// the normalized dome sample (pre `ambient_scale`), so convert to
		// the dome's texel unit here.
		write(
			SCENE_LIGHTS_LOBES_OFF,
			&[
				rig.key_lobe_intensity / lum_scale,
				rig.fill_lobe_intensity / lum_scale,
				rig.rim_lobe_intensity / lum_scale,
			],
		);
	}
	if use_all {
		write(
			SCENE_LIGHTS_AMBIENT_SCALE_OFF,
			&[lighting.env.intensity * lum_scale],
		);
		if lighting.environment_image().is_some() {
			mean_luminance +=
				METER_ALBEDO * lighting.env.intensity * lighting.env.dome_mean_luminance(image_median);
		}
		match lighting.env.kind {
			super::super::EnvironmentLightType::Studio => {
				data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
					.copy_from_slice(&3_i32.to_le_bytes());
			}
			super::super::EnvironmentLightType::Physical => {
				// The analytic sun is the key light: a world-anchored
				// directional driving the sharp shadow map and the GI bake.
				// A sun below the horizon contributes no direct light.
				let physical = &lighting.env.physical;
				let sun = physical.sun_direction();
				let intensity = if physical.sun_elevation_degrees > 0.0 {
					physical.sun_intensity
				} else {
					0.0
				};
				write(0, &[sun[0], sun[1], sun[2], intensity]);
				write(16, &[1.0, 0.96, 0.88]);
				data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
					.copy_from_slice(&1_i32.to_le_bytes());
				mean_luminance += METER_ALBEDO * METER_DIRECT_SPREAD * intensity;
			}
			super::super::EnvironmentLightType::Image => {
				// Pure IBL for PBR materials. Keep the headlight direction for
				// shadow projection and the Shaded mode's camera light.
				let head_dir = headlight_direction(camera);
				write(0, &[head_dir.x, head_dir.y, head_dir.z, 2.6]);
				write(16, &[1.0, 1.0, 1.0]);
				data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
					.copy_from_slice(&0_i32.to_le_bytes());
			}
		}
		// Scene-authored DistantLights fill the remaining directional slots
		// (8 total) behind the environment rig and feed the GI bake through
		// the same packed buffer. Packed directly — `write`'s borrow must
		// not overlap these accesses.
		let mut dir_count = i32::from_le_bytes(
			data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
				.try_into()
				.unwrap(),
		) as usize;
		for light in &scene_lights.dir {
			if dir_count >= 8 {
				break;
			}
			let offset = dir_count * 32;
			for (i, value) in light
				.direction
				.iter()
				.copied()
				.chain([light.intensity])
				.enumerate()
			{
				data[offset + i * 4..offset + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
			}
			for (i, value) in light.color.iter().enumerate() {
				data[offset + 16 + i * 4..offset + 20 + i * 4].copy_from_slice(&value.to_le_bytes());
			}
			dir_count += 1;
			mean_luminance += METER_ALBEDO * METER_DIRECT_SPREAD * light.intensity;
		}
		data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
			.copy_from_slice(&(dir_count as i32).to_le_bytes());
		// Authored punctual lights take the front of the point/spot
		// sections; per-frame emissive proxies fill the remaining point
		// slots (the render path reads this count as its base index).
		for (idx, light) in scene_lights
			.point
			.iter()
			.take(MAX_SCENE_POINT_LIGHTS)
			.enumerate()
		{
			let base = SCENE_LIGHTS_POINT_OFF + idx * 32;
			for (i, value) in [
				light.position[0],
				light.position[1],
				light.position[2],
				light.intensity,
				light.color[0],
				light.color[1],
				light.color[2],
				light.radius,
			]
			.into_iter()
			.enumerate()
			{
				data[base + i * 4..base + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
			}
		}
		data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4].copy_from_slice(
			&(scene_lights.point.len().min(MAX_SCENE_POINT_LIGHTS) as i32).to_le_bytes(),
		);
		for (idx, light) in scene_lights
			.spot
			.iter()
			.take(MAX_SCENE_SPOT_LIGHTS)
			.enumerate()
		{
			let base = SCENE_LIGHTS_SPOT_OFF + idx * 64;
			for (i, value) in [
				light.position[0],
				light.position[1],
				light.position[2],
				light.intensity,
				light.color[0],
				light.color[1],
				light.color[2],
				light.radius,
				light.direction[0],
				light.direction[1],
				light.direction[2],
				light.cone_inner_cos,
				light.cone_outer_cos,
			]
			.into_iter()
			.enumerate()
			{
				data[base + i * 4..base + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
			}
		}
		data[SCENE_LIGHTS_SPOT_COUNT_OFF..SCENE_LIGHTS_SPOT_COUNT_OFF + 4]
			.copy_from_slice(&(scene_lights.spot.len().min(MAX_SCENE_SPOT_LIGHTS) as i32).to_le_bytes());
		data[SCENE_LIGHTS_USE_IBL_OFF..SCENE_LIGHTS_USE_IBL_OFF + 4]
			.copy_from_slice(&i32::from(lighting.environment_image().is_some()).to_le_bytes());
	} else if mode == SceneDisplayMode::Shaded {
		let distance = ((eye - bounds.center()).dot(front))
			.abs()
			.max(camera.near());
		let key = eye + (up - right) * (distance * 0.36);
		if !key.is_finite() {
			return Err(Error::invalid_argument(
				"GLB camera light position exceeds FP32 range",
			));
		}
		// Keep directional[0] populated with the headlight direction so ground
		// shadow attenuation matches when Shadows (`S`) are toggled on in
		// Shaded mode while `directional_count = 0` selects the
		// camera headlight branch in `surface.frag.slang`.
		let head_dir = headlight_direction(camera);
		write(0, &[head_dir.x, head_dir.y, head_dir.z, 2.6]);
		write(16, &[1.0, 1.0, 1.0]);
		write(SCENE_LIGHTS_POINT_OFF, &[key.x, key.y, key.z, 1.0]);
		data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
			.copy_from_slice(&0_i32.to_le_bytes());
		data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
			.copy_from_slice(&1_i32.to_le_bytes());
	} else if mode.is_pbr() {
		// PBR with `L` (Use All Lights) off: single neutral directional
		// camera headlight with mild ambient and no IBL/fill/rim.
		let head_dir = headlight_direction(camera);
		write(0, &[head_dir.x, head_dir.y, head_dir.z, 2.6 * 1000.0]);
		write(16, &[1.0, 1.0, 1.0]);
		write(SCENE_LIGHTS_AMBIENT_SCALE_OFF, &[0.25]);
		data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
			.copy_from_slice(&1_i32.to_le_bytes());
		data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
			.copy_from_slice(&0_i32.to_le_bytes());
		data[SCENE_LIGHTS_USE_IBL_OFF..SCENE_LIGHTS_USE_IBL_OFF + 4]
			.copy_from_slice(&0_i32.to_le_bytes());
		mean_luminance = METER_ALBEDO * (0.25 + 2.6 * 1000.0 * METER_DIRECT_SPREAD);
	}
	let env_params = [
		lighting.env.rotation_degrees.to_radians(),
		lighting.env.blur.clamp(0.0, 1.0),
		lighting.env.intensity * lum_scale,
		// Unlit display scale — patched to `1/auto_exposure` by the
		// caller once the exposure factor is known.
		1.0,
	];
	for (index, value) in env_params.iter().enumerate() {
		let offset = SCENE_LIGHTS_ENV_PARAMS_OFF + index * 4;
		data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
	}
	// The Physical sun disk is display-only — the post pass composites it
	// analytically (UE's SkyAtmosphere likewise excludes the disk from the
	// captured sky) so specular dome sampling cannot hit it as single-texel
	// fireflies. Packed whenever the dome can show, not just under `L`.
	if lighting.env.kind == super::super::EnvironmentLightType::Physical {
		let physical = &lighting.env.physical;
		let radius = (physical.sun_angular_diameter_degrees * 0.5)
			.max(0.0)
			.to_radians();
		let omega = std::f32::consts::PI * radius * radius;
		// Same normalization the bake used: illuminance / (ω · zenith×1000),
		// then displayed scale (env.intensity × luminance_scale).
		let disk_lum = (physical.sun_intensity / (omega * lum_scale)).min(65504.0) * env_params[2];
		let sun = physical.sun_direction();
		let radius_out = if physical.sun_elevation_degrees > 0.0 {
			radius
		} else {
			0.0
		};
		for (bytes, value) in data[SCENE_LIGHTS_SUN_DISK_OFF..SCENE_LIGHTS_SUN_DISK_OFF + 16]
			.as_chunks_mut::<4>()
			.0
			.iter_mut()
			.zip([sun[0], sun[1], sun[2], radius_out])
		{
			bytes.copy_from_slice(&value.to_le_bytes());
		}
		for (bytes, value) in data[SCENE_LIGHTS_SUN_DISK_RGB_OFF..SCENE_LIGHTS_SUN_DISK_RGB_OFF + 16]
			.as_chunks_mut::<4>()
			.0
			.iter_mut()
			.zip([disk_lum, disk_lum * 0.94, disk_lum * 0.86, 0.0])
		{
			bytes.copy_from_slice(&value.to_le_bytes());
		}
	}
	Ok((data, mean_luminance))
}
