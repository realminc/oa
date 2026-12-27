use super::*;

use std::{collections::HashMap, rc::Rc, sync::Arc};

use crate::{
	Error, Result,
	render::material::SurfaceMaterial,
	runtime::{
		CLUSTERED_LIGHT_STRIDE, MAX_CLUSTERED_LIGHTS, MaterialMipFilter, MeshBuffer,
		SURFACE_INSTANCE_STRIDE, SceneShadowLayout,
	},
	vlm::{Mat4, Vec3},
};

use super::super::{Camera, Scene, SceneDisplayMode, SceneModel};
use super::shadow_cascade;

struct EmissiveProxyLight {
	flux: f32,
	position: [f32; 3],
	intensity: f32,
	color: [f32; 3],
	radius: f32,
}

#[inline(never)]
fn populate_standalone_scene_lights(
	config: &RendererConfig,
	scene_lights: &CollectedSceneLights,
) -> [u8; SCENE_LIGHTS_SIZE] {
	let mut data = build_scene_lights(config);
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
	data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
		.copy_from_slice(&(scene_lights.point.len().min(MAX_SCENE_POINT_LIGHTS) as i32).to_le_bytes());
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
	data
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn push_clustered_light(
	lights_bytes: &mut Vec<u8>,
	pos: [f32; 3],
	intensity: f32,
	color: [f32; 3],
	radius: f32,
	dir: [f32; 3],
	cone_inner: f32,
	cull_view_center: [f32; 3],
	cone_outer: f32,
) {
	let words = [
		pos[0],
		pos[1],
		pos[2],
		intensity,
		color[0],
		color[1],
		color[2],
		radius,
		dir[0],
		dir[1],
		dir[2],
		cone_inner,
		cull_view_center[0],
		cull_view_center[1],
		cull_view_center[2],
		cone_outer,
	];
	let mut buf = [0u8; CLUSTERED_LIGHT_STRIDE];
	for (chunk, v) in buf.as_chunks_mut::<4>().0.iter_mut().zip(words) {
		*chunk = v.to_le_bytes();
	}
	lights_bytes.extend_from_slice(&buf);
}

#[inline(never)]
fn invert_mat4(m: &Mat4) -> Option<Mat4> {
	m.try_inverse(0.0)
}

#[inline(never)]
fn camera_inv_proj_and_view(camera: &Camera) -> Option<(Mat4, Mat4)> {
	let proj = camera.get_projection_matrix();
	let inv_proj = invert_mat4(&proj)?;
	Some((inv_proj, camera.get_view_matrix()))
}

#[inline(never)]
fn pack_light_grid_uniforms(
	camera: &Camera,
	inv_proj: &Mat4,
	view: &Mat4,
	target_dims: (u32, u32),
	light_count: u32,
	scene_data: &mut [u8; SCENE_LIGHTS_SIZE],
) -> [u8; 96] {
	let is_ortho = camera.projection() == super::super::CameraProjection::Orthographic;
	let z_near = camera.near().max(1e-3);
	let z_far = camera.far().max(z_near + 1.0);
	let slice_scale = if is_ortho {
		24.0 / (z_far - z_near)
	} else {
		24.0 / (z_far / z_near).log2().max(1e-4)
	};
	let (target_w, target_h) = target_dims;
	let lg_params = [
		z_near,
		slice_scale,
		1.0 / target_w as f32,
		1.0 / target_h as f32,
	];
	for (bytes, val) in scene_data
		[SCENE_LIGHTS_LIGHT_GRID_PARAMS_OFF..SCENE_LIGHTS_LIGHT_GRID_PARAMS_OFF + 16]
		.as_chunks_mut::<4>()
		.0
		.iter_mut()
		.zip(lg_params)
	{
		bytes.copy_from_slice(&val.to_le_bytes());
	}
	let view_z = [-view.m[0][2], -view.m[1][2], -view.m[2][2], -view.m[3][2]];
	for (bytes, val) in scene_data
		[SCENE_LIGHTS_LIGHT_GRID_VIEW_Z_OFF..SCENE_LIGHTS_LIGHT_GRID_VIEW_Z_OFF + 16]
		.as_chunks_mut::<4>()
		.0
		.iter_mut()
		.zip(view_z)
	{
		bytes.copy_from_slice(&val.to_le_bytes());
	}
	let mut push_data = [0u8; 96];
	for (i, &val) in inv_proj.m.iter().flatten().enumerate() {
		push_data[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
	}
	push_data[64..68].copy_from_slice(&z_near.to_le_bytes());
	push_data[68..72].copy_from_slice(&z_far.to_le_bytes());
	push_data[72..76].copy_from_slice(&slice_scale.to_le_bytes());
	push_data[76..80].copy_from_slice(&light_count.to_le_bytes());
	push_data[80..84].copy_from_slice(&u32::from(is_ortho).to_le_bytes());
	push_data
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn build_light_grid_payload(
	camera: &Camera,
	scene_lights: &CollectedSceneLights,
	emissive_candidates: &[EmissiveProxyLight],
	target_dims: (u32, u32),
	scene_data: &mut [u8; SCENE_LIGHTS_SIZE],
) -> Option<Box<SceneLightGridPayload>> {
	if scene_lights.point.is_empty() && scene_lights.spot.is_empty() && emissive_candidates.is_empty()
	{
		return None;
	}
	let (inv_proj, view) = camera_inv_proj_and_view(camera)?;
	let view_point = |p: [f32; 3]| -> [f32; 3] {
		[
			p[0] * view.m[0][0] + p[1] * view.m[1][0] + p[2] * view.m[2][0] + view.m[3][0],
			p[0] * view.m[0][1] + p[1] * view.m[1][1] + p[2] * view.m[2][1] + view.m[3][1],
			p[0] * view.m[0][2] + p[1] * view.m[1][2] + p[2] * view.m[2][2] + view.m[3][2],
		]
	};
	let view_dir = |d: [f32; 3]| -> [f32; 3] {
		let vx = d[0] * view.m[0][0] + d[1] * view.m[1][0] + d[2] * view.m[2][0];
		let vy = d[0] * view.m[0][1] + d[1] * view.m[1][1] + d[2] * view.m[2][1];
		let vz = d[0] * view.m[0][2] + d[1] * view.m[1][2] + d[2] * view.m[2][2];
		let len = (vx * vx + vy * vy + vz * vz).sqrt();
		if len > 1e-6 {
			[vx / len, vy / len, vz / len]
		} else {
			[0.0, 0.0, -1.0]
		}
	};
	let total_cap = (scene_lights.point.len() + scene_lights.spot.len() + emissive_candidates.len())
		.min(MAX_CLUSTERED_LIGHTS);
	let mut lights_bytes = Vec::with_capacity(total_cap * CLUSTERED_LIGHT_STRIDE);
	let mut light_count = 0usize;
	for light in &scene_lights.point {
		if light_count >= MAX_CLUSTERED_LIGHTS {
			break;
		}
		let vp = view_point(light.position);
		push_clustered_light(
			&mut lights_bytes,
			light.position,
			light.intensity,
			light.color,
			light.radius,
			[0.0, -1.0, 0.0],
			2.0,
			vp,
			0.0,
		);
		light_count += 1;
	}
	for light in &scene_lights.spot {
		if light_count >= MAX_CLUSTERED_LIGHTS {
			break;
		}
		let vp = view_point(light.position);
		let vd = view_dir(light.direction);
		let cull_center = if light.radius > 0.0 {
			let cos_o = light.cone_outer_cos;
			let shift = if cos_o > std::f32::consts::FRAC_1_SQRT_2 {
				light.radius / (2.0 * cos_o)
			} else if cos_o > 0.0 {
				light.radius * cos_o
			} else {
				0.0
			};
			[
				vp[0] + vd[0] * shift,
				vp[1] + vd[1] * shift,
				vp[2] + vd[2] * shift,
			]
		} else {
			vp
		};
		push_clustered_light(
			&mut lights_bytes,
			light.position,
			light.intensity,
			light.color,
			light.radius,
			light.direction,
			light.cone_inner_cos,
			cull_center,
			light.cone_outer_cos,
		);
		light_count += 1;
	}
	for light in emissive_candidates {
		if light_count >= MAX_CLUSTERED_LIGHTS {
			break;
		}
		let vp = view_point(light.position);
		push_clustered_light(
			&mut lights_bytes,
			light.position,
			light.intensity,
			light.color,
			light.radius,
			[0.0, -1.0, 0.0],
			2.0,
			vp,
			0.0,
		);
		light_count += 1;
	}
	if light_count == 0 {
		return None;
	}
	let push_data = pack_light_grid_uniforms(
		camera,
		&inv_proj,
		&view,
		target_dims,
		light_count as u32,
		scene_data,
	);
	Some(Box::new(SceneLightGridPayload {
		lights_bytes,
		push_data,
		light_count: light_count as u32,
	}))
}

/// Convert a Vulkan [0 = near, 1 = far] row-vector projection matrix to
/// Reverse-Z [1 = near, 0 = far] (`z_clip' = w_clip - z_clip`) for uniform
/// floating-point depth precision across perspective & orthographic views.
#[inline(never)]
fn reverse_z_projection(mut proj: Mat4) -> Mat4 {
	for row in &mut proj.m {
		row[2] = row[3] - row[2];
	}
	proj
}

#[inline(never)]
fn compute_taa_jitter(
	unjittered_vp: Mat4,
	taa_active: bool,
	frame_idx: u32,
	tw: u32,
	th: u32,
) -> (Mat4, Option<SceneTaaParams>) {
	if !taa_active {
		return (unjittered_vp, None);
	}
	// Zero-mean 8-sample Halton(2, 3) sub-pixel jitter in [-0.43, +0.43] px.
	const HALTON_8: [(f32, f32); 8] = [
		(0.5 - 0.4453125, 1.0 / 3.0 - 0.5),
		(0.25 - 0.4453125, 2.0 / 3.0 - 0.5),
		(0.75 - 0.4453125, 1.0 / 9.0 - 0.5),
		(0.125 - 0.4453125, 4.0 / 9.0 - 0.5),
		(0.625 - 0.4453125, 7.0 / 9.0 - 0.5),
		(0.375 - 0.4453125, 2.0 / 9.0 - 0.5),
		(0.875 - 0.4453125, 5.0 / 9.0 - 0.5),
		(0.0625 - 0.4453125, 8.0 / 9.0 - 0.5),
	];
	let (jx, jy) = HALTON_8[(frame_idx as usize) & 7];
	let dx = jx * (2.0 / tw as f32);
	let dy = jy * (2.0 / th as f32);
	let mut jittered = unjittered_vp;
	for row in &mut jittered.m {
		row[0] += row[3] * dx;
		row[1] += row[3] * dy;
	}
	(
		jittered,
		Some(SceneTaaParams {
			jitter_uv: [jx / tw as f32, jy / th as f32],
			sharpen: true,
		}),
	)
}

#[inline(never)]
fn compute_exposure_scene_fp(
	packed_fp: u64,
	materials: &[PendingMaterial],
	scene_data: &[u8],
	preview: &ScenePreview<'_>,
) -> u64 {
	let mut h: u64 = 0xcbf2_9ce4_8422_2325;
	fn mix(h: &mut u64, v: u64) {
		*h ^= v;
		*h = h.wrapping_mul(0x0100_0000_01b3);
	}
	fn mix_bytes(h: &mut u64, bytes: &[u8]) {
		for chunk in bytes.chunks(8) {
			let mut word = [0u8; 8];
			word[..chunk.len()].copy_from_slice(chunk);
			mix(h, u64::from_le_bytes(word));
		}
	}
	mix(&mut h, packed_fp);
	for mat in materials {
		mix_bytes(&mut h, &mat.material_data);
		for handle in mat.textures.iter().flatten() {
			mix(&mut h, handle.0);
		}
		for image in mat.images.iter().flatten() {
			mix(&mut h, Rc::as_ptr(image) as usize as u64);
		}
		for filter in mat.mip_filters.iter() {
			mix(&mut h, *filter as u64);
		}
	}
	// Exclude camera-dependent and exposure-derived fields so orbiting
	// or GPU eye-adaptation updates never flip `scene_fp` and trigger
	// an oscillating reset back to the analytic estimate.
	let follow_camera = preview.studio.env.studio.follow_camera
		&& preview.studio.env.kind == super::super::EnvironmentLightType::Studio;
	if follow_camera {
		for i in 0..8 {
			let off = i * 32;
			mix_bytes(&mut h, &scene_data[off + 12..off + 28]);
		}
		mix_bytes(&mut h, &scene_data[256..SCENE_LIGHTS_CAMERA_POS_OFF]);
	} else {
		mix_bytes(&mut h, &scene_data[0..SCENE_LIGHTS_CAMERA_POS_OFF]);
	}
	for range in [
		SCENE_LIGHTS_SHADOW_COUNT_OFF..SCENE_LIGHTS_SHADOW_FADES_OFF,
		SCENE_LIGHTS_GROUND_SOFT_OFF..SCENE_LIGHTS_BLOOM_THRESHOLD_OFF,
		SCENE_LIGHTS_INDIRECT_STRENGTH_OFF..SCENE_LIGHTS_VP_OFF,
		SCENE_LIGHTS_GI_GRID_MIN_OFF..SCENE_LIGHTS_DOF_PARAMS_OFF,
		SCENE_LIGHTS_ENV_PARAMS_OFF..SCENE_LIGHTS_ENV_PARAMS_OFF + 12,
		SCENE_LIGHTS_LOBES_OFF..SCENE_LIGHTS_SUN_FLARE_OFF,
		SCENE_LIGHTS_SUN_DISK_OFF..SCENE_LIGHTS_SHADOW_VP_OFF,
		SCENE_LIGHTS_ENV_IBL_OFF..SCENE_LIGHTS_ENV_IBL_OFF + 4,
	] {
		mix_bytes(&mut h, &scene_data[range]);
	}
	let post_fp = preview.post.map_or(0_u64, |c| {
		(c.enabled as u64)
			| (c.tone_mapping as u64) << 1
			| (c.exposure_auto as u64) << 2
			| (c.ambient_occlusion as u64) << 3
			| (c.indirect_lighting as u64) << 4
			| (c.world_gi as u64) << 5
			| (c.ssr as u64) << 6
			| (c.depth_of_field as u64) << 7
			| (c.sun_flare as u64) << 8
			| (c.tone_mapping_mode as u64) << 9
			| (c.msaa_samples as u64) << 12
			| (c.dof_aperture_blades as u64) << 20
			| (c.dof_focus_mode as u64) << 28
			| (c.world_gi_bounces as u64) << 32
			| (c.taa as u64) << 40
	});
	mix(&mut h, post_fp);
	if let Some(c) = preview.post {
		let manual_exposure = if c.exposure_auto { 0.0_f32 } else { c.exposure };
		for v in [
			manual_exposure,
			c.bloom_threshold,
			c.vignette,
			c.chromatic_aberration,
			c.ambient_occlusion_strength,
			c.ambient_occlusion_radius,
			c.ambient_occlusion_softness,
			c.ssr_blur,
			c.dof_focus_distance,
			c.dof_f_stop,
			c.dof_max_blur_px,
		] {
			mix(&mut h, v.to_bits() as u64);
		}
	}
	h
}

#[inline(never)]
fn compute_nodes_fingerprint(node_count: u32, tangents: bool, nodes: &[u8]) -> Option<u64> {
	(node_count > 0).then(|| {
		let mut h: u64 = 0xcbf2_9ce4_8422_2325;
		let mut mix = |v: u64| {
			h ^= v;
			h = h.wrapping_mul(0x0100_0000_01b3);
		};
		mix(u64::from(node_count));
		mix(u64::from(tangents));
		for chunk in nodes.chunks(8) {
			let mut bytes = [0u8; 8];
			bytes[..chunk.len()].copy_from_slice(chunk);
			mix(u64::from_le_bytes(bytes));
		}
		h
	})
}

impl<'runtime> Renderer<'runtime> {
	pub(crate) fn begin_scene(
		&self,
		scene: &Scene,
		camera: &Camera,
		glb: Option<(&SceneModel, SceneDisplayMode)>,
		grid: Option<&SceneGridConfig>,
		preview: ScenePreview<'_>,
	) -> Result<()> {
		self.require_graphics("scene")?;
		camera.validate()?;
		self.state.borrow().free_slot_index()?;
		let standalone;
		let instances;
		let (packed, geometry) = if let Some((asset, _)) = glb {
			asset.prepare_geometry()?
		} else {
			standalone = PackedSceneGeometry::compile(scene, None, None)?;
			instances = standalone.prepare(scene)?;
			(&standalone, &instances)
		};
		let packets = &geometry.packets;
		#[cfg(feature = "viewer")]
		let visible_nodes = preview.selection.visible_nodes;
		let is_packet_visible = |_node_index: usize| -> bool {
			#[cfg(feature = "viewer")]
			{
				visible_nodes.is_none_or(|vis| vis.get(_node_index).copied().unwrap_or(false))
			}
			#[cfg(not(feature = "viewer"))]
			{
				true
			}
		};
		let empty = !packets.iter().any(|p| is_packet_visible(p.node_index));
		if empty && !preview.composite_over_canvas {
			return Err(Error::invalid_argument(
				"render::Renderer begin_frame_scene: compiled scene contains no visible geometry",
			));
		}
		let wireframe = glb.is_some_and(|(_, mode)| mode == SceneDisplayMode::Wireframe);
		let index_multiplier = if wireframe { 2 } else { 1 };
		let backface_culling = self.state.borrow().backface_culling.get();
		if !empty {
			self.validate_mesh_counts(
				packed.vertices.len() / VERTEX_STRIDE,
				packed.index_count as usize,
			)?;
			if wireframe && u64::from(packed.index_count) * 2 > u64::from(self.config.max_index_count) {
				return Err(Error::resource_exhausted(
					"render::Renderer wireframe index count exceeds max_index_count",
				));
			}
		}
		// ── Build material UBO map ─────────────────────────────────────────
		// Map MaterialId (or None) → material UBO slot index (0-based).
		let max_mat = self.config.max_materials_per_scene as usize;
		let mut mat_slot_map: std::collections::HashMap<Option<crate::render::MaterialId>, usize> =
			std::collections::HashMap::new();
		let mut mat_keys: Vec<Option<crate::render::MaterialId>> = Vec::new();
		for packet in packets {
			if !is_packet_visible(packet.node_index) {
				continue;
			}
			let key = packet.packet.material_id;
			if !mat_slot_map.contains_key(&key) {
				let next = mat_slot_map.len();
				if next >= max_mat {
					return Err(Error::resource_exhausted(
						"render::Renderer scene exceeds max_materials_per_scene; increase \
						 RendererConfig::max_materials_per_scene",
					));
				}
				mat_slot_map.insert(key, next);
				mat_keys.push(key);
			}
		}

		// ── Validate all materials are Surface ────────────────────────────
		let rev_proj = reverse_z_projection(camera.get_projection_matrix());
		let unjittered_vp = camera.get_view_matrix() * rev_proj;
		let taa_active = preview.post.is_some_and(|c| c.taa) && !wireframe;
		let (taa_frame_idx, taa_w, taa_h) = if taa_active {
			let st = self.state.borrow();
			let idx = st.taa_history.as_ref().map_or(0, |t| t.frame_index);
			let (w, h) = st
				.slots
				.first()
				.and_then(|s| s.graphics.as_ref())
				.map_or((self.config.width.max(1), self.config.height.max(1)), |g| {
					(g.target.width.max(1), g.target.height.max(1))
				});
			(idx, w, h)
		} else {
			(0, 1, 1)
		};
		let (mvp, taa_params) =
			compute_taa_jitter(unjittered_vp, taa_active, taa_frame_idx, taa_w, taa_h);
		let model = crate::vlm::Mat4::identity();
		let safe_bounds = if empty {
			super::super::Aabb {
				min: crate::vlm::Vec3::default(),
				max: crate::vlm::Vec3::default(),
			}
		} else {
			let mut bounds = geometry.bounds;
			if let Some((glb_scene, _)) = glb
				&& !glb_scene.animation().skins.is_empty()
				&& let Some(skel_bounds) = glb_scene.animation().skeleton_bounds()
			{
				let pad = ((bounds.max - bounds.min).length() * 0.25).max(0.25);
				let pad_v = Vec3 {
					x: pad,
					y: pad,
					z: pad,
				};
				let padded = super::super::Aabb {
					min: skel_bounds.min - pad_v,
					max: skel_bounds.max + pad_v,
				};
				bounds.expand(padded);
			}
			bounds
		};
		let mut scene_mean_luminance = 0.0_f32;
		let scene_lights = collect_scene_lights(scene);
		let mut scene_data = Box::new(if let Some((_, mode)) = glb {
			let (data, mean) = build_glb_lights(
				&self.config,
				camera,
				safe_bounds,
				mode,
				&preview.studio,
				&scene_lights,
			)?;
			scene_mean_luminance = mean;
			data
		} else {
			populate_standalone_scene_lights(&self.config, &scene_lights)
		});
		let environment_image = preview.studio.environment_image();
		let dome_background =
			glb.is_some() && preview.studio.shows_dome() && environment_image.is_some();
		let dome_fill = if dome_background {
			let image_median = preview
				.studio
				.image_dome
				.as_ref()
				.map(|(_, median, _)| *median);
			preview.studio.env.intensity * preview.studio.env.dome_mean_luminance(image_median)
		} else {
			0.0
		};
		let analytic_luminance = scene_mean_luminance.max(dome_fill);
		let metered_luminance = {
			let state = self.state.borrow();
			let frame_mean = state.frame_mean_luminance.get();
			if scene_mean_luminance <= 0.0 {
				// Display-space preview modes do not adapt.
				scene_mean_luminance
			} else if frame_mean > 0.0 && state.meter_dome_fill.get() == dome_fill {
				// Bound eye adaptation to ±4 EV stops around the analytic lighting
				// estimate (like UE's MinEV100/MaxEV100) so a pure-black or
				// specular-only subject cannot send auto-exposure to extreme gain
				// and blow out subsequent frames to solid white.
				frame_mean.clamp(analytic_luminance * 0.0625, analytic_luminance * 16.0)
			} else {
				// Until a matching readback lands, avoid exposing the visible dome
				// as if it were a matte surface reflecting only part of its light.
				analytic_luminance
			}
		};
		let metered_exposure = if metered_luminance.is_finite() && metered_luminance > 0.0 {
			AUTO_EXPOSURE_TARGET / metered_luminance
		} else {
			1.0
		};
		let resolved_exposure = match preview.post {
			Some(config) if !config.exposure_auto => (-config.exposure).exp2(),
			_ => metered_exposure,
		}
		// Keep the reciprocal display-space scales (unlit, clear, bloom
		// threshold) inside fp32/fp16 range for extreme manual stops.
		.clamp(1e-7, 1e7);
		self.state.borrow().resolved_exposure.set(resolved_exposure);
		let eye = camera.position();
		for (bytes, value) in scene_data[SCENE_LIGHTS_CAMERA_POS_OFF..SCENE_LIGHTS_CAMERA_POS_OFF + 12]
			.as_chunks_mut::<4>()
			.0
			.iter_mut()
			.zip([eye.x, eye.y, eye.z])
		{
			bytes.copy_from_slice(&value.to_le_bytes());
		}
		let forward = camera.transform().forward();
		for (bytes, value) in scene_data[SCENE_LIGHTS_CAMERA_FWD_OFF..SCENE_LIGHTS_CAMERA_FWD_OFF + 16]
			.as_chunks_mut::<4>()
			.0
			.iter_mut()
			.zip([forward.x, forward.y, forward.z, 0.0])
		{
			bytes.copy_from_slice(&value.to_le_bytes());
		}
		if camera.projection() == super::super::CameraProjection::Orthographic {
			let view = -camera.transform().forward();
			for (bytes, value) in scene_data
				[SCENE_LIGHTS_ORTHO_VIEW_OFF..SCENE_LIGHTS_ORTHO_VIEW_OFF + 16]
				.as_chunks_mut::<4>()
				.0
				.iter_mut()
				.zip([view.x, view.y, view.z, 1.0_f32])
			{
				bytes.copy_from_slice(&value.to_le_bytes());
			}
		}
		let grid = grid
			.map(|config| build_scene_grid_push(&mvp, config, safe_bounds))
			.transpose()?;

		struct GiPacketSurface {
			index_start: u32,
			index_count: u32,
			world: Mat4,
			albedo: [f32; 3],
			emission: [f32; 3],
			double_sided: bool,
		}
		let use_all_lights =
			glb.is_some_and(|(_, mode)| mode.is_lit() && effective_use_all_lights(mode, &preview.studio));
		let emission_luminance = if glb.is_some_and(|(_, mode)| mode.is_pbr()) {
			IMPORTED_EMISSION_LUMINANCE
		} else {
			1.0
		};
		let collect_emissive_lights = use_all_lights && preview.studio.emissive_lights;
		let world_gi_enabled = !wireframe
			&& !empty
			&& preview
				.post
				.is_some_and(|config| config.world_gi && config.world_gi_strength > 0.0)
			&& glb.is_none_or(|(_, mode)| mode.is_pbr());
		let ssr_enabled = !wireframe
			&& !empty
			&& preview
				.post
				.is_some_and(|config| config.ssr && config.ssr_strength > 0.0)
			&& glb.is_none_or(|(_, mode)| mode == SceneDisplayMode::Rendered);
		let dof_enabled = !wireframe
			&& !empty
			&& camera.projection() == super::super::CameraProjection::Perspective
			&& preview
				.post
				.is_some_and(|config| config.depth_of_field && config.dof_max_blur_px > 0.0);
		let scene_radius = (safe_bounds.extent().length() * 0.5).max(0.05);
		let mut emissive_candidates: Vec<EmissiveProxyLight> = Vec::new();
		let mut gi_packets: Vec<GiPacketSurface> = if world_gi_enabled {
			Vec::with_capacity(packets.len())
		} else {
			Vec::new()
		};
		// Prepare each unique material once (O(M)) instead of repeating
		// validation, texture lookups, and UBO serialization per draw.
		struct ResolvedMaterialInfo {
			emission: [f32; 3],
			gi_albedo: [f32; 3],
			double_sided: bool,
			alpha_masked: bool,
			is_blend: bool,
			refracts: bool,
			uses_volume_depth: bool,
			split_transmission_faces: bool,
		}
		let material_by_id: HashMap<crate::render::MaterialId, &super::super::Material> = scene
			.materials
			.iter()
			.map(|entry| (entry.id, &entry.data))
			.collect();
		let fast_transmission = glb.is_some_and(|(_, mode)| mode.uses_camera_light());
		let full_transmission = glb.is_none_or(|(_, mode)| mode == SceneDisplayMode::Rendered);
		let mut materials: Vec<PendingMaterial> = Vec::with_capacity(mat_keys.len());
		let mut material_infos: Vec<ResolvedMaterialInfo> = Vec::with_capacity(mat_keys.len());
		for key in mat_keys {
			let material = key.and_then(|id| material_by_id.get(&id).copied());
			let mut surface = match material {
				Some(super::super::Material::Surface(m)) => {
					m.validate()?;
					m.clone()
				}
				Some(_) => {
					return Err(Error::invalid_argument(
						"render::Renderer scene path requires Surface materials; \
						 FlatColor and Unlit are not supported in begin_frame_scene",
					));
				}
				None if glb.is_some() => SurfaceMaterial {
					base_color: [1.0; 3],
					..SurfaceMaterial::default()
				},
				None => SurfaceMaterial::default(),
			};
			let transmission = if !surface.unlit && (fast_transmission || full_transmission) {
				surface.transmission_weight
			} else {
				0.0
			};
			let refracts = full_transmission && transmission > 0.0;
			let uses_volume_depth = refracts && surface.transmission_thickness > 0.0;
			let imported = glb.and_then(|(asset, _)| {
				key.and_then(|id| {
					id.0
						.checked_sub(1)
						.and_then(|i| asset.materials.get(i as usize).copied())
				})
			});
			let emission_scale = surface.emission_scale * emission_luminance;
			let emission =
				if surface.emission_scale > 0.0 && (collect_emissive_lights || world_gi_enabled) {
					let tex_mean = glb
						.and_then(|(asset, _)| {
							imported
								.and_then(|m| m.maps[3])
								.map(|id| asset.image_mean_linear(id))
						})
						.unwrap_or([1.0, 1.0, 1.0]);
					std::array::from_fn(|ch| {
						(surface.emission_color[ch] * tex_mean[ch] * emission_scale).max(0.0)
					})
				} else {
					[0.0; 3]
				};
			if !surface.unlit {
				surface.emission_scale = emission_scale;
			}
			// The editable `SurfaceMaterial` copy is authoritative: it carries
			// authored `doubleSided` at import plus viewer "Two Sided" edits.
			// `imported` only covers buckets with no scene material record.
			let double_sided = if material.is_some() {
				surface.double_sided
			} else {
				imported.is_some_and(|material| material.double_sided)
			};
			let split_transmission_faces =
				refracts && !uses_volume_depth && (glb.is_none() || double_sided);
			let mut coat_normal_scale = 1.0;
			let mut images = std::array::from_fn(|_| None);
			let mut mip_filters = [MaterialMipFilter::Base; 10];
			let mut inspection_mode = if wireframe {
				0
			} else {
				match surface.alpha_mode {
					super::super::AlphaMode::Opaque => 0,
					super::super::AlphaMode::AlphaTest => 1 << 10,
					super::super::AlphaMode::Blend => 1 << 11,
				}
			};
			let mut occlusion_strength = 1.0;
			let textures = match glb {
				Some((asset, mode)) => {
					inspection_mode |= mode as u32;
					let material = imported;
					if let Some(material) = material {
						mip_filters = material.mip_filters;
						inspection_mode |= material.uv1_mask;
					}
					if !double_sided {
						inspection_mode |= 1 << 8;
					}
					if matches!(
						mode,
						SceneDisplayMode::BaseColor | SceneDisplayMode::Textured | SceneDisplayMode::Rendered
					) || (!wireframe && surface.alpha_mode != super::super::AlphaMode::Opaque)
					{
						images[0] = surface
							.base_color_texture
							.and_then(|handle| asset.sampled_image(handle.0 as usize - 1, true));
					}
					if let Some(material) = material.filter(|_| mode.is_pbr()) {
						for (index, image) in material.maps.into_iter().enumerate() {
							images[index + 1] = image.and_then(|id| asset.sampled_image(id, index == 3));
						}
						// The graph-folded surface owns all editable texture
						// slots — a disconnect must drop the image on the GPU
						// immediately instead of falling back to the frozen
						// import table.
						images[1] = surface
							.orm_texture
							.and_then(|h| asset.sampled_image(h.0 as usize - 1, false));
						images[2] = surface
							.normal_texture
							.and_then(|h| asset.sampled_image(h.0 as usize - 1, false));
						images[3] = surface
							.occlusion_texture
							.and_then(|h| asset.sampled_image(h.0 as usize - 1, false));
						images[4] = surface
							.emission_texture
							.and_then(|h| asset.sampled_image(h.0 as usize - 1, true));
						images[5] = surface
							.transmission_texture
							.and_then(|h| asset.sampled_image(h.0 as usize - 1, false));
						images[6] = surface
							.coat_weight_texture
							.and_then(|h| asset.sampled_image(h.0 as usize - 1, false));
						images[7] = surface
							.coat_roughness_texture
							.and_then(|h| asset.sampled_image(h.0 as usize - 1, false));
						images[8] = surface
							.coat_normal_texture
							.and_then(|h| asset.sampled_image(h.0 as usize - 1, false));
						images[9] = surface
							.thickness_texture
							.and_then(|h| asset.sampled_image(h.0 as usize - 1, false));
						occlusion_strength = material.occlusion_strength;
						if material.authored_volume {
							inspection_mode |= 1 << 13;
						}
						if images[8].is_some() {
							inspection_mode |= 1 << 12;
							coat_normal_scale = material.coat_normal_scale;
						}
						if images[2].is_some() {
							inspection_mode |= 1 << 9;
							if material.flip_normal_y {
								inspection_mode |= 1 << 14;
							}
						}
					}
					if mode == SceneDisplayMode::Shaded && transmission > 0.0 {
						// Only the transmission mask is needed for sorted alpha preview.
						images[5] = material
							.and_then(|m| m.maps[4])
							.and_then(|id| asset.sampled_image(id, false));
					}
					if let Some(shader) = &surface.shader {
						for (k, entry) in shader.textures.iter().enumerate() {
							if let Some(tex) = entry
								&& let Some(idx) = tex.handle.0.checked_sub(1)
							{
								images[10 + k] = asset
									.sampled_image(idx as usize, tex.srgb)
									.or_else(|| asset.sampled_image(idx as usize, !tex.srgb));
							}
						}
					}
					[None; 3]
				}
				None => [
					surface.base_color_texture,
					surface.orm_texture,
					surface.normal_texture,
				],
			};
			let is_blend =
				!wireframe && (surface.alpha_mode == super::super::AlphaMode::Blend || transmission > 0.0);
			let gi_albedo = if world_gi_enabled && !is_blend {
				let base_tex_mean = glb
					.and_then(|(asset, _)| {
						surface
							.base_color_texture
							.map(|handle| asset.image_mean_linear(handle.0 as usize - 1))
					})
					.unwrap_or([1.0, 1.0, 1.0]);
				let orm_metal_mean = glb
					.and_then(|(asset, _)| {
						imported
							.and_then(|m| m.maps[0])
							.map(|id| asset.image_mean_unorm(id)[2])
					})
					.unwrap_or(1.0);
				let trans_tex_mean = glb
					.and_then(|(asset, _)| {
						imported
							.and_then(|m| m.maps[4])
							.map(|id| asset.image_mean_unorm(id)[0])
					})
					.unwrap_or(1.0);
				let effective_metalness = (surface.metalness * orm_metal_mean).clamp(0.0, 1.0);
				let effective_transmission = (transmission * trans_tex_mean).clamp(0.0, 1.0);
				let diffuse_scale = (1.0 - effective_metalness) * (1.0 - effective_transmission);
				[
					(surface.base_color[0] * base_tex_mean[0] * diffuse_scale).clamp(0.0, 1.0),
					(surface.base_color[1] * base_tex_mean[1] * diffuse_scale).clamp(0.0, 1.0),
					(surface.base_color[2] * base_tex_mean[2] * diffuse_scale).clamp(0.0, 1.0),
				]
			} else {
				[0.0; 3]
			};
			materials.push(PendingMaterial {
				material_data: build_material_params(
					&surface,
					inspection_mode,
					occlusion_strength,
					transmission,
					coat_normal_scale,
				),
				textures,
				images,
				mip_filters,
				shader: surface.shader.clone(),
			});
			material_infos.push(ResolvedMaterialInfo {
				emission,
				gi_albedo,
				double_sided,
				alpha_masked: surface.alpha_mode == super::super::AlphaMode::AlphaTest,
				is_blend,
				refracts,
				uses_volume_depth,
				split_transmission_faces,
			});
		}

		let mut draws: Vec<PendingDraw> = Vec::with_capacity(packets.len());
		let forward = camera.transform().forward();
		let frustum = extract_frustum_planes(&unjittered_vp);
		for (draw, meta) in packets.iter().zip(&geometry.packet_meta) {
			if !is_packet_visible(draw.node_index) {
				continue;
			}
			let center = &meta.center;
			let packet = &draw.packet;
			let mat_index = mat_slot_map[&packet.material_id];
			let info = &material_infos[mat_index];
			if collect_emissive_lights {
				let emission = info.emission;
				let peak = emission[0].max(emission[1]).max(emission[2]);
				if peak > 1e-5 && peak.is_finite() {
					let luma = 0.2126 * emission[0] + 0.7152 * emission[1] + 0.0722 * emission[2];
					let flux = luma * meta.area.max(1e-6);
					let light_pos = meta.centroid + meta.mean_normal * (meta.radius * 0.08);
					let light_radius = (meta.radius * 5.0 + scene_radius * 0.9).max(scene_radius * 0.25);
					let effective_area = meta.area.clamp(
						scene_radius * scene_radius * 0.005,
						scene_radius * scene_radius * 2.0,
					);
					let intensity = (peak * effective_area * 1.25)
						.min(light_radius * light_radius * 8.0 * emission_luminance);
					if light_pos.is_finite() && intensity.is_finite() && light_radius.is_finite() {
						emissive_candidates.push(EmissiveProxyLight {
							flux,
							position: [light_pos.x, light_pos.y, light_pos.z],
							intensity,
							color: emission.map(|channel| channel / peak),
							radius: light_radius,
						});
					}
				}
			}
			#[cfg(feature = "viewer")]
			let highlight_bits = {
				let mut bits = 0u32;
				if preview.selection.hovered.contains(&draw.node_index) {
					bits |= 1;
				}
				if preview.selection.selected.contains(&draw.node_index) {
					bits |= 2;
				}
				if preview.selection.primary.contains(&draw.node_index) {
					bits |= 4;
				}
				bits
			};
			#[cfg(not(feature = "viewer"))]
			let highlight_bits = 0u32;
			if world_gi_enabled && !info.is_blend {
				gi_packets.push(GiPacketSurface {
					index_start: packet.index_start,
					index_count: packet.index_count,
					world: draw.world,
					albedo: info.gi_albedo,
					emission: info.emission,
					double_sided: info.double_sided,
				});
			}
			let is_skinned_draw = packed.is_skinned_mesh(scene.nodes[draw.node_index].mesh);
			let camera_visible =
				is_skinned_draw || sphere_in_frustum(&frustum, *center, meta.radius * 1.005);
			let mut push_data = build_surface_push(&mvp, &draw.world_to_mesh);
			let mat_index_u32 = u32::try_from(mat_index)
				.map_err(|_| Error::out_of_range("scene material index exceeds u32"))?;
			push_data[120..124].copy_from_slice(&mat_index_u32.to_le_bytes());
			draws.push(PendingDraw {
				index_start: if wireframe {
					(packet.index_start % packed.index_count) * index_multiplier
				} else {
					packet.index_start
				},
				index_count: packet.index_count * index_multiplier,
				instance: u32::try_from(draw.node_index)
					.map_err(|_| Error::out_of_range("scene instance index exceeds u32"))?,
				view_depth: (*center - camera.position()).dot(forward),
				push_data,
				mat_index,
				is_blend: info.is_blend,
				refracts: info.refracts,
				uses_volume_depth: info.uses_volume_depth,
				split_transmission_faces: info.split_transmission_faces,
				cull_back: backface_culling
					&& !wireframe
					&& !info.is_blend
					&& glb.is_some()
					&& !info.double_sided,
				is_alpha_masked: info.alpha_masked,
				camera_visible,
				highlight_bits,
				local_center: draw.local_center,
				local_radius: draw.local_radius,
				is_skinned: is_skinned_draw,
			});
		}

		// Record authored point-light count before appending emissive proxies so
		// World GI traces authored punctual lights without double-counting
		// emissive mesh surfaces (already emitted directly by GI triangles).
		let authored_point_count = i32::from_le_bytes(
			scene_data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
				.try_into()
				.unwrap(),
		)
		.clamp(0, MAX_SCENE_POINT_LIGHTS as i32) as usize;
		if !emissive_candidates.is_empty() {
			emissive_candidates.sort_by(|a, b| b.flux.total_cmp(&a.flux));
			let authored = authored_point_count;
			let count = emissive_candidates
				.len()
				.min(MAX_SCENE_POINT_LIGHTS.saturating_sub(authored));
			for (idx, light) in emissive_candidates.iter().take(count).enumerate() {
				let base = SCENE_LIGHTS_POINT_OFF + (authored + idx) * 32;
				for (i, val) in [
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
					let off = base + i * 4;
					scene_data[off..off + 4].copy_from_slice(&val.to_le_bytes());
				}
			}
			scene_data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
				.copy_from_slice(&((authored + count) as i32).to_le_bytes());
		}

		// Wave 3B: Pack all local lights (point + spot + emissive proxies, up to 512)
		// for Clustered 3D Froxel culling (`scene_light_grid.comp.slang`).
		let light_grid_payload = if glb.is_none() || use_all_lights {
			let target_dims = {
				let st = self.state.borrow();
				st.slots[0]
					.graphics
					.as_ref()
					.map_or((self.config.width.max(1), self.config.height.max(1)), |g| {
						(g.target.width.max(1), g.target.height.max(1))
					})
			};
			build_light_grid_payload(
				camera,
				&scene_lights,
				&emissive_candidates,
				target_dims,
				scene_data.as_mut(),
			)
		} else {
			None
		};

		draws.sort_by(|a, b| {
			a.is_blend.cmp(&b.is_blend).then_with(|| {
				if a.is_blend {
					// Back-to-front for alpha blending.
					b.view_depth.total_cmp(&a.view_depth)
				} else {
					// Front-to-back for Early-Z rejection on heavy PBR fragments,
					// breaking ties by material index to minimize descriptor rebinds.
					a.view_depth
						.total_cmp(&b.view_depth)
						.then_with(|| a.mat_index.cmp(&b.mat_index))
				}
			})
		});

		let glb_blend = glb.is_some()
			&& draws
				.iter()
				.any(|draw| draw.is_blend && draw.camera_visible);
		let refractive = draws
			.iter()
			.any(|draw| draw.refracts && draw.camera_visible);
		// Clamp the requested count to the device-supported mask; an
		// unsupported count falls back to the best supported.
		let msaa_samples = preview.post.and_then(|config| {
			self
				.state
				.borrow()
				.scene_multisample
				.as_ref()
				.and_then(|msaa| msaa.pick(config.msaa_samples))
		});
		let multisampled = msaa_samples.is_some();
		let shadows_allowed = glb.is_some_and(|(_, mode)| {
			mode == SceneDisplayMode::Rendered
				|| (mode.uses_camera_light() && preview.studio.shadows_in_preview)
		});
		let key_lit = if use_all_lights {
			match preview.studio.env.kind {
				super::super::EnvironmentLightType::Studio => preview.studio.env.studio.key > 0.0,
				// A sun at or below the horizon owns no shadow map.
				super::super::EnvironmentLightType::Physical => {
					preview.studio.env.physical.sun_elevation_degrees > 0.0
						&& preview.studio.env.physical.sun_intensity > 0.0
				}
				super::super::EnvironmentLightType::Image => true,
			}
		} else {
			true
		};
		let shadow_direction = shadow_key_direction(camera, &preview.studio, use_all_lights);
		let tile_size = preview.studio.shadow_map_resolution.tile_size();
		let shadows = if shadows_allowed
			&& preview.studio.shadows
			&& key_lit
			&& draws.iter().any(|draw| !draw.is_blend)
		{
			shadow_cascade::fit(camera, safe_bounds, shadow_direction, tile_size)
		} else {
			None
		};
		let shadow_layout = shadows.as_ref().map(|shadows| SceneShadowLayout {
			tile_size,
			count: shadows.count,
		});
		if let Some(layout) = shadow_layout
			&& layout.extent() > self.max_shadow_extent
		{
			return Err(Error::missing_capability(format!(
				"{}x{} shadow atlas exceeds the device limit of {} texels per side",
				layout.extent(),
				layout.extent(),
				self.max_shadow_extent,
			)));
		}
		if let Some(shadows) = shadows {
			scene_data[SCENE_LIGHTS_SHADOW_COUNT_OFF..SCENE_LIGHTS_SHADOW_COUNT_OFF + 4]
				.copy_from_slice(&(shadows.count as i32).to_le_bytes());
			let forward = camera.transform().forward();
			for (bytes, value) in scene_data[SCENE_LIGHTS_SHADOW_FADES_OFF..][..64]
				.as_chunks_mut::<4>()
				.0
				.iter_mut()
				.zip(
					shadows
						.fade_starts
						.into_iter()
						.chain(shadows.fade_ends)
						.chain(shadows.depth_per_texel)
						.chain([forward.x, forward.y, forward.z, 0.0]),
				) {
				*bytes = value.to_le_bytes();
			}
			for (bytes, projection) in scene_data[SCENE_LIGHTS_SHADOW_VP_OFF..]
				.as_chunks_mut::<64>()
				.0
				.iter_mut()
				.zip(shadows.projections)
				.take(shadows.count)
			{
				bytes.copy_from_slice(&build_surface_push(&projection, &model)[..64]);
			}
		}
		let transparent_clear = self.config.clear_color.to_array() == [0.0; 4];
		let ground = (shadow_layout.is_some()
			&& preview.composite_over_canvas
			&& preview.studio.ground_shadows
			&& transparent_clear
			&& shadow_direction.y > 0.0
			&& camera.position().y > safe_bounds.min.y)
			.then_some(safe_bounds);
		if ground.is_some() {
			scene_data[SCENE_LIGHTS_GROUND_SOFT_OFF..SCENE_LIGHTS_GROUND_SOFT_OFF + 4]
				.copy_from_slice(&preview.studio.ground_shadow_softness.to_le_bytes());
		}
		let selection_outline = draws
			.iter()
			.any(|draw| draw.camera_visible && draw.highlight_bits != 0);
		let environment = environment_image
			.filter(|_| dome_background || use_all_lights)
			.cloned();
		self.state.borrow().frame_dome_fill.set(dome_fill);
		// Split-sum IBL: the BRDF LUT bakes once; the dome GGX prefilter +
		// SH9 projection re-run only when the dome image Rc itself changed.
		let env_ibl = match environment.as_ref() {
			Some(dome) => Some(self.ensure_env_ibl(dome)?),
			None => None,
		};
		scene_data[SCENE_LIGHTS_ENV_IBL_OFF..SCENE_LIGHTS_ENV_IBL_OFF + 4]
			.copy_from_slice(&(env_ibl.is_some() as i32 as f32).to_le_bytes());
		let mut sun_flare_xy: Option<[f32; 3]> = None;
		if environment.is_some()
			&& preview
				.post
				.is_some_and(|post| post.enabled && post.sun_flare)
			&& let Some(flare) = sun_flare_parameters(&preview.studio, camera, &mvp)
		{
			if flare[3] > 0.0 {
				sun_flare_xy = Some([flare[0], flare[1], flare[2]]);
			}
			for (bytes, value) in scene_data[SCENE_LIGHTS_SUN_FLARE_OFF..]
				.as_chunks_mut::<4>()
				.0
				.iter_mut()
				.zip(flare)
			{
				bytes.copy_from_slice(&value.to_le_bytes());
			}
		}
		// Merge ground grid directly into SceneLights + ScenePost resolve so we
		// skip the redundant second fullscreen grid render pass and depth layout flip.
		let merged_grid = if let Some(ref grid_push) = grid {
			scene_data[SCENE_LIGHTS_GRID_PARAMS_OFF..SCENE_LIGHTS_GRID_PARAMS_OFF + 48]
				.copy_from_slice(&grid_push[64..112]);
			scene_data[SCENE_LIGHTS_GRID_ORIGIN_OFF + 12..SCENE_LIGHTS_GRID_ORIGIN_OFF + 16]
				.copy_from_slice(&1.0_f32.to_le_bytes());
			true
		} else {
			false
		};
		let gpu_exposure = preview.post.is_none_or(|c| c.exposure_auto) && scene_mean_luminance > 0.0;
		let premultiplied_scene = glb_blend || refractive || multisampled;
		let post = build_post_push(
			&preview,
			&rev_proj,
			&mvp,
			ground,
			PostPushFlags {
				premultiplied: premultiplied_scene,
				transparent_clear,
				selection_outline,
				ssr_enabled,
				dof_enabled,
				dome_background,
				gpu_exposure,
				sun_occ_buffer: sun_flare_xy.is_some(),
				merged_grid,
			},
			resolved_exposure,
		)?;
		let post_compute_params = {
			let proj_m = rev_proj.m;
			let mut inv_vp = [0u8; 64];
			inv_vp.copy_from_slice(&post[48..112]);
			let (do_bloom, bloom_threshold, do_ao, do_gi, ao_radius, ao_softness) = match preview.post {
				Some(c) => (
					c.enabled && c.bloom > 0.0,
					c.bloom_threshold / resolved_exposure,
					c.ambient_occlusion && c.ambient_occlusion_strength > 0.0,
					c.indirect_lighting && c.indirect_strength > 0.0,
					c.ambient_occlusion_radius,
					c.ambient_occlusion_softness,
				),
				None => (false, 1.0, false, false, 1.0, 0.0),
			};
			Box::new(ScenePostComputeParams {
				do_bloom,
				bloom_threshold,
				do_ao,
				do_gi,
				ao_radius,
				ao_softness,
				do_ssr: ssr_enabled,
				do_dof: dof_enabled,
				sun_flare_xy,
				premultiplied: premultiplied_scene,
				gpu_exposure,
				pc_exposure: resolved_exposure,
				proj: [
					proj_m[0][0],
					proj_m[1][1],
					proj_m[2][2],
					proj_m[3][2],
					proj_m[2][3],
					proj_m[3][3],
					proj_m[3][0],
					proj_m[3][1],
				],
				inv_vp,
			})
		};
		// Pack camera view-projection for SSR ray projection.
		for (out, value) in scene_data[SCENE_LIGHTS_VP_OFF..SCENE_LIGHTS_VP_OFF + 64]
			.as_chunks_mut::<4>()
			.0
			.iter_mut()
			.zip(mvp.m.iter().flatten())
		{
			*out = value.to_le_bytes();
		}
		// Unlit preview stays display-referred under exposure.
		scene_data[SCENE_LIGHTS_ENV_PARAMS_OFF + 12..SCENE_LIGHTS_ENV_PARAMS_OFF + 16]
			.copy_from_slice(&(1.0_f32 / resolved_exposure).to_le_bytes());
		if let Some(config) = preview.post {
			scene_data[SCENE_LIGHTS_TONEMAP_STRENGTH_OFF..SCENE_LIGHTS_TONEMAP_STRENGTH_OFF + 4]
				.copy_from_slice(&config.tone_mapping_strength.to_le_bytes());
			scene_data[SCENE_LIGHTS_AO_SOFT_OFF..SCENE_LIGHTS_AO_SOFT_OFF + 4]
				.copy_from_slice(&config.ambient_occlusion_softness.to_le_bytes());
			scene_data[SCENE_LIGHTS_BLOOM_STRENGTH_OFF..SCENE_LIGHTS_BLOOM_STRENGTH_OFF + 4]
				.copy_from_slice(&config.bloom.to_le_bytes());
			// The threshold is authored in display units: convert back to HDR
			// radiance by undoing the auto-exposure factor.
			scene_data[SCENE_LIGHTS_BLOOM_THRESHOLD_OFF..SCENE_LIGHTS_BLOOM_THRESHOLD_OFF + 4]
				.copy_from_slice(&(config.bloom_threshold / resolved_exposure).to_le_bytes());
			scene_data[SCENE_LIGHTS_INDIRECT_STRENGTH_OFF..SCENE_LIGHTS_INDIRECT_STRENGTH_OFF + 4]
				.copy_from_slice(&config.indirect_strength.to_le_bytes());
			scene_data[SCENE_LIGHTS_INDIRECT_RADIUS_OFF..SCENE_LIGHTS_INDIRECT_RADIUS_OFF + 4]
				.copy_from_slice(&config.indirect_radius.to_le_bytes());
			let ssr_strength = if ssr_enabled {
				config.ssr_strength
			} else {
				0.0
			};
			scene_data[SCENE_LIGHTS_SSR_STRENGTH_OFF..SCENE_LIGHTS_SSR_STRENGTH_OFF + 4]
				.copy_from_slice(&ssr_strength.to_le_bytes());
			let ssr_max_dist = (scene_radius * 3.5).max(2.0);
			for (index, value) in [
				config.ssr_max_roughness,
				ssr_max_dist,
				1.0_f32,
				config.ssr_blur,
			]
			.into_iter()
			.enumerate()
			{
				let off = SCENE_LIGHTS_SSR_PARAMS_OFF + index * 4;
				scene_data[off..off + 4].copy_from_slice(&value.to_le_bytes());
			}
			let dof_focus = match config.dof_focus_mode {
				DepthOfFieldFocusMode::Aim => camera.aim_distance().max(camera.near().max(1.0e-3)),
				DepthOfFieldFocusMode::Manual => config.dof_focus_distance.max(1.0e-3),
			};
			let focal_m = camera.focal_length_mm() * 1.0e-3;
			let sensor_h_m = camera.sensor_height_mm() * 1.0e-3;
			let denom = config.dof_f_stop * (dof_focus - focal_m).max(focal_m * 0.5) * sensor_h_m;
			let coc_ndc_h = (focal_m * focal_m) / denom.max(1.0e-9);
			let coc_scale_px = if dof_enabled {
				0.5 * self.config.height as f32 * coc_ndc_h
			} else {
				0.0
			};
			for (index, value) in [
				dof_focus,
				coc_scale_px,
				config.dof_max_blur_px,
				config.dof_aperture_blades as f32,
			]
			.into_iter()
			.enumerate()
			{
				let off = SCENE_LIGHTS_DOF_PARAMS_OFF + index * 4;
				scene_data[off..off + 4].copy_from_slice(&value.to_le_bytes());
			}
		}

		// ── Tier 3 World-Space GI probe volume (cached by scene/lighting fingerprint) ──
		let gi_atlas = if world_gi_enabled && !gi_packets.is_empty() {
			let dir_count = i32::from_le_bytes(
				scene_data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
					.try_into()
					.unwrap(),
			)
			.clamp(0, 8) as usize;
			let mut dir_lights = Vec::with_capacity(dir_count);
			for i in 0..dir_count {
				let off = i * 32;
				let raw_dir = [
					f32::from_le_bytes(scene_data[off..off + 4].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 4..off + 8].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 8..off + 12].try_into().unwrap()),
				];
				let intensity = f32::from_le_bytes(scene_data[off + 12..off + 16].try_into().unwrap());
				let color = [
					f32::from_le_bytes(scene_data[off + 16..off + 20].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 20..off + 24].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 24..off + 28].try_into().unwrap()),
				];
				let len =
					(raw_dir[0] * raw_dir[0] + raw_dir[1] * raw_dir[1] + raw_dir[2] * raw_dir[2]).sqrt();
				if len > 1e-5 && intensity > 0.0 {
					dir_lights.push(super::gi::GiDirectionalLight {
						direction: [raw_dir[0] / len, raw_dir[1] / len, raw_dir[2] / len],
						color,
						intensity,
					});
				}
			}
			let mut point_lights = Vec::with_capacity(authored_point_count);
			for i in 0..authored_point_count {
				let off = SCENE_LIGHTS_POINT_OFF + i * 32;
				let position = [
					f32::from_le_bytes(scene_data[off..off + 4].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 4..off + 8].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 8..off + 12].try_into().unwrap()),
				];
				let intensity = f32::from_le_bytes(scene_data[off + 12..off + 16].try_into().unwrap());
				let color = [
					f32::from_le_bytes(scene_data[off + 16..off + 20].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 20..off + 24].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 24..off + 28].try_into().unwrap()),
				];
				let radius = f32::from_le_bytes(scene_data[off + 28..off + 32].try_into().unwrap());
				if intensity > 0.0 && intensity.is_finite() {
					point_lights.push(super::gi::GiPointLight {
						position,
						color,
						intensity,
						radius,
					});
				}
			}
			let spot_count = i32::from_le_bytes(
				scene_data[SCENE_LIGHTS_SPOT_COUNT_OFF..SCENE_LIGHTS_SPOT_COUNT_OFF + 4]
					.try_into()
					.unwrap(),
			)
			.clamp(0, MAX_SCENE_SPOT_LIGHTS as i32) as usize;
			let mut spot_lights = Vec::with_capacity(spot_count);
			for i in 0..spot_count {
				let off = SCENE_LIGHTS_SPOT_OFF + i * 64;
				let position = [
					f32::from_le_bytes(scene_data[off..off + 4].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 4..off + 8].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 8..off + 12].try_into().unwrap()),
				];
				let intensity = f32::from_le_bytes(scene_data[off + 12..off + 16].try_into().unwrap());
				let color = [
					f32::from_le_bytes(scene_data[off + 16..off + 20].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 20..off + 24].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 24..off + 28].try_into().unwrap()),
				];
				let radius = f32::from_le_bytes(scene_data[off + 28..off + 32].try_into().unwrap());
				let raw_dir = [
					f32::from_le_bytes(scene_data[off + 32..off + 36].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 36..off + 40].try_into().unwrap()),
					f32::from_le_bytes(scene_data[off + 40..off + 44].try_into().unwrap()),
				];
				let cone_inner_cos = f32::from_le_bytes(scene_data[off + 44..off + 48].try_into().unwrap());
				let cone_outer_cos = f32::from_le_bytes(scene_data[off + 48..off + 52].try_into().unwrap());
				let len =
					(raw_dir[0] * raw_dir[0] + raw_dir[1] * raw_dir[1] + raw_dir[2] * raw_dir[2]).sqrt();
				if len > 1e-5 && intensity > 0.0 && intensity.is_finite() {
					spot_lights.push(super::gi::GiSpotLight {
						position,
						color,
						intensity,
						radius,
						direction: [raw_dir[0] / len, raw_dir[1] / len, raw_dir[2] / len],
						cone_inner_cos,
						cone_outer_cos,
					});
				}
			}
			let use_ibl = i32::from_le_bytes(
				scene_data[SCENE_LIGHTS_USE_IBL_OFF..SCENE_LIGHTS_USE_IBL_OFF + 4]
					.try_into()
					.unwrap(),
			) != 0;
			let ambient_scale = f32::from_le_bytes(
				scene_data[SCENE_LIGHTS_AMBIENT_SCALE_OFF..SCENE_LIGHTS_AMBIENT_SCALE_OFF + 4]
					.try_into()
					.unwrap(),
			);
			let gi_ambient = ambient_scale.max(0.0);
			let gi_bounces = preview.post.map_or(2, |c| c.world_gi_bounces.clamp(1, 4));
			let gi_diffuse_boost = preview
				.post
				.map_or(1.0, |c| c.world_gi_diffuse_boost.clamp(0.5, 4.0));
			let gi_sky_occlusion = preview
				.post
				.map_or(1.0, |c| c.world_gi_sky_occlusion.clamp(0.0, 1.0));
			let gi_quality = preview
				.post
				.map_or(1.0, |c| c.world_gi_quality.clamp(0.5, 2.0));

			// Compute studio lobe directions once (lightweight) so we can hash
			// environment parameters BEFORE rasterizing any CPU dome map.
			let studio_lobe_dirs = if glb.is_some()
				&& use_ibl
				&& preview.studio.env.kind == super::super::EnvironmentLightType::Studio
			{
				Some([5usize, 6, 7].map(|slot| {
					let off = slot * 32;
					let raw = [
						f32::from_le_bytes(scene_data[off..off + 4].try_into().unwrap()),
						f32::from_le_bytes(scene_data[off + 4..off + 8].try_into().unwrap()),
						f32::from_le_bytes(scene_data[off + 8..off + 12].try_into().unwrap()),
					];
					if preview.studio.env.studio.follow_camera {
						raw.map(|c| (c * 12.0).round() / 12.0)
					} else {
						raw
					}
				}))
			} else {
				None
			};

			// Split geometry+material fingerprint (drives cached GPU BVH upload)
			// from full lighting/settings fingerprint (drives GPU probe re-bake).
			let mut geom_fp: u64 = 0xcbf2_9ce4_8422_2325;
			let mix_into = |h: &mut u64, v: u64| {
				*h ^= v;
				*h = h.wrapping_mul(0x0100_0000_01b3);
			};
			mix_into(&mut geom_fp, packed.fingerprint());
			for v in [
				safe_bounds.min.x,
				safe_bounds.min.y,
				safe_bounds.min.z,
				safe_bounds.max.x,
				safe_bounds.max.y,
				safe_bounds.max.z,
			] {
				mix_into(&mut geom_fp, v.to_bits() as u64);
			}
			for pkt in &gi_packets {
				mix_into(&mut geom_fp, pkt.index_start as u64);
				mix_into(&mut geom_fp, pkt.index_count as u64);
				mix_into(&mut geom_fp, u64::from(pkt.double_sided));
				for value in pkt.world.m.into_iter().flatten() {
					mix_into(&mut geom_fp, value.to_bits() as u64);
				}
				for v in pkt.albedo.into_iter().chain(pkt.emission) {
					mix_into(&mut geom_fp, v.to_bits() as u64);
				}
			}

			let mut fp: u64 = geom_fp;
			let mut mix_u64 = |v: u64| {
				fp ^= v;
				fp = fp.wrapping_mul(0x0100_0000_01b3);
			};
			mix_u64(gi_bounces as u64);
			mix_u64(gi_diffuse_boost.to_bits() as u64);
			mix_u64(gi_sky_occlusion.to_bits() as u64);
			mix_u64(gi_quality.to_bits() as u64);
			// Quantize directional light directions (~5 deg) so smooth studio orbit
			// avoids re-baking every pixel while material/light edits apply live.
			mix_u64(dir_lights.len() as u64);
			for dl in &dir_lights {
				for c in dl.direction {
					mix_u64(((c * 12.0).round() as i32) as u64);
				}
				for c in dl.color {
					mix_u64(c.to_bits() as u64);
				}
				mix_u64(dl.intensity.to_bits() as u64);
			}
			mix_u64(point_lights.len() as u64);
			for pl in &point_lights {
				for c in pl
					.position
					.into_iter()
					.chain(pl.color)
					.chain([pl.intensity, pl.radius])
				{
					mix_u64(c.to_bits() as u64);
				}
			}
			mix_u64(spot_lights.len() as u64);
			for sl in &spot_lights {
				for c in sl
					.position
					.into_iter()
					.chain(sl.color)
					.chain(sl.direction)
					.chain([
						sl.intensity,
						sl.radius,
						sl.cone_inner_cos,
						sl.cone_outer_cos,
					]) {
					mix_u64(c.to_bits() as u64);
				}
			}
			mix_u64(gi_ambient.to_bits() as u64);
			if glb.is_some() {
				if use_ibl {
					let env = &preview.studio.env;
					match env.kind {
						super::super::EnvironmentLightType::Image => {
							if let Some((_, _, cpu)) = preview.studio.image_dome.as_ref() {
								mix_u64(1);
								mix_u64(std::rc::Rc::as_ptr(cpu) as usize as u64);
								mix_u64(cpu.width as u64);
								mix_u64(cpu.height as u64);
								mix_u64(env.rotation_degrees.to_bits() as u64);
							} else {
								mix_u64(0);
							}
						}
						super::super::EnvironmentLightType::Physical => {
							let p = &env.physical;
							mix_u64(2);
							for v in [
								p.sun_elevation_degrees,
								p.sun_azimuth_degrees,
								p.turbidity,
								p.ground_albedo,
								p.sun_angular_diameter_degrees,
								p.sun_intensity,
								env.rotation_degrees,
							] {
								mix_u64(v.to_bits() as u64);
							}
						}
						super::super::EnvironmentLightType::Studio => {
							let s = &env.studio;
							mix_u64(3);
							for v in s
								.sky_color
								.into_iter()
								.chain(s.ground_color)
								.chain(s.key_color)
								.chain(s.fill_color)
								.chain(s.rim_color)
								.chain([
									s.key_lobe_intensity,
									s.fill_lobe_intensity,
									s.rim_lobe_intensity,
									env.blur,
								]) {
								mix_u64(v.to_bits() as u64);
							}
							if let Some(dirs) = studio_lobe_dirs {
								for dir in dirs {
									for c in dir {
										mix_u64(c.to_bits() as u64);
									}
								}
							}
						}
					}
				} else {
					mix_u64(0);
				}
			} else {
				mix_u64(4);
				for i in 0..3 {
					let off = SCENE_LIGHTS_AMBIENT_COLOR_OFF + i * 4;
					let v = f32::from_le_bytes(scene_data[off..off + 4].try_into().unwrap());
					mix_u64(v.to_bits() as u64);
				}
			}

			let cached = self
				.state
				.borrow()
				.gi_cache
				.as_ref()
				.filter(|entry| entry.fingerprint == fp)
				.map(|entry| (entry.layout, entry.atlas.clone()));

			let baked = match cached {
				Some(hit) => Some(hit),
				None => {
					let handle = self.runtime.handle();
					let gpu_bvh = {
						let existing = self
							.state
							.borrow()
							.gi_bvh_cache
							.as_ref()
							.filter(|b| b.geom_fp == geom_fp)
							.map(|b| {
								(
									Arc::clone(&b.nodes),
									Arc::clone(&b.indices),
									Arc::clone(&b.tris),
								)
							});
						match existing {
							Some(hit) => Some(hit),
							None => {
								let mut tris = Vec::new();
								let vbytes = &packed.vertices;
								let ibytes = &packed.triangles;
								let read_pos = |v_idx: usize, world: &Mat4| -> Option<[f32; 3]> {
									let base = v_idx.checked_mul(VERTEX_STRIDE)?;
									let slice = vbytes.get(base..base + 12)?;
									let point = world.transform_point(Vec3 {
										x: f32::from_le_bytes(slice[0..4].try_into().unwrap()),
										y: f32::from_le_bytes(slice[4..8].try_into().unwrap()),
										z: f32::from_le_bytes(slice[8..12].try_into().unwrap()),
									});
									Some([point.x, point.y, point.z])
								};
								for pkt in &gi_packets {
									let tri_count = (pkt.index_count / 3) as usize;
									for t in 0..tri_count {
										let base = (pkt.index_start as usize + t * 3) * 4;
										let Some(slice) = ibytes.get(base..base + 12) else {
											break;
										};
										let i0 = u32::from_le_bytes(slice[0..4].try_into().unwrap()) as usize;
										let i1 = u32::from_le_bytes(slice[4..8].try_into().unwrap()) as usize;
										let i2 = u32::from_le_bytes(slice[8..12].try_into().unwrap()) as usize;
										if let (Some(p0), Some(p1), Some(p2)) = (
											read_pos(i0, &pkt.world),
											read_pos(i1, &pkt.world),
											read_pos(i2, &pkt.world),
										) && let Some(tri) =
											super::gi::GiTriangle::new(p0, p1, p2, pkt.albedo, pkt.emission)
										{
											tris.push(tri.with_double_sided(pkt.double_sided));
										}
									}
								}
								let bvh = super::gi::GiBvh::build(tris);
								if bvh.is_empty() {
									None
								} else {
									let (nodes_b, indices_b, tris_b) = bvh.pack_gpu_buffers();
									let upload_ssbo = |bytes: &[u8]| -> Result<Arc<MeshBuffer>> {
										let buf = handle.allocate_mesh_buffer(
											bytes.len().max(16),
											vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
										)?;
										buf.write_and_flush(bytes)?;
										Ok(Arc::new(buf))
									};
									let nodes = upload_ssbo(&nodes_b)?;
									let indices = upload_ssbo(&indices_b)?;
									let tris_buf = upload_ssbo(&tris_b)?;
									self.state.borrow_mut().gi_bvh_cache = Some(CachedGiBvh {
										geom_fp,
										nodes: Arc::clone(&nodes),
										indices: Arc::clone(&indices),
										tris: Arc::clone(&tris_buf),
									});
									Some((nodes, indices, tris_buf))
								}
							}
						}
					};
					if let Some((bvh_nodes, bvh_indices, bvh_tris)) = gpu_bvh {
						let layout = super::gi::compute_probe_grid(safe_bounds, gi_quality);
						let (env_mode, env_sky, env_ground, env_sh) = if glb.is_some() {
							if use_ibl && let Some((_, prefiltered)) = env_ibl.as_ref() {
								(
									2u32,
									[0.85_f32; 3],
									[0.24_f32; 3],
									(prefiltered.sh_buffer, prefiltered.sh_result_offset),
								)
							} else {
								let sh_zero = self
									.state
									.borrow()
									.env_sh_zero
									.as_ref()
									.expect("env SH fallback buffer allocated")
									.raw();
								(1u32, [0.85_f32; 3], [0.24_f32; 3], (sh_zero, 0))
							}
						} else {
							let amb_c = [
								f32::from_le_bytes(
									scene_data[SCENE_LIGHTS_AMBIENT_COLOR_OFF..SCENE_LIGHTS_AMBIENT_COLOR_OFF + 4]
										.try_into()
										.unwrap(),
								),
								f32::from_le_bytes(
									scene_data
										[SCENE_LIGHTS_AMBIENT_COLOR_OFF + 4..SCENE_LIGHTS_AMBIENT_COLOR_OFF + 8]
										.try_into()
										.unwrap(),
								),
								f32::from_le_bytes(
									scene_data
										[SCENE_LIGHTS_AMBIENT_COLOR_OFF + 8..SCENE_LIGHTS_AMBIENT_COLOR_OFF + 12]
										.try_into()
										.unwrap(),
								),
							];
							let sh_zero = self
								.state
								.borrow()
								.env_sh_zero
								.as_ref()
								.expect("env SH fallback buffer allocated")
								.raw();
							(1u32, amb_c, amb_c, (sh_zero, 0))
						};
						let dome_rot_rad = preview.studio.env.rotation_degrees.to_radians();
						// Pack 1408-byte GiBakeParams UBO matching `scene_gi_probes.comp.slang`.
						let mut params_bytes = [0u8; 1408];
						let write_f32 = |buf: &mut [u8], off: usize, v: f32| {
							buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
						};
						let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
							buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
						};
						for (i, v) in [
							layout.grid_min[0],
							layout.grid_min[1],
							layout.grid_min[2],
							layout.shadow_eps,
							layout.cell_size[0],
							layout.cell_size[1],
							layout.cell_size[2],
							layout.max_moment_dist,
							layout.inv_cell_size[0],
							layout.inv_cell_size[1],
							layout.inv_cell_size[2],
							gi_diffuse_boost,
						]
						.into_iter()
						.enumerate()
						{
							write_f32(&mut params_bytes, i * 4, v);
						}
						for (i, v) in [
							layout.dims[0],
							layout.dims[1],
							layout.dims[2],
							layout.rays_per_probe,
							dir_lights.len().min(8) as u32,
							point_lights.len().min(16) as u32,
							spot_lights.len().min(8) as u32,
							env_mode,
						]
						.into_iter()
						.enumerate()
						{
							write_u32(&mut params_bytes, 48 + i * 4, v);
						}
						for (i, v) in [
							env_sky[0],
							env_sky[1],
							env_sky[2],
							gi_ambient,
							env_ground[0],
							env_ground[1],
							env_ground[2],
							gi_sky_occlusion,
							dome_rot_rad,
							1.0_f32, // full update alpha (1.0 = exact replace)
							1.0_f32, // stride = 1 (all probes)
							0.0_f32, // phase = 0
						]
						.into_iter()
						.enumerate()
						{
							write_f32(&mut params_bytes, 80 + i * 4, v);
						}
						for (i, dl) in dir_lights.iter().take(8).enumerate() {
							let off = 128 + i * 32;
							for (j, v) in [
								dl.direction[0],
								dl.direction[1],
								dl.direction[2],
								dl.intensity,
								dl.color[0],
								dl.color[1],
								dl.color[2],
								0.0,
							]
							.into_iter()
							.enumerate()
							{
								write_f32(&mut params_bytes, off + j * 4, v);
							}
						}
						for (i, pl) in point_lights.iter().take(16).enumerate() {
							let off = 384 + i * 32;
							for (j, v) in [
								pl.position[0],
								pl.position[1],
								pl.position[2],
								pl.intensity,
								pl.color[0],
								pl.color[1],
								pl.color[2],
								pl.radius,
							]
							.into_iter()
							.enumerate()
							{
								write_f32(&mut params_bytes, off + j * 4, v);
							}
						}
						for (i, sl) in spot_lights.iter().take(8).enumerate() {
							let off = 896 + i * 64;
							for (j, v) in [
								sl.position[0],
								sl.position[1],
								sl.position[2],
								sl.intensity,
								sl.color[0],
								sl.color[1],
								sl.color[2],
								sl.radius,
								sl.direction[0],
								sl.direction[1],
								sl.direction[2],
								sl.cone_inner_cos,
								sl.cone_outer_cos,
								0.0,
								0.0,
								0.0,
							]
							.into_iter()
							.enumerate()
							{
								write_f32(&mut params_bytes, off + j * 4, v);
							}
						}
						let atlas = handle.bake_world_gi_gpu(
							layout.atlas_width(),
							layout.atlas_height(),
							layout.probe_count(),
							layout.rays_per_probe,
							gi_bounces,
							gi_sky_occlusion,
							&params_bytes,
							&bvh_nodes,
							&bvh_indices,
							&bvh_tris,
							env_sh,
							None,
						)?;
						self.state.borrow_mut().gi_cache = Some(CachedWorldGi {
							fingerprint: fp,
							layout,
							atlas: atlas.clone(),
						});
						Some((layout, atlas))
					} else {
						None
					}
				}
			};
			if let Some((layout, atlas)) = baked {
				let gi_strength = preview.post.map_or(1.0, |c| c.world_gi_strength);
				for (i, val) in [
					layout.grid_min[0],
					layout.grid_min[1],
					layout.grid_min[2],
					gi_strength,
				]
				.into_iter()
				.enumerate()
				{
					let off = SCENE_LIGHTS_GI_GRID_MIN_OFF + i * 4;
					scene_data[off..off + 4].copy_from_slice(&val.to_le_bytes());
				}
				for (i, val) in [
					layout.inv_cell_size[0],
					layout.inv_cell_size[1],
					layout.inv_cell_size[2],
					layout.mean_cell_size(),
				]
				.into_iter()
				.enumerate()
				{
					let off = SCENE_LIGHTS_GI_GRID_INV_CELL_OFF + i * 4;
					scene_data[off..off + 4].copy_from_slice(&val.to_le_bytes());
				}
				for (i, val) in [
					layout.dims[0] as i32,
					layout.dims[1] as i32,
					layout.dims[2] as i32,
					1_i32,
				]
				.into_iter()
				.enumerate()
				{
					let off = SCENE_LIGHTS_GI_GRID_DIMS_OFF + i * 4;
					scene_data[off..off + 4].copy_from_slice(&val.to_le_bytes());
				}
				Some(atlas)
			} else {
				None
			}
		} else {
			None
		};
		let mesh = (glb.is_some() && !empty)
			.then(|| packed.gpu_buffers(&self.runtime.handle(), wireframe))
			.transpose()?;
		// The scene-pass clear is display-authored: the device decodes it to
		// linear before it lands in the HDR attachment. Scale the decoded
		// value by 1/auto_exposure — like unlit emission — so the authored
		// color survives the post exposure multiply, then re-encode so the
		// device decode lands on the intended HDR value.
		let mut clear = self.config.clear_color.to_array();
		for channel in &mut clear[..3] {
			let decoded = if *channel <= 0.04045 {
				*channel / 12.92
			} else {
				((*channel + 0.055) / 1.055).powf(2.4)
			};
			let scaled = decoded / resolved_exposure;
			*channel = if scaled <= 0.0031308 {
				scaled * 12.92
			} else {
				1.055 * scaled.powf(1.0 / 2.4) - 0.055
			};
		}
		let needs_meter = preview.post.is_none_or(|c| c.exposure_auto);
		// Compute bloom downsamples HDR mip 0 directly; only SSGI, SSR,
		// DoF+chroma, or legacy CPU meter still require the HDR blit chain.
		let needs_hdr_mips = (needs_meter && !gpu_exposure)
			|| ssr_enabled
			|| preview.post.is_some_and(|c| {
				(c.enabled && dof_enabled && c.chromatic_aberration > 0.0)
					|| (c.indirect_lighting && c.indirect_strength > 0.0)
			});
		let scene_fp = compute_exposure_scene_fp(
			packed.fingerprint(),
			&materials,
			scene_data.as_ref(),
			&preview,
		);
		let (slot_idx, generation, env_changed) =
			self.acquire_free_slot_with_meter(needs_meter, scene_fp)?;
		let exposure_params = gpu_exposure.then_some(SceneExposureParams {
			analytic_luminance,
			dome_fill,
			premultiplied: premultiplied_scene,
			reset_adaptation: env_changed || !self.state.borrow().exposure_gpu_active.get(),
		});
		let node_count = u32::try_from(geometry.nodes.len() / SCENE_NODE_STRIDE)
			.map_err(|_| Error::out_of_range("scene node count exceeds u32"))?;
		let nodes_fp = compute_nodes_fingerprint(node_count, packed.tangents, &geometry.nodes);
		let mut needs_transform = node_count > 0;
		let skin_record_count = packed.skin_record_count();
		let skin_palette_data = (mesh.is_some() && skin_record_count > 0)
			.then(|| glb.and_then(|(glb_scene, _)| glb_scene.animation().gpu_skin_palette()))
			.flatten();
		let mut skinning_params: Option<SceneSkinningParams> = None;
		let mut use_deformed_vertices = false;
		let mut pending_deformed_base_fp: Option<u64> = None;
		let mut pending_skin_palette_fp: Option<u64> = None;
		let instance_bytes = geometry.nodes.len() / SCENE_NODE_STRIDE * SURFACE_INSTANCE_STRIDE;
		let deformed_bytes = if skin_palette_data.is_some() {
			packed.vertices.len()
		} else {
			0
		};
		let upload = (|| {
			if mesh.is_none() {
				let (vertices, indices) = if empty {
					(&[][..], &[][..])
				} else {
					(packed.vertices.as_slice(), packed.indices(wireframe))
				};
				self.write_packed_mesh(slot_idx, vertices, indices)?;
			}
			let mut state = self.state.borrow_mut();
			let gfx = state.slots[slot_idx]
				.graphics
				.as_mut()
				.expect("mesh slot has graphics");
			if let Some((palette_bytes, palette_fp)) = skin_palette_data {
				let base_fp = packed.fingerprint();
				let vertex_bytes = packed.vertices.len();
				let reallocated = ensure_slot_device_mesh_buffer(
					&self.runtime.handle(),
					&mut gfx.deformed_vertex_buf,
					vertex_bytes,
					vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT
						| vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT
						| vk::BufferUsageFlagBits::TRANSFER_SRC_BIT
						| vk::BufferUsageFlagBits::TRANSFER_DST_BIT,
				)?;
				if reallocated {
					gfx.deformed_base_fp = None;
					gfx.skin_palette_fp = None;
				}
				let init_copy = gfx.deformed_base_fp != Some(base_fp);
				let needs_skin_dispatch =
					init_copy || gfx.skin_palette_fp != Some(palette_fp) || gfx.skin_palette_buf.is_none();
				if needs_skin_dispatch {
					gfx.skin_palette_fp = None;
					write_slot_mesh_buffer(
						&self.runtime.handle(),
						&mut gfx.skin_palette_buf,
						palette_bytes,
						vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
					)?;
					skinning_params = Some(SceneSkinningParams {
						record_count: skin_record_count,
						vertex_bytes: vertex_bytes as u64,
						palette_bytes: palette_bytes.len() as u64,
						init_copy,
					});
				}
				use_deformed_vertices = true;
				pending_deformed_base_fp = Some(base_fp);
				pending_skin_palette_fp = Some(palette_fp);
			}
			let reuse_instances = nodes_fp.is_some()
				&& gfx.nodes_fingerprint == nodes_fp
				&& gfx.node_buf.is_some()
				&& gfx
					.instance_buf
					.as_ref()
					.is_some_and(|buf| buf.capacity >= instance_bytes);
			if reuse_instances {
				needs_transform = false;
				Ok(())
			} else {
				gfx.nodes_fingerprint = None;
				write_slot_mesh_buffer(
					&self.runtime.handle(),
					&mut gfx.node_buf,
					&geometry.nodes,
					vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
				)?;
				ensure_slot_mesh_buffer(
					&self.runtime.handle(),
					&mut gfx.instance_buf,
					instance_bytes,
					vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT
						| vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT
						| vk::BufferUsageFlagBits::TRANSFER_SRC_BIT,
				)
			}
		})();
		if let Err(e) = upload {
			self.release_slot(slot_idx, generation);
			return Err(e);
		}
		static ALLOW_PEEL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
		let allow_peel = *ALLOW_PEEL.get_or_init(|| std::env::var("OA_NO_PEEL").is_err());
		let mut state = self.state.borrow_mut();
		state.slots[slot_idx].scene_mesh = mesh;
		state.building = Some(Building {
			slot: slot_idx,
			generation,
			source: BuildingSource::Surface {
				scene_data,
				materials,
				draws,
				wireframe,
				grid: None,
				post: Box::new(post),
				msaa_samples,
				peel_transparency: allow_peel
					&& (refractive
						|| (glb_blend && glb.is_some_and(|(_, mode)| mode == SceneDisplayMode::Rendered))),
				shadow_layout,
				ssr_enabled,
				dof_enabled,
				hdr_mips: needs_hdr_mips,
				meter_copy: needs_meter && !gpu_exposure,
				environment,
				env_ibl,
				gi_atlas,
				transform: needs_transform.then_some(SceneTransformParams {
					node_count,
					tangents: packed.tangents,
					max_depth: geometry.max_depth,
				}),
				pending_nodes_fp: nodes_fp,
				skinning: skinning_params.map(Box::new),
				use_deformed_vertices,
				pending_deformed_base_fp,
				pending_skin_palette_fp,
				clear,
				cull_camera: Box::new((mvp, unjittered_vp, frustum)),
				exposure_params,
				post_compute_params,
				taa_params,
				motion_extents: (instance_bytes, deformed_bytes),
				overlay: preview.overlay.filter(|o| !o.is_empty()).map(Box::new),
				light_grid: light_grid_payload,
			},
		});
		Ok(())
	}
}
