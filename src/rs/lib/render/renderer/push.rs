use super::*;

use crate::{
	Error, Result,
	render::material::{FlatColorMaterial, UnlitMaterial},
	runtime::SCENE_SHADOW_CASCADES,
	vlm::{Mat4, Vec3},
};

// ── Push-constant helpers ─────────────────────────────────────────────────────

/// MeshVertex + secondary UV byte stride (56 bytes):
/// position(12) + normal(12) + uv(8) + color(16) + uv1(8).
pub(crate) const VERTEX_STRIDE: usize = 56;
/// Maximum punctual point lights packed in `SceneLights` (`lights.slang`).
pub(crate) const MAX_SCENE_POINT_LIGHTS: usize = 16;
pub(crate) const SCENE_LIGHTS_POINT_OFF: usize = 256;
pub(crate) const SCENE_LIGHTS_DIR_COUNT_OFF: usize = 768;
pub(crate) const SCENE_LIGHTS_PT_COUNT_OFF: usize = 772;
pub(crate) const SCENE_LIGHTS_EXPOSURE_OFF: usize = 776;
pub(crate) const SCENE_LIGHTS_AMBIENT_SCALE_OFF: usize = 780;
pub(crate) const SCENE_LIGHTS_AMBIENT_COLOR_OFF: usize = 784;
pub(crate) const SCENE_LIGHTS_USE_IBL_OFF: usize = 796;
pub(crate) const SCENE_LIGHTS_CAMERA_POS_OFF: usize = 800;
pub(crate) const SCENE_LIGHTS_SHADOW_COUNT_OFF: usize = 812;
pub(crate) const SCENE_LIGHTS_SHADOW_FADES_OFF: usize = 816;
pub(crate) const SCENE_LIGHTS_ORTHO_VIEW_OFF: usize = 880;
pub(crate) const SCENE_LIGHTS_GROUND_SOFT_OFF: usize = 896;
pub(crate) const SCENE_LIGHTS_TONEMAP_STRENGTH_OFF: usize = 900;
pub(crate) const SCENE_LIGHTS_AO_SOFT_OFF: usize = 904;
pub(crate) const SCENE_LIGHTS_BLOOM_STRENGTH_OFF: usize = 908;
pub(crate) const SCENE_LIGHTS_BLOOM_THRESHOLD_OFF: usize = 912;
pub(crate) const SCENE_LIGHTS_INDIRECT_STRENGTH_OFF: usize = 916;
pub(crate) const SCENE_LIGHTS_INDIRECT_RADIUS_OFF: usize = 920;
pub(crate) const SCENE_LIGHTS_SSR_STRENGTH_OFF: usize = 924;
pub(crate) const SCENE_LIGHTS_VP_OFF: usize = 928;
pub(crate) const SCENE_LIGHTS_GI_GRID_MIN_OFF: usize = 992;
pub(crate) const SCENE_LIGHTS_GI_GRID_INV_CELL_OFF: usize = 1008;
pub(crate) const SCENE_LIGHTS_GI_GRID_DIMS_OFF: usize = 1024;
pub(crate) const SCENE_LIGHTS_SSR_PARAMS_OFF: usize = 1040;
pub(crate) const SCENE_LIGHTS_DOF_PARAMS_OFF: usize = 1056;
pub(crate) const SCENE_LIGHTS_ENV_PARAMS_OFF: usize = 1072;
pub(crate) const SCENE_LIGHTS_LOBES_OFF: usize = 1088;
pub(crate) const SCENE_LIGHTS_SUN_FLARE_OFF: usize = 1104;
pub(crate) const SCENE_LIGHTS_SUN_DISK_OFF: usize = 1120;
pub(crate) const SCENE_LIGHTS_SUN_DISK_RGB_OFF: usize = 1136;
/// Maximum punctual spot lights packed in `SceneLights` (`lights.slang`).
pub(crate) const MAX_SCENE_SPOT_LIGHTS: usize = 8;
pub(crate) const SCENE_LIGHTS_SPOT_OFF: usize = 1152;
pub(crate) const SCENE_LIGHTS_SPOT_COUNT_OFF: usize = 1152 + MAX_SCENE_SPOT_LIGHTS * 64;
pub(crate) const SCENE_LIGHTS_SHADOW_VP_OFF: usize = SCENE_LIGHTS_SPOT_COUNT_OFF + 16;
pub(crate) const SCENE_LIGHTS_ENV_IBL_OFF: usize =
	SCENE_LIGHTS_SHADOW_VP_OFF + SCENE_SHADOW_CASCADES * 64;
pub(crate) const SCENE_LIGHTS_GRID_PARAMS_OFF: usize = SCENE_LIGHTS_ENV_IBL_OFF + 16;
pub(crate) const SCENE_LIGHTS_GRID_ORIGIN_OFF: usize = SCENE_LIGHTS_GRID_PARAMS_OFF + 16;
pub(crate) const SCENE_LIGHTS_CAMERA_FWD_OFF: usize = SCENE_LIGHTS_GRID_PARAMS_OFF + 48;
pub(crate) const SCENE_LIGHTS_LIGHT_GRID_PARAMS_OFF: usize = SCENE_LIGHTS_CAMERA_FWD_OFF + 16;
pub(crate) const SCENE_LIGHTS_LIGHT_GRID_VIEW_Z_OFF: usize =
	SCENE_LIGHTS_LIGHT_GRID_PARAMS_OFF + 16;
pub(crate) const SCENE_LIGHTS_SIZE: usize = SCENE_LIGHTS_LIGHT_GRID_VIEW_Z_OFF + 16;
pub(crate) const MATERIAL_PARAMS_SIZE: usize = 288;
pub(crate) const MATERIAL_TEX_IDX_OFF: usize = 208;

/// Build the 80-byte vertex-color-lit push block (MVP + light/ambient).
pub(crate) fn build_vcl_push(vp: &crate::vlm::Mat4, light: [f32; 3], ambient: f32) -> [u8; 80] {
	let mut data = [0u8; 80];
	for (i, row) in vp.m.iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	data[64..68].copy_from_slice(&light[0].to_le_bytes());
	data[68..72].copy_from_slice(&light[1].to_le_bytes());
	data[72..76].copy_from_slice(&light[2].to_le_bytes());
	data[76..80].copy_from_slice(&ambient.to_le_bytes());
	data
}

/// Build the 96-byte flat-color push block (MVP + material_color + opacity + pad).
pub(crate) fn build_flat_color_push(mvp: &crate::vlm::Mat4, mat: &FlatColorMaterial) -> [u8; 96] {
	let mut data = [0u8; 96];
	for (i, row) in mvp.m.iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	// offset 64: material_color (float4)
	for (k, c) in mat.color.to_array().iter().enumerate() {
		data[64 + k * 4..64 + k * 4 + 4].copy_from_slice(&c.to_le_bytes());
	}
	// offset 80: opacity (float) + 12 bytes padding
	data[80..84].copy_from_slice(&mat.opacity.to_le_bytes());
	data
}

/// Build the 96-byte unlit push block (MVP + tint + uv_scale + uv_offset).
pub(crate) fn build_unlit_push(mvp: &crate::vlm::Mat4, mat: &UnlitMaterial) -> [u8; 96] {
	let mut data = [0u8; 96];
	for (i, row) in mvp.m.iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	// offset 64: tint (float4)
	for (k, c) in mat.tint.to_array().iter().enumerate() {
		data[64 + k * 4..64 + k * 4 + 4].copy_from_slice(&c.to_le_bytes());
	}
	// offset 80: uv_scale (float2)
	data[80..84].copy_from_slice(&mat.uv_scale[0].to_le_bytes());
	data[84..88].copy_from_slice(&mat.uv_scale[1].to_le_bytes());
	// offset 88: uv_offset (float2)
	data[88..92].copy_from_slice(&mat.uv_offset[0].to_le_bytes());
	data[92..96].copy_from_slice(&mat.uv_offset[1].to_le_bytes());
	data
}

pub(crate) struct PostPushFlags {
	pub(crate) premultiplied: bool,
	pub(crate) transparent_clear: bool,
	pub(crate) selection_outline: bool,
	pub(crate) ssr_enabled: bool,
	pub(crate) dof_enabled: bool,
	pub(crate) dome_background: bool,
	pub(crate) gpu_exposure: bool,
	pub(crate) sun_occ_buffer: bool,
	pub(crate) merged_grid: bool,
}

/// Display-linear midtone the auto-exposure meter exposes the mean scene
/// luminance to (before tone mapping).
pub(crate) const AUTO_EXPOSURE_TARGET: f32 = 0.2;
/// Convert one unit of relative emission on an imported lit material to cd/m².
/// Like the light rig, surface emission and its bounce must not track exposure.
pub(crate) const IMPORTED_EMISSION_LUMINANCE: f32 = 1000.0;

/// Serialize the scene-post settings and camera reconstruction coefficients.
/// `exposure_scale` is the resolved pre-tonemap exposure — the metered
/// auto-exposure factor, or the fixed `ScenePostConfig::exposure` when
/// metering is off.
pub(crate) fn build_post_push(
	preview: &ScenePreview<'_>,
	proj: &crate::vlm::Mat4,
	mvp: &crate::vlm::Mat4,
	ground: Option<super::super::Aabb>,
	opts: PostPushFlags,
	exposure_scale: f32,
) -> Result<[u8; 128]> {
	const POST_TONEMAP: u32 = 1;
	const POST_VIGNETTE: u32 = 1 << 1;
	const POST_CHROMA: u32 = 1 << 2;
	let mut data = [0u8; 128];
	const POST_VIGNETTE_BACKGROUND: u32 = 1 << 3;
	const POST_AMBIENT_OCCLUSION: u32 = 1 << 5;
	const POST_PREMULTIPLIED_SCENE: u32 = 1 << 6;
	const POST_CHROMA_COVERAGE: u32 = 1 << 7;
	const POST_GROUND_SHADOW: u32 = 1 << 8;
	const POST_BLOOM: u32 = 1 << 9;
	const POST_INDIRECT: u32 = 1 << 10;
	const POST_SELECTION_OUTLINE: u32 = 1 << 11;
	const POST_SSR: u32 = 1 << 12;
	const POST_DOF: u32 = 1 << 13;
	const POST_DOME_BACKGROUND: u32 = 1 << 14;
	const POST_GPU_EXPOSURE: u32 = 1 << 15;
	// Bits 16–17 carry the ToneMappingMode discriminant for the resolve.
	const POST_TONEMAP_MODE_SHIFT: u32 = 16;
	const POST_SUN_OCC_BUFFER: u32 = 1 << 18;
	const POST_MERGED_GRID: u32 = 1 << 19;
	let (flags, exposure, vignette, chroma, occlusion, occlusion_radius) = match preview.post {
		Some(config) => {
			config.validate()?;
			let mut flags = 0;
			if config.enabled {
				if config.tone_mapping && config.tone_mapping_strength > 0.0 {
					flags |= POST_TONEMAP | (config.tone_mapping_mode as u32) << POST_TONEMAP_MODE_SHIFT;
				}
				if config.vignette > 0.0 {
					flags |= POST_VIGNETTE;
					if preview.composite_over_canvas {
						flags |= POST_VIGNETTE_BACKGROUND;
					}
				}
				if config.chromatic_aberration > 0.0 {
					flags |= POST_CHROMA;
					if opts.transparent_clear {
						flags |= POST_CHROMA_COVERAGE;
					}
				}
				if config.bloom > 0.0 {
					flags |= POST_BLOOM;
				}
			}
			// SSAO and SSGI are lighting/shading effects, not artistic post
			// stages — they follow their own switches even while PF is off.
			if config.ambient_occlusion && config.ambient_occlusion_strength > 0.0 {
				flags |= POST_AMBIENT_OCCLUSION;
			}
			if config.indirect_lighting && config.indirect_strength > 0.0 {
				flags |= POST_INDIRECT;
			}
			(
				flags,
				exposure_scale,
				config.vignette,
				config.chromatic_aberration,
				config.ambient_occlusion_strength,
				config.ambient_occlusion_radius,
			)
		}
		None => (0, exposure_scale, 0.0, 0.0, 0.0, 1.0),
	};
	let mut flags = flags
		| if opts.premultiplied {
			POST_PREMULTIPLIED_SCENE
		} else {
			0
		} | if opts.selection_outline {
		POST_SELECTION_OUTLINE
	} else {
		0
	} | if opts.dof_enabled { POST_DOF } else { 0 }
		| if opts.dome_background {
			POST_DOME_BACKGROUND
		} else {
			0
		} | if opts.gpu_exposure {
		POST_GPU_EXPOSURE
	} else {
		0
	} | if opts.sun_occ_buffer {
		POST_SUN_OCC_BUFFER
	} else {
		0
	} | if opts.merged_grid {
		POST_MERGED_GRID
	} else {
		0
	};
	let inverse_vp =
		(ground.is_some() || opts.ssr_enabled || opts.dome_background || opts.merged_grid)
			.then(|| mvp.try_inverse(0.0))
			.flatten();
	if let Some(inverse) = inverse_vp {
		for (out, value) in data[48..112]
			.as_chunks_mut::<4>()
			.0
			.iter_mut()
			.zip(inverse.m.iter().flatten())
		{
			*out = value.to_le_bytes();
		}
		if opts.ssr_enabled {
			flags |= POST_SSR;
		}
		if let Some(bounds) = ground {
			let center = bounds.center();
			let radius = (bounds.extent().length() * 2.0).max(0.001);
			if radius.is_finite() {
				flags |= POST_GROUND_SHADOW;
				for (out, value) in data[112..].as_chunks_mut::<4>().0.iter_mut().zip([
					bounds.min.y,
					center.x,
					center.z,
					radius,
				]) {
					*out = value.to_le_bytes();
				}
			}
		}
	}
	data[0..4].copy_from_slice(&flags.to_le_bytes());
	data[4..8].copy_from_slice(&exposure.to_le_bytes());
	data[8..12].copy_from_slice(&vignette.to_le_bytes());
	data[12..16].copy_from_slice(&chroma.to_le_bytes());
	let m = proj.m;
	for (out, value) in data[16..48].as_chunks_mut::<4>().0.iter_mut().zip([
		occlusion,
		m[0][0],
		m[1][1],
		m[2][2],
		m[3][2],
		m[2][3],
		m[3][3],
		occlusion_radius,
	]) {
		*out = value.to_le_bytes();
	}
	Ok(data)
}

/// Pack the world-to-clip projection and the inverse linear transform for volume travel.
pub(crate) fn build_surface_push(
	mvp: &crate::vlm::Mat4,
	world_to_mesh: &crate::vlm::Mat4,
) -> [u8; 128] {
	let mut data = [0u8; 128];
	for (i, row) in mvp.m.iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	for (i, row) in world_to_mesh.m[..3].iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = 64 + (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	data
}

/// Resolve the world-origin grid and serialize its 112-byte push block for
/// `scene_grid.vert/frag.slang`.
///
/// The grid stays anchored at world zero `(0, plane_y, 0)` so hiding or
/// isolating scene geometry never shifts or rescales the reference plane.
pub(crate) fn build_scene_grid_push(
	mvp: &crate::vlm::Mat4,
	grid: &SceneGridConfig,
	bounds: super::super::Aabb,
) -> Result<[u8; 112]> {
	grid.validate()?;
	let center_x = 0.0_f32;
	let center_z = 0.0_f32;
	let reach = bounds
		.min
		.x
		.abs()
		.max(bounds.max.x.abs())
		.max(bounds.min.z.abs())
		.max(bounds.max.z.abs());
	let extent = if grid.extent > 0.0 {
		grid.extent
	} else {
		reach.max(0.5) * 8.0
	};
	let spacing = if grid.spacing > 0.0 {
		grid.spacing
	} else {
		extent / 24.0
	};
	if !(center_x.abs() + extent).is_finite()
		|| !(center_z.abs() + extent).is_finite()
		|| spacing <= 0.0
		|| !(spacing * grid.major_every.max(1) as f32).is_finite()
	{
		return Err(Error::invalid_argument(
			"scene-grid bounds or spacing exceed FP32 range",
		));
	}
	let mut data = [0u8; 112];
	for (i, row) in mvp.m.iter().enumerate() {
		for (j, val) in row.iter().enumerate() {
			let off = (i * 4 + j) * 4;
			data[off..off + 4].copy_from_slice(&val.to_le_bytes());
		}
	}
	// Lines stay fully opaque inside `fade_inner` and fall to transparent at
	// `fade_outer`; non-positive values keep the legacy `extent * 0.2` /
	// `extent` derivation.
	let fade_inner = if grid.fade_inner > 0.0 {
		grid.fade_inner
	} else {
		extent * 0.2
	};
	let fade_outer = if grid.fade_outer > 0.0 {
		grid.fade_outer
	} else {
		extent
	};
	for (i, value) in [
		spacing,
		grid.major_every.max(1) as f32,
		fade_inner,
		fade_outer,
	]
	.iter()
	.enumerate()
	{
		let off = 64 + i * 4;
		data[off..off + 4].copy_from_slice(&value.to_le_bytes());
	}
	data[80..84].copy_from_slice(&center_x.to_le_bytes());
	data[84..88].copy_from_slice(&center_z.to_le_bytes());
	data[88..92].copy_from_slice(&grid.plane_y.to_le_bytes());
	for (i, color) in [
		grid.minor_rgba,
		grid.major_rgba,
		grid.axis_x_rgba,
		grid.axis_z_rgba,
	]
	.iter()
	.enumerate()
	{
		let off = 96 + i * 4;
		data[off..off + 4].copy_from_slice(&color.to_le_bytes());
	}
	Ok(data)
}

pub(crate) fn build_scene_lights(config: &RendererConfig) -> [u8; SCENE_LIGHTS_SIZE] {
	let mut data = [0_u8; SCENE_LIGHTS_SIZE];
	for (index, value) in config.light_direction.iter().enumerate() {
		data[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
	}
	data[12..16].copy_from_slice(&1.0_f32.to_le_bytes());
	for offset in [16, 20, 24] {
		data[offset..offset + 4].copy_from_slice(&1.0_f32.to_le_bytes());
	}
	data[SCENE_LIGHTS_DIR_COUNT_OFF..SCENE_LIGHTS_DIR_COUNT_OFF + 4]
		.copy_from_slice(&1_i32.to_le_bytes());
	data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
		.copy_from_slice(&0_i32.to_le_bytes());
	data[SCENE_LIGHTS_EXPOSURE_OFF..SCENE_LIGHTS_EXPOSURE_OFF + 4]
		.copy_from_slice(&1.0_f32.to_le_bytes());
	data[SCENE_LIGHTS_AMBIENT_SCALE_OFF..SCENE_LIGHTS_AMBIENT_SCALE_OFF + 4]
		.copy_from_slice(&config.ambient.to_le_bytes());
	for index in 0..3 {
		let offset = SCENE_LIGHTS_AMBIENT_COLOR_OFF + index * 4;
		data[offset..offset + 4].copy_from_slice(&1.0_f32.to_le_bytes());
	}
	data[SCENE_LIGHTS_USE_IBL_OFF..SCENE_LIGHTS_USE_IBL_OFF + 4]
		.copy_from_slice(&0_i32.to_le_bytes());
	data[SCENE_LIGHTS_BLOOM_THRESHOLD_OFF..SCENE_LIGHTS_BLOOM_THRESHOLD_OFF + 4]
		.copy_from_slice(&1.0_f32.to_le_bytes());
	data[SCENE_LIGHTS_INDIRECT_RADIUS_OFF..SCENE_LIGHTS_INDIRECT_RADIUS_OFF + 4]
		.copy_from_slice(&1.5_f32.to_le_bytes());
	data[SCENE_LIGHTS_ENV_PARAMS_OFF + 12..SCENE_LIGHTS_ENV_PARAMS_OFF + 16]
		.copy_from_slice(&1.0_f32.to_le_bytes());
	data
}

/// Serialize `CullParams` (192 bytes) for `scene_cull.comp.slang`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_cull_params(
	out: &mut [u8],
	hiz_vp: &Mat4,
	frustum: &[[f32; 4]; 6],
	draw_count: u32,
	hiz_width: u32,
	hiz_height: u32,
	hiz_mips: u32,
	enable_hiz: bool,
	phase: u32,
) {
	debug_assert_eq!(out.len(), 192);
	let mut off = 0usize;
	for row in &hiz_vp.m {
		for &v in row {
			out[off..off + 4].copy_from_slice(&v.to_le_bytes());
			off += 4;
		}
	}
	for plane in frustum {
		for &v in plane {
			out[off..off + 4].copy_from_slice(&v.to_le_bytes());
			off += 4;
		}
	}
	for v in [
		draw_count,
		hiz_width,
		hiz_height,
		hiz_mips,
		u32::from(enable_hiz),
		phase,
		0u32,
		0u32,
	] {
		out[off..off + 4].copy_from_slice(&v.to_le_bytes());
		off += 4;
	}
}

/// Extract the 6 normalized inward-facing frustum planes from a row-vector
/// Vulkan view-projection matrix (`clip = v * V * P`, `x,y ∈ [-w, w]`, `z ∈ [0, w]`).
pub(crate) fn extract_frustum_planes(mvp: &Mat4) -> [[f32; 4]; 6] {
	let col = |j: usize| [mvp.m[0][j], mvp.m[1][j], mvp.m[2][j], mvp.m[3][j]];
	let c0 = col(0);
	let c1 = col(1);
	let c2 = col(2);
	let c3 = col(3);
	let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
	let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
	let normalize = |p: [f32; 4]| {
		let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
		if len > 1e-8 && len.is_finite() {
			let inv = len.recip();
			[p[0] * inv, p[1] * inv, p[2] * inv, p[3] * inv]
		} else {
			[0.0; 4]
		}
	};
	[
		normalize(add(c3, c0)), // left:   w + x >= 0
		normalize(sub(c3, c0)), // right:  w - x >= 0
		normalize(add(c3, c1)), // bottom: w + y >= 0
		normalize(sub(c3, c1)), // top:    w - y >= 0
		normalize(c2),          // near:   z >= 0 (Vulkan [0, 1] depth)
		normalize(sub(c3, c2)), // far:    w - z >= 0
	]
}

#[inline]
pub(crate) fn sphere_in_frustum(planes: &[[f32; 4]; 6], center: Vec3, radius: f32) -> bool {
	if !radius.is_finite() || !center.is_finite() {
		return true;
	}
	for p in planes {
		if p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0 {
			continue;
		}
		let dist = p[0] * center.x + p[1] * center.y + p[2] * center.z + p[3];
		if dist < -radius {
			return false;
		}
	}
	true
}
