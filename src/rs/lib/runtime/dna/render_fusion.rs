#![allow(dead_code)]
//! OA DNA render post-processing micro-fusion IR, halo-tiled `groupshared`
//! Slang codegen, and closed-loop render route signature planning.
//!
//! Host-only compiler/planner module (no Vulkan handles or GPU resources).
//! Transforms the 3-dispatch screen-space lighting + separable H/V bilateral
//! blur chain (`scene_ss_lighting` -> barrier -> `scene_ss_blur(H)` -> barrier
//! -> `scene_ss_blur(V)`) into a single halo-tiled `groupshared` compute kernel
//! that eliminates 2 full-screen compute dispatches, 2 full-screen barriers,
//! 2 intermediate `R16G16B16A16_SFLOAT` DRAM round-trips, and 8 redundant depth
//! fetches per pixel while dead-code-eliminating disabled AO/GI paths.

use std::hash::{Hash, Hasher};

/// Flattened `brdf.slang` + `SceneLights` UBO declarations shared with render shaders.
const BRDF_SLANG: &str = include_str!("../../../../slang/graphics/common/brdf.slang");
const LIGHTS_SLANG: &str = include_str!("../../../../slang/graphics/common/lights.slang");

/// Declarative compute post-processing operation in a frame's post graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::runtime) enum PostOp {
	Ssao,
	Ssgi,
	BilateralBlurH { step_px: u32 },
	BilateralBlurV { step_px: u32 },
	Bloom,
	Ssr,
	Dof,
	Resolve,
}

/// Ordered post-processing compute graph for one frame.
#[derive(Clone, Debug)]
pub(in crate::runtime) struct PostFusionGraph {
	pub ops: Vec<PostOp>,
	pub flags: u32,
	pub half_width: u32,
	pub half_height: u32,
}

/// Specialization parameters for a halo-tiled `groupshared` SSAO/SSGI + H/V
/// bilateral blur micro-fused compute kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::runtime) struct FusedSsSpec {
	/// Bit 0: AO, Bit 1: GI, Bit 2: premultiplied HDR, Bit 3: GPU exposure SSBO.
	pub flags: u32,
	/// Bilateral blur step spacing in half-res pixels (`1` or `2`).
	pub step_px: u32,
	/// Square workgroup tile width/height (`8` or `16`).
	pub tile_dim: u32,
	/// When true, stages color/AO LDS tiles and bilateral sums in `half4` (`f16`),
	/// cutting shared memory by ~41% and doubling ALU throughput on Iris Xe.
	pub use_f16: bool,
}

impl FusedSsSpec {
	/// Maximum bilateral blur step supported by the LDS halo kernel.
	pub(in crate::runtime) const MAX_STEP_PX: u32 = 2;

	/// Build a valid fp32 fusion spec when `(flags, ao_softness)` fits within
	/// `max_shared_bytes` of workgroup shared memory.
	pub(in crate::runtime) fn from_params(
		flags: u32,
		ao_softness: f32,
		max_shared_bytes: u32,
	) -> Option<Self> {
		Self::from_params_with_f16(flags, ao_softness, max_shared_bytes, false)
	}

	/// Build a valid fusion spec with optional `f16` (`half4`) LDS staging.
	pub(in crate::runtime) fn from_params_with_f16(
		flags: u32,
		ao_softness: f32,
		max_shared_bytes: u32,
		use_f16: bool,
	) -> Option<Self> {
		if (flags & 3) == 0 || !(ao_softness.is_finite() && ao_softness > 0.0) {
			return None;
		}
		let step_px = ao_softness.round().max(1.0) as u32;
		if step_px == 0 || step_px > Self::MAX_STEP_PX {
			return None;
		}
		// Prefer 16x16 tiles for step_px=1 when LDS fits within half the device's
		// shared-memory budget (7.7 KiB fp16 / 13.1 KiB fp32 <= 24 KiB on Iris Xe:
		// cuts halo overdraw from 2.25x to 1.56x while keeping high EU occupancy);
		// fall back to 8x8 tiles on tighter budgets or step_px=2.
		let candidates = if step_px == 1 { [16, 8] } else { [8, 8] };
		for tile_dim in candidates {
			let spec = Self {
				flags: flags & 0xF,
				step_px,
				tile_dim,
				use_f16,
			};
			let budget = if tile_dim == 16 {
				max_shared_bytes / 2
			} else {
				max_shared_bytes
			};
			if spec.shared_memory_bytes() <= budget {
				return Some(spec);
			}
		}
		None
	}

	/// Halo apron width on each side of the core tile (`2 * step_px` for 5-tap blur).
	pub(in crate::runtime) const fn halo(&self) -> u32 {
		2 * self.step_px
	}

	/// Padded tile width/height in shared memory (`tile_dim + 2 * halo`).
	pub(in crate::runtime) const fn padded_dim(&self) -> u32 {
		self.tile_dim + 2 * self.halo()
	}

	/// Exact `groupshared` LDS footprint in bytes:
	/// fp32: `s_val` (16B) + `s_linz` (4B) + `s_horiz` (16B).
	/// fp16: `s_val` (8B)  + `s_linz` (4B) + `s_horiz` (8B).
	pub(in crate::runtime) const fn shared_memory_bytes(&self) -> u32 {
		let p = self.padded_dim();
		let t = self.tile_dim;
		if self.use_f16 {
			p * p * 12 + p * t * 8
		} else {
			p * p * 20 + p * t * 16
		}
	}

	/// Dispatch workgroup size `[tile_dim, tile_dim, 1]`.
	pub(in crate::runtime) const fn workgroup_size(&self) -> [u32; 3] {
		[self.tile_dim, self.tile_dim, 1]
	}

	/// Stable cache/artifact key for `JitFusion` publication.
	pub(in crate::runtime) fn artifact_key(&self) -> Vec<u8> {
		let mut key = Vec::with_capacity(36);
		key.extend_from_slice(b"oa.dna.ss_fused.v3:");
		key.extend_from_slice(&self.flags.to_le_bytes());
		key.extend_from_slice(&self.step_px.to_le_bytes());
		key.extend_from_slice(&self.tile_dim.to_le_bytes());
		key.push(u8::from(self.use_f16));
		key
	}

	/// Closed-loop `dna::tuning::RouteObservation` signature bucketed by power-of-two
	/// viewport extent so `.vkcache` observations generalize across small resizes.
	pub(in crate::runtime) fn route_signature(&self, half_width: u32, half_height: u32) -> u64 {
		let mut hasher = std::collections::hash_map::DefaultHasher::new();
		"oa.dna.render.ss_fused.route.v2".hash(&mut hasher);
		self.flags.hash(&mut hasher);
		self.step_px.hash(&mut hasher);
		self.tile_dim.hash(&mut hasher);
		self.use_f16.hash(&mut hasher);
		half_width.max(1).next_power_of_two().hash(&mut hasher);
		half_height.max(1).next_power_of_two().hash(&mut hasher);
		hasher.finish()
	}
}

/// Result of analyzing a [`PostFusionGraph`] for micro-fusion opportunities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::runtime) struct PostFusionPlan {
	/// Eliminated dead or fused ops count (2 dispatches + 2 barriers when SS fused).
	pub eliminated_dispatches: usize,
	pub eliminated_barriers: usize,
	/// Halo-tiled `groupshared` SSAO/SSGI+H/V-blur kernel spec when fusible.
	pub fused_ss: Option<FusedSsSpec>,
	/// Remaining unfused post stages in execution order.
	pub remaining_ops: Vec<PostOp>,
}

impl PostFusionPlan {
	/// Analyze `graph` for producer-consumer halo-tiled compute fusion within
	/// `max_shared_bytes` of device shared memory.
	pub(in crate::runtime) fn analyze(graph: &PostFusionGraph, max_shared_bytes: u32) -> Self {
		let has_ss = graph
			.ops
			.iter()
			.any(|op| matches!(op, PostOp::Ssao | PostOp::Ssgi));
		let blur_h = graph.ops.iter().find_map(|op| match *op {
			PostOp::BilateralBlurH { step_px } => Some(step_px),
			_ => None,
		});
		let blur_v = graph.ops.iter().find_map(|op| match *op {
			PostOp::BilateralBlurV { step_px } => Some(step_px),
			_ => None,
		});
		let fused_ss = match (has_ss, blur_h, blur_v) {
			(true, Some(sh), Some(sv)) if sh == sv => {
				FusedSsSpec::from_params(graph.flags, sh as f32, max_shared_bytes)
			}
			_ => None,
		};
		let (eliminated_dispatches, eliminated_barriers, remaining_ops) = if fused_ss.is_some() {
			let remaining = graph
				.ops
				.iter()
				.copied()
				.filter(|op| {
					!matches!(
						op,
						PostOp::Ssao
							| PostOp::Ssgi
							| PostOp::BilateralBlurH { .. }
							| PostOp::BilateralBlurV { .. }
					)
				})
				.collect();
			(2, 2, remaining)
		} else {
			(0, 0, graph.ops.clone())
		};
		Self {
			eliminated_dispatches,
			eliminated_barriers,
			fused_ss,
			remaining_ops,
		}
	}
}

/// Emit a self-contained halo-tiled `groupshared` Slang compute shader fusing
/// half-resolution SSAO/SSGI with separable horizontal + vertical depth-aware
/// bilateral blur into a single dispatch with compile-time dead-code elimination.
pub(in crate::runtime) fn emit_fused_ss_blur_slang(spec: &FusedSsSpec) -> String {
	let do_ao = (spec.flags & 1) != 0;
	let do_gi = (spec.flags & 2) != 0;
	let premultiplied = (spec.flags & 4) != 0;
	let gpu_exposure = (spec.flags & 8) != 0;
	let tile_dim = spec.tile_dim;
	let step_px = spec.step_px;
	let halo = spec.halo();
	let padded = spec.padded_dim();
	let lds_vec4 = if spec.use_f16 { "half4" } else { "float4" };
	let lds_scalar = if spec.use_f16 { "half" } else { "float" };

	format!(
		r#"// OA DNA generated halo-tiled groupshared fused SSAO/SSGI + H/V bilateral blur.
// Fuses 3 compute dispatches + 2 full-screen image barriers into 1 dispatch.
{brdf}
{lights}

static const bool OA_DO_AO = {do_ao};
static const bool OA_DO_GI = {do_gi};
static const bool OA_PREMULTIPLIED = {premultiplied};
static const bool OA_GPU_EXPOSURE = {gpu_exposure};
static const int OA_TILE_DIM = {tile_dim};
static const int OA_STEP_PX = {step_px};
static const int OA_HALO = {halo};
static const int OA_PADDED = {padded};

struct FusedSsPush {{
	uint full_width;
	uint full_height;
	uint half_width;
	uint half_height;
	uint flags;
	float occlusion_radius;
	float pc_exposure;
	float projection_x;
	float projection_y;
	float projection_zz;
	float projection_tz;
	float projection_zw;
	float projection_tw;
	float softness;
}};

[[vk::push_constant]] FusedSsPush pc;
[[vk::binding(0, 0)]] Sampler2D hdr_texture;
[[vk::binding(1, 0)]] Texture2D<float> scene_depth;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> exposure_state;
[[vk::binding(7, 0)]] RWTexture2D<float4> ss_a;
[[vk::binding(0, 1)]] ConstantBuffer<SceneLights> scene_lights;

groupshared {lds_vec4} s_val[OA_PADDED][OA_PADDED];
groupshared float  s_linz[OA_PADDED][OA_PADDED];
groupshared {lds_vec4} s_horiz[OA_PADDED][OA_TILE_DIM];

float active_exp_gain() {{
	if (OA_GPU_EXPOSURE) {{
		float gpu_exp = exposure_state[0].x;
		if (isfinite(gpu_exp) && gpu_exp > 0.0) {{
			return clamp(gpu_exp, 1e-7, 1e7);
		}}
	}}
	return max(pc.pc_exposure, 1e-7);
}}

float depth_at(int2 pixel, int2 size) {{
	if (any(pixel < 0) || any(pixel >= size)) {{
		return 0.0;
	}}
	return scene_depth.Load(int3(pixel, 0));
}}

float linear_z(float depth) {{
	return abs(fma(-depth, pc.projection_tw, pc.projection_tz)
		/ fma(depth, pc.projection_zw, -pc.projection_zz));
}}

float3 view_position(int2 pixel, int2 size, float depth) {{
	float2 ndc = 2.0 * ((float2(pixel) + 0.5) / float2(size)) - 1.0;
	float z = fma(-depth, pc.projection_tw, pc.projection_tz)
		/ fma(depth, pc.projection_zw, -pc.projection_zz);
	float w = fma(z, pc.projection_zw, pc.projection_tw);
	return float3(ndc * w / float2(pc.projection_x, pc.projection_y), z);
}}

float3 depth_tangent(int2 pixel, int2 axis, int2 size, float3 center) {{
	float near_depth = depth_at(pixel - axis, size);
	float far_depth = depth_at(pixel + axis, size);
	if (near_depth <= 0.0 && far_depth <= 0.0) {{
		return float3(0.0);
	}}
	float3 left = near_depth > 0.0 ? center - view_position(pixel - axis, size, near_depth) : float3(0.0);
	float3 right = far_depth > 0.0 ? view_position(pixel + axis, size, far_depth) - center : float3(0.0);
	return far_depth <= 0.0 || (near_depth > 0.0 && abs(left.z) < abs(right.z)) ? left : right;
}}

float3 sample_hdr_radiance(int2 tap, int2 size, float mip_level, float peak_limit) {{
	float2 tap_uv = (float2(tap) + 0.5) / float2(size);
	float4 sample_val = hdr_texture.SampleLevel(tap_uv, mip_level);
	float3 rgb = max(sample_val.rgb, 0.0);
	if (OA_PREMULTIPLIED && sample_val.a > 1e-3) {{
		rgb /= sample_val.a;
	}}
	float peak = max(rgb.r, max(rgb.g, rgb.b));
	if (peak > peak_limit) {{
		rgb *= peak_limit / peak;
	}}
	return rgb * sample_val.a;
}}

float4 eval_ss_sample(int2 half_px, int2 pixel, int2 size, float depth, float max_mip, float peak_limit) {{
	float3 center = view_position(pixel, size, depth);
	float base_radius = OA_DO_AO ? pc.occlusion_radius : 1.0;
	float radius_px = clamp(float(size.y) / 45.0, 5.0, 40.0) * base_radius;
	float clip_w = abs(fma(center.z, pc.projection_zw, pc.projection_tw));
	float pixel_height = 2.0 * clip_w / (abs(pc.projection_y) * float(size.y));
	float radius = radius_px * pixel_height;

	float3 dx = depth_tangent(pixel, int2(1, 0), size, center);
	float3 dy = depth_tangent(pixel, int2(0, 1), size, center);
	float3 normal = cross(dy, dx);
	float normal_len = length(normal);
	if (!(normal_len > 0.0) || max(abs(dx.z), abs(dy.z)) > radius) {{
		return float4(0.0, 0.0, 0.0, 0.0);
	}}
	normal *= (normal.z < 0.0 ? -1.0 : 1.0) / normal_len;

	const float2 directions[12] = {{
		float2(1.0, 0.0), float2(0.8660254, 0.5), float2(0.5, 0.8660254),
		float2(0.0, 1.0), float2(-0.5, 0.8660254), float2(-0.8660254, 0.5),
		float2(-1.0, 0.0), float2(-0.8660254, -0.5), float2(-0.5, -0.8660254),
		float2(0.0, -1.0), float2(0.5, -0.8660254), float2(0.8660254, -0.5),
	}};
	bool temporal_half = (pc.flags & 16u) != 0u;
	uint frame_idx = (pc.flags >> 8u) & 63u;
	int phase = ((half_px.x & 1) + (half_px.y & 1) * 2) * 3;
	float cos_r = 1.0;
	float sin_r = 0.0;
	float ring_jitter = 0.0;
	if (temporal_half) {{
		float2 fp = float2(half_px) + 5.588238 * float(frame_idx);
		float ign = fract(52.9829189 * fract(dot(fp, float2(0.06711056, 0.00583715))));
		float angle = ign * 6.2831853;
		cos_r = cos(angle);
		sin_r = sin(angle);
		ring_jitter = fract(ign * 1.61803399) * 0.25 - 0.125;
	}}
	int inner_count = temporal_half ? 6 : 12;
	int inner_stride = temporal_half ? 2 : 1;
	float obscurance = 0.0;
	float3 bounce = float3(0.0);
	float gi_mip = min(1.0, max_mip);
	for (int i = 0; i < inner_count; ++i) {{
		float ring = ((i & 1) == 0 ? 0.45 : 0.90) + ring_jitter;
		float2 base_dir = directions[(i * inner_stride + phase) % 12];
		float2 dir = temporal_half
			? float2(base_dir.x * cos_r - base_dir.y * sin_r, base_dir.x * sin_r + base_dir.y * cos_r)
			: base_dir;
		int2 tap = pixel + int2(round(radius_px * ring * dir));
		float tap_depth = depth_at(tap, size);
		if (tap_depth > 0.0) {{
			float3 delta = view_position(tap, size, tap_depth) - center;
			float dist = length(delta);
			float horizon = dot(normal, delta) / max(dist, radius * 0.001);
			float falloff = 1.0 - smoothstep(0.25, 1.0, dist / radius);
			if (OA_DO_AO) {{
				obscurance += saturate((horizon - 0.10) * 2.0) * falloff;
			}}
			if (OA_DO_GI && horizon > 0.05) {{
				float gi_weight = saturate(horizon - 0.05) * falloff;
				if (gi_weight > 0.0) {{
					bounce += sample_hdr_radiance(tap, size, gi_mip, peak_limit) * gi_weight;
				}}
			}}
		}}
	}}
	float inv_samples = 1.0 / float(inner_count);
	if (OA_DO_GI) {{
		float wide_px = clamp(float(size.y) / 14.0, 12.0, 96.0) * max(scene_lights.indirect_radius, 0.25);
		float wide_radius = wide_px * pixel_height * 2.5;
		float wide_mip = min(2.5, max_mip);
		int wide_count = temporal_half ? 4 : 8;
		float3 wide_bounce = float3(0.0);
		for (int i = 0; i < wide_count; ++i) {{
			float ring = ((i & 1) == 0 ? 0.55 : 1.0) + ring_jitter;
			float2 base_dir = directions[(i * 3 + 1 + phase) % 12];
			float2 dir = temporal_half
				? float2(base_dir.x * cos_r - base_dir.y * sin_r, base_dir.x * sin_r + base_dir.y * cos_r)
				: base_dir;
			int2 tap = pixel + int2(round(wide_px * ring * dir));
			float tap_depth = depth_at(tap, size);
			if (tap_depth > 0.0) {{
				float3 delta = view_position(tap, size, tap_depth) - center;
				float dist = length(delta);
				float horizon = dot(normal, delta) / max(dist, wide_radius * 0.001);
				if (horizon > 0.04) {{
					float falloff = 1.0 - smoothstep(0.15, 1.0, dist / wide_radius);
					wide_bounce += sample_hdr_radiance(tap, size, wide_mip, peak_limit)
						* (saturate(horizon - 0.04) * falloff);
				}}
			}}
		}}
		bounce = bounce * (1.25 * inv_samples) + wide_bounce * (1.35 / float(wide_count));
	}}
	return float4(OA_DO_GI ? bounce : float3(0.0), OA_DO_AO ? (obscurance * (2.0 * inv_samples)) : 0.0);
}}

[shader("compute")]
[numthreads({tile_dim}, {tile_dim}, 1)]
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {{
	int2 half_size = int2(int(pc.half_width), int(pc.half_height));
	int2 full_size = int2(int(pc.full_width), int(pc.full_height));
	int2 tile_origin = int2(gid.xy) * OA_TILE_DIM - int2(OA_HALO, OA_HALO);
	uint flat_tid = ltid.y * uint(OA_TILE_DIM) + ltid.x;
	uint stride = uint(OA_TILE_DIM * OA_TILE_DIM);

	uint hw, hh, mip_levels;
	hdr_texture.GetDimensions(0, hw, hh, mip_levels);
	float max_mip = float(max(mip_levels, 1u) - 1u);
	float peak_limit = 8.0 / active_exp_gain();

	// Stage 1: cooperatively evaluate SSAO/SSGI + linear depth into groupshared halo tile.
	uint padded_total = uint(OA_PADDED * OA_PADDED);
	for (uint idx = flat_tid; idx < padded_total; idx += stride) {{
		uint lx = idx % uint(OA_PADDED);
		uint ly = idx / uint(OA_PADDED);
		int2 half_px = clamp(tile_origin + int2(int(lx), int(ly)), int2(0, 0), half_size - 1);
		int2 pixel = min(half_px * 2, full_size - 1);
		float depth = depth_at(pixel, full_size);
		if (depth <= 0.0) {{
			s_val[ly][lx] = {lds_vec4}(0.0, 0.0, 0.0, 0.0);
			s_linz[ly][lx] = -1.0;
		}} else {{
			s_linz[ly][lx] = linear_z(depth);
			s_val[ly][lx] = {lds_vec4}(eval_ss_sample(half_px, pixel, full_size, depth, max_mip, peak_limit));
		}}
	}}
	GroupMemoryBarrierWithGroupSync();

	const float kernel_w[3] = {{ 1.0, 0.65, 0.25 }};
	float soft_sat = saturate(pc.softness);

	// Stage 2: horizontal 5-tap depth-aware bilateral blur in pure LDS.
	uint horiz_total = uint(OA_PADDED * OA_TILE_DIM);
	for (uint idx = flat_tid; idx < horiz_total; idx += stride) {{
		uint tx = idx % uint(OA_TILE_DIM);
		uint ly = idx / uint(OA_TILE_DIM);
		int cx = int(tx) + OA_HALO;
		float center_z = s_linz[ly][cx];
		{lds_vec4} center_val = s_val[ly][cx];
		if (center_z < 0.0 || pc.softness <= 0.0) {{
			s_horiz[ly][tx] = center_val;
		}} else {{
			float depth_sigma = max(center_z * 0.035, 0.02);
			float inv_2sigma2 = 1.0 / (2.0 * depth_sigma * depth_sigma);
			{lds_vec4} sum = center_val;
			{lds_scalar} w_sum = {lds_scalar}(1.0);
			[unroll] for (int k = 1; k <= 2; ++k) {{
				[unroll] for (int s = -1; s <= 1; s += 2) {{
					int tap_x = cx + k * OA_STEP_PX * s;
					float tap_z = s_linz[ly][tap_x];
					if (tap_z >= 0.0) {{
						float dz = abs(tap_z - center_z);
						{lds_scalar} w = {lds_scalar}(kernel_w[k] * soft_sat * exp(-dz * dz * inv_2sigma2));
						sum += s_val[ly][tap_x] * w;
						w_sum += w;
					}}
				}}
			}}
			s_horiz[ly][tx] = sum * {lds_scalar}(rcp(max(float(w_sum), 1e-5)));
		}}
	}}
	GroupMemoryBarrierWithGroupSync();

	// Stage 3: vertical 5-tap depth-aware bilateral blur in pure LDS -> single DRAM write.
	int2 out_px = int2(gid.xy) * OA_TILE_DIM + int2(ltid.xy);
	if (out_px.x >= half_size.x || out_px.y >= half_size.y) {{
		return;
	}}
	uint tx = ltid.x;
	int cy = int(ltid.y) + OA_HALO;
	float center_z = s_linz[cy][tx + uint(OA_HALO)];
	{lds_vec4} center_val = s_horiz[cy][tx];
	if (center_z < 0.0 || pc.softness <= 0.0) {{
		ss_a[out_px] = float4(center_val);
		return;
	}}
	float depth_sigma = max(center_z * 0.035, 0.02);
	float inv_2sigma2 = 1.0 / (2.0 * depth_sigma * depth_sigma);
	{lds_vec4} sum = center_val;
	{lds_scalar} w_sum = {lds_scalar}(1.0);
	[unroll] for (int k = 1; k <= 2; ++k) {{
		[unroll] for (int s = -1; s <= 1; s += 2) {{
			int tap_y = cy + k * OA_STEP_PX * s;
			float tap_z = s_linz[tap_y][tx + uint(OA_HALO)];
			if (tap_z >= 0.0) {{
				float dz = abs(tap_z - center_z);
				{lds_scalar} w = {lds_scalar}(kernel_w[k] * soft_sat * exp(-dz * dz * inv_2sigma2));
				sum += s_horiz[tap_y][tx] * w;
				w_sum += w;
			}}
		}}
	}}
	ss_a[out_px] = float4(sum) * rcp(max(float(w_sum), 1e-5));
}}
"#,
		brdf = BRDF_SLANG,
		lights = LIGHTS_SLANG,
	)
}

#[cfg(test)]
#[path = "../../../../../test/rs/lib/runtime/render_fusion_unit.rs"]
mod tests;
