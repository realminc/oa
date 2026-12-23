// SceneGrid fragment — ground-quad grid lines for 3-D inspection.
//
// Receives the interpolated world position from the vertex stage and draws
// anti-aliased minor/major tiers plus X/Z axes in the quad's XZ plane.
// Coverage uses screen-space derivatives, so lines hold a constant pixel
// width and dense tiers fade out instead of aliasing. A radial fade empties
// the quad toward its edge. Fully transparent fragments discard so they
// neither write depth nor blend — the plane occludes scene geometry only
// along its lines.
//
// The palette arrives as display-referred 0xRRGGBBAA sRGB and is written
// unmodified: the grid draws into the resolved display target after the
// ScenePost pass, so post FX never fringes or darkens the lines.

struct SceneGridPush {
	row_major float4x4 model_view_projection;
	float4 grid;   // spacing, major_every, fade_inner, fade_outer
	float4 origin; // center_x, center_z, plane_y, unused
	uint4 colors;  // minor_rgba, major_rgba, axis_x_rgba, axis_z_rgba
};

[[vk::push_constant]] SceneGridPush pc;

struct SceneGridVertexOutput {
	float4 sv_position    : SV_Position;
	float3 world_position : TEXCOORD0;
};

float4 unpack_rgba(uint rgba) {
	return float4(
		float((rgba >> 24) & 0xff) / 255.0,
		float((rgba >> 16) & 0xff) / 255.0,
		float((rgba >> 8) & 0xff) / 255.0,
		float(rgba & 0xff) / 255.0);
}

// The same pixel falloff as ui/canvas_grid.frag.slang, evaluated after
// converting world distance to pixel distance.
float2 line_coverage(float2 distance_to_line) {
	const float thickness = 2.0;
	return 1.0 - smoothstep(
		max(0.0, thickness * 0.5 - 0.75),
		thickness * 0.5 + 0.75,
		distance_to_line);
}

float grid_coverage(float2 point, float2 footprint, float spacing) {
	float2 distance_to_line = abs(frac(point / spacing + 0.5) - 0.5) * spacing;
	float2 coverage = line_coverage(distance_to_line / footprint);
	// Attenuate each family as its projected spacing approaches a pixel.
	// This keeps dense lines at the horizon from turning into a bright sheet.
	coverage *= smoothstep(1.0, 3.0, spacing / footprint);
	return max(coverage.x, coverage.y);
}

// Source-over composite of one premultiplied layer scaled by `coverage`.
float4 over(float4 dst, float4 rgba, float coverage) {
	float a = rgba.a * coverage;
	float4 src = float4(rgba.rgb * a, a);
	return src + dst * (1.0 - src.a);
}

[shader("fragment")]
float4 main(SceneGridVertexOutput input) : SV_Target0 {
	float2 point = input.world_position.xz;
	float spacing = pc.grid.x;
	float major = pc.grid.y;

	float2 footprint = max(fwidth(point), float2(1e-6, 1e-6));
	// The X axis lies at z == 0 and the Z axis lies at x == 0.
	float2 axes = line_coverage(abs(point) / footprint);
	float fade = 1.0 - smoothstep(pc.grid.z, pc.grid.w, distance(point, pc.origin.xy));

	float4 color = float4(0.0, 0.0, 0.0, 0.0);
	color = over(color, unpack_rgba(pc.colors.x), grid_coverage(point, footprint, spacing) * fade);
	if (major > 1.0) {
		color = over(color, unpack_rgba(pc.colors.y), grid_coverage(point, footprint, spacing * major) * fade);
	}
	color = over(color, unpack_rgba(pc.colors.z), axes.y * fade);
	color = over(color, unpack_rgba(pc.colors.w), axes.x * fade);

	if (color.a < 0.5 / 255.0) {
		discard;
	}
	return color;
}
