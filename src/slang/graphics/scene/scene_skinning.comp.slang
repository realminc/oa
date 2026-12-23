// GPU 4-influence linear-blend skinning (LBS) compute kernel.
//
// Reads immutable bind-pose vertices (56-byte SurfaceVertex layout) and
// per-skinned-vertex SkinVertexRecord entries, blends up to 4 row-major bone
// matrices from the per-frame palette, and writes deformed position, normal,
// and optional tangent into the per-slot device-local vertex buffer.
//
// Matches src/rs/lib/anim/skin.rs (row-vector p' = p * M_skin) exactly.

struct SurfaceVertex {
	float px, py, pz;
	float nx, ny, nz;
	float u0, v0;
	float cx, cy, cz, cw;
	float u1, v1;
};

struct SkinVertexRecord {
	uint dst_vertex;
	uint palette_base;
	uint palette_len;
	// bit 0: transform tangent xyz in (cx, cy, cz) preserving handedness cw.
	uint flags;
	uint4 joints;
	float4 weights;
};

struct SkinMatrix {
	float4 r0;
	float4 r1;
	float4 r2;
	float4 r3;
};

struct SceneSkinningPush {
	uint record_count;
};

[[vk::push_constant]] SceneSkinningPush pc;
[[vk::binding(0, 0)]] StructuredBuffer<SurfaceVertex> bind_vertices;
[[vk::binding(1, 0)]] StructuredBuffer<SkinVertexRecord> records;
[[vk::binding(2, 0)]] StructuredBuffer<SkinMatrix> palette;
[[vk::binding(3, 0)]] RWStructuredBuffer<SurfaceVertex> out_vertices;

static const uint SKIN_FLAG_TANGENTS = 1u;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
	uint i = tid.x;
	if (i >= pc.record_count) {
		return;
	}
	SkinVertexRecord rec = records[i];
	SurfaceVertex v = bind_vertices[rec.dst_vertex];

	float4 m0 = float4(0.0);
	float4 m1 = float4(0.0);
	float4 m2 = float4(0.0);
	float4 m3 = float4(0.0);
	bool applied = false;

	[unroll] for (uint lane = 0; lane < 4; ++lane) {
		float w = rec.weights[lane];
		uint j = rec.joints[lane];
		if (w > 0.0 && j < rec.palette_len) {
			SkinMatrix pm = palette[rec.palette_base + j];
			m0 += pm.r0 * w;
			m1 += pm.r1 * w;
			m2 += pm.r2 * w;
			m3 += pm.r3 * w;
			applied = true;
		}
	}

	if (!applied) {
		out_vertices[rec.dst_vertex] = v;
		return;
	}

	// Row-vector position transform: p * M
	float3 p = float3(v.px, v.py, v.pz);
	float3 sp = p.x * m0.xyz + p.y * m1.xyz + p.z * m2.xyz + m3.xyz;
	v.px = sp.x;
	v.py = sp.y;
	v.pz = sp.z;

	// Direction transform for normal (upper 3x3) + safe renormalization.
	float3 n = float3(v.nx, v.ny, v.nz);
	float3 sn = n.x * m0.xyz + n.y * m1.xyz + n.z * m2.xyz;
	float n_len_sq = dot(sn, sn);
	if (n_len_sq > 1.0e-12) {
		sn *= rsqrt(n_len_sq);
		v.nx = sn.x;
		v.ny = sn.y;
		v.nz = sn.z;
	}

	if ((rec.flags & SKIN_FLAG_TANGENTS) != 0u) {
		float3 t = float3(v.cx, v.cy, v.cz);
		float3 st = t.x * m0.xyz + t.y * m1.xyz + t.z * m2.xyz;
		float t_len_sq = dot(st, st);
		if (t_len_sq > 1.0e-12) {
			st *= rsqrt(t_len_sq);
			v.cx = st.x;
			v.cy = st.y;
			v.cz = st.z;
		}
	}

	out_vertices[rec.dst_vertex] = v;
}
