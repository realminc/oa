// Scene instance propagation — produces the per-node instance stream the
// Surface vertex stage fetches through its instance-rate vertex binding.
//
// The host uploads local affine transforms and parent links; each invocation
// walks the parent chain to compose the world transform, derives the normal
// matrix, and writes the 96-byte record matching SURFACE_INSTANCE_STRIDE in
// src/rs/lib/runtime/device/logical/pipeline.rs. Rows follow OA's row-vector
// convention: world_position = dot(mesh-local position, world column).

struct SceneNodeRecord {
	float4 local_x;
	float4 local_y;
	float4 local_z;
	// aux.x is the parent index in the same table, or SCENE_NODE_NONE.
	// aux.y is the node's hierarchy depth (0 for roots).
	uint4 aux;
};

struct SceneInstanceRecord {
	float4 world_x;
	float4 world_y;
	float4 world_z;
	// Rows of the linear inverse; normal_x.w carries the tangent handedness
	// sign: +1/-1 for GLB tangents (negative on reflected worlds), 0 otherwise.
	float4 normal_x;
	float4 normal_y;
	float4 normal_z;
};

struct SceneInstancesPush {
	uint node_count;
	uint tangents;
	uint target_depth;
};

[[vk::push_constant]] SceneInstancesPush pc;
[[vk::binding(0, 0)]] StructuredBuffer<SceneNodeRecord> nodes;
[[vk::binding(1, 0)]] RWStructuredBuffer<SceneInstanceRecord> instances;

static const uint SCENE_NODE_NONE = 0xFFFFFFFFu;
// Matches vlm::INVERSE_TOLERANCE (f32::EPSILON * 32).
static const float SINGULAR_TOLERANCE = 3.814697265625e-6;

// Rebuild the row-major affine from its three stored columns; row 3 holds the
// translation and the omitted column is the constant (0, 0, 0, 1).
float4x4 local_matrix(SceneNodeRecord r) {
	float4x4 m;
	m[0] = float4(r.local_x.x, r.local_y.x, r.local_z.x, 0.0);
	m[1] = float4(r.local_x.y, r.local_y.y, r.local_z.y, 0.0);
	m[2] = float4(r.local_x.z, r.local_y.z, r.local_z.z, 0.0);
	m[3] = float4(r.local_x.w, r.local_y.w, r.local_z.w, 1.0);
	return m;
}

float4x4 instance_matrix(SceneInstanceRecord r) {
	float4x4 m;
	m[0] = float4(r.world_x.x, r.world_y.x, r.world_z.x, 0.0);
	m[1] = float4(r.world_x.y, r.world_y.y, r.world_z.y, 0.0);
	m[2] = float4(r.world_x.z, r.world_y.z, r.world_z.z, 0.0);
	m[3] = float4(r.world_x.w, r.world_y.w, r.world_z.w, 1.0);
	return m;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
	uint i = tid.x;
	if (i >= pc.node_count) {
		return;
	}
	SceneNodeRecord record = nodes[i];
	if (record.aux.y != pc.target_depth) {
		return;
	}
	float4x4 world = local_matrix(record);
	uint parent = record.aux.x;
	if (parent != SCENE_NODE_NONE) {
		world = mul(world, instance_matrix(instances[parent]));
	}
	SceneInstanceRecord output;
	output.world_x = float4(world[0].x, world[1].x, world[2].x, world[3].x);
	output.world_y = float4(world[0].y, world[1].y, world[2].y, world[3].y);
	output.world_z = float4(world[0].z, world[1].z, world[2].z, world[3].z);

	// Normal transform is inverse-transpose of the linear part; rows of the
	// inverse are the cofactor columns over the determinant.
	float3 r0 = world[0].xyz;
	float3 r1 = world[1].xyz;
	float3 r2 = world[2].xyz;
	float3 c0 = cross(r1, r2);
	float3 c1 = cross(r2, r0);
	float3 c2 = cross(r0, r1);
	float det = dot(r0, c0);
	if (abs(det) > SINGULAR_TOLERANCE) {
		float inv_det = 1.0 / det;
		output.normal_x = float4(float3(c0.x, c1.x, c2.x) * inv_det, 0.0);
		output.normal_y = float4(float3(c0.y, c1.y, c2.y) * inv_det, 0.0);
		output.normal_z = float4(float3(c0.z, c1.z, c2.z) * inv_det, 0.0);
	} else {
		// Singular worlds are rejected on the host for drawn nodes; unused
		// records still get a finite fallback.
		output.normal_x = float4(1.0, 0.0, 0.0, 0.0);
		output.normal_y = float4(0.0, 1.0, 0.0, 0.0);
		output.normal_z = float4(0.0, 0.0, 1.0, 0.0);
	}
	if (pc.tangents != 0) {
		output.normal_x.w = det < 0.0 ? -1.0 : 1.0;
	}
	instances[i] = output;
}
