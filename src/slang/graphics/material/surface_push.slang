// 128-byte ABI shared by the Surface graphics stages.
struct SurfacePush {
	row_major float4x4 world_to_clip;
	row_major float3x4 world_to_mesh;
	uint face_pass; // 0 = all, 1 = back, 2 = front
	uint peel_previous;
	uint material_index;
	uint _pad;
};

[[vk::push_constant]] SurfacePush pc;
