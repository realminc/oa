// OA donor Keccak-f[1600], adapted to uint2 lanes so the kernel does not
// require Vulkan shaderInt64.

static const uint RC_LO[24] = {
	0x00000001u, 0x00008082u, 0x0000808au, 0x80008000u,
	0x0000808bu, 0x80000001u, 0x80008081u, 0x00008009u,
	0x0000008au, 0x00000088u, 0x80008009u, 0x8000000au,
	0x8000808bu, 0x0000008bu, 0x00008089u, 0x00008003u,
	0x00008002u, 0x00000080u, 0x0000800au, 0x8000000au,
	0x80008081u, 0x00008080u, 0x80000001u, 0x80008008u
};

static const uint RC_HI[24] = {
	0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
	0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
	0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
	0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u,
	0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
	0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u
};

static const uint ROT[25] = {
	0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43,
	25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14
};

uint2 rotl64(uint2 value, uint shift) {
	if (shift == 0) return value;
	if (shift >= 32) {
		value = uint2(value.y, value.x);
		shift -= 32;
	}
	if (shift == 0) return value;
	return uint2(
		(value.x << shift) | (value.y >> (32 - shift)),
		(value.y << shift) | (value.x >> (32 - shift))
	);
}

// Compile-time constant 64-bit left rotations split by half (<32 vs >32)
// so SPIR-V emits pure bitshifts with zero branches.
uint2 rotl64_lo(uint2 v, uint s) {
	return uint2((v.x << s) | (v.y >> (32u - s)), (v.y << s) | (v.x >> (32u - s)));
}

uint2 rotl64_hi(uint2 v, uint s) {
	uint r = s - 32u;
	return uint2((v.y << r) | (v.x >> (32u - r)), (v.x << r) | (v.y >> (32u - r)));
}

// Round constant lookup without copying a 24-entry local array onto the stack.
uint2 keccak_rc(uint round) {
	switch (round) {
		case 0u:  return uint2(0x00000001u, 0x00000000u);
		case 1u:  return uint2(0x00008082u, 0x00000000u);
		case 2u:  return uint2(0x0000808au, 0x80000000u);
		case 3u:  return uint2(0x80008000u, 0x80000000u);
		case 4u:  return uint2(0x0000808bu, 0x00000000u);
		case 5u:  return uint2(0x80000001u, 0x00000000u);
		case 6u:  return uint2(0x80008081u, 0x80000000u);
		case 7u:  return uint2(0x00008009u, 0x80000000u);
		case 8u:  return uint2(0x0000008au, 0x00000000u);
		case 9u:  return uint2(0x00000088u, 0x00000000u);
		case 10u: return uint2(0x80008009u, 0x00000000u);
		case 11u: return uint2(0x8000000au, 0x00000000u);
		case 12u: return uint2(0x8000808bu, 0x00000000u);
		case 13u: return uint2(0x0000008bu, 0x80000000u);
		case 14u: return uint2(0x00008089u, 0x80000000u);
		case 15u: return uint2(0x00008003u, 0x80000000u);
		case 16u: return uint2(0x00008002u, 0x80000000u);
		case 17u: return uint2(0x00000080u, 0x80000000u);
		case 18u: return uint2(0x0000800au, 0x00000000u);
		case 19u: return uint2(0x8000000au, 0x80000000u);
		case 20u: return uint2(0x80008081u, 0x80000000u);
		case 21u: return uint2(0x00008080u, 0x80000000u);
		case 22u: return uint2(0x80000001u, 0x00000000u);
		default:  return uint2(0x80008008u, 0x80000000u);
	}
}

void keccak_f1600_u32(inout uint2 state[25]) {
	uint2 a0  = state[0],  a1  = state[1],  a2  = state[2],  a3  = state[3],  a4  = state[4];
	uint2 a5  = state[5],  a6  = state[6],  a7  = state[7],  a8  = state[8],  a9  = state[9];
	uint2 a10 = state[10], a11 = state[11], a12 = state[12], a13 = state[13], a14 = state[14];
	uint2 a15 = state[15], a16 = state[16], a17 = state[17], a18 = state[18], a19 = state[19];
	uint2 a20 = state[20], a21 = state[21], a22 = state[22], a23 = state[23], a24 = state[24];

	for (uint round = 0u; round < 24u; ++round) {
		uint2 c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
		uint2 c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
		uint2 c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
		uint2 c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
		uint2 c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;

		uint2 d0 = c4 ^ rotl64_lo(c1, 1u);
		uint2 d1 = c0 ^ rotl64_lo(c2, 1u);
		uint2 d2 = c1 ^ rotl64_lo(c3, 1u);
		uint2 d3 = c2 ^ rotl64_lo(c4, 1u);
		uint2 d4 = c3 ^ rotl64_lo(c0, 1u);

		uint2 b0  = a0 ^ d0;
		uint2 b10 = rotl64_lo(a1  ^ d1, 1u);
		uint2 b20 = rotl64_hi(a2  ^ d2, 62u);
		uint2 b5  = rotl64_lo(a3  ^ d3, 28u);
		uint2 b15 = rotl64_lo(a4  ^ d4, 27u);

		uint2 b16 = rotl64_hi(a5  ^ d0, 36u);
		uint2 b1  = rotl64_hi(a6  ^ d1, 44u);
		uint2 b11 = rotl64_lo(a7  ^ d2, 6u);
		uint2 b21 = rotl64_hi(a8  ^ d3, 55u);
		uint2 b6  = rotl64_lo(a9  ^ d4, 20u);

		uint2 b7  = rotl64_lo(a10 ^ d0, 3u);
		uint2 b17 = rotl64_lo(a11 ^ d1, 10u);
		uint2 b2  = rotl64_hi(a12 ^ d2, 43u);
		uint2 b12 = rotl64_lo(a13 ^ d3, 25u);
		uint2 b22 = rotl64_hi(a14 ^ d4, 39u);

		uint2 b23 = rotl64_hi(a15 ^ d0, 41u);
		uint2 b8  = rotl64_hi(a16 ^ d1, 45u);
		uint2 b18 = rotl64_lo(a17 ^ d2, 15u);
		uint2 b3  = rotl64_lo(a18 ^ d3, 21u);
		uint2 b13 = rotl64_lo(a19 ^ d4, 8u);

		uint2 b14 = rotl64_lo(a20 ^ d0, 18u);
		uint2 b24 = rotl64_lo(a21 ^ d1, 2u);
		uint2 b9  = rotl64_hi(a22 ^ d2, 61u);
		uint2 b19 = rotl64_hi(a23 ^ d3, 56u);
		uint2 b4  = rotl64_lo(a24 ^ d4, 14u);

		a0  = b0  ^ (~b1  & b2);
		a1  = b1  ^ (~b2  & b3);
		a2  = b2  ^ (~b3  & b4);
		a3  = b3  ^ (~b4  & b0);
		a4  = b4  ^ (~b0  & b1);

		a5  = b5  ^ (~b6  & b7);
		a6  = b6  ^ (~b7  & b8);
		a7  = b7  ^ (~b8  & b9);
		a8  = b8  ^ (~b9  & b5);
		a9  = b9  ^ (~b5  & b6);

		a10 = b10 ^ (~b11 & b12);
		a11 = b11 ^ (~b12 & b13);
		a12 = b12 ^ (~b13 & b14);
		a13 = b13 ^ (~b14 & b10);
		a14 = b14 ^ (~b10 & b11);

		a15 = b15 ^ (~b16 & b17);
		a16 = b16 ^ (~b17 & b18);
		a17 = b17 ^ (~b18 & b19);
		a18 = b18 ^ (~b19 & b15);
		a19 = b19 ^ (~b15 & b16);

		a20 = b20 ^ (~b21 & b22);
		a21 = b21 ^ (~b22 & b23);
		a22 = b22 ^ (~b23 & b24);
		a23 = b23 ^ (~b24 & b20);
		a24 = b24 ^ (~b20 & b21);

		a0 ^= keccak_rc(round);
	}

	state[0]  = a0;  state[1]  = a1;  state[2]  = a2;  state[3]  = a3;  state[4]  = a4;
	state[5]  = a5;  state[6]  = a6;  state[7]  = a7;  state[8]  = a8;  state[9]  = a9;
	state[10] = a10; state[11] = a11; state[12] = a12; state[13] = a13; state[14] = a14;
	state[15] = a15; state[16] = a16; state[17] = a17; state[18] = a18; state[19] = a19;
	state[20] = a20; state[21] = a21; state[22] = a22; state[23] = a23; state[24] = a24;
}
