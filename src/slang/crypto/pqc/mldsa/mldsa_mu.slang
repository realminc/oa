// FIPS 204 public-input mu derivation:
//   tr = SHAKE256(ek, 64)
//   mu = SHAKE256(tr || M', 64)
//
// Zero groupshared memory; one invocation processes one batch row using a
// statically indexed register-local Keccak-f[1600] state and word-rate buffer
// absorbs. Public data only.
import keccak;
import shake;

// Static-indexed XOR into the 17-lane (34-word) SHAKE-256 rate so `st[25]`
// remains in SSA registers with zero dynamic local-array indexing.
void mu_xor_word(inout uint2 st[25], uint word_idx, uint value) {
	switch (word_idx) {
		case 0u:  st[0].x  ^= value; break;
		case 1u:  st[0].y  ^= value; break;
		case 2u:  st[1].x  ^= value; break;
		case 3u:  st[1].y  ^= value; break;
		case 4u:  st[2].x  ^= value; break;
		case 5u:  st[2].y  ^= value; break;
		case 6u:  st[3].x  ^= value; break;
		case 7u:  st[3].y  ^= value; break;
		case 8u:  st[4].x  ^= value; break;
		case 9u:  st[4].y  ^= value; break;
		case 10u: st[5].x  ^= value; break;
		case 11u: st[5].y  ^= value; break;
		case 12u: st[6].x  ^= value; break;
		case 13u: st[6].y  ^= value; break;
		case 14u: st[7].x  ^= value; break;
		case 15u: st[7].y  ^= value; break;
		case 16u: st[8].x  ^= value; break;
		case 17u: st[8].y  ^= value; break;
		case 18u: st[9].x  ^= value; break;
		case 19u: st[9].y  ^= value; break;
		case 20u: st[10].x ^= value; break;
		case 21u: st[10].y ^= value; break;
		case 22u: st[11].x ^= value; break;
		case 23u: st[11].y ^= value; break;
		case 24u: st[12].x ^= value; break;
		case 25u: st[12].y ^= value; break;
		case 26u: st[13].x ^= value; break;
		case 27u: st[13].y ^= value; break;
		case 28u: st[14].x ^= value; break;
		case 29u: st[14].y ^= value; break;
		case 30u: st[15].x ^= value; break;
		case 31u: st[15].y ^= value; break;
		case 32u: st[16].x ^= value; break;
		case 33u: st[16].y ^= value; break;
		default: break;
	}
}

void mu_absorb_byte(inout uint2 st[25], inout uint pos, uint value) {
	mu_xor_word(st, pos >> 2u, (value & 255u) << ((pos & 3u) * 8u));
	++pos;
	if (pos == 136u) {
		keccak_f1600_u32(st);
		pos = 0u;
	}
}

// Requires (pos & 3u) == 0u.
void mu_absorb_word(inout uint2 st[25], inout uint pos, uint value) {
	mu_xor_word(st, pos >> 2u, value);
	pos += 4u;
	if (pos == 136u) {
		keccak_f1600_u32(st);
		pos = 0u;
	}
}

void mu_absorb_buffer(
	inout uint2 st[25],
	inout uint pos,
	RWByteAddressBuffer buffer,
	uint base,
	uint length
) {
	uint i = 0u;
	while (i < length && (pos & 3u) != 0u) {
		uint address = base + i;
		mu_absorb_byte(st, pos, buffer.Load(address & ~3u) >> ((address & 3u) * 8u));
		++i;
	}
	uint rem = (base + i) & 3u;
	if (rem == 0u) {
		for (; i + 4u <= length; i += 4u) {
			mu_absorb_word(st, pos, buffer.Load(base + i));
		}
	} else {
		uint lo_shift = rem * 8u;
		uint hi_shift = 32u - lo_shift;
		uint aligned = (base + i) & ~3u;
		uint prev = (i + 4u <= length) ? buffer.Load(aligned) : 0u;
		for (; i + 4u <= length; i += 4u) {
			aligned += 4u;
			uint next = buffer.Load(aligned);
			mu_absorb_word(st, pos, (prev >> lo_shift) | (next << hi_shift));
			prev = next;
		}
	}
	for (; i < length; ++i) {
		uint address = base + i;
		mu_absorb_byte(st, pos, buffer.Load(address & ~3u) >> ((address & 3u) * 8u));
	}
}

bool mldsa_mu(
	uint parameter_set,
	RWByteAddressBuffer public_key, uint pk_base, uint pk_length,
	RWByteAddressBuffer payload, uint payload_base, uint payload_length,
	RWByteAddressBuffer context, uint context_base, uint context_length,
	uint4 head, uint head_length,
	RWByteAddressBuffer mu, uint mu_base
) {
	uint pk_len = parameter_set == 44u ? 1312u : parameter_set == 65u ? 1952u : parameter_set == 87u ? 2592u : 0u;
	if (pk_len == 0u || pk_length != pk_len || context_length > 255u || head_length > 16u) return false;
	if (!pqc_buffer_range(public_key, pk_base, pk_length)
		|| !pqc_buffer_range(payload, payload_base, payload_length)
		|| !pqc_buffer_range(context, context_base, context_length)
		|| !pqc_buffer_range(mu, mu_base, 64u)) return false;

	// Stage A: tr = SHAKE256(ek, 64).
	// Every FIPS 204 public key length (1312, 1952, 2592) is a multiple of 32 bytes.
	uint2 st[25];
	[unroll] for (uint i = 0u; i < 25u; ++i) st[i] = uint2(0u, 0u);

	if ((pk_base & 3u) == 0u) {
		uint full_blocks = parameter_set == 44u ? 9u : (parameter_set == 65u ? 14u : 19u);
		for (uint blk = 0u; blk < full_blocks; ++blk) {
			uint blk_base = pk_base + blk * 136u;
			[unroll] for (uint j = 0u; j < 17u; ++j) {
				uint a = blk_base + j * 8u;
				st[j] ^= uint2(public_key.Load(a), public_key.Load(a + 4u));
			}
			keccak_f1600_u32(st);
		}
		uint tail_base = pk_base + full_blocks * 136u;
		if (parameter_set == 44u) {
			[unroll] for (uint j = 0u; j < 11u; ++j) {
				uint a = tail_base + j * 8u;
				st[j] ^= uint2(public_key.Load(a), public_key.Load(a + 4u));
			}
			st[11].x ^= 0x1Fu;
		} else if (parameter_set == 65u) {
			[unroll] for (uint j = 0u; j < 6u; ++j) {
				uint a = tail_base + j * 8u;
				st[j] ^= uint2(public_key.Load(a), public_key.Load(a + 4u));
			}
			st[6].x ^= 0x1Fu;
		} else {
			st[0] ^= uint2(public_key.Load(tail_base), public_key.Load(tail_base + 4u));
			st[1].x ^= 0x1Fu;
		}
		st[16].y ^= 0x80000000u;
		keccak_f1600_u32(st);
	} else {
		uint tr_pos = 0u;
		mu_absorb_buffer(st, tr_pos, public_key, pk_base, pk_length);
		mu_xor_word(st, tr_pos >> 2u, 0x1Fu << ((tr_pos & 3u) * 8u));
		st[16].y ^= 0x80000000u;
		keccak_f1600_u32(st);
	}

	// Stage B: mu = SHAKE256(tr || head[0..2] || context || head[2..head_length] || payload, 64).
	// tr (64 bytes) is already in st[0..7]; clear st[8..24] and continue at pos = 64.
	[unroll] for (uint i = 8u; i < 25u; ++i) st[i] = uint2(0u, 0u);
	uint pos = 64u;
	uint words[4] = {head.x, head.y, head.z, head.w};
	mu_absorb_byte(st, pos, words[0] & 255u);
	mu_absorb_byte(st, pos, (words[0] >> 8u) & 255u);
	mu_absorb_buffer(st, pos, context, context_base, context_length);
	for (uint i = 2u; i < head_length; ++i) {
		mu_absorb_byte(st, pos, (words[i >> 2u] >> ((i & 3u) * 8u)) & 255u);
	}
	mu_absorb_buffer(st, pos, payload, payload_base, payload_length);

	mu_xor_word(st, pos >> 2u, 0x1Fu << ((pos & 3u) * 8u));
	st[16].y ^= 0x80000000u;
	keccak_f1600_u32(st);

	[unroll] for (uint w = 0u; w < 8u; ++w) {
		mu.Store(mu_base + w * 8u, st[w].x);
		mu.Store(mu_base + w * 8u + 4u, st[w].y);
	}
	return true;
}
