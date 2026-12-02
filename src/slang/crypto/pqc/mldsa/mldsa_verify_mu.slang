// Workgroup-parallel FIPS 204 external-mu ML-DSA-44/65/87 verifier.
//
// One workgroup of VFY_LANES lanes verifies one signature in <= 15.4 KiB of
// groupshared storage (admitted on 32 KiB software Vulkan / Lavapipe and
// allowing 4 concurrent workgroups per 64 KiB subslice on Intel Xe):
//   - All rows * cols ExpandA SHAKE-128 streams run concurrently in registers
//     and fuse pointwise A[k][l] * z_mont[l] accumulation directly into g_w[k]
//     (exact u32 sum < 7 * Q << 2^32, zero P_A staging buffer), using a
//     column-major (col, row) thread assignment so adjacent subgroup lanes
//     target distinct g_w rows to minimize SLM atomic contention.
//   - ZETA_MONT[256] is loaded once cooperatively into groupshared ZETA_MONT[256]
//     so per-thread scratch never carries 1 KiB constant-table copies.
//   - Forward NTT over z[0..cols], batched t1 rows, and inverse NTT over
//     w[0..rows] execute batched across polynomials with power-of-two shifts
//     to minimize barriers and avoid integer division.
//   - Hint vector h is stored as a 256-byte bitset (1 bit/coeff).
//   - After ExpandA completes, g_z (7 polynomials) is reused for c, batched
//     t1[k] << 13 rows (up to 6 at once), and packed w1 words (<= 1 KiB).
//   - Public data only; FIPS 204 Algorithms 3, 5, 8.
import keccak;
import shake;
import mldsa_field;
import mldsa_ntt;
import mldsa_packing;

static const uint VFY_LANES = 64u;

// Reusable polynomial offsets inside g_z after ExpandA completes:
static const uint Z_C  = 0u;     // challenge polynomial c (NTT * R)
static const uint Z_T1 = 256u;   // up to 6 batched t1[k] << 13 rows / SampleInBall byte staging
static const uint Z_W1 = 0u;     // packed w1 output words (<= 256 uints = 1024 B) after t1 finishes

// Total groupshared footprint:
//   g_z      = 7 * 256 * 4 =  7,168 B
//   g_w      = 8 * 256 * 4 =  8,192 B
//   g_hbits  = 64 * 4      =    256 B
//   g_ctilde = 16 * 4      =     64 B
//   g_rho    = 8 * 4       =     32 B
//   g_flag + g_result      =      8 B
//   Total                  = 15,720 B (15.35 KiB)
groupshared uint g_z[7u * 256u];
groupshared uint g_w[8u * 256u];
groupshared uint g_hbits[64u];
groupshared uint g_ctilde[16u];
groupshared uint g_rho[8u];
groupshared uint g_flag;
groupshared uint g_result;

void vfy_sync() {
	GroupMemoryBarrierWithGroupSync();
}

// Batched forward NTT in place on `count` consecutive polynomials starting at
// `base` in g_z (FIPS 204 Algorithm 41). Runs all `count` polynomials in 8
// barriers total instead of `count * 8`, using pure bit-shifts.
void vfy_ntt_z_batch(uint base, uint count, uint lane) {
	uint total_steps = count * 128u;
	uint k = 0u;
	for (uint stage = 0u; stage < 8u; ++stage) {
		uint shift = 7u - stage;
		uint len = 1u << shift;
		uint mask = len - 1u;
		for (uint idx = lane; idx < total_steps; idx += VFY_LANES) {
			uint poly = idx >> 7u;
			uint step = idx & 127u;
			uint blk = step >> shift;
			uint j = step & mask;
			uint i0 = base + (poly << 8u) + (blk << (shift + 1u)) + j;
			uint i1 = i0 + len;
			uint zeta = ZETA_MONT[k + 1u + blk];
			uint a = g_z[i0];
			uint t = mldsa_mont_mul(zeta, g_z[i1]);
			g_z[i0] = mldsa_add(a, t);
			g_z[i1] = mldsa_sub(a, t);
		}
		vfy_sync();
		k += 1u << stage;
	}
}

// Batched inverse NTT in place on `rows` consecutive polynomials in g_w[0..rows*256]
// (FIPS 204 Algorithm 42). Runs all `rows` polynomials in 8 + 1 barriers total.
void vfy_intt_w_batch(uint rows, uint lane) {
	uint total_steps = rows * 128u;
	uint k = 256u;
	for (uint shift = 0u; shift < 8u; ++shift) {
		uint len = 1u << shift;
		uint mask = len - 1u;
		for (uint idx = lane; idx < total_steps; idx += VFY_LANES) {
			uint poly = idx >> 7u;
			uint step = idx & 127u;
			uint blk = step >> shift;
			uint j = step & mask;
			uint i0 = (poly << 8u) + (blk << (shift + 1u)) + j;
			uint i1 = i0 + len;
			uint zeta = MLDSA_Q - ZETA_MONT[k - 1u - blk];
			uint a = g_w[i0];
			uint b = g_w[i1];
			g_w[i0] = mldsa_add(a, b);
			g_w[i1] = mldsa_mont_mul(zeta, mldsa_sub(a, b));
		}
		vfy_sync();
		k -= 128u >> shift;
	}
	uint total_coeffs = rows * 256u;
	for (uint i = lane; i < total_coeffs; i += VFY_LANES) {
		g_w[i] = mldsa_mont_mul(MLDSA_INV_N_MONT, g_w[i]);
	}
	vfy_sync();
}

// Accept one 23-bit rejection sample from ExpandA and fuse-accumulate into g_w[w_off + count].
void vfy_accept_1(uint coeff, uint z_off, uint w_off, inout uint count) {
	if (count < 256u && coeff < MLDSA_Q) {
		uint prod = mldsa_mont_mul(coeff, g_z[z_off + count]);
		InterlockedAdd(g_w[w_off + count], prod);
		++count;
	}
}

// Extract four 23-bit samples from three packed little-endian u32 words (12 bytes).
void vfy_accept_4(uint w0, uint w1, uint w2, uint z_off, uint w_off, inout uint count) {
	vfy_accept_1(w0 & 0x7FFFFFu, z_off, w_off, count);
	vfy_accept_1(((w0 >> 24u) | (w1 << 8u)) & 0x7FFFFFu, z_off, w_off, count);
	vfy_accept_1(((w1 >> 16u) | (w2 << 16u)) & 0x7FFFFFu, z_off, w_off, count);
	vfy_accept_1((w2 >> 8u) & 0x7FFFFFu, z_off, w_off, count);
}

// Store 17 squeezed u64 lanes (136 bytes = 34 u32 words) into g_z[Z_T1..Z_T1+34]
// so SampleInBall reads bytes by runtime index without spilling st[25].
void vfy_stage_ball_block(uint2 st[25]) {
	[unroll] for (uint i = 0u; i < 17u; ++i) {
		g_z[Z_T1 + i * 2u] = st[i].x;
		g_z[Z_T1 + i * 2u + 1u] = st[i].y;
	}
}

// FIPS 204 Algorithm 29 SampleInBall on lane 0, writing g_z[Z_C..Z_C+256].
void vfy_sample_ball_lane0(uint challenge_words, uint tau) {
	uint2 st[25];
	[unroll] for (uint i = 0u; i < 25u; ++i) st[i] = uint2(0u, 0u);
	st[0] = uint2(g_ctilde[0], g_ctilde[1]);
	st[1] = uint2(g_ctilde[2], g_ctilde[3]);
	st[2] = uint2(g_ctilde[4], g_ctilde[5]);
	st[3] = uint2(g_ctilde[6], g_ctilde[7]);
	if (challenge_words == 8u) {
		st[4].x = 0x1Fu;
	} else {
		st[4] = uint2(g_ctilde[8], g_ctilde[9]);
		st[5] = uint2(g_ctilde[10], g_ctilde[11]);
		if (challenge_words == 12u) {
			st[6].x = 0x1Fu;
		} else {
			st[6] = uint2(g_ctilde[12], g_ctilde[13]);
			st[7] = uint2(g_ctilde[14], g_ctilde[15]);
			st[8].x = 0x1Fu;
		}
	}
	st[16].y = 0x80000000u;
	keccak_f1600_u32(st);
	vfy_stage_ball_block(st);

	uint sign_lo = st[0].x;
	uint sign_hi = st[0].y;
	uint pos = 8u;
	for (uint i = 256u - tau; i < 256u; ++i) {
		uint j;
		bool repeat = true;
		while (repeat) {
			if (pos == 136u) {
				keccak_f1600_u32(st);
				vfy_stage_ball_block(st);
				pos = 0u;
			}
			uint word = g_z[Z_T1 + (pos >> 2u)];
			j = (word >> ((pos & 3u) * 8u)) & 255u;
			++pos;
			repeat = j > i;
		}
		g_z[Z_C + i] = g_z[Z_C + j];
		uint bit = i + tau - 256u;
		uint sign = bit < 32u ? ((sign_lo >> bit) & 1u)
							  : ((sign_hi >> (bit - 32u)) & 1u);
		g_z[Z_C + j] = sign != 0u ? (MLDSA_Q - 1u) : 1u;
	}
}

// External-mu verification: caller supplies the 64-byte mu produced by Stage 1.
bool mldsa_verify_mu_par(
	uint parameter_set,
	RWByteAddressBuffer public_keys, uint pk_base, uint pk_length,
	RWByteAddressBuffer signatures, uint sig_base, uint sig_length,
	RWByteAddressBuffer mus, uint mu_base,
	uint lane
) {
	if (parameter_set != 44u && parameter_set != 65u && parameter_set != 87u) return false;
	uint rows = parameter_set == 44u ? 4u : (parameter_set == 65u ? 6u : 8u);
	uint cols = parameter_set == 44u ? 4u : (parameter_set == 65u ? 5u : 7u);
	uint challenge_words = parameter_set == 44u ? 8u : (parameter_set == 65u ? 12u : 16u);
	uint tau = parameter_set == 44u ? 39u : (parameter_set == 65u ? 49u : 60u);
	uint gamma1 = parameter_set == 44u ? 131072u : 524288u;
	uint gamma2 = parameter_set == 44u ? 95232u : 261888u;
	uint z_bits = parameter_set == 44u ? 18u : 20u;
	uint beta = parameter_set == 44u ? 78u : (parameter_set == 65u ? 196u : 120u);
	uint omega = parameter_set == 44u ? 80u : (parameter_set == 65u ? 55u : 75u);
	uint pk_bytes = 32u + rows * 320u;
	uint sig_bytes = challenge_words * 4u + cols * z_bits * 32u + omega + rows;
	if (pk_length != pk_bytes || sig_length != sig_bytes) return false;
	if (!pqc_buffer_range(mus, mu_base, 64u)
		|| !pqc_buffer_range(public_keys, pk_base, pk_length)
		|| !pqc_buffer_range(signatures, sig_base, sig_length)) return false;

	// Phase 1: Initialize flags/hbits/zeta table, load rho and c_tilde, unpack z + norm check,
	// and validate canonical hint encoding into compact 256-byte bitset.
	if (lane == 0u) {
		g_flag = 0u;
		g_result = 0u;
	}
	for (uint i = lane; i < 64u; i += VFY_LANES) g_hbits[i] = 0u;
	if (lane < 8u) g_rho[lane] = read_le_word(public_keys, pk_base + lane * 4u);
	if (lane < 16u) {
		g_ctilde[lane] = lane < challenge_words
			? read_le_word(signatures, sig_base + lane * 4u) : 0u;
	}
	vfy_sync();

	// Unpack z[0..cols] and fuse ||z||_inf < gamma1 - beta check across all lanes.
	uint z_base = sig_base + challenge_words * 4u;
	uint z_poly_bytes = z_bits * 32u;
	uint z_bound = gamma1 - beta;
	uint z_total = cols * 256u;
	for (uint idx = lane; idx < z_total; idx += VFY_LANES) {
		uint l = idx >> 8u;
		uint coeff_idx = idx & 255u;
		uint p = unpack_unsigned_coeff(signatures, z_base + l * z_poly_bytes, coeff_idx, z_bits);
		int c = (int)gamma1 - (int)p;
		uint abs_c = (c < 0) ? (uint)(-c) : (uint)c;
		if (abs_c >= z_bound) g_flag = 1u;
		g_z[idx] = (c < 0) ? (uint)(c + (int)MLDSA_Q) : (uint)c;
	}

	// Canonical hint decode on lane 0 into g_hbits[0..64].
	if (lane == 0u) {
		uint h_base = z_base + cols * z_poly_bytes;
		uint hint_idx = 0u;
		for (uint row = 0u; row < rows && g_flag == 0u; ++row) {
			uint end = read_byte(signatures, h_base + omega + row);
			if (end < hint_idx || end > omega) {
				g_flag = 1u;
				break;
			}
			uint start = hint_idx;
			uint prev = 0u;
			while (hint_idx < end) {
				uint pos = read_byte(signatures, h_base + hint_idx);
				if (hint_idx > start && pos <= prev) {
					g_flag = 1u;
					break;
				}
				prev = pos;
				g_hbits[row * 8u + (pos >> 5u)] |= (1u << (pos & 31u));
				++hint_idx;
			}
		}
		if (g_flag == 0u) {
			for (uint i = hint_idx; i < omega; ++i) {
				if (read_byte(signatures, h_base + i) != 0u) {
					g_flag = 1u;
					break;
				}
			}
		}
	}
	vfy_sync();
	if (g_flag != 0u) return false;

	// Phase 2: Batched forward NTT on z[0..cols], convert z to Montgomery form,
	// and zero g_w[0..rows * 256] for fused ExpandA accumulation.
	vfy_ntt_z_batch(0u, cols, lane);
	for (uint i = lane; i < z_total; i += VFY_LANES) {
		g_z[i] = mldsa_to_mont(g_z[i]);
	}
	uint w_total = rows * 256u;
	for (uint i = lane; i < w_total; i += VFY_LANES) {
		g_w[i] = 0u;
	}
	vfy_sync();

	// Phase 3: Parallel ExpandA(rho, row, col) fused with A[row][col] * z_mont[col].
	// Column-major mapping (col = pair / rows, row = pair % rows) spreads adjacent
	// subgroup lanes across distinct g_w rows to minimize SLM atomic contention.
	// Sum of cols <= 7 canonical residues is < 7 * Q = 58,662,919 << 2^32 (no overflow).
	uint total_a = rows * cols;
	for (uint pair = lane; pair < total_a; pair += VFY_LANES) {
		uint col = pair / rows;
		uint row = pair - col * rows;
		uint z_off = col * 256u;
		uint w_off = row * 256u;

		uint2 st[25];
		[unroll] for (uint i = 0u; i < 25u; ++i) st[i] = uint2(0u, 0u);
		st[0] = uint2(g_rho[0], g_rho[1]);
		st[1] = uint2(g_rho[2], g_rho[3]);
		st[2] = uint2(g_rho[4], g_rho[5]);
		st[3] = uint2(g_rho[6], g_rho[7]);
		st[4].x = (col & 0xFFu) | ((row & 0xFFu) << 8u) | (0x1Fu << 16u);
		st[20].y = 0x80000000u;

		uint count = 0u;
		while (count < 256u) {
			keccak_f1600_u32(st);
			vfy_accept_4(st[0].x,  st[0].y,  st[1].x,  z_off, w_off, count);
			vfy_accept_4(st[1].y,  st[2].x,  st[2].y,  z_off, w_off, count);
			vfy_accept_4(st[3].x,  st[3].y,  st[4].x,  z_off, w_off, count);
			vfy_accept_4(st[4].y,  st[5].x,  st[5].y,  z_off, w_off, count);
			vfy_accept_4(st[6].x,  st[6].y,  st[7].x,  z_off, w_off, count);
			vfy_accept_4(st[7].y,  st[8].x,  st[8].y,  z_off, w_off, count);
			vfy_accept_4(st[9].x,  st[9].y,  st[10].x, z_off, w_off, count);
			vfy_accept_4(st[10].y, st[11].x, st[11].y, z_off, w_off, count);
			vfy_accept_4(st[12].x, st[12].y, st[13].x, z_off, w_off, count);
			vfy_accept_4(st[13].y, st[14].x, st[14].y, z_off, w_off, count);
			vfy_accept_4(st[15].x, st[15].y, st[16].x, z_off, w_off, count);
			vfy_accept_4(st[16].y, st[17].x, st[17].y, z_off, w_off, count);
			vfy_accept_4(st[18].x, st[18].y, st[19].x, z_off, w_off, count);
			vfy_accept_4(st[19].y, st[20].x, st[20].y, z_off, w_off, count);
		}
	}
	vfy_sync();

	// Phase 4: g_z is now free. Sample challenge c -> g_z[Z_C], forward NTT + to_mont.
	for (uint i = lane; i < 256u; i += VFY_LANES) g_z[Z_C + i] = 0u;
	vfy_sync();
	if (lane == 0u) {
		vfy_sample_ball_lane0(challenge_words, tau);
	}
	vfy_sync();
	vfy_ntt_z_batch(Z_C, 1u, lane);
	for (uint i = lane; i < 256u; i += VFY_LANES) {
		g_z[Z_C + i] = mldsa_to_mont(g_z[Z_C + i]);
	}
	vfy_sync();

	// Batched t1[k] << 13 -> NTT -> subtract c*t1 from g_w[k].
	// g_z[Z_T1..] has 6 polynomial slots: 1 batch for ML-DSA-44 (4) / ML-DSA-65 (6),
	// 2 batches (4 + 4) for ML-DSA-87 (8).
	uint row_base = 0u;
	while (row_base < rows) {
		uint batch_rows = rows - row_base;
		if (batch_rows > 6u) batch_rows = 4u;
		uint batch_coeffs = batch_rows * 256u;
		for (uint idx = lane; idx < batch_coeffs; idx += VFY_LANES) {
			uint r = idx >> 8u;
			uint coeff = idx & 255u;
			uint t1_base = pk_base + 32u + (row_base + r) * 320u;
			// t1[i] is 10-bit unsigned [0, 1023]; 1023 << 13 = 8,380,416 = Q - 1 < Q.
			g_z[Z_T1 + idx] = unpack_unsigned_coeff(public_keys, t1_base, coeff, 10u) << 13u;
		}
		vfy_sync();
		vfy_ntt_z_batch(Z_T1, batch_rows, lane);

		for (uint idx = lane; idx < batch_coeffs; idx += VFY_LANES) {
			uint r = idx >> 8u;
			uint coeff = idx & 255u;
			uint w_idx = (row_base + r) * 256u + coeff;
			uint acc = g_w[w_idx];
			while (acc >= MLDSA_Q) acc -= MLDSA_Q;
			uint ct = mldsa_mont_mul(g_z[Z_C + coeff], g_z[Z_T1 + idx]);
			g_w[w_idx] = mldsa_sub(acc, ct);
		}
		vfy_sync();
		row_base += batch_rows;
	}

	// Batched inverse NTT across all rows of g_w, parallel UseHint, and parallel w1 pack.
	vfy_intt_w_batch(rows, lane);
	for (uint idx = lane; idx < w_total; idx += VFY_LANES) {
		uint k = idx >> 8u;
		uint i = idx & 255u;
		uint hbit = (g_hbits[k * 8u + (i >> 5u)] >> (i & 31u)) & 1u;
		g_w[idx] = mldsa_use_hint(hbit, g_w[idx], gamma2);
	}
	vfy_sync();

	if (parameter_set == 44u) {
		// 6 bits/coeff: 4 rows * 16 groups = 64 groups of 16 coeffs -> 3 u32 words each.
		uint total_groups = rows * 16u;
		for (uint gidx = lane; gidx < total_groups; gidx += VFY_LANES) {
			uint k = gidx >> 4u;
			uint g = gidx & 15u;
			uint b = k * 256u + g * 16u;
			uint c0 = g_w[b + 0u],  c1 = g_w[b + 1u],  c2 = g_w[b + 2u],  c3 = g_w[b + 3u];
			uint c4 = g_w[b + 4u],  c5 = g_w[b + 5u],  c6 = g_w[b + 6u],  c7 = g_w[b + 7u];
			uint c8 = g_w[b + 8u],  c9 = g_w[b + 9u],  c10 = g_w[b + 10u], c11 = g_w[b + 11u];
			uint c12 = g_w[b + 12u], c13 = g_w[b + 13u], c14 = g_w[b + 14u], c15 = g_w[b + 15u];
			uint dst = Z_W1 + k * 48u + g * 3u;
			g_z[dst + 0u] = c0 | (c1 << 6u) | (c2 << 12u) | (c3 << 18u) | (c4 << 24u) | (c5 << 30u);
			g_z[dst + 1u] = (c5 >> 2u) | (c6 << 4u) | (c7 << 10u) | (c8 << 16u) | (c9 << 22u) | (c10 << 28u);
			g_z[dst + 2u] = (c10 >> 4u) | (c11 << 2u) | (c12 << 8u) | (c13 << 14u) | (c14 << 20u) | (c15 << 26u);
		}
	} else {
		// 4 bits/coeff: rows * 32 u32 words (8 coeffs per u32).
		uint total_words = rows * 32u;
		for (uint widx = lane; widx < total_words; widx += VFY_LANES) {
			uint b = widx * 8u;
			g_z[Z_W1 + widx] =
				  g_w[b + 0u]
				| (g_w[b + 1u] << 4u)
				| (g_w[b + 2u] << 8u)
				| (g_w[b + 3u] << 12u)
				| (g_w[b + 4u] << 16u)
				| (g_w[b + 5u] << 20u)
				| (g_w[b + 6u] << 24u)
				| (g_w[b + 7u] << 28u);
		}
	}
	vfy_sync();

	// Phase 5: Final c_tilde' = SHAKE256(mu || w1) on lane 0 with 100% static-indexed
	// register-local Keccak state.
	// Total bytes:
	//   ML-DSA-44/65: 64 + 768  = 832 B  = 17 + 5*17 + 2 lanes
	//   ML-DSA-87:    64 + 1024 = 1088 B = 17 + 7*17 + 0 lanes
	if (lane == 0u) {
		uint2 st[25];
		[unroll] for (uint i = 0u; i < 25u; ++i) st[i] = uint2(0u, 0u);
		[unroll] for (uint j = 0u; j < 8u; ++j) {
			st[j] = uint2(mus.Load(mu_base + j * 8u), mus.Load(mu_base + j * 8u + 4u));
		}
		[unroll] for (uint j = 0u; j < 9u; ++j) {
			st[8u + j] = uint2(g_z[Z_W1 + j * 2u], g_z[Z_W1 + j * 2u + 1u]);
		}
		keccak_f1600_u32(st);

		uint full_tail_blocks = parameter_set == 87u ? 7u : 5u;
		uint word_cursor = Z_W1 + 18u;
		for (uint blk = 0u; blk < full_tail_blocks; ++blk) {
			[unroll] for (uint j = 0u; j < 17u; ++j) {
				st[j] ^= uint2(g_z[word_cursor + j * 2u], g_z[word_cursor + j * 2u + 1u]);
			}
			keccak_f1600_u32(st);
			word_cursor += 34u;
		}
		if (parameter_set == 87u) {
			st[0].x ^= 0x1Fu;
		} else {
			st[0] ^= uint2(g_z[word_cursor], g_z[word_cursor + 1u]);
			st[1] ^= uint2(g_z[word_cursor + 2u], g_z[word_cursor + 3u]);
			st[2].x ^= 0x1Fu;
		}
		st[16].y ^= 0x80000000u;
		keccak_f1600_u32(st);

		uint difference =
			  (st[0].x ^ g_ctilde[0]) | (st[0].y ^ g_ctilde[1])
			| (st[1].x ^ g_ctilde[2]) | (st[1].y ^ g_ctilde[3])
			| (st[2].x ^ g_ctilde[4]) | (st[2].y ^ g_ctilde[5])
			| (st[3].x ^ g_ctilde[6]) | (st[3].y ^ g_ctilde[7]);
		if (challenge_words >= 12u) {
			difference |=
				  (st[4].x ^ g_ctilde[8])  | (st[4].y ^ g_ctilde[9])
				| (st[5].x ^ g_ctilde[10]) | (st[5].y ^ g_ctilde[11]);
		}
		if (challenge_words == 16u) {
			difference |=
				  (st[6].x ^ g_ctilde[12]) | (st[6].y ^ g_ctilde[13])
				| (st[7].x ^ g_ctilde[14]) | (st[7].y ^ g_ctilde[15]);
		}
		g_result = (difference == 0u) ? 1u : 0u;
	}
	vfy_sync();
	return g_result != 0u;
}
