//! Slice D NN wiring, adjoint, and broadcast-reduction audit oracles.
//!
//! Covers every NN module previously lacking parity/adjoint oracles plus
//! enumerated channel-first, rank-promoting, scalar, and asymmetric broadcast
//! reverse reductions.

use std::rc::Rc;

use oa::ml::nn::{
	AvgPool1d, BatchNorm1d, BatchNorm3d, Bilinear, ByteEmbedding, ByteHead, ChannelShuffle,
	CosineSimilarity, Dropout, Glu, Linear, LocalResponseNorm, PairwiseDistance, PixelShuffle,
	PixelUnshuffle, QuantizedLinear, Sequential, Unflatten, VectorQuantizer, VectorQuantizerConfig,
};
use oa::ml::{GradientTape, Module, Parameter, Quantization};
use oa::{ErrorKind, Matrix, Runtime, matrix};

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
	assert_eq!(actual.len(), expected.len());
	for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
		let error = (actual - expected).abs();
		assert!(
			error <= tolerance,
			"element {index}: expected {expected}, found {actual}, error {error} exceeds {tolerance}"
		);
	}
}

fn weighted_scalar_loss(runtime: &Runtime, output: &Matrix, weights: &[f32]) -> oa::Result<Matrix> {
	let w = Matrix::new_from_f32_on(runtime, output.shape().to_vec(), weights)?;
	matrix::sum(&matrix::mul(output, &w)?, -1)?.reshape([])
}

fn central_diff_vec(
	base: &[f32],
	eps: f32,
	mut eval: impl FnMut(&[f32]) -> oa::Result<f32>,
) -> oa::Result<Vec<f32>> {
	let mut grad = Vec::with_capacity(base.len());
	let mut buf = base.to_vec();
	for i in 0..base.len() {
		buf[i] = base[i] + eps;
		let plus = eval(&buf)?;
		buf[i] = base[i] - eps;
		let minus = eval(&buf)?;
		buf[i] = base[i];
		grad.push((plus - minus) / (2.0 * eps));
	}
	Ok(grad)
}

test_vk!(
	bilinear_forward_and_all_four_adjoints_match_finite_differences,
	runtime,
	{
		let weight_vals: Vec<f32> = (0..24).map(|i| -0.6 + 0.055 * i as f32).collect();
		let bias_vals = [0.25_f32, -0.4, 0.15];
		let x1_vals = [0.3_f32, -0.8, 1.1, 0.5];
		let x2_vals = [-0.5_f32, 0.7, 0.2, -0.4, 0.9, -0.2, 0.6, 0.3];
		let out_weights = [0.7_f32, -0.3, 0.5, -0.9, 0.4, 0.8];

		// Analytical host oracle: y[n, o] = b[o] + sum_{i,j} x1[n,i] * W[o,i,j] * x2[n,j]
		let mut expected_out = [0.0_f32; 6];
		for n in 0..2 {
			for o in 0..3 {
				let mut acc = bias_vals[o];
				for i in 0..2 {
					for j in 0..4 {
						acc += x1_vals[n * 2 + i] * weight_vals[(o * 2 + i) * 4 + j] * x2_vals[n * 4 + j];
					}
				}
				expected_out[n * 3 + o] = acc;
			}
		}

		let layer = Bilinear::new_from_matrices(
			Matrix::new_from_f32([3, 2, 4], &weight_vals)?,
			Matrix::new_from_f32([3], &bias_vals)?,
		)?;
		let p_x1 = Parameter::new("x1", Matrix::new_from_f32([2, 2], &x1_vals)?)?;
		let p_x2 = Parameter::new("x2", Matrix::new_from_f32([2, 4], &x2_vals)?)?;

		let tape = GradientTape::new();
		tape.watch(&p_x1)?;
		tape.watch(&p_x2)?;
		let out = layer.forward2(&p_x1.data(), &p_x2.data())?;
		assert_close(&out.read_f32()?, &expected_out, 1.0e-5);
		let loss = weighted_scalar_loss(&runtime, &out, &out_weights)?;
		tape.backward(&loss)?;

		let grad_w = layer
			.weight()
			.gradient()
			.expect("Bilinear weight gradient must be recorded")
			.read_f32()?;
		let grad_b = layer
			.bias()
			.expect("Bilinear bias must exist")
			.gradient()
			.expect("Bilinear bias gradient must be recorded")
			.read_f32()?;
		let grad_x1 = p_x1
			.gradient()
			.expect("Bilinear x1 gradient must be recorded")
			.read_f32()?;
		let grad_x2 = p_x2
			.gradient()
			.expect("Bilinear x2 gradient must be recorded")
			.read_f32()?;

		let eps = 1.0e-3;
		let eval_fn = |w: &[f32], b: &[f32], x1: &[f32], x2: &[f32]| -> oa::Result<f32> {
			let l = Bilinear::new_from_matrices(
				Matrix::new_from_f32([3, 2, 4], w)?,
				Matrix::new_from_f32([3], b)?,
			)?;
			let y = l.forward2(
				&Matrix::new_from_f32([2, 2], x1)?,
				&Matrix::new_from_f32([2, 4], x2)?,
			)?;
			Ok(weighted_scalar_loss(&runtime, &y, &out_weights)?.read_f32()?[0])
		};

		let fd_w = central_diff_vec(&weight_vals, eps, |w| {
			eval_fn(w, &bias_vals, &x1_vals, &x2_vals)
		})?;
		let fd_b = central_diff_vec(&bias_vals, eps, |b| {
			eval_fn(&weight_vals, b, &x1_vals, &x2_vals)
		})?;
		let fd_x1 = central_diff_vec(&x1_vals, eps, |x1| {
			eval_fn(&weight_vals, &bias_vals, x1, &x2_vals)
		})?;
		let fd_x2 = central_diff_vec(&x2_vals, eps, |x2| {
			eval_fn(&weight_vals, &bias_vals, &x1_vals, x2)
		})?;

		assert_close(&grad_w, &fd_w, 5.0e-3);
		assert_close(&grad_b, &fd_b, 5.0e-3);
		assert_close(&grad_x1, &fd_x1, 5.0e-3);
		assert_close(&grad_x2, &fd_x2, 5.0e-3);
		Ok(())
	}
);

test_vk!(
	glu_forward_and_input_adjoint_match_finite_differences,
	runtime,
	{
		let vals = [0.4_f32, -0.7, 1.2, 0.3, -0.5, 0.8, -1.1, 0.6];
		let out_weights = [0.6_f32, -0.4, 0.9, -0.2];
		let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());

		// dim = -1 on [2, 4] -> [2, 2]
		let glu_last = Glu::new();
		let p_in = Parameter::new("x", Matrix::new_from_f32([2, 4], &vals)?)?;
		let tape = GradientTape::new();
		tape.watch(&p_in)?;
		let out = glu_last.forward(&p_in.data())?;
		let expected_last = [
			vals[0] * sigmoid(vals[2]),
			vals[1] * sigmoid(vals[3]),
			vals[4] * sigmoid(vals[6]),
			vals[5] * sigmoid(vals[7]),
		];
		assert_close(&out.read_f32()?, &expected_last, 1.0e-5);
		let loss = weighted_scalar_loss(&runtime, &out, &out_weights)?;
		tape.backward(&loss)?;
		let grad = p_in.gradient().expect("GLU grad").read_f32()?;
		let fd = central_diff_vec(&vals, 1.0e-3, |v| {
			let y = glu_last.forward(&Matrix::new_from_f32([2, 4], v)?)?;
			Ok(weighted_scalar_loss(&runtime, &y, &out_weights)?.read_f32()?[0])
		})?;
		assert_close(&grad, &fd, 5.0e-3);

		// dim = 1 on [1, 4, 2] -> [1, 2, 2]
		let glu_d1 = Glu::new_with_dim(1);
		let p_in1 = Parameter::new("x1", Matrix::new_from_f32([1, 4, 2], &vals)?)?;
		let tape1 = GradientTape::new();
		tape1.watch(&p_in1)?;
		let out1 = glu_d1.forward(&p_in1.data())?;
		assert_eq!(out1.shape(), &[1, 2, 2]);
		let loss1 = weighted_scalar_loss(&runtime, &out1, &out_weights)?;
		tape1.backward(&loss1)?;
		let grad1 = p_in1.gradient().expect("GLU dim=1 grad").read_f32()?;
		let fd1 = central_diff_vec(&vals, 1.0e-3, |v| {
			let y = glu_d1.forward(&Matrix::new_from_f32([1, 4, 2], v)?)?;
			Ok(weighted_scalar_loss(&runtime, &y, &out_weights)?.read_f32()?[0])
		})?;
		assert_close(&grad1, &fd1, 5.0e-3);
		Ok(())
	}
);

test_vk!(
	quantized_linear_matches_dequantized_linear_and_has_no_trainable_parameters,
	runtime,
	{
		// Inner dimension must be a multiple of 32 for Q8 / Q4 blocks.
		let linear = Linear::new_with_seed_on(&runtime, 32, 4, 0x514C)?;
		let x_vals: Vec<f32> = (0..64).map(|i| -0.8 + 0.025 * i as f32).collect();
		let x = Matrix::new_from_f32([2, 32], &x_vals)?;
		let ref_out = linear.forward(&x)?.read_f32()?;

		for (quant, tol) in [(Quantization::Q8, 3.0e-2_f32), (Quantization::Q4, 0.25_f32)] {
			let qlinear = QuantizedLinear::from_linear(&linear, quant)?;
			assert_eq!(qlinear.num_parameters()?, 0);
			let q_out = qlinear.forward(&x)?.read_f32()?;
			assert_close(&q_out, &ref_out, tol);
		}
		Ok(())
	}
);

test_vk!(
	channel_shuffle_pixel_shuffle_unshuffle_and_unflatten_wiring_and_adjoints,
	runtime,
	{
		// ChannelShuffle [1, 4, 2, 2], groups = 2
		let vals: Vec<f32> = (0..16).map(|i| -0.7 + 0.11 * i as f32).collect();
		let w16: Vec<f32> = (0..16)
			.map(|i| 0.1 + 0.07 * ((i * 5) % 11) as f32)
			.collect();
		let cs = ChannelShuffle::new(2)?;
		let p_cs = Parameter::new("cs", Matrix::new_from_f32([1, 4, 2, 2], &vals)?)?;
		let tape = GradientTape::new();
		tape.watch(&p_cs)?;
		let cs_out = cs.forward(&p_cs.data())?;
		// groups=2, C=4 -> channel order [0, 2, 1, 3]
		let mut expected_cs = Vec::with_capacity(16);
		for c in [0_usize, 2, 1, 3] {
			expected_cs.extend_from_slice(&vals[c * 4..(c + 1) * 4]);
		}
		assert_close(&cs_out.read_f32()?, &expected_cs, 1.0e-6);
		let loss_cs = weighted_scalar_loss(&runtime, &cs_out, &w16)?;
		tape.backward(&loss_cs)?;
		let grad_cs = p_cs.gradient().expect("ChannelShuffle grad").read_f32()?;
		let fd_cs = central_diff_vec(&vals, 1.0e-3, |v| {
			let y = cs.forward(&Matrix::new_from_f32([1, 4, 2, 2], v)?)?;
			Ok(weighted_scalar_loss(&runtime, &y, &w16)?.read_f32()?[0])
		})?;
		assert_close(&grad_cs, &fd_cs, 5.0e-3);

		// PixelShuffle & PixelUnshuffle invertibility + adjoint + explicit runtime ownership
		let ps = PixelShuffle::new(2)?;
		let pu = PixelUnshuffle::new(2)?;
		let p_ps = Parameter::new(
			"ps",
			Matrix::new_from_f32_on(&runtime, [1, 4, 2, 2], &vals)?,
		)?;
		let tape_ps = GradientTape::new();
		tape_ps.watch(&p_ps)?;
		let shuffled = ps.forward(&p_ps.data())?;
		assert_eq!(shuffled.shape(), &[1, 1, 4, 4]);
		let roundtrip = pu.forward(&shuffled)?;
		assert_eq!(roundtrip.shape(), &[1, 4, 2, 2]);
		assert_close(&roundtrip.read_f32()?, &vals, 1.0e-6);
		let loss_ps = weighted_scalar_loss(&runtime, &shuffled, &w16)?;
		tape_ps.backward(&loss_ps)?;
		let grad_ps = p_ps.gradient().expect("PixelShuffle grad").read_f32()?;
		let fd_ps = central_diff_vec(&vals, 1.0e-3, |v| {
			let y = ps.forward(&Matrix::new_from_f32_on(&runtime, [1, 4, 2, 2], v)?)?;
			Ok(weighted_scalar_loss(&runtime, &y, &w16)?.read_f32()?[0])
		})?;
		assert_close(&grad_ps, &fd_ps, 5.0e-3);

		let p_pu = Parameter::new(
			"pu",
			Matrix::new_from_f32_on(&runtime, [1, 1, 4, 4], &vals)?,
		)?;
		let tape_pu = GradientTape::new();
		tape_pu.watch(&p_pu)?;
		let unshuffled = pu.forward(&p_pu.data())?;
		let loss_pu = weighted_scalar_loss(&runtime, &unshuffled, &w16)?;
		tape_pu.backward(&loss_pu)?;
		let grad_pu = p_pu.gradient().expect("PixelUnshuffle grad").read_f32()?;
		let fd_pu = central_diff_vec(&vals, 1.0e-3, |v| {
			let y = pu.forward(&Matrix::new_from_f32_on(&runtime, [1, 1, 4, 4], v)?)?;
			Ok(weighted_scalar_loss(&runtime, &y, &w16)?.read_f32()?[0])
		})?;
		assert_close(&grad_pu, &fd_pu, 5.0e-3);

		// Unflatten with inferred -1 extent + adjoint
		let uf = Unflatten::new(1, &[2, -1])?;
		let p_uf = Parameter::new("uf", Matrix::new_from_f32([2, 8], &vals)?)?;
		let tape_uf = GradientTape::new();
		tape_uf.watch(&p_uf)?;
		let uf_out = uf.forward(&p_uf.data())?;
		assert_eq!(uf_out.shape(), &[2, 2, 4]);
		assert_close(&uf_out.read_f32()?, &vals, 1.0e-6);
		let loss_uf = weighted_scalar_loss(&runtime, &uf_out, &w16)?;
		tape_uf.backward(&loss_uf)?;
		assert_close(
			&p_uf.gradient().expect("Unflatten grad").read_f32()?,
			&w16,
			1.0e-5,
		);
		Ok(())
	}
);

test_vk!(
	pairwise_distance_cosine_similarity_and_lrn_adjoints_match_finite_differences,
	runtime,
	{
		let x1_vals = [0.5_f32, -0.4, 0.8, -0.2, 0.6, 0.3];
		let x2_vals = [-0.3_f32, 0.7, -0.1, 0.5, -0.2, 0.9];
		let w2 = [0.7_f32, -0.4];

		// PairwiseDistance (p=2, dim=1, eps=1e-6)
		let pd = PairwiseDistance::new();
		let p1 = Parameter::new("pd1", Matrix::new_from_f32([2, 3], &x1_vals)?)?;
		let p2 = Parameter::new("pd2", Matrix::new_from_f32([2, 3], &x2_vals)?)?;
		let tape = GradientTape::new();
		tape.watch(&p1)?;
		tape.watch(&p2)?;
		let pd_out = pd.forward2(&p1.data(), &p2.data())?;
		let expected_pd: Vec<f32> = (0..2)
			.map(|r| {
				let sq: f32 = (0..3)
					.map(|c| (x1_vals[r * 3 + c] - x2_vals[r * 3 + c]).powi(2))
					.sum();
				(sq + 1.0e-6).sqrt()
			})
			.collect();
		assert_close(&pd_out.read_f32()?, &expected_pd, 1.0e-5);
		let loss_pd = weighted_scalar_loss(&runtime, &pd_out, &w2)?;
		tape.backward(&loss_pd)?;
		let fd_pd1 = central_diff_vec(&x1_vals, 1.0e-3, |v| {
			let y = pd.forward2(
				&Matrix::new_from_f32([2, 3], v)?,
				&Matrix::new_from_f32([2, 3], &x2_vals)?,
			)?;
			Ok(weighted_scalar_loss(&runtime, &y, &w2)?.read_f32()?[0])
		})?;
		let fd_pd2 = central_diff_vec(&x2_vals, 1.0e-3, |v| {
			let y = pd.forward2(
				&Matrix::new_from_f32([2, 3], &x1_vals)?,
				&Matrix::new_from_f32([2, 3], v)?,
			)?;
			Ok(weighted_scalar_loss(&runtime, &y, &w2)?.read_f32()?[0])
		})?;
		assert_close(
			&p1.gradient().expect("pd x1 grad").read_f32()?,
			&fd_pd1,
			5.0e-3,
		);
		assert_close(
			&p2.gradient().expect("pd x2 grad").read_f32()?,
			&fd_pd2,
			5.0e-3,
		);

		// CosineSimilarity (dim=1, eps=1e-8)
		let cos = CosineSimilarity::new();
		let c1 = Parameter::new("c1", Matrix::new_from_f32([2, 3], &x1_vals)?)?;
		let c2 = Parameter::new("c2", Matrix::new_from_f32([2, 3], &x2_vals)?)?;
		let tape_c = GradientTape::new();
		tape_c.watch(&c1)?;
		tape_c.watch(&c2)?;
		let cos_out = cos.forward2(&c1.data(), &c2.data())?;
		let expected_cos: Vec<f32> = (0..2)
			.map(|r| {
				let dot: f32 = (0..3)
					.map(|c| x1_vals[r * 3 + c] * x2_vals[r * 3 + c])
					.sum();
				let n1: f32 = (0..3)
					.map(|c| x1_vals[r * 3 + c].powi(2))
					.sum::<f32>()
					.sqrt();
				let n2: f32 = (0..3)
					.map(|c| x2_vals[r * 3 + c].powi(2))
					.sum::<f32>()
					.sqrt();
				dot / (n1.max(1.0e-8) * n2.max(1.0e-8))
			})
			.collect();
		assert_close(&cos_out.read_f32()?, &expected_cos, 1.0e-5);
		let loss_c = weighted_scalar_loss(&runtime, &cos_out, &w2)?;
		tape_c.backward(&loss_c)?;
		let fd_c1 = central_diff_vec(&x1_vals, 1.0e-3, |v| {
			let y = cos.forward2(
				&Matrix::new_from_f32([2, 3], v)?,
				&Matrix::new_from_f32([2, 3], &x2_vals)?,
			)?;
			Ok(weighted_scalar_loss(&runtime, &y, &w2)?.read_f32()?[0])
		})?;
		let fd_c2 = central_diff_vec(&x2_vals, 1.0e-3, |v| {
			let y = cos.forward2(
				&Matrix::new_from_f32([2, 3], &x1_vals)?,
				&Matrix::new_from_f32([2, 3], v)?,
			)?;
			Ok(weighted_scalar_loss(&runtime, &y, &w2)?.read_f32()?[0])
		})?;
		assert_close(
			&c1.gradient().expect("cos x1 grad").read_f32()?,
			&fd_c1,
			5.0e-3,
		);
		assert_close(
			&c2.gradient().expect("cos x2 grad").read_f32()?,
			&fd_c2,
			5.0e-3,
		);

		// LocalResponseNorm (size=3, alpha=0.5, beta=0.75, k=1.5) over [1, 4, 2, 1]
		let lrn_vals = [0.6_f32, -0.3, 1.1, 0.4, -0.8, 0.5, 0.2, -0.9];
		let lrn_w = [0.4_f32, -0.6, 0.5, 0.8, -0.3, 0.7, -0.5, 0.2];
		let lrn = LocalResponseNorm::new_with_options(3, 0.5, 0.75, 1.5)?;
		let p_lrn = Parameter::new("lrn", Matrix::new_from_f32([1, 4, 2, 1], &lrn_vals)?)?;
		let tape_lrn = GradientTape::new();
		tape_lrn.watch(&p_lrn)?;
		let lrn_out = lrn.forward(&p_lrn.data())?;
		let mut expected_lrn = [0.0_f32; 8];
		for c in 0..4_usize {
			let lo = c.saturating_sub(1);
			let hi = (c + 2).min(4);
			for s in 0..2 {
				let sq_sum: f32 = (lo..hi).map(|k| lrn_vals[k * 2 + s].powi(2)).sum();
				let denom = (1.5_f32 + (0.5 / 3.0) * sq_sum).powf(0.75);
				expected_lrn[c * 2 + s] = lrn_vals[c * 2 + s] / denom;
			}
		}
		assert_close(&lrn_out.read_f32()?, &expected_lrn, 1.0e-5);
		let loss_lrn = weighted_scalar_loss(&runtime, &lrn_out, &lrn_w)?;
		tape_lrn.backward(&loss_lrn)?;
		let fd_lrn = central_diff_vec(&lrn_vals, 1.0e-3, |v| {
			let y = lrn.forward(&Matrix::new_from_f32([1, 4, 2, 1], v)?)?;
			Ok(weighted_scalar_loss(&runtime, &y, &lrn_w)?.read_f32()?[0])
		})?;
		assert_close(
			&p_lrn.gradient().expect("LRN grad").read_f32()?,
			&fd_lrn,
			5.0e-3,
		);
		Ok(())
	}
);

test_vk!(
	batch_norm_1d_3d_and_padded_avg_pool_1d_adjoints_and_running_stats,
	runtime,
	{
		// BatchNorm1d train running-stats update + eval mode + weight/bias/input finite differences
		let x1_vals: Vec<f32> = (0..16).map(|i| -0.9 + 0.14 * i as f32).collect();
		let w16: Vec<f32> = (0..16).map(|i| -0.5 + 0.08 * i as f32).collect();
		let bn1 = BatchNorm1d::new_on(&runtime, 2)?;
		let _ = bn1.forward(&Matrix::new_from_f32([2, 2, 4], &x1_vals)?)?;
		bn1.eval();
		let eval_out = bn1.forward(&Matrix::new_from_f32([2, 2, 4], &x1_vals)?)?;
		// After one training batch, running_mean != 0 so eval output differs from input.
		let eval_vals = eval_out.read_f32()?;
		assert!(
			eval_vals
				.iter()
				.zip(x1_vals.iter())
				.any(|(a, b)| (a - b).abs() > 1.0e-3),
			"BatchNorm1d running statistics must update in train mode"
		);

		let p_bn1 = Parameter::new("bn1_x", Matrix::new_from_f32([2, 2, 4], &x1_vals)?)?;
		let tape1 = GradientTape::new();
		tape1.watch(&p_bn1)?;
		let out1 = bn1.forward(&p_bn1.data())?;
		let loss1 = weighted_scalar_loss(&runtime, &out1, &w16)?;
		tape1.backward(&loss1)?;
		let params1 = bn1.all_parameters()?;
		assert_eq!(params1.len(), 2);
		for p in &params1 {
			assert!(
				p.gradient().is_some(),
				"BatchNorm1d parameter {} must get grad",
				p.name()
			);
		}
		let fd_bn1 = central_diff_vec(&x1_vals, 1.0e-3, |v| {
			let y = bn1.forward(&Matrix::new_from_f32([2, 2, 4], v)?)?;
			Ok(weighted_scalar_loss(&runtime, &y, &w16)?.read_f32()?[0])
		})?;
		assert_close(
			&p_bn1.gradient().expect("bn1 x grad").read_f32()?,
			&fd_bn1,
			5.0e-3,
		);

		// BatchNorm3d [1, 2, 2, 2, 2] eval-mode finite differences
		let bn3 = BatchNorm3d::new_on(&runtime, 2)?;
		let _ = bn3.forward(&Matrix::new_from_f32([1, 2, 2, 2, 2], &x1_vals)?)?;
		bn3.eval();
		let p_bn3 = Parameter::new("bn3_x", Matrix::new_from_f32([1, 2, 2, 2, 2], &x1_vals)?)?;
		let tape3 = GradientTape::new();
		tape3.watch(&p_bn3)?;
		let out3 = bn3.forward(&p_bn3.data())?;
		let loss3 = weighted_scalar_loss(&runtime, &out3, &w16)?;
		tape3.backward(&loss3)?;
		let fd_bn3 = central_diff_vec(&x1_vals, 1.0e-3, |v| {
			let y = bn3.forward(&Matrix::new_from_f32([1, 2, 2, 2, 2], v)?)?;
			Ok(weighted_scalar_loss(&runtime, &y, &w16)?.read_f32()?[0])
		})?;
		assert_close(
			&p_bn3.gradient().expect("bn3 x grad").read_f32()?,
			&fd_bn3,
			5.0e-3,
		);

		// Padded AvgPool1d (kernel=3, stride=1, padding=1) forward exact oracle + adjoint
		let p_vals = [1.0_f32, 3.0, -2.0, 5.0, 4.0];
		let pw = [0.5_f32, -0.3, 0.8, -0.2, 0.6];
		let pool = AvgPool1d::new_with_options(3, 1, 1)?;
		let p_pool = Parameter::new(
			"pool_x",
			Matrix::new_from_f32_on(&runtime, [1, 1, 5], &p_vals)?,
		)?;
		let tape_p = GradientTape::new();
		tape_p.watch(&p_pool)?;
		let pool_out = pool.forward(&p_pool.data())?;
		// Zero-padded [0, 1, 3, -2, 5, 4, 0] with 3-wide mean windows:
		let expected_pool = [
			(0.0 + 1.0 + 3.0) / 3.0,
			(1.0 + 3.0 - 2.0) / 3.0,
			(3.0 - 2.0 + 5.0) / 3.0,
			(-2.0 + 5.0 + 4.0) / 3.0,
			(5.0 + 4.0 + 0.0) / 3.0,
		];
		assert_close(&pool_out.read_f32()?, &expected_pool, 1.0e-5);
		let loss_p = weighted_scalar_loss(&runtime, &pool_out, &pw)?;
		tape_p.backward(&loss_p)?;
		let fd_p = central_diff_vec(&p_vals, 1.0e-3, |v| {
			let y = pool.forward(&Matrix::new_from_f32_on(&runtime, [1, 1, 5], v)?)?;
			Ok(weighted_scalar_loss(&runtime, &y, &pw)?.read_f32()?[0])
		})?;
		assert_close(
			&p_pool.gradient().expect("AvgPool1d grad").read_f32()?,
			&fd_p,
			5.0e-3,
		);
		Ok(())
	}
);

test_vk!(
	byte_head_vq_ste_and_sequential_composition_edge_cases,
	runtime,
	{
		// ByteEmbedding + ByteHead end-to-end parameter gradient check
		let emb = ByteEmbedding::new_with_seed_on(&runtime, 4, 0xB1)?;
		let head = ByteHead::new_with_seed_on(&runtime, 4, 0xB2)?;
		let tokens = oa::ml::byte::encode_batched_on(&runtime, &[65, 66, 67])?;
		let targets = Matrix::new_from_slice_on(&runtime, [3], &[66_u32, 67, 65])?;
		let tape = GradientTape::new();
		let hidden = emb.forward(&tokens)?;
		let logits = head
			.forward(&hidden)?
			.reshape([3, oa::ml::byte::VOCAB_SIZE])?;
		let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
		tape.backward(&loss)?;
		assert!(emb.weight().gradient().is_some());
		for p in head.all_parameters()? {
			let g = p
				.gradient()
				.expect("ByteHead parameter gradient")
				.read_f32()?;
			assert!(g.iter().any(|v| v.abs() > 1.0e-6));
		}

		// VectorQuantizer: STE gradient flow to encoder input + explicit ema_update contract
		let vq_cfg = VectorQuantizerConfig {
			num_codes: 4,
			code_dim: 2,
			commitment_beta: 0.25,
			ema_decay: 0.5,
			ema_epsilon: 1.0e-5,
			dead_threshold: 0.0,
			normalize_codes: false,
		};
		let vq = VectorQuantizer::new_with_seed_on(&runtime, vq_cfg, 0x5651)?;
		let before_cb = vq.codebook().read_f32()?;
		let z_vals = [0.4_f32, -0.3, -0.7, 0.8, 0.2, 0.5];
		let p_z = Parameter::new("z", Matrix::new_from_f32([3, 2], &z_vals)?)?;
		let tape_vq = GradientTape::new();
		tape_vq.watch(&p_z)?;
		let res = vq.quantize(&p_z.data())?;
		let recon_loss = oa::ml::loss::mse(&res.quantized, &Matrix::new_from_f32([3, 2], &[0.0; 6])?)?;
		let total_vq = matrix::add(&recon_loss, &res.commitment_loss)?;
		tape_vq.backward(&total_vq)?;
		let z_grad = p_z.gradient().expect("VQ STE input gradient").read_f32()?;
		let q_vals = res.quantized.read_f32()?;
		// Analytical STE + commitment gradient:
		// d(mean(q^2))/dz = 2*q / 6 (passed straight through) + beta * 2*(z - q) / 6
		let expected_z_grad: Vec<f32> = z_vals
			.iter()
			.zip(q_vals.iter())
			.map(|(z, q)| (2.0 * q + 0.25 * 2.0 * (z - q)) / 6.0)
			.collect();
		assert_close(&z_grad, &expected_z_grad, 1.0e-5);
		// quantize() leaves codebook untouched; explicit ema_update() advances it.
		assert_eq!(vq.codebook().read_f32()?, before_cb);
		vq.ema_update(&p_z.data(), &res.indices)?;
		let after_ema_cb = vq.codebook().read_f32()?;
		assert!(
			before_cb
				.iter()
				.zip(after_ema_cb.iter())
				.any(|(a, b)| (a - b).abs() > 1.0e-5),
			"VQ codebook must update via explicit ema_update"
		);

		// Sequential edge cases: empty identity, nested Sequential, duplicate Rc rejection, mode propagation
		let empty = Sequential::new();
		assert!(empty.is_empty());
		let probe = Matrix::new_from_f32([2, 2], &[1.0, 2.0, 3.0, 4.0])?;
		assert_eq!(empty.forward(&probe)?.read_f32()?, [1.0, 2.0, 3.0, 4.0]);

		let drop_layer = Rc::new(Dropout::new_with_seed(0.5, 42)?);
		let mut inner = Sequential::new();
		inner.add(drop_layer.clone())?;
		// Duplicate Rc handle must be rejected.
		assert_eq!(
			inner
				.add(drop_layer.clone())
				.err()
				.expect("duplicate child")
				.kind(),
			ErrorKind::InvalidArgument
		);
		let mut outer = Sequential::new();
		outer.add_named("block", Rc::new(inner))?;
		outer.add_named(
			"proj",
			Rc::new(Linear::new_with_seed_on(&runtime, 2, 2, 99)?),
		)?;
		outer.eval();
		assert!(!drop_layer.is_training());
		outer.train(true);
		assert!(drop_layer.is_training());
		let param_paths: Vec<String> = outer
			.all_named_parameters()?
			.into_iter()
			.map(|p| p.path().to_string())
			.collect();
		assert_eq!(param_paths, ["proj.weight", "proj.bias"]);
		Ok(())
	}
);

test_vk!(
	broadcast_elemwise_reverse_reductions_match_finite_differences_across_shapes,
	runtime,
	{
		// Enumerate channel-first, rank-promoting, scalar, and asymmetric broadcast shapes
		// across add, sub, mul, and div.
		let cases: &[(&str, &[usize], &[usize])] = &[
			("channel_first", &[2, 3, 2, 2], &[1, 3, 1, 1]),
			("rank_promoting_3d", &[2, 3, 2, 2], &[3, 1, 1]),
			("rank_promoting_1d", &[2, 3, 2, 2], &[2]),
			("scalar", &[2, 3, 2], &[]),
			("asymmetric", &[2, 1, 3, 1], &[1, 4, 1, 2]),
		];

		for &(name, lhs_shape, rhs_shape) in cases {
			let lhs_len: usize = lhs_shape.iter().product::<usize>().max(1);
			let rhs_len: usize = rhs_shape.iter().product::<usize>().max(1);
			let lhs_vals: Vec<f32> = (0..lhs_len).map(|i| 0.5 + 0.07 * (i % 7) as f32).collect();
			// Keep rhs bounded away from zero for div stability.
			let rhs_vals: Vec<f32> = (0..rhs_len).map(|i| 0.8 + 0.13 * (i % 5) as f32).collect();

			for op_name in ["add", "sub", "mul", "div"] {
				let apply = |a: &Matrix, b: &Matrix| -> oa::Result<Matrix> {
					match op_name {
						"add" => matrix::add(a, b),
						"sub" => matrix::sub(a, b),
						"mul" => matrix::mul(a, b),
						"div" => matrix::div(a, b),
						_ => unreachable!(),
					}
				};

				let p_lhs = Parameter::new("lhs", Matrix::new_from_f32(lhs_shape.to_vec(), &lhs_vals)?)?;
				let p_rhs = Parameter::new("rhs", Matrix::new_from_f32(rhs_shape.to_vec(), &rhs_vals)?)?;

				let probe = apply(&p_lhs.data(), &p_rhs.data())?;
				let out_len = probe.num_elements();
				let out_w: Vec<f32> = (0..out_len)
					.map(|i| -0.6 + 0.09 * ((i * 3) % 13) as f32)
					.collect();

				let tape = GradientTape::new();
				tape.watch(&p_lhs)?;
				tape.watch(&p_rhs)?;
				let out = apply(&p_lhs.data(), &p_rhs.data())?;
				let loss = weighted_scalar_loss(&runtime, &out, &out_w)?;
				tape.backward(&loss)?;

				let grad_lhs = p_lhs
					.gradient()
					.unwrap_or_else(|| panic!("{name}/{op_name} lhs grad missing"))
					.read_f32()?;
				let grad_rhs = p_rhs
					.gradient()
					.unwrap_or_else(|| panic!("{name}/{op_name} rhs grad missing"))
					.read_f32()?;

				let fd_lhs = central_diff_vec(&lhs_vals, 1.0e-3, |v| {
					let y = apply(
						&Matrix::new_from_f32(lhs_shape.to_vec(), v)?,
						&Matrix::new_from_f32(rhs_shape.to_vec(), &rhs_vals)?,
					)?;
					Ok(weighted_scalar_loss(&runtime, &y, &out_w)?.read_f32()?[0])
				})?;
				let fd_rhs = central_diff_vec(&rhs_vals, 1.0e-3, |v| {
					let y = apply(
						&Matrix::new_from_f32(lhs_shape.to_vec(), &lhs_vals)?,
						&Matrix::new_from_f32(rhs_shape.to_vec(), v)?,
					)?;
					Ok(weighted_scalar_loss(&runtime, &y, &out_w)?.read_f32()?[0])
				})?;

				assert_close(&grad_lhs, &fd_lhs, 5.0e-3);
				assert_close(&grad_rhs, &fd_rhs, 5.0e-3);
			}
		}
		Ok(())
	}
);
