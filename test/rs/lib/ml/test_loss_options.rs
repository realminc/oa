//! Composable loss-option, logit-BCE, weighted/ignored cross-entropy, and
//! multi-term normalization GPU oracles.

use oa::ml::loss::{
	LossReduction, bce_with_logits, bce_with_logits_with_options, bce_with_options, combine_losses,
	cross_entropy_with_options, l1_with_options, mse_with_options, reduce_loss, smooth_l1,
	smooth_l1_with_options,
};
use oa::ml::{GradientTape, Parameter};
use oa::{ErrorKind, Matrix};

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

fn central_diff(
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
	pointwise_losses_with_options_support_reductions_weights_and_beta_adjoints,
	runtime,
	{
		let pred_vals = [0.2_f32, -0.7, 1.4, 0.5, -1.2, 0.9];
		let target_vals = [0.0_f32, -0.2, 0.4, 0.9, -0.2, -0.1];
		let weight_vals = [1.0_f32, 2.0, 0.5, 0.0, 1.5, 3.0];
		let target = Matrix::new_from_f32([2, 3], &target_vals)?;
		let weights = Matrix::new_from_f32([2, 3], &weight_vals)?;
		let w_sum: f32 = weight_vals.iter().sum();

		// MSE: None / Sum / weighted Mean + adjoint
		let pred_mat = Matrix::new_from_f32([2, 3], &pred_vals)?;
		let expected_mse: Vec<f32> = pred_vals
			.iter()
			.zip(target_vals.iter())
			.map(|(p, t)| (p - t).powi(2))
			.collect();
		assert_close(
			&mse_with_options(&pred_mat, &target, None, LossReduction::None)?.read_f32()?,
			&expected_mse,
			1.0e-5,
		);
		let expected_mse_sum: f32 = expected_mse.iter().sum();
		assert_close(
			&mse_with_options(&pred_mat, &target, None, LossReduction::Sum)?.read_f32()?,
			&[expected_mse_sum],
			1.0e-5,
		);
		let expected_mse_wmean: f32 = expected_mse
			.iter()
			.zip(weight_vals.iter())
			.map(|(l, w)| l * w)
			.sum::<f32>()
			/ w_sum;
		let p_mse = Parameter::new("p_mse", Matrix::new_from_f32([2, 3], &pred_vals)?)?;
		let tape_mse = GradientTape::new();
		tape_mse.watch(&p_mse)?;
		let loss_mse = mse_with_options(&p_mse.data(), &target, Some(&weights), LossReduction::Mean)?;
		assert_close(&loss_mse.read_f32()?, &[expected_mse_wmean], 1.0e-5);
		tape_mse.backward(&loss_mse)?;
		let expected_mse_grad: Vec<f32> = pred_vals
			.iter()
			.zip(target_vals.iter())
			.zip(weight_vals.iter())
			.map(|((p, t), w)| 2.0 * (p - t) * w / w_sum)
			.collect();
		assert_close(
			&p_mse.gradient().expect("mse grad").read_f32()?,
			&expected_mse_grad,
			1.0e-5,
		);

		// L1: weighted Sum + adjoint
		let p_l1 = Parameter::new("p_l1", Matrix::new_from_f32([2, 3], &pred_vals)?)?;
		let tape_l1 = GradientTape::new();
		tape_l1.watch(&p_l1)?;
		let loss_l1 = l1_with_options(&p_l1.data(), &target, Some(&weights), LossReduction::Sum)?;
		let expected_l1_wsum: f32 = pred_vals
			.iter()
			.zip(target_vals.iter())
			.zip(weight_vals.iter())
			.map(|((p, t), w)| (p - t).abs() * w)
			.sum();
		assert_close(&loss_l1.read_f32()?, &[expected_l1_wsum], 1.0e-5);
		tape_l1.backward(&loss_l1)?;
		let expected_l1_grad: Vec<f32> = pred_vals
			.iter()
			.zip(target_vals.iter())
			.zip(weight_vals.iter())
			.map(|((p, t), w)| (p - t).signum() * w)
			.collect();
		assert_close(
			&p_l1.gradient().expect("l1 grad").read_f32()?,
			&expected_l1_grad,
			1.0e-5,
		);

		// Smooth L1: beta = 1.0 matches smooth_l1; beta = 0.5 matches C1 formula + FD adjoint
		let s1_ref = smooth_l1(&pred_mat, &target)?.read_f32()?;
		let s1_opt =
			smooth_l1_with_options(&pred_mat, &target, 1.0, None, LossReduction::Mean)?.read_f32()?;
		assert_close(&s1_opt, &s1_ref, 1.0e-5);

		let beta = 0.5_f32;
		let p_sl1 = Parameter::new("p_sl1", Matrix::new_from_f32([2, 3], &pred_vals)?)?;
		let tape_sl1 = GradientTape::new();
		tape_sl1.watch(&p_sl1)?;
		let loss_sl1 = smooth_l1_with_options(
			&p_sl1.data(),
			&target,
			beta,
			Some(&weights),
			LossReduction::Mean,
		)?;
		let expected_sl1: f32 = pred_vals
			.iter()
			.zip(target_vals.iter())
			.zip(weight_vals.iter())
			.map(|((p, t), w)| {
				let d = (p - t).abs();
				let v = if d < beta {
					0.5 * d * d / beta
				} else {
					d - 0.5 * beta
				};
				v * w
			})
			.sum::<f32>()
			/ w_sum;
		assert_close(&loss_sl1.read_f32()?, &[expected_sl1], 1.0e-5);
		tape_sl1.backward(&loss_sl1)?;
		let fd_sl1 = central_diff(&pred_vals, 1.0e-3, |v| {
			let l = smooth_l1_with_options(
				&Matrix::new_from_f32([2, 3], v)?,
				&target,
				beta,
				Some(&weights),
				LossReduction::Mean,
			)?;
			Ok(l.read_f32()?[0])
		})?;
		assert_close(
			&p_sl1.gradient().expect("smooth_l1 grad").read_f32()?,
			&fd_sl1,
			5.0e-3,
		);

		// Probability-domain BCE with options + direct reduce_loss sanity
		let prob_vals = [0.15_f32, 0.75, 0.4, 0.85, 0.25, 0.6];
		let bce_tgt = [0.0_f32, 1.0, 0.3, 1.0, 0.0, 0.7];
		let p_bce = Parameter::new("p_bce", Matrix::new_from_f32([2, 3], &prob_vals)?)?;
		let t_bce = Matrix::new_from_f32([2, 3], &bce_tgt)?;
		let tape_bce = GradientTape::new();
		tape_bce.watch(&p_bce)?;
		let per_bce = bce_with_options(&p_bce.data(), &t_bce, None, LossReduction::None)?;
		let reduced_bce = reduce_loss(&per_bce, Some(&weights), LossReduction::Mean)?;
		tape_bce.backward(&reduced_bce)?;
		let fd_bce = central_diff(&prob_vals, 1.0e-3, |v| {
			let l = bce_with_options(
				&Matrix::new_from_f32([2, 3], v)?,
				&t_bce,
				Some(&weights),
				LossReduction::Mean,
			)?;
			Ok(l.read_f32()?[0])
		})?;
		assert_close(
			&p_bce.gradient().expect("bce grad").read_f32()?,
			&fd_bce,
			5.0e-3,
		);

		// Invalid beta fails closed
		assert_eq!(
			smooth_l1_with_options(&pred_mat, &target, 0.0, None, LossReduction::Mean)
				.err()
				.expect("zero beta must fail")
				.kind(),
			ErrorKind::InvalidArgument
		);
		Ok(())
	}
);

test_vk!(
	bce_with_logits_handles_extreme_logits_pos_weight_and_adjoints,
	runtime,
	{
		// Extreme magnitudes must remain finite without NaN/Inf.
		let extreme_x = [-40.0_f32, 40.0, -0.5, 1.25];
		let extreme_y = [0.0_f32, 1.0, 1.0, 0.0];
		let p_ext = Parameter::new("ext", Matrix::new_from_f32([2, 2], &extreme_x)?)?;
		let t_ext = Matrix::new_from_f32([2, 2], &extreme_y)?;
		let tape_ext = GradientTape::new();
		tape_ext.watch(&p_ext)?;
		let loss_ext = bce_with_logits(&p_ext.data(), &t_ext)?;
		let val_ext = loss_ext.read_f32()?[0];
		assert!(
			val_ext.is_finite(),
			"extreme bce_with_logits must be finite"
		);
		tape_ext.backward(&loss_ext)?;
		let grad_ext = p_ext.gradient().expect("extreme grad").read_f32()?;
		assert!(grad_ext.iter().all(|v| v.is_finite()));

		// Host oracle with broadcast pos_weight [C=3] and sample_weight [2, 3]
		let logits_vals = [-1.2_f32, 0.4, 2.1, 0.7, -0.9, 0.1];
		let tgt_vals = [1.0_f32, 0.0, 1.0, 0.0, 1.0, 0.5];
		let sw_vals = [1.0_f32, 0.5, 2.0, 1.5, 0.0, 1.0];
		let pw_vals = [2.5_f32, 0.75, 1.5];

		let t_mat = Matrix::new_from_f32([2, 3], &tgt_vals)?;
		let sw_mat = Matrix::new_from_f32([2, 3], &sw_vals)?;
		let pw_mat = Matrix::new_from_f32([3], &pw_vals)?;
		let sw_sum: f32 = sw_vals.iter().sum();

		let mut expected_per = [0.0_f32; 6];
		for r in 0..2 {
			for (c, &pw) in pw_vals.iter().enumerate() {
				let idx = r * 3 + c;
				let x = logits_vals[idx];
				let y = tgt_vals[idx];
				let log_weight = 1.0 + (pw - 1.0) * y;
				let max_neg = (-x).max(0.0);
				let stable = (-x.abs()).exp().ln_1p() + max_neg;
				expected_per[idx] = (1.0 - y) * x + log_weight * stable;
			}
		}
		let expected_mean: f32 = expected_per
			.iter()
			.zip(sw_vals.iter())
			.map(|(l, w)| l * w)
			.sum::<f32>()
			/ sw_sum;

		let p_l = Parameter::new("logits", Matrix::new_from_f32([2, 3], &logits_vals)?)?;
		let tape = GradientTape::new();
		tape.watch(&p_l)?;
		let loss = bce_with_logits_with_options(
			&p_l.data(),
			&t_mat,
			Some(&sw_mat),
			Some(&pw_mat),
			LossReduction::Mean,
		)?;
		assert_close(&loss.read_f32()?, &[expected_mean], 1.0e-5);
		tape.backward(&loss)?;
		let fd = central_diff(&logits_vals, 1.0e-3, |v| {
			let l = bce_with_logits_with_options(
				&Matrix::new_from_f32([2, 3], v)?,
				&t_mat,
				Some(&sw_mat),
				Some(&pw_mat),
				LossReduction::Mean,
			)?;
			Ok(l.read_f32()?[0])
		})?;
		assert_close(
			&p_l.gradient().expect("bce_with_logits grad").read_f32()?,
			&fd,
			5.0e-3,
		);
		Ok(())
	}
);

test_vk!(
	cross_entropy_with_options_handles_weights_ignore_index_and_target_dtypes,
	runtime,
	{
		let logits_vals = [
			0.4_f32, -0.2, 1.1, // row 0: target = 2
			-0.8, 0.9, 0.3, // row 1: ignored (-100)
			0.5, 0.1, -0.6, // row 2: target = 0
			-0.3, 1.2, 0.7, // row 3: target = 1
		];
		let targets_i32 = [2_i32, -100, 0, 1];
		let cw_vals = [1.5_f32, 0.5, 2.0];
		let sw_vals = [1.0_f32, 5.0, 2.0, 0.5];

		let targets = Matrix::new_from_slice([4], &targets_i32)?;
		let cw = Matrix::new_from_f32([3], &cw_vals)?;
		let sw = Matrix::new_from_f32([4], &sw_vals)?;

		// Host oracle: effective weight = valid * cw[y] * sw[i]
		let mut row_nll = [0.0_f32; 4];
		let mut row_eff_w = [0.0_f32; 4];
		for r in 0..4 {
			let t = targets_i32[r];
			if t == -100 {
				continue;
			}
			let row = &logits_vals[r * 3..(r + 1) * 3];
			let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
			let lse = row.iter().map(|v| (v - max_v).exp()).sum::<f32>().ln() + max_v;
			row_nll[r] = lse - row[t as usize];
			row_eff_w[r] = cw_vals[t as usize] * sw_vals[r];
		}
		let eff_sum: f32 = row_eff_w.iter().sum();
		let expected_mean: f32 = row_nll
			.iter()
			.zip(row_eff_w.iter())
			.map(|(l, w)| l * w)
			.sum::<f32>()
			/ eff_sum;
		let expected_none: Vec<f32> = row_nll
			.iter()
			.zip(row_eff_w.iter())
			.map(|(l, w)| l * w)
			.collect();

		let logits_mat = Matrix::new_from_f32([4, 3], &logits_vals)?;
		let unreduced = cross_entropy_with_options(
			&logits_mat,
			&targets,
			Some(&cw),
			Some(&sw),
			Some(-100),
			LossReduction::None,
		)?;
		assert_eq!(unreduced.shape(), &[4]);
		assert_close(&unreduced.read_f32()?, &expected_none, 1.0e-5);
		assert_eq!(unreduced.read_f32()?[1], 0.0);

		let p_logits = Parameter::new("ce_logits", Matrix::new_from_f32([4, 3], &logits_vals)?)?;
		let tape = GradientTape::new();
		tape.watch(&p_logits)?;
		let loss = cross_entropy_with_options(
			&p_logits.data(),
			&targets,
			Some(&cw),
			Some(&sw),
			Some(-100),
			LossReduction::Mean,
		)?;
		assert_close(&loss.read_f32()?, &[expected_mean], 1.0e-5);
		tape.backward(&loss)?;
		let grad = p_logits.gradient().expect("ce grad").read_f32()?;
		// Ignored row 1 must have exact zero gradient!
		assert_eq!(&grad[3..6], &[0.0, 0.0, 0.0]);
		let fd = central_diff(&logits_vals, 1.0e-3, |v| {
			let l = cross_entropy_with_options(
				&Matrix::new_from_f32([4, 3], v)?,
				&targets,
				Some(&cw),
				Some(&sw),
				Some(-100),
				LossReduction::Mean,
			)?;
			Ok(l.read_f32()?[0])
		})?;
		assert_close(&grad, &fd, 5.0e-3);

		// U8 and U32 targets agree with I32 when no row is ignored.
		let t_u8 = Matrix::new_from_slice([4], &[2_u8, 1, 0, 1])?;
		let t_u32 = Matrix::new_from_slice([4], &[2_u32, 1, 0, 1])?;
		let t_i32_valid = Matrix::new_from_slice([4], &[2_i32, 1, 0, 1])?;
		let l_u8 =
			cross_entropy_with_options(&logits_mat, &t_u8, None, None, None, LossReduction::Mean)?
				.read_f32()?;
		let l_u32 =
			cross_entropy_with_options(&logits_mat, &t_u32, None, None, None, LossReduction::Mean)?
				.read_f32()?;
		let l_i32 = cross_entropy_with_options(
			&logits_mat,
			&t_i32_valid,
			None,
			None,
			None,
			LossReduction::Mean,
		)?
		.read_f32()?;
		assert_close(&l_u8, &l_i32, 1.0e-6);
		assert_close(&l_u32, &l_i32, 1.0e-6);

		// Out-of-range non-ignored target fails closed.
		let bad = Matrix::new_from_slice([4], &[2_i32, 99, 0, 1])?;
		assert_eq!(
			cross_entropy_with_options(
				&logits_mat,
				&bad,
				None,
				None,
				Some(-100),
				LossReduction::Mean
			)
			.err()
			.expect("out-of-range target must fail")
			.kind(),
			ErrorKind::InvalidArgument
		);
		Ok(())
	}
);

test_vk!(
	combine_losses_normalizes_weights_invariantly_and_scales_adjoints,
	runtime,
	{
		let p1 = Parameter::new("a", Matrix::new_from_f32([2], &[1.0, -2.0])?)?;
		let p2 = Parameter::new("b", Matrix::new_from_f32([2], &[3.0, 0.5])?)?;
		let z = Matrix::new_from_f32([2], &[0.0, 0.0])?;

		// Unnormalized: 2.0 * L1 + 6.0 * L2
		let l1_v = mse_with_options(&p1.data(), &z, None, LossReduction::Mean)?;
		let l2_v = mse_with_options(&p2.data(), &z, None, LossReduction::Mean)?;
		let unnorm = combine_losses(&[(&l1_v, 2.0), (&l2_v, 6.0)], false)?.read_f32()?[0];
		let expected_l1 = (1.0_f32 + 4.0) / 2.0;
		let expected_l2 = (9.0_f32 + 0.25) / 2.0;
		assert_close(&[unnorm], &[2.0 * expected_l1 + 6.0 * expected_l2], 1.0e-5);

		// Normalized: uniform weight rescaling invariance (1, 3) == (10, 30)
		let norm_a = combine_losses(&[(&l1_v, 1.0), (&l2_v, 3.0)], true)?.read_f32()?[0];
		let norm_b = combine_losses(&[(&l1_v, 10.0), (&l2_v, 30.0)], true)?.read_f32()?[0];
		assert_close(
			&[norm_a],
			&[0.25 * expected_l1 + 0.75 * expected_l2],
			1.0e-5,
		);
		assert_close(&[norm_a], &[norm_b], 1.0e-6);

		// Backward scales each term's parameter gradient by normalized weight (0.25 and 0.75)
		let tape = GradientTape::new();
		tape.watch(&p1)?;
		tape.watch(&p2)?;
		let t1 = mse_with_options(&p1.data(), &z, None, LossReduction::Mean)?;
		let t2 = mse_with_options(&p2.data(), &z, None, LossReduction::Mean)?;
		let total = combine_losses(&[(&t1, 1.0), (&t2, 3.0)], true)?;
		tape.backward(&total)?;
		// d(mean(x^2))/dx = x, scaled by 0.25 and 0.75
		assert_close(
			&p1.gradient().expect("p1 grad").read_f32()?,
			&[0.25, -0.5],
			1.0e-5,
		);
		assert_close(
			&p2.gradient().expect("p2 grad").read_f32()?,
			&[2.25, 0.375],
			1.0e-5,
		);

		// Error cases fail closed
		assert_eq!(
			combine_losses(&[], true).err().expect("empty").kind(),
			ErrorKind::InvalidArgument
		);
		assert_eq!(
			combine_losses(&[(&l1_v, -1.0)], false)
				.err()
				.expect("negative")
				.kind(),
			ErrorKind::InvalidArgument
		);
		assert_eq!(
			combine_losses(&[(&l1_v, 0.0)], true)
				.err()
				.expect("zero sum")
				.kind(),
			ErrorKind::InvalidArgument
		);
		assert_eq!(
			combine_losses(&[(&z, 1.0)], false)
				.err()
				.expect("non-scalar")
				.kind(),
			ErrorKind::InvalidArgument
		);
		Ok(())
	}
);
