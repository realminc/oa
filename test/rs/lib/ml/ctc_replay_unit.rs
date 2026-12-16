use super::*;
use crate::Runtime;

fn assert_close(actual: &[f32], expected: &[f32]) {
	assert_eq!(actual.len(), expected.len());
	for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
		assert!((a - e).abs() <= 1e-4, "element {i}: {a} vs {e}");
	}
}

#[test]
#[ignore = "requires a hardware Vulkan compute device"]
fn captured_ctc_backward_rezeroes_the_atomic_accumulator() -> Result<()> {
	let runtime = Runtime::new()?;
	Runtime::set_default(runtime.clone());
	// [T=3, N=2, C=4] log probabilities; blank index 0.
	let log_probs_a_values: Vec<f32> = (0..24).map(|i| -(i as f32 + 1.0) * 0.125).collect();
	let log_probs_b_values: Vec<f32> = (0..24).map(|i| -(i as f32 + 3.0) * 0.0625).collect();
	let log_probs_a = Matrix::new_from_f32_on(&runtime, [3, 2, 4], &log_probs_a_values)?;
	let log_probs_b = Matrix::new_from_f32_on(&runtime, [3, 2, 4], &log_probs_b_values)?;
	let targets = Matrix::new_from_slice_on(&runtime, [2, 2], &[1_i32, 2, 1, 3])?;
	let input_lengths = Matrix::new_from_slice_on(&runtime, [2], &[3_i32, 3])?;
	let target_lengths = Matrix::new_from_slice_on(&runtime, [2], &[2_i32, 2])?;
	let blank = 0;
	// Eager oracles; their reads flush pending work so capture starts clean.
	let expected_a = ctc_backward(
		&log_probs_a,
		&targets,
		&input_lengths,
		&target_lengths,
		blank,
	)?
	.read_f32()?;
	let expected_b = ctc_backward(
		&log_probs_b,
		&targets,
		&input_lengths,
		&target_lengths,
		blank,
	)?
	.read_f32()?;
	let (mut plan, output) = runtime.capture(|| {
		ctc_backward(
			&log_probs_a,
			&targets,
			&input_lengths,
			&target_lengths,
			blank,
		)
	})?;
	runtime.submit(&plan)?.wait()?;
	assert_close(&output.read_f32()?, &expected_a);
	// Rebinding the input must not average stale accumulator sums.
	plan.bind_matrix_input(&log_probs_a, &log_probs_b)?;
	runtime.submit(&plan)?.wait()?;
	assert_close(&output.read_f32()?, &expected_b);
	Ok(())
}
