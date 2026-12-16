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
fn captured_compact_rows_backward_rezeroes_the_atomic_accumulator() -> Result<()> {
	let runtime = Runtime::new()?;
	Runtime::set_default(runtime.clone());
	let input = Matrix::new_from_f32_on(
		&runtime,
		[4, 3],
		&[
			1.0, 2.0, 3.0, //
			4.0, 5.0, 6.0, //
			7.0, 8.0, 9.0, //
			10.0, 11.0, 12.0,
		],
	)?;
	let mask = Matrix::new_from_f32_on(&runtime, [4], &[1.0, 0.0, 1.0, 1.0])?;
	let keys = compact_rows(&input, &mask)?;
	let shape = [4_usize, 3];
	let gradient_a_values: Vec<f32> = (0..12).map(|i| (i as f32 + 1.0) * 0.25).collect();
	let gradient_b_values: Vec<f32> = (0..12).map(|i| (i as f32 + 1.0) * -0.5).collect();
	let gradient_a = Matrix::new_from_f32_on(&runtime, shape, &gradient_a_values)?;
	let gradient_b = Matrix::new_from_f32_on(&runtime, shape, &gradient_b_values)?;
	// Eager oracles; their reads flush pending work so capture starts clean.
	for dispatch_args in [Some(&keys.dispatch_args), None] {
		let expected_a = compact_rows_backward(
			&gradient_a,
			&keys.row_map,
			&keys.count,
			dispatch_args,
			&shape,
		)?
		.read_f32()?;
		let expected_b = compact_rows_backward(
			&gradient_b,
			&keys.row_map,
			&keys.count,
			dispatch_args,
			&shape,
		)?
		.read_f32()?;
		let (mut plan, output) = runtime.capture(|| {
			compact_rows_backward(
				&gradient_a,
				&keys.row_map,
				&keys.count,
				dispatch_args,
				&shape,
			)
		})?;
		runtime.submit(&plan)?.wait()?;
		assert_close(&output.read_f32()?, &expected_a);
		// Rebinding the gradient slot must not average stale accumulator sums.
		plan.bind_matrix_input(&gradient_a, &gradient_b)?;
		runtime.submit(&plan)?.wait()?;
		assert_close(&output.read_f32()?, &expected_b);
	}
	Ok(())
}
