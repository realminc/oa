use std::rc::Rc;

use oa::ml::{Module, ModuleRegistry, Parameter};

struct CharRnn {
	registry: ModuleRegistry,
	embedding: Rc<oa::ml::nn::Embedding>,
	recurrent: Rc<oa::ml::nn::Rnn>,
	head: Rc<oa::ml::nn::Linear>,
	hidden_size: usize,
}

impl CharRnn {
	fn new(_runtime: &oa::Runtime) -> oa::Result<Self> {
		let embedding = Rc::new(oa::ml::nn::Embedding::new_with_seed(3, 2, 11)?);
		let recurrent = Rc::new(oa::ml::nn::Rnn::new_with_seed(2, 2, 1, 12)?);
		let head = Rc::new(oa::ml::nn::Linear::new_with_seed(2, 3, 13)?);
		let alphabet =
			oa::Matrix::new_from_slice([3], &[u32::from(b'a'), u32::from(b'b'), u32::from(b'c')])?;
		let mut registry = ModuleRegistry::new();
		registry.register_module("embedding", embedding.clone())?;
		registry.register_module("recurrent", recurrent.clone())?;
		registry.register_module("head", head.clone())?;
		registry.register_buffer("alphabet", alphabet, true)?;
		Ok(Self {
			registry,
			embedding,
			recurrent,
			head,
			hidden_size: 2,
		})
	}
}

impl Module for CharRnn {
	fn forward(&self, input: &oa::Matrix) -> oa::Result<oa::Matrix> {
		let embedded = self.embedding.forward(input)?;
		let recurrent = self.recurrent.forward(&embedded)?;
		let [batch, sequence, _] = recurrent.shape() else {
			unreachable!("RNN guarantees a rank-three result")
		};
		// Matrix construction already proved the complete shape product fits usize.
		let rows = batch * sequence;
		self
			.head
			.forward(&recurrent.reshape([rows, self.hidden_size])?)
	}

	fn registry(&self) -> &ModuleRegistry {
		&self.registry
	}
}

struct Leaf {
	registry: ModuleRegistry,
}

impl Leaf {
	fn sharing(parameter: Parameter) -> oa::Result<Self> {
		let mut registry = ModuleRegistry::new();
		registry.register_parameter("value", parameter)?;
		Ok(Self { registry })
	}
}

impl Module for Leaf {
	fn forward(&self, input: &oa::Matrix) -> oa::Result<oa::Matrix> {
		Ok(input.clone())
	}

	fn registry(&self) -> &ModuleRegistry {
		&self.registry
	}
}

struct Branch {
	registry: ModuleRegistry,
}

impl Module for Branch {
	fn forward(&self, input: &oa::Matrix) -> oa::Result<oa::Matrix> {
		Ok(input.clone())
	}

	fn registry(&self) -> &ModuleRegistry {
		&self.registry
	}
}

test_vk!(
	module_tree_drives_one_complete_character_rnn_step,
	runtime,
	{
		let model = CharRnn::new(&runtime)?;

		assert!(model.parameters().is_empty());
		let named = model.all_named_parameters()?;
		assert_eq!(
			named.iter().map(|entry| entry.path()).collect::<Vec<_>>(),
			[
				"embedding.weight",
				"recurrent.layer0.weight_ih",
				"recurrent.layer0.weight_hh",
				"recurrent.layer0.bias_ih",
				"recurrent.layer0.bias_hh",
				"head.weight",
				"head.bias",
			]
		);
		assert_eq!(model.num_parameters()?, 27);
		let buffers = model.all_named_buffers()?;
		assert_eq!(buffers.len(), 1);
		assert_eq!(buffers[0].path(), "alphabet");
		assert!(buffers[0].persistent());
		assert_eq!(buffers[0].data().read::<u32>()?, [97, 98, 99]);

		assert!(model.is_training());
		{
			let _eval = model.scoped_eval();
			assert!(!model.is_training());
			assert!(!model.embedding.is_training());
			assert!(!model.recurrent.is_training());
			assert!(!model.head.is_training());
		}
		assert!(model.is_training());
		assert!(model.embedding.is_training());
		assert!(model.recurrent.is_training());
		assert!(model.head.is_training());

		let parameters = model.all_parameters()?;
		let mut optimizer = oa::ml::AdamW::new(parameters.clone(), 0.01)?;
		let indices = oa::Matrix::new_from_slice([1, 3], &[0_u32, 1, 2])?;
		let targets = oa::Matrix::new_from_slice([3], &[1_u32, 2, 0])?;
		let tape = oa::ml::GradientTape::new();
		let logits = model.forward(&indices)?;
		let loss = oa::ml::loss::cross_entropy(&logits, &targets)?;
		tape.backward(&loss)?;
		assert_eq!(logits.shape(), [3, 3]);
		assert!(loss.read_f32()?[0].is_finite());
		assert!(
			parameters
				.iter()
				.all(|parameter| parameter.gradient().is_some())
		);
		optimizer.step()?;
		assert_eq!(optimizer.step_count(), 1);
		Ok(())
	}
);

test_vk!(module_registration_rejects_ambiguous_ownership, runtime, {
	let parameter = Parameter::new("shared", oa::Matrix::new_from_f32([1], &[1.0])?)?;
	let mut direct = ModuleRegistry::new();
	direct.register_parameter("value", parameter.clone())?;
	assert_eq!(
		direct
			.register_parameter("alias", parameter.clone())
			.expect_err("duplicate direct parameter was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	assert_eq!(
		direct
			.register_buffer(
				"invalid.name",
				oa::Matrix::new_from_f32([1], &[0.0])?,
				false,
			)
			.expect_err("dotted local name was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	assert_eq!(
		oa::ml::AdamW::new([parameter.clone(), parameter.clone()], 0.01)
			.err()
			.expect("duplicate optimizer parameter was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);

	let left = Rc::new(Leaf::sharing(parameter.clone())?);
	let right = Rc::new(Leaf::sharing(parameter)?);
	let mut registry = ModuleRegistry::new();
	registry.register_module("left", left.clone())?;
	assert_eq!(
		registry
			.register_module("left_alias", left)
			.expect_err("duplicate child handle was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	registry.register_module("right", right)?;
	let branch = Branch { registry };
	let error = branch
		.all_named_parameters()
		.err()
		.expect("shared recursive parameter was accepted");
	assert_eq!(error.kind(), oa::ErrorKind::FailedPrecondition);
	assert!(error.message().contains("right.value"));
	Ok(())
});

test_vk!(dropout_module_obeys_train_and_eval_modes, runtime, {
	let dropout = oa::ml::nn::Dropout::new_with_seed(0.5, 0x4452_4f50)?;
	let input = oa::Matrix::new_from_f32([257], &[1.0; 257])?;
	let training = dropout.forward(&input)?.read_f32()?;
	assert!(training.contains(&0.0));
	assert!(training.contains(&2.0));
	assert!(dropout.parameters().is_empty());

	dropout.eval();
	assert_eq!(dropout.forward(&input)?.read_f32()?, vec![1.0; 257]);
	dropout.train(true);
	// Training forwards stream fresh mask positions per draw rather than
	// repeating one static pattern, and eval passes consume no draws.
	let second = dropout.forward(&input)?.read_f32()?;
	assert_ne!(second, training);
	// A fresh module with the same seed reproduces the identical draw
	// sequence — cross-run reproducibility survives per-forward streaming.
	let replayed = oa::ml::nn::Dropout::new_with_seed(0.5, 0x4452_4f50)?;
	assert_eq!(replayed.forward(&input)?.read_f32()?, training);
	assert_eq!(replayed.forward(&input)?.read_f32()?, second);
	assert_eq!(dropout.probability(), 0.5);
	assert_eq!(
		oa::ml::nn::Dropout::new(f32::NAN)
			.err()
			.expect("NaN probability was accepted")
			.kind(),
		oa::ErrorKind::InvalidArgument
	);
	Ok(())
});

test_vk!(
	utility_modules_preserve_views_and_validate_dimensions,
	runtime,
	{
		let input = oa::Matrix::new_from_f32(
			[2, 3, 4],
			&(0..24).map(|value| value as f32).collect::<Vec<_>>(),
		)?;
		let identity = oa::ml::nn::Identity::new();
		let identity_output = identity.forward(&input)?;
		assert_eq!(identity_output.shape(), [2, 3, 4]);
		assert_eq!(identity_output.read_f32()?, input.read_f32()?);

		let default_flatten = oa::ml::nn::Flatten::default();
		assert_eq!(default_flatten.start_dim(), 1);
		assert_eq!(default_flatten.end_dim(), -1);
		assert_eq!(default_flatten.forward(&input)?.shape(), [2, 12]);
		assert_eq!(
			oa::ml::nn::Flatten::new(0, 1).forward(&input)?.shape(),
			[6, 4]
		);
		assert_eq!(
			oa::ml::nn::Flatten::new(-2, -1).forward(&input)?.shape(),
			[2, 12]
		);
		assert_eq!(
			oa::ml::nn::Flatten::new(3, -1).forward(&input)?.shape(),
			input.shape()
		);
		for flatten in [
			oa::ml::nn::Flatten::new(-4, -1),
			oa::ml::nn::Flatten::new(2, 1),
			oa::ml::nn::Flatten::new(0, 3),
		] {
			assert_eq!(
				flatten
					.forward(&input)
					.err()
					.expect("invalid Flatten dimensions were accepted")
					.kind(),
				oa::ErrorKind::InvalidArgument
			);
		}
		Ok(())
	}
);

test_vk!(
	sequential_owns_and_forwards_registered_children_in_order,
	runtime,
	{
		let flatten = Rc::new(oa::ml::nn::Flatten::default());
		let head = Rc::new(oa::ml::nn::Linear::new_with_seed(12, 2, 991)?);
		let relu = Rc::new(oa::ml::nn::Relu::new());
		let mut sequence = oa::ml::nn::Sequential::new();
		assert!(sequence.is_empty());
		sequence.add(flatten)?;
		sequence.add_named("head", head.clone())?;
		sequence.add(relu.clone())?;
		assert_eq!(sequence.len(), 3);
		assert_eq!(
			sequence
				.all_named_parameters()?
				.iter()
				.map(|entry| entry.path())
				.collect::<Vec<_>>(),
			["head.weight", "head.bias"]
		);

		let input = oa::Matrix::new_from_f32([2, 3, 4], &[0.25; 24])?;
		let output = sequence.forward(&input)?;
		assert_eq!(output.shape(), [2, 2]);
		assert!(output.read_f32()?.iter().all(|value| *value >= 0.0));
		sequence.eval();
		assert!(!sequence.is_training());
		assert!(!head.is_training());
		assert!(!relu.is_training());

		let mut duplicate = oa::ml::nn::Sequential::new();
		duplicate.add(relu.clone())?;
		assert_eq!(
			duplicate
				.add(relu)
				.err()
				.expect("duplicate Sequential child was accepted")
				.kind(),
			oa::ErrorKind::InvalidArgument
		);
		Ok(())
	}
);

#[test]
fn scoped_eval_restores_mixed_module_modes() -> oa::Result<()> {
	let child = Rc::new(Branch {
		registry: ModuleRegistry::new(),
	});
	let mut registry = ModuleRegistry::new();
	registry.register_module("child", child.clone())?;
	let root = Branch { registry };
	root.train(true);
	child.eval();

	{
		let _scope = root.scoped_eval();
		assert!(!root.is_training());
		assert!(!child.is_training());
	}
	assert!(root.is_training());
	assert!(!child.is_training());
	Ok(())
}

test_vk!(
	frozen_parameter_receives_no_gradient_while_trainable_does,
	runtime,
	{
		// y = x @ frozen.weight + x @ trainable.weight composed through two
		// independent linear layers; freezing must block only the frozen
		// leaf while the trainable leaf and downstream paths keep flowing.
		let frozen_layer = oa::ml::nn::Linear::new_from_matrices(
			oa::Matrix::new_from_f32([1, 1], &[2.0])?,
			oa::Matrix::new_from_f32([1], &[0.0])?,
		)?;
		let trainable_layer = oa::ml::nn::Linear::new_from_matrices(
			oa::Matrix::new_from_f32([1, 1], &[3.0])?,
			oa::Matrix::new_from_f32([1], &[0.0])?,
		)?;
		frozen_layer.weight().set_requires_grad(false);
		let input = oa::Matrix::new_from_f32([1, 1], &[1.5])?;
		let target = oa::Matrix::new_from_f32([1, 1], &[0.0])?;
		let tape = oa::ml::GradientTape::new();
		let left = frozen_layer.forward(&input)?;
		let right = trainable_layer.forward(&input)?;
		let output = oa::matrix::add(&left, &right)?;
		let loss = oa::ml::loss::mse(&output, &target)?;
		tape.backward(&loss)?;
		drop(tape);
		runtime.checkpoint()?.wait()?;
		assert!(
			frozen_layer.weight().gradient().is_none(),
			"frozen parameter must not accumulate a gradient"
		);
		// d loss/d trainable_weight = 2 * output * x = 2 * 7.5 * 1.5 = 22.5
		let gradient = trainable_layer
			.weight()
			.gradient()
			.expect("trainable gradient")
			.read_f32()?;
		assert!(
			(gradient[0] - 22.5).abs() < 1.0e-3,
			"trainable gradient wrong: {}",
			gradient[0]
		);
		Ok(())
	}
);

test_vk!(
	shared_module_accumulates_contributions_from_both_uses,
	runtime,
	{
		// One module instance applied at two independent graph positions —
		// the tied-weight pattern. The single parameter object participates
		// in both operations; backward must sum both adjoint contributions
		// into the leaf rather than keeping only one.
		let layer = oa::ml::nn::Linear::new_from_matrices(
			oa::Matrix::new_from_f32([1, 1], &[2.0])?,
			oa::Matrix::new_from_f32([1], &[0.0])?,
		)?;
		let a = oa::Matrix::new_from_f32([1, 1], &[3.0])?;
		let b = oa::Matrix::new_from_f32([1, 1], &[5.0])?;
		let target = oa::Matrix::new_from_f32([1, 1], &[0.0])?;
		let tape = oa::ml::GradientTape::new();
		let y1 = layer.forward(&a)?;
		let y2 = layer.forward(&b)?;
		let loss1 = oa::ml::loss::mse(&y1, &target)?;
		let loss2 = oa::ml::loss::mse(&y2, &target)?;
		let total = oa::matrix::add(&loss1, &loss2)?;
		tape.backward(&total)?;
		drop(tape);
		runtime.checkpoint()?.wait()?;
		// d/dw = 2*y1*x1 + 2*y2*x2 = 2*6*3 + 2*10*5 = 36 + 100 = 136
		let gradient = layer
			.weight()
			.gradient()
			.expect("tied gradient")
			.read_f32()?;
		assert!(
			(gradient[0] - 136.0).abs() < 1.0e-2,
			"shared module parameter must sum both contributions, got {}",
			gradient[0]
		);
		Ok(())
	}
);

test_vk!(
	raw_composition_accumulates_gradient_when_parameter_is_watched,
	runtime,
	{
		// The audit finding: `parameter.data()` in raw matrix operations
		// records graph edges but no leaf, so backward silently dropped the
		// adjoint. `tape.watch` is the explicit registration path.
		let parameter = oa::ml::Parameter::new("raw", oa::Matrix::new_from_f32([1], &[2.0])?)?;
		let input = oa::Matrix::new_from_f32([1], &[3.0])?;
		let target = oa::Matrix::new_from_f32([1], &[0.0])?;
		let tape = oa::ml::GradientTape::new();
		tape.watch(&parameter)?;
		let output = oa::matrix::mul(&input, &parameter.data())?;
		let loss = oa::ml::loss::mse(&output, &target)?;
		tape.backward(&loss)?;
		drop(tape);
		runtime.checkpoint()?.wait()?;
		// d/dp mse(3p) = 2 * 3p * 3 = 18p = 36 at p = 2
		let gradient = parameter.gradient().expect("watched gradient").read_f32()?;
		assert!(
			(gradient[0] - 36.0).abs() < 1.0e-3,
			"watched raw-composition gradient wrong: {}",
			gradient[0]
		);
		Ok(())
	}
);

test_vk!(raw_composition_without_watch_drops_gradient, runtime, {
	// The pre-fix behavior pinned as documented semantics: an unwatched
	// parameter used through raw operations accumulates nothing.
	let parameter = oa::ml::Parameter::new("unwatched", oa::Matrix::new_from_f32([1], &[2.0])?)?;
	let input = oa::Matrix::new_from_f32([1], &[3.0])?;
	let target = oa::Matrix::new_from_f32([1], &[0.0])?;
	let tape = oa::ml::GradientTape::new();
	let output = oa::matrix::mul(&input, &parameter.data())?;
	let loss = oa::ml::loss::mse(&output, &target)?;
	tape.backward(&loss)?;
	drop(tape);
	runtime.checkpoint()?.wait()?;
	assert!(
		parameter.gradient().is_none(),
		"unwatched parameter must not accumulate a gradient"
	);
	Ok(())
});
