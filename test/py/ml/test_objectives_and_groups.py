"""Slice D Python GPU oracles: composable loss options, multi-term loss
normalization, named parameter groups (SGD/Adam/AdamW), and
clip_parameter_grad_norm beyond the 16-tensor fused limit."""

import math
import unittest

import oa
from oa.ml import (
	Adam,
	AdamW,
	GradientTape,
	LossReduction,
	Parameter,
	ParameterGroup,
	Sgd,
	clip_parameter_grad_norm,
	loss,
)


def _has_gpu() -> bool:
	try:
		oa.Runtime()
		return True
	except Exception:
		return False


@unittest.skipUnless(_has_gpu(), "Vulkan runtime required")
class SliceDObjectivesAndOptimizersTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_composable_loss_options_and_combine_losses(self) -> None:
		pred = Parameter(
			"pred",
			oa.Matrix.new_from_f32([2, 3], [0.2, -0.7, 1.4, 0.5, -1.2, 0.9], runtime=self.runtime),
		)
		target = oa.Matrix.new_from_f32([2, 3], [0.0, -0.2, 0.4, 0.9, -0.2, -0.1], runtime=self.runtime)
		weights = oa.Matrix.new_from_f32([2, 3], [1.0, 2.0, 0.5, 0.0, 1.5, 3.0], runtime=self.runtime)

		unreduced = loss.mse_with_options(pred.data(), target, reduction=LossReduction.Unreduced)
		self.assertEqual(unreduced.shape, [2, 3])
		reduced = loss.reduce_loss(unreduced, sample_weight=weights, reduction="mean")
		direct = loss.mse_with_options(pred.data(), target, sample_weight=weights, reduction="mean")
		self.assertAlmostEqual(reduced.read_f32()[0], direct.read_f32()[0], places=5)

		# Smooth-L1 with beta=1.0 agrees with smooth_l1; beta=0.5 differs cleanly
		s1 = loss.smooth_l1(pred.data(), target).read_f32()[0]
		s1_opt = loss.smooth_l1_with_options(pred.data(), target, beta=1.0).read_f32()[0]
		self.assertAlmostEqual(s1, s1_opt, places=5)
		s_half = loss.smooth_l1_with_options(pred.data(), target, beta=0.5).read_f32()[0]
		self.assertGreater(s_half, s1)

		# L1 and probability BCE with options
		l1_sum = loss.l1_with_options(pred.data(), target, sample_weight=weights, reduction="sum")
		self.assertGreater(l1_sum.read_f32()[0], 0.0)
		probs = oa.Matrix.new_from_f32([4], [0.1, 0.8, 0.3, 0.9], runtime=self.runtime)
		bin_t = oa.Matrix.new_from_f32([4], [0.0, 1.0, 0.0, 1.0], runtime=self.runtime)
		bce_unred = loss.bce_with_options(probs, bin_t, reduction="none")
		self.assertEqual(bce_unred.shape, [4])

		# Logit-domain BCE with extreme values + pos_weight + backward
		logits = Parameter(
			"logits",
			oa.Matrix.new_from_f32([2, 2], [-40.0, 40.0, -0.5, 1.25], runtime=self.runtime),
		)
		bin_y = oa.Matrix.new_from_f32([2, 2], [0.0, 1.0, 1.0, 0.0], runtime=self.runtime)
		pw = oa.Matrix.new_from_f32([2], [2.0, 0.5], runtime=self.runtime)
		with GradientTape() as tape:
			tape.watch(logits)
			l_base = loss.bce_with_logits(logits.data(), bin_y)
			l_pw = loss.bce_with_logits_with_options(
				logits.data(), bin_y, pos_weight=pw, reduction=LossReduction.Mean
			)
			total = loss.combine_losses([(l_base, 1.0), (l_pw, 3.0)], normalize=True)
			tape.backward(total)
		self.assertTrue(math.isfinite(total.read_f32()[0]))
		grad = logits.gradient().read_f32()
		self.assertTrue(all(math.isfinite(v) for v in grad))

		# Cross-entropy with class_weight, sample_weight, and ignore_index
		ce_logits = Parameter(
			"ce_logits",
			oa.Matrix.new_from_f32(
				[3, 3],
				[0.4, -0.2, 1.1, -0.8, 0.9, 0.3, 0.5, 0.1, -0.6],
				runtime=self.runtime,
			),
		)
		ce_targets = oa.Matrix.new_from_i32([3], [2, -100, 0], runtime=self.runtime)
		ce_cw = oa.Matrix.new_from_f32([3], [1.5, 0.5, 2.0], runtime=self.runtime)
		ce_sw = oa.Matrix.new_from_f32([3], [1.0, 4.0, 2.0], runtime=self.runtime)
		with GradientTape() as tape:
			tape.watch(ce_logits)
			ce_loss = loss.cross_entropy_with_options(
				ce_logits.data(),
				ce_targets,
				class_weight=ce_cw,
				sample_weight=ce_sw,
				ignore_index=-100,
				reduction="mean",
			)
			tape.backward(ce_loss)
		ce_grad = ce_logits.gradient().read_f32()
		# Row 1 was ignored -> exact zero gradient
		self.assertEqual(ce_grad[3:6], [0.0, 0.0, 0.0])

		# Uniform weight rescaling invariance for combine_losses(normalize=True)
		a = loss.mse_with_options(pred.data(), target, reduction="mean")
		b = loss.l1_with_options(pred.data(), target, reduction="mean")
		c1 = loss.combine_losses([(a, 1.0), (b, 3.0)], normalize=True).read_f32()[0]
		c2 = loss.combine_losses([(a, 10.0), (b, 30.0)], normalize=True).read_f32()[0]
		self.assertAlmostEqual(c1, c2, places=6)

	def test_parameter_groups_for_sgd_adam_adamw_and_large_grad_clip(self) -> None:
		for opt_name, builder in [
			("sgd", lambda g: Sgd.new_with_groups(g, learning_rate=0.1, momentum=0.0, weight_decay=0.1)),
			("adam", lambda g: Adam.new_with_groups(g, learning_rate=0.1)),
			("adamw", lambda g: AdamW.new_with_groups(g, learning_rate=0.1, weight_decay=0.1)),
		]:
			p_fast = Parameter("fast", oa.Matrix.new_from_f32([2], [1.0, 1.0], runtime=self.runtime))
			p_slow = Parameter("slow", oa.Matrix.new_from_f32([2], [1.0, 1.0], runtime=self.runtime))
			p_frozen = Parameter("frozen", oa.Matrix.new_from_f32([2], [1.0, 1.0], runtime=self.runtime))

			g_fast = ParameterGroup("fast", [p_fast], lr_scale=2.0, weight_decay=0.0)
			g_slow = ParameterGroup("slow", [p_slow], lr_scale=0.5, weight_decay=0.2)
			g_frozen = ParameterGroup("frozen", [p_frozen], frozen=True)
			self.assertEqual(g_fast.name, "fast")
			self.assertEqual(len(g_fast), 1)
			self.assertAlmostEqual(g_fast.lr_scale, 2.0)
			self.assertAlmostEqual(g_fast.weight_decay, 0.0)
			self.assertTrue(g_frozen.frozen)

			opt = builder([g_fast, g_slow, g_frozen])
			z = oa.Matrix.new_from_f32([2], [0.0, 0.0], runtime=self.runtime)
			with GradientTape() as tape:
				tape.watch(p_fast)
				tape.watch(p_slow)
				tape.watch(p_frozen)
				total = loss.combine_losses(
					[
						(loss.mse(p_fast.data(), z), 1.0),
						(loss.mse(p_slow.data(), z), 1.0),
						(loss.mse(p_frozen.data(), z), 1.0),
					],
					normalize=False,
				)
				tape.backward(total)
			opt.step()

			# Frozen group must stay untouched; fast group moves farther than slow group.
			self.assertEqual(p_frozen.data().read_f32(), [1.0, 1.0], msg=opt_name)
			fast_delta = abs(1.0 - p_fast.data().read_f32()[0])
			slow_delta = abs(1.0 - p_slow.data().read_f32()[0])
			self.assertGreater(fast_delta, slow_delta, msg=opt_name)

		# clip_parameter_grad_norm must handle >16 parameters via device reduction fallback
		params = [
			Parameter(f"p{i}", oa.Matrix.new_from_f32([2], [2.0, 0.0], runtime=self.runtime))
			for i in range(20)
		]
		z = oa.Matrix.new_from_f32([2], [0.0, 0.0], runtime=self.runtime)
		with GradientTape() as tape:
			terms = []
			for p in params:
				tape.watch(p)
				terms.append((loss.mse(p.data(), z), 1.0))
			total = loss.combine_losses(terms, normalize=False)
			tape.backward(total)
		clip_parameter_grad_norm(params, 1.0)
		sq_norm = sum(v * v for p in params for v in p.gradient().read_f32())
		self.assertAlmostEqual(math.sqrt(sq_norm), 1.0, places=4)


if __name__ == "__main__":
	unittest.main()
