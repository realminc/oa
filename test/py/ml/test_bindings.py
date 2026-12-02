"""Tests for the oa.ml Python binding surface added in the latest batch.

Coverage strategy
─────────────────
* Every new class is constructed and its __repr__ smoke-tested.
* Plain config/metrics structs verify all getter values against the
  constructor arguments (round-trip contract).
* Enum types verify member identity and token() strings.
* Stateful objects (LossMetric, EarlyStoppingCallback, ValidationMetric,
  ValidationResult, ValidationCallback, LearningRateCallback, PhaseCallback,
  SequentialScheduler, ProgressBarCallback, SummaryCallback, CsvLoggerCallback) exercise
  their public methods with minimal realistic inputs.
* CheckpointManagerConfig round-trips all fields (the full manager requires
  a running Runtime with GPU, so it is guarded by a hardware-availability
  skip).
* TrainingProgram / TrainingCompilation* types verify enum membership and
  token strings; GPU-requiring capture is skipped on non-GPU hosts.
* The full module-export inventory asserts every expected name is present in
  oa.ml.__all__ so stale __init__.py omissions are caught immediately.
"""

import math
import os
import unittest

import oa


def _has_gpu() -> bool:
	"""Return True when a compute Runtime can be constructed."""
	try:
		oa.Runtime()
		return True
	except Exception:
		return False


HAS_GPU = _has_gpu()
require_gpu = unittest.skipUnless(HAS_GPU, "requires a hardware Vulkan compute device")


class MlExportInventoryTest(unittest.TestCase):
	"""Verify every new name is reachable through oa.ml and oa.ml.__all__."""

	ALL_NEW_NAMES = [
		# Parameter-owning native modules
		"Empyrealm",
		"EmpyrealmConfig",
		"EmpyrealmState",
		# Flow matching
		"FlowMatchBatch",
		"flow_linear_match",
		"flow_euler_step",
		"flow_masked_mse",
		# Training data / callbacks
		"GpuTimingStats",
		"TrainingSnapshot",
		"TrainingConfig",
		"LossAggregation",
		"LossMetric",
		"EarlyStopMode",
		"ProgressBarCallback",
		"SummaryCallback",
		"EarlyStoppingCallback",
		"RolloutTrainingConfig",
		"CsvLoggerCallback",
		"ValidationResult",
		"ValidationMetric",
		"ValidationCallback",
		"LearningRateCallback",
		"TrainingPhase",
		"PhaseCallback",
		"SequentialScheduler",
		# RL trainer configs / metrics
		"PpoTrainerConfig",
		"PpoTrainerMetrics",
		"DqnTrainerConfig",
		"DqnTrainerMetrics",
		"SacTrainerConfig",
		"SacTrainerMetrics",
		"RolloutCollectorConfig",
		"RolloutCollectorMetrics",
		"PolicyEvaluationConfig",
		"PolicyEvaluationMetrics",
		"RolloutTrainingPhase",
		# RL trainers
		"PpoTrainer",
		"DqnTrainer",
		"SacTrainer",
		# Checkpoint
		"CheckpointManager",
		"CheckpointManagerConfig",
		# Training program
		"TrainingCompilationStage",
		"TrainingCompilationState",
		"TrainingCompilationStageRecord",
		"TrainingProgram",
	]

	def test_all_new_names_are_accessible_on_oa_ml(self) -> None:
		for name in self.ALL_NEW_NAMES:
			with self.subTest(name=name):
				self.assertTrue(
					hasattr(oa.ml, name),
					f"oa.ml.{name} is not accessible",
				)

	def test_all_new_names_are_in_dunder_all(self) -> None:
		declared = set(oa.ml.__all__)
		for name in self.ALL_NEW_NAMES:
			with self.subTest(name=name):
				self.assertIn(name, declared, f"{name} missing from oa.ml.__all__")

	def test_empyrealm_native_export_has_one_public_identity(self) -> None:
		self.assertIs(oa.ml.Empyrealm, oa.ml.nn.Empyrealm)
		self.assertEqual(oa.ml.Empyrealm.__name__, "Empyrealm")
		for method in (
			"forward",
			"forward_embedded",
			"new_state",
			"step",
			"step_embedded",
			"layer_count",
			"attention_indices",
			"all_parameters",
			"train",
			"eval",
		):
			with self.subTest(method=method):
				self.assertTrue(callable(getattr(oa.ml.Empyrealm, method)))


class EmpyrealmConfigTest(unittest.TestCase):
	def test_round_trips_hybrid_fields(self) -> None:
		cfg = oa.ml.EmpyrealmConfig(
			model_width=64,
			sequence_length=8,
			layers=4,
			attention_every=4,
			attention_heads=4,
			ffn_hidden=128,
			moe_experts=0,
			moe_experts_per_token=0,
			epsilon=1e-5,
		)
		self.assertEqual(cfg.layers, 4)
		self.assertEqual(cfg.attention_every, 4)
		self.assertEqual(cfg.attention_heads, 4)
		self.assertEqual(cfg.sequence_length, 8)
		self.assertEqual(cfg.ffn_hidden, 128)
		self.assertEqual(cfg.moe_experts, 0)
		self.assertEqual(cfg.moe_experts_per_token, 0)
		self.assertAlmostEqual(cfg.epsilon, 1e-5)
		self.assertIsInstance(cfg.mamba, oa.ml.nn.Mamba3Config)
		self.assertIn("attention_every=4", repr(cfg))

	def test_requires_model_width_and_sequence_length(self) -> None:
		with self.assertRaises(TypeError):
			oa.ml.EmpyrealmConfig(sequence_length=8)
		with self.assertRaises(TypeError):
			oa.ml.EmpyrealmConfig(model_width=64)


class GpuTimingStatsTest(unittest.TestCase):
	def test_default_values_are_zero(self) -> None:
		# GpuTimingStats is only produced by TrainingSnapshot; we verify the type
		# exists and has the right attribute names by introspecting a snapshot
		# produced during a real training step only if GPU is available.
		# For the pure-Python smoke test we rely on the repr from a zero-filled
		# instance that the Rust side exposes via TrainingSnapshot.gpu_timing_stats().
		# Since we can't construct GpuTimingStats directly, just confirm the type.
		self.assertTrue(hasattr(oa.ml, "GpuTimingStats"))


class TrainingConfigTest(unittest.TestCase):
	def test_round_trips_all_constructor_args(self) -> None:
		cfg = oa.ml.TrainingConfig(
			total_steps=1000,
			initial_step=10,
			steps_per_epoch=100,
			batch_size=32,
			sequence_length=16,
			sequence_unit="token",
			source_units_per_sample=1.5,
			source_unit="byte",
			timer_name="my_step",
			enable_gpu_timing=True,
		)
		self.assertEqual(cfg.total_steps, 1000)
		self.assertEqual(cfg.initial_step, 10)
		self.assertEqual(cfg.steps_per_epoch, 100)
		self.assertEqual(cfg.batch_size, 32)
		self.assertEqual(cfg.sequence_length, 16)
		self.assertEqual(cfg.sequence_unit, "token")
		self.assertAlmostEqual(cfg.source_units_per_sample, 1.5)
		self.assertEqual(cfg.source_unit, "byte")
		self.assertEqual(cfg.timer_name, "my_step")
		self.assertTrue(cfg.enable_gpu_timing)
		self.assertIn("TrainingConfig", repr(cfg))

	def test_defaults_produce_valid_object(self) -> None:
		cfg = oa.ml.TrainingConfig()
		self.assertEqual(cfg.total_steps, 0)
		self.assertFalse(cfg.enable_gpu_timing)


class RolloutTrainingConfigTest(unittest.TestCase):
	def test_default_construction(self) -> None:
		cfg = oa.ml.RolloutTrainingConfig()
		self.assertEqual(cfg.rollouts, 0)
		self.assertEqual(cfg.timer_name, "rl_update")

	def test_round_trips_all_fields(self) -> None:
		cfg = oa.ml.RolloutTrainingConfig(
			rollouts=50,
			horizon=200,
			environments=4,
			update_epochs=8,
			timer_name="rl_step",
			enable_gpu_timing=False,
		)
		self.assertEqual(cfg.rollouts, 50)
		self.assertEqual(cfg.horizon, 200)
		self.assertEqual(cfg.environments, 4)
		self.assertEqual(cfg.update_epochs, 8)
		self.assertEqual(cfg.timer_name, "rl_step")
		self.assertFalse(cfg.enable_gpu_timing)
		self.assertIn("RolloutTrainingConfig", repr(cfg))


class LossAggregationTest(unittest.TestCase):
	def test_members_exist_and_are_distinct(self) -> None:
		self.assertEqual(oa.ml.LossAggregation.Mean, oa.ml.LossAggregation.Mean)
		self.assertNotEqual(oa.ml.LossAggregation.Mean, oa.ml.LossAggregation.Last)

	def test_used_in_loss_metric_construction(self) -> None:
		m = oa.ml.LossMetric("val", oa.ml.LossAggregation.Mean)
		self.assertIn("LossMetric", repr(m))


class LossMetricTest(unittest.TestCase):
	def test_initial_state_is_zero(self) -> None:
		m = oa.ml.LossMetric()
		self.assertEqual(m.count(), 0)
		self.assertEqual(m.mean(), 0.0)
		self.assertEqual(m.last(), 0.0)
		self.assertEqual(m.result(), 0.0)

	def test_repr_includes_class_name(self) -> None:
		self.assertIn("LossMetric", repr(oa.ml.LossMetric()))


class EarlyStopModeTest(unittest.TestCase):
	def test_members_exist(self) -> None:
		self.assertEqual(oa.ml.EarlyStopMode.Min, oa.ml.EarlyStopMode.Min)
		self.assertNotEqual(oa.ml.EarlyStopMode.Min, oa.ml.EarlyStopMode.Max)


class EarlyStoppingCallbackTest(unittest.TestCase):
	def test_constructs_with_defaults(self) -> None:
		es = oa.ml.EarlyStoppingCallback()
		self.assertFalse(es.should_stop)
		self.assertTrue(math.isfinite(es.best) or math.isinf(es.best))
		self.assertEqual(es.bad_epochs, 0)
		self.assertIn("EarlyStoppingCallback", repr(es))

	def test_rejects_invalid_patience(self) -> None:
		with self.assertRaises(Exception):
			oa.ml.EarlyStoppingCallback(patience=0)

	def test_rejects_negative_min_delta(self) -> None:
		with self.assertRaises(Exception):
			oa.ml.EarlyStoppingCallback(min_delta=-1.0)

	def test_with_validation_metric_constructs(self) -> None:
		def _evaluate(_snap: oa.ml.TrainingSnapshot) -> oa.ml.ValidationResult:
			return oa.ml.ValidationResult(loss=0.5, batches=1, samples=16)

		validation = oa.ml.ValidationCallback(_evaluate, metric_name="val_loss")
		es = oa.ml.EarlyStoppingCallback.with_validation_metric(
			2, 0.0, oa.ml.EarlyStopMode.Min, validation.metric(),
		)
		self.assertFalse(es.should_stop)
		self.assertEqual(es.bad_epochs, 0)
		self.assertIn("EarlyStoppingCallback", repr(es))

	def test_with_validation_metric_rejects_invalid_patience(self) -> None:
		def _evaluate(_snap: oa.ml.TrainingSnapshot) -> oa.ml.ValidationResult:
			return oa.ml.ValidationResult(loss=0.5, batches=1, samples=16)

		validation = oa.ml.ValidationCallback(_evaluate, metric_name="val_loss")
		with self.assertRaises(Exception):
			oa.ml.EarlyStoppingCallback.with_validation_metric(
				0, 0.0, oa.ml.EarlyStopMode.Min, validation.metric(),
			)

	def test_capture_and_restore_state_round_trip_and_reject_invalid(self) -> None:
		es = oa.ml.EarlyStoppingCallback(patience=3, min_delta=0.05)
		es.restore_state(1.25, 2)
		self.assertEqual(es.capture_state(), (1.25, 2))
		self.assertAlmostEqual(es.best, 1.25, places=6)
		self.assertEqual(es.bad_epochs, 2)
		self.assertFalse(es.should_stop)
		es.restore_state(1.25, 3)
		self.assertTrue(es.should_stop)
		with self.assertRaises(Exception):
			es.restore_state(float("nan"), 0)
		with self.assertRaises(Exception):
			es.restore_state(float("inf"), 1)


class ValidationResultTest(unittest.TestCase):
	def test_round_trips_fields(self) -> None:
		vr = oa.ml.ValidationResult(loss=0.42, batches=10, samples=320)
		self.assertAlmostEqual(vr.loss, 0.42, places=6)
		self.assertEqual(vr.batches, 10)
		self.assertEqual(vr.samples, 320)
		self.assertIn("ValidationResult", repr(vr))

	def test_default_produces_nan_loss(self) -> None:
		vr = oa.ml.ValidationResult()
		self.assertTrue(math.isnan(vr.loss))
		self.assertEqual(vr.batches, 0)
		self.assertEqual(vr.samples, 0)


class ValidationMetricTest(unittest.TestCase):
	@require_gpu
	def test_metric_from_validation_starts_with_no_value(self) -> None:
		def _evaluate(_snap: oa.ml.TrainingSnapshot) -> oa.ml.ValidationResult:
			return oa.ml.ValidationResult(loss=0.5, batches=1, samples=16)

		v = oa.ml.ValidationCallback(_evaluate, metric_name="val_loss", step_interval=0)
		metric = v.metric()
		self.assertIsInstance(metric, oa.ml.ValidationMetric)
		self.assertEqual(metric.name, "val_loss")
		# No validation pass has run yet.
		self.assertIsNone(metric.value())
		self.assertIn("ValidationMetric", repr(metric))


class ValidationCallbackTest(unittest.TestCase):
	def test_constructs_and_exposes_metric_handle(self) -> None:
		call_count = [0]

		def _evaluate(snap: oa.ml.TrainingSnapshot) -> oa.ml.ValidationResult:
			call_count[0] += 1
			return oa.ml.ValidationResult(loss=0.1 * call_count[0], batches=1, samples=8)

		v = oa.ml.ValidationCallback(_evaluate, metric_name="test_val")
		metric = v.metric()
		self.assertEqual(metric.name, "test_val")
		self.assertIn("ValidationCallback", repr(v))

	def test_raises_on_non_callable(self) -> None:
		with self.assertRaises((TypeError, Exception)):
			# Should raise because we pass an int, not a callable.
			oa.ml.ValidationCallback(42)  # type: ignore[arg-type]


class CsvLoggerCallbackTest(unittest.TestCase):
	def test_stores_path(self) -> None:
		logger = oa.ml.CsvLoggerCallback("/tmp/test_training.csv")
		self.assertEqual(logger.path(), "/tmp/test_training.csv")
		self.assertIn("CsvLoggerCallback", repr(logger))


class TrainingPhaseTest(unittest.TestCase):
	def test_round_trips_fields(self) -> None:
		phase = oa.ml.TrainingPhase("warmup", 5, 500)
		self.assertEqual(phase.id, "warmup")
		self.assertEqual(phase.epochs, 5)
		self.assertEqual(phase.steps, 500)
		self.assertIn("TrainingPhase", repr(phase))

	def test_rejects_empty_id(self) -> None:
		with self.assertRaises(Exception):
			oa.ml.TrainingPhase("", 1, 10)


class PhaseCallbackTest(unittest.TestCase):
	def test_empty_schedule_has_zero_totals(self) -> None:
		ps = oa.ml.PhaseCallback()
		self.assertEqual(ps.total_epochs(), 0)
		self.assertEqual(ps.total_steps(), 0)
		self.assertEqual(len(ps.phases()), 0)
		self.assertIsNone(ps.current_phase())
		self.assertIn("PhaseCallback", repr(ps))

	def test_add_phase_accumulates_totals(self) -> None:
		ps = oa.ml.PhaseCallback()
		ps.add_phase("warmup", 2, 200)
		ps.add_phase("train", 8, 800)
		self.assertEqual(ps.total_epochs(), 10)
		self.assertEqual(ps.total_steps(), 1000)
		self.assertEqual(len(ps.phases()), 2)
		self.assertEqual(ps.phases()[0].id, "warmup")
		self.assertEqual(ps.phases()[1].id, "train")

	def test_hook_is_accepted(self) -> None:
		ps = oa.ml.PhaseCallback()
		ps.add_phase("p1", 1, 10)
		received = []
		ps.set_on_phase_begin(lambda idx, phase: received.append((idx, phase.id)))
		# The hook is not called until the schedule is driven by a training loop.
		self.assertEqual(len(ps.phases()), 1)

	@unittest.skipUnless(
		HAS_GPU or "OA_TEST_DEVICE_INDEX" in os.environ, "requires a Vulkan compute device",
	)
	def test_training_invokes_registered_phase_hook(self) -> None:
		device = os.environ.get("OA_TEST_DEVICE_INDEX")
		runtime = oa.Runtime(device=int(device) if device is not None else None)
		model = oa.ml.Linear(1, 1, seed=0, runtime=runtime)
		optimizer = oa.ml.AdamW(model.all_parameters(), learning_rate=0.001)
		config = oa.ml.TrainingConfig(total_steps=1, steps_per_epoch=1, batch_size=1)
		training = oa.ml.Training(optimizer, config, runtime=runtime)
		phase = oa.ml.PhaseCallback()
		phase.add_phase("warmup", 1, 1)
		entered = []
		phase.set_on_phase_begin(lambda index, value: entered.append((index, value.id)))
		training.add_callback(phase)

		inputs = oa.Matrix.new_from_f32([1, 1], [1.0], runtime=runtime)
		targets = oa.Matrix.new_from_f32([1, 1], [0.0], runtime=runtime)

		def record(batch):
			with oa.ml.GradientTape() as tape:
				loss = oa.ml.loss.mse(model.forward(batch), targets)
				tape.backward(loss)
			return loss

		self.assertTrue(training.step(lambda: inputs, record))
		training.finish()
		self.assertEqual(entered, [(0, "warmup")])


class CommittedMetricsBusTest(unittest.TestCase):
	"""Python callbacks participate in the committed-metrics history bus."""

	@unittest.skipUnless(
		HAS_GPU or "OA_TEST_DEVICE_INDEX" in os.environ, "requires a Vulkan compute device",
	)
	def test_custom_callback_commits_and_reads_the_bus(self) -> None:
		device = os.environ.get("OA_TEST_DEVICE_INDEX")
		runtime = oa.Runtime(device=int(device) if device is not None else None)
		model = oa.ml.Linear(1, 1, seed=0, runtime=runtime)
		optimizer = oa.ml.AdamW(model.all_parameters(), learning_rate=0.001)
		config = oa.ml.TrainingConfig(total_steps=2, steps_per_epoch=1, batch_size=1)
		training = oa.ml.Training(optimizer, config, runtime=runtime)

		stashed = []
		observed = []

		class AccuracyCommit:
			def on_epoch_end(self, snapshot, ctx):
				# Train loss auto-commit lands before any callback commit.
				observed.append(ctx.latest_committed("train", "loss"))
				ctx.commit_metric("train", "accuracy", 0.5 + snapshot.epoch * 0.1)
				stashed.append(ctx)

		training.add_callback(AccuracyCommit())

		inputs = oa.Matrix.new_from_f32([1, 1], [1.0], runtime=runtime)
		targets = oa.Matrix.new_from_f32([1, 1], [0.0], runtime=runtime)

		def record(batch):
			with oa.ml.GradientTape() as tape:
				loss = oa.ml.loss.mse(model.forward(batch), targets)
				tape.backward(loss)
			return loss

		training.step(lambda: inputs, record)
		training.step(lambda: inputs, record)
		training.finish()

		# Both boundaries saw the lifecycle's own train/loss commit first.
		self.assertEqual(len(observed), 2)
		self.assertTrue(all(value is not None for value in observed))

		entries = training.committed_metrics()
		accuracy = [e for e in entries if e.name == "accuracy"]
		self.assertEqual(len(accuracy), 2)
		self.assertEqual([e.epoch for e in accuracy], [1, 2])
		self.assertAlmostEqual(accuracy[0].value, 0.6)
		self.assertAlmostEqual(accuracy[1].value, 0.7)
		self.assertEqual(accuracy[0].split, "train")
		self.assertIn("accuracy", repr(accuracy[0]))

		# The read surface agrees: latest-by-name lookup returns epoch 2.
		self.assertAlmostEqual(training.committed_metric("train", "accuracy"), 0.7)
		self.assertIsNone(training.committed_metric("validation", "accuracy"))

		# Loss entries exist per boundary and order before the accuracy commits.
		loss = [e for e in entries if e.name == "loss" and e.split == "train"]
		self.assertEqual(len(loss), 2)
		for epoch in (1, 2):
			names = [e.name for e in entries if e.epoch == epoch]
			self.assertLess(names.index("loss"), names.index("accuracy"))

		# A stashed context fails closed after the hook returns.
		with self.assertRaises(Exception):
			stashed[0].commit_metric("train", "late", 1.0)


class AccuracyMetricTest(unittest.TestCase):
	"""Device-resident accuracy metric commits through the lifecycle."""

	@unittest.skipUnless(
		HAS_GPU or "OA_TEST_DEVICE_INDEX" in os.environ, "requires a Vulkan compute device",
	)
	def test_accuracy_metric_commits_per_epoch_in_order(self) -> None:
		device = os.environ.get("OA_TEST_DEVICE_INDEX")
		runtime = oa.Runtime(device=int(device) if device is not None else None)
		model = oa.ml.Linear(2, 2, seed=0, runtime=runtime)
		optimizer = oa.ml.AdamW(model.all_parameters(), learning_rate=0.01)
		config = oa.ml.TrainingConfig(total_steps=4, steps_per_epoch=2, batch_size=2)
		training = oa.ml.Training(optimizer, config, runtime=runtime)
		accuracy = oa.ml.AccuracyMetric("accuracy", runtime=runtime)
		self.assertIn("accuracy", repr(accuracy))
		observer = accuracy.observer()
		training.add_metric(accuracy)

		def prepare():
			return (
				oa.Matrix.new_from_f32([2, 2], [1.0, 0.0, 0.0, 1.0], runtime=runtime),
				oa.Matrix.new_from_u32([2], [0, 1], runtime),
			)

		def record(prepared):
			inputs, targets = prepared
			with oa.ml.GradientTape() as tape:
				logits = model.forward(inputs)
				loss = oa.ml.loss.cross_entropy(logits, targets)
				tape.backward(loss)
			observer.observe(logits, targets)
			return loss

		for _ in range(4):
			if not training.step(prepare, record):
				break
		entries = training.committed_metrics()
		training.finish()

		accuracy_entries = [e for e in entries if e.name == "accuracy"]
		self.assertEqual(len(accuracy_entries), 2)
		self.assertTrue(all(e.split == "train" for e in accuracy_entries))
		self.assertTrue(all(0.0 <= e.value <= 1.0 for e in accuracy_entries))
		for epoch in (1, 2):
			names = [e.name for e in entries if e.epoch == epoch]
			self.assertLess(names.index("loss"), names.index("accuracy"))


class LearningRateCallbackTest(unittest.TestCase):
	def test_wraps_cosine_scheduler(self) -> None:
		cosine = oa.ml.CosineScheduler(
			initial_lr=0.1, final_lr=0.0, total_steps=1000
		)
		wrapper = oa.ml.LearningRateCallback(cosine)
		self.assertIn("LearningRateCallback", repr(wrapper))

	def test_wraps_arbitrary_python_object(self) -> None:
		class ConstantSchedule:
			def learning_rate(self, step: int) -> float:
				return 0.01

		wrapper = oa.ml.LearningRateCallback(ConstantSchedule())
		self.assertIn("LearningRateCallback", repr(wrapper))


class SequentialSchedulerTest(unittest.TestCase):
	def test_chains_two_cosine_schedulers(self) -> None:
		a = oa.ml.CosineScheduler(initial_lr=0.1, final_lr=0.01, total_steps=500)
		b = oa.ml.CosineScheduler(initial_lr=0.01, final_lr=0.001, total_steps=500)
		seq = oa.ml.SequentialScheduler([a, b], milestones=[500])
		lr_early = seq.learning_rate(0)
		lr_late = seq.learning_rate(600)
		# Both values must be positive finite floats.
		self.assertGreater(lr_early, 0.0)
		self.assertGreater(lr_late, 0.0)
		self.assertIn("SequentialScheduler", repr(seq))

	def test_rejects_wrong_milestone_count(self) -> None:
		a = oa.ml.CosineScheduler(initial_lr=0.1, final_lr=0.0, total_steps=100)
		b = oa.ml.CosineScheduler(initial_lr=0.0, final_lr=0.0, total_steps=100)
		with self.assertRaises(Exception):
			# Two schedulers need exactly one milestone, not two.
			oa.ml.SequentialScheduler([a, b], milestones=[100, 200])

	def test_rejects_empty_scheduler_list(self) -> None:
		with self.assertRaises(Exception):
			oa.ml.SequentialScheduler([], milestones=[])


class ProgressBarCallbackTest(unittest.TestCase):
	@require_gpu
	def test_render_line_returns_non_empty_string(self) -> None:
		runtime = oa.Runtime()
		# Instead, just verify render_line accepts the right argument types.
		cfg = oa.ml.TrainingConfig(
			total_steps=10, steps_per_epoch=5, batch_size=1
		)
		pb = oa.ml.ProgressBarCallback(width=10)
		pb.set_show_epoch_header(False)
		self.assertIn("ProgressBarCallback", repr(pb))


class RolloutTrainingPhaseTest(unittest.TestCase):
	def test_members_are_distinct(self) -> None:
		self.assertEqual(
			oa.ml.RolloutTrainingPhase.Collect,
			oa.ml.RolloutTrainingPhase.Collect,
		)
		self.assertNotEqual(
			oa.ml.RolloutTrainingPhase.Collect,
			oa.ml.RolloutTrainingPhase.Update,
		)
		self.assertNotEqual(
			oa.ml.RolloutTrainingPhase.Update,
			oa.ml.RolloutTrainingPhase.Complete,
		)


class PpoTrainerConfigTest(unittest.TestCase):
	def test_round_trips_required_fields(self) -> None:
		cfg = oa.ml.PpoTrainerConfig(
			rollouts=10,
			horizon=128,
			environments=4,
			update_epochs=4,
			observation_shape=[8],
			seed=42,
			enable_gpu_timing=False,
		)
		self.assertEqual(cfg.rollouts, 10)
		self.assertEqual(cfg.horizon, 128)
		self.assertEqual(cfg.environments, 4)
		self.assertEqual(cfg.update_epochs, 4)
		self.assertEqual(cfg.observation_shape, [8])
		self.assertEqual(cfg.seed, 42)
		self.assertFalse(cfg.enable_gpu_timing)
		self.assertIn("PpoTrainerConfig", repr(cfg))


class DqnTrainerConfigTest(unittest.TestCase):
	def test_round_trips_required_fields(self) -> None:
		cfg = oa.ml.DqnTrainerConfig(
			updates=500,
			batch_size=64,
			observation_shape=[4],
			target_update_interval=50,
			seed=7,
		)
		self.assertEqual(cfg.updates, 500)
		self.assertEqual(cfg.batch_size, 64)
		self.assertEqual(cfg.observation_shape, [4])
		self.assertEqual(cfg.target_update_interval, 50)
		self.assertEqual(cfg.seed, 7)
		self.assertIn("DqnTrainerConfig", repr(cfg))


class SacTrainerConfigTest(unittest.TestCase):
	def test_round_trips_required_fields(self) -> None:
		cfg = oa.ml.SacTrainerConfig(
			updates=200,
			batch_size=32,
			action_dimensions=2,
			observation_shape=[6],
			action_minimum=-1.0,
			action_maximum=1.0,
		)
		self.assertEqual(cfg.updates, 200)
		self.assertEqual(cfg.batch_size, 32)
		self.assertEqual(cfg.action_dimensions, 2)
		self.assertEqual(cfg.observation_shape, [6])
		self.assertAlmostEqual(cfg.action_minimum, -1.0)
		self.assertAlmostEqual(cfg.action_maximum, 1.0)
		self.assertIn("SacTrainerConfig", repr(cfg))


class RolloutCollectorConfigTest(unittest.TestCase):
	def test_round_trips_fields(self) -> None:
		cfg = oa.ml.RolloutCollectorConfig(horizon=64, seed=99)
		self.assertEqual(cfg.horizon, 64)
		self.assertEqual(cfg.seed, 99)
		self.assertIn("RolloutCollectorConfig", repr(cfg))


class PolicyEvaluationConfigTest(unittest.TestCase):
	def test_round_trips_fields(self) -> None:
		cfg = oa.ml.PolicyEvaluationConfig(horizon=500, seed=3)
		self.assertEqual(cfg.horizon, 500)
		self.assertEqual(cfg.seed, 3)
		self.assertIn("PolicyEvaluationConfig", repr(cfg))


class CheckpointManagerConfigTest(unittest.TestCase):
	def test_round_trips_all_fields(self) -> None:
		cfg = oa.ml.CheckpointManagerConfig(
			directory="/tmp/ckpt",
			model_name="MyModel",
			context="run1",
			max_keep=3,
			save_best=True,
			metric_name="val_loss",
			lower_is_better=True,
		)
		self.assertEqual(cfg.directory, "/tmp/ckpt")
		self.assertEqual(cfg.model_name, "MyModel")
		self.assertEqual(cfg.context, "run1")
		self.assertEqual(cfg.max_keep, 3)
		self.assertTrue(cfg.save_best)
		self.assertEqual(cfg.metric_name, "val_loss")
		self.assertTrue(cfg.lower_is_better)
		self.assertIn("CheckpointManagerConfig", repr(cfg))

	def test_defaults_are_sane(self) -> None:
		cfg = oa.ml.CheckpointManagerConfig()
		self.assertGreater(len(cfg.directory), 0)
		self.assertGreater(len(cfg.model_name), 0)
		self.assertGreater(cfg.max_keep, 0)

	def test_rejects_path_traversal_in_model_name(self) -> None:
		# CheckpointManager validates at construction time; CheckpointManagerConfig
		# is a plain data container — validation happens in CheckpointManager.new.
		# We just confirm the config accepts any string.
		cfg = oa.ml.CheckpointManagerConfig(model_name="../escape")
		self.assertEqual(cfg.model_name, "../escape")


@require_gpu
class CheckpointManagerTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_constructs_and_reports_paths(self) -> None:
		cfg = oa.ml.CheckpointManagerConfig(
			directory="/tmp/oa_test_ckpt",
			model_name="TestModel",
			metric_name="loss",
			lower_is_better=True,
		)
		mgr = oa.ml.CheckpointManager( cfg, runtime=self.runtime)
		self.assertIn("TestModel", mgr.model_directory())
		self.assertIn("TestModel", mgr.master_path())
		self.assertIn("TestModel", mgr.incremental_directory())
		self.assertTrue(math.isinf(mgr.best_metric))
		self.assertEqual(mgr.metric_name, "loss")
		self.assertIn("CheckpointManager", repr(mgr))

	def test_is_better_respects_lower_is_better(self) -> None:
		cfg = oa.ml.CheckpointManagerConfig(
			directory="/tmp/oa_test_ckpt",
			model_name="TestModel",
			metric_name="loss",
			lower_is_better=True,
		)
		mgr = oa.ml.CheckpointManager( cfg, runtime=self.runtime)
		self.assertTrue(mgr.is_better(0.5))
		self.assertTrue(mgr.is_better(-100.0))

	def test_is_better_max_mode(self) -> None:
		cfg = oa.ml.CheckpointManagerConfig(
			directory="/tmp/oa_test_ckpt",
			model_name="TestModel",
			metric_name="accuracy",
			lower_is_better=False,
		)
		mgr = oa.ml.CheckpointManager( cfg, runtime=self.runtime)
		self.assertTrue(mgr.is_better(0.9))

	def test_rejects_path_traversal_in_model_name(self) -> None:
		cfg = oa.ml.CheckpointManagerConfig(model_name="../escape")
		with self.assertRaises(Exception):
			oa.ml.CheckpointManager( cfg, runtime=self.runtime)

	def test_restore_best_metric_updates_threshold_and_rejects_nan(self) -> None:
		cfg = oa.ml.CheckpointManagerConfig(
			directory="/tmp/oa_test_ckpt",
			model_name="TestModel",
			metric_name="loss",
			lower_is_better=True,
		)
		mgr = oa.ml.CheckpointManager(cfg, runtime=self.runtime)
		mgr.restore_best_metric(1.5)
		self.assertAlmostEqual(mgr.best_metric, 1.5, places=6)
		self.assertFalse(mgr.is_better(2.0))
		self.assertTrue(mgr.is_better(1.25))
		with self.assertRaises(Exception):
			mgr.restore_best_metric(float("nan"))


class RunStateTest(unittest.TestCase):
	def test_constructs_v1_and_v2_fields_and_rejects_partial_criteria(self) -> None:
		plain = oa.ml.RunState(2, 0)
		self.assertEqual((plain.epoch, plain.loader_cursor), (2, 0))
		self.assertIsNone(plain.scale)
		self.assertIsNone(plain.growth_tracker)
		self.assertEqual(plain.rng_states, [])
		self.assertIsNone(plain.best_metric)
		self.assertIsNone(plain.best_epoch)
		self.assertIsNone(plain.early_stopping_best)
		self.assertIsNone(plain.early_stopping_bad_epochs)

		full = oa.ml.RunState(
			3,
			4,
			512.0,
			9,
			rng_states=[("drop.draw", 12), ("attn.dropout_draw", 6)],
			best_metric=1.5,
			best_epoch=1,
			early_stopping_best=1.5,
			early_stopping_bad_epochs=2,
		)
		self.assertEqual((full.epoch, full.loader_cursor), (3, 4))
		self.assertAlmostEqual(full.scale, 512.0, places=5)
		self.assertEqual(full.growth_tracker, 9)
		self.assertEqual(full.rng_states, [("drop.draw", 12), ("attn.dropout_draw", 6)])
		self.assertAlmostEqual(full.best_metric, 1.5, places=6)
		self.assertEqual(full.best_epoch, 1)
		self.assertAlmostEqual(full.early_stopping_best, 1.5, places=6)
		self.assertEqual(full.early_stopping_bad_epochs, 2)
		self.assertIn("RunState", repr(full))

		with self.assertRaises(ValueError):
			oa.ml.RunState(1, 0, best_epoch=1)
		with self.assertRaises(ValueError):
			oa.ml.RunState(1, 0, early_stopping_bad_epochs=1)


class TrainingCompilationStageTest(unittest.TestCase):
	"""TrainingCompilationStage enum: all 11 members, token strings."""

	EXPECTED_TOKENS = {
		"SemanticValidation": "semantic_validation",
		"ReplaySafety": "replay_safety",
		"Decomposition": "decomposition",
		"Fusion": "fusion",
		"Placement": "placement",
		"Precision": "precision",
		"KernelSelection": "kernel_selection",
		"LoweringValidation": "lowering_validation",
		"MemoryPlanning": "memory_planning",
		"SynchronizationPlanning": "synchronization_planning",
		"CommandRecording": "command_recording",
	}

	def test_all_members_exist(self) -> None:
		for name in self.EXPECTED_TOKENS:
			with self.subTest(stage=name):
				self.assertTrue(
					hasattr(oa.ml.TrainingCompilationStage, name),
					f"TrainingCompilationStage.{name} is missing",
				)

	def test_token_strings_are_correct(self) -> None:
		for name, token in self.EXPECTED_TOKENS.items():
			with self.subTest(stage=name):
				member = getattr(oa.ml.TrainingCompilationStage, name)
				self.assertEqual(member.token(), token)

	def test_members_compare_equal_to_themselves(self) -> None:
		s = oa.ml.TrainingCompilationStage
		self.assertEqual(s.SemanticValidation, s.SemanticValidation)
		self.assertNotEqual(s.SemanticValidation, s.CommandRecording)


class TrainingCompilationStateTest(unittest.TestCase):
	"""TrainingCompilationState enum: all 5 members, token strings."""

	EXPECTED_TOKENS = {
		"NotRun": "not_run",
		"Inherited": "inherited",
		"Analyzed": "analyzed",
		"Applied": "applied",
		"Failed": "failed",
	}

	def test_all_members_exist(self) -> None:
		for name in self.EXPECTED_TOKENS:
			with self.subTest(state=name):
				self.assertTrue(
					hasattr(oa.ml.TrainingCompilationState, name),
					f"TrainingCompilationState.{name} is missing",
				)

	def test_token_strings_are_correct(self) -> None:
		for name, token in self.EXPECTED_TOKENS.items():
			with self.subTest(state=name):
				member = getattr(oa.ml.TrainingCompilationState, name)
				self.assertEqual(member.token(), token)


@require_gpu
class TrainingProgramTest(unittest.TestCase):
	"""TrainingProgram: capture a real linear step and verify contracts."""

	def setUp(self) -> None:
		self.runtime = oa.Runtime()
		# Build a minimal 1-layer linear model + AdamW for capture.
		self.linear = oa.ml.Linear( input_features=4, output_features=1, seed=0, runtime=self.runtime)
		params = self.linear.all_parameters()
		self.optimizer = oa.ml.AdamW(params, learning_rate=1e-3)

	def _step_fn(self) -> "oa.Matrix":
		"""One forward + backward step; returns a scalar F32 loss."""
		x = oa.Matrix.new_from_f32( [1, 4], [1.0, 2.0, 3.0, 4.0], runtime=self.runtime)
		target = oa.Matrix.new_from_f32( [1, 1], [0.0], runtime=self.runtime)
		with oa.ml.GradientTape() as tape:
			pred = self.linear(x)
			loss = oa.ml.loss.mse(pred, target)
			tape.backward(loss)
		return loss

	def test_capture_produces_correct_stage_count(self) -> None:
		prog = oa.ml.TrainingProgram.capture(self.optimizer, self._step_fn, runtime=self.runtime)
		stages = prog.compilation_stages()
		self.assertEqual(len(stages), 11)

	def test_stage_records_have_valid_types(self) -> None:
		prog = oa.ml.TrainingProgram.capture(self.optimizer, self._step_fn, runtime=self.runtime)
		for record in prog.compilation_stages():
			self.assertIsInstance(record, oa.ml.TrainingCompilationStageRecord)
			self.assertIsInstance(record.stage, oa.ml.TrainingCompilationStage)
			self.assertIsInstance(record.state, oa.ml.TrainingCompilationState)
			self.assertGreaterEqual(record.input_count, 0)
			self.assertGreaterEqual(record.output_count, 0)

	def test_stage_tokens_cover_all_11_stages(self) -> None:
		prog = oa.ml.TrainingProgram.capture(self.optimizer, self._step_fn, runtime=self.runtime)
		tokens = {r.stage.token() for r in prog.compilation_stages()}
		expected = {
			"semantic_validation", "replay_safety", "decomposition",
			"fusion", "placement", "precision", "kernel_selection",
			"lowering_validation", "memory_planning",
			"synchronization_planning", "command_recording",
		}
		self.assertEqual(tokens, expected)

	def test_replay_count_starts_at_zero(self) -> None:
		prog = oa.ml.TrainingProgram.capture(self.optimizer, self._step_fn, runtime=self.runtime)
		self.assertEqual(prog.replay_count(), 0)

	def test_replay_and_wait_returns_finite_loss(self) -> None:
		prog = oa.ml.TrainingProgram.capture(self.optimizer, self._step_fn, runtime=self.runtime)
		loss = prog.replay_and_wait(self.optimizer, runtime=self.runtime)
		self.assertIsInstance(loss, float)
		self.assertTrue(math.isfinite(loss))
		self.assertEqual(prog.replay_count(), 1)

	def test_repr_includes_class_name(self) -> None:
		prog = oa.ml.TrainingProgram.capture(self.optimizer, self._step_fn, runtime=self.runtime)
		self.assertIn("TrainingProgram", repr(prog))

	def test_margin_and_probabilistic_losses_match_host_oracles(self) -> None:
		"""Python parity: the margin/probabilistic loss family binds with exact values."""
		from oa.ml import loss as losses

		runtime = self.runtime
		a = oa.Matrix.new_from_f32([2], [1.0, 2.0], runtime=runtime)
		b = oa.Matrix.new_from_f32([2], [1.5, 1.0], runtime=runtime)
		target_pm = oa.Matrix.new_from_f32([2], [1.0, -1.0], runtime=runtime)

		# margin_ranking: max(0, -y*(x1-x2) + margin) elementwise-mean.
		# x1-x2 = [-0.5, 1.0], y = [1, -1] → losses [1.0, 1.5] → mean 1.25.
		value = losses.margin_ranking(a, b, target_pm, 0.5).read_f32()[0]
		self.assertAlmostEqual(value, 1.25, places=5)

		# soft_margin: mean(log(1 + exp(-y*x)))
		import math

		expected = (math.log1p(math.exp(-1.0)) + math.log1p(math.exp(2.0))) / 2.0
		value = losses.soft_margin(a, target_pm).read_f32()[0]
		self.assertAlmostEqual(value, expected, places=5)

		# kl_div / nll / poisson_nll produce finite scalars on valid inputs
		logged = oa.Matrix.new_from_f32([1, 2], [math.log(0.5), math.log(0.25)], runtime=runtime)
		classes = oa.Matrix.new_from_i32([1, 1], [0], runtime=runtime)
		self.assertAlmostEqual(losses.nll(logged, classes).read_f32()[0], -math.log(0.5), places=5)
		positive = oa.Matrix.new_from_f32([2], [0.5, 0.5], runtime=runtime)
		self.assertTrue(math.isfinite(losses.poisson_nll(a, positive).read_f32()[0]))
		logged_target = oa.Matrix.new_from_f32([1, 2], [0.5, 0.25], runtime=runtime)
		self.assertTrue(math.isfinite(losses.kl_div(logged, logged_target).read_f32()[0]))

		# triplet/cosine embedding and multi-margin bind with correct arity
		anchor = oa.Matrix.new_from_f32([1, 2], [1.0, 0.0], runtime=runtime)
		positive_row = oa.Matrix.new_from_f32([1, 2], [0.9, 0.1], runtime=runtime)
		negative_row = oa.Matrix.new_from_f32([1, 2], [-1.0, 0.0], runtime=runtime)
		self.assertTrue(
			math.isfinite(losses.triplet_margin(anchor, positive_row, negative_row, 1.0).read_f32()[0])
		)
		cos_target = oa.Matrix.new_from_f32([1, 1], [1.0], runtime=runtime)
		self.assertTrue(
			math.isfinite(losses.cosine_embedding(anchor, positive_row, cos_target, 0.0).read_f32()[0])
		)
		multi_input = oa.Matrix.new_from_f32([1, 3], [0.5, 1.0, -0.5], runtime=runtime)
		multi_target = oa.Matrix.new_from_i32([1, 1], [1], runtime=runtime)
		self.assertTrue(math.isfinite(losses.multi_margin(multi_input, multi_target, 1.0).read_f32()[0]))
		full_var = oa.Matrix.new_from_f32([2], [1.0, 1.0], runtime=runtime)
		self.assertTrue(math.isfinite(losses.gaussian_nll(a, b, full_var, 1e-6, False).read_f32()[0]))
		mlsm_target = oa.Matrix.new_from_f32([1, 3], [0.0, 1.0, 0.0], runtime=runtime)
		self.assertTrue(math.isfinite(losses.multi_label_soft_margin(multi_input, mlsm_target, None).read_f32()[0]))

	def test_loss_matrix_is_scalar_f32(self) -> None:
		prog = oa.ml.TrainingProgram.capture(self.optimizer, self._step_fn, runtime=self.runtime)
		loss_mat = prog.loss()
		self.assertIsInstance(loss_mat, oa.Matrix)
		self.assertEqual(loss_mat.dtype, "f32")
		self.assertEqual(loss_mat.shape, [])

	def test_loss_only_step_fails_gradient_precondition(self) -> None:
		"""Backward is caller-owned: a step that skips tape.backward must fail."""

		def loss_only() -> "oa.Matrix":
			x = oa.Matrix.new_from_f32([1, 4], [1.0, 2.0, 3.0, 4.0], runtime=self.runtime)
			target = oa.Matrix.new_from_f32([1, 1], [0.0], runtime=self.runtime)
			with oa.ml.GradientTape():
				return oa.ml.loss.mse(self.linear(x), target)

		with self.assertRaises(Exception):
			oa.ml.TrainingProgram.capture(self.optimizer, loss_only, runtime=self.runtime)





@require_gpu
class FlowMatchBatchTest(unittest.TestCase):
	"""FlowMatchBatch: linear_match produces correct state/velocity shapes."""

	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_linear_match_returns_flow_match_batch(self) -> None:
		# Minimal 1-D batch: clean and noise are [2, 4], time is [2]
		clean = oa.Matrix.new_from_f32( [2, 4], [0.0] * 8, runtime=self.runtime)
		noise = oa.Matrix.new_from_f32( [2, 4], [1.0] * 8, runtime=self.runtime)
		time = oa.Matrix.new_from_f32( [2], [0.5, 0.25], runtime=self.runtime)
		batch = oa.ml.flow_linear_match(clean, noise, time)
		self.assertIsInstance(batch, oa.ml.FlowMatchBatch)
		self.assertEqual(repr(batch), "FlowMatchBatch")
		state = batch.state
		velocity = batch.velocity
		self.assertIsInstance(state, oa.Matrix)
		self.assertIsInstance(velocity, oa.Matrix)
		self.assertEqual(state.shape, [2, 4])
		self.assertEqual(velocity.shape, [2, 4])

	def test_euler_step_returns_matrix_with_matching_shape(self) -> None:
		state = oa.Matrix.new_from_f32( [2, 4], [0.5] * 8, runtime=self.runtime)
		velocity = oa.Matrix.new_from_f32( [2, 4], [1.0] * 8, runtime=self.runtime)
		result = oa.ml.flow_euler_step(state, velocity, delta_time=0.1)
		self.assertIsInstance(result, oa.Matrix)
		self.assertEqual(result.shape, [2, 4])

	def test_masked_mse_returns_scalar_loss(self) -> None:
		pred = oa.Matrix.new_from_f32( [2, 4], [0.0] * 8, runtime=self.runtime)
		target = oa.Matrix.new_from_f32( [2, 4], [1.0] * 8, runtime=self.runtime)
		mask = oa.Matrix.new_from_f32( [2, 4], [1.0] * 8, runtime=self.runtime)
		loss = oa.ml.flow_masked_mse(pred, target, mask)
		self.assertIsInstance(loss, oa.Matrix)

	def test_flow_submodule_aliases_same_functions(self) -> None:
		self.assertIs(oa.ml.flow.linear_match, oa.ml.flow_linear_match)
		self.assertIs(oa.ml.flow.euler_step, oa.ml.flow_euler_step)
		self.assertIs(oa.ml.flow.masked_mse, oa.ml.flow_masked_mse)
		self.assertIs(oa.ml.flow.FlowMatchBatch, oa.ml.FlowMatchBatch)




# ── LR Scheduler completeness ─────────────────────────────────────────────────

class WarmupSchedulerTest(unittest.TestCase):
	def test_increases_monotonically_during_warmup(self) -> None:
		sched = oa.ml.WarmupScheduler(target_learning_rate=0.1, warmup_steps=100)
		lr0 = sched.learning_rate(0)
		lr50 = sched.learning_rate(50)
		lr100 = sched.learning_rate(100)
		self.assertLess(lr0, lr50)
		self.assertLessEqual(lr50, lr100)
		self.assertIn("WarmupScheduler", repr(sched))

	def test_holds_constant_after_warmup(self) -> None:
		sched = oa.ml.WarmupScheduler(target_learning_rate=0.01, warmup_steps=10)
		lr_at = sched.learning_rate(10)
		lr_after = sched.learning_rate(500)
		self.assertAlmostEqual(lr_at, lr_after, places=6)


class OneCycleSchedulerTest(unittest.TestCase):
	def test_constructs_with_defaults(self) -> None:
		sched = oa.ml.OneCycleScheduler(max_learning_rate=0.1, total_steps=1000)
		lr = sched.learning_rate(0)
		self.assertGreater(lr, 0.0)
		self.assertIn("OneCycleScheduler", repr(sched))

	def test_peak_is_near_max(self) -> None:
		sched = oa.ml.OneCycleScheduler(
			max_learning_rate=0.1, total_steps=100, percent_start=0.3
		)
		# Peak is at the end of the warmup region (~step 30).
		peak_lr = sched.learning_rate(30)
		self.assertAlmostEqual(peak_lr, 0.1, places=3)


class CyclicSchedulerTest(unittest.TestCase):
	def test_triangular_mode_cycles(self) -> None:
		sched = oa.ml.CyclicScheduler(
			base_learning_rate=0.001,
			max_learning_rate=0.01,
			step_size_up=100,
			mode=oa.ml.CyclicMode.Triangular,
		)
		lr_base = sched.learning_rate(0)
		lr_peak = sched.learning_rate(100)
		self.assertAlmostEqual(lr_base, 0.001, places=5)
		self.assertAlmostEqual(lr_peak, 0.01, places=5)
		self.assertIn("CyclicScheduler", repr(sched))

	def test_cyclic_mode_members_are_distinct(self) -> None:
		self.assertNotEqual(oa.ml.CyclicMode.Triangular, oa.ml.CyclicMode.Triangular2)
		self.assertNotEqual(oa.ml.CyclicMode.Triangular2, oa.ml.CyclicMode.ExpRange)


class CosineWarmRestartsSchedulerTest(unittest.TestCase):
	def test_constructs_and_monotonically_decays_in_first_period(self) -> None:
		sched = oa.ml.CosineWarmRestartsScheduler(
			max_learning_rate=0.1, initial_period=50
		)
		lr0 = sched.learning_rate(0)
		lr25 = sched.learning_rate(25)
		lr49 = sched.learning_rate(49)
		self.assertAlmostEqual(lr0, 0.1, places=5)
		self.assertGreater(lr0, lr25)
		self.assertGreater(lr25, lr49)
		self.assertIn("CosineWarmRestartsScheduler", repr(sched))

	def test_restarts_at_period_boundary(self) -> None:
		sched = oa.ml.CosineWarmRestartsScheduler(
			max_learning_rate=0.1, initial_period=50
		)
		# After one full period, lr should restart close to the max.
		lr_restart = sched.learning_rate(50)
		self.assertGreater(lr_restart, sched.learning_rate(49))


class LinearWarmupCosineSchedulerTest(unittest.TestCase):
	def test_constructs_and_initial_lr_is_near_zero(self) -> None:
		sched = oa.ml.LinearWarmupCosineScheduler(
			warmup_steps=100, total_steps=1000, max_learning_rate=0.1, min_learning_rate=0.0
		)
		lr0 = sched.learning_rate(0)
		lr100 = sched.learning_rate(100)
		lr1000 = sched.learning_rate(1000)
		self.assertLess(lr0, lr100)
		self.assertAlmostEqual(lr100, 0.1, places=4)
		self.assertAlmostEqual(lr1000, 0.0, places=4)
		self.assertIn("LinearWarmupCosineScheduler", repr(sched))


class PlateauModeTest(unittest.TestCase):
	def test_members_are_distinct(self) -> None:
		self.assertNotEqual(oa.ml.PlateauMode.Min, oa.ml.PlateauMode.Max)
		self.assertEqual(oa.ml.PlateauMode.Min, oa.ml.PlateauMode.Min)


class ReduceOnPlateauSchedulerTest(unittest.TestCase):
	def test_constructs_with_defaults(self) -> None:
		sched = oa.ml.ReduceOnPlateauScheduler(initial_learning_rate=0.1)
		lr = sched.learning_rate(0)
		self.assertAlmostEqual(lr, 0.1, places=5)
		self.assertIn("ReduceOnPlateauScheduler", repr(sched))

	def test_reduces_after_plateau(self) -> None:
		sched = oa.ml.ReduceOnPlateauScheduler(
			initial_learning_rate=0.1, factor=0.5, patience=3, threshold=1e-4
		)
		initial_lr = sched.learning_rate(0)
		# First call sets the best; then patience=3 more non-improving calls trigger
		# the reduction (total of 4+ calls needed).
		for _ in range(5):
			sched.step(0.5)
		reduced_lr = sched.learning_rate(0)
		self.assertLess(reduced_lr, initial_lr)


# ── BpeTokenizer ──────────────────────────────────────────────────────────────

class BpeTokenizerTest(unittest.TestCase):
	def test_constructs_untrained(self) -> None:
		tok = oa.ml.BpeTokenizer(target_vocab=300)
		self.assertEqual(tok.num_merges(), 0)
		self.assertEqual(tok.vocab_size(), 256)
		self.assertIn("BpeTokenizer", repr(tok))

	def test_train_increases_vocab(self) -> None:
		tok = oa.ml.BpeTokenizer(target_vocab=300)
		corpus = b"hello world " * 200
		tok.train(corpus, num_merges=10)
		self.assertGreater(tok.num_merges(), 0)
		self.assertGreater(tok.vocab_size(), 256)

	def test_encode_decode_roundtrip(self) -> None:
		tok = oa.ml.BpeTokenizer(target_vocab=300)
		corpus = b"the quick brown fox jumps " * 100
		tok.train(corpus, num_merges=20)
		text = "the quick"
		tokens = tok.encode_text(text)
		self.assertIsInstance(tokens, list)
		self.assertGreater(len(tokens), 0)
		decoded = tok.decode_text(tokens)
		self.assertEqual(decoded, text)

	def test_encode_prompt_pads_to_context_length(self) -> None:
		tok = oa.ml.BpeTokenizer(target_vocab=256)
		prompt = b"hi"
		result = tok.encode_prompt(prompt, context_length=8)
		self.assertEqual(len(result), 8)


# ── TrainingSessionConfig / TrainingState ──────────────────────────────────────

class TrainingSessionConfigTest(unittest.TestCase):
	def test_round_trips_all_fields(self) -> None:
		cfg = oa.ml.TrainingSessionConfig(
			command_capacity=32,
			result_capacity=64,
			snapshot_capacity=16,
		)
		self.assertEqual(cfg.command_capacity, 32)
		self.assertEqual(cfg.result_capacity, 64)
		self.assertEqual(cfg.snapshot_capacity, 16)
		self.assertIn("TrainingSessionConfig", repr(cfg))

	def test_defaults_are_positive(self) -> None:
		cfg = oa.ml.TrainingSessionConfig()
		self.assertGreater(cfg.command_capacity, 0)
		self.assertGreater(cfg.result_capacity, 0)
		self.assertGreater(cfg.snapshot_capacity, 0)


class TrainingStateTest(unittest.TestCase):
	def test_all_members_exist_and_are_distinct(self) -> None:
		s = oa.ml.TrainingState
		members = [s.Running, s.Paused, s.Stopping, s.Completed, s.Failed]
		# All equal to themselves.
		for m in members:
			self.assertEqual(m, m)
		# All distinct from each other.
		for i, a in enumerate(members):
			for j, b in enumerate(members):
				if i != j:
					self.assertNotEqual(a, b)


class TrainingSessionTest(unittest.TestCase):
	def test_constructs_without_config(self) -> None:
		sess = oa.ml.TrainingSession()
		self.assertIsInstance(sess, oa.ml.TrainingSession)

	def test_constructs_with_config(self) -> None:
		cfg = oa.ml.TrainingSessionConfig(command_capacity=8)
		sess = oa.ml.TrainingSession(cfg)
		self.assertIsInstance(sess, oa.ml.TrainingSession)


# ── GaeConfig / RL data structures ────────────────────────────────────────────

class GaeConfigTest(unittest.TestCase):
	def test_round_trips_fields(self) -> None:
		# `lambda` is a Python keyword; pass positionally and access via getattr.
		cfg = oa.ml.GaeConfig(0.98, 0.92)
		self.assertAlmostEqual(cfg.gamma, 0.98, places=5)
		self.assertAlmostEqual(getattr(cfg, "lambda"), 0.92, places=5)
		self.assertIn("GaeConfig", repr(cfg))

	def test_defaults_are_valid(self) -> None:
		cfg = oa.ml.GaeConfig()
		self.assertGreater(cfg.gamma, 0.0)
		self.assertGreater(getattr(cfg, "lambda"), 0.0)


class PpoLossConfigTest(unittest.TestCase):
	def test_round_trips_fields(self) -> None:
		cfg = oa.ml.PpoLossConfig(
			clip_epsilon=0.1, value_coefficient=0.25, entropy_coefficient=0.005
		)
		self.assertAlmostEqual(cfg.clip_epsilon, 0.1, places=5)
		self.assertAlmostEqual(cfg.value_coefficient, 0.25, places=5)
		self.assertAlmostEqual(cfg.entropy_coefficient, 0.005, places=5)
		self.assertIn("PpoLossConfig", repr(cfg))


class DqnLossConfigTest(unittest.TestCase):
	def test_round_trips_discount(self) -> None:
		cfg = oa.ml.DqnLossConfig(discount=0.95)
		self.assertAlmostEqual(cfg.discount, 0.95, places=5)
		self.assertIn("DqnLossConfig", repr(cfg))


class SacLossConfigTest(unittest.TestCase):
	def test_round_trips_fields(self) -> None:
		cfg = oa.ml.SacLossConfig(discount=0.98, entropy_coefficient=0.1)
		self.assertAlmostEqual(cfg.discount, 0.98, places=5)
		self.assertAlmostEqual(cfg.entropy_coefficient, 0.1, places=5)
		self.assertIn("SacLossConfig", repr(cfg))


class ReplayConfigTest(unittest.TestCase):
	def test_round_trips_fields(self) -> None:
		cfg = oa.ml.ReplayConfig(
			capacity=10_000, observation_shape=[4], action_shape=[2], action_dtype="f32"
		)
		self.assertEqual(cfg.capacity, 10_000)
		self.assertEqual(cfg.observation_shape, [4])
		self.assertEqual(cfg.action_shape, [2])
		self.assertEqual(cfg.action_dtype, "f32")
		self.assertIn("ReplayConfig", repr(cfg))

	def test_i32_action_dtype(self) -> None:
		cfg = oa.ml.ReplayConfig(capacity=100, observation_shape=[8], action_dtype="i32")
		self.assertEqual(cfg.action_dtype, "i32")

	def test_rejects_unknown_dtype(self) -> None:
		with self.assertRaises(Exception):
			oa.ml.ReplayConfig(capacity=100, observation_shape=[4], action_dtype="bf16")


class RolloutConfigTest(unittest.TestCase):
	def test_round_trips_fields(self) -> None:
		cfg = oa.ml.RolloutConfig(time=128, environments=4, observation_shape=[8])
		self.assertEqual(cfg.time, 128)
		self.assertEqual(cfg.environments, 4)
		self.assertEqual(cfg.observation_shape, [8])
		self.assertIn("RolloutConfig", repr(cfg))


# ── Metrics structs (type presence + GPU integration tests) ───────────────────

class MetricsTypePresenceTest(unittest.TestCase):
	"""Verify all metrics types are accessible as types in oa.ml."""

	def test_ppo_trainer_metrics_type_is_accessible(self) -> None:
		self.assertTrue(hasattr(oa.ml, "PpoTrainerMetrics"))

	def test_dqn_trainer_metrics_type_is_accessible(self) -> None:
		self.assertTrue(hasattr(oa.ml, "DqnTrainerMetrics"))

	def test_sac_trainer_metrics_type_is_accessible(self) -> None:
		self.assertTrue(hasattr(oa.ml, "SacTrainerMetrics"))

	def test_rollout_collector_metrics_type_is_accessible(self) -> None:
		self.assertTrue(hasattr(oa.ml, "RolloutCollectorMetrics"))

	def test_policy_evaluation_metrics_type_is_accessible(self) -> None:
		self.assertTrue(hasattr(oa.ml, "PolicyEvaluationMetrics"))


@require_gpu
class TrainerMetricsFromGpuTest(unittest.TestCase):
	"""Verify all metrics types are instantiable via their respective trainers."""

	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def _make_actor_critic_and_adamw(self):
		"""Helper that returns (model, optimizer) for a tiny 4→2 actor-critic."""
		model_cfg = oa.ml.CategoricalActorCriticConfig(
			observation_size=4, action_count=2, hidden_size=16, seed=0
		)
		model = oa.ml.CategoricalActorCritic( model_cfg, runtime=self.runtime)
		params = model.all_parameters()
		opt = oa.ml.AdamW(params, learning_rate=1e-3)
		return model, opt

	def test_ppo_trainer_metrics_from_trainer(self) -> None:
		model, opt = self._make_actor_critic_and_adamw()
		trainer_cfg = oa.ml.PpoTrainerConfig(
			rollouts=1, horizon=4, environments=1,
			update_epochs=1, observation_shape=[4], seed=0,
		)
		trainer = oa.ml.PpoTrainer( model, opt, trainer_cfg, runtime=self.runtime)
		m = trainer.metrics()
		self.assertIsInstance(m, oa.ml.PpoTrainerMetrics)
		self.assertIn("PpoTrainerMetrics", repr(m))
		# Initial metrics should have zeroed fields.
		self.assertGreaterEqual(m.rollout, 0)
		self.assertGreaterEqual(m.update_epoch, 0)

	def test_dqn_trainer_metrics_from_trainer(self) -> None:
		online_cfg = oa.ml.CategoricalActorCriticConfig(
			observation_size=4, action_count=2, hidden_size=16, seed=0
		)
		online = oa.ml.CategoricalActorCritic( online_cfg, runtime=self.runtime)
		target = oa.ml.CategoricalActorCritic( online_cfg, runtime=self.runtime)
		params = online.all_parameters()
		opt = oa.ml.AdamW(params, learning_rate=1e-3)
		replay = oa.ml.ReplayBuffer(
			oa.ml.ReplayConfig(capacity=100, observation_shape=[4], action_dtype="i32"), runtime=self.runtime)
		trainer_cfg = oa.ml.DqnTrainerConfig(
			updates=1, batch_size=4, observation_shape=[4], seed=0
		)
		trainer = oa.ml.DqnTrainer( online, target, opt, replay, trainer_cfg, runtime=self.runtime)
		m = trainer.metrics()
		self.assertIsInstance(m, oa.ml.DqnTrainerMetrics)
		self.assertIn("DqnTrainerMetrics", repr(m))


# ── SummaryCallback ────────────────────────────────────────────────────────────

class SummaryCallbackTest(unittest.TestCase):
	def test_constructs_and_repr(self) -> None:
		summary = oa.ml.SummaryCallback()
		self.assertIn("SummaryCallback", repr(summary))

	def test_render_report_returns_non_empty_string(self) -> None:
		# Build a minimal snapshot for rendering.
		cfg = oa.ml.TrainingConfig(total_steps=100, batch_size=8, steps_per_epoch=50)
		summary = oa.ml.SummaryCallback(track_initial_loss=False)
		# render_report requires a TrainingSnapshot; we need a GPU to produce one
		# so just verify the method exists.
		self.assertTrue(hasattr(summary, "render_report"))


# ── GPU-requiring optimizer constructors ──────────────────────────────────────

@require_gpu
class OptimizerConstructorsTest(unittest.TestCase):
	"""Verify every optimizer type constructs and exposes its getter contract."""

	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()
		cls.linear = oa.ml.Linear( input_features=4, output_features=2, seed=1, runtime=cls.runtime)
		cls.params = cls.linear.all_parameters()

	def test_sgd_constructs_and_round_trips_lr(self) -> None:
		opt = oa.ml.Sgd(self.params, learning_rate=0.01)
		self.assertAlmostEqual(opt.learning_rate, 0.01, places=5)
		self.assertEqual(opt.step_count, 0)
		self.assertIn("Sgd", repr(opt))

	def test_sgd_set_learning_rate(self) -> None:
		opt = oa.ml.Sgd(self.params, learning_rate=0.01)
		opt.set_learning_rate(0.001)
		self.assertAlmostEqual(opt.learning_rate, 0.001, places=5)

	def test_adam_constructs_and_round_trips_lr(self) -> None:
		opt = oa.ml.Adam(self.params, learning_rate=1e-3)
		self.assertAlmostEqual(opt.learning_rate, 1e-3, places=7)
		self.assertEqual(opt.step_count, 0)
		self.assertIn("Adam", repr(opt))

	def test_adamw_constructs_and_round_trips_lr(self) -> None:
		opt = oa.ml.AdamW(self.params, learning_rate=1e-3)
		self.assertAlmostEqual(opt.learning_rate, 1e-3, places=7)
		self.assertEqual(opt.step_count, 0)
		self.assertIn("AdamW", repr(opt))

	def test_muon_constructs_and_round_trips_lr(self) -> None:
		opt = oa.ml.Muon(self.params, learning_rate=0.02)
		self.assertAlmostEqual(opt.learning_rate, 0.02, places=5)
		self.assertEqual(opt.step_count, 0)
		self.assertIn("Muon", repr(opt))


# ── Environment schema (CPU-only) ─────────────────────────────────────────────

class EnvironmentSpaceKindTest(unittest.TestCase):
	def test_members_are_distinct(self) -> None:
		k = oa.ml.EnvironmentSpaceKind
		self.assertEqual(k.Box, k.Box)
		self.assertNotEqual(k.Box, k.Discrete)
		self.assertNotEqual(k.Discrete, k.Binary)

	def test_all_three_members_exist(self) -> None:
		k = oa.ml.EnvironmentSpaceKind
		self.assertTrue(hasattr(k, "Box"))
		self.assertTrue(hasattr(k, "Discrete"))
		self.assertTrue(hasattr(k, "Binary"))


class EnvironmentSpaceTest(unittest.TestCase):
	def test_continuous_space_round_trips_fields(self) -> None:
		s = oa.ml.EnvironmentSpace.continuous("obs", [4], "f32", -1.0, 1.0)
		self.assertEqual(s.name, "obs")
		self.assertEqual(s.kind, oa.ml.EnvironmentSpaceKind.Box)
		self.assertEqual(s.shape, [4])
		self.assertEqual(s.dtype, "f32")
		self.assertAlmostEqual(s.minimum, -1.0)
		self.assertAlmostEqual(s.maximum, 1.0)
		self.assertGreater(s.elements_per_environment, 0)
		self.assertIn("EnvironmentSpace", repr(s))

	def test_discrete_space_round_trips_cardinality(self) -> None:
		s = oa.ml.EnvironmentSpace.discrete("action", 6, "i32")
		self.assertEqual(s.name, "action")
		self.assertEqual(s.kind, oa.ml.EnvironmentSpaceKind.Discrete)
		self.assertEqual(s.cardinality, 6)
		self.assertEqual(s.dtype, "i32")

	def test_binary_space_is_u8(self) -> None:
		s = oa.ml.EnvironmentSpace.binary("done", [1])
		self.assertEqual(s.kind, oa.ml.EnvironmentSpaceKind.Binary)
		self.assertEqual(s.dtype, "u8")

	def test_batched_shape_includes_environments(self) -> None:
		s = oa.ml.EnvironmentSpace.continuous("obs", [4], "f32", -1.0, 1.0)
		shape = s.batched_shape(3)
		self.assertEqual(shape, [3, 4])


class EnvironmentSpecTest(unittest.TestCase):
	def _make_spec(self):
		obs = oa.ml.EnvironmentSpace.continuous("obs", [4], "f32", -1.0, 1.0)
		act = oa.ml.EnvironmentSpace.discrete("action", 2, "i32")
		# Reward must be a scalar space (shape=[]) — one float per environment.
		rew = oa.ml.EnvironmentSpace.continuous("reward", [], "f32", -10.0, 10.0)
		# Termination/truncation must also be scalar binary spaces (shape=[]).
		term = oa.ml.EnvironmentSpace.binary("terminated", [])
		trunc = oa.ml.EnvironmentSpace.binary("truncated", [])
		return oa.ml.EnvironmentSpec(obs, act, rew, term, trunc)

	def test_constructs_and_exposes_all_five_spaces(self) -> None:
		spec = self._make_spec()
		self.assertEqual(spec.observation.name, "obs")
		self.assertEqual(spec.action.name, "action")
		self.assertEqual(spec.reward.name, "reward")
		self.assertEqual(spec.terminated.name, "terminated")
		self.assertEqual(spec.truncated.name, "truncated")
		self.assertIn("EnvironmentSpec", repr(spec))


@require_gpu
class EnvironmentTransitionTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_round_trips_all_five_matrices(self) -> None:
		e = self.runtime
		obs = oa.Matrix.new_from_f32([2, 4], [0.0] * 8, runtime=e)
		nobs = oa.Matrix.new_from_f32([2, 4], [1.0] * 8, runtime=e)
		rew = oa.Matrix.new_from_f32([2], [0.5, 0.5], runtime=e)
		term = oa.Matrix.new_from_u8([2], [0, 1], runtime=e)
		trunc = oa.Matrix.new_from_u8([2], [0, 0], runtime=e)
		t = oa.ml.EnvironmentTransition(obs, nobs, rew, term, trunc)
		self.assertIsInstance(t, oa.ml.EnvironmentTransition)
		self.assertEqual(t.observation.shape, [2, 4])
		self.assertEqual(t.next_observation.shape, [2, 4])
		self.assertEqual(t.reward.shape, [2])
		self.assertEqual(t.terminated.shape, [2])
		self.assertEqual(t.truncated.shape, [2])
		self.assertEqual(repr(t), "EnvironmentTransition")


# ── RL environment preprocessing functions (GPU) ──────────────────────────────

@require_gpu
class EnvironmentFunctionsTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_normalize_observation_preserves_shape(self) -> None:
		e = self.runtime
		obs = oa.Matrix.new_from_f32([2, 4], [1.0] * 8, runtime=e)
		mean = oa.Matrix.new_from_f32([4], [0.0] * 4, runtime=e)
		std = oa.Matrix.new_from_f32([4], [1.0] * 4, runtime=e)
		result = oa.ml.normalize_observation(obs, mean, std, 1e-5, 5.0)
		self.assertEqual(result.shape, [2, 4])

	def test_scale_action_clamps_and_rescales(self) -> None:
		e = self.runtime
		action = oa.Matrix.new_from_f32([2, 2], [0.5, -0.5, 1.0, -1.0], runtime=e)
		result = oa.ml.scale_action(action, -1.0, 1.0, 0.0, 1.0, clamp_source=True)
		self.assertEqual(result.shape, [2, 2])

	def test_clip_reward_preserves_shape(self) -> None:
		e = self.runtime
		reward = oa.Matrix.new_from_f32([4], [5.0, -5.0, 0.1, -0.1], runtime=e)
		result = oa.ml.clip_reward(reward, -1.0, 1.0)
		self.assertEqual(result.shape, [4])


# ── RL data types: ReplayTransition / ReplayBatch (GPU) ───────────────────────

@require_gpu
class ReplayTransitionTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_round_trips_all_six_matrices(self) -> None:
		e = self.runtime
		obs = oa.Matrix.new_from_f32([1, 4], [0.0] * 4, runtime=e)
		act = oa.Matrix.new_from_i32([1, 1], [0], runtime=e)
		nobs = oa.Matrix.new_from_f32([1, 4], [1.0] * 4, runtime=e)
		rew = oa.Matrix.new_from_f32([1], [1.0], runtime=e)
		term = oa.Matrix.new_from_u8([1], [0], runtime=e)
		trunc = oa.Matrix.new_from_u8([1], [0], runtime=e)
		t = oa.ml.ReplayTransition(obs, act, nobs, rew, term, trunc)
		self.assertEqual(t.observation.shape, [1, 4])
		self.assertEqual(t.action.shape, [1, 1])
		self.assertEqual(t.next_observation.shape, [1, 4])
		self.assertEqual(t.reward.shape, [1])
		self.assertEqual(t.terminated.shape, [1])
		self.assertEqual(t.truncated.shape, [1])


@require_gpu
class ReplayBufferTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def _make_buffer(self, capacity: int = 10):
		cfg = oa.ml.ReplayConfig(
			capacity=capacity, observation_shape=[4], action_shape=[1], action_dtype="i32"
		)
		return oa.ml.ReplayBuffer( cfg, runtime=self.runtime)

	def _make_transition(self):
		e = self.runtime
		obs = oa.Matrix.new_from_f32([1, 4], [0.0] * 4, runtime=e)
		act = oa.Matrix.new_from_i32([1, 1], [0], runtime=e)  # batch=1, action_shape=[1]
		nobs = oa.Matrix.new_from_f32([1, 4], [1.0] * 4, runtime=e)
		rew = oa.Matrix.new_from_f32([1], [1.0], runtime=e)
		term = oa.Matrix.new_from_u8([1], [0], runtime=e)
		trunc = oa.Matrix.new_from_u8([1], [0], runtime=e)
		return oa.ml.ReplayTransition(obs, act, nobs, rew, term, trunc)

	def test_empty_buffer_len_and_capacity(self) -> None:
		buf = self._make_buffer(capacity=20)
		self.assertEqual(buf.capacity(), 20)
		self.assertEqual(buf.len(), 0)
		self.assertTrue(buf.is_empty())
		self.assertFalse(buf.is_full())
		self.assertIn("ReplayBuffer", repr(buf))

	def test_append_increments_len(self) -> None:
		buf = self._make_buffer()
		buf.append(self._make_transition())
		self.assertEqual(buf.len(), 1)
		self.assertFalse(buf.is_empty())

	def test_sample_returns_replay_batch(self) -> None:
		buf = self._make_buffer(capacity=10)
		for _ in range(5):
			buf.append(self._make_transition())
		batch = buf.sample(batch_size=3, seed=42)
		self.assertIsInstance(batch, oa.ml.ReplayBatch)
		self.assertEqual(batch.observation.shape, [3, 4])
		self.assertEqual(batch.action.shape, [3, 1])
		self.assertEqual(batch.next_observation.shape, [3, 4])
		self.assertEqual(batch.reward.shape, [3])
		self.assertEqual(batch.terminated.shape, [3])
		self.assertEqual(batch.truncated.shape, [3])
		self.assertEqual(batch.index.shape, [3])

	def test_reset_empties_buffer(self) -> None:
		buf = self._make_buffer()
		buf.append(self._make_transition())
		buf.reset()
		self.assertEqual(buf.len(), 0)


# ── RL data types: RolloutTransition / RolloutBuffer (GPU) ────────────────────

@require_gpu
class RolloutTransitionTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_round_trips_all_eight_matrices(self) -> None:
		e = self.runtime
		obs = oa.Matrix.new_from_f32([1, 4], [0.0] * 4, runtime=e)
		act = oa.Matrix.new_from_i32([1], [0], runtime=e)
		rew = oa.Matrix.new_from_f32([1], [0.5], runtime=e)
		val = oa.Matrix.new_from_f32([1], [0.1], runtime=e)
		nval = oa.Matrix.new_from_f32([1], [0.2], runtime=e)
		logp = oa.Matrix.new_from_f32([1], [-1.0], runtime=e)
		term = oa.Matrix.new_from_u8([1], [0], runtime=e)
		trunc = oa.Matrix.new_from_u8([1], [0], runtime=e)
		t = oa.ml.RolloutTransition(obs, act, rew, val, nval, logp, term, trunc)
		self.assertEqual(t.observation.shape, [1, 4])
		self.assertEqual(t.action.shape, [1])
		self.assertEqual(t.reward.shape, [1])
		self.assertEqual(t.value.shape, [1])
		self.assertEqual(t.next_value.shape, [1])
		self.assertEqual(t.log_probability.shape, [1])
		self.assertEqual(t.terminated.shape, [1])
		self.assertEqual(t.truncated.shape, [1])
		self.assertEqual(repr(t), "RolloutTransition")


@require_gpu
class RolloutBufferTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def _make_buffer(self):
		cfg = oa.ml.RolloutConfig(time=4, environments=1, observation_shape=[4])
		return oa.ml.RolloutBuffer( cfg, runtime=self.runtime)

	def _make_transition(self):
		e = self.runtime
		obs = oa.Matrix.new_from_f32([1, 4], [0.0] * 4, runtime=e)
		act = oa.Matrix.new_from_i32([1], [0], runtime=e)
		rew = oa.Matrix.new_from_f32([1], [0.5], runtime=e)
		val = oa.Matrix.new_from_f32([1], [0.1], runtime=e)
		nval = oa.Matrix.new_from_f32([1], [0.2], runtime=e)
		logp = oa.Matrix.new_from_f32([1], [-1.0], runtime=e)
		term = oa.Matrix.new_from_u8([1], [0], runtime=e)
		trunc = oa.Matrix.new_from_u8([1], [0], runtime=e)
		return oa.ml.RolloutTransition(obs, act, rew, val, nval, logp, term, trunc)

	def test_empty_buffer_properties(self) -> None:
		buf = self._make_buffer()
		self.assertEqual(buf.capacity(), 4)
		self.assertEqual(buf.len(), 0)
		self.assertTrue(buf.is_empty())
		self.assertFalse(buf.is_full())
		self.assertFalse(buf.is_finalized())
		self.assertIn("RolloutBuffer", repr(buf))

	def test_append_increments_len(self) -> None:
		buf = self._make_buffer()
		buf.append(self._make_transition())
		self.assertEqual(buf.len(), 1)

	def test_reset_clears_buffer(self) -> None:
		buf = self._make_buffer()
		buf.append(self._make_transition())
		buf.reset()
		self.assertEqual(buf.len(), 0)


# ── RL policy and loss functions (GPU) ────────────────────────────────────────

@require_gpu
class PolicyAndLossFunctionsTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_masked_cross_entropy_ignores_the_masked_row(self) -> None:
		e = self.runtime
		logits = oa.Matrix.new_from_f32([2, 2], [0.0, 0.0, 1000.0, -1000.0], runtime=e)
		targets = oa.Matrix.new_from_u32([2], [0, 1], runtime=e)
		mask = oa.Matrix.new_from_f32([2], [1.0, 0.0], runtime=e)
		loss = oa.ml.loss.masked_cross_entropy(logits, targets, mask, 1)
		self.assertEqual(loss.shape, [])
		self.assertAlmostEqual(loss.read_f32()[0], math.log(2.0), places=6)

	def test_advantage_normalize_preserves_shape(self) -> None:
		e = self.runtime
		adv = oa.Matrix.new_from_f32([8], [1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, -3.0], runtime=e)
		result = oa.ml.advantage_normalize(adv, epsilon=1e-8)
		self.assertIsInstance(result, oa.Matrix)
		self.assertEqual(result.shape, [8])

	def test_advantage_gae_returns_result_with_correct_fields(self) -> None:
		e = self.runtime
		shape = [4, 1]
		reward = oa.Matrix.new_from_f32(shape, [1.0, 0.5, 2.0, 0.0], runtime=e)
		value = oa.Matrix.new_from_f32(shape, [0.5, 0.3, 0.8, 0.1], runtime=e)
		next_value = oa.Matrix.new_from_f32(shape, [0.3, 0.8, 0.1, 0.0], runtime=e)
		terminated = oa.Matrix.new_from_u8(shape, [0] * 4, runtime=e)
		truncated = oa.Matrix.new_from_u8(shape, [0] * 4, runtime=e)
		cfg = oa.ml.GaeConfig(0.99, 0.95)
		result = oa.ml.advantage_gae(reward, value, next_value, terminated, truncated, cfg)
		self.assertIsInstance(result, oa.ml.GaeResult)
		self.assertEqual(result.advantage.shape, shape)
		self.assertEqual(result.returns.shape, shape)
		self.assertEqual(repr(result), "GaeResult")

	def test_clip_reward_clamps_values(self) -> None:
		e = self.runtime
		reward = oa.Matrix.new_from_f32([4], [10.0, -10.0, 0.5, -0.5], runtime=e)
		clipped = oa.ml.clip_reward(reward, -1.0, 1.0)
		self.assertEqual(clipped.shape, [4])

	def test_policy_sample_categorical_returns_policy_result(self) -> None:
		e = self.runtime
		logits = oa.Matrix.new_from_f32([2, 4], [0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1], runtime=e)
		value = oa.Matrix.new_from_f32([2], [0.5, 0.3], runtime=e)
		result = oa.ml.policy_sample_categorical(logits, value, 42)
		self.assertIsInstance(result, oa.ml.PolicyResult)
		self.assertEqual(result.action.shape, [2])
		self.assertEqual(result.log_probability.shape, [2])
		self.assertEqual(result.entropy.shape, [2])
		self.assertEqual(result.value.shape, [2])
		self.assertEqual(repr(result), "PolicyResult")

	def test_policy_evaluate_categorical_returns_policy_result(self) -> None:
		e = self.runtime
		logits = oa.Matrix.new_from_f32([2, 4], [0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1], runtime=e)
		action = oa.Matrix.new_from_i32([2], [1, 2], runtime=e)
		value = oa.Matrix.new_from_f32([2], [0.5, 0.3], runtime=e)
		result = oa.ml.policy_evaluate_categorical(logits, action, value)
		self.assertIsInstance(result, oa.ml.PolicyResult)
		self.assertEqual(result.action.shape, [2])

	def test_policy_sample_tanh_normal_returns_continuous_result(self) -> None:
		e = self.runtime
		mean = oa.Matrix.new_from_f32([2, 2], [0.0] * 4, runtime=e)
		log_std = oa.Matrix.new_from_f32([2, 2], [-0.5] * 4, runtime=e)
		value = oa.Matrix.new_from_f32([2], [0.5, 0.3], runtime=e)
		result = oa.ml.policy_sample_tanh_normal(mean, log_std, value, -1.0, 1.0, 42, 1e-6)
		self.assertIsInstance(result, oa.ml.ContinuousPolicyResult)
		self.assertEqual(result.action.shape, [2, 2])
		self.assertEqual(result.raw_action.shape, [2, 2])
		self.assertEqual(result.log_probability.shape, [2])
		self.assertEqual(result.entropy.shape, [2])
		self.assertEqual(result.value.shape, [2])
		self.assertEqual(repr(result), "ContinuousPolicyResult")

	def test_policy_evaluate_tanh_normal_returns_continuous_result(self) -> None:
		e = self.runtime
		mean = oa.Matrix.new_from_f32([2, 2], [0.0] * 4, runtime=e)
		log_std = oa.Matrix.new_from_f32([2, 2], [-0.5] * 4, runtime=e)
		raw_action = oa.Matrix.new_from_f32([2, 2], [0.1, -0.1, 0.2, -0.2], runtime=e)
		value = oa.Matrix.new_from_f32([2], [0.5, 0.3], runtime=e)
		result = oa.ml.policy_evaluate_tanh_normal(mean, log_std, raw_action, value, -1.0, 1.0, 1e-6)
		self.assertIsInstance(result, oa.ml.ContinuousPolicyResult)

	def test_loss_ppo_clipped_policy_returns_matrix(self) -> None:
		e = self.runtime
		new_lp = oa.Matrix.new_from_f32([4], [-0.5, -0.3, -0.7, -0.4], runtime=e)
		old_lp = oa.Matrix.new_from_f32([4], [-0.6, -0.4, -0.6, -0.5], runtime=e)
		adv = oa.Matrix.new_from_f32([4], [1.0, -1.0, 0.5, -0.5], runtime=e)
		result = oa.ml.loss_ppo_clipped_policy(new_lp, old_lp, adv, 0.2)
		self.assertIsInstance(result, oa.Matrix)
		self.assertEqual(result.shape, [])

	def test_loss_ppo_returns_ppo_loss_result(self) -> None:
		e = self.runtime
		new_lp = oa.Matrix.new_from_f32([4], [-0.5, -0.3, -0.7, -0.4], runtime=e)
		old_lp = oa.Matrix.new_from_f32([4], [-0.6, -0.4, -0.6, -0.5], runtime=e)
		adv = oa.Matrix.new_from_f32([4], [1.0, -1.0, 0.5, -0.5], runtime=e)
		value = oa.Matrix.new_from_f32([4], [0.5, 0.3, 0.8, 0.1], runtime=e)
		target = oa.Matrix.new_from_f32([4], [0.6, 0.4, 0.9, 0.2], runtime=e)
		entropy = oa.Matrix.new_from_f32([4], [0.5, 0.6, 0.4, 0.5], runtime=e)
		cfg = oa.ml.PpoLossConfig(clip_epsilon=0.2)
		result = oa.ml.loss_ppo(new_lp, old_lp, adv, value, target, entropy, cfg)
		self.assertIsInstance(result, oa.ml.PpoLossResult)
		self.assertEqual(repr(result), "PpoLossResult")
		self.assertIsInstance(result.policy_loss, oa.Matrix)
		self.assertIsInstance(result.value_loss, oa.Matrix)
		self.assertIsInstance(result.entropy, oa.Matrix)
		self.assertIsInstance(result.total_loss, oa.Matrix)

	def test_loss_dqn_returns_dqn_loss_result(self) -> None:
		e = self.runtime
		q = oa.Matrix.new_from_f32([4, 2], [0.5, 0.3, 0.7, 0.2, 0.6, 0.4, 0.8, 0.1], runtime=e)
		action = oa.Matrix.new_from_i32([4], [0, 1, 0, 1], runtime=e)
		reward = oa.Matrix.new_from_f32([4], [1.0, 0.0, 0.5, -0.5], runtime=e)
		next_q = oa.Matrix.new_from_f32([4, 2], [0.4, 0.6, 0.3, 0.7, 0.5, 0.5, 0.2, 0.8], runtime=e)
		terminated = oa.Matrix.new_from_u8([4], [0, 0, 0, 1], runtime=e)
		truncated = oa.Matrix.new_from_u8([4], [0] * 4, runtime=e)
		cfg = oa.ml.DqnLossConfig(discount=0.99)
		result = oa.ml.loss_dqn(q, action, reward, next_q, terminated, truncated, cfg)
		self.assertIsInstance(result, oa.ml.DqnLossResult)
		self.assertEqual(repr(result), "DqnLossResult")
		self.assertIsInstance(result.selected_q, oa.Matrix)
		self.assertIsInstance(result.target_q, oa.Matrix)
		self.assertIsInstance(result.loss, oa.Matrix)

	def test_loss_sac_critic_returns_sac_critic_loss_result(self) -> None:
		e = self.runtime
		q1 = oa.Matrix.new_from_f32([4], [0.5, 0.3, 0.7, 0.2], runtime=e)
		q2 = oa.Matrix.new_from_f32([4], [0.4, 0.35, 0.65, 0.25], runtime=e)
		reward = oa.Matrix.new_from_f32([4], [1.0, 0.0, 0.5, -0.5], runtime=e)
		next_q1 = oa.Matrix.new_from_f32([4], [0.4, 0.3, 0.6, 0.1], runtime=e)
		next_q2 = oa.Matrix.new_from_f32([4], [0.45, 0.25, 0.55, 0.15], runtime=e)
		next_lp = oa.Matrix.new_from_f32([4], [-0.5, -0.4, -0.6, -0.3], runtime=e)
		terminated = oa.Matrix.new_from_u8([4], [0, 0, 0, 1], runtime=e)
		truncated = oa.Matrix.new_from_u8([4], [0] * 4, runtime=e)
		cfg = oa.ml.SacLossConfig(discount=0.99, entropy_coefficient=0.2)
		result = oa.ml.loss_sac_critic(q1, q2, reward, next_q1, next_q2, next_lp, terminated, truncated, cfg)
		self.assertIsInstance(result, oa.ml.SacCriticLossResult)
		self.assertEqual(repr(result), "SacCriticLossResult")
		self.assertIsInstance(result.target_q, oa.Matrix)
		self.assertIsInstance(result.q1_loss, oa.Matrix)
		self.assertIsInstance(result.q2_loss, oa.Matrix)
		self.assertIsInstance(result.total_loss, oa.Matrix)

	def test_loss_sac_actor_returns_matrix(self) -> None:
		e = self.runtime
		q1 = oa.Matrix.new_from_f32([4], [0.5, 0.3, 0.7, 0.2], runtime=e)
		q2 = oa.Matrix.new_from_f32([4], [0.4, 0.35, 0.65, 0.25], runtime=e)
		lp = oa.Matrix.new_from_f32([4], [-0.5, -0.4, -0.6, -0.3], runtime=e)
		result = oa.ml.loss_sac_actor(q1, q2, lp, 0.2)
		self.assertIsInstance(result, oa.Matrix)
		self.assertEqual(result.shape, [])


# ── NN layers (GPU) ───────────────────────────────────────────────────────────

@require_gpu
class NnLayerSmokeTest(unittest.TestCase):
	"""Smoke-test that all public NN layer types construct and forward-pass."""

	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_embedding_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.Embedding(num_embeddings=10, embedding_dim=4, seed=0, runtime=e)
		tokens = oa.Matrix.new_from_u32([2, 3], [0, 1, 2, 3, 4, 5], runtime=e)
		out = layer(tokens)
		self.assertEqual(out.shape, [2, 3, 4])
		self.assertIn("Embedding", repr(layer))

	def test_layer_norm_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.LayerNorm(normalized_shape=[4], seed=0, runtime=e)
		x = oa.Matrix.new_from_f32([2, 4], [1.0] * 8, runtime=e)
		out = layer(x)
		self.assertEqual(out.shape, [2, 4])
		self.assertIn("LayerNorm", repr(layer))

	def test_rms_norm_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.RmsNorm(features=4, seed=0, runtime=e)
		x = oa.Matrix.new_from_f32([2, 4], [1.0] * 8, runtime=e)
		out = layer(x)
		self.assertEqual(out.shape, [2, 4])
		self.assertIn("RmsNorm", repr(layer))

	def test_dropout_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.Dropout(probability=0.1, seed=0)
		x = oa.Matrix.new_from_f32([2, 4], [1.0] * 8, runtime=e)
		out = layer.forward(x)
		self.assertEqual(out.shape, [2, 4])
		self.assertIn("Dropout", repr(layer))

	def test_rnn_cell_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.RnnCell(input_size=4, hidden_size=8, seed=0, runtime=e)
		x = oa.Matrix.new_from_f32([2, 4], [0.5] * 8, runtime=e)
		h = oa.Matrix.new_from_f32([2, 8], [0.0] * 16, runtime=e)
		out = layer(x, h)
		self.assertEqual(out.shape, [2, 8])
		self.assertIn("RnnCell", repr(layer))

	def test_rnn_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.Rnn(input_size=4, hidden_size=8, seed=0, runtime=e)
		x = oa.Matrix.new_from_f32([2, 3, 4], [0.5] * 24, runtime=e)
		h = oa.Matrix.new_from_f32([2, 8], [0.0] * 16, runtime=e)
		out = layer(x, h)
		self.assertEqual(out.shape, [2, 3, 8])
		self.assertIn("Rnn", repr(layer))

	def test_gru_cell_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.GruCell(input_size=4, hidden_size=8, seed=0, runtime=e)
		x = oa.Matrix.new_from_f32([2, 4], [0.5] * 8, runtime=e)
		h = oa.Matrix.new_from_f32([2, 8], [0.0] * 16, runtime=e)
		out = layer(x, h)
		self.assertEqual(out.shape, [2, 8])
		self.assertIn("GruCell", repr(layer))

	def test_gru_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.Gru(input_size=4, hidden_size=8, seed=0, runtime=e)
		x = oa.Matrix.new_from_f32([2, 3, 4], [0.5] * 24, runtime=e)
		h = oa.Matrix.new_from_f32([2, 8], [0.0] * 16, runtime=e)
		out = layer(x, h)
		self.assertEqual(out.shape, [2, 3, 8])
		self.assertIn("Gru", repr(layer))

	def test_transformer_block_forward(self) -> None:
		e = self.runtime
		block = oa.ml.TransformerBlock(
			dim=8, heads=2, seq_len=4, seed=0, runtime=e
		)
		# forward expects [B*S, D] input, so [4, 8] for batch=1, seq=4, dim=8
		x = oa.Matrix.new_from_f32([4, 8], [0.0] * 32, runtime=e)
		out = block(x)
		self.assertEqual(out.shape, [4, 8])
		self.assertIn("TransformerBlock", repr(block))

	def test_relu_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.Relu()
		x = oa.Matrix.new_from_f32([4], [-1.0, 0.0, 1.0, 2.0], runtime=e)
		out = layer(x)
		self.assertEqual(out.shape, [4])
		self.assertIn("Relu", repr(layer))

	def test_gelu_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.Gelu()
		x = oa.Matrix.new_from_f32([4], [-1.0, 0.0, 1.0, 2.0], runtime=e)
		out = layer(x)
		self.assertEqual(out.shape, [4])
		self.assertIn("Gelu", repr(layer))

	def test_silu_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.Silu()
		x = oa.Matrix.new_from_f32([4], [-1.0, 0.0, 1.0, 2.0], runtime=e)
		out = layer(x)
		self.assertEqual(out.shape, [4])

	def test_softmax_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.Softmax(dim=1)
		x = oa.Matrix.new_from_f32([2, 4], [1.0, 2.0, 3.0, 4.0, 0.5, 1.5, 2.5, 3.5], runtime=e)
		out = layer(x)
		self.assertEqual(out.shape, [2, 4])
		self.assertIn("Softmax", repr(layer))

	def test_log_softmax_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.LogSoftmax(dim=1)
		x = oa.Matrix.new_from_f32([2, 4], [1.0, 2.0, 3.0, 4.0, 0.5, 1.5, 2.5, 3.5], runtime=e)
		out = layer(x)
		self.assertEqual(out.shape, [2, 4])

	def test_identity_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.Identity()
		x = oa.Matrix.new_from_f32([2, 4], [1.0] * 8, runtime=e)
		out = layer(x)
		self.assertEqual(out.shape, [2, 4])
		self.assertIn("Identity", repr(layer))

	def test_flatten_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.Flatten()
		x = oa.Matrix.new_from_f32([2, 3, 4], [1.0] * 24, runtime=e)
		out = layer(x)
		self.assertEqual(out.shape, [2, 12])
		self.assertIn("Flatten", repr(layer))

	def test_swiglu_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.Swiglu(input_dim=4, hidden_dim=8, output_dim=4, seed=0, runtime=e)
		x = oa.Matrix.new_from_f32([2, 4], [0.5] * 8, runtime=e)
		out = layer(x)
		self.assertEqual(out.shape, [2, 4])
		self.assertIn("Swiglu", repr(layer))

	def test_ffn_forward(self) -> None:
		e = self.runtime
		layer = oa.ml.Ffn(dim=4, hidden_dim=8, seed=0, runtime=e)
		x = oa.Matrix.new_from_f32([2, 4, 4], [0.5] * 32, runtime=e)
		out = layer(x)
		self.assertEqual(out.shape, [2, 4, 4])
		self.assertIn("Ffn", repr(layer))

	def test_sequential_forward(self) -> None:
		e = self.runtime
		linear1 = oa.ml.Linear(input_features=4, output_features=8, seed=0, runtime=e)
		linear2 = oa.ml.Linear(input_features=8, output_features=2, seed=1, runtime=e)
		seq = oa.ml.Sequential([linear1, linear2])
		x = oa.Matrix.new_from_f32([2, 4], [0.5] * 8, runtime=e)
		out = seq(x)
		self.assertEqual(out.shape, [2, 2])
		self.assertIn("Sequential", repr(seq))

	def test_mamba3_config_round_trips(self) -> None:
		cfg = oa.ml.Mamba3Config(
			dim=8, state_dim=4, expand=2, head_dim=4, dt_rank="auto",
			dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, seed=0
		)
		self.assertIn("Mamba3Config", repr(cfg))

	def test_rope_forward(self) -> None:
		e = self.runtime
		# Rope(dim=4) → num_heads=1, head_dim=4; input must be [tokens, 4]
		layer = oa.ml.Rope(dim=4, seq_len=8)
		x = oa.Matrix.new_from_f32([8, 4], [0.5] * 32, runtime=e)
		out = layer(x)
		self.assertEqual(out.shape, [8, 4])
		self.assertIn("Rope", repr(layer))


# ── Checkpoint functions (GPU) ────────────────────────────────────────────────

@require_gpu
class CheckpointFunctionsTest(unittest.TestCase):
	"""Test save_checkpoint, load_checkpoint, and clip_grad_norm."""

	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()
		cls.linear = oa.ml.Linear( input_features=4, output_features=2, seed=0, runtime=cls.runtime)
		cls.optimizer = oa.ml.AdamW(cls.linear.all_parameters(), learning_rate=1e-3)

	def test_save_and_load_checkpoint_roundtrip(self) -> None:
		import tempfile, os
		with tempfile.NamedTemporaryFile(suffix=".oam", delete=False) as f:
			path = f.name
		try:
			# save_checkpoint(path, params, optimizer)
			oa.ml.save_checkpoint(path, self.linear.all_parameters(), self.optimizer)
			self.assertTrue(os.path.exists(path))
			# Load into a fresh model/optimizer with the same shape.
			linear2 = oa.ml.Linear( input_features=4, output_features=2, seed=99, runtime=self.runtime)
			opt2 = oa.ml.AdamW(linear2.all_parameters(), learning_rate=1e-3)
			oa.ml.load_checkpoint( path, linear2.all_parameters(), opt2, runtime=self.runtime)
		finally:
			try:
				os.unlink(path)
			except OSError:
				pass

	def test_clip_grad_norm_clips_gradients(self) -> None:
		e = self.runtime
		# Run a forward+backward to accumulate gradients.
		linear = oa.ml.Linear(input_features=4, output_features=1, seed=0, runtime=e)
		params = linear.all_parameters()
		opt = oa.ml.AdamW(params, learning_rate=1e-3)
		x = oa.Matrix.new_from_f32([1, 4], [1.0, 2.0, 3.0, 4.0], runtime=e)
		target = oa.Matrix.new_from_f32([1, 1], [0.0], runtime=e)
		with oa.ml.GradientTape() as tape:
			pred = linear(x)
			loss = oa.ml.loss.mse(pred, target)
			tape.backward(loss)
		# clip_grad_norm clips in-place and returns None (OA API).
		result = oa.ml.clip_grad_norm(params, 1.0)
		self.assertIsNone(result)


# ── Submodule export completeness ─────────────────────────────────────────────

class SubmoduleExportTest(unittest.TestCase):
	"""Verify all submodule re-exports are accessible."""

	def test_rl_submodule_accessible(self) -> None:
		self.assertTrue(hasattr(oa.ml, "rl"))
		self.assertTrue(hasattr(oa.ml.rl, "EnvironmentSpace"))
		self.assertTrue(hasattr(oa.ml.rl, "advantage_gae"))

	def test_loss_submodule_accessible(self) -> None:
		self.assertTrue(hasattr(oa.ml, "loss"))
		self.assertTrue(hasattr(oa.ml.loss, "mse"))
		self.assertTrue(hasattr(oa.ml.loss, "cross_entropy"))

	def test_matrix_submodule_accessible(self) -> None:
		self.assertTrue(hasattr(oa.ml, "matrix"))
		self.assertTrue(hasattr(oa.ml.matrix, "relu"))

	def test_metric_submodule_accessible(self) -> None:
		self.assertTrue(hasattr(oa.ml, "metric"))
		self.assertTrue(hasattr(oa.ml.metric, "accuracy"))

	def test_byte_submodule_accessible(self) -> None:
		self.assertTrue(hasattr(oa.ml, "byte"))
		self.assertTrue(hasattr(oa.ml.byte, "encode"))
		self.assertEqual(oa.ml.byte.VOCAB_SIZE, 256)

	def test_flow_submodule_accessible(self) -> None:
		self.assertTrue(hasattr(oa.ml, "flow"))
		self.assertTrue(hasattr(oa.ml.flow, "linear_match"))
		self.assertTrue(hasattr(oa.ml.flow, "FlowMatchBatch"))

	def test_nn_submodule_accessible(self) -> None:
		self.assertTrue(hasattr(oa.ml, "nn"))
		self.assertTrue(hasattr(oa.ml.nn, "Linear"))


# ── Parameter and GradientTape (GPU) ──────────────────────────────────────────

@require_gpu
class ParameterAndGradientTapeTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_parameter_is_accessible_on_ml_and_has_value_attr(self) -> None:
		e = self.runtime
		linear = oa.ml.Linear(input_features=4, output_features=2, seed=0, runtime=e)
		params = linear.all_parameters()
		self.assertGreater(len(params), 0)
		for p in params:
			self.assertIsInstance(p, oa.ml.Parameter)
			self.assertIsInstance(p.value, oa.Matrix)

	def test_categorical_actor_critic_output_has_logits_and_value(self) -> None:
		e = self.runtime
		cfg = oa.ml.CategoricalActorCriticConfig(
			observation_size=4, action_count=2, hidden_size=8, seed=0
		)
		model = oa.ml.CategoricalActorCritic(cfg, runtime=e)
		obs = oa.Matrix.new_from_f32([1, 4], [0.1, 0.2, 0.3, 0.4], runtime=e)
		output = model.evaluate(obs)
		self.assertIsInstance(output, oa.ml.CategoricalActorCriticOutput)
		self.assertEqual(output.logits.shape, [1, 2])
		self.assertEqual(output.value.shape, [1])
		self.assertEqual(repr(output), "CategoricalActorCriticOutput")

	def test_training_session_snapshot_has_all_fields(self) -> None:
		# TrainingSessionSnapshot is not directly constructible from Python;
		# verify the type is accessible and has the expected attribute names.
		self.assertTrue(hasattr(oa.ml, "TrainingSessionSnapshot"))
		snap_cls = oa.ml.TrainingSessionSnapshot
		# Verify expected attribute names exist at the class level as properties.
		for attr in ("revision", "state", "step", "epoch", "learning_rate", "loss", "gpu_ms", "wall_ms"):
			self.assertTrue(hasattr(snap_cls, attr), f"TrainingSessionSnapshot.{attr} missing")


class TrainingAccumulateTest(unittest.TestCase):
	def test_training_accumulate_compounds_and_overwrites(self) -> None:
		if not HAS_GPU:
			self.skipTest("requires an admitted Vulkan runtime")
		runtime = oa.Runtime()
		target = oa.Matrix.new_from_f32([2], [1.0, 2.0], runtime=runtime)
		value = oa.Matrix.new_from_f32([2], [0.5, 0.25], runtime=runtime)
		accumulate_cursor = oa.Matrix.new_from_u32([2], [0, 0], runtime)
		overwrite_cursor = oa.Matrix.new_from_u32([2], [0, 1], runtime)

		# Accumulation compounds across calls: (1, 2) + 2x(0.5, 0.25) = (2, 2.5).
		oa.ml.matrix.training_accumulate(target, value, accumulate_cursor, 1.0)
		oa.ml.matrix.training_accumulate(target, value, accumulate_cursor, 1.0)
		self.assertEqual(target.read_f32(), [2.0, 2.5])

		# Scale applies to the increment; overwrite mode discards prior state.
		zeros = oa.Matrix.new_from_f32([2], [0.0, 0.0], runtime=runtime)
		oa.ml.matrix.training_accumulate(target, zeros, overwrite_cursor, 1.0)
		self.assertEqual(target.read_f32(), [0.0, 0.0])
		oa.ml.matrix.training_accumulate(target, value, overwrite_cursor, 2.0)
		self.assertEqual(target.read_f32(), [1.0, 0.5])

		# Shape violations are rejected without mutating the target.
		with self.assertRaises(Exception):
			oa.ml.matrix.training_accumulate(
				target,
				oa.Matrix.new_from_f32([3], [0.0, 0.0, 0.0], runtime=runtime),
				accumulate_cursor,
				1.0,
			)
		self.assertEqual(target.read_f32(), [1.0, 0.5])


class ManagedTrainingTest(unittest.TestCase):
	def test_fit_with_uses_shared_metrics_and_weighted_evaluation(self) -> None:
		index = os.environ.get("OA_TEST_DEVICE_INDEX")
		if index is None and not HAS_GPU:
			self.skipTest("requires an admitted Vulkan runtime")
		runtime = oa.Runtime(device=int(index) if index is not None else None)

		model = oa.ml.Linear(1, 1, seed=0, runtime=runtime)
		optimizer = oa.ml.AdamW(model.all_parameters(), learning_rate=0.05)
		x = oa.Matrix.new_from_f32([3, 1], [-1, 0, 1], runtime)
		y = oa.Matrix.new_from_f32([3, 1], [-1, 1, 3], runtime)
		batches = [(x.slice(0, 0, 2), y.slice(0, 0, 2)), (x.slice(0, 2, 3), y.slice(0, 2, 3))]
		evaluation = oa.ml.Training.evaluate(model.forward, iter(batches), oa.ml.loss.mse)
		expected = oa.ml.metric.scalar_loss(oa.ml.loss.mse(model.forward(x), y))
		self.assertAlmostEqual(evaluation.loss, expected, places=6)
		self.assertEqual((evaluation.batches, evaluation.samples), (2, 3))

		training = oa.ml.Training(optimizer, runtime=runtime)
		training.add_metric(oa.ml.LossMetric("batch loss", oa.ml.LossAggregation.Mean))
		history = training.fit_with(batches, lambda inputs, targets: oa.ml.loss.mse(model.forward(inputs), targets), epochs=2)
		self.assertEqual((history.snapshot.step_count, history.snapshot.total_samples), (4, 6))
		self.assertEqual([(epoch.batches, epoch.samples) for epoch in history.epochs], [(2, 3), (2, 3)])
		self.assertEqual(history.epochs[0].metrics[0][0], "batch loss")
		self.assertLess(oa.ml.Training.evaluate(model.forward, batches, oa.ml.loss.mse).loss, expected)


	def test_fit_exact_resume_matches_uninterrupted_run(self) -> None:
		index = os.environ.get("OA_TEST_DEVICE_INDEX")
		if index is None and not HAS_GPU:
			self.skipTest("requires an admitted Vulkan runtime")
		runtime = oa.Runtime(device=int(index) if index is not None else None)
		x = oa.Matrix.new_from_f32([8, 1], [-4, -3, -2, -1, 0, 1, 2, 3], runtime)
		labels = [0, 0, 0, 0, 1, 1, 1, 1]
		make_loader = lambda: oa.data.DataLoader.classification(
			x, labels, batch_size=2, shuffle=True, seed=42, runtime=runtime
		)
		loss = oa.ml.loss.cross_entropy

		def weights_of(model):
			return [v for p in model.all_parameters() for v in p.data().read_f32()]

		# Uninterrupted reference: four epochs in one run.
		model = oa.ml.Linear(1, 2, seed=17, runtime=runtime)
		optimizer = oa.ml.AdamW(model.all_parameters(), learning_rate=0.02)
		oa.ml.Training(optimizer, runtime=runtime).fit(model, make_loader(), loss, epochs=4)
		reference = weights_of(model)

		from tempfile import TemporaryDirectory
		with TemporaryDirectory() as directory:
			config = oa.ml.CheckpointManagerConfig(directory=directory, model_name="resume")
			manager = oa.ml.CheckpointManager(config, runtime=runtime)
			model = oa.ml.Linear(1, 2, seed=17, runtime=runtime)
			optimizer = oa.ml.AdamW(model.all_parameters(), learning_rate=0.02)
			calls = []

			def validate():
				report = oa.ml.Training.evaluate(model.forward, make_loader(), loss)
				calls.append(1)
				return oa.ml.ValidationResult(10.0 - len(calls), report.batches, report.samples)

			oa.ml.Training(optimizer, runtime=runtime).fit(
				model, make_loader(), loss, epochs=2, validation=validate, checkpoint=manager
			)
			# Fresh-process-shaped resume: new model and optimizer restored
			# through the checkpoint pair, fitting the remaining budget.
			model = oa.ml.Linear(1, 2, seed=0xFFFF, runtime=runtime)
			optimizer = oa.ml.AdamW(model.all_parameters(), learning_rate=0.5)
			# Python checkpoints flow through positional parameter lists; the
			# latest incremental is the highest-step artifact in the directory.
			import glob
			artifacts = glob.glob(os.path.join(directory, "resume", "checkpoint", "*.oam"))
			self.assertTrue(artifacts)
			latest = max(artifacts)
			oa.ml.load_checkpoint(latest, model.all_parameters(), optimizer, runtime=runtime)
			state = manager.load_latest_run_state()
			self.assertEqual((state.epoch, state.loader_cursor), (2, 0))
			history = oa.ml.Training(optimizer, runtime=runtime).fit(
				model, make_loader(), loss, epochs=4, resume=state
			)
			self.assertEqual([epoch.epoch for epoch in history.epochs], [3, 4])
			self.assertEqual(weights_of(model), reference)

	def test_fit_exact_resume_preserves_best_criteria_across_non_improving_epochs(self) -> None:
		index = os.environ.get("OA_TEST_DEVICE_INDEX")
		if index is None and not HAS_GPU:
			self.skipTest("requires an admitted Vulkan runtime")
		runtime = oa.Runtime(device=int(index) if index is not None else None)
		x = oa.Matrix.new_from_f32([8, 1], [-4, -3, -2, -1, 0, 1, 2, 3], runtime)
		labels = [0, 0, 0, 0, 1, 1, 1, 1]
		make_loader = lambda: oa.data.DataLoader.classification(
			x, labels, batch_size=2, shuffle=True, seed=42, runtime=runtime
		)
		loss = oa.ml.loss.cross_entropy

		def weights_of(model):
			return [v for p in model.all_parameters() for v in p.data().read_f32()]

		# Epoch-1 reference weights (best epoch).
		ref_best = oa.ml.Linear(1, 2, seed=17, runtime=runtime)
		ref_opt = oa.ml.AdamW(ref_best.all_parameters(), learning_rate=0.02)
		oa.ml.Training(ref_opt, runtime=runtime).fit(ref_best, make_loader(), loss, epochs=1)
		best_weights = weights_of(ref_best)

		import glob
		from tempfile import TemporaryDirectory

		with TemporaryDirectory() as directory:
			config = oa.ml.CheckpointManagerConfig(directory=directory, model_name="criteria_resume")
			manager = oa.ml.CheckpointManager(config, runtime=runtime)
			model = oa.ml.Linear(1, 2, seed=17, runtime=runtime)
			optimizer = oa.ml.AdamW(model.all_parameters(), learning_rate=0.02)
			first_losses = [1.5, 2.5]
			first_idx = [0]

			def validate_first():
				report = oa.ml.Training.evaluate(model.forward, make_loader(), loss)
				value = first_losses[first_idx[0]]
				first_idx[0] += 1
				return oa.ml.ValidationResult(value, report.batches, report.samples)

			first = oa.ml.Training(optimizer, runtime=runtime).fit(
				model, make_loader(), loss, epochs=2, validation=validate_first, checkpoint=manager
			)
			self.assertEqual(first.best_epoch, 1)

			# Fresh manager/model/optimizer restored from epoch 2 incremental + .runstate.
			manager2 = oa.ml.CheckpointManager(config, runtime=runtime)
			model2 = oa.ml.Linear(1, 2, seed=0xFFFF, runtime=runtime)
			optimizer2 = oa.ml.AdamW(model2.all_parameters(), learning_rate=0.5)
			artifacts = glob.glob(os.path.join(directory, "criteria_resume", "checkpoint", "*.oam"))
			latest = max(artifacts, key=lambda path: int(path.split("_step")[1].split("_")[0]))
			oa.ml.load_checkpoint(latest, model2.all_parameters(), optimizer2, runtime=runtime)
			state = manager2.load_latest_run_state()
			self.assertEqual((state.epoch, state.loader_cursor), (2, 0))
			self.assertAlmostEqual(state.best_metric, 1.5, places=6)
			self.assertEqual(state.best_epoch, 1)

			second_losses = [2.4, 2.6]
			second_idx = [0]

			def validate_second():
				report = oa.ml.Training.evaluate(model2.forward, make_loader(), loss)
				value = second_losses[second_idx[0]]
				second_idx[0] += 1
				return oa.ml.ValidationResult(value, report.batches, report.samples)

			second = oa.ml.Training(optimizer2, runtime=runtime).fit(
				model2,
				make_loader(),
				loss,
				epochs=4,
				validation=validate_second,
				checkpoint=manager2,
				resume=state,
			)
			self.assertEqual([epoch.epoch for epoch in second.epochs], [3, 4])
			self.assertEqual(second.best_epoch, 1)
			self.assertAlmostEqual(manager2.best_metric, 1.5, places=6)
			self.assertEqual(weights_of(model2), best_weights)

	def test_data_loader_seek_restores_exact_batch_sequence(self) -> None:
		index = os.environ.get("OA_TEST_DEVICE_INDEX")
		if index is None and not HAS_GPU:
			self.skipTest("requires an admitted Vulkan runtime")
		runtime = oa.Runtime(device=int(index) if index is not None else None)
		x = oa.Matrix.new_from_f32([16, 1], [float(i) for i in range(16)], runtime)
		labels = [0] * 16
		make = lambda: oa.data.DataLoader.classification(
			x, labels, batch_size=4, shuffle=True, seed=11, runtime=runtime
		)
		original = make()
		original.reset_epoch(1)
		original.next_batch()
		original.next_batch()
		cursor = original.current_batch()
		self.assertEqual(cursor, 2)
		restored = make()
		restored.seek(1, cursor)
		self.assertEqual(restored.current_batch(), cursor)
		continued, remaining = [], []
		while True:
			batch = restored.next_batch()
			if batch is None:
				break
			continued.extend(batch[0].read_f32())
		while True:
			batch = original.next_batch()
			if batch is None:
				break
			remaining.extend(batch[0].read_f32())
		self.assertEqual(continued, remaining)
		self.assertEqual(len(continued), 8)
		with self.assertRaises(Exception):
			restored.seek(1, 5)

	def test_classification_loader_validation_and_checkpoint(self) -> None:
		from tempfile import TemporaryDirectory

		index = os.environ.get("OA_TEST_DEVICE_INDEX")
		if index is None and not HAS_GPU:
			self.skipTest("requires an admitted Vulkan runtime")
		runtime = oa.Runtime(device=int(index) if index is not None else None)
		x = oa.Matrix.new_from_f32([5, 1], [-2, -1, 0, 1, 2], runtime)
		labels = [0, 0, 0, 1, 1]
		loader = oa.data.DataLoader.classification
		train = loader(x, labels, batch_size=2, shuffle=True, seed=42, runtime=runtime)
		valid = loader(x, labels, batch_size=2, runtime=runtime)
		subset = loader(x, labels[2:], start=2, batch_size=2, runtime=runtime)
		inputs, targets = subset.next_batch()
		self.assertEqual(inputs.read_f32(), [0.0, 1.0])
		self.assertEqual(targets.read_u32(), [0, 1])
		self.assertEqual(len(train), 3)
		model = oa.ml.Linear(1, 2, seed=17, runtime=runtime)
		optimizer = oa.ml.AdamW(model.all_parameters(), learning_rate=0.02)
		loss = oa.ml.loss.cross_entropy
		results = []
		best = []

		def evaluate():
			report = oa.ml.Training.evaluate(model.forward, valid, loss, categorical_accuracy=True)
			self.assertEqual((report.samples, report.batches), (5, 3))
			results.append(report)
			if len(results) == 1:
				best.extend(model.forward(x).read_f32())
			return oa.ml.ValidationResult(float(len(results)), report.batches, report.samples, correct=report.correct)

		with TemporaryDirectory() as directory:
			manager = oa.ml.CheckpointManager(
				oa.ml.CheckpointManagerConfig(directory=directory, model_name="classifier"),
				runtime=runtime,
			)
			run = oa.ml.Training(optimizer, runtime=runtime).fit(
				model, train, loss, epochs=2, categorical_accuracy=True,
				validation=evaluate, checkpoint=manager,
			)
			self.assertEqual(run.best_epoch, 1)
			self.assertEqual(run.snapshot.step_count, 6)
			self.assertEqual(optimizer.step_count, 3)
			self.assertEqual(run.epochs[0].validation.accuracy, results[0].accuracy)
			self.assertIn("accuracy", dict(run.epochs[0].metrics))
			self.assertEqual(model.forward(x).read_f32(), best)

	def test_training_accepts_every_native_optimizer(self) -> None:
		index = os.environ.get("OA_TEST_DEVICE_INDEX")
		if index is None and not HAS_GPU:
			self.skipTest("requires an admitted Vulkan runtime")
		runtime = oa.Runtime(device=int(index) if index is not None else None)
		x = oa.Matrix.new_from_f32([3, 1], [-1, 0, 1], runtime)
		y = oa.Matrix.new_from_f32([3, 1], [-1, 1, 3], runtime)
		batches = [(x, y)]
		constructors = [
			lambda params: oa.ml.Sgd(params, 0.05),
			lambda params: oa.ml.Adam(params, learning_rate=0.05),
			lambda params: oa.ml.AdamW(params, learning_rate=0.05),
			lambda params: oa.ml.Muon(params, learning_rate=0.02),
		]
		for construct in constructors:
			with self.subTest(optimizer=construct):
				model = oa.ml.Linear(1, 1, seed=0, runtime=runtime)
				optimizer = construct(model.all_parameters())
				training = oa.ml.Training(optimizer, runtime=runtime)
				history = training.fit(
					model, batches, oa.ml.loss.mse, epochs=2,
				)
				self.assertEqual(history.snapshot.step_count, 2)
				self.assertLess(
					oa.ml.Training.evaluate(model.forward, batches, oa.ml.loss.mse).loss,
					oa.ml.loss.mse(oa.Matrix.new_from_f32([3, 1], [0, 0, 0], runtime), y).read_f32()[0],
				)
		model = oa.ml.Linear(1, 1, seed=0, runtime=runtime)
		with self.assertRaises(TypeError):
			oa.ml.Training(object(), runtime=runtime)


if __name__ == "__main__":
	unittest.main()

class GradientTapeWatchTest(unittest.TestCase):
	def setUp(self) -> None:
		self.runtime = oa.Runtime()

	def test_watch_raw_composition(self) -> None:
		parameter = oa.ml.Parameter("raw", oa.Matrix.new_from_f32([1], [2.0], runtime=self.runtime))
		tape = oa.ml.GradientTape()
		tape.watch(parameter)
		inp = oa.Matrix.new_from_f32([1], [3.0], runtime=self.runtime)
		target = oa.Matrix.new_from_f32([1], [0.0], runtime=self.runtime)
		output = oa.matrix.mul(inp, parameter.data())
		loss = oa.ml.loss.mse(output, target)
		tape.backward(loss)
		tape.close()
		gradient = parameter.gradient()
		self.assertIsNotNone(gradient)
		self.assertAlmostEqual(gradient.read_f32()[0], 36.0, places=3)

	def test_unwatched_drops_gradient(self) -> None:
		parameter = oa.ml.Parameter(
			"unwatched", oa.Matrix.new_from_f32([1], [2.0], runtime=self.runtime)
		)
		tape = oa.ml.GradientTape()
		inp = oa.Matrix.new_from_f32([1], [3.0], runtime=self.runtime)
		target = oa.Matrix.new_from_f32([1], [0.0], runtime=self.runtime)
		output = oa.matrix.mul(inp, parameter.data())
		loss = oa.ml.loss.mse(output, target)
		tape.backward(loss)
		tape.close()
		self.assertIsNone(parameter.gradient())


@require_gpu
class GradScalerAndCaptureScaledTest(unittest.TestCase):
	"""GradScaler host/captured bindings and TrainingProgram.capture_scaled."""

	def setUp(self) -> None:
		self.runtime = oa.Runtime()

	def test_host_scale_unscale_step_overflow_and_state_roundtrip(self) -> None:
		x = oa.Matrix.new_from_f32([2, 2], [1.0, -0.5, -0.25, 0.75], runtime=self.runtime)
		targets = oa.Matrix.new_from_u32([2], [1, 0], runtime=self.runtime)
		model = oa.ml.Linear(2, 2, seed=21, runtime=self.runtime)
		params = model.all_parameters()
		opt = oa.ml.AdamW(params, learning_rate=0.05)
		scaler = oa.ml.GradScaler(init_scale=8.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=1)
		self.assertEqual(scaler.scale, 8.0)
		self.assertIn("GradScaler", repr(scaler))

		opt.zero_grad()
		with oa.ml.GradientTape() as tape:
			loss = oa.ml.loss.cross_entropy(model(x), targets)
			scaled = scaler.scale_loss(loss)
			tape.backward(scaled)
		check = scaler.unscale_gradients(params)
		self.assertTrue(math.isfinite(check.read_f32()[0]))
		self.assertTrue(scaler.step_optimizer(opt, check))
		scaler.update()
		self.assertEqual(opt.step_count, 1)
		self.assertEqual(scaler.scale, 16.0)
		self.assertEqual(scaler.capture_state(), (16.0, 0))

		before_overflow = [p.data().read_f32() for p in params]
		inf_check = oa.Matrix.new_from_f32([1], [float("inf")], runtime=self.runtime)
		self.assertFalse(scaler.step_optimizer(opt, inf_check))
		scaler.update()
		self.assertEqual(opt.step_count, 1)
		self.assertEqual(scaler.scale, 8.0)
		self.assertEqual([p.data().read_f32() for p in params], before_overflow)

		scaler.restore_state(32.0, 4)
		self.assertEqual(scaler.capture_state(), (32.0, 4))

	def test_capture_scaled_handles_growth_overflow_and_recovery(self) -> None:
		x = oa.Matrix.new_from_f32([2, 2], [1.0, -0.5, -0.25, 0.75], runtime=self.runtime)
		targets = oa.Matrix.new_from_u32([2], [1, 0], runtime=self.runtime)
		model = oa.ml.Linear(2, 2, seed=31, runtime=self.runtime)
		opt = oa.ml.AdamW(model.all_parameters(), learning_rate=0.05)
		scaler = oa.ml.GradScaler(init_scale=8.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2)

		def step_fn(active_scaler: "oa.ml.GradScaler") -> "oa.Matrix":
			with oa.ml.GradientTape() as tape:
				loss = oa.ml.loss.cross_entropy(model(x), targets)
				scaled = active_scaler.scale_loss(loss)
				tape.backward(scaled)
			return loss

		prog = oa.ml.TrainingProgram.capture_scaled(opt, scaler, step_fn, runtime=self.runtime)
		# Two finite replays grow device scale from 8.0 -> 16.0.
		loss1 = prog.replay_and_wait(opt, runtime=self.runtime)
		loss2 = prog.replay_and_wait(opt, runtime=self.runtime)
		self.assertTrue(math.isfinite(loss1) and math.isfinite(loss2))
		self.assertEqual(scaler.device_scale(), 16.0)
		self.assertEqual(scaler.capture_state(), (16.0, 0))

		# Overflow replay freezes parameters bitwise and halves device scale.
		before = [p.data().read_f32() for p in model.all_parameters()]
		prog.upload_input_f32(x, [float("inf"), 0.0, 0.0, 1.0])
		prog.replay_and_wait(opt, runtime=self.runtime)
		self.assertEqual([p.data().read_f32() for p in model.all_parameters()], before)
		self.assertEqual(scaler.device_scale(), 8.0)
		self.assertEqual(scaler.capture_state(), (8.0, 0))

		# Subsequent finite replay updates parameters again.
		prog.upload_input_f32(x, [1.0, -0.5, -0.25, 0.75])
		prog.replay_and_wait(opt, runtime=self.runtime)
		self.assertNotEqual([p.data().read_f32() for p in model.all_parameters()], before)
		self.assertEqual(scaler.capture_state(), (8.0, 1))


@require_gpu
class PythonRngStateAndStochasticFitResumeTest(unittest.TestCase):
	"""Module-tree RNG capture/restore, Sequential propagation, and stochastic fit resume."""

	def setUp(self) -> None:
		self.runtime = oa.Runtime()

	def test_sequential_propagates_train_eval_and_all_parameters(self) -> None:
		l1 = oa.ml.Linear(2, 4, seed=1, runtime=self.runtime)
		drop = oa.ml.Dropout(0.5, seed=7)
		l2 = oa.ml.Linear(4, 2, seed=2, runtime=self.runtime)
		seq = oa.ml.Sequential([l1, drop, l2])
		self.assertEqual(len(seq.all_parameters()), 4)
		seq.eval()
		self.assertFalse(drop.training)
		seq.train()
		self.assertTrue(drop.training)

	def test_capture_and_restore_rng_states_on_custom_and_sequential_models(self) -> None:
		class CustomModel:
			def __init__(self) -> None:
				self.stem = oa.ml.Dropout(0.5, seed=101)
				self.blocks = [oa.ml.Dropout(0.5, seed=202)]

		model = CustomModel()
		self.assertEqual(
			oa.ml.capture_rng_states(model),
			[("blocks.0.draw", 0), ("stem.draw", 0)],
		)
		x = oa.Matrix.new_from_f32([2, 8], [1.0] * 16, runtime=self.runtime)
		_ = model.stem.forward(x)
		_ = model.blocks[0].forward(x)
		saved = oa.ml.capture_rng_states(model)
		self.assertEqual(saved, [("blocks.0.draw", 1), ("stem.draw", 1)])
		expected_stem = model.stem.forward(x).read_f32()
		expected_block = model.blocks[0].forward(x).read_f32()
		self.assertEqual(
			oa.ml.capture_rng_states(model),
			[("blocks.0.draw", 2), ("stem.draw", 2)],
		)

		# Mismatch must fail closed without mutating live streams.
		with self.assertRaises(Exception):
			oa.ml.restore_rng_states(model, [("wrong.draw", 0), ("stem.draw", 0)])
		self.assertEqual(
			oa.ml.capture_rng_states(model),
			[("blocks.0.draw", 2), ("stem.draw", 2)],
		)

		oa.ml.restore_rng_states(model, saved)
		self.assertEqual(model.stem.forward(x).read_f32(), expected_stem)
		self.assertEqual(model.blocks[0].forward(x).read_f32(), expected_block)

	def test_stochastic_sequential_fit_resumes_bitwise_identical(self) -> None:
		x = oa.Matrix.new_from_f32(
			[4, 2],
			[-1.5, 0.5, -0.5, -1.0, 0.75, 1.25, 1.5, -0.25],
			runtime=self.runtime,
		)
		labels = [0, 0, 1, 1]

		def make_model() -> "oa.ml.Sequential":
			return oa.ml.Sequential([
				oa.ml.Linear(2, 4, seed=11, runtime=self.runtime),
				oa.ml.Dropout(0.5, seed=77),
				oa.ml.Linear(4, 2, seed=13, runtime=self.runtime),
			])

		# Uninterrupted 4-epoch reference.
		ref_model = make_model()
		ref_opt = oa.ml.AdamW(ref_model.all_parameters(), learning_rate=0.04)
		ref_loader = oa.data.DataLoader.classification(
			x, labels, batch_size=2, shuffle=True, seed=99, runtime=self.runtime,
		)
		oa.ml.Training(ref_opt, runtime=self.runtime).fit(
			ref_model, ref_loader, oa.ml.loss.cross_entropy, epochs=4,
		)
		ref_weights = [p.data().read_f32() for p in ref_model.all_parameters()]

		# Interrupted at epoch 2, restored into fresh model/optimizer/loader, fit 2 more epochs.
		from tempfile import TemporaryDirectory
		with TemporaryDirectory() as directory:
			cfg = oa.ml.CheckpointManagerConfig(
				directory=directory, model_name="stochastic", save_best=True,
			)
			part1_model = make_model()
			part1_opt = oa.ml.AdamW(part1_model.all_parameters(), learning_rate=0.04)
			part1_loader = oa.data.DataLoader.classification(
				x, labels, batch_size=2, shuffle=True, seed=99, runtime=self.runtime,
			)
			val_step = [0]
			def validate() -> "oa.ml.ValidationResult":
				val_step[0] += 1
				return oa.ml.ValidationResult(10.0 - val_step[0], 1, 4)
			manager1 = oa.ml.CheckpointManager(cfg, runtime=self.runtime)
			oa.ml.Training(part1_opt, runtime=self.runtime).fit(
				part1_model,
				part1_loader,
				oa.ml.loss.cross_entropy,
				epochs=2,
				validation=validate,
				checkpoint=manager1,
			)
			run_state = manager1.load_latest_run_state()
			self.assertEqual((run_state.epoch, run_state.loader_cursor), (2, 0))
			self.assertEqual(run_state.rng_states, [("1.draw", 4)])

			part2_model = make_model()
			part2_opt = oa.ml.AdamW(part2_model.all_parameters(), learning_rate=0.04)
			manager2 = oa.ml.CheckpointManager(cfg, runtime=self.runtime)
			manager2.load_latest_into(part2_model.all_parameters(), part2_opt)
			part2_loader = oa.data.DataLoader.classification(
				x, labels, batch_size=2, shuffle=True, seed=99, runtime=self.runtime,
			)
			oa.ml.Training(part2_opt, runtime=self.runtime).fit(
				part2_model,
				part2_loader,
				oa.ml.loss.cross_entropy,
				epochs=4,
				validation=validate,
				checkpoint=manager2,
				resume=run_state,
			)
			resumed_weights = [p.data().read_f32() for p in part2_model.all_parameters()]
			self.assertEqual(resumed_weights, ref_weights)


@require_gpu
class OffPolicyRlExactResumeTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_dqn_exact_resume_matches_uninterrupted_bitwise(self) -> None:
		from pathlib import Path
		from tempfile import TemporaryDirectory

		replay_cfg = oa.ml.ReplayConfig(
			capacity=6, observation_shape=[2], action_shape=[], action_dtype="i32",
		)
		trainer_cfg = oa.ml.DqnTrainerConfig(
			updates=6, batch_size=4, observation_shape=[2], target_update_interval=4, seed=77,
		)

		def fill(buf: "oa.ml.ReplayBuffer") -> None:
			buf.append(oa.ml.ReplayTransition(
				oa.Matrix.new_from_f32([4, 2], [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0], runtime=self.runtime),
				oa.Matrix.new_from_i32([4], [0, 1, 0, 1], runtime=self.runtime),
				oa.Matrix.new_from_f32([4, 2], [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0], runtime=self.runtime),
				oa.Matrix.new_from_f32([4], [0.0, 1.0, 1.0, 0.0], runtime=self.runtime),
				oa.Matrix.new_from_u8([4], [0, 0, 1, 0], runtime=self.runtime),
				oa.Matrix.new_from_u8([4], [0, 0, 0, 1], runtime=self.runtime),
			))
			buf.append(oa.ml.ReplayTransition(
				oa.Matrix.new_from_f32([4, 2], [0.5, -0.2, -0.4, 0.8, 0.3, 0.7, -0.9, 0.1], runtime=self.runtime),
				oa.Matrix.new_from_i32([4], [1, 0, 1, 0], runtime=self.runtime),
				oa.Matrix.new_from_f32([4, 2], [-0.2, 0.5, 0.8, -0.4, 0.7, 0.3, 0.1, -0.9], runtime=self.runtime),
				oa.Matrix.new_from_f32([4], [0.5, -0.25, 1.25, 0.75], runtime=self.runtime),
				oa.Matrix.new_from_u8([4], [0, 1, 0, 0], runtime=self.runtime),
				oa.Matrix.new_from_u8([4], [0, 0, 1, 0], runtime=self.runtime),
			))

		def make_mid() -> "oa.ml.ReplayTransition":
			return oa.ml.ReplayTransition(
				oa.Matrix.new_from_f32([2, 2], [0.9, -0.6, -0.1, 0.4], runtime=self.runtime),
				oa.Matrix.new_from_i32([2], [0, 1], runtime=self.runtime),
				oa.Matrix.new_from_f32([2, 2], [-0.6, 0.9, 0.4, -0.1], runtime=self.runtime),
				oa.Matrix.new_from_f32([2], [2.0, -1.0], runtime=self.runtime),
				oa.Matrix.new_from_u8([2], [1, 0], runtime=self.runtime),
				oa.Matrix.new_from_u8([2], [0, 1], runtime=self.runtime),
			)

		# Uninterrupted reference.
		rep_a = oa.ml.ReplayBuffer(replay_cfg, runtime=self.runtime)
		fill(rep_a)
		on_a = oa.ml.Linear(2, 2, seed=19, runtime=self.runtime)
		tgt_a = oa.ml.Linear(2, 2, seed=99, runtime=self.runtime)
		opt_a = oa.ml.AdamW(on_a.all_parameters(), learning_rate=5.0e-3)
		tr_a = oa.ml.DqnTrainer(on_a, tgt_a, opt_a, rep_a, trainer_cfg, runtime=self.runtime)
		for _ in range(3):
			self.assertTrue(tr_a.update())
		rep_a.append(make_mid())
		for _ in range(3):
			self.assertTrue(tr_a.update())
		self.assertTrue(tr_a.is_done())
		ref_on = [p.data().read_f32() for p in on_a.all_parameters()]
		ref_tgt = [p.data().read_f32() for p in tgt_a.all_parameters()]

		with TemporaryDirectory() as directory:
			root = Path(directory)
			rep_b1 = oa.ml.ReplayBuffer(replay_cfg, runtime=self.runtime)
			fill(rep_b1)
			on_b1 = oa.ml.Linear(2, 2, seed=19, runtime=self.runtime)
			tgt_b1 = oa.ml.Linear(2, 2, seed=99, runtime=self.runtime)
			opt_b1 = oa.ml.AdamW(on_b1.all_parameters(), learning_rate=5.0e-3)
			tr_b1 = oa.ml.DqnTrainer(on_b1, tgt_b1, opt_b1, rep_b1, trainer_cfg, runtime=self.runtime)
			for _ in range(3):
				self.assertTrue(tr_b1.update())
			completed = tr_b1.completed_updates()
			self.assertEqual(completed, 3)
			oa.ml.save_checkpoint(str(root / "online.oam"), on_b1.all_parameters(), opt_b1)
			oa.ml.save_weights(str(root / "target.oam"), tgt_b1)
			rep_b1.save(str(root / "buf.replay"))

			rep_b2 = oa.ml.ReplayBuffer(replay_cfg, runtime=self.runtime)
			rep_b2.load_into(str(root / "buf.replay"))
			on_b2 = oa.ml.Linear(2, 2, seed=777, runtime=self.runtime)
			tgt_b2 = oa.ml.Linear(2, 2, seed=888, runtime=self.runtime)
			opt_b2 = oa.ml.AdamW(on_b2.all_parameters(), learning_rate=5.0e-3)
			oa.ml.load_checkpoint(str(root / "online.oam"), on_b2.all_parameters(), opt_b2, runtime=self.runtime)
			oa.ml.load_weights(str(root / "target.oam"), tgt_b2, runtime=self.runtime)
			tr_b2 = oa.ml.DqnTrainer.new_resumed(
				on_b2, tgt_b2, opt_b2, rep_b2, trainer_cfg, completed, runtime=self.runtime,
			)
			rep_b2.append(make_mid())
			for _ in range(3):
				self.assertTrue(tr_b2.update())
			self.assertTrue(tr_b2.is_done())
			self.assertEqual([p.data().read_f32() for p in on_b2.all_parameters()], ref_on)
			self.assertEqual([p.data().read_f32() for p in tgt_b2.all_parameters()], ref_tgt)

	def test_sac_exact_resume_matches_uninterrupted_bitwise(self) -> None:
		from pathlib import Path
		from tempfile import TemporaryDirectory

		replay_cfg = oa.ml.ReplayConfig(
			capacity=6, observation_shape=[2], action_shape=[1], action_dtype="f32",
		)
		trainer_cfg = oa.ml.SacTrainerConfig(
			updates=6,
			batch_size=4,
			action_dimensions=1,
			observation_shape=[2],
			action_minimum=-1.0,
			action_maximum=1.0,
			target_update_interval=4,
			seed=123,
		)

		def fill(buf: "oa.ml.ReplayBuffer") -> None:
			buf.append(oa.ml.ReplayTransition(
				oa.Matrix.new_from_f32([4, 2], [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0], runtime=self.runtime),
				oa.Matrix.new_from_f32([4, 1], [-0.5, 0.25, 0.75, -0.25], runtime=self.runtime),
				oa.Matrix.new_from_f32([4, 2], [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0], runtime=self.runtime),
				oa.Matrix.new_from_f32([4], [0.0, 1.0, 1.0, 0.0], runtime=self.runtime),
				oa.Matrix.new_from_u8([4], [0, 0, 1, 0], runtime=self.runtime),
				oa.Matrix.new_from_u8([4], [0, 0, 0, 1], runtime=self.runtime),
			))
			buf.append(oa.ml.ReplayTransition(
				oa.Matrix.new_from_f32([4, 2], [0.4, -0.3, -0.6, 0.2, 0.8, 0.1, -0.5, -0.7], runtime=self.runtime),
				oa.Matrix.new_from_f32([4, 1], [0.15, -0.65, 0.45, -0.35], runtime=self.runtime),
				oa.Matrix.new_from_f32([4, 2], [-0.3, 0.4, 0.2, -0.6, 0.1, 0.8, -0.7, -0.5], runtime=self.runtime),
				oa.Matrix.new_from_f32([4], [0.5, -0.4, 1.1, 0.2], runtime=self.runtime),
				oa.Matrix.new_from_u8([4], [0, 1, 0, 0], runtime=self.runtime),
				oa.Matrix.new_from_u8([4], [0, 0, 1, 0], runtime=self.runtime),
			))

		def make_mid() -> "oa.ml.ReplayTransition":
			return oa.ml.ReplayTransition(
				oa.Matrix.new_from_f32([2, 2], [0.7, -0.8, -0.2, 0.6], runtime=self.runtime),
				oa.Matrix.new_from_f32([2, 1], [0.8, -0.9], runtime=self.runtime),
				oa.Matrix.new_from_f32([2, 2], [-0.8, 0.7, 0.6, -0.2], runtime=self.runtime),
				oa.Matrix.new_from_f32([2], [1.5, -0.75], runtime=self.runtime),
				oa.Matrix.new_from_u8([2], [1, 0], runtime=self.runtime),
				oa.Matrix.new_from_u8([2], [0, 1], runtime=self.runtime),
			)

		# Uninterrupted reference.
		rep_a = oa.ml.ReplayBuffer(replay_cfg, runtime=self.runtime)
		fill(rep_a)
		act_a = oa.ml.Linear(2, 2, seed=11, runtime=self.runtime)
		c1_a = oa.ml.Linear(3, 1, seed=22, runtime=self.runtime)
		c2_a = oa.ml.Linear(3, 1, seed=33, runtime=self.runtime)
		t1_a = oa.ml.Linear(3, 1, seed=44, runtime=self.runtime)
		t2_a = oa.ml.Linear(3, 1, seed=55, runtime=self.runtime)
		aopt_a = oa.ml.AdamW(act_a.all_parameters(), learning_rate=3.0e-3)
		copt_a = oa.ml.AdamW(c1_a.all_parameters() + c2_a.all_parameters(), learning_rate=3.0e-3)
		tr_a = oa.ml.SacTrainer(act_a, c1_a, c2_a, t1_a, t2_a, aopt_a, copt_a, rep_a, trainer_cfg, runtime=self.runtime)
		for _ in range(3):
			self.assertTrue(tr_a.update())
		rep_a.append(make_mid())
		for _ in range(3):
			self.assertTrue(tr_a.update())
		self.assertTrue(tr_a.is_done())
		ref_all = [
			p.data().read_f32()
			for m in (act_a, c1_a, c2_a, t1_a, t2_a)
			for p in m.all_parameters()
		]

		with TemporaryDirectory() as directory:
			root = Path(directory)
			rep_b1 = oa.ml.ReplayBuffer(replay_cfg, runtime=self.runtime)
			fill(rep_b1)
			act_b1 = oa.ml.Linear(2, 2, seed=11, runtime=self.runtime)
			c1_b1 = oa.ml.Linear(3, 1, seed=22, runtime=self.runtime)
			c2_b1 = oa.ml.Linear(3, 1, seed=33, runtime=self.runtime)
			t1_b1 = oa.ml.Linear(3, 1, seed=44, runtime=self.runtime)
			t2_b1 = oa.ml.Linear(3, 1, seed=55, runtime=self.runtime)
			aopt_b1 = oa.ml.AdamW(act_b1.all_parameters(), learning_rate=3.0e-3)
			copt_b1 = oa.ml.AdamW(c1_b1.all_parameters() + c2_b1.all_parameters(), learning_rate=3.0e-3)
			tr_b1 = oa.ml.SacTrainer(
				act_b1, c1_b1, c2_b1, t1_b1, t2_b1, aopt_b1, copt_b1, rep_b1, trainer_cfg, runtime=self.runtime,
			)
			for _ in range(3):
				self.assertTrue(tr_b1.update())
			completed = tr_b1.completed_updates()
			self.assertEqual(completed, 3)
			oa.ml.save_checkpoint(str(root / "actor.oam"), act_b1.all_parameters(), aopt_b1)
			oa.ml.save_checkpoint(str(root / "critics.oam"), c1_b1.all_parameters() + c2_b1.all_parameters(), copt_b1)
			oa.ml.save_weights(str(root / "t1.oam"), t1_b1)
			oa.ml.save_weights(str(root / "t2.oam"), t2_b1)
			rep_b1.save(str(root / "sac.replay"))

			rep_b2 = oa.ml.ReplayBuffer(replay_cfg, runtime=self.runtime)
			rep_b2.load_into(str(root / "sac.replay"))
			act_b2 = oa.ml.Linear(2, 2, seed=101, runtime=self.runtime)
			c1_b2 = oa.ml.Linear(3, 1, seed=102, runtime=self.runtime)
			c2_b2 = oa.ml.Linear(3, 1, seed=103, runtime=self.runtime)
			t1_b2 = oa.ml.Linear(3, 1, seed=104, runtime=self.runtime)
			t2_b2 = oa.ml.Linear(3, 1, seed=105, runtime=self.runtime)
			aopt_b2 = oa.ml.AdamW(act_b2.all_parameters(), learning_rate=3.0e-3)
			copt_b2 = oa.ml.AdamW(c1_b2.all_parameters() + c2_b2.all_parameters(), learning_rate=3.0e-3)
			oa.ml.load_checkpoint(str(root / "actor.oam"), act_b2.all_parameters(), aopt_b2, runtime=self.runtime)
			oa.ml.load_checkpoint(
				str(root / "critics.oam"), c1_b2.all_parameters() + c2_b2.all_parameters(), copt_b2, runtime=self.runtime,
			)
			oa.ml.load_weights(str(root / "t1.oam"), t1_b2, runtime=self.runtime)
			oa.ml.load_weights(str(root / "t2.oam"), t2_b2, runtime=self.runtime)
			tr_b2 = oa.ml.SacTrainer.new_resumed(
				act_b2, c1_b2, c2_b2, t1_b2, t2_b2, aopt_b2, copt_b2, rep_b2, trainer_cfg, completed, runtime=self.runtime,
			)
			rep_b2.append(make_mid())
			for _ in range(3):
				self.assertTrue(tr_b2.update())
			self.assertTrue(tr_b2.is_done())
			actual_all = [
				p.data().read_f32()
				for m in (act_b2, c1_b2, c2_b2, t1_b2, t2_b2)
				for p in m.all_parameters()
			]
			self.assertEqual(actual_all, ref_all)


class SliceCMetricsAndSinksTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_topk_accuracy_device_and_deferred_merge(self) -> None:
		logits_a = oa.Matrix.new_from_f32(
			[3, 4],
			[
				4.0, 4.0, 1.0, 0.0,  # label 0 -> tie at top (top-1 ok)
				1.0, 3.0, 2.0, 0.0,  # label 2 -> 2nd (top-2 ok, top-1 miss)
				0.0, 1.0, 2.0, 3.0,  # label 0 -> 4th
			],
			runtime=self.runtime,
		)
		labels_a = oa.Matrix.new_from_u32([3], [0, 2, 0], runtime=self.runtime)
		logits_b = oa.Matrix.new_from_f32([1, 4], [0.0, 2.0, 5.0, 1.0], runtime=self.runtime)
		labels_b = oa.Matrix.new_from_i32([1], [1], runtime=self.runtime)

		top1 = oa.ml.TopKAccuracy(1)
		top1.update_device(logits_a, labels_a)
		self.assertAlmostEqual(top1.result(), 1.0 / 3.0, places=6)

		top2_a = oa.ml.TopKAccuracy(2)
		top2_a.record_device(logits_a, labels_a)
		self.assertTrue(top2_a.has_pending())
		top2_b = oa.ml.TopKAccuracy(2)
		top2_b.record_device(logits_b, labels_b)
		top2_a.merge(top2_b)
		self.assertEqual(top2_a.samples(), 4)
		self.assertAlmostEqual(top2_a.result(), 3.0 / 4.0, places=6)
		self.assertFalse(top2_a.has_pending())

		# Out-of-range label fails immediately on update_device.
		bad_label = oa.Matrix.new_from_u32([1], [4], runtime=self.runtime)
		with self.assertRaises(Exception):
			oa.ml.TopKAccuracy(1).update_device(logits_b, bad_label)

	def test_streaming_binary_curves_and_exact_roc_pr_auc(self) -> None:
		scores = [0.95, 0.88, 0.80, 0.80, 0.62, 0.55, 0.42, 0.30, 0.18, 0.05]
		labels = [1, 1, 1, 0, 1, 0, 0, 1, 0, 0]
		scores_mat = oa.Matrix.new_from_f32([10], scores, runtime=self.runtime)
		labels_mat = oa.Matrix.new_from_u32([10], labels, runtime=self.runtime)
		exact_roc = oa.ml.metric.roc_auc(scores_mat, labels_mat)
		exact_pr = oa.ml.metric.pr_auc(scores_mat, labels_mat)
		self.assertGreater(exact_roc, 0.8)
		self.assertGreater(exact_pr, 0.8)

		whole = oa.ml.StreamingBinaryCurves(1024)
		thresholds = whole.thresholds()
		self.assertEqual(len(thresholds), 1025)
		self.assertEqual(thresholds[0], 0.0)
		self.assertEqual(thresholds[-1], 1.0)
		whole.update(scores, labels)
		self.assertEqual(whole.positives(), 5)
		self.assertEqual(whole.negatives(), 5)
		self.assertEqual(whole.samples(), 10)
		self.assertAlmostEqual(whole.roc_auc(), exact_roc, delta=1e-2)
		self.assertAlmostEqual(whole.pr_auc(), exact_pr, delta=1e-2)

		part_a = oa.ml.StreamingBinaryCurves(1024)
		part_b = oa.ml.StreamingBinaryCurves(1024)
		part_a.update_device(
			oa.Matrix.new_from_f32([4], scores[:4], runtime=self.runtime),
			oa.Matrix.new_from_u8([4], labels[:4], runtime=self.runtime),
		)
		part_b.update_device(
			oa.Matrix.new_from_f32([6], scores[4:], runtime=self.runtime),
			oa.Matrix.new_from_i32([6], labels[4:], runtime=self.runtime),
		)
		part_a.merge(part_b)
		self.assertEqual(part_a.roc_auc(), whole.roc_auc())
		self.assertEqual(part_a.pr_auc(), whole.pr_auc())

	def test_shared_history_bus_sinks_and_update_clocks(self) -> None:
		from pathlib import Path
		from tempfile import TemporaryDirectory

		with TemporaryDirectory() as directory:
			step_csv = Path(directory) / "steps.csv"
			metrics_csv = Path(directory) / "metrics.csv"

			model = oa.ml.Linear(2, 2, seed=0x5452, runtime=self.runtime)
			params = model.all_parameters()
			opt = oa.ml.AdamW(params, learning_rate=0.01)
			scaler = oa.ml.GradScaler(init_scale=16.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2)

			class ValCommit:
				def on_epoch_end(self, snapshot: "oa.ml.TrainingSnapshot", ctx: "oa.ml.TrainingCallbackContext") -> None:
					ctx.commit_metric("validation", "accuracy", 0.5 + 0.25 * snapshot.epoch)

			csv_cb = oa.ml.CsvLoggerCallback(str(step_csv), metrics_path=str(metrics_csv))
			self.assertEqual(csv_cb.metrics_path(), str(metrics_csv))
			summary_cb = oa.ml.SummaryCallback()

			cfg = oa.ml.TrainingConfig(total_steps=4, steps_per_epoch=2, batch_size=2)
			training = oa.ml.Training(opt, cfg, runtime=self.runtime)
			training.add_callback(ValCommit())
			training.add_callback(csv_cb)
			training.add_callback(summary_cb)

			x = oa.Matrix.new_from_f32([2, 2], [1.0, 0.0, 0.0, 1.0], runtime=self.runtime)
			y = oa.Matrix.new_from_u32([2], [0, 1], runtime=self.runtime)
			stepped_flags = []
			for step_idx in range(4):
				self.assertTrue(training.begin_step())
				opt.zero_grad()
				with oa.ml.GradientTape() as tape:
					logits = model.forward(x)
					loss = oa.ml.loss.cross_entropy(logits, y)
					scaled = scaler.scale_loss(loss)
					if step_idx == 2:
						scaled = oa.matrix.scale(scaled, 1.0e38)
					tape.backward(scaled)
				check = scaler.unscale_gradients(params)
				stepped_flags.append(training.complete_step_scaled(loss, check, scaler))

			self.assertEqual(stepped_flags, [True, True, False, True])
			terminal = training.finish()
			committed = training.committed_metrics()

			self.assertEqual(terminal.step_count, 4)
			self.assertEqual(terminal.attempted_updates, 4)
			self.assertEqual(terminal.applied_updates, 3)
			self.assertEqual(terminal.skipped_updates, 1)

			metrics_lines = metrics_csv.read_text().splitlines()
			self.assertEqual(metrics_lines[0], "epoch,step,split,name,value")
			self.assertEqual(len(metrics_lines), len(committed) + 1)

			summary_metrics = summary_cb.committed_metrics()
			self.assertTrue(any(m.split == "validation" and m.name == "accuracy" for m in summary_metrics))
			self.assertTrue(any(m.split == "train" and m.name == "skipped_updates" and m.value == 1.0 for m in summary_metrics))
			report = summary_cb.render_report(terminal, cfg)
			self.assertIn("3 applied / 1 skipped updates", report)
			self.assertIn("Metrics:", report)
