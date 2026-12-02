"""Slice E Python GPU oracles: PrefetchDataLoader, TrainingSession loop
attachment & live parameters, and oa.ml.nn.Module / ScopedEval ownership,
mixed-mode restoration, persistent buffers, and RNG-exact checkpointing."""

import tempfile
import unittest

import oa
from oa.data import DataLoader, PrefetchDataLoader
from oa.ml import (
	AdamW,
	BatchNorm2d,
	CheckpointManager,
	CheckpointManagerConfig,
	Dropout,
	GradientTape,
	Linear,
	Module,
	Parameter,
	RunState,
	ScopedEval,
	Sequential,
	Sgd,
	Training,
	TrainingCommandDisposition,
	TrainingConfig,
	TrainingSession,
	TrainingSessionConfig,
	TrainingState,
	capture_rng_states,
	load_checkpoint,
	load_weights,
	loss,
	restore_rng_states,
	save_checkpoint,
	save_weights,
)


def _has_gpu() -> bool:
	try:
		oa.Runtime()
		return True
	except Exception:
		return False


@unittest.skipUnless(_has_gpu(), "Vulkan runtime required")
class PythonFacadePrefetchTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_prefetch_classification_matches_dataloader_and_seek(self) -> None:
		n = 14
		features = [float(i * 3 + j) * 0.1 for i in range(n) for j in range(3)]
		labels = [i % 2 for i in range(n)]
		x = oa.Matrix.new_from_f32([n, 3], features, runtime=self.runtime)

		sync_loader = DataLoader.classification(
			x, labels, batch_size=4, shuffle=True, seed=17, drop_last=False, runtime=self.runtime
		)
		prefetch_loader = PrefetchDataLoader.classification(
			x,
			labels,
			batch_size=4,
			shuffle=True,
			seed=17,
			drop_last=False,
			prefetch_batches=2,
			runtime=self.runtime,
		)
		self.assertEqual(len(sync_loader), len(prefetch_loader))
		self.assertEqual(prefetch_loader.current_batch(), 0)

		for epoch in (0, 1):
			sync_loader.reset_epoch(epoch)
			prefetch_loader.reset_epoch(epoch)
			self.assertEqual(prefetch_loader.current_batch(), 0)
			for idx in range(len(sync_loader)):
				sx, sy = sync_loader.next_batch()
				px, py = prefetch_loader.next_batch()
				self.assertEqual(prefetch_loader.current_batch(), idx + 1)
				self.assertEqual(px.shape, sx.shape)
				self.assertEqual(py.shape, sy.shape)
				self.assertEqual(px.read_f32(), sx.read_f32())
				self.assertEqual(py.read_u32(), sy.read_u32())
			self.assertIsNone(prefetch_loader.next_batch())

		# Mid-epoch seek reproduces the remaining batches of epoch 1 identically.
		sync_loader.seek(1, 2)
		prefetch_loader.seek(1, 2)
		self.assertEqual(prefetch_loader.current_batch(), 2)
		remaining_sync = []
		while True:
			b = sync_loader.next_batch()
			if b is None:
				break
			remaining_sync.append((b[0].read_f32(), b[1].read_u32()))
		remaining_prefetch = [(bx.read_f32(), by.read_u32()) for bx, by in prefetch_loader]
		self.assertEqual(remaining_prefetch, remaining_sync)

		with self.assertRaises(Exception):
			prefetch_loader.seek(1, len(prefetch_loader) + 1)

	def test_prefetch_from_host_and_matrices_in_training_fit_and_evaluate(self) -> None:
		n = 24
		x_vals = [(-1.0 if i % 2 == 0 else 1.0) + 0.05 * j for i in range(n) for j in range(4)]
		y_labels = [0 if i % 2 == 0 else 1 for i in range(n)]

		loader = PrefetchDataLoader.from_host(
			[n, 4],
			x_vals,
			y_labels,
			y_dtype="u32",
			batch_size=6,
			shuffle=True,
			seed=29,
			prefetch_batches=2,
			runtime=self.runtime,
		)
		eval_x = oa.Matrix.new_from_f32([n, 4], x_vals, runtime=self.runtime)
		eval_y = oa.Matrix.new_from_u32([n], y_labels, runtime=self.runtime)
		eval_loader = PrefetchDataLoader.from_matrices(
			eval_x,
			eval_y,
			batch_size=8,
			shuffle=False,
			prefetch_batches=2,
			runtime=self.runtime,
		)

		class Classifier(Module):
			def __init__(self, runtime: oa.Runtime) -> None:
				super().__init__()
				self.fc1 = Linear(4, 8, seed=3, runtime=runtime)
				self.fc2 = Linear(8, 2, seed=4, runtime=runtime)

			def forward(self, inp: oa.Matrix) -> oa.Matrix:
				return self.fc2(oa.ml.matrix.relu(self.fc1(inp)))

		model = Classifier(self.runtime)
		opt = AdamW(model.all_parameters(), learning_rate=0.05)
		trainer = Training(opt, runtime=self.runtime)
		history = trainer.fit(
			model,
			loader,
			loss.cross_entropy,
			epochs=3,
			categorical_accuracy=True,
			validation=lambda: Training.evaluate(
				model.forward, eval_loader, loss.cross_entropy, categorical_accuracy=True
			),
		)
		self.assertEqual(len(history.epochs), 3)
		self.assertEqual(history.snapshot.step_count, 12)
		self.assertLess(history.epochs[-1].loss, history.epochs[0].loss)
		self.assertIsNotNone(history.epochs[-1].validation)
		self.assertEqual(history.epochs[-1].validation.samples, n)

		# Also verify fit_with works directly over PrefetchDataLoader.
		reg_x = oa.Matrix.new_from_f32([8, 2], [float(i) * 0.1 for i in range(16)], runtime=self.runtime)
		reg_y = oa.Matrix.new_from_f32([8, 1], [float(i) * 0.2 for i in range(8)], runtime=self.runtime)
		reg_loader = PrefetchDataLoader.from_matrices(
			reg_x, reg_y, batch_size=4, prefetch_batches=2, runtime=self.runtime
		)
		reg_layer = Linear(2, 1, seed=5, runtime=self.runtime)
		reg_opt = Sgd(reg_layer.all_parameters(), learning_rate=0.05)
		reg_trainer = Training(reg_opt, runtime=self.runtime)
		reg_hist = reg_trainer.fit_with(
			reg_loader,
			lambda bx, by: loss.mse(reg_layer(bx), by),
			epochs=2,
		)
		self.assertEqual(reg_hist.snapshot.step_count, 4)


@unittest.skipUnless(_has_gpu(), "Vulkan runtime required")
class PythonFacadeSessionTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_attach_session_parameters_handlers_and_stop(self) -> None:
		layer = Linear(2, 2, seed=9, runtime=self.runtime)
		opt = Sgd(layer.all_parameters(), learning_rate=0.02)
		trainer = Training(opt, TrainingConfig(total_steps=10), runtime=self.runtime)
		session = TrainingSession(TrainingSessionConfig(command_capacity=32, result_capacity=64))

		events: list[str] = []
		state = {"clip": 1.0, "tag": "v1"}

		trainer.attach_session(
			session,
			checkpoint=lambda: events.append("checkpoint"),
			evaluate=lambda: events.append("evaluate"),
			rebuild=lambda payload: events.append(f"rebuild:{payload}"),
		)
		# Double attachment is rejected.
		with self.assertRaises(Exception):
			trainer.attach_session(TrainingSession())

		trainer.register_session_parameter(
			"grad_clip",
			lambda: state["clip"],
			setter=lambda v: state.__setitem__("clip", float(v)),
			kind="float",
			parameter_class="hot",
			minimum=0.1,
			maximum=5.0,
		)
		trainer.register_session_parameter(
			"run_tag",
			lambda: state["tag"],
			kind="str",
		)

		self.assertAlmostEqual(session.parameter("learning_rate"), 0.02, places=6)
		self.assertAlmostEqual(session.parameter("grad_clip"), 1.0, places=6)
		self.assertEqual(session.parameter("run_tag"), "v1")

		# Queue valid commands, an out-of-range parameter update, and an immutable write.
		seq_lr = session.set_parameter("learning_rate", 0.05)
		seq_clip_ok = session.set_parameter("grad_clip", 2.5)
		seq_clip_bad = session.set_parameter("grad_clip", 99.0)
		seq_imm_bad = session.set_parameter("run_tag", "v2")
		seq_ckpt = session.checkpoint()
		seq_eval = session.evaluate()

		x = oa.Matrix.new_from_f32([1, 2], [1.0, -1.0], runtime=self.runtime)
		target = oa.Matrix.new_from_f32([1, 2], [0.0, 0.0], runtime=self.runtime)

		def run_one_manual_step() -> bool:
			if not trainer.begin_step():
				return False
			with GradientTape() as tape:
				for param in layer.all_parameters():
					tape.watch(param)
				pred = layer(x)
				step_loss = loss.mse(pred, target)
				tape.backward(step_loss)
			trainer.complete_step(step_loss)
			return True

		self.assertTrue(run_one_manual_step())
		self.assertEqual(events, ["checkpoint", "evaluate"])
		self.assertAlmostEqual(state["clip"], 2.5, places=6)
		self.assertAlmostEqual(session.parameter("grad_clip"), 2.5, places=6)
		self.assertAlmostEqual(session.parameter("learning_rate"), 0.05, places=6)
		self.assertEqual(session.parameter("run_tag"), "v1")

		results = {r.sequence: r for r in session.take_results()}
		self.assertTrue(results[seq_lr].applied)
		self.assertTrue(results[seq_clip_ok].applied)
		self.assertTrue(results[seq_clip_bad].rejected)
		self.assertEqual(results[seq_clip_bad].disposition, TrainingCommandDisposition.Rejected)
		self.assertIsNotNone(results[seq_clip_bad].error_message)
		self.assertTrue(results[seq_imm_bad].rejected)
		self.assertTrue(results[seq_ckpt].applied)
		self.assertTrue(results[seq_eval].applied)
		self.assertEqual(session.take_results(), [])

		snap = session.current_snapshot()
		self.assertEqual(snap.step, 1)
		self.assertAlmostEqual(snap.learning_rate, 0.05, places=6)

		# Verify rebuild rejection while Running, then Stop cleanly halting the loop.
		seq_rebuild_running = session.request_rebuild("graph_v2")
		self.assertTrue(run_one_manual_step())
		after = session.results_after(seq_eval)
		self.assertEqual(len(after), 1)
		self.assertEqual(after[0].sequence, seq_rebuild_running)
		self.assertTrue(after[0].rejected)

		# Stop command halts before the next step begins.
		seq_stop = session.stop()
		self.assertFalse(run_one_manual_step())
		stop_results = session.results_after(seq_rebuild_running)
		self.assertEqual(len(stop_results), 1)
		self.assertEqual(stop_results[0].sequence, seq_stop)
		self.assertTrue(stop_results[0].applied)
		self.assertEqual(session.state(), TrainingState.Stopping)

		final = trainer.finish()
		self.assertEqual(final.step_count, 2)
		self.assertEqual(session.state(), TrainingState.Completed)


@unittest.skipUnless(_has_gpu(), "Vulkan runtime required")
class PythonFacadeModuleOwnershipTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_ownership_validation_cycle_and_duplicate_rejection(self) -> None:
		class Leaf(Module):
			def __init__(self, runtime: oa.Runtime) -> None:
				super().__init__()
				self.weight = Parameter(
					"weight", oa.Matrix.new_from_f32([2, 2], [1.0, 0.0, 0.0, 1.0], runtime=runtime)
				)
				self.register_buffer(
					"scale", oa.Matrix.new_from_f32([2], [1.0, 2.0], runtime=runtime), persistent=True
				)
				self.register_buffer(
					"scratch", oa.Matrix.new_from_f32([2], [0.0, 0.0], runtime=runtime), persistent=False
				)

			def forward(self, x: oa.Matrix) -> oa.Matrix:
				return oa.matrix.mat_mul_nt(x, self.weight.data())

		leaf = Leaf(self.runtime)

		# Invalid ASCII / dotted names rejected.
		with self.assertRaises(ValueError):
			leaf.register_parameter("bad.name", leaf.weight)
		with self.assertRaises(ValueError):
			leaf.register_parameter("1starts_with_digit", leaf.weight)
		with self.assertRaises(ValueError):
			leaf.register_buffer("", oa.Matrix.new_from_f32([2], [1.0, 1.0], runtime=self.runtime))

		# Unified namespace rejects collisions across params, buffers, children.
		with self.assertRaises(ValueError):
			leaf.register_buffer("weight", oa.Matrix.new_from_f32([2], [3.0, 4.0], runtime=self.runtime))
		with self.assertRaises(ValueError):
			leaf.register_module("scale", Linear(2, 2, seed=1, runtime=self.runtime))

		# Duplicate parameter handle rejected directly.
		with self.assertRaises(ValueError):
			leaf.register_parameter("dup_w", leaf.weight)

		# Duplicate semantic buffer rejected directly.
		with self.assertRaises(ValueError):
			leaf.register_buffer("dup_buf", leaf.scale)

		# Overwriting registered entries via attribute assignment is rejected; replace_buffer works.
		with self.assertRaises(ValueError):
			leaf.scale = oa.Matrix.new_from_f32([2], [5.0, 6.0], runtime=self.runtime)
		with self.assertRaises(ValueError):
			leaf.replace_buffer("scale", oa.Matrix.new_from_f32([3], [1.0, 2.0, 3.0], runtime=self.runtime))
		leaf.replace_buffer("scale", oa.Matrix.new_from_f32([2], [5.0, 6.0], runtime=self.runtime))
		self.assertEqual(leaf.scale.read_f32(), [5.0, 6.0])

		# Self-cycle and indirect cycle rejected.
		with self.assertRaises(ValueError):
			leaf.register_module("self_ref", leaf)

		parent = Module()
		parent.child = leaf
		with self.assertRaises(ValueError):
			leaf.register_module("back_to_parent", parent)

		# Shared parameter across two distinct sub-modules rejected during recursive traversal.
		class Holder(Module):
			def __init__(self, p: Parameter) -> None:
				super().__init__()
				self.p = p

		root = Module()
		root.a = Holder(leaf.weight)
		root.b = Holder(leaf.weight)
		with self.assertRaises(RuntimeError):
			root.all_named_parameters()

	def test_scoped_eval_restores_mixed_mode_tree_including_on_exception(self) -> None:
		class MixedNet(Module):
			def __init__(self, runtime: oa.Runtime) -> None:
				super().__init__()
				self.fc = Linear(4, 4, seed=7, runtime=runtime)
				self.bn = BatchNorm2d(2, runtime=runtime)
				self.active_drop = Dropout(0.5, seed=11)
				self.frozen_drop = Dropout(0.5, seed=13)
				self.seq = Sequential([Dropout(0.5, seed=17), Dropout(0.5, seed=19)])
				self.frozen_sub = Module()
				self.frozen_sub.inner_drop = Dropout(0.5, seed=23)

				# Intentionally freeze one leaf, one sequential child, and one subtree.
				self.frozen_drop.eval()
				self.seq.layers()[1].eval()
				self.frozen_sub.eval()

		net = MixedNet(self.runtime)
		self.assertTrue(net.is_training)
		self.assertTrue(net.bn.is_training)
		self.assertTrue(net.active_drop.is_training)
		self.assertFalse(net.frozen_drop.is_training)
		self.assertTrue(net.seq.layers()[0].is_training)
		self.assertFalse(net.seq.layers()[1].is_training)
		self.assertFalse(net.frozen_sub.is_training)
		self.assertFalse(net.frozen_sub.inner_drop.is_training)

		# Normal exit restores every node's exact prior mode.
		with net.scoped_eval():
			self.assertFalse(net.is_training)
			self.assertFalse(net.bn.is_training)
			self.assertFalse(net.active_drop.is_training)
			self.assertFalse(net.frozen_drop.is_training)
			self.assertFalse(net.seq.layers()[0].is_training)
			self.assertFalse(net.seq.layers()[1].is_training)
			self.assertFalse(net.frozen_sub.is_training)
			self.assertFalse(net.frozen_sub.inner_drop.is_training)

		self.assertTrue(net.is_training)
		self.assertTrue(net.bn.is_training)
		self.assertTrue(net.active_drop.is_training)
		self.assertFalse(net.frozen_drop.is_training)
		self.assertTrue(net.seq.layers()[0].is_training)
		self.assertFalse(net.seq.layers()[1].is_training)
		self.assertFalse(net.frozen_sub.is_training)
		self.assertFalse(net.frozen_sub.inner_drop.is_training)

		# Exception exit also restores exact mixed modes.
		with self.assertRaises(ZeroDivisionError):
			with ScopedEval(net):
				self.assertFalse(net.active_drop.is_training)
				raise ZeroDivisionError("boom")

		self.assertTrue(net.is_training)
		self.assertTrue(net.bn.is_training)
		self.assertTrue(net.active_drop.is_training)
		self.assertFalse(net.frozen_drop.is_training)
		self.assertTrue(net.seq.layers()[0].is_training)
		self.assertFalse(net.seq.layers()[1].is_training)
		self.assertFalse(net.frozen_sub.is_training)
		self.assertFalse(net.frozen_sub.inner_drop.is_training)

		# Child registered while parent is in eval mode inherits eval immediately.
		net.eval()
		late_drop = Dropout(0.5, seed=31)
		self.assertTrue(late_drop.is_training)
		net.late_drop = late_drop
		self.assertFalse(late_drop.is_training)

	def test_module_dotted_traversal_buffers_rng_and_checkpoint_roundtrip(self) -> None:
		class FullModel(Module):
			def __init__(self, runtime: oa.Runtime) -> None:
				super().__init__()
				self.z_drop = Dropout(0.25, seed=41)
				self.a_drop = Dropout(0.25, seed=43)
				self.bn = BatchNorm2d(2, runtime=runtime)
				self.fc = Linear(4, 2, seed=47, runtime=runtime)
				self.gain = Parameter(
					"gain", oa.Matrix.new_from_f32([2], [1.25, 0.75], runtime=runtime)
				)
				self.register_buffer(
					"ema_stat",
					oa.Matrix.new_from_f32([2], [3.5, -2.5], runtime=runtime),
					persistent=True,
				)
				self.register_buffer(
					"ephemeral",
					oa.Matrix.new_from_f32([2], [9.0, 9.0], runtime=runtime),
					persistent=False,
				)

			def forward(self, x: oa.Matrix) -> oa.Matrix:
				h = self.a_drop.forward(self.z_drop.forward(x))
				return self.fc(h)

		m1 = FullModel(self.runtime)
		# Verify exact dotted parameter and buffer paths in registration order.
		param_names = [name for name, _ in m1.all_named_parameters()]
		self.assertEqual(
			param_names,
			["gain", "bn.weight", "bn.bias", "fc.weight", "fc.bias"],
		)
		buf_names = [(name, p) for name, _, p in m1.all_named_buffers()]
		self.assertEqual(
			buf_names,
			[
				("ema_stat", True),
				("ephemeral", False),
				("bn.running_mean", True),
				("bn.running_variance", True),
			],
		)
		# RNG streams follow registration order (`z_drop` before `a_drop`), NOT alphabetical!
		rng_initial = capture_rng_states(m1)
		self.assertEqual([path for path, _ in rng_initial], ["z_drop.draw", "a_drop.draw"])

		# Advance BatchNorm2d running stats and Dropout RNG draws, and mutate persistent buffer.
		bn_in = oa.Matrix.new_from_f32([2, 2, 2, 2], [float(i + 1) for i in range(16)], runtime=self.runtime)
		_ = m1.bn.forward(bn_in)
		x = oa.Matrix.new_from_f32([3, 4], [float(i) * 0.1 for i in range(12)], runtime=self.runtime)
		_ = m1(x)
		m1.replace_buffer(
			"ema_stat", oa.Matrix.new_from_f32([2], [7.25, -4.5], runtime=self.runtime)
		)
		m1.replace_buffer(
			"ephemeral", oa.Matrix.new_from_f32([2], [42.0, 42.0], runtime=self.runtime)
		)
		rng_after = capture_rng_states(m1)
		self.assertEqual(rng_after, [("z_drop.draw", 1), ("a_drop.draw", 1)])
		saved_bn_mean = m1.bn.running_mean().read_f32()
		saved_bn_var = m1.bn.running_variance().read_f32()

		# Weights save/load round-trips parameters + persistent Python buffer + native BatchNorm2d buffers,
		# while leaving non-persistent buffers untouched.
		with tempfile.TemporaryDirectory() as tmpdir:
			wpath = f"{tmpdir}/model.oam"
			save_weights(wpath, m1)

			m2 = FullModel(self.runtime)
			# Ensure m2 starts with different stats before load.
			self.assertNotEqual(m2.ema_stat.read_f32(), [7.25, -4.5])
			self.assertNotEqual(m2.bn.running_mean().read_f32(), saved_bn_mean)
			m2.replace_buffer(
				"ephemeral", oa.Matrix.new_from_f32([2], [-1.0, -1.0], runtime=self.runtime)
			)

			load_weights(wpath, m2, runtime=self.runtime)
			self.assertEqual(m2.ema_stat.read_f32(), [7.25, -4.5])
			self.assertEqual(m2.ephemeral.read_f32(), [-1.0, -1.0])
			self.assertEqual(m2.bn.running_mean().read_f32(), saved_bn_mean)
			self.assertEqual(m2.bn.running_variance().read_f32(), saved_bn_var)
			for p1, p2 in zip(m1.all_parameters(), m2.all_parameters()):
				self.assertEqual(p1.data().read_f32(), p2.data().read_f32())

			# Full checkpoint + CheckpointManager + RNG state restore roundtrip.
			opt1 = AdamW(m1.all_parameters(), learning_rate=0.01)
			ckpt_path = f"{tmpdir}/ckpt.oam"
			save_checkpoint(ckpt_path, m1, opt1)

			m3 = FullModel(self.runtime)
			opt3 = AdamW(m3.all_parameters(), learning_rate=0.01)
			load_checkpoint(ckpt_path, m3, opt3, runtime=self.runtime)
			restore_rng_states(m3, rng_after)
			self.assertEqual(m3.ema_stat.read_f32(), [7.25, -4.5])
			self.assertEqual(m3.bn.running_mean().read_f32(), saved_bn_mean)
			self.assertEqual(capture_rng_states(m3), rng_after)
			# Next stochastic forward matches m1 bit-for-bit after RNG restore.
			self.assertEqual(m3(x).read_f32(), m1(x).read_f32())

			# Managed Training.fit with CheckpointManager persists buffers & RNG streams.
			mgr = CheckpointManager(
				CheckpointManagerConfig(directory=tmpdir, model_name="full_mod", max_keep=2),
				runtime=self.runtime,
			)
			opt_fit = AdamW(m3.all_parameters(), learning_rate=0.01)
			labels = oa.Matrix.new_from_u32([3], [0, 1, 0], runtime=self.runtime)
			trainer = Training(opt_fit, runtime=self.runtime)
			trainer.fit(
				m3,
				[(x, labels)],
				loss.cross_entropy,
				epochs=1,
				validation=lambda: Training.evaluate(
					m3.forward, [(x, labels)], loss.cross_entropy
				),
				checkpoint=mgr,
			)
			rs = mgr.load_latest_run_state()
			self.assertEqual([p for p, _ in rs.rng_states], ["z_drop.draw", "a_drop.draw"])

			m4 = FullModel(self.runtime)
			opt4 = AdamW(m4.all_parameters(), learning_rate=0.01)
			mgr.resume_latest_into(m4, opt4)
			self.assertEqual(m4.ema_stat.read_f32(), m3.ema_stat.read_f32())
			self.assertEqual(m4.bn.running_mean().read_f32(), m3.bn.running_mean().read_f32())


@unittest.skipUnless(_has_gpu(), "Vulkan runtime required")
class PythonFacadePrecisionAndCaptureTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls) -> None:
		cls.runtime = oa.Runtime()

	def test_precision_scope_and_managed_f16_fit(self) -> None:
		from oa.ml import (
			GradScaler,
			PrecisionPolicy,
			StoragePrecision,
		)

		cur = PrecisionPolicy.current(self.runtime)
		self.assertEqual(cur.activation_storage, StoragePrecision.F32)
		self.assertTrue(cur.is_exact)
		self.assertFalse(cur.scaler_required)

		try:
			f16_eff = PrecisionPolicy.f16_storage().resolve(self.runtime)
		except Exception:
			with self.assertRaises(Exception):
				PrecisionPolicy.f16_storage().enter(self.runtime)
			return

		self.assertEqual(f16_eff.activation_storage, StoragePrecision.F16)
		self.assertEqual(f16_eff.accumulation, StoragePrecision.F32)
		self.assertEqual(f16_eff.optimizer_state, StoragePrecision.F32)
		self.assertTrue(f16_eff.scaler_required)
		self.assertTrue(f16_eff.is_exact)

		# Scoped override + nested restore + exit restore.
		other_rt = oa.Runtime()
		with PrecisionPolicy.f16_storage().enter(self.runtime) as scope:
			self.assertEqual(scope.effective, f16_eff)
			self.assertEqual(
				PrecisionPolicy.current(self.runtime).activation_storage,
				StoragePrecision.F16,
			)
			self.assertEqual(
				PrecisionPolicy.current(other_rt).activation_storage,
				StoragePrecision.F32,
			)
			with PrecisionPolicy.f32().enter(self.runtime):
				self.assertEqual(
					PrecisionPolicy.current(self.runtime).activation_storage,
					StoragePrecision.F32,
				)
			self.assertEqual(
				PrecisionPolicy.current(self.runtime).activation_storage,
				StoragePrecision.F16,
			)
		self.assertEqual(
			PrecisionPolicy.current(self.runtime).activation_storage,
			StoragePrecision.F32,
		)

		# Managed fit fails closed when F16 is requested without GradScaler.
		x = oa.Matrix.new_from_f32(
			[4, 4],
			[1.0, 0.2, -0.5, 0.3, -0.8, 0.9, 0.1, -0.4, 0.5, -0.6, 0.7, 0.2, -0.3, -0.4, 0.8, 0.6],
			runtime=self.runtime,
		)
		y = oa.Matrix.new_from_f32(
			[4, 2],
			[0.4, -0.2, -0.5, 0.7, 0.6, 0.1, -0.1, 0.8],
			runtime=self.runtime,
		)
		layer = Linear(4, 2, seed=17, runtime=self.runtime)
		opt_fail = AdamW(layer.all_parameters(), learning_rate=0.01)
		trainer_fail = Training(opt_fail, runtime=self.runtime)
		with self.assertRaises(Exception):
			trainer_fail.fit(
				layer,
				[(x, y)],
				loss.mse,
				epochs=1,
				precision=PrecisionPolicy.f16_storage(),
			)
		self.assertEqual(
			PrecisionPolicy.current(self.runtime).activation_storage,
			StoragePrecision.F32,
		)

		# Managed fit succeeds with GradScaler, reports precision & eligibility, restores F32.
		scaler = GradScaler(init_scale=1024.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2)
		opt_ok = AdamW(layer.all_parameters(), learning_rate=0.01)
		trainer_ok = Training(opt_ok, runtime=self.runtime)
		history = trainer_ok.fit(
			layer,
			[(x, y)],
			loss.mse,
			epochs=2,
			precision=PrecisionPolicy.f16_storage(),
			scaler=scaler,
		)
		self.assertEqual(
			PrecisionPolicy.current(self.runtime).activation_storage,
			StoragePrecision.F32,
		)
		self.assertEqual(history.precision.activation_storage, StoragePrecision.F16)
		self.assertTrue(history.precision.scaler_required)
		self.assertFalse(history.capture_eligibility.is_eligible)
		self.assertEqual(history.capture_eligibility.state, "ineligible")
		self.assertIsNotNone(history.capture_eligibility.reason)
		self.assertEqual(history.snapshot.applied_updates, 2)
		self.assertAlmostEqual(scaler.scale, 2048.0, places=3)

	def test_capture_eligibility_states(self) -> None:
		layer = Linear(2, 2, seed=23, runtime=self.runtime)
		x = oa.Matrix.new_from_f32([2, 2], [1.0, -0.5, 0.3, 0.7], runtime=self.runtime)
		y = oa.Matrix.new_from_f32([2, 2], [0.2, 0.4, -0.1, 0.5], runtime=self.runtime)

		# SGD -> ineligible (AdamW required).
		sgd = Sgd(layer.all_parameters(), learning_rate=0.01)
		sgd_trainer = Training(sgd, runtime=self.runtime)
		e_sgd = sgd_trainer.capture_eligibility()
		self.assertFalse(e_sgd.is_eligible)
		self.assertFalse(e_sgd.is_active)
		self.assertEqual(e_sgd.state, "ineligible")
		self.assertIn("AdamW", e_sgd.reason or "")

		# AdamW automatic step: eligible -> eligible (warm-up) -> active (captured).
		opt = AdamW(layer.all_parameters(), learning_rate=0.01)
		trainer = Training(opt, TrainingConfig(total_steps=3, batch_size=2), runtime=self.runtime)
		e0 = trainer.capture_eligibility()
		self.assertTrue(e0.is_eligible)
		self.assertFalse(e0.is_active)
		self.assertEqual(e0.state, "eligible")
		self.assertIsNone(e0.reason)

		def record(pair):
			xb, yb = pair
			with GradientTape() as tape:
				for param in layer.all_parameters():
					tape.watch(param)
				l = loss.mse(layer(xb), yb)
				tape.backward(l)
			return l

		self.assertTrue(trainer.step(lambda: (x, y), record))
		self.assertEqual(trainer.capture_eligibility().state, "eligible")
		self.assertTrue(trainer.step(lambda: (x, y), record))
		e2 = trainer.capture_eligibility()
		self.assertTrue(e2.is_eligible)
		self.assertTrue(e2.is_active)
		self.assertEqual(e2.state, "active")
		trainer.finish()


if __name__ == "__main__":
	unittest.main()
