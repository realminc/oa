"""Python callback environment adapter oracle.

A Python-authored vectorized integrator environment driven through
`oa.ml.CallbackEnvironment` must reproduce the host-computed reference
trace within FP32 tolerance. A discrete variant exercises the shared PPO
driver and checks that evaluation uses a fresh, independently seeded object.
"""

import math
import os
import unittest

import oa
import oa.matrix as matrix
from oa.ml import (
	CallbackEnvironment, CategoricalActorCritic, CategoricalActorCriticConfig,
	EnvironmentSpace, EnvironmentSpec, PpoTrainer, PpoTrainerConfig, Sgd,
)

LANES = 4
DT = 0.1


class IntegratorEnvironment:
	"""Continuous integrator: position += velocity * dt after
	velocity += force * dt. Never terminates inside the oracle
	horizon; reset_completed is a no-op because no lane can complete."""

	def __init__(self, runtime):
		self.state = matrix.full([LANES, 2], 0.0, runtime)
		self.reward = matrix.full([LANES], 1.0, runtime)
		self.done = oa.Matrix.new_from_u8([LANES], [0] * LANES, runtime)

	def observation(self):
		return self.state

	def record_reset(self, _seed):
		self.state = matrix.scale(self.state, 0.0)

	def record_step(self, action):
		previous = self.state
		# action is [lanes, 1]; velocity lives in column 1, position column 0.
		position = matrix.slice(previous, 1, 0, 1)
		velocity = matrix.slice(previous, 1, 1, 2)
		new_velocity = matrix.add(velocity, matrix.scale(action, DT))
		new_position = matrix.add(position, matrix.scale(new_velocity, DT))
		self.state = matrix.concat([new_position, new_velocity], 1)
		return (previous, self.state, self.reward, self.done, self.done)

	def record_reset_completed(self):
		return None


def host_trace(initial, actions, steps):
	"""Host reference: same integrator in plain floats."""
	positions = [row[0] for row in initial]
	velocities = [row[1] for row in initial]
	trace = []
	for step in range(steps):
		for lane in range(LANES):
			velocities[lane] += actions[step][lane] * DT
			positions[lane] += velocities[lane] * DT
		trace.append((list(positions), list(velocities)))
	return trace


class TestCallbackEnvironment(unittest.TestCase):
	def setUp(self):
		index = os.environ.get("OA_TEST_DEVICE_INDEX")
		if index is not None:
			self.runtime = oa.Runtime(device=int(index))
		else:
			try:
				self.runtime = oa.Runtime()
			except RuntimeError as error:
				self.skipTest(f"requires an admitted Vulkan runtime: {error}")

	def test_integrator_trace_matches_host_reference(self):
		runtime = self.runtime
		spec = EnvironmentSpec(
			EnvironmentSpace.continuous("observation", [2], "f32", -1e9, 1e9),
			EnvironmentSpace.continuous("action", [1], "f32", -2.0, 2.0),
			EnvironmentSpace.continuous("reward", [], "f32", -1e9, 1e9),
			EnvironmentSpace.binary("terminated", []),
			EnvironmentSpace.binary("truncated", []),
		)
		environment = IntegratorEnvironment(runtime)
		adapter = CallbackEnvironment(environment, runtime, spec, LANES)
		adapter.reset(1)
		initial = adapter.observation().read_f32()
		self.assertEqual(initial, [0.0] * LANES * 2)

		per_step_actions = [
			[0.5, -0.5, 1.0, -1.0],
			[0.5, -0.5, 1.0, -1.0],
			[-0.5, 0.5, -1.0, 1.0],
		]
		host_initial = [[0.0, 0.0] for _ in range(LANES)]
		reference = host_trace(host_initial, per_step_actions, 3)

		previous = initial
		for step, lane_actions in enumerate(per_step_actions):
			action = oa.Matrix.new_from_f32([LANES, 1], lane_actions, runtime=runtime)
			transition, next_observation, reward, terminated, truncated = adapter.step(action)
			observed = next_observation.read_f32()
			self.assertEqual(transition.read_f32(), previous)
			previous = observed
			expected_positions, expected_velocities = reference[step]
			for lane in range(LANES):
				self.assertAlmostEqual(observed[lane * 2], expected_positions[lane], places=5)
				self.assertAlmostEqual(observed[lane * 2 + 1], expected_velocities[lane], places=5)
			self.assertEqual(reward.read_f32(), [1.0] * LANES)
			self.assertEqual(terminated.read_u8(), [0] * LANES)
			self.assertEqual(truncated.read_u8(), [0] * LANES)
			self.assertEqual(adapter.observation().read_f32(), observed)
		adapter.close()


	def test_ppo_driver_uses_fresh_evaluation_environment(self):
		runtime = self.runtime
		spec = EnvironmentSpec(
			EnvironmentSpace.continuous("observation", [2], "f32", -1e9, 1e9),
			EnvironmentSpace.discrete("action", 2, "i32"),
			EnvironmentSpace.continuous("reward", [], "f32", -1e9, 1e9),
			EnvironmentSpace.binary("terminated", []),
			EnvironmentSpace.binary("truncated", []),
		)

		class DiscreteEnvironment(IntegratorEnvironment):
			def __init__(self):
				super().__init__(runtime)
				self.seeds = []
				self.steps = 0

			def record_reset(self, seed):
				self.seeds.append(seed)
				super().record_reset(seed)

			def record_step(self, action):
				self.steps += 1
				force = matrix.reshape(matrix.cast_i32_f32(action), [LANES, 1])
				return super().record_step(force)

		training_environment = DiscreteEnvironment()
		adapter = CallbackEnvironment(training_environment, runtime, spec, LANES)
		model = CategoricalActorCritic(CategoricalActorCriticConfig(2, 2, 8, 0), runtime)
		optimizer = Sgd(model.all_parameters(), learning_rate=0.01)
		ppo = PpoTrainer(model, optimizer, PpoTrainerConfig(1, 4, LANES, 1, [2]), runtime)
		evaluation_environments = []

		def make_evaluation_environment():
			environment = DiscreteEnvironment()
			evaluation_environments.append(environment)
			return environment

		report = ppo.drive(
			adapter, make_evaluation_environment, evaluation_horizon=3,
			training_seed=17, evaluation_seed=91,
		)
		self.assertTrue(ppo.is_done())
		self.assertEqual(report["rollouts_completed"], 1)
		self.assertEqual(report["transitions_collected"], 4 * LANES)
		self.assertEqual(len(report["rollout_losses"]), 1)
		self.assertTrue(math.isfinite(report["rollout_losses"][0]))
		self.assertEqual(training_environment.seeds, [17])
		self.assertEqual(training_environment.steps, 4)
		self.assertEqual(len(evaluation_environments), 1)
		self.assertEqual(evaluation_environments[0].seeds, [91])
		self.assertEqual(evaluation_environments[0].steps, 3)
		[(rollout, metrics)] = report["evaluations"]
		self.assertEqual(rollout, 1)
		self.assertEqual(metrics.transitions, 3 * LANES)
		adapter.close()


if __name__ == "__main__":
	unittest.main()
