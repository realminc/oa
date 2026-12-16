from __future__ import annotations

import copy
import importlib.util
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
GENERATOR_PATH = ROOT / "tool/gen/fn/generate.py"
import sys
sys.path.insert(0, str(ROOT / "tool/gen/fn"))
import oafn.ml as oa_ml
import oafn.schema as oa_schema
import oafn.util as oa_util



class MlSchemaTests(unittest.TestCase):
	def setUp(self) -> None:
		self.path = ROOT / "tool/gen/fn/schema/ml/ml_training.json"
		self.schema, self.digest = oa_schema.load_schema("ml", self.path)

	def validate_copy(self, schema: dict) -> None:
		with tempfile.TemporaryDirectory() as directory:
			path = Path(directory) / "ml_training.json"
			path.write_text(json.dumps(schema))
			oa_schema.load_schema("ml", path)

	def test_checked_in_ml_schema_is_complete(self) -> None:
		self.assertEqual(len(self.digest), 64)
		self.assertEqual(self.schema["retired_stable_ids"], [39, 115, 404, 405, 406, 407, 652])
		self.assertEqual(
			[operation["name"] for operation in self.schema["operations"]],
			[
				"ppo_clipped_policy",
				"ppo_clipped_policy_backward",
				"linear",
				"linear_residual",
				"linear_residual_act",
				"linear_residual_norm",
				"linear_act",
				"linear_gated_act",
				"linear_triple",
				"linear_backward",
				"linear_parameter_backward",
				"linear_backward_prologue",
				"linear_backward_norm",
				"linear_backward_bmm_chain",
				"linear_backward_norm_add",
				"cross_entropy",
				"cross_entropy_sum",
				"sum_scale",
				"cross_entropy_backward",
				"masked_cross_entropy",
				"masked_cross_entropy_backward",
				"smooth_l1",
				"smooth_l1_backward",
				"smooth_l1_mean",
				"mse",
				"mse_backward",
				"l1",
				"l1_backward",
				"bce",
				"bce_backward",
				"sgd",
				"clip_grad_norm",
				"clip_grad_norm_scale",
				"sgd_momentum",
				"adam",
				"muon",
				"muon_vector",
				"muon_normalize",
				"muon_matmul_axpby",
				"muon_linear_combination",
				"muon_transpose",
				"muon_apply",
				"adamw",
				"adamw_graph_advance",
				"adamw_graph",
				"adamw_gated_graph_advance",
				"adamw_gated_graph",
				"grad_scaler_advance",
				"embedding",
				"embedding_backward",
				"channel_norm",
				"channel_norm_backward",
				"channel_norm_relu",
				"channel_norm_relu_backward",
				"embedding_u8",
				"embedding_backward_u8",
				"embedding_pair",
				"embedding_pair_norm",
				"embedding_backward_sum",
				"rnn_scan",
				"rnn_scan_backward",
				"layer_norm",
				"residual_layer_norm",
				"layer_norm_backward",
				"layer_norm_backward_sum",
				"sum_axis_pair",
				"sum_axis_scale",
				"rms_norm",
				"rms_norm_backward",
				"gelu",
				"gelu_backward",
				"silu",
				"silu_backward",
				"relu",
				"relu_backward",
				"tanh",
				"tanh_backward",
				"sigmoid",
				"sigmoid_backward",
				"leaky_relu",
				"leaky_relu_backward",
				"elu",
				"elu_backward",
				"mish",
				"mish_backward",
				"softplus",
				"softplus_backward",
				"qkv_projection_bias",
				"swiglu",
				"swiglu_backward",
				"gate_up_swiglu_bias",
				"adamw_many4",
				"adamw_many4_graph",
				"rope",
				"rope_backward",
				"avg_pool_2d",
				"avg_pool_2d_backward",
				"max_pool_2d",
				"max_pool_2d_backward",
				"max_pool_2d_relu_backward",
				"adaptive_avg_pool_2d",
				"adaptive_avg_pool_2d_backward",
				"max_pool_1d",
				"max_pool_1d_backward",
				"adaptive_max_pool_1d",
				"adaptive_max_pool_1d_backward",
				"batch_norm_2d",
				"batch_norm_2d_with_stats",
				"batch_norm_2d_running_update",
				"batch_norm_2d_backward",
				"batch_norm_2d_input_backward",
				"upsample_2d",
				"upsample_2d_bilinear",
				"upsample_2d_backward",
				"upsample_2d_bilinear_backward",
				"conv_2d",
				"conv_2d_relu",
				"conv_2d_backward",
				"conv_2d_parameter_backward",
				"conv_3d",
				"conv_3d_backward",
				"conv_3d_parameter_backward",
				"unfold",
				"fold",
				"conv_1d",
				"conv_1d_bias_add",
				"conv_1d_layout_transpose",
				"conv_1d_bias_layout_transpose",
				"conv_1d_bias_layout_transpose_relu",
				"conv_1d_bias_layout_transpose_residual_relu",
				"conv_1d_bias_layout_transpose_norm",
				"conv_1d_bias_layout_transpose_norm_relu",
				"conv_1d_bias_copy",
				"conv_1d_backward",
				"conv_1d_parameter_backward",
				"conv_1d_transpose",
				"conv_1d_transpose_backward",
				"conv_2d_transpose",
				"conv_2d_transpose_bias_add",
				"conv_2d_transpose_backward",
				"conv_2d_transpose_parameter_backward",
				"gru_scan",
				"gru_scan_backward",
				"gru_cell",
				"gru_cell_backward",
				"lstm_scan",
				"lstm_scan_backward",
				"lstm_cell",
				"lstm_cell_backward",
				"rnn_cell",
				"rnn_cell_backward",
				"bmm",
				"bmm_tiled_16",
				"bmm_nt",
				"bmm_nt_tiled_16",
				"bmm_tn",
				"bmm_tn_tiled_16",
				"split_heads",
				"merge_heads",
				"softmax_scaled_masked",
				"softmax_scaled_masked_n32",
				"softmax_scaled_masked_backward",
				"scaled_dot_product_attention",
				"sdpa_softmax_n32",
				"flash_attention_causal",
				"scaled_dot_product_attention_backward",
				"flash_attention_causal_backward_kv",
				"moe_route_weights",
				"moe_route_weights_backward",
				"moe_gather",
				"moe_gather_backward",
				"moe_combine",
				"moe_combine_backward",
				"grouped_linear_m",
				"grouped_linear_m_backward",
				"grouped_linear_m_parameter_backward",
				"silu_mul",
				"silu_mul_backward",
				"grouped_gemm_m",
				"grouped_gemm_m_backward",
				"grouped_gemm_m_parameter_backward",
				"linear_match",
				"euler_step",
				"masked_mse",
				"masked_mse_backward",
				"gae",
				"append",
				"reset",
				"append_batch",
				"sample",
				"dqn_target",
				"sac_target",
				"rms_norm_gated",
				"rms_norm_gated_backward",
				"mamba3_preprocess",
				"mamba3_preprocess_backward",
				"mamba3_preprocess_backward_reduce",
				"mamba3_siso",
				"mamba3_siso_backward",
				"mamba3_siso_step",
				"mamba3_siso_backward_state",
				"mamba3_siso_backward_reverse_p16",
				"mamba3_siso_backward_finalize",
				"mamba3_siso_backward_reduce",
				"mamba3_siso_backward_group_reduce",
				"mamba3_mimo",
				"mamba3_mimo_backward",
				"mamba3_mimo_step",
				"mamba3_mimo_backward_prepare",
				"mamba3_mimo_backward_post",
				"mamba3_mimo_backward_rotate",
				"mamba3_mimo_backward_reduce",
				"mamba3_siso_backward_generic",
				"mamba3_siso_backward_generic_reduce",
				"mamba3_siso_chunk_summary",
				"mamba3_siso_chunk_prefix",
				"mamba3_siso_chunk_dpre",
				"mamba3_siso_chunk_backward_summary",
				"mamba3_siso_chunk_backward_prefix",
				"mamba3_siso_chunk_backward",
				"mamba3_siso_chunk_finalize",
				"mamba3_siso_chunk_reduce",
				"vq_assign",
				"vq_lookup",
				"vq_ema_update",
				"vq_ema_update_inplace",
				"trading_reset",
				"trading_step",
				"causal_linear_attention",
				"causal_linear_attention_backward",
				"causal_linear_attention_backward_kv",
				"minibatch",
				"minibatch_cursor",
				"training_accumulate",
				"append_cursor",
				"trading_reset_cursor",
				"trading_step_cursor",
				"sample_categorical_cursor",
				"trading_cursor_advance",
				"next_observation_append",
				"compute_scale_q4",
				"quantize_q4",
				"dequantize_q4",
				"compute_scale_q8",
				"quantize_q8",
				"dequantize_q8",
				"matmul_nt_q4",
				"matmul_nt_q8",
				"moe_router_select",
				"linear_concat",
				"small_causal_sdpa",
				"grouped_linear_m_act",
				"grouped_backward_prologue",
				"max_pool_3d",
				"max_pool_3d_backward",
				"avg_pool_3d",
				"avg_pool_3d_backward",
				"adaptive_max_pool_2d",
				"adaptive_max_pool_2d_backward",
				"adaptive_max_pool_3d",
				"adaptive_max_pool_3d_backward",
				"adaptive_avg_pool_3d",
				"adaptive_avg_pool_3d_backward",
				"max_unpool_1d",
				"max_unpool_1d_backward",
				"max_unpool_2d",
				"max_unpool_2d_backward",
				"conv_3d_transpose",
				"conv_3d_transpose_backward",
				"conv_3d_transpose_parameter_backward",
				"ctc",
				"ctc_backward",
				"topk_accuracy_count",
			],
		)
		covered = {
			operation
			for record in self.schema["port_provenance"]
			for operation in record["operations"]
		}
		self.assertEqual(
			covered,
			{
				operation["name"]
				for family in ("operations", "composite_contracts")
				for operation in self.schema.get(family, [])
			},
		)

	def test_lunar_lander_core_ids_remain_retired_after_sdk_move(self) -> None:
		operations = {operation["name"] for operation in self.schema["operations"]}
		for name, stable_id in (("lunar_lander_reset", 406), ("lunar_lander_step", 407)):
			self.assertNotIn(name, operations)
			self.assertIn(stable_id, self.schema["retired_stable_ids"])
		# Numerical vector/reset coverage moved with the SDK-owned environment.
		sibling = ROOT.parent / "oasdk-dev/test/rs/sdk/ml/test_lunar_lander.rs"
		if not sibling.is_file():
			self.skipTest("oasdk-dev sibling checkout not present")

	def test_channel_norm_preserves_fused_donor_family(self) -> None:
		operations = {
			operation["name"]: operation for operation in self.schema["operations"]
		}
		self.assertEqual(
			[
				operations[name]["stable_id"]
				for name in (
					"channel_norm",
					"channel_norm_backward",
					"channel_norm_relu",
					"channel_norm_relu_backward",
				)
			],
			[443, 444, 445, 446],
		)
		self.assertEqual(
			operations["channel_norm"]["differentiation"],
			"channel_norm_backward",
		)
		self.assertEqual(
			operations["channel_norm_relu"]["differentiation"],
			"channel_norm_relu_backward",
		)
		self.assertEqual(
			operations["channel_norm_backward"]["contract"]["output_kinds"],
			["matrix", "matrix", "matrix"],
		)
		provenance = next(
			record
			for record in self.schema["port_provenance"]
			if record["family"] == "channel_norm"
		)
		self.assertEqual(provenance["classification"], "mechanical_adaptation")

	def test_ml_schema_rejects_duplicate_stable_identity(self) -> None:
		schema = copy.deepcopy(self.schema)
		schema["operations"][1]["stable_id"] = schema["operations"][0]["stable_id"]
		with self.assertRaisesRegex(oa_util.SchemaError, "duplicate"):
			self.validate_copy(schema)

	def test_avg_pool_2d_preserves_the_donor_contract(self) -> None:
		forward = next(
			operation
			for operation in self.schema["operations"]
			if operation["name"] == "avg_pool_2d"
		)
		backward = next(
			operation
			for operation in self.schema["operations"]
			if operation["name"] == "avg_pool_2d_backward"
		)
		self.assertEqual((forward["stable_id"], backward["stable_id"]), (272, 273))
		self.assertEqual(forward["differentiation"], "avg_pool_2d_backward")
		self.assertEqual(forward["autograd"]["mode"], "generated")
		self.assertEqual(forward["autograd"]["family"], "matrix/pool")
		self.assertEqual(forward["workgroup_size"], [16, 16, 1])
		self.assertEqual(backward["workgroup_size"], [16, 16, 1])
		self.assertEqual(
			forward["source"],
			"src/slang/ml/nn/pooling/avg_pool_2d.slang",
		)
		self.assertEqual(
			backward["source"],
			"src/slang/ml/nn/pooling/avg_pool_2d_backward.slang",
		)

	def test_max_pool_2d_uses_exact_u32_argmax_storage(self) -> None:
		forward = next(
			operation
			for operation in self.schema["operations"]
			if operation["name"] == "max_pool_2d"
		)
		backward = next(
			operation
			for operation in self.schema["operations"]
			if operation["name"] == "max_pool_2d_backward"
		)
		self.assertEqual((forward["stable_id"], backward["stable_id"]), (274, 275))
		self.assertEqual(forward["contract"]["output_kinds"], ["matrix", "matrix"])
		self.assertEqual(forward["contract"]["dtype_rule"], "f32_with_u32_indices")
		self.assertEqual(backward["contract"]["dtype_rule"], "f32_with_u32_indices")

	def test_adaptive_avg_pool_2d_records_the_donor_correction(self) -> None:
		forward = next(
			operation
			for operation in self.schema["operations"]
			if operation["name"] == "adaptive_avg_pool_2d"
		)
		self.assertEqual(forward["stable_id"], 276)
		self.assertEqual(forward["differentiation"], "adaptive_avg_pool_2d_backward")
		provenance = next(
			record
			for record in self.schema["port_provenance"]
			if record["family"] == "adaptive_avg_pool_2d"
		)
		self.assertEqual(provenance["classification"], "replacement")
		self.assertIn("both spatial axes from height", provenance["reason"])

	def test_batch_norm_2d_records_numerical_and_eval_corrections(self) -> None:
		operations = {
			operation["name"]: operation for operation in self.schema["operations"]
		}
		self.assertEqual(
			[operations[name]["stable_id"] for name in (
				"batch_norm_2d",
				"batch_norm_2d_with_stats",
				"batch_norm_2d_running_update",
				"batch_norm_2d_backward",
				"batch_norm_2d_input_backward",
			)],
			[278, 279, 280, 281, 282],
		)
		self.assertEqual(
			operations["batch_norm_2d"]["differentiation"],
			"batch_norm_2d_backward",
		)
		self.assertTrue(operations["batch_norm_2d_input_backward"]["lowering_only"])
		provenance = next(
			record
			for record in self.schema["port_provenance"]
			if record["family"] == "batch_norm_2d"
		)
		self.assertEqual(provenance["classification"], "replacement")
		self.assertIn("centered variance", provenance["reason"])
		self.assertIn("inference mode", provenance["reason"])

	def test_upsample_2d_variants_share_semantic_operations(self) -> None:
		operations = {
			operation["name"]: operation for operation in self.schema["operations"]
		}
		self.assertEqual(
			[operations[name]["stable_id"] for name in (
				"upsample_2d",
				"upsample_2d_bilinear",
				"upsample_2d_backward",
				"upsample_2d_bilinear_backward",
			)],
			[283, 284, 285, 286],
		)
		self.assertEqual(
			operations["upsample_2d_bilinear"]["semantic_operation"],
			"upsample_2d",
		)
		self.assertEqual(
			operations["upsample_2d_bilinear_backward"]["semantic_operation"],
			"upsample_2d_backward",
		)
		provenance = next(
			record
			for record in self.schema["port_provenance"]
			if record["family"] == "upsample_2d"
		)
		self.assertIn("deterministic gather", provenance["reason"])

	def test_conv_2d_uses_one_split_semantic_adjoint(self) -> None:
		operations = {
			operation["name"]: operation for operation in self.schema["operations"]
		}
		self.assertEqual(
			[operations[name]["stable_id"] for name in (
				"conv_2d", "conv_2d_backward", "conv_2d_parameter_backward"
			)],
			[287, 288, 289],
		)
		self.assertEqual(operations["conv_2d"]["differentiation"], "conv_2d_backward")
		self.assertTrue(operations["conv_2d_parameter_backward"]["lowering_only"])
		self.assertEqual(
			operations["conv_2d_parameter_backward"]["semantic_operation"],
			"conv_2d_backward",
		)
		provenance = next(
			record
			for record in self.schema["port_provenance"]
			if record["family"] == "conv_2d"
		)
		self.assertIn("invalid bias identifiers", provenance["reason"])

	def test_conv_1d_preserves_the_im2col_gemm_lowering(self) -> None:
		operations = {
			operation["name"]: operation for operation in self.schema["operations"]
		}
		self.assertEqual(
			[operations[name]["stable_id"] for name in (
				"conv_1d",
				"conv_1d_bias_add",
				"conv_1d_layout_transpose",
				"conv_1d_backward",
				"conv_1d_parameter_backward",
			)],
			[290, 291, 292, 293, 294],
		)
		self.assertEqual(operations["conv_1d"]["differentiation"], "conv_1d_backward")
		for name in ("conv_1d_bias_add", "conv_1d_layout_transpose"):
			self.assertEqual(operations[name]["semantic_operation"], "conv_1d")
		self.assertEqual(
			operations["conv_1d_parameter_backward"]["semantic_operation"],
			"conv_1d_backward",
		)
		provenance = next(
			record
			for record in self.schema["port_provenance"]
			if record["family"] == "conv_1d"
		)
		self.assertIn("64x64x16 tiled MatmulNt", provenance["reason"])

	def test_conv_1d_transpose_reuses_the_conv_1d_adjoint_and_gemm(self) -> None:
		operations = {
			operation["name"]: operation for operation in self.schema["operations"]
		}
		self.assertEqual(
			[
				operations["conv_1d_transpose"]["stable_id"],
				operations["conv_1d_transpose_backward"]["stable_id"],
			],
			[295, 296],
		)
		self.assertEqual(
			operations["conv_1d_transpose"]["differentiation"],
			"conv_1d_transpose_backward",
		)
		provenance = next(
			record
			for record in self.schema["port_provenance"]
			if record["family"] == "conv_1d_transpose"
		)
		self.assertIn("64x64x16 tiled MatmulNt", provenance["reason"])
		self.assertIn("rather than introducing a second", provenance["reason"])

	def test_conv_2d_transpose_preserves_data_adjoint_and_bias_lowering(self) -> None:
		operations = {
			operation["name"]: operation for operation in self.schema["operations"]
		}
		self.assertEqual(
			[operations[name]["stable_id"] for name in (
				"conv_2d_transpose",
				"conv_2d_transpose_bias_add",
				"conv_2d_transpose_backward",
				"conv_2d_transpose_parameter_backward",
			)],
			[305, 306, 307, 308],
		)
		self.assertEqual(
			operations["conv_2d_transpose"]["differentiation"],
			"conv_2d_transpose_backward",
		)
		self.assertEqual(
			operations["conv_2d_transpose_bias_add"]["semantic_operation"],
			"conv_2d_transpose",
		)
		self.assertEqual(
			operations["conv_2d_transpose_parameter_backward"]["semantic_operation"],
			"conv_2d_transpose_backward",
		)
		provenance = next(
			record
			for record in self.schema["port_provenance"]
			if record["family"] == "conv_2d_transpose"
		)
		self.assertIn("unsigned coordinate underflow", provenance["reason"])

	def test_ml_schema_rejects_reuse_of_retired_stable_identity(self) -> None:
		schema = copy.deepcopy(self.schema)
		schema["operations"][0]["stable_id"] = 115
		with self.assertRaisesRegex(oa_util.SchemaError, "duplicate"):
			self.validate_copy(schema)

	def test_gru_scan_preserves_the_donor_dispatch_collapse(self) -> None:
		operations = {
			operation["name"]: operation for operation in self.schema["operations"]
		}
		self.assertEqual(
			[
				operations["gru_scan"]["stable_id"],
				operations["gru_scan_backward"]["stable_id"],
			],
			[311, 312],
		)
		self.assertEqual(
			operations["gru_scan"]["differentiation"],
			"gru_scan_backward",
		)
		self.assertEqual(
			operations["gru_scan"]["autograd"],
			{"mode": "manual", "family": "matrix/gru"},
		)
		provenance = next(
			record
			for record in self.schema["port_provenance"]
			if record["family"] == "gru"
		)
		self.assertIn("one-dispatch BPTT", provenance["reason"])
		self.assertIn("canonical Linear", provenance["reason"])
		self.assertEqual(
			[
				operations["gru_cell"]["stable_id"],
				operations["gru_cell_backward"]["stable_id"],
			],
			[313, 314],
		)
		self.assertEqual(
			operations["gru_cell"]["differentiation"],
			"gru_cell_backward",
		)

	def test_rnn_scan_preserves_the_donor_dispatch_collapse(self) -> None:
		operations = {
			operation["name"]: operation for operation in self.schema["operations"]
		}
		self.assertEqual(
			[
				operations["rnn_scan"]["stable_id"],
				operations["rnn_scan_backward"]["stable_id"],
				operations["rnn_cell"]["stable_id"],
				operations["rnn_cell_backward"]["stable_id"],
			],
			[29, 30, 315, 316],
		)
		self.assertEqual(
			operations["rnn_scan"]["differentiation"],
			"rnn_scan_backward",
		)
		self.assertEqual(
			operations["rnn_scan"]["autograd"],
			{"mode": "manual", "family": "matrix/rnn"},
		)
		self.assertEqual(
			operations["rnn_cell"]["differentiation"],
			"rnn_cell_backward",
		)
		provenance = next(
			record
			for record in self.schema["port_provenance"]
			if record["family"] == "rnn"
		)
		self.assertEqual(provenance["classification"], "mechanical_adaptation")
		self.assertIn("one-dispatch BPTT", provenance["reason"])
		self.assertIn("canonical Linear", provenance["reason"])

	def test_bmm_family_preserves_semantics_and_private_provider_rows(self) -> None:
		operations = {
			operation["name"]: operation for operation in self.schema["operations"]
		}
		for semantic, generic_id, tiled_id in [
			("bmm", 317, 318),
			("bmm_nt", 319, 320),
			("bmm_tn", 321, 322),
		]:
			tiled = operations[f"{semantic}_tiled_16"]
			self.assertEqual(operations[semantic]["stable_id"], generic_id)
			self.assertEqual(operations[semantic]["differentiation"], "reverse")
			self.assertEqual(
				operations[semantic]["autograd"],
				{"mode": "manual", "family": "matrix/attention"},
			)
			self.assertEqual(tiled["stable_id"], tiled_id)
			self.assertTrue(tiled["lowering_only"])
			self.assertEqual(tiled["semantic_operation"], semantic)
			self.assertEqual(tiled["variant"], "tiled_16")
			self.assertEqual(
				tiled["physical_write"]["writes"][0]["extent"],
				"tile_16x16",
			)
		provenance = next(
			record
			for record in self.schema["port_provenance"]
			if record["family"] == "batched_matrix_multiply"
		)
		self.assertEqual(provenance["classification"], "mechanical_adaptation")
		self.assertIn("threshold", provenance["reason"])

	def test_head_transforms_preserve_the_donor_inverse_pair(self) -> None:
		operations = {
			operation["name"]: operation for operation in self.schema["operations"]
		}
		self.assertEqual(operations["split_heads"]["stable_id"], 323)
		self.assertEqual(operations["merge_heads"]["stable_id"], 324)
		for name in ["split_heads", "merge_heads"]:
			self.assertEqual(operations[name]["differentiation"], "reverse")
			self.assertEqual(
				operations[name]["autograd"],
				{"mode": "manual", "family": "matrix/attention"},
			)
		provenance = next(
			record
			for record in self.schema["port_provenance"]
			if record["family"] == "attention_head_transform"
		)
		self.assertIn("zero-copy differentiable reshape", provenance["reason"])

	def test_scaled_masked_softmax_preserves_private_narrow_routing(self) -> None:
		operations = {
			operation["name"]: operation for operation in self.schema["operations"]
		}
		self.assertEqual(operations["softmax_scaled_masked"]["stable_id"], 325)
		self.assertEqual(
			operations["softmax_scaled_masked"]["differentiation"],
			"softmax_scaled_masked_backward",
		)
		narrow = operations["softmax_scaled_masked_n32"]
		self.assertEqual(narrow["stable_id"], 326)
		self.assertTrue(narrow["lowering_only"])
		self.assertEqual(narrow["semantic_operation"], "softmax_scaled_masked")
		self.assertEqual(
			operations["softmax_scaled_masked_backward"]["stable_id"],
			327,
		)
		provenance = next(
			record
			for record in self.schema["port_provenance"]
			if record["family"] == "scaled_masked_softmax"
		)
		self.assertIn("detached mask", provenance["reason"])

	def test_standard_sdpa_preserves_optional_mask_and_saved_state(self) -> None:
		operations = {
			operation["name"]: operation for operation in self.schema["operations"]
		}
		operation = operations["scaled_dot_product_attention"]
		self.assertEqual(operation["stable_id"], 328)
		self.assertEqual(operation["contract"]["optional_inputs"], [3])
		self.assertEqual(operation["contract"]["output_kinds"], ["matrix", "matrix"])
		self.assertEqual(operation["differentiation"], "reverse")
		narrow = operations["sdpa_softmax_n32"]
		self.assertEqual(narrow["stable_id"], 329)
		self.assertTrue(narrow["lowering_only"])
		self.assertEqual(narrow["semantic_operation"], "scaled_dot_product_attention")
		flash = operations["flash_attention_causal"]
		self.assertEqual(flash["stable_id"], 330)
		self.assertTrue(flash["lowering_only"])
		self.assertEqual(flash["semantic_operation"], "scaled_dot_product_attention")
		backward = operations["scaled_dot_product_attention_backward"]
		self.assertEqual(backward["stable_id"], 331)
		self.assertEqual(backward["contract"]["optional_inputs"], [3])
		backward_kv = operations["flash_attention_causal_backward_kv"]
		self.assertEqual(backward_kv["stable_id"], 332)
		self.assertTrue(backward_kv["lowering_only"])
		self.assertEqual(
			backward_kv["semantic_operation"],
			"scaled_dot_product_attention_backward",
		)

	def test_ml_schema_rejects_non_optional_absent_index(self) -> None:
		schema = copy.deepcopy(self.schema)
		operation = next(
			operation
			for operation in schema["operations"]
			if operation["name"] == "scaled_dot_product_attention"
		)
		operation["contract"]["optional_inputs"] = [4]
		with self.assertRaisesRegex(oa_util.SchemaError, "optional_inputs"):
			self.validate_copy(schema)

	def test_ml_schema_rejects_unknown_backward_relation(self) -> None:
		schema = copy.deepcopy(self.schema)
		schema["operations"][0]["differentiation"] = "missing_backward"
		with self.assertRaisesRegex(oa_util.SchemaError, "differentiation"):
			self.validate_copy(schema)

	def test_ml_lowering_alias_must_name_a_semantic_operation(self) -> None:
		schema = copy.deepcopy(self.schema)
		operation = next(operation for operation in schema["operations"] if operation["name"] == "muon_vector")
		operation["semantic_operation"] = "missing_operation"
		with self.assertRaisesRegex(oa_util.SchemaError, "semantic_operation"):
			self.validate_copy(schema)

	def test_ml_semantic_operation_cannot_alias_another_contract(self) -> None:
		schema = copy.deepcopy(self.schema)
		schema["operations"][0]["semantic_operation"] = "adam"
		with self.assertRaisesRegex(oa_util.SchemaError, "only valid for a lowering-only"):
			self.validate_copy(schema)

	def test_loss_shader_rejects_a_generic_direction_basename(self) -> None:
		schema = copy.deepcopy(self.schema)
		operation = next(
			operation
			for operation in schema["operations"]
			if operation["name"] == "smooth_l1"
		)
		operation["source"] = "src/slang/ml/loss/smooth_l1/forward.slang"
		with self.assertRaisesRegex(oa_util.SchemaError, "retain the loss name"):
			self.validate_copy(schema)

	def test_optimizer_shader_rejects_a_flat_source_path(self) -> None:
		schema = copy.deepcopy(self.schema)
		operation = next(
			operation for operation in schema["operations"] if operation["name"] == "adamw"
		)
		operation["source"] = "src/slang/ml/optim/adamw.slang"
		with self.assertRaisesRegex(oa_util.SchemaError, "optimizer-family directory"):
			self.validate_copy(schema)

	def test_gradient_clip_shader_rejects_a_flat_source_path(self) -> None:
		schema = copy.deepcopy(self.schema)
		operation = next(
			operation
			for operation in schema["operations"]
			if operation["name"] == "clip_grad_norm"
		)
		operation["source"] = "src/slang/ml/optim/clip_grad_norm_reduce.slang"
		with self.assertRaisesRegex(oa_util.SchemaError, "optimizer-family directory"):
			self.validate_copy(schema)

	def test_variadic_alias_contract_requires_matching_tails(self) -> None:
		schema = copy.deepcopy(self.schema)
		operation = next(
			operation
			for operation in schema["operations"]
			if operation["name"] == "clip_grad_norm"
		)
		operation["contract"]["variadic_output"]["minimum"] = 2
		with self.assertRaisesRegex(oa_util.SchemaError, "identical input/output tails"):
			self.validate_copy(schema)

	def test_differentiable_forward_requires_autograd_policy(self) -> None:
		schema = copy.deepcopy(self.schema)
		del schema["operations"][0]["autograd"]
		with self.assertRaisesRegex(oa_util.SchemaError, "must own attachment policy"):
			self.validate_copy(schema)

	def test_backward_operation_rejects_autograd_policy(self) -> None:
		schema = copy.deepcopy(self.schema)
		schema["operations"][1]["autograd"] = {
			"mode": "manual",
			"family": "matrix/linear",
		}
		with self.assertRaisesRegex(oa_util.SchemaError, "valid only"):
			self.validate_copy(schema)

	def test_autograd_family_must_match_semantic_owner(self) -> None:
		schema = copy.deepcopy(self.schema)
		linear = next(
			operation for operation in schema["operations"] if operation["name"] == "linear"
		)
		linear["autograd"]["family"] = "loss/linear"
		with self.assertRaisesRegex(oa_util.SchemaError, "match its semantic owner"):
			self.validate_copy(schema)

	def test_generated_autograd_policy_requires_saved_state(self) -> None:
		schema = copy.deepcopy(self.schema)
		gelu = next(
			operation for operation in schema["operations"] if operation["name"] == "gelu"
		)
		del gelu["autograd"]["saved_matrices"]
		with self.assertRaisesRegex(oa_util.SchemaError, "fields are incomplete"):
			self.validate_copy(schema)

	def test_generated_autograd_policy_requires_original_inputs(self) -> None:
		schema = copy.deepcopy(self.schema)
		relu = next(
			operation for operation in schema["operations"] if operation["name"] == "relu"
		)
		del relu["autograd"]["inputs"]
		with self.assertRaisesRegex(oa_util.SchemaError, "fields are incomplete"):
			self.validate_copy(schema)

	def test_generated_autograd_policy_rejects_scalar_matrix_collision(self) -> None:
		schema = copy.deepcopy(self.schema)
		leaky_relu = next(
			operation
			for operation in schema["operations"]
			if operation["name"] == "leaky_relu"
		)
		leaky_relu["autograd"]["saved_scalars"] = [["input", "f32"]]
		with self.assertRaisesRegex(oa_util.SchemaError, "collides with a saved matrix"):
			self.validate_copy(schema)

	def test_generated_autograd_policy_rejects_unsupported_scalar_type(self) -> None:
		schema = copy.deepcopy(self.schema)
		elu = next(
			operation for operation in schema["operations"] if operation["name"] == "elu"
		)
		elu["autograd"]["saved_scalars"] = [["alpha", "f64"]]
		with self.assertRaisesRegex(oa_util.SchemaError, "supported Rust scalar type"):
			self.validate_copy(schema)

	def test_generated_autograd_policy_accepts_usize_state(self) -> None:
		schema = copy.deepcopy(self.schema)
		mse = next(operation for operation in schema["operations"] if operation["name"] == "mse")
		mse["autograd"]["saved_scalars"] = [["selected_count", "usize"]]
		self.validate_copy(schema)

	def test_position_attachment_preserves_unsigned_offset_and_geometry(self) -> None:
		output = oa_ml.generate_ml_autograd_attachments(self.schema, self.digest, "matrix/rope")
		self.assertIn("position_offset: u32", output)
		self.assertIn("num_heads: usize", output)
		self.assertIn("head_dim: usize", output)
		self.assertIn("theta_base: f32", output)
		self.assertIn("GradNodeOperation::Rope", output)

	def test_upsample_attachment_preserves_typed_mode(self) -> None:
		output = oa_ml.generate_ml_autograd_attachments(self.schema, self.digest, "matrix/upsample")
		self.assertIn("use crate::ml::matrix::UpsampleMode;", output)
		self.assertIn("mode: UpsampleMode", output)
		self.assertIn("scale_factor: usize", output)
		self.assertIn("GradNodeOperation::Upsample2d", output)

	def test_pool_attachment_moves_saved_indices_and_retains_geometry(self) -> None:
		output = oa_ml.generate_ml_autograd_attachments(self.schema, self.digest, "matrix/pool")
		self.assertEqual(output.count("indices: Matrix"), 6)
		# MaxUnpool takes indices as a borrowed forward input rather than saved
		# pool output, so its records borrow and clone like every other input.
		self.assertEqual(output.count("indices: &Matrix"), 2)
		self.assertEqual(output.count("indices: indices.clone()"), 2)
		self.assertIn("input: input.clone()", output)
		for name in ("kernel_size", "stride", "padding", "output_height", "output_width", "output_depth"):
			self.assertIn(f"{name}: usize", output)
		for name in ("AvgPool2d", "MaxPool2d", "AdaptiveAvgPool2d", "MaxUnpool1d", "MaxUnpool2d"):
			self.assertIn(f"GradNodeOperation::{name}", output)

	def test_owned_saved_matrix_policy_rejects_invalid_ownership(self) -> None:
		for owned in (["input"], ["missing"], ["indices", "indices"], [None], "indices"):
			with self.subTest(owned=owned):
				schema = copy.deepcopy(self.schema)
				operation = next(op for op in schema["operations"] if op["name"] == "max_pool_2d")
				operation["autograd"]["owned_matrices"] = owned
				with self.assertRaisesRegex(oa_util.SchemaError, "unique saved-only"):
					self.validate_copy(schema)

	def test_generated_record_fields_match_the_forward_saved_state(self) -> None:
		operations = oa_ml.ml_autograd_operations(self.schema)
		self.assertEqual(len(operations), 35)
		for family in sorted({op["autograd"]["family"] for op in operations}):
			output = oa_ml.generate_ml_autograd_records(self.schema, self.digest, family)
			for operation in operations:
				policy = operation["autograd"]
				if policy["family"] != family:
					continue
				with self.subTest(operation=operation["name"]):
					body = output.split(f"struct GradNode{policy['node']} {{", 1)[1].split("}", 1)[0]
					matrices = list(dict.fromkeys([*policy["inputs"], *policy["saved_matrices"]]))
					expected = [(name, "Matrix") for name in matrices] + policy.get("saved_scalars", []) + [("output_id", "u64")]
					actual = [line.strip().removeprefix("pub(in crate::ml::autograd) ") for line in body.splitlines() if line.strip()]
					self.assertEqual(actual, [f"{name}: {typ}," for name, typ in expected])
			self.assertNotIn("Box<", output)
			self.assertNotIn(".clone()", output)

	def test_generated_routing_is_exhaustive_and_has_no_fallback(self) -> None:
		output = oa_ml.generate_ml_autograd_routing(self.schema, self.digest)
		for operation in oa_ml.ml_autograd_operations(self.schema):
			node = operation["autograd"]["node"]
			self.assertIn(f"{node}(GradNode{node})", output)
			self.assertIn(f"Self::{node}(node) => node.output_id", output)
			self.assertIn(f"Self::{node}(node) => node.backward(gradients)", output)
		self.assertNotIn("_ =>", output)

	def test_recipe_binding_rejects_a_changed_saved_state_contract(self) -> None:
		schema = copy.deepcopy(self.schema)
		policy = next(op["autograd"] for op in schema["operations"] if op["name"] == "rope")
		policy["saved_scalars"].append(["extra_geometry", "usize"])
		with self.assertRaisesRegex(oa_util.SchemaError, "recipe saved fields must match"):
			oa_ml.generate_ml_autograd_records(schema, self.digest, "matrix/rope")

	def test_recipe_coverage_rejects_missing_extra_and_duplicate_bodies(self) -> None:
		for recipe, error in (("", "coverage"), ("// @operation unexpected\nOk(())", "coverage"),
			("// @operation rope\nOk(())\n// @operation rope\nOk(())", "duplicate")):
			with self.subTest(recipe=recipe), mock.patch.object(Path, "read_text", return_value=recipe):
				with self.assertRaisesRegex(oa_util.SchemaError, error):
					oa_ml.generate_ml_autograd_records(self.schema, self.digest, "matrix/rope")

	def test_generated_nodes_reject_duplicate_identity_and_field_collisions(self) -> None:
		for change, error in (("node", "must be unique"), ("reserved", "reserved"),
			("output", "collides"), ("input_scalar", "collides")):
			with self.subTest(change=change):
				schema = copy.deepcopy(self.schema)
				policy = next(op["autograd"] for op in schema["operations"] if op["name"] == "mse")
				if change == "node":
					policy["node"] = "SmoothL1"
				elif change == "reserved":
					policy["saved_scalars"] = [["output_id", "usize"]]
				elif change == "output":
					policy["output_param"] = "prediction"
				else:
					policy["saved_scalars"] = [["prediction", "f32"]]
				with self.assertRaisesRegex(oa_util.SchemaError, error):
					self.validate_copy(schema)

	def test_rope_and_upsample_emit_complete_provider_families(self) -> None:
		for family, names in (("rope", ("rope", "rope_backward")),
			("upsample", ("upsample_2d", "upsample_2d_backward"))):
			with self.subTest(family=family):
				text = oa_ml.generate_ml_matrix_family(self.schema, self.digest, family)
				for name in names:
					self.assertIn(f"fn {name}(", text)
				self.assertIn("runtime.record_semantic(", text)
				self.assertNotIn("{{items}}", text)
				self.assertNotIn("include!", text)
				self.assertNotIn("_impl(", text)

	def test_complete_provider_generation_rejects_missing_operation_bodies(self) -> None:
		schema = copy.deepcopy(self.schema)
		operation = next(op for op in schema["operations"] if op["name"] == "rope_backward")
		del operation["rust_family"]
		with self.assertRaisesRegex(oa_util.SchemaError, "body coverage"):
			oa_ml.generate_ml_matrix_family(schema, self.digest, "rope")

	def test_normalization_and_gated_operations_have_named_attachment_families(self) -> None:
		operations = {op["name"]: op for op in self.schema["operations"]}
		for name, family in (("layer_norm", "layer_norm"), ("batch_norm_2d", "batch_norm"),
			("rms_norm", "rms_norm"), ("rms_norm_gated", "rms_norm"),
			("channel_norm", "channel_norm"), ("swiglu", "swiglu"), ("silu_mul", "swiglu"),
			("rope", "rope")):
			self.assertEqual(operations[name]["autograd"]["family"], f"matrix/{family}")

	def test_ml_schema_requires_an_operation_owner(self) -> None:
		schema = copy.deepcopy(self.schema)
		del schema["operations"][0]["semantic_domain"]
		with self.assertRaisesRegex(oa_util.SchemaError, "semantic_domain"):
			self.validate_copy(schema)

	def test_ml_schema_rejects_a_lowering_only_operation_owner(self) -> None:
		schema = copy.deepcopy(self.schema)
		kernel = next(
			operation
			for operation in schema["operations"]
			if operation["name"] == "adamw_many4_graph"
		)
		kernel["semantic_domain"] = "ml::optim"
		with self.assertRaisesRegex(oa_util.SchemaError, "cannot own a semantic domain"):
			self.validate_copy(schema)

	def test_ml_schema_rejects_push_blocks_above_vulkan_minimum(self) -> None:
		schema = copy.deepcopy(self.schema)
		schema["operations"][0]["push_fields"] = [
			[f"field_{index}", "uint32"] for index in range(33)
		]
		with self.assertRaisesRegex(oa_util.SchemaError, "minimum Vulkan limit"):
			self.validate_copy(schema)

	def test_lowering_only_kernel_cannot_claim_a_semantic_contract(self) -> None:
		schema = copy.deepcopy(self.schema)
		kernel = next(
			operation
			for operation in schema["operations"]
			if operation["name"] == "adamw_many4_graph"
		)
		kernel["contract"] = copy.deepcopy(schema["operations"][0]["contract"])
		with self.assertRaisesRegex(oa_util.SchemaError, "cannot own a semantic contract"):
			self.validate_copy(schema)

	def test_ml_schema_requires_complete_port_provenance(self) -> None:
		schema = copy.deepcopy(self.schema)
		linear = next(
			record for record in schema["port_provenance"] if "linear" in record["operations"]
		)
		linear["operations"].remove("linear")
		with self.assertRaisesRegex(oa_util.SchemaError, "cover every operation"):
			self.validate_copy(schema)

	def test_trading_uses_checked_variadic_mutation_tail(self) -> None:
		step = next(op for op in self.schema["operations"] if op["name"] == "trading_step")
		self.assertEqual(len(step["contract"]["input_kinds"]), 5)
		self.assertEqual(step["contract"]["variadic_input"]["minimum"], 7)
		self.assertTrue(step["contract"]["aligned_variadic_aliases"])
		schema = copy.deepcopy(self.schema)
		contract = schema["operations"][0]["contract"]
		contract["input_kinds"] = ["matrix"] * 9
		with self.assertRaisesRegex(oa_util.SchemaError, "fixed arity exceeds"):
			self.validate_copy(schema)

	def test_new_ml_work_cannot_claim_an_oa_donor(self) -> None:
		schema = copy.deepcopy(self.schema)
		schema["port_provenance"][0]["classification"] = "new"
		with self.assertRaisesRegex(oa_util.SchemaError, "empty for new work"):
			self.validate_copy(schema)


if __name__ == "__main__":
	unittest.main()
