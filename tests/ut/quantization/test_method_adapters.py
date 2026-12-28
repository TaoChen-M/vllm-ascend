from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.parameter import BlockQuantScaleParameter

from tests.ut.base import TestBase
from vllm_ascend.quantization.method_adapters import (
    AscendFusedMoEMethod,
    AscendKVCacheMethod,
    AscendLinearMethod,
    _make_mx_scale_weight_loader,
)
from vllm_ascend.quantization.methods import AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.quantization.methods.base import AscendAttentionScheme, AscendLinearScheme, AscendMoEScheme

MODULE = "vllm_ascend.quantization.method_adapters"


def _make_layer(tp_rank=0, tp_size=1):
    """Bare layer stand-in that carries the TP fields the loaders read."""
    layer = torch.nn.Module()
    layer.tp_rank = tp_rank
    layer.tp_size = tp_size
    return layer


@pytest.mark.parametrize("pre_sharded", [False, True])
@pytest.mark.parametrize("checkpoint_dtype", [torch.float32, torch.uint8, torch.float8_e8m0fnu])
def test_mx_scale_weight_loader_preserves_group_phase(pre_sharded, checkpoint_dtype):
    fallback = MagicMock()
    loader = _make_mx_scale_weight_loader(fallback, tp_rank=3, input_size_per_partition=528, group_size=32)
    # Rank 3 starts halfway through group 49 and needs groups 49..65. Cover all 256 byte values.
    storage_dtype = torch.uint8 if checkpoint_dtype == torch.float8_e8m0fnu else checkpoint_dtype
    expected = torch.arange(16 * 17).reshape(16, 17).to(storage_dtype)
    if pre_sharded:
        source = expected.clone()
    else:
        source = torch.full((16, 66), 0xA5, dtype=storage_dtype)
        source[:, 49:66] = expected

    param = torch.nn.Parameter(torch.empty_like(expected), requires_grad=False)
    param.input_dim = 1
    ptr = param.data_ptr()
    loader(param, source.view(checkpoint_dtype))

    torch.testing.assert_close(param, expected)
    assert param.data_ptr() == ptr
    fallback.assert_not_called()


@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float8_e8m0fnu])
def test_dequantize_mxfp8_projection(scale_dtype):
    scheme = MagicMock(spec=AscendW8A8MXFP8DynamicLinearMethod, group_size=32)
    layer = _make_layer()
    layer.params_dtype = torch.bfloat16
    values = torch.tensor([[1.5], [-2.0]]).expand(2, 35).contiguous()
    layer.weight = torch.nn.Parameter(values.to(torch.float8_e4m3fn), requires_grad=False)
    scales = torch.tensor([[126, 129], [128, 127]], dtype=torch.uint8)
    layer.weight_scale = scales.view(scale_dtype)

    # Let CPU Torch perform the actual byte views, conversion and multiplication.
    npu = MagicMock(type="npu")
    original_to = torch.Tensor.to
    transfers = []

    def emulate_transfer(tensor, *args, **kwargs):
        if args and args[0] is npu:
            transfers.append(tensor.dtype)
            return tensor
        return original_to(tensor, *args, **kwargs)

    with patch.object(torch.nn.Parameter, "device", npu), patch.object(torch.Tensor, "to", emulate_transfer):
        result = AscendLinearMethod(scheme).dequantize_weight(layer)

    expected = torch.tensor([[0.75] * 32 + [6.0] * 3, [-4.0] * 32 + [-2.0] * 3], dtype=torch.bfloat16)
    torch.testing.assert_close(result, expected)
    assert transfers == [torch.bfloat16]


@pytest.mark.parametrize("case", ["cpu", "other_scheme", "group_size", "missing", "shape", "dtype", "unaligned_tp"])
def test_dequantize_keeps_core_fallback(case):
    scheme = MagicMock(spec=AscendLinearScheme if case == "other_scheme" else AscendW8A8MXFP8DynamicLinearMethod)
    scheme.group_size = 16 if case == "group_size" else 32
    layer = MagicMock(spec=RowParallelLinear, tp_rank=1) if case == "unaligned_tp" else _make_layer()
    layer.weight = torch.nn.Parameter(torch.empty(2, 48, dtype=torch.float8_e4m3fn), requires_grad=False)
    layer.weight_scale = None
    if case != "missing":
        layer.weight_scale = torch.empty(
            2, 1 if case == "shape" else 2, dtype=torch.float32 if case == "dtype" else torch.uint8
        )
    device = torch.device("cpu") if case == "cpu" else MagicMock(type="npu")
    with patch.object(torch.nn.Parameter, "device", device), pytest.raises(NotImplementedError):
        AscendLinearMethod(scheme).dequantize_weight(layer)


class TestAscendLinearMethod(TestBase):
    def setUp(self):
        self.mock_scheme = MagicMock(spec=AscendLinearScheme)
        self.mock_scheme.get_weight.return_value = {
            "weight": torch.empty(128, 256, dtype=torch.int8),
            "_packed_dim": 0,
            "_packed_factor": 0.1,
        }
        self.mock_scheme.get_pertensor_param.return_value = {
            "weight_scale_pertensor": torch.empty(1, 1, dtype=torch.int8),
        }
        self.mock_scheme.get_perchannel_param.return_value = {
            "weight_scale_perchannel": torch.empty(128, 1, dtype=torch.int8),
        }
        self.mock_scheme.get_pergroup_param.return_value = {
            "weight_scale_second": torch.empty(128, 2, dtype=torch.int8),
            "weight_offset_second": torch.empty(128, 2, dtype=torch.int8),
            "weight_scale_pergroup": torch.empty(128, 2, dtype=torch.int8),
        }
        self.method = AscendLinearMethod(self.mock_scheme)

    @patch("vllm_ascend.quantization.method_adapters.PerTensorScaleParameter")
    def test_create_weights(self, mock_parameter):
        mock_parameter.return_value = torch.nn.Parameter(torch.empty(1, 1, dtype=torch.int8), requires_grad=False)
        layer = torch.nn.Module()
        weight_loader = MagicMock()
        self.method.create_weights(
            layer,
            input_size_per_partition=256,
            output_partition_sizes=[128],
            input_size=256,
            output_size=128,
            params_dtype=torch.bfloat16,
            weight_loader=weight_loader,
        )
        # Check get_weight method
        self.mock_scheme.get_weight.assert_called_once_with(256, 128, torch.bfloat16)
        self.assertIn("weight", dict(layer.named_parameters()))
        self.assertNotIn("_packed_dim", dict(layer.named_parameters()))
        self.assertNotIn("_packed_factor", dict(layer.named_parameters()))
        self.assertEqual(layer.weight.input_dim, 1)
        self.assertEqual(layer.weight.output_dim, 0)
        self.assertEqual(layer.weight.packed_dim, 0)
        self.assertEqual(layer.weight.packed_factor, 0.1)

        # Check per tensor param
        self.mock_scheme.get_pertensor_param.assert_called_once()
        self.assertTrue(layer.weight_scale_pertensor.ignore_warning)
        self.assertEqual(layer.weight_scale_pertensor.weight_loader, weight_loader)

        # Check per channel param
        self.mock_scheme.get_perchannel_param.assert_called_once_with(128, torch.bfloat16)
        self.assertEqual(layer.weight_scale_perchannel.output_dim, 0)
        self.assertEqual(layer.weight_scale_perchannel.weight_loader, weight_loader)

        # Check per group param
        self.mock_scheme.get_pergroup_param.assert_called_once()
        self.assertEqual(layer.weight_scale_pergroup.output_dim, 0)
        self.assertFalse(hasattr(layer.weight_scale_pergroup, "input_dim"))
        self.assertEqual(layer.weight_scale_second.input_dim, 1)
        self.assertEqual(layer.weight_offset_second.input_dim, 1)

    def test_block_quant_scale_uses_the_upstream_parameter_type(self):
        # vLLM's loaders round shard bounds up to whole blocks only for
        # BlockQuantScaleParameter, and they read the block size off the layer.
        # A plain parameter takes the bit-packing path instead, which truncates
        # and so drops the scale row covering a shard whose height is not a
        # whole number of blocks.
        self.mock_scheme.get_pergroup_param.return_value = {
            "weight_scale_inv": torch.empty(21, 48, dtype=torch.float32),
            "_block_quant_scale": (128, 128),
        }
        layer = _make_layer()
        weight_loader = MagicMock()

        # vLLM's typed parameters read the TP rank while constructing, which is
        # unavailable without a distributed group.
        with (
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0),
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1),
        ):
            self.method.create_weights(
                layer,
                input_size_per_partition=6144,
                output_partition_sizes=[2048, 576],
                input_size=6144,
                output_size=2624,
                params_dtype=torch.bfloat16,
                weight_loader=weight_loader,
            )

        self.assertIsInstance(layer.weight_scale_inv, BlockQuantScaleParameter)
        self.assertEqual(layer.weight_block_size, (128, 128))
        self.assertEqual(layer.weight_scale_inv.output_dim, 0)
        self.assertEqual(layer.weight_scale_inv.input_dim, 1)
        self.assertNotIn("_block_quant_scale", dict(layer.named_parameters()))

    def test_block_quant_scale_prefers_the_v2_weight_loader(self):
        # The plain loaders narrow a scale by the weight shard size and would
        # read past its end for a shard smaller than one tile; the v2 loaders
        # round the bound up to whole tiles.
        self.mock_scheme.get_pergroup_param.return_value = {
            "weight_scale_inv": torch.empty(1, 1, dtype=torch.float32),
            "_block_quant_scale": (128, 128),
        }
        layer = _make_layer()
        v2_loader = MagicMock()
        layer.weight_loader_v2 = v2_loader
        plain_loader = MagicMock()

        with (
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0),
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1),
        ):
            self.method.create_weights(
                layer,
                input_size_per_partition=64,
                output_partition_sizes=[64],
                input_size=512,
                output_size=512,
                params_dtype=torch.bfloat16,
                weight_loader=plain_loader,
            )

        self.assertEqual(layer.weight_scale_inv.weight_loader, v2_loader)
        self.assertEqual(layer.weight.weight_loader, plain_loader)

    def test_process_weights_after_loading_delegates(self):
        layer = torch.nn.Module()
        self.mock_scheme.process_weights_after_loading.return_value = None
        self.method.process_weights_after_loading(layer)
        self.mock_scheme.process_weights_after_loading.assert_called_once_with(layer)

    def test_create_weights_validates_before_allocating(self):
        self.mock_scheme.validate_weight_shapes.side_effect = ValueError("invalid shape")
        layer = torch.nn.Module()
        with self.assertRaisesRegex(ValueError, "invalid shape"):
            self.method.create_weights(layer, 256, [192], 256, 1536, torch.bfloat16)
        self.mock_scheme.validate_weight_shapes.assert_called_once_with(layer, 256, 1536, 256, [192])
        self.mock_scheme.get_weight.assert_not_called()

    def test_apply_delegates_to_scheme(self):
        layer = MagicMock(spec=ColumnParallelLinear)
        x = torch.randn(4, 256)
        self.mock_scheme.apply.return_value = torch.randn(4, 128)
        output = self.method.apply(layer, x)
        self.mock_scheme.apply.assert_called_once()
        self.assertEqual(output.shape, (4, 128))


class TestAscendKVCacheMethod(TestBase):
    def setUp(self):
        self.mock_scheme = MagicMock(spec=AscendAttentionScheme)
        self.mock_scheme.create_weights.return_value = None
        self.mock_scheme.process_weights_after_loading.return_value = None
        self.method = AscendKVCacheMethod(self.mock_scheme)

    def test_create_weights_delegates(self):
        layer = torch.nn.Module()
        self.method.create_weights(layer)
        self.mock_scheme.create_weights.assert_called_once_with(layer)

    def test_process_weights_after_loading_delegates(self):
        layer = torch.nn.Module()
        self.method.process_weights_after_loading(layer)
        self.mock_scheme.process_weights_after_loading.assert_called_once_with(layer)

    def test_apply_delegates(self):
        layer = torch.nn.Module()
        query = torch.randn(4, 8, 64)
        key = torch.randn(4, 8, 64)
        value = torch.randn(4, 8, 64)
        self.mock_scheme.apply.return_value = torch.randn(4, 8, 64)
        self.method.apply(
            layer,
            query,
            key,
            value,
            kv_cache=None,
            attn_metadata=None,
            attn_type=None,
            scale=1.0,
            output=None,
        )
        self.mock_scheme.apply.assert_called_once()


class TestAscendFusedMoEMethod(TestBase):
    def setUp(self):
        self.mock_scheme = MagicMock(spec=AscendMoEScheme)
        self.mock_scheme.group_size = 0
        self.mock_moe_config = MagicMock()
        self.method = AscendFusedMoEMethod(self.mock_scheme, self.mock_moe_config)

    def test_process_weights_after_loading_delegates(self):
        layer = torch.nn.Module()
        self.mock_scheme.process_weights_after_loading.return_value = None
        self.method.process_weights_after_loading(layer)
        self.mock_scheme.process_weights_after_loading.assert_called_once_with(layer)

    def test_create_weights_registers_parameters(self):
        self.mock_scheme.get_weight.return_value = {
            "w13_weight": torch.empty(8, 256, 128, dtype=torch.int8),
            "w2_weight": torch.empty(8, 128, 256, dtype=torch.int8),
        }
        self.mock_scheme.get_dynamic_quant_param.return_value = {
            "w13_weight_scale_second": torch.empty(8, 256, 1, dtype=torch.bfloat16),
            "w2_weight_offset_second": torch.empty(8, 128, 1, dtype=torch.bfloat16),
            "w2_scale_bias": torch.empty(8, 128, 1, dtype=torch.bfloat16),
            "w13_weight_scale": torch.empty(8, 256, 1, dtype=torch.bfloat16),
            "w2_weight_offset": torch.empty(8, 128, 1, dtype=torch.bfloat16),
        }
        # per channel quantization
        layer = self.create_moe_weights()
        self.assertIn("w13_weight", dict(layer.named_parameters()))
        self.assertIn("w2_weight", dict(layer.named_parameters()))

        self.assertEqual(layer.w13_weight_scale_second.quant_method, FusedMoeWeightScaleSupported.GROUP.value)
        self.assertEqual(layer.w2_weight_offset_second.quant_method, FusedMoeWeightScaleSupported.GROUP.value)
        self.assertEqual(layer.w2_scale_bias.quant_method, FusedMoeWeightScaleSupported.GROUP.value)
        self.assertEqual(layer.w13_weight_scale.quant_method, FusedMoeWeightScaleSupported.CHANNEL.value)
        self.assertEqual(layer.w2_weight_offset.quant_method, FusedMoeWeightScaleSupported.CHANNEL.value)

        # per group quantization
        self.mock_scheme.group_size = 128
        layer = self.create_moe_weights()
        self.assertEqual(layer.w13_weight_scale.quant_method, FusedMoeWeightScaleSupported.GROUP.value)
        self.assertEqual(layer.w2_weight_offset.quant_method, FusedMoeWeightScaleSupported.GROUP.value)

    def create_moe_weights(self, intermediate_size_per_partition=256):
        layer = torch.nn.Module()
        self.method.create_weights(
            layer,
            num_experts=8,
            hidden_size=128,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=torch.bfloat16,
        )
        return layer

    def test_create_weights_validates_before_allocating(self):
        self.mock_scheme.validate_weight_shapes.side_effect = ValueError("invalid shape")
        with self.assertRaisesRegex(ValueError, "invalid shape"):
            self.create_moe_weights(intermediate_size_per_partition=250)
        self.mock_scheme.get_weight.assert_not_called()

    def test_apply_method(self):
        layer = torch.nn.Module()
        x = torch.randn(8, 64)
        topk_weights = torch.randn(8, 3)
        topk_ids = torch.randint(0, 64, (8, 3), dtype=torch.int64)
        self.mock_scheme.apply.return_value = None
        self.method.apply(
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )
        self.mock_scheme.apply.assert_called_once()

    def test_get_eplb_weight_views_delegates_to_moe_scheme(self):
        layer = torch.nn.Module()
        weight_views = [torch.randn(8, 16)]
        self.mock_scheme.get_eplb_weight_views.return_value = weight_views

        result = self.method.get_eplb_weight_views(layer)

        self.assertIs(result, weight_views)
        self.mock_scheme.get_eplb_weight_views.assert_called_once_with(layer)
