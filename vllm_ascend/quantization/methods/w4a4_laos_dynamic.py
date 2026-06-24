#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch_npu
from vllm.config import get_current_vllm_config

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.fused_moe.experts_selector import select_experts
from vllm_ascend.ops.fused_moe.moe_runtime_args import build_fused_experts_input

from .base import AscendLinearScheme, AscendMoEScheme, QuantType
from .registry import register_scheme


@register_scheme("W4A4_DYNAMIC", "linear")
class AscendW4A4LaosDynamicLinearMethod(AscendLinearScheme):
    """Linear method for Ascend W4A4_DYNAMIC."""

    def __init__(self):
        self.transpose_weight = True

    def get_weight(self, input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        params_dict = {"weight": torch.empty(output_size, input_size, dtype=torch.int8)}
        return params_dict

    def get_perchannel_param(self, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        params_dict = {}
        params_dict["weight_scale"] = torch.empty(output_size, 1, dtype=torch.float32)
        params_dict["weight_offset"] = torch.empty(output_size, 1, dtype=torch.float32)
        return params_dict

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        dtype = x.dtype
        x, pertoken_scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.quint4x2)
        pertoken_scale = pertoken_scale.reshape(-1, 1)
        pertoken_scale = pertoken_scale.squeeze(-1)
        output = torch_npu.npu_quant_matmul(
            x,
            layer.weight.data,
            scale=layer.weight_scale.data.view(-1),
            pertoken_scale=pertoken_scale,
            bias=None,
            output_dtype=dtype,
        )
        if bias is not None:
            output = output + bias.to(dtype)
        return output

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.weight_scale.data = layer.weight_scale.data.to(torch.float32)
        layer.weight.data = torch_npu.npu_convert_weight_to_int4pack(layer.weight.data.to(torch.int32))
        if self.transpose_weight:
            layer.weight.data = layer.weight.data.transpose(-1, -2)


@register_scheme("W4A4_DYNAMIC", "moe")
class AscendW4A4LaosDynamicFusedMoEMethod(AscendMoEScheme):
    """FusedMoE method for Ascend W4A4_DYNAMIC LAOS quantization."""

    quant_type: QuantType = QuantType.W4A4

    def __init__(self):
        vllm_config = get_current_vllm_config()
        self.in_dtype = vllm_config.model_config.dtype
        self.dynamic_eplb = get_ascend_config().eplb_config.dynamic_eplb

    def get_weight(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        return {
            "w13_weight": torch.empty(
                num_experts, 2 * intermediate_size_per_partition, hidden_sizes, dtype=torch.int8
            ),
            "w2_weight": torch.empty(num_experts, hidden_sizes, intermediate_size_per_partition, dtype=torch.int8),
        }

    def get_dynamic_quant_param(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        return {
            "w13_weight_scale": torch.empty(
                num_experts, 2 * intermediate_size_per_partition, 1, dtype=torch.float32
            ),
            "w13_weight_offset": torch.empty(
                num_experts, 2 * intermediate_size_per_partition, 1, dtype=torch.float32
            ),
            "w2_weight_scale": torch.empty(num_experts, hidden_sizes, 1, dtype=torch.float32),
            "w2_weight_offset": torch.empty(num_experts, hidden_sizes, 1, dtype=torch.float32),
        }

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        top_k: int,
        renormalize: bool,
        use_grouped_topk: bool = False,
        global_num_experts: int = -1,
        expert_map: torch.Tensor | None = None,
        topk_group: int | None = None,
        num_expert_group: int | None = None,
        custom_routing_function: Callable | None = None,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
        e_score_correction_bias: torch.Tensor | None = None,
        is_prefill: bool = True,
        enable_force_load_balance: bool = False,
        log2phy: torch.Tensor | None = None,
        global_redundant_expert_num: int = 0,
        pertoken_scale: Any | None = None,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        mc2_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        effective_num_experts = global_num_experts - global_redundant_expert_num
        assert router_logits.shape[1] == effective_num_experts, "Number of global experts mismatch."

        topk_weights, topk_ids = select_experts(
            hidden_states=x,
            router_logits=router_logits,
            top_k=top_k,
            use_grouped_topk=use_grouped_topk,
            renormalize=renormalize,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            custom_routing_function=custom_routing_function,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
            e_score_correction_bias=e_score_correction_bias,
            global_num_experts=global_num_experts,
        )

        if enable_force_load_balance:
            random_matrix = torch.rand(topk_ids.size(0), effective_num_experts, device=topk_ids.device)
            topk_ids = torch.argsort(random_matrix, dim=1)[:, : topk_ids.size(1)].to(topk_ids.dtype)

        topk_weights = topk_weights.to(self.in_dtype)
        moe_comm_method = _EXTRA_CTX.moe_comm_method
        self._ensure_runtime_processed(layer)
        return moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                w1=[layer.w13_weight],
                w2=[layer.w2_weight],
                quant_type=self.quant_type,
                dynamic_eplb=self.dynamic_eplb,
                expert_map=expert_map,
                global_redundant_expert_num=global_redundant_expert_num,
                mc2_mask=mc2_mask,
                apply_router_weight_on_input=apply_router_weight_on_input,
                log2phy=log2phy,
                pertoken_scale=pertoken_scale,
                activation=activation,
                w1_scale=[layer.w13_weight_scale],
                w2_scale=[layer.w2_weight_scale],
            )
        )

    @staticmethod
    def _pack_to_int32(weight: torch.Tensor) -> torch.Tensor:
        return torch_npu.npu_quantize(
            weight.to(torch.float32),
            torch.tensor([1.0], device=weight.device),
            None,
            torch.quint4x2,
            -1,
            False,
        )

    @staticmethod
    def _process_per_channel_scale(scale: torch.Tensor) -> torch.Tensor:
        if scale.dtype == torch.int64:
            return scale
        if scale.dim() == 3 and scale.shape[-1] == 1:
            scale = scale.transpose(1, 2)
        scale = scale.contiguous().to(torch.float32)
        scale_np = scale.cpu().numpy()
        scale_np.dtype = np.uint32
        return torch.from_numpy(scale_np.astype(np.int64)).npu()

    def _process_int4_weight(self, weight: torch.Tensor) -> torch.Tensor:
        weight = weight.transpose(1, 2).contiguous()
        return self._pack_to_int32(weight)

    def _ensure_runtime_processed(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_w4a4_laos_moe_processed", False):
            return

        if layer.w13_weight_scale.dtype != torch.int64:
            layer.w13_weight_scale.data = self._process_per_channel_scale(layer.w13_weight_scale.data)
        if layer.w2_weight_scale.dtype != torch.int64:
            layer.w2_weight_scale.data = self._process_per_channel_scale(layer.w2_weight_scale.data)
        if layer.w13_weight.dtype == torch.int8:
            layer.w13_weight.data = self._process_int4_weight(layer.w13_weight.data)
        if layer.w2_weight.dtype == torch.int8:
            layer.w2_weight.data = self._process_int4_weight(layer.w2_weight.data)
        layer._w4a4_laos_moe_processed = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._ensure_runtime_processed(layer)
