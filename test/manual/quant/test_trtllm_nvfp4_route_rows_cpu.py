"""Synthetic route handoff tests; no CUDA, checkpoints, or server startup."""

import ast
import contextvars
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py"


def load_defs(path, names, scope):
    # Execute the real definitions without the CUDA-dependent runtime imports.
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    assert {node.name for node in nodes} == set(names)
    exec(
        compile(
            ast.Module(
                body=[ast.parse("from __future__ import annotations").body[0], *nodes],
                type_ignores=[],
            ),
            str(path),
            "exec",
        ),
        scope,
    )
    return SimpleNamespace(**scope)


@pytest.fixture
def runner(monkeypatch):
    flashinfer = ModuleType("flashinfer.fused_moe")
    flashinfer.trtllm_fp4_block_scale_moe = Mock(
        side_effect=AssertionError("logits path")
    )
    flashinfer.trtllm_fp4_block_scale_routed_moe = Mock()
    monkeypatch.setitem(sys.modules, flashinfer.__name__, flashinfer)
    standard = ModuleType("sglang.srt.layers.moe.token_dispatcher.standard")
    standard.StandardCombineInput = SimpleNamespace
    topk = ModuleType("sglang.srt.layers.moe.topk")
    topk.TopKOutputChecker = SimpleNamespace(
        format_is_standard=lambda output: hasattr(output, "topk_ids"),
        format_is_packed=lambda output: False,
        format_is_bypassed=lambda output: False,
    )
    utils = ModuleType("sglang.srt.layers.moe.utils")
    utils.RoutingMethodType = SimpleNamespace(Default=0)
    for module in (standard, topk, utils):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    scope = {
        "torch": torch,
        "dataclass": dataclass,
        "MoeQuantInfo": object,
        "_deferred_finalize_enabled": contextvars.ContextVar("deferred", default=False),
        "get_activation_type": lambda activation, is_gated: (activation, is_gated),
        "get_context": lambda: SimpleNamespace(
            is_config_namespace_published=lambda _: False
        ),
        "trtllm_moe_enable_pdl": lambda _: False,
        "next_power_of_2": lambda x: 2 ** (x - 1).bit_length(),
        "_get_fp4_moe_output_buffer": lambda **kw: torch.empty(
            kw["num_tokens"], kw["hidden_size"], dtype=kw["dtype"]
        ),
        "quantize_hidden_states_fp4": lambda states, _: (
            torch.zeros(states.shape[0], states.shape[1] // 2, dtype=torch.uint8),
            torch.zeros(
                states.shape[0], states.shape[1] // 16, dtype=torch.float8_e4m3fn
            ),
        ),
    }
    runner = load_defs(
        SOURCE,
        {
            "FlashInferTrtllmRouteRows",
            "FlashInferTrtllmDeferredFinalizeOutput",
            "FlashInferTrtllmFp4MoeQuantInfo",
            "_get_routing_for_flashinfer_routed",
            "_routing_top_k",
            "_make_deferred_finalize_output",
            "_compute_g1_scale_c",
            "trtllm_nvfp4_hidden_alignment",
            "fused_experts_none_to_flashinfer_trtllm_fp4",
        },
        scope,
    )
    return runner, flashinfer.trtllm_fp4_block_scale_routed_moe


def inputs(runner):
    states = torch.zeros(2, 256, dtype=torch.bfloat16)
    topk = SimpleNamespace(
        topk_ids=torch.tensor([[2, 0], [1, 3]], dtype=torch.int32),
        topk_weights=torch.tensor([[0.25, 0.75], [0.5, 0.5]]),
    )
    dispatch = SimpleNamespace(
        hidden_states=states, hidden_states_scale=None, topk_output=topk
    )
    scales = torch.ones(2, 16, dtype=torch.float8_e4m3fn)
    weight = torch.zeros(2, 128, dtype=torch.uint8)
    quant = runner.FlashInferTrtllmFp4MoeQuantInfo(
        w13_weight=weight,
        w2_weight=weight,
        w13_weight_scale=scales,
        w2_weight_scale=scales,
        g1_scale_c=None,
        g1_alphas=None,
        g2_alphas=None,
        w13_input_scale_quant=torch.ones(()),
        global_num_experts=4,
        local_expert_offset=1,
        local_num_experts=2,
        intermediate_size_per_partition=128,
        routing_method_type=None,
    )
    config = SimpleNamespace(
        activation="relu2", is_gated=False, apply_router_weight_on_input=False
    )
    return dispatch, quant, config


def test_route_rows_reconstruct_combined(runner):
    api, fused = runner
    dispatch, quant, config = inputs(api)
    rows = torch.arange(512).reshape(2, 256).to(torch.bfloat16)
    perm = torch.tensor([1, -1, 0, -1, 999], dtype=torch.int32)
    weights = dispatch.topk_output.topk_weights
    expected = torch.stack((rows[1].float() * 0.25, rows[0].float() * 0.5)).bfloat16()

    def launch(**kw):
        ids, scores = kw["topk_ids"]
        torch.testing.assert_close(ids, dispatch.topk_output.topk_ids)
        torch.testing.assert_close(scores, weights)
        assert kw["local_expert_offset"] == 1
        assert kw["activation_type"] == ("relu2", False)
        return (expected,) if kw["do_finalize"] else (rows, scores, perm)

    fused.side_effect = launch
    run = api.fused_experts_none_to_flashinfer_trtllm_fp4
    routed = run(dispatch, quant, config, return_route_rows=True)
    assert not fused.call_args.kwargs["do_finalize"]
    assert routed.rows.data_ptr() == rows.data_ptr()
    torch.testing.assert_close(routed.route_index, perm[:4].view(2, 2))
    valid = routed.route_index >= 0
    dense = routed.rows[routed.route_index.clamp_min(0).long()].float()
    reduced = (dense.masked_fill(~valid[..., None], 0) * weights[..., None]).sum(1)
    combined = run(dispatch, quant, config)
    assert fused.call_args.kwargs["do_finalize"]
    torch.testing.assert_close(reduced.bfloat16(), combined.hidden_states)


@pytest.mark.parametrize(
    "mode", ["gated", "narrow", "dynamic", "prequantized", "logits", "weighted"]
)
def test_reject_unsupported_row_modes(runner, mode):
    api, fused = runner
    dispatch, quant, config = inputs(api)
    if mode == "gated":
        config.is_gated = True
    elif mode == "narrow":
        dispatch.hidden_states = dispatch.hidden_states[:, :128]
    elif mode == "dynamic":
        quant = replace(quant, use_per_token_activation=True)
    elif mode == "prequantized":
        dispatch.hidden_states_scale = torch.ones(2, 16)
    elif mode == "logits":
        dispatch.topk_output = SimpleNamespace(router_logits=torch.empty(2, 4))
    else:
        config.apply_router_weight_on_input = True
    with pytest.raises(ValueError, match="NVFP4 route rows require"):
        api.fused_experts_none_to_flashinfer_trtllm_fp4(
            dispatch, quant, config, return_route_rows=True
        )
    fused.assert_not_called()


def test_gemm1_scale_roles(runner):
    api, _ = runner
    quant = torch.tensor(4.0)
    gate = torch.tensor([2.0, 3.0])
    up = torch.tensor([5.0, 7.0])
    torch.testing.assert_close(
        api._compute_g1_scale_c(quant, gate, up, True), quant * up
    )
    torch.testing.assert_close(
        api._compute_g1_scale_c(quant, gate, up, False), quant.expand_as(gate)
    )
