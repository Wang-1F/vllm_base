# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.config.load import LoadConfig
from vllm.inputs.engine import tokens_input
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.models.mtgr import (
    MTGRForConditionalGeneration,
    MTGRInputs,
    Qwen3NextRMSNorm,
    build_mtgr_visible_mask,
    fake_mtgr_embedding_lookup,
    mtgr_config_parameter_specs,
    mtgr_token_mask_attention,
)
from vllm.renderers.base import BaseRenderer
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils.configs.mtgr import MTGRConfig
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.request import Request


class _MTGRSegmentRenderer(BaseRenderer):
    def __init__(self) -> None:
        pass

    def render_prompts(self, prompts):
        return list(prompts)

    def render_messages(self, messages, params) -> tuple[list[Any], dict[str, Any]]:
        raise NotImplementedError


def test_fake_mtgr_embedding_lookup_matches_xllm_formula():
    token_ids = torch.tensor([3, -7], dtype=torch.long)
    hidden_size = 4

    actual = fake_mtgr_embedding_lookup(
        token_ids, hidden_size, dtype=torch.float32, device=torch.device("cpu")
    )

    ids = token_ids.float().reshape(-1, 1)
    dims = torch.arange(hidden_size, dtype=torch.float32).reshape(1, -1)
    expected = torch.sin(ids * 0.017 + dims * 0.013) / (hidden_size**0.5)

    torch.testing.assert_close(actual, expected)


def test_build_mtgr_visible_mask_four_segment_rules():
    offsets = torch.tensor([0, 2, 5, 7, 9], dtype=torch.int32)
    rules = torch.tensor([0, 1, 0, 2], dtype=torch.int32)

    mask = build_mtgr_visible_mask(offsets, rules)

    expected_rows = [
        [0],
        [0, 1],
        [0, 1, 2, 3, 4],
        [0, 1, 2, 3, 4],
        [0, 1, 2, 3, 4],
        [0, 1, 2, 3, 4, 5],
        [0, 1, 2, 3, 4, 5, 6],
        [0, 1, 2, 3, 4, 5, 6, 7],
        [0, 1, 2, 3, 4, 5, 6, 8],
    ]
    expected = torch.zeros((9, 9), dtype=torch.bool)
    for q, visible_keys in enumerate(expected_rows):
        expected[q, visible_keys] = True

    torch.testing.assert_close(mask, expected)


def test_build_mtgr_visible_mask_validates_segments():
    with pytest.raises(ValueError, match="segment_rules length"):
        build_mtgr_visible_mask(torch.tensor([0, 2, 4]), torch.tensor([0, 1, 2]))

    with pytest.raises(ValueError, match="start at 0"):
        build_mtgr_visible_mask(torch.tensor([1, 2]), torch.tensor([0]))

    with pytest.raises(ValueError, match="only supports"):
        build_mtgr_visible_mask(torch.tensor([0, 2]), torch.tensor([3]))


def test_mtgr_token_mask_attention_accepts_cached_prefix_kv():
    torch.manual_seed(20260520)
    query = torch.randn(2, 1, 4)
    key = torch.randn(5, 1, 4)
    value = torch.randn(5, 1, 4)
    visible = torch.tensor(
        [
            [True, True, True, False, False],
            [True, False, True, True, False],
        ]
    )

    actual = mtgr_token_mask_attention(query, key, value, visible)

    scores = torch.einsum("qhd,khd->hqk", query, key) * (4**-0.5)
    scores = scores.masked_fill(~visible.unsqueeze(0), -float("inf"))
    expected = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), value)
    torch.testing.assert_close(actual, expected.reshape(2, 4))


def test_mtgr_token_mask_attention_supports_gqa():
    torch.manual_seed(20260520)
    query = torch.randn(3, 4, 2)
    key = torch.randn(5, 2, 2)
    value = torch.randn(5, 2, 2)
    visible = torch.tensor(
        [
            [True, True, False, False, False],
            [True, False, True, True, False],
            [True, True, True, False, True],
        ]
    )

    actual = mtgr_token_mask_attention(query, key, value, visible)

    expanded_key = key.repeat_interleave(2, dim=1)
    expanded_value = value.repeat_interleave(2, dim=1)
    scores = torch.einsum("qhd,khd->hqk", query, expanded_key) * (2**-0.5)
    scores = scores.masked_fill(~visible.unsqueeze(0), -float("inf"))
    expected = torch.einsum(
        "hqk,khd->qhd", torch.softmax(scores, dim=-1), expanded_value
    )
    torch.testing.assert_close(actual, expected.reshape(3, 8))


def test_qwen3_next_rms_norm_matches_xllm_one_plus_weight():
    norm = Qwen3NextRMSNorm(2, eps=0.0)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([0.5, -0.25]))
    hidden_states = torch.tensor([[3.0, 4.0], [5.0, 12.0]], dtype=torch.float32)

    actual = norm(hidden_states)

    variance = torch.mean(hidden_states.pow(2), dim=-1, keepdim=True)
    expected = hidden_states * torch.rsqrt(variance) * torch.tensor([1.5, 0.75])
    torch.testing.assert_close(actual, expected)


def test_mtgr_config_parameter_specs_follow_config_json_shapes():
    config = MTGRConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
    )
    specs = mtgr_config_parameter_specs(config)

    assert specs["model.post_mlp.gate_proj.weight"].shape == (16, 8)
    assert specs["model.post_mlp.up_proj.weight"].shape == (16, 8)
    assert specs["model.post_mlp.down_proj.weight"].shape == (8, 16)
    assert specs["model.layers.0.self_attn.q_proj.weight"].shape == (8, 8)
    assert specs["model.layers.0.self_attn.k_proj.weight"].shape == (8, 8)
    assert specs["model.layers.0.self_attn.o_proj.weight"].shape == (8, 8)

    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))
    model = MTGRForConditionalGeneration(vllm_config=vllm_config)
    state_shapes = {
        name: tuple(tensor.shape)
        for name, tensor in model.state_dict().items()
    }
    for name, spec in specs.items():
        assert state_shapes[name] == spec.shape


def test_mtgr_token_input_segments_are_normalized():
    inputs = tokens_input(
        [1, 2, 3, 4],
        segment_offsets=[0, 2, 3, 4],
        segment_rules=[0, 1, 2],
    )

    offsets, rules = InputProcessor._get_mtgr_segments(inputs)

    assert offsets == [0, 2, 3, 4]
    assert rules == [0, 1, 2]


def test_mtgr_token_input_accepts_explicit_aliases():
    inputs = {
        "type": "token",
        "prompt_token_ids": [1, 2, 3, 4],
        "mtgr_segment_offsets": [0, 1, 3, 4],
        "mtgr_segment_rules": [0, 1, 2],
    }

    offsets, rules = InputProcessor._get_mtgr_segments(inputs)

    assert offsets == [0, 1, 3, 4]
    assert rules == [0, 1, 2]


def test_mtgr_renderer_preserves_segment_fields_for_llm_generate_path():
    renderer = _MTGRSegmentRenderer()

    engine_input = renderer._process_tokens(
        {
            "prompt_token_ids": [1, 2, 3, 4],
            "segment_offsets": [0, 1, 3, 4],
            "segment_rules": [0, 1, 2],
        }
    )

    assert engine_input["segment_offsets"] == [0, 1, 3, 4]
    assert engine_input["segment_rules"] == [0, 1, 2]


def test_mtgr_request_segment_metadata_reaches_scheduler_output():
    engine_request = EngineCoreRequest(
        request_id="mtgr-req",
        prompt_token_ids=[1, 2, 3, 4],
        prompt_embeds=None,
        prompt_is_token_ids=None,
        mtgr_segment_offsets=[0, 1, 3, 4],
        mtgr_segment_rules=[0, 1, 2],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )

    request = Request.from_engine_core_request(engine_request, block_hasher=None)
    new_request_data = NewRequestData.from_request(request, block_ids=([],))

    assert request.mtgr_segment_offsets == [0, 1, 3, 4]
    assert request.mtgr_segment_rules == [0, 1, 2]
    assert new_request_data.mtgr_segment_offsets == [0, 1, 3, 4]
    assert new_request_data.mtgr_segment_rules == [0, 1, 2]


def test_mtgr_input_validation_allows_synthetic_token_ids():
    processor = InputProcessor.__new__(InputProcessor)
    processor.skip_prompt_length_check = False
    processor.supports_mm_inputs = False
    processor.mm_encoder_cache_size = 0
    processor.renderer = SimpleNamespace(tokenizer=SimpleNamespace(max_token_id=31))
    processor.model_config = SimpleNamespace(
        architectures=["MTGRForConditionalGeneration"],
        max_model_len=8,
        runner_type="generate",
        get_vocab_size=lambda: 32,
    )

    prompt = {"type": "token", "prompt_token_ids": [1, 610000, 620000]}

    processor._validate_model_input(prompt, prompt_type="decoder")

    processor.model_config = SimpleNamespace(
        architectures=["OtherForCausalLM"],
        max_model_len=8,
        runner_type="generate",
        get_vocab_size=lambda: 32,
    )
    with pytest.raises(ValueError, match="out of vocabulary"):
        processor._validate_model_input(prompt, prompt_type="decoder")


def test_mtgr_small_model_forward_with_logical_segments():
    config = MTGRConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))
    model = MTGRForConditionalGeneration(vllm_config=vllm_config)

    token_ids = torch.arange(6, dtype=torch.long)
    mtgr_inputs = MTGRInputs(
        token_ids=token_ids,
        segment_offsets=torch.tensor([0, 2, 4, 5, 6], dtype=torch.int32),
        segment_rules=torch.tensor([0, 1, 0, 2], dtype=torch.int32),
    )

    hidden_states = model(
        input_ids=token_ids,
        positions=torch.arange(6),
        mtgr_inputs=mtgr_inputs,
    )

    assert hidden_states.shape == (6, config.hidden_size)
    logits = model.compute_logits(hidden_states)
    assert logits.shape == (6, config.vocab_size)


def test_mtgr_model_prefix_cache_matches_full_forward_suffix():
    config = MTGRConfig(
        vocab_size=64,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))
    model = MTGRForConditionalGeneration(vllm_config=vllm_config)

    token_ids = torch.arange(8, dtype=torch.long)
    segment_offsets = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32)
    segment_rules = torch.tensor([0, 1, 0, 2], dtype=torch.int32)
    full_hidden = model(
        input_ids=token_ids,
        positions=torch.arange(8),
        segment_offsets=segment_offsets,
        segment_rules=segment_rules,
        full_token_ids=token_ids,
        matched_prefix=0,
    )

    matched_prefix = 4
    suffix_hidden = model(
        input_ids=token_ids[matched_prefix:],
        positions=torch.arange(matched_prefix, 8),
        segment_offsets=segment_offsets,
        segment_rules=segment_rules,
        full_token_ids=token_ids,
        matched_prefix=matched_prefix,
    )

    torch.testing.assert_close(suffix_hidden, full_hidden[matched_prefix:])


def test_mtgr_model_batched_prefix_cache_matches_full_forward_suffixes():
    config = MTGRConfig(
        vocab_size=96,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))
    model = MTGRForConditionalGeneration(vllm_config=vllm_config)

    token_ids_a = torch.arange(8, dtype=torch.long)
    token_ids_b = torch.arange(20, 27, dtype=torch.long)
    offsets_a = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32)
    offsets_b = torch.tensor([0, 1, 4, 5, 7], dtype=torch.int32)
    rules = torch.tensor([0, 1, 0, 2], dtype=torch.int32)

    full_hidden = model(
        input_ids=torch.cat([token_ids_a, token_ids_b]),
        positions=torch.arange(15),
        mtgr_batch=[
            {
                "segment_offsets": offsets_a,
                "segment_rules": rules,
                "full_token_ids": token_ids_a,
                "matched_prefix": 0,
                "live_len": token_ids_a.numel(),
            },
            {
                "segment_offsets": offsets_b,
                "segment_rules": rules,
                "full_token_ids": token_ids_b,
                "matched_prefix": 0,
                "live_len": token_ids_b.numel(),
            },
        ],
    )

    matched_prefix_a = 4
    matched_prefix_b = 3
    suffix_hidden = model(
        input_ids=torch.cat(
            [token_ids_a[matched_prefix_a:], token_ids_b[matched_prefix_b:]]
        ),
        positions=torch.arange(9),
        mtgr_batch=[
            {
                "segment_offsets": offsets_a,
                "segment_rules": rules,
                "full_token_ids": token_ids_a,
                "matched_prefix": matched_prefix_a,
                "live_len": token_ids_a.numel() - matched_prefix_a,
            },
            {
                "segment_offsets": offsets_b,
                "segment_rules": rules,
                "full_token_ids": token_ids_b,
                "matched_prefix": matched_prefix_b,
                "live_len": token_ids_b.numel() - matched_prefix_b,
            },
        ],
    )

    expected = torch.cat(
        [
            full_hidden[: token_ids_a.numel()][matched_prefix_a:],
            full_hidden[token_ids_a.numel() :][matched_prefix_b:],
        ]
    )
    torch.testing.assert_close(suffix_hidden, expected)


def test_mtgr_model_missing_prefix_cache_recomputes_full_suffix():
    config = MTGRConfig(
        vocab_size=64,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))
    model = MTGRForConditionalGeneration(vllm_config=vllm_config)
    token_ids = torch.arange(6, dtype=torch.long)

    full_hidden = model(
        input_ids=token_ids,
        positions=torch.arange(6),
        segment_offsets=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
        segment_rules=torch.tensor([0, 1, 2], dtype=torch.int32),
        full_token_ids=token_ids,
        matched_prefix=0,
    )
    fresh_model = MTGRForConditionalGeneration(vllm_config=vllm_config)
    fresh_model.load_state_dict(model.state_dict())
    suffix_hidden = fresh_model(
        input_ids=token_ids[2:],
        positions=torch.arange(2, 6),
        segment_offsets=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
        segment_rules=torch.tensor([0, 1, 2], dtype=torch.int32),
        full_token_ids=token_ids,
        matched_prefix=2,
    )

    torch.testing.assert_close(suffix_hidden, full_hidden[2:])


def test_mtgr_block_hash_makes_target_segment_request_unique():
    hash_fn = lambda obj: repr(obj).encode("utf-8")
    init_none_hash(hash_fn)
    hasher = get_request_block_hasher(
        1,
        hash_fn,
    )

    req1 = Request(
        request_id="mtgr-a",
        prompt_token_ids=[10, 11, 12, 13],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        mtgr_segment_offsets=[0, 2, 4],
        mtgr_segment_rules=[0, 2],
        block_hasher=hasher,
    )
    req2 = Request(
        request_id="mtgr-b",
        prompt_token_ids=[10, 11, 12, 13],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        mtgr_segment_offsets=[0, 2, 4],
        mtgr_segment_rules=[0, 2],
        block_hasher=hasher,
    )

    assert req1.block_hashes[:2] == req2.block_hashes[:2]
    assert req1.block_hashes[2:] != req2.block_hashes[2:]


def test_mtgr_model_applies_final_post_mlp_after_norm():
    class AddOnePostMLP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.called = False

        def forward(self, hidden_states):
            self.called = True
            return hidden_states + 1.0

    config = MTGRConfig(
        vocab_size=32,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))
    model = MTGRForConditionalGeneration(vllm_config=vllm_config)
    post_mlp = AddOnePostMLP()
    model.model.post_mlp = post_mlp

    token_ids = torch.arange(3, dtype=torch.long)
    mtgr_inputs = MTGRInputs(
        token_ids=token_ids,
        segment_offsets=torch.tensor([0, 3], dtype=torch.int32),
        segment_rules=torch.tensor([0], dtype=torch.int32),
    )
    hidden_states_before_final = fake_mtgr_embedding_lookup(
        token_ids,
        config.hidden_size,
        dtype=next(model.parameters()).dtype,
        device=next(model.parameters()).device,
    )
    expected = model.model.norm(hidden_states_before_final) + 1.0

    actual = model(
        input_ids=token_ids,
        positions=torch.arange(3),
        mtgr_inputs=mtgr_inputs,
    )

    assert post_mlp.called
    torch.testing.assert_close(actual, expected)


def test_mtgr_load_weights_fakes_all_config_weights_when_checkpoint_absent():
    config = MTGRConfig(
        vocab_size=32,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))
    model = MTGRForConditionalGeneration(vllm_config=vllm_config)
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(1.0)

    loaded_weights = model.load_weights([])

    config_weight_names = set(mtgr_config_parameter_specs(config))
    assert config_weight_names <= loaded_weights
    for name, param in model.named_parameters():
        if name in config_weight_names:
            torch.testing.assert_close(param, torch.zeros_like(param))


def test_mtgr_load_weights_fakes_missing_config_weights_from_real_checkpoint():
    config = MTGRConfig(
        vocab_size=32,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))
    model = MTGRForConditionalGeneration(vllm_config=vllm_config)
    post_mlp_names = {
        name
        for name, _ in model.named_parameters()
        if name.startswith("model.post_mlp.")
    }
    assert post_mlp_names

    weights = [
        (name, tensor.clone())
        for name, tensor in model.state_dict().items()
        if name not in post_mlp_names
    ]
    weights.append(("model.layers.10.input_layernorm.weight", torch.ones(4)))

    loaded_weights = model.load_weights(weights)

    config_weight_names = set(mtgr_config_parameter_specs(config))
    assert config_weight_names <= loaded_weights
    for name in post_mlp_names:
        torch.testing.assert_close(
            dict(model.named_parameters())[name],
            torch.zeros_like(dict(model.named_parameters())[name]),
        )


def test_mtgr_default_loader_allows_config_only_fake_path(tmp_path):
    config = MTGRConfig(
        vocab_size=32,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))
    model = MTGRForConditionalGeneration(vllm_config=vllm_config)
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")

    loader = DefaultModelLoader(LoadConfig(load_format="auto"))
    model_config = SimpleNamespace(model=str(tmp_path), revision=None)

    assert list(loader.get_all_weights(model_config, model)) == []
