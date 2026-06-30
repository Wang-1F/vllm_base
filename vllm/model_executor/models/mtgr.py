# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Baseline MTGR model with full logical token-mask attention.

This is intentionally a correctness-first implementation. It mirrors the MTGR
logical segment rules and implements a conservative MTGR prefix-cache baseline:
prefix K/V is read from a model-local cache, all live K/V is written back
including the target segment, and no MTGR-specific writeback optimization is
applied. Rotary and Hopper ragged kernels remain intentionally disabled.
"""

import hashlib
import itertools
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheSpec, get_kv_quant_mode
from vllm.v1.utils import mtgr_nvtx_range

MTGR_RULE_CAUSAL = 0
MTGR_RULE_FULL = 1
MTGR_RULE_DIAG = 2

logger = init_logger(__name__)


@dataclass(frozen=True)
class MTGRInputs:
    token_ids: torch.Tensor
    segment_offsets: torch.Tensor
    segment_rules: torch.Tensor
    full_token_ids: torch.Tensor | None = None
    matched_prefix: int = 0


@dataclass(frozen=True)
class MTGRAttentionMetadata:
    visible_mask: torch.Tensor
    total_len: int
    matched_prefix: int = 0
    cache_key: tuple[int, ...] | None = None
    flashinfer_prefill_wrapper: object | None = None
    qo_indptr: torch.Tensor | None = None
    kv_indptr: torch.Tensor | None = None
    live_lens: tuple[int, ...] = ()
    total_lens: tuple[int, ...] = ()
    matched_prefixes: tuple[int, ...] = ()
    cache_keys: tuple[tuple[int, ...] | None, ...] = ()
    visible_masks: tuple[torch.Tensor, ...] = ()


@dataclass(frozen=True)
class _MTGRBatchItem:
    input_ids: torch.Tensor | None
    inputs_embeds: torch.Tensor | None
    segment_offsets: torch.Tensor
    segment_rules: torch.Tensor
    full_token_ids: torch.Tensor | None
    cache_key: tuple[int, ...] | None
    total_len: int
    live_len: int
    matched_prefix: int
    output_start: int
    output_len: int


@dataclass(frozen=True)
class MTGRParameterSpec:
    name: str
    shape: tuple[int, ...]
    config_fields: tuple[str, ...]


def mtgr_config_parameter_specs(config) -> dict[str, MTGRParameterSpec]:
    """Map MTGR checkpoint parameters to shapes derived from config.json."""
    hidden_size = int(config.hidden_size)
    intermediate_size = int(config.intermediate_size)
    num_layers = int(config.num_hidden_layers)
    num_heads = int(config.num_attention_heads)
    num_kv_heads = int(getattr(config, "num_key_value_heads", num_heads))
    head_dim = int(getattr(config, "head_dim", hidden_size // num_heads))
    vocab_size = int(config.vocab_size)
    attention_bias = bool(getattr(config, "attention_bias", False))

    specs: dict[str, MTGRParameterSpec] = {}

    def add(
        name: str,
        shape: tuple[int, ...],
        config_fields: tuple[str, ...],
    ) -> None:
        specs[name] = MTGRParameterSpec(
            name=name,
            shape=shape,
            config_fields=config_fields,
        )

    hidden_fields = ("hidden_size",)
    mlp_fields = ("hidden_size", "intermediate_size", "hidden_act")
    q_fields = ("hidden_size", "num_attention_heads", "head_dim")
    kv_fields = ("hidden_size", "num_key_value_heads", "head_dim")
    vocab_fields = ("vocab_size", "hidden_size")

    add("model.embed_tokens.weight", (vocab_size, hidden_size), vocab_fields)
    for layer_id in range(num_layers):
        prefix = f"model.layers.{layer_id}"
        add(f"{prefix}.input_layernorm.weight", (hidden_size,), hidden_fields)
        add(
            f"{prefix}.self_attn.q_proj.weight",
            (num_heads * head_dim, hidden_size),
            q_fields,
        )
        add(
            f"{prefix}.self_attn.k_proj.weight",
            (num_kv_heads * head_dim, hidden_size),
            kv_fields,
        )
        add(
            f"{prefix}.self_attn.v_proj.weight",
            (num_kv_heads * head_dim, hidden_size),
            kv_fields,
        )
        if attention_bias:
            add(f"{prefix}.self_attn.q_proj.bias", (num_heads * head_dim,), q_fields)
            add(
                f"{prefix}.self_attn.k_proj.bias",
                (num_kv_heads * head_dim,),
                kv_fields,
            )
            add(
                f"{prefix}.self_attn.v_proj.bias",
                (num_kv_heads * head_dim,),
                kv_fields,
            )
        add(
            f"{prefix}.self_attn.o_proj.weight",
            (hidden_size, num_heads * head_dim),
            q_fields,
        )
        add(f"{prefix}.self_attn.q_norm.weight", (head_dim,), ("head_dim",))
        add(f"{prefix}.self_attn.k_norm.weight", (head_dim,), ("head_dim",))
        add(
            f"{prefix}.post_attention_layernorm.weight",
            (hidden_size,),
            hidden_fields,
        )
        add(
            f"{prefix}.mlp.gate_proj.weight",
            (intermediate_size, hidden_size),
            mlp_fields,
        )
        add(
            f"{prefix}.mlp.up_proj.weight",
            (intermediate_size, hidden_size),
            mlp_fields,
        )
        add(
            f"{prefix}.mlp.down_proj.weight",
            (hidden_size, intermediate_size),
            mlp_fields,
        )

    add("model.norm.weight", (hidden_size,), hidden_fields)
    add(
        "model.post_mlp.gate_proj.weight",
        (intermediate_size, hidden_size),
        mlp_fields,
    )
    add(
        "model.post_mlp.up_proj.weight",
        (intermediate_size, hidden_size),
        mlp_fields,
    )
    add(
        "model.post_mlp.down_proj.weight",
        (hidden_size, intermediate_size),
        mlp_fields,
    )
    add("lm_head.weight", (vocab_size, hidden_size), vocab_fields)
    return specs


class Qwen3NextRMSNorm(nn.Module):
    """xLLM-compatible Qwen3-Next RMSNorm.

    xLLM's `Qwen3NextRMSNorm` stores the learned parameter as a delta and applies
    `(1 + weight)` after fp32 RMS normalization. PyTorch's `nn.RMSNorm` applies
    `weight` directly, so using it here changes MTGR model semantics.
    """

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps
        self._effective_weight_cache: torch.Tensor | None = None
        self._effective_weight_version = -1
        self._qk_weight_cache: torch.Tensor | None = None
        self._qk_weight_version = -1

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        qk_norm_impl = os.environ.get("MTGR_VLLM_QK_NORM_IMPL", "custom").lower()
        is_target_qk_norm = (
            input.is_cuda
            and input.dtype == torch.bfloat16
            and input.dim() == 3
            and input.shape[-1] == 128
            and input.stride(-1) == 1
        )
        if qk_norm_impl not in ("custom", "xllm", "rms_norm", "torch"):
            raise ValueError(
                "MTGR_VLLM_QK_NORM_IMPL must be one of "
                "custom/xllm/rms_norm/torch, got "
                f"{qk_norm_impl!r}"
            )
        if (
            is_target_qk_norm
            and qk_norm_impl in ("custom", "xllm")
        ):
            from vllm import _custom_ops as ops

            if not hasattr(torch.ops._C, "mtgr_qk_norm_strided_bf16_hd128"):
                raise RuntimeError(
                    "MTGR CUDA bf16 head_dim=128 base requires "
                    "_C.mtgr_qk_norm_strided_bf16_hd128; rebuild vLLM _C "
                    "instead of falling back to generic RMSNorm."
                )

            weight_version = self.weight._version
            qk_weight = self._qk_weight_cache
            if (
                qk_weight is None
                or self._qk_weight_version != weight_version
                or qk_weight.device != input.device
                or qk_weight.dtype != input.dtype
            ):
                qk_weight = self.weight.detach().to(
                    device=input.device, dtype=input.dtype
                )
                self._qk_weight_cache = qk_weight
                self._qk_weight_version = weight_version
            output = torch.empty(
                input.shape,
                device=input.device,
                dtype=input.dtype,
            )
            ops.mtgr_qk_norm_strided_bf16_hd128(
                output,
                input,
                qk_weight,
                self.eps,
            )
            return output

        if (
            input.is_cuda
            and input.dtype in (torch.float16, torch.bfloat16)
            and not (is_target_qk_norm and qk_norm_impl == "torch")
        ):
            try:
                from vllm import _custom_ops as ops

                weight_version = self.weight._version
                effective_weight = self._effective_weight_cache
                if (
                    effective_weight is None
                    or self._effective_weight_version != weight_version
                    or effective_weight.device != input.device
                    or effective_weight.dtype != input.dtype
                ):
                    effective_weight = (
                        self.weight.detach().to(device=input.device, dtype=input.dtype)
                        + 1.0
                    )
                    self._effective_weight_cache = effective_weight
                    self._effective_weight_version = weight_version
                output = torch.empty_like(input)
                ops.rms_norm(
                    output,
                    input.contiguous(),
                    effective_weight,
                    self.eps,
                )
                return output
            except Exception:
                logger.warning_once(
                    "MTGR Qwen3NextRMSNorm CUDA fast path failed; "
                    "falling back to torch implementation."
                )
        input_dtype = input.dtype
        input_fp32 = input.to(torch.float32)
        variance = torch.mean(input_fp32.pow(2), dim=-1, keepdim=True)
        normalized = input_fp32 * torch.rsqrt(variance + self.eps)
        output = normalized * (1.0 + self.weight.to(torch.float32))
        return output.to(input_dtype)


def _xllm_residual_add(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    if hidden_states.dtype == torch.bfloat16:
        return (hidden_states.to(torch.float32) + residual.to(torch.float32)).to(
            torch.bfloat16
        )
    return hidden_states + residual


def _as_1d_tensor(name: str, tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dim() == 2 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.dim() != 1:
        raise ValueError(
            f"{name} must be 1D or [1, N], got shape {tuple(tensor.shape)}"
        )
    return tensor


def _canonical_segments(
    segment_offsets: torch.Tensor,
    segment_rules: torch.Tensor,
    *,
    device: torch.device | None = None,
    expected_total_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = _as_1d_tensor("segment_offsets", segment_offsets)
    rules = _as_1d_tensor("segment_rules", segment_rules)

    if device is None:
        device = offsets.device
    offsets = offsets.to(device=device, dtype=torch.long)
    rules = rules.to(device=device, dtype=torch.long)

    if offsets.numel() < 2:
        raise ValueError("segment_offsets must contain at least two entries")
    if rules.numel() != offsets.numel() - 1:
        raise ValueError(
            "segment_rules length must equal len(segment_offsets) - 1, "
            f"got {rules.numel()} and {offsets.numel()}"
        )
    if offsets[0].item() != 0:
        raise ValueError("segment_offsets must start at 0")
    if not torch.all(offsets[1:] >= offsets[:-1]).item():
        raise ValueError("segment_offsets must be monotonically nondecreasing")
    if not torch.all((rules >= 0) & (rules <= 2)).item():
        raise ValueError("segment_rules only supports 0=causal, 1=full, 2=diag")
    if expected_total_len is not None and offsets[-1].item() != expected_total_len:
        raise ValueError(
            "segment_offsets[-1] must equal total token length, "
            f"got {offsets[-1].item()} and {expected_total_len}"
        )

    return offsets, rules


def fake_mtgr_embedding_lookup(
    token_ids: torch.Tensor,
    hidden_size: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    with mtgr_nvtx_range(1, "MTGR/vllm/model/fake_embedding"):
        token_ids = _as_1d_tensor("token_ids", token_ids).to(device=device)
        ids = token_ids.to(torch.float32).reshape(-1, 1)
        dims = torch.arange(hidden_size, device=device, dtype=torch.float32).reshape(
            1, -1
        )
        hidden_states = torch.sin(ids * 0.017 + dims * 0.013) / math.sqrt(hidden_size)
        return hidden_states.to(dtype)


def build_mtgr_visible_mask(
    segment_offsets: torch.Tensor,
    segment_rules: torch.Tensor,
    *,
    device: torch.device | None = None,
    expected_total_len: int | None = None,
) -> torch.Tensor:
    with mtgr_nvtx_range(1, "MTGR/vllm/mask_build/full_visible_mask"):
        with mtgr_nvtx_range(2, "MTGR/vllm/mask_build/canonical_segments"):
            offsets, rules = _canonical_segments(
                segment_offsets,
                segment_rules,
                device=device,
                expected_total_len=expected_total_len,
            )
        total_len = int(offsets[-1].item())
        q_pos = torch.arange(total_len, device=offsets.device).reshape(total_len, 1)
        k_pos = torch.arange(total_len, device=offsets.device).reshape(1, total_len)
        visible = torch.zeros(
            (total_len, total_len), device=offsets.device, dtype=torch.bool
        )

        for start, end, rule in zip(
            offsets[:-1].tolist(), offsets[1:].tolist(), rules.tolist()
        ):
            q_in_segment = (q_pos >= start) & (q_pos < end)
            if rule == MTGR_RULE_CAUSAL:
                rule_visible = k_pos <= q_pos
            elif rule == MTGR_RULE_FULL:
                rule_visible = k_pos < end
            elif rule == MTGR_RULE_DIAG:
                rule_visible = (k_pos < start) | (k_pos == q_pos)
            else:
                raise AssertionError(f"unexpected MTGR rule after validation: {rule}")
            visible |= q_in_segment & rule_visible

        return visible


def build_mtgr_live_visible_mask(
    segment_offsets: torch.Tensor,
    segment_rules: torch.Tensor,
    *,
    total_len: int,
    matched_prefix: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    with mtgr_nvtx_range(1, "MTGR/vllm/mask_build/live_visible_mask"):
        with mtgr_nvtx_range(2, "MTGR/vllm/mask_build/canonical_segments"):
            offsets, rules = _canonical_segments(
                segment_offsets,
                segment_rules,
                device=device,
                expected_total_len=total_len,
            )
        if not (0 <= matched_prefix <= total_len):
            raise ValueError(
                "matched_prefix must be in [0, total_len], "
                f"got {matched_prefix} for total_len={total_len}"
            )
        live_len = total_len - matched_prefix
        q_pos = torch.arange(
            matched_prefix,
            total_len,
            device=offsets.device,
        ).reshape(live_len, 1)
        k_pos = torch.arange(total_len, device=offsets.device).reshape(1, total_len)
        visible = torch.zeros(
            (live_len, total_len), device=offsets.device, dtype=torch.bool
        )

        for start, end, rule in zip(
            offsets[:-1].tolist(), offsets[1:].tolist(), rules.tolist()
        ):
            q_in_segment = (q_pos >= start) & (q_pos < end)
            if rule == MTGR_RULE_CAUSAL:
                rule_visible = k_pos <= q_pos
            elif rule == MTGR_RULE_FULL:
                rule_visible = k_pos < end
            elif rule == MTGR_RULE_DIAG:
                rule_visible = (k_pos < start) | (k_pos == q_pos)
            else:
                raise AssertionError(f"unexpected MTGR rule after validation: {rule}")
            visible |= q_in_segment & rule_visible

        return visible.contiguous()


def mtgr_token_mask_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    visible_mask: torch.Tensor,
    *,
    sm_scale: float | None = None,
) -> torch.Tensor:
    if query.dim() != 3 or key.dim() != 3 or value.dim() != 3:
        raise ValueError("query, key, and value must have shape [seq, heads, head_dim]")
    if key.shape != value.shape:
        raise ValueError("key and value must have identical shapes")
    q_heads = query.shape[1]
    kv_heads = key.shape[1]
    head_dim = query.shape[2]
    if value.shape[1:] != key.shape[1:]:
        raise ValueError(
            "baseline MTGR attention requires key and value to have matching "
            "heads/head_dim"
        )
    if key.shape[2] != head_dim:
        raise ValueError(
            "baseline MTGR attention requires query and key/value head_dim to match"
        )
    if q_heads % kv_heads != 0:
        raise ValueError(
            "baseline MTGR attention requires query heads to be a multiple of "
            f"KV heads, got query_heads={q_heads}, kv_heads={kv_heads}"
        )
    q_len = query.shape[0]
    k_len = key.shape[0]
    if visible_mask.shape != (q_len, k_len):
        raise ValueError(
            "visible_mask must have shape [query_len, key_len], "
            f"got {tuple(visible_mask.shape)} for query_len={q_len}, key_len={k_len}"
        )

    scale = head_dim**-0.5 if sm_scale is None else sm_scale
    if q_heads != kv_heads:
        group_size = q_heads // kv_heads
        key = key.repeat_interleave(group_size, dim=1)
        value = value.repeat_interleave(group_size, dim=1)

    with mtgr_nvtx_range(1, "MTGR/vllm/attention/torch_mask_attention"):
        scores = torch.einsum(
            "qhd,khd->hqk", query.to(torch.float32), key.to(torch.float32)
        )
        scores = scores * scale
        scores = scores.masked_fill(~visible_mask.unsqueeze(0), -float("inf"))
        attn = torch.softmax(scores, dim=-1)
        output = torch.einsum("hqk,khd->qhd", attn, value.to(attn.dtype))
        return output.to(query.dtype).reshape(q_len, -1)


class MTGRMLP(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError(
                f"Unsupported MTGR activation {config.hidden_act!r}; "
                "only silu is supported"
            )
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        with mtgr_nvtx_range(2, "MTGR/vllm/mlp/forward"):
            gate = F.silu(self.gate_proj(hidden_states))
            return self.down_proj(gate * self.up_proj(hidden_states))


class _MTGRDummyAttentionMetadata(AttentionMetadata):
    pass


class _MTGRDummyAttentionMetadataBuilder(
    AttentionMetadataBuilder[_MTGRDummyAttentionMetadata]
):
    def __init__(
        self,
        kv_cache_spec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata,
        fast_build: bool = False,
    ) -> _MTGRDummyAttentionMetadata:
        del common_prefix_len, common_attn_metadata, fast_build
        return _MTGRDummyAttentionMetadata()


class _MTGRDummyAttentionImpl(AttentionImpl[_MTGRDummyAttentionMetadata]):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = "decoder",
        kv_sharing_target_layer_name: str | None = None,
    ) -> None:
        del alibi_slopes, sliding_window, logits_soft_cap
        del attn_type, kv_sharing_target_layer_name
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype

    def forward(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: _MTGRDummyAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer, query, key, value, kv_cache, attn_metadata
        del output, output_scale, output_block_scale
        raise RuntimeError("MTGR dummy vLLM attention backend must not execute")


class _MTGRDummyAttentionBackend(AttentionBackend):
    forward_includes_kv_cache_update = False

    @staticmethod
    def get_name() -> str:
        return "MTGR_DUMMY"

    @staticmethod
    def get_impl_cls() -> type[AttentionImpl]:
        return _MTGRDummyAttentionImpl

    @staticmethod
    def get_builder_cls():
        return _MTGRDummyAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        del cache_dtype_str
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        return (0, 1, 2, 3, 4, 5) if include_num_layers_dimension else (0, 1, 2, 3, 4)


class _MTGRKVCacheAnchor(nn.Module, AttentionLayerBase):
    """Expose MTGR layers to vLLM prefix-cache scheduling without using vLLM attention."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig | None,
        prefix: str,
        num_kv_heads: int,
        head_dim: int,
    ) -> None:
        super().__init__()
        self.layer_name = prefix
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kv_cache = torch.tensor([])
        self._vllm_config = vllm_config
        self._attn_backend: type[AttentionBackend] | None = None
        self._kv_cache_dtype = "auto"
        self._kv_cache_torch_dtype = torch.get_default_dtype()

        if (
            vllm_config is None
            or not hasattr(vllm_config, "cache_config")
            or not hasattr(vllm_config, "compilation_config")
        ):
            return

        cache_config = vllm_config.cache_config
        kv_cache_dtype = cache_config.cache_dtype
        self._kv_cache_dtype = kv_cache_dtype
        self._kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            kv_cache_dtype, vllm_config.model_config
        )
        self._attn_backend = _MTGRDummyAttentionBackend
        static_forward_context = vllm_config.compilation_config.static_forward_context
        if prefix in static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_forward_context[prefix] = self

    def get_attn_backend(self) -> type[AttentionBackend]:
        if self._attn_backend is None:
            raise RuntimeError("MTGR KV cache anchor was not registered with vLLM")
        return self._attn_backend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        if self._attn_backend is None:
            return None
        return FullAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self._kv_cache_torch_dtype,
            kv_quant_mode=get_kv_quant_mode(self._kv_cache_dtype),
        )


class MTGRAttention(nn.Module):
    def __init__(
        self,
        config,
        *,
        vllm_config: VllmConfig | None = None,
        layer_idx: int | None = None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = getattr(config, "num_key_value_heads", self.num_heads)

        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        bias = getattr(config, "attention_bias", False)

        self.q_proj = nn.Linear(self.hidden_size, self.q_size, bias=bias)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_size, bias=bias)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_size, bias=bias)
        self.o_proj = nn.Linear(self.q_size, self.hidden_size, bias=False)
        self.q_norm = Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.kv_cache_anchor = _MTGRKVCacheAnchor(
            vllm_config=vllm_config,
            prefix=prefix,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )
        self._kv_cache: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._kv_cache_order: list[tuple[int, ...]] = []
        self._max_kv_cache_entries = max(
            1, int(os.environ.get("MTGR_VLLM_KV_CACHE_ENTRIES", "4096"))
        )
        self._max_kv_cache_tokens = max(
            1, int(os.environ.get("MTGR_VLLM_KV_CACHE_TOKENS", "1048576"))
        )
        self._kv_cache_tokens = 0

    def _lookup_cached_prefix(
        self,
        cache_key: tuple[int, ...],
        matched_prefix: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if matched_prefix == 0:
            empty_shape = (0, self.num_kv_heads, self.head_dim)
            return (
                torch.empty(empty_shape, device=device, dtype=dtype),
                torch.empty(empty_shape, device=device, dtype=dtype),
            )

        prefix_key = cache_key[:matched_prefix]
        for stored_key, (cached_key, cached_value) in self._kv_cache.items():
            if (
                len(stored_key) >= matched_prefix
                and stored_key[:matched_prefix] == prefix_key
            ):
                return (
                    cached_key[:matched_prefix].to(device=device, dtype=dtype),
                    cached_value[:matched_prefix].to(device=device, dtype=dtype),
                )
        raise RuntimeError(
            "MTGR prefix-cache hit was scheduled but model-local K/V is missing "
            f"for matched_prefix={matched_prefix}, "
            f"layer_idx={self.layer_idx}, "
            f"cache_entries={len(self._kv_cache)}, "
            f"cache_tokens={self._kv_cache_tokens}"
        )

    def has_cached_prefix(
        self,
        cache_key: tuple[int, ...],
        matched_prefix: int,
    ) -> bool:
        if matched_prefix == 0:
            return True

        prefix_key = cache_key[:matched_prefix]
        for stored_key in self._kv_cache:
            if (
                len(stored_key) >= matched_prefix
                and stored_key[:matched_prefix] == prefix_key
            ):
                if stored_key in self._kv_cache_order:
                    self._kv_cache_order.remove(stored_key)
                    self._kv_cache_order.append(stored_key)
                return True
        return False

    def _store_full_sequence_kv(
        self,
        cache_key: tuple[int, ...],
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        old_entry = self._kv_cache.get(cache_key)
        if old_entry is not None:
            self._kv_cache_tokens -= int(old_entry[0].shape[0])
        self._kv_cache[cache_key] = (key.detach(), value.detach())
        self._kv_cache_tokens += int(key.shape[0])
        if cache_key in self._kv_cache_order:
            self._kv_cache_order.remove(cache_key)
        self._kv_cache_order.append(cache_key)
        while (
            len(self._kv_cache_order) > self._max_kv_cache_entries
            or self._kv_cache_tokens > self._max_kv_cache_tokens
        ):
            evicted = self._kv_cache_order.pop(0)
            evicted_entry = self._kv_cache.pop(evicted, None)
            if evicted_entry is not None:
                self._kv_cache_tokens -= int(evicted_entry[0].shape[0])

    def _forward_batched(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: MTGRAttentionMetadata,
    ) -> torch.Tensor:
        live_lens = attn_metadata.live_lens
        total_lens = attn_metadata.total_lens
        matched_prefixes = attn_metadata.matched_prefixes
        cache_keys = attn_metadata.cache_keys
        if not live_lens:
            raise ValueError("MTGR batched attention requires live_lens")
        if not (
            len(live_lens)
            == len(total_lens)
            == len(matched_prefixes)
            == len(cache_keys)
        ):
            raise ValueError("MTGR batched attention metadata length mismatch")
        seq_len = hidden_states.shape[0]
        if sum(live_lens) != seq_len:
            raise ValueError(
                "MTGR batched live hidden state length mismatch, "
                f"got {seq_len} and expected {sum(live_lens)}"
            )

        with mtgr_nvtx_range(2, "MTGR/vllm/attention/batched_qkv_proj"):
            query = self.q_proj(hidden_states).view(
                seq_len, self.num_heads, self.head_dim
            )
            live_key = self.k_proj(hidden_states).view(
                seq_len, self.num_kv_heads, self.head_dim
            )
            live_value = self.v_proj(hidden_states).view(
                seq_len, self.num_kv_heads, self.head_dim
            )
        with mtgr_nvtx_range(2, "MTGR/vllm/attention/batched_qk_norm"):
            query = self.q_norm(query)
            live_key = self.k_norm(live_key)

        prefix_chunks: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        live_chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
        store_keys: list[tuple[int, ...] | None] = []
        store_total_lens: list[int] = []
        q_cursor = 0
        for live_len, total_len, matched_prefix, cache_key in zip(
            live_lens, total_lens, matched_prefixes, cache_keys
        ):
            if not (0 <= matched_prefix <= total_len):
                raise ValueError(
                    "matched_prefix must be in [0, total_len], "
                    f"got {matched_prefix} for total_len={total_len}"
                )
            if live_len != total_len - matched_prefix:
                raise ValueError(
                    "live_len must equal total_len - matched_prefix, "
                    f"got live_len={live_len}, total_len={total_len}, "
                    f"matched_prefix={matched_prefix}"
                )

            next_q_cursor = q_cursor + live_len
            item_key = live_key[q_cursor:next_q_cursor]
            item_value = live_value[q_cursor:next_q_cursor]
            prefix_pair = None
            if cache_key is not None:
                with mtgr_nvtx_range(1, "MTGR/vllm/kv_cache/batched_lookup_prefix"):
                    prefix_pair = self._lookup_cached_prefix(
                        cache_key,
                        matched_prefix,
                        device=hidden_states.device,
                        dtype=hidden_states.dtype,
                    )

            prefix_chunks.append(prefix_pair)
            live_chunks.append((item_key, item_value))
            store_keys.append(cache_key)
            store_total_lens.append(total_len)
            q_cursor = next_q_cursor

        # Resolve all scheduled prefix reads for this layer before any writeback.
        # Otherwise one item can evict another item's prefix inside the same batch
        # after the model-level all-layer precheck has already passed.
        key_chunks: list[torch.Tensor] = []
        value_chunks: list[torch.Tensor] = []
        for prefix_pair, live_pair, cache_key, total_len in zip(
            prefix_chunks,
            live_chunks,
            store_keys,
            store_total_lens,
        ):
            item_key, item_value = live_pair
            if prefix_pair is not None:
                prefix_key, prefix_value = prefix_pair
                with mtgr_nvtx_range(1, "MTGR/vllm/kv_cache/batched_concat_live_kv"):
                    item_key = torch.cat((prefix_key, item_key), dim=0)
                    item_value = torch.cat((prefix_value, item_value), dim=0)
                if item_key.shape[0] == total_len:
                    with mtgr_nvtx_range(
                        1, "MTGR/vllm/kv_cache/batched_store_full_sequence"
                    ):
                        self._store_full_sequence_kv(cache_key, item_key, item_value)

            if item_key.shape[0] != total_len:
                raise ValueError(
                    "MTGR batched key length must equal total_len, "
                    f"got {item_key.shape[0]} and {total_len}"
                )
            key_chunks.append(item_key)
            value_chunks.append(item_value)

        with mtgr_nvtx_range(1, "MTGR/vllm/attention/batched_concat_kv"):
            key = torch.cat(key_chunks, dim=0)
            value = torch.cat(value_chunks, dim=0)

        if attn_metadata.flashinfer_prefill_wrapper is not None:
            with mtgr_nvtx_range(1, "MTGR/vllm/flashinfer/batched_run"):
                attn_output = attn_metadata.flashinfer_prefill_wrapper.run(
                    query,
                    key,
                    value,
                ).reshape(seq_len, -1)
        else:
            if hidden_states.device.type == "cuda" and hidden_states.dtype in (
                torch.float16,
                torch.bfloat16,
            ):
                raise RuntimeError(
                    "MTGR CUDA base attention requires FlashInfer custom-mask "
                    "metadata; refusing to use torch token-mask fallback."
                )
            outputs: list[torch.Tensor] = []
            q_cursor = 0
            kv_cursor = 0
            for live_len, total_len, visible_mask in zip(
                live_lens,
                total_lens,
                attn_metadata.visible_masks,
            ):
                next_q_cursor = q_cursor + live_len
                next_kv_cursor = kv_cursor + total_len
                outputs.append(
                    mtgr_token_mask_attention(
                        query[q_cursor:next_q_cursor],
                        key[kv_cursor:next_kv_cursor],
                        value[kv_cursor:next_kv_cursor],
                        visible_mask,
                    )
                )
                q_cursor = next_q_cursor
                kv_cursor = next_kv_cursor
            attn_output = torch.cat(outputs, dim=0)

        with mtgr_nvtx_range(2, "MTGR/vllm/attention/batched_o_proj"):
            return self.o_proj(attn_output)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: MTGRAttentionMetadata,
    ) -> torch.Tensor:
        if attn_metadata.qo_indptr is not None:
            return self._forward_batched(hidden_states, attn_metadata)

        seq_len = hidden_states.shape[0]
        total_len = attn_metadata.total_len
        matched_prefix = attn_metadata.matched_prefix
        if not (0 <= matched_prefix <= total_len):
            raise ValueError(
                f"matched_prefix must be in [0, total_len], got {matched_prefix} "
                f"for total_len={total_len}"
            )
        if seq_len != total_len - matched_prefix:
            raise ValueError(
                "MTGR live hidden state length must equal total_len - matched_prefix, "
                f"got {seq_len}, total_len={total_len}, matched_prefix={matched_prefix}"
            )

        with mtgr_nvtx_range(2, "MTGR/vllm/attention/qkv_proj"):
            query = self.q_proj(hidden_states).view(
                seq_len, self.num_heads, self.head_dim
            )
            live_key = self.k_proj(hidden_states).view(
                seq_len, self.num_kv_heads, self.head_dim
            )
            live_value = self.v_proj(hidden_states).view(
                seq_len, self.num_kv_heads, self.head_dim
            )
        with mtgr_nvtx_range(2, "MTGR/vllm/attention/qk_norm"):
            query = self.q_norm(query)
            live_key = self.k_norm(live_key)

        if attn_metadata.cache_key is not None:
            with mtgr_nvtx_range(1, "MTGR/vllm/kv_cache/lookup_prefix"):
                prefix_key, prefix_value = self._lookup_cached_prefix(
                    attn_metadata.cache_key,
                    matched_prefix,
                    device=hidden_states.device,
                    dtype=hidden_states.dtype,
                )
            with mtgr_nvtx_range(1, "MTGR/vllm/kv_cache/concat_live_kv"):
                key = torch.cat((prefix_key, live_key), dim=0)
                value = torch.cat((prefix_value, live_value), dim=0)
            if key.shape[0] == total_len:
                with mtgr_nvtx_range(1, "MTGR/vllm/kv_cache/store_full_sequence"):
                    self._store_full_sequence_kv(attn_metadata.cache_key, key, value)
        else:
            key = live_key
            value = live_value

        if attn_metadata.flashinfer_prefill_wrapper is not None:
            with mtgr_nvtx_range(1, "MTGR/vllm/flashinfer/run"):
                attn_output = attn_metadata.flashinfer_prefill_wrapper.run(
                    query,
                    key,
                    value,
                ).reshape(seq_len, -1)
        else:
            if hidden_states.device.type == "cuda" and hidden_states.dtype in (
                torch.float16,
                torch.bfloat16,
            ):
                raise RuntimeError(
                    "MTGR CUDA base attention requires FlashInfer custom-mask "
                    "metadata; refusing to use torch token-mask fallback."
                )
            attn_output = mtgr_token_mask_attention(
                query,
                key,
                value,
                attn_metadata.visible_mask,
            )
        with mtgr_nvtx_range(2, "MTGR/vllm/attention/o_proj"):
            return self.o_proj(attn_output)


class MTGRDecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        *,
        vllm_config: VllmConfig | None = None,
        layer_idx: int,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.self_attn = MTGRAttention(
            config,
            vllm_config=vllm_config,
            layer_idx=layer_idx,
            prefix=f"model.layers.{layer_idx}.self_attn",
        )
        self.post_attention_layernorm = Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = MTGRMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: MTGRAttentionMetadata,
    ) -> torch.Tensor:
        with mtgr_nvtx_range(2, f"MTGR/vllm/model/layer_{self.layer_idx}"):
            residual = hidden_states
            with mtgr_nvtx_range(2, "MTGR/vllm/layer/input_layernorm"):
                hidden_states = self.input_layernorm(hidden_states)
            with mtgr_nvtx_range(2, "MTGR/vllm/layer/self_attention"):
                hidden_states = _xllm_residual_add(
                    self.self_attn(hidden_states, attn_metadata),
                    residual,
                )

            residual = hidden_states
            with mtgr_nvtx_range(2, "MTGR/vllm/layer/post_attention_layernorm"):
                hidden_states = self.post_attention_layernorm(hidden_states)
            with mtgr_nvtx_range(2, "MTGR/vllm/layer/mlp"):
                hidden_states = _xllm_residual_add(self.mlp(hidden_states), residual)
            return hidden_states


class MTGRModel(nn.Module):
    def __init__(
        self,
        config,
        *,
        vllm_config: VllmConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            MTGRDecoderLayer(config, vllm_config=vllm_config, layer_idx=layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_mlp = MTGRMLP(config)
        self._flashinfer_workspace: torch.Tensor | None = None
        self._flashinfer_prefill_wrapper: object | None = None
        self._prefix_cache_checks = 0
        self._prefix_cache_all_layer_hits = 0
        self._prefix_cache_full_recompute_fallbacks = 0
        self._prefix_cache_miss_log_count = 0
        self._prefix_cache_debug = os.environ.get(
            "MTGR_VLLM_PREFIX_CACHE_DEBUG", "1"
        ) != "0"
        self._prefix_cache_log_limit = max(
            0, int(os.environ.get("MTGR_VLLM_PREFIX_CACHE_LOG_LIMIT", "200"))
        )

    @staticmethod
    def _cache_key_digest(cache_key: tuple[int, ...]) -> str:
        digest = hashlib.blake2b(digest_size=8)
        for token_id in cache_key:
            digest.update(int(token_id).to_bytes(8, byteorder="little", signed=True))
        return digest.hexdigest()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        input_ids = _as_1d_tensor("input_ids", input_ids)
        return self.embed_tokens(input_ids)

    def _has_cached_prefix(
        self,
        cache_key: tuple[int, ...],
        matched_prefix: int,
    ) -> bool:
        if matched_prefix == 0:
            return True
        if not self.layers:
            return False
        self._prefix_cache_checks += 1
        missing_layers = [
            layer.layer_idx
            for layer in self.layers
            if not layer.self_attn.has_cached_prefix(cache_key, matched_prefix)
        ]
        if not missing_layers:
            self._prefix_cache_all_layer_hits += 1
            if (
                self._prefix_cache_debug
                and self._prefix_cache_all_layer_hits <= self._prefix_cache_log_limit
            ):
                logger.info(
                    "MTGR prefix-cache all-layer hit: matched_prefix=%d "
                    "cache_key_hash=%s checks=%d all_layer_hits=%d",
                    matched_prefix,
                    self._cache_key_digest(cache_key),
                    self._prefix_cache_checks,
                    self._prefix_cache_all_layer_hits,
                )
            return True

        self._prefix_cache_miss_log_count += 1
        if (
            self._prefix_cache_debug
            and self._prefix_cache_miss_log_count <= self._prefix_cache_log_limit
        ):
            logger.info(
                "MTGR prefix-cache all-layer miss: scheduler_matched_prefix=%d "
                "cache_key_hash=%s miss_layers=%s miss_count=%d checks=%d",
                matched_prefix,
                self._cache_key_digest(cache_key),
                missing_layers,
                len(missing_layers),
                self._prefix_cache_checks,
            )
        return False

    def _get_flashinfer_prefill_wrapper(self, device: torch.device) -> object:
        if (
            self._flashinfer_workspace is None
            or self._flashinfer_workspace.device != device
        ):
            with mtgr_nvtx_range(1, "MTGR/vllm/flashinfer/create_wrapper"):
                from flashinfer import BatchPrefillWithRaggedKVCacheWrapper

                self._flashinfer_workspace = torch.empty(
                    128 * 1024 * 1024,
                    dtype=torch.uint8,
                    device=device,
                )
                self._flashinfer_prefill_wrapper = BatchPrefillWithRaggedKVCacheWrapper(
                    self._flashinfer_workspace,
                    "NHD",
                )

        assert self._flashinfer_prefill_wrapper is not None
        return self._flashinfer_prefill_wrapper

    def _build_attention_metadata(
        self,
        segment_offsets: torch.Tensor,
        segment_rules: torch.Tensor,
        *,
        total_len: int,
        live_len: int,
        matched_prefix: int,
        cache_key: tuple[int, ...] | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> MTGRAttentionMetadata:
        if not (0 <= matched_prefix <= total_len):
            raise ValueError(
                f"matched_prefix must be in [0, total_len], got {matched_prefix} "
                f"for total_len={total_len}"
            )
        if live_len != total_len - matched_prefix:
            raise ValueError(
                "live_len must equal total_len - matched_prefix, "
                f"got live_len={live_len}, total_len={total_len}, "
                f"matched_prefix={matched_prefix}"
            )

        visible_mask = build_mtgr_live_visible_mask(
            segment_offsets,
            segment_rules,
            total_len=total_len,
            matched_prefix=matched_prefix,
            device=device,
        )

        if device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
            return MTGRAttentionMetadata(
                visible_mask=visible_mask,
                total_len=total_len,
                matched_prefix=matched_prefix,
                cache_key=cache_key,
            )

        wrapper = self._get_flashinfer_prefill_wrapper(device)
        with mtgr_nvtx_range(2, "MTGR/vllm/flashinfer/build_indptr"):
            qo_indptr = torch.tensor([0, live_len], device=device, dtype=torch.int32)
            kv_indptr = torch.tensor([0, total_len], device=device, dtype=torch.int32)
        head_dim = getattr(
            self.config,
            "head_dim",
            self.config.hidden_size // self.config.num_attention_heads,
        )
        with mtgr_nvtx_range(1, "MTGR/vllm/flashinfer/custom_mask_contiguous"):
            custom_mask = visible_mask.reshape(-1).contiguous()
        with mtgr_nvtx_range(1, "MTGR/vllm/flashinfer/plan"):
            wrapper.plan(
                qo_indptr=qo_indptr,
                kv_indptr=kv_indptr,
                num_qo_heads=self.config.num_attention_heads,
                num_kv_heads=self.config.num_key_value_heads,
                head_dim_qk=head_dim,
                head_dim_vo=head_dim,
                custom_mask=custom_mask,
                causal=False,
                sm_scale=head_dim**-0.5,
                q_data_type=dtype,
                kv_data_type=dtype,
                o_data_type=dtype,
            )
        return MTGRAttentionMetadata(
            visible_mask=visible_mask,
            total_len=total_len,
            matched_prefix=matched_prefix,
            cache_key=cache_key,
            flashinfer_prefill_wrapper=wrapper,
        )

    def _build_batched_attention_metadata(
        self,
        items: list[_MTGRBatchItem],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> MTGRAttentionMetadata:
        live_lens = tuple(item.live_len for item in items)
        total_lens = tuple(item.total_len for item in items)
        matched_prefixes = tuple(item.matched_prefix for item in items)
        cache_keys = tuple(item.cache_key for item in items)
        visible_masks: list[torch.Tensor] = []
        custom_masks: list[torch.Tensor] = []
        qo_indptr_values = [0]
        kv_indptr_values = [0]

        for item in items:
            if not (0 <= item.matched_prefix <= item.total_len):
                raise ValueError(
                    "matched_prefix must be in [0, total_len], "
                    f"got {item.matched_prefix} for total_len={item.total_len}"
                )
            if item.live_len != item.total_len - item.matched_prefix:
                raise ValueError(
                    "live_len must equal total_len - matched_prefix, "
                    f"got live_len={item.live_len}, total_len={item.total_len}, "
                    f"matched_prefix={item.matched_prefix}"
                )
            visible_mask = build_mtgr_live_visible_mask(
                item.segment_offsets,
                item.segment_rules,
                total_len=item.total_len,
                matched_prefix=item.matched_prefix,
                device=device,
            )
            visible_masks.append(visible_mask)
            custom_masks.append(visible_mask.reshape(-1))
            qo_indptr_values.append(qo_indptr_values[-1] + item.live_len)
            kv_indptr_values.append(kv_indptr_values[-1] + item.total_len)

        with mtgr_nvtx_range(2, "MTGR/vllm/flashinfer/batched_build_indptr"):
            qo_indptr = torch.tensor(qo_indptr_values, device=device, dtype=torch.int32)
            kv_indptr = torch.tensor(kv_indptr_values, device=device, dtype=torch.int32)
        with mtgr_nvtx_range(1, "MTGR/vllm/flashinfer/batched_custom_mask"):
            custom_mask = (
                torch.cat(custom_masks, dim=0)
                if custom_masks
                else torch.empty(0, device=device, dtype=torch.bool)
            )

        wrapper = None
        if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
            wrapper = self._get_flashinfer_prefill_wrapper(device)
            head_dim = getattr(
                self.config,
                "head_dim",
                self.config.hidden_size // self.config.num_attention_heads,
            )
            with mtgr_nvtx_range(1, "MTGR/vllm/flashinfer/batched_plan"):
                wrapper.plan(
                    qo_indptr=qo_indptr,
                    kv_indptr=kv_indptr,
                    num_qo_heads=self.config.num_attention_heads,
                    num_kv_heads=self.config.num_key_value_heads,
                    head_dim_qk=head_dim,
                    head_dim_vo=head_dim,
                    custom_mask=custom_mask,
                    causal=False,
                    sm_scale=head_dim**-0.5,
                    q_data_type=dtype,
                    kv_data_type=dtype,
                    o_data_type=dtype,
                )

        return MTGRAttentionMetadata(
            visible_mask=custom_mask,
            total_len=sum(total_lens),
            matched_prefix=0,
            cache_key=None,
            flashinfer_prefill_wrapper=wrapper,
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            live_lens=live_lens,
            total_lens=total_lens,
            matched_prefixes=matched_prefixes,
            cache_keys=cache_keys,
            visible_masks=tuple(visible_masks),
        )

    def _prepare_batched_items(
        self,
        *,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        mtgr_batch: list[dict[str, object]],
        total_input_len: int,
        param: torch.nn.Parameter,
    ) -> tuple[list[_MTGRBatchItem], torch.Tensor]:
        items: list[_MTGRBatchItem] = []
        hidden_chunks: list[torch.Tensor] = []
        cursor = 0
        for raw_item in mtgr_batch:
            scheduled_live_len = int(raw_item["live_len"])
            next_cursor = cursor + scheduled_live_len
            if next_cursor > total_input_len:
                raise ValueError("mtgr_batch live_len exceeds flattened input length")

            full_token_ids = _as_1d_tensor(
                "full_token_ids", raw_item["full_token_ids"]  # type: ignore[arg-type]
            )
            total_len = int(full_token_ids.numel())
            with mtgr_nvtx_range(1, "MTGR/vllm/model/batch_cache_key_cpu_tuple"):
                cache_key = tuple(int(v) for v in full_token_ids.detach().cpu().tolist())
            matched_prefix = int(raw_item["matched_prefix"])
            compute_matched_prefix = matched_prefix
            output_start = 0
            item_input_ids = None if input_ids is None else input_ids[cursor:next_cursor]
            item_inputs_embeds = (
                None if inputs_embeds is None else inputs_embeds[cursor:next_cursor]
            )

            if matched_prefix > 0 and not self._has_cached_prefix(
                cache_key, matched_prefix
            ):
                with mtgr_nvtx_range(
                    1, "MTGR/vllm/model/batched_prefix_cache_miss_recompute"
                ):
                    self._prefix_cache_full_recompute_fallbacks += 1
                    if (
                        self._prefix_cache_debug
                        and self._prefix_cache_full_recompute_fallbacks
                        <= self._prefix_cache_log_limit
                    ):
                        logger.info(
                            "MTGR batched prefix-cache fallback full recompute: "
                            "scheduler_matched_prefix=%d cache_key_hash=%s "
                            "fallbacks=%d total_len=%d scheduled_live_len=%d",
                            matched_prefix,
                            self._cache_key_digest(cache_key),
                            self._prefix_cache_full_recompute_fallbacks,
                            total_len,
                            scheduled_live_len,
                        )
                    item_input_ids = full_token_ids
                    item_inputs_embeds = None
                    compute_matched_prefix = 0
                    output_start = matched_prefix

            compute_live_len = total_len - compute_matched_prefix
            if item_inputs_embeds is not None:
                with mtgr_nvtx_range(1, "MTGR/vllm/model/batch_input_embeds_to_device"):
                    hidden_chunk = item_inputs_embeds.to(
                        device=param.device, dtype=param.dtype
                    )
            elif item_input_ids is None:
                raise ValueError("input_ids are required when inputs_embeds is not provided")
            else:
                hidden_chunk = fake_mtgr_embedding_lookup(
                    item_input_ids,
                    self.config.hidden_size,
                    dtype=param.dtype,
                    device=param.device,
                )
            if hidden_chunk.shape[0] != compute_live_len:
                raise ValueError(
                    "MTGR batched compute length mismatch, "
                    f"got {hidden_chunk.shape[0]} and expected {compute_live_len}"
                )

            items.append(
                _MTGRBatchItem(
                    input_ids=item_input_ids,
                    inputs_embeds=item_inputs_embeds,
                    segment_offsets=raw_item["segment_offsets"],  # type: ignore[arg-type]
                    segment_rules=raw_item["segment_rules"],  # type: ignore[arg-type]
                    full_token_ids=full_token_ids,
                    cache_key=cache_key,
                    total_len=total_len,
                    live_len=compute_live_len,
                    matched_prefix=compute_matched_prefix,
                    output_start=output_start,
                    output_len=scheduled_live_len,
                )
            )
            hidden_chunks.append(hidden_chunk)
            cursor = next_cursor

        if cursor != total_input_len:
            raise ValueError(
                "mtgr_batch live_len sum must equal flattened input length, "
                f"got {cursor} and {total_input_len}"
            )
        return items, torch.cat(hidden_chunks, dim=0)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None = None,
        mtgr_inputs: MTGRInputs | None = None,
        mtgr_batch: list[dict[str, object]] | None = None,
        segment_offsets: torch.Tensor | None = None,
        segment_rules: torch.Tensor | None = None,
        full_token_ids: torch.Tensor | None = None,
        matched_prefix: int = 0,
    ) -> torch.Tensor:
        del positions  # Rotary is intentionally disabled in the MTGR baseline.

        if mtgr_batch is not None:
            with mtgr_nvtx_range(1, "MTGR/vllm/model/batch_forward"):
                if not mtgr_batch:
                    raise ValueError("mtgr_batch must not be empty")
                if input_ids is None and inputs_embeds is None:
                    raise ValueError(
                        "input_ids or inputs_embeds are required with mtgr_batch"
                    )

                total_input_len = (
                    inputs_embeds.shape[0]
                    if inputs_embeds is not None
                    else input_ids.shape[0]
                )
                param = next(self.parameters())
                items, hidden_states = self._prepare_batched_items(
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    mtgr_batch=mtgr_batch,
                    total_input_len=total_input_len,
                    param=param,
                )
                with mtgr_nvtx_range(1, "MTGR/vllm/model/build_batched_metadata"):
                    attn_metadata = self._build_batched_attention_metadata(
                        items,
                        device=hidden_states.device,
                        dtype=hidden_states.dtype,
                    )
                for layer in self.layers:
                    hidden_states = layer(hidden_states, attn_metadata)
                with mtgr_nvtx_range(1, "MTGR/vllm/model/batched_final_norm"):
                    hidden_states = self.norm(hidden_states)
                with mtgr_nvtx_range(1, "MTGR/vllm/model/batched_post_mlp"):
                    hidden_states = self.post_mlp(hidden_states)

                outputs: list[torch.Tensor] = []
                cursor = 0
                for item in items:
                    item_start = cursor + item.output_start
                    item_end = item_start + item.output_len
                    outputs.append(hidden_states[item_start:item_end])
                    cursor += item.live_len
                with mtgr_nvtx_range(1, "MTGR/vllm/model/batch_concat_outputs"):
                    return torch.cat(outputs, dim=0)

        with mtgr_nvtx_range(1, "MTGR/vllm/model/forward"):
            use_fake_embedding = segment_offsets is not None or mtgr_inputs is not None
            if mtgr_inputs is not None:
                input_ids = mtgr_inputs.token_ids
                segment_offsets = mtgr_inputs.segment_offsets
                segment_rules = mtgr_inputs.segment_rules
                full_token_ids = mtgr_inputs.full_token_ids
                matched_prefix = mtgr_inputs.matched_prefix

            if full_token_ids is not None:
                full_token_ids = _as_1d_tensor("full_token_ids", full_token_ids)
                total_len = int(full_token_ids.numel())
                with mtgr_nvtx_range(1, "MTGR/vllm/model/cache_key_cpu_tuple"):
                    cache_key = tuple(
                        int(v) for v in full_token_ids.detach().cpu().tolist()
                    )
            else:
                total_len = None
                cache_key = None

            slice_output_start = 0
            if (
                use_fake_embedding
                and full_token_ids is not None
                and cache_key is not None
                and matched_prefix > 0
                and not self._has_cached_prefix(cache_key, matched_prefix)
            ):
                with mtgr_nvtx_range(1, "MTGR/vllm/model/prefix_cache_miss_recompute"):
                    self._prefix_cache_full_recompute_fallbacks += 1
                    if (
                        self._prefix_cache_debug
                        and self._prefix_cache_full_recompute_fallbacks
                        <= self._prefix_cache_log_limit
                    ):
                        logger.info(
                            "MTGR prefix-cache fallback full recompute: "
                            "scheduler_matched_prefix=%d cache_key_hash=%s "
                            "fallbacks=%d total_len=%d",
                            matched_prefix,
                            self._cache_key_digest(cache_key),
                            self._prefix_cache_full_recompute_fallbacks,
                            total_len,
                        )
                    # vLLM's scheduler may keep a prefix-cache hit longer than this
                    # baseline's model-local KV cache. Recompute the full sequence
                    # conservatively and return only the live suffix expected by vLLM.
                    input_ids = full_token_ids
                    inputs_embeds = None
                    slice_output_start = matched_prefix
                    matched_prefix = 0

            param = next(self.parameters())
            if inputs_embeds is not None:
                with mtgr_nvtx_range(1, "MTGR/vllm/model/input_embeds_to_device"):
                    hidden_states = inputs_embeds.to(
                        device=param.device, dtype=param.dtype
                    )
            elif input_ids is None:
                raise ValueError(
                    "input_ids are required when inputs_embeds is not provided"
                )
            elif use_fake_embedding:
                hidden_states = fake_mtgr_embedding_lookup(
                    input_ids,
                    self.config.hidden_size,
                    dtype=param.dtype,
                    device=param.device,
                )
            else:
                with mtgr_nvtx_range(1, "MTGR/vllm/model/embed_tokens"):
                    hidden_states = self.embed_input_ids(input_ids)

            live_len = hidden_states.shape[0]
            if total_len is None:
                total_len = live_len
                cache_key = None
            device = hidden_states.device
            if segment_offsets is None:
                if segment_rules is not None:
                    raise ValueError(
                        "segment_offsets must be provided with segment_rules"
                    )
                segment_offsets = torch.tensor([0, total_len], device=device)
                segment_rules = torch.tensor([MTGR_RULE_CAUSAL], device=device)
            elif segment_rules is None:
                raise ValueError("segment_rules must be provided with segment_offsets")

            with mtgr_nvtx_range(1, "MTGR/vllm/model/build_attention_metadata"):
                attn_metadata = self._build_attention_metadata(
                    segment_offsets,
                    segment_rules,
                    total_len=total_len,
                    live_len=live_len,
                    matched_prefix=matched_prefix,
                    cache_key=cache_key,
                    device=device,
                    dtype=hidden_states.dtype,
                )
            for layer in self.layers:
                hidden_states = layer(hidden_states, attn_metadata)
            with mtgr_nvtx_range(1, "MTGR/vllm/model/final_norm"):
                hidden_states = self.norm(hidden_states)
            with mtgr_nvtx_range(1, "MTGR/vllm/model/post_mlp"):
                hidden_states = self.post_mlp(hidden_states)
            if slice_output_start:
                with mtgr_nvtx_range(1, "MTGR/vllm/model/slice_live_output"):
                    hidden_states = hidden_states[slice_output_start:]
            return hidden_states


class MTGRForConditionalGeneration(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        del prefix
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.fake_weights_when_no_checkpoint = True
        self.allow_patterns_overrides = ["*.safetensors"]
        self.model = MTGRModel(config, vllm_config=vllm_config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        mtgr_inputs: MTGRInputs | None = None,
        mtgr_batch: list[dict[str, object]] | None = None,
        segment_offsets: torch.Tensor | None = None,
        segment_rules: torch.Tensor | None = None,
        full_token_ids: torch.Tensor | None = None,
        matched_prefix: int = 0,
    ) -> torch.Tensor:
        if intermediate_tensors is not None:
            raise NotImplementedError(
                "MTGR baseline does not support pipeline parallelism"
            )
        with mtgr_nvtx_range(1, "MTGR/vllm/for_conditional_generation/forward"):
            return self.model(
                input_ids,
                positions,
                inputs_embeds=inputs_embeds,
                mtgr_inputs=mtgr_inputs,
                mtgr_batch=mtgr_batch,
                segment_offsets=segment_offsets,
                segment_rules=segment_rules,
                full_token_ids=full_token_ids,
                matched_prefix=matched_prefix,
            )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        with mtgr_nvtx_range(1, "MTGR/vllm/for_conditional_generation/compute_logits"):
            return F.linear(hidden_states, self.lm_head.weight)

    def _validate_config_parameter_shapes(self) -> dict[str, torch.nn.Parameter]:
        config_specs = mtgr_config_parameter_specs(self.config)
        params = dict(self.named_parameters())
        for name, spec in config_specs.items():
            if name not in params:
                raise ValueError(
                    "MTGR config parameter is missing from model: "
                    f"{name}"
                )
            if tuple(params[name].shape) != spec.shape:
                raise ValueError(
                    "MTGR parameter shape does not match config.json "
                    f"mapping for {name}: got {tuple(params[name].shape)}, "
                    f"expected {spec.shape} from {spec.config_fields}"
                )
        return params

    def _fake_initialize_all_config_weights(self) -> set[str]:
        params = self._validate_config_parameter_shapes()
        config_weights = set(mtgr_config_parameter_specs(self.config))
        with torch.no_grad():
            for name in sorted(config_weights):
                params[name].zero_()
        return config_weights

    def _complete_loaded_config_weights(
        self,
        loaded_weights: set[str],
    ) -> set[str]:
        params = self._validate_config_parameter_shapes()
        config_weights = set(mtgr_config_parameter_specs(self.config))
        missing_weights = config_weights - loaded_weights
        with torch.no_grad():
            for name in sorted(missing_weights):
                params[name].zero_()
        loaded_weights.update(missing_weights)
        return loaded_weights

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights_iter = iter(weights)
        try:
            first_weight = next(weights_iter)
        except StopIteration:
            return self._fake_initialize_all_config_weights()

        params = self._validate_config_parameter_shapes()
        loadable_names = set(params)

        def loadable_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, tensor in itertools.chain((first_weight,), weights_iter):
                if name in loadable_names:
                    yield name, tensor

        loader = AutoWeightsLoader(self)
        loaded_weights = loader.load_weights(loadable_weights())
        return self._complete_loaded_config_weights(loaded_weights)
