# SPDX-License-Identifier: Apache-2.0
"""T5Gemma2 encoder-decoder model plugin for vLLM.

Implements T5Gemma2 (Google) following the vLLM plugin pattern
(cf. vllm-project/bart-plugin). T5Gemma2 is built from Gemma 2 using
UL2 pre-training and supports both text and image inputs via a SigLIP
vision encoder.

Key architecture details:
- Shared vocabulary embeddings between encoder and decoder
- SigLIP vision encoder for image inputs (with avg-pool + projection)
- Bidirectional attention in encoder (uses MMEncoderAttention — no KV cache)
- Merged self+cross attention in decoder (self K/V + encoder K/V concatenated)
- Sliding window attention pattern (every 6th layer is full attention)
- GQA with num_kv_heads=1 (270m/1b), RoPE with dual theta
- Pre/post layer norms (GemmaRMSNorm), GeluAndMul activation
- EOI token with learned embedding

Based on: vllm-project/vllm#32617 by @akh64bit, refactored into plugin form.
"""

from collections.abc import Iterable, Mapping, Sequence
from itertools import islice
from typing import Annotated, Any, Literal, TypeAlias

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BatchFeature, T5Gemma2Config

from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backend import AttentionType
from vllm.config import CacheConfig, VllmConfig
from vllm.config.multimodal import BaseDummyOptions
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import GeluAndMul, get_act_and_mul_fn
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.siglip import SiglipVisionModel
from vllm.model_executor.models.utils import (
    WeightsMapper,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import (
    MultiModalDataItems,
    MultiModalDataParser,
    ProcessorBatchItems,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseProcessingInfo,
    EncDecMultiModalProcessor,
    PromptReplacement,
    PromptUpdate,
)
from vllm.sequence import IntermediateTensors

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_text_config(config: T5Gemma2Config, is_encoder: bool = True) -> dict:
    """Extract text config dict from the nested T5Gemma2Config."""
    tc = config.encoder.text_config if is_encoder else config.decoder
    return {
        "vocab_size": tc.vocab_size,
        "hidden_size": tc.hidden_size,
        "intermediate_size": tc.intermediate_size,
        "num_hidden_layers": tc.num_hidden_layers,
        "num_attention_heads": tc.num_attention_heads,
        "num_key_value_heads": tc.num_key_value_heads,
        "head_dim": tc.head_dim,
        "max_position_embeddings": tc.max_position_embeddings,
        "rms_norm_eps": tc.rms_norm_eps,
        "attn_logit_softcapping": tc.attn_logit_softcapping,
        "final_logit_softcapping": tc.final_logit_softcapping,
        "dropout_rate": getattr(config, "dropout_rate", 0.0),
        "layer_types": tc.layer_types,
        "sliding_window": tc.sliding_window,
        "rope_parameters": tc.rope_parameters,
        "hidden_act": tc.hidden_activation,
    }


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

class _NoOpQuantMethod:
    """Makes the embedding compatible with LogitsProcessor.quant_method."""

    def __init__(self, embedding_layer: "T5Gemma2Embedding"):
        self.embedding_layer = embedding_layer

    def apply(self, embedding_layer, hidden_states, bias=None):
        return torch.matmul(hidden_states, embedding_layer.weight.t())


class T5Gemma2Embedding(nn.Module):
    """Scaled word embedding with special EOI token handling."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int,
        embed_scale: float = 1.0,
        eoi_token_index: int = 256000,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        self.padding_idx = padding_idx
        self.embed_scale = embed_scale
        self.eoi_token_index = eoi_token_index
        self.eoi_embedding = nn.Parameter(torch.zeros(embedding_dim))
        self.quant_method = _NoOpQuantMethod(self)
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor | None) -> torch.Tensor:
        if input_ids is None:
            return torch.zeros(
                1, 1, self.weight.shape[1],
                dtype=self.weight.dtype, device=self.weight.device,
            )
        embeddings = F.embedding(input_ids, self.weight, self.padding_idx)
        embeddings = embeddings * self.embed_scale
        if self.eoi_token_index is not None:
            eoi_mask = input_ids == self.eoi_token_index
            embeddings = torch.where(
                eoi_mask.unsqueeze(-1),
                self.eoi_embedding.to(embeddings.dtype),
                embeddings,
            )
        return embeddings


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------

class T5Gemma2MLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, hidden_act,
                 dropout_rate=0.0, quant_config=None, prefix=""):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size, [intermediate_size] * 2, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size, hidden_size, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.down_proj",
        )
        if hidden_act == "gelu_pytorch_tanh":
            self.act_fn = GeluAndMul(approximate="tanh")
        else:
            self.act_fn = get_act_and_mul_fn(hidden_act)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.dropout(x)
        x, _ = self.down_proj(x)
        return x


# ---------------------------------------------------------------------------
# Attention modules
# ---------------------------------------------------------------------------

class T5Gemma2Attention(nn.Module):
    """Self-attention used in both encoder and decoder layers.

    For encoder: uses MMEncoderAttention (no KV cache, bidirectional).
    For decoder: uses Attention with DECODER type (causal, KV cached).
    """

    def __init__(self, hidden_size, num_heads, num_kv_heads, head_dim,
                 max_position_embeddings, sliding_window=None,
                 is_encoder=True, cache_config=None, quant_config=None,
                 prefix="", rope_parameters=None):
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        self.num_heads = num_heads // tp_size
        self.num_kv_heads = max(1, num_kv_heads // tp_size)
        self.head_dim = head_dim

        self.q_proj = ColumnParallelLinear(
            hidden_size, num_heads * head_dim, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.q_proj",
        )
        self.k_proj = ColumnParallelLinear(
            hidden_size, num_kv_heads * head_dim, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.k_proj",
        )
        self.v_proj = ColumnParallelLinear(
            hidden_size, num_kv_heads * head_dim, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.v_proj",
        )
        self.o_proj = RowParallelLinear(
            num_heads * head_dim, hidden_size, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.o_proj",
        )

        self.q_norm = GemmaRMSNorm(head_dim, eps=1e-6)
        self.k_norm = GemmaRMSNorm(head_dim, eps=1e-6)

        if rope_parameters:
            self.rotary_emb = get_rope(
                head_dim, max_position=max_position_embeddings,
                is_neox_style=True, rope_parameters=rope_parameters,
            )

        self.is_encoder = is_encoder
        if is_encoder:
            from vllm.model_executor.layers.attention import MMEncoderAttention
            self.attn = MMEncoderAttention(
                self.num_heads, self.head_dim, self.head_dim ** -0.5,
                num_kv_heads=self.num_kv_heads, prefix=prefix,
            )
        else:
            self.attn = Attention(
                self.num_heads, self.head_dim, self.head_dim ** -0.5,
                num_kv_heads=self.num_kv_heads,
                cache_config=cache_config, quant_config=quant_config,
                attn_type=AttentionType.DECODER,
                per_layer_sliding_window=sliding_window,
                prefix=f"{prefix}.attn",
            )

    def forward(self, positions, hidden_states):
        q, _ = self.q_proj(hidden_states)
        k, _ = self.k_proj(hidden_states)
        v, _ = self.v_proj(hidden_states)

        num_tokens = hidden_states.shape[0]

        # Apply q_norm and k_norm: reshape to 3D, unsqueeze for norm, squeeze back
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        k = k.view(num_tokens, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q.unsqueeze(2)).squeeze(2)
        k = self.k_norm(k.unsqueeze(2)).squeeze(2)
        q, k = self.rotary_emb(positions, q, k)

        if self.is_encoder:
            # MMEncoderAttention expects 3D: [batch, seq_len, hidden]
            # Flatten heads back and add batch dim
            q = q.reshape(num_tokens, -1).unsqueeze(0)
            k = k.reshape(num_tokens, -1).unsqueeze(0)
            v = v.unsqueeze(0)  # 2D from v_proj -> [1, tokens, hidden]
        else:
            # Decoder Attention expects 3D: [tokens, num_heads, head_dim]
            v = v.view(num_tokens, self.num_kv_heads, self.head_dim)

        attn_output = self.attn(q, k, v)
        if self.is_encoder and attn_output.dim() == 3:
            attn_output = attn_output.squeeze(0)
        output, _ = self.o_proj(attn_output)
        return output


class T5Gemma2DecoderSplitAttention(nn.Module):
    """Split self + cross attention for decoder layers (vLLM-compatible).

    The original T5Gemma2 uses merged attention (joint softmax over
    concatenated self+cross K/V). For vLLM's PagedAttention, we split
    into separate self-attention (Attention/DECODER, regular KV cache)
    and cross-attention (CrossAttention/ENCODER_DECODER, cross-attn KV
    cache). Both share the same Q/K/V projection weights.

    Note: Split attention uses separate softmax normalizations, which
    differs from the original joint softmax. This is a trade-off for
    vLLM KV cache compatibility.
    """

    def __init__(self, hidden_size, num_heads, num_kv_heads, head_dim,
                 max_position_embeddings, cross_attention_hidden_size,
                 attn_logit_softcapping=None, sliding_window=None,
                 cache_config=None, quant_config=None, prefix="",
                 rope_parameters=None):
        super().__init__()
        from vllm.model_executor.layers.attention import CrossAttention

        tp_size = get_tensor_model_parallel_world_size()
        self.num_heads = num_heads // tp_size
        self.num_kv_heads = max(1, num_kv_heads // tp_size)
        self.head_dim = head_dim

        # Shared projections for both self and cross attention
        self.q_proj = ColumnParallelLinear(
            hidden_size, num_heads * head_dim, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.q_proj",
        )
        self.k_proj = ColumnParallelLinear(
            hidden_size, num_kv_heads * head_dim, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.k_proj",
        )
        self.v_proj = ColumnParallelLinear(
            hidden_size, num_kv_heads * head_dim, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.v_proj",
        )
        self.o_proj = RowParallelLinear(
            num_heads * head_dim, hidden_size, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.o_proj",
        )

        self.q_norm = GemmaRMSNorm(head_dim, eps=1e-6)
        self.k_norm = GemmaRMSNorm(head_dim, eps=1e-6)

        if rope_parameters:
            self.rotary_emb = get_rope(
                head_dim, max_position=max_position_embeddings,
                is_neox_style=True, rope_parameters=rope_parameters,
            )

        # Self-attention (causal, with KV cache)
        self.self_attn = Attention(
            self.num_heads, self.head_dim, self.head_dim ** -0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config, quant_config=quant_config,
            attn_type=AttentionType.DECODER,
            logits_soft_cap=attn_logit_softcapping,
            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.self_attn",
        )

        # Cross-attention (encoder-decoder, separate KV cache)
        self.cross_attn = CrossAttention(
            self.num_heads, self.head_dim, self.head_dim ** -0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config, quant_config=quant_config,
            prefix=f"{prefix}.cross_attn",
        )

    def forward(self, hidden_states, encoder_hidden_states, positions):
        num_tokens = hidden_states.shape[0]

        q, _ = self.q_proj(hidden_states)
        k_self, _ = self.k_proj(hidden_states)
        v_self, _ = self.v_proj(hidden_states)

        q = q.view(num_tokens, self.num_heads, self.head_dim)
        k_self = k_self.view(num_tokens, self.num_kv_heads, self.head_dim)
        v_self = v_self.view(num_tokens, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q.unsqueeze(2)).squeeze(2)
        k_self = self.k_norm(k_self.unsqueeze(2)).squeeze(2)
        q, k_self = self.rotary_emb(positions, q, k_self)

        # Self-attention (writes to decoder KV cache)
        self_attn_out = self.self_attn(q, k_self, v_self)

        # Cross-attention (encoder K/V written to cross-attn KV cache
        # during prefill; reused from cache during decode)
        if encoder_hidden_states is not None:
            n_enc = encoder_hidden_states.shape[0]
            k_cross, _ = self.k_proj(encoder_hidden_states)
            v_cross, _ = self.v_proj(encoder_hidden_states)
            k_cross = k_cross.view(n_enc, self.num_kv_heads, self.head_dim)
            v_cross = v_cross.view(n_enc, self.num_kv_heads, self.head_dim)
            k_cross = self.k_norm(k_cross.unsqueeze(2)).squeeze(2)
        else:
            # Decode step: K/V come from cross-attention cache
            k_cross = None
            v_cross = None

        cross_attn_out = self.cross_attn(q, k_cross, v_cross)

        # Combine self and cross attention outputs
        combined = self_attn_out + cross_attn_out
        output, _ = self.o_proj(combined)
        return output


# ---------------------------------------------------------------------------
# Encoder / Decoder layers
# ---------------------------------------------------------------------------

def _make_layer_norms(hidden_size, eps):
    return nn.ModuleDict({
        "pre_self_attn_layernorm": GemmaRMSNorm(hidden_size, eps=eps),
        "post_self_attn_layernorm": GemmaRMSNorm(hidden_size, eps=eps),
        "pre_feedforward_layernorm": GemmaRMSNorm(hidden_size, eps=eps),
        "post_feedforward_layernorm": GemmaRMSNorm(hidden_size, eps=eps),
    })


class T5Gemma2EncoderLayer(nn.Module):
    def __init__(self, config, layer_idx, cache_config=None,
                 quant_config=None, prefix=""):
        super().__init__()
        attn_type = config["layer_types"][layer_idx]
        is_sliding = attn_type == "sliding_attention"
        sliding_window = config["sliding_window"] if is_sliding else None
        rope_params = config.get("rope_parameters")
        if rope_params and attn_type in rope_params:
            rope_params = rope_params[attn_type]

        self.self_attn = T5Gemma2Attention(
            hidden_size=config["hidden_size"],
            num_heads=config["num_attention_heads"],
            num_kv_heads=config["num_key_value_heads"],
            head_dim=config["head_dim"],
            max_position_embeddings=config["max_position_embeddings"],
            sliding_window=sliding_window,
            is_encoder=True,
            cache_config=cache_config, quant_config=quant_config,
            prefix=f"{prefix}.self_attn", rope_parameters=rope_params,
        )
        self.mlp = T5Gemma2MLP(
            config["hidden_size"], config["intermediate_size"],
            config["hidden_act"], config["dropout_rate"],
            quant_config=quant_config, prefix=f"{prefix}.mlp",
        )
        norms = _make_layer_norms(config["hidden_size"], config["rms_norm_eps"])
        self.pre_self_attn_layernorm = norms["pre_self_attn_layernorm"]
        self.post_self_attn_layernorm = norms["post_self_attn_layernorm"]
        self.pre_feedforward_layernorm = norms["pre_feedforward_layernorm"]
        self.post_feedforward_layernorm = norms["post_feedforward_layernorm"]

    def forward(self, positions, hidden_states):
        residual = hidden_states
        hidden_states = self.pre_self_attn_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states = residual + hidden_states
        hidden_states = self.post_self_attn_layernorm(hidden_states)

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        return hidden_states


class T5Gemma2DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx, cache_config=None,
                 quant_config=None, prefix=""):
        super().__init__()
        attn_type = config["layer_types"][layer_idx]
        is_sliding = attn_type == "sliding_attention"
        sliding_window = config["sliding_window"] if is_sliding else None
        rope_params = config.get("rope_parameters")
        if rope_params and attn_type in rope_params:
            rope_params = rope_params[attn_type]

        self.self_attn = T5Gemma2DecoderSplitAttention(
            hidden_size=config["hidden_size"],
            num_heads=config["num_attention_heads"],
            num_kv_heads=config["num_key_value_heads"],
            head_dim=config["head_dim"],
            max_position_embeddings=config["max_position_embeddings"],
            cross_attention_hidden_size=config["hidden_size"],
            attn_logit_softcapping=config.get("attn_logit_softcapping"),
            sliding_window=sliding_window,
            cache_config=cache_config, quant_config=quant_config,
            prefix=f"{prefix}.self_attn", rope_parameters=rope_params,
        )
        self.mlp = T5Gemma2MLP(
            config["hidden_size"], config["intermediate_size"],
            config["hidden_act"], config["dropout_rate"],
            quant_config=quant_config, prefix=f"{prefix}.mlp",
        )
        norms = _make_layer_norms(config["hidden_size"], config["rms_norm_eps"])
        self.pre_self_attn_layernorm = norms["pre_self_attn_layernorm"]
        self.post_self_attn_layernorm = norms["post_self_attn_layernorm"]
        self.pre_feedforward_layernorm = norms["pre_feedforward_layernorm"]
        self.post_feedforward_layernorm = norms["post_feedforward_layernorm"]

    def forward(self, positions, hidden_states, encoder_hidden_states):
        residual = hidden_states
        hidden_states = self.pre_self_attn_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states, encoder_hidden_states, positions,
        )
        hidden_states = residual + hidden_states
        hidden_states = self.post_self_attn_layernorm(hidden_states)

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        return hidden_states


# ---------------------------------------------------------------------------
# Vision encoder
# ---------------------------------------------------------------------------

class T5Gemma2VisionEncoder(nn.Module):
    """SigLIP vision encoder with avg-pool and linear projection."""

    def __init__(self, config: T5Gemma2Config, quant_config=None, prefix=""):
        super().__init__()
        vc = config.encoder.vision_config
        tc = config.encoder.text_config

        self.vision_tower = SiglipVisionModel(
            vc, quant_config, prefix=maybe_prefix(prefix, "vision_tower"),
        )
        self.patches_per_image = int(vc.image_size // vc.patch_size)
        self.mm_tokens_per_image = int(self.patches_per_image ** 0.5) ** 2
        tokens_per_side = int(self.mm_tokens_per_image ** 0.5)
        kernel = self.patches_per_image // tokens_per_side
        self.avg_pool = nn.AvgPool2d(kernel_size=kernel, stride=kernel)

        self.mm_soft_emb_norm = GemmaRMSNorm(
            vc.hidden_size, eps=vc.layer_norm_eps,
        )
        self.mm_input_projection_weight = nn.Parameter(
            torch.zeros(vc.hidden_size, tc.hidden_size),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        batch_size = pixel_values.shape[0]
        vision_out = self.vision_tower(pixel_values=pixel_values)
        _, seq_len, hidden = vision_out.last_hidden_state.shape
        x = vision_out.last_hidden_state.transpose(1, 2)
        x = x.reshape(batch_size, hidden, self.patches_per_image,
                       self.patches_per_image).contiguous()
        x = self.avg_pool(x).flatten(2).transpose(1, 2)
        x = self.mm_soft_emb_norm(x)
        x = torch.matmul(x, self.mm_input_projection_weight)
        return x.type_as(vision_out.last_hidden_state)

    def load_weights(self, weights):
        params_dict = dict(self.named_parameters())
        loaded = set()
        vt_weights, proj_weights = [], []
        for name, w in weights:
            if name.startswith("vision_tower."):
                vt_weights.append((name[len("vision_tower."):], w))
            else:
                proj_weights.append((name, w))
        if vt_weights:
            for p in self.vision_tower.load_weights(vt_weights):
                loaded.add(f"vision_tower.{p}")
        for name, w in proj_weights:
            if name in params_dict:
                loader = getattr(params_dict[name], "weight_loader",
                                 default_weight_loader)
                loader(params_dict[name], w)
                loaded.add(name)
        return loaded


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class T5Gemma2Encoder(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: T5Gemma2Config = vllm_config.model_config.hf_config
        qc = vllm_config.quant_config
        tc = _get_text_config(config, is_encoder=True)

        self.config = config
        self.quant_config = qc

        self.embed_tokens = T5Gemma2Embedding(
            tc["vocab_size"], tc["hidden_size"],
            config.encoder.text_config.pad_token_id,
            embed_scale=tc["hidden_size"] ** 0.5,
            eoi_token_index=config.eoi_token_index,
        )
        self.vision_encoder = T5Gemma2VisionEncoder(
            config, qc, prefix=maybe_prefix(prefix, "vision_encoder"),
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            tc["num_hidden_layers"],
            lambda prefix: T5Gemma2EncoderLayer(
                tc, layer_idx=int(prefix.split(".")[-1]) if "." in prefix else 0,
                cache_config=vllm_config.cache_config, quant_config=qc,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )
        self.norm = GemmaRMSNorm(tc["hidden_size"], eps=tc["rms_norm_eps"])

    def forward(self, positions, input_ids, pixel_values=None):
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        if pixel_values is not None:
            image_features = self.vision_encoder(pixel_values)
            flat_ids = input_ids.view(-1)
            mask = flat_ids == self.config.image_token_index
            if mask.any():
                flat_feats = image_features.view(-1, image_features.size(-1))
                hidden_states = hidden_states.clone()
                hidden_states[mask] = flat_feats.to(hidden_states.dtype)

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states = layer(positions, hidden_states)
        return self.norm(hidden_states)

    def load_weights(self, weights):
        weights_list = list(weights)
        loaded = set()

        ve_weights = [(n[len("vision_encoder."):], w)
                      for n, w in weights_list if n.startswith("vision_encoder.")]
        if ve_weights:
            for p in self.vision_encoder.load_weights(ve_weights):
                loaded.add(f"vision_encoder.{p}")

        params_dict = dict(self.named_parameters())
        stacked = [("gate_up_proj", "gate_proj", 0),
                   ("gate_up_proj", "up_proj", 1)]

        for name, w in weights_list:
            if name.startswith("vision_encoder."):
                continue
            for merged, shard, sid in stacked:
                if shard in name:
                    name = name.replace(shard, merged)
                    if name not in params_dict:
                        break
                    if is_pp_missing_parameter(name, self):
                        break
                    params_dict[name].weight_loader(params_dict[name], w, sid)
                    loaded.add(name)
                    break
            else:
                if name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                loader = getattr(params_dict[name], "weight_loader",
                                 default_weight_loader)
                loader(params_dict[name], w)
                loaded.add(name)
        return loaded


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class T5Gemma2Decoder(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: T5Gemma2Config = vllm_config.model_config.hf_config
        qc = vllm_config.quant_config
        tc = _get_text_config(config, is_encoder=False)

        self.config = tc
        self.quant_config = qc

        self.embed_tokens = T5Gemma2Embedding(
            tc["vocab_size"], tc["hidden_size"],
            config.decoder.pad_token_id,
            embed_scale=tc["hidden_size"] ** 0.5,
            eoi_token_index=config.eoi_token_index,
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            tc["num_hidden_layers"],
            lambda prefix: T5Gemma2DecoderLayer(
                tc, layer_idx=int(prefix.split(".")[-1]) if "." in prefix else 0,
                cache_config=vllm_config.cache_config, quant_config=qc,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )
        self.norm = GemmaRMSNorm(tc["hidden_size"], eps=tc["rms_norm_eps"])
        normalizer = tc["hidden_size"] ** 0.5
        self.register_buffer("normalizer", torch.tensor(normalizer),
                             persistent=False)
        self.make_empty_intermediate_tensors = (
            make_empty_intermediate_tensors_factory(
                ["hidden_states", "residual"], tc["hidden_size"],
            )
        )

    def embed_input_ids(self, input_ids):
        return self.embed_tokens(input_ids)

    def forward(self, input_ids, positions, encoder_hidden_states,
                intermediate_tensors, inputs_embeds=None):
        if get_pp_group().is_first_rank:
            hidden_states = (inputs_embeds if inputs_embeds is not None
                             else self.embed_input_ids(input_ids))
            hidden_states *= self.normalizer
        else:
            hidden_states = intermediate_tensors["hidden_states"]

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states = layer(positions, hidden_states,
                                  encoder_hidden_states)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": None})
        return self.norm(hidden_states)

    def load_weights(self, weights):
        params_dict = dict(self.named_parameters())
        loaded = set()
        stacked = [("gate_up_proj", "gate_proj", 0),
                   ("gate_up_proj", "up_proj", 1)]
        for name, w in weights:
            for merged, shard, sid in stacked:
                if shard in name:
                    name = name.replace(shard, merged)
                    if name not in params_dict:
                        break
                    if is_pp_missing_parameter(name, self):
                        break
                    params_dict[name].weight_loader(params_dict[name], w, sid)
                    loaded.add(name)
                    break
            else:
                if name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                loader = getattr(params_dict[name], "weight_loader",
                                 default_weight_loader)
                loader(params_dict[name], w)
                loaded.add(name)
        return loaded


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class T5Gemma2Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.encoder = T5Gemma2Encoder(
            vllm_config=vllm_config, prefix=f"{prefix}.encoder")
        self.decoder = T5Gemma2Decoder(
            vllm_config=vllm_config, prefix=f"{prefix}.decoder")

    def forward(self, input_ids, positions, encoder_outputs=None,
                intermediate_tensors=None, inputs_embeds=None):
        return self.decoder(input_ids, positions, encoder_outputs,
                            intermediate_tensors, inputs_embeds)

    def get_encoder_outputs(self, input_ids, positions, pixel_values=None):
        if input_ids is None:
            return None
        return self.encoder(positions, input_ids, pixel_values=pixel_values)

    def load_weights(self, weights):
        weights = [(n.removeprefix("model."), w) for n, w in weights]
        enc_w = [(n.removeprefix("encoder."), w)
                 for n, w in weights if n.startswith("encoder.")]
        dec_w = [(n.removeprefix("decoder."), w)
                 for n, w in weights if n.startswith("decoder.")]
        if not enc_w and not dec_w:
            raise ValueError("No weights matched encoder.* or decoder.* prefix")
        loaded = set()
        for p in self.encoder.load_weights(enc_w):
            loaded.add(f"encoder.{p}")
        for p in self.decoder.load_weights(dec_w):
            loaded.add(f"decoder.{p}")
        return loaded


# ---------------------------------------------------------------------------
# Multimodal processing (encoder-decoder text modality, following bart-plugin)
# ---------------------------------------------------------------------------

class TextProcessorItems(ProcessorBatchItems[str]):
    """Text modality items for encoder input."""

    def __init__(self, data) -> None:
        if data is None:
            data = [""]
        elif isinstance(data, str):
            data = [data]
        super().__init__(data, "text")


class TextDataParser(MultiModalDataParser):
    def __init__(self):
        super().__init__()

    def _parse_text_data(self, data):
        if data is None:
            return TextProcessorItems(None)
        if isinstance(data, str):
            return TextProcessorItems(data)
        if isinstance(data, list) and all(isinstance(x, str) for x in data):
            return TextProcessorItems(data)
        return None

    def _get_subparsers(self):
        return {"text": self._parse_text_data}


class T5Gemma2ProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config(T5Gemma2Config)

    def get_supported_mm_limits(self):
        return {"text": 1}

    def get_mm_max_tokens_per_item(self, seq_len, mm_counts):
        return {"text": seq_len}

    def get_data_parser(self):
        return TextDataParser()


class T5Gemma2DummyInputsBuilder(
    BaseDummyInputsBuilder[T5Gemma2ProcessingInfo],
):
    def get_dummy_text(self, mm_counts):
        # Decoder prompt is empty for enc-dec models
        return ""

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options=None):
        num_texts = mm_counts.get("text", 0)
        if num_texts == 0:
            return {}
        return {"text": " ".join(["word"] * seq_len)}


class T5Gemma2MultiModalProcessor(
    EncDecMultiModalProcessor[T5Gemma2ProcessingInfo],
):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def create_encoder_prompt(self, prompt, mm_items):
        """Return [0] placeholder; actual encoder tokens come from mm_data."""
        return [0]

    def create_decoder_prompt(self, prompt, mm_items):
        """Decoder starts with BOS token only."""
        return ""

    def _call_hf_processor(self, prompt, mm_data, mm_kwargs, tok_kwargs):
        from transformers.feature_extraction_utils import BatchFeature
        tokenizer = self.info.get_tokenizer()

        result = {}

        # Get encoder text from mm_data["texts"] or from prompt itself
        encoder_text = ""
        if mm_data is not None and "texts" in mm_data:
            texts = mm_data["texts"]
            encoder_text = texts[0] if texts else ""
        elif isinstance(prompt, str) and prompt:
            encoder_text = prompt

        if encoder_text:
            enc_tok = tokenizer(encoder_text, return_tensors="pt",
                                **tok_kwargs)
            result["encoder_input_ids"] = enc_tok["input_ids"]

        # Decoder input (empty or BOS)
        prompt_str = prompt if isinstance(prompt, str) else ""
        prompt_tok = tokenizer(
            prompt_str if prompt_str else "", return_tensors="pt",
            **tok_kwargs,
        )
        result["input_ids"] = prompt_tok["input_ids"]
        return BatchFeature(result)

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        return dict(encoder_input_ids=MultiModalFieldConfig.batched("text"))

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs,
                            out_mm_kwargs):
        num_text = mm_items.get_count("text", strict=False)
        if num_text == 0:
            return []
        text_items = mm_items.get_items("text", TextProcessorItems)
        tokenizer = self.info.get_tokenizer()
        text = text_items.get(0)
        num_tokens = len(tokenizer.encode(text, add_special_tokens=False))
        # Replace placeholder token [0] (pad_token_id) with encoder token count
        return [PromptReplacement(
            modality="text", target=[0], replacement=[0] * num_tokens,
        )]


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------

@MULTIMODAL_REGISTRY.register_processor(
    T5Gemma2MultiModalProcessor,
    info=T5Gemma2ProcessingInfo,
    dummy_inputs=T5Gemma2DummyInputsBuilder,
)
class T5Gemma2ForConditionalGeneration(nn.Module, SupportsMultiModal, SupportsPP):
    """T5Gemma2 for conditional generation (seq2seq)."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: T5Gemma2Config = vllm_config.model_config.hf_config
        self.config = config

        self.model = T5Gemma2Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        self.logits_processor = LogitsProcessor(
            config.decoder.vocab_size,
            soft_cap=config.decoder.final_logit_softcapping,
        )
        self.make_empty_intermediate_tensors = (
            self.model.decoder.make_empty_intermediate_tensors
        )

    def get_language_model(self):
        return self.model.decoder

    def embed_input_ids(self, input_ids, multimodal_embeddings=None,
                        is_multimodal=None, **kw):
        """Embed decoder input_ids, replacing multimodal positions with
        encoder outputs (which come from embed_multimodal)."""
        embeds = self.model.decoder.embed_input_ids(input_ids)
        if multimodal_embeddings and is_multimodal is not None:
            mm_cat = torch.cat(multimodal_embeddings, dim=0)
            embeds[is_multimodal] = mm_cat.to(embeds.dtype)
        return embeds

    def embed_multimodal(self, **kwargs):
        """Run the encoder on encoder_input_ids and return encoder outputs.

        Returns a list of (seq_len, hidden_size) tensors — one per encoder
        input. The gpu_model_runner passes these as encoder_outputs kwarg
        to forward() during the prefill step.
        """
        encoder_input_ids = kwargs.get("encoder_input_ids",
                                       kwargs.get("input_ids"))
        if encoder_input_ids is None:
            return []

        # Parse into list of tensors
        if isinstance(encoder_input_ids, list):
            id_list = [t if isinstance(t, torch.Tensor)
                       else torch.tensor(t) for t in encoder_input_ids]
        else:
            id_list = encoder_input_ids.unsqueeze(1).unbind(dim=0)

        encoder_outputs = []
        for enc_ids in id_list:
            enc_ids = enc_ids.squeeze()
            positions = torch.arange(
                enc_ids.size(-1), dtype=torch.long, device=enc_ids.device,
            )
            output = self.model.encoder(positions, enc_ids)
            encoder_outputs.append(output)
        return encoder_outputs

    def forward(self, input_ids, positions,
                intermediate_tensors=None, inputs_embeds=None,
                encoder_outputs=None, **kwargs):
        # encoder_outputs is passed by gpu_model_runner when
        # scheduled_encoder_inputs are present (prefill step).
        if encoder_outputs is not None:
            if isinstance(encoder_outputs, list) and encoder_outputs:
                encoder_outputs = torch.cat(encoder_outputs, dim=0)
            elif not isinstance(encoder_outputs, torch.Tensor):
                encoder_outputs = None
        return self.model(input_ids, positions,
                          encoder_outputs, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.model.decoder.embed_tokens,
                                     hidden_states)

    def load_weights(self, weights):
        weights_list = list(weights)
        has_prefix = any(n.startswith("model.") for n, _ in weights_list)
        if not has_prefix:
            mapper = WeightsMapper(
                orig_to_new_prefix={"": "model."},
                orig_to_new_substr={
                    "encoder.vision_tower":
                    "encoder.vision_encoder.vision_tower",
                },
            )
            weights_list = mapper.apply(weights_list)
        self.model.load_weights(weights_list)
        return None
