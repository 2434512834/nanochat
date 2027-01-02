"""定义 GPT 模型、Transformer 层和前向计算。

输入 token 先经过词嵌入和 Transformer 层，再投影为词表 logits。
训练时还会计算目标 token 的损失；推理时可复用 KV cache。
注意力后端、FFN 形式和其他可选结构由模型配置决定。
"""

import hashlib
import logging
import os
from importlib.util import find_spec

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import print0, COMPUTE_DTYPE, compute_dtype_from_name, compute_dtype_name
from nanochat.flash_attention import (
    flash_attn as flash_attn, resolve_attention_backend, preflight_attention_backend,
    SDPA as SDPA, SDPA_AUTO as SDPA_AUTO, NATIVE_SDPA, check_cached_attention_backend, packed_document_attention_masks,
)
from nanochat.attention.dense import CausalSelfAttention, LearnedRMSNorm, Linear, apply_rotary_emb as apply_rotary_emb
from nanochat.attention.mla import MultiHeadLatentAttention
from nanochat.attention.dsa import DeepSeekSparseAttention
from nanochat.attention.gdn import GatedDeltaNet
from nanochat.attention.qsa import QwenSparseAttention
from nanochat.model_stats import ModelStats
from nanochat.residual import StreamGate
from nanochat.ngram_embedding import BigramEmbedding, LayerNgramEmbedding
from nanochat.attention import RECURRENT, SHARED, attention_class
from nanochat.attention.config import LATENT, LINEAR, SHARED_KV as SHARED_KV, attention_window_sizes
from nanochat.attention.csa2 import CompressedSparseAttention
from nanochat.attention.hybrids import GatedDSA, GatedDeltaProduct, GatedMLA, KimiDeltaAttention, SparseMQA
from nanochat.attention.fa2_train import packed_offsets
from nanochat.optim import MuonAdamW
from nanochat.context_policy import resolve_context_policy
from nanochat.control import inject_control, validate_request_level
from nanochat.ffn import get_ffn_activation
from nanochat.model_config import (
    FFN_ACTIVATIONS as FFN_ACTIVATIONS, GPTConfig as GPTConfig, ROPE_BASE, ffn_width,
    validate_model_config,
)


from nanochat.supervised_loss import supervised_mean
from nanochat.training_routes.decay import ADAMW_MATRIX_DECAY, ADAMW_MATRIX_LR
from nanochat.training_routes.experts import SparseExperts, build_ffn
from nanochat.training_routes.rotary import rotary_limits
from nanochat.training_routes.mtp import PredictionLayer, auxiliary_loss


# Inductor may fuse the gather into the final RMSNorm, rounding the
# supervised states differently from a full projection. Materialize its
# BF16 input at the same boundary as the dense GEMM.
@torch.library.custom_op("nanochat::gather_supervised", mutates_args=())
def _gather_supervised(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return x.index_select(0, indices)


@_gather_supervised.register_fake
def _gather_supervised_shape(x, indices):
    return x.new_empty((indices.numel(), x.size(1)))


class _GatherSupervised(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, indices):
        ctx.save_for_backward(indices)
        ctx.shape = x.shape
        return _gather_supervised(x, indices)

    @staticmethod
    def backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        # topk returns distinct rows, including the unused spare slots.
        return grad.new_zeros(ctx.shape).index_copy_(0, indices, grad), None


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def _supervised_cross_entropy(logits, targets, reduction, *, softcapped=False):
    targets = targets.reshape(-1)
    logits = logits.reshape(-1, logits.size(-1))
    # Raw Qwen4 logits retain the activation dtype for generation. Even
    # finite per-token losses can overflow a reduced-precision sum before division.
    if logits.dtype == torch.bfloat16:
        logits = logits.float()
        # Raw projections can overflow on an ignored row. ignore_index alone
        # does not stop log_softmax backward from multiplying NaN by zero.
        logits.masked_fill_(targets[:, None].eq(-1), 0)
    elif not softcapped:
        logits = logits.masked_fill(targets[:, None].eq(-1), 0)
    if reduction == 'mean':
        losses = F.cross_entropy(logits, targets, ignore_index=-1, reduction='none')
        return supervised_mean(losses, targets)
    return F.cross_entropy(logits, targets, ignore_index=-1, reduction=reduction)


class TiedOutput(Linear):
    """Project with the input table, which owns the sole checkpoint parameter."""

    def __init__(self, embedding):
        nn.Module.__init__(self)
        self.in_features = embedding.embedding_dim
        self.out_features = embedding.num_embeddings
        self.bias = None
        # Keep the reference outside the registered submodules so state_dict
        # and optimizers see the embedding only at its canonical path.
        self._embedding = (embedding,)

    @property
    def weight(self):
        return self._embedding[0].weight


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_dim = ffn_width(config)
        if hidden_dim < 1:
            raise ValueError("ffn_hidden_dim must be positive")
        activation = get_ffn_activation(config.ffn_activation)
        self.c_fc = Linear(config.n_embd, hidden_dim, bias=False)
        self.activation = config.ffn_activation
        self.activate = activation.apply
        self.fused_swiglu = (
            self.activation == "swiglu" and torch.version.cuda is not None
            and find_spec("triton") is not None
        )
        self.c_gate = Linear(config.n_embd, hidden_dim, bias=False) if activation.gated else None
        self.c_proj = Linear(hidden_dim, config.n_embd, bias=False)

    def forward(self, x):
        value = self.c_fc(x)
        if self.c_gate is None:
            return self.c_proj(self.activate(value))
        return self.c_proj(self.gated_product(self.c_gate(x), value))

    def gated_product(self, gate, value):
        if (self.fused_swiglu and self.training and gate.is_cuda and gate.device == value.device
                and gate.dtype == value.dtype == torch.bfloat16 and gate.shape == value.shape
                and gate.is_contiguous() and value.is_contiguous() and 0 < gate.numel() < 2**31
                and not torch.compiler.is_compiling() and torch.cuda.get_device_capability(gate.device)[0] >= 8):
            from nanochat.training_routes.swiglu import FusedSwiGLU
            return FusedSwiGLU.apply(gate, value)
        return self.activate(gate, value)


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = attention_class(config, layer_idx)(config, layer_idx)
        learn_block_norms = config.uses_learned_rms_norm and not config.qwen_gated_streams
        self.attn_norm = LearnedRMSNorm(config.n_embd, config.rms_norm_eps) if learn_block_norms else None
        self.ffn_norm = LearnedRMSNorm(config.n_embd, config.rms_norm_eps) if learn_block_norms else None
        self.ple = (LayerNgramEmbedding(config.ngram_buckets, config.n_embd, config.vocab_size, config.ngram_eos_id,
                                        num_streams=4 if config.qwen_gated_streams else 1)
                    if config.text_profile == "qwen4" and layer_idx == 1 and config.ngram_buckets else None)
        self.attn_stream = StreamGate(config.n_embd, eps=config.rms_norm_eps) if config.qwen_gated_streams else None
        self.mlp_stream = StreamGate(config.n_embd, eps=config.rms_norm_eps) if self.attn_stream is not None else None
        self.mlp = build_ffn(config, MLP, layer_idx)
        self.mixer = None
        if config.residual_mode != "standard":
            from nanochat.experiments.residual import DepthMixer
            self.mixer = DepthMixer(config, layer_idx)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, report_router=False, *, _validated_pos=None, shared=None,
                fla_offsets=None):
        kwargs = {} if shared is None else {"shared": shared}
        if fla_offsets is not None:
            kwargs["fla_offsets"] = fla_offsets
        normalize = getattr(self, "compiled_norm", norm) if self.training and kv_cache is None else norm
        if self.attn_stream is not None:
            read, gain = self.attn_stream(x)
        else:
            read = x
        if self.attn_stream is None:
            read = self.attn_norm(read) if self.attn_norm is not None else normalize(read)
        attention = self.attn(read, cos_sin, window_size, kv_cache,
                          attention_backend, document_mask, _validated_pos=_validated_pos, **kwargs)
        if self.attn_stream is not None:
            x = x + gain * attention.unsqueeze(-2)
            read, gain = self.mlp_stream(x)
        else:
            x = x + attention
            read = x
        if self.mlp_stream is None:
            read = self.ffn_norm(read) if self.ffn_norm is not None else normalize(read)
        routed = report_router and isinstance(self.mlp, SparseExperts)
        extra = (True,) if routed else ()
        result = self.mlp(read, *extra)
        if self.mlp_stream is not None:
            if routed:
                output, balance, z_loss = result
                result = gain * output.unsqueeze(-2), balance, z_loss
            else:
                result = gain * result.unsqueeze(-2)
        if report_router and not routed:
            return x + result, 0., 0.
        if routed:
            output, balance, z_loss = result
            return x + output, balance, z_loss
        return x + result


# Only these implementations publish all persistent state before their readout.
_CACHE_ONLY_ATTENTION = (
    CausalSelfAttention, MultiHeadLatentAttention, GatedMLA, DeepSeekSparseAttention,
    GatedDSA, SparseMQA, GatedDeltaNet, KimiDeltaAttention, GatedDeltaProduct,
    QwenSparseAttention, CompressedSparseAttention,
)


def _can_store_final_kv(block):
    if (type(block) is not Block or type(block.attn) not in _CACHE_ONLY_ATTENTION
            or type(block.mlp) is not MLP or block.attn_stream is not None
            or block.training or block.attn.training or block.ple is not None
            or getattr(block.attn, "observer", None) is not None):
        return False
    # Dynamic IndexCache may call an earlier layer's selector (and its hooks).
    if isinstance(block.attn, DeepSeekSparseAttention) and block.attn.reuse and block.attn.refresh_threshold is not None:
        return False
    # Observers and hooks that alter the computation must see the full call.
    if nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks:
        return False
    return not any(m._forward_hooks or m._forward_pre_hooks for m in block.modules())


class _WeightRevision:
    """A shared load hook, without a reference cycle back to the model."""

    def __init__(self):
        self.owner = object()

    def invalidate(self, *_):
        self.owner = object()


class GPT(ModelStats, nn.Module):
    block_type = Block

    def __init__(self, config, pad_vocab_size_to=64):
        """
        NOTE a major footgun: this __init__ function runs in meta device context (!!)
        Therefore, any calculations inside here are shapes and dtypes only, no actual data.
        => We actually initialize all data (parameters, buffers, etc.) in init_weights() instead.
        """
        super().__init__()
        validate_model_config(config)
        if config.compute_dtype is None:
            config.compute_dtype = compute_dtype_name(COMPUTE_DTYPE)
        self.compute_dtype = compute_dtype_from_name(config.compute_dtype)
        self.config = config
        self._revision = _WeightRevision()
        self.residual_path = None
        if config.residual_mode != "standard" or config.residual_span:
            from nanochat.experiments.residual import ResidualPath
            self.residual_path = ResidualPath
        from nanochat.gpu_profiles.loss import default_fused_softcap
        self.fused_softcap_ce = default_fused_softcap(config)
        self._attention_backend = None
        # Compute per-layer window sizes for sliding window attention
        # window_size is (left, right) tuple: (-1, 0) for full context, (N, 0) for sliding window
        self.window_sizes = self._compute_window_sizes(config)
        # Pad vocab for efficiency (DDP, tensor cores). This is just an optimization - outputs are cropped in forward().
        # https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        self._has_vocab_padding = padded_vocab_size != config.vocab_size
        if self._has_vocab_padding and int(os.environ.get("RANK", 0)) == 0:
            logging.getLogger(__name__).info("Padding vocab_size from %d to %d for efficiency",
                                             config.vocab_size, padded_vocab_size)
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(
                padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([self.block_type(config, layer_idx) for layer_idx in range(config.n_layer)]),
        })
        if config.learned_qk_norm is True and not any(
                isinstance(getattr(block.attn, "q_norm", None), LearnedRMSNorm) for block in self.transformer.h):
            raise ValueError("learned_qk_norm requires a layer with dense Q/K projections")
        self.control_embedding = None
        if config.conditional_embedding:
            self.enable_conditional_embedding()
        self.stream_readout = (StreamGate(config.n_embd, read_only=True, eps=config.rms_norm_eps)
                               if config.qwen_gated_streams else None)
        self.mtp_layer = PredictionLayer(config, MLP) if config.mtp_attention else None
        self.lm_head = (TiedOutput(self.transformer.wte) if config.tie_word_embeddings
                        else Linear(config.n_embd, padded_vocab_size, bias=False))
        self.lm_head.fp32_backward = True
        self.final_norm = (LearnedRMSNorm(config.n_embd, config.rms_norm_eps)
                           if config.uses_learned_rms_norm else None)
        if config.text_profile in ("plain", "minimind3"):
            self.ngram = self.backout_layer = None
        else:
            self._build_native_mixing(config)
        # Rotary buffers are non-persistent and may be constructed on meta.
        self.rotary_seq_len, _ = rotary_limits(config)
        head_dim = config.attention_head_dim
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        # A direct subtree restore bypasses the root module's load hooks.
        # Invalidate before copying any parameter, including on a failed load.
        for module in self.modules():
            if module is self or module._parameters or module._buffers:
                module.register_load_state_dict_pre_hook(self._revision.invalidate)

    @property
    def _cache_owner(self):
        return self._revision.owner

    def train(self, mode=True):
        if mode:
            self._revision.invalidate()
        return super().train(mode)

    def enable_conditional_embedding(self):
        """Attach once before optimizer construction, including a fresh SFT from BASE."""
        if self.config.text_profile == "minimind3":
            raise ValueError("minimind3 does not support conditional embeddings")
        if self.control_embedding is not None:
            return
        from dataclasses import replace
        # Shard the width dimension, not four rows, for distributed AdamW.
        self.control_embedding = nn.Parameter(torch.zeros(
            self.config.n_embd, 4, device=self.get_device(), dtype=torch.float32,
        ))
        if not self.config.conditional_embedding:
            self.config = replace(self.config, conditional_embedding=True)

    def _build_native_mixing(self, config):
        # Per-layer learnable scalars (inspired by modded-nanogpt)
        # resid_lambdas: scales the residual stream at each layer (init 1.0 = neutral)
        # x0_lambdas: blends initial embedding back in at each layer (init 0.0 = disabled)
        # Separate parameters so they can have different optimizer treatment
        # Keep the checkpoint tensors for disabled terms, frozen and outside the forward graph.
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer), requires_grad=config.residual_lambda)
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer), requires_grad=config.residual_lambda)
        # Smear: mix previous token's embedding into current token (cheap bigram-like info)
        self.ngram = BigramEmbedding(config.ngram_buckets, config.n_embd) if config.ngram_buckets and config.text_profile != "qwen4" else None
        self.smear_gate = Linear(24, 1, bias=False).requires_grad_(config.smear)
        self.smear_lambda = nn.Parameter(torch.zeros(1), requires_grad=config.smear)
        # Backout: subtract cached mid-layer residual before final norm to remove low-level features
        self.backout_layer = config.backout_layer
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1), requires_grad=self.backout_layer is not None)

    @property
    def attention_backend(self):
        return self._attention_backend.name if self._attention_backend is not None else None

    def configure_attention_backend(self, device, requested=None, *, preflight_batch_size=None, report=None,
                                    fa2_single_split=False, packed=False):
        """Bind the runtime backend after model initialization and before compilation."""
        if type(fa2_single_split) is not bool or (fa2_single_split and requested != "fa2"):
            raise ValueError("Single-split KV requires explicit fa2")
        head_dim = self.config.attention_head_dim
        if self.config.attention_variant == "kda+mha":
            if requested in (None, "auto"):
                requested = "sdpa"
            elif not any(requested == backend.name for backend in NATIVE_SDPA):
                raise ValueError("KDA+MHA requires a PyTorch SDPA backend for its MHA layers")
        elif any(getattr(self.config, name, None) for name in ("dsa_top_k", "qsa_budget", "attention_variant")):
            if requested not in (None, "auto", "sdpa"):
                raise ValueError("This attention variant requires --attention-backend auto or sdpa")
            requested = "sdpa"
        backend = resolve_attention_backend(device, self.compute_dtype, head_dim, requested, report=report, packed=packed)
        if fa2_single_split:
            from dataclasses import replace
            backend = replace(backend, fa2_single_split=True)
            if report is not None:
                report["fa2_single_split"] = True
        if report is not None:
            report.update(selected=backend.name, stage="预检")
        if preflight_batch_size is not None and backend.name in (
                "fa2", "fa3", "fa4", "fa2-torch", "sdpa-flash", "sdpa-efficient", "sdpa-fa2"):
            preflight_attention_backend(
                backend, device, self.compute_dtype, head_dim, self.config.n_head, self.config.n_kv_head,
                self.window_sizes, batch_size=preflight_batch_size, sequence_len=self.config.sequence_len,
                report=report,
            )
        self._attention_backend = backend
        if packed and preflight_batch_size is not None:
            self.preflight_packed_sdpa(device, preflight_batch_size, report=report)
        return self._attention_backend.name

    def preflight_packed_sdpa(self, device, batch_size, *, sequence_len=None, report=None):
        if (torch.device(device).type != "cuda" or self._attention_backend not in NATIVE_SDPA
                or not any(type(block.attn) is CausalSelfAttention for block in self.transformer.h)):
            return
        preflight_attention_backend(
            self._attention_backend, device, self.compute_dtype, self.config.attention_head_dim,
            self.config.n_head, self.config.n_kv_head, self.window_sizes, batch_size=batch_size,
            sequence_len=self.config.sequence_len if sequence_len is None else sequence_len, packed=True,
            report=report,
        )

    @torch.no_grad()
    def init_weights(self, *, expert_seed=None):
        """
        Initialize the full model in this one function for maximum clarity.

        wte (embedding):     normal, std=0.8 (qwen4: 0.02)
        lm_head:             normal, std=0.001 (qwen4: 0.02)
        for each block:
            attn.c_q:        uniform, std=1/sqrt(n_embd)
            attn.c_k:        uniform, std=1/sqrt(n_embd)
            attn.c_v:        uniform, std=1/sqrt(n_embd)
            attn.c_proj:     zeros
            mlp.c_fc/c_gate: independent uniform, std=0.4/sqrt(n_embd)
            mlp.c_proj:      zeros (Qwen4 uses normal std=0.02 for all MLP matrices)
        """

        self._revision.invalidate()
        if self.config.text_profile == "minimind3":
            for module in self.modules():
                if isinstance(module, LearnedRMSNorm):
                    module.reset_parameters()
                elif isinstance(module, (Linear, nn.Embedding)) and not isinstance(module, TiedOutput):
                    nn.init.normal_(module.weight, std=0.02)
            self.init_rotary_embeddings()
            if self.config.embedding_precision != "C":
                self.transformer.wte.to(dtype=self.compute_dtype)
            return
        if self.ngram is not None:
            torch.nn.init.zeros_(self.ngram.weight)
        if self.control_embedding is not None:
            torch.nn.init.zeros_(self.control_embedding)
        # Embedding and unembedding
        if self.config.tie_word_embeddings:
            torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.02)
        elif self.config.text_profile == "qwen4":
            torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.02)
            torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        else:
            torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
            torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Transformer blocks: uniform init with bound = sqrt(3) * std (same standard deviation as normal)
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5 # sqrt(3) multiplier makes sure Uniform achieves the same std as Normal
        for layer_idx, block in enumerate(self.transformer.h):
            if isinstance(block.attn, GatedDeltaNet) and block.attn.grouped_values:
                block.attn.decay_log_scale.uniform_(0.01, 16).log_()
                block.attn.decay_bias.fill_(1)
                block.attn.output_scale.fill_(1)
            if self.config.text_profile == "qwen4":
                # Match the Qwen4 reference initializer: ordinary projections
                # use N(0, initializer_range), including the attention and MoE
                # output projections that nanochat otherwise zero-initializes.
                if isinstance(block.attn, GatedDeltaNet):
                    nn.init.normal_(block.attn.taps, mean=0.0, std=0.02)
                if getattr(block.attn, "reference_selection", False):
                    for scale in (block.attn.attention_q_scale, block.attn.attention_k_scale,
                                  block.attn.query_scale, block.attn.key_scale):
                        nn.init.ones_(scale)
                for module in block.attn.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if block.ple is not None:
                    block.ple.reset_parameters()
                    for module in block.ple.modules():
                        if isinstance(module, nn.Linear):
                            nn.init.normal_(module.weight, mean=0.0, std=0.02)
                for stream in (block.attn_stream, block.mlp_stream):
                    if stream is not None:
                        stream.reset_parameters()
                if block.mixer is not None:
                    block.mixer.reset_parameters()
                # to_empty discards the registered zero buffer. Keep the Qwen
                # projection initializer below and initialize only the bias.
                if isinstance(block.mlp, SparseExperts) and block.mlp.bias_rate:
                    nn.init.zeros_(block.mlp.route_bias)
                self._init_ffn_weights(block.mlp, s, layer_idx, expert_seed)
                continue
            if isinstance(block.attn, GatedDeltaNet):
                torch.nn.init.uniform_(block.attn.taps, -0.5, 0.5)
            if getattr(block.attn, "reference_selection", False):
                torch.nn.init.ones_(block.attn.attention_q_scale)
                torch.nn.init.ones_(block.attn.attention_k_scale)
                torch.nn.init.ones_(block.attn.query_scale)
                torch.nn.init.ones_(block.attn.key_scale)
            for projection in block.attn.children():
                if isinstance(projection, LearnedRMSNorm):
                    continue
                if getattr(projection, "zero_init", False):
                    nn.init.zeros_(projection.weight)
                elif projection is not block.attn.c_proj:
                    bound = (3 / projection.in_features) ** 0.5
                    torch.nn.init.uniform_(projection.weight, -bound, bound)
            torch.nn.init.zeros_(block.attn.c_proj.weight) # projections are zero
            if hasattr(block.attn, "reset_attention_parameters"):
                block.attn.reset_attention_parameters()
            if block.ple is not None:
                block.ple.reset_parameters()
            for stream in (block.attn_stream, block.mlp_stream):
                if stream is not None:
                    stream.reset_parameters()
            if block.mixer is not None:
                block.mixer.reset_parameters()
            if isinstance(block.mlp, SparseExperts):
                block.mlp.init_router(s)
            self._init_ffn_weights(block.mlp, s, layer_idx, expert_seed)

        if self.stream_readout is not None:
            self.stream_readout.reset_parameters()
        if self.mtp_layer is not None:
            for module in self.mtp_layer.modules():
                if isinstance(module, nn.Linear):
                    if self.config.text_profile == "qwen4":
                        nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    else:
                        module.reset_parameters()

        if self.config.text_profile != "plain":
            self._init_native_mixing()
        if self.config.uses_learned_rms_norm or self.config.uses_learned_qk_norm:
            for module in self.modules():
                if isinstance(module, LearnedRMSNorm):
                    module.reset_parameters()
        self.init_rotary_embeddings()

        if self.config.embedding_precision != "C":
            self.transformer.wte.to(dtype=self.compute_dtype)
            if self.ngram is not None:
                self.ngram.to(dtype=self.compute_dtype)

    def _init_ffn_weights(self, ffn, scale, layer_idx, expert_seed):
        def initialize(module, generator=None):
            for child in module.modules():
                if self.config.text_profile == "qwen4":
                    if isinstance(child, nn.Linear):
                        nn.init.normal_(child.weight, mean=0.0, std=0.02, generator=generator)
                elif isinstance(child, MLP):
                    nn.init.uniform_(child.c_fc.weight, -scale * 0.4, scale * 0.4, generator=generator)
                    if child.c_gate is not None:
                        nn.init.uniform_(child.c_gate.weight, -scale * 0.4, scale * 0.4, generator=generator)
                    nn.init.zeros_(child.c_proj.weight)

        if expert_seed is None or not isinstance(ffn, SparseExperts):
            initialize(ffn)
            return
        # Replicas consume the same default RNG stream on every rank.
        # Each routed expert uses an independent stream keyed by its global ID.
        for name, module in ffn.named_children():
            if name != "experts":
                initialize(module)
        for index, expert in enumerate(ffn.experts, start=ffn.expert_start):
            identity = f"nanochat-ep-v1:{expert_seed}:{layer_idx}:{index}".encode("ascii")
            seed = int.from_bytes(hashlib.sha256(identity).digest()[:8], "little")
            generator = torch.Generator(device=expert.c_fc.weight.device).manual_seed(seed)
            initialize(expert, generator)

    @torch.no_grad()
    def _init_native_mixing(self):
        # Per-layer resid init: stronger residual at early layers, weaker at deep layers
        n_layer = self.config.n_layer
        for i in range(n_layer):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
        # Decaying x0 init: earlier layers get more input embedding blending
        for i in range(n_layer):
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))

        if self.config.depth_init == "identity":
            self.resid_lambdas.fill_(1.0)
            self.x0_lambdas.zero_()
        elif self.config.depth_init == "scaled" and n_layer > 6:
            # Conservative hypothesis for deeper stacks, anchored at six layers.
            scale = 6.0 / n_layer
            self.resid_lambdas.sub_(1.0).mul_(scale).add_(1.0)
            self.x0_lambdas.mul_(scale)

        # Smear/backout scalars and smear gate must be explicitly initialized
        torch.nn.init.zeros_(self.smear_lambda)
        torch.nn.init.constant_(self.backout_lambda, 0.2)
        torch.nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)

    def init_rotary_embeddings(self):
        """Rebuild the non-persistent RoPE buffers on the embedding device."""
        head_dim = self.config.attention_head_dim
        self.cos, self.sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)

    @property
    def rotary_capacity(self):
        if self.config.position is not None or self.config.qsa_dynamic_rope:
            return rotary_limits(self.config)[1]
        return min(self.cos.size(1), self.sin.size(1))

    def extend_training_context(self, length):
        """Adopt the longer training window reserved by a full-attention Base model."""
        from dataclasses import replace

        config = self.config
        position = config.position
        if (position is None or position.max_position_embeddings is None
                or length > position.max_position_embeddings or config.window_pattern != "L"
                or config.long_window is not None):
            raise ValueError(f"SFT context {length} exceeds the Base training context "
                             f"{config.sequence_len} without a matching full-attention RoPE reservation")
        extended = replace(config, sequence_len=length)
        validate_model_config(extended)
        self.grow_rotary_cache(length)
        self.config = extended
        self.window_sizes = self._compute_window_sizes(extended)
        self._revision.invalidate()

    def check_qsa_rotary_stream(self):
        # Each request owns its pages, but all requests share these growing
        # tables. A second CUDA stream could see a newly published buffer
        # before its producing kernels have finished.
        if self.cos.is_cuda:
            current = torch.cuda.current_stream(self.cos.device).cuda_stream
            if self.__dict__.setdefault("_qsa_rotary_stream", current) != current:
                raise RuntimeError("Cached dynamic QSA RoPE requires one CUDA stream per model")

    def grow_rotary_cache(self, required):
        if type(required) is not int or required < 1 or required > self.rotary_capacity:
            raise ValueError(f"RoPE length {required} exceeds configured limit {self.rotary_capacity}")
        if required <= self.cos.size(1):
            return
        if not self.config.qsa_dynamic_rope and (self.config.position is None or not self.config.position.dynamic_cache):
            raise ValueError("A static RoPE cache cannot grow")
        # A later training forward can save these tensors for backward, even
        # when the first request for a longer prefix came from inference.
        size = min(self.rotary_capacity, max(required, 2 * self.cos.size(1)))
        with torch.inference_mode(False), torch.no_grad():
            start = self.cos.size(1)
            cos, sin = self._precompute_rotary_embeddings(size, self.config.attention_head_dim, start=start)
            cos, sin = torch.cat((self.cos, cos), 1), torch.cat((self.sin, sin), 1)
        self.cos, self.sin = cos, sin
        self.rotary_seq_len = size

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=ROPE_BASE, device=None, *, start=0):
        # autodetect the device from model embeddings
        if device is None:
            device = self.transformer.wte.weight.device
        if self.config.position is not None:
            base = self.config.position.base
            head_dim = int(head_dim * self.config.position.partial_rotary_factor)
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        if self.config.text_profile == "qwen4":
            base = 10_000_000
            rotary_width = self.config.qsa_rope_dim or max(2, 2 * (head_dim // 8))
        else:
            rotary_width = head_dim
        inv_freq = 1.0 / (base ** (channel_range / rotary_width))
        # stride the time steps
        t = torch.arange(start, seq_len, dtype=torch.float32, device=device)
        # calculate the rotation frequencies at each (time, channel) pair
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.to(self.rotary_dtype), sin.to(self.rotary_dtype)
        cos, sin = cos[None, :, None, :], sin[None, :, None, :] # add batch and head dims for later broadcasting
        return cos, sin

    @property
    def rotary_dtype(self):
        return torch.float32 if self.config.text_profile == "minimind3" else self.compute_dtype

    def _compute_window_sizes(self, config):
        return attention_window_sizes(config)

    def get_device(self):
        return self.transformer.wte.weight.device

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                        weight_decay=0.0, scalar_lr=0.5, *, adamw_weight_decay=None,
                        gdn_qkv_split="whole", muon_ns_steps=5, matrix_optimizer="muon",
                        adamw_matrix_lr=ADAMW_MATRIX_LR, adamw_matrix_weight_decay=ADAMW_MATRIX_DECAY):
        if matrix_optimizer not in ("muon", "adamw"):
            raise ValueError("Invalid Transformer matrix optimizer")
        if matrix_optimizer == "adamw" and (
                gdn_qkv_split != "whole" or muon_ns_steps != 5 or getattr(self, "expert_parallel", False)):
            raise ValueError("AdamW matrices are incompatible with Muon QKV/iteration policies or expert parallelism")
        model_dim = self.config.n_embd

        # Separate out all parameters into groups
        layer_tables = [p for block in self.transformer.h if block.ple is not None
                        for p in block.ple.lookup.parameters()]
        table_set = set(layer_tables)
        norm_params = [module.weight for module in self.modules() if isinstance(module, LearnedRMSNorm)]
        nonmatrix_params = table_set | set(norm_params)
        matrix_params = [p for p in self.transformer.h.parameters() if p not in nonmatrix_params]
        if self.stream_readout is not None:
            matrix_params.extend(self.stream_readout.parameters())
        if self.mtp_layer is not None:
            matrix_params.extend(self.mtp_layer.parameters())
        embedding_params = list(self.transformer.wte.parameters()) + layer_tables
        if self.control_embedding is not None:
            embedding_params.append(self.control_embedding)
        if self.ngram is not None:
            embedding_params.append(self.ngram.weight)
        lm_head_params = list(self.lm_head.parameters())
        resid_params, x0_params, smear_params = [], [], []
        if self.config.text_profile not in ("plain", "minimind3"):
            resid_params = [self.resid_lambdas]
            x0_params = [self.x0_lambdas]
            smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]

        # Preserve the order within each bucket, including the trailing MTP rows.
        families = (matrix_params, embedding_params, lm_head_params, resid_params, x0_params, smear_params, norm_params)
        for params in families:
            params[:] = [p for p in params if p.requires_grad]
        trainable = {p for p in self.parameters() if p.requires_grad}
        if not trainable:
            raise ValueError("Cannot build an optimizer without trainable parameters")
        if sum(map(len, families)) != len(trainable) or set().union(*families) != trainable:
            raise ValueError("Optimizer groups must cover every trainable parameter exactly once")

        # Scale the LR for the AdamW parameters by ∝1/√dmodel (tuned for 768 dim model)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the LR for the AdamW parameters ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")

        # Build param_groups with all required fields explicit
        param_groups = [
            # AdamW groups (embeddings, lm_head, scalars)
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001,
                 state_dtype='param'),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
            dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),  # higher beta1 for x0
            # Preserve the reference peak (scalar_lr=0.5 -> 0.2), while
            # respecting the caller's batch scaling and scalar LR override.
            dict(kind='adamw', params=smear_params, lr=scalar_lr * 0.4, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        param_groups = [group for group in param_groups if group["params"]]
        if adamw_weight_decay is not None:
            for group in param_groups:
                group["weight_decay"] = adamw_weight_decay
        if norm_params:
            param_groups.append(dict(kind="adamw", params=norm_params, lr=adamw_matrix_lr,
                                     betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, state_dtype="float32"))
        if matrix_optimizer == "adamw" and matrix_params:
            param_groups.append(dict(
                kind="adamw", matrix=True, params=matrix_params, lr=adamw_matrix_lr,
                betas=(0.9, 0.95), eps=1e-8, weight_decay=adamw_matrix_weight_decay,
                state_dtype="float32",
            ))
        # Only GDN's fused QKV has the [projection, head, channel] layout.
        if gdn_qkv_split not in ("whole", "projection", "head"):
            raise ValueError("Invalid GDN QKV split")
        layouts = {}
        if gdn_qkv_split != "whole":
            for block in self.transformer.h:
                attn = block.attn
                if type(attn) is GatedDeltaNet:
                    if gdn_qkv_split == "projection" and attn.grouped_values:
                        layouts[attn.qkv.weight] = (0, attn.qkv_widths)
                    else:
                        layouts[attn.qkv.weight] = (attn.dim if gdn_qkv_split == "head" else model_dim, ())
            if not layouts:
                raise ValueError("GDN QKV splitting requires GatedDeltaNet layers")
        buckets = {}
        if matrix_optimizer == "muon":
            for p in matrix_params:
                buckets.setdefault((p.shape, layouts.get(p, (0, ()))), []).append(p)
        # Small DSA rounding differences are amplified by BF16 Newton-Schulz
        # iterations. Keep the choice in the checkpointed Muon group policy.
        precise_dsa = (torch.are_deterministic_algorithms_enabled()
                       and self.get_device().type == "cuda"
                       and any(isinstance(m, DeepSeekSparseAttention) for m in self.modules()))
        for (_, (block_rows, block_splits)), group_params in sorted(buckets.items()):
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                block_rows=block_rows,
                **({"block_splits": block_splits} if block_splits else {}),
                momentum=0.95, ns_steps=muon_ns_steps, beta2=0.9, weight_decay=weight_decay,
                use_bf16=(self.compute_dtype == torch.bfloat16 and not precise_dsa
                          and not getattr(self, "cpu_fp32_optimizer", False)),
            ))

        if getattr(self, "expert_parallel", False):
            private = {p for name, p in self.named_parameters() if ".mlp.experts." in name}
            groups = []
            for group in param_groups:
                shared = [p for p in group["params"] if p not in private]
                owned = [p for p in group["params"] if p in private]
                if not owned:
                    groups.append(group)
                    continue
                if group["kind"] != "muon":
                    raise ValueError("Expected matrix-only routed experts")
                if shared:
                    groups.append(dict(group, params=shared))
                groups.append(dict(group, params=owned, expert_local=True))
            param_groups = groups
        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def _project_logits(self, states):
        """Project selected hidden states with the selected profile's logit rule."""
        logits = self.lm_head(states)[..., :self.config.vocab_size]
        if self.config.text_profile in ("qwen4", "minimind3"):
            return logits
        softcap = 15
        logits = logits.float()
        return softcap * torch.tanh(logits / softcap)

    def _projected_ce(self, states, targets, reduction):
        return _supervised_cross_entropy(self._project_logits(states), targets, reduction,
                                         softcapped=self.config.text_profile not in ("qwen4", "minimind3"))

    def _sparse_supervised_loss(self, states, targets, reduction, capacity, targets_verified=False):
        """Use a fixed projection capacity and fall back to dense when needed.

        A fixed capacity keeps the LM Head input shape stable under compile. A
        window with more supervised positions than the configured capacity is
        still correct: it simply uses the normal full projection for that step.
        """
        if reduction not in ('mean', 'sum', 'none'):
            raise ValueError(f"Unsupported loss_reduction: {reduction!r}")
        flat_targets = targets.reshape(-1)
        total_positions = flat_targets.numel()
        if type(capacity) is not int or capacity < 1:
            raise ValueError("sparse_lm_head_capacity must be a positive integer")
        if capacity >= total_positions:
            return None

        def score_rows(rows, labels):
            return self._projected_ce(rows, labels, reduction)

        def sparse_path(x, y):
            flat_y = y.reshape(-1)
            valid_y = flat_y != -1
            position = torch.arange(total_positions, device=y.device)
            rank = torch.where(valid_y, total_positions - position, 0)
            selected = torch.topk(rank, capacity, dim=0).indices
            rows = x.reshape(-1, x.size(-1))
            if (targets_verified and torch.compiler.is_compiling() and rows.is_cuda
                    and rows.dtype == torch.bfloat16):
                # The dynamic path below already has a torch.cond boundary.
                selected_states = _GatherSupervised.apply(rows, selected)
            else:
                selected_states = rows.index_select(0, selected)
            selected_targets = flat_y.index_select(0, selected)
            losses = score_rows(selected_states, selected_targets)
            if reduction == 'none':
                return torch.zeros_like(flat_y, dtype=losses.dtype).scatter(0, selected, losses)
            return losses

        if targets_verified:
            return sparse_path(states, targets)
        valid = flat_targets != -1
        if torch.compiler.is_compiling():
            def dense_path(x, y):
                return self._projected_ce(x, y, reduction)
            return torch.cond(valid.sum() > capacity, dense_path, sparse_path, (states, targets))
        if int(valid.sum().item()) > capacity:
            return None
        return sparse_path(states, targets)

    def uses_latent_kv(self):
        return self.config.use_mla or self.config.latent_dsa or self.config.attention_variant in LATENT

    def kv_cache_options(self):
        options = dict(kv_layers=self.kv_cache_layers(), latent=self.uses_latent_kv())
        if self.config.attention_variant in ("csa2", "gdp+sparse-mqa"):
            options["single_kv_head"] = True
        return options

    def kv_cache_layers(self):
        """Token KV is allocated once per owning layer, apart from recurrent state."""
        return tuple(i for i, block in enumerate(self.transformer.h)
                     if not isinstance(block.attn, GatedDeltaNet)
                     and not getattr(block.attn, "recurrent_state", False)
                     and getattr(block.attn, "owns_kv", True)
                     and not (isinstance(block.attn, CompressedSparseAttention) and block.attn.mode != 0))

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean',
                document_ids=None, *, logits_mode='all',
                sparse_lm_head_capacity=None, sparse_lm_head_targets_verified=False,
                mtp_depth=0, mtp_weight=0.1, mtp_bos=None,
                router_balance=0.0, router_z_loss=0.0, return_loss_components=False, _packed_offsets=None,
                control_level=None):
        """执行模型前向传播；targets 只用于训练，kv_cache 只用于推理。"""
        B, T = idx.size()
        if self.control_embedding is None and control_level is not None:
            raise ValueError("control_level requires a conditional embedding checkpoint")
        if logits_mode not in ('all', 'last', 'none', 'hidden'):
            raise ValueError(f"Unknown logits_mode: {logits_mode!r}")
        if logits_mode != 'all' and targets is not None:
            raise ValueError(f"logits_mode={logits_mode!r} does not support targets")
        if sparse_lm_head_capacity is not None and targets is None:
            raise ValueError("sparse_lm_head_capacity requires targets")
        if sparse_lm_head_targets_verified and sparse_lm_head_capacity is None:
            raise ValueError("Verified sparse targets require an explicit capacity")
        if targets is not None and targets.shape != idx.shape:
            raise ValueError("targets must match the input shape")
        if logits_mode == 'none':
            from nanochat.generation.cache import KVCache
            if not isinstance(kv_cache, KVCache):
                raise TypeError("logits_mode='none' requires a KVCache")
        if any(type(weight) not in (float, int) or not 0 <= weight < float("inf")
               for weight in (router_balance, router_z_loss)):
            raise ValueError("Router losses require finite nonnegative weights")
        if self.config.router_bias_rate and router_balance:
            raise ValueError("Adaptive routing requires zero auxiliary balance loss")
        report_router = bool(router_balance or router_z_loss)
        if report_router and (not self.config.experts or targets is None or loss_reduction != "sum"
                              or sparse_lm_head_capacity is not None):
            raise ValueError("Router losses require MoE and dense summed targets")
        if return_loss_components and (targets is None or loss_reduction != "sum"
                                       or sparse_lm_head_capacity is not None):
            raise ValueError("Loss components require dense summed targets")
        if mtp_depth and (targets is None or loss_reduction != "sum" or mtp_bos is None
                          or not 0 < mtp_depth < T or sparse_lm_head_capacity is not None):
            raise ValueError("MTP requires dense summed targets, BOS and depth below sequence length")
        if mtp_depth and self.mtp_layer is None:
            raise ValueError("MTP requires a dedicated attention decoder")
        if mtp_depth and mtp_weight == 0:
            raise ValueError("A dedicated MTP decoder requires positive MTP weight")
        if kv_cache is not None and targets is not None:
            raise ValueError("Cached forward is inference-only; targets must be None")
        if getattr(self, "inference_qsa_backend", None) == "flashinfer":
            from nanochat.attention.flashinfer_qsa import validate_flashinfer_execution
            validate_flashinfer_execution(idx.device, self.compute_dtype, training=self.training, forward=True)
        paged = kv_cache is not None and getattr(kv_cache, "qsa_paged_cache", False)
        if paged and (self.training or torch.is_grad_enabled() or self.config.qsa_budget is None):
            raise ValueError("QSA Paged Cache requires GDN+QSA evaluation without gradients")
        if document_ids is not None:
            if kv_cache is not None:
                raise ValueError("document_ids are supported for full-sequence training/evaluation only.")
            if document_ids.shape != idx.shape or document_ids.device != idx.device:
                raise ValueError("document_ids must match the shape and device of idx.")
            if document_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("document_ids must have an integer dtype.")

        # Grab the rotary embeddings for the current sequence length (they are of shape (1, seq_len, 1, head_dim/2))
        if B < 1:
            raise ValueError("Input batch must contain at least one sequence")
        if T < 1:
            raise ValueError("Input must contain at least one token")
        if self._has_vocab_padding or torch.compiler.is_compiling():
            # Padding rows have no IDs, and compiled embedding can wrap negative indices.
            valid = (idx >= 0) & (idx < self.config.vocab_size)
            torch._assert_async(valid.all(), "Input token outside vocabulary")
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == self.rotary_dtype, f"Rotary embeddings must be in {self.rotary_dtype}, got {self.cos.dtype}"
        attention_backend = self._attention_backend
        if attention_backend is None:
            head_dim = self.config.attention_head_dim
            sparse = self.config.dsa_top_k is not None or self.config.qsa_budget is not None
            requested = "sdpa" if sparse or self.config.attention_variant else None
            attention_backend = resolve_attention_backend(idx.device, self.compute_dtype, head_dim, requested,
                                                          packed=document_ids is not None)
        # if kv cache exists, we need to offset the rotary embeddings to the current position in the cache
        T0 = 0
        if kv_cache is not None:
            T0 = kv_cache.validate_layout()
            if T0 and kv_cache.state_owner is not self._cache_owner:
                raise ValueError("KV cache belongs to another model or weight revision")
            validate_request_level(control_level, self.control_embedding is not None)
            if T0 and getattr(kv_cache, "control_level", None) != control_level:
                raise ValueError("control_level cannot change within a KV cache")
            uses_hybrid = (self.config.qsa_budget is not None
                           or self.config.attention_variant in (*RECURRENT, *LINEAR)
                           or (kv_cache.latent and self.config.latent_dsa))
            if uses_hybrid:
                kv_cache.pending_hybrid.clear()
                if T0 and any(i not in kv_cache.hybrid for i, block in enumerate(self.transformer.h)
                              if self.config.qsa_budget is not None or isinstance(block.attn, GatedDeltaNet)
                              or getattr(block.attn, "recurrent_state", False)
                              or (kv_cache.latent and self.config.latent_dsa and not block.attn.reuse)):
                    raise ValueError("Missing hybrid attention cache state")
            head_dim = self.config.attention_head_dim
            if kv_cache.single_kv_head and self.config.attention_variant not in ("csa2", "gdp+sparse-mqa"):
                raise ValueError("This model does not support single-head KV storage")
            if kv_cache.latent and not self.uses_latent_kv():
                raise ValueError("Latent cache requires MLA")
            if (kv_cache.n_layers != self.config.n_layer or kv_cache.batch_size != B
                    or kv_cache.n_heads != self.config.n_kv_head or kv_cache.head_dim != head_dim
                    or kv_cache.k_cache.device != idx.device or getattr(kv_cache, 'compute_dtype', kv_cache.k_cache.dtype) != self.compute_dtype):
                raise ValueError("KV cache is incompatible with this model and input")
            prev = kv_cache.prev_embedding
            if not self.config.smear and self.config.text_profile != "qwen4":
                if prev is not None:
                    raise ValueError("KV cache with Smear disabled must not contain prev_embedding")
            elif T0 == 0:
                if prev is not None:
                    raise ValueError("Empty KV cache must not have prev_embedding")
            elif (prev is None or prev.shape != (B, 1, self.config.n_embd)
                    or prev.device != idx.device or prev.dtype != self.compute_dtype):
                raise ValueError("Non-empty KV cache has invalid prev_embedding")
            if T0 + T > kv_cache.max_seq_len and hasattr(kv_cache, "growth"):
                from nanochat.quantization.cache import grow
                grow(kv_cache, T0, T0 + T)
            if T0 + T > kv_cache.max_seq_len:
                raise ValueError(f"KV cache capacity exceeded: pos={T0}, new={T}, capacity={kv_cache.max_seq_len}")
            if self.config.qsa_dynamic_rope:
                self.check_qsa_rotary_stream()
            if paged:
                kv_cache.reserve_qsa(T0, T0 + T)
            for window_size in self.window_sizes:
                check_cached_attention_backend(attention_backend, T, T0 + T, window_size)
        if T0 + T > self.cos.size(1):
            if self.config.position is None and not self.config.qsa_dynamic_rope:
                raise ValueError(f"RoPE capacity exceeded: pos={T0}, new={T}, capacity={self.cos.size(1)}")
            self.grow_rotary_cache(T0 + T)
        cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T]
        document_masks = {}
        fla_offsets = None
        if document_ids is not None:
            positions = torch.arange(T, device=idx.device)
            starts = torch.cat((torch.ones_like(document_ids[:, :1], dtype=torch.bool),
                                document_ids[:, 1:] != document_ids[:, :-1]), dim=1)
            if (self.config.attention_variant == "gdn"
                    or (self.config.qsa_budget is not None and (
                        self.config.qsa_attention_backend != "reference"
                        or getattr(self, "inference_qsa_backend", None) == "flashinfer"))):
                # Both GDN and QSA consume segment boundaries directly. Reused
                # document labels must never connect disjoint packed segments.
                segments = torch.cumsum(starts, 1, dtype=torch.int32)
                document_masks = dict.fromkeys(self.window_sizes, (positions, segments))
            elif attention_backend.name == "fa2":
                offsets = packed_offsets(starts) if _packed_offsets is None else _packed_offsets
                document_masks = dict.fromkeys(self.window_sizes, offsets)
            else:
                document_masks = packed_document_attention_masks(positions, starts, self.window_sizes)
            if idx.is_cuda and T >= 8 and any(
                isinstance(block.attn, GatedDeltaNet) and block.attn.full_sequence_backend == "fla"
                for block in self.transformer.h
            ):
                # FLA layers consume the same immutable packing for this
                # forward, including a new sequence at every batch-row start.
                fla_offsets = packed_offsets(starts)

        # Embed the tokens
        x = self.transformer.wte(idx)
        if self.ngram is not None:
            previous = None if kv_cache is None else kv_cache.prev_token
            if kv_cache is not None and bool(T0) != (previous is not None):
                raise ValueError("Missing or stale bigram cache state")
            x = x + self.ngram(idx, starts if document_ids is not None else None, previous)
        x = x.to(self.compute_dtype) # ensure activations use the configured compute dtype
        if self.control_embedding is not None:
            x = inject_control(x, self.control_embedding, control_level, cached=kv_cache is not None)
        normalize = getattr(self, "compiled_norm", norm) if self.training and kv_cache is None else norm
        if self.config.text_profile not in ("qwen4", "minimind3"):
            x = normalize(x)

        # Smear: mix previous token's embedding into current position (cheap bigram info)
        next_embedding = None
        if self.config.text_profile == "qwen4":
            if kv_cache is not None:
                # Keep the cache layout compatible with existing native paths.
                next_embedding = x[:, -1:, :].clone()
        elif self.config.smear and kv_cache is None:
            # A single-token prompt has no previous embedding to mix in.
            if T > 1:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
                if document_ids is not None:
                    gate = gate * (~starts[:, 1:]).unsqueeze(-1)
                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        elif self.config.smear:
            # KV cache inference: read prev embedding from cache, store current for next step
            x_pre_smear = kv_cache.prev_embedding
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
            if T == 1:
                next_embedding = x
                if x_pre_smear is not None:
                    x = x + gate * x_pre_smear
            else:
                first = x[:, :1] if x_pre_smear is None else x[:, :1] + gate[:, :1] * x_pre_smear
                next_embedding = x[:, -1:, :].clone()
                x = torch.cat([first, x[:, 1:] + gate[:, 1:] * x[:, :-1]], dim=1)

        # Forward the trunk of the Transformer
        if self.stream_readout is not None:
            x = x.unsqueeze(-2).expand(-1, -1, 4, -1)
        x0 = x if self.config.residual_lambda else None
        x_backout = None
        penalties = 0
        measured_balance = measured_z_loss = 0
        metric_dtype = torch.float32 if x.device.type == "mps" else torch.float64
        path = self.residual_path(self.config) if self.residual_path is not None else None
        shared = {} if self.config.attention_variant in SHARED or self.config.dsa_index_pattern else None
        for i, block in enumerate(self.transformer.h):
            if block.ple is not None:
                cached = kv_cache.hybrid[-1] if kv_cache is not None and T0 else None
                x, ple_state = block.ple(x, idx, starts if document_ids is not None else None, cached)
                if kv_cache is not None:
                    kv_cache.pending_hybrid[-1] = ple_state
            mixed = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0 if x0 is not None else x
            x = mixed if path is None else path.read(block, i, x, mixed)
            del mixed
            window_size = self.window_sizes[i]
            layer_offsets = (fla_offsets if isinstance(block.attn, GatedDeltaNet)
                             and block.attn.full_sequence_backend == "fla" else None)
            # The last layer still owns its KV, index and recurrent state.
            # Cross-layer selections in shared expire with this forward.
            if (logits_mode == "none" and i == self.config.n_layer - 1
                    and not self.training and torch.is_inference_mode_enabled()
                    and attention_backend.name.startswith("sdpa") and path is None
                    and _can_store_final_kv(block)):
                kwargs = {} if shared is None else {"shared": shared}
                read = block.attn_norm(x) if block.attn_norm is not None else norm(x)
                block.attn(read, cos_sin, window_size, kv_cache, attention_backend,
                           _validated_pos=T0, _store_only=True, **kwargs)
                break
            kwargs = {} if layer_offsets is None else {"fla_offsets": layer_offsets}
            x = block(x, cos_sin, window_size, kv_cache, attention_backend,
                      document_masks.get(window_size), report_router,
                      _validated_pos=T0 if kv_cache is not None else None, shared=shared, **kwargs)
            if report_router:
                x, balance, z_loss = x
                if router_balance:
                    penalties = penalties + router_balance * balance
                    if return_loss_components and isinstance(block.mlp, SparseExperts):
                        measured_balance = measured_balance + balance.detach().to(metric_dtype)
                if router_z_loss:
                    penalties = penalties + router_z_loss * z_loss
                    if return_loss_components and isinstance(block.mlp, SparseExperts):
                        measured_z_loss = measured_z_loss + z_loss.detach().to(metric_dtype)
            if path is not None:
                x = path.write(block, i, x)
            if i == self.backout_layer:
                x_backout = x
        if logits_mode != 'none':
            if x_backout is not None:
                x = x - self.backout_lambda.to(x.dtype) * x_backout
            if self.stream_readout is not None:
                x = self.stream_readout(x)
            if self.final_norm is not None:
                x = self.final_norm(x)
            elif self.stream_readout is None:
                x = normalize(x)
            if logits_mode == 'last':
                x = x[:, -1:, :]

        if targets is None:
            if logits_mode == 'none':
                output = None
            elif logits_mode == 'hidden':
                output = x
            else:
                output = self._project_logits(x)
            if kv_cache is not None:
                # Only publish a successful chunk. Retries overwrite any uncommitted suffix.
                next_token = idx[:, -1:].clone() if self.ngram is not None else None
                kv_cache.advance(T, _validated_pos=T0)
                kv_cache.state_owner = self._cache_owner
                if self.control_embedding is not None:
                    kv_cache.control_level = control_level
                if uses_hybrid:
                    kv_cache.hybrid, kv_cache.pending_hybrid = kv_cache.pending_hybrid, {}
                kv_cache.prev_embedding = next_embedding
                kv_cache.prev_token = next_token
            return output

        if mtp_depth or report_router or return_loss_components:
            ce = primary = self._training_loss(x, targets, "sum")
            if report_router:
                routed_layers = self.config.n_layer - self.config.first_dense_layers
                supervised = targets.ne(-1).sum()
                penalty = penalties * supervised / routed_layers
                primary = primary + penalty.to(primary.dtype)
            if mtp_depth:
                mtp_args = {"count_targets": True} if return_loss_components else {}
                mtp = auxiliary_loss(self, x, targets, mtp_depth, mtp_bos, document_ids, input_ids=idx,
                                     **mtp_args)
                if return_loss_components:
                    mtp, mtp_targets = mtp
                primary = primary + mtp_weight * mtp
            if return_loss_components:
                zero = ce.new_zeros((), dtype=metric_dtype)
                return primary, torch.stack((
                    ce.detach().to(metric_dtype),
                    measured_balance * supervised / routed_layers if router_balance else zero,
                    measured_z_loss * supervised / routed_layers if router_z_loss else zero,
                    mtp.detach().to(metric_dtype) if mtp_depth else zero,
                    mtp_targets.to(metric_dtype) if mtp_depth else zero,
                ))
            return primary

        if sparse_lm_head_capacity is not None:
            if self.training and getattr(self, "require_fused_ce", False):
                raise RuntimeError("--fused-ce=on cannot use sparse LM head loss")
            sparse_loss = self._sparse_supervised_loss(
                x, targets, loss_reduction, sparse_lm_head_capacity, sparse_lm_head_targets_verified,
            )
            if sparse_loss is not None:
                return sparse_loss

        return self._training_loss(x, targets, loss_reduction)

    def _training_loss(self, x, targets, loss_reduction):
        if (self.fused_softcap_ce and self.training and x.is_cuda
                and torch.version.cuda and targets.dtype == torch.long and targets.device == x.device
                and loss_reduction in ("mean", "sum", "none")
                and 0 < targets.numel() * self.config.vocab_size < 2**31):
            from nanochat.training_routes.softcap_ce import softcap_ce
            return softcap_ce(self.lm_head(x), targets, loss_reduction, vocab_size=self.config.vocab_size)
        if self.training and getattr(self, "require_fused_ce", False):
            raise RuntimeError("--fused-ce=on cannot fall back to ordinary CE; check CUDA, "
                               "int64 labels, reduction and projection size")
        return self._projected_ce(x, targets, loss_reduction)

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42, *, control_level=None):
        """
        Naive autoregressive streaming inference.
        To make it super simple, let's assume:
        - batch size is 1
        - ids and the yielded tokens are simple Python lists and ints
        """
        from nanochat.generation_config import validate_prompt_tokens
        if not isinstance(tokens, list):
            raise ValueError("tokens must be a list")
        validate_prompt_tokens(tokens, self.config.vocab_size)
        if control_level is not None:
            validate_request_level(control_level, self.control_embedding is not None)
        if type(max_tokens) is not int or max_tokens < 0:
            raise ValueError("max_tokens must be nonnegative")
        # Use the same sampling policy as Engine for full-prefix generation.
        from nanochat.generation.sampling import _sample_next_token
        from nanochat.generation_config import validate_sampling_config
        temperature, top_k = validate_sampling_config(temperature, top_k)
        # This direct generator has no checkpoint metadata. An unvalidated model
        # follows the same conservative default as Engine.
        context_policy = getattr(self, "context_policy", None) or resolve_context_policy(self.config)
        context_policy.check_request(len(tokens), max_tokens, model=self)
        if max_tokens == 0:
            return
        device = self.get_device()
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device) # add batch dim
        options = {} if control_level is None else {"control_level": control_level}
        for _ in range(max_tokens):
            # Keep the full causal prefix, but project only the next-token state.
            logits = self.forward(ids, logits_mode="last", **options)[:, -1, :]
            next_ids = _sample_next_token(logits, rng, temperature, top_k)
            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token
