"""
GPT model (rewrite, a lot simpler)
Notable features:
- rotary embeddings (and no positional embeddings)
- QK norm
- untied weights for token embedding and lm_head
- relu^2 activation in MLP
- norm after token embedding
- no learnable params in rmsnorm
- no bias in linear layers
- Group-Query Attention (GQA) support for more efficient inference
- FlashAttention and SDPA backends
"""

import os
from importlib.util import find_spec

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import print0, COMPUTE_DTYPE, compute_dtype_from_name, compute_dtype_name
from nanochat.flash_attention import (
    flash_attn as flash_attn, resolve_attention_backend, preflight_attention_backend,
    check_cached_attention_backend, packed_document_attention_masks,
)
from nanochat.attention_common import CausalSelfAttention, Linear, apply_rotary_emb as apply_rotary_emb
from nanochat.mla import MultiHeadLatentAttention
from nanochat.dsa import DeepSeekSparseAttention
from nanochat.gdn import GatedDeltaNet
from nanochat.qsa import QwenSparseAttention
from nanochat.model_stats import ModelStats
from nanochat.residual import StreamGate
from nanochat.ngram_embedding import BigramEmbedding, LayerNgramEmbedding
from nanochat.attention import RECURRENT, SHARED, attention_class
from nanochat.attention.fa2_train import packed_offsets
from nanochat.optim import MuonAdamW
from nanochat.context_policy import resolve_context_policy
from nanochat.control import inject_control, validate_request_level
from nanochat.ffn import get_ffn_activation
from nanochat.model_config import (
    FFN_ACTIVATIONS as FFN_ACTIVATIONS, GPTConfig as GPTConfig, ROPE_BASE, attention_window_lengths, ffn_width,
    validate_model_config,
)


from nanochat.training_routes.recompute import recompute
from nanochat.training_routes.chunked_loss import projected_loss
from nanochat.training_routes.experts import SparseExperts, build_ffn
from nanochat.training_routes.rotary import rotary_limits, scale_frequencies
from nanochat.training_routes.mtp import PredictionLayer, auxiliary_loss
from nanochat.mx_quant import MXLinear
from nanochat.vision import VisionEncoder


def norm(x):
    return F.rms_norm(x, (x.size(-1),)) # note that this will run in bf16, seems ok


def _supervised_cross_entropy(logits, targets, reduction):
    targets = targets.reshape(-1)
    logits = logits.reshape(-1, logits.size(-1))
    # Raw Qwen4 logits retain the activation dtype for generation. Even
    # finite per-token losses can overflow an FP16 sum before division.
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    if reduction == 'mean':
        # Ignore-only windows have a connected zero loss in every projection path.
        total = F.cross_entropy(logits, targets, ignore_index=-1, reduction='sum')
        return total / (targets != -1).sum().clamp_min(1)
    return F.cross_entropy(logits, targets, ignore_index=-1, reduction=reduction)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_dim = ffn_width(config)
        if hidden_dim < 1:
            raise ValueError("ffn_hidden_dim must be positive")
        activation = get_ffn_activation(config.ffn_activation)
        linear = MXLinear if config.mx_qat else Linear
        self.c_fc = linear(config.n_embd, hidden_dim, bias=False)
        self.activation = config.ffn_activation
        self.activate = activation.apply
        self.c_gate = linear(config.n_embd, hidden_dim, bias=False) if activation.gated else None
        self.c_proj = linear(hidden_dim, config.n_embd, bias=False)

    def forward(self, x):
        value = self.c_fc(x)
        if self.c_gate is None:
            return self.c_proj(self.activate(value))
        return self.c_proj(self.gated_product(self.c_gate(x), value))

    def gated_product(self, gate, value):
        return self.activate(gate, value)


class Block(nn.Module):
    recompute_mlp = False

    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = attention_class(config, layer_idx)(config, layer_idx)
        self.ple = (LayerNgramEmbedding(config.ngram_buckets, config.n_embd, config.vocab_size, config.ngram_eos_id,
                                        num_streams=4 if config.qwen_gated_streams else 1)
                    if config.text_profile == "qwen4" and layer_idx == 1 and config.ngram_buckets else None)
        self.attn_stream = StreamGate(config.n_embd) if config.qwen_gated_streams else None
        self.mlp_stream = StreamGate(config.n_embd) if self.attn_stream is not None else None
        self.mlp = build_ffn(config, MLP, layer_idx)
        self.mixer = None
        if config.residual_mode != "standard":
            from nanochat.experiments.residual import DepthMixer
            self.mixer = DepthMixer(config, layer_idx)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, report_router=False, *, _validated_pos=None, shared=None):
        kwargs = {} if shared is None else {"shared": shared}
        normalize = getattr(self, "compiled_norm", norm) if self.training and kv_cache is None else norm
        if self.attn_stream is not None:
            read, gain = self.attn_stream(x)
        else:
            read = x
        attention = self.attn(read if self.attn_stream is not None else normalize(read), cos_sin, window_size, kv_cache,
                          attention_backend, document_mask, _validated_pos=_validated_pos, **kwargs)
        if self.attn_stream is not None:
            x = x + gain * attention.unsqueeze(-2)
            read, gain = self.mlp_stream(x)
        else:
            x = x + attention
            read = x
        if self.mlp_stream is None:
            read = normalize(read)
        routed = report_router and isinstance(self.mlp, SparseExperts)
        extra = (True,) if routed else ()
        if self.recompute_mlp and self.training and torch.is_grad_enabled() and kv_cache is None:
            result = recompute(self.mlp, read, *extra)
        else:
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


class GPT(ModelStats, nn.Module):
    block_type = Block
    recompute_mode = "off"
    loss_chunk_size = 0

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
        self.residual_path = None
        if config.residual_mode != "standard" or config.residual_span:
            from nanochat.experiments.residual import ResidualPath
            self.residual_path = ResidualPath
        self.fused_softcap_ce = (config.text_profile != "qwen4"
                                 and os.getenv("NANOCHAT_FUSED_CE", "1") != "0"
                                 and find_spec("triton") is not None)
        self._attention_backend = None
        # Compute per-layer window sizes for sliding window attention
        # window_size is (left, right) tuple: (-1, 0) for full context, (N, 0) for sliding window
        self.window_sizes = self._compute_window_sizes(config)
        # Pad vocab for efficiency (DDP, tensor cores). This is just an optimization - outputs are cropped in forward().
        # https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} for efficiency")
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([self.block_type(config, layer_idx) for layer_idx in range(config.n_layer)]),
        })
        self.control_embedding = None
        if config.conditional_embedding:
            self.enable_conditional_embedding()
        self.stream_readout = StreamGate(config.n_embd, read_only=True) if config.qwen_gated_streams else None
        self.mtp_layer = PredictionLayer(config, MLP) if config.mtp_attention else None
        self.vision = VisionEncoder(config) if config.vision_image_size else None
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)
        if config.text_profile == "plain":
            self.ngram = self.backout_layer = None
        else:
            self._build_native_mixing(config)
        # Rotary buffers are non-persistent and may be constructed on meta.
        self.rotary_seq_len, _ = rotary_limits(config)
        head_dim = config.attention_head_dim
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def enable_conditional_embedding(self):
        """Attach once before optimizer construction, including a fresh SFT from BASE."""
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
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))   # fake init, real init in init_weights()
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))     # fake init, real init in init_weights()
        # Smear: mix previous token's embedding into current token (cheap bigram-like info)
        self.ngram = BigramEmbedding(config.ngram_buckets, config.n_embd) if config.ngram_buckets and config.text_profile != "qwen4" else None
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        # Backout: subtract cached mid-layer residual before final norm to remove low-level features
        if config.backout_mode == "legacy":
            self.backout_layer = config.n_layer // 2
        else:
            self.backout_layer = (config.n_layer - 1) // 2 if config.n_layer > 1 else None
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1), requires_grad=self.backout_layer is not None)
        if config.text_profile == "qwen4":
            # Qwen4 excludes the native residual and smear parameters from the graph.
            self.resid_lambdas.requires_grad_(False)
            self.x0_lambdas.requires_grad_(False)
            self.smear_gate.requires_grad_(False)
            self.smear_lambda.requires_grad_(False)
            self.backout_lambda.requires_grad_(False)

    @property
    def attention_backend(self):
        return self._attention_backend.name if self._attention_backend is not None else None

    def configure_attention_backend(self, device, requested=None, *, preflight_batch_size=None, report=None):
        """Bind the runtime backend after model initialization and before compilation."""
        head_dim = self.config.attention_head_dim
        if any(getattr(self.config, name, None) for name in ("dsa_top_k", "qsa_budget", "attention_variant")):
            if requested not in (None, "auto", "sdpa"):
                raise ValueError("This attention variant requires --attention-backend auto or sdpa")
            requested = "sdpa"
        backend = resolve_attention_backend(device, self.cos.dtype, head_dim, requested, report=report)
        if report is not None:
            report.update(selected=backend.name, stage="预检")
        if preflight_batch_size is not None and backend.name in ("fa2", "fa3", "fa2-torch"):
            preflight_attention_backend(
                backend, device, self.cos.dtype, head_dim, self.config.n_head, self.config.n_kv_head,
                self.window_sizes, batch_size=preflight_batch_size, sequence_len=self.config.sequence_len,
                report=report,
            )
        self._attention_backend = backend
        return self._attention_backend.name

    @torch.no_grad()
    def init_weights(self):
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

        if self.ngram is not None:
            torch.nn.init.zeros_(self.ngram.weight)
        if self.control_embedding is not None:
            torch.nn.init.zeros_(self.control_embedding)
        # Embedding and unembedding
        if self.config.text_profile == "qwen4":
            torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.02)
            torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        else:
            torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
            torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Transformer blocks: uniform init with bound = sqrt(3) * std (same standard deviation as normal)
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5 # sqrt(3) multiplier makes sure Uniform achieves the same std as Normal
        for block in self.transformer.h:
            if self.config.text_profile == "qwen4":
                # Match the Qwen4 reference initializer: ordinary projections
                # use N(0, initializer_range), including the attention and MoE
                # output projections that nanochat otherwise zero-initializes.
                if isinstance(block.attn, GatedDeltaNet):
                    block.attn.decay_log_scale.uniform_(0.01, 16).log_()
                    block.attn.decay_bias.fill_(1)
                    block.attn.output_scale.fill_(1)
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
                for module in block.mlp.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.normal_(module.weight, mean=0.0, std=0.02)
                continue
            if isinstance(block.attn, GatedDeltaNet):
                if block.attn.grouped_values:
                    block.attn.decay_log_scale.uniform_(0.01, 16).log_()
                    block.attn.decay_bias.fill_(1)
                    block.attn.output_scale.fill_(1)
                torch.nn.init.uniform_(block.attn.taps, -0.5, 0.5)
            if getattr(block.attn, "reference_selection", False):
                torch.nn.init.ones_(block.attn.attention_q_scale)
                torch.nn.init.ones_(block.attn.attention_k_scale)
                torch.nn.init.ones_(block.attn.query_scale)
                torch.nn.init.ones_(block.attn.key_scale)
            for projection in block.attn.children():
                if getattr(projection, "zero_init", False):
                    nn.init.zeros_(projection.weight)
                elif projection is not block.attn.c_proj:
                    bound = (3 / projection.in_features) ** 0.5
                    torch.nn.init.uniform_(projection.weight, -bound, bound)
            torch.nn.init.zeros_(block.attn.c_proj.weight) # projections are zero
            if block.ple is not None:
                block.ple.reset_parameters()
            for stream in (block.attn_stream, block.mlp_stream):
                if stream is not None:
                    stream.reset_parameters()
            if block.mixer is not None:
                block.mixer.reset_parameters()
            if isinstance(block.mlp, SparseExperts):
                block.mlp.init_router(s)
            for mlp in block.mlp.modules():
                if isinstance(mlp, MLP):
                    torch.nn.init.uniform_(mlp.c_fc.weight, -s * 0.4, s * 0.4)
                    if mlp.c_gate is not None:
                        torch.nn.init.uniform_(mlp.c_gate.weight, -s * 0.4, s * 0.4)
                    torch.nn.init.zeros_(mlp.c_proj.weight)

        if self.stream_readout is not None:
            self.stream_readout.reset_parameters()
        if self.mtp_layer is not None:
            for module in self.mtp_layer.modules():
                if isinstance(module, nn.Linear):
                    if self.config.text_profile == "qwen4":
                        nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    else:
                        module.reset_parameters()
        if self.vision is not None:
            self.vision.reset_parameters()

        if self.config.text_profile != "plain":
            self._init_native_mixing()
        self.init_rotary_embeddings()

        # Keep FP16 GradScaler master weights in full precision.
        if self.compute_dtype != torch.float16 and self.config.embedding_precision != "C":
            self.transformer.wte.to(dtype=self.compute_dtype)
            if self.ngram is not None:
                self.ngram.to(dtype=self.compute_dtype)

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
        if self.config.position is not None:
            return rotary_limits(self.config)[1]
        return min(self.cos.size(1), self.sin.size(1))

    def grow_rotary_cache(self, required):
        if type(required) is not int or required < 1 or required > self.rotary_capacity:
            raise ValueError(f"RoPE length {required} exceeds configured limit {self.rotary_capacity}")
        if required <= self.cos.size(1):
            return
        if self.config.position is None or not self.config.position.dynamic_cache:
            raise ValueError("A static RoPE cache cannot grow")
        # A later training forward can save these tensors for backward, even
        # when the first request for a longer prefix came from inference.
        size = min(self.rotary_capacity, max(required, 2 * self.cos.size(1)))
        with torch.inference_mode(False), torch.no_grad():
            cos, sin = self._precompute_rotary_embeddings(size, self.config.attention_head_dim)
        self.cos, self.sin = cos, sin
        self.rotary_seq_len = size

    def _mrope_tables(self, positions, idx, required):
        """Interleave time, height and width by frequency pair, shared by Q/K and the QSA index."""
        if self.config.qsa_rope_type != "mrope":
            raise ValueError("mrope_position_ids requires qsa_rope_type='mrope'")
        if not isinstance(positions, torch.Tensor) or positions.dtype not in (torch.int32, torch.int64):
            raise TypeError("mrope_position_ids must be an integer tensor")
        if positions.shape != (*idx.shape, 3) or positions.device != idx.device or not positions.numel():
            raise ValueError("mrope_position_ids must have shape (batch, length, 3) on the input device")
        low, high = torch.aminmax(positions)
        if low.item() < 0:
            raise ValueError("mrope_position_ids must be nonnegative")
        self.grow_rotary_cache(max(required, high.item() + 1))
        pairs = torch.arange(self.cos.size(-1), device=idx.device)
        offsets = positions.index_select(-1, pairs % 3)
        return tuple(table[0, offsets, 0, pairs].unsqueeze(2) for table in (self.cos, self.sin))

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=ROPE_BASE, device=None):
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
        inv_freq = scale_frequencies(inv_freq, channel_range, head_dim, self.config)
        # stride the time steps
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        # calculate the rotation frequencies at each (time, channel) pair
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.to(self.compute_dtype), sin.to(self.compute_dtype)
        cos, sin = cos[None, :, None, :], sin[None, :, None, :] # add batch and head dims for later broadcasting
        return cos, sin

    def _compute_window_sizes(self, config):
        """
        Compute per-layer window sizes for sliding window attention.

        Returns list of (left, right) tuples for FA3's window_size parameter:
        - left: how many tokens before current position to attend to (-1 = unlimited)
        - right: how many tokens after current position to attend to (0 for causal)

        Pattern string is tiled across layers. Final layer always gets L (full context).
        Characters: L=long (full context), S=short (quarter context)
        """
        pattern = config.window_pattern.upper()
        long_window, short_window = attention_window_lengths(config)
        char_to_window = {
            "L": (long_window, 0),
            "S": (short_window, 0),
        }
        # Tile pattern across layers
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        # Final layer always gets full context
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def get_device(self):
        return self.transformer.wte.weight.device

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                        weight_decay=0.0, scalar_lr=0.5, *, adamw_weight_decay=None,
                        gdn_qkv_split="whole", muon_ns_steps=5, matrix_optimizer="muon"):
        if matrix_optimizer not in ("muon", "adamw"):
            raise ValueError("Expected matrix_optimizer to be muon or adamw")
        if matrix_optimizer == "adamw":
            if gdn_qkv_split != "whole" or muon_ns_steps != 5:
                raise ValueError("GDN QKV splits and custom Muon NS steps require --matrix-optimizer=muon")
            if getattr(self, "expert_parallel", False):
                raise ValueError("Expert parallelism requires --matrix-optimizer=muon")
        model_dim = self.config.n_embd

        # Separate out all parameters into groups
        layer_tables = [p for block in self.transformer.h if block.ple is not None
                        for p in block.ple.lookup.parameters()]
        table_set = set(layer_tables)
        matrix_params = [p for p in self.transformer.h.parameters() if p not in table_set]
        if self.stream_readout is not None:
            matrix_params.extend(self.stream_readout.parameters())
        if self.mtp_layer is not None:
            matrix_params.extend(self.mtp_layer.parameters())
        embedding_params = list(self.transformer.wte.parameters()) + layer_tables
        if self.control_embedding is not None:
            embedding_params.append(self.control_embedding)
        if self.vision is not None:
            matrix_params.extend(self.vision.projection_parameters())
            embedding_params.append(self.vision.positions.weight)
        if self.ngram is not None:
            embedding_params.append(self.ngram.weight)
        lm_head_params = list(self.lm_head.parameters())
        resid_params, x0_params, smear_params = [], [], []
        if self.config.text_profile != "plain":
            resid_params = [self.resid_lambdas]
            x0_params = [self.x0_lambdas]
            smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]

        # Preserve the order within each bucket, including the trailing MTP rows.
        families = (matrix_params, embedding_params, lm_head_params, resid_params, x0_params, smear_params)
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
        # Only GDN's fused QKV has the [projection, head, channel] layout.
        if gdn_qkv_split not in ("whole", "projection", "head"):
            raise ValueError("Invalid GDN QKV split")
        rows = {}
        if gdn_qkv_split != "whole":
            for block in self.transformer.h:
                attn = block.attn
                if type(attn) is GatedDeltaNet:
                    rows[attn.qkv.weight] = attn.dim if gdn_qkv_split == "head" else model_dim
            if not rows:
                raise ValueError("GDN QKV splitting requires GatedDeltaNet layers")
        buckets = {}
        for p in matrix_params:
            buckets.setdefault((p.shape, rows.get(p, 0)), []).append(p)
        for (_, block_rows), group_params in sorted(buckets.items()):
            if matrix_optimizer == "adamw":
                # Preserve bucket order and BASE matrix schedules across optimizer arms.
                param_groups.append(dict(
                    kind="adamw", matrix=True, params=group_params, lr=matrix_lr,
                    betas=(0.9, 0.95), eps=1e-8,
                    weight_decay=weight_decay if adamw_weight_decay is None else adamw_weight_decay,
                ))
                continue
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                block_rows=block_rows,
                momentum=0.95, ns_steps=muon_ns_steps, beta2=0.9, weight_decay=weight_decay,
                use_bf16=self.compute_dtype == torch.bfloat16,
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
        if self.config.text_profile == "qwen4":
            return logits
        softcap = 15
        logits = logits.float()
        return softcap * torch.tanh(logits / softcap)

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
        def sparse_path(x, y):
            flat_y = y.reshape(-1)
            valid_y = flat_y != -1
            position = torch.arange(total_positions, device=y.device)
            rank = torch.where(valid_y, total_positions - position, 0)
            selected = torch.topk(rank, capacity, dim=0).indices
            selected_states = x.reshape(-1, x.size(-1)).index_select(0, selected)
            selected_targets = flat_y.index_select(0, selected)
            logits = self._project_logits(selected_states)
            losses = _supervised_cross_entropy(logits, selected_targets, reduction)
            if reduction == 'none':
                return torch.zeros_like(flat_y, dtype=losses.dtype).scatter(0, selected, losses)
            return losses

        if targets_verified:
            return sparse_path(states, targets)
        valid = flat_targets != -1
        if torch.compiler.is_compiling():
            def dense_path(x, y):
                return _supervised_cross_entropy(self._project_logits(x), y, reduction)
            return torch.cond(valid.sum() > capacity, dense_path, sparse_path, (states, targets))
        if int(valid.sum().item()) > capacity:
            return None
        return sparse_path(states, targets)

    def kv_cache_options(self):
        return dict(kv_layers=self.kv_cache_layers(), latent=self.config.use_mla or self.config.dsa_mla)

    def kv_cache_layers(self):
        """Delta recurrence keeps its own state instead of token KV history."""
        return tuple(i for i, block in enumerate(self.transformer.h)
                     if not isinstance(block.attn, GatedDeltaNet))

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean',
                document_ids=None, reset_document_positions=False, *, logits_mode='all',
                sparse_lm_head_capacity=None, sparse_lm_head_targets_verified=False,
                mtp_depth=0, mtp_weight=0.1, mtp_bos=None,
                router_balance=0.0, router_z_loss=0.0, _packed_offsets=None, images=None,
                mrope_position_ids=None, control_level=None):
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
            # Import locally: engine imports checkpoint_manager, which imports GPT.
            from nanochat.engine import KVCache
            if not isinstance(kv_cache, KVCache):
                raise TypeError("logits_mode='none' requires a KVCache")
        if reset_document_positions and document_ids is None:
            raise ValueError("reset_document_positions requires document_ids.")
        if self.config.router_bias_rate and router_balance:
            raise ValueError("Adaptive routing requires zero auxiliary balance loss")
        report_router = bool(router_balance or router_z_loss)
        if report_router and (not self.config.experts or targets is None or loss_reduction != "sum"
                              or sparse_lm_head_capacity is not None):
            raise ValueError("Router losses require MoE and dense summed targets")
        if mtp_depth and (targets is None or loss_reduction != "sum" or mtp_bos is None
                          or not 0 < mtp_depth < T or sparse_lm_head_capacity is not None):
            raise ValueError("MTP requires dense summed targets, BOS and depth below sequence length")
        if kv_cache is not None and targets is not None:
            raise ValueError("Cached forward is inference-only; targets must be None")
        if document_ids is not None:
            if kv_cache is not None:
                raise ValueError("document_ids are supported for full-sequence training/evaluation only.")
            if document_ids.shape != idx.shape or document_ids.device != idx.device:
                raise ValueError("document_ids must match the shape and device of idx.")
            if document_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("document_ids must have an integer dtype.")

        # Grab the rotary embeddings for the current sequence length (they are of shape (1, seq_len, 1, head_dim/2))
        if T < 1:
            raise ValueError("Input must contain at least one token")
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == self.compute_dtype, f"Rotary embeddings must be in {self.compute_dtype}, got {self.cos.dtype}"
        attention_backend = self._attention_backend
        if attention_backend is None:
            head_dim = self.config.attention_head_dim
            sparse = self.config.dsa_top_k is not None or self.config.qsa_budget is not None
            requested = "sdpa" if sparse or self.config.attention_variant else None
            attention_backend = resolve_attention_backend(idx.device, self.cos.dtype, head_dim, requested)
        # if kv cache exists, we need to offset the rotary embeddings to the current position in the cache
        T0 = 0
        if kv_cache is not None:
            T0 = kv_cache.validate_layout()
            validate_request_level(control_level, self.control_embedding is not None)
            if T0 and getattr(kv_cache, "control_level", None) != control_level:
                raise ValueError("control_level cannot change within a KV cache")
            if self.config.qsa_budget is not None or self.config.attention_variant in RECURRENT or (kv_cache.latent and self.config.dsa_mla):
                kv_cache.pending_hybrid.clear()
                if T0 and any(i not in kv_cache.hybrid for i, block in enumerate(self.transformer.h)
                              if self.config.qsa_budget is not None or isinstance(block.attn, GatedDeltaNet)
                              or (self.config.dsa_mla and not block.attn.reuse)):
                    raise ValueError("Missing hybrid attention cache state")
            head_dim = self.config.attention_head_dim
            if kv_cache.latent and not (self.config.use_mla or self.config.dsa_mla):
                raise ValueError("Latent cache requires MLA")
            if (kv_cache.n_layers != self.config.n_layer or kv_cache.batch_size != B
                    or kv_cache.n_heads != self.config.n_kv_head or kv_cache.head_dim != head_dim
                    or kv_cache.k_cache.device != idx.device or kv_cache.k_cache.dtype != self.compute_dtype):
                raise ValueError("KV cache is incompatible with this model and input")
            prev = kv_cache.prev_embedding
            if self.config.text_profile == "plain":
                if prev is not None:
                    raise ValueError("plain KV cache must not contain prev_embedding")
            elif T0 == 0:
                if prev is not None:
                    raise ValueError("Empty KV cache must not have prev_embedding")
            elif (prev is None or prev.shape != (B, 1, self.config.n_embd)
                    or prev.device != idx.device or prev.dtype != self.compute_dtype):
                raise ValueError("Non-empty KV cache has invalid prev_embedding")
            if T0 + T > kv_cache.max_seq_len:
                raise ValueError(f"KV cache capacity exceeded: pos={T0}, new={T}, capacity={kv_cache.max_seq_len}")
            for window_size in self.window_sizes:
                check_cached_attention_backend(attention_backend, T, T0 + T, window_size)
        if mrope_position_ids is not None:
            if reset_document_positions:
                raise ValueError("Explicit mRoPE positions conflict with reset_document_positions")
            cos_sin = self._mrope_tables(mrope_position_ids, idx, T0 + T)
        elif T0 + T > self.cos.size(1):
            if self.config.position is None:
                raise ValueError(f"RoPE capacity exceeded: pos={T0}, new={T}, capacity={self.cos.size(1)}")
            self.grow_rotary_cache(T0 + T)
        if mrope_position_ids is None:
            cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T]
        document_masks = {}
        if document_ids is not None:
            positions = torch.arange(T, device=idx.device)
            starts = torch.cat((torch.ones_like(document_ids[:, :1], dtype=torch.bool),
                                document_ids[:, 1:] != document_ids[:, :-1]), dim=1)
            if attention_backend.name == "fa2":
                offsets = packed_offsets(starts) if _packed_offsets is None else _packed_offsets
                document_masks = dict.fromkeys(self.window_sizes, offsets)
            else:
                document_masks = packed_document_attention_masks(positions, starts, self.window_sizes)
        if reset_document_positions:
            # Each packed document starts its RoPE positions at zero. Together
            # with the attention and Smear boundaries, this makes a document's
            # representation independent of where Best Fit placed it in a row.
            last_start = torch.cummax(
                torch.where(starts, positions.unsqueeze(0), 0), dim=1,
            ).values
            local_positions = positions.unsqueeze(0) - last_start
            cos_sin = (
                self.cos[0, local_positions, 0, :].unsqueeze(2),
                self.sin[0, local_positions, 0, :].unsqueeze(2),
            )

        # Embed the tokens
        x = self.transformer.wte(idx)
        if self.ngram is not None:
            previous = None if kv_cache is None else kv_cache.prev_token
            if kv_cache is not None and bool(T0) != (previous is not None):
                raise ValueError("Missing or stale bigram cache state")
            x = x + self.ngram(idx, starts if document_ids is not None else None, previous)
        x = x.to(self.compute_dtype) # ensure activations are in compute dtype (no-op usually, but active for fp16 code path)
        if self.control_embedding is not None:
            x = inject_control(x, self.control_embedding, control_level, cached=kv_cache is not None)
        if images is not None:
            if (self.vision is None or T0 or document_ids is not None
                    or images.ndim not in (4, 5) or images.size(0) != B):
                raise ValueError("Visual input requires a vision checkpoint and unpacked prompt at prefill")
            frames = images.size(1) if images.ndim == 5 else 1
            end = 1 + frames * self.vision.patch_count
            if frames < 1 or T <= end or images.device != idx.device:
                raise ValueError("Images and all visual token slots must be present on the prompt device")
            batch = images.flatten(0, 1) if images.ndim == 5 else images
            visual = self.vision(batch.to(self.compute_dtype)).reshape(B, end - 1, -1)
            x = torch.cat((x[:, :1], visual, x[:, end:]), dim=1)
        normalize = getattr(self, "compiled_norm", norm) if self.training and kv_cache is None else norm
        if self.config.text_profile != "qwen4":
            x = normalize(x)

        # Smear: mix previous token's embedding into current position (cheap bigram info)
        if self.config.text_profile == "plain":
            next_embedding = None
        elif self.config.text_profile == "qwen4":
            if kv_cache is not None:
                # Keep the cache layout compatible with existing native paths.
                next_embedding = x[:, -1:, :].clone()
        elif kv_cache is None:
            # A single-token prompt has no previous embedding to mix in.
            if T > 1:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
                if document_ids is not None:
                    gate = gate * (~starts[:, 1:]).unsqueeze(-1)
                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            # KV cache inference: read prev embedding from cache, store current for next step
            x_pre_smear = kv_cache.prev_embedding
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
            first = x[:, :1] if x_pre_smear is None else x[:, :1] + gate[:, :1] * x_pre_smear
            x_smear = torch.cat([first, x[:, 1:] + gate[:, 1:] * x[:, :-1]], dim=1)
            next_embedding = x[:, -1:, :].clone() if T > 1 else x
            x = x_smear

        # Forward the trunk of the Transformer
        if self.stream_readout is not None:
            x = x.unsqueeze(-2).expand(-1, -1, 4, -1)
        x0 = None if self.config.text_profile in ("plain", "qwen4") else x
        x_backout = None
        penalties = 0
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
            if (shared is None and self.training and torch.is_grad_enabled() and kv_cache is None
                    and (self.recompute_mode == "block" or (self.recompute_mode == "alternate" and i % 2 == 0))):
                x = recompute(block, x, cos_sin, window_size, None, attention_backend,
                              document_masks.get(window_size), report_router)
            else:
                x = block(x, cos_sin, window_size, kv_cache, attention_backend,
                          document_masks.get(window_size), report_router,
                          _validated_pos=T0 if kv_cache is not None else None, shared=shared)
            if report_router:
                x, balance, z_loss = x
                penalties = penalties + router_balance * balance + router_z_loss * z_loss
            if path is not None:
                x = path.write(block, i, x)
            if i == self.backout_layer:
                x_backout = x
        if logits_mode != 'none':
            if x_backout is not None and self.config.text_profile != "qwen4":
                x = x - self.backout_lambda.to(x.dtype) * x_backout
            if self.stream_readout is not None:
                x = self.stream_readout(x)
            if self.stream_readout is None:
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
                kv_cache.advance(T, _validated_pos=T0)
                if self.control_embedding is not None:
                    kv_cache.control_level = control_level
                if self.config.qsa_budget is not None or self.config.attention_variant in RECURRENT or (kv_cache.latent and self.config.dsa_mla):
                    kv_cache.hybrid, kv_cache.pending_hybrid = kv_cache.pending_hybrid, {}
                kv_cache.prev_embedding = next_embedding
                if self.ngram is not None:
                    kv_cache.prev_token = idx[:, -1:].clone()
            return output

        if mtp_depth or report_router:
            size = self.loss_chunk_size or targets.numel()
            primary = projected_loss(self._project_logits, x, targets, size, "sum",
                                     loss_fn=self._training_loss)
            if report_router:
                primary = primary + penalties * targets.ne(-1).sum() / (self.config.n_layer - self.config.first_dense_layers)
            if mtp_depth:
                primary = primary + mtp_weight * auxiliary_loss(self, x, targets, mtp_depth, mtp_bos, document_ids)
            return primary

        if sparse_lm_head_capacity is not None:
            if self.training and getattr(self, "require_fused_ce", False):
                raise RuntimeError("--fused-ce=on cannot use sparse LM head loss")
            sparse_loss = self._sparse_supervised_loss(
                x, targets, loss_reduction, sparse_lm_head_capacity, sparse_lm_head_targets_verified,
            )
            if sparse_loss is not None:
                return sparse_loss

        if self.loss_chunk_size:
            return projected_loss(self._project_logits, x, targets, self.loss_chunk_size, loss_reduction,
                                  loss_fn=self._training_loss)
        return self._training_loss(x, targets, loss_reduction)

    def _training_loss(self, x, targets, loss_reduction):
        if (self.fused_softcap_ce and self.training and x.is_cuda
                and torch.version.cuda and targets.dtype == torch.long and targets.device == x.device
                and loss_reduction in ("mean", "sum", "none")
                and 0 < targets.numel() * self.config.vocab_size < 2**31):
            from nanochat.training_routes.softcap_ce import softcap_ce
            return softcap_ce(self.lm_head(x)[..., :self.config.vocab_size], targets, loss_reduction)
        if self.training and getattr(self, "require_fused_ce", False):
            raise RuntimeError("--fused-ce=on cannot fall back to ordinary CE; check CUDA, "
                               "int64 labels, reduction and projection size")
        return _supervised_cross_entropy(self._project_logits(x), targets, loss_reduction)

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
        # Keep the reference generator's candidate set and numerical policy in
        # sync with Engine without importing Engine during module initialization.
        from nanochat.engine import _sample_next_token, validate_sampling_config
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
