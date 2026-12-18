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

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import get_dist_info, print0, COMPUTE_DTYPE, compute_dtype_from_name, compute_dtype_name
from nanochat.flash_attention import (
    flash_attn, resolve_attention_backend, resolve_isolated_attention_backend,
    check_cached_attention_backend, packed_document_attention_masks,
)
from nanochat.optim import MuonAdamW
from nanochat.context_policy import resolve_context_policy
from nanochat.model_config import (
    FFN_ACTIVATIONS, GPTConfig, ROPE_BASE, attention_window_lengths, ffn_width,
    validate_model_config,
)


from nanochat.training_routes.recompute import recompute
from nanochat.training_routes.chunked_loss import projected_loss
from nanochat.training_routes.experts import SparseExperts
from nanochat.training_routes.rotary import scale_frequencies
from nanochat.training_routes.mtp import auxiliary_loss


def norm(x):
    return F.rms_norm(x, (x.size(-1),)) # note that this will run in bf16, seems ok


def _window_key_count(left, context_len):
    """A left window counts earlier keys; the current position is also visible."""
    return context_len if left < 0 else min(context_len, left + 1)


def _supervised_cross_entropy(logits, targets, reduction):
    targets = targets.reshape(-1)
    logits = logits.reshape(-1, logits.size(-1))
    if reduction == 'mean':
        # Ignore-only windows have a connected zero loss in every projection path.
        total = F.cross_entropy(logits, targets, ignore_index=-1, reduction='sum')
        return total / (targets != -1).sum().clamp_min(1)
    return F.cross_entropy(logits, targets, ignore_index=-1, reduction=reduction)


class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward.
    Replaces autocast: master weights stay fp32 for optimizer precision,
    but matmuls run in the activation dtype (typically bf16 from embeddings)."""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


def apply_rotary_emb(x, cos, sin):
    # note: this rotates by -theta, the transpose of the textbook convention. Functionally
    # equivalent (only the relative q/k rotation matters), kept for checkpoint compatibility.
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:] # split up last dim into two halves
    y1 = x1 * cos + x2 * sin # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)

class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None):
        B, T, C = x.size()

        # Project the input to get queries, keys, and values
        # Shape: (B, T, H, D), the FlashAttention layout.
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Apply Rotary Embeddings to queries and keys to get relative positional encoding
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k) # QK norm
        q = q * 1.2  # sharper attention (split scale between Q and K), TODO think through better
        k = k * 1.2

        # window_size is (left, right) tuple: (N, 0) for causal, (-1, 0) for full context
        if kv_cache is None:
            # Training: causal attention with optional sliding window
            y = flash_attn.flash_attn_func(
                q, k, v, causal=True, window_size=window_size, backend=attention_backend,
                _document_mask=document_mask,
            )
        else:
            # Inference: use flash_attn_with_kvcache which handles cache management
            k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache,
                k=k, v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=True,
                window_size=window_size,
                backend=attention_backend,
                _validated_pos=_validated_pos,
            )
            # Advance position after last layer processes
            if self.layer_idx == kv_cache.n_layers - 1:
                kv_cache.advance(T, _validated_pos=_validated_pos)

        # Re-assemble the heads and project back to residual stream
        y = y.contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_dim = ffn_width(config)
        if hidden_dim < 1:
            raise ValueError("ffn_hidden_dim must be positive")
        if config.ffn_activation not in FFN_ACTIVATIONS:
            raise ValueError(f"Unsupported FFN activation: {config.ffn_activation!r}")
        self.c_fc = Linear(config.n_embd, hidden_dim, bias=False)
        self.c_gate = Linear(config.n_embd, hidden_dim, bias=False) if config.ffn_activation == "swiglu" else None
        self.c_proj = Linear(hidden_dim, config.n_embd, bias=False)

    def forward(self, x):
        value = self.c_fc(x)
        if self.c_gate is None:
            return self.c_proj(F.relu(value).square())
        return self.c_proj(F.silu(self.c_gate(x)) * value)


class Block(nn.Module):
    recompute_mlp = False

    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = SparseExperts(config, MLP) if config.experts else MLP(config)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, report_router=False, *, _validated_pos=None):
        x = x + self.attn(norm(x), cos_sin, window_size, kv_cache,
                          attention_backend, document_mask, _validated_pos=_validated_pos)
        extra = (True,) if report_router else ()
        if self.recompute_mlp and self.training and torch.is_grad_enabled() and kv_cache is None:
            result = recompute(self.mlp, norm(x), *extra)
        else:
            result = self.mlp(norm(x), *extra)
        if report_router:
            output, balance, z_loss = result
            return x + output, balance, z_loss
        return x + result


class GPT(nn.Module):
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
        self._attention_backend = None
        self.attention_preflight = None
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
            "h": nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layer)]),
        })
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)
        # Per-layer learnable scalars (inspired by modded-nanogpt)
        # resid_lambdas: scales the residual stream at each layer (init 1.0 = neutral)
        # x0_lambdas: blends initial embedding back in at each layer (init 0.0 = disabled)
        # Separate parameters so they can have different optimizer treatment
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))   # fake init, real init in init_weights()
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))     # fake init, real init in init_weights()
        # Smear: mix previous token's embedding into current token (cheap bigram-like info)
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        # Backout: subtract cached mid-layer residual before final norm to remove low-level features
        if config.backout_mode == "legacy":
            self.backout_layer = config.n_layer // 2
        else:
            self.backout_layer = (config.n_layer - 1) // 2 if config.n_layer > 1 else None
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1), requires_grad=self.backout_layer is not None)
        head_dim = config.n_embd // config.n_head
        # To support meta device initialization, we init the rotary embeddings here, but it's just "fake" meta tensors only.
        # As for rotary_seq_len, these rotary embeddings are pretty small/cheap in memory,
        # so let's just over-compute them by 10X, but assert fail if we ever reach that amount.
        # In the future we can dynamically grow the cache, for now it's fine.
        self.rotary_seq_len = config.sequence_len * 10 # 10X over-compute should be enough, TODO make nicer?
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False) # persistent=False means it's not saved to the checkpoint
        self.register_buffer("sin", sin, persistent=False)

    @property
    def attention_backend(self):
        return self._attention_backend.name if self._attention_backend is not None else None

    def configure_attention_backend(self, device, requested=None):
        """Bind the runtime backend after model initialization and before compilation."""
        head_dim = self.config.n_embd // self.config.n_head
        self._attention_backend, self.attention_preflight = resolve_isolated_attention_backend(
            device, self.cos.dtype, head_dim, self.config.n_head, self.config.n_kv_head,
            self.window_sizes, requested, sequence_len=self.config.sequence_len,
        )
        return self._attention_backend.name

    @torch.no_grad()
    def prepare_inference_weights(self):
        """Keep supported Linear weights in compute dtype for an eval-only model.

        The embedding policy, FP32 residual scalars, rotary buffers, and FP32
        returned logits retain their existing precision. Call after loading a
        checkpoint and ``eval()``, before compilation and any optimizer setup.
        """
        if self.training:
            raise RuntimeError("prepare_inference_weights requires eval mode")
        if self.compute_dtype == torch.float32:
            raise ValueError("Inference weight conversion requires bfloat16 or float16 compute")
        if self.cos.dtype != self.compute_dtype:
            raise RuntimeError("Model rotary dtype does not match its compute policy")

        def parameter_bytes():
            return sum(p.numel() * p.element_size() for p in self.parameters())

        before = parameter_bytes()
        converted = []
        for name, module in self.named_modules():
            if isinstance(module, Linear) and module.weight.dtype != self.compute_dtype:
                old = module.weight
                module.weight = nn.Parameter(old.detach().to(self.compute_dtype), requires_grad=old.requires_grad)
                converted.append(name)
        return {
            "compute_dtype": self.config.compute_dtype,
            "kv_dtype": str(self.compute_dtype),
            "logits_dtype": str(torch.float32),
            "converted_layers": converted,
            "parameter_bytes_before": before,
            "parameter_bytes_after": parameter_bytes(),
        }

    @torch.no_grad()
    def init_weights(self):
        """
        Initialize the full model in this one function for maximum clarity.

        wte (embedding):     normal, std=1.0
        lm_head:             normal, std=0.001
        for each block:
            attn.c_q:        uniform, std=1/sqrt(n_embd)
            attn.c_k:        uniform, std=1/sqrt(n_embd)
            attn.c_v:        uniform, std=1/sqrt(n_embd)
            attn.c_proj:     zeros
            mlp.c_fc:        uniform, std=1/sqrt(n_embd)
            mlp.c_proj:      zeros
        """

        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Transformer blocks: uniform init with bound = sqrt(3) * std (same standard deviation as normal)
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5 # sqrt(3) multiplier makes sure Uniform achieves the same std as Normal
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s) # weights use Uniform to avoid outliers
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight) # projections are zero
            if isinstance(block.mlp, SparseExperts):
                torch.nn.init.uniform_(block.mlp.router.weight, -s, s)
            for mlp in block.mlp.modules():
                if isinstance(mlp, MLP):
                    torch.nn.init.uniform_(mlp.c_fc.weight, -s * 0.4, s * 0.4)
                    if mlp.c_gate is not None:
                        torch.nn.init.uniform_(mlp.c_gate.weight, -s * 0.4, s * 0.4)
                    torch.nn.init.zeros_(mlp.c_proj.weight)

        # Per-layer scalars
        # Per-layer resid init: stronger residual at early layers, weaker at deep layers
        n_layer = self.config.n_layer
        for i in range(n_layer):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
        # Decaying x0 init: earlier layers get more input embedding blending
        for i in range(n_layer):
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))

        # Smear/backout scalars and smear gate must be explicitly initialized 
        torch.nn.init.zeros_(self.smear_lambda)
        torch.nn.init.constant_(self.backout_lambda, 0.2)
        torch.nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)

        self.init_rotary_embeddings()

        # Cast embeddings to the resolved model compute dtype: optimizer can tolerate reduced-precision
        # embeddings and it saves memory. Exception: fp16 requires fp32 embeddings
        # because GradScaler cannot unscale fp16 gradients.
        if self.compute_dtype != torch.float16 and self.config.embedding_precision != "C":
            self.transformer.wte.to(dtype=self.compute_dtype)

    def init_rotary_embeddings(self):
        """Rebuild the non-persistent RoPE buffers on the embedding device."""
        head_dim = self.config.n_embd // self.config.n_head
        self.cos, self.sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=ROPE_BASE, device=None):
        # TODO: bump base theta more? e.g. 100K is more common more recently
        # autodetect the device from model embeddings
        if device is None:
            device = self.transformer.wte.weight.device
        # stride the channels
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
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

    def estimate_flops(self):
        """
        Return the estimated FLOPs per token for the model (forward + backward).
        Each matmul weight parameter contributes 2 FLOPs (multiply *, accumulate +) in forward, and 2X that in backward => 2+4=6.
        Cleanest explanation of this: https://medium.com/@dzmitrybahdanau/the-flops-calculus-of-language-model-training-3b19c1f025e4
        On top of that, 12 * h * q * effective_seq_len accounts for key @ query matmul flops inside attention.
        With sliding windows, effective_seq_len varies per layer (capped by window size).
        Ref: https://arxiv.org/abs/2204.02311 (PaLM paper).
        This is ~1% off from the exact formulas of Chinchilla paper, the difference is:
        - Chinchilla counts the embedding layer as flops (? weird, it's just a lookup => we ignore)
        - Chinchilla counts exp/sum/divide in attention softmax as flops (a little sus and very tiny => we ignore)
        """
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        # Sum attention FLOPs per layer, accounting for sliding window
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]  # (left, right) tuple, we use left
            effective_seq = _window_key_count(window, t)
            attn_flops += 12 * h * q * effective_seq
        num_flops_per_token = 6 * self.num_matmul_params() + attn_flops
        return num_flops_per_token

    def num_matmul_params(self):
        """
        The number of parameters that participate in matmuls with the token stream,
        i.e. contribute 2 FLOPs/param to the forward pass. Counted structurally: every
        matmul in this model goes through the Linear class, while non-matmul params
        (embeddings = lookups, per-layer scalars) are nn.Embedding or raw Parameters.
        """
        # FP8 conversion replaces our Linear with another nn.Linear subclass;
        # the model FLOPs must not change with the chosen matmul precision.
        matmul_params = sum(m.weight.numel() for m in self.modules() if isinstance(m, nn.Linear))
        if self.config.experts:
            inactive = self.config.experts - self.config.expert_top_k
            matmul_params -= inactive * sum(
                p.numel() for block in self.transformer.h for p in block.mlp.experts[0].parameters())
        return matmul_params

    def estimate_decode_flops(self, context_len):
        """
        Forward FLOPs to decode one token at a given context length during inference:
        2 FLOPs per matmul param, plus attention over visible keys per layer.
        """
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = sum(4 * h * q * _window_key_count(window, context_len)
                         for window, _ in self.window_sizes)
        decode_flops = 2 * self.num_matmul_params() + attn_flops
        return decode_flops

    def estimate_prefill_flops(self, num_tokens, logits_mode='all'):
        """Forward FLOPs to prefill a prompt, including the requested LM Head positions."""
        if logits_mode not in ('all', 'last'):
            raise ValueError(f"Unknown prefill logits_mode: {logits_mode!r}")
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = 0
        for window, _ in self.window_sizes:
            w = _window_key_count(window, num_tokens)
            attended_tokens = w * (w + 1) // 2 + (num_tokens - w) * w # ramp up to w, then flat
            attn_flops += 4 * h * q * attended_tokens
        prefill_flops = 2 * self.num_matmul_params() * num_tokens + attn_flops
        if logits_mode == 'last':
            prefill_flops -= 2 * self.lm_head.weight.numel() * max(num_tokens - 1, 0)
        return prefill_flops

    def kv_bytes_per_token(self):
        """Bytes to *store* one token of KV cache during inference, per row (all layers)."""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = self.compute_dtype.itemsize # the KV cache is kept in the compute dtype
        return self.config.n_layer * 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes

    def kv_read_bytes(self, context_len):
        """Bytes of KV cache *read* by one decode step at a given context length, per row.
        A left window reads up to `window + 1` keys, including the current one."""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = self.compute_dtype.itemsize
        total = 0
        for window, _ in self.window_sizes:
            total += (2 * self.config.n_kv_head * head_dim * kv_dtype_bytes
                      * _window_key_count(window, context_len))
        return total

    def num_scaling_params(self):
        """
        Return detailed parameter counts for scaling law analysis.
        Different papers use different conventions:
        - Kaplan et al. excluded embedding parameters
        - Chinchilla included all parameters
        Ref: https://arxiv.org/abs/2203.15556 (Chinchilla paper)
        Ref: https://arxiv.org/abs/2001.08361 (Kaplan et al. original scaling laws paper)

        Returns a dict with counts for each parameter group, so downstream analysis
        can experiment with which combination gives the cleanest scaling laws.
        """
        # Count each group separately (mirrors the grouping in setup_optimizers)
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel() + self.smear_gate.weight.numel() + self.smear_lambda.numel() + self.backout_lambda.numel()
        total = wte + lm_head + transformer_matrices + scalars
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            'wte': wte,
            'lm_head': lm_head,
            'transformer_matrices': transformer_matrices,
            'scalars': scalars,
            'total': total,
        }

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                        weight_decay=0.0, scalar_lr=0.5, *, adamw_weight_decay=None):
        model_dim = self.config.n_embd

        # Separate out all parameters into groups
        matrix_params = list(self.transformer.h.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        smear_params = [self.smear_gate.weight, self.smear_lambda]
        if self.backout_lambda.requires_grad:
            smear_params.append(self.backout_lambda)
        assert sum(p.requires_grad for p in self.parameters()) == len(matrix_params) + len(embedding_params) + len(lm_head_params) + len(resid_params) + len(x0_params) + len(smear_params)

        # Scale the LR for the AdamW parameters by ∝1/√dmodel (tuned for 768 dim model)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the LR for the AdamW parameters ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")

        # Build param_groups with all required fields explicit
        param_groups = [
            # AdamW groups (embeddings, lm_head, scalars)
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001,
                 state_dtype='float32' if self.config.embedding_precision == 'B' else 'param'),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
            dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),  # higher beta1 for x0
            # Preserve the reference peak (scalar_lr=0.5 -> 0.2), while
            # respecting the caller's batch scaling and scalar LR override.
            dict(kind='adamw', params=smear_params, lr=scalar_lr * 0.4, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        if adamw_weight_decay is not None:
            for group in param_groups:
                group["weight_decay"] = adamw_weight_decay
        # Muon groups (matrix params, grouped by shape for stacking)
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=weight_decay,
                use_bf16=self.compute_dtype == torch.bfloat16,
            ))

        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def _project_logits(self, states):
        """Project selected hidden states and apply the shared logit softcap."""
        softcap = 15
        logits = self.lm_head(states)[..., :self.config.vocab_size].float()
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

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean',
                document_ids=None, reset_document_positions=False, *, logits_mode='all',
                sparse_lm_head_capacity=None, sparse_lm_head_targets_verified=False,
                mtp_depth=0, mtp_weight=0.1, mtp_bos=None,
                router_balance=0.0, router_z_loss=0.0):
        B, T = idx.size()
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
            head_dim = self.config.n_embd // self.config.n_head
            attention_backend = resolve_attention_backend(idx.device, self.cos.dtype, head_dim)
        # if kv cache exists, we need to offset the rotary embeddings to the current position in the cache
        T0 = 0
        if kv_cache is not None:
            T0 = kv_cache.validate_layout()
            head_dim = self.config.n_embd // self.config.n_head
            if (kv_cache.n_layers != self.config.n_layer or kv_cache.batch_size != B
                    or kv_cache.n_heads != self.config.n_kv_head or kv_cache.head_dim != head_dim
                    or kv_cache.k_cache.device != idx.device or kv_cache.k_cache.dtype != self.compute_dtype):
                raise ValueError("KV cache is incompatible with this model and input")
            prev = kv_cache.prev_embedding
            if T0 == 0:
                if prev is not None:
                    raise ValueError("Empty KV cache must not have prev_embedding")
            elif (prev is None or prev.shape != (B, 1, self.config.n_embd)
                    or prev.device != idx.device or prev.dtype != self.compute_dtype):
                raise ValueError("Non-empty KV cache has invalid prev_embedding")
            if T0 + T > kv_cache.max_seq_len:
                raise ValueError(f"KV cache capacity exceeded: pos={T0}, new={T}, capacity={kv_cache.max_seq_len}")
            for window_size in self.window_sizes:
                check_cached_attention_backend(attention_backend, T, T0 + T, window_size)
        if T0 + T > self.cos.size(1):
            raise ValueError(f"RoPE capacity exceeded: pos={T0}, new={T}, capacity={self.cos.size(1)}")
        cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T] # truncate cache to current sequence length
        document_masks = {}
        if document_ids is not None:
            positions = torch.arange(T, device=idx.device)
            starts = torch.cat((torch.ones_like(document_ids[:, :1], dtype=torch.bool),
                                document_ids[:, 1:] != document_ids[:, :-1]), dim=1)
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
        x = self.transformer.wte(idx) # embed current token
        x = x.to(self.compute_dtype) # ensure activations are in compute dtype (no-op usually, but active for fp16 code path)
        x = norm(x)

        # Smear: mix previous token's embedding into current position (cheap bigram info)
        if kv_cache is None:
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
            kv_cache.prev_embedding = x[:, -1:, :]
            x = x_smear

        # Forward the trunk of the Transformer
        x0 = x  # save initial normalized embedding for x0 residual
        x_backout = None
        report_router = bool(router_balance or router_z_loss)
        if report_router and (not self.config.experts or targets is None or loss_reduction != "sum"
                              or sparse_lm_head_capacity is not None):
            raise ValueError("Router losses require MoE and dense summed targets")
        penalties = 0
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            window_size = self.window_sizes[i]
            if (self.training and torch.is_grad_enabled() and kv_cache is None
                    and (self.recompute_mode == "block" or (self.recompute_mode == "alternate" and i % 2 == 0))):
                x = recompute(block, x, cos_sin, window_size, None, attention_backend,
                              document_masks.get(window_size), report_router)
            else:
                x = block(x, cos_sin, window_size, kv_cache, attention_backend,
                          document_masks.get(window_size), report_router,
                          _validated_pos=T0 if kv_cache is not None else None)
            if report_router:
                x, balance, z_loss = x
                penalties = penalties + router_balance * balance + router_z_loss * z_loss
            if i == self.backout_layer:
                x_backout = x
        # Intermediate prefill chunks need their KV and smear state, not logits.
        if logits_mode == 'none':
            return None
        # Subtract mid-layer residual to remove low-level features before logit projection
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = norm(x)

        if logits_mode == 'hidden':
            return x
        if logits_mode == 'last':
            x = x[:, -1:, :]

        if mtp_depth or report_router:
            if (targets is None or loss_reduction != "sum" or (mtp_depth and mtp_bos is None) or
                    not 0 <= mtp_depth < T or sparse_lm_head_capacity is not None):
                raise ValueError("MTP requires dense summed targets, BOS and depth below sequence length")
            size = self.loss_chunk_size or targets.numel()
            primary = projected_loss(self._project_logits, x, targets, size, "sum")
            if report_router:
                primary = primary + penalties * targets.ne(-1).sum() / self.config.n_layer
            if mtp_depth:
                primary = primary + mtp_weight * auxiliary_loss(self, x, targets, mtp_depth, mtp_bos)
            return primary

        if sparse_lm_head_capacity is not None:
            sparse_loss = self._sparse_supervised_loss(
                x, targets, loss_reduction, sparse_lm_head_capacity, sparse_lm_head_targets_verified,
            )
            if sparse_loss is not None:
                return sparse_loss

        if targets is not None and self.loss_chunk_size:
            return projected_loss(self._project_logits, x, targets, self.loss_chunk_size, loss_reduction)

        # Forward the lm_head (compute logits)
        logits = self._project_logits(x)

        if targets is not None:
            # training: given the targets, compute and return the loss
            # TODO experiment with chunked cross-entropy?
            return _supervised_cross_entropy(logits, targets, loss_reduction)
        else:
            # inference: just return the logits directly
            return logits

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        """
        Naive autoregressive streaming inference.
        To make it super simple, let's assume:
        - batch size is 1
        - ids and the yielded tokens are simple Python lists and ints
        """
        assert isinstance(tokens, list)
        if not tokens:
            raise ValueError("Prompt must contain at least one token")
        if max_tokens < 0:
            raise ValueError("max_tokens must be nonnegative")
        # Keep the reference generator's candidate set and numerical policy in
        # sync with Engine without importing Engine during module initialization.
        from nanochat.engine import sample_next_token, validate_sampling_config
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
        for _ in range(max_tokens):
            logits = self.forward(ids) # (B, T, vocab_size)
            logits = logits[:, -1, :] # (B, vocab_size)
            next_ids = sample_next_token(logits, rng, temperature, top_k)
            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token
