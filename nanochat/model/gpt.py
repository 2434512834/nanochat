"""
GPT model (rewrite, a lot simpler)
Notable features:
- rotary embeddings (and no positional embeddings)
- QK norm
- optional tied token embedding / lm_head weights
- configurable MLP activation (GELU baseline; ReLU-squared/SwiGLU ablations)
- parameterized RMSNorm
- no bias in linear layers
- Group-Query Attention (GQA) support for more efficient inference
- optional fused QKV projection for new checkpoints
- opt-in linear RoPE scaling, local/global layers, and global-token attention
- Flash Attention 3 integration
"""

import math
from dataclasses import replace
from functools import partial

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from nanochat.common import COMPUTE_DTYPE, print0
from nanochat.model.gpt_components import (
    Block,
    Linear,
    RMSNorm,
)
from nanochat.model.gpt_config import resolve_padded_vocab_size
from nanochat.model.gpt_loss import LossOptions, compute_language_model_loss
from nanochat.model.gpt_runtime import (
    cache_query_lengths,
    gather_last_valid_rows,
    normalize_row_indices,
    validate_forward_inputs,
)

INITIALIZER_RANGE = 0.02


# Long-context configs describe the maximum accepted position, not the amount
# of RoPE state that must be resident before the first small batch arrives.
# Keep the common 2K/8K path eager and grow beyond it on demand.
INITIAL_ROPE_CACHE_LENGTH = 8192


class GPT(nn.Module):
    def __init__(self, config):
        """
        NOTE a major footgun: this __init__ function runs in meta device context (!!)
        Therefore, any calculations inside here are shapes and dtypes only, no actual data.
        => We actually initialize all data (parameters, buffers, etc.) in init_weights() instead.
        """
        super().__init__()
        # GPTConfig is mutable because context/RoPE settings can be changed at
        # runtime. Never retain a caller-owned instance: two models sharing it
        # would otherwise advertise mutated fingerprints while only one model
        # rebuilt its RoPE cache.
        config = replace(config)
        config.validate()
        self.config = config
        # Training defaults to the process-wide dtype. Pure-inference callers
        # may later materialize the model in another floating dtype; keeping
        # that choice on the model makes activations, RoPE, and KV allocation
        # obey the same contract.
        self.compute_dtype = COMPUTE_DTYPE
        self.activation_checkpointing_mode = config.activation_checkpointing_mode
        self.activation_checkpointing_interval = config.activation_checkpointing_interval
        self.activation_checkpointing_layers = frozenset(config.activation_checkpointing_layers)
        # Pad vocab for efficiency (DDP, tensor cores). This is just an optimization - outputs are cropped in forward().
        # Round vocab up to a hardware-friendly multiple.
        self.padded_vocab_size = resolve_padded_vocab_size(
            config.vocab_size,
            config.pad_vocab_size_to,
        )
        if self.padded_vocab_size != config.vocab_size:
            print0(
                f"Padding vocab_size from {config.vocab_size} to {self.padded_vocab_size} for efficiency"
            )
        self.transformer = nn.ModuleDict(
            {
                "wte": nn.Embedding(self.padded_vocab_size, config.n_embd),
                "h": nn.ModuleList(
                    [Block(config, layer_idx) for layer_idx in range(config.n_layer)]
                ),
            }
        )
        self.final_norm = RMSNorm(
            config.n_embd,
            eps=config.norm_eps,
            elementwise_affine=True,
        )
        self.lm_head = Linear(
            config.n_embd,
            self.padded_vocab_size,
            bias=config.lm_head_bias,
        )
        self.lm_head.bf16_master_grad = True
        # Cache one bound projector instead of creating a fresh bound-method
        # object on every loss call. torch.compile guards Python callable
        # identity; ephemeral bound methods otherwise trigger repeated
        # "got deallocated" recompiles before Dynamo falls back to eager.
        self._loss_projector = self._compute_logits
        self._normalized_loss_projector = self._project_logits
        if config.tie_embedding:
            # Reuse token embedding matrix for output projection (LM head).
            self.lm_head.weight = self.transformer.wte.weight
        # RoPE buffers are non-persistent and shared by every layer/head. A
        # 1M-position fp32 cache with head_dim=128 still costs 512 MiB, so do
        # not reserve the full advertised context before a batch needs it.
        self.rotary_seq_len = min(config.sequence_len, INITIAL_ROPE_CACHE_LENGTH)
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer(
            "cos", cos, persistent=False
        )  # persistent=False means it's not saved to the checkpoint
        self.register_buffer("sin", sin, persistent=False)

    def _apply(self, fn, recurse=True):
        previous_dtype = self.cos.dtype
        super()._apply(fn, recurse=recurse)
        if self.cos.dtype != previous_dtype:
            self.compute_dtype = self.cos.dtype
            head_dim = self.config.n_embd // self.config.n_head
            self.cos, self.sin = self._precompute_rotary_embeddings(
                self.cos.size(1), head_dim, device=self.cos.device
            )
            self.retie_embeddings()
        return self

    def retie_embeddings(self):
        """Restore the embedding/LM-head Parameter alias required by the config.

        ``load_state_dict(assign=True)`` materializes the two state-dict keys as
        separate Parameter objects even when the checkpoint tensors share
        storage. Re-establish the model invariant after any assigning load.
        """
        if self.config.tie_embedding:
            self.lm_head.weight = self.transformer.wte.weight
        return self

    @torch.no_grad()
    def optimize_for_inference(self, *, dtype=None):
        """Materialize floating-point parameters once in the inference dtype.

        Training keeps FP32 master parameters and lets ``Linear`` cast them for
        compute. Repeating those full-matrix casts for every decode token is
        wasteful for a model that will never be optimized, so pure-inference
        loaders call this once after releasing the checkpoint state dict.
        """
        dtype = self.compute_dtype if dtype is None else dtype
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise TypeError("inference dtype must be a floating-point torch.dtype")
        self.requires_grad_(False)
        self.to(dtype=dtype)
        self.compute_dtype = dtype
        # Module._apply currently preserves shared Parameters, but keep the
        # architecture invariant explicit instead of depending on that detail.
        self.retie_embeddings()
        self.eval()
        return self

    @torch.no_grad()
    def init_weights(self, *, embedding_dtype=None):
        """
        Initialize the full model in this one function for maximum clarity.

        wte (embedding):     normal, std=0.02
        lm_head:             normal, std=0.02
        for each block:
            attn.c_qkv or
            attn.c_q/c_k/c_v: normal, std=0.02
            attn.c_proj:     normal, std=0.02 or depth-scaled
            mlp.c_fc:        normal, std=0.02
            mlp.c_proj:      normal, std=0.02 or depth-scaled
        """

        residual_std = INITIALIZER_RANGE
        if self.config.residual_init == "depth_scaled":
            residual_std /= math.sqrt(2 * self.config.n_layer)

        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=INITIALIZER_RANGE)
        if not self.config.tie_embedding:
            torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=INITIALIZER_RANGE)
        if self.lm_head.bias is not None:
            torch.nn.init.zeros_(self.lm_head.bias)
        for module in self.modules():
            if isinstance(module, RMSNorm) and module.weight is not None:
                torch.nn.init.ones_(module.weight)

        for block in self.transformer.h:
            attention = block.attn
            if attention.qkv_fusion:
                # Consume the same RNG draws as three independent projections.
                projections = attention.c_qkv.weight.split((attention.q_dim, attention.kv_dim, attention.kv_dim))
            else:
                projections = (attention.c_q.weight, attention.c_k.weight, attention.c_v.weight)
            for projection in projections:
                torch.nn.init.normal_(projection, mean=0.0, std=INITIALIZER_RANGE)
            torch.nn.init.normal_(
                block.attn.c_proj.weight,
                mean=0.0,
                std=residual_std,
            )
            torch.nn.init.normal_(block.mlp.c_fc.weight, mean=0.0, std=INITIALIZER_RANGE)
            torch.nn.init.normal_(
                block.mlp.c_proj.weight,
                mean=0.0,
                std=residual_std,
            )

        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin

        # Legacy/Muon keeps embeddings in the compute dtype to save memory.
        # FSDP2 may explicitly request fp32 master shards while its mixed-
        # precision policy still all-gathers bf16 parameters for compute.
        if embedding_dtype is None:
            embedding_dtype = (
                torch.float32 if self.compute_dtype == torch.float16 else self.compute_dtype
            )
        if not isinstance(embedding_dtype, torch.dtype) or not embedding_dtype.is_floating_point:
            raise TypeError("embedding_dtype must be a floating-point torch.dtype")
        if self.transformer.wte.weight.dtype != embedding_dtype:
            self.transformer.wte.to(dtype=embedding_dtype)
        # ``to_empty`` and a dtype conversion applied to only the embedding
        # submodule can each replace its Parameter object.  The LM head is a
        # separate module, so do not rely on Module._apply preserving the alias
        # across the two module paths.  Re-establish the architecture invariant
        # before any optimizer is allowed to observe the parameters.
        self.retie_embeddings()

    def _precompute_rotary_embeddings(
        self,
        seq_len,
        head_dim,
        base=None,
        device=None,
    ):
        """Build the standard RoPE phase cache for the configured context."""
        # Keep the configured RoPE frequency base explicit.
        base = self.config.rope_theta if base is None else base
        if base <= 0:
            raise ValueError(f"rope_theta must be positive, got {base}")
        # autodetect the device from model embeddings
        if device is None:
            device = self.transformer.wte.weight.device
        # stride the channels
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        pos_freqs = base ** (channel_range / head_dim)
        inv_freq = 1.0 / pos_freqs
        # stride the time steps
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        if self.config.rope_scaling == "linear":
            t = t / self.config.rope_scale
        # calculate the rotation frequencies at each (time, channel) pair
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.to(self.compute_dtype), sin.to(self.compute_dtype)
        cos, sin = (
            cos[None, :, None, :],
            sin[None, :, None, :],
        )  # add batch and head dims for later broadcasting
        return cos, sin

    def _ensure_rotary_capacity(self, seq_len, device):
        if (
            seq_len <= self.cos.size(1)
            and self.cos.device == device
            and self.cos.dtype == self.compute_dtype
        ):
            return
        head_dim = self.config.n_embd // self.config.n_head
        current_len = 0 if self.cos.device.type == "meta" else self.cos.size(1)
        if seq_len <= current_len:
            # A device/dtype refresh must not accidentally double an already
            # large cache. Rebuild only the capacity that already exists.
            new_len = current_len
        else:
            # Amortise ordinary growth, but never allocate beyond the model's
            # advertised context solely because of geometric doubling. During
            # set_context_length(), seq_len can intentionally exceed the old
            # contract, so it is also a valid upper bound here.
            growth_limit = max(seq_len, self.config.sequence_len)
            new_len = min(max(seq_len, max(1, current_len) * 2), growth_limit)
        cos, sin = self._precompute_rotary_embeddings(new_len, head_dim, device=device)
        self.rotary_seq_len = new_len
        self.cos, self.sin = cos, sin

    def set_context_length(self, sequence_len):
        """Update the configured context length and dependent runtime caches.

        Existing KV caches are external to the model and must be recreated by
        callers after changing context length. Model parameter names and shapes
        are unaffected by this operation.
        """
        if isinstance(sequence_len, bool) or not isinstance(sequence_len, int):
            raise TypeError("sequence_len must be a positive integer")
        if sequence_len <= 0:
            raise ValueError("sequence_len must be a positive integer")

        if sequence_len < self.cos.size(1):
            # Slicing would retain the original backing storage, so rebuild an
            # exact-size cache to actually release memory after context shrink.
            head_dim = self.config.n_embd // self.config.n_head
            cos, sin = self._precompute_rotary_embeddings(
                sequence_len,
                head_dim,
                device=self.cos.device,
            )
            self.rotary_seq_len = sequence_len
            self.cos, self.sin = cos, sin
        else:
            self.prepare_context(sequence_len, allow_config_growth=True)
        self.config.sequence_len = sequence_len

    def prepare_context(self, sequence_len, *, allow_config_growth=False):
        """Materialize RoPE state outside a compiled forward pass.

        Long-context models keep only a bounded initial RoPE cache. Training
        phase switches and inference schedulers should call this before their
        next forward so cache construction is not captured by ``torch.compile``
        and chunked prefill does not repeatedly rebuild progressively larger
        tables. This does not change the model's advertised context contract.
        """
        if isinstance(sequence_len, bool) or not isinstance(sequence_len, int):
            raise TypeError("sequence_len must be a positive integer")
        if sequence_len <= 0:
            raise ValueError("sequence_len must be a positive integer")
        if not allow_config_growth and sequence_len > self.config.sequence_len:
            raise ValueError(
                f"requested RoPE capacity {sequence_len} exceeds configured context "
                f"{self.config.sequence_len}; call set_context_length() first"
            )
        self._ensure_rotary_capacity(sequence_len, self.cos.device)

    def get_device(self):
        return self.transformer.wte.weight.device

    def estimate_flops(self, sequence_len=None):
        """
        Return the estimated FLOPs per token for the model (forward + backward).
        Each matmul weight parameter contributes 2 FLOPs (multiply *, accumulate +) in forward, and 2X that in backward => 2+4=6.
        Cleanest explanation of this: https://medium.com/@dzmitrybahdanau/the-flops-calculus-of-language-model-training-3b19c1f025e4
        On top of that, 12 * h * q * sequence_len accounts for key @ query
        matmul FLOPs inside full-context attention.
        Ref: https://arxiv.org/abs/2204.02311 (PaLM paper).
        This is ~1% off from the exact formulas of Chinchilla paper, the difference is:
        - Chinchilla counts the embedding layer as flops (? weird, it's just a lookup => we ignore)
        - Chinchilla counts exp/sum/divide in attention softmax as flops (a little sus and very tiny => we ignore)
        """
        if sequence_len is None:
            t = self.config.sequence_len
        else:
            if isinstance(sequence_len, bool) or not isinstance(sequence_len, int):
                raise TypeError("sequence_len must be a positive integer")
            if sequence_len <= 0:
                raise ValueError("sequence_len must be a positive integer")
            t = sequence_len
        h, q = self.config.n_head, self.config.n_embd // self.config.n_head
        local_layers = self._local_attention_layer_count()
        global_layers = self.config.n_layer - local_layers
        local_context = self._local_global_attention_context(t)
        attended_context = global_layers * t + local_layers * local_context
        attn_flops = 12 * h * q * attended_context
        train_flops = 6 * self.num_matmul_params() + attn_flops
        return train_flops

    def num_matmul_params(self):
        """
        The number of parameters that participate in matmuls with the token stream,
        i.e. contribute 2 FLOPs/param to the forward pass. Base projections are
        counted through nn.Linear and wrappers can expose additional active weights
        through ``extra_matmul_params``. Embedding lookups remain excluded.
        """
        # Count against the public PyTorch Linear protocol instead of the
        # nanochat subclass so parameter accounting follows the real compute
        # graph rather than one local wrapper class.
        modules = tuple(self.modules())
        matmul_params = sum(
            module.weight.numel() for module in modules if isinstance(module, nn.Linear)
        )
        # Parameter-efficient wrappers may keep their base nn.Linear registered
        # (and therefore counted above) while exposing additional low-rank
        # matmul weights through this small protocol.
        matmul_params += sum(
            int(getattr(module, "extra_matmul_params", 0))
            for module in modules
            if not isinstance(module, nn.Linear)
        )
        return matmul_params

    def num_core_matmul_params(self):
        """Unique matrix parameters used by ordinary NTP and inference."""
        return self.num_matmul_params()

    def num_training_matmul_params(self):
        """Unique matrices optimized by the selected BASE loss contract."""
        return self.num_core_matmul_params()

    def _local_attention_layer_count(self):
        if self.config.attention_pattern == "local_global_tokens":
            return self.config.n_layer
        if self.config.attention_pattern != "alternating_local_global":
            return 0
        return (self.config.n_layer + 1) // 2

    def _local_global_attention_context(self, context_len):
        local_context = min(context_len, self.config.local_attention_window + 1)
        if self.config.attention_pattern != "local_global_tokens":
            return local_context
        return min(context_len, local_context + self.config.global_attention_tokens)

    def _attention_decode_tokens(self, context_len):
        local_layers = self._local_attention_layer_count()
        if not local_layers:
            return self.config.n_layer * context_len
        if self.config.attention_pattern == "local_global_tokens":
            return self.config.n_layer * self._local_global_attention_context(context_len)
        global_layers = self.config.n_layer - local_layers
        local_context = self._local_global_attention_context(context_len)
        return global_layers * context_len + local_layers * local_context

    def _attention_prefill_tokens(self, num_tokens):
        local_layers = self._local_attention_layer_count()
        if not local_layers:
            return self.config.n_layer * (num_tokens * (num_tokens + 1) // 2)
        local_window = self.config.local_attention_window + 1
        if self.config.attention_pattern == "local_global_tokens":
            local_tokens = sum(
                min(
                    position + 1,
                    local_window + self.config.global_attention_tokens,
                )
                for position in range(num_tokens)
            )
            return self.config.n_layer * local_tokens
        global_layers = self.config.n_layer - local_layers
        local_tokens = sum(min(position + 1, local_window) for position in range(num_tokens))
        full_tokens = num_tokens * (num_tokens + 1) // 2
        return global_layers * full_tokens + local_layers * local_tokens

    def estimate_decode_flops(self, context_len):
        """
        Forward FLOPs to decode one token at a given context length during inference:
        2 FLOPs per matmul parameter plus the configured attention window.
        """
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = 4 * h * q * self._attention_decode_tokens(context_len)
        return 2 * self.num_core_matmul_params() + attn_flops

    def estimate_prefill_flops(self, num_tokens):
        """Forward FLOPs to prefill a prompt with the configured causal attention."""
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attended_tokens = self._attention_prefill_tokens(num_tokens)
        attn_flops = 4 * h * q * attended_tokens
        return 2 * self.num_core_matmul_params() * num_tokens + attn_flops

    def kv_bytes_per_token(self):
        """Bytes to *store* one token of KV cache during inference, per row (all layers)."""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = self.compute_dtype.itemsize
        return self.config.n_layer * 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes

    def kv_cache_bytes(self, context_len):
        """Allocated full-context KV bytes per row."""
        return self.kv_bytes_per_token() * context_len

    def _compute_logits(self, x, *, upcast=False):
        return self._project_logits(self.final_norm(x), upcast=upcast)

    def _project_logits(self, x, *, upcast=False):
        logits = self.lm_head(x)
        if self.padded_vocab_size != self.config.vocab_size:
            logits = logits[..., : self.config.vocab_size]  # slice to remove padding
        return logits.float() if upcast else logits

    def _compute_language_model_loss(
        self,
        hidden,
        targets,
        loss_options,
        *,
        loss_mask=None,
        token_weights=None,
    ):
        """Apply the configured CE implementation through the shared LM head."""
        normalize_once = (hidden.is_cuda and hidden.dtype == torch.bfloat16 and self.training
                          and loss_options.implementation != "liger_fused")
        return compute_language_model_loss(
            self._normalized_loss_projector if normalize_once else self._loss_projector,
            hidden,
            targets,
            loss_options,
            training=self.training,
            linear_weight=self.lm_head.weight[: self.config.vocab_size],
            linear_bias=(
                None
                if self.lm_head.bias is None
                else self.lm_head.bias[: self.config.vocab_size]
            ),
            loss_mask=loss_mask,
            token_weights=token_weights,
            preproject=self.final_norm if normalize_once else None,
            fused_preproject=self.final_norm if loss_options.implementation == "liger_fused" else None,
        )

    def configure_activation_checkpointing(
        self,
        mode="none",
        *,
        interval=1,
        layers=(),
    ):
        """Configure the serializable Transformer-block checkpoint policy.

        ``full`` checkpoints every block. ``selective`` checkpoints explicit
        zero-based ``layers`` when provided; otherwise it checkpoints layer
        indices ``0, interval, 2 * interval, ...``. The non-reentrant
        implementation is always bypassed in eval/no-grad and KV-cache paths.
        """
        candidate = replace(
            self.config,
            activation_checkpointing_mode=mode,
            activation_checkpointing_interval=interval,
            activation_checkpointing_layers=layers,
        )
        candidate.validate()
        self.config.activation_checkpointing_mode = candidate.activation_checkpointing_mode
        self.config.activation_checkpointing_interval = candidate.activation_checkpointing_interval
        self.config.activation_checkpointing_layers = candidate.activation_checkpointing_layers
        self.activation_checkpointing_mode = candidate.activation_checkpointing_mode
        self.activation_checkpointing_interval = candidate.activation_checkpointing_interval
        self.activation_checkpointing_layers = frozenset(candidate.activation_checkpointing_layers)
        return self

    def _should_checkpoint_layer(self, layer_idx):
        if self.activation_checkpointing_mode == "none":
            return False
        if self.activation_checkpointing_mode == "full":
            return True
        if self.activation_checkpointing_layers:
            return layer_idx in self.activation_checkpointing_layers
        return layer_idx % self.activation_checkpointing_interval == 0

    def _forward_inference_output(
        self,
        x,
        *,
        batch_size,
        selected_rows,
        query_lengths,
        logits_to_keep,
        skip_logits,
    ):
        if skip_logits:
            output_batch = batch_size if selected_rows is None else selected_rows.numel()
            return torch.empty(
                (output_batch, 0, self.config.vocab_size), dtype=x.dtype, device=x.device
            )
        if selected_rows is not None:
            x = gather_last_valid_rows(x, query_lengths, selected_rows)
            if selected_rows.numel() == 0:
                return torch.empty((0, 1, self.config.vocab_size), dtype=x.dtype, device=x.device)
        elif logits_to_keep not in (None, 0):
            if logits_to_keep == 1 and query_lengths is not None:
                all_rows = torch.arange(batch_size, dtype=torch.long, device=x.device)
                x = gather_last_valid_rows(x, query_lengths, all_rows)
            elif query_lengths is not None:
                keep = min(logits_to_keep, x.size(1))
                offsets = torch.arange(keep, device=x.device)
                positions = query_lengths[:, None] - keep + offsets
                x = x.gather(1, positions[..., None].expand(-1, -1, x.size(-1)))
            else:
                x = x[:, -logits_to_keep:, :]
        return self._compute_logits(x)

    def _forward_impl(
        self,
        idx,
        targets=None,
        kv_cache=None,
        loss_reduction="mean",
        loss_impl="full",
        loss_chunk_size=1024,
        label_smoothing=0.0,
        z_loss_coeff=0.0,
        ignore_index=-1,
        loss_mask=None,
        token_weights=None,
        logits_to_keep=0,
        logits_row_indices=None,
        position_ids=None,
        skip_logits=False,
        trailing_hidden_positions=None,
    ):
        loss_options = LossOptions(
            implementation=loss_impl,
            reduction=loss_reduction,
            chunk_size=loss_chunk_size,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            z_loss_coeff=z_loss_coeff,
        )
        validate_forward_inputs(
            self.config,
            idx,
            targets,
            kv_cache,
            loss_options,
            logits_to_keep,
            logits_row_indices,
            position_ids,
            skip_logits,
        )
        B, T = idx.size()
        lm_rows = B
        if trailing_hidden_positions is not None:
            if targets is None or kv_cache is not None:
                raise ValueError("trailing_hidden_positions requires uncached training targets")
            positions = trailing_hidden_positions
            if (
                positions.ndim != 1 or positions.dtype != torch.long or positions.device != idx.device
                or not 0 < positions.numel() < B
            ):
                raise ValueError("trailing_hidden_positions must index a non-empty suffix of batch rows")
            lm_rows -= positions.numel()
            valid = ((positions >= 0) & (positions < T)).all() & (targets[lm_rows:] == ignore_index).all()
            if idx.device.type == "cuda":
                torch._assert_async(valid, "hidden positions must be in bounds and their targets ignored")
            elif not bool(valid):
                raise ValueError("hidden positions must be in bounds and their targets ignored")
        selected_rows = normalize_row_indices(
            logits_row_indices,
            B,
            idx.device,
        )
        query_lengths = cache_query_lengths(kv_cache, B, T, idx.device)
        if query_lengths is not None and not skip_logits and logits_to_keep not in (None, 0, 1):
            keep = min(logits_to_keep, T)
            host_lengths = getattr(kv_cache, "host_query_lengths", None)
            shortest_query = min(host_lengths) if host_lengths is not None else query_lengths.min().item()
            if shortest_query < keep:
                raise ValueError("logits_to_keep exceeds the shortest active KV-cache query")

        # Grab the rotary embeddings for the current sequence length (they are of shape (1, seq_len, 1, head_dim/2))
        # If kv cache exists, we need to offset the rotary embeddings to the current position in the cache.
        if position_ids is not None:
            min_position, max_position = torch.aminmax(position_ids)
            nonnegative = min_position >= 0
            if position_ids.device.type == "cuda":
                torch._assert_async(nonnegative)
                torch._assert_async(
                    max_position < self.config.sequence_len,
                    "position_ids exceed the configured context",
                )
                torch._assert_async(
                    max_position < self.cos.size(1),
                    "position_ids exceed the prepared RoPE cache; call prepare_context()",
                )
                # Avoid max_position.item(), which synchronizes CUDA and breaks
                # compiled graphs. Custom CUDA positions must fit a RoPE cache
                # prepared before entering forward.
                required_context = self.cos.size(1)
            elif not bool(nonnegative):
                raise ValueError("position_ids must be non-negative")
            else:
                required_context = int(max_position.item()) + 1
            position_ids = position_ids.to(dtype=torch.long)
        elif kv_cache is not None:
            position_ids = kv_cache.get_position_ids(T, idx.device)
            if tuple(position_ids.shape) != (B, T):
                raise ValueError(
                    f"KV cache position ids must have shape {(B, T)}, got {tuple(position_ids.shape)}"
                )
            required_context = kv_cache.get_required_position(T)
        else:
            required_context = T
        if required_context > self.config.sequence_len:
            raise ValueError(
                f"input requires {required_context} positions but configured context is "
                f"{self.config.sequence_len}; call set_context_length() before forwarding"
            )
        self._ensure_rotary_capacity(required_context, idx.device)
        if idx.device != self.cos.device:
            raise RuntimeError(
                "Rotary embeddings and idx are on different devices: "
                f"{idx.device} != {self.cos.device}"
            )
        if self.cos.dtype != self.compute_dtype:
            raise RuntimeError(
                f"Rotary embeddings must be in {self.compute_dtype}, got {self.cos.dtype}"
            )
        if position_ids is None:
            cos_sin = (
                self.cos[:, :T],
                self.sin[:, :T],
            )  # truncate cache to current sequence length
        else:
            flat_positions = position_ids.reshape(-1)
            rope_shape = (B, T, 1, self.cos.size(-1))
            cos_sin = (
                self.cos[0].index_select(0, flat_positions).reshape(rope_shape),
                self.sin[0].index_select(0, flat_positions).reshape(rope_shape),
            )

        # Embed the tokens
        x = self.transformer.wte(idx)  # embed current token
        x = x.to(self.compute_dtype)

        # Forward the trunk of the Transformer
        for block in self.transformer.h:
            use_block_checkpoint = (
                self._should_checkpoint_layer(block.layer_idx)
                and self.training
                and torch.is_grad_enabled()
                and kv_cache is None
            )
            if use_block_checkpoint:
                block_forward = partial(
                    block,
                    cos_sin=cos_sin,
                    kv_cache=None,
                )
                x = checkpoint(block_forward, x, use_reentrant=False)
            else:
                x = block(x, cos_sin, kv_cache)
        if targets is not None:
            if trailing_hidden_positions is not None:
                batch_rows = torch.arange(lm_rows, B, device=idx.device)
                hidden = self.final_norm(x[batch_rows, trailing_hidden_positions])
                loss = self._compute_language_model_loss(
                    x[:lm_rows], targets[:lm_rows], loss_options,
                    loss_mask=None if loss_mask is None else loss_mask[:lm_rows],
                    token_weights=None if token_weights is None else token_weights[:lm_rows],
                )
                return loss, hidden
            return self._compute_language_model_loss(
                x,
                targets,
                loss_options,
                loss_mask=loss_mask,
                token_weights=token_weights,
            )
        return self._forward_inference_output(
            x,
            batch_size=B,
            selected_rows=selected_rows,
            query_lengths=query_lengths,
            logits_to_keep=logits_to_keep,
            skip_logits=skip_logits,
        )

    def hidden_states(self, idx):
        """Return final normalized hidden states for full-sequence training paths."""
        validate_forward_inputs(
            self.config,
            idx,
            None,
            None,
            LossOptions(),
            0,
            None,
            None,
            False,
        )
        _, T = idx.size()
        self._ensure_rotary_capacity(T, idx.device)
        if idx.device != self.cos.device:
            raise RuntimeError(
                "Rotary embeddings and idx are on different devices: "
                f"{idx.device} != {self.cos.device}"
            )
        if self.cos.dtype != self.compute_dtype:
            raise RuntimeError(
                f"Rotary embeddings must be in {self.compute_dtype}, got {self.cos.dtype}"
            )
        cos_sin = self.cos[:, :T], self.sin[:, :T]
        x = self.transformer.wte(idx)
        x = x.to(self.compute_dtype)
        for block in self.transformer.h:
            use_block_checkpoint = (
                self._should_checkpoint_layer(block.layer_idx)
                and self.training
                and torch.is_grad_enabled()
            )
            if use_block_checkpoint:
                block_forward = partial(block, cos_sin=cos_sin, kv_cache=None)
                x = checkpoint(block_forward, x, use_reentrant=False)
            else:
                x = block(x, cos_sin, None)
        return self.final_norm(x)

    def forward(
        self,
        idx,
        targets=None,
        kv_cache=None,
        loss_reduction="mean",
        loss_impl="full",
        loss_chunk_size=1024,
        label_smoothing=0.0,
        z_loss_coeff=0.0,
        ignore_index=-1,
        loss_mask=None,
        token_weights=None,
        logits_to_keep=0,
        logits_row_indices=None,
        position_ids=None,
        skip_logits=False,
        trailing_hidden_positions=None,
    ):
        """Run one model step and commit cache metadata only on success."""

        def run_forward():
            return self._forward_impl(
                idx,
                targets=targets,
                kv_cache=kv_cache,
                loss_reduction=loss_reduction,
                loss_impl=loss_impl,
                loss_chunk_size=loss_chunk_size,
                label_smoothing=label_smoothing,
                z_loss_coeff=z_loss_coeff,
                ignore_index=ignore_index,
                loss_mask=loss_mask,
                token_weights=token_weights,
                logits_to_keep=logits_to_keep,
                logits_row_indices=logits_row_indices,
                position_ids=position_ids,
                skip_logits=skip_logits,
                trailing_hidden_positions=trailing_hidden_positions,
            )

        if kv_cache is None:
            return run_forward()

        try:
            result = run_forward()
            kv_cache.advance(idx.size(1))
            return result
        except BaseException as exc:
            try:
                kv_cache.abort_append()
            except Exception as abort_exc:
                note = f"KV-cache abort_append also failed: {abort_exc!r}"
                add_note = getattr(exc, "add_note", None)
                if callable(add_note):
                    add_note(note)
                else:
                    # BaseException.add_note was added in Python 3.11, but
                    # nanochat still supports Python 3.10. Preserve the
                    # original forward exception on older runtimes.
                    print0(f"WARNING: {note}")
            raise
