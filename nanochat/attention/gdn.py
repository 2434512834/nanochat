"""Causal gated delta recurrence with a depthwise short convolution."""
import torch
from torch import nn
import torch.nn.functional as F

from nanochat.training_routes.recompute import recompute

from .dense import Linear
from .delta_chunk import chunk_delta, normalize_key


class GatedDeltaNet(nn.Module):
    updates = 1
    channel_decay = False
    parallel_stride = 256
    serial_stride = 64
    checkpoint_scan = True
    full_sequence_backend = None
    kda_chunk_size = 64
    kda_recompute = None
    kda_pack_qkv = False

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        c, h = config.n_embd, config.n_head
        self.heads, self.dim = h, c // h
        self.grouped_values = config.text_profile == "qwen4"
        # The diagnostic Qwen4 reference graph preserves the official BF16
        # gated-norm cast order. Formal training keeps its existing path.
        self.reference_gated_norm = self.grouped_values and config.qsa_reference_graph
        if self.grouped_values:
            self.heads = 2 * h
            self.decay_log_scale = nn.Parameter(torch.zeros(1, self.heads))
            self.decay_bias = nn.Parameter(torch.ones(1, self.heads))
            self.output_scale = nn.Parameter(torch.ones(1, self.dim))
        self.value_width = self.heads * self.dim
        channels = 4 * c if self.grouped_values else (1 + 2 * self.updates) * c
        self.qkv = Linear(c, channels, bias=False)
        # Each row stores the four temporal taps for one Q/K/V channel.
        self.taps = nn.Parameter(torch.empty(channels, 4))
        self.rates = Linear(c, (c if self.channel_decay else self.heads) + self.heads * self.updates, bias=False)
        self.gate = Linear(c, self.value_width, bias=False)
        self.c_proj = Linear(self.value_width, c, bias=False)

    def _expand_keys(self, tensor):
        q, k, v = tensor.split((self.value_width // 2, self.value_width // 2, self.value_width), dim=-1)
        def repeat_heads(x):
            return x.unflatten(-1, (-1, self.dim)).repeat_interleave(2, dim=-2).flatten(-2)
        return torch.cat((repeat_heads(q), repeat_heads(k), v), -1)

    def project_inputs(self, x):
        b, t, c = x.shape
        h = self.heads
        raw, rates = self.qkv(x), self.rates(x)
        taps = self.taps
        if self.grouped_values:
            raw = self._expand_keys(raw)
            taps = self._expand_keys(taps.T).T.contiguous()
        decay, beta = rates.float().split((c if self.channel_decay else h, h * self.updates), -1)
        if self.grouped_values:
            log_decay = (-self.decay_log_scale.exp() * F.softplus(decay.float() + self.decay_bias)).unsqueeze(-1)
        else:
            log_decay = -F.softplus(decay).reshape(b, t, h, -1)
        beta = beta.sigmoid().reshape(b, t, self.updates, h)
        return raw, taps, log_decay, beta

    # Compile the projection separately from recurrent execution.
    @torch.compiler.disable
    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None, _store_only=False, fla_offsets=None):
        b, t, c = x.shape
        h, d = self.heads, self.dim
        fused_scan = self.full_sequence_backend == "fla" and kv_cache is None and x.is_cuda and t >= 8
        if self.training and kv_cache is None and hasattr(self, "compiled_projection"):
            raw, taps, log_decay, beta = self.compiled_projection(self, x)
        else:
            raw, taps, log_decay, beta = self.project_inputs(x)
        keep = None
        if document_mask is not None and fla_offsets is None:
            if isinstance(document_mask, tuple):
                segments = document_mask[1]
                same = segments[:, 1:] == segments[:, :-1]
            else:
                same = document_mask[:, 0].diagonal(offset=-1, dim1=1, dim2=2)
            keep = F.pad(same, (1, 0), value=True)
        if fused_scan:
            from .fla_train import fla_delta
            if getattr(self, "fast_full", True) and not self.grouped_values:
                y = fla_delta(raw, log_decay, beta, taps, keep,
                              offsets=fla_offsets,
                              output_gate=self.gate(x),
                              kda_chunk_size=self.kda_chunk_size, kda_recompute=self.kda_recompute,
                              kda_pack_qkv=self.kda_pack_qkv,
                              save_product=(self.training and getattr(self, "local_4060_kernels", False)
                                            and b == 2 and t in (512, 2048) and h == 8 and d == 64))
                self.last_gdn_backend = "fla"
                return self.c_proj(y.reshape(b, t, self.value_width))
            y = fla_delta(raw, log_decay, beta, taps, keep, offsets=fla_offsets,
                          kda_chunk_size=self.kda_chunk_size, kda_recompute=self.kda_recompute,
                          kda_pack_qkv=self.kda_pack_qkv)
            self.last_gdn_backend = "fla"
            y = F.rms_norm(y, (d,), eps=1e-6)
            return self._output(y, x)
        offset = 0 if kv_cache is None else (
            kv_cache.get_pos() if _validated_pos is None else _validated_pos
        )
        if offset:
            state, history = kv_cache.hybrid[self.layer_idx]
        else:
            state = x.new_zeros(b, h, d, d, dtype=torch.float32)
            history = x.new_zeros(b, 3, 3 * self.value_width if self.grouped_values else self.taps.size(0))
        # Keep the one-token recurrence for decode. On CPU the block solve
        # amortizes its launch cost on long chunks with modest thread counts.
        parallel = self.parallel_stride is not None and (
            (x.is_cuda and t >= 8) or (x.device.type == "cpu" and t >= 64 and torch.get_num_threads() <= 8))
        decay = log_decay if parallel else log_decay.exp()
        scan = chunk_delta if parallel else self._scan
        stride = self.parallel_stride if parallel else self.serial_stride
        if self.full_sequence_backend and kv_cache is None:
            stride = t
        chunks = []
        for start in range(0, t, stride):
            if kv_cache is not None and t <= stride:
                args = (raw, decay, beta, state, history, keep, taps)
            else:
                sl = slice(start, start + stride)
                args = (raw[:, sl], decay[:, sl], beta[:, sl], state, history,
                        None if keep is None else keep[:, sl], taps)
            if parallel and self.grouped_values:
                args += (True,)
            if t == 1 and getattr(kv_cache, "qsa_paged_cache", False):
                args += (kv_cache.qsa_pages.gdn_output(self.layer_idx, state, history),)
            if _store_only:
                _, state, history = scan(*args, state_only=True)
                continue
            if self.checkpoint_scan and self.training and torch.is_grad_enabled() and kv_cache is None:
                result = recompute(scan, *args)
            else:
                result = scan(*args)
            out, state, history = result
            chunks.append(out)
        self.last_gdn_backend = "chunk_delta" if parallel else "scan"
        if kv_cache is not None:
            kv_cache.pending_hybrid[self.layer_idx] = (state, history)
            if _store_only:
                return None
        y = F.rms_norm(chunks[0] if len(chunks) == 1 else torch.cat(chunks, 1), (d,), eps=1e-6)
        return self._output(y, x)

    def _output(self, normalized, x):
        if self.grouped_values:
            if self.reference_gated_norm:
                # Official Qwen4 casts normalized values to the input dtype
                # before scaling, then evaluates the sigmoid gate in FP32.
                scaled = normalized.to(x.dtype) * self.output_scale
                gate = self.gate(x).float().sigmoid()
                # Scale is shared across heads, but the gate projects all H*D channels.
                return self.c_proj((scaled.flatten(-2) * gate).to(x.dtype))
            normalized = normalized * self.output_scale
            gate = self.gate(x).sigmoid()
        else:
            gate = F.silu(self.gate(x))
        return self.c_proj(normalized.to(x.dtype).flatten(-2) * gate)

    def _scan(self, raw, decay, beta, state, history, keep, taps=None, workspace=None, *, state_only=False):
        b, t, _ = raw.shape
        h, d = self.heads, self.dim
        taps = (self.taps if taps is None else taps).to(raw.dtype)
        outputs = []
        for i in range(t):
            if keep is not None:
                history = history.masked_fill(~keep[:, i, None, None], 0.)
                state = state.masked_fill(~keep[:, i, None, None, None], 0.)
            if workspace is None:
                frames = torch.cat((history, raw if t == 1 else raw[:, i:i+1]), dim=1)
            else:
                frames = torch.cat((history, raw), dim=1, out=workspace[1])
            history = frames[:, 1:]
            filtered = F.silu((frames * taps.T).sum(1))
            features = filtered.float().view(b, 1 + 2 * self.updates, h, d)
            decode = t == 1 and not torch.is_grad_enabled()
            if decode:
                parts = features.unbind(1)
                rates = beta.select(1, 0).unbind(1)
                # GDP writes sequentially, but each key's norm is independent.
                if self.updates > 1:
                    keys = normalize_key(features[:, 1::2], self.grouped_values).unbind(1)
            if not state_only:
                q = normalize_key(parts[0] if decode else features[:, 0], self.grouped_values) * d ** -0.5
            scale = decay.select(1, i).unsqueeze(-1)
            state = state * scale if workspace is None else torch.mul(state, scale, out=workspace[0])
            for j in range(self.updates):
                if decode:
                    key, v = parts[1 + 2*j], parts[2 + 2*j]
                    rate = rates[j].unsqueeze(-1)
                else:
                    key, v = features[:, 1 + 2*j], features[:, 2 + 2*j]
                    rate = beta[:, i, j, :, None]
                k = keys[j] if decode and self.updates > 1 else normalize_key(key, self.grouped_values)
                error = v - (k.unsqueeze(-2) @ state).squeeze(-2)
                delta = rate * error
                if workspace is None:
                    state = state + k.unsqueeze(-1) * delta.unsqueeze(-2)
                else:
                    state.add_(k.unsqueeze(-1) * delta.unsqueeze(-2))
            if not state_only:
                outputs.append((q.unsqueeze(-2) @ state).squeeze(-2))
        if state_only:
            return None, state, history
        y = outputs[0].unsqueeze(1) if t == 1 else torch.stack(outputs, 1)
        return y, state, history
