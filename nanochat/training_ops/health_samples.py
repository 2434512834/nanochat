"""Bounded eager probes. All values describe a sample on the current rank."""

from collections import defaultdict
from contextlib import contextmanager, ExitStack

import torch


def _float(x):
    # A finite BF16 sample can overflow both an FP32 square and its reduction.
    return x.detach().to(torch.float32 if x.device.type == "mps" else torch.float64)


def _sample(x, limit):
    # take also handles non-contiguous gradients without a full flatten copy.
    step = (x.numel() + limit - 1) // limit
    return _float(torch.take(x.detach(), torch.arange(0, x.numel(), step, device=x.device)))


def _prefix(x, count):
    return x[:1, :count] if x.ndim >= 3 else x[:count]


def _family(name, parameter):
    for key, family in (
        ("control_embedding", "conditional_embedding"), ("lm_head", "lm_head"),
        ("wte.", "embedding"), ("ngram", "embedding"), (".ple.", "embedding"),
        ("router", "router"), ("norm", "norm"), ("lambda", "residual_gate"),
        ("_stream.", "residual_gate"), (".mixer.", "residual_gate"),
        (".attn.", "attention"), (".mlp.", "ffn"),
    ):
        if key in name:
            return family
    return "scalar" if parameter.ndim < 2 else "other"


def _visible(mask, length, left, device):
    positions = torch.arange(length, device=device)
    visible = positions >= (length - 1 - left if left >= 0 else 0)
    if isinstance(mask, tuple):
        segments = mask[1][0, :length]
        visible &= segments.eq(segments[-1])
    elif mask is not None and mask.ndim == 1:
        # Packed FA2 offsets include a terminal offset. Only row zero is sampled.
        segments = torch.searchsorted(mask, positions.to(mask.dtype), right=True)
        visible &= segments.eq(segments[-1])
    elif mask is not None:
        visible &= mask[0, 0, length - 1, :length]
    return visible


class HealthSample:
    """One attempt. Replacing this object discards data from a failed FP16 retry."""

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.scalars = {}
        self.details = {}
        self.parameters = []
        self.token_rows = {}
        self.captured = False

    def _summary(self, key, values):
        x = _float(values)
        self.scalars.update({
            key + ".rms": x.square().mean().sqrt(),
            key + ".std": x.std(correction=0),
            key + ".mean": x.mean(),
            key + ".max": x.amax(),
            key + ".min": x.amin(),
            key + ".nonfinite_count": (~x.isfinite()).sum(),
        })
        if self.config.record_histogram:
            # Fixed absolute-value bins make separate windows comparable.
            for cutoff in (1e-6, .01, .1, 1., 10.):
                self.scalars[f"{key}.abs_le_{cutoff:g}"] = (x.abs() <= cutoff).float().mean()

    @torch.no_grad()
    def before_step(self):
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad or not parameter.numel():
                continue
            if name.startswith("transformer.h.") and int(name.split(".")[2]) not in self.config.sample_layers:
                continue
            family = _family(name, parameter)
            weight = _sample(parameter, self.config.sample_values)
            self._summary(name + ".weight", weight)
            self.scalars[name + ".weight.norm"] = weight.norm()
            grad = parameter.grad
            if grad is not None:
                values = _sample(grad, self.config.sample_values)
                self._summary(name + ".gradient", values)
                self.scalars[name + ".gradient.norm"] = values.norm()
                self.scalars[name + ".gradient.zero_fraction"] = values.eq(0).float().mean()
            self.parameters.append((name, family, parameter, weight))
            if name == "transformer.wte.weight":
                for cohort, ids in self.config.token_groups.items():
                    rows = torch.tensor(ids, dtype=torch.long, device=parameter.device)
                    before = _float(parameter.index_select(0, rows))
                    self.token_rows[cohort] = (parameter, rows, before)
                    self.scalars[f"embedding.{cohort}.row_norm"] = before.norm(dim=-1).mean()
                    if grad is not None:
                        g = _float(grad.index_select(0, rows))
                        self.scalars[f"embedding.{cohort}.gradient_norm"] = g.norm()

    @torch.no_grad()
    def finish(self):
        if not self.parameters:
            raise RuntimeError("No trainable parameters in the health sample")
        families = defaultdict(list)
        for name, family, parameter, before in self.parameters:
            change = (_sample(parameter, self.config.sample_values) - before).norm()
            norm = self.scalars[name + ".weight.norm"]
            self.scalars[name + ".delta"] = change
            self.scalars[name + ".zero_initial_sample"] = norm.eq(0)
            self.scalars[name + ".update_ratio"] = change / (norm + 1e-12)
            families[family].append((norm, change))
        for family, rows in families.items():
            norm, change = (torch.stack(column).norm() for column in zip(*rows))
            self.scalars[f"group.{family}.delta"] = change
            self.scalars[f"group.{family}.update_ratio"] = change / (norm + 1e-12)
        for cohort, (parameter, rows, before) in self.token_rows.items():
            deltas = (_float(parameter.index_select(0, rows)) - before).norm(dim=-1)
            self.scalars[f"embedding.{cohort}.delta"] = deltas.mean()
            self.scalars[f"embedding.{cohort}.unchanged_fraction"] = deltas.eq(0).float().mean()

        # Copy only scalar summaries. Never retain an activation or gradient graph.
        by_device = defaultdict(dict)
        for key, value in self.scalars.items():
            by_device[value.device][key] = value
        result = {}
        for rows in by_device.values():
            result.update(zip(rows, torch.stack([_float(x) for x in rows.values()]).tolist(), strict=True))
        return result

    @contextmanager
    def forward(self):
        if self.captured or not self.config.activation_monitor:
            yield
            return
        self.captured = True
        with ExitStack() as stack:
            def register(module, key, function):
                if module is None:
                    return

                @torch.no_grad()
                def hook(layer, args, output):
                    if key in observed:
                        return
                    observed.add(key)
                    result = output[0] if isinstance(output, tuple) else output
                    function(key, layer, args, result)

                stack.callback(module.register_forward_hook(hook).remove)

            observed = set()
            register(self.model.transformer.wte, "embedding", self._output)
            register(self.model.lm_head, "logits", self._logits)
            for idx in self.config.sample_layers:
                block = self.model.transformer.h[idx]
                key = f"layer.{idx}"
                register(block, key + ".residual", self._block)
                register(block.attn, key + ".attention", self._attention)
                register(block.mlp, key + ".ffn", self._layer)
                register(getattr(block.mlp, "c_gate", None), key + ".gate", self._output)
                register(getattr(block.mlp, "c_proj", None), key + ".activation", self._activation)
                register(getattr(block.mlp, "router", None), key + ".router", self._router)
                register(getattr(block.attn, "rates", None), key + ".attention.rates", self._rates)
                for name in ("kv_down", "q_down", "index_q", "index_k", "qkv", "gate"):
                    register(getattr(block.attn, name, None), key + ".attention." + name, self._output)
            yield

    def _output(self, key, module, args, output):
        self._summary(key, _prefix(output, self.config.sample_tokens))

    def _block(self, key, module, args, output):
        self._summary(key + ".input", _prefix(args[0], self.config.sample_tokens))
        self._output(key, module, args, output)

    def _layer(self, key, module, args, output):
        read = _prefix(args[0], self.config.sample_tokens)
        self._summary(key + ".input", read)
        if not getattr(self.model.config, "qwen_gated_streams", False):
            self.scalars[key + ".rmsnorm_output_rms"] = self.scalars[key + ".input.rms"]
        self._output(key + ".output", module, args, output)

    def _activation(self, key, module, args, output):
        x = _float(_prefix(args[0], self.config.sample_tokens))
        self._summary(key, x)
        active = x.abs() > 1e-6
        self.scalars[key + ".near_zero_fraction"] = (~active).float().mean()
        self.scalars[key + ".active_neuron_fraction"] = active.flatten(0, -2).any(0).float().mean()
        self.scalars[key + ".abs_gt_10_fraction"] = (x.abs() > 10).float().mean()

    def _logits(self, key, module, args, output):
        self._summary("final_hidden", _prefix(args[0], self.config.sample_tokens))
        x = _prefix(output, self.config.sample_tokens)[..., :self.model.config.vocab_size]
        # Match GPT._project_logits including the padded vocabulary crop.
        if self.model.config.text_profile != "qwen4":
            x = 15 * torch.tanh(x.float() / 15)
        self._summary(key, x)
        p = _float(x).softmax(-1)
        self.scalars[key + ".entropy"] = -torch.special.xlogy(p, p).sum(-1).mean()
        self.scalars[key + ".peak_probability"] = p.amax(-1).mean()

    def _router(self, key, module, args, output):
        layer = self.model.transformer.h[int(key.split(".")[1])].mlp
        p, indices = layer.select(output[:self.config.sample_tokens])
        load = torch.nn.functional.one_hot(indices, p.size(-1)).float().mean((0, 1))
        self.scalars[key + ".entropy"] = -torch.special.xlogy(p, p).sum(-1).mean()
        self.scalars[key + ".unused"] = load.eq(0).sum()
        self.scalars[key + ".peak_to_mean"] = load.amax() * load.numel()
        for i, value in enumerate(load.unbind()):
            self.scalars[f"{key}.share.{i}"] = value
        self.details[key + ".capacity"] = "NOT APPLICABLE (uncapped top-k dispatch)"

    def _rates(self, key, module, args, output):
        self._output(key, module, args, output)
        if not self.config.diagnostic_mode:
            return
        layer = self.model.transformer.h[int(key.split(".")[1])].attn
        # Match GatedDeltaNet.project_inputs on a slice of its existing projection.
        # KDA supplies one decay for each key channel, GDN one per head.
        values = _prefix(output, self.config.sample_tokens).float()
        width = layer.heads * layer.dim if layer.channel_decay else layer.heads
        decay, beta = values.split((width, layer.heads * layer.updates), dim=-1)
        if layer.grouped_values:
            log_decay = -layer.decay_log_scale.exp() * torch.nn.functional.softplus(decay + layer.decay_bias)
        else:
            log_decay = -torch.nn.functional.softplus(decay)
        self._summary(key + ".retention", log_decay.exp())
        self._summary(key + ".update", beta.sigmoid())
        self.details[key + ".decay_axis"] = "channel" if layer.channel_decay else "head"

    def _attention(self, key, module, args, output):
        self._layer(key, module, args, output)
        self.details[key] = type(module).__name__
        if not self.config.diagnostic_mode:
            return
        from nanochat.attention.dsa import DeepSeekSparseAttention
        from nanochat.attention.gdn import GatedDeltaNet
        from nanochat.attention.qsa import QwenSparseAttention
        from nanochat.attention_common import CausalSelfAttention, Linear
        from nanochat.mla import MultiHeadLatentAttention

        if isinstance(module, GatedDeltaNet):
            # QKV, gate and raw update/forget rates are captured by projection hooks.
            self.details[key + ".entropy"] = "NOT APPLICABLE (recurrent state)"
            return
        sparse = isinstance(module, DeepSeekSparseAttention)
        supported = isinstance(module, (CausalSelfAttention, MultiHeadLatentAttention))
        if (not supported or isinstance(module, QwenSparseAttention) or (sparse and module.reuse)
                or any(type(child) is not Linear for child in module.children())
                or args[3] is not None or getattr(module, "fa2_mode", "full") != "full"):
            self.details[key + ".entropy"] = "NOT VERIFIED (unsupported projection or mask)"
            return
        # One independent prefix query. Never expand the full sequence into NxN
        # or change attention kernels, RNG, projection precision or dispatch.
        x = _prefix(args[0], self.config.sample_tokens)
        length = x.size(1)
        tables = tuple(t[:1, :length] for t in args[1])
        mask = args[5] if len(args) > 5 else None
        visible = _visible(mask, length, args[2][0], x.device)
        q, k, v = module.project(x, tables)
        for label, tensor in (("q", q), ("k", k), ("v", v)):
            self.scalars[f"{key}.{label}_norm"] = _float(tensor).norm(dim=-1).mean()
        if sparse and not getattr(module, "dense_warmup", False):
            query = x[:, -1:]
            iq = module.index_q(query).view(1, 1, module.index_heads, module.index_dim)
            ik = module.index_k(k.mean(2))
            weights = module.index_weight(query)
            ids, scores = module._select(iq, ik, weights, visible.view(1, 1, -1))
            selected = torch.zeros_like(visible).scatter_(0, ids.flatten(), scores.isfinite().flatten())
            self.scalars[key + ".candidate_coverage"] = selected.sum() / visible.sum().clamp_min(1)
            visible = selected & visible
        group = q.size(2) // k.size(2)
        heads = min(self.config.sample_heads, q.size(2))
        idx = torch.arange(heads, device=x.device)
        keys = k[0].index_select(1, idx // group)
        logits = (_float(q[0, -1, :heads]) * _float(keys)).sum(-1).T / q.size(-1)**.5
        p = logits.masked_fill(~visible, -torch.inf).softmax(-1)
        entropy = -torch.special.xlogy(p, p).sum(-1)
        self.scalars[key + ".gqa_group_size"] = q.new_tensor(group)
        self.scalars[key + ".logits_min"] = logits.masked_fill(~visible, torch.inf).amin()
        self.scalars[key + ".logits_max"] = logits.masked_fill(~visible, -torch.inf).amax()
        self.scalars[key + ".sink_mass_at_first_visible"] = p.index_select(
            1, visible.int().argmax().view(1)).mean()
        self.scalars[key + ".recent_quarter_mass"] = p[:, (3 * length) // 4:].sum(-1).mean()
        self.scalars[key + ".effective_context"] = entropy.exp().mean()
        for i, value in enumerate(entropy.unbind()):
            self.scalars[f"{key}.head.{i}.entropy"] = value
