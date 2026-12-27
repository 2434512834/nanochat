"""Parameter, compute and KV memory estimates shared by GPT and benchmarks."""
from torch import nn

from nanochat.mx_quant import PackedMXLinear


LEGACY_FLOPS_ESTIMATE = "matmul-plus-dense-window-v1"


def _window_key_count(left, context_len):
    """A left window counts earlier keys; the current position is also visible."""
    return context_len if left < 0 else min(context_len, left + 1)


class ModelStats:
    def estimate_flops(self, *, sequence_len=None):
        """
        Return the legacy matmul-plus-dense-window-v1 estimate used for BASE schedules.
        Each matmul weight parameter contributes 2 FLOPs (multiply *, accumulate +) in forward, and 2X that in backward => 2+4=6.
        Cleanest explanation of this: https://medium.com/@dzmitrybahdanau/the-flops-calculus-of-language-model-training-3b19c1f025e4
        On top of that, 12 * h * q * effective_seq_len accounts for key @ query matmul flops inside attention.
        With sliding windows, effective_seq_len varies per layer (capped by window size).
        Ref: https://arxiv.org/abs/2204.02311 (PaLM paper).
        This is ~1% off from the exact formulas of Chinchilla paper, the difference is:
        - Chinchilla counts the embedding layer as flops (? weird, it's just a lookup => we ignore)
        - Chinchilla counts exp/sum/divide in attention softmax as flops (a little sus and very tiny => we ignore)
        """
        h, q, t = self.config.n_head, self.config.attention_head_dim, self.config.sequence_len
        if sequence_len is not None:
            if type(sequence_len) is not int or not 1 <= sequence_len <= t:
                raise ValueError("sequence_len must be within the model context")
            t = sequence_len
        # Sum attention FLOPs per layer, accounting for sliding window
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]  # (left, right) tuple, we use left
            effective_seq = _window_key_count(window, t)
            attn_flops += 12 * h * q * effective_seq
        num_flops_per_token = 6 * self.num_matmul_params() + attn_flops
        return num_flops_per_token

    def compute_estimate_report(self, context_len=None, *, decode=False):
        """Describe comparable components without assigning fake costs to hybrid kernels."""
        from nanochat.attention.dense import CausalSelfAttention
        from nanochat.attention.gdn import GatedDeltaNet
        from nanochat.attention.dsa import DeepSeekSparseAttention
        from nanochat.attention.qsa import QwenSparseAttention

        length = self.config.sequence_len if context_len is None else context_len
        if type(length) is not int or length < 1 or (not decode and length > self.config.sequence_len):
            raise ValueError("Invalid context length for FLOPs reporting")
        matmul_factor, attention_factor = (2, 4) if decode else (6, 12)
        layers = []
        for block, (window, _) in zip(self.transformer.h, self.window_sizes, strict=True):
            attention = block.attn
            row = {"kind": type(attention).__name__, "dense_window_flops": None, "unestimated": []}
            if type(attention) is CausalSelfAttention:
                row["dense_window_flops"] = (attention_factor * self.config.n_head *
                                             self.config.attention_head_dim * _window_key_count(window, length))
            elif isinstance(attention, GatedDeltaNet):
                row["unestimated"] = ["recurrent_state_update"]
            elif isinstance(attention, (DeepSeekSparseAttention, QwenSparseAttention)):
                row["selection_budget"] = getattr(attention, "top_k", getattr(attention, "budget", None))
                row["unestimated"] = ["index_scoring", "selection", "sparse_aggregation"]
            else:
                row["unestimated"] = ["attention_kernel"]
            layers.append(row)
        partial = any(layer["unestimated"] for layer in layers)
        linear = matmul_factor * self.num_matmul_params()
        routed = shared = 0
        for block in self.transformer.h:
            if hasattr(block.mlp, "experts"):
                routed += matmul_factor * block.mlp.k * self._linear_matmul_params(block.mlp.experts[0])
                if block.mlp.shared is not None:
                    shared += matmul_factor * self._linear_matmul_params(block.mlp.shared)
        dense = sum(layer["dense_window_flops"] or 0 for layer in layers)
        legacy = self.estimate_decode_flops(length) if decode else self.estimate_flops(sequence_len=length)
        return dict(legacy_formula=LEGACY_FLOPS_ESTIMATE, legacy_flops=legacy,
                    phase="decode" if decode else "train", context_len=length,
                    active_projection_flops=linear, dense_window_flops=dense,
                    routed_expert_projection_flops=routed, shared_expert_projection_flops=shared,
                    estimated_flops=None if partial else linear + dense,
                    eligible_for_cross_architecture_flops_ranking=False, layers=layers)

    def num_matmul_params(self):
        """
        The number of parameters that participate in matmuls with the token stream,
        i.e. contribute 2 FLOPs/param to the forward pass. Count linear projections
        and the learned residual projection applied with F.linear.
        """
        # FP8 conversion replaces our Linear with another nn.Linear subclass;
        # the model FLOPs must not change with the chosen matmul precision.
        matmul_params = self._linear_matmul_params(self)
        matmul_params += sum(block.mixer.extra_matmul_params() for block in self.transformer.h
                             if block.mixer is not None)
        if self.config.experts:
            matmul_params -= sum(
                (len(block.mlp.experts) - self.config.expert_top_k) * self._linear_matmul_params(block.mlp.experts[0])
                for block in self.transformer.h if hasattr(block.mlp, "experts")
            )
        return matmul_params

    @staticmethod
    def _linear_matmul_params(module):
        return sum(layer.in_features * layer.out_features for layer in module.modules()
                   if isinstance(layer, (nn.Linear, PackedMXLinear)))

    def estimate_decode_flops(self, context_len):
        """
        Forward FLOPs to decode one token at a given context length during inference:
        2 FLOPs per matmul param, plus attention over visible keys per layer.
        """
        h = self.config.n_head
        q = self.config.attention_head_dim
        attn_flops = sum(4 * h * q * _window_key_count(window, context_len)
                         for window, _ in self.window_sizes)
        decode_flops = 2 * self.num_matmul_params() + attn_flops
        return decode_flops

    def estimate_prefill_flops(self, num_tokens, logits_mode='all'):
        """Forward FLOPs to prefill a prompt, including the requested LM Head positions."""
        if logits_mode not in ('all', 'last'):
            raise ValueError(f"Unknown prefill logits_mode: {logits_mode!r}")
        h = self.config.n_head
        q = self.config.attention_head_dim
        attn_flops = 0
        for window, _ in self.window_sizes:
            w = _window_key_count(window, num_tokens)
            attended_tokens = w * (w + 1) // 2 + (num_tokens - w) * w # ramp up to w, then flat
            attn_flops += 4 * h * q * attended_tokens
        prefill_flops = 2 * self.num_matmul_params() * num_tokens + attn_flops
        if logits_mode == 'last':
            prefill_flops -= 2 * self.lm_head.weight.numel() * max(num_tokens - 1, 0)
        return prefill_flops

    def _kv_layer_bytes(self):
        """Yield (layer, bytes per token per row) for the Engine's KV layout."""
        options = self.kv_cache_options()
        head_dim = self.config.attention_head_dim
        width = (1 if options.get("single_kv_head") else self.config.n_kv_head) * head_dim
        elements = width // 4 + 2 * max(1, head_dim // 4) if options["latent"] else 2 * width
        for layer in options["kv_layers"]:
            count = elements
            if self.config.latent_dsa:
                attn = self.transformer.h[layer].attn
                if not attn.reuse:
                    count += attn.index_dim
            yield layer, count * self.compute_dtype.itemsize

    def kv_bytes_per_token(self):
        """Per-row token KV and latent DSA index bytes, excluding recurrent and QSA block state."""
        return sum(size for _, size in self._kv_layer_bytes())

    def kv_read_bytes(self, context_len):
        """Estimate visible KV bytes per decode step per row, before sparse selection.
        A left window reads up to `window + 1` keys, including the current one."""
        from nanochat.attention.config import SHARED_KV
        if self.config.attention_variant in SHARED_KV:
            # Shared buffers are allocated once, but read by every consumer.
            sizes = dict(self._kv_layer_bytes())
            return sum(sizes[block.attn.source] * _window_key_count(window, context_len)
                       for block, (window, _) in zip(self.transformer.h, self.window_sizes))
        return sum(size * _window_key_count(self.window_sizes[layer][0], context_len)
                   for layer, size in self._kv_layer_bytes())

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
        if self.control_embedding is not None:
            wte += self.control_embedding.numel()
        if self.ngram is not None:
            wte += self.ngram.weight.numel()
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        if self.stream_readout is not None:
            transformer_matrices += sum(p.numel() for p in self.stream_readout.parameters())
        if self.mtp_layer is not None:
            transformer_matrices += sum(p.numel() for p in self.mtp_layer.parameters())
        if self.vision is not None:
            wte += self.vision.positions.weight.numel()
            transformer_matrices += sum(p.numel() for p in self.vision.projection_parameters())
        scalars = 0 if self.config.text_profile == "plain" else (
            self.resid_lambdas.numel() + self.x0_lambdas.numel() + self.smear_gate.weight.numel()
            + self.smear_lambda.numel() + self.backout_lambda.numel())
        total = wte + lm_head + transformer_matrices + scalars
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            'wte': wte,
            'lm_head': lm_head,
            'transformer_matrices': transformer_matrices,
            'scalars': scalars,
            'total': total,
        }
