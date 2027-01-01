"""Parameter, compute and KV memory estimates shared by GPT and benchmarks."""
from torch import nn


LEGACY_FLOPS_ESTIMATE = "matmul-plus-dense-window-v1"
LOGICAL_FLOPS_ESTIMATE = "logical-training-matmul-v1"
TRAINING_FLOPS_ESTIMATES = (LEGACY_FLOPS_ESTIMATE, LOGICAL_FLOPS_ESTIMATE)


def _window_key_count(left, context_len):
    """A left window counts earlier keys; the current position is also visible."""
    return context_len if left < 0 else min(context_len, left + 1)


def _causal_pairs(left, length):
    width = _window_key_count(left, length)
    return width * (width + 1) // 2 + (length - width) * width


def lm_head_projection_positions(input_positions, supervised_positions, capacity=None):
    """Count the positions projected by the fixed-capacity SFT loss."""
    if (type(input_positions) is not int or input_positions < 1 or
            type(supervised_positions) is not int or not 0 <= supervised_positions <= input_positions):
        raise ValueError("Invalid input or supervised position count")
    if capacity is not None and (type(capacity) is not int or capacity < 0):
        raise ValueError("Invalid sparse LM Head capacity")
    if capacity and supervised_positions <= capacity < input_positions:
        return capacity
    return input_positions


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

    def compute_estimate_report(self, context_len=None, *, decode=False, formula=LEGACY_FLOPS_ESTIMATE,
                                batch_size=1, document_lengths=None, lm_head_positions=None,
                                supervised_positions=None, mtp_depth=0, mtp_document_lengths=None):
        """Describe comparable components without assigning fake costs to hybrid kernels."""
        from nanochat.attention.dense import CausalSelfAttention
        from nanochat.attention.gdn import GatedDeltaNet
        from nanochat.attention.dsa import DeepSeekSparseAttention
        from nanochat.attention.qsa import QwenSparseAttention

        length = self.config.sequence_len if context_len is None else context_len
        if type(length) is not int or length < 1 or (not decode and length > self.config.sequence_len):
            raise ValueError("Invalid context length for FLOPs reporting")
        if formula == LOGICAL_FLOPS_ESTIMATE and not decode:
            return self._logical_training_report(length, batch_size, document_lengths, lm_head_positions,
                                                 supervised_positions, mtp_depth, mtp_document_lengths)
        if (formula != LEGACY_FLOPS_ESTIMATE or batch_size != 1 or document_lengths is not None
                or lm_head_positions is not None or supervised_positions is not None
                or mtp_depth or mtp_document_lengths is not None):
            raise ValueError("Batch and execution inputs require the logical training FLOPs formula")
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

    def _logical_training_report(self, length, batch_size, documents, projected, supervised, mtp_depth, mtp_documents):
        """Integer FLOPs for logical dot products across the input batch."""
        from nanochat.attention.dense import CausalSelfAttention
        from nanochat.attention.dsa import DeepSeekSparseAttention
        from nanochat.attention.gated import GatedSelfAttention
        from nanochat.attention.gdn import GatedDeltaNet
        from nanochat.attention.mla import MultiHeadLatentAttention
        from nanochat.attention.qsa import QwenSparseAttention
        from nanochat.training_routes.experts import SparseExperts

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if type(mtp_depth) is not int or not 0 <= mtp_depth < length or (mtp_depth and self.mtp_layer is None):
            raise ValueError("MTP depth must fit the sequence and use a model with an auxiliary decoder")
        if not mtp_depth and mtp_documents is not None:
            raise ValueError("MTP document lengths require a positive MTP depth")
        positions = batch_size * length
        projected = positions if projected is None else projected
        if (type(projected) is not int or not 0 <= projected <= positions or
                (supervised is not None and (type(supervised) is not int or not 0 <= supervised <= projected))):
            raise ValueError("Invalid LM Head projection or supervision counts")
        if mtp_depth and projected != positions:
            raise ValueError("MTP training requires full LM Head projection")

        def segments(rows):
            if rows is None:
                return None
            if (len(rows) != batch_size or any(
                    not row or any(type(size) is not int or size < 1 for size in row) or sum(row) != length
                    for row in rows)):
                raise ValueError("Document segments must partition every batch row")
            return rows

        documents = segments(documents)
        mtp_documents = segments(mtp_documents) if mtp_documents is not None else documents

        def pairs(window, size, rows):
            if rows is None:
                return batch_size * _causal_pairs(window, size)
            total = 0
            for row in rows:
                remaining = size
                for segment in row:
                    used = min(remaining, segment)
                    if not used:
                        break
                    total += _causal_pairs(window, used)
                    remaining -= used
            return total

        def projection(module):
            return 0 if module is None else 6 * positions * self._linear_matmul_params(module)

        breakdown = dict.fromkeys(("attention_projections", "attention_products", "dense_ffn", "router_projection",
                                   "routed_experts", "shared_experts", "expert_adapters", "other_projections",
                                   "lm_head", "mtp_projections", "mtp_attention_products", "mtp_lm_head"), 0)
        layers, unestimated = [], []
        for index, (block, (window, right)) in enumerate(zip(self.transformer.h, self.window_sizes, strict=True)):
            attention, mlp = block.attn, block.mlp
            row = dict(layer=index, kind=type(attention).__name__, pairs=None, unestimated=[])
            if right == 0 and type(attention) in (CausalSelfAttention, GatedSelfAttention, MultiHeadLatentAttention):
                row["pairs"] = pairs(window, length, documents)
                row["projection_flops"] = projection(attention)
                row["attention_flops"] = 12 * attention.n_head * attention.head_dim * row["pairs"]
                breakdown["attention_projections"] += row["projection_flops"]
                breakdown["attention_products"] += row["attention_flops"]
            elif isinstance(attention, (DeepSeekSparseAttention, QwenSparseAttention)):
                row["selection_budget"] = getattr(attention, "top_k", getattr(attention, "budget", None))
                row["unestimated"] = ["attention_projections", "index_scoring", "selection", "sparse_aggregation"]
            elif isinstance(attention, GatedDeltaNet):
                row["unestimated"] = ["attention_projections", "recurrent_state_update"]
            else:
                row["unestimated"] = ["attention_projections", "attention_kernel"]
            if isinstance(mlp, SparseExperts):
                breakdown["router_projection"] += projection(mlp.router)
                breakdown["routed_experts"] += mlp.k * projection(mlp.experts[0])
                breakdown["shared_experts"] += projection(mlp.shared) + projection(mlp.shared_gate)
                breakdown["expert_adapters"] += projection(mlp.down) + projection(mlp.up)
                row["routed_experts"] = dict(active=mlp.k, global_count=mlp.total_experts,
                                             resident_count=len(mlp.experts))
            else:
                breakdown["dense_ffn"] += projection(mlp)
            if block.ple is not None:
                row["unestimated"].append("per_layer_embedding")
            unestimated.extend(f"layer {index}: {name}" for name in row["unestimated"])
            layers.append(row)
        if self.residual_path is not None or self.stream_readout is not None:
            unestimated.append("residual_stream_mixing")
        if self.config.text_profile not in ("plain", "qwen4", "minimind3"):
            breakdown["other_projections"] = 6 * batch_size * (length - 1) * self._linear_matmul_params(self.smear_gate)

        head_width = self.lm_head.out_features
        head_flops = 6 * self.lm_head.in_features * head_width
        breakdown["lm_head"] = head_flops * projected
        if mtp_depth:
            auxiliary_positions = batch_size * sum(length - offset for offset in range(1, mtp_depth + 1))
            breakdown["mtp_projections"] = 6 * self._linear_matmul_params(self.mtp_layer) * auxiliary_positions
            breakdown["mtp_attention_products"] = 12 * self.config.n_embd * sum(
                pairs(-1, length - offset, mtp_documents) for offset in range(1, mtp_depth + 1)
            )
            breakdown["mtp_lm_head"] = head_flops * auxiliary_positions
        known = sum(breakdown.values())
        return dict(formula=LOGICAL_FLOPS_ESTIMATE, scope="logical_matmuls_forward_and_backward", phase="train",
                    context_len=length, batch_size=batch_size, input_positions=positions,
                    lm_head_positions=projected, supervised_positions=supervised, mtp_depth=mtp_depth,
                    vocabulary_size=self.config.vocab_size, projection_width=head_width,
                    document_mask=documents is not None, mtp_document_mask=mtp_documents is not None,
                    legacy_formula=LEGACY_FLOPS_ESTIMATE, legacy_flops=self.estimate_flops(sequence_len=length) * positions,
                    breakdown=breakdown, known_flops=known, estimated_flops=None if unestimated else known,
                    covered_attention_layers=sum(layer["pairs"] is not None for layer in layers),
                    eligible_for_cross_architecture_flops_ranking=not unestimated, unestimated=unestimated,
                    excluded=["non_matmul_ops", "kernel_padding", "recomputation", "optimizer", "communication"],
                    expert_cost_scope="global_work_for_input_batch", layers=layers)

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
                   if isinstance(layer, nn.Linear))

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
            attended_tokens = _causal_pairs(window, num_tokens)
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
        scalars = 0 if self.config.text_profile in ("plain", "minimind3") else (
            self.resid_lambdas.numel() + self.x0_lambdas.numel() + self.smear_gate.weight.numel()
            + self.smear_lambda.numel() + self.backout_lambda.numel())
        if self.final_norm is not None:
            transformer_matrices += self.final_norm.weight.numel()
        total = wte + lm_head + transformer_matrices + scalars
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            'wte': wte,
            'lm_head': lm_head,
            'transformer_matrices': transformer_matrices,
            'scalars': scalars,
            'total': total,
        }
