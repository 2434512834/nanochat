"""根据 token ID 序列执行批量生成和采样。

Engine 接收已分词的输入，维护每个请求的生成状态，并逐步返回新 token。
KVCache 保存注意力层的历史状态，以便推理时复用已有计算。
"""

import torch
import torch.nn.functional as F
from collections import Counter, OrderedDict, deque
from threading import RLock
from dataclasses import asdict, dataclass
from nanochat.assistant_response import ToolEvent
from nanochat.calculator import MAX_EXPRESSION_CHARS, use_calculator
from nanochat.common import compute_init, autodetect_device_type, COMPUTE_DTYPE
from nanochat.context_policy import resolve_context_policy
from nanochat.control import validate_request_level
from nanochat.generation_config import validate_prompt_tokens
from nanochat.generation_config import validate_sampling_config

# -----------------------------------------------------------------------------
class KVCache:
    """
    KV cache shared by the attention backends.

    Each layer exposes (B, T, H, D) cache tensors to flash_attn_with_kvcache.
    The backend writes keys and values in-place. GPT advances cache_seqlens
    after the final layer.
    """

    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype, *,
                 latent=False, kv_layers=None, single_kv_head=False, qsa_paged_cache=False):
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        # Pre-allocate cache tensors: (n_layers, B, T, H, D)
        self.latent = latent
        # CSA2 and SparseMQA share one physical head across all query heads.
        # Keep n_heads as the logical model dimension for compatibility checks.
        if type(single_kv_head) is not bool or (latent and single_kv_head):
            raise ValueError("Single-head KV storage requires a non-latent cache")
        self.single_kv_head = single_kv_head
        self.kv_layers = tuple(range(num_layers) if kv_layers is None else kv_layers)
        if tuple(sorted(set(self.kv_layers))) != self.kv_layers or any(
                i < 0 or i >= num_layers for i in self.kv_layers):
            raise ValueError("Invalid KV layer selection")
        self.layer_slots = {layer: slot for slot, layer in enumerate(self.kv_layers)}
        if type(qsa_paged_cache) is not bool or (qsa_paged_cache and (latent or single_kv_head)):
            raise ValueError("QSA pages require non-latent KV storage")
        self.qsa_paged_cache = qsa_paged_cache
        if qsa_paged_cache:
            from nanochat.attention.qsa_cache import QSAPages
            self.qsa_pages = QSAPages(device, seq_len)
            key_shape, value_shape = self._shapes(self.qsa_pages.capacity)
        else:
            key_shape, value_shape = self._shapes()
        self.k_cache = torch.zeros(key_shape, device=device, dtype=dtype)
        self.v_cache = torch.zeros(value_shape, device=device, dtype=dtype)
        # FlashAttention uses int32 sequence lengths.
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        # Previous token's normalized embedding for smear (set by model forward pass)
        self.prev_embedding = None
        self.prev_token = None
        self.state_owner = None
        self.control_level = None
        self.hybrid = {}
        self.pending_hybrid = {}

    def reset(self):
        """Reset cache to empty state."""
        if self.qsa_paged_cache:
            self.qsa_pages.reset()
        self.cache_seqlens.zero_()
        self.prev_embedding = None
        self.prev_token = None
        self.state_owner = None
        self.control_level = None
        self.hybrid.clear()
        self.pending_hybrid.clear()

    def get_pos(self):
        """Get current position (assumes all batch elements at same position)."""
        return self.validate_layout()

    def _shapes(self, capacity=None):
        base = (len(self.kv_layers), self.batch_size, self.max_seq_len if capacity is None else capacity)
        if self.latent:
            return (*base, 1, self.n_heads * self.head_dim // 4), (*base, 1, 2 * max(1, self.head_dim // 4))
        return (base + (1 if self.single_kv_head else self.n_heads, self.head_dim),) * 2

    def reserve_qsa(self, pos, end):
        """Reserve up to end using the caller's validated prefix length pos."""
        if self.qsa_pages.capacity and end > self.qsa_pages.capacity and pos != self.validate_layout():
            raise ValueError("QSA page migration requires the committed prefix length")
        self.qsa_pages.reserve(self, pos, end)

    def append_qsa_index(self, layer_idx, keys, new):
        return self.qsa_pages.append_index(layer_idx, keys, new)

    def qsa_memory_bytes(self):
        from nanochat.attention.qsa_cache import qsa_memory_bytes
        return qsa_memory_bytes(self)

    def _read_position(self):
        if self.batch_size == 1:
            return self.cache_seqlens.item()
        positions = self.cache_seqlens.tolist()
        if positions.count(positions[0]) != self.batch_size:
            raise ValueError("KV cache positions must be equal and within capacity")
        return positions[0]

    def validate_layout(self):
        """Validate the cache tensors and return their shared valid length."""
        if self.batch_size < 1 or self.n_layers < 1 or self.max_seq_len < 0:
            raise ValueError("Invalid KV cache dimensions")
        if self.qsa_paged_cache:
            self.qsa_pages.check_stream()
            expected = self._shapes(self.qsa_pages.capacity)
        else:
            expected = self._shapes()
        if (self.k_cache.shape, self.v_cache.shape) != expected:
            raise ValueError("KV cache tensor shapes do not match their recorded dimensions")
        if self.k_cache.device != self.v_cache.device or self.k_cache.dtype != self.v_cache.dtype:
            raise ValueError("K and V cache device/dtype must match")
        if (self.cache_seqlens.shape != (self.batch_size,)
                or self.cache_seqlens.dtype != torch.int32
                or self.cache_seqlens.device != self.k_cache.device):
            raise ValueError("cache_seqlens must be int32 (batch_size,) on the cache device")
        # Read the positions once. Comparing on CUDA after reading row 0
        # would require a second host wait for every batched forward.
        pos = self._read_position()
        if not 0 <= pos <= self.max_seq_len or (self.qsa_paged_cache and pos > self.qsa_pages.capacity):
            raise ValueError("KV cache positions must be equal and within capacity")
        return pos

    def check_capacity(self, num_tokens):
        if isinstance(num_tokens, bool) or not isinstance(num_tokens, int) or num_tokens < 0:
            raise ValueError("num_tokens must be a non-negative integer")
        pos = self.validate_layout()
        if pos + num_tokens > self.max_seq_len:
            raise ValueError(f"KV cache capacity exceeded: pos={pos}, new={num_tokens}, capacity={self.max_seq_len}")
        return pos

    def get_layer_cache(self, layer_idx):
        """Return (k_cache, v_cache) views for a specific layer."""
        slot = self.layer_slots[layer_idx]
        return self.k_cache[slot], self.v_cache[slot]

    def advance(self, num_tokens, *, _validated_pos=None):
        """Advance the cache position by num_tokens."""
        if _validated_pos is None:
            _validated_pos = self.check_capacity(num_tokens)
        else:
            # GPT validated the device positions once before any layer wrote.
            # All layers share this position until the final layer advances it.
            if (isinstance(num_tokens, bool) or not isinstance(num_tokens, int)
                    or num_tokens < 0):
                raise ValueError("num_tokens must be a non-negative integer")
            if (isinstance(_validated_pos, bool) or not isinstance(_validated_pos, int)
                    or not 0 <= _validated_pos <= self.max_seq_len
                    or _validated_pos + num_tokens > self.max_seq_len):
                raise ValueError("Validated KV cache position exceeds capacity")
        if self.qsa_paged_cache and _validated_pos + num_tokens > self.qsa_pages.capacity:
            raise ValueError("Cannot advance beyond allocated QSA pages")
        self.cache_seqlens += num_tokens

    def prefill(self, other):
        """
        Copy cached KV from another cache into this one.
        Used when we do batch=1 prefill and then want to generate multiple samples in parallel.
        """
        if not isinstance(other, KVCache):
            raise TypeError("prefill source must be a KVCache")
        if self.validate_layout() != 0 or self.prev_embedding is not None:
            raise ValueError("Cannot prefill a non-empty KV cache")
        other_pos = other.validate_layout()
        if (self.kv_layers != other.kv_layers or self.latent != other.latent or self.single_kv_head != other.single_kv_head
                or self.n_layers != other.n_layers or self.n_heads != other.n_heads
                or self.head_dim != other.head_dim or self.max_seq_len < other_pos):
            raise ValueError("Incompatible KV cache dimensions for prefill")
        if other.batch_size not in (1, self.batch_size):
            raise ValueError("Source batch must be one row or match destination batch")
        if (self.k_cache.device != other.k_cache.device or self.k_cache.dtype != other.k_cache.dtype):
            raise ValueError("Source and destination cache device/dtype must match")
        state = self._copy_prefix_state(other)
        if self.qsa_paged_cache:
            self.reserve_qsa(0, other_pos)
        self.k_cache[:, :, :other_pos, :, :] = other.k_cache[:, :, :other_pos, :, :]
        self.v_cache[:, :, :other_pos, :, :] = other.v_cache[:, :, :other_pos, :, :]
        self.cache_seqlens.fill_(other_pos)
        self.state_owner = other.state_owner
        self.control_level = other.control_level
        self.hybrid, self.prev_token, self.prev_embedding = state

    def _copy_prefix_state(self, other):
        """Stage auxiliary tensors before touching the destination so OOM is retryable."""
        if other.prev_embedding is not None:
            prev = other.prev_embedding
            dtype = getattr(self, "compute_dtype", self.k_cache.dtype)
            if (prev.ndim != 3 or prev.shape[:2] != (other.batch_size, 1)
                    or prev.device != self.k_cache.device or prev.dtype != dtype):
                raise ValueError("Invalid source prev_embedding for prefill")
        if other.prev_token is not None and (other.prev_token.shape != (other.batch_size, 1)
                                             or other.prev_token.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Invalid source prev_token for prefill")

        def copy_rows(item):
            # Only a single-row source can be broadcast to multiple requests.
            if not item.ndim or item.size(0) != other.batch_size or item.device != self.k_cache.device:
                raise ValueError("Invalid source state batch or device for prefill")
            return item.expand(self.batch_size, *item.shape[1:]).clone()

        hybrid = {layer: tuple(copy_rows(item) for item in state) for layer, state in other.hybrid.items()}
        prev_token = None if other.prev_token is None else copy_rows(other.prev_token)
        prev_embedding = None if other.prev_embedding is None else copy_rows(other.prev_embedding)
        return hybrid, prev_token, prev_embedding

# -----------------------------------------------------------------------------
def validate_repetition_penalty(repetition_penalty):
    if (type(repetition_penalty) not in (float, int) or not 0 < repetition_penalty <= torch.finfo(torch.float32).max
            or repetition_penalty < torch.finfo(torch.float32).tiny):
        raise ValueError("repetition_penalty must be a positive, finite normal FP32 value")
    return float(repetition_penalty)


def validate_top_p(top_p):
    if type(top_p) not in (float, int) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    return float(top_p)


@torch.inference_mode()
def sample_next_token(logits, rng, temperature=1.0, top_k=None, *, top_p=1.0):
    """Sample a single next token from given logits of shape (B, vocab_size). Returns (B, 1)."""
    temperature, top_k = validate_sampling_config(temperature, top_k)
    return _sample_next_token(logits, rng, temperature, top_k, top_p=validate_top_p(top_p))


def _sample_next_token(logits, rng, temperature, top_k, *, top_p=1.0, observer=None, rows=None, min_p=0., distribution=None):
    """Sample with settings already checked at the generation boundary."""
    if logits.ndim != 2 or not logits.is_floating_point() or not logits.shape[0] or not logits.shape[1]:
        raise ValueError("logits must be a non-empty floating BxV tensor")
    work = logits.float()
    # A row maximum propagates NaN and +inf, and is -inf only for a fully masked row.
    peak, greedy = work.max(dim=-1, keepdim=True)
    invalid = ~torch.isfinite(peak.squeeze(1))
    if invalid.any():
        rows = invalid.nonzero().flatten().tolist()
        raise ValueError(f"NaN, positive infinity or fully masked logits in rows {rows}")
    if temperature == 0:
        if distribution is not None:
            distribution(torch.zeros_like(work).scatter_(1, greedy, 1.))
        return greedy
    if top_k and top_k < work.size(1):
        # Keep cutoff ties in vocabulary order so sampled indices are token IDs.
        cutoff = work.topk(top_k, dim=-1).values[:, -1:]
        work = work.masked_fill(work < cutoff, -torch.inf)
    # At extreme temperatures even differences beyond FP32 range can
    # carry probability. Halve both operands before subtracting.
    if temperature > 1e35:
        work, peak, temperature = work * 0.5, peak * 0.5, temperature * 0.5
    probs = F.softmax((work - peak) / temperature, dim=-1)
    if min_p:
        probs.masked_fill_(probs < min_p * probs.amax(-1, keepdim=True), 0.)
        probs.div_(probs.sum(-1, keepdim=True))
    if top_p < 1:
        # Smallest prefix reaching the threshold. Stable order breaks exact
        # probability ties by token ID. Restore vocabulary order before sampling.
        ordered, indices = probs.sort(dim=-1, descending=True, stable=True)
        cumulative = ordered.cumsum(dim=-1, dtype=torch.float64)
        discard = cumulative[:, :-1] >= top_p * cumulative[:, -1:]
        ordered[:, 1:].masked_fill_(discard, 0.)
        probs = torch.zeros_like(probs).scatter_(1, indices, ordered)
        probs.div_(probs.sum(dim=-1, keepdim=True))
    if distribution is not None:
        distribution(probs)
    samples = torch.multinomial(probs, num_samples=1, generator=rng)
    if observer is not None:
        observer(tuple(rows), probs.gather(1, samples).squeeze(1).log())
    return samples

# -----------------------------------------------------------------------------

class RowState:
    # Per-row state tracking during generation
    def __init__(self, current_tokens=None):
        self._prompt = tuple(current_tokens or ())
        self._generated = []
        self.forced_tokens = deque() # Queue of tokens to force inject
        self.in_python_block = False # Whether we are inside a python block
        self.python_expr_tokens = []
        self.tool_call_id = -1
        self.tool_error = None
        self.pending_tool_result = None
        self.completed = False # Whether this row has completed generation
        self.generated_count = 0

    @property
    def current_tokens(self):
        """Materialize a history snapshot only when requested for diagnostics."""
        return [*self._prompt, *self._generated]

    def tool_event(self, status, complete, *, result_tokens=(), reason=None):
        return ToolEvent(self.tool_call_id, self.generated_count - 1, status, complete,
                         tuple(self.python_expr_tokens), tuple(result_tokens), reason)


def _advance_calculator(state, token, *, is_forced, finish_reason, control_ids, tokenizer, max_tokens):
    """Run the calculator protocol and report the outcome after actual injection."""
    python_start, python_end, output_start, output_end = control_ids
    if is_forced:
        if state.pending_tool_result is None:
            return None
        if token == output_end and not state.forced_tokens:
            result = state.pending_tool_result
            state.pending_tool_result = None
            return state.tool_event("success", True, result_tokens=result)
        if finish_reason is not None:
            state.pending_tool_result = None
            return state.tool_event("incomplete", False, reason="result_not_fully_injected")
        return None

    if token == python_start:
        if state.in_python_block:
            state.tool_error = "nested_tool_call"
        else:
            state.in_python_block = True
            state.tool_call_id += 1
            state.python_expr_tokens = []
            state.tool_error = None
    elif token == python_end and state.in_python_block:
        state.in_python_block = False
        if state.tool_error or not state.python_expr_tokens:
            return state.tool_event("error", True, reason=state.tool_error or "empty_expression")
        if finish_reason is not None:
            return state.tool_event("budget_exceeded", False, reason="no_result_budget")
        result = use_calculator(tokenizer.decode(state.python_expr_tokens))
        if result is None:
            return state.tool_event("error", True, reason="calculator_rejected_expression")
        result_tokens = tokenizer.encode(str(result))
        framed = [output_start, *result_tokens, output_end]
        if len(framed) > max_tokens - state.generated_count:
            return state.tool_event("budget_exceeded", False, reason="result_does_not_fit")
        state.pending_tool_result = result_tokens
        state.forced_tokens.extend(framed)
    elif state.in_python_block and state.tool_error is None and finish_reason not in ("eos", "bos"):
        if len(state.python_expr_tokens) >= MAX_EXPRESSION_CHARS:
            state.tool_error = "expression_too_long"
        elif token in (output_start, output_end):
            state.tool_error = "invalid_tool_marker"
        else:
            state.python_expr_tokens.append(token)

    if finish_reason is not None and state.in_python_block:
        state.in_python_block = False
        return state.tool_event("incomplete", False, reason="generation_ended_inside_call")
    return None


@dataclass(frozen=True)
class GenerationStep:
    """One generation step; only rows marked active_mask contain valid output."""

    token_ids: list[int]
    token_masks: list[int]
    active_mask: list[bool]
    next_active: list[bool]
    finish_reason: list[str | None]
    generated_count: list[int]
    # When present, each slot corresponds to the same candidate as token_ids.
    tool_events: tuple[ToolEvent | None, ...] = ()

class _PrefixCache:
    """Engine-local LRU. Snapshots never participate directly in decode."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.lock = RLock()
        self.entries = OrderedDict()
        self.used = 0
        self.revision = None
        self.hits = self.misses = self.reused_tokens = 0
        self.longest_reuse = self.evictions = self.snapshot_bytes_written = 0
        self.miss_reasons = Counter()
        self.save_skips = Counter()

    def stats(self):
        with self.lock:
            requests = self.hits + self.misses
            return dict(requests=requests, hits=self.hits, misses=self.misses,
                        hit_rate=self.hits / requests if requests else None,
                        reused_tokens=self.reused_tokens,
                        average_hit_tokens=self.reused_tokens / self.hits if self.hits else None,
                        longest_reuse=self.longest_reuse, entries=len(self.entries),
                        capacity_bytes=self.capacity, used_bytes=self.used,
                        utilization=self.used / self.capacity, evictions=self.evictions,
                        snapshot_bytes_written=self.snapshot_bytes_written,
                        miss_reasons=dict(self.miss_reasons), save_skips=dict(self.save_skips))

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.used = 0
            self.revision = None

    def restore(self, model, scope, tokens, dest):
        device = dest.k_cache.device
        # Keep snapshots on their creating stream so eviction cannot race GPU reads.
        stream = torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None
        autocast = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else None
        namespace = (scope, device, dest.k_cache.dtype, stream, autocast,
                     getattr(model, "attention_backend", None), getattr(model, "compute_dtype", None))
        with self.lock:
            if model.training:
                self.clear()
                self.misses += 1
                self.miss_reasons["training"] += 1
                return None
            tensors = (*model.parameters(), *model.buffers())
            if any(t.is_inference() for t in tensors):
                # Inference tensors have no mutation counter.
                self.clear()
                self.misses += 1
                self.miss_reasons["unversioned_tensors"] += 1
                return None
            revision = (id(model), getattr(model, "_cache_owner", None), repr(model.config),
                        tuple((id(t), t._version) for t in tensors))
            changed = self.revision is not None and self.revision != revision
            if self.revision != revision:
                self.clear()
                self.revision = revision
            best = None
            length = 0
            same_namespace = False
            for key in self.entries:
                owner, prefix = key
                if owner != namespace:
                    continue
                same_namespace = True
                if length < len(prefix) <= len(tokens) and tokens[:len(prefix)] == prefix:
                    best, length = key, len(prefix)
            if best is not None:
                dest.prefill(self.entries[best][0])
                self.entries.move_to_end(best)
                self.hits += 1
                self.reused_tokens += length
                self.longest_reuse = max(self.longest_reuse, length)
            else:
                self.misses += 1
                reason = ("revision_changed" if changed else "empty" if not self.entries else
                          "prefix_mismatch" if same_namespace else "namespace_mismatch")
                self.miss_reasons[reason] += 1
            return self.revision, namespace, length

    def save(self, revision, namespace, tokens, source):
        length = len(tokens)
        size = sum(t[:, :, :length].nbytes for t in (source.k_cache, source.v_cache))
        size += source.cache_seqlens.nbytes
        size += sum(t.nbytes for t in (source.prev_embedding, source.prev_token) if t is not None)
        size += sum(t.nbytes for state in source.hybrid.values() for t in state)
        key = (namespace, tokens)
        with self.lock:
            if revision is not self.revision:
                self.save_skips["stale_revision"] += 1
                return
            if size > self.capacity:
                self.save_skips["capacity"] += 1
                return
            if key in self.entries:
                self.save_skips["already_saved"] += 1
                return
            while self.used + size > self.capacity:
                _, (_, removed) = self.entries.popitem(last=False)
                self.used -= removed
                self.evictions += 1
            snapshot = KVCache(1, source.n_heads, length, source.head_dim, source.n_layers,
                               source.k_cache.device, source.k_cache.dtype, latent=source.latent,
                               kv_layers=source.kv_layers, single_kv_head=source.single_kv_head)
            snapshot.prefill(source)
            self.entries[key] = (snapshot, size)
            self.used += size
            self.snapshot_bytes_written += size


class Engine:

    def __init__(self, model, tokenizer, context_policy=None, *, prefix_cache_bytes=0, qsa_paged_cache=None):
        from nanochat.attention.qsa_cache import resolve_qsa_paged_cache

        if type(prefix_cache_bytes) is not int or prefix_cache_bytes < 0:
            raise ValueError("prefix_cache_bytes must be a non-negative integer")
        self.qsa_paged_cache = resolve_qsa_paged_cache(model, qsa_paged_cache)
        self.prefix_cache = _PrefixCache(prefix_cache_bytes) if prefix_cache_bytes else None
        self.model = model
        self.tokenizer = tokenizer # needed for tool use
        self.context_policy = context_policy or getattr(model, "context_policy", None) or resolve_context_policy(model.config)

    def rank_replies(self, prompt, replies, **kwargs):
        """Score explicit assistant replies including EOS, without committing to the session."""
        from nanochat.reasoning.phrases import rank_replies
        return rank_replies(self, prompt, replies, **kwargs)

    @torch.inference_mode()
    def generate_steps(self, tokens, num_samples=1, max_tokens=None, temperature=1.0,
                       top_k=None, seed=42, *, top_p=1.0, prefill_chunk_size=None, prefill_observer=None,
                       phase_observer=None, stop_on_terminal=True, enable_tools=True, pure_llm_mode=False,
                       action_logp_observer=None, cache_scope=None, prefix_length=None, speculative=False,
                       mtp_draft_cache=False, control_level=None, repetition_penalty=1.0,
                       full_prefix=False, mtp_draft_tokens=1):
        """Generate structured steps from one prompt and ``num_samples`` candidates.

        ``stop_on_terminal=False, enable_tools=False`` is a synthetic fixed-step
        benchmark mode. It must not be used to report user-visible throughput.
        prefill_chunk_size limits tokens per prompt forward. The observer wraps all chunks once.
        Supply a trusted, server-derived per-user cache_scope to opt in. Never use
        client-supplied scopes. prefix_length selects a stable shared boundary.
        Clear engine.prefix_cache before untracked weight changes (e.g. .data).
        Callers opting into mtp_draft_tokens > 1 must verify that the model
        was trained for at least that many MTP horizons.
        full_prefix uses a whole-prefix forward for each active row on each
        step, matching the single-sequence input layout of GPT.generate.
        """
        if not isinstance(tokens, list):
            raise ValueError("tokens must be a list")
        validate_prompt_tokens(tokens, getattr(self.model.config, "vocab_size", getattr(self.model, "vocab_size", None)))
        if cache_scope is not None and (type(cache_scope) is not str or not cache_scope.strip()):
            raise ValueError("cache_scope must be a non-empty string")
        validate_request_level(control_level, getattr(self.model.config, "conditional_embedding", False))
        if control_level is not None and speculative:
            raise ValueError("control_level supports standard text decoding only")
        control = {} if control_level is None else {"control_level": control_level}
        if prefix_length is not None and (type(prefix_length) is not int or not 0 < prefix_length < len(tokens)):
            raise ValueError("prefix_length must leave at least one prompt token")
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0):
            raise ValueError("max_tokens must be a non-negative integer or None")
        temperature, top_k = validate_sampling_config(temperature, top_k)
        top_p = validate_top_p(top_p)
        repetition_penalty = validate_repetition_penalty(repetition_penalty)
        if repetition_penalty != 1 and (speculative or action_logp_observer is not None):
            raise ValueError("repetition_penalty is incompatible with speculative decoding or action logp audit")
        if prefill_chunk_size is not None and (type(prefill_chunk_size) is not int or prefill_chunk_size < 1):
            raise ValueError("prefill_chunk_size must be a positive integer or None")
        if prefill_observer is not None and not callable(prefill_observer):
            raise TypeError("prefill_observer must be callable")
        if phase_observer is not None and not callable(phase_observer):
            raise TypeError("phase_observer must be callable")
        if action_logp_observer is not None and (
                not callable(action_logp_observer) or temperature != 1.0 or top_k not in (None, 0) or top_p != 1.0):
            raise ValueError("Action logp audit requires a callable and unmodified full-policy sampling")
        if not isinstance(stop_on_terminal, bool) or not isinstance(enable_tools, bool):
            raise TypeError("stop_on_terminal and enable_tools must be bool")
        if type(full_prefix) is not bool:
            raise ValueError("full_prefix must be a bool")
        if full_prefix and (speculative or mtp_draft_cache
                            or prefill_chunk_size is not None or cache_scope is not None
                            or prefix_length is not None):
            raise ValueError("full_prefix requires text generation without cache-specific options")
        if self.qsa_paged_cache and (full_prefix or speculative):
            raise ValueError("QSA Paged Cache requires ordinary cached decoding")
        if type(pure_llm_mode) is not bool:
            raise TypeError("pure_llm_mode must be bool")
        if type(mtp_draft_cache) is not bool or (mtp_draft_cache and not speculative):
            raise ValueError("mtp_draft_cache requires speculative decoding")
        if type(mtp_draft_tokens) is not int or not 1 <= mtp_draft_tokens <= 3:
            raise ValueError("mtp_draft_tokens must be between 1 and 3")
        if mtp_draft_tokens > 1 and (not speculative or mtp_draft_cache):
            raise ValueError("Multi-token MTP requires speculative decoding without draft cache")
        if pure_llm_mode:
            enable_tools = False
        if not stop_on_terminal and enable_tools:
            raise ValueError("fixed-step generation must disable tools")
        if max_tokens is None:
            max_tokens = self.context_policy.runtime_max_len - len(tokens)
            if max_tokens <= 0:
                raise ValueError("Prompt leaves no room in the default generation budget")
        self.context_policy.check_request(len(tokens), max_tokens, model=self.model)
        if max_tokens == 0:
            return
        device = self.model.get_device()
        # Allocate the KV cache in the compute dtype so it matches what the forward pass emits
        dtype = getattr(self.model, "compute_dtype", None)
        if dtype is None:
            dtype = getattr(getattr(self.model, "cos", None), "dtype", COMPUTE_DTYPE)
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)

        # Get the special tokens we need to coordinate the tool use state machine
        get_special = self.tokenizer.encode_special
        python_start = get_special("<|python_start|>")
        python_end = get_special("<|python_end|>")
        output_start = get_special("<|output_start|>")
        output_end = get_special("<|output_end|>")
        control_ids = (python_start, python_end, output_start, output_end)
        assistant_end = get_special("<|assistant_end|>") # if sampled, ends row
        bos = self.tokenizer.get_bos_token_id() # if sampled, ends row

        # Prefill a single prompt. A single candidate reuses this cache for
        # decode; multiple candidates only copy the prompt if they continue.
        m = self.model.config
        kv_model_kwargs = {"num_heads": m.n_kv_head, "head_dim": getattr(m, "attention_head_dim", m.n_embd // m.n_head), "num_layers": m.n_layer}
        if hasattr(self.model, "kv_cache_options"):
            kv_model_kwargs.update(self.model.kv_cache_options())
        else:
            if hasattr(self.model, "kv_cache_layers"):
                kv_model_kwargs["kv_layers"] = self.model.kv_cache_layers()
            if getattr(m, "use_mla", False) or getattr(m, "dsa_mla", False):
                kv_model_kwargs["latent"] = True
        if self.qsa_paged_cache:
            if self.model.training:
                raise ValueError("QSA Paged Cache requires an eval model")
            kv_model_kwargs["qsa_paged_cache"] = True
        if speculative:
            if (num_samples != 1 or temperature != 0 or enable_tools or getattr(self.model, "mtp_layer", None) is None
                    or any(arg is not None for arg in (prefill_chunk_size, prefill_observer, phase_observer,
                                                       action_logp_observer, cache_scope, prefix_length))):
                raise ValueError("Speculative decoding requires one greedy tool-free request, an MTP layer, and ordinary prefill")
            from nanochat.mtp_decode import verified_tokens
            cache = KVCache(batch_size=1, seq_len=len(tokens) + max_tokens - 1, device=device, dtype=dtype,
                            **kv_model_kwargs)
            output = verified_tokens(self.model, tokens, cache, max_tokens, cache_draft=mtp_draft_cache,
                                     draft_tokens=mtp_draft_tokens)
            for count, token in enumerate(output, 1):
                reason = None
                if stop_on_terminal and token in (assistant_end, bos):
                    reason = "eos" if token == assistant_end else "bos"
                elif count == max_tokens:
                    reason = "length"
                yield GenerationStep([token], [1], [True], [reason is None], [reason], [count])
                if reason:
                    break
            return
        kv_cache_prefill = None if full_prefix else KVCache(
            batch_size=1,
            seq_len=len(tokens) + max_tokens - 1 if num_samples == 1 else len(tokens),
            device=device,
            dtype=dtype,
            **kv_model_kwargs,
        )
        cache = self.prefix_cache
        prefix = ()
        if cache is not None and cache_scope is not None and len(tokens) > 1:
            tokens = tokens.copy()
            prefix = tuple(tokens[:prefix_length or len(tokens) - 1])
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        prefill_calls = 0

        def forward_prefill():
            nonlocal prefill_calls
            if prefill_calls:
                raise RuntimeError("prefill_observer may run the prompt forward only once")
            prefill_calls += 1
            if full_prefix:
                return self.model.forward(ids, logits_mode="last", **control)
            size = prefill_chunk_size or len(tokens)
            start = 0
            scope = cache_scope if control_level is None else (cache_scope, control_level)
            if prefix and getattr(m, "qsa_dynamic_rope", False):
                # The snapshot revision includes the identity of rotary tables.
                # Finish this request's growth before recording that revision.
                self.model.check_qsa_rotary_stream()
                self.model.grow_rotary_cache(len(tokens) + max_tokens - 1)
            restored = (observe_phase("prefix_restore", lambda: cache.restore(self.model, scope, prefix, kv_cache_prefill))
                        if prefix else None)
            if restored is not None:
                revision, namespace, start = restored
                if start < len(prefix):
                    while start < len(prefix):
                        end = min(start + size, len(prefix))
                        self.model.forward(ids[:, start:end], kv_cache=kv_cache_prefill, logits_mode="none", **control)
                        start = end
                    observe_phase("prefix_save", lambda: cache.save(revision, namespace, prefix, kv_cache_prefill))
            while start + size < len(tokens):
                self.model.forward(ids[:, start:start + size], kv_cache=kv_cache_prefill, logits_mode="none", **control)
                start += size
            return self.model.forward(ids[:, start:], kv_cache=kv_cache_prefill, logits_mode="last", **control)

        def observe_phase(name, run):
            return run() if phase_observer is None else phase_observer(name, run)

        logits = observe_phase("prefill", lambda: (
            forward_prefill() if prefill_observer is None else prefill_observer(forward_prefill)
        ))
        if prefill_calls != 1:
            raise RuntimeError("prefill_observer must run the prompt forward exactly once")
        logits = logits[:, -1, :].expand(num_samples, -1)  # (num_samples, vocab_size)
        kv_cache_decode = kv_cache_prefill if num_samples == 1 else None

        # One row state per candidate. The cache can still have fixed B while
        # completed rows are logically frozen; batch compaction is separate.
        prompt = tuple(tokens)
        row_states = [RowState(prompt) for _ in range(num_samples)]
        seen = None
        if repetition_penalty != 1:
            seen = torch.zeros_like(logits, dtype=torch.bool)
            seen[:, tokens] = True
        first_iteration = True
        while any(not state.completed for state in row_states):
            active_mask = [not state.completed for state in row_states]
            sample_rows = [i for i, state in enumerate(row_states)
                           if active_mask[i] and not (enable_tools and state.forced_tokens)]
            sampled_tokens = {}
            samples = None
            if sample_rows:
                sample_logits = logits if len(sample_rows) == num_samples else logits[sample_rows]
                if seen is not None:
                    used = seen if len(sample_rows) == num_samples else seen[sample_rows]
                    scores = sample_logits.float()
                    adjusted = torch.where(scores < 0, scores * repetition_penalty, scores / repetition_penalty)
                    sample_logits = torch.where(used, adjusted, scores)
                def sample():
                    if top_p < 1.0:
                        return _sample_next_token(sample_logits, rng, temperature, top_k, top_p=top_p)
                    if action_logp_observer is None:
                        return _sample_next_token(sample_logits, rng, temperature, top_k)
                    return _sample_next_token(sample_logits, rng, temperature, top_k,
                                              observer=action_logp_observer, rows=sample_rows)
                samples = observe_phase("first_sample", sample) if first_iteration else sample()
                sampled_tokens = dict(zip(sample_rows, samples[:, 0].tolist()))

            # A fixed B still needs valid token ids for completed rows. Their
            # values are placeholders, not generation output.
            token_column = [assistant_end] * num_samples
            token_masks = [0] * num_samples
            finish_reason = [None] * num_samples
            tool_events = [None] * num_samples if enable_tools else ()
            for i, state in enumerate(row_states):
                if not active_mask[i]:
                    continue
                is_forced = enable_tools and bool(state.forced_tokens)
                next_token = state.forced_tokens.popleft() if is_forced else sampled_tokens[i]
                token_column[i] = next_token
                token_masks[i] = 0 if is_forced else 1
                state._generated.append(next_token)
                state.generated_count += 1

                if stop_on_terminal and next_token == assistant_end:
                    finish_reason[i] = "eos"
                elif stop_on_terminal and next_token == bos:
                    finish_reason[i] = "bos"
                elif state.generated_count >= max_tokens:
                    finish_reason[i] = "length"

                if enable_tools:
                    tool_events[i] = _advance_calculator(
                        state, next_token, is_forced=is_forced, finish_reason=finish_reason[i],
                        control_ids=control_ids, tokenizer=self.tokenizer, max_tokens=max_tokens,
                    )
                if finish_reason[i] is not None:
                    state.completed = True
                    state.forced_tokens.clear()

            next_active = [not state.completed for state in row_states]
            first_iteration = False
            yield GenerationStep(
                token_column, token_masks, active_mask, next_active, finish_reason,
                [state.generated_count for state in row_states],
                tuple(tool_events) if any(tool_events) else (),
            )
            if not any(next_active):
                break

            if full_prefix:
                outputs = []
                for state in row_states:
                    if state.completed:
                        outputs.append(logits[:1])
                    else:
                        history = torch.tensor([state.current_tokens], dtype=torch.long, device=device)
                        outputs.append(self.model.forward(history, logits_mode="last", **control)[:, -1, :])
                logits = torch.cat(outputs, dim=0)
                if seen is not None:
                    next_ids = torch.tensor(token_column, dtype=torch.long, device=device).unsqueeze(1)
                    seen.scatter_(1, next_ids, True)
                continue

            # Sampling the first token changes no cache state. Only now do we
            # replicate the prompt prefix for candidates that will decode.
            if kv_cache_decode is None:
                def copy_prefill_cache():
                    cache = KVCache(
                        batch_size=num_samples,
                        seq_len=len(tokens) + max_tokens - 1,
                        device=device,
                        dtype=dtype,
                        **kv_model_kwargs,
                    )
                    cache.prefill(kv_cache_prefill)
                    return cache
                kv_cache_decode = observe_phase("cache_replication", copy_prefill_cache)
                del kv_cache_prefill
            # The common path has no forced or inactive row: keep the sampled
            # token tensor on-device instead of uploading its Python copy.
            ids = (samples if len(sample_rows) == num_samples else
                   torch.tensor(token_column, dtype=torch.long, device=device).unsqueeze(1))
            if seen is not None:
                seen.scatter_(1, ids, True)
            logits = self.model.forward(ids, kv_cache=kv_cache_decode, logits_mode="last", **control)[:, -1, :]

    def generate_batch(self, tokens, num_samples=1, *, return_metadata=False, **kwargs):
        """
        Non-streaming batch generation that just returns the final token sequences.
        Returns a list of token sequences (list of lists of ints).
        Terminal tokens (assistant_end, bos) are omitted when they end a row.
        """
        if not isinstance(return_metadata, bool):
            raise TypeError("return_metadata must be bool")
        results = [tokens.copy() for _ in range(num_samples)]
        masks = [[0] * len(tokens) for _ in range(num_samples)]
        metadata = ([dict(finish_reason=None, generated_count=0, last_token_id=None,
                          terminal_token_id=None, generated_token_ids=[], generated_sample_masks=[])
                     for _ in range(num_samples)] if return_metadata else None)
        for step in self.generate_steps(tokens, num_samples, **kwargs):
            for i, (token, mask) in enumerate(zip(step.token_ids, step.token_masks)):
                if not step.active_mask[i]:
                    continue
                if metadata is not None:
                    entry = metadata[i]
                    entry["generated_token_ids"].append(token)
                    entry["generated_sample_masks"].append(mask)
                    entry["generated_count"] = step.generated_count[i]
                    entry["last_token_id"] = token
                    if step.tool_events and step.tool_events[i] is not None:
                        entry.setdefault("tool_events", []).append(asdict(step.tool_events[i]))
                    if step.finish_reason[i] is not None:
                        entry["finish_reason"] = step.finish_reason[i]
                        if step.finish_reason[i] in ("eos", "bos"):
                            entry["terminal_token_id"] = token
                if step.finish_reason[i] in ("eos", "bos"):
                    continue
                results[i].append(token)
                masks[i].append(mask)
        return (results, masks, metadata) if return_metadata else (results, masks)


if __name__ == "__main__":
    """
    Quick inline test to make sure that the naive/slow model.generate function
    is equivalent to the faster Engine.generate_steps function here.
    """
    import argparse
    import time
    from itertools import zip_longest
    from nanochat.inference import add_inference_weight_arguments, load_inference_model, qsa_inference_overrides
    parser = argparse.ArgumentParser(description="Compare the reference and Engine generation paths")
    parser.add_argument("--model-tag", help="Select a Base checkpoint tag")
    parser.add_argument("--step", type=int, help="Select a Base checkpoint step")
    add_inference_weight_arguments(parser)
    args = parser.parse_args()
    # init compute
    device_type = autodetect_device_type()
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    # load the model and tokenizer
    model, tokenizer, meta = load_inference_model(
        "base", device, resident_weights=args.resident_weights,
        model_tag=args.model_tag, step=args.step, diagnostic_checkpoint=args.diagnostic_checkpoint,
        checkpoint_id=args.checkpoint_id,
        prepack_qkv=args.prepack_qkv,
        inference_context_len=args.inference_context_len, inference_dtype=args.inference_dtype,
        context_validation_report=args.context_validation_report,
        qsa_overrides=qsa_inference_overrides(args) or None,
    )
    bos_token_id = tokenizer.get_bos_token_id()
    # common hyperparameters
    kwargs = dict(max_tokens=64, temperature=0.0)
    # set the starting prompt
    prompt_tokens = tokenizer.encode("The chemical formula of water is", prepend=bos_token_id)
    # generate the reference sequence using the model.generate() function
    generated_tokens = []
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    synchronize()
    t0 = time.perf_counter()
    stream = model.generate(prompt_tokens, **kwargs)
    for token in stream:
        generated_tokens.append(token)
    synchronize()
    t1 = time.perf_counter()
    print(tokenizer.decode(generated_tokens))
    print(f"Reference time: {t1 - t0:.2f}s")
    reference_ids = generated_tokens
    # generate tokens with Engine
    generated_tokens = []
    engine = Engine(model, tokenizer)
    stream = engine.generate_steps(prompt_tokens, num_samples=1, stop_on_terminal=False, enable_tools=False, **kwargs)
    synchronize()
    t0 = time.perf_counter()
    for step in stream:
        if not step.active_mask[0]:
            continue
        token = step.token_ids[0] # only print out the first row
        generated_tokens.append(token)
    synchronize()
    t1 = time.perf_counter()
    print(tokenizer.decode(generated_tokens))
    print(f"Engine time: {t1 - t0:.2f}s")
    # compare the two sequences
    for i, (expected, actual) in enumerate(zip_longest(reference_ids, generated_tokens)):
        if expected != actual:
            print(f"Mismatch at {i}: {expected} != {actual}")
            break
    print(f"Match: {reference_ids == generated_tokens}")
