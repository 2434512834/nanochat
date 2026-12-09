"""
Engine for efficient inference of our models.

Everything works around token sequences:
- The user can send token sequences to the engine
- The engine returns the next token

Notes:
- The engine knows nothing about tokenization, it's purely token id sequences.

The whole thing is made as efficient as possible.
"""

import math
from collections import Counter
from collections.abc import Iterable
from typing import cast

import torch
import torch.nn.functional as F

from nanochat.common import COMPUTE_DTYPE


def fit_bos_sample(tokens, context_limit, requested_tokens):
    """Fit a diagnostic sample, keeping BOS and the most recent prompt tokens."""
    if len(tokens) > context_limit:
        tokens = tokens[:1] + tokens[len(tokens) - context_limit + 1:]
    return tokens, min(requested_tokens, context_limit - len(tokens) + 1)


# -----------------------------------------------------------------------------
class KVCache:
    """
    KV Cache designed for Flash Attention 3's flash_attn_with_kvcache API.

    Key differences from FA2-style cache:
    - Tensors are (B, T, H, D) not (B, H, T, D)
    - FA3 updates the cache in-place during flash_attn_with_kvcache
    - Position tracked per batch element via cache_seqlens tensor
    """

    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype):
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        # Pre-allocate cache tensors: (n_layers, B, T, H, D)
        self._k_cache_storage = torch.zeros(
            num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype
        )
        self._v_cache_storage = torch.zeros(
            num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype
        )
        # Current sequence length per batch element (FA3 needs int32)
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        # Mirror the uniform decode position on the host. Model/cache control
        # flow can use this without forcing a GPU -> CPU scalar synchronization.
        self._host_pos = 0
        self.query_lengths = None
        self.query_lengths_tensor = None
        self.query_metadata_validated_at_update = False

    @property
    def k_cache(self):
        return self._k_cache_storage[:, : self.batch_size]

    @property
    def v_cache(self):
        return self._v_cache_storage[:, : self.batch_size]

    def reset(self):
        """Reset cache to empty state."""
        self.cache_seqlens.zero_()
        self._host_pos = 0

    def get_pos(self):
        """Get current position (assumes all batch elements at same position)."""
        return self._host_pos

    def get_layer_cache(self, layer_idx):
        """Return (k_cache, v_cache) views for a specific layer."""
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def get_page_table(self, layer_idx):
        return None

    def get_cache_position(self):
        return self.get_pos()

    def get_required_position(self, num_tokens):
        return self.get_pos() + int(num_tokens)

    def get_position_ids(self, num_tokens, device=None):
        device = self.cache_seqlens.device if device is None else device
        positions = torch.arange(
            self.get_pos(),
            self.get_pos() + int(num_tokens),
            device=device,
            dtype=torch.long,
        )
        return positions.unsqueeze(0).expand(self.batch_size, -1)

    def active_query_lengths_tensor(self, *, batch_size, padded_length, device):
        return None

    def mark_layer_written(self, layer_idx):
        return None

    def abort_append(self):
        return None

    def advance(self, num_tokens):
        """Advance the cache position by num_tokens."""
        self.cache_seqlens += num_tokens
        self._host_pos += int(num_tokens)

    def prefill(self, other):
        """
        Copy cached KV from another cache into this one.
        Used when we do batch=1 prefill and then want to generate multiple samples in parallel.
        """
        if self.get_pos() != 0:
            raise ValueError("Cannot prefill a non-empty KV cache")
        if not (
            self.n_layers == other.n_layers
            and self.n_heads == other.n_heads
            and self.head_dim == other.head_dim
        ):
            raise ValueError("source and destination KV cache shapes are incompatible")
        if self.max_seq_len < other.max_seq_len:
            raise ValueError("destination KV cache is shorter than the source cache")
        other_pos = other.get_pos()
        self.k_cache[:, :, :other_pos, :, :] = other.k_cache[:, :, :other_pos, :, :]
        self.v_cache[:, :, :other_pos, :, :] = other.v_cache[:, :, :other_pos, :, :]
        self.cache_seqlens.fill_(other_pos)
        self._host_pos = other_pos

    def select_batch(self, row_indices):
        """Keep only selected batch rows while preserving their KV history."""
        if not row_indices:
            raise ValueError("row_indices must contain at least one row")
        if any(
            isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < self.batch_size
            for row in row_indices
        ):
            raise ValueError("row_indices contains an invalid batch row")
        if len(set(row_indices)) != len(row_indices):
            raise ValueError("row_indices must not contain duplicates")
        indices = torch.tensor(row_indices, dtype=torch.long, device=self._k_cache_storage.device)
        # Keep the original allocation and compact only the history that has
        # actually been written. The previous implementation index-selected
        # the full maximum-context tensors on every row completion, causing a
        # temporary second cache allocation proportional to max context.
        history_len = self.get_pos()
        selected_k = self.k_cache[:, :, :history_len].index_select(1, indices)
        selected_v = self.v_cache[:, :, :history_len].index_select(1, indices)
        new_batch_size = len(row_indices)
        self._k_cache_storage[:, :new_batch_size, :history_len].copy_(selected_k)
        self._v_cache_storage[:, :new_batch_size, :history_len].copy_(selected_v)
        self.cache_seqlens = self.cache_seqlens.index_select(0, indices)
        self.batch_size = new_batch_size


@torch.inference_mode()
def apply_sampling_penalties(
    logits,
    token_histories=None,
    repetition_penalty=1.0,
    presence_penalty=0.0,
    frequency_penalty=0.0,
    exempt_token_ids=None,
    token_counts=None,
):
    if token_histories is None and token_counts is None:
        return logits
    if repetition_penalty == 1.0 and presence_penalty == 0.0 and frequency_penalty == 0.0:
        return logits

    if token_counts is not None and len(token_counts) != logits.size(0):
        raise ValueError("token_counts must contain one mapping per logits row")

    logits = logits.clone()
    exempt_token_ids = set() if exempt_token_ids is None else set(exempt_token_ids)
    count_sources = token_counts if token_counts is not None else token_histories
    for row, source in enumerate(count_sources):
        if token_counts is None:
            history = source
            if not history:
                continue
            counts = Counter(int(token) for token in history if 0 <= int(token) < logits.size(-1))
        else:
            counts = source
        penalized = [
            (int(token), int(count))
            for token, count in counts.items()
            if 0 <= int(token) < logits.size(-1)
            and int(count) > 0
            and int(token) not in exempt_token_ids
        ]
        if not penalized:
            continue
        token_ids = torch.tensor(
            [token for token, _ in penalized], dtype=torch.long, device=logits.device
        )
        penalized_counts = torch.tensor(
            [count for _, count in penalized],
            dtype=logits.dtype,
            device=logits.device,
        )
        selected = logits[row].index_select(0, token_ids)
        if repetition_penalty != 1.0:
            selected = torch.where(
                selected < 0,
                selected * repetition_penalty,
                selected / repetition_penalty,
            )
        if presence_penalty != 0.0:
            selected = selected - presence_penalty
        if frequency_penalty != 0.0:
            selected = selected - frequency_penalty * penalized_counts
        logits[row].scatter_(0, token_ids, selected)
    return logits


def _validate_logits_softcap(logits_softcap):
    if logits_softcap is None:
        return 0.0
    if (
        not isinstance(logits_softcap, (int, float))
        or isinstance(logits_softcap, bool)
        or not math.isfinite(float(logits_softcap))
        or logits_softcap < 0.0
    ):
        raise ValueError("logits_softcap must be finite and non-negative")
    return float(logits_softcap)


@torch.inference_mode()
def apply_logits_softcap(logits, logits_softcap=0.0):
    cap = _validate_logits_softcap(logits_softcap)
    if cap == 0.0:
        return logits
    dtype = logits.dtype if logits.is_floating_point() else torch.get_default_dtype()
    if cap < torch.finfo(dtype).tiny:
        # Divide in units where a subnormal cap has a finite reciprocal.
        # Clamping an even smaller divisor only affects results that round to zero.
        values = logits.to(torch.float64 if dtype == torch.float64 else torch.float32)
        factor = 2.0**64
        scaled_cap = cap * factor
        divisor = max(scaled_cap, torch.finfo(values.dtype).tiny)
        bounded = (scaled_cap * torch.tanh((values * factor) / divisor) / factor).to(dtype)
    else:
        bounded = cap * torch.tanh(logits / cap)
    # A negative infinity excludes a token from sampling. tanh would turn it
    # into a finite value and give the token positive probability.
    return bounded.masked_fill_(torch.isneginf(logits), float("-inf"))


@torch.inference_mode()
def filter_logits(logits, top_k=None, top_p=1.0):
    if top_k is not None and 0 < top_k < logits.size(-1):
        values, indices = torch.topk(logits, top_k, dim=-1)
        logits = torch.full_like(logits, float("-inf")).scatter(-1, indices, values)

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_sorted = cumulative_probs >= top_p
        remove_sorted[:, 1:] = remove_sorted[:, :-1].clone()
        remove_sorted[:, 0] = False
        remove = torch.zeros_like(remove_sorted, dtype=torch.bool).scatter(
            1, sorted_indices, remove_sorted
        )
        logits = logits.masked_fill(remove, -float("inf"))
    return logits


@torch.inference_mode()
def sample_next_token(
    logits,
    rng,
    temperature=1.0,
    top_k=None,
    top_p=1.0,
    token_histories=None,
    repetition_penalty=1.0,
    presence_penalty=0.0,
    frequency_penalty=0.0,
    exempt_token_ids=None,
    token_counts=None,
    logits_softcap=0.0,
    *,
    return_logprobs=False,
):
    """Sample next tokens of shape (B, 1), optionally with log probabilities."""
    if (
        not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not math.isfinite(temperature)
        or temperature < 0.0
    ):
        raise ValueError("temperature must be finite and non-negative")
    if top_p is not None and (
        not isinstance(top_p, (int, float))
        or isinstance(top_p, bool)
        or not math.isfinite(top_p)
        or not 0.0 < top_p <= 1.0
    ):
        raise ValueError("top_p must be None or finite and in (0, 1]")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be a non-negative integer or None")
        if top_k < 0:
            raise ValueError("top_k must be a non-negative integer or None")
    if (
        not isinstance(repetition_penalty, (int, float))
        or isinstance(repetition_penalty, bool)
        or not math.isfinite(repetition_penalty)
        or repetition_penalty <= 0.0
    ):
        raise ValueError("repetition_penalty must be positive and finite")
    logits = apply_sampling_penalties(
        logits,
        token_histories=token_histories,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        exempt_token_ids=exempt_token_ids,
        token_counts=token_counts,
    )
    # Softcapping is monotone mathematically, but finite-precision saturation
    # can make distinct scores equal. Rank candidates before applying it.
    if temperature == 0.0:
        _validate_logits_softcap(logits_softcap)
        if return_logprobs:
            raise ValueError("return_logprobs requires a positive temperature")
        return torch.argmax(logits, dim=-1, keepdim=True)

    token_ids = None
    if top_k is not None and 0 < top_k < logits.size(-1):
        logits, token_ids = torch.topk(logits, top_k, dim=-1)
    logits = apply_logits_softcap(logits, logits_softcap=logits_softcap)

    # Widen reduced-precision logits and center before sharpening so the
    # maximum stays at zero instead of overflowing to +inf.
    float32 = torch.finfo(torch.float32)
    if temperature < float32.tiny or temperature > float32.max:
        logits = logits.double()
    elif logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    if temperature < 1.0:
        centered = logits - logits.amax(dim=-1, keepdim=True)
        logits = centered / temperature
        if temperature < torch.finfo(logits.dtype).tiny:
            # A subnormal divisor may overflow the reciprocal used by a kernel.
            logits = logits.masked_fill(centered == 0, 0)
    elif temperature != 1.0:
        logits = logits / temperature

    probs = F.softmax(filter_logits(logits, top_p=top_p), dim=-1)
    indices = torch.multinomial(probs, num_samples=1, generator=rng)
    tokens = indices if token_ids is None else token_ids.gather(-1, indices)
    if return_logprobs:
        # multinomial normalizes its weights, including softmax rounding.
        chosen = probs.gather(-1, indices)
        total = probs.sum(dim=-1, keepdim=True)
        return tokens, (chosen.log() - total.log()).float()
    return tokens


# -----------------------------------------------------------------------------


class RowState:
    # Per-row state tracking during generation
    def __init__(self, current_tokens=None):
        self.token_counts = Counter(() if current_tokens is None else current_tokens)
        self.completed = False  # Whether this row has completed generation
        self.completion_token = None  # Terminal token reused only as a masked stream placeholder


def _find_token_sequence(tokens, needle):
    if not needle or len(needle) > len(tokens):
        return -1
    stop = len(tokens) - len(needle) + 1
    for index in range(stop):
        if tokens[index : index + len(needle)] == needle:
            return index
    return -1


def _normalize_stop_token_ids(tokenizer, stop_token_ids):
    terminal_tokens = set(tokenizer.get_stop_token_ids())
    if stop_token_ids is None:
        return terminal_tokens

    if isinstance(stop_token_ids, bool):
        raise TypeError("stop_token_ids must be an integer, a sequence of integers, or None")

    if isinstance(stop_token_ids, int):
        stop_iter = (int(stop_token_ids),)
    elif isinstance(stop_token_ids, (list, tuple, set, frozenset)):
        stop_iter = stop_token_ids
    else:
        raise TypeError("stop_token_ids must be an integer, a sequence of integers, or None")

    vocab_size = getattr(tokenizer, "get_vocab_size", None)
    vocab_size = vocab_size() if callable(vocab_size) else None
    for token_id in stop_iter:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError("every stop token id must be an integer")
        if token_id < 0 or (isinstance(vocab_size, int) and token_id >= vocab_size):
            raise ValueError("stop token id is outside vocabulary")
        terminal_tokens.add(token_id)
    return terminal_tokens


class Engine:
    def __init__(self, model, tokenizer, *, prefill_chunk_size=0):
        self.model = model
        self.tokenizer = tokenizer
        if isinstance(prefill_chunk_size, bool) or not isinstance(prefill_chunk_size, int):
            raise TypeError("prefill_chunk_size must be a non-negative integer")
        if prefill_chunk_size < 0:
            raise ValueError("prefill_chunk_size must be a non-negative integer")
        self.prefill_chunk_size = prefill_chunk_size

    def _new_kv_cache(self, *, batch_size, seq_len, device, dtype, model_kwargs):
        return KVCache(
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
            dtype=dtype,
            **model_kwargs,
        )

    def _prefill(self, tokens, kv_cache, *, chunk_size):
        """Populate a cache in bounded chunks and project logits only once.

        Intermediate chunks request an empty logits tensor, so they update the
        transformer/KV state without materializing a T x vocab projection.
        """
        device = self.model.get_device()
        effective_chunk_size = len(tokens) if chunk_size <= 0 else chunk_size
        logits = None
        for start in range(0, len(tokens), effective_chunk_size):
            chunk = tokens[start : start + effective_chunk_size]
            is_last = start + len(chunk) == len(tokens)
            ids = torch.tensor([chunk], dtype=torch.long, device=device)
            logits = self.model.forward(
                ids,
                kv_cache=kv_cache,
                logits_to_keep=1,
                skip_logits=not is_last,
            )
        if logits is None or logits.size(1) != 1:
            raise RuntimeError("prefill did not produce exactly one final-position logit row")
        return logits[:, 0, :]

    @torch.inference_mode()
    def generate(
        self,
        tokens,
        num_samples=1,
        max_tokens=None,
        temperature=1.0,
        top_k=None,
        top_p=1.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        logits_softcap=0.0,
        stop_token_ids=None,
        seed=42,
        prefill_chunk_size=None,
        *,
        return_logprobs=False,
    ):
        """Stream fixed-width token columns after one shared prompt prefill.

        Once one row completes, later columns retain its terminal token with a
        zero mask as a shape-preserving placeholder; no new token is sampled or
        appended for that row. With return_logprobs, a third column contains
        sampled log probabilities and zeroes for placeholders.
        """
        if return_logprobs and temperature == 0.0:
            raise ValueError("return_logprobs requires a positive temperature")
        if (
            not isinstance(tokens, list)
            or not tokens
            or any(isinstance(token, bool) or not isinstance(token, int) for token in tokens)
        ):
            raise ValueError("tokens must be a non-empty list of integers")
        vocab_size = getattr(self.model.config, "vocab_size", None)
        if any(
            token < 0 or (isinstance(vocab_size, int) and token >= vocab_size) for token in tokens
        ):
            raise ValueError("tokens must be valid non-negative model vocabulary ids")
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        device = self.model.get_device()
        # Allocate the KV cache in the model's effective compute dtype so an
        # inference-only dtype override remains consistent with model outputs.
        dtype = getattr(self.model, "compute_dtype", COMPUTE_DTYPE)
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)
        if prefill_chunk_size is None:
            prefill_chunk_size = self.prefill_chunk_size
        if isinstance(prefill_chunk_size, bool) or not isinstance(prefill_chunk_size, int):
            raise TypeError("prefill_chunk_size must be a non-negative integer")
        if prefill_chunk_size < 0:
            raise ValueError("prefill_chunk_size must be a non-negative integer")

        context_limit = self.model.config.sequence_len
        if len(tokens) > context_limit:
            raise ValueError(
                f"prompt has {len(tokens)} tokens but model context is {context_limit}"
            )
        available_tokens = context_limit - len(tokens) + 1
        if max_tokens is None:
            max_tokens = available_tokens
        elif isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0:
            raise ValueError("max_tokens must be None or a non-negative integer")
        elif max_tokens > available_tokens:
            raise ValueError(
                f"prompt plus max_tokens exceeds model context: "
                f"{len(tokens)} + {max_tokens} - 1 > {context_limit}"
            )
        if max_tokens == 0:
            return
        kv_length_hint = len(tokens) + max(max_tokens - 1, 0)
        prepare_context = getattr(self.model, "prepare_context", None)
        if callable(prepare_context):
            prepare_context(kv_length_hint)

        terminal_tokens = _normalize_stop_token_ids(self.tokenizer, stop_token_ids)
        get_control_token_ids = getattr(self.tokenizer, "get_control_token_ids", None)
        penalty_exempt_tokens = (
            set(cast(Iterable[int], get_control_token_ids()))
            if callable(get_control_token_ids)
            else set(terminal_tokens)
        )

        # 1) Run a batch 1 prefill of the prompt tokens. A single sample can
        # prefill directly into its final-size decode cache and avoid a second
        # allocation plus a full prompt-KV copy.
        m = self.model.config
        kv_model_kwargs = {
            "num_heads": m.n_kv_head,
            "head_dim": m.n_embd // m.n_head,
            "num_layers": m.n_layer,
        }
        # The final sampled token is returned directly from logits and is not
        # fed back through the model, so it needs no KV slot.
        if num_samples == 1:
            kv_cache_decode = self._new_kv_cache(
                batch_size=1,
                seq_len=kv_length_hint,
                device=device,
                dtype=dtype,
                model_kwargs=kv_model_kwargs,
            )
            logits = self._prefill(tokens, kv_cache_decode, chunk_size=prefill_chunk_size)
        else:
            kv_cache_prefill = self._new_kv_cache(
                batch_size=1,
                seq_len=len(tokens),
                device=device,
                dtype=dtype,
                model_kwargs=kv_model_kwargs,
            )
            logits = self._prefill(tokens, kv_cache_prefill, chunk_size=prefill_chunk_size)
            logits = logits.expand(num_samples, -1)  # (num_samples, vocab_size)

            # 2) Replicate the prompt cache for each independently decoded row.
            kv_cache_decode = self._new_kv_cache(
                batch_size=num_samples,
                seq_len=kv_length_hint,
                device=device,
                dtype=dtype,
                model_kwargs=kv_model_kwargs,
            )
            kv_cache_decode.prefill(kv_cache_prefill)
            del kv_cache_prefill  # no need to keep this memory around

        # 3) Initialize states for each sample
        # Penalties are an output-decoding policy. Prompt/protocol tokens must
        # never contribute to repetition, presence, or frequency counts.
        row_states = [RowState() for _ in range(num_samples)]
        active_rows = list(range(num_samples))

        # 4) Main generation loop
        num_generated = 0
        while True:
            # Stop condition: we've reached max tokens
            if max_tokens is not None and num_generated >= max_tokens:
                break
            # Stop condition: all rows are completed
            if all(state.completed for state in row_states):
                break

            # Sample only rows which have not reached a terminal token. logits
            # and kv_cache_decode are compacted to this same active-row order.
            active_states = [row_states[row] for row in active_rows]
            sampled = sample_next_token(
                logits,
                rng,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                logits_softcap=logits_softcap,
                exempt_token_ids=penalty_exempt_tokens,
                token_counts=[state.token_counts for state in active_states],
                **({"return_logprobs": True} if return_logprobs else {}),
            )  # (num_active_rows, 1)
            if return_logprobs:
                next_ids, logprobs = sampled
                # Float64 preserves both token IDs and float32 logprobs in one host transfer.
                sampled_rows = torch.cat((next_ids.double(), logprobs.double()), dim=1).tolist()
                sampled_tokens = [int(token) for token, _ in sampled_rows]
                logprob_column = [0.0] * num_samples
            else:
                sampled_tokens = sampled[:, 0].tolist()

            # Preserve the public fixed-width stream shape. Rows which already
            # completed repeat their terminal token with mask=0 as a placeholder;
            # they are not sampled, appended to history, or sent through forward.
            token_column = [state.completion_token for state in row_states]
            token_masks = [0] * num_samples
            next_active_rows = []
            decode_tokens = []
            surviving_cache_rows = []
            for active_index, row in enumerate(active_rows):
                state = row_states[row]
                # Engine.generate() only emits policy samples. Decoder-injected
                # reasoning markers are handled by the explicit budget-forcing
                # API, where their masks are set to zero at the insertion site.
                token_masks[row] = 1
                next_token = sampled_tokens[active_index]
                token_column[row] = next_token
                if return_logprobs:
                    logprob_column[row] = sampled_rows[active_index][1]
                # Update the incremental sampling-penalty state.
                state.token_counts[next_token] += 1
                # Terminal ids end the row and remain visible to the streaming
                # caller. generate_batch() removes them from final results.
                if next_token in terminal_tokens:
                    state.completed = True
                    state.completion_token = next_token
                else:
                    next_active_rows.append(row)
                    decode_tokens.append(next_token)
                    surviving_cache_rows.append(active_index)
            if any(token is None for token in token_column):
                raise RuntimeError("generation row state did not produce a stream token")
            # Yield the token column
            if return_logprobs:
                yield token_column, token_masks, logprob_column
            else:
                yield token_column, token_masks
            num_generated += 1

            # The last sampled token is already the requested output. Do not
            # run an otherwise unused decode forward (or consume an extra KV
            # slot) after the global limit/all-terminal condition is reached.
            if max_tokens is not None and num_generated >= max_tokens:
                break
            if not next_active_rows:
                break

            # Remove completed cache rows before decode so terminal rows do not
            # consume another token position or participate in model compute.
            if len(next_active_rows) != len(active_rows):
                kv_cache_decode.select_batch(surviving_cache_rows)
            ids = torch.tensor(decode_tokens, dtype=torch.long, device=device).unsqueeze(1)
            logits = self.model.forward(ids, kv_cache=kv_cache_decode, logits_to_keep=1)[:, 0, :]
            active_rows = next_active_rows

    def generate_batch(
        self,
        tokens,
        num_samples=1,
        *,
        include_terminal_tokens=False,
        return_logprobs=False,
        return_terminal_token_ids=False,
        stop_token_ids=None,
        **kwargs,
    ):
        """
        Non-streaming batch generation that just returns the final token sequences.
        Returns token sequences and masks, optionally with aligned log probabilities.
        Terminal tokens are omitted by default for user-facing text. Policy
        training can request them so the sampled stop action retains its
        log-probability in the objective. Evaluation can request the stop ID
        for each row (None at the generation limit) as a separate return value.
        """
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        if not isinstance(include_terminal_tokens, bool):
            raise TypeError("include_terminal_tokens must be bool")
        if not isinstance(return_terminal_token_ids, bool):
            raise TypeError("return_terminal_token_ids must be bool")
        terminal_tokens = _normalize_stop_token_ids(self.tokenizer, stop_token_ids)
        results = [tokens.copy() for _ in range(num_samples)]
        masks = [[0] * len(tokens) for _ in range(num_samples)]
        completed = [False] * num_samples
        sampled_logprobs = [[0.0] * len(tokens) for _ in range(num_samples)] if return_logprobs else None
        terminal_token_ids = [None] * num_samples if return_terminal_token_ids else None
        for column in self.generate(
            tokens,
            num_samples,
            stop_token_ids=stop_token_ids,
            **({"return_logprobs": True} if return_logprobs else {}),
            **kwargs,
        ):
            token_column, token_masks = column[:2]
            for i, (token, mask) in enumerate(zip(token_column, token_masks, strict=False)):
                if not completed[i]:
                    if token in terminal_tokens:
                        completed[i] = True
                        if terminal_token_ids is not None:
                            terminal_token_ids[i] = token
                        if not include_terminal_tokens:
                            continue
                    results[i].append(token)
                    masks[i].append(mask)
                    if sampled_logprobs is not None:
                        sampled_logprobs[i].append(column[2][i])
            # Stop if all rows are completed
            if all(completed):
                break
        output = (results, masks)
        if sampled_logprobs is not None:
            output += (sampled_logprobs,)
        if terminal_token_ids is not None:
            output += (terminal_token_ids,)
        return output
