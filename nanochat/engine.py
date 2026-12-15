"""
Engine for efficient inference of our models.

Everything works around token sequences:
- The user can send token sequences to the engine
- The engine returns the next token

Notes:
- The engine knows nothing about tokenization, it's purely token id sequences.

The whole thing is made as efficient as possible.
"""

import torch
import torch.nn.functional as F
from collections import deque
from dataclasses import asdict, dataclass
from nanochat.assistant_response import ToolEvent
from nanochat.calculator import MAX_EXPRESSION_CHARS, use_calculator
from nanochat.common import compute_init, autodetect_device_type, COMPUTE_DTYPE
from nanochat.checkpoint_manager import load_model
from nanochat.context_policy import resolve_context_policy
from nanochat.generation_config import validate_sampling_config

_FLOAT32_INFO = torch.finfo(torch.float32)
# A gap that overflows FP32 centering cannot contribute below this
# temperature: its scaled magnitude exceeds 128 and exp(-128) is zero in FP32.
_FLOAT32_CENTERING_TEMPERATURE = _FLOAT32_INFO.max / 128

# -----------------------------------------------------------------------------
class KVCache:
    """
    KV cache shared by the attention backends.

    Each layer exposes (B, T, H, D) cache tensors to flash_attn_with_kvcache.
    The backend writes keys and values in-place. GPT advances cache_seqlens
    after the final layer.
    """

    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype):
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        # Pre-allocate cache tensors: (n_layers, B, T, H, D)
        self.k_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        self.v_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        # FlashAttention uses int32 sequence lengths.
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        # Previous token's normalized embedding for smear (set by model forward pass)
        self.prev_embedding = None

    def reset(self):
        """Reset cache to empty state."""
        self.cache_seqlens.zero_()
        self.prev_embedding = None

    def get_pos(self):
        """Get current position (assumes all batch elements at same position)."""
        return self.validate_layout()

    def validate_layout(self):
        """Validate the cache tensors and return their shared valid length."""
        if self.batch_size < 1 or self.n_layers < 1 or self.max_seq_len < 0:
            raise ValueError("Invalid KV cache dimensions")
        shape = (self.n_layers, self.batch_size, self.max_seq_len, self.n_heads, self.head_dim)
        if self.k_cache.shape != shape or self.v_cache.shape != shape:
            raise ValueError("KV cache tensor shapes do not match their recorded dimensions")
        if self.k_cache.device != self.v_cache.device or self.k_cache.dtype != self.v_cache.dtype:
            raise ValueError("K and V cache device/dtype must match")
        if (self.cache_seqlens.shape != (self.batch_size,)
                or self.cache_seqlens.dtype != torch.int32
                or self.cache_seqlens.device != self.k_cache.device):
            raise ValueError("cache_seqlens must be int32 (batch_size,) on the cache device")
        pos = int(self.cache_seqlens[0].item())
        if ((self.batch_size > 1 and not bool(torch.all(self.cache_seqlens == pos)))
                or not 0 <= pos <= self.max_seq_len):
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
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def advance(self, num_tokens, *, _validated_pos=None):
        """Advance the cache position by num_tokens."""
        if _validated_pos is None:
            self.check_capacity(num_tokens)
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
        if (self.n_layers != other.n_layers or self.n_heads != other.n_heads
                or self.head_dim != other.head_dim or self.max_seq_len < other_pos):
            raise ValueError("Incompatible KV cache dimensions for prefill")
        if other.batch_size not in (1, self.batch_size):
            raise ValueError("Source batch must be one row or match destination batch")
        if (self.k_cache.device != other.k_cache.device or self.k_cache.dtype != other.k_cache.dtype):
            raise ValueError("Source and destination cache device/dtype must match")
        if other.prev_embedding is not None:
            prev = other.prev_embedding
            if (prev.ndim != 3 or prev.shape[:2] != (other.batch_size, 1)
                    or prev.device != self.k_cache.device or prev.dtype != self.k_cache.dtype):
                raise ValueError("Invalid source prev_embedding for prefill")
        self.k_cache[:, :, :other_pos, :, :] = other.k_cache[:, :, :other_pos, :, :]
        self.v_cache[:, :, :other_pos, :, :] = other.v_cache[:, :, :other_pos, :, :]
        self.cache_seqlens.fill_(other_pos)
        # Copy smear state: expand batch=1 prev_embedding to num_samples
        if other.prev_embedding is not None:
            self.prev_embedding = other.prev_embedding.expand(self.batch_size, -1, -1).clone()

# -----------------------------------------------------------------------------
@torch.inference_mode()
def sample_next_token(logits, rng, temperature=1.0, top_k=None):
    """Sample a single next token from given logits of shape (B, vocab_size). Returns (B, 1)."""
    temperature, top_k = validate_sampling_config(temperature, top_k)
    if temperature == 0.0:
        # Positive top-k never changes the greedy maximum or its lowest-ID
        # tie break. Validate logits without building and sorting candidates.
        work, _ = _validated_sampling_logits(logits)
        return work.argmax(dim=-1, keepdim=True)
    candidate_ids, candidate_logits = sampling_candidates(logits, top_k)
    scaling_logits = candidate_logits
    scaling_temperature = temperature
    if temperature < _FLOAT32_INFO.tiny or temperature > _FLOAT32_CENTERING_TEMPERATURE:
        # Very small temperatures can underflow during scaling. At very high
        # temperatures even an FP32-overflowing logit gap can have nonzero
        # probability, so promote the logits before centering.
        # MPS lacks FP64 kernels; its exceptional path computes probabilities
        # on CPU and returns them to the sampling device below.
        scaling_logits = candidate_logits.to(
            device="cpu" if candidate_logits.device.type == "mps" else candidate_logits.device,
            dtype=torch.float64,
        )
        # A CPU scalar denominator is optimized to multiplication by its
        # reciprocal on CUDA, which overflows for the smallest FP64 values.
        scaling_temperature = torch.tensor(temperature, device=scaling_logits.device, dtype=torch.float64)
    centered = (scaling_logits - scaling_logits.max(dim=-1, keepdim=True).values) / scaling_temperature
    probs = F.softmax(centered, dim=-1)
    if probs.device != candidate_ids.device:
        probs = probs.to(device=candidate_ids.device, dtype=torch.float32)
    choice = torch.multinomial(probs, num_samples=1, generator=rng)
    return candidate_ids.gather(1, choice)


def _validated_sampling_logits(logits):
    """Share finite-logit admission between greedy and stochastic sampling."""
    if logits.ndim != 2 or not logits.is_floating_point() or not logits.shape[0] or not logits.shape[1]:
        raise ValueError("logits must be a non-empty floating BxV tensor")
    work = logits.float()
    invalid = torch.isnan(work) | torch.isposinf(work)
    if invalid.any():
        rows = torch.nonzero(invalid.any(dim=-1), as_tuple=False).flatten().tolist()
        raise ValueError(f"logits contain NaN or positive infinity in rows {rows}")
    finite = torch.isfinite(work)
    if (~finite.any(dim=-1)).any():
        rows = torch.nonzero(~finite.any(dim=-1), as_tuple=False).flatten().tolist()
        raise ValueError(f"all logits are masked in rows {rows}")
    return work, finite


def sampling_candidates(logits, top_k=None):
    """Return at most K finite candidates, resolving all cutoff ties by token ID.

    Candidate columns are ordered by token ID. If a row has fewer than K finite
    tokens, trailing columns have -inf logits and zero sampling probability.
    ``top_k=0`` and ``None`` both mean the full finite vocabulary.
    """
    _, top_k = validate_sampling_config(1.0, top_k)
    work, finite = _validated_sampling_logits(logits)
    batch, vocab = work.shape
    token_ids = torch.arange(vocab, device=work.device).expand(batch, -1)
    if not top_k or top_k >= vocab:
        return token_ids, work

    k = top_k
    cutoff = torch.topk(work, k, dim=-1).values[:, -1:]
    above = (work > cutoff) & finite
    tied = (work == cutoff) & finite
    tie_slots = (k - above.sum(dim=-1, keepdim=True)).clamp_min(0)
    chosen = above | (tied & (tied.cumsum(dim=-1) <= tie_slots))
    # Unique rank scores put selected IDs in ascending order on both CPU and
    # CUDA. Zero-score padding only occurs when a row has fewer than K finite
    # logits and is masked out before softmax.
    rank = torch.where(chosen, vocab - token_ids, 0)
    scores, ids = torch.topk(rank, k, dim=-1)
    values = torch.where(scores > 0, work.gather(1, ids), -torch.inf)
    return ids, values

# -----------------------------------------------------------------------------

class RowState:
    # Per-row state tracking during generation
    def __init__(self, current_tokens=None):
        self.current_tokens = current_tokens or [] # Current token sequence for this row
        self.forced_tokens = deque() # Queue of tokens to force inject
        self.in_python_block = False # Whether we are inside a python block
        self.python_expr_tokens = []
        self.tool_call_id = -1
        self.tool_error = None
        self.pending_tool_result = None
        self.completed = False # Whether this row has completed generation
        self.generated_count = 0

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

class Engine:

    def __init__(self, model, tokenizer, context_policy=None):
        self.model = model
        self.tokenizer = tokenizer # needed for tool use
        self.context_policy = context_policy or getattr(model, "context_policy", None) or resolve_context_policy(model.config)

    @torch.inference_mode()
    def generate_steps(self, tokens, num_samples=1, max_tokens=None, temperature=1.0,
                       top_k=None, seed=42, *, prefill_observer=None,
                       phase_observer=None, stop_on_terminal=True, enable_tools=True):
        """Generate structured steps from one prompt and ``num_samples`` candidates.

        ``stop_on_terminal=False, enable_tools=False`` is a synthetic fixed-step
        benchmark mode. It must not be used to report user-visible throughput.
        The optional observer wraps exactly the prompt forward and returns logits.
        """
        if not isinstance(tokens, list) or not tokens or any(isinstance(t, bool) or not isinstance(t, int) for t in tokens):
            raise ValueError("tokens must be a non-empty list of integers")
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0):
            raise ValueError("max_tokens must be a non-negative integer or None")
        temperature, top_k = validate_sampling_config(temperature, top_k)
        if prefill_observer is not None and not callable(prefill_observer):
            raise TypeError("prefill_observer must be callable")
        if phase_observer is not None and not callable(phase_observer):
            raise TypeError("phase_observer must be callable")
        if not isinstance(stop_on_terminal, bool) or not isinstance(enable_tools, bool):
            raise TypeError("stop_on_terminal and enable_tools must be bool")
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
        get_special = lambda s: self.tokenizer.encode_special(s)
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
        kv_model_kwargs = {"num_heads": m.n_kv_head, "head_dim": m.n_embd // m.n_head, "num_layers": m.n_layer}
        kv_cache_prefill = KVCache(
            batch_size=1,
            seq_len=len(tokens) + max_tokens - 1 if num_samples == 1 else len(tokens),
            device=device,
            dtype=dtype,
            **kv_model_kwargs,
        )
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        prefill_calls = 0

        def forward_prefill():
            nonlocal prefill_calls
            if prefill_calls:
                raise RuntimeError("prefill_observer may run the prompt forward only once")
            prefill_calls += 1
            return self.model.forward(ids, kv_cache=kv_cache_prefill, logits_mode="last")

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
        row_states = [RowState(tokens.copy()) for _ in range(num_samples)]
        first_iteration = True
        while any(not state.completed for state in row_states):
            active_mask = [not state.completed for state in row_states]
            sample_rows = [i for i, state in enumerate(row_states)
                           if active_mask[i] and not (enable_tools and state.forced_tokens)]
            sampled_tokens = {}
            samples = None
            if sample_rows:
                sample_logits = logits if len(sample_rows) == num_samples else logits[sample_rows]
                sample = lambda: sample_next_token(sample_logits, rng, temperature, top_k)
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
                state.current_tokens.append(next_token)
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
            logits = self.model.forward(ids, kv_cache=kv_cache_decode, logits_mode="last")[:, -1, :]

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
    import time
    parser = argparse.ArgumentParser(description="Compare the reference and Engine generation paths")
    parser.add_argument("--allow-unverified-tokenizer", action="store_true",
                        help="Use the original global tokenizer for a legacy checkpoint without a fingerprint")
    args = parser.parse_args()
    # init compute
    device_type = autodetect_device_type()
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    # load the model and tokenizer
    model, tokenizer, meta = load_model(
        "base", device, phase="eval", allow_unverified_tokenizer=args.allow_unverified_tokenizer,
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
    stream = engine.generate_steps(prompt_tokens, num_samples=1, **kwargs) # note: runs in fp32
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
    for i in range(len(reference_ids)):
        if reference_ids[i] != generated_tokens[i]:
            print(f"Mismatch at {i}: {reference_ids[i]} != {generated_tokens[i]}")
            break
    print(f"Match: {reference_ids == generated_tokens}")
