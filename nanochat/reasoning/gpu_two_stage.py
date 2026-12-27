"""Single-owner greedy ISN runtime. Each request owns its KV and output buffers."""

from dataclasses import dataclass
from functools import lru_cache
import math
import time

import torch

from nanochat.engine import KVCache
from nanochat.reasoning.instruction_normalization import frame


def _utf8_step(state, byte):
    # 0 = complete, 1..3 = generic continuations, 4..7 = restricted second byte.
    if state == 0:
        if byte < 128:
            return 0
        if 0xC2 <= byte <= 0xDF:
            return 1
        if 0xE0 <= byte <= 0xEF:
            return {0xE0: 4, 0xED: 5}.get(byte, 2)
        if 0xF0 <= byte <= 0xF4:
            return {0xF0: 6, 0xF4: 7}.get(byte, 3)
    elif 1 <= state <= 3 and 0x80 <= byte <= 0xBF:
        return state - 1
    elif state == 4 and 0xA0 <= byte <= 0xBF or state == 5 and 0x80 <= byte <= 0x9F:
        return 1
    elif state == 6 and 0x90 <= byte <= 0xBF or state == 7 and 0x80 <= byte <= 0x8F:
        return 2
    return 8


@lru_cache(maxsize=2)
def _token_transitions(tokenizer):
    # Compile token bytes once. Checking UTF-8 on device also covers split characters.
    eos = tokenizer.encode_special("<|assistant_end|>")
    controls = {tokenizer.encode_special(s) for s in tokenizer.get_special_tokens()}
    rows = []
    for token in range(tokenizer.get_vocab_size()):
        if token == eos:
            rows.append([9] + [8] * 7)
        elif token in controls:
            rows.append([10] * 8)
        else:
            states = list(range(8))
            for byte in tokenizer.decode_single_token_bytes(token):
                states = [_utf8_step(s, byte) for s in states]
            rows.append(states)
    return torch.tensor(rows, dtype=torch.uint8)


@dataclass
class Forward:
    phase: str
    ids: torch.Tensor
    cache: KVCache
    position: int


class _InstructionCache(KVCache):
    expected_position = None

    def _read_position(self):
        if self.expected_position is None:
            return super()._read_position()
        # GPT calls validate_layout before issuing any layer work on this stream.
        # Layout, host-side capacity, weight ownership and the attention mask are checked as usual.
        torch._assert_async(self.cache_seqlens.eq(self.expected_position).all(), "ISN cache position mismatch")
        return self.expected_position


def _text(tokenizer, tokens):
    return b"".join(tokenizer.decode_single_token_bytes(i) for i in tokens).decode("utf-8")


class InstructionRuntime:
    def __init__(self, engine, mode, *, sampler="eager", strict_cache=False, prefill_chunk_size=None):
        if mode not in ("two-pass-reference", "two-pass-gpu-resident"):
            raise ValueError("Unknown ISN mode")
        self.engine, self.model, self.tokenizer = engine, engine.model, engine.tokenizer
        self.resident = mode == "two-pass-gpu-resident"
        if sampler not in ("eager", "compile", "cuda-graph") or (not self.resident and sampler != "eager"):
            raise ValueError("Compiled or graphed sampling requires GPU-resident ISN")
        if prefill_chunk_size is not None and (
                not self.resident or type(prefill_chunk_size) is not int or prefill_chunk_size < 1):
            raise ValueError("Chunked ISN prefill requires a positive chunk size and GPU-resident ISN")
        self.prefill_chunk_size = prefill_chunk_size
        self.device = self.model.get_device()
        self.strict_cache = strict_cache
        self.frames = {phase: frame(self.tokenizer, phase) for phase in ("understand", "execute")}
        c = self.model.config
        if self.resident:
            if self.device.type != "cuda":
                raise ValueError("GPU-resident ISN requires CUDA")
            if c.attention_variant or c.dsa_top_k is not None or c.qsa_budget is not None or c.use_mla or c.dsa_mla:
                raise ValueError("GPU-resident ISN supports native dense MHA/GQA")
            self.transitions = _token_transitions(self.tokenizer).to(self.device)
            from nanochat.reasoning.instruction_sampling import GraphSample, sample
            self.sample = sample
            if sampler == "compile":
                self.sample = torch.compile(sample, fullgraph=True, dynamic=False)
            elif sampler == "cuda-graph":
                self.sample = GraphSample(self.transitions)
            prefix, suffix = self.frames["execute"]
            self.markers = torch.tensor(prefix + suffix, device=self.device)

    def cache(self, capacity, batch=1):
        c = self.model.config
        return _InstructionCache(batch_size=batch, seq_len=capacity, num_heads=c.n_kv_head,
                       num_layers=c.n_layer, head_dim=c.attention_head_dim,
                       device=self.device, dtype=self.model.compute_dtype, **self.model.kv_cache_options())

    def forward(self, ids, cache, position):
        cache.expected_position = None if self.strict_cache else position
        try:
            return self.model(ids, kv_cache=cache, logits_mode="last")
        finally:
            cache.expected_position = None

    def _reference(self, phase, prompt, budget, stop, observe):
        tokens = []
        transitions = _token_transitions(self.tokenizer)
        state = 0
        def mark_prefill(name, operation):
            if name == "prefill":
                observe(phase + "_start")
            return operation()
        for step in self.engine.generate_steps(prompt, max_tokens=budget, temperature=0, enable_tools=False,
                                               phase_observer=mark_prefill if observe else None):
            if observe and not tokens:
                observe(phase + "_first")
            token = step.token_ids[0]
            if reason := stop():
                return tokens, reason
            state = int(transitions[token, state])
            if state >= 8:
                return tokens, {8: "invalid_utf8", 9: "eos", 10: "invalid_control"}[state]
            tokens.append(token)
        return tokens, "length"

    def _decode(self, phase, prompt, budget, cache, stop, observe):
        buffer = torch.empty(budget, device=self.device, dtype=torch.long)
        state = torch.zeros(6, device=self.device, dtype=torch.long)
        state[2:4].fill_(1)
        if phase == "execute":
            state[2].fill_(2)
        state[4].fill_(budget)
        current = prompt.view(1, -1)
        position = 0
        if self.prefill_chunk_size is not None:
            for prefix in current.split(self.prefill_chunk_size, dim=1)[:-1]:
                if reason := stop():
                    return buffer[:0], reason
                yield Forward(phase, prefix, cache, position)
                position += prefix.size(1)
            current = current[:, position:]
        for index in range(budget):
            if reason := stop():
                return buffer[:index], reason
            logits = yield Forward(phase, current, cache, position)
            token, state, status_code = self.sample(logits[0, -1], self.transitions, state)
            # Copy only a category to host (continue/EOS/error), never the sampled ID.
            status = status_code.item()
            if observe and index == 0:
                observe(phase + "_first")
            if status == 12:
                buffer[index].copy_(token)
                return buffer, "length"
            if status != 7:
                return buffer[:index], {8: "invalid_utf8", 9: "eos", 10: "invalid_control", 11: "invalid_logits"}[status]
            buffer[index].copy_(token)
            position += current.size(1)
            current = buffer[index:index+1].view(1, 1)
        return buffer, "length"

    def request(self, question, *, max_understanding_tokens=32, max_execution_tokens=128,
                total_budget=None, show_understanding=False, cancelled=None, timeout=None, observe=None,
                completed_trajectory=None):
        limits = (max_understanding_tokens, max_execution_tokens)
        if any(type(n) is not int or n < 1 for n in limits):
            raise ValueError("Phase budgets must be positive integers (including EOS)")
        if total_budget is None:
            total_budget = sum(limits)
        if type(total_budget) is not int or total_budget < 1:
            raise ValueError("Expected a positive total_budget")
        if timeout is not None and (type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("Expected a finite positive timeout")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Expected a nonempty question")
        deadline = time.monotonic() + timeout if timeout is not None else None

        def stop():
            if cancelled is not None and cancelled():
                return "cancelled"
            if deadline is not None and time.monotonic() >= deadline:
                return "timeout"

        result = dict(content="", gpu_resident=self.resident, status="failed",
                      understanding_tokens=0, execution_tokens=0,
                      understanding_finish_reason=None, execution_finish_reason=None)
        prefix, suffix = self.frames["understand"]
        prompt = prefix + self.tokenizer.encode(question) + suffix
        cache = None
        remaining = total_budget
        for phase, field, limit in zip(("understand", "execute"), ("understanding", "execution"), limits):
            budget = min(limit, remaining)
            reason = stop()
            if not budget or reason:
                result[field + "_finish_reason"] = reason or "total_budget"
                if reason == "cancelled":
                    result["status"] = "cancelled"
                return result
            self.engine.context_policy.check_request(len(prompt), budget, model=self.model)
            if self.resident:
                if cache is None:
                    possible_execution = min(self.engine.context_policy.runtime_max_len,
                                             5 + min(budget - 1 + limits[1], total_budget - 1))
                    cache = self.cache(max(len(prompt) + budget - 1, possible_execution))
                    prompt = torch.tensor(prompt, device=self.device)
                else:
                    cache.reset()
                if observe:
                    observe(phase + "_start")
                tokens, reason = yield from self._decode(phase, prompt, budget, cache, stop, observe)
            else:
                tokens, reason = self._reference(phase, prompt, budget, stop, observe)
            if observe:
                observe(phase + "_end")
            count = len(tokens)
            result[field + "_tokens"] = count
            result[field + "_finish_reason"] = reason
            if reason != "eos":
                if reason == "cancelled":
                    result["status"] = "cancelled"
                return result
            if reason := stop():
                result[field + "_finish_reason"] = reason
                if reason == "cancelled":
                    result["status"] = "cancelled"
                return result
            remaining -= count + 1
            if phase == "understand":
                if not count:
                    result["understanding_finish_reason"] = "empty"
                    return result
                if self.resident:
                    prompt = torch.cat((self.markers[:3], tokens, self.markers[3:]))
                else:
                    prefix, suffix = self.frames["execute"]
                    prompt = prefix + self.tokenizer.encode(_text(self.tokenizer, tokens)) + suffix
                if show_understanding:
                    result["understanding"] = _text(self.tokenizer, tokens.tolist() if self.resident else tokens)
                if completed_trajectory is not None:
                    understanding_ids = tokens
            else:
                result.update(content=_text(self.tokenizer, tokens.tolist() if self.resident else tokens), status="finished")
                if completed_trajectory is not None:
                    completed_trajectory(understanding_ids, tokens)
        return result

    @torch.inference_mode()
    def generate(self, question, **kwargs):
        request = self.request(question, **kwargs)
        try:
            work = next(request)
            while True:
                logits = self.forward(work.ids, work.cache, work.position)
                work = request.send(logits)
        except StopIteration as done:
            return done.value
        except torch.OutOfMemoryError:
            return dict(status="failed", content="", error="out_of_memory", gpu_resident=self.resident)
        finally:
            request.close()
