"""One independent RNG and generated history per continuous request."""

from dataclasses import dataclass, field
import math
import torch
from nanochat.generation_config import validate_prompt_tokens, validate_sampling_config
from nanochat.engine import (
    _sample_next_token,
    validate_top_p,
    validate_repetition_penalty,
)


@dataclass
class Sampling:
    seed: int = 42
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    min_new_tokens: int = 0
    stop_sequences: tuple = ()
    logprobs: bool = False
    top_logprobs: int = 0
    history: list = field(default_factory=list, init=False)

    def bind(self, engine, limit):
        self.temperature, self.top_k = validate_sampling_config(
            self.temperature, self.top_k
        )
        self.top_p = validate_top_p(self.top_p)
        self.repetition_penalty = validate_repetition_penalty(self.repetition_penalty)
        if (
            type(self.seed) is not int
            or not 0 <= self.seed < 2**63
            or type(self.min_new_tokens) is not int
            or not 0 <= self.min_new_tokens <= limit
            or type(self.logprobs) is not bool
            or type(self.top_logprobs) is not int
            or not 0 <= self.top_logprobs <= 20
            or any(
                type(v) not in (float, int) or not -2 <= v <= 2
                for v in (self.min_p, self.frequency_penalty, self.presence_penalty)
            )
            or not 0 <= self.min_p <= 1
            or not isinstance(self.stop_sequences, (list, tuple))
        ):
            raise ValueError("Invalid request sampling settings")
        tok = engine.tokenizer
        self.stops = []
        for seq in self.stop_sequences:
            if isinstance(seq, str):
                seq = tok.encode(seq)
            if not isinstance(seq, (list, tuple)):
                raise ValueError("Expected stop string or token IDs")
            validate_prompt_tokens(seq, engine.model.config.vocab_size)
            self.stops.append(list(seq))
        self.greedy = (
            self.temperature == 0
            and self.repetition_penalty == 1
            and not (
                self.frequency_penalty
                or self.presence_penalty
                or self.min_new_tokens
                or self.stops
                or self.logprobs
                or self.top_logprobs
            )
        )
        self.rng = (
            torch.Generator(device=engine.model.get_device()).manual_seed(self.seed)
            if self.temperature
            else None
        )
        return self

    def draw(self, row, prompt, terminals):
        if self.greedy:
            token = _sample_next_token(row[None, :], None, 0, None).item()
            return token, False, None, {}
        work = row.float().clone()
        if self.history and (self.frequency_penalty or self.presence_penalty):
            ids, counts = torch.tensor(self.history, device=row.device).unique(
                return_counts=True
            )
            work[ids] -= counts.float() * self.frequency_penalty + self.presence_penalty
        if self.repetition_penalty != 1:
            ids = list(set(prompt).union(self.history))
            v = work[ids]
            work[ids] = torch.where(
                v < 0, v * self.repetition_penalty, v / self.repetition_penalty
            )
        if len(self.history) < self.min_new_tokens:
            work[list(terminals)] = -torch.inf
            for seq in self.stops:
                if len(seq) == 1 or self.history[-len(seq) + 1 :] == seq[:-1]:
                    work[seq[-1]] = -torch.inf
        dist = []
        token = _sample_next_token(
            work[None, :],
            self.rng,
            self.temperature,
            self.top_k,
            top_p=self.top_p,
            min_p=self.min_p,
            distribution=dist.append if self.logprobs or self.top_logprobs else None,
        ).item()
        self.history.append(token)
        stopped = any(self.history[-len(s) :] == s for s in self.stops)
        top = {}
        if dist and self.top_logprobs:
            values, indices = dist[0][0].topk(min(work.numel(), self.top_logprobs))
            top = {
                i: math.log(v)
                for i, v in zip(indices.tolist(), values.tolist())
                if v > 0
            }
        return token, stopped, math.log(dist[0][0, token].item()) if dist else None, top
