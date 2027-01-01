"""Local model callbacks shared by evaluation, verified KD and interactive use."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from nanochat.generation_config import validate_sampling_config
from .protocol import LEGACY_ACTION_FORMAT, action_format as resolve_action_format


class GenerationLimit(ValueError):
    """No complete, usable assistant message. The attempted tokens remain in last."""


def offline():
    from nanochat.offline import configure_offline_environment
    os.environ["NANOCHAT_OFFLINE"] = "1"
    os.environ["NANOCHAT_DENY_EXTERNAL"] = "1"
    configure_offline_environment()


def fingerprint(value) -> str:
    data = json.dumps(value, allow_nan=False, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


class ModelResponder:
    """One independent conversation at a time. Only visible turns enter the model."""

    def __init__(self, model, tokenizer, checkpoint_id, *, temperature=0., reply_budget=256,
                 episode_budget=1024, seed=42, constrained=False, action_format=LEGACY_ACTION_FORMAT):
        temperature, _ = validate_sampling_config(temperature, None)
        if type(seed) is not int:
            raise ValueError("Expected integer seed")
        if any(type(n) is not int or n < 1 for n in (reply_budget, episode_budget)):
            raise ValueError("Generation budgets must be positive integers")
        if not hasattr(tokenizer, "render_for_completion") or not checkpoint_id:
            raise ValueError("Expected a local nanochat model and checkpoint identity")
        self.model, self.tokenizer, self.checkpoint_id = model, tokenizer, checkpoint_id
        self.action_format = resolve_action_format({"action_format": action_format})
        self.temperature, self.seed = temperature, seed
        self.reply_budget, self.episode_budget = reply_budget, episode_budget
        self.special = {tokenizer.encode_special(name) for name in tokenizer.get_special_tokens()}
        self.stop = tokenizer.encode_special("<|assistant_end|>")
        self.decoder = None
        if constrained:
            from .json_decoding import ObjectDecoder
            self.decoder = ObjectDecoder(tokenizer)
        self.last = {}
        self._history = None

    @classmethod
    def from_checkpoint(cls, source_dir, source_step, *, device="cpu", **options):
        import torch
        from nanochat.checkpoint_manager import build_model
        if not Path(source_dir).is_dir() or type(source_step) is not int or source_step < 0:
            raise ValueError("Provide an existing local checkpoint directory and nonnegative step")
        model, tokenizer, metadata = build_model(source_dir, source_step, torch.device(device), "eval")
        bound_format = metadata.get("tool_action_format", LEGACY_ACTION_FORMAT)
        if "action_format" in options and options["action_format"] != bound_format:
            raise ValueError("Requested tool action format differs from checkpoint metadata")
        return cls(model, tokenizer, metadata["checkpoint_id"], **{**options, "action_format": bound_format})

    def _prefix(self, messages, turn):
        if turn == 0:
            self._history = None
            self.generated = 0
            return self.tokenizer.render_for_completion(
                {"messages": [*messages, {"role": "assistant", "content": ""}]}, max_tokens=None)
        if (self._history is None or turn != self._next_turn or messages[-1]["role"] != "user"
                or fingerprint(messages[:-1]) != self._visible):
            raise ValueError("Agent callback received a different or out-of-order history")
        return self.tokenizer.render_next_turn(messages[-1]["content"], history_tokens=self._history)

    def __call__(self, messages: list[dict], turn: int) -> str:
        import torch
        started = time.perf_counter()
        prefix = self._prefix(messages, turn)
        self._history = None
        room = self.model.context_policy.runtime_max_len - len(prefix)
        remaining = self.episode_budget - self.generated
        budget = min(self.reply_budget, remaining, room)
        seed = (self.seed + turn) % 2**31
        tokens = []
        if budget > 0:
            options = dict(temperature=self.temperature, seed=seed)
            with torch.inference_mode():
                stream = (self.decoder.generate(self.model, prefix, budget, **options)
                          if self.decoder else self.model.generate(prefix, budget, **options))
                for token in stream:
                    tokens.append(token)
                    if token in self.special:
                        break
        self.generated += len(tokens)
        terminal = tokens[-1] if tokens and tokens[-1] in self.special else None
        text = self.tokenizer.decode(tokens[:-1] if terminal is not None else tokens)
        error = None
        if terminal is None:
            error = ("CONTEXT_LIMIT" if room <= min(self.reply_budget, remaining) else
                     "BUDGET_EXCEEDED" if remaining <= self.reply_budget else "REPLY_LIMIT")
        elif terminal != self.stop:
            error = "INVALID_SPECIAL_TOKEN"
        elif not text.strip() or "\ufffd" in text:
            error = "INVALID_TEXT"
        self.last = dict(prompt_sha256=fingerprint(prefix), prompt_tokens=len(prefix), raw_text=text,
                         token_ids=tokens, tokens=len(tokens), error=error, seed=seed,
                         seconds=time.perf_counter() - started)
        if error:
            raise GenerationLimit(error)
        # Preserve the actual sampled BPE segmentation, including assistant_end.
        self._history = prefix + tokens
        self._next_turn = turn + 1
        self._visible = fingerprint([*messages, {"role": "assistant", "content": text}])
        return text


def add_model_options(parser):
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--source-step", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--temperature", type=float, default=0.)
    parser.add_argument("--reply-budget", type=int, default=256)
    parser.add_argument("--episode-budget", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace", type=Path, help="Save full actions and observations to a new JSONL file")


def model_options(args, constrained):
    return dict(device=args.device, temperature=args.temperature, seed=args.seed,
                reply_budget=args.reply_budget, episode_budget=args.episode_budget,
                constrained=constrained)


@contextmanager
def report_file(path: Path | None):
    """Stage bytes beside the output. Publish complete content without replacing an existing file."""
    if path is None:
        yield None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "records"
        with staged.open("x", encoding="utf-8") as stream:
            def save(row):
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            yield save
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged, path)
