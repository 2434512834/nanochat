"""Trusted shared-filesystem rollout queue. Each batch uses an immutable policy."""
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import uuid

import torch

from nanochat.model_config import bind_model_config, parse_model_config


def send(path, record):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(record, allow_nan=False), encoding="utf8")
    tmp.replace(path)


class RemotePolicy:
    def __init__(self, root, version, vocab, timeout, retries=0):
        self.retries = retries
        self.root, self.version = root, version
        self.vocab, self.timeout = vocab, timeout

    def generate(self, prefix, budget, *, temperature, seed):
        for attempt in range(self.retries + 1):
            try:
                return self.request(prefix, budget, temperature, seed)
            except TimeoutError:
                if attempt == self.retries:
                    raise

    def request(self, prefix, budget, temperature, seed):
        key = uuid.uuid4().hex
        request = dict(version=self.version, key=key, prefix=prefix, budget=budget,
                       temperature=temperature, seed=seed)
        send(self.root/(key+".job"), request)
        out = self.root/(key+".result")
        end = time.monotonic()+self.timeout
        while not out.exists():
            if time.monotonic() >= end:
                (self.root/(key+".job")).unlink(missing_ok=True)
                raise TimeoutError(f"Rollout worker timed out on {key}")
            time.sleep(.02)
        response = json.loads(out.read_bytes())
        if response["key"] != key or response["version"] != self.version:
            raise ValueError("Stale or mismatched rollout")
        if "error" in response:
            raise RuntimeError(response["error"])
        tokens = response["tokens"]
        if not isinstance(tokens,list) or not 0 < len(tokens) <= budget or any(
                type(t) is not int or not 0 <= t < self.vocab for t in tokens):
            raise ValueError("Invalid worker token sequence")
        return iter(tokens)


@contextmanager
def snapshot(model, tok, args, update):
    if not args.rollout_queue:
        yield None
        return
    from nanochat.training_routes.parallel import rollout_weights
    # Complete all EP gathers before rank-local filesystem operations. No
    # decoding model or rotary caches are needed on the publishing side.
    weights = rollout_weights(model, host_experts=True)
    queue = Path(args.rollout_queue)
    queue.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=queue, prefix="policy-") as folder:
        root = Path(folder)
        version = f"{update}-{uuid.uuid4().hex}"
        torch.save(dict(version=version, config=bind_model_config(model.config), weights=weights,
                        backend=model.attention_backend, special=[tok.encode_special(s) for s in tok.get_special_tokens()]),
                   root/"weights.pt")
        del weights
        yield RemotePolicy(root, version, model.config.vocab_size, args.rollout_timeout, getattr(args, "rollout_retries", 0))


class Worker:
    def __init__(self, queue, device):
        self.queue, self.device = Path(queue), torch.device(device)
        self.version = None

    def load(self, path, version):
        from nanochat.gpt import GPT
        from nanochat.common import resolve_precision_policy, apply_precision_policy
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["version"] != version:
            raise ValueError("Snapshot version mismatch")
        cfg = parse_model_config(data["config"], require_digest=True)
        apply_precision_policy(resolve_precision_policy(self.device, cfg.compute_dtype))
        with torch.device("meta"):
            model = GPT(cfg)
        self.version = self.model = None
        model.load_state_dict({k:v.to(self.device) for k,v in data["weights"].items()}, assign=True)
        model.init_rotary_embeddings()
        model.configure_attention_backend(self.device, data["backend"])
        self.model, self.special = model.eval(), set(data["special"])
        self.version = version

    def poll(self):
        for path in self.queue.glob("policy-*/*.job"):
            claimed = path.with_suffix(".claimed")
            try:
                path.rename(claimed)
                job = json.loads(claimed.read_bytes())
            except FileNotFoundError:
                continue
            result = dict(key=path.stem, version=job["version"])
            try:
                if self.version != job["version"]:
                    self.load(path.parent/"weights.pt", job["version"])
                tokens = []
                for token in self.model.generate(job["prefix"], job["budget"],
                                                 temperature=job["temperature"], seed=job["seed"]):
                    tokens.append(token)
                    if token in self.special:
                        break
                result["tokens"] = tokens
            except Exception as error:
                result["error"] = f"{type(error).__name__}: {error}"
            try:
                send(path.with_suffix(".result"), result)
            except FileNotFoundError:
                pass  # Trainer cancelled or timed out.
            return True
        return False
