"""Local-only, checkpoint-bound generation shared by the blind and context suites."""
import re

DTYPES = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}


def selection(checkpoint):
    if not checkpoint or not checkpoint.is_file() or checkpoint.is_symlink():
        raise FileNotFoundError("Select an existing local model_XXXXXX.pt with --checkpoint")
    match = re.fullmatch(r"model_(\d{6,})\.pt", checkpoint.name)
    if not match or checkpoint.name != f"model_{int(match[1]):06d}.pt":
        raise ValueError("Expected a canonical nanochat model_XXXXXX.pt")
    return checkpoint.parent, int(match[1])


def load(ctx):
    import torch
    from nanochat.checkpoint_manager import build_model, tokenizer_sha256
    from nanochat.common import resolve_precision_policy
    from nanochat.tokenizer import RustBPETokenizer

    device = torch.device(ctx.device)
    policy = resolve_precision_policy(device, DTYPES[ctx.dtype], strict_fp32=ctx.dtype == "fp32")
    model, tok, meta = build_model(*selection(ctx.checkpoint), device, "eval",
                                   precision_policy=policy, attention_backend=ctx.backend)
    if not meta.get("checkpoint_id") or not meta.get("tokenizer_verified"):
        raise ValueError("Unverified checkpoint identity or tokenizer")
    if ctx.tokenizer:
        RustBPETokenizer.from_directory(ctx.tokenizer, expected_sha256=tokenizer_sha256(tok))
    return model, tok, meta


class LocalGenerator:
    def __init__(self, ctx, model, tokenizer):
        from nanochat.engine import Engine
        self.ctx = ctx
        self.engine = Engine(model, tokenizer)
        self.tokenizer = tokenizer

    def render(self, messages):
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("Prompts must end with a user turn")
        return self.tokenizer.render_for_completion(
            {"messages": [*messages, {"role": "assistant", "content": ""}]}, max_tokens=None)

    def tokens(self, ids, cap):
        from eval.fixed_scoring import collect_generation
        self.engine.context_policy.check_request(len(ids), cap, model=self.engine.model)
        record = collect_generation(self.engine, ids, self.tokenizer, max_tokens=cap,
                                    temperature=0.0, seed=self.ctx.seed, enable_tools=False)
        if (record["tool_tokens"] or record["tool_call_count"]
                or record["generated_tokens"] != record["sampled_tokens"]):
            raise ValueError("Unexpected non-model generation provenance")
        return record

    def record(self, messages):
        return self.tokens(self.render(messages), self.ctx.max_new_tokens)

    def __call__(self, messages):
        record = self.record(messages)
        if record["finish_reason"] != "eos" or record["replacement_character_count"]:
            raise ValueError("Truncated or malformed response")
        return record["completion"]


def generator(ctx):
    model, tok, meta = load(ctx)
    engine = LocalGenerator(ctx, model, tok)
    engine.checkpoint_id = meta["checkpoint_id"]
    return engine
