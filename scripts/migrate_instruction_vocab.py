"""Branch a bound native checkpoint at step zero with append-only ISN control IDs."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer, model_config_from_checkpoint, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config


def migrate(source, step, destination, seed=42):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("Choose a new checkpoint directory outside the source")
    state, _, meta, tokenizer = load_checkpoint_with_tokenizer(source, step, torch.device("cpu"))
    tokenizer = tokenizer.with_instruction_tokens()
    config = model_config_from_checkpoint(meta)
    if config.ngram_buckets and config.text_profile == "qwen4":
        raise ValueError("Vocabulary-dependent n-gram hashing requires a separate migration")
    old_size = config.vocab_size
    with torch.device("meta"):
        original = GPT(config)
        new_config = replace(config, vocab_size=tokenizer.get_vocab_size())
        target = GPT(new_config)
    original.load_state_dict(state, strict=True, assign=True)
    rng = torch.Generator().manual_seed(seed)
    stds = (0.02, 0.02) if config.text_profile == "qwen4" else (0.8, 0.001)
    for name, std in zip(("transformer.wte.weight", "lm_head.weight"), stds):
        old = state[name]
        weight = torch.empty_like(target.state_dict()[name], device="cpu", dtype=old.dtype)
        weight[:old_size].copy_(old[:old_size])
        weight[old_size:].normal_(std=std, generator=rng)
        state[name] = weight
    target.load_state_dict(state, strict=True, assign=True)
    metadata = dict(bind_model_config(new_config), step=0, source_checkpoint_id=meta["checkpoint_id"],
                    instruction_vocab_migration={"from_size": old_size, "seed": seed, "parent_step": step})
    if "chat_protocol" in meta:
        metadata["chat_protocol"] = meta["chat_protocol"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".isn-migrate-", dir=destination.parent) as staging:
        staged = Path(staging) / "checkpoint"
        save_checkpoint(staged, 0, state, None, metadata, tokenizer=tokenizer)
        if destination.exists():
            raise FileExistsError(destination)
        staged.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("step", type=int)
    parser.add_argument("destination")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    migrate(args.source, args.step, args.destination, args.seed)
