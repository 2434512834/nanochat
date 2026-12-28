"""Paired DSA copy probe with disjoint prompts and greedy, EOS-inclusive scoring."""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.checkpoint_manager import save_checkpoint
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS


def examples(tokenizer, length, count, rng, used, device, *, before=0, after=0):
    rows = []
    while len(rows) < count:
        text = "".join(rng.choices("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=length))
        if text in used:
            continue
        used.add(text)
        prompt = "复制" + " " * before + text + " " * after
        record = {"messages": [{"role": "user", "content": prompt},
                               {"role": "assistant", "content": text}]}
        ids, mask = tokenizer.render_conversation(record)
        start = mask.index(1)
        assert tokenizer.render_for_completion(record) == ids[:start]
        rows.append(ids)
    return torch.tensor(rows, device=device), start


@torch.no_grad()
def evaluate(model, sets):
    model.eval()
    results = {}
    for name, (rows, start) in sets.items():
        prefix = rows[:, :start]
        for _ in range(rows.size(1) - start):
            logits = model(prefix, logits_mode="last")
            prefix = torch.cat((prefix, logits.argmax(-1)), dim=1)
        results[name] = [int((prefix == rows).all(1).sum()), len(rows)]
    return results


def training_batches(pools, varied):
    """Shift supervision once, padding mixed rows only to the right of EOS."""
    batches = []
    for rows, start in pools:
        targets = rows[:, 1:].clone()
        targets[:, :start-1] = -1
        batches.append((rows[:, :-1], targets))
    if not varied:
        return batches
    width = max(x.size(1) for x, _ in batches)
    def pad(column, value):
        return torch.cat([torch.nn.functional.pad(pair[column], (0, width-pair[column].size(1)), value=value)
                          for pair in batches])
    return [(pad(0, 0), pad(1, -1))]


def train(args, policy, tokenizer, pools, tests):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    config = GPTConfig(sequence_len=48, vocab_size=tokenizer.get_vocab_size(), n_layer=4,
                       n_head=4, n_kv_head=4, n_embd=128, dsa_top_k=128, dsa_backward=policy,
                       compute_dtype="float32", embedding_precision="C")
    model = GPT(config).to(args.device)
    model.init_weights()
    model.configure_attention_backend(args.device, "sdpa")
    for block in model.transformer.h:
        block.attn.full_sequence_backend = "torch"
    optimizer = mixed_optimizer(model, lr=0.001, weight_decay=0.)
    for step in range(args.steps):
        rows, targets = rng.choice(pools)
        indices = torch.randint(len(rows), (32,), device=rows.device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(rows[indices], targets[indices])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = 0.001 * min(1., (step+1)/40) * (
            0.55 + 0.45 * math.cos(math.pi * step / args.steps))
        optimizer.step()
        if step == 0 or (step+1) % 250 == 0 or step+1 == args.steps:
            print(json.dumps(dict(policy=policy, step=step+1, loss=loss.item(), norm=norm.item(),
                                  index_grad=model.transformer.h[0].attn.index_q.weight.grad.norm().item())),
                  flush=True)
    if args.output:
        from nanochat.chat_protocol import chat_protocol_record
        save_checkpoint(args.output / policy, args.steps, model.state_dict(), None,
                        dict(bind_model_config(config), chat_protocol=chat_protocol_record()), tokenizer=tokenizer)
    print(json.dumps(dict(policy=policy, curriculum=args.curriculum, scores=evaluate(model, tests))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--curriculum", choices=("fixed", "mixed", "varied"), default="fixed")
    parser.add_argument("--policy", choices=("both", "legacy", "visible"), default="both")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("positive step count required")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    # Byte-level BPE keeps the number of tokens per ASCII character constant.
    tokenizer = RustBPETokenizer.train_from_iterator(["复制"], 256 + len(SPECIAL_TOKENS))
    rng, used = random.Random(args.seed), set()

    def sample(length, count):
        return examples(tokenizer, length, count, rng, used, args.device)

    train4 = sample(4, 128)
    tests = dict(train4=train4, held4=sample(4, 256), held8=sample(8, 256))
    pools = [train4]
    if args.curriculum != "fixed":
        pools.extend(sample(length, 1024) for length in (3, 5, 6, 7, 9, 10, 11, 12))
    if args.curriculum == "varied":
        for length in (3, 4, 5, 6, 7, 9, 10, 11, 12):
            for before, after in ((1, 0), (2, 0), (0, 1), (0, 2), (1, 1)):
                pools.append(examples(tokenizer, length, 256, rng, used, args.device, before=before, after=after))
    batches = training_batches(pools, args.curriculum == "varied")
    for policy in (("legacy", "visible") if args.policy == "both" else (args.policy,)):
        train(args, policy, tokenizer, batches, tests)


if __name__ == "__main__":
    main()
