"""Tiny nanochat experiment. A causal model sees the prompt and its own outputs only."""

import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from nanochat.gpt import GPT, GPTConfig

PAD, BOS, SEP, EOS = range(4)


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def vocab_for(groups):
    return sorted({c for q, a in groups["train"] for c in q + a})


def tensors(rows, code, width, device):
    x, y = [], []
    for q, a in rows:
        prefix = [BOS, *map(code.__getitem__, q), SEP]
        answer = [*map(code.__getitem__, a), EOS]
        t = len(prefix) + len(answer) - 1
        if t > width or not q or not a:
            raise ValueError((q, a, width))
        x.append(prefix + answer[:-1] + [PAD] * (width - t))
        y.append([-1] * (len(prefix) - 1) + answer + [-1] * (width - t))
    return (torch.tensor(x, device=device), torch.tensor(y, device=device))


def attach_positions(
    model, chars, mark_end=False, bank=None, *, token_mask=None, separator=SEP
):
    # Identify every visible run, never its semantic role or the correct output.
    # Query position at SEP is 1. All computations are prefix causal.
    from string import ascii_uppercase, digits

    device = model.get_device()
    gen = torch.Generator(device=device).manual_seed(932)
    if bank is None:
        bank = torch.randn(256, model.config.n_embd, generator=gen, device=device) * 0.8
    else:
        if bank.shape != (256, model.config.n_embd):
            raise ValueError("Incorrect position bank shape")
        bank = bank.to(device)
    mask = (
        torch.tensor(
            [False] * 4 + [c in ascii_uppercase + digits for c in chars], device=device
        )
        if token_mask is None
        else token_mask
    )
    model.offset = 0

    def encode(module, args, x):
        (ids,) = args
        i = torch.arange(ids.size(1), device=device)[None, :]
        inside = mask[ids]
        prev = torch.nn.functional.pad(inside[:, :-1], (1, 0))
        pos = i - torch.where(prev, -1, i).cummax(1).values + 1
        boundary = torch.where(ids == separator, i, -1).cummax(1).values
        slot = torch.where(
            boundary >= 0, i - boundary + 1, torch.where(inside | prev, pos, 0)
        )
        signal = bank[slot + model.offset] * (slot != 0).unsqueeze(-1)
        if mark_end:
            # Visible transition, independent of the identity of the suffix character.
            end = prev & ~inside & (boundary < 0)
            signal = signal + end.unsqueeze(-1) * bank[-1]
        return x + signal.to(x.dtype)

    model.transformer.wte.register_forward_hook(encode)


def network(chars, index=False, dim=128, layers=3, device="cuda", bank=None):
    cfg = GPTConfig(
        sequence_len=256,
        n_layer=layers,
        n_head=4,
        n_kv_head=4,
        n_embd=dim,
        vocab_size=len(chars) + 4,
        text_profile="plain",
        ffn_activation="swiglu",
        compute_dtype="bfloat16",
        embedding_precision="C",
    )
    model = GPT(cfg).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    model.fused_softcap_ce = False
    if index:
        attach_positions(model, chars, mark_end=index == "end", bank=bank)
    return model


@torch.inference_mode()
def generate(model, prompts, chars, limit=24, batch=256):
    model.eval()
    device = model.get_device()
    model.offset = 0
    code = {c: i + 4 for i, c in enumerate(chars)}
    alphabet = ["<pad>", "<bos>", "<sep>", ""] + chars
    outputs = []
    for start in range(0, len(prompts), batch):
        qs = prompts[start : start + batch]
        prefixes = [[BOS, *map(code.__getitem__, q), SEP] for q in qs]
        longest = max(map(len, prefixes))
        width = longest + limit
        if width > model.config.sequence_len:
            raise ValueError("generation exceeds context")
        ids = torch.tensor(
            [p + [PAD] * (width - len(p)) for p in prefixes], device=device
        )
        t = torch.tensor(list(map(len, prefixes)), device=device)
        row = torch.arange(len(qs), device=device)
        done = torch.zeros_like(t, dtype=torch.bool)
        for i in range(limit):
            # Right padding follows the query. Causal attention cannot read it.
            logits = model(ids[:, : longest + i])[row, t - 1]
            token = logits.argmax(-1)
            ids[row, t] = token
            t += 1
            done |= token == EOS
            if i % 4 == 3 and done.all().item():
                break
        for tokens, p in zip(ids.tolist(), prefixes):
            seq = tokens[len(p) :]
            stop = EOS in seq
            seq = seq[: seq.index(EOS)] if stop else seq
            outputs.append(("".join(alphabet[i] for i in seq), stop))
    return outputs


def evaluate(model, groups, chars, folder, limit):
    scores = {}
    alphabet = set(chars)
    with (folder / "predictions.jsonl").open("x", encoding="utf8") as log:
        for group, rows in groups.items():
            prompts = [q for q, _ in rows if set(q) <= alphabet]
            predicted = iter(generate(model, prompts, chars, limit))
            good = 0
            for q, a in rows:
                prompt_oov = sorted(set(q) - alphabet)
                answer_oov = sorted(set(a) - alphabet)
                out, stop = (None, False) if prompt_oov else next(predicted)
                correct = not answer_oov and stop and out == a
                good += correct
                print(
                    json.dumps(
                        {
                            "group": group,
                            "prompt": q,
                            "answer": a,
                            "prediction": out,
                            "stopped": stop,
                            "exact": correct,
                            "prompt_oov": prompt_oov,
                            "answer_oov": answer_oov,
                        },
                        ensure_ascii=False,
                    ),
                    file=log,
                )
            scores[group] = [good, len(rows)]
    return scores


def run(
    folder,
    groups,
    seed=41,
    steps=800,
    width=32,
    batch=64,
    index=False,
    chars=None,
    dim=128,
    layers=3,
    limit=24,
    train_eval=128,
    graph=True,
):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    vocab_source = "training_rows" if chars is None else "explicit"
    training_chars = vocab_for(groups)
    chars = training_chars if chars is None else chars
    if not set(training_chars) <= set(chars) or len(chars) != len(set(chars)):
        raise ValueError("Vocabulary must cover every training character and contain no duplicates")
    code = {c: i + 4 for i, c in enumerate(chars)}
    train = groups["train"]
    test = [q for g, rows in groups.items() if g != "examples" for q, a in rows]
    if len(test) != len(set(test)):
        raise ValueError("duplicate prompt across splits")
    with (folder / "data.jsonl").open("x", encoding="utf8") as file:
        for g, rows in groups.items():
            for q, a in rows:
                print(
                    json.dumps(
                        {"group": g, "prompt": q, "answer": a}, ensure_ascii=False
                    ),
                    file=file,
                )
    manifest = hashlib.sha256((folder / "data.jsonl").read_bytes()).hexdigest()
    model = network(chars, index, dim, layers)
    initial = model.lm_head.weight.detach().clone()
    meta = {
        "seed": seed,
        "steps": steps,
        "width": width,
        "batch": batch,
        "index": index,
        "dim": dim,
        "layers": layers,
        "train": len(train),
        "examples_seen": steps * batch,
        "data_sha256": manifest,
        "chars": chars,
        "vocabulary_source": vocab_source,
        "params": sum(p.numel() for p in model.parameters()),
        "config": asdict(model.config),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "graph": graph,
        "limit": limit,
    }
    write(folder / "setup.json", meta)
    X, Y = tensors(train, code, width, "cuda")
    rng = torch.Generator(device="cuda").manual_seed(seed + 73)
    schedule = torch.randint(len(train), (steps, batch), device="cuda", generator=rng)
    offsets = torch.randint(0, 64, (steps, batch, 1), device="cuda", generator=rng)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=0.002,
        betas=(0.9, 0.98),
        weight_decay=0.01,
        fused=True,
        capturable=True,
    )
    choice = schedule[0].clone()
    shift = offsets[0].clone()
    model.offset = shift if index else 0

    def step():
        opt.zero_grad(set_to_none=True)
        loss = model(X.index_select(0, choice), Y.index_select(0, choice))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return torch.stack((loss.detach(), norm))

    traces = torch.empty(steps, 2, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(steps):
            choice.copy_(schedule[i])
            shift.copy_(offsets[i])
            if i == 5 and graph:
                capture = torch.cuda.CUDAGraph()
                with torch.cuda.graph(capture, stream=stream):
                    results = step()
            if i >= 5 and graph:
                capture.replay()
                traces[i].copy_(results)
            else:
                traces[i].copy_(step())
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    delta = (model.lm_head.weight - initial).detach().float().norm().item()
    assert torch.isfinite(traces).all() and delta > 0
    assert int(next(iter(opt.state.values()))["step"].item()) == steps
    meta.update(
        loss_start=traces[:10, 0].mean().item(),
        loss_end=traces[-10:, 0].mean().item(),
        delta=delta,
        max_grad=traces[:, 1].max().item(),
        train_seconds=time.monotonic() - start,
        rows_seen=schedule.unique().numel(),
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
    )
    write(folder / "trace.json", traces.tolist())
    torch.save(model.state_dict(), folder / "model.pt")
    # Reload the exact artifact that will be delivered.
    restored = network(chars, index, dim, layers)
    restored.load_state_dict(
        torch.load(folder / "model.pt", weights_only=True, map_location="cuda")
    )
    take = random.Random(909).sample(train, min(train_eval, len(train)))
    scores = evaluate(restored, {**groups, "train": take}, chars, folder, limit)
    meta.update(scores=scores, seconds=time.monotonic() - start)
    write(folder / "metrics.json", meta)
    print(
        folder.name,
        round(meta["seconds"], 1),
        round(meta["loss_end"], 4),
        scores,
        flush=True,
    )
    return meta
