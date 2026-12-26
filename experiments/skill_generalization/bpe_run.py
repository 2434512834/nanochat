"""Repeat the selected copy experiment with the full, unpruned 32K output head."""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from confirm import confirm
from lab import attach_positions, network, write

from nanochat.checkpoint_manager import tokenizer_sha256
from nanochat.tokenizer import RustBPETokenizer


def codec(tok, split):
    # ASCII fallback reuses existing token IDs. No new symbols or embedding resizing.
    def encode(text):
        if not split:
            return tok.encode(text)
        return [
            i
            for part in re.split(r"([A-Z0-9])", text)
            if part
            for i in tok.encode(part)
        ]

    return encode


@torch.inference_mode()
def generate(net, prefixes, eos, tok, steps=24):
    net.eval()
    net.offset = 0
    length = max(map(len, prefixes))
    buf = torch.tensor(
        [p + [0] * (length + steps - len(p)) for p in prefixes], device="cuda"
    )
    pos = torch.tensor(list(map(len, prefixes)), device="cuda")
    rows = torch.arange(len(prefixes), device="cuda")
    for i in range(steps):
        hidden = net(buf[:, : length + i], logits_mode="hidden")
        buf[rows, pos] = net._project_logits(hidden[rows, pos - 1]).argmax(-1)
        pos += 1
    for seq, p in zip(buf.tolist(), prefixes):
        answer = seq[len(p) : len(p) + steps]
        stop = eos in answer
        yield tok.decode(answer[: answer.index(eos)] if stop else answer), stop


def trial(folder, tok, mode, seed, steps, groups):
    folder.mkdir(parents=True)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    bos, sep, eos = (
        tok.get_bos_token_id(),
        tok.encode_special("<|assistant_start|>"),
        tok.encode_special("<|assistant_end|>"),
    )
    encode = codec(tok, mode in ("split", "plain_split"))

    def prefix(q):
        return [bos, *encode(q), sep]

    net = network(range(tok.get_vocab_size() - 4))
    assert net.config.vocab_size == 32768
    if mode in ("position", "split"):
        flag = [bool(re.fullmatch("[A-Z0-9]+", tok.decode([i]))) for i in range(32768)]
        attach_positions(
            net, [], True, token_mask=torch.tensor(flag, device="cuda"), separator=sep
        )
    x = []
    pos = []
    targets = []
    seen = set()
    for q, a in groups["train"]:
        p = prefix(q)
        ans = encode(a)
        assert tok.decode(p[1:-1]) == q and tok.decode(ans) == a
        seen.update(ans)
        assert len(p) + len(ans) <= 32 and len(ans) < 10
        x.append(p + ans + [0] * (32 - len(p) - len(ans)))
        pos.append([len(p) - 1 + i if i <= len(ans) else 0 for i in range(10)])
        targets.append(ans + [eos] + [-1] * (9 - len(ans)))
    x, pos, targets = [torch.tensor(t, device="cuda") for t in (x, pos, targets)]
    batch = 64
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.002,
        betas=(0.9, 0.98),
        weight_decay=0.01,
        fused=True,
        capturable=True,
    )
    gen = torch.Generator(device="cuda").manual_seed(seed + 73)
    idx = torch.randint(len(x), (steps, batch), generator=gen, device="cuda")
    shift = torch.randint(0, 64, (steps, batch, 1), generator=gen, device="cuda")
    ids = idx[0].clone()
    net.offset = shift[0].clone()
    row = torch.arange(batch, device="cuda")[:, None]

    def step():
        opt.zero_grad(set_to_none=True)
        h = net(x[ids], logits_mode="hidden")
        loss = net._training_loss(h[row, pos[ids]], targets[ids], "mean")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return torch.stack((loss.detach(), norm))

    trace = torch.empty(steps, 2, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(steps):
            ids.copy_(idx[i])
            net.offset.copy_(shift[i])
            if i == 5:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = step()
            if i < 5:
                trace[i].copy_(step())
            else:
                graph.replay()
                trace[i].copy_(result)
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.isfinite(trace).all() and idx.unique().numel() == len(x)
    assert int(next(iter(opt.state.values()))["step"].item()) == steps
    torch.save(net.state_dict(), folder / "model.pt")
    write(folder / "trace.json", trace.tolist())
    scores = {}
    with (folder / "predictions.jsonl").open("x", encoding="utf8") as out:
        for k, rows in groups.items():
            hit = missing = 0
            answers = generate(net, [prefix(q) for q, _ in rows], eos, tok)
            for (q, a), (pred, stop) in zip(rows, answers, strict=True):
                unseen = bool(set(encode(a)) - seen)
                good = stop and pred == a
                hit += good
                missing += unseen
                print(
                    json.dumps(
                        {
                            "group": k,
                            "prompt": q,
                            "answer": a,
                            "prediction": pred,
                            "stopped": stop,
                            "exact": good,
                            "unseen": unseen,
                        },
                        ensure_ascii=False,
                    ),
                    file=out,
                )
            scores[k] = [hit, len(rows), missing]
    result = {
        "mode": mode,
        "seed": seed,
        "steps": steps,
        "params": sum(p.numel() for p in net.parameters()),
        "tokenizer": tokenizer_sha256(tok),
        "scores": scores,
        "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "seconds": time.monotonic() - started,
        "loss": trace[-10:, 0].mean().item(),
    }
    write(folder / "metrics.json", result)
    print(mode, seed, scores, round(result["seconds"], 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[127, 73, 211])
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["raw", "position", "split", "plain_split"],
        default=["raw", "position", "split", "plain_split"],
    )
    a = p.parse_args()
    tok = RustBPETokenizer.from_directory(a.tokenizer)
    for s in a.seeds:
        for kind in a.modes:
            trial(a.output / f"{kind}-s{s}", tok, kind, s, a.steps, confirm(192))
