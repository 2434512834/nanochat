"""WSL CUDA training throughput: no prefetch versus isolated transport changes."""
import argparse
import json
import mmap
import multiprocessing as mp
import os
import pickle
import random
import time

import numpy as np
import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.prefetch import Ring


MODES = ("off", "prefetch")


def sample(i, batch, length, vocab):
    rng = np.random.default_rng(i + 12345)
    x = rng.integers(0, vocab, (batch, length), dtype=np.int64)
    return x, (x + 1) % vocab


def producer(conn, mapping, free, ready, batch, length, vocab):
    ring = Ring(mapping)
    while (request := conn.recv()) is not None:
        mode, count = request
        for i in range(count):
            x, y = sample(i, batch, length, vocab)
            payload = pickle.dumps((x, y), protocol=5)
            os.eventfd_read(free)
            ring.put(payload)
            os.eventfd_write(ready, 1)


def take(ring, ready, free):
    os.eventfd_read(ready)
    data, _ = ring.pop()
    x, y = pickle.loads(data)
    os.eventfd_write(free, 1)
    return torch.from_numpy(x), torch.from_numpy(y)


def trial(mode, args, conn, ring, free, ready):
    torch.manual_seed(7)
    torch.cuda.empty_cache()
    model = torch.nn.Sequential(torch.nn.Embedding(args.vocab, args.width),
                                torch.nn.Linear(args.width, args.vocab)).cuda()
    opt = mixed_optimizer(model, lr=1e-4)
    count = args.warmup + args.steps
    if mode != "off":
        conn.send((mode, count))
    losses = []
    begin = None
    for i in range(count):
        if i == args.warmup:
            torch.cuda.synchronize()
            begin = time.perf_counter()
        x, y = (tuple(map(torch.from_numpy, sample(i, args.batch, args.length, args.vocab)))
                if mode == "off" else take(ring, ready, free))
        x, y = x.cuda(), y.cuda()
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        opt.step()
        losses.append(loss.detach())
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    result = {"mode": mode, "tokens_s": args.batch * args.length * args.steps / elapsed,
              "ms_step": elapsed * 1000 / args.steps,
              "loss": float(losses[-1].item())}
    del model, opt, losses
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--vocab", type=int, default=1024)
    p.add_argument("--out", default="outputs/input_optimizations_4060ti.jsonl")
    args = p.parse_args()
    mapping = mmap.mmap(-1, 64 * 1024 * 1024)
    free, ready = [os.eventfd(n, os.EFD_SEMAPHORE) for n in (8, 0)]
    parent, child = mp.Pipe()
    ring = Ring(mapping)
    worker = mp.get_context("fork").Process(target=producer,
        args=(child, mapping, free, ready, args.batch, args.length, args.vocab), daemon=True)
    worker.start()
    rng = random.Random(42)
    try:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "x") as output:
            for r in range(args.rounds):
                modes = list(MODES)
                rng.shuffle(modes)
                if r % 2:
                    modes.reverse()
                for mode in modes:
                    row = {"round": r + 1, **trial(mode, args, parent, ring, free, ready)}
                    print(json.dumps(row), file=output, flush=True)
                    print(row, flush=True)
    finally:
        parent.send(None)
        worker.join(timeout=10)


if __name__ == "__main__":
    main()
