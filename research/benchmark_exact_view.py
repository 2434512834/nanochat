"""Reproducible offline CPU experiment on local Parquet prefixes (no user data writes)."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import pyarrow.parquet as pq
import tiktoken
import torch

from eval.fixed_scoring import load_suite
from eval.loss_eval import evaluate_sft_metrics
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS, SPLIT_PATTERN, get_token_bytes
from scripts import prepare_exact_view as exact
from scripts.text_inventory import files, fingerprints, prepare_view
from tasks.lccc import LCCC


def sample(source, destination):
    selected = defaultdict(int)
    rows = 0
    for name, split, path in files(source):
        if selected[name, split] >= 4:
            continue
        selected[name, split] += 1
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        with pq.ParquetFile(path) as shard:
            batch = next(shard.iter_batches(batch_size=1024 if name == "base" else 4096, use_threads=False))
            with pq.ParquetWriter(target, batch.schema) as writer:
                writer.write_batch(batch)
            rows += batch.num_rows
    return rows


def probe(root, offset=0):
    """Exercise the consumer, complete assistant targets, loss, gradients and eval on CPU."""
    tokenizer = RustBPETokenizer(tiktoken.Encoding(
        "view-probe", pat_str=SPLIT_PATTERN, mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={token: 256 + i for i, token in enumerate(SPECIAL_TOKENS)},
    ), "<|bos|>")
    torch.manual_seed(142)
    model = GPT(GPTConfig(sequence_len=512, vocab_size=tokenizer.get_vocab_size(), n_layer=1,
                          n_head=1, n_kv_head=1, n_embd=64, ffn_hidden_dim=128,
                          embedding_precision="C", compute_dtype="float32"))
    model.init_weights()
    model.configure_attention_backend(torch.device("cpu"), "sdpa")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
    digest = hashlib.sha256()

    def batches(split):
        dataset = LCCC(root / "dialogue", split)
        start = offset if split == "train" else 0
        for i in range(start, start + 4):
            ids, mask = tokenizer.render_conversation(dataset.get_example(i))
            if len(ids) > 513:
                raise ValueError("Probe conversation exceeds the configured context")
            x = torch.tensor([ids[:-1]])
            y = torch.tensor([ids[1:]]).masked_fill(~torch.tensor([mask[1:]], dtype=torch.bool), -1)
            digest.update(x.numpy().tobytes() + y.numpy().tobytes())
            yield x, y, None

    trace = []
    for x, y, _ in batches("train"):
        optimizer.zero_grad(set_to_none=True)
        loss = model(x, y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        before = model.lm_head.weight.detach().clone()
        for p in model.parameters():
            if p.grad is not None:
                digest.update(p.grad.numpy().tobytes())
        optimizer.step()
        if not torch.isfinite(loss) or norm <= 0 or torch.equal(before, model.lm_head.weight):
            raise ValueError("Ineffective training probe")
        for p in model.parameters():
            digest.update(p.detach().numpy().tobytes())
        trace.append((loss.item(), norm.item(), int(y.ne(-1).sum())))
    model.eval()
    with torch.inference_mode():
        metrics = evaluate_sft_metrics(model, batches("val"), 4, get_token_bytes(tokenizer=tokenizer),
                                       tokenizer.encode_special("<|assistant_end|>"))
    return dict(trace=trace, validation_ce=metrics["target_ce"], bpb=metrics["bpb"],
                validation_tokens=metrics["valid_targets"], fingerprint=digest.hexdigest())


def _dialogues(root):
    """Independent tuple reference for the local sample without behavior labels."""
    for name, split, path in files(root):
        if (name, split) == ("dialogue", "train"):
            with pq.ParquetFile(path) as shard:
                for turns in shard.read(columns=["turns"]).column(0).to_pylist():
                    yield tuple(turns[:len(turns) // 2 * 2])


def benchmark(source, repeat):
    gates = json.loads(Path("runs/strict_cycle.json").read_bytes())["evaluations"]
    cases = [c for gate in gates for c in load_suite(gate["suite"], expected_sha256=gate["sha256"])[0]]
    timings = defaultdict(list)
    report = {}
    with TemporaryDirectory() as folder:
        temp = Path(folder)
        raw = temp / "sample"
        count = sample(source, raw)
        before = fingerprints(raw)
        report["sample"] = dict(rows=count, sha256=exact._digest(before), shards=len(before))
        for iteration in range(repeat + 1):
            with TemporaryDirectory(dir=temp) as attempt:
                outputs = {}
                roots = {}
                for name in (["A", "B", "resume"] if iteration % 2 else ["B", "resume", "A"]):
                    cache = Path(attempt) / name
                    prepare = prepare_view if name == "A" else exact.prepare_exact_view
                    if name == "resume":
                        original = exact._prepare_part

                        def interrupted(work, index, *args):
                            if index == len(before) - 2:
                                raise InterruptedError("After all train shards")
                            return original(work, index, *args)

                        with patch.object(exact, "_prepare_part", interrupted):
                            try:
                                prepare(raw, cache, cases)
                            except InterruptedError:
                                pass
                            else:
                                raise AssertionError("Interruption not reached")
                    start, cpu = time.perf_counter(), time.process_time()
                    root, manifest = prepare(raw, cache, cases)
                    elapsed, used = time.perf_counter() - start, time.process_time() - cpu
                    if iteration:
                        timings[name].append((elapsed, used))
                    outputs[name] = manifest
                    roots[name] = root
                    if iteration == 0:
                        report[name] = dict(stats=manifest["stats"], training=probe(root),
                                            disk_bytes=sum(p.stat().st_size for p in cache.rglob("*") if p.is_file()))
                if outputs["resume"] != outputs["B"] or report["resume"]["training"] != report["B"]["training"]:
                    raise ValueError("Fresh and resumed outputs diverged")
                if iteration == 0:
                    reference = list(dict.fromkeys(_dialogues(roots["A"])))
                    if reference != list(_dialogues(roots["B"])):
                        raise ValueError("Incorrect dialogue representatives or order")
                    first = next((i for i, (a, b) in enumerate(zip(_dialogues(roots["A"]), reference))
                                  if a != b), None)
                    if first is not None:
                        report["first_change"] = first
                        for name, root in roots.items():
                            report[name]["affected"] = probe(root, max(0, first - 2))
                        if report["B"]["affected"] != report["resume"]["affected"]:
                            raise ValueError("Probe diverged after a removed duplicate")
        if fingerprints(raw) != before:
            raise ValueError("Experiment altered sample")
        for name, samples in timings.items():
            wall, cpu = zip(*samples)
            report[name].update(wall_s=wall, cpu_s=cpu, mean_s=mean(wall), sd_s=stdev(wall),
                                cv=stdev(wall) / mean(wall), input_rows_s=count / mean(wall))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, default=Path("data"))
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 2:
        parser.error("--repeat must be at least 2")
    torch.set_num_threads(1)
    print(json.dumps(benchmark(args.source, args.repeat), allow_nan=False, indent=2))
