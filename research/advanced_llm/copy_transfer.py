"""Matched continuation from the frozen chat+LCCC checkpoint. No evaluation examples in training."""

import argparse
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import random

import torch

from advanced_llm.checkpoint import read, record, restore, save, source_id
from advanced_llm.config import unique, validate
from advanced_llm.data import fingerprint, prepare
from advanced_llm.experiment import environment, make_optimizer, step
from advanced_llm.model import build
from . import confirm_copy as confirm
from . import copy_replay as replay
from . import prompt_copy as pc

HERE = Path(__file__).resolve()
SEED = 2026122404
ORIGINAL = "8a4d2d4cece9bc03d91ac3774fdd87970700f7d3d07f235cb536ff3a4f7790c2"
ARMS = ("control", "varied")
COPY = (
    "抄写：{}\n答案：",
    "照写这一串：{}",
    "照录卡号。\n{}",
    "将数字复制一遍：\n{}",
    "只写这组数：{}",
    "请复述所给的号码。\n{}",
    "编号是{}，请照写。",
    "复制{}\n结果：",
)
LOOKUP = (
    "{}对应的数字：",
    "{}对应的数字：",
    "请给出{}的数值：",
    "写下{}的号码：",
    "哪组数属于{}？",
    "请抄出{}的四位数字：",
)


def varied_rows():
    """Each batch contains two copy pairs and six paired lookups on the same evidence."""
    rng = random.Random(SEED)
    values = pc.pool()[0]
    pairs = list(zip(values[::2], values[1::2], strict=True))
    rng.shuffle(pairs)
    rows = []
    for i, values in enumerate(pairs):
        names = rng.sample(pc.NAMES, 2)
        if i % 8 < 2:
            form = rng.choice(COPY)
            texts = [form.format(x) for x in values]
        else:
            form = rng.choice(LOOKUP)
            body = f"{names[0]}：{values[0]}，{names[1]}：{values[1]}。\n"
            texts = [body + form.format(x) for x in names]
        pair = list(zip(texts, values, strict=True))
        rng.shuffle(pair)
        rows.extend(pair)
    return rows


def copy_suite():
    blob = (HERE.parent / "benchmarks" / "A1_paired_recall.json").read_bytes()
    pc.require(pc.digest(blob) == ORIGINAL, "Original questions changed")
    old = json.loads(blob, object_pairs_hook=unique)["snapshots"]["4"]["rows"]
    for r in old:
        if r["group"] == "copy":
            yield (
                dict(test="original", expected=r["expected"], prompt_sha256=r["prompt_sha256"]),
                "请只抄写以下四位编号。\n" + r["expected"],
            )
    reserved = set(pc.pool()[0]) | set(pc.pool()[1]) | {"1294", "6371"}
    reserved.update(v for pair in pc.VALUES for v in pair)
    for meta, text in confirm.fresh():
        reserved.add(meta["expected"])
        if meta["group"] == "copy":
            yield dict(test="fixed", expected=meta["expected"]), text
    codes = random.Random(SEED + 1).sample(
        [f"{i:04}" for i in range(10000) if f"{i:04}" not in reserved], 64
    )
    for value in codes:
        for name, form in (("end", "原样返回下面的编号。\n{}"), ("suffix", "条码为{}。请原样返回。")):
            yield dict(test=name, expected=value), form.format(value)


def score(rows):
    suite = list(copy_suite())
    pc.require(len(rows) == len(suite), "Incomplete copy suite")
    result = {}
    for row, (case, _) in zip(rows, suite, strict=True):
        pc.require(all(row[k] == v for k, v in case.items()), "Wrong question")
        ids = row["ids"]
        pc.require(
            row["terminal"] == 260
            and row["output_tokens"] == len(ids) <= 16
            and row["stop"] == ("budget" if len(ids) == 16 else "end")
            and all(type(x) is int and 0 <= x < 13000 and x != 260 for x in ids),
            "Bad generation",
        )
        exact = ids == list(case["expected"].encode())
        if exact:
            pc.require(row["prediction"] == case["expected"], "Decode mismatch")
        counts = result.setdefault(case["test"], dict(total=0, strict=0, text=0))
        counts["total"] += 1
        counts["strict"] += int(exact and row["stop"] == "end")
        counts["text"] += int(row["prediction"].strip() == case["expected"])
    return result


def setup():
    r = replay.configured()
    return validate(replace(r, training=replace(r.training, lr=0.0008)))


def verify(report):
    prior = confirm.frozen()
    pc.require(
        report["source"] == pc.digest(HERE.read_bytes()) and report["seed"] == SEED, "Source changed"
    )
    pc.require(
        set(report["arms"]) == set(ARMS) and set(report["before"]) == set(prior), "Missing conditions"
    )
    prompts = []
    for arm, b in report["before"].items():
        pc.require(
            b["parent"] == prior[arm]["checkpoints"][-1] and score(b["rows"]) == b["scores"], "Baseline"
        )
        prompts.append([r["prompt_sha256"] for r in b["rows"]])
    pc.require(len({v["identity"]["aux"] for v in report["arms"].values()}) == 1, "Auxiliary drift")
    for arm, b in report["arms"].items():
        ident = b["identity"]
        pc.require(
            ident["parent"] == prior["lccc"]["checkpoints"][-1]
            and ident["arm"] == arm
            and ident["probe"] == report["source"]
            and ident["config"] == json.loads(json.dumps(asdict(setup())))
            and ident["core"] == pc.hash_rows(pc.training_rows() if arm == "control" else varied_rows()),
            "Training drift",
        )
        pc.require(len(b["trace"]) == replay.N and len(set(b["saves"])) == 2, "Missing steps")
        for i, (number, labels, loss, grad, delta, changed, states, elapsed) in enumerate(b["trace"], 1):
            pc.require(
                number == i
                and labels == 90
                and changed > 0
                and states > 0
                and all(math.isfinite(s) and s > 0 for s in (loss, grad, delta, elapsed)),
                "Invalid update",
            )
        after = b["after"]
        pc.require(
            score(b["rows"]) == b["scores"]
            and pc.score(after["rows"], "chat") == after["scores"]
            and len(after["zh"]) == 15
            and math.isfinite(after["validation"]),
            "Score mismatch",
        )
        pc.require(
            [r["prompt_sha256"] for r in after["rows"]]
            == [r["prompt_sha256"] for r in prior["lccc"]["after"]["rows"]],
            "Selection drift",
        )
        prompts.append([r["prompt_sha256"] for r in b["rows"]])
    pc.require(
        len(set(prompts[0])) == len(prompts[0]) and all(p == prompts[0] for p in prompts), "Prompt drift"
    )


def run(root, dataset, out):
    pc.require(
        torch.cuda.device_count() == 1
        and torch.cuda.is_bf16_supported()
        and int(os.getenv("WORLD_SIZE", 1)) == 1
        and "LOCAL_RANK" not in os.environ
        and "RANK" not in os.environ,
        "Require one standalone BF16 GPU",
    )
    dev = torch.device("cuda")
    prior = confirm.frozen()
    original = pc.reference()["identity"]
    recipe = setup()
    tok, train, val, sources = prepare(dataset, validate(original["config"]))
    pc.require(
        sources == original["sources"] and source_id(recipe) == original["source_code"],
        "Source or corpus drift",
    )
    val = tuple(v.to(dev) for v in val)
    copies = list(copy_suite())
    lookup = list(pc.questions())
    forbidden = {m["expected"] for m, _ in copies + lookup}
    texts = {q for _, q in copies + lookup}
    out.mkdir(parents=True, exist_ok=False)
    report = dict(source=pc.digest(HERE.read_bytes()), seed=SEED, before={}, arms={})
    parents = {}
    for key in ("synthetic", "lccc"):
        start = root / key / f"step-{replay.N:06}.json"
        state, stamp = read(start)
        init = state["identity"]
        pc.require(
            stamp == prior[key]["checkpoints"][-1]
            and state["cursor"] == replay.N
            and json.loads(json.dumps(init)) == prior[key]["identity"]
            and init["environment"] == environment(dev),
            "Different start",
        )
        parents[key] = (start, stamp, init)
        net = build(recipe, dev)
        net.load_state_dict(state["model"], strict=True)
        rows = pc.predict(net, tok, "chat", copies)
        report["before"][key] = dict(parent=stamp, rows=rows, scores=score(rows))
        del net, state
    record(out / "baseline.json", report["before"])
    start, stamp, init = parents["lccc"]
    common = None
    for arm in ARMS:
        folder = out / arm
        folder.mkdir()
        core = pc.training_rows() if arm == "control" else varied_rows()
        pc.require(
            sorted(a for _, a in core) == sorted(pc.pool()[0])
            and not any(q in texts or a in forbidden for q, a in core),
            "Leakage or pool mismatch",
        )
        main = pc.batches(tok, core, "chat")
        batch, _ = replay.mix(main, train, tok.get_bos_token_id(), "lccc")
        aux = fingerprint(tuple(t[:, 16:] for t in batch))
        pc.require(common is None or common == aux, "Different auxiliary rows")
        common = aux
        identity = dict(
            stage="copy_transfer",
            arm=arm,
            parent=stamp,
            probe=report["source"],
            source=source_id(recipe),
            core=pc.hash_rows(core),
            data=fingerprint(batch),
            aux=aux,
            tokenizer=sources["tokenizer"],
            config=asdict(recipe),
            environment=environment(dev),
        )
        record(folder / "identity.json", identity)
        batch = tuple(t.to(dev) for t in batch)
        net = build(recipe, dev)
        opt = make_optimizer(net)
        history = restore(start, net, opt, init)
        pc.require(
            len(history) == replay.N and all(int(s["step"]) == 2048 for s in opt.state.values()),
            "AdamW cursor",
        )
        logs, saves = [], []
        torch.cuda.reset_peak_memory_stats()
        for i in range(replay.N):
            logs.append(step(net, opt, batch, i))
            if (i + 1) % recipe.training.save_every == 0:
                path, sha = save(folder, net, opt, identity, logs)
                saves.append(sha)
        peak = torch.cuda.max_memory_allocated()
        state, sha = read(path)
        pc.require(
            sha == saves[-1]
            and state["identity"] == identity
            and state["steps"] == logs
            and all(int(s["step"]) == 2048 + replay.N for s in state["optimizer"]["state"].values()),
            "Restore",
        )
        model = build(recipe, dev)
        model.load_state_dict(state["model"], strict=True)
        reloaded = model.state_dict()
        pc.require(
            all(torch.equal(t, reloaded[k]) for k, t in net.state_dict().items()), "Reloaded weights"
        )
        rows = pc.predict(model, tok, "chat", copies)
        after = pc.assess(model, tok, "chat", lookup, val)
        fields = (
            "step",
            "labels",
            "objective",
            "gradient_before_clip",
            "update_norm",
            "changed_tensors",
            "optimizer_states",
            "event_s",
        )
        report["arms"][arm] = dict(
            identity=identity,
            rows=rows,
            scores=score(rows),
            after=after,
            saves=saves,
            trace=[[r[k] for k in fields] for r in logs],
            peak=peak,
            flops_per_position=net.estimate_flops(sequence_len=pc.WIDTH),
        )
        record(folder / "outcome.json", report["arms"][arm])
        print(arm, score(rows), after["validation"], flush=True)
        del net, model, reloaded, opt, state, batch
    report = json.loads(json.dumps(report, allow_nan=False))
    verify(report)
    record(out / "report.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--dataset", type=Path)
    args = p.parse_args()
    if args.root and args.dataset:
        run(args.root, args.dataset, args.path)
    elif not args.root and not args.dataset:
        verify(json.loads(args.path.read_bytes(), object_pairs_hook=unique))
        print("Copy transfer verified")
    else:
        p.error("Supply both root and dataset or neither")
