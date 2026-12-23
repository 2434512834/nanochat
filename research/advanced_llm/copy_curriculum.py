"""Follow-up copy practice on varying contexts, kept separate from the matched A/B."""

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
from . import copy_transfer as t
from . import prompt_copy as pc
from . import copy_replay as replay

HERE = Path(__file__).resolve()
PRIOR = "0a07f27459d55fc9249e7f76af47ad4602bbb766b28fd6c57fa049ff6e314f5b"
SEED = 2026122406
EPOCHS = 6
TOTAL = pc.STEPS * EPOCHS


def practice(epoch):
    rng = random.Random(SEED + epoch)
    vals = pc.pool()[0]
    rng.shuffle(vals)
    examples = []
    for j in range(0, len(vals), 16):
        batch = vals[j : j + 16]
        names = rng.sample(pc.NAMES, 2)
        query = rng.choice(t.LOOKUP)
        body = f"{names[0]}：{batch[0]}，{names[1]}：{batch[1]}。\n"
        examples.extend((body + query.format(k), v) for k, v in zip(names, batch[:2], strict=True))
        for i, v in enumerate(batch[2:]):
            verb = rng.choice(("照写", "复述", "复制", "记下", "抄录", "重写", "输出", "读出"))
            noun = rng.choice(("号码", "编码", "四位数", "数串", "卡号", "数字", "编号"))
            prefix = rng.choice(("", "请", "现在", "接下来", "请你", "直接", "只需")) + verb + noun
            text = prefix + rng.choice(("：", "\n", "。\n", "：\n", " ")) + v
            if i < 2:
                text = t.COPY[0].format(v)
            elif i < 7:
                text += rng.choice(
                    (
                        "。",
                        "\n",
                        "\n回答：",
                        "，请复制。",
                        "。照写一遍。",
                        "，请复述。",
                        "。照录。",
                        "，写下来。",
                    )
                )
            examples.append((text, v))
    return examples


def fresh():
    excluded = {m["expected"] for m, _ in list(t.copy_suite()) + list(pc.questions())}
    excluded.update(pc.pool()[0])
    excluded.update(("1294", "6371"))
    values = random.Random(SEED + 100).sample(
        [f"{i:04}" for i in range(10000) if f"{i:04}" not in excluded], 64
    )
    for v in values:
        for name, text in (
            ("last", f"把下方序号照原样写出。\n{v}"),
            ("trailing", f"序号是{v}，原样给我。"),
        ):
            yield dict(test=name, expected=v, body=pc.digest(text.encode())), text


def check_fresh(rows):
    cases = list(fresh())
    pc.require(len(rows) == len(cases), "Incomplete confirmation")
    scores = {"last": 0, "trailing": 0}
    for r, (m, _) in zip(rows, cases, strict=True):
        ids = r["ids"]
        pc.require(
            all(r[k] == v for k, v in m.items())
            and r["terminal"] == 260
            and len(ids) == r["output_tokens"] <= 16
            and r["stop"] == ("end" if len(ids) < 16 else "budget")
            and all(type(x) is int and 0 <= x < 13000 and x != 260 for x in ids),
            "Confirmation drift",
        )
        scores[m["test"]] += int(ids == list(m["expected"].encode()) and r["stop"] == "end")
    return scores


def schedule():
    r = t.setup()
    return validate(replace(r, training=replace(r.training, steps=TOTAL, save_every=TOTAL // 2, lr=0.001)))


def previous():
    data = (HERE.parent / "benchmarks" / "A1_copy_transfer.json").read_bytes()
    pc.require(pc.digest(data) == PRIOR, "Wrong transfer archive")
    report = json.loads(data, object_pairs_hook=unique)
    t.verify(report)
    return report["arms"]["varied"]


def verify(report):
    start = previous()
    meta = report["identity"]
    pc.require(
        meta["parent"] == start["saves"][-1]
        and meta["source"] == pc.digest(HERE.read_bytes())
        and meta["config"] == json.loads(json.dumps(asdict(schedule())))
        and meta["seed"] == SEED
        and meta["epochs"] == [pc.hash_rows(practice(i)) for i in range(EPOCHS)],
        "Identity drift",
    )
    pc.require(len(report["trace"]) == TOTAL and len(set(report["saves"])) == 2, "Missing steps")
    for i, log in enumerate(report["trace"], 1):
        pc.require(
            log[0] == i and log[1] == 90 and all(math.isfinite(x) and x > 0 for x in log[2:]),
            "Invalid step",
        )
    after = report["after"]
    pc.require(
        t.score(report["copies"]) == report["copy_scores"]
        and pc.score(after["rows"], "chat") == after["scores"]
        and len(after["zh"]) == 15
        and math.isfinite(after["validation"]),
        "Scores changed",
    )
    for rows, original in [(report["copies"], start["rows"]), (after["rows"], start["after"]["rows"])]:
        pc.require(
            [q["prompt_sha256"] for q in rows] == [q["prompt_sha256"] for q in original], "Prompt mismatch"
        )
    for k in ("before", "final"):
        pc.require(check_fresh(report[k]) == report[k + "_scores"], "Incorrect confirmation")
    pc.require(
        [q["prompt_sha256"] for q in report["before"]] == [q["prompt_sha256"] for q in report["final"]],
        "Changed confirmation prompt",
    )


def run(start, dataset, out):
    pc.require(
        torch.cuda.device_count() == 1
        and torch.cuda.is_bf16_supported()
        and int(os.getenv("WORLD_SIZE", 1)) == 1
        and "RANK" not in os.environ
        and "LOCAL_RANK" not in os.environ,
        "Single GPU required",
    )
    device = torch.device("cuda")
    r = schedule()
    prev = previous()
    state, stamp = read(start)
    initial = state["identity"]
    orig = pc.reference()["identity"]
    tok, train, val, sources = prepare(dataset, validate(orig["config"]))
    pc.require(
        stamp == prev["saves"][-1]
        and state["cursor"] == replay.N
        and json.loads(json.dumps(initial)) == prev["identity"]
        and orig["sources"] == sources
        and environment(device) == initial["environment"]
        and source_id(r) == initial["source"],
        "Wrong start",
    )
    del state
    out.mkdir(parents=True, exist_ok=False)
    suite = list(t.copy_suite())
    confirmation = list(fresh())
    lookup = list(pc.questions())
    questions = suite + confirmation + lookup
    reserved = {m["expected"] for m, _ in questions}
    texts = {q for _, q in questions}
    digests = []
    data = []
    aux, _ = replay.mix(pc.batches(tok, pc.training_rows(), "chat"), train, tok.get_bos_token_id(), "lccc")
    for i in range(EPOCHS):
        rows = practice(i)
        pc.require(
            sorted(v for _, v in rows) == sorted(pc.pool()[0])
            and not any(q in texts or v in reserved for q, v in rows),
            "Overlap",
        )
        data.append(pc.batches(tok, rows, "chat"))
        digests.append(pc.hash_rows(rows))
    batch = tuple(
        torch.cat([torch.cat([b[j] for b in data]), aux[j][:, 16:].repeat(2, 1, 1)], dim=1)
        for j in range(2)
    )
    identity = dict(
        config=asdict(r),
        stage="copy_curriculum",
        parent=stamp,
        source=pc.digest(HERE.read_bytes()),
        seed=SEED,
        epochs=digests,
        training=fingerprint(batch),
        environment=environment(device),
    )
    record(out / "identity.json", identity)
    batch = tuple(x.to(device) for x in batch)
    model = build(r, device)
    opt = make_optimizer(model)
    restore(start, model, opt, initial)
    pc.require(all(int(s["step"]) == 3584 for s in opt.state.values()), "Incorrect optimizer")
    before = pc.predict(model, tok, "chat", confirmation)
    history, saves = [], []
    torch.cuda.reset_peak_memory_stats()
    for i in range(TOTAL):
        history.append(step(model, opt, batch, i))
        if (i + 1) % r.training.save_every == 0:
            path, sha = save(out, model, opt, identity, history)
            saves.append(sha)
    peak = torch.cuda.max_memory_allocated()
    state, sha = read(path)
    pc.require(
        sha == saves[-1]
        and state["identity"] == identity
        and state["steps"] == history
        and all(int(s["step"]) == 3584 + TOTAL for s in state["optimizer"]["state"].values()),
        "Reload drift",
    )
    checked = build(r, device)
    checked.load_state_dict(state["model"], strict=True)
    weights = checked.state_dict()
    pc.require(all(torch.equal(v, weights[k]) for k, v in model.state_dict().items()), "Wrong weights")
    copies = pc.predict(checked, tok, "chat", suite)
    final = pc.predict(checked, tok, "chat", confirmation)
    after = pc.assess(checked, tok, "chat", lookup, tuple(v.to(device) for v in val))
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
    report = dict(
        identity=identity,
        saves=saves,
        peak=peak,
        trace=[[row[k] for k in fields] for row in history],
        before=before,
        before_scores=check_fresh(before),
        final=final,
        final_scores=check_fresh(final),
        copies=copies,
        copy_scores=t.score(copies),
        after=after,
    )
    report = json.loads(json.dumps(report, allow_nan=False))
    verify(report)
    record(out / "report.json", report)
    print(report["copy_scores"], report["before_scores"], report["final_scores"], after["validation"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--start", type=Path)
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    if args.start and args.dataset:
        run(args.start, args.dataset, args.path)
    elif not args.start and not args.dataset:
        verify(json.loads(args.path.read_bytes(), object_pairs_hook=unique))
        print("Curriculum verified")
    else:
        parser.error("Supply both start and dataset or neither")
