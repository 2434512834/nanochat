"""Controlled short answer supervision of the frozen native-12K A1 model.

Keep the original trainer and checkpoint source digests intact. The two arms
differ only in prompt wrapping and the supervised terminator.
"""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random

import torch

from advanced_llm.checkpoint import read, record, save, source_id
from advanced_llm.config import unique, validate
from advanced_llm.data import fingerprint, prepare
from advanced_llm.evaluation import evaluate, generate
from advanced_llm.experiment import environment, make_optimizer, step, validate_loss
from advanced_llm.infer import restore
from advanced_llm.model import build
from .paired_recall import RESULT, VALUES, digest, reference, require

PARAGRAPHS = 1030
TENSORS = {
    "native": "175aede85ba80ad68c79687ba434b0cefbc8aa840bf51a32982ef9c8ad5764f3",
    "chat": "96c21f1e47aa493e1d48c94fb95dd78f5a57b702c9856a4f1ec6864485c09b3c",
}
SEED = 2026122402
STEPS, BATCH, WIDTH = 512, 16, 40
ARMS = ("native", "chat")
GROUPS = ("copy", "select", "new_names", "rewrite", "early", "middle", "late")
NAMES = "山木水火日月天云林雪星雨风海光夜"
UNSEEN = "梨松兰春冬秋夏南"
HERE = Path(__file__).resolve()


def hash_rows(rows):
    return digest(json.dumps(rows, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def pool():
    # Four-digit values from both earlier retrieval suites are permanently held out.
    excluded = {v for pair in VALUES for v in pair} | {"1294", "6371"}
    values = [f"{i:04}" for i in range(10000) if f"{i:04}" not in excluded]
    random.Random(SEED).shuffle(values)
    return values[: STEPS * BATCH], values[-32:]


def task(names, values, pick, group, pair):
    a, b = names
    x, y = values
    key = names[pick]
    evidence = f"{a}：{x}，{b}：{y}。\n"
    question = f"{key}对应的数字："
    if group == "copy":
        return f"抄写：{values[pick]}\n答案："
    if group == "rewrite":
        return evidence + f"请写出{key}的四位数："
    if group in ("select", "new_names"):
        return evidence + question
    # Intact paragraphs. For a given pair only the position of the evidence moves.
    docs = context(pair)
    pos = len(docs) * {"early": 5, "middle": 50, "late": 95}[group] // 100
    return "".join(docs[:pos]) + evidence + "".join(docs[pos:]) + question


def context(pair):
    rng = random.Random(SEED + 100 + pair)
    return [
        f"公告：{rng.choice(('餐厅', '茶室', '书店', '画室'))}本周{rng.choice(('开放', '维修', '休息', '整理'))}。\n"
        for _ in range(PARAGRAPHS)
    ]


def training_rows():
    rng = random.Random(SEED + 1)
    values, _ = pool()
    rows = []
    for i in range(0, len(values), 2):
        nums = values[i : i + 2]
        names = rng.sample(NAMES, 2)
        group = "copy" if i % 8 == 0 else "select"
        for pick in (0, 1):
            rows.append((task(names, nums, pick, group, None), nums[pick]))
    rng.shuffle(rows)
    return rows


def questions():
    rng = random.Random(SEED + 2)
    _, values = pool()
    for i in range(16):
        names = rng.sample(NAMES, 2)
        held = rng.sample(UNSEEN, 2)
        for group in GROUPS:
            if group in ("early", "middle", "late") and i >= 4:
                continue
            for side in (0, 1):
                nums = values[2 * i : 2 * i + 2]
                flip_query = i % 2 == 1 and group != "copy"
                pick = (i // 2) % 2
                if side:
                    if flip_query:
                        pick = 1 - pick
                    else:
                        nums = nums[::-1]
                text = task(held if group == "new_names" else names, nums, pick, group, i)
                yield (
                    dict(
                        group=group,
                        pair=i,
                        side=side,
                        flip="query" if flip_query else "value",
                        body=digest(text.encode()),
                        expected=nums[pick],
                    ),
                    text,
                )


def render(tok, text, arm):
    if arm == "native":
        ids = [tok.get_bos_token_id()] + tok.encode(text)
        end, plain = tok.encode("\n"), ids[1:]
    else:
        require(arm == "chat", "Unknown arm")
        ids = tok.render_next_turn(text)
        end, plain = [tok.encode_special("<|assistant_end|>")], ids[2:-2]
    require(len(end) == 1 and tok.decode(plain) == text, "Tokenizer drift")
    return ids, end[0]


def batches(tok, rows, arm):
    x = torch.full((len(rows), WIDTH), tok.get_bos_token_id(), dtype=torch.long)
    y = torch.full_like(x, -1)
    for j, (text, answer) in enumerate(rows):
        ids, end = render(tok, text, arm)
        digits = tok.encode(answer)
        require(
            len(answer) == len(digits) == 4
            and digits == list(answer.encode())
            and answer.isascii()
            and answer.isdigit(),
            "Expected four digit tokens",
        )
        n = len(ids)
        require(n + 4 <= WIDTH, "Partial answer")
        x[j, : n + 4] = torch.tensor(ids + digits)
        y[j, n - 1 : n + 4] = torch.tensor(digits + [end])
    require(
        len(rows) > 0 and len(rows) % BATCH == 0 and (y.ne(-1).sum(-1) == 5).all(), "Incomplete supervision"
    )
    return x.view(-1, BATCH, WIDTH), y.view(-1, BATCH, WIDTH)


class Capture:
    """Use the original greedy loop, recording exact token IDs before decoding."""

    def __init__(self, tok, terminal):
        self.tok = tok
        self.terminal = terminal
        self.raw = None

    def encode_special(self, key):
        require(key == "<|assistant_end|>", "Unexpected generation control")
        return self.terminal

    def decode(self, tokens):
        self.raw = list(tokens)
        return self.tok.decode(tokens)


def predict(net, tok, arm, suite):
    net.eval()
    rows = []
    for meta, text in suite:
        ids, end = render(tok, text, arm)
        capture = Capture(tok, end)
        prediction = generate(net, capture, ids)
        require(capture.raw is not None and "error" not in prediction, "Generation failed")
        rows.append(dict(meta, **prediction, ids=capture.raw, terminal=end))
    return rows


def score(rows, arm):
    expected = list(questions())
    require(len(rows) == len(expected), "Incomplete predictions")
    results = {g: Counter() for g in GROUPS}
    previous = None
    for row, (case, _) in zip(rows, expected, strict=True):
        require(all(row[k] == v for k, v in case.items()), "Unexpected case")
        raw = row["ids"]
        end = row["terminal"]
        require(arm in ARMS and end == (10 if arm == "native" else 260), "Wrong terminator")
        require(all(type(x) is int and 0 <= x < 13000 and x != end for x in raw), "Bad token")
        require(
            len(raw) == row["output_tokens"] <= 16
            and row["stop"] == ("budget" if len(raw) == 16 else "end"),
            "Inconsistent termination",
        )
        group = row["group"]
        if group in ("early", "middle", "late"):
            require(11800 <= row["input_tokens"] <= 12272, "Long input outside range")
        else:
            require(0 < row["input_tokens"] <= WIDTH, "Invalid short prompt")
        digits = list(case["expected"].encode())
        ok = raw == digits and row["stop"] == "end"
        c = results[group]
        c["n"] += 1
        c["strict"] += ok
        c["first_four"] += raw[:4] == digits
        c["terminated"] += row["stop"] == "end"
        c["format"] += len(raw) == 4 and all(48 <= x <= 57 for x in raw)
        if row["side"]:
            other, good = previous
            require(
                other["input_tokens"] == row["input_tokens"]
                and other["prompt_sha256"] != row["prompt_sha256"],
                "Unmatched prompts",
            )
            c["both"] += good and ok
            c[case["flip"] + "_both"] += good and ok
            c["changed"] += raw != other["ids"]
        previous = row, ok
    return {k: dict(v) for k, v in results.items()}


def verify(report):
    require(report["probe"] == digest(HERE.read_bytes()) and report["base"] == RESULT, "Source drift")
    require(set(report["arms"]) == set(ARMS), "Missing arm")
    parent = reference()
    require(report["seed"] == SEED and report["training"] == hash_rows(training_rows()), "Training drift")
    require(report["recipe"] == json.loads(json.dumps(asdict(recipe_for(parent)))), "Recipe drift")
    for arm, part in report["arms"].items():
        identity = part["identity"]
        require(identity["parent"] == parent["checkpoint"] and identity["arm"] == arm, "Parent drift")
        require(
            identity["tokenizer"] == parent["identity"]["sources"]["tokenizer"]
            and identity["probe"] == report["probe"]
            and identity["source"] == parent["identity"]["source_code"]
            and identity["data"] == TENSORS[arm]
            and identity["config"] == report["recipe"]
            and identity["width"] == WIDTH
            and identity["stage"] == "copy_diagnostic",
            "Identity drift",
        )
        require(
            len(set(part["checkpoints"])) == 2 and all(len(x) == 64 for x in part["checkpoints"]), "Saves"
        )
        require(len(part["history"]) == STEPS, "Step count")
        for i, log in enumerate(part["history"], 1):
            require(
                log["step"] == i
                and log["labels"] == 5 * BATCH
                and log["changed_tensors"] > 0
                and log["optimizer_states"] > 0,
                "Invalid update",
            )
            for key in ("objective", "gradient_before_clip", "update_norm", "lr"):
                require(math.isfinite(log[key]) and log[key] > 0, "Invalid scalar")
        for key in ("before", "after"):
            rec = part[key]
            require(score(rec["rows"], arm) == rec["scores"], "Score drift")
            require(len(rec["zh"]) == 15 and math.isfinite(rec["validation"]), "Incomplete controls")
        require(
            [(r["prompt_sha256"], r["input_tokens"]) for r in part["before"]["rows"]]
            == [(r["prompt_sha256"], r["input_tokens"]) for r in part["after"]["rows"]],
            "Prompt drift",
        )


def recipe_for(parent):
    # This probe calls the optimizer kernel directly. The parent launcher and its
    # dataset flags are never used as a dispatcher for synthetic supervision.
    base = validate(parent["identity"]["config"])
    return validate(
        replace(
            base,
            training=replace(
                base.training,
                seed=SEED,
                steps=STEPS,
                warmup=24,
                micro_batch=BATCH,
                lr=0.0015,
                save_every=STEPS // 2,
            ),
            evaluation=replace(base.evaluation, long_tasks=False),
        )
    )


def assess(net, tok, arm, suite, val):
    rows = predict(net, tok, arm, suite)
    return dict(
        rows=rows, scores=score(rows, arm), zh=evaluate(net, tok), validation=validate_loss(net, val)
    )


def run(folder, dataset, out, device):
    require(
        int(os.getenv("WORLD_SIZE", 1)) == 1
        and "LOCAL_RANK" not in os.environ
        and "RANK" not in os.environ,
        "Single process only",
    )
    require(
        device.type == "cuda" and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
        "One BF16 GPU required",
    )
    parent = reference()
    require(digest((folder / "result.json").read_bytes()) == RESULT, "Unexpected parent")
    base, tok, sha = restore(folder, device)
    require(sha == parent["checkpoint"], "Parent mismatch")
    recipe = recipe_for(parent)
    _, (base_x, _), valid, sources = prepare(dataset, base.recipe)
    require(sources == parent["identity"]["sources"], "Parent data drift")
    val = tuple(t.to(device) for t in valid)
    out.mkdir(parents=True, exist_ok=False)
    rows, suite = training_rows(), list(questions())
    held = {m["expected"] for m, _ in suite}
    require(not held.intersection(a for _, a in rows), "Target overlap")
    require(not {q for q, _ in rows}.intersection(q for _, q in suite), "Question overlap")
    original = "\n".join(tok.decode(t.tolist()) for t in base_x.flatten(0, 1))
    require(not any(q in original for _, q in suite), "Parent question overlap")
    report = dict(
        probe=digest(HERE.read_bytes()),
        base=RESULT,
        seed=SEED,
        recipe=asdict(recipe),
        training=hash_rows(rows),
        time=datetime.now(timezone.utc).isoformat(),
        arms={},
    )
    for arm in ARMS:
        torch.manual_seed(SEED)
        net = build(recipe, device)
        net.load_state_dict(base.state_dict(), strict=True)
        opt = make_optimizer(net)
        cpu = batches(tok, rows, arm)
        require(fingerprint(cpu) == TENSORS[arm], "Unexpected training tensor")
        batch = tuple(x.to(device) for x in cpu)
        identity = dict(
            arm=arm,
            stage="copy_diagnostic",
            config=asdict(recipe),
            parent=sha,
            probe=report["probe"],
            source=source_id(recipe),
            tokenizer=sources["tokenizer"],
            data=fingerprint(cpu),
            width=WIDTH,
            environment=environment(device),
        )
        root = out / arm
        root.mkdir()
        record(root / "identity.json", identity)
        before = assess(net, tok, arm, suite, val)
        record(root / "before.json", before)
        torch.cuda.reset_peak_memory_stats()
        history, saves = [], []
        for i in range(STEPS):
            history.append(step(net, opt, batch, i))
            if (i + 1) % recipe.training.save_every == 0:
                path, stamp = save(root, net, opt, identity, history)
                saves.append(stamp)
        peak = torch.cuda.max_memory_allocated()
        state, stamp = read(path)
        require(
            stamp == saves[-1] and state["identity"] == identity and state["steps"] == history,
            "Reload drift",
        )
        restored = build(recipe, device)
        restored.load_state_dict(state["model"], strict=True)
        reloaded = restored.state_dict()
        require(all(torch.equal(v, reloaded[k]) for k, v in net.state_dict().items()), "Parameter drift")
        after = assess(restored, tok, arm, suite, val)
        part = dict(
            identity=identity,
            history=history,
            checkpoints=saves,
            peak_allocated=peak,
            flops_per_slot=net.estimate_flops(sequence_len=WIDTH),
            before=before,
            after=after,
        )
        record(root / "report.json", part)
        report["arms"][arm] = part
        del opt, net, batch, state, restored, reloaded
    report = json.loads(json.dumps(report, allow_nan=False))
    verify(report)
    record(out / "report.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--parent", type=Path)
    p.add_argument("--dataset", type=Path)
    args = p.parse_args()
    if args.parent is not None and args.dataset is not None:
        run(args.parent, args.dataset, args.path, torch.device("cuda"))
    elif args.parent is None and args.dataset is None:
        verify(json.loads(args.path.read_bytes(), object_pairs_hook=unique))
        print("Both arms verified")
    else:
        p.error("Supply both parent and dataset to train, or neither to verify")


if __name__ == "__main__":
    main()
