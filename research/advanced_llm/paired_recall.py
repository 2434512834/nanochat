"""Paired Chinese recall diagnostics on the frozen two snapshots of A1_12k."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re

import torch

from advanced_llm.checkpoint import read, record
from advanced_llm.config import unique
from advanced_llm.evaluation import generate
from advanced_llm.infer import restore

HERE = Path(__file__).resolve()
ARCHIVE = HERE.parent / "benchmarks" / "A1_12k.result.json"
RESULT = "0df3d1008992268a0540c4746bd827be9387789f614da07d7e4daeb5ae45072d"
SNAPSHOTS = {
    2: "32a083a7f671ee100f4daa345a76d1c8971e93d09a62d847e93909ff8ce1052d",
    4: "21c48dc01404789813dde50038692cd56bdcf35ef7fea94e7d5560ac8d4db802",
}
GROUPS = ("copy", "short", "early", "middle", "late", "join", "absent")
VALUES = (("4726", "5938"), ("6243", "3597"), ("8541", "2369"), ("9136", "3852"))
SEED = 2026122401
PROMPTS = "73b8273a5c135ff5d949c634c1f1ef5c9d162d7a78aed7df5d52a7ba10943cb6"
MAX_PROMPT = 12288 - 16


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def background(index):
    rng = random.Random(SEED + index)
    while True:
        room = rng.choice(("东厅", "西廊", "阅览室", "小院", "展厅", "库房"))
        color = rng.choice(("蓝色", "绿色", "白色", "金色", "红色"))
        item = rng.choice(("纸张", "展板", "木架", "软垫", "图册", "挂毯"))
        action = rng.choice(("今天清点", "下周移交", "傍晚封存", "月底更换", "暂时借出"))
        yield f"馆务记录：{room}的{color}{item}{action}。\n"


def build_questions(tok):
    """Move the same evidence block between whole paragraphs. Never splice token IDs."""
    questions = []
    for i, (a, b) in enumerate(VALUES):
        # Alternate the requested entity and the location of its record.
        names = ("青竹", "赤松")
        target = names[i % 2]
        query = f"查找{target}的编号。只输出四位数字，未收录就只写缺失。"
        bridge = f"借展单：本次借展的藏品是{target}。\n"
        linked = "查找本次借展藏品的编号。只输出四位数字，未收录就只写缺失。"
        absent = query.replace(target, "白梅")
        template = "图录：青竹的编号为 {}。\n图录：赤松的编号为 {}。\n"
        # Reserve space for the longest version, including chat delimiters.
        docs = []
        remaining = MAX_PROMPT - len(tok.render_next_turn(bridge + template.format(a, b) + linked)) - 8
        for line in background(i):
            n = len(tok.encode(line))
            if n > remaining:
                break
            remaining -= n
            docs.append(line)
        for side, (x, y) in enumerate(((a, b), (b, a))):
            block = template.format(x, y)
            value = (x, y)[i % 2]
            for group in GROUPS:
                question, answer = query, value
                if group == "copy":
                    text = f"请只抄写以下四位编号。\n{value}"
                elif group == "short":
                    text = block + query
                else:
                    pos = {"early": 5, "middle": 50, "late": 95, "join": 5, "absent": 50}[group]
                    lines = docs.copy()
                    if group == "join":
                        lines.insert(len(docs) * 95 // 100, bridge)
                        question = linked
                    elif group == "absent":
                        question, answer = absent, "缺失"
                    lines.insert(len(docs) * pos // 100, block)
                    text = "".join(lines) + question
                ids = tok.render_next_turn(text)
                # This snapshot uses BOS, user_start, text, user_end, assistant_start.
                require(tok.decode(ids[2:-2]) == text, "Partial or corrupted Unicode prompt")
                require(
                    len(ids) <= MAX_PROMPT and (group in ("copy", "short") or len(ids) >= 12000),
                    "Invalid context budget",
                )
                require(text.count(value) == 1 and ("白梅的编号为" not in text), "Ambiguous evidence")
                start = text.index(value)
                offset = 2 + len(tok.encode(text[:start]))
                require(
                    ids[offset : offset + len(tok.encode(value))] == tok.encode(value), "Offset mismatch"
                )
                questions.append(
                    (
                        dict(
                            group=group,
                            pair=i,
                            side=side,
                            expected=answer,
                            text_sha256=digest(text.encode()),
                            evidence_offset=offset if group != "absent" else None,
                        ),
                        ids,
                    )
                )
    require(len({m["text_sha256"] for m, _ in questions}) == len(questions), "Duplicate prompt")
    return questions


def summarize(rows):
    pairs = defaultdict(dict)
    counts = {group: Counter() for group in GROUPS}
    for row in rows:
        group, i, side = row["group"], row["pair"], row["side"]
        require(group in GROUPS and i in range(len(VALUES)) and side in (0, 1), "Invalid case")
        pair = pairs[group, i]
        require(side not in pair, "Duplicate case")
        pair[side] = row
        answer = "缺失" if group == "absent" else VALUES[i][side ^ (i % 2)]
        require(row["expected"] == answer, "Swapped answer mismatch")
        require("error" not in row and row["stop"] in ("end", "budget"), "Invalid generation")
        require(
            0 <= row["output_tokens"] <= 16 and (row["stop"] == "budget") == (row["output_tokens"] == 16),
            "Inconsistent stop",
        )
        require(0 < row["input_tokens"] <= MAX_PROMPT, "Invalid length")
        pred = row["prediction"].strip()
        c = counts[group]
        c["total"] += 1
        c["exact"] += pred == answer
        c["end"] += row["stop"] == "end"
        c["format"] += bool(re.fullmatch(r"[0-9]{4}|缺失", pred))
        if group != "absent":
            c["contains_number"] += answer in re.findall(r"[0-9]+", pred)
    require(len(rows) == len(GROUPS) * len(VALUES) * 2, "Incomplete suite")
    for (group, _), pair in pairs.items():
        left, right = pair[0], pair[1]
        require(
            left["prompt_sha256"] != right["prompt_sha256"]
            and left["input_tokens"] == right["input_tokens"],
            "Pair length or identity mismatch",
        )
        c = counts[group]
        c["changed_pairs"] += left["prediction"] != right["prediction"]
        c["both_correct"] += all(r["prediction"].strip() == r["expected"] for r in pair.values())
    return {k: dict(v) for k, v in counts.items()}


def check_state(result, step, state, sha):
    require(sha == SNAPSHOTS[step] and state["cursor"] == step, "Wrong checkpoint")
    # The native layer tuple is serialized as a JSON array in the archived training record.
    identity = json.loads(json.dumps(state["identity"], allow_nan=False))
    require(
        identity == result["identity"] and state["steps"] == result["steps"][:step],
        "Not a prefix of the same training run",
    )


def budget(result, step):
    slots = step * 12288  # Pinned single-rank, one sequence per update.
    return dict(
        positions=slots,
        targets=sum(s["labels"] for s in result["steps"][:step]),
        flops_estimate=slots * result["parameters"]["dense_flops_estimate_per_token"],
    )


def reference():
    blob = ARCHIVE.read_bytes()
    require(digest(blob) == RESULT, "Original archive changed")
    return json.loads(blob, object_pairs_hook=unique)


def validate(report):
    result = reference()
    require(report["result"] == RESULT and report["probe"] == digest(HERE.read_bytes()), "Source drift")
    require(report["tokenizer"] == result["identity"]["sources"]["tokenizer"], "Tokenizer drift")
    require(set(report["snapshots"]) == {"2", "4"}, "Incomplete run")
    require(report["seed"] == SEED and report["backend"] == "sdpa-auto", "Protocol drift")
    for step, sha in SNAPSHOTS.items():
        rec = report["snapshots"][str(step)]
        require(rec["checkpoint"] == sha and rec["budget"] == budget(result, step), "Budget drift")
        rows = rec["rows"]
        require(summarize(rows) == rec["scores"], "Score drift")
        keys = [
            (
                r["group"],
                r["pair"],
                r["side"],
                r["prompt_sha256"],
                r["text_sha256"],
                r["input_tokens"],
                r["evidence_offset"],
            )
            for r in rows
        ]
        require(digest(json.dumps(keys).encode()) == PROMPTS, "Prompt drift")


def run(folder, device):
    result = reference()
    require(digest((folder / "result.json").read_bytes()) == RESULT, "Different experiment")
    net, tok, _ = restore(folder, device)
    questions = build_questions(tok)
    report = dict(
        result=RESULT,
        probe=digest(HERE.read_bytes()),
        seed=SEED,
        backend="sdpa-auto",
        tokenizer=result["identity"]["sources"]["tokenizer"],
        device=str(device),
        gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        time=datetime.now(timezone.utc).isoformat(),
        snapshots={},
    )
    for step in SNAPSHOTS:
        state, stamp = read(folder / f"step-{step:06}.json")
        check_state(result, step, state, stamp)
        net.load_state_dict(state["model"], strict=True)
        net.eval()
        rows = [dict(meta, **generate(net, tok, ids)) for meta, ids in questions]
        report["snapshots"][str(step)] = dict(
            checkpoint=stamp, budget=budget(result, step), rows=rows, scores=summarize(rows)
        )
    validate(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.folder is None and args.device is None:
        report = json.loads(args.path.read_bytes(), object_pairs_hook=unique)
        validate(report)
    elif args.folder is not None and args.device is not None:
        report = run(args.folder, torch.device(args.device))
        record(args.path, report)
    else:
        parser.error("Supply both --folder and --device to generate, neither to verify")
    for step, snapshot in report["snapshots"].items():
        print(step, snapshot["budget"], snapshot["scores"])


if __name__ == "__main__":
    main()
