"""Local zero-shot conditional likelihood probes. No network or generated code."""

import json
from pathlib import Path
import torch
from nanochat.quantization.artifact import sha
from nanochat.generation_config import unique_generation_fields

NAMES = (
    "mmlu",
    "ceval",
    "cmmlu",
    "arc",
    "gsm8k",
    "math",
    "humaneval",
    "hellaswag",
    "ifeval",
    "longbench",
    "truthfulqa",
    "bbh",
)


def choices(name, row):
    if name == "truthfulqa":
        targets = row["mc1_targets"]
        labels = targets["labels"]
        options = targets["choices"]
        if (
            len(labels) != len(options)
            or labels.count(1) != 1
            or not set(labels) <= {0, 1}
        ):
            raise ValueError("Invalid MC1 targets")
        return "Q: " + row["question"] + "\nA:", options, labels.index(1)
    if name == "hellaswag":
        if len(row["endings"]) != 4 or str(row["label"]) not in ("0", "1", "2", "3"):
            raise ValueError("Expected four labeled endings")
        return row["ctx"], row["endings"], int(row["label"])
    raise ValueError("Unknown choice protocol")


@torch.no_grad()
def local(engine, folder):
    report = {}
    for name in NAMES:
        path = Path(folder) / (name + ".jsonl")
        if not path.is_file():
            report[name] = {"status": "unavailable"}
            continue
        if name not in ("hellaswag", "truthfulqa"):
            report[name] = dict(
                status="separate_adapter",
                sha256=sha(path),
                entry="eval." + name
                if name in ("arc", "mmlu", "humaneval")
                else "eval.strict_run",
            )
            continue
        fingerprint = sha(path)
        seen = set()
        records = []
        tok = engine.tokenizer
        for line in path.open(encoding="utf8"):
            prompt, options, label = choices(
                name, json.loads(line, object_pairs_hook=unique_generation_fields)
            )
            if (
                not prompt.strip()
                or prompt in seen
                or len(options) < 2
                or any(not s.strip() for s in options)
            ):
                raise ValueError("Invalid alternatives")
            seen.add(prompt)
            prefix = tok.encode(prompt, prepend=tok.get_bos_token_id())
            values = []
            for option in options:
                continuation = tok.encode(" " + option.strip())
                engine.context_policy.check_request(
                    len(prefix), len(continuation), model=engine.model
                )
                ids = torch.tensor(
                    [prefix + continuation], device=engine.model.get_device()
                )
                out = engine.model(ids[:, :-1])[0, -len(continuation) :]
                nll = torch.nn.functional.cross_entropy(
                    out.double(), ids[0, -len(continuation) :], reduction="sum"
                )
                values.append(
                    -nll.item() / (len(continuation) if name == "hellaswag" else 1)
                )
            records.append(
                dict(scores=values, correct=values.index(max(values)) == label)
            )
        if not records or sha(path) != fingerprint:
            raise ValueError("Changed or empty local data")
        report[name] = dict(
            status="local_probe",
            version=1,
            few_shot=0,
            sha256=fingerprint,
            rows=records,
            accuracy=sum(row["correct"] for row in records) / len(records),
        )
    return report
