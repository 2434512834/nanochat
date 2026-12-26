"""Free generation reads the public prompt file only. Score it in a separate process."""

from pathlib import Path
import os
from runner import O, Z, DEVICE, build_model, resolve_precision_policy, json
from data.zh_skills.free import responses
from data.zh_skills.prompt_io import put, prompts
from eos import score, dataset
import sys


def evaluate_checkpoint(source, step, dtype):
    args = (
        {"precision_policy": resolve_precision_policy(DEVICE, dtype)}
        if dtype != "default"
        else {}
    )
    m, t, meta = build_model(
        O.parent / source, step, DEVICE, "eval", attention_backend="sdpa", **args
    )
    key = source + "_" + dtype
    rows = prompts(Path(os.environ["PUBLIC"]), "test", True)
    generated = list(responses(m, t, rows, DEVICE, 96))
    put(O / (key + ".jsonl"), generated)
    results = dict(
        n=len(rows),
        dtype=str(m.compute_dtype),
        empty=sum(not v["output"] for v in generated),
        finished=sum(v["finished"] for v in generated),
        uid=meta["checkpoint_id"],
    )
    print(key, results, flush=True)
    if dtype == "float32":
        _, data = dataset(t, Z / "dataset/sft/validation.jsonl")
        results["validation"] = score(m, t, data)
    (O / (key + "_stats.json")).write_text(json.dumps(results))


if __name__ == "__main__":
    evaluate_checkpoint(sys.argv[1], int(sys.argv[2]), sys.argv[3])
