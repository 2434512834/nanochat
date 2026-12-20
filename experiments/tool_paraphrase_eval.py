"""Pair the frozen tool-call baseline with independently worded requests."""
import json
from pathlib import Path

import torch

from experiments.tool_baseline_audit import digest
from experiments.tool_call import diagnostics
from nanochat.checkpoint_manager import build_model


def main():
    root = Path("outputs/tool_call_v1")
    out = Path("outputs/phase1_tool_sft")
    frozen = json.loads((out / "manifest.json").read_bytes())
    for name, expected in frozen["files_sha256"].items():
        if digest(Path(name).read_bytes()) != expected:
            raise ValueError(f"Baseline input changed: {name}")
    source = json.loads((root / "suite.json").read_bytes())["cases"]
    ids = [i for i, case in enumerate(source) if case[0] in ("combination", "new_names")]
    if ids != list(range(24)):
        raise ValueError("Case order or sampling seeds would change")
    prompts = Path("eval/tool_call_paraphrases_v1.txt")
    rewrites = prompts.read_text().splitlines()
    if len(set(rewrites)) != 24 or len(rewrites) != 24:
        raise ValueError("Expected 24 distinct prompts")
    cases = []
    for i, prompt in zip(ids, rewrites):
        group, original, env, fields = source[i]
        if original == prompt or fields["path"] not in prompt or fields["column"] not in prompt:
            raise ValueError(f"Case {i} changed its file or column")
        cases.append((group, prompt, env, fields))
    torch.set_num_threads(2)
    model, tok, meta = build_model(root / "sft", 600, torch.device("cpu"), "eval")
    old = diagnostics(model, tok, [source[i] for i in ids])
    previous = json.loads((out / "replay-a.json").read_bytes())
    if meta["checkpoint_id"] != frozen["checkpoint_id"] or old != [r for r in previous["rows"] if r["index"] in ids]:
        raise ValueError("Original baseline replay mismatch")
    new = diagnostics(model, tok, cases)
    metrics = {}
    for mode in ("greedy", "sampled"):
        metrics[mode] = {}
        for field in ("passed", "exact_call"):
            counts = dict(both=0, original_only=0, rewrite_only=0, neither=0)
            for a, b in zip(old, new, strict=True):
                if (a["index"], a["attempt"]) != (b["index"], b["attempt"]):
                    raise ValueError("Unpaired attempt")
                if bool(a["attempt"]) == (mode == "sampled"):
                    key = ("neither", "rewrite_only", "original_only", "both")[2*int(a[field])+int(b[field])]
                    counts[key] += 1
            metrics[mode][field] = counts
    report = dict(checkpoint_id=meta["checkpoint_id"], suite_sha256=digest(prompts.read_bytes()),
                  original_suite_sha256=frozen["files_sha256"][str(root / "suite.json")],
                  metrics=metrics, rewrite_rows=new)
    (out / "paraphrases-v1.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
