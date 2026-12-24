"""Collect one native model's outputs from a public suite, or score saved outputs separately."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.text_lab.benchmark import bench


def public_suite(directory):
    contract = bench.parse((directory/"contract.json").read_bytes())
    digest = contract.pop("contract_id")
    raw = (directory/"prompts.jsonl").read_bytes()
    if (bench.sha(bench.canonical(contract)) != digest or bench.sha(raw) != contract["prompts_sha256"]
            or contract["version"] != bench.VERSION or contract["system"] != bench.SYSTEM
            or contract["mode"] != "model_only" or contract["max_tool_calls"] != 0
            or contract["tool_spec_sha256"] is not None or contract["attempts"] != 1
            or contract["fresh_session_per_question"] is not True
            or type(contract["max_output_tokens"]) is not int or contract["max_output_tokens"] < 1):
        raise ValueError("Invalid or unsupported benchmark contract")
    items = bench.rows(raw)
    if not items or len({x["id"] for x in items}) != len(items) or len(items) != contract["n"]:
        raise ValueError("Invalid question count or duplicate IDs")
    for row in items:
        if set(row) != {"id", "prompt"} or row["id"] != bench.sha(row["prompt"].encode("utf8"))[:24]:
            raise ValueError("Unexpected public prompt content or ID")
    return dict(contract, contract_id=digest), items


def collect(args):
    import torch
    from nanochat.checkpoint_manager import build_model
    from nanochat.engine import Engine
    from eval.fixed_scoring import collect_generation

    c, items = public_suite(args.public)
    model, tok, meta = build_model(args.checkpoint, args.step, torch.device(args.device), "eval",
                                   attention_backend=args.backend)
    engine = Engine(model, tok)
    budget = c["max_output_tokens"]
    prompts = [tok.render_next_turn(row["prompt"], system_text=c["system"]) for row in items]
    engine.context_policy.check_request(max(map(len, prompts)), budget, model=model)
    reasons = Counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    with NamedTemporaryFile(dir=args.output.parent) as tmp:
        for row, prompt in zip(items, prompts, strict=True):
            r = collect_generation(engine, prompt, tok, max_tokens=budget, enable_tools=False)
            reasons[r["finish_reason"]] += 1
            tmp.write(bench.canonical(dict(id=row["id"], role="nanochat", model=meta["checkpoint_id"],
                                           contract_id=c["contract_id"], mode=c["mode"],
                                           answer=r["completion"], finish_reason=r["finish_reason"],
                                           tool_calls=0)) + b"\n")
        tmp.flush()
        Path(args.output).hardlink_to(tmp.name)
    print(json.dumps(dict(contract=c["contract_id"], model=meta["checkpoint_id"], finishes=reasons)))


def score(suite, path, baseline=None):
    c, ids, families = bench.load_suite(suite)
    finishes = {}
    model, answers = bench.check_answers(path, "nanochat", c, ids, finishes=finishes)
    report = dict(contract=c["contract_id"], model=model, finishes=dict(Counter(finishes.values())),
                  scoring="exact_eos" if finishes else "legacy_exact")
    if baseline is not None:
        old_stops = {}
        reference, old = bench.check_answers(baseline, "nanochat", c, ids, finishes=old_stops)
        if bool(old_stops) != bool(finishes):
            raise ValueError("Collect both models under the same termination protocol")
        report.update(baseline=reference, regressions=[])
    result = {}
    for name, groups in families.items():
        def outcomes(predictions):
            return [tuple(predictions[q["id"]] == q["expected"] for q in pair) for pair in groups.values()]
        hits = outcomes(answers)
        row = dict(exact=sum(map(sum, hits)), both=sum(map(all, hits)), pairs=len(hits))
        if baseline is not None:
            prior = outcomes(old)
            flips = [(a, b) for before, after in zip(prior, hits, strict=True)
                     for a, b in zip(before, after, strict=True)]
            row.update(fixed=flips.count((False, True)), broken=flips.count((True, False)),
                       exact_delta=row["exact"] - sum(map(sum, prior)),
                       both_delta=row["both"] - sum(map(all, prior)),
                       pairs_fixed=sum(all(b) and not all(a) for a, b in zip(prior, hits, strict=True)),
                       pairs_broken=sum(all(a) and not all(b) for a, b in zip(prior, hits, strict=True)))
            if min(row["exact_delta"], row["both_delta"]) < 0:
                report["regressions"].append(name)
        result[name] = row
    return dict(report, families=result)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = p.add_subparsers(dest="action", required=True)
    generate = sub.add_parser("collect")
    generate.add_argument("--public", type=Path, required=True)
    generate.add_argument("--checkpoint", type=Path, required=True)
    generate.add_argument("--step", type=int, required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    generate.add_argument("--backend", choices=("sdpa", "fa2", "fa3"), default="sdpa")
    scoring = sub.add_parser("score")
    scoring.add_argument("--suite", type=Path, required=True)
    scoring.add_argument("--answers", type=Path, required=True)
    scoring.add_argument("--baseline", type=Path, help="Compare identical questions against an earlier checkpoint")
    scoring.add_argument("--fail-on-regression", action="store_true",
                         help="Exit nonzero if any family loses exact answers or fully correct pairs")
    args = p.parse_args()
    if args.action == "collect":
        collect(args)
    else:
        if args.fail_on_regression and not args.baseline:
            p.error("--fail-on-regression requires --baseline")
        report = score(args.suite, args.answers, args.baseline)
        print(json.dumps(report, indent=2))
        if args.fail_on_regression and report["regressions"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
