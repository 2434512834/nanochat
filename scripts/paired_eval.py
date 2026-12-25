"""Collect one native model's outputs from a public suite, or score saved outputs separately."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.text_lab.benchmark import bench


def public_suite(directory):
    contract, items = bench.load_public(directory)
    if contract["mode"] != "model_only":
        raise ValueError("Invalid or unsupported benchmark contract")
    return contract, items


def render_question(tokenizer, row, system):
    if "prompt" in row:
        return tokenizer.render_next_turn(row["prompt"], system_text=system)
    messages = [{"role": "system", "content": system}, *row["messages"],
                {"role": "assistant", "content": ""}]
    return tokenizer.render_for_completion({"messages": messages}, max_tokens=None)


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
    prompts = [render_question(tok, row, c["system"]) for row in items]
    engine.context_policy.check_request(max(map(len, prompts)), budget, model=model)
    reasons = Counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    with NamedTemporaryFile(dir=args.output.parent) as tmp:
        for row, prompt in zip(items, prompts, strict=True):
            r = collect_generation(engine, prompt, tok, max_tokens=budget, enable_tools=False)
            reasons[r["finish_reason"]] += 1
            record = dict(id=row["id"], role="nanochat", model=meta["checkpoint_id"],
                          contract_id=c["contract_id"], mode=c["mode"], answer=r["completion"],
                          finish_reason=r["finish_reason"], tool_calls=0)
            if c["version"] == bench.STRICT_VERSION:
                record["output_tokens"] = r["generated_tokens"]
            bench.termination(record, "nanochat", c, row["id"])
            tmp.write(bench.canonical(record) + b"\n")
        tmp.flush()
        Path(args.output).hardlink_to(tmp.name)
    print(json.dumps(dict(contract=c["contract_id"], model=meta["checkpoint_id"], finishes=reasons)))


def score(suite, path, baseline=None):
    c, ids, families = bench.load_suite(suite)
    diagnostics = {}
    model, answers = bench.check_answers(path, "nanochat", c, ids, diagnostics=diagnostics)
    finishes = diagnostics["finishes"]
    report = dict(contract=c["contract_id"], model=model, finishes=finishes, diagnostics=diagnostics,
                  scoring="exact_eos" if finishes else "legacy_exact")
    if baseline is not None:
        prior_diagnostics = {}
        reference, old = bench.check_answers(baseline, "nanochat", c, ids, diagnostics=prior_diagnostics)
        if bool(prior_diagnostics["finishes"]) != bool(finishes):
            raise ValueError("Collect both models under the same termination protocol")
        report.update(baseline=reference, baseline_diagnostics=prior_diagnostics, regressions=[])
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
