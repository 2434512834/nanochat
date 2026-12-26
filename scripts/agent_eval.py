"""Isolated offline Agent evaluation, one mode and one data split per report."""
import argparse
import hashlib
import json
from pathlib import Path

from nanochat.agent.evaluation import MODEL_MODES, SUITE_MODES, evaluate, update_report
from nanochat.agent.inference import ModelResponder, add_model_options, model_options, offline, report_file
from nanochat.training_routes.admission import parse_training_json, read_jsonl_snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("suite", type=Path, help="Agent JSONL or the training update JSONL for updates mode")
    parser.add_argument("--mode", required=True, choices=(*SUITE_MODES, "updates"))
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--sha256", help="Expected SHA256 of the exact input bytes, required for generalization")
    parser.add_argument("--script", type=Path, help="One JSON array of actions used unchanged on every scripted task")
    add_model_options(parser)
    args = parser.parse_args(argv)
    if args.mode == "generalization" and not args.sha256:
        parser.error("Generalization requires --sha256 of the frozen test set")
    if args.mode in MODEL_MODES:
        if args.source_dir is None or args.source_step is None:
            parser.error("Provide both --source-dir and --source-step for generation")
    elif args.source_dir is not None or args.source_step is not None:
        parser.error("Only native, model, constrained and generalization modes take model options")
    if args.script and args.mode != "scripted":
        parser.error("--script requires scripted mode")
    if args.mode == "updates" and args.trace:
        parser.error("An update log has no model action trace")
    if args.trace and args.report.resolve() == args.trace.resolve():
        parser.error("Trace and report need distinct paths")

    offline()
    raw = args.suite.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if args.sha256 is not None and digest != args.sha256:
        parser.error("Input SHA256 mismatch")
    rows = read_jsonl_snapshot(raw, args.suite)
    script = args.script.read_bytes() if args.script else None
    with report_file(args.report) as publish, report_file(args.trace) as save:
        if args.mode == "updates":
            report = update_report(rows)
        else:
            options = model_options(args, constrained=args.mode == "constrained")
            policy = (ModelResponder.from_checkpoint(args.source_dir, args.source_step, **options)
                      if args.mode in MODEL_MODES else None)
            def trace(result):
                save(dict(input_sha256=digest, checkpoint_id=policy.checkpoint_id if policy else None,
                          generation_config=options if policy else None, **result))
            report = evaluate(rows, args.mode, responder=policy,
                              script=parse_training_json(script) if script is not None else None,
                              save=trace if save else None)
            if policy:
                report["generation_config"] = options
            if script is not None:
                report["script_sha256"] = hashlib.sha256(script).hexdigest()
        if hashlib.sha256(args.suite.read_bytes()).hexdigest() != digest:
            raise ValueError("Input changed during evaluation")
        report.update(input_sha256=digest, format="agent-eval-v2")
        publish(report)
    summary = {k: report[k] for k in ("mode", "total", "passed", "metrics", "input_sha256")}
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    if args.mode in ("replay", "updates") and report["passed"] < report["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
