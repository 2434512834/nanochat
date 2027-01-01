"""Score a pinned local suite or explicitly generate with a local checkpoint."""
import argparse
import hashlib
from pathlib import Path

from eval.capability_evaluation import compare, evaluate
from nanochat.training_routes.admission import parse_training_row, read_jsonl_snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=Path("configs/training/capability_evaluation.json"))
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--cases-sha256", required=True)
    parser.add_argument("--stage", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions", type=Path)
    group.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--compare-with", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Use a new report path")
    config = parse_training_row(args.config.read_bytes())
    raw = args.cases.read_bytes()
    suite = hashlib.sha256(raw).hexdigest()
    if suite != args.cases_sha256:
        parser.error("Suite identity mismatch")
    cases = list(read_jsonl_snapshot(raw, args.cases))
    predictions = responder = None
    provenance = {}
    if args.predictions:
        if args.step is not None:
            parser.error("--step requires a checkpoint")
        payload = args.predictions.read_bytes()
        record = parse_training_row(payload)
        if record["suite_sha256"] != suite or record["stage"] != args.stage:
            parser.error("Prediction suite or stage mismatch")
        predictions, uid = record["predictions"], record["checkpoint_id"]
        provenance.update(predictions_sha256=hashlib.sha256(payload).hexdigest())
    else:
        from nanochat.agent.inference import ModelResponder, offline
        from nanochat.checkpoint_manager import tokenizer_sha256
        if args.step is None or args.step < 0:
            parser.error("Select a nonnegative checkpoint step")
        offline()
        responder = ModelResponder.from_checkpoint(args.checkpoint_dir, args.step, device=args.device,
                                                    **config["generation"])
        uid = responder.checkpoint_id
        provenance.update(tokenizer_sha256=tokenizer_sha256(responder.tokenizer), step=args.step)
    result = evaluate(cases, config, stage=args.stage, suite_sha256=suite,
                      checkpoint_id=uid, predictions=predictions, responder=responder)
    result.update(provenance)
    if args.compare_with:
        result["comparison"] = compare(parse_training_row(args.compare_with.read_bytes()), result)
    if hashlib.sha256(args.cases.read_bytes()).hexdigest() != suite:
        raise ValueError("Suite changed during scoring")
    from scripts.training_ops import publish
    publish(args.output, result)


if __name__ == "__main__":
    main()
