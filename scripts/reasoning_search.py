"""Run budgeted inference or blind evaluation on a local checkpoint."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from nanochat.reasoning.scaling import RANKINGS, VERIFICATIONS, Policy, decoder, search
from nanochat.reasoning.tasks import accepted, read_tasks


def _reward_scorer(policy, model, tok, metadata, prompts, device):
    """Reuse the exact supervised reward readout, without passing task labels."""
    import torch
    from nanochat.checkpoint_manager import build_model
    from nanochat.training_routes.admission import prompt_key
    from scripts.reward_train import feature, load_head

    if not policy.verifier_head:
        raise ValueError("Verifier ranking requires --verifier-head")
    if policy.verifier_dir:
        model, tok, metadata = build_model(Path(policy.verifier_dir), policy.verifier_step, device, "eval")
    source_id = metadata["checkpoint_id"]
    head, sha, weight = load_head(policy.verifier_head, source_id, device, width=model.config.n_embd)
    known = head.get("prompts")
    if (not isinstance(known, list) or not known
            or not all(isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key) for key in known)):
        raise ValueError("Verifier requires training and validation prompt fingerprints")
    held = set(known)
    if any(prompt_key(prompt).hex() in held for prompt in prompts):
        raise ValueError("Search prompt overlaps verifier training or validation")
    bias = head["bias"]

    @torch.inference_mode()
    def score(prompt, text, allowance):
        ids, mask = tok.render_conversation({"messages": [
            {"role": "user", "content": prompt}, {"role": "assistant", "content": text},
        ]})
        if len(ids) > min(allowance, model.config.sequence_len, model.context_policy.runtime_max_len):
            return None, 0
        model.context_policy.check_sequence_len(len(ids), model=model, purpose="verifier")
        logit = feature(model, ids, mask.index(1)) @ weight + bias
        return logit.item(), len(ids)

    return score, dict(checkpoint_id=source_id, head_sha256=sha, kind=head["kind"])


def generate_batch(source, rows, policy, device, *, explore=False, seed=42):
    import torch
    from nanochat.checkpoint_manager import build_model

    device = torch.device(device)
    model, tok, meta = build_model(Path(source["dir"]), source["step"], device, "eval")
    if source.get("checkpoint_id", meta["checkpoint_id"]) != meta["checkpoint_id"]:
        raise ValueError("Checkpoint changed")
    requests = [(row["prompt"], row.get("difficulty")) for row in rows]
    scorer = verifier = None
    if policy.ranking == "verifier":
        scorer, verifier = _reward_scorer(policy, model, tok, meta, (p for p, _ in requests), device)
    draw = decoder(model, tok)
    results = []
    for i, (prompt, difficulty) in enumerate(requests):
        result = search(prompt, draw, policy, difficulty=difficulty, explore=explore, scorer=scorer,
                        seed=seed + i * (policy.candidates + policy.refinements))
        result["checkpoint_id"] = meta["checkpoint_id"]
        result["verifier"] = verifier
        results.append(result)
    return results


def agreement_bin(confidence):
    if type(confidence) not in (float, int) or not 0 <= confidence <= 1:
        raise ValueError("Agreement must be a probability")
    return min(9, int(10 * confidence))


def evaluate(rows, predictions, *, candidate_metrics=False):
    if not rows:
        raise ValueError("Expected a nonempty evaluation split")
    bins = [[0, 0., 0] for _ in range(10)]
    squared = 0.
    correct = Counter()
    totals = Counter()
    changes = Counter()
    first_by_domain = Counter()
    oracle_hits = majority_hits = majority_decisions = 0
    for row, result in zip(rows, predictions, strict=True):
        domain = row.get("domain", "general")
        totals[domain] += 1
        hit = int(accepted(row, result["answer"]))
        correct[domain] += hit
        if "first" in result:
            before = accepted(row, result["first"])
            changes["compared"] += 1
            changes["first_correct"] += int(before)
            first_by_domain[domain] += int(before)
            changes["fixed"] += int(not before and hit)
            changes["broken"] += int(before and not hit)
            changes["abstained"] += int(result["answer"] is None)
        if candidate_metrics:
            attempts = result["attempts"]
            samples = result.get("samples")
            if ("first" not in result or type(attempts) is not int or attempts < 0
                    or not isinstance(samples, list) or len(samples) > attempts):
                raise ValueError("Candidate metrics require a complete search record")
            votes = Counter(sample["text"] for sample in samples)
            # Gold is consulted only after decoding. Reuse scores for duplicate texts.
            hits = {result["answer"]: hit, result["first"]: before}
            for text in votes:
                if text not in hits:
                    hits[text] = accepted(row, text)
            oracle_hits += any(hits[text] for text in votes)
            if votes:
                winner, frequency = votes.most_common(1)[0]
                if frequency * 2 > attempts:
                    majority_decisions += 1
                    majority_hits += hits[winner]
        if result["attempts"] >= 2 and "agreement" in result:
            confidence = result["agreement"]
            bucket = bins[agreement_bin(confidence)]
            bucket[0] += 1
            bucket[1] += confidence
            bucket[2] += hit
            squared += (hit - confidence)**2
    count = sum(b[0] for b in bins)
    calibration = dict(count=count, brier=squared/count if count else None,
                       ece=sum(abs(s-h) for _,s,h in bins)/count if count else None,
                       bins=bins)
    return dict(calibration=calibration, accuracy=sum(correct.values())/len(rows), count=len(rows),
                correction=dict(changes),
                **({"candidate_metrics": dict(
                    first_accuracy=changes["first_correct"] / len(rows),
                    any_retained_correct=oracle_hits / len(rows),
                    exact_majority_accuracy=majority_hits / len(rows),
                    majority_decisions=majority_decisions,
                    selected_accuracy=sum(correct.values()) / len(rows),
                )} if candidate_metrics else {}),
                **({"first_domains": {d:first_by_domain[d]/n for d,n in totals.items()}}
                   if changes["compared"] == len(rows) else {}),
                domains={d:correct[d]/n for d,n in totals.items()},
                tokens=sum(p["tokens"] for p in predictions),
                verifier_tokens=sum(p.get("verifier_tokens", 0) for p in predictions),
                stop_reasons=dict(Counter(p.get("stop_reason", "unknown") for p in predictions)),
                attempts=sum(p["attempts"] for p in predictions))


def calibrate(reference, predictions):
    """Smoothed empirical accuracy by vote bin on a separate calibration split."""
    bins = reference["calibration"]["bins"]
    if not reference["calibration"]["count"]:
        raise ValueError("Calibration requires multi-attempt predictions")
    adjusted = []
    for result in predictions:
        if result["attempts"] < 2:
            adjusted.append(result)
            continue
        n, _, hits = bins[agreement_bin(result["agreement"])]
        adjusted.append(dict(result, agreement=(hits + 1) / (n + 2) if n else result["agreement"]))
    return adjusted


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--source-step", required=True, type=int)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--difficulty", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration", type=Path, help="Separate calibration split for --dev")
    parser.add_argument("--candidate-metrics", action="store_true", help="Score retained candidates on dev only")
    defaults = vars(Policy())
    for key, default in defaults.items():
        if type(default) is int:
            parser.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    parser.add_argument("--routing", choices=("adaptive", "fixed"), default=defaults["routing"],
                        help="Fixed routing uses the requested attempt counts even on easy prompts")
    parser.add_argument("--ranking", choices=RANKINGS, default=defaults["ranking"])
    parser.add_argument("--verification", choices=VERIFICATIONS, default=defaults["verification"],
                        help="public requires positive support from the prompt, including Chinese evidence and steps")
    parser.add_argument("--refinement-source", choices=("best", "latest"), default=defaults["refinement_source"])
    parser.add_argument("--early-stop", action=argparse.BooleanOptionalAction, default=defaults["early_stop"])
    parser.add_argument("--verifier-head", help="Frozen pair/outcome head from scripts.reward_train")
    parser.add_argument("--verifier-dir", help="Optional separate backbone for the verifier head")
    parser.add_argument("--verifier-step", type=int)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--dev", type=Path)
    args = parser.parse_args(argv)
    if args.candidate_metrics and not args.dev:
        parser.error("--candidate-metrics requires --dev")
    try:
        policy = Policy(**{key: getattr(args, key) for key in defaults})
    except ValueError as error:
        parser.error(str(error))
    if policy.ranking == "verifier" and not policy.verifier_head:
        parser.error("--ranking verifier requires --verifier-head")
    rows = read_tasks(args.dev, "dev") if args.dev else [dict(prompt=args.prompt, difficulty=args.difficulty)]
    source = dict(dir=args.source_dir, step=args.source_step)

    def predict(tasks):
        prompts = [dict(prompt=row["prompt"], difficulty=args.difficulty if args.difficulty is not None
                        else row.get("difficulty")) for row in tasks]
        return generate_batch(source, prompts, policy, args.device, seed=args.seed)

    if args.calibration:
        if not args.dev:
            parser.error("--calibration requires --dev")
        from nanochat.reasoning.tasks import isolated
        calibration = read_tasks(args.calibration, "calibration")
        isolated(calibration, rows)
        calibrated = predict(calibration)
        reference = evaluate(calibration, calibrated)
    results = predict(rows)
    report = evaluate(rows, results, candidate_metrics=args.candidate_metrics) if args.dev else results[0]
    report.update(policy=vars(policy), seed=args.seed, checkpoint_id=results[0]["checkpoint_id"],
                  verifier=results[0]["verifier"])
    if args.calibration:
        if any(calibrated[0][key] != results[0][key] for key in ("checkpoint_id", "verifier")):
            raise ValueError("Calibration and evaluation models differ")
        report["adjusted"] = evaluate(rows, calibrate(reference, results))["calibration"]
        report["calibration_cost"] = {key: reference[key] for key in ("tokens", "verifier_tokens", "attempts")}
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
