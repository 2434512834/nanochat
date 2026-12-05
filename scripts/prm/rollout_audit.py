"""Evaluate frozen verifier rollouts with and without a learned PRM."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

import torch

from nanochat.fingerprints import sha256_file
from nanochat.post_training.process_reward import (
    ProcessStepParseError,
    load_process_reward_model_checkpoint,
    process_reward_contributions,
    score_process_completion,
    split_process_steps,
)
from nanochat.post_training.rl_objective import normalize_group_advantages, normalize_rewards
from nanochat.runtime.checkpoint_manager import (
    TOKENIZER_FINGERPRINT_KEY,
    load_model,
    validate_tokenizer_fingerprint,
)


def audit_rollouts(
    groups,
    *,
    scorer=None,
    weight=None,
    reference_mean=None,
    reward_normalization="none",
    advantage_normalization="center",
):
    statuses = Counter()
    pairs = Counter()
    lengths = defaultdict(lambda: {"correct": [], "scores": [], "contributions": []})
    groups_total = groups_scored = candidates_total = 0
    unavailable_advantage_change = []
    all_scores = []
    for group in groups:
        candidates = group["candidates"]
        if not candidates:
            raise ValueError("each frozen rollout group must contain candidates")
        groups_total += 1
        candidates_total += len(candidates)
        results = []
        for candidate in candidates:
            completion = candidate["completion"]
            truncated = candidate.get("generation_truncated", False)
            if scorer is not None:
                result = scorer(group["conversation"], completion, truncated)
            else:
                try:
                    steps = [] if truncated else split_process_steps(completion)
                    reason = None if steps else "generation_truncated"
                except ProcessStepParseError as exc:
                    steps, reason = [], str(exc)
                result = {"reason": reason, "steps": len(steps), "mean_step_score": None}
            results.append(result)
            statuses[result["reason"] or "valid"] += 1
        scores = [result["mean_step_score"] for result in results]
        all_scores.extend(score for score in scores if score is not None)
        contributions = [0.0] * len(scores)
        if scorer is not None:
            groups_scored += int(all(score is not None for score in scores))
            contributions = process_reward_contributions(
                scores,
                weight=weight,
                reference_mean=reference_mean,
            )
            baseline = torch.tensor(
                [candidate["verifier_reward"] for candidate in candidates], dtype=torch.float32
            )
            mixed = baseline + baseline.new_tensor(contributions)
            advantages = [
                normalize_group_advantages(
                    normalize_rewards(rewards, mode=reward_normalization),
                    mode=advantage_normalization,
                )
                for rewards in (baseline, mixed)
            ]
            for index, score in enumerate(scores):
                if score is None:
                    unavailable_advantage_change.append(
                        float(advantages[1][index] - advantages[0][index])
                    )
            for left, right in combinations(range(len(candidates)), 2):
                first, second = candidates[left], candidates[right]
                if first.get("answer") is None or first["answer"] != second.get("answer"):
                    continue
                quality = (first.get("process_correct"), second.get("process_correct"))
                if any(type(value) is not bool for value in quality) or quality[0] == quality[1]:
                    continue
                good, bad = (left, right) if quality[0] else (right, left)
                if scores[good] is not None and scores[bad] is not None:
                    for name, values in zip(("verifier", "mixed"), advantages, strict=True):
                        difference = float(values[good] - values[bad])
                        order = (
                            "correct" if difference > 0 else "tied" if difference == 0 else "wrong"
                        )
                        pairs[f"{name}_{order}"] += 1
        for candidate, result, contribution in zip(candidates, results, contributions, strict=True):
            steps = result["steps"]
            bucket = (
                "unavailable"
                if not steps
                else "1–3"
                if steps <= 3
                else "4–8"
                if steps <= 8
                else "9+"
            )
            lengths[bucket]["correct"].append(float(candidate["correct"]))
            lengths[bucket]["contributions"].append(contribution)
            if result["mean_step_score"] is not None:
                lengths[bucket]["scores"].append(result["mean_step_score"])
    if not candidates_total:
        raise ValueError("frozen rollout input is empty")
    return {
        "groups": groups_total,
        "candidates": candidates_total,
        "coverage": statuses["valid"] / candidates_total,
        "fully_scored_groups": groups_scored,
        "statuses": dict(statuses),
        "final_accuracy": sum(sum(row["correct"]) for row in lengths.values()) / candidates_total,
        "mean_prm_score": mean(all_scores) if all_scores else None,
        "same_answer_pair_ordering": dict(pairs),
        "max_unavailable_advantage_change": max(
            map(abs, unavailable_advantage_change), default=None
        ),
        "length_buckets": {
            bucket: {
                "count": len(values["correct"]),
                **{name: mean(samples) if samples else None for name, samples in values.items()},
            }
            for bucket, values in lengths.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="JSONL rows contain conversation and candidates. Candidate fields: completion, "
        "correct, verifier_reward, optional generation_truncated, answer and process_correct.",
    )
    parser.add_argument("rollouts")
    parser.add_argument("--checkpoint")
    parser.add_argument("--tokenizer-model-source", choices=["base", "mid", "sft", "dpo", "rl"])
    parser.add_argument("--tokenizer-model-tag")
    parser.add_argument("--tokenizer-model-step", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prm-weight", type=float)
    parser.add_argument("--prm-reference-mean", type=float)
    parser.add_argument(
        "--reward-normalization", choices=["none", "center", "zscore"], default="none"
    )
    parser.add_argument("--advantage-normalization", choices=["center", "zscore"], default="center")
    args = parser.parse_args()
    scorer = None
    digest = None
    if args.checkpoint:
        if (
            not args.tokenizer_model_source
            or args.prm_weight is None
            or args.prm_reference_mean is None
        ):
            parser.error(
                "--checkpoint requires tokenizer model source, PRM weight and reference mean"
            )
        _, tokenizer, meta = load_model(
            args.tokenizer_model_source,
            torch.device("cpu"),
            phase="eval",
            model_tag=args.tokenizer_model_tag,
            step=args.tokenizer_model_step,
        )
        device = torch.device(args.device)
        digest = sha256_file(args.checkpoint)
        model, payload = load_process_reward_model_checkpoint(args.checkpoint, device)
        if digest != sha256_file(args.checkpoint):
            raise ValueError("PRM checkpoint changed during loading")
        validate_tokenizer_fingerprint(
            payload.get(TOKENIZER_FINGERPRINT_KEY),
            meta[TOKENIZER_FINGERPRINT_KEY],
            args.checkpoint,
        )
        del payload

        def scorer(conversation, completion, truncated):
            return score_process_completion(
                model,
                tokenizer,
                conversation,
                completion,
                generation_truncated=truncated,
            )

    rollout_digest = sha256_file(args.rollouts)
    with open(args.rollouts, encoding="utf-8") as source:
        report = audit_rollouts(
            (json.loads(line) for line in source if line.strip()),
            scorer=scorer,
            weight=args.prm_weight,
            reference_mean=args.prm_reference_mean,
            reward_normalization=args.reward_normalization,
            advantage_normalization=args.advantage_normalization,
        )
    if rollout_digest != sha256_file(args.rollouts):
        raise ValueError("frozen rollouts changed during the audit")
    report.update(
        rollout_sha256=rollout_digest,
        prm_sha256=digest,
        prm_weight=args.prm_weight,
        prm_reference_mean=args.prm_reference_mean,
        reward_normalization=args.reward_normalization,
        advantage_normalization=args.advantage_normalization,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
