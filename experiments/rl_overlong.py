"""Offline trajectory comparisons for manual review only."""
from collections import Counter
import math


def shadow_lengths(groups, *, mode=None, penalty=None):
    """Recompute signal on logged trajectories only. No model updates or reward edits."""
    variants = {"baseline": Counter()}
    if mode == "shaping":
        if penalty is None or not math.isfinite(penalty) or penalty < 0:
            raise ValueError("Shaping requires a finite non-negative penalty")
        variants["soft_last_10_percent"] = Counter()
    elif penalty is not None:
        raise ValueError("Penalty requires shaping")
    elif mode == "filtering":
        variants["exclude_length"] = Counter()
    elif mode is not None:
        raise ValueError("Unknown length experiment")
    flagged = []
    seen = set()
    for group in groups:
        key = (group["attempt"], group["rank"], group["cursor"])
        if key in seen:
            raise ValueError("Duplicate trajectory group")
        seen.add(key)
        budget = group["budget"]
        for i, row in enumerate(group["rows"]):
            if (row["answer_markers"] > 1 or row["answer_status"] in ("multiple", "malformed")
                    or (row["finish_reason"] == "length" and row["raw_reward"] == 1)):
                if len(flagged) < 50:
                    flagged.append({"group": key, "row": i, "status": row["answer_status"]})
        for mode, counter in variants.items():
            rows = [r for r in group["rows"] if mode != "exclude_length" or r["finish_reason"] != "length"]
            if len(rows) < 2:
                counter["excluded_groups"] += 1
                continue
            scores = []
            sampled = 0
            for row in rows:
                raw = row["raw_reward"]
                length = row["generated_count"]
                cost = penalty * max(0., 10 * length / budget - 9) if mode == "soft_last_10_percent" else 0.
                scores.append(raw - cost)
                sampled += sum(row["generated_sample_masks"])
                counter["correct"] += raw
                counter["generated_tokens"] += length
                counter["length_stops"] += row["finish_reason"] == "length"
            counter["rows"] += len(rows)
            counter["sampled_tokens"] += sampled
            counter["mixed_groups_with_actions"] += int(sampled > 0 and min(scores) != max(scores))
            counter["score_sum"] += sum(scores)
    if not seen:
        raise ValueError("No trajectory groups to review")
    for counter in variants.values():
        n = counter["rows"]
        counter["retained_accuracy"] = counter["correct"] / n if n else None
        counter["mean_length"] = counter["generated_tokens"] / n if n else None
        counter["mean_score"] = counter["score_sum"] / n if n else None
    return {"groups": len(seen), "penalty": penalty, "offline_only": True,
            "variants": variants, "review_candidates": flagged}
