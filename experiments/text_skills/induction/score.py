"""Exact-match and group-level metrics for the finite-rule induction tasks."""
import argparse
import json
from pathlib import Path

TASKS = ("ambiguous", "consensus", "choose_probe", "after_probe",
         "correct", "retain", "inconsistent")


def unique_fields(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate key")
    return obj


def read_rows(path, *, gold=False):
    rows = {}
    with Path(path).open(encoding="utf-8") as src:
        for n, line in enumerate(src, 1):
            if not line.strip():
                continue
            where = f"{path}:{n}"
            try:
                row = json.loads(line, object_pairs_hook=unique_fields)
            except ValueError as exc:
                raise ValueError(f"{where} JSON 格式错误") from exc
            fields = ("id", "task", "group_id") if gold else ("id",)
            if not isinstance(row, dict) or not all(
                isinstance(row.get(k), str) and row[k].strip() for k in fields
            ):
                raise ValueError(f"{where} 需要非空字符串字段 {fields}")
            key = row["id"]
            if key in rows:
                raise ValueError(f"{where} 重复 id {key}")
            if type(row.get("answer")) not in (str, int):
                raise ValueError(f"{where} answer 应为字符串或整数")
            row["answer"] = str(row["answer"]).strip()
            if gold and not row["answer"]:
                raise ValueError(f"{where} 标准答案不能为空")
            rows[key] = row
    return rows


def score(gold_path, predictions_path):
    gold = read_rows(gold_path, gold=True)
    predictions = read_rows(predictions_path)
    if not gold:
        raise ValueError("标准答案文件为空")
    unknown = predictions.keys() - gold.keys()
    if unknown:
        raise ValueError(f"未知 id {min(unknown)}")
    groups = {}
    for key, row in gold.items():
        group, task = row["group_id"], row["task"]
        results = groups.setdefault(group, {})
        if task not in TASKS or task in results:
            raise ValueError(f"{group} 任务重复或未知 {task}")
        prediction = predictions.get(key, {})
        results[task] = (prediction.get("stop", "assistant_end") == "assistant_end"
                         and prediction.get("answer") == row["answer"])
    for group, results in groups.items():
        if len(results) != len(TASKS):
            raise ValueError(f"{group} 的标准答案未覆盖全部七题")

    def metric(hits, total):
        return {"correct": hits, "total": total, "accuracy": hits / total}

    def joint(*tasks):
        hits = sum(all(result[t] for t in tasks) for result in groups.values())
        return metric(hits, len(groups))

    return {
        "missing": len(gold) - len(predictions),
        "overall": metric(sum(sum(g.values()) for g in groups.values()), len(gold)),
        "by_task": {t: joint(t) for t in TASKS},
        "all_seven": joint(*TASKS),
        "probe_joint": joint("choose_probe", "after_probe"),
        "correct_retain_joint": joint("correct", "retain"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--predictions", required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(score(args.gold, args.predictions), ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
