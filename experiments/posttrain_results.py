"""Verify the local comparison contract and gather phase decisions."""
import hashlib
import json
from pathlib import Path


ROOT = Path("outputs/paired-posttrain")


def read(path):
    return json.loads(path.read_bytes())


def main():
    baseline = read(ROOT/"baseline-41-32/report.json")
    assert baseline["scores"] == {"original":6,"rewrite":0}
    arms = ["sft","dpo","kd","wording"]
    runs = {arm:[] for arm in arms}
    for seed in (41,83):
        budgets = set()
        for arm in arms:
            path = ROOT/f"{arm}-{seed}-32"
            r = read(path/"report.json")
            assert r["source"] == baseline["source"]
            budgets.add((r["input_tokens"],r["supervised_tokens"],r["steps"]))
            scores = r["scores"]
            for suite,count in scores.items():
                assert len(r[suite])==24
                assert count==sum(row["passed"] for row in r[suite])
                assert [row["prompt"] for row in r[suite]]==[row["prompt"] for row in baseline[suite]]
            zh = read(path/"chinese.json")["items"]
            assert len(zh)==15
            runs[arm].append(dict(seed=seed,**scores, chinese=sum(row["strict_correct"] for row in zh),
                                  inputs=r["input_tokens"],targets=r["supervised_tokens"],
                                  seconds=r["train_seconds"], peak_mib=r["process_peak_rss_mib"]))
        assert len(budgets)==1
    index = []
    transfers = read(ROOT/"index-transfer.json")
    for seed in (201,203,207):
        values = {}
        for arm in ("frozen","trained"):
            tag = f"index-confirm-{seed}-{arm}"
            quality = read(ROOT/tag/"meta_000192.json")["indexer_quality"]
            values[arm] = dict(recall=quality["sparse_recall"],mass=quality["sparse_mass"],
                               **{k:sum(row["passed"] for row in rows) for k,rows in transfers[tag].items()})
        index.append(dict(seed=seed,**values))
    evidence = {}
    for path in sorted(ROOT.rglob("*.json")):
        if path.name != "decisions.json":
            evidence[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(runs=runs,posttrain_promoted=[arm for arm,rows in runs.items()
                  if all(r["original"]>=6 and r["rewrite"]>=2 for r in rows)],
                  architecture_promoted=read(ROOT/"architecture.json")["promoted"],
                  index_confirmation=index,recovery=read(ROOT/"recovery-drill.json"),json_sha256=evidence)
    (ROOT/"decisions.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
