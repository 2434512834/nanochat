"""Collect checkpoint-bound development results from independent benchmark runners."""
import argparse
import json
from pathlib import Path
import re

from filelock import FileLock
from . import strict


def collect(root, source, destination):
    if (root/"selection.json").exists() or (root/"final.json").exists():
        raise ValueError("Development evaluation is frozen")
    pool = strict.read(root/"training_candidates.json")
    session = strict.session_binding(pool)
    metrics = strict.validate_policy(pool["policy"])
    pending = {}
    inventory = root/"training.sha256"
    destination.mkdir(parents=True,exist_ok=True)
    for entry in pool["candidates"]:
        uid = entry["checkpoint_id"]
        if not re.fullmatch("[a-zA-Z0-9_-]+",uid):
            raise ValueError("Invalid checkpoint ID")
        strict.verify(entry)
        rows = {}
        for name, rule in metrics.items():
            path = source/uid/(name+".json")
            if not path.is_file():
                continue
            part = strict.read(path)
            strict.inspect_report(part,{name:rule},uid,"dev", **session)
            rows[name] = part["results"][name]
        if set(metrics) != set(rows):
            pending[uid] = sorted(set(metrics)-set(rows))
            continue
        report = dict(checkpoint_id=uid, split="dev", results=rows, **session)
        strict.inspect_report(report,metrics,uid,"dev", **session)
        strict.check_split(root, pool, inventory, strict.report_samples(report), final=False)
        output = destination/(uid+".json")
        if output.exists():
            if strict.read(output) != report:
                raise ValueError("Refusing to replace an existing development report")
        else:
            strict.publish(output,report)
    return pending


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "destination"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    with FileLock(str(args.root/".cycle.lock"),timeout=0):
        remaining = collect(args.root,args.source,args.destination)
    print(json.dumps({"missing":remaining},indent=2))
    if remaining:
        raise SystemExit(2)

