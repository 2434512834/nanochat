"""Manifest-checked JSONL without a dependency on scorers or executors."""

import hashlib
import json


def dump(o):
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(root, split, subset):
    name = f"{subset}/{split}.jsonl"
    raw = (root / name).read_bytes()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    if digest(raw) != manifest["files"][name]:
        raise ValueError("Dataset digest mismatch")
    return [json.loads(line) for line in raw.decode().split("\n") if line]


def put(path, rows):
    with path.open("x", encoding="utf8") as f:
        for row in rows:
            f.write(dump(row) + "\n")


def prompts(root, split, router):
    if router and not (root / "router_prompts" / f"{split}.jsonl").is_file():
        raise ValueError("Build a fresh public set with python -m data.zh_skills.build NEW_ROOT")
    rows = read(root, split, "router_prompts" if router else "prompts")
    seen = set()
    for row in rows:
        messages = row["messages"]
        if (set(row) != {"task_id", "messages"} or row["task_id"] in seen
                or not messages or messages[-1]["role"] != "user"
                or any(set(m) != {"role", "content"} for m in messages)):
            raise ValueError("Expected unique public prompts ending in a user request")
        seen.add(row["task_id"])
    return rows
