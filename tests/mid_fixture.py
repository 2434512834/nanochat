"""Exercise formal split guards without depending on a private MID corpus."""
import json
from pathlib import Path


def isolated_mid_plan(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root / "configs/training/formal_cycle.json").read_bytes())
    mid = json.loads((root / spec["mid_training"]).read_bytes())
    files = {}

    def fixture(path):
        # Repeated task references must refer to the original training split.
        if path not in files:
            target = tmp_path / f"mid-{len(files)}.jsonl"
            target.write_text(json.dumps({"text": f"unique MID document {target.stem}"}) + "\n")
            files[path] = str(target)
        return files[path]

    for key in ("replay", "replay_validation"):
        mid[key] = fixture(mid[key])
    for stage in mid["stages"]:
        for key in ("train", "validation"):
            stage[key] = fixture(stage[key])
        stage["tasks"] = {name: fixture(path) for name, path in stage["tasks"].items()}
    return dict(spec, mid_training=mid)
