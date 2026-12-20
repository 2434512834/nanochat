"""Check the local training tokenizer control IDs against pinned Qwen4 text IDs."""
from __future__ import annotations

import json
from pathlib import Path

from nanochat.tokenizer import SPECIAL_TOKEN_IDS_V1


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "outputs/qwen4_official_parity"


def main() -> int:
    official = json.loads((ARTIFACTS / "reference_metadata/config.json").read_text())["text_config"]
    local_bos = SPECIAL_TOKEN_IDS_V1["<|bos|>"]
    official_bos = official["bos_token_id"]
    report = {
        "scope": "training tokenizer ID alignment; text LLM only",
        "status": "FAIL" if local_bos != official_bos else "PASS",
        "local_bos_token": "<|bos|>", "local_bos_id": local_bos,
        "official_bos_id": official_bos,
        "official_eos_id": official["eos_token_id"],
        "official_vocab_size": official["vocab_size"],
        "reason": "Control token IDs differ, so the default nanochat training tokenizer is not interchangeable with the official Qwen4 checkpoint.",
        "training_default_changed": False,
    }
    destination = ARTIFACTS / "tokenizer_id_alignment.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
