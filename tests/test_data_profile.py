import argparse
import json
from pathlib import Path

import pytest

from nanochat.data_profile import parse_data_profile
from scripts.training_cli import base_parser, sft_parser


PROFILES = Path(__file__).resolve().parents[1] / "configs" / "data" / "training_profiles.json"


@pytest.mark.parametrize("length", [4096, 8192, 32768, 131072, 262144, 524288, 1048576])
def test_shared_profile_supports_base_sft_and_cli_override(length):
    preset = "1m" if length == 1048576 else f"{length // 1024}k"
    options = ["--data-profile", str(PROFILES), preset]
    base = parse_data_profile(base_parser(), "base", options)
    assert base.max_seq_len == length and base.independent_documents and base.fair_packing
    sft = parse_data_profile(sft_parser(), "sft", [*options, "--max-seq-len=32"])
    assert sft.max_seq_len == 32 and sft.sft_packing_policy == "fair"


def test_profile_uses_the_native_parser_for_required_paths_and_restricts_non_data_flags(tmp_path):
    path = tmp_path / "profile.json"
    preset = {"context_tokens": 32, "cpt": ["--train", "train.jsonl"]}
    config = {"version": 1, "presets": {"small": preset}}
    path.write_text(json.dumps(config), encoding="utf-8")

    def parser():
        p = argparse.ArgumentParser()
        p.add_argument("--train", required=True)
        p.add_argument("--max-seq-len", type=int)
        p.add_argument("--lr", type=float)
        return p

    options = ["--data-profile", str(path), "small"]
    args = parse_data_profile(parser(), "cpt", options)
    assert args.train == "train.jsonl" and args.max_seq_len == 32
    preset["cpt"].append("--lr=1")
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        parse_data_profile(parser(), "cpt", options)
