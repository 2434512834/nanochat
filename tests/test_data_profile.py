import argparse
import json
from pathlib import Path

import pytest

from nanochat.data_profile import parse_data_profile
from scripts.training_cli import base_parser, sft_parser


PROFILES = Path(__file__).resolve().parents[1] / "configs" / "data" / "training_profiles.json"
RECIPE = PROFILES.parents[1] / "training" / "base.example.json"


def test_training_config_precedence():
    args = parse_data_profile(base_parser(), "base", [
        "--training-config", str(RECIPE), "--data-profile", str(PROFILES), "4k", "--depth=2",
    ])
    assert args.depth == 2
    assert args.max_seq_len == 512
    assert args.independent_documents
    assert args.eval_final_only
    assert args.training_config_identity["path"] == str(RECIPE)


@pytest.mark.parametrize("settings", [
    '{"version":true,"base":{}}',
    '{"version":1,"base":{"depth":"6"}}',
    '{"version":1,"base":{"depth":2,"depth":3}}',
    '{"version":1,"base":{"depth":true}}',
    '{"version":1,"base":{"eval-final-only":1}}',
    '{"version":1,"base":{"depth-typo":6}}',
    '{"version":1,"base":{"device-type":"invalid"}}',
    '{"version":1,"sft":{}}',
])
def test_training_config_rejects_bad_schema(settings, tmp_path):
    recipe = tmp_path / "recipe.json"
    recipe.write_text(settings, encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        parse_data_profile(base_parser(), "base", ["--training-config", str(recipe)])


@pytest.mark.parametrize("length", [4096, 8192, 32768, 131072, 262144, 524288, 1048576])
def test_shared_profile_supports_base_sft_and_cli_override(length):
    preset = "1m" if length == 1048576 else f"{length // 1024}k"
    options = ["--data-profile", str(PROFILES), preset]
    base = parse_data_profile(base_parser(), "base", options)
    assert base.max_seq_len == length and base.independent_documents
    sft = parse_data_profile(sft_parser(), "sft", [*options, "--max-seq-len=32"])
    assert sft.max_seq_len == 32 and sft.sft_packing_policy == "bfd"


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
    first_identity = args.data_profile_identity
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    assert parse_data_profile(parser(), "cpt", options).data_profile_identity["sha256"] != first_identity["sha256"]
    preset["cpt"].append("--lr=1")
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        parse_data_profile(parser(), "cpt", options)

    path.write_text('{"version":1,"version":1,"presets":{}}', encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        parse_data_profile(parser(), "cpt", options)
    path.write_text('{"version":1,"presets":{"small":{"context_tokens":32,"typo":[]}}}', encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        parse_data_profile(parser(), "cpt", options)


def test_profile_only_cpt_sources_reach_split_audit_and_bind_bytes(tmp_path):
    from nanochat.training_routes.pipeline_audit import audit_stage_splits, stage_sources

    train, validation = (tmp_path / name for name in ("train.jsonl", "validation.jsonl"))
    train.write_text('{"text":"独立训练文本"}\n', encoding="utf-8")
    validation.write_text('{"text":"独立验证文本"}\n', encoding="utf-8")
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "version": 1,
        "presets": {"tiny": {"context_tokens": 32, "cpt": [
            "--train", str(train), "--validation", str(validation),
        ]}},
    }), encoding="utf-8")
    stage = {"name": "cpt", "mode": "cpt", "args": ["--data-profile", str(profile), "tiny"]}
    assert [(name, Path(path)) for name, path, _ in stage_sources(stage)] == [
        ("train", train), ("validation", validation),
    ]
    first = audit_stage_splits([stage])
    assert set(first["cpt"]) == {"train", "validation"}
    train.write_text('{"text":"改变后的训练文本"}\n', encoding="utf-8")
    assert audit_stage_splits([stage])["cpt"]["train"] != first["cpt"]["train"]

    override = tmp_path / "other.jsonl"
    override.write_text('{"text":"显式覆盖训练文本"}\n', encoding="utf-8")
    stage["args"].extend(["--train", str(override)])
    assert dict((name, path) for name, path, _ in stage_sources(stage))["train"] == str(override)
