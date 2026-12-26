"""Exercise the public cleaning entry through the existing quality audit."""

import hashlib
import json

from data.cli import main


def test_clean_cli_publishes_isolated_view_and_preserves_sources(tmp_path, capsys):
    train = tmp_path / "train.jsonl"
    valid = tmp_path / "valid.jsonl"
    train.write_text('{"text":"正常中文文本"}\n{"text":"正常中文文本"}\n', encoding="utf8")
    valid.write_text('{"text":"不同的验证文本"}\n', encoding="utf8")
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (train, valid)}
    config = tmp_path / "clean.yaml"
    config.write_text(
        "sources:\n"
        "  - {source_id: train, split: train, path: train.jsonl}\n"
        "  - {source_id: valid, split: validation, path: valid.jsonl}\n"
        "options: {policy: quarantine, reject: [duplicate_raw]}\n"
        "profiles: {base: {repeat_chars: 20}}\n"
        "output_dir: cleaned-v1\n", encoding="utf8")
    assert main(["clean", "--config", str(config), "--profile", "base"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["sources"][1]["rejected"] == 1
    output = tmp_path / "cleaned-v1"
    assert len((output / "0001.accepted.jsonl").read_text().splitlines()) == 1
    assert len((output / "0001.quarantine.jsonl").read_text().splitlines()) == 1
    assert (output / "manifest.json").exists()
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in before.items())
    assert main(["clean", "--config", str(config)]) == 1  # Immutable output.
    capsys.readouterr()
    assert main(["clean", "--config", str(config), "--dry-run"]) == 2
    assert not (tmp_path / "cleaned-v2").exists()
    capsys.readouterr()
    audit_output = tmp_path / "audit-only"
    assert main(["clean", "--config", str(config), "--audit-only",
                 "--output-dir", str(audit_output)]) == 2
    assert (audit_output / "manifest.json").exists()
    assert not list(audit_output.glob("*.accepted.jsonl"))


def test_clean_cli_rejects_unknown_profile_and_duplicate_yaml_key(tmp_path, capsys):
    config = tmp_path / "clean.yaml"
    config.write_text("sources: []\nprofiles: {}\n", encoding="utf8")
    assert main(["clean", "--config", str(config), "--profile", "missing"]) == 1
    config.write_text("sources: []\nsources: []\n", encoding="utf8")
    assert main(["clean", "--config", str(config), "--dry-run"]) == 1
