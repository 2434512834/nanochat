import argparse
import json

import pytest

from nanochat.generation_config import (
    CHAT_EVAL_GENERATION_DEFAULTS, CLI_GENERATION_DEFAULTS, FIXED_EVAL_GENERATION_DEFAULTS,
    add_generation_arguments, resolve_generation_config,
)


def _resolve(argv, defaults=CLI_GENERATION_DEFAULTS, *, multiple=False):
    parser = argparse.ArgumentParser()
    add_generation_arguments(parser, short_flags=True, multiple_samples=multiple)
    return resolve_generation_config(
        parser.parse_args(argv), defaults=defaults, allow_multiple_samples=multiple,
    )


@pytest.mark.parametrize(("defaults", "settings"), [
    (CLI_GENERATION_DEFAULTS, (0.6, 50, 256, True)),
    (CHAT_EVAL_GENERATION_DEFAULTS, (0.0, 50, 512, False)),
    (FIXED_EVAL_GENERATION_DEFAULTS, (0.0, None, 128, False)),
])
def test_entry_defaults_are_preserved(defaults, settings):
    effective = _resolve([], defaults)
    assert (effective.temperature, effective.top_k, effective.max_new_tokens, effective.enable_tools) == settings
    assert effective.seed == 42
    assert effective.num_samples == 1


def test_pure_override(tmp_path):
    path = tmp_path / "pure.json"
    path.write_text('{"generation_config_version":1,"pure_llm_mode":true}')
    for flags in (["--generation-config", str(path)], ["--pure-llm-mode"]):
        config = _resolve([*flags, "--tools", "calculator"])
        assert config.engine_kwargs()["pure_llm_mode"] and not config.enable_tools


def test_explicit_cli_overrides_file_without_resetting_other_values(tmp_path):
    path = tmp_path / "generation_config.json"
    path.write_text(json.dumps({"generation_config_version": 1, "temperature": 0.4,
                                "max_new_tokens": 48, "top_k": None,
                                "enable_tools": False, "num_samples": 2}), encoding="utf-8")
    result = _resolve(["--generation-config", str(path), "-t", "0", "--tools", "calculator",
                       "-n", "3", "--seed", "100"], CHAT_EVAL_GENERATION_DEFAULTS, multiple=True)
    assert result.as_dict() == {
        "generation_config_version": 1, "temperature": 0.0, "max_new_tokens": 48, "top_k": None,
        "enable_tools": True, "num_samples": 3, "seed": 100,
    }
    assert result.engine_kwargs()["max_tokens"] == 48
    assert result.tools == "calculator"
    with pytest.raises(ValueError, match="num_samples=1"):
        _resolve(["--generation-config", str(path)], FIXED_EVAL_GENERATION_DEFAULTS)


@pytest.mark.parametrize(("document", "error"), [
    ('{"generation_config_version": 2}', "Unsupported"),
    ('{"generation_config_version": true}', "Unsupported"),
    ('{"generation_config_version": 1, "temperature": true}', "temperature"),
    ('{"generation_config_version": 1, "temperature": 1e999}', "temperature"),
    ('{"generation_config_version": 1, "top_k": -1}', "top_k"),
    ('{"generation_config_version": 1, "seed": 18446744073709551616}', "seed"),
    ('{"generation_config_version": 1, "max_new_tokens": 0}', "max_new_tokens"),
    ('{"generation_config_version": 1, "enable_tools": 1}', "enable_tools"),
    ('{"generation_config_version": 1, "context_policy": {"runtime_max_len": 4096}}', "context_policy"),
    ('{"generation_config_version": 1, "device": "cuda"}', "device"),
    ('{"generation_config_version": 1, "seed": 1, "seed": 2}', "Duplicate"),
    ("[]" + " " * 16384, "exceeds"),
])
def test_invalid_config_is_rejected_before_model_init(tmp_path, document, error):
    path = tmp_path / "settings.json"
    path.write_text(document, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        _resolve(["--generation-config", str(path)])


@pytest.mark.parametrize("temperature", [0.0, 0.6])
def test_same_engine_tokens_and_sampling_masks_for_legacy_kwargs_and_explicit_config(tmp_path, temperature):
    from nanochat.engine import Engine
    from test_engine import ByteTokenizer, MockModel

    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"generation_config_version": 1, "temperature": temperature,
                                "top_k": 50, "num_samples": 3, "max_new_tokens": 12,
                                "seed": 42, "enable_tools": False}), encoding="utf-8")
    settings = _resolve(["--generation-config", str(path)], CHAT_EVAL_GENERATION_DEFAULTS, multiple=True)
    engine = Engine(MockModel(), ByteTokenizer())
    prompt = [1, 2]
    legacy = engine.generate_batch(prompt, num_samples=3, max_tokens=12, temperature=temperature,
                                   top_k=50, enable_tools=False, return_metadata=True)
    actual = engine.generate_batch(prompt, **settings.engine_kwargs(), return_metadata=True)
    assert actual == legacy
