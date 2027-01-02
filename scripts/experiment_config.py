"""Resolve, inspect, or prepare a named experiment from the shared YAML."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from nanochat.config_catalog import DEFAULT_CATALOG
from nanochat.model_config import GPTConfig, validate_model_config


ROOT = Path(__file__).resolve().parents[1]
SECTIONS = {"model": "models", "dataset": "datasets", "tokenizer": "tokenizers", "training": "training"}


def load_experiment(path, name):
    catalog = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(catalog, dict) or catalog.get("version") != 1:
        raise ValueError("Expected experiment catalog version 1")
    selection = catalog["experiments"][name]
    profiles = {field: selection[field] for field in SECTIONS}
    resolved = dict(selection, name=name, profiles=profiles)
    for field, section in SECTIONS.items():
        key = profiles[field]
        if not isinstance(key, str) or not isinstance(catalog[section].get(key), dict):
            raise ValueError(f"{name}.{field} must name a mapping in {section}")
        resolved[field] = catalog[section][key]
    config = GPTConfig(**resolved["model"])
    validate_model_config(config)
    if resolved["tokenizer"].get("vocab_size") != config.vocab_size:
        raise ValueError(f"{name}: model and tokenizer vocabulary sizes differ")
    stages = resolved["training"]["stages"]
    if stages.keys() != resolved["dataset"]["files"].keys():
        raise ValueError(f"{name}: training stages and dataset files must have matching names")
    for stage, settings in stages.items():
        length = settings["max_seq_len"]
        if type(length) is not int or not 0 < length <= config.sequence_len:
            raise ValueError(f"{name}.{stage}: invalid sequence length for the configured model")
    return resolved, config


def check_model(resolved, config):
    import torch

    from nanochat.gpt import GPT

    with torch.device("meta"):
        model = GPT(config)
    params = model.num_scaling_params()["total"]
    expected = resolved.get("expected_parameters", params)
    if params != expected:
        raise ValueError(f"Model has {params:,} parameters, expected {expected:,}")
    return {"parameters": params, "attention_head_dim": config.attention_head_dim,
            "rotary_capacity": model.rotary_capacity}


def train_tokenizer(resolved):
    from scripts.tok_train import main as tok_train

    tokenizer = resolved["tokenizer"]
    fit = tokenizer.get("fit")
    if not fit or fit.get("dataset") != resolved["profiles"]["dataset"]:
        raise ValueError("Select an experiment with a local tokenizer fit for its dataset")
    data = resolved["dataset"]
    with TemporaryDirectory() as tmp:
        quotas = Path(tmp) / "quotas.json"
        quotas.write_text(json.dumps(fit["quotas"]), encoding="utf8")
        return tok_train([
            "--dataset-path", str(ROOT / data["root"] / data["tokenizer_parquet"]),
            "--dataset-root-id", fit["dataset_root_id"],
            "--output-dir", str((ROOT / tokenizer["artifact"]).parent),
            "--vocab-size", str(tokenizer["vocab_size"]),
            "--seed", str(fit["seed"]),
            "--doc-cap", str(fit["doc_cap"]), "--max-chars", str(fit["max_chars"]),
            "--quota-field", fit["quota_field"], "--quotas-json", str(quotas),
            *([] if fit.get("auxiliary_dictionary", True) else ["--no-auxiliary-dictionary"]),
            *(["--auxiliary-two-character-words"] if fit.get("auxiliary_two_character_words", False) else []),
            *(["--dictionary-char-budget", str(fit["dictionary_char_budget"])]
              if "dictionary_char_budget" in fit else []),
            *(["--sample-xlsx-reference", str(ROOT / fit["sample_xlsx_reference"])]
              if fit.get("sample_xlsx_reference") else []),
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--config", type=Path, default=DEFAULT_CATALOG)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check-model", action="store_true", help="Build on the meta device and check model geometry")
    action.add_argument("--train-tokenizer", action="store_true", help="Fit or reuse the registered local tokenizer")
    args = parser.parse_args()
    try:
        resolved, config = load_experiment(args.config, args.experiment)
        if args.train_tokenizer:
            return train_tokenizer(resolved)
        if args.check_model:
            resolved["model_check"] = check_model(resolved, config)
        print(json.dumps(resolved, ensure_ascii=False, indent=2))
    except (AttributeError, KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
