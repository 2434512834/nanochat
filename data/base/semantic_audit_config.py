"""Configuration for the offline semantic review workflow."""

from pathlib import Path
import re

import yaml

from data.base.semantic_dialogue_audit import AVAILABLE_STRATUM_FIELDS, CHECKS, STRATUM_FIELDS
from nanochat.fingerprints import canonical_json_sha256

DIMENSIONS = (*CHECKS, "factual_consistency", "logical_consistency", "instruction_following", "language_quality")
REVIEWER_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
DEFAULTS = {
    "sampling": {"seed": 42, "per_stratum": 30, "max_samples": 3000, "strata_fields": list(STRATUM_FIELDS)},
    "ai_execution": {"offline": True, "timeout_seconds": 60, "retries": 2, "models": {}},
    "review": {"dimensions": list(CHECKS), "min_ai": 2, "min_human": 2, "require_all_dimensions": True},
    "quality_gate": {"min_coverage": 1.0, "min_ai_agreement": 0.8, "min_human_agreement": 0.8,
                     "min_cross_agreement": 0.8, "max_flag_ratio": 0.1,
                     "max_uncertain_ratio": 0.1, "require_adjudication": True},
}


class StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if not isinstance(key, str) or key in keys:
                raise ValueError("YAML requires unique string keys")
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def load_config(path):
    raw = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=StrictLoader)
    required = {"version", "profile_dir", "output_dir", "reviewers"}
    if not isinstance(raw, dict) or not required <= raw.keys() or raw.keys() - required - DEFAULTS.keys():
        raise ValueError("configuration requires version, profile_dir, output_dir and reviewers")
    if type(raw["version"]) is not int or raw["version"] != 1:
        raise ValueError("unsupported semantic audit configuration version")
    for field in ("profile_dir", "output_dir"):
        if not isinstance(raw[field], str) or not raw[field].strip():
            raise ValueError(f"{field} must be a path string")
        raw[field] = str((Path(path).resolve().parent / raw[field]).resolve())
    for section, defaults in DEFAULTS.items():
        override = raw.get(section, {})
        if not isinstance(override, dict) or override.keys() - defaults.keys():
            raise ValueError(f"unknown options in {section}")
        raw[section] = {**defaults, **override}
    roster = raw["reviewers"]
    if (not isinstance(roster, dict) or set(roster) != {"ai", "human", "adjudicator"}
            or any(not isinstance(group, list) for group in roster.values())):
        raise ValueError("reviewers requires ai, human and adjudicator lists")
    names = [name for group in roster.values() for name in group]
    if any(not isinstance(name, str) or not REVIEWER_ID.fullmatch(name) for name in names) or len({n.casefold() for n in names}) != len(names):
        raise ValueError("reviewer IDs must be unique and safe filenames")
    for key, value in raw["sampling"].items():
        if key == "strata_fields":
            if (not isinstance(value, list) or not value or any(field not in AVAILABLE_STRATUM_FIELDS for field in value)
                    or len(set(value)) != len(value)):
                raise ValueError("sampling.strata_fields must name distinct supported fields")
            continue
        if type(value) is not int or (key != "seed" and value < 1):
            raise ValueError(f"invalid sampling option {key}")
    execution = raw["ai_execution"]
    if (type(execution["offline"]) is not bool or type(execution["timeout_seconds"]) is not int
            or not 1 <= execution["timeout_seconds"] <= 600 or type(execution["retries"]) is not int
            or not 0 <= execution["retries"] <= 5 or not isinstance(execution["models"], dict)
            or execution["models"].keys() - set(roster["ai"])):
        raise ValueError("invalid AI execution options")
    for model in execution["models"].values():
        if (not isinstance(model, dict) or set(model) != {"provider", "model"}
                or model["provider"] not in ("openai", "anthropic")
                or not isinstance(model["model"], str) or not model["model"].strip()):
            raise ValueError("AI models require a supported provider and model name")
    review = raw["review"]
    dims = review["dimensions"]
    if (not isinstance(dims, list) or any(not isinstance(x, str) or x not in DIMENSIONS for x in dims)
            or len(set(dims)) != len(dims) or not set(CHECKS) <= set(dims)):
        raise ValueError("review dimensions must be distinct and include the three BASE checks")
    for group in ("ai", "human"):
        value = review[f"min_{group}"]
        if type(value) is not int or not 1 <= value <= len(roster[group]):
            raise ValueError(f"review.min_{group} must fit the reviewer roster")
    if type(review["require_all_dimensions"]) is not bool:
        raise ValueError("require_all_dimensions must be boolean")
    for key, value in raw["quality_gate"].items():
        if key == "require_adjudication":
            if type(value) is not bool or (value and not roster["adjudicator"]):
                raise ValueError("required adjudication needs a configured adjudicator")
        elif type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"invalid quality gate threshold {key}")
    return raw, canonical_json_sha256(raw)
