"""Versioned admission policies for shared text validation."""

from dataclasses import asdict, dataclass

from nanochat.fingerprints import canonical_json_sha256

TEXT_POLICY_VERSION = "nanochat.text_policy.v1"


@dataclass(frozen=True)
class TextPolicy:
    name: str
    block_safety: bool = True
    strict_chinese: bool = False

    def identity(self):
        values = {"version": TEXT_POLICY_VERSION, **asdict(self)}
        return {**values, "sha256": canonical_json_sha256(values)}


BASE_DIALOGUE_POLICY = TextPolicy("base_dialogue")
CHINESE_PRETRAIN_POLICY = TextPolicy("chinese", strict_chinese=True)
MULTILINGUAL_PRETRAIN_POLICY = TextPolicy("multilingual")
PRETRAIN_POLICIES = {policy.name: policy for policy in (CHINESE_PRETRAIN_POLICY, MULTILINGUAL_PRETRAIN_POLICY)}
