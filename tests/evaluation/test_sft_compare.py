import hashlib
import json

import pytest

from scripts.evaluation import sft_compare
from scripts.evaluation.dialogue_eval import generate_dialogue
from tasks.sft.sft_audit import audit_split


def test_generated_history_uses_model_output_and_never_reference_answer():
    class Tokenizer:
        def __init__(self):
            self.histories = []

        def render_for_completion(self, conversation, *, assistant_prefill_mode):
            self.histories.append(list(conversation["messages"]))
            return [1]

        def get_stop_token_ids(self):
            return [3]

        def decode(self, tokens):
            assert tokens == [2]
            return "Model answer"

    class Engine:
        def generate_batch(self, prompt, **kwargs):
            assert kwargs["include_terminal_tokens"]
            return [prompt + [2, 3]], None

    dialogue = [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "Reference answer"},
        {"role": "user", "content": "Follow-up"},
        {"role": "assistant", "content": "Model answer"},
    ]
    for history, expected in (("reference", "Reference answer"), ("generated", "Model answer")):
        tokenizer = Tokenizer()
        results = list(
            generate_dialogue(
                Engine(),
                tokenizer,
                dialogue,
                context_limit=10,
                max_new_tokens=5,
                history=history,
            )
        )
        assert tokenizer.histories[1][1]["content"] == expected
        assert [row["exact_match"] for row in results] == [False, True]
        assert all(row["stopped"] for row in results)


def test_hub_validation_prompts_are_checked_against_final_test(tmp_path, monkeypatch):
    configuration = tmp_path / "mixture.json"
    config = {
        "train": [{"task": "smoltalk", "split": "train"}],
        "val": [{"task": "smoltalk", "split": "test"}],
    }
    payload = json.dumps(config).encode()
    configuration.write_bytes(payload)
    hub_identity = [{"fingerprint": "fixture"}]
    components = {
        "mixture": {
            "config": {
                "schema": "nanochat.sft_mixture_config.v1",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        },
        "builtin_hub_datasets": hub_identity,
    }
    monkeypatch.setattr(sft_compare, "collect_hub_dataset_contracts", lambda *tasks: hub_identity)
    monkeypatch.setattr(
        sft_compare,
        "build_task",
        lambda entry: [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "What is this?" if entry["split"] == "test" else "Where?",
                    },
                    {"role": "assistant", "content": "Training dataset answer"},
                ],
            }
        ],
    )
    test_input = tmp_path / "test.jsonl"
    test_input.write_text(
        '{"prompt":"What is this?","completion":"Other answer"}\n', encoding="utf-8"
    )
    test = audit_split("test", [test_input])
    with pytest.raises(ValueError, match="final test overlaps SFT val Hub source"):
        sft_compare.verify_hub_holdout({}, components, test, configuration)
