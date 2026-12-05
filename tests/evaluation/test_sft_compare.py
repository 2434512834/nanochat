import hashlib
import json

import pytest

from scripts.evaluation import sft_compare
from scripts.evaluation.dialogue_eval import generate_dialogue
from tasks import smoltalk
from tasks.common import HubDataset
from tasks.sft.sft_audit import audit_split


def test_generated_history_uses_model_output_and_never_reference_answer():
    class Tokenizer:
        def __init__(self):
            self.histories = []

        def render_for_completion(self, conversation, *, assistant_prefill_mode):
            self.histories.append(list(conversation["messages"]))
            return [1]

        def get_stop_token_ids(self):
            return [3, 4]

        def get_eos_token_id(self):
            return 3

        def decode(self, tokens):
            assert tokens == [2]
            return "Model answer"

    class Engine:
        def __init__(self, profile):
            self.profile = profile

        def generate_batch(self, prompt, **kwargs):
            assert kwargs["include_terminal_tokens"]
            assert kwargs["seed"] == 42
            if self.profile == "sampling":
                assert (kwargs["temperature"], kwargs["top_k"], kwargs["top_p"]) == (0.7, 50, 0.9)
            else:
                assert (kwargs["temperature"], kwargs["top_k"]) == (0, 1)
            return [prompt + [2, 3]], None

    dialogue = [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "Reference answer"},
        {"role": "user", "content": "Follow-up"},
        {"role": "assistant", "content": "Model answer"},
    ]
    for history, expected, profile in (
        ("reference", "Reference answer", "greedy"), ("generated", "Model answer", "sampling"),
    ):
        tokenizer = Tokenizer()
        results = list(
            generate_dialogue(
                Engine(profile),
                tokenizer,
                dialogue,
                context_limit=10,
                max_new_tokens=5,
                history=history,
                generation_profile=profile,
            )
        )
        assert tokenizer.histories[1][1]["content"] == expected
        assert [row["exact_match"] for row in results] == [False, True]
        assert all(row["stopped"] for row in results)
        assert [row["finish_reason"] for row in results] == ["eos", "eos"]
        assert [row["repeated_reply"] for row in results] == [False, True]

    class OutcomeEngine:
        def __init__(self, tokens):
            self.tokens = tokens

        def generate_batch(self, prompt, **kwargs):
            return [prompt + self.tokens], None

    tokenizer = Tokenizer()
    tokenizer.decode = lambda tokens: "请耐心等候请耐心等候请耐心等候" if tokens else ""
    for tokens, context_limit, budget, reason in (
        ([4], 10, 5, "stop_token"),
        ([2, 2], 10, 2, "max_new_tokens"),
        ([2, 2], 3, 5, "context_truncated"),
        ([2], 10, 5, "unexpected_end"),
    ):
        result = next(generate_dialogue(
            OutcomeEngine(tokens), tokenizer, dialogue[:2], context_limit=context_limit,
            max_new_tokens=budget, history="reference",
        ))
        assert result["finish_reason"] == reason
        assert result["empty_reply"] == (tokens == [4])
        assert result["repeated_phrase"] == (None if tokens == [4] else "请耐心等候")


@pytest.mark.parametrize(
    ("train_lineage", "val_prompt", "error"),
    [
        ({"source_group_id": "train-article"}, "What is this?", "overlaps SFT val Hub source"),
        ({"source_group_id": "test-article"}, "When?", "article isolation failed against SFT train"),
        ({}, "When?", r"missing=\{'train': 1, 'val': 0\}"),
        ({"source_group_id": "train-article"}, "When?", None),
    ],
)
def test_smoltalk_holdout_checks_prompts_and_article_lineage(tmp_path, monkeypatch, train_lineage, val_prompt, error):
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

    def load_dataset(repo_id, *, split):
        assert repo_id == "HuggingFaceTB/smol-smoltalk"
        lineage = {"metadata": {"source_group_id": "val-article"}} if split == "test" else train_lineage
        return HubDataset([{
            **lineage,
            "source": "openhermes-50k",
            "messages": [
                {"role": "user", "content": val_prompt if split == "test" else "Where?"},
                {"role": "assistant", "content": "Hub answer"},
            ],
        }])

    monkeypatch.setattr(smoltalk, "load_hub_dataset", load_dataset)
    assert smoltalk.SmolTalk("train")[0]["metadata"] == {**train_lineage, "hub_source": "openhermes-50k"}
    test_input = tmp_path / "test.jsonl"
    test_input.write_text(
        '{"prompt":"What is this?","completion":"Other answer","source_group_id":"test-article"}\n', encoding="utf-8"
    )
    test = audit_split("test", [test_input])
    if error:
        with pytest.raises(ValueError, match=error):
            sft_compare.verify_hub_holdout({}, components, test, configuration)
    else:
        reports = sft_compare.verify_hub_holdout({}, components, test, configuration)
        assert reports.keys() == {"hub_train", "hub_val"}
        assert all(report["formal_training_allowed"] for report in reports.values())


def test_math_scoring_and_mixture_budget(monkeypatch):
    from scripts.evaluation.sft_mixture_compare import compare_mixtures

    case = {
        "group": "novel", "scoring": "math", "source": "test",
        "messages": [{"role": "user", "content": "Compute"}, {"role": "assistant", "content": "7"}],
    }
    monkeypatch.setattr(sft_compare, "Engine", lambda model, tokenizer: model)
    monkeypatch.setattr(sft_compare, "generate_dialogue", lambda model, *args, **kwargs: iter([{
        "status": "generated", "generation": model, "reference": "7", "message_index": 1,
        "exact_match": False,
    }]))
    def score(answer):
        return sft_compare.evaluate_cases(answer, None, [case], context_limit=64, max_new_tokens=8)

    base, baseline, candidate = score("4"), score("6"), score("1+2*3")
    first, _ = sft_compare.paired_report([case], base, baseline)
    second, _ = sft_compare.paired_report([case], base, candidate)
    common = {
        "schema": "nanochat.sft_final_comparison.v1",
        "base_checkpoint": {"step": 10}, "tokenizer_fingerprint": "tokenizer",
        "test_plan_fingerprint": "test", "generation": {"max_new_tokens": 8}, "device_type": "cpu",
        "sft_training_budget": {"optimizer_steps": 2, "nominal_training_tokens": 128},
    }
    before = {**common, "summary": first, "sft_data_contract": {"mix": "baseline"}, "sft_checkpoint": {"tag": "a"}}
    after = {**common, "summary": second, "sft_data_contract": {"mix": "candidate"}, "sft_checkpoint": {"tag": "b"}}
    assert compare_mixtures(before, after)["summary"][0]["delta"] == 1.0
    with pytest.raises(ValueError, match="identical optimizer-step"):
        compare_mixtures(before, {**after, "sft_training_budget": {"optimizer_steps": 3}})


def test_paired_score_separates_quality_from_coverage():
    case = {
        "group": "novel", "scoring": "exact", "source": "test",
        "messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}],
    }
    correct = {"status": "generated", "exact_match": True}
    incorrect = {"status": "generated", "exact_match": False}
    skipped = {"status": "context_limit"}
    base = [incorrect, correct, correct, incorrect, skipped]
    sft = [correct, incorrect, correct, incorrect, correct]

    def keyed(turns):
        return [([index, "reference", 1], turn) for index, turn in enumerate(turns)]

    summary, _ = sft_compare.paired_report([case] * len(base), keyed(base), keyed(sft))
    row = summary[0]
    assert row["delta"] == 1 / 5
    assert row["paired_generated"] == 4
    assert row["paired_score"] == {
        "both_correct": 1, "both_incorrect": 1, "improved": 1, "regressed": 1, "delta": 0,
    }

    summary, _ = sft_compare.paired_report([case], keyed([skipped]), keyed([correct]))
    assert summary[0]["paired_score"]["delta"] is None


def test_final_test_blocks_same_article_with_different_prompt():
    from scripts.evaluation.sft_compare import audit_article_holdout

    train = [{"source": "train.jsonl:1", "metadata": {"source_group_id": "article-1"}}]
    test = {"_rows": [{"source": "test.jsonl:3", "metadata": {"parent_document_ids": ["article-1"]}}]}
    with pytest.raises(ValueError, match="test article isolation failed.*train"):
        audit_article_holdout("train", train, test)
    test["_rows"][0]["metadata"] = {"source_group_id": "other"}
    audit_article_holdout("train", train, test)
    test["_rows"][0]["metadata"] = {}
    with pytest.raises(ValueError, match="missing=.*val.*1"):
        audit_article_holdout("train", train, test)


def test_configured_verifier_checks_only_the_annotated_answer():
    case = {
        "messages": [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}],
        "metadata": {"evaluation_checks": {"1": {
            "entity": {"type": "contains", "contains": ["Paris"]},
            "instruction": {"type": "exact", "expected": "Paris"},
            "number": {"type": "numeric_tokens", "expected": ["17"]},
        }}},
    }
    from scripts.evaluation.sft_compare import case_verifiers

    checks = case_verifiers(case)[1]
    assert checks["entity_consistency"].verify("", "Paris and London").correct
    assert not checks["verifiable_instruction"].verify("", "Paris and London").correct
    assert checks["number_consistency"].verify("", "发了１７张").correct
    assert not checks["number_consistency"].verify("", "发了117张").correct
