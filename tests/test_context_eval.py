import json
from types import SimpleNamespace

from nanochat.context_eval import (
    KINDS, POSITIONS, build_probe, probe_suite_sha256, score_probe, summarize_probes,
)


def _encode(prompt):
    return list(prompt.encode("utf-8"))


def test_probe_uses_actual_tokens_without_truncation_and_places_needle():
    probes = []
    for position in POSITIONS:
        probe, tokens = build_probe(
            kind="copy", position=position, target_input_tokens=2_000,
            seed=17, context_limit=2_100, max_new_tokens=32,
            encode_prompt=_encode,
        )
        assert probe["status"] == "ready"
        assert probe["actual_input_tokens"] == len(tokens) <= 2_000
        assert probe["actual_input_tokens"] + 32 <= 2_100
        assert not probe["truncated"]
        assert probe["prompt"].count(probe["answer"]) == 1
        probes.append(probe)
    assert probes[0]["needle_char_offset"] < probes[1]["needle_char_offset"] < probes[2]["needle_char_offset"]
    assert len({probe_suite_sha256([probe]) for probe in probes}) == 3


def test_probe_generator_is_reproducible_and_rejects_unavailable_length():
    for kind in KINDS:
        arguments = dict(kind=kind, position="middle", target_input_tokens=1_000,
                         seed=83, context_limit=1_100, max_new_tokens=24,
                         encode_prompt=_encode)
        first, first_tokens = build_probe(**arguments)
        second, second_tokens = build_probe(**arguments)
        assert first == second and first_tokens == second_tokens
    too_short, _ = build_probe(kind="name", position="head", target_input_tokens=20,
                               seed=1, context_limit=512, max_new_tokens=16,
                               encode_prompt=_encode)
    assert too_short["status"] == "unsupported"
    assert too_short["truncated"] is False
    beyond_capacity, _ = build_probe(kind="name", position="head", target_input_tokens=600,
                                      seed=1, context_limit=512, max_new_tokens=16,
                                      encode_prompt=_encode)
    assert beyond_capacity["status"] == "unsupported"


def test_scoring_and_effective_length_are_limited_to_tested_positions():
    probe, _ = build_probe(kind="name", position="head", target_input_tokens=1_000,
                           seed=1, context_limit=1_100, max_new_tokens=24,
                           encode_prompt=_encode)
    assert probe["status"] == "ready"
    scored = score_probe(probe, f" {probe['answer']}。 ")
    assert scored["normalized_correct"] and not scored["strict_correct"]
    rows = []
    for length in (128, 256):
        for position in POSITIONS:
            rows.append({"target_input_tokens": length, "actual_input_tokens": length,
                         "position": position,
                         "status": "scored", "strict_correct": length == 128,
                         "normalized_correct": length == 128 or position != "tail"})
    report = summarize_probes(rows, accuracy_threshold=1.0, min_cases_per_position=1)
    assert report["largest_passing_target_input_tokens"] == 128
    assert report["largest_passing_actual_input_tokens"] == 128
    assert report["by_target_length"][128]["passes_probe_threshold"]
    assert not report["by_target_length"][256]["passes_probe_threshold"]
    assert report["by_target_length"][256]["by_position"]["tail"]["accuracy"] == 0.0


def test_context_cli_report_records_actual_lengths_and_run_identity(tmp_path, monkeypatch):
    from scripts import context_eval as cli

    class Tokenizer:
        def get_bos_token_id(self):
            return 1

        def __call__(self, prompt, *, prepend):
            return [prepend, *prompt.encode("utf-8")]

        def decode(self, tokens):
            return bytes(tokens).decode("utf-8")

    class Policy:
        train_context_len = 1024
        validated_context_len = None
        runtime_max_len = 1024

        def check_request(self, prompt_len, max_tokens, *, model):
            if prompt_len + max_tokens > self.runtime_max_len:
                raise ValueError("request exceeds checkpoint capacity")

    class Engine:
        def __init__(self, *_args):
            pass

        def generate_batch(self, tokens, **_kwargs):
            assert _kwargs["return_metadata"]
            return [[*tokens, ord("X")]], None, [{"finish_reason": "eos"}]

    class Recorder:
        run_id = "a" * 32
        attempt_id = "b" * 32

        def __init__(self, *_args, **_kwargs):
            self.events = []

        def log(self, event, **_fields):
            self.events.append(event)

        def close(self):
            pass

    model = SimpleNamespace(config=object(), cos=SimpleNamespace(dtype="float32"),
                            attention_backend="sdpa")
    monkeypatch.setattr(cli, "compute_init", lambda _device_type: (False, 0, 0, 1, "cpu"))
    monkeypatch.setattr(cli, "compute_cleanup", lambda: None)
    monkeypatch.setattr(cli, "load_model", lambda *_args, **_kwargs: (
        model, Tokenizer(), {"checkpoint_id": "checkpoint-1", "step": 8,
                             "run_identity": {"run_id": "training"}}))
    monkeypatch.setattr(cli, "resolve_context_policy", lambda *_args: Policy())
    monkeypatch.setattr(cli, "tokenizer_sha256", lambda _tokenizer: "0" * 64)
    monkeypatch.setattr(cli, "local_device_topology", lambda *_args: {"rank": 0})
    monkeypatch.setattr(cli, "RunRecorder", Recorder)
    monkeypatch.setattr(cli, "Engine", Engine)

    output = tmp_path / "context.json"
    assert cli.main(["--source", "base", "--device-type", "cpu",
                     "--target-lengths", "512", "--max-new-tokens", "16",
                     "--repeats", "1", "--min-cases-per-position", "1",
                     "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["run_identity"] == {
        "evaluation": {"run_id": "a" * 32, "attempt_id": "b" * 32},
        "training": {"run_id": "training"},
    }
    assert len(report["items"]) == len(KINDS) * len(POSITIONS)
    assert all(item["status"] == "scored" and item["completion"] == "X"
               and item["generated_tokens"] == 1 and not item["truncated"]
               and item["actual_input_tokens"] <= 512 for item in report["items"])
    assert report["summary"]["by_target_length"]["512"]["scored"] == 12
    assert all(row["finish_reason"] == "eos" and row["context_band"] == "training"
               for row in report["items"])

    join = tmp_path / "join.json"
    assert cli.main(["--source", "base", "--device-type", "cpu", "--probe-suite", "join",
                     "--target-lengths", "512", "--max-new-tokens", "16",
                     "--output", str(join)]) == 0
    assert len(json.loads(join.read_text())["items"]) == 8 * len(POSITIONS)


def test_join_answer_and_evidence_are_independent():

    row, _ = build_probe(kind="join", seed=21, position="middle",
                         target_input_tokens=300, context_limit=360, max_new_tokens=12,
                         encode_prompt=lambda text: list(text.encode()))
    amount, project, rule = row["answer"].split("/")
    assert score_probe(row, row["answer"])["normalized_correct"]
    swapped = score_probe(row, f"{amount}/{rule}/{project}")
    assert swapped["answer_correct"] and not swapped["evidence_correct"]
    wrong = score_probe(row, f"0/{project}/{rule}")
    assert wrong["evidence_correct"] and not wrong["answer_correct"]

