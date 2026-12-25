"""Ablate generation, ranking and stopping without giving search reference labels."""
import json

import pytest
import torch

from nanochat.reasoning.scaling import Policy, search
from scripts import reasoning_search


def _draw(outputs, calls):
    responses = iter(outputs)

    def draw(prompt, cap, seed, temperature):
        calls.append((prompt, cap, seed, temperature))
        return next(responses)

    return draw


def test_fixed_candidates_and_verification_are_independent():
    attempts = [("9", 2), ("4", 2), ("9", 2)]
    options = dict(routing="fixed", candidates=3, refinements=0, budget=12)
    calls = []
    result = search("2+2", _draw(attempts, calls), Policy(**options))
    assert result["answer"] == "4" and result["stop_reason"] == "verified"
    assert [call[2] for call in calls] == [42, 43]
    result = search("2+2", _draw(attempts, []), Policy(**options, early_stop=False))
    assert result["answer"] == "4" and result["attempts"] == 3
    result = search("2+2", _draw(attempts, []), Policy(**options, verification="off"))
    assert result["answer"] == "9" and result["agreement"] == 2 / 3
    result = search("x", _draw(attempts[1:] + attempts[:1], []), Policy(**options, ranking="first"))
    assert result["answer"] == "4"
    result = search("x", _draw(attempts[1:] + attempts[:1], []), Policy(**options, ranking="latest"))
    assert result["answer"] == "9"
    assert search("x", _draw(attempts, []), Policy())["attempts"] == 1


def test_revisions_consume_previous_draft_and_exit_when_stable():
    policy = Policy(routing="fixed", candidates=2, refinements=4, refinement_source="latest",
                    patience=2, budget=24)
    calls = []
    draw = _draw([("a", 2), ("b", 2), ("c", 2), ("c", 2), ("c", 2)], calls)
    result = search("prompt", draw, policy)
    assert result["answer"] == "c" and result["stop_reason"] == "stable"
    assert "\nb\n" in calls[2][0] and "\nc\n" in calls[3][0]
    assert result["attempts"] == 5 and result["tokens"] == sum(e["tokens"] for e in result["trace"]) == 10
    assert [e["phase"] for e in result["trace"]] == ["candidate"] * 2 + ["refinement"] * 3
    disabled = Policy(**{**vars(policy), "early_stop": False})
    assert search("prompt", _draw([("z", 2)] * 6, []), disabled)["attempts"] == 6


def test_budget_counts_failures_and_verifier_scores_only_distinct_completions():
    policy = Policy(routing="fixed", ranking="verifier", candidates=5, refinements=0,
                    budget=20, verifier_budget=11)
    seen = []

    def score(question, response, remaining):
        seen.append((question, response, remaining))
        if remaining < 5:
            return None, 0
        return (0.1 if response == "a" else 0.8), 5

    draw = _draw([(None, 3), ("a", 2), ("a", 2), ("b", 2), ("c", 2)], [])
    result = search("p", draw, policy, scorer=score)
    assert seen == [("p", "a", 11), ("p", "b", 6), ("p", "c", 1)]
    assert result["answer"] == "b" and result["first"] is None and result["stop_reason"] == "verifier_limit"
    assert result["verifier_tokens"] == sum(e["verifier_tokens"] for e in result["trace"]) == 10
    assert result["tokens"] == 11 and result["attempts"] == 5
    assert [item["text"] for item in result["samples"]] == ["a", "a", "b"]
    exhausted = search("p", _draw([(None, 2)], []), Policy(budget=2, routing="fixed"))
    assert exhausted["answer"] is None and exhausted["stop_reason"] == "budget"
    empty = search("p", _draw([(None, 0)], []), Policy(routing="fixed"))
    assert empty["tokens"] == 0 and empty["stop_reason"] == "context" and empty["attempts"] == 1


@pytest.mark.parametrize("score", [(float("nan"), 1), (float("inf"), 1), (0, -1), (0, 0), (0, 5), (None, 1)])
def test_invalid_verifier_result(score):
    policy = Policy(ranking="verifier", verifier_budget=4)
    with pytest.raises(ValueError, match="verifier"):
        search("x", _draw([("a", 2)], []), policy, scorer=lambda *args: score)


@pytest.mark.parametrize("options", [
    {"ranking": "verifier"}, {"verification": "unknown"}, {"ranking": "first", "consensus": 2},
    {"early_stop": 1}, {"patience": 2}, {"routing": "unknown"}, {"verifier_dir": "unbound"},
    {"verifier_budget": True}, {"refinement_source": "invalid"},
])
def test_invalid_policies(options):
    with pytest.raises(ValueError):
        Policy(**options)


def test_cli_reward_readout_is_bound_to_model_and_rejects_seen_prompts(tmp_path, monkeypatch, capsys):
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.gpt import GPT
    from nanochat.model_config import bind_model_config
    from scripts import reward_train
    from test_checkpoint_manager import make_tokenizer, small_config
    import sys

    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.compute_dtype = "float32"
    cfg.sequence_len = 128
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        model = GPT(cfg)
        model.init_weights()
        save_checkpoint(tmp_path, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
        save_checkpoint(tmp_path, 1, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
        source = ["--source-dir", str(tmp_path), "--source-step", "0"]
        head = tmp_path / "readout.pt"
        command = ["reward_train", *source, "--kind", "pair", "--output", str(head), "--epochs", "2"]
        for label in ("train", "validation"):
            path = tmp_path / label
            path.write_text(json.dumps(dict(prompt=label, chosen="x", rejected="y")), encoding="utf-8")
            command.extend(["--" + label, str(path)])
        monkeypatch.setattr(sys, "argv", command)
        reward_train.main()

    # Real Engine without replacing decoding, including the no-space context boundary.
    reasoning_search.main([*source, "--prompt", "abc", "--budget", "4", "--routing", "fixed",
                           "--candidates", "2", "--refinements", "0", "--no-early-stop"])
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert result["attempts"] == 2 and 0 < result["tokens"] <= 4
    reasoning_search.main([*source, "--prompt", "x" * 128])
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["stop_reason"] == "context"

    # Deterministic completed candidates let us exercise the real trained head regardless of tiny-model EOS.
    calls = []
    monkeypatch.setattr(reasoning_search, "decoder", lambda *_: _draw([("x", 2), ("y", 2)], calls))
    options = [*source, "--ranking", "verifier", "--verifier-head", str(head), "--verifier-budget", "80",
               "--routing", "fixed", "--candidates", "2", "--refinements", "0"]
    reasoning_search.main([*options, "--prompt", "blind"])
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["answer"] == max(report["samples"], key=lambda item: item["score"])["text"]
    assert report["verifier"]["kind"] == "pair"
    assert report["verifier"]["checkpoint_id"] == report["checkpoint_id"]
    expected = sum(len(tok.render_conversation({"messages": [
        {"role": "user", "content": "blind"}, {"role": "assistant", "content": text},
    ]})[0]) for text in ("x", "y"))
    assert report["verifier_tokens"] == expected
    for prompt in (" train ", "validation"):
        with pytest.raises(ValueError, match="overlaps"):
            reasoning_search.main([*options, "--prompt", prompt])
    with pytest.raises(ValueError, match="matching"):
        reasoning_search.main([*options, "--prompt", "blind", "--verifier-dir", str(tmp_path), "--verifier-step", "1"])
    assert [prompt for prompt, *_ in calls] == ["blind", "blind"]


def test_cli_dev_projects_out_gold_and_environment(tmp_path, monkeypatch, capsys):
    dev = tmp_path / "dev.jsonl"
    dev.write_text(json.dumps(dict(prompt="question", answer="private", verifier="exact",
                                   environment={}, difficulty=0.9)), encoding="utf-8")

    def generate(source, rows, policy, device, **kwargs):
        assert rows == [dict(prompt="question", difficulty=0.9)]
        return [dict(checkpoint_id="a", verifier=None, answer="other", attempts=1, tokens=2)]

    monkeypatch.setattr(reasoning_search, "generate_batch", generate)
    reasoning_search.main(["--source-dir", "unused", "--source-step", "0", "--dev", str(dev)])
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["accuracy"] == 0


def test_candidate_scores_separate_oracle_majority_and_first():
    from scripts.reasoning_search import evaluate
    row = dict(prompt="copy", verifier="exact", answer="yes")
    def prediction(texts, answer, attempts):
        return dict(first=texts[0], answer=answer, samples=[dict(text=t) for t in texts],
                    attempts=attempts, tokens=8)
    results = [prediction(["no", "yes", "yes"], "yes", 3),
               prediction(["no", "yes"], "no", 2),
               prediction(["no", "yes", "yes"], "yes", 4)]
    scores = evaluate([row] * 3, results, candidate_metrics=True)
    assert scores["candidate_metrics"] == dict(first_accuracy=0, any_retained_correct=1,
        exact_majority_accuracy=1/3, majority_decisions=1, selected_accuracy=2/3)
    for value in [-0.1, True, 1.1, float("nan")]:
        with pytest.raises(ValueError, match="Agreement"):
            evaluate([row], [dict(results[0], agreement=value)])
