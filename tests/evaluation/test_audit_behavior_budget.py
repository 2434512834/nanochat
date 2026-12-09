import json
from types import SimpleNamespace

from chat.chat import ChatSession
from scripts.evaluation import behavior_eval


def test_behavior_budget_respects_context_and_continues_after_oversize_prompt(tmp_path, monkeypatch):
    engine = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(sequence_len=32)))
    tokenizer = SimpleNamespace(get_eos_token_id=lambda: 0, get_stop_token_ids=lambda: [0],
                                semantic_fingerprint="sha256:" + "a" * 64)
    session = ChatSession(engine, tokenizer)
    reference = {"source": "sft", "model_tag": "fixture", "step": 1, "checkpoint_sha256": "sha256:" + "b" * 64}
    monkeypatch.setattr(behavior_eval, "load_chat_session", lambda *args: (session, {"resolved_checkpoint": reference}))
    monkeypatch.setattr(session, "render_messages_for_completion", lambda messages, **kwargs:
                        [1] * (33 if messages[0]["content"] == "overflow" else 4))
    seen = []

    def generate(messages, *, prompt_fit, max_tokens, **kwargs):
        seen.append(max_tokens)
        assert prompt_fit.truncated_tokens == 0 and prompt_fit.tokens == [1] * 4
        return SimpleNamespace(text="2", token_ids=[2])

    monkeypatch.setattr(session, "generate_messages_reply", generate)
    suite, output = tmp_path / "suite.jsonl", tmp_path / "report.json"
    cases = [{"id": f"case-{i}", "kind": "reasoning", "prompt": prompt,
              "answer_verifier": {"type": "exact", "expected": "2"}}
             for i, prompt in enumerate(("overflow", "What is one plus one?"))]
    suite.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    behavior_eval.main(["--suite", str(suite), "--output", str(output), "--model-tag", "fixture", "--step", "1"])
    rows = json.loads(output.read_bytes())["generation_budgets"]
    assert any(row["status"] == "context_overflow" and row["max_new_tokens"] == 0 for row in rows)
    assert seen and all(budget == 29 for budget in seen)
    assert any(row["context_limited"] and row["status"] == "generated" for row in rows)
