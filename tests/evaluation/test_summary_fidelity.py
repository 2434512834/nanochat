import json
from types import SimpleNamespace

from chat.chat import ChatSession, PromptFit
from scripts.evaluation import summary_fidelity


def test_summary_rendering_enforces_budget_after_reencoding(monkeypatch):
    tokenizer = SimpleNamespace(
        get_eos_token_id=lambda: 0,
        get_stop_token_ids=lambda: [0],
        encode_ordinary=lambda text: list(text.encode()),
        decode=lambda tokens: bytes(tokens).decode(errors="replace"),
        render_for_completion=lambda conversation, **_: list(
            "".join(message["content"] for message in conversation["messages"]).encode()
        ),
    )
    session = ChatSession(SimpleNamespace(), tokenizer)
    # Three invalid generated UTF-8 bytes can expand to nine bytes after decoding.
    monkeypatch.setattr(session, "_summarize_messages", lambda *args, **kwargs: "\ufffd" * 3)
    messages = [
        {"role": "user", "content": "history " * 40},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "question"},
    ]
    fit = session.render_messages_for_completion_with_budget(
        messages, max_context_tokens=128, max_new_tokens=8, summary_compression_tokens=3,
    )
    assert fit.summary_tokens == 3
    assert fit.messages[-1] == messages[-1]


def test_summary_fidelity_scores_regression_and_reports_uncompressed_case(tmp_path, monkeypatch):
    class Session:
        def get_model_context_tokens(self):
            return 1024

        def render_messages_for_completion_with_budget(self, messages, **options):
            assert messages[-1]["role"] == "user"
            if options["max_context_tokens"] == 1024 or "短" in messages[0]["content"]:
                return PromptFit([1] * 20, 20, 0)
            return PromptFit([2] * 10, 20, 10, compressed_tokens=10, summary_tokens=4)

        def generate_messages_reply(self, messages, *, prompt_fit, **options):
            assert options["temperature"] == 0
            return SimpleNamespace(text="上海" if prompt_fit.summary_tokens else "广州")

    monkeypatch.setattr(summary_fidelity, "load_chat_session", lambda *args: (Session(), {"step": 7}))
    cases = [
        {
            "messages": [
                {"role": "user", "content": text},
                {"role": "assistant", "content": "好的。"},
                {"role": "user", "content": "目的地是哪里？"},
                {"role": "assistant", "content": "广州"},
            ],
            "verifier": {"type": "exact", "expected": "广州"},
        }
        for text in ("目的地是广州。", "简短记录，目的地是广州。")
    ]
    source, output = tmp_path / "cases.jsonl", tmp_path / "report.json"
    source.write_text("\n".join(map(json.dumps, cases)), encoding="utf-8")
    assert summary_fidelity.main([
        "--input", str(source), "--output", str(output), "--model-tag", "test", "--context-limit", "512",
    ]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["step"] == 7
    assert report["scored_pairs"] == report["lost_after_compression"] == 1
    assert report["loss_rate_on_full_correct"] == 1
    assert [row["status"] for row in report["rows"]] == ["scored", "compression_not_needed"]
