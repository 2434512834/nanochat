from contextlib import nullcontext

import pytest
import tiktoken
import torch

from chat.chat import ChatSession
from chat.chat_cli import parse_args, run_chat_turn
from chat.continuous_batching import ContinuousBatchingEngine
from chat.engine import Engine
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.tokenizer.tokenizer import SPLIT_PATTERN, TOKENIZER_ADDED_TOKENS, RustBPETokenizer


@pytest.fixture
def tokenizer():
    return RustBPETokenizer(tiktoken.Encoding(
        name="self_consistency_fixture",
        pat_str=SPLIT_PATTERN,
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={token: 256 + i for i, token in enumerate(TOKENIZER_ADDED_TOKENS)},
    ))


class ScriptedEngine:
    def __init__(self, tokenizer, candidates):
        self.tokenizer = tokenizer
        self.candidates = candidates
        self.calls = []

    def generate_batch(self, tokens, *, num_samples, include_terminal_tokens=True, **kwargs):
        self.calls.append((list(tokens), num_samples, kwargs))
        rows = [
            tokens + self.tokenizer.encode(text) + ([self.tokenizer.get_eos_token_id()] if stop else [])
            for text, stop in self.candidates[:num_samples]
        ]
        return rows, None

    def generate(self, tokens, **kwargs):
        for token in [*self.tokenizer.encode("ordinary"), self.tokenizer.get_eos_token_id()]:
            yield [token], [1]


def test_turn_uses_one_prompt_and_commits_only_the_first_winning_reply(tokenizer):
    winner = "<think>different steps</think><answer>180</answer>"
    engine = ScriptedEngine(tokenizer, [("170", True), (winner, True), ("Answer: 180", True)])
    session = ChatSession(engine, tokenizer)
    session.generate_reply("prior user")
    history = list(session.conversation_messages)
    reply = session.generate_self_consistent_reply("new user", num_samples=3, max_tokens=64)
    prompt, count, kwargs = engine.calls[0]
    assert len(engine.calls) == 1 and count == 3 and kwargs["seed"] == 42
    messages = [*history, {"role": "user", "content": "new user"}]
    assert prompt == session.render_messages_for_completion(messages)
    assert session.conversation_messages == [*messages, {"role": "assistant", "content": winner}]
    assert session.conversation_tokens == prompt + reply.token_ids
    assert reply.text == winner and reply.self_consistency.answer == "180"
    assert reply.completion_tokens == sum(len(tokenizer.encode(text)) + 1 for text, _ in engine.candidates)


def test_truncation_no_winner_and_engine_failure_are_transactional(tokenizer, monkeypatch):
    engine = ScriptedEngine(tokenizer, [("<answer>9</answer>", False), ("", True)])
    session = ChatSession(engine, tokenizer)
    session.generate_reply("first")
    state = dict(vars(session))
    result = session.generate_self_consistent_reply("second", num_samples=2, max_tokens=32)
    assert result.self_consistency.selected_index is None
    assert result.self_consistency.valid_sample_count == 0
    assert result.token_ids == [] and result.completion_tokens > 1
    assert vars(session) == state

    def oom(*args, **kwargs):
        raise torch.OutOfMemoryError("test allocation failure")

    monkeypatch.setattr(engine, "generate_batch", oom)
    with pytest.raises(torch.OutOfMemoryError, match="2 samples"):
        session.generate_self_consistent_reply("second", num_samples=2)
    assert vars(session) == state


def test_budgeted_summary_is_committed_with_the_selected_answer(tokenizer, monkeypatch):
    engine = ScriptedEngine(tokenizer, [("9", True), ("9", True)])
    session = ChatSession(engine, tokenizer)
    session.generate_reply("old " * 200)
    monkeypatch.setattr(session, "_generate_summary_chunk", lambda *args, **kwargs: "Short summary")
    response = session.generate_self_consistent_reply(
        "new", num_samples=2, max_tokens=8, max_context_tokens=400, summary_compression_tokens=32,
    )
    assert response.compressed_tokens > 0 and response.summary_tokens > 0
    assert "Short summary" in session.conversation_messages[0]["content"]
    assert session.conversation_messages[-1]["content"] == "9"


@pytest.mark.parametrize("sample_count", [2, 5, 8])
@pytest.mark.parametrize("continuous", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_real_batch_sampling_kv_cache_and_seed(tokenizer, sample_count, continuous, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = GPT(GPTConfig(
            sequence_len=64, vocab_size=tokenizer.get_vocab_size(), n_layer=1,
            n_head=2, n_kv_head=1, n_embd=16,
        )).eval()
        model.init_weights()
    model.to(device=device)
    engine_context = (
        ContinuousBatchingEngine(model, tokenizer, max_batch_size=8, page_size=8, num_pages=64)
        if continuous else nullcontext(Engine(model, tokenizer))
    )
    with engine_context as engine:
        prompt = [tokenizer.get_bos_token_id(), 80, 81]
        settings = dict(num_samples=sample_count, max_tokens=6, temperature=0.7, top_k=50)
        first, _ = engine.generate_batch(prompt, seed=42, **settings)
        repeated, _ = engine.generate_batch(prompt, seed=42, **settings)
        changed, _ = engine.generate_batch(prompt, seed=77, **settings)
        assert len(first) == sample_count
        assert all(row[:len(prompt)] == prompt for row in first)
        assert first == repeated and first != changed
        assert len({tuple(row) for row in first}) > 1

        session = ChatSession(engine, tokenizer)
        messages = [{"role": "user", "content": "2+3?"}]
        prompt_fit = session.render_messages_for_completion_with_budget(messages, max_new_tokens=6)
        rows, _ = engine.generate_batch(prompt_fit.tokens, seed=42, include_terminal_tokens=True, **settings)
        reply = session.generate_messages_self_consistent_reply(messages, prompt_fit=prompt_fit, **settings)
        assert reply.self_consistency.sample_count == sample_count
        assert reply.completion_tokens == sum(len(row) - len(prompt_fit.tokens) for row in rows)


def test_cli_enables_voting_and_preserves_default_streaming(tokenizer):
    session = ChatSession(ScriptedEngine(tokenizer, [("Answer: 180", True)] * 2), tokenizer)
    _, args = parse_args(["--self-consistency", "--self-consistency-samples", "2"])
    assert args.temperature == 0.7
    output = []
    run_chat_turn("problem", args=args, session=session, emit=lambda text="", **_: output.append(text))
    assert "Answer: 180" in output and "Consensus: true" in "\n".join(output)
    _, ordinary = parse_args([])
    assert ordinary.temperature == 0.6 and not ordinary.self_consistency
    assert session.generate_reply("follow-up").text == "ordinary"


@pytest.mark.parametrize("extra", [["--tools"], ["--temperature", "0"], ["--self-consistency-samples", "9"]])
def test_cli_rejects_incompatible_options(extra):
    with pytest.raises(SystemExit, match="2"):
        parse_args(["--self-consistency", *extra])
