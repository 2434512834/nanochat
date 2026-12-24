"""Nucleus boundaries in the native engine, including training-policy isolation."""
import pytest
import torch

from nanochat.engine import Engine, sample_next_token
from scripts import chat_cli
from test_engine import ByteTokenizer, CountingModel


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_nucleus_prefix_and_seed(device, monkeypatch):
    logits = torch.tensor([[0., 0., 0., 0.], [0., -torch.inf, 0., -torch.inf]], device=device)
    original = torch.multinomial
    captured = []
    def draw(p, *args, **kwargs):
        captured.append(p.cpu())
        return original(p, *args, **kwargs)
    monkeypatch.setattr(torch, "multinomial", draw)
    a = torch.Generator(device=device).manual_seed(1)
    b = torch.Generator(device=device).manual_seed(1)
    assert torch.equal(sample_next_token(logits, a), sample_next_token(logits, b, top_p=1))
    assert torch.equal(a.get_state(), b.get_state())
    sample_next_token(logits, a, top_p=.5)
    torch.testing.assert_close(captured[-1], torch.tensor([[.5, .5, 0., 0.], [1., 0., 0., 0.]]))
    sample_next_token(logits, a, top_p=.50001)
    torch.testing.assert_close(captured[-1], torch.tensor([[1/3, 1/3, 1/3, 0.], [.5, 0., .5, 0.]]))
    sample_next_token(logits[:, :1], a, top_p=1e-300)
    assert torch.equal(captured[-1], torch.ones(2, 1))
    x = torch.tensor([[1., 4., 3., 2.]], device=device)
    sample_next_token(x, a, top_k=2, top_p=.75)
    torch.testing.assert_close(captured[-1], torch.tensor([[0., .7310586, .26894143, 0.]]))
    before = a.get_state()
    assert sample_next_token(x, a, temperature=0, top_p=.1).item() == 1
    assert torch.equal(a.get_state(), before)


@pytest.mark.parametrize("p", [True, None, -1, 0, 1.1, float("inf"), float("nan")])
def test_invalid_before_forward(p):
    model = CountingModel()
    with pytest.raises(ValueError, match="top_p"):
        list(Engine(model, ByteTokenizer()).generate_steps([261, 72], top_p=p, max_tokens=1))
    assert model.forward_lengths == []


def test_unmodified_policy_required():
    model = CountingModel()
    engine = Engine(model, ByteTokenizer())
    with pytest.raises(ValueError, match="full-policy"):
        list(engine.generate_steps([261, 72], max_tokens=1, top_p=.9, action_logp_observer=lambda *_: None))
    assert model.forward_lengths == []
    assert len(list(engine.generate_steps([261, 72], max_tokens=1, top_p=.9))) == 1


def test_chat_cli_nucleus(monkeypatch):
    with pytest.raises(SystemExit):
        chat_cli.main(["--top-p=nan"])
    tok = ByteTokenizer()
    monkeypatch.setattr(tok, "render_next_turn", lambda *a, **kw: [261, 72], raising=False)
    monkeypatch.setattr(tok, "decode_single_token_bytes", lambda i: bytes([i]), raising=False)
    monkeypatch.setattr(chat_cli, "compute_init", lambda _: (False, 0, 0, 1, "cpu"))
    monkeypatch.setattr(chat_cli, "load_model", lambda *a, **kw: (CountingModel(), tok, {}))
    observed = []
    step = Engine.generate_steps
    def capture(self, *args, **kwargs):
        observed.append(kwargs["top_p"])
        return step(self, *args, **kwargs)
    monkeypatch.setattr(Engine, "generate_steps", capture)
    assert chat_cli.main(["--device-type=cpu", "--top-p=.85", "--prompt=hi", "-m", "1"]) == 0
    assert observed == [.85]
