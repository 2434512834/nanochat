"""Dedicated BASE MTP attention, document boundaries and training-only settings."""

import pytest
import torch

from nanochat import flash_attention
from nanochat.gpt import GPT, GPTConfig
from nanochat.training_routes.mtp import auxiliary_loss, future_labels


def _model():
    cfg = GPTConfig(n_layer=1, n_head=2, n_kv_head=2, n_embd=32, sequence_len=32,
                    vocab_size=64, compute_dtype="float32", mtp_attention=True, window_pattern="L")
    net = GPT(cfg)
    net.init_weights()
    net.configure_attention_backend("cpu", "sdpa")
    net.loss_chunk_size = 5
    return net


@pytest.mark.parametrize("use_documents", [False, True])
def test_mtp_block_replays_masks_and_matches_dense_gradients(monkeypatch, use_documents):
    torch.manual_seed(31)
    dense, blocked = _model(), _model()
    blocked.load_state_dict(dense.state_dict())
    blocked.mtp_block_attention = True
    labels = torch.tensor([[2, 3, 4, 5, 0, 7, 8, 9, 10, 1, 2],
                           [5, 6, 7, -1, 1, 2, 3, 4, 5, 6, 7]])
    docs = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
                         [1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3]]) if use_documents else None
    x = torch.randn(2, 11, 32, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    expected = auxiliary_loss(dense, x, labels, 3, 0, docs)
    expected.backward()

    # Uneven tails exercise all three horizons, without a large CPU model.
    monkeypatch.setattr(flash_attention, "DOCUMENT_QUERY_BLOCK", 3)
    calls = []
    original = flash_attention._document_block

    def record(q, k, v, positions, segments, start, end, left, *rest):
        assert positions.shape == (q.size(2),) and segments.shape == (2, q.size(2))
        assert left == -1 and 0 < end - start <= 3
        calls.append((q.size(2), start))
        return original(q, k, v, positions, segments, start, end, left, *rest)

    monkeypatch.setattr(flash_attention, "_document_block", record)
    actual = auxiliary_loss(blocked, y, labels, 3, 0, docs)
    forward = [(n, start) for n in (10, 9, 8) for start in range(0, n, 3)]
    assert calls == forward
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    actual.backward()
    assert sorted(calls) == sorted(forward * 2)
    torch.testing.assert_close(y.grad, x.grad, atol=1e-5, rtol=1e-5)
    for a, b in zip(blocked.parameters(), dense.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=1e-5)
    for net in (dense, blocked):
        assert net.mtp_layer.output.weight.grad.norm() > 0
        torch.optim.SGD(net.parameters(), lr=.01).step()
    torch.testing.assert_close(blocked.state_dict(), dense.state_dict(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("blocked", [False, True])
def test_repeated_document_id_cannot_reconnect_labels_or_attention(blocked):
    torch.manual_seed(135)
    net = _model()
    net.mtp_block_attention = blocked
    labels = torch.arange(1, 9).unsqueeze(0)
    repeated = torch.tensor([[3, 3, 4, 4, 3, 3, 3, 3]])
    unique = torch.tensor([[0, 0, 1, 1, 2, 2, 2, 2]])
    edges = repeated[:, 1:] != repeated[:, :-1]
    first, _, third, fourth = future_labels(labels, 4, 0, transitions=edges)
    assert first.tolist() == [[2, -1, 4, -1, 6, 7, 8]]
    assert third.tolist() == [[-1, -1, -1, -1, 8]]
    assert fourth.eq(-1).all()
    hidden = torch.randn(1, 8, 32, requires_grad=True)
    a = auxiliary_loss(net, hidden, labels, 4, 0, repeated)
    b = auxiliary_loss(net, hidden, labels, 4, 0, unique)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(a, hidden), torch.autograd.grad(b, hidden), rtol=0, atol=0)


def test_block_mtp_ignored_windows_keep_connected_gradients():
    net = _model()
    net.mtp_block_attention = True
    hidden = torch.randn(1, 6, 32, requires_grad=True)
    labels = torch.full((1, 6), -1)
    loss = auxiliary_loss(net, hidden, labels, 3, 0)
    loss.backward()
    assert loss.item() == 0
    for grad in (hidden.grad, net.mtp_layer.input.weight.grad, net.lm_head.weight.grad):
        assert grad is not None and grad.eq(0).all()


@pytest.mark.parametrize("blocked", [False, True])
def test_base_mtp_block_policy_bound_to_resume(tmp_path, blocked):
    from nanochat.checkpoint_manager import build_model
    from test_base_signal_resume import _make_tokenizer, _periodic_args, _run_training

    base = tmp_path / "base"
    _make_tokenizer(base / "tokenizer")
    args = _periodic_args(tmp_path / "data", validate=False, steps=2, save_every=1)
    opts = ["--mtp-attention", "--mtp-depth=2", "--independent-documents", "--loss-chunk-size=3"]
    if blocked:
        opts.append("--mtp-block-attention")
    first = _run_training(args + opts, base_dir=base, send_signal=True)
    assert first.returncode == 0, first.stdout + first.stderr
    resume = args + ["--resume-from-step=1"]
    if not blocked:
        conflict = _run_training(resume + ["--mtp-block-attention"], base_dir=base, send_signal=False)
        assert conflict.returncode != 0 and "mtp_block_attention" in conflict.stderr
    last = _run_training(resume, base_dir=base, send_signal=False)
    assert last.returncode == 0, last.stdout + last.stderr
    model, _, meta = build_model(base / "base_checkpoints" / "periodic", 2, torch.device("cpu"), "eval")
    assert model.mtp_layer is not None
    assert meta["user_config"].get("mtp_block_attention", False) is blocked
    assert not getattr(model, "mtp_block_attention", False)
