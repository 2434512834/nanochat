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
    return net


@pytest.mark.parametrize("use_documents", [False, True])
def test_mtp_whole_sequence_matches_independent_document_attention(use_documents, monkeypatch):
    torch.manual_seed(31)
    model, reference = _model(), _model()
    reference.load_state_dict(model.state_dict())
    labels = torch.tensor([[2, 3, 4, 5, 0, 7, 8, 9, 10, 1, 2],
                           [5, 6, 7, -1, 1, 2, 3, 4, 5, 6, 7]])
    docs = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
                         [1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3]]) if use_documents else None
    x = torch.randn(2, 11, 32, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def separate(states, teacher, segments, cos, sin):
        layer = reference.mtp_layer
        projected, q, k, v = layer.project(states, teacher, cos, sin)
        outputs = []
        for row in range(segments.size(0)):
            lengths = segments[row].unique_consecutive(return_counts=True)[1].tolist()
            q_parts, k_parts, v_parts = (t[row:row + 1].split(lengths, dim=2) for t in (q, k, v))
            outputs.append(torch.cat([
                sdpa(q_part, k_part, v_part, is_causal=True)
                for q_part, k_part, v_part in zip(q_parts, k_parts, v_parts, strict=True)
            ], dim=2))
        return layer.finish(projected, torch.cat(outputs))

    monkeypatch.setattr(reference.mtp_layer, "forward", separate)
    expected = auxiliary_loss(reference, x, labels, 3, 0, docs)
    expected.backward()

    monkeypatch.setenv(flash_attention.BACKEND_ENV, "fa2")
    shapes = []

    def record(query, key, value, **kwargs):
        shapes.append(kwargs["attn_mask"].shape[-2:])
        return sdpa(query, key, value, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record)
    actual = auxiliary_loss(model, y, labels, 3, 0, docs)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    actual.backward()
    assert shapes == [(10, 10), (9, 9), (8, 8)]
    torch.testing.assert_close(y.grad, x.grad, atol=1e-5, rtol=1e-5)
    for a, b in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=1e-5)
    for net in (model, reference):
        assert net.mtp_layer.output.weight.grad.norm() > 0
        torch.optim.SGD(net.parameters(), lr=.01).step()
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), atol=1e-5, rtol=1e-5)


def test_repeated_document_id_cannot_reconnect_labels_or_attention():
    torch.manual_seed(135)
    net = _model()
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


def test_mtp_ignored_windows_keep_connected_gradients():
    net = _model()
    hidden = torch.randn(1, 6, 32, requires_grad=True)
    labels = torch.full((1, 6), -1)
    loss = auxiliary_loss(net, hidden, labels, 3, 0)
    loss.backward()
    assert loss.item() == 0
    for grad in (hidden.grad, net.mtp_layer.input.weight.grad, net.lm_head.weight.grad):
        assert grad is not None and grad.eq(0).all()


def test_bos_label_boundary_matches_input_document_ids():
    net = _model()
    # Input tokens are [BOS, 2, 3, BOS, 4, 5, 6, 7].
    labels = torch.tensor([[2, 3, 0, 4, 5, 6, 7, 8]])
    documents = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]])
    hidden = torch.randn(1, labels.size(1), 32)
    implicit = auxiliary_loss(net, hidden, labels, 3, 0, count_targets=True)
    explicit = auxiliary_loss(net, hidden, labels, 3, 0, documents, count_targets=True)
    torch.testing.assert_close(implicit, explicit, rtol=0, atol=0)


def test_masked_overlap_keeps_real_teacher_context(monkeypatch):
    net = _model()
    inputs = torch.tensor([[0, 9, 10, 11, 12, 13, 14, 15]])
    targets = torch.tensor([[-1, -1, 11, 12, 13, 14, 15, 16]])
    recorded = []
    actual_loss = net._training_loss

    def record_loss(states, labels, reduction):
        recorded.append((states.detach(), labels))
        return actual_loss(states, labels, reduction)

    monkeypatch.setattr(net, "_training_loss", record_loss)
    with torch.no_grad():
        net(inputs, targets, loss_reduction="sum", mtp_depth=3, mtp_bos=0)
        hidden = net(inputs, logits_mode="hidden")
        expected = hidden
        assert len(recorded) == 4
        for horizon, (actual, labels) in enumerate(recorded[1:], 1):
            teachers = inputs[:, horizon:]
            assert labels[:, :2].eq(-1).all()
            expected = net.mtp_layer(expected[:, :-1], net.transformer.wte(teachers),
                                     torch.zeros_like(teachers), net.cos[:, :teachers.size(1)],
                                     net.sin[:, :teachers.size(1)])
            torch.testing.assert_close(actual, expected)


def test_base_mtp_remains_enabled_on_resume(tmp_path):
    from nanochat.checkpoint_manager import build_model
    from test_base_signal_resume import _make_tokenizer, _periodic_args, _run_training

    base = tmp_path / "base"
    _make_tokenizer(base / "tokenizer")
    args = _periodic_args(tmp_path / "data", validate=False, steps=2, save_every=1)
    first = _run_training(args + ["--mtp-depth=2"], base_dir=base, send_signal=True)
    assert first.returncode == 0, first.stdout + first.stderr
    resume = args + ["--resume-from-step=1"]
    last = _run_training(resume, base_dir=base, send_signal=False)
    assert last.returncode == 0, last.stdout + last.stderr
    model, _, meta = build_model(base / "base_checkpoints" / "periodic", 2, torch.device("cpu"), "eval")
    assert model.mtp_layer is not None
    assert meta["user_config"]["mtp_depth"] == 2
