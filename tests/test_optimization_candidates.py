"""Independent boundary oracles for the December candidate review."""
import json

import pytest
import torch
import torch.nn.functional as F

from nanochat.layer_monitor import loss_spike_context, observe
from nanochat.training_routes.chunked_loss import projected_loss
from test_gdn_qsa import make_model


def test_packing_preflight_accounts_for_padding_and_rejected_rows(monkeypatch):
    from types import SimpleNamespace
    from experiments import packing_preflight

    tok = SimpleNamespace(encode_special=lambda _: 2, get_bos_token_id=lambda: 1)

    def render(tokenizer, n, capacity, eos):
        if n > capacity:
            return None
        return [1] + [3] * (n - 2) + [eos], [0] + [1] * (n - 1), 0

    monkeypatch.setattr(packing_preflight, "render_complete_supervised_prefix", render)
    trials = packing_preflight.compare([3, 6, 5, 10, 4], tok, 8, 2, [1, 4])
    for row in trials:
        assert row["documents"] == 4 and row["retention"] == .8
        assert row["targets"] == 14 and row["rejected"] == {"no_complete_reply": 1}
        assert row["slots"] == 16 * row["batches"]
        assert row["padding_ratio"] == row["padding"] / row["slots"]
    assert trials[0]["coverage_sha256"] == trials[1]["coverage_sha256"]


def test_spike_baseline_excludes_outlier_and_bounds_reference_metadata():
    history = {}
    for value in (1., 2., 2., 2., 3.):
        observe(history, {"loss": value})
    recent = tuple(history["loss"]["recent"])
    assert "loss/spike" in observe(history, {"loss": 12.})
    refs = [[dict(file="private", source_id="books", ref=[0, 1, 2, i],
                  document_offset=3, text="sensitive") for i in range(6)] for _ in range(2)]
    detail = loss_spike_context(recent, 12., attention="dsa", gradient_norm=3.,
                                learning_rates=[.001], packed_refs=refs)
    assert detail["baseline_median"] == 2. and detail["ratio"] == 6.
    assert detail["packed_ref_count"] == 12 and len(detail["packed_refs"]) == 8
    assert detail["packed_refs"][7] == dict(microbatch=1, source="books", ref=[0, 1, 2, 1], document_offset=3)
    assert "sensitive" not in json.dumps(detail, allow_nan=False)
    detail = loss_spike_context([0.] * 5, 1., attention="mha", gradient_norm=0.,
                                learning_rates=[0.], packed_refs=[])
    assert detail["ratio"] is None and detail["packed_refs"] == []


def test_base_real_gap_event_has_current_window_refs(tmp_path, monkeypatch):
    from test_base_four_step_resume import _prepare, base

    # Seed only the monitor with a low history to exercise an alarm on a real update.
    hook = """
from nanochat.layer_monitor import LayerMonitor
original_init = LayerMonitor.__init__
def seed_history(self, model, history=None):
    original_init(self, model, {"loss": {"ema": .1, "recent": [.1] * 5}})
LayerMonitor.__init__ = seed_history
"""
    root, _, args = _prepare(tmp_path, monkeypatch, hook)
    result = base._run_training([*args, "--gap-every=1"], base_dir=root, send_signal=False)
    assert result.returncode == 0, result.stdout[-1000:] + result.stderr[-1800:]
    events = [json.loads(line) for path in root.rglob("events.jsonl") for line in path.read_text().splitlines()]
    event = next(e for e in events if e.get("loss_spike"))
    update = next(e for e in events if "loss_per_target" in e and e["step"] == event["step"])
    detail = event["loss_spike"]
    assert event["step"] == 1 and detail["attention"] == "mha"
    assert detail["loss"] == update["loss_per_target"]
    assert detail["ratio"] == detail["loss"] / .1
    assert detail["learning_rates"] == update["learning_rates"]
    assert detail["global_grad_norm"] > 0
    assert {ref["microbatch"] for ref in detail["packed_refs"]} == {0, 1}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("segments", [False, True])
@torch.no_grad()
def test_qsa_tied_underfilled_and_over_budget_rows_match_causal_oracle(device, segments):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = make_model().to(device)
    layer = model.transformer.h[3].attn
    layer.budget = 8
    # Different group alignment in each row. All completed blocks have equal score.
    docs = torch.tensor([[0] * 3 + [1] * 17 + [2] * 2, [0] * 13 + [1] * 9], device=device)
    n = docs.size(1)
    same_doc = docs[:, :, None].eq(docs[:, None, :])
    mask = (None, docs) if segments else same_doc[:, None].tril()
    args = (torch.zeros(2, n, 4, 8, device=device), torch.zeros(2, n, 8, device=device),
            model.cos[:, :n].expand(2, -1, -1, -1), model.sin[:, :n].expand(2, -1, -1, -1), mask)
    dense = layer._mask(*args)
    parts = layer._mask(*args, compact=True, chunk_size=5)
    ids, bias = [torch.cat(rows, 1) for rows in zip(*parts, strict=True)]
    for row, labels in enumerate(docs.tolist()):
        for pos, label in enumerate(labels):
            start = labels.index(label)
            complete = (pos + 1 - start) // 4 * 4
            expected = list(range(start, start + min(8, complete))) + list(range(start + complete, pos + 1))
            assert dense[row, pos].isfinite().nonzero().flatten().tolist() == expected
            picked = ids[row, pos][bias[row, pos].isfinite()].tolist()
            assert sorted(picked) == expected


@pytest.mark.parametrize("route", ["ordinary", "chunked", "softcap", "linear"])
@pytest.mark.parametrize("empty_first", [True, False])
def test_empty_microbatch_preserves_supervised_gradient_and_sgd_step(route, empty_first):
    device = "cuda" if route in ("softcap", "linear") else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    gen = torch.Generator(device=device).manual_seed(701)
    w = torch.randn(127, 32, device=device, generator=gen, dtype=dtype, requires_grad=True)
    x = torch.randn(1, 9, 32, device=device, generator=gen, dtype=dtype, requires_grad=True)
    y = torch.tensor([[-1, -1, -1, -1, 3, 5, 8, -1, 0]], device=device)
    empty = torch.full_like(y, -1)

    def project(states):
        return F.linear(states, w).float()

    def loss(labels):
        if route == "ordinary":
            return F.cross_entropy(project(x[0]), labels[0], ignore_index=-1, reduction="sum")
        if route == "linear":
            from experiments.projected_ce import linear_ce
            return linear_ce(x, w, labels, 4, "sum", None)
        fused = None
        if route == "softcap":
            from nanochat.training_routes.softcap_ce import softcap_ce
            def fused(states, targets, mode):
                return softcap_ce(F.linear(states, w), targets, mode)
        return projected_loss(project, x, labels, 4, "sum", loss_fn=fused)

    count = y.ne(-1).sum()
    expected = torch.autograd.grad(loss(y) / count, (x, w))
    assert expected[1].isfinite().all() and expected[1].abs().sum() > 0
    for labels in ([empty, y] if empty_first else [y, empty]):
        value = loss(labels) / count
        if labels is empty:
            assert value.item() == 0
        value.backward()
    for param, grad in zip((x, w), expected, strict=True):
        assert torch.equal(param.grad, grad)
    expected_weight = w.detach().clone().add_(expected[1], alpha=-.1)
    torch.optim.SGD([w], lr=.1).step()
    assert torch.equal(w, expected_weight)
