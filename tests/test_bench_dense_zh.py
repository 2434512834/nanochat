"""Offline regression tests for the Chinese Dense optimizer/backend benchmark."""
from types import SimpleNamespace

import pytest
import torch

from scripts.bench_dense_zh import (
    build, difference, multiplier, pack, summarize, tree_equal, update, validate, write_json,
)


class ToyTokenizer:
    def get_bos_token_id(self):
        return 0

    def encode(self, texts, prepend, num_threads):
        return [[prepend] + [int(i) for i in text] for text in texts]


def test_pack_is_ordered_and_does_not_supervise_bos():
    x, y = pack(ToyTokenizer(), ["12", "34", "56"], 1, 2, 3)
    assert x.tolist() == [[[0, 1, 2], [3, 4, 0]]]
    assert y.tolist() == [[[1, 2, -1], [4, -1, 5]]]
    with pytest.raises(ValueError, match="Not enough"):
        pack(ToyTokenizer(), ["1"], 1, 1, 3)
    with pytest.raises(ValueError, match="No supervised"):
        pack(ToyTokenizer(), ["", "", "", ""], 1, 1, 3)


def test_validation_uses_global_targets_and_bytes():
    class Fake(torch.nn.Module):
        def forward(self, inputs, targets, loss_reduction):
            assert not self.training and loss_reduction == "sum"
            return targets.ne(-1).sum() * 2.
    target = torch.tensor([[[1, 2, -1]], [[-1, 1, -1]]])
    model = Fake()
    metrics = validate(model, (target, target, torch.tensor([0, 1, 2])))
    assert metrics["ce"] == 2.
    assert metrics["bpb"] == pytest.approx(6 / (4 * 0.6931471805599453))
    assert model.training


def test_optimizer_arms_share_initial_weights_and_update():
    args = SimpleNamespace(seed=73, kv_heads=4, batch=2, seq=16, vocab=128, warmup=3, steps=5)
    model, mixed = build(args, "muon", "cpu")
    other, adam = build(args, "adamw", "cpu")
    assert tree_equal(model.state_dict(), other.state_dict())
    assert all(group["kind"] == "adamw" for group in adam.param_groups)
    assert any(group["kind"] == "muon" for group in mixed.param_groups)
    assert [group["lr"] for group in mixed.param_groups] == [g["lr"] for g in adam.param_groups]
    assert multiplier(args, 2) == 1.
    assert multiplier(args, 7) == pytest.approx(.1)
    ids = torch.arange(32).view(1, 2, 16)
    snapshots = []
    for net, opt in ((model, mixed), (other, adam)):
        sample = {}
        loss, norm = update(args, net, opt, (ids, ids + 1), 0, sample)
        assert torch.isfinite(loss) and norm > 0 and sample["delta"].norm() > 0
        snapshots.append(sample)
    assert torch.equal(snapshots[0]["gradient"], snapshots[1]["gradient"])
    assert not torch.equal(snapshots[0]["delta"], snapshots[1]["delta"])


def test_exact_resume_requires_equal_keys_and_dtypes():
    value = {"step": 1, "state": [torch.tensor([3.])]}
    assert tree_equal(value, {"state": [torch.tensor([3.])], "step": 1})
    assert not tree_equal(value, {"step": 1, "state": [torch.tensor([3])]})
    assert not tree_equal(value, {"step": 1})
    assert not tree_equal(value, {"step": 2, "state": [torch.tensor([3.])]})
    assert difference(torch.tensor([2.]), torch.tensor([1.])) == {"max_abs": 1., "relative_l2": 1.}


def test_summary_uses_sample_sd_and_preserves_missing_utilization():
    rows = [dict(case="math", metrics=dict(tokens_s=t, gpu_pct=None)) for t in (10., 20., 30.)]
    rows.append(dict(case="flash", metrics=dict(tokens_s=50., gpu_pct=0.)))
    result = summarize(rows)
    assert result["math"]["tokens_s"] == dict(n=3, mean=20., sample_sd=10., cv_pct=50.)
    assert "gpu_pct" not in result["math"]
    assert result["flash"]["tokens_s"]["sample_sd"] is None
    assert result["flash"]["gpu_pct"]["cv_pct"] is None


def test_output_is_append_only_and_does_not_publish_nonfinite(tmp_path):
    output = tmp_path / "results.json"
    write_json(output, {"a": 1})
    with pytest.raises(FileExistsError):
        write_json(output, {"a": 2})
    with pytest.raises(ValueError):
        write_json(tmp_path / "broken.json", {"a": float("nan")})
    assert output.read_text() == '{"a": 1}\n'
