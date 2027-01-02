"""Exercise actual offline training entry, process-level checkpoint boundary and replay identity."""

from dataclasses import replace
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from advanced_llm.checkpoint import read
from advanced_llm.config import Data, Evaluation, Model, Recipe, Training, load, validate
from advanced_llm.data import prepare, supervised, supervised_dev
from advanced_llm.evaluation import needles
from advanced_llm.experiment import make_optimizer, run, step
from advanced_llm.model import build
from nanochat.continuous_batch import _gather_cache
from nanochat.engine import KVCache

CONFIGS = Path(__file__).resolve().parents[1] / "configs/experiments/advanced_llm"


def inputs(root):
    for d, count in (("train", 1600), ("val", 300)):
        (root / d).mkdir()
        texts = [
            f"这是一部来自{d}的{chr(19968 + i)}作品，第{i}章里的朋友们来到了第{i * 37}站。"
            for i in range(count)
        ]
        pq.write_table(pa.table({"text": texts}), root / d / "part-00000.parquet")
    return validate(
        Recipe(
            Model(
                width=32, heads=4, layers=("gdn", "dense"), gdn_chunk=32, context=192, vocab=512, hidden=64
            ),
            Training(precision="float32", steps=4, warmup=1, save_every=2),
            Data(train_rows=1600, val_rows=300, val_batches=1),
            Evaluation(chunk=31, max_new_tokens=3),
        )
    )


def test_split_resume_matches_contiguous_and_rejects_drift(tmp_path, monkeypatch):
    recipe = inputs(tmp_path)
    device = torch.device("cpu")
    full = run(recipe, tmp_path, tmp_path / "full", device)
    assert full["completed"] and full["scores"]["zh"]["total"] == 15
    mid = run(recipe, tmp_path, tmp_path / "half", device, stop_after=2)
    assert not mid["completed"] and not (tmp_path / "half/predictions.json").exists()
    resume = tmp_path / "half/step-000002.json"
    continued = run(recipe, tmp_path, tmp_path / "rest", device, resume=resume)
    assert continued["cursor_start"] == 2
    assert continued["validation"][-1] == full["validation"][-1]
    assert (tmp_path / "rest/predictions.json").read_bytes() == (
        tmp_path / "full/predictions.json"
    ).read_bytes()
    failed = replace(recipe, training=replace(recipe.training, lr=0.0001))
    with pytest.raises(ValueError, match="Resume"):
        run(failed, tmp_path, tmp_path / "mismatch", device, resume=resume)
    with pytest.raises(FileExistsError):
        run(recipe, tmp_path, tmp_path / "full", device)
    left, right = [read(tmp_path / name / "step-000004.json")[0] for name in ("full", "rest")]
    assert torch.equal(left["cpu_rng"], right["cpu_rng"])
    for key, v in left["model"].items():
        assert torch.equal(v, right["model"][key])
    for i, m in left["optimizer"]["state"].items():
        for k, v in m.items():
            restored = right["optimizer"]["state"][i][k]
            if isinstance(v, torch.Tensor):
                assert torch.equal(v, restored)
            else:
                assert type(v) is type(restored) and v == restored
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="rank"):
        run(recipe, tmp_path, tmp_path / "ranks", device)


def test_evaluation_and_supervision_boundaries(tmp_path):
    r = inputs(tmp_path)
    tok, _, _, _ = prepare(tmp_path, r)
    sft = replace(load(CONFIGS / "A9.json"), model=replace(r.model, context=4096))
    sft = replace(sft, training=replace(sft.training, steps=10))
    (x, y), info = supervised(tok, sft)
    dx, dy = supervised_dev(tok, sft)
    assert info["available"] == 474 and info["targets"] == y.ne(-1).sum()
    for features, targets in ((x, y), (dx, dy)):
        assert (targets[:, :, 0] == -1).all()
        assert (targets.ne(-1).sum(-1) > 1).all()
        assert (features[:, :, 0] == tok.get_bos_token_id()).all()
        assert (targets.eq(tok.encode_special("<|assistant_end|>")).sum(-1) == 1).all()
    probes = list(needles(tok, 2048, 51))
    assert len(probes) == 10 and all(len(ids) == 2048 for _, ids, _, _ in probes)
    for left, right in zip(probes[::2], probes[1::2]):
        assert left[2] != right[2] and left[1] != right[1] and left[3] == right[3]


def test_cache_owner_survives_real_copy_and_invalidates_on_load(tmp_path):
    r = inputs(tmp_path)
    net, other = [build(r, "cpu").eval() for _ in range(2)]

    def new():
        return KVCache(1, 2, 32, 8, 2, "cpu", torch.float32, kv_layers=(1,))

    x = torch.tensor([[1, 2, 3]])
    c, d = new(), new()
    with torch.no_grad():
        net(x, kv_cache=c)
        other(x, kv_cache=d)
        with pytest.raises(ValueError, match="different models"):
            _gather_cache(new(), [c, d], 3)
        clone = new()
        clone.prefill(c)
        with pytest.raises(ValueError, match="another model"):
            other(x, kv_cache=clone)
        net.load_state_dict(net.state_dict())
        with pytest.raises(ValueError, match="another model"):
            net(x, kv_cache=clone)
        clone.reset()
        assert clone.state_owner is None
        other(x, kv_cache=clone)


@pytest.mark.parametrize("value, reason", [(torch.nan, "Nonfinite objective"), (torch.inf, "non-finite")])
def test_nonfinite_training_fails_before_update(tmp_path, value, reason):
    torch.manual_seed(2)
    r = inputs(tmp_path)
    net = build(r, "cpu")
    opt = make_optimizer(net)
    x = torch.ones(4, 2, 8, dtype=torch.long)
    with torch.no_grad():
        net.lm_head.weight[0, 0] = value
    with pytest.raises(RuntimeError, match=reason):
        step(net, opt, (x, x), 0)
    assert not opt.state


def test_recipes_are_self_contained():
    for p in CONFIGS.glob("A*.json"):
        obj = json.loads(p.read_text())
        recipe = load(p)
        assert recipe.training.stage == obj["training"]["stage"]
        assert recipe.base().sequence_len == obj["model"]["context"]


def test_explicit_inference_policy_and_identity(tmp_path):
    from advanced_llm.evaluation import generate
    from advanced_llm.infer import policy, restore

    r = inputs(tmp_path)
    device = torch.device("cpu")
    out = tmp_path / "finished"
    result = run(r, tmp_path, out, device)
    model, tok, stamp = restore(out, device)
    assert stamp == result["checkpoint"] and not model.training
    with policy("math", r.model.context):
        row = generate(model, tok, tok.render_next_turn("测试"))
    assert "error" not in row and 0 <= row["output_tokens"] <= 3
    with policy("auto", 12288):
        assert not model.training
    for name, length in (("fast", 192), ("math", 4097)):
        with pytest.raises(ValueError, match="math reference"):
            policy(name, length)
    (out / "tokenizer.json").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Tokenizer"):
        restore(out, device)
    partial = tmp_path / "partial"
    run(r, tmp_path, partial, device, stop_after=2)
    with pytest.raises(ValueError, match="completed"):
        restore(partial, device)
