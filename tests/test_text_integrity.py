"""Exercise local admission, immutable selection and discrete scheduler guards."""
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from eval import strict
from scripts import training_cycle
from scripts.text_inventory import prepare_view, bind_view, fingerprints
from scripts.chat_sft_core import peak_learning_rates
from scripts.training_cli import validate_base_lr
from nanochat.training_routes.admission import prompt_key


def sample(root):
    for name, train, val in (
        ("base", ["Ａ  b", "train"], ["A b", "valid", "valid"]),
        ("dialogue", [["foo", "bar", "second", "answer", "loose"]],
         [["second", "other"], ["loose", "complete"], ["probe", "exclude"]]),
    ):
        for split, data in (("train", train), ("val", val)):
            location = root / name / split / "nested"
            location.mkdir(parents=True)
            pq.write_table(pa.table({"text" if name == "base" else "turns": data}), location / "file.parquet")
    return [dict(messages=[dict(role="user", content="probe")])]


def test_filtered_view_is_immutable(tmp_path):
    src, cache = tmp_path / "raw", tmp_path / "cache"
    cases = sample(src)
    raw = fingerprints(src)
    view, manifest = prepare_view(src, cache, cases)
    assert prepare_view(src, cache, cases) == (view, manifest)
    assert fingerprints(src) == raw
    assert manifest["stats"]["base/val"]["kept"] == manifest["stats"]["dialogue/val"]["kept"] == 1
    inventory = view / "training.sha256"
    assert set(inventory.read_text().splitlines()) == {
        prompt_key(k).hex() for k in ["A b", "train", "valid", "foo", "second", "loose"]}
    spec = dict(stages=[dict(mode=m, args=["--dataset-path=data/base"]) for m in ("tokenizer", "base")]
                + [dict(mode="sft", args=["--sft-dataset-path=data/dialogue"])])
    bind_view(spec, view, manifest)
    assert all(str(view) in s["args"][0] for s in spec["stages"])
    with pytest.raises(ValueError, match="overlap training"):
        strict.check_split(tmp_path, dict(manifest, training_probes=[]), inventory,
                           {prompt_key("second").hex()}, final=False)
    inventory.write_text("a" * 64 + "\n")
    with pytest.raises(ValueError, match="changed before selection"):
        strict.check_split(tmp_path, manifest, inventory, set(), final=False)
    with pytest.raises(ValueError, match="inventory changed"):
        prepare_view(src, cache, cases)


@pytest.mark.parametrize("excluded,match", [("foo", "Development prompt"), ("valid", "No independent")])
def test_view_fails_closed(tmp_path, excluded, match):
    src, cache = tmp_path / "raw", tmp_path / "cache"
    cases = sample(src)
    cases.append(dict(messages=[dict(role="user", content=excluded)]))
    with pytest.raises(ValueError, match=match):
        prepare_view(src, cache, cases)
    assert not list(cache.rglob("manifest.json"))


def test_strict_restart_rechecks_pool(tmp_path, monkeypatch):
    spec = strict.read(Path("runs/strict_cycle.json"))
    spec = dict(run_dir=str(tmp_path), stages=[dict(mode="tokenizer"), dict(mode="base", steps=1)],
                strict_policy=strict.read(Path(spec["strict_policy"])), evaluations=spec["evaluations"])
    best = dict(dir="d", step=1, checkpoint_id="bound", mean=.8)
    pool = dict(policy=spec["strict_policy"], candidates=[best], training_probes=[])
    for name, value in [("plan", spec), ("training_candidates", pool), ("best", best), ("promoted", best)]:
        strict.publish(tmp_path / f"{name}.json", value)
    monkeypatch.setattr(training_cycle, "_verify_candidate_checkpoint", lambda *a, **kw: best)
    # Before publication the pool itself must reject a substituted winner.
    strict.publish(tmp_path / "best.json", dict(best, mean=1.))
    with pytest.raises(ValueError, match="candidate list changed"):
        training_cycle.run_cycle(spec, None, None, ValueError)
    strict.publish(tmp_path / "best.json", best)
    assert training_cycle.run_cycle(spec, None, None, ValueError) == best
    monkeypatch.setattr(training_cycle, "_verify_candidate_checkpoint",
                        lambda *a, **kw: dict(checkpoint_id="changed"))
    with pytest.raises(ValueError, match="checkpoint changed"):
        training_cycle.run_cycle(spec, None, None, ValueError)
    strict.publish(tmp_path / "best.json", dict(best, mean=1.))
    with pytest.raises(ValueError, match=r"Committed cycle artifact changed: .*best\.json"):
        training_cycle.run_cycle(spec, None, None, ValueError)


def test_sampled_lr_grid():
    args = SimpleNamespace(lr_phases=[[0, 0], [.5, 1], [1, 0]], warmup_steps=2, warmdown_ratio=.65,
                           final_lr_frac=0., lr_decay="cosine")
    with pytest.raises(ValueError, match="actual update"):
        validate_base_lr(args, 2, [.1])
    validate_base_lr(args, 3, [.1, 0])
    args.lr_phases = None
    for rates, steps in [([.1], 1), ([0], 12), ([1e-80], 8)]:
        with pytest.raises(ValueError, match="actual update"):
            validate_base_lr(args, steps, rates)
    validate_base_lr(args, 2, [0., .1])
    validate_base_lr(args, 3, [.1])
    with pytest.raises(ValueError, match="positive"):
        peak_learning_rates([{"initial_lr": 0.}])


@pytest.mark.parametrize("weights", [(1., 1e-25), (1e308, 1e308), (0, 0), (10**400, 1), (1, -1)])
def test_task_resolution_before_draw(tmp_path, weights):
    from scripts.stage_train import sampling_schedule
    from nanochat.training_routes.fairness import FairSampler
    path = tmp_path / "s.json"
    strict.publish(path, [dict(start_step=1, weights=dict(train=weights[0], replay=weights[1]))])
    with pytest.raises(ValueError):
        sampling_schedule(path, {"train", "replay"}, 1)
    queue = FairSampler(5)
    snapshot = queue.snapshot()
    with pytest.raises(ValueError):
        queue.choose(["train", "replay"], weights)
    with pytest.raises(ValueError):
        queue.index("train", 1, rank=2, world_size=2)
    assert queue.snapshot() == snapshot


def test_indexer_and_cpt_keep_base_peaks_only():
    from nanochat.training_routes.decay import base_optimizer_lineage
    original = dict(checkpoint_id="base", optimizer_group_initial_lrs=[.1, .01],
                    base_lr_scale=.125, user_config=dict(matrix_lr=.08, dataset_path=["private"]))
    first = base_optimizer_lineage(original)
    assert first["base_optimizer"]["user_config"] == {"matrix_lr": .08}
    assert base_optimizer_lineage(dict(first, checkpoint_id="indexer")) == first
    assert base_optimizer_lineage({}) == {}
