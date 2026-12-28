import json
from pathlib import Path

import pytest

from eval.fixed_scoring import sha256_file
from nanochat.training_routes.mtp import resolve_depth
from scripts.stage_pipeline import run_pipeline
from scripts.training_cycle import assess


def test_mtp_switch():
    from scripts.training_cli import base_parser

    with pytest.raises(SystemExit):
        base_parser().parse_args(["--mtp-attention"])
    assert resolve_depth(None, 0) == 0
    assert resolve_depth(True, 0) == 1
    assert resolve_depth(True, 3, explicit=True) == 3
    assert resolve_depth(None, 2, resume=True) == 2
    with pytest.raises(ValueError):
        resolve_depth(False, 2, resume=True)
    with pytest.raises(ValueError):
        resolve_depth(True, 0, explicit=True)


def test_regression():
    gate = [{"max_drop": .05, "min_accuracy": .4}]
    assert not assess(gate, [.7], {"scores": [.8]})
    assert not assess(gate, [.3], None)
    assert assess(gate, [.8], {"scores": [.8]})


@pytest.mark.parametrize("indexer,stage_metrics", [(False, False), (True, False), (True, True)])
def test_cycle_cpu(tmp_path, monkeypatch, indexer, stage_metrics):
    from test_base_signal_resume import _write_shard
    monkeypatch.setenv("NANOCHAT_DTYPE", "float32")
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    data = tmp_path / "data"
    _write_shard(data / "train/tiny.parquet", offset=0)
    _write_shard(data / "val/tiny.parquet", offset=100)
    suite = tmp_path / "dev.jsonl"
    suite.write_text(json.dumps(dict(id="one", domain="copy", slice="fixed", metric="exact",
        scoring_rule="literal_v2", family_id="one", origin="authored-dev", messages=[
            dict(role="user", content="X")], answer="Y")) + "\n")
    root = tmp_path / "cycle"
    spec = dict(version=2, run_dir=str(root), evaluations=[
        dict(suite=str(suite), sha256=sha256_file(suite), max_new_tokens=2, min_accuracy=0, max_drop=0)],
        stages=[dict(mode="tokenizer", args=[f"--dataset-path={data}", "--vocab-size=280", "--max-chars=100"]),
                dict(mode="base", steps=1, args=[f"--dataset-path={data}", "--device-type=cpu",
                    "--attention-backend=sdpa", "--depth=1", "--aspect-ratio=64", "--head-dim=64",
                    "--attention=mha", "--window-pattern=L", "--max-seq-len=64", "--ffn-align=64",
                    "--embedding-precision=C", "--device-batch-size=1",
                    "--total-batch-size=64", "--packing-buffer-size=4", "--eval-every=-1", "--fim-rate=1",
                    "--eval-tokens=0", "--core-metric-every=-1", "--sample-every=-1", "--mtp"])])
    if indexer:
        base = spec["stages"][1]["args"]
        base.remove("--attention=mha")
        base.extend(["--attention=dsa", "--dsa-top-k=2", "--ngram-buckets=64"])
        train, valid = tmp_path/"index.jsonl", tmp_path/"held.jsonl"
        train.write_text('{"text":"abcdefghij"}')
        valid.write_text('{"text":"qrstuvwxyz"}')
        spec["stages"].append(dict(mode="indexer", steps=1, train=str(train),
                                   validation=str(valid), min_mass=.01, initial_k=4))
    if stage_metrics:
        spec["evaluations"][0]["min_accuracy"] = 1.
        spec["stage_promotion"] = dict(base=dict(metric="val_bpb", op="max", value=100.),
                                       indexer=dict(metric="attention_mass", op="min", value=.01))
        base[base.index("--eval-every=-1")] = "--eval-every=1"
        base[base.index("--eval-tokens=0")] = "--eval-tokens=64"
    path = tmp_path / "cycle.json"
    path.write_text(json.dumps(spec))
    best = run_pipeline(path)
    from nanochat.checkpoint_manager import _verify_candidate_checkpoint
    saved = _verify_candidate_checkpoint(root / "base_checkpoints" / "stage1", 1, purpose="model")
    assert saved["user_config"]["mtp_depth"] == 1 and saved["user_config"]["mtp"] is True
    assert saved["model_config"]["mtp_attention"] is True
    promoted = json.loads((root / "promoted.json").read_bytes())
    if indexer:
        assert promoted["mode"] == "indexer"
        trained = _verify_candidate_checkpoint(Path(promoted["dir"]), promoted["step"], purpose="model")
        assert trained["indexer_quality"]["attention_mass"] >= .01
        assert trained["model_config"]["ngram_buckets"] == 64
        if stage_metrics:
            parent = json.loads((root / "decision-1.json").read_bytes())["candidate"]
            assert parent["stage_promotion"]["observed"] == saved["val_bpb"]
            assert best == promoted
            assert best["stage_promotion"]["observed"] == trained["indexer_quality"]["attention_mass"]
            assert "best_scores" not in best
    else:
        assert best == promoted
        assert run_pipeline(path) == best
        shard = data / "train" / "tiny.parquet"
        original = shard.read_bytes()
        shard.write_bytes(original + b"corrupt")
        with pytest.raises(ValueError, match="Committed BASE dataset input changed"):
            run_pipeline(path)
        shard.write_bytes(original)
        optimizer_file = root / "base_checkpoints" / "stage1" / "optim_000001_rank0.pt"
        with optimizer_file.open("ab") as stream:
            stream.write(b"corrupt")
        with pytest.raises(ValueError, match="optimizer shard.*manifest"):
            run_pipeline(path)
    assert best == json.loads((root / "best.json").read_bytes())


def test_agent_sampling():
    from random import Random
    from types import SimpleNamespace
    from test_checkpoint_manager import make_tokenizer
    from nanochat.training_routes.encoding import encode_row
    from nanochat.rollout import prompt, sample_group, specification, verify
    tok = make_tokenizer()
    row = dict(prompt="find", answer="2", verifier="numeric_last",
               agent_steps=[dict(action="look", observation="two")])
    example = next(encode_row(row, "rlvr", tok, 128))
    key = prompt(example)
    tasks = {key: specification(row, "mixed", "2")}
    stop = tok.encode_special("<|assistant_end|>")

    class Policy:
        def generate(self, prefix, *args, **kwargs):
            return iter(tok.encode("look" if len(prefix) == len(key) else "result 2") + [stop])

    args = SimpleNamespace(reply_budget=16, group_size=5, rollout_workers=3)
    def collect():
        return sample_group(Policy(), tok, example, Random(1), 128, args, None, False, tasks)
    samples = collect()
    args.rollout_workers = 1
    assert samples == collect()
    for (ids, labels), score in samples:
        assert score == 1 and len(labels) == len(ids)
        assert [i for i in labels if i != -100] == tok.encode("look") + [stop] + tok.encode("result 2") + [stop]
    assert verify("json", '{"a":1,"b":2}', '{"b":2,"a":1}')
    assert not verify("json", '{"a":1}', '{"a":0,"a":1}')


def test_fim_replay(tmp_path):
    from test_base_signal_resume import _write_shard
    from test_checkpoint_manager import make_tokenizer
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit as loader
    from nanochat.training_routes.fim import MARKERS
    _write_shard(tmp_path / "train/tiny.parquet", offset=100)
    tok = make_tokenizer()
    def batches(state=None):
        return loader(tok, 1, 64, "train", device="cpu", data_dir=[str(tmp_path)], fim_rate=1.,
                      buffer_size=4, resume_state_dict=state)
    source = batches()
    next(source)
    x, y, state = next(source)
    assert MARKERS[0] in tok.decode(x[0].tolist())
    rx, ry, _ = next(batches(state))
    assert x.equal(rx) and y.equal(ry)
