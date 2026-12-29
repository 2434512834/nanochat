"""Input failures must stop stage training before the first update or publication."""
import hashlib
import json
import math
import sys
from random import Random
from types import SimpleNamespace

import pytest
import torch

from nanochat.checkpoint_manager import save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes.admission import parse_training_row
from nanochat.training_routes.continual import files
from scripts import post_train, reward_train, rlvr_train, stage_train
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x85"])
def test_jsonl_physical_lines_and_hash(tmp_path, separator):
    rows = [{"text": "x" + separator + "y"}, {"text": "ok"}]
    data = ("\r\n\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\r\n").encode()
    path = tmp_path / "train.jsonl"
    path.write_bytes(data)
    hashes = {}
    assert post_train.read_rows(path, hashes) == rows
    assert hashes[path] == hashlib.sha256(data).hexdigest()


def test_jsonl_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_bytes(b'{"text":"x"}\n{"text":"a","text":"b"}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        post_train.read_rows(path, {})


@pytest.mark.parametrize("raw", [
    '[{"start_step":1,"weights":{"train":99,"aux":1,"train":1}}]',
    '[{"start_step":2,"start_step":1,"weights":{"train":1}}]',
    '[{"start_step":1,"weights":{"train":1},"extra":NaN}]',
    '[{"start_step":1,"weights":{"train":1},"extra":1e500}]',
])
def test_ambiguous_sampling_plan(tmp_path, raw):
    path = tmp_path / "schedule"
    path.write_text(raw)
    with pytest.raises(ValueError, match="Duplicate JSON key|finite"):
        stage_train.sampling_schedule(path, {"train", "aux"}, 2)


def test_valid_schedule_preserves_order_and_byte_identity(tmp_path):
    path = tmp_path / "schedule"
    raw = b'[{"start_step":1,"weights":{"b":3,"a":1}}]\n'
    path.write_bytes(raw)
    phases, binding = stage_train.sampling_schedule(path, {"a", "b"}, 2)
    assert phases == {1: (("b", "a"), (3, 1))}
    assert binding["sha256"] == hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="JSON object"):
        parse_training_row(raw)


def test_ambiguous_continual_config(tmp_path):
    path = tmp_path / "domains"
    path.write_text('{"domains":{"a":{"train":"old","train":"new","validation":"val"}}}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        list(files(path))


@pytest.mark.parametrize("override", [
    {"weight": torch.tensor([float("nan")])}, {"weight": torch.tensor([float("inf")])},
    {"weight": torch.zeros(1, 1)}, {"weight": torch.zeros(1, dtype=torch.int64)},
    {"bias": float("nan")}, {"bias": float("-inf")}, {"bias": True}, {"bias": 1e100},
])
def test_bad_head_rejected_before_device_transfer(tmp_path, override):
    state = dict(kind="outcome", weight=torch.zeros(1), source="id", bias=0.)
    path = tmp_path / "head.pt"
    torch.save(state | override, path)
    with pytest.raises(ValueError, match="readout"):
        reward_train.load_head(path, "id", "cpu")


@pytest.mark.parametrize("score", [
    math.nan, math.inf, -math.inf,
    -0.1, 1.1, -1e308, 1e308,
    math.nextafter(1.0, 2.0), -5e-324,
    10**400, None, True, "0.5",
])
def test_invalid_score_not_clipped_into_reward(score):
    tok = make_tokenizer()
    end = tok.encode_special("<|assistant_end|>")
    model = SimpleNamespace(generate=lambda *a, **kw: iter(tok.encode("x") + [end]))
    args = SimpleNamespace(group_size=2, reply_budget=4, verifier="exact", advantage="grpo")
    example = [([81, 121], [121, end])]
    with pytest.raises(ValueError, match="reward"):
        rlvr_train.rollout(model, tok, example, Random(7), 32, args, lambda *_: score)


def test_process_head_does_not_hide_overflow_in_min(monkeypatch):
    tok = make_tokenizer()
    ref = SimpleNamespace(config=SimpleNamespace(sequence_len=32))
    vectors = iter([torch.full((1,), 3e38), torch.ones(1)])
    monkeypatch.setattr(rlvr_train, "feature", lambda *_: next(vectors))
    with pytest.raises(ValueError, match="reward"):
        rlvr_train.learned_score(tok, ref, [1], "x\ny", {"kind": "process", "bias": 0.}, torch.tensor([2.]))


@pytest.fixture
def parent(tmp_path):
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.compute_dtype = "float32"
    cfg.sequence_len = 32
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        model = GPT(cfg)
        model.init_weights()
    src = tmp_path / "parent"
    save_checkpoint(src, 1, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    return src, tok, cfg


@pytest.mark.parametrize("case", ["tiny", "decay", "retry", "duplicate", "bad_head", "wrong_width", "runtime"])
def test_reject_before_update_or_checkpoint(parent, tmp_path, monkeypatch, case):
    src, tok, cfg = parent
    out = tmp_path / "run"
    source_bytes = (src / "model_000001.pt").read_bytes()
    mode = "rlvr" if case in {"bad_head", "wrong_width", "runtime"} else "cpt"
    argv = ["stage", "--source-dir", str(src), "--source-step", "1", "--output-dir", str(out),
            "--steps", "1" if mode == "rlvr" else "2", "--save-every", "1", "--device", "cpu"]
    for name, prompt in (("train", "txxxxxxxxxx"), ("validation", "vxxxxxxxxxx")):
        row = dict(text=prompt) if mode == "cpt" else dict(prompt=prompt, answer="right")
        path = tmp_path / name
        path.write_text(json.dumps(row))
        argv.extend(["--" + name, str(path)])
    if mode == "rlvr":
        sid = json.loads((src / "meta_000001.json").read_bytes())["checkpoint_id"]
        head = tmp_path / "head.pt"
        torch.save(dict(source=sid, kind="outcome", prompts=[], weight=torch.zeros(
            cfg.n_embd + int(case == "wrong_width")), bias=float("nan") if case == "bad_head" else 0.), head)
        argv.extend(["--online-reward", str(head), "--group-size", "2", "--reply-budget", "6"])
        end = tok.encode_special("<|assistant_end|>")
        replies = iter([tok.encode("wrong") + [end], tok.encode("wrong!")])
        def generate(self, prefix, *args, **kwargs):
            return iter(tok.encode("wrong") + [end] if not kwargs["temperature"] else next(replies))
        monkeypatch.setattr(GPT, "generate", generate)
        if case == "runtime":
            monkeypatch.setattr(rlvr_train, "learned_score", lambda *a, **kw: float("nan"))
        error = "reward|readout"
    elif case == "retry":
        for name in ("memory", "held"):
            (tmp_path / name).write_text(json.dumps({"text": name}))
        path = tmp_path / "continual.json"
        path.write_text(json.dumps(dict(domains=dict(old=dict(train="memory", validation="held")),
                                        retries=2, retry_factor=0.01)))
        argv.extend(["--lr", "1e-42", "--continual-config", str(path)])
        error = "learning rate"
    elif case == "duplicate":
        path = tmp_path / "plan"
        path.write_text('[{"start_step":1,"weights":{"train":99,"train":1}}]')
        argv.extend(["--sampling-schedule", str(path)])
        error = "Duplicate JSON key"
    else:
        argv.extend(["--lr", "1e-45" if case == "decay" else "1e-50"])
        error = "learning rate"
    monkeypatch.setattr(sys, "argv", argv)
    updates = []
    from nanochat.optim import MuonAdamW
    step = MuonAdamW.step

    def record(opt, *args, **kwargs):
        updates.append(1)
        return step(opt, *args, **kwargs)

    monkeypatch.setattr(MuonAdamW, "step", record)
    with pytest.raises(ValueError, match=error):
        stage_train.main(mode)
    assert not updates
    assert not list(out.glob("*.pt")) and not list(out.glob("meta*.json"))
    assert (src / "model_000001.pt").read_bytes() == source_bytes


def test_post_schedule_rejects_final_underflow_before_first_update(parent, tmp_path, monkeypatch):
    src, _, _ = parent
    argv = ["--source", str(src), "--source-step", "1", "--output", str(tmp_path / "run"),
            "--device", "cpu", "--steps", "4", "--save-every", "1", "--lr", "1e-45"]
    for name in ("train", "valid", "general"):
        path = tmp_path / name
        path.write_text(json.dumps({"text": name}))
        argv.extend(["--" + name, str(path)])
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *_: pytest.fail("optimizer advanced"))
    with pytest.raises(ValueError, match="learning rate"):
        post_train.run("cpt", argv)
    assert not (tmp_path / "stage_work").exists()
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("fault", ["head", "missing", "score", "advanced"])
def test_single_rank_bad_reward_aborts_both_workers(parent, tmp_path, fault):
    import os
    import subprocess
    from pathlib import Path

    src, _, cfg = parent
    sid = json.loads((src / "meta_000001.json").read_bytes())["checkpoint_id"]
    for rank in range(2 if fault in ("head", "missing") else 1):
        bias = float("nan") if rank == 0 and fault == "head" else 0.
        state = dict(source=sid, kind="outcome", prompts=[], weight=torch.zeros(cfg.n_embd), bias=bias)
        if fault == "missing" and rank == 0:
            del state["prompts"]
        torch.save(state, tmp_path / f"head{rank}")
    for name in ("train", "validation"):
        (tmp_path / name).write_text(json.dumps(dict(prompt=name, answer="right")))
    worker = tmp_path / "worker.py"
    worker.write_text("""
import os
from pathlib import Path
import sys
import torch
from nanochat.gpt import GPT
from scripts import rlvr_train, stage_train
from test_checkpoint_manager import make_tokenizer

root = Path(__file__).parent
rank = int(os.environ["RANK"])
fault = os.environ["REWARD_FAULT"]
tok = make_tokenizer()
end = tok.encode_special("<|assistant_end|>")

def generate(self, prefix, *a, **kw):
    return iter(tok.encode("wrong") + [end])

def step(*args, **kwargs):
    raise AssertionError("Optimizer advanced on invalid reward")

GPT.generate = generate
from nanochat.optim import MuonAdamW
MuonAdamW.step = step
rlvr_train.learned_score = lambda *a, **kw: float("nan") if rank == 0 else 0.5
head = f"head{rank}" if fault in ("head", "missing") else "head0"
sys.argv.extend(["--online-reward", str(root / head)])
try:
    stage_train.main("rlvr")
except (ValueError, RuntimeError) as exc:
    expected = {"head": "Invalid reward head", "missing": "Invalid reward head",
                "score": "Invalid reward on at least one rank",
                "advanced": "Nonfinite rewards"}[fault]
    assert expected in str(exc), exc
    (root / f"stopped{rank}").write_text(str(exc))
else:
    raise AssertionError("Accepted invalid score")
""", encoding="utf-8")
    out = tmp_path / "model"
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
           str(worker), "--parallel=data", "--device=cpu", "--steps=1", "--group-size=2",
           "--source-dir", str(src), "--source-step=1", "--output-dir", str(out), "--reply-budget=6",
           "--train", str(tmp_path / "train"), "--validation", str(tmp_path / "validation"),
           "--prefetch-groups=1"]
    if fault == "advanced":
        cmd.append("--policy-epochs=2")
    env = dict(os.environ, REWARD_FAULT=fault, OMP_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join([str(Path.cwd()), str(Path.cwd() / "tests"),
                                           os.environ.get("PYTHONPATH", "")]))
    subprocess.run(cmd, env=env, check=True, timeout=120)
    assert all((tmp_path / f"stopped{rank}").is_file() for rank in (0, 1))
    assert not list(out.glob("meta*.json")) and not list(out.glob("*.pt"))


def test_teacher_jsonl_preserves_embedded_separators(tmp_path):
    from scripts import qwen4_teacher as teacher
    path, output = tmp_path / "source", tmp_path / "pack"
    rows = [dict(sample_id=str(i), split=split, prompt=f"user\u2028{i}", answer="42")
            for i, split in enumerate(("train", "validation"))]
    path.write_bytes(b"".join((json.dumps(row, ensure_ascii=False) + "\r\n").encode() for row in rows))

    responses = tmp_path / "responses"
    attempts = [dict(sample_id=row["sample_id"], prompt=row["prompt"], model=teacher.COMPACT,
                     finish_reason="stop", response="42") for row in rows]
    responses.write_text("".join(json.dumps(row) + "\n" for row in attempts))
    report = teacher.produce(path, output, responses=responses)
    assert report == teacher.check_pack(output)
    assert path.read_bytes() == (output / "prompts.jsonl").read_bytes()


def test_manifest_does_not_overwrite_duplicate_stage_args(tmp_path):
    from scripts.stage_pipeline import read_manifest
    plan = tmp_path / "stages"
    plan.write_text('{"version":1,"stages":[{"args":[],"args":["--lr","0.1"]}]}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        read_manifest(plan)


def test_audited_training_bytes_are_bound_in_dispatched_child(parent, tmp_path, monkeypatch):
    from scripts import stage_pipeline

    source, _, _ = parent
    train, validation, output = (tmp_path / name for name in ("train.jsonl", "val.jsonl", "out"))
    train.write_bytes(b'{"text":"approved"}\n')
    validation.write_bytes(b'{"text":"held out"}\n')
    pins = {label: hashlib.sha256(path.read_bytes()).hexdigest()
            for label, path in (("train", train), ("validation", validation))}
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(version=1, profile="formal", source=dict(dir=str(source), step=1),
                                   stages=[dict(name="cpt", mode="cpt", steps=1, output_dir=str(output),
                                                expected_data_sha256=pins,
                                                args=["--train", str(train), "--validation", str(validation),
                                                      "--device=cpu"],
                                                gates=[dict(split="validation", metric="loss", op="max", value=99)])])))

    def launch(command, **_):
        train.write_bytes(b'{"text":"mutated"}\n')
        monkeypatch.setattr(sys, "argv", command[2:])
        stage_train.main("cpt")

    monkeypatch.setattr(stage_pipeline.subprocess, "run", launch)
    with pytest.raises(ValueError, match="Stage input train changed after the split audit"):
        stage_pipeline.run_pipeline(plan)
    assert not list(output.glob("meta_*.json"))


def test_encoder_checks_digest_of_bytes_actually_read(tmp_path):
    source = tmp_path / "train.jsonl"
    approved = b'{"text":"approved"}\n'
    source.write_bytes(approved)
    assert stage_train.load_examples(source, lambda row: [row], expected_sha256=hashlib.sha256(approved).hexdigest())
    source.write_bytes(b'{"text":"changed"}\n')
    with pytest.raises(ValueError, match="changed during loading"):
        stage_train.load_examples(source, lambda row: [row], expected_sha256=hashlib.sha256(approved).hexdigest())


def test_standalone_validation_cannot_use_ancestor_test(parent, tmp_path, monkeypatch):
    from nanochat.training_routes.data_exposure import PROTOCOL, source_record
    from nanochat.optim import MuonAdamW

    _, tokenizer, config = parent
    test, train, validation = (tmp_path / name for name in ("test.jsonl", "train.jsonl", "validation.jsonl"))
    test.write_bytes(b'{"text":"Frozen test prompt","split":"test"}\n')
    train.write_bytes(b'{"text":"Native training input"}\n')
    validation.write_bytes(b'{"text":"Frozen test prompt"}\n')
    source, output = tmp_path / "verified-source", tmp_path / "out"
    model = GPT(config)
    model.init_weights()
    protected = source_record(test, hashlib.sha256(test.read_bytes()).hexdigest(), "PUBLIC_TEST", "cpt")
    metadata = dict(bind_model_config(config), local_data_exposure={
        "protocol": PROTOCOL, "complete": True, "sources": [protected],
    })
    save_checkpoint(source, 1, model.state_dict(), None, metadata, tokenizer=tokenizer)
    monkeypatch.setattr(MuonAdamW, "step", lambda *_a, **_k: pytest.fail("Validation reused Test during training"))
    monkeypatch.setattr(sys, "argv", ["cpt", "--steps=1", "--source-step=1", f"--source-dir={source}",
                                      f"--output-dir={output}", f"--train={train}", f"--validation={validation}",
                                      "--device=cpu"])
    with pytest.raises(ValueError, match="Reserved Test overlaps validation"):
        stage_train.main("cpt")
    assert not list(output.glob("meta_*.json"))


@pytest.mark.parametrize("mode", ["cpt", "dpo"])
def test_stage_rejects_replaced_parent_before_update(parent, tmp_path, monkeypatch, mode):
    from scripts import stage_pipeline
    from nanochat.optim import MuonAdamW

    source, tokenizer, config = parent
    old_id = json.loads((source / "meta_000001.json").read_bytes())["checkpoint_id"]
    replacement, output = tmp_path / "replacement", tmp_path / "out"
    other_model = GPT(config)
    other_model.init_weights()
    save_checkpoint(replacement, 1, other_model.state_dict(), None, bind_model_config(config), tokenizer=tokenizer)

    def replace_parent():
        source.rename(tmp_path / "original")
        replacement.rename(source)

    def unexpected_update(*args, **kwargs):
        pytest.fail("The replacement parent reached an optimizer update")

    monkeypatch.setattr(MuonAdamW, "step", unexpected_update)
    files = []
    for split in ("train", "validation"):
        file = tmp_path / f"{split}.jsonl"
        row = {"text": split} if mode == "cpt" else {"prompt": split, "chosen": "a", "rejected": "b"}
        file.write_text(json.dumps(row) + "\n", encoding="utf-8")
        files.extend((f"--{split}", str(file)))
    options = ["--device=cpu", *files]

    if mode == "cpt":
        plan = tmp_path / "pipeline.json"
        plan.write_text(json.dumps({"version": 1, "source": {"dir": str(source), "step": 1, "checkpoint_id": old_id},
                                    "stages": [{"name": "cpt", "mode": "cpt", "steps": 1,
                                                "output_dir": str(output), "args": options}]}), encoding="utf-8")

        def launch(command, **kwargs):
            replace_parent()
            monkeypatch.setattr(sys, "argv", command[2:])
            return stage_train.main("cpt")

        monkeypatch.setattr(stage_pipeline.subprocess, "run", launch)
        with pytest.raises(ValueError, match="Source checkpoint identity differs"):
            stage_pipeline.run_pipeline(plan)
        assert not output.exists()
    else:
        build = stage_train.build_model

        def load(directory, step, device, phase, **kwargs):
            if phase == "eval":
                replace_parent()
            return build(directory, step, device, phase, **kwargs)

        monkeypatch.setattr(stage_train, "build_model", load)
        monkeypatch.setattr(sys, "argv", ["chat_dpo", "--steps=1", "--source-step=1", f"--source-dir={source}",
                                          f"--output-dir={output}", f"--source-checkpoint-id={old_id}", *options])
        with pytest.raises(ValueError, match="Reference checkpoint identity differs"):
            stage_train.main("dpo")
        assert not list(output.glob("meta_*.json")) and not list(output.glob("*.pt"))


@pytest.mark.parametrize("phase", [None, [], {}, {"start_step": 1}])
def test_incomplete_sampling_plan(tmp_path, phase):
    path = tmp_path / "plan"
    path.write_text(json.dumps([phase]))
    with pytest.raises(ValueError, match="start_step and weights"):
        stage_train.sampling_schedule(path, {"train"}, 1)


def test_invalid_jsonl_reports_physical_line(tmp_path):
    path = tmp_path / "examples.jsonl"
    path.write_bytes('{"text":"x\\u2028y"}\n\n{"text":'.encode())
    with pytest.raises(ValueError, match=r"examples\.jsonl:3"):
        post_train.read_rows(path, {})


def test_online_pair_rejects_nonfinite_ranking(monkeypatch):
    from scripts import online_pair
    tok = make_tokenizer()
    end = tok.encode_special("<|assistant_end|>")
    model = SimpleNamespace(generate=lambda *a, **kw: iter(tok.encode("x") + [end]))
    monkeypatch.setattr(online_pair, "feature", lambda *a: torch.tensor([3e38]))
    with pytest.raises(ValueError, match="Nonfinite ranking"):
        online_pair.sample_reply(model, tok, [1], 32, Random(7), model, torch.tensor([2.]))
