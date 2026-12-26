import json
import sys

import pytest
import torch

from nanochat.checkpoint_manager import save_checkpoint,build_model
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes.continual import create
from test_checkpoint_manager import make_tokenizer,small_config


def setup(tmp_path, kd=0, *, chunk=None):
    torch.manual_seed(42)
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.sequence_len,cfg.compute_dtype = 64,"float32"
    model = GPT(cfg)
    model.init_weights()
    model.configure_attention_backend(torch.device("cpu"),"sdpa")
    plan = dict(kd_weight=kd,min_ratio=.1,max_ratio=.5,domains={})
    if chunk is not None:
        plan["replay_chunk_size"] = chunk
    for name in ("math","zh"):
        for split in ("validation","train"):
            row = dict(prompt=split+" old math",response="4") if name=="math" else dict(text="中文"+split)
            (tmp_path/(name+split)).write_text(json.dumps(row))
        plan["domains"][name] = dict(train=name+"train",validation=name+"validation",
                                     max_drop=.1,max_loss_increase=.2)
    path = tmp_path/"policy.json"
    path.write_text(json.dumps(plan))
    return model,tok,path


@pytest.mark.parametrize("chunk", [None, 3])
def test_recovery_and_best(tmp_path,monkeypatch,chunk):
    model,tok,path = setup(tmp_path, chunk=chunk)
    c = create(path,model,tok,"base")
    opt = torch.optim.AdamW(model.parameters(),lr=.0001)
    x = torch.tensor([[1,2,3]])
    model(x,x).backward()
    c.mix()
    initial = [p.detach().clone() for p in model.parameters()]
    original = c.evaluate
    baseline = c.current
    def reject_once():
        reject = opt.param_groups[0]["lr"] > .00006
        return {n:dict(m,loss=m["loss"]+(.4 if reject else .1)) for n,m in baseline.items()}
    monkeypatch.setattr(c,"evaluate",reject_once)
    c.step(opt)
    assert c.updates == c.recoveries == 1 and c.ratio == .5
    assert all(s["step"] == 1 for s in opt.state.values())
    assert any(not torch.equal(p,q) for p,q in zip(model.parameters(),initial))
    assert c.best["zh"]["loss"] == baseline["zh"]["loss"]
    opt.zero_grad()
    model(x,x).backward()
    c.mix()
    weights = [p.detach().clone() for p in model.parameters()]
    monkeypatch.setattr(c,"evaluate",lambda:{n:dict(m,loss=m["loss"]+1) for n,m in baseline.items()})
    with pytest.raises(RuntimeError,match="retry limit"):
        c.step(opt)
    assert all(torch.equal(p,q) for p,q in zip(model.parameters(),weights))
    assert all(s["step"] == 1 for s in opt.state.values())
    monkeypatch.setattr(c,"evaluate",original)
    assert c.compare({n:dict(m,loss=m["loss"]+.1) for n,m in baseline.items()})[1]["math"] == pytest.approx(.5)


@pytest.mark.parametrize("chunk", [None, 3])
def test_cross_stage(tmp_path,monkeypatch,chunk):
    from scripts.stage_train import main
    model,tok,path = setup(tmp_path,.4,chunk=chunk)
    src = tmp_path/"source"
    save_checkpoint(src,0,model.state_dict(),None,bind_model_config(model.config),tokenizer=tok)
    def generate(self,prefix,budget,**kw):
        return iter(tok.encode("yes" if kw["seed"]%2 else "no")+[tok.encode_special("<|assistant_end|>")])
    monkeypatch.setattr(GPT,"generate",generate)
    modes = ["cpt","distill","dpo","rlvr"]
    for i,mode in enumerate(modes):
        for split in ("train","validation"):
            prompt = "new"+split
            row = dict(cpt=dict(text=prompt),distill=dict(prompt=prompt,response="yes",teacher="t"),
                       dpo=dict(prompt=prompt,chosen="yes",rejected="no"),rlvr=dict(prompt=prompt,answer="yes"))[mode]
            (tmp_path/split).write_text(json.dumps(row))
        out = tmp_path/mode
        args = [mode,"--continual-config",str(path),"--train",str(tmp_path/"train"),
                "--validation",str(tmp_path/"validation"),"--source-dir",str(src),"--source-step",str(int(i>0)),
                "--steps=1","--output-dir",str(out),"--device=cpu","--retention-every=1"]
        if mode=="rlvr":
            args += ["--joint-policy","--group-size=8","--policy-epochs=2"]
        monkeypatch.setattr(sys,"argv",args)
        main(mode)
        trained,_,meta = build_model(out,1,torch.device("cpu"),"train")
        info = meta["continual"]
        assert [h["stage"] for h in info["history"]] == modes[:i+1]
        assert info["contract"]["teacher"]["dir"] == str(src)
        assert info["contract"]["config"].get("replay_chunk_size") == chunk
        assert info["updates"] == (2 if mode=="rlvr" else 1)
        assert set(info["best"]) == {"math","zh"}
        resumed = create(path,trained,tok,mode,resume=meta)
        assert resumed.metadata()["continual"] == info
        src = out
    (tmp_path/"zhtrain").write_text('{"text":"changed"}')
    with pytest.raises(ValueError,match="changed"):
        create(path,trained,tok,mode,resume=meta)


@pytest.mark.parametrize("kd", [0., .4, 1.])
def test_replay_blocks_keep_supervised_mean_teacher_and_task_gradients(tmp_path, monkeypatch, kd):
    from copy import deepcopy

    model, tok, path = setup(tmp_path, kd)
    source = tmp_path / "source"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(model.config), tokenizer=tok)
    _, _, parent = build_model(source, 0, torch.device("cpu"), "eval")
    with torch.no_grad():
        model.lm_head.weight[5].add_(torch.linspace(-.1, .1, model.config.n_embd))
    dense_model = deepcopy(model)
    dense = create(path, dense_model, tok, "cpt", parent)
    config = json.loads(path.read_text())
    config["replay_chunk_size"] = 2
    path.write_text(json.dumps(config))
    chunks = create(path, model, tok, "cpt", parent)
    for name in dense.current:
        assert chunks.current[name]["loss"] == pytest.approx(dense.current[name]["loss"], abs=2e-6)
        assert chunks.current[name]["accuracy"] == dense.current[name]["accuracy"]

    pair = ([1, 2, 3, 4, 5, 6, 7, 8], [-100, 3, 4, -100, 6, -100, 8, 5])
    x = torch.tensor([[1, 2, 3]])
    for guard in (dense, chunks):
        monkeypatch.setattr(guard, "sample", lambda: ("math", pair))
        guard.model(x, x).backward()
    calls, widths = [], []
    model.register_forward_pre_hook(lambda _, xs: calls.append(xs[0].tolist()))
    model.lm_head.register_forward_pre_hook(lambda _, xs: widths.append(xs[0].size(-2)))
    dense.mix(divisor=2)
    chunks.mix(divisor=2)
    assert calls == [[pair[0]]]
    assert widths[:3] == [2, 2, 1] and len(widths) > 3 and max(widths) == 2
    assert chunks.last["loss"] == pytest.approx(dense.last["loss"], abs=2e-6)
    if kd:
        assert all(t.grad is None for t in chunks.teacher.parameters())
    for a, b in zip(model.parameters(), dense_model.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-5, atol=2e-6)
    for net in (dense_model, model):
        torch.optim.SGD(net.parameters(), lr=.01).step()
    torch.testing.assert_close(model.state_dict(), dense_model.state_dict(), atol=2e-6, rtol=2e-5)


def test_chunked_metric_requires_every_block_and_rejects_empty_replay(tmp_path, monkeypatch):
    model, tok, path = setup(tmp_path, chunk=2)
    guard = create(path, model, tok, "base")
    # More than one group of metric readbacks. Only a wrong final token
    # distinguishes the last reply, so per-block averaging would be wrong.
    def predict(rows):
        logits = rows.new_zeros((len(rows), model.config.vocab_size))
        logits[:, 5] = 2
        return logits

    monkeypatch.setattr(model, "_project_logits", predict)
    ids = [1, 2, 3, 4]
    guard.dev = {"math": [(ids, [-100, 5, 5, 5])] * 64 + [(ids, [-100, 5, 5, 6])]}
    metrics = guard.evaluate()
    assert metrics["math"]["accuracy"] == 64 / 65
    assert model.training
    model.lm_head.weight.grad = torch.ones_like(model.lm_head.weight)
    monkeypatch.setattr(guard, "sample", lambda: ("math", (ids, [-100] * len(ids))))
    with pytest.raises(ValueError, match="nonempty supervision"):
        guard.mix()
    assert model.lm_head.weight.grad.eq(1).all()


@pytest.mark.parametrize("value", [-1, True, 1.5, "4"])
def test_invalid_replay_chunk_rejected(tmp_path, value):
    model, tok, path = setup(tmp_path, chunk=value)
    with pytest.raises(ValueError, match="replay_chunk_size"):
        create(path, model, tok, "base")


def test_replay_chunk_is_part_of_resume_contract(tmp_path):
    model, tok, path = setup(tmp_path, chunk=2)
    saved = create(path, model, tok, "base").metadata()
    plan = json.loads(path.read_text())
    plan["replay_chunk_size"] = 1
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="changed on resume"):
        create(path, model, tok, "base", resume=saved)


def test_leakage(tmp_path):
    model,tok,path = setup(tmp_path)
    (tmp_path/"mathtrain").write_bytes((tmp_path/"mathvalidation").read_bytes())
    with pytest.raises(ValueError,match="leakage"):
        create(path,model,tok,"base")


def test_base_to_sft(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from test_base_signal_resume import _make_tokenizer,_write_shard,_run_training
    from test_sft_trajectory import _run
    root,data,chat = tmp_path/"root",tmp_path/"data",tmp_path/"chat"
    _make_tokenizer(root/"tokenizer")
    _,_,path = setup(tmp_path)
    config = json.loads(path.read_bytes())
    for policy in config["domains"].values():
        policy.update(max_drop=1,max_loss_increase=10)
    path.write_text(json.dumps(config))
    for i,split in enumerate(("train","val")):
        _write_shard(data/split/"tiny.parquet",offset=i*100)
        (chat/split).mkdir(parents=True)
        rows = [{"text":f"{split} text {j}",
                 "turns":[f"{split} question {j}",f"{split} answer {j} and enough words"]}
                for j in range(16)]
        pq.write_table(pa.Table.from_pylist(rows),chat/split/"tiny.parquet",row_group_size=4)
    common = ["--device-type=cpu","--attention-backend=sdpa","--max-seq-len=64","--device-batch-size=1",
              "--total-batch-size=64","--num-iterations=1","--eval-every=-1","--save-every=1",
              "--model-tag=trajectory","--continual-config",str(path)]
    result = _run_training(common+["--depth=1","--aspect-ratio=64","--head-dim=64","--attention=mha",
        "--window-pattern=L","--ffn-align=64","--embedding-precision=C","--packing-buffer-size=4",
        "--eval-tokens=0","--core-metric-every=-1","--sample-every=-1",f"--dataset-path={data}"],
        base_dir=root,send_signal=False,offline=True)
    assert result.returncode == 0, result.stderr[-1800:]
    config["kd_weight"] = .4
    path.write_text(json.dumps(config))
    result = _run(common+["--model-step=1",f"--sft-dataset-path={chat}","--eval-tokens=64",
        "--chatcore-every=-1","--load-optimizer=0","--min-val-examples=1","--min-val-targets=1",
        "--min-val-task-examples=1","--sft-shuffle-seed=23"],root)
    assert result.returncode == 0, result.stderr[-1800:]
    meta = json.loads((root/"chatsft_checkpoints/trajectory/meta_000001.json").read_bytes())
    assert [h["stage"] for h in meta["continual"]["history"]] == ["base","sft"]


def test_example_thresholds_and_old_teacher(tmp_path):
    from pathlib import Path
    model,tok,_ = setup(tmp_path)
    model.config.sequence_len = 256
    model.init_rotary_embeddings()
    source = tmp_path/"source"
    save_checkpoint(source,0,model.state_dict(),None,bind_model_config(model.config),tokenizer=tok)
    trained,_,parent = build_model(source,0,torch.device("cpu"),"train")
    policy = Path("runs/continual/policy.json")
    c = create(policy,trained,tok,"cpt",parent)
    assert not any(p.requires_grad for p in c.teacher.parameters())
    for n,a in zip(("chinese","math","code","logic"),(.85,.65,.70,.72)):
        c.best[n]["accuracy"] = a
    current = {n:dict(loss=c.best[n]["loss"],accuracy=a)
               for n,a in zip(("chinese","math","code","logic"),(.73,.84,.62,.78))}
    assert set(c.compare(current)[0]) == {"chinese","code"}
    c.mix()
    assert all(p.grad is None for p in c.teacher.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() for p in trained.parameters())


def test_formal_overlap(tmp_path):
    from nanochat.training_routes.pipeline_audit import audit_stage_splits
    _,_,path = setup(tmp_path)
    held = tmp_path/"validation"
    held.write_text('{"text":"validation old math"}')
    stage = dict(name="target",mode="cpt",args=["--train",str(tmp_path/"zhvalidation"),
                 "--validation",str(held),"--continual-config",str(path)])
    with pytest.raises(ValueError, match="leakage"):
        audit_stage_splits([stage])


def test_coverage_window(tmp_path):
    model, tok, path = setup(tmp_path)
    plan = json.loads(path.read_bytes())
    plan["coverage_window"] = 5
    path.write_text(json.dumps(plan))
    c = create(path, model, tok, "base")
    for start in (0, 5, 10):
        names = set()
        for update in range(start,start+5):
            c.updates = update
            name, pair = c.sample()
            assert c.sample() == (name, pair)
            names.add(name)
        assert names == {"math","zh"}
