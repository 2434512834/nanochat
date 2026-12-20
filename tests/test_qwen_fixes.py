import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nanochat.qwen_runtime import Workers, resolve_qwen, training_state
from scripts.qwen_quant_check import batches, conversations, evaluate


@pytest.mark.parametrize("tokens", [[9], [3, 3, 3], [8, 3, 9]])
def test_hf_teacher_rejected_completion(tokens):
    from scripts.kd_generate import InvalidAnswer, generate

    def rollout(x, **options):
        assert options["max_new_tokens"] == 3
        assert x.tolist() == [[1, 2]]
        return torch.tensor([[1, 2, *tokens]])

    tok = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [1, 2],
                          eos_token_id=9, pad_token_id=None, all_special_ids=[8, 9],
                          decode=lambda ids: "x" * len(ids))
    model = SimpleNamespace(device=torch.device("cpu"), generate=rollout,
                            config=SimpleNamespace(max_position_embeddings=5))
    counter = {"generated": 7}
    with pytest.raises(InvalidAnswer, match="unfinished"):
        generate(model, tok, "test", 32, token_counter=counter)
    assert counter["generated"] == 7 + len(tokens)


def test_qwen_teacher_rejection_retry(tmp_path, monkeypatch):
    from scripts import kd_generate

    source = tmp_path / "models--Qwen--Qwen3-0.6B" / "snapshots" / "revision"
    prompts = tmp_path / "prompts.jsonl"
    output = tmp_path / "result.jsonl"
    prompts.write_text(json.dumps(dict(prompt="1+2", answer="3", verifier="numeric_last")) + "\n")
    monkeypatch.setattr(kd_generate, "build_model", lambda *args: (None, None, {"architecture": "qwen"}))
    argv = ["kd_generate", "--source", str(source), "--source-step", "0",
            "--prompts", str(prompts), "--output", str(output), "--reject-samples"]
    monkeypatch.setattr("sys.argv", [*argv, "3"])
    seeds = []

    def sample(*args, seed, **kwargs):
        seeds.append(seed)
        return "1" if seed < 45 else "1+2=3"

    monkeypatch.setattr(kd_generate, "generate", sample)
    with pytest.raises(ValueError, match="No teacher responses"):
        kd_generate.main()
    assert not output.exists()
    assert seeds == [42, 43, 44]
    seeds.clear()
    monkeypatch.setattr("sys.argv", [*argv, "4"])
    kd_generate.main()
    assert seeds == [42, 43, 44, 45]
    assert json.loads(output.read_text()) == dict(prompt="1+2", response="1+2=3",
                                                teacher="qwen:models--Qwen--Qwen3-0.6B/revision@0")


def test_hf_cpt_boundary():
    from nanochat.training_routes.encoding import encode_row

    tok = SimpleNamespace(bos_token_id=0, eos_token_id=9, all_special_tokens=[],
                          encode=lambda text, add_special_tokens: [1, 2])

    def first():
        return next(encode_row({"text": "test"}, "cpt", tok, 4))[0][0][0]

    assert first() == 0
    tok.bos_token_id = None
    assert first() == 9
    tok.eos_token_id = None
    with pytest.raises(ValueError, match="boundary"):
        first()


@pytest.mark.parametrize("raw", ['[]', '[[]]', '[[" "]]', '[["x"] ["y"]]', '[,["x"]]',
                                 '[["x"],]', '[["x"]', '[["x"]]junk', '[["x"],,["y"]]'])
def test_bad_dialogues(tmp_path, raw):
    path = tmp_path/"data"
    path.write_text(raw)
    with pytest.raises(ValueError):
        list(conversations(path))


def test_cross_chunk(tmp_path):
    path = tmp_path/"data"
    path.write_text(json.dumps([["a"*66000],["b"]]))
    assert list(conversations(path)) == [["a"*66000],["b"]]
    path.write_text('[["good"],[]]')
    tok = SimpleNamespace(encode=lambda *a,**kw: [1]*130, eos_token_id=2)
    assert batches(path,tok,1,"cpu").shape == (1,128)
    with pytest.raises(ValueError, match="record 2"):
        batches(path,tok,1,"cpu",validate_all=True)


@pytest.mark.parametrize("count", [1,4,5,7,64])
def test_uneven_ppl(count):
    data = torch.arange(count,dtype=torch.float32).view(-1,1).expand(-1,3)
    def model(x, **kwargs):
        return SimpleNamespace(loss=x.mean())
    assert evaluate(model,data) == pytest.approx(math.exp(data.mean().item()))


class Stub:
    def save_pretrained(self, directory):
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (Path(directory)/name).write_bytes(b"{}")


@pytest.mark.parametrize("name", ["training.pt","tokenizer.json","model.safetensors","config.json"])
def test_integrity_and_selection(tmp_path, name):
    worker = Workers(torch.device("cpu"))
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
    for step in [1,2]:
        worker.save(tmp_path,Stub(),Stub(),opt,step=step,mode="bf16",model="stub")
    target = tmp_path/"step-2"/name
    if name == "training.pt":
        shutil.copyfile(tmp_path/"step-1"/name,target)
    else:
        target.write_bytes(b"changed")
    with pytest.raises(ValueError):
        training_state(target.parent)
    with pytest.raises(ValueError):
        resolve_qwen(tmp_path,2)
    assert resolve_qwen(tmp_path,None) == tmp_path/"step-1"


def test_legacy_wrong_step(tmp_path):
    path = tmp_path/"step-1"
    path.mkdir()
    torch.save(dict(step=2),path/"training.pt")
    with pytest.raises(ValueError,match="step mismatch"):
        training_state(path)
