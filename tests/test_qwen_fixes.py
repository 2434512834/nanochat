import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nanochat.qwen_runtime import Workers, resolve_qwen, training_state
from scripts.qwen_quant_check import batches, conversations, evaluate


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
