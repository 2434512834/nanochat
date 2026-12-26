"""Offline integration probe. Do not share the trained temporary checkpoint."""
import json
import os
import subprocess
import sys

import torch

from nanochat.checkpoint_manager import save_checkpoint, load_optimizer_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from scripts.safety_data import bundle
from test_checkpoint_manager import make_tokenizer, small_config


def test_real_safety_entry(tmp_path):
    tok = make_tokenizer()
    config = small_config(tok)
    config.compute_dtype = "float32"
    config.sequence_len = 2048
    model = GPT(config)
    model.init_weights()
    data, source, output = (tmp_path / k for k in ("data", "source", "output"))
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    bundle(data, True)
    code = """
import socket, sys
attempts = []
def audit(event,args):
    if event in ("socket.connect","socket.sendto") and args[0].family in (socket.AF_INET,socket.AF_INET6):
        attempts.append(event)
        raise RuntimeError("IP access in offline training")
sys.addaudithook(audit)
from scripts.safety_train import run,args_parser
run(args_parser().parse_args())
assert not attempts
"""
    subprocess.run([sys.executable,"-c",code,"--enable","--method","sft","--data",str(data),
                    "--source-dir",str(source),"--source-step","0","--output-dir",str(output)],
                   env=dict(os.environ, OMP_NUM_THREADS="1"), check=True,timeout=120)
    meta=json.loads((output/"meta_000004.json").read_bytes())
    audit=meta["stage_training"]["agent_audit"]
    assert audit["updates"]==4 and min(audit["split_tokens"][k] for k in ("general","train"))>0
    assert load_optimizer_checkpoint(output,4,torch.device("cpu"))
    weights=torch.load(output/"model_000004.pt",map_location="cpu",weights_only=True)["model_state_dict"]
    assert any(not torch.equal(weights[k],v) for k,v in model.state_dict().items())
