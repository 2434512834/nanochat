"""Crash only the drill's child during checkpoint publication, then resume CPT."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

import torch
from nanochat import checkpoint_manager as cm


def child():
    from scripts.stage_train import main
    save = cm._save_torch

    def save_and_interrupt(path, data):
        save(path, data)
        if path.name=="model_000008.pt":
            os.kill(os.getpid(),signal.SIGKILL)

    cm._save_torch = save_and_interrupt
    sys.argv.pop(1)
    main("cpt")


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if torch.is_tensor(a):
        return torch.equal(a,b)
    return a==b


def main():
    out = Path("outputs/paired-posttrain")
    common = ["--source-dir","outputs/tool_call_v1/sft","--source-step","600","--steps","12",
              "--save-every","4","--sampler","fair","--device","cpu","--seed","171",
              "--train",str(out/"index-train.jsonl"),"--validation",str(out/"index-held.jsonl")]
    with tempfile.TemporaryDirectory(prefix="nanochat-recovery-") as folder:
        expected,actual = [Path(folder)/name for name in ("continuous","interrupted")]
        normal = [sys.executable,"-m","scripts.cpt_train"]
        subprocess.run(normal+common+["--output-dir",str(expected)],check=True)
        crash = subprocess.run([sys.executable,"-m","experiments.recovery_drill","crash",
                                *common,"--output-dir",str(actual)])
        step = cm.find_last_step(actual,purpose="resume")
        if crash.returncode != -signal.SIGKILL or step!=4 or (actual/"meta_000008.json").exists():
            raise RuntimeError("Invalid publication boundary after crash")
        subprocess.run(normal+common+["--output-dir",str(actual),"--resume-step",str(step)],check=True)
        def state(directory):
            model,_,_ = cm.build_model(directory,12,torch.device("cpu"),"eval")
            return model.state_dict(),cm.load_optimizer_checkpoint(directory,12,torch.device("cpu"),rank=0)
        ref,r_opt = state(expected)
        got,g_opt = state(actual)
        if not equal(ref,got) or not equal(r_opt,g_opt):
            raise RuntimeError("Recovered parameters, optimizer or RNG differ")
        report = dict(signal=crash.returncode,interrupted_step=8,resume_step=step,final_step=12,
                      parameter_tensors=len(ref),weights_bitwise_equal=True,
                      optimizer_and_stage_rng_bitwise_equal=True,optimizer_keys=list(r_opt))
        (out/"recovery-drill.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    if sys.argv[1:2]==["crash"]:
        child()
    else:
        main()
