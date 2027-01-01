"""WSL end-to-end prefetch comparison. Run from the project root with NANOCHAT_BASE_DIR set."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

OLD = "2b183ab981c3d550f6016d26006cdcbea5250a76"
B, T = 4, 256
clock = time.perf_counter


def memory():
    # PSS counts shared pages proportionally. Include worker processes, not the driver.
    pending = [os.getpid()]
    total = 0
    while pending:
        proc = Path("/proc") / str(pending.pop())
        try:
            for task in (proc/"task").iterdir():
                pending.extend((task/"children").read_text().split())
            for line in (proc/"smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    total += int(line.split()[1])
        except (FileNotFoundError, ProcessLookupError):
            pass
    return total / 1024


def trial(args):
    import torch
    from nanochat.training_routes.mixed_optimizer import mixed_optimizer
    import numpy as np
    from nanochat.tokenizer import get_tokenizer
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.prefetch import memory_limits, ring_capacity
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit as online
    from scripts.chat_sft_core import ConversationPacker, training_batches
    stage, mode = args.trial
    stats = {}
    if args.diagnostic:
        parent = ConversationPacker
        class CountedPacker(parent):
            def __next__(self):
                packed = super().__next__()
                stats["produced"] = self.emitted_batches
                return packed
        ConversationPacker = CountedPacker
    seed = 123
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    tok = get_tokenizer()
    root = Path(os.environ["NANOCHAT_BASE_DIR"])/"converted/lccc"
    total = args.steps + args.warmup
    cfg = GPTConfig(n_layer=4, n_head=4, n_kv_head=4, n_embd=256, sequence_len=T,
                    vocab_size=tok.get_vocab_size(), compute_dtype="bfloat16")
    with torch.device("cuda"):
        model = GPT(cfg)
    model.init_weights()
    model.configure_attention_backend(torch.device("cuda"), "sdpa")
    opt = mixed_optimizer(model, lr=1e-4)
    os.environ.pop("NANOCHAT_PREFETCH_BATCHES", None)
    if mode == "off":
        os.environ["NANOCHAT_PREFETCH_BATCHES"] = "0"
    if mode == "cap8":
        os.environ["NANOCHAT_PREFETCH_BATCHES"] = "8"
    if stage == "sft":
        import pyarrow.parquet as pq
        file = next(iter(sorted((root/"train").glob("*.parquet"))))
        texts = next(pq.ParquetFile(file).iter_batches(batch_size=32768, columns=["text"])).column(0).to_pylist()
        def render(text):
            ids = [tok.get_bos_token_id()] + tok.encode(text)[:T]
            return ids, [0] + [1]*(len(ids)-1)
        packer = ConversationPacker(texts, render, tok.get_bos_token_id(), T+1, B,
                                    buffer_size=64, repeat=True, seed=seed)
        if mode == "old":
            import old_stage
            sys.modules["nanochat.stage_prefetch"] = old_stage
            from old_sft import training_batches
        loader = training_batches(packer, "cuda", include_document_ids=False, track_regions=False)
    else:
        kw = dict(split="train", data_dir=root, device="cuda", buffer_size=128, shuffle_seed=seed)
        if mode == "off":
            loader = online(tok, B, T, **kw)
        else:
            from nanochat.prefetch import prefetch, DEFAULT_BATCHES
            loader = prefetch(tok, B, T, **kw, batches=total, capacity=ring_capacity(memory_limits()[0], 1),
                              slots=8 if mode=="cap8" else DEFAULT_BATCHES)
    torch.cuda.synchronize()
    initial = memory()
    waits, losses, samples = [], [], []
    begin = clock()
    for i in range(total):
        if i == args.warmup:
            torch.cuda.synchronize()
            samples.append(memory())
            if args.diagnostic:
                stats["cpu_start"] = time.process_time()
                stats["main_start"] = time.thread_time()
            start = clock()
        t = clock()
        x, y, *_ = next(loader)
        waits.append(clock()-t)
        opt.zero_grad(set_to_none=True)
        loss = model(x, y)
        losses.append(loss.detach())
        loss.backward()
        opt.step()
        if i == args.warmup + args.steps//2:
            samples.append(memory())
    torch.cuda.synchronize()
    end = clock()
    if args.diagnostic:
        stats = stats.copy()
        stats.update(consumed=packer.emitted_batches, ahead=stats["produced"]-packer.emitted_batches,
                     process_cpu_s=time.process_time()-stats.pop("cpu_start"),
                     main_cpu_s=time.thread_time()-stats.pop("main_start"), wall_s=end-start)
    samples.append(memory())
    loader.close()
    values = torch.stack(losses).float().cpu().numpy()
    assert np.isfinite(values).all()
    wait = np.array(waits[args.warmup:])*1000
    return dict(**stats, stage=stage, mode=mode, tps=B*T*args.steps/(end-start), incl_start_tps=B*T*total/(end-begin),
                first_ms=waits[0]*1000, next_ms=wait.mean(), p95_ms=np.percentile(wait,95),
                pss_mib=max(samples), extra_mib=max(samples)-initial, loss=float(values[-1]),
                trajectory=hashlib.sha256(values.tobytes()).hexdigest())


def driver(args):
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        os.environ["PYTHONPATH"] = str(Path.cwd()) + os.pathsep + os.getenv("PYTHONPATH", "")
        for name in ("scripts","nanochat"):
            shutil.copytree(name, dest/name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for source, target in [("nanochat/stage_prefetch","old_stage"),
                               ("scripts/chat_sft_core","old_sft")]:
            code = subprocess.check_output(["git","show",f"{OLD}:{source}.py"]).decode()
            (dest/(target+".py")).write_text(code)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as stream:
            for r in range(args.rounds):
                stages = ["sft","base"] if r%2==0 else ["base","sft"]
                for stage in (["sft"] if args.diagnostic else stages):
                    modes = ["off","cap8","auto"] + (["old"] if stage=="sft" else [])
                    if args.diagnostic:
                        modes = ["auto","cap8"]
                    shift = (r//2)%len(modes)
                    modes = modes[shift:]+modes[:shift]
                    if r%2:
                        modes.reverse()
                    for mode in modes:
                        cmd = [sys.executable,"-m","scripts.bench_budget_ab","--trial",stage,mode,
                               "--steps",str(args.steps),"--warmup",str(args.warmup)]
                        if args.diagnostic:
                            cmd.append("--diagnostic")
                        log = subprocess.check_output(cmd,cwd=dest,text=True)
                        row = dict(round=r+1,**json.loads(log.splitlines()[-1]))
                        print(json.dumps(row),file=stream,flush=True)
                        print(r+1,stage,mode,round(row["tps"]),row["trajectory"][:8],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic",action="store_true")
    parser.add_argument("--trial",nargs=2)
    parser.add_argument("--rounds",type=int,default=6)
    parser.add_argument("--steps",type=int,default=200)
    parser.add_argument("--warmup",type=int,default=40)
    parser.add_argument("--out",type=Path,default=Path("outputs/budget_ab_4060ti.jsonl"))
    args = parser.parse_args()
    if args.trial:
        print(json.dumps(trial(args)))
    else:
        driver(args)
