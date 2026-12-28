"""Isolate background SFT preparation with identical GPU-resident training batches."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_tokenizer
from scripts.bench_budget_ab import B, T
from scripts.chat_sft_core import ConversationPacker, training_batches

WARM, STEPS, SEED = 40, 200, 123


def main(output):
    tok = get_tokenizer()
    root = Path(os.environ["NANOCHAT_BASE_DIR"])/"converted/lccc/train"
    file = sorted(root.glob("*.parquet"))[0]
    texts = next(pq.ParquetFile(file).iter_batches(batch_size=32768, columns=["text"])).column(0).to_pylist()
    def render(text):
        ids = [tok.get_bos_token_id()] + tok.encode(text)[:T]
        return ids, [0] + [1]*(len(ids)-1)

    class Counted(ConversationPacker):
        produced = 0

        def __next__(self):
            batch = super().__next__()
            Counted.produced += 1
            return batch

    def stream():
        packer = Counted(texts, render, tok.get_bos_token_id(), T+1, B,
                         buffer_size=64, repeat=True, seed=SEED)
        return training_batches(packer, "cuda", include_document_ids=False, track_regions=False)

    os.environ["NANOCHAT_PREFETCH_BATCHES"] = "0"
    source = stream()
    cached = [next(source)[:2] for _ in range(WARM+STEPS)]
    source.close()
    torch.cuda.synchronize()

    def trial(mode):
        torch.manual_seed(SEED)
        random.seed(SEED)
        np.random.seed(SEED)
        cfg = GPTConfig(n_layer=4, n_head=4, n_kv_head=4, n_embd=256, sequence_len=T,
                        vocab_size=tok.get_vocab_size(), compute_dtype="bfloat16")
        with torch.device("cuda"):
            model = GPT(cfg)
        model.init_weights()
        model.configure_attention_backend(torch.device("cuda"), "sdpa")
        opt = mixed_optimizer(model, lr=1e-4)
        os.environ.pop("NANOCHAT_PREFETCH_BATCHES", None)
        if mode == "cap8":
            os.environ["NANOCHAT_PREFETCH_BATCHES"] = "8"
        Counted.produced = 0
        background = None
        losses = []
        try:
            if mode != "off":
                background = stream()
                next(background)  # activate once, never read from the producer while timing
            for i,(x,y) in enumerate(cached):
                if i == WARM:
                    torch.cuda.synchronize()
                    before = Counted.produced
                    cpu = time.process_time()
                    start = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                loss = model(x,y)
                losses.append(loss.detach())
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            cpu = time.process_time()-cpu
            produced = Counted.produced-before
        finally:
            if background is not None:
                background.close()
        values = torch.stack(losses).float().cpu().numpy()
        assert np.isfinite(values).all()
        return dict(mode=mode, step_ms=elapsed*1000/STEPS, tps=B*T*STEPS/elapsed,
                    cpu_s=cpu, background_batches=produced, before=before,
                    loss_sha=hashlib.sha256(values.tobytes()).hexdigest())

    with Path(output).open("x") as f:
        for r,order in enumerate(itertools.permutations(("off","cap8","auto")),1):
            for mode in order:
                row = dict(round=r,**trial(mode))
                print(json.dumps(row), file=f, flush=True)
                print(r,mode,round(row["tps"]),row["background_batches"],row["loss_sha"][:8],flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
