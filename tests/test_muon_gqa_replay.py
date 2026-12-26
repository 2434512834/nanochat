"""Compiled Muon must give the same mixed-shape reductions across process restarts."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from nanochat.gpt import GPT, GPTConfig


def _run(folder, start):
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    cfg = GPTConfig(sequence_len=128, n_layer=2, n_embd=128, n_head=4, n_kv_head=2,
                    vocab_size=1024, compute_dtype="bfloat16", ffn_activation="swiglu")
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device="cuda")
    model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    opt = model.setup_optimizer(matrix_lr=.001, embedding_lr=.003, scalar_lr=.005,
                                unembedding_lr=.001)
    if start:
        saved = torch.load(folder / f"{start}.pt", weights_only=True)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"], require_initialized=True)
        torch.set_rng_state(saved["cpu"])
        torch.cuda.set_rng_state(saved["cuda"])
    for step in range(start + 1, 5 if start == 2 else 101):
        ids = torch.randint(1024, (2, 129), device="cuda")
        opt.zero_grad(set_to_none=True)
        loss = model(ids[:, :-1], ids[:, 1:])
        loss.backward()
        opt.step()
        if step in (2, 3, 4, 50, 51, 53, 100):
            state = dict(model=model.state_dict(), opt=opt.state_dict(), cpu=torch.get_rng_state(),
                         cuda=torch.cuda.get_rng_state(), ids=ids, loss=loss.detach(),
                         grads=[p.grad for p in model.parameters()])
            prefix = "restart-" if start else ""
            torch.save(state, folder / f"{prefix}{step}.pt")
    from torch._dynamo.utils import counters
    assert counters["stats"]["unique_graphs"], "optimizer compilation disabled"


@pytest.mark.skipif(os.getenv("NANOCHAT_TEST_GPU_FOUR") != "1", reason="explicit GPU trajectory opt-in")
def test_compiled_gqa_muon_restart(tmp_path):
    from test_base_four_step_resume import _exact

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]))
    for start in (0, 2, 50):
        subprocess.run([sys.executable, __file__, str(tmp_path), str(start)], cwd=root,
                       check=True, env=env, timeout=300)
    for step in (3, 4, 51, 53, 100):
        a, b = (torch.load(tmp_path / f"{prefix}{step}.pt", map_location="cpu", weights_only=True)
                for prefix in ("", "restart-"))
        assert torch.isfinite(a["loss"])
        _exact(a, b)


if __name__ == "__main__":
    _run(Path(sys.argv[1]), int(sys.argv[2]))

