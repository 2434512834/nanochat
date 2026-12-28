"""Local CUDA drift check for the default, unchunked optimizer."""
import json
import tempfile
from pathlib import Path

import torch
from nanochat.gpt import GPT, GPTConfig


def build():
    model = GPT(GPTConfig(n_layer=3, n_embd=64, n_head=4, n_kv_head=4,
                          sequence_len=32, dsa_top_k=8, ffn_activation="swiglu",
                          vocab_size=128, compute_dtype="float32")).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    opt = model.setup_optimizer()
    assert opt.muon_update_chunk == 0
    opt.set_gradient_policy(.1)
    return model, opt


def step(model, opt):
    x = torch.randint(128, (2, 33), device="cuda")
    targets = x[:, 1:].clone()
    targets[:, 15::16] = -1
    docs = torch.arange(32, device="cuda").expand_as(targets) // 16
    opt.zero_grad(set_to_none=True)
    logits = model(x[:, :-1], document_ids=docs)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-1)
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [p.grad.clone() for p in model.parameters()]
    before = [p.detach().clone() for p in model.parameters()]
    norm = torch.stack([g.norm() for g in gradients]).norm()
    opt.step()
    delta = torch.stack([(a - b.detach()).norm() for a, b in zip(before, model.parameters(), strict=True)]).norm()
    assert 0 < norm.item() < float("inf") and 0 < delta.item() < float("inf")
    return dict(loss=loss.item(), grad_norm=norm.item(), update_norm=delta.item()), gradients


def main():
    torch.manual_seed(42)
    model, opt = build()
    records = [step(model, opt)[0] for _ in range(2)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tiny.pt"
        torch.save((model.state_dict(), opt.state_dict(), torch.cuda.get_rng_state(), torch.get_rng_state()), path)
        expected = step(model, opt)
        other, resumed = build()
        weights, state, gpu, cpu = torch.load(path, weights_only=True)
        other.load_state_dict(weights)
        resumed.load_state_dict(state, require_initialized=True)
        torch.cuda.set_rng_state(gpu)
        torch.set_rng_state(cpu)
        actual = step(other, resumed)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(other.state_dict(), model.state_dict(), rtol=0, atol=0)
        left, right = resumed.state_dict(), opt.state_dict()
        assert left.pop("param_groups") == right.pop("param_groups")
        torch.testing.assert_close(left, right, rtol=0, atol=0)
        print(json.dumps(dict(steps=records+[actual[0]], resumed_step_3="exact", chunk=0)))


if __name__ == "__main__":
    main()
