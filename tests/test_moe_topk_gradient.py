"""Main-task gradients for a renormalized gate must not update off-route logits."""
import torch

from nanochat.gpt import GPTConfig, MLP
from nanochat.training_routes.experts import SparseExperts


def test_unselected_router_rows_stay_zero_after_adamw():
    cfg = GPTConfig(n_layer=1, n_head=1, n_kv_head=1, n_embd=32, experts=3,
                    expert_top_k=2, expert_hidden_dim=32, ffn_activation="relu2")
    layer = SparseExperts(cfg, MLP)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0] = torch.tensor([2., 1., 0.])
        for j, expert in enumerate(layer.experts):
            expert.c_fc.weight.copy_(torch.eye(32))
            expert.c_proj.weight.copy_((j + 1) * torch.eye(32))

    opt = torch.optim.AdamW(layer.parameters(), lr=1e-3, weight_decay=0)
    x = torch.ones(1, 1, 32)
    loss = layer(x).sum()
    loss.backward()
    weight = layer.router.weight
    before = weight.detach().clone()
    opt.step()

    # The conditional two-way softmax is independent of the third logit.
    # Even tiny residual gradients here get amplified by AdamW.
    assert weight.grad[:2].abs().min() > 0
    assert not torch.equal(weight[:2], before[:2])
    assert torch.equal(weight[2], before[2])
    assert weight.grad[2].count_nonzero() == 0
    assert opt.state[weight]["exp_avg"][2].count_nonzero() == 0
    assert opt.state[weight]["exp_avg_sq"][2].count_nonzero() == 0

