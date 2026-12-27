"""Reproduce unfreezing a parameter after Inductor compiled its frozen graph.

Run explicitly with pytest on this file. The native Linear control distinguishes
a compiler-wide problem from a regression specific to the BF16 output head.
"""
import pytest
import torch

from nanochat.attention.dense import Linear


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False),
                    reason="requires native CUDA BF16")
@pytest.mark.parametrize("implementation", ["torch", "nanochat"])
@pytest.mark.parametrize("execution", ["eager", "rebuild-compiled", "reuse-compiled"])
def test_unfreeze_restores_weight_gradient_and_update(implementation, execution):
    with torch.random.fork_rng():
        torch.manual_seed(77)
        if implementation == "torch":
            head = torch.nn.Linear(32, 64, bias=False, device="cuda", dtype=torch.bfloat16)
        else:
            head = Linear(32, 64, bias=False, device="cuda")
            head.fp32_backward = True
        head.requires_grad_(False)
        x = torch.randn(8, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        forward = head
        if execution != "eager":
            forward = torch.compile(head, fullgraph=True, dynamic=False)
            assert forward is not head, "This diagnostic requires torch.compile to be enabled"
        forward(x).float().sum().backward()
        assert head.weight.grad is None and x.grad is not None and x.grad.count_nonzero()

        # The input shape and requires_grad stay fixed. Only the parameter changes.
        head.requires_grad_(True)
        if execution == "rebuild-compiled":
            # This isolated control deliberately discards the graph captured
            # for the frozen parameter before compiling the trainable phase.
            torch.compiler.reset()
            forward = torch.compile(head, fullgraph=True, dynamic=False)
        optimizer = torch.optim.SGD(head.parameters(), lr=0.01)
        before = head.weight.detach().clone()
        x.grad = None
        forward(x).float().sum().backward()
        assert x.grad is not None and x.grad.isfinite().all()
        optimizer.step()
        assert head.weight.grad is not None, "The unfrozen weight still has no gradient"
        expected = x.detach().float().sum(0).expand_as(head.weight)
        torch.testing.assert_close(head.weight.grad.float(), expected, rtol=0.005, atol=0)
        assert not torch.equal(head.weight, before)
