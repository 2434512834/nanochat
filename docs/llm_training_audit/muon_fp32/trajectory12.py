"""Small CUDA trajectory check. Run from the repository root with PYTHONPATH=."""
import copy
import json

import torch
from docs.llm_training_audit.local_2771ac1.replay import build, step


def check(left, right):
    torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)


def main():
    torch.manual_seed(42)
    base, reference = build()
    other = copy.deepcopy(base)
    chunked = other.setup_optimizer()
    chunked.set_gradient_policy(.1)
    chunked.muon_update_chunk = 2
    for index in range(12):
        rng = torch.cuda.get_rng_state()
        expected, gradients = step(base, reference)
        torch.cuda.set_rng_state(rng)
        actual, compared = step(other, chunked)
        check(actual, expected)
        check(gradients, compared)
        check(base.state_dict(), other.state_dict())
        a, b = reference.state_dict(), chunked.state_dict()
        assert a.pop("param_groups") == b.pop("param_groups")
        check(a, b)
        diff = max((x - y).abs().max().item()
                   for x, y in zip(base.parameters(), other.parameters(), strict=True))
        print(json.dumps(dict(step=index+1, max_param_gap=diff, **actual)), flush=True)
        if index == 5:
            # Rebuild only the chunked arm from its own state.
            saved = copy.deepcopy(chunked.state_dict())
            chunked = other.setup_optimizer()
            chunked.load_state_dict(saved, require_initialized=True)
            chunked.set_gradient_policy(.1)
            chunked.muon_update_chunk = 2


if __name__ == "__main__":
    main()
