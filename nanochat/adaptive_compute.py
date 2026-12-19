"""Early exit per batch row for stateless refinement steps."""
import torch


@torch.no_grad()
def adaptive_refine(x, step, confidence, max_steps=4, threshold=0.9):
    """Return refined states and iteration counts. Callbacks see active rows only."""
    if max_steps < 1 or not 0 <= threshold <= 1:
        raise ValueError("Invalid step budget or confidence threshold")
    out = x.clone()
    active = torch.arange(len(x), device=x.device)
    counts = torch.zeros_like(active)
    for _ in range(max_steps):
        if not active.numel():
            break
        updated = step(out[active])
        out[active] = updated
        counts[active] += 1
        scores = confidence(updated)
        if scores.shape != active.shape:
            raise ValueError("Expected one confidence per active row")
        active = active[~(scores >= threshold)]
    return out, counts
