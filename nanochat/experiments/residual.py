"""Depth mixing operates independently at each sequence position."""
import torch
from dataclasses import asdict
from hashlib import sha256
import torch.nn.functional as F
from torch import nn


@torch.no_grad()
def verify_shared_initialization(reference, candidate, *, seed, align=False):
    """Check optionally aligned shared tensors before constructing an optimizer."""
    if type(seed) is not int or seed < 0 or type(align) is not bool:
        raise ValueError("A nonnegative integer seed and explicit alignment flag are required")
    layouts = [asdict(model.config) for model in (reference, candidate)]
    for layout in layouts:
        for key in ("residual_mode", "residual_streams", "residual_span", "gated_residual"):
            layout.pop(key, None)
    if layouts[0] != layouts[1]:
        raise ValueError("Shared initialization alignment requires compatible non-residual configurations")
    original, proposed = dict(reference.named_parameters()), dict(candidate.named_parameters())
    shared, unmatched = {}, []

    def digest(tensor):
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        return sha256(raw.numpy().tobytes()).hexdigest()

    for name in sorted(original.keys() | proposed.keys()):
        left, right = original.get(name), proposed.get(name)
        if (left is None or right is None or left.shape != right.shape or left.dtype != right.dtype
                or ".mixer." in name or name.startswith("stream_readout.")):
            unmatched.append(name)
            continue
        if align:
            right.copy_(left)
        shared[name] = {"reference_sha256": digest(left), "candidate_sha256": digest(right)}
    if align:
        candidate._revision.invalidate()
    return dict(seed=seed, aligned=align, shared=shared, unmatched=unmatched,
                differing=[name for name, ids in shared.items()
                           if ids["reference_sha256"] != ids["candidate_sha256"]])


class DepthMixer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.mode = config.residual_mode
        width = config.n_embd
        if self.mode == "attention-gated":
            self.write_gate = nn.Parameter(torch.empty(1, width))
        if self.mode in ("attention", "attention-gated") and index:
            self.query = nn.Parameter(torch.empty(1, width))
        elif self.mode == "learned":
            self.gate = nn.Parameter(torch.empty(width, width))
        elif self.mode == "streams":
            self.read = nn.Parameter(torch.empty(config.residual_streams, width))
            self.write = nn.Parameter(torch.empty(config.residual_streams, width))

    def reset_parameters(self):
        for p in self.parameters():
            nn.init.normal_(p, std=p.size(-1)**-0.5)

    def extra_matmul_params(self):
        # Linear replacements are already counted by ModelStats.
        if self.mode == "learned" and isinstance(self.gate, nn.Parameter):
            return self.gate.numel()
        return 0

    def combine(self, x, history):
        if self.mode in ("attention", "attention-gated"):
            history.append(x)
            if len(history) == 1:
                return x
            values = torch.stack(history, dim=-2)
            keys = F.rms_norm(values.float(), (x.size(-1),), eps=1e-6)
            scores = F.linear(keys, self.query.float())
            return (scores.float().softmax(-2) * values.float()).sum(-2).to(x.dtype)
        if self.mode == "streams":
            if not history:
                history.append(x.unsqueeze(-2).expand(*x.shape[:-1], self.read.size(0), x.size(-1)))
            else:
                # Preserve the layer's X0 and residual gains in every stream.
                streams = history[0]
                history[0] = streams + (x - streams.mean(-2)).unsqueeze(-2)
            weights = self.read.float().softmax(0).to(x.dtype)
            return (history[0] * weights).sum(-2)
        return x

    def forward(self, x, output):
        """Learned residual update, exposing the applied gain to probe hooks."""
        gain = 2 * F.linear(F.rms_norm(x, (x.size(-1),), eps=1e-6), self.gate.to(x.dtype)).float().sigmoid()
        gain = gain.to(x.dtype)
        return x + gain * (output - x), gain

    def update(self, x, output, history):
        if self.mode == "attention-gated":
            # Per-channel write gain around one, independent of history selection.
            normalized = F.rms_norm(x.float(), (x.size(-1),), eps=1e-6)
            gain = 2 * (normalized * self.write_gate.float()).sigmoid()
            return x + gain.to(x.dtype) * (output - x)
        if self.mode == "learned":
            mixed, _ = self(x, output)
            return mixed
        if self.mode == "streams":
            gain = (2 * self.write.float().sigmoid()).to(x.dtype)
            history[0] = history[0] + gain * (output - x).unsqueeze(-2)
            return history[0].mean(-2)
        return output


def cross_layer(x, start, gated=False):
    if gated:
        # Content-dependent, normalized interpolation over residual spans.
        gate = (x.float() * start.float()).mean(-1, keepdim=True).sigmoid().to(x.dtype)
        return start.lerp(x, gate)
    return (x + start) * (2**-0.5)


class ResidualPath:
    """One forward's cross-layer state. Never shared between batches or KV requests."""

    def __init__(self, config):
        self.span = config.residual_span
        self.gated = config.gated_residual
        self.history = []

    def read(self, block, i, original, mixed):
        if self.span:
            if i % self.span == 0:
                self.start = original
            return mixed
        self.start = block.mixer.combine(mixed, self.history)
        return self.start

    def write(self, block, i, output):
        if not self.span:
            return block.mixer.update(self.start, output, self.history)
        if (i + 1) % self.span == 0:
            return cross_layer(output, self.start, self.gated)
        return output
