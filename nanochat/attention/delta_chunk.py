"""Block-parallel gated delta rule for multi-token training and prefill."""
import torch
import torch.nn.functional as F


def normalize_key(value, additive_eps=False):
    if additive_eps:
        return value * torch.rsqrt(value.square().sum(dim=-1, keepdim=True) + 1e-6)
    return F.normalize(value, dim=-1)


def chunk_delta(raw, log_decay, beta, state, history, keep, taps, additive_eps=False, *, state_only=False):
    b, t, updates, heads = beta.shape
    dim = state.size(-1)
    # Apply the same four convolution taps to all tokens, excluding earlier documents.
    frames = torch.cat((history, raw), dim=1)
    windows = frames.unfold(1, 4, 1)
    if keep is not None:
        segments = F.pad((~keep).long().cumsum(1), (3, 0))
        valid = segments.unfold(1, 4, 1) == segments[:, 3:, None]
        windows = windows * valid.unsqueeze(2)
    filtered = F.silu((windows * taps.to(raw.dtype)).sum(-1))
    history = windows[:, -1, :, 1:].transpose(1, 2).contiguous()
    # GDP has multiple writes at each position and reads after the last write.
    features = filtered.float().view(b, t, 1 + 2 * updates, heads, dim)
    q = None if state_only else normalize_key(features[:, :, 0], additive_eps) * dim ** -0.5
    k = normalize_key(features[:, :, 1::2], additive_eps)
    v = features[:, :, 2::2]
    width = 16 if updates > 1 or log_decay.size(-1) > 1 else 32
    # Process a short final block without introducing synthetic recurrent updates.
    split = t // width * width
    outputs = []
    for start, end, size in ((0, split, width), (split, t, t - split)):
        if start == end:
            continue
        sl = slice(start, end)
        out, state = _blocks(None if state_only else q[:, sl], k[:, sl], v[:, sl], beta[:, sl], log_decay[:, sl],
                             state, None if keep is None else keep[:, sl], size)
        if not state_only:
            outputs.append(out)
    if state_only:
        return None, state, history
    return (outputs[0] if len(outputs) == 1 else torch.cat(outputs, 1)), state, history


def _blocks(q, k, v, beta, log_decay, state, keep, size):
    b, t, updates, h, d = k.shape
    n = t // size
    m = size * updates

    def pack(x):
        return x.reshape(b, n, m, h, -1).transpose(2, 3)

    k, v, beta = pack(k), pack(v), pack(beta)
    if q is not None:
        q = q.reshape(b, n, size, h, d).transpose(2, 3)
    # Cumulative log decay gives the weight from write j to read i.
    # All writes at the same token share a single decay.
    # Smaller factors already underflow in FP32. Bound extreme forget rates
    # before the prefix sum to avoid inf-inf and loss of later deltas.
    acc = log_decay.float().clamp(min=-104., max=0.).reshape(b, n, size, h, -1).transpose(2, 3).cumsum(-2)
    diff = acc.unsqueeze(-2) - acc.unsqueeze(-3)
    past = torch.ones(size, size, dtype=torch.bool, device=k.device).tril()
    if keep is not None:
        seg = (~keep).reshape(b, n, 1, size).long().cumsum(-1)
        past = past & (seg.unsqueeze(-1) == seg.unsqueeze(-2))
        acc = acc.masked_fill(seg.unsqueeze(-1) != 0, -torch.inf)
    weights = diff.masked_fill(~past.unsqueeze(-1), -torch.inf).exp()
    prefix = acc.exp()

    def per_write(x, axis):
        return x if updates == 1 else x.repeat_interleave(updates, axis)

    grad = torch.is_grad_enabled()
    if updates > 1 and not grad and weights.size(-1) == 1:
        # GDP shares a decay across the writes of each token. Broadcast over
        # those axes instead of expanding a size x size matrix to m x m.
        keys = k.unflatten(-2, (size, updates))
        last_keys = (keys * weights[..., -1, :, None, :]).flatten(-3, -2)
        incoming = (keys * prefix.unsqueeze(-2)).flatten(-3, -2)
        scale = weights.squeeze(-1)
        gram = (k @ k.transpose(-1, -2)).view(b, n, h, size, updates, size, updates)
        kk = (gram * scale[..., :, None, :, None]).view(b, n, h, m, m)
        del gram
        if q is not None:
            qk = (q @ k.transpose(-1, -2)).view(b, n, h, size, size, updates)
            qk = (qk * scale.unsqueeze(-1)).view(b, n, h, size, m)
        del scale
    else:
        # Keep the original repeat_interleave reduction order in backward.
        last_keys = k * per_write(weights[..., -1, :, :], -2)
        incoming = k * per_write(prefix, -2)
        if weights.size(-1) == 1:
            scaled = per_write(weights.squeeze(-1), -1)
            kk = (k @ k.transpose(-1, -2)) * per_write(scaled, -2)
            if q is not None:
                qk = (q @ k.transpose(-1, -2)) * scaled
        else:
            # KDA decays key channels independently.
            weighted = weights * k.unsqueeze(-3)
            kk = (weighted * k.unsqueeze(-2)).sum(-1)
            if q is not None:
                qk = (weighted * q.unsqueeze(-2)).sum(-1)

    # Delta_i depends only on earlier writes. Solve all blocks at once for
    # Delta = U - W @ incoming_state, then carry one state per block.
    lower = (beta * kk).tril(-1)
    rhs = beta * torch.cat((v, incoming), -1)
    u, w = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True).chunk(2, -1)
    if q is not None:
        reads = q * prefix
    outputs = []
    # Unbind once in inference. In backward, unbind would change the order
    # in which gradients from successive blocks accumulate into prefix.
    if grad:
        blocks = ((u[:, i], w[:, i], prefix[:, i, :, -1, :, None], last_keys[:, i].transpose(-1, -2))
                  for i in range(n))
    else:
        # Release the solve workspace before packing matrices for the carry loop.
        del lower, rhs, kk, incoming, diff, weights

        def matrices(x):
            # Matmul flattens B and H. A block between them prevents a
            # view for B,H > 1, forcing a copy at every recurrent step.
            if x.is_cuda and b > 1 and h > 1 and n > 1 and t <= 256:
                return x.movedim(1, 0).contiguous().unbind(0)
            return x.unbind(1)

        if q is not None:
            reads, qk = matrices(reads), matrices(qk)
        blocks = zip(u.unbind(1), matrices(w), prefix[:, :, :, -1, :, None].unbind(1),
                     matrices(last_keys.transpose(-1, -2)))
    for i, (ui, wi, carry, write) in enumerate(blocks):
        delta = ui - wi @ state
        if q is not None:
            if grad:
                outputs.append(reads[:, i] @ state + qk[:, i] @ delta)
            else:
                outputs.append(reads[i] @ state + qk[i] @ delta)
        state = carry * state + write @ delta
    if q is None:
        return None, state
    return torch.stack(outputs, 1).transpose(2, 3).reshape(b, t, h, d), state
