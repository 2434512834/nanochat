"""Independent small-batch optimizer sensitivity test. No promotion or checkpoint writes."""
from pathlib import Path
import json
import sys
import torch
from torch.nn import functional as F

from nanochat.checkpoint_manager import build_model
from nanochat.common import resolve_precision_policy
from overfit import DEVICE, encode, examples, padded, evaluate


def probe(source, step, backbone_lr, head_lr, steps, n):
    torch.manual_seed(42)
    m, t, meta = build_model(source, step, DEVICE, "train", attention_backend="sdpa",
                             precision_policy=resolve_precision_policy(DEVICE, "float32"),
                             allow_precision_change=True)
    records = [encode(t, row) for row in examples("copy", n)]
    x = padded([r[0] for r in records], t.get_bos_token_id())
    y = padded([r[1] for r in records], -100)
    pos = torch.tensor([len(r[2])-1 for r in records], device=DEVICE)
    index = torch.arange(n, device=DEVICE)
    opt = torch.optim.AdamW([
        dict(params=[p for k,p in m.named_parameters() if not k.startswith("lm_head.")], lr=backbone_lr),
        dict(params=m.lm_head.parameters(), lr=head_lr),
    ], fused=True)
    trace = []
    for i in range(steps+1):
        m.train()
        opt.zero_grad(set_to_none=True)
        logits = m(x)
        loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        if i in (0, 8, 32, 64, 128, 256, steps):
            with torch.no_grad():
                hidden = m(x, logits_mode="hidden")[index, pos].float()
                normal = F.normalize(hidden, dim=1)
                similarity = (normal @ normal.T).triu(1).sum().item()/(n*(n-1)/2)
                first = logits[index, pos].float()
                top = first.argmax(-1)
                names, norms = zip(*[(k, p.grad.norm()) for k,p in m.named_parameters() if p.grad is not None])
                peak = int(torch.stack(norms).argmax())
                trace.append(dict(step=i, loss=loss.item(), grad_norm=norm.item(),
                                  top_gradient=names[peak], top_fraction=float(norms[peak])/min(norm.item(), 1.),
                                  mean_pair_cos=similarity, first_distinct=top.unique().numel(),
                                  first_correct=int((top == y[index, pos]).sum()),
                                  p_end=first.softmax(-1)[:,t.encode_special("<|assistant_end|>")].mean().item()))
        if i < steps:
            opt.step()
    return dict(uid=meta["checkpoint_id"], train=evaluate(m,t,records),
                validation=evaluate(m,t,[encode(t,r) for r in examples("copy",12,True)]),
                steps=steps, backbone_lr=backbone_lr, head_lr=head_lr, trace=trace)


if __name__ == "__main__":
    base, folder, out = map(Path, sys.argv[1:])
    with out.open("x") as f:
        for parent, step in ((folder/"sft1",800), (folder/"sft2",3000)):
            print(json.dumps(probe(parent,step,0.,0.,0,8)), file=f, flush=True)
        for backbone in (4e-4, 1e-4, 3e-5, 1e-5, 3e-6):
            row = probe(base,20,backbone,4e-4,256,8)
            print(json.dumps(row,allow_nan=False), file=f, flush=True)
            print(backbone, row["train"]["correct"],row["trace"][-1],flush=True)

