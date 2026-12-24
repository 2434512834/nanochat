"""Small-batch reference for open-loop rescoring of complete candidate continuations."""
import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def rank(model, prefix, options, *, check=None, bonus=None, length_power=0.0):
    """Each option is a non-empty sequence of continuation IDs. Supply EOS if appropriate.
    check and bonus receive the visible prefix and one candidate; never pass a reference.
    Returns [] if nothing qualifies. Runs fresh uncached forwards, leaving the live cache intact.
    """
    if model.training: raise ValueError("call model.eval() for scoring")
    if not math.isfinite(length_power) or not 0<=length_power<=1:raise ValueError("length_power")
    cfg=model.config
    from nanochat.context_policy import resolve_context_policy
    policy=getattr(model,"context_policy",None) or resolve_context_policy(cfg)
    dev=next(model.parameters()).device
    def as_ids(tokens):
        ids=tuple(tokens)
        if not ids or any(type(t) is not int or not 0<=t<cfg.vocab_size for t in ids):
            raise ValueError("expected real vocabulary IDs")
        return ids
    prefix=as_ids(prefix)
    rows=[]
    seen=set()
    for ids in options:
        candidate=as_ids(ids)
        if candidate in seen:continue
        seen.add(candidate)
        if check is not None and not check(prefix,candidate): continue
        policy.check_request(len(prefix),len(candidate),model=model)
        # Teacher-force this candidate, not an answer key. The causal mask hides its future.
        x=torch.tensor([prefix+candidate[:-1]],device=dev)
        h=model(x,logits_mode="hidden")[0,len(prefix)-1:]
        logits=model._project_logits(h).float()
        y=torch.tensor(candidate,device=dev)
        logp=-float(F.cross_entropy(logits,y,reduction="sum"))
        reward=0. if bonus is None else float(bonus(prefix,candidate))
        score=logp/(len(candidate)**length_power)+reward
        if not math.isfinite(score):raise ValueError("nonfinite score")
        rows.append(dict(ids=candidate,logp=logp,bonus=reward,score=score))
    return sorted(rows,key=lambda r:r["score"],reverse=True)
