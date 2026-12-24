"""A learned pointer-generator for autoregressive decoding over a frozen AdvancedGPT."""

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PointerConfig:
    width: int = 32
    local: int = 7
    memory: int = 20
    features: int = 128
    identity: int = 192

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in vars(self).values()):
            raise ValueError("Positive integer dimensions required")


class CausalPointer(nn.Module):
    """Content and local pattern attention. Values are token IDs, including repetitions.

    A fixed random embedding preserves distinctions even for rare tokens. A learned
    salience over the trailing window pools that embedding at each sequence position.
    Independent query/key projections learn which part of a span to read next.
    """

    def __init__(self, vocab, end, config=PointerConfig()):
        super().__init__()
        if not 0 <= end < vocab:
            raise ValueError("Invalid terminator")
        self.end = end
        self.cfg = c = config
        self.embed = nn.Embedding(vocab, c.width)
        self.register_buffer("codes", F.normalize(torch.randn(vocab, c.identity), dim=-1))
        self.register_buffer("recency", 0.37 * torch.arange(1-c.memory,1))
        self.salience = nn.Linear(c.width, 1, bias=False)
        nn.init.zeros_(self.salience.weight)
        self.pattern = nn.Sequential(nn.Linear(c.local*c.width, c.features), nn.SiLU())
        self.query = nn.Linear(c.features, c.features)
        self.key = nn.Linear(c.features, c.features)
        self.signal = nn.Linear(c.features, 8)
        self.route = nn.Linear(c.features + 8, 3)

    def get_device(self):
        return self.codes.device

    def encode(self, tokens, *, previous=None, suffix=None):
        if tokens.ndim != 2 or not tokens.numel() or tokens.dtype != torch.long:
            raise ValueError("Expected a nonempty matrix of token IDs")
        c = self.cfg
        emb = self.embed(tokens)
        windows = F.pad(emb, (0,0,c.local-1,0)).unfold(1,c.local,1)
        h = self.pattern(windows.flatten(-2))
        codes = F.pad(F.embedding(tokens,self.codes),(0,0,c.memory-1,0))
        scores = self.salience(emb).squeeze(-1) * 4
        weights = F.pad(scores,(c.memory-1,0),value=-torch.inf).unfold(1,c.memory,1)
        weights = (weights + self.recency).softmax(-1)
        content = torch.matmul(codes.unfold(1,c.memory,1),weights.unsqueeze(-1)).squeeze(-1)
        content = F.normalize(content, dim=-1)
        q = torch.cat((20 * F.normalize(self.query(h),dim=-1), 16 * content), dim=-1)
        k = torch.cat((F.normalize(self.key(h),dim=-1),content), dim=-1)
        if suffix is not None:
            h,q,k = (x[:,-suffix:] for x in (h,q,k))
        seen = self.signal(h).cummax(dim=1).values
        if previous is not None:
            seen = torch.maximum(seen, previous)
        return q,k,self.route(torch.cat((h,seen),dim=-1)),seen[:,-1:]

    def distribution(self,tokens,encoded,positions,base_logits, *, offset=0):
        """Compute P(next token) for each requested inclusive prefix endpoint."""
        q,k,route,_ = encoded
        b,t = tokens.shape
        if positions.ndim != 2 or positions.size(0)!=b or not positions.numel() or positions.dtype!=torch.long:
            raise ValueError("Expected nonempty batch of query indices")
        if base_logits.shape != (*positions.shape,self.embed.num_embeddings):
            raise ValueError("Base logits shape mismatch")
        local = (positions-offset)[...,None]
        chosen = q.gather(1,local.expand(-1,-1,q.size(-1)))
        gates = route.gather(1,local.expand(-1,-1,3)).softmax(-1)
        scores = chosen @ k.transpose(1,2)
        future = torch.arange(t,device=tokens.device) > positions[...,None]
        attention = scores.masked_fill(future,-torch.inf).softmax(-1)
        probs = base_logits.float().softmax(-1) * gates[..., :1]
        indices = tokens[:,None,:].expand_as(scores)
        probs = probs.scatter_add(-1,indices,attention * gates[...,1:2])
        probs[..., self.end] += gates[...,2]
        return probs

    def forward(self,tokens,positions,base_logits):
        probs = self.distribution(tokens,self.encode(tokens),positions,base_logits)
        return probs.clamp_min(torch.finfo(probs.dtype).tiny).log()


class PointerCache:
    """Own both histories. A partially committed decode must be reset before reuse."""

    def __init__(self, model, batch):
        self.base = model.base.new_cache(batch)
        self.owner = model.owner
        self.cursor = 0
        self.seen = None
        self.shape = (batch,model.config.sequence_len)
        device = model.get_device()
        self.ids = torch.empty(self.shape, device=device,dtype=torch.long)
        c = model.head.cfg
        self.keys = torch.empty((*self.shape,c.features+c.identity),device=device)

    def reset(self):
        self.base.reset()
        self.cursor = 0
        self.seen = None

    def get_pos(self):
        if self.cursor != self.base.get_pos():
            raise ValueError("Inconsistent pointer cache, reset required")
        return self.cursor


class PointerDecoder(nn.Module):
    """Inference-only composition. Train the head separately with causal supervision."""

    def __init__(self,base,head):
        super().__init__()
        if base.config.vocab_size != head.embed.num_embeddings or base.get_device()!=head.get_device():
            raise ValueError("Mismatched parent and pointer")
        self.base,self.head = base,head
        self.recipe,self.config = base.recipe,base.config
        self.owner = object()
        self.eval()

    def train(self,mode=True):
        if mode:
            raise ValueError("Train the pointer head separately")
        return super().train(False)

    def load_state_dict(self,*args,**kwargs):
        self.owner = object()
        return super().load_state_dict(*args,**kwargs)

    def get_device(self):
        return self.base.get_device()

    def new_cache(self,batch=1):
        return PointerCache(self,batch)

    def _cached(self,x,cache,mode):
        if not isinstance(cache,PointerCache) or cache.owner is not self.owner:
            raise ValueError("Foreign pointer cache")
        start = cache.get_pos()
        end = start+x.size(1)
        if end>cache.shape[1] or x.size(0)!=cache.shape[0]:
            raise ValueError("Invalid cache batch or capacity")
        logits = self.base(x,kv_cache=cache.base,logits_mode=mode)
        cache.ids[:,start:end] = x
        c = self.head.cfg
        left = max(0,start+1-max(c.local,c.memory))
        q,k,route,seen = self.head.encode(cache.ids[:,left:end],previous=cache.seen,suffix=x.size(1))
        cache.keys[:,start:end] = k
        result = None
        if mode=="last":
            pos = x.new_full((x.size(0),1),end-1)
            enc = (q,cache.keys[:,:end],route,seen)
            probs = self.head.distribution(cache.ids[:,:end],enc,pos,logits,offset=start)
            result = probs.clamp_min(torch.finfo(probs.dtype).tiny).log()
        cache.seen = seen.clone()
        cache.cursor = end
        return result

    def forward(self,x,targets=None,*,kv_cache=None,logits_mode="last",loss_reduction="sum"):
        if torch.is_grad_enabled() or self.head.training or self.base.training:
            raise ValueError("Evaluation requires eval and no_grad")
        if x.ndim!=2 or not x.numel() or x.dtype!=torch.long or x.device!=self.get_device():
            raise ValueError("Expected nonempty long tokens on model device")
        if targets is not None:
            if kv_cache is not None or loss_reduction!="sum" or logits_mode!="last" or targets.shape!=x.shape:
                raise ValueError("Only uncached summed validation NLL is supported")
            return self._validation(x,targets)
        if kv_cache is not None and logits_mode in ("none","last"):
            return self._cached(x,kv_cache,logits_mode)
        if logits_mode!="last":
            raise ValueError("Expected last or cached none")
        pos = x.new_full((x.size(0),1),x.size(1)-1)
        return self.head(x,pos,self.base(x,logits_mode="last"))

    def _validation(self,x,y):
        hidden = self.base(x,logits_mode="hidden")
        enc = self.head.encode(x)
        total = hidden.new_zeros((),dtype=torch.float64)
        for pos in torch.arange(x.size(1),device=x.device).split(128):
            start = pos.expand(x.size(0),-1)
            base = self.base._project_logits(hidden.index_select(1,pos))
            probs = self.head.distribution(x,enc,start,base)
            observed = y.index_select(1,pos)
            p = probs.gather(-1,observed.masked_fill(observed==-1,0).unsqueeze(-1)).squeeze(-1)
            total -= p.clamp_min(torch.finfo(p.dtype).tiny).log().masked_fill(observed==-1,0).sum(dtype=torch.float64)
        return total
