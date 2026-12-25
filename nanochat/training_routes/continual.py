"""Opt-in domain replay and per-optimizer-step regression guard."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
import random

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .admission import SplitGuard, parse_training_row
from .decay import scaled_lr
from .encoding import encode_row


def files(path):
    path = Path(path).resolve()
    cfg = parse_training_row(path.read_bytes())
    yield from _domain_files(path, cfg)


def _domain_files(path, cfg):
    domains = cfg["domains"]
    if not isinstance(domains,dict) or not domains:
        raise ValueError("Expected nonempty continual domains")
    for name, policy in sorted(domains.items()):
        if not name.strip():
            raise ValueError("Empty replay domain")
        for split in ("validation","train"):
            yield name, split, (path.parent / policy[split]).resolve()


def register(guard, row, held, *, session_isolation=False):
    mode = "cpt" if "text" in row else "dpo"
    SplitGuard(mode, held_out=guard, include_documents=True, session_isolation=session_isolation).check(row, held)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def bounded(x, lo, hi):
    if type(x) not in (int,float) or not math.isfinite(x) or not lo <= x <= hi:
        raise ValueError(f"Expected finite number in [{lo}, {hi}]")
    return x


def prediction(model, pair):
    ids, labels = pair
    device = model.get_device()
    if torch.is_tensor(ids):
        x, y = ids, labels.squeeze(0)
    else:
        x = torch.tensor([ids], device=device)
        y = torch.tensor(labels, device=device)
    active = y != -100
    return model(x)[0][active].float(), y[active]


@contextmanager
def evaluating(model):
    training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(training)


def create(path, model, tokenizer, stage, parent=None, resume=None, held_out=None):
    if not path:
        if resume and resume.get("continual"):
            raise ValueError("Resume requires the original --continual-config")
        return None
    return Continual(path, model, tokenizer, stage, parent or {}, resume, held_out)


class Continual:
    def __init__(self, path, model, tokenizer, stage, parent, resume, held_out):
        from nanochat.checkpoint_manager import build_model, tokenizer_sha256
        self.model, self.stage = model, stage
        cfg = parse_training_row(Path(path).read_bytes())
        self.domains = cfg["domains"]
        self.coverage = cfg.get("coverage_window", 0)
        if type(self.coverage) is not int or (self.coverage and self.coverage < len(self.domains)):
            raise ValueError("coverage_window must be zero or at least the domain count")
        self.minimum = bounded(cfg.get("min_ratio",.1),0,.95)
        self.maximum = bounded(cfg.get("max_ratio",.4),self.minimum,.95)
        self.retries = cfg.get("retries",2)
        self.decay = bounded(cfg.get("retry_factor",.5),.01,.99)
        self.temp = bounded(cfg.get("temperature",2.),.1,100)
        self.kd = bounded(cfg.get("kd_weight",0.),0,1)
        self.seed = cfg.get("seed",42)
        if type(self.retries) is not int or not 0 <= self.retries <= 10 or type(self.seed) is not int:
            raise ValueError("Invalid continual retry count or seed")
        saved = (resume or {}).get("continual")
        if resume is not None and not saved:
            raise ValueError("Cannot introduce continual training on exact resume")
        previous = saved or parent.get("continual",{})
        self.history = deepcopy(previous.get("history",[]))
        self.best = deepcopy(previous.get("best",{}))
        self.updates = saved["updates"] if saved else 0
        self.ratio = saved["ratio"] if saved else self.minimum
        self.recoveries = saved["recoveries"] if saved else 0
        self.train, self.dev, held = {}, {}, set() if held_out is None else held_out
        self.contract = dict(config=cfg,tokenizer=tokenizer_sha256(tokenizer),files={})
        if previous and previous["contract"]["tokenizer"] != self.contract["tokenizer"]:
            raise ValueError("Cannot compare continual metrics across different tokenizers")
        bindings = self.contract["files"]
        for name, split, file in sorted(_domain_files(Path(path).resolve(), cfg),key=lambda item:item[1]!="validation"):
            raw = file.read_bytes()
            bindings.setdefault(name,{})[split] = dict(path=str(file),sha256=digest(raw))
            pairs = []
            for line in raw.splitlines():
                if not line.strip():
                    continue
                row = parse_training_row(line)
                if row.get("split",split) != split or "messages" in row:
                    raise ValueError("Invalid continual split or format")
                register(held,row,split=="validation")
                mode = "cpt" if "text" in row else "distill"
                if mode == "distill":
                    row = dict(row,teacher="continual")
                items = list(encode_row(row,mode,tokenizer,model.config.sequence_len))
                if len(items) != 1:
                    raise ValueError("Split continual documents to fit the shortest stage context")
                pairs.append(items[0][0])
            if not pairs:
                raise ValueError(f"Empty continual dataset {file}")
            (self.train if split=="train" else self.dev)[name] = pairs
        for name, policy in self.domains.items():
            bounded(policy.get("max_drop",.05),0,1)
            bounded(policy.get("max_loss_increase",.1),0,1e6)
            bounded(policy.get("weight",1.),1e-8,1e6)
            if name in self.best and self.best[name]["sha256"] != bindings[name]["validation"]["sha256"]:
                raise ValueError(f"Changed benchmark for {name}. Use a distinct domain name")
        if set(self.best)-set(self.domains):
            raise ValueError("Continual plan dropped previously protected domains")
        self.teacher = None
        if cfg.get("teacher","source") == "source" and stage == "base":
            # A new base model has no predecessor.
            self.kd = 0.
        if stage == "indexer":
            self.kd = 0.  # Uses the dense attention teacher on replay documents.
        if self.kd:
            source = cfg.get("teacher","source")
            if source == "source":
                source = saved["contract"]["teacher"] if saved else dict(
                    dir=parent.get("checkpoint_dir"),step=parent.get("step"))
            if not source.get("dir"):
                raise ValueError("Fresh base training needs an explicit teacher for KD")
            device = model.get_device()
            with torch.random.fork_rng(devices=[device] if device.type=="cuda" else []):
                teacher, tok, meta = build_model(Path(source["dir"]),source["step"],device,"eval",
                                                 attention_backend="sdpa")
            if tokenizer_sha256(tok) != self.contract["tokenizer"] or not meta.get("checkpoint_id"):
                raise ValueError("Continual teacher must have a bound matching tokenizer and ID")
            if any(len(x)>teacher.context_policy.runtime_max_len for pairs in self.train.values() for x,_ in pairs):
                raise ValueError("Replay exceeds teacher context")
            self.teacher = teacher.requires_grad_(False)
            self.contract["teacher"] = dict(dir=str(Path(source["dir"]).resolve()),step=source["step"],
                                            checkpoint_id=meta["checkpoint_id"])
        if saved and saved["contract"] != self.contract:
            raise ValueError("Continual config, data or teacher changed on resume")
        if dist.is_initialized():
            contracts = [None]*dist.get_world_size()
            dist.all_gather_object(contracts,self.contract)
            if any(x != self.contract for x in contracts):
                raise ValueError("Continual inputs differ across ranks")
        from nanochat.stage_prefetch import Transfer
        self.transfer = Transfer(self.model.get_device())
        self.current = self.evaluate()
        failures, _ = self.compare(self.current)
        if failures:
            raise ValueError(f"Initial model already violates retained capabilities: {failures}")
        if not saved:
            self.history.append(dict(stage=stage,start=self.current,parent=parent.get("checkpoint_id")))
            self.record(self.current)
        self.pressure = self.compare(self.current)[1]
        if not saved:
            self.ratio = self.minimum+(self.maximum-self.minimum)*max(self.pressure.values())

    @torch.no_grad()
    def evaluate(self):
        metrics = {}
        with evaluating(self.model):
            for name,pairs in self.dev.items():
                total = hits = count = 0
                for pair in pairs:
                    logits, labels = prediction(self.model,pair)
                    total += F.cross_entropy(logits,labels,reduction="sum").item()
                    hits += int(logits.argmax(-1).eq(labels).all())
                    count += labels.numel()
                metrics[name] = dict(loss=total/count,accuracy=hits/len(pairs))
        return metrics

    def compare(self, metrics):
        failures, pressure = [], {}
        for name,m in metrics.items():
            p = self.domains[name]
            anchor = self.best.get(name,m)
            drops = [(anchor["accuracy"]-m["accuracy"],p.get("max_drop",.05)),
                     (m["loss"]-anchor["loss"],p.get("max_loss_increase",.1))]
            if not all(map(math.isfinite,m.values())) or any(x>limit+1e-9 for x,limit in drops):
                failures.append(name)
            pressure[name] = min(1.,max(0.,*(x/max(limit,1e-9) for x,limit in drops)))
        return failures,pressure

    def record(self, metrics):
        for name,m in metrics.items():
            anchor = self.best.setdefault(name,dict(m,sha256=self.contract["files"][name]["validation"]["sha256"]))
            for field,op in (("loss",min),("accuracy",max)):
                if field+"_stage" not in anchor or op(m[field],anchor[field]) != anchor[field]:
                    anchor[field] = m[field]
                    anchor[field+"_stage"] = self.stage
                    anchor[field+"_stage_number"] = len(self.history)
                    anchor[field+"_update"] = self.updates
        self.current = metrics

    def metadata(self):
        history = deepcopy(self.history)
        history[-1].update(end=self.current,updates=self.updates,recoveries=self.recoveries)
        return dict(continual=dict(contract=self.contract,history=history,best=self.best,updates=self.updates,
                                   ratio=self.ratio,recoveries=self.recoveries))

    def sample(self):
        rng = random.Random(self.seed+self.updates)
        names = sorted(self.train)
        weights = [self.domains[n].get("weight",1.)*(1+3*self.pressure[n]) for n in names]
        # One reserved sample per domain per window. Other slots remain adaptive.
        # The update number reconstructs the same order after rollback or resume.
        if self.coverage and self.updates % self.coverage < len(names):
            cycle, offset = divmod(self.updates, self.coverage)
            random.Random(self.seed + cycle).shuffle(names)
            name = names[offset]
        else:
            name = rng.choices(names,weights=weights,k=1)[0]
        pair = rng.choice(self.train[name])
        return name,pair

    def mix(self, *, scaler=None, divisor=1):
        from nanochat.stage_prefetch import pair_tensors
        name, pair = self.sample()
        pair = self.transfer.stage(pair_tensors([pair])[0])
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.mul_(1-self.ratio)
        logits, labels = prediction(self.model,pair)
        ce = F.cross_entropy(logits,labels)
        loss = ce
        if self.teacher is not None:
            with torch.no_grad():
                old,_ = prediction(self.teacher,pair)
            kd = F.kl_div(F.log_softmax(logits/self.temp,-1),F.softmax(old/self.temp,-1),
                          reduction="batchmean") * self.temp**2
            loss = (1-self.kd)*ce + self.kd*kd
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite continual replay loss")
        self.last = dict(domain=name,ratio=self.ratio,loss=loss.item())
        loss = loss*(self.ratio/divisor)
        (scaler.scale(loss) if scaler is not None else loss).backward()

    def step(self, optimizer, scaler=None, extra=None):
        from .experts import SparseExperts, finish_routing
        layers = [m for m in self.model.modules() if isinstance(m,SparseExperts)]
        params = list(self.model.parameters())
        rates = [g["lr"] for g in optimizer.param_groups]
        for rate in rates:
            if rate and self.decay**self.retries == 0:
                raise ValueError("Retry learning rate underflows to zero")
            scaled_lr(rate, self.decay**self.retries)
        # Serialize independent copies, including optimizer moments and local pre-reduction gradients.
        backup = io.BytesIO()
        torch.save((self.model.state_dict(),optimizer.state_dict(),[p.grad for p in params],
                    [m.pending_counts for m in layers],getattr(optimizer,"masters",[])),backup)
        for attempt in range(self.retries+1):
            for group,lr in zip(optimizer.param_groups,rates):
                group["lr"] = lr*self.decay**attempt
            if scaler is not None and not attempt:
                scaler.step(optimizer)
            else:
                optimizer.step()
            if layers:
                finish_routing(self.model)
            metrics = self.evaluate()
            failures, pressure = self.compare(metrics)
            if extra:
                failures += extra()
            if dist.is_initialized():
                bad = torch.tensor(bool(failures),device=self.model.get_device(),dtype=torch.int32)
                dist.all_reduce(bad,op=dist.ReduceOp.MAX)
                if bad.item() and not failures:
                    failures.append("remote rank")
            if not failures:
                self.updates += 1
                self.recoveries += attempt
                self.record(metrics)
                self.pressure = pressure
                risk = max(pressure.values())
                self.ratio = self.maximum if attempt else self.minimum+(self.maximum-self.minimum)*risk
                print(json.dumps(dict(continual_update=self.updates,retries=attempt,metrics=metrics,
                                      replay=self.last,next_ratio=self.ratio)),flush=True)
                return
            backup.seek(0)
            weights,state,grads,pending,masters = torch.load(backup,weights_only=True)
            self.model.load_state_dict(weights)
            optimizer.load_state_dict(state)
            for master,value in zip(getattr(optimizer,"masters",[]),masters):
                master.data.copy_(value)
            for p,grad in zip(params,grads):
                p.grad = grad
            for layer,value in zip(layers,pending):
                layer.pending_counts = value
            print(json.dumps(dict(continual_rollback=failures,attempt=attempt+1)),flush=True)
        raise RuntimeError("Continual retry limit exceeded. Restored last accepted weights and optimizer")
