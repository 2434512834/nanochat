"""Task-normalized SFT with fixed-capacity update windows and native checkpoints."""

from collections import Counter
from contextlib import nullcontext
import json
import math
import os
import random
import time

import numpy as np
import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
import torch.distributed as dist
from filelock import FileLock, Timeout
from torch.nn.parallel import DistributedDataParallel

from experiments.instruction_comparison.data import read_split, sha, triple
from nanochat.chat_protocol import chat_protocol_record
from nanochat.checkpoint_manager import build_model, load_optimizer_checkpoint, save_checkpoint, tokenizer_sha256
from nanochat.common import resolve_precision_policy
from nanochat.model_config import bind_model_config
from nanochat.reasoning.instruction_normalization import ARM_WEIGHTS, TASKS, supervision_rows
from nanochat.supervised_loss import task_ce_sums, task_window_coefficients
from scripts.chat_sft_core import capture_training_rng, restore_training_rng


class WindowSampler:
    """Enumerate complete source records through shuffled epochs, including each tail."""
    def __init__(self, size, seed, cursor):
        self.size, self.seed, self.cursor = size, seed, cursor
        self.epoch, self.order = None, []

    def draw(self, count):
        result = []
        while len(result) < count:
            epoch, offset = divmod(self.cursor, self.size)
            if epoch != self.epoch:
                self.order = list(range(self.size))
                random.Random(self.seed + epoch).shuffle(self.order)
                self.epoch = epoch
            n = min(count-len(result), self.size-offset)
            result.extend(self.order[offset:offset+n])
            self.cursor += n
        return result


def encode(records, tokenizer, tasks, width):
    result = []
    for row in records:
        variants = []
        for example in supervision_rows(triple(row), tasks):
            ids, mask = tokenizer.render_conversation(example, allow_empty_assistant=example["task"]=="direct")
            if len(ids)-1 > width:
                raise ValueError("Training example exceeds context")
            labels = [token if keep else -1 for token, keep in zip(ids[1:], mask[1:])]
            variants.append((TASKS.index(example["task"]), ids[:-1], labels))
        result.append(variants)
    return result


def batch_slots(slots, size, width, bos):
    """One isolated conversation per row. Task IDs belong to the shifted supervised targets."""
    inputs = torch.full((size,width), bos, dtype=torch.long)
    labels = torch.full_like(inputs, -1)
    tasks = torch.full_like(inputs, -1)
    for i, (task, ids, targets) in enumerate(slots):
        n = len(ids)
        inputs[i,:n] = torch.tensor(ids)
        labels[i,:n] = torch.tensor(targets)
        tasks[i,:n].masked_fill_(labels[i,:n].ne(-1), task)
    return inputs, labels, tasks


def reduce_sum(value, world):
    if world > 1:
        dist.all_reduce(value)
    return value


def fit(args, rank, world, device):
    root = args.run
    manifest_raw = (root/"manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    weights = tuple(args.weights if args.weights is not None else ARM_WEIGHTS[args.arm])
    task_window_coefficients([1]*3, weights)
    if [w>0 for w in weights] != [w>0 for w in ARM_WEIGHTS[args.arm]]:
        raise ValueError("Custom coefficients must preserve this arm's active tasks")
    active = [task for task,w in zip(TASKS, weights) if w]
    capacity = world * args.micro_batch * args.accum
    records_per_step = capacity // len(active)
    if min(args.steps, args.micro_batch, args.accum, records_per_step) < 1 or args.save_every < 0:
        raise ValueError("Need positive steps and at least one complete task set per global update")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Expected a positive finite learning rate")
    directory = root/args.arm
    existing = sorted(int(p.stem.split("_")[1]) for p in directory.glob("meta_*.json"))
    if args.resume != bool(existing):
        raise ValueError("Resume requires a published arm checkpoint; fresh training requires an unused arm")
    start = existing[-1] if existing else 0
    end = min(args.steps, start+args.stop_after) if args.stop_after is not None else args.steps
    if end < start or args.stop_after is not None and args.stop_after < 1:
        raise ValueError("Invalid training horizon")
    dtype = manifest.get("compute_dtype", "float32")
    contract = dict(version=1, manifest=sha(manifest_raw), arm=args.arm, weights=list(weights),
                    steps=args.steps, micro_batch=args.micro_batch, accum=args.accum, world=world,
                    lr=args.lr, device=device.type, dtype=dtype, backend="sdpa", scheduler="constant",
                    optimizer="Muon+AdamW", initial_id=manifest["initial_id"], initial_sha256=manifest["initial_sha256"])
    model, tok, meta = build_model(directory if existing else root/"initial", start, device, "train",
                                   attention_backend="sdpa", precision_policy=resolve_precision_policy(device,dtype))
    if tokenizer_sha256(tok) != manifest["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from frozen common initialization")
    if not existing and (meta["checkpoint_id"] != manifest["initial_id"] or
                         meta["checkpoint_manifest"]["files"][0]["sha256"] != manifest["initial_sha256"]):
        raise ValueError("Common initial checkpoint changed")
    saved = meta.get("instruction_comparison", {})
    if existing and saved.get("contract") != contract:
        raise ValueError("Comparison arm or resume contract mismatch")
    records = read_split(root, manifest, "train")
    table = encode(records, tok, active, manifest["context"])
    cursor = start * records_per_step
    if existing and saved.get("cursor") != cursor:
        raise ValueError("Checkpoint source cursor mismatch")
    sampler = WindowSampler(len(records), manifest["seed"], cursor)
    net = (DistributedDataParallel(model, device_ids=[device.index] if device.type=="cuda" else None,
                                   broadcast_buffers=False, find_unused_parameters=True) if world>1 else model)
    opt = mixed_optimizer(model, lr=args.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
    seed = manifest["seed"] + rank
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    if existing:
        shard = load_optimizer_checkpoint(directory, start, "cpu", rank, expected_checkpoint_id=meta["checkpoint_id"])
        opt.load_state_dict(shard["optimizer"])
        schedule.load_state_dict(shard["scheduler"])
        restore_training_rng(shard["rng"],device)
    journal = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(start+1, end+1):
        began = time.perf_counter()
        source_ids = sampler.draw(records_per_step)
        slots = [item for source_id in source_ids for item in table[source_id]]
        # Every rank follows the same global permutation and the same number of backward calls.
        random.Random(manifest["seed"]+step).shuffle(slots)
        local = slots[rank::world]
        window = [batch_slots(local[b:b+args.micro_batch], args.micro_batch, manifest["context"], tok.get_bos_token_id())
                  for b in range(0,args.micro_batch*args.accum,args.micro_batch)]
        counts = sum(torch.stack([(tasks==i).sum() for i in range(3)]) for _,_,tasks in window)
        counts = reduce_sum(counts.to(device),world).tolist()
        coeff = torch.tensor(task_window_coefficients(counts,weights,world), device=device, dtype=torch.float64)
        sums = torch.zeros_like(coeff)
        opt.zero_grad(set_to_none=True)
        for micro,(x,y,task) in enumerate(window):
            sync = net.no_sync() if world>1 and micro+1 < len(window) else nullcontext()
            with sync:
                ce = net(x.to(device),targets=y.to(device),loss_reduction="none")
                subtotal = task_ce_sums(ce,task.to(device))
                (subtotal * coeff).sum().backward()
                sums += subtotal.detach()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        raw = reduce_sum(sums,world).tolist()
        if rank == 0:
            means = {t: s/n if n else None for t,s,n in zip(TASKS,raw,counts)}
            weighted = {t: w*means[t] if w else 0. for t,w in zip(TASKS,weights)}
            samples = Counter(TASKS[slot[0]] for slot in slots)
            journal.append(dict(step=step, task_ce=means, weighted_ce=weighted, loss=sum(weighted.values()),
                                grad_norm=norm.item(), samples=dict(samples), target_tokens=dict(zip(TASKS,counts)),
                                input_tokens=sum(len(slot[1]) for slot in slots),
                                input_capacity=capacity*manifest["context"], source_ids=source_ids,
                                seconds=time.perf_counter()-began,
                                peak_allocated=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None))
        if step == end or args.save_every and step % args.save_every == 0:
            info = dict(contract=contract, cursor=sampler.cursor, updates=journal)
            metadata = dict(bind_model_config(model.config), step=step, chat_protocol=chat_protocol_record(),
                            source_checkpoint_id=manifest["initial_id"], instruction_comparison=info)
            shard = dict(optimizer=opt.state_dict(), scheduler=schedule.state_dict(), rng=capture_training_rng(device))
            save_checkpoint(directory,step,model.state_dict(),shard,metadata,rank=rank,tokenizer=tok)
            journal = []


def train(args):
    rank, world = int(os.environ.get("RANK",0)), int(os.environ.get("WORLD_SIZE",1))
    device = torch.device("cuda",int(os.environ.get("LOCAL_RANK",0))) if args.device=="cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type=="cuda" else "gloo")
    lock = FileLock(args.run / (args.arm+".training.lock"))
    try:
        busy = torch.zeros((),dtype=torch.int32,device=device)
        if rank == 0:
            try:
                lock.acquire(timeout=0)
            except Timeout:
                busy.fill_(1)
        if world > 1:
            dist.broadcast(busy,src=0)
        if busy.item():
            raise ValueError("This comparison arm is already training")
        fit(args,rank,world,device)
    finally:
        if rank == 0 and lock.is_locked:
            lock.release()
        if world > 1:
            dist.destroy_process_group()
