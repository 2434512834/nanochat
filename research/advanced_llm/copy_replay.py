"""Equal-budget replay on the fixed chat arm. Research only, one local BF16 card."""

from dataclasses import asdict, replace
import argparse
import json
import math
import os
from pathlib import Path

import torch

from advanced_llm.checkpoint import read, record, restore, save, source_id
from advanced_llm.config import unique, validate
from advanced_llm.data import fingerprint, prepare
from advanced_llm.experiment import environment, make_optimizer, step
from advanced_llm.model import build
from . import prompt_copy as pc

HERE = Path(__file__).resolve()
PRIOR = "57c3ad148a981af55c801090c7f70d5484bc57f390f9912be71ce7805f9ca2f6"
REPEATS = 3
N = pc.STEPS * REPEATS
ARMS = ("synthetic", "lccc")
EXTRA = 2


def previous():
    raw = (HERE.parent / "benchmarks" / "A1_prompt_copy.json").read_bytes()
    pc.require(pc.digest(raw) == PRIOR, "Wrong initial training result")
    report = json.loads(raw, object_pairs_hook=unique)
    pc.verify(report)
    return report["arms"]["chat"]


def configured():
    r = pc.recipe_for(pc.reference())
    return validate(
        replace(r, training=replace(r.training, steps=N, micro_batch=pc.BATCH + EXTRA, save_every=N // 2))
    )


def mix(main, corpus, bos, arm):
    """Choose complete 40-position within-document spans and never cross a packed row."""
    pc.require(
        arm in ARMS and all(a.shape == (pc.STEPS, pc.BATCH, pc.WIDTH) for a in main), "Invalid source"
    )
    order = torch.arange(N) % pc.STEPS
    if arm == "synthetic":
        # Use a different batch, taking a new pair on every pass.
        index = ((order + pc.STEPS // 2) % pc.STEPS)[:, None] * pc.BATCH
        index = index + (torch.arange(N) // pc.STEPS)[:, None] * EXTRA + torch.arange(EXTRA)
        aux = [a.flatten(0, 1)[index] for a in main]
        available = pc.STEPS * pc.BATCH
    else:
        x, y = (t.unfold(-1, pc.WIDTH, pc.WIDTH).reshape(-1, pc.WIDTH) for t in corpus)
        valid = y.ne(-1).all(-1) & x[:, 1:].ne(bos).all(-1)
        x, y = x[valid], y[valid]
        available = len(y)
        pc.require(
            available >= EXTRA and torch.equal(x[:, 1:], y[:, :-1]), "Missing or shifted replay spans"
        )
        perm = torch.randperm(available, generator=torch.Generator().manual_seed(pc.SEED))
        index = perm[torch.arange(N * EXTRA) % available].reshape(N, EXTRA)
        mask = torch.full_like(y, -1)
        mask[:, 7::8] = y[:, 7::8]
        aux = (x[index], mask[index])
    result = tuple(torch.cat([a[order], b], dim=1) for a, b in zip(main, aux, strict=True))
    pc.require(result[1].ne(-1).sum(-1).eq(5).all(), "Unequal supervision")
    return result, available


def verify(report):
    parent = previous()
    pc.require(
        report["source"] == pc.digest(HERE.read_bytes()) and report["prior"] == PRIOR, "Source drift"
    )
    pc.require(set(report["arms"]) == set(ARMS), "Missing replay arm")
    for arm, part in report["arms"].items():
        ident = part["identity"]
        pc.require(
            ident["parent"] == parent["checkpoints"][-1]
            and ident["arm"] == arm
            and ident["source"] == parent["identity"]["source"]
            and ident["tokenizer"] == parent["identity"]["tokenizer"]
            and ident["environment"] == parent["identity"]["environment"]
            and ident["base_tokens"] == pc.reference()["identity"]["sources"]["train"]["tokens"]
            and ident["available"] >= EXTRA
            and ident["probe"] == report["source"]
            and ident["stage"] == "copy_replay"
            and ident["config"] == json.loads(json.dumps(asdict(configured())))
            and ident["initial_data"] == pc.TENSORS["chat"],
            "Replay identity",
        )
        pc.require(
            len(set(part["checkpoints"])) == 2 and len(part["trace"]) == N, "Incomplete update trace"
        )
        for i, data in enumerate(part["trace"], 1):
            index, labels, loss, norm, update, changed, states, elapsed = data
            pc.require(
                index == i
                and labels == (pc.BATCH + EXTRA) * 5
                and changed > 0
                and states > 0
                and all(math.isfinite(x) and x > 0 for x in (loss, norm, update, elapsed)),
                "Invalid update",
            )
        final = part["after"]
        pc.require(
            pc.score(final["rows"], "chat") == final["scores"]
            and len(final["zh"]) == 15
            and math.isfinite(final["validation"]),
            "Replay scores",
        )
        pc.require(
            [r["prompt_sha256"] for r in final["rows"]]
            == [r["prompt_sha256"] for r in parent["after"]["rows"]],
            "Different prompts",
        )


def run(start, dataset, out):
    pc.require(
        int(os.getenv("WORLD_SIZE", 1)) == 1
        and "LOCAL_RANK" not in os.environ
        and "RANK" not in os.environ
        and torch.cuda.device_count() == 1
        and torch.cuda.is_bf16_supported(),
        "One standalone BF16 GPU",
    )
    device = torch.device("cuda")
    parent = previous()
    state, stamp = read(start)
    pc.require(
        stamp == parent["checkpoints"][-1]
        and state["cursor"] == pc.STEPS
        and state["steps"] == parent["history"]
        and json.loads(json.dumps(state["identity"])) == parent["identity"],
        "Start mismatch",
    )
    init = state["identity"]
    del state
    orig = pc.reference()["identity"]
    tok, training, val, sources = prepare(dataset, validate(orig["config"]))
    recipe = configured()
    pc.require(
        sources == orig["sources"]
        and source_id(recipe) == orig["source_code"]
        and environment(device) == init["environment"],
        "Inputs or runtime changed",
    )
    main = pc.batches(tok, pc.training_rows(), "chat")
    pc.require(fingerprint(main) == init["data"], "Changed training order")
    out.mkdir(parents=True, exist_ok=False)
    val = tuple(v.to(device) for v in val)
    suite = list(pc.questions())
    report = dict(prior=PRIOR, source=pc.digest(HERE.read_bytes()), arms={})
    for arm in ARMS:
        folder = out / arm
        folder.mkdir()
        batch, available = mix(main, training, tok.get_bos_token_id(), arm)
        identity = dict(
            stage="copy_replay",
            parent=stamp,
            arm=arm,
            available=available,
            source=source_id(recipe),
            probe=report["source"],
            environment=environment(device),
            config=asdict(recipe),
            initial_data=init["data"],
            data=fingerprint(batch),
            tokenizer=sources["tokenizer"],
            base_tokens=sources["train"]["tokens"],
        )
        record(folder / "identity.json", identity)
        batch = tuple(a.to(device) for a in batch)
        model = build(recipe, device)
        opt = make_optimizer(model)
        restored = restore(start, model, opt, init)
        pc.require(
            restored == parent["history"] and all(int(s["step"]) == pc.STEPS for s in opt.state.values()),
            "Optimizer cursor",
        )
        history, saves = [], []
        torch.cuda.reset_peak_memory_stats()
        for i in range(N):
            history.append(step(model, opt, batch, i))
            if (i + 1) % recipe.training.save_every == 0:
                path, sha = save(folder, model, opt, identity, history)
                saves.append(sha)
        peak = torch.cuda.max_memory_allocated()
        state, sha = read(path)
        pc.require(
            sha == saves[-1]
            and state["steps"] == history
            and state["identity"] == identity
            and all(int(s["step"]) == pc.STEPS + N for s in state["optimizer"]["state"].values()),
            "Final checkpoint",
        )
        checked = build(recipe, device)
        checked.load_state_dict(state["model"], strict=True)
        restored_weights = checked.state_dict()
        pc.require(
            all(torch.equal(t, restored_weights[key]) for key, t in model.state_dict().items()),
            "Weight drift",
        )
        after = pc.assess(checked, tok, "chat", suite, val)
        fields = (
            "step",
            "labels",
            "objective",
            "gradient_before_clip",
            "update_norm",
            "changed_tensors",
            "optimizer_states",
            "event_s",
        )
        report["arms"][arm] = dict(
            identity=identity,
            checkpoints=saves,
            trace=[[r[k] for k in fields] for r in history],
            after=after,
            peak_allocated=peak,
            flops_per_slot=model.estimate_flops(sequence_len=pc.WIDTH),
        )
        record(folder / "history.json", history)
        record(folder / "after.json", after)
        del model, checked, state, opt, batch, restored_weights
    report = json.loads(json.dumps(report, allow_nan=False))
    verify(report)
    record(out / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--start", type=Path)
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    if args.start and args.dataset:
        run(args.start, args.dataset, args.path)
    elif not args.start and not args.dataset:
        verify(json.loads(args.path.read_bytes(), object_pairs_hook=unique))
        print("Both replays verified")
    else:
        parser.error("Supply both start and dataset or neither")
