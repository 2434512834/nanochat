"""Run pinned native suites or trusted benchmark executors against strict candidates."""
import argparse
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
from . import capabilities as cap, strict
from nanochat.training_routes.admission import questions

FIXED = {"ceval","cmmlu","mmlu_pro","gsm8k","math","aime","gpqa_diamond",
         "bbh","fact_qa","unanswerable","ruler"}


def prepare(name, cfg, rule):
    if cfg["protocol"] != rule["protocol"]:
        raise ValueError(f"Protocol mismatch for {name}")
    if cfg["type"] == "runner":
        if name in cap.LOWER:
            raise ValueError("Language metrics require token and byte totals")
        args = cfg["argv"]
        if type(cfg.get("timeout",3600)) is not int or cfg.get("timeout",3600) < 1:
            raise ValueError("Expected a positive timeout in seconds")
        if not isinstance(args,list) or not args or not all(isinstance(x,str) and x for x in args):
            raise ValueError("Expected a trusted executable argument list")
        if cap.sha256_file(cfg["dataset"]) != cfg["sha256"]:
            raise ValueError(f"Changed runner dataset for {name}")
        with Path(cfg["dataset"]).open(encoding="utf8") as stream:
            samples = [json.loads(line)["prompt"] for line in stream]
    else:
        if cfg["type"] != ("language" if name in cap.LOWER else "fixed"):
            raise ValueError("Expected language, fixed or runner")
        if name not in FIXED and name not in cap.LOWER:
            raise ValueError(f"{name} requires a dedicated runner")
        cases = cap.validate({name:{**cfg,**rule}})
        samples = [case["messages"] for case in cases]
    ids = []
    for sample in samples:
        keys = list(questions(sample))
        if len(keys) != 1:
            raise ValueError("Use one canonical prompt per independently scored item")
        ids.append(keys[0].hex())
    if len(set(ids)) != len(ids) or len(ids) < rule["min_samples"]:
        raise ValueError(f"Duplicate or insufficient samples for {name}")
    return ids


def measure(name, cfg, entry, split, ids, cache):
    directory, step, uid = Path(entry["dir"]), entry["step"], entry["checkpoint_id"]
    if cfg["type"] == "language":
        key = (cfg["sha256"],cfg["window"],cfg.get("device"))
        if key not in cache:
            cache[key] = cap.language(directory,step,uid,cfg)
            if str(cfg.get("device","")).startswith("cuda"):
                import gc
                import torch
                gc.collect()
                torch.cuda.empty_cache()
        return cache[key][name]
    with TemporaryDirectory() as tmp:
        if cfg["type"] == "fixed":
            path = cap.evaluate_dev(cfg,directory,step,uid,Path(tmp))
            report = strict.read(path)
            stats = report["scoring"]["normalized"]["overall"]
            if stats["total"] != len(ids):
                raise ValueError("Incomplete fixed evaluation")
            return stats["accuracy"]
        # Operators supply trusted adapters. Model output is never a host command.
        output = Path(tmp)/"results.json"
        request = dict(checkpoint_id=uid,step=step,directory=str(directory.resolve()),
                       split=split,benchmark=name,protocol=cfg["protocol"],
                       dataset_sha256=cfg["sha256"],dataset=str(Path(cfg["dataset"]).resolve()),
                       sample_hashes=ids)
        subprocess.run([*cfg["argv"],str(output)],input=json.dumps(request),text=True,
                       check=True,timeout=cfg.get("timeout",3600))
        result = strict.read(output)
        if any(result[k]!=request[k] for k in ("checkpoint_id","split","benchmark","protocol","dataset_sha256")):
            raise ValueError("Runner identity mismatch")
        scores = result["scores"]
        if set(scores) != set(ids) or cap.sha256_file(cfg["dataset"]) != cfg["sha256"]:
            raise ValueError("Incomplete results or changed runner dataset")
        return sum(cap.number(scores[k]) for k in ids)/len(ids)


def readiness(config, rules):
    status = {}
    for name, rule in rules.items():
        if name not in config["metrics"]:
            status[name] = dict(state="missing")
            continue
        try:
            cfg = config["metrics"][name]
            if cfg["type"] == "runner":
                from shutil import which
                if not which(cfg["argv"][0]):
                    raise ValueError("Runner executable unavailable")
            ids = prepare(name,cfg,rule)
            status[name] = dict(state="ready", samples=len(ids))
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            status[name] = dict(state="invalid", reason=str(exc))
    return status


def run(root, config, split):
    final = split == "final"
    if (root/"final.json").exists() or (not final and (root/"selection.json").exists()):
        raise ValueError("Evaluation is frozen")
    pool = strict.read(root/("selection.json" if final else "training_candidates.json"))
    session = strict.session_binding(pool)
    rules = strict.validate_policy(pool["policy"])
    if not final and not pool["candidates"]:
        raise ValueError("No verified training candidates")
    if config["split"] != split or set(config["metrics"]) != set(rules):
        raise ValueError("Require a complete, split-specific matrix")
    inventory = Path(pool["inventory"]) if final else root/"training.sha256"
    if final:
        decisions = strict.read(root/"development.json")
        winner = max((d for d in decisions if d["passed"]),key=lambda d:d["composite"])
        if (strict.digest(decisions) != pool["development_digest"]
                or strict.session_binding(winner) != session
                or winner["checkpoint_id"] != pool["selected"]["checkpoint_id"]):
            raise ValueError("Selection changed before final execution")
    planned, extra, identities = {}, {}, set()
    for name, rule in rules.items():
        cfg = config["metrics"][name]
        planned[name] = prepare(name,cfg,rule)
        identities.update(planned[name])
        if session:
            field = {"runner": "dataset", "fixed": "suite", "language": "corpus"}[cfg["type"]]
            extra[name] = strict.session_fields(name, cfg[field], cfg["type"], cfg["sha256"], planned[name])
            identities.update(extra[name]["compact_hashes"])
    inventory_digest = strict.check_split(root, pool, inventory, identities, final=final)
    output = root/("matrix-"+split)
    output.mkdir(exist_ok=True)
    binding = dict(config=config,inventory=inventory_digest,policy=pool["policy"],
                   selection_id=pool.get("selection_id"), **session)
    lock = output/"binding.json"
    if lock.exists() and strict.read(lock)!=binding:
        raise ValueError("Matrix changed while resuming")
    if not lock.exists():
        strict.publish(lock,binding)
    for entry in ([pool["selected"]] if final else pool["candidates"]):
        uid = entry["checkpoint_id"]
        if not re.fullmatch("[a-zA-Z0-9_-]+",uid):
            raise ValueError("Invalid checkpoint ID")
        strict.verify(entry)
        folder = output/uid
        folder.mkdir(exist_ok=True)
        results, cache = {}, {}
        for name, rule in rules.items():
            path = folder/(name+".json")
            cfg, ids = config["metrics"][name],planned[name]
            if path.exists():
                part = strict.read(path)
            else:
                score = measure(name,cfg,entry,split,ids,cache)
                row = dict(score=score,total=len(ids),protocol=rule["protocol"],
                           dataset_sha256=cfg["sha256"],sample_hashes=ids, **extra.get(name, {}))
                part = dict(checkpoint_id=uid,split=split,results={name:row}, **session)
            strict.inspect_report(part,{name:rule},uid,split, **session)
            row = part["results"][name]
            if (row["dataset_sha256"] != cfg["sha256"] or row["sample_hashes"] != ids
                    or any(row[k] != v for k, v in extra.get(name, {}).items())):
                raise ValueError("Cached result does not match suite")
            if not path.exists():
                strict.publish(path,part)
            results[name] = row
        report = dict(checkpoint_id=uid,split=split,results=results, **session)
        if final:
            report["selection_id"] = pool["selection_id"]
        path = output/(uid+".json")
        strict.publish(path,report)
        if final:
            strict.final(root,path)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("config",type=Path)
    parser.add_argument("--split",choices=("dev","final"),required=True)
    parser.add_argument("--check",action="store_true",help="Inspect development data without loading a model")
    args = parser.parse_args()
    if args.check:
        config = strict.read(args.config)
        if args.split != "dev" or config["split"] != "dev":
            parser.error("Final data can only be opened by a frozen run")
        policy = strict.read(Path(__file__).with_name("strict_policy.json"))
        status = readiness(config,strict.validate_policy(policy))
        print(json.dumps(status,indent=2))
        raise SystemExit(0 if all(v["state"]=="ready" for v in status.values()) else 2)
    with FileLock(str(args.root/".cycle.lock"),timeout=0):
        print(run(args.root,strict.read(args.config),args.split))

