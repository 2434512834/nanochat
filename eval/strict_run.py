"""Run pinned local benchmarks and combine independent per-example verdicts."""
import argparse
import json
import math
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from nanochat.training_routes.admission import parse_training_row, prompt_key
from . import strict, strict_evidence
from .capabilities import language, number
from .fixed_scoring import load_suite, sha256_file
from .prepare import CHOICE, convert
from .promotion import evaluate_dev

LOCAL = CHOICE | {"gsm8k", "math", "aime", "bbh", "fact_qa", "unanswerable", "ruler"}
EXTERNAL = strict.REQUIRED - LOCAL - set(strict.LOWER)
LABELS = dict(validation_loss="语言建模损失 ↓", bpb="每字节比特数 ↓", ceval="中文学科选择",
              cmmlu="中文综合知识", mmlu_pro="跨学科推理", gsm8k="数学应用题", math="数学表达式",
              aime="竞赛数学", gpqa_diamond="高难科学推理", bbh="逻辑推理", humaneval="函数编程",
              mbpp="基础编程", livecodebench="编程解题", swe_bench_verified="软件缺陷修复",
              ifeval="指令遵循", longbench="长文本理解", ruler="长上下文检索", bfcl="工具调用",
              terminal_bench="终端任务", fact_qa="事实问答", unanswerable="识别无法回答的问题",
              zh_multiturn="中文多轮对话")


def question(name, row):
    if name in strict.LOWER:
        return row["text"]
    if name in EXTERNAL:
        return row["prompt"]
    if "messages" in row:
        raise ValueError("Supply raw questions, not rendered messages")
    keys = ("question", "Question", "input", "prompt")
    if name in {"math", "gsm8k", "aime"}:
        keys = ("problem", *keys)
    return next((row[k] for k in keys if k in row), None)


def source(folder, name):
    return folder / (("language" if name in strict.LOWER else name) + ".jsonl")


def pin(folder, split):
    paths = {k: source(folder, k) for k in sorted(strict.REQUIRED)}
    missing = sorted({p.name for p in paths.values() if not p.is_file()})
    if missing:
        raise ValueError("Missing dataset files: " + ", ".join(missing))
    manifest = dict(split=split, sha256={k: sha256_file(p) for k, p in paths.items()})
    with (folder/"manifest.json").open("x", encoding="utf8") as stream:
        json.dump(manifest, stream, indent=2)


def dataset(folder, name, expected, minimum):
    path = source(folder, name)
    if sha256_file(path) != expected:
        raise ValueError(f"Dataset changed: {name}")
    ids, cases = [], []
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = parse_training_row(line)
            text = question(name, row)
            ids.append(prompt_key(text).hex())
            if name in LOCAL:
                if name == "ruler":
                    if not isinstance(row.get("answer"), str) or not row["answer"].strip():
                        raise ValueError("RULER exact retrieval requires one reference")
                    row = dict(messages=[dict(role="user", content=text)], answer=row["answer"])
                if name == "math" and row.get("answer") is None:
                    raise ValueError("Missing math reference")
                cases.append(convert(name, row, len(cases)))
    if len(set(ids)) != len(ids) or len(ids) < minimum or sha256_file(path) != expected:
        raise ValueError(f"Duplicate, insufficient or changed samples: {name} ({len(ids)}/{minimum})")
    return path, ids, cases


def write_suite(tmp, cases):
    suite = Path(tmp) / "suite.jsonl"
    suite.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf8")
    sha = sha256_file(suite)
    load_suite(suite, expected_sha256=sha)
    return suite, sha


def fixed(name, cases, entry, device, detail):
    with TemporaryDirectory() as tmp:
        suite, sha = write_suite(tmp, cases)
        cfg = dict(suite=str(suite), sha256=sha, device=device,
                   max_new_tokens=8 if name in CHOICE else 512)
        output = evaluate_dev(cfg, entry["dir"], entry["step"], entry["checkpoint_id"], Path(tmp))
        report = strict.read(output)
        stats = report["scoring"]["normalized"]["overall"]
        if stats["total"] != len(cases):
            raise ValueError(f"Incomplete generation for {name}")
        score = stats["accuracy"]
        if name == "gsm8k":
            evidence = report.get("gsm8k_final", {})
            score = evidence.get("acceptance_accuracy")
            if evidence.get("termination_evidence") != len(cases) or score is None:
                raise ValueError("GSM8K acceptance requires terminal evidence for every generation")
        if detail is not None:
            strict.publish(detail, report)
        return score


def external(path, binding, name, rule, sha, ids):
    evidence = strict.read(path)
    expected = dict(binding, metric=name, protocol=rule["protocol"], dataset_sha256=sha)
    if any(evidence.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Wrong evidence binding for {name}")
    scores = evidence["scores"]
    if not isinstance(scores, dict) or set(scores) != set(ids):
        raise ValueError(f"Missing or extra verdicts for {name}")
    values = [number(scores[key]) for key in ids]
    if name != "longbench" and any(x not in (0, 1) for x in values):
        raise ValueError(f"Expected binary verdicts for {name}")
    return math.fsum(values) / len(ids)


def table(report):
    lines = [f"# {report['split']} · {report['checkpoint_id']}", "",
             "| 指标 | 任务 | 成绩 | 样本数 | 来源 |", "|---|---|---:|---:|---|"]
    for name, row in report["results"].items():
        score = format(row["score"], ".5f" if name in strict.LOWER else ".2%")
        source = "外部逐题评分" if name in EXTERNAL else "本机推理"
        if row.get("scoring") == "local_regrade":
            source = "原始输出本机复评"
        lines.append(f"| {name} | {LABELS[name]} | {score} | {row['total']} | {source} |")
    return "\n".join(lines) + "\n"


def run(root, folder, output, split, device, check=False, receipts=False):
    final = split == "final"
    if (root/"final.json").exists() or (not final and (root/"selection.json").exists()):
        raise ValueError("Evaluation phase closed")
    if not check and (output.exists() or output.is_symlink()):
        raise FileExistsError(output)
    pool = strict.read(root / ("selection.json" if final else "training_candidates.json"))
    session = strict.session_binding(pool)
    rules = strict.validate_policy(pool["policy"])
    defaults = strict.read(Path(__file__).with_name("strict_policy.json"))["metrics"]
    if any(r["protocol"] != defaults[k]["protocol"] for k, r in rules.items()):
        raise ValueError("Unsupported benchmark protocol")
    if final:
        if receipts != ("receipt_protocols" in pool):
            raise ValueError("External evaluation mode differs from development")
        decisions = strict.read(root/"development.json")
        winner = max((d for d in decisions if d["passed"]), key=lambda d: d["composite"])
        if (strict.digest(decisions) != pool["development_digest"]
                or winner["checkpoint_id"] != pool["selected"]["checkpoint_id"]
                or strict.session_binding(winner) != session
                or winner.get("receipt_protocols") != pool.get("receipt_protocols")):
            raise ValueError("Development selection changed")
    entries = [pool["selected"]] if final else pool["candidates"]
    manifest = strict.read(folder/"manifest.json")
    if manifest["split"] != split or set(manifest["sha256"]) != set(rules) or not entries:
        raise ValueError("Expected a complete split-specific dataset manifest")
    if manifest["sha256"]["bpb"] != manifest["sha256"]["validation_loss"]:
        raise ValueError("Loss and BPB must share the same corpus")
    samples, evidence, extra = {}, {}, {}
    identities = set()
    for name, rule in rules.items():
        sha = manifest["sha256"][name]
        path, ids, cases = dataset(folder, name, sha, rule["min_samples"])
        identities.update(ids)
        if session:
            extra[name] = strict.session_fields(name, path, "raw", sha, ids)
            identities.update(extra[name]["compact_hashes"])
        if cases:
            with TemporaryDirectory() as temp:
                write_suite(temp, cases)
        samples[name] = path, ids, cases
    inventory = Path(pool["inventory"]) if final else root/"training.sha256"
    strict.check_split(root, pool, inventory, identities, final=final)
    for entry in entries:
        uid = entry["checkpoint_id"]
        if not re.fullmatch("[a-zA-Z0-9_-]+", uid):
            raise ValueError("Invalid checkpoint ID")
        tokenizer = strict.verify(entry)
        binding = dict(split=split, checkpoint_id=uid)
        if final:
            binding["selection_id"] = pool["selection_id"]
        scores, records = {}, {}
        evidence[uid] = binding, scores, records, tokenizer
        for name in sorted(EXTERNAL):
            sha = manifest["sha256"][name]
            dataset_path, ids, _ = samples[name]
            if (folder/uid/(name + (".json" if receipts else ".receipts.json"))).exists():
                raise ValueError("Mixed legacy and raw evidence modes")
            if receipts:
                record = strict_evidence.collect(folder/uid/(name+".receipts.json"), dataset_path,
                                                 binding, name, rules[name]["protocol"], sha, ids, tokenizer,
                                                 validate_only=check)
                if final and strict_evidence.protocol_id(record) != pool["receipt_protocols"][name]:
                    raise ValueError("External evaluation protocol changed after selection")
                if check:
                    continue
                scores[name], records[name] = record["score"], record
            else:
                scores[name] = external(folder/uid/(name+".json"), binding, name, rules[name], sha, ids)
    if check:
        return
    output.mkdir(parents=True, exist_ok=False)
    for entry in entries:
        uid = entry["checkpoint_id"]
        binding, scores, records, tokenizer = evidence[uid]
        detail = output/uid
        detail.mkdir()
        rows, durations = {}, {}
        for name, rule in rules.items():
            path, ids, cases = samples[name]
            sha = manifest["sha256"][name]
            started = time.perf_counter()
            if name in strict.LOWER and name not in scores:
                measured = language(entry["dir"], entry["step"], uid,
                                    dict(device=device, window=2048, corpus=path, sha256=sha))
                if measured["total"] != len(ids):
                    raise ValueError("Incomplete language evaluation")
                scores.update({k: measured[k] for k in strict.LOWER})
                durations["language"] = time.perf_counter() - started
                strict.publish(detail/"language.json", measured)
            elif name in LOCAL:
                scores[name] = fixed(name, cases, entry, device, None if final else detail/(name+".json"))
                durations[name] = time.perf_counter() - started
            rows[name] = dict(protocol=rule["protocol"], sample_hashes=ids, total=len(ids),
                              score=scores[name], dataset_sha256=sha, **extra.get(name, {}))
            if name not in strict.LOWER:
                rows[name]["interval"] = strict_evidence.interval(scores[name], len(ids),
                                                                  fractional=name == "longbench")
            if name in records:
                rows[name].update(scoring=records[name]["scoring"], receipt_sha256=records[name]["receipt_sha256"])
                rows[name]["receipt_protocol"] = strict_evidence.protocol_id(records[name])
                if not final:
                    rows[name]["archive_digest"] = strict.digest(records[name])
                    strict.publish(detail/(name+".receipts.json"), records[name])
        report = dict(binding, results=rows, **session)
        if receipts:
            report["receipt_schema"] = strict_evidence.SCHEMA
        if strict.verify(entry) != tokenizer:
            raise ValueError("Tokenizer changed during evaluation")
        strict.inspect_report(report, rules, uid, split, **session)
        target = output/(uid+".json")
        if final:
            with TemporaryDirectory() as tmp:
                target = Path(tmp)/"holdout.json"
                strict.publish(target, report)
                strict.final(root, target, receipts=records)
        else:
            report.update(tokenizer_sha256=tokenizer, local_elapsed_seconds=durations)
            strict.publish(target, report)
        (detail/"scores.md").write_text(table(report), encoding="utf8")
        print(detail/"scores.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("pin", "check", "run"):
        cmd = commands.add_parser(action)
        cmd.add_argument("split", choices=["dev", "final"])
        cmd.add_argument("folder", type=Path)
        if action != "pin":
            cmd.add_argument("root", type=Path)
            cmd.add_argument("--receipts", action="store_true",
                             help="Require raw, bound receipts for all nine external protocols")
        if action == "run":
            cmd.add_argument("output", type=Path)
            cmd.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if args.action == "pin":
        pin(args.folder, args.split)
        return
    if not args.root.is_dir():
        parser.error(f"Missing strict cycle directory: {args.root}")
    with FileLock(str(args.root/".cycle.lock"), timeout=0):
        run(args.root, args.folder, getattr(args, "output", None), args.split,
            getattr(args, "device", "cpu"), check=args.action == "check", receipts=args.receipts)
    if args.action == "check":
        print("22 inputs validated. No inference or score publication.")


if __name__ == "__main__":
    main()
